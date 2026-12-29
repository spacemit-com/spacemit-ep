// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "core/core.h"
#include "core/target_hardware_profile.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <tuple>

namespace spacemit::operator_impl::detail {
namespace {
int64_t BiasReservation(int64_t bias_bytes, int64_t capacity, SpineCoreArchID arch) {
    if (arch != SpineCoreArchID::CoreArchA100 || !bias_bytes) {
        return 0;
    }
    const int64_t reserved = Multiply(CeilDivide(bias_bytes, 4096), 4096);
    return reserved <= capacity ? reserved : 0;
}

std::atomic<int> & DenseKBlockingOverride() {
    // -1 = unset (read SPINE_DISABLE_DENSE_K_BLOCKING once), 0 = disabled, 1 = enabled.
    static std::atomic<int> state{ -1 };
    return state;
}

std::atomic<int> & TiledSplitKOverride() {
    // -1 = unset (read SPINE_DISABLE_TILED_SPLITK once), 0 = disabled, 1 = enabled.
    static std::atomic<int> state{ -1 };
    return state;
}

struct DenseScheduleCacheKey {
    int64_t  m, n, k, groups, element_bytes, const_meta_bytes;
    int64_t  mb, nb, kb;
    int64_t  workers, shared_mem_bytes;
    uint64_t arch;
    int64_t  acc_tile_bytes, split_k_partials_budget;
    uint16_t flags;

    bool operator==(const DenseScheduleCacheKey & o) const {
        return std::tie(m, n, k, groups, element_bytes, const_meta_bytes, mb, nb, kb, workers, shared_mem_bytes, arch,
                        acc_tile_bytes, split_k_partials_budget, flags) ==
               std::tie(o.m, o.n, o.k, o.groups, o.element_bytes, o.const_meta_bytes, o.mb, o.nb, o.kb, o.workers,
                        o.shared_mem_bytes, o.arch, o.acc_tile_bytes, o.split_k_partials_budget, o.flags);
    }
};

class DenseScheduleCache {
  public:
    bool Lookup(const DenseScheduleCacheKey & key, DenseSchedule & out) const {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < count_; ++i) {
            if (keys_[i] == key) {
                out = values_[i];
                return true;
            }
        }
        return false;
    }

    void Insert(const DenseScheduleCacheKey & key, const DenseSchedule & val) {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < count_; ++i) {
            if (keys_[i] == key) {
                values_[i] = val;
                return;
            }
        }
        const size_t slot = count_ < kCapacity ? count_++ : (cursor_++ % kCapacity);
        keys_[slot]       = key;
        values_[slot]     = val;
    }

  private:
    static constexpr size_t                      kCapacity = 256;
    mutable std::mutex                           mu_;
    std::array<DenseScheduleCacheKey, kCapacity> keys_{};
    std::array<DenseSchedule, kCapacity>         values_{};
    size_t                                       count_{ 0 };
    size_t                                       cursor_{ 0 };
};

DenseScheduleCache & GlobalDenseScheduleCache() {
    static DenseScheduleCache cache;
    return cache;
}
}  // namespace

bool IsDenseKBlockingEnabled() {
    int v = DenseKBlockingOverride().load(std::memory_order_relaxed);
    if (v < 0) {
        const char * env = std::getenv("SPINE_DISABLE_DENSE_K_BLOCKING");
        v                = (env && env[0] != '\0' && env[0] != '0') ? 0 : 1;
        DenseKBlockingOverride().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void SetDenseKBlockingEnabledForTest(bool enabled) {
    DenseKBlockingOverride().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool IsTiledSplitKEnabled() {
    int v = TiledSplitKOverride().load(std::memory_order_relaxed);
    if (v < 0) {
        const char * env = std::getenv("SPINE_DISABLE_TILED_SPLITK");
        v                = (env && env[0] != '\0' && env[0] != '0') ? 0 : 1;
        TiledSplitKOverride().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void SetTiledSplitKEnabledForTest(bool enabled) {
    TiledSplitKOverride().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

// Migrated from SetMMT4DTile and CopyEpilogueToTCM. On dedicated hardware TCM
// targets (A100/A60), B has priority over A and A100's epilogue reservation is
// honored by placement as well as scoring; on cacheable scratch targets (X100),
// B staging is skipped to avoid duplicating weights across per-core L2 lines.
DenseTcmLayout PlaceDenseStorage(int64_t         a_bytes,
                                 int64_t         b_bytes,
                                 int64_t         bias_bytes,
                                 int64_t         capacity,
                                 SpineCoreArchID arch) {
    return PlaceDenseStorageWithAcc(a_bytes, b_bytes, 0, bias_bytes, capacity, arch);
}

DenseTcmLayout PlaceDenseStorageWithAcc(int64_t         a_bytes,
                                        int64_t         b_bytes,
                                        int64_t         acc_bytes,
                                        int64_t         bias_bytes,
                                        int64_t         capacity,
                                        SpineCoreArchID arch) {
    if (capacity < 0 || a_bytes < 0 || b_bytes < 0 || acc_bytes < 0 || bias_bytes < 0) {
        SPINE_THROW_INVALID_ARGUMENT("negative dense storage size/capacity");
    }
    a_bytes    = Align(a_bytes);
    b_bytes    = Align(b_bytes);
    acc_bytes  = Align(acc_bytes);
    bias_bytes = Align(bias_bytes);
    DenseTcmLayout result;
    const int64_t  ab_capacity = capacity - BiasReservation(bias_bytes, capacity, arch);
    result.data_capacity       = ab_capacity;
    const bool use_hw_tcm      = ::spacemit::core::GetTargetHardwareProfile(arch).has_hardware_tcm;
    result.has_hardware_tcm    = use_hw_tcm;
    int64_t offset             = 0;
    // Only stage read-only weights into shared_buffer when it maps to dedicated
    // hardware TCM SRAM. On cacheable scratch targets (e.g. K3-X100), copying B
    // wastes bandwidth and duplicates weights across per-core buffers in shared L2.
    if (use_hw_tcm && b_bytes > 0 && b_bytes <= ab_capacity) {
        result.b_offset = offset;
        offset          = Add(offset, b_bytes);
    }
    if (a_bytes > 0 && a_bytes <= ab_capacity - offset) {
        result.a_offset = offset;
        offset          = Add(offset, a_bytes);
    }
    // Conservative non-overlapping C_acc placement (never overlaps A_guard or B).
    if (acc_bytes > 0 && acc_bytes <= ab_capacity - offset) {
        result.acc_offset = offset;
        offset            = Add(offset, acc_bytes);
    }
    if (bias_bytes > 0 && bias_bytes <= capacity - offset) {
        result.bias_offset = offset;
        offset             = Add(offset, bias_bytes);
    }
    result.required_bytes = offset;
    return result;
}

bool CanUseDenseTcm(const DenseTcmLayout & layout, const void * data, size_t bytes) {
    return data && reinterpret_cast<uintptr_t>(data) % SPINE_CACHE_LINE == 0 && layout.required_bytes > 0 &&
           bytes >= static_cast<size_t>(layout.required_bytes);
}

int64_t DensePackedACacheBytes(int64_t a_tile_bytes, int64_t m_loops, int64_t n_loops) {
    if (m_loops <= 1 || n_loops <= 1 || a_tile_bytes <= 0 || a_tile_bytes > kDensePackedACacheBudget / m_loops) {
        return 0;
    }
    return a_tile_bytes * m_loops;
}

DenseWorkerRange GetDenseMacroWorkerRange(const DenseSchedule & p,
                                          int64_t               worker,
                                          int64_t               m0,
                                          int64_t               m1,
                                          int64_t               n0,
                                          int64_t               n1) {
    ValidateWorker(worker, p.workers, p.workers);
    DenseWorkerRange r;
    r.group_step = p.group_teams;
    if (worker >= p.group_teams * p.team_workers || m0 >= m1 || n0 >= n1) {
        r.group_begin = p.groups;
        return r;
    }
    r.group_begin              = worker / p.team_workers;
    const int64_t local_worker = worker % p.team_workers;
    const int64_t split_k      = std::max<int64_t>(1, p.split_k);
    const int64_t mn_threads   = Multiply(p.m_threads, p.n_threads);
    if (local_worker >= Multiply(mn_threads, split_k)) {
        r.group_begin = p.groups;
        return r;
    }
    const int64_t mn_id = local_worker % mn_threads;
    const int64_t k_tid = local_worker / mn_threads;
    const int64_t m_tid = mn_id % p.m_threads;
    const int64_t n_tid = mn_id / p.m_threads;
    const int64_t m_len = m1 - m0;
    const int64_t n_len = n1 - n0;
    const int64_t per_m = Multiply(CeilDivide(CeilDivide(m_len, p.mb), p.m_threads), p.mb);
    const int64_t per_n = Multiply(CeilDivide(CeilDivide(n_len, p.nb), p.n_threads), p.nb);
    r.m_begin           = std::min(Add(m0, Multiply(m_tid, per_m)), m1);
    r.m_end             = std::min(Add(r.m_begin, per_m), m1);
    r.n_begin           = std::min(Add(n0, Multiply(n_tid, per_n)), n1);
    r.n_end             = std::min(Add(r.n_begin, per_n), n1);
    r.k_tid             = k_tid;
    if (split_k > 1 && p.kb > 0) {
        const int64_t k_blocks  = CeilDivide(p.k, p.kb);
        const int64_t blk_begin = PartitionStart(k_blocks, k_tid, split_k);
        const int64_t blk_end   = PartitionStart(k_blocks, k_tid + 1, split_k);
        r.k_begin               = std::min(Multiply(blk_begin, p.kb), p.k);
        r.k_end                 = std::min(Multiply(blk_end, p.kb), p.k);
    } else {
        r.k_begin = 0;
        r.k_end   = p.k;
    }
    return r;
}

DenseWorkerRange GetDenseWorkerRange(const DenseSchedule & p, int64_t worker) {
    return GetDenseMacroWorkerRange(p, worker, 0, p.m, 0, p.n);
}

DenseSchedule MakeDenseSchedule(int64_t                     m,
                                int64_t                     n,
                                int64_t                     k,
                                int64_t                     groups,
                                int64_t                     element_bytes,
                                const DenseMetadataSize &   metadata_size,
                                bool                        with_im2col,
                                const ConvKernelConfig &    config,
                                const NativeKernelOptions & options,
                                bool                        allow_shared_packed_a,
                                bool                        allow_a_cache,
                                const DenseKChunkConfig &   k_chunk) {
    ValidateOptions(options);
    if (!metadata_size || m < 0 || n <= 0 || k <= 0 || groups <= 0 || element_bytes <= 0 || config.mb <= 0 ||
        config.nb <= 0 || config.kb <= 0 || options.shared_mem_bytes > static_cast<size_t>(INT64_MAX)) {
        SPINE_THROW_INVALID_ARGUMENT("invalid dense schedule geometry");
    }
    DenseSchedule p;
    p.m                             = m;
    p.n                             = n;
    p.k                             = k;
    p.groups                        = groups;
    p.workers                       = options.workers;
    p.mb                            = config.mb;
    p.nb                            = config.nb;
    p.kb                            = config.kb;
    p.group_teams                   = std::min(groups, options.workers);
    p.team_workers                  = options.workers / p.group_teams;
    const int64_t          capacity = options.shared_mem_bytes;
    const SpineArchInfoDef arch{ options.arch };
    const int64_t          k_aligned = Multiply(CeilDivide(k, config.kb), config.kb);
    auto                   a_size    = [=](int64_t mt, int64_t kt) {
        const int64_t ka = Multiply(CeilDivide(kt, config.kb), config.kb);
        return Align(Multiply(Multiply(mt, ka), element_bytes));
    };
    auto b_size = [=](int64_t nt, int64_t kt) {
        const int64_t ka = Multiply(CeilDivide(kt, config.kb), config.kb);
        return Align(Multiply(Multiply(CeilDivide(nt, config.nb), config.nb), Multiply(ka, element_bytes)));
    };
    auto metadata_bytes = [&](int64_t mt, int64_t nt) {
        const auto bytes = metadata_size(mt, nt);
        if (bytes < 0) {
            SPINE_THROW_INVALID_ARGUMENT("negative dense metadata size");
        }
        return Align(bytes);
    };
    p.m_tile     = config.mb;
    p.n_tile     = config.nb;
    p.k_tile     = k_aligned;
    p.bias_bytes = metadata_bytes(p.m_tile, p.n_tile);
    if (!m) {
        return p;
    }

    const bool    k_enabled     = IsDenseKBlockingEnabled() && k_chunk.acc_tile_bytes > 0;
    const bool    tiled_split_k = k_enabled && k_chunk.allow_tiled_split_k && IsTiledSplitKEnabled();
    // Cache schedules for repeated identical dense geometries (e.g. Transformer
    // blocks) when metadata_size is provably tile-independent.
    const int64_t m0            = p.bias_bytes;
    const bool    const_meta =
        (m0 == metadata_bytes(m, n) && m0 == metadata_bytes(config.mb, n) && m0 == metadata_bytes(m, config.nb));
    DenseScheduleCacheKey cache_key{};
    if (const_meta) {
        const uint16_t flags = static_cast<uint16_t>(
            (with_im2col ? 1u : 0u) | (config.perm_inner ? 2u : 0u) | (allow_shared_packed_a ? 4u : 0u) |
            (allow_a_cache ? 8u : 0u) | (k_enabled ? 16u : 0u) | (k_chunk.allow_seq_k ? 32u : 0u) |
            (k_chunk.allow_split_k ? 64u : 0u) | (k_chunk.fused_im2col_kslice ? 128u : 0u) |
            (k_chunk.need_b_scratch ? 256u : 0u) | (tiled_split_k ? 512u : 0u) |
            (k_chunk.allow_shared_packed_a ? 1024u : 0u));
        cache_key = { m,
                      n,
                      k,
                      groups,
                      element_bytes,
                      m0,
                      config.mb,
                      config.nb,
                      config.kb,
                      options.workers,
                      capacity,
                      options.arch,
                      k_chunk.acc_tile_bytes,
                      k_chunk.split_k_partials_budget,
                      flags };
        DenseSchedule cached;
        if (GlobalDenseScheduleCache().Lookup(cache_key, cached)) {
            return cached;
        }
    }

    DenseAnalysisOptions analysis_options;
    analysis_options.element_bytes           = element_bytes;
    analysis_options.ops_per_mnk             = 2.0;
    analysis_options.allow_shared_packed_a   = allow_shared_packed_a && groups == 1;
    analysis_options.allow_k_shared_packed_a = k_enabled && k_chunk.allow_shared_packed_a && groups == 1;
    analysis_options.allow_a_cache           = allow_a_cache;
    analysis_options.allow_2d_grid           = !with_im2col;
    analysis_options.with_im2col             = with_im2col;
    analysis_options.allow_seq_k             = k_enabled && k_chunk.allow_seq_k;
    analysis_options.allow_split_k           = k_enabled && k_chunk.allow_split_k && groups == 1 && p.team_workers > 1;
    analysis_options.allow_tiled_split_k     = analysis_options.allow_split_k && tiled_split_k;
    analysis_options.fused_im2col_kslice     = k_enabled && k_chunk.fused_im2col_kslice;
    analysis_options.acc_tile_bytes          = k_chunk.acc_tile_bytes;
    analysis_options.acc_tiles_per_m_block   = 1;
    analysis_options.split_k_partials_budget = k_chunk.split_k_partials_budget;
    analysis_options.k_align                 = config.kb;

    MatMulTileAnalysis analysis(m, n, k_aligned, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
                                metadata_bytes, {}, analysis_options);
    MatMulTileConfig   tile{ config.mb, config.nb, config.kb, 1, 1, 1, DenseKMode::None, false };
    analysis.BestTileConfig(tile);

    p.m_tile              = tile.m_tile;
    p.n_tile              = tile.n_tile;
    p.k_mode              = tile.k_mode;
    p.split_k             = tile.k_mode == DenseKMode::SplitK ? std::max<int64_t>(2, tile.split_k) : 1;
    p.k_tile              = tile.k_mode == DenseKMode::None ?
                                k_aligned :
                                std::min(k_aligned, Multiply(CeilDivide(std::max(tile.k_tile, config.kb), config.kb), config.kb));
    p.m_threads           = tile.m_thread;
    p.n_threads           = tile.n_thread;
    p.acc_tile_bytes      = k_chunk.acc_tile_bytes;
    p.fused_im2col_kslice = p.k_mode != DenseKMode::None && k_chunk.fused_im2col_kslice;
    p.bias_bytes          = metadata_bytes(p.m_tile, p.n_tile);
    p.a_bytes             = a_size(p.m_tile, p.k_tile);
    p.b_bytes             = b_size(p.n_tile, p.k_tile);
    p.acc_bytes           = p.k_mode != DenseKMode::None ?
                                Align(Multiply(Multiply(CeilDivide(p.m_tile, config.mb), CeilDivide(p.n_tile, config.nb)),
                                               p.acc_tile_bytes)) :
                                0;
    p.tcm =
        PlaceDenseStorageWithAcc(p.a_bytes, p.b_bytes, p.acc_bytes, p.bias_bytes, capacity, arch.fields.core_arch_id);
    p.order = p.k_mode == DenseKMode::None && tile.prefer_nm ? DenseLoopOrder::NM : DenseLoopOrder::MN;

    const int64_t per_m       = Multiply(CeilDivide(CeilDivide(m, config.mb), p.m_threads), config.mb);
    const int64_t n_blocks    = CeilDivide(n, config.nb);
    const int64_t per_n_blks  = CeilDivide(n_blocks, p.n_threads);
    const int64_t active_n    = CeilDivide(n_blocks, per_n_blks);
    const int64_t per_n       = Multiply(per_n_blks, config.nb);
    const int64_t max_m_tiles = CeilDivide(per_m, p.m_tile);
    const int64_t n_loops     = CeilDivide(per_n, p.n_tile);

    // Under SeqK/SplitK, disable per-worker a_cache_bytes, and allocate full-K
    // shared_a_bytes only when the cost model explicitly selected shared A pre-packing.
    if (p.k_mode == DenseKMode::None) {
        if (allow_shared_packed_a && groups == 1 && active_n > 1) {
            p.shared_a_bytes =
                Align(Multiply(CeilDivide(m, config.mb), Multiply(Multiply(config.mb, k_aligned), element_bytes)));
            p.a_cache_bytes = 0;
        } else {
            p.shared_a_bytes = 0;
            p.a_cache_bytes  = (allow_a_cache && active_n == 1 && p.order == DenseLoopOrder::NM) ?
                                   DensePackedACacheBytes(p.a_bytes, max_m_tiles, n_loops) :
                                   0;
        }
    } else {
        if (tile.use_shared_a && analysis_options.allow_k_shared_packed_a) {
            p.shared_a_bytes =
                Align(Multiply(CeilDivide(m, config.mb), Multiply(Multiply(config.mb, k_aligned), element_bytes)));
        } else {
            p.shared_a_bytes = 0;
        }
        p.a_cache_bytes = 0;
    }

    if (p.k_mode == DenseKMode::SplitK) {
        const int64_t total_mc  = CeilDivide(m, config.mb);
        const int64_t total_nc  = CeilDivide(n, config.nb);
        p.m_macro               = tile.m_macro > 0 && tile.m_macro < m ? tile.m_macro : m;
        p.n_macro               = tile.n_macro > 0 && tile.n_macro < n ? tile.n_macro : n;
        const int64_t macro_mc  = std::min(total_mc, CeilDivide(p.m_macro, config.mb));
        const int64_t macro_nc  = std::min(total_nc, CeilDivide(p.n_macro, config.nb));
        const int64_t n_macros  = Multiply(CeilDivide(total_mc, macro_mc), CeilDivide(total_nc, macro_nc));
        p.partials_split_stride = Align(Multiply(Multiply(macro_mc, macro_nc), p.acc_tile_bytes));
        p.partials_buf_stride   = Multiply(p.split_k, p.partials_split_stride);
        p.partials_bytes        = Multiply(n_macros > 1 ? int64_t{ 2 } : int64_t{ 1 }, p.partials_buf_stride);
    } else {
        p.m_macro               = 0;
        p.n_macro               = 0;
        p.partials_split_stride = 0;
        p.partials_buf_stride   = 0;
        p.partials_bytes        = 0;
    }

    // P0-8: per-worker DDR fallback scratch always reserves A, optional B, C_acc,
    // and metadata so missing/shrunk/unaligned shared_buffer() runs safely in DDR.
    // Fused 2D im2col+pack K-slice needs 0 im2col staging bytes!
    p.a_offset = (with_im2col && !p.fused_im2col_kslice) ? Align(Multiply(Multiply(p.m_tile, k), element_bytes)) : 0;
    p.b_offset = Add(p.a_offset, p.a_bytes);
    const int64_t b_scratch_bytes = k_chunk.need_b_scratch ? p.b_bytes : 0;
    p.acc_offset                  = Add(p.b_offset, b_scratch_bytes);
    p.bias_offset                 = Add(p.acc_offset, p.acc_bytes);
    p.a_cache_offset              = Add(p.bias_offset, p.bias_bytes);
    p.worker_bytes                = Align(Add(p.a_cache_offset, p.a_cache_bytes));
    const int64_t shared_prefix   = Add(p.shared_a_bytes, p.partials_bytes);
    p.workspace_bytes             = Add(shared_prefix, Multiply(p.worker_bytes, p.workers));
    if (const_meta) {
        GlobalDenseScheduleCache().Insert(cache_key, p);
    }
    return p;
}
}  // namespace spacemit::operator_impl::detail
