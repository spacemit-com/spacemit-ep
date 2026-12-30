// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "spacemit_ep_core.h"
#include "utils/utils.h"

// Physical-time Roofline cost model for dense GEMM/Conv schedules.
// Compute, SoC DDR, per-core TCM/L2, packing, accumulator spill/reload, and
// Split-K barrier/reduction times are evaluated in seconds using the shared
// per-target TargetHardwareProfile, aligned with TileCompiler's
// TargetCapabilities.
namespace spacemit::operator_impl::detail {

namespace {
constexpr double kSharedAReplication     = 0.35;
constexpr double kClusterL2BSkew         = 0.25;
constexpr double kClusterL2BDriftSkew    = 0.65;
constexpr double kAliasPackBwScale       = 0.50;
constexpr double kTiledSharedAHysteresis = 0.97;
constexpr double kSecondaryRoofline      = 0.25;
constexpr double kPerCoreDdrShare        = 0.30;     // Single core achieves ~30% of SoC peak DDR BW
constexpr double kLoopLaunchTieSec       = 1.0e-8;   // 10 ns per tile iteration tie-breaker
constexpr double kUnusedTcmTieSec        = 1.0e-12;  // 1 ps per unused TCM byte tie-breaker
constexpr double kChunkDispatchSec       = 1.5e-7;   // 150 ns per outer K-chunk launch
constexpr double kMicroTileRestartFlops  = 600.0;  // Fixed micro-tile prologue/acc-RW/tail overhead in FLOP-equivalents
constexpr double kKModeHysteresis        = 0.95;   // Require >= 5% speedup to leave None
}  // namespace

struct MatMulTileAnalysis::MatMulTileAnalysisImpl {
    MatMulTileAnalysisImpl(int64_t                                            m,
                           int64_t                                            n,
                           int64_t                                            k,
                           int64_t                                            threads,
                           const MatMulTileAnalysis::tile_to_tcm_size_func &  tile_a_to_tcm_size,
                           const MatMulTileAnalysis::tile_to_tcm_size_func &  tile_b_to_tcm_size,
                           int64_t                                            tcm_size,
                           const SpineCoreArchID                              core_arch_id,
                           const DenseMetadataSize &                          metadata_size,
                           const MatMulTileAnalysis::storage_placement_func & placement,
                           const DenseAnalysisOptions &                       options) :
        m_(m),
        n_(n),
        k_(k),
        threads_(threads),
        tcm_size_(tcm_size),
        core_arch_id_(core_arch_id),
        metadata_size_(metadata_size),
        placement_(placement),
        options_(options),
        profile_(options.profile ? *options.profile : ::spacemit::core::GetTargetHardwareProfile(core_arch_id)),
        flops_per_sec_(std::max(1.0, profile_.MatrixOpsPerSec(options_.element_bytes))),
        ddr_bw_(std::max(1.0, profile_.ddr_bandwidth_bytes_per_sec)),
        tcm_bw_(std::max(1.0, profile_.tcm_bandwidth_bytes_per_sec)),
        l2_bw_(std::max(1.0, profile_.l2_bandwidth_bytes_per_sec)),
        cluster_l2_bw_(std::max(1.0, profile_.cluster_l2_bandwidth_bytes_per_sec)),
        pack_bw_(std::max(1.0, profile_.pack_bandwidth_bytes_per_sec)),
        cores_per_cl_(std::max<int64_t>(1, profile_.cores_per_cluster)),
        l2_usable_(std::max<int64_t>(1, (profile_.cluster_l2_bytes * 3) / 4)),
        a_l1_budget_(std::max<int64_t>(1, profile_.l1d_bytes)),
        non_tcm_rate_(profile_.has_hardware_tcm ? std::max(0.0, (1.0 / l2_bw_) - (1.0 / tcm_bw_)) : 0.0) {
        // Detach caller-owned raw pointer after copying the profile value.
        options_.profile    = nullptr;
        tile_a_to_tcm_size_ = tile_a_to_tcm_size;
        tile_b_to_tcm_size_ = tile_b_to_tcm_size;
    }

    struct Evaluation {
        double          cost{ std::numeric_limits<double>::infinity() };
        bool            prefer_nm{ false };
        DenseAReuseMode a_reuse{ DenseAReuseMode::None };
    };

    struct NoneFixed {
        int64_t m_blocks{ 0 }, n_blocks{ 0 };
        int64_t a_panel_bytes{ 0 }, b_panel_bytes{ 0 };
        double  total_a_bytes{ 0.0 }, total_b_bytes{ 0.0 };
        double  full_a_bytes{ 0.0 };
    };

    struct KChunkFixed {
        int64_t k_align{ 1 }, m_blocks{ 0 }, n_blocks{ 0 }, k_blocks{ 0 };
        double  total_a_bytes{ 0.0 }, total_b_bytes{ 0.0 };
    };

    int64_t TileAccBytes(int64_t m_tile, int64_t n_tile, int64_t mb, int64_t nb) const {
        if (options_.acc_tile_bytes <= 0) {
            return 0;
        }
        const int64_t m_panels = detail::CeilDivide(m_tile, mb);
        const int64_t n_panels = detail::CeilDivide(n_tile, nb);
        const int64_t m_acc    = Multiply(m_panels, std::max<int64_t>(1, options_.acc_tiles_per_m_block));
        return Align(Multiply(Multiply(m_acc, n_panels), options_.acc_tile_bytes));
    }

    double EffectiveBRep(int64_t active_m,
                         int64_t clusters_m,
                         double  per_b_bytes,
                         int64_t b_dram_passes,
                         double  total_a_bytes) const {
        // Only opt-in workloads with full-A pressure change the existing B reuse model.
        const bool pressure =
            total_a_bytes > std::min(options_.shared_a_budget, kDensePackedACacheBudget) || options_.pack_row_aliasing;
        const bool drift = pressure && options_.element_bytes < 4 &&
                           (options_.allow_tiled_shared_a || options_.allow_a_tile_cache) &&
                           per_b_bytes > static_cast<double>(l2_usable_) && b_dram_passes > 1;
        const double skew = drift ? kClusterL2BDriftSkew : kClusterL2BSkew;
        return static_cast<double>(clusters_m) + skew * static_cast<double>(active_m - clusters_m);
    }

    // Baseline `None` evaluator. With `for_k_compare == false`, this matches
    // the original full-K Roofline model verbatim so `DenseKMode::None` tile
    // and loop-order decisions have 0% drift across K1 and K3. With
    // `for_k_compare == true` (used strictly at the None vs K-Mode gate), two
    // apples-to-apples adjustments apply without altering `best_none_cfg`:
    //   1. `b_l1_budget` uses true private L1D capacity (`a_l1_budget_`), so
    //      `!has_hardware_tcm` targets (K1-X60 / K3-X100) see B-panel L1 spills.
    //   2. OutLoop im2col buffers that fit inside aggregate cluster L2 are priced
    //      at cluster L2 bandwidth instead of DDR bandwidth.
    Evaluation EvaluateNone(const MatMulTileConfig & cfg,
                            int64_t                  mb,
                            int64_t                  nb,
                            const NoneFixed &        fixed,
                            int64_t                  a_tile_bytes,
                            int64_t                  b_tile_bytes,
                            double                   per_a_bytes,
                            double                   per_b_bytes,
                            bool                     for_k_compare = false,
                            int                      forced_order  = -1,
                            bool                     tiled_slab    = false) const {
        if (cfg.a_reuse == DenseAReuseMode::SharedSlab && cfg.shared_a_m_macro > 0 && cfg.shared_a_m_macro < m_) {
            const int64_t macro_mc = detail::CeilDivide(cfg.shared_a_m_macro, mb);
            const int64_t macros   = detail::CeilDivide(fixed.m_blocks, macro_mc);
            Evaluation    best;
            for (const bool nm : { false, true }) {
                double cost = 0.0;
                for (const bool tail : { false, true }) {
                    const int64_t count    = tail ? 1 : macros - 1;
                    const int64_t mc       = tail ? fixed.m_blocks - (macros - 1) * macro_mc : macro_mc;
                    auto          slab     = fixed;
                    slab.m_blocks          = mc;
                    slab.total_a_bytes     = static_cast<double>(mc) * fixed.a_panel_bytes;
                    auto local             = cfg;
                    local.shared_a_m_macro = 0;
                    const double per_a =
                        static_cast<double>(detail::CeilDivide(mc, cfg.m_thread)) * fixed.a_panel_bytes;
                    const auto eval = EvaluateNone(local, mb, nb, slab, a_tile_bytes, b_tile_bytes, per_a, per_b_bytes,
                                                   for_k_compare, nm ? 1 : 0, true);
                    cost += static_cast<double>(count) * eval.cost;
                }
                if (cost < best.cost) {
                    best.cost      = cost;
                    best.prefer_nm = nm;
                    best.a_reuse   = DenseAReuseMode::SharedSlab;
                }
            }
            const double barrier =
                threads_ > cores_per_cl_ ? profile_.cross_cluster_barrier_sec : profile_.intra_cluster_barrier_sec;
            best.cost += static_cast<double>(2 * macros - 1) * barrier;
            return best;
        }
        const int64_t m_blocks     = fixed.m_blocks;
        const int64_t n_blocks     = fixed.n_blocks;
        const int64_t per_m_blocks = detail::CeilDivide(m_blocks, cfg.m_thread);
        const int64_t per_n_blocks = detail::CeilDivide(n_blocks, cfg.n_thread);
        const int64_t per_m        = Multiply(per_m_blocks, mb);
        const int64_t per_n        = Multiply(per_n_blocks, nb);
        const int64_t active_m     = detail::CeilDivide(m_blocks, per_m_blocks);
        const int64_t active_n     = detail::CeilDivide(n_blocks, per_n_blocks);
        const int64_t m_loops      = detail::CeilDivide(per_m, cfg.m_tile);
        const int64_t n_loops      = detail::CeilDivide(per_n, cfg.n_tile);
        const int64_t m_panels     = detail::CeilDivide(cfg.m_tile, mb);
        const int64_t n_panels     = detail::CeilDivide(cfg.n_tile, nb);

        const int64_t a_panel_bytes = fixed.a_panel_bytes;
        const int64_t metadata      = metadata_size_(cfg.m_tile, cfg.n_tile);
        const auto    placement     = placement_ ?
                                          placement_(a_tile_bytes, b_tile_bytes, metadata) :
                                          PlaceDenseStorage(a_tile_bytes, b_tile_bytes, metadata, tcm_size_, core_arch_id_);
        const bool    a_in_tcm      = placement.a_offset >= 0;
        const bool    b_in_tcm      = placement.b_offset >= 0;
        const bool    want_shared_a =
            cfg.a_reuse == DenseAReuseMode::SharedFull || cfg.a_reuse == DenseAReuseMode::SharedSlab;
        // Extending full-M None sharing beyond its legacy limit must not multiply a
        // full-M DDR fallback buffer by every worker. Tiled sharing bounds that scratch
        // by the slab; full-M sharing is admitted only when its A tile fits hardware TCM.
        if (!tiled_slab && want_shared_a && fixed.total_a_bytes > kDensePackedACacheBudget &&
            profile_.has_hardware_tcm && !a_in_tcm) {
            return {};
        }

        const double total_a_bytes = fixed.total_a_bytes;
        const double total_b_bytes = fixed.total_b_bytes;

        const double  flops_per_sec = flops_per_sec_;
        const double  ddr_bw        = ddr_bw_;
        const double  tcm_bw        = tcm_bw_;
        const double  cluster_l2_bw = cluster_l2_bw_;
        const double  pack_bw       = pack_bw_ * (options_.pack_row_aliasing ? kAliasPackBwScale : 1.0);
        const int64_t cores_per_cl  = cores_per_cl_;
        const int64_t l2_usable     = l2_usable_;
        const double  non_tcm_rate  = non_tcm_rate_;

        const double compute_ops = static_cast<double>(per_m) * static_cast<double>(per_n) * static_cast<double>(k_) *
                                   std::max(1.0, options_.ops_per_mnk);
        const double compute_time = compute_ops / flops_per_sec;

        const int64_t m_per_cl   = std::min(active_m, cores_per_cl);
        const int64_t n_per_cl   = std::max<int64_t>(1, std::min(active_n, cores_per_cl / m_per_cl));
        const int64_t clusters_m = detail::CeilDivide(active_m, m_per_cl);
        const bool    shared_a   = want_shared_a && active_n > 1;
        const double  a_rep =
            shared_a ? (1.0 + kSharedAReplication * static_cast<double>(active_n - 1)) : static_cast<double>(active_n);

        const bool    a_in_hw_tcm   = profile_.has_hardware_tcm && a_in_tcm;
        const bool    b_in_hw_tcm   = profile_.has_hardware_tcm && b_in_tcm;
        const int64_t distinct_a    = shared_a ? m_per_cl : std::min(active_m * active_n, cores_per_cl);
        const int64_t distinct_b    = n_per_cl;
        const int64_t a_l2_budget   = b_in_hw_tcm ? (l2_usable / distinct_a) : (l2_usable / (2 * distinct_a));
        const int64_t b_l2_budget   = a_in_hw_tcm ? (l2_usable / distinct_b) : (l2_usable / (2 * distinct_b));
        const bool    a_fits_l2     = a_in_hw_tcm || a_tile_bytes <= a_l2_budget;
        const bool    b_fits_l2     = b_in_hw_tcm || b_tile_bytes <= b_l2_budget;
        const int64_t inner_m_iters = m_panels * std::max<int64_t>(1, options_.b_reuse_per_m_block);
        const int64_t inner_a_mult  = (a_in_hw_tcm || a_panel_bytes <= a_l2_budget || n_panels == 1) ? 1 : n_panels;
        const int64_t inner_b_mult  = (b_fits_l2 || inner_m_iters == 1) ? 1 : inner_m_iters;

        const int64_t a_l1_budget = a_l1_budget_;
        const int64_t b_l1_budget = for_k_compare ? a_l1_budget_ : std::max(a_l1_budget_, fixed.b_panel_bytes);
        const bool    a_fits_l1   = a_tile_bytes <= a_l1_budget;
        const bool    b_fits_l1   = b_tile_bytes <= b_l1_budget;
        const int64_t inner_b_l1  = (b_fits_l1 || inner_m_iters == 1) ? 1 : inner_m_iters;

        const bool    has_outloop_im2col = options_.with_im2col && (active_n > 1 || n_loops > 1);
        const int64_t active_total       = active_m * active_n;
        const int64_t active_clusters    = detail::CeilDivide(active_total, cores_per_cl);
        const bool    outloop_in_l2 =
            for_k_compare && has_outloop_im2col &&
            total_a_bytes <= static_cast<double>(Multiply(profile_.cluster_l2_bytes, active_clusters));
        const double outloop_im2col_bytes = (has_outloop_im2col && !outloop_in_l2) ? (2.0 * total_a_bytes) : 0.0;
        const double outloop_im2col_l2_time =
            outloop_in_l2 ? ((2.0 * total_a_bytes) / (cluster_l2_bw * static_cast<double>(active_clusters))) : 0.0;
        const double eff_ddr_bw =
            for_k_compare ? std::min(ddr_bw, static_cast<double>(active_total) * kPerCoreDdrShare * ddr_bw) : ddr_bw;
        double im2col_extra_time = 0.0;
        if (for_k_compare && options_.with_im2col) {
            if (has_outloop_im2col) {
                // OutLoop im2col in L2 is already priced via `outloop_im2col_l2_time`; only add
                // parallel im2col overhead when the workspace spills to DDR.
                im2col_extra_time = outloop_in_l2 ? 0.0 : (total_a_bytes / (static_cast<double>(threads_) * pack_bw));
            } else {
                // InLoop im2col + pack performs both im2col gather and contiguous pack per worker.
                im2col_extra_time = per_a_bytes / pack_bw;
            }
        }
        const bool use_a_cache = !shared_a && options_.allow_a_cache && active_n == 1 &&
                                 DensePackedACacheBytes(a_tile_bytes, m_loops, n_loops) > 0;

        const bool allow_nm = options_.allow_nm && (b_in_tcm || (!profile_.has_hardware_tcm && b_fits_l2) || shared_a);

        Evaluation best;
        for (const bool nm : { false, true }) {
            if ((nm && !allow_nm) || (forced_order >= 0 && nm != (forced_order == 1))) {
                continue;
            }
            int64_t extra_a_tcm_copies = 0;
            int64_t b_tcm_copies       = 1;
            int64_t a_dram_passes      = 1;
            int64_t b_dram_passes      = 1;
            int64_t a_l2_passes        = 1;
            int64_t b_l2_passes        = 1;
            int64_t pack_a_passes      = 1;
            double  cache_dram_bytes   = 0.0;
            if (!nm) {
                extra_a_tcm_copies = (shared_a && a_in_hw_tcm) ? 1 : 0;
                b_tcm_copies       = n_loops == 1 ? 1 : m_loops;
                a_dram_passes      = ((n_loops == 1 || a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                b_dram_passes      = ((n_loops == 1 && b_fits_l2) ? 1 : m_loops) * inner_b_mult;
                a_l2_passes        = (n_loops == 1 || a_fits_l1) ? 1 : n_loops;
                b_l2_passes        = ((n_loops == 1 && b_fits_l1) ? 1 : m_loops) * inner_b_l1;
            } else {
                b_tcm_copies               = 1;
                b_dram_passes              = ((m_loops == 1 || b_fits_l2) ? 1 : m_loops) * inner_b_mult;
                b_l2_passes                = ((m_loops == 1 || b_fits_l1) ? 1 : m_loops) * inner_b_l1;
                a_l2_passes                = (m_loops == 1 && a_fits_l1) ? 1 : n_loops;
                const int64_t a_tcm_copies = m_loops == 1 ? 1 : n_loops;
                if (shared_a) {
                    a_dram_passes      = ((m_loops == 1 && a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                    extra_a_tcm_copies = a_in_hw_tcm ? a_tcm_copies : 0;
                } else if (use_a_cache) {
                    a_dram_passes = inner_a_mult;
                    if (per_a_bytes > static_cast<double>(a_l2_budget)) {
                        cache_dram_bytes = total_a_bytes * a_rep * static_cast<double>(n_loops);
                    }
                    extra_a_tcm_copies = a_in_hw_tcm ? std::max<int64_t>(0, a_tcm_copies - 1) : 0;
                } else {
                    pack_a_passes      = m_loops == 1 ? 1 : n_loops;
                    a_dram_passes      = ((m_loops == 1 && a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                    extra_a_tcm_copies = 0;
                }
            }

            const double pack_a_time = (shared_a ? (total_a_bytes / static_cast<double>(threads_)) :
                                                   (per_a_bytes * static_cast<double>(pack_a_passes))) /
                                       pack_bw;
            double b_repetitions =
                EffectiveBRep(active_m, clusters_m, per_b_bytes, b_dram_passes, fixed.full_a_bytes) * b_dram_passes;
            double a_repetitions = static_cast<double>(a_dram_passes);
            if (tiled_slab) {
                b_repetitions = 0.0;
                a_repetitions = 0.0;
                for (int64_t u = 0; u < active_m; ++u) {
                    const int64_t blocks = std::min(per_m_blocks, m_blocks - u * per_m_blocks);
                    const int64_t loops  = detail::CeilDivide(Multiply(blocks, mb), cfg.m_tile);
                    const int64_t bp =
                        (nm ? ((loops == 1 || b_fits_l2) ? 1 : loops) : ((n_loops == 1 && b_fits_l2) ? 1 : loops)) *
                        inner_b_mult;
                    const double weight =
                        EffectiveBRep(u + 1, detail::CeilDivide(u + 1, cores_per_cl), per_b_bytes, bp,
                                      fixed.full_a_bytes) -
                        EffectiveBRep(u, detail::CeilDivide(u, cores_per_cl), per_b_bytes, bp, fixed.full_a_bytes);
                    b_repetitions += weight * bp;
                    const int64_t ap =
                        (nm ? ((loops == 1 && a_fits_l2) ? 1 : n_loops) : ((n_loops == 1 || a_fits_l2) ? 1 : n_loops)) *
                        inner_a_mult;
                    a_repetitions += static_cast<double>(blocks) / m_blocks * ap;
                }
            }
            // Full-M sharing above the legacy 4 MiB limit must pay the same raw read,
            // packed write and pack barrier as K-chunked sharing. Preserve legacy None pricing below it.
            const bool    price_full_shared = shared_a && !tiled_slab && total_a_bytes > kDensePackedACacheBudget;
            const int64_t shared_l2         = tiled_slab ? l2_usable : Multiply(l2_usable, active_clusters);
            const bool    shared_in_l2      = total_a_bytes <= static_cast<double>(shared_l2);
            const bool    slab_read_in_l2 =
                tiled_slab && shared_in_l2 &&
                ((b_in_hw_tcm && n_loops == 1) ||
                 total_a_bytes + static_cast<double>(distinct_b) * per_b_bytes <= static_cast<double>(l2_usable));
            const double slab_read_ddr_frac =
                !slab_read_in_l2 ? 1.0 :
                                   static_cast<double>(active_clusters - 1) / static_cast<double>(active_clusters);
            const double shared_write =
                (tiled_slab || price_full_shared) ? total_a_bytes + (shared_in_l2 ? 0.0 : total_a_bytes) : 0.0;
            const double shared_barrier = price_full_shared ?
                                              (threads_ > cores_per_cl ? profile_.cross_cluster_barrier_sec :
                                                                         profile_.intra_cluster_barrier_sec) :
                                              0.0;
            const double dram_bytes     = shared_write + total_a_bytes * a_rep * a_repetitions * slab_read_ddr_frac +
                                      total_b_bytes * b_repetitions + outloop_im2col_bytes + cache_dram_bytes;
            const double dram_time = dram_bytes / eff_ddr_bw + outloop_im2col_l2_time;

            double mem_time = dram_time;
            if (!profile_.has_hardware_tcm || (for_k_compare && tcm_size_ <= 0)) {
                const double agg_l2_bw = cluster_l2_bw * static_cast<double>(active_clusters);
                const double l2_bytes =
                    total_a_bytes * static_cast<double>(active_n) * static_cast<double>(a_l2_passes) +
                    total_b_bytes * static_cast<double>(active_m) * static_cast<double>(b_l2_passes);
                mem_time = std::max(dram_time, l2_bytes / agg_l2_bw);
            } else if (slab_read_in_l2) {
                const double agg_l2_bw    = cluster_l2_bw * static_cast<double>(active_clusters);
                const double slab_l2_time = (total_a_bytes * (1.0 + a_rep * a_repetitions)) / std::max(1.0, agg_l2_bw);
                mem_time                  = std::max(dram_time, slab_l2_time);
            }

            double tcm_time     = 0.0;
            double non_tcm_time = 0.0;
            if (tcm_size_ > 0) {
                if (a_in_tcm) {
                    tcm_time += per_a_bytes * static_cast<double>(extra_a_tcm_copies) / tcm_bw;
                } else {
                    non_tcm_time += per_a_bytes * static_cast<double>(per_n_blocks) * non_tcm_rate;
                }
                if (b_in_tcm) {
                    tcm_time += per_b_bytes * static_cast<double>(b_tcm_copies) / tcm_bw;
                } else {
                    const int64_t b_reads = per_m_blocks * std::max<int64_t>(1, options_.b_reuse_per_m_block);
                    non_tcm_time += per_b_bytes * static_cast<double>(b_reads) * non_tcm_rate;
                }
            }
            if (for_k_compare) {
                // Scale non-TCM L2 streaming stall by the micro-kernel's compute-to-L2 BW demand ratio:
                // high-TOP matrix cores (IME1/IME2) stall near 1.0x, while low-FLOP RVV hides most L2 latency.
                const double kernel_bw_demand = flops_per_sec * static_cast<double>(options_.element_bytes) *
                                                static_cast<double>(mb + nb) /
                                                std::max(1.0, 2.0 * static_cast<double>(mb * nb));
                const double stall_scale = std::min(1.0, kernel_bw_demand / std::max(1.0, l2_bw_));
                tcm_time += non_tcm_time * stall_scale;
            } else {
                tcm_time += non_tcm_time;
            }

            const double roofline = std::max(compute_time, mem_time) +
                                    kSecondaryRoofline * std::min(compute_time, mem_time) + pack_a_time +
                                    im2col_extra_time + tcm_time + shared_barrier;
            if (roofline < best.cost) {
                best.cost      = roofline;
                best.prefer_nm = nm;
                best.a_reuse   = tiled_slab          ? DenseAReuseMode::SharedSlab :
                                 shared_a            ? DenseAReuseMode::SharedFull :
                                 (nm && use_a_cache) ? DenseAReuseMode::WorkerTile :
                                                       DenseAReuseMode::None;
            }
        }

        const int64_t used       = (a_in_tcm || b_in_tcm) ? std::max(a_in_tcm ? placement.a_offset + a_tile_bytes : 0,
                                                               b_in_tcm ? placement.b_offset + b_tile_bytes : 0) :
                                                            0;
        const int64_t unused_tcm = profile_.has_hardware_tcm ? std::max<int64_t>(0, placement.data_capacity - used) : 0;
        best.cost += static_cast<double>(m_loops * n_loops) * kLoopLaunchTieSec +
                     static_cast<double>(unused_tcm) * kUnusedTcmTieSec;
        return best;
    }

    // Unified Roofline evaluator for K-chunked execution (`SeqK`: split_k == 1,
    // `SplitK`: split_k >= 2). Uses PlaceDenseStorageWithAcc for conservative
    // non-overlapping residency and models L2 working sets on !has_hardware_tcm.
    Evaluation EvaluateKChunked(const MatMulTileConfig & cfg,
                                int64_t                  mb,
                                int64_t                  nb,
                                const KChunkFixed &      fixed,
                                int64_t                  a_chunk_bytes,
                                int64_t                  b_chunk_bytes,
                                int64_t                  a_chunk_panel_bytes,
                                double                   per_a_bytes,
                                double                   per_b_bytes) const {
        const int64_t k_align  = fixed.k_align;
        const int64_t m_blocks = fixed.m_blocks;
        const int64_t n_blocks = fixed.n_blocks;
        const int64_t k_blocks = fixed.k_blocks;
        const int64_t split_k  = std::max<int64_t>(1, cfg.split_k);
        const int64_t macro_mc = (split_k > 1 && cfg.m_macro > 0) ?
                                     std::min(m_blocks, detail::CeilDivide(cfg.m_macro, mb)) :
                                 (split_k == 1 && cfg.shared_a_m_macro > 0) ?
                                     std::min(m_blocks, detail::CeilDivide(cfg.shared_a_m_macro, mb)) :
                                     m_blocks;
        const int64_t macro_nc =
            (split_k > 1 && cfg.n_macro > 0) ? std::min(n_blocks, detail::CeilDivide(cfg.n_macro, nb)) : n_blocks;
        const int64_t m_macros         = detail::CeilDivide(m_blocks, macro_mc);
        const int64_t n_macros         = detail::CeilDivide(n_blocks, macro_nc);
        const int64_t num_macros       = Multiply(m_macros, n_macros);
        const int64_t per_m_blocks_mac = detail::CeilDivide(macro_mc, cfg.m_thread);
        const int64_t per_n_blocks_mac = detail::CeilDivide(macro_nc, cfg.n_thread);
        const int64_t tail_mc          = m_blocks - (m_macros - 1) * macro_mc;
        const int64_t tail_nc          = n_blocks - (n_macros - 1) * macro_nc;
        const int64_t per_m_blocks =
            Multiply(m_macros - 1, per_m_blocks_mac) + detail::CeilDivide(tail_mc, cfg.m_thread);
        const int64_t per_n_blocks =
            Multiply(n_macros - 1, per_n_blocks_mac) + detail::CeilDivide(tail_nc, cfg.n_thread);
        const int64_t per_k_blocks = detail::CeilDivide(k_blocks, split_k);
        const int64_t per_m        = Multiply(per_m_blocks, mb);
        const int64_t per_n        = Multiply(per_n_blocks, nb);
        const int64_t per_k        = std::min(k_, Multiply(per_k_blocks, k_align));
        const int64_t active_m     = detail::CeilDivide(macro_mc, per_m_blocks_mac);
        const int64_t active_n     = detail::CeilDivide(macro_nc, per_n_blocks_mac);
        // Runtime GetDenseWorkerRange uses balanced PartitionStart(k_blocks, k_tid, split_k),
        // so every split gets >= 1 block whenever split_k <= k_blocks.
        const int64_t active_k     = std::min(k_blocks, split_k);
        const int64_t active_total = active_m * active_n * active_k;
        const int64_t m_loops_mac  = detail::CeilDivide(Multiply(per_m_blocks_mac, mb), cfg.m_tile);
        const int64_t n_loops_mac  = detail::CeilDivide(Multiply(per_n_blocks_mac, nb), cfg.n_tile);
        const int64_t m_loops      = Multiply(m_macros - 1, m_loops_mac) +
                                detail::CeilDivide(Multiply(detail::CeilDivide(tail_mc, cfg.m_thread), mb), cfg.m_tile);
        const int64_t n_loops = Multiply(n_macros - 1, n_loops_mac) +
                                detail::CeilDivide(Multiply(detail::CeilDivide(tail_nc, cfg.n_thread), nb), cfg.n_tile);
        if (cfg.shared_a_m_macro > 0) {
            per_a_bytes = static_cast<double>(tile_a_to_tcm_size_(per_m, per_k));
        }
        const int64_t m_panels = detail::CeilDivide(cfg.m_tile, mb);
        const int64_t n_panels = detail::CeilDivide(cfg.n_tile, nb);

        const int64_t k_tile       = std::min(per_k, std::max(k_align, cfg.k_tile));
        const int64_t num_k_chunks = detail::CeilDivide(per_k, k_tile);

        const int64_t acc_bytes = TileAccBytes(cfg.m_tile, cfg.n_tile, mb, nb);
        const int64_t metadata  = metadata_size_(cfg.m_tile, cfg.n_tile);
        const auto    placement =
            PlaceDenseStorageWithAcc(a_chunk_bytes, b_chunk_bytes, acc_bytes, metadata, tcm_size_, core_arch_id_);
        const bool a_in_tcm   = placement.a_offset >= 0;
        const bool b_in_tcm   = placement.b_offset >= 0;
        const bool acc_in_tcm = placement.acc_offset >= 0;

        const double total_a_bytes = fixed.total_a_bytes;
        const double total_b_bytes = fixed.total_b_bytes;

        const double  flops_per_sec = flops_per_sec_;
        const double  ddr_bw        = ddr_bw_;
        const double  tcm_bw        = tcm_bw_;
        const double  l2_bw         = l2_bw_;
        const double  cluster_l2_bw = cluster_l2_bw_;
        const double  pack_bw       = pack_bw_ * (options_.pack_row_aliasing ? kAliasPackBwScale : 1.0);
        const int64_t cores_per_cl  = cores_per_cl_;
        const int64_t l2_usable     = l2_usable_;
        const double  non_tcm_rate  = non_tcm_rate_;

        const double compute_ops = static_cast<double>(per_m) * static_cast<double>(per_n) *
                                   static_cast<double>(per_k) * std::max(1.0, options_.ops_per_mnk);
        const double compute_time = compute_ops / flops_per_sec;

        // Under K-blocking, each (m_tile, n_tile) iterates over K-chunks with
        // tile-local C_acc resident (per-worker a_cache is disabled).
        // Replication across workers: each distinct (m_tid, k_tid) reads its A slice
        // once per active_n; each distinct (n_tid, k_tid) shares B across cluster M workers.
        const int64_t m_per_cl   = std::min(active_m, cores_per_cl);
        const int64_t n_per_cl   = std::max<int64_t>(1, std::min(active_n, cores_per_cl / m_per_cl));
        const int64_t k_per_cl   = std::max<int64_t>(1, std::min(active_k, cores_per_cl / (m_per_cl * n_per_cl)));
        const int64_t clusters_m = detail::CeilDivide(active_m, m_per_cl);
        const double  a_rep      = static_cast<double>(active_n);

        const bool    a_in_hw_tcm   = profile_.has_hardware_tcm && a_in_tcm;
        const bool    b_in_hw_tcm   = profile_.has_hardware_tcm && b_in_tcm;
        const bool    acc_in_hw_tcm = profile_.has_hardware_tcm && acc_in_tcm;
        const int64_t distinct_cl   = std::min(active_total, cores_per_cl);
        const int64_t distinct_a    = distinct_cl;
        const int64_t distinct_b    = std::min(n_per_cl * k_per_cl, cores_per_cl);
        const int64_t acc_l2_bytes  = acc_in_hw_tcm ? 0 : Multiply(distinct_cl, acc_bytes);
        const int64_t a_l2_bytes    = a_in_hw_tcm ? 0 : Multiply(distinct_a, a_chunk_bytes);
        const int64_t b_l2_bytes    = b_in_hw_tcm ? 0 : Multiply(distinct_b, b_chunk_bytes);
        const int64_t chunk_l2_ws   = acc_l2_bytes + a_l2_bytes + b_l2_bytes;
        const int64_t avail_l2      = std::max<int64_t>(1, l2_usable - acc_l2_bytes);
        const int64_t a_l2_budget   = b_in_hw_tcm ? (avail_l2 / distinct_a) : (avail_l2 / (2 * distinct_a));
        const int64_t b_l2_budget   = a_in_hw_tcm ? (avail_l2 / distinct_b) : (avail_l2 / (2 * distinct_b));
        const bool    a_fits_l2     = a_in_hw_tcm || a_chunk_bytes <= a_l2_budget;
        const bool    b_fits_l2     = b_in_hw_tcm || b_chunk_bytes <= b_l2_budget;
        const int64_t inner_m_iters = m_panels * std::max<int64_t>(1, options_.b_reuse_per_m_block);
        const int64_t inner_a_mult =
            (a_in_hw_tcm || a_chunk_panel_bytes <= a_l2_budget || n_panels == 1) ? 1 : n_panels;
        const int64_t inner_b_mult = (b_fits_l2 || inner_m_iters == 1) ? 1 : inner_m_iters;

        const int64_t a_l1_budget = a_l1_budget_;
        const int64_t b_l1_budget = a_l1_budget_;
        const bool    a_fits_l1   = a_chunk_bytes <= a_l1_budget;
        const bool    b_fits_l1   = b_chunk_bytes <= b_l1_budget;
        const int64_t inner_b_l1  = (b_fits_l1 || inner_m_iters == 1) ? 1 : inner_m_iters;

        // Under fused_im2col_kslice, K-blocking packs directly from NHWC with 0 OutLoop im2col DDR workspace!
        const double outloop_im2col_bytes =
            (options_.with_im2col && !options_.fused_im2col_kslice && (active_n > 1 || n_loops > 1)) ?
                (2.0 * total_a_bytes) :
                0.0;

        // Loop order is outer (mi, ni) -> inner k_chunk:
        // Without shared_a: A is packed once per (mi, ni, k_chunk) => pack_a_passes = n_loops.
        // With shared_a: A is packed once over full contiguous K, then K-chunks are copied into TCM (or read directly).
        // B is copied once per (mi, ni, k_chunk) => b_tcm_copies = m_loops.
        const int64_t pack_a_passes       = n_loops;
        const int64_t b_tcm_copies        = m_loops;
        const double  b_stream_per_n_loop = per_b_bytes / static_cast<double>(std::max<int64_t>(1, n_loops));
        const double  a_stream_per_m_loop = per_a_bytes / static_cast<double>(std::max<int64_t>(1, m_loops));
        const bool    per_a_fits_l2       = (per_a_bytes + b_stream_per_n_loop) <= static_cast<double>(a_l2_budget);
        const bool    per_b_fits_l2       = (per_b_bytes + a_stream_per_m_loop) <= static_cast<double>(b_l2_budget);
        const int64_t a_dram_passes       = ((n_loops == 1 || per_a_fits_l2) ? 1 : n_loops) * inner_a_mult;
        const int64_t b_dram_passes       = ((m_loops == 1 || per_b_fits_l2) ? 1 : m_loops) * inner_b_mult;
        const int64_t a_l2_passes         = (n_loops == 1 || a_fits_l1) ? 1 : n_loops;
        const int64_t b_l2_passes         = ((m_loops == 1 && b_fits_l1) ? 1 : m_loops) * inner_b_l1;

        const double  eff_ddr_bw      = std::min(ddr_bw, static_cast<double>(active_total) * kPerCoreDdrShare * ddr_bw);
        const int64_t active_clusters = detail::CeilDivide(active_total, cores_per_cl);
        const double  eff_l2_bw       = std::min(l2_bw, cluster_l2_bw / static_cast<double>(distinct_cl));

        // Accumulator load/store across K-chunks: stays in TCM when placed, stays in L1/L2 when
        // the per-cluster non-TCM K-chunk working set (`acc + a + b`) fits inside shared L2;
        // otherwise spills to shared SoC DDR and competes for `eff_ddr_bw`.
        const int64_t acc_passes = (split_k > 1) ? std::max<int64_t>(0, 2 * (num_k_chunks - 1)) : (2 * num_k_chunks);
        const double  acc_chunk_traffic =
            static_cast<double>(m_loops * n_loops) * static_cast<double>(acc_bytes) * static_cast<double>(acc_passes);
        double acc_time       = 0.0;
        double acc_dram_bytes = 0.0;
        if (acc_in_hw_tcm || acc_bytes <= a_l1_budget) {
            acc_time = acc_chunk_traffic / std::max(1.0, tcm_bw);
        } else if (chunk_l2_ws <= l2_usable) {
            acc_time = acc_chunk_traffic / std::max(1.0, eff_l2_bw);
        } else {
            acc_dram_bytes = static_cast<double>(active_total) * acc_chunk_traffic;
        }

        // Outer K-chunk dispatch + per-micro-tile K-chunk restart overhead scaled by core throughput
        // (~10 ns on IME2/IME1 matrix engines, ~30-50 ns on RVV FP16/FP32 micro-kernels).
        const int64_t micro_tile_restarts =
            Multiply(Multiply(per_m_blocks, per_n_blocks), std::max<int64_t>(0, num_k_chunks - 1));
        const double micro_tile_restart_sec = std::clamp(kMicroTileRestartFlops / flops_per_sec, 1.0e-8, 6.0e-8);
        const double dispatch_time = static_cast<double>(m_loops * n_loops * num_k_chunks) * kChunkDispatchSec +
                                     static_cast<double>(micro_tile_restarts) * micro_tile_restart_sec;

        double base_tcm_time = 0.0;
        double non_tcm_time  = 0.0;
        if (tcm_size_ > 0) {
            if (!a_in_tcm) {
                non_tcm_time += per_a_bytes * static_cast<double>(per_n_blocks) * non_tcm_rate;
            }
            if (b_in_tcm) {
                base_tcm_time += per_b_bytes * static_cast<double>(b_tcm_copies) / tcm_bw;
            } else {
                const int64_t b_reads = per_m_blocks * std::max<int64_t>(1, options_.b_reuse_per_m_block);
                non_tcm_time += per_b_bytes * static_cast<double>(b_reads) * non_tcm_rate;
            }
        }
        {
            const double kernel_bw_demand = flops_per_sec * static_cast<double>(options_.element_bytes) *
                                            static_cast<double>(mb + nb) /
                                            std::max(1.0, 2.0 * static_cast<double>(mb * nb));
            const double stall_scale = std::min(1.0, kernel_bw_demand / std::max(1.0, l2_bw));
            base_tcm_time += non_tcm_time * stall_scale;
        }

        // Split-K Phase 2: barrier + parallel partial write/read + reduction.
        // Under tiled Split-K (`num_macros > 1`), double-buffered L2-sized partials
        // keep 1 barrier per macro-block with zero WAR race while bounding workspace.
        const int64_t total_clusters = detail::CeilDivide(threads_, cores_per_cl);
        const double  barrier_sec =
            (total_clusters > 1) ? profile_.cross_cluster_barrier_sec : profile_.intra_cluster_barrier_sec;
        double splitk_phase2_cost = 0.0;
        if (split_k > 1) {
            const int64_t acc_tiles_per_m = std::max<int64_t>(1, options_.acc_tiles_per_m_block);
            const int64_t macro_out_tiles = Multiply(Multiply(macro_mc, acc_tiles_per_m), macro_nc);
            const int64_t macro_per_split = Align(Multiply(macro_out_tiles, options_.acc_tile_bytes));
            const int64_t macro_buf_bytes = Multiply(split_k, macro_per_split);
            const int64_t phys_partials   = Multiply(num_macros > 1 ? int64_t{ 2 } : int64_t{ 1 }, macro_buf_bytes);
            if (phys_partials > options_.split_k_partials_budget) {
                return {};
            }
            const int64_t total_out_acc_tiles = Multiply(Multiply(m_blocks, acc_tiles_per_m), n_blocks);
            const int64_t logical_partials =
                Multiply(split_k, Align(Multiply(total_out_acc_tiles, options_.acc_tile_bytes)));
            const bool partials_in_single_l2 =
                (active_clusters == 1) &&
                (num_macros > 1 ? (phys_partials <= l2_usable) : (macro_buf_bytes <= l2_usable / 2));
            const bool partials_in_cross_l2 = (active_clusters > 1) && (num_macros > 1) && (phys_partials <= l2_usable);
            const double partial_bw         = partials_in_single_l2 ? cluster_l2_bw :
                                              partials_in_cross_l2  ? (0.5 * cluster_l2_bw) :
                                                                      ddr_bw;
            // Write partials in Phase 1 + read partials in Phase 2 across all macro-blocks.
            const double partial_io_time    = (2.0 * static_cast<double>(logical_partials)) / std::max(1.0, partial_bw);
            const double reduce_ops         = static_cast<double>(logical_partials / 4);
            const double reduce_time =
                reduce_ops / (static_cast<double>(threads_) * std::max(1.0, profile_.per_core_flops_per_sec));
            const double finalize_dispatch =
                static_cast<double>(Multiply(num_macros, detail::CeilDivide(macro_out_tiles, threads_))) *
                kChunkDispatchSec;
            // Account for Phase-1 sync barrier plus fixed Phase-2 reduction launch/join per macro-block.
            constexpr double kSplitKPhase2LaunchSec = 3.0e-6;
            splitk_phase2_cost = static_cast<double>(num_macros) * (barrier_sec + kSplitKPhase2LaunchSec) +
                                 std::max(partial_io_time, reduce_time) + finalize_dispatch;
        }

        const int64_t used       = std::max({ a_in_tcm ? placement.a_offset + a_chunk_bytes : int64_t{ 0 },
                                        b_in_tcm ? placement.b_offset + b_chunk_bytes : int64_t{ 0 },
                                        acc_in_tcm ? placement.acc_offset + acc_bytes : int64_t{ 0 } });
              const int64_t unused_tcm = profile_.has_hardware_tcm ? std::max<int64_t>(0, placement.data_capacity - used) : 0;
        const double  tie_cost   = static_cast<double>(m_loops * n_loops) * kLoopLaunchTieSec +
                                static_cast<double>(unused_tcm) * kUnusedTcmTieSec;

        double b_dram_repetitions =
            EffectiveBRep(active_m, clusters_m, per_b_bytes, b_dram_passes, total_a_bytes) * b_dram_passes;
        double shared_a_dram_passes = static_cast<double>(a_dram_passes);
        if (cfg.shared_a_m_macro > 0) {
            b_dram_repetitions   = 0.0;
            shared_a_dram_passes = 0.0;
            for (const bool tail : { false, true }) {
                const int64_t count     = tail ? 1 : m_macros - 1;
                const int64_t mc        = tail ? tail_mc : macro_mc;
                const int64_t per_mc    = detail::CeilDivide(mc, cfg.m_thread);
                const int64_t workers_m = detail::CeilDivide(mc, per_mc);
                // Match GetDenseMacroWorkerRange's ceil-sized chunks, including idle tail workers.
                for (int64_t u = 0; u < workers_m; ++u) {
                    const int64_t rows            = Multiply(std::min(per_mc, mc - u * per_mc), mb);
                    const int64_t loops           = detail::CeilDivide(rows, cfg.m_tile);
                    const double  worker_a        = static_cast<double>(tile_a_to_tcm_size_(rows, per_k));
                    const bool    b_resident      = per_b_bytes + worker_a / loops <= b_l2_budget;
                    const int64_t passes          = ((loops == 1 || b_resident) ? 1 : loops) * inner_b_mult;
                    const int64_t clusters_before = detail::CeilDivide(u, cores_per_cl);
                    const int64_t clusters_after  = detail::CeilDivide(u + 1, cores_per_cl);
                    const double  weight = EffectiveBRep(u + 1, clusters_after, per_b_bytes, passes, total_a_bytes) -
                                          EffectiveBRep(u, clusters_before, per_b_bytes, passes, total_a_bytes);
                    b_dram_repetitions += static_cast<double>(count) * weight * passes;
                    const bool a_resident = worker_a + b_stream_per_n_loop <= a_l2_budget;
                    shared_a_dram_passes += static_cast<double>(count * rows) / (m_blocks * mb) *
                                            ((n_loops == 1 || a_resident) ? 1 : n_loops) * inner_a_mult;
                }
            }
        }
        // Compete on-the-fly K-slice packing (`DenseAReuseMode::None`) against full-K
        // pre-packed A reuse (`SharedFull` / `SharedSlab` / `WorkerTile`).
        // Avoid enabling shared-A K-chunking on low-FLOP RVV FP32 hardware-TCM targets
        // where full-K `None` already hides B DDR traffic behind the FMA pipeline.
        const bool    fp32_hw_tcm_skip    = profile_.has_hardware_tcm && options_.element_bytes >= 4;
        const int64_t a_row               = tile_a_to_tcm_size_(mb, k_);
        const int64_t tile_a_full_k_bytes = tile_a_to_tcm_size_(cfg.m_tile, k_);
        // Replace already-eligible full-A sharing with a bounded private tile on single-N grids.
        // Outside that eligibility, only add caching for full-A pressure or alias-safe packing.
        const bool    tile_cache_benefit  = total_a_bytes > options_.shared_a_budget || options_.pack_row_aliasing;
        const bool    can_worker_tile =
            !options_.with_im2col && !fp32_hw_tcm_skip && cfg.shared_a_m_macro == 0 && active_n == 1 && split_k == 1 &&
            options_.allow_a_tile_cache && tile_a_full_k_bytes <= options_.shared_a_budget / threads_ &&
            ((options_.allow_k_shared_packed_a && total_a_bytes <= options_.shared_a_budget) || tile_cache_benefit);
        const bool shared_budget_ok = macro_mc <= options_.shared_a_budget / std::max<int64_t>(1, a_row);
        const bool can_shared_a     = !options_.with_im2col && !fp32_hw_tcm_skip && options_.allow_k_shared_packed_a &&
                                  shared_budget_ok && (active_n > 1 || split_k > 1 || !options_.allow_a_tile_cache);
        std::array<DenseAReuseMode, 2> reuse_modes{};
        size_t                         reuse_count = 0;
        if (cfg.shared_a_m_macro > 0) {
            if (can_shared_a && active_n > 1 && split_k == 1) {
                reuse_modes[reuse_count++] = DenseAReuseMode::SharedSlab;
            }
        } else {
            reuse_modes[reuse_count++] = DenseAReuseMode::None;
            if (can_worker_tile) {
                reuse_modes[reuse_count++] = DenseAReuseMode::WorkerTile;
            } else if (can_shared_a) {
                reuse_modes[reuse_count++] = DenseAReuseMode::SharedFull;
            }
        }
        Evaluation best;
        for (size_t r = 0; r < reuse_count; ++r) {
            const DenseAReuseMode reuse_mode   = reuse_modes[r];
            double                pack_a_time  = 0.0;
            double                a_copy_time  = 0.0;
            double                sh_barrier   = 0.0;
            double                a_dram_bytes = 0.0;
            if (reuse_mode == DenseAReuseMode::None) {
                const double eff_pack_bw = options_.fused_im2col_kslice ?
                                               (0.42 * pack_bw / std::sqrt(static_cast<double>(active_k))) :
                                               ((k_tile < k_) ? (0.65 * pack_bw) : pack_bw);
                pack_a_time  = (per_a_bytes * static_cast<double>(pack_a_passes)) / std::max(1.0, eff_pack_bw);
                a_dram_bytes = total_a_bytes * a_rep * static_cast<double>(a_dram_passes);
                // When private packed A_chunk spills out of TCM and overflows cluster L2,
                // PackAChunk's scratch write + kernel read spill to DDR.
                if (!a_in_hw_tcm && chunk_l2_ws > l2_usable) {
                    a_dram_bytes += 2.0 * total_a_bytes * a_rep * static_cast<double>(n_loops);
                }
            } else {
                const bool needs_sync = reuse_mode != DenseAReuseMode::WorkerTile && (active_n > 1 || split_k > 1);
                pack_a_time           = (needs_sync ? (total_a_bytes / static_cast<double>(threads_)) : per_a_bytes) /
                              std::max(1.0, pack_bw);
                if (a_in_hw_tcm) {
                    a_copy_time = (per_a_bytes * static_cast<double>(n_loops)) / std::max(1.0, tcm_bw);
                }
                if (needs_sync) {
                    sh_barrier = static_cast<double>(split_k > 1 ? m_macros : 2 * m_macros - 1) * barrier_sec;
                }
                const double  sh_working_set = needs_sync ? static_cast<double>(macro_mc) * a_row :
                                                            static_cast<double>(tile_a_full_k_bytes) * distinct_cl;
                const int64_t sh_l2_budget   = (needs_sync && reuse_mode == DenseAReuseMode::SharedFull) ?
                                                   Multiply(l2_usable, active_clusters) :
                                                   l2_usable;
                const bool    sh_a_in_l2     = sh_working_set <= static_cast<double>(sh_l2_budget);
                const bool    slab_read_in_l2 =
                    reuse_mode == DenseAReuseMode::SharedSlab && sh_a_in_l2 &&
                    ((b_in_hw_tcm && n_loops == 1 && m_loops_mac == 1) ||
                     sh_working_set + static_cast<double>(distinct_b) * per_b_bytes <= static_cast<double>(l2_usable));
                const double slab_read_ddr_frac =
                    !slab_read_in_l2 ? 1.0 :
                                       static_cast<double>(active_clusters - 1) / static_cast<double>(active_clusters);
                const double a_sh_rep =
                    needs_sync ? (1.0 + kSharedAReplication * static_cast<double>(active_n - 1)) : 1.0;
                // Read raw A once + write packed shared A (if > L2) + read packed A per N-loop
                // (discounted from DDR when an L2-resident slab stays in cluster L2).
                a_dram_bytes = total_a_bytes + (sh_a_in_l2 ? 0.0 : total_a_bytes) +
                               total_a_bytes * a_sh_rep * shared_a_dram_passes * slab_read_ddr_frac;
            }

            const double dram_bytes =
                a_dram_bytes + total_b_bytes * b_dram_repetitions + outloop_im2col_bytes + acc_dram_bytes;
            const double dram_time = dram_bytes / eff_ddr_bw;

            double mem_time = dram_time;
            if (!profile_.has_hardware_tcm || tcm_size_ <= 0) {
                const double agg_l2_bw = cluster_l2_bw * static_cast<double>(active_clusters);
                const double l2_bytes =
                    total_a_bytes * static_cast<double>(active_n) * static_cast<double>(a_l2_passes) +
                    total_b_bytes * static_cast<double>(active_m) * static_cast<double>(b_l2_passes);
                mem_time = std::max(dram_time, l2_bytes / agg_l2_bw);
            } else if (reuse_mode == DenseAReuseMode::SharedSlab &&
                       static_cast<double>(macro_mc) * a_row <= static_cast<double>(l2_usable)) {
                const double agg_l2_bw = cluster_l2_bw * static_cast<double>(active_clusters);
                const double a_sh_rep  = 1.0 + kSharedAReplication * static_cast<double>(active_n - 1);
                const double slab_l2_time =
                    (total_a_bytes * (1.0 + a_sh_rep * shared_a_dram_passes)) / std::max(1.0, agg_l2_bw);
                mem_time = std::max(dram_time, slab_l2_time);
            }

            const double total_cost =
                std::max(compute_time, mem_time) + kSecondaryRoofline * std::min(compute_time, mem_time) + pack_a_time +
                base_tcm_time + a_copy_time + sh_barrier + acc_time + dispatch_time + splitk_phase2_cost + tie_cost;
            if (total_cost < best.cost) {
                best.cost      = total_cost;
                best.prefer_nm = false;
                best.a_reuse   = reuse_mode;
            }
        }
        return best;
    }

    int64_t                                    m_{ 0 };
    int64_t                                    n_{ 0 };
    int64_t                                    k_{ 0 };
    int64_t                                    threads_{ 1 };
    int64_t                                    tcm_size_{ 0 };
    MatMulTileAnalysis::tile_to_tcm_size_func  tile_a_to_tcm_size_{ nullptr };
    MatMulTileAnalysis::tile_to_tcm_size_func  tile_b_to_tcm_size_{ nullptr };
    SpineCoreArchID                            core_arch_id_;
    DenseMetadataSize                          metadata_size_;
    MatMulTileAnalysis::storage_placement_func placement_;
    DenseAnalysisOptions                       options_;
    ::spacemit::core::TargetHardwareProfile    profile_;
    double                                     flops_per_sec_{ 1.0 };
    double                                     ddr_bw_{ 1.0 };
    double                                     tcm_bw_{ 1.0 };
    double                                     l2_bw_{ 1.0 };
    double                                     cluster_l2_bw_{ 1.0 };
    double                                     pack_bw_{ 1.0 };
    int64_t                                    cores_per_cl_{ 1 };
    int64_t                                    l2_usable_{ 1 };
    int64_t                                    a_l1_budget_{ 1 };
    double                                     non_tcm_rate_{ 0.0 };
};

MatMulTileAnalysis::MatMulTileAnalysis(int64_t                        m,
                                       int64_t                        n,
                                       int64_t                        k,
                                       int64_t                        threads,
                                       const tile_to_tcm_size_func &  tile_a_to_tcm_size,
                                       const tile_to_tcm_size_func &  tile_b_to_tcm_size,
                                       const int64_t                  tcm_size,
                                       const SpineCoreArchID          core_arch_id,
                                       const DenseMetadataSize &      metadata_size,
                                       const storage_placement_func & placement,
                                       const DenseAnalysisOptions &   options) :
    m_(m),
    n_(n),
    k_(k),
    threads_(threads) {
    impl_ = new MatMulTileAnalysisImpl(m, n, k, threads, tile_a_to_tcm_size, tile_b_to_tcm_size, tcm_size, core_arch_id,
                                       metadata_size, placement, options);
}

MatMulTileAnalysis::~MatMulTileAnalysis() {
    delete impl_;
    impl_ = nullptr;
}

void MatMulTileAnalysis::BestTileConfig(MatMulTileConfig & tile_config) {
    const int64_t mb = tile_config.m_tile;
    const int64_t nb = tile_config.n_tile;
    if (m_ <= 0 || n_ <= 0 || k_ <= 0 || mb <= 0 || nb <= 0 || threads_ <= 0) {
        tile_config.m_thread  = 1;
        tile_config.n_thread  = std::max<int64_t>(1, threads_);
        tile_config.split_k   = 1;
        tile_config.k_mode    = DenseKMode::None;
        tile_config.k_tile    = k_;
        tile_config.prefer_nm = false;
        return;
    }

    const int64_t m_blocks = detail::CeilDivide(m_, mb);
    const int64_t n_blocks = detail::CeilDivide(n_, nb);
    const int64_t k_align  = std::max<int64_t>(1, impl_->options_.k_align);
    const int64_t k_blocks = detail::CeilDivide(k_, k_align);

    std::vector<std::pair<int64_t, int64_t>> grids;
    auto                                     add_grid = [&](int64_t mt, int64_t nt) {
        if (mt <= 0 || nt <= 0 || mt > threads_ / nt) {
            return;
        }
        const std::pair<int64_t, int64_t> pair{ mt, nt };
        if (std::find(grids.begin(), grids.end(), pair) == grids.end()) {
            grids.push_back(pair);
        }
    };
    if (impl_->options_.allow_2d_grid) {
        for (int64_t mt = 1; mt <= threads_; ++mt) {
            if (threads_ % mt == 0) {
                add_grid(mt, threads_ / mt);
            }
        }
        const int64_t mt_cap = std::min(m_blocks, threads_);
        add_grid(mt_cap, std::min(n_blocks, std::max<int64_t>(1, threads_ / mt_cap)));
        const int64_t nt_cap = std::min(n_blocks, threads_);
        add_grid(std::min(m_blocks, std::max<int64_t>(1, threads_ / nt_cap)), nt_cap);
    } else {
        add_grid(threads_, 1);
        add_grid(1, threads_);
    }

    auto collect_tiles = [&](int64_t step, int64_t limit, int64_t k_dim, const tile_to_tcm_size_func & size_fn) {
        std::vector<int64_t> values;
        if (step <= 0 || limit <= 0) {
            return values;
        }
        auto push = [&](int64_t v) {
            if (v > 0 && v <= limit) {
                values.push_back(v);
            }
        };
        const int64_t max_mult = limit / step;
        push(step);
        push(limit);
        if (impl_->tcm_size_ > 0) {
            constexpr int64_t kLinearLimit = 16;
            const int64_t     linear_cap   = std::min(max_mult, kLinearLimit);
            bool              capped_early = false;
            for (int64_t mult = 1; mult <= linear_cap; ++mult) {
                const int64_t v = mult * step;
                if (size_fn(v, k_dim) > impl_->tcm_size_) {
                    capped_early = true;
                    break;
                }
                push(v);
            }
            if (!capped_early && max_mult > kLinearLimit) {
                int64_t lo = kLinearLimit, hi = max_mult;
                while (lo < hi) {
                    const int64_t mid = lo + (hi - lo + 1) / 2;
                    if (size_fn(mid * step, k_dim) <= impl_->tcm_size_) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                const int64_t fit_mult = lo;
                push(fit_mult * step);
                if (fit_mult > 1) {
                    push((fit_mult - 1) * step);
                    push((fit_mult / 2) * step);
                }
                for (int64_t mult = 32; mult <= fit_mult; mult *= 2) {
                    push(mult * step);
                    if (mult > fit_mult / 2) {
                        break;
                    }
                }
                for (const int64_t div : { 2, 3, 4, 6, 8 }) {
                    const int64_t mult = detail::CeilDivide(max_mult, div);
                    if (mult > 0 && mult <= fit_mult) {
                        push(mult * step);
                    }
                }
            }
        } else {
            for (const int64_t mult : { 2, 4, 8 }) {
                if (mult <= max_mult) {
                    push(mult * step);
                }
            }
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        return values;
    };

    // Memoize collect_tiles results across repeated (limit, k_dim) pairs in this search.
    std::vector<std::pair<std::pair<int64_t, int64_t>, std::vector<int64_t>>> a_cands_cache;
    std::vector<std::pair<std::pair<int64_t, int64_t>, std::vector<int64_t>>> b_cands_cache;
    auto get_cached_tiles = [&](auto & cache, int64_t step, int64_t limit, int64_t k_dim,
                                const tile_to_tcm_size_func & size_fn) -> const std::vector<int64_t> & {
        const std::pair<int64_t, int64_t> key{ limit, k_dim };
        for (const auto & entry : cache) {
            if (entry.first == key) {
                return entry.second;
            }
        }
        cache.emplace_back(key, collect_tiles(step, limit, k_dim, size_fn));
        return cache.back().second;
    };

    const double total_a_bytes = static_cast<double>(impl_->tile_a_to_tcm_size_(Multiply(m_blocks, mb), k_));
    const MatMulTileAnalysisImpl::NoneFixed none_fixed{
        m_blocks,
        n_blocks,
        impl_->tile_a_to_tcm_size_(mb, k_),
        impl_->tile_b_to_tcm_size_(nb, k_),
        total_a_bytes,
        static_cast<double>(impl_->tile_b_to_tcm_size_(Multiply(n_blocks, nb), k_)),
        total_a_bytes,
    };
    const MatMulTileAnalysisImpl::KChunkFixed kchunk_fixed{
        k_align, m_blocks, n_blocks, k_blocks, none_fixed.total_a_bytes, none_fixed.total_b_bytes,
    };

    auto collect_m_macros = [&](int64_t mt, int64_t nt) {
        std::vector<int64_t> macros;
        // Preserve legacy <= 4 MiB schedules verbatim; consider slab tiling only once
        // full A exceeds the legacy 4 MiB limit (or a smaller configured shared budget).
        const int64_t        slab_trigger_bytes = std::min(impl_->options_.shared_a_budget, kDensePackedACacheBudget);
        if (!impl_->options_.allow_tiled_shared_a || nt <= 1 || n_blocks <= 1 ||
            (impl_->profile_.has_hardware_tcm && impl_->options_.element_bytes >= 4) ||
            none_fixed.total_a_bytes <= static_cast<double>(slab_trigger_bytes)) {
            return macros;
        }
        const int64_t panel_bytes      = std::max<int64_t>(1, none_fixed.a_panel_bytes);
        // Distinguish hard workspace budget from single-cluster effective L2 residency target.
        const int64_t workspace_cap_mc = std::min(m_blocks, impl_->options_.shared_a_budget / panel_bytes);
        if (workspace_cap_mc <= 0) {
            return macros;
        }
        auto push = [&](int64_t mc) {
            if (mc > 0 && mc <= workspace_cap_mc && mc < m_blocks) {
                macros.push_back(Multiply(mc, mb));
            }
        };
        auto align_mt = [&](int64_t mc) {
            return mc >= mt ? (mc / mt) * mt : mc;
        };
        // 1. Workspace-bounded slabs when full A exceeds the shared workspace cap.
        if (workspace_cap_mc < m_blocks) {
            push(align_mt(workspace_cap_mc));
            const int64_t n_min = detail::CeilDivide(m_blocks, workspace_cap_mc);
            for (const int64_t count : { n_min, n_min + 1 }) {
                push(Multiply(detail::CeilDivide(detail::CeilDivide(m_blocks, count), mt), mt));
            }
            push(((workspace_cap_mc / 2) / mt) * mt);
        }
        // 2. Effective L2 residency candidates (competed via cost model; never forced
        //    when extra B sweeps or slab barriers outweigh packed-A writeback savings).
        const int64_t l2_target_mc = std::min(workspace_cap_mc, impl_->l2_usable_ / panel_bytes);
        if (l2_target_mc > 0 && l2_target_mc < m_blocks) {
            const int64_t mc_l2 = align_mt(l2_target_mc);
            push(mc_l2);
            push(align_mt(l2_target_mc / 2));
            if (mc_l2 > 0) {
                const int64_t l2_slabs  = detail::CeilDivide(m_blocks, mc_l2);
                const int64_t mc_l2_bal = Multiply(detail::CeilDivide(detail::CeilDivide(m_blocks, l2_slabs), mt), mt);
                if (mc_l2_bal <= l2_target_mc) {
                    push(mc_l2_bal);
                }
            }
        }
        std::sort(macros.begin(), macros.end());
        macros.erase(std::unique(macros.begin(), macros.end()), macros.end());
        return macros;
    };

    // 1. Evaluate Baseline `None` mode (full-K, split_k = 1).
    bool             found_none        = false;
    double           best_none_cost    = std::numeric_limits<double>::infinity();
    int64_t          best_none_a_bytes = 0;
    int64_t          best_none_b_bytes = 0;
    double           best_none_per_a   = 0.0;
    double           best_none_per_b   = 0.0;
    MatMulTileConfig best_none_cfg     = tile_config;
    best_none_cfg.k_tile               = k_;
    best_none_cfg.split_k              = 1;
    best_none_cfg.k_mode               = DenseKMode::None;

    double           best_tiled_none_cost = std::numeric_limits<double>::infinity();
    MatMulTileConfig best_tiled_none_cfg  = best_none_cfg;

    std::vector<int64_t> a_tile_bytes_buf, b_tile_bytes_buf;
    std::vector<double>  per_a_bytes_buf, per_b_bytes_buf;

    for (const auto & [mt, nt] : grids) {
        auto macros = impl_->options_.allow_shared_packed_a ? collect_m_macros(mt, nt) : std::vector<int64_t>{};
        macros.insert(macros.begin(), 0);
        for (const int64_t macro : macros) {
            const int64_t macro_mc = macro > 0 ? detail::CeilDivide(macro, mb) : m_blocks;
            const int64_t per_m    = Multiply(detail::CeilDivide(macro_mc, mt), mb);
            const int64_t per_n    = Multiply(detail::CeilDivide(n_blocks, nt), nb);
            const auto &  m_cands  = get_cached_tiles(a_cands_cache, mb, per_m, k_, impl_->tile_a_to_tcm_size_);
            const auto &  n_cands  = get_cached_tiles(b_cands_cache, nb, per_n, k_, impl_->tile_b_to_tcm_size_);
            a_tile_bytes_buf.resize(m_cands.size());
            per_a_bytes_buf.resize(m_cands.size());
            for (size_t i = 0; i < m_cands.size(); ++i) {
                const int64_t mi      = m_cands[i];
                const int64_t m_loops = detail::CeilDivide(per_m, mi);
                const int64_t tail_m  = per_m - (m_loops - 1) * mi;
                const int64_t ab      = impl_->tile_a_to_tcm_size_(mi, k_);
                a_tile_bytes_buf[i]   = ab;
                per_a_bytes_buf[i]    = static_cast<double>(m_loops - 1) * static_cast<double>(ab) +
                                     static_cast<double>(tail_m == mi ? ab : impl_->tile_a_to_tcm_size_(tail_m, k_));
            }
            b_tile_bytes_buf.resize(n_cands.size());
            per_b_bytes_buf.resize(n_cands.size());
            for (size_t j = 0; j < n_cands.size(); ++j) {
                const int64_t ni      = n_cands[j];
                const int64_t n_loops = detail::CeilDivide(per_n, ni);
                const int64_t tail_n  = per_n - (n_loops - 1) * ni;
                const int64_t bb      = impl_->tile_b_to_tcm_size_(ni, k_);
                b_tile_bytes_buf[j]   = bb;
                per_b_bytes_buf[j]    = static_cast<double>(n_loops - 1) * static_cast<double>(bb) +
                                     static_cast<double>(tail_n == ni ? bb : impl_->tile_b_to_tcm_size_(tail_n, k_));
            }
            for (size_t i = 0; i < m_cands.size(); ++i) {
                for (size_t j = 0; j < n_cands.size(); ++j) {
                    const bool can_full_shared = macro == 0 && impl_->options_.allow_shared_packed_a && nt > 1 &&
                                                 none_fixed.total_a_bytes <= impl_->options_.shared_a_budget;
                    std::array<DenseAReuseMode, 2> reuse_modes{};
                    size_t                         reuse_count = 0;
                    if (macro > 0) {
                        reuse_modes[reuse_count++] = DenseAReuseMode::SharedSlab;
                    } else if (can_full_shared) {
                        // Legacy <= 4 MiB workloads keep their exact shared-A None path;
                        // above 4 MiB, compete private None against full-M SharedFull so
                        // valid non-shared 2D schedules stay eligible when A spills TCM.
                        if (none_fixed.total_a_bytes > kDensePackedACacheBudget) {
                            reuse_modes[reuse_count++] = DenseAReuseMode::None;
                        }
                        reuse_modes[reuse_count++] = DenseAReuseMode::SharedFull;
                    } else {
                        reuse_modes[reuse_count++] = DenseAReuseMode::None;
                    }
                    for (size_t r = 0; r < reuse_count; ++r) {
                        MatMulTileConfig cand{ m_cands[i], n_cands[j], k_, mt, nt, 1, DenseKMode::None, false };
                        cand.a_reuse          = reuse_modes[r];
                        cand.shared_a_m_macro = macro;
                        const auto eval =
                            impl_->EvaluateNone(cand, mb, nb, none_fixed, a_tile_bytes_buf[i], b_tile_bytes_buf[j],
                                                per_a_bytes_buf[i], per_b_bytes_buf[j]);
                        if (macro > 0) {
                            if (eval.cost < best_tiled_none_cost) {
                                best_tiled_none_cost          = eval.cost;
                                best_tiled_none_cfg           = cand;
                                best_tiled_none_cfg.prefer_nm = eval.prefer_nm;
                                best_tiled_none_cfg.a_reuse   = eval.a_reuse;
                            }
                            continue;
                        }
                        if (!found_none || eval.cost < best_none_cost) {
                            found_none              = true;
                            best_none_cost          = eval.cost;
                            best_none_a_bytes       = a_tile_bytes_buf[i];
                            best_none_b_bytes       = b_tile_bytes_buf[j];
                            best_none_per_a         = per_a_bytes_buf[i];
                            best_none_per_b         = per_b_bytes_buf[j];
                            best_none_cfg           = cand;
                            best_none_cfg.prefer_nm = eval.prefer_nm;
                            best_none_cfg.a_reuse   = eval.a_reuse;
                        }
                    }
                }
            }
        }
    }

    if (best_tiled_none_cost < kTiledSharedAHysteresis * best_none_cost) {
        best_none_cost    = best_tiled_none_cost;
        best_none_cfg     = best_tiled_none_cfg;
        found_none        = true;
        best_none_a_bytes = impl_->tile_a_to_tcm_size_(best_none_cfg.m_tile, k_);
        best_none_b_bytes = impl_->tile_b_to_tcm_size_(best_none_cfg.n_tile, k_);
        best_none_per_a   = static_cast<double>(
            impl_->tile_a_to_tcm_size_(Multiply(detail::CeilDivide(m_blocks, best_none_cfg.m_thread), mb), k_));
        best_none_per_b = static_cast<double>(
            impl_->tile_b_to_tcm_size_(Multiply(detail::CeilDivide(n_blocks, best_none_cfg.n_thread), nb), k_));
    }

    bool             found_k           = false;
    double           best_k_cost       = std::numeric_limits<double>::infinity();
    MatMulTileConfig best_k_cfg        = best_none_cfg;
    double           best_tiled_k_cost = std::numeric_limits<double>::infinity();
    MatMulTileConfig best_tiled_k_cfg  = best_none_cfg;

    auto collect_k_tiles = [&](int64_t k_limit, bool include_full) {
        std::vector<int64_t> ks;
        auto                 push_k = [&](int64_t v) {
            const int64_t aligned = Multiply(detail::CeilDivide(v, k_align), k_align);
            if (aligned >= k_align && (include_full ? aligned <= k_limit : aligned < k_limit)) {
                ks.push_back(aligned);
            }
        };
        static constexpr std::array<int64_t, 10> kFixed = { 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 };
        for (int64_t v : kFixed) {
            push_k(v);
        }
        for (const int64_t div : { 2, 3, 4, 6, 8 }) {
            push_k(detail::CeilDivide(k_limit, div));
        }
        if (include_full) {
            ks.push_back(k_limit);
        }
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        return ks;
    };

    auto eval_k_grid = [&](int64_t mt, int64_t nt, int64_t sk, DenseKMode mode, int64_t per_k,
                           const std::vector<int64_t> & k_cands, int64_t m_macro = 0, int64_t n_macro = 0,
                           int64_t shared_a_m_macro = 0) {
        const int64_t macro_mc = (sk > 1 && m_macro > 0) ?
                                     std::min(m_blocks, detail::CeilDivide(m_macro, mb)) :
                                     (shared_a_m_macro > 0 ? detail::CeilDivide(shared_a_m_macro, mb) : m_blocks);
        const int64_t macro_nc =
            (sk > 1 && n_macro > 0) ? std::min(n_blocks, detail::CeilDivide(n_macro, nb)) : n_blocks;
        const int64_t per_m_cap = Multiply(detail::CeilDivide(macro_mc, mt), mb);
        const int64_t per_n_cap = Multiply(detail::CeilDivide(macro_nc, nt), nb);
        const int64_t per_m     = Multiply(detail::CeilDivide(m_blocks, mt), mb);
        const int64_t per_n     = Multiply(detail::CeilDivide(n_blocks, nt), nb);
        for (const int64_t ki : k_cands) {
            const int64_t k_tile              = std::min(per_k, std::max(k_align, ki));
            const int64_t a_chunk_panel_bytes = impl_->tile_a_to_tcm_size_(mb, k_tile);
            const auto &  m_cands = get_cached_tiles(a_cands_cache, mb, per_m_cap, ki, impl_->tile_a_to_tcm_size_);
            const auto &  n_cands = get_cached_tiles(b_cands_cache, nb, per_n_cap, ki, impl_->tile_b_to_tcm_size_);

            a_tile_bytes_buf.resize(m_cands.size());
            per_a_bytes_buf.resize(m_cands.size());
            for (size_t i = 0; i < m_cands.size(); ++i) {
                const int64_t mi      = m_cands[i];
                const int64_t m_loops = detail::CeilDivide(per_m, mi);
                const int64_t tail_m  = per_m - (m_loops - 1) * mi;
                const int64_t ac      = impl_->tile_a_to_tcm_size_(mi, k_tile);
                const int64_t ap      = k_tile == per_k ? ac : impl_->tile_a_to_tcm_size_(mi, per_k);
                a_tile_bytes_buf[i]   = ac;
                per_a_bytes_buf[i]    = static_cast<double>(m_loops - 1) * static_cast<double>(ap) +
                                     static_cast<double>(tail_m == mi ? ap : impl_->tile_a_to_tcm_size_(tail_m, per_k));
            }
            b_tile_bytes_buf.resize(n_cands.size());
            per_b_bytes_buf.resize(n_cands.size());
            for (size_t j = 0; j < n_cands.size(); ++j) {
                const int64_t ni      = n_cands[j];
                const int64_t n_loops = detail::CeilDivide(per_n, ni);
                const int64_t tail_n  = per_n - (n_loops - 1) * ni;
                const int64_t bc      = impl_->tile_b_to_tcm_size_(ni, k_tile);
                const int64_t bp      = k_tile == per_k ? bc : impl_->tile_b_to_tcm_size_(ni, per_k);
                b_tile_bytes_buf[j]   = bc;
                per_b_bytes_buf[j]    = static_cast<double>(n_loops - 1) * static_cast<double>(bp) +
                                     static_cast<double>(tail_n == ni ? bp : impl_->tile_b_to_tcm_size_(tail_n, per_k));
            }
            for (size_t i = 0; i < m_cands.size(); ++i) {
                for (size_t j = 0; j < n_cands.size(); ++j) {
                    MatMulTileConfig cand{ m_cands[i], n_cands[j], ki, mt, nt, sk, mode, false, m_macro, n_macro };
                    cand.shared_a_m_macro = shared_a_m_macro;
                    const auto eval =
                        impl_->EvaluateKChunked(cand, mb, nb, kchunk_fixed, a_tile_bytes_buf[i], b_tile_bytes_buf[j],
                                                a_chunk_panel_bytes, per_a_bytes_buf[i], per_b_bytes_buf[j]);
                    if (shared_a_m_macro > 0) {
                        if (eval.cost < best_tiled_k_cost) {
                            best_tiled_k_cost        = eval.cost;
                            best_tiled_k_cfg         = cand;
                            best_tiled_k_cfg.a_reuse = eval.a_reuse;
                        }
                        continue;
                    }
                    if (!found_k || eval.cost < best_k_cost) {
                        found_k            = true;
                        best_k_cost        = eval.cost;
                        best_k_cfg         = cand;
                        best_k_cfg.a_reuse = eval.a_reuse;
                    }
                }
            }
        }
    };

    // 2. Evaluate `SeqK` mode (k_tile < k_, split_k == 1).
    if (impl_->options_.allow_seq_k && impl_->options_.acc_tile_bytes > 0 && k_blocks >= 2) {
        const auto k_cands = collect_k_tiles(k_, /*include_full=*/false);
        for (const auto & [mt, nt] : grids) {
            eval_k_grid(mt, nt, 1, DenseKMode::SeqK, k_, k_cands);
            if (impl_->options_.allow_k_shared_packed_a) {
                for (const int64_t macro : collect_m_macros(mt, nt)) {
                    eval_k_grid(mt, nt, 1, DenseKMode::SeqK, k_, k_cands, 0, 0, macro);
                }
            }
        }
    }

    // 3. Evaluate `SplitK` mode (split_k >= 2, mt * nt * split_k <= threads_),
    //    competing single-shot full-(M,N) Split-K against double-buffered L2-resident
    //    tiled Split-K macro-blocks `(m_macro, n_macro)`.
    if (impl_->options_.allow_split_k && impl_->options_.acc_tile_bytes > 0 && threads_ >= 2 && k_blocks >= 2) {
        const int64_t acc_tiles_per_m     = std::max<int64_t>(1, impl_->options_.acc_tiles_per_m_block);
        const int64_t total_out_acc_tiles = Multiply(Multiply(m_blocks, acc_tiles_per_m), n_blocks);
        const int64_t per_split_bytes     = Align(Multiply(total_out_acc_tiles, impl_->options_.acc_tile_bytes));
        const int64_t tile_stride_unit    = Multiply(acc_tiles_per_m, impl_->options_.acc_tile_bytes);
        const int64_t tiled_buf_target = std::min(impl_->l2_usable_ / 2, impl_->options_.split_k_partials_budget / 2);

        struct Grid3D {
            int64_t mt, nt, sk;
        };

        std::vector<Grid3D> split_grids;
        auto                add_grid3 = [&](int64_t mt, int64_t nt, int64_t sk) {
            if (mt <= 0 || nt <= 0 || sk < 2 || sk > k_blocks || mt * nt * sk > threads_) {
                return;
            }
            const bool fits_single =
                per_split_bytes > 0 && sk <= impl_->options_.split_k_partials_budget / per_split_bytes;
            const bool fits_tiled =
                impl_->options_.allow_tiled_split_k && tile_stride_unit > 0 &&
                tiled_buf_target >= Multiply(Multiply(sk, std::max(threads_, Multiply(mt, nt))), tile_stride_unit);
            if (!fits_single && !fits_tiled) {
                return;
            }
            for (const auto & g : split_grids) {
                if (g.mt == mt && g.nt == nt && g.sk == sk) {
                    return;
                }
            }
            split_grids.push_back({ mt, nt, sk });
        };

        // Full-core Split-K plus factorized 2D/3D splits.
        add_grid3(1, 1, threads_);
        for (int64_t sk = 2; sk <= threads_; ++sk) {
            if (threads_ % sk != 0) {
                continue;
            }
            const int64_t rem = threads_ / sk;
            add_grid3(rem, 1, sk);
            add_grid3(1, rem, sk);
            if (impl_->options_.allow_2d_grid) {
                for (int64_t mt = 1; mt <= rem; ++mt) {
                    if (rem % mt == 0) {
                        add_grid3(mt, rem / mt, sk);
                    }
                }
            }
        }

        constexpr int64_t kMaxTiledMacros = 16;
        for (const auto & g : split_grids) {
            const int64_t k_per_split   = std::min(k_, Multiply(detail::CeilDivide(k_blocks, g.sk), k_align));
            const auto    k_cands       = collect_k_tiles(k_per_split, /*include_full=*/true);
            const int64_t full_partials = Multiply(g.sk, per_split_bytes);
            if (per_split_bytes > 0 && g.sk <= impl_->options_.split_k_partials_budget / per_split_bytes) {
                eval_k_grid(g.mt, g.nt, g.sk, DenseKMode::SplitK, k_per_split, k_cands, 0, 0);
            }
            if (impl_->options_.allow_tiled_split_k && full_partials > tiled_buf_target && tile_stride_unit > 0) {
                const int64_t max_macro_tiles = tiled_buf_target / Multiply(g.sk, tile_stride_unit);
                const int64_t min_macro_tiles = std::max(threads_, Multiply(g.mt, g.nt));
                if (max_macro_tiles >= min_macro_tiles) {
                    std::vector<std::pair<int64_t, int64_t>> macro_cands;
                    auto                                     add_macro = [&](int64_t mc_blk, int64_t nc_blk) {
                        if (mc_blk <= 0 || nc_blk <= 0) {
                            return;
                        }
                        mc_blk = std::min(mc_blk, m_blocks);
                        nc_blk = std::min(nc_blk, n_blocks);
                        if (mc_blk == m_blocks && nc_blk == n_blocks) {
                            return;
                        }
                        if (Multiply(mc_blk, nc_blk) < min_macro_tiles || Multiply(mc_blk, nc_blk) > max_macro_tiles) {
                            return;
                        }
                        const int64_t nm =
                            Multiply(detail::CeilDivide(m_blocks, mc_blk), detail::CeilDivide(n_blocks, nc_blk));
                        if (nm < 2 || nm > kMaxTiledMacros) {
                            return;
                        }
                        const std::pair<int64_t, int64_t> pair{ Multiply(mc_blk, mb), Multiply(nc_blk, nb) };
                        if (std::find(macro_cands.begin(), macro_cands.end(), pair) == macro_cands.end()) {
                            macro_cands.push_back(pair);
                        }
                    };
                    // 1. Tile along N (preserves 1x B reads, great when M is small and N is large).
                    if (m_blocks <= max_macro_tiles) {
                        const int64_t nc_raw = max_macro_tiles / m_blocks;
                        const int64_t nc_aln = (nc_raw / g.nt) * g.nt;
                        add_macro(m_blocks, nc_aln);
                        if (nc_aln > 0) {
                            const int64_t nm_min = detail::CeilDivide(n_blocks, nc_aln);
                            const int64_t nc_bal =
                                detail::CeilDivide(detail::CeilDivide(n_blocks, nm_min), g.nt) * g.nt;
                            add_macro(m_blocks, nc_bal);
                        }
                        if (nc_aln >= 2 * g.nt) {
                            add_macro(m_blocks, ((nc_aln / 2) / g.nt) * g.nt);
                        }
                    }
                    // 2. Tile along M (preserves 1x A packing, great when M is large and N is small).
                    if (n_blocks <= max_macro_tiles) {
                        const int64_t mc_raw = max_macro_tiles / n_blocks;
                        const int64_t mc_aln = (mc_raw / g.mt) * g.mt;
                        add_macro(mc_aln, n_blocks);
                        if (mc_aln > 0) {
                            const int64_t mm_min = detail::CeilDivide(m_blocks, mc_aln);
                            const int64_t mc_bal =
                                detail::CeilDivide(detail::CeilDivide(m_blocks, mm_min), g.mt) * g.mt;
                            add_macro(mc_bal, n_blocks);
                        }
                        if (mc_aln >= 2 * g.mt) {
                            add_macro(((mc_aln / 2) / g.mt) * g.mt, n_blocks);
                        }
                    }
                    // 3. Balanced 2D macro-block when both M and N exceed 1D budget.
                    if (macro_cands.empty()) {
                        const int64_t target_mc = std::max(
                            g.mt,
                            (static_cast<int64_t>(std::sqrt(static_cast<double>(max_macro_tiles))) / g.mt) * g.mt);
                        const int64_t mc_aln = std::min(m_blocks, target_mc);
                        const int64_t nc_aln = ((max_macro_tiles / std::max<int64_t>(1, mc_aln)) / g.nt) * g.nt;
                        add_macro(mc_aln, nc_aln);
                    }
                    for (const auto & [mm, nm] : macro_cands) {
                        eval_k_grid(g.mt, g.nt, g.sk, DenseKMode::SplitK, k_per_split, k_cands, mm, nm);
                    }
                }
            }
        }
    }

    if (best_tiled_k_cost < kTiledSharedAHysteresis * best_k_cost) {
        best_k_cost = best_tiled_k_cost;
        best_k_cfg  = best_tiled_k_cfg;
        found_k     = true;
    }

    // Apply 5% hysteresis against the apples-to-apples None comparison cost so
    // SeqK/SplitK replace None only when measurably better.
    const double none_compare_cost =
        found_none ? impl_
                         ->EvaluateNone(best_none_cfg, mb, nb, none_fixed, best_none_a_bytes, best_none_b_bytes,
                                        best_none_per_a, best_none_per_b, /*for_k_compare=*/true)
                         .cost :
                     std::numeric_limits<double>::infinity();
    const bool use_k_mode = found_k && (!found_none || best_k_cost < kKModeHysteresis * none_compare_cost);
    if (use_k_mode) {
        tile_config = best_k_cfg;
        if (tile_config.k_mode == DenseKMode::SplitK) {
            tile_config.m_macro = (tile_config.m_macro > 0 && tile_config.m_macro < m_) ? tile_config.m_macro : m_;
            tile_config.n_macro = (tile_config.n_macro > 0 && tile_config.n_macro < n_) ? tile_config.n_macro : n_;
        }
    } else if (found_none) {
        tile_config = best_none_cfg;
    } else {
        tile_config.m_thread  = 1;
        tile_config.n_thread  = threads_;
        tile_config.split_k   = 1;
        tile_config.k_tile    = k_;
        tile_config.k_mode    = DenseKMode::None;
        tile_config.prefer_nm = false;
    }
}

}  // namespace spacemit::operator_impl::detail
