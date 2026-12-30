// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "backend/default/impl/native_kernel_utils.h"
#include "spe_kernel_cxx_v2.h"

namespace spacemit::operator_impl::detail {
using DenseMetadataSize = std::function<int64_t(int64_t m_tile, int64_t n_tile)>;

enum class DenseKMode : uint8_t {
    None   = 0,
    SeqK   = 1,
    SplitK = 2,
};

enum class DenseAReuseMode : uint8_t {
    None       = 0,  // On-the-fly packing without cross-loop A buffer reuse
    SharedFull = 1,  // Cooperative full-M (or Split-K m_macro strip) shared packed A
    SharedSlab = 2,  // Cooperative Macro-M slab shared packed A (`shared_a_m_macro`)
    WorkerTile = 3,  // Barrier-free per-worker private packed-A cache
};

struct DenseTcmLayout {
    int64_t a_offset{ -1 }, b_offset{ -1 }, acc_offset{ -1 }, bias_offset{ -1 };
    int64_t required_bytes{ 0 };
    // Capacity available to packed A/B/acc after the architecture's reservation.
    int64_t data_capacity{ 0 };
    // True when `shared_buffer()` is dedicated hardware TCM SRAM (vs cacheable scratch).
    bool    has_hardware_tcm{ false };
};

DenseTcmLayout PlaceDenseStorage(int64_t         a_bytes,
                                 int64_t         b_bytes,
                                 int64_t         metadata_bytes,
                                 int64_t         capacity,
                                 SpineCoreArchID arch);

// Conservative non-overlapping placement for K-chunked schedules (`SeqK`/`SplitK`).
// Order on hardware TCM targets: B_chunk (highest reuse) -> A_chunk (caller-sized,
// including any DirectConv guard) -> C_acc (tile-local accumulator) -> metadata.
// On cacheable-scratch targets (!has_hardware_tcm), B staging is skipped.
DenseTcmLayout PlaceDenseStorageWithAcc(int64_t         a_bytes,
                                        int64_t         b_bytes,
                                        int64_t         acc_bytes,
                                        int64_t         metadata_bytes,
                                        int64_t         capacity,
                                        SpineCoreArchID arch);

bool CanUseDenseTcm(const DenseTcmLayout & layout, const void * data, size_t bytes);

// Copy one contiguous K-chunk across `n_panels` prepacked B panels whose source
// row stride is `full_panel_bytes` into a compact destination buffer with row
// stride `chunk_panel_bytes`.
inline void CopyPackedBChunk(uint8_t *       dst,
                             const uint8_t * src_n_base,
                             int64_t         n_panels,
                             int64_t         full_panel_bytes,
                             int64_t         chunk_offset_bytes,
                             int64_t         chunk_panel_bytes) {
    for (int64_t p = 0; p < n_panels; ++p) {
        spe_memcpy(dst + p * chunk_panel_bytes, src_n_base + p * full_panel_bytes + chunk_offset_bytes,
                   static_cast<size_t>(chunk_panel_bytes));
    }
}

// K3 A100/A200 has a 64 KiB 8-way set-associative L1D (8 KiB way size).
// Simultaneous multi-row loads in `spe_pack` with `mb > 8`, `rows > 8`, and
// `row_stride_bytes % 8192 == 0` map all rows to the same L1D set and thrash.
inline bool IsPackRowStrideAliasing(int64_t         row_stride_bytes,
                                    int64_t         k_stride_bytes,
                                    int64_t         rows,
                                    int64_t         mb,
                                    int64_t         elem_bytes,
                                    SpineCoreArchID arch) {
    if (arch != SpineCoreArchID::CoreArchA100 && arch != SpineCoreArchID::CoreArchA200) {
        return false;
    }
    return mb > 8 && rows > 8 && k_stride_bytes == elem_bytes && row_stride_bytes > 0 && (row_stride_bytes % 8192) == 0;
}

// Returns the per-worker 64-byte-aligned external scratch size needed by
// `PackAliasSafe` when 8 KiB row-stride aliasing is active (`0` otherwise).
inline int64_t PackAliasStageBytes(int64_t mb, bool aliasing) {
    if (!aliasing || mb <= 8 || mb > 32) {
        return 0;
    }
    const int64_t max_row_stride = mb <= 16 ? 1088 : 576;
    return Align(Multiply(mb, max_row_stride));
}

// Drop-in wrapper around `spe_pack_function_def` that avoids 8 KiB L1D set
// conflict misses on K3 A100/A200 by staging small K-strips of each M-panel
// into a caller-provided, cache-line-staggered external scratch buffer
// (zero stack buffers). Falls back directly to `pack_fn` when aliasing does
// not apply or no external scratch buffer is provided.
inline void PackAliasSafe(const mlir::speir::spekernel::spe_pack_function_def & pack_fn,
                          const void *                                          src,
                          int64_t                                               src_offset,
                          int64_t                                               src_row_stride,
                          int64_t                                               src_k_stride,
                          void *                                                dst,
                          int64_t                                               dst_offset,
                          int64_t                                               dst_row_stride,
                          int64_t                                               dst_block_stride,
                          int64_t                                               rows,
                          int64_t                                               cols,
                          int64_t                                               mb,
                          int64_t                                               kb,
                          int64_t                                               elem_bytes,
                          void *                                                pad,
                          SpineCoreArchID                                       arch,
                          void *                                                stage_buf,
                          size_t                                                stage_bytes) {
    const int64_t mc = CeilDivide(rows, mb);
    const int64_t kc = CeilDivide(cols, kb);
    const int64_t required_stage =
        PackAliasStageBytes(mb, IsPackRowStrideAliasing(src_row_stride, src_k_stride, rows, mb, elem_bytes, arch));
    if (required_stage == 0 || cols <= 0 || !stage_buf || stage_bytes < static_cast<size_t>(required_stage)) {
        pack_fn(const_cast<void *>(src), src_offset, { src_row_stride, src_k_stride }, dst, dst_offset,
                { dst_row_stride, dst_block_stride }, { rows, cols }, { mc, kc, mb, kb }, pad);
        return;
    }

    // Keep per-strip staging strictly inside `required_stage` (<= 18,432 B):
    // mb <= 16 -> up to 1024 B/row (+64 B stagger = 1088 B * mb <= 17,408 B).
    // mb <= 32 -> up to  512 B/row (+64 B stagger =  576 B * mb <= 18,432 B).
    const int64_t max_strip_bytes = mb <= 16 ? 1024 : 512;
    const int64_t kb_bytes        = kb * elem_bytes;
    const int64_t strip_k_blocks  = std::max<int64_t>(1, max_strip_bytes / std::max<int64_t>(1, kb_bytes));
    const int64_t strip_k_elems   = strip_k_blocks * kb;

    auto *       stage    = static_cast<uint8_t *>(stage_buf);
    const auto * src_base = static_cast<const uint8_t *>(src) + src_offset;
    auto *       dst_base = static_cast<uint8_t *>(dst) + dst_offset;

    for (int64_t mci = 0; mci < mc; ++mci) {
        const int64_t r0       = mci * mb;
        const int64_t r_count  = std::min<int64_t>(mb, rows - r0);
        const auto *  panel_in = src_base + r0 * src_row_stride;
        auto *        panel_o  = dst_base + mci * dst_row_stride;

        for (int64_t k0 = 0; k0 < cols; k0 += strip_k_elems) {
            const int64_t k_valid      = std::min<int64_t>(strip_k_elems, cols - k0);
            const int64_t k_bytes      = k_valid * elem_bytes;
            // Odd multiple of 64 B (never a multiple of 8192 B): spreads rows across L1D sets.
            int64_t       stage_stride = Align(k_bytes);
            if ((stage_stride % 128) == 0) {
                stage_stride += 64;
            }
            const int64_t k_byte_off = k0 * elem_bytes;
            for (int64_t r = 0; r < r_count; ++r) {
                spe_memcpy(stage + r * stage_stride, panel_in + r * src_row_stride + k_byte_off,
                           static_cast<size_t>(k_bytes));
            }
            const int64_t kc_local = CeilDivide(k_valid, kb);
            // Each call packs a single M-panel strip (out_size[0] == 1), so pass
            // `kc_local * dst_block_stride` as out_stride[0] to satisfy upstream
            // `is_row_contiguous_pack` and stay on the IME2/RVV fast path.
            pack_fn(stage, 0, { stage_stride, elem_bytes }, panel_o + (k0 / kb) * dst_block_stride, 0,
                    { kc_local * dst_block_stride, dst_block_stride }, { r_count, k_valid }, { 1, kc_local, mb, kb },
                    pad);
        }
    }
}

}  // namespace spacemit::operator_impl::detail
