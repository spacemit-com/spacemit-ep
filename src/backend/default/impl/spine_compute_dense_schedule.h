// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/spine_compute_dense_storage.h"

namespace spacemit::operator_impl::detail {
enum class DenseLoopOrder { MN, NM };

inline constexpr int64_t kDensePackedACacheBudget  = 4 * 1024 * 1024;
// Workspace cap for full-K pre-packed A reused across K-chunks under SeqK/SplitK.
inline constexpr int64_t kDenseKChunkSharedABudget = 8 * 1024 * 1024;
inline constexpr int64_t kDenseSharedABudget       = kDenseKChunkSharedABudget;
int64_t                  DensePackedACacheBytes(int64_t a_tile_bytes, int64_t m_loops, int64_t n_loops);

struct DenseKChunkConfig {
    bool    allow_seq_k{ false };
    bool    allow_split_k{ false };
    bool    allow_tiled_split_k{ false };
    bool    allow_shared_packed_a{ false };
    bool    allow_tiled_shared_a{ false };
    bool    allow_a_tile_cache{ false };
    bool    pack_row_aliasing{ false };
    int64_t shared_a_budget{ kDenseSharedABudget };
    bool    fused_im2col_kslice{ false };
    int64_t acc_tile_bytes{ 0 };
    int64_t split_k_partials_budget{ 4 * 1024 * 1024 };
    // True when the dispatcher needs private per-worker DDR scratch for packed B
    // (e.g., runtime MatMul where B is packed on the fly).
    bool    need_b_scratch{ false };
};

struct DenseSchedule {
    int64_t         m{ 0 }, n{ 0 }, k{ 0 }, groups{ 1 }, workers{ 1 };
    int64_t         mb{ 0 }, nb{ 0 }, kb{ 0 };
    int64_t         m_tile{ 0 }, n_tile{ 0 }, k_tile{ 0 };
    int64_t         m_macro{ 0 }, n_macro{ 0 };
    int64_t         shared_a_m_macro{ 0 };
    int64_t         m_threads{ 1 }, n_threads{ 1 }, split_k{ 1 };
    int64_t         group_teams{ 1 }, team_workers{ 1 };
    DenseLoopOrder  order{ DenseLoopOrder::MN };
    DenseKMode      k_mode{ DenseKMode::None };
    DenseAReuseMode a_reuse{ DenseAReuseMode::None };
    bool            fused_im2col_kslice{ false };
    int64_t         a_bytes{ 0 }, b_bytes{ 0 }, acc_bytes{ 0 }, acc_tile_bytes{ 0 }, bias_bytes{ 0 };
    int64_t         a_cache_bytes{ 0 }, shared_a_bytes{ 0 };
    int64_t         partials_split_stride{ 0 }, partials_buf_stride{ 0 }, partials_bytes{ 0 };
    int64_t         a_offset{ 0 }, b_offset{ 0 }, acc_offset{ 0 }, bias_offset{ 0 }, a_cache_offset{ 0 };
    int64_t         worker_bytes{ 0 }, workspace_bytes{ 0 };
    DenseTcmLayout  tcm;
};

struct DenseWorkerRange {
    int64_t group_begin{ 0 }, group_step{ 1 };
    int64_t m_begin{ 0 }, m_end{ 0 };
    int64_t n_begin{ 0 }, n_end{ 0 };
    int64_t k_begin{ 0 }, k_end{ 0 };
    int64_t k_tid{ 0 };
};

DenseSchedule    MakeDenseSchedule(int64_t                     m,
                                   int64_t                     n,
                                   int64_t                     k,
                                   int64_t                     groups,
                                   int64_t                     element_bytes,
                                   const DenseMetadataSize &   metadata_size,
                                   bool                        with_im2col,
                                   const ConvKernelConfig &    config,
                                   const NativeKernelOptions & options,
                                   bool                        allow_shared_packed_a = false,
                                   bool                        allow_a_cache         = false,
                                   const DenseKChunkConfig &   k_chunk               = {});
DenseWorkerRange GetDenseWorkerRange(const DenseSchedule & schedule, int64_t worker);
// Sub-range for worker inside a tiled Split-K macro-block [m0, m1) x [n0, n1).
DenseWorkerRange GetDenseMacroWorkerRange(const DenseSchedule & schedule,
                                          int64_t               worker,
                                          int64_t               m0,
                                          int64_t               m1,
                                          int64_t               n0,
                                          int64_t               n1);
}  // namespace spacemit::operator_impl::detail
