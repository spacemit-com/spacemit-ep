// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default/impl/spine_compute_dense_storage.h"
#include "core/target_hardware_profile.h"

// Physical-time Roofline cost model shared across GEMM and Conv schedules.
// Residency is evaluated through the same storage placement contract used at
// execution time, and hardware bandwidth/throughput parameters come from the
// shared per-target TargetHardwareProfile table.
namespace spacemit::operator_impl::detail {

struct MatMulTileConfig {
    int64_t         m_tile{ 0 };
    int64_t         n_tile{ 0 };
    int64_t         k_tile{ 0 };
    int64_t         m_thread{ 1 };
    int64_t         n_thread{ 1 };
    int64_t         split_k{ 1 };
    DenseKMode      k_mode{ DenseKMode::None };
    bool            prefer_nm{ false };
    // Optional macro-block bounds for double-buffered tiled Split-K (0 = full M/N).
    int64_t         m_macro{ 0 };
    int64_t         n_macro{ 0 };
    // Explicit A reuse policy chosen by analysis (None / SharedFull / SharedSlab / WorkerTile).
    DenseAReuseMode a_reuse{ DenseAReuseMode::None };
    // None/SeqK shared-A slab rows (`a_reuse == SharedSlab`), separate from Split-K partial macro bounds.
    int64_t         shared_a_m_macro{ 0 };
};

struct DenseAnalysisOptions {
    int64_t                                         element_bytes{ 1 };
    double                                          ops_per_mnk{ 2.0 };
    // Number of micro-kernel reads of each B panel per M block (1 for GEMM / Conv1D,
    // ceil(ow / mb) for DirectConv2D where M iterates over output height only).
    int64_t                                         b_reuse_per_m_block{ 1 };
    bool                                            allow_shared_packed_a{ false };
    // Allow K-blocked schedules (SeqK/SplitK) to pre-pack A once over full K into
    // shared workspace, avoiding strided K-slice TLB thrashing and N-loop repacking.
    bool                                            allow_k_shared_packed_a{ false };
    bool                                            allow_a_cache{ false };
    bool                                            allow_tiled_shared_a{ false };
    bool                                            allow_a_tile_cache{ false };
    bool                                            pack_row_aliasing{ false };
    int64_t                                         shared_a_budget{ 8 * 1024 * 1024 };
    bool                                            allow_nm{ true };
    bool                                            allow_2d_grid{ false };
    bool                                            with_im2col{ false };
    // Unified K-blocking (SeqK) and Split-K competition knobs.
    bool                                            allow_seq_k{ false };
    bool                                            allow_split_k{ false };
    // Enable outer (M_macro, N_macro) double-buffered tiled Split-K so reduction
    // partials stay L2-resident and bounded in workspace memory.
    bool                                            allow_tiled_split_k{ false };
    // True when Conv-MMT4D fuses 2D im2col + K-slice packing under SeqK/SplitK,
    // eliminating the full-matrix OutLoop im2col DDR workspace and traffic.
    bool                                            fused_im2col_kslice{ false };
    // Opaque tile-local accumulator bytes per (mb x nb) micro-tile (typically 2048 B
    // for m16n32 or mb*nb*4 for scalar/RVV).
    int64_t                                         acc_tile_bytes{ 0 };
    // Number of (mb x nb) accumulator micro-tiles per M block (1 for GEMM / Conv-MMT4D,
    // ceil(ow / mb) for DirectConv2D where M is output height).
    int64_t                                         acc_tiles_per_m_block{ 1 };
    // Hard cap on total Split-K partial buffer bytes across all splits (4 MiB MMT4D,
    // 512 KiB DirectConv2D).
    int64_t                                         split_k_partials_budget{ 4 * 1024 * 1024 };
    // K alignment granularity in logical elements (equals `kb`).
    int64_t                                         k_align{ 1 };
    const ::spacemit::core::TargetHardwareProfile * profile{ nullptr };
};

class MatMulTileAnalysis {
  public:
    using tile_to_tcm_size_func  = std::function<int64_t(int64_t, int64_t)>;
    using storage_placement_func = std::function<DenseTcmLayout(int64_t, int64_t, int64_t)>;
    MatMulTileAnalysis(int64_t                        m,
                       int64_t                        n,
                       int64_t                        k,
                       int64_t                        threads,
                       const tile_to_tcm_size_func &  tile_a_to_tcm_size,
                       const tile_to_tcm_size_func &  tile_b_to_tcm_size,
                       const int64_t                  tcm_size,
                       const SpineCoreArchID          core_arch_id,
                       const DenseMetadataSize &      metadata_size,
                       const storage_placement_func & placement = {},
                       const DenseAnalysisOptions &   options   = {});
    ~MatMulTileAnalysis();
    void BestTileConfig(MatMulTileConfig & tile_config);

  private:
    struct MatMulTileAnalysisImpl;
    MatMulTileAnalysisImpl * impl_{ nullptr };
    int64_t                  m_{ 0 };
    int64_t                  n_{ 0 };
    int64_t                  k_{ 0 };
    int64_t                  threads_{ 1 };
};

}  // namespace spacemit::operator_impl::detail
