// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "spert_arch_info.h"

namespace spacemit::core {

/// Static microarchitectural performance and cache profile per SpacemiT core target.
///
/// Runtime-owned facts (per-core TCM/scratch capacity, VLEN, core count, arch ID)
/// remain sourced from `spert::backend_info`. This profile supplies the calibrated
/// bandwidth, cache-hierarchy, and compute-throughput parameters shared by both
/// TileCompiler's `TargetCapabilities` and Default backend's `MatMulTileAnalysis`.
struct TargetHardwareProfile {
    // Cluster & cache hierarchy
    int64_t cores_per_cluster{ 4 };
    int64_t l1d_bytes{ 64 * 1024 };
    int64_t cluster_l2_bytes{ 1024 * 1024 };
    // True when `shared_buffer()` maps to dedicated on-core TCM SRAM (K3 A100, K1 A60);
    // false when it uses a cacheable fallback buffer (K3-X100, X60, X200).
    bool    has_hardware_tcm{ true };

    // Calibrated bandwidths (bytes/sec)
    double ddr_bandwidth_bytes_per_sec{ 30.0e9 };          // SoC-wide DDR bandwidth
    double tcm_bandwidth_bytes_per_sec{ 100.0e9 };         // Per-core TCM/scratch bandwidth
    double l2_bandwidth_bytes_per_sec{ 45.0e9 };           // Per-core L2 streaming bandwidth
    double cluster_l2_bandwidth_bytes_per_sec{ 100.0e9 };  // Per-cluster aggregate shared L2 bandwidth
    double pack_bandwidth_bytes_per_sec{ 20.0e9 };         // Per-core input packing throughput

    // Calibrated compute throughput (ops/sec, per core)
    double per_core_flops_per_sec{ 20.0e9 };               // FP32 RVV
    double per_core_int8_matrix_flops_per_sec{ 600.0e9 };  // INT8 matrix (IME2 / IME1)
    double per_core_fp16_matrix_flops_per_sec{ 400.0e9 };  // FP16 matrix (IME2 / RVV)

    // TileCompiler group cost weights and parallel search bound
    double  group_cost_ddr_weight{ 1.0 };
    double  group_cost_tcm_weight{ 1.0 };
    double  group_cost_compute_weight{ 1.0 };
    double  group_cost_imbalance_weight{ 1.0 };
    double  group_cost_halo_weight{ 1.0 };
    int64_t max_parallel_loop_size{ 4 };

    // Calibrated spert worker barrier / Split-K synchronization latency (seconds)
    double intra_cluster_barrier_sec{ 5.0e-6 };   // Single-cluster context->sync()
    double cross_cluster_barrier_sec{ 12.0e-6 };  // Multi-cluster context->sync() + coherence

    constexpr double MatrixOpsPerSec(int64_t element_bytes) const {
        if (element_bytes == 1) {
            return per_core_int8_matrix_flops_per_sec;
        }
        if (element_bytes == 2) {
            return per_core_fp16_matrix_flops_per_sec;
        }
        return per_core_flops_per_sec;
    }
};

// K3 AI cores (CoreArchA100 / CoreArchA200): 8 cores (2x4), VLEN1024, IME2,
// 384 KB hardware TCM, 64 KB private L1D, 1 MB shared L2 per 4-core cluster.
// Measured silicon: ~28.5 GB/s aggregate DDR, ~106 GB/s per-core TCM, ~43 GB/s per-core L2.
inline constexpr TargetHardwareProfile kK3HardwareProfile{
    /*cores_per_cluster=*/4,
    /*l1d_bytes=*/64 * 1024,
    /*cluster_l2_bytes=*/1024 * 1024,
    /*has_hardware_tcm=*/true,
    /*ddr_bandwidth_bytes_per_sec=*/30.0e9,
    /*tcm_bandwidth_bytes_per_sec=*/100.0e9,
    /*l2_bandwidth_bytes_per_sec=*/45.0e9,
    /*cluster_l2_bandwidth_bytes_per_sec=*/100.0e9,
    /*pack_bandwidth_bytes_per_sec=*/20.0e9,
    /*per_core_flops_per_sec=*/20.0e9,
    /*per_core_int8_matrix_flops_per_sec=*/600.0e9,
    /*per_core_fp16_matrix_flops_per_sec=*/400.0e9,
    /*group_cost_ddr_weight=*/1.0,
    /*group_cost_tcm_weight=*/1.0,
    /*group_cost_compute_weight=*/1.0,
    /*group_cost_imbalance_weight=*/1.0,
    /*group_cost_halo_weight=*/1.0,
    /*max_parallel_loop_size=*/4,
    /*intra_cluster_barrier_sec=*/5.0e-6,
    /*cross_cluster_barrier_sec=*/12.0e-6,
};

// K1 AI cores (CoreArchA60): 4 cores (1x4), VLEN256, IME1, 128 KB hardware TCM,
// 32 KB private L1D, 512 KB shared L2 per 4-core cluster.
// Measured silicon: ~5-6 GB/s aggregate DDR, ~25-28 GB/s per-core TCM, ~8 GB/s per-core L2.
inline constexpr TargetHardwareProfile kK1HardwareProfile{
    /*cores_per_cluster=*/4,
    /*l1d_bytes=*/32 * 1024,
    /*cluster_l2_bytes=*/512 * 1024,
    /*has_hardware_tcm=*/true,
    /*ddr_bandwidth_bytes_per_sec=*/6.0e9,
    /*tcm_bandwidth_bytes_per_sec=*/25.0e9,
    /*l2_bandwidth_bytes_per_sec=*/8.0e9,
    /*cluster_l2_bandwidth_bytes_per_sec=*/20.0e9,
    /*pack_bandwidth_bytes_per_sec=*/5.0e9,
    /*per_core_flops_per_sec=*/6.0e9,
    /*per_core_int8_matrix_flops_per_sec=*/80.0e9,
    /*per_core_fp16_matrix_flops_per_sec=*/12.0e9,
    /*group_cost_ddr_weight=*/1.0,
    /*group_cost_tcm_weight=*/1.0,
    /*group_cost_compute_weight=*/1.0,
    /*group_cost_imbalance_weight=*/1.0,
    /*group_cost_halo_weight=*/1.0,
    /*max_parallel_loop_size=*/4,
    /*intra_cluster_barrier_sec=*/8.0e-6,
    /*cross_cluster_barrier_sec=*/25.0e-6,
};

// K1 general-purpose cores (CoreArchX60): same DDR/L2/compute profile as K1 A60
// without dedicated hardware TCM SRAM (`spert_arch_info.cpp` sets tcm_size = 0).
inline constexpr TargetHardwareProfile kK1X60HardwareProfile{
    /*cores_per_cluster=*/4,
    /*l1d_bytes=*/32 * 1024,
    /*cluster_l2_bytes=*/512 * 1024,
    /*has_hardware_tcm=*/false,
    /*ddr_bandwidth_bytes_per_sec=*/6.0e9,
    /*tcm_bandwidth_bytes_per_sec=*/8.0e9,
    /*l2_bandwidth_bytes_per_sec=*/8.0e9,
    /*cluster_l2_bandwidth_bytes_per_sec=*/20.0e9,
    /*pack_bandwidth_bytes_per_sec=*/5.0e9,
    /*per_core_flops_per_sec=*/6.0e9,
    /*per_core_int8_matrix_flops_per_sec=*/80.0e9,
    /*per_core_fp16_matrix_flops_per_sec=*/12.0e9,
    /*group_cost_ddr_weight=*/1.0,
    /*group_cost_tcm_weight=*/1.0,
    /*group_cost_compute_weight=*/1.0,
    /*group_cost_imbalance_weight=*/1.0,
    /*group_cost_halo_weight=*/1.0,
    /*max_parallel_loop_size=*/4,
    /*intra_cluster_barrier_sec=*/8.0e-6,
    /*cross_cluster_barrier_sec=*/25.0e-6,
};

// K3 general-purpose cores (CoreArchX100 / CoreArchX200): 4 cores (1x4), VLEN256, IME1,
// 384 KB cacheable scratch, 64 KB private L1D, 4 MB shared L2 per 4-core cluster
// (no dedicated hardware TCM).
// Measured silicon: ~17-21 GB/s 4-core DDR, ~40-43 GB/s scratch, ~35 GB/s 4-core shared L2.
inline constexpr TargetHardwareProfile kK3X100HardwareProfile{
    /*cores_per_cluster=*/4,
    /*l1d_bytes=*/64 * 1024,
    /*cluster_l2_bytes=*/4096 * 1024,
    /*has_hardware_tcm=*/false,
    /*ddr_bandwidth_bytes_per_sec=*/20.0e9,
    /*tcm_bandwidth_bytes_per_sec=*/40.0e9,
    /*l2_bandwidth_bytes_per_sec=*/15.0e9,
    /*cluster_l2_bandwidth_bytes_per_sec=*/35.0e9,
    /*pack_bandwidth_bytes_per_sec=*/12.0e9,
    /*per_core_flops_per_sec=*/10.0e9,
    /*per_core_int8_matrix_flops_per_sec=*/120.0e9,
    /*per_core_fp16_matrix_flops_per_sec=*/20.0e9,
    /*group_cost_ddr_weight=*/1.0,
    /*group_cost_tcm_weight=*/1.0,
    /*group_cost_compute_weight=*/1.0,
    /*group_cost_imbalance_weight=*/1.0,
    /*group_cost_halo_weight=*/1.0,
    /*max_parallel_loop_size=*/4,
    /*intra_cluster_barrier_sec=*/5.0e-6,
    /*cross_cluster_barrier_sec=*/12.0e-6,
};

inline constexpr const TargetHardwareProfile & GetTargetHardwareProfile(SpineCoreArchID arch) {
    switch (arch) {
        case SpineCoreArchID::CoreArchA60:
            return kK1HardwareProfile;
        case SpineCoreArchID::CoreArchX60:
            return kK1X60HardwareProfile;
        case SpineCoreArchID::CoreArchX100:
        case SpineCoreArchID::CoreArchX200:
            return kK3X100HardwareProfile;
        case SpineCoreArchID::CoreArchA100:
        case SpineCoreArchID::CoreArchA200:
        case SpineCoreArchID::CoreArchNone:
        default:
            // Default / synthetic host targets (CoreArchNone) keep K3 defaults;
            // callers gate hardware-TCM residency on non-zero runtime capacity.
            return kK3HardwareProfile;
    }
}

}  // namespace spacemit::core
