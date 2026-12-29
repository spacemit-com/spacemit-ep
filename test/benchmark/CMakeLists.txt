# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_subdirectory(contrib_ops)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  add_subdirectory(spine_kernel_ext)
else()
  message(STATUS "Skipping spine_kernel_ext RVV benchmarks: RVV is unavailable")
endif()
