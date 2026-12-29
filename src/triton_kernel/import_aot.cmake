# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Only the exporter knows the inventory. Consume the v5 registry and archive as
# one versioned unit, including when the package is regenerated in place.
function(spacemit_import_triton root)
  if(NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
    message(FATAL_ERROR "SPACEMIT_TRITON_AOT_DIR requires a riscv64 target")
  endif()
  foreach(file IN ITEMS manifest.json triton_registry.h libspacemit_triton.a)
    if(NOT EXISTS "${root}/${file}" OR IS_DIRECTORY "${root}/${file}")
      message(
        FATAL_ERROR "Incomplete Triton AOT package: missing ${root}/${file}")
    endif()
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${root}/${file}")
  endforeach()
  file(READ "${root}/manifest.json" manifest)
  string(JSON version GET "${manifest}" version)
  string(JSON target GET "${manifest}" target)
  string(JSON count LENGTH "${manifest}" kernels)
  if(NOT version STREQUAL "5"
     OR NOT target STREQUAL "spacemit-a100"
     OR count LESS 1)
    message(FATAL_ERROR "Unsupported or empty Triton AOT package: ${root}")
  endif()
  foreach(file IN ITEMS triton_registry.h libspacemit_triton.a)
    string(JSON expected GET "${manifest}" files "${file}")
    file(SHA256 "${root}/${file}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Triton AOT package checksum mismatch: ${file}")
    endif()
  endforeach()

  add_library(spacemit_triton STATIC IMPORTED)
  set_target_properties(
    spacemit_triton
    PROPERTIES IMPORTED_LOCATION "${root}/libspacemit_triton.a"
               INTERFACE_INCLUDE_DIRECTORIES "${root}"
               INTERFACE_COMPILE_DEFINITIONS SPACEMIT_HAS_TRITON=1)
  message(STATUS "Triton AOT: ${count} kernels for ${target} in ${root}")
endfunction()
