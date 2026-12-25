# The generated source uses these type/runtime/declaration headers and DLPack.
# Core spekernel declarations come from spe_kernel_decl.h (pure compile-time
# header); aggregate runtime/dispatch headers stay out.
set(_spine_ccpkg_headers
    ${SPINE_TENSOR_TYPES_HEADERS}
    ${SPINE_KERNEL_SRC_DIR}/inc/spe_kernel_data_types.h
    ${SPINE_KERNEL_SRC_DIR}/inc/spe_kernel_op_types.h
    ${SPINE_KERNEL_SRC_DIR}/inc/spe_kernel_decl.h
    ${SPACEMIT_EP_ROOT_DIR}/include/spacemit_ep_core.h
    ${SPACEMIT_EP_ROOT_DIR}/include/spacemit_epc_core.h)
file(MAKE_DIRECTORY "${SPINE_CCPKG_BUILD_DIR}/include")
foreach(_header IN LISTS _spine_ccpkg_headers)
  get_filename_component(_name "${_header}" NAME)
  configure_file("${_header}" "${SPINE_CCPKG_BUILD_DIR}/include/${_name}"
                 COPYONLY)
endforeach()
foreach(_file IN LISTS SPINE_DLPACK_FILES)
  get_filename_component(_name "${_file}" NAME)
  configure_file("${_file}" "${SPINE_CCPKG_BUILD_DIR}/include/dlpack/${_name}"
                 COPYONLY)
endforeach()
configure_file(
  "${spine-tensor-types_SOURCE_DIR}/LICENSE"
  "${SPINE_CCPKG_BUILD_DIR}/include/spine-tensor-types/LICENSE" COPYONLY)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv)")
  if(SPACEMIT_BUILD_OHOS)
    set(_spine_machine riscv64_ohos)
  else()
    set(_spine_machine riscv64)
  endif()
else()
  set(_spine_machine x86_64)
endif()
# These definitions are the same capability gates used by the registry itself.
get_target_property(_spine_definitions spacemit_core COMPILE_DEFINITIONS)
set(_spine_caps scalar)
foreach(_cap RVV IME1 IME2)
  if("SPINE_KERNEL_ARTIFACTS_HAS_${_cap}=1" IN_LIST _spine_definitions)
    string(TOLOWER "${_cap}" _cap_lower)
    list(APPEND _spine_caps "${_cap_lower}")
  endif()
endforeach()
list(JOIN _spine_caps "," _spine_caps)
set(_spine_kit_lib "${SPINE_CCPKG_BUILD_DIR}/lib/${_spine_machine}")
file(MAKE_DIRECTORY "${_spine_kit_lib}")
file(WRITE "${_spine_kit_lib}/target.txt"
     "machine ${_spine_machine}\nkernel_caps ${_spine_caps}\n")

add_custom_target(
  spine_ccpkg ALL
  COMMAND
    ${CMAKE_COMMAND} "-DCORE_LIBRARY=$<TARGET_LINKER_FILE:spacemit_core>"
    "-DKIT_LIB=${_spine_kit_lib}" -P
    "${CMAKE_CURRENT_LIST_DIR}/spine_ccpkg_copy_core.cmake"
  DEPENDS spacemit_core
  VERBATIM)
install(
  FILES ${_spine_ccpkg_headers}
  DESTINATION ccpkg/include
  COMPONENT SpineCcpkg)
install(
  FILES ${SPINE_DLPACK_FILES}
  DESTINATION ccpkg/include/dlpack
  COMPONENT SpineCcpkg)
install(
  FILES "${spine-tensor-types_SOURCE_DIR}/LICENSE"
  DESTINATION ccpkg/include/spine-tensor-types
  COMPONENT SpineCcpkg)
install(TARGETS spacemit_core LIBRARY DESTINATION ccpkg/lib/${_spine_machine}
                                      COMPONENT SpineCcpkg)
install(
  FILES "${_spine_kit_lib}/target.txt"
  DESTINATION ccpkg/lib/${_spine_machine}
  COMPONENT SpineCcpkg)
install(
  PROGRAMS "${SPACEMIT_EP_ROOT_DIR}/scripts/cc_env.sh"
  DESTINATION .
  COMPONENT SpineCcpkg)

# A native x86 compiler product also supplies the device core. This sub-build
# has its own cache, dependencies, staging prefix and install component; no
# device ORT/ONNX/CINN or upstream full install enters the parent prefix.
if(TARGET spine_tile_compiler_impl AND _spine_machine STREQUAL "x86_64")
  include(ExternalProject)
  set(_spine_device_args)
  foreach(
    _option
    SPACEMIT_EP_KERNEL_DEBUG_PROFILE SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL
    SPINE_KERNEL_ENABLE_RVV SPINE_KERNEL_ENABLE_IME1 SPINE_KERNEL_ENABLE_IME2)
    list(APPEND _spine_device_args "-D${_option}:BOOL=${${_option}}")
  endforeach()
  # Source overrides may share read-only downloads, never a dependency's build.
  foreach(_dep DLPACK FMT)
    if(FETCHCONTENT_SOURCE_DIR_${_dep})
      list(
        APPEND
        _spine_device_args
        "-DFETCHCONTENT_SOURCE_DIR_${_dep}:PATH=${FETCHCONTENT_SOURCE_DIR_${_dep}}"
      )
    endif()
  endforeach()
  if(RISCV_ROOT_PATH)
    list(APPEND _spine_device_args "-DRISCV_ROOT_PATH:PATH=${RISCV_ROOT_PATH}")
  endif()
  if(GNU_MACHINE)
    list(APPEND _spine_device_args "-DGNU_MACHINE:STRING=${GNU_MACHINE}")
  endif()
  list(
    APPEND
    _spine_device_args
    -DSPACEMIT_EP_BUILD_TESTS:BOOL=OFF
    -DSPACEMIT_EP_BUILD_BENCHMARKS:BOOL=OFF
    -DSPACEMIT_EP_DEPS_SOURCE:STRING=${SPACEMIT_EP_DEPS_SOURCE}
    -DSPINE_RUNTIME_SOURCE_DIR:PATH=${SPINE_RUNTIME_SOURCE_DIR}
    -DSPINE_KERNEL_SRC_DIR:PATH=${SPINE_KERNEL_SRC_DIR}
    "-DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES:PATH=${spine-tensor-types_SOURCE_DIR}"
    -DCMAKE_BUILD_TYPE:STRING=$<CONFIG>
    -DCMAKE_TOOLCHAIN_FILE:FILEPATH=${SPACEMIT_EP_ROOT_DIR}/cmake/linux_riscv64.toolchain.cmake
    -DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_BINARY_DIR}/ccpkg-riscv64/staging)
  if(SPERT_MIMALLOC_SOURCE_DIR)
    list(APPEND _spine_device_args
         "-DFETCHCONTENT_SOURCE_DIR_MIMALLOC:PATH=${SPERT_MIMALLOC_SOURCE_DIR}")
  endif()
  ExternalProject_Add(
    spine_ccpkg_riscv64
    SOURCE_DIR "${SPACEMIT_EP_ROOT_DIR}/cmake/spine_ccpkg_runtime"
    BINARY_DIR "${CMAKE_BINARY_DIR}/ccpkg-riscv64/runtime-build"
    PREFIX "${CMAKE_BINARY_DIR}/ccpkg-riscv64/project"
    CMAKE_ARGS ${_spine_device_args}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target spacemit_core
                  --config $<CONFIG>
    BUILD_ALWAYS TRUE
    BUILD_JOB_SERVER_AWARE TRUE
    INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR> --config $<CONFIG>
                    --component SpineCcpkg
    COMMAND
      ${CMAKE_COMMAND}
      "-DCORE_LIBRARY=${CMAKE_BINARY_DIR}/ccpkg-riscv64/staging/ccpkg/lib/riscv64/libspacemit_core.so"
      "-DKIT_LIB=${SPINE_CCPKG_BUILD_DIR}/lib/riscv64" -P
      "${CMAKE_CURRENT_LIST_DIR}/spine_ccpkg_copy_core.cmake"
    COMMAND
      ${CMAKE_COMMAND} -E copy_if_different
      "${CMAKE_BINARY_DIR}/ccpkg-riscv64/staging/ccpkg/lib/riscv64/target.txt"
      "${SPINE_CCPKG_BUILD_DIR}/lib/riscv64/target.txt")
  add_dependencies(spine_ccpkg spine_ccpkg_riscv64)
  install(
    DIRECTORY "${SPINE_CCPKG_BUILD_DIR}/lib/riscv64"
    DESTINATION ccpkg/lib
    COMPONENT SpineCcpkg)

  # Optional OpenHarmony RISC-V device core kit. When RISCV_OHOS_ROOT_PATH is
  # supplied (via -D or environment), build ccpkg/lib/riscv64_ohos alongside the
  # Linux glibc riscv64 kit.
  if(NOT RISCV_OHOS_ROOT_PATH AND DEFINED ENV{RISCV_OHOS_ROOT_PATH})
    file(TO_CMAKE_PATH "$ENV{RISCV_OHOS_ROOT_PATH}" RISCV_OHOS_ROOT_PATH)
  endif()
  set(RISCV_OHOS_ROOT_PATH
      "${RISCV_OHOS_ROOT_PATH}"
      CACHE
        PATH
        "Optional OHOS RISC-V toolchain root for building ccpkg/lib/riscv64_ohos"
  )
  if(RISCV_OHOS_ROOT_PATH)
    set(_spine_ohos_args)
    foreach(
      _option
      SPACEMIT_EP_KERNEL_DEBUG_PROFILE SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL
      SPINE_KERNEL_ENABLE_RVV SPINE_KERNEL_ENABLE_IME1 SPINE_KERNEL_ENABLE_IME2)
      list(APPEND _spine_ohos_args "-D${_option}:BOOL=${${_option}}")
    endforeach()
    foreach(_dep DLPACK FMT)
      if(FETCHCONTENT_SOURCE_DIR_${_dep})
        list(
          APPEND
          _spine_ohos_args
          "-DFETCHCONTENT_SOURCE_DIR_${_dep}:PATH=${FETCHCONTENT_SOURCE_DIR_${_dep}}"
        )
      endif()
    endforeach()
    list(
      APPEND
      _spine_ohos_args
      "-DRISCV_OHOS_ROOT_PATH:PATH=${RISCV_OHOS_ROOT_PATH}"
      -DSPACEMIT_BUILD_OHOS:BOOL=ON
      -DSPACEMIT_EP_BUILD_TESTS:BOOL=OFF
      -DSPACEMIT_EP_BUILD_BENCHMARKS:BOOL=OFF
      -DSPACEMIT_EP_DEPS_SOURCE:STRING=${SPACEMIT_EP_DEPS_SOURCE}
      -DSPINE_RUNTIME_SOURCE_DIR:PATH=${SPINE_RUNTIME_SOURCE_DIR}
      -DSPINE_KERNEL_SRC_DIR:PATH=${SPINE_KERNEL_SRC_DIR}
      "-DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES:PATH=${spine-tensor-types_SOURCE_DIR}"
      -DCMAKE_BUILD_TYPE:STRING=$<CONFIG>
      -DCMAKE_TOOLCHAIN_FILE:FILEPATH=${SPACEMIT_EP_ROOT_DIR}/cmake/oh_riscv64.toolchain.cmake
      -DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_BINARY_DIR}/ccpkg-riscv64-ohos/staging
    )
    if(SPERT_MIMALLOC_SOURCE_DIR)
      list(
        APPEND _spine_ohos_args
        "-DFETCHCONTENT_SOURCE_DIR_MIMALLOC:PATH=${SPERT_MIMALLOC_SOURCE_DIR}")
    endif()
    ExternalProject_Add(
      spine_ccpkg_riscv64_ohos
      SOURCE_DIR "${SPACEMIT_EP_ROOT_DIR}/cmake/spine_ccpkg_runtime"
      BINARY_DIR "${CMAKE_BINARY_DIR}/ccpkg-riscv64-ohos/runtime-build"
      PREFIX "${CMAKE_BINARY_DIR}/ccpkg-riscv64-ohos/project"
      CMAKE_ARGS ${_spine_ohos_args}
      BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target spacemit_core
                    --config $<CONFIG>
      BUILD_ALWAYS TRUE
      BUILD_JOB_SERVER_AWARE TRUE
      INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR> --config $<CONFIG>
                      --component SpineCcpkg
      COMMAND
        ${CMAKE_COMMAND}
        "-DCORE_LIBRARY=${CMAKE_BINARY_DIR}/ccpkg-riscv64-ohos/staging/ccpkg/lib/riscv64_ohos/libspacemit_core.so"
        "-DKIT_LIB=${SPINE_CCPKG_BUILD_DIR}/lib/riscv64_ohos" -P
        "${CMAKE_CURRENT_LIST_DIR}/spine_ccpkg_copy_core.cmake"
      COMMAND
        ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_BINARY_DIR}/ccpkg-riscv64-ohos/staging/ccpkg/lib/riscv64_ohos/target.txt"
        "${SPINE_CCPKG_BUILD_DIR}/lib/riscv64_ohos/target.txt")
    add_dependencies(spine_ccpkg spine_ccpkg_riscv64_ohos)
    install(
      DIRECTORY "${SPINE_CCPKG_BUILD_DIR}/lib/riscv64_ohos"
      DESTINATION ccpkg/lib
      COMPONENT SpineCcpkg)
  endif()
endif()

# Explicit compiler/test target builds need the kit as well as the default ALL.
if(TARGET spine_tile_compiler_impl)
  add_dependencies(spine_tile_compiler_impl spine_ccpkg)
endif()
if(TARGET onnxruntime_ep_spacemit)
  add_dependencies(onnxruntime_ep_spacemit spine_ccpkg)
endif()
