cmake_minimum_required(VERSION 3.30)
include(CheckCXXCompilerFlag)
include(CheckCSourceCompiles)

project(onnxruntime_ep_spacemit)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_TLS_VERIFY OFF)
set(FETCHCONTENT_QUIET ON)

# Static analysis: clang-tidy and GCC's -fanalyzer both consume this file, so it
# is generated unconditionally. It costs one extra file in the build tree and no
# build time. Consumers must export it from a *native* configure, not a cross
# compile: clang-tidy rejects a riscv64 sysroot's libstdc++.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_COMPILER_IS_GNUCXX)
  add_compile_options(-Wno-unused-function -Wno-unused-parameter
                      -Wno-pointer-arith -Wno-narrowing -fomit-frame-pointer)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
elseif(MSVC)
  add_compile_options(/wd4100 /wd4505)
endif()

option(SPACEMIT_EP_BUILD_SAMPLES "build all samples" ON)
option(SPACEMIT_EP_BUILD_TESTS "build all tests" OFF)
option(SPACEMIT_EP_BUILD_TOOLS "build tools" OFF)
option(SPACEMIT_EP_BUILD_BENCHMARKS "build benchmarks" OFF)
option(SPACEMIT_EP_BUILD_PYTHON "build python" OFF)
option(SPACEMIT_EP_BUILD_DUMP_IO_TENSOR "build dump io tensor" ON)
option(SPACEMIT_EP_KERNEL_DEBUG_PROFILE "build kernel debug profile" ON)
option(SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL
       "build kernel debug profile with more details" OFF)
option(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
       "build with in-process MLIR (spine-mlir) lowering" OFF)
# The EPC runtime is always built; its wheel remains independently selectable.
# On first configure the wheel default follows the general Python option.
option(SPACEMIT_EP_BUILD_EPC_PYTHON "build standalone EPC Python wheel"
       ${SPACEMIT_EP_BUILD_PYTHON})

set(SPACEMIT_EP_ROOT_DIR ${CMAKE_CURRENT_LIST_DIR})
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(SPACEMIT_EP_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}/spacemit_ep")
file(READ "${SPACEMIT_EP_ROOT_DIR}/VERSION_NUMBER" SPACEMIT_EP_VERSION)
string(STRIP "${SPACEMIT_EP_VERSION}" SPACEMIT_EP_VERSION)
string(REGEX MATCH "^[0-9]+" SPACEMIT_EP_SOVERSION "${SPACEMIT_EP_VERSION}")
string(REGEX MATCH "^[0-9]+(\\.[0-9]+)*" SPACEMIT_EP_CMAKE_VERSION
             "${SPACEMIT_EP_VERSION}")
set(SPACEMIT_PUBLIC_INCLUDE_DIRS
    ${CMAKE_CURRENT_BINARY_DIR}/include ${SPACEMIT_EP_ROOT_DIR}/include
    ${SPACEMIT_EP_ROOT_DIR}/src)
set(SPINE_CCPKG_BUILD_DIR "${CMAKE_BINARY_DIR}/ccpkg")
include(cmake/spacemit_targets.cmake)

option(SPACEMIT_BUILD_OHOS
       "OpenHarmony (musl) build: enable the EP's dlopen-safety link flags" OFF)

set(ONNXRUNTIME_INSTALL_DIR
    ""
    CACHE PATH "Installed ONNX Runtime SDK prefix (auto-fetched when empty)")
if(NOT ONNXRUNTIME_INSTALL_DIR)
  include(cmake/spacemit_dependencies.cmake)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv)" AND SPACEMIT_BUILD_OHOS)
    set(_ort_sdk_dep onnxruntime_rv64_ohos)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv)")
    set(_ort_sdk_dep onnxruntime_rv64)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(_ort_sdk_dep onnxruntime_x86_64)
  else()
    message(
      FATAL_ERROR
        "No prebuilt ONNX Runtime SDK for ${CMAKE_SYSTEM_PROCESSOR} "
        "(SPACEMIT_BUILD_OHOS=${SPACEMIT_BUILD_OHOS}); "
        "set ONNXRUNTIME_INSTALL_DIR explicitly.")
  endif()
  FetchContent_Declare(
    onnxruntime_sdk
    URL ${DEP_URL_${_ort_sdk_dep}}
    URL_HASH "SHA1=${DEP_SHA1_${_ort_sdk_dep}}"
    INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
  FetchContent_MakeAvailable(onnxruntime_sdk)
  set(ONNXRUNTIME_INSTALL_DIR
      "${onnxruntime_sdk_SOURCE_DIR}"
      CACHE PATH "Installed ONNX Runtime SDK prefix (auto-fetched when empty)"
            FORCE)
  unset(_ort_sdk_dep)
endif()

unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
unset(ONNXRUNTIME_LIBRARY CACHE)
find_path(
  ONNXRUNTIME_INCLUDE_DIR onnxruntime_c_api.h
  PATHS "${ONNXRUNTIME_INSTALL_DIR}/include"
        "${ONNXRUNTIME_INSTALL_DIR}/include/onnxruntime"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH NO_CACHE REQUIRED)
find_library(
  ONNXRUNTIME_LIBRARY onnxruntime
  PATHS "${ONNXRUNTIME_INSTALL_DIR}/lib" "${ONNXRUNTIME_INSTALL_DIR}/lib64"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH NO_CACHE REQUIRED)
add_library(onnxruntime UNKNOWN IMPORTED)
set_target_properties(
  onnxruntime
  PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
             INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime SDK: ${ONNXRUNTIME_INSTALL_DIR}")
message(STATUS "SpacemiT ORT EP version: ${SPACEMIT_EP_VERSION}")

if(NOT DEFINED SPACEMIT_EP_PROVIDER_EXPORT_API)
  set(PROVIDER_EXPORT_API "SpaceMIT")
else()
  set(PROVIDER_EXPORT_API "${SPACEMIT_EP_PROVIDER_EXPORT_API}")
endif()

set(PROVIDER_VERSION "${SPACEMIT_EP_VERSION}")
string(TIMESTAMP PROVIDER_BUILD_DATE "%Y-%m-%d")

configure_file(
  include/onnxruntime_ep_spacemit_env.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/onnxruntime_ep_spacemit_env.h @ONLY)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv)")
  set(RISCV
      ON
      CACHE BOOL "")
endif()

# --------------------------------------------------------------------------- #
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND CMAKE_CXX_COMPILER_ID MATCHES
                                           "GNU|Clang")
  add_compile_options("-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=")
endif()

set(ONNXRUNTIME_PUBLIC_INCLUDE_DIRS ${ONNXRUNTIME_INCLUDE_DIR})

set(_spacemit_restore_empty_build_type OFF)
if(CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
  set(_spacemit_restore_empty_build_type ON)
endif()
include(cmake/spacemit_extern.cmake)

# Shared runtime context and generated code use the kernel type headers.
list(APPEND SPACEMIT_PUBLIC_INCLUDE_DIRS ${SPINE_KERNEL_SRC_DIR}/inc)
if(_spacemit_restore_empty_build_type)
  unset(CMAKE_BUILD_TYPE)
endif()
unset(_spacemit_restore_empty_build_type)

# ONNX and protobuf are built by the EP itself (see cmake/spacemit_extern.cmake)
# instead of being borrowed from ONNX Runtime's build tree. This has to come
# after the include above, because spacemit_extern.cmake is what defines
# ONNX_SOURCE_INCLUDE_DIRS and PROTOBUF_INCLUDE_DIR.
set(ONNX_PUBLIC_INCLUDE_DIRS ${ONNX_SOURCE_INCLUDE_DIRS}
                             ${PROTOBUF_INCLUDE_DIR})

set(ONNX_LIB onnx onnx_proto)
set(ONNXRUNTIME_LIB onnxruntime)

# --------------------------------------------------------------------------- #
# Paddle headers live under src/ (which is in SPACEMIT_PUBLIC_INCLUDE_DIRS), so
# targets across src/ and test/ may include them without linking paddle_common.
if(SPACEMIT_BUILD_OHOS)
  # OpenHarmony uses musl libc, which does not ship <execinfo.h>.
  add_compile_definitions(PADDLE_WITH_MUSL)
endif()
# Upstream Paddle dtype headers specialize std::is_{pod,floating_point,signed,
# unsigned} for float16/bfloat16/float8/complex. Clang 20+ with libc++ diagnoses
# these as -Winvalid-specialization errors unless explicitly disabled.
check_cxx_compiler_flag("-Winvalid-specialization"
                        SPACEMIT_HAS_INVALID_SPECIALIZATION_FLAG)
if(SPACEMIT_HAS_INVALID_SPECIALIZATION_FLAG)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-invalid-specialization>)
endif()

add_subdirectory(src)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/onnxruntime_ep_spacemit_env.h
        DESTINATION ${SPACEMIT_EP_INSTALL_INCLUDEDIR})

# Install the public core/context and EPC runtime headers.
spine_install_core_headers()
install(FILES include/spacemit_epc.h
        DESTINATION ${SPACEMIT_EP_INSTALL_INCLUDEDIR})

# ── CMake package config and pkg-config files (mirrors ORT SDK layout) ──
set(SPACEMIT_EP_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/spacemit_ep")
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/spacemit_epConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/spacemit_epConfig.cmake"
  INSTALL_DESTINATION "${SPACEMIT_EP_CMAKE_INSTALL_DIR}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/spacemit_epConfigVersion.cmake"
  VERSION "${SPACEMIT_EP_CMAKE_VERSION}"
  COMPATIBILITY SameMajorVersion)

install(
  EXPORT spacemit_epTargets
  FILE spacemit_epTargets.cmake
  NAMESPACE spacemit_ep::
  DESTINATION "${SPACEMIT_EP_CMAKE_INSTALL_DIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/spacemit_epConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/spacemit_epConfigVersion.cmake"
        DESTINATION "${SPACEMIT_EP_CMAKE_INSTALL_DIR}")

foreach(_pc_name IN ITEMS spacemit_ep spacemit_core spacemit_epc_runtime)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_pc_name}.pc.in"
                 "${CMAKE_CURRENT_BINARY_DIR}/${_pc_name}.pc" @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${_pc_name}.pc"
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
endforeach()
unset(_pc_name)

# --------------------------------------------------------------------------- #
# The internal export sink is needed by the EP even without product tools.
add_subdirectory(tools)

# --------------------------------------------------------------------------- #
# PYTHON API
if(SPACEMIT_EP_BUILD_PYTHON)
  find_package(Python3 REQUIRED)
  if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    set(PLAT_FULL_NAME "linux_${CMAKE_SYSTEM_PROCESSOR}")
  else()
    set(PLAT_FULL_NAME "unknown_${CMAKE_SYSTEM_PROCESSOR}")
  endif()

  add_custom_target(
    spacemit_ep_python_dir ALL
    COMMAND rm -rf ${CMAKE_CURRENT_BINARY_DIR}/python
    COMMAND cp -r ${SPACEMIT_EP_ROOT_DIR}/python
            ${CMAKE_CURRENT_BINARY_DIR}/python
    DEPENDS onnxruntime_ep_spacemit)

  add_custom_target(
    spacemit_ep_python_wheel ALL
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:onnxruntime_ep_spacemit>
            ./onnxruntime_ep_spacemit/
    COMMAND ${CMAKE_STRIP}
            onnxruntime_ep_spacemit/$<TARGET_FILE_NAME:onnxruntime_ep_spacemit>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:spacemit_core>
            ./onnxruntime_ep_spacemit/$<TARGET_SONAME_FILE_NAME:spacemit_core>
    COMMAND cp ${SPACEMIT_EP_ROOT_DIR}/VERSION_NUMBER ./
    COMMAND cp ${SPACEMIT_EP_ROOT_DIR}/requirements.txt ./
    COMMAND ${CMAKE_COMMAND} -E copy "${SPACEMIT_EP_ROOT_DIR}/LICENSE" ./
    COMMAND
      ${CMAKE_COMMAND} -E copy "${SPACEMIT_EP_ROOT_DIR}/THIRD-PARTY-NOTICES.md"
      ./onnxruntime_ep_spacemit/
    COMMAND
      ${CMAKE_COMMAND} -E copy_directory "${SPACEMIT_EP_ROOT_DIR}/LICENSES"
      ./onnxruntime_ep_spacemit/LICENSES
    COMMAND ${Python3_EXECUTABLE} setup.py bdist_wheel --plat=${PLAT_FULL_NAME}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/python
    DEPENDS onnxruntime_ep_spacemit spacemit_core spacemit_ep_python_dir)

  install(
    DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/python/dist/
    DESTINATION python
    FILES_MATCHING
    PATTERN "onnxruntime_ep_spacemit*.whl")
endif()

if(SPACEMIT_EP_BUILD_EPC_PYTHON)
  include(cmake/spacemit_epc_python.cmake)
endif()

# --------------------------------------------------------------------------- #
# TEST AND BENCHMARK
if(SPACEMIT_EP_BUILD_TESTS)
  enable_testing()
endif()

if(SPACEMIT_EP_BUILD_TESTS OR SPACEMIT_EP_BUILD_BENCHMARKS)
  add_subdirectory(test)
endif()

# --------------------------------------------------------------------------- #

if(SPACEMIT_EP_BUILD_SAMPLES)
  add_subdirectory(samples)
endif()

install(
  FILES doc/samples/README.md
        doc/samples/README_CN.md
        samples/CMakeLists.txt
        samples/onnxruntime_ep_demo.cc
        samples/onnxruntime_ep_demo.py
        samples/onnxruntime_custom_op_demo.cc
        samples/onnxruntime_custom_op_demo.h
        samples/epc_model_runner.cc
        samples/epc_yolo_test.py
        samples/imagenet_labels.h
        samples/utils.h
  DESTINATION samples)

install(FILES tools/epc_imagenet_test/create_imagenet_test_list.py
        DESTINATION tools/epc_imagenet_test)

# Build-tree and installed kits share the same architecture-specific layout.
include(cmake/spine_ccpkg.cmake)
