# Dependencies shared by the full EP and the standalone core build.
include(${CMAKE_CURRENT_LIST_DIR}/spacemit_dependencies.cmake)

# DLPack is a public header dependency in both the SDK and the compiler kit.
FetchContent_Declare(
  dlpack
  URL ${DEP_URL_dlpack}
  URL_HASH SHA1=${DEP_SHA1_dlpack}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(dlpack)
set(DLPACK_INCLUDE_DIR ${dlpack_SOURCE_DIR}/include)
set(SPINE_DLPACK_FILES ${DLPACK_INCLUDE_DIR}/dlpack/dlpack.h
                       ${dlpack_SOURCE_DIR}/LICENSE)

# Use the same FetchContent name as standalone spine-kernel so both builds share
# one definition of the public scalar and packed tensor types.
FetchContent_Declare(
  spine-tensor-types
  URL ${DEP_URL_spine_tensor_types}
  URL_HASH SHA1=${DEP_SHA1_spine_tensor_types}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT} EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(spine-tensor-types)
set(SPINE_TENSOR_TYPES_INCLUDE_DIR "${spine-tensor-types_SOURCE_DIR}/include")
list(APPEND SPACEMIT_PUBLIC_INCLUDE_DIRS "${SPINE_TENSOR_TYPES_INCLUDE_DIR}")
file(GLOB SPINE_TENSOR_TYPES_HEADERS CONFIGURE_DEPENDS
     "${SPINE_TENSOR_TYPES_INCLUDE_DIR}/*.hpp")

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  fmt
  URL ${DEP_URL_fmt}
  URL_HASH SHA1=${DEP_SHA1_fmt}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(fmt)
set(FMT_INCLUDE_DIR ${fmt_SOURCE_DIR}/include)

# --------------------------------------------------------------------------- #
set(SPACEMIT_THIRDPARTY_DIR ${SPACEMIT_EP_ROOT_DIR}/thirdparty)
find_package(Threads REQUIRED)
if(SPINE_RUNTIME_SOURCE_DIR)
  cmake_path(ABSOLUTE_PATH SPINE_RUNTIME_SOURCE_DIR BASE_DIRECTORY
             "${SPACEMIT_EP_ROOT_DIR}" NORMALIZE)
  set(SPERT_BUILD_SAMPLES
      OFF
      CACHE BOOL "" FORCE)
  set(SPERT_BUILD_TESTS
      OFF
      CACHE BOOL "" FORCE)
  set(SPERT_ENABLE_TRACE
      ON
      CACHE BOOL "" FORCE)
  FetchContent_Declare(spine-runtime SOURCE_DIR "${SPINE_RUNTIME_SOURCE_DIR}"
                                     EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(spine-runtime)
  FetchContent_GetProperties(mimalloc SOURCE_DIR SPERT_MIMALLOC_SOURCE_DIR)
  set(SPERT_INCLUDE_DIR "${SPINE_RUNTIME_SOURCE_DIR}/include")
  set(SPERT_TARGET spert)
else()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64" AND SPACEMIT_BUILD_OHOS)
    set(_runtime_dep spine_runtime_riscv64_ohos)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    set(_runtime_dep spine_runtime_riscv64)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"
         AND NOT SPACEMIT_BUILD_OHOS)
    set(_runtime_dep spine_runtime_x86_64)
  else()
    message(
      FATAL_ERROR
        "No prebuilt spine-runtime for ${CMAKE_SYSTEM_PROCESSOR}. Set SPINE_RUNTIME_SOURCE_DIR."
    )
  endif()
  FetchContent_Declare(
    spine_runtime_sdk
    URL ${DEP_URL_${_runtime_dep}}
    URL_HASH "SHA1=${DEP_SHA1_${_runtime_dep}}"
    INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
  FetchContent_MakeAvailable(spine_runtime_sdk)
  # The target package is outside the toolchain sysroot.
  set(spine-runtime_DIR
      "${spine_runtime_sdk_SOURCE_DIR}/lib/cmake/spine-runtime")
  find_package(spine-runtime CONFIG REQUIRED NO_DEFAULT_PATH
               NO_CMAKE_FIND_ROOT_PATH)
  set(SPERT_INCLUDE_DIR "${spine_runtime_sdk_SOURCE_DIR}/include")
  set(SPERT_TARGET spine-runtime::spert)
  unset(_runtime_dep)
endif()
set(SPINE_RUNTIME_TARGET spacemit_core)

# --------------------------------------------------------------------------- #
set(SPINE_KERNEL_BUILD_BENCHMARKS
    OFF
    CACHE BOOL "" FORCE)
set(SPINE_KERNEL_BUILD_TEST
    OFF
    CACHE BOOL "" FORCE)
set(SPINE_KERNEL_BUILD_SHARED_LIB
    OFF
    CACHE BOOL "" FORCE)
# IME2 pack, permute and concat call RVV kernels. Keep the user's cached IME2
# preference intact when temporarily building without RVV.
if(DEFINED SPINE_KERNEL_ENABLE_RVV AND NOT SPINE_KERNEL_ENABLE_RVV)
  set(SPINE_KERNEL_ENABLE_IME2 OFF)
endif()
if(NOT DEFINED SPINE_KERNEL_SRC_DIR)
  if(NOT EXISTS "${SPACEMIT_THIRDPARTY_DIR}/spine-kernel/CMakeLists.txt")
    message(
      FATAL_ERROR
        "Initialize spine-kernel: git submodule update --init thirdparty/spine-kernel"
    )
  endif()
  FetchContent_Declare(spine-kernel SOURCE_DIR
                                    ${SPACEMIT_THIRDPARTY_DIR}/spine-kernel)
  onnxruntime_fetchcontent_makeavailable(spine-kernel)
  set(SPINE_KERNEL_TARGET spekernel)
  set(SPINE_KERNEL_SRC_DIR ${spine-kernel_SOURCE_DIR})
else()
  message(STATUS "use existed spine kernel ${SPINE_KERNEL_SRC_DIR}.")
  add_subdirectory(${SPINE_KERNEL_SRC_DIR}
                   ${CMAKE_CURRENT_BINARY_DIR}/spine_kernel)
  set(SPINE_KERNEL_TARGET spekernel)
endif()
