add_subdirectory(utils)
add_subdirectory(core)
add_subdirectory(framework)
add_subdirectory(optimizer)
add_subdirectory(spine_kernel_ext)

set(PADDLE_INC ${CMAKE_SOURCE_DIR}/src)
set(PADDLE_SRC_INC ${CMAKE_SOURCE_DIR}/src)
add_subdirectory(paddle)
add_subdirectory(backend)
add_subdirectory(frontend)

# The standalone runtime uses core and external SpeRT without CINN or the EP.
add_subdirectory(epc_runtime)

# The ORT adapter is built alongside the engine and standalone runtime.

set(TARGET_NAME onnxruntime_ep_spacemit)
spine_add_shared_library(${TARGET_NAME}
                         frontend/onnxruntime/spacemit_ep_lib_entry.cc)

target_compile_definitions(${TARGET_NAME}
                           PRIVATE SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}")
target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${CMAKE_SOURCE_DIR}/include
  INTERFACE $<INSTALL_INTERFACE:${SPACEMIT_EP_INSTALL_INCLUDEDIR}>)

target_link_libraries(
  ${TARGET_NAME}
  PRIVATE -Wl,--start-group
          spine_optimizer
          spine_framework
          -Wl,--whole-archive
          spine_operator_impl
          -Wl,--no-whole-archive
          spine_frontend
          spine_frontend_onnxruntime
          spine_backend
          spine_utils
          -Wl,--end-group
          ${ONNX_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS}
          ${SPINE_RUNTIME_TARGET}
          ${CMAKE_DL_LIBS})
set(SPACEMIT_EP_VERSION_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/spacemit_ep.lds")
target_link_options(${TARGET_NAME} PRIVATE
                    "LINKER:--version-script=${SPACEMIT_EP_VERSION_SCRIPT}")
set_property(
  TARGET ${TARGET_NAME}
  APPEND
  PROPERTY LINK_DEPENDS "${SPACEMIT_EP_VERSION_SCRIPT}")
spine_check_riscv_kernel_links(${TARGET_NAME})
spine_apply_ohos_shared_link_options(${TARGET_NAME})

# MLIR registries live in the final EP DSO only. Concrete executors are
# referenced by the factory; no composite-operator registration is needed.
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                           -Wl,--no-whole-archive)
endif()
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  spine_link_mlir(${TARGET_NAME})
endif()

install(
  TARGETS ${TARGET_NAME}
  EXPORT spacemit_epTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
