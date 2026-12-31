# CINN compiler integration for SpacemiT EP.
#
# The migrated Paddle tree (src/paddle) keeps its original "paddle/..." include
# layout, so the single include root below resolves paddle/cinn, paddle/common,
# paddle/pir/include, paddle/phi, etc. This file deliberately replaces Paddle's
# own build macros (core_gather_headers / gather_srcs / cinn_cc_library), which
# are not part of this migration.
#
# Only the compiler infrastructure + x86 EmitC path is built here. LLVM / CUDA /
# ROCm / SYCL / HIP / custom-device backends and their runtimes were removed
# from the tree; the small residual llvm:: utility surface (ArrayRef /
# SmallVector / Intrinsics / Casting) is provided by header stubs under
# compiler_compat/.

set(PADDLE_ROOT ${CMAKE_CURRENT_LIST_DIR})
set(PADDLE_INC ${CMAKE_SOURCE_DIR}/src)
set(PADDLE_SRC_INC ${CMAKE_SOURCE_DIR}/src)
set(PADDLE_COMPAT_INC ${PADDLE_ROOT}/compiler_compat)

# --------------------------------------------------------------------------- #
# Paddle common (minimal runtime subset referenced by PIR and CINN).
set(PADDLE_COMMON_SRCS
    ${PADDLE_ROOT}/common/errors.cc
    ${PADDLE_ROOT}/common/enforce.cc
    ${PADDLE_ROOT}/common/flags.cc
    ${PADDLE_ROOT}/common/flags_native.cc
    ${PADDLE_ROOT}/common/ddim.cc
    ${PADDLE_ROOT}/common/performance_statistician.cc)

spine_add_static_library(paddle_common ${PADDLE_COMMON_SRCS})
target_include_directories(paddle_common PUBLIC ${PADDLE_INC})
target_compile_definitions(paddle_common PUBLIC PADDLE_WITH_GLOG
                                                PADDLE_WITH_CINN)
target_link_libraries(paddle_common PUBLIC ${GLOG_LIB})
target_compile_features(paddle_common PRIVATE cxx_std_17)

# --------------------------------------------------------------------------- #
# phi_meta: minimal re-implemented operator framework (types + tensor meta +
# shape inference + generic CPU kernels) for the ~90 supported ops.
file(GLOB_RECURSE PHI_META_SRCS CONFIGURE_DEPENDS ${PADDLE_ROOT}/phi_meta/*.cc)
list(SORT PHI_META_SRCS)

spine_add_static_library(phi_meta ${PHI_META_SRCS})
target_include_directories(phi_meta PUBLIC ${PADDLE_INC})
target_compile_definitions(phi_meta PUBLIC PADDLE_WITH_GLOG)
target_compile_features(phi_meta PRIVATE cxx_std_17)
target_compile_options(phi_meta PRIVATE -fpermissive -Wno-narrowing)
# phi_meta allocates through the shared memory pool, which now lives in
# libspacemit_core.so (target spacemit_core).
target_link_libraries(phi_meta PUBLIC paddle_common ${SPINE_RUNTIME_TARGET})

# --------------------------------------------------------------------------- #
# PIR core + shape/control_flow dialects + the fluid operator/kernel dialects.
file(GLOB PIR_CORE_SRCS ${PADDLE_ROOT}/pir/src/core/*.cc)
file(GLOB PIR_PATTERN_SRCS ${PADDLE_ROOT}/pir/src/pattern_rewrite/*.cc)
file(GLOB PIR_PASS_SRCS ${PADDLE_ROOT}/pir/src/pass/*.cc)
file(GLOB PIR_SHAPE_UTILS ${PADDLE_ROOT}/pir/src/dialect/shape/utils/*.cc)
file(GLOB PIR_SHAPE_IR ${PADDLE_ROOT}/pir/src/dialect/shape/ir/*.cc)
file(GLOB PIR_SHAPE_TRANSFORMS
     ${PADDLE_ROOT}/pir/src/dialect/shape/transforms/*.cc)
file(GLOB PIR_SHAPE_IFACE
     ${PADDLE_ROOT}/pir/src/dialect/shape/interface/infer_symbolic_shape/*.cc)
file(GLOB PIR_CF_IR ${PADDLE_ROOT}/pir/src/dialect/control_flow/ir/*.cc)

# The fluid operator dialect (fluid/pir/dialect/operator) depends on generated
# pd_op.h / pd_op.cc produced by Paddle's Python op codegen, which is not wired
# up yet. Exclude it; the PIR core, shape/control_flow dialects, and kernel
# dialect remain and cover the compiler's PIR infrastructure.
spine_add_static_library(
  paddle_pir_core
  ${PIR_CORE_SRCS}
  ${PIR_PATTERN_SRCS}
  ${PIR_PASS_SRCS}
  ${PIR_SHAPE_UTILS}
  ${PIR_SHAPE_IR}
  ${PIR_SHAPE_TRANSFORMS}
  ${PIR_SHAPE_IFACE}
  ${PIR_CF_IR})
target_include_directories(paddle_pir_core PUBLIC ${PADDLE_INC}
                                                  ${DLPACK_INCLUDE_DIR})
target_compile_definitions(paddle_pir_core PUBLIC PADDLE_WITH_GLOG IR_LIBRARY)
target_compile_features(paddle_pir_core PRIVATE cxx_std_17)
target_compile_options(paddle_pir_core PRIVATE -fpermissive -Wno-narrowing)
target_link_libraries(
  paddle_pir_core
  PUBLIC paddle_common
  PRIVATE ${GLOG_LIB})

# --------------------------------------------------------------------------- #
# Paddle operator dialect (paddle::dialect): the reduced pd_op surface lifted
# from upstream (op types/attributes/utils + generated generic ops + manual ops
# + shape/symbolic-shape inference bridges). Shared by the frontend and CINN.
set(PADDLE_OPERATOR_DIALECT_SRCS
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/op_dialect.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/op_type.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/op_attribute.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/assign_value.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/manual_op.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/spine_op.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/ir/pd_op_type_ids.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/interface/infer_rule.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/interface/infermeta.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/interface/axis_role.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/utils/utils.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/operator/utils/shape_analysis_utils.cc
    ${PADDLE_ROOT}/fluid_meta/pir/dialect/kernel/ir/kernel_dialect.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/buffer_alias_analysis.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/dead_code_elimination_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/shape_inference_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/qdq_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/qdq_propagate_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/swish_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/activation_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/transpose_rewrite_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/conv_expand_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/gelu_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/geglu_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/swiglu_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/rotary_embedding_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/patch_embed_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/attention_layout_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/attention_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/attention_precision_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/matmul_dequant_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/layernorm_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/matmul_canonicalize_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/einsum_legalize_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/matmul_integer_legalize_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/tensor_view_canonicalize_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/scalar_gather_to_slice_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/slice_propagation_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/slice_to_split_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/shared_weight_batch_merge_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/adjacent_reduction_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/pool_global_canonicalize_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/se_module_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/yolo_decode_transpose_elimination_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/external_port_copy_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/constant_folding_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/general/identity_op_clean_pass.cc
    ${PADDLE_ROOT}/fluid_meta/pir/drr/src/ir_operation_factory.cc
    ${PADDLE_ROOT}/fluid_meta/pir/drr/src/match_context.cc
    ${PADDLE_ROOT}/fluid_meta/pir/drr/src/pattern_context.cc
    ${PADDLE_ROOT}/fluid_meta/pir/drr/src/pattern_graph.cc
    ${PADDLE_ROOT}/fluid_meta/pir/drr/src/rewrite_pattern.cc)

spine_add_static_library(paddle_operator_dialect
                         ${PADDLE_OPERATOR_DIALECT_SRCS})
target_include_directories(paddle_operator_dialect PUBLIC ${PADDLE_INC})
target_compile_definitions(paddle_operator_dialect PUBLIC PADDLE_WITH_GLOG
                                                          IR_LIBRARY)
target_compile_features(paddle_operator_dialect PRIVATE cxx_std_17)
target_compile_options(paddle_operator_dialect PRIVATE -fpermissive)
target_link_libraries(
  paddle_operator_dialect
  PUBLIC paddle_pir_core phi_meta
  PRIVATE ${GLOG_LIB})

# --------------------------------------------------------------------------- #
add_subdirectory(frontend)

# CINN compiler core. Recursively compile everything under cinn/ except the
# retained-platform-incompatible units below.
file(GLOB_RECURSE CINN_SRCS CONFIGURE_DEPENDS ${PADDLE_ROOT}/cinn/*.cc)
list(SORT CINN_SRCS)

# Test translation units are not part of the library.
list(FILTER CINN_SRCS EXCLUDE REGEX "_test\\.cc$")
list(FILTER CINN_SRCS EXCLUDE REGEX "/gtest_main\\.cc$")
# The generated x86 builtin source uses AVX intrinsics and is not part of
# non-x86 targets.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  list(FILTER CINN_SRCS EXCLUDE REGEX "backends/_x86_builtin_source\\.cc$")
endif()
# LLVM-JIT emitters/driver (replaced by the host EmitC path; LLVM is not
# bundled).
list(FILTER CINN_SRCS EXCLUDE REGEX "extern_func_emitter_builtin\\.cc$")
list(FILTER CINN_SRCS EXCLUDE REGEX "hlir/framework/pir_compiler\\.cc$")
# PIR-op-dialect frontends depend on generated code (pd_op.h / cinn_op.h) that
# requires Paddle's Python op codegen; excluded until that codegen is wired up.
# The `transforms/` subdir depends on the (removed) fluid kernel dialect /
# framework / drr / transforms, so it stays excluded for now. The PIR adapter +
# dynamic-shape group schedule + operator fusion depend on the pd_op dialect
# (now generated); group_schedule/search needs GiNaC, so keep it excluded.
list(FILTER CINN_SRCS EXCLUDE REGEX "ir/group_schedule/search/")
# Optional accelerator/math runtimes and GPU/ginac-dependent passes that need
# external libraries (OpenBLAS, MKL, oneDNN, GiNaC) not part of this build.
list(FILTER CINN_SRCS EXCLUDE REGEX "optim/transform_gpu_forloop\\.cc$")
list(FILTER CINN_SRCS EXCLUDE REGEX "ir/group_schedule/search/")

message(STATUS "paddle_cinn: compiling ${CMAKE_SOURCE_DIR} sources")

set(PADDLE_CINN_TRANSFORMS
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/sub_graph_detector.cc
    ${PADDLE_ROOT}/fluid_meta/pir/transforms/build_cinn_pass.cc)
list(FILTER CINN_SRCS EXCLUDE REGEX "ir/group_schedule/config/file_database\\.cc$")
spine_add_static_library(paddle_cinn ${CINN_SRCS} ${PADDLE_CINN_TRANSFORMS}
                         ${PADDLE_ROOT}/frontend/passes_target_specialization.cc)
target_include_directories(
  paddle_cinn BEFORE
  PRIVATE ${PADDLE_COMPAT_INC}
  PUBLIC ${PADDLE_INC} ${DLPACK_INCLUDE_DIR} ${ISL_INCLUDE_DIR})
target_compile_definitions(paddle_cinn PUBLIC PADDLE_WITH_CINN SPACEMIT_EP_CINN_BUILD=1
                                              PADDLE_WITH_GLOG IR_LIBRARY)
target_compile_features(paddle_cinn PRIVATE cxx_std_20)
target_compile_options(
  paddle_cinn
  PRIVATE -fpermissive
          -Wno-unused-function
          -Wno-unused-parameter
          -Wno-unused-variable
          -Wno-unused-but-set-variable
          -Wno-sign-compare
          -Wno-narrowing
          -Wno-implicit-fallthrough
          -Wno-maybe-uninitialized
          -Wno-reorder
          -Wno-deprecated-declarations
          -Wno-overloaded-virtual
          -Wno-missing-field-initializers
          -Wno-ignored-qualifiers
          -Wno-old-style-cast
          -Wno-shadow
          -Wno-conversion
          -Wno-format
          -Wno-non-virtual-dtor
          -Wno-invalid-offsetof
          -Wno-uninitialized
          -Wno-write-strings
          -Wno-return-type
          -Wno-tautological-compare
          -Wno-terminate
          -Wno-init-list-lifetime
          -Wno-overflow
          -Wno-unused-result
          -Wno-multichar)

target_link_libraries(
  paddle_cinn
  PUBLIC paddle_pir_core paddle_operator_dialect spacemit_core
  PRIVATE ${GLOG_LIB} ${ABSEIL_LIBS} ${CMAKE_DL_LIBS})

if(TARGET isl)
  add_dependencies(paddle_cinn isl)
endif()
target_link_libraries(paddle_cinn PRIVATE ${ISL_LIB})
