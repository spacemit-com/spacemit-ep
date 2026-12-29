// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

namespace spacemit::core {

constexpr const char * SPERT_BACKEND = "SPERT_BACKEND";

// set intra thread num for EP
constexpr const char * SPACEMIT_EP_INTRA_THREAD_NUM        = "SPACEMIT_EP_INTRA_THREAD_NUM";
constexpr const char * SPACEMIT_EP_INTRA_THREAD_AFFINITY   = "SPACEMIT_EP_INTRA_THREAD_AFFINITY";
// whether to use global thread pool, default to false for better performance,
// can be set to true for better stability in some cases
constexpr const char * SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD = "SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD";

constexpr const char * SPACEMIT_EP_DISABLE_OP_TYPE_FILTER        = "SPACEMIT_EP_DISABLE_OP_TYPE_FILTER";
constexpr const char * SPACEMIT_EP_DISABLE_OP_NAME_FILTER        = "SPACEMIT_EP_DISABLE_OP_NAME_FILTER";
// Provider-only selection, fixed for the lifetime of the EP instance.
constexpr const char * SPACEMIT_EP_IMPL_BACKEND                  = "SPACEMIT_EP_IMPL_BACKEND";
constexpr const char * SPACEMIT_EP_USE_TRITON                    = "SPACEMIT_EP_USE_TRITON";
constexpr const char * SPACEMIT_EP_TRITON_LIBRARY                = "SPACEMIT_EP_TRITON_LIBRARY";
// Host-side compile fan-out for the tile compiler's own stages. Unset (or 0)
// means auto = max(1, hardware_concurrency() / 4); 1 means serial. It affects
// compile time only -- the compiled result is the same for every value.
constexpr const char * SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS = "SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS";

// Device-side toolchain configuration for EPC compilation. Provider options
// take precedence over environment settings, then the backend default. The
// EPC_ spelling is canonical; the TILE_COMPILER_* spellings are legacy
// aliases and conflicting values at the same priority are rejected.
constexpr const char * SPACEMIT_EPC_DEVICE_CXX                    = "SPACEMIT_EPC_DEVICE_CXX";
constexpr const char * SPACEMIT_EPC_DEVICE_MARCH                  = "SPACEMIT_EPC_DEVICE_MARCH";
constexpr const char * SPACEMIT_EPC_DEVICE_CCPKG_DIR              = "SPACEMIT_EPC_DEVICE_CCPKG_DIR";
constexpr const char * SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH     = "SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH";
constexpr const char * SPACEMIT_EP_TILE_COMPILER_CXX              = "SPACEMIT_EP_TILE_COMPILER_CXX";
constexpr const char * SPACEMIT_EP_TILE_COMPILER_MARCH            = "SPACEMIT_EP_TILE_COMPILER_MARCH";
constexpr const char * SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX       = "SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX";
constexpr const char * SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR = "SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR";

constexpr const char * SPACEMIT_EP_DUMP_SUBGRAPHS = "SPACEMIT_EP_DUMP_SUBGRAPHS";
constexpr const char * SPACEMIT_EP_DUMP_TENSORS   = "SPACEMIT_EP_DUMP_TENSORS";
constexpr const char * SPACEMIT_EP_DUMP_PREFIX    = "SPACEMIT_EP_DUMP_PREFIX";
constexpr const char * SPACEMIT_EP_DEBUG_PROFILE  = "SPACEMIT_EP_DEBUG_PROFILE";

constexpr const char * SPACEMIT_EP_DISABLE_TLS_RELEASE = "SPACEMIT_EP_DISABLE_TLS_RELEASE";

// Non-empty switches the EP into EPC export mode: the session must keep the
// whole model on the TileCompiler region and the artifacts are handed to the
// registered export sink. The value is the staging directory the bundle is
// written into; CompileSpineModel() sets it and owns publishing.
constexpr const char * SPACEMIT_EP_EPC_DIR = "SPACEMIT_EP_EPC_DIR";

// EPC-only diagnostic switch ("1" keeps the generated Forward, Init and
// shared header sources next to the bundle). The generated sources are not
// part of the bundle format and only the EPC writer reads this key.
constexpr const char * SPACEMIT_EP_EPC_KEEP_SOURCE = "SPACEMIT_EP_EPC_KEEP_SOURCE";

constexpr const char * SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE = "SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE";
constexpr const char * SPACEMIT_EP_DENSE_ACCURACY_LEVEL     = "SPACEMIT_EP_DENSE_ACCURACY_LEVEL";
constexpr const char * SPACEMIT_SHAPE_BUCKET_SIZE           = "SPACEMIT_SHAPE_BUCKET_SIZE";
constexpr const char * SPACEMIT_EP_INTER_THREAD_NUM         = "SPACEMIT_EP_INTER_THREAD_NUM";

constexpr const char SPACEMIT_EP_FILTERDELIMETER = ';';

}  // namespace spacemit::core
