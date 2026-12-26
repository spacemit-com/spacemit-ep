// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_mv_quantized_ime.h"

namespace mlir::speir::spekernel_ext::ime1 {

template <typename Lhs, typename Rhs, typename Out, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>
void spe_mv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    static_assert(std::is_same_v<Lhs, int8_t> && std::is_same_v<Rhs, int8_t>);
    static_assert(nb == 16 && kb == 8 && !perm_inner);
    detail::QuantizedMv<Out, nb, kb, epilogue_type>(vec, weight, bias, out, k, m, epilogue, detail::ImeMvDot<nb, kb>);
}

}  // namespace mlir::speir::spekernel_ext::ime1

SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, ime1, 16, 8)
