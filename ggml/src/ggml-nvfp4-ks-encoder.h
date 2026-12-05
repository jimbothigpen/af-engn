#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

GGML_API size_t ggml_quantize_nvfp4_ks_scalar(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

GGML_API void quantize_row_nvfp4_ks_ref(const float * src, void * dst, int64_t n);

#ifdef __cplusplus
}
#endif