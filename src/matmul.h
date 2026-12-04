#ifndef ZEPHEI_MATMUL_H
#define ZEPHEI_MATMUL_H

#include <stdint.h>
#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* y[row] = dot(W[row,:], x) for row-major quantized W. x is f32 length ncols. */
void z_matvec_f32(float *restrict y, const ZTensor *W, const float *restrict x, int64_t nrows);
void z_matvec_f32_rows(float *restrict y, const ZTensor *W, const float *restrict x,
                       const int32_t *rows, int64_t nrows);
/* Pre-quantize x for the given weight type. out must have enough space (ncols/32*34 for q8_0, ncols/256*292 for q8_k). */
size_t z_quantize_for_matvec(const ZTensor *W, const float *x, void *out, size_t out_cap);
/* Matvec using pre-quantized x (from z_quantize_for_matvec). */
void z_matvec_f32_pre(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows);
void z_matvec_f32_pre_serial(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows);
/* Dot a single row. xq/xf32 as in z_matvec_f32_pre. */
void z_dot_row_f32(float *restrict out, const ZTensor *W, int64_t row, const void *xq, const float *xf32);
void z_set_threads(int n);
int z_get_threads(void);

#ifdef __cplusplus
}
#endif
#endif
