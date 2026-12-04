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
void z_set_threads(int n);
int z_get_threads(void);

#ifdef __cplusplus
}
#endif
#endif
