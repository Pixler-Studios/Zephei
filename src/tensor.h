#ifndef ZEPHEI_TENSOR_H
#define ZEPHEI_TENSOR_H

#include <stdint.h>
#include <stddef.h>
#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;
    uint32_t type;
    uint32_t n_dims;
    uint64_t ne[4];
    uint64_t nb[4]; /* byte strides; nb[0] usually element/block size-related, nb[1] row stride */
} ZTensor;

ZTensor z_tensor_from_gguf(const ZGguf *g, const ZGgufTensor *t);
int64_t z_tensor_rows(const ZTensor *t); /* ne[1]*ne[2]*ne[3] */
int64_t z_tensor_cols(const ZTensor *t); /* ne[0] */
const void *z_tensor_row(const ZTensor *t, int64_t row);

#ifdef __cplusplus
}
#endif
#endif
