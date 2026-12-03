#ifndef ZEPHEI_RUNTIME_H
#define ZEPHEI_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include "qwen35.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *data;
    size_t n;
} ZF32;

typedef struct {
    uint32_t n_embd;
    uint32_t n_ctx;
    uint32_t n_threads;
    float *x;      /* [n_embd] */
    float *xb;     /* [n_embd] */
    float *xb2;    /* [n_embd] */
    float *tmp;    /* scratch, large */
    size_t tmp_n;
} ZState;

int z_state_init(ZState *s, const ZQwen35Model *m, uint32_t n_ctx, uint32_t n_threads);
void z_state_free(ZState *s);

void z_rms_norm(float *out, const float *x, const float *w, size_t n, float eps);
void z_add(float *out, const float *a, const float *b, size_t n);
void z_mul(float *out, const float *a, const float *b, size_t n);
void z_silu(float *out, const float *x, size_t n);
void z_softmax(float *x, size_t n);

#ifdef __cplusplus
}
#endif
#endif
