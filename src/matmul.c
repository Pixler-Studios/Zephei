#define _GNU_SOURCE
#include "matmul.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

static int g_threads = 1;
void z_set_threads(int n) { g_threads = (n > 0) ? n : 1; }
int z_get_threads(void) { return g_threads; }

static void quantize_x_q8_k(const float *x, int n, z_block_q8_K *out) {
    z_quantize_row_q8_K_ref(x, out, n);
}

static void quantize_x_q8_0(const float *x, int n, z_block_q8_0 *out) {
    int nb = n / Z_QK8_0;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < Z_QK8_0; ++j) { float v = fabsf(x[i*Z_QK8_0+j]); if (v > amax) amax = v; }
        float d = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        out[i].d = z_f32_to_fp16(d);
        for (int j = 0; j < Z_QK8_0; ++j) {
            int v = (int)roundf(x[i*Z_QK8_0+j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[i].qs[j] = (uint8_t)(int8_t)v;
        }
    }
}

static void dot_row(int n, float *s, const ZTensor *W, int64_t row, const void *xq, const float *xf32) {
    const void *wrow = z_tensor_row(W, row);
    switch (W->type) {
        case Z_TYPE_Q8_0:    z_vec_dot_q8_0_q8_0(n, s, wrow, xq); return;
        case Z_TYPE_Q4_K:    z_vec_dot_q4_K_q8_K(n, s, wrow, xq); return;
        case Z_TYPE_Q3_K:    z_vec_dot_q3_K_q8_K(n, s, wrow, xq); return;
        case Z_TYPE_Q6_K:    z_vec_dot_q6_K_q8_K(n, s, wrow, xq); return;
        case Z_TYPE_IQ3_XXS: z_vec_dot_iq3_xxs_q8_K(n, s, wrow, xq); return;
        case Z_TYPE_IQ4_XS:  z_vec_dot_iq4_xs_q8_K(n, s, wrow, xq); return;
        case Z_TYPE_F32: {
            const float *f = (const float *)wrow;
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)f[i] * (double)xf32[i];
            *s = (float)acc;
            return;
        }
        case Z_TYPE_BF16: {
            const uint16_t *b = (const uint16_t *)wrow;
            double acc = 0.0;
            for (int i = 0; i < n; ++i) {
                uint32_t u = ((uint32_t)b[i]) << 16;
                float fv; memcpy(&fv, &u, sizeof(fv));
                acc += (double)fv * (double)xf32[i];
            }
            *s = (float)acc;
            return;
        }
        case Z_TYPE_F16: {
            const z_fp16_t *h = (const z_fp16_t *)wrow;
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)z_fp16_to_f32(h[i]) * (double)xf32[i];
            *s = (float)acc;
            return;
        }
        default: *s = 0.0f; return;
    }
}

void z_matvec_f32(float *restrict y, const ZTensor *W, const float *restrict x, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    const int needs_q8k = (W->type == Z_TYPE_Q4_K || W->type == Z_TYPE_Q3_K || W->type == Z_TYPE_Q6_K ||
                           W->type == Z_TYPE_IQ3_XXS || W->type == Z_TYPE_IQ4_XS);
    z_block_q8_K xqk_stack[32]; /* up to 8192 */
    z_block_q8_0 xq0_stack[256];
    void *xq = NULL;
    void *heap = NULL;
    if (needs_q8k) {
        size_t nb = (size_t)(n / Z_QK_K);
        if (nb <= 32) xq = xqk_stack;
        else { heap = malloc(nb * sizeof(z_block_q8_K)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_k(x, n, (z_block_q8_K *)xq);
    } else if (W->type == Z_TYPE_Q8_0) {
        size_t nb = (size_t)(n / Z_QK8_0);
        if (nb <= 256) xq = xq0_stack;
        else { heap = malloc(nb * sizeof(z_block_q8_0)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_0(x, n, (z_block_q8_0 *)xq);
    }
    int nth = g_threads;
    if (nth < 1) nth = 1;
    #pragma omp parallel for schedule(static) num_threads(nth) if(nrows > 256)
    for (int64_t r = 0; r < nrows; ++r) dot_row(n, &y[r], W, r, xq, x);
    free(heap);
}

void z_matvec_f32_rows(float *restrict y, const ZTensor *W, const float *restrict x,
                       const int32_t *rows, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    const int needs_q8k = (W->type == Z_TYPE_Q4_K || W->type == Z_TYPE_Q3_K || W->type == Z_TYPE_Q6_K ||
                           W->type == Z_TYPE_IQ3_XXS || W->type == Z_TYPE_IQ4_XS);
    void *xq = NULL;
    if (needs_q8k) {
        xq = malloc((size_t)(n / Z_QK_K) * sizeof(z_block_q8_K));
        if (!xq) return;
        quantize_x_q8_k(x, n, (z_block_q8_K *)xq);
    } else if (W->type == Z_TYPE_Q8_0) {
        xq = malloc((size_t)(n / Z_QK8_0) * sizeof(z_block_q8_0));
        if (!xq) return;
        quantize_x_q8_0(x, n, (z_block_q8_0 *)xq);
    }
    for (int64_t i = 0; i < nrows; ++i) dot_row(n, &y[i], W, rows[i], xq, x);
    free(xq);
}
