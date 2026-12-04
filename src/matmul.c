#define _GNU_SOURCE
#include "matmul.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int g_threads = 1;
void z_set_threads(int n) {
    g_threads = (n > 0) ? n : 1;
    /* reduce OMP fork/join overhead for many small matvecs */
    setenv("OMP_WAIT_POLICY", "ACTIVE", 0);
    setenv("OMP_PROC_BIND", "close", 0);
}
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
            int v = (int)lrintf(x[i*Z_QK8_0+j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[i].qs[j] = (int8_t)v;
        }
    }
}

static inline int needs_q8k(int t) {
    return t == Z_TYPE_Q4_K || t == Z_TYPE_Q3_K || t == Z_TYPE_Q6_K || t == Z_TYPE_IQ3_XXS || t == Z_TYPE_IQ4_XS;
}

size_t z_quantize_for_matvec(const ZTensor *W, const float *x, void *out, size_t out_cap) {
    const int n = (int)z_tensor_cols(W);
    if (needs_q8k(W->type)) {
        size_t need = (size_t)(n / Z_QK_K) * sizeof(z_block_q8_K);
        if (out_cap < need) return 0;
        quantize_x_q8_k(x, n, (z_block_q8_K *)out);
        return need;
    } else if (W->type == Z_TYPE_Q8_0) {
        size_t need = (size_t)(n / Z_QK8_0) * sizeof(z_block_q8_0);
        if (out_cap < need) return 0;
        quantize_x_q8_0(x, n, (z_block_q8_0 *)out);
        return need;
    }
    return 0;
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

static void matvec_rows_serial(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    if (W->type == Z_TYPE_Q8_0) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q8_0_q8_0(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q6_K) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q6_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_IQ4_XS) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_iq4_xs_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_IQ3_XXS) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_iq3_xxs_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q4_K) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q4_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q3_K) {
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q3_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else {
        for (int64_t r = 0; r < nrows; ++r) dot_row(n, &y[r], W, r, xq, xf32);
    }
}

static void matvec_rows_inner(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    int nth = g_threads; if (nth < 1) nth = 1;
    if (nth == 1 || nrows <= 256) { matvec_rows_serial(y, W, xq, xf32, nrows); return; }
    if (W->type == Z_TYPE_Q8_0) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q8_0_q8_0(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q6_K) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q6_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_IQ4_XS) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_iq4_xs_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_IQ3_XXS) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_iq3_xxs_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q4_K) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q4_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else if (W->type == Z_TYPE_Q3_K) {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) z_vec_dot_q3_K_q8_K(n, &y[r], z_tensor_row(W,r), xq);
    } else {
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t r = 0; r < nrows; ++r) dot_row(n, &y[r], W, r, xq, xf32);
    }
}

void z_matvec_f32_pre(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows) {
    matvec_rows_inner(y, W, xq, xf32, nrows);
}

void z_matvec_f32_pre_serial(float *restrict y, const ZTensor *W, const void *xq, const float *xf32, int64_t nrows) {
    matvec_rows_serial(y, W, xq, xf32, nrows);
}

void z_dot_row_f32(float *restrict out, const ZTensor *W, int64_t row, const void *xq, const float *xf32) {
    dot_row((int)z_tensor_cols(W), out, W, row, xq, xf32);
}

void z_matvec_f32(float *restrict y, const ZTensor *W, const float *restrict x, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    z_block_q8_K xqk_stack[32];
    z_block_q8_0 xq0_stack[256];
    void *xq = NULL;
    void *heap = NULL;
    if (needs_q8k(W->type)) {
        size_t nb = (size_t)(n / Z_QK_K);
        if (nb <= 32) xq = xqk_stack; else { heap = malloc(nb * sizeof(z_block_q8_K)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_k(x, n, (z_block_q8_K *)xq);
    } else if (W->type == Z_TYPE_Q8_0) {
        size_t nb = (size_t)(n / Z_QK8_0);
        if (nb <= 256) xq = xq0_stack; else { heap = malloc(nb * sizeof(z_block_q8_0)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_0(x, n, (z_block_q8_0 *)xq);
    }
    matvec_rows_inner(y, W, xq, x, nrows);
    free(heap);
}

void z_matvec_f32_rows(float *restrict y, const ZTensor *W, const float *restrict x,
                       const int32_t *rows, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    void *xq = NULL; void *heap = NULL;
    z_block_q8_K xqk_stack[32]; z_block_q8_0 xq0_stack[256];
    if (needs_q8k(W->type)) {
        size_t nb = (size_t)(n / Z_QK_K);
        if (nb <= 32) xq = xqk_stack; else { heap = malloc(nb * sizeof(z_block_q8_K)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_k(x, n, (z_block_q8_K *)xq);
    } else if (W->type == Z_TYPE_Q8_0) {
        size_t nb = (size_t)(n / Z_QK8_0);
        if (nb <= 256) xq = xq0_stack; else { heap = malloc(nb * sizeof(z_block_q8_0)); xq = heap; }
        if (!xq) return;
        quantize_x_q8_0(x, n, (z_block_q8_0 *)xq);
    }
    for (int64_t i = 0; i < nrows; ++i) dot_row(n, &y[i], W, rows[i], xq, x);
    free(heap);
}
