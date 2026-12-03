#include "matmul.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void vec_dot_dispatch(int n, float *s, const ZTensor *W, int64_t row, const void *xq) {
    const void *wrow = z_tensor_row(W, row);
    switch (W->type) {
        case Z_TYPE_Q8_0: z_vec_dot_q8_0_q8_0(n, s, wrow, xq); break;
        case Z_TYPE_Q4_K: z_vec_dot_q4_K_q8_K(n, s, wrow, xq); break;
        case Z_TYPE_Q3_K: z_vec_dot_q3_K_q8_K(n, s, wrow, xq); break;
        case Z_TYPE_Q6_K: z_vec_dot_q6_K_q8_K(n, s, wrow, xq); break;
        case Z_TYPE_IQ3_XXS: z_vec_dot_iq3_xxs_q8_K(n, s, wrow, xq); break;
        case Z_TYPE_IQ4_XS: z_vec_dot_iq4_xs_q8_K(n, s, wrow, xq); break;
        case Z_TYPE_F32: {
            const float *f = (const float *)wrow;
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)f[i] * (double)((const float*)xq)[i]; /* caller may pass f32 */
            *s = (float)acc;
            break;
        }
        default:
            /* Fallback: dequantize row and dot with f32 xq interpreted as f32. */
            {
                float *tmp = (float *)malloc((size_t)n * sizeof(float));
                if (!tmp) { *s = 0; return; }
                /* dispatch dequant by type */
                switch (W->type) {
                    case Z_TYPE_Q8_0: z_dequant_row_q8_0(wrow,tmp,n); break;
                    case Z_TYPE_Q4_K: z_dequant_row_q4_K(wrow,tmp,n); break;
                    case Z_TYPE_Q3_K: z_dequant_row_q3_K(wrow,tmp,n); break;
                    case Z_TYPE_Q6_K: z_dequant_row_q6_K(wrow,tmp,n); break;
                    case Z_TYPE_IQ3_XXS: z_dequant_row_iq3_xxs(wrow,tmp,n); break;
                    case Z_TYPE_IQ4_XS: z_dequant_row_iq4_xs(wrow,tmp,n); break;
                    default: memset(tmp,0,(size_t)n*sizeof(float)); break;
                }
                double acc=0; for(int i=0;i<n;++i) acc += (double)tmp[i]*(double)((const float*)xq)[i];
                *s=(float)acc; free(tmp);
            }
    }
}

void z_matvec_f32(float *restrict y, const ZTensor *W, const float *restrict x, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    const int needs_q8k = (W->type == Z_TYPE_Q4_K || W->type == Z_TYPE_Q3_K || W->type == Z_TYPE_Q6_K ||
                           W->type == Z_TYPE_IQ3_XXS || W->type == Z_TYPE_IQ4_XS);
    void *xq = NULL;
    if (needs_q8k) {
        int nb = n / Z_QK_K;
        xq = malloc((size_t)nb * sizeof(z_block_q8_K));
        if (!xq) return;
        z_quantize_row_q8_K_ref(x, xq, n);
    } else if (W->type == Z_TYPE_Q8_0) {
        /* quantize x to q8_0 blocks for q8_0 dot? Our dot takes q8_0 blocks. */
        int nb = n / Z_QK8_0;
        xq = malloc((size_t)nb * sizeof(z_block_q8_0));
        if (!xq) return;
        /* simple q8_0 quantize */
        z_block_q8_0 *b = (z_block_q8_0 *)xq;
        for (int i=0;i<nb;++i) {
            float amax=0; for(int j=0;j<Z_QK8_0;++j){ float v=fabsf(x[i*Z_QK8_0+j]); if(v>amax)amax=v; }
            float d=amax/127.0f; float id=d?1.0f/d:0.0f; b[i].d=z_f32_to_fp16(d);
            for(int j=0;j<Z_QK8_0;++j){ int v=(int)roundf(x[i*Z_QK8_0+j]*id); if(v>127)v=127; if(v<-127)v=-127; b[i].qs[j]=(uint8_t)(int8_t)v; }
        }
    } else {
        xq = (void *)x;
    }
    for (int64_t r = 0; r < nrows; ++r) vec_dot_dispatch(n, &y[r], W, r, xq);
    if (needs_q8k || W->type == Z_TYPE_Q8_0) free(xq);
}

void z_matvec_f32_rows(float *restrict y, const ZTensor *W, const float *restrict x,
                       const int32_t *rows, int64_t nrows) {
    const int n = (int)z_tensor_cols(W);
    const int needs_q8k = (W->type == Z_TYPE_Q4_K || W->type == Z_TYPE_Q3_K || W->type == Z_TYPE_Q6_K ||
                           W->type == Z_TYPE_IQ3_XXS || W->type == Z_TYPE_IQ4_XS);
    void *xq = NULL;
    if (needs_q8k) {
        int nb = n / Z_QK_K;
        xq = malloc((size_t)nb * sizeof(z_block_q8_K));
        if (!xq) return;
        z_quantize_row_q8_K_ref(x, xq, n);
    } else if (W->type == Z_TYPE_Q8_0) {
        int nb = n / Z_QK8_0;
        xq = malloc((size_t)nb * sizeof(z_block_q8_0));
        if (!xq) return;
        z_block_q8_0 *b = (z_block_q8_0 *)xq;
        for (int i=0;i<nb;++i) {
            float amax=0; for(int j=0;j<Z_QK8_0;++j){ float v=fabsf(x[i*Z_QK8_0+j]); if(v>amax)amax=v; }
            float d=amax/127.0f; float id=d?1.0f/d:0.0f; b[i].d=z_f32_to_fp16(d);
            for(int j=0;j<Z_QK8_0;++j){ int v=(int)roundf(x[i*Z_QK8_0+j]*id); if(v>127)v=127; if(v<-127)v=-127; b[i].qs[j]=(uint8_t)(int8_t)v; }
        }
    } else {
        xq = (void *)x;
    }
    for (int64_t i = 0; i < nrows; ++i) vec_dot_dispatch(n, &y[i], W, rows[i], xq);
    if (needs_q8k || W->type == Z_TYPE_Q8_0) free(xq);
}
