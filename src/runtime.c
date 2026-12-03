#include "runtime.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int z_state_init(ZState *s, const ZQwen35Model *m, uint32_t n_ctx, uint32_t n_threads) {
    memset(s, 0, sizeof(*s));
    s->n_embd = m->cfg.embedding_length;
    s->n_ctx = n_ctx;
    s->n_threads = n_threads;
    s->x = (float *)calloc(s->n_embd, sizeof(float));
    s->xb = (float *)calloc(s->n_embd, sizeof(float));
    s->xb2 = (float *)calloc(s->n_embd, sizeof(float));
    s->tmp_n = (size_t)s->n_embd * 8;
    s->tmp = (float *)calloc(s->tmp_n, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->tmp) { z_state_free(s); return -1; }
    return 0;
}
void z_state_free(ZState *s) {
    if (!s) return;
    free(s->x); free(s->xb); free(s->xb2); free(s->tmp);
    memset(s, 0, sizeof(*s));
}

void z_rms_norm(float *out, const float *x, const float *w, size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * ss * w[i];
}
void z_add(float *out, const float *a, const float *b, size_t n) { for (size_t i=0;i<n;++i) out[i]=a[i]+b[i]; }
void z_mul(float *out, const float *a, const float *b, size_t n) { for (size_t i=0;i<n;++i) out[i]=a[i]*b[i]; }
void z_silu(float *out, const float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) { float v=x[i]; out[i]=v/(1.0f+expf(-v)); }
}
void z_softmax(float *x, size_t n) {
    float max = x[0];
    for (size_t i=1;i<n;++i) if (x[i]>max) max=x[i];
    float sum=0.0f;
    for (size_t i=0;i<n;++i) { x[i]=expf(x[i]-max); sum+=x[i]; }
    float inv = sum>0?1.0f/sum:0.0f;
    for (size_t i=0;i<n;++i) x[i]*=inv;
}
