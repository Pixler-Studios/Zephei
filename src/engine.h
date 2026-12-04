#ifndef ZEPHEI_ENGINE_H
#define ZEPHEI_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "qwen35.h"
#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *w; /* [n_embd] f32 */
} ZNorm;

typedef struct {
    /* GDN recurrent state: [n_v_heads, head_v_dim, head_v_dim] = [32,128,128] */
    float *state;  /* n_v_heads * d_state * d_state */
    /* conv state: [conv_channels, d_conv-1] = [8192,3] */
    float *conv;   /* conv_channels * (d_conv-1) */
    int has_conv;
} ZRecurrentState;

typedef struct {
    float *k; /* [n_kv_heads, max_ctx, head_dim] */
    float *v;
    int max_ctx;
    int head_dim;
    int n_kv_heads;
} ZKVCache;

typedef struct ZEngine ZEngine;

struct ZEngine {
    const ZGguf *gguf;
    ZQwen35Model model;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_layers; /* trunk layers = block_count - nextn */
    uint32_t n_layer_all;

    /* scratch buffers */
    float *x;      /* [n_embd] */
    float *xb;     /* [n_embd] */
    float *xb2;    /* [max(8192,n_embd)] */
    float *residual;
    float *qkv;    /* large scratch */
    float *gate_buf;
    float *ffn_buf;
    float *logits; /* [n_vocab] */

    /* MoE scratch (pre-allocated) */
    float *router_logits; /* [n_expert] */
    float *moe_out;       /* [n_embd] */
    float *gtmp;          /* [ff_dim] */
    float *utmp;          /* [ff_dim] */
    float *atmp;          /* [ff_dim] */
    float *dtmp;          /* [n_embd] */
    void  *xq_buf;        /* quantized activation buffer */
    size_t xq_buf_cap;

    /* per-layer states */
    ZRecurrentState *rstate; /* [n_layer_all] */
    ZKVCache *kv;            /* [n_layer_all] */

    /* pre-dequantized small weights */
    float *output_norm_w;
    float *attn_norm_w;   /* [n_layer_all * n_embd] */
    float *post_attn_norm_w;

    int ctx_len;
    int pos;
};

int z_engine_init(ZEngine *e, const ZGguf *g, int ctx_len, char *err, size_t err_size);
void z_engine_free(ZEngine *e);
int z_engine_forward(ZEngine *e, int32_t token, int pos, float *logits_out);
int z_engine_argmax(const float *logits, int n);

#ifdef __cplusplus
}
#endif
#endif
