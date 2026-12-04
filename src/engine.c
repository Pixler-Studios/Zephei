#include "engine.h"
#include "matmul.h"
#include "quant.h"
#include "runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static void dequant_f32_row(const ZTensor *t, int64_t row, float *out) {
    const void *src = z_tensor_row(t, row);
    int64_t n = z_tensor_cols(t);
    switch (t->type) {
        case Z_TYPE_F32: memcpy(out, src, (size_t)n * sizeof(float)); break;
        case Z_TYPE_BF16: {
            const uint16_t *b = (const uint16_t *)src;
            for (int64_t i = 0; i < n; ++i) { uint32_t u = ((uint32_t)b[i]) << 16; memcpy(&out[i], &u, 4); }
            break;
        }
        case Z_TYPE_F16: {
            const z_fp16_t *h = (const z_fp16_t *)src;
            for (int64_t i = 0; i < n; ++i) out[i] = z_fp16_to_f32(h[i]);
            break;
        }
        case Z_TYPE_Q8_0: z_dequant_row_q8_0(src, out, n); break;
        case Z_TYPE_Q4_K: z_dequant_row_q4_K(src, out, n); break;
        case Z_TYPE_Q3_K: z_dequant_row_q3_K(src, out, n); break;
        case Z_TYPE_Q6_K: z_dequant_row_q6_K(src, out, n); break;
        case Z_TYPE_IQ3_XXS: z_dequant_row_iq3_xxs(src, out, n); break;
        case Z_TYPE_IQ4_XS: z_dequant_row_iq4_xs(src, out, n); break;
        default: for (int64_t i = 0; i < n; ++i) out[i] = 0.0f; break;
    }
}

static void dequant_tensor_f32(const ZTensor *t, float *out) {
    int64_t rows = z_tensor_rows(t);
    int64_t cols = z_tensor_cols(t);
    for (int64_t r = 0; r < rows; ++r) dequant_f32_row(t, r, out + r * cols);
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

int z_engine_init(ZEngine *e, const ZGguf *g, int ctx_len, char *err, size_t err_size) {
    memset(e, 0, sizeof(*e));
    e->gguf = g;
    e->ctx_len = ctx_len;
    if (qwen35_load_from_gguf(g, &e->model, err, err_size) != 0) return -1;
    e->n_embd = e->model.cfg.embedding_length;
    e->n_vocab = e->model.cfg.vocab_size;
    e->n_layer_all = e->model.n_blocks;
    e->n_layers = e->model.n_blocks - (e->model.cfg.nextn_predict_layers ? e->model.cfg.nextn_predict_layers : 0);

    e->x = (float *)calloc(e->n_embd, sizeof(float));
    e->xb = (float *)calloc(8192 > e->n_embd ? 8192 : e->n_embd, sizeof(float));
    e->xb2 = (float *)calloc(16384, sizeof(float));
    e->residual = (float *)calloc(e->n_embd, sizeof(float));
    e->qkv = (float *)calloc(12288, sizeof(float));
    e->gate_buf = (float *)calloc(8192, sizeof(float));
    e->ffn_buf = (float *)calloc(32768, sizeof(float)); /* large scratch for conv/ffn */
    e->logits = (float *)calloc(e->n_vocab, sizeof(float));
    e->rstate = (ZRecurrentState *)calloc(e->n_layer_all, sizeof(ZRecurrentState));
    e->kv = (ZKVCache *)calloc(e->n_layer_all, sizeof(ZKVCache));
    e->output_norm_w = (float *)calloc(e->n_embd, sizeof(float));
    e->attn_norm_w = (float *)calloc((size_t)e->n_layer_all * e->n_embd, sizeof(float));
    e->post_attn_norm_w = (float *)calloc((size_t)e->n_layer_all * e->n_embd, sizeof(float));
    e->router_logits = (float *)calloc(e->model.cfg.expert_count, sizeof(float));
    e->moe_out = (float *)calloc(e->n_embd, sizeof(float));
    e->gtmp = (float *)calloc(e->model.cfg.expert_ff_length, sizeof(float));
    e->utmp = (float *)calloc(e->model.cfg.expert_ff_length, sizeof(float));
    e->atmp = (float *)calloc(e->model.cfg.expert_ff_length, sizeof(float));
    e->dtmp = (float *)calloc(e->n_embd, sizeof(float));
    e->xq_buf_cap = (size_t)(8192 / 256) * 292; /* enough for 8192 elems as q8_k */
    e->xq_buf = malloc(e->xq_buf_cap);
    if (!e->x||!e->xb||!e->xb2||!e->residual||!e->qkv||!e->gate_buf||!e->ffn_buf||!e->logits||!e->rstate||!e->kv||!e->output_norm_w||!e->attn_norm_w||!e->post_attn_norm_w||!e->router_logits||!e->moe_out||!e->gtmp||!e->utmp||!e->atmp||!e->dtmp||!e->xq_buf) {
        snprintf(err, err_size, "oom engine"); z_engine_free(e); return -1;
    }

    ZTensor tn = z_tensor_from_gguf(g, e->model.output_norm);
    dequant_tensor_f32(&tn, e->output_norm_w);
    for (uint32_t i = 0; i < e->n_layer_all; ++i) {
        ZTensor ta = z_tensor_from_gguf(g, e->model.blocks[i].attn_norm);
        ZTensor tp = z_tensor_from_gguf(g, e->model.blocks[i].post_attention_norm);
        dequant_tensor_f32(&ta, e->attn_norm_w + (size_t)i * e->n_embd);
        dequant_tensor_f32(&tp, e->post_attn_norm_w + (size_t)i * e->n_embd);
    }

    for (uint32_t i = 0; i < e->n_layer_all; ++i) {
        const ZQwen35Block *b = &e->model.blocks[i];
        if (b->is_recurrent) {
            uint32_t nv = e->model.cfg.ssm_time_step_rank;
            uint32_t ds = e->model.cfg.ssm_state_size;
            uint32_t conv_ch = e->model.cfg.ssm_inner_size + 2 * e->model.cfg.ssm_group_count * e->model.cfg.ssm_state_size;
            uint32_t dconv = e->model.cfg.ssm_conv_kernel - 1;
            e->rstate[i].state = (float *)calloc((size_t)nv * ds * ds, sizeof(float));
            e->rstate[i].conv = (float *)calloc((size_t)conv_ch * dconv, sizeof(float));
            e->rstate[i].has_conv = 1;
            if (!e->rstate[i].state || !e->rstate[i].conv) { snprintf(err, err_size, "oom rstate"); z_engine_free(e); return -1; }
        } else {
            int n_kv = (int)e->model.cfg.attention_head_count_kv;
            int hd = (int)e->model.cfg.key_length;
            e->kv[i].n_kv_heads = n_kv;
            e->kv[i].head_dim = hd;
            e->kv[i].max_ctx = ctx_len;
            e->kv[i].k = (float *)calloc((size_t)n_kv * ctx_len * hd, sizeof(float));
            e->kv[i].v = (float *)calloc((size_t)n_kv * ctx_len * hd, sizeof(float));
            if (!e->kv[i].k || !e->kv[i].v) { snprintf(err, err_size, "oom kv"); z_engine_free(e); return -1; }
        }
    }

    e->pos = 0;
    return 0;
}

void z_engine_free(ZEngine *e) {
    if (!e) return;
    free(e->x); free(e->xb); free(e->xb2); free(e->residual);
    free(e->qkv); free(e->gate_buf); free(e->ffn_buf); free(e->logits);
    if (e->rstate) {
        for (uint32_t i = 0; i < e->n_layer_all; ++i) { free(e->rstate[i].state); free(e->rstate[i].conv); }
    }
    if (e->kv) {
        for (uint32_t i = 0; i < e->n_layer_all; ++i) { free(e->kv[i].k); free(e->kv[i].v); }
    }
    free(e->rstate); free(e->kv);
    free(e->output_norm_w); free(e->attn_norm_w); free(e->post_attn_norm_w);
    free(e->router_logits); free(e->moe_out); free(e->gtmp); free(e->utmp); free(e->atmp); free(e->dtmp); free(e->xq_buf);
    memset(e, 0, sizeof(*e));
}

int z_engine_argmax(const float *logits, int n) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; ++i) { if (logits[i] > bv) { bv = logits[i]; best = i; } }
    return best;
}

/* ---- helpers ---- */

static void rms_norm_inplace(float *x, const float *w, size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i) x[i] = x[i] * ss * w[i];
}

static void dbg_stats(const char *name, const float *x, int n) {
    if (!getenv("ZDBG")) return;
    double sum=0,sum2=0,mn=1e30,mx=-1e30;
    for(int i=0;i<n;i++){ double v=x[i]; sum+=v; sum2+=v*v; if(v<mn)mn=v; if(v>mx)mx=v; }
    double mean=sum/n, rms=sqrt(sum2/n);
    fprintf(stderr,"Z %s\t[%d]\tmean=%.8g rms=%.8g min=%.8g max=%.8g\tv0=%.8g v1=%.8g v2=%.8g\n",
        name,n,mean,rms,mn,mx,n>0?x[0]:0,n>1?x[1]:0,n>2?x[2]:0);
}

static void rms_norm_f32(float *out, const float *x, const float *w, size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * ss * w[i];
}

/* IMROPE for Qwen3.5: neox-style pairs with interleaved mrope sections. */
static void rope_f32(float *x, int n_heads, int head_dim, int pos, int rope_dim, float freq_base, const uint32_t *sections) {
    const int half = rope_dim / 2;
    const int s0 = (int)sections[0], s1 = (int)sections[1], s2 = (int)sections[2], s3 = (int)sections[3];
    const int sect_dims = s0 + s1 + s2 + s3;
    /* text-only: t=h=w=pos, e=0 */
    const float theta_scale = powf(freq_base, -2.0f / (float)rope_dim);
    for (int h = 0; h < n_heads; ++h) {
        float *v = x + h * head_dim;
        for (int i = 0; i < half; ++i) {
            int sector = i % sect_dims;
            float theta_base_pos = (float)pos;
            /* IMROPE: interleaved by sector%3 within first 3*sections[k] */
            if (sector % 3 == 1 && sector < 3 * s1) theta_base_pos = (float)pos;
            else if (sector % 3 == 2 && sector < 3 * s2) theta_base_pos = (float)pos;
            else if (sector % 3 == 0 && sector < 3 * s0) theta_base_pos = (float)pos;
            else theta_base_pos = 0.0f;
            /* for text-only all positions same so this simplifies, but keep structure */
            (void)theta_base_pos;
            float freq = powf(theta_scale, (float)i); /* freq_base^(-2*i/rope_dim) */
            float angle = (float)pos * freq;
            /* apply imrope sector selection - text-only means same pos, so angle same; but structure matters for VL */
            /* Recompute properly with mrope cache logic */
            {
                float theta_t = (float)pos, theta_hh = (float)pos, theta_w = (float)pos, theta_e = 0.0f;
                /* indep_sects=false for imrope */
                float theta = theta_t;
                if (sector % 3 == 1 && sector < 3 * s1) theta = theta_hh;
                else if (sector % 3 == 2 && sector < 3 * s2) theta = theta_w;
                else if (sector % 3 == 0 && sector < 3 * s0) theta = theta_t;
                else theta = theta_e;
                angle = theta * freq;
            }
            float c = cosf(angle), s = sinf(angle);
            float x0 = v[i];
            float x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

static void softmax_f32(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    float inv = sum > 0 ? 1.0f / sum : 0.0f;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

/* ---- GDN linear attention ---- */

static void forward_gdn_layer(ZEngine *e, const ZQwen35Block *b, int il) {
    #define CHKNAN(name) for(int _ci=0;_ci<(int)(sizeof(name)/sizeof((name)[0]));_ci++){} 
    const ZQwen35Config *c = &e->model.cfg;
    const uint32_t n_embd = c->embedding_length;
    const int64_t d_inner = c->ssm_inner_size;     /* 4096 */
    const int64_t n_v_heads = c->ssm_time_step_rank; /* 32 */
    const int64_t n_k_heads = c->ssm_group_count;    /* 16 */
    const int64_t d_state = c->ssm_state_size;       /* 128 */
    const int64_t head_v_dim = d_inner / n_v_heads;  /* 128 */
    const int64_t head_k_dim = d_state;              /* 128 */
    const int64_t key_dim = head_k_dim * n_k_heads; /* 2048 */
    const int64_t value_dim = head_v_dim * n_v_heads;/* 4096 */
    const int64_t conv_channels = key_dim * 2 + value_dim; /* 8192 */
    const int64_t d_conv = c->ssm_conv_kernel; /* 4 */

    float *normed = e->xb;
    rms_norm_f32(normed, e->x, e->attn_norm_w + (size_t)il * n_embd, n_embd, c->rms_norm_eps);
    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"attn_norm-%d",il); dbg_stats(nm,normed,n_embd); }

    /* QKV mixed = W_qkv * normed, shape [8192] */
    float *qkv_mixed = e->qkv; /* 8192 */
    ZTensor Wqkv = z_tensor_from_gguf(e->gguf, b->attn_qkv);
    z_matvec_f32(qkv_mixed, &Wqkv, normed, conv_channels);
    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"linear_attn_qkv_mixed-%d",il); dbg_stats(nm,qkv_mixed,conv_channels); }


    /* z gate = W_gate * normed, shape [4096] */
    float *z_gate = e->gate_buf; /* 4096 used */
    ZTensor Wgate = z_tensor_from_gguf(e->gguf, b->attn_gate);
    z_matvec_f32(z_gate, &Wgate, normed, value_dim);
    if(getenv("ZDBG") && il==0) { fprintf(stderr,"Z gate0=%g gate1=%g gate2=%g normed0=%g normed1=%g\n", z_gate[0], z_gate[1], z_gate[2], normed[0], normed[1]); }


    /* beta, alpha */
    float beta[32], alpha[32];
    ZTensor Wbeta = z_tensor_from_gguf(e->gguf, b->ssm_beta);
    ZTensor Walpha = z_tensor_from_gguf(e->gguf, b->ssm_alpha);
    z_matvec_f32(beta, &Wbeta, normed, n_v_heads);
    z_matvec_f32(alpha, &Walpha, normed, n_v_heads);
    for (int i = 0; i < n_v_heads; ++i) beta[i] = 1.0f / (1.0f + expf(-beta[i]));

    /* alpha_biased = alpha + dt_bias; gate = -exp(A) * softplus(alpha_biased) */
    ZTensor Adt = z_tensor_from_gguf(e->gguf, b->ssm_dt_bias);
    ZTensor Aa = z_tensor_from_gguf(e->gguf, b->ssm_a);
    float dt[32], A[32];
    dequant_f32_row(&Adt, 0, dt);
    dequant_f32_row(&Aa, 0, A);
    float g[32];
    for (int i = 0; i < n_v_heads; ++i) {
        float a = alpha[i] + dt[i];
        float sp = a > 20.0f ? a : logf(1.0f + expf(a)); /* softplus */
        g[i] = A[i] * sp; /* A is already -exp(A_log) in ggml? check */
    }
    if(getenv("ZDBG") && il==0) { dbg_stats("alpha-0", alpha, n_v_heads); dbg_stats("beta-0", beta, n_v_heads); dbg_stats("gate-0", g, n_v_heads); }

    /* conv1d: ggml layout [d_conv, conv_channels], dim0 contiguous.
       conv state stores last (d_conv-1) tokens: [d_conv-1, conv_channels]. */
    ZRecurrentState *rs = &e->rstate[il];
    float *conv_in = e->ffn_buf; /* [d_conv * conv_channels] */
    /* build conv_in: rows 0..d_conv-2 from state, row d_conv-1 = qkv_mixed */
    for (int64_t ch = 0; ch < conv_channels; ++ch) {
        for (int64_t j = 0; j < d_conv - 1; ++j) {
            conv_in[j + ch * d_conv] = rs->conv[j + ch * (d_conv - 1)];
        }
        conv_in[(d_conv - 1) + ch * d_conv] = qkv_mixed[ch];
    }
    /* update state: shift up by 1 (drop oldest, append current) */
    for (int64_t ch = 0; ch < conv_channels; ++ch) {
        for (int64_t j = 0; j < d_conv - 1; ++j) {
            rs->conv[j + ch * (d_conv - 1)] = conv_in[(j + 1) + ch * d_conv];
        }
    }

    /* depthwise conv + silu */
    ZTensor Wconv = z_tensor_from_gguf(e->gguf, b->ssm_conv1d); /* [4, 8192] F32 */
    const float *cw = (const float *)Wconv.data;
    float *conv_out = e->xb2; /* [8192] */
    for (int64_t ch = 0; ch < conv_channels; ++ch) {
        float sum = 0.0f;
        for (int64_t j = 0; j < d_conv; ++j) {
            sum += cw[j + ch * d_conv] * conv_in[j + ch * d_conv];
        }
        conv_out[ch] = silu_f(sum);
    }


    /* split conv_out into q[2048], k[2048], v[4096] */
    float *q_conv = conv_out;
    float *k_conv = conv_out + key_dim;
    float *v_conv = conv_out + key_dim * 2;
    if(getenv("ZDBG") && il==0) { dbg_stats("conv_output_silu-0", conv_out, (int)conv_channels); dbg_stats("q_conv-0", q_conv, (int)key_dim); dbg_stats("k_conv-0", k_conv, (int)key_dim); dbg_stats("v_conv_predelta-0", v_conv, (int)value_dim); }

    /* GDN q/k L2 norm: x / sqrt(sum(x^2) + eps) (no weights). ref build_gdn_l2_norm */
    {
        const float eps_n = c->rms_norm_eps;
        for (int h = 0; h < n_k_heads; ++h) {
            float *qh = q_conv + h * head_k_dim;
            float *kh = k_conv + h * head_k_dim;
            double ssq = 0.0, ssk = 0.0;
            for (int i = 0; i < head_k_dim; ++i) { ssq += (double)qh[i] * (double)qh[i]; ssk += (double)kh[i] * (double)kh[i]; }
            float nq = 1.0f / sqrtf((float)ssq + eps_n);
            float nk = 1.0f / sqrtf((float)ssk + eps_n);
            for (int i = 0; i < head_k_dim; ++i) { qh[i] = qh[i] * nq; kh[i] = kh[i] * nk; }
        }
    }
    if(getenv("ZDBG") && il==0) { dbg_stats("q_conv_predelta-0", q_conv, (int)key_dim); dbg_stats("k_conv_predelta-0", k_conv, (int)key_dim); }


    /* gated delta net recurrence: state [n_v_heads, head_v_dim, head_k_dim] */
    float *state = rs->state;
    float *output = e->qkv; /* reuse for output [4096] */
    const float scale = 1.0f / sqrtf((float)head_v_dim);
    for (int hv = 0; hv < n_v_heads; ++hv) {
        int hk = hv % n_k_heads; /* GQA mapping matches ggml gated_delta_net */
        float *s = state + (size_t)hv * head_v_dim * head_k_dim;
        const float *q = q_conv + hk * head_k_dim;
        const float *k = k_conv + hk * head_k_dim;
        const float *v = v_conv + hv * head_v_dim;
        const float decay = expf(g[hv]);
        const float bb = beta[hv];
#if defined(__AVX2__)
        const __m256 vdec = _mm256_set1_ps(decay);
        for (int j = 0; j < head_v_dim; ++j) {
            float *sj = s + j * head_k_dim;
            __m256 vsum = _mm256_setzero_ps();
            for (int i = 0; i < head_k_dim; i += 8) {
                vsum = _mm256_fmadd_ps(_mm256_loadu_ps(sj+i), _mm256_loadu_ps(k+i), vsum);
            }
            __m128 lo = _mm256_castps256_ps128(vsum); __m128 hi = _mm256_extractf128_ps(vsum,1);
            __m128 mm = _mm_add_ps(lo,hi); mm=_mm_hadd_ps(mm,mm); mm=_mm_hadd_ps(mm,mm);
            float sum = _mm_cvtss_f32(mm) * decay;
            const float delta = (v[j] - sum) * bb;
            const __m256 vdelta = _mm256_set1_ps(delta);
            __m256 vo = _mm256_setzero_ps();
            for (int i = 0; i < head_k_dim; i += 8) {
                __m256 vs = _mm256_loadu_ps(sj+i);
                vs = _mm256_fmadd_ps(vs, vdec, _mm256_mul_ps(_mm256_loadu_ps(k+i), vdelta));
                _mm256_storeu_ps(sj+i, vs);
                vo = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q+i), vo);
            }
            __m128 lo2 = _mm256_castps256_ps128(vo); __m128 hi2 = _mm256_extractf128_ps(vo,1);
            __m128 mm2 = _mm_add_ps(lo2,hi2); mm2=_mm_hadd_ps(mm2,mm2); mm2=_mm_hadd_ps(mm2,mm2);
            output[hv * head_v_dim + j] = _mm_cvtss_f32(mm2) * scale;
        }
#else
        for (int j = 0; j < head_v_dim; ++j) {
            float *sj = s + j * head_k_dim;
            float sum = 0.0f;
            for (int i = 0; i < head_k_dim; ++i) sum += sj[i] * k[i];
            sum *= decay;
            const float delta = (v[j] - sum) * bb;
            float o = 0.0f;
            for (int i = 0; i < head_k_dim; ++i) {
                float sij = sj[i] * decay + k[i] * delta;
                sj[i] = sij;
                o += sij * q[i];
            }
            output[hv * head_v_dim + j] = o * scale;
        }
#endif
    }


    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"attn_output-%d",il); dbg_stats(nm,output,(int)value_dim); }

    /* gated norm: norm(output, ssm_norm) * silu(z_gate) per head */
    ZTensor Wsn = z_tensor_from_gguf(e->gguf, b->ssm_norm);
    float snw[128];
    dequant_f32_row(&Wsn, 0, snw);
    float *attn_out = e->xb2;
    for (int hv = 0; hv < n_v_heads; ++hv) {
        float *oh = output + hv * head_v_dim;
        float *zh = z_gate + hv * head_v_dim;
        float *ah = attn_out + hv * head_v_dim;
        float ss = 0.0f;
        for (int i = 0; i < head_v_dim; ++i) ss += oh[i] * oh[i];
        ss = 1.0f / sqrtf(ss / (float)head_v_dim + c->rms_norm_eps);
        if(getenv("ZDBG") && il==0 && hv==0) {
            fprintf(stderr,"Z GDN gate0 z0=%g silu(z0)=%g snw0=%g oh0=%g ss=%g out0=%g\n", zh[0], silu_f(zh[0]), snw[0], oh[0], ss, (oh[0]*ss*snw[0])*silu_f(zh[0]));
        }
        for (int i = 0; i < head_v_dim; ++i) ah[i] = (oh[i] * ss * snw[i]) * silu_f(zh[i]);
    }
    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"norm_gdn-%d",il); dbg_stats(nm,attn_out,(int)value_dim); }

    /* output projection */
    ZTensor Wout = z_tensor_from_gguf(e->gguf, b->ssm_out);
    float *proj = e->xb; /* [n_embd] */
    z_matvec_f32(proj, &Wout, attn_out, (int64_t)n_embd);
    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"linear_attn_out-%d",il); dbg_stats(nm,proj,(int)n_embd); }

    /* residual */
    for (uint32_t i = 0; i < n_embd; ++i) e->x[i] += proj[i];
    if(getenv("ZDBG") && il==0) { char nm[64]; snprintf(nm,sizeof(nm),"attn_residual-%d",il); dbg_stats(nm,e->x,(int)n_embd); }
}

/* ---- Full attention ---- */

static void forward_attn_layer(ZEngine *e, const ZQwen35Block *b, int il, int pos) {
    const ZQwen35Config *c = &e->model.cfg;
    const uint32_t n_embd = c->embedding_length;
    const int n_head = (int)c->attention_head_count;
    const int n_kv_head = (int)c->attention_head_count_kv;
    const int head_dim = (int)c->key_length;
    const int n_embd_head = head_dim;

    float *normed = e->xb;
    rms_norm_f32(normed, e->x, e->attn_norm_w + (size_t)il * n_embd, n_embd, c->rms_norm_eps);
    if(getenv("ZDBG") && il==3) { char nm[64]; snprintf(nm,sizeof(nm),"attn_norm-%d",il); dbg_stats(nm,normed,n_embd); }

    /* Q projection: [n_embd, 2*head_dim*n_head] = [2048,8192] gives Q+gate */
    ZTensor Wq = z_tensor_from_gguf(e->gguf, b->attn_q);
    ZTensor Wk = z_tensor_from_gguf(e->gguf, b->attn_k);
    ZTensor Wv = z_tensor_from_gguf(e->gguf, b->attn_v);
    int qgate_dim = n_embd_head * 2 * n_head; /* 8192 */
    float *q_full = e->qkv; /* 8192 */
    z_matvec_f32(q_full, &Wq, normed, qgate_dim);
    float *k = e->gate_buf; /* 512 */
    float *v = e->ffn_buf;  /* 512 */
    z_matvec_f32(k, &Wk, normed, n_embd_head * n_kv_head);
    z_matvec_f32(v, &Wv, normed, n_embd_head * n_kv_head);
    if(getenv("ZDBG") && il==3) { dbg_stats("Qcur_full-3", q_full, qgate_dim); dbg_stats("Kcur_raw-3", k, n_embd_head*n_kv_head); dbg_stats("Vcur-3", v, n_embd_head*n_kv_head); }

    /* split Q and gate */
    float *q = e->xb2; /* 4096 */
    float *gate_attn = e->xb2 + n_embd_head * n_head; /* 4096 */
    for (int h = 0; h < n_head; ++h) {
        memcpy(q + h * n_embd_head, q_full + h * n_embd_head * 2, (size_t)n_embd_head * sizeof(float));
        memcpy(gate_attn + h * n_embd_head, q_full + h * n_embd_head * 2 + n_embd_head, (size_t)n_embd_head * sizeof(float));
    }

    /* QK norm per head (RMSNorm + weight), as reference does. */
    {
        ZTensor Wqn = z_tensor_from_gguf(e->gguf, b->attn_q_norm);
        ZTensor Wkn = z_tensor_from_gguf(e->gguf, b->attn_k_norm);
        float qnw[256], knw[256];
        dequant_f32_row(&Wqn, 0, qnw);
        dequant_f32_row(&Wkn, 0, knw);
        for (int h = 0; h < n_head; ++h) {
            float *qh = q + h * n_embd_head;
            float ss = 0.0f; for (int i = 0; i < n_embd_head; ++i) ss += qh[i]*qh[i];
            ss = 1.0f / sqrtf(ss / n_embd_head + c->rms_norm_eps);
            for (int i = 0; i < n_embd_head; ++i) qh[i] = qh[i] * ss * qnw[i];
        }
        for (int h = 0; h < n_kv_head; ++h) {
            float *kh = k + h * n_embd_head;
            float ss = 0.0f; for (int i = 0; i < n_embd_head; ++i) ss += kh[i]*kh[i];
            ss = 1.0f / sqrtf(ss / n_embd_head + c->rms_norm_eps);
            for (int i = 0; i < n_embd_head; ++i) kh[i] = kh[i] * ss * knw[i];
        }
    }

    if(getenv("ZDBG") && il==3) { dbg_stats("Qcur_pre_rope-3", q, n_embd_head*n_head); dbg_stats("Kcur_pre_rope-3", k, n_embd_head*n_kv_head); }
    /* RoPE */
    rope_f32(q, n_head, n_embd_head, pos, (int)c->rope_dimension_count, c->rope_freq_base, c->rope_dimension_sections);
    rope_f32(k, n_kv_head, n_embd_head, pos, (int)c->rope_dimension_count, c->rope_freq_base, c->rope_dimension_sections);
    if(getenv("ZDBG") && il==3) { dbg_stats("Qcur-3", q, n_embd_head*n_head); dbg_stats("Kcur-3", k, n_embd_head*n_kv_head); }

    /* store KV */
    ZKVCache *kv = &e->kv[il];
    for (int h = 0; h < n_kv_head; ++h) {
        memcpy(kv->k + ((size_t)h * kv->max_ctx + pos) * head_dim, k + h * head_dim, (size_t)head_dim * sizeof(float));
        memcpy(kv->v + ((size_t)h * kv->max_ctx + pos) * head_dim, v + h * head_dim, (size_t)head_dim * sizeof(float));
    }

    /* attention */
    float *attn_out = e->xb; /* [n_head * head_dim] = [4096] reuse xb */
    float scale = 1.0f / sqrtf((float)head_dim);
    int kv_group = n_head / n_kv_head;
    for (int h = 0; h < n_head; ++h) {
        int kvh = h / kv_group;
        float *qh = q + h * head_dim;
        float *oh = attn_out + h * head_dim;
        /* scores over 0..pos */
        float scores[4096]; /* enough for ctx; limit for safety */
        int maxp = pos + 1;
        if (maxp > 4096) { /* fallback: clamp - should not happen with small ctx */ maxp = 4096; }
        for (int t = 0; t <= pos && t < maxp; ++t) {
            const float *kh_t = kv->k + ((size_t)kvh * kv->max_ctx + t) * head_dim;
            float dot = 0.0f;
            for (int i = 0; i < head_dim; ++i) dot += qh[i] * kh_t[i];
            scores[t] = dot * scale;
        }
        /* if pos >= 4096, compute without storing all scores - rare; simple loop */
        if (pos < maxp) {
            softmax_f32(scores, pos + 1);
            for (int i = 0; i < head_dim; ++i) oh[i] = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                const float *vh_t = kv->v + ((size_t)kvh * kv->max_ctx + t) * head_dim;
                float w = scores[t];
                for (int i = 0; i < head_dim; ++i) oh[i] += w * vh_t[i];
            }
        } else {
            /* large context: compute max, then softmax in two passes */
            float maxv = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float *kh_t = kv->k + ((size_t)kvh * kv->max_ctx + t) * head_dim;
                float dot = 0.0f; for (int i = 0; i < head_dim; ++i) dot += qh[i] * kh_t[i];
                float s = dot * scale; if (s > maxv) maxv = s;
            }
            float sum = 0.0f;
            for (int i = 0; i < head_dim; ++i) oh[i] = 0.0f;
            /* second pass: compute weighted sum with exp(s-maxv)/sum; need two passes for exactness */
            float *weights = (float *)malloc((size_t)(pos+1) * sizeof(float));
            for (int t = 0; t <= pos; ++t) {
                const float *kh_t = kv->k + ((size_t)kvh * kv->max_ctx + t) * head_dim;
                float dot = 0.0f; for (int i = 0; i < head_dim; ++i) dot += qh[i] * kh_t[i];
                weights[t] = expf(dot * scale - maxv); sum += weights[t];
            }
            float inv = sum > 0 ? 1.0f/sum : 0.0f;
            for (int t = 0; t <= pos; ++t) {
                const float *vh_t = kv->v + ((size_t)kvh * kv->max_ctx + t) * head_dim;
                float w = weights[t] * inv;
                for (int i = 0; i < head_dim; ++i) oh[i] += w * vh_t[i];
            }
            free(weights);
        }
    }

    if(getenv("ZDBG") && il==3) dbg_stats("attn_pregate-3", attn_out, n_head*n_embd_head);
    /* gate: sigmoid(gate) * attn_out */
    for (int i = 0; i < n_head * n_embd_head; ++i) {
        attn_out[i] *= 1.0f / (1.0f + expf(-gate_attn[i]));
    }
    if(getenv("ZDBG") && il==3) dbg_stats("attn_gated-3", attn_out, n_head*n_embd_head);

    /* output projection */
    ZTensor Wo = z_tensor_from_gguf(e->gguf, b->attn_output);
    float *proj = e->gate_buf; /* [n_embd] */
    z_matvec_f32(proj, &Wo, attn_out, (int64_t)n_embd);
    if(getenv("ZDBG") && il==3) dbg_stats("attn_output-3", proj, (int)n_embd);
    for (uint32_t i = 0; i < n_embd; ++i) e->x[i] += proj[i];
    if(getenv("ZDBG") && il==3) dbg_stats("attn_residual-3", e->x, (int)n_embd);
}

/* ---- FFN / MoE ---- */

static void ffn_silu(float *out, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; ++i) out[i] = silu_f(gate[i]) * up[i];
}

static void forward_ffn_layer(ZEngine *e, const ZQwen35Block *b, int il) {
    const ZQwen35Config *c = &e->model.cfg;
    const uint32_t n_embd = c->embedding_length;
    const int n_expert = (int)c->expert_count;
    const int n_used = (int)c->expert_used_count;
    const int ff_dim = (int)c->expert_ff_length;

    float *normed = e->xb;
    rms_norm_f32(normed, e->x, e->post_attn_norm_w + (size_t)il * n_embd, n_embd, c->rms_norm_eps);

    /* router */
    ZTensor Wrouter = z_tensor_from_gguf(e->gguf, b->ffn_gate_inp);
    float *router_logits = e->router_logits;
    z_matvec_f32(router_logits, &Wrouter, normed, n_expert);
    softmax_f32(router_logits, n_expert);
    int topk[8]; float topw[8];
    for (int k = 0; k < n_used; ++k) { topk[k] = -1; topw[k] = -1e30f; }
    for (int i = 0; i < n_expert; ++i) {
        float v = router_logits[i];
        int minj = 0;
        for (int j = 1; j < n_used; ++j) if (topw[j] < topw[minj]) minj = j;
        if (v > topw[minj]) { topw[minj] = v; topk[minj] = i; }
    }
    float wsum = 0.0f;
    for (int k = 0; k < n_used; ++k) wsum += topw[k];
    if (wsum > 0) for (int k = 0; k < n_used; ++k) topw[k] /= wsum;

    ZTensor Wg = z_tensor_from_gguf(e->gguf, b->ffn_gate_exps);
    ZTensor Wu = z_tensor_from_gguf(e->gguf, b->ffn_up_exps);
    ZTensor Wd = z_tensor_from_gguf(e->gguf, b->ffn_down_exps);
    float *moe_out = e->moe_out;
    memset(moe_out, 0, (size_t)n_embd * sizeof(float));

    size_t xq_norm_n = z_quantize_for_matvec(&Wg, normed, e->xq_buf, e->xq_buf_cap);
    const void *xq_norm = (xq_norm_n > 0) ? e->xq_buf : (const void *)normed;

    int nth = z_get_threads(); if (nth < 1) nth = 1;
    float *eouts = e->xb2; /* [n_used * n_embd] scratch */

    float lgtmp[1024];
    float lutmp[1024];
    float latmp[1024];
    z_block_q8_K xq_act_buf[8];
    size_t xq_act_n = 0;
    #pragma omp parallel num_threads(nth) if(nth > 1)
    {
        for (int k = 0; k < n_used; ++k) {
            int ex = topk[k];
            const uint8_t *gbase = (const uint8_t *)Wg.data + (size_t)ex * (size_t)Wg.nb[2];
            const uint8_t *ubase = (const uint8_t *)Wu.data + (size_t)ex * (size_t)Wu.nb[2];
            const uint8_t *dbase = (const uint8_t *)Wd.data + (size_t)ex * (size_t)Wd.nb[2];
            ZTensor Wge = Wg; Wge.data = gbase; Wge.ne[2] = 1;
            ZTensor Wue = Wu; Wue.data = ubase; Wue.ne[2] = 1;
            ZTensor Wde = Wd; Wde.data = dbase; Wde.ne[2] = 1;
            float *ldtmp = eouts + (size_t)k * n_embd;

            #pragma omp for schedule(static)
            for (int64_t r = 0; r < ff_dim; ++r) z_dot_row_f32(&lgtmp[r], &Wge, r, xq_norm, normed);
            #pragma omp for schedule(static)
            for (int64_t r = 0; r < ff_dim; ++r) z_dot_row_f32(&lutmp[r], &Wue, r, xq_norm, normed);

            #pragma omp single
            {
                ffn_silu(latmp, lgtmp, lutmp, ff_dim);
                xq_act_n = z_quantize_for_matvec(&Wde, latmp, xq_act_buf, sizeof(xq_act_buf));
            }
            /* implicit barrier after single */

            const void *xq_act = (xq_act_n > 0) ? (const void *)xq_act_buf : (const void *)latmp;
            #pragma omp for schedule(static)
            for (int64_t r = 0; r < (int64_t)n_embd; ++r) z_dot_row_f32(&ldtmp[r], &Wde, r, xq_act, latmp);

            float w = topw[k];
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < (int64_t)n_embd; ++i) ldtmp[i] *= w;
        }
    }

    /* reduce (serial, small) */
    for (int k = 0; k < n_used; ++k) {
        float *eo = eouts + (size_t)k * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) moe_out[i] += eo[i];
    }

    /* shared expert */
    if (b->ffn_up_shexp) {
        ZTensor Wgs = z_tensor_from_gguf(e->gguf, b->ffn_gate_shexp);
        ZTensor Wus = z_tensor_from_gguf(e->gguf, b->ffn_up_shexp);
        ZTensor Wds = z_tensor_from_gguf(e->gguf, b->ffn_down_shexp);
        float *gtmp = e->gtmp; float *utmp = e->utmp; float *atmp = e->atmp; float *dtmp = e->dtmp;
        size_t xq_s_n = z_quantize_for_matvec(&Wgs, normed, e->xq_buf, e->xq_buf_cap);
        const void *xq_s = (xq_s_n > 0) ? e->xq_buf : (const void *)normed;
        z_matvec_f32_pre(gtmp, &Wgs, xq_s, normed, ff_dim);
        z_matvec_f32_pre(utmp, &Wus, xq_s, normed, ff_dim);
        ffn_silu(atmp, gtmp, utmp, ff_dim);
        size_t xq_sd_n = z_quantize_for_matvec(&Wds, atmp, e->xq_buf, e->xq_buf_cap);
        const void *xq_sd = (xq_sd_n > 0) ? e->xq_buf : (const void *)atmp;
        z_matvec_f32_pre(dtmp, &Wds, xq_sd, atmp, (int64_t)n_embd);
        float sg = 0.0f;
        ZTensor Wsg = z_tensor_from_gguf(e->gguf, b->ffn_gate_inp_shexp);
        z_matvec_f32(&sg, &Wsg, normed, 1);
        sg = 1.0f / (1.0f + expf(-sg));
        for (uint32_t i = 0; i < n_embd; ++i) moe_out[i] += sg * dtmp[i];
    }

    for (uint32_t i = 0; i < n_embd; ++i) e->x[i] += moe_out[i];
}

int z_engine_forward(ZEngine *e, int32_t token, int pos, float *logits_out) {
    if (token < 0 || (uint32_t)token >= e->n_vocab) return -1;
    /* embedding */
    ZTensor embd = z_tensor_from_gguf(e->gguf, e->model.token_embd);
    dequant_f32_row(&embd, token, e->x);

    for (uint32_t il = 0; il < e->n_layers; ++il) {
        const ZQwen35Block *b = &e->model.blocks[il];
        if (b->is_recurrent) forward_gdn_layer(e, b, (int)il);
        else forward_attn_layer(e, b, (int)il, pos);
        forward_ffn_layer(e, b, (int)il);
        if (getenv("ZDBG") && (il==0 || il==3)) { char nm[64]; snprintf(nm,sizeof(nm),"l_out-%u",il); dbg_stats(nm,e->x,(int)e->n_embd); }
    }

    /* final norm */
    rms_norm_inplace(e->x, e->output_norm_w, e->n_embd, e->model.cfg.rms_norm_eps);
    /* output */
    ZTensor Wo = z_tensor_from_gguf(e->gguf, e->model.output);
    z_matvec_f32(e->logits, &Wo, e->x, (int64_t)e->n_vocab);
    if (logits_out) memcpy(logits_out, e->logits, (size_t)e->n_vocab * sizeof(float));
    return 0;
}
