#include "qwen35.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void set_err(char *err, size_t err_size, const char *fmt, ...) {
    if (!err || err_size == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_size, fmt, ap);
    va_end(ap);
}

static bool get_u32_required(const ZGguf *g, const char *key, uint32_t *out,
                             char *err, size_t err_size) {
    if (gguf_get_u32(g, key, out)) return true;
    set_err(err, err_size, "missing/invalid metadata key: %s", key);
    return false;
}

static bool get_f32_required(const ZGguf *g, const char *key, float *out,
                             char *err, size_t err_size) {
    if (gguf_get_f32(g, key, out)) return true;
    set_err(err, err_size, "missing/invalid metadata key: %s", key);
    return false;
}

static bool get_array_u32_4(const ZGguf *g, const char *key, uint32_t out[4],
                            char *err, size_t err_size) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || v->type != Z_GGUF_ARRAY || v->value.array.count != 4) {
        set_err(err, err_size, "missing/invalid array key: %s", key);
        return false;
    }
    const ZGgufArray *a = &v->value.array;
    for (uint64_t i = 0; i < 4; ++i) {
        uint32_t val = 0;
        switch (a->elem_type) {
            case Z_GGUF_UINT32: val = ((uint32_t *)a->data)[i]; break;
            case Z_GGUF_INT32: val = (uint32_t)((int32_t *)a->data)[i]; break;
            case Z_GGUF_UINT64: val = (uint32_t)((uint64_t *)a->data)[i]; break;
            case Z_GGUF_INT64: val = (uint32_t)((int64_t *)a->data)[i]; break;
            default:
                set_err(err, err_size, "unsupported array element type for %s", key);
                return false;
        }
        out[i] = val;
    }
    return true;
}

static const ZGgufTensor *require_tensor(const ZGguf *g, const char *name,
                                         char *err, size_t err_size) {
    const ZGgufTensor *t = gguf_tensor(g, name);
    if (!t) set_err(err, err_size, "missing tensor: %s", name);
    return t;
}

static const ZGgufTensor *optional_tensor(const ZGguf *g, const char *name) {
    return gguf_tensor(g, name);
}

static bool tensor_is_1d(const ZGgufTensor *t, uint64_t d0) {
    return t && t->n_dims == 1 && t->dims[0] == d0;
}

static bool tensor_is_2d(const ZGgufTensor *t, uint64_t d0, uint64_t d1) {
    return t && t->n_dims == 2 && t->dims[0] == d0 && t->dims[1] == d1;
}

static bool tensor_is_3d(const ZGgufTensor *t, uint64_t d0, uint64_t d1, uint64_t d2) {
    return t && t->n_dims == 3 && t->dims[0] == d0 && t->dims[1] == d1 && t->dims[2] == d2;
}

int qwen35_load_from_gguf(const ZGguf *g, ZQwen35Model *out, char *err, size_t err_size) {
    if (!g || !out) {
        set_err(err, err_size, "invalid argument");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    const char *arch = gguf_get_string(g, "general.architecture");
    if (!arch || strcmp(arch, "qwen35moe") != 0) {
        set_err(err, err_size, "unsupported architecture: %s", arch ? arch : "(missing)");
        return -1;
    }

    ZQwen35Config *c = &out->cfg;
    if (!get_u32_required(g, "qwen35moe.block_count", &c->block_count, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.context_length", &c->context_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.embedding_length", &c->embedding_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.attention.head_count", &c->attention_head_count, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.attention.head_count_kv", &c->attention_head_count_kv, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.attention.key_length", &c->key_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.attention.value_length", &c->value_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.rope.dimension_count", &c->rope_dimension_count, err, err_size)) return -1;
    if (!get_array_u32_4(g, "qwen35moe.rope.dimension_sections", c->rope_dimension_sections, err, err_size)) return -1;
    if (!get_f32_required(g, "qwen35moe.rope.freq_base", &c->rope_freq_base, err, err_size)) return -1;
    if (!get_f32_required(g, "qwen35moe.attention.layer_norm_rms_epsilon", &c->rms_norm_eps, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.expert_count", &c->expert_count, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.expert_used_count", &c->expert_used_count, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.expert_feed_forward_length", &c->expert_ff_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.expert_shared_feed_forward_length", &c->shared_expert_ff_length, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.ssm.conv_kernel", &c->ssm_conv_kernel, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.ssm.state_size", &c->ssm_state_size, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.ssm.group_count", &c->ssm_group_count, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.ssm.time_step_rank", &c->ssm_time_step_rank, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.ssm.inner_size", &c->ssm_inner_size, err, err_size)) return -1;
    if (!get_u32_required(g, "qwen35moe.full_attention_interval", &c->full_attention_interval, err, err_size)) return -1;
    gguf_get_u32(g, "qwen35moe.nextn_predict_layers", &c->nextn_predict_layers);

    out->token_embd = require_tensor(g, "token_embd.weight", err, err_size);
    out->output_norm = require_tensor(g, "output_norm.weight", err, err_size);
    out->output = require_tensor(g, "output.weight", err, err_size);
    if (!out->token_embd || !out->output_norm || !out->output) return -1;

    if (out->token_embd->n_dims != 2 || out->token_embd->dims[0] != c->embedding_length) {
        set_err(err, err_size, "unexpected token_embd shape");
        return -1;
    }
    c->vocab_size = (uint32_t)out->token_embd->dims[1];
    if (!tensor_is_1d(out->output_norm, c->embedding_length)) {
        set_err(err, err_size, "unexpected output_norm shape");
        return -1;
    }
    if (!tensor_is_2d(out->output, c->embedding_length, c->vocab_size)) {
        set_err(err, err_size, "unexpected output shape");
        return -1;
    }

    if (c->block_count > Z_QWEN35_MAX_BLOCKS) {
        set_err(err, err_size, "block_count %u exceeds max %u", c->block_count, Z_QWEN35_MAX_BLOCKS);
        return -1;
    }
    out->n_blocks = c->block_count;

    for (uint32_t i = 0; i < c->block_count; ++i) {
        ZQwen35Block *b = &out->blocks[i];
        b->index = i;
        char name[128];

        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", i);
        b->attn_norm = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", i);
        b->post_attention_norm = require_tensor(g, name, err, err_size);
        if (!b->attn_norm || !b->post_attention_norm) return -1;

        snprintf(name, sizeof(name), "blk.%u.attn_qkv.weight", i);
        b->attn_qkv = optional_tensor(g, name);
        b->is_recurrent = b->attn_qkv != NULL;

        if (b->is_recurrent) {
            snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", i);
            b->attn_gate = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", i);
            b->ssm_conv1d = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", i);
            b->ssm_dt_bias = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_a", i);
            b->ssm_a = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", i);
            b->ssm_alpha = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", i);
            b->ssm_beta = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", i);
            b->ssm_norm = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", i);
            b->ssm_out = require_tensor(g, name, err, err_size);
            if (!b->attn_gate || !b->ssm_conv1d || !b->ssm_dt_bias || !b->ssm_a ||
                !b->ssm_alpha || !b->ssm_beta || !b->ssm_norm || !b->ssm_out) return -1;
        } else {
            snprintf(name, sizeof(name), "blk.%u.attn_q.weight", i);
            b->attn_q = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.attn_k.weight", i);
            b->attn_k = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.attn_v.weight", i);
            b->attn_v = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.attn_output.weight", i);
            b->attn_output = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", i);
            b->attn_q_norm = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", i);
            b->attn_k_norm = require_tensor(g, name, err, err_size);
            if (!b->attn_q || !b->attn_k || !b->attn_v || !b->attn_output ||
                !b->attn_q_norm || !b->attn_k_norm) return -1;
        }

        snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", i);
        b->ffn_gate_inp = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp_shexp.weight", i);
        b->ffn_gate_inp_shexp = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.weight", i);
        b->ffn_gate_exps = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_up_exps.weight", i);
        b->ffn_up_exps = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.weight", i);
        b->ffn_down_exps = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", i);
        b->ffn_gate_shexp = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", i);
        b->ffn_up_shexp = require_tensor(g, name, err, err_size);
        snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", i);
        b->ffn_down_shexp = require_tensor(g, name, err, err_size);
        if (!b->ffn_gate_inp || !b->ffn_gate_inp_shexp || !b->ffn_gate_exps ||
            !b->ffn_up_exps || !b->ffn_down_exps || !b->ffn_gate_shexp ||
            !b->ffn_up_shexp || !b->ffn_down_shexp) return -1;

        snprintf(name, sizeof(name), "blk.%u.nextn.eh_proj.weight", i);
        b->nextn_eh_proj = optional_tensor(g, name);
        if (b->nextn_eh_proj) {
            snprintf(name, sizeof(name), "blk.%u.nextn.enorm.weight", i);
            b->nextn_enorm = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.nextn.hnorm.weight", i);
            b->nextn_hnorm = require_tensor(g, name, err, err_size);
            snprintf(name, sizeof(name), "blk.%u.nextn.shared_head_norm.weight", i);
            b->nextn_shared_head_norm = require_tensor(g, name, err, err_size);
            if (!b->nextn_enorm || !b->nextn_hnorm || !b->nextn_shared_head_norm) return -1;
            out->has_mtp = true;
        }
    }

    /* Basic shape sanity. Keep permissive: real layout wins over assumptions. */
    for (uint32_t i = 0; i < out->n_blocks; ++i) {
        const ZQwen35Block *b = &out->blocks[i];
        if (!tensor_is_1d(b->attn_norm, c->embedding_length) ||
            !tensor_is_1d(b->post_attention_norm, c->embedding_length)) {
            set_err(err, err_size, "block %u norm shape mismatch", i);
            return -1;
        }
    }

    return 0;
}

void qwen35_print_model(const ZQwen35Model *m) {
    if (!m) return;
    const ZQwen35Config *c = &m->cfg;
    printf("Qwen35 model\n");
    printf("  blocks=%u ctx=%u embd=%u heads=%u kv_heads=%u key=%u value=%u\n",
           c->block_count, c->context_length, c->embedding_length,
           c->attention_head_count, c->attention_head_count_kv,
           c->key_length, c->value_length);
    printf("  experts=%u used=%u expert_ff=%u shared_ff=%u\n",
           c->expert_count, c->expert_used_count, c->expert_ff_length, c->shared_expert_ff_length);
    printf("  ssm inner=%u state=%u groups=%u dt_rank=%u conv=%u\n",
           c->ssm_inner_size, c->ssm_state_size, c->ssm_group_count,
           c->ssm_time_step_rank, c->ssm_conv_kernel);
    printf("  rope dim=%u sections=[%u,%u,%u,%u] freq_base=%g\n",
           c->rope_dimension_count, c->rope_dimension_sections[0], c->rope_dimension_sections[1],
           c->rope_dimension_sections[2], c->rope_dimension_sections[3], c->rope_freq_base);
    printf("  vocab=%u mtp=%s nextn_predict_layers=%u\n",
           c->vocab_size, m->has_mtp ? "yes" : "no", c->nextn_predict_layers);
    for (uint32_t i = 0; i < m->n_blocks; ++i) {
        const ZQwen35Block *b = &m->blocks[i];
        printf("  blk %-2u %-10s gate_exps=%s down_exps=%s%s\n",
               i, b->is_recurrent ? "recurrent" : "full_attn",
               gguf_type_name(b->ffn_gate_exps->type),
               gguf_type_name(b->ffn_down_exps->type),
               b->nextn_eh_proj ? " nextn" : "");
    }
}
