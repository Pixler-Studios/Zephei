#ifndef ZEPHEI_QWEN35_H
#define ZEPHEI_QWEN35_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Z_QWEN35_MAX_BLOCKS 128

typedef struct {
    uint32_t block_count;
    uint32_t context_length;
    uint32_t embedding_length;
    uint32_t attention_head_count;
    uint32_t attention_head_count_kv;
    uint32_t key_length;
    uint32_t value_length;
    uint32_t rope_dimension_count;
    uint32_t rope_dimension_sections[4];
    float rope_freq_base;
    float rms_norm_eps;
    uint32_t expert_count;
    uint32_t expert_used_count;
    uint32_t expert_ff_length;
    uint32_t shared_expert_ff_length;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_time_step_rank;
    uint32_t ssm_inner_size;
    uint32_t full_attention_interval;
    uint32_t nextn_predict_layers;
    uint32_t vocab_size;
} ZQwen35Config;

typedef struct {
    uint32_t index;
    bool is_recurrent; /* true = SSM/linear-attention style, false = full attention */

    const ZGgufTensor *attn_norm;
    const ZGgufTensor *post_attention_norm;

    /* Full attention branch. */
    const ZGgufTensor *attn_q;
    const ZGgufTensor *attn_k;
    const ZGgufTensor *attn_v;
    const ZGgufTensor *attn_output;
    const ZGgufTensor *attn_q_norm;
    const ZGgufTensor *attn_k_norm;

    /* Recurrent/linear branch. */
    const ZGgufTensor *attn_qkv;
    const ZGgufTensor *attn_gate;
    const ZGgufTensor *ssm_conv1d;
    const ZGgufTensor *ssm_dt_bias;
    const ZGgufTensor *ssm_a;
    const ZGgufTensor *ssm_alpha;
    const ZGgufTensor *ssm_beta;
    const ZGgufTensor *ssm_norm;
    const ZGgufTensor *ssm_out;

    /* MoE + shared expert. */
    const ZGgufTensor *ffn_gate_inp;
    const ZGgufTensor *ffn_gate_inp_shexp;
    const ZGgufTensor *ffn_gate_exps;
    const ZGgufTensor *ffn_up_exps;
    const ZGgufTensor *ffn_down_exps;
    const ZGgufTensor *ffn_gate_shexp;
    const ZGgufTensor *ffn_up_shexp;
    const ZGgufTensor *ffn_down_shexp;

    /* MTP / NextN (present on the last block in this GGUF). */
    const ZGgufTensor *nextn_eh_proj;
    const ZGgufTensor *nextn_enorm;
    const ZGgufTensor *nextn_hnorm;
    const ZGgufTensor *nextn_shared_head_norm;
} ZQwen35Block;

typedef struct {
    ZQwen35Config cfg;
    const ZGgufTensor *token_embd;
    const ZGgufTensor *output_norm;
    const ZGgufTensor *output;
    ZQwen35Block blocks[Z_QWEN35_MAX_BLOCKS];
    uint32_t n_blocks;
    bool has_mtp;
} ZQwen35Model;

int qwen35_load_from_gguf(const ZGguf *g, ZQwen35Model *out, char *err, size_t err_size);
void qwen35_print_model(const ZQwen35Model *m);

#ifdef __cplusplus
}
#endif

#endif
