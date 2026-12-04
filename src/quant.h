#ifndef ZEPHEI_QUANT_H
#define ZEPHEI_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Z_QK_K 256
#define Z_QK4_0 32
#define Z_QK8_0 32

typedef uint16_t z_fp16_t;

/* GGUF/ggml block layouts - must match ggml-common.h exactly. */
typedef struct { z_fp16_t d; uint8_t qs[Z_QK8_0]; } z_block_q8_0;
typedef struct { union { struct { z_fp16_t d; z_fp16_t dmin; }; z_fp16_t dm[2]; }; uint8_t scales[12]; uint8_t qs[Z_QK_K/2]; } z_block_q4_K;
typedef struct { uint8_t hmask[Z_QK_K/8]; uint8_t qs[Z_QK_K/4]; uint8_t scales[12]; z_fp16_t d; } z_block_q3_K;
typedef struct { uint8_t ql[Z_QK_K/2]; uint8_t qh[Z_QK_K/4]; int8_t scales[Z_QK_K/16]; z_fp16_t d; } z_block_q6_K;
typedef struct { z_fp16_t d; uint8_t qs[3*Z_QK_K/8]; } z_block_iq3_xxs;
typedef struct { z_fp16_t d; uint16_t scales_h; uint8_t scales_l[Z_QK_K/64]; uint8_t qs[Z_QK_K/2]; } z_block_iq4_xs;
typedef struct { float d; int8_t qs[Z_QK_K]; int16_t bsums[Z_QK_K/16]; } z_block_q8_K;

float z_fp16_to_f32(z_fp16_t h);
z_fp16_t z_f32_to_fp16(float f);

void z_dequant_row_q8_0(const void *restrict x, float *restrict y, int64_t k);
void z_dequant_row_q4_K(const void *restrict x, float *restrict y, int64_t k);
void z_dequant_row_q3_K(const void *restrict x, float *restrict y, int64_t k);
void z_dequant_row_q6_K(const void *restrict x, float *restrict y, int64_t k);
void z_dequant_row_iq3_xxs(const void *restrict x, float *restrict y, int64_t k);
void z_dequant_row_iq4_xs(const void *restrict x, float *restrict y, int64_t k);

void z_quantize_row_q8_K_ref(const float *restrict x, void *restrict vy, int64_t k);

void z_vec_dot_q8_0_q8_0(int n, float *restrict s, const void *restrict vx, const void *restrict vy);
void z_vec_dot_q4_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy);
void z_vec_dot_q3_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy);
void z_vec_dot_q6_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy);
void z_vec_dot_iq3_xxs_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy);
void z_vec_dot_iq4_xs_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy);

#ifdef __cplusplus
}
#endif

#endif
