#define _GNU_SOURCE
#include "quant.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define Z_MIN(a,b) ((a)<(b)?(a):(b))
#define Z_MAX(a,b) ((a)>(b)?(a):(b))

static const uint8_t kmask_iq2xs[8] = {1,2,4,8,16,32,64,128};
static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

static const uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

float z_fp16_to_f32(z_fp16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

z_fp16_t z_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (z_fp16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        if (mant & 0x1000u) mant += 0x2000u;
        return (z_fp16_t)(sign | (mant >> 13));
    }
    if (exp >= 31) return (z_fp16_t)(sign | 0x7c00u);
    if (mant & 0x1000u) {
        mant += 0x2000u;
        if (mant & 0x800000u) { mant = 0; exp++; if (exp >= 31) return (z_fp16_t)(sign | 0x7c00u); }
    }
    return (z_fp16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

void z_dequant_row_q8_0(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_q8_0 *x = (const z_block_q8_0 *)vx;
    const int nb = (int)(k / Z_QK8_0);
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d);
        for (int j = 0; j < Z_QK8_0; ++j) y[i*Z_QK8_0 + j] = d * (float)((int8_t)x[i].qs[j]);
    }
}

static void get_scale_min_k4(int j, const uint8_t *scales, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = scales[j] & 63; *m = scales[j+4] & 63; }
    else { *d = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4); *m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4); }
}

void z_dequant_row_q4_K(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_q4_K *x = (const z_block_q4_K *)vx;
    const int nb = (int)(k / Z_QK_K);
    for (int i = 0; i < nb; ++i) {
        const uint8_t *q = x[i].qs;
        const float d = z_fp16_to_f32(((const z_fp16_t *)&x[i])[0]);
        const float minv = z_fp16_to_f32(((const z_fp16_t *)&x[i])[1]);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < Z_QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = minv * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = minv * m;
            for (int l = 0; l < 32; ++l) y[i*Z_QK_K + j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[i*Z_QK_K + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

void z_dequant_row_q3_K(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_q3_K *x = (const z_block_q3_K *)vx;
    const int nb = (int)(k / Z_QK_K);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    for (int i = 0; i < nb; ++i) {
        const float d_all = z_fp16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        uint8_t m = 1;
        uint32_t aux[4];
        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int is = 0;
        float *yy = y + i*Z_QK_K;
        for (int j = 0; j < Z_QK_K; j += 128) {
            int shift = 0;
            for (int k2 = 0; k2 < 4; ++k2) {
                const int8_t sc = (int8_t)(((aux[is/4] >> (8*(is%4))) & 0xFF)) - 32;
                const float dl = d_all * (float)sc;
                for (int l = 0; l < 16; ++l) {
                    int8_t ql = (qs[l] >> shift) & 3;
                    int8_t qh = (hm[l] & m) ? 0 : 4;
                    yy[l] = dl * (float)(ql - qh);
                }
                is++; yy += 16; shift += 2;
            }
            m <<= 1;
        }
    }
}

void z_dequant_row_q6_K(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_q6_K *x = (const z_block_q6_K *)vx;
    const int nb = (int)(k / Z_QK_K);
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        float *yy = y + i*Z_QK_K;
        for (int n = 0; n < Z_QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                yy[l + 0] = d * sc[is + 0] * q1;
                yy[l + 32] = d * sc[is + 2] * q2;
                yy[l + 64] = d * sc[is + 4] * q3;
                yy[l + 96] = d * sc[is + 6] * q4;
            }
            yy += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void z_dequant_row_iq3_xxs(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_iq3_xxs *x = (const z_block_iq3_xxs *)vx;
    const int nb = (int)(k / Z_QK_K);
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d);
        const uint8_t *qs = (const uint8_t *)x[i].qs;
        const uint8_t *scales_and_signs = qs + Z_QK_K/4;
        float *yy = y + i*Z_QK_K;
        for (int ib32 = 0; ib32 < Z_QK_K/32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[ib32*8 + 2*l+0]);
                const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[ib32*8 + 2*l+1]);
                for (int j = 0; j < 4; ++j) {
                    yy[j+0] = db * (float)g1[j] * ((signs & kmask_iq2xs[j+0]) ? -1.f : 1.f);
                    yy[j+4] = db * (float)g2[j] * ((signs & kmask_iq2xs[j+4]) ? -1.f : 1.f);
                }
                yy += 8;
            }
        }
    }
}

void z_dequant_row_iq4_xs(const void *restrict vx, float *restrict y, int64_t k) {
    const z_block_iq4_xs *x = (const z_block_iq4_xs *)vx;
    const int nb = (int)(k / Z_QK_K);
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d);
        float *yy = y + i*Z_QK_K;
        const uint8_t *qs = x[i].qs;
        const uint16_t sh = x[i].scales_h;
        for (int ib = 0; ib < Z_QK_K/32; ++ib) {
            const int ls = ((x[i].scales_l[ib/2] >> (4*(ib%2))) & 0xF) | (((sh >> (2*ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                yy[j + 0]  = dl * (float)kvalues_iq4nl[qs[j] & 0xF];
                yy[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >>  4];
            }
            qs += 16;
            yy += 32;
        }
    }
}

void z_quantize_row_q8_K_ref(const float *restrict x, void *restrict vy, int64_t k) {
    z_block_q8_K *y = (z_block_q8_K *)vy;
    const int nb = (int)(k / Z_QK_K);
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < Z_QK_K; ++j) amax = Z_MAX(amax, fabsf(x[i*Z_QK_K + j]));
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = d;
        for (int j = 0; j < Z_QK_K/16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) {
                int v = (int)roundf(x[i*Z_QK_K + j*16 + l] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                y[i].qs[j*16 + l] = (int8_t)v;
                sum += v;
            }
            y[i].bsums[j] = (int16_t)sum;
        }
    }
}

static void dot_dequant_ref(int n, float *restrict s, const void *restrict vx, const void *restrict vy,
                            void (*deq)(const void*, float*, int64_t)) {
    float tmpx[8192];
    float *px = tmpx;
    float *heap = NULL;
    if (n > 8192) { heap = (float*)malloc((size_t)n*sizeof(float)); if(!heap){*s=0;return;} px=heap; }
    deq(vx, px, n);
    const z_block_q8_K *by = (const z_block_q8_K *)vy;
    int nb = n / Z_QK_K;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = by[i].d;
        const int8_t *qs = by[i].qs;
        const int base = i * Z_QK_K;
#if defined(__AVX2__)
        __m256 vacc = _mm256_setzero_ps();
        for (int j = 0; j < Z_QK_K; j += 16) {
            /* load 16 int8 -> 16 int32 -> 16 float */
            __m128i q8 = _mm_loadu_si128((const __m128i*)(qs + j));
            __m256i q32lo = _mm256_cvtepi8_epi32(q8);
            __m128i q8hi = _mm_srli_si128(q8, 8);
            __m256i q32hi = _mm256_cvtepi8_epi32(q8hi);
            __m256 qf0 = _mm256_cvtepi32_ps(q32lo);
            __m256 qf1 = _mm256_cvtepi32_ps(q32hi);
            __m256 xf0 = _mm256_loadu_ps(px + base + j);
            __m256 xf1 = _mm256_loadu_ps(px + base + j + 8);
            vacc = _mm256_fmadd_ps(xf0, qf0, vacc);
            vacc = _mm256_fmadd_ps(xf1, qf1, vacc);
        }
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        acc += d * _mm_cvtss_f32(sum);
#else
        float sumi = 0.0f;
        for (int j = 0; j < Z_QK_K; ++j) sumi += px[base + j] * (float)qs[j];
        acc += d * sumi;
#endif
    }
    *s = acc;
    free(heap);
}

void z_vec_dot_q8_0_q8_0(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const z_block_q8_0 *x = (const z_block_q8_0 *)vx;
    const z_block_q8_0 *y = (const z_block_q8_0 *)vy;
    const int nb = n / Z_QK8_0;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int sumi = 0;
#if defined(__AVX2__)
        __m256i vxv = _mm256_loadu_si256((const __m256i*)x[i].qs);
        __m256i vyv = _mm256_loadu_si256((const __m256i*)y[i].qs);
        __m256i mx0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vxv));
        __m256i my0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vyv));
        __m256i p = _mm256_madd_epi16(mx0,my0);
        __m256i mx1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vxv,1));
        __m256i my1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vyv,1));
        p = _mm256_add_epi32(p, _mm256_madd_epi16(mx1,my1));
        __m128i lo = _mm256_castsi256_si128(p);
        __m128i hi = _mm256_extracti128_si256(p,1);
        __m128i sum = _mm_add_epi32(lo,hi);
        sum = _mm_hadd_epi32(sum,sum);
        sum = _mm_hadd_epi32(sum,sum);
        sumi = _mm_cvtsi128_si32(sum);
#else
        for (int j = 0; j < Z_QK8_0; ++j) sumi += (int)(int8_t)x[i].qs[j] * (int)(int8_t)y[i].qs[j];
#endif
        acc += z_fp16_to_f32(x[i].d) * z_fp16_to_f32(y[i].d) * (float)sumi;
    }
    *s = acc;
}
void z_vec_dot_q4_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) { dot_dequant_ref(n,s,vx,vy,z_dequant_row_q4_K); }
void z_vec_dot_q3_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) { dot_dequant_ref(n,s,vx,vy,z_dequant_row_q3_K); }
#if defined(__AVX2__)
static inline float hsum_float_8_q(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
static inline __m256i mul_add_epi8_q(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}
static inline __m128i get_scale_shuffle_q6(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}
#endif
void z_vec_dot_q6_K_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const z_block_q6_K *x = (const z_block_q6_K *)vx;
    const z_block_q8_K *y = (const z_block_q8_K *)vy;
    const int nb = n / Z_QK_K;

#if defined(__AVX2__)
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * z_fp16_to_f32(x[i].d);
        const uint8_t * q4 = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * q8 = y[i].qs;

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        /* subtract 32*bias: q6 values were encoded as (q+32), so dot uses q+32 terms; subtract 32*sum(q8*scale) */
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;
        for (int j = 0; j < Z_QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8_q(acc);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        const int8_t *qsy = y[i].qs;
        float fsum = 0.0f;
        for (int n2 = 0; n2 < Z_QK_K; n2 += 128) {
            const int8_t *qs = qsy + n2;
            for (int l = 0; l < 32; ++l) {
                const int is = l/16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                fsum += (float)sc[is + 0] * (float)((int)q1 * (int)qs[l + 0]);
                fsum += (float)sc[is + 2] * (float)((int)q2 * (int)qs[l + 32]);
                fsum += (float)sc[is + 4] * (float)((int)q3 * (int)qs[l + 64]);
                fsum += (float)sc[is + 6] * (float)((int)q4 * (int)qs[l + 96]);
            }
            ql += 64; qh += 32; sc += 8;
        }
        acc += d * fsum;
    }
    *s = acc;
#endif
}
static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};

void z_vec_dot_iq3_xxs_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const z_block_iq3_xxs *x = (const z_block_iq3_xxs *)vx;
    const z_block_q8_K *y = (const z_block_q8_K *)vy;
    const int nb = n / Z_QK_K;

#if defined(__AVX2__)
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t aux32[2];
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t * q3 = (const uint8_t *)x[i].qs;
        const uint8_t * gas = q3 + Z_QK_K/4;
        const int8_t  * q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < Z_QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]], (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                  (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]], (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i q2_2 = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]], (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                  (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]], (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x((long long)signs64[(aux32[0] >> 21) & 127], (long long)signs64[(aux32[0] >> 14) & 127],
                                                   (long long)signs64[(aux32[0] >>  7) & 127], (long long)signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x((long long)signs64[(aux32[1] >> 21) & 127], (long long)signs64[(aux32[1] >> 14) & 127],
                                                   (long long)signs64[(aux32[1] >>  7) & 127], (long long)signs64[(aux32[1] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16((int16_t)(2*ls1+1)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16((int16_t)(2*ls2+1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.25f * hsum_float_8_q(accumf);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *qs = (const uint8_t *)x[i].qs;
        const uint8_t *scales_and_signs = qs + Z_QK_K/4;
        const int8_t *qy = y[i].qs;
        float fsum = 0.0f;
        for (int ib32 = 0; ib32 < Z_QK_K/32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t));
            const float db = (0.5f + (aux32 >> 28)) * 0.5f;
            const int8_t *qyb = qy + ib32*32;
            float sumi = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[ib32*8 + 2*l+0]);
                const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[ib32*8 + 2*l+1]);
                const int8_t *qyl = qyb + l*8;
                for (int j = 0; j < 4; ++j) {
                    sumi += (float)g1[j] * ((signs & kmask_iq2xs[j+0]) ? -(float)qyl[j] : (float)qyl[j]);
                    sumi += (float)g2[j] * ((signs & kmask_iq2xs[j+4]) ? -(float)qyl[j+4] : (float)qyl[j+4]);
                }
            }
            fsum += db * sumi;
        }
        acc += d * fsum;
    }
    *s = acc;
#endif
}
void z_vec_dot_iq4_xs_q8_K(int n, float *restrict s, const void *restrict vx, const void *restrict vy) {
    const z_block_iq4_xs *x = (const z_block_iq4_xs *)vx;
    const z_block_q8_K *y = (const z_block_q8_K *)vy;
    const int nb = n / Z_QK_K;

#if defined(__AVX2__)
    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < Z_QK_K/32; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q4b_1 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i p16_1 = mul_add_epi8_q(q4b_1, q8b_1);
            const __m256i p16_2 = mul_add_epi8_q(q4b_2, q8b_2);
            const int16_t ls1 = ((x[ibl].scales_l[ib/2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib/2] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
            const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(z_fp16_to_f32(x[ibl].d)*y[ibl].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
    }
    *s = hsum_float_8_q(accum);
#else
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = z_fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *qs = x[i].qs;
        const int8_t *qy = y[i].qs;
        const uint16_t sh = x[i].scales_h;
        float fsum = 0.0f;
        for (int ib = 0; ib < Z_QK_K/32; ++ib) {
            const int ls = ((x[i].scales_l[ib/2] >> (4*(ib%2))) & 0xF) | (((sh >> (2*ib)) & 3) << 4);
            const float dl = (float)(ls - 32);
            const int8_t *qyb = qy + ib*32;
            for (int j = 0; j < 16; ++j) {
                fsum += dl * ((float)kvalues_iq4nl[qs[j] & 0xF] * (float)qyb[j] + (float)kvalues_iq4nl[qs[j] >> 4] * (float)qyb[j + 16]);
            }
            qs += 16;
        }
        acc += d * fsum;
    }
    *s = acc;
#endif
}
