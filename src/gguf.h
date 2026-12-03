#ifndef ZEPHEI_GGUF_H
#define ZEPHEI_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GGUF scalar metadata value types. */
typedef enum {
    Z_GGUF_UINT8   = 0,
    Z_GGUF_INT8    = 1,
    Z_GGUF_UINT16  = 2,
    Z_GGUF_INT16   = 3,
    Z_GGUF_UINT32  = 4,
    Z_GGUF_INT32   = 5,
    Z_GGUF_FLOAT32 = 6,
    Z_GGUF_BOOL    = 7,
    Z_GGUF_STRING  = 8,
    Z_GGUF_ARRAY   = 9,
    Z_GGUF_UINT64  = 10,
    Z_GGUF_INT64   = 11,
    Z_GGUF_FLOAT64 = 12
} ZGgufMetaType;

/* GGML tensor type codes used by GGUF. */
typedef enum {
    Z_TYPE_F32 = 0,
    Z_TYPE_F16 = 1,
    Z_TYPE_Q4_0 = 2,
    Z_TYPE_Q4_1 = 3,
    Z_TYPE_Q5_0 = 6,
    Z_TYPE_Q5_1 = 7,
    Z_TYPE_Q8_0 = 8,
    Z_TYPE_Q8_1 = 9,
    Z_TYPE_Q2_K = 10,
    Z_TYPE_Q3_K = 11,
    Z_TYPE_Q4_K = 12,
    Z_TYPE_Q5_K = 13,
    Z_TYPE_Q6_K = 14,
    Z_TYPE_Q8_K = 15,
    Z_TYPE_IQ2_XXS = 16,
    Z_TYPE_IQ2_XS = 17,
    Z_TYPE_IQ3_XXS = 18,
    Z_TYPE_IQ1_S = 19,
    Z_TYPE_IQ4_NL = 20,
    Z_TYPE_IQ3_S = 21,
    Z_TYPE_IQ2_S = 22,
    Z_TYPE_IQ4_XS = 23,
    Z_TYPE_I8 = 24,
    Z_TYPE_I16 = 25,
    Z_TYPE_I32 = 26,
    Z_TYPE_I64 = 27,
    Z_TYPE_F64 = 28,
    Z_TYPE_IQ1_M = 29,
    Z_TYPE_BF16 = 30,
    Z_TYPE_TQ1_0 = 34,
    Z_TYPE_TQ2_0 = 35,
    Z_TYPE_MXFP4 = 39,
    Z_TYPE_NVFP4 = 40,
    Z_TYPE_Q1_0 = 41,
    Z_TYPE_Q2_0 = 42,
    Z_TYPE_F8_E4M3 = 43
} ZGgmlType;

typedef struct {
    ZGgufMetaType elem_type;
    uint64_t count;
    void *data;        /* Native-endian numeric array for scalar element types. */
    char **strings;    /* Non-NULL only for arrays of strings. */
} ZGgufArray;

typedef struct {
    ZGgufMetaType type;
    union {
        uint8_t u8;
        int8_t i8;
        uint16_t u16;
        int16_t i16;
        uint32_t u32;
        int32_t i32;
        float f32;
        bool boolean;
        char *str;
        uint64_t u64;
        int64_t i64;
        double f64;
        ZGgufArray array;
    } value;
} ZGgufValue;

typedef struct {
    char *key;
    ZGgufValue value;
} ZGgufKv;

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
} ZGgufTensor;

typedef struct {
    int fd;
    void *map;
    size_t file_size;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    uint32_t alignment;
    ZGgufKv *kv;
    ZGgufTensor *tensors;
    uint8_t *data;
    size_t data_size;
} ZGguf;

/* Open a GGUF file read-only and memory-map it. Returns 0 on success. */
int gguf_open(const char *path, ZGguf *out, char *err, size_t err_size);
void gguf_close(ZGguf *g);

const ZGgufValue *gguf_get(const ZGguf *g, const char *key);
const ZGgufTensor *gguf_tensor(const ZGguf *g, const char *name);

/* Helpers for strongly typed metadata reads. Return false on missing/wrong type. */
bool gguf_get_u32(const ZGguf *g, const char *key, uint32_t *out);
bool gguf_get_u64(const ZGguf *g, const char *key, uint64_t *out);
bool gguf_get_i32(const ZGguf *g, const char *key, int32_t *out);
bool gguf_get_f32(const ZGguf *g, const char *key, float *out);
bool gguf_get_bool(const ZGguf *g, const char *key, bool *out);
const char *gguf_get_string(const ZGguf *g, const char *key);

/* Tensor layout helpers. */
const char *gguf_type_name(uint32_t type);
int gguf_type_block_elements(uint32_t type);
size_t gguf_type_block_bytes(uint32_t type);
uint64_t gguf_tensor_elements(const ZGgufTensor *t);
uint64_t gguf_tensor_bytes(const ZGgufTensor *t);
void *gguf_tensor_data(const ZGguf *g, const ZGgufTensor *t);

/* Convenience print for debugging/validation. */
void gguf_print_summary(const ZGguf *g);

#ifdef __cplusplus
}
#endif

#endif
