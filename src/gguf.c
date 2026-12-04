#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} Reader;

static bool reader_has(const Reader *r, size_t n) {
    return r->p <= r->end && n <= (size_t)(r->end - r->p);
}

static uint8_t read_u8(Reader *r) {
    uint8_t v = *r->p;
    r->p += 1;
    return v;
}

static uint16_t read_u16(Reader *r) {
    uint16_t v = (uint16_t)read_u8(r);
    v |= (uint16_t)((uint16_t)read_u8(r) << 8);
    return v;
}

static uint32_t read_u32(Reader *r) {
    uint32_t v = (uint32_t)read_u8(r);
    v |= (uint32_t)read_u8(r) << 8;
    v |= (uint32_t)read_u8(r) << 16;
    v |= (uint32_t)read_u8(r) << 24;
    return v;
}

static uint64_t read_u64(Reader *r) {
    uint64_t v = (uint64_t)read_u32(r);
    v |= (uint64_t)read_u32(r) << 32;
    return v;
}

static int8_t read_i8(Reader *r) {
    return (int8_t)read_u8(r);
}

static int16_t read_i16(Reader *r) {
    return (int16_t)read_u16(r);
}

static int32_t read_i32(Reader *r) {
    return (int32_t)read_u32(r);
}

static int64_t read_i64(Reader *r) {
    return (int64_t)read_u64(r);
}

static float read_f32(Reader *r) {
    uint32_t bits = read_u32(r);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static double read_f64(Reader *r) {
    uint64_t bits = read_u64(r);
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static char *read_string(Reader *r, char *err, size_t err_size) {
    uint64_t len = read_u64(r);
    if (len > (uint64_t)(r->end - r->p) || len > SIZE_MAX - 1) {
        snprintf(err, err_size, "GGUF string length out of bounds (%" PRIu64 ")", len);
        return NULL;
    }
    char *s = (char *)malloc((size_t)len + 1);
    if (!s) {
        snprintf(err, err_size, "out of memory reading string");
        return NULL;
    }
    memcpy(s, r->p, (size_t)len);
    s[len] = '\0';
    r->p += len;
    return s;
}

static size_t scalar_type_size(ZGgufMetaType t) {
    switch (t) {
        case Z_GGUF_UINT8:
        case Z_GGUF_INT8:
        case Z_GGUF_BOOL:
            return 1;
        case Z_GGUF_UINT16:
        case Z_GGUF_INT16:
            return 2;
        case Z_GGUF_UINT32:
        case Z_GGUF_INT32:
        case Z_GGUF_FLOAT32:
            return 4;
        case Z_GGUF_UINT64:
        case Z_GGUF_INT64:
        case Z_GGUF_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

static void value_clear(ZGgufValue *v) {
    if (v->type == Z_GGUF_STRING) {
        free(v->value.str);
    } else if (v->type == Z_GGUF_ARRAY) {
        if (v->value.array.strings) {
            for (uint64_t i = 0; i < v->value.array.count; ++i) {
                free(v->value.array.strings[i]);
            }
        }
        free(v->value.array.strings);
        free(v->value.array.data);
    }
    memset(v, 0, sizeof(*v));
}

static bool read_scalar(Reader *r, ZGgufMetaType type, ZGgufValue *out,
                        char *err, size_t err_size) {
    memset(out, 0, sizeof(*out));
    out->type = type;
    switch (type) {
        case Z_GGUF_UINT8:   out->value.u8 = read_u8(r); break;
        case Z_GGUF_INT8:    out->value.i8 = read_i8(r); break;
        case Z_GGUF_UINT16:  out->value.u16 = read_u16(r); break;
        case Z_GGUF_INT16:   out->value.i16 = read_i16(r); break;
        case Z_GGUF_UINT32:  out->value.u32 = read_u32(r); break;
        case Z_GGUF_INT32:   out->value.i32 = read_i32(r); break;
        case Z_GGUF_FLOAT32: out->value.f32 = read_f32(r); break;
        case Z_GGUF_BOOL:    out->value.boolean = read_u8(r) != 0; break;
        case Z_GGUF_STRING:
            out->value.str = read_string(r, err, err_size);
            return out->value.str != NULL;
        case Z_GGUF_UINT64:  out->value.u64 = read_u64(r); break;
        case Z_GGUF_INT64:   out->value.i64 = read_i64(r); break;
        case Z_GGUF_FLOAT64: out->value.f64 = read_f64(r); break;
        case Z_GGUF_ARRAY:
            snprintf(err, err_size, "nested GGUF arrays are not supported by Zephei");
            return false;
        default:
            snprintf(err, err_size, "unknown GGUF metadata type %u", (unsigned)type);
            return false;
    }
    return true;
}

static bool read_array(Reader *r, ZGgufMetaType elem_type, ZGgufArray *out,
                       char *err, size_t err_size) {
    memset(out, 0, sizeof(*out));
    out->elem_type = elem_type;
    out->count = read_u64(r);

    size_t elem_size = scalar_type_size(elem_type);
    if (elem_size == 0 && elem_type != Z_GGUF_STRING) {
        snprintf(err, err_size, "unsupported GGUF array element type %u", (unsigned)elem_type);
        return false;
    }
    if (out->count > SIZE_MAX / (elem_type == Z_GGUF_STRING ? sizeof(char *) : elem_size)) {
        snprintf(err, err_size, "GGUF array is too large");
        return false;
    }
    if (!reader_has(r, (size_t)out->count * (elem_type == Z_GGUF_STRING ? 0u : elem_size))) {
        /* String arrays are checked element-by-element below. */
        if (elem_type != Z_GGUF_STRING) {
            snprintf(err, err_size, "GGUF array extends past end of file");
            return false;
        }
    }

    if (elem_type == Z_GGUF_STRING) {
        out->strings = (char **)calloc((size_t)out->count, sizeof(char *));
        if (!out->strings) {
            snprintf(err, err_size, "out of memory reading string array");
            return false;
        }
        for (uint64_t i = 0; i < out->count; ++i) {
            out->strings[i] = read_string(r, err, err_size);
            if (!out->strings[i]) return false;
        }
        return true;
    }

    if (out->count == 0) return true;
    out->data = malloc((size_t)out->count * elem_size);
    if (!out->data) {
        snprintf(err, err_size, "out of memory reading array");
        return false;
    }

    uint8_t *dst = (uint8_t *)out->data;
    for (uint64_t i = 0; i < out->count; ++i) {
        ZGgufValue scalar;
        if (!read_scalar(r, elem_type, &scalar, err, err_size)) return false;
        switch (elem_type) {
            case Z_GGUF_UINT8:
            case Z_GGUF_BOOL: ((uint8_t *)out->data)[i] = scalar.value.u8; break;
            case Z_GGUF_INT8:  ((int8_t *)out->data)[i] = scalar.value.i8; break;
            case Z_GGUF_UINT16: ((uint16_t *)out->data)[i] = scalar.value.u16; break;
            case Z_GGUF_INT16:  ((int16_t *)out->data)[i] = scalar.value.i16; break;
            case Z_GGUF_UINT32: ((uint32_t *)out->data)[i] = scalar.value.u32; break;
            case Z_GGUF_INT32:  ((int32_t *)out->data)[i] = scalar.value.i32; break;
            case Z_GGUF_FLOAT32: ((float *)out->data)[i] = scalar.value.f32; break;
            case Z_GGUF_UINT64: ((uint64_t *)out->data)[i] = scalar.value.u64; break;
            case Z_GGUF_INT64:  ((int64_t *)out->data)[i] = scalar.value.i64; break;
            case Z_GGUF_FLOAT64: ((double *)out->data)[i] = scalar.value.f64; break;
            default: break;
        }
        dst += elem_size;
    }
    (void)dst;
    return true;
}

static bool read_value(Reader *r, ZGgufValue *out, char *err, size_t err_size) {
    ZGgufMetaType type = (ZGgufMetaType)read_u32(r);
    if (type == Z_GGUF_ARRAY) {
        memset(out, 0, sizeof(*out));
        out->type = Z_GGUF_ARRAY;
        return read_array(r, (ZGgufMetaType)read_u32(r), &out->value.array, err, err_size);
    }
    return read_scalar(r, type, out, err, err_size);
}

static uint64_t align_up_u64(uint64_t x, uint32_t alignment) {
    if (alignment == 0) return x;
    uint64_t rem = x % alignment;
    return rem == 0 ? x : x + (alignment - rem);
}

int gguf_open(const char *path, ZGguf *out, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (!out || !path) {
        if (err && err_size) snprintf(err, err_size, "invalid argument");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err && err_size) snprintf(err, err_size, "open: %s", strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        if (err && err_size) snprintf(err, err_size, "fstat: %s", strerror(errno));
        close(fd);
        return -1;
    }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        if (err && err_size) snprintf(err, err_size, "mmap: %s", strerror(errno));
        close(fd);
        return -1;
    }
#ifdef MADV_HUGEPAGE
    madvise(map, (size_t)st.st_size, MADV_HUGEPAGE);
#endif
#ifdef MADV_WILLNEED
    /* leave as default; random MoE access */
#endif

    Reader r = {(const uint8_t *)map, (const uint8_t *)map + st.st_size};
    uint32_t magic = read_u32(&r);
    if (magic != 0x46554747u) { /* "GGUF" in little-endian byte order. */
        if (err && err_size) snprintf(err, err_size, "not a GGUF file (bad magic)");
        munmap(map, (size_t)st.st_size);
        close(fd);
        return -1;
    }

    out->fd = fd;
    out->map = map;
    out->file_size = (size_t)st.st_size;
    out->version = read_u32(&r);
    out->tensor_count = read_u64(&r);
    out->kv_count = read_u64(&r);
    out->alignment = 32;

    if (out->version < 2 || out->version > 3) {
        if (err && err_size) snprintf(err, err_size, "unsupported GGUF version %u", out->version);
        gguf_close(out);
        return -1;
    }
    if (out->kv_count > SIZE_MAX / sizeof(ZGgufKv) ||
        out->tensor_count > SIZE_MAX / sizeof(ZGgufTensor)) {
        if (err && err_size) snprintf(err, err_size, "GGUF counts are too large");
        gguf_close(out);
        return -1;
    }

    out->kv = (ZGgufKv *)calloc((size_t)out->kv_count, sizeof(ZGgufKv));
    out->tensors = (ZGgufTensor *)calloc((size_t)out->tensor_count, sizeof(ZGgufTensor));
    if ((out->kv_count && !out->kv) || (out->tensor_count && !out->tensors)) {
        if (err && err_size) snprintf(err, err_size, "out of memory allocating GGUF tables");
        gguf_close(out);
        return -1;
    }

    for (uint64_t i = 0; i < out->kv_count; ++i) {
        out->kv[i].key = read_string(&r, err, err_size);
        if (!out->kv[i].key || !read_value(&r, &out->kv[i].value, err, err_size)) {
            if (err && err_size && !err[0]) snprintf(err, err_size, "failed reading metadata");
            gguf_close(out);
            return -1;
        }
    }

    uint32_t alignment;
    if (gguf_get_u32(out, "general.alignment", &alignment) && alignment >= 8) {
        out->alignment = alignment;
    }

    for (uint64_t i = 0; i < out->tensor_count; ++i) {
        ZGgufTensor *t = &out->tensors[i];
        t->name = read_string(&r, err, err_size);
        if (!t->name) {
            if (err && err_size && !err[0]) snprintf(err, err_size, "failed reading tensor name");
            gguf_close(out);
            return -1;
        }
        t->n_dims = read_u32(&r);
        if (t->n_dims > 4) {
            if (err && err_size) snprintf(err, err_size, "tensor %s has %u dimensions", t->name, t->n_dims);
            gguf_close(out);
            return -1;
        }
        for (uint32_t d = 0; d < t->n_dims; ++d) t->dims[d] = read_u64(&r);
        t->type = read_u32(&r);
        t->offset = read_u64(&r);
    }

    uint64_t end_of_headers = (uint64_t)(r.p - (const uint8_t *)map);
    uint64_t data_offset = align_up_u64(end_of_headers, out->alignment);
    if (data_offset > out->file_size) {
        if (err && err_size) snprintf(err, err_size, "GGUF tensor data offset out of bounds");
        gguf_close(out);
        return -1;
    }
    out->data = (uint8_t *)map + data_offset;
    out->data_size = out->file_size - (size_t)data_offset;

    for (uint64_t i = 0; i < out->tensor_count; ++i) {
        const ZGgufTensor *t = &out->tensors[i];
        uint64_t bytes = gguf_tensor_bytes(t);
        if (bytes == 0) {
            if (err && err_size) snprintf(err, err_size, "unsupported/invalid tensor type %u for %s", t->type, t->name);
            gguf_close(out);
            return -1;
        }
        if (t->offset > out->data_size || bytes > out->data_size - t->offset) {
            if (err && err_size) snprintf(err, err_size, "tensor %s extends past end of file", t->name);
            gguf_close(out);
            return -1;
        }
    }

    return 0;
}

void gguf_close(ZGguf *g) {
    if (!g) return;
    if (g->kv) {
        for (uint64_t i = 0; i < g->kv_count; ++i) {
            free(g->kv[i].key);
            value_clear(&g->kv[i].value);
        }
    }
    free(g->kv);
    if (g->tensors) {
        for (uint64_t i = 0; i < g->tensor_count; ++i) free(g->tensors[i].name);
    }
    free(g->tensors);
    if (g->map && g->map != MAP_FAILED) munmap(g->map, g->file_size);
    if (g->fd >= 0) close(g->fd);
    memset(g, 0, sizeof(*g));
}

const ZGgufValue *gguf_get(const ZGguf *g, const char *key) {
    if (!g || !key) return NULL;
    for (uint64_t i = 0; i < g->kv_count; ++i) {
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i].value;
    }
    return NULL;
}

const ZGgufTensor *gguf_tensor(const ZGguf *g, const char *name) {
    if (!g || !name) return NULL;
    for (uint64_t i = 0; i < g->tensor_count; ++i) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

bool gguf_get_u32(const ZGguf *g, const char *key, uint32_t *out) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || !out) return false;
    switch (v->type) {
        case Z_GGUF_UINT32: *out = v->value.u32; return true;
        case Z_GGUF_UINT64:
            if (v->value.u64 > UINT32_MAX) return false;
            *out = (uint32_t)v->value.u64;
            return true;
        case Z_GGUF_BOOL: *out = v->value.boolean ? 1 : 0; return true;
        default: return false;
    }
}

bool gguf_get_u64(const ZGguf *g, const char *key, uint64_t *out) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || !out) return false;
    switch (v->type) {
        case Z_GGUF_UINT32: *out = v->value.u32; return true;
        case Z_GGUF_UINT64: *out = v->value.u64; return true;
        case Z_GGUF_BOOL: *out = v->value.boolean ? 1 : 0; return true;
        default: return false;
    }
}

bool gguf_get_i32(const ZGguf *g, const char *key, int32_t *out) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || !out) return false;
    switch (v->type) {
        case Z_GGUF_INT32: *out = v->value.i32; return true;
        case Z_GGUF_UINT32:
            if (v->value.u32 > INT32_MAX) return false;
            *out = (int32_t)v->value.u32;
            return true;
        default: return false;
    }
}

bool gguf_get_f32(const ZGguf *g, const char *key, float *out) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || !out) return false;
    if (v->type == Z_GGUF_FLOAT32) { *out = v->value.f32; return true; }
    if (v->type == Z_GGUF_FLOAT64) { *out = (float)v->value.f64; return true; }
    return false;
}

bool gguf_get_bool(const ZGguf *g, const char *key, bool *out) {
    const ZGgufValue *v = gguf_get(g, key);
    if (!v || !out) return false;
    switch (v->type) {
        case Z_GGUF_BOOL: *out = v->value.boolean; return true;
        case Z_GGUF_UINT8: *out = v->value.u8 != 0; return true;
        case Z_GGUF_UINT32: *out = v->value.u32 != 0; return true;
        default: return false;
    }
}

const char *gguf_get_string(const ZGguf *g, const char *key) {
    const ZGgufValue *v = gguf_get(g, key);
    return (v && v->type == Z_GGUF_STRING) ? v->value.str : NULL;
}

const char *gguf_type_name(uint32_t type) {
    switch (type) {
        case Z_TYPE_F32: return "F32";
        case Z_TYPE_F16: return "F16";
        case Z_TYPE_Q4_0: return "Q4_0";
        case Z_TYPE_Q4_1: return "Q4_1";
        case Z_TYPE_Q5_0: return "Q5_0";
        case Z_TYPE_Q5_1: return "Q5_1";
        case Z_TYPE_Q8_0: return "Q8_0";
        case Z_TYPE_Q8_1: return "Q8_1";
        case Z_TYPE_Q2_K: return "Q2_K";
        case Z_TYPE_Q3_K: return "Q3_K";
        case Z_TYPE_Q4_K: return "Q4_K";
        case Z_TYPE_Q5_K: return "Q5_K";
        case Z_TYPE_Q6_K: return "Q6_K";
        case Z_TYPE_Q8_K: return "Q8_K";
        case Z_TYPE_IQ2_XXS: return "IQ2_XXS";
        case Z_TYPE_IQ2_XS: return "IQ2_XS";
        case Z_TYPE_IQ3_XXS: return "IQ3_XXS";
        case Z_TYPE_IQ1_S: return "IQ1_S";
        case Z_TYPE_IQ4_NL: return "IQ4_NL";
        case Z_TYPE_IQ3_S: return "IQ3_S";
        case Z_TYPE_IQ2_S: return "IQ2_S";
        case Z_TYPE_IQ4_XS: return "IQ4_XS";
        case Z_TYPE_I8: return "I8";
        case Z_TYPE_I16: return "I16";
        case Z_TYPE_I32: return "I32";
        case Z_TYPE_I64: return "I64";
        case Z_TYPE_F64: return "F64";
        case Z_TYPE_IQ1_M: return "IQ1_M";
        case Z_TYPE_BF16: return "BF16";
        case Z_TYPE_TQ1_0: return "TQ1_0";
        case Z_TYPE_TQ2_0: return "TQ2_0";
        case Z_TYPE_MXFP4: return "MXFP4";
        case Z_TYPE_NVFP4: return "NVFP4";
        case Z_TYPE_Q1_0: return "Q1_0";
        case Z_TYPE_Q2_0: return "Q2_0";
        case Z_TYPE_F8_E4M3: return "F8_E4M3";
        default: return "UNKNOWN";
    }
}

int gguf_type_block_elements(uint32_t type) {
    switch (type) {
        case Z_TYPE_F32: case Z_TYPE_F16: case Z_TYPE_BF16:
        case Z_TYPE_I8: case Z_TYPE_I16: case Z_TYPE_I32: case Z_TYPE_I64:
        case Z_TYPE_F64: case Z_TYPE_F8_E4M3:
            return 1;
        case Z_TYPE_Q4_0: case Z_TYPE_Q4_1: case Z_TYPE_Q5_0: case Z_TYPE_Q5_1:
        case Z_TYPE_Q8_0: case Z_TYPE_Q8_1: case Z_TYPE_IQ4_NL:
        case Z_TYPE_MXFP4:
            return 32;
        case Z_TYPE_Q2_K: case Z_TYPE_Q3_K: case Z_TYPE_Q4_K: case Z_TYPE_Q5_K:
        case Z_TYPE_Q6_K: case Z_TYPE_Q8_K: case Z_TYPE_IQ2_XXS: case Z_TYPE_IQ2_XS:
        case Z_TYPE_IQ3_XXS: case Z_TYPE_IQ1_S: case Z_TYPE_IQ3_S: case Z_TYPE_IQ2_S:
        case Z_TYPE_IQ4_XS: case Z_TYPE_IQ1_M: case Z_TYPE_TQ1_0: case Z_TYPE_TQ2_0:
        case Z_TYPE_NVFP4: case Z_TYPE_Q1_0: case Z_TYPE_Q2_0:
            return 256;
        default:
            return 0;
    }
}

size_t gguf_type_block_bytes(uint32_t type) {
    switch (type) {
        case Z_TYPE_F32: case Z_TYPE_I32: return 4;
        case Z_TYPE_F16: case Z_TYPE_BF16: case Z_TYPE_I16: return 2;
        case Z_TYPE_I8: case Z_TYPE_F8_E4M3: return 1;
        case Z_TYPE_I64: case Z_TYPE_F64: return 8;
        case Z_TYPE_Q4_0: return 18;
        case Z_TYPE_Q4_1: return 20;
        case Z_TYPE_Q5_0: return 22;
        case Z_TYPE_Q5_1: return 24;
        case Z_TYPE_Q8_0: return 34;
        case Z_TYPE_Q8_1: return 40;
        case Z_TYPE_Q2_K: return 84;
        case Z_TYPE_Q3_K: return 110;
        case Z_TYPE_Q4_K: return 144;
        case Z_TYPE_Q5_K: return 176;
        case Z_TYPE_Q6_K: return 210;
        case Z_TYPE_Q8_K: return 292;
        case Z_TYPE_IQ2_XXS: return 66;
        case Z_TYPE_IQ2_XS: return 74;
        case Z_TYPE_IQ3_XXS: return 98;
        case Z_TYPE_IQ1_S: return 50;
        case Z_TYPE_IQ4_NL: return 18;
        case Z_TYPE_IQ3_S: return 110;
        case Z_TYPE_IQ2_S: return 82;
        case Z_TYPE_IQ4_XS: return 136;
        case Z_TYPE_IQ1_M: return 56;
        case Z_TYPE_TQ1_0: return 57;
        case Z_TYPE_TQ2_0: return 66;
        case Z_TYPE_MXFP4: return 16;
        case Z_TYPE_NVFP4: return 80;
        case Z_TYPE_Q1_0: return 32;
        case Z_TYPE_Q2_0: return 64;
        default: return 0;
    }
}

uint64_t gguf_tensor_elements(const ZGgufTensor *t) {
    if (!t) return 0;
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; ++i) {
        if (t->dims[i] && n > UINT64_MAX / t->dims[i]) return 0;
        n *= t->dims[i];
    }
    return n;
}

uint64_t gguf_tensor_bytes(const ZGgufTensor *t) {
    if (!t) return 0;
    int block = gguf_type_block_elements(t->type);
    size_t block_bytes = gguf_type_block_bytes(t->type);
    if (block <= 0 || block_bytes == 0) return 0;
    uint64_t elements = gguf_tensor_elements(t);
    if (elements == 0 || elements % (uint64_t)block != 0) return 0;
    uint64_t blocks = elements / (uint64_t)block;
    if (blocks > UINT64_MAX / block_bytes) return 0;
    return blocks * block_bytes;
}

void *gguf_tensor_data(const ZGguf *g, const ZGgufTensor *t) {
    if (!g || !t || t->offset > g->data_size) return NULL;
    return g->data + t->offset;
}

static void print_value(const ZGgufValue *v) {
    switch (v->type) {
        case Z_GGUF_UINT8: printf("%u", v->value.u8); break;
        case Z_GGUF_INT8: printf("%d", v->value.i8); break;
        case Z_GGUF_UINT16: printf("%u", v->value.u16); break;
        case Z_GGUF_INT16: printf("%d", v->value.i16); break;
        case Z_GGUF_UINT32: printf("%" PRIu32, v->value.u32); break;
        case Z_GGUF_INT32: printf("%" PRId32, v->value.i32); break;
        case Z_GGUF_FLOAT32: printf("%g", v->value.f32); break;
        case Z_GGUF_BOOL: printf("%s", v->value.boolean ? "true" : "false"); break;
        case Z_GGUF_STRING: printf("\"%s\"", v->value.str); break;
        case Z_GGUF_UINT64: printf("%" PRIu64, v->value.u64); break;
        case Z_GGUF_INT64: printf("%" PRId64, v->value.i64); break;
        case Z_GGUF_FLOAT64: printf("%g", v->value.f64); break;
        case Z_GGUF_ARRAY: {
            const ZGgufArray *a = &v->value.array;
            printf("array<%u>[%" PRIu64 "] = [", (unsigned)a->elem_type, a->count);
            uint64_t shown = a->count < 4 ? a->count : 4;
            for (uint64_t i = 0; i < shown; ++i) {
                if (i) printf(", ");
                if (a->elem_type == Z_GGUF_STRING) {
                    printf("\"%s\"", a->strings[i] ? a->strings[i] : "(null)");
                } else if (a->data) {
                    switch (a->elem_type) {
                        case Z_GGUF_UINT32: printf("%" PRIu32, ((uint32_t *)a->data)[i]); break;
                        case Z_GGUF_INT32: printf("%" PRId32, ((int32_t *)a->data)[i]); break;
                        case Z_GGUF_FLOAT32: printf("%g", ((float *)a->data)[i]); break;
                        case Z_GGUF_UINT64: printf("%" PRIu64, ((uint64_t *)a->data)[i]); break;
                        case Z_GGUF_INT64: printf("%" PRId64, ((int64_t *)a->data)[i]); break;
                        case Z_GGUF_FLOAT64: printf("%g", ((double *)a->data)[i]); break;
                        default: printf("?"); break;
                    }
                }
            }
            if (a->count > shown) printf(", ...");
            printf("]");
            break;
        }
        default: printf("(unknown)"); break;
    }
}

void gguf_print_summary(const ZGguf *g) {
    if (!g) return;
    printf("GGUF version: %u\n", g->version);
    printf("Tensors: %" PRIu64 ", metadata: %" PRIu64 ", alignment: %u\n",
           g->tensor_count, g->kv_count, g->alignment);
    printf("File size: %zu bytes, tensor data: %zu bytes\n", g->file_size, g->data_size);

    uint64_t total_bytes = 0;
    uint64_t bytes_by_type[64] = {0};
    for (uint64_t i = 0; i < g->tensor_count; ++i) {
        uint64_t b = gguf_tensor_bytes(&g->tensors[i]);
        total_bytes += b;
        if (g->tensors[i].type < 64) bytes_by_type[g->tensors[i].type] += b;
    }
    printf("Mapped tensor bytes: %" PRIu64 " (%.2f GiB)\n",
           total_bytes, (double)total_bytes / (1024.0 * 1024.0 * 1024.0));

    printf("\nMetadata:\n");
    for (uint64_t i = 0; i < g->kv_count; ++i) {
        printf("  %s = ", g->kv[i].key);
        print_value(&g->kv[i].value);
        printf("\n");
    }

    printf("\nTensor bytes by type:\n");
    for (size_t i = 0; i < 64; ++i) {
        if (bytes_by_type[i]) {
            printf("  %-8s %20" PRIu64 " (%.2f GiB)\n", gguf_type_name((uint32_t)i),
                   bytes_by_type[i], (double)bytes_by_type[i] / (1024.0 * 1024.0 * 1024.0));
        }
    }
}
