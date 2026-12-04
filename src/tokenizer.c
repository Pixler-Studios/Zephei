#define _POSIX_C_SOURCE 200809L
#include "tokenizer.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdbool.h>

static char *z_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static int cmp_entry(const void *a, const void *b) {
    const ZTokEntry *ea = (const ZTokEntry *)a;
    const ZTokEntry *eb = (const ZTokEntry *)b;
    return strcmp(ea->s, eb->s);
}

static int lookup_token(const ZTokenizer *t, const char *s, size_t len) {
    /* binary search on null-terminated strings; create temp */
    char tmp[512];
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, s, len);
    tmp[len] = 0;
    size_t lo = 0, hi = t->lookup_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = strcmp(t->lookup[mid].s, tmp);
        if (c == 0) return t->lookup[mid].id;
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -1;
}

int z_tokenizer_load(const ZGguf *g, ZTokenizer *t, char *err, size_t err_size) {
    memset(t, 0, sizeof(*t));
    t->bos_id = t->eos_id = t->pad_id = -1;
    const ZGgufValue *tokens = gguf_get(g, "tokenizer.ggml.tokens");
    if (!tokens || tokens->type != Z_GGUF_ARRAY || tokens->value.array.elem_type != Z_GGUF_STRING) {
        snprintf(err, err_size, "missing tokenizer.ggml.tokens");
        return -1;
    }
    t->n_vocab = (uint32_t)tokens->value.array.count;
    t->tokens = (char **)calloc(t->n_vocab, sizeof(char *));
    t->lookup = (ZTokEntry *)calloc(t->n_vocab, sizeof(ZTokEntry));
    if (!t->tokens || !t->lookup) { snprintf(err, err_size, "oom tokenizer"); return -1; }
    for (uint32_t i = 0; i < t->n_vocab; ++i) {
        const char *s = tokens->value.array.strings[i] ? tokens->value.array.strings[i] : "";
        t->tokens[i] = z_strdup(s);
        t->lookup[i].s = t->tokens[i];
        t->lookup[i].id = (int)i;
    }
    t->lookup_n = t->n_vocab;
    qsort(t->lookup, t->lookup_n, sizeof(ZTokEntry), cmp_entry);

    const ZGgufValue *merges = gguf_get(g, "tokenizer.ggml.merges");
    if (merges && merges->type == Z_GGUF_ARRAY && merges->value.array.elem_type == Z_GGUF_STRING) {
        t->n_merges = (uint32_t)merges->value.array.count;
        t->merges = (char **)calloc(t->n_merges, sizeof(char *));
        if (!t->merges) { snprintf(err, err_size, "oom merges"); return -1; }
        for (uint32_t i = 0; i < t->n_merges; ++i) {
            t->merges[i] = z_strdup(merges->value.array.strings[i] ? merges->value.array.strings[i] : "");
        }
    }

    uint32_t v;
    if (gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &v)) t->bos_id = (int32_t)v;
    if (gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &v)) t->eos_id = (int32_t)v;
    if (gguf_get_u32(g, "tokenizer.ggml.padding_token_id", &v)) t->pad_id = (int32_t)v;
    bool add_bos = false;
    if (gguf_get_bool(g, "tokenizer.ggml.add_bos_token", &add_bos)) t->add_bos = add_bos;
    return 0;
}

void z_tokenizer_free(ZTokenizer *t) {
    if (!t) return;
    if (t->tokens) for (uint32_t i = 0; i < t->n_vocab; ++i) free(t->tokens[i]);
    free(t->tokens);
    if (t->merges) for (uint32_t i = 0; i < t->n_merges; ++i) free(t->merges[i]);
    free(t->merges);
    free(t->lookup);
    free(t->scores);
    free(t->types);
    memset(t, 0, sizeof(*t));
}

/* GPT-2 byte-to-unicode mapping. */
static void build_byte_encoder(uint32_t *out) {
    /* out[byte] = unicode codepoint used in GPT2 tokenizer */
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        out[b] = ok ? (uint32_t)b : (uint32_t)(256 + n++);
    }
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp <= 0x7F) { out[0] = (char)cp; return 1; }
    if (cp <= 0x7FF) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp <= 0xFFFF) { out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[2] = (char)(0x80 | (cp & 0x3F)); return 3; }
    out[0] = (char)(0xF0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); out[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[3] = (char)(0x80 | (cp & 0x3F)); return 4;
}

typedef struct { char *data; size_t len; } Piece;

/* Very simple BPE using merge ranks. For bootstrap correctness, we use a linear merge search.
   This is slow but correct for small inputs; optimize later. */
static int find_merge_rank(const ZTokenizer *t, const char *left, size_t llen, const char *right, size_t rlen) {
    /* merge format "A B" where space separates pieces */
    char buf[1024];
    if (llen + 1 + rlen >= sizeof(buf)) return -1;
    memcpy(buf, left, llen); buf[llen] = ' '; memcpy(buf + llen + 1, right, rlen); buf[llen + 1 + rlen] = 0;
    for (uint32_t i = 0; i < t->n_merges; ++i) {
        if (strcmp(t->merges[i], buf) == 0) return (int)i;
    }
    return -1;
}

static int bpe_encode_piece(const ZTokenizer *t, const char *piece, size_t piece_len, int32_t *out, int max_out) {
    if (piece_len == 0) return 0;
    /* start as UTF-8 bytes mapped to GPT2 unicode chars */
    uint32_t byte_enc[256];
    build_byte_encoder(byte_enc);
    /* split into symbols - one per UTF-8 char of the GPT2-mapped text */
    size_t cap = piece_len * 2 + 8;
    Piece *syms = (Piece *)malloc(cap * sizeof(Piece));
    if (!syms) return 0;
    size_t nsyms = 0;
    for (size_t i = 0; i < piece_len; ++i) {
        uint32_t cp = byte_enc[(unsigned char)piece[i]];
        char enc[8];
        int el = utf8_encode(cp, enc);
        syms[nsyms].data = (char *)malloc((size_t)el);
        memcpy(syms[nsyms].data, enc, (size_t)el);
        syms[nsyms].len = (size_t)el;
        nsyms++;
    }

    while (nsyms > 1) {
        int best_rank = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < nsyms; ++i) {
            int r = find_merge_rank(t, syms[i].data, syms[i].len, syms[i+1].data, syms[i+1].len);
            if (r >= 0 && (best_rank < 0 || r < best_rank)) { best_rank = r; best_i = i; }
        }
        if (best_rank < 0) break;
        /* merge best_i and best_i+1 */
        Piece merged;
        merged.len = syms[best_i].len + syms[best_i+1].len;
        merged.data = (char *)malloc(merged.len);
        memcpy(merged.data, syms[best_i].data, syms[best_i].len);
        memcpy(merged.data + syms[best_i].len, syms[best_i+1].data, syms[best_i+1].len);
        free(syms[best_i].data); free(syms[best_i+1].data);
        syms[best_i] = merged;
        for (size_t j = best_i + 1; j + 1 < nsyms; ++j) syms[j] = syms[j+1];
        nsyms--;
    }

    int nout = 0;
    for (size_t i = 0; i < nsyms && nout < max_out; ++i) {
        int id = lookup_token(t, syms[i].data, syms[i].len);
        if (id >= 0) out[nout++] = id;
        else {
            /* byte fallback: encode individual bytes */
            /* syms[i] is GPT2-mapped text; try to find each byte token */
            /* fallback: unknown */
        }
        free(syms[i].data);
    }
    free(syms);
    return nout;
}

/* Minimal pre-tokenizer: split on whitespace boundaries roughly like GPT2, preserving spaces.
   Not fully Qwen35-accurate; good enough for bootstrap. Replace with exact regex later. */
int z_tokenize(const ZTokenizer *t, const char *text, int32_t *out, int max_out, bool add_special) {
    int n = 0;
    if (add_special && t->add_bos && t->bos_id >= 0 && n < max_out) out[n++] = t->bos_id;
    if (!text || !*text) return n;

    const char *p = text;
    while (*p && n < max_out) {
        /* try special token match: <|...|> or <...> patterns */
        if (*p == '<') {
            const char *q = p + 1;
            while (*q && *q != '>' && (q - p) < 64) q++;
            if (*q == '>') {
                size_t slen = (size_t)(q + 1 - p);
                int sid = lookup_token(t, p, slen);
                if (sid >= 0) { out[n++] = sid; p = q + 1; continue; }
            }
        }
        const char *start = p;
        /* One coarse piece: consume leading spaces as part of next token or as own piece */
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
            while (*p == ' ' && *(p+1) == ' ') p++; /* keep spaces grouped but not infinitely */
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
                /* emit whitespace run as its own piece if followed by whitespace/control */
                if ((*p == '\n') || (*p == '\r')) { p++; break; }
                p++;
                break;
            }
            /* attach following word */
            if (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && *p != '<') {
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && *p != '<') p++;
            }
        } else {
            while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && *p != '<') p++;
        }
        size_t len = (size_t)(p - start);
        if (len == 0) { /* avoid infinite loop */ p++; continue; }
        n += bpe_encode_piece(t, start, len, out + n, max_out - n);
    }
    return n;
}

static uint32_t bpe_cp_to_byte(uint32_t cp, int *ok) {
    /* GPT-2 bytes_to_unicode reverse: unicode codepoint -> byte */
    *ok = 1;
    if (cp >= 33 && cp <= 126) return cp;
    if (cp >= 161 && cp <= 172) return cp;
    if (cp >= 174 && cp <= 255) return cp;
    /* mapped range starts at 256 */
    if (cp >= 256 && cp <= 288) {
        /* 256->0(0),257->1..280->32? build explicitly */
    }
    /* explicit table for the 68 mapped codepoints */
    static const uint16_t map_cp[] = {
        256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323
    };
    static const unsigned char map_b[] = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,173
    };
    for (int i = 0; i < 68; ++i) if (map_cp[i] == (uint16_t)cp) return map_b[i];
    *ok = 0;
    return 0;
}

static uint32_t utf8_next(const char **p) {
    const unsigned char *s = (const unsigned char *)*p;
    if (*s == 0) return 0;
    uint32_t cp = 0; int n = 0;
    if (s[0] < 0x80) { cp = s[0]; n = 1; }
    else if ((s[0] & 0xE0) == 0xC0) { cp = s[0] & 0x1F; n = 2; }
    else if ((s[0] & 0xF0) == 0xE0) { cp = s[0] & 0x0F; n = 3; }
    else if ((s[0] & 0xF8) == 0xF0) { cp = s[0] & 0x07; n = 4; }
    else { *p += 1; return 0xFFFD; }
    for (int i = 1; i < n; ++i) {
        if ((s[i] & 0xC0) != 0x80) { *p += 1; return 0xFFFD; }
        cp = (cp << 6) | (s[i] & 0x3F);
    }
    *p += n;
    return cp;
}

char *z_token_to_piece(const ZTokenizer *t, int32_t id) {
    if (!t || id < 0 || (uint32_t)id >= t->n_vocab) return z_strdup("");
    const char *s = t->tokens[id];
    /* decode GPT-2 byte BPE to UTF-8 bytes */
    size_t len = strlen(s);
    char *out = (char *)malloc(len * 4 + 1);
    if (!out) return z_strdup(s);
    size_t o = 0;
    const char *p = s;
    while (*p) {
        const char *prev = p;
        uint32_t cp = utf8_next(&p);
        if (cp == 0) break;
        int ok = 0;
        uint32_t b = bpe_cp_to_byte(cp, &ok);
        if (ok) {
            out[o++] = (char)(unsigned char)b;
        } else {
            /* passthrough original UTF-8 bytes */
            size_t n = (size_t)(p - prev);
            memcpy(out + o, prev, n);
            o += n;
        }
    }
    out[o] = 0;
    return out;
}
