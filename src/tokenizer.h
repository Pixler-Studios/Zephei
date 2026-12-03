#ifndef ZEPHEI_TOKENIZER_H
#define ZEPHEI_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { char *s; int id; } ZTokEntry;

typedef struct {
    char **tokens;      /* vocab strings, indexed by token id */
    float *scores;      /* optional */
    int32_t *types;
    uint32_t n_vocab;
    /* merge rank: store as hash map from pair string "a\0b" - simple linear for now; build proper map */
    char **merges;
    uint32_t n_merges;
    /* lookup token->id */
    ZTokEntry *lookup;
    size_t lookup_n;
    int32_t bos_id, eos_id, pad_id;
    bool add_bos;
} ZTokenizer;

int z_tokenizer_load(const ZGguf *g, ZTokenizer *t, char *err, size_t err_size);
void z_tokenizer_free(ZTokenizer *t);
int z_tokenize(const ZTokenizer *t, const char *text, int32_t *out, int max_out, bool add_special);
char *z_token_to_piece(const ZTokenizer *t, int32_t id);

#ifdef __cplusplus
}
#endif
#endif
