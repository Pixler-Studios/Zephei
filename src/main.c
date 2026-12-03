#include "gguf.h"
#include "qwen35.h"
#include "tokenizer.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s info <model.gguf>                    Print GGUF metadata and tensor summary\n"
            "  %s model <model.gguf>                   Print parsed Qwen3.5 model summary\n"
            "  %s tensor <model.gguf> <name>           Show one tensor's layout\n"
            "  %s tensors <model.gguf> [prefix]        List tensors\n"
            "  %s tokenize <model.gguf> <text>         Tokenize text\n",
            prog, prog, prog, prog, prog);
}

static int cmd_info(const char *path) {
    ZGguf g;
    char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s: %s\n", path, err);
        return 1;
    }
    gguf_print_summary(&g);
    gguf_close(&g);
    return 0;
}

static int cmd_tensors(const char *path, const char *prefix) {
    ZGguf g;
    char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s: %s\n", path, err);
        return 1;
    }
    for (uint64_t i = 0; i < g.tensor_count; ++i) {
        const ZGgufTensor *t = &g.tensors[i];
        if (prefix && strncmp(t->name, prefix, strlen(prefix)) != 0) continue;
        printf("%-72s %-8s ", t->name, gguf_type_name(t->type));
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            printf("%s%" PRIu64, d ? "x" : "", t->dims[d]);
        }
        printf(" bytes=%" PRIu64 "\n", gguf_tensor_bytes(t));
    }
    gguf_close(&g);
    return 0;
}

static int cmd_model(const char *path) {
    ZGguf g;
    char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s: %s\n", path, err);
        return 1;
    }
    ZQwen35Model m;
    if (qwen35_load_from_gguf(&g, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s\n", err);
        gguf_close(&g);
        return 1;
    }
    qwen35_print_model(&m);
    gguf_close(&g);
    return 0;
}

static int cmd_tensor(const char *path, const char *name) {
    ZGguf g;
    char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s: %s\n", path, err);
        return 1;
    }
    const ZGgufTensor *t = gguf_tensor(&g, name);
    if (!t) {
        fprintf(stderr, "zephei: tensor '%s' not found\n", name);
        gguf_close(&g);
        return 1;
    }
    printf("%s: type=%s code=%u dims=", t->name, gguf_type_name(t->type), t->type);
    for (uint32_t i = 0; i < t->n_dims; ++i) {
        printf("%s%" PRIu64, i ? "x" : "", t->dims[i]);
    }
    printf(" elements=%" PRIu64 " bytes=%" PRIu64 " offset=%" PRIu64 "\n",
           gguf_tensor_elements(t), gguf_tensor_bytes(t), t->offset);
    gguf_close(&g);
    return 0;
}

static int cmd_tokenize(const char *path, const char *text) {
    ZGguf g;
    char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: %s: %s\n", path, err);
        return 1;
    }
    ZTokenizer tok;
    if (z_tokenizer_load(&g, &tok, err, sizeof(err)) != 0) {
        fprintf(stderr, "zephei: tokenizer: %s\n", err);
        gguf_close(&g);
        return 1;
    }
    int32_t ids[4096];
    int n = z_tokenize(&tok, text, ids, 4096, false);
    printf("[");
    for (int i = 0; i < n; ++i) {
        printf("%s%d", i ? ", " : "", ids[i]);
    }
    printf("]\n");
    for (int i = 0; i < n; ++i) {
        char *piece = z_token_to_piece(&tok, ids[i]);
        printf("%d\t%s\n", ids[i], piece ? piece : "");
        free(piece);
    }
    z_tokenizer_free(&tok);
    gguf_close(&g);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "info") == 0) return cmd_info(argv[2]);
    if (strcmp(argv[1], "model") == 0) return cmd_model(argv[2]);
    if (strcmp(argv[1], "tensor") == 0 && argc == 4) return cmd_tensor(argv[2], argv[3]);
    if (strcmp(argv[1], "tensors") == 0 && argc >= 3) {
        const char *prefix = argc >= 4 ? argv[3] : NULL;
        return cmd_tensors(argv[2], prefix);
    }
    if (strcmp(argv[1], "tokenize") == 0 && argc == 4) return cmd_tokenize(argv[2], argv[3]);
    usage(argv[0]);
    return 2;
}
