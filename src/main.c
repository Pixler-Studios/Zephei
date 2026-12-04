#define _GNU_SOURCE
#include "gguf.h"
#include "qwen35.h"
#include "tokenizer.h"
#include "engine.h"
#include "matmul.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <sched.h>
#include <unistd.h>

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s info <model.gguf>                    Print GGUF metadata and tensor summary\n"
            "  %s model <model.gguf>                   Print parsed Qwen3.5 model summary\n"
            "  %s tensor <model.gguf> <name>           Show one tensor's layout\n"
            "  %s tensors <model.gguf> [prefix]        List tensors\n"
            "  %s tokenize <model.gguf> <text>         Tokenize text\n"
            "  %s run <model.gguf> --prompt TEXT [--max-tokens N] [--threads N] [--cpu-mask HEX] [--ctx N] [--temp T]\n"
            "  %s bench <model.gguf> [--prompt-tokens N] [--gen-tokens N] [--threads N] [--cpu-mask HEX] [--ctx N]\n",
            prog, prog, prog, prog, prog, prog, prog);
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

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void apply_cpu_mask_hex(const char *hex) {
    if (!hex || !*hex) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    unsigned long long mask = strtoull(hex, NULL, 16);
    int n = (int)sysconf(_SC_NPROCESSORS_CONF);
    for (int i = 0; i < n && i < 64; ++i) {
        if (mask & (1ULL << i)) CPU_SET(i, &set);
    }
    (void)sched_setaffinity(0, sizeof(set), &set);
}

static int cmd_run(const char *path, const char *prompt, int max_tokens, int threads, const char *cpu_mask, int ctx_len, float temp) {
    (void)temp; /* greedy for now */
    if (cpu_mask) apply_cpu_mask_hex(cpu_mask);
    z_set_threads(threads);
    ZGguf g; char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: %s: %s\n", path, err); return 1; }
    ZTokenizer tok;
    if (z_tokenizer_load(&g, &tok, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: tokenizer: %s\n", err); gguf_close(&g); return 1; }
    ZEngine e;
    fprintf(stderr, "loading model...\n");
    double t_load0 = now_ms();
    if (z_engine_init(&e, &g, ctx_len, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: engine: %s\n", err); z_tokenizer_free(&tok); gguf_close(&g); return 1; }
    double t_load1 = now_ms();

    int32_t ids[4096];
    int n_prompt = z_tokenize(&tok, prompt, ids, 4096, false);
    if (n_prompt <= 0) { fprintf(stderr, "zephei: failed to tokenize prompt\n"); z_engine_free(&e); z_tokenizer_free(&tok); gguf_close(&g); return 1; }
    fprintf(stderr, "prompt tokens: %d\n", n_prompt);

    double t_p0 = now_ms();
    int32_t next = 0;
    for (int i = 0; i < n_prompt; ++i) {
        if (z_engine_forward(&e, ids[i], i, NULL) != 0) { fprintf(stderr, "zephei: forward failed at prompt pos %d\n", i); break; }
        if (i == n_prompt - 1) next = z_engine_argmax(e.logits, (int)e.n_vocab);
    }
    double t_p1 = now_ms();

    double t_g0 = now_ms();
    int gen = 0;
    int pos = n_prompt;
    for (int i = 0; i < max_tokens; ++i) {
        if (next == (int32_t)tok.eos_id) break;
        char *piece = z_token_to_piece(&tok, next);
        if (piece) { fputs(piece, stdout); fflush(stdout); free(piece); }
        gen++;
        if (z_engine_forward(&e, next, pos, NULL) != 0) break;
        next = z_engine_argmax(e.logits, (int)e.n_vocab);
        pos++;
        if (pos >= ctx_len) break;
    }
    double t_g1 = now_ms();
    fputc('\n', stdout);

    double prompt_s = (t_p1 - t_p0) / 1000.0;
    double gen_s = (t_g1 - t_g0) / 1000.0;
    fprintf(stderr, "\n---\n");
    fprintf(stderr, "load: %.2f s\n", (t_load1 - t_load0) / 1000.0);
    fprintf(stderr, "prompt: %d tokens in %.3f s (%.2f t/s)\n", n_prompt, prompt_s, prompt_s > 0 ? n_prompt / prompt_s : 0.0);
    fprintf(stderr, "decode: %d tokens in %.3f s (%.2f t/s)\n", gen, gen_s, gen_s > 0 ? gen / gen_s : 0.0);
    fprintf(stderr, "threads: %d cpu_mask: %s ctx: %d\n", threads, cpu_mask ? cpu_mask : "default", ctx_len);

    z_engine_free(&e); z_tokenizer_free(&tok); gguf_close(&g);
    return 0;
}

static int cmd_bench(const char *path, int prompt_tokens, int gen_tokens, int threads, const char *cpu_mask, int ctx_len) {
    if (cpu_mask) apply_cpu_mask_hex(cpu_mask);
    z_set_threads(threads);
    ZGguf g; char err[512];
    if (gguf_open(path, &g, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: %s: %s\n", path, err); return 1; }
    ZTokenizer tok;
    if (z_tokenizer_load(&g, &tok, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: tokenizer: %s\n", err); gguf_close(&g); return 1; }
    ZEngine e;
    fprintf(stderr, "loading model...\n");
    double t_load0 = now_ms();
    if (z_engine_init(&e, &g, ctx_len, err, sizeof(err)) != 0) { fprintf(stderr, "zephei: engine: %s\n", err); z_tokenizer_free(&tok); gguf_close(&g); return 1; }
    double t_load1 = now_ms();

    /* use token 1 as dummy prompt token */
    int32_t tok_id = 1;
    if (prompt_tokens < 1) prompt_tokens = 1;
    double t_p0 = now_ms();
    for (int i = 0; i < prompt_tokens; ++i) {
        if (z_engine_forward(&e, tok_id, i, NULL) != 0) { fprintf(stderr, "forward failed\n"); break; }
    }
    double t_p1 = now_ms();

    double t_g0 = now_ms();
    for (int i = 0; i < gen_tokens; ++i) {
        int pos = prompt_tokens + i;
        if (pos >= ctx_len) break;
        if (z_engine_forward(&e, tok_id, pos, NULL) != 0) { fprintf(stderr, "forward failed\n"); break; }
    }
    double t_g1 = now_ms();

    double prompt_s = (t_p1 - t_p0) / 1000.0;
    double gen_s = (t_g1 - t_g0) / 1000.0;
    printf("model\t%s\n", path);
    printf("load_s\t%.3f\n", (t_load1 - t_load0)/1000.0);
    printf("prompt_tokens\t%d\n", prompt_tokens);
    printf("prompt_s\t%.3f\n", prompt_s);
    printf("prompt_tps\t%.3f\n", prompt_s>0 ? prompt_tokens/prompt_s : 0.0);
    printf("gen_tokens\t%d\n", gen_tokens);
    printf("gen_s\t%.3f\n", gen_s);
    printf("gen_tps\t%.3f\n", gen_s>0 ? gen_tokens/gen_s : 0.0);
    printf("threads\t%d\n", threads);
    printf("cpu_mask\t%s\n", cpu_mask ? cpu_mask : "default");
    printf("ctx\t%d\n", ctx_len);

    z_engine_free(&e); z_tokenizer_free(&tok); gguf_close(&g);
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
    if (strcmp(argv[1], "run") == 0 && argc >= 5) {
        const char *path = argv[2];
        const char *prompt = NULL;
        int max_tokens = 64;
        int threads = 6;
        const char *cpu_mask = "0x555"; /* default P-cores on this machine */
        int ctx_len = 2048;
        float temp = 0.0f;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--prompt") == 0 && i+1 < argc) { prompt = argv[++i]; continue; }
            if (strcmp(argv[i], "--max-tokens") == 0 && i+1 < argc) { max_tokens = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--threads") == 0 && i+1 < argc) { threads = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--cpu-mask") == 0 && i+1 < argc) { cpu_mask = argv[++i]; continue; }
            if (strcmp(argv[i], "--ctx") == 0 && i+1 < argc) { ctx_len = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--temp") == 0 && i+1 < argc) { temp = (float)atof(argv[++i]); continue; }
        }
        if (!prompt) { fprintf(stderr, "zephei: --prompt required\n"); return 2; }
        return cmd_run(path, prompt, max_tokens, threads, cpu_mask, ctx_len, temp);
    }
    if (strcmp(argv[1], "bench") == 0 && argc >= 3) {
        const char *path = argv[2];
        int prompt_tokens = 64;
        int gen_tokens = 32;
        int threads = 6;
        const char *cpu_mask = "0x555";
        int ctx_len = 2048;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--prompt-tokens") == 0 && i+1 < argc) { prompt_tokens = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--gen-tokens") == 0 && i+1 < argc) { gen_tokens = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--threads") == 0 && i+1 < argc) { threads = atoi(argv[++i]); continue; }
            if (strcmp(argv[i], "--cpu-mask") == 0 && i+1 < argc) { cpu_mask = argv[++i]; continue; }
            if (strcmp(argv[i], "--ctx") == 0 && i+1 < argc) { ctx_len = atoi(argv[++i]); continue; }
        }
        return cmd_bench(path, prompt_tokens, gen_tokens, threads, cpu_mask, ctx_len);
    }
    usage(argv[0]);
    return 2;
}
