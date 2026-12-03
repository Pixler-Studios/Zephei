# Zephei

A C inference engine specialized for running the **Qwen3.6-35B-A3B MTP** model as fast as possible on the target machine, with **no loss in output quality** relative to the source GGUF.

## Target

- Model: `Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf` (35B total / 3B active MoE)
- Hardware target: Intel Core i5-14500T, 14 cores / 20 threads, AVX2 + FMA, no AVX-512
- Memory: 30 GiB RAM; model is memory-mapped from `/mnt/storage`
- Goal: maximize single-stream decode tokens/sec while preserving exact model behavior

## Non-goals

- No GPU requirement.
- No requantization, distillation, pruning, or approximate math that changes token output.
- No model files in this repository. The GGUF stays at `/mnt/storage` and is ignored by git.
- No pushing to GitHub. Commits may be created locally; pushing is done manually by the owner.

## Design principles

1. **Correctness first**: same architecture, routing, normalization, sampling, and MTP verification as the reference implementation.
2. **Memory-bandwidth aware**: quantized weights are streamed through small AVX2 dequant/GEMV kernels; hot tensors are kept resident where possible.
3. **CPU-specific**: thread counts, cache blocking, and scheduling are tuned for the 14P-core/6E-core hybrid layout and AVX2/FMA.
4. **Measured**: every optimization must be validated with deterministic output checks and tokens/sec benchmarks.

## Build

```sh
make -j
# or
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## Status

Initial scaffolding and GGUF metadata reader. Model-specific architecture support and benchmarks are being added.
