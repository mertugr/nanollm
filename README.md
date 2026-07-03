# nanollm

From-scratch Llama-style LLM inference engine in modern C++17.
No external ML or math libraries — tensors, matmul, norms, attention, KV cache, and decode logic are implemented in-tree.

## Status

- Phase 0: tensor core + numeric ops + unit tests
- Phase 1: KV cache, GQA attention, SwiGLU FFN, transformer block, `LlamaModel::forward_token`

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Layout

- `include/nanollm/` — public headers (`types`, `tensor`, `ops`, `kv_cache`, `weights`, `model`)
- `src/` — implementations
- `tests/` — zero-dependency test harness and numeric proofs

## Notes

- Weight matrices use `[in_features, out_features]` so activations run as row-vector `x @ W`.
- Decode API requires `pos == cache.seq_len()`; `forward_token` commits the cache after all layers.

## License

TBD
