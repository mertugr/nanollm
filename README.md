# nanollm

From-scratch Llama-style LLM inference engine in modern C++17.
No external ML or math libraries — tensors, ops, attention, KV cache, tokenizer, model I/O, sampling, and decode are implemented in-tree.

## Status

- Phase 0: tensor core + numeric ops
- Phase 1: KV cache, GQA attention, SwiGLU, token decode
- Phase 2: `.nanollm` weights I/O, BPE tokenizer, sampler, `generate`, CLI

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## CLI

```bash
# write a tiny synthetic checkpoint + tokenizer
./build/nanollm write-synthetic --model-out tiny.nanollm --tokenizer-out tiny.nllmtok

# greedy generate
./build/nanollm generate --model tiny.nanollm --tokenizer tiny.nllmtok \
  --prompt "hello you" --max-tokens 16 --temperature 0
```

## Notes

- Weight matrices use `[in_features, out_features]` (`x @ W`).
- Decode requires `pos == cache.seq_len()`.
- Tokenizer is GPT-2-style BPE: ASCII spaces map to atomic `Ġ` markers and are restored on decode; other bytes use `<0xHH>` fallback.

## License

TBD
