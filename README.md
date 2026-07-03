# nanollm

From-scratch Llama-style LLM inference engine in modern C++17.
No external ML or math libraries at runtime — tensors, ops, attention, KV cache, tokenizer, model I/O, sampling, and decode are implemented in-tree.

## Status

- Phase 0: tensor core + numeric ops
- Phase 1: KV cache, GQA attention, SwiGLU, token decode
- Phase 2: `.nanollm` weights I/O, tokenizer, sampler, `generate`, CLI
- Phase 3: small real checkpoints (default: Karpathy `stories15M`), SentencePiece `▁` + score BPE, export tools

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## CLI

```bash
# synthetic smoke model
./build/nanollm write-synthetic --model-out tiny.nanollm --tokenizer-out tiny.nllmtok
./build/nanollm generate --model tiny.nanollm --tokenizer tiny.nllmtok \
  --prompt "hello you" --max-tokens 16 --temperature 0
```

## Small real model (recommended for Phase 3)

We intentionally target **tiny Llama-2-arch checkpoints** first (tens of MB), not 1B+ models:

| Checkpoint | Approx size | Notes |
|------------|-------------|--------|
| `stories15M` | ~60MB | default bring-up |
| `stories42M` | ~160MB | `MODEL_NAME=stories42M tools/fetch_tiny_model.sh ...` |
| `stories110M` | ~420MB | still CPU-friendly |

```bash
# 1) download llama2.c weights + tokenizer
./tools/fetch_tiny_model.sh models/tiny

# 2) export to nanollm formats (needs numpy; torch optional)
pip install -r tools/requirements-export.txt
python3 tools/export_checkpoint.py \
  --llama2c models/tiny/stories15M.bin \
  --tokenizer-bin models/tiny/tokenizer.bin \
  --model-out models/tiny/stories15M.nanollm \
  --tokenizer-out models/tiny/stories15M.nllmtok

# 3) run
./build/nanollm generate \
  --model models/tiny/stories15M.nanollm \
  --tokenizer models/tiny/stories15M.nllmtok \
  --prompt "Once upon a time" --max-tokens 64 --temperature 0.8
```

Optional HF export (larger installs):

```bash
python3 tools/export_checkpoint.py --hf <model_id> \
  --model-out model.nanollm --tokenizer-out model.nllmtok
```

## Notes

- Weight matrices use `[in_features, out_features]` (`x @ W`). Export tools transpose from llama2.c/HF `[out, in]`.
- Decode requires `pos == cache.seq_len()`.
- Tokenizer supports GPT-2 `Ġ` merge-rank BPE, SentencePiece `▁` score BPE, and llama2.c literal ` ` space pieces with score BPE.
- Models with `add_dummy_prefix` decode with a leading space (llama2.c behavior).

## License

TBD
