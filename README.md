# nanollm

**Version:** `0.4.0` · **License:** MIT · **C++17** · pure in-tree runtime (no ML deps)  
**Compatibility:** [COMPATIBILITY.md](COMPATIBILITY.md) (formats, stack consumers)

From-scratch Llama-style LLM inference engine in modern C++17.
No external ML or math libraries at runtime — tensors, ops, attention, KV cache, tokenizer, model I/O, sampling, and decode are implemented in-tree.

**Stack:** used by [nanorag](https://github.com/mertugr/nanorag) (≥ nanollm **0.4.0**) for optional grounded generate; works standalone for CLI/export/parity.

## Status

- Phase 0: tensor core + numeric ops
- Phase 1: KV cache, GQA attention, SwiGLU, token decode
- Phase 2: `.nanollm` weights I/O, tokenizer, sampler, `generate`, CLI
- Phase 3: small real checkpoints (default: Karpathy `stories15M`), SentencePiece `▁` + score BPE, export tools
- Phase 3.1: strong Hugging Face export/parity path, chat families, multi-stop tokens, `encode`/`dump-logits`
- Phase 4 **complete** (+ follow-ons): int8/int4 (+ optional emb quant), NEON GEMV, multi-thread f32 matmul, Qwen2/Mistral/Phi3/Gemma2/Mixtral export, RoPE default/linear/dynamic/YaRN/LongRoPE, interactive chat, CI
- **NEON ops + batch prefill**: f32 GEMM / RoPE / RMSNorm / softmax NEON paths; fused causal GQA attention; multi-token `forward_tokens` prefill; `MultiSeqSession` for multi-sequence serving

## Int8 quantized weights (Phase 4)

Linear weights (`Wq/Wk/Wv/Wo`, FFN, `lm_head`) can be stored as **symmetric int8 with per-output-column scales**.
Token embeddings and RMSNorm weights remain **f32** for accuracy. Activations stay f32; matmul accumulates in f32:

`y[n] = scale[n] * sum_k x[k] * q[k,n]`.

```bash
# from an f32 .nanollm checkpoint
./build/nanollm quantize --model-in model.nanollm --model-out model.int8.nanollm --bits 8
./build/nanollm quantize --model-in model.nanollm --model-out model.int4.nanollm --bits 4 --group-size 32
./build/nanollm quantize --model-in model.nanollm --model-out model.int8e.nanollm --bits 8 --quantize-embeddings
# optional: NANOLLM_NUM_THREADS=4 for multi-thread f32 matmul + multi-seq decode_batch

# run (same CLI as f32)
./build/nanollm generate --model model.int4.nanollm --tokenizer model.nllmtok \
  --prompt "Once upon a time" --max-tokens 64 --temperature 0
```

**int4** uses symmetric group-wise scales along the input dim (`group_size`, default 32), packed two nibbles/byte (`q ∈ [-8,7]`), with per-group scale `max_abs/7` so peaks are representable without clamp bias. Expect coarser error than int8; use int8 when you need near-f32 greedy text on tiny models. Re-quantize after pulling scale-formula fixes.

On `stories15M`, greedy (`--temperature 0`) text matches the f32 baseline for the standard demo prompt.
Format: `.nanollm` **v3** with `weight_format=Int8PerColumn`. Re-export/quantize after pulling.


## Gemma 2 / Mixtral (format v7)

Supported HF architectures (export + **f32 / int8 / int4** runtime):

| Arch | Key differences from Llama | Quant notes |
|------|----------------------------|-------------|
| **Gemma2ForCausalLM** | Gemma RMSNorm `x*(1+w)`; **4 norms/layer**; GeGLU; attn + final softcap; `query_pre_attn_scalar`; sliding window; emb `sqrt(dim)` | Linears int8/int4; **norms stay f32** |
| **MixtralForCausalLM** | Llama-like attn + **sparse MoE** (top-k router, SwiGLU experts) | Expert linears int8/int4; **router stays f32** |

```bash
# after HF export to f32 .nanollm
./build/nanollm quantize --model-in model.nanollm --model-out model.int8.nanollm --bits 8
./build/nanollm quantize --model-in model.nanollm --model-out model.int4.nanollm --bits 4 --group-size 32
```

```bash
# tiny CI models (needs tools/requirements-export.txt)
python3 tools/hf_export.py --hf hf-internal-testing/tiny-random-Gemma2ForCausalLM \
  --model-out models/gemma2-tiny/model.nanollm --tokenizer-out models/gemma2-tiny/model.nllmtok
python3 tools/hf_parity.py --hf hf-internal-testing/tiny-random-Gemma2ForCausalLM \
  --model models/gemma2-tiny/model.nanollm --tokenizer models/gemma2-tiny/model.nllmtok --bin ./build/nanollm

python3 tools/hf_export.py --hf hf-internal-testing/tiny-random-MixtralForCausalLM \
  --model-out models/mixtral-tiny/model.nanollm --tokenizer-out models/mixtral-tiny/model.nllmtok
python3 tools/hf_parity.py --hf hf-internal-testing/tiny-random-MixtralForCausalLM \
  --model models/mixtral-tiny/model.nanollm --tokenizer models/mixtral-tiny/model.nllmtok --bin ./build/nanollm
```

## Qwen2-0.5B-Instruct

Supported architecture: **`Qwen2ForCausalLM`** (with **QKV attention bias**, half-RoPE, GPT-2-style byte BPE tokenizer).

```bash
# export (needs tools/requirements-export.txt)
./tools/export_qwen2_05b.sh models/qwen2-0.5b-instruct

# strict encode + last-token logit parity vs Hugging Face
python3 tools/hf_parity.py --hf Qwen/Qwen2-0.5B-Instruct \
  --model models/qwen2-0.5b-instruct/model.nanollm \
  --tokenizer models/qwen2-0.5b-instruct/model.nllmtok \
  --bin ./build/nanollm

# instruct chat (use HF jinja — model has a default system prompt)
python3 tools/hf_render_chat.py --meta models/qwen2-0.5b-instruct/model.meta.json \
  --user "Explain what a tensor is in one sentence." \
  | ./build/nanollm generate --model models/qwen2-0.5b-instruct/model.nanollm \
      --tokenizer models/qwen2-0.5b-instruct/model.nllmtok --prompt-file - \
      --max-tokens 128 --temperature 0.7
```

Notes:
- Export writes `.nanollm` **v4** with `has_qkv_bias=1` (Qwen2 q/k/v biases; `o_proj` has no bias).
- `rope_theta` is read from `rope_scaling` (1e6 for Qwen2-0.5B).
- Prefer `hf_render_chat.py` over approximate C++ `chatml` (HF template injects the default system message).


## RoPE scaling (linear / dynamic NTK / YaRN)

Runtime supports HF-style `rope_scaling` (transformers `modeling_rope_utils`):

| `rope_type` | Behavior |
|-------------|----------|
| `default` | Plain `rope_theta` (also reads θ from `rope_scaling.rope_theta`) |
| `linear` | `inv_freq /= factor` |
| `dynamic` | NTK-aware base grows with `seq_len` (floored by `max_position_embeddings`) |
| `yarn` | NTK-by-parts blend + `attention_factor` on cos/sin |

Export writes these into `.nanollm` **v5**. Unsupported types still fail closed.


## Interactive chat (C++ ChatML path)

Models with `default_system` in meta (e.g. Qwen/SmolLM exports) can chat without Python:

```bash
./build/nanollm chat --model model.nanollm --tokenizer model.nllmtok \
  --meta model.meta.txt --user "Hello" --no-bos --max-tokens 64

# multi-turn REPL: model loaded once; history accumulated in the chat template
./build/nanollm chat --interactive --model model.nanollm --tokenizer model.nllmtok \
  --meta model.meta.txt --no-bos --max-tokens 64

# optional: independent turns (no history)
./build/nanollm chat --interactive --no-history --model model.nanollm \
  --tokenizer model.nllmtok --meta model.meta.txt --no-bos --max-tokens 64
```

Notes:
- The model/tokenizer load once for the REPL session (not per turn).
- History is **textual** (re-encoded each turn); KV is reset every generate. Context can grow with turns.
- For **exact** HF jinja templates, still prefer `tools/hf_render_chat.py`.

## Batch prefill, fused attention, multi-seq

Prompt processing uses **multi-token batch prefill** (`LlamaModel::forward_tokens`) with **fused causal GQA attention** instead of stepping one token at a time. Linear layers run as GEMMs over the full prompt; attention materializes QKᵀ/softmax/PV once per head over the prompt span.

| Path | API |
|------|-----|
| Single-seq batch prefill | `model.forward_tokens(tokens, start_pos)` |
| External-cache prefill (servers) | `model.forward_tokens(cache, tokens, start_pos)` |
| Multi-seq session | `MultiSeqSession session(model, n_seqs)` → `prefill` / `decode_batch` |

`decode_batch` processes independent sequences **in parallel across threads** when `NANOLLM_NUM_THREADS>1` and the batch has more than one sequence (each worker uses its own `ForwardScratch`; f32 matmul stays serial inside workers to avoid nested MT). Set `NANOLLM_NUM_THREADS=1` for a pure serial path.

NEON (ARM) accelerates **f32 GEMM**, **RMSNorm**, **softmax** (max + normalize), **RoPE** (half + interleaved), and attention dots/axpy — extending the existing int4/int8 GEMV NEON paths. x86 uses AVX2 for f32 GEMM where available.

```cpp
// multi-sequence serving sketch
MultiSeqSession session(model, /*n_seqs=*/8);
session.prefill(0, prompt_ids_a);
session.prefill(1, prompt_ids_b);
auto logits = session.decode_batch({0, 1}, {next_a, next_b});  // [2, vocab]
// NANOLLM_NUM_THREADS=4 → sequences 0 and 1 decode concurrently
```

## Speculative decoding

Use a smaller **draft** model (same tokenizer / vocab) to propose tokens; the target verifies and accepts a prefix (Leviathan et al.).

```bash
./build/nanollm generate --model target.nanollm --draft-model draft.nanollm \
  --tokenizer model.nllmtok --prompt "Once upon a time" \
  --max-tokens 64 --temperature 0 --spec-gamma 4
# stderr includes draft_proposed / draft_accepted / accept_rate
```

Greedy (`--temperature 0`) with an identical draft accepts all proposals (matches baseline). A weaker draft still yields correct target samples with partial acceptance.

## Multi-turn KV chat

Interactive chat **reuses the KV cache** across turns by encoding only the new user span (append-only):

```bash
./build/nanollm chat --interactive --model m.nanollm --tokenizer t.nllmtok \
  --chat-family chatml --system "You are helpful." --no-bos --max-tokens 64
# --reencode-history  → old full re-prefill path
# --no-history        → independent single turns
```

## Parity matrix

```bash
python3 tools/parity_matrix.py --bin ./build/nanollm           # + HF tinies if torch present
python3 tools/parity_matrix.py --bin ./build/nanollm --real    # Qwen2-0.5B / SmolLM2-360M / Phi-3-mini
python3 tools/parity_matrix.py --bin ./build/nanollm --skip-hf # CI-friendly
```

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


## Strong Hugging Face path (Phase 3.1)

Runtime stays dependency-free. HF stacks are **export/parity dev tools** only.

```bash
pip install -r tools/requirements-export.txt

# Export any LlamaForCausalLM repo (tiny CI model shown)
python3 tools/export_checkpoint.py --hf hf-internal-testing/tiny-random-LlamaForCausalLM   --model-out models/hf-tiny/model.nanollm   --tokenizer-out models/hf-tiny/model.nllmtok

# Strict encode + last-token logit parity vs transformers
python3 tools/hf_parity.py --hf hf-internal-testing/tiny-random-LlamaForCausalLM   --model models/hf-tiny/model.nanollm   --tokenizer models/hf-tiny/model.nllmtok   --bin ./build/nanollm

# Chat using exported family from model.meta.txt
./build/nanollm chat --model models/hf-tiny/model.nanollm   --tokenizer models/hf-tiny/model.nllmtok   --meta models/hf-tiny/model.meta.txt   --system "You are helpful." --user "Hi" --temperature 0

# Or render the exact HF jinja chat template to a prompt file
python3 tools/hf_render_chat.py --hf <model_id> --messages-json msgs.json --out prompt.txt
./build/nanollm generate --model ... --tokenizer ... --prompt-file prompt.txt --no-bos --meta ...
```

Sidecars written next to the model:
- `*.meta.json` full metadata
- `*.meta.txt` C++-readable defaults (`stop_token_ids`, `chat_family`, `add_bos`)
- `*.chat_template.jinja` original HF template when present

Supported `chat_family` values in C++: `raw`, `llama3`, `tinyllama`, `chatml`.
For arbitrary HF jinja templates use `hf_render_chat.py`.

## Notes

- Weight matrices use `[in_features, out_features]` (`x @ W`). Export tools transpose from llama2.c/HF `[out, in]`.
- Decode requires `pos == cache.seq_len()`.
- Tokenizer supports GPT-2 `Ġ` merge-rank BPE, SentencePiece `▁` score BPE, and llama2.c literal ` ` space pieces with score BPE.
- Models with `add_dummy_prefix` decode with a leading space (llama2.c behavior).

## License

MIT — see [LICENSE](LICENSE).

Format versions, package consumers, and stack matrix: [COMPATIBILITY.md](COMPATIBILITY.md).