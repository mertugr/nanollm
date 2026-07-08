# nanollm review findings & open issues

Living checklist from the full-codebase quality review.
**Status key:** `open` | `partial` | `fixed` | `deferred` | `wontfix`

Batch fix landed on main (review batch, 2026-07-07). GitHub issues closed with this work.

---

## P0 — Structure / maintainability

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **S-1** | #12 | fixed | Encode backends are dedicated methods (`encode_score_bpe`, `encode_gpt2_byte_bpe`); specials/cache rebuilt once. Do not add another backend into the `encode()` switch without a new method (prefer new TU later). |
| **S-2** | #13 | fixed | Removed dead `Tokenizer::bpe_gpt2_token`. |
| **S-3** | #14 | fixed | Shared `include/nanollm/binary_io.hpp` (`nanollm::binary_io::*`) used by model_io + tokenizer. |
| **S-4** | #9 | fixed | `classify_tokenizer_backend(...)` single ordered ruleset in `tools/hf_export.py`. |

---

## P1 — Correctness / consistency

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **C-1** | #11 | fixed | `chat` refuses when `has_chat_template=1` unless `--allow-approx-chat`; directs to `hf_render_chat.py`. |
| **C-2** | #8 | fixed | Unsupported `rope_type` hard-fails HF export (no silent half-RoPE). |
| **C-3** | #10 | fixed | Tokenizer v4 stores explicit special id set; runtime `is_special` uses the set. |
| **C-4** | #15 | fixed | `check_artifact_consistency` fail-closes HF artifacts with old format versions. |
| **C-5** | #19 | fixed | Removed per-token `validate_model_config` / `weights.validate` from attention/FFN hot path. |
| **C-6** | #17 | deferred | GPT-2 pretok remains an English-oriented `\p{L}` approximation; documented; contract test for newline. Full Unicode pretok out of scope. |
| **C-7** | #23 | fixed | `apply_rope_half` uses stack buffer (max head_dim 512), no per-head heap. |
| **C-8** | #16 | fixed | Special pieces cached longest-first once in `rebuild_specials` (not rebuilt every encode). |
| **C-9** | #22 | fixed | `RuntimeOptions` + `resolve_runtime` / `apply_runtime_to_generate` unify meta+CLI. |

---

## P2 — Hygiene

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **M-1** | #20 | fixed | CLI argv helpers in `include/nanollm/cli_args.hpp`; main stays thin. |
| **M-2** | #21 | fixed | Contract tests: ScoreBpe ASCII space, GPT-2 newline, HF fail-closed, v4 specials. |
| **M-3** | #18 | deferred | BPE merge O(n²) acceptable for short pieces; optimize only if tok/s bound. |
| **M-4** | #25 | fixed (policy) | Policy stays in export tools; runtime is dumb+strict (`check_artifact_consistency`, chat gate). |

---

## Fixed historically (Phase 3.1)

| ID | Status | Note |
|----|--------|------|
| **F-1..F-5** | fixed | GPT-2 byte map, rope_theta 100k, half-RoPE, specials atomic encode, stream skip specials (PR #7). |

---

## stories15M / llama2.c

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **L2C-1** | #24 | fixed | Prompt ids now match `run.c`: `1 9038 2501 263 931` for `"Once upon a time"`. |
| **L2C-2** | #28 | fixed | ScoreBpe prefers ASCII `" "` over `Ġ` when both exist. |
| **L2C-3** | #29 | fixed (encode harness) | `tools/llama2c_encode_parity.sh` permanent encode contract; greedy text smoke verified coherent TinyStories. Full instrumented logit/token harness optional follow-up. |
| **L2C-4** | #26 | fixed | ScoreBpe uses UTF-8 codepoint split + raw-byte then `<0xHH>` fallback (llama2.c-aligned). |
| **L2C-5** | — | mitigated | RoPE vs freq_cis already matched. |
| **L2C-6** | #27 | deferred | Sampling/CLI differences vs `run.c` only matter after encode/forward match; encode now matches. Document: use `--temperature 0` for greedy. |

### Validation (2026-07-07, post-fix)

```
./build/nanollm encode --tokenizer models/tiny/stories15M.nllmtok --prompt "Once upon a time"
# 1,9038,2501,263,931  == llama2.c run.c

./build/nanollm generate ... --temperature 0 --seed 1
# coherent TinyStories continuation
```

---

## Suggested remaining work (optional, not open defects)

- Full multi-file tokenizer TU split if the file grows again
- Instrumented `run.c` greedy N-token id parity script in CI
- Full `\p{L}` Unicode pretok if non-English GPT-2 parity is required
- BPE merge O(n²) only if tok/s becomes the bottleneck
- True persistent-KV multi-turn (beyond textual history re-encode)

---

## Residual follow-ons (fixed 2026-07-08)

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **R-1** | Interactive chat reloaded model every turn | fixed | Load-once `GenerateSession`; stats quieter in REPL |
| **R-2** | Interactive had no multi-turn history | fixed | Default accumulate messages; `--no-history` opt-out |
| **R-3** | Matmul spawn/join per large call | fixed | Process-wide worker pool + `kBlockN` tiling |
| **R-4** | Tokenizer UTF-8 sign-conversion warnings | fixed | Explicit `unsigned`/`char32_t` casts in `utf8_next` |
| **R-5** | LongRoPE config validation | fixed earlier | `validate_model_config` + unit test |

## P0 correctness (2026-07-08)

| ID | Issue | Status | Note |
|----|-------|--------|------|
| **P0-1** | Real-model parity matrix | fixed | `tools/parity_matrix.py` + CI synthetic rows |
| **P0-2** | Sliding window long context | fixed | tests past window; mixed layers smoke |
| **P0-3** | Tokenizer edge cases | fixed | empty/BOS/EOS, invalid UTF-8, specials OOR |
| **P0-4** | True multi-turn KV | fixed | `reset_cache=false` append prefill; interactive default KV path |

---

## Revision history

| Date | Note |
|------|------|
| 2026-07-07 | Initial review findings + L2C analysis. |
| 2026-07-07 | Validated L2C encode mismatch (Ġ vs space). |
| 2026-07-07 | **Review batch fix:** all open S/C/M/L2C issues addressed or explicitly deferred; tests green; stories15M encode parity restored. |
| 2026-07-08 | Residual R-1..R-5: interactive history/load-once, matmul pool, UTF-8 casts, LongRoPE validate tests. |
