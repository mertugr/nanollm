# Compatibility

**Library version:** `0.4.0` (see [VERSION](VERSION), `CMakeLists.txt` `project(... VERSION ...)`).

nanollm is the optional LLM runtime in the local stack:

```
tinyann 0.1.x  ──►  nanorag 0.1.x
nanollm 0.4.x  ──►  nanorag 0.1.x   (generate / chat path)
```

| Consumer | Package requirement | Role |
|----------|---------------------|------|
| **nanorag** | `find_package(nanollm 0.4)` / submodule | Optional grounded generate (`--mode generate`) |
| Standalone | — | CLI + CTest + HF export tools |

## Formats

| Artifact | Magic | Version | Notes |
|----------|-------|---------|--------|
| Weights (`.nanollm`) | `NLLM` | **v7** current | v2 rope_layout · v3 weight_format · v4 qkv bias · v5 rope_scaling · v6 LongRoPE/emb quant · v7 Gemma2/Mixtral |
| Tokenizer (`.nllmtok`) | `NTOK` | **v4** current | backends: MergeLiteral, ScoreBpe, Gpt2ByteBpe |
| Sidecars | — | — | `*.meta.txt` / `*.meta.json` / `*.chat_template.jinja` |
| Host endian | — | — | **Host-endian** binary payloads |

### Weight formats (v3+)

| `weight_format` | Meaning |
|-----------------|---------|
| F32 | Full precision linears |
| Int8PerColumn | Symmetric int8 + per-output-column scales |
| Int4 grouped | Group-wise nibble-packed int4 |

Norms (and MoE router) stay f32 under quant.

## API surface used by nanorag

- Load model + tokenizer + optional meta
- Chat families: `raw`, `llama3`, `tinyllama`, `chatml`
- `generate_text` / token streaming
- Multi-stop tokens, BOS policy from meta

Exact HF jinja is preferred via `tools/hf_render_chat.py` + `--prompt-file` when `has_chat_template=1`.

## CMake

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build --output-on-failure
cmake --install build --prefix $PREFIX   # exports nanollm::nanollm
```

Options: `NANOLLM_BUILD_CLI`, `NANOLLM_BUILD_TESTS`, `NANOLLM_INSTALL`.

## Related docs

- [nanorag COMPATIBILITY.md](https://github.com/mertugr/nanorag/blob/main/COMPATIBILITY.md) — full stack matrix
- [tinyann COMPATIBILITY.md](https://github.com/mertugr/tinyann/blob/main/COMPATIBILITY.md)

## License

MIT — see [LICENSE](LICENSE).
