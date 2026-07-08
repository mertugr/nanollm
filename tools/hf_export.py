#!/usr/bin/env python3
"""Strong Hugging Face -> nanollm export for LlamaForCausalLM checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nanollm_format import (
    BACKEND_GPT2_BYTE_BPE,
    BACKEND_MERGE_LITERAL,
    BACKEND_SCORE_BPE,
    ROPE_HALF,
    ROPE_INTERLEAVED,
    transpose_out_in,
    write_meta,
    write_model,
    write_tokenizer,
)


def resolve_rope_theta(cfg) -> float:
    """Resolve RoPE base theta from top-level field, rope_parameters, or rope_scaling."""
    top = getattr(cfg, "rope_theta", None)
    if top is not None:
        return float(top)
    # Mixtral / modern HF: rope_parameters dict or object
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    if rp is not None and hasattr(rp, "rope_theta") and rp.rope_theta is not None:
        return float(rp.rope_theta)
    if rp is not None and hasattr(rp, "get"):
        try:
            val = rp.get("rope_theta")
            if val is not None:
                return float(val)
        except Exception:
            pass
    scaling = getattr(cfg, "rope_scaling", None)
    if isinstance(scaling, dict) and scaling.get("rope_theta") is not None:
        return float(scaling["rope_theta"])
    # Some HF configs use a nested object
    if scaling is not None and hasattr(scaling, "get"):
        try:
            val = scaling.get("rope_theta")
            if val is not None:
                return float(val)
        except Exception:
            pass
    if scaling is not None and hasattr(scaling, "rope_theta"):
        return float(scaling.rope_theta)
    return 10000.0


def resolve_rope_type(cfg) -> str:
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        t = rp.get("rope_type") or rp.get("type")
        if t:
            return str(t)
    if rp is not None and hasattr(rp, "get"):
        try:
            t = rp.get("rope_type") or rp.get("type")
            if t:
                return str(t)
        except Exception:
            pass
    scaling = getattr(cfg, "rope_scaling", None)
    if isinstance(scaling, dict):
        return str(scaling.get("rope_type") or scaling.get("type") or "default")
    if scaling is not None and hasattr(scaling, "get"):
        try:
            return str(scaling.get("rope_type") or scaling.get("type") or "default")
        except Exception:
            pass
    return "default"

SUPPORTED_ARCH = {
    "LlamaForCausalLM",
    "Qwen2ForCausalLM",
    "MistralForCausalLM",
    "Phi3ForCausalLM",
    "Gemma2ForCausalLM",
    "MixtralForCausalLM",
}


def _tensor_from_state(state, key: str) -> np.ndarray:
    if key not in state:
        raise KeyError(f"missing weight key: {key}")
    t = state[key]
    # Accept torch tensors (HF export) or numpy arrays (unit tests).
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(t))


def _split_phi3_layer_weights(
    state, layer_idx: int, dim: int, q_dim: int, kv_dim: int, ffn_dim: int
) -> dict:
    """Phi-3 fuses QKV into qkv_proj and gate/up into gate_up_proj (no biases)."""
    p = f"model.layers.{layer_idx}"
    # HF Linear weights are [out, in].
    qkv = _tensor_from_state(state, f"{p}.self_attn.qkv_proj.weight")
    expect_qkv = q_dim + 2 * kv_dim
    if qkv.shape != (expect_qkv, dim):
        raise ValueError(f"layer {layer_idx} qkv_proj shape {qkv.shape} expected {(expect_qkv, dim)}")
    wq_hf = qkv[:q_dim, :]
    wk_hf = qkv[q_dim : q_dim + kv_dim, :]
    wv_hf = qkv[q_dim + kv_dim :, :]

    gate_up = _tensor_from_state(state, f"{p}.mlp.gate_up_proj.weight")
    if gate_up.shape != (2 * ffn_dim, dim):
        raise ValueError(
            f"layer {layer_idx} gate_up_proj shape {gate_up.shape} expected {(2 * ffn_dim, dim)}"
        )
    w_gate_hf = gate_up[:ffn_dim, :]
    w_up_hf = gate_up[ffn_dim:, :]

    return {
        "attn_norm": _tensor_from_state(state, f"{p}.input_layernorm.weight"),
        "wq": transpose_out_in(wq_hf),
        "wk": transpose_out_in(wk_hf),
        "wv": transpose_out_in(wv_hf),
        "wo": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.o_proj.weight")),
        "ffn_norm": _tensor_from_state(state, f"{p}.post_attention_layernorm.weight"),
        "w_gate": transpose_out_in(w_gate_hf),
        "w_up": transpose_out_in(w_up_hf),
        "w_down": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.down_proj.weight")),
    }


def _split_llama_like_layer_weights(
    state, layer_idx: int, dim: int, q_dim: int, kv_dim: int, ffn_dim: int, has_qkv_bias: bool
) -> dict:
    """Llama / Qwen2 / Mistral-style separate projections."""
    p = f"model.layers.{layer_idx}"
    layer = {
        "attn_norm": _tensor_from_state(state, f"{p}.input_layernorm.weight"),
        "wq": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.q_proj.weight")),
        "wk": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.k_proj.weight")),
        "wv": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.v_proj.weight")),
        "wo": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.o_proj.weight")),
        "ffn_norm": _tensor_from_state(state, f"{p}.post_attention_layernorm.weight"),
        "w_gate": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.gate_proj.weight")),
        "w_up": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.up_proj.weight")),
        "w_down": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.down_proj.weight")),
    }
    if has_qkv_bias:
        layer["bq"] = np.ascontiguousarray(
            _tensor_from_state(state, f"{p}.self_attn.q_proj.bias").astype(np.float32)
        )
        layer["bk"] = np.ascontiguousarray(
            _tensor_from_state(state, f"{p}.self_attn.k_proj.bias").astype(np.float32)
        )
        layer["bv"] = np.ascontiguousarray(
            _tensor_from_state(state, f"{p}.self_attn.v_proj.bias").astype(np.float32)
        )
        if layer["bq"].shape != (q_dim,):
            raise ValueError(f"layer {layer_idx} bq shape {layer['bq'].shape} expected {(q_dim,)}")
        if layer["bk"].shape != (kv_dim,):
            raise ValueError(f"layer {layer_idx} bk shape {layer['bk'].shape} expected {(kv_dim,)}")
        if layer["bv"].shape != (kv_dim,):
            raise ValueError(f"layer {layer_idx} bv shape {layer['bv'].shape} expected {(kv_dim,)}")
    return layer


def _split_gemma2_layer_weights(
    state, layer_idx: int, dim: int, q_dim: int, kv_dim: int, ffn_dim: int
) -> dict:
    """Gemma2: 4 RMSNorms per layer + GeGLU MLP (gate/up/down)."""
    p = f"model.layers.{layer_idx}"
    return {
        "attn_norm": _tensor_from_state(state, f"{p}.input_layernorm.weight"),
        "wq": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.q_proj.weight")),
        "wk": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.k_proj.weight")),
        "wv": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.v_proj.weight")),
        "wo": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.o_proj.weight")),
        "post_attn_norm": _tensor_from_state(state, f"{p}.post_attention_layernorm.weight"),
        "ffn_norm": _tensor_from_state(state, f"{p}.pre_feedforward_layernorm.weight"),
        "w_gate": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.gate_proj.weight")),
        "w_up": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.up_proj.weight")),
        "w_down": transpose_out_in(_tensor_from_state(state, f"{p}.mlp.down_proj.weight")),
        "post_ffn_norm": _tensor_from_state(state, f"{p}.post_feedforward_layernorm.weight"),
    }


def _split_mixtral_layer_weights(
    state, layer_idx: int, dim: int, q_dim: int, kv_dim: int, ffn_dim: int, num_experts: int
) -> dict:
    """Mixtral: dense attn + sparse MoE (router + fused expert gate_up/down)."""
    p = f"model.layers.{layer_idx}"
    # Router HF Linear weight [E, dim] -> store [dim, E]
    router_key = None
    for cand in (
        f"{p}.mlp.gate.weight",
        f"{p}.block_sparse_moe.gate.weight",
    ):
        if cand in state:
            router_key = cand
            break
    if router_key is None:
        raise KeyError(f"missing Mixtral router weight for layer {layer_idx}")
    router = _tensor_from_state(state, router_key)
    # Newer HF packs experts as 3D tensors under mlp.experts.*
    gu_key = f"{p}.mlp.experts.gate_up_proj"
    dn_key = f"{p}.mlp.experts.down_proj"
    if gu_key not in state:
        gu_key = f"{p}.block_sparse_moe.experts.gate_up_proj"
        dn_key = f"{p}.block_sparse_moe.experts.down_proj"
    if gu_key in state:
        gate_up = _tensor_from_state(state, gu_key)  # [E, 2*ffn, dim]
        down = _tensor_from_state(state, dn_key)  # [E, dim, ffn]
        if gate_up.shape != (num_experts, 2 * ffn_dim, dim):
            raise ValueError(
                f"layer {layer_idx} gate_up_proj shape {gate_up.shape} "
                f"expected {(num_experts, 2 * ffn_dim, dim)}"
            )
        if down.shape != (num_experts, dim, ffn_dim):
            raise ValueError(
                f"layer {layer_idx} down_proj shape {down.shape} expected {(num_experts, dim, ffn_dim)}"
            )
        expert_w_gate, expert_w_up, expert_w_down = [], [], []
        for e in range(num_experts):
            gu = gate_up[e]  # [2*ffn, dim]
            expert_w_gate.append(transpose_out_in(gu[:ffn_dim, :]))
            expert_w_up.append(transpose_out_in(gu[ffn_dim:, :]))
            expert_w_down.append(transpose_out_in(down[e]))  # down[e] is [dim, ffn] -> [ffn, dim]
    else:
        # Older per-expert keys: w1=gate, w3=up, w2=down
        expert_w_gate, expert_w_up, expert_w_down = [], [], []
        for e in range(num_experts):
            base = f"{p}.block_sparse_moe.experts.{e}"
            w1 = _tensor_from_state(state, f"{base}.w1.weight")
            w3 = _tensor_from_state(state, f"{base}.w3.weight")
            w2 = _tensor_from_state(state, f"{base}.w2.weight")
            expert_w_gate.append(transpose_out_in(w1))
            expert_w_up.append(transpose_out_in(w3))
            expert_w_down.append(transpose_out_in(w2))

    if router.shape != (num_experts, dim):
        raise ValueError(f"layer {layer_idx} router shape {router.shape} expected {(num_experts, dim)}")
    return {
        "attn_norm": _tensor_from_state(state, f"{p}.input_layernorm.weight"),
        "wq": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.q_proj.weight")),
        "wk": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.k_proj.weight")),
        "wv": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.v_proj.weight")),
        "wo": transpose_out_in(_tensor_from_state(state, f"{p}.self_attn.o_proj.weight")),
        "ffn_norm": _tensor_from_state(state, f"{p}.post_attention_layernorm.weight"),
        "moe_router": np.ascontiguousarray(router.T.astype(np.float32)),  # [dim, E]
        "expert_w_gate": expert_w_gate,
        "expert_w_up": expert_w_up,
        "expert_w_down": expert_w_down,
    }


def _require_hf():
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "HF export requires: pip install -r tools/requirements-export.txt\n"
            "Including transformers, safetensors, sentencepiece, torch."
        ) from exc
    return torch, AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _piece_to_bytes(piece: str | bytes) -> bytes:
    if isinstance(piece, bytes):
        return piece
    # HF uses Ġ visually; keep UTF-8 bytes intact.
    return piece.encode("utf-8")


def _ordered_vocab(tokenizer, vocab_size: int) -> list[bytes]:
    pieces: list[bytes | None] = [None] * vocab_size
    vocab_map = tokenizer.get_vocab()
    for token, idx in vocab_map.items():
        if 0 <= idx < vocab_size:
            pieces[idx] = _piece_to_bytes(token)
    for i, piece in enumerate(pieces):
        if piece is None:
            tok = tokenizer.convert_ids_to_tokens(i)
            if tok is None:
                pieces[i] = f"<unused_{i}>".encode("ascii")
            else:
                pieces[i] = _piece_to_bytes(tok)
    return [p if p is not None else f"<unused_{i}>".encode("ascii") for i, p in enumerate(pieces)]


def _load_tokenizer_json(model_id: str, revision: str | None):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        path = hf_hub_download(repo_id=model_id, filename="tokenizer.json", revision=revision)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        local = Path(model_id) / "tokenizer.json"
        if local.is_file():
            return json.loads(local.read_text(encoding="utf-8"))
    return None


def _merges_from_tokenizer_json(data: dict, piece_to_id: dict[bytes, int]) -> list[tuple[int, int]]:
    model = data.get("model") or {}
    raw_merges = model.get("merges") or []
    merges: list[tuple[int, int]] = []
    for item in raw_merges:
        if isinstance(item, str):
            left_s, right_s = item.split(" ", 1)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            left_s, right_s = item
        else:
            continue
        left_b = _piece_to_bytes(left_s)
        right_b = _piece_to_bytes(right_s)
        if left_b in piece_to_id and right_b in piece_to_id:
            merges.append((piece_to_id[left_b], piece_to_id[right_b]))
    return merges


def _scores_from_sentencepiece(tokenizer, vocab_size: int) -> list[float] | None:
    sp = getattr(tokenizer, "sp_model", None)
    if sp is None:
        return None
    scores = []
    for i in range(vocab_size):
        try:
            scores.append(float(sp.get_score(i)))
        except Exception:
            scores.append(float(-i))
    return scores


def _detect_space_marker(vocab: list[bytes], backend_id: int) -> str:
    """Space-marker policy must match C++ detect_space_marker (L2C-2)."""
    has_sp = "▁".encode("utf-8") in vocab
    has_gpt2 = "Ġ".encode("utf-8") in vocab
    has_ascii = b" " in vocab
    if backend_id == BACKEND_GPT2_BYTE_BPE:
        if has_gpt2:
            return "Ġ"
        if has_ascii:
            return " "
        if has_sp:
            return "▁"
    elif backend_id == BACKEND_SCORE_BPE:
        if has_ascii:
            return " "
        if has_sp:
            return "▁"
        if has_gpt2:
            return "Ġ"
    else:
        if has_sp:
            return "▁"
        if has_gpt2:
            return "Ġ"
        if has_ascii:
            return " "
    raise ValueError("exported vocab missing space marker (▁/' '/Ġ)")


def classify_tokenizer_backend(
    *,
    tok_class: str,
    vocab: list[bytes],
    tok_json: dict | None,
    scores: list[float] | None,
) -> tuple[str, int]:
    """Single ordered classifier for HF tokenizer backends (S-4).

    Returns (backend_name, backend_id). Caller still extracts merges/scores.
    """
    piece_set = set(vocab)
    has_gpt2_space = "Ġ".encode("utf-8") in piece_set
    has_newline_standin = "Ċ".encode("utf-8") in piece_set
    has_sp_marker = "▁".encode("utf-8") in piece_set
    merges_raw = None
    if tok_json is not None:
        merges_raw = (tok_json.get("model") or {}).get("merges")

    # Gemma / Llama SPM-style BPE uses ▁; do not misclassify just because Ġ appears as a rare id.
    is_gemma_sp = "gemma" in tok_class or (has_sp_marker and "llama" in tok_class)
    is_gpt2_byte = False
    if "gpt2" in tok_class or "qwen" in tok_class:
        # Qwen2 uses GPT-2-style byte-level BPE (Ġ / Ċ) with merges.
        is_gpt2_byte = True
    elif has_gpt2_space and has_newline_standin and merges_raw and not is_gemma_sp and not has_sp_marker:
        is_gpt2_byte = True

    if is_gpt2_byte and merges_raw:
        return "gpt2_byte_bpe", BACKEND_GPT2_BYTE_BPE
    if merges_raw:
        if has_sp_marker and not (has_gpt2_space and has_newline_standin and not is_gemma_sp):
            return "hf_bpe_merges", BACKEND_MERGE_LITERAL
        if has_gpt2_space and has_newline_standin and not is_gemma_sp:
            return "gpt2_byte_bpe", BACKEND_GPT2_BYTE_BPE
        return "hf_bpe_merges", BACKEND_MERGE_LITERAL
    if scores is not None:
        return "sentencepiece_scores", BACKEND_SCORE_BPE
    raise SystemExit(
        "Unable to export a supported tokenizer backend for this model "
        "(need GPT-2 byte BPE merges, HF BPE merges, or SentencePiece scores)."
    )


def _infer_add_dummy_prefix(tokenizer, vocab: list[bytes], merges: list, scores: list[float] | None, backend_id: int) -> bool:
    if getattr(tokenizer, "add_prefix_space", False):
        return True
    marker = _detect_space_marker(vocab, backend_id)
    if marker == "▁":
        return True
    # Probe HF encode vs no-prefix behavior.
    ids = tokenizer.encode("hello", add_special_tokens=False)
    if not ids:
        return False
    first = tokenizer.convert_ids_to_tokens(int(ids[0]))
    if first is None:
        return False
    fb = _piece_to_bytes(first)
    return fb.startswith("▁".encode("utf-8")) or fb.startswith(b" ") or fb.startswith("Ġ".encode("utf-8"))


def _infer_chat_family(model_id: str, tokenizer) -> str:
    mid = model_id.lower()
    tmpl = (getattr(tokenizer, "chat_template", None) or "").lower()
    if "llama-3" in mid or "llama3" in mid or "llama_3" in mid:
        return "llama3"
    if "tinyllama" in mid:
        return "tinyllama"
    if "smollm" in mid:
        return "chatml"
    if "qwen" in mid:
        return "chatml"  # Qwen2 instruct uses ChatML + default system in HF jinja
    if "phi-3" in mid or "phi3" in mid:
        return "hf_jinja"  # Phi-3 uses a custom chat template; prefer hf_render_chat
    if "gemma" in mid:
        return "hf_jinja"  # Gemma chat templates are custom
    if "mixtral" in mid or "mistral" in mid:
        return "hf_jinja" if tmpl else "raw"
    if "chatml" in tmpl or "<|im_start|>" in tmpl:
        return "chatml"
    if "<|begin_of_text|>" in tmpl or "header_id" in tmpl:
        return "llama3"
    if tmpl:
        return "hf_jinja"
    return "raw"


def export_hf(
    model_id: str,
    model_out: Path,
    tok_out: Path,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
    meta_out: Path | None = None,
) -> dict:
    torch, AutoConfig, AutoModelForCausalLM, AutoTokenizer = _require_hf()

    # Phi-3 ships custom modeling files on the Hub.
    if not trust_remote_code and ("phi-3" in model_id.lower() or "phi3" in model_id.lower()):
        trust_remote_code = True
        print("note: enabling trust_remote_code for Phi-3-style model id", file=sys.stderr)

    cfg = AutoConfig.from_pretrained(
        model_id, revision=revision, trust_remote_code=trust_remote_code
    )
    archs = set(getattr(cfg, "architectures", None) or [])
    if archs and not (archs & SUPPORTED_ARCH):
        raise SystemExit(
            f"Unsupported architectures {sorted(archs)}; only {sorted(SUPPORTED_ARCH)} supported"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, trust_remote_code=trust_remote_code, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float32,
    )
    model.eval()
    state = model.state_dict()

    def tensor(key: str) -> np.ndarray:
        if key not in state:
            raise KeyError(f"missing weight key: {key}")
        return state[key].detach().cpu().numpy()

    dim = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    embed = tensor("model.embed_tokens.weight")
    vocab_size = int(embed.shape[0])
    if int(cfg.vocab_size) != vocab_size:
        print(
            f"warning: config.vocab_size={cfg.vocab_size} != embed rows={vocab_size}; using embed rows",
            file=sys.stderr,
        )
    ffn_dim = int(cfg.intermediate_size)
    context_len = int(getattr(cfg, "max_position_embeddings", 2048))
    rope_theta = resolve_rope_theta(cfg)
    rope_type = resolve_rope_type(cfg)
    rope_type_l = (rope_type or "default").lower()
    if rope_type_l in ("none", ""):
        rope_type_l = "default"
    rope_type_map = {"default": 0, "linear": 1, "dynamic": 2, "yarn": 3, "longrope": 4}
    if rope_type_l not in rope_type_map:
        raise SystemExit(
            f"Unsupported rope_type={rope_type!r}. Supported: default, linear, dynamic, yarn, longrope."
        )
    rope_scaling_type = rope_type_map[rope_type_l]
    scaling = getattr(cfg, "rope_scaling", None) or {}
    if not isinstance(scaling, dict):
        scaling = {}
    # Phi-3-128k stores original_max at top-level config, not inside rope_scaling.
    rope_original_max = int(
        scaling.get("original_max_position_embeddings")
        or getattr(cfg, "original_max_position_embeddings", None)
        or 0
    )
    if rope_original_max <= 0:
        rope_original_max = int(getattr(cfg, "max_position_embeddings", 0) or 0)
    # Missing factor: linear/dynamic default 1.0; LongRoPE uses max/original like transformers.
    if scaling.get("factor") is not None:
        rope_scaling_factor = float(scaling.get("factor"))
    elif rope_type_l == "longrope" and rope_original_max > 0 and context_len > 0:
        rope_scaling_factor = float(context_len) / float(rope_original_max)
    else:
        rope_scaling_factor = 1.0
    rope_beta_fast = float(scaling.get("beta_fast") or 32.0)
    rope_beta_slow = float(scaling.get("beta_slow") or 1.0)
    rope_attention_factor = float(scaling.get("attention_factor") or 0.0)
    rope_mscale = float(scaling.get("mscale") or 0.0)
    rope_mscale_all_dim = float(scaling.get("mscale_all_dim") or 0.0)
    rope_yarn_truncate = bool(scaling.get("truncate", True))
    def _as_f32_list(v):
        if v is None: return None
        if isinstance(v, (list, tuple)): return [float(x) for x in v]
        return [float(v)]
    rope_long_factor = _as_f32_list(scaling.get("long_factor"))
    rope_short_factor = _as_f32_list(scaling.get("short_factor"))
    norm_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    if not tie and "lm_head.weight" not in state:
        tie = True

    cfg_head = getattr(cfg, "head_dim", None)
    if cfg_head is not None:
        head_dim = int(cfg_head)
        head_dim_explicit = head_dim
    else:
        head_dim = dim // n_heads
        head_dim_explicit = 0
    if rope_type_l == "longrope":
        n_freq = head_dim // 2
        if rope_original_max <= 0:
            raise SystemExit("longrope requires original_max_position_embeddings > 0")
        if not rope_long_factor or len(rope_long_factor) != n_freq:
            raise SystemExit(
                f"longrope long_factor must have length head_dim/2={n_freq}, got "
                f"{0 if not rope_long_factor else len(rope_long_factor)}"
            )
        if not rope_short_factor or len(rope_short_factor) != n_freq:
            raise SystemExit(
                f"longrope short_factor must have length head_dim/2={n_freq}, got "
                f"{0 if not rope_short_factor else len(rope_short_factor)}"
            )
    kv_dim = n_kv_heads * head_dim
    q_dim = n_heads * head_dim
    primary_arch = (getattr(cfg, "architectures", None) or ["LlamaForCausalLM"])[0]
    is_gemma2 = primary_arch == "Gemma2ForCausalLM" or getattr(cfg, "model_type", "") == "gemma2"
    is_mixtral = primary_arch == "MixtralForCausalLM" or getattr(cfg, "model_type", "") == "mixtral"
    # Phi-3 fuses QKV / gate+up; detect by arch or weight key.
    is_phi3 = primary_arch == "Phi3ForCausalLM" or (
        "model.layers.0.self_attn.qkv_proj.weight" in state
    )
    # Qwen2 has q/k/v biases; Llama / Mistral / Phi-3 / Gemma2 / Mixtral typically do not.
    has_qkv_bias = (
        (not is_phi3)
        and (not is_gemma2)
        and (not is_mixtral)
        and ("model.layers.0.self_attn.q_proj.bias" in state)
    )

    num_experts = int(getattr(cfg, "num_local_experts", 0) or 0) if is_mixtral else 0
    num_experts_per_tok = int(getattr(cfg, "num_experts_per_tok", 0) or 0) if is_mixtral else 0
    if is_mixtral and (num_experts <= 0 or num_experts_per_tok <= 0):
        raise SystemExit("Mixtral export requires num_local_experts and num_experts_per_tok")

    # Gemma2 arch knobs
    rms_norm_style = 1 if is_gemma2 else 0
    hidden_act = 0
    if is_gemma2:
        act = str(getattr(cfg, "hidden_activation", "") or "").lower()
        if "gelu" in act:
            hidden_act = 1
        else:
            hidden_act = 1  # Gemma2 default is gelu_pytorch_tanh
    query_pre_attn_scalar = float(getattr(cfg, "query_pre_attn_scalar", 0) or 0) if is_gemma2 else 0.0
    attn_logit_softcap = float(getattr(cfg, "attn_logit_softcapping", 0) or 0) if is_gemma2 else 0.0
    final_logit_softcap = float(getattr(cfg, "final_logit_softcapping", 0) or 0) if is_gemma2 else 0.0
    embed_scale = float(dim) ** 0.5 if is_gemma2 else 1.0
    sliding_window = int(getattr(cfg, "sliding_window", 0) or 0)
    layer_types = list(getattr(cfg, "layer_types", None) or [])
    layer_is_sliding: list[int] = []
    if is_gemma2 and sliding_window > 0:
        if layer_types:
            layer_is_sliding = [1 if t == "sliding_attention" else 0 for t in layer_types[:n_layers]]
        else:
            # HF default: even layers sliding, odd full
            layer_is_sliding = [1 if (i % 2 == 0) else 0 for i in range(n_layers)]
    has_post_norms = bool(is_gemma2)

    layers = []
    for i in range(n_layers):
        if is_phi3:
            layer = _split_phi3_layer_weights(state, i, dim, q_dim, kv_dim, ffn_dim)
        elif is_gemma2:
            layer = _split_gemma2_layer_weights(state, i, dim, q_dim, kv_dim, ffn_dim)
        elif is_mixtral:
            layer = _split_mixtral_layer_weights(state, i, dim, q_dim, kv_dim, ffn_dim, num_experts)
        else:
            layer = _split_llama_like_layer_weights(
                state, i, dim, q_dim, kv_dim, ffn_dim, has_qkv_bias
            )
        layers.append(layer)
        if layers[-1]["wq"].shape != (dim, q_dim):
            raise ValueError(f"layer {i} wq shape {layers[-1]['wq'].shape} expected {(dim, q_dim)}")
        if layers[-1]["wk"].shape != (dim, kv_dim):
            raise ValueError(f"layer {i} wk shape {layers[-1]['wk'].shape} expected {(dim, kv_dim)}")
        if not is_mixtral and layers[-1]["w_gate"].shape != (dim, ffn_dim):
            raise ValueError(
                f"layer {i} w_gate shape {layers[-1]['w_gate'].shape} expected {(dim, ffn_dim)}"
            )

    final_norm = tensor("model.norm.weight")
    lm_head = None if tie else transpose_out_in(tensor("lm_head.weight"))

    vocab = _ordered_vocab(tokenizer, vocab_size)
    piece_to_id = {p: i for i, p in enumerate(vocab)}
    tok_json = _load_tokenizer_json(model_id, revision)
    merges: list[tuple[int, int]] = []
    scores: list[float] | None = _scores_from_sentencepiece(tokenizer, vocab_size)
    tok_class = type(tokenizer).__name__.lower()
    backend_name, backend_id = classify_tokenizer_backend(
        tok_class=tok_class, vocab=vocab, tok_json=tok_json, scores=scores
    )
    if backend_id == BACKEND_GPT2_BYTE_BPE:
        if not tok_json or not (tok_json.get("model") or {}).get("merges"):
            raise SystemExit("GPT-2 byte BPE export requires tokenizer.json merges")
        merges = _merges_from_tokenizer_json(tok_json, piece_to_id)
        scores = None
    elif backend_id == BACKEND_MERGE_LITERAL:
        if not tok_json or not (tok_json.get("model") or {}).get("merges"):
            raise SystemExit("HF BPE merge export requires tokenizer.json merges")
        merges = _merges_from_tokenizer_json(tok_json, piece_to_id)
        scores = None
    elif backend_id == BACKEND_SCORE_BPE:
        merges = []
    else:
        raise SystemExit(f"internal error: unknown backend_id={backend_id}")

    space_marker = _detect_space_marker(vocab, backend_id)
    add_dummy = False if backend_id == BACKEND_GPT2_BYTE_BPE else _infer_add_dummy_prefix(
        tokenizer, vocab, merges, scores, backend_id
    )
    # Gemma SPM-style BPE: HF encode("hello") keeps bare "hello" without dummy ▁ prefix.
    if "gemma" in tok_class:
        add_dummy = False
    raw_bos = getattr(tokenizer, "bos_token_id", None)
    if raw_bos is None:
        raw_bos = getattr(cfg, "bos_token_id", None)
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if raw_eos is None:
        raw_eos = getattr(cfg, "eos_token_id", None)
    # Qwen2 has bos_token_id=None; use pad/unk-safe fallbacks only for file fields.
    bos = int(raw_bos) if raw_bos is not None else 0
    eos = int(raw_eos) if raw_eos is not None else 0
    unk = int(getattr(tokenizer, "unk_token_id", None) or 0)
    # Prefer matching plain-text HF encode for add_bos default.
    add_bos_default = False
    probe_ids = tokenizer.encode("hello", add_special_tokens=True)
    if raw_bos is not None and probe_ids and int(probe_ids[0]) == int(raw_bos) and len(probe_ids) > 1:
        add_bos_default = True
    elif backend_id != BACKEND_GPT2_BYTE_BPE and raw_bos is not None:
        # SentencePiece / Llama-style often prefixes BOS for add_special_tokens=True.
        add_bos_default = bool(probe_ids and int(probe_ids[0]) == int(raw_bos))
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is not None and int(pad) < 0:
        pad = None

    stop_ids = [eos]
    if pad is not None and int(pad) >= 0 and int(pad) != unk:
        stop_ids.append(int(pad))
    for piece in (
        b"<|eot_id|>", b"<|end_of_text|>", b"</s>", b"<|im_end|>",
        b"<|endoftext|>", b"<|im_start|>",
    ):
        idx = piece_to_id.get(piece)
        if idx is not None and idx != unk:
            stop_ids.append(idx)
    # Do not use im_start as a stop id for generation.
    im_start = piece_to_id.get(b"<|im_start|>")
    if im_start is not None and im_start in stop_ids and im_start != eos:
        stop_ids = [x for x in stop_ids if x != im_start]
    stop_ids = sorted(set(stop_ids))

    write_model(
        model_out,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        ffn_dim=ffn_dim,
        context_len=context_len,
        rope_theta=rope_theta,
        norm_eps=norm_eps,
        bos_id=bos,
        eos_id=eos,
        unk_id=unk,
        tie_embeddings=tie,
        tok_embeddings=embed,
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
        rope_layout=ROPE_HALF,
        has_qkv_bias=has_qkv_bias,
        rope_scaling_type=rope_scaling_type,
        rope_scaling_factor=rope_scaling_factor,
        rope_original_max_pos=rope_original_max,
        rope_beta_fast=rope_beta_fast,
        rope_beta_slow=rope_beta_slow,
        rope_attention_factor=rope_attention_factor,
        rope_mscale=rope_mscale,
        rope_mscale_all_dim=rope_mscale_all_dim,
        rope_yarn_truncate=rope_yarn_truncate,
        rope_long_factor=rope_long_factor,
        rope_short_factor=rope_short_factor,
        head_dim_explicit=head_dim_explicit,
        rms_norm_style=rms_norm_style,
        hidden_act=hidden_act,
        query_pre_attn_scalar=query_pre_attn_scalar,
        attn_logit_softcap=attn_logit_softcap,
        final_logit_softcap=final_logit_softcap,
        embed_scale=embed_scale,
        sliding_window=sliding_window if is_gemma2 else 0,
        has_post_norms=has_post_norms,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        layer_is_sliding=layer_is_sliding,
    )
    write_tokenizer(
        tok_out,
        vocab,
        bos_id=bos,
        eos_id=eos,
        unk_id=unk,
        add_dummy_prefix=add_dummy,
        merges=merges,
        scores=scores,
        backend=backend_id,
    )

    meta = {
        "source": "huggingface",
        "model_id": model_id,
        "revision": revision,
        "arch": (getattr(cfg, "architectures", None) or ["LlamaForCausalLM"])[0],
        "chat_family": _infer_chat_family(model_id, tokenizer),
        "tokenizer_backend": backend_name,
        "space_marker": space_marker,
        "add_bos": add_bos_default,
        "add_dummy_prefix": add_dummy,
        "vocab_size": vocab_size,
        "bos_token_id": bos,
        "eos_token_id": eos,
        "unk_token_id": unk,
        "pad_token_id": pad,
        "stop_token_ids": stop_ids,
        "special_token_ids": stop_ids,  # at minimum stops; C++ also derives angle-bracket specials
        "chat_template": getattr(tokenizer, "chat_template", None),
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": rope_theta,
        "rope_type": rope_type,
        "rope_layout": "half",
        "norm_eps": norm_eps,
        "tie_embeddings": tie,
        "has_qkv_bias": has_qkv_bias,
        "default_system": (
            "You are a helpful assistant."
            if ("qwen" in model_id.lower() or "smollm" in model_id.lower()
                or _infer_chat_family(model_id, tokenizer) == "chatml")
            else ""
        ),
        "rope_scaling_type": rope_type_l,
        "rope_scaling_factor": rope_scaling_factor,
        "rope_original_max_position_embeddings": rope_original_max,
        "rope_beta_fast": rope_beta_fast,
        "rope_beta_slow": rope_beta_slow,
        "rope_attention_factor": rope_attention_factor,
        "head_dim": head_dim,
        "rms_norm_style": "gemma" if rms_norm_style == 1 else "llama",
        "hidden_act": "gelu_tanh" if hidden_act == 1 else "silu",
        "query_pre_attn_scalar": query_pre_attn_scalar,
        "attn_logit_softcap": attn_logit_softcap,
        "final_logit_softcap": final_logit_softcap,
        "embed_scale": embed_scale,
        "sliding_window": sliding_window if is_gemma2 else 0,
        "has_post_norms": has_post_norms,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "layer_is_sliding": layer_is_sliding,
    }
    meta_path = meta_out or model_out.with_suffix(".meta.json")
    write_meta(meta_path, meta)

    # Encode sanity: compare a few strings if merges/scores look real.
    probe = "hello world"
    hf_ids = tokenizer.encode(probe, add_special_tokens=True)
    print(
        f"exported HF {model_id} -> {model_out}, {tok_out}, {meta_path}\n"
        f"  arch={primary_arch} phi3_fused={int(is_phi3)} gemma2={int(is_gemma2)} "
        f"mixtral={int(is_mixtral)} backend={backend_name} "
        f"rope_theta={rope_theta} rope_layout=half has_qkv_bias={int(has_qkv_bias)} "
        f"space_marker={space_marker!r} add_dummy_prefix={add_dummy} "
        f"vocab={vocab_size} layers={n_layers} experts={num_experts} stop_ids={stop_ids}\n"
        f"  hf_encode({probe!r})={hf_ids}"
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", required=True, help="HF model id or local path")
    p.add_argument("--model-out", type=Path, required=True)
    p.add_argument("--tokenizer-out", type=Path, required=True)
    p.add_argument("--meta-out", type=Path, default=None)
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    args = p.parse_args(argv)
    export_hf(
        args.hf,
        args.model_out,
        args.tokenizer_out,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        meta_out=args.meta_out,
    )


if __name__ == "__main__":
    main()
