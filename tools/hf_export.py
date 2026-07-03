#!/usr/bin/env python3
"""Strong Hugging Face -> nanollm export for LlamaForCausalLM checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nanollm_format import transpose_out_in, write_meta, write_model, write_tokenizer

SUPPORTED_ARCH = {"LlamaForCausalLM"}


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


def _detect_space_marker(vocab: list[bytes]) -> str:
    if "▁".encode("utf-8") in vocab:
        return "▁"
    if b" " in vocab:
        return " "
    if "Ġ".encode("utf-8") in vocab:
        return "Ġ"
    raise ValueError("exported vocab missing space marker (▁/' '/Ġ)")


def _infer_add_dummy_prefix(tokenizer, vocab: list[bytes], merges: list, scores: list[float] | None) -> bool:
    if getattr(tokenizer, "add_prefix_space", False):
        return True
    marker = _detect_space_marker(vocab)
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
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    norm_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    if not tie and "lm_head.weight" not in state:
        tie = True

    layers = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        layers.append(
            {
                "attn_norm": tensor(f"{p}.input_layernorm.weight"),
                "wq": transpose_out_in(tensor(f"{p}.self_attn.q_proj.weight")),
                "wk": transpose_out_in(tensor(f"{p}.self_attn.k_proj.weight")),
                "wv": transpose_out_in(tensor(f"{p}.self_attn.v_proj.weight")),
                "wo": transpose_out_in(tensor(f"{p}.self_attn.o_proj.weight")),
                "ffn_norm": tensor(f"{p}.post_attention_layernorm.weight"),
                "w_gate": transpose_out_in(tensor(f"{p}.mlp.gate_proj.weight")),
                "w_up": transpose_out_in(tensor(f"{p}.mlp.up_proj.weight")),
                "w_down": transpose_out_in(tensor(f"{p}.mlp.down_proj.weight")),
            }
        )
        head_dim = dim // n_heads
        kv_dim = n_kv_heads * head_dim
        if layers[-1]["wq"].shape != (dim, dim):
            raise ValueError(f"layer {i} wq shape {layers[-1]['wq'].shape}")
        if layers[-1]["wk"].shape != (dim, kv_dim):
            raise ValueError(f"layer {i} wk shape {layers[-1]['wk'].shape} expected {(dim, kv_dim)}")

    final_norm = tensor("model.norm.weight")
    lm_head = None if tie else transpose_out_in(tensor("lm_head.weight"))

    vocab = _ordered_vocab(tokenizer, vocab_size)
    piece_to_id = {p: i for i, p in enumerate(vocab)}
    tok_json = _load_tokenizer_json(model_id, revision)
    merges: list[tuple[int, int]] = []
    scores: list[float] | None = _scores_from_sentencepiece(tokenizer, vocab_size)
    backend = "unknown"
    if tok_json and (tok_json.get("model") or {}).get("merges"):
        merges = _merges_from_tokenizer_json(tok_json, piece_to_id)
        backend = "hf_bpe_merges"
        scores = None
    elif scores is not None:
        backend = "sentencepiece_scores"
        merges = []
    else:
        # Last resort: rank scores by token id so runtime can use score BPE weakly.
        backend = "fallback_id_scores"
        scores = [float(-i) for i in range(vocab_size)]
        merges = []
        print(
            "warning: no merges/spm scores found; using fallback id scores (encode parity may be weak)",
            file=sys.stderr,
        )

    space_marker = _detect_space_marker(vocab)
    add_dummy = _infer_add_dummy_prefix(tokenizer, vocab, merges, scores)
    bos = int(getattr(tokenizer, "bos_token_id", None) or getattr(cfg, "bos_token_id", 1) or 0)
    eos = int(getattr(tokenizer, "eos_token_id", None) or getattr(cfg, "eos_token_id", 2) or 0)
    unk = int(getattr(tokenizer, "unk_token_id", None) or 0)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is not None and int(pad) < 0:
        pad = None

    stop_ids = [eos]
    if pad is not None and int(pad) >= 0 and int(pad) != unk:
        stop_ids.append(int(pad))
    for piece in (b"<|eot_id|>", b"<|end_of_text|>", b"</s>", b"<|im_end|>"):
        idx = piece_to_id.get(piece)
        if idx is not None and idx != unk:
            stop_ids.append(idx)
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
    )

    meta = {
        "source": "huggingface",
        "model_id": model_id,
        "revision": revision,
        "arch": (getattr(cfg, "architectures", None) or ["LlamaForCausalLM"])[0],
        "chat_family": _infer_chat_family(model_id, tokenizer),
        "tokenizer_backend": backend,
        "space_marker": space_marker,
        "add_bos": True,
        "add_dummy_prefix": add_dummy,
        "vocab_size": vocab_size,
        "bos_token_id": bos,
        "eos_token_id": eos,
        "unk_token_id": unk,
        "pad_token_id": pad,
        "stop_token_ids": stop_ids,
        "chat_template": getattr(tokenizer, "chat_template", None),
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": rope_theta,
        "norm_eps": norm_eps,
        "tie_embeddings": tie,
    }
    meta_path = meta_out or model_out.with_suffix(".meta.json")
    write_meta(meta_path, meta)

    # Encode sanity: compare a few strings if merges/scores look real.
    probe = "hello world"
    hf_ids = tokenizer.encode(probe, add_special_tokens=True)
    print(
        f"exported HF {model_id} -> {model_out}, {tok_out}, {meta_path}\n"
        f"  backend={backend} space_marker={space_marker!r} add_dummy_prefix={add_dummy} "
        f"vocab={vocab_size} layers={n_layers} stop_ids={stop_ids}\n"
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
