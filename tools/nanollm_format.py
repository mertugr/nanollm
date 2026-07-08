#!/usr/bin/env python3
"""Binary writers for .nanollm / .nllmtok / .meta.txt sidecars."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np

NLLM_MAGIC = b"NLLM"
NLLM_VERSION = 7
NTOK_MAGIC = b"NTOK"
NTOK_VERSION = 4
MAX_DIMS = 4
META_VERSION = 1
# TokenizerBackend
BACKEND_MERGE_LITERAL = 0
BACKEND_SCORE_BPE = 1
BACKEND_GPT2_BYTE_BPE = 2
# RopeLayout
ROPE_INTERLEAVED = 0
ROPE_HALF = 1


def transpose_out_in(weight: np.ndarray) -> np.ndarray:
    if weight.ndim != 2:
        raise ValueError("expected rank-2 weight")
    return np.ascontiguousarray(weight.T)


def write_tensor(out: BinaryIO, array: np.ndarray) -> None:
    arr = np.ascontiguousarray(array.astype(np.float32, copy=False))
    if arr.ndim == 0 or arr.ndim > MAX_DIMS:
        raise ValueError(f"unsupported tensor rank {arr.ndim}")
    out.write(struct.pack("<I", arr.ndim))
    dims = list(arr.shape) + [0] * (MAX_DIMS - arr.ndim)
    out.write(struct.pack("<" + "q" * MAX_DIMS, *dims))
    out.write(struct.pack("<q", arr.size))
    out.write(arr.tobytes(order="C"))


def write_model(
    path: Path,
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    vocab_size: int,
    ffn_dim: int,
    context_len: int,
    rope_theta: float,
    norm_eps: float,
    bos_id: int,
    eos_id: int,
    unk_id: int,
    tie_embeddings: bool,
    tok_embeddings: np.ndarray,
    layers: list[dict[str, np.ndarray]],
    final_norm: np.ndarray,
    lm_head: np.ndarray | None,
    rope_layout: int = 0,  # 0=interleaved, 1=half (HF)
    weight_format: int = 0,  # 0=f32
    has_qkv_bias: bool = False,
    rope_scaling_type: int = 0,  # 0 default 1 linear 2 dynamic 3 yarn
    rope_scaling_factor: float = 1.0,
    rope_original_max_pos: int = 0,
    rope_beta_fast: float = 32.0,
    rope_beta_slow: float = 1.0,
    rope_attention_factor: float = 0.0,
    rope_mscale: float = 0.0,
    rope_mscale_all_dim: float = 0.0,
    rope_yarn_truncate: bool = True,
    rope_long_factor: list[float] | None = None,
    rope_short_factor: list[float] | None = None,
    # v7
    head_dim_explicit: int = 0,
    rms_norm_style: int = 0,  # 0 llama, 1 gemma (1+w)
    hidden_act: int = 0,  # 0 silu, 1 gelu_tanh
    query_pre_attn_scalar: float = 0.0,
    attn_logit_softcap: float = 0.0,
    final_logit_softcap: float = 0.0,
    embed_scale: float = 1.0,
    sliding_window: int = 0,
    has_post_norms: bool = False,
    num_experts: int = 0,
    num_experts_per_tok: int = 0,
    layer_is_sliding: list[int] | None = None,
) -> None:
    if tok_embeddings.shape != (vocab_size, dim):
        raise ValueError(
            f"tok_embeddings shape {tok_embeddings.shape} != ({vocab_size}, {dim})"
        )
    if not tie_embeddings:
        if lm_head is None or lm_head.shape != (dim, vocab_size):
            raise ValueError("lm_head must have shape [dim, vocab_size] when not tied")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(NLLM_MAGIC)
        out.write(struct.pack("<I", NLLM_VERSION))
        out.write(
            struct.pack(
                "<7q2f3qB",
                dim,
                n_layers,
                n_heads,
                n_kv_heads,
                vocab_size,
                ffn_dim,
                context_len,
                float(rope_theta),
                float(norm_eps),
                bos_id,
                eos_id,
                unk_id,
                1 if tie_embeddings else 0,
            )
        )
        out.write(struct.pack("<B", int(rope_layout) & 0xFF))
        out.write(struct.pack("<B", int(weight_format) & 0xFF))
        out.write(struct.pack("<B", 1 if has_qkv_bias else 0))
        out.write(struct.pack("<B", int(rope_scaling_type) & 0xFF))
        out.write(struct.pack("<f", float(rope_scaling_factor)))
        out.write(struct.pack("<q", int(rope_original_max_pos)))
        out.write(struct.pack("<f", float(rope_beta_fast)))
        out.write(struct.pack("<f", float(rope_beta_slow)))
        out.write(struct.pack("<f", float(rope_attention_factor)))
        out.write(struct.pack("<f", float(rope_mscale)))
        out.write(struct.pack("<f", float(rope_mscale_all_dim)))
        out.write(struct.pack("<B", 1 if rope_yarn_truncate else 0))
        lf = list(rope_long_factor or [])
        sf = list(rope_short_factor or [])
        out.write(struct.pack("<I", len(lf)))
        if lf:
            out.write(np.asarray(lf, dtype=np.float32).tobytes(order="C"))
        out.write(struct.pack("<I", len(sf)))
        if sf:
            out.write(np.asarray(sf, dtype=np.float32).tobytes(order="C"))
        # v7 arch block
        out.write(struct.pack("<q", int(head_dim_explicit)))
        out.write(struct.pack("<B", int(rms_norm_style) & 0xFF))
        out.write(struct.pack("<B", int(hidden_act) & 0xFF))
        out.write(struct.pack("<f", float(query_pre_attn_scalar)))
        out.write(struct.pack("<f", float(attn_logit_softcap)))
        out.write(struct.pack("<f", float(final_logit_softcap)))
        out.write(struct.pack("<f", float(embed_scale)))
        out.write(struct.pack("<q", int(sliding_window)))
        out.write(struct.pack("<B", 1 if has_post_norms else 0))
        out.write(struct.pack("<q", int(num_experts)))
        out.write(struct.pack("<q", int(num_experts_per_tok)))
        slide = list(layer_is_sliding or [])
        out.write(struct.pack("<I", len(slide)))
        if slide:
            out.write(bytes(int(x) & 0xFF for x in slide))
        write_tensor(out, tok_embeddings)
        for layer in layers:
            for key in ("attn_norm", "wq", "wk", "wv"):
                write_tensor(out, layer[key])
            if has_qkv_bias:
                for key in ("bq", "bk", "bv"):
                    write_tensor(out, layer[key])
            write_tensor(out, layer["wo"])
            if has_post_norms:
                write_tensor(out, layer["post_attn_norm"])
            write_tensor(out, layer["ffn_norm"])
            if num_experts > 0:
                write_tensor(out, layer["moe_router"])
                for e in range(num_experts):
                    write_tensor(out, layer["expert_w_gate"][e])
                    write_tensor(out, layer["expert_w_up"][e])
                    write_tensor(out, layer["expert_w_down"][e])
            else:
                for key in ("w_gate", "w_up", "w_down"):
                    write_tensor(out, layer[key])
            if has_post_norms:
                write_tensor(out, layer["post_ffn_norm"])
        write_tensor(out, final_norm)
        if tie_embeddings:
            out.write(struct.pack("<B", 1))
        else:
            out.write(struct.pack("<B", 0))
            write_tensor(out, lm_head)


def write_tokenizer(
    path: Path,
    vocab: list[bytes],
    *,
    bos_id: int,
    eos_id: int,
    unk_id: int,
    add_dummy_prefix: bool,
    merges: Iterable[tuple[int, int]] = (),
    scores: list[float] | None = None,
    backend: int = BACKEND_MERGE_LITERAL,
    special_ids: Iterable[int] | None = None,
) -> None:
    merges_list = list(merges)
    if not merges_list and not scores:
        raise ValueError("tokenizer export requires merges or scores")
    if scores is not None and len(scores) != len(vocab):
        raise ValueError("scores length must match vocab")
    # Default specials: bos/eos/unk + known control pieces + angle-bracket controls.
    if special_ids is None:
        specials = {int(bos_id), int(eos_id), int(unk_id)}
        known = {
            b"<pad>", b"<unk>", b"<s>", b"</s>",
            b"<|begin_of_text|>", b"<|end_of_text|>",
            b"<|im_start|>", b"<|im_end|>", b"<|eot_id|>",
            b"<|start_header_id|>", b"<|end_header_id|>",
        }
        for i, piece in enumerate(vocab):
            if piece in known:
                specials.add(i)
            elif (
                len(piece) >= 3
                and piece[:1] == b"<"
                and piece[-1:] == b">"
                and not (piece.startswith(b"<0x") and len(piece) == 6)
            ):
                specials.add(i)
        special_ids_list = sorted(specials)
    else:
        special_ids_list = sorted({int(x) for x in special_ids})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(NTOK_MAGIC)
        out.write(struct.pack("<I", NTOK_VERSION))
        out.write(struct.pack("<q", bos_id))
        out.write(struct.pack("<q", eos_id))
        out.write(struct.pack("<q", unk_id))
        out.write(struct.pack("<B", 1 if add_dummy_prefix else 0))
        out.write(struct.pack("<I", len(vocab)))
        for piece in vocab:
            if len(piece) > 0xFFFF:
                raise ValueError("vocab piece too long")
            out.write(struct.pack("<H", len(piece)))
            out.write(piece)
        out.write(struct.pack("<I", len(merges_list)))
        for left, right in merges_list:
            out.write(struct.pack("<II", left, right))
        out.write(struct.pack("<B", 0 if not scores else 1))
        if scores:
            out.write(np.asarray(scores, dtype=np.float32).tobytes(order="C"))
        out.write(struct.pack("<B", int(backend) & 0xFF))
        # v4 special id list
        out.write(struct.pack("<I", len(special_ids_list)))
        for sid in special_ids_list:
            out.write(struct.pack("<q", int(sid)))


def _meta_paths(path: Path) -> tuple[Path, Path, Path]:
    """Return (meta.json, meta.txt, chat_template.jinja) paths."""
    path = Path(path)
    if path.name.endswith(".meta.json"):
        stem = path.name[: -len(".meta.json")]
        base = path.with_name(stem)
    elif path.suffix == ".json":
        base = path.with_suffix("")
    else:
        base = path
    return (
        base.with_name(base.name + ".meta.json"),
        base.with_name(base.name + ".meta.txt"),
        base.with_name(base.name + ".chat_template.jinja"),
    )


def write_meta(path: Path, meta: dict) -> None:
    json_path, txt_path, jinja_path = _meta_paths(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["meta_version"] = META_VERSION
    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"nanollm_meta_v{META_VERSION}"]
    for key in (
        "source", "model_id", "arch", "chat_family", "tokenizer_backend",
        "add_bos", "add_dummy_prefix", "vocab_size", "bos_token_id", "eos_token_id",
        "unk_token_id", "pad_token_id", "rope_layout", "default_system",
    ):
        if key in meta and meta[key] is not None:
            val = meta[key]
            if isinstance(val, bool):
                val = 1 if val else 0
            lines.append(f"{key}={val}")
    stops = meta.get("stop_token_ids") or []
    lines.append("stop_token_ids=" + ",".join(str(int(x)) for x in stops))
    specials = meta.get("special_token_ids") or []
    if specials:
        lines.append("special_token_ids=" + ",".join(str(int(x)) for x in specials))
    lines.append("has_chat_template=1" if meta.get("chat_template") else "has_chat_template=0")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if meta.get("chat_template"):
        jinja_path.write_text(meta["chat_template"], encoding="utf-8")
