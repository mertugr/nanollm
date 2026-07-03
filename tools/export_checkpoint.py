#!/usr/bin/env python3
"""Export small Llama-arch checkpoints into nanollm runtime formats.

Primary path (no transformers required):
  Karpathy llama2.c .bin weights + tokenizer.bin -> .nanollm + .nllmtok

Optional:
  --hf MODEL_ID requires transformers/safetensors/sentencepiece.

Weight layout in .nanollm is [in_features, out_features] for row-vector matmul.
llama2.c stores matmul weights as [out, in]; we transpose on export.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np

NLLM_MAGIC = b"NLLM"
NLLM_VERSION = 1
NTOK_MAGIC = b"NTOK"
NTOK_VERSION = 2
MAX_DIMS = 4


def _write_tensor(out: BinaryIO, array: np.ndarray) -> None:
    arr = np.ascontiguousarray(array.astype(np.float32, copy=False))
    if arr.ndim == 0 or arr.ndim > MAX_DIMS:
        raise ValueError(f"unsupported tensor rank {arr.ndim}")
    out.write(struct.pack("<I", arr.ndim))
    dims = list(arr.shape) + [0] * (MAX_DIMS - arr.ndim)
    out.write(struct.pack("<" + "q" * MAX_DIMS, *dims))
    out.write(struct.pack("<q", arr.size))
    out.write(arr.tobytes(order="C"))


def _write_model(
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
) -> None:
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
        _write_tensor(out, tok_embeddings)
        for layer in layers:
            for key in (
                "attn_norm",
                "wq",
                "wk",
                "wv",
                "wo",
                "ffn_norm",
                "w_gate",
                "w_up",
                "w_down",
            ):
                _write_tensor(out, layer[key])
        _write_tensor(out, final_norm)
        if tie_embeddings:
            out.write(struct.pack("<B", 1))
        else:
            out.write(struct.pack("<B", 0))
            assert lm_head is not None
            _write_tensor(out, lm_head)


def _write_tokenizer(
    path: Path,
    vocab: list[bytes],
    scores: list[float],
    *,
    bos_id: int,
    eos_id: int,
    unk_id: int,
    add_dummy_prefix: bool,
    merges: Iterable[tuple[int, int]] = (),
) -> None:
    merges = list(merges)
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
        out.write(struct.pack("<I", len(merges)))
        for left, right in merges:
            out.write(struct.pack("<II", left, right))
        out.write(struct.pack("<B", 1 if scores else 0))
        if scores:
            out.write(np.asarray(scores, dtype=np.float32).tobytes(order="C"))


def _transpose_out_in(weight: np.ndarray) -> np.ndarray:
    """llama2.c [out, in] -> nanollm [in, out]."""
    if weight.ndim != 2:
        raise ValueError("expected rank-2 weight")
    return np.ascontiguousarray(weight.T)



def export_llama2c(bin_path: Path, tokenizer_bin: Path, model_out: Path, tok_out: Path) -> None:
    raw = bin_path.read_bytes()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("<7i", raw[:28])
    shared_classifier = True
    if vocab_size < 0:
        vocab_size = -vocab_size
        shared_classifier = False

    floats = np.frombuffer(raw, dtype=np.float32, offset=28)
    off = 0
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(np.prod(shape))
        if off + n > floats.size:
            raise RuntimeError(f"weight parse overrun at {shape}: off={off} need={n} size={floats.size}")
        chunk = np.ascontiguousarray(floats[off : off + n].reshape(shape))
        off += n
        return chunk

    tok_embeddings = take((vocab_size, dim))
    rms_att = take((n_layers, dim))
    wq = take((n_layers, dim, dim))
    wk = take((n_layers, dim, kv_dim))
    wv = take((n_layers, dim, kv_dim))
    wo = take((n_layers, dim, dim))
    rms_ffn = take((n_layers, dim))
    w1 = take((n_layers, hidden_dim, dim))
    w2 = take((n_layers, dim, hidden_dim))
    w3 = take((n_layers, hidden_dim, dim))
    final_norm = take((dim,))
    _ = take((seq_len, head_dim))  # precomputed rope freqs in llama2.c export
    lm_head = None if shared_classifier else _transpose_out_in(take((vocab_size, dim)))

    layers: list[dict[str, np.ndarray]] = []
    for i in range(n_layers):
        layers.append(
            {
                "attn_norm": rms_att[i],
                "wq": _transpose_out_in(wq[i]),
                "wk": _transpose_out_in(wk[i]),
                "wv": _transpose_out_in(wv[i]),
                "wo": _transpose_out_in(wo[i]),
                "ffn_norm": rms_ffn[i],
                "w_gate": _transpose_out_in(w1[i]),
                "w_up": _transpose_out_in(w3[i]),
                "w_down": _transpose_out_in(w2[i]),
            }
        )

    vocab, scores, _max_token_length = load_llama2c_tokenizer(tokenizer_bin, vocab_size)
    if b"\xe2\x96\x81" not in vocab and b" " not in vocab and "Ġ".encode("utf-8") not in vocab:
        raise RuntimeError("tokenizer missing a space marker piece (▁, ' ', or Ġ)")

    bos_id, eos_id, unk_id = 1, 2, 0
    _write_model(
        model_out,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        ffn_dim=hidden_dim,
        context_len=seq_len,
        rope_theta=10000.0,
        norm_eps=1e-5,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        tie_embeddings=shared_classifier,
        tok_embeddings=tok_embeddings,
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
    )
    _write_tokenizer(
        tok_out,
        vocab,
        scores,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        add_dummy_prefix=True,
    )
    print(
        f"exported llama2.c checkpoint -> {model_out} ({dim}d, {n_layers}L, vocab={vocab_size}) and {tok_out}"
    )


def load_llama2c_tokenizer(path: Path, vocab_size: int) -> tuple[list[bytes], list[float], int]:
    raw = path.read_bytes()
    max_token_length = struct.unpack_from("<i", raw, 0)[0]
    off = 4
    vocab: list[bytes] = []
    scores: list[float] = []
    for _ in range(vocab_size):
        score = struct.unpack_from("<f", raw, off)[0]
        off += 4
        length = struct.unpack_from("<i", raw, off)[0]
        off += 4
        piece = raw[off : off + length]
        off += length
        vocab.append(piece)
        scores.append(score)
    return vocab, scores, max_token_length


def export_hf(model_id: str, model_out: Path, tok_out: Path) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "HF export requires transformers and torch. Install tools/requirements-export.txt extras."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()
    cfg = model.config
    state = model.state_dict()

    def t(key: str) -> np.ndarray:
        return state[key].detach().cpu().numpy()

    dim = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    vocab_size = int(cfg.vocab_size)
    ffn_dim = int(cfg.intermediate_size)
    context_len = int(getattr(cfg, "max_position_embeddings", 2048))
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    norm_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))

    tok_embeddings = t("model.embed_tokens.weight")
    layers = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        layers.append(
            {
                "attn_norm": t(f"{p}.input_layernorm.weight"),
                "wq": _transpose_out_in(t(f"{p}.self_attn.q_proj.weight")),
                "wk": _transpose_out_in(t(f"{p}.self_attn.k_proj.weight")),
                "wv": _transpose_out_in(t(f"{p}.self_attn.v_proj.weight")),
                "wo": _transpose_out_in(t(f"{p}.self_attn.o_proj.weight")),
                "ffn_norm": t(f"{p}.post_attention_layernorm.weight"),
                "w_gate": _transpose_out_in(t(f"{p}.mlp.gate_proj.weight")),
                "w_up": _transpose_out_in(t(f"{p}.mlp.up_proj.weight")),
                "w_down": _transpose_out_in(t(f"{p}.mlp.down_proj.weight")),
            }
        )
    final_norm = t("model.norm.weight")
    lm_head = None if tie else _transpose_out_in(t("lm_head.weight"))

    vocab = []
    scores = []
    for i in range(vocab_size):
        piece = tokenizer.convert_ids_to_tokens(i)
        if piece is None:
            piece = f"<unk_{i}>"
        # transformers may return str already decoded
        if isinstance(piece, bytes):
            vocab.append(piece)
        else:
            vocab.append(piece.encode("utf-8"))
        scores.append(float(i))

    # Prefer sentencepiece marker if present in pieces; else GPT-2 marker.
    joined = b"\n".join(vocab)
    add_dummy = b"\xe2\x96\x81" in joined  # ▁
    bos = int(getattr(tokenizer, "bos_token_id", 1) or 1)
    eos = int(getattr(tokenizer, "eos_token_id", 2) or 2)
    unk = int(getattr(tokenizer, "unk_token_id", 0) or 0)

    _write_model(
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
        tok_embeddings=tok_embeddings,
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
    )
    _write_tokenizer(
        tok_out,
        vocab,
        scores,
        bos_id=bos,
        eos_id=eos,
        unk_id=unk,
        add_dummy_prefix=add_dummy,
    )
    print(f"exported HF model {model_id} -> {model_out} and {tok_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--llama2c", type=Path, help="Path to storiesXXM.bin")
    src.add_argument("--hf", type=str, help="Hugging Face model id/path")
    parser.add_argument("--tokenizer-bin", type=Path, help="llama2.c tokenizer.bin")
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--tokenizer-out", type=Path, required=True)
    args = parser.parse_args()

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)

    if args.llama2c is not None:
        if args.tokenizer_bin is None:
            parser.error("--tokenizer-bin is required with --llama2c")
        export_llama2c(args.llama2c, args.tokenizer_bin, args.model_out, args.tokenizer_out)
    else:
        export_hf(args.hf, args.model_out, args.tokenizer_out)


if __name__ == "__main__":
    main()
