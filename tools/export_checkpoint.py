#!/usr/bin/env python3
"""Export llama2.c or Hugging Face Llama checkpoints into nanollm formats."""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from nanollm_format import (
    BACKEND_SCORE_BPE,
    ROPE_INTERLEAVED,
    transpose_out_in,
    write_meta,
    write_model,
    write_tokenizer,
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
    _ = take((seq_len, head_dim))
    lm_head = None if shared_classifier else transpose_out_in(take((vocab_size, dim)))

    layers = []
    for i in range(n_layers):
        layers.append(
            {
                "attn_norm": rms_att[i],
                "wq": transpose_out_in(wq[i]),
                "wk": transpose_out_in(wk[i]),
                "wv": transpose_out_in(wv[i]),
                "wo": transpose_out_in(wo[i]),
                "ffn_norm": rms_ffn[i],
                "w_gate": transpose_out_in(w1[i]),
                "w_up": transpose_out_in(w3[i]),
                "w_down": transpose_out_in(w2[i]),
            }
        )

    vocab, scores, _ = load_llama2c_tokenizer(tokenizer_bin, vocab_size)
    if b"\xe2\x96\x81" not in vocab and b" " not in vocab and "Ġ".encode("utf-8") not in vocab:
        raise RuntimeError("tokenizer missing a space marker piece (▁, ' ', or Ġ)")

    bos_id, eos_id, unk_id = 1, 2, 0
    write_model(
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
        rope_layout=ROPE_INTERLEAVED,
    )
    write_tokenizer(
        tok_out,
        vocab,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        add_dummy_prefix=True,
        scores=scores,
        backend=BACKEND_SCORE_BPE,
    )
    write_meta(
        model_out.with_suffix(".meta.json"),
        {
            "source": "llama2c",
            "model_id": str(bin_path),
            "arch": "LlamaForCausalLM",
            "chat_family": "raw",
            "tokenizer_backend": "llama2c_scores",
            "add_bos": True,
            "add_dummy_prefix": True,
            "vocab_size": vocab_size,
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "unk_token_id": unk_id,
            "stop_token_ids": [eos_id],
            "chat_template": None,
            "rope_theta": 10000.0,
            "rope_layout": "interleaved",
        },
    )
    print(f"exported llama2.c checkpoint -> {model_out} ({dim}d, {n_layers}L, vocab={vocab_size}) and {tok_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--llama2c", type=Path, help="Path to storiesXXM.bin")
    src.add_argument("--hf", type=str, help="Hugging Face model id/path")
    parser.add_argument("--tokenizer-bin", type=Path, help="llama2.c tokenizer.bin")
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--tokenizer-out", type=Path, required=True)
    parser.add_argument("--meta-out", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)

    if args.llama2c is not None:
        if args.tokenizer_bin is None:
            parser.error("--tokenizer-bin is required with --llama2c")
        export_llama2c(args.llama2c, args.tokenizer_bin, args.model_out, args.tokenizer_out)
        return

    from hf_export import export_hf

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
