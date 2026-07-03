#!/usr/bin/env python3
"""Strict offline checks for export writers (no network, no full checkpoint)."""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_checkpoint import _write_model, _write_tokenizer, NLLM_MAGIC, NTOK_MAGIC


def main() -> None:
    dim, vocab, layers_n = 8, 16, 1
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((vocab, dim), dtype=np.float32)
    layer = {
        "attn_norm": np.ones((dim,), dtype=np.float32),
        "wq": rng.standard_normal((dim, dim), dtype=np.float32),
        "wk": rng.standard_normal((dim, dim), dtype=np.float32),
        "wv": rng.standard_normal((dim, dim), dtype=np.float32),
        "wo": rng.standard_normal((dim, dim), dtype=np.float32),
        "ffn_norm": np.ones((dim,), dtype=np.float32),
        "w_gate": rng.standard_normal((dim, 16), dtype=np.float32),
        "w_up": rng.standard_normal((dim, 16), dtype=np.float32),
        "w_down": rng.standard_normal((16, dim), dtype=np.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        model_path = Path(td) / "m.nanollm"
        tok_path = Path(td) / "t.nllmtok"
        _write_model(
            model_path,
            dim=dim,
            n_layers=layers_n,
            n_heads=2,
            n_kv_heads=2,
            vocab_size=vocab,
            ffn_dim=16,
            context_len=32,
            rope_theta=10000.0,
            norm_eps=1e-5,
            bos_id=1,
            eos_id=2,
            unk_id=0,
            tie_embeddings=True,
            tok_embeddings=emb,
            layers=[layer],
            final_norm=np.ones((dim,), dtype=np.float32),
            lm_head=None,
        )
        vocab_bytes = [f"t{i}".encode() for i in range(vocab)]
        vocab_bytes[0] = b"<unk>"
        vocab_bytes[1] = b"<s>"
        vocab_bytes[2] = b"</s>"
        vocab_bytes[3] = "▁".encode("utf-8")
        scores = [float(i) for i in range(vocab)]
        _write_tokenizer(
            tok_path,
            vocab_bytes,
            scores,
            bos_id=1,
            eos_id=2,
            unk_id=0,
            add_dummy_prefix=True,
        )
        raw = model_path.read_bytes()
        assert raw[:4] == NLLM_MAGIC
        assert struct.unpack_from("<I", raw, 4)[0] == 1
        tok_raw = tok_path.read_bytes()
        assert tok_raw[:4] == NTOK_MAGIC
        assert struct.unpack_from("<I", tok_raw, 4)[0] == 2
    print("test_export_writer: ok")


if __name__ == "__main__":
    main()
