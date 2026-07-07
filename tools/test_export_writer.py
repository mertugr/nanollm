#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nanollm_format import NLLM_MAGIC, NTOK_MAGIC, write_model, write_tokenizer, write_meta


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
        td_path = Path(td)
        model_path = td_path / "m.nanollm"
        tok_path = td_path / "t.nllmtok"
        write_model(
            model_path,
            dim=dim, n_layers=layers_n, n_heads=2, n_kv_heads=2, vocab_size=vocab,
            ffn_dim=16, context_len=32, rope_theta=10000.0, norm_eps=1e-5,
            bos_id=1, eos_id=2, unk_id=0, tie_embeddings=True,
            tok_embeddings=emb, layers=[layer],
            final_norm=np.ones((dim,), dtype=np.float32), lm_head=None,
        )
        vocab_bytes = [f"t{i}".encode() for i in range(vocab)]
        vocab_bytes[0], vocab_bytes[1], vocab_bytes[2], vocab_bytes[3] = b"<unk>", b"<s>", b"</s>", "▁".encode()
        write_tokenizer(
            tok_path, vocab_bytes, bos_id=1, eos_id=2, unk_id=0,
            add_dummy_prefix=True, scores=[float(i) for i in range(vocab)],
        )
        write_meta(td_path / "m.meta.json", {
            "source": "test", "model_id": "test", "arch": "LlamaForCausalLM",
            "chat_family": "raw", "tokenizer_backend": "test", "add_bos": True,
            "add_dummy_prefix": True, "vocab_size": vocab, "bos_token_id": 1,
            "eos_token_id": 2, "unk_token_id": 0, "stop_token_ids": [2],
            "chat_template": None,
        })
        assert model_path.read_bytes()[:4] == NLLM_MAGIC
        assert tok_path.read_bytes()[:4] == NTOK_MAGIC
        assert (td_path / "m.meta.txt").is_file()
    print("test_export_writer: ok")


if __name__ == "__main__":
    main()
