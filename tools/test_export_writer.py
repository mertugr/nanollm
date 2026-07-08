#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nanollm_format import NLLM_MAGIC, NTOK_MAGIC, write_model, write_tokenizer, write_meta
from hf_export import (
    _split_phi3_layer_weights,
    _split_llama_like_layer_weights,
    _split_gemma2_layer_weights,
    _split_mixtral_layer_weights,
)


def test_write_formats() -> None:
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
        vocab_bytes[0], vocab_bytes[1], vocab_bytes[2], vocab_bytes[3] = (
            b"<unk>",
            b"<s>",
            b"</s>",
            "▁".encode(),
        )
        write_tokenizer(
            tok_path,
            vocab_bytes,
            bos_id=1,
            eos_id=2,
            unk_id=0,
            add_dummy_prefix=True,
            scores=[float(i) for i in range(vocab)],
        )
        write_meta(
            td_path / "m.meta.json",
            {
                "source": "test",
                "model_id": "test",
                "arch": "LlamaForCausalLM",
                "chat_family": "raw",
                "tokenizer_backend": "test",
                "add_bos": True,
                "add_dummy_prefix": True,
                "vocab_size": vocab,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "unk_token_id": 0,
                "stop_token_ids": [2],
                "chat_template": None,
            },
        )
        assert model_path.read_bytes()[:4] == NLLM_MAGIC
        assert tok_path.read_bytes()[:4] == NTOK_MAGIC
        assert (td_path / "m.meta.txt").is_file()
    print("test_export_writer: ok")


def test_phi3_fused_split() -> None:
    dim, n_heads, n_kv, ffn = 64, 8, 2, 128
    head = dim // n_heads
    q_dim = n_heads * head
    kv_dim = n_kv * head
    state: dict = {}
    qkv = np.random.randn(q_dim + 2 * kv_dim, dim).astype(np.float32)
    gate_up = np.random.randn(2 * ffn, dim).astype(np.float32)
    # Numpy-only: CI installs numpy; torch is optional for export tools.
    state["model.layers.0.self_attn.qkv_proj.weight"] = qkv
    state["model.layers.0.self_attn.o_proj.weight"] = np.random.randn(dim, dim).astype(np.float32)
    state["model.layers.0.mlp.gate_up_proj.weight"] = gate_up
    state["model.layers.0.mlp.down_proj.weight"] = np.random.randn(dim, ffn).astype(np.float32)
    state["model.layers.0.input_layernorm.weight"] = np.ones(dim, np.float32)
    state["model.layers.0.post_attention_layernorm.weight"] = np.ones(dim, np.float32)
    layer = _split_phi3_layer_weights(state, 0, dim, q_dim, kv_dim, ffn)
    assert layer["wq"].shape == (dim, q_dim)
    assert layer["wk"].shape == (dim, kv_dim)
    assert layer["wv"].shape == (dim, kv_dim)
    assert layer["w_gate"].shape == (dim, ffn)
    assert layer["w_up"].shape == (dim, ffn)
    assert layer["w_down"].shape == (ffn, dim)
    assert np.allclose(layer["wq"], qkv[:q_dim].T)
    assert np.allclose(layer["wk"], qkv[q_dim : q_dim + kv_dim].T)
    assert np.allclose(layer["wv"], qkv[q_dim + kv_dim :].T)
    assert np.allclose(layer["w_gate"], gate_up[:ffn].T)
    assert np.allclose(layer["w_up"], gate_up[ffn:].T)
    try:
        _split_llama_like_layer_weights(state, 0, dim, q_dim, kv_dim, ffn, False)
        raise AssertionError("expected KeyError for llama path on phi3 keys")
    except KeyError:
        pass
    print("test_phi3_fused_split: ok")


def test_gemma2_split() -> None:
    dim, n_heads, n_kv, ffn = 32, 4, 2, 64
    head = dim // n_heads
    q_dim, kv_dim = n_heads * head, n_kv * head
    state = {
        "model.layers.0.self_attn.q_proj.weight": np.random.randn(q_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": np.random.randn(kv_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": np.random.randn(kv_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": np.random.randn(dim, q_dim).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.random.randn(ffn, dim).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": np.random.randn(ffn, dim).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": np.random.randn(dim, ffn).astype(np.float32),
        "model.layers.0.input_layernorm.weight": np.ones(dim, np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones(dim, np.float32) * 0.5,
        "model.layers.0.pre_feedforward_layernorm.weight": np.ones(dim, np.float32) * 0.25,
        "model.layers.0.post_feedforward_layernorm.weight": np.ones(dim, np.float32) * 0.125,
    }
    layer = _split_gemma2_layer_weights(state, 0, dim, q_dim, kv_dim, ffn)
    assert layer["post_attn_norm"].shape == (dim,)
    assert layer["post_ffn_norm"].shape == (dim,)
    assert layer["ffn_norm"].shape == (dim,)
    assert np.allclose(layer["post_attn_norm"], 0.5)
    assert layer["w_gate"].shape == (dim, ffn)
    print("test_gemma2_split: ok")


def test_mixtral_split() -> None:
    dim, n_heads, n_kv, ffn, E = 32, 4, 2, 64, 4
    head = dim // n_heads
    q_dim, kv_dim = n_heads * head, n_kv * head
    state = {
        "model.layers.0.self_attn.q_proj.weight": np.random.randn(q_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": np.random.randn(kv_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": np.random.randn(kv_dim, dim).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": np.random.randn(dim, q_dim).astype(np.float32),
        "model.layers.0.input_layernorm.weight": np.ones(dim, np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones(dim, np.float32),
        "model.layers.0.mlp.gate.weight": np.random.randn(E, dim).astype(np.float32),
        "model.layers.0.mlp.experts.gate_up_proj": np.random.randn(E, 2 * ffn, dim).astype(np.float32),
        "model.layers.0.mlp.experts.down_proj": np.random.randn(E, dim, ffn).astype(np.float32),
    }
    layer = _split_mixtral_layer_weights(state, 0, dim, q_dim, kv_dim, ffn, E)
    assert layer["moe_router"].shape == (dim, E)
    assert len(layer["expert_w_gate"]) == E
    assert layer["expert_w_gate"][0].shape == (dim, ffn)
    assert layer["expert_w_down"][0].shape == (ffn, dim)
    print("test_mixtral_split: ok")


if __name__ == "__main__":
    test_write_formats()
    test_phi3_fused_split()
    test_gemma2_split()
    test_mixtral_split()
