#!/usr/bin/env python3
"""Strict HF parity checks for exported nanollm artifacts."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def _read_logits(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    n = int(np.frombuffer(raw[:8], dtype=np.uint64)[0])
    vals = np.frombuffer(raw[8:], dtype=np.float32)
    if vals.size != n:
        raise RuntimeError(f"logits size mismatch header={n} body={vals.size}")
    return vals


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=Path("./build/nanollm"))
    p.add_argument("--prompt", default="hello world")
    p.add_argument("--max-encode-mismatches", type=int, default=0)
    p.add_argument("--logit-atol", type=float, default=2e-2)
    p.add_argument("--logit-rtol", type=float, default=2e-2)
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--no-bos", action="store_true")
    args = p.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("hf_parity requires transformers/torch") from exc

    if not args.bin.is_file():
        raise SystemExit(f"nanollm binary not found: {args.bin}")

    # Prefer sidecar policy: if meta says add_bos=0, do not prefix BOS (Qwen2 etc.).
    meta_txt = args.model.with_name(args.model.name.replace(".nanollm", "") + ".meta.txt")
    if not meta_txt.is_file():
        meta_txt = Path(str(args.model).replace(".nanollm", ".meta.txt"))
    if meta_txt.is_file() and not args.no_bos:
        for line in meta_txt.read_text(encoding="utf-8").splitlines():
            if line.startswith("add_bos="):
                if line.split("=", 1)[1].strip() in ("0", "false", "False"):
                    args.no_bos = True
                break

    tokenizer = AutoTokenizer.from_pretrained(
        args.hf, revision=args.revision, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.hf,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.float32,
    )
    model.eval()

    add_special = not args.no_bos
    hf_ids = tokenizer.encode(args.prompt, add_special_tokens=add_special)
    encode_cmd = [str(args.bin), "encode", "--tokenizer", str(args.tokenizer), "--prompt", args.prompt]
    if args.no_bos:
        encode_cmd.append("--no-bos")
    nl_ids = [int(x) for x in _run(encode_cmd).split(",") if x]
    mismatches = sum(1 for a, b in zip(hf_ids, nl_ids) if a != b) + abs(len(hf_ids) - len(nl_ids))
    print(f"encode hf={hf_ids}")
    print(f"encode nl={nl_ids}")
    if mismatches > args.max_encode_mismatches:
        raise SystemExit(f"ENCODE PARITY FAIL mismatches={mismatches}")

    with torch.no_grad():
        input_ids = torch.tensor([hf_ids], dtype=torch.long)
        out = model(input_ids=input_ids)
        hf_logits = out.logits[0, -1].cpu().numpy().astype(np.float32)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        logits_path = Path(td) / "logits.bin"
        dump_cmd = [
            str(args.bin), "dump-logits",
            "--model", str(args.model),
            "--tokenizer", str(args.tokenizer),
            "--prompt", args.prompt,
            "--out", str(logits_path),
        ]
        if args.no_bos:
            dump_cmd.append("--no-bos")
        subprocess.run(dump_cmd, check=True)
        nl_logits = _read_logits(logits_path)

    if hf_logits.shape != nl_logits.shape:
        raise SystemExit(f"LOGIT SHAPE FAIL hf={hf_logits.shape} nl={nl_logits.shape}")
    max_abs = float(np.max(np.abs(hf_logits - nl_logits)))
    cos = float(
        np.dot(hf_logits, nl_logits)
        / (np.linalg.norm(hf_logits) * np.linalg.norm(nl_logits) + 1e-12)
    )
    hf_top = int(np.argmax(hf_logits))
    nl_top = int(np.argmax(nl_logits))
    print(f"logits max_abs={max_abs:.6g} cosine={cos:.6g} hf_top={hf_top} nl_top={nl_top}")
    if max_abs > args.logit_atol + args.logit_rtol * float(np.max(np.abs(hf_logits))):
        raise SystemExit(f"LOGIT PARITY FAIL max_abs={max_abs}")
    if hf_top != nl_top:
        raise SystemExit(f"TOP1 PARITY FAIL hf_top={hf_top} nl_top={nl_top}")
    print("hf_parity: PASS")


if __name__ == "__main__":
    main()
