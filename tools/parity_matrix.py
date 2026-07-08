#!/usr/bin/env python3
"""Real-model / synthetic parity matrix for nanollm.

Runs available checks and prints a markdown table. Missing deps or artifacts
are reported as SKIP (exit 0 unless a check FAIL).

Checks:
  - synthetic_cli: write-synthetic + encode + generate
  - unit_export: tools/test_export_writer.py
  - llama2c_encode: tools/llama2c_encode_parity.sh (if stories15M present)
  - hf_tiny_*: tools/hf_parity.py for listed tiny HF models (if transformers installed)

Usage:
  python3 tools/parity_matrix.py --bin ./build/nanollm
  python3 tools/parity_matrix.py --bin ./build/nanollm --json /tmp/parity.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Row:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""


def run(cmd: list[str], timeout: int = 300, env: dict | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            timeout=timeout,
            env=env,
        )
        # Synthetic generate may emit non-UTF8 token bytes on stdout.
        out = (p.stdout or b"").decode("utf-8", errors="replace") + (
            p.stderr or b""
        ).decode("utf-8", errors="replace")
        return p.returncode, out.strip()
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def has_transformers() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def check_synthetic_cli(bin_path: str) -> Row:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        m = td_path / "m.nanollm"
        t = td_path / "t.nllmtok"
        code, out = run(
            [bin_path, "write-synthetic", "--model-out", str(m), "--tokenizer-out", str(t),
             "--dim", "32", "--layers", "1"]
        )
        if code != 0:
            return Row("synthetic_cli", "FAIL", out[-500:])
        code, out = run([bin_path, "encode", "--tokenizer", str(t), "--prompt", "hello you"])
        if code != 0:
            return Row("synthetic_cli", "FAIL", "encode: " + out[-300:])
        code, out = run(
            [bin_path, "generate", "--model", str(m), "--tokenizer", str(t),
             "--prompt", "hello you", "--max-tokens", "4", "--temperature", "0"]
        )
        if code != 0:
            return Row("synthetic_cli", "FAIL", "generate: " + out[-300:])
        return Row("synthetic_cli", "PASS", "encode+generate ok")


def check_export_writer() -> Row:
    code, out = run([sys.executable, str(ROOT / "tools/test_export_writer.py")])
    if code != 0:
        return Row("unit_export", "FAIL", out[-500:])
    return Row("unit_export", "PASS", "export writer ok")


def check_llama2c() -> Row:
    tok = ROOT / "models/tiny/stories15M.nllmtok"
    if not tok.is_file():
        return Row("llama2c_encode", "SKIP", "no models/tiny/stories15M.nllmtok")
    script = ROOT / "tools/llama2c_encode_parity.sh"
    code, out = run(["bash", str(script)], timeout=60)
    if code != 0:
        return Row("llama2c_encode", "FAIL", out[-500:])
    return Row("llama2c_encode", "PASS", "stories15M encode contract")


def check_hf_parity(bin_path: str, model_id: str, name: str) -> Row:
    if not has_transformers():
        return Row(name, "SKIP", "transformers/torch not installed")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        m = td_path / "m.nanollm"
        t = td_path / "t.nllmtok"
        code, out = run(
            [
                sys.executable,
                str(ROOT / "tools/hf_export.py"),
                "--hf",
                model_id,
                "--model-out",
                str(m),
                "--tokenizer-out",
                str(t),
            ],
            timeout=600,
        )
        if code != 0:
            return Row(name, "FAIL", f"export: {out[-400:]}")
        code, out = run(
            [
                sys.executable,
                str(ROOT / "tools/hf_parity.py"),
                "--hf",
                model_id,
                "--model",
                str(m),
                "--tokenizer",
                str(t),
                "--bin",
                bin_path,
            ],
            timeout=600,
        )
        if code != 0 or "hf_parity: PASS" not in out:
            return Row(name, "FAIL", out[-500:])
        # Extract max_abs if present
        detail = "hf_parity PASS"
        for line in out.splitlines():
            if "max_abs=" in line:
                detail = line.strip()
                break
        return Row(name, "PASS", detail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default=str(ROOT / "build/nanollm"))
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--skip-hf", action="store_true", help="skip HuggingFace tiny parity rows")
    args = ap.parse_args()
    bin_path = args.bin
    if not Path(bin_path).is_file():
        print(f"error: binary not found: {bin_path}", file=sys.stderr)
        return 2

    rows: list[Row] = []
    rows.append(check_synthetic_cli(bin_path))
    rows.append(check_export_writer())
    rows.append(check_llama2c())

    if not args.skip_hf:
        hf_models = [
            ("hf_tiny_llama", "hf-internal-testing/tiny-random-LlamaForCausalLM"),
            ("hf_tiny_gemma2", "hf-internal-testing/tiny-random-Gemma2ForCausalLM"),
            ("hf_tiny_mixtral", "hf-internal-testing/tiny-random-MixtralForCausalLM"),
        ]
        for name, mid in hf_models:
            rows.append(check_hf_parity(bin_path, mid, name))

    # Markdown table
    print("| check | status | detail |")
    print("|-------|--------|--------|")
    fails = 0
    for r in rows:
        detail = r.detail.replace("|", "\\|").replace("\n", " ")[:120]
        print(f"| {r.name} | **{r.status}** | {detail} |")
        if r.status == "FAIL":
            fails += 1

    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    print(f"\n{sum(1 for r in rows if r.status=='PASS')} pass, "
          f"{sum(1 for r in rows if r.status=='SKIP')} skip, {fails} fail")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
