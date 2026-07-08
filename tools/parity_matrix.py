#!/usr/bin/env python3
"""Real-model / synthetic parity matrix for nanollm.

Runs available checks and prints a markdown table. Missing deps or artifacts
are reported as SKIP (exit 0 unless a check FAIL).

Checks:
  - synthetic_cli: write-synthetic + encode + generate
  - unit_export: tools/test_export_writer.py
  - llama2c_encode: tools/llama2c_encode_parity.sh (if stories15M present)
  - hf_*: tools/hf_parity.py for listed HF models (if transformers installed)

Usage:
  python3 tools/parity_matrix.py --bin ./build/nanollm
  python3 tools/parity_matrix.py --bin ./build/nanollm --real
  python3 tools/parity_matrix.py --bin ./build/nanollm --real --only qwen2,smollm2
  python3 tools/parity_matrix.py --bin ./build/nanollm --json /tmp/parity.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# CI / quick: tiny-random HF fixtures (small download, not production weights).
TINY_HF_MODELS: list[tuple[str, str]] = [
    ("hf_tiny_llama", "hf-internal-testing/tiny-random-LlamaForCausalLM"),
    ("hf_tiny_gemma2", "hf-internal-testing/tiny-random-Gemma2ForCausalLM"),
    ("hf_tiny_mixtral", "hf-internal-testing/tiny-random-MixtralForCausalLM"),
]

# Public real checkpoints (export + encode + last-token logits vs transformers).
# Keys are short aliases for --only.
REAL_HF_MODELS: list[tuple[str, str, str]] = [
    # (row name, HF model id, cache subdir under models/)
    ("hf_qwen2_0.5b", "Qwen/Qwen2-0.5B-Instruct", "qwen2-0.5b-instruct"),
    ("hf_smollm2_360m", "HuggingFaceTB/SmolLM2-360M-Instruct", "smollm2-360m-instruct"),
    ("hf_phi3_mini_4k", "microsoft/Phi-3-mini-4k-instruct", "phi3-mini-4k-instruct"),
]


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


def ensure_stories15m() -> bool:
    """Fetch+export stories15M if missing. Returns True if tokenizer is ready."""
    tok = ROOT / "models/tiny/stories15M.nllmtok"
    if tok.is_file():
        return True
    script = ROOT / "tools/fetch_tiny_model.sh"
    if not script.is_file():
        return False
    code, _ = run(["bash", str(script), str(ROOT / "models/tiny")], timeout=300)
    if code != 0:
        return False
    bin_path = ROOT / "models/tiny/stories15M.bin"
    tok_bin = ROOT / "models/tiny/tokenizer.bin"
    if not bin_path.is_file() or not tok_bin.is_file():
        return False
    code, _ = run(
        [
            sys.executable,
            str(ROOT / "tools/export_checkpoint.py"),
            "--llama2c",
            str(bin_path),
            "--tokenizer-bin",
            str(tok_bin),
            "--model-out",
            str(ROOT / "models/tiny/stories15M.nanollm"),
            "--tokenizer-out",
            str(tok),
        ],
        timeout=120,
    )
    return code == 0 and tok.is_file()


def check_llama2c(*, fetch: bool = False) -> Row:
    tok = ROOT / "models/tiny/stories15M.nllmtok"
    if not tok.is_file():
        if fetch:
            if not ensure_stories15m():
                return Row("llama2c_encode", "SKIP", "could not fetch/export stories15M")
        else:
            return Row("llama2c_encode", "SKIP", "no models/tiny/stories15M.nllmtok")
    script = ROOT / "tools/llama2c_encode_parity.sh"
    code, out = run(["bash", str(script)], timeout=60)
    if code != 0:
        return Row("llama2c_encode", "FAIL", out[-500:])
    return Row("llama2c_encode", "PASS", "stories15M encode contract")


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)


def check_hf_parity(
    bin_path: str,
    model_id: str,
    name: str,
    *,
    cache_dir: Path | None = None,
    export_timeout: int = 600,
    parity_timeout: int = 600,
) -> Row:
    if not has_transformers():
        return Row(name, "SKIP", "transformers/torch not installed")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        m = cache_dir / "model.nanollm"
        t = cache_dir / "model.nllmtok"
        need_export = not (m.is_file() and t.is_file())
        cleanup = None
    else:
        td = tempfile.TemporaryDirectory()
        cleanup = td
        td_path = Path(td.name)
        m = td_path / "m.nanollm"
        t = td_path / "t.nllmtok"
        need_export = True

    try:
        if need_export:
            print(f"  export {model_id} ...", flush=True)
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
                timeout=export_timeout,
            )
            if code != 0:
                return Row(name, "FAIL", f"export: {out[-400:]}")
        else:
            print(f"  reuse cache {cache_dir}", flush=True)

        print(f"  parity {model_id} ...", flush=True)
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
            timeout=parity_timeout,
        )
        if code != 0 or "hf_parity: PASS" not in out:
            return Row(name, "FAIL", out[-500:])
        detail = "hf_parity PASS"
        for line in out.splitlines():
            if "max_abs=" in line:
                detail = line.strip()
                break
        return Row(name, "PASS", detail)
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def _match_only(name: str, model_id: str, only: set[str] | None) -> bool:
    if not only:
        return True
    hay = f"{name} {model_id}".lower()
    return any(key.lower() in hay for key in only)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default=str(ROOT / "build/nanollm"))
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--skip-hf", action="store_true", help="skip HuggingFace parity rows")
    ap.add_argument(
        "--real",
        action="store_true",
        help="use public real checkpoints (Qwen2-0.5B, SmolLM2-360M, Phi-3-mini) instead of tiny-random",
    )
    ap.add_argument(
        "--only",
        default="",
        help="comma-separated name/id substrings to filter HF models (e.g. qwen2,phi3)",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "models",
        help="directory for real-model export cache (default: models/)",
    )
    ap.add_argument(
        "--fetch-stories",
        action="store_true",
        help="download+export stories15M if missing (for llama2c_encode)",
    )
    ap.add_argument(
        "--no-base",
        action="store_true",
        help="skip synthetic_cli / unit_export / llama2c rows",
    )
    args = ap.parse_args()
    bin_path = args.bin
    if not Path(bin_path).is_file():
        print(f"error: binary not found: {bin_path}", file=sys.stderr)
        return 2

    only = {x.strip() for x in args.only.split(",") if x.strip()} or None

    rows: list[Row] = []
    if not args.no_base:
        rows.append(check_synthetic_cli(bin_path))
        rows.append(check_export_writer())
        rows.append(check_llama2c(fetch=args.fetch_stories or args.real))

    if not args.skip_hf:
        if args.real:
            for name, mid, sub in REAL_HF_MODELS:
                if not _match_only(name, mid, only):
                    continue
                cache = Path(args.cache_dir) / sub
                # Real models: long export (weights) + parity (full f32 HF forward).
                rows.append(
                    check_hf_parity(
                        bin_path,
                        mid,
                        name,
                        cache_dir=cache,
                        export_timeout=3600,
                        parity_timeout=3600,
                    )
                )
        else:
            for name, mid in TINY_HF_MODELS:
                if not _match_only(name, mid, only):
                    continue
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
