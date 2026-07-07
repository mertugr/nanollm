#!/usr/bin/env python3
"""Render HF chat templates to a prompt file for nanollm generate --prompt-file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _hf_id_from_meta(meta_path: Path) -> str:
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    mid = data.get("model_id")
    if not mid:
        raise SystemExit(f"meta missing model_id: {meta_path}")
    return str(mid)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="HF model id or local path")
    src.add_argument("--meta", type=Path, help="path to model.meta.json (reads model_id + template)")
    p.add_argument("--messages-json", type=Path, default=None,
                   help='JSON list like [{"role":"user","content":"hi"}]')
    p.add_argument("--user", default=None, help="single user message (shortcut)")
    p.add_argument("--system", default=None, help="optional system message with --user")
    p.add_argument("--out", type=Path, default=None, help="output path (default: stdout)")
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--add-generation-prompt", action="store_true", default=True)
    args = p.parse_args()

    if args.messages_json is None and args.user is None:
        raise SystemExit("provide --messages-json or --user")

    from transformers import AutoTokenizer

    hf_id = args.hf or _hf_id_from_meta(args.meta)
    tok = AutoTokenizer.from_pretrained(
        hf_id, revision=args.revision, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    if args.messages_json is not None:
        messages = json.loads(args.messages_json.read_text(encoding="utf-8"))
    else:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.user})

    if not tok.chat_template:
        raise SystemExit("tokenizer has no chat_template; use --chat-family in nanollm chat instead")
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=args.add_generation_prompt
    )
    if args.out is None:
        print(text, end="")
    else:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote rendered chat prompt to {args.out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
