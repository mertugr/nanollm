#!/usr/bin/env python3
"""Render HF chat templates to a prompt file for nanollm generate --prompt-file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", required=True)
    p.add_argument("--messages-json", type=Path, required=True,
                   help='JSON list like [{"role":"user","content":"hi"}]')
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--add-generation-prompt", action="store_true", default=True)
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        args.hf, revision=args.revision, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    messages = json.loads(args.messages_json.read_text(encoding="utf-8"))
    if not tok.chat_template:
        raise SystemExit("tokenizer has no chat_template; use --chat-family in nanollm chat instead")
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=args.add_generation_prompt
    )
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote rendered chat prompt to {args.out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
