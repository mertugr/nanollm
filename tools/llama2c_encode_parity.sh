#!/usr/bin/env bash
# L2C-3 helper: compare nanollm encode of a prompt to known llama2.c run.c ids.
# Full greedy token parity requires an instrumented run_parity binary; this checks
# the confirmed encode contract (L2C-1/L2C-2) permanently.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${NANOLLM_BIN:-$ROOT/build/nanollm}"
TOK="${1:-$ROOT/models/tiny/stories15M.nllmtok}"
PROMPT="${2:-Once upon a time}"
EXPECTED="${3:-1,9038,2501,263,931}"

if [[ ! -x "$BIN" ]]; then
  echo "missing nanollm binary at $BIN (build first)" >&2
  exit 2
fi
if [[ ! -f "$TOK" ]]; then
  echo "missing tokenizer $TOK (export with tools/export_checkpoint.py --llama2c ...)" >&2
  exit 2
fi

got="$("$BIN" encode --tokenizer "$TOK" --prompt "$PROMPT" | tr -d '\n')"
echo "prompt=$PROMPT"
echo "expected=$EXPECTED"
echo "got     =$got"
if [[ "$got" != "$EXPECTED" ]]; then
  echo "FAIL: encode mismatch vs llama2.c reference (L2C-1/L2C-2)" >&2
  exit 1
fi
echo "PASS: encode matches llama2.c reference ids"
