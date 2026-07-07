#!/usr/bin/env bash
# Export Qwen/Qwen2-0.5B-Instruct into nanollm formats and optional HF parity check.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/models/qwen2-0.5b-instruct}"
BIN="${NANOLLM_BIN:-$ROOT/build/nanollm}"
HF_ID="${HF_ID:-Qwen/Qwen2-0.5B-Instruct}"

mkdir -p "$OUT"
pip install -q -r "$ROOT/tools/requirements-export.txt"

python3 "$ROOT/tools/export_checkpoint.py" --hf "$HF_ID" \
  --model-out "$OUT/model.nanollm" \
  --tokenizer-out "$OUT/model.nllmtok"

echo "Exported to $OUT"
echo
echo "Parity (encode + last logits vs transformers):"
echo "  python3 tools/hf_parity.py --hf $HF_ID --model $OUT/model.nanollm --tokenizer $OUT/model.nllmtok --bin $BIN"
echo
echo "Instruct generate (HF chat template):"
echo "  python3 tools/hf_render_chat.py --meta $OUT/model.meta.json --user 'Hello' --out /tmp/qwen.txt"
echo "  $BIN generate --model $OUT/model.nanollm --tokenizer $OUT/model.nllmtok \\"
echo "    --prompt-file /tmp/qwen.txt --meta $OUT/model.meta.txt --no-bos --max-tokens 64 --temperature 0.7"
