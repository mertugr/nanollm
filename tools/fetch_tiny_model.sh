#!/usr/bin/env bash
# Download Karpathy tinyllama stories checkpoints (Llama-2 arch, very small).
set -euo pipefail
OUT_DIR=${1:-models/tiny}
mkdir -p "$OUT_DIR"
BASE_WEIGHTS=https://huggingface.co/karpathy/tinyllamas/resolve/main
BASE_TOK=https://github.com/karpathy/llama2.c/raw/master

MODEL_NAME=${MODEL_NAME:-stories15M}
echo "Fetching ${MODEL_NAME}.bin and tokenizer.bin into ${OUT_DIR}"
curl -L --fail -o "${OUT_DIR}/${MODEL_NAME}.bin" "${BASE_WEIGHTS}/${MODEL_NAME}.bin"
curl -L --fail -o "${OUT_DIR}/tokenizer.bin" "${BASE_TOK}/tokenizer.bin"
echo "Done. Export with:"
echo "  python3 tools/export_checkpoint.py --llama2c ${OUT_DIR}/${MODEL_NAME}.bin \\"
echo "      --tokenizer-bin ${OUT_DIR}/tokenizer.bin \\"
echo "      --model-out ${OUT_DIR}/${MODEL_NAME}.nanollm \\"
echo "      --tokenizer-out ${OUT_DIR}/${MODEL_NAME}.nllmtok"
