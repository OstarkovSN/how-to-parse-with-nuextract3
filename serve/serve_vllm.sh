#!/usr/bin/env bash
# Serve numind/NuExtract3 on vLLM (OpenAI-compatible API) on a single GPU.
#
# Verified on immers.cloud flavor `teslaa10-1.4.16.60` (1x NVIDIA A10, 24 GB),
# Ubuntu 24.04 + CUDA image. Model is a ~4B Qwen3-VL multimodal VLM (~8 GB in
# bf16), so it fits comfortably on any >=16 GB Ampere-or-newer card
# (A10 / 3090 / 4090). Turing and <16 GB cards (2080Ti, 3080) are NOT suitable.
set -euo pipefail

VENV="${VENV:-$HOME/vllm-env}"
MODEL="${MODEL:-numind/NuExtract3}"
PORT="${PORT:-8000}"
# NuExtract3 pages fit in a small context; cap it to save KV-cache VRAM.
MAX_LEN="${MAX_LEN:-8192}"

# --- one-time install ---------------------------------------------------------
if [[ ! -d "$VENV" ]]; then
  echo "[serve] creating venv at $VENV"
  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  uv venv "$VENV" --python 3.12
  # torchvision is REQUIRED — the Qwen3-VL processor imports it at load time.
  uv pip install --python "$VENV/bin/python" vllm torchvision
fi

# --- serve --------------------------------------------------------------------
# --trust-remote-code: NuExtract3 ships a custom processor/config.
# --dtype bfloat16   : matches the reference recipe; enables FlashAttention-2.
# --limit-mm-per-prompt: one image per page keeps prefill bounded.
exec "$VENV/bin/vllm" serve "$MODEL" \
  --trust-remote-code \
  --dtype bfloat16 \
  --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --limit-mm-per-prompt '{"image": 1}'
