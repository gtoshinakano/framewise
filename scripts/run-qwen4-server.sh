#!/usr/bin/env bash
# Start/stop the standalone Qwen4-35B llama-server on chopper (R9700) for omp/LAN use.
#
# Model:   /models/video-analyzer/qwen4-unsloth  (UD-Q4_K_XL; engram ~11 GiB lives in
#          host RAM via --lazy-mode on, MoE experts auto-placed by --fit)
# Runtime: /models/video-analyzer/llamacpp-qwen4 (ROCm gfx1201 build — scripts/build-llamacpp-qwen4.sh)
#
# GPU note: 32 GB VRAM cannot host this model AND the Framewise text engine (Qwen3.6)
# at once. Unload Qwen3.6 first:
#   curl -X PUT -H 'Content-Type: application/json' -d '{"loaded":false}' \
#     http://127.0.0.1:8080/api/local-text-model
# and reload it afterwards with {"loaded":true}.
#
# Superseded on chopper by the user unit qwen4-vulkan.service (Vulkan build, --device Vulkan0 -ngl 999):
# see docs/qwen4-setup.md "GPU placement". -ngl auto --fit decides from the VRAM free at start and can leave
# the whole model in host memory.
#
# Usage: run-qwen4-server.sh [start|stop|status]
set -euo pipefail

NAME=qwen4-chopper-server
IMAGE=framewise-inference-rocm:local
MODEL_DIR=/models/video-analyzer/qwen4-unsloth
RT_DIR=/models/video-analyzer/llamacpp-qwen4
KEY_FILE=/models/video-analyzer/qwen4-chopper.key
PORT=8087
CTX=262144

case "${1:-start}" in
start)
  [ -f "$KEY_FILE" ] || { echo "missing $KEY_FILE (generate: openssl rand -hex 32 > $KEY_FILE; chmod 600 $KEY_FILE)" >&2; exit 1; }
  [ -f "$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ] || { echo "model missing in $MODEL_DIR" >&2; exit 1; }
  [ -x "$RT_DIR/llama-server" ] || { echo "runtime missing in $RT_DIR (run scripts/build-llamacpp-qwen4.sh)" >&2; exit 1; }
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --network host \
    --device /dev/kfd --device /dev/dri --group-add "${VIDEO_GID:-44}" --group-add "${RENDER_GID:-991}" \
    -e QWEN4_API_KEY="$(cat "$KEY_FILE")" \
    -v "$MODEL_DIR":/models/qwen4-35b:ro \
    -v "$RT_DIR":/models/llamacpp-qwen4:ro \
    "$IMAGE" bash -lc 'exec env LD_LIBRARY_PATH=/models/llamacpp-qwen4 /models/llamacpp-qwen4/llama-server \
      -m /models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
      --alias qwen4-35b-a3b --host 0.0.0.0 --port '"$PORT"' --api-key "$QWEN4_API_KEY" \
      -ngl auto --fit on --fit-target 2048 -fa on --moe-cache-mib 2048 \
      -c '"$CTX"' -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
      --parallel 1 --jinja --no-context-shift --load-mode mmap --lazy-mode on \
      --mmproj /models/qwen4-35b/mmproj-BF16.gguf \
      --spec-type draft-mtp --spec-draft-n-max 2 \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0'
  echo "started '$NAME' — model load takes ~30-90s."
  echo "logs:  docker logs -f $NAME"
  echo "health: curl -s -H \"Authorization: Bearer \$(cat $KEY_FILE)\" http://127.0.0.1:$PORT/health"
  ;;
stop)
  if docker rm -f "$NAME" >/dev/null 2>&1; then echo "stopped '$NAME'"; else echo "'$NAME' not running"; fi
  ;;
status)
  docker ps --filter "name=$NAME" --format '{{.Names}}: {{.Status}}' | grep . || echo "'$NAME' not running"
  ;;
*)
  echo "usage: $0 [start|stop|status]" >&2; exit 2
  ;;
esac