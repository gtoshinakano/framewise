# Qwen4 setup

Framewise uses Unsloth's Qwen4-35B-A3B UD-Q4_K_XL. Copy these three files into `/home/bytoshi/app-projects/video-analyzer/.models/qwen4-unsloth/` (or set `QWEN4_MODEL_DIR` to another host directory and recreate the worker):

- `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`
- `mmproj-BF16.gguf`

All three files are needed. Once the worker reports them available, select Qwen4 in Text engine and/or Visual engine. The worker checks for the files periodically. Image support and memory use must be verified after installation; no live inference has yet been tested with this quant. MTP is disabled by default.

The separate ROCm runtime is built with `scripts/build-llamacpp-qwen4.sh`; `--check` checks a completed build.
