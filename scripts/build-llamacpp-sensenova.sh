#!/usr/bin/env bash
# Build the llama.cpp server that runs SenseNova-Loop-9B (architecture `sensenova_loop`) for the R9700 (gfx1201).
#
#   scripts/build-llamacpp-sensenova.sh            # build into .models/llamacpp-sensenova (LLAMACPP_SENSENOVA_DIR)
#   scripts/build-llamacpp-sensenova.sh --check    # only run the self-check on an existing build
#
# The architecture is not in mainline llama.cpp. The installed files (Harsha001/SenseNova-Loop-9B-ROCmFPX, Q8_0_ROCMFPX) load only in
# the ROCmFPX fork (HarshaVardhan3002/ROCmFPX: its own sensenova_loop and the ROCMFPX weight types, with HIP kernels for them),
# pinned here. Override with SENSENOVA_LLAMACPP_REF=<full sha>. The official GGUF and PR ggml-org/llama.cpp#32588 use other GGUF keys;
# a HIP build of that PR hung on the R9700 on 2026-11-30 (no token after the prompt), see AGENTS.md.
#
# Flags beside the defaults: GGML_HIP_GRAPHS=OFF (mainline turned HIP graphs on; this model's graph has ~14k nodes per token,
# and graphs were on in the build that hung), GGML_CUDA_FORCE_MMQ=ON (as the fork's own RDNA4 build script), no Vulkan.
#
# Why a container: the host's glibc (2.43) is newer than the inference worker's (Debian trixie, 2.41), so a binary built on the
# host may not start in the worker. The build runs in a throwaway container of the worker's own dependency image
# (framewise-inference-rocm:deps: same glibc, same ROCm 7.14.1 SDK as its PyTorch), without GPU devices: it only compiles.
# The result is self-contained like .models/llamacpp-runtime: llama-server plus the ROCm libraries it loads and the rocBLAS and
# hipBLASLt kernel files for gfx1201, found through LD_LIBRARY_PATH (the worker sets it to the binary's folder).
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ref="${SENSENOVA_LLAMACPP_REF:-5442b0714b2eb3acc86cd8a57a5dd42ce1919c91}"
repo='https://github.com/HarshaVardhan3002/ROCmFPX.git'
rocm_version='7.14.1'
amd_index='https://repo.amd.com/rocm/whl-multi-arch/'
gpu_target="${SENSENOVA_GPU_TARGET:-gfx1201}"
image="${SENSENOVA_BUILD_IMAGE:-framewise-inference-rocm:deps}"
out_dir="${LLAMACPP_SENSENOVA_DIR:-$project_dir/.models/llamacpp-sensenova}"
work_dir="$project_dir/.models/src"
src_dir="$work_dir/llama.cpp-rocmfpx"
build_dir="$work_dir/llama.cpp-rocmfpx-build"
pip_cache="$work_dir/pip-cache"
partial="$out_dir.partial"

self_check() {
  local dir="$1"
  echo "Self-check of $dir (no GPU devices)"
  docker run --rm --network none --entrypoint bash -v "$dir:/rt:ro" "$image" -c '
    set -e
    missing=$(LD_LIBRARY_PATH=/rt ldd /rt/llama-server | grep "not found" || true)
    if [ -n "$missing" ]; then echo "Missing libraries:"; echo "$missing"; exit 1; fi
    LD_LIBRARY_PATH=/rt /rt/llama-server --version 2>&1 | tail -n 4
    LD_LIBRARY_PATH=/rt /rt/llama-server --help 2>&1 | grep -q -- "--mmproj" || { echo "llama-server has no --mmproj"; exit 1; }
    LD_LIBRARY_PATH=/rt /rt/llama-server --help 2>&1 | grep -q -- "--reasoning-budget" || { echo "llama-server has no --reasoning-budget"; exit 1; }
    LD_LIBRARY_PATH=/rt /rt/llama-server --help 2>&1 | grep -q -- "--spec-type" || { echo "llama-server has no --spec-type"; exit 1; }
    echo "Self-check passed"'
}

if [[ "${1:-}" == '--check' ]]; then
  self_check "$out_dir"
  exit 0
fi

command -v docker >/dev/null || { echo 'docker is required' >&2; exit 1; }
if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "Building $image first"
  (cd "$project_dir" && docker compose -f compose.yml -f compose.inference.rocm.yml --profile build-base build inference-deps)
fi

# 1. Source at the pinned commit.
mkdir -p "$work_dir" "$build_dir" "$pip_cache"
if [[ ! -d "$src_dir/.git" ]]; then
  git init -q "$src_dir"
  git -C "$src_dir" remote add origin "$repo"
fi
if ! git -C "$src_dir" cat-file -e "$ref^{commit}" 2>/dev/null; then
  echo "Fetching llama.cpp $ref"
  git -C "$src_dir" fetch -q --depth 1 origin "$ref"
fi
git -C "$src_dir" -c advice.detachedHead=false checkout -q --detach "$ref"
head="$(git -C "$src_dir" rev-parse HEAD)"
[[ "$head" == "$ref" ]] || { echo "Checked out $head, expected $ref" >&2; exit 1; }
echo "llama.cpp source at $head"

# 2. Build and bundle inside the worker's dependency image.
rm -rf "$partial"
mkdir -p "$partial"
docker run --rm -i --entrypoint bash \
  -e REF="$ref" -e ROCM_VERSION="$rocm_version" -e AMD_INDEX="$amd_index" -e GPU_TARGET="$gpu_target" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e PIP_CACHE_DIR=/pip-cache -e TMPDIR=/tmp \
  -v "$src_dir:/src:ro" -v "$build_dir:/build" -v "$partial:/out" -v "$pip_cache:/pip-cache" \
  "$image" -s <<'IN_CONTAINER'
set -euo pipefail
# The files must belong to the host user also when the build fails (the image's TMPDIR=/data/tmp does not exist here: TMPDIR=/tmp above).
trap 'chown -R "$HOST_UID:$HOST_GID" /out /build /pip-cache' EXIT
chown -R root:root /pip-cache  # pip as root ignores a cache it does not own (and downloads the SDK again); the trap gives it back
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build file >/dev/null
python -m pip install -q --extra-index-url "$AMD_INDEX" "rocm[devel]==$ROCM_VERSION"
rocm-sdk init >/dev/null
git config --global --add safe.directory /src  # the source belongs to the host user; without this llama-server reports 'commit unknown'
root="$(rocm-sdk path --root)"
export ROCM_PATH="$root" HIP_PATH="$root" HIPCXX="$root/lib/llvm/bin/clang++" PATH="$root/bin:$root/lib/llvm/bin:$PATH"
device_lib="$(find -L "$root" -name 'oclc_abi_version_400.bc' -print -quit 2>/dev/null || true)"
if [ -n "$device_lib" ]; then export HIP_DEVICE_LIB_PATH="$(dirname "$device_lib")"; fi
echo "ROCm SDK $ROCM_VERSION at $root"

cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DGGML_HIP=ON -DGPU_TARGETS="$GPU_TARGET" -DCMAKE_HIP_ARCHITECTURES="$GPU_TARGET" -DBUILD_SHARED_LIBS=OFF \
  -DGGML_HIP_GRAPHS=OFF -DGGML_CUDA_FORCE_MMQ=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build /build --target llama-server -j "$(nproc)"

server=/build/bin/llama-server
cp "$server" /out/llama-server
libdirs="$root/lib:$root/lib/rocm_sysdeps/lib:$root/lib/llvm/lib"
# Every library the server and the libraries HIP and rocBLAS open at run time need, outside the system's own folders.
bundle() {
  LD_LIBRARY_PATH="$libdirs" ldd "$1" | awk '/=> \// {print $3}' | while read -r lib; do
    case "$lib" in /lib/*|/usr/lib/*|/lib64/*|/usr/lib64/*) continue ;; esac
    name="$(basename "$lib")"
    [ -e "/out/$name" ] && continue
    cp -L "$lib" "/out/$name"
  done
}
bundle "$server"
for pattern in 'libamd_comgr.so*' 'libhipblaslt.so*' 'librocroller.so*' 'libroctx64.so*'; do
  for lib in $(find "$root/lib" -maxdepth 1 -name "$pattern"); do
    # Keep the version symlinks as links (librocroller alone is 465 MB); each pattern also matches the file they point to.
    [ -e "/out/$(basename "$lib")" ] || [ -L "/out/$(basename "$lib")" ] || cp -P "$lib" "/out/$(basename "$lib")"
    bundle "$lib"
  done
done
# Any library still present twice under two names becomes a link to one copy.
( cd /out && for name in *.so*; do
    [ -L "$name" ] && continue
    for other in *.so*; do
      if [ "$other" != "$name" ] && [ ! -L "$other" ] && [ "${other#"$name"}" != "$other" ] && cmp -s "$name" "$other"; then ln -sf "$name" "$other"; fi
    done
  done )
# Kernel files rocBLAS and hipBLASLt look up beside their own library: only this GPU's and the architecture-free ones.
for kind in rocblas hipblaslt; do
  if [ -d "$root/lib/$kind/library" ]; then
    mkdir -p "/out/$kind/library"
    find -L "$root/lib/$kind/library" -maxdepth 1 -type f \( -name "*$GPU_TARGET*" -o ! -name '*gfx*' \) -exec cp -L {} "/out/$kind/library/" \;
    # hipBLASLt keeps its kernels in one folder per architecture (library/gfx1201/).
    if [ -d "$root/lib/$kind/library/$GPU_TARGET" ]; then cp -rL "$root/lib/$kind/library/$GPU_TARGET" "/out/$kind/library/"; fi
  fi
done
{
  echo "llama.cpp: HarshaVardhan3002/ROCmFPX at $REF"
  echo "ROCm SDK: $ROCM_VERSION (pip rocm[devel]), target $GPU_TARGET, built in the inference worker's dependency image"
  echo "Flags: GGML_HIP_GRAPHS=OFF GGML_CUDA_FORCE_MMQ=ON GGML_HIP_ROCWMMA_FATTN=OFF GGML_VULKAN=OFF"
  echo "Built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  LD_LIBRARY_PATH=/out /out/llama-server --version 2>&1 | tail -n 4
} > /out/BUILD_INFO
IN_CONTAINER

# 3. Check it, then put it in place in one rename.
self_check "$partial"
if [[ -d "$out_dir" ]]; then
  rm -rf "$out_dir.previous"
  mv "$out_dir" "$out_dir.previous"
fi
mv "$partial" "$out_dir"
cat "$out_dir/BUILD_INFO"
echo "Installed in $out_dir ($(du -sh "$out_dir" | cut -f1)). Recreate the inference worker to mount it."
