#!/usr/bin/env bash
# Build with the CPU wheels, ship only their native runtimes.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux ]] || { echo "This bundle targets Linux." >&2; exit 1; }
packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
torch="$packages/torch/lib"
ort="$packages/onnxruntime"
if [[ ! -f "$torch/libtorch_cpu.so" || -f "$torch/libtorch_cuda.so" || -f "$torch/libtorch_hip.so" ]]; then
    echo "Activate a build environment with the CPU-only torch and onnxruntime wheels." >&2
    exit 1
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/wheel"
AWS_LC_SYS_USE_SYSTEM=0 APPLIO_PORTABLE=1 cargo build --locked --release --no-default-features --bin applio
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
out="$stage/applio-cli"
mkdir -p "$out"/{lib,licenses/torch,licenses/onnxruntime,bin}
cp "$CARGO_TARGET_DIR/release/applio" "$out/bin/"
cp "$torch"/{libtorch.so,libtorch_cpu.so,libc10.so,libgomp*.so*} "$out/lib/"
cp "$ort"/capi/libonnxruntime.so.* "$out/lib/libonnxruntime.so"
cp "$ort"/capi/libonnxruntime_providers_shared.so "$out/lib/"
cp -r "$packages"/torch-*.dist-info/licenses/. "$out/licenses/torch/"
cp "$ort"/{LICENSE,ThirdPartyNotices.txt} "$out/licenses/onnxruntime/"
cp LICENSE TERMS_OF_USE.md "$out/"
while read -r action file; do
    if [[ "$action" == include && "$file" == assets/fixtures/* ]]; then
        cp --parents "$file" "$out/"
    fi
done <MANIFEST.in
cat >"$out/applio" <<'LAUNCH'
#!/bin/bash
set -eu
base=$(cd -- "${BASH_SOURCE[0]%/*}" && pwd -P)
export LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export APPLIO_CODE_ROOT="$base"
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$base/lib/libonnxruntime.so}"
exec "$base/bin/applio" "$@"
LAUNCH
chmod +x "$out/applio"
PATH=/nonexistent "$out/applio" --version
tar -C "$stage" -czf "dist/applio-cli-linux-$(uname -m).tar.gz" applio-cli
