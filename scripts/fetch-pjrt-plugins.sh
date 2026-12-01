#!/usr/bin/env bash
# Puts the PJRT plugins into .cache/pjrt/.
#
# - CPU: downloads the prebuilt plugin that zml/pjrt-artifacts distributes
#   (x86-64 and AArch64 Linux, Apple silicon macOS).
# - CUDA: links to the plugin of the JAX installed in the uv environment .venv
#   (jax[cuda13], Linux).
#
# ruxla-pjrt looks here when RUXLA_PJRT_CPU_PLUGIN / RUXLA_PJRT_CUDA_PLUGIN are
# not set.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/.cache/pjrt"
mkdir -p "$dest"

cpu_release="manual-2026-09-08T13-23-00Z"
# Third-party builds: the checksum of each extracted plugin is pinned and
# checked (the same as in crates/ruxla-core/src/runtime/plugins.rs).
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    cpu_archive="pjrt-cpu_linux-amd64.tar.gz"
    cpu_file="libpjrt_cpu.so"
    cpu_sha256="edc5ecc1b13eceeba4b0c312a05efbfdd9bd0732040990024beacb64cc9c4569" ;;
  Linux-aarch64 | Linux-arm64)
    cpu_archive="pjrt-cpu_linux-arm64.tar.gz"
    cpu_file="libpjrt_cpu.so"
    cpu_sha256="a322e7983170881190d1a200e06ca4579945fe158587c4ad9f02f2be065c877f" ;;
  Darwin-arm64)
    cpu_archive="pjrt-cpu_darwin-arm64.tar.gz"
    cpu_file="libpjrt_cpu.dylib"
    cpu_sha256="b00d157f2ca7583f17b50ca5c1d6c13377262b4d72a1676c4837a674ca9f46a1" ;;
  *)
    echo "error: no prebuilt PJRT CPU plugin for $(uname -s) $(uname -m)" >&2
    exit 1 ;;
esac
cpu_url="https://github.com/zml/pjrt-artifacts/releases/download/$cpu_release/$cpu_archive"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

if [[ ! -f "$dest/$cpu_file" ]]; then
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  echo "downloading $cpu_url"
  curl -fsSL -o "$tmp/cpu.tar.gz" "$cpu_url"
  tar xzf "$tmp/cpu.tar.gz" -C "$tmp"
  mv "$tmp/$cpu_file" "$dest/$cpu_file"
fi
if [[ "$(sha256 "$dest/$cpu_file")" != "$cpu_sha256" ]]; then
  echo "error: checksum mismatch for $dest/$cpu_file; delete it and run this script again" >&2
  exit 1
fi
echo "cpu:  $dest/$cpu_file"

cuda_plugin="$(
  "$root/.venv/bin/python" -c \
    'import os, jax_plugins.xla_cuda13 as m; print(os.path.join(os.path.dirname(m.__file__), "xla_cuda_plugin.so"))' \
    2>/dev/null || true
)"
if [[ -n "$cuda_plugin" && -f "$cuda_plugin" ]]; then
  ln -sf "$cuda_plugin" "$dest/xla_cuda_plugin.so"
  echo "cuda: $dest/xla_cuda_plugin.so -> $cuda_plugin"
else
  echo "cuda: skipped (jax[cuda13] is not installed in .venv)"
fi
