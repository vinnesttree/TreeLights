#!/usr/bin/env bash
# Build the kernels for WebAssembly (wasm32-unknown-unknown, no imports): see WASM.md.
#   ./build_wasm.sh  ->  wasm/treelights_native.wasm
# Needs the target once: rustup target add wasm32-unknown-unknown.
set -euo pipefail
cd "$(dirname "$0")"
CARGO_PROFILE_RELEASE_STRIP=symbols CARGO_PROFILE_RELEASE_PANIC=abort \
    cargo build --release --target wasm32-unknown-unknown --no-default-features --features wasm
mkdir -p wasm
out=wasm/treelights_native.wasm
cp target/wasm32-unknown-unknown/release/treelights_native.wasm "$out"
echo "$out: $(wc -c <"$out") bytes, $(gzip -9c "$out" | wc -c) gzipped"
