#!/usr/bin/env bash
# Build an instrumented snapshot, never edit the checkout or the shipping crates.
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
mkdir -p "$root/target"
work=$(mktemp -d "$root/target/blood.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export BLOOD_CPU=native BLOOD_JOBS=2
blood --version
rustc -Vv
git rev-parse HEAD
blood check
blood test --release
blood build --release --opt 3 --emit staticlib -o "$work/libkernels.a"
git -C "$root" archive HEAD | tar -x -C "$work"
# Preserve the original functions and dispatch only in this benchmark binary.
patch_kernel() {
    local file=$work/crates/ironrdp-$1/src/$2.rs
    grep -q "^$3 fn $4(" "$file"
    sed "s/^$3 fn $4(/fn rust_$4(/" "$file" > "$file.new"
    cat "$2.rs" >> "$file.new"
    mv "$file.new" "$file"
}
patch_kernel graphics dwt pub decode
patch_kernel egfx avc444 'pub(crate)' convert_row
# Reuse the existing portable SIMD dependency for the Rust row comparison.
echo 'pub use wide;' >> "$work/crates/ironrdp-graphics/src/lib.rs"
export CARGO_TARGET_DIR="$root/target/blood-build"
export RUSTFLAGS='-C target-cpu=native'
(cd "$work" && cargo build -q -j 2 --release --locked -p ironrdp-graphics -p ironrdp-egfx -p ironrdp-pdu -p rfx-decode-fixtures)
libs=$CARGO_TARGET_DIR/release
rustc --edition 2024 -C opt-level=3 -C target-cpu=native bench.rs -o "$work/bench" \
    -L "dependency=$libs/deps" -L "native=$work" -l static=kernels \
    --extern "ironrdp_graphics=$libs/libironrdp_graphics.rlib" \
    --extern "ironrdp_egfx=$libs/libironrdp_egfx.rlib" \
    --extern "ironrdp_pdu=$libs/libironrdp_pdu.rlib" \
    --extern "rfx_decode_fixtures=$libs/librfx_decode_fixtures.rlib"
"$work/bench"
