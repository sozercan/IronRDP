# Blood graphics experiment

Run `benches/blood/run.sh` from a clean IronRDP checkout with the pinned Rust toolchain, Blood 0.0.28 and Clang on PATH. Run on an otherwise idle machine. On Linux, `taskset -c 5 benches/blood/run.sh` also pins the run to one logical CPU. The benchmark is for little-endian x86-64 and Apple Silicon.

The script builds the codecs from `git archive HEAD` under `target/`, with two dispatch functions appended only to that snapshot. It compiles Rust and Blood for the host CPU and links one executable. No product build depends on Blood. The single-threaded benchmark includes dispatch in all variants and one native call per Blood plane or row. `rust` is the existing code (already `wide` SIMD for DWT), `wide` is a second Rust implementation for AVC, and `blood` is explicit SIMD with the same input and output buffers.

The harness checks 1,024 DWT planes, all 16,777,216 possible YUV triples, short rows, complete RemoteFX images and full and cropped AVC output against Rust. Any mismatch or Blood trap aborts the run. The checks establish parity for these inputs, not general codec conformance.

Each workload rotates backend order, drops six warm-up rounds and reports the median and nearest-rank p95 of 60 samples in nanoseconds per operation. Batched samples are means, not individual-operation tail latencies.

- `dwt`: one 64×64 luma plane, 64 per sample. Restore the coefficients outside the timer.
- `rfx`: one complete 1920×1080 RLGR3 frame using the existing fixtures and session decoder, including the flat-plane shortcut.
- `row`: one expanded YUV row to RGBA, 512 per sample.
- `avc`: one decoded picture region to RGBA, including chroma processing. Full frames are 1920×1080 or 3840×2160, one per sample. Crops are 255×127 at (7, 3), 64 per sample. The output allocation is reused.

These are synthetic CPU workloads, not H.264 bitstream decode, network, compositor or display measurements.
