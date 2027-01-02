[![crates.io](https://img.shields.io/crates/v/rusty_erasure.svg)](https://crates.io/crates/rusty_erasure)
[![docs.rs](https://img.shields.io/docsrs/rusty_erasure)](https://docs.rs/rusty_erasure)
[![CI](https://github.com/remade-with-rust/rusty_erasure/actions/workflows/ci.yml/badge.svg)](https://github.com/remade-with-rust/rusty_erasure/actions)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![remade with rust](https://img.shields.io/badge/remade--with--rust-portfolio-orange.svg)](https://github.com/remade-with-rust)

### In The Wild with 82,686 Active Installs

FREE RAG Converter Online -- <a href="https://RAGconverter.com">RAGconverter.com</a>

# rusty_erasure

Intel [ISA-L](https://github.com/intel/isa-l)'s **erasure coding**, rebuilt in
pure **Rust**, and **up to 1.5× faster than Intel's own hand-written AVX2-GFNI
assembly** at encoding. Same bytes out, no C, no NASM, no GPL. A matrix-flexible
GF(2^8) **Reed-Solomon** engine with encode, incremental update and first-class
recovery, plus RAID-6 P+Q, and it validates the parameters ISA-L leaves
undefined.

## ⚡ The headline

- **We beat Intel's assembly on every encode we timed from 1,500 bytes up**:
  **1.43×** on the standard (10,4) × 64 KiB stripe, **1.50×** at 1 MiB, and
  **1.52×** on 1,500-byte shards, a length that is not a multiple of any vector
  width. Same silicon, same core, interleaved runs.
- **Recovery plans in 167 nanoseconds.** Lose 2 shards of a (10,4) stripe and the
  decode matrix is ready **9.4× sooner** than ISA-L's; lose 4 of a (20,8) and it
  is **30×**. We solve for what was lost, not for the whole stripe.
- **RAID-6 checking at nearly twice ISA-L's speed**: `pq_check` **1.94×**,
  `xor_check` **1.30×**.
- **Less work, not just faster work.** A (10,4) × 4 KiB encode retires 16,992
  instructions to ISA-L's 22,265. The counter that says so is
  [in the repo](tools/bench/ir/README.md), so you can check.
- **We publish the cells we lose, too.** Update, rebuild and P+Q generation tie;
  RAID xor generation and 32-byte shards trail. They are all
  [in the table](#performance-interleaved-pinned).
- **Byte-identical to ISA-L**, proven rather than asserted: **902/902**
  full-grid configurations, **65,536/65,536** GF products, **1470/1470**
  exhaustive loss patterns.
- **The whole engine runs in a browser.** SIMD128 kernels, no server and no C
  toolchain — something no C erasure library offers.
- **Misuse is a typed error, never undefined behaviour.** ISA-L documents that
  callers are responsible; here every entry point validates and returns a
  `Result`.
- **Complete across the matrix**: encode, incremental update, first-class
  recovery and RAID-6 P+Q, each accelerated on x86-64 (SSSE3 / AVX2 /
  AVX2-GFNI), aarch64 NEON and wasm SIMD128 — the same code path proven
  byte-identical on all three.
- **Evidence, not adjectives**: fourteen Kani proofs over the arithmetic the
  `unsafe` rests on, ASan fuzzing on x86 *and* aarch64, Miri that demonstrably
  reaches the SIMD kernels, and a full-grid conformance job that regenerates
  its vectors from upstream ISA-L on every run.

> **Status: complete and conformant.** The performance numbers on this page are
> for releases after `0.4.4` (see [CHANGELOG.md](CHANGELOG.md)). Every kernel is
> deployed on every architecture it can run on, RAID-6 included, and the core
> also builds on 32-bit bare metal. The public API is settled and **encoded
> output is frozen**: shards written by any build stay readable, and stay
> byte-identical to ISA-L. Every claim in this README has an entry in
> [`corpus/LEDGER.md`](corpus/LEDGER.md) with the run that produced it.

## Performance (interleaved, pinned)

Measured against **ISA-L's own dispatched `avx2_gfni` assembly** on the same
i7-14650HX. Both are static Linux binaries pinned to one core, arms alternating
so drift cancels. Rates are source bytes, best of 9; the ratio is the median of
the paired rounds. Above 1.00 this crate is faster.

| Cell | rusty_erasure | ISA-L | Ratio |
|---|--:|--:|--:|
| encode (4,2) 4 KiB | 86.2 GB/s | 65.1 | **1.29×** |
| encode (10,4) 1500 B | 39.2 GB/s | 26.6 | **1.52×** |
| encode (10,4) 64 KiB | 30.6 GB/s | 21.3 | **1.43×** |
| encode (10,4) 1 MiB | 21.2 GB/s | 14.1 | **1.50×** |
| encode (17,3) 64 KiB | 33.8 GB/s | 31.2 | **1.06×** |
| encode (20,8) 64 KiB | 14.7 GB/s | 12.0 | **1.17×** |
| encode (10,4) 32 B | 12.0 GB/s | 17.9 | 0.70× |
| update (10,4) 64 KiB † | 14.6 GB/s | 14.9 | 1.00× |
| rebuild 1 of (10,4) 64 KiB | 65.4 GB/s | 63.5 | 1.00× |
| rebuild 2 of (10,4) 64 KiB | 53.0 GB/s | 47.7 | 1.01× |
| RAID xor (10) 64 KiB † | 91.8 GB/s | 95.7 | 0.94× |
| RAID pq (10) 64 KiB † | 65.9 GB/s | 70.5 | 1.00× |
| RAID xor_check (10) 64 KiB | 79.9 GB/s | 61.7 | **1.30×** |
| RAID pq_check (10) 64 KiB | 55.2 GB/s | 28.1 | **1.94×** |
| recovery plan (10,4), 2 lost | 167 ns | 1,562 ns | **9.4×** |

ISA-L's buffers are 64-byte aligned throughout. Ours are 16-byte aligned, which
is what a `Vec<u8>` gives you, except in the † rows, where both are 64 (best of
15). Alignment matters there: on `Vec` buffers update runs at 0.83×, xor at
0.90× and pq at 0.89× of aligned ISA-L. At 32 bytes the cost is argument
validation, which ISA-L leaves to the caller.

Multi-stripe: **130 GB/s** aggregate across 24 threads (wall basis, measured
2026-08-28, not re-run).

[`corpus/LEDGER.md`](corpus/LEDGER.md) records what every milestone measured —
including the bricks reverted for being flat or slower, with the reason.

## Correctness evidence

Conformance is **byte identity** with ISA-L's `erasure_code` module, gated
against golden vectors generated from real ISA-L v2.32.1:

- **902/902 full-grid cases** — every Cauchy k=1..32 × p=1..8 at three lengths
  plus every safe-region Vandermonde configuration, replayed through the
  *shipping dispatched path*, each with a parity-requiring recovery.
- **65,536/65,536 GF(2^8) products** and 256/256 inverses against ISA-L's own
  tables, through two independent multiply implementations that must agree.
- **1470/1470 exhaustive loss patterns** on (10,4) — every subset of size 1..=4
  over 14 shards — reconstructed and checked against ground truth.
- **3/3 bidirectional compatibility** with the real `reed-solomon-erasure`
  crate: its shards decode here and ours decode there, so migrating is a
  drop-in with no wire-format break.
- **Every SIMD kernel is byte-identical to the `forbid(unsafe_code)` scalar
  oracle** on x86-64 (SSSE3/AVX2/AVX2-GFNI), aarch64 NEON and wasm SIMD128 —
  the last two executed in CI under qemu and wasmtime, not merely compiled.
- **Miri** (31 tests, zero UB), **ASan fuzzing** across six targets with zero
  open crashers, and **fourteen Kani proof harnesses** over the arithmetic the
  `// SAFETY:` comments assert.
- **End-to-end on a real vault:** a 730 MB Deputy snapshot sharded 4+2, two
  *data* shards deleted to force both parity shards through decode, restored to
  **4,740/4,740 files SHA-256 identical**.

## Security

Audited against the `use-protection-please` 41-gate hardening standard —
**15 of 16 applicable v1.0.0 gates met**. The open one is H-12: a release has to
carry its SBOM, and the workflow that attaches it was only repaired after 0.4.5.
The gate-by-gate table is at the
bottom of this README.

- **No attack surface of its own.** No sockets, no files, no processes, no
  secrets — the library transforms caller buffers in memory and returns.
- **`unsafe` is confined to one crate.** `cargo geiger` confirms it: the core
  and the facade are 0/0, and every unsafe block in `rusty_erasure-accel`
  carries a stated invariant, mechanically enforced by
  `clippy::undocumented_unsafe_blocks = "deny"` restated in that crate's own
  manifest.
- **Fuzzing that means something on every architecture.** libFuzzer is x86-only,
  so the corpus is embedded at build time and replayed on wasm and aarch64, and
  a seeded generator gives those architectures their own randomized coverage.
- **Erasure parity is not a MAC.** It protects against loss, not tampering. Sign
  or authenticate shards separately if your adversary is malicious rather than
  unlucky.

`unsafe` inventory: [crates/rusty_erasure-accel/UNSAFE.md](crates/rusty_erasure-accel/UNSAFE.md) ·
threat model and reports: [SECURITY.md](SECURITY.md) (72-hour acknowledgement,
90-day coordinated disclosure).

## What is this?

A reimplementation, not a binding. There is no ISA-L in the dependency tree —
the C library appears only as a development-time differential oracle that
generates golden vectors, and is never built into anything shipped.

The published library has **zero third-party dependencies**. Erasure coding is
the primitive under SpaceDB/disco shard placement: k+p shards spread across
peers survive p losses at (k+p)/k overhead instead of 3× replication.

## Features

**Coding** — matrix-flexible Reed-Solomon over GF(2^8)/0x11d: Vandermonde with
ISA-L's safe-region refusal, Cauchy, and the klauspost construction for
byte-compatible migration off `reed-solomon-erasure`. Encode, incremental
single-source update, `verify`, and a `DecodePlan` that amortizes survivor
selection and matrix inversion across stripes.

**RAID-6** — `xor_gen`/`pq_gen` and their checkers, ISA-L semantics but for any
length, including the sub-word tails their base code silently drops.

**Acceleration** — runtime-dispatched SSSE3, AVX2 and AVX2-GFNI on x86-64; NEON
on aarch64; SIMD128 on wasm32. Dispatch resolves once at the surface, never
inside a loop, and an always-on census reports what fraction of production bytes
actually reached the SIMD path.

**Portability** — x86-64, aarch64 and wasm32, across Linux, macOS and Windows,
**plus 32-bit bare metal**: `rusty_erasure-core` and the `--no-default-features`
facade build for `thumbv7em-none-eabihf` (Cortex-M4F) and
`riscv32imac-unknown-none-elf` (RV32), both CI rungs. `no_std + alloc` core;
`--no-default-features` is a pure-safe build with no `unsafe` anywhere in the
tree.

| target class | core | scalar facade | SIMD (`accel`) |
|---|---|---|---|
| x86-64 / aarch64 / wasm32 (hosted) | ✅ | ✅ | ✅ SSSE3·AVX2·GFNI / NEON / SIMD128 |
| Cortex-M4F, RV32 (bare metal, no 64-bit atomics) | ✅ | ✅ | — no kernel set for these ISAs |

On a part without 64-bit atomics the reach census compiles to a zero-sized stub
and `census::CENSUS_LIVE` is `false`: a zero there means *not measurable on this
target*, never *measured zero*. Run on hardware — an ESP32-S3 (Xtensa LX7, also
32-bit, also no 64-bit atomics) encodes, verifies and recovers on the board; see
[`bare-metal/esp32s3`](bare-metal/esp32s3/README.md) for the log and its timings.

## Install

```toml
[dependencies]
rusty_erasure = "0.4"
```

| crate | docs | what |
|---|---|---|
| [`rusty_erasure`](https://crates.io/crates/rusty_erasure) | [docs.rs](https://docs.rs/rusty_erasure) | the typed API and dispatch — start here |
| [`rusty_erasure-core`](https://crates.io/crates/rusty_erasure-core) | [docs.rs](https://docs.rs/rusty_erasure-core) | GF math, matrices, scalar kernels (the oracle) |
| [`rusty_erasure-accel`](https://crates.io/crates/rusty_erasure-accel) | [docs.rs](https://docs.rs/rusty_erasure-accel) | the SIMD kernels — the only unsafe crate |
| [`rusty_erasure-cli`](https://crates.io/crates/rusty_erasure-cli) | [docs.rs](https://docs.rs/rusty_erasure-cli) | `rerasure`: encode / recover / verify files, bench, census |

## Quick start

```rust
use rusty_erasure::{Matrix, coder};

// 4 data shards + 2 parity: survives losing any 2 of the 6.
let c = coder(Matrix::cauchy(4, 2)?)?;

let data: [&[u8]; 4] = [b"shard-one...", b"shard-two...", b"shard-three.", b"shard-four.."];
let len = data[0].len();

let mut parity = vec![vec![0u8; len]; 2];
{
    let mut out: Vec<&mut [u8]> = parity.iter_mut().map(|b| b.as_mut_slice()).collect();
    c.encode(&data, &mut out)?;
}

// Lose shard 0 (data) and shard 4 (parity), then rebuild both.
let shards = [
    None, Some(data[1]), Some(data[2]), Some(data[3]),
    None, Some(parity[1].as_slice()),
];
let mut rebuilt = vec![vec![0u8; len]; 2];
{
    let mut out: Vec<&mut [u8]> = rebuilt.iter_mut().map(|b| b.as_mut_slice()).collect();
    c.recover(&shards, &[0, 4], &mut out)?;
}
assert_eq!(rebuilt[0], data[0]);
# Ok::<(), Box<dyn core::error::Error>>(())
```

### From the command line

```bash
cargo install rusty_erasure-cli
rerasure encode --in backup.tar --out shards --k 4 --p 2   # 6 files, any 4 restore it
rerasure verify --shards shards                            # exit 1 if one is missing or damaged
rerasure recover --shards shards --out backup.tar          # rebuilds lost shards and the file
```

## Architecture

Four layers, each with one job:

- **`rusty_erasure-core`** — GF(2^8) arithmetic, matrices, and the scalar
  kernels. `no_std + alloc`, zero dependencies, `forbid(unsafe_code)`. These
  kernels are the permanent conformance oracle: every SIMD kernel must equal
  them byte for byte, forever.
- **`rusty_erasure-accel`** — the hand-written SIMD twins, and the workspace's
  only `unsafe`. The GF multiply here is a *different algorithm* from the scalar
  lookup — PSHUFB/TBL/swizzle nibble tables, or a `GF2P8AFFINEQB` affine
  transform — which is why auto-vectorization cannot produce it and why the
  crate exists at all.
- **`rusty_erasure`** — the facade: the typed API, parameter validation, the
  ISA-L-named compat layer, and kernel dispatch resolved once at the surface.
- **`rusty_erasure-cli`** — `rerasure`: split a file into shards, rebuild lost
  or damaged ones, check them; plus the benchmark and the reach census.

## Benchmarking

```bash
cargo build --release -p rusty_erasure-cli
target/release/rerasure bench --k 10 --p 4 --len 65536 --reps 40000 --kernels auto
target/release/rerasure census   # what fraction of bytes reached the SIMD path
```

No number enters this README or the ledger without a method line: pinned to a
core, process CPU time, arms interleaved ABBA, work identity asserted by a
parity checksum, best-of-N. A keep/revert decided on sequential same-arm runs is
inadmissible here — that rule exists because it caught a "+14%" brick that an
interleaved A/B then measured at 0.92×.

## The Remade With Rust ecosystem

<!-- ORG BOILERPLATE — keep identical across repos -->

**Remade With Rust** is an initiative by **[Mata Network](https://www.mata.network/)**
to rebuild essential C and C++ tools in Rust — for the memory safety, the
predictable performance, and the freedom of a permissive license. Each project
is a reimplementation, not a fork: same wire protocols and file formats, new
code you can actually depend on.

We build the core to production grade and open-source it so the community can
extend it. No copyleft. No surprises. Just the tools we rely on, made faster and
safer.

| Project | What it is |
|---|---|
| 🎬 **[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)** | **Our FFmpeg alternative.** Drop-in `ffmpeg` and `ffprobe` binaries — demux → decode → filter → encode → mux, rebuilt as composable Rust crates with **zero GPL/LGPL**. Apache-2.0. `rusty_h264` is its H.264 codec. |
| 🧠 **[FFAI](https://github.com/Remade-With-Rust/FFAI)** | **Our sister project: media *for* AI.** "The AI media toolkit, remade with rust." Embedded ASR + TTS (**Mercury**), OCR (**Carmenta**) and vision-language captioning (**Argus**) behind an ffmpeg-style, swap-by-name architecture — no Python, no CUDA. MIT OR Apache-2.0. |
| 🌐 **[Mata Network](https://www.mata.network/)** | **The home page.** *"Stop sacrificing your privacy for convenience."* Sovereign, self-hostable privacy infrastructure — wallet & identity, password manager, contact manager, and a browser extension that stops information leaking as you browse. Remade With Rust is its open-source arm. |

→ All projects: **[github.com/Remade-With-Rust](https://github.com/Remade-With-Rust)**

<!-- /ORG BOILERPLATE -->

## License

MIT OR Apache-2.0, at your option — see [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE). No GPL or LGPL anywhere in the tree. The
ISA-L oracle and its golden vectors are development-only, keep their own
licence, and never ship.

## About Mata Network

rusty_erasure is part of the [remade-with-rust](https://github.com/remade-with-rust)
portfolio from [Mata Network](https://www.mata.network/): foundational software
rebuilt in Rust, memory-safe by construction, measured rather than asserted.

---

<!-- HARDENING-TABLE:BEGIN generated by use-protection-please — edit docs/plans/use-protection-please.md, not this block -->
## Hardening status

**Tier** critical-path · **Audited** 2026-08-28 (deep) · **v1.0.0 gates** 15/16 · [Full checklist](docs/plans/use-protection-please.md)

`██████████████████░░` **92%** &nbsp;·&nbsp; 33 Completed · 0 Scheduled · 3 Incomplete · 5 N/A

| Phase | ✅ Completed | 🗓 Scheduled | ⬜ Incomplete | · N/A |
|---|--:|--:|--:|--:|
| 0 — Threat modeling | 2 | 0 | 0 | 0 |
| 1 — Toolchain | 3 | 0 | 1 | 0 |
| 2 — Supply chain | 7 | 0 | 1 | 0 |
| 3 — Code level | 6 | 0 | 0 | 1 |
| 4 — Static analysis | 1 | 0 | 0 | 0 |
| 5 — Dynamic analysis | 3 | 0 | 0 | 0 |
| 6 — Fuzzing and properties | 4 | 0 | 0 | 0 |
| 7 — Formal verification | 1 | 0 | 0 | 0 |
| 8 — Build and binary | 2 | 0 | 0 | 0 |
| 9 — Runtime privilege | 0 | 0 | 0 | 1 |
| 10 — Cryptography | 0 | 0 | 0 | 3 |
| 11 — CI/CD, release, and operations | 4 | 0 | 1 | 0 |
| **Total** | **33** | **0** | **3** | **5** |

**Architect** — Tim Almond
<!-- HARDENING-TABLE:END -->
