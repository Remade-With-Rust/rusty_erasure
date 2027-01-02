# Changelog

All notable changes to this project are documented here. Security-relevant
changes are called out explicitly, per the hardening standard (H-38).

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.4.6] — 2027-01-01

### Security

- **Fixed an out-of-bounds read reachable from safe code, present in 0.4.5
  only.** `isal::ec_encode_data_update` and the `Kernels::update` function
  pointers took a source count `k` with no slice behind it. In a build without
  `overflow-checks`, which is the default for a crate that depends on this one,
  a `k` near `usize::MAX / 64` or above wrapped the table-length check, and the
  SIMD kernels then read outside the table slice: a crash, or parity computed
  from neighbouring memory. `Coder` is not affected; it derives `k` from the
  matrix. Callers that pass an attacker-controlled `k` should upgrade.
- `isal::gf_vect_mad` with an out-of-range `vec_i`, and
  `compat::reed_solomon_erasure_matrix` with dimensions that overflow, now
  return errors in every build profile.
- The test suite also runs without `overflow-checks` in CI, and a Kani proof
  covers the size computation over the whole `usize` domain.

### Added

- **`rerasure encode`, `recover` and `verify` work on files.** They printed "not
  built yet". Files are streamed, shards carry SHA-256 digests, damaged shards
  are found and rebuilt, and nothing existing is overwritten except a shard
  being repaired. The digests catch accidents, not tampering. The shard format
  is documented at the top of `crates/rusty_erasure-cli/src/files.rs`.
- `tables::update_table_bytes`.

### Fixed (also in 0.4.4 and, as far as we know, earlier)

- **`recover_with` could return `Ok` with wrong bytes.** A `DecodePlan` built by
  one `Coder` and used with another on a different kernel set (say `Coder::new`,
  which is scalar, and the facade's `coder()`) was read in the wrong table
  format, or panicked. A plan now carries the kernel set it was built for.
- `recover(.., &[], ..)`, rebuilding whatever is missing when nothing is,
  panicked on every SIMD kernel set. It is now a no-op, as it was on scalar.
- `recover_with` names the right shard when an output buffer has the wrong
  length, and refuses a plan made for another `k`.
- On 32-bit targets `isal::ec_init_tables` could return `Ok` without writing the
  tables, and `isal::ec_encode_data` could panic, when the table size overflowed.

## [0.4.5] — 2026-12-17

Fewer instructions everywhere, and no shard length, parity count or checker
left on a scalar path. **Encoded output is unchanged and remains byte-identical
to Intel ISA-L** (902/902 full-grid cases replayed).

### Performance

Exact retired instructions per call, 10 data shards of 4 KiB unless noted:

| | 0.4.4 | now | ISA-L |
|---|--:|--:|--:|
| encode (10,4) | 29,499 | 16,992 | 22,265 |
| encode (20,8) | 249,450 | 70,296 | 78,356 |
| encode (10,4), 1500 B | 82,902 | 6,557 | 9,203 |
| update (10,4) | 2,681 | 2,110 | 2,760 |
| `xor_check` | 52,363 | 2,483 | 4,278 |
| `pq_check` | 96,958 | 7,054 | 23,774 |
| decode plan (10,4), 2 lost | 12,961 | 3,122 | 25,441 |

- Shards whose length is not a multiple of 32 no longer finish byte by byte.
- `xor_check` and `pq_check` are dispatched to SIMD on x86-64, aarch64 and wasm.
- Vandermonde matrices with one or two parity shards encode on the RAID kernels,
  as does rebuilding one lost shard from a Vandermonde P row.
- `isal::*` calls with buffers longer than `len` use the SIMD kernels.
- `verify` uses 16 KiB of scratch for (10,4) whatever the shard size, and stops
  at the first bad 4 KiB.

### Added

- `rusty_erasure_accel::raid_check_kernels` and `RaidCheckKernels`;
  `tables::nibble_table` and `tables::affine_table`.

### Fixed

- `isal::ec_encode_data` and `ec_encode_data_update` with zero output rows
  return `Ok` instead of panicking on a kernel length assertion.

## [0.4.2] — 2026-10-08

Allocator update; no API change (`cargo semver-checks` against crates.io: no semver update required).

- `rusty_alloc-api` (and, where pinned, `rusty_alloc`) `=2.2.5`, part of the portfolio-wide rollout. 2.2.5 fixes 2.2.1–2.2.4 failing to build in an MSVC consumer that unwinds with LTO.

## [0.4.1] — 2026-09-09

32-bit bare metal. The crate has carried the `no-std` category since its first
publish, and on a Cortex-M4F or an RV32 part that category was **false**: the
build failed outright. This release makes the label a claim instead of an
aspiration, and adds the CI rungs that keep it one.

**Encoded output is unchanged and remains byte-identical to Intel ISA-L.**
Nothing here is a format change, and on every hosted target the emitted code is
byte-for-byte what 0.4.0 emitted (proven below, not asserted).

### Fixed

- **`rusty_erasure-core` now builds on targets without 64-bit atomics.**
  `kernel.rs` imported `core::sync::atomic::AtomicU64` for the reach census's
  `SCALAR_CENSUS_BYTES` counter and the `Kernels::census` field. That type does
  not exist on `thumbv7em-none-eabihf` or `riscv32imac-unknown-none-elf`, so the
  crate failed with `error[E0432]: unresolved import` — in a diagnostic counter,
  not in a line of coding math.

### Added

- **`rusty_erasure_core::census64`** — the one seam every census counter goes
  through. Where 64-bit atomics exist it is `pub use
  core::sync::atomic::AtomicU64`: the *same type*, not a wrapper, so the public
  statics and the public `Kernels::census` field keep their published type.
  Where they do not, it is a zero-sized stub whose operations fold away and
  whose statics leave `.bss` entirely.

  A `portable-atomic` fallback was considered and rejected: on a core with no
  64-bit atomic instruction it needs a critical-section implementation, and a
  library that enables that conscripts every downstream firmware's interrupt
  policy for the sake of a diagnostic counter. It would also cost this crate its
  "zero dependencies" property. The seam is one type wide, so a firmware that
  *does* want the census on-chip can supply `portable_atomic::AtomicU64` there.

- **`census64::CENSUS_LIVE`**, re-exported as `rusty_erasure::census::CENSUS_LIVE`
  — `false` on a stubbed target. **A zero from a census counter on such a part
  means "not measurable on this target", never "measured zero".** A counter that
  silently reads zero is exactly the stale instrument this codebase's own rules
  warn about, so the fact is published rather than buried.

- **CI rungs on both bare-metal targets**, and the same pair in
  `tools/check-matrix.ps1`. Both are written so they **cannot pass vacuously**:
  each asserts via `rustc --print cfg` that the target really lacks 64-bit
  atomics, so the rung is known to be exercising the stub arm and not silently
  taking the hosted path.

- **`bare-metal/esp32s3`** — a hand-run firmware (outside the workspace; it
  needs Espressif's Rust fork, which CI does not have) that encodes, verifies
  and recovers on an ESP32-S3. Xtensa LX7 is also 32-bit with no 64-bit atomics,
  so it exercises the same stub configuration on real silicon. It gates on
  correctness first — RS(10,4) encode, `verify`, then rebuild two destroyed
  shards and compare byte for byte — and only then reports throughput.

### Guarded against the reverse mistake

A stub selected on a **hosted** target would make every count-based verdict this
project has published into fiction, while every other gate still passed. Two
things prevent it: a `const` assertion that the selected type is eight bytes
wherever 64-bit atomics exist, and a unit test that asserts on **behaviour**
(count to 42 and read it back) rather than on the `CENSUS_LIVE` constant.

### Codegen impact on hosted targets: none, proven

`cargo rustc --release --emit=asm` for `rusty_erasure-core` at 0.4.0 and at this
release produce **byte-identical instruction streams** (same SHA-256 over all
6,186 instruction lines). The only difference anywhere in the emitted assembly
is panic-`Location` line-number metadata, because `kernel.rs` gained two lines.

## [0.4.0] — 2026-08-28

The first release that carries the whole engine: every kernel on every
architecture, RAID-6 included, with the evidence to back it.

**Encoded output is unchanged from 0.1.0 and is frozen.** Shards written by
any build of this crate remain readable by every other, and remain
byte-identical to Intel ISA-L. Nothing here is a format change.

> Versioning note: 0.1.0 was the first publish; this jumps to 0.4.0 because
> the surface it covers is no longer a subset of the target. There were no
> 0.2.x or 0.3.x releases.

### Added

- **RAID-6 acceleration on every architecture.** `xor_gen`/`pq_gen` now
  dispatch to hand-written kernels on x86-64 (SSE2 baseline, AVX2, and a GFNI
  path that folds the ×2 recurrence into a single `GF2P8AFFINEQB`), aarch64
  NEON, and wasm SIMD128. Previously RAID was AVX2-or-scalar and x86-only.
- **Full SIMD parity across architectures.** The double-chunk table-load
  pattern, previously GFNI-only, now applies to every nibble encode kernel
  (AVX2, SSSE3, NEON, SIMD128), and a quad-chunk lane serves rebuilds of ≤2
  shards.
- **`DecodePlan`** — amortizes survivor selection, matrix inversion and table
  expansion across stripes, for steady-state repair of many stripes sharing
  one loss pattern.
- **Ten Kani proof harnesses** over the arithmetic the `// SAFETY:` comments
  assert: that every table offset and loop bound stays inside the region the
  safe wrappers established, plus the GF field laws and the overflow-freedom
  of dimension validation.
- **Cross-architecture fuzzing.** libFuzzer is x86-only, so the corpus is
  embedded at build time and replayed on wasm (wasmtime) and aarch64 (qemu),
  a seeded generator gives those architectures their own randomized coverage,
  and ASan now runs on aarch64 as well as x86.
- Six fuzz targets (added `raid` and `kernels`), a nightly corpus-persistent
  fuzzing workflow, a scheduled full-grid conformance job that regenerates its
  vectors from upstream ISA-L, and a release pipeline producing auditable
  binaries with a CycloneDX SBOM and build provenance.
- `SECURITY.md`, `deny.toml`, cargo-vet certifications, `rust-toolchain.toml`,
  `LICENSE-MIT` / `LICENSE-APACHE`, and a 41-gate hardening audit at
  `docs/plans/use-protection-please.md`.

### Changed

- **Performance: every measured cell against ISA-L's dispatched `avx2_gfni`
  assembly is now win-or-parity.** Encode 1.09×–1.64×, RAID `pq` 1.02×
  (from 0.744×), recovery 1.22×–1.26× (from ~0.76×), RAID `xor` 1.03×. Worst
  cell 0.99×. Method: pinned, interleaved ABBA, process CPU time, work
  identity gated by parity checksums, best-of-N.
- `overflow-checks = true` in the release profile — measured at 0.985× on the
  S2 GFNI cell, the deliberate price of the safety property.
- Every published crate now carries `documentation`, a README and complete
  keywords/categories.

### Security

- The workspace's only unsafe crate had inherited **no** lint policy, because
  a crate-level `[lints]` override replaces the workspace table rather than
  merging with it. `clippy::undocumented_unsafe_blocks = "deny"` is restated
  there and the five undocumented blocks it exposed are documented.
- **The Miri gate was vacuous** and is now real. Under Miri
  `is_x86_feature_detected!` returns false, so dispatch fell back to scalar
  and the job passed green having executed none of the unsafe code it exists
  to check. It now runs with `+ssse3,+avx2` and demonstrably reaches the
  kernels. Miri is the stated cover for a memory fault that changes no output
  byte — the fault the byte-identity oracles structurally cannot see — so this
  was the important half.
- Every dependency in the shipped tree carries a cargo-vet audit
  certification. The published library has **zero third-party dependencies**.

### Fixed

- `xor_check`/`pq_check` and the RAID generators handle any length, including
  the sub-word tails ISA-L's base code silently drops.

## [0.1.0] — 2026-08-28

Initial publish: matrix-flexible GF(2^8) Reed-Solomon encode, incremental
update and recovery, byte-identical to ISA-L, with SSSE3/AVX2/GFNI, NEON and
SIMD128 kernels behind runtime dispatch.
