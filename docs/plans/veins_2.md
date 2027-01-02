# Ten more veins (sized 2027-01-01, not landed)

Each was prototyped and counted one at a time on `fix/update-bounds`; output
hashes matched in every cell. All ten together pass the 86 x86 tests and the
NEON oracle. Counts are exact retired instructions per call, not times: confirm
each on the clock before claiming speed. Method: `tools/bench/ir`. NEON counts
come from `qemu-aarch64 -one-insn-per-tb -d exec`.

| # | Vein | Cell | Now | Prototype | ISA-L | Gate |
|---|---|---|--:|--:|--:|---|
| 1 | `verify` and the tiled RAID checkers compare through `memcmp`, which musl does a byte at a time (82% of `verify`). Compare in 64-byte blocks | verify (10,4) 4 KiB, x86 musl | 139,648 | 31,240 | - | not on glibc: +18% there |
| 2 | Scalar encode and update look up one row per byte. Pack four rows' tables into `u32` so one lookup serves four | encode (10,4) 1 KiB, scalar | 350,240 | 102,717 | - | two rows or more: +8% at one |
| | | update (10,4) 1 KiB, scalar | 56,609 | 19,116 | - | |
| 3 | `isal::ec_encode_data` runs AVX2 on GFNI machines. Convert its tables when they are well formed | (10,4) 4 KiB | 34,199 | 18,130 | 22,265 | not on short buffers: +71% at 64 B |
| 4 | Bare-metal `xor_gen` is a byte loop, and `pq_gen` does 64-bit maths on 32-bit cores. Use `usize` words | xor, Cortex-M4, per byte | 6.0 | 1.1 | - | xor on Arm only: RV32 cannot load unaligned |
| | | pq, RV32, per source byte | 7.6 | 5.1 | - | |
| 5 | NEON `update` does one vector per step and reloads output pointers | (10,4) 4 KiB | 10,822 | 6,520 | - | |
| 6 | One output row (the single-shard rebuild) reloads every matrix per block. Keep up to 12 in registers | rebuild 1 of (10,4) 4 KiB | 6,365 | 4,630 | 6,993 | one row to k = 12, two to k = 6 |
| 7 | NEON encode: four chunks per table load, first source writes | (4,2) 4 KiB | 17,855 | 13,430 | - | |
| | | (10,4) 4 KiB | 66,942 | 62,467 | - | |
| 8 | Single-loss plans run Gauss-Jordan on a 1x1 matrix; small plans allocate scratch | plan (10,4), 1 lost | 2,084 | 1,648 | 24,875 | |
| 9 | Vandermonde's first parity row is all ones: XOR it, do not multiply | RS (17,3) 4 KiB | 24,232 | 21,153 | 25,169 | three rows or more |
| | | RS (10,4) 4 KiB | 17,183 | 15,715 | 22,265 | |
| 10 | `recover_with` allocates its source list on every call | rebuild 1 of (10,4), 32 B | 777 | 684 | 157 | k up to 20 |

Counted and dropped: skipping the "second source" test in the GFNI block loop.
It looked like a regression and was the prototypes moving code; the branch
itself counts 16,987 on (10,4), as before.

## What is left before 1.0

- **API that cannot change after 1.0.** `Kernels` is a public struct with public
  fields and no `#[non_exhaustive]`, so no kernel can ever be added to it. An
  in-register `verify` needs one. The same goes for the `RaidKernels` and
  `RaidCheckKernels` tuples. Changing them is breaking, so it has to come first.
- **The CLI.** `encode`, `recover` and `verify` are not built.
- **H-12 and H-38 (SBOM, provenance).** `release.yml` runs on `v*` tags, and
  release-plz makes `rusty_erasure-v0.4.5`. No release has had either.
  Widening the pattern is not enough: tags made with `GITHUB_TOKEN` do not start
  workflows.
- **H-27 (30 days of fuzzing).** 126 nightly runs since 2026-08-28. Needs its
  evidence written up in the quarterly re-audit (issues #11 and #25).
- **The profile gap.** Until this branch, no gate built without
  `overflow-checks`, which is how dependants build. Fuzzing and Miri still do not.
