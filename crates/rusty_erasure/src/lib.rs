//! rusty_erasure — Intel ISA-L's erasure coding, remade with Rust.
//!
//! The facade crate: the typed public API (`Matrix`, `Coder`), parameter
//! validation, the ISA-L-named compat layer ([`isal`]), and kernel dispatch —
//! resolved ONCE at [`coder`]/[`best_kernels`], never inside a loop. The
//! always-on reach [`census`] reports which kernel set production bytes
//! actually flow through.
//!
//! Conformance is byte identity with ISA-L's `erasure_code` module across the
//! full config matrix — exact GF(2^8) integer math, no tolerance anywhere.
//! Mission plan: `docs/plans/erasure_mission.md`.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

pub mod isal;

/// The README compiled as doctests, so its examples cannot rot into something
/// that no longer builds. A published README is the first thing anyone tries;
/// this makes `cargo test` the thing that keeps it honest. Only `rust` blocks
/// are compiled — the `toml` and `bash` blocks are inert to rustdoc.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
pub struct ReadmeDoctests;

pub use rusty_erasure_core::{
    CodeError, Coder, DecodePlan, Matrix, MatrixError, RecoverError, gf, kernel, matrix, tables,
};

/// RAID parity ops, dispatched: AVX2 kernels when the CPU has them (byte-
/// identical to the scalar core, oracle-tested), the core implementation
/// otherwise. The checkers are dispatched the same way; a P+Q mismatch re-runs
/// the core scan, which names the exact byte.
pub mod raid {
    pub use rusty_erasure_core::raid::{PqMismatch, PqParity};
    use rusty_erasure_core::{error::CodeError, raid as core_raid};

    /// True when the XOR of ALL vectors (parity included) is zero — dispatched
    /// `xor_check`.
    pub fn xor_check(vects: &[&[u8]]) -> Result<bool, CodeError> {
        #[cfg(feature = "accel")]
        if let Some((check, _)) = rusty_erasure_accel::raid_check_kernels()
            && vects.len() >= 2
            && vects.iter().all(|v| v.len() == vects[0].len())
        {
            return Ok(check(vects));
        }
        core_raid::xor_check(vects)
    }

    /// Check sources against P and Q — dispatched `pq_check`. `Ok(None)` means
    /// consistent; `Ok(Some(_))` names the first mismatch.
    pub fn pq_check(
        sources: &[&[u8]],
        p: &[u8],
        q: &[u8],
    ) -> Result<Option<PqMismatch>, CodeError> {
        #[cfg(feature = "accel")]
        if let Some((_, check)) = rusty_erasure_accel::raid_check_kernels()
            && sources.len() >= 2
            && p.len() == q.len()
            && sources.iter().all(|s| s.len() == p.len())
            && check(sources, p, q)
        {
            return Ok(None);
        }
        // Invalid arguments, a real mismatch, or no SIMD set.
        core_raid::pq_check(sources, p, q)
    }

    /// XOR parity of ≥2 sources into `parity` — dispatched `xor_gen`.
    pub fn xor_gen(sources: &[&[u8]], parity: &mut [u8]) -> Result<(), CodeError> {
        #[cfg(feature = "accel")]
        if let Some((xor, _)) = rusty_erasure_accel::raid_kernels() {
            // Validate with the core rules, then run the kernel.
            if sources.len() >= 2 && sources.iter().all(|s| s.len() == parity.len()) {
                xor(sources, parity);
                return Ok(());
            }
        }
        core_raid::xor_gen(sources, parity)
    }

    /// RAID-6 P+Q of ≥2 sources — dispatched `pq_gen`.
    pub fn pq_gen(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) -> Result<(), CodeError> {
        #[cfg(feature = "accel")]
        if let Some((_, pq)) = rusty_erasure_accel::raid_kernels()
            && sources.len() >= 2
            && p.len() == q.len()
            && sources.iter().all(|s| s.len() == p.len())
        {
            pq(sources, p, q);
            return Ok(());
        }
        core_raid::pq_gen(sources, p, q)
    }
}

/// The best kernel set for the running CPU: the accel SIMD sets when the
/// `accel` feature is on and the CPU supports them (detection cached), the
/// scalar oracle otherwise. Resolved once per call site — hold the result or
/// build a [`Coder`] with [`coder`] rather than re-asking in a loop.
pub fn best_kernels() -> kernel::Kernels {
    #[cfg(feature = "accel")]
    if let Some(k) = rusty_erasure_accel::kernels() {
        return k;
    }
    kernel::Kernels::scalar()
}

/// Build a [`Coder`] driving the best kernel set for this CPU. This is the
/// constructor applications want; `Coder::new` in core is the always-scalar
/// variant.
pub fn coder(matrix: Matrix) -> Result<Coder, MatrixError> {
    Coder::with_kernels(matrix, best_kernels())
}

/// Look up a kernel set by name — the bench/census arms: `"auto"`,
/// `"scalar"`, `"ssse3"`, `"avx2"`, `"gfni"`. `None` when the name is unknown
/// or the CPU lacks the feature.
pub fn kernels_named(name: &str) -> Option<kernel::Kernels> {
    match name {
        "auto" => Some(best_kernels()),
        "scalar" => Some(kernel::Kernels::scalar()),
        #[cfg(feature = "accel")]
        "ssse3" => rusty_erasure_accel::x86::kernels_at(rusty_erasure_accel::x86::Level::Ssse3),
        #[cfg(feature = "accel")]
        "avx2" => rusty_erasure_accel::x86::kernels_at(rusty_erasure_accel::x86::Level::Avx2),
        #[cfg(feature = "accel")]
        "gfni" => rusty_erasure_accel::x86::kernels_at(rusty_erasure_accel::x86::Level::Gfni),
        #[cfg(feature = "accel")]
        "neon" => rusty_erasure_accel::aarch64::kernels(),
        #[cfg(feature = "accel")]
        "simd128" => rusty_erasure_accel::wasm::kernels(),
        _ => None,
    }
}

/// Compatibility constructions for migrating from other erasure engines —
/// the payoff of a matrix-flexible API: adopt the incumbent's exact matrix
/// and its shards stay valid in both directions, no format break.
pub mod compat {
    use rusty_erasure_core::error::MatrixError;
    use rusty_erasure_core::{Matrix, gf};

    /// The systematic encode matrix the `reed-solomon-erasure` crate
    /// (`galois_8`, klauspost construction) uses: `V(n, k) · V_top⁻¹` where
    /// `V[r][c] = r^c` over GF(2^8)/0x11d — the same field as ISA-L and this
    /// crate. A [`crate::Coder`] built on this matrix is **byte-compatible**
    /// with that crate's encode and reconstruct (proven by the
    /// `klauspost_compat` conformance tests against the real crate).
    ///
    /// `k + p` may be up to 256 (that crate's limit).
    pub fn reed_solomon_erasure_matrix(k: usize, p: usize) -> Result<Matrix, MatrixError> {
        let Some(n) = k.checked_add(p).filter(|&n| k > 0 && p > 0 && n <= 256) else {
            return Err(MatrixError::Dimensions { k, p });
        };
        let mut v = alloc::vec![0u8; n * k];
        for r in 0..n {
            let mut acc: u8 = 1; // r^0 == 1, including r == 0
            for c in 0..k {
                v[r * k + c] = acc;
                acc = gf::mul(acc, r as u8);
            }
        }
        let vand = Matrix::from_bytes(n, k, v)?;
        let top = vand.select_rows(&(0..k).collect::<alloc::vec::Vec<_>>())?;
        vand.multiply(&top.invert()?)
    }
}

/// The always-on kernel-reach census (mission plan §7.1).
pub mod census {
    use core::sync::atomic::Ordering;

    #[doc(inline)]
    pub use rusty_erasure_core::census64::CENSUS_LIVE;

    /// Source bytes processed per kernel family since process start.
    ///
    /// On a target without 64-bit atomics every counter is a zero-sized stub
    /// and both fields read 0 forever — consult [`CENSUS_LIVE`] before
    /// believing a zero here. **Zero means "not measurable on this target",
    /// never "measured zero".**
    #[derive(Debug, Clone, Copy)]
    pub struct Census {
        /// Bytes through the scalar oracle kernels.
        pub scalar_bytes: u64,
        /// Bytes through the accel (SIMD) kernels.
        pub accel_bytes: u64,
    }

    impl Census {
        /// Percentage of counted bytes that went through the accel kernels
        /// (`None` when nothing has been counted yet).
        pub fn accel_percent(&self) -> Option<f64> {
            let total = self.scalar_bytes + self.accel_bytes;
            if total == 0 {
                None
            } else {
                Some(self.accel_bytes as f64 * 100.0 / total as f64)
            }
        }
    }

    /// Read the counters. On the arch you ship, anything under 100% accel on
    /// the shipping path is a defect, not a statistic (the rusty_zstd law).
    pub fn read() -> Census {
        Census {
            scalar_bytes: crate::kernel::SCALAR_CENSUS_BYTES.load(Ordering::Relaxed),
            accel_bytes: {
                #[cfg(feature = "accel")]
                {
                    rusty_erasure_accel::x86::ACCEL_CENSUS_BYTES.load(Ordering::Relaxed)
                }
                #[cfg(not(feature = "accel"))]
                {
                    0
                }
            },
        }
    }
}
