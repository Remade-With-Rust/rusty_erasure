//! x86-64 kernels: PSHUFB nibble-table GF(2^8) multiply, SSSE3 (16 B/step)
//! and AVX2 (32 B/step), with up-to-4-row fusion on encode (one walk of the
//! source data feeds four parity accumulators — ISA-L's cache-bandwidth play).
//!
//! Baseline x86-64 is SSE2, which lacks `pshufb`, so even the SSSE3 set is
//! behind runtime detection; the scalar core is the fallback everywhere.

use rusty_erasure_core::kernel::Kernels;

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::Ordering;
#[cfg(target_arch = "x86_64")]
use rusty_erasure_core::tables::TABLE_BYTES;

pub use crate::ACCEL_CENSUS_BYTES;

/// The ISA levels this module can provide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// 16 bytes per step, `pshufb` nibble tables.
    Ssse3,
    /// 32 bytes per step, `vpshufb` nibble tables on both lanes.
    Avx2,
    /// 32 bytes per step, one `GF2P8AFFINEQB` per multiply (affine tables).
    Gfni,
}

/// The best kernel set the running CPU supports, or `None` when even SSSE3 is
/// absent (or on a non-x86_64 target) — callers fall back to
/// `Kernels::scalar()`. Detection runs once and is cached.
pub fn kernels() -> Option<Kernels> {
    #[cfg(target_arch = "x86_64")]
    {
        static CHOICE: std::sync::OnceLock<Option<Kernels>> = std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| {
            kernels_at(Level::Gfni)
                .or_else(|| kernels_at(Level::Avx2))
                .or_else(|| kernels_at(Level::Ssse3))
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

/// The best kernel set that consumes ISA-L NIBBLE-format tables (never GFNI —
/// its tables are affine-format). The compat layer's fast path requires this:
/// its callers hand it `ec_init_tables`-format tables by contract, and mixed
/// formats produce wrong parity at plausible speed (LEDGER M4).
pub fn kernels_nibble() -> Option<Kernels> {
    #[cfg(target_arch = "x86_64")]
    {
        static CHOICE: std::sync::OnceLock<Option<Kernels>> = std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| kernels_at(Level::Avx2).or_else(|| kernels_at(Level::Ssse3)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

/// The kernel set for one specific level, or `None` when the CPU lacks it.
/// Used by the oracle tests and the bench arms; production wants [`kernels`].
pub fn kernels_at(level: Level) -> Option<Kernels> {
    #[cfg(target_arch = "x86_64")]
    {
        use rusty_erasure_core::tables;
        match level {
            Level::Gfni
                if std::arch::is_x86_feature_detected!("gfni")
                    && std::arch::is_x86_feature_detected!("avx2") =>
            {
                Some(Kernels {
                    init: tables::init_tables_gfni,
                    table_bytes: tables::GFNI_TABLE_BYTES,
                    encode: imp::encode_gfni,
                    mad: imp::mad_gfni,
                    update: imp::update_gfni,
                    name: "x86_64/avx2_gfni",
                    census: &ACCEL_CENSUS_BYTES,
                })
            }
            Level::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Kernels {
                init: tables::init_tables,
                table_bytes: tables::TABLE_BYTES,
                encode: imp::encode_avx2,
                mad: imp::mad_avx2,
                update: imp::update_avx2,
                name: "x86_64/avx2",
                census: &ACCEL_CENSUS_BYTES,
            }),
            Level::Ssse3 if std::arch::is_x86_feature_detected!("ssse3") => Some(Kernels {
                init: tables::init_tables,
                table_bytes: tables::TABLE_BYTES,
                encode: imp::encode_ssse3,
                mad: imp::mad_ssse3,
                update: imp::update_ssse3,
                name: "x86_64/ssse3",
                census: &ACCEL_CENSUS_BYTES,
            }),
            _ => None,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = level;
        None
    }
}

/// Shared validation for every safe wrapper: the Coder validates upstream,
/// but a kernel must be un-OOB-able even on contract violation — these
/// asserts run once per call, not per element.
#[cfg(target_arch = "x86_64")]
fn check_encode(gftbls: &[u8], data: &[&[u8]], out: &[&mut [u8]], table_bytes: usize) -> usize {
    if out.is_empty() {
        return 0; // no rows: no work, and no length to hold the sources to
    }
    let k = data.len();
    let len = out.first().map_or(0, |b| b.len());
    assert!(
        out.len()
            .checked_mul(k)
            .and_then(|n| n.checked_mul(table_bytes))
            .is_some_and(|need| gftbls.len() >= need),
        "gftbls too short for {} rows x {} sources",
        out.len(),
        k
    );
    // Branch-free folds: one test per slice list, not one per slice.
    assert!(
        data.iter().fold(0, |d, s| d | (s.len() ^ len)) == 0,
        "source length mismatch"
    );
    assert!(
        out.iter().fold(0, |d, o| d | (o.len() ^ len)) == 0,
        "output length mismatch"
    );
    ACCEL_CENSUS_BYTES.fetch_add((k * len) as u64, Ordering::Relaxed);
    len
}

/// The AVX2 RAID kernels (xor / P+Q fold), or `None` off-x86 / without AVX2.
/// Byte-identical to `rusty_erasure_core::raid` (oracle-tested); the facade's
/// `raid` module dispatches through this.
pub fn raid_kernels() -> Option<crate::RaidKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        static CHOICE: std::sync::OnceLock<Option<crate::RaidKernels>> = std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("gfni")
            {
                raid_kernels_at(Level::Gfni)
            } else if std::arch::is_x86_feature_detected!("avx2") {
                raid_kernels_at(Level::Avx2)
            } else {
                raid_kernels_at(Level::Ssse3)
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

/// The RAID pair for one specific level (Ssse3 stands for the SSE2 baseline
/// fallback), or `None` when the CPU lacks it. Used by the oracle tests so
/// EVERY pair stays gated even when dispatch shadows it; production wants
/// [`raid_kernels`].
pub fn raid_kernels_at(level: Level) -> Option<crate::RaidKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        match level {
            Level::Gfni
                if std::arch::is_x86_feature_detected!("gfni")
                    && std::arch::is_x86_feature_detected!("avx2") =>
            {
                Some((imp::raid_xor_avx2, imp::raid_pq_gfni))
            }
            Level::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                Some((imp::raid_xor_avx2, imp::raid_pq_avx2))
            }
            // SSE2 is the x86-64 baseline: always available, no detection.
            Level::Ssse3 => Some((imp::raid_xor_sse2, imp::raid_pq_sse2)),
            _ => None,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = level;
        None
    }
}

/// The best RAID checker pair for the running CPU, or `None` off-x86. Pass or
/// fail only; `rusty_erasure_core::raid::pq_check` names the exact byte.
pub fn raid_check_kernels() -> Option<crate::RaidCheckKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        static CHOICE: std::sync::OnceLock<Option<crate::RaidCheckKernels>> =
            std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| {
            raid_check_kernels_at(Level::Gfni)
                .or_else(|| raid_check_kernels_at(Level::Avx2))
                .or_else(|| raid_check_kernels_at(Level::Ssse3))
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

/// The checker pair for one specific level (Ssse3 stands for the SSE2
/// baseline), or `None` when the CPU lacks it. For the oracle tests;
/// production wants [`raid_check_kernels`].
pub fn raid_check_kernels_at(level: Level) -> Option<crate::RaidCheckKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        match level {
            Level::Gfni
                if std::arch::is_x86_feature_detected!("gfni")
                    && std::arch::is_x86_feature_detected!("avx2") =>
            {
                Some((imp::xor_check_avx2, imp::pq_check_gfni))
            }
            Level::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                Some((imp::xor_check_avx2, imp::pq_check_avx2))
            }
            Level::Ssse3 => Some((
                |v| crate::check::xor_check_tiled(v, imp::raid_xor_sse2),
                |s, p, q| crate::check::pq_check_tiled(s, p, q, imp::raid_pq_sse2),
            )),
            _ => None,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = level;
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod imp {
    use super::*;
    use core::arch::x86_64::*;
    use rusty_erasure_core::tables::{self, update_table_bytes};

    use crate::shape::{Shape, shape};

    // ---------------- AVX2 ----------------

    /// One fused nibble encode step: `C` 32-byte chunks at offset `at`, each
    /// (row, source) table pair loaded once and shared by all `C` chunks. The
    /// first source writes the accumulators; the rest XOR in.
    ///
    /// # Safety
    /// AVX2 enabled in the caller (this is inlined into it); `tp` is valid
    /// for `R * data.len()` tables with rows `data.len()` apart; `data` is not
    /// empty; every source and every `ops[r]` is valid for `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `r`/`c` index parallel arrays
    unsafe fn avx2_step<const R: usize, const C: usize>(
        tp: *const u8,
        data: &[&[u8]],
        ops: &[*mut u8; R],
        at: usize,
    ) {
        // Cannot wrap: the wrapper asserted `R * k * 32 <= gftbls.len()`.
        let row_stride = data.len().wrapping_mul(TABLE_BYTES);
        // SAFETY: bounds are this function's contract; see above.
        unsafe {
            let mask = _mm256_set1_epi8(0x0f);
            let mut acc = [[_mm256_setzero_si256(); C]; R];
            let mut t = tp;
            let mut first = true;
            for src in data {
                let sp = src.as_ptr().add(at);
                let mut lo = [_mm256_setzero_si256(); C];
                let mut hi = [_mm256_setzero_si256(); C];
                for c in 0..C {
                    let s = _mm256_loadu_si256(sp.add(32 * c) as *const __m256i);
                    lo[c] = _mm256_and_si256(s, mask);
                    hi[c] = _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask);
                }
                for r in 0..R {
                    let m = t.add(row_stride.wrapping_mul(r));
                    let tlo = _mm256_broadcastsi128_si256(_mm_loadu_si128(m as *const __m128i));
                    let thi =
                        _mm256_broadcastsi128_si256(_mm_loadu_si128(m.add(16) as *const __m128i));
                    for c in 0..C {
                        let p = _mm256_xor_si256(
                            _mm256_shuffle_epi8(tlo, lo[c]),
                            _mm256_shuffle_epi8(thi, hi[c]),
                        );
                        acc[r][c] = if first {
                            p
                        } else {
                            _mm256_xor_si256(acc[r][c], p)
                        };
                    }
                }
                first = false;
                t = t.add(TABLE_BYTES);
            }
            for r in 0..R {
                for c in 0..C {
                    _mm256_storeu_si256(ops[r].add(at + 32 * c) as *mut __m256i, acc[r][c]);
                }
            }
        }
    }

    /// Encode a group of `R` rows fused: double chunks, single chunks, then a
    /// tail that re-encodes the last 32 bytes as one whole vector (encode
    /// overwrites), or overlapped partial loads for shards under 32 bytes.
    ///
    /// # Safety
    /// Caller guarantees AVX2 is available, `out.len() == R`, every slice in
    /// `data`/`out` has the same length, `data` is not empty, and `gftbls`
    /// holds `R * k` tables.
    #[target_feature(enable = "avx2")]
    // The `for r in 0..R` shape is deliberate throughout these kernels: `r`
    // addresses the table block as well as the accumulator, and the
    // multi-chunk loops index several parallel arrays by it.
    #[allow(clippy::needless_range_loop)]
    unsafe fn encode_group_avx2<const R: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
    ) {
        let len = out[0].len();
        let ops: [*mut u8; R] = core::array::from_fn(|r| out[r].as_mut_ptr());
        let tp = gftbls.as_ptr();
        let mut i = 0usize;
        // SAFETY: every step stays at or below `len`, which the wrapper
        // asserted equals every slice's length; tables asserted likewise.
        unsafe {
            let end = i + (len - i) / 64 * 64;
            while i < end {
                avx2_step::<R, 2>(tp, data, &ops, i);
                i = i.wrapping_add(64);
            }
            if i + 32 <= len {
                avx2_step::<R, 1>(tp, data, &ops, i);
                i += 32;
            }
            if i >= len {
                return;
            }
            if len >= 32 {
                return avx2_step::<R, 1>(tp, data, &ops, len - 32);
            }
            let mask = _mm256_set1_epi8(0x0f);
            for r in 0..R {
                let mut t = tp.add(r.wrapping_mul(data.len()).wrapping_mul(TABLE_BYTES));
                let mut acc = _mm256_setzero_si256();
                for src in data {
                    let s = gather(src.as_ptr(), len);
                    let lo = _mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_loadu_si128(t as *const __m128i)),
                        _mm256_and_si256(s, mask),
                    );
                    let hi = _mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_loadu_si128(t.add(16) as *const __m128i)),
                        _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask),
                    );
                    acc = _mm256_xor_si256(acc, _mm256_xor_si256(lo, hi));
                    t = t.add(TABLE_BYTES);
                }
                scatter(ops[r], len, acc);
            }
        }
    }

    /// Run a one- or two-row encode on the RAID kernels when its tables say it
    /// is plain XOR or P+Q; `false` when it is neither. The kernels validate
    /// the lengths and count the bytes. Kept in a frame of its own: inlined, it
    /// changed how the general loops compile (+1.2% on (10,4)).
    #[inline(never)]
    fn raid_shaped<const TB: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
        table: fn(u8) -> [u8; TB],
        xor: fn(&[&[u8]], &mut [u8]),
        pq: fn(&[&[u8]], &mut [u8], &mut [u8]),
    ) -> bool {
        match (shape(gftbls, data.len(), out.len(), table), out) {
            (Shape::Xor, [p]) => xor(data, p),
            (Shape::Pq, [p, q]) => pq(data, p, q),
            _ => return false,
        }
        true
    }

    /// Safe wrapper: groups rows by 4 and dispatches the monomorphized fused
    /// kernels. SAFETY invariant for every unsafe call below: this fn pointer
    /// is only handed out by `kernels_at` after `avx2` detection succeeded,
    /// and `check_encode` has re-validated every slice length.
    pub(crate) fn encode_avx2(gftbls: &[u8], data: &[&[u8]], out: &mut [&mut [u8]]) {
        let k = data.len();
        if out.len() <= 2
            && raid_shaped(
                gftbls,
                data,
                out,
                tables::nibble_table,
                raid_xor_avx2,
                raid_pq_avx2,
            )
        {
            return;
        }
        let len = check_encode(gftbls, data, out, TABLE_BYTES);
        if k == 0 || len == 0 {
            // An empty sum is zero; the steps require a first source.
            out.iter_mut().for_each(|o| o.fill(0));
            return;
        }
        let mut row = 0usize;
        while row < out.len() {
            let g = (out.len() - row).min(4);
            let tb = &gftbls[row * k * TABLE_BYTES..(row + g) * k * TABLE_BYTES];
            let group = &mut out[row..row + g];
            // SAFETY: see the wrapper doc above.
            unsafe {
                match g {
                    4 => encode_group_avx2::<4>(tb, data, group),
                    3 => encode_group_avx2::<3>(tb, data, group),
                    2 => encode_group_avx2::<2>(tb, data, group),
                    _ => encode_group_avx2::<1>(tb, data, group),
                }
            }
            row += g;
        }
    }

    /// `dest ^= c * src`: the single-row update.
    pub(crate) fn mad_avx2(tbl: &[u8], src: &[u8], dest: &mut [u8]) {
        assert_eq!(tbl.len(), TABLE_BYTES, "mad takes exactly one table");
        assert_eq!(src.len(), dest.len(), "mad length mismatch");
        ACCEL_CENSUS_BYTES.fetch_add(src.len() as u64, Ordering::Relaxed);
        // SAFETY: handed out only after avx2 detection; table and slice lengths
        // asserted above.
        unsafe { update_group_avx2::<1>(tbl.as_ptr(), 0, src, &mut [dest]) }
    }

    // ---------------- SSSE3 ----------------

    /// One fused nibble encode step: `C` 16-byte chunks at offset `at`, each
    /// (row, source) table pair loaded once and shared by all `C` chunks. The
    /// first source writes the accumulators; the rest XOR in.
    ///
    /// # Safety
    /// SSSE3 enabled in the caller (this is inlined into it); `tp` is valid
    /// for `R * data.len()` tables with rows `data.len()` apart; `data` is not
    /// empty; every source and every `ops[r]` is valid for `at + 16 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `r`/`c` index parallel arrays
    unsafe fn ssse3_step<const R: usize, const C: usize>(
        tp: *const u8,
        data: &[&[u8]],
        ops: &[*mut u8; R],
        at: usize,
    ) {
        // Cannot wrap: the wrapper asserted `R * k * 32 <= gftbls.len()`.
        let row_stride = data.len().wrapping_mul(TABLE_BYTES);
        // SAFETY: bounds are this function's contract; see above.
        unsafe {
            let mask = _mm_set1_epi8(0x0f);
            let mut acc = [[_mm_setzero_si128(); C]; R];
            let mut t = tp;
            let mut first = true;
            for src in data {
                let sp = src.as_ptr().add(at);
                let mut lo = [_mm_setzero_si128(); C];
                let mut hi = [_mm_setzero_si128(); C];
                for c in 0..C {
                    let s = _mm_loadu_si128(sp.add(16 * c) as *const __m128i);
                    lo[c] = _mm_and_si128(s, mask);
                    hi[c] = _mm_and_si128(_mm_srli_epi64::<4>(s), mask);
                }
                for r in 0..R {
                    let m = t.add(row_stride.wrapping_mul(r));
                    let tlo = _mm_loadu_si128(m as *const __m128i);
                    let thi = _mm_loadu_si128(m.add(16) as *const __m128i);
                    for c in 0..C {
                        let p = _mm_xor_si128(
                            _mm_shuffle_epi8(tlo, lo[c]),
                            _mm_shuffle_epi8(thi, hi[c]),
                        );
                        acc[r][c] = if first {
                            p
                        } else {
                            _mm_xor_si128(acc[r][c], p)
                        };
                    }
                }
                first = false;
                t = t.add(TABLE_BYTES);
            }
            for r in 0..R {
                for c in 0..C {
                    _mm_storeu_si128(ops[r].add(at + 16 * c) as *mut __m128i, acc[r][c]);
                }
            }
        }
    }

    /// The 32-byte blocks of a three- or four-row SSSE3 group; returns the
    /// bytes done. See the gate in [`encode_group_ssse3`].
    ///
    /// # Safety
    /// As [`encode_group_ssse3`].
    #[target_feature(enable = "ssse3")]
    #[inline(never)]
    #[allow(clippy::needless_range_loop)] // `r` addresses the table block too
    unsafe fn encode_wide_ssse3<const R: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
    ) -> usize {
        let k = data.len();
        let len = out[0].len();
        let mask = _mm_set1_epi8(0x0f);
        let mut i = 0usize;
        while i + 32 <= len {
            let mut acc0 = [_mm_setzero_si128(); R];
            let mut acc1 = [_mm_setzero_si128(); R];
            for (j, src) in data.iter().enumerate() {
                // SAFETY: i + 32 <= len == src.len() (asserted by the wrapper).
                let (s0, s1) = unsafe {
                    (
                        _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i),
                        _mm_loadu_si128(src.as_ptr().add(i + 16) as *const __m128i),
                    )
                };
                let lo0 = _mm_and_si128(s0, mask);
                let hi0 = _mm_and_si128(_mm_srli_epi64::<4>(s0), mask);
                let lo1 = _mm_and_si128(s1, mask);
                let hi1 = _mm_and_si128(_mm_srli_epi64::<4>(s1), mask);
                for r in 0..R {
                    // SAFETY: (r*k + j + 1) * 32 <= gftbls.len() (asserted).
                    let (tlo, thi) = unsafe {
                        let t = gftbls.as_ptr().add((r * k + j) * TABLE_BYTES);
                        (
                            _mm_loadu_si128(t as *const __m128i),
                            _mm_loadu_si128(t.add(16) as *const __m128i),
                        )
                    };
                    acc0[r] = _mm_xor_si128(
                        acc0[r],
                        _mm_xor_si128(_mm_shuffle_epi8(tlo, lo0), _mm_shuffle_epi8(thi, hi0)),
                    );
                    acc1[r] = _mm_xor_si128(
                        acc1[r],
                        _mm_xor_si128(_mm_shuffle_epi8(tlo, lo1), _mm_shuffle_epi8(thi, hi1)),
                    );
                }
            }
            for r in 0..R {
                // SAFETY: i + 32 <= len == out[r].len() (asserted).
                unsafe {
                    _mm_storeu_si128(out[r].as_mut_ptr().add(i) as *mut __m128i, acc0[r]);
                    _mm_storeu_si128(out[r].as_mut_ptr().add(i + 16) as *mut __m128i, acc1[r]);
                }
            }
            i += 32;
        }
        i
    }

    /// Encode a group of `R` rows fused: double chunks, single chunks, then a
    /// tail that re-encodes the last 16 bytes as one whole vector (encode
    /// overwrites), or overlapped partial loads for shards under 16 bytes.
    ///
    /// # Safety
    /// Caller guarantees SSSE3 is available, `out.len() == R`, every slice in
    /// `data`/`out` has the same length, `data` is not empty, and `gftbls`
    /// holds `R * k` tables.
    #[target_feature(enable = "ssse3")]
    // The `for r in 0..R` shape is deliberate throughout these kernels: `r`
    // addresses the table block as well as the accumulator, and the
    // multi-chunk loops index several parallel arrays by it.
    #[allow(clippy::needless_range_loop)]
    unsafe fn encode_group_ssse3<const R: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
    ) {
        let len = out[0].len();
        let tp = gftbls.as_ptr();
        let mut i = 0usize;
        // SAFETY: every step stays at or below `len`, which the wrapper
        // asserted equals every slice's length; tables asserted likewise.
        unsafe {
            // Gated on the row count, a const, so the test is free: three and
            // four rows do better in the zero-accumulator loop, and only when
            // it has a frame of its own (inlined here it spills, +17%).
            if R >= 3 {
                i = encode_wide_ssse3::<R>(gftbls, data, out);
            }
            let ops: [*mut u8; R] = core::array::from_fn(|r| out[r].as_mut_ptr());
            let end = i + (len - i) / 32 * 32;
            while i < end {
                ssse3_step::<R, 2>(tp, data, &ops, i);
                i = i.wrapping_add(32);
            }
            if i + 16 <= len {
                ssse3_step::<R, 1>(tp, data, &ops, i);
                i += 16;
            }
            if i >= len {
                return;
            }
            if len >= 16 {
                return ssse3_step::<R, 1>(tp, data, &ops, len - 16);
            }
            let mask = _mm_set1_epi8(0x0f);
            for r in 0..R {
                let mut t = tp.add(r.wrapping_mul(data.len()).wrapping_mul(TABLE_BYTES));
                let mut acc = _mm_setzero_si128();
                for src in data {
                    let s = gather16(src.as_ptr(), len);
                    let lo = _mm_shuffle_epi8(
                        _mm_loadu_si128(t as *const __m128i),
                        _mm_and_si128(s, mask),
                    );
                    let hi = _mm_shuffle_epi8(
                        _mm_loadu_si128(t.add(16) as *const __m128i),
                        _mm_and_si128(_mm_srli_epi64::<4>(s), mask),
                    );
                    acc = _mm_xor_si128(acc, _mm_xor_si128(lo, hi));
                    t = t.add(TABLE_BYTES);
                }
                scatter16(ops[r], len, acc);
            }
        }
    }

    pub(crate) fn encode_ssse3(gftbls: &[u8], data: &[&[u8]], out: &mut [&mut [u8]]) {
        let k = data.len();
        if out.len() <= 2
            && raid_shaped(
                gftbls,
                data,
                out,
                tables::nibble_table,
                raid_xor_sse2,
                raid_pq_sse2,
            )
        {
            return;
        }
        let len = check_encode(gftbls, data, out, TABLE_BYTES);
        if k == 0 || len == 0 {
            // An empty sum is zero; the steps require a first source.
            out.iter_mut().for_each(|o| o.fill(0));
            return;
        }
        let mut row = 0usize;
        while row < out.len() {
            let g = (out.len() - row).min(4);
            let tb = &gftbls[row * k * TABLE_BYTES..(row + g) * k * TABLE_BYTES];
            let group = &mut out[row..row + g];
            // SAFETY: handed out only after ssse3 detection; lengths checked.
            unsafe {
                match g {
                    4 => encode_group_ssse3::<4>(tb, data, group),
                    3 => encode_group_ssse3::<3>(tb, data, group),
                    2 => encode_group_ssse3::<2>(tb, data, group),
                    _ => encode_group_ssse3::<1>(tb, data, group),
                }
            }
            row += g;
        }
    }

    /// `dest ^= c * src`: the single-row update.
    pub(crate) fn mad_ssse3(tbl: &[u8], src: &[u8], dest: &mut [u8]) {
        assert_eq!(tbl.len(), TABLE_BYTES, "mad takes exactly one table");
        assert_eq!(src.len(), dest.len(), "mad length mismatch");
        ACCEL_CENSUS_BYTES.fetch_add(src.len() as u64, Ordering::Relaxed);
        // SAFETY: handed out only after ssse3 detection; table and slice lengths
        // asserted above.
        unsafe { update_group_ssse3::<1>(tbl.as_ptr(), 0, src, &mut [dest]) }
    }

    // ---------------- GFNI (VEX-256) ----------------

    fn affine_at(gftbls: &[u8], index: usize) -> u64 {
        u64::from_le_bytes(
            gftbls[index * 8..index * 8 + 8]
                .try_into()
                .expect("checked by wrapper"),
        )
    }

    /// Load `n` (1..16) bytes so that [`scatter16`] with the same `n` puts
    /// every byte back where it came from: two overlapping halves of the
    /// largest power-of-two width that fits. Lane order is scrambled, which is
    /// harmless because every kernel op is byte-wise. SSE2 only (baseline).
    ///
    /// # Safety
    /// `p` valid for `n` bytes; `1 <= n < 16`.
    #[inline(always)]
    unsafe fn gather16(p: *const u8, n: usize) -> __m128i {
        // SAFETY: each branch reads [0, w) and [n - w, n) with w <= n.
        unsafe {
            if n >= 8 {
                let lo = (p as *const i64).read_unaligned();
                let hi = (p.add(n - 8) as *const i64).read_unaligned();
                _mm_set_epi64x(hi, lo)
            } else if n >= 4 {
                let lo = (p as *const u32).read_unaligned() as u64;
                let hi = (p.add(n - 4) as *const u32).read_unaligned() as u64;
                _mm_cvtsi64_si128((lo | hi << 32) as i64)
            } else {
                // 1..=3 bytes: first, middle, last (some coincide).
                let b = *p as u32 | (*p.add(n / 2) as u32) << 8 | (*p.add(n - 1) as u32) << 16;
                _mm_cvtsi32_si128(b as i32)
            }
        }
    }

    /// Inverse of [`gather16`]. Positions covered twice receive the same value
    /// twice, because both copies went through the same byte-wise operation.
    ///
    /// # Safety
    /// As [`gather16`], with `p` writable.
    #[inline(always)]
    unsafe fn scatter16(p: *mut u8, n: usize, x: __m128i) {
        // SAFETY: the write windows are exactly gather16's read windows.
        unsafe {
            if n >= 8 {
                (p as *mut i64).write_unaligned(_mm_cvtsi128_si64(x));
                (p.add(n - 8) as *mut i64)
                    .write_unaligned(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x)));
            } else if n >= 4 {
                let q = _mm_cvtsi128_si64(x) as u64;
                (p as *mut u32).write_unaligned(q as u32);
                (p.add(n - 4) as *mut u32).write_unaligned((q >> 32) as u32);
            } else {
                let b = _mm_cvtsi128_si32(x) as u32;
                *p = b as u8;
                *p.add(n / 2) = (b >> 8) as u8;
                *p.add(n - 1) = (b >> 16) as u8;
            }
        }
    }

    /// [`gather16`] widened to `1 <= n < 32`.
    ///
    /// # Safety
    /// AVX2 enabled in the caller; `p` valid for `n` bytes; `1 <= n < 32`.
    #[inline(always)]
    unsafe fn gather(p: *const u8, n: usize) -> __m256i {
        // SAFETY: 16 <= n reads [0, 16) and [n - 16, n); below that, gather16.
        unsafe {
            if n >= 16 {
                _mm256_loadu2_m128i(p.add(n - 16) as *const __m128i, p as *const __m128i)
            } else {
                _mm256_castsi128_si256(gather16(p, n))
            }
        }
    }

    /// Inverse of [`gather`].
    ///
    /// # Safety
    /// As [`gather`], with `p` writable.
    #[inline(always)]
    unsafe fn scatter(p: *mut u8, n: usize, v: __m256i) {
        // SAFETY: the write windows are exactly gather's read windows.
        unsafe {
            if n >= 16 {
                _mm256_storeu2_m128i(p.add(n - 16) as *mut __m128i, p as *mut __m128i, v);
            } else {
                scatter16(p, n, _mm256_castsi256_si128(v));
            }
        }
    }

    /// Finish bytes `[i, len)`, `len - i < 32`, of a GFNI encode group. Encode
    /// OVERWRITES, so a stripe of 32+ bytes just re-encodes its last 32 bytes
    /// as one whole vector; shorter stripes go through [`gather`]. The scalar
    /// loop this replaces was 73% of a 4127-byte encode (LEDGER 2026-12-17).
    ///
    /// # Safety
    /// As [`gfni_step`], for `len` bytes; `k >= 1`.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // see encode_group_avx2
    unsafe fn gfni_tail<const R: usize>(
        tp: *const u8,
        data: &[&[u8]],
        ops: &[*mut u8; R],
        i: usize,
        len: usize,
    ) {
        if i >= len {
            return;
        }
        // SAFETY: the window is [len - 32, len) or, below 32, gather/scatter's
        // [0, len); tables are this function's contract.
        unsafe {
            if len >= 32 {
                return gfni_step::<R, 1>(tp, data, ops, len - 32);
            }
            let row_stride = data.len().wrapping_mul(8);
            let mut acc = [_mm256_setzero_si256(); R];
            let mut t = tp;
            for src in data {
                let s = gather(src.as_ptr(), len);
                for r in 0..R {
                    let m = t.add(row_stride.wrapping_mul(r)) as *const i64;
                    let a = _mm256_set1_epi64x(m.read_unaligned());
                    acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8affine_epi64_epi8::<0>(s, a));
                }
                t = t.add(8);
            }
            for r in 0..R {
                scatter(ops[r], len, acc[r]);
            }
        }
    }

    /// One fused GFNI encode step: `C` 32-byte chunks at offset `at` for `R`
    /// rows, every (row, source) matrix broadcast once and shared by all `C`
    /// chunks. Register budget: `R*C` accumulators + `C` sources + 1 matrix
    /// (+1 scratch) must stay within 16 ymm — callers pick `(R, C)` from
    /// (1..=2, 4), (3..=6, 2) and (_, 1).
    ///
    /// The tables are read through a raw pointer on purpose: indexing the
    /// slice here put a bounds check and an overflow check on EVERY
    /// (row, source) pair, 72 of the 97 instructions per iteration at R = 8
    /// (LEDGER 2026-12-17).
    ///
    /// # Safety
    /// GFNI+AVX2 enabled in the caller (this is inlined into it); `tp` is valid
    /// for `R * data.len()` 8-byte tables with rows `data.len()` apart; every
    /// source and every `ops[r]` is valid for `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // see encode_group_avx2
    unsafe fn gfni_step<const R: usize, const C: usize>(
        tp: *const u8,
        data: &[&[u8]],
        ops: &[*mut u8; R],
        at: usize,
    ) {
        // Cannot wrap: the wrapper asserted `R * k * 8 <= gftbls.len()`.
        let row_stride = data.len().wrapping_mul(8);
        // SAFETY: bounds are this function's contract; see above.
        unsafe {
            // The first source WRITES the accumulators instead of XORing into
            // zeros: `2 * R * C` instructions per step saved.
            let mut acc = [[_mm256_setzero_si256(); C]; R];
            let (first, rest) = data.split_first().expect("k >= 1 checked by the wrapper");
            let mut s = [_mm256_setzero_si256(); C];
            for c in 0..C {
                s[c] = _mm256_loadu_si256(first.as_ptr().add(at + 32 * c) as *const __m256i);
            }
            for r in 0..R {
                let m = tp.add(row_stride.wrapping_mul(r)) as *const i64;
                let a = _mm256_set1_epi64x(m.read_unaligned());
                for c in 0..C {
                    acc[r][c] = _mm256_gf2p8affine_epi64_epi8::<0>(s[c], a);
                }
            }
            let mut t = tp;
            for src in rest {
                t = t.add(8);
                let sp = src.as_ptr().add(at);
                for c in 0..C {
                    s[c] = _mm256_loadu_si256(sp.add(32 * c) as *const __m256i);
                }
                for r in 0..R {
                    let m = t.add(row_stride.wrapping_mul(r)) as *const i64;
                    let a = _mm256_set1_epi64x(m.read_unaligned());
                    for c in 0..C {
                        acc[r][c] = _mm256_xor_si256(
                            acc[r][c],
                            _mm256_gf2p8affine_epi64_epi8::<0>(s[c], a),
                        );
                    }
                }
            }
            for r in 0..R {
                for c in 0..C {
                    _mm256_storeu_si256(ops[r].add(at + 32 * c) as *mut __m256i, acc[r][c]);
                }
            }
        }
    }

    /// Encode a group of `R` rows fused, `C` 32-byte chunks per iteration.
    ///
    /// # Safety
    /// Caller guarantees GFNI+AVX2, `out.len() == R`, equal slice lengths,
    /// and `R * k` 8-byte tables in `gftbls`.
    #[target_feature(enable = "gfni,avx2")]
    unsafe fn encode_group_gfni<const R: usize, const C: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
    ) {
        let len = out[0].len();
        let ops: [*mut u8; R] = core::array::from_fn(|r| out[r].as_mut_ptr());
        let tp = gftbls.as_ptr();
        let mut i = 0usize;
        // SAFETY: every step stays at or below `len`, which the wrapper
        // asserted equals every slice's length; tables asserted likewise.
        unsafe {
            let end = i + (len - i) / (32 * C) * (32 * C);
            while i < end {
                gfni_step::<R, C>(tp, data, &ops, i);
                i = i.wrapping_add(32 * C);
            }
            let end = i + (len - i) / 32 * 32;
            while i < end {
                gfni_step::<R, 1>(tp, data, &ops, i);
                i = i.wrapping_add(32);
            }
            gfni_tail::<R>(tp, data, &ops, i, len);
        }
    }

    /// One step of the register lane: `C` chunks at offset `at`, matrices and
    /// pointers already in registers. 8 matrices + 4 accumulators + 1 source
    /// + 1 scratch = 14 ymm at `(K, R, C) = (4, 2, 2)`.
    ///
    /// # Safety
    /// GFNI+AVX2 enabled in the caller; every pointer valid for
    /// `at + 32 * C` bytes; `K >= 1`.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // see encode_group_avx2
    unsafe fn gfni_reg_step<const K: usize, const R: usize, const C: usize>(
        mats: &[[__m256i; K]; R],
        srcs: &[*const u8; K],
        ops: &[*mut u8; R],
        at: usize,
    ) {
        // SAFETY: bounds are this function's contract.
        unsafe {
            for c in 0..C {
                let o = at + 32 * c;
                let s = _mm256_loadu_si256(srcs[0].add(o) as *const __m256i);
                let mut acc = [_mm256_setzero_si256(); R];
                for r in 0..R {
                    acc[r] = _mm256_gf2p8affine_epi64_epi8::<0>(s, mats[r][0]);
                }
                for j in 1..K {
                    let s = _mm256_loadu_si256(srcs[j].add(o) as *const __m256i);
                    for r in 0..R {
                        acc[r] = _mm256_xor_si256(
                            acc[r],
                            _mm256_gf2p8affine_epi64_epi8::<0>(s, mats[r][j]),
                        );
                    }
                }
                for r in 0..R {
                    _mm256_storeu_si256(ops[r].add(o) as *mut __m256i, acc[r]);
                }
            }
        }
    }

    /// Register-resident small-stripe variant: `K` and `R` monomorphized
    /// (`K*R <= 8`) so every matrix stays in a ymm register across the whole
    /// stripe and the source indexing is bounds-check-free. Motivated by the
    /// M5 ceiling probe: per-chunk matrix loads dominated the 4 KiB cell.
    ///
    /// # Safety
    /// Caller guarantees GFNI+AVX2, `data.len() == K`, `out.len() == R`,
    /// equal slice lengths, and `R * K` 8-byte tables in `gftbls`.
    #[target_feature(enable = "gfni,avx2")]
    #[allow(clippy::needless_range_loop)] // see encode_group_avx2
    unsafe fn encode_group_gfni_reg<const K: usize, const R: usize>(
        gftbls: &[u8],
        data: &[&[u8]],
        out: &mut [&mut [u8]],
    ) {
        let len = out[0].len();
        // Pointers live in registers too: reloading them from the slice
        // headers was 6 of the 33 instructions per 32 bytes at (4, 2).
        let srcs: [*const u8; K] = core::array::from_fn(|j| data[j].as_ptr());
        let ops: [*mut u8; R] = core::array::from_fn(|r| out[r].as_mut_ptr());
        let mut mats = [[_mm256_setzero_si256(); K]; R];
        for r in 0..R {
            for j in 0..K {
                mats[r][j] = _mm256_set1_epi64x(affine_at(gftbls, r * K + j) as i64);
            }
        }
        let mut i = 0usize;
        // SAFETY: each step stays at or below `len`, which the wrapper
        // asserted equals every slice's length.
        unsafe {
            let end = i + (len - i) / 64 * 64;
            while i < end {
                gfni_reg_step::<K, R, 2>(&mats, &srcs, &ops, i);
                i = i.wrapping_add(64);
            }
            if i + 32 <= len {
                gfni_reg_step::<K, R, 1>(&mats, &srcs, &ops, i);
                i += 32;
            }
            gfni_tail::<R>(gftbls.as_ptr(), data, &ops, i, len);
        }
    }

    /// Safe wrapper. SAFETY invariant: this fn pointer is only handed out by
    /// `kernels_at` after gfni+avx2 detection, and `check_encode` re-validated
    /// every slice length.
    pub(crate) fn encode_gfni(gftbls: &[u8], data: &[&[u8]], out: &mut [&mut [u8]]) {
        let k = data.len();
        if out.len() <= 2
            && raid_shaped(
                gftbls,
                data,
                out,
                tables::affine_table,
                raid_xor_avx2,
                raid_pq_gfni,
            )
        {
            return;
        }
        let len = check_encode(gftbls, data, out, tables::GFNI_TABLE_BYTES);
        if k == 0 || len == 0 {
            // An empty sum is zero; the steps below require a first source.
            out.iter_mut().for_each(|o| o.fill(0));
            return;
        }
        // Small-k lane: registers hold all matrices (groups of 2 keep K*R <= 8).
        if (1..=4).contains(&k) {
            let mut row = 0usize;
            while row < out.len() {
                let g = (out.len() - row).min(2);
                let tb = &gftbls[row * k * 8..(row + g) * k * 8];
                let group = &mut out[row..row + g];
                // SAFETY: see the wrapper doc above; k and g bounds hold by construction.
                unsafe {
                    match (k, g) {
                        (1, 1) => encode_group_gfni_reg::<1, 1>(tb, data, group),
                        (1, _) => encode_group_gfni_reg::<1, 2>(tb, data, group),
                        (2, 1) => encode_group_gfni_reg::<2, 1>(tb, data, group),
                        (2, _) => encode_group_gfni_reg::<2, 2>(tb, data, group),
                        (3, 1) => encode_group_gfni_reg::<3, 1>(tb, data, group),
                        (3, _) => encode_group_gfni_reg::<3, 2>(tb, data, group),
                        (4, 1) => encode_group_gfni_reg::<4, 1>(tb, data, group),
                        _ => encode_group_gfni_reg::<4, 2>(tb, data, group),
                    }
                }
                row += g;
            }
            return;
        }
        // Wide-k path: groups of up to SIX rows, the widest double-chunk shape
        // that fits 16 ymm (12 accumulators + 2 sources + 1 matrix + 1
        // scratch). Eight rows therefore run 6 + 2, not 8 single-chunk: a
        // matrix broadcast that serves one chunk is a third of the work.
        let mut row = 0usize;
        while row < out.len() {
            let g = (out.len() - row).min(6);
            let tb = &gftbls[row * k * 8..(row + g) * k * 8];
            let group = &mut out[row..row + g];
            // SAFETY: see the wrapper doc above.
            unsafe {
                match g {
                    6 => encode_group_gfni::<6, 2>(tb, data, group),
                    5 => encode_group_gfni::<5, 2>(tb, data, group),
                    4 => encode_group_gfni::<4, 2>(tb, data, group),
                    3 => encode_group_gfni::<3, 2>(tb, data, group),
                    2 => encode_group_gfni::<2, 4>(tb, data, group),
                    _ => encode_group_gfni::<1, 4>(tb, data, group),
                }
            }
            row += g;
        }
    }

    /// XOR `C` 32-byte chunks at offset `at` across every source.
    ///
    /// # Safety
    /// AVX2 enabled in the caller; `sources` not empty; every source and `dst`
    /// valid for `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn xor_step_avx2<const C: usize>(sources: &[&[u8]], dst: *mut u8, at: usize) {
        let (first, rest) = sources.split_first().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut a = [_mm256_setzero_si256(); C];
            for c in 0..C {
                a[c] = _mm256_loadu_si256(first.as_ptr().add(at + 32 * c) as *const __m256i);
            }
            for s in rest {
                let p = s.as_ptr().add(at);
                for c in 0..C {
                    a[c] =
                        _mm256_xor_si256(a[c], _mm256_loadu_si256(p.add(32 * c) as *const __m256i));
                }
            }
            for c in 0..C {
                _mm256_storeu_si256(dst.add(at + 32 * c) as *mut __m256i, a[c]);
            }
        }
    }

    /// XOR parity in one pass: 256-byte blocks, 32-byte steps, then the last
    /// 32 bytes again as one whole vector (XOR generation overwrites), or
    /// overlapped partial loads under 32 bytes.
    ///
    /// # Safety
    /// Caller guarantees AVX2, a non-empty `sources`, and equal slice lengths.
    #[target_feature(enable = "avx2")]
    unsafe fn raid_xor_avx2_inner(sources: &[&[u8]], parity: &mut [u8]) {
        let n = parity.len();
        let dst = parity.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let end = i + (n - i) / 256 * 256;
            while i < end {
                xor_step_avx2::<8>(sources, dst, i);
                i = i.wrapping_add(256);
            }
            let end = i + (n - i) / 32 * 32;
            while i < end {
                xor_step_avx2::<1>(sources, dst, i);
                i = i.wrapping_add(32);
            }
            if i >= n {
                return;
            }
            if n >= 32 {
                return xor_step_avx2::<1>(sources, dst, n - 32);
            }
            let mut a = _mm256_setzero_si256();
            for s in sources {
                a = _mm256_xor_si256(a, gather(s.as_ptr(), n));
            }
            scatter(dst, n, a);
        }
    }

    pub(crate) fn raid_xor_avx2(sources: &[&[u8]], parity: &mut [u8]) {
        for s in sources {
            assert_eq!(s.len(), parity.len(), "xor length mismatch");
        }
        assert!(sources.len() >= 2, "xor needs two sources");
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * parity.len()) as u64, Ordering::Relaxed);
        // SAFETY: handed out only after avx2 detection; lengths asserted.
        unsafe { raid_xor_avx2_inner(sources, parity) }
    }

    /// Multiply every byte lane by 2 in GF(2^8). `m` is the `AFFINE[2]` matrix
    /// when `GFNI`, else the splatted 0x1d fold polynomial.
    ///
    /// # Safety
    /// AVX2 (and GFNI when `GFNI`) enabled in the caller.
    #[inline(always)]
    unsafe fn mul2_avx2<const GFNI: bool>(q: __m256i, m: __m256i) -> __m256i {
        // SAFETY: features are this function's contract.
        unsafe {
            if GFNI {
                _mm256_gf2p8affine_epi64_epi8::<0>(q, m)
            } else {
                let fold = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_setzero_si256(), q), m);
                _mm256_xor_si256(_mm256_add_epi8(q, q), fold)
            }
        }
    }

    /// P+Q for `C` 32-byte chunks at offset `at`, Horner from the last source.
    /// The x2 recurrence is a serial chain per chunk, so `C` independent chains
    /// hide its latency.
    ///
    /// # Safety
    /// Features as [`mul2_avx2`]; `sources` not empty; every source, `p` and `q`
    /// valid for `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn pq_step_avx2<const C: usize, const GFNI: bool>(
        sources: &[&[u8]],
        p: *mut u8,
        q: *mut u8,
        m: __m256i,
        at: usize,
    ) {
        let (last, rest) = sources.split_last().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut pw = [_mm256_setzero_si256(); C];
            for c in 0..C {
                pw[c] = _mm256_loadu_si256(last.as_ptr().add(at + 32 * c) as *const __m256i);
            }
            let mut qw = pw;
            for s in rest.iter().rev() {
                let sp = s.as_ptr().add(at);
                for c in 0..C {
                    let v = _mm256_loadu_si256(sp.add(32 * c) as *const __m256i);
                    pw[c] = _mm256_xor_si256(pw[c], v);
                    qw[c] = _mm256_xor_si256(v, mul2_avx2::<GFNI>(qw[c], m));
                }
            }
            for c in 0..C {
                _mm256_storeu_si256(p.add(at + 32 * c) as *mut __m256i, pw[c]);
                _mm256_storeu_si256(q.add(at + 32 * c) as *mut __m256i, qw[c]);
            }
        }
    }

    /// The P+Q driver: quad chunks, single chunks, then the last 32 bytes again
    /// as one whole vector, or overlapped partial loads under 32 bytes.
    ///
    /// # Safety
    /// Features as [`mul2_avx2`]; `sources` not empty; equal slice lengths.
    #[inline(always)]
    unsafe fn pq_run_avx2<const GFNI: bool>(
        sources: &[&[u8]],
        p: &mut [u8],
        q: &mut [u8],
        m: __m256i,
    ) {
        let n = p.len();
        let (pp, qp) = (p.as_mut_ptr(), q.as_mut_ptr());
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let end = i + (n - i) / 128 * 128;
            while i < end {
                pq_step_avx2::<4, GFNI>(sources, pp, qp, m, i);
                i = i.wrapping_add(128);
            }
            let end = i + (n - i) / 32 * 32;
            while i < end {
                pq_step_avx2::<1, GFNI>(sources, pp, qp, m, i);
                i = i.wrapping_add(32);
            }
            if i >= n {
                return;
            }
            if n >= 32 {
                return pq_step_avx2::<1, GFNI>(sources, pp, qp, m, n - 32);
            }
            let (mut pw, mut qw) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for s in sources.iter().rev() {
                let v = gather(s.as_ptr(), n);
                pw = _mm256_xor_si256(pw, v);
                qw = _mm256_xor_si256(v, mul2_avx2::<GFNI>(qw, m));
            }
            scatter(pp, n, pw);
            scatter(qp, n, qw);
        }
    }

    /// AVX2 P+Q with the 4-op sign-mask doubling.
    ///
    /// # Safety
    /// Caller guarantees AVX2, a non-empty `sources`, and equal slice lengths.
    #[target_feature(enable = "avx2")]
    unsafe fn raid_pq_avx2_inner(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) {
        // SAFETY: forwarded contract.
        unsafe { pq_run_avx2::<false>(sources, p, q, _mm256_set1_epi8(0x1d)) }
    }

    pub(crate) fn raid_pq_avx2(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) {
        assert_eq!(p.len(), q.len(), "p/q length mismatch");
        for s in sources {
            assert_eq!(s.len(), p.len(), "pq length mismatch");
        }
        assert!(sources.len() >= 2, "pq needs two sources");
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * p.len()) as u64, Ordering::Relaxed);
        // SAFETY: handed out only after avx2 detection; lengths asserted.
        unsafe { raid_pq_avx2_inner(sources, p, q) }
    }

    /// AVX2-GFNI P+Q: the doubling is ONE `GF2P8AFFINEQB` against the proven
    /// `AFFINE[2]` matrix.
    ///
    /// # Safety
    /// Caller guarantees AVX2+GFNI, a non-empty `sources`, and equal lengths.
    #[target_feature(enable = "avx2,gfni")]
    unsafe fn raid_pq_gfni_inner(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) {
        let m = _mm256_set1_epi64x(tables::AFFINE[2] as i64);
        // SAFETY: forwarded contract.
        unsafe { pq_run_avx2::<true>(sources, p, q, m) }
    }

    pub(crate) fn raid_pq_gfni(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) {
        assert_eq!(p.len(), q.len(), "p/q length mismatch");
        for s in sources {
            assert_eq!(s.len(), p.len(), "pq length mismatch");
        }
        assert!(sources.len() >= 2, "pq needs two sources");
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * p.len()) as u64, Ordering::Relaxed);
        // SAFETY: handed out only after avx2+gfni detection; lengths asserted.
        unsafe { raid_pq_gfni_inner(sources, p, q) }
    }

    /// XOR `C` 16-byte chunks at offset `at` across every source.
    ///
    /// # Safety
    /// SSE2 enabled in the caller; `sources` not empty; every source and `dst`
    /// valid for `at + 16 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn xor_step_sse2<const C: usize>(sources: &[&[u8]], dst: *mut u8, at: usize) {
        let (first, rest) = sources.split_first().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut a = [_mm_setzero_si128(); C];
            for c in 0..C {
                a[c] = _mm_loadu_si128(first.as_ptr().add(at + 16 * c) as *const __m128i);
            }
            for s in rest {
                let p = s.as_ptr().add(at);
                for c in 0..C {
                    a[c] = _mm_xor_si128(a[c], _mm_loadu_si128(p.add(16 * c) as *const __m128i));
                }
            }
            for c in 0..C {
                _mm_storeu_si128(dst.add(at + 16 * c) as *mut __m128i, a[c]);
            }
        }
    }

    /// XOR parity in one pass: 128-byte blocks, 16-byte steps, then the last
    /// 16 bytes again as one whole vector (XOR generation overwrites), or
    /// overlapped partial loads under 16 bytes.
    ///
    /// # Safety
    /// Caller guarantees SSE2, a non-empty `sources`, and equal slice lengths.
    unsafe fn raid_xor_sse2_inner(sources: &[&[u8]], parity: &mut [u8]) {
        let n = parity.len();
        let dst = parity.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let end = i + (n - i) / 128 * 128;
            while i < end {
                xor_step_sse2::<8>(sources, dst, i);
                i = i.wrapping_add(128);
            }
            let end = i + (n - i) / 16 * 16;
            while i < end {
                xor_step_sse2::<1>(sources, dst, i);
                i = i.wrapping_add(16);
            }
            if i >= n {
                return;
            }
            if n >= 16 {
                return xor_step_sse2::<1>(sources, dst, n - 16);
            }
            let mut a = _mm_setzero_si128();
            for s in sources {
                a = _mm_xor_si128(a, gather16(s.as_ptr(), n));
            }
            scatter16(dst, n, a);
        }
    }

    /// Multiply every byte lane by 2 in GF(2^8); `m` is the splatted 0x1d.
    ///
    /// # Safety
    /// SSE2 (baseline).
    #[inline(always)]
    unsafe fn mul2_sse2(q: __m128i, m: __m128i) -> __m128i {
        // SAFETY: SSE2 is baseline on x86-64; no memory is touched.
        unsafe {
            let fold = _mm_and_si128(_mm_cmpgt_epi8(_mm_setzero_si128(), q), m);
            _mm_xor_si128(_mm_add_epi8(q, q), fold)
        }
    }

    /// P+Q for `C` 16-byte chunks at offset `at`, Horner from the last source.
    /// The x2 recurrence is a serial chain per chunk, so `C` independent chains
    /// hide its latency.
    ///
    /// # Safety
    /// Features as [`mul2_sse2`]; `sources` not empty; every source, `p` and `q`
    /// valid for `at + 16 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn pq_step_sse2<const C: usize>(
        sources: &[&[u8]],
        p: *mut u8,
        q: *mut u8,
        m: __m128i,
        at: usize,
    ) {
        let (last, rest) = sources.split_last().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut pw = [_mm_setzero_si128(); C];
            for c in 0..C {
                pw[c] = _mm_loadu_si128(last.as_ptr().add(at + 16 * c) as *const __m128i);
            }
            let mut qw = pw;
            for s in rest.iter().rev() {
                let sp = s.as_ptr().add(at);
                for c in 0..C {
                    let v = _mm_loadu_si128(sp.add(16 * c) as *const __m128i);
                    pw[c] = _mm_xor_si128(pw[c], v);
                    qw[c] = _mm_xor_si128(v, mul2_sse2(qw[c], m));
                }
            }
            for c in 0..C {
                _mm_storeu_si128(p.add(at + 16 * c) as *mut __m128i, pw[c]);
                _mm_storeu_si128(q.add(at + 16 * c) as *mut __m128i, qw[c]);
            }
        }
    }

    /// The P+Q driver: quad chunks, single chunks, then the last 16 bytes again
    /// as one whole vector, or overlapped partial loads under 16 bytes.
    ///
    /// # Safety
    /// Features as [`mul2_sse2`]; `sources` not empty; equal slice lengths.
    #[inline(always)]
    unsafe fn pq_run_sse2(sources: &[&[u8]], p: &mut [u8], q: &mut [u8], m: __m128i) {
        let n = p.len();
        let (pp, qp) = (p.as_mut_ptr(), q.as_mut_ptr());
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let end = i + (n - i) / 64 * 64;
            while i < end {
                pq_step_sse2::<4>(sources, pp, qp, m, i);
                i = i.wrapping_add(64);
            }
            let end = i + (n - i) / 16 * 16;
            while i < end {
                pq_step_sse2::<1>(sources, pp, qp, m, i);
                i = i.wrapping_add(16);
            }
            if i >= n {
                return;
            }
            if n >= 16 {
                return pq_step_sse2::<1>(sources, pp, qp, m, n - 16);
            }
            let (mut pw, mut qw) = (_mm_setzero_si128(), _mm_setzero_si128());
            for s in sources.iter().rev() {
                let v = gather16(s.as_ptr(), n);
                pw = _mm_xor_si128(pw, v);
                qw = _mm_xor_si128(v, mul2_sse2(qw, m));
            }
            scatter16(pp, n, pw);
            scatter16(qp, n, qw);
        }
    }

    /// SSE2 (baseline) RAID fallback: same single-pass fold shapes at 16-byte
    /// width, two streams per 32-byte chunk. No detection — SSE2 is x86-64
    /// baseline, so these are safe plain functions.
    pub(crate) fn raid_xor_sse2(sources: &[&[u8]], parity: &mut [u8]) {
        for s in sources {
            assert_eq!(s.len(), parity.len(), "xor length mismatch");
        }
        assert!(sources.len() >= 2, "xor needs two sources");
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * parity.len()) as u64, Ordering::Relaxed);
        // SAFETY: SSE2 is baseline on x86-64; lengths asserted.
        unsafe { raid_xor_sse2_inner(sources, parity) }
    }

    pub(crate) fn raid_pq_sse2(sources: &[&[u8]], p: &mut [u8], q: &mut [u8]) {
        assert_eq!(p.len(), q.len(), "p/q length mismatch");
        for s in sources {
            assert_eq!(s.len(), p.len(), "pq length mismatch");
        }
        assert!(sources.len() >= 2, "pq needs two sources");
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * p.len()) as u64, Ordering::Relaxed);
        // SAFETY: SSE2 is baseline on x86-64; lengths asserted.
        unsafe { pq_run_sse2(sources, p, q, _mm_set1_epi8(0x1d)) }
    }

    /// Shared validation for fused update wrappers.
    fn check_update(
        gftbls: &[u8],
        k: usize,
        vec_i: usize,
        src: &[u8],
        outs: &[&mut [u8]],
        tb: usize,
    ) {
        assert!(vec_i < k, "source index in range");
        assert!(
            update_table_bytes(outs.len(), k, vec_i, tb).is_some_and(|need| gftbls.len() >= need),
            "gftbls too short"
        );
        assert!(
            outs.iter().fold(0, |d, o| d | (o.len() ^ src.len())) == 0,
            "update length mismatch"
        );
        ACCEL_CENSUS_BYTES.fetch_add(src.len() as u64, Ordering::Relaxed);
    }

    /// Fold one source into `R` rows: `outs[r] ^= c[r] * src`. Tables and
    /// output pointers stay in registers for the whole shard; the last partial
    /// vector goes through overlapped partial loads, so no length is scalar.
    ///
    /// # Safety
    /// Caller guarantees GFNI, `outs.len() == R`, every slice as long as
    /// `src`, and `tp` valid for `R` tables `stride` bytes apart.
    #[target_feature(enable = "gfni,avx2")]
    #[allow(clippy::needless_range_loop)] // `r` indexes parallel arrays
    unsafe fn update_group_gfni<const R: usize>(
        tp: *const u8,
        stride: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        let n = src.len();
        let sp = src.as_ptr();
        let ops: [*mut u8; R] = core::array::from_fn(|r| outs[r].as_mut_ptr());
        // SAFETY: every window ends at or below n == every slice's len; the
        // tables are this function's contract.
        unsafe {
            let mut t = [_mm256_setzero_si256(); R];
            for r in 0..R {
                let m = tp.add(stride.wrapping_mul(r));
                t[r] = _mm256_set1_epi64x((m as *const i64).read_unaligned());
            }
            let mut i = 0usize;
            // One or two rows leave registers and ports idle at two chunks.
            let end = if R <= 2 { n / 128 * 128 } else { 0 };
            while i < end {
                for c in 0..4 {
                    let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                    for r in 0..R {
                        let o = ops[r].add(i + 32 * c) as *mut __m256i;
                        let p = _mm256_gf2p8affine_epi64_epi8::<0>(s, t[r]);
                        _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                    }
                }
                i = i.wrapping_add(128);
            }
            let end = i + (n - i) / 64 * 64;
            while i < end {
                for c in 0..2 {
                    let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                    for r in 0..R {
                        let o = ops[r].add(i + 32 * c) as *mut __m256i;
                        let p = _mm256_gf2p8affine_epi64_epi8::<0>(s, t[r]);
                        _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                    }
                }
                i = i.wrapping_add(64);
            }
            if i + 32 <= n {
                let c = 0;
                let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                for r in 0..R {
                    let o = ops[r].add(i + 32 * c) as *mut __m256i;
                    let p = _mm256_gf2p8affine_epi64_epi8::<0>(s, t[r]);
                    _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                }
                i += 32;
            }
            let rem = n - i;
            if rem == 0 {
                return;
            }
            let s = gather(sp.add(i), rem);
            for r in 0..R {
                let o = ops[r].add(i);
                let p = _mm256_gf2p8affine_epi64_epi8::<0>(s, t[r]);
                scatter(o, rem, _mm256_xor_si256(p, gather(o, rem)));
            }
        }
    }

    pub(crate) fn update_gfni(
        gftbls: &[u8],
        k: usize,
        vec_i: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        check_update(gftbls, k, vec_i, src, outs, tables::GFNI_TABLE_BYTES);
        // May wrap only with a single row, where it is multiplied by zero:
        // for more, check_update bounded `k`.
        let stride = k.wrapping_mul(tables::GFNI_TABLE_BYTES);
        for (g, group) in outs.chunks_mut(8).enumerate() {
            // SAFETY: handed out only after gfni detection; check_update bounded
            // the last row's table and every slice length.
            unsafe {
                let tp = gftbls
                    .as_ptr()
                    .add(g * 8 * stride + vec_i * tables::GFNI_TABLE_BYTES);
                match group.len() {
                    8 => update_group_gfni::<8>(tp, stride, src, group),
                    7 => update_group_gfni::<7>(tp, stride, src, group),
                    6 => update_group_gfni::<6>(tp, stride, src, group),
                    5 => update_group_gfni::<5>(tp, stride, src, group),
                    4 => update_group_gfni::<4>(tp, stride, src, group),
                    3 => update_group_gfni::<3>(tp, stride, src, group),
                    2 => update_group_gfni::<2>(tp, stride, src, group),
                    _ => update_group_gfni::<1>(tp, stride, src, group),
                }
            }
        }
    }

    /// Fold one source into `R` rows: `outs[r] ^= c[r] * src`. Tables and
    /// output pointers stay in registers for the whole shard; the last partial
    /// vector goes through overlapped partial loads, so no length is scalar.
    ///
    /// # Safety
    /// Caller guarantees AVX2, `outs.len() == R`, every slice as long as
    /// `src`, and `tp` valid for `R` tables `stride` bytes apart.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::needless_range_loop)] // `r` indexes parallel arrays
    unsafe fn update_group_avx2<const R: usize>(
        tp: *const u8,
        stride: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        let n = src.len();
        let sp = src.as_ptr();
        let ops: [*mut u8; R] = core::array::from_fn(|r| outs[r].as_mut_ptr());
        // SAFETY: every window ends at or below n == every slice's len; the
        // tables are this function's contract.
        unsafe {
            let mask = _mm256_set1_epi8(0x0f);
            let mut t = [(_mm256_setzero_si256(), _mm256_setzero_si256()); R];
            for r in 0..R {
                let m = tp.add(stride.wrapping_mul(r));
                t[r] = (
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(m as *const __m128i)),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(m.add(16) as *const __m128i)),
                );
            }
            let mut i = 0usize;
            // One or two rows leave registers and ports idle at two chunks.
            let end = if R <= 2 { n / 128 * 128 } else { 0 };
            while i < end {
                for c in 0..4 {
                    let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                    let lo = _mm256_and_si256(s, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask);
                    for r in 0..R {
                        let o = ops[r].add(i + 32 * c) as *mut __m256i;
                        let p = _mm256_xor_si256(
                            _mm256_shuffle_epi8(t[r].0, lo),
                            _mm256_shuffle_epi8(t[r].1, hi),
                        );
                        _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                    }
                }
                i = i.wrapping_add(128);
            }
            let end = i + (n - i) / 64 * 64;
            while i < end {
                for c in 0..2 {
                    let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                    let lo = _mm256_and_si256(s, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask);
                    for r in 0..R {
                        let o = ops[r].add(i + 32 * c) as *mut __m256i;
                        let p = _mm256_xor_si256(
                            _mm256_shuffle_epi8(t[r].0, lo),
                            _mm256_shuffle_epi8(t[r].1, hi),
                        );
                        _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                    }
                }
                i = i.wrapping_add(64);
            }
            if i + 32 <= n {
                let c = 0;
                let s = _mm256_loadu_si256(sp.add(i + 32 * c) as *const __m256i);
                let lo = _mm256_and_si256(s, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask);
                for r in 0..R {
                    let o = ops[r].add(i + 32 * c) as *mut __m256i;
                    let p = _mm256_xor_si256(
                        _mm256_shuffle_epi8(t[r].0, lo),
                        _mm256_shuffle_epi8(t[r].1, hi),
                    );
                    _mm256_storeu_si256(o, _mm256_xor_si256(p, _mm256_loadu_si256(o)));
                }
                i += 32;
            }
            let rem = n - i;
            if rem == 0 {
                return;
            }
            let s = gather(sp.add(i), rem);
            let lo = _mm256_and_si256(s, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi64::<4>(s), mask);
            for r in 0..R {
                let o = ops[r].add(i);
                let p = _mm256_xor_si256(
                    _mm256_shuffle_epi8(t[r].0, lo),
                    _mm256_shuffle_epi8(t[r].1, hi),
                );
                scatter(o, rem, _mm256_xor_si256(p, gather(o, rem)));
            }
        }
    }

    pub(crate) fn update_avx2(
        gftbls: &[u8],
        k: usize,
        vec_i: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        check_update(gftbls, k, vec_i, src, outs, TABLE_BYTES);
        // May wrap only with a single row, where it is multiplied by zero:
        // for more, check_update bounded `k`.
        let stride = k.wrapping_mul(TABLE_BYTES);
        for (g, group) in outs.chunks_mut(4).enumerate() {
            // SAFETY: handed out only after avx2 detection; check_update bounded
            // the last row's table and every slice length.
            unsafe {
                let tp = gftbls.as_ptr().add(g * 4 * stride + vec_i * TABLE_BYTES);
                match group.len() {
                    4 => update_group_avx2::<4>(tp, stride, src, group),
                    3 => update_group_avx2::<3>(tp, stride, src, group),
                    2 => update_group_avx2::<2>(tp, stride, src, group),
                    _ => update_group_avx2::<1>(tp, stride, src, group),
                }
            }
        }
    }

    /// Fold one source into `R` rows: `outs[r] ^= c[r] * src`. Tables and
    /// output pointers stay in registers for the whole shard; the last partial
    /// vector goes through overlapped partial loads, so no length is scalar.
    ///
    /// # Safety
    /// Caller guarantees SSSE3, `outs.len() == R`, every slice as long as
    /// `src`, and `tp` valid for `R` tables `stride` bytes apart.
    #[target_feature(enable = "ssse3")]
    #[allow(clippy::needless_range_loop)] // `r` indexes parallel arrays
    unsafe fn update_group_ssse3<const R: usize>(
        tp: *const u8,
        stride: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        let n = src.len();
        let sp = src.as_ptr();
        let ops: [*mut u8; R] = core::array::from_fn(|r| outs[r].as_mut_ptr());
        // SAFETY: every window ends at or below n == every slice's len; the
        // tables are this function's contract.
        unsafe {
            let mask = _mm_set1_epi8(0x0f);
            let mut t = [(_mm_setzero_si128(), _mm_setzero_si128()); R];
            for r in 0..R {
                let m = tp.add(stride.wrapping_mul(r));
                t[r] = (
                    _mm_loadu_si128(m as *const __m128i),
                    _mm_loadu_si128(m.add(16) as *const __m128i),
                );
            }
            let mut i = 0usize;
            // One or two rows leave registers and ports idle at two chunks.
            let end = if R <= 2 { n / 64 * 64 } else { 0 };
            while i < end {
                for c in 0..4 {
                    let s = _mm_loadu_si128(sp.add(i + 16 * c) as *const __m128i);
                    let lo = _mm_and_si128(s, mask);
                    let hi = _mm_and_si128(_mm_srli_epi64::<4>(s), mask);
                    for r in 0..R {
                        let o = ops[r].add(i + 16 * c) as *mut __m128i;
                        let p = _mm_xor_si128(
                            _mm_shuffle_epi8(t[r].0, lo),
                            _mm_shuffle_epi8(t[r].1, hi),
                        );
                        _mm_storeu_si128(o, _mm_xor_si128(p, _mm_loadu_si128(o)));
                    }
                }
                i = i.wrapping_add(64);
            }
            let end = i + (n - i) / 32 * 32;
            while i < end {
                for c in 0..2 {
                    let s = _mm_loadu_si128(sp.add(i + 16 * c) as *const __m128i);
                    let lo = _mm_and_si128(s, mask);
                    let hi = _mm_and_si128(_mm_srli_epi64::<4>(s), mask);
                    for r in 0..R {
                        let o = ops[r].add(i + 16 * c) as *mut __m128i;
                        let p = _mm_xor_si128(
                            _mm_shuffle_epi8(t[r].0, lo),
                            _mm_shuffle_epi8(t[r].1, hi),
                        );
                        _mm_storeu_si128(o, _mm_xor_si128(p, _mm_loadu_si128(o)));
                    }
                }
                i = i.wrapping_add(32);
            }
            if i + 16 <= n {
                let c = 0;
                let s = _mm_loadu_si128(sp.add(i + 16 * c) as *const __m128i);
                let lo = _mm_and_si128(s, mask);
                let hi = _mm_and_si128(_mm_srli_epi64::<4>(s), mask);
                for r in 0..R {
                    let o = ops[r].add(i + 16 * c) as *mut __m128i;
                    let p =
                        _mm_xor_si128(_mm_shuffle_epi8(t[r].0, lo), _mm_shuffle_epi8(t[r].1, hi));
                    _mm_storeu_si128(o, _mm_xor_si128(p, _mm_loadu_si128(o)));
                }
                i += 16;
            }
            let rem = n - i;
            if rem == 0 {
                return;
            }
            let s = gather16(sp.add(i), rem);
            let lo = _mm_and_si128(s, mask);
            let hi = _mm_and_si128(_mm_srli_epi64::<4>(s), mask);
            for r in 0..R {
                let o = ops[r].add(i);
                let p = _mm_xor_si128(_mm_shuffle_epi8(t[r].0, lo), _mm_shuffle_epi8(t[r].1, hi));
                scatter16(o, rem, _mm_xor_si128(p, gather16(o, rem)));
            }
        }
    }

    pub(crate) fn update_ssse3(
        gftbls: &[u8],
        k: usize,
        vec_i: usize,
        src: &[u8],
        outs: &mut [&mut [u8]],
    ) {
        check_update(gftbls, k, vec_i, src, outs, TABLE_BYTES);
        // May wrap only with a single row, where it is multiplied by zero:
        // for more, check_update bounded `k`.
        let stride = k.wrapping_mul(TABLE_BYTES);
        for (g, group) in outs.chunks_mut(4).enumerate() {
            // SAFETY: handed out only after ssse3 detection; check_update bounded
            // the last row's table and every slice length.
            unsafe {
                let tp = gftbls.as_ptr().add(g * 4 * stride + vec_i * TABLE_BYTES);
                match group.len() {
                    4 => update_group_ssse3::<4>(tp, stride, src, group),
                    3 => update_group_ssse3::<3>(tp, stride, src, group),
                    2 => update_group_ssse3::<2>(tp, stride, src, group),
                    _ => update_group_ssse3::<1>(tp, stride, src, group),
                }
            }
        }
    }

    /// `dest ^= c * src`: the single-row update.
    pub(crate) fn mad_gfni(tbl: &[u8], src: &[u8], dest: &mut [u8]) {
        assert_eq!(
            tbl.len(),
            tables::GFNI_TABLE_BYTES,
            "mad takes exactly one table"
        );
        assert_eq!(src.len(), dest.len(), "mad length mismatch");
        ACCEL_CENSUS_BYTES.fetch_add(src.len() as u64, Ordering::Relaxed);
        // SAFETY: handed out only after gfni detection; table and slice lengths
        // asserted above.
        unsafe { update_group_gfni::<1>(tbl.as_ptr(), 0, src, &mut [dest]) }
    }

    // ---------------- RAID checkers ----------------

    /// XOR `C` chunks at `at` across every vector and OR the residues: the
    /// result is all-zero exactly when those bytes are consistent.
    ///
    /// # Safety
    /// AVX2 enabled in the caller; `vects` not empty; every vector valid for
    /// `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn xor_residue<const C: usize>(vects: &[&[u8]], at: usize) -> __m256i {
        let (first, rest) = vects.split_first().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut a = [_mm256_setzero_si256(); C];
            for c in 0..C {
                a[c] = _mm256_loadu_si256(first.as_ptr().add(at + 32 * c) as *const __m256i);
            }
            for s in rest {
                let p = s.as_ptr().add(at);
                for c in 0..C {
                    a[c] =
                        _mm256_xor_si256(a[c], _mm256_loadu_si256(p.add(32 * c) as *const __m256i));
                }
            }
            let mut o = a[0];
            for c in 1..C {
                o = _mm256_or_si256(o, a[c]);
            }
            o
        }
    }

    /// # Safety
    /// Caller guarantees AVX2, a non-empty `vects`, and equal slice lengths.
    #[target_feature(enable = "avx2")]
    unsafe fn xor_check_avx2_inner(vects: &[&[u8]]) -> bool {
        let n = vects[0].len();
        let clean = |v: __m256i| _mm256_testz_si256(v, v) == 1;
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let end = n / 256 * 256;
            while i < end {
                if !clean(xor_residue::<8>(vects, i)) {
                    return false;
                }
                i = i.wrapping_add(256);
            }
            let end = i + (n - i) / 32 * 32;
            while i < end {
                if !clean(xor_residue::<1>(vects, i)) {
                    return false;
                }
                i = i.wrapping_add(32);
            }
            if i >= n {
                return true;
            }
            if n >= 32 {
                return clean(xor_residue::<1>(vects, n - 32));
            }
            let mut a = _mm256_setzero_si256();
            for s in vects {
                a = _mm256_xor_si256(a, gather(s.as_ptr(), n));
            }
            clean(a)
        }
    }

    pub(crate) fn xor_check_avx2(vects: &[&[u8]]) -> bool {
        assert!(vects.len() >= 2, "xor check needs two vectors");
        let n = vects[0].len();
        assert!(
            vects.iter().fold(0, |d, s| d | (s.len() ^ n)) == 0,
            "xor check length mismatch"
        );
        ACCEL_CENSUS_BYTES.fetch_add((vects.len() * n) as u64, Ordering::Relaxed);
        // SAFETY: handed out only after avx2 detection; lengths asserted.
        unsafe { xor_check_avx2_inner(vects) }
    }

    /// Recompute P and Q for `C` chunks at `at` and OR their differences from
    /// the stored parity.
    ///
    /// # Safety
    /// Features as [`mul2_avx2`]; `sources` not empty; every source, `p` and
    /// `q` valid for `at + 32 * C` bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)] // `c` is also the byte offset
    unsafe fn pq_residue<const C: usize, const GFNI: bool>(
        sources: &[&[u8]],
        p: *const u8,
        q: *const u8,
        m: __m256i,
        at: usize,
    ) -> __m256i {
        let (last, rest) = sources.split_last().expect("asserted by the wrapper");
        // SAFETY: bounds are this function's contract.
        unsafe {
            let mut pw = [_mm256_setzero_si256(); C];
            for c in 0..C {
                pw[c] = _mm256_loadu_si256(last.as_ptr().add(at + 32 * c) as *const __m256i);
            }
            let mut qw = pw;
            for s in rest.iter().rev() {
                let sp = s.as_ptr().add(at);
                for c in 0..C {
                    let v = _mm256_loadu_si256(sp.add(32 * c) as *const __m256i);
                    pw[c] = _mm256_xor_si256(pw[c], v);
                    qw[c] = _mm256_xor_si256(v, mul2_avx2::<GFNI>(qw[c], m));
                }
            }
            let mut o = _mm256_setzero_si256();
            for c in 0..C {
                let pv = _mm256_loadu_si256(p.add(at + 32 * c) as *const __m256i);
                let qv = _mm256_loadu_si256(q.add(at + 32 * c) as *const __m256i);
                o = _mm256_or_si256(o, _mm256_xor_si256(pw[c], pv));
                o = _mm256_or_si256(o, _mm256_xor_si256(qw[c], qv));
            }
            o
        }
    }

    /// # Safety
    /// Features as [`mul2_avx2`]; `sources` not empty; equal slice lengths.
    #[inline(always)]
    unsafe fn pq_check_run<const GFNI: bool>(
        sources: &[&[u8]],
        p: &[u8],
        q: &[u8],
        m: __m256i,
    ) -> bool {
        let n = p.len();
        let (pp, qp) = (p.as_ptr(), q.as_ptr());
        let mut i = 0usize;
        // SAFETY: every window ends at or below n == every slice's len.
        unsafe {
            let clean = |v: __m256i| _mm256_testz_si256(v, v) == 1;
            let end = n / 128 * 128;
            while i < end {
                if !clean(pq_residue::<4, GFNI>(sources, pp, qp, m, i)) {
                    return false;
                }
                i = i.wrapping_add(128);
            }
            let end = i + (n - i) / 32 * 32;
            while i < end {
                if !clean(pq_residue::<1, GFNI>(sources, pp, qp, m, i)) {
                    return false;
                }
                i = i.wrapping_add(32);
            }
            if i >= n {
                return true;
            }
            if n >= 32 {
                return clean(pq_residue::<1, GFNI>(sources, pp, qp, m, n - 32));
            }
            let (mut pw, mut qw) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for s in sources.iter().rev() {
                let v = gather(s.as_ptr(), n);
                pw = _mm256_xor_si256(pw, v);
                qw = _mm256_xor_si256(v, mul2_avx2::<GFNI>(qw, m));
            }
            clean(_mm256_or_si256(
                _mm256_xor_si256(pw, gather(pp, n)),
                _mm256_xor_si256(qw, gather(qp, n)),
            ))
        }
    }

    /// # Safety
    /// Caller guarantees AVX2, a non-empty `sources`, and equal slice lengths.
    #[target_feature(enable = "avx2")]
    unsafe fn pq_check_avx2_inner(sources: &[&[u8]], p: &[u8], q: &[u8]) -> bool {
        // SAFETY: forwarded contract.
        unsafe { pq_check_run::<false>(sources, p, q, _mm256_set1_epi8(0x1d)) }
    }

    /// # Safety
    /// Caller guarantees AVX2+GFNI, a non-empty `sources`, and equal lengths.
    #[target_feature(enable = "avx2,gfni")]
    unsafe fn pq_check_gfni_inner(sources: &[&[u8]], p: &[u8], q: &[u8]) -> bool {
        let m = _mm256_set1_epi64x(tables::AFFINE[2] as i64);
        // SAFETY: forwarded contract.
        unsafe { pq_check_run::<true>(sources, p, q, m) }
    }

    fn check_pq(sources: &[&[u8]], p: &[u8], q: &[u8]) {
        assert!(sources.len() >= 2, "pq check needs two sources");
        let n = p.len();
        assert!(
            sources.iter().fold(q.len() ^ n, |d, s| d | (s.len() ^ n)) == 0,
            "pq check length mismatch"
        );
        ACCEL_CENSUS_BYTES.fetch_add((sources.len() * n) as u64, Ordering::Relaxed);
    }

    pub(crate) fn pq_check_avx2(sources: &[&[u8]], p: &[u8], q: &[u8]) -> bool {
        check_pq(sources, p, q);
        // SAFETY: handed out only after avx2 detection; lengths asserted.
        unsafe { pq_check_avx2_inner(sources, p, q) }
    }

    pub(crate) fn pq_check_gfni(sources: &[&[u8]], p: &[u8], q: &[u8]) -> bool {
        check_pq(sources, p, q);
        // SAFETY: handed out only after avx2+gfni detection; lengths asserted.
        unsafe { pq_check_gfni_inner(sources, p, q) }
    }
}
