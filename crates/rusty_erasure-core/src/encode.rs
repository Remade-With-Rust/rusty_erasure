//! The `Coder`: encode, incremental update, verify, and recover — ISA-L's
//! `ec_encode_data` / `ec_encode_data_update` semantics plus the recovery flow
//! ISA-L leaves as an exercise, all behind validated, panic-free APIs.
//!
//! Conformance: `encode` and `update` are byte-identical to ISA-L's `_base`
//! implementations (golden-vector gated); a completed `update` sequence is
//! byte-identical to one-shot `encode`; `recover` is gated against ground
//! truth (the original shards ARE the expected output).

use alloc::vec;
use alloc::vec::Vec;

use crate::error::{CodeError, MatrixError, RecoverError};
use crate::kernel::Kernels;
use crate::matrix::Matrix;

/// A prepared decode: the survivor selection, inverted submatrix (composed
/// into per-target coefficient rows), and expanded tables for ONE loss
/// pattern — reusable across every stripe sharing that pattern. Built by
/// [`Coder::decode_plan`], consumed by [`Coder::recover_with`].
#[derive(Debug, Clone)]
pub struct DecodePlan {
    gftbls: Vec<u8>,
    /// The set `gftbls` was expanded for. Table formats are private to a kernel
    /// set, so the plan brings its own: using the calling coder's set returned
    /// `Ok` with wrong bytes when the two differed.
    kernels: Kernels,
    survivors: Vec<usize>,
    rebuild: Vec<usize>,
    n: usize,
}

/// An erasure coder for one `(matrix)` configuration: `k` source shards in,
/// `p` parity shards out, recovery from any `k` survivors.
///
/// Construction expands the parity coefficients into ISA-L-layout tables once;
/// encode/update/recover then run with zero allocations on the data path
/// (recover allocates only its small decode-matrix scratch).
#[derive(Debug, Clone)]
pub struct Coder {
    matrix: Matrix,
    /// Top block is the identity (see [`Coder::decode_rows`]).
    systematic: bool,
    /// Expanded tables for the parity rows: `p * k * 32` bytes, row-major —
    /// table for (parity row `l`, source `j`) at `(l*k + j) * 32`.
    gftbls: Vec<u8>,
    /// The kernel set chosen ONCE at construction (dispatch at the surface,
    /// never in the loop).
    kernels: Kernels,
}

/// Every length in `lens` must equal `expected`. The accept path is one
/// branch-free fold; only a mismatch walks again to name the first offender,
/// as `base` plus its position.
#[inline]
fn check_lens<I>(lens: I, expected: usize, base: usize) -> Result<(), CodeError>
where
    I: Iterator<Item = usize> + Clone,
{
    if lens.clone().fold(0, |d, l| d | (l ^ expected)) == 0 {
        return Ok(());
    }
    let (i, got) = lens
        .enumerate()
        .find(|&(_, l)| l != expected)
        .expect("the fold found a mismatch");
    Err(CodeError::ShardLength {
        index: base + i,
        expected,
        got,
    })
}

impl Coder {
    /// Build a coder from an encode matrix (`rows = k + p`, `cols = k`, top
    /// block identity — what [`Matrix::reed_solomon`] / [`Matrix::cauchy`]
    /// produce). A matrix with no parity rows is a dimension error.
    ///
    /// This constructor uses the **scalar** kernel set — core carries no
    /// detection machinery. The `rusty_erasure` facade's `coder()` picks the
    /// best SIMD set for the running CPU via [`Coder::with_kernels`]; prefer
    /// it in applications.
    pub fn new(matrix: Matrix) -> Result<Self, MatrixError> {
        Self::with_kernels(matrix, Kernels::scalar())
    }

    /// Build a coder driving an explicit kernel set (see [`Kernels`]).
    pub fn with_kernels(matrix: Matrix, kernels: Kernels) -> Result<Self, MatrixError> {
        if matrix.rows() <= matrix.cols() {
            return Err(MatrixError::Dimensions {
                k: matrix.cols(),
                p: matrix.rows().saturating_sub(matrix.cols()),
            });
        }
        let gftbls = (kernels.init)(matrix.parity_bytes());
        Ok(Self {
            systematic: matrix.is_systematic(),
            matrix,
            gftbls,
            kernels,
        })
    }

    /// The kernel set this coder drives (name is useful for reporting).
    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    /// Source-shard count.
    pub fn k(&self) -> usize {
        self.matrix.cols()
    }

    /// Parity-shard count.
    pub fn p(&self) -> usize {
        self.matrix.rows() - self.matrix.cols()
    }

    /// The encode matrix this coder was built from.
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// The expanded parity tables, in THIS coder's kernel-set format
    /// (`kernels().table_bytes` per coefficient — ISA-L nibble layout for the
    /// scalar/PSHUFB sets, affine matrices for GFNI). Exposed for the compat
    /// layer and the conformance tests.
    pub fn gftbls(&self) -> &[u8] {
        &self.gftbls
    }

    fn check_data(&self, data: &[&[u8]], len: usize) -> Result<(), CodeError> {
        if data.len() != self.k() {
            return Err(CodeError::ShardCount {
                expected: self.k(),
                got: data.len(),
            });
        }
        check_lens(data.iter().map(|d| d.len()), len, 0)
    }

    /// Encode: `k` equal-length source shards in, `p` parity shards out
    /// (overwritten). Byte-identical to ISA-L `ec_encode_data`.
    pub fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) -> Result<(), CodeError> {
        if parity.len() != self.p() {
            return Err(CodeError::ShardCount {
                expected: self.p(),
                got: parity.len(),
            });
        }
        let len = parity.first().map_or(0, |b| b.len());
        check_lens(parity.iter().map(|b| b.len()), len, self.k())?;
        self.check_data(data, len)?;
        (self.kernels.encode)(&self.gftbls, data, parity);
        Ok(())
    }

    /// Incremental encode: fold ONE source shard (index `shard_index`) into
    /// all parity shards. Starting from zeroed parity buffers and calling this
    /// once per source (any order) yields byte-identical output to
    /// [`Coder::encode`] — ISA-L `ec_encode_data_update` semantics.
    pub fn update(
        &self,
        shard_index: usize,
        data: &[u8],
        parity: &mut [&mut [u8]],
    ) -> Result<(), CodeError> {
        let k = self.k();
        if shard_index >= k {
            return Err(CodeError::ShardIndex {
                index: shard_index,
                k,
            });
        }
        if parity.len() != self.p() {
            return Err(CodeError::ShardCount {
                expected: self.p(),
                got: parity.len(),
            });
        }
        check_lens(parity.iter().map(|b| b.len()), data.len(), k)?;
        (self.kernels.update)(&self.gftbls, k, shard_index, data, parity);
        Ok(())
    }

    /// Check that `parity` is consistent with `data`. `Ok(true)` means every
    /// parity shard matches a fresh encode.
    pub fn verify(&self, data: &[&[u8]], parity: &[&[u8]]) -> Result<bool, CodeError> {
        if parity.len() != self.p() {
            return Err(CodeError::ShardCount {
                expected: self.p(),
                got: parity.len(),
            });
        }
        let len = parity.first().map_or(0, |b| b.len());
        check_lens(parity.iter().map(|b| b.len()), len, self.k())?;
        self.check_data(data, len)?;
        if len == 0 {
            return Ok(true);
        }
        // Re-encode a tile at a time and compare as we go. Each tile is one
        // fused walk of the sources; the scratch is `p` tiles, not `p` whole
        // shards (4 MiB for (10,4) at 1 MiB), it stays in cache, and a corrupt
        // stripe is rejected at its first bad tile.
        const TILE: usize = 4096;
        let tile = len.min(TILE);
        let mut scratch = vec![0u8; parity.len() * tile];
        let mut rows: Vec<&mut [u8]> = scratch.chunks_mut(tile).collect();
        let mut src = data.to_vec();
        for at in (0..len).step_by(tile) {
            let n = (len - at).min(tile);
            for (s, d) in src.iter_mut().zip(data) {
                *s = &d[at..at + n];
            }
            if n < tile {
                // The last, short tile: trim the rows in place.
                for r in &mut rows {
                    *r = &mut core::mem::take(r)[..n];
                }
            }
            (self.kernels.encode)(&self.gftbls, &src, &mut rows);
            if rows
                .iter()
                .zip(parity)
                .any(|(r, want)| **r != want[at..at + n])
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// One row of `k` coefficients per `rebuild` target, over `survivors` (`k`
    /// shard indices in increasing order).
    ///
    /// With a systematic matrix the surviving data shards are already solved,
    /// so only the lost data shards are unknown: with `e` of them, the system
    /// is the `e x e` block of the surviving parity rows at the lost columns,
    /// not `k x k`. Both routes compute the same thing, since an inverse is
    /// unique, and both report a singular system (the two determinants differ
    /// only in sign, which GF(2^8) does not have).
    fn decode_rows(&self, survivors: &[usize], rebuild: &[usize]) -> Result<Vec<u8>, MatrixError> {
        if !self.systematic {
            return self.decode_rows_general(survivors, rebuild);
        }
        let k = self.k();
        // Survivors are sorted: `have` data shards, then `e` parity shards.
        let have = survivors.partition_point(|&i| i < k);
        let (data, par) = survivors.split_at(have);
        let e = par.len();
        let mut lost = Vec::with_capacity(e);
        let mut d = data.iter().copied().peekable();
        for j in 0..k {
            if d.next_if_eq(&j).is_none() {
                lost.push(j);
            }
        }

        // One scratch: `solved[a]` is lost[a] as a row over the survivors,
        // then the system, its inverse, and one row of known coefficients.
        let mut scratch = vec![0u8; e * k + 2 * e * e + have];
        let (solved, rest) = scratch.split_at_mut(e * k);
        if e > 0 {
            let (s, rest) = rest.split_at_mut(e * e);
            let (inv, known) = rest.split_at_mut(e * e);
            for (row, &p) in s.chunks_exact_mut(e).zip(par) {
                let m = self.matrix.row(p);
                for (c, &j) in row.iter_mut().zip(&lost) {
                    *c = m[j];
                }
            }
            crate::matrix::invert_gauss_jordan(s, inv, e)?;
            // The surviving parity rows, restricted to the surviving data.
            for (i, &p) in par.iter().enumerate() {
                let m = self.matrix.row(p);
                for (c, &j) in known.iter_mut().zip(data) {
                    *c = m[j];
                }
                for (row, w) in solved.chunks_exact_mut(k).zip(inv.chunks_exact(e)) {
                    crate::gf::add_scaled(&mut row[..have], known, w[i]);
                    row[have + i] = w[i];
                }
            }
        }

        let mut coeffs = vec![0u8; rebuild.len() * k];
        for (row, &x) in coeffs.chunks_exact_mut(k).zip(rebuild) {
            if x >= k {
                // Parity: its row over the data, lost shards substituted.
                let m = self.matrix.row(x);
                for (c, &j) in row.iter_mut().zip(data) {
                    *c = m[j];
                }
                for (a, &j) in lost.iter().enumerate() {
                    crate::gf::add_scaled(row, &solved[a * k..(a + 1) * k], m[j]);
                }
            } else if let Ok(a) = lost.binary_search(&x) {
                row.copy_from_slice(&solved[a * k..(a + 1) * k]);
            } else {
                // A data shard that is present: every present data shard is a
                // survivor, so it is a plain copy.
                let t = data.binary_search(&x).expect("present data survives");
                row[t] = 1;
            }
        }
        Ok(coeffs)
    }

    /// [`Coder::decode_rows`] for an arbitrary matrix: invert all `k`
    /// survivor rows. Also the oracle the systematic route is tested against.
    fn decode_rows_general(
        &self,
        survivors: &[usize],
        rebuild: &[usize],
    ) -> Result<Vec<u8>, MatrixError> {
        let k = self.k();
        // d maps survivor shard values back to the original sources.
        let d = self.matrix.select_rows(survivors)?.invert()?;
        let mut coeffs = vec![0u8; rebuild.len() * k];
        for (row, &x) in coeffs.chunks_exact_mut(k).zip(rebuild) {
            if x < k {
                row.copy_from_slice(d.row(x));
            } else {
                for (j, &c) in self.matrix.row(x).iter().enumerate() {
                    crate::gf::add_scaled(row, d.row(j), c);
                }
            }
        }
        Ok(coeffs)
    }

    /// Prepare a reusable decode plan for one loss pattern: which shards are
    /// present (`present[i]`), and which indices to rebuild. The expensive,
    /// data-independent work — survivor selection, submatrix inversion,
    /// coefficient composition, table expansion — happens ONCE here;
    /// [`Coder::recover_with`] then rebuilds any number of stripes with that
    /// pattern at pure kernel cost (repair jobs and steady-state degraded
    /// reads reuse one plan across every stripe).
    pub fn decode_plan(
        &self,
        present: &[bool],
        rebuild: &[usize],
    ) -> Result<DecodePlan, RecoverError> {
        let k = self.k();
        let n = self.matrix.rows();
        if present.len() != n {
            return Err(CodeError::ShardCount {
                expected: n,
                got: present.len(),
            }
            .into());
        }
        for &x in rebuild {
            if x >= n {
                return Err(CodeError::ShardIndex { index: x, k: n }.into());
            }
        }
        let mut survivors: Vec<usize> = Vec::with_capacity(k);
        let mut have = 0usize;
        for (i, &ok) in present.iter().enumerate() {
            if ok {
                have += 1;
                if survivors.len() < k {
                    survivors.push(i);
                }
            }
        }
        if survivors.len() < k {
            return Err(RecoverError::TooManyMissing {
                missing: n - have,
                p: self.p(),
            });
        }
        let coeffs = self.decode_rows(&survivors, rebuild)?;
        Ok(DecodePlan {
            gftbls: (self.kernels.init)(&coeffs),
            kernels: self.kernels,
            survivors,
            rebuild: rebuild.to_vec(),
            n,
        })
    }

    /// Rebuild one stripe with a prepared [`DecodePlan`] — pure kernel cost,
    /// no matrix work, no table expansion, one small scratch collection.
    pub fn recover_with(
        &self,
        plan: &DecodePlan,
        shards: &[Option<&[u8]>],
        out: &mut [&mut [u8]],
    ) -> Result<(), RecoverError> {
        if plan.survivors.len() != self.k() {
            return Err(CodeError::ShardCount {
                expected: self.k(),
                got: plan.survivors.len(),
            }
            .into());
        }
        if shards.len() != plan.n {
            return Err(CodeError::ShardCount {
                expected: plan.n,
                got: shards.len(),
            }
            .into());
        }
        if out.len() != plan.rebuild.len() {
            return Err(CodeError::ShardCount {
                expected: plan.rebuild.len(),
                got: out.len(),
            }
            .into());
        }
        let Some(first) = out.first() else {
            return Ok(()); // nothing was lost, nothing to rebuild
        };
        let len = first.len();
        let mut src: Vec<&[u8]> = Vec::with_capacity(plan.survivors.len());
        for &i in &plan.survivors {
            src.push(shards[i].ok_or(RecoverError::TooManyMissing {
                missing: 1,
                p: self.p(),
            })?);
        }
        let named = |at: usize, of: &[usize], got: usize| CodeError::ShardLength {
            index: of[at],
            expected: len,
            got,
        };
        if let Some(at) = src.iter().position(|s| s.len() != len) {
            return Err(named(at, &plan.survivors, src[at].len()).into());
        }
        if let Some(at) = out.iter().position(|b| b.len() != len) {
            return Err(named(at, &plan.rebuild, out[at].len()).into());
        }
        (plan.kernels.encode)(&plan.gftbls, &src, out);
        Ok(())
    }

    /// Rebuild shards from survivors.
    ///
    /// `shards` is the full stripe in index order — `k` sources then `p`
    /// parity — with `None` for anything lost. `rebuild` names the shard
    /// indices to reconstruct (source or parity), and `out` supplies one
    /// equal-length buffer per rebuild target. Any `k` present shards suffice;
    /// fewer is [`RecoverError::TooManyMissing`].
    ///
    /// For many stripes with one loss pattern, build a [`Coder::decode_plan`]
    /// once and use [`Coder::recover_with`] — this one-shot form re-derives
    /// the decode matrix every call.
    pub fn recover(
        &self,
        shards: &[Option<&[u8]>],
        rebuild: &[usize],
        out: &mut [&mut [u8]],
    ) -> Result<(), RecoverError> {
        let k = self.k();
        let n = self.matrix.rows();
        if shards.len() != n {
            return Err(CodeError::ShardCount {
                expected: n,
                got: shards.len(),
            }
            .into());
        }
        if rebuild.len() != out.len() {
            return Err(CodeError::ShardCount {
                expected: rebuild.len(),
                got: out.len(),
            }
            .into());
        }
        for &x in rebuild {
            if x >= n {
                return Err(CodeError::ShardIndex { index: x, k: n }.into());
            }
        }

        // Survivors: the first k present shards, in index order.
        let mut survivors: Vec<usize> = Vec::with_capacity(k);
        let mut present = 0usize;
        for (i, s) in shards.iter().enumerate() {
            if s.is_some() {
                present += 1;
                if survivors.len() < k {
                    survivors.push(i);
                }
            }
        }
        if survivors.len() < k {
            return Err(RecoverError::TooManyMissing {
                missing: n - present,
                p: self.p(),
            });
        }

        if rebuild.is_empty() {
            return Ok(()); // nothing was lost, nothing to rebuild
        }

        // Shard length agreement across every present shard and output buffer.
        let len = shards[survivors[0]].expect("survivor is present").len();
        for (index, s) in shards.iter().enumerate() {
            if let Some(s) = s
                && s.len() != len
            {
                return Err(CodeError::ShardLength {
                    index,
                    expected: len,
                    got: s.len(),
                }
                .into());
            }
        }
        for (i, b) in out.iter().enumerate() {
            if b.len() != len {
                return Err(CodeError::ShardLength {
                    index: rebuild[i],
                    expected: len,
                    got: b.len(),
                }
                .into());
            }
        }

        let src: Vec<&[u8]> = survivors
            .iter()
            .map(|&i| shards[i].expect("survivor is present"))
            .collect();

        // One decode-coefficient row per rebuild target, expanded together so
        // a SINGLE kernels.encode call (with its row fusion) rebuilds all of
        // them in one walk over the survivors.
        let coeffs = self.decode_rows(&survivors, rebuild)?;
        let gftbls = (self.kernels.init)(&coeffs);
        (self.kernels.encode)(&gftbls, &src, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reduced solve must equal full inversion for EVERY survivor set and
    /// every rebuild target, singular systems included.
    #[test]
    fn systematic_decode_rows_match_full_inversion() {
        let mut singular = 0usize;
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (2, 2), (3, 2)]
        } else {
            &[(1, 1), (1, 3), (2, 2), (3, 3), (4, 2), (5, 4), (6, 3)]
        };
        for &(k, p) in shapes {
            let n = k + p;
            // An all-equal parity block makes most multi-loss systems singular.
            let mut degenerate = Matrix::cauchy(k, p).expect("dims").as_bytes().to_vec();
            degenerate[k * k..].fill(1);
            for m in [
                Matrix::cauchy(k, p).expect("dims"),
                Matrix::reed_solomon(k, p).expect("dims"),
                Matrix::from_bytes(n, k, degenerate).expect("dims"),
            ] {
                let c = Coder::new(m).expect("coder");
                assert!(c.systematic);
                let all: Vec<usize> = (0..n).collect();
                for mask in 0u32..1 << n {
                    if mask.count_ones() as usize != k {
                        continue;
                    }
                    let s: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
                    // Present data shards always survive first; a set that
                    // skips one is not reachable for targets it skips, but it
                    // is still a valid "lost" set, which is what is tested.
                    let fast = c.decode_rows(&s, &all);
                    singular += usize::from(fast.is_err());
                    assert_eq!(fast, c.decode_rows_general(&s, &all), "k={k} p={p} {s:?}");
                }
            }
        }
        assert!(singular > 0, "the singular path was never exercised");
    }

    /// A non-systematic matrix must take the general route and still recover.
    #[test]
    fn non_systematic_matrix_recovers() {
        let top = Matrix::cauchy(3, 3).expect("dims");
        let rows: Vec<u8> = top.as_bytes()[9..]
            .iter()
            .chain(&top.as_bytes()[..9])
            .copied()
            .collect();
        let c = Coder::new(Matrix::from_bytes(6, 3, rows).expect("dims")).expect("coder");
        assert!(!c.systematic);
        let s = [0usize, 2, 4];
        assert_eq!(
            c.decode_rows(&s, &[1, 5]),
            c.decode_rows_general(&s, &[1, 5])
        );
    }
}
