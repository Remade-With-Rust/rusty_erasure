//! Recognizing encodes that need no general GF(2^8) multiply.
//!
//! A row of ones is XOR parity, and ones over consecutive powers of two is
//! exactly RAID-6 P+Q. Both fall out of ordinary use: `Matrix::reed_solomon`
//! with one or two parity shards, and rebuilding one lost shard through a
//! Vandermonde P row. The RAID kernels do those with half the work or less.
//!
//! The test compares expanded tables, byte for byte, so a match is a proof
//! about what the general kernel would have computed. On any other matrix it
//! stops at the first table that differs, usually the very first.

use rusty_erasure_core::gf;

/// What an encode's table block amounts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// Needs the general kernel.
    Coded,
    /// One row, every coefficient 1.
    Xor,
    /// Two rows: ones, then `2^j` for source `j`.
    Pq,
}

/// Classify `rows` rows of `k` tables, `table(c)` being coefficient `c`'s
/// expansion in this kernel set's format. The RAID kernels need two sources.
#[inline]
pub(crate) fn shape<const TB: usize>(
    gftbls: &[u8],
    k: usize,
    rows: usize,
    table: impl Fn(u8) -> [u8; TB],
) -> Shape {
    if k < 2 || rows == 0 || rows > 2 {
        return Shape::Coded;
    }
    let Some(block) = gftbls.get(..k * rows * TB) else {
        return Shape::Coded; // the general path reports it
    };
    let (ones, powers) = block.split_at(k * TB);
    let one = table(1);
    if !ones.as_chunks::<TB>().0.iter().all(|t| *t == one) {
        return Shape::Coded;
    }
    if rows == 1 {
        return Shape::Xor;
    }
    let mut c = 1u8;
    for t in powers.as_chunks::<TB>().0 {
        if *t != table(c) {
            return Shape::Coded;
        }
        c = gf::mul(c, 2);
    }
    Shape::Pq
}
