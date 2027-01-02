//! Expanded multiplication tables — ISA-L's `ec_init_tables` layout,
//! bit-identical: 32 bytes per coefficient `c`, being the two PSHUFB nibble
//! tables `{c*0, c*1, ..., c*15}` then `{c*0x00, c*0x10, ..., c*0xf0}`.
//!
//! Any product then decomposes as `c*x = tbl[x & 0xf] ^ tbl[16 + (x >> 4)]` —
//! the identity the SIMD kernels (M4) and their scalar twins (M2) both rest
//! on, and which the tests prove for every coefficient and every byte.

use alloc::vec;
use alloc::vec::Vec;

use crate::gf;

/// Bytes per expanded coefficient (ISA-L's contract).
pub const TABLE_BYTES: usize = 32;

/// One coefficient's 32-byte nibble table, built from its eight doublings.
///
/// The table is linear in its index, so each half is an XOR of "`c * 2^i` in
/// every lane whose index has bit `i`". One multiply by a 0/1-per-byte mask
/// places a byte in up to eight lanes at once (no carries: the masks hold one
/// bit per byte).
const fn expand(c: u8) -> [u8; TABLE_BYTES] {
    const fn half(c: u8) -> (u64, u64) {
        let c1 = c as u64;
        let c2 = gf::double(c);
        let c4 = gf::double(c2);
        let c8 = gf::double(c4) as u64;
        // Byte 0 is the least significant: lanes 1,3,5,7 / 2,3,6,7 / 4..8.
        let lo = (c1 * 0x0100_0100_0100_0100)
            ^ (c2 as u64 * 0x0101_0000_0101_0000)
            ^ (c4 as u64 * 0x0101_0101_0000_0000);
        (lo, lo ^ (c8 * 0x0101_0101_0101_0101))
    }
    let c16 = gf::double(gf::double(gf::double(gf::double(c))));
    let (a, b) = half(c);
    let (d, e) = half(c16);
    let words = [
        a.to_le_bytes(),
        b.to_le_bytes(),
        d.to_le_bytes(),
        e.to_le_bytes(),
    ];
    let mut out = [0u8; TABLE_BYTES];
    let mut i = 0;
    while i < TABLE_BYTES {
        out[i] = words[i / 8][i % 8];
        i += 1;
    }
    out
}

/// All 256 nibble tables (8 KiB), const-generated. Hosted targets only: a part
/// without 64-bit atomics is a microcontroller whose flash is worth more than
/// the ~50 instructions [`expand`] costs per coefficient.
#[cfg(target_has_atomic = "64")]
static NIBBLE: [[u8; TABLE_BYTES]; 256] = {
    let mut t = [[0u8; TABLE_BYTES]; 256];
    let mut c = 0;
    while c < 256 {
        t[c] = expand(c as u8);
        c += 1;
    }
    t
};

/// The 32-byte nibble table of one coefficient.
#[inline]
pub fn nibble_table(c: u8) -> [u8; TABLE_BYTES] {
    #[cfg(target_has_atomic = "64")]
    {
        NIBBLE[c as usize]
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        expand(c)
    }
}

/// Expand one coefficient into its 32-byte nibble table.
#[inline]
pub fn mul_table32(c: u8, out: &mut [u8; TABLE_BYTES]) {
    *out = nibble_table(c);
}

/// Expand a row-major coefficient block (ISA-L's `ec_init_tables`: iterate
/// rows, then columns) into `coeffs.len() * 32` bytes. For encoding, pass the
/// parity block (`Matrix::parity_bytes`), matching ISA-L's convention of
/// calling `ec_init_tables(k, rows, &a[k*k], gftbls)`.
pub fn init_tables(coeffs: &[u8]) -> Vec<u8> {
    // Sized once and zeroed: a per-coefficient `extend_from_slice` re-tests
    // the capacity every time.
    let mut out = vec![0u8; coeffs.len() * TABLE_BYTES];
    for (t, &c) in out.as_chunks_mut::<TABLE_BYTES>().0.iter_mut().zip(coeffs) {
        *t = nibble_table(c);
    }
    out
}

/// Bytes of table block an `update` of `rows` rows reads: up to and including
/// the last row's table for source `vec_i`, rows being `k` tables of
/// `table_bytes` apart. `None` when that does not fit a `usize`.
///
/// `k` and `vec_i` are bare numbers from the caller, with no slice behind them
/// to keep them small, so the product must not wrap. This workspace builds with
/// `overflow-checks`; a crate that depends on it normally does not, and there a
/// wrapped product passed the length test and sent the kernels outside the
/// table slice (0.4.5, fixed in 0.4.6).
pub fn update_table_bytes(
    rows: usize,
    k: usize,
    vec_i: usize,
    table_bytes: usize,
) -> Option<usize> {
    let Some(last) = rows.checked_sub(1) else {
        return Some(0);
    };
    last.checked_mul(k)?
        .checked_add(vec_i)?
        .checked_add(1)?
        .checked_mul(table_bytes)
}

/// Multiply via an expanded table: `c*x` from `c`'s 32-byte table. The scalar
/// mirror of what the SIMD kernels do per lane; tests pin it against
/// [`gf::mul`] for every `(c, x)`.
#[inline]
pub fn table_mul(tbl: &[u8; TABLE_BYTES], x: u8) -> u8 {
    tbl[(x & 0x0f) as usize] ^ tbl[16 + (x >> 4) as usize]
}

/// Bytes per expanded GFNI coefficient: one `GF2P8AFFINEQB` 8×8 bit-matrix.
pub const GFNI_TABLE_BYTES: usize = 8;

/// Build the `GF2P8AFFINEQB` matrix computing multiply-by-`c`.
///
/// Multiplication by a constant is GF(2)-linear, so it is exactly an 8×8 bit
/// matrix: column `i` is `c·2^i`. Instruction layout (Intel SDM): output bit
/// `j` of a byte = parity(matrix byte `7−j` AND input byte), so qword byte
/// `7−j` holds row `j`, whose bit `i` is bit `j` of `c·2^i`. Conformance
/// tests pin all 256 matrices against ISA-L's own `gf_table_gfni` golden data.
const fn build_affine(c: u8) -> u64 {
    let mut m = 0u64;
    let mut j = 0;
    while j < 8 {
        let mut row = 0u8;
        let mut i = 0;
        while i < 8 {
            if crate::gf::mul(c, 1 << i) & (1 << j) != 0 {
                row |= 1 << i;
            }
            i += 1;
        }
        m |= (row as u64) << (8 * (7 - j));
        j += 1;
    }
    m
}

const fn build_affine_table() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut c = 0usize;
    while c < 256 {
        t[c] = build_affine(c as u8);
        c += 1;
    }
    t
}

/// All 256 multiply-by-`c` affine matrices, const-generated at compile time.
pub const AFFINE: [u64; 256] = build_affine_table();

/// The 8-byte affine table of one coefficient (little-endian [`AFFINE`]).
#[inline]
pub fn affine_table(c: u8) -> [u8; GFNI_TABLE_BYTES] {
    static MATRICES: [u64; 256] = AFFINE;
    MATRICES[c as usize].to_le_bytes()
}

/// Expand a row-major coefficient block into GFNI affine tables — 8
/// little-endian bytes per coefficient, the layout ISA-L's GFNI kernels use.
pub fn init_tables_gfni(coeffs: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; coeffs.len() * GFNI_TABLE_BYTES];
    for (t, &c) in out
        .as_chunks_mut::<GFNI_TABLE_BYTES>()
        .0
        .iter_mut()
        .zip(coeffs)
    {
        *t = affine_table(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The doubling construction, the const table built from it, and the
    /// field's own multiply must agree for every coefficient and index.
    #[test]
    fn expanded_tables_match_gf_mul() {
        for c in 0..=255u8 {
            let t = expand(c);
            assert_eq!(t, nibble_table(c), "c={c}");
            for j in 0..16u8 {
                assert_eq!(t[j as usize], gf::mul(c, j), "c={c} low {j}");
                assert_eq!(t[16 + j as usize], gf::mul(c, j << 4), "c={c} high {j}");
            }
        }
    }
}
