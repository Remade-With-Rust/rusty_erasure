//! Arch-shared scalar tail for nibble-table encode kernels: finish bytes
//! `[i..len)` exactly as the scalar oracle would. Used by the aarch64 and wasm
//! kernels for shards shorter than one vector; anything longer re-encodes its
//! last vector instead, and x86 gathers partial vectors (`x86::imp::gather`).

use rusty_erasure_core::tables::{TABLE_BYTES, table_mul};

pub(crate) fn encode_tail_nibble(gftbls: &[u8], data: &[&[u8]], out: &mut [&mut [u8]], i: usize) {
    if out.first().is_none_or(|o| i >= o.len()) {
        return;
    }
    let k = data.len();
    for (r, dest) in out.iter_mut().enumerate() {
        for (x, d) in dest[i..].iter_mut().enumerate() {
            let mut acc = 0u8;
            for (j, src) in data.iter().enumerate() {
                let start = (r * k + j) * TABLE_BYTES;
                let tbl: &[u8; TABLE_BYTES] = gftbls[start..start + TABLE_BYTES]
                    .try_into()
                    .expect("checked by wrapper");
                acc ^= table_mul(tbl, src[i + x]);
            }
            *d = acc;
        }
    }
}
