//! RAID checkers for instruction sets without a dedicated one: regenerate the
//! parity a tile at a time with that set's own (oracle-gated) generator and
//! compare. Safe code; the vector work is the generator's and `memcmp`'s.

/// Small enough for the stack and L1, large enough that per-tile overhead
/// vanishes.
const TILE: usize = 1024;

/// True when the XOR of all `vects` (two or more, equal lengths) is zero.
pub(crate) fn xor_check_tiled(vects: &[&[u8]], xor_gen: fn(&[&[u8]], &mut [u8])) -> bool {
    let (last, rest) = vects.split_last().expect("xor check needs two vectors");
    if let [only] = rest {
        return only == last;
    }
    let mut want = [0u8; TILE];
    let mut refs: Vec<&[u8]> = rest.to_vec();
    for (t, stored) in last.chunks(TILE).enumerate() {
        for (r, s) in refs.iter_mut().zip(rest) {
            *r = &s[t * TILE..t * TILE + stored.len()];
        }
        xor_gen(&refs, &mut want[..stored.len()]);
        if &want[..stored.len()] != stored {
            return false;
        }
    }
    true
}

/// True when `p` and `q` are the RAID-6 parity of `sources` (two or more,
/// equal lengths).
pub(crate) fn pq_check_tiled(
    sources: &[&[u8]],
    p: &[u8],
    q: &[u8],
    pq_gen: fn(&[&[u8]], &mut [u8], &mut [u8]),
) -> bool {
    let (mut wp, mut wq) = ([0u8; TILE], [0u8; TILE]);
    let mut refs: Vec<&[u8]> = sources.to_vec();
    for (t, (cp, cq)) in p.chunks(TILE).zip(q.chunks(TILE)).enumerate() {
        let n = cp.len();
        for (r, s) in refs.iter_mut().zip(sources) {
            *r = &s[t * TILE..t * TILE + n];
        }
        pq_gen(&refs, &mut wp[..n], &mut wq[..n]);
        if &wp[..n] != cp || &wq[..n] != cq {
            return false;
        }
    }
    true
}
