//! Recovery across kernel sets. Table formats differ between sets (nibble
//! tables, affine matrices), so anything that carries expanded tables from one
//! coder to another must carry the set they belong to.

use rusty_erasure::{Coder, Matrix, kernels_named};

const NAMES: [&str; 6] = ["scalar", "ssse3", "avx2", "gfni", "neon", "simd128"];

#[test]
fn a_plan_works_with_a_coder_on_any_kernel_set() {
    let (k, p, len) = (5usize, 3usize, 100usize);
    let data: Vec<Vec<u8>> = (0..k)
        .map(|j| (0..len).map(|i| (i * 7 + j * 31 + 1) as u8).collect())
        .collect();
    let refs: Vec<&[u8]> = data.iter().map(|d| &d[..]).collect();
    let coders: Vec<Coder> = NAMES
        .iter()
        .filter_map(|n| kernels_named(n))
        .map(|set| Coder::with_kernels(Matrix::cauchy(k, p).expect("dims"), set).expect("coder"))
        .collect();
    let mut parity = vec![vec![0u8; len]; p];
    {
        let mut r: Vec<&mut [u8]> = parity.iter_mut().map(|x| &mut x[..]).collect();
        coders[0].encode(&refs, &mut r).expect("encode");
    }
    let lost = [1usize, 3, 6];
    let whole: Vec<&[u8]> = refs
        .iter()
        .copied()
        .chain(parity.iter().map(|x| &x[..]))
        .collect();
    let shards: Vec<Option<&[u8]>> = (0..k + p)
        .map(|i| (!lost.contains(&i)).then_some(whole[i]))
        .collect();
    let present: Vec<bool> = shards.iter().map(|s| s.is_some()).collect();
    for planner in &coders {
        let plan = planner.decode_plan(&present, &lost).expect("plan");
        for user in &coders {
            let mut out = vec![vec![0xAAu8; len]; lost.len()];
            {
                let mut r: Vec<&mut [u8]> = out.iter_mut().map(|x| &mut x[..]).collect();
                user.recover_with(&plan, &shards, &mut r).expect("recover");
            }
            for (o, &i) in out.iter().zip(&lost) {
                let (a, b) = (planner.kernels().name, user.kernels().name);
                assert_eq!(&o[..], whole[i], "plan by {a}, used by {b}, shard {i}");
            }
        }
    }
}

/// No kernel set may panic when there is nothing to rebuild.
#[test]
fn rebuilding_nothing_is_ok_on_every_kernel_set() {
    let shard = [7u8; 64];
    for set in NAMES.iter().filter_map(|n| kernels_named(n)) {
        let c = Coder::with_kernels(Matrix::cauchy(4, 2).expect("dims"), set).expect("coder");
        let shards = [Some(&shard[..]); 6];
        assert_eq!(c.recover(&shards, &[], &mut []), Ok(()), "{}", set.name);
        (set.encode)(c.gftbls(), &[&shard[..]; 4], &mut []);
    }
}
