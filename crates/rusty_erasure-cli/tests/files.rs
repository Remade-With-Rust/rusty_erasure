//! The file verbs, through the real binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_rerasure"))
        .args(args)
        .output()
        .expect("run");
    let text = [o.stdout, o.stderr].concat();
    (
        o.status.code().expect("exit code"),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// A fresh directory for one test.
fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("mkdir");
    d
}

fn bytes(n: usize) -> Vec<u8> {
    let mut s = n as u64 + 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(99);
            (s >> 56) as u8
        })
        .collect()
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

#[test]
fn files_survive_every_double_loss() {
    for (len, matrix) in [
        (0usize, "cauchy"),
        (1, "rs"),
        (10, "cauchy"),
        (1_200_003, "rs"),
    ] {
        let d = dir(&format!("double_{len}"));
        let (file, shards) = (d.join("in.bin"), d.join("s"));
        fs::write(&file, bytes(len)).expect("write");
        let (rc, out) = run(&[
            "encode",
            "--in",
            s(&file),
            "--out",
            s(&shards),
            "--k",
            "4",
            "--p",
            "2",
            "--matrix",
            matrix,
        ]);
        assert_eq!(rc, 0, "{out}");
        assert_eq!(run(&["verify", "--shards", s(&shards)]).0, 0);
        let name = |i: usize| shards.join(format!("in.bin.{i:03}.shard"));
        let original: Vec<Vec<u8>> = (0..6).map(|i| fs::read(name(i)).expect("shard")).collect();
        for a in 0..6 {
            for b in a + 1..6 {
                // One gone, one with a flipped bit in its last byte.
                fs::remove_file(name(a)).expect("rm");
                let mut bad = original[b].clone();
                *bad.last_mut().expect("has a header") ^= 1;
                fs::write(name(b), &bad).expect("write");
                let (rc, out) = run(&["verify", "--shards", s(&shards)]);
                assert!(
                    rc == 1 && out.contains("recoverable"),
                    "{len} {a} {b}: {out}"
                );
                let back = d.join(format!("out_{a}_{b}"));
                let (rc, out) = run(&["recover", "--shards", s(&shards), "--out", s(&back)]);
                assert_eq!(rc, 0, "{len} {a} {b}: {out}");
                assert_eq!(fs::read(&back).expect("out"), bytes(len));
                for (i, o) in original.iter().enumerate() {
                    assert_eq!(&fs::read(name(i)).expect("shard"), o, "shard {i}");
                }
            }
        }
    }
}

#[test]
fn refusals_leave_files_alone() {
    let d = dir("refusals");
    let (file, shards) = (d.join("a"), d.join("s"));
    fs::write(&file, bytes(5000)).expect("write");
    let enc = ["encode", "--in", s(&file), "--out", s(&shards)];
    assert_eq!(run(&enc).0, 0);
    let first = fs::read(shards.join("a.000.shard")).expect("shard");
    // Encoding again would overwrite.
    assert_eq!(run(&enc).0, 2);
    assert_eq!(fs::read(shards.join("a.000.shard")).expect("shard"), first);
    // So would recovering onto an existing file.
    assert_eq!(
        run(&["recover", "--shards", s(&shards), "--out", s(&file)]).0,
        2
    );
    assert_eq!(fs::read(&file).expect("file"), bytes(5000));
    // Too few shards: an error that names them, and no output.
    for i in [0, 2, 5] {
        fs::remove_file(shards.join(format!("a.{i:03}.shard"))).expect("rm");
    }
    let out = d.join("none");
    let (rc, text) = run(&["recover", "--shards", s(&shards), "--out", s(&out)]);
    assert!(
        rc == 2 && text.contains("only 3 good shards, 4 needed"),
        "{text}"
    );
    assert!(!out.exists() && fs::read_dir(&shards).expect("dir").count() == 3);
    assert!(
        run(&["verify", "--shards", s(&shards)])
            .1
            .contains("NOT recoverable")
    );
    // Shards of another file in the same directory.
    let other = d.join("b");
    fs::write(&other, bytes(77)).expect("write");
    assert_eq!(
        run(&["encode", "--in", s(&other), "--out", s(&shards)]).0,
        0
    );
    assert_eq!(run(&["verify", "--shards", s(&shards)]).0, 2);
    // Bad usage.
    assert_eq!(run(&["encode", "--in", s(&file)]).0, 2);
    assert_eq!(run(&["verify", "--shards", s(&shards), "--k", "3"]).0, 2);
    assert_eq!(
        run(&[
            "encode",
            "--in",
            s(&file),
            "--out",
            s(&d),
            "--k",
            "250",
            "--p",
            "9"
        ])
        .0,
        2
    );
}

/// Headers come from disk. No truncation or byte change may panic.
#[test]
fn damaged_headers_never_panic() {
    let d = dir("headers");
    let (file, shards) = (d.join("a"), d.join("s"));
    fs::write(&file, bytes(100)).expect("write");
    assert_eq!(run(&["encode", "--in", s(&file), "--out", s(&shards)]).0, 0);
    let path = shards.join("a.001.shard");
    let good = fs::read(&path).expect("shard");
    let mut cases: Vec<Vec<u8>> = [0, 7, 127, 128, 130].map(|n| good[..n].to_vec()).to_vec();
    for i in 0..128 {
        let mut c = good.clone();
        c[i] ^= 0xFF;
        cases.push(c);
    }
    for c in cases {
        fs::write(&path, &c).expect("write");
        let (rc, out) = run(&["verify", "--shards", s(&shards)]);
        // A changed format byte is seen to be damage, not a newer format.
        assert!(rc == 1 && !out.contains("panicked"), "{out}");
    }
}

#[path = "../src/sha256.rs"]
mod sha256;

/// Recomputes a header's own seal, after changing a field.
fn seal(shard: &mut [u8]) {
    let own = sha256::Sha256::of(&shard[..120]);
    shard[120..128].copy_from_slice(&own[..8]);
}

/// The format is permanent: this is what 0.4.6 writes for a known file, field by
/// field, with digests from `sha256sum`.
#[test]
fn format_1_is_pinned() {
    let d = dir("pinned");
    fs::write(d.join("abc"), b"abc").expect("write");
    let (rc, out) = run(&[
        "encode",
        "--in",
        s(&d.join("abc")),
        "--out",
        s(&d),
        "--k",
        "1",
        "--p",
        "2",
        "--matrix",
        "rs",
    ]);
    assert_eq!(rc, 0, "{out}");
    let b = fs::read(d.join("abc.002.shard")).expect("shard");
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let hex: String = b.iter().map(|b| format!("{b:02x}")).collect();
    // k = 1, Vandermonde: every parity shard is a copy of the data.
    assert_eq!(
        hex[..240],
        format!(
            "52455241535552450101010202000000{:016x}{:016}{abc}{abc}{:048}",
            3u64.swap_bytes(),
            0,
            0
        )
    );
    assert_eq!(&b[128..], b"abc");
    // Real parity: k = 2, p = 2, Cauchy, from arithmetic done outside this crate.
    let (i, o) = (s(&d.join("abc")).to_string(), s(&d.join("c")).to_string());
    assert_eq!(
        run(&["encode", "--in", &i, "--out", &o, "--k", "2", "--p", "2"]).0,
        0
    );
    let payload =
        |n: usize| fs::read(d.join(format!("c/abc.{n:03}.shard"))).expect("shard")[128..].to_vec();
    let want = [*b"ab", *b"c\0", [0x9f, 0x31], [0x6b, 0xd5]];
    for (n, w) in want.iter().enumerate() {
        assert_eq!(payload(n), w, "shard {n}");
    }
}

/// Encodes 5000 bytes as 4 + 2 and returns (file, shard directory).
fn sample(name: &str) -> (PathBuf, PathBuf) {
    let d = dir(name);
    let (file, shards) = (d.join("a"), d.join("s"));
    fs::write(&file, bytes(5000)).expect("write");
    let (rc, out) = run(&["encode", "--in", s(&file), "--out", s(&shards)]);
    assert_eq!(rc, 0, "{out}");
    (file, shards)
}

#[test]
fn an_interrupted_recover_does_not_block_the_next() {
    let (_, shards) = sample("stale_tmp");
    let lost = shards.join("a.001.shard");
    let good = fs::read(&lost).expect("shard");
    fs::remove_file(&lost).expect("rm");
    fs::write(shards.join("a.001.tmp0"), b"half a shard").expect("write");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert_eq!(rc, 0, "{out}");
    assert_eq!(fs::read(&lost).expect("shard"), good);
    // The leftover is stepped over, and this run leaves none of its own.
    assert_eq!(fs::read_dir(&shards).expect("dir").count(), 7);
}

#[test]
fn recover_never_writes_over_a_good_shard() {
    // Shard 1 is gone and shard 3 sits under its name.
    let (_, shards) = sample("renamed");
    let (one, three) = (shards.join("a.001.shard"), shards.join("a.003.shard"));
    let kept = fs::read(&three).expect("shard");
    fs::remove_file(&one).expect("rm");
    fs::rename(&three, &one).expect("mv");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert!(rc == 2 && out.contains("holds shard 3"), "{out}");
    assert_eq!(fs::read(&one).expect("shard"), kept);
    // Doing what the message says works.
    fs::rename(&one, &three).expect("mv");
    assert_eq!(run(&["recover", "--shards", s(&shards)]).0, 0);
    assert_eq!(run(&["verify", "--shards", s(&shards)]).0, 0);
}

#[test]
fn a_copied_shard_does_not_change_the_names() {
    let (_, shards) = sample("copies");
    fs::copy(shards.join("a.000.shard"), shards.join("a.000 (1).shard")).expect("cp");
    fs::write(shards.join("a.002.shard"), b"junk").expect("write");
    assert_eq!(run(&["recover", "--shards", s(&shards)]).0, 0);
    assert!(!shards.join("recovered.002.shard").exists());
    assert_eq!(run(&["verify", "--shards", s(&shards)]).0, 0);
}

/// A set whose shards are all intact but describe another file: what a source
/// modified during encode would have left. Every checksum inside is valid.
#[test]
fn verify_compares_with_the_original_file() {
    let (_, shards) = sample("changed");
    for i in 0..6 {
        let path = shards.join(format!("a.{i:03}.shard"));
        let mut b = fs::read(&path).expect("shard");
        b[32] ^= 1; // the recorded digest of the original file
        seal(&mut b);
        fs::write(&path, b).expect("write");
    }
    let (rc, out) = run(&["verify", "--shards", s(&shards)]);
    assert!(rc == 1 && out.contains("not with the original"), "{out}");
    // recover must not extend such a set either.
    let lost = shards.join("a.001.shard");
    fs::remove_file(&lost).expect("rm");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert!(rc == 2 && out.contains("do not restore"), "{out}");
    assert!(!lost.exists());
}

#[test]
fn a_newer_format_is_refused_not_overwritten() {
    // Another format, whatever its seal; and format 1 with a field we do not know.
    for (at, value, sealed) in [(8, 2, true), (8, 2, false), (13, 1, true), (100, 9, true)] {
        let (_, shards) = sample("newer");
        let path = shards.join("a.001.shard");
        let mut b = fs::read(&path).expect("shard");
        b[at] = value;
        if sealed {
            seal(&mut b);
        } else {
            b[120..128].fill(0x77);
        }
        fs::write(&path, &b).expect("write");
        let (rc, out) = run(&["recover", "--shards", s(&shards)]);
        assert!(rc == 2 && out.contains("newer version"), "{at}: {out}");
        assert_eq!(fs::read(&path).expect("shard"), b);
    }
}

/// The first format had a homemade checksum that this change slipped through:
/// the top bit of bytes 7, 11 and 15, a sign flip of three neighbouring floats.
#[test]
fn shards_of_similar_files_do_not_mix() {
    let d = dir("similar");
    let mut data = bytes(16384);
    let (a, b) = (d.join("one/m"), d.join("two/m"));
    for p in [&a, &b] {
        fs::create_dir_all(p.parent().expect("dir")).expect("mkdir");
        fs::write(p, &data).expect("write");
        for i in [167, 171, 175] {
            data[i] ^= 0x80;
        }
        assert_eq!(
            run(&["encode", "--in", s(p), "--out", s(&p.with_file_name("s"))]).0,
            0
        );
    }
    fs::copy(d.join("two/s/m.000.shard"), d.join("one/s/m.000.shard")).expect("cp");
    let (rc, out) = run(&[
        "recover",
        "--shards",
        s(&d.join("one/s")),
        "--out",
        s(&d.join("o")),
    ]);
    assert!(rc == 2 && out.contains("more than one file"), "{out}");
}

#[test]
fn output_is_kept_apart_from_shards() {
    let (_, shards) = sample("apart");
    let lost = shards.join("a.002.shard");
    fs::remove_file(&lost).expect("rm");
    for name in ["a.002.shard", "new.SHARD"] {
        let out = shards.join(name);
        assert_eq!(
            run(&["recover", "--shards", s(&shards), "--out", s(&out)]).0,
            2
        );
        assert!(!out.exists());
    }
    // A plain name there is fine, and no work file is left.
    let out = shards.join("whole");
    assert_eq!(
        run(&["recover", "--shards", s(&shards), "--out", s(&out)]).0,
        0
    );
    assert_eq!(fs::read(out).expect("file"), bytes(5000));
    assert_eq!(fs::read_dir(&shards).expect("dir").count(), 7);
}

#[test]
fn a_full_set_is_healthy_beside_a_bad_file() {
    let (_, shards) = sample("beside");
    fs::write(shards.join("old.shard"), b"junk").expect("write");
    for verb in ["verify", "recover", "verify"] {
        let (rc, out) = run(&[verb, "--shards", s(&shards)]);
        assert!(
            rc == 0 && out.contains("ignored: old.shard"),
            "{verb}: {out}"
        );
    }
}

/// Any name encode accepts, recover can rebuild.
#[test]
fn long_names_can_be_recovered() {
    let d = dir("long");
    let mut done = 0;
    for n in [200usize, 241, 243, 245, 246] {
        let file = d.join("x".repeat(n));
        let shards = d.join(n.to_string());
        if fs::write(&file, bytes(500)).is_err() {
            continue;
        }
        if run(&["encode", "--in", s(&file), "--out", s(&shards)]).0 == 0 {
            let lost = shards.join(format!("{}.003.shard", "x".repeat(n)));
            fs::remove_file(lost).expect("rm");
            let (rc, out) = run(&["recover", "--shards", s(&shards)]);
            assert_eq!(rc, 0, "{n}: {out}");
            done += 1;
        }
    }
    assert!(done > 0);
}

#[cfg(windows)]
#[test]
fn a_good_shard_is_recognised_whatever_its_case() {
    let (_, shards) = sample("case");
    fs::remove_file(shards.join("a.002.shard")).expect("rm");
    fs::rename(shards.join("a.003.shard"), shards.join("A.002.shard")).expect("mv");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert!(rc == 2 && out.contains("holds shard 3"), "{out}");
}

#[test]
fn only_regular_files_are_encoded() {
    let d = dir("not_a_file");
    assert_eq!(
        run(&["encode", "--in", s(&d), "--out", s(&d.join("s"))]).0,
        2
    );
}

/// A shard of another file is never written over, however it is damaged or
/// spelled.
#[test]
fn shards_of_other_files_are_kept() {
    for (case, name) in [("cut", "a.002.shard"), ("upper", "a.002.SHARD")] {
        let (_, shards) = sample(&format!("foreign_{case}"));
        let d = dir(&format!("foreign_{case}_other"));
        fs::write(d.join("z"), bytes(4999)).expect("write");
        assert_eq!(
            run(&["encode", "--in", s(&d.join("z")), "--out", s(&d)]).0,
            0
        );
        let mut other = fs::read(d.join("z.002.shard")).expect("shard");
        if case == "cut" {
            other.pop();
        }
        fs::remove_file(shards.join("a.002.shard")).expect("rm");
        fs::write(shards.join(name), &other).expect("write");
        let (rc, out) = run(&["recover", "--shards", s(&shards)]);
        assert!(
            rc == 2 && out.contains("more than one file"),
            "{case}: {out}"
        );
        assert_eq!(fs::read(shards.join(name)).expect("shard"), other);
    }
}

#[test]
fn names_follow_the_set_not_a_copy() {
    let (_, shards) = sample("follow");
    fs::copy(
        shards.join("a.000.shard"),
        shards.join("Copy of a.000.shard"),
    )
    .expect("cp");
    fs::remove_file(shards.join("a.002.shard")).expect("rm");
    assert_eq!(run(&["recover", "--shards", s(&shards)]).0, 0);
    assert!(shards.join("a.002.shard").exists());
}

#[test]
fn a_zeroed_header_is_damage_and_options_do_not_repeat() {
    let (file, shards) = sample("zeroed");
    let path = shards.join("a.001.shard");
    let good = fs::read(&path).expect("shard");
    let mut b = good.clone();
    b[8..128].fill(0);
    fs::write(&path, b).expect("write");
    assert_eq!(run(&["recover", "--shards", s(&shards)]).0, 0);
    assert_eq!(fs::read(&path).expect("shard"), good);
    let twice = [
        "encode",
        "--in",
        s(&file),
        "--in",
        s(&file),
        "--out",
        s(&shards),
    ];
    assert!(run(&twice).1.contains("given twice"));
}

/// `/proc` files say they are empty.
#[cfg(target_os = "linux")]
#[test]
fn a_file_that_understates_its_size_is_refused() {
    let d = dir("proc");
    let (rc, out) = run(&["encode", "--in", "/proc/cpuinfo", "--out", s(&d.join("s"))]);
    assert!(rc == 2 && out.contains("reported size"), "{out}");
}

#[cfg(target_os = "linux")]
#[test]
fn pipes_are_refused_and_odd_names_work() {
    use std::os::unix::ffi::OsStrExt;
    use std::process::Stdio;
    let d = dir("unix");
    let mut c = Command::new(env!("CARGO_BIN_EXE_rerasure"))
        .args(["encode", "--in", "/dev/stdin", "--out", s(&d.join("s"))])
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn");
    assert_eq!(c.wait().expect("wait").code(), Some(2));
    let file = d.join(std::ffi::OsStr::from_bytes(b"caf\xe9.tar"));
    fs::write(&file, bytes(99)).expect("write");
    let shards = d.join("t");
    let ok = |c: &mut Command| assert!(c.status().expect("run").success());
    let exe = env!("CARGO_BIN_EXE_rerasure");
    ok(Command::new(exe)
        .args(["encode", "--in"])
        .arg(&file)
        .arg("--out")
        .arg(&shards));
    let back = d.join(std::ffi::OsStr::from_bytes(b"back\xe9"));
    ok(Command::new(exe)
        .args(["recover", "--shards"])
        .arg(&shards)
        .arg("--out")
        .arg(&back));
    assert_eq!(fs::read(back).expect("file"), bytes(99));
}
