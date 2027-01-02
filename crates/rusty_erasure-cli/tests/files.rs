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
    let mut cases: Vec<Vec<u8>> = [0, 7, 63, 64, 70].map(|n| good[..n].to_vec()).to_vec();
    for i in 0..64 {
        let mut c = good.clone();
        c[i] ^= 0xFF;
        cases.push(c);
    }
    for c in cases {
        fs::write(&path, &c).expect("write");
        let (rc, out) = run(&["verify", "--shards", s(&shards)]);
        assert!(rc == 1 && !out.contains("panicked"), "{out}");
    }
}

/// Recomputes a header's own checksum. Written out here on purpose: it pins the
/// on-disk format independently of the code under test.
fn seal(shard: &mut [u8]) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in shard[..56].as_chunks::<8>().0 {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x100_0000_01b3);
        h ^= h >> 32;
    }
    shard[56..64].copy_from_slice(&h.to_le_bytes());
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
    fs::write(shards.join("a.001.shard.tmp"), b"half a shard").expect("write");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert_eq!(rc, 0, "{out}");
    assert_eq!(fs::read(&lost).expect("shard"), good);
    assert_eq!(fs::read_dir(&shards).expect("dir").count(), 6);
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
        b[24] ^= 1; // the recorded checksum of the original file
        seal(&mut b);
        fs::write(&path, b).expect("write");
    }
    let (rc, out) = run(&["verify", "--shards", s(&shards)]);
    assert!(rc == 1 && out.contains("not with the original"), "{out}");
}

#[test]
fn a_newer_format_is_refused_not_overwritten() {
    let (_, shards) = sample("newer");
    let path = shards.join("a.001.shard");
    let mut b = fs::read(&path).expect("shard");
    b[8] = 2;
    seal(&mut b);
    fs::write(&path, &b).expect("write");
    let (rc, out) = run(&["recover", "--shards", s(&shards)]);
    assert!(rc == 2 && out.contains("newer version"), "{out}");
    assert_eq!(fs::read(&path).expect("shard"), b);
}

#[test]
fn only_regular_files_are_encoded() {
    let d = dir("not_a_file");
    assert_eq!(
        run(&["encode", "--in", s(&d), "--out", s(&d.join("s"))]).0,
        2
    );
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
