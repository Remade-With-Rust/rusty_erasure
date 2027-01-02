//! File-level `encode`, `recover` and `verify`.
//!
//! A file becomes `k + p` shard files: a 128-byte header, then the payload. Data
//! shard `j` is the `j`-th contiguous `shard_len` bytes of the file, zero-padded
//! at the end, so the payloads of the first `k` shards concatenate to the file.
//! Everything is streamed in blocks: memory is `(k + p)` blocks, not the file.
//!
//! # Shard format 1 (integers little-endian)
//!
//! | bytes | content |
//! |---|---|
//! | 0..8 | `RERASURE` |
//! | 8 | format, 1 |
//! | 9 | matrix: 0 Cauchy, 1 Vandermonde |
//! | 10, 11, 12 | `k`, `p`, index of this shard |
//! | 16..24 | length of the original file |
//! | 32..64 | SHA-256 of the original file |
//! | 64..96 | SHA-256 of this shard's payload |
//! | 120..128 | first 8 bytes of the SHA-256 of bytes 0..120 |
//!
//! Everything else is zero; a reader refuses a valid header where it is not.
//! `shard_len` is the file length divided by `k`, rounded up.
//!
//! Parity shard `i` (from 0) is the sum over data shards `j` of `c(i, j) * data[j]`,
//! byte by byte, in GF(2^8) with polynomial 0x11d. Cauchy: `c = 1 / ((k + i) ^ j)`.
//! Vandermonde: `c = 2^(i * j)`.
//!
//! The digests catch accidents: flipped bits, truncated copies, shards of two
//! files mixed up. They are not signed, so they do not stop someone who can
//! rewrite a whole shard.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rusty_erasure::{Coder, Matrix, coder};

use crate::sha256::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"RERASURE";
const VERSION: u8 = 1;
const HEADER: usize = 128;
const SEALED: usize = 120;
const BLOCK: usize = 1 << 18;
const EXT: &str = "shard";
const NEWER: &str = "made by a newer version of this tool; move it away to go on without it";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Set {
    vandermonde: bool,
    k: u8,
    p: u8,
    file_len: u64,
    /// Digest of the original file: also what ties shards to one encode.
    file_sum: Digest,
}

impl Set {
    fn n(&self) -> usize {
        usize::from(self.k) + usize::from(self.p)
    }
    fn shard_len(&self) -> u64 {
        self.file_len.div_ceil(u64::from(self.k))
    }
    fn coder(&self) -> Result<Coder, String> {
        let (k, p) = (usize::from(self.k), usize::from(self.p));
        let m = if self.vandermonde {
            Matrix::reed_solomon(k, p)
        } else {
            Matrix::cauchy(k, p)
        };
        coder(m.map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }
    fn header(&self, index: usize, sum: Digest) -> [u8; HEADER] {
        let mut h = [0u8; HEADER];
        h[..8].copy_from_slice(MAGIC);
        h[8..13].copy_from_slice(&[
            VERSION,
            u8::from(self.vandermonde),
            self.k,
            self.p,
            index as u8, // k + p <= 255, enforced by the matrix
        ]);
        h[16..24].copy_from_slice(&self.file_len.to_le_bytes());
        h[32..64].copy_from_slice(&self.file_sum);
        h[64..96].copy_from_slice(&sum);
        let own = Sha256::of(&h[..SEALED]);
        h[SEALED..].copy_from_slice(&own[..HEADER - SEALED]);
        h
    }
    fn parse(h: &[u8; HEADER]) -> Result<(Self, usize, Digest), String> {
        if &h[..8] != MAGIC {
            return Err("not a shard file".into());
        }
        let sealed = |h: &[u8; HEADER]| Sha256::of(&h[..SEALED])[..8] == h[SEALED..];
        if h[8] != VERSION {
            // A newer format may seal its header differently, so its own seal
            // proves nothing. But if this one is right once the format byte
            // reads 1, that byte is simply damaged.
            let mut as_ours = *h;
            as_ours[8] = VERSION;
            return Err(if h[8] == 0 || sealed(&as_ours) {
                "damaged header".into()
            } else {
                format!("{NEWER} (format {})", h[8])
            });
        }
        if !sealed(h) {
            return Err("damaged header".into());
        }
        let digest = |at: usize| *h[at..].first_chunk::<32>().expect("inside the header");
        let set = Self {
            vandermonde: h[9] == 1,
            k: h[10],
            p: h[11],
            file_len: u64::from_le_bytes(*h[16..].first_chunk().expect("inside the header")),
            file_sum: digest(32),
        };
        let index = usize::from(h[12]);
        if set.k == 0 || set.p == 0 || set.n() > 255 || index >= set.n() {
            return Err("impossible header".into());
        }
        // Sealed and sane, yet saying something this version does not know.
        let zero = [&h[13..16], &h[24..32], &h[96..SEALED]];
        if h[9] > 1 || zero.iter().any(|z| z.iter().any(|&b| b != 0)) {
            return Err(format!("{NEWER} (unknown fields)"));
        }
        Ok((set, index, digest(64)))
    }
}

fn at<T>(path: &Path, r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

/// Create a file that must not exist yet.
fn create_new(path: &Path) -> Result<File, String> {
    let mut how = File::options();
    how.read(true).write(true).create_new(true);
    how.open(path).map_err(|e| match e.kind() {
        ErrorKind::AlreadyExists => format!(
            "{} already exists; nothing is overwritten (delete it if an earlier run was \
             interrupted)",
            path.display()
        ),
        _ => format!("{}: {e}", path.display()),
    })
}

/// Create a work file beside `target`. Leftovers of interrupted runs are stepped
/// over, not deleted: they might be someone's. For a shard the name is no longer
/// than the shard's own.
fn create_temp(target: &Path) -> Result<(File, PathBuf), String> {
    let shard = target.extension().is_some_and(|e| e == EXT);
    let mut last = String::new();
    for n in 0..10 {
        let path = if shard {
            target.with_extension(format!("tmp{n}"))
        } else {
            let mut name = target.as_os_str().to_owned();
            name.push(format!(".tmp{n}"));
            PathBuf::from(name)
        };
        match create_new(&path) {
            Ok(file) => return Ok((file, path)),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Block lengths covering `len` bytes.
fn blocks(len: u64) -> impl Iterator<Item = usize> {
    (0..len.div_ceil(BLOCK as u64))
        .map(move |i| (len - i * BLOCK as u64).min(BLOCK as u64) as usize)
}

/// A file can hold more than its reported length: `/proc` reports 0, and a log
/// grows while it is read. Taking the length at its word drops the rest.
fn ends(path: &Path, f: &mut File) -> Result<(), String> {
    match at(path, f.read(&mut [0; 1]))? {
        0 => Ok(()),
        _ => Err(format!(
            "{} holds more than its reported size, or is still growing",
            path.display()
        )),
    }
}

fn sum_file(path: &Path) -> Result<(u64, Digest), String> {
    let mut f = at(path, File::open(path))?;
    let len = at(path, f.metadata())?.len();
    let (mut sum, mut buf) = (Sha256::new(), vec![0u8; BLOCK]);
    for n in blocks(len) {
        at(path, f.read_exact(&mut buf[..n]))?;
        sum.add(&buf[..n]);
    }
    ends(path, &mut f)?;
    Ok((len, sum.finish()))
}

/// Digest of the original file as the data shards hold it. Every shard can be
/// intact and the parity consistent while the set restores something else: that
/// is what a file modified during `encode` leaves behind.
fn data_sum<P: AsRef<Path>>(set: &Set, data: &[P]) -> Result<Digest, String> {
    let (mut sum, mut buf) = (Sha256::new(), vec![0u8; BLOCK]);
    let mut left = set.file_len;
    for path in data {
        let path = path.as_ref();
        let mut f = at(path, File::open(path))?;
        at(path, f.seek(SeekFrom::Start(HEADER as u64)))?;
        for n in blocks(set.shard_len().min(left)) {
            at(path, f.read_exact(&mut buf[..n]))?;
            sum.add(&buf[..n]);
            left -= n as u64;
        }
    }
    Ok(sum.finish())
}

fn shard_name(stem: &str, index: usize) -> String {
    format!("{stem}.{index:03}.{EXT}")
}

/// Split `input` into `k + p` shard files in `out`. Refuses to overwrite.
pub fn encode(
    k: usize,
    p: usize,
    vandermonde: bool,
    input: &Path,
    out: &Path,
) -> Result<String, String> {
    let (Ok(k8), Ok(p8)) = (u8::try_from(k), u8::try_from(p)) else {
        return Err(format!("--k {k} --p {p}: at most 255 shards in all"));
    };
    // A pipe or device has no length to split, and reports 0: it would "work".
    if !at(input, fs::metadata(input))?.is_file() {
        return Err(format!("{}: not a regular file", input.display()));
    }
    let (file_len, file_sum) = sum_file(input)?;
    let set = Set {
        vandermonde,
        k: k8,
        p: p8,
        file_len,
        file_sum,
    };
    let c = set.coder()?;
    let stem = input
        .file_name()
        .ok_or("--in names no file")?
        .to_string_lossy();
    at(out, fs::create_dir_all(out))?;
    let paths: Vec<PathBuf> = (0..k + p).map(|i| out.join(shard_name(&stem, i))).collect();
    let mut made = Vec::new();
    let done = (|| {
        let mut files = Vec::with_capacity(k + p);
        for path in &paths {
            let mut file = create_new(path)?;
            made.push(path);
            at(path, file.write_all(&[0; HEADER]))?;
            files.push(file);
        }
        let mut src = at(input, File::open(input))?;
        let mut sums = vec![Sha256::new(); k + p];
        let mut bufs = vec![vec![0u8; BLOCK]; k + p];
        let mut pos = 0u64;
        for n in blocks(set.shard_len()) {
            let (data, parity) = bufs.split_at_mut(k);
            for (j, b) in data.iter_mut().enumerate() {
                // Whatever lies past the end of the file is zero padding.
                let from = j as u64 * set.shard_len() + pos;
                let have = file_len.saturating_sub(from).min(n as u64) as usize;
                at(input, src.seek(SeekFrom::Start(from)))?;
                at(input, src.read_exact(&mut b[..have]))?;
                b[have..n].fill(0);
            }
            let refs: Vec<&[u8]> = data.iter().map(|b| &b[..n]).collect();
            let mut outs: Vec<&mut [u8]> = parity.iter_mut().map(|b| &mut b[..n]).collect();
            c.encode(&refs, &mut outs).map_err(|e| e.to_string())?;
            for ((f, s), (b, path)) in files.iter_mut().zip(&mut sums).zip(bufs.iter().zip(&paths))
            {
                s.add(&b[..n]);
                at(path, f.write_all(&b[..n]))?;
            }
            pos += n as u64;
        }
        for (i, (f, path)) in files.iter_mut().zip(&paths).enumerate() {
            at(path, f.rewind())?;
            at(path, f.write_all(&set.header(i, sums[i].clone().finish())))?;
            at(path, f.sync_all())?;
        }
        at(input, src.seek(SeekFrom::Start(file_len)))?;
        ends(input, &mut src)?;
        if data_sum(&set, &paths[..k])? != file_sum {
            return Err(format!(
                "{} changed while it was being read",
                input.display()
            ));
        }
        Ok(())
    })();
    if let Err(e) = done {
        // Only files this call created; an existing one is never touched.
        for path in made {
            let _ = fs::remove_file(path);
        }
        return Err(e);
    }
    Ok(format!(
        "{} bytes -> {k} data + {p} parity shards of {} bytes in {}; any {k} of them restore it",
        file_len,
        set.shard_len(),
        out.display()
    ))
}

/// The shards found in a directory: the good ones by index, and the shard files
/// that are not usable, as (name, reason).
struct Found {
    set: Set,
    stem: String,
    good: Vec<Option<PathBuf>>,
    strays: Vec<(String, String)>,
}

impl Found {
    fn lost(&self) -> Vec<usize> {
        (0..self.good.len())
            .filter(|&i| self.good[i].is_none())
            .collect()
    }
    /// One line for each thing wrong.
    fn report(&self) -> String {
        let strays = self.strays.iter().map(|(n, why)| format!("\n  {n}: {why}"));
        let lost = self.lost();
        let lost = lost
            .iter()
            .map(|i| format!("\n  shard {i}: missing or damaged"));
        strays.chain(lost).collect()
    }
}

fn scan(dir: &Path) -> Result<Found, String> {
    let mut names: Vec<PathBuf> = at(dir, fs::read_dir(dir))?
        .map(|e| at(dir, e).map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    names.retain(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(EXT)));
    names.sort();
    let mixed = |name: &str| {
        format!(
            "{} holds shards of more than one file ({name} is from another)",
            dir.display()
        )
    };
    let mut found: Option<Found> = None;
    let mut bad = Vec::new();
    // How many good shards carry each name: a stray copy must not rename the set.
    let mut stems: BTreeMap<String, usize> = BTreeMap::new();
    for path in names {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        match check(&path) {
            // Never treated as damage: recover would write over it.
            Err((_, why)) if why.starts_with(NEWER) => return Err(format!("{name}: {why}")),
            Err((set, why)) => bad.push((name, why, set)),
            Ok((set, index)) => {
                let f = found.get_or_insert_with(|| Found {
                    set,
                    stem: "recovered".to_string(),
                    good: vec![None; set.n()],
                    strays: Vec::new(),
                });
                if f.set != set {
                    return Err(mixed(&name));
                }
                // Of two copies of a shard, the one named for its index wins.
                let suffix = format!(".{index:03}.{EXT}");
                let cut = name.len().saturating_sub(suffix.len());
                let named = name
                    .get(cut..)
                    .is_some_and(|s| s.eq_ignore_ascii_case(&suffix));
                if named {
                    *stems.entry(name[..cut].to_string()).or_default() += 1;
                }
                if named || f.good[index].is_none() {
                    f.good[index] = Some(path);
                }
            }
        }
    }
    let mut f = found.ok_or_else(|| format!("no usable shards in {}", dir.display()))?;
    if let Some((stem, _)) = stems.into_iter().max_by_key(|&(_, n)| n) {
        f.stem = stem;
    }
    for (name, why, set) in bad {
        // Damaged, but its header still says whose it is.
        if set.is_some_and(|s| s != f.set) {
            return Err(mixed(&name));
        }
        f.strays.push((name, why));
    }
    Ok(f)
}

/// Header, size and payload digest of one shard file. An error comes with the
/// set the file belongs to when its header is intact.
fn check(path: &Path) -> Result<(Set, usize), (Option<Set>, String)> {
    let io = |e: std::io::Error| (None, e.to_string());
    let mut f = File::open(path).map_err(io)?;
    let mut h = [0u8; HEADER];
    f.read_exact(&mut h)
        .map_err(|_| (None, "too short for a header".to_string()))?;
    let (set, index, want) = Set::parse(&h).map_err(|why| (None, why))?;
    // Checked before anything is sized from the header.
    let len = f.metadata().map_err(io)?.len() - HEADER as u64;
    if len != set.shard_len() {
        let why = format!("payload is {len} bytes, not {}", set.shard_len());
        return Err((Some(set), why));
    }
    let (mut sum, mut buf) = (Sha256::new(), vec![0u8; BLOCK]);
    for n in blocks(len) {
        f.read_exact(&mut buf[..n]).map_err(io)?;
        sum.add(&buf[..n]);
    }
    if sum.finish() != want {
        return Err((Some(set), "damaged payload".into()));
    }
    Ok((set, index))
}

/// Rebuild the missing and damaged shards of `dir` in place, and the original
/// file at `out` when asked.
pub fn recover(dir: &Path, out: Option<&Path>) -> Result<String, String> {
    let f = scan(dir)?;
    let (k, n) = (usize::from(f.set.k), f.set.n());
    let have = f.good.iter().flatten().count();
    if have < k {
        return Err(format!("only {have} good shards, {k} needed{}", f.report()));
    }
    let lost = f.lost();
    if let Some(path) = out {
        if at(path, path.try_exists())? {
            return Err(format!(
                "{} already exists; nothing is overwritten",
                path.display()
            ));
        }
        // It would be taken for a shard, or be one of those about to be written.
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
        let beside =
            fs::canonicalize(parent.unwrap_or(Path::new("."))).ok() == fs::canonicalize(dir).ok();
        if beside
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(EXT))
        {
            return Err(format!(
                "{}: a shard's name, among the shards",
                path.display()
            ));
        }
    }
    // The header says which shard a file is; the name says where a rebuilt one
    // goes. When a good shard was renamed those can collide.
    for &i in &lost {
        let to = dir.join(shard_name(&f.stem, i));
        // Resolved, because names may differ and still be one file (case).
        let there = fs::canonicalize(&to).ok();
        let same = |g: &Option<PathBuf>| {
            there.is_some() && g.as_ref().and_then(|g| fs::canonicalize(g).ok()) == there
        };
        if let Some(held) = f.good.iter().position(same) {
            return Err(format!(
                "{} holds shard {held}, not {i}; rename it to {} first",
                to.display(),
                shard_name(&f.stem, held)
            ));
        }
    }
    let c = f.set.coder()?;
    let present: Vec<bool> = f.good.iter().map(Option::is_some).collect();
    let plan = c.decode_plan(&present, &lost).map_err(|e| e.to_string())?;
    let mut made: Vec<PathBuf> = Vec::new();
    let done = (|| {
        let mut files: Vec<Option<(File, &Path)>> = Vec::with_capacity(n);
        for g in &f.good {
            files.push(match g {
                Some(path) => {
                    let mut file = at(path, File::open(path))?;
                    at(path, file.seek(SeekFrom::Start(HEADER as u64)))?;
                    Some((file, path))
                }
                None => None,
            });
        }
        let (mut fresh, mut temp) = (Vec::new(), Vec::new());
        for &i in &lost {
            let (mut file, path) = create_temp(&dir.join(shard_name(&f.stem, i)))?;
            made.push(path.clone());
            at(&path, file.write_all(&[0; HEADER]))?;
            fresh.push(file);
            temp.push(path);
        }
        let mut whole = None;
        if let Some(out) = out {
            let (file, path) = create_temp(out)?;
            made.push(path.clone());
            whole = Some((file, path));
        }
        let mut sums = vec![Sha256::new(); lost.len()];
        let mut bufs = vec![vec![0u8; BLOCK]; n];
        let mut built = vec![vec![0u8; BLOCK]; lost.len()];
        let mut pos = 0u64;
        for len in blocks(f.set.shard_len()) {
            for (b, file) in bufs.iter_mut().zip(&mut files) {
                if let Some((file, path)) = file {
                    at(path, file.read_exact(&mut b[..len]))?;
                }
            }
            let shards: Vec<Option<&[u8]>> = bufs
                .iter()
                .zip(&present)
                .map(|(b, &ok)| ok.then_some(&b[..len]))
                .collect();
            let mut outs: Vec<&mut [u8]> = built.iter_mut().map(|b| &mut b[..len]).collect();
            c.recover_with(&plan, &shards, &mut outs)
                .map_err(|e| e.to_string())?;
            for ((b, file), (s, path)) in
                built.iter().zip(&mut fresh).zip(sums.iter_mut().zip(&temp))
            {
                s.add(&b[..len]);
                at(path, file.write_all(&b[..len]))?;
            }
            if let Some((file, path)) = &mut whole {
                for (j, good) in bufs.iter().enumerate().take(k) {
                    let from = j as u64 * f.set.shard_len() + pos;
                    let keep = f.set.file_len.saturating_sub(from).min(len as u64) as usize;
                    let b = match lost.binary_search(&j) {
                        Ok(at) => &built[at],
                        Err(_) => good,
                    };
                    at(path, file.seek(SeekFrom::Start(from)))?;
                    at(path, file.write_all(&b[..keep]))?;
                }
            }
            pos += len as u64;
        }
        for (((&i, file), s), path) in lost.iter().zip(&mut fresh).zip(&sums).zip(&temp) {
            at(path, file.rewind())?;
            at(path, file.write_all(&f.set.header(i, s.clone().finish())))?;
            at(path, file.sync_all())?;
        }
        if let Some((file, path)) = &whole {
            at(path, file.sync_all())?;
        }
        // What was rebuilt must restore the original, whether or not that was
        // asked for. Nothing has its final name yet.
        let data: Vec<&PathBuf> = (0..k)
            .map(|j| match lost.binary_search(&j) {
                Ok(at) => &temp[at],
                Err(_) => f.good[j].as_ref().expect("not lost"),
            })
            .collect();
        let right = (f.set.file_len, f.set.file_sum);
        if data_sum(&f.set, &data)? != right.1
            || whole
                .as_ref()
                .map_or(Ok(right), |(_, path)| sum_file(path))?
                != right
        {
            return Err("the shards do not restore the original file".to_string());
        }
        Ok((temp, whole.map(|(_, path)| path)))
    })();
    let (temp, whole) = match done {
        Ok(ready) => ready,
        Err(e) => {
            for path in made {
                let _ = fs::remove_file(path);
            }
            return Err(e);
        }
    };
    // Good bytes are on disk before a damaged shard is replaced.
    let mut failed = Vec::new();
    let mut strays = f.strays;
    for (&i, path) in lost.iter().zip(&temp) {
        let name = shard_name(&f.stem, i);
        let to = dir.join(&name);
        if let Err(e) = fs::rename(path, &to) {
            failed.push(format!("{}: {e}", to.display()));
            let _ = fs::remove_file(path);
        } else {
            strays.retain(|(n, _)| !n.eq_ignore_ascii_case(&name));
        }
    }
    // Last, so that a file of this name is whole and no shard can replace it.
    if let (Some(path), Some(out)) = (whole, out) {
        let free = at(out, out.try_exists()).map(|there| !there);
        let named = match free {
            Ok(true) => at(out, fs::rename(&path, out)),
            Ok(false) => Err(format!("{} appeared meanwhile", out.display())),
            Err(e) => Err(e),
        };
        if let Err(e) = named {
            let _ = fs::remove_file(path);
            return Err(format!("the shards are repaired, but not the output: {e}"));
        }
    }
    let file = out.map_or(String::new(), |o| format!("; wrote {}", o.display()));
    if !failed.is_empty() {
        return Err(format!(
            "could not replace {} shard(s){file}\n  {}",
            failed.len(),
            failed.join("\n  ")
        ));
    }
    Ok(format!(
        "rebuilt {} of {n} shards {lost:?}{file}{}",
        lost.len(),
        also(&strays)
    ))
}

/// Unusable files beside the set. Only named: one may be the user's own.
fn also(strays: &[(String, String)]) -> String {
    strays
        .iter()
        .map(|(name, why)| format!("\n  ignored: {name} ({why})"))
        .collect()
}

/// Check every shard, and that parity agrees with data. `Ok(false)` when
/// something is missing or damaged.
pub fn verify(dir: &Path) -> Result<(bool, String), String> {
    let f = scan(dir)?;
    let (k, n) = (usize::from(f.set.k), f.set.n());
    let good = n - f.lost().len();
    if good < n {
        let fate = if good >= k {
            "recoverable"
        } else {
            "NOT recoverable"
        };
        return Ok((
            false,
            format!("{good} of {n} shards good, {fate}{}", f.report()),
        ));
    }
    let c = f.set.coder()?;
    let mut files = Vec::with_capacity(n);
    for path in f.good.iter().flatten() {
        let mut file = at(path, File::open(path))?;
        at(path, file.seek(SeekFrom::Start(HEADER as u64)))?;
        files.push((file, path));
    }
    let mut bufs = vec![vec![0u8; BLOCK]; n];
    for len in blocks(f.set.shard_len()) {
        for (b, (file, path)) in bufs.iter_mut().zip(&mut files) {
            at(path, file.read_exact(&mut b[..len]))?;
        }
        let refs: Vec<&[u8]> = bufs.iter().map(|b| &b[..len]).collect();
        let (data, parity) = refs.split_at(k);
        if !c.verify(data, parity).map_err(|e| e.to_string())? {
            return Ok((
                false,
                "every digest is right, but parity disagrees with data".into(),
            ));
        }
    }
    let data: Vec<&PathBuf> = f.good[..k].iter().flatten().collect();
    if data_sum(&f.set, &data)? != f.set.file_sum {
        return Ok((
            false,
            "the shards agree with each other but not with the original file".into(),
        ));
    }
    Ok((
        true,
        format!("all {n} shards good, parity consistent{}", also(&f.strays)),
    ))
}
