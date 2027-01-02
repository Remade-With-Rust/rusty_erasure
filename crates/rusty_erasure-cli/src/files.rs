//! File-level `encode`, `recover` and `verify`.
//!
//! A file becomes `k + p` shard files: a 64-byte header, then the payload. Data
//! shard `j` is the `j`-th contiguous `shard_len` bytes of the file, zero-padded
//! at the end, so the payloads of the first `k` shards concatenate to the file.
//! Everything is streamed in blocks: memory is `(k + p)` blocks, not the file.
//!
//! The checksums catch accidents (a flipped bit, a truncated copy, shards of two
//! files mixed up). They are not a MAC and say nothing about tampering.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rusty_erasure::{Coder, Matrix, coder};

const MAGIC: &[u8; 8] = b"RERASURE";
const VERSION: u8 = 1;
const HEADER: usize = 64;
const BLOCK: usize = 1 << 18;
const EXT: &str = "shard";
const NEWER: &str = "made by a newer version of this tool";

/// FNV-1a over little-endian 64-bit words, left-over bytes one at a time. The
/// result does not depend on how the input was split between calls. Each step
/// is a bijection, so a change confined to one word is always seen.
#[derive(Clone, Copy)]
struct Sum {
    state: u64,
    held: [u8; 8],
    n: usize,
}

impl Sum {
    const fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
            held: [0; 8],
            n: 0,
        }
    }
    fn of(bytes: &[u8]) -> u64 {
        let mut s = Self::new();
        s.add(bytes);
        s.finish()
    }
    fn add(&mut self, mut bytes: &[u8]) {
        if self.n > 0 {
            let take = bytes.len().min(8 - self.n);
            self.held[self.n..self.n + take].copy_from_slice(&bytes[..take]);
            self.n += take;
            bytes = &bytes[take..];
            if self.n < 8 {
                return;
            }
            self.mix(u64::from_le_bytes(self.held));
        }
        let (words, tail) = bytes.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        self.held[..tail.len()].copy_from_slice(tail);
        self.n = tail.len();
    }
    fn finish(mut self) -> u64 {
        for i in 0..self.n {
            self.mix(u64::from(self.held[i]));
        }
        self.state
    }
    fn mix(&mut self, v: u64) {
        self.state = (self.state ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        self.state ^= self.state >> 32;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Set {
    vandermonde: bool,
    k: u8,
    p: u8,
    file_len: u64,
    /// Checksum of the original file: also what ties shards to one encode.
    file_sum: u64,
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
    fn header(&self, index: usize, sum: u64) -> [u8; HEADER] {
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
        h[24..32].copy_from_slice(&self.file_sum.to_le_bytes());
        h[32..40].copy_from_slice(&sum.to_le_bytes());
        let own = Sum::of(&h[..56]);
        h[56..].copy_from_slice(&own.to_le_bytes());
        h
    }
    fn parse(h: &[u8; HEADER]) -> Result<(Self, usize, u64), String> {
        let word = |at: usize| u64::from_le_bytes(h[at..at + 8].try_into().expect("8 bytes"));
        if &h[..8] != MAGIC {
            return Err("not a shard file".into());
        }
        if Sum::of(&h[..56]) != word(56) {
            return Err("damaged header".into());
        }
        if h[8] != VERSION {
            return Err(format!("{NEWER} (format {})", h[8]));
        }
        let set = Self {
            vandermonde: h[9] == 1,
            k: h[10],
            p: h[11],
            file_len: word(16),
            file_sum: word(24),
        };
        let index = usize::from(h[12]);
        if set.k == 0 || set.p == 0 || set.n() > 255 || index >= set.n() || h[9] > 1 {
            return Err("impossible header".into());
        }
        Ok((set, index, word(32)))
    }
}

fn at<T>(path: &Path, r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

fn create_new(path: &Path) -> Result<File, String> {
    at(
        path,
        File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path),
    )
}

/// Block lengths covering `len` bytes.
fn blocks(len: u64) -> impl Iterator<Item = usize> {
    (0..len.div_ceil(BLOCK as u64))
        .map(move |i| (len - i * BLOCK as u64).min(BLOCK as u64) as usize)
}

fn sum_file(path: &Path) -> Result<(u64, u64), String> {
    let mut f = at(path, File::open(path))?;
    let len = at(path, f.metadata())?.len();
    let (mut sum, mut buf) = (Sum::new(), vec![0u8; BLOCK]);
    for n in blocks(len) {
        at(path, f.read_exact(&mut buf[..n]))?;
        sum.add(&buf[..n]);
    }
    Ok((len, sum.finish()))
}

/// Checksum of the original file as the data shards hold it. Every shard can be
/// intact and the parity consistent while the set restores something else: that
/// is what a file modified during `encode` leaves behind.
fn data_sum<P: AsRef<Path>>(set: &Set, data: &[P]) -> Result<u64, String> {
    let (mut sum, mut buf) = (Sum::new(), vec![0u8; BLOCK]);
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
        let mut sums = vec![Sum::new(); k + p];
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
            at(path, f.write_all(&set.header(i, sums[i].finish())))?;
            at(path, f.sync_all())?;
        }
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

/// The shards found in a directory: the good ones by index, and what is wrong
/// with the rest.
struct Found {
    set: Set,
    stem: String,
    good: Vec<Option<PathBuf>>,
    notes: Vec<String>,
}

fn scan(dir: &Path) -> Result<Found, String> {
    let mut names: Vec<PathBuf> = at(dir, fs::read_dir(dir))?
        .map(|e| at(dir, e).map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    names.retain(|p| p.extension().is_some_and(|e| e == EXT));
    names.sort();
    let mut found: Option<Found> = None;
    let mut notes = Vec::new();
    for path in names {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        match check(&path) {
            // Never treated as damage: recover would write over it.
            Err(why) if why.starts_with(NEWER) => return Err(format!("{name}: {why}")),
            Err(why) => notes.push(format!("{name}: {why}")),
            Ok((set, index)) => {
                let f = found.get_or_insert_with(|| Found {
                    set,
                    stem: String::new(),
                    good: vec![None; set.n()],
                    notes: Vec::new(),
                });
                if f.set != set {
                    return Err(format!(
                        "{} holds shards of more than one file ({name} is from another)",
                        dir.display()
                    ));
                }
                // Of two copies of a shard, the one named for its index wins.
                let stem = name.strip_suffix(&format!(".{index:03}.{EXT}"));
                if let Some(stem) = stem.filter(|_| f.stem.is_empty()) {
                    f.stem = stem.to_string();
                }
                if stem.is_some() || f.good[index].is_none() {
                    f.good[index] = Some(path);
                }
            }
        }
    }
    let mut f = found.ok_or_else(|| format!("no usable shards in {}", dir.display()))?;
    f.notes = notes;
    if f.stem.is_empty() {
        f.stem = "recovered".to_string();
    }
    for (i, g) in f.good.iter().enumerate() {
        if g.is_none() {
            f.notes.push(format!("shard {i}: missing or damaged"));
        }
    }
    Ok(f)
}

/// Header, size and payload checksum of one shard file.
fn check(path: &Path) -> Result<(Set, usize), String> {
    let io = |e: std::io::Error| e.to_string();
    let mut f = File::open(path).map_err(io)?;
    let mut h = [0u8; HEADER];
    f.read_exact(&mut h).map_err(|_| "too short for a header")?;
    let (set, index, want) = Set::parse(&h)?;
    // Checked before anything is sized from the header.
    let len = f.metadata().map_err(io)?.len() - HEADER as u64;
    if len != set.shard_len() {
        return Err(format!("payload is {len} bytes, not {}", set.shard_len()));
    }
    let (mut sum, mut buf) = (Sum::new(), vec![0u8; BLOCK]);
    for n in blocks(len) {
        f.read_exact(&mut buf[..n]).map_err(io)?;
        sum.add(&buf[..n]);
    }
    if sum.finish() != want {
        return Err("damaged payload".into());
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
        return Err(format!(
            "only {have} good shards, {k} needed\n  {}",
            f.notes.join("\n  ")
        ));
    }
    let lost: Vec<usize> = (0..n).filter(|&i| f.good[i].is_none()).collect();
    // The header says which shard a file is; the name says where a rebuilt one
    // goes. When a good shard was renamed those can collide.
    for &i in &lost {
        let to = dir.join(shard_name(&f.stem, i));
        if let Some(held) = f.good.iter().position(|g| g.as_deref() == Some(&to)) {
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
    let temp: Vec<PathBuf> = lost
        .iter()
        .map(|&i| dir.join(format!("{}.tmp", shard_name(&f.stem, i))))
        .collect();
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
        let mut fresh = Vec::with_capacity(lost.len());
        for path in &temp {
            // Left by a recover that was interrupted; never anyone's data.
            let _ = fs::remove_file(path);
            let mut file = create_new(path)?;
            made.push(path.clone());
            at(path, file.write_all(&[0; HEADER]))?;
            fresh.push(file);
        }
        let mut whole = match out {
            Some(path) => {
                let file = create_new(path)?;
                made.push(path.to_path_buf());
                Some((file, path))
            }
            None => None,
        };
        let mut sums = vec![Sum::new(); lost.len()];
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
            at(path, file.write_all(&f.set.header(i, s.finish())))?;
            at(path, file.sync_all())?;
        }
        if let Some((file, path)) = whole {
            at(path, file.sync_all())?;
            drop(file);
            if sum_file(path)? != (f.set.file_len, f.set.file_sum) {
                return Err("the rebuilt file does not match its checksum".to_string());
            }
        }
        Ok(())
    })();
    if let Err(e) = done {
        for path in made {
            let _ = fs::remove_file(path);
        }
        return Err(e);
    }
    // Good bytes are on disk before a damaged shard is replaced.
    let mut failed = Vec::new();
    for (&i, path) in lost.iter().zip(&temp) {
        let to = dir.join(shard_name(&f.stem, i));
        if let Err(e) = fs::rename(path, &to) {
            failed.push(format!("{}: {e}", to.display()));
            let _ = fs::remove_file(path);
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
        "rebuilt {} of {n} shards {lost:?}{file}",
        lost.len()
    ))
}

/// Check every shard, and that parity agrees with data. `Ok(false)` when
/// something is missing or damaged.
pub fn verify(dir: &Path) -> Result<(bool, String), String> {
    let f = scan(dir)?;
    let (k, n) = (usize::from(f.set.k), f.set.n());
    if !f.notes.is_empty() {
        let good = f.good.iter().flatten().count();
        let fate = if good >= k {
            "recoverable"
        } else {
            "NOT recoverable"
        };
        return Ok((
            false,
            format!(
                "{good} of {n} shards good, {fate}\n  {}",
                f.notes.join("\n  ")
            ),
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
                "every checksum is right, but parity disagrees with data".into(),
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
    Ok((true, format!("all {n} shards good, parity consistent")))
}
