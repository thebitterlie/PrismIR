// SPDX-License-Identifier: GPL-3.0-or-later
//! `.psoc` crash-safe pipeline cache (`ARCHITECTURE.md` §9.3).
//!
//! ```text
//! header (64 bytes, little-endian)
//!   0  "PSOC"            4  format version u16     6  header size u16 (= 64)
//!   8  PrismIR version (16 bytes, NUL-padded)      24 driver UUID (16 bytes)
//!   40 vendor id u32     44 subgroup size u32      48 device id u32
//!   52 reserved (8 zero bytes)                     60 CRC-32 of bytes 0..60
//! record (append-only log, 8-byte aligned)
//!   0  "RCD1"            4  kind u32               8  key (SHA-256, 32 bytes)
//!   40 payload length u64                          48 payload SHA-256 (32 bytes)
//!   80 CRC-32 of bytes 0..80                       84 payload, zero padding to 8
//! ```
//!
//! * **Writes are append-only** and `fsync`ed; a record counts only if both
//!   its CRC and its payload hash verify, so a crash mid-write leaves a torn
//!   tail that the next open truncates. New files are created through a
//!   temporary file and an atomic rename.
//! * **Every read is re-verified**: a payload whose SHA-256 no longer matches
//!   is reported as [`Lookup::Corrupt`] and dropped from the index — the caller
//!   recompiles; nothing panics.
//! * **Stale stores** (different PrismIR version or device) and files with a
//!   damaged header are moved aside (`*.stale` / `*.corrupt`) and replaced by
//!   an empty store.
//! * Single writer per file; concurrent readers in other processes may see a
//!   prefix of the log, which is always self-consistent.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::hash::{crc32, sha256};
use crate::key::{CacheKey, DeviceCaps};

/// Header magic.
pub const MAGIC: [u8; 4] = *b"PSOC";
/// Record magic.
pub const RECORD_MAGIC: [u8; 4] = *b"RCD1";
/// Format version.
pub const FORMAT_VERSION: u16 = 1;
/// Header size in bytes.
pub const HEADER_SIZE: usize = 64;
/// Record header size in bytes.
pub const RECORD_HEADER: usize = 84;
/// Largest payload accepted (64 MiB).
pub const MAX_PAYLOAD: u64 = 64 << 20;
/// Largest file scanned (1 GiB).
pub const MAX_FILE: u64 = 1 << 30;

/// What a record holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordKind {
    /// SPIR-V module.
    Spirv,
    /// DXBC container with DXIL.
    Dxil,
    /// Driver pipeline blob.
    DriverBlob,
    /// Deletion marker.
    Tombstone,
}

impl RecordKind {
    const fn code(self) -> u32 {
        match self {
            Self::Spirv => 1,
            Self::Dxil => 2,
            Self::DriverBlob => 3,
            Self::Tombstone => 0xFFFF,
        }
    }

    const fn from_code(c: u32) -> Option<Self> {
        match c {
            1 => Some(Self::Spirv),
            2 => Some(Self::Dxil),
            3 => Some(Self::DriverBlob),
            0xFFFF => Some(Self::Tombstone),
            _ => None,
        }
    }
}

/// Who may use a store: entries are only valid for one PrismIR version and device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreIdentity {
    /// PrismIR version (at most 16 bytes are stored).
    pub prism_version: String,
    /// Device.
    pub device: DeviceCaps,
}

/// Decoded header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// Format version.
    pub version: u16,
    /// PrismIR version string.
    pub prism_version: String,
    /// Driver UUID.
    pub driver_uuid: [u8; 16],
    /// Vendor id.
    pub vendor_id: u32,
    /// Subgroup size.
    pub subgroup_size: u32,
    /// Device id.
    pub device_id: u32,
}

/// An index entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Key.
    pub key: CacheKey,
    /// Payload kind.
    pub kind: RecordKind,
    /// Byte offset of the payload.
    pub offset: u64,
    /// Payload length.
    pub len: u64,
    /// Payload SHA-256.
    pub sha: [u8; 32],
}

/// Why an existing file was replaced on open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResetReason {
    /// Magic, CRC or size of the header is wrong.
    BadHeader(String),
    /// Unknown format version.
    FormatVersion(u16),
    /// Written by another PrismIR version.
    PrismVersion(String),
    /// Written for another device or driver.
    Device,
}

/// What [`PsocStore::open`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenReport {
    /// A new file was created.
    pub created: bool,
    /// Live entries after replaying the log.
    pub entries: usize,
    /// Valid records replayed (including superseded ones and tombstones).
    pub records: usize,
    /// Records skipped because their payload hash or kind was invalid.
    pub skipped_corrupt: usize,
    /// Bytes of torn tail removed.
    pub truncated_tail: u64,
    /// Why an existing file was replaced, if it was.
    pub reset: Option<ResetReason>,
    /// Where the replaced file was moved.
    pub moved_aside: Option<PathBuf>,
}

/// Result of a lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Verified payload.
    Hit(RecordKind, Vec<u8>),
    /// No entry.
    Miss,
    /// The entry failed verification and was dropped; recompile.
    Corrupt,
}

/// One scanned record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScannedRecord {
    /// Byte offset of the record.
    pub at: u64,
    /// Key.
    pub key: CacheKey,
    /// Kind (`None` for an unknown kind code).
    pub kind: Option<RecordKind>,
    /// Payload length.
    pub len: u64,
    /// Payload hash verified.
    pub payload_ok: bool,
}

/// Full scan of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scan {
    /// Header, or why it is invalid.
    pub header: Result<Header, ResetReason>,
    /// Records with a valid header CRC, in file order.
    pub records: Vec<ScannedRecord>,
    /// End of the last valid record.
    pub valid_end: u64,
    /// File length.
    pub file_len: u64,
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    b.get(at..at + 2)
        .map_or(0, |s| u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8).map_or(0, |s| {
        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn arr<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    let mut out = [0u8; N];
    if let Some(s) = b.get(at..at + N) {
        out.copy_from_slice(s);
    }
    out
}

fn encode_header(id: &StoreIdentity) -> [u8; HEADER_SIZE] {
    let mut h = [0u8; HEADER_SIZE];
    h[0..4].copy_from_slice(&MAGIC);
    h[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    h[6..8].copy_from_slice(&u16::try_from(HEADER_SIZE).unwrap_or(64).to_le_bytes());
    let v = id.prism_version.as_bytes();
    let n = v.len().min(16);
    h[8..8 + n].copy_from_slice(&v[..n]);
    h[24..40].copy_from_slice(&id.device.driver_uuid);
    h[40..44].copy_from_slice(&id.device.vendor_id.to_le_bytes());
    h[44..48].copy_from_slice(&id.device.subgroup_size.to_le_bytes());
    h[48..52].copy_from_slice(&id.device.device_id.to_le_bytes());
    let crc = crc32(&h[..60]);
    h[60..64].copy_from_slice(&crc.to_le_bytes());
    h
}

fn decode_header(b: &[u8]) -> Result<Header, ResetReason> {
    let bad = |m: &str| ResetReason::BadHeader(m.to_owned());
    if b.len() < HEADER_SIZE {
        return Err(bad("file shorter than the header"));
    }
    if b[0..4] != MAGIC {
        return Err(bad("bad magic"));
    }
    if crc32(&b[..60]) != u32_at(b, 60) {
        return Err(bad("header CRC mismatch"));
    }
    let version = u16_at(b, 4);
    if version != FORMAT_VERSION {
        return Err(ResetReason::FormatVersion(version));
    }
    if usize::from(u16_at(b, 6)) != HEADER_SIZE {
        return Err(bad("unexpected header size"));
    }
    let ver_bytes = &b[8..24];
    let end = ver_bytes.iter().position(|&c| c == 0).unwrap_or(16);
    Ok(Header {
        version,
        prism_version: String::from_utf8_lossy(&ver_bytes[..end]).into_owned(),
        driver_uuid: arr(b, 24),
        vendor_id: u32_at(b, 40),
        subgroup_size: u32_at(b, 44),
        device_id: u32_at(b, 48),
    })
}

fn align8(x: u64) -> u64 {
    x.div_ceil(8) * 8
}

/// Scans a whole file image (never panics; every length is bounds-checked).
#[must_use]
pub fn scan(bytes: &[u8]) -> Scan {
    let file_len = bytes.len() as u64;
    let header = decode_header(bytes);
    let mut records = Vec::new();
    let mut at = HEADER_SIZE as u64;
    let mut valid_end = if header.is_ok() { at } else { 0 };
    if header.is_ok() {
        while at < file_len {
            let Ok(o) = usize::try_from(at) else { break };
            let Some(h) = bytes.get(o..o + RECORD_HEADER) else {
                break;
            };
            if h[0..4] != RECORD_MAGIC || crc32(&h[..80]) != u32_at(h, 80) {
                break;
            }
            let len = u64_at(h, 40);
            let Some(payload_end) = (at + RECORD_HEADER as u64).checked_add(len) else {
                break;
            };
            if len > MAX_PAYLOAD || payload_end > file_len {
                break;
            }
            let payload =
                &bytes[o + RECORD_HEADER..o + RECORD_HEADER + usize::try_from(len).unwrap_or(0)];
            let expected: [u8; 32] = arr(h, 48);
            records.push(ScannedRecord {
                at,
                key: CacheKey(arr(h, 8)),
                kind: RecordKind::from_code(u32_at(h, 4)),
                len,
                payload_ok: sha256(payload) == expected,
            });
            at = align8(payload_end).min(file_len.max(payload_end));
            valid_end = at;
        }
    }
    Scan {
        header,
        records,
        valid_end,
        file_len,
    }
}

/// Reads and scans a file without modifying it (`prism cache inspect`).
///
/// # Errors
/// I/O errors and files larger than [`MAX_FILE`].
pub fn inspect(path: &Path) -> io::Result<Scan> {
    let len = fs::metadata(path)?.len();
    if len > MAX_FILE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{len} bytes exceeds the {MAX_FILE}-byte scan limit"),
        ));
    }
    Ok(scan(&fs::read(path)?))
}

/// An open `.psoc` store.
#[derive(Debug)]
pub struct PsocStore {
    path: PathBuf,
    file: File,
    index: BTreeMap<CacheKey, Entry>,
    end: u64,
}

fn move_aside(path: &Path, suffix: &str) -> io::Result<PathBuf> {
    for n in 0..1000 {
        let mut target = path.as_os_str().to_owned();
        target.push(format!(
            ".{suffix}{}",
            if n == 0 {
                String::new()
            } else {
                format!(".{n}")
            }
        ));
        let target = PathBuf::from(target);
        if !target.exists() {
            fs::rename(path, &target)?;
            return Ok(target);
        }
    }
    Err(io::Error::other("too many moved-aside cache files"))
}

fn create_fresh(path: &Path, id: &StoreIdentity) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&encode_header(id))?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

impl PsocStore {
    /// Opens (or creates) the store at `path` for `id`.
    ///
    /// # Errors
    /// I/O errors only; every kind of corruption is repaired and reported in the [`OpenReport`].
    pub fn open(path: &Path, id: &StoreIdentity) -> io::Result<(Self, OpenReport)> {
        let mut report = OpenReport::default();
        if !path.exists() {
            create_fresh(path, id)?;
            report.created = true;
        }
        let mut s = inspect(path).unwrap_or_else(|_| scan(&[]));
        let reset = match &s.header {
            Err(r) => Some(r.clone()),
            Ok(h) => {
                let short: String = id.prism_version.chars().take(16).collect();
                if h.prism_version != short {
                    Some(ResetReason::PrismVersion(h.prism_version.clone()))
                } else if h.driver_uuid != id.device.driver_uuid
                    || h.vendor_id != id.device.vendor_id
                    || h.subgroup_size != id.device.subgroup_size
                    || h.device_id != id.device.device_id
                {
                    Some(ResetReason::Device)
                } else {
                    None
                }
            }
        };
        if let Some(r) = reset {
            let suffix = if matches!(r, ResetReason::BadHeader(_) | ResetReason::FormatVersion(_)) {
                "corrupt"
            } else {
                "stale"
            };
            report.moved_aside = Some(move_aside(path, suffix)?);
            report.reset = Some(r);
            create_fresh(path, id)?;
            report.created = true;
            s = inspect(path)?;
        }
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        if s.valid_end < s.file_len {
            file.set_len(s.valid_end)?;
            file.sync_all()?;
            report.truncated_tail = s.file_len - s.valid_end;
        }
        let mut index = BTreeMap::new();
        for r in &s.records {
            match (r.kind, r.payload_ok) {
                (Some(RecordKind::Tombstone), true) => {
                    index.remove(&r.key);
                    report.records += 1;
                }
                (Some(kind), true) => {
                    let payload_at = r.at + RECORD_HEADER as u64;
                    let sha = Self::read_sha(&file, r.at)?;
                    index.insert(
                        r.key,
                        Entry {
                            key: r.key,
                            kind,
                            offset: payload_at,
                            len: r.len,
                            sha,
                        },
                    );
                    report.records += 1;
                }
                _ => report.skipped_corrupt += 1,
            }
        }
        report.entries = index.len();
        Ok((
            Self {
                path: path.to_owned(),
                file,
                index,
                end: s.valid_end,
            },
            report,
        ))
    }

    fn read_sha(mut file: &File, record_at: u64) -> io::Result<[u8; 32]> {
        let mut sha = [0u8; 32];
        file.seek(SeekFrom::Start(record_at + 48))?;
        file.read_exact(&mut sha)?;
        Ok(sha)
    }

    /// Path of the store.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Live entries in key order.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.index.values()
    }

    /// Number of live entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// `true` if the store has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// `true` if `key` has a (not yet verified) entry.
    #[must_use]
    pub fn contains(&self, key: &CacheKey) -> bool {
        self.index.contains_key(key)
    }

    /// Looks up and re-verifies an entry.
    ///
    /// # Errors
    /// I/O errors only.
    pub fn get(&mut self, key: &CacheKey) -> io::Result<Lookup> {
        let Some(e) = self.index.get(key).copied() else {
            return Ok(Lookup::Miss);
        };
        let mut buf =
            vec![0u8; usize::try_from(e.len).map_err(|_| io::Error::other("entry too large"))?];
        self.file.seek(SeekFrom::Start(e.offset))?;
        if self.file.read_exact(&mut buf).is_err() || sha256(&buf) != e.sha {
            self.index.remove(key);
            return Ok(Lookup::Corrupt);
        }
        Ok(Lookup::Hit(e.kind, buf))
    }

    fn append(&mut self, key: &CacheKey, kind: RecordKind, payload: &[u8]) -> io::Result<u64> {
        let len = payload.len() as u64;
        if len > MAX_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "payload exceeds the record size limit",
            ));
        }
        let sha = sha256(payload);
        let mut rec = Vec::with_capacity(RECORD_HEADER + payload.len() + 8);
        rec.extend_from_slice(&RECORD_MAGIC);
        rec.extend_from_slice(&kind.code().to_le_bytes());
        rec.extend_from_slice(&key.0);
        rec.extend_from_slice(&len.to_le_bytes());
        rec.extend_from_slice(&sha);
        let crc = crc32(&rec);
        rec.extend_from_slice(&crc.to_le_bytes());
        rec.extend_from_slice(payload);
        while rec.len() % 8 != 0 {
            rec.push(0);
        }
        let at = self.end;
        self.file.seek(SeekFrom::Start(at))?;
        self.file.write_all(&rec)?;
        self.file.sync_data()?;
        self.end = at + rec.len() as u64;
        Ok(at)
    }

    /// Stores `payload` under `key` (last writer wins).
    ///
    /// # Errors
    /// I/O errors and oversized payloads.
    pub fn put(&mut self, key: &CacheKey, kind: RecordKind, payload: &[u8]) -> io::Result<()> {
        let at = self.append(key, kind, payload)?;
        self.index.insert(
            *key,
            Entry {
                key: *key,
                kind,
                offset: at + RECORD_HEADER as u64,
                len: payload.len() as u64,
                sha: sha256(payload),
            },
        );
        Ok(())
    }

    /// Deletes `key` by appending a tombstone.
    ///
    /// # Errors
    /// I/O errors.
    pub fn remove(&mut self, key: &CacheKey) -> io::Result<()> {
        if self.index.remove(key).is_some() {
            self.append(key, RecordKind::Tombstone, &[])?;
        }
        Ok(())
    }

    /// Rewrites the file with only the live entries (temporary file + atomic rename).
    ///
    /// Consumes the store so its handle is closed before the rename (required on Windows).
    ///
    /// # Errors
    /// I/O errors; on error the original file is untouched.
    pub fn compact(mut self, id: &StoreIdentity) -> io::Result<Self> {
        let mut tmp = self.path.as_os_str().to_owned();
        tmp.push(".compact");
        let tmp = PathBuf::from(tmp);
        let keys: Vec<CacheKey> = self.index.keys().copied().collect();
        let mut live = Vec::new();
        for k in keys {
            if let Lookup::Hit(kind, data) = self.get(&k)? {
                live.push((k, kind, data));
            }
        }
        if tmp.exists() {
            fs::remove_file(&tmp)?;
        }
        let (mut fresh, _) = Self::open(&tmp, id)?;
        for (k, kind, data) in &live {
            fresh.put(k, *kind, data)?;
        }
        drop(fresh);
        let path = self.path.clone();
        drop(self);
        fs::rename(&tmp, &path)?;
        Ok(Self::open(&path, id)?.0)
    }
}
