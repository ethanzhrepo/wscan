//! ZIP-based model archives: PyTorch `.pt/.pth/.bin`, Keras `.keras`, NumPy `.npz`.

use crate::detect::inspect_hidden_bytes;
use crate::pickle::{checksum_finding, scan_pickle_reader};
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use wscan_core::{Category, Finding, ScanOutcome, Severity};
use zip::ZipArchive;

const MAX_CENTRAL_DIRECTORY: u64 = 64 * 1024 * 1024;
const MAX_JSON: u64 = 64 * 1024 * 1024;

/// Scan a ZIP-based model archive (PyTorch .pt/.pth/.bin, Keras .keras, NumPy .npz).
pub fn scan_zip_model_archive(path: &Path) -> Result<ScanOutcome> {
    let file = File::open(path)
        .with_context(|| format!("Cannot open ZIP archive: {}", path.display()))?;
    let size = file.metadata()?.len();
    scan_zip_reader(BufReader::new(file), size, &path.display().to_string())
}

struct Directory {
    names: Vec<String>,
    /// Bytes after the end-of-central-directory record and its comment.
    trailing: Vec<u8>,
    well_formed: bool,
}

/// Walk the raw central directory. The `zip` crate collapses duplicate names and ignores
/// trailing data, and both are ways to show different content to different parsers.
fn read_directory<R: Read + Seek>(r: &mut R, start: u64) -> Result<Directory> {
    r.seek(SeekFrom::Start(start))?;
    let mut b = Vec::new();
    r.by_ref().take(MAX_CENTRAL_DIRECTORY).read_to_end(&mut b)?;
    let u16_at = |o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]) as usize);
    let u64_at = |o: usize| b.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap()));

    let mut names = Vec::new();
    let mut p = 0usize;
    let mut end = None;
    while let Some(sig) = b.get(p..p + 4) {
        let next = match sig {
            b"PK\x01\x02" => {
                let (Some(n), Some(x), Some(c)) = (u16_at(p + 28), u16_at(p + 30), u16_at(p + 32))
                else {
                    break;
                };
                let Some(name) = b.get(p + 46..p + 46 + n) else { break };
                names.push(String::from_utf8_lossy(name).into_owned());
                p + 46 + n + x + c
            }
            b"PK\x06\x06" => match u64_at(p + 4) {
                Some(len) if len < MAX_CENTRAL_DIRECTORY => p + 12 + len as usize,
                _ => break,
            },
            b"PK\x06\x07" => p + 20,
            b"PK\x05\x06" => {
                end = u16_at(p + 20).map(|c| p + 22 + c);
                break;
            }
            _ => break,
        };
        p = next;
    }
    Ok(Directory {
        names,
        trailing: end.and_then(|e| b.get(e..)).unwrap_or(&[]).to_vec(),
        well_formed: end.is_some(),
    })
}

enum Entry {
    Pickle,
    KerasConfig,
    Npy,
    /// Raw tensor bytes and format bookkeeping: never interpreted as code by loaders.
    Data,
    Unsupported,
    Other,
}

fn classify_entry(lower: &str) -> Entry {
    let base = lower.rsplit('/').next().unwrap_or(lower);
    let parent = lower.rsplit('/').nth(1).unwrap_or("");
    let ext = base.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
    if lower.ends_with('/')
        || matches!(parent, "data" | "constants" | "tensors" | "xl_model_weights")
            && base.bytes().all(|c| c.is_ascii_digit())
        || matches!(base, "version" | "byteorder" | ".format_version" | ".storage_alignment" | "serialization_id")
        || base == "model.weights.h5"
    {
        return Entry::Data;
    }
    if base == "config.json" {
        return Entry::KerasConfig;
    }
    match ext {
        "pkl" | "pickle" | "debug_pkl" | "pt" | "pth" | "bin" | "ckpt" | "joblib" | "sav" => Entry::Pickle,
        "npy" => Entry::Npy,
        "zip" | "gz" | "tar" | "7z" | "rar" | "xz" | "bz2" | "gguf" | "safetensors" | "h5"
        | "hdf5" | "onnx" | "pb" | "keras" | "npz" => Entry::Unsupported,
        _ => Entry::Other,
    }
}

pub fn scan_zip_reader<R: Read + Seek>(
    mut reader: R,
    file_size: u64,
    loc: &str,
) -> Result<ScanOutcome> {
    let mut out = ScanOutcome::default();

    let mut head = [0u8; 4];
    if reader.read_exact(&mut head).is_ok() && &head != b"PK\x03\x04" && &head != b"PK\x05\x06" {
        out.findings.push(
            Finding::new(
                "WSCAN-ZIP-001",
                Severity::High,
                Category::FileDisguise,
                "Polyglot / prepended data before ZIP header",
                "Archive has non-ZIP bytes prepended before the first PK header (possible polyglot file).",
                loc,
            )
            .with_zh(
                "ZIP 头部之前存在前置隐藏数据（疑似多态文件）",
                "归档文件在 PK 头之前包含非 ZIP 数据，疑似多态文件伪装。",
            ),
        );
    }
    reader.seek(SeekFrom::Start(0))?;

    let mut archive = ZipArchive::new(reader)
        .with_context(|| format!("Failed to parse ZIP archive: {}", loc))?;

    let names: Vec<String> = (0..archive.len())
        .map(|i| archive.name_for_index(i).unwrap_or_default().to_string())
        .collect();

    for (i, name) in names.iter().enumerate() {
        let entry_loc = format!("{}!{}", loc, name);
        let lower = name.to_ascii_lowercase().replace('\\', "/");
        inspect_entry_name(name, &lower, &entry_loc, &mut out);

        let kind = classify_entry(&lower);
        if matches!(kind, Entry::Data) {
            continue;
        }
        if matches!(kind, Entry::Unsupported) {
            out.gap(
                &entry_loc,
                "nested model or archive file is not inspected; extract and scan it separately",
                "压缩包内嵌套的模型或归档文件未检查，请解压后单独扫描",
            );
            continue;
        }

        // One unreadable entry must not hide the others, nor pass silently.
        let entry = match archive.by_index(i) {
            Ok(e) => e,
            Err(e) => {
                out.gap(
                    &entry_loc,
                    format!("archive entry cannot be read ({})", e),
                    format!("压缩包条目无法读取（{}）", e),
                );
                continue;
            }
        };
        let mut entry = BufReader::with_capacity(256 * 1024, entry);
        match kind {
            Entry::Pickle => out.merge(scan_pickle_reader(entry, &entry_loc).into_outcome()),
            Entry::Npy => out.merge(crate::other::scan_npy_reader(entry, &entry_loc)),
            Entry::KerasConfig => {
                let mut buf = Vec::new();
                match entry.by_ref().take(MAX_JSON).read_to_end(&mut buf) {
                    Ok(_) => {}
                    Err(e) if e.to_string().contains("Invalid checksum") => {
                        out.findings.push(checksum_finding(&entry_loc))
                    }
                    Err(e) => out.gap(
                        &entry_loc,
                        format!("archive entry cannot be read ({})", e),
                        format!("压缩包条目无法读取（{}）", e),
                    ),
                }
                out.merge(crate::other::scan_keras_config(&buf, &entry_loc));
            }
            _ => {
                let is_pickle = entry
                    .fill_buf()
                    .is_ok_and(|b| b.len() >= 2 && b[0] == 0x80 && b[1] <= 5);
                if is_pickle {
                    out.merge(scan_pickle_reader(entry, &entry_loc).into_outcome());
                }
            }
        }
    }

    let start = archive.central_directory_start();
    let mut reader = archive.into_inner();
    let dir = read_directory(&mut reader, start)?;
    inspect_directory(&dir, file_size, start, loc, &mut out);
    Ok(out)
}

fn inspect_directory(dir: &Directory, file_size: u64, start: u64, loc: &str, out: &mut ScanOutcome) {
    if !dir.well_formed {
        out.gap(
            loc,
            format!("ZIP central directory is malformed or too large (0x{:x}..0x{:x})", start, file_size),
            format!("ZIP 中央目录格式异常或过大（0x{:x}..0x{:x}）", start, file_size),
        );
    }
    let mut seen = HashSet::new();
    if let Some(dup) = dir.names.iter().find(|n| !seen.insert(n.to_ascii_lowercase())) {
        out.findings.push(
            Finding::new(
                "WSCAN-ZIP-006",
                Severity::Critical,
                Category::FormatVulnerability,
                "Duplicate entry names inside model archive",
                format!("'{}' appears more than once. Loaders disagree on which copy wins, so a scanner can be shown a harmless one.", dup),
                loc,
            )
            .with_zh(
                "模型压缩包内存在重名条目",
                format!("'{}' 出现了多次。不同加载器选用的副本不同，可借此让扫描器只看到无害的那一份。", dup),
            )
            .with_evidence(dup),
        );
    }
    if let Some((label, preview)) = inspect_hidden_bytes(&dir.trailing) {
        out.findings.push(
            Finding::new(
                "WSCAN-ZIP-004",
                Severity::Critical,
                Category::BinaryPayload,
                "Hidden payload appended after ZIP end-of-central-directory",
                format!("Detected '{}' after ZIP EOCD.", label),
                loc,
            )
            .with_zh(
                "ZIP 归档末尾隐藏了附加恶意载荷",
                format!("在 ZIP EOCD 之后检测到隐藏数据：'{}'。", label),
            )
            .with_evidence(preview),
        );
    }
}

fn inspect_entry_name(name: &str, lower: &str, entry_loc: &str, out: &mut ScanOutcome) {
    let traverses = lower.split('/').any(|c| c == "..");
    let drive = lower.as_bytes().get(1) == Some(&b':');
    if traverses || lower.starts_with('/') || drive {
        out.findings.push(
            Finding::new(
                "WSCAN-ZIP-002",
                Severity::Critical,
                Category::FormatVulnerability,
                "ZIP-Slip path traversal entry inside model archive",
                format!("Archive entry '{}' contains path traversal sequences.", name),
                entry_loc,
            )
            .with_zh(
                "模型压缩包内存在 ZIP-Slip 路径穿越条目",
                format!("压缩包条目 '{}' 包含目录穿越路径。", name),
            )
            .with_evidence(name),
        );
    }
    const EXECUTABLE: &[&str] = &[".exe", ".dll", ".so", ".dylib", ".sh", ".bat", ".ps1", ".scr", ".msi", ".vbs"];
    if EXECUTABLE.iter().any(|e| lower.ends_with(e)) {
        out.findings.push(
            Finding::new(
                "WSCAN-ZIP-003",
                Severity::Critical,
                Category::BinaryPayload,
                "Executable or script embedded inside model archive",
                format!("Unexpected executable/script '{}' found inside model ZIP.", name),
                entry_loc,
            )
            .with_zh(
                "模型压缩包内嵌入了可执行文件或脚本",
                format!("在模型归档中发现异常可执行文件/脚本 '{}'。", name),
            )
            .with_evidence(name),
        );
    }
}
