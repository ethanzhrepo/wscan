use std::fs::File;
use std::io::Read;
use std::path::Path;
use wscan_core::{Category, Finding, Severity};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedFormat {
    Gguf,
    Safetensors,
    ZipArchive,     // PyTorch .pt/.pth/.bin, .keras, .npz
    RawPickle,      // Raw .pkl / legacy .pt
    Numpy,          // .npy
    Hdf5,           // .h5 / .hdf5
    Onnx,           // .onnx
    SavedModel,     // saved_model.pb
    PythonScript,   // .py
    ConfigOrText,   // .json, .jinja, Modelfile, .yaml, .toml, .txt
    Executable,     // PE / ELF / Mach-O
    Compressed,     // gzip / zlib stream (e.g. joblib.dump(compress=3))
    Unsupported,    // recognised container or model format without a parser
    LfsPointer,     // Git LFS placeholder: the real file was never downloaded
    Unknown,
}

impl DetectedFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            DetectedFormat::Gguf => "GGUF",
            DetectedFormat::Safetensors => "Safetensors",
            DetectedFormat::ZipArchive => "ZIP Archive (PyTorch/Keras/NPZ)",
            DetectedFormat::RawPickle => "Python Pickle",
            DetectedFormat::Numpy => "NumPy (.npy)",
            DetectedFormat::Hdf5 => "HDF5 (.h5)",
            DetectedFormat::Onnx => "ONNX",
            DetectedFormat::SavedModel => "TensorFlow SavedModel",
            DetectedFormat::PythonScript => "Python Script",
            DetectedFormat::ConfigOrText => "Config / Template / Text",
            DetectedFormat::Executable => "Native Executable",
            DetectedFormat::Compressed => "Compressed stream (gzip/zlib)",
            DetectedFormat::Unsupported => "Unsupported container or model format",
            DetectedFormat::LfsPointer => "Git LFS pointer",
            DetectedFormat::Unknown => "Unknown",
        }
    }
}

pub fn detect_magic(header: &[u8]) -> Option<DetectedFormat> {
    if header.len() >= 4 && &header[0..4] == b"GGUF" {
        return Some(DetectedFormat::Gguf);
    }
    if header.len() >= 4 && (&header[0..4] == b"PK\x03\x04" || &header[0..4] == b"PK\x05\x06") {
        return Some(DetectedFormat::ZipArchive);
    }
    if header.len() >= 6 && &header[0..6] == b"\x93NUMPY" {
        return Some(DetectedFormat::Numpy);
    }
    if header.len() >= 8 && &header[0..8] == b"\x89HDF\r\n\x1a\n" {
        return Some(DetectedFormat::Hdf5);
    }
    // Native executables: PE (MZ), ELF (\x7fELF), Mach-O
    if header.len() >= 4 {
        if &header[0..4] == b"\x7fELF"
            || &header[0..4] == b"\xfe\xed\xfa\xce"
            || &header[0..4] == b"\xfe\xed\xfa\xcf"
            || &header[0..4] == b"\xce\xfa\xed\xfe"
            || &header[0..4] == b"\xcf\xfa\xed\xfe"
            || &header[0..4] == b"\xca\xfe\xba\xbe"
        {
            return Some(DetectedFormat::Executable);
        }
        if &header[0..2] == b"MZ" && header.len() >= 64 {
            // Check plausible PE header offset
            let pe_off = u32::from_le_bytes([header[60], header[61], header[62], header[63]]) as usize;
            if pe_off >= 0x40 && pe_off < 0x1000 {
                return Some(DetectedFormat::Executable);
            }
        }
    }
    // PROTO opcode: Python accepts any protocol number up to 5 here
    if header.len() >= 2 && header[0] == 0x80 && header[1] <= 5 {
        return Some(DetectedFormat::RawPickle);
    }
    // Safetensors: 8-byte little-endian JSON header length followed by '{'
    if header.len() >= 9 {
        let len = u64::from_le_bytes(header[0..8].try_into().unwrap());
        if len >= 2 && len <= 100 * 1024 * 1024 && header[8] == b'{' {
            return Some(DetectedFormat::Safetensors);
        }
    }
    if header.starts_with(b"version https://git-lfs") {
        return Some(DetectedFormat::LfsPointer);
    }
    const CONTAINERS: &[&[u8]] = &[
        b"BZh",
        b"\xfd7zXZ\x00",
        b"\x5d\x00\x00",
        b"\x04\x22\x4d\x18",
        b"\x28\xb5\x2f\xfd",
        b"7z\xbc\xaf\x27\x1c",
        b"Rar!\x1a\x07",
    ];
    if CONTAINERS.iter().any(|m| header.starts_with(m)) || header.get(257..262) == Some(b"ustar") {
        return Some(DetectedFormat::Unsupported);
    }
    if header.starts_with(b"\x1f\x8b") {
        return Some(DetectedFormat::Compressed);
    }
    // zlib: CMF 0x78 plus a valid check value; printable second bytes ("x^2 ...") are text
    if header.len() >= 3
        && header[0] == 0x78
        && u16::from_be_bytes([header[0], header[1]]) % 31 == 0
        && !header.iter().all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
    {
        return Some(DetectedFormat::Compressed);
    }
    None
}

/// Extensions that Python loaders open with pickle.
pub fn is_pickle_extension(ext: &str) -> bool {
    matches!(
        ext,
        "pt" | "pth" | "bin" | "ckpt" | "pkl" | "pickle" | "joblib" | "sav" | "dill" | "pdparams" | "pdopt"
    )
}

/// Files that carry data for humans or tokenizers and are never deserialized as code.
pub fn is_inert_asset(fname: &str, ext: &str) -> bool {
    matches!(
        ext,
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "ico" | "svg" | "pdf" | "mp4" | "webm"
            | "mov" | "mp3" | "wav" | "flac" | "ogg" | "ttf" | "otf" | "woff" | "woff2" | "model"
            | "spm" | "tiktoken" | "vocab" | "parquet" | "arrow" | "index" | "onnx_data"
    ) || fname == ".ds_store"
        || fname.contains(".onnx_data")
        || fname.contains(".onnx.data")
        || fname.contains(".data-0")
}

/// Number of leading bytes `detect_from_header` can make use of.
pub const HEADER_LEN: usize = 512;

pub fn detect_format(path: &Path) -> (DetectedFormat, Vec<Finding>) {
    let mut header = Vec::with_capacity(HEADER_LEN);
    let _ = File::open(path)
        .and_then(|f| f.take(HEADER_LEN as u64).read_to_end(&mut header));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    detect_from_header(fname, &header, &path.display().to_string())
}

/// Decide the format from the leading bytes, falling back to the file name.
pub fn detect_from_header(fname: &str, header: &[u8], loc: &str) -> (DetectedFormat, Vec<Finding>) {
    let mut findings = Vec::new();
    let fname = fname.to_ascii_lowercase();
    let ext = fname.rsplit_once('.').map(|(_, e)| e).unwrap_or("").to_string();
    let magic_fmt = detect_magic(header);

    if matches!(ext.as_str(), "exe" | "dll" | "so" | "dylib" | "bat" | "cmd" | "ps1" | "scr" | "msi" | "vbs") {
        findings.push(
            Finding::new(
                "WSCAN-EXE-001",
                Severity::High,
                Category::BinaryPayload,
                "Executable or script shipped alongside model files",
                format!("'{}' is a native executable or script; model weights do not need one.", fname),
                loc,
            )
            .with_zh(
                "模型文件中夹带可执行程序或脚本",
                format!("'{}' 是可执行程序或脚本，模型权重本身不需要这类文件。", fname),
            )
            .with_evidence(&fname),
        );
    }

    // Check for disguised files (extension claims safe format, magic says otherwise)
    if let Some(actual) = magic_fmt {
        if actual == DetectedFormat::Executable
            && !matches!(ext.as_str(), "exe" | "dll" | "so" | "dylib" | "elf")
        {
            findings.push(
                Finding::new(
                    "WSCAN-DISGUISE-001",
                    Severity::Critical,
                    Category::FileDisguise,
                    "Native executable disguised as model/data file",
                    format!(
                        "File '{}' has native executable magic bytes ({}) despite its extension.",
                        fname,
                        actual.as_str()
                    ),
                    loc,
                )
                .with_zh(
                    "原生可执行文件伪装成模型/数据文件",
                    format!(
                        "文件 '{}' 的文件头为原生可执行程序（{}），与其扩展名不符。",
                        fname,
                        actual.as_str()
                    ),
                )
                .with_remediation(
                    "Do not execute or load this file; treat the repository as malicious.",
                    "切勿执行或加载此文件，应将该模型仓库视为恶意来源。",
                ),
            );
        }

        if ext == "safetensors" && actual != DetectedFormat::Safetensors {
            findings.push(
                Finding::new(
                    "WSCAN-DISGUISE-002",
                    Severity::Critical,
                    Category::FileDisguise,
                    "File disguised with .safetensors extension",
                    format!(
                        "File '{}' uses .safetensors extension, but magic bytes identify it as {}. Attackers often rename Pickle/ZIP files to .safetensors to bypass trust checks.",
                        fname,
                        actual.as_str()
                    ),
                    loc,
                )
                .with_zh(
                    "文件伪装为 .safetensors 扩展名",
                    format!(
                        "文件 '{}' 扩展名为 .safetensors，但真实文件头为 {}。攻击者常将恶意 Pickle/ZIP 改名为 .safetensors 以绕过安全信任。",
                        fname,
                        actual.as_str()
                    ),
                )
                .with_remediation(
                    "Reject disguised files immediately and inspect with the true format parser.",
                    "立即拒绝该伪装文件，切勿将其交给可能回退到 Pickle 加载的框架。",
                ),
            );
        }

        if ext == "gguf" && actual != DetectedFormat::Gguf {
            findings.push(
                Finding::new(
                    "WSCAN-DISGUISE-003",
                    Severity::High,
                    Category::FileDisguise,
                    "File disguised with .gguf extension",
                    format!(
                        "File '{}' has .gguf extension, but magic bytes identify it as {}.",
                        fname,
                        actual.as_str()
                    ),
                    loc,
                )
                .with_zh(
                    "文件伪装为 .gguf 扩展名",
                    format!(
                        "文件 '{}' 扩展名为 .gguf，但实际文件头为 {}。",
                        fname,
                        actual.as_str()
                    ),
                ),
            );
        }

        // A `.pkl` that opens as another format can be a polyglot: pickle.load ignores that format.
        if is_pickle_extension(&ext)
            && matches!(
                actual,
                DetectedFormat::Gguf
                    | DetectedFormat::Safetensors
                    | DetectedFormat::Numpy
                    | DetectedFormat::Hdf5
            )
        {
            findings.push(
                Finding::new(
                    "WSCAN-DISGUISE-004",
                    Severity::Medium,
                    Category::FileDisguise,
                    "File content does not match its pickle-style extension",
                    format!(
                        "'{}' looks like {}, but loaders open this extension with pickle.",
                        fname,
                        actual.as_str()
                    ),
                    loc,
                )
                .with_zh(
                    "文件内容与 pickle 类扩展名不符",
                    format!("'{}' 的内容像是 {}，但加载器会用 pickle 打开这种扩展名。", fname, actual.as_str()),
                ),
            );
        }

        return (actual, findings);
    }

    // Fallback by filename / extension
    let by_ext = if fname == "modelfile" || fname.starts_with("modelfile.") {
        DetectedFormat::ConfigOrText
    } else if fname == "saved_model.pb" {
        DetectedFormat::SavedModel
    } else {
        match ext.as_str() {
            "gguf" => DetectedFormat::Gguf,
            "safetensors" => DetectedFormat::Safetensors,
            e if is_pickle_extension(e) => DetectedFormat::RawPickle,
            "npy" => DetectedFormat::Numpy,
            "npz" | "keras" | "zip" => DetectedFormat::ZipArchive,
            "h5" | "hdf5" => DetectedFormat::Hdf5,
            "onnx" => DetectedFormat::Onnx,
            "pb" => DetectedFormat::SavedModel,
            "py" => DetectedFormat::PythonScript,
            "json" | "jinja" | "jinja2" | "j2" | "yaml" | "yml" | "toml" | "txt" | "md" => {
                DetectedFormat::ConfigOrText
            }
            "tflite" | "msgpack" | "ot" | "mlmodel" | "engine" | "trt" | "pdmodel" | "pdiparams"
            | "caffemodel" | "params" | "nemo" | "tar" | "tgz" | "t7" | "mar" | "rknn" | "ggml"
            | "llamafile" | "7z" | "rar" => DetectedFormat::Unsupported,
            _ => DetectedFormat::Unknown,
        }
    };

    (by_ext, findings)
}

/// Inspect a byte slice (e.g. trailing bytes after tensors) for known binary signatures or high entropy.
pub fn inspect_hidden_bytes(data: &[u8]) -> Option<(String, String)> {
    if data.is_empty() {
        return None;
    }
    // Trim leading null padding bytes (alignment padding is benign)
    let trimmed = match data.iter().position(|&b| b != 0) {
        Some(pos) => &data[pos..],
        None => return None,
    };
    if trimmed.is_empty() {
        return None;
    }

    // Look for embedded magic signatures anywhere in the non-zero trailing buffer
    let signatures: &[(&[u8], &str)] = &[
        (b"MZ\x90\x00", "Windows PE Executable (MZ)"),
        (b"\x7fELF", "Linux ELF Executable"),
        (b"\xcf\xfa\xed\xfe", "macOS Mach-O 64-bit Executable"),
        (b"\xfe\xed\xfa\xcf", "macOS Mach-O 64-bit BE Executable"),
        (b"PK\x03\x04", "Embedded ZIP Archive"),
        (b"#!/", "Embedded Shell/Script (#!/)"),
        (b"powershell", "Embedded PowerShell Command"),
        (b"import os", "Embedded Python Script"),
        (b"http://", "Embedded HTTP URL"),
        (b"https://", "Embedded HTTPS URL"),
    ];

    for (sig, label) in signatures {
        if let Some(pos) = find_subslice(trimmed, sig) {
            let preview_end = (pos + 80).min(trimmed.len());
            let preview = String::from_utf8_lossy(&trimmed[pos..preview_end]).to_string();
            return Some((label.to_string(), preview));
        }
    }

    // Check Shannon entropy for hidden encrypted/compressed payloads
    if trimmed.len() >= 64 {
        let ent = shannon_entropy(trimmed);
        if ent > 7.2 {
            return Some((
                format!("High-entropy trailing payload (entropy={:.2} bits/byte, {} non-zero bytes)", ent, trimmed.len()),
                hex::encode(&trimmed[..trimmed.len().min(32)]),
            ));
        }
    }

    // Any substantial non-zero trailing data (> 32 bytes) is suspicious
    if trimmed.len() > 32 {
        let preview = String::from_utf8_lossy(&trimmed[..trimmed.len().min(96)]).to_string();
        return Some((
            format!("Unexpected non-zero trailing data ({} bytes)", trimmed.len()),
            preview,
        ));
    }

    None
}

pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

pub fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut entropy = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}
