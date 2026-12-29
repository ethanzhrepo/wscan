use crate::detect::inspect_hidden_bytes;
use anyhow::{anyhow, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use wscan_core::{Category, Finding, ParseAborted, Severity};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_COUNT: u64 = 100_000;
const MAX_TENSOR_COUNT: u64 = 200_000;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024; // 16 MB
const MAX_ARRAY_LEN: u64 = 10_000_000;
const MAX_NDIMS: u32 = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    ArraySummary { elem_type: u32, len: u64, sample: Vec<String> },
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::Uint8(v) => Some(*v as u64),
            GgufValue::Uint16(v) => Some(*v as u64),
            GgufValue::Uint32(v) => Some(*v as u64),
            GgufValue::Uint64(v) => Some(*v),
            GgufValue::Int32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub byte_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub alignment: u64,
    pub header_end_offset: u64,
    pub tensor_data_offset: u64,
    pub expected_end_offset: u64,
    pub file_size: Option<u64>,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub chat_templates: BTreeMap<String, String>,
    pub suspicious_kv_keys: Vec<String>,
    /// Tensor types whose size is unknown, so the end of tensor data cannot be computed.
    #[serde(default)]
    pub unknown_tensor_types: Vec<u32>,
}

/// Returns (block_size_elements, type_size_bytes) for GGML quantization types.
pub fn ggml_type_layout(t: u32) -> Option<(u64, u64)> {
    match t {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        _ => None,
    }
}

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        _ => "UNKNOWN",
    }
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let a = if alignment == 0 { 32 } else { alignment };
    offset.div_ceil(a).saturating_mul(a)
}

fn read_gguf_string<R: Read>(reader: &mut R, max_len: u64) -> Result<String> {
    let len = reader.read_u64::<LittleEndian>()?;
    if len > max_len {
        return Err(anyhow!(
            "GGUF string length {} exceeds safety limit {}",
            len,
            max_len
        ));
    }
    let mut buf = vec![0u8; len as usize];
    reader.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_scalar<R: Read + Seek>(reader: &mut R, val_type: u32) -> Result<Option<String>> {
    match val_type {
        0 => { let _ = reader.read_u8()?; Ok(None) }
        1 => { let _ = reader.read_i8()?; Ok(None) }
        2 => { let _ = reader.read_u16::<LittleEndian>()?; Ok(None) }
        3 => { let _ = reader.read_i16::<LittleEndian>()?; Ok(None) }
        4 => { let _ = reader.read_u32::<LittleEndian>()?; Ok(None) }
        5 => { let _ = reader.read_i32::<LittleEndian>()?; Ok(None) }
        6 => { let _ = reader.read_f32::<LittleEndian>()?; Ok(None) }
        7 => { let _ = reader.read_u8()?; Ok(None) }
        8 => {
            let s = read_gguf_string(reader, MAX_STRING_LEN)?;
            Ok(Some(s))
        }
        10 => { let _ = reader.read_u64::<LittleEndian>()?; Ok(None) }
        11 => { let _ = reader.read_i64::<LittleEndian>()?; Ok(None) }
        12 => { let _ = reader.read_f64::<LittleEndian>()?; Ok(None) }
        _ => Err(anyhow!("Unknown GGUF scalar value type: {}", val_type)),
    }
}

fn read_gguf_value<R: Read + Seek>(
    reader: &mut R,
    val_type: u32,
    depth: u8,
) -> Result<GgufValue> {
    if depth > 4 {
        return Err(anyhow!("GGUF nested array depth exceeded safety limit"));
    }
    Ok(match val_type {
        0 => GgufValue::Uint8(reader.read_u8()?),
        1 => GgufValue::Int8(reader.read_i8()?),
        2 => GgufValue::Uint16(reader.read_u16::<LittleEndian>()?),
        3 => GgufValue::Int16(reader.read_i16::<LittleEndian>()?),
        4 => GgufValue::Uint32(reader.read_u32::<LittleEndian>()?),
        5 => GgufValue::Int32(reader.read_i32::<LittleEndian>()?),
        6 => GgufValue::Float32(reader.read_f32::<LittleEndian>()?),
        7 => GgufValue::Bool(reader.read_u8()? != 0),
        8 => GgufValue::String(read_gguf_string(reader, MAX_STRING_LEN)?),
        9 => {
            let elem_type = reader.read_u32::<LittleEndian>()?;
            let len = reader.read_u64::<LittleEndian>()?;
            if len > MAX_ARRAY_LEN {
                return Err(anyhow!(
                    "GGUF array length {} exceeds safety limit {}",
                    len,
                    MAX_ARRAY_LEN
                ));
            }
            // Fast-path seek for fixed-size scalar arrays
            let fixed_size: Option<u64> = match elem_type {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            let mut sample = Vec::new();
            if let Some(sz) = fixed_size {
                let skip_bytes = len
                    .checked_mul(sz)
                    .ok_or_else(|| anyhow!("GGUF array byte size integer overflow"))?;
                reader.seek(SeekFrom::Current(skip_bytes as i64))?;
            } else if elem_type == 9 {
                for _ in 0..len {
                    let _ = read_gguf_value(reader, 9, depth + 1)?;
                }
            } else {
                // String array (e.g. tokenizer.ggml.tokens): stream through safely, sample first few
                for i in 0..len {
                    if let Some(s) = skip_gguf_scalar(reader, elem_type)? {
                        if i < 5 {
                            sample.push(s);
                        }
                    }
                }
            }
            GgufValue::ArraySummary {
                elem_type,
                len,
                sample,
            }
        }
        10 => GgufValue::Uint64(reader.read_u64::<LittleEndian>()?),
        11 => GgufValue::Int64(reader.read_i64::<LittleEndian>()?),
        12 => GgufValue::Float64(reader.read_f64::<LittleEndian>()?),
        _ => return Err(anyhow!("Unknown GGUF metadata type: {}", val_type)),
    })
}

/// Parse a GGUF header from any `Read + Seek` stream (local file or in-memory HTTP Range slice).
pub fn parse_gguf_reader<R: Read + Seek>(
    reader: &mut R,
    total_file_size: Option<u64>,
    location: &str,
) -> Result<(GgufInfo, Vec<Finding>)> {
    let mut findings = Vec::new();
    reader.seek(SeekFrom::Start(0))?;

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).context("Failed to read GGUF magic")?;
    if &magic != GGUF_MAGIC {
        return Err(anyhow!("Invalid GGUF magic: {:?}", magic));
    }

    let version = reader.read_u32::<LittleEndian>()?;
    if !(1..=3).contains(&version) {
        findings.push(
            Finding::new(
                "WSCAN-GGUF-001",
                Severity::Medium,
                Category::FormatVulnerability,
                "Unsupported or malformed GGUF version",
                format!("GGUF header declares version {}, expected 1..=3.", version),
                location,
            )
            .with_zh(
                "不支持或畸形的 GGUF 版本号",
                format!("GGUF 头部声明版本为 {}，标准版本应为 1..=3。", version),
            )
            .with_offset(4),
        );
    }

    let tensor_count = reader.read_u64::<LittleEndian>()?;
    let kv_count = reader.read_u64::<LittleEndian>()?;

    if kv_count > MAX_KV_COUNT || tensor_count > MAX_TENSOR_COUNT {
        findings.push(
            Finding::new(
                "WSCAN-GGUF-002",
                Severity::Critical,
                Category::FormatVulnerability,
                "Abnormal GGUF header counts (possible parser DoS/overflow exploit)",
                format!(
                    "GGUF declares tensor_count={}, kv_count={}, exceeding safety bounds.",
                    tensor_count, kv_count
                ),
                location,
            )
            .with_zh(
                "GGUF 头部计数异常（疑似解析器溢出/拒绝服务攻击）",
                format!(
                    "GGUF 声明 tensor_count={}、kv_count={}，超出安全上限。",
                    tensor_count, kv_count
                ),
            )
            .with_offset(8),
        );
        return Err(ParseAborted {
            reason: format!(
                "Aborted GGUF parse due to excessive header counts (tensors={}, kv={})",
                tensor_count, kv_count
            ),
            findings,
        }
        .into());
    }

    let mut metadata = BTreeMap::new();
    let mut chat_templates = BTreeMap::new();
    let mut suspicious_kv_keys = Vec::new();

    for _ in 0..kv_count {
        let key_off = reader.stream_position()?;
        let key = read_gguf_string(reader, 64 * 1024)?;
        let val_type = reader.read_u32::<LittleEndian>()?;
        let val = read_gguf_value(reader, val_type, 0)
            .with_context(|| format!("Failed parsing GGUF KV key '{}' at offset 0x{:x}", key, key_off))?;

        let key_lower = key.to_ascii_lowercase();
        if let Some(s) = val.as_str() {
            if key_lower.contains("chat_template")
                || key_lower.contains("system_prompt")
                || key_lower.contains("system_message")
                || key_lower.ends_with(".template")
            {
                chat_templates.insert(key.clone(), s.to_string());
            } else if key_lower.contains("exec")
                || key_lower.contains("cmd")
                || key_lower.contains("shell")
                || key_lower.contains("script")
                || key_lower.contains("payload")
            {
                suspicious_kv_keys.push(key.clone());
                findings.push(
                    Finding::new(
                        "WSCAN-GGUF-003",
                        Severity::Medium,
                        Category::SupplyChain,
                        "Suspicious custom metadata key in GGUF header",
                        format!("GGUF contains unusual metadata key '{}' with string value.", key),
                        location,
                    )
                    .with_zh(
                        "GGUF 头部包含可疑自定义元数据键",
                        format!("GGUF 包含非常规元数据键 '{}'。", key),
                    )
                    .with_offset(key_off)
                    .with_evidence(s),
                );
            }
        }
        metadata.insert(key, val);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);

    if alignment == 0 || !alignment.is_power_of_two() || alignment > 1024 * 1024 {
        findings.push(
            Finding::new(
                "WSCAN-GGUF-004",
                Severity::High,
                Category::FormatVulnerability,
                "Invalid general.alignment in GGUF metadata",
                format!(
                    "general.alignment is {} (must be a reasonable power of two). Malformed alignment can trigger parser integer overflows.",
                    alignment
                ),
                location,
            )
            .with_zh(
                "GGUF 元数据 general.alignment 异常",
                format!("general.alignment 值为 {}（应为合法 2 的幂），畸形对齐可能触发解析器整数溢出。", alignment),
            ),
        );
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_gguf_string(reader, 4096)?;
        let n_dims = reader.read_u32::<LittleEndian>()?;
        if n_dims > MAX_NDIMS {
            findings.push(
                Finding::new(
                    "WSCAN-GGUF-005",
                    Severity::Critical,
                    Category::FormatVulnerability,
                    "Excessive tensor dimension count in GGUF",
                    format!("Tensor '{}' declares {} dimensions (max safe {}).", name, n_dims, MAX_NDIMS),
                    location,
                )
                .with_zh(
                    "GGUF 张量维度数异常",
                    format!("张量 '{}' 声明了 {} 维（安全上限 {}）。", name, n_dims, MAX_NDIMS),
                ),
            );
            return Err(ParseAborted {
                reason: format!("Excessive tensor dimensions: {}", n_dims),
                findings,
            }
            .into());
        }

        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut num_elems: u64 = 1;
        let mut overflow = false;
        for _ in 0..n_dims {
            let d = reader.read_u64::<LittleEndian>()?;
            dims.push(d);
            match num_elems.checked_mul(d) {
                Some(v) => num_elems = v,
                None => overflow = true,
            }
        }
        let ggml_type = reader.read_u32::<LittleEndian>()?;
        let offset = reader.read_u64::<LittleEndian>()?;

        if overflow {
            findings.push(
                Finding::new(
                    "WSCAN-GGUF-006",
                    Severity::Critical,
                    Category::FormatVulnerability,
                    "Integer overflow in GGUF tensor dimensions",
                    format!("Tensor '{}' dimensions {:?} overflow 64-bit element count.", name, dims),
                    location,
                )
                .with_zh(
                    "GGUF 张量维度整数溢出",
                    format!("张量 '{}' 维度 {:?} 导致 64 位元素数溢出。", name, dims),
                ),
            );
        }

        let byte_size = if let Some((block_elems, type_bytes)) = ggml_type_layout(ggml_type) {
            num_elems
                .div_ceil(block_elems)
                .saturating_mul(type_bytes)
        } else {
            0
        };

        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            byte_size,
        });
    }

    let header_end_offset = reader.stream_position()?;
    let tensor_data_offset = align_up(header_end_offset, alignment);

    // Check tensor offset ordering, overlaps, and expected file end
    let mut sorted_ranges: Vec<(u64, u64, &str)> = tensors
        .iter()
        .map(|t| (t.offset, t.offset.saturating_add(t.byte_size), t.name.as_str()))
        .collect();
    sorted_ranges.sort_by_key(|r| r.0);

    let mut max_rel_end: u64 = 0;
    let mut overlap_count = 0usize;
    for w in sorted_ranges.windows(2) {
        if w[0].1 > w[1].0 {
            overlap_count += 1;
        }
    }
    for r in &sorted_ranges {
        if r.1 > max_rel_end {
            max_rel_end = r.1;
        }
    }

    if overlap_count > 0 {
        findings.push(
            Finding::new(
                "WSCAN-GGUF-007",
                Severity::High,
                Category::FormatVulnerability,
                "Overlapping tensor data ranges in GGUF",
                format!(
                    "Detected {} overlapping tensor offset ranges in GGUF header (corrupted or crafted file).",
                    overlap_count
                ),
                location,
            )
            .with_zh(
                "GGUF 存在重叠的张量偏移区间",
                format!("检测到 {} 处张量数据区间重叠，可能为恶意构造或损坏文件。", overlap_count),
            ),
        );
    }

    let expected_end_offset = tensor_data_offset.saturating_add(align_up(max_rel_end, alignment));

    let mut unknown_tensor_types: Vec<u32> = tensors
        .iter()
        .map(|t| t.ggml_type)
        .filter(|t| ggml_type_layout(*t).is_none())
        .collect();
    unknown_tensor_types.sort_unstable();
    unknown_tensor_types.dedup();

    // Check file bounds & trailing hidden bytes if total_file_size is known
    if let Some(fsize) = total_file_size.filter(|_| unknown_tensor_types.is_empty()) {
        let raw_end = tensor_data_offset.saturating_add(max_rel_end);
        if raw_end > fsize {
            findings.push(
                Finding::new(
                    "WSCAN-GGUF-008",
                    Severity::High,
                    Category::FormatVulnerability,
                    "GGUF tensor offsets exceed actual file size",
                    format!(
                        "Tensors reference up to offset {} bytes, but file size is only {} bytes.",
                        raw_end, fsize
                    ),
                    location,
                )
                .with_zh(
                    "GGUF 张量偏移超出文件实际大小",
                    format!("张量声明结束位置为 {} 字节，但文件实际大小仅 {} 字节。", raw_end, fsize),
                ),
            );
        } else if fsize > expected_end_offset {
            let extra = fsize - expected_end_offset;
            if extra > alignment {
                findings.push(
                    Finding::new(
                        "WSCAN-GGUF-009",
                        Severity::High,
                        Category::BinaryPayload,
                        "Extra trailing data appended past final GGUF tensor",
                        format!(
                            "Found {} bytes appended after expected tensor end (0x{:x}..0x{:x}). Attackers can hide executables or encrypted payloads past the tensor boundary.",
                            extra, expected_end_offset, fsize
                        ),
                        location,
                    )
                    .with_zh(
                        "GGUF 最后一个张量后附加了额外尾部数据",
                        format!(
                            "在预期张量结束偏移之后发现 {} 字节多余数据（0x{:x}..0x{:x}），攻击者常在此隐藏可执行文件或加密载荷。",
                            extra, expected_end_offset, fsize
                        ),
                    )
                    .with_offset(expected_end_offset)
                    .with_remediation(
                        "Inspect or strip trailing data using `wscan sanitize` before loading.",
                        "加载前请检查尾部数据，或使用 `wscan sanitize` 截断清洗。",
                    ),
                );
            }
        }
    }

    let info = GgufInfo {
        version,
        tensor_count,
        kv_count,
        alignment,
        header_end_offset,
        tensor_data_offset,
        expected_end_offset,
        file_size: total_file_size,
        metadata,
        tensors,
        chat_templates,
        suspicious_kv_keys,
        unknown_tensor_types,
    };

    Ok((info, findings))
}

/// Parse a local GGUF file and also inspect any trailing bytes past the last tensor.
pub fn parse_gguf_file(path: &Path) -> Result<(GgufInfo, Vec<Finding>)> {
    let file = File::open(path).with_context(|| format!("Cannot open GGUF: {}", path.display()))?;
    let file_size = file.metadata()?.len();
    parse_gguf_stream(&mut BufReader::new(file), file_size, &path.display().to_string())
}

/// Parse a complete GGUF from any seekable source and inspect trailing bytes past the last tensor.
pub fn parse_gguf_stream<R: Read + Seek>(
    reader: &mut R,
    file_size: u64,
    loc: &str,
) -> Result<(GgufInfo, Vec<Finding>)> {
    let (info, mut findings) = parse_gguf_reader(reader, Some(file_size), loc)?;

    // Inspect actual trailing bytes beyond expected_end_offset
    if file_size > info.expected_end_offset && info.unknown_tensor_types.is_empty() {
        let extra = (file_size - info.expected_end_offset).min(256 * 1024) as usize;
        if extra > 0 {
            reader.seek(SeekFrom::Start(info.expected_end_offset))?;
            let mut tail = vec![0u8; extra];
            reader.read_exact(&mut tail)?;
            if let Some((sig_label, preview)) = inspect_hidden_bytes(&tail) {
                findings.push(
                    Finding::new(
                        "WSCAN-GGUF-010",
                        Severity::Critical,
                        Category::BinaryPayload,
                        "Hidden payload signature detected past GGUF tensor boundary",
                        format!(
                            "Detected '{}' appended after GGUF tensor data at offset 0x{:x}.",
                            sig_label, info.expected_end_offset
                        ),
                        loc,
                    )
                    .with_zh(
                        "在 GGUF 张量尾部检测到隐藏载荷特征",
                        format!(
                            "在张量数据结束后的偏移 0x{:x} 处检测到隐藏载荷：'{}'。",
                            info.expected_end_offset, sig_label
                        ),
                    )
                    .with_offset(info.expected_end_offset)
                    .with_evidence(preview)
                    .with_remediation(
                        "Do not trust this GGUF file. Quarantine it or sanitize with `wscan sanitize`.",
                        "切勿信任该 GGUF 文件，请立即隔离或使用 `wscan sanitize` 清洗。",
                    ),
                );
            }
        }
    }

    Ok((info, findings))
}

/// Parse a GGUF header from an in-memory buffer (e.g. from HTTP Range requests).
pub fn parse_gguf_bytes(
    header_bytes: &[u8],
    total_file_size: Option<u64>,
    location: &str,
) -> Result<(GgufInfo, Vec<Finding>)> {
    let mut cursor = Cursor::new(header_bytes);
    parse_gguf_reader(&mut cursor, total_file_size, location)
}

/// Sanitize a GGUF file by removing/replacing `tokenizer.chat_template` (and named variants)
/// and stripping any trailing payload beyond the aligned tensor data section.
/// Preserves all tensor weights byte-for-byte.
pub fn sanitize_gguf(
    input_path: &Path,
    output_path: &Path,
    replacement_template: Option<&str>,
) -> Result<SanitizeSummary> {
    let in_file = File::open(input_path)
        .with_context(|| format!("Failed to open input GGUF: {}", input_path.display()))?;
    let file_size = in_file.metadata()?.len();
    let mut reader = BufReader::new(in_file);

    // Parse header structure & capture raw KV entries so we can preserve every non-template KV exactly!
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(anyhow!("Input is not a valid GGUF file"));
    }
    let version = reader.read_u32::<LittleEndian>()?;
    let tensor_count = reader.read_u64::<LittleEndian>()?;
    let kv_count = reader.read_u64::<LittleEndian>()?;

    if kv_count > MAX_KV_COUNT || tensor_count > MAX_TENSOR_COUNT {
        return Err(anyhow!(
            "Refusing to sanitize: abnormal header counts (tensors={}, kv={})",
            tensor_count,
            kv_count
        ));
    }

    struct RawKv {
        key: String,
        raw_val_bytes: Vec<u8>,
    }

    let mut raw_kvs: Vec<RawKv> = Vec::with_capacity(kv_count as usize);
    let mut removed_keys = Vec::new();
    let mut replaced_template = false;
    let mut alignment: u64 = 32;

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut reader, 64 * 1024)?;
        let val_start = reader.stream_position()?;
        let val_type = reader.read_u32::<LittleEndian>()?;
        let val = read_gguf_value(&mut reader, val_type, 0)?;
        let val_end = reader.stream_position()?;

        if key == "general.alignment" {
            if let Some(a) = val.as_u64() {
                alignment = a;
            }
        }

        let key_lower = key.to_ascii_lowercase();
        let is_template_key = key_lower == "tokenizer.chat_template"
            || key_lower.starts_with("tokenizer.chat_template.")
            || key_lower.contains("system_prompt")
            || key_lower.contains("system_message");

        if is_template_key {
            if key == "tokenizer.chat_template" {
                if let Some(rep) = replacement_template {
                    let mut buf = Vec::new();
                    buf.write_u32::<LittleEndian>(8)?; // GGUF_TYPE_STRING
                    buf.write_u64::<LittleEndian>(rep.len() as u64)?;
                    buf.write_all(rep.as_bytes())?;
                    raw_kvs.push(RawKv {
                        key,
                        raw_val_bytes: buf,
                    });
                    replaced_template = true;
                    continue;
                }
            }
            removed_keys.push(key);
            continue;
        }

        // Re-read raw bytes for exact lossless preservation
        let len = (val_end - val_start) as usize;
        let mut raw_val_bytes = vec![0u8; len];
        reader.seek(SeekFrom::Start(val_start))?;
        reader.read_exact(&mut raw_val_bytes)?;
        raw_kvs.push(RawKv { key, raw_val_bytes });
    }

    if !replaced_template {
        if let Some(rep) = replacement_template {
            let mut buf = Vec::new();
            buf.write_u32::<LittleEndian>(8)?;
            buf.write_u64::<LittleEndian>(rep.len() as u64)?;
            buf.write_all(rep.as_bytes())?;
            raw_kvs.push(RawKv {
                key: "tokenizer.chat_template".to_string(),
                raw_val_bytes: buf,
            });
            replaced_template = true;
        }
    }

    // Capture raw tensor info block
    let tensor_info_start = reader.stream_position()?;
    let mut max_rel_end: u64 = 0;
    for _ in 0..tensor_count {
        let _name = read_gguf_string(&mut reader, 4096)?;
        let n_dims = reader.read_u32::<LittleEndian>()?;
        let mut num_elems: u64 = 1;
        for _ in 0..n_dims {
            let d = reader.read_u64::<LittleEndian>()?;
            num_elems = num_elems.saturating_mul(d);
        }
        let ggml_type = reader.read_u32::<LittleEndian>()?;
        let offset = reader.read_u64::<LittleEndian>()?;
        let byte_size = ggml_type_layout(ggml_type)
            .map(|(b, s)| num_elems.div_ceil(b).saturating_mul(s))
            .unwrap_or(0);
        max_rel_end = max_rel_end.max(offset.saturating_add(byte_size));
    }
    let tensor_info_end = reader.stream_position()?;
    let mut raw_tensor_info = vec![0u8; (tensor_info_end - tensor_info_start) as usize];
    reader.seek(SeekFrom::Start(tensor_info_start))?;
    reader.read_exact(&mut raw_tensor_info)?;

    let old_tensor_data_offset = align_up(tensor_info_end, alignment);
    let tensor_data_len = align_up(max_rel_end, alignment)
        .min(file_size.saturating_sub(old_tensor_data_offset));
    let stripped_trailing_bytes = file_size
        .saturating_sub(old_tensor_data_offset.saturating_add(tensor_data_len));

    // Write sanitized GGUF
    let out_file = File::create(output_path)
        .with_context(|| format!("Failed to create output GGUF: {}", output_path.display()))?;
    let mut writer = BufWriter::new(out_file);

    writer.write_all(GGUF_MAGIC)?;
    writer.write_u32::<LittleEndian>(version)?;
    writer.write_u64::<LittleEndian>(tensor_count)?;
    writer.write_u64::<LittleEndian>(raw_kvs.len() as u64)?;

    for kv in &raw_kvs {
        writer.write_u64::<LittleEndian>(kv.key.len() as u64)?;
        writer.write_all(kv.key.as_bytes())?;
        writer.write_all(&kv.raw_val_bytes)?;
    }
    writer.write_all(&raw_tensor_info)?;

    let new_header_end = writer.stream_position()?;
    let new_tensor_data_offset = align_up(new_header_end, alignment);
    let pad_len = (new_tensor_data_offset - new_header_end) as usize;
    if pad_len > 0 {
        writer.write_all(&vec![0u8; pad_len])?;
    }

    // Stream copy exact tensor bytes (no trailing payload copied!)
    reader.seek(SeekFrom::Start(old_tensor_data_offset))?;
    let mut remaining = tensor_data_len;
    let mut copy_buf = vec![0u8; 1024 * 1024];
    while remaining > 0 {
        let to_read = (remaining as usize).min(copy_buf.len());
        let n = reader.read(&mut copy_buf[..to_read])?;
        if n == 0 {
            break;
        }
        writer.write_all(&copy_buf[..n])?;
        remaining -= n as u64;
    }
    writer.flush()?;

    Ok(SanitizeSummary {
        removed_keys,
        replaced_template,
        stripped_trailing_bytes,
        preserved_tensor_bytes: tensor_data_len,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizeSummary {
    pub removed_keys: Vec<String>,
    pub replaced_template: bool,
    pub stripped_trailing_bytes: u64,
    pub preserved_tensor_bytes: u64,
}
