use crate::detect::inspect_hidden_bytes;
use anyhow::{anyhow, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use wscan_core::{Category, Finding, Severity};

const MAX_SAFE_HEADER_LEN: u64 = 100 * 1024 * 1024; // 100 MB

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetensorsInfo {
    pub header_len: u64,
    pub data_offset: u64,
    pub expected_end_offset: u64,
    pub file_size: Option<u64>,
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<SafetensorEntry>,
}

pub fn parse_safetensors_header_bytes(
    header_json: &[u8],
    header_len: u64,
    file_size: Option<u64>,
    location: &str,
) -> Result<(SafetensorsInfo, Vec<Finding>)> {
    let mut findings = Vec::new();
    let root: serde_json::Value = serde_json::from_slice(header_json)
        .context("Failed to parse Safetensors JSON header")?;

    let obj = root
        .as_object()
        .ok_or_else(|| anyhow!("Safetensors header is not a JSON object"))?;

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut max_end: u64 = 0;

    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (mk, mv) in m {
                    let s = match mv {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    metadata.insert(mk.clone(), s);
                }
            }
            continue;
        }

        let dtype = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .unwrap_or("UNKNOWN")
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|n| n.as_u64()).collect())
            .unwrap_or_default();
        let offsets = v.get("data_offsets").and_then(|x| x.as_array());
        if let Some(off_arr) = offsets {
            if off_arr.len() == 2 {
                let start = off_arr[0].as_u64().unwrap_or(0);
                let end = off_arr[1].as_u64().unwrap_or(0);
                if end < start {
                    findings.push(
                        Finding::new(
                            "WSCAN-ST-002",
                            Severity::High,
                            Category::FormatVulnerability,
                            "Inverted data_offsets in Safetensors header",
                            format!("Tensor '{}' has start={} > end={}.", k, start, end),
                            location,
                        )
                        .with_zh(
                            "Safetensors 头部张量偏移倒置",
                            format!("张量 '{}' 的起始偏移 {} 大于结束偏移 {}。", k, start, end),
                        ),
                    );
                }
                max_end = max_end.max(end);
                tensors.push(SafetensorEntry {
                    name: k.clone(),
                    dtype,
                    shape,
                    start,
                    end,
                });
            }
        }
    }

    // Check overlapping ranges
    let mut ranges: Vec<(u64, u64)> = tensors.iter().map(|t| (t.start, t.end)).collect();
    ranges.sort_by_key(|r| r.0);
    let mut overlaps = 0usize;
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            overlaps += 1;
        }
    }
    if overlaps > 0 {
        findings.push(
            Finding::new(
                "WSCAN-ST-003",
                Severity::High,
                Category::FormatVulnerability,
                "Overlapping tensor offsets in Safetensors",
                format!("Detected {} overlapping tensor byte ranges.", overlaps),
                location,
            )
            .with_zh(
                "Safetensors 存在重叠的张量偏移",
                format!("检测到 {} 处张量字节区间重叠。", overlaps),
            ),
        );
    }

    let data_offset = 8u64.saturating_add(header_len);
    let expected_end_offset = data_offset.saturating_add(max_end);

    if let Some(fsize) = file_size {
        if expected_end_offset > fsize {
            findings.push(
                Finding::new(
                    "WSCAN-ST-004",
                    Severity::High,
                    Category::FormatVulnerability,
                    "Safetensors tensor offsets exceed file size",
                    format!(
                        "Expected end offset {} exceeds actual file size {}.",
                        expected_end_offset, fsize
                    ),
                    location,
                )
                .with_zh(
                    "Safetensors 张量偏移超出文件大小",
                    format!("声明的张量结束偏移 {} 超出文件实际大小 {}。", expected_end_offset, fsize),
                ),
            );
        } else if fsize > expected_end_offset {
            let extra = fsize - expected_end_offset;
            findings.push(
                Finding::new(
                    "WSCAN-ST-005",
                    Severity::High,
                    Category::BinaryPayload,
                    "Trailing bytes appended past Safetensors tensor data",
                    format!(
                        "Found {} extra bytes after final tensor offset 0x{:x}.",
                        extra, expected_end_offset
                    ),
                    location,
                )
                .with_zh(
                    "Safetensors 张量数据末尾存在附加数据",
                    format!("在最后一个张量偏移 0x{:x} 后发现 {} 字节多余数据。", expected_end_offset, extra),
                )
                .with_offset(expected_end_offset),
            );
        }
    }

    Ok((
        SafetensorsInfo {
            header_len,
            data_offset,
            expected_end_offset,
            file_size,
            metadata,
            tensors,
        },
        findings,
    ))
}

pub fn parse_safetensors_file(path: &Path) -> Result<(SafetensorsInfo, Vec<Finding>)> {
    let file = File::open(path)
        .with_context(|| format!("Cannot open Safetensors file: {}", path.display()))?;
    let file_size = file.metadata()?.len();
    parse_safetensors_stream(&mut BufReader::new(file), file_size, &path.display().to_string())
}

/// Parse a complete Safetensors file from any seekable source.
pub fn parse_safetensors_stream<R: Read + Seek>(
    reader: &mut R,
    file_size: u64,
    loc: &str,
) -> Result<(SafetensorsInfo, Vec<Finding>)> {

    let header_len = reader.read_u64::<LittleEndian>()?;
    if header_len > MAX_SAFE_HEADER_LEN || header_len > file_size.saturating_sub(8) {
        let mut findings = vec![Finding::new(
            "WSCAN-ST-001",
            Severity::Critical,
            Category::FormatVulnerability,
            "Abnormal Safetensors header length (DoS / malformed)",
            format!(
                "Header length {} bytes exceeds safety limit or file size ({}).",
                header_len, file_size
            ),
            loc,
        )
        .with_zh(
            "Safetensors 头部长度异常（疑似 DoS / 畸形构造）",
            format!("头部声明长度 {} 字节超出安全上限或文件大小（{}）。", header_len, file_size),
        )
        .with_offset(0)];
        return Ok((
            SafetensorsInfo {
                header_len,
                data_offset: 8,
                expected_end_offset: 8,
                file_size: Some(file_size),
                metadata: BTreeMap::new(),
                tensors: Vec::new(),
            },
            std::mem::take(&mut findings),
        ));
    }

    let mut header_buf = vec![0u8; header_len as usize];
    reader.read_exact(&mut header_buf)?;
    let (info, mut findings) =
        parse_safetensors_header_bytes(&header_buf, header_len, Some(file_size), loc)?;

    if file_size > info.expected_end_offset {
        let extra = (file_size - info.expected_end_offset).min(256 * 1024) as usize;
        if extra > 0 {
            reader.seek(SeekFrom::Start(info.expected_end_offset))?;
            let mut tail = vec![0u8; extra];
            reader.read_exact(&mut tail)?;
            if let Some((label, preview)) = inspect_hidden_bytes(&tail) {
                findings.push(
                    Finding::new(
                        "WSCAN-ST-006",
                        Severity::Critical,
                        Category::BinaryPayload,
                        "Hidden payload detected past Safetensors tensor boundary",
                        format!("Detected '{}' after Safetensors tensor data.", label),
                        loc,
                    )
                    .with_zh(
                        "Safetensors 尾部检测到隐藏载荷",
                        format!("在 Safetensors 张量数据之后检测到隐藏载荷：'{}'。", label),
                    )
                    .with_offset(info.expected_end_offset)
                    .with_evidence(preview),
                );
            }
        }
    }

    Ok((info, findings))
}
