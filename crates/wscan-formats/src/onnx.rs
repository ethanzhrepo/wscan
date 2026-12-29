//! Streaming protobuf walk of an ONNX `ModelProto`.
//!
//! Tensor bytes are seeked over rather than read, so model size does not limit coverage.

use anyhow::{Context, Result};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use wscan_core::{Category, Finding, ScanOutcome, Severity};

const STANDARD_DOMAINS: &[&str] = &[
    "",
    "ai.onnx",
    "ai.onnx.ml",
    "ai.onnx.training",
    "ai.onnx.preview.training",
    "com.microsoft",
    // Built into ONNX Runtime; appear in models it has optimized
    "com.microsoft.nchwc",
    "com.microsoft.experimental",
    "com.microsoft.dml",
    "com.ms.internal.nhwc",
    "org.pytorch.aten",
];
const MAX_STRING: u64 = 1024 * 1024;
const MAX_DEPTH: u8 = 32;

#[derive(Clone, Copy)]
enum Msg {
    Model,
    Training,
    Graph,
    Function,
    Node,
    Attribute,
    SparseTensor,
    Tensor,
    OpSet,
    ExternalData,
}

impl Msg {
    /// Message type of a length-delimited field, or None if its content is irrelevant.
    fn child(self, field: u64) -> Option<Msg> {
        Some(match (self, field) {
            (Msg::Model, 7) => Msg::Graph,
            (Msg::Model, 8) => Msg::OpSet,
            (Msg::Model, 20) => Msg::Training,
            (Msg::Model, 25) => Msg::Function,
            (Msg::Training, 1 | 2) => Msg::Graph,
            (Msg::Graph, 1) => Msg::Node,
            (Msg::Graph, 5) => Msg::Tensor,
            (Msg::Graph, 15) => Msg::SparseTensor,
            (Msg::Function, 7) => Msg::Node,
            (Msg::Function, 9) => Msg::OpSet,
            (Msg::Node, 5) => Msg::Attribute,
            (Msg::Attribute, 5 | 10) => Msg::Tensor,
            (Msg::Attribute, 6 | 11) => Msg::Graph,
            (Msg::Attribute, 22 | 23) => Msg::SparseTensor,
            (Msg::SparseTensor, 1 | 2) => Msg::Tensor,
            (Msg::Tensor, 13) => Msg::ExternalData,
            _ => return None,
        })
    }

    fn wants_string(self, field: u64) -> bool {
        matches!(
            (self, field),
            (Msg::OpSet, 1) | (Msg::ExternalData, 1 | 2) | (Msg::Tensor, 8)
        )
    }
}

fn malformed(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

struct Walker<'a, R> {
    r: R,
    pos: u64,
    location: &'a str,
    domains: BTreeSet<String>,
    findings: Vec<Finding>,
}

impl<R: Read + Seek> Walker<'_, R> {
    fn varint(&mut self, end: u64) -> io::Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            if self.pos >= end {
                return Err(malformed("truncated varint"));
            }
            let mut b = [0u8; 1];
            self.r.read_exact(&mut b)?;
            self.pos += 1;
            v |= ((b[0] & 0x7f) as u64) << shift;
            if b[0] & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(malformed("varint too long"))
    }

    fn skip_to(&mut self, target: u64) -> io::Result<()> {
        self.r.seek_relative((target - self.pos) as i64)?;
        self.pos = target;
        Ok(())
    }

    fn walk(&mut self, msg: Msg, end: u64, depth: u8) -> io::Result<()> {
        if depth > MAX_DEPTH {
            return Err(malformed("messages nested too deeply"));
        }
        let mut strings: [String; 3] = Default::default(); // fields 1, 2, 8
        let mut external: Vec<(String, String)> = Vec::new();
        while self.pos < end {
            let tag = self.varint(end)?;
            let field = tag >> 3;
            let fixed = match tag & 7 {
                0 => {
                    self.varint(end)?;
                    continue;
                }
                1 => 8,
                5 => 4,
                2 => self.varint(end)?,
                _ => return Err(malformed("unsupported wire type")),
            };
            let stop = self
                .pos
                .checked_add(fixed)
                .filter(|s| *s <= end)
                .ok_or_else(|| malformed("field exceeds its container"))?;
            if tag & 7 != 2 {
                self.skip_to(stop)?;
            } else if msg.wants_string(field) {
                if fixed > MAX_STRING {
                    return Err(malformed("oversized string field"));
                }
                let mut b = vec![0u8; fixed as usize];
                self.r.read_exact(&mut b)?;
                self.pos = stop;
                let slot = match field {
                    1 => 0,
                    2 => 1,
                    _ => 2,
                };
                strings[slot] = String::from_utf8_lossy(&b).into_owned();
            } else if let Some(child) = msg.child(field) {
                if let (Msg::Tensor, Msg::ExternalData) = (msg, child) {
                    external.push(self.key_value(stop, depth + 1)?);
                } else {
                    self.walk(child, stop, depth + 1)?;
                }
            } else {
                self.skip_to(stop)?;
            }
        }
        match msg {
            Msg::OpSet => {
                let [domain, ..] = strings;
                if !STANDARD_DOMAINS.contains(&domain.as_str()) {
                    self.domains.insert(domain);
                }
            }
            Msg::Tensor => {
                for (k, v) in &external {
                    if k == "location" && escapes_model_dir(v) {
                        self.report_traversal(&strings[2], v);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn key_value(&mut self, end: u64, _depth: u8) -> io::Result<(String, String)> {
        let (mut k, mut v) = (String::new(), String::new());
        while self.pos < end {
            let tag = self.varint(end)?;
            match tag & 7 {
                0 => {
                    self.varint(end)?;
                }
                2 => {
                    let n = self.varint(end)?;
                    if n > MAX_STRING || n > end - self.pos {
                        return Err(malformed("oversized string field"));
                    }
                    let mut b = vec![0u8; n as usize];
                    self.r.read_exact(&mut b)?;
                    self.pos += n;
                    let s = String::from_utf8_lossy(&b).into_owned();
                    match tag >> 3 {
                        1 => k = s,
                        2 => v = s,
                        _ => {}
                    }
                }
                _ => return Err(malformed("unsupported wire type")),
            }
        }
        Ok((k, v))
    }

    fn report_traversal(&mut self, tensor: &str, target: &str) {
        self.findings.push(
            Finding::new(
                "WSCAN-ONNX-002",
                Severity::Critical,
                Category::FormatVulnerability,
                "ONNX external_data path traversal (arbitrary file read)",
                format!(
                    "Tensor '{}' external_data location '{}' escapes the model directory and can exfiltrate arbitrary local files.",
                    tensor, target
                ),
                self.location,
            )
            .with_zh(
                "ONNX external_data 路径穿越（任意本地文件读取漏洞）",
                format!(
                    "张量 '{}' 的 external_data 路径 '{}' 试图跳出模型目录，可能导致读取宿主机敏感文件。",
                    tensor, target
                ),
            )
            .with_evidence(format!("{} -> location={}", tensor, target)),
        );
    }
}

fn escapes_model_dir(v: &str) -> bool {
    v.split(['/', '\\']).any(|c| c == "..")
        || v.starts_with('/')
        || v.starts_with('\\')
        || v.starts_with('~')
        || v.contains(':')
}

pub fn scan_onnx_reader<R: Read + Seek>(mut r: R, location: &str) -> io::Result<ScanOutcome> {
    let size = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let mut w = Walker {
        r,
        pos: 0,
        location,
        domains: BTreeSet::new(),
        findings: Vec::new(),
    };
    let walked = w.walk(Msg::Model, size, 0);
    let mut out = ScanOutcome {
        findings: w.findings,
        ..Default::default()
    };
    for dom in &w.domains {
        out.findings.push(
            Finding::new(
                "WSCAN-ONNX-001",
                Severity::Medium,
                Category::SupplyChain,
                "ONNX model imports non-standard custom operator domain",
                format!("ONNX opset_import declares custom domain '{}', which may require loading untrusted native shared libraries.", dom),
                location,
            )
            .with_zh(
                "ONNX 模型引用了非标准自定义算子域",
                format!("ONNX opset_import 声明了自定义算子域 '{}'，可能需要加载未审计的原生动态库。", dom),
            )
            .with_evidence(dom.as_str()),
        );
    }
    if let Err(e) = walked {
        out.gap(
            location,
            format!("ONNX structure could not be parsed past offset 0x{:x} ({})", w.pos, e),
            format!("ONNX 结构在偏移 0x{:x} 之后无法解析（{}）", w.pos, e),
        );
    }
    Ok(out)
}

/// Scan an ONNX file for external_data path traversal and custom opset domains.
pub fn scan_onnx_file(path: &Path) -> Result<ScanOutcome> {
    let f = File::open(path).with_context(|| format!("Cannot open ONNX: {}", path.display()))?;
    Ok(scan_onnx_reader(BufReader::new(f), &path.display().to_string())?)
}

pub fn scan_onnx_bytes(data: &[u8], location: &str) -> Vec<Finding> {
    scan_onnx_reader(Cursor::new(data), location)
        .map(|o| o.findings)
        .unwrap_or_default()
}
