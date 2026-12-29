//! Format dispatch shared by every source. Works on any seekable reader, so remote files get the
//! same checks as local ones.

use anyhow::Result;
use serde_json::json;
use std::io::{BufReader, Read, Seek, SeekFrom};
use wscan_analyzers::code::{analyze_config_file, analyze_python_code};
use wscan_analyzers::semantic::{semantic_audit_text, LlmAuditConfig};
use wscan_analyzers::template::analyze_template;
use wscan_core::{ParseAborted, ScanOptions, ScanOutcome, ScanReport};
use wscan_formats::detect::{detect_from_header, is_inert_asset, DetectedFormat, HEADER_LEN};
use wscan_formats::gguf::parse_gguf_stream;
use wscan_formats::other::{
    scan_hdf5_reader, scan_npy_reader, scan_onnx_reader, scan_saved_model_reader,
};
use wscan_formats::pickle::{
    probe_pickle, scan_compressed_reader, scan_pickle_reader, scan_zip_reader,
};
use wscan_formats::safetensors::parse_safetensors_stream;

const MAX_TEXT: u64 = 64 * 1024 * 1024;
/// Formats that must be read end to end are only fetched remotely up to this size.
const MAX_REMOTE_FULL_READ: u64 = 64 * 1024 * 1024;

pub struct Item<'a> {
    pub name: &'a str,
    pub loc: &'a str,
    pub size: u64,
    pub remote: bool,
    pub opts: &'a ScanOptions,
    pub llm: Option<&'a LlmAuditConfig>,
}

impl Item<'_> {
    /// Rule-based and, if enabled, LLM audit of one template-like text.
    pub fn audit_template(&self, text: &str, loc: &str, out: &mut ScanOutcome) {
        out.findings.extend(analyze_template(
            text,
            loc,
            self.opts.baseline_template.as_deref(),
            &self.opts.custom_rules,
        ));
        self.audit_llm(text, loc, out);
    }

    pub fn audit_llm(&self, text: &str, loc: &str, out: &mut ScanOutcome) {
        let Some(cfg) = self.llm else { return };
        match semantic_audit_text(cfg, text, loc) {
            Ok(o) => out.merge(o),
            Err(e) => out.gap(
                loc,
                format!("requested LLM audit did not run ({:#})", e),
                format!("已要求的 LLM 审计未能执行（{:#}）", e),
            ),
        }
    }
}

/// Scan one file and record the result. Returns the format if it was parsed successfully.
pub fn scan_item<R: Read + Seek>(raw: R, item: &Item, report: &mut ScanReport) -> Option<DetectedFormat> {
    report.add_file(item.loc);
    let mut out = ScanOutcome::default();
    let mut reader = BufReader::with_capacity(64 * 1024, raw);
    let result = inspect(&mut reader, item, &mut out, report);
    if let Err(err) = &result {
        if let Some(aborted) = err.downcast_ref::<ParseAborted>() {
            out.findings.extend(aborted.findings.iter().cloned());
        }
        out.gap(
            item.loc,
            format!("file could not be parsed ({:#})", err),
            format!("文件无法解析（{:#}）", err),
        );
    }
    report.absorb(out);
    result.ok()
}

fn read_text<R: Read>(r: &mut R, item: &Item, out: &mut ScanOutcome) -> Result<String> {
    let mut buf = Vec::new();
    r.take(MAX_TEXT).read_to_end(&mut buf)?;
    if item.size > MAX_TEXT {
        out.gap(
            item.loc,
            "text file is larger than 64 MB; only the beginning was scanned",
            "文本文件超过 64 MB，仅扫描了开头部分",
        );
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn inspect<R: Read + Seek>(
    r: &mut BufReader<R>,
    item: &Item,
    out: &mut ScanOutcome,
    report: &mut ScanReport,
) -> Result<DetectedFormat> {
    let loc = item.loc;
    let mut header = Vec::with_capacity(HEADER_LEN);
    r.by_ref().take(HEADER_LEN as u64).read_to_end(&mut header)?;
    r.seek(SeekFrom::Start(0))?;
    let (fmt, disguise) = detect_from_header(item.name, &header, loc);
    out.findings.extend(disguise);
    if header.is_empty() {
        return Ok(fmt); // an empty file has nothing to load
    }

    let full_read = matches!(
        fmt,
        DetectedFormat::Hdf5 | DetectedFormat::SavedModel | DetectedFormat::Compressed
    );
    if item.remote && full_read && item.size > MAX_REMOTE_FULL_READ {
        out.gap(
            loc,
            format!("{} files must be read completely; download it and scan locally", fmt.as_str()),
            format!("{} 需要完整读取才能检查，请下载后在本地扫描", fmt.as_str()),
        );
        return Ok(fmt);
    }

    match fmt {
        DetectedFormat::Gguf => {
            let (info, findings) = parse_gguf_stream(r, item.size, loc)?;
            out.findings.extend(findings);
            report.metadata.insert(format!("gguf:{}:version", item.name), json!(info.version));
            report.metadata.insert(format!("gguf:{}:tensors", item.name), json!(info.tensor_count));
            if !info.unknown_tensor_types.is_empty() {
                out.gap(
                    loc,
                    format!("unknown GGUF tensor types {:?}; bounds and trailing data were not checked", info.unknown_tensor_types),
                    format!("存在未知的 GGUF 张量类型 {:?}，未检查越界与尾部数据", info.unknown_tensor_types),
                );
            }
            for (key, tpl) in &info.chat_templates {
                item.audit_template(tpl, &format!("{}#{}", loc, key), out);
            }
        }
        DetectedFormat::Safetensors => {
            let (info, findings) = parse_safetensors_stream(r, item.size, loc)?;
            out.findings.extend(findings);
            report
                .metadata
                .insert(format!("safetensors:{}:tensors", item.name), json!(info.tensors.len()));
            for (k, v) in &info.metadata {
                let key = k.to_ascii_lowercase();
                if ["template", "prompt", "system"].iter().any(|w| key.contains(w)) {
                    item.audit_template(v, &format!("{}#__metadata__.{}", loc, k), out);
                }
            }
        }
        DetectedFormat::ZipArchive => out.merge(scan_zip_reader(&mut *r, item.size, loc)?),
        DetectedFormat::RawPickle => out.merge(scan_pickle_reader(&mut *r, loc).into_outcome()),
        DetectedFormat::Compressed => out.merge(scan_compressed_reader(&mut *r, loc)),
        DetectedFormat::Numpy => out.merge(scan_npy_reader(&mut *r, loc)),
        DetectedFormat::Hdf5 => out.findings.extend(scan_hdf5_reader(&mut *r, loc)?),
        DetectedFormat::Onnx => out.merge(scan_onnx_reader(&mut *r, loc)?),
        DetectedFormat::SavedModel => out.findings.extend(scan_saved_model_reader(&mut *r, loc)?),
        DetectedFormat::PythonScript => {
            let code = read_text(r, item, out)?;
            out.findings
                .extend(analyze_python_code(&code, loc, &item.opts.custom_rules));
        }
        DetectedFormat::ConfigOrText => inspect_text(r, item, out)?,
        DetectedFormat::LfsPointer => out.gap(
            loc,
            "this is a Git LFS pointer; the real file was never downloaded",
            "这只是 Git LFS 指针，真实文件尚未下载",
        ),
        DetectedFormat::Unsupported => out.gap(
            loc,
            "no parser for this container or model format",
            "暂不支持解析这种容器或模型格式",
        ),
        DetectedFormat::Executable => {} // reported by detect_from_header
        DetectedFormat::Unknown => inspect_unknown(r, item, &header, out)?,
    }
    // Pickle loaders ignore the file's apparent format, so a mismatched file gets a second look.
    let disguised = out.findings.iter().any(|f| f.rule_id == "WSCAN-DISGUISE-004");
    if disguised {
        r.seek(SeekFrom::Start(0))?;
        if probe_pickle(&mut *r) {
            r.seek(SeekFrom::Start(0))?;
            out.merge(scan_pickle_reader(&mut *r, loc).into_outcome());
        }
    }
    Ok(fmt)
}

fn inspect_text<R: Read + Seek>(r: &mut BufReader<R>, item: &Item, out: &mut ScanOutcome) -> Result<()> {
    if probe_pickle(&mut *r) {
        r.seek(SeekFrom::Start(0))?;
        out.merge(scan_pickle_reader(&mut *r, item.loc).into_outcome());
        return Ok(());
    }
    r.seek(SeekFrom::Start(0))?;
    let text = read_text(r, item, out)?;
    out.findings.extend(analyze_config_file(
        item.name,
        &text,
        item.loc,
        item.opts.baseline_template.as_deref(),
        &item.opts.custom_rules,
    ));

    let name = item.name.to_ascii_lowercase();
    if name.ends_with(".json") {
        match serde_json::from_str::<serde_json::Value>(&text) {
            Ok(v) => {
                if let Some(t) = v.get("chat_template") {
                    let t = t.as_str().map_or_else(|| t.to_string(), str::to_string);
                    item.audit_llm(&t, &format!("{}#chat_template", item.loc), out);
                }
            }
            Err(e) => {
                out.gap(
                    item.loc,
                    format!("invalid JSON, settings could not be checked ({})", e),
                    format!("JSON 无效，无法检查其中的配置（{}）", e),
                );
                // Whatever a lenient parser would read from it is still worth a look.
                item.audit_template(&text, item.loc, out);
            }
        }
    } else if name.starts_with("modelfile") || name.ends_with(".jinja") || name.ends_with(".jinja2") || name.ends_with(".j2") {
        item.audit_llm(&text, item.loc, out);
    }
    Ok(())
}

/// A file whose name says nothing: accept plain text and media, look for hidden pickles, and admit
/// ignorance about everything else.
fn inspect_unknown<R: Read + Seek>(
    r: &mut BufReader<R>,
    item: &Item,
    header: &[u8],
    out: &mut ScanOutcome,
) -> Result<()> {
    if probe_pickle(&mut *r) {
        r.seek(SeekFrom::Start(0))?;
        out.merge(scan_pickle_reader(&mut *r, item.loc).into_outcome());
        return Ok(());
    }
    let name = item.name.to_ascii_lowercase();
    let ext = name.rsplit_once('.').map_or("", |(_, e)| e);
    // The header may cut a multi-byte character in half, so only its valid prefix must be text.
    let is_text = !header.contains(&0)
        && match std::str::from_utf8(header) {
            Ok(_) => true,
            Err(e) => e.error_len().is_none(),
        };
    if !is_text && !is_inert_asset(&name, ext) {
        out.gap(
            item.loc,
            "unrecognized binary file",
            "无法识别的二进制文件",
        );
    }
    Ok(())
}

