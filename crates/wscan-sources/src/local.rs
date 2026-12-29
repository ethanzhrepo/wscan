use crate::content::{scan_item, Item};
use anyhow::Result;
use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;
use wscan_analyzers::semantic::LlmAuditConfig;
use wscan_analyzers::weights::{analyze_gguf_weights, analyze_safetensors_weights};
use wscan_core::{ScanOptions, ScanReport};
use wscan_formats::detect::DetectedFormat;

pub fn build_llm_cfg(opts: &ScanOptions) -> Option<LlmAuditConfig> {
    if !opts.llm_audit {
        return None;
    }
    let api_base = opts
        .llm_api_base
        .clone()
        .or_else(|| std::env::var("WSCAN_LLM_API_BASE").ok())
        .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
        .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
    let api_key = opts
        .llm_api_key
        .clone()
        .or_else(|| std::env::var("WSCAN_LLM_API_KEY").ok())
        .or_else(|| std::env::var("OPENAI_API_KEY").ok())
        .unwrap_or_default();
    let model = opts
        .llm_model
        .clone()
        .or_else(|| std::env::var("WSCAN_LLM_MODEL").ok())
        .unwrap_or_else(|| "gpt-4o-mini".to_string());

    Some(LlmAuditConfig {
        api_base,
        api_key,
        model,
    })
}

pub fn scan_local_path(path: &Path, opts: &ScanOptions) -> Result<ScanReport> {
    if !path.exists() {
        anyhow::bail!("Path does not exist: {}", path.display());
    }

    let mut report = ScanReport::new(path.display().to_string());
    let llm_cfg = build_llm_cfg(opts);
    let files = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        collect_files(path, &mut report)
    };
    for file in &files {
        scan_local_file(file, opts, llm_cfg.as_ref(), &mut report);
    }
    report.finalize();
    Ok(report)
}

/// List the files under `root`, resolving symlinks to files. Hugging Face caches consist of
/// symlinks (`snapshots/<rev>/model.bin` → `blobs/<hash>`), and only the link has a usable name.
fn collect_files(root: &Path, report: &mut ScanReport) -> Vec<PathBuf> {
    let real_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut files = Vec::new();
    let mut linked: HashSet<PathBuf> = HashSet::new();
    let mut seen_links = HashSet::new();

    let walk = WalkDir::new(root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || e.file_name() != ".git");
    for entry in walk {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                let at = e.path().unwrap_or(root).display().to_string();
                report.add_unscanned(at, format!("cannot be read ({})", e), format!("无法读取（{}）", e));
                continue;
            }
        };
        let path = entry.path();
        if entry.depth() > 0 && entry.path_is_symlink() {
            match path.canonicalize() {
                Ok(target) if target.is_file() => {
                    // Several snapshots may link the same blob under the same name.
                    if seen_links.insert((target.clone(), entry.file_name().to_os_string())) {
                        files.push(path.to_path_buf());
                    }
                    linked.insert(target);
                }
                Ok(target) if target.starts_with(&real_root) => {}
                Ok(target) => report.add_unscanned(
                    path.display().to_string(),
                    format!("symlink leaves the scanned directory ({})", target.display()),
                    format!("符号链接指向扫描目录之外（{}）", target.display()),
                ),
                Err(e) => report.add_unscanned(
                    path.display().to_string(),
                    format!("broken symlink ({})", e),
                    format!("符号链接已失效（{}）", e),
                ),
            }
        } else if entry.file_type().is_file() {
            files.push(path.to_path_buf());
        }
    }
    // Skip blobs already covered through a named link.
    files.retain(|f| {
        f.is_symlink() || !f.canonicalize().is_ok_and(|real| linked.contains(&real))
    });
    files
}

fn scan_local_file(
    path: &Path,
    opts: &ScanOptions,
    llm: Option<&LlmAuditConfig>,
    report: &mut ScanReport,
) {
    let loc = path.display().to_string();
    let opened = File::open(path).and_then(|f| Ok((f.metadata()?.len(), f)));
    let (size, file) = match opened {
        Ok(v) => v,
        Err(e) => {
            report.add_unscanned(loc, format!("cannot be opened ({})", e), format!("无法打开（{}）", e));
            return;
        }
    };
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let item = Item { name: &name, loc: &loc, size, remote: false, opts, llm };
    let fmt = scan_item(file, &item, report);

    if !opts.check_weights {
        return;
    }
    let (kind, weights) = match fmt {
        Some(DetectedFormat::Gguf) => ("gguf", analyze_gguf_weights(path)),
        Some(DetectedFormat::Safetensors) => ("safetensors", analyze_safetensors_weights(path)),
        _ => return,
    };
    match weights {
        Ok(wa) => {
            report.metadata.insert(
                format!("{}:{}:tensor_blake3", kind, name),
                serde_json::json!(wa.tensor_only_blake3),
            );
            report.extend_findings(wa.findings);
        }
        Err(e) => report.add_unscanned(
            loc.as_str(),
            format!("weights could not be analyzed ({:#})", e),
            format!("权重无法分析（{:#}）", e),
        ),
    }
}
