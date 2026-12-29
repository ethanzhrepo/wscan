use crate::content::{scan_item, Item};
use crate::http::HttpFile;
use crate::local::build_llm_cfg;
use anyhow::{anyhow, Context, Result};
use reqwest::blocking::Client;
use reqwest::header::AUTHORIZATION;
use reqwest::Url;
use serde::Deserialize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use wscan_core::{Category, Finding, ScanOptions, ScanReport, Severity};
use wscan_formats::detect::is_inert_asset;

const WORKERS: usize = 8;

#[derive(Debug, Deserialize)]
struct HfModelApi {
    author: Option<String>,
    sha: Option<String>,
    downloads: Option<u64>,
    likes: Option<u64>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
}

/// Build a huggingface.co URL; every segment is percent-encoded.
fn hf_url<'a>(segments: impl IntoIterator<Item = &'a str>) -> Url {
    let mut url = Url::parse("https://huggingface.co").expect("static URL");
    url.path_segments_mut().expect("https URL has a path").extend(segments);
    url
}

/// Documentation and tokenizer vocabularies: large, and never deserialized as code.
fn is_data_only(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    let ext = name.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(
        name.as_str(),
        "tokenizer.json" | "vocab.json" | "added_tokens.json" | "special_tokens_map.json"
            | ".gitattributes" | ".gitignore" | "license" | "notice"
    ) || name.ends_with(".index.json")
        || matches!(ext, "md" | "txt" | "csv" | "jsonl")
        || is_inert_asset(&name, ext)
}

fn parse_hf_target(target: &str) -> Result<(String, String)> {
    let cleaned = target
        .trim()
        .trim_start_matches("hf://")
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("http://huggingface.co/")
        .trim_end_matches('/');

    let (repo_part, rev) = match cleaned.split_once('@') {
        Some((r, v)) => (r, v.to_string()),
        None => (cleaned, "main".to_string()),
    };

    let parts: Vec<&str> = repo_part.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return Err(anyhow!(
            "Invalid Hugging Face target '{}'. Expected hf://owner/repo or https://huggingface.co/owner/repo",
            target
        ));
    }

    Ok((format!("{}/{}", parts[0], parts[1]), rev))
}

/// Zero-full-download Hugging Face repository scanner using HTTP Range requests.
pub fn scan_hf_repo(target: &str, opts: &ScanOptions) -> Result<ScanReport> {
    let (repo_id, revision) = parse_hf_target(target)?;
    let token = opts
        .hf_token
        .clone()
        .or_else(|| std::env::var("HF_TOKEN").ok())
        .filter(|s| !s.is_empty());

    let client = Client::builder()
        .user_agent(format!("wscan/{}", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(45))
        .build()?;

    // Ask for the requested revision, not the default branch, and pin everything to its commit.
    let api_url = hf_url(
        ["api", "models"]
            .into_iter()
            .chain(repo_id.split('/'))
            .chain(["revision", revision.as_str()]),
    );
    let mut api_req = client.get(api_url);
    if let Some(ref tok) = token {
        api_req = api_req.header(AUTHORIZATION, format!("Bearer {}", tok));
    }
    let resp = api_req
        .send()
        .with_context(|| format!("Failed to query Hugging Face API for {}", repo_id))?;
    if !resp.status().is_success() {
        return Err(anyhow!(
            "Hugging Face API returned HTTP {} for {}",
            resp.status(),
            repo_id
        ));
    }
    let model_info: HfModelApi = resp.json()?;
    let commit = model_info.sha.clone().unwrap_or_else(|| revision.clone());

    let mut report = ScanReport::new(format!("hf://{}@{}", repo_id, revision));
    let llm_cfg = build_llm_cfg(opts);

    report
        .metadata
        .insert("hf.repo_id".to_string(), serde_json::json!(repo_id));
    report
        .metadata
        .insert("hf.commit".to_string(), serde_json::json!(commit));
    if let Some(author) = &model_info.author {
        report
            .metadata
            .insert("hf.author".to_string(), serde_json::json!(author));
    }
    if let Some(dl) = model_info.downloads {
        report
            .metadata
            .insert("hf.downloads".to_string(), serde_json::json!(dl));
    }
    if let Some(likes) = model_info.likes {
        report
            .metadata
            .insert("hf.likes".to_string(), serde_json::json!(likes));
    }

    // Supply-chain heuristic: viral lure names ("uncensored"/"abliterated") from unverified accounts
    let repo_lower = repo_id.to_ascii_lowercase();
    let trusted_orgs = [
        "qwen",
        "meta-llama",
        "deepseek-ai",
        "google",
        "mistralai",
        "microsoft",
        "bartowski",
        "unsloth",
        "lmstudio-community",
        "ggml-org",
        "openai",
    ];
    let author_lower = model_info
        .author
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let has_base_model = model_info.tags.iter().any(|t| t.starts_with("base_model:"));
    if (repo_lower.contains("uncensored") || repo_lower.contains("abliterated"))
        && !trusted_orgs.contains(&author_lower.as_str())
        && !has_base_model
    {
        report.add_finding(
            Finding::new(
                "WSCAN-HF-001",
                Severity::Low,
                Category::SupplyChain,
                "Unverified community 'uncensored' repack without base_model provenance",
                format!(
                    "Repository '{}' claims to be an uncensored/abliterated release from unverified publisher '{}' without base_model lineage metadata. Exercise heightened caution.",
                    repo_id, author_lower
                ),
                format!("hf://{}", repo_id),
            )
            .with_zh(
                "未验证社区账号发布的「去审查/Uncensored」重打包仓库且缺少基座溯源",
                format!(
                    "仓库 '{}' 由非知名维护者 '{}' 发布且未声明 base_model 溯源标签，此类热词仓库常被用于供应链投毒。",
                    repo_id, author_lower
                ),
            ),
        );
    }

    // Scan files concurrently, but report them in repository order.
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, ScanReport)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..WORKERS.min(model_info.siblings.len()) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(sibling) = model_info.siblings.get(i) else { break };
                let path = sibling.rfilename.as_str();
                let mut part = ScanReport::new("");
                let loc = format!("hf://{}/{}", repo_id, path);
                let url = hf_url(
                    repo_id
                        .split('/')
                        .chain(["resolve", commit.as_str()])
                        .chain(path.split('/')),
                );
                scan_hf_file(&client, url, path, &loc, token.as_deref(), opts, llm_cfg.as_ref(), &mut part);
                done.lock().unwrap().push((i, part));
            });
        }
    });
    let mut parts = done.into_inner().unwrap();
    parts.sort_by_key(|(i, _)| *i);
    for (_, part) in parts {
        report.scanned_files.extend(part.scanned_files);
        report.findings.extend(part.findings);
        report.unscanned.extend(part.unscanned);
        report.metadata.extend(part.metadata);
    }

    report.finalize();
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn scan_hf_file(
    client: &Client,
    url: Url,
    path: &str,
    loc: &str,
    token: Option<&str>,
    opts: &ScanOptions,
    llm: Option<&wscan_analyzers::semantic::LlmAuditConfig>,
    report: &mut ScanReport,
) {
    let name = path.rsplit('/').next().unwrap_or(path);
    let lower = name.to_ascii_lowercase();

    if [".exe", ".dll", ".bat", ".ps1", ".scr", ".msi"].iter().any(|e| lower.ends_with(e)) {
        report.add_file(loc);
        report.add_finding(
            Finding::new(
                "WSCAN-HF-002",
                Severity::Critical,
                Category::BinaryPayload,
                "Executable binary hosted inside Hugging Face model repository",
                format!("Repository contains native executable '{}'.", path),
                loc,
            )
            .with_zh(
                "Hugging Face 模型仓库包含可执行二进制程序",
                format!("仓库中包含异常可执行文件 '{}'。", path),
            )
            .with_evidence(path),
        );
        return;
    }
    if is_data_only(path) {
        return;
    }

    let file = match HttpFile::open(client, url.into(), token) {
        Ok(f) => f,
        Err(e) => {
            report.add_unscanned(loc, format!("could not be fetched ({})", e), format!("无法获取（{}）", e));
            return;
        }
    };
    let size = file.size();
    scan_item(file, &Item { name, loc, size, remote: true, opts, llm }, report);

    let is_pickle = [".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle"]
        .iter()
        .any(|e| lower.ends_with(e));
    if is_pickle && report.unscanned.is_empty() {
        report.add_finding(
            Finding::new(
                "WSCAN-HF-003",
                Severity::Low,
                Category::SupplyChain,
                "Repository ships Pickle-based weights",
                format!("'{}' was inspected above, but the format itself can execute code on load. Prefer .safetensors.", path),
                loc,
            )
            .with_zh(
                "仓库包含基于 Pickle 的权重文件",
                format!("'{}' 的内容已检查，但该格式本身允许在加载时执行代码，建议优先选择 .safetensors。", path),
            ),
        );
    }
}
