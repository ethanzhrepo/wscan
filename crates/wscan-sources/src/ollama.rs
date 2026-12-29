use crate::content::{scan_item, Item};
use crate::local::build_llm_cfg;
use anyhow::{anyhow, Result};
use reqwest::blocking::Client;
use serde::Deserialize;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use wscan_analyzers::code::analyze_modelfile;
use wscan_analyzers::weights::analyze_gguf_weights;
use wscan_core::{ScanOptions, ScanOutcome, ScanReport};
use wscan_formats::detect::DetectedFormat;

#[derive(Debug, Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Debug, Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
}

fn ollama_models_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("OLLAMA_MODELS") {
        let p = PathBuf::from(custom);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".ollama").join("models");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Split `[host/][namespace/]name[:tag]` the way Ollama does.
fn parse_ollama_name(target: &str) -> (String, String, String, String) {
    let raw = target.trim().trim_start_matches("ollama://");
    let (path, tag) = match raw.rsplit_once(':') {
        Some((m, t)) if !t.contains('/') => (m, t),
        _ => (raw, "latest"),
    };
    let parts: Vec<&str> = path.split('/').collect();
    let (host, ns, name) = match parts[..] {
        [name] => ("registry.ollama.ai", "library", name.to_string()),
        [ns, name] => ("registry.ollama.ai", ns, name.to_string()),
        [host, ns, ref rest @ ..] => (host, ns, rest.join("/")),
        [] => ("registry.ollama.ai", "library", String::new()),
    };
    (host.into(), ns.into(), name, tag.into())
}

/// Scan a local Ollama model directly from `~/.ollama/models` manifests & blobs (zero model execution),
/// falling back to the local Ollama HTTP API (`http://127.0.0.1:11434/api/show`) if needed.
pub fn scan_ollama_model(target: &str, opts: &ScanOptions) -> Result<ScanReport> {
    let (host, ns, name, tag) = parse_ollama_name(target);
    let mut report = ScanReport::new(format!("ollama://{}/{}:{}", ns, name, tag));
    let llm_cfg = build_llm_cfg(opts);

    if let Some(root) = ollama_models_dir() {
        let manifest_path = root
            .join("manifests")
            .join(&host)
            .join(&ns)
            .join(&name)
            .join(&tag);

        if manifest_path.exists() {
            let manifest_text = std::fs::read_to_string(&manifest_path)?;
            let manifest: OllamaManifest = serde_json::from_str(&manifest_text)?;
            let blobs_dir = root.join("blobs");

            for layer in &manifest.layers {
                let blob_path = blobs_dir.join(layer.digest.replace(':', "-"));
                let loc = format!("{} ({})", blob_path.display(), layer.media_type);
                let kind = layer.media_type.rsplit('.').next().unwrap_or("");
                if matches!(kind, "license" | "params") {
                    continue;
                }
                let opened = File::open(&blob_path).and_then(|f| Ok((f.metadata()?.len(), f)));
                let (size, mut file) = match opened {
                    Ok(v) => v,
                    Err(e) => {
                        report.add_unscanned(
                            loc,
                            format!("layer blob cannot be opened ({})", e),
                            format!("模型层文件无法打开（{}）", e),
                        );
                        continue;
                    }
                };
                let item = Item {
                    name: kind,
                    loc: &loc,
                    size,
                    remote: false,
                    opts,
                    llm: llm_cfg.as_ref(),
                };
                if matches!(kind, "template" | "system" | "prompt" | "messages") {
                    report.add_file(&loc);
                    let mut raw = Vec::new();
                    file.read_to_end(&mut raw)?;
                    let mut out = ScanOutcome::default();
                    item.audit_template(&String::from_utf8_lossy(&raw), &loc, &mut out);
                    report.absorb(out);
                    continue;
                }
                let fmt = scan_item(file, &item, &mut report);
                if opts.check_weights && fmt == Some(DetectedFormat::Gguf) {
                    match analyze_gguf_weights(&blob_path) {
                        Ok(wa) => {
                            report.metadata.insert(
                                format!("ollama.{}.tensor_blake3", kind),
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
            }

            report.finalize();
            return Ok(report);
        }
    }

    // Fallback: query local Ollama API (/api/show)
    let api_host =
        std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
    let model_ref = if host != "registry.ollama.ai" {
        format!("{}/{}/{}:{}", host, ns, name, tag)
    } else if ns == "library" {
        format!("{}:{}", name, tag)
    } else {
        format!("{}/{}:{}", ns, name, tag)
    };
    let client = Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()?;
    let url = format!("{}/api/show", api_host.trim_end_matches('/'));
    let resp = client
        .post(&url)
        .json(&serde_json::json!({ "name": model_ref }))
        .send()
        .map_err(|e| {
            anyhow!(
                "Could not find local Ollama manifest for '{}' and failed querying {}: {}",
                model_ref,
                url,
                e
            )
        })?;

    if !resp.status().is_success() {
        return Err(anyhow!(
            "Ollama API returned HTTP {} for '{}'",
            resp.status(),
            model_ref
        ));
    }

    let body: serde_json::Value = resp.json()?;
    let mut out = ScanOutcome::default();
    let base = format!("ollama://{}", model_ref);
    let item = Item {
        name: "modelfile",
        loc: &base,
        size: 0,
        remote: true,
        opts,
        llm: llm_cfg.as_ref(),
    };
    if let Some(mf) = body.get("modelfile").and_then(|v| v.as_str()) {
        let loc = format!("{}#Modelfile", base);
        report.add_file(&loc);
        out.findings.extend(analyze_modelfile(
            mf,
            &loc,
            opts.baseline_template.as_deref(),
            &opts.custom_rules,
        ));
        item.audit_llm(mf, &loc, &mut out);
    }
    for key in ["template", "system"] {
        if let Some(text) = body.get(key).and_then(|v| v.as_str()) {
            item.audit_template(text, &format!("{}#{}", base, key), &mut out);
        }
    }
    out.gap(
        &base,
        "only the prompt settings are visible through the Ollama API; the model file was not scanned",
        "通过 Ollama API 只能看到提示词配置，模型文件本身未扫描",
    );
    report.absorb(out);
    report.finalize();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::parse_ollama_name;

    #[test]
    fn model_names_resolve_like_ollama() {
        let p = |s| {
            let (h, n, m, t) = parse_ollama_name(s);
            format!("{h}|{n}|{m}|{t}")
        };
        assert_eq!(p("ollama://qwen3:8b"), "registry.ollama.ai|library|qwen3|8b");
        assert_eq!(p("ollama://me/model"), "registry.ollama.ai|me|model|latest");
        assert_eq!(p("ollama://hf.co/a/b:Q4"), "hf.co|a|b|Q4");
    }
}
