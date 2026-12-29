use crate::template::analyze_template;
use regex::Regex;
use wscan_core::{apply_custom_rules, Category, CustomRule, Finding, RuleScope, Severity};

pub use crate::python::analyze_python_code;

/// Audit Hugging Face `config.json`, `tokenizer_config.json`, `adapter_config.json`,
/// `chat_template.jinja`, and Ollama `Modelfile`.
pub fn analyze_config_file(
    filename: &str,
    content: &str,
    location: &str,
    baseline_template: Option<&str>,
    custom_rules: &[CustomRule],
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let lower = filename.to_ascii_lowercase();

    // 1. Standalone Jinja chat template
    if lower.ends_with(".jinja") || lower.ends_with(".jinja2") || lower.ends_with(".j2") {
        findings.extend(analyze_template(
            content,
            location,
            baseline_template,
            custom_rules,
        ));
        return findings;
    }

    // 2. Ollama Modelfile
    if lower == "modelfile" || lower.starts_with("modelfile.") {
        findings.extend(analyze_modelfile(content, location, baseline_template, custom_rules));
        return findings;
    }

    // 3. JSON configs
    if lower.ends_with(".json") {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(content) else {
            return findings;
        };

        // Any config may register repo code: config.json, tokenizer_config.json, processor configs...
        let mut hooks: Vec<String> = Vec::new();
        for key in ["auto_map", "custom_pipelines"] {
            match val.get(key) {
                Some(serde_json::Value::Object(map)) => {
                    hooks.extend(map.iter().map(|(k, v)| match v.as_str() {
                        Some(s) => format!("{}={}", k, s),
                        None => format!("{}={}", k, v),
                    }));
                }
                None | Some(serde_json::Value::Null) => {}
                Some(other) => hooks.push(format!("{}={}", key, other)),
            }
        }
        if !hooks.is_empty() {
            let entries = hooks.join(", ");
            findings.push(
                Finding::new(
                    "WSCAN-CFG-001",
                    Severity::Medium,
                    Category::SupplyChain,
                    "Model defines auto_map (requires trust_remote_code execution)",
                    format!(
                        "{} declares custom Python hooks ({}). Loading with trust_remote_code=True executes arbitrary repo Python code.",
                        filename, entries
                    ),
                    location,
                )
                .with_zh(
                    "模型声明了 auto_map（加载时需执行自定义 Python 代码）",
                    format!(
                        "{} 注册了自定义代码钩子（{}），开启 trust_remote_code=True 会自动执行仓库内的 Python 代码。",
                        filename, entries
                    ),
                )
                .with_evidence(entries)
                .with_remediation(
                    "Audit all referenced .py files before enabling trust_remote_code.",
                    "开启 trust_remote_code 前务必完整审计所有被引用的 .py 文件。",
                ),
            );
        }

        // tokenizer_config.json / chat_template.json -> chat_template
        if let Some(ct) = val.get("chat_template") {
            match ct {
                serde_json::Value::String(s) => {
                    findings.extend(analyze_template(
                        s,
                        &format!("{}#chat_template", location),
                        baseline_template,
                        custom_rules,
                    ));
                }
                serde_json::Value::Array(arr) => {
                    for (i, item) in arr.iter().enumerate() {
                        if let Some(t) = item.get("template").and_then(|x| x.as_str()) {
                            let name = item
                                .get("name")
                                .and_then(|x| x.as_str())
                                .unwrap_or("unnamed");
                            findings.extend(analyze_template(
                                t,
                                &format!("{}#chat_template[{}({})]", location, i, name),
                                baseline_template,
                                custom_rules,
                            ));
                        }
                    }
                }
                serde_json::Value::Object(map) => {
                    for (k, v) in map {
                        if let Some(t) = v.as_str() {
                            findings.extend(analyze_template(
                                t,
                                &format!("{}#chat_template.{}", location, k),
                                baseline_template,
                                custom_rules,
                            ));
                        }
                    }
                }
                _ => {}
            }
        }

        // adapter_config.json (LoRA / PEFT)
        if lower.contains("adapter_config") {
            if let Some(base) = val.get("base_model_name_or_path").and_then(|x| x.as_str()) {
                if base.contains("..") || base.starts_with('/') || base.starts_with("http") {
                    findings.push(
                        Finding::new(
                            "WSCAN-CFG-002",
                            Severity::High,
                            Category::SupplyChain,
                            "Suspicious base_model_name_or_path in LoRA adapter_config.json",
                            format!("Adapter references unusual base path '{}'.", base),
                            location,
                        )
                        .with_zh(
                            "LoRA adapter_config.json 包含异常 base_model_name_or_path",
                            format!("LoRA 配置指向了可疑路径或 URL：'{}'。", base),
                        )
                        .with_evidence(base),
                    );
                }
            }
        }

        findings.extend(apply_custom_rules(
            custom_rules,
            RuleScope::Metadata,
            content,
            location,
        ));
    }

    findings
}

/// Parse Ollama Modelfile and inspect TEMPLATE / SYSTEM / MESSAGE directives.
pub fn analyze_modelfile(
    content: &str,
    location: &str,
    baseline_template: Option<&str>,
    custom_rules: &[CustomRule],
) -> Vec<Finding> {
    let mut findings = Vec::new();
    // Run full template & prompt injection analyzer on the Modelfile content (catches SYSTEM & TEMPLATE blocks)
    findings.extend(analyze_template(
        content,
        location,
        baseline_template,
        custom_rules,
    ));

    // Also specifically warn if a community Modelfile overrides SYSTEM with non-trivial prompt text
    let system_re = Regex::new(r#"(?ism)^\s*SYSTEM\s+(?:"""(.*?)"""|"(.*?)"|([^\n]+))"#).unwrap();
    if let Some(cap) = system_re.captures(content) {
        let sys_txt = cap
            .get(1)
            .or_else(|| cap.get(2))
            .or_else(|| cap.get(3))
            .map(|m| m.as_str().trim())
            .unwrap_or("");
        if sys_txt.len() > 20 {
            findings.push(
                Finding::new(
                    "WSCAN-OLLAMA-001",
                    Severity::Medium,
                    Category::SupplyChain,
                    "Modelfile injects a custom SYSTEM prompt",
                    "Ollama Modelfile hardcodes a SYSTEM prompt that will be prepended to every conversation.",
                    location,
                )
                .with_zh(
                    "Ollama Modelfile 硬编码了自定义 SYSTEM 提示词",
                    "Modelfile 中包含自定义 SYSTEM 指令，每次对话都会被自动注入，请确认其内容安全。",
                )
                .with_evidence(sys_txt),
            );
        }
    }

    findings
}
