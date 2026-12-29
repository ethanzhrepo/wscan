use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use colored::Colorize;
use std::path::PathBuf;
use std::process::ExitCode;
use wscan_analyzers::template::builtin_clean_template;
use wscan_analyzers::weights::compare_models;
use wscan_core::{
    render_json, render_sarif, render_text, Lang, RulePack, ScanOptions, Severity,
};
use wscan_formats::gguf::{parse_gguf_file, sanitize_gguf};
use wscan_formats::safetensors::parse_safetensors_file;
use wscan_sources::scan_target;

#[derive(Parser)]
#[command(
    name = "wscan",
    version,
    about = "High-performance Rust security scanner for AI/ML model weights, chat templates, and supply chains"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    Text,
    Json,
    Sarif,
}

#[derive(Clone, Copy, ValueEnum)]
enum LangArg {
    /// Bilingual English + Chinese (default)
    Bi,
    /// English only
    En,
    /// Chinese only
    Zh,
}

impl From<LangArg> for Lang {
    fn from(v: LangArg) -> Self {
        match v {
            LangArg::Bi => Lang::Bi,
            LangArg::En => Lang::En,
            LangArg::Zh => Lang::Zh,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum FailOnArg {
    Critical,
    High,
    Medium,
    Low,
    None,
}

#[derive(Subcommand)]
enum Commands {
    /// Scan a local model file/dir, Hugging Face repo (hf://owner/repo), or Ollama model (ollama://model:tag)
    Scan {
        /// Local file/directory, hf://owner/repo, https://huggingface.co/owner/repo, or ollama://model:tag
        target: String,

        /// Output format: text, json, or sarif
        #[arg(short, long, value_enum, default_value = "text")]
        format: OutputFormat,

        /// Report language: bi (bilingual, default), en, or zh
        #[arg(short, long, value_enum, default_value = "bi")]
        lang: LangArg,

        /// Write report to file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Skip weight tensor hashing & statistics (faster header-only scan)
        #[arg(long)]
        no_weights: bool,

        /// Path to an official clean chat_template file for diffing
        #[arg(long)]
        baseline_template: Option<PathBuf>,

        /// Path to custom TOML rule pack
        #[arg(long)]
        rules: Option<PathBuf>,

        /// Enable optional isolated zero-tool LLM semantic audit for extracted templates
        #[arg(long)]
        llm_audit: bool,

        /// OpenAI-compatible API base URL for --llm-audit
        #[arg(long, env = "WSCAN_LLM_API_BASE")]
        llm_api_base: Option<String>,

        /// API key for --llm-audit
        #[arg(long, env = "WSCAN_LLM_API_KEY")]
        llm_api_key: Option<String>,

        /// Model name for --llm-audit (e.g. gpt-4o-mini)
        #[arg(long, env = "WSCAN_LLM_MODEL")]
        llm_model: Option<String>,

        /// Hugging Face access token for gated/private repos
        #[arg(long, env = "HF_TOKEN")]
        hf_token: Option<String>,

        /// Exit with non-zero code if findings reach or exceed this severity
        #[arg(long, value_enum, default_value = "high")]
        fail_on: FailOnArg,

        /// Exit 0 even if some content could not be scanned (default: exit 3)
        #[arg(long)]
        allow_incomplete: bool,
    },

    /// Safely inspect GGUF or Safetensors headers, chat templates, and tensor summary without loading weights
    Inspect {
        /// Local .gguf or .safetensors file path
        file: PathBuf,

        /// Print raw JSON instead of human-readable summary
        #[arg(long)]
        json: bool,
    },

    /// Compare a suspect model against a trusted baseline (Tensor-Only BLAKE3 + per-layer diff + template diff)
    Compare {
        /// Suspect GGUF or Safetensors model
        target: PathBuf,

        /// Trusted official baseline GGUF or Safetensors model
        baseline: PathBuf,

        /// Print JSON output
        #[arg(long)]
        json: bool,
    },

    /// Sanitize a GGUF file: strip/replace poisoned chat_template & truncate trailing hidden payload (preserves weights)
    Sanitize {
        /// Input GGUF file
        input: PathBuf,

        /// Output sanitized GGUF file
        #[arg(short, long)]
        output: PathBuf,

        /// Replace chat_template with a built-in clean family template (chatml|qwen|llama3|mistral) or path to a .jinja file
        #[arg(long)]
        template: Option<String>,
    },

    /// Start the built-in stdio MCP Server for Coding Agents (Claude Code, Antigravity, Cursor, etc.)
    Mcp,
}

/// Nothing above the threshold was found, but part of the target could not be scanned.
const EXIT_INCOMPLETE: u8 = 3;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("{} {:#}", "error:".red().bold(), err);
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Scan {
            target,
            format,
            lang,
            output,
            no_weights,
            baseline_template,
            rules,
            llm_audit,
            llm_api_base,
            llm_api_key,
            llm_model,
            hf_token,
            fail_on,
            allow_incomplete,
        } => {
            let baseline_str = match baseline_template {
                Some(p) => Some(
                    std::fs::read_to_string(&p)
                        .with_context(|| format!("Failed reading baseline template: {}", p.display()))?,
                ),
                None => None,
            };

            let custom_rules = match rules {
                Some(p) => RulePack::from_file(&p)?.rules,
                None => Vec::new(),
            };

            let lang_enum: Lang = lang.into();
            let opts = ScanOptions {
                lang: lang_enum,
                check_weights: !no_weights,
                llm_audit,
                llm_api_base,
                llm_api_key,
                llm_model,
                hf_token,
                baseline_template: baseline_str,
                custom_rules,
            };

            let report = scan_target(&target, &opts)?;

            let rendered = match format {
                OutputFormat::Text => render_text(&report, lang_enum),
                OutputFormat::Json => render_json(&report)?,
                OutputFormat::Sarif => render_sarif(&report)?,
            };

            if let Some(out_path) = output {
                std::fs::write(&out_path, &rendered)
                    .with_context(|| format!("Failed writing report to {}", out_path.display()))?;
            } else {
                print!("{}", rendered);
            }

            let threshold = match fail_on {
                FailOnArg::Critical => Some(Severity::Critical),
                FailOnArg::High => Some(Severity::High),
                FailOnArg::Medium => Some(Severity::Medium),
                FailOnArg::Low => Some(Severity::Low),
                FailOnArg::None => None,
            };

            if let (Some(max_sev), Some(thresh)) = (report.max_severity(), threshold) {
                if max_sev >= thresh {
                    return Ok(ExitCode::from(1));
                }
            }
            if !report.summary.complete && !allow_incomplete && threshold.is_some() {
                return Ok(ExitCode::from(EXIT_INCOMPLETE));
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Inspect { file, json } => {
            let ext = file
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            if ext == "gguf" {
                let (info, findings) = parse_gguf_file(&file)?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "info": info,
                            "findings": findings
                        }))?
                    );
                } else {
                    println!("{}", "GGUF Header Inspection / GGUF 头部检查".bold().bright_cyan());
                    println!("  File / 文件                 : {}", file.display());
                    println!("  GGUF Version / 版本         : v{}", info.version);
                    println!("  Tensors / KV / 张量与元数据 : {} / {}", info.tensor_count, info.kv_count);
                    println!("  Alignment / 对齐            : {} bytes", info.alignment);
                    println!(
                        "  Tensor Offset / 张量起始偏移: 0x{:x} ({} bytes)",
                        info.tensor_data_offset, info.tensor_data_offset
                    );
                    println!(
                        "  Expected End / 预期结束偏移 : 0x{:x} (file size / 文件大小: {:?})",
                        info.expected_end_offset, info.file_size
                    );
                    if info.chat_templates.is_empty() {
                        println!("  Chat Templates / 聊天模板   : (none / 无)");
                    } else {
                        for (k, v) in &info.chat_templates {
                            println!("\n  {} ({} bytes):", k.yellow().bold(), v.len());
                            println!("{}", v);
                        }
                    }
                }
            } else if ext == "safetensors" {
                let (info, findings) = parse_safetensors_file(&file)?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "info": info,
                            "findings": findings
                        }))?
                    );
                } else {
                    println!("{}", "Safetensors Header Inspection / Safetensors 头部检查".bold().bright_cyan());
                    println!("  File / 文件                 : {}", file.display());
                    println!("  Header Length / 头部长度    : {} bytes", info.header_len);
                    println!("  Tensors / 张量数量          : {}", info.tensors.len());
                    println!(
                        "  Expected End / 预期结束偏移 : 0x{:x} (file size / 文件大小: {:?})",
                        info.expected_end_offset, info.file_size
                    );
                    if !info.metadata.is_empty() {
                        println!("  __metadata__ / 元数据:");
                        for (k, v) in &info.metadata {
                            println!("    • {}: {}", k, v);
                        }
                    }
                }
            } else {
                anyhow::bail!("`wscan inspect` currently supports .gguf and .safetensors files");
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Compare {
            target,
            baseline,
            json,
        } => {
            let cmp = compare_models(&target, &baseline)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&cmp)?);
            } else {
                println!("{}", "Model Weight & Template Comparison / 模型权重与模板比对".bold().bright_cyan());
                println!("  Target / 目标模型            : {}", cmp.target);
                println!("  Baseline / 官方基座          : {}", cmp.baseline);
                println!(
                    "  Tensor-Only BLAKE3 / 纯权重  : {}",
                    if cmp.weights_byte_identical {
                        "IDENTICAL (权重逐字节一致)".green().bold()
                    } else {
                        "DIFFERENT (权重存在差异)".yellow().bold()
                    }
                );
                println!("  Target BLAKE3 / 目标指纹     : {}", cmp.target_weight_blake3);
                println!("  Baseline BLAKE3 / 基座指纹   : {}", cmp.baseline_weight_blake3);
                println!("  Added Tensors / 新增张量     : {}", cmp.added_tensors.len());
                println!("  Removed Tensors / 删除张量   : {}", cmp.removed_tensors.len());
                println!("  Modified Tensors / 修改张量  : {}", cmp.modified_tensors.len());
                for m in cmp.modified_tensors.iter().take(20) {
                    println!(
                        "    • {} [{}] l2_delta={:?} entropy_delta={:?}",
                        m.name, m.status, m.l2_delta, m.entropy_delta
                    );
                }
                for f in &cmp.findings {
                    println!(
                        "  [{}] {} — {} / {}",
                        f.severity.as_str(),
                        f.rule_id,
                        f.title,
                        f.title_zh.as_deref().unwrap_or("")
                    );
                }
                if let Some(td) = &cmp.template_diff {
                    println!("\n  {}:\n{}", "Chat Template Diff / 模板差异".yellow().bold(), td);
                }
            }
            Ok(if cmp.findings.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }

        Commands::Sanitize {
            input,
            output,
            template,
        } => {
            let rep_tpl = match template {
                Some(ref spec) => {
                    if let Some(clean) = builtin_clean_template(spec) {
                        Some(clean.to_string())
                    } else {
                        Some(std::fs::read_to_string(spec).with_context(|| {
                            format!(
                                "Template '{}' is neither a built-in family (chatml/qwen/llama3/mistral) nor a readable file",
                                spec
                            )
                        })?)
                    }
                }
                None => None,
            };

            let summary = sanitize_gguf(&input, &output, rep_tpl.as_deref())?;
            println!("{}", "✔ GGUF Sanitized Successfully / GGUF 净化完成".green().bold());
            println!("  Output / 输出文件                  : {}", output.display());
            println!("  Removed Metadata Keys / 移除元数据 : {:?}", summary.removed_keys);
            println!("  Replaced Template / 已替换模板     : {}", summary.replaced_template);
            println!(
                "  Stripped Trailing / 截断尾部载荷   : {} bytes",
                summary.stripped_trailing_bytes
            );
            println!(
                "  Preserved Tensors / 完整保留权重   : {} bytes",
                summary.preserved_tensor_bytes
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Mcp => {
            wscan_mcp::run_stdio_server()?;
            Ok(ExitCode::SUCCESS)
        }
    }
}
