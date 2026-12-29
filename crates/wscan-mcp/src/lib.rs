use anyhow::Result;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;
use wscan_analyzers::weights::compare_models;
use wscan_core::{Lang, ScanOptions};
use wscan_formats::gguf::parse_gguf_file;
use wscan_sources::scan_target;

/// Run a spec-compliant MCP Server over stdio (newline-delimited JSON-RPC 2.0).
pub fn run_stdio_server() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no id and expect no response
        if id.is_none() {
            continue;
        }
        let id_val = id.unwrap();

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "wscan",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "tools": [
                        {
                            "name": "scan_model",
                            "description": "Scan a local model file/directory, a Hugging Face repository (hf://owner/repo via zero-download HTTP Range), or a local Ollama model (ollama://model:tag) for chat_template prompt injections, Jinja2 SSTI, Pickle RCE, trailing binary payloads, trust_remote_code exploits, and weight anomalies. Check `summary.verdict`: INCOMPLETE means part of the target could not be inspected (see `unscanned`) and must not be treated as safe.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "target": {
                                        "type": "string",
                                        "description": "Local path, hf://owner/repo, https://huggingface.co/owner/repo, or ollama://model:tag"
                                    },
                                    "check_weights": {
                                        "type": "boolean",
                                        "description": "Whether to compute Tensor-Only BLAKE3 fingerprints and weight stats for local files (default true)"
                                    },
                                    "llm_audit": {
                                        "type": "boolean",
                                        "description": "Enable optional zero-tool LLM semantic audit if WSCAN_LLM_API_KEY is set (default false)"
                                    },
                                    "lang": {
                                        "type": "string",
                                        "enum": ["bi", "en", "zh"],
                                        "description": "Output language: bi (bilingual, default), en, or zh"
                                    }
                                },
                                "required": ["target"]
                            }
                        },
                        {
                            "name": "inspect_gguf",
                            "description": "Safely inspect a local GGUF file header, metadata keys, chat_template text, and tensor layout without executing or loading model weights.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "path": {
                                        "type": "string",
                                        "description": "Absolute path to a local .gguf file"
                                    }
                                },
                                "required": ["path"]
                            }
                        },
                        {
                            "name": "compare_models",
                            "description": "Compare a suspect local GGUF or Safetensors model against a trusted baseline: verifies Tensor-Only BLAKE3 weight equality, detects added/modified layers, and diffs chat_template.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "target": { "type": "string", "description": "Path to suspect model file" },
                                    "baseline": { "type": "string", "description": "Path to trusted baseline model file" }
                                },
                                "required": ["target", "baseline"]
                            }
                        }
                    ]
                }
            }),
            "tools/call" => handle_tool_call(id_val, &params),
            _ => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {}", method)
                }
            }),
        };

        writeln!(stdout, "{}", serde_json::to_string(&response)?)?;
        stdout.flush()?;
    }

    Ok(())
}

fn handle_tool_call(id: Value, params: &Value) -> Value {
    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));

    let result: Result<String> = match name {
        "scan_model" => {
            let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let check_weights = args
                .get("check_weights")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let llm_audit = args
                .get("llm_audit")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let lang = match args.get("lang").and_then(|v| v.as_str()) {
                Some("en") => Lang::En,
                Some("zh") => Lang::Zh,
                _ => Lang::Bi,
            };

            let opts = ScanOptions {
                lang,
                check_weights,
                llm_audit,
                ..Default::default()
            };

            scan_target(target, &opts).and_then(|r| Ok(serde_json::to_string_pretty(&r)?))
        }
        "inspect_gguf" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            parse_gguf_file(Path::new(path)).and_then(|(info, findings)| {
                Ok(serde_json::to_string_pretty(&json!({
                    "version": info.version,
                    "tensor_count": info.tensor_count,
                    "kv_count": info.kv_count,
                    "alignment": info.alignment,
                    "tensor_data_offset": info.tensor_data_offset,
                    "expected_end_offset": info.expected_end_offset,
                    "file_size": info.file_size,
                    "chat_templates": info.chat_templates,
                    "findings": findings,
                }))?)
            })
        }
        "compare_models" => {
            let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let baseline = args.get("baseline").and_then(|v| v.as_str()).unwrap_or("");
            compare_models(Path::new(target), Path::new(baseline))
                .and_then(|cmp| Ok(serde_json::to_string_pretty(&cmp)?))
        }
        other => Err(anyhow::anyhow!("Unknown tool: {}", other)),
    };

    match result {
        Ok(text) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }
        }),
        Err(err) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{ "type": "text", "text": format!("Error: {}", err) }],
                "isError": true
            }
        }),
    }
}
