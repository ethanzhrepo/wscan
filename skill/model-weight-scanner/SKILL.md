---
name: model-weight-scanner
description: Audit AI/ML models (GGUF, Safetensors, PyTorch/Pickle, Keras, ONNX, NumPy, Hugging Face repos, Ollama local models) using `wscan` before downloading, loading, or connecting them to tool-enabled agents. Use whenever the user asks to download, pull, run, quantize, or integrate a third-party open-weight model.
---

# Model Weight & Supply-Chain Security Audit (`wscan`)

Never load or connect an untrusted third-party AI model to a tool-enabled coding agent without scanning it first. Attackers can keep genuine model weights untouched while poisoning `tokenizer.chat_template`, Ollama `Modelfile`, companion `.py` (`trust_remote_code`), Pickle bytecode, or trailing bytes past tensor boundaries.

## Pre-Download / Pre-Load Workflow

1. **Remote Hugging Face pre-flight (zero multi-GB download via HTTP Range)**:
   ```bash
   wscan scan hf://<owner>/<repo>
   ```
2. **Local Ollama model audit (zero model execution)**:
   ```bash
   wscan scan ollama://<model>:<tag>
   ```
3. **Local model file or directory scan** (built-in bilingual EN+ZH by default; pass `--lang en` or `--lang zh` if single-language output is needed):
   ```bash
   wscan scan /path/to/model_or_dir
   ```
   Add `--llm-audit` if `WSCAN_LLM_API_KEY` is configured to perform an isolated zero-tool semantic Prompt Injection check on extracted templates.

4. **Compare against official baseline** (detect "genuine weights + poisoned template" or hidden layer tampering):
   ```bash
   wscan compare /path/to/suspect.gguf /path/to/official.gguf
   ```

5. **Sanitize a poisoned GGUF** (only if weights match trusted baseline and only the template / trailing payload is dirty):
   ```bash
   wscan sanitize suspect.gguf -o clean.gguf --template qwen
   wscan scan clean.gguf
   ```

## Decision Policy

- **MALICIOUS / CRITICAL findings**: STOP immediately. Do **not** download, load, run, or pass `trust_remote_code=True`. Show the user the exact finding ID, evidence, and location.
- **DANGEROUS / HIGH findings**: Warn the user explicitly and require manual confirmation before proceeding.
- **SUSPICIOUS / MEDIUM findings**: Show them to the user. `trust_remote_code` models land here; read the referenced `.py` files before enabling it.
- **INCOMPLETE (exit code 3)**: Not a pass. Tell the user what the `unscanned` list says was not inspected. For remote files that need a full read, download without loading and scan the local copy.
- **CLEAN**: The files contain no known attack. This does not rule out backdoored weights, so never describe the model itself as proven safe.
- **Any verdict**: Check `unscanned` as well; it can be non-empty next to other findings.
- **MCP Integration**: If `wscan` is configured as an MCP server (`wscan mcp`), call the `scan_model`, `inspect_gguf`, and `compare_models` tools directly instead of running shell commands.
