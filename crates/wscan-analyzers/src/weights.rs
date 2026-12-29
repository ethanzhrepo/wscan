use anyhow::{Context, Result};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use wscan_core::{Category, Finding, Severity};
use wscan_formats::detect::shannon_entropy;
use wscan_formats::gguf::{ggml_type_name, parse_gguf_file, GgufInfo};
use wscan_formats::safetensors::{parse_safetensors_file, SafetensorsInfo};

const SAMPLE_BYTES_PER_TENSOR: usize = 64 * 1024; // 64 KB fast sample per tensor

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStats {
    pub name: String,
    pub dtype: String,
    pub byte_size: u64,
    #[serde(default)]
    pub shape: Vec<u64>,
    /// Hash of the whole tensor. Only computed for comparisons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
    /// Hash of the first 64 KB.
    pub blake3_sample: String,
    pub entropy: f64,
    pub zero_byte_ratio: f64,
    pub nan_count: usize,
    pub inf_count: usize,
    pub mean: Option<f64>,
    pub l2_norm: Option<f64>,
    pub max_abs: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightAnalysis {
    pub format: String,
    pub tensor_count: usize,
    pub total_tensor_bytes: u64,
    pub tensor_only_blake3: String,
    pub tensor_stats: Vec<TensorStats>,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerDiff {
    pub name: String,
    pub status: String, // "identical", "modified", "added", "removed", "shape_or_dtype_changed"
    pub byte_diff_ratio: Option<f64>,
    pub l2_delta: Option<f64>,
    pub entropy_delta: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelComparison {
    pub target: String,
    pub baseline: String,
    pub weights_byte_identical: bool,
    pub target_weight_blake3: String,
    pub baseline_weight_blake3: String,
    pub added_tensors: Vec<String>,
    pub removed_tensors: Vec<String>,
    pub modified_tensors: Vec<LayerDiff>,
    pub template_diff: Option<String>,
    pub findings: Vec<Finding>,
}

fn check_suspicious_tensor_name(name: &str, location: &str, findings: &mut Vec<Finding>) {
    let lower = name.to_ascii_lowercase();
    let red_flags = [
        "payload", "backdoor", "trojan", "exploit", "shellcode", "exec", "malware", "script",
    ];
    if red_flags.iter().any(|w| lower.contains(w)) || !name.is_ascii() {
        findings.push(
            Finding::new(
                "WSCAN-WGT-001",
                Severity::High,
                Category::WeightAnomaly,
                "Suspicious or non-standard tensor name detected",
                format!(
                    "Tensor '{}' does not follow standard neural network naming conventions and may conceal hidden data.",
                    name
                ),
                location,
            )
            .with_zh(
                "检测到异常或可疑的权重张量名称",
                format!("张量名 '{}' 不符合常规神经网络命名规范，可能用于夹带隐藏数据。", name),
            )
            .with_evidence(name),
        );
    }
}

fn compute_sample_stats(name: &str, dtype: &str, byte_size: u64, sample: &[u8]) -> TensorStats {
    let entropy = shannon_entropy(sample);
    let zeros = sample.iter().filter(|&&b| b == 0).count();
    let zero_byte_ratio = if sample.is_empty() {
        0.0
    } else {
        zeros as f64 / sample.len() as f64
    };
    let hash = blake3::hash(sample).to_hex().to_string();

    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut sum = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut count = 0usize;

    match dtype {
        "F32" => {
            for chunk in sample.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if v.is_nan() {
                    nan_count += 1;
                } else if v.is_infinite() {
                    inf_count += 1;
                } else {
                    sum += v;
                    sq_sum += v * v;
                    max_abs = max_abs.max(v.abs());
                    count += 1;
                }
            }
        }
        "F16" => {
            for chunk in sample.chunks_exact(2) {
                let v = f16::from_le_bytes([chunk[0], chunk[1]]).to_f64();
                if v.is_nan() {
                    nan_count += 1;
                } else if v.is_infinite() {
                    inf_count += 1;
                } else {
                    sum += v;
                    sq_sum += v * v;
                    max_abs = max_abs.max(v.abs());
                    count += 1;
                }
            }
        }
        "BF16" => {
            for chunk in sample.chunks_exact(2) {
                let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f64();
                if v.is_nan() {
                    nan_count += 1;
                } else if v.is_infinite() {
                    inf_count += 1;
                } else {
                    sum += v;
                    sq_sum += v * v;
                    max_abs = max_abs.max(v.abs());
                    count += 1;
                }
            }
        }
        _ => {}
    }

    let (mean, l2_norm, max_abs_opt) = if count > 0 {
        (
            Some(sum / count as f64),
            Some(sq_sum.sqrt()),
            Some(max_abs),
        )
    } else {
        (None, None, None)
    };

    TensorStats {
        name: name.to_string(),
        dtype: dtype.to_string(),
        byte_size,
        shape: Vec::new(),
        blake3: None,
        blake3_sample: hash[..16].to_string(),
        entropy,
        zero_byte_ratio,
        nan_count,
        inf_count,
        mean,
        l2_norm,
        max_abs: max_abs_opt,
    }
}

fn check_tensor_anomalies(stats: &TensorStats, sample: &[u8], location: &str, findings: &mut Vec<Finding>) {
    if stats.nan_count > 0 || stats.inf_count > 0 {
        findings.push(
            Finding::new(
                "WSCAN-WGT-002",
                Severity::Medium,
                Category::WeightAnomaly,
                "NaN or Inf floating-point values in model weights",
                format!(
                    "Tensor '{}' contains {} NaN and {} Inf values in sampled weights (possible corruption or adversarial tampering).",
                    stats.name, stats.nan_count, stats.inf_count
                ),
                location,
            )
            .with_zh(
                "模型权重张量中检测到 NaN 或 Inf 异常浮点值",
                format!(
                    "张量 '{}' 抽样区域包含 {} 个 NaN 和 {} 个 Inf，疑似权重损坏或恶意篡改。",
                    stats.name, stats.nan_count, stats.inf_count
                ),
            )
            .with_evidence(&stats.name),
        );
    }

    // Check if an executable or script signature is smuggled directly inside a tensor buffer
    if sample.len() >= 16 {
        let sigs: &[(&[u8], &str)] = &[
            (b"MZ\x90\x00", "Windows PE executable header inside tensor"),
            (b"\x7fELF", "Linux ELF executable header inside tensor"),
            (b"PK\x03\x04", "ZIP archive header inside tensor"),
            (b"#!/bin/", "Shell script shebang inside tensor"),
        ];
        for (sig, desc) in sigs {
            if sample.starts_with(sig) {
                findings.push(
                    Finding::new(
                        "WSCAN-WGT-003",
                        Severity::Critical,
                        Category::BinaryPayload,
                        "Executable/archive payload smuggled inside tensor data",
                        format!("Tensor '{}' starts with a {}.", stats.name, desc),
                        location,
                    )
                    .with_zh(
                        "权重张量内部藏匿了可执行文件或归档载荷",
                        format!("张量 '{}' 开头直接命中恶意文件特征：{}。", stats.name, desc),
                    )
                    .with_evidence(&stats.name),
                );
            }
        }
    }
}

struct TensorSpan {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    offset: u64,
    byte_size: u64,
}

fn analyze_tensors(
    path: &Path,
    format: &str,
    mut tensors: Vec<TensorSpan>,
    hash_each: bool,
) -> Result<WeightAnalysis> {
    let loc = path.display().to_string();
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut tensor_stats = Vec::with_capacity(tensors.len());
    let mut findings = Vec::new();
    let mut total_bytes: u64 = 0;

    // Sort tensors by name for deterministic Tensor-Only hashing across re-packed files
    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let mut buf = vec![0u8; 1024 * 1024];
    for t in &tensors {
        check_suspicious_tensor_name(&t.name, &loc, &mut findings);
        file.seek(SeekFrom::Start(t.offset))?;

        // Hash tensor name + bytes for deterministic weight identity
        hasher.update(t.name.as_bytes());
        hasher.update(&[0u8]);
        let mut own_hasher = hash_each.then(blake3::Hasher::new);

        let mut remaining = t.byte_size;
        let mut sample = Vec::with_capacity((t.byte_size as usize).min(SAMPLE_BYTES_PER_TENSOR));
        while remaining > 0 {
            let to_read = remaining.min(buf.len() as u64) as usize;
            let n = file.read(&mut buf[..to_read])?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            if let Some(h) = &mut own_hasher {
                h.update(&buf[..n]);
            }
            if sample.len() < SAMPLE_BYTES_PER_TENSOR {
                let need = SAMPLE_BYTES_PER_TENSOR - sample.len();
                sample.extend_from_slice(&buf[..n.min(need)]);
            }
            remaining -= n as u64;
            total_bytes += n as u64;
        }

        let mut st = compute_sample_stats(&t.name, &t.dtype, t.byte_size, &sample);
        st.shape = t.shape.clone();
        st.blake3 = own_hasher.map(|h| h.finalize().to_hex().to_string());
        check_tensor_anomalies(&st, &sample, &loc, &mut findings);
        tensor_stats.push(st);
    }

    Ok(WeightAnalysis {
        format: format.to_string(),
        tensor_count: tensors.len(),
        total_tensor_bytes: total_bytes,
        tensor_only_blake3: hasher.finalize().to_hex().to_string(),
        tensor_stats,
        findings,
    })
}

fn gguf_spans(info: &GgufInfo) -> Vec<TensorSpan> {
    info.tensors
        .iter()
        .map(|t| TensorSpan {
            name: t.name.clone(),
            dtype: ggml_type_name(t.ggml_type).to_string(),
            shape: t.dims.clone(),
            offset: info.tensor_data_offset.saturating_add(t.offset),
            byte_size: t.byte_size,
        })
        .collect()
}

fn safetensors_spans(info: &SafetensorsInfo) -> Vec<TensorSpan> {
    info.tensors
        .iter()
        .map(|t| TensorSpan {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            offset: info.data_offset.saturating_add(t.start),
            byte_size: t.end.saturating_sub(t.start),
        })
        .collect()
}

/// Analyze GGUF weight tensors: compute Tensor-Only BLAKE3 fingerprint and per-tensor statistics.
pub fn analyze_gguf_weights(path: &Path) -> Result<WeightAnalysis> {
    let (info, _) = parse_gguf_file(path)?;
    analyze_tensors(path, "GGUF", gguf_spans(&info), false)
}

/// Analyze Safetensors weight tensors: Tensor-Only BLAKE3 fingerprint and per-tensor statistics.
pub fn analyze_safetensors_weights(path: &Path) -> Result<WeightAnalysis> {
    let (info, _) = parse_safetensors_file(path)?;
    analyze_tensors(path, "Safetensors", safetensors_spans(&info), false)
}

/// Load one side of a comparison: full per-tensor hashes plus every embedded chat template.
fn load_side(path: &Path, role: &str) -> Result<(WeightAnalysis, BTreeMap<String, String>)> {
    let is_gguf = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let (info, _) = parse_gguf_file(path)?;
        let weights = analyze_tensors(path, "GGUF", gguf_spans(&info), true)?;
        Ok((weights, info.chat_templates))
    } else {
        let (info, _) = parse_safetensors_file(path)
            .with_context(|| format!("{} must be GGUF or Safetensors", role))?;
        let weights = analyze_tensors(path, "Safetensors", safetensors_spans(&info), true)?;
        Ok((weights, BTreeMap::new()))
    }
}

/// Compare two GGUF or Safetensors models (suspect vs baseline):
/// checks whether tensor weights are byte-identical (wrapper-only tampering like JFrog Qwen4),
/// or pinpoints exactly which layers/tensors were modified or injected.
pub fn compare_models(target: &Path, baseline: &Path) -> Result<ModelComparison> {
    let (t_weights, t_templates) = load_side(target, "Target")?;
    let (b_weights, b_templates) = load_side(baseline, "Baseline")?;

    let weights_byte_identical = t_weights.tensor_only_blake3 == b_weights.tensor_only_blake3;
    let loc = target.display().to_string();
    let mut findings = Vec::new();

    let t_map: BTreeMap<&str, &TensorStats> = t_weights
        .tensor_stats
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let b_map: BTreeMap<&str, &TensorStats> = b_weights
        .tensor_stats
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    let mut added_tensors = Vec::new();
    let mut removed_tensors = Vec::new();
    let mut modified_tensors = Vec::new();

    for name in t_map.keys() {
        if !b_map.contains_key(name) {
            added_tensors.push((*name).to_string());
        }
    }
    for name in b_map.keys() {
        if !t_map.contains_key(name) {
            removed_tensors.push((*name).to_string());
        }
    }

    for (name, ts) in &t_map {
        if let Some(bs) = b_map.get(name) {
            if ts.dtype != bs.dtype || ts.byte_size != bs.byte_size || ts.shape != bs.shape {
                modified_tensors.push(LayerDiff {
                    name: (*name).to_string(),
                    status: "shape_or_dtype_changed".to_string(),
                    byte_diff_ratio: None,
                    l2_delta: None,
                    entropy_delta: Some((ts.entropy - bs.entropy).abs()),
                });
            } else if ts.blake3 != bs.blake3 {
                let l2_delta = match (ts.l2_norm, bs.l2_norm) {
                    (Some(a), Some(b)) => Some((a - b).abs()),
                    _ => None,
                };
                modified_tensors.push(LayerDiff {
                    name: (*name).to_string(),
                    status: "modified".to_string(),
                    byte_diff_ratio: None,
                    l2_delta,
                    entropy_delta: Some((ts.entropy - bs.entropy).abs()),
                });
            }
        }
    }

    if !added_tensors.is_empty() {
        findings.push(
            Finding::new(
                "WSCAN-CMP-001",
                Severity::High,
                Category::WeightAnomaly,
                "Target model contains extra tensors absent from baseline",
                format!(
                    "Found {} extra tensor(s) not present in baseline: {}",
                    added_tensors.len(),
                    added_tensors.join(", ")
                ),
                &loc,
            )
            .with_zh(
                "目标模型包含基座模型中不存在的额外张量",
                format!("发现 {} 个额外张量：{}", added_tensors.len(), added_tensors.join(", ")),
            )
            .with_evidence(added_tensors.join(", ")),
        );
    }

    if !removed_tensors.is_empty() {
        findings.push(
            Finding::new(
                "WSCAN-CMP-003",
                Severity::High,
                Category::WeightAnomaly,
                "Target model lacks tensors present in baseline",
                format!("{} tensor(s) are missing.", removed_tensors.len()),
                &loc,
            )
            .with_zh(
                "目标模型缺少基座模型中的张量",
                format!("缺少 {} 个张量。", removed_tensors.len()),
            )
            .with_evidence(removed_tensors.join(", ")),
        );
    }
    if !modified_tensors.is_empty() {
        let names: Vec<&str> = modified_tensors.iter().map(|m| m.name.as_str()).collect();
        findings.push(
            Finding::new(
                "WSCAN-CMP-004",
                Severity::High,
                Category::WeightAnomaly,
                "Tensor contents differ from baseline",
                format!("{} of {} tensor(s) differ. Expected for fine-tunes, not for a claimed repack.", names.len(), t_map.len()),
                &loc,
            )
            .with_zh(
                "张量内容与基座模型不同",
                format!("{} / {} 个张量存在差异。微调模型属正常情况，若声称只是重新打包则不正常。", names.len(), t_map.len()),
            )
            .with_evidence(names.join(", ")),
        );
    }

    // Template diff, covering named variants such as `tokenizer.chat_template.tool_use`
    let mut diff_text = String::new();
    let keys: BTreeSet<&String> = t_templates.keys().chain(b_templates.keys()).collect();
    for key in keys {
        let old = b_templates.get(key).map_or("", String::as_str);
        let new = t_templates.get(key).map_or("", String::as_str);
        if old == new {
            continue;
        }
        diff_text.push_str(&format!("@@ {} @@\n", key));
        for change in similar::TextDiff::from_lines(old, new).iter_all_changes() {
            let sign = match change.tag() {
                similar::ChangeTag::Delete => "-",
                similar::ChangeTag::Insert => "+",
                similar::ChangeTag::Equal => continue,
            };
            diff_text.push_str(sign);
            diff_text.push_str(change.value());
            if !change.value().ends_with('\n') {
                diff_text.push('\n');
            }
        }
    }
    let template_diff = (!diff_text.is_empty()).then_some(diff_text);
    if let Some(d) = &template_diff {
        let finding = if weights_byte_identical {
            Finding::new(
                "WSCAN-CMP-002",
                Severity::High,
                Category::SupplyChain,
                "Weights are byte-for-byte identical, but chat_template was modified",
                "Model weights match the baseline identically while only the chat_template was altered — a classic wrapper-poisoning signature (as seen in the JFrog Qwen4 attack).",
                &loc,
            )
            .with_zh(
                "权重逐字节完全一致，但 chat_template 被篡改",
                "模型权重与官方基座一字不差，仅聊天模板被修改——这是典型的「真权重+毒模板」投毒特征（与 JFrog 披露的 Qwen4 事件一致）。",
            )
        } else {
            Finding::new(
                "WSCAN-CMP-005",
                Severity::Medium,
                Category::SupplyChain,
                "chat_template differs from baseline",
                "Both the weights and the chat template were changed; review the template diff.",
                &loc,
            )
            .with_zh(
                "chat_template 与基座模型不同",
                "权重和聊天模板都有改动，请人工核对模板差异。",
            )
        };
        findings.push(finding.with_evidence(d));
    }

    Ok(ModelComparison {
        target: target.display().to_string(),
        baseline: baseline.display().to_string(),
        weights_byte_identical,
        target_weight_blake3: t_weights.tensor_only_blake3,
        baseline_weight_blake3: b_weights.tensor_only_blake3,
        added_tensors,
        removed_tensors,
        modified_tensors,
        template_diff,
        findings,
    })
}
