use crate::pickle::scan_pickle_reader;
use crate::stream::scan_stream_for;
use anyhow::{Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use once_cell::sync::Lazy;
use regex::bytes::Regex as BytesRegex;
use regex::Regex;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use wscan_core::{Category, Finding, ScanOutcome, Severity};

pub use crate::onnx::{scan_onnx_bytes, scan_onnx_file, scan_onnx_reader};

static NPY_STRING_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r#"'([^']*)'|"([^"]*)""#).unwrap());
static NPY_OBJECT_TYPE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[<>|=]?(?:O\d*|object_?\d*)$").unwrap());

const MAX_NPY_HEADER: usize = 1024 * 1024;

/// Whether the dtype description contains an object type anywhere, including inside structured
/// dtypes such as `[('a', '|O')]`. `np.load` unpickles the data section of any such array.
fn npy_header_has_object(header: &str) -> bool {
    // NumPy never writes escapes here; `'\x4f'` is just `'O'` to its literal parser.
    if header.contains('\\') {
        return true;
    }
    NPY_STRING_RE.captures_iter(header).any(|c| {
        let whole = c.get(0).unwrap();
        let text = c.get(1).or(c.get(2)).map_or("", |m| m.as_str());
        if !NPY_OBJECT_TYPE_RE.is_match(text) {
            return false;
        }
        // `('O', '<f4')` names a field "O"; `('O', (2,))` and `'O'` elsewhere are types.
        let names_field = header[..whole.start()].trim_end().ends_with('(')
            && header[whole.end()..]
                .trim_start()
                .strip_prefix(',')
                .is_some_and(|r| r.trim_start().starts_with(['\'', '"', '[']));
        !names_field
    })
}

/// Scan a NumPy `.npy` stream for object dtypes, which embed a pickle in the data section.
pub fn scan_npy_reader<R: BufRead>(mut r: R, location: &str) -> ScanOutcome {
    let mut out = ScanOutcome::default();
    let is_npy = r.fill_buf().is_ok_and(|b| b.starts_with(b"\x93NUMPY"));
    if !is_npy {
        // np.load(allow_pickle=True) falls back to a plain pickle when the magic is missing.
        out.merge(scan_pickle_reader(r, location).into_outcome());
        return out;
    }
    let header = (|| -> std::io::Result<Vec<u8>> {
        let mut pre = [0u8; 8];
        r.read_exact(&mut pre)?;
        let len = if pre[6] == 1 {
            r.read_u16::<LittleEndian>()? as usize
        } else {
            r.read_u32::<LittleEndian>()? as usize
        };
        if len > MAX_NPY_HEADER {
            return Err(std::io::Error::other("header too large"));
        }
        let mut h = vec![0u8; len];
        r.read_exact(&mut h)?;
        Ok(h)
    })();
    let header = match header {
        Ok(h) => String::from_utf8_lossy(&h).into_owned(),
        Err(e) => {
            out.gap(
                location,
                format!("NumPy header could not be read ({})", e),
                format!("NumPy 头部无法读取（{}）", e),
            );
            return out;
        }
    };

    if npy_header_has_object(&header) {
        out.findings.push(
            Finding::new(
                "WSCAN-NPY-001",
                Severity::High,
                Category::ArbitraryCodeExecution,
                "NumPy array uses object dtype (embeds Pickle payload)",
                "NumPy .npy file declares dtype='O', which requires allow_pickle=True and embeds arbitrary Python Pickle bytecode.",
                location,
            )
            .with_zh(
                "NumPy 文件使用 object 类型（内嵌 Pickle 载荷）",
                "NumPy .npy 声明了 dtype='O'，内部包含可触发任意代码执行的 Pickle 字节码。",
            )
            .with_evidence(header.trim()),
        );
        out.merge(scan_pickle_reader(r, location).into_outcome());
    }
    out
}

pub fn scan_npy_bytes(data: &[u8], location: &str) -> Vec<Finding> {
    scan_npy_reader(data, location).findings
}

pub fn scan_npy_file(path: &Path) -> Result<ScanOutcome> {
    let f = File::open(path).with_context(|| format!("Cannot open NPY: {}", path.display()))?;
    Ok(scan_npy_reader(BufReader::new(f), &path.display().to_string()))
}

/// Parse a Keras `config.json`; an unparsable one is a coverage gap, not a clean result.
pub fn scan_keras_config(raw: &[u8], location: &str) -> ScanOutcome {
    let mut out = ScanOutcome::default();
    let text = String::from_utf8_lossy(raw);
    if serde_json::from_str::<serde_json::Value>(&text).is_err() {
        out.gap(
            location,
            "config.json inside the archive is not valid JSON",
            "压缩包内的 config.json 不是合法 JSON",
        );
    }
    out.findings = scan_keras_config_json(&text, location);
    out
}

/// Scan Keras `config.json` (from `.keras` archive or standalone) for Lambda layers / custom code.
pub fn scan_keras_config_json(json_text: &str, location: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(val) = serde_json::from_str::<serde_json::Value>(json_text) else {
        return findings;
    };

    fn walk_keras(v: &serde_json::Value, location: &str, findings: &mut Vec<Finding>) {
        match v {
            serde_json::Value::Object(map) => {
                if let Some(cls) = map.get("class_name").and_then(|c| c.as_str()) {
                    if cls == "Lambda" {
                        findings.push(
                            Finding::new(
                                "WSCAN-KERAS-001",
                                Severity::Critical,
                                Category::ArbitraryCodeExecution,
                                "Keras Lambda layer detected (arbitrary Python code execution)",
                                "Keras model defines a `Lambda` layer which serializes arbitrary Python bytecode (marshal/base64) executed upon model load.",
                                location,
                            )
                            .with_zh(
                                "检测到 Keras Lambda 层（可导致任意 Python 代码执行）",
                                "Keras 模型包含 Lambda 层，其中常嵌入序列化的 Python 字节码，加载模型时会直接执行。",
                            )
                            .with_evidence(format!("class_name: Lambda, config: {}", map.get("config").map(|c| c.to_string()).unwrap_or_default()))
                            .with_remediation(
                                "Load Keras models with safe_mode=True and reject untrusted Lambda layers.",
                                "请始终使用 safe_mode=True 加载 Keras 模型，并拒绝包含不可信 Lambda 层的文件。",
                            ),
                        );
                    }
                }
                if let Some(module) = map.get("module").and_then(|m| m.as_str()) {
                    let dangerous = ["os", "subprocess", "builtins", "sys", "eval", "exec", "ctypes"];
                    let top = module.split('.').next().unwrap_or(module);
                    if dangerous.contains(&top) {
                        findings.push(
                            Finding::new(
                                "WSCAN-KERAS-002",
                                Severity::Critical,
                                Category::ArbitraryCodeExecution,
                                "Keras config references dangerous Python module",
                                format!("Keras configuration references module '{}'.", module),
                                location,
                            )
                            .with_zh(
                                "Keras 配置引用了高危 Python 模块",
                                format!("Keras 配置中引用了高危模块 '{}'。", module),
                            )
                            .with_evidence(module),
                        );
                    }
                }
                for child in map.values() {
                    walk_keras(child, location, findings);
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr {
                    walk_keras(item, location, findings);
                }
            }
            _ => {}
        }
    }

    walk_keras(&val, location, &mut findings);
    findings
}

static H5_LAMBDA_RE: Lazy<BytesRegex> = Lazy::new(|| {
    // The second alternative catches JSON escapes such as "L\u0061mbda".
    BytesRegex::new(r#"(?-u)"class_name"\s*:\s*"(?:Lambda"|[A-Za-z]*\\u00)"#).unwrap()
});
static H5_CODE_RES: Lazy<Vec<(&'static str, BytesRegex)>> = Lazy::new(|| {
    [
        ("os.system", r"(?-u)os\.system"),
        ("subprocess.Popen", r"(?-u)subprocess\.Popen"),
        ("__import__", r"(?-u)__import__"),
        ("eval(", r"(?-u)\beval\("),
    ]
    .into_iter()
    .map(|(m, re)| (m, BytesRegex::new(re).unwrap()))
    .collect()
});

/// Scan HDF5 (.h5 / .hdf5) Keras models for embedded Lambda layers or dangerous code strings.
pub fn scan_hdf5_reader<R: Read>(mut r: R, loc: &str) -> std::io::Result<Vec<Finding>> {
    let mut patterns: Vec<&BytesRegex> = vec![&H5_LAMBDA_RE];
    patterns.extend(H5_CODE_RES.iter().map(|(_, re)| re));
    let hits = scan_stream_for(&mut r, &patterns, u64::MAX)?;

    let mut findings = Vec::new();
    if let Some((off, _)) = &hits[0] {
        findings.push(
            Finding::new(
                "WSCAN-H5-001",
                Severity::Critical,
                Category::ArbitraryCodeExecution,
                "Keras HDF5 model contains a Lambda layer",
                "HDF5 model_config attribute defines a Keras `Lambda` layer which executes embedded Python bytecode on load.",
                loc,
            )
            .with_zh(
                "Keras HDF5 模型包含 Lambda 层（代码执行风险）",
                "HDF5 模型的 model_config 属性包含 Keras Lambda 层，加载时可能执行内嵌 Python 字节码。",
            )
            .with_offset(*off)
            .with_evidence("class_name: Lambda")
            .with_remediation(
                "Reject untrusted .h5 models with Lambda layers or convert weights to safetensors.",
                "拒绝加载含 Lambda 层的不可信 .h5 模型，建议仅提取纯权重或改用 safetensors。",
            ),
        );
    }
    for ((marker, _), hit) in H5_CODE_RES.iter().zip(&hits[1..]) {
        if let Some((off, _)) = hit {
            findings.push(
                Finding::new(
                    "WSCAN-H5-002",
                    Severity::High,
                    Category::ArbitraryCodeExecution,
                    "Suspicious Python execution payload in HDF5 file",
                    format!("Python execution marker '{}' found in HDF5 content", marker),
                    loc,
                )
                .with_zh(
                    "HDF5 文件中检测到可疑 Python 执行代码特征",
                    format!("在 HDF5 内容中发现可疑调用特征 '{}'。", marker),
                )
                .with_offset(*off)
                .with_evidence(*marker),
            );
        }
    }
    Ok(findings)
}

pub fn scan_hdf5_file(path: &Path) -> Result<Vec<Finding>> {
    let f = File::open(path).with_context(|| format!("Cannot open HDF5: {}", path.display()))?;
    Ok(scan_hdf5_reader(f, &path.display().to_string())?)
}

type DangerousOp = (&'static str, Severity, &'static str, &'static str);
const DANGEROUS_TF_OPS: &[DangerousOp] = &[
    ("PyFunc", Severity::Critical, "TensorFlow PyFunc arbitrary Python execution op", "TensorFlow 计算图包含 PyFunc 算子，加载/推理时可执行任意 Python 代码"),
    ("PyFuncStateless", Severity::Critical, "TensorFlow PyFuncStateless arbitrary Python execution op", "TensorFlow 计算图包含 PyFuncStateless 算子，可执行任意 Python 代码"),
    ("EagerPyFunc", Severity::Critical, "TensorFlow EagerPyFunc arbitrary Python execution op", "TensorFlow 计算图包含 EagerPyFunc 算子，可执行任意 Python 代码"),
    ("WriteFile", Severity::Critical, "TensorFlow WriteFile arbitrary file write op", "TensorFlow 计算图包含 WriteFile 算子，可向宿主机写入任意文件"),
    ("ReadFile", Severity::High, "TensorFlow ReadFile local file read op", "TensorFlow 计算图包含 ReadFile 算子，可读取宿主机本地文件"),
    ("MatchingFiles", Severity::Medium, "TensorFlow MatchingFiles filesystem enumeration op", "TensorFlow 计算图包含 MatchingFiles 算子，可枚举宿主机文件系统"),
];
static TF_OP_RES: Lazy<Vec<BytesRegex>> = Lazy::new(|| {
    DANGEROUS_TF_OPS
        .iter()
        // Protobuf string: length byte followed by the op name.
        .map(|(op, ..)| BytesRegex::new(&format!(r"(?-u)\x{:02x}{}", op.len(), op)).unwrap())
        .collect()
});

/// Scan TensorFlow SavedModel (`saved_model.pb`) for dangerous graph ops.
pub fn scan_saved_model_reader<R: Read>(mut r: R, location: &str) -> std::io::Result<Vec<Finding>> {
    let patterns: Vec<&BytesRegex> = TF_OP_RES.iter().collect();
    let hits = scan_stream_for(&mut r, &patterns, u64::MAX)?;
    Ok(DANGEROUS_TF_OPS
        .iter()
        .zip(hits)
        .filter_map(|((op, sev, title, zh), hit)| {
            let (off, _) = hit?;
            Some(
                Finding::new(
                    "WSCAN-TF-001",
                    *sev,
                    Category::ArbitraryCodeExecution,
                    *title,
                    format!("SavedModel protobuf contains dangerous TensorFlow operation `{}`.", op),
                    location,
                )
                .with_zh(format!("TensorFlow SavedModel 包含高危算子 {}", op), *zh)
                .with_offset(off)
                .with_evidence(*op),
            )
        })
        .collect())
}

pub fn scan_saved_model_file(path: &Path) -> Result<Vec<Finding>> {
    let f = File::open(path)
        .with_context(|| format!("Cannot open SavedModel: {}", path.display()))?;
    Ok(scan_saved_model_reader(f, &path.display().to_string())?)
}

#[cfg(test)]
mod tests {
    use super::npy_header_has_object;

    #[test]
    fn object_dtypes_are_found_wherever_they_hide() {
        for h in [
            "{'descr': '|O', 'fortran_order': False}",
            "{'descr': 'O', }",
            "{'descr': 'object', }",
            "{'descr': [('a', '|O')], }",
            "{'descr': [('x', '<f4'), ('b', [('c', 'O8')])], }",
            "{'descr': [('a', ('|O', (2,)))], }",
            r"{'descr': '\x4f', }",
        ] {
            assert!(npy_header_has_object(h), "{h}");
        }
        for h in ["{'descr': '<f4', }", "{'descr': [('O', '<f4')], }", "{'descr': [('a', '|S8')], }"] {
            assert!(!npy_header_has_object(h), "{h}");
        }
    }
}
