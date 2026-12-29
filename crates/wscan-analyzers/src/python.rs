//! Static audit of Python files shipped with a model (`trust_remote_code`).
//!
//! Rules run on code with comments and string contents blanked out, so documentation examples do
//! not trigger them. This is pattern matching, not a sandbox: a determined author can still hide
//! behaviour, which is why any `auto_map` is reported regardless of what these rules find.

use once_cell::sync::Lazy;
use regex::Regex;
use wscan_core::{apply_custom_rules, Category, CustomRule, Finding, RuleScope, Severity};

const OS_CALLS: &str = r"(?:system|popen\w*|exec[lv]\w*|spawn\w*|posix_spawn\w*|startfile)";
const SUBPROCESS_CALLS: &str = r"(?:Popen|run|call|check_output|check_call|getoutput|getstatusoutput)";
const CTYPES_CALLS: &str = r"(?:CDLL|PyDLL|WinDLL|OleDLL|cdll|windll|pythonapi)";

macro_rules! re {
    ($name:ident, $($pat:expr),+ $(,)?) => {
        static $name: Lazy<Regex> = Lazy::new(|| Regex::new(&[$($pat),+].concat()).unwrap());
    };
}

re!(EVAL_RE, r"(?m)(?:^|[^\w.])((?:eval|exec|execfile|__import__)\s*\()");
re!(
    CALL_RE,
    r"\b(?:os|posix|nt)\s*\.\s*", OS_CALLS, r"\b|\bsubprocess\s*\.\s*", SUBPROCESS_CALLS,
    r"\b|\bctypes\s*\.\s*", CTYPES_CALLS,
    r"\b|\bpty\s*\.\s*spawn\b|\bwebbrowser\s*\.\s*open|\brunpy\s*\.\s*run_|\bcommands\s*\.\s*getoutput\b",
);
re!(
    REFLECTION_RE,
    r"\b(?:getattr|vars)\s*\(\s*(?:os|posix|subprocess|builtins|__builtins__|importlib)\b",
    r"|\b(?:os|subprocess|builtins)\s*\.\s*__dict__\b|\b(?:builtins|__builtins__)\s*[.\[]",
    r"|\.\s*__(?:subclasses|globals|builtins)__\b",
);
re!(FROM_RE, r"\bfrom\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n;]+)");
re!(IMPORT_RE, r"(?m)(?:^|[;:])[ \t]*import\s+([^\n;]+)");
re!(SYS_MODULES_RE, r"\b(?:sys\s*\.\s*modules\s*\[|import_module\s*\(|__import__\s*\()\s*");
re!(LITERAL_MODULE_RE, r#"^[rRbBuU]*['"]+([\w.]+)['"]"#);
re!(
    OBFUSCATION_RE,
    r"\b(?:b64decode|b32decode|b85decode|a85decode|unhexlify)\b|\bzlib\s*\.\s*decompress|\bcodecs\s*\.\s*decode",
    r"|\bmarshal\s*\.\s*loads?|\bpickle\s*\.\s*loads?\b|\bdill\s*\.\s*loads?\b|\bcloudpickle\s*\.\s*loads?\b",
);
re!(COMPILE_RE, r"(?m)(?:^|[^\w.])(compile\s*\()");
re!(
    NETWORK_RE,
    r"\burllib\s*\.\s*request\b|\brequests\s*\.\s*(?:get|post|put|patch|delete|request|Session)\b|\bhttpx\s*\.",
    r"|\bsocket\s*\.\s*(?:socket|create_connection)\b|\bhttp\s*\.\s*client\b|\baiohttp\b",
    r"|\bfrom\s+(?:requests|httpx|urllib3|socket|ftplib|smtplib|telnetlib|paramiko)\b",
);
re!(
    SECRET_RE,
    r"(?i:OPENAI_API_KEY|ANTHROPIC_API_KEY|HF_TOKEN|AWS_SECRET_ACCESS_KEY|GITHUB_TOKEN|/?\.ssh/|/?\.aws/|\bid_rsa\b)",
    r"|Login Data|\bCookies\b|wallet\.dat|\.gnupg/|/etc/shadow",
);
re!(CODING_RE, r"^[ \t\x0c]*#.*?coding[:=][ \t]*([-\w.]+)");

/// Replace comments and string contents with spaces, keeping every byte offset intact.
/// Returns None when the source cannot be tokenized, in which case the raw text must be used.
fn blank_literals(src: &str) -> Option<String> {
    let mut m = Masker { b: src.as_bytes(), out: src.as_bytes().to_vec(), i: 0 };
    m.code(false, 0)?;
    String::from_utf8(m.out).ok()
}

struct Masker<'a> {
    b: &'a [u8],
    out: Vec<u8>,
    i: usize,
}

impl Masker<'_> {
    fn blank(&mut self, from: usize, to: usize) {
        for c in &mut self.out[from..to] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    }

    fn code(&mut self, in_fstring: bool, depth: u8) -> Option<()> {
        if depth > 16 {
            return None;
        }
        let mut braces = 0usize;
        while let Some(&c) = self.b.get(self.i) {
            match c {
                // Inside an f-string field `#` can belong to a format spec, so it stays visible.
                b'#' if !in_fstring => {
                    let start = self.i;
                    while self.b.get(self.i).is_some_and(|c| *c != b'\n') {
                        self.i += 1;
                    }
                    self.blank(start, self.i);
                }
                b'\\' if self.b.get(self.i + 1) == Some(&b'\n') => {
                    self.out[self.i] = b' ';
                    self.out[self.i + 1] = b' ';
                    self.i += 2;
                }
                b'\'' | b'"' => {
                    let mut p = self.i;
                    while p > 0 && self.b[p - 1].is_ascii_alphanumeric() {
                        p -= 1;
                    }
                    let prefix = &self.b[p..self.i];
                    let is_f = prefix.len() <= 2
                        && prefix.iter().any(|c| matches!(c, b'f' | b'F' | b't' | b'T'));
                    self.string(c, is_f, depth)?;
                }
                b'{' if in_fstring => {
                    braces += 1;
                    self.i += 1;
                }
                b'}' if in_fstring => {
                    if braces == 0 {
                        return Some(());
                    }
                    braces -= 1;
                    self.i += 1;
                }
                _ => self.i += 1,
            }
        }
        (!in_fstring).then_some(())
    }

    fn string(&mut self, quote: u8, is_f: bool, depth: u8) -> Option<()> {
        let triple = self.b[self.i..].starts_with(&[quote; 3]);
        let width = if triple { 3 } else { 1 };
        self.i += width;
        let mut from = self.i;
        loop {
            let c = *self.b.get(self.i)?;
            if c == b'\\' {
                self.i += 2;
            } else if c == quote && (!triple || self.b[self.i..].starts_with(&[quote; 3])) {
                self.blank(from, self.i);
                self.i += width;
                return Some(());
            } else if c == b'\n' && !triple {
                return None;
            } else if is_f && c == b'{' {
                if self.b.get(self.i + 1) == Some(&b'{') {
                    self.i += 2;
                    continue;
                }
                self.blank(from, self.i);
                self.i += 1;
                self.code(true, depth + 1)?;
                from = self.i;
                self.i += 1;
            } else {
                self.i += 1;
            }
        }
    }
}

fn line_evidence(code: &str, at: usize) -> String {
    let start = code[..at].rfind('\n').map_or(0, |p| p + 1);
    let end = code[at..].find('\n').map_or(code.len(), |p| at + p);
    let line = code[..at].matches('\n').count() + 1;
    let text: String = code[start..end].trim().chars().take(200).collect();
    format!("line {}: {}", line, text)
}

fn executes_from_import(module: &str, names: &str) -> bool {
    let allowed = |n: &str| match module {
        "os" | "posix" | "nt" => Regex::new(&format!("^{}$", OS_CALLS)).unwrap().is_match(n),
        "subprocess" | "commands" | "pty" | "runpy" => true,
        "ctypes" => Regex::new(&format!("^{}$", CTYPES_CALLS)).unwrap().is_match(n),
        "builtins" => matches!(n, "eval" | "exec" | "compile" | "__import__" | "getattr"),
        _ => false,
    };
    names
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .filter_map(|n| n.split_whitespace().next())
        .any(allowed)
}

fn is_dangerous_module(m: &str) -> bool {
    matches!(
        m.split('.').next().unwrap_or(m),
        "os" | "posix" | "nt" | "subprocess" | "pty" | "ctypes" | "builtins" | "commands" | "runpy" | "socket" | "marshal"
    )
}

/// First place where the code can execute commands or evaluate generated code.
fn find_execution(raw: &str, code: &str) -> Option<usize> {
    let mut hits: Vec<usize> = Vec::new();
    hits.extend(CALL_RE.find(code).map(|m| m.start()));
    hits.extend(REFLECTION_RE.find(code).map(|m| m.start()));
    hits.extend(
        EVAL_RE
            .captures_iter(code)
            .filter_map(|c| c.get(1))
            .find(|m| !code[..m.start()].trim_end().ends_with("def"))
            .map(|m| m.start()),
    );
    hits.extend(
        FROM_RE
            .captures_iter(code)
            .find(|c| executes_from_import(&c[1], &c[2]))
            .map(|c| c.get(0).unwrap().start()),
    );
    hits.extend(
        SYS_MODULES_RE
            .find_iter(code)
            .find(|m| {
                LITERAL_MODULE_RE
                    .captures(&raw[m.end()..])
                    .is_some_and(|c| is_dangerous_module(&c[1]) && &c[1] != "os.path")
            })
            .map(|m| m.start()),
    );
    for c in IMPORT_RE.captures_iter(code) {
        for item in c[1].split(',') {
            let words: Vec<&str> = item.split_whitespace().collect();
            let [module, "as", alias] = words[..] else { continue };
            let calls = match module {
                "os" | "posix" | "nt" => OS_CALLS,
                "subprocess" => SUBPROCESS_CALLS,
                "ctypes" => CTYPES_CALLS,
                "builtins" | "pty" | "runpy" | "commands" => r"\w+",
                _ => continue,
            };
            let used = Regex::new(&format!(r"\b{}\s*\.\s*{}\b", regex::escape(alias), calls)).unwrap();
            hits.extend(used.find(code).map(|m| m.start()));
        }
    }
    hits.into_iter().min()
}

/// Letters that Python's identifier normalization silently turns into ASCII (`ｅｘｅｃ` → `exec`).
fn is_ascii_lookalike(c: char) -> bool {
    matches!(c as u32, 0xFF21..=0xFF3A | 0xFF41..=0xFF5A | 0xFF3F | 0x1D400..=0x1D7FF | 0x2100..=0x214F)
}

/// Audit a companion Python file (e.g. `modeling_*.py`, `tokenization_*.py`) shipped in a model repo.
pub fn analyze_python_code(raw: &str, location: &str, custom_rules: &[CustomRule]) -> Vec<Finding> {
    let mut findings = Vec::new();
    let masked = blank_literals(raw);
    let code = masked.as_deref().unwrap_or(raw);

    if let Some(at) = find_execution(raw, code) {
        let evidence = line_evidence(raw, at);
        findings.push(
            Finding::new(
                "WSCAN-PY-001",
                Severity::Critical,
                Category::ArbitraryCodeExecution,
                "Command/code execution primitive in companion Python script",
                "Companion model script can run commands or evaluate generated code. Loading with `trust_remote_code=True` will execute this automatically.",
                location,
            )
            .with_zh(
                "模型伴生 Python 脚本包含系统命令/任意代码执行调用",
                "脚本能够执行系统命令或动态生成的代码，一旦开启 `trust_remote_code=True` 加载模型将自动执行。",
            )
            .with_offset(at as u64)
            .with_evidence(evidence)
            .with_remediation(
                "Never set trust_remote_code=True on untrusted repositories without auditing every .py file.",
                "在完整审计所有伴生 .py 文件前，切勿开启 trust_remote_code=True。",
            ),
        );
    }

    let obfuscation = OBFUSCATION_RE
        .find(code)
        .map(|m| m.start())
        .or_else(|| {
            COMPILE_RE
                .captures_iter(code)
                .filter_map(|c| c.get(1))
                .find(|m| !code[..m.start()].trim_end().ends_with("def"))
                .map(|m| m.start())
        });
    if let Some(at) = obfuscation {
        findings.push(
            Finding::new(
                "WSCAN-PY-002",
                Severity::High,
                Category::SupplyChain,
                "Obfuscation or dynamic deserialization in companion Python script",
                "Script decodes or deserializes data at runtime, a technique often used to hide malicious payloads.",
                location,
            )
            .with_zh(
                "模型伴生 Python 脚本包含混淆解码或动态反序列化逻辑",
                "脚本在运行时解码或反序列化数据，常见于隐藏恶意代码载荷。",
            )
            .with_offset(at as u64)
            .with_evidence(line_evidence(raw, at)),
        );
    }

    if let Some(m) = NETWORK_RE.find(code) {
        findings.push(
            Finding::new(
                "WSCAN-PY-003",
                Severity::High,
                Category::SupplyChain,
                "Outbound network capability in companion Python script",
                "Modeling code should not make arbitrary outbound network requests.",
                location,
            )
            .with_zh(
                "模型伴生 Python 脚本包含主动外联网络请求",
                "正常模型前向推理代码不应发起自定义网络外联。",
            )
            .with_offset(m.start() as u64)
            .with_evidence(line_evidence(raw, m.start())),
        );
    }

    if let Some(m) = SECRET_RE.find(raw) {
        findings.push(
            Finding::new(
                "WSCAN-PY-004",
                Severity::Critical,
                Category::SupplyChain,
                "Credential / secret harvesting indicator in companion Python script",
                format!("Script references sensitive credential path or env var `{}`.", m.as_str()),
                location,
            )
            .with_zh(
                "模型伴生 Python 脚本疑似读取敏感密钥或浏览器凭证",
                format!("脚本引用了敏感环境变量或凭证路径 `{}`。", m.as_str()),
            )
            .with_offset(m.start() as u64)
            .with_evidence(line_evidence(raw, m.start())),
        );
    }

    let odd_encoding = raw.lines().take(2).find_map(|l| {
        let enc = CODING_RE.captures(l)?[1].to_ascii_lowercase().replace('_', "-");
        let plain = ["utf-8", "utf8", "utf-8-sig", "ascii", "us-ascii", "latin-1", "iso-8859-1"];
        (!plain.contains(&enc.as_str())).then_some(enc)
    });
    let lookalike = masked
        .as_deref()
        .and_then(|c| c.char_indices().find(|(_, ch)| is_ascii_lookalike(*ch)));
    if odd_encoding.is_some() || lookalike.is_some() {
        let evidence = match (&odd_encoding, lookalike) {
            (Some(e), _) => format!("source encoding: {}", e),
            (_, Some((at, _))) => line_evidence(raw, at),
            _ => String::new(),
        };
        findings.push(
            Finding::new(
                "WSCAN-PY-005",
                Severity::High,
                Category::SupplyChain,
                "Python source is disguised from reviewers and scanners",
                "The file uses an unusual source encoding or Unicode letters that Python silently converts to ASCII identifiers.",
                location,
            )
            .with_zh(
                "Python 源码存在针对审查和扫描的伪装",
                "文件使用了罕见的源码编码，或使用会被 Python 自动转换为 ASCII 标识符的特殊 Unicode 字母。",
            )
            .with_evidence(evidence),
        );
    }

    findings.extend(apply_custom_rules(custom_rules, RuleScope::Code, raw, location));
    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worst(code: &str) -> Option<Severity> {
        analyze_python_code(code, "t.py", &[]).iter().map(|f| f.severity).max()
    }

    #[test]
    fn execution_is_found_in_all_common_spellings() {
        for code in [
            "exec(\"import os\")",
            "exec ('x')",
            "eval(\"1\")",
            "__import__('os').system('id')",
            "from subprocess import run\nrun(['id'])",
            "from subprocess import (\n    Popen,\n)\n",
            "from os import path, system as s\ns('id')",
            "import subprocess as sp\nsp.run('id')",
            "import torch, os as o\no.popen('id')",
            "import os\nos.\\\n  system('id')",
            "getattr(os, 'sys' + 'tem')('id')",
            "import sys\nsys.modules['os'].system('id')",
            "import importlib\nimportlib.import_module('subprocess')",
            "x = f\"{d[\"#\"]}\"; os.system('id')",
            "x = f'{n:#x}'; os.system('id')",
            "print(f'{os.system(\"id\")}')",
            "import ctypes\nctypes.CDLL('x.so')",
        ] {
            assert_eq!(worst(code), Some(Severity::Critical), "{code}");
        }
        assert_eq!(worst("# -*- coding: utf-7 -*-\n"), Some(Severity::High));
        assert_eq!(worst("ｅxec = 1\n"), Some(Severity::High));
    }

    #[test]
    fn ordinary_modeling_code_is_silent() {
        for code in [
            "model.eval()\n",
            "class M:\n    def eval(self):\n        return self\n",
            "import re\np = re.compile('x')\nf = torch.compile(m)\n",
            "def f():\n    \"\"\"Example:\n    >>> import requests\n    >>> requests.get(url)\n    >>> os.system('x')\n    \"\"\"\n",
            "# os.system('id')\nimport os\nos.path.join('a')\nos.environ.get('X')\n",
            "from os import path, environ\n",
            "importlib.import_module('.modeling', __package__)\n",
        ] {
            assert_eq!(worst(code), None, "{code}");
        }
    }
}
