//! Static, never-executing interpreter for Python pickle streams (protocols 0..=5).
//!
//! It mirrors the stack, MARK and memo semantics of CPython's unpickler exactly, because any
//! divergence lets an attacker show the scanner a different import than Python performs. Where the
//! stream cannot be followed, the scan reports a coverage gap instead of silently succeeding.

use crate::pickle_globals::{classify_global, GlobalClass};
use crate::stream::scan_stream_for;
use anyhow::{Context, Result};
use once_cell::sync::Lazy;
use regex::bytes::Regex as BytesRegex;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;
use std::rc::Rc;
use wscan_core::{Category, Finding, ScanOutcome, Severity, Unscanned};

pub use crate::archive::{scan_zip_model_archive, scan_zip_reader};

const MAX_OPS: u64 = 500_000_000;
const MAX_LINE: usize = 16 * 1024 * 1024;
/// Strings longer than this cannot be module or attribute names; they are skipped, not stored.
const MAX_TRACKED_STR: u64 = 64 * 1024;
const MAX_NESTED_PAYLOAD: u64 = 64 * 1024 * 1024;
const MAX_NESTING: u8 = 4;
const MAX_REPORTED_IMPORTS: usize = 300;
/// `torch.save(..., _use_new_zipfile_serialization=False)` starts with this integer.
const TORCH_LEGACY_MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];
/// magic, protocol version, sys_info, object, storage keys; raw tensor bytes follow.
const TORCH_LEGACY_STREAMS: usize = 5;

/// Encoded forms of `<dangerous module> <callable>`, used only on bytes the interpreter cannot follow.
static RAW_PAYLOAD_RE: Lazy<BytesRegex> = Lazy::new(|| {
    BytesRegex::new(concat!(
        r"(?s-u)(?:c|i|\x8c.|X.{4})",
        r"(?:os|posix|nt|subprocess|builtins|__builtin__|pty|runpy|importlib|sys|commands)",
        r"(?:\n|(?:\x94|q.|r.{4})?(?:\x8c.|X.{4}))",
        r"(?:system|popen|Popen|run|call|check_output|check_call|eval|exec|execv|execve|spawn|",
        r"__import__|getattr|import_module|getoutput|run_path|run_module)"
    ))
    .unwrap()
});

#[derive(Debug, Clone)]
enum Val {
    Str(Rc<str>),
    Global,
    TorchMagic,
    Other,
}

#[derive(Debug, Clone, Default)]
pub struct PickleScanResult {
    pub protocol: Option<u8>,
    pub imports: Vec<(String, String)>,
    pub has_reduce: bool,
    pub has_build: bool,
    pub has_ext: bool,
    pub has_persid: bool,
    /// Complete pickle streams interpreted up to their STOP opcode.
    pub streams: usize,
    pub findings: Vec<Finding>,
    pub unscanned: Vec<Unscanned>,
}

impl PickleScanResult {
    pub fn into_outcome(self) -> ScanOutcome {
        ScanOutcome {
            findings: self.findings,
            unscanned: self.unscanned,
        }
    }

    /// Whether the bytes really behaved like a pickle, as opposed to text that happens to parse.
    pub fn is_convincing(&self) -> bool {
        let named = self.imports.iter().any(|(m, n)| {
            let ident = |s: &str| {
                !s.is_empty()
                    && s.chars()
                        .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
            };
            ident(m) && ident(n)
        });
        (self.streams > 0 && self.protocol.is_some())
            || (named && (self.streams > 0 || self.has_reduce))
    }
}

#[derive(Debug)]
enum Stop {
    /// Input ended (cleanly only if no opcode had been read yet).
    Eof,
    Malformed(String),
    Limit(&'static str),
    Io(io::Error),
}

impl From<io::Error> for Stop {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Stop::Eof
        } else {
            Stop::Io(e)
        }
    }
}

impl Stop {
    fn describe(&self) -> String {
        match self {
            Stop::Eof => "unexpected end of data".into(),
            Stop::Malformed(m) => m.clone(),
            Stop::Limit(m) => (*m).into(),
            Stop::Io(e) => format!("read error: {}", e),
        }
    }
}

type Step<T> = std::result::Result<T, Stop>;

struct Input<R> {
    inner: R,
    pos: u64,
}

impl<R: BufRead> Input<R> {
    fn at_eof(&mut self) -> Step<bool> {
        Ok(self.inner.fill_buf()?.is_empty())
    }

    fn array<const N: usize>(&mut self) -> Step<[u8; N]> {
        let mut b = [0u8; N];
        self.inner.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }

    fn u8(&mut self) -> Step<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Step<u64> {
        Ok(u32::from_le_bytes(self.array()?) as u64)
    }

    fn u64(&mut self) -> Step<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn bytes(&mut self, n: u64) -> Step<Vec<u8>> {
        let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
        let got = self.inner.by_ref().take(n).read_to_end(&mut v)? as u64;
        self.pos += got;
        if got < n {
            return Err(Stop::Eof);
        }
        Ok(v)
    }

    fn skip(&mut self, n: u64) -> Step<()> {
        let got = io::copy(&mut self.inner.by_ref().take(n), &mut io::sink())?;
        self.pos += got;
        if got < n {
            return Err(Stop::Eof);
        }
        Ok(())
    }

    fn line(&mut self) -> Step<Vec<u8>> {
        let mut v = Vec::new();
        let got = self
            .inner
            .by_ref()
            .take(MAX_LINE as u64)
            .read_until(b'\n', &mut v)?;
        self.pos += got as u64;
        if v.pop() != Some(b'\n') {
            return Err(if got == MAX_LINE {
                Stop::Limit("text opcode argument is too long")
            } else {
                Stop::Eof
            });
        }
        Ok(v)
    }
}

fn text(bytes: &[u8]) -> Val {
    Val::Str(String::from_utf8_lossy(bytes).into())
}

/// Decode backslash escapes the way CPython does for `S` (string-escape) and `V` (raw-unicode-escape).
fn unescape(raw: &[u8], unicode_only: bool) -> String {
    let s = String::from_utf8_lossy(raw);
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    let hex = |it: &mut std::iter::Peekable<std::str::Chars>, n: usize| -> Option<char> {
        let mut v = 0u32;
        for _ in 0..n {
            v = v * 16 + it.next()?.to_digit(16)?;
        }
        char::from_u32(v)
    };
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('u') if unicode_only => out.extend(hex(&mut it, 4)),
            Some('U') if unicode_only => out.extend(hex(&mut it, 8)),
            Some(other) if unicode_only => {
                out.push('\\');
                out.push(other);
            }
            Some('x') => out.extend(hex(&mut it, 2)),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(d) if d.is_digit(8) => {
                let mut v = d.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match it.peek().and_then(|c| c.to_digit(8)) {
                        Some(n) => {
                            v = v * 8 + n;
                            it.next();
                        }
                        None => break,
                    }
                }
                out.extend(char::from_u32(v));
            }
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

struct Scanner<'a> {
    location: &'a str,
    depth: u8,
    /// Only decide whether the input is a pickle; do not search undecodable remainders.
    probe: bool,
    seen: HashSet<(String, String)>,
    library_classes: Vec<String>,
    dynamic_global: Option<u64>,
    build_on_global: Option<u64>,
    result: PickleScanResult,
}

impl<'a> Scanner<'a> {
    fn new(location: &'a str, depth: u8) -> Self {
        Self {
            location,
            depth,
            probe: false,
            seen: HashSet::new(),
            library_classes: Vec::new(),
            dynamic_global: None,
            build_on_global: None,
            result: PickleScanResult::default(),
        }
    }

    fn gap(&mut self, reason: String, zh: String) {
        self.result.unscanned.push(Unscanned {
            location: self.location.to_string(),
            reason,
            reason_zh: Some(zh),
        });
    }

    fn import(&mut self, module: &str, name: &str, offset: u64) {
        let key = (module.to_string(), name.to_string());
        if !self.seen.insert(key.clone()) {
            return;
        }
        let class = classify_global(module, name);
        let critical = matches!(class, GlobalClass::Flagged { severity: Severity::Critical, .. });
        if self.result.imports.len() >= MAX_REPORTED_IMPORTS && !critical {
            return;
        }
        self.result.imports.push(key);

        let (severity, title, zh) = match class {
            GlobalClass::Safe => return,
            GlobalClass::LibraryClass => {
                self.library_classes.push(format!("{}.{}", module, name));
                return;
            }
            GlobalClass::Flagged { severity, title, zh } => (severity, title, zh),
        };
        let rule_id = match severity {
            Severity::Critical => "WSCAN-PKL-001",
            Severity::High => "WSCAN-PKL-004",
            _ => "WSCAN-PKL-005",
        };
        self.result.findings.push(
            Finding::new(
                rule_id,
                severity,
                Category::ArbitraryCodeExecution,
                title,
                format!(
                    "Pickle imports `{}.{}` which can execute arbitrary code during deserialization.",
                    module, name
                ),
                self.location,
            )
            .with_zh(
                format!("Pickle 危险导入：{}.{}", module, name),
                format!("{}（导入符号：{}.{}）。", zh, module, name),
            )
            .with_offset(offset)
            .with_evidence(format!("{}.{}", module, name))
            .with_remediation(
                "Do not load this checkpoint with torch.load() or pickle.load(). Prefer verified .safetensors weights.",
                "切勿使用 torch.load() 或 pickle.load() 加载此文件，请改用官方校验过的 .safetensors 权重。",
            ),
        );
    }

    /// Embedded bytes may themselves be a pickle or archive that a loader will open.
    fn binary_argument<R: BufRead>(&mut self, input: &mut Input<R>, n: u64) -> Step<Val> {
        if self.depth < MAX_NESTING && (16..=MAX_NESTED_PAYLOAD).contains(&n) {
            let head: [u8; 2] = input.array()?;
            let is_pickle = head[0] == 0x80 && head[1] <= 5;
            let is_zip = &head == b"PK";
            if is_pickle || is_zip {
                let mut buf = head.to_vec();
                buf.extend(input.bytes(n - 2)?);
                let loc = format!("{}#embedded@0x{:x}", self.location, input.pos - n);
                let findings = if is_zip {
                    let len = buf.len() as u64;
                    scan_zip_reader(io::Cursor::new(buf), len, &loc)
                        .map(|o| o.findings)
                        .unwrap_or_default()
                } else {
                    scan_nested(&buf[..], &loc, self.depth + 1).findings
                };
                self.result
                    .findings
                    .extend(findings.into_iter().filter(|f| f.severity >= Severity::High));
            } else {
                input.skip(n - 2)?;
            }
        } else {
            input.skip(n)?;
        }
        Ok(Val::Other)
    }

    fn string_argument<R: BufRead>(&mut self, input: &mut Input<R>, n: u64) -> Step<Val> {
        if n > MAX_TRACKED_STR {
            input.skip(n)?;
            return Ok(Val::Other);
        }
        Ok(text(&input.bytes(n)?))
    }

    /// Interpret one pickle up to STOP. Returns the value left on top of the stack.
    fn stream<R: BufRead>(&mut self, input: &mut Input<R>) -> Step<Val> {
        let mut stack: Vec<Val> = Vec::new();
        let mut meta: Vec<Vec<Val>> = Vec::new();
        let mut memo: HashMap<u64, Val> = HashMap::new();

        macro_rules! pop {
            () => {
                stack
                    .pop()
                    .ok_or_else(|| Stop::Malformed("pickle stack underflow".into()))?
            };
        }
        macro_rules! pop_mark {
            () => {{
                let below = meta
                    .pop()
                    .ok_or_else(|| Stop::Malformed("pickle MARK not found".into()))?;
                stack = below;
            }};
        }
        macro_rules! top {
            () => {
                stack
                    .last()
                    .cloned()
                    .ok_or_else(|| Stop::Malformed("pickle stack underflow".into()))?
            };
        }
        macro_rules! recall {
            ($idx:expr) => {
                memo.get(&$idx)
                    .cloned()
                    .ok_or_else(|| Stop::Malformed("pickle memo key not found".into()))?
            };
        }

        for _ in 0..MAX_OPS {
            let pos = input.pos;
            let op = input.u8()?;
            match op {
                b'.' => return Ok(pop!()),
                0x80 => {
                    let p = input.u8()?;
                    if p > 5 {
                        return Err(Stop::Malformed(format!("unsupported pickle protocol {}", p)));
                    }
                    self.result.protocol = Some(p);
                }
                0x95 => {
                    input.u64()?;
                }

                // --- strings
                b'S' => {
                    let l = input.line()?;
                    let l = l.trim_ascii();
                    let inner = if l.len() >= 2 && (l[0] == b'\'' || l[0] == b'"') {
                        &l[1..l.len() - 1]
                    } else {
                        l
                    };
                    stack.push(Val::Str(unescape(inner, false).into()));
                }
                b'V' => {
                    let l = input.line()?;
                    stack.push(Val::Str(unescape(&l, true).into()));
                }
                b'U' | 0x8c => {
                    let n = input.u8()? as u64;
                    let v = self.string_argument(input, n)?;
                    stack.push(v);
                }
                b'T' | b'X' => {
                    let n = input.u32()?;
                    let v = self.string_argument(input, n)?;
                    stack.push(v);
                }
                0x8d => {
                    let n = input.u64()?;
                    let v = self.string_argument(input, n)?;
                    stack.push(v);
                }

                // --- bytes
                b'C' => {
                    let n = input.u8()? as u64;
                    let v = self.binary_argument(input, n)?;
                    stack.push(v);
                }
                b'B' => {
                    let n = input.u32()?;
                    let v = self.binary_argument(input, n)?;
                    stack.push(v);
                }
                0x8e | 0x96 => {
                    let n = input.u64()?;
                    let v = self.binary_argument(input, n)?;
                    stack.push(v);
                }
                0x97 => stack.push(Val::Other), // NEXT_BUFFER
                0x98 => {
                    top!(); // READONLY_BUFFER
                }

                // --- imports and calls
                b'c' | b'i' => {
                    let module = String::from_utf8_lossy(&input.line()?).into_owned();
                    let name = String::from_utf8_lossy(&input.line()?).into_owned();
                    self.import(module.trim_end_matches('\r'), name.trim_end_matches('\r'), pos);
                    if op == b'i' {
                        pop_mark!();
                        self.result.has_reduce = true;
                        stack.push(Val::Other);
                    } else {
                        stack.push(Val::Global);
                    }
                }
                0x93 => {
                    let name = pop!();
                    let module = pop!();
                    match (&module, &name) {
                        (Val::Str(m), Val::Str(n)) => self.import(m, n, pos),
                        _ => {
                            self.dynamic_global.get_or_insert(pos);
                        }
                    }
                    stack.push(Val::Global);
                }
                b'R' => {
                    self.result.has_reduce = true;
                    pop!();
                    pop!();
                    stack.push(Val::Other);
                }
                0x81 => {
                    self.result.has_reduce = true;
                    pop!();
                    pop!();
                    stack.push(Val::Other);
                }
                0x92 => {
                    self.result.has_reduce = true;
                    pop!();
                    pop!();
                    pop!();
                    stack.push(Val::Other);
                }
                b'o' => {
                    top!(); // the class itself sits right above the MARK
                    pop_mark!();
                    self.result.has_reduce = true;
                    stack.push(Val::Other);
                }
                b'b' => {
                    self.result.has_build = true;
                    pop!();
                    // State is normally applied to an instance. Applied to an imported class or
                    // module it overwrites that object's attributes for the whole process.
                    if let Val::Global = top!() {
                        self.build_on_global.get_or_insert(pos);
                    }
                }
                0x82 => {
                    input.u8()?;
                    self.result.has_ext = true;
                    stack.push(Val::Other);
                }
                0x83 => {
                    input.array::<2>()?;
                    self.result.has_ext = true;
                    stack.push(Val::Other);
                }
                0x84 => {
                    input.u32()?;
                    self.result.has_ext = true;
                    stack.push(Val::Other);
                }
                b'P' => {
                    input.line()?;
                    self.result.has_persid = true;
                    stack.push(Val::Other);
                }
                b'Q' => {
                    pop!();
                    self.result.has_persid = true;
                    stack.push(Val::Other);
                }

                // --- memo
                0x94 => {
                    let v = top!();
                    memo.insert(memo.len() as u64, v);
                }
                b'q' => {
                    let i = input.u8()? as u64;
                    memo.insert(i, top!());
                }
                b'r' => {
                    let i = input.u32()?;
                    memo.insert(i, top!());
                }
                b'p' => {
                    let i = ascii_index(&input.line()?)?;
                    memo.insert(i, top!());
                }
                b'h' => {
                    let i = input.u8()? as u64;
                    stack.push(recall!(i));
                }
                b'j' => {
                    let i = input.u32()?;
                    stack.push(recall!(i));
                }
                b'g' => {
                    let i = ascii_index(&input.line()?)?;
                    stack.push(recall!(i));
                }

                // --- numbers and constants
                b'K' => {
                    input.u8()?;
                    stack.push(Val::Other);
                }
                b'M' => {
                    input.array::<2>()?;
                    stack.push(Val::Other);
                }
                b'J' => {
                    input.u32()?;
                    stack.push(Val::Other);
                }
                b'G' => {
                    input.u64()?;
                    stack.push(Val::Other);
                }
                0x8a => {
                    let n = input.u8()? as u64;
                    let is_magic = input.bytes(n)? == TORCH_LEGACY_MAGIC;
                    stack.push(if is_magic { Val::TorchMagic } else { Val::Other });
                }
                0x8b => {
                    let n = input.u32()?;
                    input.skip(n)?;
                    stack.push(Val::Other);
                }
                b'I' | b'F' | b'L' => {
                    input.line()?;
                    stack.push(Val::Other);
                }
                b'N' | 0x88 | 0x89 | b')' | b']' | b'}' | 0x8f => stack.push(Val::Other),

                // --- stack and containers
                b'(' => meta.push(std::mem::take(&mut stack)),
                b'0' => {
                    if stack.pop().is_none() {
                        pop_mark!();
                    }
                }
                b'1' => {
                    pop_mark!();
                }
                b'2' => {
                    let v = top!();
                    stack.push(v);
                }
                b't' | b'l' | b'd' | 0x91 => {
                    pop_mark!();
                    stack.push(Val::Other);
                }
                b'a' => {
                    pop!();
                    top!();
                }
                b's' => {
                    pop!();
                    pop!();
                    top!();
                }
                b'e' | b'u' | 0x90 => {
                    pop_mark!();
                    top!();
                }
                0x85..=0x87 => {
                    for _ in 0..(op - 0x84) {
                        pop!();
                    }
                    stack.push(Val::Other);
                }
                other => {
                    return Err(Stop::Malformed(format!(
                        "invalid pickle opcode 0x{:02x} at offset 0x{:x}",
                        other, pos
                    )));
                }
            }
        }
        Err(Stop::Limit("pickle exceeds the opcode limit"))
    }

    /// Interpret every consecutive pickle in the input, not only the first one.
    fn run<R: BufRead>(&mut self, inner: R) {
        let mut input = Input { inner, pos: 0 };
        let mut torch_legacy = false;
        loop {
            let start = input.pos;
            match input.at_eof() {
                Ok(true) if self.result.streams > 0 => break,
                Ok(true) => {
                    self.gap("empty pickle".into(), "pickle 内容为空".into());
                    break;
                }
                Ok(false) => {}
                Err(e) => {
                    self.report_stop(&e, start);
                    break;
                }
            }
            match self.stream(&mut input) {
                Ok(value) => {
                    self.result.streams += 1;
                    if self.result.streams == 1 {
                        torch_legacy = matches!(value, Val::TorchMagic);
                    }
                    if torch_legacy && self.result.streams == TORCH_LEGACY_STREAMS {
                        break; // the rest is raw tensor storage
                    }
                }
                Err(stop) => {
                    self.report_stop(&stop, input.pos);
                    if !self.probe {
                        self.search_raw(&mut input);
                    }
                    break;
                }
            }
        }
        self.finish();
    }

    fn report_stop(&mut self, stop: &Stop, pos: u64) {
        if let Stop::Io(e) = stop {
            if e.to_string().contains("Invalid checksum") {
                self.result.findings.push(checksum_finding(self.location));
                return;
            }
        }
        let why = stop.describe();
        self.gap(
            format!("pickle could not be decoded past offset 0x{:x} ({})", pos, why),
            format!("pickle 在偏移 0x{:x} 之后无法继续解析（{}）", pos, why),
        );
    }

    /// Last resort for undecodable remainders (e.g. joblib's inline arrays): look for encoded imports.
    fn search_raw<R: BufRead>(&mut self, input: &mut Input<R>) {
        let base = input.pos;
        let hits = scan_stream_for(&mut input.inner, &[&*RAW_PAYLOAD_RE], u64::MAX);
        let Ok(hits) = hits else { return };
        if let Some((off, bytes)) = &hits[0] {
            let shown: String = String::from_utf8_lossy(bytes)
                .chars()
                .map(|c| if c.is_ascii_graphic() { c } else { '.' })
                .collect();
            self.result.findings.push(
                Finding::new(
                    "WSCAN-PKL-007",
                    Severity::Critical,
                    Category::ArbitraryCodeExecution,
                    "Encoded dangerous import in undecodable pickle data",
                    "Bytes after the decodable part of this pickle contain an encoded import of a code-execution primitive.",
                    self.location,
                )
                .with_zh(
                    "pickle 无法解析的部分中含有编码后的危险导入",
                    "在 pickle 可解析部分之后的字节中，发现了代码执行函数的导入编码。",
                )
                .with_offset(base + off)
                .with_evidence(shown),
            );
        }
    }

    fn finish(&mut self) {
        if let Some(pos) = self.dynamic_global {
            self.result.findings.push(
                Finding::new(
                    "WSCAN-PKL-002",
                    Severity::High,
                    Category::ArbitraryCodeExecution,
                    "Obfuscated dynamic STACK_GLOBAL in Pickle stream",
                    "Pickle stream executes STACK_GLOBAL with non-literal stack operands, commonly used to evade static import scanners.",
                    self.location,
                )
                .with_zh(
                    "Pickle 中存在混淆的动态 STACK_GLOBAL 调用",
                    "Pickle 字节码使用非字面量栈操作数调用 STACK_GLOBAL，常用于绕过静态模块黑名单检测。",
                )
                .with_offset(pos),
            );
        }
        if self.result.has_ext {
            self.result.findings.push(
                Finding::new(
                    "WSCAN-PKL-003",
                    Severity::High,
                    Category::ArbitraryCodeExecution,
                    "Pickle extension registry opcode (EXT1/EXT2/EXT4) detected",
                    "Extension opcodes invoke dynamically registered callables via copyreg._extension_registry.",
                    self.location,
                )
                .with_zh(
                    "Pickle 包含扩展注册表指令 (EXT1/EXT2/EXT4)",
                    "EXT 指令可通过全局扩展注册表间接调用代码，存在绕过风险。",
                ),
            );
        }
        if let Some(pos) = self.build_on_global {
            self.result.findings.push(
                Finding::new(
                    "WSCAN-PKL-008",
                    Severity::High,
                    Category::ArbitraryCodeExecution,
                    "Pickle overwrites attributes of an imported class or module",
                    "A BUILD opcode is applied directly to an imported object, which can replace its methods process-wide.",
                    self.location,
                )
                .with_zh(
                    "Pickle 直接改写了被导入的类或模块的属性",
                    "BUILD 指令直接作用在导入的对象上，可在整个进程内替换其方法。",
                )
                .with_offset(pos),
            );
        }
        if !self.library_classes.is_empty() {
            let n = self.library_classes.len();
            let shown = self.library_classes.iter().take(12).cloned().collect::<Vec<_>>();
            self.result.findings.push(
                Finding::new(
                    "WSCAN-PKL-006",
                    Severity::Low,
                    Category::SupplyChain,
                    "Pickle stores full library objects rather than plain tensors",
                    format!("{} class(es) from known ML libraries are instantiated on load; they are expected but not individually vetted.", n),
                    self.location,
                )
                .with_zh(
                    "Pickle 保存的是完整的库对象，而不只是张量",
                    format!("加载时会实例化 {} 个知名机器学习库中的类；属常见情况，但未逐个审核。", n),
                )
                .with_evidence(shown.join(", ")),
            );
        }
    }
}

fn ascii_index(line: &[u8]) -> Step<u64> {
    std::str::from_utf8(line)
        .ok()
        .and_then(|s| s.trim().trim_start_matches('+').replace('_', "").parse().ok())
        .ok_or_else(|| Stop::Malformed("invalid pickle memo index".into()))
}

pub(crate) fn checksum_finding(location: &str) -> Finding {
    Finding::new(
        "WSCAN-ZIP-005",
        Severity::High,
        Category::FormatVulnerability,
        "ZIP entry checksum mismatch",
        "The stored CRC does not match the content. PyTorch ignores this, while many scanners abort, so it is used to evade scanning.",
        location,
    )
    .with_zh(
        "ZIP 条目校验和不匹配",
        "条目的 CRC 与内容不符。PyTorch 会忽略该错误照常加载，而很多扫描器会直接中止，因此常被用来逃避扫描。",
    )
}

fn scan_nested<R: BufRead>(reader: R, location: &str, depth: u8) -> PickleScanResult {
    let mut s = Scanner::new(location, depth);
    s.run(reader);
    s.result
}

/// Cheaply test whether a file of unknown type is a pickle under an unfamiliar name.
pub fn probe_pickle<R: BufRead>(reader: R) -> bool {
    let mut s = Scanner::new("", MAX_NESTING);
    s.probe = true;
    s.run(reader);
    s.result.is_convincing()
}

/// Interpret every pickle in a buffered reader.
pub fn scan_pickle_reader<R: BufRead>(reader: R, location: &str) -> PickleScanResult {
    scan_nested(reader, location, 0)
}

pub fn scan_pickle_bytes(data: &[u8], location: &str) -> PickleScanResult {
    scan_pickle_reader(data, location)
}

/// Scan a raw Pickle file (.pkl / legacy .pt)
pub fn scan_pickle_file(path: &Path) -> Result<PickleScanResult> {
    let file = File::open(path)
        .with_context(|| format!("Cannot read pickle file: {}", path.display()))?;
    Ok(scan_pickle_reader(
        BufReader::with_capacity(1 << 20, file),
        &path.display().to_string(),
    ))
}

/// Decompress a gzip or zlib stream on the fly and interpret the pickle inside it.
pub fn scan_compressed_reader<R: BufRead>(mut reader: R, location: &str) -> ScanOutcome {
    const MAX_DECOMPRESSED: u64 = 8 * 1024 * 1024 * 1024;
    let is_gzip = reader.fill_buf().is_ok_and(|b| b.starts_with(b"\x1f\x8b"));
    let inner: Box<dyn Read> = if is_gzip {
        Box::new(flate2::bufread::MultiGzDecoder::new(reader).take(MAX_DECOMPRESSED))
    } else {
        Box::new(flate2::bufread::ZlibDecoder::new(reader).take(MAX_DECOMPRESSED))
    };
    scan_pickle_reader(BufReader::with_capacity(1 << 18, inner), location).into_outcome()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> Vec<u8> {
        let mut b = vec![0x8c, v.len() as u8];
        b.extend(v.as_bytes());
        b
    }

    fn worst(data: &[u8]) -> Option<Severity> {
        scan_pickle_bytes(data, "t").findings.iter().map(|f| f.severity).max()
    }

    #[test]
    fn follows_python_mark_semantics() {
        // "posix","system",MARK,"collections","OrderedDict",POP_MARK,STACK_GLOBAL => posix.system
        let mut p = vec![0x80, 4];
        p.extend(s("posix"));
        p.extend(s("system"));
        p.push(b'(');
        p.extend(s("collections"));
        p.extend(s("OrderedDict"));
        p.extend(b"1\x93.");
        assert_eq!(worst(&p), Some(Severity::Critical));

        // POP on an empty frame removes the MARK itself
        let mut p = vec![0x80, 4];
        p.extend(s("posix"));
        p.extend(b"(0");
        p.extend(s("system"));
        p.extend(b"\x93.");
        assert_eq!(worst(&p), Some(Severity::Critical));
    }

    #[test]
    fn memoize_index_counts_all_entries() {
        // BINPUT 0 "posix", then MEMOIZE must store "system" at index 1
        let mut p = vec![0x80, 4];
        p.extend(s("posix"));
        p.extend(b"q\x00");
        p.extend(s("system"));
        p.extend(b"\x9400h\x00h\x01\x93.");
        assert_eq!(worst(&p), Some(Severity::Critical));
    }

    #[test]
    fn decodes_escaped_text_strings() {
        assert_eq!(worst(b"V\\u0070osix\nVsystem\n\x93."), Some(Severity::Critical));
        assert_eq!(worst(b"S'\\x70osix'\nS'sys\\164em'\n\x93."), Some(Severity::Critical));
    }

    #[test]
    fn later_streams_and_nested_pickles_are_scanned() {
        assert_eq!(worst(b"\x80\x02N.\x80\x02cposix\nsystem\n."), Some(Severity::Critical));

        let inner = b"\x80\x02cposix\nsystem\nU\x02idR.";
        let mut p = vec![0x80, 4, b'C', inner.len() as u8];
        p.extend(inner);
        p.push(b'.');
        assert_eq!(worst(&p), Some(Severity::Critical));
    }

    #[test]
    fn undecodable_data_is_a_gap_and_still_searched() {
        let mut p = b"\x80\x04N.\xff\xff\xff".to_vec();
        assert!(!scan_pickle_bytes(&p, "t").unscanned.is_empty());
        p.extend(s("posix"));
        p.push(0x94);
        p.extend(s("system"));
        let r = scan_pickle_bytes(&p, "t");
        assert!(r.findings.iter().any(|f| f.rule_id == "WSCAN-PKL-007"));
    }

    #[test]
    fn plain_tensors_are_clean_and_complete() {
        let p = b"\x80\x02ccollections\nOrderedDict\n)R}X\x01\x00\x00\x00wK\x01sb.";
        let r = scan_pickle_bytes(p, "t");
        assert!(r.findings.is_empty(), "{:?}", r.findings);
        assert!(r.unscanned.is_empty(), "{:?}", r.unscanned);
    }

    #[test]
    fn text_is_not_mistaken_for_a_pickle() {
        for t in ["# Readme\ncool model\n", "cache\nbuild\n", "*.bin filter=lfs\n", "", "I am text\n."] {
            assert!(!probe_pickle(t.as_bytes()), "{t:?}");
        }
        assert!(probe_pickle(&b"cos\nsystem\n(Vid\ntR."[..]));
    }
}
