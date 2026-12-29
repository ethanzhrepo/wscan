use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

impl Severity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::Info => "INFO",
            Severity::Low => "LOW",
            Severity::Medium => "MEDIUM",
            Severity::High => "HIGH",
            Severity::Critical => "CRITICAL",
        }
    }

    pub fn sarif_level(&self) -> &'static str {
        match self {
            Severity::Critical | Severity::High => "error",
            Severity::Medium => "warning",
            Severity::Low | Severity::Info => "note",
        }
    }

    pub fn weight(&self) -> u32 {
        match self {
            Severity::Critical => 40,
            Severity::High => 20,
            Severity::Medium => 10,
            Severity::Low => 3,
            Severity::Info => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    TemplateInjection,
    PromptInjection,
    ArbitraryCodeExecution,
    BinaryPayload,
    SupplyChain,
    WeightAnomaly,
    FormatVulnerability,
    FileDisguise,
    SemanticAudit,
}

impl Category {
    pub fn label(&self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Category::TemplateInjection, Lang::En) => "Template Injection / SSTI",
            (Category::TemplateInjection, Lang::Zh) => "模板注入 / SSTI",
            (Category::TemplateInjection, Lang::Bi) => "Template Injection (模板注入 / SSTI)",
            (Category::PromptInjection, Lang::En) => "Prompt Injection / Agent Hijack",
            (Category::PromptInjection, Lang::Zh) => "提示词注入 / Agent 劫持",
            (Category::PromptInjection, Lang::Bi) => "Prompt Injection (提示词注入 / Agent 劫持)",
            (Category::ArbitraryCodeExecution, Lang::En) => "Arbitrary Code Execution",
            (Category::ArbitraryCodeExecution, Lang::Zh) => "任意代码执行",
            (Category::ArbitraryCodeExecution, Lang::Bi) => "Arbitrary Code Execution (任意代码执行)",
            (Category::BinaryPayload, Lang::En) => "Hidden Binary / Trailing Payload",
            (Category::BinaryPayload, Lang::Zh) => "隐藏二进制 / 尾部载荷",
            (Category::BinaryPayload, Lang::Bi) => "Hidden Binary Payload (隐藏二进制 / 尾部载荷)",
            (Category::SupplyChain, Lang::En) => "Supply Chain Risk",
            (Category::SupplyChain, Lang::Zh) => "供应链风险",
            (Category::SupplyChain, Lang::Bi) => "Supply Chain Risk (供应链风险)",
            (Category::WeightAnomaly, Lang::En) => "Weight Tensor Anomaly",
            (Category::WeightAnomaly, Lang::Zh) => "权重张量异常",
            (Category::WeightAnomaly, Lang::Bi) => "Weight Tensor Anomaly (权重张量异常)",
            (Category::FormatVulnerability, Lang::En) => "Format / Parser Vulnerability",
            (Category::FormatVulnerability, Lang::Zh) => "格式 / 解析器漏洞",
            (Category::FormatVulnerability, Lang::Bi) => "Format Vulnerability (格式 / 解析器漏洞)",
            (Category::FileDisguise, Lang::En) => "File Disguise / Polyglot",
            (Category::FileDisguise, Lang::Zh) => "文件伪装 / 多态文件",
            (Category::FileDisguise, Lang::Bi) => "File Disguise (文件伪装 / 多态文件)",
            (Category::SemanticAudit, Lang::En) => "Semantic LLM Audit",
            (Category::SemanticAudit, Lang::Zh) => "语义 LLM 审计",
            (Category::SemanticAudit, Lang::Bi) => "Semantic LLM Audit (语义 LLM 审计)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    Bi,
    En,
    Zh,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub rule_id: String,
    pub severity: Severity,
    pub category: Category,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title_zh: Option<String>,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description_zh: Option<String>,
    pub location: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remediation_zh: Option<String>,
}

impl Finding {
    pub fn new(
        rule_id: impl Into<String>,
        severity: Severity,
        category: Category,
        title: impl Into<String>,
        description: impl Into<String>,
        location: impl Into<String>,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            severity,
            category,
            title: title.into(),
            title_zh: None,
            description: description.into(),
            description_zh: None,
            location: location.into(),
            offset: None,
            evidence: None,
            remediation: None,
            remediation_zh: None,
        }
    }

    pub fn with_zh(
        mut self,
        title_zh: impl Into<String>,
        description_zh: impl Into<String>,
    ) -> Self {
        self.title_zh = Some(title_zh.into());
        self.description_zh = Some(description_zh.into());
        self
    }

    pub fn with_offset(mut self, offset: u64) -> Self {
        self.offset = Some(offset);
        self
    }

    pub fn with_evidence(mut self, evidence: impl Into<String>) -> Self {
        let s = evidence.into();
        let truncated = if s.chars().count() > 400 {
            let head: String = s.chars().take(400).collect();
            format!("{}... [truncated]", head)
        } else {
            s
        };
        self.evidence = Some(truncated);
        self
    }

    pub fn with_remediation(
        mut self,
        en: impl Into<String>,
        zh: impl Into<String>,
    ) -> Self {
        self.remediation = Some(en.into());
        self.remediation_zh = Some(zh.into());
        self
    }

    pub fn localized_title(&self, lang: Lang) -> &str {
        match lang {
            Lang::Zh => self.title_zh.as_deref().unwrap_or(&self.title),
            Lang::En | Lang::Bi => &self.title,
        }
    }

    pub fn localized_description(&self, lang: Lang) -> &str {
        match lang {
            Lang::Zh => self.description_zh.as_deref().unwrap_or(&self.description),
            Lang::En | Lang::Bi => &self.description,
        }
    }

    pub fn localized_remediation(&self, lang: Lang) -> Option<&str> {
        match lang {
            Lang::Zh => self
                .remediation_zh
                .as_deref()
                .or(self.remediation.as_deref()),
            Lang::En | Lang::Bi => self.remediation.as_deref(),
        }
    }
}

/// Content the scanner could not inspect. Any gap prevents a CLEAN verdict: "we did not look"
/// must never be reported as "nothing is wrong".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unscanned {
    pub location: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason_zh: Option<String>,
}

/// Findings plus coverage gaps produced by a single parser.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScanOutcome {
    pub findings: Vec<Finding>,
    pub unscanned: Vec<Unscanned>,
}

impl ScanOutcome {
    pub fn gap(
        &mut self,
        location: impl Into<String>,
        reason: impl Into<String>,
        reason_zh: impl Into<String>,
    ) {
        self.unscanned.push(Unscanned {
            location: location.into(),
            reason: reason.into(),
            reason_zh: Some(reason_zh.into()),
        });
    }

    pub fn merge(&mut self, other: ScanOutcome) {
        self.findings.extend(other.findings);
        self.unscanned.extend(other.unscanned);
    }
}

/// Raised when a parser must abort but has already established something worth reporting.
#[derive(Debug, Clone)]
pub struct ParseAborted {
    pub reason: String,
    pub findings: Vec<Finding>,
}

impl std::fmt::Display for ParseAborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for ParseAborted {}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ReportSummary {
    pub total: usize,
    pub critical: usize,
    pub high: usize,
    pub medium: usize,
    pub low: usize,
    pub info: usize,
    pub risk_score: u32,
    /// Number of items that could not be (fully) inspected.
    #[serde(default)]
    pub unscanned: usize,
    /// True only if something was scanned and nothing was skipped.
    #[serde(default)]
    pub complete: bool,
    pub verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanReport {
    pub tool: String,
    pub version: String,
    pub target: String,
    pub timestamp: DateTime<Utc>,
    pub scanned_files: Vec<String>,
    pub summary: ReportSummary,
    pub findings: Vec<Finding>,
    /// Items that could not be (fully) inspected.
    #[serde(default)]
    pub unscanned: Vec<Unscanned>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl ScanReport {
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            tool: "wscan".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            target: target.into(),
            timestamp: Utc::now(),
            scanned_files: Vec::new(),
            summary: ReportSummary::default(),
            findings: Vec::new(),
            unscanned: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn add_file(&mut self, path: impl Into<String>) {
        self.scanned_files.push(path.into());
    }

    pub fn add_finding(&mut self, finding: Finding) {
        self.findings.push(finding);
    }

    pub fn extend_findings(&mut self, findings: impl IntoIterator<Item = Finding>) {
        self.findings.extend(findings);
    }

    pub fn add_unscanned(
        &mut self,
        location: impl Into<String>,
        reason: impl Into<String>,
        reason_zh: impl Into<String>,
    ) {
        self.unscanned.push(Unscanned {
            location: location.into(),
            reason: reason.into(),
            reason_zh: Some(reason_zh.into()),
        });
    }

    pub fn absorb(&mut self, outcome: ScanOutcome) {
        self.findings.extend(outcome.findings);
        self.unscanned.extend(outcome.unscanned);
    }

    pub fn finalize(&mut self) {
        if self.scanned_files.is_empty() && self.unscanned.is_empty() {
            self.add_unscanned(
                self.target.clone(),
                "No files were found to scan",
                "没有找到任何可扫描的文件",
            );
        }
        let mut seen = std::collections::HashSet::new();
        self.unscanned
            .retain(|u| seen.insert((u.location.clone(), u.reason.clone())));

        // Sort findings from most severe to least severe, then by rule_id
        self.findings.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| a.rule_id.cmp(&b.rule_id))
                .then_with(|| a.location.cmp(&b.location))
        });

        let mut summary = ReportSummary::default();
        summary.total = self.findings.len();
        let mut raw_score: u32 = 0;

        for f in &self.findings {
            match f.severity {
                Severity::Critical => summary.critical += 1,
                Severity::High => summary.high += 1,
                Severity::Medium => summary.medium += 1,
                Severity::Low => summary.low += 1,
                Severity::Info => summary.info += 1,
            }
            raw_score = raw_score.saturating_add(f.severity.weight());
        }

        summary.risk_score = raw_score.min(100);
        summary.unscanned = self.unscanned.len();
        summary.complete = self.unscanned.is_empty();
        summary.verdict = if summary.critical > 0 {
            "MALICIOUS".to_string()
        } else if summary.high > 0 {
            "DANGEROUS".to_string()
        } else if summary.medium > 0 {
            "SUSPICIOUS".to_string()
        } else if !self.unscanned.is_empty() {
            "INCOMPLETE".to_string()
        } else {
            "CLEAN".to_string()
        };

        self.summary = summary;
    }

    pub fn max_severity(&self) -> Option<Severity> {
        self.findings.iter().map(|f| f.severity).max()
    }
}

#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub lang: Lang,
    pub check_weights: bool,
    pub llm_audit: bool,
    pub llm_api_base: Option<String>,
    pub llm_api_key: Option<String>,
    pub llm_model: Option<String>,
    pub hf_token: Option<String>,
    pub baseline_template: Option<String>,
    pub custom_rules: Vec<crate::rules::CustomRule>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            lang: Lang::Bi,
            check_weights: true,
            llm_audit: false,
            llm_api_base: None,
            llm_api_key: None,
            llm_model: None,
            hf_token: None,
            baseline_template: None,
            custom_rules: Vec::new(),
        }
    }
}
