use crate::model::{Category, Finding, Severity};
use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleScope {
    Template,
    Code,
    Metadata,
    Any,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomRule {
    pub id: String,
    pub severity: Severity,
    pub category: Category,
    pub scope: RuleScope,
    pub pattern: String,
    pub title: String,
    #[serde(default)]
    pub title_zh: Option<String>,
    pub description: String,
    #[serde(default)]
    pub description_zh: Option<String>,
    #[serde(default)]
    pub remediation: Option<String>,
    #[serde(default)]
    pub remediation_zh: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulePack {
    #[serde(default)]
    pub rules: Vec<CustomRule>,
}

impl RulePack {
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read custom rule file: {}", path.display()))?;
        let pack: RulePack = toml::from_str(&content)
            .with_context(|| format!("Failed to parse TOML rules in: {}", path.display()))?;
        // Validate regexes eagerly
        for r in &pack.rules {
            Regex::new(&r.pattern)
                .with_context(|| format!("Invalid regex in rule {}: {}", r.id, r.pattern))?;
        }
        Ok(pack)
    }
}

pub fn apply_custom_rules(
    rules: &[CustomRule],
    scope: RuleScope,
    text: &str,
    location: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    for rule in rules {
        if rule.scope != RuleScope::Any && rule.scope != scope {
            continue;
        }
        if let Ok(re) = Regex::new(&rule.pattern) {
            if let Some(mat) = re.find(text) {
                let mut f = Finding::new(
                    &rule.id,
                    rule.severity,
                    rule.category,
                    &rule.title,
                    &rule.description,
                    location,
                )
                .with_evidence(mat.as_str());
                if let (Some(t), Some(d)) = (&rule.title_zh, &rule.description_zh) {
                    f = f.with_zh(t, d);
                }
                if let Some(rem) = &rule.remediation {
                    f = f.with_remediation(
                        rem,
                        rule.remediation_zh.as_deref().unwrap_or(rem),
                    );
                }
                findings.push(f);
            }
        }
    }
    findings
}
