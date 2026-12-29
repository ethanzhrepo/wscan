use crate::model::{Lang, ScanReport, Severity};
use colored::Colorize;
use serde_json::json;

fn verdict_display(verdict: &str, lang: Lang) -> String {
    let label = match (verdict, lang) {
        ("MALICIOUS", Lang::Bi) => "MALICIOUS / 恶意",
        ("MALICIOUS", Lang::Zh) => "MALICIOUS（恶意）",
        ("DANGEROUS", Lang::Bi) => "DANGEROUS / 高危",
        ("DANGEROUS", Lang::Zh) => "DANGEROUS（高危）",
        ("SUSPICIOUS", Lang::Bi) => "SUSPICIOUS / 可疑",
        ("SUSPICIOUS", Lang::Zh) => "SUSPICIOUS（可疑）",
        ("INCOMPLETE", Lang::Bi) => "INCOMPLETE / 未完整扫描",
        ("INCOMPLETE", Lang::Zh) => "INCOMPLETE（未完整扫描，不代表安全）",
        ("CLEAN", Lang::Bi) => "CLEAN / 安全",
        ("CLEAN", Lang::Zh) => "CLEAN（安全）",
        _ => verdict,
    };

    match verdict {
        "MALICIOUS" => label.bold().on_red().white().to_string(),
        "DANGEROUS" => label.bold().red().to_string(),
        "SUSPICIOUS" | "INCOMPLETE" => label.bold().yellow().to_string(),
        _ => label.bold().green().to_string(),
    }
}

fn render_unscanned(report: &ScanReport, lang: Lang) -> String {
    const MAX_SHOWN: usize = 20;
    if report.unscanned.is_empty() {
        return String::new();
    }
    let n = report.unscanned.len();
    let title = match lang {
        Lang::En => format!("  ⚠ {} item(s) NOT fully scanned (this is not a clean result)", n),
        Lang::Zh => format!("  ⚠ {} 项内容未能完整扫描（不代表安全）", n),
        Lang::Bi => format!(
            "  ⚠ {} item(s) NOT fully scanned / {} 项内容未能完整扫描（不代表安全）",
            n, n
        ),
    };
    let mut out = format!("{}\n", title.yellow().bold());
    for u in report.unscanned.iter().take(MAX_SHOWN) {
        let reason = match (lang, &u.reason_zh) {
            (Lang::Zh, Some(zh)) => zh.clone(),
            (Lang::Bi, Some(zh)) => format!("{} / {}", u.reason, zh),
            _ => u.reason.clone(),
        };
        out.push_str(&format!("    • {}: {}\n", u.location, reason));
    }
    if n > MAX_SHOWN {
        out.push_str(&format!("    … +{}\n", n - MAX_SHOWN));
    }
    out
}

pub fn render_text(report: &ScanReport, lang: Lang) -> String {
    let mut out = String::new();
    let header_title = match lang {
        Lang::En => "wscan — AI Model Weight & Supply-Chain Security Report",
        Lang::Zh => "wscan — AI 模型权重与供应链安全扫描报告",
        Lang::Bi => "wscan — AI Model Security Report / AI 模型权重与供应链安全报告",
    };

    out.push_str(&format!("{}\n", "═".repeat(78).bright_black()));
    out.push_str(&format!("  {}\n", header_title.bold().bright_cyan()));
    out.push_str(&format!("{}\n", "═".repeat(78).bright_black()));

    let verdict_colored = verdict_display(&report.summary.verdict, lang);

    match lang {
        Lang::En => {
            out.push_str(&format!("  Target       : {}\n", report.target.bold()));
            out.push_str(&format!("  Files Scanned: {}\n", report.scanned_files.len()));
            out.push_str(&format!(
                "  Verdict      : {} (Risk Score: {}/100)\n",
                verdict_colored, report.summary.risk_score
            ));
            out.push_str(&format!(
                "  Findings     : {} critical, {} high, {} medium, {} low, {} info\n",
                report.summary.critical.to_string().red().bold(),
                report.summary.high.to_string().bright_red(),
                report.summary.medium.to_string().yellow(),
                report.summary.low.to_string().blue(),
                report.summary.info.to_string().bright_black(),
            ));
        }
        Lang::Zh => {
            out.push_str(&format!("  扫描目标 : {}\n", report.target.bold()));
            out.push_str(&format!("  文件数量 : {}\n", report.scanned_files.len()));
            out.push_str(&format!(
                "  安全结论 : {} (风险评分: {}/100)\n",
                verdict_colored, report.summary.risk_score
            ));
            out.push_str(&format!(
                "  发现问题 : {} 严重, {} 高危, {} 中危, {} 低危, {} 提示\n",
                report.summary.critical.to_string().red().bold(),
                report.summary.high.to_string().bright_red(),
                report.summary.medium.to_string().yellow(),
                report.summary.low.to_string().blue(),
                report.summary.info.to_string().bright_black(),
            ));
        }
        Lang::Bi => {
            out.push_str(&format!("  Target / 扫描目标   : {}\n", report.target.bold()));
            out.push_str(&format!("  Files / 文件数量    : {}\n", report.scanned_files.len()));
            out.push_str(&format!(
                "  Verdict / 安全结论  : {} (Risk Score / 风险评分: {}/100)\n",
                verdict_colored, report.summary.risk_score
            ));
            out.push_str(&format!(
                "  Findings / 发现问题 : {} critical(严重), {} high(高危), {} medium(中危), {} low(低危), {} info(提示)\n",
                report.summary.critical.to_string().red().bold(),
                report.summary.high.to_string().bright_red(),
                report.summary.medium.to_string().yellow(),
                report.summary.low.to_string().blue(),
                report.summary.info.to_string().bright_black(),
            ));
        }
    }

    if !report.metadata.is_empty() {
        out.push_str(&format!("{}\n", "─".repeat(78).bright_black()));
        let meta_label = match lang {
            Lang::En => "Metadata & Fingerprints",
            Lang::Zh => "元数据与指纹信息",
            Lang::Bi => "Metadata & Fingerprints / 元数据与指纹信息",
        };
        out.push_str(&format!("  {}\n", meta_label.bold()));
        for (k, v) in &report.metadata {
            let v_str = match v {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            out.push_str(&format!("    • {}: {}\n", k.bright_black(), v_str));
        }
    }

    out.push_str(&format!("{}\n", "─".repeat(78).bright_black()));

    out.push_str(&render_unscanned(report, lang));

    if report.findings.is_empty() && !report.unscanned.is_empty() {
        return out;
    }

    if report.findings.is_empty() {
        let clean_msg = match lang {
            Lang::En => "  ✔ No security issues detected.",
            Lang::Zh => "  ✔ 未发现安全风险。",
            Lang::Bi => "  ✔ No security issues detected. / 未发现安全风险。",
        };
        out.push_str(&format!("{}\n", clean_msg.green().bold()));
        return out;
    }

    for (idx, f) in report.findings.iter().enumerate() {
        let badge = match f.severity {
            Severity::Critical => format!("[{}]", f.severity.as_str()).on_red().white().bold().to_string(),
            Severity::High => format!("[{}]", f.severity.as_str()).red().bold().to_string(),
            Severity::Medium => format!("[{}]", f.severity.as_str()).yellow().bold().to_string(),
            Severity::Low => format!("[{}]", f.severity.as_str()).blue().bold().to_string(),
            Severity::Info => format!("[{}]", f.severity.as_str()).bright_black().to_string(),
        };

        match lang {
            Lang::Bi => {
                let title_line = match &f.title_zh {
                    Some(zh) if zh != &f.title => format!("{} / {}", f.title, zh),
                    _ => f.title.clone(),
                };
                out.push_str(&format!(
                    "\n{}. {} {} — {}\n",
                    idx + 1,
                    badge,
                    f.rule_id.bold(),
                    title_line.bold()
                ));
                out.push_str(&format!("   Category / 类别 : {}\n", f.category.label(lang)));
                out.push_str(&format!("   Location / 位置 : {}", f.location));
                if let Some(off) = f.offset {
                    out.push_str(&format!(" (offset / 偏移 0x{:x})", off));
                }
                out.push('\n');
                out.push_str(&format!("   Detail / 详情   : {}\n", f.description));
                if let Some(desc_zh) = &f.description_zh {
                    if desc_zh != &f.description {
                        out.push_str(&format!("                     {}\n", desc_zh));
                    }
                }
                if let Some(ev) = &f.evidence {
                    out.push_str(&format!("   Evidence / 证据 : {}\n", ev.bright_black()));
                }
                if let Some(rem) = &f.remediation {
                    out.push_str(&format!("   Fix / 建议      : {}\n", rem.cyan()));
                    if let Some(rem_zh) = &f.remediation_zh {
                        if rem_zh != rem {
                            out.push_str(&format!("                     {}\n", rem_zh.cyan()));
                        }
                    }
                }
            }
            Lang::En => {
                out.push_str(&format!(
                    "\n{}. {} {} — {}\n",
                    idx + 1,
                    badge,
                    f.rule_id.bold(),
                    f.localized_title(lang).bold()
                ));
                out.push_str(&format!("   Category : {}\n", f.category.label(lang)));
                out.push_str(&format!("   Location : {}", f.location));
                if let Some(off) = f.offset {
                    out.push_str(&format!(" (offset 0x{:x})", off));
                }
                out.push('\n');
                out.push_str(&format!("   Detail   : {}\n", f.localized_description(lang)));
                if let Some(ev) = &f.evidence {
                    out.push_str(&format!("   Evidence : {}\n", ev.bright_black()));
                }
                if let Some(rem) = f.localized_remediation(lang) {
                    out.push_str(&format!("   Fix      : {}\n", rem.cyan()));
                }
            }
            Lang::Zh => {
                out.push_str(&format!(
                    "\n{}. {} {} — {}\n",
                    idx + 1,
                    badge,
                    f.rule_id.bold(),
                    f.localized_title(lang).bold()
                ));
                out.push_str(&format!("   风险类别 : {}\n", f.category.label(lang)));
                out.push_str(&format!("   位置     : {}", f.location));
                if let Some(off) = f.offset {
                    out.push_str(&format!(" (偏移 0x{:x})", off));
                }
                out.push('\n');
                out.push_str(&format!("   详情     : {}\n", f.localized_description(lang)));
                if let Some(ev) = &f.evidence {
                    out.push_str(&format!("   证据     : {}\n", ev.bright_black()));
                }
                if let Some(rem) = f.localized_remediation(lang) {
                    out.push_str(&format!("   建议     : {}\n", rem.cyan()));
                }
            }
        }
    }

    out.push('\n');
    out
}

pub fn render_json(report: &ScanReport) -> anyhow::Result<String> {
    Ok(serde_json::to_string_pretty(report)?)
}

pub fn render_sarif(report: &ScanReport) -> anyhow::Result<String> {
    let mut rules_map = std::collections::BTreeMap::new();
    let mut results = Vec::new();

    for f in &report.findings {
        let short_desc = match &f.title_zh {
            Some(zh) if zh != &f.title => format!("{} / {}", f.title, zh),
            _ => f.title.clone(),
        };
        let full_desc = match &f.description_zh {
            Some(zh) if zh != &f.description => format!("{} | {}", f.description, zh),
            _ => f.description.clone(),
        };

        rules_map.entry(f.rule_id.clone()).or_insert_with(|| {
            json!({
                "id": f.rule_id,
                "name": f.title,
                "shortDescription": { "text": short_desc },
                "fullDescription": { "text": full_desc },
                "defaultConfiguration": {
                    "level": f.severity.sarif_level()
                },
                "properties": {
                    "tags": [format!("{:?}", f.category), f.severity.as_str()],
                    "title_zh": f.title_zh,
                    "description_zh": f.description_zh
                }
            })
        });

        let mut msg = full_desc;
        if let Some(ev) = &f.evidence {
            msg.push_str(&format!(" | Evidence: {}", ev));
        }

        results.push(json!({
            "ruleId": f.rule_id,
            "level": f.severity.sarif_level(),
            "message": { "text": msg },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": f.location }
                }
            }]
        }));
    }

    if !report.unscanned.is_empty() {
        rules_map.insert(
            "WSCAN-COVERAGE".to_string(),
            json!({
                "id": "WSCAN-COVERAGE",
                "name": "Content not fully scanned",
                "shortDescription": { "text": "Content not fully scanned / 内容未完整扫描" },
                "defaultConfiguration": { "level": "warning" }
            }),
        );
        for u in &report.unscanned {
            let text = match &u.reason_zh {
                Some(zh) => format!("{} | {}", u.reason, zh),
                None => u.reason.clone(),
            };
            results.push(json!({
                "ruleId": "WSCAN-COVERAGE",
                "level": "warning",
                "message": { "text": text },
                "locations": [{
                    "physicalLocation": { "artifactLocation": { "uri": u.location } }
                }]
            }));
        }
    }

    let sarif = json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": report.tool,
                    "version": report.version,
                    "informationUri": "https://github.com/wscan/wscan",
                    "rules": rules_map.into_values().collect::<Vec<_>>()
                }
            },
            "results": results
        }]
    });

    Ok(serde_json::to_string_pretty(&sarif)?)
}
