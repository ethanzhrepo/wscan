pub mod content;
mod http;
pub mod huggingface;
pub mod local;
pub mod ollama;

use anyhow::Result;
use std::path::Path;
use wscan_core::{ScanOptions, ScanReport};

/// Unified entrypoint: dispatches `hf://...`, `https://huggingface.co/...`, `ollama://...`, or local path.
pub fn scan_target(target: &str, opts: &ScanOptions) -> Result<ScanReport> {
    if target.starts_with("hf://")
        || target.starts_with("https://huggingface.co/")
        || target.starts_with("http://huggingface.co/")
    {
        huggingface::scan_hf_repo(target, opts)
    } else if target.starts_with("ollama://") {
        ollama::scan_ollama_model(target, opts)
    } else {
        local::scan_local_path(Path::new(target), opts)
    }
}
