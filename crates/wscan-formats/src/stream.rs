//! Constant-memory helpers for inspecting files of any size.

use regex::bytes::Regex;
use std::io::{self, Read};

const CHUNK: usize = 1 << 20;
/// Longest match that is guaranteed to be found across a chunk boundary.
const OVERLAP: usize = 4096;

pub type Hit = Option<(u64, Vec<u8>)>;

/// Return the first match (offset, bytes) of each pattern within the first `limit` bytes.
pub fn scan_stream_for<R: Read>(
    reader: &mut R,
    patterns: &[&Regex],
    limit: u64,
) -> io::Result<Vec<Hit>> {
    let mut hits: Vec<Hit> = vec![None; patterns.len()];
    let mut reader = reader.take(limit);
    let mut buf: Vec<u8> = Vec::with_capacity(CHUNK + OVERLAP);
    let mut base = 0u64;
    loop {
        let got = reader.by_ref().take(CHUNK as u64).read_to_end(&mut buf)?;
        for (hit, re) in hits.iter_mut().zip(patterns) {
            if hit.is_none() {
                *hit = re
                    .find(&buf)
                    .map(|m| (base + m.start() as u64, m.as_bytes().to_vec()));
            }
        }
        if got == 0 || hits.iter().all(Option::is_some) {
            return Ok(hits);
        }
        let drop = buf.len().saturating_sub(OVERLAP);
        buf.drain(..drop);
        base += drop as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_matches_across_chunk_boundaries() {
        let mut data = vec![0u8; CHUNK * 2 + 100];
        data[CHUNK - 3..CHUNK + 3].copy_from_slice(b"needle");
        let re = Regex::new("needle").unwrap();
        let missing = Regex::new("absent").unwrap();
        let hits = scan_stream_for(&mut &data[..], &[&re, &missing], u64::MAX).unwrap();
        assert_eq!(hits[0].as_ref().unwrap().0, (CHUNK - 3) as u64);
        assert!(hits[1].is_none());
    }
}
