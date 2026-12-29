//! A remote file as a seekable reader, backed by HTTP Range requests.

use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, RANGE};
use std::io::{self, Read, Seek, SeekFrom};

const MIN_FETCH: u64 = 64 * 1024;
const MAX_FETCH: u64 = 8 * 1024 * 1024;
const KEPT_SEGMENTS: usize = 6;
/// Limits per file. Hitting one surfaces as a read error, which the caller reports as a gap.
const MAX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_REQUESTS: u32 = 400;

pub struct HttpFile<'a> {
    client: &'a Client,
    url: String,
    token: Option<&'a str>,
    size: u64,
    pos: u64,
    segments: Vec<(u64, Vec<u8>)>,
    next_fetch: u64,
    fetched: u64,
    requests: u32,
}

impl<'a> HttpFile<'a> {
    /// Open a remote file. The first request also determines its size.
    pub fn open(client: &'a Client, url: String, token: Option<&'a str>) -> io::Result<Self> {
        let mut f = Self {
            client,
            url,
            token,
            size: u64::MAX,
            pos: 0,
            segments: Vec::new(),
            next_fetch: MIN_FETCH,
            fetched: 0,
            requests: 0,
        };
        f.fetch(0)?;
        Ok(f)
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    fn fetch(&mut self, start: u64) -> io::Result<()> {
        if self.fetched >= MAX_BYTES || self.requests >= MAX_REQUESTS {
            return Err(io::Error::other("remote read budget exhausted; scan a local copy instead"));
        }
        // Grow the window while reading sequentially, shrink it again after a jump.
        let sequential = self
            .segments
            .last()
            .is_some_and(|(s, d)| s + d.len() as u64 == start);
        self.next_fetch = if sequential {
            (self.next_fetch * 2).min(MAX_FETCH)
        } else {
            MIN_FETCH
        };
        let end = start.saturating_add(self.next_fetch).min(self.size) - 1;

        let mut req = self.client.get(&self.url).header(RANGE, format!("bytes={}-{}", start, end));
        if let Some(t) = self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {}", t));
        }
        let resp = req.send().map_err(io::Error::other)?;
        self.requests += 1;
        // Later reads go straight to the storage host. It must not receive the Hub token.
        if resp.status().is_success() && resp.url().as_str() != self.url {
            let same_host = reqwest::Url::parse(&self.url)
                .is_ok_and(|u| u.host_str() == resp.url().host_str());
            if !same_host {
                self.token = None;
            }
            self.url = resp.url().to_string();
        }
        let status = resp.status().as_u16();
        let total = resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.rsplit('/').next())
            .and_then(|n| n.parse::<u64>().ok());
        match (status, total) {
            (206, Some(n)) => self.size = n,
            // Range past the end of an empty file
            (416, _) if start == 0 => {
                self.size = 0;
                return Ok(());
            }
            // Small files may be served whole
            (200, _) if start == 0 => match resp.content_length() {
                Some(n) if n <= MAX_FETCH => self.size = n,
                _ => return Err(io::Error::other("server does not support range requests")),
            },
            _ => return Err(io::Error::other(format!("HTTP {}", status))),
        }
        let mut data = Vec::new();
        resp.take(MAX_FETCH).read_to_end(&mut data)?;
        if data.is_empty() && self.size > start {
            return Err(io::Error::other("server returned an empty range"));
        }
        self.fetched += data.len() as u64;
        if self.segments.len() == KEPT_SEGMENTS {
            self.segments.remove(0);
        }
        self.segments.push((start, data));
        Ok(())
    }
}

impl Read for HttpFile<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.size || buf.is_empty() {
            return Ok(0);
        }
        let holds = |(s, d): &(u64, Vec<u8>), pos: u64| *s <= pos && pos < s + d.len() as u64;
        if !self.segments.iter().any(|s| holds(s, self.pos)) {
            self.fetch(self.pos)?;
        }
        let Some((start, data)) = self.segments.iter().rev().find(|s| holds(s, self.pos)) else {
            return Err(io::Error::other("server returned an unexpected range"));
        };
        let from = &data[(self.pos - start) as usize..];
        let n = from.len().min(buf.len());
        buf[..n].copy_from_slice(&from[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for HttpFile<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(d) => self.size.checked_add_signed(d),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
        };
        self.pos = target.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek out of range"))?;
        Ok(self.pos)
    }
}
