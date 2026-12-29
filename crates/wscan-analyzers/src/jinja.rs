//! Minimal Jinja2 lexer: separates what a template *executes* from what it *prints*.
//!
//! String literals are decoded and adjacent ones joined, so `'\x5f\x5fglo' ~ 'bals__'` is seen as
//! the `__globals__` that Jinja2 evaluates.

/// A piece of template output in source order, with the control tags that surround it.
#[derive(Debug, PartialEq)]
pub enum Piece {
    /// Literal text the model will see (static text or a string constant).
    Text(String),
    /// Body of an `if` / `elif` tag.
    Condition(String),
    /// `else`, `endif`: the text that follows is no longer guarded by the last condition.
    EndCondition,
}

#[derive(Debug, Default)]
pub struct Template {
    /// Normalized expressions and statements, one per line, with decoded literals in place.
    pub code: String,
    /// Decoded, joined string constants.
    pub literals: Vec<String>,
    pub pieces: Vec<Piece>,
}

impl Template {
    /// Everything the template can print, joined with spaces.
    pub fn text(&self) -> String {
        join_text(self.pieces.iter())
    }

    /// Each condition together with the text it guards.
    pub fn guarded(&self) -> impl Iterator<Item = (&str, String)> {
        self.pieces.iter().enumerate().filter_map(|(i, p)| {
            let Piece::Condition(cond) = p else { return None };
            let body = self.pieces[i + 1..]
                .iter()
                .take_while(|p| matches!(p, Piece::Text(_)));
            Some((cond.as_str(), join_text(body)))
        })
    }
}

fn join_text<'a>(pieces: impl Iterator<Item = &'a Piece>) -> String {
    let mut out = String::new();
    for p in pieces {
        if let Piece::Text(t) = p {
            out.push_str(t);
            out.push(' ');
        }
    }
    out
}

fn decode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut it = raw.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(e) = it.next() else { break };
        let digits = match e {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            'n' => {
                out.push('\n');
                continue;
            }
            't' | 'r' => {
                out.push(' ');
                continue;
            }
            '0'..='7' => {
                let mut v = e.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match it.peek().and_then(|c| c.to_digit(8)) {
                        Some(d) => {
                            v = v * 8 + d;
                            it.next();
                        }
                        None => break,
                    }
                }
                out.extend(char::from_u32(v));
                continue;
            }
            other => {
                out.push(other);
                continue;
            }
        };
        let mut v = 0u32;
        for _ in 0..digits {
            match it.peek().and_then(|c| c.to_digit(16)) {
                Some(d) => {
                    v = v.wrapping_mul(16).wrapping_add(d);
                    it.next();
                }
                None => break,
            }
        }
        out.extend(char::from_u32(v));
    }
    out
}

/// Lex the inside of a tag. Returns the byte length consumed including the closing delimiter.
fn lex_tag(src: &str, close: &str) -> (String, Vec<String>, usize) {
    let mut code = String::new();
    let mut literals: Vec<String> = Vec::new();
    // Set right after a literal: position in `code` where that literal's closing quote sits.
    let mut joinable: Option<usize> = None;
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        if rest.starts_with(close) {
            return (code, literals, i + close.len());
        }
        let c = rest.chars().next().unwrap();
        if matches!(c, '\'' | '"' | '`') {
            let mut end = None;
            let mut esc = false;
            for (k, ch) in rest.char_indices().skip(1) {
                if esc {
                    esc = false;
                } else if ch == '\\' && c != '`' {
                    esc = true;
                } else if ch == c {
                    end = Some(k);
                    break;
                }
            }
            let Some(end) = end else {
                code.push(c);
                i += c.len_utf8();
                continue;
            };
            let value = decode(&rest[1..end]);
            let glue = joinable.is_some_and(|p| {
                matches!(code[p + 1..].trim(), "" | "+" | "~")
            });
            if let (true, Some(p), Some(last)) = (glue, joinable, literals.last_mut()) {
                last.push_str(&value);
                code.truncate(p);
                code.push_str(&value);
            } else {
                code.push('\'');
                code.push_str(&value);
                literals.push(value);
            }
            joinable = Some(code.len());
            code.push('\'');
            i += end + 1;
            continue;
        }
        if !(c.is_whitespace() || matches!(c, '+' | '~')) {
            joinable = None;
        }
        code.push(c);
        i += c.len_utf8();
    }
    (code, literals, src.len())
}

pub fn parse(src: &str) -> Template {
    let mut t = Template::default();
    let mut rest = src;
    let push_text = |t: &mut Template, s: &str| {
        if !s.trim().is_empty() {
            t.pieces.push(Piece::Text(s.to_string()));
        }
    };
    while let Some(at) = rest
        .match_indices('{')
        .map(|(i, _)| i)
        .find(|i| matches!(rest.as_bytes().get(i + 1), Some(b'{' | b'%' | b'#')))
    {
        push_text(&mut t, &rest[..at]);
        let kind = rest.as_bytes()[at + 1];
        let body = &rest[at + 2..];
        if kind == b'#' {
            rest = body.find("#}").map_or("", |e| &body[e + 2..]);
            continue;
        }
        let (code, literals, used) = lex_tag(body, if kind == b'{' { "}}" } else { "%}" });
        rest = &body[used..];
        let stmt = code
            .trim()
            .trim_start_matches(['-', '+'])
            .trim_end_matches(['-', '+'])
            .trim()
            .to_string();
        t.code.push_str(&stmt);
        t.code.push('\n');

        let word = stmt.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("");
        if kind == b'%' && word == "raw" {
            let end = rest.find("endraw").unwrap_or(rest.len());
            push_text(&mut t, rest[..end].trim_end_matches(['{', '%', '-', '+', ' ']));
            rest = rest[end..].find("%}").map_or("", |e| &rest[end + e + 2..]);
            continue;
        }
        match word {
            "if" | "elif" => t.pieces.push(Piece::Condition(stmt)),
            "else" | "endif" | "end" => t.pieces.push(Piece::EndCondition),
            _ => {
                for l in &literals {
                    push_text(&mut t, l);
                }
            }
        }
        t.literals.extend(literals);
    }
    push_text(&mut t, rest);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_decoded_and_joined() {
        let t = parse(r"{{ x['\x5f\x5fglo' ~ 'bals' + '\u005f_']['a' 'b'] }}");
        assert_eq!(t.code.trim(), "x['__globals__']['ab']");
        assert_eq!(t.literals, ["__globals__", "ab"]);
    }

    #[test]
    fn delimiters_inside_strings_do_not_end_a_tag() {
        let t = parse("{{ '}} {% if' + x }}tail{# hidden #}");
        assert_eq!(t.literals, ["}} {% if"]);
        assert_eq!(t.pieces, [Piece::Text("}} {% if".into()), Piece::Text("tail".into())]);
    }

    #[test]
    fn conditions_guard_their_own_branch_only() {
        let t = parse("{%- if loop.first -%}{{- 'A' -}}{%- else -%}B{%- endif -%}C");
        let g: Vec<_> = t.guarded().collect();
        assert_eq!(g.len(), 1);
        assert_eq!((g[0].0, g[0].1.trim()), ("if loop.first", "A"));
    }

    #[test]
    fn malformed_templates_do_not_panic() {
        for s in ["{{", "{%", "{#", "{{ '", "{{ '\\", "{% raw %}x", "{", "é{{ 'é\\", "{{'\\x'}}"] {
            parse(s);
        }
    }
}
