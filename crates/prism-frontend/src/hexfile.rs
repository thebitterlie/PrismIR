// SPDX-License-Identifier: GPL-3.0-or-later
//! Text form for hand-authored machine code (`shaders/torture/**/*.hex`).
//!
//! One or more 32-bit hexadecimal words per line (optional `0x` prefix,
//! separated by whitespace or commas). `;`, `#` and `//` start comments.
//! Words are emitted little-endian, matching the in-memory instruction stream.

use core::fmt;

/// Maximum number of words accepted (16 MiB of code).
pub const MAX_WORDS: usize = 4 << 20;

/// A malformed hex file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HexError {
    /// 1-based line number.
    pub line: usize,
    /// Description.
    pub message: String,
}

impl fmt::Display for HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for HexError {}

/// Parses hex words into little-endian bytes.
///
/// # Errors
/// Fails on tokens that are not 1–8 hex digits or when more than [`MAX_WORDS`] words are given.
pub fn parse_hex_words(text: &str) -> Result<Vec<u8>, HexError> {
    let mut out = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = n + 1;
        let code = [";", "#", "//"]
            .iter()
            .fold(raw, |acc, marker| acc.split(marker).next().unwrap_or(""));
        for tok in code
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
        {
            let digits = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if digits.is_empty()
                || digits.len() > 8
                || !digits.chars().all(|c| c.is_ascii_hexdigit())
            {
                return Err(HexError {
                    line,
                    message: format!("`{tok}` is not a 32-bit hex word"),
                });
            }
            let w = u32::from_str_radix(digits, 16).map_err(|e| HexError {
                line,
                message: e.to_string(),
            })?;
            if out.len() / 4 >= MAX_WORDS {
                return Err(HexError {
                    line,
                    message: format!("more than {MAX_WORDS} words"),
                });
            }
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    Ok(out)
}

/// `true` if `bytes` look like a hex text file rather than a binary.
#[must_use]
pub fn looks_like_hex_text(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_words_and_comments() {
        let bytes =
            parse_hex_words("; header\nBF810000 0x7E000301, // trailing\n# done\n").unwrap();
        assert_eq!(bytes, [0x00, 0x00, 0x81, 0xBF, 0x01, 0x03, 0x00, 0x7E]);
    }

    #[test]
    fn rejects_bad_tokens() {
        assert_eq!(parse_hex_words("BF8100001").unwrap_err().line, 1);
        assert!(parse_hex_words("xyz").is_err());
    }
}
