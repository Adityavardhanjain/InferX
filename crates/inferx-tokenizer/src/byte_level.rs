//! GPT-2 / Llama-3 / SmolLM2 Byte-Level BPE byte-to-Unicode bijection.
//!
//! ## Why Byte-Level BPE Uses a Bijection
//! Raw UTF-8 text contains control bytes (`0x00..=0x1F`), spaces (`0x20`), and invalid UTF-8
//! leading/continuation bytes (`0x80..=0xFF`). Traditional BPE implementations store merges as
//! whitespace-delimited Unicode strings, so raw spaces and control characters would collide with
//! delimiters or fail UTF-8 validation.
//!
//! Radford et al. (2019, GPT-2) solved this with an invertible bijection `byte (u8) <-> char`:
//! - Printable ASCII bytes (`'!'..='~'`, `0x21..=0x7E`) and printable Latin-1 (`0xA1..=0xAC`,
//!   `0xAE..=0xFF`) map to themselves (`byte as char`).
//! - The remaining 68 byte values (including space `0x20` $\to$ `Ġ` (`U+0120`) and newline
//!   `0x0A` $\to$ `Ċ` (`U+010A`)) map sequentially to `U+0100..=U+0143`.

use std::collections::HashMap;

/// Bijection lookup tables between raw bytes `0..=255` and GPT-2 Unicode codepoints.
#[derive(Debug, Clone)]
pub struct ByteUnicodeTable {
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl ByteUnicodeTable {
    /// Construct the canonical GPT-2 / Llama-3 byte-to-Unicode table.
    pub fn new() -> Self {
        let mut is_direct = [false; 256];
        for b in b'!'..=b'~' {
            is_direct[b as usize] = true;
        }
        for b in 0xA1_u8..=0xAC_u8 {
            is_direct[b as usize] = true;
        }
        for b in 0xAE_u8..=0xFF_u8 {
            is_direct[b as usize] = true;
        }

        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        let mut next_extra = 256_u32;

        for b in 0..=255_u8 {
            let ch = if is_direct[b as usize] {
                char::from(b)
            } else {
                let c = char::from_u32(next_extra).expect("U+0100..=U+0143 are valid Unicode");
                next_extra += 1;
                c
            };
            byte_to_char[b as usize] = ch;
            char_to_byte.insert(ch, b);
        }

        Self {
            byte_to_char,
            char_to_byte,
        }
    }

    /// Encode raw UTF-8 bytes into their GPT-2 printable Unicode representation.
    #[inline]
    pub fn encode_bytes(&self, bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(self.byte_to_char[b as usize]);
        }
        out
    }

    /// Decode a GPT-2 BPE token piece back into raw bytes.
    ///
    /// Characters not present in the bijection (e.g. non-byte-level special token text)
    /// are emitted as their raw UTF-8 bytes.
    pub fn decode_piece_into(&self, piece: &str, dst: &mut Vec<u8>) {
        let mut utf8_buf = [0u8; 4];
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                dst.push(b);
            } else {
                dst.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
            }
        }
    }
}

impl Default for ByteUnicodeTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_unicode_bijection_all_256_bytes() {
        let table = ByteUnicodeTable::new();
        // Verify canonical GPT-2 mappings: space -> Ġ (U+0120), newline -> Ċ (U+010A)
        assert_eq!(table.encode_bytes(b" "), "\u{0120}");
        assert_eq!(table.encode_bytes(b"\n"), "\u{010A}");

        let all_bytes: Vec<u8> = (0..=255).collect();
        let encoded = table.encode_bytes(&all_bytes);
        let mut decoded = Vec::new();
        table.decode_piece_into(&encoded, &mut decoded);
        assert_eq!(decoded, all_bytes);
    }
}
