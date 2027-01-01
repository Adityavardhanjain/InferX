//! From-scratch Byte-Level BPE encoder, pre-tokenizer, and streaming UTF-8 detokenizer.
//!
//! Parses standard HuggingFace `tokenizer.json` files (supporting both legacy `"a b"` string
//! merges and modern `["a", "b"]` pair merges used in Llama-3.2 / SmolLM2).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::byte_level::ByteUnicodeTable;
use crate::error::{Result, TokenizerError};

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfModel {
    #[serde(rename = "type")]
    model_type: Option<String>,
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    SpaceSeparated(String),
    Pair([String; 2]),
}

/// Byte-Level BPE tokenizer implementing HuggingFace / GPT-2 / Llama-3 semantics.
#[derive(Debug, Clone)]
pub struct ByteLevelBpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    byte_table: ByteUnicodeTable,
}

impl ByteLevelBpeTokenizer {
    /// Load a Byte-Level BPE tokenizer from a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Parse a Byte-Level BPE tokenizer from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let parsed: HfTokenizerJson = serde_json::from_str(json)?;
        if let Some(ref ty) = parsed.model.model_type {
            if ty != "BPE" {
                return Err(TokenizerError::InvalidFormat(format!(
                    "expected BPE tokenizer model, got '{ty}'"
                )));
            }
        }

        let mut vocab = parsed.model.vocab;
        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();

        for added in parsed.added_tokens {
            vocab.entry(added.content.clone()).or_insert(added.id);
            if added.special {
                special_ids.insert(added.id);
            }
            special_tokens.push((added.content, added.id));
        }

        let mut merge_pairs = Vec::with_capacity(parsed.model.merges.len());
        for entry in parsed.model.merges {
            match entry {
                MergeEntry::SpaceSeparated(s) => {
                    let (a, b) = s.split_once(' ').ok_or_else(|| {
                        TokenizerError::InvalidFormat(format!("malformed BPE merge entry: '{s}'"))
                    })?;
                    merge_pairs.push((a.to_string(), b.to_string()));
                }
                MergeEntry::Pair([a, b]) => {
                    merge_pairs.push((a, b));
                }
            }
        }

        Ok(Self::from_parts(
            vocab,
            merge_pairs,
            special_tokens,
            special_ids,
        ))
    }

    /// Construct directly from vocabulary, ordered merge list, and special token definitions.
    pub fn from_parts(
        vocab: HashMap<String, u32>,
        merge_pairs: Vec<(String, String)>,
        mut special_tokens: Vec<(String, u32)>,
        special_ids: HashSet<u32>,
    ) -> Self {
        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (piece, &id) in &vocab {
            if (id as usize) < id_to_piece.len() {
                id_to_piece[id as usize] = piece.clone();
            }
        }

        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, pair) in merge_pairs.into_iter().enumerate() {
            merges.entry(pair).or_insert(rank);
        }

        // Longest special token first ensures `<|begin_of_text|>` matches before any prefix.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        Self {
            vocab,
            id_to_piece,
            merges,
            special_tokens,
            special_ids,
            byte_table: ByteUnicodeTable::new(),
        }
    }

    /// Total vocabulary size (highest token ID + 1).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Look up token ID by exact token string (including special tokens).
    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Look up raw vocabulary piece by token ID.
    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_piece.get(id as usize).map(String::as_str)
    }

    /// Returns `true` if `id` is registered as a special token.
    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Encode UTF-8 text into BPE token IDs, matching special tokens atomically.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;

        while !rest.is_empty() {
            // 1. Check if `rest` starts with any added/special token (longest first).
            if let Some((tok_str, id)) = self
                .special_tokens
                .iter()
                .find(|(s, _)| !s.is_empty() && rest.starts_with(s.as_str()))
            {
                out.push(*id);
                rest = &rest[tok_str.len()..];
                continue;
            }

            // 2. Find earliest occurrence of any special token inside `rest`.
            let next_special = self
                .special_tokens
                .iter()
                .filter(|(s, _)| !s.is_empty())
                .filter_map(|(s, _)| rest.find(s.as_str()))
                .min()
                .unwrap_or(rest.len());

            let plain = &rest[..next_special];
            self.encode_plain_segment(plain, &mut out);
            rest = &rest[next_special..];
        }

        out
    }

    /// Decode a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut stream = StreamingDecoder::new();
        let mut text = String::new();
        for &id in ids {
            text.push_str(&stream.push_token(self, id, skip_special));
        }
        text.push_str(&stream.flush_lossy());
        text
    }

    fn encode_plain_segment(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_chunks(text) {
            let unicode_chunk = self.byte_table.encode_bytes(chunk.as_bytes());
            let pieces = self.bpe_merge(&unicode_chunk);
            for piece in pieces {
                if let Some(&id) = self.vocab.get(&piece) {
                    out.push(id);
                } else {
                    // Fallback: emit individual byte-level symbols so unknown pieces never drop.
                    for ch in piece.chars() {
                        let mut single = [0u8; 4];
                        let s = ch.encode_utf8(&mut single);
                        if let Some(&id) = self.vocab.get(s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Iterative lowest-rank BPE merge algorithm over a single pre-tokenized chunk.
    fn bpe_merge(&self, unicode_chunk: &str) -> Vec<String> {
        let mut word: Vec<String> = unicode_chunk.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;

            for i in 0..(word.len() - 1) {
                // Borrow via temporary pair lookup; chunk lengths are tiny (typically 2..16 chars).
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }

            let Some(first_pos) = best_idx else {
                break;
            };

            let target_a = word[first_pos].clone();
            let target_b = word[first_pos + 1].clone();
            let merged = format!("{target_a}{target_b}");

            let mut next_word = Vec::with_capacity(word.len() - 1);
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == target_a && word[i + 1] == target_b {
                    next_word.push(merged.clone());
                    i += 2;
                } else {
                    next_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = next_word;
            if word.len() <= 1 {
                break;
            }
        }

        word
    }
}

/// Stateful UTF-8 streaming detokenizer.
///
/// Multi-byte UTF-8 characters (such as 4-byte emojis or CJK characters) are frequently split
/// across multiple BPE tokens. `StreamingDecoder` buffers raw decoded bytes and flushes only
/// complete, valid UTF-8 prefixes as each token arrives.
#[derive(Debug, Default, Clone)]
pub struct StreamingDecoder {
    pending_bytes: Vec<u8>,
}

impl StreamingDecoder {
    /// Create an empty streaming decoder.
    pub fn new() -> Self {
        Self {
            pending_bytes: Vec::new(),
        }
    }

    /// Push a newly generated token ID and return any complete UTF-8 text ready to print.
    pub fn push_token(
        &mut self,
        tokenizer: &ByteLevelBpeTokenizer,
        id: u32,
        skip_special: bool,
    ) -> String {
        if skip_special && tokenizer.is_special(id) {
            return String::new();
        }
        let Some(piece) = tokenizer.id_to_token(id) else {
            return String::new();
        };

        if tokenizer.is_special(id) {
            self.pending_bytes.extend_from_slice(piece.as_bytes());
        } else {
            tokenizer
                .byte_table
                .decode_piece_into(piece, &mut self.pending_bytes);
        }

        self.drain_valid_utf8()
    }

    /// Flush any trailing incomplete bytes at end-of-stream using UTF-8 replacement characters.
    pub fn flush_lossy(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        match std::str::from_utf8(&self.pending_bytes) {
            Ok(valid) => {
                let out = valid.to_owned();
                self.pending_bytes.clear();
                out
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    // SAFETY: `Utf8Error::valid_up_to()` guarantees `[..valid_up_to]` is valid UTF-8.
                    let prefix = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                        .expect("valid_up_to prefix must be valid UTF-8");
                    out.push_str(prefix);
                    self.pending_bytes.drain(..valid_up_to);
                }
                // If `error_len()` is `Some(n)`, those `n` bytes are permanently invalid (not an
                // incomplete multi-byte suffix waiting for the next token). Emit U+FFFD and drop.
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    self.pending_bytes.drain(..bad_len);
                    out.push_str(&self.drain_valid_utf8());
                }
                out
            }
        }
    }
}

/// Deterministic Llama-3 / GPT-2 style pre-tokenizer splitting text into word, contraction,
/// 1–3 digit numeric, punctuation, and whitespace chunks without backtracking regex engines.
fn pretokenize_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < text.len() {
        let rem = &text[i..];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if let Some(len) = match_contraction(rem) {
            chunks.push(&text[i..i + len]);
            i += len;
            continue;
        }

        let mut chars = rem.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. Newline runs (`\r`, `\n`)
        if c0 == '\r' || c0 == '\n' {
            let mut end = i + c0.len_utf8();
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc == '\r' || nc == '\n' {
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Optional single leading space/punctuation + Unicode letters (`[^\r\n\p{L}\p{N}]?\p{L}+`)
        if c0.is_alphabetic() {
            let mut end = i + c0.len_utf8();
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc.is_alphabetic() {
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // Single space followed by letters (e.g. `" world"` -> `"Ġworld"`)
        if c0 == ' ' && i + 1 < text.len() {
            let c1 = text[i + 1..].chars().next().unwrap();
            if c1.is_alphabetic() {
                let mut end = i + 1 + c1.len_utf8();
                while end < text.len() {
                    let nc = text[end..].chars().next().unwrap();
                    if nc.is_alphabetic() {
                        end += nc.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..end]);
                i = end;
                continue;
            }
        }

        // 4. Digits grouped up to 3 (`\p{N}{1,3}`, Llama-3 convention)
        if c0.is_numeric() {
            let mut end = i + c0.len_utf8();
            let mut count = 1;
            while count < 3 && end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc.is_numeric() {
                    end += nc.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5. Horizontal whitespace runs (preserving a trailing single space for the next word!)
        if c0.is_whitespace() {
            let mut end = i + c0.len_utf8();
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc.is_whitespace() && nc != '\r' && nc != '\n' {
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            // Match `\s+(?!\S)`: if followed by a non-space char and run > 1 byte, leave last space.
            if end - i > 1 && end < text.len() && bytes[end - 1] == b' ' {
                let next_c = text[end..].chars().next().unwrap();
                if !next_c.is_whitespace() {
                    end -= 1;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 6. Punctuation / symbol runs (with optional leading single space handled above if needed)
        let mut end = i + c0.len_utf8();
        while end < text.len() {
            let nc = text[end..].chars().next().unwrap();
            if !nc.is_whitespace() && !nc.is_alphabetic() && !nc.is_numeric() {
                end += nc.len_utf8();
            } else {
                break;
            }
        }
        chunks.push(&text[i..end]);
        i = end;
    }

    chunks
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    if b.len() >= 3 {
        let pair = [c1, b[2].to_ascii_lowercase()];
        if matches!(&pair, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_byte_tokenizer() -> ByteLevelBpeTokenizer {
        let table = ByteUnicodeTable::new();
        let mut vocab = HashMap::new();
        // Register all 256 byte-level base tokens (IDs 0..=255)
        for b in 0..=255_u8 {
            vocab.insert(table.encode_bytes(&[b]), u32::from(b));
        }
        // Add merged tokens
        vocab.insert("he".to_string(), 256);
        vocab.insert("ll".to_string(), 257);
        vocab.insert("hell".to_string(), 258);
        vocab.insert("hello".to_string(), 259);
        vocab.insert("\u{0120}world".to_string(), 260);
        vocab.insert("\u{0120}wo".to_string(), 261);
        vocab.insert("\u{0120}wor".to_string(), 262);
        vocab.insert("\u{0120}worl".to_string(), 263);
        vocab.insert("<|begin_of_text|>".to_string(), 264);
        vocab.insert("<|end_of_text|>".to_string(), 265);

        let merges = vec![
            ("h".into(), "e".into()),
            ("l".into(), "l".into()),
            ("he".into(), "ll".into()),
            ("hell".into(), "o".into()),
            ("\u{0120}".into(), "w".into()),
            ("\u{0120}w".into(), "o".into()),
            ("\u{0120}wo".into(), "r".into()),
            ("\u{0120}wor".into(), "l".into()),
            ("\u{0120}worl".into(), "d".into()),
        ];
        // Ensure intermediate merge `\u{0120}w` is in vocab too
        vocab.insert("\u{0120}w".to_string(), 266);

        let special_tokens = vec![
            ("<|begin_of_text|>".into(), 264),
            ("<|end_of_text|>".into(), 265),
        ];
        let special_ids = HashSet::from([264, 265]);

        ByteLevelBpeTokenizer::from_parts(vocab, merges, special_tokens, special_ids)
    }

    #[test]
    fn test_bpe_encode_decode_special_and_emoji_streaming() {
        let tok = sample_byte_tokenizer();
        let input = "<|begin_of_text|>hello world 🚀!<|end_of_text|>";
        let ids = tok.encode(input);

        // First token is BOS (264), next is merged "hello" (259), next is merged "Ġworld" (260), last is EOS (265)
        assert_eq!(ids[0], 264);
        assert_eq!(ids[1], 259);
        assert_eq!(ids[2], 260);
        assert_eq!(*ids.last().unwrap(), 265);

        // Streaming decode byte-by-byte across the 4-byte rocket emoji (F0 9F 9A 80) must produce
        // zero replacement characters!
        let mut decoder = StreamingDecoder::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&decoder.push_token(&tok, id, true));
        }
        streamed.push_str(&decoder.flush_lossy());
        assert_eq!(streamed, "hello world 🚀!");
        assert_eq!(tok.decode(&ids, false), input);
    }

    #[test]
    fn test_hf_tokenizer_json_both_merge_formats() {
        let json = r#"{
            "added_tokens": [{"id": 5, "content": "<|eos|>", "special": true}],
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4},
                "merges": ["a b", ["ab", "c"]]
            }
        }"#;
        let tok = ByteLevelBpeTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.encode("abc<|eos|>"), vec![4, 5]);
        assert_eq!(tok.decode(&[4, 5], true), "abc");
    }
}
