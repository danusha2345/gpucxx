//! 9-state Blelloch DFA Monoid C++ lexer (CPU reference matching CUDA `k_dfa_*` byte-for-byte).

use gpucxx_ir::{Token, TokenKind};

pub const ST_NORMAL: u8 = 0;
pub const ST_IDENT: u8 = 1;
pub const ST_NUMBER: u8 = 2;
pub const ST_STRING: u8 = 3;
pub const ST_STRING_ESC: u8 = 4;
pub const ST_SLASH: u8 = 5;
pub const ST_LINE_COMMENT: u8 = 6;
pub const ST_BLOCK_COMMENT: u8 = 7;
pub const ST_BLOCK_COMMENT_STAR: u8 = 8;
pub const NUM_STATES: usize = 9;

#[inline]
const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
const fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
const fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline]
const fn is_ws_stats(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C)
}

#[inline]
const fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

/// Exact single-byte transition of the 9-state DFA (identical to CUDA `dfa_step`).
#[inline]
pub const fn dfa_step(state: u8, b: u8) -> u8 {
    match state {
        ST_NORMAL => {
            if is_ident_start(b) {
                ST_IDENT
            } else if is_digit(b) {
                ST_NUMBER
            } else if b == b'"' {
                ST_STRING
            } else if b == b'/' {
                ST_SLASH
            } else {
                ST_NORMAL
            }
        }
        ST_IDENT => {
            if is_ident_cont(b) {
                ST_IDENT
            } else if b == b'"' {
                ST_STRING
            } else if b == b'/' {
                ST_SLASH
            } else {
                ST_NORMAL
            }
        }
        ST_NUMBER => {
            if is_ident_cont(b) {
                ST_NUMBER
            } else if b == b'"' {
                ST_STRING
            } else if b == b'/' {
                ST_SLASH
            } else {
                ST_NORMAL
            }
        }
        ST_STRING => {
            if b == b'\\' {
                ST_STRING_ESC
            } else if b == b'"' {
                ST_NORMAL
            } else {
                ST_STRING
            }
        }
        ST_STRING_ESC => ST_STRING,
        ST_SLASH => {
            if b == b'/' {
                ST_LINE_COMMENT
            } else if b == b'*' {
                ST_BLOCK_COMMENT
            } else if is_ident_start(b) {
                ST_IDENT
            } else if is_digit(b) {
                ST_NUMBER
            } else if b == b'"' {
                ST_STRING
            } else {
                ST_NORMAL
            }
        }
        ST_LINE_COMMENT => {
            if b == b'\n' {
                ST_NORMAL
            } else {
                ST_LINE_COMMENT
            }
        }
        ST_BLOCK_COMMENT => {
            if b == b'*' {
                ST_BLOCK_COMMENT_STAR
            } else {
                ST_BLOCK_COMMENT
            }
        }
        ST_BLOCK_COMMENT_STAR => {
            if b == b'/' {
                ST_NORMAL
            } else if b == b'*' {
                ST_BLOCK_COMMENT_STAR
            } else {
                ST_BLOCK_COMMENT
            }
        }
        _ => ST_NORMAL,
    }
}

/// 9-state monoid element representing a transition function `f: {0..8} -> {0..8}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DfaMap([u8; NUM_STATES]);

impl DfaMap {
    const IDENTITY: Self = Self([0, 1, 2, 3, 4, 5, 6, 7, 8]);

    #[inline]
    fn from_byte(b: u8) -> Self {
        Self([
            dfa_step(0, b),
            dfa_step(1, b),
            dfa_step(2, b),
            dfa_step(3, b),
            dfa_step(4, b),
            dfa_step(5, b),
            dfa_step(6, b),
            dfa_step(7, b),
            dfa_step(8, b),
        ])
    }

    /// Compose `self` followed by `next`: `(next ∘ self)[s] = next[self[s]]`.
    #[inline]
    fn then(self, next: Self) -> Self {
        Self([
            next.0[self.0[0] as usize],
            next.0[self.0[1] as usize],
            next.0[self.0[2] as usize],
            next.0[self.0[3] as usize],
            next.0[self.0[4] as usize],
            next.0[self.0[5] as usize],
            next.0[self.0[6] as usize],
            next.0[self.0[7] as usize],
            next.0[self.0[8] as usize],
        ])
    }

    /// Advance every entry in `self` by a single byte `b`.
    #[inline]
    fn push_byte(&mut self, b: u8) {
        let step = Self::from_byte(b);
        *self = self.then(step);
    }
}

/// Parallel Blelloch / chunked monoid scan computing the 9-state DFA state after each byte.
/// Guaranteed byte-for-byte identical to sequential `dfa_step` from `ST_NORMAL`.
pub fn dfa_monoid_scan_states(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }

    // Fast sequential path for small inputs
    const PAR_THRESHOLD: usize = 65_536;
    if n < PAR_THRESHOLD {
        let mut out = vec![0u8; n];
        let mut st = ST_NORMAL;
        for (o, &b) in out.iter_mut().zip(src.iter()) {
            st = dfa_step(st, b);
            *o = st;
        }
        return out;
    }

    // Chunked Blelloch monoid reduction + prefix scan across threads
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);
    if n_threads <= 1 {
        let mut out = vec![0u8; n];
        let mut st = ST_NORMAL;
        for (o, &b) in out.iter_mut().zip(src.iter()) {
            st = dfa_step(st, b);
            *o = st;
        }
        return out;
    }

    let chunk_size = (n + n_threads - 1) / n_threads;
    let num_chunks = (n + chunk_size - 1) / chunk_size;

    // Pass 1: compute per-chunk monoid summary in parallel
    let mut chunk_maps = vec![DfaMap::IDENTITY; num_chunks];
    std::thread::scope(|s| {
        for (ci, map_slot) in chunk_maps.iter_mut().enumerate() {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(n);
            let slice = &src[start..end];
            s.spawn(move || {
                let mut m = DfaMap::IDENTITY;
                for &b in slice {
                    m.push_byte(b);
                }
                *map_slot = m;
            });
        }
    });

    // Pass 2: exclusive prefix scan over chunk summaries to find initial state per chunk
    let mut init_states = vec![ST_NORMAL; num_chunks];
    let mut cur = ST_NORMAL;
    for ci in 0..num_chunks {
        init_states[ci] = cur;
        cur = chunk_maps[ci].0[cur as usize];
    }

    // Pass 3: propagate initial states across each chunk in parallel
    let mut out = vec![0u8; n];
    std::thread::scope(|s| {
        let mut rem = out.as_mut_slice();
        for ci in 0..num_chunks {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(n);
            let len = end - start;
            let (chunk_out, rest) = rem.split_at_mut(len);
            rem = rest;
            let slice = &src[start..end];
            let init_st = init_states[ci];
            s.spawn(move || {
                let mut st = init_st;
                for (o, &b) in chunk_out.iter_mut().zip(slice.iter()) {
                    st = dfa_step(st, b);
                    *o = st;
                }
            });
        }
    });

    out
}

/// Exact CPU mirror of CUDA `k_token_stats_gpu`.
/// Returns `[total_tokens, class_count, struct_count, namespace_count]`.
pub fn dfa_token_stats(src: &[u8], states: &[u8]) -> [u64; 4] {
    let n = src.len().min(states.len());
    let mut total_tokens: u64 = 0;
    let mut class_count: u64 = 0;
    let mut struct_count: u64 = 0;
    let mut namespace_count: u64 = 0;

    for i in 0..n {
        let st = states[i];
        let prev = if i == 0 { ST_NORMAL } else { states[i - 1] };

        if st == ST_IDENT && prev != ST_IDENT {
            total_tokens += 1;
            let mut end = i + 1;
            while end < n && states[end] == ST_IDENT {
                end += 1;
            }
            match &src[i..end] {
                b"class" => class_count += 1,
                b"struct" => struct_count += 1,
                b"namespace" => namespace_count += 1,
                _ => {}
            }
        } else if st == ST_NUMBER && prev != ST_NUMBER {
            total_tokens += 1;
        } else if st == ST_STRING && prev != ST_STRING && prev != ST_STRING_ESC {
            total_tokens += 1;
        } else if st == ST_SLASH {
            let next_is_comment = i + 1 < n && (src[i + 1] == b'/' || src[i + 1] == b'*');
            if !next_is_comment {
                total_tokens += 1;
            }
        } else if st == ST_NORMAL {
            let b = src[i];
            let is_str_close = b == b'"' && prev == ST_STRING;
            let is_blk_close = b == b'/' && prev == ST_BLOCK_COMMENT_STAR;
            if !is_ws_stats(b) && !is_str_close && !is_blk_close {
                total_tokens += 1;
            }
        }
    }

    [total_tokens, class_count, struct_count, namespace_count]
}

#[inline]
fn classify_keyword(ident: &[u8]) -> TokenKind {
    match ident {
        b"namespace" => TokenKind::KwNamespace,
        b"class" => TokenKind::KwClass,
        b"struct" => TokenKind::KwStruct,
        b"public" => TokenKind::KwPublic,
        b"private" => TokenKind::KwPrivate,
        b"protected" => TokenKind::KwProtected,
        b"const" => TokenKind::KwConst,
        b"constexpr" => TokenKind::KwConstexpr,
        b"static" => TokenKind::KwStatic,
        b"inline" => TokenKind::KwInline,
        b"extern" => TokenKind::KwExtern,
        b"template" => TokenKind::KwTemplate,
        b"typename" => TokenKind::KwTypename,
        b"auto" => TokenKind::KwAuto,
        b"void" => TokenKind::KwVoid,
        b"bool" => TokenKind::KwBool,
        b"char" => TokenKind::KwChar,
        b"short" => TokenKind::KwShort,
        b"int" => TokenKind::KwInt,
        b"long" => TokenKind::KwLong,
        b"unsigned" => TokenKind::KwUnsigned,
        b"signed" => TokenKind::KwSigned,
        b"float" => TokenKind::KwFloat,
        b"double" => TokenKind::KwDouble,
        b"int64_t" => TokenKind::KwInt64,
        b"uint64_t" => TokenKind::KwUint64,
        b"int32_t" => TokenKind::KwInt32,
        b"uint32_t" => TokenKind::KwUint32,
        b"uint8_t" => TokenKind::KwUint8,
        b"size_t" => TokenKind::KwSizeT,
        b"if" => TokenKind::KwIf,
        b"else" => TokenKind::KwElse,
        b"while" => TokenKind::KwWhile,
        b"for" => TokenKind::KwFor,
        b"do" => TokenKind::KwDo,
        b"switch" => TokenKind::KwSwitch,
        b"case" => TokenKind::KwCase,
        b"default" => TokenKind::KwDefault,
        b"break" => TokenKind::KwBreak,
        b"continue" => TokenKind::KwContinue,
        b"return" => TokenKind::KwReturn,
        b"true" => TokenKind::KwTrue,
        b"false" => TokenKind::KwFalse,
        b"nullptr" => TokenKind::KwNullptr,
        b"this" => TokenKind::KwThis,
        b"sizeof" => TokenKind::KwSizeof,
        b"using" => TokenKind::KwUsing,
        b"typedef" => TokenKind::KwTypedef,
        _ => TokenKind::Ident,
    }
}

/// Try to scan a C++ raw string literal `R"delim(...)delim"` (with optional `u8`/`u`/`U`/`L` prefix)
/// starting at `start`, where `quote_pos` points at the opening `"`.
fn scan_raw_string(src: &[u8], quote_pos: usize) -> Option<usize> {
    let n = src.len();
    let delim_start = quote_pos + 1;
    let mut j = delim_start;
    while j < n && src[j] != b'(' {
        let b = src[j];
        if is_ws(b) || b == b')' || b == b'\\' || j - delim_start > 16 {
            return None;
        }
        j += 1;
    }
    if j >= n || src[j] != b'(' {
        return None;
    }
    let delim = &src[delim_start..j];
    let mut k = j + 1;
    while k < n {
        if src[k] == b')' {
            let after_paren = k + 1;
            let end_delim = after_paren + delim.len();
            if end_delim < n
                && &src[after_paren..end_delim] == delim
                && src[end_delim] == b'"'
            {
                return Some(end_delim + 1);
            }
        }
        k += 1;
    }
    Some(n)
}

/// Convert DFA states and source bytes into a flat `Vec<Token>`.
///
/// Handles C++ raw strings `R"delim(...)delim"`, char literals `'a'`/`'\n'`,
/// hex/binary/decimal integer literals, float literals (`1.5`, `3.14e-2`, `.5`),
/// all C++ multi-char operators (`::`, `->`, `<<=`, `>>=`, etc.), and all `TokenKind` keywords.
pub fn tokens_from_states(src: &[u8], states: &[u8]) -> Vec<Token> {
    let n = src.len().min(states.len());
    let mut toks = Vec::with_capacity(n / 4 + 8);
    let mut i = 0usize;

    while i < n {
        let b = src[i];

        // Skip whitespace quickly
        if is_ws(b) {
            i += 1;
            continue;
        }

        // Line comment `// ...`
        if b == b'/' && i + 1 < n && src[i + 1] == b'/' {
            i += 2;
            while i < n && src[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Block comment `/* ... */`
        if b == b'/' && i + 1 < n && src[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(src[i] == b'*' && src[i + 1] == b'/') {
                i += 1;
            }
            i = if i + 1 < n { i + 2 } else { n };
            continue;
        }

        // String literal `"..."`
        if b == b'"' {
            let start = i;
            i += 1;
            while i < n {
                if src[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if src[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            toks.push(Token::new(
                TokenKind::StringLit,
                start as u32,
                (i - start) as u32,
            ));
            continue;
        }

        // Char literal `'a'`, `'\n'`, `'\x41'`
        if b == b'\'' {
            let start = i;
            i += 1;
            while i < n {
                if src[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if src[i] == b'\'' {
                    i += 1;
                    break;
                } else if src[i] == b'\n' {
                    break;
                } else {
                    i += 1;
                }
            }
            toks.push(Token::new(
                TokenKind::CharLit,
                start as u32,
                (i - start) as u32,
            ));
            continue;
        }

        // Identifiers, keywords, and raw / prefixed string literals (`R"..."`, `u8R"..."`, etc.)
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(src[i]) {
                i += 1;
            }
            let slice = &src[start..i];
            if i < n && src[i] == b'"' {
                if matches!(slice, b"R" | b"u8R" | b"uR" | b"UR" | b"LR") {
                    if let Some(raw_end) = scan_raw_string(src, i) {
                        toks.push(Token::new(
                            TokenKind::StringLit,
                            start as u32,
                            (raw_end - start) as u32,
                        ));
                        i = raw_end;
                        continue;
                    }
                } else if matches!(slice, b"u8" | b"u" | b"U" | b"L") {
                    i += 1;
                    while i < n {
                        if src[i] == b'\\' && i + 1 < n {
                            i += 2;
                        } else if src[i] == b'"' {
                            i += 1;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    toks.push(Token::new(
                        TokenKind::StringLit,
                        start as u32,
                        (i - start) as u32,
                    ));
                    continue;
                }
            }
            let kind = classify_keyword(slice);
            toks.push(Token::new(kind, start as u32, (i - start) as u32));
            continue;
        }

        // Numbers: int (dec/hex/bin/oct) and float (`1.5`, `3.14e-2`, `.5`, `1e10`)
        if is_digit(b) || (b == b'.' && i + 1 < n && is_digit(src[i + 1])) {
            let start = i;
            let mut is_float = false;
            let mut is_hex = false;

            if b == b'0' && i + 1 < n && (src[i + 1] == b'x' || src[i + 1] == b'X') {
                is_hex = true;
                i += 2;
                while i < n && (src[i].is_ascii_hexdigit() || src[i] == b'\'') {
                    i += 1;
                }
            } else if b == b'0' && i + 1 < n && (src[i + 1] == b'b' || src[i + 1] == b'B') {
                i += 2;
                while i < n && (src[i] == b'0' || src[i] == b'1' || src[i] == b'\'') {
                    i += 1;
                }
            } else {
                while i < n && (is_digit(src[i]) || src[i] == b'\'') {
                    i += 1;
                }
                if i < n && src[i] == b'.' {
                    is_float = true;
                    i += 1;
                    while i < n && (is_digit(src[i]) || src[i] == b'\'') {
                        i += 1;
                    }
                }
                if i < n && (src[i] == b'e' || src[i] == b'E') {
                    is_float = true;
                    i += 1;
                    if i < n && (src[i] == b'+' || src[i] == b'-') {
                        i += 1;
                    }
                    while i < n && (is_digit(src[i]) || src[i] == b'\'') {
                        i += 1;
                    }
                }
            }

            // Hex float exponent `p`/`P`
            if is_hex && i < n && (src[i] == b'.' || src[i] == b'p' || src[i] == b'P') {
                if src[i] == b'.' {
                    is_float = true;
                    i += 1;
                    while i < n && src[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                }
                if i < n && (src[i] == b'p' || src[i] == b'P') {
                    is_float = true;
                    i += 1;
                    if i < n && (src[i] == b'+' || src[i] == b'-') {
                        i += 1;
                    }
                    while i < n && is_digit(src[i]) {
                        i += 1;
                    }
                }
            }

            // Consume integer/float suffixes (`u`, `l`, `ll`, `f`, `F`, etc.)
            while i < n && is_ident_cont(src[i]) {
                if !is_hex && (src[i] == b'f' || src[i] == b'F') {
                    is_float = true;
                }
                i += 1;
            }

            let kind = if is_float {
                TokenKind::FloatLit
            } else {
                TokenKind::IntLit
            };
            toks.push(Token::new(kind, start as u32, (i - start) as u32));
            continue;
        }

        // 3-char operators
        if i + 2 < n {
            let three = &src[i..i + 3];
            if three == b"<<=" {
                toks.push(Token::new(TokenKind::ShlAssign, i as u32, 3));
                i += 3;
                continue;
            } else if three == b">>=" {
                toks.push(Token::new(TokenKind::ShrAssign, i as u32, 3));
                i += 3;
                continue;
            }
        }

        // 2-char operators
        if i + 1 < n {
            let two_kind = match &src[i..i + 2] {
                b"::" => Some(TokenKind::ColonColon),
                b"->" => Some(TokenKind::Arrow),
                b"++" => Some(TokenKind::PlusPlus),
                b"--" => Some(TokenKind::MinusMinus),
                b"<<" => Some(TokenKind::Shl),
                b">>" => Some(TokenKind::Shr),
                b"<=" => Some(TokenKind::Le),
                b">=" => Some(TokenKind::Ge),
                b"==" => Some(TokenKind::EqEq),
                b"!=" => Some(TokenKind::NotEq),
                b"&&" => Some(TokenKind::AndAnd),
                b"||" => Some(TokenKind::OrOr),
                b"+=" => Some(TokenKind::PlusAssign),
                b"-=" => Some(TokenKind::MinusAssign),
                b"*=" => Some(TokenKind::StarAssign),
                b"/=" => Some(TokenKind::SlashAssign),
                b"%=" => Some(TokenKind::PercentAssign),
                b"&=" => Some(TokenKind::AmpAssign),
                b"|=" => Some(TokenKind::PipeAssign),
                b"^=" => Some(TokenKind::CaretAssign),
                _ => None,
            };
            if let Some(kind) = two_kind {
                toks.push(Token::new(kind, i as u32, 2));
                i += 2;
                continue;
            }
        }

        // 1-char delimiters & operators
        let one_kind = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b';' => TokenKind::Semi,
            b'.' => TokenKind::Dot,
            b'?' => TokenKind::Question,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'&' => TokenKind::Amp,
            b'|' => TokenKind::Pipe,
            b'^' => TokenKind::Caret,
            b'~' => TokenKind::Tilde,
            b'!' => TokenKind::Bang,
            b'=' => TokenKind::Assign,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            _ => TokenKind::Unknown,
        };
        toks.push(Token::new(one_kind, i as u32, 1));
        i += 1;
    }

    toks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequential_dfa(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len());
        let mut st = ST_NORMAL;
        for &b in src {
            st = dfa_step(st, b);
            out.push(st);
        }
        out
    }

    #[test]
    fn monoid_scan_matches_sequential_on_large_input() {
        let snippet = br#"
namespace demo {
    /* block comment with "string" and // slash * / */
    class Widget {
    public:
        int64_t val = 0x1F;
        // line comment with /* and "
        const char* msg = "hello \"world\" // not a comment";
        int64_t calc(int64_t a, int64_t b) { return a / b + 42; }
    };
    struct Point { int64_t x; int64_t y; };
}
"#;
        // Repeat enough times to exceed PAR_THRESHOLD (65_536) and exercise multi-threaded Blelloch scan
        let mut big = Vec::with_capacity(snippet.len() * 300);
        for _ in 0..300 {
            big.extend_from_slice(snippet);
        }
        assert!(big.len() > 70_000);

        let expected = sequential_dfa(&big);
        let actual = dfa_monoid_scan_states(&big);
        assert_eq!(actual, expected);

        let stats = dfa_token_stats(&big, &actual);
        assert_eq!(stats[1], 300); // class_count
        assert_eq!(stats[2], 300); // struct_count
        assert_eq!(stats[3], 300); // namespace_count
        assert!(stats[0] > 300 * 30);
    }

    #[test]
    fn token_stats_handles_comments_strings_and_slashes() {
        let src = b"namespace ns { class A {}; struct B {}; /* class struct */ // namespace\n const char* s = \"class\"; int x = 10 / 2; }";
        let states = dfa_monoid_scan_states(src);
        let stats = dfa_token_stats(src, &states);
        assert_eq!(stats[1], 1); // class
        assert_eq!(stats[2], 1); // struct
        assert_eq!(stats[3], 1); // namespace
        assert!(stats[0] > 15);
    }

    #[test]
    fn tokens_raw_strings_chars_floats_and_ops() {
        let src = br#"
namespace a::b {
    const char* raw1 = R"(hello "world" \n)";
    const char* raw2 = R"delim(a)b"c)delim";
    char c1 = 'a';
    char c2 = '\n';
    char c3 = '"';
    double f1 = 1.5 + 3.14e-2 + .25;
    int64_t h = 0xdeadBEEF;
    x <<= 2; y >>= 1;
    p->v += 1; a::b();
    bool ok = (a == b) && (c != d) || (e <= f) && (g >= h);
    ++x; --y;
}
"#;
        let states = dfa_monoid_scan_states(src);
        let toks = tokens_from_states(src, &states);
        let kinds: Vec<u16> = toks.iter().map(|t| t.kind).collect();

        assert!(kinds.contains(&(TokenKind::KwNamespace as u16)));
        assert!(kinds.contains(&(TokenKind::ColonColon as u16)));
        assert!(kinds.contains(&(TokenKind::Arrow as u16)));
        assert!(kinds.contains(&(TokenKind::ShlAssign as u16)));
        assert!(kinds.contains(&(TokenKind::ShrAssign as u16)));
        assert!(kinds.contains(&(TokenKind::PlusAssign as u16)));
        assert!(kinds.contains(&(TokenKind::PlusPlus as u16)));
        assert!(kinds.contains(&(TokenKind::MinusMinus as u16)));
        assert!(kinds.contains(&(TokenKind::EqEq as u16)));
        assert!(kinds.contains(&(TokenKind::NotEq as u16)));
        assert!(kinds.contains(&(TokenKind::Le as u16)));
        assert!(kinds.contains(&(TokenKind::Ge as u16)));
        assert!(kinds.contains(&(TokenKind::AndAnd as u16)));
        assert!(kinds.contains(&(TokenKind::OrOr as u16)));

        let raw_strings: Vec<&[u8]> = toks
            .iter()
            .filter(|t| t.kind == TokenKind::StringLit as u16)
            .map(|t| t.slice(src))
            .collect();
        assert_eq!(raw_strings.len(), 2);
        assert_eq!(raw_strings[0], br#"R"(hello "world" \n)""#);
        assert_eq!(raw_strings[1], br#"R"delim(a)b"c)delim""#);

        let chars: Vec<&[u8]> = toks
            .iter()
            .filter(|t| t.kind == TokenKind::CharLit as u16)
            .map(|t| t.slice(src))
            .collect();
        assert_eq!(chars, vec![&b"'a'"[..], &b"'\\n'"[..], &b"'\"'"[..]]);

        let floats: Vec<&[u8]> = toks
            .iter()
            .filter(|t| t.kind == TokenKind::FloatLit as u16)
            .map(|t| t.slice(src))
            .collect();
        assert_eq!(floats, vec![&b"1.5"[..], &b"3.14e-2"[..], &b".25"[..]]);

        let hex: Vec<&[u8]> = toks
            .iter()
            .filter(|t| t.kind == TokenKind::IntLit as u16 && t.slice(src).starts_with(b"0x"))
            .map(|t| t.slice(src))
            .collect();
        assert_eq!(hex, vec![&b"0xdeadBEEF"[..]]);
    }
}
