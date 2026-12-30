//! Textual LLVM IR (`.ll`) importer and lowerer into flat `gpucxx_ir::IrModule`.
//!
//! Designed to ingest real `clang++ -S -emit-llvm` output at both `-O0` and
//! `-O1`/`-O2` (opaque `ptr` types, MSVC/Itanium mangled symbols, `alloca`
//! scalar & struct SROA, `-O0` alloca-escaping intra-module inlining, SSA `phi`
//! parallel-copy lowering, IEEE-754 `double`/`float`, sub-word memory ops, and
//! common LLVM intrinsics) with per-function graceful skipping.

use std::collections::{HashMap, HashSet};

use gpucxx_ir::{IrFuncHeader, IrInst, IrModule, IrOp};

/// Codegen limits shared with `gpucxx-codegen` and CUDA kernels.
const MAX_LABELS: usize = 64;
const MAX_FIXUPS: usize = 128;
const MAX_PARAMS: usize = 4;
const MAX_INLINES_PER_FN: usize = 32;
const MAX_INLINE_CALLEE_INSTS: usize = 256;

/// Summary report produced by [`parse_llvm_ir_with_report`].
#[derive(Debug, Clone, Default)]
pub struct LlvmImportReport {
    pub total_fns: usize,
    pub imported_fns: usize,
    pub skipped_fns: usize,
    pub skip_reasons: Vec<(String, String)>,
}

/// Parse textual LLVM IR (`.ll`) into a flat [`IrModule`], returning a
/// per-function import/skip report.
pub fn parse_llvm_ir_with_report(ll: &str) -> Result<(IrModule, LlvmImportReport), String> {
    let parsed_mod = parse_module(ll);
    lower_module(&parsed_mod)
}

/// Parse textual LLVM IR (`.ll`) into a flat [`IrModule`].
pub fn parse_llvm_ir(ll: &str) -> Result<IrModule, String> {
    Ok(parse_llvm_ir_with_report(ll)?.0)
}

// ============================================================================
// 1. LLVM IR AST & Type Layout
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum LlvmType {
    Void,
    Int(u32),
    Float,
    Double,
    Ptr,
    Array(u64, Box<LlvmType>),
    Struct { packed: bool, fields: Vec<LlvmType> },
    Named(String),
    Vector(u64, Box<LlvmType>),
    Opaque,
    Other(String),
}

impl LlvmType {
    fn is_float_ty(&self) -> bool {
        matches!(self, LlvmType::Float | LlvmType::Double)
    }

    fn is_scalar_value(&self) -> bool {
        match self {
            LlvmType::Int(w) => (1..=64).contains(w),
            LlvmType::Float | LlvmType::Double | LlvmType::Ptr => true,
            _ => false,
        }
    }

    fn int_width(&self) -> Option<u32> {
        match self {
            LlvmType::Int(w) => Some(*w),
            LlvmType::Ptr => Some(64),
            _ => None,
        }
    }
}

fn align_up(v: u64, align: u64) -> u64 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

fn type_size_align(
    ty: &LlvmType,
    structs: &HashMap<String, LlvmType>,
    depth: usize,
) -> Result<(u64, u64), String> {
    if depth > 32 {
        return Err("recursive type layout".into());
    }
    match ty {
        LlvmType::Void => Ok((0, 1)),
        LlvmType::Int(w) => {
            if *w == 0 {
                return Err("zero-width integer type".into());
            }
            let bytes = (*w as u64).div_ceil(8);
            let sz = if bytes <= 1 {
                1
            } else if bytes <= 2 {
                2
            } else if bytes <= 4 {
                4
            } else if bytes <= 8 {
                8
            } else {
                align_up(bytes, 8)
            };
            let al = sz.min(8);
            Ok((sz, al))
        }
        LlvmType::Float => Ok((4, 4)),
        LlvmType::Double | LlvmType::Ptr => Ok((8, 8)),
        LlvmType::Array(n, elem) => {
            let (es, ea) = type_size_align(elem, structs, depth + 1)?;
            let stride = align_up(es, ea);
            Ok((n.saturating_mul(stride), ea))
        }
        LlvmType::Struct { packed, fields } => {
            if fields.is_empty() {
                return Ok((0, 1));
            }
            let mut off = 0u64;
            let mut max_align = 1u64;
            for f in fields {
                let (fs, fa) = type_size_align(f, structs, depth + 1)?;
                let eff_a = if *packed { 1 } else { fa };
                off = align_up(off, eff_a);
                off = off.saturating_add(fs);
                if eff_a > max_align {
                    max_align = eff_a;
                }
            }
            let total = if *packed { off } else { align_up(off, max_align) };
            Ok((total, max_align))
        }
        LlvmType::Named(name) => {
            let resolved = structs
                .get(name)
                .ok_or_else(|| format!("unknown named type %{name}"))?;
            type_size_align(resolved, structs, depth + 1)
        }
        LlvmType::Vector(n, elem) => {
            let (es, ea) = type_size_align(elem, structs, depth + 1)?;
            let total = n.saturating_mul(es);
            Ok((total, total.max(ea).min(16)))
        }
        LlvmType::Opaque => Err("opaque type has no layout".into()),
        LlvmType::Other(s) => Err(format!("unsupported type `{s}`")),
    }
}

fn resolve_type<'a>(
    ty: &'a LlvmType,
    structs: &'a HashMap<String, LlvmType>,
    depth: usize,
) -> Result<&'a LlvmType, String> {
    if depth > 32 {
        return Err("recursive type alias".into());
    }
    if let LlvmType::Named(name) = ty {
        let next = structs
            .get(name)
            .ok_or_else(|| format!("unknown named type %{name}"))?;
        resolve_type(next, structs, depth + 1)
    } else {
        Ok(ty)
    }
}

fn struct_field_offset_and_type(
    packed: bool,
    fields: &[LlvmType],
    field_idx: usize,
    structs: &HashMap<String, LlvmType>,
) -> Result<(u64, LlvmType), String> {
    if field_idx >= fields.len() {
        return Err(format!(
            "struct field index {field_idx} out of bounds (len {})",
            fields.len()
        ));
    }
    let mut off = 0u64;
    for (i, f) in fields.iter().enumerate() {
        let (fs, fa) = type_size_align(f, structs, 0)?;
        let eff_a = if packed { 1 } else { fa };
        off = align_up(off, eff_a);
        if i == field_idx {
            return Ok((off, f.clone()));
        }
        off = off.saturating_add(fs);
    }
    unreachable!()
}

#[derive(Debug, Clone)]
enum Val {
    Local(String),
    Int(i128),
    Float(f64),
    Undef,
    Global(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOpKind {
    Add,
    Sub,
    Mul,
    SDiv,
    UDiv,
    SRem,
    URem,
    And,
    Or,
    Xor,
    Shl,
    AShr,
    LShr,
    FAdd,
    FSub,
    FMul,
    FDiv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ICmpPred {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FCmpPred {
    False,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Uno,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    True,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CastKind {
    SExt,
    ZExt,
    Trunc,
    Bitcast,
    PtrToInt,
    IntToPtr,
    SIToFP,
    UIToFP,
    FPToSI,
    FPToUI,
    FPExt,
    FPTrunc,
}

#[derive(Debug, Clone)]
enum ParsedInst {
    Alloca {
        dst: String,
        ty: LlvmType,
        count: Option<(LlvmType, Val)>,
    },
    Phi {
        dst: String,
        ty: LlvmType,
        incoming: Vec<(Val, String)>,
    },
    BinOp {
        dst: String,
        op: BinOpKind,
        ty: LlvmType,
        lhs: Val,
        rhs: Val,
    },
    FNeg {
        dst: String,
        ty: LlvmType,
        val: Val,
    },
    ICmp {
        dst: String,
        pred: ICmpPred,
        ty: LlvmType,
        lhs: Val,
        rhs: Val,
    },
    FCmp {
        dst: String,
        pred: FCmpPred,
        ty: LlvmType,
        lhs: Val,
        rhs: Val,
    },
    Select {
        dst: String,
        cond_ty: LlvmType,
        cond: Val,
        ty: LlvmType,
        tval: Val,
        fval: Val,
    },
    Cast {
        dst: String,
        kind: CastKind,
        src_ty: LlvmType,
        val: Val,
        dst_ty: LlvmType,
    },
    Gep {
        dst: String,
        base_ty: LlvmType,
        base: Val,
        indices: Vec<(LlvmType, Val)>,
    },
    Load {
        dst: String,
        ty: LlvmType,
        ptr: Val,
    },
    Store {
        ty: LlvmType,
        val: Val,
        ptr: Val,
    },
    Call {
        dst: Option<String>,
        ret_ty: LlvmType,
        callee: String,
        args: Vec<(LlvmType, Val)>,
    },
    Freeze {
        dst: String,
        ty: LlvmType,
        val: Val,
    },
    BrUncond {
        target: String,
    },
    BrCond {
        cond: Val,
        true_target: String,
        false_target: String,
    },
    Switch {
        ty: LlvmType,
        val: Val,
        default_target: String,
        cases: Vec<(i128, String)>,
    },
    Ret {
        val: Option<(LlvmType, Val)>,
    },
    Unreachable,
    Unsupported(String),
}

impl ParsedInst {
    fn dst_and_type(&self) -> Option<(&str, LlvmType)> {
        match self {
            ParsedInst::Alloca { dst, .. } => Some((dst.as_str(), LlvmType::Ptr)),
            ParsedInst::Phi { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::BinOp { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::FNeg { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::ICmp { dst, .. } | ParsedInst::FCmp { dst, .. } => {
                Some((dst.as_str(), LlvmType::Int(1)))
            }
            ParsedInst::Select { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::Cast { dst, dst_ty, .. } => Some((dst.as_str(), dst_ty.clone())),
            ParsedInst::Gep { dst, .. } => Some((dst.as_str(), LlvmType::Ptr)),
            ParsedInst::Load { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::Call {
                dst: Some(d),
                ret_ty,
                ..
            } => Some((d.as_str(), ret_ty.clone())),
            ParsedInst::Freeze { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            _ => None,
        }
    }

    fn is_terminator(&self) -> bool {
        matches!(
            self,
            ParsedInst::BrUncond { .. }
                | ParsedInst::BrCond { .. }
                | ParsedInst::Switch { .. }
                | ParsedInst::Ret { .. }
                | ParsedInst::Unreachable
        )
    }
}

#[derive(Debug, Clone)]
struct ParsedBlock {
    label: String,
    insts: Vec<ParsedInst>,
}

#[derive(Debug, Clone)]
struct ParsedFunc {
    name: String,
    ret_ty: LlvmType,
    params: Vec<(LlvmType, String)>,
    is_varargs: bool,
    blocks: Vec<ParsedBlock>,
    header_error: Option<String>,
}

#[derive(Debug, Default)]
struct ParsedModule {
    structs: HashMap<String, LlvmType>,
    funcs: Vec<ParsedFunc>,
}

// ============================================================================
// 2. Textual LLVM IR Lexing & Parsing Helpers
// ============================================================================

/// Strip `; ...` comment from a line while respecting double-quoted strings.
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
        } else {
            if b == b'"' {
                in_quotes = true;
            } else if b == b';' {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

/// Strip trailing `, !meta !123` metadata attachments (and `, !nosanitize`) at depth 0.
fn strip_trailing_metadata(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                let rest = s[i + 1..].trim_start();
                if rest.starts_with('!') {
                    return s[..i].trim_end();
                }
            }
            _ => {}
        }
        i += 1;
    }
    s.trim_end()
}

/// Compute net delimiter nesting delta `([{}])` outside quotes.
fn bracket_delta(s: &str) -> i32 {
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut delta = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
        } else {
            match b {
                b'"' => in_quotes = true,
                b'[' => delta += 1,
                b']' => delta -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    delta
}

/// Small cursor over an LLVM IR text slice.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn skip_ws(&mut self) {
        let b = self.s.as_bytes();
        while self.pos < b.len() && b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn is_eof(&mut self) -> bool {
        self.skip_ws();
        self.pos >= self.s.len()
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.as_bytes().get(self.pos).copied()
    }

    fn eat_byte(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.s.as_bytes().get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_keyword(&mut self, kw: &str) -> bool {
        self.skip_ws();
        if self.rest().starts_with(kw) {
            let after = self.pos + kw.len();
            let boundary = self
                .s
                .as_bytes()
                .get(after)
                .map(|b| !is_ident_char(*b))
                .unwrap_or(true);
            if boundary {
                self.pos = after;
                return true;
            }
        }
        false
    }

    fn read_word(&mut self) -> Option<&'a str> {
        self.skip_ws();
        let start = self.pos;
        let b = self.s.as_bytes();
        while self.pos < b.len() && is_ident_char(b[self.pos]) {
            self.pos += 1;
        }
        if self.pos > start {
            Some(&self.s[start..self.pos])
        } else {
            None
        }
    }

    fn read_quoted(&mut self) -> Result<String, String> {
        self.skip_ws();
        let b = self.s.as_bytes();
        if b.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < b.len() {
            if b[self.pos] == b'\\' && self.pos + 1 < b.len() {
                self.pos += 2;
                continue;
            }
            if b[self.pos] == b'"' {
                let inner = &self.s[start..self.pos];
                self.pos += 1;
                return Ok(inner.to_string());
            }
            self.pos += 1;
        }
        Err("unterminated quoted string".into())
    }

    /// Read `%name`, `%"quoted"`, `@name`, or `@"quoted"`, returning the unquoted name without sigil.
    fn read_sigil_name(&mut self, sigil: u8) -> Result<String, String> {
        self.skip_ws();
        let b = self.s.as_bytes();
        if b.get(self.pos) != Some(&sigil) {
            return Err(format!("expected '{}'", sigil as char));
        }
        self.pos += 1;
        if b.get(self.pos) == Some(&b'"') {
            self.read_quoted()
        } else {
            let start = self.pos;
            while self.pos < b.len() && is_llvm_name_char(b[self.pos]) {
                self.pos += 1;
            }
            if self.pos == start {
                return Err(format!("empty identifier after '{}'", sigil as char));
            }
            Ok(self.s[start..self.pos].to_string())
        }
    }

    /// Read balanced `(...)`, `[...]`, or `{...}` including delimiters.
    fn read_balanced(&mut self, open: u8, close: u8) -> Result<&'a str, String> {
        self.skip_ws();
        let b = self.s.as_bytes();
        if b.get(self.pos) != Some(&open) {
            return Err(format!("expected '{}'", open as char));
        }
        let start = self.pos;
        let mut depth = 0i32;
        let mut in_quotes = false;
        while self.pos < b.len() {
            let c = b[self.pos];
            if in_quotes {
                if c == b'\\' && self.pos + 1 < b.len() {
                    self.pos += 2;
                    continue;
                }
                if c == b'"' {
                    in_quotes = false;
                }
            } else if c == b'"' {
                in_quotes = true;
            } else if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth == 0 {
                    self.pos += 1;
                    return Ok(&self.s[start..self.pos]);
                }
            }
            self.pos += 1;
        }
        Err(format!("unclosed '{}'", open as char))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        let b = self.s.as_bytes();
        while self.pos < b.len() && b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err("expected unsigned integer".into());
        }
        self.s[start..self.pos]
            .parse::<u64>()
            .map_err(|e| format!("invalid integer: {e}"))
    }
}

#[inline]
fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

#[inline]
fn is_llvm_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'$')
}

/// Split a string by top-level `,` outside quotes and `()[]{}`/`<>` (only `()[]{}` + quotes,
/// careful with `<4 x float>` and `<{ ... }>`).
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
        } else {
            match b {
                b'"' => in_quotes = true,
                b'(' | b'[' | b'{' | b'<' => depth += 1,
                b')' | b']' | b'}' | b'>' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Parse an LLVM type from `Cursor`.
fn parse_type(c: &mut Cursor<'_>) -> Result<LlvmType, String> {
    c.skip_ws();
    let mut ty = match c.peek() {
        Some(b'%') => {
            let name = c.read_sigil_name(b'%')?;
            LlvmType::Named(name)
        }
        Some(b'{') => {
            let raw = c.read_balanced(b'{', b'}')?;
            let inner = raw[1..raw.len() - 1].trim();
            let fields = if inner.is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
                    .into_iter()
                    .map(|p| {
                        let mut fc = Cursor::new(p);
                        parse_type(&mut fc)
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            LlvmType::Struct {
                packed: false,
                fields,
            }
        }
        Some(b'<') => {
            if c.rest().starts_with("<{") {
                c.pos += 1; // '<'
                let raw = c.read_balanced(b'{', b'}')?;
                if !c.eat_byte(b'>') {
                    return Err("expected '>' after packed struct".into());
                }
                let inner = raw[1..raw.len() - 1].trim();
                let fields = if inner.is_empty() {
                    Vec::new()
                } else {
                    split_top_level_commas(inner)
                        .into_iter()
                        .map(|p| {
                            let mut fc = Cursor::new(p);
                            parse_type(&mut fc)
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                LlvmType::Struct {
                    packed: true,
                    fields,
                }
            } else {
                // Vector type `<N x T>` or `<vscale x N x T>`
                let raw = c.read_balanced(b'<', b'>')?;
                let inner = raw[1..raw.len() - 1].trim();
                let mut vc = Cursor::new(inner);
                if vc.eat_keyword("vscale") {
                    LlvmType::Other(raw.to_string())
                } else {
                    let n = vc.read_u64()?;
                    if !vc.eat_keyword("x") {
                        return Err(format!("expected 'x' in vector type `{raw}`"));
                    }
                    let elem = parse_type(&mut vc)?;
                    LlvmType::Vector(n, Box::new(elem))
                }
            }
        }
        Some(b'[') => {
            let raw = c.read_balanced(b'[', b']')?;
            let inner = raw[1..raw.len() - 1].trim();
            let mut ac = Cursor::new(inner);
            let n = ac.read_u64()?;
            if !ac.eat_keyword("x") {
                return Err(format!("expected 'x' in array type `{raw}`"));
            }
            let elem = parse_type(&mut ac)?;
            LlvmType::Array(n, Box::new(elem))
        }
        Some(_) => {
            let word = c
                .read_word()
                .ok_or_else(|| format!("expected type near `{}`", c.rest()))?;
            match word {
                "void" => LlvmType::Void,
                "ptr" => {
                    // Optional addrspace(N)
                    let saved = *c;
                    if c.eat_keyword("addrspace") {
                        let _ = c.read_balanced(b'(', b')');
                    } else {
                        *c = saved;
                    }
                    LlvmType::Ptr
                }
                "float" => LlvmType::Float,
                "double" => LlvmType::Double,
                "opaque" => LlvmType::Opaque,
                w if w.starts_with('i') && w.len() > 1 && w[1..].bytes().all(|b| b.is_ascii_digit()) => {
                    let bits: u32 = w[1..]
                        .parse()
                        .map_err(|_| format!("invalid integer type `{w}`"))?;
                    LlvmType::Int(bits)
                }
                other => LlvmType::Other(other.to_string()),
            }
        }
        None => return Err("unexpected EOF while parsing type".into()),
    };

    // Support legacy typed pointers `T*` or `T addrspace(N)*` just in case.
    loop {
        let saved = *c;
        c.skip_ws();
        if c.eat_byte(b'*') {
            ty = LlvmType::Ptr;
            continue;
        }
        if c.eat_keyword("addrspace") && c.read_balanced(b'(', b')').is_ok() && c.eat_byte(b'*') {
            ty = LlvmType::Ptr;
            continue;
        }
        *c = saved;
        break;
    }

    Ok(ty)
}

/// Skip parameter/return attributes (e.g., `noundef`, `nonnull`, `align 8`, `captures(none)`,
/// `dereferenceable(16)`, `range(i32 0, 2)`, `"foo"="bar"`, `#0`).
fn skip_attrs(c: &mut Cursor<'_>) {
    loop {
        c.skip_ws();
        let saved = *c;
        match c.peek() {
            Some(b'"') => {
                if c.read_quoted().is_ok() {
                    if c.eat_byte(b'=') {
                        let _ = c.read_quoted();
                    }
                    continue;
                }
                *c = saved;
                break;
            }
            Some(b'#') => {
                c.pos += 1;
                let _ = c.read_u64();
                continue;
            }
            _ => {}
        }

        let Some(word) = c.read_word() else {
            break;
        };

        let is_attr = matches!(
            word,
            "noundef"
                | "signext"
                | "zeroext"
                | "inreg"
                | "noalias"
                | "nocapture"
                | "nofree"
                | "nest"
                | "returned"
                | "nonnull"
                | "readonly"
                | "writeonly"
                | "readnone"
                | "immarg"
                | "swiftself"
                | "swifterror"
                | "swiftasync"
                | "noprofile"
                | "dead_on_unwind"
                | "dead_on_return"
                | "writable"
                | "noext"
                | "inalloca"
                | "byval"
                | "byref"
                | "sret"
                | "preallocated"
                | "elementtype"
                | "captures"
                | "range"
                | "dereferenceable"
                | "dereferenceable_or_null"
                | "align"
                | "alignstack"
                | "allocsize"
                | "nofpclass"
                | "initializes"
                | "memory"
                | "allocalign"
                | "allocptr"
                | "dso_local"
                | "dso_preemptable"
                | "linkonce_odr"
                | "linkonce"
                | "weak_odr"
                | "weak"
                | "internal"
                | "private"
                | "external"
                | "common"
                | "appending"
                | "extern_weak"
                | "available_externally"
                | "default"
                | "hidden"
                | "protected"
                | "dllimport"
                | "dllexport"
                | "unnamed_addr"
                | "local_unnamed_addr"
                | "ccc"
                | "fastcc"
                | "coldcc"
                | "win64cc"
                | "x86_thiscallcc"
                | "x86_fastcallcc"
                | "x86_stdcallcc"
                | "x86_vectorcallcc"
                | "preserve_mostcc"
                | "preserve_allcc"
                | "mustprogress"
                | "nounwind"
                | "willreturn"
                | "nosync"
                | "norecurse"
                | "speculatable"
                | "optnone"
                | "noinline"
                | "alwaysinline"
                | "uwtable"
                | "convergent"
                | "cold"
                | "hot"
                | "noreturn"
                | "cc"
                | "addrspace"
                | "comdat"
                | "section"
                | "gc"
                | "prefix"
                | "prologue"
                | "personality"
        );

        if !is_attr {
            *c = saved;
            break;
        }

        // Consume optional argument of the attribute.
        c.skip_ws();
        if c.peek() == Some(b'(') {
            let _ = c.read_balanced(b'(', b')');
        } else if matches!(word, "align" | "alignstack" | "cc") {
            let _ = c.read_u64();
        } else if word == "section" {
            let _ = c.read_quoted();
        }
    }
}

/// Skip fast-math flags (`nnan`, `ninf`, `nsz`, `arcp`, `contract`, `afn`, `reassoc`, `fast`).
fn skip_fast_math_flags(c: &mut Cursor<'_>) {
    loop {
        let saved = *c;
        match c.read_word() {
            Some("nnan" | "ninf" | "nsz" | "arcp" | "contract" | "afn" | "reassoc" | "fast") => {}
            _ => {
                *c = saved;
                break;
            }
        }
    }
}

/// Parse an LLVM float constant (decimal `1.500000e+00`, `-2.25e+00`, or IEEE-754 hex `0x3FF8000000000000`).
fn parse_float_literal(tok: &str) -> Result<f64, String> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if hex.starts_with(['K', 'L', 'M', 'H', 'R']) {
            return Err(format!("unsupported extended float hex literal `{tok}`"));
        }
        let bits =
            u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex float `{tok}`: {e}"))?;
        return Ok(f64::from_bits(bits));
    }
    tok.parse::<f64>()
        .map_err(|e| format!("invalid float literal `{tok}`: {e}"))
}

/// Parse an LLVM value operand (local `%x`, global `@g`, integer/float literal, `true`/`false`/`null`/`undef`/`poison`/`zeroinitializer`,
/// or simple scalar constant expression).
fn parse_val(c: &mut Cursor<'_>, expected_ty: Option<&LlvmType>) -> Result<Val, String> {
    c.skip_ws();
    match c.peek() {
        Some(b'%') => Ok(Val::Local(c.read_sigil_name(b'%')?)),
        Some(b'@') => Ok(Val::Global(c.read_sigil_name(b'@')?)),
        Some(_) => {
            // Check for simple inline constant expression like `inttoptr (i64 0 to ptr)`
            let saved = *c;
            if let Some(w) = c.read_word() {
                match w {
                    "true" => return Ok(Val::Int(1)),
                    "false" | "null" | "zeroinitializer" => {
                        return if expected_ty.map(|t| t.is_float_ty()).unwrap_or(false) {
                            Ok(Val::Float(0.0))
                        } else {
                            Ok(Val::Int(0))
                        };
                    }
                    "undef" | "poison" => return Ok(Val::Undef),
                    "inttoptr" | "ptrtoint" | "bitcast" | "sext" | "zext" | "trunc" => {
                        c.skip_ws();
                        if c.peek() == Some(b'(') {
                            let raw = c.read_balanced(b'(', b')')?;
                            let inner = raw[1..raw.len() - 1].trim();
                            let mut ec = Cursor::new(inner);
                            let inner_ty = parse_type(&mut ec)?;
                            let inner_val = parse_val(&mut ec, Some(&inner_ty))?;
                            return match inner_val {
                                Val::Int(v) => Ok(Val::Int(v)),
                                Val::Float(f) if w == "bitcast" => Ok(Val::Int(f.to_bits() as i128)),
                                Val::Undef => Ok(Val::Undef),
                                _ => Err(format!("unsupported constant expression `{w} {raw}`")),
                            };
                        }
                    }
                    "getelementptr" => {
                        // Consume through balanced parens so error message is clean.
                        while c.eat_keyword("inbounds")
                            || c.eat_keyword("nuw")
                            || c.eat_keyword("nusw")
                        {}
                        let raw = c.read_balanced(b'(', b')').unwrap_or("(...)");
                        return Err(format!("unsupported constant gep `{raw}`"));
                    }
                    _ => {}
                }
            }
            *c = saved;

            // Read numeric token (including negative sign, exponent `e+00`/`e-01`, hex `0x...`).
            let start = c.pos;
            let b = c.s.as_bytes();
            while c.pos < b.len() {
                let ch = b[c.pos];
                if ch.is_ascii_whitespace() || matches!(ch, b',' | b')' | b']' | b'}') {
                    break;
                }
                c.pos += 1;
            }
            let tok = &c.s[start..c.pos];
            if tok.is_empty() {
                return Err(format!("expected value near `{}`", c.rest()));
            }
            let is_fp = expected_ty.map(|t| t.is_float_ty()).unwrap_or(false)
                || tok.starts_with("0x")
                || tok.starts_with("0X")
                || tok.contains('.');
            if is_fp {
                Ok(Val::Float(parse_float_literal(tok)?))
            } else {
                let v = tok
                    .parse::<i128>()
                    .map_err(|e| format!("invalid integer literal `{tok}`: {e}"))?;
                Ok(Val::Int(v))
            }
        }
        None => Err("unexpected EOF while parsing value".into()),
    }
}

/// Parse an entire textual `.ll` module into [`ParsedModule`].
fn parse_module(ll: &str) -> ParsedModule {
    let mut module = ParsedModule::default();
    let lines: Vec<&str> = ll.lines().collect();
    let mut idx = 0usize;

    while idx < lines.len() {
        let raw = strip_comment(lines[idx]).trim();
        if raw.is_empty() {
            idx += 1;
            continue;
        }

        // Named struct/type definition: `%class.Acc = type { i64, i64 }`
        if raw.starts_with('%') && raw.contains("= type ") {
            if let Some((lhs, rhs)) = raw.split_once("= type ") {
                let mut lc = Cursor::new(lhs.trim());
                if let Ok(name) = lc.read_sigil_name(b'%') {
                    let mut rc = Cursor::new(rhs.trim());
                    if let Ok(ty) = parse_type(&mut rc) {
                        module.structs.insert(name, ty);
                    }
                }
            }
            idx += 1;
            continue;
        }

        // Function definition: `define ... {`
        if raw.starts_with("define ") || raw == "define" {
            let mut header = raw.to_string();
            while !header.trim_end().ends_with('{') && idx + 1 < lines.len() {
                idx += 1;
                let cont = strip_comment(lines[idx]).trim();
                if !cont.is_empty() {
                    header.push(' ');
                    header.push_str(cont);
                }
            }
            idx += 1;

            // Collect body lines until closing `}` at line start.
            let mut body_lines: Vec<String> = Vec::new();
            while idx < lines.len() {
                let l = strip_comment(lines[idx]);
                let trimmed = l.trim();
                idx += 1;
                if trimmed == "}" {
                    break;
                }
                if trimmed.is_empty() {
                    continue;
                }
                // Join multi-line instructions (notably `switch ... [ ... ]`).
                let mut acc = trimmed.to_string();
                let mut open_sq = bracket_delta(&acc);
                while open_sq > 0 && idx < lines.len() {
                    let next_l = strip_comment(lines[idx]).trim();
                    idx += 1;
                    if next_l == "}" {
                        break;
                    }
                    if !next_l.is_empty() {
                        acc.push(' ');
                        acc.push_str(next_l);
                        open_sq += bracket_delta(next_l);
                    }
                }
                body_lines.push(acc);
            }

            let func = parse_function(&header, &body_lines);
            module.funcs.push(func);
            continue;
        }

        idx += 1;
    }

    module
}

/// Find the byte index of the first `@` at paren/bracket/brace depth 0 outside quotes.
fn find_top_level_at(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
        } else {
            match b {
                b'"' => in_quotes = true,
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b'@' if depth == 0 => return Some(i),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn parse_function(header: &str, body_lines: &[String]) -> ParsedFunc {
    let header_no_brace = header.trim_end().trim_end_matches('{').trim();

    let Some(at_pos) = find_top_level_at(header_no_brace) else {
        return ParsedFunc {
            name: "<unknown>".into(),
            ret_ty: LlvmType::Void,
            params: Vec::new(),
            is_varargs: false,
            blocks: Vec::new(),
            header_error: Some(format!("malformed define header: `{header_no_brace}`")),
        };
    };

    // Parse function name and parameter list starting at `@`.
    let mut nc = Cursor::new(&header_no_brace[at_pos..]);
    let name = match nc.read_sigil_name(b'@') {
        Ok(n) => n,
        Err(e) => {
            return ParsedFunc {
                name: "<unknown>".into(),
                ret_ty: LlvmType::Void,
                params: Vec::new(),
                is_varargs: false,
                blocks: Vec::new(),
                header_error: Some(format!("failed to parse function name: {e}")),
            };
        }
    };

    // Parse return type from prefix before `@`.
    let prefix = header_no_brace[..at_pos]
        .trim()
        .strip_prefix("define")
        .unwrap_or(&header_no_brace[..at_pos])
        .trim();
    let mut pc = Cursor::new(prefix);
    skip_attrs(&mut pc);
    let ret_ty = match parse_type(&mut pc) {
        Ok(t) => t,
        Err(e) => {
            return ParsedFunc {
                name,
                ret_ty: LlvmType::Void,
                params: Vec::new(),
                is_varargs: false,
                blocks: Vec::new(),
                header_error: Some(format!("failed to parse return type in `{prefix}`: {e}")),
            };
        }
    };

    // Parse parameter list `(...)`.
    let raw_params = match nc.read_balanced(b'(', b')') {
        Ok(p) => p,
        Err(e) => {
            return ParsedFunc {
                name,
                ret_ty,
                params: Vec::new(),
                is_varargs: false,
                blocks: Vec::new(),
                header_error: Some(format!("failed to parse parameter list: {e}")),
            };
        }
    };
    let params_inner = raw_params[1..raw_params.len() - 1].trim();
    let mut params = Vec::new();
    let mut is_varargs = false;
    let mut next_unnamed: u64 = 0;

    if !params_inner.is_empty() {
        for part in split_top_level_commas(params_inner) {
            let p = part.trim();
            if p == "..." {
                is_varargs = true;
                continue;
            }
            let mut ac = Cursor::new(p);
            let pty = match parse_type(&mut ac) {
                Ok(t) => t,
                Err(e) => {
                    return ParsedFunc {
                        name,
                        ret_ty,
                        params,
                        is_varargs,
                        blocks: Vec::new(),
                        header_error: Some(format!("failed to parse param `{p}`: {e}")),
                    };
                }
            };
            // Check for byval/sret/inalloca ABI attributes that cannot be lowered as flat scalars.
            if p.contains("byval(") || p.contains("sret(") || p.contains("inalloca(") {
                return ParsedFunc {
                    name,
                    ret_ty,
                    params,
                    is_varargs,
                    blocks: Vec::new(),
                    header_error: Some(format!("unsupported aggregate ABI param `{p}`")),
                };
            }
            skip_attrs(&mut ac);
            let pname = if ac.peek() == Some(b'%') {
                match ac.read_sigil_name(b'%') {
                    Ok(n) => {
                        if let Ok(num) = n.parse::<u64>() {
                            next_unnamed = next_unnamed.max(num + 1);
                        }
                        n
                    }
                    Err(_) => {
                        let id = next_unnamed.to_string();
                        next_unnamed += 1;
                        id
                    }
                }
            } else {
                let id = next_unnamed.to_string();
                next_unnamed += 1;
                id
            };
            params.push((pty, pname));
        }
    }

    // Parse basic blocks and instructions.
    let mut blocks: Vec<ParsedBlock> = Vec::new();
    let entry_default_label = next_unnamed.to_string();
    let mut cur_block: Option<ParsedBlock> = None;

    for line in body_lines {
        if let Some(lbl) = try_parse_block_label(line) {
            if let Some(b) = cur_block.take() {
                blocks.push(b);
            }
            cur_block = Some(ParsedBlock {
                label: lbl,
                insts: Vec::new(),
            });
            continue;
        }

        if cur_block.is_none() {
            cur_block = Some(ParsedBlock {
                label: entry_default_label.clone(),
                insts: Vec::new(),
            });
        }

        let clean = strip_trailing_metadata(line);
        let inst = parse_instruction(clean);
        cur_block.as_mut().unwrap().insts.push(inst);
    }
    if let Some(b) = cur_block.take() {
        blocks.push(b);
    }

    ParsedFunc {
        name,
        ret_ty,
        params,
        is_varargs,
        blocks,
        header_error: None,
    }
}

/// Detect a basic block label line such as `6:`, `entry:`, `loop.body:`, or `"bb.1":`.
fn try_parse_block_label(line: &str) -> Option<String> {
    let t = line.trim();
    if t.starts_with('%') || !t.ends_with(':') {
        return None;
    }
    let body = &t[..t.len() - 1];
    if body.is_empty() {
        return None;
    }
    if body.starts_with('"') && body.ends_with('"') && body.len() >= 2 {
        return Some(body[1..body.len() - 1].to_string());
    }
    if body.bytes().all(is_llvm_name_char) {
        Some(body.to_string())
    } else {
        None
    }
}

/// Parse a single LLVM IR instruction line (with comments and trailing metadata already stripped).
fn parse_instruction(line: &str) -> ParsedInst {
    let mut c = Cursor::new(line.trim());

    // Optional `%dst = ` assignment prefix.
    let dst: Option<String> = if c.peek() == Some(b'%') {
        let saved = c;
        if let Ok(name) = c.read_sigil_name(b'%') {
            if c.eat_byte(b'=') {
                Some(name)
            } else {
                c = saved;
                None
            }
        } else {
            c = saved;
            None
        }
    } else {
        None
    };

    // Handle `tail call`, `musttail call`, `notail call`
    let saved_pre_tail = c;
    if let Some(w) = c.read_word() {
        if matches!(w, "tail" | "musttail" | "notail") {
            // Keep advanced cursor; next word should be `call`.
        } else {
            c = saved_pre_tail;
        }
    }

    let Some(opcode) = c.read_word() else {
        return ParsedInst::Unsupported(format!("empty instruction `{line}`"));
    };

    let res = match opcode {
        "alloca" => parse_alloca(dst, &mut c),
        "phi" => parse_phi(dst, &mut c),
        "add" | "sub" | "mul" | "sdiv" | "udiv" | "srem" | "urem" | "and" | "or" | "xor"
        | "shl" | "ashr" | "lshr" | "fadd" | "fsub" | "fmul" | "fdiv" => {
            parse_binop(dst, opcode, &mut c)
        }
        "fneg" => parse_fneg(dst, &mut c),
        "icmp" => parse_icmp(dst, &mut c),
        "fcmp" => parse_fcmp(dst, &mut c),
        "select" => parse_select(dst, &mut c),
        "sext" | "zext" | "trunc" | "bitcast" | "ptrtoint" | "inttoptr" | "sitofp" | "uitofp"
        | "fptosi" | "fptoui" | "fpext" | "fptrunc" => parse_cast(dst, opcode, &mut c),
        "getelementptr" => parse_gep(dst, &mut c),
        "load" => parse_load(dst, &mut c),
        "store" => parse_store(&mut c),
        "call" => parse_call(dst, &mut c),
        "freeze" => parse_freeze(dst, &mut c),
        "br" => parse_br(&mut c),
        "switch" => parse_switch(&mut c),
        "ret" => parse_ret(&mut c),
        "unreachable" => Ok(ParsedInst::Unreachable),
        other => Err(format!("unsupported opcode `{other}`")),
    };

    match res {
        Ok(inst) => inst,
        Err(reason) => ParsedInst::Unsupported(reason),
    }
}

fn parse_alloca(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "alloca missing destination".to_string())?;
    while c.eat_keyword("inalloca") || c.eat_keyword("swifterror") {}
    let ty = parse_type(c)?;
    let mut count = None;
    if c.eat_byte(b',') {
        let saved = *c;
        if !c.eat_keyword("align") && !c.eat_keyword("addrspace") {
            *c = saved;
            let cty = parse_type(c)?;
            let cval = parse_val(c, Some(&cty))?;
            count = Some((cty, cval));
        }
    }
    Ok(ParsedInst::Alloca { dst, ty, count })
}

fn parse_phi(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "phi missing destination".to_string())?;
    skip_fast_math_flags(c);
    let ty = parse_type(c)?;
    let mut incoming = Vec::new();
    loop {
        c.skip_ws();
        if c.peek() != Some(b'[') {
            break;
        }
        let raw = c.read_balanced(b'[', b']')?;
        let inner = raw[1..raw.len() - 1].trim();
        let parts = split_top_level_commas(inner);
        if parts.len() != 2 {
            return Err(format!("malformed phi entry `{raw}`"));
        }
        let mut vc = Cursor::new(parts[0]);
        let val = parse_val(&mut vc, Some(&ty))?;
        let mut lc = Cursor::new(parts[1]);
        let pred = lc.read_sigil_name(b'%')?;
        incoming.push((val, pred));
        if !c.eat_byte(b',') {
            break;
        }
    }
    if incoming.is_empty() {
        return Err("phi has no incoming entries".into());
    }
    Ok(ParsedInst::Phi { dst, ty, incoming })
}

fn parse_binop(dst: Option<String>, opcode: &str, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| format!("{opcode} missing destination"))?;
    let op = match opcode {
        "add" => BinOpKind::Add,
        "sub" => BinOpKind::Sub,
        "mul" => BinOpKind::Mul,
        "sdiv" => BinOpKind::SDiv,
        "udiv" => BinOpKind::UDiv,
        "srem" => BinOpKind::SRem,
        "urem" => BinOpKind::URem,
        "and" => BinOpKind::And,
        "or" => BinOpKind::Or,
        "xor" => BinOpKind::Xor,
        "shl" => BinOpKind::Shl,
        "ashr" => BinOpKind::AShr,
        "lshr" => BinOpKind::LShr,
        "fadd" => BinOpKind::FAdd,
        "fsub" => BinOpKind::FSub,
        "fmul" => BinOpKind::FMul,
        "fdiv" => BinOpKind::FDiv,
        _ => unreachable!(),
    };
    // Strip integer overflow/exact/disjoint flags and FP fast-math flags.
    loop {
        let saved = *c;
        match c.read_word() {
            Some("nsw" | "nuw" | "exact" | "disjoint") => {}
            Some("nnan" | "ninf" | "nsz" | "arcp" | "contract" | "afn" | "reassoc" | "fast") => {}
            _ => {
                *c = saved;
                break;
            }
        }
    }
    let ty = parse_type(c)?;
    let lhs = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err(format!("expected ',' in `{opcode}`"));
    }
    let rhs = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::BinOp {
        dst,
        op,
        ty,
        lhs,
        rhs,
    })
}

fn parse_fneg(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "fneg missing destination".to_string())?;
    skip_fast_math_flags(c);
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::FNeg { dst, ty, val })
}

fn parse_icmp(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "icmp missing destination".to_string())?;
    let _ = c.eat_keyword("samesign");
    let pred_str = c
        .read_word()
        .ok_or_else(|| "icmp missing predicate".to_string())?;
    let pred = match pred_str {
        "eq" => ICmpPred::Eq,
        "ne" => ICmpPred::Ne,
        "slt" => ICmpPred::Slt,
        "sle" => ICmpPred::Sle,
        "sgt" => ICmpPred::Sgt,
        "sge" => ICmpPred::Sge,
        "ult" => ICmpPred::Ult,
        "ule" => ICmpPred::Ule,
        "ugt" => ICmpPred::Ugt,
        "uge" => ICmpPred::Uge,
        other => return Err(format!("unknown icmp predicate `{other}`")),
    };
    let ty = parse_type(c)?;
    let lhs = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in icmp".into());
    }
    let rhs = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::ICmp {
        dst,
        pred,
        ty,
        lhs,
        rhs,
    })
}

fn parse_fcmp(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "fcmp missing destination".to_string())?;
    skip_fast_math_flags(c);
    let pred_str = c
        .read_word()
        .ok_or_else(|| "fcmp missing predicate".to_string())?;
    let pred = match pred_str {
        "false" => FCmpPred::False,
        "oeq" => FCmpPred::Oeq,
        "ogt" => FCmpPred::Ogt,
        "oge" => FCmpPred::Oge,
        "olt" => FCmpPred::Olt,
        "ole" => FCmpPred::Ole,
        "one" => FCmpPred::One,
        "ord" => FCmpPred::Ord,
        "uno" => FCmpPred::Uno,
        "ueq" => FCmpPred::Ueq,
        "ugt" => FCmpPred::Ugt,
        "uge" => FCmpPred::Uge,
        "ult" => FCmpPred::Ult,
        "ule" => FCmpPred::Ule,
        "une" => FCmpPred::Une,
        "true" => FCmpPred::True,
        other => return Err(format!("unknown fcmp predicate `{other}`")),
    };
    let ty = parse_type(c)?;
    let lhs = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in fcmp".into());
    }
    let rhs = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::FCmp {
        dst,
        pred,
        ty,
        lhs,
        rhs,
    })
}

fn parse_select(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "select missing destination".to_string())?;
    skip_fast_math_flags(c);
    let cond_ty = parse_type(c)?;
    let cond = parse_val(c, Some(&cond_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after select cond".into());
    }
    let ty = parse_type(c)?;
    let tval = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after select true value".into());
    }
    let _ty2 = parse_type(c)?;
    let fval = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::Select {
        dst,
        cond_ty,
        cond,
        ty,
        tval,
        fval,
    })
}

fn parse_cast(dst: Option<String>, opcode: &str, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| format!("{opcode} missing destination"))?;
    let kind = match opcode {
        "sext" => CastKind::SExt,
        "zext" => CastKind::ZExt,
        "trunc" => CastKind::Trunc,
        "bitcast" => CastKind::Bitcast,
        "ptrtoint" => CastKind::PtrToInt,
        "inttoptr" => CastKind::IntToPtr,
        "sitofp" => CastKind::SIToFP,
        "uitofp" => CastKind::UIToFP,
        "fptosi" => CastKind::FPToSI,
        "fptoui" => CastKind::FPToUI,
        "fpext" => CastKind::FPExt,
        "fptrunc" => CastKind::FPTrunc,
        _ => unreachable!(),
    };
    while c.eat_keyword("nneg") || c.eat_keyword("nuw") || c.eat_keyword("nsw") {}
    let src_ty = parse_type(c)?;
    let val = parse_val(c, Some(&src_ty))?;
    if !c.eat_keyword("to") {
        return Err(format!("expected 'to' in `{opcode}`"));
    }
    let dst_ty = parse_type(c)?;
    Ok(ParsedInst::Cast {
        dst,
        kind,
        src_ty,
        val,
        dst_ty,
    })
}

fn parse_gep(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "getelementptr missing destination".to_string())?;
    while c.eat_keyword("inbounds") || c.eat_keyword("nuw") || c.eat_keyword("nusw") {
        // Optional `inrange`
    }
    let base_ty = parse_type(c)?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after getelementptr base type".into());
    }
    let ptr_ty = parse_type(c)?;
    let base = parse_val(c, Some(&ptr_ty))?;
    let mut indices = Vec::new();
    while c.eat_byte(b',') {
        let _ = c.eat_keyword("inrange");
        let ity = parse_type(c)?;
        let ival = parse_val(c, Some(&ity))?;
        indices.push((ity, ival));
    }
    Ok(ParsedInst::Gep {
        dst,
        base_ty,
        base,
        indices,
    })
}

fn parse_load(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "load missing destination".to_string())?;
    if c.eat_keyword("atomic") {
        return Err("unsupported atomic load".into());
    }
    let _ = c.eat_keyword("volatile");
    let ty = parse_type(c)?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in load".into());
    }
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    Ok(ParsedInst::Load { dst, ty, ptr })
}

fn parse_store(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    if c.eat_keyword("atomic") {
        return Err("unsupported atomic store".into());
    }
    let _ = c.eat_keyword("volatile");
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in store".into());
    }
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    Ok(ParsedInst::Store { ty, val, ptr })
}

fn parse_call(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    skip_fast_math_flags(c);
    skip_attrs(c);
    let ret_ty = parse_type(c)?;
    // Skip optional function-type signature `(i64, ...)` for vararg calls.
    c.skip_ws();
    if c.peek() == Some(b'(') {
        let _ = c.read_balanced(b'(', b')')?;
    }
    c.skip_ws();
    if c.peek() != Some(b'@') {
        return Err("unsupported indirect or inline-asm call".into());
    }
    let callee = c.read_sigil_name(b'@')?;
    let raw_args = c.read_balanced(b'(', b')')?;
    let inner = raw_args[1..raw_args.len() - 1].trim();
    let mut args = Vec::new();
    if !inner.is_empty() {
        for part in split_top_level_commas(inner) {
            let p = part.trim();
            if p.starts_with("metadata ") {
                continue;
            }
            let mut ac = Cursor::new(p);
            let aty = parse_type(&mut ac)?;
            skip_attrs(&mut ac);
            let aval = parse_val(&mut ac, Some(&aty))?;
            args.push((aty, aval));
        }
    }
    Ok(ParsedInst::Call {
        dst,
        ret_ty,
        callee,
        args,
    })
}

fn parse_freeze(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "freeze missing destination".to_string())?;
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::Freeze { dst, ty, val })
}

fn parse_br(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    if c.eat_keyword("label") {
        let target = c.read_sigil_name(b'%')?;
        return Ok(ParsedInst::BrUncond { target });
    }
    let cty = parse_type(c)?;
    let cond = parse_val(c, Some(&cty))?;
    if !c.eat_byte(b',') || !c.eat_keyword("label") {
        return Err("malformed conditional br (true target)".into());
    }
    let true_target = c.read_sigil_name(b'%')?;
    if !c.eat_byte(b',') || !c.eat_keyword("label") {
        return Err("malformed conditional br (false target)".into());
    }
    let false_target = c.read_sigil_name(b'%')?;
    Ok(ParsedInst::BrCond {
        cond,
        true_target,
        false_target,
    })
}

fn parse_switch(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') || !c.eat_keyword("label") {
        return Err("malformed switch default label".into());
    }
    let default_target = c.read_sigil_name(b'%')?;
    let raw_cases = c.read_balanced(b'[', b']')?;
    let inner = raw_cases[1..raw_cases.len() - 1].trim();
    let mut cc = Cursor::new(inner);
    let mut cases = Vec::new();
    while !cc.is_eof() {
        let cty = parse_type(&mut cc)?;
        let cval = parse_val(&mut cc, Some(&cty))?;
        let cv = match cval {
            Val::Int(n) => n,
            _ => return Err("non-integer switch case".into()),
        };
        if !cc.eat_byte(b',') || !cc.eat_keyword("label") {
            return Err("malformed switch case label".into());
        }
        let target = cc.read_sigil_name(b'%')?;
        cases.push((cv, target));
    }
    Ok(ParsedInst::Switch {
        ty,
        val,
        default_target,
        cases,
    })
}

fn parse_ret(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    if c.eat_keyword("void") {
        return Ok(ParsedInst::Ret { val: None });
    }
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::Ret {
        val: Some((ty, val)),
    })
}

// ============================================================================
// 3. LLVM-Level Pre-Passes: Single-Store Ptr-Alloca Prop & Alloca-Escaping Inlining
// ============================================================================

fn rewrite_val(val: &mut Val, map: &HashMap<String, Val>) {
    if let Val::Local(name) = val {
        let mut cur = name.as_str();
        let mut seen = 0;
        while let Some(repl) = map.get(cur) {
            seen += 1;
            if seen > 32 {
                break;
            }
            match repl {
                Val::Local(next) => cur = next.as_str(),
                other => {
                    *val = other.clone();
                    return;
                }
            }
        }
        if cur != name.as_str() {
            *name = cur.to_string();
        }
    }
}

fn rewrite_inst_vals(inst: &mut ParsedInst, map: &HashMap<String, Val>) {
    match inst {
        ParsedInst::Alloca {
            count: Some((_, v)),
            ..
        } => rewrite_val(v, map),
        ParsedInst::Phi { incoming, .. } => {
            for (v, _) in incoming {
                rewrite_val(v, map);
            }
        }
        ParsedInst::BinOp { lhs, rhs, .. }
        | ParsedInst::ICmp { lhs, rhs, .. }
        | ParsedInst::FCmp { lhs, rhs, .. } => {
            rewrite_val(lhs, map);
            rewrite_val(rhs, map);
        }
        ParsedInst::FNeg { val, .. }
        | ParsedInst::Cast { val, .. }
        | ParsedInst::Freeze { val, .. } => rewrite_val(val, map),
        ParsedInst::Select {
            cond, tval, fval, ..
        } => {
            rewrite_val(cond, map);
            rewrite_val(tval, map);
            rewrite_val(fval, map);
        }
        ParsedInst::Gep { base, indices, .. } => {
            rewrite_val(base, map);
            for (_, v) in indices {
                rewrite_val(v, map);
            }
        }
        ParsedInst::Load { ptr, .. } => rewrite_val(ptr, map),
        ParsedInst::Store { val, ptr, .. } => {
            rewrite_val(val, map);
            rewrite_val(ptr, map);
        }
        ParsedInst::Call { args, .. } => {
            for (_, v) in args {
                rewrite_val(v, map);
            }
        }
        ParsedInst::BrCond { cond, .. } => rewrite_val(cond, map),
        ParsedInst::Switch { val, .. } => rewrite_val(val, map),
        ParsedInst::Ret { val: Some((_, v)) } => rewrite_val(v, map),
        _ => {}
    }
}

fn rename_inst_all(
    inst: &mut ParsedInst,
    prefix: &str,
    param_map: &HashMap<String, Val>,
) {
    let rename_v = |v: &mut Val| {
        if let Val::Local(name) = v {
            if let Some(repl) = param_map.get(name.as_str()) {
                *v = repl.clone();
            } else {
                *name = format!("{prefix}{name}");
            }
        }
    };
    let rename_d = |d: &mut String| {
        *d = format!("{prefix}{d}");
    };
    let rename_lbl = |l: &mut String| {
        *l = format!("{prefix}{l}");
    };

    match inst {
        ParsedInst::Alloca { dst, count, .. } => {
            rename_d(dst);
            if let Some((_, v)) = count {
                rename_v(v);
            }
        }
        ParsedInst::Phi { dst, incoming, .. } => {
            rename_d(dst);
            for (v, lbl) in incoming {
                rename_v(v);
                rename_lbl(lbl);
            }
        }
        ParsedInst::BinOp { dst, lhs, rhs, .. }
        | ParsedInst::ICmp { dst, lhs, rhs, .. }
        | ParsedInst::FCmp { dst, lhs, rhs, .. } => {
            rename_d(dst);
            rename_v(lhs);
            rename_v(rhs);
        }
        ParsedInst::FNeg { dst, val, .. }
        | ParsedInst::Cast { dst, val, .. }
        | ParsedInst::Freeze { dst, val, .. } => {
            rename_d(dst);
            rename_v(val);
        }
        ParsedInst::Select {
            dst,
            cond,
            tval,
            fval,
            ..
        } => {
            rename_d(dst);
            rename_v(cond);
            rename_v(tval);
            rename_v(fval);
        }
        ParsedInst::Gep {
            dst, base, indices, ..
        } => {
            rename_d(dst);
            rename_v(base);
            for (_, v) in indices {
                rename_v(v);
            }
        }
        ParsedInst::Load { dst, ptr, .. } => {
            rename_d(dst);
            rename_v(ptr);
        }
        ParsedInst::Store { val, ptr, .. } => {
            rename_v(val);
            rename_v(ptr);
        }
        ParsedInst::Call { dst, args, .. } => {
            if let Some(d) = dst {
                rename_d(d);
            }
            for (_, v) in args {
                rename_v(v);
            }
        }
        ParsedInst::BrUncond { target } => rename_lbl(target),
        ParsedInst::BrCond {
            cond,
            true_target,
            false_target,
        } => {
            rename_v(cond);
            rename_lbl(true_target);
            rename_lbl(false_target);
        }
        ParsedInst::Switch {
            val,
            default_target,
            cases,
            ..
        } => {
            rename_v(val);
            rename_lbl(default_target);
            for (_, t) in cases {
                rename_lbl(t);
            }
        }
        ParsedInst::Ret { val } => {
            if let Some((_, v)) = val {
                rename_v(v);
            }
        }
        ParsedInst::Unreachable | ParsedInst::Unsupported(_) => {}
    }
}

/// Promote single-store dominating `alloca ptr` slots (such as Clang `-O0` `this` pointer
/// spills: `%slot = alloca ptr; store ptr %p, ptr %slot; %v = load ptr, ptr %slot`) so
/// downstream SROA and alloca-escape analysis see the underlying pointer directly.
fn propagate_single_store_ptr_allocas(func: &mut ParsedFunc) {
    loop {
        let mut ptr_allocas: HashSet<String> = HashSet::new();
        for b in &func.blocks {
            for inst in &b.insts {
                if let ParsedInst::Alloca {
                    dst,
                    ty: LlvmType::Ptr,
                    count: None,
                } = inst
                {
                    ptr_allocas.insert(dst.clone());
                }
            }
        }
        if ptr_allocas.is_empty() {
            break;
        }

        // Count stores and check for escaping uses for each `alloca ptr`.
        // Record (block_idx, inst_idx, stored_val) for the single store.
        let mut stores: HashMap<String, Vec<(usize, usize, Val)>> = HashMap::new();
        let mut loads: HashMap<String, Vec<(usize, usize, String)>> = HashMap::new();
        let mut escaped: HashSet<String> = HashSet::new();

        let mut mark_use = |v: &Val| {
            if let Val::Local(n) = v {
                if ptr_allocas.contains(n) {
                    escaped.insert(n.clone());
                }
            }
        };

        for (bi, b) in func.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                match inst {
                    ParsedInst::Store {
                        ty: LlvmType::Ptr,
                        val,
                        ptr: Val::Local(p),
                    } if ptr_allocas.contains(p) => {
                        mark_use(val);
                        stores.entry(p.clone()).or_default().push((bi, ii, val.clone()));
                    }
                    ParsedInst::Load {
                        dst,
                        ty: LlvmType::Ptr,
                        ptr: Val::Local(p),
                    } if ptr_allocas.contains(p) => {
                        loads.entry(p.clone()).or_default().push((bi, ii, dst.clone()));
                    }
                    ParsedInst::Call { callee, .. } if is_ignorable_intrinsic(callee) => {}
                    other => visit_inst_vals(other, &mut mark_use),
                }
            }
        }

        let mut repl_map: HashMap<String, Val> = HashMap::new();
        let mut dead_allocas: HashSet<String> = HashSet::new();
        for a in &ptr_allocas {
            if escaped.contains(a) {
                continue;
            }
            let Some(st_list) = stores.get(a) else {
                continue;
            };
            if st_list.len() != 1 {
                continue;
            }
            let (sbi, sii, ref stored_val) = st_list[0];
            // Safe if all loads occur either in the same block after the store,
            // or if the store is in the entry block (bi == 0) which dominates all blocks.
            let ld_list = loads.get(a).map(|v| v.as_slice()).unwrap_or(&[]);
            let all_dominated = ld_list.iter().all(|(lbi, lii, _)| {
                (*lbi == sbi && *lii > sii) || (sbi == 0 && *lbi != 0)
            });
            if !all_dominated {
                continue;
            }
            for (_, _, ldst) in ld_list {
                repl_map.insert(ldst.clone(), stored_val.clone());
            }
            dead_allocas.insert(a.clone());
        }

        if dead_allocas.is_empty() {
            break;
        }

        for b in &mut func.blocks {
            b.insts.retain(|inst| match inst {
                ParsedInst::Alloca { dst, .. } => !dead_allocas.contains(dst),
                ParsedInst::Store {
                    ptr: Val::Local(p), ..
                } => !dead_allocas.contains(p),
                ParsedInst::Load {
                    ptr: Val::Local(p), ..
                } => !dead_allocas.contains(p),
                _ => true,
            });
            for inst in &mut b.insts {
                rewrite_inst_vals(inst, &repl_map);
            }
        }
    }
}

fn visit_inst_vals<F: FnMut(&Val)>(inst: &ParsedInst, f: &mut F) {
    match inst {
        ParsedInst::Alloca {
            count: Some((_, v)),
            ..
        } => f(v),
        ParsedInst::Phi { incoming, .. } => {
            for (v, _) in incoming {
                f(v);
            }
        }
        ParsedInst::BinOp { lhs, rhs, .. }
        | ParsedInst::ICmp { lhs, rhs, .. }
        | ParsedInst::FCmp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        ParsedInst::FNeg { val, .. }
        | ParsedInst::Cast { val, .. }
        | ParsedInst::Freeze { val, .. } => f(val),
        ParsedInst::Select {
            cond, tval, fval, ..
        } => {
            f(cond);
            f(tval);
            f(fval);
        }
        ParsedInst::Gep { base, indices, .. } => {
            f(base);
            for (_, v) in indices {
                f(v);
            }
        }
        ParsedInst::Load { ptr, .. } => f(ptr),
        ParsedInst::Store { val, ptr, .. } => {
            f(val);
            f(ptr);
        }
        ParsedInst::Call { args, .. } => {
            for (_, v) in args {
                f(v);
            }
        }
        ParsedInst::BrCond { cond, .. } => f(cond),
        ParsedInst::Switch { val, .. } => f(val),
        ParsedInst::Ret { val: Some((_, v)) } => f(v),
        _ => {}
    }
}

/// Collect all SSA names in `func` that are derived from an `alloca` (directly or via GEP/bitcast).
fn collect_alloca_derived(func: &ParsedFunc) -> HashSet<String> {
    let mut derived = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Alloca { dst, .. } = inst {
                derived.insert(dst.clone());
            }
        }
    }
    loop {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                match inst {
                    ParsedInst::Gep {
                        dst,
                        base: Val::Local(p),
                        ..
                    }
                    | ParsedInst::Cast {
                        dst,
                        kind: CastKind::Bitcast,
                        val: Val::Local(p),
                        ..
                    }
                    | ParsedInst::Freeze {
                        dst,
                        val: Val::Local(p),
                        ..
                    } if derived.contains(p) => {
                        if derived.insert(dst.clone()) {
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    derived
}

/// Inline intra-module calls that receive an `alloca`-derived pointer argument (e.g. C++
/// `-O0` constructors & member methods receiving `this = %alloca`), enabling SROA to
/// promote the object's fields into registers with zero stack pointer requirements.
fn inline_alloca_escaping_calls(
    func: &mut ParsedFunc,
    all_funcs: &HashMap<String, ParsedFunc>,
) {
    let mut inline_counter = 0usize;
    let mut inlined_from: HashSet<String> = HashSet::new();
    inlined_from.insert(func.name.clone());

    loop {
        propagate_single_store_ptr_allocas(func);
        if inline_counter >= MAX_INLINES_PER_FN {
            break;
        }
        let alloca_derived = collect_alloca_derived(func);
        if alloca_derived.is_empty() {
            break;
        }

        // Find the first call passing an alloca-derived pointer to a local defined callee.
        let mut target_site: Option<(usize, usize, String)> = None;
        'search: for (bi, b) in func.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if let ParsedInst::Call { callee, args, .. } = inst {
                    if is_ignorable_intrinsic(callee) || callee.starts_with("llvm.") {
                        continue;
                    }
                    let passes_alloca = args.iter().any(|(_, v)| {
                        matches!(v, Val::Local(n) if alloca_derived.contains(n))
                    });
                    if !passes_alloca {
                        continue;
                    }
                    if let Some(cf) = all_funcs.get(callee) {
                        if cf.header_error.is_some()
                            || cf.is_varargs
                            || cf.blocks.is_empty()
                            || cf.name == func.name
                            || cf.params.len() != args.len()
                        {
                            continue;
                        }
                        let c_insts: usize = cf.blocks.iter().map(|cb| cb.insts.len()).sum();
                        let has_unsup = cf.blocks.iter().any(|cb| {
                            cb.insts
                                .iter()
                                .any(|i| matches!(i, ParsedInst::Unsupported(_)))
                        });
                        if c_insts <= MAX_INLINE_CALLEE_INSTS && !has_unsup {
                            target_site = Some((bi, ii, callee.clone()));
                            break 'search;
                        }
                    }
                }
            }
        }

        let Some((call_bi, call_ii, callee_name)) = target_site else {
            break;
        };
        let Some(callee_orig) = all_funcs.get(&callee_name) else {
            break;
        };
        // Guard against direct or indirect self-recursion inside the callee.
        let calls_self = callee_orig.blocks.iter().any(|cb| {
            cb.insts.iter().any(|i| {
                matches!(i, ParsedInst::Call { callee, .. } if callee == &callee_name || callee == &func.name)
            })
        });
        if calls_self {
            break;
        }

        inline_counter += 1;
        let prefix = format!("__inl{inline_counter}_");
        let cont_label = format!("{prefix}cont");

        // Extract call details and split caller block.
        let old_block_label = func.blocks[call_bi].label.clone();
        let after_insts = func.blocks[call_bi].insts.split_off(call_ii + 1);
        let call_inst = func.blocks[call_bi].insts.pop().unwrap();
        let (call_dst, call_ret_ty, call_args) = match call_inst {
            ParsedInst::Call {
                dst, ret_ty, args, ..
            } => (dst, ret_ty, args),
            _ => unreachable!(),
        };

        // Build parameter substitution map.
        let mut param_map: HashMap<String, Val> = HashMap::new();
        for ((_, pname), (_, arg_val)) in callee_orig.params.iter().zip(call_args.iter()) {
            param_map.insert(pname.clone(), arg_val.clone());
        }

        // Clone and rename callee blocks, replacing `ret` with `br label %cont_label`.
        let mut cloned_blocks = callee_orig.blocks.clone();
        let callee_entry = format!("{prefix}{}", cloned_blocks[0].label);
        let mut ret_incoming: Vec<(Val, String)> = Vec::new();

        for cb in &mut cloned_blocks {
            cb.label = format!("{prefix}{}", cb.label);
            for inst in &mut cb.insts {
                rename_inst_all(inst, &prefix, &param_map);
            }
            if let Some(ParsedInst::Ret { val }) = cb.insts.last().cloned() {
                cb.insts.pop();
                if let Some((_, rv)) = val {
                    ret_incoming.push((rv, cb.label.clone()));
                }
                cb.insts.push(ParsedInst::BrUncond {
                    target: cont_label.clone(),
                });
            }
        }

        // Update caller block to jump into callee entry.
        func.blocks[call_bi].insts.push(ParsedInst::BrUncond {
            target: callee_entry,
        });

        // Build continuation block with result binding (if call produced a value).
        let mut cont_insts = Vec::new();
        if let Some(dst_name) = call_dst {
            if ret_incoming.len() == 1 {
                // Single return: propagate directly via `Freeze` (transparent for ptr aliases too!).
                let rv = ret_incoming[0].0.clone();
                if call_ret_ty == LlvmType::Ptr {
                    // Replace uses of `dst_name` directly so ptr-alloca analysis sees the origin!
                    let mut single_repl = HashMap::new();
                    single_repl.insert(dst_name, rv);
                    let mut after_mut = after_insts;
                    for inst in &mut after_mut {
                        rewrite_inst_vals(inst, &single_repl);
                    }
                    // Also rewrite any other blocks referencing `dst_name`.
                    for (bi, b) in func.blocks.iter_mut().enumerate() {
                        if bi != call_bi {
                            for inst in &mut b.insts {
                                rewrite_inst_vals(inst, &single_repl);
                            }
                        }
                    }
                    cont_insts.extend(after_mut);
                } else {
                    cont_insts.push(ParsedInst::Freeze {
                        dst: dst_name,
                        ty: call_ret_ty,
                        val: rv,
                    });
                    cont_insts.extend(after_insts);
                }
            } else if !ret_incoming.is_empty() {
                cont_insts.push(ParsedInst::Phi {
                    dst: dst_name,
                    ty: call_ret_ty,
                    incoming: ret_incoming,
                });
                cont_insts.extend(after_insts);
            } else {
                cont_insts.extend(after_insts);
            }
        } else {
            cont_insts.extend(after_insts);
        }

        // Update any PHI nodes in other blocks that listed `old_block_label` as predecessor
        // to now list `cont_label` (since `cont_label` now holds the original terminator).
        for b in &mut func.blocks {
            for inst in &mut b.insts {
                if let ParsedInst::Phi { incoming, .. } = inst {
                    for (_, pred) in incoming {
                        if *pred == old_block_label {
                            *pred = cont_label.clone();
                        }
                    }
                }
            }
        }

        // Insert cloned callee blocks + continuation block immediately after `call_bi`.
        let cont_block = ParsedBlock {
            label: cont_label,
            insts: cont_insts,
        };
        let insert_pos = call_bi + 1;
        let mut inserted = cloned_blocks;
        inserted.push(cont_block);
        func.blocks.splice(insert_pos..insert_pos, inserted);
    }

    propagate_single_store_ptr_allocas(func);
}

// ============================================================================
// 4. Alloca SROA Analysis
// ============================================================================

struct SroaPlan {
    /// SSA pointer value name -> `(root_alloca_name, byte_offset)`.
    ptr_map: HashMap<String, (String, i64)>,
    /// Promoted `(root_alloca_name, byte_offset)` -> `(slot_vreg, slot_width_bits)`.
    slot_vregs: HashMap<(String, i64), u16>,
}

fn eval_const_gep_offset(
    base_ty: &LlvmType,
    indices: &[(LlvmType, Val)],
    structs: &HashMap<String, LlvmType>,
) -> Option<i64> {
    if indices.is_empty() {
        return Some(0);
    }
    let mut total: i64 = 0;
    let first_idx = match indices[0].1 {
        Val::Int(n) => n as i64,
        _ => return None,
    };
    let (bsz, bal) = type_size_align(base_ty, structs, 0).ok()?;
    let stride = align_up(bsz, bal) as i64;
    total = total.checked_add(first_idx.checked_mul(stride)?)?;

    let mut cur_ty = base_ty.clone();
    for (_, idx_val) in &indices[1..] {
        let iv = match idx_val {
            Val::Int(n) => *n as i64,
            _ => return None,
        };
        let resolved = resolve_type(&cur_ty, structs, 0).ok()?.clone();
        match resolved {
            LlvmType::Struct { packed, fields } => {
                if iv < 0 {
                    return None;
                }
                let (foff, fty) =
                    struct_field_offset_and_type(packed, &fields, iv as usize, structs).ok()?;
                total = total.checked_add(foff as i64)?;
                cur_ty = fty;
            }
            LlvmType::Array(_, elem) => {
                let (esz, eal) = type_size_align(&elem, structs, 0).ok()?;
                let estride = align_up(esz, eal) as i64;
                total = total.checked_add(iv.checked_mul(estride)?)?;
                cur_ty = *elem;
            }
            _ => return None,
        }
    }
    Some(total)
}

fn analyze_sroa(
    func: &ParsedFunc,
    structs: &HashMap<String, LlvmType>,
    next_reg: &mut u16,
) -> Result<SroaPlan, String> {
    let mut ptr_map: HashMap<String, (String, i64)> = HashMap::new();
    let mut escaped: HashSet<String> = HashSet::new();

    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Alloca { dst, ty, count } = inst {
                if let Some((_, cval)) = count {
                    match cval {
                        Val::Int(n) if *n > 0 && *n <= 64 => {}
                        _ => return Err(format!("dynamic/large alloca `%{dst}`")),
                    }
                }
                // Validate layout if aggregate/scalar.
                let _ = type_size_align(ty, structs, 0)
                    .map_err(|e| format!("alloca `%{dst}` layout error: {e}"))?;
                ptr_map.insert(dst.clone(), (dst.clone(), 0));
            }
        }
    }

    if ptr_map.is_empty() {
        return Ok(SroaPlan {
            ptr_map,
            slot_vregs: HashMap::new(),
        });
    }

    // Propagate constant-offset GEPs and bitcasts/freezes from allocas.
    loop {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                match inst {
                    ParsedInst::Gep {
                        dst,
                        base_ty,
                        base: Val::Local(p),
                        indices,
                    } => {
                        if let Some((root, base_off)) = ptr_map.get(p).cloned() {
                            if let Some(delta) = eval_const_gep_offset(base_ty, indices, structs) {
                                let new_off = base_off.saturating_add(delta);
                                if !ptr_map.contains_key(dst) {
                                    ptr_map.insert(dst.clone(), (root, new_off));
                                    changed = true;
                                }
                            } else {
                                escaped.insert(root);
                            }
                        }
                    }
                    ParsedInst::Cast {
                        dst,
                        kind: CastKind::Bitcast,
                        val: Val::Local(p),
                        dst_ty: LlvmType::Ptr,
                        ..
                    }
                    | ParsedInst::Freeze {
                        dst,
                        ty: LlvmType::Ptr,
                        val: Val::Local(p),
                    } => {
                        if let Some(entry) = ptr_map.get(p).cloned() {
                            if !ptr_map.contains_key(dst) {
                                ptr_map.insert(dst.clone(), entry);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Inspect every use of every alloca-derived pointer and collect accessed scalar slots.
    let mut slot_access_sizes: HashMap<(String, i64), u64> = HashMap::new();
    let mark_if_alloca_ptr = |v: &Val,
                              ptr_map: &HashMap<String, (String, i64)>,
                              escaped: &mut HashSet<String>| {
        if let Val::Local(n) = v {
            if let Some((root, _)) = ptr_map.get(n) {
                escaped.insert(root.clone());
            }
        }
    };

    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                ParsedInst::Alloca { .. } => {}
                ParsedInst::Gep {
                    base: Val::Local(p),
                    indices,
                    ..
                } if ptr_map.contains_key(p) => {
                    for (_, iv) in indices {
                        mark_if_alloca_ptr(iv, &ptr_map, &mut escaped);
                    }
                }
                ParsedInst::Cast {
                    kind: CastKind::Bitcast,
                    val: Val::Local(p),
                    dst_ty: LlvmType::Ptr,
                    ..
                }
                | ParsedInst::Freeze {
                    ty: LlvmType::Ptr,
                    val: Val::Local(p),
                    ..
                } if ptr_map.contains_key(p) => {}
                ParsedInst::Load {
                    ty,
                    ptr: Val::Local(p),
                    ..
                } if ptr_map.contains_key(p) => {
                    let (root, off) = ptr_map.get(p).unwrap().clone();
                    if !ty.is_scalar_value() {
                        escaped.insert(root);
                    } else if let Ok((sz, _)) = type_size_align(ty, structs, 0) {
                        let prev = slot_access_sizes.entry((root, off)).or_insert(sz);
                        *prev = (*prev).max(sz);
                    }
                }
                ParsedInst::Store {
                    ty,
                    val,
                    ptr: Val::Local(p),
                } if ptr_map.contains_key(p) => {
                    mark_if_alloca_ptr(val, &ptr_map, &mut escaped);
                    let (root, off) = ptr_map.get(p).unwrap().clone();
                    if !ty.is_scalar_value() {
                        escaped.insert(root);
                    } else if let Ok((sz, _)) = type_size_align(ty, structs, 0) {
                        let prev = slot_access_sizes.entry((root, off)).or_insert(sz);
                        *prev = (*prev).max(sz);
                    }
                }
                ParsedInst::Call { callee, .. } if is_ignorable_intrinsic(callee) => {}
                other => visit_inst_vals(other, &mut |v| {
                    mark_if_alloca_ptr(v, &ptr_map, &mut escaped);
                }),
            }
        }
    }

    // Check for overlapping partial-width accesses on different offsets of the same alloca.
    let mut by_root: HashMap<String, Vec<(i64, u64)>> = HashMap::new();
    for ((root, off), sz) in &slot_access_sizes {
        by_root.entry(root.clone()).or_default().push((*off, *sz));
    }
    for (root, mut ranges) in by_root {
        ranges.sort_by_key(|&(o, _)| o);
        for w in ranges.windows(2) {
            let (o1, s1) = w[0];
            let (o2, _) = w[1];
            if o1 + (s1 as i64) > o2 {
                escaped.insert(root.clone());
                break;
            }
        }
    }

    if !escaped.is_empty() {
        let mut names: Vec<String> = escaped.into_iter().collect();
        names.sort();
        return Err(format!(
            "escaping alloca ({}) requires stack memory",
            names.join(", ")
        ));
    }

    // Allocate a dedicated scalar vreg for each accessed `(root, off)` slot in deterministic order.
    let mut slot_keys: Vec<(String, i64)> = slot_access_sizes.into_keys().collect();
    slot_keys.sort();
    let mut slot_vregs = HashMap::new();
    for key in slot_keys {
        let r = *next_reg;
        *next_reg = next_reg
            .checked_add(1)
            .ok_or_else(|| "vreg overflow".to_string())?;
        slot_vregs.insert(key, r);
    }

    Ok(SroaPlan {
        ptr_map,
        slot_vregs,
    })
}

// ============================================================================
// 5. Lowering LLVM IR -> Flat gpucxx_ir::IrModule
// ============================================================================

fn is_ignorable_intrinsic(name: &str) -> bool {
    name.starts_with("llvm.lifetime.")
        || name.starts_with("llvm.dbg.")
        || name.starts_with("llvm.invariant.")
        || name.starts_with("llvm.var.annotation")
        || name.starts_with("llvm.ptr.annotation")
        || name.starts_with("llvm.experimental.noalias.")
        || name == "llvm.assume"
        || name == "llvm.donothing"
}

struct LoweredFuncDraft {
    name: String,
    param_count: u32,
    reg_count: u32,
    insts: Vec<IrInst>,
    /// Indices into `insts` for `IrOp::Call` instructions and their target callee names.
    call_sites: Vec<(usize, String)>,
}

fn lower_module(parsed: &ParsedModule) -> Result<(IrModule, LlvmImportReport), String> {
    let mut report = LlvmImportReport {
        total_fns: parsed.funcs.len(),
        imported_fns: 0,
        skipped_fns: 0,
        skip_reasons: Vec::new(),
    };

    let func_map: HashMap<String, ParsedFunc> = parsed
        .funcs
        .iter()
        .map(|f| (f.name.clone(), f.clone()))
        .collect();
    let defined_names: HashSet<String> = func_map.keys().cloned().collect();

    let mut drafts: Vec<LoweredFuncDraft> = Vec::new();

    for f in &parsed.funcs {
        match lower_single_function(f, &parsed.structs, &func_map, &defined_names) {
            Ok(draft) => drafts.push(draft),
            Err(reason) => {
                report.skipped_fns += 1;
                report.skip_reasons.push((f.name.clone(), reason));
            }
        }
    }

    // Iteratively drop functions whose intra-module call targets were skipped.
    loop {
        let live: HashSet<String> = drafts.iter().map(|d| d.name.clone()).collect();
        let mut next_drafts = Vec::with_capacity(drafts.len());
        let mut dropped_any = false;
        for d in drafts {
            let missing = d
                .call_sites
                .iter()
                .find(|(_, callee)| !live.contains(callee.as_str()));
            if let Some((_, bad_callee)) = missing {
                report.skipped_fns += 1;
                report.skip_reasons.push((
                    d.name,
                    format!("calls skipped function @{bad_callee}"),
                ));
                dropped_any = true;
            } else {
                next_drafts.push(d);
            }
        }
        drafts = next_drafts;
        if !dropped_any {
            break;
        }
    }

    // Assign final function indices and patch all `IrOp::Call` targets.
    let final_index: HashMap<String, usize> = drafts
        .iter()
        .enumerate()
        .map(|(i, d)| (d.name.clone(), i))
        .collect();

    let mut ir_mod = IrModule::default();
    for mut d in drafts {
        for (inst_idx, callee) in &d.call_sites {
            let target_idx = *final_index
                .get(callee.as_str())
                .ok_or_else(|| format!("internal error: missing callee @{callee}"))?;
            d.insts[*inst_idx].imm = target_idx as i64;
        }
        let inst_offset = ir_mod.insts.len() as u32;
        let inst_count = d.insts.len() as u32;
        ir_mod.func_names.push(d.name);
        ir_mod.funcs.push(IrFuncHeader {
            inst_offset,
            inst_count,
            reg_count: d.reg_count,
            param_count: d.param_count,
        });
        ir_mod.insts.extend(d.insts);
    }

    report.imported_fns = ir_mod.funcs.len();
    Ok((ir_mod, report))
}

struct FnEmitter<'a> {
    structs: &'a HashMap<String, LlvmType>,
    defined_names: &'a HashSet<String>,
    insts: Vec<IrInst>,
    call_sites: Vec<(usize, String)>,
    next_reg: u16,
    ssa_vreg: HashMap<String, u16>,
    sroa: SroaPlan,
    label_ids: HashMap<String, i64>,
    next_label: usize,
    branch_count: usize,
}

impl<'a> FnEmitter<'a> {
    fn alloc_reg(&mut self) -> Result<u16, String> {
        let r = self.next_reg;
        self.next_reg = self
            .next_reg
            .checked_add(1)
            .ok_or_else(|| "function exceeded u16 vreg limit".to_string())?;
        Ok(r)
    }

    fn emit(&mut self, op: IrOp, dst: u16, lhs: u16, rhs: u16, imm: i64) {
        self.insts.push(IrInst::new(op, dst, lhs, rhs, imm));
    }

    fn emit_const(&mut self, imm: i64) -> Result<u16, String> {
        let r = self.alloc_reg()?;
        self.emit(IrOp::ConstI64, r, 0, 0, imm);
        Ok(r)
    }

    fn get_or_alloc_label(&mut self, name: &str) -> Result<i64, String> {
        if let Some(&id) = self.label_ids.get(name) {
            return Ok(id);
        }
        if self.next_label >= MAX_LABELS {
            return Err(format!("exceeds MAX_LABELS ({MAX_LABELS})"));
        }
        let id = self.next_label as i64;
        self.next_label += 1;
        self.label_ids.insert(name.to_string(), id);
        Ok(id)
    }

    fn emit_jmp(&mut self, target: &str) -> Result<(), String> {
        self.branch_count += 1;
        if self.branch_count > MAX_FIXUPS {
            return Err(format!("exceeds MAX_FIXUPS ({MAX_FIXUPS})"));
        }
        let id = self.get_or_alloc_label(target)?;
        self.emit(IrOp::Jmp, 0, 0, 0, id);
        Ok(())
    }

    fn emit_br_if_zero(&mut self, cond: u16, target: &str) -> Result<(), String> {
        self.branch_count += 1;
        if self.branch_count > MAX_FIXUPS {
            return Err(format!("exceeds MAX_FIXUPS ({MAX_FIXUPS})"));
        }
        let id = self.get_or_alloc_label(target)?;
        self.emit(IrOp::BrIfZero, 0, cond, 0, id);
        Ok(())
    }

    fn materialize_val(&mut self, val: &Val, ty: &LlvmType) -> Result<u16, String> {
        match val {
            Val::Local(name) => self
                .ssa_vreg
                .get(name)
                .copied()
                .ok_or_else(|| format!("undefined SSA value `%{name}`")),
            Val::Int(n) => {
                if ty.is_float_ty() {
                    let f = *n as f64;
                    self.emit_const(f.to_bits() as i64)
                } else {
                    self.emit_const(*n as i64)
                }
            }
            Val::Float(f) => self.emit_const(f.to_bits() as i64),
            Val::Undef => self.emit_const(0),
            Val::Global(g) => Err(format!("unsupported global symbol reference @{g}")),
        }
    }

    fn zext_width(&mut self, src: u16, width: u32) -> Result<u16, String> {
        if width >= 64 {
            return Ok(src);
        }
        let mask = ((1u64 << width) - 1) as i64;
        let m = self.emit_const(mask)?;
        let dst = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, dst, src, m, 0);
        Ok(dst)
    }

    fn sext_width(&mut self, src: u16, width: u32) -> Result<u16, String> {
        if width >= 64 {
            return Ok(src);
        }
        let sh = (64 - width) as i64;
        let c = self.emit_const(sh)?;
        let t = self.alloc_reg()?;
        self.emit(IrOp::Shl, t, src, c, 0);
        let dst = self.alloc_reg()?;
        self.emit(IrOp::Shr, dst, t, c, 0);
        Ok(dst)
    }

    /// Branchless select: `cond_bit` must be `0` or `1`. Works for int, ptr, and f64 bits.
    fn emit_select_bits(
        &mut self,
        dst: u16,
        cond_bit: u16,
        tval: u16,
        fval: u16,
    ) -> Result<(), String> {
        let mask = self.alloc_reg()?;
        self.emit(IrOp::Neg, mask, cond_bit, 0, 0);
        let diff = self.alloc_reg()?;
        self.emit(IrOp::BitXor, diff, tval, fval, 0);
        let masked = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, masked, diff, mask, 0);
        self.emit(IrOp::BitXor, dst, fval, masked, 0);
        Ok(())
    }

    /// Branchless logical right shift `lshr` for any width `1..=64` using arithmetic `IrOp::Shr`.
    fn emit_lshr(&mut self, dst: u16, lhs: u16, rhs: u16, width: u32) -> Result<(), String> {
        if width < 64 {
            let z = self.zext_width(lhs, width)?;
            self.emit(IrOp::Shr, dst, z, rhs, 0);
            return Ok(());
        }
        // For i64: lshr(x, s) = (x ashr s) & ~((i64::MIN ashr s) << 1) for all s in 0..64.
        let ashr_x = self.alloc_reg()?;
        self.emit(IrOp::Shr, ashr_x, lhs, rhs, 0);
        let min_c = self.emit_const(i64::MIN)?;
        let sign_fill = self.alloc_reg()?;
        self.emit(IrOp::Shr, sign_fill, min_c, rhs, 0);
        let one = self.emit_const(1)?;
        let top_mask = self.alloc_reg()?;
        self.emit(IrOp::Shl, top_mask, sign_fill, one, 0);
        let neg_one = self.emit_const(-1)?;
        let keep_mask = self.alloc_reg()?;
        self.emit(IrOp::BitXor, keep_mask, top_mask, neg_one, 0);
        self.emit(IrOp::BitAnd, dst, ashr_x, keep_mask, 0);
        Ok(())
    }

    /// Branchless unsigned 64-bit `a >=_u b` -> `0` or `1`.
    fn emit_cmp_u64(&mut self, dst: u16, op: IrOp, lhs: u16, rhs: u16) -> Result<(), String> {
        let sign = self.emit_const(i64::MIN)?;
        let a = self.alloc_reg()?;
        self.emit(IrOp::BitXor, a, lhs, sign, 0);
        let b = self.alloc_reg()?;
        self.emit(IrOp::BitXor, b, rhs, sign, 0);
        self.emit(op, dst, a, b, 0);
        Ok(())
    }

    /// Branchless 64-bit unsigned division / remainder (exact for all `u64` with `d != 0`).
    fn emit_udiv_urem_64(
        &mut self,
        dst: u16,
        lhs: u16,
        rhs: u16,
        want_rem: bool,
    ) -> Result<(), String> {
        // Case 1: d < 0 (MSB set, d >= 2^63): q = (a >=_u d), r = a - q * d.
        let ge_neg = self.alloc_reg()?;
        self.emit_cmp_u64(ge_neg, IrOp::CmpGe, lhs, rhs)?;
        let q_neg = ge_neg;
        let r_neg = if want_rem {
            let sub_amt = self.alloc_reg()?;
            self.emit(IrOp::Mul, sub_amt, q_neg, rhs, 0);
            let r = self.alloc_reg()?;
            self.emit(IrOp::Sub, r, lhs, sub_amt, 0);
            r
        } else {
            0
        };

        // Case 2: d > 0 (d < 2^63):
        //   t = (a lshr 1) sdiv d; q0 = t << 1; r0 = a - q0 * d;
        //   adj = (r0 >=_u d); q = q0 + adj; r = r0 - adj * d.
        let one = self.emit_const(1)?;
        let half_a = self.alloc_reg()?;
        self.emit_lshr(half_a, lhs, one, 64)?;
        let t = self.alloc_reg()?;
        self.emit(IrOp::Div, t, half_a, rhs, 0);
        let q0 = self.alloc_reg()?;
        self.emit(IrOp::Shl, q0, t, one, 0);
        let q0d = self.alloc_reg()?;
        self.emit(IrOp::Mul, q0d, q0, rhs, 0);
        let r0 = self.alloc_reg()?;
        self.emit(IrOp::Sub, r0, lhs, q0d, 0);
        let adj = self.alloc_reg()?;
        self.emit_cmp_u64(adj, IrOp::CmpGe, r0, rhs)?;
        let (pos_res, neg_res) = if want_rem {
            let adj_d = self.alloc_reg()?;
            self.emit(IrOp::Mul, adj_d, adj, rhs, 0);
            let r_pos = self.alloc_reg()?;
            self.emit(IrOp::Sub, r_pos, r0, adj_d, 0);
            (r_pos, r_neg)
        } else {
            let q_pos = self.alloc_reg()?;
            self.emit(IrOp::Add, q_pos, q0, adj, 0);
            (q_pos, q_neg)
        };

        let zero = self.emit_const(0)?;
        let d_is_neg = self.alloc_reg()?;
        self.emit(IrOp::CmpLt, d_is_neg, rhs, zero, 0);
        self.emit_select_bits(dst, d_is_neg, neg_res, pos_res)
    }

    /// IEEE-754 binary64 `is_nan(x)` -> `0` or `1` (branchless).
    fn emit_f64_is_nan(&mut self, x: u16) -> Result<u16, String> {
        let abs_mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
        let ax = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, ax, x, abs_mask, 0);
        let inf_bits = self.emit_const(0x7FF0_0000_0000_0000)?;
        let res = self.alloc_reg()?;
        self.emit(IrOp::CmpGt, res, ax, inf_bits, 0);
        Ok(res)
    }

    /// Software IEEE-754 binary32 (low 32 bits of `u32_reg`) -> binary64 bit pattern.
    fn emit_f32_bits_to_f64_bits(&mut self, dst: u16, u32_reg: u16) -> Result<(), String> {
        let c31 = self.emit_const(31)?;
        let c63 = self.emit_const(63)?;
        let c23 = self.emit_const(23)?;
        let c29 = self.emit_const(29)?;
        let c52 = self.emit_const(52)?;
        let mask_ff = self.emit_const(0xFF)?;
        let mask_mant = self.emit_const(0x7F_FFFF)?;
        let bias_diff = self.emit_const(896)?; // 1023 - 127
        let zero = self.emit_const(0)?;
        let c255 = self.emit_const(255)?;
        let c2047 = self.emit_const(2047)?;

        // sign64 = ((u32 >> 31) & 1) << 63
        let s1 = self.alloc_reg()?;
        self.emit(IrOp::Shr, s1, u32_reg, c31, 0);
        let s2 = self.zext_width(s1, 1)?;
        let sign64 = self.alloc_reg()?;
        self.emit(IrOp::Shl, sign64, s2, c63, 0);

        // exp32 = (u32 >> 23) & 0xFF
        let e1 = self.alloc_reg()?;
        self.emit(IrOp::Shr, e1, u32_reg, c23, 0);
        let exp32 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, exp32, e1, mask_ff, 0);

        // mant32 = u32 & 0x7FFFFF
        let mant32 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, mant32, u32_reg, mask_mant, 0);

        // exp64 = (exp32 == 0) ? 0 : (exp32 == 255) ? 2047 : exp32 + 896
        let exp_norm = self.alloc_reg()?;
        self.emit(IrOp::Add, exp_norm, exp32, bias_diff, 0);
        let is_inf = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_inf, exp32, c255, 0);
        let exp_mid = self.alloc_reg()?;
        self.emit_select_bits(exp_mid, is_inf, c2047, exp_norm)?;
        let is_zero = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_zero, exp32, zero, 0);
        let exp64 = self.alloc_reg()?;
        self.emit_select_bits(exp64, is_zero, zero, exp_mid)?;

        let exp64_s = self.alloc_reg()?;
        self.emit(IrOp::Shl, exp64_s, exp64, c52, 0);
        let mant64 = self.alloc_reg()?;
        self.emit(IrOp::Shl, mant64, mant32, c29, 0);
        let mant64_clean = self.alloc_reg()?;
        self.emit_select_bits(mant64_clean, is_zero, zero, mant64)?;

        let t = self.alloc_reg()?;
        self.emit(IrOp::BitOr, t, sign64, exp64_s, 0);
        self.emit(IrOp::BitOr, dst, t, mant64_clean, 0);
        Ok(())
    }

    /// Software IEEE-754 binary64 bit pattern -> binary32 bit pattern (in low 32 bits).
    fn emit_f64_bits_to_f32_bits(&mut self, dst: u16, f64_reg: u16) -> Result<(), String> {
        let c63 = self.emit_const(63)?;
        let c31 = self.emit_const(31)?;
        let c52 = self.emit_const(52)?;
        let c29 = self.emit_const(29)?;
        let c23 = self.emit_const(23)?;
        let mask_7ff = self.emit_const(0x7FF)?;
        let mask_mant = self.emit_const(0x7F_FFFF)?;
        let bias_diff = self.emit_const(896)?;
        let zero = self.emit_const(0)?;
        let c2047 = self.emit_const(2047)?;
        let c255 = self.emit_const(255)?;

        let s1 = self.alloc_reg()?;
        self.emit_lshr(s1, f64_reg, c63, 64)?;
        let sign32 = self.alloc_reg()?;
        self.emit(IrOp::Shl, sign32, s1, c31, 0);

        let e1 = self.alloc_reg()?;
        self.emit_lshr(e1, f64_reg, c52, 64)?;
        let exp64 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, exp64, e1, mask_7ff, 0);

        let m1 = self.alloc_reg()?;
        self.emit_lshr(m1, f64_reg, c29, 64)?;
        let mant32 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, mant32, m1, mask_mant, 0);

        let exp_norm = self.alloc_reg()?;
        self.emit(IrOp::Sub, exp_norm, exp64, bias_diff, 0);
        let is_inf = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_inf, exp64, c2047, 0);
        let exp_mid = self.alloc_reg()?;
        self.emit_select_bits(exp_mid, is_inf, c255, exp_norm)?;
        let is_zero = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_zero, exp64, zero, 0);
        let exp32 = self.alloc_reg()?;
        self.emit_select_bits(exp32, is_zero, zero, exp_mid)?;

        let exp32_s = self.alloc_reg()?;
        self.emit(IrOp::Shl, exp32_s, exp32, c23, 0);
        let mant32_clean = self.alloc_reg()?;
        self.emit_select_bits(mant32_clean, is_zero, zero, mant32)?;

        let t = self.alloc_reg()?;
        self.emit(IrOp::BitOr, t, sign32, exp32_s, 0);
        self.emit(IrOp::BitOr, dst, t, mant32_clean, 0);
        Ok(())
    }

    /// Branchless SWAR popcount for width `w <= 64`.
    fn emit_ctpop(&mut self, dst: u16, x: u16, width: u32) -> Result<(), String> {
        let mut cur = self.zext_width(x, width)?;
        let c1 = self.emit_const(1)?;
        let m55 = self.emit_const(0x5555_5555_5555_5555u64 as i64)?;
        let s1 = self.alloc_reg()?;
        self.emit_lshr(s1, cur, c1, 64)?;
        let a1 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, a1, s1, m55, 0);
        let n1 = self.alloc_reg()?;
        self.emit(IrOp::Sub, n1, cur, a1, 0);
        cur = n1;

        let c2 = self.emit_const(2)?;
        let m33 = self.emit_const(0x3333_3333_3333_3333u64 as i64)?;
        let l2 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, l2, cur, m33, 0);
        let s2 = self.alloc_reg()?;
        self.emit_lshr(s2, cur, c2, 64)?;
        let r2 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, r2, s2, m33, 0);
        let n2 = self.alloc_reg()?;
        self.emit(IrOp::Add, n2, l2, r2, 0);
        cur = n2;

        let c4 = self.emit_const(4)?;
        let m0f = self.emit_const(0x0F0F_0F0F_0F0F_0F0Fu64 as i64)?;
        let s4 = self.alloc_reg()?;
        self.emit_lshr(s4, cur, c4, 64)?;
        let sum4 = self.alloc_reg()?;
        self.emit(IrOp::Add, sum4, cur, s4, 0);
        let n3 = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, n3, sum4, m0f, 0);
        cur = n3;

        let m01 = self.emit_const(0x0101_0101_0101_0101u64 as i64)?;
        let prod = self.alloc_reg()?;
        self.emit(IrOp::Mul, prod, cur, m01, 0);
        let c56 = self.emit_const(56)?;
        self.emit_lshr(dst, prod, c56, 64)
    }

    fn emit_bswap(&mut self, dst: u16, x: u16, width: u32) -> Result<(), String> {
        match width {
            16 => {
                let c8 = self.emit_const(8)?;
                let mff = self.emit_const(0xFF)?;
                let lo = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, lo, x, mff, 0);
                let hi_out = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi_out, lo, c8, 0);
                let hi = self.alloc_reg()?;
                self.emit_lshr(hi, x, c8, 16)?;
                let lo_out = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, lo_out, hi, mff, 0);
                self.emit(IrOp::BitOr, dst, hi_out, lo_out, 0);
                Ok(())
            }
            32 => {
                let z = self.zext_width(x, 32)?;
                let c8 = self.emit_const(8)?;
                let c16 = self.emit_const(16)?;
                let m1 = self.emit_const(0x00FF_00FF)?;
                // Swap adjacent bytes
                let a = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, a, z, m1, 0);
                let a_sh = self.alloc_reg()?;
                self.emit(IrOp::Shl, a_sh, a, c8, 0);
                let b_sh = self.alloc_reg()?;
                self.emit_lshr(b_sh, z, c8, 32)?;
                let b = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, b, b_sh, m1, 0);
                let sw1 = self.alloc_reg()?;
                self.emit(IrOp::BitOr, sw1, a_sh, b, 0);
                // Swap 16-bit halves
                let lo16 = self.zext_width(sw1, 16)?;
                let hi_out = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi_out, lo16, c16, 0);
                let lo_out = self.alloc_reg()?;
                self.emit_lshr(lo_out, sw1, c16, 32)?;
                self.emit(IrOp::BitOr, dst, hi_out, lo_out, 0);
                Ok(())
            }
            64 => {
                let c8 = self.emit_const(8)?;
                let c16 = self.emit_const(16)?;
                let c32 = self.emit_const(32)?;
                let m8 = self.emit_const(0x00FF_00FF_00FF_00FFu64 as i64)?;
                let m16 = self.emit_const(0x0000_FFFF_0000_FFFFu64 as i64)?;
                // Step 1: swap bytes
                let a1 = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, a1, x, m8, 0);
                let a1s = self.alloc_reg()?;
                self.emit(IrOp::Shl, a1s, a1, c8, 0);
                let b1s = self.alloc_reg()?;
                self.emit_lshr(b1s, x, c8, 64)?;
                let b1 = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, b1, b1s, m8, 0);
                let s1 = self.alloc_reg()?;
                self.emit(IrOp::BitOr, s1, a1s, b1, 0);
                // Step 2: swap 16-bit pairs
                let a2 = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, a2, s1, m16, 0);
                let a2s = self.alloc_reg()?;
                self.emit(IrOp::Shl, a2s, a2, c16, 0);
                let b2s = self.alloc_reg()?;
                self.emit_lshr(b2s, s1, c16, 64)?;
                let b2 = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, b2, b2s, m16, 0);
                let s2 = self.alloc_reg()?;
                self.emit(IrOp::BitOr, s2, a2s, b2, 0);
                // Step 3: swap 32-bit halves
                let hi_out = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi_out, s2, c32, 0);
                let lo_out = self.alloc_reg()?;
                self.emit_lshr(lo_out, s2, c32, 64)?;
                self.emit(IrOp::BitOr, dst, hi_out, lo_out, 0);
                Ok(())
            }
            _ => Err(format!("unsupported bswap width i{width}")),
        }
    }

    fn emit_parallel_phi_copies(&mut self, copies: &[(u16, Val, LlvmType)]) -> Result<(), String> {
        let mut reg_copies: Vec<(u16, u16)> = Vec::new();
        let mut const_copies: Vec<(u16, i64)> = Vec::new();

        for (dst, val, ty) in copies {
            match val {
                Val::Local(name) => {
                    let src = self
                        .ssa_vreg
                        .get(name)
                        .copied()
                        .ok_or_else(|| format!("undefined PHI value `%{name}`"))?;
                    if *dst != src {
                        reg_copies.push((*dst, src));
                    }
                }
                Val::Int(n) => {
                    let imm = if ty.is_float_ty() {
                        (*n as f64).to_bits() as i64
                    } else {
                        *n as i64
                    };
                    const_copies.push((*dst, imm));
                }
                Val::Float(f) => const_copies.push((*dst, f.to_bits() as i64)),
                Val::Undef => const_copies.push((*dst, 0)),
                Val::Global(g) => {
                    return Err(format!("unsupported global symbol @{g} in phi"));
                }
            }
        }

        // Sequentialize parallel register copies (breaking cycles with a temp vreg).
        while !reg_copies.is_empty() {
            if let Some(pos) = reg_copies
                .iter()
                .position(|(d, _)| !reg_copies.iter().any(|(_, s)| s == d))
            {
                let (d, s) = reg_copies.swap_remove(pos);
                self.emit(IrOp::Copy, d, s, 0, 0);
            } else {
                // Every remaining dst is also read as a src -> break cycle with temp.
                let (_, s) = reg_copies[0];
                let tmp = self.alloc_reg()?;
                self.emit(IrOp::Copy, tmp, s, 0, 0);
                for (_, src) in &mut reg_copies {
                    if *src == s {
                        *src = tmp;
                    }
                }
            }
        }

        // Emit constant assignments after register reads so overwritten regs were read first.
        for (dst, imm) in const_copies {
            self.emit(IrOp::ConstI64, dst, 0, 0, imm);
        }
        Ok(())
    }

    fn lower_inst(&mut self, inst: &ParsedInst) -> Result<(), String> {
        match inst {
            ParsedInst::Alloca { .. } | ParsedInst::Phi { .. } => Ok(()),
            ParsedInst::Unsupported(reason) => Err(reason.clone()),
            ParsedInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
            } => {
                if !ty.is_scalar_value() {
                    return Err(format!("unsupported binop type `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let l = self.materialize_val(lhs, ty)?;
                let r = self.materialize_val(rhs, ty)?;
                let w = ty.int_width().unwrap_or(64);

                match op {
                    BinOpKind::Add => self.emit(IrOp::Add, d, l, r, 0),
                    BinOpKind::Sub => self.emit(IrOp::Sub, d, l, r, 0),
                    BinOpKind::Mul => self.emit(IrOp::Mul, d, l, r, 0),
                    BinOpKind::And => self.emit(IrOp::BitAnd, d, l, r, 0),
                    BinOpKind::Or => self.emit(IrOp::BitOr, d, l, r, 0),
                    BinOpKind::Xor => self.emit(IrOp::BitXor, d, l, r, 0),
                    BinOpKind::Shl => self.emit(IrOp::Shl, d, l, r, 0),
                    BinOpKind::AShr => {
                        let sl = self.sext_width(l, w)?;
                        self.emit(IrOp::Shr, d, sl, r, 0);
                    }
                    BinOpKind::LShr => {
                        self.emit_lshr(d, l, r, w)?;
                    }
                    BinOpKind::SDiv => {
                        let sl = self.sext_width(l, w)?;
                        let sr = self.sext_width(r, w)?;
                        self.emit(IrOp::Div, d, sl, sr, 0);
                    }
                    BinOpKind::SRem => {
                        let sl = self.sext_width(l, w)?;
                        let sr = self.sext_width(r, w)?;
                        self.emit(IrOp::Rem, d, sl, sr, 0);
                    }
                    BinOpKind::UDiv => {
                        if w < 64 {
                            let zl = self.zext_width(l, w)?;
                            let zr = self.zext_width(r, w)?;
                            self.emit(IrOp::Div, d, zl, zr, 0);
                        } else if let Val::Int(c) = rhs {
                            let cu = *c as u64;
                            if cu > 0 && cu.is_power_of_two() {
                                let sh = self.emit_const(cu.trailing_zeros() as i64)?;
                                self.emit_lshr(d, l, sh, 64)?;
                            } else {
                                self.emit_udiv_urem_64(d, l, r, false)?;
                            }
                        } else {
                            self.emit_udiv_urem_64(d, l, r, false)?;
                        }
                    }
                    BinOpKind::URem => {
                        if w < 64 {
                            let zl = self.zext_width(l, w)?;
                            let zr = self.zext_width(r, w)?;
                            self.emit(IrOp::Rem, d, zl, zr, 0);
                        } else if let Val::Int(c) = rhs {
                            let cu = *c as u64;
                            if cu > 0 && cu.is_power_of_two() {
                                let mask = self.emit_const((cu - 1) as i64)?;
                                self.emit(IrOp::BitAnd, d, l, mask, 0);
                            } else {
                                self.emit_udiv_urem_64(d, l, r, true)?;
                            }
                        } else {
                            self.emit_udiv_urem_64(d, l, r, true)?;
                        }
                    }
                    BinOpKind::FAdd => self.emit(IrOp::FAdd64, d, l, r, 0),
                    BinOpKind::FSub => self.emit(IrOp::FSub64, d, l, r, 0),
                    BinOpKind::FMul => self.emit(IrOp::FMul64, d, l, r, 0),
                    BinOpKind::FDiv => self.emit(IrOp::FDiv64, d, l, r, 0),
                }
                Ok(())
            }
            ParsedInst::FNeg { dst, ty, val } => {
                if !ty.is_float_ty() {
                    return Err(format!("unsupported fneg type `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let v = self.materialize_val(val, ty)?;
                let sign = self.emit_const(i64::MIN)?;
                self.emit(IrOp::BitXor, d, v, sign, 0);
                Ok(())
            }
            ParsedInst::ICmp {
                dst,
                pred,
                ty,
                lhs,
                rhs,
            } => {
                let Some(w) = ty.int_width() else {
                    return Err(format!("unsupported icmp type `{ty:?}`"));
                };
                if w > 64 {
                    return Err(format!("unsupported icmp width i{w}"));
                }
                let d = self.ssa_vreg[dst];
                let l = self.materialize_val(lhs, ty)?;
                let r = self.materialize_val(rhs, ty)?;

                match pred {
                    ICmpPred::Eq | ICmpPred::Ne => {
                        let zl = self.zext_width(l, w)?;
                        let zr = self.zext_width(r, w)?;
                        let op = if *pred == ICmpPred::Eq {
                            IrOp::CmpEq
                        } else {
                            IrOp::CmpNe
                        };
                        self.emit(op, d, zl, zr, 0);
                    }
                    ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge => {
                        let sl = self.sext_width(l, w)?;
                        let sr = self.sext_width(r, w)?;
                        let op = match pred {
                            ICmpPred::Slt => IrOp::CmpLt,
                            ICmpPred::Sle => IrOp::CmpLe,
                            ICmpPred::Sgt => IrOp::CmpGt,
                            _ => IrOp::CmpGe,
                        };
                        self.emit(op, d, sl, sr, 0);
                    }
                    ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge => {
                        let op = match pred {
                            ICmpPred::Ult => IrOp::CmpLt,
                            ICmpPred::Ule => IrOp::CmpLe,
                            ICmpPred::Ugt => IrOp::CmpGt,
                            _ => IrOp::CmpGe,
                        };
                        if w < 64 {
                            let zl = self.zext_width(l, w)?;
                            let zr = self.zext_width(r, w)?;
                            self.emit(op, d, zl, zr, 0);
                        } else {
                            self.emit_cmp_u64(d, op, l, r)?;
                        }
                    }
                }
                Ok(())
            }
            ParsedInst::FCmp {
                dst,
                pred,
                ty,
                lhs,
                rhs,
            } => {
                if !ty.is_float_ty() {
                    return Err(format!("unsupported fcmp type `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let a = self.materialize_val(lhs, ty)?;
                let b = self.materialize_val(rhs, ty)?;
                let one = self.emit_const(1)?;

                match pred {
                    FCmpPred::False => self.emit(IrOp::ConstI64, d, 0, 0, 0),
                    FCmpPred::True => self.emit(IrOp::ConstI64, d, 0, 0, 1),
                    FCmpPred::Olt => self.emit(IrOp::FCmpLt64, d, a, b, 0),
                    FCmpPred::Ogt => self.emit(IrOp::FCmpLt64, d, b, a, 0),
                    FCmpPred::One => {
                        let lt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                        let gt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                        self.emit(IrOp::BitOr, d, lt, gt, 0);
                    }
                    FCmpPred::Ule => {
                        let gt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                        self.emit(IrOp::BitXor, d, gt, one, 0);
                    }
                    FCmpPred::Uge => {
                        let lt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                        self.emit(IrOp::BitXor, d, lt, one, 0);
                    }
                    FCmpPred::Ueq => {
                        let lt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                        let gt = self.alloc_reg()?;
                        self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                        let ne = self.alloc_reg()?;
                        self.emit(IrOp::BitOr, ne, lt, gt, 0);
                        self.emit(IrOp::BitXor, d, ne, one, 0);
                    }
                    FCmpPred::Ord | FCmpPred::Uno | FCmpPred::Ole | FCmpPred::Oge
                    | FCmpPred::Oeq | FCmpPred::Ult | FCmpPred::Ugt | FCmpPred::Une => {
                        let na = self.emit_f64_is_nan(a)?;
                        let nb = self.emit_f64_is_nan(b)?;
                        let uno = self.alloc_reg()?;
                        self.emit(IrOp::BitOr, uno, na, nb, 0);
                        match pred {
                            FCmpPred::Uno => self.emit(IrOp::Copy, d, uno, 0, 0),
                            FCmpPred::Ord => self.emit(IrOp::BitXor, d, uno, one, 0),
                            FCmpPred::Ole => {
                                let ord = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, ord, uno, one, 0);
                                let gt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                                let ngt = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, ngt, gt, one, 0);
                                self.emit(IrOp::BitAnd, d, ord, ngt, 0);
                            }
                            FCmpPred::Oge => {
                                let ord = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, ord, uno, one, 0);
                                let lt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                                let nlt = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, nlt, lt, one, 0);
                                self.emit(IrOp::BitAnd, d, ord, nlt, 0);
                            }
                            FCmpPred::Oeq => {
                                let ord = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, ord, uno, one, 0);
                                let lt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                                let gt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                                let ne = self.alloc_reg()?;
                                self.emit(IrOp::BitOr, ne, lt, gt, 0);
                                let nne = self.alloc_reg()?;
                                self.emit(IrOp::BitXor, nne, ne, one, 0);
                                self.emit(IrOp::BitAnd, d, ord, nne, 0);
                            }
                            FCmpPred::Ult => {
                                let lt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                                self.emit(IrOp::BitOr, d, lt, uno, 0);
                            }
                            FCmpPred::Ugt => {
                                let gt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                                self.emit(IrOp::BitOr, d, gt, uno, 0);
                            }
                            FCmpPred::Une => {
                                let lt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, lt, a, b, 0);
                                let gt = self.alloc_reg()?;
                                self.emit(IrOp::FCmpLt64, gt, b, a, 0);
                                let ne = self.alloc_reg()?;
                                self.emit(IrOp::BitOr, ne, lt, gt, 0);
                                self.emit(IrOp::BitOr, d, ne, uno, 0);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                Ok(())
            }
            ParsedInst::Select {
                dst,
                cond_ty,
                cond,
                ty,
                tval,
                fval,
            } => {
                if *cond_ty != LlvmType::Int(1) || !ty.is_scalar_value() {
                    return Err(format!("unsupported select `{cond_ty:?}` / `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let c = self.materialize_val(cond, cond_ty)?;
                let c1 = self.zext_width(c, 1)?;
                let tv = self.materialize_val(tval, ty)?;
                let fv = self.materialize_val(fval, ty)?;
                self.emit_select_bits(d, c1, tv, fv)
            }
            ParsedInst::Cast {
                dst,
                kind,
                src_ty,
                val,
                dst_ty,
            } => {
                if !src_ty.is_scalar_value() || !dst_ty.is_scalar_value() {
                    return Err(format!("unsupported cast `{src_ty:?}` -> `{dst_ty:?}`"));
                }
                // Transparent pointer-alloca bitcast needs no IR emission.
                if *kind == CastKind::Bitcast
                    && *dst_ty == LlvmType::Ptr
                    && self.sroa.ptr_map.contains_key(dst)
                {
                    return Ok(());
                }
                let d = self.ssa_vreg[dst];
                let v = self.materialize_val(val, src_ty)?;
                match kind {
                    CastKind::SExt => {
                        let sw = src_ty.int_width().unwrap_or(64);
                        let res = self.sext_width(v, sw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                    }
                    CastKind::ZExt => {
                        let sw = src_ty.int_width().unwrap_or(64);
                        let res = self.zext_width(v, sw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                    }
                    CastKind::Trunc => {
                        let dw = dst_ty.int_width().unwrap_or(64);
                        let res = self.zext_width(v, dw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                    }
                    CastKind::Bitcast => {
                        match (src_ty, dst_ty) {
                            (LlvmType::Int(32), LlvmType::Float) => {
                                self.emit_f32_bits_to_f64_bits(d, v)?;
                            }
                            (LlvmType::Float, LlvmType::Int(32)) => {
                                self.emit_f64_bits_to_f32_bits(d, v)?;
                            }
                            _ => self.emit(IrOp::Copy, d, v, 0, 0),
                        }
                    }
                    CastKind::PtrToInt => {
                        let dw = dst_ty.int_width().unwrap_or(64);
                        let res = self.zext_width(v, dw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                    }
                    CastKind::IntToPtr => {
                        let sw = src_ty.int_width().unwrap_or(64);
                        let res = self.zext_width(v, sw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                    }
                    CastKind::SIToFP => {
                        let sw = src_ty.int_width().unwrap_or(64);
                        let sv = self.sext_width(v, sw)?;
                        self.emit(IrOp::I64ToF64, d, sv, 0, 0);
                    }
                    CastKind::UIToFP => {
                        let sw = src_ty.int_width().unwrap_or(64);
                        if sw < 64 {
                            let zv = self.zext_width(v, sw)?;
                            self.emit(IrOp::I64ToF64, d, zv, 0, 0);
                        } else {
                            // Full 64-bit unsigned -> f64 (branchless):
                            // if x >= 0: I64ToF64(x)
                            // else: hi = (x lshr 1) | (x & 1); f = I64ToF64(hi); f + f
                            let f_pos = self.alloc_reg()?;
                            self.emit(IrOp::I64ToF64, f_pos, v, 0, 0);
                            let one = self.emit_const(1)?;
                            let half = self.alloc_reg()?;
                            self.emit_lshr(half, v, one, 64)?;
                            let lsb = self.alloc_reg()?;
                            self.emit(IrOp::BitAnd, lsb, v, one, 0);
                            let hi = self.alloc_reg()?;
                            self.emit(IrOp::BitOr, hi, half, lsb, 0);
                            let f_half = self.alloc_reg()?;
                            self.emit(IrOp::I64ToF64, f_half, hi, 0, 0);
                            let f_neg = self.alloc_reg()?;
                            self.emit(IrOp::FAdd64, f_neg, f_half, f_half, 0);
                            let zero = self.emit_const(0)?;
                            let is_neg = self.alloc_reg()?;
                            self.emit(IrOp::CmpLt, is_neg, v, zero, 0);
                            self.emit_select_bits(d, is_neg, f_neg, f_pos)?;
                        }
                    }
                    CastKind::FPToSI => {
                        let tmp = self.alloc_reg()?;
                        self.emit(IrOp::F64ToI64, tmp, v, 0, 0);
                        let dw = dst_ty.int_width().unwrap_or(64);
                        if dw < 64 {
                            let masked = self.zext_width(tmp, dw)?;
                            self.emit(IrOp::Copy, d, masked, 0, 0);
                        } else {
                            self.emit(IrOp::Copy, d, tmp, 0, 0);
                        }
                    }
                    CastKind::FPToUI => {
                        let dw = dst_ty.int_width().unwrap_or(64);
                        if dw < 64 {
                            let tmp = self.alloc_reg()?;
                            self.emit(IrOp::F64ToI64, tmp, v, 0, 0);
                            let masked = self.zext_width(tmp, dw)?;
                            self.emit(IrOp::Copy, d, masked, 0, 0);
                        } else {
                            // Full f64 -> u64: if v < 2^63 then F64ToI64(v) else F64ToI64(v - 2^63) ^ MIN
                            let two63 = self.emit_const(0x43E0_0000_0000_0000u64 as i64)?;
                            let is_lo = self.alloc_reg()?;
                            self.emit(IrOp::FCmpLt64, is_lo, v, two63, 0);
                            let lo = self.alloc_reg()?;
                            self.emit(IrOp::F64ToI64, lo, v, 0, 0);
                            let sub_v = self.alloc_reg()?;
                            self.emit(IrOp::FSub64, sub_v, v, two63, 0);
                            let hi_raw = self.alloc_reg()?;
                            self.emit(IrOp::F64ToI64, hi_raw, sub_v, 0, 0);
                            let sign = self.emit_const(i64::MIN)?;
                            let hi = self.alloc_reg()?;
                            self.emit(IrOp::BitXor, hi, hi_raw, sign, 0);
                            self.emit_select_bits(d, is_lo, lo, hi)?;
                        }
                    }
                    CastKind::FPExt | CastKind::FPTrunc => {
                        // Both `float` and `double` live in vregs as f64 payloads.
                        self.emit(IrOp::Copy, d, v, 0, 0);
                    }
                }
                Ok(())
            }
            ParsedInst::Freeze { dst, ty, val } => {
                if *ty == LlvmType::Ptr && self.sroa.ptr_map.contains_key(dst) {
                    return Ok(());
                }
                if !ty.is_scalar_value() {
                    return Err(format!("unsupported freeze type `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let v = self.materialize_val(val, ty)?;
                self.emit(IrOp::Copy, d, v, 0, 0);
                Ok(())
            }
            ParsedInst::Gep {
                dst,
                base_ty,
                base,
                indices,
            } => {
                // If this GEP is on a promoted alloca, SROA tracks its constant offset directly.
                if self.sroa.ptr_map.contains_key(dst) {
                    return Ok(());
                }
                let d = self.ssa_vreg[dst];
                let mut cur_addr = self.materialize_val(base, &LlvmType::Ptr)?;
                if indices.is_empty() {
                    self.emit(IrOp::Copy, d, cur_addr, 0, 0);
                    return Ok(());
                }

                // First index scales by `sizeof(base_ty)`.
                let (bsz, bal) = type_size_align(base_ty, self.structs, 0)?;
                let base_stride = align_up(bsz, bal) as i64;
                cur_addr = self.add_scaled_index(cur_addr, &indices[0].0, &indices[0].1, base_stride)?;

                let mut cur_ty = base_ty.clone();
                for (ity, ival) in &indices[1..] {
                    let resolved = resolve_type(&cur_ty, self.structs, 0)?.clone();
                    match resolved {
                        LlvmType::Struct { packed, fields } => {
                            let field_idx = match ival {
                                Val::Int(n) if *n >= 0 => *n as usize,
                                _ => return Err("non-constant struct GEP index".into()),
                            };
                            let (foff, fty) = struct_field_offset_and_type(
                                packed,
                                &fields,
                                field_idx,
                                self.structs,
                            )?;
                            if foff != 0 {
                                let c = self.emit_const(foff as i64)?;
                                let next = self.alloc_reg()?;
                                self.emit(IrOp::Add, next, cur_addr, c, 0);
                                cur_addr = next;
                            }
                            cur_ty = fty;
                        }
                        LlvmType::Array(_, elem) => {
                            let (esz, eal) = type_size_align(&elem, self.structs, 0)?;
                            let stride = align_up(esz, eal) as i64;
                            cur_addr = self.add_scaled_index(cur_addr, ity, ival, stride)?;
                            cur_ty = *elem;
                        }
                        other => {
                            return Err(format!("unsupported GEP indexing into `{other:?}`"));
                        }
                    }
                }
                self.emit(IrOp::Copy, d, cur_addr, 0, 0);
                Ok(())
            }
            ParsedInst::Load { dst, ty, ptr } => {
                if !ty.is_scalar_value() {
                    return Err(format!("unsupported load type `{ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                // Promoted alloca / SROA slot?
                if let Val::Local(p) = ptr {
                    if let Some(key) = self.sroa.ptr_map.get(p) {
                        let slot = self.sroa.slot_vregs[key];
                        self.emit(IrOp::Copy, d, slot, 0, 0);
                        return Ok(());
                    }
                }
                let addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                match ty {
                    LlvmType::Int(1) => {
                        let raw = self.alloc_reg()?;
                        self.emit(IrOp::Load8, raw, addr, 0, 0);
                        let m = self.zext_width(raw, 1)?;
                        self.emit(IrOp::Copy, d, m, 0, 0);
                    }
                    LlvmType::Int(w) if *w <= 8 => {
                        self.emit(IrOp::Load8, d, addr, 0, 0);
                    }
                    LlvmType::Int(w) if *w <= 16 => {
                        let b0 = self.alloc_reg()?;
                        self.emit(IrOp::Load8, b0, addr, 0, 0);
                        let one = self.emit_const(1)?;
                        let addr1 = self.alloc_reg()?;
                        self.emit(IrOp::Add, addr1, addr, one, 0);
                        let b1 = self.alloc_reg()?;
                        self.emit(IrOp::Load8, b1, addr1, 0, 0);
                        let c8 = self.emit_const(8)?;
                        let hi = self.alloc_reg()?;
                        self.emit(IrOp::Shl, hi, b1, c8, 0);
                        self.emit(IrOp::BitOr, d, b0, hi, 0);
                    }
                    LlvmType::Int(w) if *w <= 32 => {
                        self.emit(IrOp::Load32, d, addr, 0, 0);
                    }
                    LlvmType::Int(w) if *w <= 64 => {
                        let zero = self.emit_const(0)?;
                        self.emit(IrOp::Load64, d, addr, zero, 0);
                    }
                    LlvmType::Ptr | LlvmType::Double => {
                        let zero = self.emit_const(0)?;
                        self.emit(IrOp::Load64, d, addr, zero, 0);
                    }
                    LlvmType::Float => {
                        let raw = self.alloc_reg()?;
                        self.emit(IrOp::Load32, raw, addr, 0, 0);
                        self.emit_f32_bits_to_f64_bits(d, raw)?;
                    }
                    _ => return Err(format!("unsupported load type `{ty:?}`")),
                }
                Ok(())
            }
            ParsedInst::Store { ty, val, ptr } => {
                if !ty.is_scalar_value() {
                    return Err(format!("unsupported store type `{ty:?}`"));
                }
                let v = self.materialize_val(val, ty)?;
                // Promoted alloca / SROA slot?
                if let Val::Local(p) = ptr {
                    if let Some(key) = self.sroa.ptr_map.get(p) {
                        let slot = self.sroa.slot_vregs[key];
                        let stored = if let LlvmType::Int(w) = ty {
                            if *w < 64 {
                                self.zext_width(v, *w)?
                            } else {
                                v
                            }
                        } else {
                            v
                        };
                        self.emit(IrOp::Copy, slot, stored, 0, 0);
                        return Ok(());
                    }
                }
                let addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                match ty {
                    LlvmType::Int(w) if *w <= 8 => {
                        self.emit(IrOp::Store8, 0, addr, v, 0);
                    }
                    LlvmType::Int(w) if *w <= 16 => {
                        self.emit(IrOp::Store8, 0, addr, v, 0);
                        let one = self.emit_const(1)?;
                        let addr1 = self.alloc_reg()?;
                        self.emit(IrOp::Add, addr1, addr, one, 0);
                        let c8 = self.emit_const(8)?;
                        let hi = self.alloc_reg()?;
                        self.emit(IrOp::Shr, hi, v, c8, 0);
                        self.emit(IrOp::Store8, 0, addr1, hi, 0);
                    }
                    LlvmType::Int(w) if *w <= 32 => {
                        self.emit(IrOp::Store32, 0, addr, v, 0);
                    }
                    LlvmType::Int(w) if *w <= 64 => {
                        let zero = self.emit_const(0)?;
                        self.emit(IrOp::Store64, v, addr, zero, 0);
                    }
                    LlvmType::Ptr | LlvmType::Double => {
                        let zero = self.emit_const(0)?;
                        self.emit(IrOp::Store64, v, addr, zero, 0);
                    }
                    LlvmType::Float => {
                        let f32_bits = self.alloc_reg()?;
                        self.emit_f64_bits_to_f32_bits(f32_bits, v)?;
                        self.emit(IrOp::Store32, 0, addr, f32_bits, 0);
                    }
                    _ => return Err(format!("unsupported store type `{ty:?}`")),
                }
                Ok(())
            }
            ParsedInst::Call {
                dst,
                ret_ty,
                callee,
                args,
            } => {
                if is_ignorable_intrinsic(callee) {
                    return Ok(());
                }
                if callee.starts_with("llvm.") {
                    return self.lower_intrinsic(dst.as_deref(), ret_ty, callee, args);
                }
                if !self.defined_names.contains(callee.as_str()) {
                    return Err(format!("external call @{callee}"));
                }
                if args.len() > MAX_PARAMS {
                    return Err(format!(
                        "call to @{callee} has {} args (max {MAX_PARAMS})",
                        args.len()
                    ));
                }
                if *ret_ty != LlvmType::Void && !ret_ty.is_scalar_value() {
                    return Err(format!("unsupported call return type `{ret_ty:?}`"));
                }
                let mut arg_regs = Vec::with_capacity(args.len());
                for (aty, aval) in args {
                    if !aty.is_scalar_value() {
                        return Err(format!("unsupported call arg type `{aty:?}`"));
                    }
                    arg_regs.push(self.materialize_val(aval, aty)?);
                }
                for (i, r) in arg_regs.into_iter().enumerate() {
                    self.emit(IrOp::Arg, 0, r, 0, i as i64);
                }
                let call_dst = match dst {
                    Some(d) => self.ssa_vreg[d],
                    None => self.alloc_reg()?,
                };
                let site_idx = self.insts.len();
                self.emit(IrOp::Call, call_dst, 0, 0, 0);
                self.call_sites.push((site_idx, callee.clone()));
                Ok(())
            }
            ParsedInst::Ret { val } => {
                if let Some((ty, v)) = val {
                    if !ty.is_scalar_value() {
                        return Err(format!("unsupported return type `{ty:?}`"));
                    }
                    let mut reg = self.materialize_val(v, ty)?;
                    if let LlvmType::Int(w) = ty {
                        if *w < 64 {
                            reg = self.zext_width(reg, *w)?;
                        }
                    }
                    self.emit(IrOp::Ret, 0, reg, 0, 0);
                } else {
                    let z = self.emit_const(0)?;
                    self.emit(IrOp::Ret, 0, z, 0, 0);
                }
                Ok(())
            }
            ParsedInst::Unreachable => {
                let z = self.emit_const(0)?;
                self.emit(IrOp::Ret, 0, z, 0, 0);
                Ok(())
            }
            // Control-flow terminators are lowered by the block loop (so PHI copies sit on edges).
            ParsedInst::BrUncond { .. }
            | ParsedInst::BrCond { .. }
            | ParsedInst::Switch { .. } => Ok(()),
        }
    }

    fn add_scaled_index(
        &mut self,
        base: u16,
        idx_ty: &LlvmType,
        idx_val: &Val,
        stride: i64,
    ) -> Result<u16, String> {
        if stride == 0 {
            return Ok(base);
        }
        if let Val::Int(n) = idx_val {
            let delta = (*n as i64).wrapping_mul(stride);
            if delta == 0 {
                return Ok(base);
            }
            let c = self.emit_const(delta)?;
            let next = self.alloc_reg()?;
            self.emit(IrOp::Add, next, base, c, 0);
            return Ok(next);
        }
        let w = idx_ty
            .int_width()
            .ok_or_else(|| format!("non-integer GEP index type `{idx_ty:?}`"))?;
        let iv_raw = self.materialize_val(idx_val, idx_ty)?;
        let iv = self.sext_width(iv_raw, w)?;
        let scaled = if stride == 1 {
            iv
        } else {
            let sc = self.emit_const(stride)?;
            let prod = self.alloc_reg()?;
            self.emit(IrOp::Mul, prod, iv, sc, 0);
            prod
        };
        let next = self.alloc_reg()?;
        self.emit(IrOp::Add, next, base, scaled, 0);
        Ok(next)
    }

    fn lower_intrinsic(
        &mut self,
        dst: Option<&str>,
        ret_ty: &LlvmType,
        callee: &str,
        args: &[(LlvmType, Val)],
    ) -> Result<(), String> {
        let d = match dst {
            Some(name) => self.ssa_vreg[name],
            None => return Ok(()),
        };

        if callee.starts_with("llvm.expect.") && !args.is_empty() {
            let v = self.materialize_val(&args[0].1, &args[0].0)?;
            self.emit(IrOp::Copy, d, v, 0, 0);
            return Ok(());
        }

        if (callee.starts_with("llvm.smin.")
            || callee.starts_with("llvm.smax.")
            || callee.starts_with("llvm.umin.")
            || callee.starts_with("llvm.umax."))
            && args.len() == 2
        {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let a = self.materialize_val(&args[0].1, &args[0].0)?;
            let b = self.materialize_val(&args[1].1, &args[1].0)?;
            let cmp = self.alloc_reg()?;
            if callee.starts_with("llvm.smin.") || callee.starts_with("llvm.smax.") {
                let sa = self.sext_width(a, w)?;
                let sb = self.sext_width(b, w)?;
                let op = if callee.starts_with("llvm.smin.") {
                    IrOp::CmpLt
                } else {
                    IrOp::CmpGt
                };
                self.emit(op, cmp, sa, sb, 0);
            } else {
                let op = if callee.starts_with("llvm.umin.") {
                    IrOp::CmpLt
                } else {
                    IrOp::CmpGt
                };
                if w < 64 {
                    let za = self.zext_width(a, w)?;
                    let zb = self.zext_width(b, w)?;
                    self.emit(op, cmp, za, zb, 0);
                } else {
                    self.emit_cmp_u64(cmp, op, a, b)?;
                }
            }
            return self.emit_select_bits(d, cmp, a, b);
        }

        if callee.starts_with("llvm.abs.") && !args.is_empty() {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let a = self.materialize_val(&args[0].1, &args[0].0)?;
            let sa = self.sext_width(a, w)?;
            let neg = self.alloc_reg()?;
            self.emit(IrOp::Neg, neg, sa, 0, 0);
            let zero = self.emit_const(0)?;
            let is_neg = self.alloc_reg()?;
            self.emit(IrOp::CmpLt, is_neg, sa, zero, 0);
            return self.emit_select_bits(d, is_neg, neg, sa);
        }

        if (callee.starts_with("llvm.fshl.") || callee.starts_with("llvm.fshr."))
            && args.len() == 3
        {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            if !matches!(w, 8 | 16 | 32 | 64) {
                return Err(format!("unsupported funnel-shift width i{w}"));
            }
            let a = self.materialize_val(&args[0].1, &args[0].0)?;
            let b = self.materialize_val(&args[1].1, &args[1].0)?;
            let c = self.materialize_val(&args[2].1, &args[2].0)?;
            let mask_w = self.emit_const((w - 1) as i64)?;
            let s = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, s, c, mask_w, 0);
            let w_const = self.emit_const(w as i64)?;
            let inv_s = self.alloc_reg()?;
            self.emit(IrOp::Sub, inv_s, w_const, s, 0);
            let zero = self.emit_const(0)?;
            let s_zero = self.alloc_reg()?;
            self.emit(IrOp::CmpEq, s_zero, s, zero, 0);

            if callee.starts_with("llvm.fshl.") {
                let hi = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi, a, s, 0);
                let lo = self.alloc_reg()?;
                self.emit_lshr(lo, b, inv_s, w)?;
                let comb = self.alloc_reg()?;
                self.emit(IrOp::BitOr, comb, hi, lo, 0);
                let comb_m = self.zext_width(comb, w)?;
                return self.emit_select_bits(d, s_zero, a, comb_m);
            } else {
                let lo = self.alloc_reg()?;
                self.emit_lshr(lo, b, s, w)?;
                let hi = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi, a, inv_s, 0);
                let comb = self.alloc_reg()?;
                self.emit(IrOp::BitOr, comb, hi, lo, 0);
                let comb_m = self.zext_width(comb, w)?;
                return self.emit_select_bits(d, s_zero, b, comb_m);
            }
        }

        if callee.starts_with("llvm.bswap.") && args.len() == 1 {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let x = self.materialize_val(&args[0].1, &args[0].0)?;
            return self.emit_bswap(d, x, w);
        }

        if callee.starts_with("llvm.ctpop.") && args.len() == 1 {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let x = self.materialize_val(&args[0].1, &args[0].0)?;
            return self.emit_ctpop(d, x, w);
        }

        if callee.starts_with("llvm.cttz.") && !args.is_empty() {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let x = self.materialize_val(&args[0].1, &args[0].0)?;
            let zx = self.zext_width(x, w)?;
            let nx = self.alloc_reg()?;
            self.emit(IrOp::Neg, nx, zx, 0, 0);
            let lowbit = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, lowbit, zx, nx, 0);
            let one = self.emit_const(1)?;
            let trail_mask = self.alloc_reg()?;
            self.emit(IrOp::Sub, trail_mask, lowbit, one, 0);
            return self.emit_ctpop(d, trail_mask, w);
        }

        if callee.starts_with("llvm.ctlz.") && !args.is_empty() {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let x = self.materialize_val(&args[0].1, &args[0].0)?;
            let mut y = self.zext_width(x, w)?;
            let mut shift = 1u32;
            while shift < w {
                let sh = self.emit_const(shift as i64)?;
                let shifted = self.alloc_reg()?;
                self.emit_lshr(shifted, y, sh, w)?;
                let next = self.alloc_reg()?;
                self.emit(IrOp::BitOr, next, y, shifted, 0);
                y = next;
                shift *= 2;
            }
            let pop = self.alloc_reg()?;
            self.emit_ctpop(pop, y, w)?;
            let wc = self.emit_const(w as i64)?;
            self.emit(IrOp::Sub, d, wc, pop, 0);
            return Ok(());
        }

        if (callee.starts_with("llvm.fmuladd.") || callee.starts_with("llvm.fma."))
            && args.len() == 3
            && ret_ty.is_float_ty()
        {
            let a = self.materialize_val(&args[0].1, &args[0].0)?;
            let b = self.materialize_val(&args[1].1, &args[1].0)?;
            let c = self.materialize_val(&args[2].1, &args[2].0)?;
            let prod = self.alloc_reg()?;
            self.emit(IrOp::FMul64, prod, a, b, 0);
            self.emit(IrOp::FAdd64, d, prod, c, 0);
            return Ok(());
        }

        if callee.starts_with("llvm.fabs.") && args.len() == 1 && ret_ty.is_float_ty() {
            let x = self.materialize_val(&args[0].1, &args[0].0)?;
            let mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
            self.emit(IrOp::BitAnd, d, x, mask, 0);
            return Ok(());
        }

        if callee.starts_with("llvm.copysign.") && args.len() == 2 && ret_ty.is_float_ty() {
            let mag = self.materialize_val(&args[0].1, &args[0].0)?;
            let sgn = self.materialize_val(&args[1].1, &args[1].0)?;
            let mag_mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
            let sgn_mask = self.emit_const(i64::MIN)?;
            let a = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, a, mag, mag_mask, 0);
            let b = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, b, sgn, sgn_mask, 0);
            self.emit(IrOp::BitOr, d, a, b, 0);
            return Ok(());
        }

        if (callee.starts_with("llvm.minnum.")
            || callee.starts_with("llvm.maxnum.")
            || callee.starts_with("llvm.minimum.")
            || callee.starts_with("llvm.maximum."))
            && args.len() == 2
            && ret_ty.is_float_ty()
        {
            let a = self.materialize_val(&args[0].1, &args[0].0)?;
            let b = self.materialize_val(&args[1].1, &args[1].0)?;
            let lt = self.alloc_reg()?;
            if callee.starts_with("llvm.min") {
                self.emit(IrOp::FCmpLt64, lt, a, b, 0);
            } else {
                self.emit(IrOp::FCmpLt64, lt, b, a, 0);
            }
            return self.emit_select_bits(d, lt, a, b);
        }

        Err(format!("unsupported LLVM intrinsic @{callee}"))
    }
}

fn lower_single_function(
    orig: &ParsedFunc,
    structs: &HashMap<String, LlvmType>,
    all_funcs: &HashMap<String, ParsedFunc>,
    defined_names: &HashSet<String>,
) -> Result<LoweredFuncDraft, String> {
    if let Some(err) = &orig.header_error {
        return Err(err.clone());
    }
    if orig.is_varargs {
        return Err("varargs function unsupported".into());
    }
    if orig.params.len() > MAX_PARAMS {
        return Err(format!(
            "has {} parameters (max {MAX_PARAMS})",
            orig.params.len()
        ));
    }
    if orig.ret_ty != LlvmType::Void && !orig.ret_ty.is_scalar_value() {
        return Err(format!("unsupported return type `{:?}`", orig.ret_ty));
    }
    for (pty, _) in &orig.params {
        if !pty.is_scalar_value() {
            return Err(format!("unsupported parameter type `{pty:?}`"));
        }
    }
    if orig.blocks.is_empty() {
        return Err("empty function body".into());
    }

    // Clone and run LLVM-level pre-passes: `-O0` ptr-alloca propagation + alloca-escaping inlining.
    let mut func = orig.clone();
    inline_alloca_escaping_calls(&mut func, all_funcs);

    // Quick scan for parse-time unsupported instructions before doing heavier work.
    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Unsupported(reason) = inst {
                return Err(reason.clone());
            }
        }
    }

    // Pre-assign vregs: params first, then SROA slots, then all non-alloca SSA defs.
    let mut next_reg: u16 = 0;
    let mut ssa_vreg: HashMap<String, u16> = HashMap::new();

    for (_, pname) in &func.params {
        let r = next_reg;
        next_reg = next_reg
            .checked_add(1)
            .ok_or_else(|| "vreg overflow".to_string())?;
        ssa_vreg.insert(pname.clone(), r);
    }

    let sroa = analyze_sroa(&func, structs, &mut next_reg)?;

    for b in &func.blocks {
        for inst in &b.insts {
            if let Some((dst, _)) = inst.dst_and_type() {
                if sroa.ptr_map.contains_key(dst) {
                    continue;
                }
                if !ssa_vreg.contains_key(dst) {
                    let r = next_reg;
                    next_reg = next_reg
                        .checked_add(1)
                        .ok_or_else(|| "vreg overflow".to_string())?;
                    ssa_vreg.insert(dst.to_string(), r);
                }
            }
        }
    }

    // Collect PHI nodes per `(pred_block_label, target_block_label)`.
    // Also record which blocks use each PHI dst so we know when a critical edge must be split.
    let mut edge_phis: HashMap<(String, String), Vec<(u16, Val, LlvmType)>> = HashMap::new();
    let mut phi_dst_owner_block: HashMap<String, String> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Phi { dst, ty, incoming } = inst {
                if !ty.is_scalar_value() {
                    return Err(format!("unsupported phi type `{ty:?}`"));
                }
                let d_reg = ssa_vreg[dst];
                phi_dst_owner_block.insert(dst.clone(), b.label.clone());
                for (val, pred) in incoming {
                    let entries = edge_phis
                        .entry((pred.clone(), b.label.clone()))
                        .or_default();
                    if !entries.iter().any(|(existing_dst, _, _)| *existing_dst == d_reg) {
                        entries.push((d_reg, val.clone(), ty.clone()));
                    }
                }
            }
        }
    }

    // Check which PHI destinations are referenced outside their defining block (or in any terminator).
    let mut phi_used_outside: HashSet<String> = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let mut check = |v: &Val| {
                if let Val::Local(name) = v {
                    if let Some(owner) = phi_dst_owner_block.get(name) {
                        if owner != &b.label || inst.is_terminator() {
                            phi_used_outside.insert(name.clone());
                        }
                    }
                }
            };
            if !matches!(inst, ParsedInst::Phi { .. }) {
                visit_inst_vals(inst, &mut check);
            }
        }
    }
    let phi_vreg_used_outside: HashSet<u16> = phi_used_outside
        .iter()
        .filter_map(|n| ssa_vreg.get(n).copied())
        .collect();

    // Determine which blocks need labels (any block jumped to by a branch/switch/trampoline).
    // We'll allocate labels lazily via `get_or_alloc_label` and check targeted blocks first.
    let mut targeted_blocks: HashSet<String> = HashSet::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let next_lbl = func.blocks.get(bi + 1).map(|nb| nb.label.as_str());
        if let Some(term) = b.insts.last() {
            match term {
                ParsedInst::BrUncond { target } => {
                    if Some(target.as_str()) != next_lbl {
                        targeted_blocks.insert(target.clone());
                    }
                }
                ParsedInst::BrCond {
                    true_target,
                    false_target,
                    ..
                } => {
                    targeted_blocks.insert(false_target.clone());
                    if Some(true_target.as_str()) != next_lbl {
                        targeted_blocks.insert(true_target.clone());
                    }
                }
                ParsedInst::Switch {
                    default_target,
                    cases,
                    ..
                } => {
                    targeted_blocks.insert(default_target.clone());
                    for (_, t) in cases {
                        targeted_blocks.insert(t.clone());
                    }
                }
                _ => {}
            }
        }
    }

    let mut em = FnEmitter {
        structs,
        defined_names,
        insts: Vec::with_capacity(func.blocks.iter().map(|b| b.insts.len() * 2).sum()),
        call_sites: Vec::new(),
        next_reg,
        ssa_vreg,
        sroa,
        label_ids: HashMap::new(),
        next_label: 0,
        branch_count: 0,
    };

    // Emit Param instructions at function entry.
    for (idx, (pty, pname)) in func.params.iter().enumerate() {
        let r = em.ssa_vreg[pname];
        em.emit(IrOp::Param, r, 0, 0, idx as i64);
        if *pty == LlvmType::Int(1) {
            let masked = em.zext_width(r, 1)?;
            em.emit(IrOp::Copy, r, masked, 0, 0);
        }
    }

    // Zero-initialize SROA slots at function entry (deterministic order).
    let mut slot_regs: Vec<u16> = em.sroa.slot_vregs.values().copied().collect();
    slot_regs.sort_unstable();
    for sr in slot_regs {
        em.emit(IrOp::ConstI64, sr, 0, 0, 0);
    }

    // Pending critical-edge trampolines: `(trampoline_label, real_target_label, phi_copies)`.
    let mut trampolines: Vec<(String, String, Vec<(u16, Val, LlvmType)>)> = Vec::new();
    let mut tramp_counter = 0usize;

    let mut make_trampoline = |pred: &str,
                               target: &str,
                               copies: Vec<(u16, Val, LlvmType)>,
                               tramps: &mut Vec<(String, String, Vec<(u16, Val, LlvmType)>)>|
     -> String {
        tramp_counter += 1;
        let lbl = format!("__edge_{tramp_counter}_{pred}_{target}");
        tramps.push((lbl.clone(), target.to_string(), copies));
        lbl
    };

    // Lower every basic block in order.
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let block = &func.blocks[bi];
        let next_lbl = func.blocks.get(bi + 1).map(|nb| nb.label.as_str());

        if targeted_blocks.contains(&block.label) || em.label_ids.contains_key(&block.label) {
            let lid = em.get_or_alloc_label(&block.label)?;
            em.emit(IrOp::Label, 0, 0, 0, lid);
        }

        // Emit all non-terminator instructions first.
        for inst in &block.insts {
            if !inst.is_terminator() {
                em.lower_inst(inst)?;
            }
        }

        // Lower block terminator + edge PHI copies.
        if let Some(term) = block.insts.last() {
            match term {
                ParsedInst::BrUncond { target } => {
                    if let Some(copies) = edge_phis.get(&(block.label.clone(), target.clone())) {
                        em.emit_parallel_phi_copies(copies)?;
                    }
                    if Some(target.as_str()) != next_lbl {
                        em.emit_jmp(target)?;
                    }
                }
                ParsedInst::BrCond {
                    cond,
                    true_target,
                    false_target,
                } => {
                    let cond_reg = em.materialize_val(cond, &LlvmType::Int(1))?;
                    let t_copies = edge_phis.get(&(block.label.clone(), true_target.clone()));
                    let f_copies = edge_phis.get(&(block.label.clone(), false_target.clone()));

                    // Decide if each edge's PHI copies can be placed inline safely or need a trampoline.
                    let conflict_between_edges = match (t_copies, f_copies) {
                        (Some(tc), Some(fc)) => tc
                            .iter()
                            .any(|(td, _, _)| fc.iter().any(|(fd, _, _)| fd == td)),
                        _ => false,
                    };
                    let t_needs_tramp = t_copies.is_some_and(|tc| {
                        conflict_between_edges
                            || tc.iter().any(|(d, _, _)| {
                                *d == cond_reg || phi_vreg_used_outside.contains(d)
                            })
                    });
                    let f_needs_tramp = f_copies.is_some_and(|fc| {
                        conflict_between_edges
                            || fc.iter().any(|(d, _, _)| {
                                *d == cond_reg || phi_vreg_used_outside.contains(d)
                            })
                    });

                    // Emit safe inline copies before branch (note: cond_reg is already computed!).
                    if !t_needs_tramp {
                        if let Some(tc) = t_copies {
                            em.emit_parallel_phi_copies(tc)?;
                        }
                    }
                    if !f_needs_tramp {
                        if let Some(fc) = f_copies {
                            em.emit_parallel_phi_copies(fc)?;
                        }
                    }

                    let eff_false = if f_needs_tramp {
                        let lbl = make_trampoline(
                            &block.label,
                            false_target,
                            f_copies.unwrap().clone(),
                            &mut trampolines,
                        );
                        targeted_blocks.insert(false_target.clone());
                        lbl
                    } else {
                        false_target.clone()
                    };

                    let eff_true = if t_needs_tramp {
                        let lbl = make_trampoline(
                            &block.label,
                            true_target,
                            t_copies.unwrap().clone(),
                            &mut trampolines,
                        );
                        targeted_blocks.insert(true_target.clone());
                        lbl
                    } else {
                        true_target.clone()
                    };

                    em.emit_br_if_zero(cond_reg, &eff_false)?;
                    if Some(eff_true.as_str()) != next_lbl {
                        em.emit_jmp(&eff_true)?;
                    }
                }
                ParsedInst::Switch {
                    ty,
                    val,
                    default_target,
                    cases,
                } => {
                    let w = ty
                        .int_width()
                        .ok_or_else(|| format!("unsupported switch type `{ty:?}`"))?;
                    let v_raw = em.materialize_val(val, ty)?;
                    let v_norm = em.zext_width(v_raw, w)?;

                    for (cv, target) in cases {
                        let mask = if w < 64 {
                            (*cv as u64) & ((1u64 << w) - 1)
                        } else {
                            *cv as u64
                        };
                        let c_reg = em.emit_const(mask as i64)?;
                        let ne = em.alloc_reg()?;
                        em.emit(IrOp::CmpNe, ne, v_norm, c_reg, 0);

                        let eff_target = if let Some(copies) =
                            edge_phis.get(&(block.label.clone(), target.clone()))
                        {
                            targeted_blocks.insert(target.clone());
                            make_trampoline(&block.label, target, copies.clone(), &mut trampolines)
                        } else {
                            target.clone()
                        };
                        em.emit_br_if_zero(ne, &eff_target)?;
                    }

                    if let Some(copies) =
                        edge_phis.get(&(block.label.clone(), default_target.clone()))
                    {
                        em.emit_parallel_phi_copies(copies)?;
                    }
                    if Some(default_target.as_str()) != next_lbl {
                        em.emit_jmp(default_target)?;
                    }
                }
                ParsedInst::Ret { .. } | ParsedInst::Unreachable => {
                    em.lower_inst(term)?;
                }
                _ => {
                    // Block had no explicit terminator (unlikely in valid LLVM IR).
                }
            }
        }
    }

    // Emit any deferred critical-edge trampoline blocks at the end of the function.
    for (tramp_lbl, real_target, copies) in trampolines {
        let lid = em.get_or_alloc_label(&tramp_lbl)?;
        em.emit(IrOp::Label, 0, 0, 0, lid);
        em.emit_parallel_phi_copies(&copies)?;
        em.emit_jmp(&real_target)?;
    }

    // Ensure every label allocated via forward jumps actually had its `IrOp::Label` emitted.
    // (Could happen if a trampoline targeted a block that had been fallthrough-only initially.)
    let emitted_labels: HashSet<i64> = em
        .insts
        .iter()
        .filter(|i| i.op == IrOp::Label as u16)
        .map(|i| i.imm)
        .collect();
    for (lbl_name, &lid) in &em.label_ids {
        if !emitted_labels.contains(&lid) {
            return Err(format!("unresolved target label %{lbl_name}"));
        }
    }

    Ok(LoweredFuncDraft {
        name: func.name,
        param_count: func.params.len() as u32,
        reg_count: em.next_reg as u32,
        insts: em.insts,
        call_sites: em.call_sites,
    })
}

// ============================================================================
// 6. Unit & End-to-End Real clang++ 23.1.5 + JIT Execution Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use gpucxx_codegen::{codegen_module_cpu, optimize_ir_module};
    use gpucxx_ir::TargetAbi;
    use std::path::PathBuf;
    use std::process::Command;

    fn find_clangxx() -> Option<PathBuf> {
        for p in [
            r"C:\Program Files\LLVM\bin\clang++.exe",
            r"O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang++.exe",
        ] {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
        None
    }

    fn emit_ll_with_clang(cpp_src: &str, opt_flag: &str) -> Option<String> {
        let clang = find_clangxx()?;
        let mut child = Command::new(&clang)
            .args(["-std=c++20", "-S", "-emit-llvm", opt_flag, "-x", "c++", "-", "-o", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn clang++");
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(cpp_src.as_bytes())
            .expect("write stdin to clang++");
        let out = child.wait_with_output().expect("wait clang++");
        assert!(
            out.status.success(),
            "clang++ {opt_flag} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8(out.stdout).expect("UTF-8 LLVM IR"))
    }

    #[test]
    #[allow(non_snake_case)]
    fn clang_O0_and_O1_cpp20_templates_and_classes() {
        let cpp = r#"
#include <cstdint>

template<typename T>
T mix(T a, T b) {
    return (a ^ b) + (a * 3);
}

class Acc {
    int64_t sum;
    int64_t xr;
public:
    Acc(int64_t s, int64_t x) : sum(s), xr(x) {}
    void add(int64_t v) {
        sum += v;
        xr ^= v;
    }
    int64_t finish() const {
        return sum + xr;
    }
};

extern "C" int64_t run_acc(int64_t n) {
    Acc a(1, 2);
    for (int64_t i = 0; i < n; ++i) {
        a.add(mix<int64_t>(i, n));
    }
    return a.finish();
}

extern "C" int64_t run_mix_i32(int64_t a, int64_t b) {
    return static_cast<int64_t>(mix<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)));
}
"#;

        let expected_run_acc = |n: i64| -> i64 {
            let mut sum = 1i64;
            let mut xr = 2i64;
            for i in 0..n {
                let v = (i ^ n).wrapping_add(i.wrapping_mul(3));
                sum = sum.wrapping_add(v);
                xr ^= v;
            }
            sum.wrapping_add(xr)
        };

        for opt in ["-O0", "-O1"] {
            let Some(ll) = emit_ll_with_clang(cpp, opt) else {
                eprintln!("clang++ not found; skipping test");
                return;
            };
            let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse LLVM IR");
            assert!(
                report.imported_fns >= 2,
                "[{opt}] expected >= 2 imported fns, report={report:?}\nLL:\n{ll}"
            );
            assert!(
                module.func_names.iter().any(|n| n == "run_acc"),
                "[{opt}] missing run_acc in {:?}, skips={:?}",
                module.func_names,
                report.skip_reasons
            );
            assert!(
                module.func_names.iter().any(|n| n == "run_mix_i32"),
                "[{opt}] missing run_mix_i32 in {:?}, skips={:?}",
                module.func_names,
                report.skip_reasons
            );

            optimize_ir_module(&mut module);
            let res = codegen_module_cpu(&module, TargetAbi::host_default())
                .unwrap_or_else(|e| panic!("[{opt}] codegen failed: {e}"));

            #[cfg(windows)]
            {
                for n in [0i64, 1, 5, 10, 42] {
                    let got = gpucxx_codegen::jit_exec_i64(&res, "run_acc", &[n]).unwrap();
                    assert_eq!(got, expected_run_acc(n), "[{opt}] run_acc({n}) mismatch");
                }
                for (a, b) in [(7i64, 13), (100, 25), (-4, 9)] {
                    let a32 = a as i32;
                    let b32 = b as i32;
                    let exp = ((a32 ^ b32).wrapping_add(a32.wrapping_mul(3))) as i64;
                    let got = gpucxx_codegen::jit_exec_i64(&res, "run_mix_i32", &[a, b]).unwrap();
                    assert_eq!(got, exp, "[{opt}] run_mix_i32({a}, {b}) mismatch");
                }
            }
        }
    }

    #[test]
    fn clang_double_sse2_and_byte_pointer_loop() {
        let cpp = r#"
#include <cstdint>

extern "C" int64_t horner_and_mem(const uint8_t* bytes, uint32_t* words, int64_t n, int64_t x) {
    double xd = static_cast<double>(x) * 0.5;
    double poly = ((1.5 * xd - 2.25) * xd + 3.75);
    if (poly < 0.0) {
        poly = -poly;
    }
    int64_t sum = static_cast<int64_t>(poly * 100.0);
    for (int64_t i = 0; i < n; ++i) {
        uint8_t b = bytes[i];
        uint32_t w = words[i];
        words[i] = w + static_cast<uint32_t>(b);
        sum += static_cast<int64_t>(b) + static_cast<int64_t>(w);
    }
    return sum;
}
"#;

        for opt in ["-O0", "-O1"] {
            let Some(ll) = emit_ll_with_clang(cpp, opt) else {
                eprintln!("clang++ not found; skipping test");
                return;
            };
            let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse LLVM IR");
            assert_eq!(
                report.imported_fns, 1,
                "[{opt}] expected horner_and_mem imported, report={report:?}\nLL:\n{ll}"
            );
            optimize_ir_module(&mut module);
            let res = codegen_module_cpu(&module, TargetAbi::host_default())
                .unwrap_or_else(|e| panic!("[{opt}] codegen failed: {e}"));

            #[cfg(windows)]
            {
                let bytes: [u8; 6] = [10, 20, 30, 40, 200, 255];
                let mut words: [u32; 6] = [100, 200, 300, 400, 500, 600];
                let x = 6i64; // xd = 3.0 -> ((4.5 - 2.25)*3 + 3.75) = 10.5 -> *100 = 1050
                let ret = gpucxx_codegen::jit_exec_i64(
                    &res,
                    "horner_and_mem",
                    &[
                        bytes.as_ptr() as i64,
                        words.as_mut_ptr() as i64,
                        bytes.len() as i64,
                        x,
                    ],
                )
                .unwrap();
                let expected_sum: i64 = 1050
                    + bytes.iter().map(|&b| b as i64).sum::<i64>()
                    + [100i64, 200, 300, 400, 500, 600].iter().sum::<i64>();
                assert_eq!(ret, expected_sum, "[{opt}] horner_and_mem return mismatch");
                assert_eq!(
                    words,
                    [110, 220, 330, 440, 700, 855],
                    "[{opt}] horner_and_mem memory mutation mismatch"
                );
            }
        }
    }

    #[test]
    fn clang_real_fmt_or_zstd_header_smoke() {
        let Some(clang) = find_clangxx() else {
            eprintln!("clang++ not found; skipping zstd smoke test");
            return;
        };
        let zstd_common = PathBuf::from(r"G:\gpucxx-test-corpus\zstd\lib\common\zstd_common.c");
        if !zstd_common.is_file() {
            eprintln!("zstd corpus not present; skipping zstd smoke test");
            return;
        }
        let out = Command::new(&clang)
            .args([
                "-x",
                "c",
                "-S",
                "-emit-llvm",
                "-O1",
                "-I",
                r"G:\gpucxx-test-corpus\zstd\lib",
                "-I",
                r"G:\gpucxx-test-corpus\zstd\lib\common",
            ])
            .arg(&zstd_common)
            .args(["-o", "-"])
            .output()
            .expect("run clang++ on zstd_common.c");
        assert!(
            out.status.success(),
            "clang++ zstd_common.c failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ll = String::from_utf8(out.stdout).expect("UTF-8 LLVM IR");
        let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse zstd_common.ll");
        assert!(
            report.total_fns >= 5 && report.imported_fns >= 3,
            "expected >= 3 imported zstd functions, got {report:?}"
        );
        assert_eq!(report.imported_fns + report.skipped_fns, report.total_fns);
        assert_eq!(report.skip_reasons.len(), report.skipped_fns);

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen zstd_common");
        #[cfg(windows)]
        {
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "ZSTD_versionNumber", &[]).unwrap(),
                10600
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "ZSTD_isError", &[0]).unwrap(),
                0
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "ZSTD_isError", &[-1]).unwrap(),
                1
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "ZSTD_getErrorCode", &[-5]).unwrap(),
                5
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "ZSTD_getErrorCode", &[42]).unwrap(),
                0
            );
        }
    }

    #[test]
    fn unit_phi_swap_cycle_unsigned_ops_switch_and_intrinsics() {
        let ll = r#"
define dso_local i64 @swap_loop(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %a = phi i64 [ 10, %entry ], [ %b, %loop ]
  %b = phi i64 [ 20, %entry ], [ %a, %loop ]
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop
exit:
  %r = add i64 %a, %b
  %out = add i64 %r, %a
  ret i64 %out
}

define dso_local i64 @switch_and_intrinsics(i64 %x, i64 %y) {
entry:
  switch i64 %x, label %def [
    i64 0, label %c0
    i64 1, label %c1
    i64 2, label %c2
  ]
c0:
  %p = call i64 @llvm.ctpop.i64(i64 %y)
  ret i64 %p
c1:
  %r = call i64 @llvm.fshl.i64(i64 %y, i64 %y, i64 4)
  ret i64 %r
c2:
  %q = udiv i64 %y, 10
  ret i64 %q
def:
  %m = call i64 @llvm.smax.i64(i64 %x, i64 %y)
  %ab = call i64 @llvm.abs.i64(i64 %m, i1 false)
  ret i64 %ab
}

define dso_local i64 @hex_float_and_fcmp(i64 %a) {
entry:
  %fa = sitofp i64 %a to double
  %sum = fadd double %fa, 0x3FF8000000000000
  %neg = fneg double %sum
  %lt = fcmp olt double %neg, 0.000000e+00
  %res = select i1 %lt, i64 100, i64 200
  ret i64 %res
}

define dso_local <4 x float> @unsupported_vec(<4 x float> %v) {
entry:
  ret <4 x float> %v
}
"#;
        let (mut module, report) = parse_llvm_ir_with_report(ll).expect("parse unit IR");
        assert_eq!(report.total_fns, 4);
        assert_eq!(report.imported_fns, 3);
        assert_eq!(report.skipped_fns, 1);
        assert_eq!(report.skip_reasons[0].0, "unsupported_vec");

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen unit IR");

        #[cfg(windows)]
        {
            // swap_loop: after 1 iter a=10, b=20 -> (10+20)+10 = 40; after 2 iters a=20, b=10 -> 50
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "swap_loop", &[1]).unwrap(), 40);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "swap_loop", &[2]).unwrap(), 50);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "swap_loop", &[3]).unwrap(), 40);

            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "switch_and_intrinsics", &[0, 0xF0F0]).unwrap(),
                8
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "switch_and_intrinsics", &[1, 0x1234_5678_9ABC_DEF0u64 as i64])
                    .unwrap(),
                0x2345_6789_ABCD_EF01u64 as i64
            );
            // udiv of u64::MAX (-1i64) / 10 = 1844674407370955161
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "switch_and_intrinsics", &[2, -1]).unwrap(),
                (u64::MAX / 10) as i64
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "switch_and_intrinsics", &[99, -50]).unwrap(),
                99
            );

            // hex_float_and_fcmp: 0x3FF8000000000000 == 1.5
            // a = 2 -> sum = 3.5 -> neg = -3.5 < 0.0 -> 100
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "hex_float_and_fcmp", &[2]).unwrap(), 100);
            // a = -5 -> sum = -3.5 -> neg = +3.5 < 0.0 is false -> 200
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "hex_float_and_fcmp", &[-5]).unwrap(), 200);
        }
    }

    #[test]
    fn clang_o2_sroa_switch_f32_u16_and_bit_ops() {
        let cpp = r#"
#include <cstdint>

struct Vec2 {
    int64_t x;
    int64_t y;
};

constexpr int64_t kBias = 17;

extern "C" int64_t sroa_and_switch(int64_t mode, int64_t a, int64_t b) {
    Vec2 v{a + kBias, b * 2};
    switch (mode) {
        case 0: return v.x + v.y;
        case 1: return v.x ^ v.y;
        case 2: return static_cast<int64_t>(static_cast<uint64_t>(v.x) >> 2);
        default: return v.x - v.y;
    }
}

extern "C" int64_t rw_u16_and_f32(uint16_t* u16s, float* f32s, int64_t n) {
    double acc = 0.0;
    int64_t isum = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint16_t v = u16s[i];
        u16s[i] = static_cast<uint16_t>(v + 3);
        isum += static_cast<int64_t>(v);
        float fv = f32s[i];
        f32s[i] = fv * 2.0f;
        acc += static_cast<double>(fv);
    }
    return isum + static_cast<int64_t>(acc * 10.0);
}
"#;
        for opt in ["-O0", "-O1", "-O2"] {
            let Some(ll) = emit_ll_with_clang(cpp, opt) else {
                return;
            };
            let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse LLVM IR");
            assert_eq!(
                report.imported_fns, 2,
                "[{opt}] expected 2 imported fns, report={report:?}\nLL:\n{ll}"
            );
            optimize_ir_module(&mut module);
            let res = codegen_module_cpu(&module, TargetAbi::host_default())
                .unwrap_or_else(|e| panic!("[{opt}] codegen failed: {e}"));

            #[cfg(windows)]
            {
                assert_eq!(
                    gpucxx_codegen::jit_exec_i64(&res, "sroa_and_switch", &[0, 10, 5]).unwrap(),
                    37
                );
                assert_eq!(
                    gpucxx_codegen::jit_exec_i64(&res, "sroa_and_switch", &[1, 10, 5]).unwrap(),
                    27 ^ 10
                );
                assert_eq!(
                    gpucxx_codegen::jit_exec_i64(&res, "sroa_and_switch", &[2, -25, 0]).unwrap(),
                    ((-8i64) as u64 >> 2) as i64
                );
                assert_eq!(
                    gpucxx_codegen::jit_exec_i64(&res, "sroa_and_switch", &[9, 10, 5]).unwrap(),
                    17
                );

                let mut u16s: [u16; 3] = [100, 300, 65500];
                let mut f32s: [f32; 3] = [1.5, -0.5, 2.25];
                let got = gpucxx_codegen::jit_exec_i64(
                    &res,
                    "rw_u16_and_f32",
                    &[u16s.as_mut_ptr() as i64, f32s.as_mut_ptr() as i64, 3],
                )
                .unwrap();
                // isum = 65900, acc = 3.25 -> acc*10 = 32 -> total 65932
                assert_eq!(got, 65932, "[{opt}] rw_u16_and_f32 return mismatch");
                assert_eq!(u16s, [103, 303, 65503], "[{opt}] u16 array mismatch");
                assert_eq!(f32s, [3.0f32, -1.0f32, 4.5f32], "[{opt}] f32 array mismatch");
            }
        }
    }

    #[test]
    fn unit_fcmp_nan_bswap_and_bitcount() {
        let ll = r#"
define dso_local i64 @test_fcmp(i64 %a_bits, i64 %b_bits) {
entry:
  %a = bitcast i64 %a_bits to double
  %b = bitcast i64 %b_bits to double
  %oeq = fcmp oeq double %a, %b
  %ole = fcmp ole double %a, %b
  %oge = fcmp oge double %a, %b
  %one = fcmp one double %a, %b
  %une = fcmp une double %a, %b
  %ord = fcmp ord double %a, %b
  %b0 = zext i1 %oeq to i64
  %b1 = zext i1 %ole to i64
  %b2 = zext i1 %oge to i64
  %b3 = zext i1 %one to i64
  %b4 = zext i1 %une to i64
  %b5 = zext i1 %ord to i64
  %s1 = shl i64 %b1, 1
  %s2 = shl i64 %b2, 2
  %s3 = shl i64 %b3, 3
  %s4 = shl i64 %b4, 4
  %s5 = shl i64 %b5, 5
  %r0 = or i64 %b0, %s1
  %r1 = or i64 %r0, %s2
  %r2 = or i64 %r1, %s3
  %r3 = or i64 %r2, %s4
  %r4 = or i64 %r3, %s5
  ret i64 %r4
}

define dso_local i64 @test_bits(i64 %x) {
entry:
  %sw = call i64 @llvm.bswap.i64(i64 %x)
  %lz = call i64 @llvm.ctlz.i64(i64 %x, i1 false)
  %tz = call i64 @llvm.cttz.i64(i64 %x, i1 false)
  %r0 = add i64 %lz, %tz
  %r1 = xor i64 %sw, %r0
  ret i64 %r1
}
"#;
        let mut module = parse_llvm_ir(ll).expect("parse unit_fcmp_nan_bswap_and_bitcount");
        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen");

        #[cfg(windows)]
        {
            let run_fcmp = |a: f64, b: f64| -> i64 {
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "test_fcmp",
                    &[a.to_bits() as i64, b.to_bits() as i64],
                )
                .unwrap()
            };
            // -0.0 vs +0.0: oeq=1, ole=1, oge=1, one=0, une=0, ord=1 -> 0b100111 = 39
            assert_eq!(run_fcmp(-0.0, 0.0), 0b100111);
            // NaN vs 1.0: oeq=0, ole=0, oge=0, one=0, une=1, ord=0 -> 0b010000 = 16
            assert_eq!(run_fcmp(f64::NAN, 1.0), 0b010000);
            // 1.0 vs 2.0: oeq=0, ole=1, oge=0, one=1, une=1, ord=1 -> 0b111010 = 58
            assert_eq!(run_fcmp(1.0, 2.0), 0b111010);

            let x = 0x0102_0304_0506_0708u64;
            let expected = (x.swap_bytes() as i64)
                ^ ((x.leading_zeros() as i64) + (x.trailing_zeros() as i64));
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_bits", &[x as i64]).unwrap(),
                expected
            );
            // x = 0: bswap=0, ctlz=64, cttz=64 -> 128
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_bits", &[0]).unwrap(),
                128
            );
        }
    }
}
