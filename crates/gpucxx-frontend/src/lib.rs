//! Two-pass C++ subset frontend lowering to flat `gpucxx_ir::IrModule`.
//!
//! Supports `extern "C"`, nested `namespace`, `struct`/`class` with field offsets and methods
//! (`Name__method` with implicit `this` as Param 0), free & recursive functions, references,
//! pointers (`p[i]`, `*p`, `ptr->field`), `double` SSE2/IEEE-754 arithmetic, full control flow
//! (`if`/`else`, `while`, `for`, `do..while`, `switch`/`case`/`default`, `break`/`continue`),
//! and deterministic multi-threaded parsing for large modules (`>= 64` functions).

use std::collections::HashMap;

use gpucxx_ir::{IrFuncHeader, IrInst, IrModule, IrOp, Token, TokenKind};
use gpucxx_lexer::{dfa_monoid_scan_states, tokens_from_states};

const PARALLEL_FUNC_THRESHOLD: usize = 64;

// ============================================================================
// Type & metadata model
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum ElemType {
    I64,
    F64,
    I32,
    U8,
    Struct(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ValType {
    I64,
    F64,
    Ptr(Box<ElemType>),
    Struct(String),
    Void,
}

impl ValType {
    fn is_f64(&self) -> bool {
        matches!(self, ValType::F64)
    }

    fn as_elem_type(&self) -> ElemType {
        match self {
            ValType::F64 => ElemType::F64,
            ValType::Struct(s) => ElemType::Struct(s.clone()),
            _ => ElemType::I64,
        }
    }
}

#[derive(Debug, Clone)]
struct FieldInfo {
    name: String,
    offset: i64,
    size: i64,
    val_ty: ValType,
}

#[derive(Debug, Clone)]
struct StructInfo {
    name: String,
    fields: Vec<FieldInfo>,
    size: i64,
}

impl StructInfo {
    fn find_field(&self, name: &str) -> Option<&FieldInfo> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone)]
struct ParamSpec {
    name: String,
    ty: ValType,
    is_ref: bool,
}

#[derive(Debug, Clone)]
struct FuncSig {
    index: usize,
    ret_ty: ValType,
    ret_is_ref: bool,
    params: Vec<ParamSpec>,
}

#[derive(Debug, Clone)]
struct FuncTask {
    name: String,
    ret_ty: ValType,
    ret_is_ref: bool,
    params: Vec<ParamSpec>,
    body_start: usize,
    body_end: usize,
    enclosing_struct: Option<String>,
    enclosing_ns: Vec<String>,
    type_subst: HashMap<String, (ValType, ElemType, i64)>,
}

#[derive(Debug, Clone)]
struct TemplateFuncDef {
    name: String,
    type_params: Vec<String>,
    ret_start: usize,
    ret_end: usize,
    params_start: usize,
    params_end: usize,
    body_start: usize,
    body_end: usize,
    enclosing_ns: Vec<String>,
}

#[derive(Debug, Clone)]
struct PendingInstantiation {
    name: String,
    enclosing_ns: Vec<String>,
    args: Vec<(ValType, ElemType, i64)>,
}

#[derive(Debug, Clone, Copy)]
enum ConstVal {
    I64(i64),
    F64(f64),
}

#[derive(Default)]
struct SharedContext {
    structs: HashMap<String, StructInfo>,
    type_aliases: HashMap<String, (ValType, ElemType, i64)>,
    global_consts: HashMap<String, ConstVal>,
    funcs: HashMap<String, FuncSig>,
    templates: HashMap<String, TemplateFuncDef>,
    pending_insts: Vec<PendingInstantiation>,
    tasks: Vec<FuncTask>,
}

impl SharedContext {
    fn resolve_struct(&self, name: &str, ns: &[String]) -> Option<&StructInfo> {
        for depth in (1..=ns.len()).rev() {
            let mut q = ns[..depth].join("__");
            q.push_str("__");
            q.push_str(name);
            if let Some(st) = self.structs.get(&q) {
                return Some(st);
            }
        }
        self.structs.get(name)
    }

    fn resolve_func(&self, name: &str, ns: &[String]) -> Option<&FuncSig> {
        for depth in (1..=ns.len()).rev() {
            let mut q = ns[..depth].join("__");
            q.push_str("__");
            q.push_str(name);
            if let Some(f) = self.funcs.get(&q) {
                return Some(f);
            }
        }
        self.funcs.get(name)
    }

    fn resolve_template(&self, name: &str, ns: &[String]) -> Option<&TemplateFuncDef> {
        for depth in (1..=ns.len()).rev() {
            let mut q = ns[..depth].join("__");
            q.push_str("__");
            q.push_str(name);
            if let Some(t) = self.templates.get(&q) {
                return Some(t);
            }
        }
        self.templates.get(name)
    }

    fn resolve_const(&self, name: &str, ns: &[String]) -> Option<ConstVal> {
        for depth in (1..=ns.len()).rev() {
            let mut q = ns[..depth].join("__");
            q.push_str("__");
            q.push_str(name);
            if let Some(c) = self.global_consts.get(&q) {
                return Some(*c);
            }
        }
        self.global_consts.get(name).copied()
    }

    fn elem_size(&self, elem: &ElemType) -> i64 {
        match elem {
            ElemType::I64 | ElemType::F64 => 8,
            ElemType::I32 => 4,
            ElemType::U8 => 1,
            ElemType::Struct(name) => self.structs.get(name).map_or(8, |s| s.size.max(1)),
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Two-pass C++ subset parser producing a flat `IrModule`.
pub struct Parser<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(src: &'a [u8], toks: &'a [Token]) -> Self {
        Self { src, toks, pos: 0 }
    }

    pub fn parse_module(&mut self) -> Result<IrModule, String> {
        let mut ctx = SharedContext::default();
        let mut ns_stack: Vec<String> = Vec::new();
        self.scan_scope(self.toks.len(), &mut ns_stack, false, &mut ctx)?;

        // Pass 1.5: Monomorphize explicit and call-site template instantiations
        self.instantiate_all_templates(&mut ctx)?;

        // Pass 2: parse function bodies (parallel via std::thread::scope for >= 64 functions)
        let compiled = compile_all_functions(self.src, self.toks, &ctx)?;

        let mut func_names = Vec::with_capacity(ctx.tasks.len());
        let mut funcs = Vec::with_capacity(ctx.tasks.len());
        let mut insts = Vec::new();

        for (task, (mut hdr, fn_insts)) in ctx.tasks.into_iter().zip(compiled.into_iter()) {
            hdr.inst_offset = insts.len() as u32;
            hdr.inst_count = fn_insts.len() as u32;
            func_names.push(task.name);
            funcs.push(hdr);
            insts.extend(fn_insts);
        }

        Ok(IrModule {
            func_names,
            func_linkages: Vec::new(),
            funcs,
            insts,
            extern_symbols: Vec::new(),
            data_symbols: Vec::new(),
        })
    }

    // ---- Token helpers ----

    #[inline]
    fn kind_at(&self, idx: usize) -> u16 {
        if idx < self.toks.len() {
            self.toks[idx].kind
        } else {
            TokenKind::Eof as u16
        }
    }

    #[inline]
    fn peek(&self) -> u16 {
        self.kind_at(self.pos)
    }

    #[inline]
    fn slice_at(&self, idx: usize) -> &'a [u8] {
        if idx < self.toks.len() {
            self.toks[idx].slice(self.src)
        } else {
            b""
        }
    }

    #[inline]
    fn str_at(&self, idx: usize) -> &'a str {
        std::str::from_utf8(self.slice_at(idx)).unwrap_or("")
    }

    fn find_matching_brace(&self, open_idx: usize, limit: usize) -> Result<usize, String> {
        if open_idx >= limit || self.kind_at(open_idx) != TokenKind::LBrace as u16 {
            return Err(format!("expected '{{' at token {}", open_idx));
        }
        let mut depth = 0usize;
        let mut i = open_idx;
        while i < limit {
            let k = self.kind_at(i);
            if k == TokenKind::LBrace as u16 {
                depth += 1;
            } else if k == TokenKind::RBrace as u16 {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            i += 1;
        }
        Err("unmatched '{' in C++ source".to_string())
    }

    fn skip_to_semi(&mut self, limit: usize) {
        let mut depth = 0usize;
        while self.pos < limit {
            let k = self.peek();
            if k == TokenKind::LBrace as u16 {
                depth += 1;
            } else if k == TokenKind::RBrace as u16 {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            } else if k == TokenKind::Semi as u16 && depth == 0 {
                self.pos += 1;
                break;
            }
            self.pos += 1;
        }
    }

    // ---- Pass 1: Top-level / Namespace / Struct / Class discovery ----

    fn scan_scope(
        &mut self,
        limit: usize,
        ns_stack: &mut Vec<String>,
        extern_c: bool,
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        while self.pos < limit && self.peek() != TokenKind::Eof as u16 {
            let k = self.peek();
            if k == TokenKind::Semi as u16 {
                self.pos += 1;
                continue;
            }

            // `extern "C" { ... }` or `extern "C" <decl>`
            if k == TokenKind::KwExtern as u16 {
                self.pos += 1;
                let mut is_c_linkage = extern_c;
                if self.pos < limit && self.peek() == TokenKind::StringLit as u16 {
                    let s = self.slice_at(self.pos);
                    if s == b"\"C\"" {
                        is_c_linkage = true;
                    }
                    self.pos += 1;
                }
                if self.pos < limit && self.peek() == TokenKind::LBrace as u16 {
                    let close = self.find_matching_brace(self.pos, limit)?;
                    self.pos += 1;
                    self.scan_scope(close, ns_stack, is_c_linkage, ctx)?;
                    self.pos = close + 1;
                    continue;
                } else {
                    self.scan_decl(limit, ns_stack, is_c_linkage, ctx)?;
                    continue;
                }
            }

            // `namespace foo { ... }` or `namespace a::b { ... }`
            if k == TokenKind::KwNamespace as u16 {
                self.pos += 1;
                let mut pushed = 0usize;
                while self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                    ns_stack.push(self.str_at(self.pos).to_string());
                    pushed += 1;
                    self.pos += 1;
                    if self.pos < limit && self.peek() == TokenKind::ColonColon as u16 {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos < limit && self.peek() == TokenKind::LBrace as u16 {
                    let close = self.find_matching_brace(self.pos, limit)?;
                    self.pos += 1;
                    self.scan_scope(close, ns_stack, extern_c, ctx)?;
                    self.pos = close + 1;
                } else {
                    self.skip_to_semi(limit);
                }
                for _ in 0..pushed {
                    ns_stack.pop();
                }
                continue;
            }

            // `enum Name { ... };` or `enum class Name { ... };`
            if k == TokenKind::Ident as u16 && self.str_at(self.pos) == "enum" {
                self.scan_enum(limit, ns_stack, extern_c, ctx)?;
                continue;
            }

            // `struct Name { ... };` or `class Name { ... };`
            if k == TokenKind::KwStruct as u16 || k == TokenKind::KwClass as u16 {
                // Distinguish `struct Name { ... };` from `struct Name f(...)` (C-style return type)
                if self.looks_like_struct_def(limit) {
                    self.scan_struct_or_class(limit, ns_stack, extern_c, ctx)?;
                    continue;
                }
            }

            // `using Alias = Type;` or `using namespace ...;`
            if k == TokenKind::KwUsing as u16 {
                self.scan_using(limit, ns_stack, ctx)?;
                continue;
            }

            // `typedef Type Alias;`
            if k == TokenKind::KwTypedef as u16 {
                self.scan_typedef(limit, ns_stack, ctx)?;
                continue;
            }

            // `template<typename T> ...` or explicit instantiation `template Ret fn<Arg>(...);`
            if k == TokenKind::KwTemplate as u16 {
                self.scan_template(limit, ns_stack, extern_c, ctx)?;
                continue;
            }

            // Function or global constant declaration
            self.scan_decl(limit, ns_stack, extern_c, ctx)?;
        }
        Ok(())
    }

    fn looks_like_struct_def(&self, limit: usize) -> bool {
        let mut i = self.pos + 1;
        if i < limit && self.kind_at(i) == TokenKind::Ident as u16 {
            i += 1;
        }
        if i >= limit {
            return false;
        }
        let next = self.kind_at(i);
        next == TokenKind::LBrace as u16
            || next == TokenKind::Semi as u16
            || next == TokenKind::Colon as u16
    }

    fn scan_using(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        self.pos += 1; // consume `using`
        if self.pos < limit && self.peek() == TokenKind::KwNamespace as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }
        if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
            let alias = self.str_at(self.pos).to_string();
            self.pos += 1;
            if self.pos < limit && self.peek() == TokenKind::Assign as u16 {
                self.pos += 1;
                if let Some((ty, elem, sz, _is_ref)) = self.parse_type_spec(limit, ns_stack, ctx) {
                    ctx.type_aliases.insert(alias, (ty, elem, sz));
                }
            }
        }
        self.skip_to_semi(limit);
        Ok(())
    }

    fn scan_typedef(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        self.pos += 1; // consume `typedef`
        if let Some((ty, elem, sz, _is_ref)) = self.parse_type_spec(limit, ns_stack, ctx) {
            if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                let alias = self.str_at(self.pos).to_string();
                ctx.type_aliases.insert(alias, (ty, elem, sz));
                self.pos += 1;
            }
        }
        self.skip_to_semi(limit);
        Ok(())
    }

    fn scan_enum(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        extern_c: bool,
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        self.pos += 1; // consume `enum`
        let mut is_scoped = false;
        if self.pos < limit
            && (self.peek() == TokenKind::KwClass as u16
                || self.peek() == TokenKind::KwStruct as u16)
        {
            is_scoped = true;
            self.pos += 1;
        }

        let enum_name = if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
            let n = self.str_at(self.pos).to_string();
            self.pos += 1;
            Some(n)
        } else {
            None
        };

        // Optional underlying type `: int` / `: uint8_t` / `: int64_t`
        let mut underlying = (ValType::I64, ElemType::I32, 4i64);
        if self.pos < limit && self.peek() == TokenKind::Colon as u16 {
            self.pos += 1;
            if let Some((vt, et, sz, _)) = self.parse_type_spec(limit, ns_stack, ctx) {
                underlying = (vt, et, sz);
            }
            while self.pos < limit
                && self.peek() != TokenKind::LBrace as u16
                && self.peek() != TokenKind::Semi as u16
            {
                self.pos += 1;
            }
        }

        if let Some(ref ename) = enum_name {
            let qname = qualify_name(ns_stack, ename, extern_c);
            ctx.type_aliases.insert(qname, underlying.clone());
            if !ns_stack.is_empty() {
                ctx.type_aliases.insert(ename.clone(), underlying);
            }
        }

        if self.pos >= limit || self.peek() != TokenKind::LBrace as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }

        let close = self.find_matching_brace(self.pos, limit)?;
        self.pos += 1; // consume `{`

        let mut next_val: i64 = 0;
        while self.pos < close {
            if self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
                continue;
            }
            if self.peek() != TokenKind::Ident as u16 {
                self.pos += 1;
                continue;
            }
            let enumerator = self.str_at(self.pos).to_string();
            self.pos += 1;

            let val = if self.pos < close && self.peek() == TokenKind::Assign as u16 {
                self.pos += 1;
                let v = match self.eval_simple_const(close, ctx, ns_stack) {
                    Some(ConstVal::I64(n)) => n,
                    _ => next_val,
                };
                while self.pos < close && self.peek() != TokenKind::Comma as u16 {
                    self.pos += 1;
                }
                v
            } else {
                next_val
            };
            next_val = val.wrapping_add(1);

            if let Some(ref ename) = enum_name {
                let scoped_key = qualify_name(ns_stack, &format!("{}__{}", ename, enumerator), extern_c);
                ctx.global_consts.insert(scoped_key, ConstVal::I64(val));
            }
            if !is_scoped {
                let unscoped_key = qualify_name(ns_stack, &enumerator, extern_c);
                ctx.global_consts.insert(unscoped_key, ConstVal::I64(val));
            }

            if self.pos < close && self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
            }
        }

        self.pos = close + 1;
        if self.pos < limit && self.peek() == TokenKind::Semi as u16 {
            self.pos += 1;
        }
        Ok(())
    }

    fn scan_struct_or_class(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        extern_c: bool,
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        self.pos += 1; // consume `struct` or `class`
        let short_name = if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
            let s = self.str_at(self.pos).to_string();
            self.pos += 1;
            s
        } else {
            self.skip_to_semi(limit);
            return Ok(());
        };

        // Forward declaration `struct Foo;`
        if self.pos < limit && self.peek() == TokenKind::Semi as u16 {
            self.pos += 1;
            return Ok(());
        }

        // Skip optional inheritance `: public Base`
        if self.pos < limit && self.peek() == TokenKind::Colon as u16 {
            while self.pos < limit && self.peek() != TokenKind::LBrace as u16 {
                self.pos += 1;
            }
        }

        if self.pos >= limit || self.peek() != TokenKind::LBrace as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }

        let qual_name = qualify_name(ns_stack, &short_name, extern_c);
        let close = self.find_matching_brace(self.pos, limit)?;
        self.pos += 1;

        // Pre-register struct name so self-referential pointers (`Node* next`) resolve cleanly
        ctx.structs.entry(qual_name.clone()).or_insert_with(|| StructInfo {
            name: qual_name.clone(),
            fields: Vec::new(),
            size: 0,
        });

        let mut fields = Vec::new();
        let mut offset = 0i64;
        let mut max_align = 1i64;

        // Scan struct body for fields and methods
        let mut pending_methods: Vec<(String, ValType, bool, Vec<ParamSpec>, usize, usize, bool)> =
            Vec::new();

        while self.pos < close {
            let k = self.peek();
            if k == TokenKind::Semi as u16 {
                self.pos += 1;
                continue;
            }
            // Access specifiers: `public:`, `private:`, `protected:`
            if matches!(
                k,
                x if x == TokenKind::KwPublic as u16
                    || x == TokenKind::KwPrivate as u16
                    || x == TokenKind::KwProtected as u16
            ) {
                self.pos += 1;
                if self.pos < close && self.peek() == TokenKind::Colon as u16 {
                    self.pos += 1;
                }
                continue;
            }

            // Detect `static` qualifier
            let start_pos = self.pos;
            let mut is_static = false;
            while self.pos < close {
                let qk = self.peek();
                if qk == TokenKind::KwStatic as u16 {
                    is_static = true;
                    self.pos += 1;
                } else if qk == TokenKind::KwInline as u16
                    || qk == TokenKind::KwConstexpr as u16
                {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            // Skip constructors/destructors if present
            if self.pos < close
                && ((self.peek() == TokenKind::Ident as u16
                    && self.str_at(self.pos) == short_name
                    && self.kind_at(self.pos + 1) == TokenKind::LParen as u16)
                    || self.peek() == TokenKind::Tilde as u16)
            {
                while self.pos < close
                    && self.peek() != TokenKind::LBrace as u16
                    && self.peek() != TokenKind::Semi as u16
                {
                    self.pos += 1;
                }
                if self.pos < close && self.peek() == TokenKind::LBrace as u16 {
                    let mc = self.find_matching_brace(self.pos, close)?;
                    self.pos = mc + 1;
                } else if self.pos < close {
                    self.pos += 1;
                }
                continue;
            }

            // Parse member type
            let Some((val_ty, _elem_ty, elem_sz, ret_is_ref)) =
                self.parse_type_spec(close, ns_stack, ctx)
            else {
                self.pos = start_pos + 1;
                self.skip_to_semi(close);
                continue;
            };

            if self.pos >= close || self.peek() != TokenKind::Ident as u16 {
                self.skip_to_semi(close);
                continue;
            }
            let member_name = self.str_at(self.pos).to_string();
            self.pos += 1;

            if self.pos < close && self.peek() == TokenKind::LParen as u16 {
                // Member method
                let mut params = Vec::new();
                if !is_static {
                    params.push(ParamSpec {
                        name: "this".to_string(),
                        ty: ValType::Ptr(Box::new(ElemType::Struct(qual_name.clone()))),
                        is_ref: false,
                    });
                }
                let explicit_params = self.parse_param_list(close, ns_stack, ctx)?;
                params.extend(explicit_params);

                // Optional `const` / `noexcept` qualifiers after parameter list
                while self.pos < close
                    && self.peek() != TokenKind::LBrace as u16
                    && self.peek() != TokenKind::Semi as u16
                {
                    self.pos += 1;
                }

                if self.pos < close && self.peek() == TokenKind::LBrace as u16 {
                    let body_close = self.find_matching_brace(self.pos, close)?;
                    pending_methods.push((
                        member_name,
                        val_ty,
                        ret_is_ref,
                        params,
                        self.pos,
                        body_close + 1,
                        is_static,
                    ));
                    self.pos = body_close + 1;
                } else if self.pos < close && self.peek() == TokenKind::Semi as u16 {
                    self.pos += 1;
                }
            } else {
                // Field declaration (may have multiple comma-separated fields: `int64_t x, y;`)
                let mut cur_name = member_name;
                loop {
                    let align = elem_sz.clamp(1, 8);
                    offset = (offset + align - 1) & !(align - 1);
                    if align > max_align {
                        max_align = align;
                    }
                    fields.push(FieldInfo {
                        name: cur_name,
                        offset,
                        size: elem_sz,
                        val_ty: val_ty.clone(),
                    });
                    offset += elem_sz;

                    // Skip optional default initializer `= ...`
                    if self.pos < close && self.peek() == TokenKind::Assign as u16 {
                        self.pos += 1;
                        let mut pdepth = 0usize;
                        while self.pos < close {
                            let tk = self.peek();
                            if tk == TokenKind::LParen as u16 || tk == TokenKind::LBrace as u16 {
                                pdepth += 1;
                            } else if tk == TokenKind::RParen as u16
                                || tk == TokenKind::RBrace as u16
                            {
                                pdepth = pdepth.saturating_sub(1);
                            } else if (tk == TokenKind::Comma as u16 || tk == TokenKind::Semi as u16)
                                && pdepth == 0
                            {
                                break;
                            }
                            self.pos += 1;
                        }
                    }

                    if self.pos < close && self.peek() == TokenKind::Comma as u16 {
                        self.pos += 1;
                        // Skip optional `*` on subsequent declarator
                        while self.pos < close && self.peek() == TokenKind::Star as u16 {
                            self.pos += 1;
                        }
                        if self.pos < close && self.peek() == TokenKind::Ident as u16 {
                            cur_name = self.str_at(self.pos).to_string();
                            self.pos += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if self.pos < close && self.peek() == TokenKind::Semi as u16 {
                    self.pos += 1;
                }
            }
        }

        let total_size = if offset == 0 {
            1
        } else {
            (offset + max_align - 1) & !(max_align - 1)
        };
        let info = StructInfo {
            name: qual_name.clone(),
            fields,
            size: total_size,
        };
        ctx.structs.insert(qual_name.clone(), info);

        // Register all methods in `ctx.funcs` and `ctx.tasks`
        for (mname, ret_ty, ret_is_ref, params, body_start, body_end, is_static) in pending_methods {
            let full_name = format!("{}__{}", qual_name, mname);
            let idx = ctx.tasks.len();
            ctx.funcs.insert(
                full_name.clone(),
                FuncSig {
                    index: idx,
                    ret_ty: ret_ty.clone(),
                    ret_is_ref,
                    params: params.clone(),
                },
            );
            ctx.tasks.push(FuncTask {
                name: full_name,
                ret_ty,
                ret_is_ref,
                params,
                body_start,
                body_end,
                enclosing_struct: if is_static {
                    None
                } else {
                    Some(qual_name.clone())
                },
                enclosing_ns: ns_stack.to_vec(),
                type_subst: HashMap::new(),
            });
        }

        self.pos = close + 1;
        if self.pos < limit && self.peek() == TokenKind::Semi as u16 {
            self.pos += 1;
        }
        Ok(())
    }

    fn scan_template(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        extern_c: bool,
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        self.pos += 1; // consume `template`

        // Explicit instantiation: `template RetType fn<Arg1, ...>(...);`
        if self.pos < limit && self.peek() != TokenKind::Lt as u16 {
            let _ = self.parse_type_spec(limit, ns_stack, ctx);
            if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                let mut parts = vec![self.str_at(self.pos).to_string()];
                self.pos += 1;
                while self.pos + 1 < limit
                    && self.peek() == TokenKind::ColonColon as u16
                    && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
                {
                    self.pos += 1;
                    parts.push(self.str_at(self.pos).to_string());
                    self.pos += 1;
                }
                let flat_name = parts.join("__");
                if self.pos < limit && self.peek() == TokenKind::Lt as u16 {
                    self.pos += 1; // consume `<`
                    let mut args = Vec::new();
                    while self.pos < limit && self.peek() != TokenKind::Gt as u16 {
                        if let Some((vt, et, sz, _)) = self.parse_type_spec(limit, ns_stack, ctx) {
                            args.push((vt, et, sz));
                        } else {
                            break;
                        }
                        if self.pos < limit && self.peek() == TokenKind::Comma as u16 {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if self.pos < limit && self.peek() == TokenKind::Gt as u16 {
                        self.pos += 1;
                    }
                    if !args.is_empty() {
                        ctx.pending_insts.push(PendingInstantiation {
                            name: flat_name,
                            enclosing_ns: ns_stack.to_vec(),
                            args,
                        });
                    }
                }
            }
            self.skip_to_semi(limit);
            return Ok(());
        }

        // Template definition: `template<typename T, class U> Ret fn(Params) { ... }`
        self.pos += 1; // consume `<`
        let mut type_params = Vec::new();
        while self.pos < limit && self.peek() != TokenKind::Gt as u16 {
            let pk = self.peek();
            if pk == TokenKind::KwTypename as u16 || pk == TokenKind::KwClass as u16 {
                self.pos += 1;
                if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                    type_params.push(self.str_at(self.pos).to_string());
                    self.pos += 1;
                }
                // Skip optional default template arg `= DefaultType`
                if self.pos < limit && self.peek() == TokenKind::Assign as u16 {
                    self.pos += 1;
                    let mut adepth = 0usize;
                    while self.pos < limit {
                        let tk = self.peek();
                        if tk == TokenKind::Lt as u16 {
                            adepth += 1;
                        } else if tk == TokenKind::Gt as u16 {
                            if adepth == 0 {
                                break;
                            }
                            adepth -= 1;
                        } else if tk == TokenKind::Comma as u16 && adepth == 0 {
                            break;
                        }
                        self.pos += 1;
                    }
                }
            } else {
                self.pos += 1;
            }
            if self.pos < limit && self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
            }
        }
        if self.pos < limit && self.peek() == TokenKind::Gt as u16 {
            self.pos += 1;
        }

        if type_params.is_empty() {
            // `template<>` explicit specialization -> parse as concrete declaration
            return self.scan_decl(limit, ns_stack, extern_c, ctx);
        }

        let mut dummy_subst = HashMap::with_capacity(type_params.len());
        for tp in &type_params {
            dummy_subst.insert(tp.clone(), (ValType::I64, ElemType::I64, 8));
        }

        let ret_start = self.pos;
        if self
            .parse_type_spec_with_subst(limit, ns_stack, ctx, Some(&dummy_subst))
            .is_none()
        {
            self.skip_to_semi(limit);
            return Ok(());
        }
        let ret_end = self.pos;

        if self.pos >= limit || self.peek() != TokenKind::Ident as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }
        let short_name = self.str_at(self.pos).to_string();
        self.pos += 1;
        let qual_name = qualify_name(ns_stack, &short_name, extern_c);

        if self.pos >= limit || self.peek() != TokenKind::LParen as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }
        let params_start = self.pos;
        let _ = self.parse_param_list_with_subst(limit, ns_stack, ctx, Some(&dummy_subst))?;
        let params_end = self.pos;

        while self.pos < limit
            && self.peek() != TokenKind::LBrace as u16
            && self.peek() != TokenKind::Semi as u16
        {
            self.pos += 1;
        }

        if self.pos < limit && self.peek() == TokenKind::LBrace as u16 {
            let body_close = self.find_matching_brace(self.pos, limit)?;
            ctx.templates.insert(
                qual_name.clone(),
                TemplateFuncDef {
                    name: qual_name,
                    type_params,
                    ret_start,
                    ret_end,
                    params_start,
                    params_end,
                    body_start: self.pos,
                    body_end: body_close + 1,
                    enclosing_ns: ns_stack.to_vec(),
                },
            );
            self.pos = body_close + 1;
        } else if self.pos < limit && self.peek() == TokenKind::Semi as u16 {
            self.pos += 1;
        }
        Ok(())
    }

    fn instantiate_all_templates(&mut self, ctx: &mut SharedContext) -> Result<(), String> {
        if ctx.templates.is_empty() && ctx.pending_insts.is_empty() {
            return Ok(());
        }

        // 1. Process explicit instantiations (`template int64_t clamp_val<int64_t>(...);`)
        let pending = std::mem::take(&mut ctx.pending_insts);
        for p in pending {
            let tpl = ctx
                .resolve_template(&p.name, &p.enclosing_ns)
                .cloned()
                .ok_or_else(|| format!("explicit instantiation of unknown template '{}'", p.name))?;
            if tpl.type_params.len() != p.args.len() {
                return Err(format!(
                    "template '{}' expects {} type argument(s), got {}",
                    tpl.name,
                    tpl.type_params.len(),
                    p.args.len()
                ));
            }
            self.instantiate_template(ctx, &tpl, &p.args)?;
        }

        // 2. Discover call-site instantiations across all function bodies (worklist for nested calls)
        const MAX_TEMPLATE_INSTANTIATIONS: usize = 1024;
        let base_tasks = ctx.tasks.len();
        let mut task_idx = 0usize;
        while task_idx < ctx.tasks.len() {
            let body_start = ctx.tasks[task_idx].body_start;
            let body_end = ctx.tasks[task_idx].body_end;
            let enclosing_ns = ctx.tasks[task_idx].enclosing_ns.clone();
            let type_subst = ctx.tasks[task_idx].type_subst.clone();

            let mut i = body_start;
            while i < body_end {
                if self.kind_at(i) == TokenKind::Ident as u16 {
                    let mut j = i;
                    let mut parts = vec![self.str_at(j).to_string()];
                    j += 1;
                    while j + 1 < body_end
                        && self.kind_at(j) == TokenKind::ColonColon as u16
                        && self.kind_at(j + 1) == TokenKind::Ident as u16
                    {
                        j += 1;
                        parts.push(self.str_at(j).to_string());
                        j += 1;
                    }
                    if j < body_end && self.kind_at(j) == TokenKind::Lt as u16 {
                        let flat = parts.join("__");
                        if let Some(tpl) = ctx.resolve_template(&flat, &enclosing_ns).cloned() {
                            let saved = self.pos;
                            self.pos = j + 1;
                            let mut parsed_args = Vec::with_capacity(tpl.type_params.len());
                            let mut ok = true;
                            for ti in 0..tpl.type_params.len() {
                                if ti > 0 {
                                    if self.pos < body_end
                                        && self.peek() == TokenKind::Comma as u16
                                    {
                                        self.pos += 1;
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if let Some((vt, et, sz, _)) = self.parse_type_spec_with_subst(
                                    body_end,
                                    &enclosing_ns,
                                    ctx,
                                    Some(&type_subst),
                                ) {
                                    parsed_args.push((vt, et, sz));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            let matched = ok
                                && self.pos < body_end
                                && self.peek() == TokenKind::Gt as u16
                                && {
                                    self.pos += 1;
                                    self.pos < body_end && self.peek() == TokenKind::LParen as u16
                                };
                            let after_gt = self.pos;
                            self.pos = saved;
                            if matched {
                                if ctx.tasks.len() >= base_tasks + MAX_TEMPLATE_INSTANTIATIONS {
                                    return Err(format!(
                                        "template instantiation limit ({}) exceeded",
                                        MAX_TEMPLATE_INSTANTIATIONS
                                    ));
                                }
                                self.instantiate_template(ctx, &tpl, &parsed_args)?;
                                i = after_gt;
                                continue;
                            }
                        }
                    }
                    i = j;
                    continue;
                }
                i += 1;
            }
            task_idx += 1;
        }

        Ok(())
    }

    fn instantiate_template(
        &mut self,
        ctx: &mut SharedContext,
        tpl: &TemplateFuncDef,
        args: &[(ValType, ElemType, i64)],
    ) -> Result<(), String> {
        let suffixes: Vec<String> = args
            .iter()
            .map(|(vt, et, _)| type_arg_suffix(vt, et))
            .collect();
        let mono_name = format!("{}__{}", tpl.name, suffixes.join("__"));
        if ctx.funcs.contains_key(&mono_name) {
            return Ok(());
        }

        let mut type_subst = HashMap::with_capacity(tpl.type_params.len());
        for (tp, arg) in tpl.type_params.iter().zip(args.iter()) {
            type_subst.insert(tp.clone(), arg.clone());
        }

        let saved = self.pos;
        self.pos = tpl.ret_start;
        let (ret_ty, _, _, ret_is_ref) = self
            .parse_type_spec_with_subst(tpl.ret_end, &tpl.enclosing_ns, ctx, Some(&type_subst))
            .ok_or_else(|| {
                format!(
                    "failed to instantiate return type for template '{}'",
                    mono_name
                )
            })?;
        self.pos = tpl.params_start;
        let params = self.parse_param_list_with_subst(
            tpl.params_end,
            &tpl.enclosing_ns,
            ctx,
            Some(&type_subst),
        )?;
        self.pos = saved;

        let idx = ctx.tasks.len();
        ctx.funcs.insert(
            mono_name.clone(),
            FuncSig {
                index: idx,
                ret_ty: ret_ty.clone(),
                ret_is_ref,
                params: params.clone(),
            },
        );
        ctx.tasks.push(FuncTask {
            name: mono_name,
            ret_ty,
            ret_is_ref,
            params,
            body_start: tpl.body_start,
            body_end: tpl.body_end,
            enclosing_struct: None,
            enclosing_ns: tpl.enclosing_ns.clone(),
            type_subst,
        });
        Ok(())
    }

    fn scan_decl(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        extern_c: bool,
        ctx: &mut SharedContext,
    ) -> Result<(), String> {
        let start = self.pos;

        // Parse return/var type (including qualifiers)
        let Some((ty, _elem, _sz, ret_is_ref)) = self.parse_type_spec(limit, ns_stack, ctx) else {
            self.pos = start + 1;
            self.skip_to_semi(limit);
            return Ok(());
        };

        if self.pos >= limit || self.peek() != TokenKind::Ident as u16 {
            self.skip_to_semi(limit);
            return Ok(());
        }

        // Handle out-of-line method names `StructName::method` or simple `name`
        let first_ident = self.str_at(self.pos).to_string();
        self.pos += 1;
        let mut out_of_line_struct: Option<String> = None;
        let decl_name = if self.pos < limit && self.peek() == TokenKind::ColonColon as u16 {
            self.pos += 1;
            if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                let m = self.str_at(self.pos).to_string();
                self.pos += 1;
                let st_q = ctx
                    .resolve_struct(&first_ident, ns_stack)
                    .map(|s| s.name.clone())
                    .unwrap_or_else(|| qualify_name(ns_stack, &first_ident, extern_c));
                out_of_line_struct = Some(st_q.clone());
                format!("{}__{}", st_q, m)
            } else {
                qualify_name(ns_stack, &first_ident, extern_c)
            }
        } else {
            qualify_name(ns_stack, &first_ident, extern_c)
        };

        if self.pos < limit && self.peek() == TokenKind::LParen as u16 {
            // Function declaration or definition
            let mut params = Vec::new();
            if let Some(ref st_name) = out_of_line_struct {
                params.push(ParamSpec {
                    name: "this".to_string(),
                    ty: ValType::Ptr(Box::new(ElemType::Struct(st_name.clone()))),
                    is_ref: false,
                });
            }
            let explicit = self.parse_param_list(limit, ns_stack, ctx)?;
            params.extend(explicit);

            // Skip optional trailing `const` / `noexcept`
            while self.pos < limit
                && self.peek() != TokenKind::LBrace as u16
                && self.peek() != TokenKind::Semi as u16
            {
                self.pos += 1;
            }

            if self.pos < limit && self.peek() == TokenKind::LBrace as u16 {
                let body_close = self.find_matching_brace(self.pos, limit)?;
                let idx = ctx.tasks.len();
                ctx.funcs.insert(
                    decl_name.clone(),
                    FuncSig {
                        index: idx,
                        ret_ty: ty.clone(),
                        ret_is_ref,
                        params: params.clone(),
                    },
                );
                ctx.tasks.push(FuncTask {
                    name: decl_name,
                    ret_ty: ty,
                    ret_is_ref,
                    params,
                    body_start: self.pos,
                    body_end: body_close + 1,
                    enclosing_struct: out_of_line_struct,
                    enclosing_ns: ns_stack.to_vec(),
                    type_subst: HashMap::new(),
                });
                self.pos = body_close + 1;
            } else if self.pos < limit && self.peek() == TokenKind::Semi as u16 {
                // Forward declaration — skip (actual definition will register its index)
                self.pos += 1;
            }
        } else if self.pos < limit && self.peek() == TokenKind::Assign as u16 {
            // Global `constexpr`/`const` scalar variable
            self.pos += 1;
            if let Some(cv) = self.eval_simple_const(limit, ctx, ns_stack) {
                ctx.global_consts.insert(decl_name, cv);
            }
            self.skip_to_semi(limit);
        } else {
            self.skip_to_semi(limit);
        }

        Ok(())
    }

    fn eval_simple_const(
        &mut self,
        limit: usize,
        ctx: &SharedContext,
        ns_stack: &[String],
    ) -> Option<ConstVal> {
        let mut neg = false;
        if self.pos < limit && self.peek() == TokenKind::Minus as u16 {
            neg = true;
            self.pos += 1;
        }
        if self.pos >= limit {
            return None;
        }
        let k = self.peek();
        if k == TokenKind::IntLit as u16 {
            let v = parse_int_literal(self.slice_at(self.pos));
            self.pos += 1;
            Some(ConstVal::I64(if neg { v.wrapping_neg() } else { v }))
        } else if k == TokenKind::FloatLit as u16 {
            let v = parse_float_literal(self.slice_at(self.pos));
            self.pos += 1;
            Some(ConstVal::F64(if neg { -v } else { v }))
        } else if k == TokenKind::KwTrue as u16 {
            self.pos += 1;
            Some(ConstVal::I64(1))
        } else if k == TokenKind::KwFalse as u16 {
            self.pos += 1;
            Some(ConstVal::I64(0))
        } else if k == TokenKind::Ident as u16 {
            let mut parts = vec![self.str_at(self.pos).to_string()];
            self.pos += 1;
            while self.pos + 1 < limit
                && self.peek() == TokenKind::ColonColon as u16
                && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
            {
                self.pos += 1;
                parts.push(self.str_at(self.pos).to_string());
                self.pos += 1;
            }
            let flat = parts.join("__");
            ctx.resolve_const(&flat, ns_stack).map(|cv| match cv {
                ConstVal::I64(v) => ConstVal::I64(if neg { v.wrapping_neg() } else { v }),
                ConstVal::F64(v) => ConstVal::F64(if neg { -v } else { v }),
            })
        } else {
            None
        }
    }

    /// Parse a C++ type specifier including qualifiers, pointers `*`, and references `&`.
    /// Returns `(ValType, ElemType, storage_size_bytes, is_ref)`.
    fn parse_type_spec(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &SharedContext,
    ) -> Option<(ValType, ElemType, i64, bool)> {
        self.parse_type_spec_with_subst(limit, ns_stack, ctx, None)
    }

    fn parse_type_spec_with_subst(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &SharedContext,
        type_subst: Option<&HashMap<String, (ValType, ElemType, i64)>>,
    ) -> Option<(ValType, ElemType, i64, bool)> {
        let save = self.pos;

        // Leading qualifiers
        while self.pos < limit {
            let k = self.peek();
            if matches!(
                k,
                x if x == TokenKind::KwStatic as u16
                    || x == TokenKind::KwInline as u16
                    || x == TokenKind::KwConstexpr as u16
                    || x == TokenKind::KwConst as u16
                    || x == TokenKind::KwExtern as u16
            ) {
                self.pos += 1;
            } else {
                break;
            }
        }

        if self.pos >= limit {
            self.pos = save;
            return None;
        }

        // Optional `struct` / `class` / `enum` elaborated type specifier
        if self.peek() == TokenKind::KwStruct as u16
            || self.peek() == TokenKind::KwClass as u16
            || (self.peek() == TokenKind::Ident as u16 && self.str_at(self.pos) == "enum")
        {
            self.pos += 1;
        }

        // Base type
        let (mut val_ty, mut elem_ty, mut size) = match self.peek() {
            x if x == TokenKind::KwVoid as u16 => {
                self.pos += 1;
                (ValType::Void, ElemType::I64, 8)
            }
            x if x == TokenKind::KwAuto as u16 => {
                self.pos += 1;
                (ValType::I64, ElemType::I64, 8)
            }
            x if x == TokenKind::KwBool as u16
                || x == TokenKind::KwChar as u16
                || x == TokenKind::KwUint8 as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::U8, 1)
            }
            x if x == TokenKind::KwShort as u16 => {
                self.pos += 1;
                if self.pos < limit && self.peek() == TokenKind::KwInt as u16 {
                    self.pos += 1;
                }
                (ValType::I64, ElemType::I32, 4)
            }
            x if x == TokenKind::KwInt as u16
                || x == TokenKind::KwInt32 as u16
                || x == TokenKind::KwUint32 as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::I32, 4)
            }
            x if x == TokenKind::KwInt64 as u16
                || x == TokenKind::KwUint64 as u16
                || x == TokenKind::KwSizeT as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::I64, 8)
            }
            x if x == TokenKind::KwLong as u16 => {
                self.pos += 1;
                while self.pos < limit
                    && (self.peek() == TokenKind::KwLong as u16
                        || self.peek() == TokenKind::KwInt as u16)
                {
                    self.pos += 1;
                }
                (ValType::I64, ElemType::I64, 8)
            }
            x if x == TokenKind::KwUnsigned as u16 || x == TokenKind::KwSigned as u16 => {
                self.pos += 1;
                let mut sz = 4i64;
                let mut et = ElemType::I32;
                let mut saw_sub = false;
                while self.pos < limit {
                    let nk = self.peek();
                    if nk == TokenKind::KwChar as u16 {
                        self.pos += 1;
                        sz = 1;
                        et = ElemType::U8;
                        saw_sub = true;
                        break;
                    } else if nk == TokenKind::KwShort as u16 {
                        self.pos += 1;
                        sz = 4;
                        et = ElemType::I32;
                        saw_sub = true;
                    } else if nk == TokenKind::KwLong as u16 {
                        self.pos += 1;
                        sz = 8;
                        et = ElemType::I64;
                        saw_sub = true;
                    } else if nk == TokenKind::KwInt as u16 {
                        self.pos += 1;
                        saw_sub = true;
                    } else {
                        break;
                    }
                }
                if !saw_sub {
                    sz = 4;
                    et = ElemType::I32;
                }
                (ValType::I64, et, sz)
            }
            x if x == TokenKind::KwDouble as u16 || x == TokenKind::KwFloat as u16 => {
                self.pos += 1;
                (ValType::F64, ElemType::F64, 8)
            }
            x if x == TokenKind::Ident as u16 => {
                // Qualified type name `ns::Type` or `Type` or `std::int64_t`
                let mut parts = vec![self.str_at(self.pos).to_string()];
                self.pos += 1;
                while self.pos + 1 < limit
                    && self.peek() == TokenKind::ColonColon as u16
                    && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
                {
                    self.pos += 1;
                    parts.push(self.str_at(self.pos).to_string());
                    self.pos += 1;
                }
                let last = parts.last().unwrap().as_str();
                if parts.len() == 2 && parts[0] == "std" {
                    match last {
                        "int64_t" | "uint64_t" | "size_t" | "ptrdiff_t" => {
                            (ValType::I64, ElemType::I64, 8)
                        }
                        "int32_t" | "uint32_t" => (ValType::I64, ElemType::I32, 4),
                        "uint8_t" | "int8_t" => (ValType::I64, ElemType::U8, 1),
                        _ => {
                            self.pos = save;
                            return None;
                        }
                    }
                } else {
                    let flat = parts.join("__");
                    if parts.len() == 1 {
                        if let Some((st_ty, st_el, st_sz)) =
                            type_subst.and_then(|m| m.get(parts[0].as_str()))
                        {
                            (st_ty.clone(), st_el.clone(), *st_sz)
                        } else if let Some(st) = ctx.resolve_struct(&flat, ns_stack) {
                            let sname = st.name.clone();
                            let ssz = st.size.max(8);
                            (ValType::Struct(sname.clone()), ElemType::Struct(sname), ssz)
                        } else if let Some((at, ae, asz)) = ctx.type_aliases.get(&flat) {
                            (at.clone(), ae.clone(), *asz)
                        } else if last == "int8_t" {
                            (ValType::I64, ElemType::U8, 1)
                        } else if last == "int16_t" || last == "uint16_t" {
                            (ValType::I64, ElemType::I32, 4)
                        } else if last == "ptrdiff_t" || last == "ssize_t" || last == "intptr_t" || last == "uintptr_t" {
                            (ValType::I64, ElemType::I64, 8)
                        } else {
                            self.pos = save;
                            return None;
                        }
                    } else if let Some(st) = ctx.resolve_struct(&flat, ns_stack) {
                        let sname = st.name.clone();
                        let ssz = st.size.max(8);
                        (ValType::Struct(sname.clone()), ElemType::Struct(sname), ssz)
                    } else if let Some((at, ae, asz)) = ctx.type_aliases.get(&flat) {
                        (at.clone(), ae.clone(), *asz)
                    } else {
                        self.pos = save;
                        return None;
                    }
                }
            }
            _ => {
                self.pos = save;
                return None;
            }
        };

        // Trailing `const`, pointers `*`, references `&`
        let mut is_ref = false;
        while self.pos < limit {
            let k = self.peek();
            if k == TokenKind::KwConst as u16 {
                self.pos += 1;
            } else if k == TokenKind::Star as u16 {
                self.pos += 1;
                val_ty = ValType::Ptr(Box::new(elem_ty.clone()));
                elem_ty = ElemType::I64;
                size = 8;
            } else if k == TokenKind::Amp as u16 {
                self.pos += 1;
                is_ref = true;
                val_ty = ValType::Ptr(Box::new(elem_ty.clone()));
                elem_ty = ElemType::I64;
                size = 8;
            } else {
                break;
            }
        }

        Some((val_ty, elem_ty, size, is_ref))
    }

    fn parse_param_list(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &SharedContext,
    ) -> Result<Vec<ParamSpec>, String> {
        self.parse_param_list_with_subst(limit, ns_stack, ctx, None)
    }

    fn parse_param_list_with_subst(
        &mut self,
        limit: usize,
        ns_stack: &[String],
        ctx: &SharedContext,
        type_subst: Option<&HashMap<String, (ValType, ElemType, i64)>>,
    ) -> Result<Vec<ParamSpec>, String> {
        if self.pos >= limit || self.peek() != TokenKind::LParen as u16 {
            return Err("expected '(' for parameter list".to_string());
        }
        self.pos += 1;
        let mut params = Vec::new();

        // Empty `()` or `(void)`
        if self.pos < limit && self.peek() == TokenKind::RParen as u16 {
            self.pos += 1;
            return Ok(params);
        }
        if self.pos + 1 < limit
            && self.peek() == TokenKind::KwVoid as u16
            && self.kind_at(self.pos + 1) == TokenKind::RParen as u16
        {
            self.pos += 2;
            return Ok(params);
        }

        while self.pos < limit && self.peek() != TokenKind::RParen as u16 {
            let Some((ty, _elem, _sz, is_ref)) =
                self.parse_type_spec_with_subst(limit, ns_stack, ctx, type_subst)
            else {
                return Err(format!(
                    "expected parameter type at token {} ('{}')",
                    self.pos,
                    self.str_at(self.pos)
                ));
            };
            let name = if self.pos < limit && self.peek() == TokenKind::Ident as u16 {
                let s = self.str_at(self.pos).to_string();
                self.pos += 1;
                s
            } else {
                format!("__anon_param_{}", params.len())
            };
            // Skip array parameter syntax `int64_t arr[]`
            let mut final_ty = ty;
            if self.pos < limit && self.peek() == TokenKind::LBracket as u16 {
                while self.pos < limit && self.peek() != TokenKind::RBracket as u16 {
                    self.pos += 1;
                }
                if self.pos < limit {
                    self.pos += 1;
                }
                if !matches!(final_ty, ValType::Ptr(_)) {
                    final_ty = ValType::Ptr(Box::new(final_ty.as_elem_type()));
                }
            }
            // Skip optional default parameter value `= ...`
            if self.pos < limit && self.peek() == TokenKind::Assign as u16 {
                self.pos += 1;
                let mut depth = 0usize;
                while self.pos < limit {
                    let tk = self.peek();
                    if tk == TokenKind::LParen as u16 {
                        depth += 1;
                    } else if tk == TokenKind::RParen as u16 {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    } else if tk == TokenKind::Comma as u16 && depth == 0 {
                        break;
                    }
                    self.pos += 1;
                }
            }
            params.push(ParamSpec {
                name,
                ty: final_ty,
                is_ref,
            });
            if self.pos < limit && self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos < limit && self.peek() == TokenKind::RParen as u16 {
            self.pos += 1;
        }
        Ok(params)
    }
}

fn qualify_name(ns_stack: &[String], name: &str, extern_c: bool) -> String {
    if extern_c || ns_stack.is_empty() {
        name.to_string()
    } else {
        let mut s = ns_stack.join("__");
        s.push_str("__");
        s.push_str(name);
        s
    }
}

fn type_arg_suffix(val_ty: &ValType, elem_ty: &ElemType) -> String {
    match val_ty {
        ValType::Void => "void".to_string(),
        ValType::F64 => "f64".to_string(),
        ValType::Struct(name) => name.clone(),
        ValType::Ptr(inner) => match &**inner {
            ElemType::I64 => "ptr_i64".to_string(),
            ElemType::F64 => "ptr_f64".to_string(),
            ElemType::I32 => "ptr_i32".to_string(),
            ElemType::U8 => "ptr_u8".to_string(),
            ElemType::Struct(name) => format!("ptr_{}", name),
        },
        ValType::I64 => match elem_ty {
            ElemType::I32 => "i32".to_string(),
            ElemType::U8 => "u8".to_string(),
            _ => "i64".to_string(),
        },
    }
}

/// Mangle a C++ function signature following the Itanium C++ ABI specification.
///
/// Examples:
/// - `mangle_itanium(&["math"], Some("Vec2"), "dot", &["int64_t", "int64_t"])`
///   -> `"_ZN4math4Vec23dotEll"`
/// - `mangle_itanium(&[], None, "add", &["int64_t", "int64_t"])`
///   -> `"_Z3addll"`
/// - `mangle_itanium(&[], None, "noop", &[])`
///   -> `"_Z4noopv"`
pub fn mangle_itanium(
    namespaces: &[&str],
    class_name: Option<&str>,
    fn_name: &str,
    param_tys: &[&str],
) -> String {
    let mut out = String::from("_Z");

    let mut qualifiers: Vec<&str> = Vec::new();
    for ns in namespaces {
        for seg in ns.split("::") {
            let trimmed = seg.trim();
            if !trimmed.is_empty() {
                qualifiers.push(trimmed);
            }
        }
    }
    if let Some(cls) = class_name {
        for seg in cls.split("::") {
            let trimmed = seg.trim();
            if !trimmed.is_empty() {
                qualifiers.push(trimmed);
            }
        }
    }

    if qualifiers.is_empty() {
        out.push_str(&format!("{}{}", fn_name.len(), fn_name));
    } else {
        out.push('N');
        for q in qualifiers {
            out.push_str(&format!("{}{}", q.len(), q));
        }
        out.push_str(&format!("{}{}", fn_name.len(), fn_name));
        out.push('E');
    }

    if param_tys.is_empty() {
        out.push('v');
    } else {
        for ty in param_tys {
            encode_itanium_type(ty, false, &mut out);
        }
    }

    out
}

fn encode_itanium_type(raw: &str, preserve_const: bool, out: &mut String) {
    let mut s = raw.trim();

    // Strip trailing/leading qualifiers depending on whether we are under `*` / `&`
    if let Some(base) = s.strip_suffix("&&") {
        out.push('O');
        encode_itanium_type(base, true, out);
        return;
    }
    if let Some(base) = s.strip_suffix('&') {
        out.push('R');
        encode_itanium_type(base, true, out);
        return;
    }
    if let Some(base) = s.strip_suffix('*') {
        // Handle `int64_t * const` (top-level const on pointer itself)
        out.push('P');
        encode_itanium_type(base, true, out);
        return;
    }
    if let Some(before) = s.strip_suffix("const") {
        let b = before.trim_end();
        if before.len() != b.len() || b.ends_with('*') || b.ends_with('&') {
            if b.ends_with('*') || b.ends_with('&') {
                if preserve_const {
                    out.push('K');
                }
                encode_itanium_type(b, true, out);
                return;
            }
            if preserve_const {
                out.push('K');
            }
            encode_itanium_type(b, false, out);
            return;
        }
    }
    if let Some(after) = s.strip_prefix("const") {
        if after.starts_with(char::is_whitespace) {
            if preserve_const {
                out.push('K');
            }
            encode_itanium_type(after, false, out);
            return;
        }
    }

    // Strip optional elaborated `struct ` / `class ` prefix
    if let Some(after) = s.strip_prefix("struct").filter(|a| a.starts_with(char::is_whitespace)) {
        s = after.trim();
    } else if let Some(after) = s.strip_prefix("class").filter(|a| a.starts_with(char::is_whitespace)) {
        s = after.trim();
    }

    // Normalize internal whitespace for multi-word built-in types (e.g. `unsigned  long`)
    let norm: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let builtin = match norm.as_str() {
        "void" => Some("v"),
        "bool" => Some("b"),
        "char" => Some("c"),
        "signed char" | "int8_t" | "std::int8_t" => Some("a"),
        "unsigned char" | "uint8_t" | "std::uint8_t" => Some("h"),
        "short" | "short int" | "signed short" | "signed short int" | "int16_t" | "std::int16_t" => {
            Some("s")
        }
        "unsigned short" | "unsigned short int" | "uint16_t" | "std::uint16_t" => Some("t"),
        "int" | "signed" | "signed int" | "int32_t" | "std::int32_t" => Some("i"),
        "unsigned" | "unsigned int" | "uint32_t" | "std::uint32_t" => Some("j"),
        "long"
        | "long int"
        | "signed long"
        | "signed long int"
        | "int64_t"
        | "std::int64_t"
        | "ptrdiff_t"
        | "ssize_t"
        | "intptr_t" => Some("l"),
        "unsigned long"
        | "unsigned long int"
        | "uint64_t"
        | "std::uint64_t"
        | "size_t"
        | "std::size_t"
        | "uintptr_t" => Some("m"),
        "long long" | "long long int" | "signed long long" | "signed long long int" => Some("x"),
        "unsigned long long" | "unsigned long long int" => Some("y"),
        "float" => Some("f"),
        "double" => Some("d"),
        "long double" => Some("e"),
        _ => None,
    };

    if let Some(code) = builtin {
        out.push_str(code);
        return;
    }

    // User-defined type (possibly namespace-qualified `a::b::Vec2`)
    let segs: Vec<&str> = norm
        .split("::")
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .collect();
    if segs.len() > 1 {
        out.push('N');
        for seg in segs {
            out.push_str(&format!("{}{}", seg.len(), seg));
        }
        out.push('E');
    } else if let Some(&seg) = segs.first() {
        out.push_str(&format!("{}{}", seg.len(), seg));
    }
}

/// Preprocess (if needed), lex with the 9-state Blelloch DFA, and parse C++ source into `IrModule`.
pub fn parse_cpp_to_ir(src: &[u8]) -> Result<IrModule, String> {
    if src.contains(&b'#') {
        if let Ok(s) = std::str::from_utf8(src) {
            let pre = gpucxx_preproc::preprocess_str(s, None)?;
            let bytes = pre.as_bytes();
            let states = dfa_monoid_scan_states(bytes);
            let toks = tokens_from_states(bytes, &states);
            let mut parser = Parser::new(bytes, &toks);
            return parser.parse_module();
        }
    }
    let states = dfa_monoid_scan_states(src);
    let toks = tokens_from_states(src, &states);
    let mut parser = Parser::new(src, &toks);
    parser.parse_module()
}

// ============================================================================
// Pass 2: Parallel / Sequential Function Body Lowering
// ============================================================================

fn compile_all_functions(
    src: &[u8],
    toks: &[Token],
    ctx: &SharedContext,
) -> Result<Vec<(IrFuncHeader, Vec<IrInst>)>, String> {
    let n_funcs = ctx.tasks.len();
    if n_funcs == 0 {
        return Ok(Vec::new());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);

    if n_funcs < PARALLEL_FUNC_THRESHOLD || n_threads <= 1 {
        let mut results = Vec::with_capacity(n_funcs);
        for task in &ctx.tasks {
            let mut builder = FuncBuilder::new(src, toks, ctx, task);
            results.push(builder.compile()?);
        }
        return Ok(results);
    }

    let chunk_size = (n_funcs + n_threads - 1) / n_threads;
    let num_chunks = (n_funcs + chunk_size - 1) / chunk_size;
    let mut chunk_results: Vec<Result<Vec<(IrFuncHeader, Vec<IrInst>)>, String>> =
        (0..num_chunks).map(|_| Ok(Vec::new())).collect();

    std::thread::scope(|s| {
        for (ci, slot) in chunk_results.iter_mut().enumerate() {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(n_funcs);
            let tasks_slice = &ctx.tasks[start..end];
            s.spawn(move || {
                let mut local = Vec::with_capacity(tasks_slice.len());
                for task in tasks_slice {
                    let mut builder = FuncBuilder::new(src, toks, ctx, task);
                    match builder.compile() {
                        Ok(res) => local.push(res),
                        Err(e) => {
                            *slot = Err(e);
                            return;
                        }
                    }
                }
                *slot = Ok(local);
            });
        }
    });

    let mut all = Vec::with_capacity(n_funcs);
    for cr in chunk_results {
        all.extend(cr?);
    }
    Ok(all)
}

#[derive(Debug, Clone)]
struct VarInfo {
    reg: u16,
    ty: ValType,
    is_ref: bool,
    /// Optional SROA field registers for local value-type structs (`Point p; p.x = 1;`).
    sroa_fields: Option<HashMap<String, (u16, ValType)>>,
}

#[derive(Debug, Clone)]
enum LValue {
    /// Local variable or parameter register.
    Var { reg: u16, ty: ValType },
    /// Scaled 64-bit element: `*(base + idx * 8)` (used for `int64_t*`/`double*` and aligned 8B struct fields).
    Mem64 { base: u16, idx: u16, ty: ValType },
    /// Unscaled 32-bit byte address: `*(uint32_t*)addr`.
    Mem32 { addr: u16 },
    /// Unscaled 8-bit byte address: `*(uint8_t*)addr`.
    Mem8 { addr: u16 },
}

#[derive(Debug, Clone)]
struct ExprVal {
    reg: u16,
    ty: ValType,
    lvalue: Option<LValue>,
}

struct FuncBuilder<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    ctx: &'a SharedContext,
    task: &'a FuncTask,
    pos: usize,
    end: usize,
    insts: Vec<IrInst>,
    next_reg: u16,
    next_label: i64,
    next_stack_offset: i64,
    scopes: Vec<HashMap<String, VarInfo>>,
    break_labels: Vec<i64>,
    continue_labels: Vec<i64>,
}

impl<'a> FuncBuilder<'a> {
    fn new(
        src: &'a [u8],
        toks: &'a [Token],
        ctx: &'a SharedContext,
        task: &'a FuncTask,
    ) -> Self {
        Self {
            src,
            toks,
            ctx,
            task,
            pos: task.body_start,
            end: task.body_end,
            insts: Vec::with_capacity(64),
            next_reg: 0,
            next_label: 0,
            next_stack_offset: 0,
            scopes: vec![HashMap::new()],
            break_labels: Vec::new(),
            continue_labels: Vec::new(),
        }
    }

    #[inline]
    fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg += 1;
        r
    }

    #[inline]
    fn alloc_label(&mut self) -> i64 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    #[inline]
    fn emit(&mut self, inst: IrInst) {
        self.insts.push(inst);
    }

    #[inline]
    fn emit_const_i64(&mut self, val: i64) -> u16 {
        let r = self.alloc_reg();
        self.emit(IrInst::new(IrOp::ConstI64, r, 0, 0, val));
        r
    }

    #[inline]
    fn emit_const_f64(&mut self, val: f64) -> u16 {
        let r = self.alloc_reg();
        self.emit(IrInst::new(IrOp::ConstI64, r, 0, 0, val.to_bits() as i64));
        r
    }

    #[inline]
    fn kind_at(&self, idx: usize) -> u16 {
        if idx < self.end {
            self.toks[idx].kind
        } else {
            TokenKind::Eof as u16
        }
    }

    #[inline]
    fn peek(&self) -> u16 {
        self.kind_at(self.pos)
    }

    #[inline]
    fn slice_at(&self, idx: usize) -> &'a [u8] {
        if idx < self.end {
            self.toks[idx].slice(self.src)
        } else {
            b""
        }
    }

    #[inline]
    fn str_at(&self, idx: usize) -> &'a str {
        std::str::from_utf8(self.slice_at(idx)).unwrap_or("")
    }

    fn expect(&mut self, kind: TokenKind) -> Result<(), String> {
        if self.peek() == kind as u16 {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "in '{}': expected {:?}, got '{}' (token {})",
                self.task.name,
                kind,
                self.str_at(self.pos),
                self.pos
            ))
        }
    }

    fn lookup_var(&self, name: &str) -> Option<VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn define_var(&mut self, name: String, info: VarInfo) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, info);
        }
    }

    fn compile(&mut self) -> Result<(IrFuncHeader, Vec<IrInst>), String> {
        // Emit Param instructions for all parameters (including implicit `this` at index 0)
        for (i, p) in self.task.params.iter().enumerate() {
            let reg = self.alloc_reg();
            self.emit(IrInst::new(IrOp::Param, reg, 0, 0, i as i64));
            self.define_var(
                p.name.clone(),
                VarInfo {
                    reg,
                    ty: p.ty.clone(),
                    is_ref: p.is_ref,
                    sroa_fields: None,
                },
            );
        }

        // Parse function body `{ ... }`
        self.parse_block(false)?;

        // Ensure function ends with a `Ret`
        let needs_ret = self
            .insts
            .last()
            .map_or(true, |ins| ins.op != IrOp::Ret as u16);
        if needs_ret {
            let z = self.emit_const_i64(0);
            self.emit(IrInst::new(IrOp::Ret, 0, z, 0, 0));
        }

        let hdr = IrFuncHeader {
            inst_offset: 0,
            inst_count: self.insts.len() as u32,
            reg_count: self.next_reg as u32,
            param_count: self.task.params.len() as u32,
        };
        Ok((hdr, std::mem::take(&mut self.insts)))
    }

    fn parse_block(&mut self, push_scope: bool) -> Result<(), String> {
        self.expect(TokenKind::LBrace)?;
        if push_scope {
            self.scopes.push(HashMap::new());
        }
        while self.pos < self.end && self.peek() != TokenKind::RBrace as u16 {
            self.parse_stmt()?;
        }
        if push_scope {
            self.scopes.pop();
        }
        self.expect(TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<(), String> {
        let k = self.peek();
        if k == TokenKind::Semi as u16 {
            self.pos += 1;
            return Ok(());
        }
        if k == TokenKind::LBrace as u16 {
            return self.parse_block(true);
        }
        if k == TokenKind::KwReturn as u16 {
            self.pos += 1;
            if self.peek() == TokenKind::Semi as u16 {
                self.pos += 1;
                let z = self.emit_const_i64(0);
                self.emit(IrInst::new(IrOp::Ret, 0, z, 0, 0));
            } else {
                let val = self.parse_expr()?;
                self.expect(TokenKind::Semi)?;
                let ret_reg = if self.task.ret_is_ref && !matches!(val.ty, ValType::Ptr(_)) {
                    self.lvalue_addr_reg(&val)
                } else {
                    self.convert_reg(val.reg, &val.ty, &self.task.ret_ty)
                };
                self.emit(IrInst::new(IrOp::Ret, 0, ret_reg, 0, 0));
            }
            return Ok(());
        }
        if k == TokenKind::KwIf as u16 {
            return self.parse_if();
        }
        if k == TokenKind::KwWhile as u16 {
            return self.parse_while();
        }
        if k == TokenKind::KwFor as u16 {
            return self.parse_for();
        }
        if k == TokenKind::KwDo as u16 {
            return self.parse_do_while();
        }
        if k == TokenKind::KwSwitch as u16 {
            return self.parse_switch();
        }
        if k == TokenKind::KwBreak as u16 {
            self.pos += 1;
            self.expect(TokenKind::Semi)?;
            let lbl = *self
                .break_labels
                .last()
                .ok_or_else(|| format!("in '{}': 'break' outside loop/switch", self.task.name))?;
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, lbl));
            return Ok(());
        }
        if k == TokenKind::KwContinue as u16 {
            self.pos += 1;
            self.expect(TokenKind::Semi)?;
            let lbl = *self
                .continue_labels
                .last()
                .ok_or_else(|| format!("in '{}': 'continue' outside loop", self.task.name))?;
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, lbl));
            return Ok(());
        }

        // Variable declaration vs expression statement
        if self.looks_like_var_decl() {
            self.parse_var_decl(true)?;
            return Ok(());
        }

        let _ = self.parse_comma_expr()?;
        self.expect(TokenKind::Semi)?;
        Ok(())
    }

    fn parse_if(&mut self) -> Result<(), String> {
        self.expect(TokenKind::KwIf)?;
        self.expect(TokenKind::LParen)?;
        let cond = self.parse_comma_expr()?;
        let cond_reg = self.to_cond_i64(cond.reg, &cond.ty);
        self.expect(TokenKind::RParen)?;

        let else_lbl = self.alloc_label();
        self.emit(IrInst::new(IrOp::BrIfZero, 0, cond_reg, 0, else_lbl));

        self.parse_stmt()?;

        if self.peek() == TokenKind::KwElse as u16 {
            self.pos += 1;
            let end_lbl = self.alloc_label();
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, end_lbl));
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, else_lbl));
            self.parse_stmt()?;
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));
        } else {
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, else_lbl));
        }
        Ok(())
    }

    fn parse_while(&mut self) -> Result<(), String> {
        self.expect(TokenKind::KwWhile)?;
        let cond_lbl = self.alloc_label();
        let end_lbl = self.alloc_label();

        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, cond_lbl));
        self.expect(TokenKind::LParen)?;
        let cond = self.parse_comma_expr()?;
        let cond_reg = self.to_cond_i64(cond.reg, &cond.ty);
        self.expect(TokenKind::RParen)?;

        self.emit(IrInst::new(IrOp::BrIfZero, 0, cond_reg, 0, end_lbl));

        self.break_labels.push(end_lbl);
        self.continue_labels.push(cond_lbl);
        self.parse_stmt()?;
        self.continue_labels.pop();
        self.break_labels.pop();

        self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, cond_lbl));
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));
        Ok(())
    }

    fn parse_do_while(&mut self) -> Result<(), String> {
        self.expect(TokenKind::KwDo)?;
        let body_lbl = self.alloc_label();
        let cond_lbl = self.alloc_label();
        let end_lbl = self.alloc_label();

        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, body_lbl));

        self.break_labels.push(end_lbl);
        self.continue_labels.push(cond_lbl);
        self.parse_stmt()?;
        self.continue_labels.pop();
        self.break_labels.pop();

        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, cond_lbl));
        self.expect(TokenKind::KwWhile)?;
        self.expect(TokenKind::LParen)?;
        let cond = self.parse_comma_expr()?;
        let cond_reg = self.to_cond_i64(cond.reg, &cond.ty);
        self.expect(TokenKind::RParen)?;
        self.expect(TokenKind::Semi)?;

        self.emit(IrInst::new(IrOp::BrIfZero, 0, cond_reg, 0, end_lbl));
        self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, body_lbl));
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));
        Ok(())
    }

    fn parse_for(&mut self) -> Result<(), String> {
        self.expect(TokenKind::KwFor)?;
        self.expect(TokenKind::LParen)?;
        self.scopes.push(HashMap::new());

        // Init clause
        if self.peek() == TokenKind::Semi as u16 {
            self.pos += 1;
        } else if self.looks_like_var_decl() {
            self.parse_var_decl(true)?;
        } else {
            let _ = self.parse_comma_expr()?;
            self.expect(TokenKind::Semi)?;
        }

        let cond_lbl = self.alloc_label();
        let step_lbl = self.alloc_label();
        let end_lbl = self.alloc_label();

        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, cond_lbl));

        // Cond clause
        if self.peek() != TokenKind::Semi as u16 {
            let cond = self.parse_comma_expr()?;
            let cond_reg = self.to_cond_i64(cond.reg, &cond.ty);
            self.emit(IrInst::new(IrOp::BrIfZero, 0, cond_reg, 0, end_lbl));
        }
        self.expect(TokenKind::Semi)?;

        // Save step token range, skip to `)` so we emit body BEFORE step
        let step_start = self.pos;
        let mut pdepth = 0usize;
        while self.pos < self.end {
            let k = self.peek();
            if k == TokenKind::LParen as u16 {
                pdepth += 1;
            } else if k == TokenKind::RParen as u16 {
                if pdepth == 0 {
                    break;
                }
                pdepth -= 1;
            }
            self.pos += 1;
        }
        let step_end = self.pos;
        self.expect(TokenKind::RParen)?;

        self.break_labels.push(end_lbl);
        self.continue_labels.push(step_lbl);
        self.parse_stmt()?;
        self.continue_labels.pop();
        self.break_labels.pop();

        // Emit step clause
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, step_lbl));
        if step_start < step_end {
            let after_body = self.pos;
            let saved_end = self.end;
            self.pos = step_start;
            self.end = step_end;
            let _ = self.parse_comma_expr()?;
            self.pos = after_body;
            self.end = saved_end;
        }

        self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, cond_lbl));
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));

        self.scopes.pop();
        Ok(())
    }

    fn parse_switch(&mut self) -> Result<(), String> {
        self.expect(TokenKind::KwSwitch)?;
        self.expect(TokenKind::LParen)?;
        let scrut = self.parse_comma_expr()?;
        let scrut_reg = self.convert_reg(scrut.reg, &scrut.ty, &ValType::I64);
        self.expect(TokenKind::RParen)?;
        self.expect(TokenKind::LBrace)?;

        // Find matching `}` for switch body
        let body_start = self.pos;
        let mut depth = 1usize;
        let mut i = body_start;
        while i < self.end && depth > 0 {
            let k = self.kind_at(i);
            if k == TokenKind::LBrace as u16 {
                depth += 1;
            } else if k == TokenKind::RBrace as u16 {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        let body_close = i;

        // Pre-scan top-level `case <const>:` and `default:` labels
        let mut cases: Vec<(usize, i64, i64)> = Vec::new(); // (tok_pos, value, label_id)
        let mut default_lbl: Option<(usize, i64)> = None;
        let end_lbl = self.alloc_label();

        let mut scan = body_start;
        let mut sdepth = 0usize;
        while scan < body_close {
            let k = self.kind_at(scan);
            if k == TokenKind::LBrace as u16 {
                sdepth += 1;
            } else if k == TokenKind::RBrace as u16 {
                sdepth = sdepth.saturating_sub(1);
            } else if sdepth == 0 && k == TokenKind::KwCase as u16 {
                let case_pos = scan;
                scan += 1;
                let mut neg = false;
                if scan < body_close && self.kind_at(scan) == TokenKind::Minus as u16 {
                    neg = true;
                    scan += 1;
                }
                let val = if scan < body_close && self.kind_at(scan) == TokenKind::IntLit as u16 {
                    let v = parse_int_literal(self.slice_at(scan));
                    scan += 1;
                    if neg { v.wrapping_neg() } else { v }
                } else if scan < body_close && self.kind_at(scan) == TokenKind::CharLit as u16 {
                    let v = parse_char_literal(self.slice_at(scan));
                    scan += 1;
                    v
                } else if scan < body_close && self.kind_at(scan) == TokenKind::Ident as u16 {
                    let mut parts = vec![self.str_at(scan).to_string()];
                    scan += 1;
                    while scan + 1 < body_close
                        && self.kind_at(scan) == TokenKind::ColonColon as u16
                        && self.kind_at(scan + 1) == TokenKind::Ident as u16
                    {
                        scan += 1;
                        parts.push(self.str_at(scan).to_string());
                        scan += 1;
                    }
                    let flat = parts.join("__");
                    match self.ctx.resolve_const(&flat, &self.task.enclosing_ns) {
                        Some(ConstVal::I64(v)) => {
                            if neg { v.wrapping_neg() } else { v }
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                let lbl = self.alloc_label();
                cases.push((case_pos, val, lbl));
            } else if sdepth == 0 && k == TokenKind::KwDefault as u16 {
                let lbl = self.alloc_label();
                default_lbl = Some((scan, lbl));
            }
            scan += 1;
        }

        // Emit dispatch chain
        for &(_cpos, cval, clbl) in &cases {
            let next_check = self.alloc_label();
            let cv_reg = self.emit_const_i64(cval);
            let cmp = self.alloc_reg();
            self.emit(IrInst::new(IrOp::CmpEq, cmp, scrut_reg, cv_reg, 0));
            self.emit(IrInst::new(IrOp::BrIfZero, 0, cmp, 0, next_check));
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, clbl));
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, next_check));
        }
        if let Some((_, dlbl)) = default_lbl {
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, dlbl));
        } else {
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, end_lbl));
        }

        // Emit switch body statements with case/default labels in place
        let case_map: HashMap<usize, i64> = cases.iter().map(|&(p, _, l)| (p, l)).collect();
        self.break_labels.push(end_lbl);
        self.scopes.push(HashMap::new());

        while self.pos < body_close {
            let k = self.peek();
            if k == TokenKind::KwCase as u16 {
                if let Some(&lbl) = case_map.get(&self.pos) {
                    self.emit(IrInst::new(IrOp::Label, 0, 0, 0, lbl));
                }
                while self.pos < body_close && self.peek() != TokenKind::Colon as u16 {
                    self.pos += 1;
                }
                if self.pos < body_close {
                    self.pos += 1;
                }
            } else if k == TokenKind::KwDefault as u16 {
                if let Some((dpos, dlbl)) = default_lbl {
                    if self.pos == dpos {
                        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, dlbl));
                    }
                }
                self.pos += 1;
                if self.pos < body_close && self.peek() == TokenKind::Colon as u16 {
                    self.pos += 1;
                }
            } else {
                self.parse_stmt()?;
            }
        }

        self.scopes.pop();
        self.break_labels.pop();
        self.pos = body_close + 1;
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));
        Ok(())
    }

    // ---- Local variable declarations ----

    fn looks_like_var_decl(&self) -> bool {
        let k = self.peek();
        if matches!(
            k,
            x if x == TokenKind::KwConst as u16
                || x == TokenKind::KwConstexpr as u16
                || x == TokenKind::KwStatic as u16
                || x == TokenKind::KwAuto as u16
                || x == TokenKind::KwVoid as u16
                || x == TokenKind::KwBool as u16
                || x == TokenKind::KwChar as u16
                || x == TokenKind::KwShort as u16
                || x == TokenKind::KwInt as u16
                || x == TokenKind::KwLong as u16
                || x == TokenKind::KwUnsigned as u16
                || x == TokenKind::KwSigned as u16
                || x == TokenKind::KwFloat as u16
                || x == TokenKind::KwDouble as u16
                || x == TokenKind::KwInt64 as u16
                || x == TokenKind::KwUint64 as u16
                || x == TokenKind::KwInt32 as u16
                || x == TokenKind::KwUint32 as u16
                || x == TokenKind::KwUint8 as u16
                || x == TokenKind::KwSizeT as u16
                || x == TokenKind::KwStruct as u16
                || x == TokenKind::KwClass as u16
        ) {
            return true;
        }
        // Check if it starts with a known struct/typedef/std::int64_t followed by `*`, `&`, `const`, or an `Ident`
        if k == TokenKind::Ident as u16 {
            let mut i = self.pos;
            let mut parts = vec![self.str_at(i).to_string()];
            i += 1;
            while i + 1 < self.end
                && self.kind_at(i) == TokenKind::ColonColon as u16
                && self.kind_at(i + 1) == TokenKind::Ident as u16
            {
                i += 1;
                parts.push(self.str_at(i).to_string());
                i += 1;
            }
            let is_known_type = if parts.len() == 2 && parts[0] == "std" {
                matches!(
                    parts[1].as_str(),
                    "int64_t" | "uint64_t" | "int32_t" | "uint32_t" | "uint8_t" | "int8_t" | "size_t"
                )
            } else {
                let flat = parts.join("__");
                (parts.len() == 1 && self.task.type_subst.contains_key(&parts[0]))
                    || self.ctx.resolve_struct(&flat, &self.task.enclosing_ns).is_some()
                    || self.ctx.type_aliases.contains_key(&flat)
            };
            if is_known_type && i < self.end {
                let nk = self.kind_at(i);
                return nk == TokenKind::Ident as u16
                    || nk == TokenKind::Star as u16
                    || nk == TokenKind::Amp as u16
                    || nk == TokenKind::KwConst as u16;
            }
        }
        false
    }

    fn parse_local_type_base(&mut self) -> Result<(ValType, ElemType, bool), String> {
        // Leading qualifiers
        while self.pos < self.end {
            let k = self.peek();
            if matches!(
                k,
                x if x == TokenKind::KwConst as u16
                    || x == TokenKind::KwConstexpr as u16
                    || x == TokenKind::KwStatic as u16
                    || x == TokenKind::KwStruct as u16
                    || x == TokenKind::KwClass as u16
            ) || (k == TokenKind::Ident as u16 && self.str_at(self.pos) == "enum")
            {
                self.pos += 1;
            } else {
                break;
            }
        }

        let mut is_auto = false;
        let (val_ty, elem_ty) = match self.peek() {
            x if x == TokenKind::KwAuto as u16 => {
                self.pos += 1;
                is_auto = true;
                (ValType::I64, ElemType::I64)
            }
            x if x == TokenKind::KwBool as u16
                || x == TokenKind::KwChar as u16
                || x == TokenKind::KwUint8 as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::U8)
            }
            x if x == TokenKind::KwShort as u16 => {
                self.pos += 1;
                if self.peek() == TokenKind::KwInt as u16 {
                    self.pos += 1;
                }
                (ValType::I64, ElemType::I32)
            }
            x if x == TokenKind::KwInt as u16
                || x == TokenKind::KwInt32 as u16
                || x == TokenKind::KwUint32 as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::I32)
            }
            x if x == TokenKind::KwInt64 as u16
                || x == TokenKind::KwUint64 as u16
                || x == TokenKind::KwSizeT as u16 =>
            {
                self.pos += 1;
                (ValType::I64, ElemType::I64)
            }
            x if x == TokenKind::KwLong as u16 => {
                self.pos += 1;
                while self.peek() == TokenKind::KwLong as u16
                    || self.peek() == TokenKind::KwInt as u16
                {
                    self.pos += 1;
                }
                (ValType::I64, ElemType::I64)
            }
            x if x == TokenKind::KwUnsigned as u16 || x == TokenKind::KwSigned as u16 => {
                self.pos += 1;
                let mut et = ElemType::I32;
                while self.pos < self.end {
                    let nk = self.peek();
                    if nk == TokenKind::KwChar as u16 {
                        self.pos += 1;
                        et = ElemType::U8;
                        break;
                    } else if nk == TokenKind::KwLong as u16 {
                        self.pos += 1;
                        et = ElemType::I64;
                    } else if nk == TokenKind::KwShort as u16 || nk == TokenKind::KwInt as u16 {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                (ValType::I64, et)
            }
            x if x == TokenKind::KwDouble as u16 || x == TokenKind::KwFloat as u16 => {
                self.pos += 1;
                (ValType::F64, ElemType::F64)
            }
            x if x == TokenKind::Ident as u16 => {
                let mut parts = vec![self.str_at(self.pos).to_string()];
                self.pos += 1;
                while self.pos + 1 < self.end
                    && self.peek() == TokenKind::ColonColon as u16
                    && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
                {
                    self.pos += 1;
                    parts.push(self.str_at(self.pos).to_string());
                    self.pos += 1;
                }
                let flat = parts.join("__");
                if parts.len() == 1 {
                    if let Some((st_ty, st_el, _)) = self.task.type_subst.get(&parts[0]) {
                        (st_ty.clone(), st_el.clone())
                    } else if let Some(st) =
                        self.ctx.resolve_struct(&flat, &self.task.enclosing_ns)
                    {
                        let sn = st.name.clone();
                        (ValType::Struct(sn.clone()), ElemType::Struct(sn))
                    } else if let Some((at, ae, _)) = self.ctx.type_aliases.get(&flat) {
                        (at.clone(), ae.clone())
                    } else {
                        (ValType::I64, ElemType::I64)
                    }
                } else if parts.len() == 2 && parts[0] == "std" {
                    match parts[1].as_str() {
                        "int64_t" | "uint64_t" | "size_t" => (ValType::I64, ElemType::I64),
                        "int32_t" | "uint32_t" => (ValType::I64, ElemType::I32),
                        "uint8_t" | "int8_t" => (ValType::I64, ElemType::U8),
                        _ => (ValType::I64, ElemType::I64),
                    }
                } else if let Some(st) = self.ctx.resolve_struct(&flat, &self.task.enclosing_ns) {
                    let sn = st.name.clone();
                    (ValType::Struct(sn.clone()), ElemType::Struct(sn))
                } else if let Some((at, ae, _)) = self.ctx.type_aliases.get(&flat) {
                    (at.clone(), ae.clone())
                } else {
                    (ValType::I64, ElemType::I64)
                }
            }
            _ => {
                return Err(format!(
                    "in '{}': expected type in variable declaration at '{}'",
                    self.task.name,
                    self.str_at(self.pos)
                ));
            }
        };

        // Optional trailing `const`
        while self.peek() == TokenKind::KwConst as u16 {
            self.pos += 1;
        }

        Ok((val_ty, elem_ty, is_auto))
    }

    fn parse_var_decl(&mut self, consume_semi: bool) -> Result<(), String> {
        let (base_ty, base_elem, is_auto) = self.parse_local_type_base()?;

        loop {
            let mut decl_ty = base_ty.clone();
            let mut is_ref = false;
            let mut has_ptr = false;
            while self.pos < self.end {
                let k = self.peek();
                if k == TokenKind::Star as u16 {
                    self.pos += 1;
                    has_ptr = true;
                    decl_ty = ValType::Ptr(Box::new(base_elem.clone()));
                } else if k == TokenKind::Amp as u16 {
                    self.pos += 1;
                    is_ref = true;
                    decl_ty = ValType::Ptr(Box::new(base_elem.clone()));
                } else if k == TokenKind::KwConst as u16 {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            if self.peek() != TokenKind::Ident as u16 {
                return Err(format!(
                    "in '{}': expected variable name, got '{}'",
                    self.task.name,
                    self.str_at(self.pos)
                ));
            }
            let name = self.str_at(self.pos).to_string();
            self.pos += 1;

            // Fixed-size local array (`int64_t arr[4] = {10, 20, 30, 40};` or `int64_t arr[4];`)
            if self.peek() == TokenKind::LBracket as u16 {
                self.pos += 1; // consume `[`
                let explicit_len: Option<usize> = if self.peek() != TokenKind::RBracket as u16 {
                    if self.peek() == TokenKind::IntLit as u16 {
                        let n = parse_int_literal(self.slice_at(self.pos));
                        self.pos += 1;
                        Some(n.max(0) as usize)
                    } else if self.peek() == TokenKind::Ident as u16 {
                        let mut parts = vec![self.str_at(self.pos).to_string()];
                        self.pos += 1;
                        while self.pos + 1 < self.end
                            && self.peek() == TokenKind::ColonColon as u16
                            && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
                        {
                            self.pos += 1;
                            parts.push(self.str_at(self.pos).to_string());
                            self.pos += 1;
                        }
                        let flat = parts.join("__");
                        match self.ctx.resolve_const(&flat, &self.task.enclosing_ns) {
                            Some(ConstVal::I64(n)) => Some(n.max(0) as usize),
                            _ => {
                                return Err(format!(
                                    "in '{}': non-constant array size '{}'",
                                    self.task.name,
                                    parts.join("::")
                                ));
                            }
                        }
                    } else {
                        return Err(format!(
                            "in '{}': expected constant array size",
                            self.task.name
                        ));
                    }
                } else {
                    None
                };
                self.expect(TokenKind::RBracket)?;

                let mut init_vals: Vec<ExprVal> = Vec::new();
                let mut has_init = false;
                if self.peek() == TokenKind::Assign as u16 {
                    self.pos += 1;
                    self.expect(TokenKind::LBrace)?;
                    has_init = true;
                    while self.pos < self.end && self.peek() != TokenKind::RBrace as u16 {
                        init_vals.push(self.parse_expr()?);
                        if self.peek() == TokenKind::Comma as u16 {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    self.expect(TokenKind::RBrace)?;
                }

                let arr_len = explicit_len.unwrap_or(init_vals.len());
                if arr_len == 0 {
                    return Err(format!(
                        "in '{}': zero-length local array '{}'",
                        self.task.name, name
                    ));
                }
                let arr_elem = if has_ptr {
                    ElemType::I64
                } else {
                    base_elem.clone()
                };
                let elem_sz = self.ctx.elem_size(&arr_elem);
                let total_bytes = ((arr_len as i64) * elem_sz).max(8);
                let stack_off = (self.next_stack_offset + 7) & !7;
                self.next_stack_offset = stack_off + ((total_bytes + 7) & !7);

                let base_reg = self.alloc_reg();
                self.emit(IrInst::new(
                    IrOp::StackAddr,
                    base_reg,
                    total_bytes as u16,
                    0,
                    stack_off,
                ));

                if has_init {
                    for i in 0..arr_len {
                        let idx_reg = self.emit_const_i64(i as i64);
                        let lv = self.elem_lvalue(base_reg, Some(idx_reg), &arr_elem);
                        if i < init_vals.len() {
                            let _ = self.store_lvalue(&lv, init_vals[i].reg, &init_vals[i].ty);
                        } else if arr_elem == ElemType::F64 {
                            let z = self.emit_const_f64(0.0);
                            let _ = self.store_lvalue(&lv, z, &ValType::F64);
                        } else {
                            let z = self.emit_const_i64(0);
                            let _ = self.store_lvalue(&lv, z, &ValType::I64);
                        }
                    }
                }

                self.define_var(
                    name,
                    VarInfo {
                        reg: base_reg,
                        ty: ValType::Ptr(Box::new(arr_elem)),
                        is_ref: false,
                        sroa_fields: None,
                    },
                );
                if self.peek() == TokenKind::Comma as u16 {
                    self.pos += 1;
                    continue;
                }
                break;
            }

            // Local value-type struct (`Point p;` or `Point p = {1, 2};`) via SROA registers
            if let ValType::Struct(ref sname) = decl_ty {
                if !is_ref {
                    let mut sroa = HashMap::new();
                    let field_specs: Vec<(String, ValType)> = self
                        .ctx
                        .structs
                        .get(sname)
                        .map(|st| {
                            st.fields
                                .iter()
                                .map(|f| (f.name.clone(), f.val_ty.clone()))
                                .collect()
                        })
                        .unwrap_or_default();

                    if self.peek() == TokenKind::Assign as u16 {
                        self.pos += 1;
                        if self.peek() == TokenKind::LBrace as u16 {
                            self.pos += 1;
                            for (fi, (fname, fty)) in field_specs.iter().enumerate() {
                                let r = if self.peek() != TokenKind::RBrace as u16 {
                                    let ev = self.parse_expr()?;
                                    if self.peek() == TokenKind::Comma as u16 {
                                        self.pos += 1;
                                    }
                                    let conv = self.convert_reg(ev.reg, &ev.ty, fty);
                                    let dst = self.alloc_reg();
                                    self.emit(IrInst::new(IrOp::Copy, dst, conv, 0, 0));
                                    dst
                                } else {
                                    let _ = fi;
                                    self.emit_const_i64(0)
                                };
                                sroa.insert(fname.clone(), (r, fty.clone()));
                            }
                            while self.pos < self.end && self.peek() != TokenKind::RBrace as u16 {
                                self.pos += 1;
                            }
                            self.expect(TokenKind::RBrace)?;
                        } else {
                            let _ = self.parse_expr()?;
                            for (fname, fty) in &field_specs {
                                let r = self.emit_const_i64(0);
                                sroa.insert(fname.clone(), (r, fty.clone()));
                            }
                        }
                    } else {
                        for (fname, fty) in &field_specs {
                            let r = self.emit_const_i64(0);
                            sroa.insert(fname.clone(), (r, fty.clone()));
                        }
                    }

                    let dummy_reg = self.alloc_reg();
                    self.define_var(
                        name,
                        VarInfo {
                            reg: dummy_reg,
                            ty: decl_ty,
                            is_ref: false,
                            sroa_fields: Some(sroa),
                        },
                    );
                    if self.peek() == TokenKind::Comma as u16 {
                        self.pos += 1;
                        continue;
                    }
                    break;
                }
            }

            if is_ref && self.peek() == TokenKind::Assign as u16 {
                self.pos += 1;
                let init = self.parse_expr()?;
                let ref_ptr_ty = if is_auto {
                    if matches!(init.ty, ValType::Ptr(_)) {
                        init.ty.clone()
                    } else {
                        ValType::Ptr(Box::new(init.ty.as_elem_type()))
                    }
                } else {
                    decl_ty.clone()
                };
                match init.lvalue {
                    Some(LValue::Var {
                        reg: target_reg,
                        ty: target_ty,
                    }) if !(matches!(target_ty, ValType::Ptr(_)) && !has_ptr) => {
                        // Local reference aliasing a register-backed local variable (`int64_t& r = x;`)
                        self.define_var(
                            name,
                            VarInfo {
                                reg: target_reg,
                                ty: target_ty,
                                is_ref: false,
                                sroa_fields: None,
                            },
                        );
                    }
                    Some(LValue::Mem64 { .. })
                    | Some(LValue::Mem32 { .. })
                    | Some(LValue::Mem8 { .. }) => {
                        let addr = self.lvalue_addr_reg(&init);
                        let var_reg = self.alloc_reg();
                        self.emit(IrInst::new(IrOp::Copy, var_reg, addr, 0, 0));
                        self.define_var(
                            name,
                            VarInfo {
                                reg: var_reg,
                                ty: ref_ptr_ty,
                                is_ref: true,
                                sroa_fields: None,
                            },
                        );
                    }
                    _ => {
                        let var_reg = self.alloc_reg();
                        if matches!(init.ty, ValType::Ptr(_)) {
                            // Bound directly to a pointer/address
                            self.emit(IrInst::new(IrOp::Copy, var_reg, init.reg, 0, 0));
                            self.define_var(
                                name,
                                VarInfo {
                                    reg: var_reg,
                                    ty: ref_ptr_ty,
                                    is_ref: true,
                                    sroa_fields: None,
                                },
                            );
                        } else {
                            // `const T& r = <rvalue>;` binds to a temporary register
                            let val_ty = if is_auto {
                                init.ty.clone()
                            } else {
                                base_ty.clone()
                            };
                            let conv = self.convert_reg(init.reg, &init.ty, &val_ty);
                            self.emit(IrInst::new(IrOp::Copy, var_reg, conv, 0, 0));
                            self.define_var(
                                name,
                                VarInfo {
                                    reg: var_reg,
                                    ty: val_ty,
                                    is_ref: false,
                                    sroa_fields: None,
                                },
                            );
                        }
                    }
                }
            } else {
                let var_reg = self.alloc_reg();
                let final_ty;
                if self.peek() == TokenKind::Assign as u16 {
                    self.pos += 1;
                    let init = self.parse_expr()?;
                    if is_auto {
                        final_ty = init.ty.clone();
                        self.emit(IrInst::new(IrOp::Copy, var_reg, init.reg, 0, 0));
                    } else {
                        final_ty = decl_ty.clone();
                        let conv = self.convert_reg(init.reg, &init.ty, &final_ty);
                        self.emit(IrInst::new(IrOp::Copy, var_reg, conv, 0, 0));
                    }
                } else {
                    final_ty = decl_ty;
                    self.emit(IrInst::new(IrOp::ConstI64, var_reg, 0, 0, 0));
                }

                self.define_var(
                    name,
                    VarInfo {
                        reg: var_reg,
                        ty: final_ty,
                        is_ref,
                        sroa_fields: None,
                    },
                );
            }

            if self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
                continue;
            }
            break;
        }

        if consume_semi {
            self.expect(TokenKind::Semi)?;
        }
        Ok(())
    }

    // ---- Conversion & lvalue helpers ----

    fn lvalue_addr_reg(&mut self, expr: &ExprVal) -> u16 {
        match &expr.lvalue {
            Some(LValue::Mem64 { base, idx, .. }) => {
                let c8 = self.emit_const_i64(8);
                let off = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Mul, off, *idx, c8, 0));
                let a = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Add, a, *base, off, 0));
                a
            }
            Some(LValue::Mem32 { addr }) | Some(LValue::Mem8 { addr }) => *addr,
            _ => expr.reg,
        }
    }

    fn convert_reg(&mut self, reg: u16, from: &ValType, to: &ValType) -> u16 {
        if from.is_f64() && matches!(to, ValType::I64) {
            let dst = self.alloc_reg();
            self.emit(IrInst::new(IrOp::F64ToI64, dst, reg, 0, 0));
            dst
        } else if !from.is_f64() && to.is_f64() {
            let dst = self.alloc_reg();
            self.emit(IrInst::new(IrOp::I64ToF64, dst, reg, 0, 0));
            dst
        } else {
            reg
        }
    }

    fn to_cond_i64(&mut self, reg: u16, ty: &ValType) -> u16 {
        if ty.is_f64() {
            let z = self.emit_const_f64(0.0);
            let lt1 = self.alloc_reg();
            let lt2 = self.alloc_reg();
            let ne = self.alloc_reg();
            self.emit(IrInst::new(IrOp::FCmpLt64, lt1, reg, z, 0));
            self.emit(IrInst::new(IrOp::FCmpLt64, lt2, z, reg, 0));
            self.emit(IrInst::new(IrOp::BitOr, ne, lt1, lt2, 0));
            ne
        } else {
            reg
        }
    }

    fn load_lvalue(&mut self, lv: &LValue) -> (u16, ValType) {
        match lv {
            LValue::Var { reg, ty } => (*reg, ty.clone()),
            LValue::Mem64 { base, idx, ty } => {
                let dst = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Load64, dst, *base, *idx, 0));
                (dst, ty.clone())
            }
            LValue::Mem32 { addr } => {
                let dst = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Load32, dst, *addr, 0, 0));
                (dst, ValType::I64)
            }
            LValue::Mem8 { addr } => {
                let dst = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Load8, dst, *addr, 0, 0));
                (dst, ValType::I64)
            }
        }
    }

    fn store_lvalue(&mut self, lv: &LValue, val_reg: u16, val_ty: &ValType) -> u16 {
        match lv {
            LValue::Var { reg, ty } => {
                let conv = self.convert_reg(val_reg, val_ty, ty);
                self.emit(IrInst::new(IrOp::Copy, *reg, conv, 0, 0));
                *reg
            }
            LValue::Mem64 { base, idx, ty } => {
                let conv = self.convert_reg(val_reg, val_ty, ty);
                // Store64: *(int64_t*)(lhs + rhs * 8) = dst
                self.emit(IrInst::new(IrOp::Store64, conv, *base, *idx, 0));
                conv
            }
            LValue::Mem32 { addr } => {
                let conv = self.convert_reg(val_reg, val_ty, &ValType::I64);
                // Store32: *(uint32_t*)lhs = rhs as uint32_t
                self.emit(IrInst::new(IrOp::Store32, 0, *addr, conv, 0));
                conv
            }
            LValue::Mem8 { addr } => {
                let conv = self.convert_reg(val_reg, val_ty, &ValType::I64);
                // Store8: *(uint8_t*)lhs = rhs as uint8_t
                self.emit(IrInst::new(IrOp::Store8, 0, *addr, conv, 0));
                conv
            }
        }
    }

    fn field_lvalue(&mut self, base_ptr: u16, field: &FieldInfo) -> LValue {
        if field.size == 8 {
            if field.offset % 8 == 0 {
                let idx = self.emit_const_i64(field.offset / 8);
                LValue::Mem64 {
                    base: base_ptr,
                    idx,
                    ty: field.val_ty.clone(),
                }
            } else {
                let off = self.emit_const_i64(field.offset);
                let addr = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Add, addr, base_ptr, off, 0));
                let z = self.emit_const_i64(0);
                LValue::Mem64 {
                    base: addr,
                    idx: z,
                    ty: field.val_ty.clone(),
                }
            }
        } else if field.size == 4 {
            let addr = if field.offset == 0 {
                base_ptr
            } else {
                let off = self.emit_const_i64(field.offset);
                let a = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Add, a, base_ptr, off, 0));
                a
            };
            LValue::Mem32 { addr }
        } else {
            let addr = if field.offset == 0 {
                base_ptr
            } else {
                let off = self.emit_const_i64(field.offset);
                let a = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Add, a, base_ptr, off, 0));
                a
            };
            LValue::Mem8 { addr }
        }
    }

    fn elem_lvalue(&mut self, base_ptr: u16, idx_reg: Option<u16>, elem: &ElemType) -> LValue {
        match elem {
            ElemType::I64 => {
                let idx = idx_reg.unwrap_or_else(|| self.emit_const_i64(0));
                LValue::Mem64 {
                    base: base_ptr,
                    idx,
                    ty: ValType::I64,
                }
            }
            ElemType::F64 => {
                let idx = idx_reg.unwrap_or_else(|| self.emit_const_i64(0));
                LValue::Mem64 {
                    base: base_ptr,
                    idx,
                    ty: ValType::F64,
                }
            }
            ElemType::I32 => {
                let addr = if let Some(idx) = idx_reg {
                    let c2 = self.emit_const_i64(2);
                    let scaled = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Shl, scaled, idx, c2, 0));
                    let a = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Add, a, base_ptr, scaled, 0));
                    a
                } else {
                    base_ptr
                };
                LValue::Mem32 { addr }
            }
            ElemType::U8 => {
                let addr = if let Some(idx) = idx_reg {
                    let a = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Add, a, base_ptr, idx, 0));
                    a
                } else {
                    base_ptr
                };
                LValue::Mem8 { addr }
            }
            ElemType::Struct(_) => {
                let idx = idx_reg.unwrap_or_else(|| self.emit_const_i64(0));
                LValue::Mem64 {
                    base: base_ptr,
                    idx,
                    ty: ValType::I64,
                }
            }
        }
    }

    // ---- Expression parser (full C++ precedence) ----

    fn parse_comma_expr(&mut self) -> Result<ExprVal, String> {
        let mut val = self.parse_expr()?;
        while self.peek() == TokenKind::Comma as u16 {
            self.pos += 1;
            val = self.parse_expr()?;
        }
        Ok(val)
    }

    fn parse_expr(&mut self) -> Result<ExprVal, String> {
        self.parse_assign()
    }

    fn parse_assign(&mut self) -> Result<ExprVal, String> {
        let lhs = self.parse_ternary()?;
        let op = self.peek();
        let compound_op = match op {
            x if x == TokenKind::Assign as u16 => Some(None),
            x if x == TokenKind::PlusAssign as u16 => Some(Some(TokenKind::Plus)),
            x if x == TokenKind::MinusAssign as u16 => Some(Some(TokenKind::Minus)),
            x if x == TokenKind::StarAssign as u16 => Some(Some(TokenKind::Star)),
            x if x == TokenKind::SlashAssign as u16 => Some(Some(TokenKind::Slash)),
            x if x == TokenKind::PercentAssign as u16 => Some(Some(TokenKind::Percent)),
            x if x == TokenKind::AmpAssign as u16 => Some(Some(TokenKind::Amp)),
            x if x == TokenKind::PipeAssign as u16 => Some(Some(TokenKind::Pipe)),
            x if x == TokenKind::CaretAssign as u16 => Some(Some(TokenKind::Caret)),
            x if x == TokenKind::ShlAssign as u16 => Some(Some(TokenKind::Shl)),
            x if x == TokenKind::ShrAssign as u16 => Some(Some(TokenKind::Shr)),
            _ => None,
        };

        if let Some(bin_op) = compound_op {
            self.pos += 1;
            let rhs = self.parse_assign()?;
            let lv = lhs.lvalue.ok_or_else(|| {
                format!("in '{}': invalid assignment target", self.task.name)
            })?;
            let (new_reg, new_ty) = if let Some(bop) = bin_op {
                let (cur_reg, cur_ty) = self.load_lvalue(&lv);
                self.emit_binary_op(bop, cur_reg, &cur_ty, rhs.reg, &rhs.ty)?
            } else {
                (rhs.reg, rhs.ty)
            };
            let stored = self.store_lvalue(&lv, new_reg, &new_ty);
            let res_ty = match &lv {
                LValue::Var { ty, .. } | LValue::Mem64 { ty, .. } => ty.clone(),
                _ => ValType::I64,
            };
            return Ok(ExprVal {
                reg: stored,
                ty: res_ty,
                lvalue: Some(lv),
            });
        }

        Ok(lhs)
    }

    fn parse_ternary(&mut self) -> Result<ExprVal, String> {
        let cond = self.parse_log_or()?;
        if self.peek() != TokenKind::Question as u16 {
            return Ok(cond);
        }
        self.pos += 1;

        let cond_reg = self.to_cond_i64(cond.reg, &cond.ty);
        let else_lbl = self.alloc_label();
        let end_lbl = self.alloc_label();
        let res_reg = self.alloc_reg();

        self.emit(IrInst::new(IrOp::BrIfZero, 0, cond_reg, 0, else_lbl));
        let then_val = self.parse_expr()?;
        self.expect(TokenKind::Colon)?;

        // We need to know result type; if then is F64 we'll unify with else
        let then_copy_idx = self.insts.len();
        self.emit(IrInst::new(IrOp::Copy, res_reg, then_val.reg, 0, 0));
        self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, end_lbl));

        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, else_lbl));
        let else_val = self.parse_ternary()?;

        let unified_ty = if then_val.ty.is_f64() || else_val.ty.is_f64() {
            ValType::F64
        } else {
            then_val.ty.clone()
        };

        if unified_ty.is_f64() && !then_val.ty.is_f64() {
            // Patch the `Copy` at `then_copy_idx` to `I64ToF64`
            self.insts[then_copy_idx] = IrInst::new(IrOp::I64ToF64, res_reg, then_val.reg, 0, 0);
        }
        let else_conv = self.convert_reg(else_val.reg, &else_val.ty, &unified_ty);
        self.emit(IrInst::new(IrOp::Copy, res_reg, else_conv, 0, 0));
        self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));

        Ok(ExprVal {
            reg: res_reg,
            ty: unified_ty,
            lvalue: None,
        })
    }

    fn parse_log_or(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_log_and()?;
        while self.peek() == TokenKind::OrOr as u16 {
            self.pos += 1;
            let res = self.alloc_reg();
            let rhs_lbl = self.alloc_label();
            let end_lbl = self.alloc_label();

            let lcond = self.to_cond_i64(lhs.reg, &lhs.ty);
            self.emit(IrInst::new(IrOp::BrIfZero, 0, lcond, 0, rhs_lbl));
            self.emit(IrInst::new(IrOp::ConstI64, res, 0, 0, 1));
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, end_lbl));

            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, rhs_lbl));
            let rhs = self.parse_log_and()?;
            let rcond = self.to_cond_i64(rhs.reg, &rhs.ty);
            let z = self.emit_const_i64(0);
            self.emit(IrInst::new(IrOp::CmpNe, res, rcond, z, 0));
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));

            lhs = ExprVal {
                reg: res,
                ty: ValType::I64,
                lvalue: None,
            };
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_bitor()?;
        while self.peek() == TokenKind::AndAnd as u16 {
            self.pos += 1;
            let res = self.alloc_reg();
            let false_lbl = self.alloc_label();
            let end_lbl = self.alloc_label();

            let lcond = self.to_cond_i64(lhs.reg, &lhs.ty);
            self.emit(IrInst::new(IrOp::BrIfZero, 0, lcond, 0, false_lbl));
            let rhs = self.parse_bitor()?;
            let rcond = self.to_cond_i64(rhs.reg, &rhs.ty);
            let z = self.emit_const_i64(0);
            self.emit(IrInst::new(IrOp::CmpNe, res, rcond, z, 0));
            self.emit(IrInst::new(IrOp::Jmp, 0, 0, 0, end_lbl));

            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, false_lbl));
            self.emit(IrInst::new(IrOp::ConstI64, res, 0, 0, 0));
            self.emit(IrInst::new(IrOp::Label, 0, 0, 0, end_lbl));

            lhs = ExprVal {
                reg: res,
                ty: ValType::I64,
                lvalue: None,
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.peek() == TokenKind::Pipe as u16 {
            self.pos += 1;
            let rhs = self.parse_bitxor()?;
            let (reg, ty) = self.emit_binary_op(TokenKind::Pipe, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_bitand()?;
        while self.peek() == TokenKind::Caret as u16 {
            self.pos += 1;
            let rhs = self.parse_bitand()?;
            let (reg, ty) = self.emit_binary_op(TokenKind::Caret, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_eq()?;
        while self.peek() == TokenKind::Amp as u16 {
            self.pos += 1;
            let rhs = self.parse_eq()?;
            let (reg, ty) = self.emit_binary_op(TokenKind::Amp, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_rel()?;
        loop {
            let op = match self.peek() {
                x if x == TokenKind::EqEq as u16 => TokenKind::EqEq,
                x if x == TokenKind::NotEq as u16 => TokenKind::NotEq,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_rel()?;
            let (reg, ty) = self.emit_binary_op(op, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek() {
                x if x == TokenKind::Lt as u16 => TokenKind::Lt,
                x if x == TokenKind::Le as u16 => TokenKind::Le,
                x if x == TokenKind::Gt as u16 => TokenKind::Gt,
                x if x == TokenKind::Ge as u16 => TokenKind::Ge,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_shift()?;
            let (reg, ty) = self.emit_binary_op(op, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                x if x == TokenKind::Shl as u16 => TokenKind::Shl,
                x if x == TokenKind::Shr as u16 => TokenKind::Shr,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_add()?;
            let (reg, ty) = self.emit_binary_op(op, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                x if x == TokenKind::Plus as u16 => TokenKind::Plus,
                x if x == TokenKind::Minus as u16 => TokenKind::Minus,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_mul()?;
            let (reg, ty) = self.emit_binary_op(op, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<ExprVal, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                x if x == TokenKind::Star as u16 => TokenKind::Star,
                x if x == TokenKind::Slash as u16 => TokenKind::Slash,
                x if x == TokenKind::Percent as u16 => TokenKind::Percent,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            let (reg, ty) = self.emit_binary_op(op, lhs.reg, &lhs.ty, rhs.reg, &rhs.ty)?;
            lhs = ExprVal { reg, ty, lvalue: None };
        }
        Ok(lhs)
    }

    fn emit_binary_op(
        &mut self,
        op: TokenKind,
        lreg: u16,
        lty: &ValType,
        rreg: u16,
        rty: &ValType,
    ) -> Result<(u16, ValType), String> {
        // Pointer arithmetic: `ptr + n`, `ptr - n`, `ptr1 - ptr2`
        if let ValType::Ptr(elem) = lty {
            let stride = self.ctx.elem_size(elem);
            if op == TokenKind::Plus {
                let scaled = if stride == 1 {
                    rreg
                } else {
                    let cs = self.emit_const_i64(stride);
                    let m = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Mul, m, rreg, cs, 0));
                    m
                };
                let dst = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Add, dst, lreg, scaled, 0));
                return Ok((dst, lty.clone()));
            } else if op == TokenKind::Minus {
                if matches!(rty, ValType::Ptr(_)) {
                    let diff = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Sub, diff, lreg, rreg, 0));
                    if stride == 1 {
                        return Ok((diff, ValType::I64));
                    }
                    let cs = self.emit_const_i64(stride);
                    let q = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Div, q, diff, cs, 0));
                    return Ok((q, ValType::I64));
                } else {
                    let scaled = if stride == 1 {
                        rreg
                    } else {
                        let cs = self.emit_const_i64(stride);
                        let m = self.alloc_reg();
                        self.emit(IrInst::new(IrOp::Mul, m, rreg, cs, 0));
                        m
                    };
                    let dst = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Sub, dst, lreg, scaled, 0));
                    return Ok((dst, lty.clone()));
                }
            }
        }

        // IEEE-754 double arithmetic & comparisons
        if lty.is_f64() || rty.is_f64() {
            let lf = self.convert_reg(lreg, lty, &ValType::F64);
            let rf = self.convert_reg(rreg, rty, &ValType::F64);
            match op {
                TokenKind::Plus => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FAdd64, d, lf, rf, 0));
                    return Ok((d, ValType::F64));
                }
                TokenKind::Minus => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FSub64, d, lf, rf, 0));
                    return Ok((d, ValType::F64));
                }
                TokenKind::Star => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FMul64, d, lf, rf, 0));
                    return Ok((d, ValType::F64));
                }
                TokenKind::Slash => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FDiv64, d, lf, rf, 0));
                    return Ok((d, ValType::F64));
                }
                TokenKind::Lt => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, d, lf, rf, 0));
                    return Ok((d, ValType::I64));
                }
                TokenKind::Gt => {
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, d, rf, lf, 0));
                    return Ok((d, ValType::I64));
                }
                TokenKind::Le => {
                    let gt = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, gt, rf, lf, 0));
                    let z = self.emit_const_i64(0);
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::CmpEq, d, gt, z, 0));
                    return Ok((d, ValType::I64));
                }
                TokenKind::Ge => {
                    let lt = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, lt, lf, rf, 0));
                    let z = self.emit_const_i64(0);
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::CmpEq, d, lt, z, 0));
                    return Ok((d, ValType::I64));
                }
                TokenKind::EqEq => {
                    let lt1 = self.alloc_reg();
                    let lt2 = self.alloc_reg();
                    let any = self.alloc_reg();
                    let z = self.emit_const_i64(0);
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, lt1, lf, rf, 0));
                    self.emit(IrInst::new(IrOp::FCmpLt64, lt2, rf, lf, 0));
                    self.emit(IrInst::new(IrOp::BitOr, any, lt1, lt2, 0));
                    self.emit(IrInst::new(IrOp::CmpEq, d, any, z, 0));
                    return Ok((d, ValType::I64));
                }
                TokenKind::NotEq => {
                    let lt1 = self.alloc_reg();
                    let lt2 = self.alloc_reg();
                    let d = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::FCmpLt64, lt1, lf, rf, 0));
                    self.emit(IrInst::new(IrOp::FCmpLt64, lt2, rf, lf, 0));
                    self.emit(IrInst::new(IrOp::BitOr, d, lt1, lt2, 0));
                    return Ok((d, ValType::I64));
                }
                _ => {}
            }
        }

        // Integer / pointer operations
        let ir_op = match op {
            TokenKind::Plus => IrOp::Add,
            TokenKind::Minus => IrOp::Sub,
            TokenKind::Star => IrOp::Mul,
            TokenKind::Slash => IrOp::Div,
            TokenKind::Percent => IrOp::Rem,
            TokenKind::Amp => IrOp::BitAnd,
            TokenKind::Pipe => IrOp::BitOr,
            TokenKind::Caret => IrOp::BitXor,
            TokenKind::Shl => IrOp::Shl,
            TokenKind::Shr => IrOp::Shr,
            TokenKind::EqEq => IrOp::CmpEq,
            TokenKind::NotEq => IrOp::CmpNe,
            TokenKind::Lt => IrOp::CmpLt,
            TokenKind::Le => IrOp::CmpLe,
            TokenKind::Gt => IrOp::CmpGt,
            TokenKind::Ge => IrOp::CmpGe,
            _ => {
                return Err(format!("in '{}': unsupported binary operator {:?}", self.task.name, op));
            }
        };
        let dst = self.alloc_reg();
        self.emit(IrInst::new(ir_op, dst, lreg, rreg, 0));
        Ok((dst, ValType::I64))
    }

    fn parse_unary(&mut self) -> Result<ExprVal, String> {
        let k = self.peek();

        // Prefix `-`
        if k == TokenKind::Minus as u16 {
            self.pos += 1;
            let v = self.parse_unary()?;
            if v.ty.is_f64() {
                let z = self.emit_const_f64(0.0);
                let d = self.alloc_reg();
                self.emit(IrInst::new(IrOp::FSub64, d, z, v.reg, 0));
                return Ok(ExprVal { reg: d, ty: ValType::F64, lvalue: None });
            } else {
                let d = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Neg, d, v.reg, 0, 0));
                return Ok(ExprVal { reg: d, ty: ValType::I64, lvalue: None });
            }
        }

        // Prefix `+`
        if k == TokenKind::Plus as u16 {
            self.pos += 1;
            return self.parse_unary();
        }

        // Prefix `!`
        if k == TokenKind::Bang as u16 {
            self.pos += 1;
            let v = self.parse_unary()?;
            let c = self.to_cond_i64(v.reg, &v.ty);
            let z = self.emit_const_i64(0);
            let d = self.alloc_reg();
            self.emit(IrInst::new(IrOp::CmpEq, d, c, z, 0));
            return Ok(ExprVal { reg: d, ty: ValType::I64, lvalue: None });
        }

        // Prefix `~`
        if k == TokenKind::Tilde as u16 {
            self.pos += 1;
            let v = self.parse_unary()?;
            let all1 = self.emit_const_i64(-1);
            let d = self.alloc_reg();
            self.emit(IrInst::new(IrOp::BitXor, d, v.reg, all1, 0));
            return Ok(ExprVal { reg: d, ty: ValType::I64, lvalue: None });
        }

        // Prefix `++` / `--`
        if k == TokenKind::PlusPlus as u16 || k == TokenKind::MinusMinus as u16 {
            let is_inc = k == TokenKind::PlusPlus as u16;
            self.pos += 1;
            let v = self.parse_unary()?;
            let lv = v.lvalue.ok_or_else(|| {
                format!("in '{}': prefix ++/-- requires lvalue", self.task.name)
            })?;
            let (cur, ty) = self.load_lvalue(&lv);
            let step_op = if is_inc { TokenKind::Plus } else { TokenKind::Minus };
            let one = if ty.is_f64() {
                self.emit_const_f64(1.0)
            } else {
                self.emit_const_i64(1)
            };
            let one_ty = if ty.is_f64() { ValType::F64 } else { ValType::I64 };
            let (updated, upd_ty) = self.emit_binary_op(step_op, cur, &ty, one, &one_ty)?;
            let stored = self.store_lvalue(&lv, updated, &upd_ty);
            return Ok(ExprVal { reg: stored, ty: upd_ty, lvalue: Some(lv) });
        }

        // Dereference `*expr`
        if k == TokenKind::Star as u16 {
            self.pos += 1;
            let ptr = self.parse_unary()?;
            let elem = match &ptr.ty {
                ValType::Ptr(e) => (**e).clone(),
                _ => ElemType::I64,
            };
            if let ElemType::Struct(sname) = elem {
                return Ok(ExprVal {
                    reg: ptr.reg,
                    ty: ValType::Ptr(Box::new(ElemType::Struct(sname))),
                    lvalue: None,
                });
            }
            let lv = self.elem_lvalue(ptr.reg, None, &elem);
            let (val_reg, val_ty) = self.load_lvalue(&lv);
            return Ok(ExprVal {
                reg: val_reg,
                ty: val_ty,
                lvalue: Some(lv),
            });
        }

        // Address-of `&expr`
        if k == TokenKind::Amp as u16 {
            self.pos += 1;
            let inner = self.parse_unary()?;
            match inner.lvalue {
                Some(LValue::Mem64 { base, idx, ty }) => {
                    let c8 = self.emit_const_i64(8);
                    let off = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Mul, off, idx, c8, 0));
                    let addr = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Add, addr, base, off, 0));
                    return Ok(ExprVal {
                        reg: addr,
                        ty: ValType::Ptr(Box::new(ty.as_elem_type())),
                        lvalue: None,
                    });
                }
                Some(LValue::Mem32 { addr }) => {
                    return Ok(ExprVal {
                        reg: addr,
                        ty: ValType::Ptr(Box::new(ElemType::I32)),
                        lvalue: None,
                    });
                }
                Some(LValue::Mem8 { addr }) => {
                    return Ok(ExprVal {
                        reg: addr,
                        ty: ValType::Ptr(Box::new(ElemType::U8)),
                        lvalue: None,
                    });
                }
                _ => {
                    return Ok(ExprVal {
                        reg: inner.reg,
                        ty: ValType::Ptr(Box::new(inner.ty.as_elem_type())),
                        lvalue: None,
                    });
                }
            }
        }

        // `sizeof(...)`
        if k == TokenKind::KwSizeof as u16 {
            self.pos += 1;
            self.expect(TokenKind::LParen)?;
            let sz = if self.looks_like_var_decl() || self.peek() == TokenKind::Ident as u16 {
                let save = self.pos;
                if let Ok((base_ty, elem_ty, _)) = self.parse_local_type_base() {
                    let mut is_ptr = false;
                    while self.peek() == TokenKind::Star as u16
                        || self.peek() == TokenKind::Amp as u16
                    {
                        is_ptr = true;
                        self.pos += 1;
                    }
                    if self.peek() == TokenKind::RParen as u16 {
                        if is_ptr {
                            8
                        } else {
                            let _ = base_ty;
                            self.ctx.elem_size(&elem_ty)
                        }
                    } else {
                        self.pos = save;
                        let ev = self.parse_expr()?;
                        self.ctx.elem_size(&ev.ty.as_elem_type())
                    }
                } else {
                    self.pos = save;
                    let ev = self.parse_expr()?;
                    self.ctx.elem_size(&ev.ty.as_elem_type())
                }
            } else {
                let ev = self.parse_expr()?;
                self.ctx.elem_size(&ev.ty.as_elem_type())
            };
            self.expect(TokenKind::RParen)?;
            let r = self.emit_const_i64(sz);
            return Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None });
        }

        // C++ `static_cast<T>(expr)` / `reinterpret_cast<T>(expr)`
        if k == TokenKind::Ident as u16
            && matches!(self.str_at(self.pos), "static_cast" | "reinterpret_cast" | "const_cast")
            && self.kind_at(self.pos + 1) == TokenKind::Lt as u16
        {
            self.pos += 2; // consume cast name and `<`
            let (mut target_ty, base_elem, _) = self.parse_local_type_base()?;
            while self.peek() == TokenKind::Star as u16 || self.peek() == TokenKind::Amp as u16 {
                self.pos += 1;
                target_ty = ValType::Ptr(Box::new(base_elem.clone()));
            }
            self.expect(TokenKind::Gt)?;
            self.expect(TokenKind::LParen)?;
            let inner = self.parse_expr()?;
            self.expect(TokenKind::RParen)?;
            let reg = self.convert_reg(inner.reg, &inner.ty, &target_ty);
            return Ok(ExprVal { reg, ty: target_ty, lvalue: None });
        }

        // C-style cast `(Type)expr`
        if k == TokenKind::LParen as u16 {
            if let Some(cast_ty) = self.try_parse_c_cast() {
                let inner = self.parse_unary()?;
                let reg = self.convert_reg(inner.reg, &inner.ty, &cast_ty);
                return Ok(ExprVal { reg, ty: cast_ty, lvalue: None });
            }
        }

        // Functional cast `double(expr)`, `int64_t(expr)`, `int(expr)`
        if matches!(
            k,
            x if x == TokenKind::KwDouble as u16
                || x == TokenKind::KwFloat as u16
                || x == TokenKind::KwInt64 as u16
                || x == TokenKind::KwUint64 as u16
                || x == TokenKind::KwInt32 as u16
                || x == TokenKind::KwUint32 as u16
                || x == TokenKind::KwUint8 as u16
                || x == TokenKind::KwInt as u16
                || x == TokenKind::KwBool as u16
                || x == TokenKind::KwSizeT as u16
        ) && self.kind_at(self.pos + 1) == TokenKind::LParen as u16
        {
            let target_ty = if k == TokenKind::KwDouble as u16 || k == TokenKind::KwFloat as u16 {
                ValType::F64
            } else {
                ValType::I64
            };
            self.pos += 2;
            let inner = self.parse_expr()?;
            self.expect(TokenKind::RParen)?;
            let reg = self.convert_reg(inner.reg, &inner.ty, &target_ty);
            return Ok(ExprVal { reg, ty: target_ty, lvalue: None });
        }

        // Functional cast on a substituted template type parameter `T(expr)`
        if k == TokenKind::Ident as u16 && self.kind_at(self.pos + 1) == TokenKind::LParen as u16 {
            let ident = self.str_at(self.pos);
            if let Some((target_ty, _, _)) = self.task.type_subst.get(ident).cloned() {
                self.pos += 2;
                let inner = self.parse_expr()?;
                self.expect(TokenKind::RParen)?;
                let reg = self.convert_reg(inner.reg, &inner.ty, &target_ty);
                return Ok(ExprVal { reg, ty: target_ty, lvalue: None });
            }
        }

        self.parse_postfix()
    }

    fn try_parse_c_cast(&mut self) -> Option<ValType> {
        let save = self.pos;
        if self.peek() != TokenKind::LParen as u16 {
            return None;
        }
        self.pos += 1;
        // Must start with a type keyword or known struct/alias/template type param
        let next = self.peek();
        let is_kw_type = matches!(
            next,
            x if x == TokenKind::KwConst as u16
                || x == TokenKind::KwBool as u16
                || x == TokenKind::KwChar as u16
                || x == TokenKind::KwShort as u16
                || x == TokenKind::KwInt as u16
                || x == TokenKind::KwLong as u16
                || x == TokenKind::KwUnsigned as u16
                || x == TokenKind::KwSigned as u16
                || x == TokenKind::KwFloat as u16
                || x == TokenKind::KwDouble as u16
                || x == TokenKind::KwInt64 as u16
                || x == TokenKind::KwUint64 as u16
                || x == TokenKind::KwInt32 as u16
                || x == TokenKind::KwUint32 as u16
                || x == TokenKind::KwUint8 as u16
                || x == TokenKind::KwSizeT as u16
                || x == TokenKind::KwVoid as u16
        );
        let is_known_ident = next == TokenKind::Ident as u16 && {
            let name = self.str_at(self.pos);
            self.task.type_subst.contains_key(name)
                || self
                    .ctx
                    .resolve_struct(name, &self.task.enclosing_ns)
                    .is_some()
                || self.ctx.type_aliases.contains_key(name)
        };
        if !is_kw_type && !is_known_ident {
            self.pos = save;
            return None;
        }

        let Ok((mut ty, elem, _)) = self.parse_local_type_base() else {
            self.pos = save;
            return None;
        };
        while self.peek() == TokenKind::Star as u16 || self.peek() == TokenKind::KwConst as u16 {
            if self.peek() == TokenKind::Star as u16 {
                ty = ValType::Ptr(Box::new(elem.clone()));
            }
            self.pos += 1;
        }
        if self.peek() == TokenKind::RParen as u16 {
            self.pos += 1;
            Some(ty)
        } else {
            self.pos = save;
            None
        }
    }

    fn parse_postfix(&mut self) -> Result<ExprVal, String> {
        let mut expr = self.parse_primary()?;

        loop {
            let k = self.peek();

            // Subscript `base[idx]`
            if k == TokenKind::LBracket as u16 {
                self.pos += 1;
                let idx = self.parse_comma_expr()?;
                self.expect(TokenKind::RBracket)?;
                let idx_reg = self.convert_reg(idx.reg, &idx.ty, &ValType::I64);
                let elem = match &expr.ty {
                    ValType::Ptr(e) => (**e).clone(),
                    _ => ElemType::I64,
                };
                if let ElemType::Struct(sname) = elem {
                    let ssz = self.ctx.elem_size(&ElemType::Struct(sname.clone()));
                    let csz = self.emit_const_i64(ssz);
                    let off = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Mul, off, idx_reg, csz, 0));
                    let elem_ptr = self.alloc_reg();
                    self.emit(IrInst::new(IrOp::Add, elem_ptr, expr.reg, off, 0));
                    expr = ExprVal {
                        reg: elem_ptr,
                        ty: ValType::Ptr(Box::new(ElemType::Struct(sname))),
                        lvalue: None,
                    };
                } else {
                    let lv = self.elem_lvalue(expr.reg, Some(idx_reg), &elem);
                    let (val_reg, val_ty) = self.load_lvalue(&lv);
                    expr = ExprVal {
                        reg: val_reg,
                        ty: val_ty,
                        lvalue: Some(lv),
                    };
                }
                continue;
            }

            // Member access `obj.member` or `ptr->member` (fields & methods!)
            if k == TokenKind::Dot as u16 || k == TokenKind::Arrow as u16 {
                self.pos += 1;
                if self.peek() != TokenKind::Ident as u16 {
                    return Err(format!(
                        "in '{}': expected member name after '.'/'->'",
                        self.task.name
                    ));
                }
                let member = self.str_at(self.pos).to_string();
                self.pos += 1;

                let struct_name = match &expr.ty {
                    ValType::Ptr(elem) => match &**elem {
                        ElemType::Struct(s) => Some(s.clone()),
                        _ => None,
                    },
                    ValType::Struct(s) => Some(s.clone()),
                    _ => None,
                };

                // Check if method call `obj.method(args...)` / `ptr->method(args...)`
                if self.peek() == TokenKind::LParen as u16 {
                    let sname = struct_name.ok_or_else(|| {
                        format!(
                            "in '{}': method call '.{}()' on non-struct type {:?}",
                            self.task.name, member, expr.ty
                        )
                    })?;
                    let full_method = format!("{}__{}", sname, member);
                    let sig = self
                        .ctx
                        .funcs
                        .get(&full_method)
                        .cloned()
                        .ok_or_else(|| {
                            format!(
                                "in '{}': unknown method '{}::{}'",
                                self.task.name, sname, member
                            )
                        })?;
                    let explicit_args = self.parse_call_args()?;
                    let mut all_args = Vec::with_capacity(explicit_args.len() + 1);
                    all_args.push(ExprVal {
                        reg: expr.reg,
                        ty: ValType::Ptr(Box::new(ElemType::Struct(sname))),
                        lvalue: None,
                    });
                    all_args.extend(explicit_args);
                    expr = self.emit_call(&sig, &all_args);
                    continue;
                }

                // Field access
                let sname = struct_name.ok_or_else(|| {
                    format!(
                        "in '{}': field access '.{}' on non-struct type {:?}",
                        self.task.name, member, expr.ty
                    )
                })?;

                // Check if `expr` is a local SROA struct variable
                if let ValType::Struct(_) = &expr.ty {
                    if let Some(sroa_field) = self.find_sroa_field_by_reg(expr.reg, &member) {
                        let (freg, fty) = sroa_field;
                        expr = ExprVal {
                            reg: freg,
                            ty: fty.clone(),
                            lvalue: Some(LValue::Var { reg: freg, ty: fty }),
                        };
                        continue;
                    }
                }

                let st_info = self.ctx.structs.get(&sname).ok_or_else(|| {
                    format!("in '{}': unknown struct '{}'", self.task.name, sname)
                })?;
                let field = st_info.find_field(&member).cloned().ok_or_else(|| {
                    format!(
                        "in '{}': struct '{}' has no field '{}'",
                        self.task.name, sname, member
                    )
                })?;
                let lv = self.field_lvalue(expr.reg, &field);
                let (val_reg, val_ty) = self.load_lvalue(&lv);
                expr = ExprVal {
                    reg: val_reg,
                    ty: val_ty,
                    lvalue: Some(lv),
                };
                continue;
            }

            // Postfix `++` / `--`
            if k == TokenKind::PlusPlus as u16 || k == TokenKind::MinusMinus as u16 {
                let is_inc = k == TokenKind::PlusPlus as u16;
                self.pos += 1;
                let lv = expr.lvalue.ok_or_else(|| {
                    format!("in '{}': postfix ++/-- requires lvalue", self.task.name)
                })?;
                let (cur, ty) = self.load_lvalue(&lv);
                // Snapshot old value before modifying variable/memory!
                let old_reg = self.alloc_reg();
                self.emit(IrInst::new(IrOp::Copy, old_reg, cur, 0, 0));

                let step_op = if is_inc { TokenKind::Plus } else { TokenKind::Minus };
                let one = if ty.is_f64() {
                    self.emit_const_f64(1.0)
                } else {
                    self.emit_const_i64(1)
                };
                let one_ty = if ty.is_f64() { ValType::F64 } else { ValType::I64 };
                let (updated, upd_ty) = self.emit_binary_op(step_op, cur, &ty, one, &one_ty)?;
                let _ = self.store_lvalue(&lv, updated, &upd_ty);
                expr = ExprVal {
                    reg: old_reg,
                    ty,
                    lvalue: None,
                };
                continue;
            }

            break;
        }

        Ok(expr)
    }

    fn find_sroa_field_by_reg(&self, dummy_reg: u16, field: &str) -> Option<(u16, ValType)> {
        for scope in self.scopes.iter().rev() {
            for v in scope.values() {
                if v.reg == dummy_reg {
                    if let Some(ref map) = v.sroa_fields {
                        return map.get(field).cloned();
                    }
                }
            }
        }
        None
    }

    fn parse_call_args(&mut self) -> Result<Vec<ExprVal>, String> {
        self.expect(TokenKind::LParen)?;
        let mut args = Vec::new();
        while self.pos < self.end && self.peek() != TokenKind::RParen as u16 {
            args.push(self.parse_expr()?);
            if self.peek() == TokenKind::Comma as u16 {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(args)
    }

    fn emit_call(&mut self, sig: &FuncSig, args: &[ExprVal]) -> ExprVal {
        // Convert each argument to the callee parameter's expected type (and pass address for `T&`)
        let mut staged_regs = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let reg = if let Some(ps) = sig.params.get(i) {
                if ps.is_ref && !matches!(arg.ty, ValType::Ptr(_)) {
                    self.lvalue_addr_reg(arg)
                } else {
                    self.convert_reg(arg.reg, &arg.ty, &ps.ty)
                }
            } else {
                arg.reg
            };
            staged_regs.push(reg);
        }

        // Emit all `Arg` instructions contiguously right before `Call` so nested calls never clobber ABI arg regs!
        for (i, &r) in staged_regs.iter().enumerate() {
            self.emit(IrInst::new(IrOp::Arg, 0, r, 0, i as i64));
        }
        let dst = self.alloc_reg();
        self.emit(IrInst::new(IrOp::Call, dst, 0, 0, sig.index as i64));
        if sig.ret_is_ref {
            if let ValType::Ptr(ref elem) = sig.ret_ty {
                if !matches!(**elem, ElemType::Struct(_)) {
                    let lv = self.elem_lvalue(dst, None, elem);
                    let (val_reg, val_ty) = self.load_lvalue(&lv);
                    return ExprVal {
                        reg: val_reg,
                        ty: val_ty,
                        lvalue: Some(lv),
                    };
                }
            }
        }
        ExprVal {
            reg: dst,
            ty: sig.ret_ty.clone(),
            lvalue: None,
        }
    }

    fn try_parse_local_type_arg(&mut self) -> Option<(ValType, ElemType)> {
        let save = self.pos;
        let Ok((mut vt, mut et, _)) = self.parse_local_type_base() else {
            self.pos = save;
            return None;
        };
        while self.pos < self.end {
            let k = self.peek();
            if k == TokenKind::KwConst as u16 {
                self.pos += 1;
            } else if k == TokenKind::Star as u16 || k == TokenKind::Amp as u16 {
                self.pos += 1;
                vt = ValType::Ptr(Box::new(et.clone()));
                et = ElemType::I64;
            } else {
                break;
            }
        }
        Some((vt, et))
    }

    fn parse_primary(&mut self) -> Result<ExprVal, String> {
        let k = self.peek();

        // Integer literal
        if k == TokenKind::IntLit as u16 {
            let v = parse_int_literal(self.slice_at(self.pos));
            self.pos += 1;
            let r = self.emit_const_i64(v);
            return Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None });
        }

        // Float literal
        if k == TokenKind::FloatLit as u16 {
            let v = parse_float_literal(self.slice_at(self.pos));
            self.pos += 1;
            let r = self.emit_const_f64(v);
            return Ok(ExprVal { reg: r, ty: ValType::F64, lvalue: None });
        }

        // Char literal
        if k == TokenKind::CharLit as u16 {
            let v = parse_char_literal(self.slice_at(self.pos));
            self.pos += 1;
            let r = self.emit_const_i64(v);
            return Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None });
        }

        // Bool literals
        if k == TokenKind::KwTrue as u16 {
            self.pos += 1;
            let r = self.emit_const_i64(1);
            return Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None });
        }
        if k == TokenKind::KwFalse as u16 || k == TokenKind::KwNullptr as u16 {
            self.pos += 1;
            let r = self.emit_const_i64(0);
            return Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None });
        }

        // `this`
        if k == TokenKind::KwThis as u16 {
            self.pos += 1;
            let var = self.lookup_var("this").ok_or_else(|| {
                format!("in '{}': 'this' used outside member method", self.task.name)
            })?;
            return Ok(ExprVal {
                reg: var.reg,
                ty: var.ty,
                lvalue: None,
            });
        }

        // Parenthesized expression
        if k == TokenKind::LParen as u16 {
            self.pos += 1;
            let inner = self.parse_comma_expr()?;
            self.expect(TokenKind::RParen)?;
            return Ok(inner);
        }

        // Identifier (or qualified `ns::ident` / `Class::static_fn`)
        if k == TokenKind::Ident as u16 {
            let mut parts = vec![self.str_at(self.pos).to_string()];
            self.pos += 1;
            while self.pos + 1 < self.end
                && self.peek() == TokenKind::ColonColon as u16
                && self.kind_at(self.pos + 1) == TokenKind::Ident as u16
            {
                self.pos += 1;
                parts.push(self.str_at(self.pos).to_string());
                self.pos += 1;
            }
            let flat_name = parts.join("__");

            // Explicit template call `name<TypeArg, ...>(args...)`
            if self.peek() == TokenKind::Lt as u16 {
                if let Some(tpl) = self
                    .ctx
                    .resolve_template(&flat_name, &self.task.enclosing_ns)
                    .cloned()
                {
                    let save = self.pos;
                    self.pos += 1; // consume `<`
                    let mut suffixes = Vec::with_capacity(tpl.type_params.len());
                    let mut ok = true;
                    for ti in 0..tpl.type_params.len() {
                        if ti > 0 {
                            if self.peek() == TokenKind::Comma as u16 {
                                self.pos += 1;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if let Some((vt, et)) = self.try_parse_local_type_arg() {
                            suffixes.push(type_arg_suffix(&vt, &et));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && self.peek() == TokenKind::Gt as u16 {
                        self.pos += 1; // consume `>`
                        if self.peek() == TokenKind::LParen as u16 {
                            let mono_name = format!("{}__{}", tpl.name, suffixes.join("__"));
                            let sig = self.ctx.funcs.get(&mono_name).cloned().ok_or_else(|| {
                                format!(
                                    "in '{}': template instantiation '{}' not found",
                                    self.task.name, mono_name
                                )
                            })?;
                            let args = self.parse_call_args()?;
                            return Ok(self.emit_call(&sig, &args));
                        }
                    }
                    self.pos = save;
                }
            }

            // Direct function call `name(...)` or `ns::name(...)` or implicit `this->method(...)`
            if self.peek() == TokenKind::LParen as u16 {
                // 1. If inside a struct method and unqualified name matches a method of enclosing struct
                if parts.len() == 1 {
                    if let Some(ref st_name) = self.task.enclosing_struct {
                        let mname = format!("{}__{}", st_name, parts[0]);
                        if let Some(sig) = self.ctx.funcs.get(&mname).cloned() {
                            let explicit_args = self.parse_call_args()?;
                            let is_instance = sig
                                .params
                                .first()
                                .map_or(false, |p| p.name == "this");
                            if is_instance {
                                let this_var = self.lookup_var("this").ok_or_else(|| {
                                    format!("in '{}': missing 'this' for method call", self.task.name)
                                })?;
                                let mut all = Vec::with_capacity(explicit_args.len() + 1);
                                all.push(ExprVal {
                                    reg: this_var.reg,
                                    ty: this_var.ty,
                                    lvalue: None,
                                });
                                all.extend(explicit_args);
                                return Ok(self.emit_call(&sig, &all));
                            } else {
                                return Ok(self.emit_call(&sig, &explicit_args));
                            }
                        }
                    }
                }

                // 2. Free function or qualified function (`ns::fn` / `Class::static_fn`)
                let sig = self
                    .ctx
                    .resolve_func(&flat_name, &self.task.enclosing_ns)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "in '{}': call to undefined function '{}'",
                            self.task.name,
                            parts.join("::")
                        )
                    })?;
                let args = self.parse_call_args()?;
                return Ok(self.emit_call(&sig, &args));
            }

            // Unqualified local variable / parameter
            if parts.len() == 1 {
                if let Some(var) = self.lookup_var(&parts[0]) {
                    if var.is_ref {
                        // Reference variable: pointer is in `var.reg`
                        if let ValType::Ptr(ref elem) = var.ty {
                            if let ElemType::Struct(ref sname) = **elem {
                                return Ok(ExprVal {
                                    reg: var.reg,
                                    ty: ValType::Ptr(Box::new(ElemType::Struct(sname.clone()))),
                                    lvalue: None,
                                });
                            }
                            let lv = self.elem_lvalue(var.reg, None, elem);
                            let (val_reg, val_ty) = self.load_lvalue(&lv);
                            return Ok(ExprVal {
                                reg: val_reg,
                                ty: val_ty,
                                lvalue: Some(lv),
                            });
                        }
                    }
                    let lv = if var.sroa_fields.is_some() {
                        None
                    } else {
                        Some(LValue::Var {
                            reg: var.reg,
                            ty: var.ty.clone(),
                        })
                    };
                    return Ok(ExprVal {
                        reg: var.reg,
                        ty: var.ty,
                        lvalue: lv,
                    });
                }

                // Implicit `this->field` inside member methods
                if let Some(ref st_name) = self.task.enclosing_struct {
                    if let Some(st_info) = self.ctx.structs.get(st_name) {
                        if let Some(field) = st_info.find_field(&parts[0]).cloned() {
                            let this_var = self.lookup_var("this").ok_or_else(|| {
                                format!("in '{}': missing 'this' pointer", self.task.name)
                            })?;
                            let lv = self.field_lvalue(this_var.reg, &field);
                            let (val_reg, val_ty) = self.load_lvalue(&lv);
                            return Ok(ExprVal {
                                reg: val_reg,
                                ty: val_ty,
                                lvalue: Some(lv),
                            });
                        }
                    }
                }
            }

            // Global `constexpr`/`const` scalar constant
            if let Some(cv) = self.ctx.resolve_const(&flat_name, &self.task.enclosing_ns) {
                return match cv {
                    ConstVal::I64(v) => {
                        let r = self.emit_const_i64(v);
                        Ok(ExprVal { reg: r, ty: ValType::I64, lvalue: None })
                    }
                    ConstVal::F64(v) => {
                        let r = self.emit_const_f64(v);
                        Ok(ExprVal { reg: r, ty: ValType::F64, lvalue: None })
                    }
                };
            }

            return Err(format!(
                "in '{}': undefined identifier '{}'",
                self.task.name,
                parts.join("::")
            ));
        }

        Err(format!(
            "in '{}': unexpected token '{}' (kind {}) in expression",
            self.task.name,
            self.str_at(self.pos),
            k
        ))
    }
}

// ============================================================================
// Literal parsing helpers
// ============================================================================

fn parse_int_literal(slice: &[u8]) -> i64 {
    let s = std::str::from_utf8(slice).unwrap_or("0");
    let clean: String = s.chars().filter(|&c| c != '\'').collect();
    let trimmed = clean.trim_end_matches(|c: char| matches!(c, 'u' | 'U' | 'l' | 'L'));
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map(|v| v as i64).unwrap_or(0)
    } else if let Some(bin) = trimmed.strip_prefix("0b").or_else(|| trimmed.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).map(|v| v as i64).unwrap_or(0)
    } else if trimmed.len() > 1 && trimmed.starts_with('0') {
        u64::from_str_radix(&trimmed[1..], 8).map(|v| v as i64).unwrap_or(0)
    } else {
        trimmed
            .parse::<u64>()
            .map(|v| v as i64)
            .or_else(|_| trimmed.parse::<i64>())
            .unwrap_or(0)
    }
}

fn parse_float_literal(slice: &[u8]) -> f64 {
    let s = std::str::from_utf8(slice).unwrap_or("0.0");
    let clean: String = s.chars().filter(|&c| c != '\'').collect();
    let trimmed = clean.trim_end_matches(|c: char| matches!(c, 'f' | 'F' | 'l' | 'L'));
    trimmed.parse::<f64>().unwrap_or(0.0)
}

fn parse_char_literal(slice: &[u8]) -> i64 {
    if slice.len() < 3 || slice[0] != b'\'' {
        return 0;
    }
    let inner = &slice[1..slice.len().saturating_sub(1)];
    if inner.is_empty() {
        return 0;
    }
    if inner[0] == b'\\' && inner.len() >= 2 {
        match inner[1] {
            b'n' => b'\n' as i64,
            b'r' => b'\r' as i64,
            b't' => b'\t' as i64,
            b'0' => 0,
            b'\\' => b'\\' as i64,
            b'\'' => b'\'' as i64,
            b'"' => b'"' as i64,
            b'x' => {
                let hex = std::str::from_utf8(&inner[2..]).unwrap_or("0");
                i64::from_str_radix(hex, 16).unwrap_or(0)
            }
            other => other as i64,
        }
    } else {
        inner[0] as i64
    }
}

// ============================================================================
// Unit tests (including an in-test IR interpreter to verify exact runtime results!)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple reference IR interpreter to verify semantic correctness of lowered IR.
    fn eval_ir(module: &IrModule, func_name: &str, args: &[i64], mem: &mut [u8]) -> i64 {
        let fidx = module
            .func_names
            .iter()
            .position(|n| n == func_name)
            .unwrap_or_else(|| panic!("function '{}' not found", func_name));
        eval_func(module, fidx, args, mem)
    }

    fn eval_func(module: &IrModule, fidx: usize, args: &[i64], mem: &mut [u8]) -> i64 {
        let hdr = module.funcs[fidx];
        let start = hdr.inst_offset as usize;
        let insts = &module.insts[start..start + hdr.inst_count as usize];

        let mut regs = vec![0i64; hdr.reg_count as usize + 1];
        let mut label_pos = HashMap::new();
        for (pc, ins) in insts.iter().enumerate() {
            if ins.op == IrOp::Label as u16 {
                label_pos.insert(ins.imm, pc);
            }
        }

        let mut staged_args = [0i64; 8];
        let mut pc = 0usize;
        while pc < insts.len() {
            let ins = insts[pc];
            let d = ins.dst as usize;
            let l = ins.lhs as usize;
            let r = ins.rhs as usize;
            match ins.op {
                x if x == IrOp::Nop as u16 || x == IrOp::Label as u16 => {}
                x if x == IrOp::ConstI64 as u16 => regs[d] = ins.imm,
                x if x == IrOp::Copy as u16 => regs[d] = regs[l],
                x if x == IrOp::Add as u16 => regs[d] = regs[l].wrapping_add(regs[r]),
                x if x == IrOp::Sub as u16 => regs[d] = regs[l].wrapping_sub(regs[r]),
                x if x == IrOp::Mul as u16 => regs[d] = regs[l].wrapping_mul(regs[r]),
                x if x == IrOp::Div as u16 => regs[d] = regs[l].wrapping_div(regs[r]),
                x if x == IrOp::Rem as u16 => regs[d] = regs[l].wrapping_rem(regs[r]),
                x if x == IrOp::BitAnd as u16 => regs[d] = regs[l] & regs[r],
                x if x == IrOp::BitOr as u16 => regs[d] = regs[l] | regs[r],
                x if x == IrOp::BitXor as u16 => regs[d] = regs[l] ^ regs[r],
                x if x == IrOp::Shl as u16 => regs[d] = regs[l].wrapping_shl(regs[r] as u32),
                x if x == IrOp::Shr as u16 => regs[d] = regs[l].wrapping_shr(regs[r] as u32),
                x if x == IrOp::Neg as u16 => regs[d] = regs[l].wrapping_neg(),
                x if x == IrOp::CmpEq as u16 => regs[d] = i64::from(regs[l] == regs[r]),
                x if x == IrOp::CmpNe as u16 => regs[d] = i64::from(regs[l] != regs[r]),
                x if x == IrOp::CmpLt as u16 => regs[d] = i64::from(regs[l] < regs[r]),
                x if x == IrOp::CmpLe as u16 => regs[d] = i64::from(regs[l] <= regs[r]),
                x if x == IrOp::CmpGt as u16 => regs[d] = i64::from(regs[l] > regs[r]),
                x if x == IrOp::CmpGe as u16 => regs[d] = i64::from(regs[l] >= regs[r]),
                x if x == IrOp::Jmp as u16 => {
                    pc = label_pos[&ins.imm];
                    continue;
                }
                x if x == IrOp::BrIfZero as u16 => {
                    if regs[l] == 0 {
                        pc = label_pos[&ins.imm];
                        continue;
                    }
                }
                x if x == IrOp::Ret as u16 => return regs[l],
                x if x == IrOp::Param as u16 => regs[d] = args[ins.imm as usize],
                x if x == IrOp::Arg as u16 => staged_args[ins.imm as usize] = regs[l],
                x if x == IrOp::Call as u16 => {
                    let callee = ins.imm as usize;
                    let n_params = module.funcs[callee].param_count as usize;
                    regs[d] = eval_func(module, callee, &staged_args[..n_params], mem);
                }
                x if x == IrOp::Load64 as u16 => {
                    let addr = (regs[l] + regs[r] * 8) as usize;
                    regs[d] = i64::from_le_bytes(mem[addr..addr + 8].try_into().unwrap());
                }
                x if x == IrOp::Store64 as u16 => {
                    let addr = (regs[l] + regs[r] * 8) as usize;
                    mem[addr..addr + 8].copy_from_slice(&regs[d].to_le_bytes());
                }
                x if x == IrOp::Load32 as u16 => {
                    let addr = regs[l] as usize;
                    regs[d] = u32::from_le_bytes(mem[addr..addr + 4].try_into().unwrap()) as i64;
                }
                x if x == IrOp::Store32 as u16 => {
                    let addr = regs[l] as usize;
                    mem[addr..addr + 4].copy_from_slice(&(regs[r] as u32).to_le_bytes());
                }
                x if x == IrOp::Load8 as u16 => {
                    let addr = regs[l] as usize;
                    regs[d] = mem[addr] as i64;
                }
                x if x == IrOp::Store8 as u16 => {
                    let addr = regs[l] as usize;
                    mem[addr] = regs[r] as u8;
                }
                x if x == IrOp::FAdd64 as u16 => {
                    let v = f64::from_bits(regs[l] as u64) + f64::from_bits(regs[r] as u64);
                    regs[d] = v.to_bits() as i64;
                }
                x if x == IrOp::FSub64 as u16 => {
                    let v = f64::from_bits(regs[l] as u64) - f64::from_bits(regs[r] as u64);
                    regs[d] = v.to_bits() as i64;
                }
                x if x == IrOp::FMul64 as u16 => {
                    let v = f64::from_bits(regs[l] as u64) * f64::from_bits(regs[r] as u64);
                    regs[d] = v.to_bits() as i64;
                }
                x if x == IrOp::FDiv64 as u16 => {
                    let v = f64::from_bits(regs[l] as u64) / f64::from_bits(regs[r] as u64);
                    regs[d] = v.to_bits() as i64;
                }
                x if x == IrOp::I64ToF64 as u16 => {
                    regs[d] = (regs[l] as f64).to_bits() as i64;
                }
                x if x == IrOp::F64ToI64 as u16 => {
                    regs[d] = f64::from_bits(regs[l] as u64) as i64;
                }
                x if x == IrOp::FCmpLt64 as u16 => {
                    let a = f64::from_bits(regs[l] as u64);
                    let b = f64::from_bits(regs[r] as u64);
                    regs[d] = i64::from(a < b);
                }
                x if x == IrOp::StackAddr as u16 => {
                    // Allocate stack frame in the upper half of `mem` so callers' lower buffers stay intact.
                    let stack_base = (mem.len() / 2) as i64;
                    regs[d] = stack_base + ins.imm;
                }
                other => panic!("unhandled IrOp {}", other),
            }
            pc += 1;
        }
        0
    }

    #[test]
    fn recursion_and_forward_calls() {
        let src = br#"
#include <cstdint>

extern "C" {
    int64_t fib_rec(int64_t n);

    int64_t entry(int64_t n) {
        return fib_rec(n);
    }

    int64_t fib_rec(int64_t n) {
        if (n <= 1) return n;
        return fib_rec(n - 1) + fib_rec(n - 2);
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert_eq!(ir.func_names, vec!["entry", "fib_rec"]);
        let mut mem = [0u8; 64];
        assert_eq!(eval_ir(&ir, "entry", &[10], &mut mem), 55);
    }

    #[test]
    fn struct_class_methods_this_and_namespaces() {
        let src = br#"
namespace geo {
    class Vec2 {
    public:
        int64_t x;
        int64_t y;

        int64_t dot(int64_t k) {
            return x * k + this->y;
        }

        void scale(int64_t f) {
            x = x * f;
            this->y *= f;
        }
    };

    int64_t run_ptr(Vec2* v, int64_t k) {
        v->scale(2);
        return v->dot(k);
    }

    int64_t run_ref(Vec2& v, int64_t k) {
        v.x += 1;
        return v.dot(k);
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert!(ir.func_names.contains(&"geo__Vec2__dot".to_string()));
        assert!(ir.func_names.contains(&"geo__Vec2__scale".to_string()));
        assert!(ir.func_names.contains(&"geo__run_ptr".to_string()));
        assert!(ir.func_names.contains(&"geo__run_ref".to_string()));

        // Place Vec2 { x = 3, y = 5 } at mem[0..16]
        let mut mem = [0u8; 64];
        mem[0..8].copy_from_slice(&3i64.to_le_bytes());
        mem[8..16].copy_from_slice(&5i64.to_le_bytes());

        // scale(2) -> x=6, y=10; dot(4) -> 6*4 + 10 = 34
        assert_eq!(eval_ir(&ir, "geo__run_ptr", &[0, 4], &mut mem), 34);
        // run_ref: x += 1 -> x=7, y=10; dot(3) -> 7*3 + 10 = 31
        assert_eq!(eval_ir(&ir, "geo__run_ref", &[0, 3], &mut mem), 31);
    }

    #[test]
    fn control_flow_loops_switch_ternary_and_incdec() {
        let src = br#"
extern "C" int64_t test_cf(int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (i == 3) continue;
        if (i == 7) break;
        sum += (i % 2 == 0) ? i : (i * 10);
    }
    int64_t d = 0;
    do {
        d++;
    } while (d < 4);
    int64_t sw = 0;
    switch (d) {
        case 1: sw = 100; break;
        case 4: sw += 10;
        case 5: sw += 5; break;
        default: sw = -1; break;
    }
    return sum + sw;
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        let mut mem = [0u8; 16];
        // i=0: +0, i=1: +10, i=2: +2, i=3: skip, i=4: +4, i=5: +50, i=6: +6, i=7: break => sum=72
        // d=4 => case 4 (+10) fallthrough case 5 (+5) => sw=15; total=87
        assert_eq!(eval_ir(&ir, "test_cf", &[10], &mut mem), 87);
    }

    #[test]
    fn pointers_64_32_8_and_double_math() {
        let src = br#"
extern "C" {
    int64_t ptr_ops(int64_t* a64, int32_t* a32, uint8_t* a8) {
        a64[1] = a64[0] + 5;
        a32[1] = a32[0] + 3;
        a8[2] = a8[0] + a8[1];
        return *a64 + a64[1] + a32[1] + a8[2];
    }

    int64_t double_math(int64_t n) {
        auto x = 1.5;
        double y = (double)n * x + 0.5;
        if (y < 10.0) {
            y = y / 2.0;
        }
        return (int64_t)y;
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        let mut mem = [0u8; 64];
        // a64 at 0: a64[0] = 100
        mem[0..8].copy_from_slice(&100i64.to_le_bytes());
        // a32 at 32: a32[0] = 20
        mem[32..36].copy_from_slice(&20u32.to_le_bytes());
        // a8 at 48: a8[0] = 7, a8[1] = 8
        mem[48] = 7;
        mem[49] = 8;

        // a64[1]=105, a32[1]=23, a8[2]=15 => 100+105+23+15 = 243
        assert_eq!(eval_ir(&ir, "ptr_ops", &[0, 32, 48], &mut mem), 243);
        // n=4: y = 4*1.5 + 0.5 = 6.5 (< 10) -> 3.25 -> (int64_t)3
        assert_eq!(eval_ir(&ir, "double_math", &[4], &mut mem), 3);
        // n=10: y = 10*1.5 + 0.5 = 15.5 (>= 10) -> 15
        assert_eq!(eval_ir(&ir, "double_math", &[10], &mut mem), 15);
    }

    #[test]
    fn parallel_parsing_matches_sequential_byte_for_byte() {
        // Generate 96 functions (>= PARALLEL_FUNC_THRESHOLD = 64)
        let mut src = String::new();
        for i in 0..96 {
            src.push_str(&format!(
                "extern \"C\" int64_t fn_{i}(int64_t x) {{ int64_t s = {i}; for (int64_t k = 0; k < x; k++) s += k; return s; }}\n"
            ));
        }
        let bytes = src.as_bytes();
        let states = dfa_monoid_scan_states(bytes);
        let toks = tokens_from_states(bytes, &states);

        let mut p_par = Parser::new(bytes, &toks);
        let ir_par = p_par.parse_module().unwrap();
        assert_eq!(ir_par.funcs.len(), 96);

        // Compare against explicit sequential compilation of every task
        let mut p_seq = Parser::new(bytes, &toks);
        let mut ctx = SharedContext::default();
        let mut ns = Vec::new();
        p_seq.scan_scope(toks.len(), &mut ns, false, &mut ctx).unwrap();

        let mut seq_insts = Vec::new();
        let mut seq_funcs = Vec::new();
        for task in &ctx.tasks {
            let mut b = FuncBuilder::new(bytes, &toks, &ctx, task);
            let (mut hdr, fi) = b.compile().unwrap();
            hdr.inst_offset = seq_insts.len() as u32;
            hdr.inst_count = fi.len() as u32;
            seq_funcs.push(hdr);
            seq_insts.extend(fi);
        }

        assert_eq!(ir_par.funcs, seq_funcs);
        assert_eq!(ir_par.insts, seq_insts);

        let mut mem = [0u8; 8];
        assert_eq!(eval_ir(&ir_par, "fn_42", &[5], &mut mem), 42 + 10);
    }

    #[test]
    fn mixed_width_struct_fields_constexpr_and_while() {
        let src = br#"
constexpr int64_t SCALE = 3;
using i64 = int64_t;

struct Packet {
    uint8_t tag;
    bool active;
    int32_t count;
    int64_t payload;

    static i64 bonus(i64 x) {
        return x * SCALE;
    }

    i64 eval() const {
        if (!active) return 0;
        i64 acc = 0;
        i64 i = 0;
        while (i < count) {
            acc += payload + tag;
            i++;
        }
        return acc + Packet::bonus(tag);
    }
};

extern "C" i64 eval_packet(Packet* p) {
    return p->eval();
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert!(ir.func_names.contains(&"Packet__bonus".to_string()));
        assert!(ir.func_names.contains(&"Packet__eval".to_string()));
        assert!(ir.func_names.contains(&"eval_packet".to_string()));

        // Layout: tag@0 (1B), active@1 (1B), pad@2..4, count@4 (4B), payload@8 (8B)
        let mut mem = [0u8; 32];
        mem[0] = 5; // tag
        mem[1] = 1; // active
        mem[4..8].copy_from_slice(&4u32.to_le_bytes()); // count = 4
        mem[8..16].copy_from_slice(&10i64.to_le_bytes()); // payload = 10

        // acc = 4 * (10 + 5) = 60, bonus(5) = 15 => 75
        assert_eq!(eval_ir(&ir, "eval_packet", &[0], &mut mem), 75);

        // With active = 0 => 0
        mem[1] = 0;
        assert_eq!(eval_ir(&ir, "eval_packet", &[0], &mut mem), 0);
    }

    #[test]
    fn nested_namespaces_extern_c_and_bitwise_unary() {
        let src = br#"
namespace a::b {
    int64_t helper(int64_t x) {
        return (~x & 0xFF) ^ (x << 1);
    }
    extern "C" int64_t top_entry(int64_t x) {
        return helper(x) + (-x);
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert_eq!(ir.func_names, vec!["a__b__helper", "top_entry"]);
        let mut mem = [0u8; 8];
        let x: i64 = 13;
        let expected = ((!x & 0xFF) ^ (x << 1)) + (-x);
        assert_eq!(eval_ir(&ir, "top_entry", &[x], &mut mem), expected);
    }

    #[test]
    fn template_function_specialization_i64_and_f64() {
        let src = br#"
template<typename T>
T clamp_val(T x, T lo, T hi) {
    T res = x;
    if (res < lo) res = lo;
    if (res > hi) res = hi;
    return res;
}

template<class T>
T double_step(T v) {
    return clamp_val<T>(v + v, (T)0, (T)100);
}

template int64_t clamp_val<int64_t>(int64_t, int64_t, int64_t);

extern "C" {
    int64_t test_i64(int64_t x, int64_t lo, int64_t hi) {
        return clamp_val<int64_t>(x, lo, hi);
    }

    double test_f64(double x, double lo, double hi) {
        return clamp_val<double>(x, lo, hi);
    }

    int64_t test_nested_i64(int64_t v) {
        return double_step<int64_t>(v);
    }

    double test_nested_f64(double v) {
        return double_step<double>(v);
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert!(ir.func_names.contains(&"clamp_val__i64".to_string()));
        assert!(ir.func_names.contains(&"clamp_val__f64".to_string()));
        assert!(ir.func_names.contains(&"double_step__i64".to_string()));
        assert!(ir.func_names.contains(&"double_step__f64".to_string()));
        // Deduplicated: clamp_val__i64 appears exactly once even with explicit instantiation + call sites
        assert_eq!(
            ir.func_names
                .iter()
                .filter(|n| n.as_str() == "clamp_val__i64")
                .count(),
            1
        );

        let mut mem = [0u8; 16];
        assert_eq!(eval_ir(&ir, "test_i64", &[50, 10, 40], &mut mem), 40);
        assert_eq!(eval_ir(&ir, "test_i64", &[-5, 10, 40], &mut mem), 10);
        assert_eq!(eval_ir(&ir, "test_i64", &[25, 10, 40], &mut mem), 25);

        let f_res = f64::from_bits(eval_ir(
            &ir,
            "test_f64",
            &[
                12.5_f64.to_bits() as i64,
                0.0_f64.to_bits() as i64,
                10.0_f64.to_bits() as i64,
            ],
            &mut mem,
        ) as u64);
        assert_eq!(f_res, 10.0);

        let f_mid = f64::from_bits(eval_ir(
            &ir,
            "test_f64",
            &[
                3.25_f64.to_bits() as i64,
                0.0_f64.to_bits() as i64,
                10.0_f64.to_bits() as i64,
            ],
            &mut mem,
        ) as u64);
        assert_eq!(f_mid, 3.25);

        assert_eq!(eval_ir(&ir, "test_nested_i64", &[60], &mut mem), 100);
        assert_eq!(eval_ir(&ir, "test_nested_i64", &[21], &mut mem), 42);

        let fn_res = f64::from_bits(eval_ir(
            &ir,
            "test_nested_f64",
            &[3.5_f64.to_bits() as i64],
            &mut mem,
        ) as u64);
        assert_eq!(fn_res, 7.0);
    }

    #[test]
    fn cpp_lvalue_references_params_and_locals() {
        let src = br#"
extern "C" {
    void inc_ref(int64_t& r) {
        r = r + 1;
    }

    int64_t add_const_ref(const int64_t& a, const int64_t& b) {
        return a + b;
    }

    void swap_vals(int64_t& a, int64_t& b) {
        int64_t tmp = a;
        a = b;
        b = tmp;
    }

    int64_t& elem_ref(int64_t* arr, int64_t idx) {
        return arr[idx];
    }

    int64_t test_refs(int64_t* arr) {
        // Call reference parameter via pointer, dereference, and element lvalue
        inc_ref(arr);
        inc_ref(*arr);
        inc_ref(arr[1]);

        // Local memory-backed references
        int64_t& r0 = arr[0];
        int64_t& r1 = arr[1];
        r0 += 10;
        swap_vals(r0, r1);

        // Return reference assignment
        elem_ref(arr, 2) = add_const_ref(r0, r1);

        // Local register-aliasing reference and const ref to rvalue
        int64_t local_x = 5;
        int64_t& rx = local_x;
        rx += 7;
        const int64_t& cr = 100;

        return arr[0] + arr[1] + arr[2] + local_x + cr;
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        let mut mem = [0u8; 64];
        // arr[0] = 1, arr[1] = 20, arr[2] = 0
        mem[0..8].copy_from_slice(&1i64.to_le_bytes());
        mem[8..16].copy_from_slice(&20i64.to_le_bytes());
        mem[16..24].copy_from_slice(&0i64.to_le_bytes());

        // inc_ref(arr) -> arr[0]=2
        // inc_ref(*arr) -> arr[0]=3
        // inc_ref(arr[1]) -> arr[1]=21
        // r0 += 10 -> arr[0]=13
        // swap_vals(r0, r1) -> arr[0]=21, arr[1]=13
        // arr[2] = add_const_ref(21, 13) = 34
        // local_x = 5 + 7 = 12, cr = 100
        // total = 21 + 13 + 34 + 12 + 100 = 180
        let got = eval_ir(&ir, "test_refs", &[0], &mut mem);
        assert_eq!(got, 180);
        assert_eq!(i64::from_le_bytes(mem[0..8].try_into().unwrap()), 21);
        assert_eq!(i64::from_le_bytes(mem[8..16].try_into().unwrap()), 13);
        assert_eq!(i64::from_le_bytes(mem[16..24].try_into().unwrap()), 34);
    }

    #[test]
    fn itanium_cpp_name_mangling() {
        assert_eq!(
            mangle_itanium(&["math"], Some("Vec2"), "dot", &["int64_t", "int64_t"]),
            "_ZN4math4Vec23dotEll"
        );
        assert_eq!(
            mangle_itanium(&[], None, "add", &["int64_t", "int64_t"]),
            "_Z3addll"
        );
        assert_eq!(mangle_itanium(&[], None, "noop", &[]), "_Z4noopv");
        assert_eq!(
            mangle_itanium(&["a", "b"], None, "scale", &["double", "int64_t&"]),
            "_ZN1a1b5scaleEdRl"
        );
        assert_eq!(
            mangle_itanium(&[], Some("Vec2"), "norm", &["const double&"]),
            "_ZN4Vec24normERKd"
        );
        assert_eq!(
            mangle_itanium(&["geo"], Some("Ray"), "hit", &["const geo::Vec2*", "uint8_t"]),
            "_ZN3geo3Ray3hitEPKN3geo4Vec2Eh"
        );
        assert_eq!(
            mangle_itanium(&[], None, "top_const", &["const int64_t", "const char*"]),
            "_Z9top_constlPKc"
        );
    }

    #[test]
    fn template_with_references_namespaces_and_multi_params() {
        let src = br#"
namespace alg {
    template<typename T>
    void swap_ref(T& a, T& b) {
        T tmp = a;
        a = b;
        b = tmp;
    }

    template<typename T, class U>
    T mix(const T& x, U y) {
        return x + T(y);
    }
}

extern "C" {
    int64_t run_tpl_refs(int64_t* a64, double* a_f64) {
        alg::swap_ref<int64_t>(a64[0], a64[1]);
        alg::swap_ref<double>(a_f64[0], a_f64[1]);
        int64_t m1 = alg::mix<int64_t, double>(a64[0], a_f64[0]);
        return m1;
    }
}
"#;
        let ir = parse_cpp_to_ir(src).unwrap();
        assert!(ir.func_names.contains(&"alg__swap_ref__i64".to_string()));
        assert!(ir.func_names.contains(&"alg__swap_ref__f64".to_string()));
        assert!(ir.func_names.contains(&"alg__mix__i64__f64".to_string()));

        let mut mem = [0u8; 64];
        // a64 at 0: [10, 25]
        mem[0..8].copy_from_slice(&10i64.to_le_bytes());
        mem[8..16].copy_from_slice(&25i64.to_le_bytes());
        // a_f64 at 32: [1.5, 4.9]
        mem[32..40].copy_from_slice(&1.5_f64.to_bits().to_le_bytes());
        mem[40..48].copy_from_slice(&4.9_f64.to_bits().to_le_bytes());

        // After swap: a64 = [25, 10], a_f64 = [4.9, 1.5]
        // mix<int64_t, double>(25, 4.9) = 25 + int64_t(4.9) = 25 + 4 = 29
        assert_eq!(eval_ir(&ir, "run_tpl_refs", &[0, 32], &mut mem), 29);
        assert_eq!(i64::from_le_bytes(mem[0..8].try_into().unwrap()), 25);
        assert_eq!(i64::from_le_bytes(mem[8..16].try_into().unwrap()), 10);
        assert_eq!(
            f64::from_bits(u64::from_le_bytes(mem[32..40].try_into().unwrap())),
            4.9
        );
        assert_eq!(
            f64::from_bits(u64::from_le_bytes(mem[40..48].try_into().unwrap())),
            1.5
        );
    }

    #[test]
    fn wave8_enum_class_auto_static_and_array_init() {
        let src = br#"
enum Mode {
    Idle = 0,
    Armed = 1,
    Fly = 4,
};

enum class Axis : int32_t {
    Roll = 0,
    Pitch = 1,
    Yaw = 2,
};

static int64_t g_bias = 5;

static int64_t static_helper(int64_t v) {
    static int64_t local_bonus = 3;
    return v + local_bonus + g_bias;
}

extern "C" {
    int64_t wave8_eval(int64_t a, int64_t b, int64_t idx) {
        auto sum = a + b;
        auto scaled = 3.14 * 2.0;
        int64_t trunc_scaled = scaled;

        int64_t arr[4] = {10, 20, 30, 40};
        int32_t partial[3] = {7, 9};

        int64_t mode_val = 0;
        switch (idx) {
            case Idle:
                mode_val = arr[0] + Axis::Roll;
                break;
            case Armed:
                mode_val = arr[1] + Axis::Pitch;
                break;
            case Fly:
                mode_val = arr[3] + Axis::Yaw;
                break;
            default:
                mode_val = arr[2];
                break;
        }

        return static_helper(sum) + trunc_scaled + mode_val + partial[0] + partial[1] + partial[2];
    }
}
"#;
        let ir = parse_cpp_to_ir(src).expect("parse wave8_enum_class_auto_static_and_array_init");
        let fidx = ir
            .func_names
            .iter()
            .position(|n| n == "wave8_eval")
            .expect("wave8_eval function");
        let hdr = ir.funcs[fidx];
        let fn_insts =
            &ir.insts[hdr.inst_offset as usize..(hdr.inst_offset + hdr.inst_count) as usize];
        // Verify local fixed-size array initializers lowered to `IrOp::StackAddr`.
        let stack_addr_count = fn_insts
            .iter()
            .filter(|i| i.op == IrOp::StackAddr as u16)
            .count();
        assert_eq!(stack_addr_count, 2, "expected 2 StackAddr ops for arr[4] and partial[3]");

        let mut mem = [0u8; 256];
        // a=10, b=5 -> sum=15, static_helper(15) = 15 + 3 + 5 = 23
        // trunc_scaled = int64_t(6.28) = 6
        // partial = {7, 9, 0} -> sum = 16
        // idx = Fly (4) -> mode_val = arr[3] (40) + Axis::Yaw (2) = 42
        // total = 23 + 6 + 42 + 16 = 87
        assert_eq!(eval_ir(&ir, "wave8_eval", &[10, 5, 4], &mut mem), 87);

        // idx = Armed (1) -> mode_val = arr[1] (20) + Axis::Pitch (1) = 21 -> total = 66
        assert_eq!(eval_ir(&ir, "wave8_eval", &[10, 5, 1], &mut mem), 66);

        // idx = Idle (0) -> mode_val = arr[0] (10) + Axis::Roll (0) = 10 -> total = 55
        assert_eq!(eval_ir(&ir, "wave8_eval", &[10, 5, 0], &mut mem), 55);
    }
}
