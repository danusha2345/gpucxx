//! Textual LLVM IR (`.ll`) importer and lowerer into flat `gpucxx_ir::IrModule`.
//!
//! Designed to ingest real `clang++ -S -emit-llvm` output at both `-O0` and
//! `-O1`/`-O2` (opaque `ptr` types, MSVC/Itanium mangled symbols, `alloca`
//! scalar & struct SROA, `-O0` alloca-escaping intra-module inlining, SSA `phi`
//! parallel-copy lowering, IEEE-754 `double`/`float`, sub-word memory ops, and
//! common LLVM intrinsics) with per-function graceful skipping.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};

use gpucxx_ir::{DataReloc, DataSymbol, IrFuncHeader, IrInst, IrModule, IrOp, SymbolLinkage};

/// Minimum number of functions required to fan out per-function parsing/lowering across CPU cores.
const PARALLEL_FUNC_THRESHOLD: usize = 8;

/// Codegen limits shared with `gpucxx-codegen` and CUDA kernels.
const MAX_LABELS: usize = 256;
const MAX_FIXUPS: usize = 512;
const MAX_PARAMS: usize = 16;
const MAX_ALLOCA_BYTES: u64 = 16384;
const MAX_INLINES_PER_FN: usize = 32;
const MAX_INLINE_CALLEE_INSTS: usize = 384;
const MAX_AGG_LANES: usize = 8;
const MAX_VEC_LANES: usize = 32;
const MAX_DATA_SYMBOL_BYTES: usize = 65536;

/// Summary report produced by [`parse_llvm_ir_with_report`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlvmImportReport {
    pub total_fns: usize,
    pub imported_fns: usize,
    pub skipped_fns: usize,
    pub skip_reasons: Vec<(String, String)>,
}

/// Parse textual LLVM IR (`.ll`) into a flat [`IrModule`], returning a
/// per-function import/skip report.
///
/// When a module contains at least [`PARALLEL_FUNC_THRESHOLD`] functions,
/// per-function textual parsing and IR lowering execute in parallel across CPU
/// cores using `std::thread::scope` and lock-free `AtomicUsize` work-stealing,
/// then merge in exact source order for bit-exact determinism.
pub fn parse_llvm_ir_with_report(ll: &str) -> Result<(IrModule, LlvmImportReport), String> {
    parse_llvm_ir_with_report_impl(ll, true)
}

/// Single-threaded equivalent of [`parse_llvm_ir_with_report`].
pub fn parse_llvm_ir_with_report_sequential(
    ll: &str,
) -> Result<(IrModule, LlvmImportReport), String> {
    parse_llvm_ir_with_report_impl(ll, false)
}

fn parse_llvm_ir_with_report_impl(
    ll: &str,
    parallel: bool,
) -> Result<(IrModule, LlvmImportReport), String> {
    let parsed_mod = parse_module(ll, parallel);
    lower_module(&parsed_mod, parallel)
}

/// Execute `f` over `items` in parallel via `std::thread::scope` with lock-free
/// `AtomicUsize` work-stealing when `parallel && items.len() >= PARALLEL_FUNC_THRESHOLD`,
/// returning results in exact original index order `0..items.len()`.
fn par_map_indexed<T, R, F>(items: &[T], parallel: bool, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let n = items.len();
    if !parallel || n < PARALLEL_FUNC_THRESHOLD {
        return items.iter().map(&f).collect();
    }
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n);
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }

    let next_idx = AtomicUsize::new(0);
    let f_ref = &f;
    let next_ref = &next_idx;
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads - 1);
        for _ in 1..threads {
            handles.push(scope.spawn(move || {
                let mut local: Vec<(usize, R)> = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    local.push((idx, f_ref(&items[idx])));
                }
                local
            }));
        }

        // Calling thread participates in work-stealing until all indices are claimed.
        loop {
            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            slots[idx] = Some(f_ref(&items[idx]));
        }

        for h in handles {
            let local = h.join().expect("gpucxx-llvm worker thread panicked");
            for (idx, res) in local {
                slots[idx] = Some(res);
            }
        }
    });

    slots
        .into_iter()
        .map(|s| s.expect("missing parallel slot result"))
        .collect()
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
    ptr_size: u64,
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
        LlvmType::Double => Ok((8, 8)),
        LlvmType::Ptr => Ok((ptr_size, ptr_size)),
        LlvmType::Array(n, elem) => {
            let (es, ea) = type_size_align(elem, structs, ptr_size, depth + 1)?;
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
                let (fs, fa) = type_size_align(f, structs, ptr_size, depth + 1)?;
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
            type_size_align(resolved, structs, ptr_size, depth + 1)
        }
        LlvmType::Vector(n, elem) => {
            let (es, ea) = type_size_align(elem, structs, ptr_size, depth + 1)?;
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
    ptr_size: u64,
) -> Result<(u64, LlvmType), String> {
    if field_idx >= fields.len() {
        return Err(format!(
            "struct field index {field_idx} out of bounds (len {})",
            fields.len()
        ));
    }
    let mut off = 0u64;
    for (i, f) in fields.iter().enumerate() {
        let (fs, fa) = type_size_align(f, structs, ptr_size, 0)?;
        let eff_a = if packed { 1 } else { fa };
        off = align_up(off, eff_a);
        if i == field_idx {
            return Ok((off, f.clone()));
        }
        off = off.saturating_add(fs);
    }
    unreachable!()
}

/// If `ty` is a supported scalarized aggregate (flat struct/array of `<= MAX_AGG_LANES`
/// scalars, `i128` as `[i64, i64]`) or small fixed vector (`<N x T>` with `N <= MAX_VEC_LANES`
/// and scalar `T`), return its flattened scalar lane types. Returns `None` for plain scalars
/// (handled by `LlvmType::is_scalar_value`) or unsupported types.
fn agg_lane_types(ty: &LlvmType, structs: &HashMap<String, LlvmType>) -> Option<Vec<LlvmType>> {
    let resolved = resolve_type(ty, structs, 0).ok()?;
    match resolved {
        LlvmType::Vector(n, elem)
            if *n >= 1 && (*n as usize) <= MAX_VEC_LANES && elem.is_scalar_value() =>
        {
            Some(vec![(**elem).clone(); *n as usize])
        }
        LlvmType::Struct { fields, .. } if !fields.is_empty() && fields.len() <= MAX_AGG_LANES => {
            let mut lanes = Vec::new();
            for f in fields {
                let rf = resolve_type(f, structs, 0).ok()?;
                if rf.is_scalar_value() {
                    lanes.push(rf.clone());
                } else if let Some(sub) = agg_lane_types(rf, structs) {
                    lanes.extend(sub);
                } else {
                    return None;
                }
                if lanes.len() > MAX_AGG_LANES {
                    return None;
                }
            }
            Some(lanes)
        }
        LlvmType::Array(n, elem)
            if *n >= 1 && (*n as usize) <= MAX_AGG_LANES && elem.is_scalar_value() =>
        {
            Some(vec![(**elem).clone(); *n as usize])
        }
        LlvmType::Int(128) => Some(vec![LlvmType::Int(64), LlvmType::Int(64)]),
        _ => None,
    }
}

/// Flatten an aggregate or vector type into `(byte_offset, scalar_lane_type)` pairs for
/// memory loads/stores.
fn agg_lane_byte_offsets(
    ty: &LlvmType,
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
) -> Result<Vec<(u64, LlvmType)>, String> {
    let resolved = resolve_type(ty, structs, 0)?.clone();
    match resolved {
        LlvmType::Vector(n, elem) if n >= 1 && (n as usize) <= MAX_VEC_LANES && elem.is_scalar_value() => {
            let (esz, _) = type_size_align(&elem, structs, ptr_size, 0)?;
            Ok((0..n).map(|i| (i * esz, (*elem).clone())).collect())
        }
        LlvmType::Int(128) => Ok(vec![(0, LlvmType::Int(64)), (8, LlvmType::Int(64))]),
        LlvmType::Struct { packed, fields } if !fields.is_empty() && fields.len() <= MAX_AGG_LANES => {
            let mut out = Vec::new();
            let mut off = 0u64;
            for f in &fields {
                let (fs, fa) = type_size_align(f, structs, ptr_size, 0)?;
                let eff_a = if packed { 1 } else { fa };
                off = align_up(off, eff_a);
                let rf = resolve_type(f, structs, 0)?;
                if rf.is_scalar_value() {
                    out.push((off, rf.clone()));
                } else {
                    for (sub_off, sub_ty) in agg_lane_byte_offsets(rf, structs, ptr_size)? {
                        out.push((off + sub_off, sub_ty));
                    }
                }
                off = off.saturating_add(fs);
                if out.len() > MAX_AGG_LANES {
                    return Err(format!("aggregate `{ty:?}` exceeds {MAX_AGG_LANES} lanes"));
                }
            }
            Ok(out)
        }
        LlvmType::Array(n, elem) if n >= 1 && (n as usize) <= MAX_AGG_LANES && elem.is_scalar_value() => {
            let (esz, eal) = type_size_align(&elem, structs, ptr_size, 0)?;
            let stride = align_up(esz, eal);
            Ok((0..n).map(|i| (i * stride, (*elem).clone())).collect())
        }
        _ => Err(format!("unsupported aggregate layout `{ty:?}`")),
    }
}

/// Resolve an `extractvalue` / `insertvalue` index path within an aggregate type to
/// `(lane_start, lane_count, sub_ty)`.
fn resolve_agg_index_path(
    ty: &LlvmType,
    indices: &[usize],
    structs: &HashMap<String, LlvmType>,
) -> Result<(usize, usize, LlvmType), String> {
    let lane_count_of = |t: &LlvmType| -> Result<usize, String> {
        let rt = resolve_type(t, structs, 0)?;
        if rt.is_scalar_value() {
            Ok(1)
        } else if let Some(l) = agg_lane_types(rt, structs) {
            Ok(l.len())
        } else {
            Err(format!("unsupported aggregate member type `{t:?}`"))
        }
    };

    let mut cur_ty = ty.clone();
    let mut offset = 0usize;
    for &idx in indices {
        let resolved = resolve_type(&cur_ty, structs, 0)?.clone();
        match resolved {
            LlvmType::Struct { fields, .. } => {
                if idx >= fields.len() {
                    return Err(format!(
                        "extract/insertvalue index {idx} out of bounds (len {})",
                        fields.len()
                    ));
                }
                for f in &fields[..idx] {
                    offset += lane_count_of(f)?;
                }
                cur_ty = fields[idx].clone();
            }
            LlvmType::Array(n, elem) => {
                if (idx as u64) >= n {
                    return Err(format!(
                        "extract/insertvalue array index {idx} out of bounds (len {n})"
                    ));
                }
                offset += idx * lane_count_of(&elem)?;
                cur_ty = *elem;
            }
            other => {
                return Err(format!(
                    "extract/insertvalue indexing into non-aggregate `{other:?}`"
                ));
            }
        }
    }
    let cnt = lane_count_of(&cur_ty)?;
    Ok((offset, cnt, cur_ty))
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    Local(String),
    Int(i128),
    Float(f64),
    Undef,
    Global(String),
    ConstGep {
        base_ty: Box<LlvmType>,
        base: Box<Val>,
        indices: Vec<(LlvmType, Val)>,
    },
    Vector(Vec<(LlvmType, Val)>),
    Splat(Box<LlvmType>, Box<Val>),
    Struct(Vec<(LlvmType, Val)>),
}

#[derive(Debug, Clone, PartialEq)]
enum Callee {
    Direct(String),
    Indirect(Val),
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
    FRem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomicOrdering {
    Unordered,
    Monotonic,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomicRmwOp {
    Add,
    Sub,
    Xchg,
    And,
    Or,
    Xor,
    Nand,
    Max,
    Min,
    UMax,
    UMin,
    FAdd,
    FSub,
    FMax,
    FMin,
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
        align: u64,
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
        is_seq_cst: bool,
    },
    AtomicRmw {
        dst: String,
        op: AtomicRmwOp,
        ty: LlvmType,
        ptr: Val,
        val: Val,
    },
    CmpXchg {
        dst: String,
        ty: LlvmType,
        ptr: Val,
        cmp: Val,
        new_val: Val,
    },
    Fence {
        is_hw_seq_cst: bool,
    },
    Call {
        dst: Option<String>,
        ret_ty: LlvmType,
        callee: Callee,
        args: Vec<(LlvmType, Val)>,
        is_varargs: bool,
    },
    /// C++ exception-handling call (`invoke ... to label %normal unwind label %unwind`).
    /// Lowers the normal execution path identically to `call` followed by an unconditional
    /// branch to `normal_target` (standard `-fno-exceptions`-equivalent ABI on the offloaded
    /// path; throwing across an offloaded frame requires host DWARF/SEH unwind tables).
    /// Unreachable `landingpad`/`cleanuppad`/`resume` blocks are pruned by `simplify_cfg`.
    Invoke {
        dst: Option<String>,
        ret_ty: LlvmType,
        callee: Callee,
        args: Vec<(LlvmType, Val)>,
        is_varargs: bool,
        normal_target: String,
        unwind_target: String,
    },
    Freeze {
        dst: String,
        ty: LlvmType,
        val: Val,
    },
    ExtractValue {
        dst: String,
        agg_ty: LlvmType,
        agg: Val,
        indices: Vec<usize>,
    },
    InsertValue {
        dst: String,
        agg_ty: LlvmType,
        agg: Val,
        elt_ty: LlvmType,
        elt: Val,
        indices: Vec<usize>,
    },
    ExtractElement {
        dst: String,
        vec_ty: LlvmType,
        vec: Val,
        idx_ty: LlvmType,
        idx: Val,
    },
    InsertElement {
        dst: String,
        vec_ty: LlvmType,
        vec: Val,
        elt_ty: LlvmType,
        elt: Val,
        idx_ty: LlvmType,
        idx: Val,
    },
    ShuffleVector {
        dst: String,
        vec_ty: LlvmType,
        v1: Val,
        v2: Val,
        mask_ty: LlvmType,
        mask: Val,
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
    fn dst_and_type(&self, structs: &HashMap<String, LlvmType>) -> Option<(&str, LlvmType)> {
        match self {
            ParsedInst::Alloca { dst, .. } => Some((dst.as_str(), LlvmType::Ptr)),
            ParsedInst::Phi { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::BinOp { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::FNeg { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::ICmp { dst, ty, .. } | ParsedInst::FCmp { dst, ty, .. } => {
                let res_ty = match ty {
                    LlvmType::Vector(n, _) => LlvmType::Vector(*n, Box::new(LlvmType::Int(1))),
                    _ => LlvmType::Int(1),
                };
                Some((dst.as_str(), res_ty))
            }
            ParsedInst::Select { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::Cast { dst, dst_ty, .. } => Some((dst.as_str(), dst_ty.clone())),
            ParsedInst::Gep { dst, indices, .. } => {
                // Vector GEP if any index is a vector type.
                let mut vec_n: Option<u64> = None;
                for (ity, _) in indices {
                    if let LlvmType::Vector(n, _) = ity {
                        vec_n = Some(*n);
                    }
                }
                let res_ty = match vec_n {
                    Some(n) => LlvmType::Vector(n, Box::new(LlvmType::Ptr)),
                    None => LlvmType::Ptr,
                };
                Some((dst.as_str(), res_ty))
            }
            ParsedInst::Load { dst, ty, .. } | ParsedInst::AtomicRmw { dst, ty, .. } => {
                Some((dst.as_str(), ty.clone()))
            }
            ParsedInst::CmpXchg { dst, ty, .. } => Some((
                dst.as_str(),
                LlvmType::Struct {
                    packed: false,
                    fields: vec![ty.clone(), LlvmType::Int(1)],
                },
            )),
            ParsedInst::Call {
                dst: Some(d),
                ret_ty,
                ..
            }
            | ParsedInst::Invoke {
                dst: Some(d),
                ret_ty,
                ..
            } => Some((d.as_str(), ret_ty.clone())),
            ParsedInst::Freeze { dst, ty, .. } => Some((dst.as_str(), ty.clone())),
            ParsedInst::ExtractValue {
                dst,
                agg_ty,
                indices,
                ..
            } => {
                let sub_ty = resolve_agg_index_path(agg_ty, indices, structs)
                    .map(|(_, _, t)| t)
                    .unwrap_or_else(|_| LlvmType::Other("extractvalue".into()));
                Some((dst.as_str(), sub_ty))
            }
            ParsedInst::InsertValue { dst, agg_ty, .. } => Some((dst.as_str(), agg_ty.clone())),
            ParsedInst::ExtractElement { dst, vec_ty, .. } => {
                let elt_ty = match vec_ty {
                    LlvmType::Vector(_, e) => (**e).clone(),
                    _ => LlvmType::Other("extractelement".into()),
                };
                Some((dst.as_str(), elt_ty))
            }
            ParsedInst::InsertElement { dst, vec_ty, .. } => Some((dst.as_str(), vec_ty.clone())),
            ParsedInst::ShuffleVector {
                dst,
                vec_ty,
                mask_ty,
                ..
            } => {
                let res_ty = match (vec_ty, mask_ty) {
                    (LlvmType::Vector(_, elem), LlvmType::Vector(m, _)) => {
                        LlvmType::Vector(*m, elem.clone())
                    }
                    _ => LlvmType::Other("shufflevector".into()),
                };
                Some((dst.as_str(), res_ty))
            }
            _ => None,
        }
    }

    fn is_terminator(&self) -> bool {
        matches!(
            self,
            ParsedInst::BrUncond { .. }
                | ParsedInst::BrCond { .. }
                | ParsedInst::Switch { .. }
                | ParsedInst::Invoke { .. }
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
    sret_param_idx: Option<usize>,
    is_varargs: bool,
    /// True if defined with `internal` or `private` linkage (not externally linkable across `.obj`s).
    is_internal: bool,
    /// Resolved symbol linkage (`External`, `Internal`, or `WeakOdr`).
    linkage: SymbolLinkage,
    /// True if defined with `available_externally` (inline hint only; never emitted into object files).
    is_available_externally: bool,
    blocks: Vec<ParsedBlock>,
    header_error: Option<String>,
}

#[derive(Debug)]
struct ParsedModule {
    /// Target pointer size in bytes (`8` for 64-bit, `4` for ARM32/Thumb `p:32:32`).
    ptr_size: u64,
    structs: HashMap<String, LlvmType>,
    /// Parsed module constant and mutable static data symbols (`<= 64 KiB` pure data or pointer-relocated).
    data_globals: HashMap<String, DataSymbol>,
    /// Source-ordered names of `data_globals` so exported globals emit deterministically.
    data_global_order: Vec<String>,
    funcs: Vec<ParsedFunc>,
}

impl Default for ParsedModule {
    fn default() -> Self {
        Self {
            ptr_size: 8,
            structs: HashMap::new(),
            data_globals: HashMap::new(),
            data_global_order: Vec::new(),
            funcs: Vec::new(),
        }
    }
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
                | "noduplicate"
                | "nosanitize"
                | "strictfp"
                | "null_pointer_is_valid"
                | "denormal_fpenv"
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

/// Parse an LLVM float constant (decimal `1.500000e+00`, `-2.25e+00`, IEEE-754 double hex
/// `0x3FF8000000000000`, LLVM 21+ `f0x77800000` / `f0x3EB0000000000000`, or named NaN/Inf).
fn parse_float_literal(tok: &str) -> Result<f64, String> {
    match tok {
        "+qnan" | "qnan" | "+snan" | "snan" | "+nan" | "nan" | "NaN" => return Ok(f64::NAN),
        "-qnan" | "-snan" | "-nan" | "-NaN" => return Ok(-f64::NAN),
        "+inf" | "inf" | "+Inf" | "Inf" => return Ok(f64::INFINITY),
        "-inf" | "-Inf" => return Ok(f64::NEG_INFINITY),
        _ => {}
    }
    if let Some(hex) = tok.strip_prefix("f0x").or_else(|| tok.strip_prefix("F0x")) {
        if hex.len() <= 8 {
            let bits = u32::from_str_radix(hex, 16)
                .map_err(|e| format!("invalid f32 hex float `{tok}`: {e}"))?;
            return Ok(f32::from_bits(bits) as f64);
        } else if hex.len() <= 16 {
            let bits = u64::from_str_radix(hex, 16)
                .map_err(|e| format!("invalid f64 hex float `{tok}`: {e}"))?;
            return Ok(f64::from_bits(bits));
        } else {
            return Err(format!("unsupported extended float hex literal `{tok}`"));
        }
    }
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
/// vector `<T v, ...>`, `splat (T v)`, struct `{ T v, ... }`, or simple scalar constant expression).
fn parse_val(c: &mut Cursor<'_>, expected_ty: Option<&LlvmType>) -> Result<Val, String> {
    c.skip_ws();
    match c.peek() {
        Some(b'%') => Ok(Val::Local(c.read_sigil_name(b'%')?)),
        Some(b'@') => Ok(Val::Global(c.read_sigil_name(b'@')?)),
        Some(b'<') => {
            if c.rest().starts_with("<{") {
                c.pos += 1; // '<'
                let raw = c.read_balanced(b'{', b'}')?;
                if !c.eat_byte(b'>') {
                    return Err("expected '>' after packed struct literal".into());
                }
                let inner = raw[1..raw.len() - 1].trim();
                let mut elems = Vec::new();
                if !inner.is_empty() {
                    for part in split_top_level_commas(inner) {
                        let mut ec = Cursor::new(part);
                        let ety = parse_type(&mut ec)?;
                        let eval = parse_val(&mut ec, Some(&ety))?;
                        elems.push((ety, eval));
                    }
                }
                Ok(Val::Struct(elems))
            } else {
                let raw = c.read_balanced(b'<', b'>')?;
                let inner = raw[1..raw.len() - 1].trim();
                let mut elems = Vec::new();
                if !inner.is_empty() {
                    for part in split_top_level_commas(inner) {
                        let mut ec = Cursor::new(part);
                        let ety = parse_type(&mut ec)?;
                        let eval = parse_val(&mut ec, Some(&ety))?;
                        elems.push((ety, eval));
                    }
                }
                Ok(Val::Vector(elems))
            }
        }
        Some(b'{') => {
            let raw = c.read_balanced(b'{', b'}')?;
            let inner = raw[1..raw.len() - 1].trim();
            let mut elems = Vec::new();
            if !inner.is_empty() {
                for part in split_top_level_commas(inner) {
                    let mut ec = Cursor::new(part);
                    let ety = parse_type(&mut ec)?;
                    let eval = parse_val(&mut ec, Some(&ety))?;
                    elems.push((ety, eval));
                }
            }
            Ok(Val::Struct(elems))
        }
        Some(_) => {
            // Check for simple inline constant expression like `inttoptr (i64 0 to ptr)` or `splat (i32 1)`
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
                    "splat" => {
                        c.skip_ws();
                        if c.peek() == Some(b'(') {
                            let raw = c.read_balanced(b'(', b')')?;
                            let inner = raw[1..raw.len() - 1].trim();
                            let mut ec = Cursor::new(inner);
                            let sty = parse_type(&mut ec)?;
                            let sval = parse_val(&mut ec, Some(&sty))?;
                            return Ok(Val::Splat(Box::new(sty), Box::new(sval)));
                        }
                    }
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
                                Val::Global(_) | Val::ConstGep { .. }
                                    if matches!(w, "bitcast" | "ptrtoint" | "inttoptr") =>
                                {
                                    Ok(inner_val)
                                }
                                _ => Err(format!("unsupported constant expression `{w} {raw}`")),
                            };
                        }
                    }
                    "getelementptr" => {
                        loop {
                            if c.eat_keyword("inbounds")
                                || c.eat_keyword("nuw")
                                || c.eat_keyword("nusw")
                            {
                                continue;
                            }
                            if c.eat_keyword("inrange") {
                                c.skip_ws();
                                if c.peek() == Some(b'(') {
                                    let saved_ir = *c;
                                    if c.read_balanced(b'(', b')').is_ok() {
                                        c.skip_ws();
                                        if c.peek() == Some(b'(') {
                                            continue;
                                        }
                                    }
                                    *c = saved_ir;
                                }
                                continue;
                            }
                            break;
                        }
                        let raw = c.read_balanced(b'(', b')')?;
                        let inner = raw[1..raw.len() - 1].trim();
                        let mut ec = Cursor::new(inner);
                        let base_ty = parse_type(&mut ec)?;
                        if !ec.eat_byte(b',') {
                            return Err(format!("malformed constant gep `{raw}`"));
                        }
                        let ptr_ty = parse_type(&mut ec)?;
                        let base = parse_val(&mut ec, Some(&ptr_ty))?;
                        let mut indices = Vec::new();
                        while ec.eat_byte(b',') {
                            let _ = ec.eat_keyword("inrange");
                            let ity = parse_type(&mut ec)?;
                            let ival = parse_val(&mut ec, Some(&ity))?;
                            indices.push((ity, ival));
                        }
                        return Ok(Val::ConstGep {
                            base_ty: Box::new(base_ty),
                            base: Box::new(base),
                            indices,
                        });
                    }
                    _ => {}
                }
            }
            *c = saved;

            // Read numeric token (including negative sign, exponent `e+00`/`e-01`, hex `0x...`, `f0x...`).
            let start = c.pos;
            let b = c.s.as_bytes();
            while c.pos < b.len() {
                let ch = b[c.pos];
                if ch.is_ascii_whitespace() || matches!(ch, b',' | b')' | b']' | b'}' | b'>') {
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
                || tok.starts_with("f0x")
                || tok.starts_with("F0x")
                || tok.contains('.');
            if is_fp {
                Ok(Val::Float(parse_float_literal(tok)?))
            } else {
                let v = tok
                    .parse::<i128>()
                    .or_else(|_| tok.parse::<u128>().map(|u| u as i128))
                    .map_err(|e| format!("invalid integer literal `{tok}`: {e}"))?;
                Ok(Val::Int(v))
            }
        }
        None => Err("unexpected EOF while parsing value".into()),
    }
}

/// Decode an LLVM `c"..."` byte string literal (including `\XX` hex escapes and `\\`).
fn parse_llvm_c_string(c: &mut Cursor<'_>) -> Result<Vec<u8>, String> {
    c.skip_ws();
    let b = c.s.as_bytes();
    if b.get(c.pos) != Some(&b'c') || b.get(c.pos + 1) != Some(&b'"') {
        return Err("expected c\"...\" string literal".into());
    }
    c.pos += 2;
    let mut out = Vec::new();
    while c.pos < b.len() {
        let ch = b[c.pos];
        if ch == b'"' {
            c.pos += 1;
            return Ok(out);
        }
        if ch == b'\\' {
            if c.pos + 1 < b.len() && b[c.pos + 1] == b'\\' {
                out.push(b'\\');
                c.pos += 2;
                continue;
            }
            if c.pos + 2 < b.len()
                && b[c.pos + 1].is_ascii_hexdigit()
                && b[c.pos + 2].is_ascii_hexdigit()
            {
                let hex = &c.s[c.pos + 1..c.pos + 3];
                let byte = u8::from_str_radix(hex, 16)
                    .map_err(|e| format!("invalid hex escape `\\{hex}`: {e}"))?;
                out.push(byte);
                c.pos += 3;
                continue;
            }
            return Err("invalid escape sequence in c\"...\"".into());
        }
        out.push(ch);
        c.pos += 1;
    }
    Err("unterminated c\"...\" string literal".into())
}

/// Resolve a constant pointer expression (`@sym` or nested `getelementptr(..., @sym, ...)`)
/// into `(symbol_name, signed_byte_addend)` for [`DataReloc`] emission.
fn resolve_const_ptr_reloc(
    base_ty: &LlvmType,
    base: &Val,
    indices: &[(LlvmType, Val)],
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
) -> Option<(String, i64)> {
    let off = eval_const_gep_offset(base_ty, indices, structs, ptr_size)?;
    match base {
        Val::Global(sym) => Some((sym.clone(), off)),
        Val::ConstGep {
            base_ty: inner_ty,
            base: inner_base,
            indices: inner_indices,
        } => {
            let (sym, inner_off) =
                resolve_const_ptr_reloc(inner_ty, inner_base, inner_indices, structs, ptr_size)?;
            Some((sym, inner_off.checked_add(off)?))
        }
        _ => None,
    }
}

/// Recursively serialize an LLVM constant initializer (pure data or pointer-relocated)
/// into exact little-endian bytes and [`DataReloc`] entries.
fn decode_const_init(
    c: &mut Cursor<'_>,
    ty: &LlvmType,
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
    out: &mut Vec<u8>,
    relocs: &mut Vec<DataReloc>,
    depth: usize,
) -> Result<(), String> {
    if depth > 16 || out.len() > MAX_DATA_SYMBOL_BYTES {
        return Err("constant initializer too deep or exceeds size limit".into());
    }
    let resolved = resolve_type(ty, structs, 0)?.clone();
    c.skip_ws();

    // Handle `zeroinitializer` / `undef` / `poison` for any type.
    let saved_kw = *c;
    if let Some(kw) = c.read_word() {
        if matches!(kw, "zeroinitializer" | "undef" | "poison") {
            let (sz, _) = type_size_align(&resolved, structs, ptr_size, 0)?;
            let sz_us = sz as usize;
            if out.len().saturating_add(sz_us) > MAX_DATA_SYMBOL_BYTES {
                return Err("constant exceeds MAX_DATA_SYMBOL_BYTES".into());
            }
            out.resize(out.len() + sz_us, 0);
            return Ok(());
        }
    }
    *c = saved_kw;

    match resolved {
        LlvmType::Int(w) if matches!(w, 1 | 8 | 16 | 32 | 64 | 128) => {
            let val = parse_val(c, Some(&LlvmType::Int(w)))?;
            let n = match val {
                Val::Int(v) => v,
                Val::Undef => 0,
                _ => return Err("non-integer constant in integer global".into()),
            };
            match w {
                1 | 8 => out.push(n as u8),
                16 => out.extend_from_slice(&(n as u16).to_le_bytes()),
                32 => out.extend_from_slice(&(n as u32).to_le_bytes()),
                64 => out.extend_from_slice(&(n as u64).to_le_bytes()),
                128 => out.extend_from_slice(&(n as u128).to_le_bytes()),
                _ => unreachable!(),
            }
            Ok(())
        }
        LlvmType::Float => {
            let val = parse_val(c, Some(&LlvmType::Float))?;
            let f = match val {
                Val::Float(v) => v as f32,
                Val::Int(v) => v as f32,
                Val::Undef => 0.0f32,
                _ => return Err("non-float constant in float global".into()),
            };
            out.extend_from_slice(&f.to_le_bytes());
            Ok(())
        }
        LlvmType::Double => {
            let val = parse_val(c, Some(&LlvmType::Double))?;
            let f = match val {
                Val::Float(v) => v,
                Val::Int(v) => v as f64,
                Val::Undef => 0.0f64,
                _ => return Err("non-double constant in double global".into()),
            };
            out.extend_from_slice(&f.to_le_bytes());
            Ok(())
        }
        LlvmType::Ptr => {
            let val = parse_val(c, Some(&LlvmType::Ptr))?;
            let reloc_offset = out.len() as u32;
            let write_zeros = |buf: &mut Vec<u8>| {
                if ptr_size == 4 {
                    buf.extend_from_slice(&0u32.to_le_bytes());
                } else {
                    buf.extend_from_slice(&0u64.to_le_bytes());
                }
            };
            match val {
                Val::Int(0) | Val::Undef => {
                    write_zeros(out);
                    Ok(())
                }
                Val::Int(n) => {
                    if ptr_size == 4 {
                        out.extend_from_slice(&(n as u32).to_le_bytes());
                    } else {
                        out.extend_from_slice(&(n as u64).to_le_bytes());
                    }
                    Ok(())
                }
                Val::Global(sym) => {
                    write_zeros(out);
                    relocs.push(DataReloc {
                        offset: reloc_offset,
                        symbol: sym,
                        addend: 0,
                    });
                    Ok(())
                }
                Val::ConstGep {
                    base_ty,
                    base,
                    indices,
                } => {
                    if let Some((sym, addend)) =
                        resolve_const_ptr_reloc(&base_ty, &base, &indices, structs, ptr_size)
                    {
                        write_zeros(out);
                        relocs.push(DataReloc {
                            offset: reloc_offset,
                            symbol: sym,
                            addend,
                        });
                        Ok(())
                    } else {
                        Err("unsupported constant gep pointer in global data".into())
                    }
                }
                _ => Err("unsupported pointer constant in global data".into()),
            }
        }
        LlvmType::Array(n, elem) => {
            if *elem == LlvmType::Int(8) && c.rest().starts_with("c\"") {
                let bytes = parse_llvm_c_string(c)?;
                if bytes.len() as u64 != n {
                    return Err(format!("c-string len {} != array len {n}", bytes.len()));
                }
                if out.len().saturating_add(bytes.len()) > MAX_DATA_SYMBOL_BYTES {
                    return Err("constant string exceeds MAX_DATA_SYMBOL_BYTES".into());
                }
                out.extend_from_slice(&bytes);
                return Ok(());
            }
            let (esz, eal) = type_size_align(&elem, structs, ptr_size, 0)?;
            let stride = align_up(esz, eal) as usize;
            if (n as usize).saturating_mul(stride) > MAX_DATA_SYMBOL_BYTES {
                return Err("constant array exceeds MAX_DATA_SYMBOL_BYTES".into());
            }
            let raw = c.read_balanced(b'[', b']')?;
            let inner = raw[1..raw.len() - 1].trim();
            let parts = if inner.is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
            };
            if parts.len() as u64 != n {
                return Err(format!("array init len {} != {n}", parts.len()));
            }
            for part in parts {
                let start_len = out.len();
                let mut ec = Cursor::new(part);
                let ety = parse_type(&mut ec)?;
                decode_const_init(&mut ec, &ety, structs, ptr_size, out, relocs, depth + 1)?;
                let written = out.len() - start_len;
                if written < stride {
                    out.resize(start_len + stride, 0);
                }
            }
            Ok(())
        }
        LlvmType::Vector(n, elem) => {
            let (esz, _) = type_size_align(&elem, structs, ptr_size, 0)?;
            if (n as usize).saturating_mul(esz as usize) > MAX_DATA_SYMBOL_BYTES {
                return Err("constant vector exceeds MAX_DATA_SYMBOL_BYTES".into());
            }
            let saved_sp = *c;
            if c.eat_keyword("splat") && c.peek() == Some(b'(') {
                let raw = c.read_balanced(b'(', b')')?;
                let inner = raw[1..raw.len() - 1].trim();
                let mut ec = Cursor::new(inner);
                let ety = parse_type(&mut ec)?;
                let mut elem_bytes = Vec::new();
                let mut elem_relocs = Vec::new();
                decode_const_init(
                    &mut ec,
                    &ety,
                    structs,
                    ptr_size,
                    &mut elem_bytes,
                    &mut elem_relocs,
                    depth + 1,
                )?;
                for _ in 0..n {
                    let base_off = out.len() as u32;
                    out.extend_from_slice(&elem_bytes);
                    for r in &elem_relocs {
                        relocs.push(DataReloc {
                            offset: base_off + r.offset,
                            symbol: r.symbol.clone(),
                            addend: r.addend,
                        });
                    }
                }
                return Ok(());
            }
            *c = saved_sp;
            let raw = c.read_balanced(b'<', b'>')?;
            let inner = raw[1..raw.len() - 1].trim();
            let parts = split_top_level_commas(inner);
            if parts.len() as u64 != n {
                return Err(format!("vector init len {} != {n}", parts.len()));
            }
            for part in parts {
                let mut ec = Cursor::new(part);
                let ety = parse_type(&mut ec)?;
                decode_const_init(&mut ec, &ety, structs, ptr_size, out, relocs, depth + 1)?;
            }
            Ok(())
        }
        LlvmType::Struct { packed, fields } => {
            let raw = if packed {
                if !c.eat_byte(b'<') {
                    return Err("expected '<{' for packed struct constant".into());
                }
                let r = c.read_balanced(b'{', b'}')?;
                if !c.eat_byte(b'>') {
                    return Err("expected '>' after packed struct constant".into());
                }
                r
            } else {
                c.read_balanced(b'{', b'}')?
            };
            let inner = raw[1..raw.len() - 1].trim();
            let parts = if inner.is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
            };
            if parts.len() != fields.len() {
                return Err(format!(
                    "struct init len {} != field count {}",
                    parts.len(),
                    fields.len()
                ));
            }
            let base_len = out.len();
            let mut max_align = 1u64;
            for (part, fty) in parts.iter().zip(fields.iter()) {
                let (_, fa) = type_size_align(fty, structs, ptr_size, 0)?;
                let eff_a = if packed { 1 } else { fa };
                if eff_a > max_align {
                    max_align = eff_a;
                }
                let cur_off = (out.len() - base_len) as u64;
                let aligned = align_up(cur_off, eff_a);
                if aligned > cur_off {
                    out.resize(base_len + aligned as usize, 0);
                }
                let mut ec = Cursor::new(part);
                let parsed_fty = parse_type(&mut ec)?;
                decode_const_init(&mut ec, &parsed_fty, structs, ptr_size, out, relocs, depth + 1)?;
            }
            if !packed {
                let cur_off = (out.len() - base_len) as u64;
                let total = align_up(cur_off, max_align);
                if total > cur_off {
                    out.resize(base_len + total as usize, 0);
                }
            }
            Ok(())
        }
        other => Err(format!("unsupported constant global type `{other:?}`")),
    }
}

/// Parse a top-level `@name = ... (constant|global) ...` declaration into a [`DataSymbol`] when
/// it has static data `<= MAX_DATA_SYMBOL_BYTES` (pure data or simple pointer/GEP relocations;
/// excludes TLS, custom sections, complex RVA expressions, and `external`/`dllimport` decls).
fn parse_global_data(
    line: &str,
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
) -> Option<DataSymbol> {
    let clean = strip_trailing_metadata(line);
    let mut c = Cursor::new(clean);
    let name = c.read_sigil_name(b'@').ok()?;
    if name.starts_with("llvm.") || !c.eat_byte(b'=') {
        return None;
    }

    let mut linkage = SymbolLinkage::External;
    let mut saw_comdat = false;

    let writable = loop {
        c.skip_ws();
        let Some(w) = c.read_word() else {
            return None;
        };
        match w {
            "constant" => break false,
            "global" => break true,
            "alias" | "ifunc" => {
                return None;
            }
            "thread_local"
            | "external"
            | "extern_weak"
            | "available_externally"
            | "dllimport"
            | "appending" => {
                return None;
            }
            "private" | "internal" => {
                linkage = SymbolLinkage::Internal;
            }
            "linkonce_odr" | "linkonce" | "weak_odr" | "weak" | "common" => {
                linkage = SymbolLinkage::WeakOdr;
            }
            "comdat" => {
                saw_comdat = true;
                if c.peek() == Some(b'(') {
                    let _ = c.read_balanced(b'(', b')');
                }
            }
            "addrspace" => {
                if c.peek() == Some(b'(') {
                    let _ = c.read_balanced(b'(', b')');
                }
            }
            "unnamed_addr"
            | "local_unnamed_addr"
            | "dso_local"
            | "dso_preemptable"
            | "default"
            | "hidden"
            | "protected"
            | "dllexport"
            | "externally_initialized" => {}
            _ => {
                return None;
            }
        }
    };

    let ty = parse_type(&mut c).ok()?;
    c.skip_ws();
    if c.is_eof() || c.peek() == Some(b',') {
        // External declaration without initializer.
        return None;
    }

    let mut bytes = Vec::new();
    let mut relocs = Vec::new();
    decode_const_init(&mut c, &ty, structs, ptr_size, &mut bytes, &mut relocs, 0).ok()?;
    if bytes.is_empty() {
        bytes.push(0);
    }
    if bytes.len() > MAX_DATA_SYMBOL_BYTES {
        return None;
    }

    // Parse optional trailing `, align N`, `, comdat(...)`, etc. Reject explicit custom sections.
    let mut align = type_size_align(&ty, structs, ptr_size, 0)
        .map(|(_, a)| a)
        .unwrap_or(1)
        .max(1);
    while c.eat_byte(b',') {
        c.skip_ws();
        if c.eat_keyword("align") {
            if let Ok(a) = c.read_u64() {
                align = align.max(a);
            }
        } else if c.eat_keyword("comdat") {
            saw_comdat = true;
            if c.peek() == Some(b'(') {
                let _ = c.read_balanced(b'(', b')');
            }
        } else if c.eat_keyword("section") {
            return None;
        } else if c.eat_keyword("partition") || c.eat_keyword("code_model") {
            let _ = c.read_quoted();
        } else if c.eat_keyword("no_sanitize_address")
            || c.eat_keyword("sanitize_address_dyninit")
        {
        } else {
            break;
        }
    }

    if saw_comdat && linkage == SymbolLinkage::External {
        linkage = SymbolLinkage::WeakOdr;
    }

    Some(DataSymbol {
        name,
        align: align.min(4096) as u32,
        bytes,
        writable,
        linkage,
        relocs,
    })
}

fn is_invoke_stmt(s: &str) -> bool {
    let t = s.trim_start();
    if t.starts_with("invoke ") {
        return true;
    }
    if t.starts_with('%') {
        let mut c = Cursor::new(t);
        if c.read_sigil_name(b'%').is_ok() && c.eat_byte(b'=') {
            return c.eat_keyword("invoke");
        }
    }
    false
}

/// Compute net delimiter nesting delta for `{}` outside quotes.
fn brace_delta(s: &str) -> i32 {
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
                b'{' => delta += 1,
                b'}' => delta -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    delta
}

/// Parse an entire textual `.ll` module into [`ParsedModule`].
fn parse_module(ll: &str, parallel: bool) -> ParsedModule {
    let mut module = ParsedModule::default();
    let lines: Vec<&str> = ll.lines().collect();
    let mut idx = 0usize;
    let mut raw_globals: Vec<String> = Vec::new();
    let mut raw_funcs: Vec<(String, Vec<String>)> = Vec::new();

    while idx < lines.len() {
        let raw = strip_comment(lines[idx]).trim();
        if raw.is_empty() {
            idx += 1;
            continue;
        }

        // Detect 32-bit pointer layout (e.g., ARM Cortex-M `thumbv7em-none-eabihf` / `p:32:32`).
        if raw.starts_with("target datalayout") {
            if let Some((_, rhs)) = raw.split_once('=') {
                let dl = rhs.trim().trim_matches('"');
                if dl.contains("p:32:32") || dl.contains("-p:32:") || dl.starts_with("p:32:") {
                    module.ptr_size = 4;
                }
            }
            idx += 1;
            continue;
        }
        if raw.starts_with("target triple") {
            if let Some((_, rhs)) = raw.split_once('=') {
                let triple = rhs.trim().trim_matches('"');
                if triple.starts_with("thumb")
                    || (triple.starts_with("arm") && !triple.starts_with("arm64"))
                {
                    module.ptr_size = 4;
                }
            }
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

        // Top-level global / constant declaration: `@name = ...`
        if raw.starts_with('@') && raw.contains('=') {
            let mut acc = raw.to_string();
            let mut open_sq = bracket_delta(&acc);
            let mut open_br = brace_delta(&acc);
            idx += 1;
            while (open_sq > 0 || open_br > 0) && idx < lines.len() {
                let next_l = strip_comment(lines[idx]).trim();
                idx += 1;
                if !next_l.is_empty() {
                    acc.push(' ');
                    acc.push_str(next_l);
                    open_sq += bracket_delta(next_l);
                    open_br += brace_delta(next_l);
                }
            }
            raw_globals.push(acc);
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
                // Join multi-line instructions (`switch ... [ ... ]` and `invoke ... to label ... unwind label ...`).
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
                while is_invoke_stmt(&acc) && !acc.contains(" unwind label ") && idx < lines.len() {
                    let next_l = strip_comment(lines[idx]).trim();
                    if next_l == "}" || try_parse_block_label(next_l).is_some() {
                        break;
                    }
                    idx += 1;
                    if !next_l.is_empty() {
                        acc.push(' ');
                        acc.push_str(next_l);
                    }
                }
                body_lines.push(acc);
            }

            raw_funcs.push((header, body_lines));
            continue;
        }

        idx += 1;
    }

    // Decode constant and writable globals after all `%struct = type ...` definitions are known.
    for gline in &raw_globals {
        if let Some(ds) = parse_global_data(gline, &module.structs, module.ptr_size) {
            if !module.data_globals.contains_key(&ds.name) {
                module.data_global_order.push(ds.name.clone());
            }
            module.data_globals.insert(ds.name.clone(), ds);
        }
    }

    // Parse function bodies in parallel across CPU cores, preserving exact source order.
    let parsed_funcs = par_map_indexed(&raw_funcs, parallel, |(header, body_lines)| {
        parse_function(header, body_lines)
    });
    for func in parsed_funcs {
        if !func.is_available_externally {
            module.funcs.push(func);
        }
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
            sret_param_idx: None,
            is_varargs: false,
            is_internal: false,
            linkage: SymbolLinkage::External,
            is_available_externally: false,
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
                sret_param_idx: None,
                is_varargs: false,
                is_internal: false,
                linkage: SymbolLinkage::External,
                is_available_externally: false,
                blocks: Vec::new(),
                header_error: Some(format!("failed to parse function name: {e}")),
            };
        }
    };

    // Parse linkage and return type from prefix before `@`.
    let prefix = header_no_brace[..at_pos]
        .trim()
        .strip_prefix("define")
        .unwrap_or(&header_no_brace[..at_pos])
        .trim();
    let (mut linkage, is_available_externally) = {
        let mut lc = Cursor::new(prefix);
        let mut lk = SymbolLinkage::External;
        let mut avail_ext = false;
        while let Some(w) = lc.read_word() {
            match w {
                "available_externally" => {
                    avail_ext = true;
                }
                "internal" | "private" => {
                    lk = SymbolLinkage::Internal;
                }
                "linkonce_odr" | "linkonce" | "weak_odr" | "weak" | "comdat" => {
                    lk = SymbolLinkage::WeakOdr;
                }
                _ => {}
            }
            if lc.peek() == Some(b'(') {
                let _ = lc.read_balanced(b'(', b')');
            }
        }
        (lk, avail_ext)
    };
    let is_internal = linkage == SymbolLinkage::Internal;
    let mut pc = Cursor::new(prefix);
    skip_attrs(&mut pc);
    let ret_ty = match parse_type(&mut pc) {
        Ok(t) => t,
        Err(e) => {
            return ParsedFunc {
                name,
                ret_ty: LlvmType::Void,
                params: Vec::new(),
                sret_param_idx: None,
                is_varargs: false,
                is_internal,
                linkage,
                is_available_externally,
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
                sret_param_idx: None,
                is_varargs: false,
                is_internal,
                linkage,
                is_available_externally,
                blocks: Vec::new(),
                header_error: Some(format!("failed to parse parameter list: {e}")),
            };
        }
    };
    // Scan trailing function attributes after `(...)` for `comdat` / `comdat($...)`.
    if linkage == SymbolLinkage::External {
        let mut sc = nc;
        loop {
            sc.skip_ws();
            match sc.peek() {
                None => break,
                Some(b'"') => {
                    if sc.read_quoted().is_err() {
                        break;
                    }
                }
                Some(b'(') => {
                    if sc.read_balanced(b'(', b')').is_err() {
                        break;
                    }
                }
                Some(b'[') => {
                    if sc.read_balanced(b'[', b']').is_err() {
                        break;
                    }
                }
                Some(_) => {
                    if let Some(w) = sc.read_word() {
                        if w == "comdat" {
                            linkage = SymbolLinkage::WeakOdr;
                            break;
                        }
                    } else {
                        sc.pos += 1;
                    }
                }
            }
        }
    }
    let params_inner = raw_params[1..raw_params.len() - 1].trim();
    let mut params = Vec::new();
    let mut sret_param_idx: Option<usize> = None;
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
                        sret_param_idx,
                        is_varargs,
                        is_internal,
                        linkage,
                        is_available_externally,
                        blocks: Vec::new(),
                        header_error: Some(format!("failed to parse param `{p}`: {e}")),
                    };
                }
            };
            // Reject stack-passed aggregate ABI params (`byval`/`inalloca`), while allowing
            // `sret(...)` on pointer params (passed in normal register arg on Win64/SysV and
            // returned in RAX).
            if p.contains("byval(") || p.contains("inalloca(") {
                return ParsedFunc {
                    name,
                    ret_ty,
                    params,
                    sret_param_idx,
                    is_varargs,
                    is_internal,
                    linkage,
                    is_available_externally,
                    blocks: Vec::new(),
                    header_error: Some(format!("unsupported aggregate ABI param `{p}`")),
                };
            }
            if p.contains("sret(") {
                if pty != LlvmType::Ptr || sret_param_idx.is_some() {
                    return ParsedFunc {
                        name,
                        ret_ty,
                        params,
                        sret_param_idx,
                        is_varargs,
                        is_internal,
                        linkage,
                        is_available_externally,
                        blocks: Vec::new(),
                        header_error: Some(format!("unsupported aggregate ABI param `{p}`")),
                    };
                }
                sret_param_idx = Some(params.len());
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
        sret_param_idx,
        is_varargs,
        is_internal,
        linkage,
        is_available_externally,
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
        | "shl" | "ashr" | "lshr" | "fadd" | "fsub" | "fmul" | "fdiv" | "frem" => {
            parse_binop(dst, opcode, &mut c)
        }
        "fneg" => parse_fneg(dst, &mut c),
        "icmp" => parse_icmp(dst, &mut c),
        "fcmp" => parse_fcmp(dst, &mut c),
        "select" => parse_select(dst, &mut c),
        "sext" | "zext" | "trunc" | "bitcast" | "ptrtoint" | "ptrtoaddr" | "inttoptr"
        | "sitofp" | "uitofp" | "fptosi" | "fptoui" | "fpext" | "fptrunc" => {
            parse_cast(dst, opcode, &mut c)
        }
        "getelementptr" => parse_gep(dst, &mut c),
        "ptradd" => parse_ptradd(dst, &mut c),
        "load" => parse_load(dst, &mut c),
        "store" => parse_store(&mut c),
        "atomicrmw" => parse_atomicrmw(dst, &mut c),
        "cmpxchg" => parse_cmpxchg(dst, &mut c),
        "fence" => parse_fence(&mut c),
        "call" => parse_call(dst, &mut c),
        "invoke" => parse_invoke(dst, &mut c),
        "freeze" => parse_freeze(dst, &mut c),
        "extractvalue" => parse_extractvalue(dst, &mut c),
        "insertvalue" => parse_insertvalue(dst, &mut c),
        "extractelement" => parse_extractelement(dst, &mut c),
        "insertelement" => parse_insertelement(dst, &mut c),
        "shufflevector" => parse_shufflevector(dst, &mut c),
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
    let mut align: u64 = 1;
    while c.eat_byte(b',') {
        let saved = *c;
        if c.eat_keyword("align") {
            if let Ok(a) = c.read_u64() {
                align = a.max(1);
            }
        } else if c.eat_keyword("addrspace") {
            let _ = c.read_balanced(b'(', b')');
        } else if count.is_none() {
            *c = saved;
            let cty = parse_type(c)?;
            let cval = parse_val(c, Some(&cty))?;
            count = Some((cty, cval));
        } else {
            break;
        }
    }
    Ok(ParsedInst::Alloca {
        dst,
        ty,
        count,
        align,
    })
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
        "frem" => BinOpKind::FRem,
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
        "ptrtoint" | "ptrtoaddr" => CastKind::PtrToInt,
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

fn parse_syncscope_and_ordering(
    c: &mut Cursor<'_>,
) -> Result<(Option<String>, AtomicOrdering), String> {
    let mut scope = None;
    if c.eat_keyword("syncscope") {
        let raw = c.read_balanced(b'(', b')')?;
        let inner = raw[1..raw.len() - 1].trim();
        let mut sc = Cursor::new(inner);
        if let Ok(s) = sc.read_quoted() {
            scope = Some(s);
        }
    }
    let ord_str = c
        .read_word()
        .ok_or_else(|| "expected atomic memory ordering".to_string())?;
    let ord = match ord_str {
        "unordered" => AtomicOrdering::Unordered,
        "monotonic" => AtomicOrdering::Monotonic,
        "acquire" => AtomicOrdering::Acquire,
        "release" => AtomicOrdering::Release,
        "acq_rel" => AtomicOrdering::AcqRel,
        "seq_cst" => AtomicOrdering::SeqCst,
        other => return Err(format!("unknown atomic ordering `{other}`")),
    };
    Ok((scope, ord))
}

fn parse_load(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "load missing destination".to_string())?;
    let mut is_atomic = false;
    loop {
        if c.eat_keyword("atomic") {
            is_atomic = true;
        } else if c.eat_keyword("volatile") {
        } else {
            break;
        }
    }
    let ty = parse_type(c)?;
    if is_atomic && !ty.is_scalar_value() {
        return Err(format!("unsupported non-scalar atomic load `{ty:?}`"));
    }
    if !c.eat_byte(b',') {
        return Err("expected ',' in load".into());
    }
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    if is_atomic {
        let _ = parse_syncscope_and_ordering(c)?;
    }
    Ok(ParsedInst::Load { dst, ty, ptr })
}

fn parse_store(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let mut is_atomic = false;
    loop {
        if c.eat_keyword("atomic") {
            is_atomic = true;
        } else if c.eat_keyword("volatile") {
        } else {
            break;
        }
    }
    let ty = parse_type(c)?;
    if is_atomic && !ty.is_scalar_value() {
        return Err(format!("unsupported non-scalar atomic store `{ty:?}`"));
    }
    let val = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in store".into());
    }
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    let mut is_seq_cst = false;
    if is_atomic {
        let (scope, ord) = parse_syncscope_and_ordering(c)?;
        if ord == AtomicOrdering::SeqCst && scope.as_deref() != Some("singlethread") {
            is_seq_cst = true;
        }
    }
    Ok(ParsedInst::Store {
        ty,
        val,
        ptr,
        is_seq_cst,
    })
}

fn parse_atomicrmw(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "atomicrmw missing destination".to_string())?;
    let _ = c.eat_keyword("volatile");
    let op_str = c
        .read_word()
        .ok_or_else(|| "atomicrmw missing operation".to_string())?;
    let op = match op_str {
        "add" => AtomicRmwOp::Add,
        "sub" => AtomicRmwOp::Sub,
        "xchg" => AtomicRmwOp::Xchg,
        "and" => AtomicRmwOp::And,
        "or" => AtomicRmwOp::Or,
        "xor" => AtomicRmwOp::Xor,
        "nand" => AtomicRmwOp::Nand,
        "max" => AtomicRmwOp::Max,
        "min" => AtomicRmwOp::Min,
        "umax" => AtomicRmwOp::UMax,
        "umin" => AtomicRmwOp::UMin,
        "fadd" => AtomicRmwOp::FAdd,
        "fsub" => AtomicRmwOp::FSub,
        "fmax" => AtomicRmwOp::FMax,
        "fmin" => AtomicRmwOp::FMin,
        other => return Err(format!("unsupported atomicrmw op `{other}`")),
    };
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in atomicrmw".into());
    }
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    let _ = parse_syncscope_and_ordering(c)?;
    Ok(ParsedInst::AtomicRmw {
        dst,
        op,
        ty,
        ptr,
        val,
    })
}

fn parse_cmpxchg(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "cmpxchg missing destination".to_string())?;
    while c.eat_keyword("weak") || c.eat_keyword("volatile") {}
    let ptr_ty = parse_type(c)?;
    let ptr = parse_val(c, Some(&ptr_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after cmpxchg ptr".into());
    }
    let ty = parse_type(c)?;
    let cmp = parse_val(c, Some(&ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after cmpxchg expected value".into());
    }
    let _ty2 = parse_type(c)?;
    let new_val = parse_val(c, Some(&ty))?;
    let _ = parse_syncscope_and_ordering(c)?;
    let _ = c
        .read_word()
        .ok_or_else(|| "expected cmpxchg failure ordering".to_string())?;
    Ok(ParsedInst::CmpXchg {
        dst,
        ty,
        ptr,
        cmp,
        new_val,
    })
}

fn parse_fence(c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let (scope, ord) = parse_syncscope_and_ordering(c)?;
    let is_hw_seq_cst =
        ord == AtomicOrdering::SeqCst && scope.as_deref() != Some("singlethread");
    Ok(ParsedInst::Fence { is_hw_seq_cst })
}

fn parse_call_core(
    c: &mut Cursor<'_>,
) -> Result<(LlvmType, Callee, Vec<(LlvmType, Val)>, bool), String> {
    skip_fast_math_flags(c);
    skip_attrs(c);
    let ret_ty = parse_type(c)?;
    // Skip optional function-type signature `(i64, ...)` for vararg or typed calls.
    c.skip_ws();
    let mut is_varargs = false;
    if c.peek() == Some(b'(') {
        let sig = c.read_balanced(b'(', b')')?;
        if sig.contains("...") {
            is_varargs = true;
        }
    }
    c.skip_ws();
    // Explicitly reject inline assembly calls (`call ... asm ...`).
    if c.eat_keyword("asm") {
        return Err("unsupported inline-asm call".into());
    }
    let callee = match c.peek() {
        Some(b'@') => Callee::Direct(c.read_sigil_name(b'@')?),
        Some(b'%') => Callee::Indirect(Val::Local(c.read_sigil_name(b'%')?)),
        _ => return Err("unsupported indirect or inline-asm call".into()),
    };
    let raw_args = c.read_balanced(b'(', b')')?;
    let inner = raw_args[1..raw_args.len() - 1].trim();
    let mut args = Vec::new();
    if !inner.is_empty() {
        for part in split_top_level_commas(inner) {
            let p = part.trim();
            if p.starts_with("metadata ") {
                continue;
            }
            if p.contains("byval(") || p.contains("inalloca(") {
                return Err(format!("unsupported aggregate ABI call arg `{p}`"));
            }
            let mut ac = Cursor::new(p);
            let aty = parse_type(&mut ac)?;
            skip_attrs(&mut ac);
            let aval = parse_val(&mut ac, Some(&aty))?;
            args.push((aty, aval));
        }
    }
    Ok((ret_ty, callee, args, is_varargs))
}

fn parse_call(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let (ret_ty, callee, args, is_varargs) = parse_call_core(c)?;
    Ok(ParsedInst::Call {
        dst,
        ret_ty,
        callee,
        args,
        is_varargs,
    })
}

fn parse_invoke(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let (ret_ty, callee, args, is_varargs) = parse_call_core(c)?;
    // Skip trailing call attributes (`#N`, `nounwind`, ...) and optional operand bundles
    // such as `[ "funclet"(token %11) ]` before `to label %normal unwind label %unwind`.
    loop {
        skip_attrs(c);
        c.skip_ws();
        if c.peek() == Some(b'[') {
            let _ = c.read_balanced(b'[', b']')?;
            continue;
        }
        break;
    }
    if !c.eat_keyword("to") || !c.eat_keyword("label") {
        return Err("malformed invoke (expected 'to label')".into());
    }
    let normal_target = c.read_sigil_name(b'%')?;
    if !c.eat_keyword("unwind") || !c.eat_keyword("label") {
        return Err("malformed invoke (expected 'unwind label')".into());
    }
    let unwind_target = c.read_sigil_name(b'%')?;
    Ok(ParsedInst::Invoke {
        dst,
        ret_ty,
        callee,
        args,
        is_varargs,
        normal_target,
        unwind_target,
    })
}

fn parse_freeze(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "freeze missing destination".to_string())?;
    let ty = parse_type(c)?;
    let val = parse_val(c, Some(&ty))?;
    Ok(ParsedInst::Freeze { dst, ty, val })
}

fn parse_ptradd(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "ptradd missing destination".to_string())?;
    while c.eat_keyword("inbounds") || c.eat_keyword("nuw") || c.eat_keyword("nusw") {}
    let ptr_ty = parse_type(c)?;
    let base = parse_val(c, Some(&ptr_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in ptradd".into());
    }
    let off_ty = parse_type(c)?;
    let off_val = parse_val(c, Some(&off_ty))?;
    Ok(ParsedInst::Gep {
        dst,
        base_ty: LlvmType::Int(8),
        base,
        indices: vec![(off_ty, off_val)],
    })
}

fn parse_extractvalue(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "extractvalue missing destination".to_string())?;
    let agg_ty = parse_type(c)?;
    let agg = parse_val(c, Some(&agg_ty))?;
    let mut indices = Vec::new();
    while c.eat_byte(b',') {
        indices.push(c.read_u64()? as usize);
    }
    if indices.is_empty() {
        return Err("extractvalue missing index".into());
    }
    Ok(ParsedInst::ExtractValue {
        dst,
        agg_ty,
        agg,
        indices,
    })
}

fn parse_insertvalue(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "insertvalue missing destination".to_string())?;
    let agg_ty = parse_type(c)?;
    let agg = parse_val(c, Some(&agg_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after insertvalue aggregate".into());
    }
    let elt_ty = parse_type(c)?;
    let elt = parse_val(c, Some(&elt_ty))?;
    let mut indices = Vec::new();
    while c.eat_byte(b',') {
        indices.push(c.read_u64()? as usize);
    }
    if indices.is_empty() {
        return Err("insertvalue missing index".into());
    }
    Ok(ParsedInst::InsertValue {
        dst,
        agg_ty,
        agg,
        elt_ty,
        elt,
        indices,
    })
}

fn parse_extractelement(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "extractelement missing destination".to_string())?;
    let vec_ty = parse_type(c)?;
    let vec = parse_val(c, Some(&vec_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' in extractelement".into());
    }
    let idx_ty = parse_type(c)?;
    let idx = parse_val(c, Some(&idx_ty))?;
    Ok(ParsedInst::ExtractElement {
        dst,
        vec_ty,
        vec,
        idx_ty,
        idx,
    })
}

fn parse_insertelement(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "insertelement missing destination".to_string())?;
    let vec_ty = parse_type(c)?;
    let vec = parse_val(c, Some(&vec_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after insertelement vector".into());
    }
    let elt_ty = parse_type(c)?;
    let elt = parse_val(c, Some(&elt_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after insertelement element".into());
    }
    let idx_ty = parse_type(c)?;
    let idx = parse_val(c, Some(&idx_ty))?;
    Ok(ParsedInst::InsertElement {
        dst,
        vec_ty,
        vec,
        elt_ty,
        elt,
        idx_ty,
        idx,
    })
}

fn parse_shufflevector(dst: Option<String>, c: &mut Cursor<'_>) -> Result<ParsedInst, String> {
    let dst = dst.ok_or_else(|| "shufflevector missing destination".to_string())?;
    let vec_ty = parse_type(c)?;
    let v1 = parse_val(c, Some(&vec_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after shufflevector v1".into());
    }
    let _vec_ty2 = parse_type(c)?;
    let v2 = parse_val(c, Some(&vec_ty))?;
    if !c.eat_byte(b',') {
        return Err("expected ',' after shufflevector v2".into());
    }
    let mask_ty = parse_type(c)?;
    let mask = parse_val(c, Some(&mask_ty))?;
    Ok(ParsedInst::ShuffleVector {
        dst,
        vec_ty,
        v1,
        v2,
        mask_ty,
        mask,
    })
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
    match val {
        Val::Local(name) => {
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
        Val::ConstGep { base, indices, .. } => {
            rewrite_val(base, map);
            for (_, v) in indices {
                rewrite_val(v, map);
            }
        }
        Val::Vector(elems) | Val::Struct(elems) => {
            for (_, v) in elems {
                rewrite_val(v, map);
            }
        }
        Val::Splat(_, inner) => rewrite_val(inner, map),
        _ => {}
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
        ParsedInst::Store { val, ptr, .. }
        | ParsedInst::AtomicRmw { ptr, val, .. } => {
            rewrite_val(val, map);
            rewrite_val(ptr, map);
        }
        ParsedInst::CmpXchg {
            ptr, cmp, new_val, ..
        } => {
            rewrite_val(ptr, map);
            rewrite_val(cmp, map);
            rewrite_val(new_val, map);
        }
        ParsedInst::Call { callee, args, .. } | ParsedInst::Invoke { callee, args, .. } => {
            if let Callee::Indirect(v) = callee {
                rewrite_val(v, map);
            }
            for (_, v) in args {
                rewrite_val(v, map);
            }
        }
        ParsedInst::ExtractValue { agg, .. } => rewrite_val(agg, map),
        ParsedInst::InsertValue { agg, elt, .. } => {
            rewrite_val(agg, map);
            rewrite_val(elt, map);
        }
        ParsedInst::ExtractElement { vec, idx, .. } => {
            rewrite_val(vec, map);
            rewrite_val(idx, map);
        }
        ParsedInst::InsertElement { vec, elt, idx, .. } => {
            rewrite_val(vec, map);
            rewrite_val(elt, map);
            rewrite_val(idx, map);
        }
        ParsedInst::ShuffleVector { v1, v2, mask, .. } => {
            rewrite_val(v1, map);
            rewrite_val(v2, map);
            rewrite_val(mask, map);
        }
        ParsedInst::BrCond { cond, .. } => rewrite_val(cond, map),
        ParsedInst::Switch { val, .. } => rewrite_val(val, map),
        ParsedInst::Ret { val: Some((_, v)) } => rewrite_val(v, map),
        _ => {}
    }
}

fn rename_val_rec(v: &mut Val, prefix: &str, param_map: &HashMap<String, Val>) {
    match v {
        Val::Local(name) => {
            if let Some(repl) = param_map.get(name.as_str()) {
                *v = repl.clone();
            } else {
                *name = format!("{prefix}{name}");
            }
        }
        Val::ConstGep { base, indices, .. } => {
            rename_val_rec(base, prefix, param_map);
            for (_, ev) in indices {
                rename_val_rec(ev, prefix, param_map);
            }
        }
        Val::Vector(elems) | Val::Struct(elems) => {
            for (_, ev) in elems {
                rename_val_rec(ev, prefix, param_map);
            }
        }
        Val::Splat(_, inner) => rename_val_rec(inner, prefix, param_map),
        _ => {}
    }
}

fn rename_inst_all(
    inst: &mut ParsedInst,
    prefix: &str,
    param_map: &HashMap<String, Val>,
) {
    let rename_v = |v: &mut Val| rename_val_rec(v, prefix, param_map);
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
        ParsedInst::AtomicRmw {
            dst, ptr, val, ..
        } => {
            rename_d(dst);
            rename_v(ptr);
            rename_v(val);
        }
        ParsedInst::CmpXchg {
            dst,
            ptr,
            cmp,
            new_val,
            ..
        } => {
            rename_d(dst);
            rename_v(ptr);
            rename_v(cmp);
            rename_v(new_val);
        }
        ParsedInst::Fence { .. } => {}
        ParsedInst::Call {
            dst, callee, args, ..
        } => {
            if let Some(d) = dst {
                rename_d(d);
            }
            if let Callee::Indirect(v) = callee {
                rename_v(v);
            }
            for (_, v) in args {
                rename_v(v);
            }
        }
        ParsedInst::Invoke {
            dst,
            callee,
            args,
            normal_target,
            unwind_target,
            ..
        } => {
            if let Some(d) = dst {
                rename_d(d);
            }
            if let Callee::Indirect(v) = callee {
                rename_v(v);
            }
            for (_, v) in args {
                rename_v(v);
            }
            rename_lbl(normal_target);
            rename_lbl(unwind_target);
        }
        ParsedInst::ExtractValue { dst, agg, .. } => {
            rename_d(dst);
            rename_v(agg);
        }
        ParsedInst::InsertValue { dst, agg, elt, .. } => {
            rename_d(dst);
            rename_v(agg);
            rename_v(elt);
        }
        ParsedInst::ExtractElement { dst, vec, idx, .. } => {
            rename_d(dst);
            rename_v(vec);
            rename_v(idx);
        }
        ParsedInst::InsertElement {
            dst, vec, elt, idx, ..
        } => {
            rename_d(dst);
            rename_v(vec);
            rename_v(elt);
            rename_v(idx);
        }
        ParsedInst::ShuffleVector {
            dst, v1, v2, mask, ..
        } => {
            rename_d(dst);
            rename_v(v1);
            rename_v(v2);
            rename_v(mask);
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
                    ..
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
                        is_seq_cst: false,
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
                    ParsedInst::Call {
                        callee: Callee::Direct(callee),
                        ..
                    } if is_ignorable_intrinsic(callee) => {}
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

fn visit_val_rec<F: FnMut(&Val)>(val: &Val, f: &mut F) {
    f(val);
    match val {
        Val::ConstGep { base, indices, .. } => {
            visit_val_rec(base, f);
            for (_, ev) in indices {
                visit_val_rec(ev, f);
            }
        }
        Val::Vector(elems) | Val::Struct(elems) => {
            for (_, ev) in elems {
                visit_val_rec(ev, f);
            }
        }
        Val::Splat(_, inner) => visit_val_rec(inner, f),
        _ => {}
    }
}

fn visit_inst_vals<F: FnMut(&Val)>(inst: &ParsedInst, f: &mut F) {
    match inst {
        ParsedInst::Alloca {
            count: Some((_, v)),
            ..
        } => visit_val_rec(v, f),
        ParsedInst::Phi { incoming, .. } => {
            for (v, _) in incoming {
                visit_val_rec(v, f);
            }
        }
        ParsedInst::BinOp { lhs, rhs, .. }
        | ParsedInst::ICmp { lhs, rhs, .. }
        | ParsedInst::FCmp { lhs, rhs, .. } => {
            visit_val_rec(lhs, f);
            visit_val_rec(rhs, f);
        }
        ParsedInst::FNeg { val, .. }
        | ParsedInst::Cast { val, .. }
        | ParsedInst::Freeze { val, .. } => visit_val_rec(val, f),
        ParsedInst::Select {
            cond, tval, fval, ..
        } => {
            visit_val_rec(cond, f);
            visit_val_rec(tval, f);
            visit_val_rec(fval, f);
        }
        ParsedInst::Gep { base, indices, .. } => {
            visit_val_rec(base, f);
            for (_, v) in indices {
                visit_val_rec(v, f);
            }
        }
        ParsedInst::Load { ptr, .. } => visit_val_rec(ptr, f),
        ParsedInst::Store { val, ptr, .. }
        | ParsedInst::AtomicRmw { ptr, val, .. } => {
            visit_val_rec(val, f);
            visit_val_rec(ptr, f);
        }
        ParsedInst::CmpXchg {
            ptr, cmp, new_val, ..
        } => {
            visit_val_rec(ptr, f);
            visit_val_rec(cmp, f);
            visit_val_rec(new_val, f);
        }
        ParsedInst::Call { callee, args, .. } | ParsedInst::Invoke { callee, args, .. } => {
            if let Callee::Indirect(v) = callee {
                visit_val_rec(v, f);
            }
            for (_, v) in args {
                visit_val_rec(v, f);
            }
        }
        ParsedInst::ExtractValue { agg, .. } => visit_val_rec(agg, f),
        ParsedInst::InsertValue { agg, elt, .. } => {
            visit_val_rec(agg, f);
            visit_val_rec(elt, f);
        }
        ParsedInst::ExtractElement { vec, idx, .. } => {
            visit_val_rec(vec, f);
            visit_val_rec(idx, f);
        }
        ParsedInst::InsertElement { vec, elt, idx, .. } => {
            visit_val_rec(vec, f);
            visit_val_rec(elt, f);
            visit_val_rec(idx, f);
        }
        ParsedInst::ShuffleVector { v1, v2, mask, .. } => {
            visit_val_rec(v1, f);
            visit_val_rec(v2, f);
            visit_val_rec(mask, f);
        }
        ParsedInst::BrCond { cond, .. } => visit_val_rec(cond, f),
        ParsedInst::Switch { val, .. } => visit_val_rec(val, f),
        ParsedInst::Ret { val: Some((_, v)) } => visit_val_rec(v, f),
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

        // Find the first call either passing an alloca-derived pointer to a local defined callee,
        // or calling a small internal helper whose signature uses > MAX_PARAMS or aggregate types.
        let mut target_site: Option<(usize, usize, String)> = None;
        'search: for (bi, b) in func.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if let ParsedInst::Call {
                    callee: Callee::Direct(callee),
                    args,
                    ..
                } = inst
                {
                    if is_ignorable_intrinsic(callee) || callee.starts_with("llvm.") {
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
                        let passes_alloca = !alloca_derived.is_empty()
                            && args.iter().any(|(_, v)| {
                                matches!(v, Val::Local(n) if alloca_derived.contains(n))
                            });
                        let needs_abi_inline = cf.is_internal
                            && ((cf.ret_ty != LlvmType::Void && !cf.ret_ty.is_scalar_value())
                                || cf.params.iter().any(|(pty, _)| !pty.is_scalar_value())
                                || cf.params.len() > MAX_PARAMS);
                        if !passes_alloca && !needs_abi_inline {
                            continue;
                        }
                        let c_insts: usize = cf.blocks.iter().map(|cb| cb.insts.len()).sum();
                        let has_unsup = cf.blocks.iter().any(|cb| {
                            cb.insts
                                .iter()
                                .any(|i| matches!(i, ParsedInst::Unsupported(_)))
                        });
                        if c_insts <= MAX_INLINE_CALLEE_INSTS
                            && !has_unsup
                            && func.blocks.len() + cf.blocks.len() <= MAX_LABELS / 2
                        {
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
                matches!(
                    i,
                    ParsedInst::Call { callee: Callee::Direct(c), .. }
                        | ParsedInst::Invoke { callee: Callee::Direct(c), .. }
                        if c == &callee_name || c == &func.name
                )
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
// 3b. CFG Simplification & Jump-Threading (Reduces Labels/Fixups Under Hardware Limits)
// ============================================================================

fn collect_block_succs(block: &ParsedBlock, out: &mut Vec<String>) {
    if let Some(term) = block.insts.last() {
        match term {
            ParsedInst::BrUncond { target } => out.push(target.clone()),
            ParsedInst::BrCond {
                true_target,
                false_target,
                ..
            } => {
                out.push(true_target.clone());
                if false_target != true_target {
                    out.push(false_target.clone());
                }
            }
            ParsedInst::Switch {
                default_target,
                cases,
                ..
            } => {
                out.push(default_target.clone());
                for (_, t) in cases {
                    if !out.contains(t) {
                        out.push(t.clone());
                    }
                }
            }
            ParsedInst::Invoke { normal_target, .. } => {
                // Only follow the normal execution path; unwind/landingpad/cleanuppad blocks
                // become unreachable and are pruned cleanly by `simplify_cfg`.
                out.push(normal_target.clone());
            }
            _ => {}
        }
    }
}

fn rewrite_term_target(term: &mut ParsedInst, from: &str, to: &str) -> bool {
    let mut changed = false;
    match term {
        ParsedInst::BrUncond { target } => {
            if target == from {
                *target = to.to_string();
                changed = true;
            }
        }
        ParsedInst::Invoke { normal_target, .. } => {
            if normal_target == from {
                *normal_target = to.to_string();
                changed = true;
            }
        }
        ParsedInst::BrCond {
            true_target,
            false_target,
            ..
        } => {
            if true_target == from {
                *true_target = to.to_string();
                changed = true;
            }
            if false_target == from {
                *false_target = to.to_string();
                changed = true;
            }
        }
        ParsedInst::Switch {
            default_target,
            cases,
            ..
        } => {
            if default_target == from {
                *default_target = to.to_string();
                changed = true;
            }
            for (_, t) in cases {
                if t == from {
                    *t = to.to_string();
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

/// Fold constant branches/switches, prune unreachable blocks, merge linear single-predecessor
/// chains (`A -> B`), thread empty trampoline blocks (`br label %next`), and deduplicate
/// trivial constant-return blocks before label assignment.
fn simplify_cfg(func: &mut ParsedFunc) {
    // Desugar `invoke` into `call` + `br label %normal_target` upfront so unwind blocks
    // become unreachable and linear `invoke -> normal_cont` chains merge cleanly!
    for b in &mut func.blocks {
        if let Some(ParsedInst::Invoke { .. }) = b.insts.last() {
            if let Some(ParsedInst::Invoke {
                dst,
                ret_ty,
                callee,
                args,
                is_varargs,
                normal_target,
                ..
            }) = b.insts.pop()
            {
                b.insts.push(ParsedInst::Call {
                    dst,
                    ret_ty,
                    callee,
                    args,
                    is_varargs,
                });
                b.insts.push(ParsedInst::BrUncond {
                    target: normal_target,
                });
            }
        }
    }

    if func.blocks.len() <= 1 {
        return;
    }

    for _round in 0..256 {
        let mut changed = false;

        // 1. Fold constant / degenerate terminators.
        for b in &mut func.blocks {
            let Some(term) = b.insts.last_mut() else {
                continue;
            };
            match term {
                ParsedInst::BrCond {
                    cond,
                    true_target,
                    false_target,
                } => {
                    if true_target == false_target {
                        let t = true_target.clone();
                        *term = ParsedInst::BrUncond { target: t };
                        changed = true;
                    } else if let Val::Int(c) = cond {
                        let t = if *c != 0 {
                            true_target.clone()
                        } else {
                            false_target.clone()
                        };
                        *term = ParsedInst::BrUncond { target: t };
                        changed = true;
                    }
                }
                ParsedInst::Switch {
                    val,
                    default_target,
                    cases,
                    ..
                } => {
                    if let Val::Int(c) = *val {
                        let target = cases
                            .iter()
                            .find(|(cv, _)| *cv == c)
                            .map(|(_, t)| t.clone())
                            .unwrap_or_else(|| default_target.clone());
                        *term = ParsedInst::BrUncond { target };
                        changed = true;
                    } else {
                        let before = cases.len();
                        let def = default_target.clone();
                        cases.retain(|(_, t)| t != &def);
                        if cases.len() != before {
                            changed = true;
                        }
                        if cases.is_empty() {
                            *term = ParsedInst::BrUncond { target: def };
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Prune unreachable blocks via BFS from entry `blocks[0]`.
        let label_to_idx: HashMap<String, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label.clone(), i))
            .collect();
        let mut reachable = vec![false; func.blocks.len()];
        let mut queue = Vec::new();
        reachable[0] = true;
        queue.push(0usize);
        let mut qhead = 0usize;
        let mut succs = Vec::new();
        while qhead < queue.len() {
            let bi = queue[qhead];
            qhead += 1;
            succs.clear();
            collect_block_succs(&func.blocks[bi], &mut succs);
            for s in &succs {
                if let Some(&si) = label_to_idx.get(s.as_str()) {
                    if !reachable[si] {
                        reachable[si] = true;
                        queue.push(si);
                    }
                }
            }
        }
        if reachable.iter().any(|&r| !r) {
            let mut keep_idx = 0usize;
            func.blocks.retain(|_| {
                let keep = reachable[keep_idx];
                keep_idx += 1;
                keep
            });
            changed = true;
        }

        // Build exact predecessor map from live CFG edges.
        let mut preds: HashMap<String, Vec<String>> = HashMap::new();
        for b in &func.blocks {
            preds.entry(b.label.clone()).or_default();
        }
        for b in &func.blocks {
            succs.clear();
            collect_block_succs(b, &mut succs);
            for s in &succs {
                if let Some(pl) = preds.get_mut(s.as_str()) {
                    if !pl.contains(&b.label) {
                        pl.push(b.label.clone());
                    }
                }
            }
        }

        // Prune stale PHI incoming entries and collapse trivial single-value PHIs.
        let mut phi_repl: HashMap<String, Val> = HashMap::new();
        for b in &mut func.blocks {
            let live_preds = preds.get(&b.label).cloned().unwrap_or_default();
            let mut new_insts = Vec::with_capacity(b.insts.len());
            for inst in b.insts.drain(..) {
                if let ParsedInst::Phi {
                    dst,
                    ty,
                    mut incoming,
                } = inst
                {
                    let before = incoming.len();
                    incoming.retain(|(_, p)| live_preds.contains(p));
                    if incoming.len() != before {
                        changed = true;
                    }
                    // Deduplicate identical predecessor entries and check for single unique value.
                    let mut unique_val: Option<Val> = None;
                    let mut all_same = !incoming.is_empty();
                    for (v, _) in &incoming {
                        if matches!(v, Val::Local(n) if n == &dst) {
                            continue;
                        }
                        match &unique_val {
                            None => unique_val = Some(v.clone()),
                            Some(prev) if prev == v => {}
                            Some(_) => {
                                all_same = false;
                                break;
                            }
                        }
                    }
                    if all_same {
                        if let Some(sv) = unique_val {
                            phi_repl.insert(dst, sv);
                            changed = true;
                            continue;
                        }
                    }
                    new_insts.push(ParsedInst::Phi { dst, ty, incoming });
                } else {
                    new_insts.push(inst);
                }
            }
            b.insts = new_insts;
        }
        if !phi_repl.is_empty() {
            for b in &mut func.blocks {
                for inst in &mut b.insts {
                    rewrite_inst_vals(inst, &phi_repl);
                }
            }
        }

        // 3. Merge linear single-predecessor chain `A -> B` (`A` ends with `BrUncond(B)`).
        let entry_label = func.blocks[0].label.clone();
        let mut merged_one = false;
        for ai in 0..func.blocks.len() {
            let target_b = match func.blocks[ai].insts.last() {
                Some(ParsedInst::BrUncond { target }) => target.clone(),
                _ => continue,
            };
            let label_a = func.blocks[ai].label.clone();
            if target_b == entry_label || target_b == label_a {
                continue;
            }
            let b_preds = preds.get(&target_b).map(|v| v.as_slice()).unwrap_or(&[]);
            if b_preds.len() != 1 || b_preds[0] != label_a {
                continue;
            }
            let Some(bi) = func.blocks.iter().position(|b| b.label == target_b) else {
                continue;
            };
            let block_b = func.blocks.remove(bi);
            let new_ai = if bi < ai { ai - 1 } else { ai };
            func.blocks[new_ai].insts.pop(); // remove BrUncond(B)

            // Resolve any remaining 1-pred PHIs in B before splicing.
            let mut local_repl: HashMap<String, Val> = HashMap::new();
            for inst in block_b.insts {
                if let ParsedInst::Phi { dst, incoming, .. } = inst {
                    if let Some((v, _)) = incoming.into_iter().next() {
                        local_repl.insert(dst, v);
                    }
                } else {
                    func.blocks[new_ai].insts.push(inst);
                }
            }
            // Rewrite PHI predecessor references `B -> A` across the function.
            for b in &mut func.blocks {
                for inst in &mut b.insts {
                    if !local_repl.is_empty() {
                        rewrite_inst_vals(inst, &local_repl);
                    }
                    if let ParsedInst::Phi { incoming, .. } = inst {
                        for (_, pred) in incoming {
                            if *pred == target_b {
                                *pred = label_a.clone();
                            }
                        }
                    }
                }
            }
            changed = true;
            merged_one = true;
            break;
        }
        if merged_one {
            continue;
        }

        // 4. Thread empty jump-only trampoline blocks (`B` has only `[BrUncond(C)]`).
        let mut threaded_one = false;
        for bi in 1..func.blocks.len() {
            if func.blocks[bi].insts.len() != 1 {
                continue;
            }
            let target_c = match &func.blocks[bi].insts[0] {
                ParsedInst::BrUncond { target } => target.clone(),
                _ => continue,
            };
            let label_b = func.blocks[bi].label.clone();
            if target_c == label_b {
                continue;
            }
            let b_preds = preds.get(&label_b).cloned().unwrap_or_default();
            if b_preds.is_empty() {
                continue;
            }
            let Some(ci) = func.blocks.iter().position(|b| b.label == target_c) else {
                continue;
            };
            // Verify threading every `P -> B` directly to `P -> C` causes no PHI conflict in `C`.
            let mut safe = true;
            for inst in &func.blocks[ci].insts {
                if let ParsedInst::Phi { incoming, .. } = inst {
                    if let Some((vb, _)) = incoming.iter().find(|(_, p)| p == &label_b) {
                        for p in &b_preds {
                            if let Some((vp, _)) = incoming.iter().find(|(_, pr)| pr == p) {
                                if vp != vb {
                                    safe = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe {
                continue;
            }

            // Update PHIs in `C`: replace `(v_B, B)` with `(v_B, P)` for each pred `P` of `B`.
            for inst in &mut func.blocks[ci].insts {
                if let ParsedInst::Phi { incoming, .. } = inst {
                    if let Some(pos) = incoming.iter().position(|(_, p)| p == &label_b) {
                        let (vb, _) = incoming.remove(pos);
                        for p in &b_preds {
                            if !incoming.iter().any(|(_, pr)| pr == p) {
                                incoming.push((vb.clone(), p.clone()));
                            }
                        }
                    }
                }
            }
            // Rewrite every terminator target `B -> C`.
            for b in &mut func.blocks {
                if let Some(term) = b.insts.last_mut() {
                    rewrite_term_target(term, &label_b, &target_c);
                }
            }
            func.blocks.remove(bi);
            changed = true;
            threaded_one = true;
            break;
        }
        if threaded_one {
            continue;
        }

        // 5. Deduplicate identical trivial single-instruction `ret` / `unreachable` blocks.
        let mut canonical_ret: HashMap<String, String> = HashMap::new();
        let mut dup_redirects: Vec<(String, String)> = Vec::new();
        for bi in 1..func.blocks.len() {
            if func.blocks[bi].insts.len() != 1 {
                continue;
            }
            let key = match &func.blocks[bi].insts[0] {
                ParsedInst::Unreachable => Some("unreachable".to_string()),
                ParsedInst::Ret { val: None } => Some("ret_void".to_string()),
                ParsedInst::Ret {
                    val: Some((ty, Val::Int(k))),
                } => Some(format!("ret_int_{ty:?}_{k}")),
                ParsedInst::Ret {
                    val: Some((ty, Val::Undef)),
                } => Some(format!("ret_undef_{ty:?}")),
                _ => None,
            };
            if let Some(k) = key {
                if let Some(canon) = canonical_ret.get(&k) {
                    dup_redirects.push((func.blocks[bi].label.clone(), canon.clone()));
                } else {
                    canonical_ret.insert(k, func.blocks[bi].label.clone());
                }
            }
        }
        if !dup_redirects.is_empty() {
            let dead_set: HashSet<String> =
                dup_redirects.iter().map(|(from, _)| from.clone()).collect();
            for b in &mut func.blocks {
                if let Some(term) = b.insts.last_mut() {
                    for (from, to) in &dup_redirects {
                        rewrite_term_target(term, from, to);
                    }
                }
            }
            func.blocks.retain(|b| !dead_set.contains(&b.label));
            changed = true;
        }

        if !changed {
            break;
        }
    }
}

// ============================================================================
// 4. Alloca SROA Analysis
// ============================================================================

struct StackAllocaSlot {
    /// SSA name of the escaping `alloca` instruction.
    name: String,
    /// Aligned byte offset within the function's local stack-frame alloca region.
    offset: u64,
    /// Slot byte size (`1..=MAX_ALLOCA_BYTES`).
    size: u16,
}

struct SroaPlan {
    /// Promoted-only SSA pointer value name -> `(root_alloca_name, byte_offset)`.
    ptr_map: HashMap<String, (String, i64)>,
    /// Promoted `(root_alloca_name, byte_offset)` -> `slot_vreg`.
    slot_vregs: HashMap<(String, i64), u16>,
    /// Promoted `(root_alloca_name, byte_offset)` -> `slot_size_bytes`.
    slot_sizes: HashMap<(String, i64), u64>,
    /// Escaping static allocas lowered to `IrOp::StackAddr` in the local stack frame.
    stack_allocas: Vec<StackAllocaSlot>,
}

fn eval_const_gep_offset(
    base_ty: &LlvmType,
    indices: &[(LlvmType, Val)],
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
) -> Option<i64> {
    if indices.is_empty() {
        return Some(0);
    }
    let mut total: i64 = 0;
    let first_idx = match indices[0].1 {
        Val::Int(n) => n as i64,
        _ => return None,
    };
    let (bsz, bal) = type_size_align(base_ty, structs, ptr_size, 0).ok()?;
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
                    struct_field_offset_and_type(packed, &fields, iv as usize, structs, ptr_size)
                        .ok()?;
                total = total.checked_add(foff as i64)?;
                cur_ty = fty;
            }
            LlvmType::Array(_, elem) => {
                let (esz, eal) = type_size_align(&elem, structs, ptr_size, 0).ok()?;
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
    ptr_size: u64,
    next_reg: &mut u16,
) -> Result<SroaPlan, String> {
    let mut ptr_map: HashMap<String, (String, i64)> = HashMap::new();
    let mut escaped: HashSet<String> = HashSet::new();
    // Deterministic allocation order: `(name, total_bytes, effective_align)`.
    let mut alloca_meta: Vec<(String, u64, u64)> = Vec::new();
    let mut seen_allocas: HashSet<String> = HashSet::new();

    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Alloca {
                dst,
                ty,
                count,
                align,
            } = inst
            {
                let elem_count: u64 = match count {
                    None => 1,
                    Some((_, Val::Int(n))) if *n > 0 => *n as u64,
                    Some(_) => return Err(format!("dynamic VLA alloca `%{dst}`")),
                };
                let (ty_size, ty_align) = type_size_align(ty, structs, ptr_size, 0)
                    .map_err(|e| format!("alloca `%{dst}` layout error: {e}"))?;
                let total_size = if elem_count == 1 {
                    ty_size
                } else {
                    let stride = align_up(ty_size, ty_align);
                    elem_count
                        .checked_mul(stride)
                        .ok_or_else(|| format!("alloca `%{dst}` size overflow"))?
                };
                let eff_align = (*align).max(ty_align).max(8);
                if seen_allocas.insert(dst.clone()) {
                    alloca_meta.push((dst.clone(), total_size.max(1), eff_align));
                }
                ptr_map.insert(dst.clone(), (dst.clone(), 0));
            }
        }
    }

    if ptr_map.is_empty() {
        return Ok(SroaPlan {
            ptr_map,
            slot_vregs: HashMap::new(),
            slot_sizes: HashMap::new(),
            stack_allocas: Vec::new(),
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
                            if let Some(delta) =
                                eval_const_gep_offset(base_ty, indices, structs, ptr_size)
                            {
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
    let mut slot_is_f32: HashMap<(String, i64), bool> = HashMap::new();
    // Deferred validation for constant-length memset/memcpy/memmove on alloca pointers:
    // (root, start_off, len, require_full_coverage)
    let mut alloca_mem_ranges: Vec<(String, i64, i64, bool)> = Vec::new();
    // Deferred validation for alloca-to-alloca memcpy: (dst_root, dst_off, src_root, src_off, len)
    let mut alloca_pair_copies: Vec<(String, i64, String, i64, i64)> = Vec::new();

    let mark_if_alloca_ptr = |v: &Val,
                              ptr_map: &HashMap<String, (String, i64)>,
                              escaped: &mut HashSet<String>| {
        if let Val::Local(n) = v {
            if let Some((root, _)) = ptr_map.get(n) {
                escaped.insert(root.clone());
            }
        }
    };

    let mut record_slot = |root: String, off: i64, sz: u64, is_f32: bool, escaped: &mut HashSet<String>| {
        let key = (root.clone(), off);
        if let Some(&prev_sz) = slot_access_sizes.get(&key) {
            if prev_sz != sz {
                // Mixed-width type-punning at the same offset -> lower via real stack memory.
                escaped.insert(root.clone());
            }
        } else {
            slot_access_sizes.insert(key.clone(), sz);
        }
        if let Some(&prev_f32) = slot_is_f32.get(&key) {
            if prev_f32 != is_f32 {
                // `float` (f64-promoted in vregs) <-> `i32` type-punning -> lower via real stack memory.
                escaped.insert(root);
            }
        } else {
            slot_is_f32.insert(key, is_f32);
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
                    if ty.is_scalar_value() {
                        if let Ok((sz, _)) = type_size_align(ty, structs, ptr_size, 0) {
                            record_slot(root, off, sz, matches!(ty, LlvmType::Float), &mut escaped);
                        } else {
                            escaped.insert(root);
                        }
                    } else if let Ok(lane_offs) = agg_lane_byte_offsets(ty, structs, ptr_size) {
                        for (loff, lty) in lane_offs {
                            if let Ok((sz, _)) = type_size_align(&lty, structs, ptr_size, 0) {
                                record_slot(
                                    root.clone(),
                                    off + loff as i64,
                                    sz,
                                    matches!(lty, LlvmType::Float),
                                    &mut escaped,
                                );
                            } else {
                                escaped.insert(root.clone());
                            }
                        }
                    } else {
                        escaped.insert(root);
                    }
                }
                ParsedInst::Store {
                    ty,
                    val,
                    ptr: Val::Local(p),
                    ..
                } if ptr_map.contains_key(p) => {
                    visit_val_rec(val, &mut |v| mark_if_alloca_ptr(v, &ptr_map, &mut escaped));
                    let (root, off) = ptr_map.get(p).unwrap().clone();
                    if ty.is_scalar_value() {
                        if let Ok((sz, _)) = type_size_align(ty, structs, ptr_size, 0) {
                            record_slot(root, off, sz, matches!(ty, LlvmType::Float), &mut escaped);
                        } else {
                            escaped.insert(root);
                        }
                    } else if let Ok(lane_offs) = agg_lane_byte_offsets(ty, structs, ptr_size) {
                        for (loff, lty) in lane_offs {
                            if let Ok((sz, _)) = type_size_align(&lty, structs, ptr_size, 0) {
                                record_slot(
                                    root.clone(),
                                    off + loff as i64,
                                    sz,
                                    matches!(lty, LlvmType::Float),
                                    &mut escaped,
                                );
                            } else {
                                escaped.insert(root.clone());
                            }
                        }
                    } else {
                        escaped.insert(root);
                    }
                }
                ParsedInst::Call {
                    callee: Callee::Direct(callee),
                    ..
                } if is_ignorable_intrinsic(callee) => {}
                ParsedInst::Call {
                    callee: Callee::Direct(callee),
                    args,
                    ..
                } if is_memset_intrinsic(callee) && args.len() >= 3 => {
                    visit_val_rec(&args[1].1, &mut |v| {
                        mark_if_alloca_ptr(v, &ptr_map, &mut escaped)
                    });
                    visit_val_rec(&args[2].1, &mut |v| {
                        mark_if_alloca_ptr(v, &ptr_map, &mut escaped)
                    });
                    if let Val::Local(dp) = &args[0].1 {
                        if let Some((root, off)) = ptr_map.get(dp).cloned() {
                            if let Val::Int(len) = args[2].1 {
                                if (0..=4096).contains(&len) {
                                    alloca_mem_ranges.push((root, off, len as i64, false));
                                } else {
                                    escaped.insert(root);
                                }
                            } else {
                                escaped.insert(root);
                            }
                        }
                    }
                }
                ParsedInst::Call {
                    callee: Callee::Direct(callee),
                    args,
                    ..
                } if (is_memcpy_intrinsic(callee) || is_memmove_intrinsic(callee))
                    && args.len() >= 3 =>
                {
                    visit_val_rec(&args[2].1, &mut |v| {
                        mark_if_alloca_ptr(v, &ptr_map, &mut escaped)
                    });
                    let dst_a = match &args[0].1 {
                        Val::Local(p) => ptr_map.get(p).cloned(),
                        _ => None,
                    };
                    let src_a = match &args[1].1 {
                        Val::Local(p) => ptr_map.get(p).cloned(),
                        _ => None,
                    };
                    match (dst_a, src_a) {
                        (None, None) => {}
                        (Some((dr, doff)), None) => {
                            if let Val::Int(len) = args[2].1 {
                                if (0..=4096).contains(&len) {
                                    alloca_mem_ranges.push((dr, doff, len as i64, false));
                                } else {
                                    escaped.insert(dr);
                                }
                            } else {
                                escaped.insert(dr);
                            }
                        }
                        (None, Some((sr, soff))) => {
                            if let Val::Int(len) = args[2].1 {
                                if (0..=256).contains(&len) {
                                    alloca_mem_ranges.push((sr, soff, len as i64, true));
                                } else {
                                    escaped.insert(sr);
                                }
                            } else {
                                escaped.insert(sr);
                            }
                        }
                        (Some((dr, doff)), Some((sr, soff))) => {
                            if let Val::Int(len) = args[2].1 {
                                if (0..=256).contains(&len) {
                                    alloca_mem_ranges.push((dr.clone(), doff, len as i64, false));
                                    alloca_mem_ranges.push((sr.clone(), soff, len as i64, false));
                                    alloca_pair_copies.push((dr, doff, sr, soff, len as i64));
                                } else {
                                    escaped.insert(dr);
                                    escaped.insert(sr);
                                }
                            } else {
                                escaped.insert(dr);
                                escaped.insert(sr);
                            }
                        }
                    }
                }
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
    for (root, ranges) in &mut by_root {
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

    // Validate deferred memset/memcpy ranges against accessed SROA slots:
    // - Never allow a range to partially split an accessed slot.
    // - If `require_full_coverage` (copying alloca -> external memory), every byte in
    //   `[start, start + len)` must be covered by SROA slots so no unwritten bytes escape.
    for (root, start, len, req_full) in &alloca_mem_ranges {
        let end = start.saturating_add(*len);
        let slots = by_root.get(root).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut covered = 0i64;
        for &(off, sz) in slots {
            let send = off + (sz as i64);
            if send <= *start || off >= end {
                continue;
            }
            if off < *start || send > end {
                escaped.insert(root.clone());
                break;
            }
            covered += sz as i64;
        }
        if *req_full && covered != *len {
            escaped.insert(root.clone());
        }
    }

    // Validate alloca-to-alloca copies: every destination slot inside `[doff, doff + len)`
    // must have an identically sized source slot at the matching relative offset.
    for (dr, doff, sr, soff, len) in &alloca_pair_copies {
        let dend = doff.saturating_add(*len);
        let dslots = by_root.get(dr).map(|v| v.as_slice()).unwrap_or(&[]);
        for &(off, sz) in dslots {
            let send = off + (sz as i64);
            if send <= *doff || off >= dend {
                continue;
            }
            let rel = off - *doff;
            let expected_s = soff + rel;
            if slot_access_sizes.get(&(sr.clone(), expected_s)) != Some(&sz) {
                escaped.insert(dr.clone());
                escaped.insert(sr.clone());
                break;
            }
        }
    }

    // If the destination of an alloca-to-alloca copy escaped to stack memory, also lower the
    // source to stack memory (fixed point) so no uninitialized/untracked bytes are skipped.
    loop {
        let mut changed = false;
        for (dr, _, sr, _, _) in &alloca_pair_copies {
            if escaped.contains(dr) && !escaped.contains(sr) {
                escaped.insert(sr.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Assign local stack-frame slots (`IrOp::StackAddr`) for all escaping static allocas,
    // while keeping non-escaping allocas promoted in zero-overhead SROA registers.
    let mut stack_allocas: Vec<StackAllocaSlot> = Vec::new();
    if !escaped.is_empty() {
        ptr_map.retain(|_, (root, _)| !escaped.contains(root));
        slot_access_sizes.retain(|(root, _), _| !escaped.contains(root));

        let mut next_alloca_off: u64 = 0;
        for (name, total_size, eff_align) in &alloca_meta {
            if !escaped.contains(name) {
                continue;
            }
            let slot_size = (*total_size).max(1);
            if slot_size > MAX_ALLOCA_BYTES {
                return Err(format!(
                    "escaping alloca `%{name}` size {slot_size} exceeds max stack frame ({MAX_ALLOCA_BYTES} bytes)"
                ));
            }
            let align = if eff_align.is_power_of_two() {
                (*eff_align).clamp(8, 64)
            } else {
                8
            };
            let aligned_off = align_up(next_alloca_off, align);
            let end_off = aligned_off
                .checked_add(slot_size)
                .ok_or_else(|| format!("local stack frame overflow for alloca `%{name}`"))?;
            if end_off > MAX_ALLOCA_BYTES {
                return Err(format!(
                    "local stack frame size {end_off} exceeds max ({MAX_ALLOCA_BYTES} bytes)"
                ));
            }
            stack_allocas.push(StackAllocaSlot {
                name: name.clone(),
                offset: aligned_off,
                size: slot_size as u16,
            });
            next_alloca_off = end_off;
        }
    }

    // Allocate a dedicated scalar vreg for each promoted `(root, off)` slot in deterministic order.
    let mut slot_keys: Vec<(String, i64)> = slot_access_sizes.keys().cloned().collect();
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
        slot_sizes: slot_access_sizes,
        stack_allocas,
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
        || name == "llvm.prefetch"
        || name.starts_with("llvm.prefetch.")
        || name == "llvm.sideeffect"
        || name == "llvm.trap"
        || name == "llvm.debugtrap"
        || name == "llvm.ubsantrap"
}

fn is_memcpy_intrinsic(name: &str) -> bool {
    name.starts_with("llvm.memcpy.")
}

fn is_memmove_intrinsic(name: &str) -> bool {
    name.starts_with("llvm.memmove.")
}

fn is_memset_intrinsic(name: &str) -> bool {
    name.starts_with("llvm.memset.")
}

/// Map standard C `<math.h>` / `<cmath>` floating-point calls (`sqrt`, `sqrtf`, `fma`, `fmaf`,
/// `fabs`, `copysign`, `floor`, `ceil`, `trunc`, `round`, `fmin`, `fmax`, `fmod`, `ldexp`,
/// `log`, `log2`, `log10`, `exp`, `exp2`) to in-register LLVM intrinsic names so they never
/// fall through to GPR-only `IrOp::CallExtern` (`XMM0` vs `RCX`/`RAX` ABI mismatch).
fn map_libm_to_llvm_intrinsic(
    name: &str,
    ret_ty: &LlvmType,
    args: &[(LlvmType, Val)],
) -> Option<&'static str> {
    if !ret_ty.is_float_ty() {
        return None;
    }
    match (name, args) {
        ("sqrt", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.sqrt.f64"),
        ("sqrtf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.sqrt.f32"),
        ("fabs", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.fabs.f64"),
        ("fabsf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.fabs.f32"),
        ("floor", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.floor.f64"),
        ("floorf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.floor.f32"),
        ("ceil", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.ceil.f64"),
        ("ceilf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.ceil.f32"),
        ("trunc", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.trunc.f64"),
        ("truncf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.trunc.f32"),
        ("round" | "rint" | "nearbyint", [(LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.round.f64")
        }
        ("roundf" | "rintf" | "nearbyintf", [(LlvmType::Float, _)])
            if *ret_ty == LlvmType::Float =>
        {
            Some("llvm.round.f32")
        }
        ("log", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.log.f64"),
        ("logf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.log.f32"),
        ("log2", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.log2.f64"),
        ("log2f", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.log2.f32"),
        ("log10", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.log10.f64"),
        ("log10f", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.log10.f32"),
        ("exp", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.exp.f64"),
        ("expf", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.exp.f32"),
        ("exp2", [(LlvmType::Double, _)]) if *ret_ty == LlvmType::Double => Some("llvm.exp2.f64"),
        ("exp2f", [(LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => Some("llvm.exp2.f32"),
        ("copysign", [(LlvmType::Double, _), (LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.copysign.f64")
        }
        ("copysignf", [(LlvmType::Float, _), (LlvmType::Float, _)])
            if *ret_ty == LlvmType::Float =>
        {
            Some("llvm.copysign.f32")
        }
        ("fmin", [(LlvmType::Double, _), (LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.minnum.f64")
        }
        ("fminf", [(LlvmType::Float, _), (LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => {
            Some("llvm.minnum.f32")
        }
        ("fmax", [(LlvmType::Double, _), (LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.maxnum.f64")
        }
        ("fmaxf", [(LlvmType::Float, _), (LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => {
            Some("llvm.maxnum.f32")
        }
        ("fmod", [(LlvmType::Double, _), (LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.fmod.f64")
        }
        ("fmodf", [(LlvmType::Float, _), (LlvmType::Float, _)]) if *ret_ty == LlvmType::Float => {
            Some("llvm.fmod.f32")
        }
        ("ldexp" | "scalbn", [(LlvmType::Double, _), (LlvmType::Int(32), _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.ldexp.f64.i32")
        }
        ("ldexpf" | "scalbnf", [(LlvmType::Float, _), (LlvmType::Int(32), _)])
            if *ret_ty == LlvmType::Float =>
        {
            Some("llvm.ldexp.f32.i32")
        }
        ("fma", [(LlvmType::Double, _), (LlvmType::Double, _), (LlvmType::Double, _)])
            if *ret_ty == LlvmType::Double =>
        {
            Some("llvm.fma.f64")
        }
        ("fmaf", [(LlvmType::Float, _), (LlvmType::Float, _), (LlvmType::Float, _)])
            if *ret_ty == LlvmType::Float =>
        {
            Some("llvm.fma.f32")
        }
        _ => None,
    }
}

struct LoweredFuncDraft {
    name: String,
    linkage: SymbolLinkage,
    param_count: u32,
    reg_count: u32,
    insts: Vec<IrInst>,
    /// Indices into `insts` for intra-module `IrOp::Call` instructions and their target callee names.
    call_sites: Vec<(usize, String)>,
    /// Indices into `insts` for `IrOp::CallExtern` / `IrOp::GlobalAddr` and their symbol names.
    extern_sym_refs: Vec<(usize, String)>,
}

fn lower_module(
    parsed: &ParsedModule,
    parallel: bool,
) -> Result<(IrModule, LlvmImportReport), String> {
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
    let func_linkages: HashMap<String, SymbolLinkage> = parsed
        .funcs
        .iter()
        .map(|f| (f.name.clone(), f.linkage))
        .collect();

    let lowered_results = par_map_indexed(&parsed.funcs, parallel, |f| {
        lower_single_function(f, &parsed.structs, parsed.ptr_size, &func_map, &func_linkages)
    });

    let mut drafts: Vec<LoweredFuncDraft> = Vec::with_capacity(parsed.funcs.len());
    for (f, res) in parsed.funcs.iter().zip(lowered_results) {
        match res {
            Ok(draft) => drafts.push(draft),
            Err(reason) => {
                report.skipped_fns += 1;
                report.skip_reasons.push((f.name.clone(), reason));
            }
        }
    }

    // Iteratively resolve intra-module calls whose target was skipped:
    // - If the skipped callee has external/non-internal linkage, convert `IrOp::Call` into
    //   `IrOp::CallExtern` so the host linker resolves it against the native `.obj`!
    // - Only drop the caller if the skipped callee had `internal`/`private` linkage (invisible
    //   across `.obj` boundaries).
    loop {
        let live: HashSet<String> = drafts.iter().map(|d| d.name.clone()).collect();
        let mut next_drafts = Vec::with_capacity(drafts.len());
        let mut dropped_any = false;
        for mut d in drafts {
            let mut blocked_internal: Option<String> = None;
            for (_, callee) in &d.call_sites {
                if !live.contains(callee.as_str())
                    && func_map
                        .get(callee.as_str())
                        .is_some_and(|f| f.is_internal)
                {
                    blocked_internal = Some(callee.clone());
                    break;
                }
            }
            if let Some(bad_callee) = blocked_internal {
                report.skipped_fns += 1;
                report.skip_reasons.push((
                    d.name,
                    format!("calls skipped internal function @{bad_callee}"),
                ));
                dropped_any = true;
            } else {
                let mut kept_calls = Vec::with_capacity(d.call_sites.len());
                for (inst_idx, callee) in d.call_sites.drain(..) {
                    if live.contains(callee.as_str()) {
                        kept_calls.push((inst_idx, callee));
                    } else {
                        d.insts[inst_idx].op = IrOp::CallExtern as u16;
                        d.insts[inst_idx].imm = 0;
                        d.extern_sym_refs.push((inst_idx, callee));
                    }
                }
                d.call_sites = kept_calls;
                next_drafts.push(d);
            }
        }
        drafts = next_drafts;
        if !dropped_any {
            break;
        }
    }

    // Assign final function indices, intern external/data symbols, and patch all call/global refs.
    let final_index: HashMap<String, usize> = drafts
        .iter()
        .enumerate()
        .map(|(i, d)| (d.name.clone(), i))
        .collect();

    let mut ir_mod = IrModule::default();
    let mut extern_sym_index: HashMap<String, usize> = HashMap::new();
    let mut data_sym_seen: HashSet<String> = HashSet::new();
    let push_data_sym_transitive =
        |root_sym: &str, data_sym_seen: &mut HashSet<String>, ir_mod: &mut IrModule| {
            let mut queue = VecDeque::new();
            queue.push_back(root_sym.to_string());
            while let Some(sym) = queue.pop_front() {
                if let Some(ds) = parsed.data_globals.get(&sym) {
                    if data_sym_seen.insert(sym) {
                        for r in &ds.relocs {
                            if !data_sym_seen.contains(&r.symbol) {
                                queue.push_back(r.symbol.clone());
                            }
                        }
                        ir_mod.data_symbols.push(ds.clone());
                    }
                }
            }
        };
    let mut intern_extern = |sym: &str, ir_mod: &mut IrModule| -> usize {
        if let Some(&idx) = extern_sym_index.get(sym) {
            return idx;
        }
        let idx = ir_mod.extern_symbols.len();
        ir_mod.extern_symbols.push(sym.to_string());
        extern_sym_index.insert(sym.to_string(), idx);
        push_data_sym_transitive(sym, &mut data_sym_seen, ir_mod);
        idx
    };

    for mut d in drafts {
        for (inst_idx, callee) in &d.call_sites {
            let target_idx = *final_index
                .get(callee.as_str())
                .ok_or_else(|| format!("internal error: missing callee @{callee}"))?;
            d.insts[*inst_idx].imm = target_idx as i64;
        }
        for (inst_idx, sym) in &d.extern_sym_refs {
            let sym_idx = intern_extern(sym.as_str(), &mut ir_mod);
            d.insts[*inst_idx].imm = sym_idx as i64;
        }
        let inst_offset = ir_mod.insts.len() as u32;
        let inst_count = d.insts.len() as u32;
        ir_mod.func_names.push(d.name);
        ir_mod.func_linkages.push(d.linkage);
        ir_mod.funcs.push(IrFuncHeader {
            inst_offset,
            inst_count,
            reg_count: d.reg_count,
            param_count: d.param_count,
        });
        ir_mod.insts.extend(d.insts);
    }

    // Also emit exported (`External`) global variables defined in this TU even if no local
    // function referenced them, along with any internal globals referenced by their DataRelocs.
    for gname in &parsed.data_global_order {
        if let Some(ds) = parsed.data_globals.get(gname) {
            if ds.linkage == SymbolLinkage::External {
                push_data_sym_transitive(gname, &mut data_sym_seen, &mut ir_mod);
            }
        }
    }

    report.imported_fns = ir_mod.funcs.len();
    Ok((ir_mod, report))
}

#[derive(Debug, Clone)]
enum PhiCopyEntry {
    Scalar(u16, Val, LlvmType),
    Agg(Vec<u16>, Val, LlvmType),
}

impl PhiCopyEntry {
    fn dst_regs(&self) -> &[u16] {
        match self {
            PhiCopyEntry::Scalar(r, _, _) => std::slice::from_ref(r),
            PhiCopyEntry::Agg(rs, _, _) => rs.as_slice(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverflowOp {
    UAdd,
    USub,
    SAdd,
    SSub,
    UMul,
    SMul,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoundMode {
    Trunc,
    Floor,
    Ceil,
    Round,
}

struct FnEmitter<'a> {
    structs: &'a HashMap<String, LlvmType>,
    ptr_size: u64,
    func_linkages: &'a HashMap<String, SymbolLinkage>,
    insts: Vec<IrInst>,
    call_sites: Vec<(usize, String)>,
    extern_sym_refs: Vec<(usize, String)>,
    next_reg: u16,
    ssa_vreg: HashMap<String, u16>,
    ssa_agg_vregs: HashMap<String, Vec<u16>>,
    sret_vreg: Option<u16>,
    sroa: SroaPlan,
    label_ids: HashMap<String, i64>,
    next_label: usize,
    branch_count: usize,
    mem_loop_counter: usize,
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
            Val::Global(sym) => {
                let dst = self.alloc_reg()?;
                let site_idx = self.insts.len();
                self.emit(IrOp::GlobalAddr, dst, 0, 0, 0);
                self.extern_sym_refs.push((site_idx, sym.clone()));
                Ok(dst)
            }
            Val::ConstGep {
                base_ty,
                base,
                indices,
            } => {
                let base_reg = self.materialize_val(base, &LlvmType::Ptr)?;
                let delta = eval_const_gep_offset(base_ty, indices, self.structs, self.ptr_size)
                    .ok_or_else(|| "non-constant index in constant gep".to_string())?;
                if delta == 0 {
                    Ok(base_reg)
                } else {
                    let off_c = self.emit_const(delta)?;
                    let dst = self.alloc_reg()?;
                    self.emit(IrOp::Add, dst, base_reg, off_c, 0);
                    Ok(dst)
                }
            }
            Val::Vector(_) | Val::Splat(_, _) | Val::Struct(_) => {
                Err(format!("expected scalar value for type `{ty:?}`"))
            }
        }
    }

    fn materialize_agg_val(&mut self, val: &Val, ty: &LlvmType) -> Result<Vec<u16>, String> {
        let lanes = agg_lane_types(ty, self.structs)
            .ok_or_else(|| format!("unsupported aggregate/vector type `{ty:?}`"))?;
        match val {
            Val::Local(name) => self
                .ssa_agg_vregs
                .get(name)
                .cloned()
                .ok_or_else(|| format!("undefined aggregate SSA value `%{name}`")),
            Val::Undef => {
                let mut out = Vec::with_capacity(lanes.len());
                for _ in &lanes {
                    out.push(self.emit_const(0)?);
                }
                Ok(out)
            }
            Val::Int(n) => {
                if *ty == LlvmType::Int(128) {
                    let lo = self.emit_const(*n as i64)?;
                    let hi = self.emit_const((*n >> 64) as i64)?;
                    return Ok(vec![lo, hi]);
                }
                if *n == 0 {
                    let mut out = Vec::with_capacity(lanes.len());
                    for _ in &lanes {
                        out.push(self.emit_const(0)?);
                    }
                    Ok(out)
                } else {
                    Err(format!("non-zero integer literal for aggregate `{ty:?}`"))
                }
            }
            Val::Float(f) if *f == 0.0 => {
                let mut out = Vec::with_capacity(lanes.len());
                for _ in &lanes {
                    out.push(self.emit_const(0)?);
                }
                Ok(out)
            }
            Val::Splat(sty, sval) => {
                let r = self.materialize_val(sval, sty)?;
                Ok(vec![r; lanes.len()])
            }
            Val::Vector(elems) | Val::Struct(elems) => {
                let mut out = Vec::with_capacity(lanes.len());
                for (ety, eval) in elems {
                    if ety.is_scalar_value() {
                        out.push(self.materialize_val(eval, ety)?);
                    } else {
                        out.extend(self.materialize_agg_val(eval, ety)?);
                    }
                }
                if out.len() != lanes.len() {
                    return Err(format!(
                        "aggregate literal lane count {} != expected {}",
                        out.len(),
                        lanes.len()
                    ));
                }
                Ok(out)
            }
            Val::Global(g) => Err(format!("unexpected global symbol @{g} for aggregate `{ty:?}`")),
            Val::ConstGep { .. } => Err(format!("unexpected constant gep for aggregate `{ty:?}`")),
            Val::Float(_) => Err(format!("unexpected float literal for aggregate `{ty:?}`")),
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
            8 => {
                let z = self.zext_width(x, 8)?;
                self.emit(IrOp::Copy, dst, z, 0, 0);
                Ok(())
            }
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

    /// Branchless SWAR bit reversal for any integer width `1..=64`.
    fn emit_bitreverse(&mut self, dst: u16, x: u16, width: u32) -> Result<(), String> {
        if width == 0 || width > 64 {
            return Err(format!("unsupported bitreverse width i{width}"));
        }
        let mut cur = self.zext_width(x, width)?;
        // Swap odd/even bits, 2-bit pairs, 4-bit nibbles, then byte-swap 64 bits.
        for &(shift, mask) in &[
            (1i64, 0x5555_5555_5555_5555u64 as i64),
            (2i64, 0x3333_3333_3333_3333u64 as i64),
            (4i64, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64),
        ] {
            let sh = self.emit_const(shift)?;
            let m = self.emit_const(mask)?;
            let a = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, a, cur, m, 0);
            let a_sh = self.alloc_reg()?;
            self.emit(IrOp::Shl, a_sh, a, sh, 0);
            let b_sh = self.alloc_reg()?;
            self.emit_lshr(b_sh, cur, sh, 64)?;
            let b = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, b, b_sh, m, 0);
            let next = self.alloc_reg()?;
            self.emit(IrOp::BitOr, next, a_sh, b, 0);
            cur = next;
        }
        if width == 64 {
            self.emit_bswap(dst, cur, 64)
        } else {
            let rev64 = self.alloc_reg()?;
            self.emit_bswap(rev64, cur, 64)?;
            let sh = self.emit_const((64 - width) as i64)?;
            self.emit_lshr(dst, rev64, sh, 64)
        }
    }

    /// Branchless saturating arithmetic (`uadd.sat`, `usub.sat`, `sadd.sat`, `ssub.sat`).
    fn emit_sat_op(
        &mut self,
        dst: u16,
        callee: &str,
        a: u16,
        b: u16,
        width: u32,
    ) -> Result<(), String> {
        if width == 0 || width > 64 {
            return Err(format!("unsupported saturating width i{width}"));
        }
        if callee.starts_with("llvm.uadd.sat.") {
            if width < 64 {
                let za = self.zext_width(a, width)?;
                let zb = self.zext_width(b, width)?;
                let sum = self.alloc_reg()?;
                self.emit(IrOp::Add, sum, za, zb, 0);
                let max_u = self.emit_const(((1u64 << width) - 1) as i64)?;
                let ov = self.alloc_reg()?;
                self.emit(IrOp::CmpGt, ov, sum, max_u, 0);
                self.emit_select_bits(dst, ov, max_u, sum)
            } else {
                let sum = self.alloc_reg()?;
                self.emit(IrOp::Add, sum, a, b, 0);
                let ov = self.alloc_reg()?;
                self.emit_cmp_u64(ov, IrOp::CmpLt, sum, a)?;
                let max_u = self.emit_const(-1)?;
                self.emit_select_bits(dst, ov, max_u, sum)
            }
        } else if callee.starts_with("llvm.usub.sat.") {
            if width < 64 {
                let za = self.zext_width(a, width)?;
                let zb = self.zext_width(b, width)?;
                let diff = self.alloc_reg()?;
                self.emit(IrOp::Sub, diff, za, zb, 0);
                let ok = self.alloc_reg()?;
                self.emit(IrOp::CmpGe, ok, za, zb, 0);
                let zero = self.emit_const(0)?;
                self.emit_select_bits(dst, ok, diff, zero)
            } else {
                let diff = self.alloc_reg()?;
                self.emit(IrOp::Sub, diff, a, b, 0);
                let ok = self.alloc_reg()?;
                self.emit_cmp_u64(ok, IrOp::CmpGe, a, b)?;
                let zero = self.emit_const(0)?;
                self.emit_select_bits(dst, ok, diff, zero)
            }
        } else if callee.starts_with("llvm.sadd.sat.") || callee.starts_with("llvm.ssub.sat.") {
            let is_add = callee.starts_with("llvm.sadd.sat.");
            if width < 64 {
                let sa = self.sext_width(a, width)?;
                let sb = self.sext_width(b, width)?;
                let raw = self.alloc_reg()?;
                self.emit(if is_add { IrOp::Add } else { IrOp::Sub }, raw, sa, sb, 0);
                let max_s = self.emit_const(((1i64) << (width - 1)) - 1)?;
                let min_s = self.emit_const(-((1i64) << (width - 1)))?;
                let hi_ov = self.alloc_reg()?;
                self.emit(IrOp::CmpGt, hi_ov, raw, max_s, 0);
                let clamped1 = self.alloc_reg()?;
                self.emit_select_bits(clamped1, hi_ov, max_s, raw)?;
                let lo_ov = self.alloc_reg()?;
                self.emit(IrOp::CmpLt, lo_ov, clamped1, min_s, 0);
                let clamped2 = self.alloc_reg()?;
                self.emit_select_bits(clamped2, lo_ov, min_s, clamped1)?;
                let masked = self.zext_width(clamped2, width)?;
                self.emit(IrOp::Copy, dst, masked, 0, 0);
                Ok(())
            } else {
                let raw = self.alloc_reg()?;
                self.emit(if is_add { IrOp::Add } else { IrOp::Sub }, raw, a, b, 0);
                let ov_bits = if is_add {
                    let t1 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t1, a, raw, 0);
                    let t2 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t2, b, raw, 0);
                    let t3 = self.alloc_reg()?;
                    self.emit(IrOp::BitAnd, t3, t1, t2, 0);
                    t3
                } else {
                    let t1 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t1, a, b, 0);
                    let t2 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t2, a, raw, 0);
                    let t3 = self.alloc_reg()?;
                    self.emit(IrOp::BitAnd, t3, t1, t2, 0);
                    t3
                };
                let zero = self.emit_const(0)?;
                let ov = self.alloc_reg()?;
                self.emit(IrOp::CmpLt, ov, ov_bits, zero, 0);
                let c63 = self.emit_const(63)?;
                let a_sign = self.alloc_reg()?;
                self.emit(IrOp::Shr, a_sign, a, c63, 0);
                let imax = self.emit_const(i64::MAX)?;
                let sat = self.alloc_reg()?;
                self.emit(IrOp::BitXor, sat, a_sign, imax, 0);
                self.emit_select_bits(dst, ov, sat, raw)
            }
        } else {
            Err(format!("unsupported saturating op `{callee}`"))
        }
    }

    /// Compute unsigned 64x64 -> high 64 bits (`umul_hi(a, b)`) branchlessly using 32-bit halves.
    fn emit_umul_hi_u64(&mut self, dst_hi: u16, a: u16, b: u16) -> Result<(), String> {
        let mask32 = self.emit_const(0xFFFF_FFFF)?;
        let c32 = self.emit_const(32)?;
        let a_lo = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, a_lo, a, mask32, 0);
        let a_hi = self.alloc_reg()?;
        self.emit_lshr(a_hi, a, c32, 64)?;
        let b_lo = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, b_lo, b, mask32, 0);
        let b_hi = self.alloc_reg()?;
        self.emit_lshr(b_hi, b, c32, 64)?;

        let p0 = self.alloc_reg()?;
        self.emit(IrOp::Mul, p0, a_lo, b_lo, 0);
        let p0_hi = self.alloc_reg()?;
        self.emit_lshr(p0_hi, p0, c32, 64)?;

        let p1 = self.alloc_reg()?;
        self.emit(IrOp::Mul, p1, a_lo, b_hi, 0);
        let t1 = self.alloc_reg()?;
        self.emit(IrOp::Add, t1, p1, p0_hi, 0);
        let t1_lo = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, t1_lo, t1, mask32, 0);
        let t1_hi = self.alloc_reg()?;
        self.emit_lshr(t1_hi, t1, c32, 64)?;

        let p2 = self.alloc_reg()?;
        self.emit(IrOp::Mul, p2, a_hi, b_lo, 0);
        let t2 = self.alloc_reg()?;
        self.emit(IrOp::Add, t2, p2, t1_lo, 0);
        let t2_hi = self.alloc_reg()?;
        self.emit_lshr(t2_hi, t2, c32, 64)?;

        let p3 = self.alloc_reg()?;
        self.emit(IrOp::Mul, p3, a_hi, b_hi, 0);
        let s1 = self.alloc_reg()?;
        self.emit(IrOp::Add, s1, p3, t1_hi, 0);
        self.emit(IrOp::Add, dst_hi, s1, t2_hi, 0);
        Ok(())
    }

    /// Branchless overflow-checked arithmetic `{iN, i1}`.
    fn emit_overflow_op(
        &mut self,
        op: OverflowOp,
        dst_val: u16,
        dst_ov: u16,
        a: u16,
        b: u16,
        width: u32,
    ) -> Result<(), String> {
        if width == 0 || width > 64 {
            return Err(format!("unsupported overflow-op width i{width}"));
        }
        match op {
            OverflowOp::UAdd => {
                if width < 64 {
                    let za = self.zext_width(a, width)?;
                    let zb = self.zext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Add, raw, za, zb, 0);
                    let res = self.zext_width(raw, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpNe, dst_ov, raw, res, 0);
                } else {
                    self.emit(IrOp::Add, dst_val, a, b, 0);
                    self.emit_cmp_u64(dst_ov, IrOp::CmpLt, dst_val, a)?;
                }
            }
            OverflowOp::USub => {
                if width < 64 {
                    let za = self.zext_width(a, width)?;
                    let zb = self.zext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Sub, raw, za, zb, 0);
                    let res = self.zext_width(raw, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpLt, dst_ov, za, zb, 0);
                } else {
                    self.emit(IrOp::Sub, dst_val, a, b, 0);
                    self.emit_cmp_u64(dst_ov, IrOp::CmpLt, a, b)?;
                }
            }
            OverflowOp::SAdd => {
                if width < 64 {
                    let sa = self.sext_width(a, width)?;
                    let sb = self.sext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Add, raw, sa, sb, 0);
                    let res = self.zext_width(raw, width)?;
                    let sres = self.sext_width(res, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpNe, dst_ov, sres, raw, 0);
                } else {
                    self.emit(IrOp::Add, dst_val, a, b, 0);
                    let t1 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t1, a, dst_val, 0);
                    let t2 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t2, b, dst_val, 0);
                    let t3 = self.alloc_reg()?;
                    self.emit(IrOp::BitAnd, t3, t1, t2, 0);
                    let zero = self.emit_const(0)?;
                    self.emit(IrOp::CmpLt, dst_ov, t3, zero, 0);
                }
            }
            OverflowOp::SSub => {
                if width < 64 {
                    let sa = self.sext_width(a, width)?;
                    let sb = self.sext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Sub, raw, sa, sb, 0);
                    let res = self.zext_width(raw, width)?;
                    let sres = self.sext_width(res, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpNe, dst_ov, sres, raw, 0);
                } else {
                    self.emit(IrOp::Sub, dst_val, a, b, 0);
                    let t1 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t1, a, b, 0);
                    let t2 = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, t2, a, dst_val, 0);
                    let t3 = self.alloc_reg()?;
                    self.emit(IrOp::BitAnd, t3, t1, t2, 0);
                    let zero = self.emit_const(0)?;
                    self.emit(IrOp::CmpLt, dst_ov, t3, zero, 0);
                }
            }
            OverflowOp::UMul => {
                if width <= 32 {
                    let za = self.zext_width(a, width)?;
                    let zb = self.zext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Mul, raw, za, zb, 0);
                    let res = self.zext_width(raw, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpNe, dst_ov, raw, res, 0);
                } else if width < 64 {
                    let za = self.zext_width(a, width)?;
                    let zb = self.zext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Mul, raw, za, zb, 0);
                    let res = self.zext_width(raw, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    let hi = self.alloc_reg()?;
                    self.emit_umul_hi_u64(hi, za, zb)?;
                    let zero = self.emit_const(0)?;
                    let hi_nz = self.alloc_reg()?;
                    self.emit(IrOp::CmpNe, hi_nz, hi, zero, 0);
                    let lo_ov = self.alloc_reg()?;
                    self.emit(IrOp::CmpNe, lo_ov, raw, res, 0);
                    self.emit(IrOp::BitOr, dst_ov, hi_nz, lo_ov, 0);
                } else {
                    self.emit(IrOp::Mul, dst_val, a, b, 0);
                    let hi = self.alloc_reg()?;
                    self.emit_umul_hi_u64(hi, a, b)?;
                    let zero = self.emit_const(0)?;
                    self.emit(IrOp::CmpNe, dst_ov, hi, zero, 0);
                }
            }
            OverflowOp::SMul => {
                if width <= 32 {
                    let sa = self.sext_width(a, width)?;
                    let sb = self.sext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Mul, raw, sa, sb, 0);
                    let res = self.zext_width(raw, width)?;
                    let sres = self.sext_width(res, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);
                    self.emit(IrOp::CmpNe, dst_ov, sres, raw, 0);
                } else {
                    let sa = self.sext_width(a, width)?;
                    let sb = self.sext_width(b, width)?;
                    let raw = self.alloc_reg()?;
                    self.emit(IrOp::Mul, raw, sa, sb, 0);
                    let res = self.zext_width(raw, width)?;
                    self.emit(IrOp::Copy, dst_val, res, 0, 0);

                    let zero = self.emit_const(0)?;
                    let neg_a = self.alloc_reg()?;
                    self.emit(IrOp::CmpLt, neg_a, sa, zero, 0);
                    let neg_b = self.alloc_reg()?;
                    self.emit(IrOp::CmpLt, neg_b, sb, zero, 0);
                    let neg_res = self.alloc_reg()?;
                    self.emit(IrOp::BitXor, neg_res, neg_a, neg_b, 0);

                    let na = self.alloc_reg()?;
                    self.emit(IrOp::Neg, na, sa, 0, 0);
                    let ua = self.alloc_reg()?;
                    self.emit_select_bits(ua, neg_a, na, sa)?;

                    let nb = self.alloc_reg()?;
                    self.emit(IrOp::Neg, nb, sb, 0, 0);
                    let ub = self.alloc_reg()?;
                    self.emit_select_bits(ub, neg_b, nb, sb)?;

                    let hi = self.alloc_reg()?;
                    self.emit_umul_hi_u64(hi, ua, ub)?;
                    let lo = self.alloc_reg()?;
                    self.emit(IrOp::Mul, lo, ua, ub, 0);

                    let hi_nz = self.alloc_reg()?;
                    self.emit(IrOp::CmpNe, hi_nz, hi, zero, 0);

                    // Signed limit: positive product <= (2^(w-1) - 1); negative product <= 2^(w-1).
                    let limit_pos = self.emit_const(((1u64 << (width - 1)) - 1) as i64)?;
                    let limit_neg = self.emit_const((1u64 << (width - 1)) as i64)?;
                    let limit = self.alloc_reg()?;
                    self.emit_select_bits(limit, neg_res, limit_neg, limit_pos)?;
                    let lo_ov = self.alloc_reg()?;
                    self.emit_cmp_u64(lo_ov, IrOp::CmpGt, lo, limit)?;
                    self.emit(IrOp::BitOr, dst_ov, hi_nz, lo_ov, 0);
                }
            }
        }
        Ok(())
    }

    /// Branchless IEEE-754 f64 `trunc` / `floor` / `ceil` / `round`.
    fn emit_f64_round_op(&mut self, dst: u16, x: u16, mode: RoundMode) -> Result<(), String> {
        let abs_mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
        let sign_mask = self.emit_const(i64::MIN)?;
        let two52 = self.emit_const((4503599627370496.0f64).to_bits() as i64)?;
        let one_f = self.emit_const((1.0f64).to_bits() as i64)?;
        let zero_f = self.emit_const(0)?;

        let ax = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, ax, x, abs_mask, 0);
        let in_range = self.alloc_reg()?;
        self.emit(IrOp::FCmpLt64, in_range, ax, two52, 0);

        let sx = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, sx, x, sign_mask, 0);

        let src_for_trunc = if mode == RoundMode::Round {
            let half_f = self.emit_const((0.5f64).to_bits() as i64)?;
            let shalf = self.alloc_reg()?;
            self.emit(IrOp::BitOr, shalf, half_f, sx, 0);
            let shifted = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, shifted, x, shalf, 0);
            shifted
        } else {
            x
        };

        let ti = self.alloc_reg()?;
        self.emit(IrOp::F64ToI64, ti, src_for_trunc, 0, 0);
        let tf = self.alloc_reg()?;
        self.emit(IrOp::I64ToF64, tf, ti, 0, 0);
        // Preserve sign of -0.0.
        let tf_mag = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, tf_mag, tf, abs_mask, 0);
        let trunc_v = self.alloc_reg()?;
        self.emit(IrOp::BitOr, trunc_v, tf_mag, sx, 0);

        let core = match mode {
            RoundMode::Trunc | RoundMode::Round => trunc_v,
            RoundMode::Floor => {
                // If x < trunc_v, subtract 1.0.
                let need_sub = self.alloc_reg()?;
                self.emit(IrOp::FCmpLt64, need_sub, x, trunc_v, 0);
                let delta = self.alloc_reg()?;
                self.emit_select_bits(delta, need_sub, one_f, zero_f)?;
                let out = self.alloc_reg()?;
                self.emit(IrOp::FSub64, out, trunc_v, delta, 0);
                out
            }
            RoundMode::Ceil => {
                // If trunc_v < x, add 1.0.
                let need_add = self.alloc_reg()?;
                self.emit(IrOp::FCmpLt64, need_add, trunc_v, x, 0);
                let delta = self.alloc_reg()?;
                self.emit_select_bits(delta, need_add, one_f, zero_f)?;
                let out = self.alloc_reg()?;
                self.emit(IrOp::FAdd64, out, trunc_v, delta, 0);
                out
            }
        };
        self.emit_select_bits(dst, in_range, core, x)
    }

    fn emit_load_bytes_by_size(&mut self, dst: u16, addr: u16, sz: u64) -> Result<(), String> {
        match sz {
            1 => {
                self.emit(IrOp::Load8, dst, addr, 0, 0);
                Ok(())
            }
            2 => {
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
                self.emit(IrOp::BitOr, dst, b0, hi, 0);
                Ok(())
            }
            4 => {
                self.emit(IrOp::Load32, dst, addr, 0, 0);
                Ok(())
            }
            8 => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Load64, dst, addr, zero, 0);
                Ok(())
            }
            _ => Err(format!("unsupported byte-size load {sz}")),
        }
    }

    fn emit_store_bytes_by_size(&mut self, val: u16, addr: u16, sz: u64) -> Result<(), String> {
        match sz {
            1 => {
                self.emit(IrOp::Store8, 0, addr, val, 0);
                Ok(())
            }
            2 => {
                self.emit(IrOp::Store8, 0, addr, val, 0);
                let one = self.emit_const(1)?;
                let addr1 = self.alloc_reg()?;
                self.emit(IrOp::Add, addr1, addr, one, 0);
                let c8 = self.emit_const(8)?;
                let hi = self.alloc_reg()?;
                self.emit(IrOp::Shr, hi, val, c8, 0);
                self.emit(IrOp::Store8, 0, addr1, hi, 0);
                Ok(())
            }
            4 => {
                self.emit(IrOp::Store32, 0, addr, val, 0);
                Ok(())
            }
            8 => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Store64, val, addr, zero, 0);
                Ok(())
            }
            _ => Err(format!("unsupported byte-size store {sz}")),
        }
    }

    fn emit_scalar_load(&mut self, dst: u16, addr: u16, ty: &LlvmType) -> Result<(), String> {
        match ty {
            LlvmType::Int(1) => {
                let raw = self.alloc_reg()?;
                self.emit(IrOp::Load8, raw, addr, 0, 0);
                let m = self.zext_width(raw, 1)?;
                self.emit(IrOp::Copy, dst, m, 0, 0);
            }
            LlvmType::Int(w) if *w <= 8 => self.emit(IrOp::Load8, dst, addr, 0, 0),
            LlvmType::Int(w) if *w <= 16 => self.emit_load_bytes_by_size(dst, addr, 2)?,
            LlvmType::Int(w) if *w <= 32 => self.emit(IrOp::Load32, dst, addr, 0, 0),
            LlvmType::Int(w) if *w <= 64 => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Load64, dst, addr, zero, 0);
            }
            LlvmType::Ptr => {
                if self.ptr_size == 4 {
                    self.emit(IrOp::Load32, dst, addr, 0, 0);
                } else {
                    let zero = self.emit_const(0)?;
                    self.emit(IrOp::Load64, dst, addr, zero, 0);
                }
            }
            LlvmType::Double => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Load64, dst, addr, zero, 0);
            }
            LlvmType::Float => {
                let raw = self.alloc_reg()?;
                self.emit(IrOp::Load32, raw, addr, 0, 0);
                self.emit_f32_bits_to_f64_bits(dst, raw)?;
            }
            _ => return Err(format!("unsupported load type `{ty:?}`")),
        }
        Ok(())
    }

    fn emit_scalar_store(&mut self, val: u16, addr: u16, ty: &LlvmType) -> Result<(), String> {
        match ty {
            LlvmType::Int(w) if *w <= 8 => self.emit(IrOp::Store8, 0, addr, val, 0),
            LlvmType::Int(w) if *w <= 16 => self.emit_store_bytes_by_size(val, addr, 2)?,
            LlvmType::Int(w) if *w <= 32 => self.emit(IrOp::Store32, 0, addr, val, 0),
            LlvmType::Int(w) if *w <= 64 => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Store64, val, addr, zero, 0);
            }
            LlvmType::Ptr => {
                if self.ptr_size == 4 {
                    self.emit(IrOp::Store32, 0, addr, val, 0);
                } else {
                    let zero = self.emit_const(0)?;
                    self.emit(IrOp::Store64, val, addr, zero, 0);
                }
            }
            LlvmType::Double => {
                let zero = self.emit_const(0)?;
                self.emit(IrOp::Store64, val, addr, zero, 0);
            }
            LlvmType::Float => {
                let f32_bits = self.alloc_reg()?;
                self.emit_f64_bits_to_f32_bits(f32_bits, val)?;
                self.emit(IrOp::Store32, 0, addr, f32_bits, 0);
            }
            _ => return Err(format!("unsupported store type `{ty:?}`")),
        }
        Ok(())
    }

    /// Inline `@llvm.memset.*` for SROA allocas, constant small lengths (unrolled 64/32/8),
    /// constant large lengths (8-byte word loop + tail), and variable lengths (tight byte loop).
    fn emit_memset(&mut self, args: &[(LlvmType, Val)]) -> Result<(), String> {
        if args.len() < 3 {
            return Err("malformed llvm.memset arguments".into());
        }
        let dst_val = &args[0].1;
        let fill_val = &args[1].1;
        let (len_ty, len_val) = (&args[2].0, &args[2].1);

        // SROA-promoted alloca target?
        if let Val::Local(dp) = dst_val {
            if let Some((root, base_off)) = self.sroa.ptr_map.get(dp).cloned() {
                let Val::Int(len_i) = *len_val else {
                    return Err("non-constant memset on alloca".into());
                };
                if len_i <= 0 {
                    return Ok(());
                }
                let end_off = base_off.saturating_add(len_i as i64);
                let mut slots: Vec<(i64, u16, u64)> = self
                    .sroa
                    .slot_vregs
                    .iter()
                    .filter(|((r, off), _)| *r == root && *off >= base_off && *off < end_off)
                    .map(|((_, off), &vreg)| {
                        let sz = self.sroa.slot_sizes[&(root.clone(), *off)];
                        (*off, vreg, sz)
                    })
                    .collect();
                slots.sort_by_key(|&(off, _, _)| off);
                let fill_reg = if let Val::Int(b) = *fill_val {
                    let b8 = (b as u8) as u64;
                    self.emit_const((b8.wrapping_mul(0x0101_0101_0101_0101u64)) as i64)?
                } else {
                    let raw = self.materialize_val(fill_val, &args[1].0)?;
                    let b8 = self.zext_width(raw, 8)?;
                    let mul_c = self.emit_const(0x0101_0101_0101_0101u64 as i64)?;
                    let w64 = self.alloc_reg()?;
                    self.emit(IrOp::Mul, w64, b8, mul_c, 0);
                    w64
                };
                for (_, vreg, sz) in slots {
                    if sz >= 8 {
                        self.emit(IrOp::Copy, vreg, fill_reg, 0, 0);
                    } else {
                        let m = self.zext_width(fill_reg, (sz * 8) as u32)?;
                        self.emit(IrOp::Copy, vreg, m, 0, 0);
                    }
                }
                return Ok(());
            }
        }

        let dst_ptr = self.materialize_val(dst_val, &LlvmType::Ptr)?;
        let (byte_reg, word64_reg) = if let Val::Int(b) = *fill_val {
            let b8 = (b as u8) as u64;
            let br = self.emit_const(b8 as i64)?;
            let wr = self.emit_const((b8.wrapping_mul(0x0101_0101_0101_0101u64)) as i64)?;
            (br, wr)
        } else {
            let raw = self.materialize_val(fill_val, &args[1].0)?;
            let br = self.zext_width(raw, 8)?;
            let mul_c = self.emit_const(0x0101_0101_0101_0101u64 as i64)?;
            let wr = self.alloc_reg()?;
            self.emit(IrOp::Mul, wr, br, mul_c, 0);
            (br, wr)
        };

        if let Val::Int(len_i) = *len_val {
            let len = len_i.max(0) as u64;
            if len == 0 {
                return Ok(());
            }
            if len <= 64 {
                let mut off = 0u64;
                while off + 8 <= len {
                    let k = self.emit_const((off / 8) as i64)?;
                    self.emit(IrOp::Store64, word64_reg, dst_ptr, k, 0);
                    off += 8;
                }
                if off + 4 <= len {
                    let addr = if off == 0 {
                        dst_ptr
                    } else {
                        let oc = self.emit_const(off as i64)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                        p
                    };
                    self.emit(IrOp::Store32, 0, addr, word64_reg, 0);
                    off += 4;
                }
                while off < len {
                    let addr = if off == 0 {
                        dst_ptr
                    } else {
                        let oc = self.emit_const(off as i64)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                        p
                    };
                    self.emit(IrOp::Store8, 0, addr, byte_reg, 0);
                    off += 1;
                }
                return Ok(());
            }

            // Large constant length (> 64): 8-byte word loop + unrolled <8B tail.
            let words = len / 8;
            let tail_start = words * 8;
            self.mem_loop_counter += 1;
            let cid = self.mem_loop_counter;
            let lbl_loop = format!("__memset_loop_{cid}");
            let lbl_done = format!("__memset_done_{cid}");
            let idx = self.emit_const(0)?;
            let limit = self.emit_const(words as i64)?;
            let one = self.emit_const(1)?;

            let lid_loop = self.get_or_alloc_label(&lbl_loop)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_loop);
            let cond = self.alloc_reg()?;
            self.emit(IrOp::CmpLt, cond, idx, limit, 0);
            self.emit_br_if_zero(cond, &lbl_done)?;
            self.emit(IrOp::Store64, word64_reg, dst_ptr, idx, 0);
            let next_idx = self.alloc_reg()?;
            self.emit(IrOp::Add, next_idx, idx, one, 0);
            self.emit(IrOp::Copy, idx, next_idx, 0, 0);
            self.emit_jmp(&lbl_loop)?;
            let lid_done = self.get_or_alloc_label(&lbl_done)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_done);

            let mut off = tail_start;
            if off + 4 <= len {
                let oc = self.emit_const(off as i64)?;
                let p = self.alloc_reg()?;
                self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                self.emit(IrOp::Store32, 0, p, word64_reg, 0);
                off += 4;
            }
            while off < len {
                let oc = self.emit_const(off as i64)?;
                let p = self.alloc_reg()?;
                self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                self.emit(IrOp::Store8, 0, p, byte_reg, 0);
                off += 1;
            }
            return Ok(());
        }

        // Variable-length memset: tight byte loop `for idx in 0..len { dst[idx] = byte; }`.
        let len_w = len_ty.int_width().unwrap_or(64);
        let len_raw = self.materialize_val(len_val, len_ty)?;
        let len_reg = self.zext_width(len_raw, len_w)?;
        self.mem_loop_counter += 1;
        let cid = self.mem_loop_counter;
        let lbl_loop = format!("__memset_vloop_{cid}");
        let lbl_done = format!("__memset_vdone_{cid}");
        let idx = self.emit_const(0)?;
        let one = self.emit_const(1)?;

        let lid_loop = self.get_or_alloc_label(&lbl_loop)?;
        self.emit(IrOp::Label, 0, 0, 0, lid_loop);
        let cond = self.alloc_reg()?;
        self.emit_cmp_u64(cond, IrOp::CmpLt, idx, len_reg)?;
        self.emit_br_if_zero(cond, &lbl_done)?;
        let addr = self.alloc_reg()?;
        self.emit(IrOp::Add, addr, dst_ptr, idx, 0);
        self.emit(IrOp::Store8, 0, addr, byte_reg, 0);
        let next_idx = self.alloc_reg()?;
        self.emit(IrOp::Add, next_idx, idx, one, 0);
        self.emit(IrOp::Copy, idx, next_idx, 0, 0);
        self.emit_jmp(&lbl_loop)?;
        let lid_done = self.get_or_alloc_label(&lbl_done)?;
        self.emit(IrOp::Label, 0, 0, 0, lid_done);
        Ok(())
    }

    /// Inline `@llvm.memcpy.*` and `@llvm.memmove.*` (SROA alloca, unrolled `<=64B`, word loop,
    /// or variable-length byte loop with overlap-safe backward copy for `memmove`).
    fn emit_memcpy_or_memmove(
        &mut self,
        is_memmove: bool,
        args: &[(LlvmType, Val)],
    ) -> Result<(), String> {
        if args.len() < 3 {
            return Err("malformed llvm.memcpy/memmove arguments".into());
        }
        let dst_val = &args[0].1;
        let src_val = &args[1].1;
        let (len_ty, len_val) = (&args[2].0, &args[2].1);

        let dst_alloca = match dst_val {
            Val::Local(p) => self.sroa.ptr_map.get(p).cloned(),
            _ => None,
        };
        let src_alloca = match src_val {
            Val::Local(p) => self.sroa.ptr_map.get(p).cloned(),
            _ => None,
        };

        // SROA-integrated alloca copy paths.
        match (dst_alloca, src_alloca) {
            (Some((dr, doff)), None) => {
                let Val::Int(len_i) = *len_val else {
                    return Err("non-constant memcpy into alloca".into());
                };
                if len_i <= 0 {
                    return Ok(());
                }
                let src_ptr = self.materialize_val(src_val, &LlvmType::Ptr)?;
                let end_off = doff.saturating_add(len_i as i64);
                let mut slots: Vec<(i64, u16, u64)> = self
                    .sroa
                    .slot_vregs
                    .iter()
                    .filter(|((r, off), _)| *r == dr && *off >= doff && *off < end_off)
                    .map(|((_, off), &vreg)| (*off, vreg, self.sroa.slot_sizes[&(dr.clone(), *off)]))
                    .collect();
                slots.sort_by_key(|&(off, _, _)| off);
                for (off, vreg, sz) in slots {
                    let rel = off - doff;
                    let addr = if rel == 0 {
                        src_ptr
                    } else {
                        let c = self.emit_const(rel)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, src_ptr, c, 0);
                        p
                    };
                    self.emit_load_bytes_by_size(vreg, addr, sz)?;
                }
                return Ok(());
            }
            (None, Some((sr, soff))) => {
                let Val::Int(len_i) = *len_val else {
                    return Err("non-constant memcpy from alloca".into());
                };
                if len_i <= 0 {
                    return Ok(());
                }
                let dst_ptr = self.materialize_val(dst_val, &LlvmType::Ptr)?;
                let end_off = soff.saturating_add(len_i as i64);
                let mut slots: Vec<(i64, u16, u64)> = self
                    .sroa
                    .slot_vregs
                    .iter()
                    .filter(|((r, off), _)| *r == sr && *off >= soff && *off < end_off)
                    .map(|((_, off), &vreg)| (*off, vreg, self.sroa.slot_sizes[&(sr.clone(), *off)]))
                    .collect();
                slots.sort_by_key(|&(off, _, _)| off);
                for (off, vreg, sz) in slots {
                    let rel = off - soff;
                    let addr = if rel == 0 {
                        dst_ptr
                    } else {
                        let c = self.emit_const(rel)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, dst_ptr, c, 0);
                        p
                    };
                    self.emit_store_bytes_by_size(vreg, addr, sz)?;
                }
                return Ok(());
            }
            (Some((dr, doff)), Some((sr, soff))) => {
                let Val::Int(len_i) = *len_val else {
                    return Err("non-constant alloca-to-alloca memcpy".into());
                };
                if len_i <= 0 {
                    return Ok(());
                }
                let end_off = doff.saturating_add(len_i as i64);
                let mut pairs: Vec<(u16, u16)> = Vec::new();
                let mut dslots: Vec<(i64, u16)> = self
                    .sroa
                    .slot_vregs
                    .iter()
                    .filter(|((r, off), _)| *r == dr && *off >= doff && *off < end_off)
                    .map(|((_, off), &vreg)| (*off, vreg))
                    .collect();
                dslots.sort_by_key(|&(off, _)| off);
                for (off, dvreg) in dslots {
                    let svreg = self.sroa.slot_vregs[&(sr.clone(), soff + (off - doff))];
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Copy, tmp, svreg, 0, 0);
                    pairs.push((dvreg, tmp));
                }
                for (dvreg, tmp) in pairs {
                    self.emit(IrOp::Copy, dvreg, tmp, 0, 0);
                }
                return Ok(());
            }
            (None, None) => {}
        }

        let dst_ptr = self.materialize_val(dst_val, &LlvmType::Ptr)?;
        let src_ptr = self.materialize_val(src_val, &LlvmType::Ptr)?;

        if let Val::Int(len_i) = *len_val {
            let len = len_i.max(0) as u64;
            if len == 0 {
                return Ok(());
            }
            if len <= 64 {
                // Unroll in 8/4/1 chunks. For `memmove`, load ALL chunks first into temp vregs
                // so overlapping regions never clobber unread source bytes!
                let mut chunks: Vec<(u64, u64, u16)> = Vec::new();
                let mut off = 0u64;
                while off + 8 <= len {
                    let k = self.emit_const((off / 8) as i64)?;
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Load64, tmp, src_ptr, k, 0);
                    if is_memmove {
                        chunks.push((off, 8, tmp));
                    } else {
                        self.emit(IrOp::Store64, tmp, dst_ptr, k, 0);
                    }
                    off += 8;
                }
                if off + 4 <= len {
                    let s_addr = if off == 0 {
                        src_ptr
                    } else {
                        let oc = self.emit_const(off as i64)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, src_ptr, oc, 0);
                        p
                    };
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Load32, tmp, s_addr, 0, 0);
                    if is_memmove {
                        chunks.push((off, 4, tmp));
                    } else {
                        let d_addr = if off == 0 {
                            dst_ptr
                        } else {
                            let oc = self.emit_const(off as i64)?;
                            let p = self.alloc_reg()?;
                            self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                            p
                        };
                        self.emit(IrOp::Store32, 0, d_addr, tmp, 0);
                    }
                    off += 4;
                }
                while off < len {
                    let s_addr = if off == 0 {
                        src_ptr
                    } else {
                        let oc = self.emit_const(off as i64)?;
                        let p = self.alloc_reg()?;
                        self.emit(IrOp::Add, p, src_ptr, oc, 0);
                        p
                    };
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Load8, tmp, s_addr, 0, 0);
                    if is_memmove {
                        chunks.push((off, 1, tmp));
                    } else {
                        let d_addr = if off == 0 {
                            dst_ptr
                        } else {
                            let oc = self.emit_const(off as i64)?;
                            let p = self.alloc_reg()?;
                            self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                            p
                        };
                        self.emit(IrOp::Store8, 0, d_addr, tmp, 0);
                    }
                    off += 1;
                }
                if is_memmove {
                    for (coff, sz, tmp) in chunks {
                        match sz {
                            8 => {
                                let k = self.emit_const((coff / 8) as i64)?;
                                self.emit(IrOp::Store64, tmp, dst_ptr, k, 0);
                            }
                            4 => {
                                let d_addr = if coff == 0 {
                                    dst_ptr
                                } else {
                                    let oc = self.emit_const(coff as i64)?;
                                    let p = self.alloc_reg()?;
                                    self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                                    p
                                };
                                self.emit(IrOp::Store32, 0, d_addr, tmp, 0);
                            }
                            _ => {
                                let d_addr = if coff == 0 {
                                    dst_ptr
                                } else {
                                    let oc = self.emit_const(coff as i64)?;
                                    let p = self.alloc_reg()?;
                                    self.emit(IrOp::Add, p, dst_ptr, oc, 0);
                                    p
                                };
                                self.emit(IrOp::Store8, 0, d_addr, tmp, 0);
                            }
                        }
                    }
                }
                return Ok(());
            }

            if !is_memmove {
                // Large constant memcpy (> 64): 8-byte word loop + unrolled <8B tail.
                let words = len / 8;
                let tail_start = words * 8;
                self.mem_loop_counter += 1;
                let cid = self.mem_loop_counter;
                let lbl_loop = format!("__memcpy_loop_{cid}");
                let lbl_done = format!("__memcpy_done_{cid}");
                let idx = self.emit_const(0)?;
                let limit = self.emit_const(words as i64)?;
                let one = self.emit_const(1)?;

                let lid_loop = self.get_or_alloc_label(&lbl_loop)?;
                self.emit(IrOp::Label, 0, 0, 0, lid_loop);
                let cond = self.alloc_reg()?;
                self.emit(IrOp::CmpLt, cond, idx, limit, 0);
                self.emit_br_if_zero(cond, &lbl_done)?;
                let w = self.alloc_reg()?;
                self.emit(IrOp::Load64, w, src_ptr, idx, 0);
                self.emit(IrOp::Store64, w, dst_ptr, idx, 0);
                let next_idx = self.alloc_reg()?;
                self.emit(IrOp::Add, next_idx, idx, one, 0);
                self.emit(IrOp::Copy, idx, next_idx, 0, 0);
                self.emit_jmp(&lbl_loop)?;
                let lid_done = self.get_or_alloc_label(&lbl_done)?;
                self.emit(IrOp::Label, 0, 0, 0, lid_done);

                let mut off = tail_start;
                if off + 4 <= len {
                    let oc = self.emit_const(off as i64)?;
                    let sp = self.alloc_reg()?;
                    self.emit(IrOp::Add, sp, src_ptr, oc, 0);
                    let dp = self.alloc_reg()?;
                    self.emit(IrOp::Add, dp, dst_ptr, oc, 0);
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Load32, tmp, sp, 0, 0);
                    self.emit(IrOp::Store32, 0, dp, tmp, 0);
                    off += 4;
                }
                while off < len {
                    let oc = self.emit_const(off as i64)?;
                    let sp = self.alloc_reg()?;
                    self.emit(IrOp::Add, sp, src_ptr, oc, 0);
                    let dp = self.alloc_reg()?;
                    self.emit(IrOp::Add, dp, dst_ptr, oc, 0);
                    let tmp = self.alloc_reg()?;
                    self.emit(IrOp::Load8, tmp, sp, 0, 0);
                    self.emit(IrOp::Store8, 0, dp, tmp, 0);
                    off += 1;
                }
                return Ok(());
            }
        }

        // Variable-length memcpy OR large/variable memmove: tight byte loop(s).
        let len_w = len_ty.int_width().unwrap_or(64);
        let len_raw = self.materialize_val(len_val, len_ty)?;
        let len_reg = self.zext_width(len_raw, len_w)?;
        self.mem_loop_counter += 1;
        let cid = self.mem_loop_counter;
        let one = self.emit_const(1)?;

        if !is_memmove {
            let lbl_loop = format!("__memcpy_vloop_{cid}");
            let lbl_done = format!("__memcpy_vdone_{cid}");
            let idx = self.emit_const(0)?;
            let lid_loop = self.get_or_alloc_label(&lbl_loop)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_loop);
            let cond = self.alloc_reg()?;
            self.emit_cmp_u64(cond, IrOp::CmpLt, idx, len_reg)?;
            self.emit_br_if_zero(cond, &lbl_done)?;
            let sp = self.alloc_reg()?;
            self.emit(IrOp::Add, sp, src_ptr, idx, 0);
            let dp = self.alloc_reg()?;
            self.emit(IrOp::Add, dp, dst_ptr, idx, 0);
            let b = self.alloc_reg()?;
            self.emit(IrOp::Load8, b, sp, 0, 0);
            self.emit(IrOp::Store8, 0, dp, b, 0);
            let next_idx = self.alloc_reg()?;
            self.emit(IrOp::Add, next_idx, idx, one, 0);
            self.emit(IrOp::Copy, idx, next_idx, 0, 0);
            self.emit_jmp(&lbl_loop)?;
            let lid_done = self.get_or_alloc_label(&lbl_done)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_done);
        } else {
            // Overlap-safe memmove: if dst <=u src copy forward, else copy backward.
            let lbl_fwd = format!("__memmove_fwd_{cid}");
            let lbl_bwd_init = format!("__memmove_bwd_init_{cid}");
            let lbl_bwd = format!("__memmove_bwd_{cid}");
            let lbl_done = format!("__memmove_done_{cid}");
            let go_fwd = self.alloc_reg()?;
            self.emit_cmp_u64(go_fwd, IrOp::CmpLe, dst_ptr, src_ptr)?;
            self.emit_br_if_zero(go_fwd, &lbl_bwd_init)?;

            let idx = self.emit_const(0)?;
            let lid_fwd = self.get_or_alloc_label(&lbl_fwd)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_fwd);
            let fcond = self.alloc_reg()?;
            self.emit_cmp_u64(fcond, IrOp::CmpLt, idx, len_reg)?;
            self.emit_br_if_zero(fcond, &lbl_done)?;
            let sp = self.alloc_reg()?;
            self.emit(IrOp::Add, sp, src_ptr, idx, 0);
            let dp = self.alloc_reg()?;
            self.emit(IrOp::Add, dp, dst_ptr, idx, 0);
            let b = self.alloc_reg()?;
            self.emit(IrOp::Load8, b, sp, 0, 0);
            self.emit(IrOp::Store8, 0, dp, b, 0);
            let nidx = self.alloc_reg()?;
            self.emit(IrOp::Add, nidx, idx, one, 0);
            self.emit(IrOp::Copy, idx, nidx, 0, 0);
            self.emit_jmp(&lbl_fwd)?;

            let lid_bwd_init = self.get_or_alloc_label(&lbl_bwd_init)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_bwd_init);
            let bidx = self.alloc_reg()?;
            self.emit(IrOp::Copy, bidx, len_reg, 0, 0);
            let zero = self.emit_const(0)?;
            let lid_bwd = self.get_or_alloc_label(&lbl_bwd)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_bwd);
            let bcond = self.alloc_reg()?;
            self.emit(IrOp::CmpNe, bcond, bidx, zero, 0);
            self.emit_br_if_zero(bcond, &lbl_done)?;
            let dec = self.alloc_reg()?;
            self.emit(IrOp::Sub, dec, bidx, one, 0);
            self.emit(IrOp::Copy, bidx, dec, 0, 0);
            let bsp = self.alloc_reg()?;
            self.emit(IrOp::Add, bsp, src_ptr, bidx, 0);
            let bdp = self.alloc_reg()?;
            self.emit(IrOp::Add, bdp, dst_ptr, bidx, 0);
            let bb = self.alloc_reg()?;
            self.emit(IrOp::Load8, bb, bsp, 0, 0);
            self.emit(IrOp::Store8, 0, bdp, bb, 0);
            self.emit_jmp(&lbl_bwd)?;

            let lid_done = self.get_or_alloc_label(&lbl_done)?;
            self.emit(IrOp::Label, 0, 0, 0, lid_done);
        }
        Ok(())
    }

    fn emit_parallel_phi_copies(&mut self, copies: &[PhiCopyEntry]) -> Result<(), String> {
        let mut reg_copies: Vec<(u16, u16)> = Vec::new();
        let mut const_copies: Vec<(u16, i64)> = Vec::new();

        for entry in copies {
            match entry {
                PhiCopyEntry::Scalar(dst, val, ty) => match val {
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
                    Val::Global(_) | Val::ConstGep { .. } => {
                        let tmp = self.materialize_val(val, ty)?;
                        reg_copies.push((*dst, tmp));
                    }
                    _ => return Err(format!("unsupported scalar phi value `{val:?}`")),
                },
                PhiCopyEntry::Agg(dst_lanes, val, ty) => {
                    let src_lanes = self.materialize_agg_val(val, ty)?;
                    if src_lanes.len() != dst_lanes.len() {
                        return Err("aggregate phi lane mismatch".into());
                    }
                    for (&d, &s) in dst_lanes.iter().zip(src_lanes.iter()) {
                        if d != s {
                            reg_copies.push((d, s));
                        }
                    }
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

    fn emit_scalar_binop(
        &mut self,
        d: u16,
        op: BinOpKind,
        ty: &LlvmType,
        l: u16,
        r: u16,
        rhs_const: Option<i128>,
    ) -> Result<(), String> {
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
                } else if let Some(c) = rhs_const {
                    let cu = c as u64;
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
                } else if let Some(c) = rhs_const {
                    let cu = c as u64;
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
            BinOpKind::FRem => {
                let q = self.alloc_reg()?;
                self.emit(IrOp::FDiv64, q, l, r, 0);
                let qt = self.alloc_reg()?;
                self.emit_f64_round_op(qt, q, RoundMode::Trunc)?;
                let prod = self.alloc_reg()?;
                self.emit(IrOp::FMul64, prod, qt, r, 0);
                self.emit(IrOp::FSub64, d, l, prod, 0);
            }
        }
        Ok(())
    }

    /// Pure-register IEEE-754 binary64 `ldexp(x, k)` (`x * 2^k`) using 3 monotonic normal power-of-2
    /// factors so subnormals, overflow (`+inf`), underflow (`0.0`), `-0.0`, and `NaN` are exact.
    fn emit_f64_ldexp(&mut self, dst: u16, x: u16, k_i64: u16) -> Result<(), String> {
        let min_k = self.emit_const(-2098)?;
        let max_k = self.emit_const(2098)?;
        let lt_min = self.alloc_reg()?;
        self.emit(IrOp::CmpLt, lt_min, k_i64, min_k, 0);
        let kc1 = self.alloc_reg()?;
        self.emit_select_bits(kc1, lt_min, min_k, k_i64)?;
        let gt_max = self.alloc_reg()?;
        self.emit(IrOp::CmpGt, gt_max, kc1, max_k, 0);
        let kc = self.alloc_reg()?;
        self.emit_select_bits(kc, gt_max, max_k, kc1)?;

        let c3 = self.emit_const(3)?;
        let c2 = self.emit_const(2)?;
        let k1 = self.alloc_reg()?;
        self.emit(IrOp::Div, k1, kc, c3, 0);
        let rem = self.alloc_reg()?;
        self.emit(IrOp::Sub, rem, kc, k1, 0);
        let k2 = self.alloc_reg()?;
        self.emit(IrOp::Div, k2, rem, c2, 0);
        let k3 = self.alloc_reg()?;
        self.emit(IrOp::Sub, k3, rem, k2, 0);

        let bias = self.emit_const(1023)?;
        let c52 = self.emit_const(52)?;
        let mut cur = x;
        for ki in [k1, k2, k3] {
            let ei = self.alloc_reg()?;
            self.emit(IrOp::Add, ei, ki, bias, 0);
            let pow2 = self.alloc_reg()?;
            self.emit(IrOp::Shl, pow2, ei, c52, 0);
            let next = self.alloc_reg()?;
            self.emit(IrOp::FMul64, next, cur, pow2, 0);
            cur = next;
        }
        self.emit(IrOp::Copy, dst, cur, 0, 0);
        Ok(())
    }

    /// Pure-register IEEE-754 binary64 `ln` (`mode=0`), `log2` (`mode=1`), and `log10` (`mode=2`).
    fn emit_f64_log_family(&mut self, dst: u16, x: u16, mode: u8) -> Result<(), String> {
        let abs_mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
        let mant_mask = self.emit_const(0x000F_FFFF_FFFF_FFFF)?;
        let one_f = self.emit_const((1.0f64).to_bits() as i64)?;
        let inf_bits = self.emit_const(0x7FF0_0000_0000_0000)?;
        let ninf_bits = self.emit_const(0xFFF0_0000_0000_0000u64 as i64)?;
        let qnan_bits = self.emit_const(0x7FF8_0000_0000_0000)?;
        let zero = self.emit_const(0)?;
        let c52 = self.emit_const(52)?;

        let ax = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, ax, x, abs_mask, 0);
        let is_zero = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_zero, ax, zero, 0);
        let is_nan = self.alloc_reg()?;
        self.emit(IrOp::CmpGt, is_nan, ax, inf_bits, 0);
        let x_lt0 = self.alloc_reg()?;
        self.emit(IrOp::CmpLt, x_lt0, x, zero, 0);
        let nz = self.alloc_reg()?;
        self.emit(IrOp::CmpNe, nz, ax, zero, 0);
        let is_neg = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, is_neg, x_lt0, nz, 0);
        let is_pinf = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, is_pinf, x, inf_bits, 0);

        // Pre-normalize subnormal positive inputs by 2^54.
        let e_top = self.alloc_reg()?;
        self.emit(IrOp::Shr, e_top, ax, c52, 0);
        let e_is0 = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, e_is0, e_top, zero, 0);
        let is_sub = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, is_sub, e_is0, nz, 0);
        let two54 = self.emit_const((18014398509481984.0f64).to_bits() as i64)?;
        let scale_in = self.alloc_reg()?;
        self.emit_select_bits(scale_in, is_sub, two54, one_f)?;
        let xn = self.alloc_reg()?;
        self.emit(IrOp::FMul64, xn, x, scale_in, 0);

        let axn = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, axn, xn, abs_mask, 0);
        let e_raw = self.alloc_reg()?;
        self.emit(IrOp::Shr, e_raw, axn, c52, 0);
        let bias_norm = self.emit_const(1023)?;
        let bias_sub = self.emit_const(1023 + 54)?;
        let eff_bias = self.alloc_reg()?;
        self.emit_select_bits(eff_bias, is_sub, bias_sub, bias_norm)?;
        let k0 = self.alloc_reg()?;
        self.emit(IrOp::Sub, k0, e_raw, eff_bias, 0);

        let mant_bits = self.alloc_reg()?;
        self.emit(IrOp::BitAnd, mant_bits, axn, mant_mask, 0);
        let m0 = self.alloc_reg()?;
        self.emit(IrOp::BitOr, m0, mant_bits, one_f, 0);

        // Fold m0 from [1.0, 2.0) into [sqrt(0.5), sqrt(2.0)] around 1.0.
        let sqrt2 = self.emit_const(std::f64::consts::SQRT_2.to_bits() as i64)?;
        let half = self.emit_const((0.5f64).to_bits() as i64)?;
        let gt_s2 = self.alloc_reg()?;
        self.emit(IrOp::FCmpLt64, gt_s2, sqrt2, m0, 0);
        let m_half = self.alloc_reg()?;
        self.emit(IrOp::FMul64, m_half, m0, half, 0);
        let m = self.alloc_reg()?;
        self.emit_select_bits(m, gt_s2, m_half, m0)?;
        let k = self.alloc_reg()?;
        self.emit(IrOp::Add, k, k0, gt_s2, 0);
        let kf = self.alloc_reg()?;
        self.emit(IrOp::I64ToF64, kf, k, 0, 0);

        // u = (m - 1) / (m + 1), |u| <= 3 - 2*sqrt(2) ~= 0.171573, t = u^2.
        let num = self.alloc_reg()?;
        self.emit(IrOp::FSub64, num, m, one_f, 0);
        let den = self.alloc_reg()?;
        self.emit(IrOp::FAdd64, den, m, one_f, 0);
        let u = self.alloc_reg()?;
        self.emit(IrOp::FDiv64, u, num, den, 0);
        let two_u = self.alloc_reg()?;
        self.emit(IrOp::FAdd64, two_u, u, u, 0);
        let t = self.alloc_reg()?;
        self.emit(IrOp::FMul64, t, u, u, 0);

        let mut q = self.emit_const((1.0f64 / 19.0).to_bits() as i64)?;
        for &denom in &[17.0f64, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
            let c = self.emit_const((1.0f64 / denom).to_bits() as i64)?;
            let p = self.alloc_reg()?;
            self.emit(IrOp::FMul64, p, q, t, 0);
            let s = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, s, p, c, 0);
            q = s;
        }
        let tq = self.alloc_reg()?;
        self.emit(IrOp::FMul64, tq, t, q, 0);
        let tail = self.alloc_reg()?;
        self.emit(IrOp::FMul64, tail, two_u, tq, 0);
        let ln_m = self.alloc_reg()?;
        self.emit(IrOp::FAdd64, ln_m, two_u, tail, 0);

        let res_norm = if mode == 1 {
            let log2_e = self.emit_const(std::f64::consts::LOG2_E.to_bits() as i64)?;
            let frac = self.alloc_reg()?;
            self.emit(IrOp::FMul64, frac, ln_m, log2_e, 0);
            let out = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, out, kf, frac, 0);
            out
        } else {
            let ln2_hi = self.emit_const((0.693147180369123816490f64).to_bits() as i64)?;
            let ln2_lo = self.emit_const((1.90821492927058770002e-10f64).to_bits() as i64)?;
            let hi = self.alloc_reg()?;
            self.emit(IrOp::FMul64, hi, kf, ln2_hi, 0);
            let lo = self.alloc_reg()?;
            self.emit(IrOp::FMul64, lo, kf, ln2_lo, 0);
            let mid = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, mid, ln_m, lo, 0);
            let ln_x = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, ln_x, hi, mid, 0);
            if mode == 2 {
                let log10_e = self.emit_const(std::f64::consts::LOG10_E.to_bits() as i64)?;
                let out = self.alloc_reg()?;
                self.emit(IrOp::FMul64, out, ln_x, log10_e, 0);
                out
            } else {
                ln_x
            }
        };

        let r1 = self.alloc_reg()?;
        self.emit_select_bits(r1, is_pinf, inf_bits, res_norm)?;
        let r2 = self.alloc_reg()?;
        self.emit_select_bits(r2, is_zero, ninf_bits, r1)?;
        let bad = self.alloc_reg()?;
        self.emit(IrOp::BitOr, bad, is_nan, is_neg, 0);
        self.emit_select_bits(dst, bad, qnan_bits, r2)
    }

    /// Pure-register IEEE-754 binary64 `exp(x)` (`is_exp2=false`) and `exp2(x)` (`is_exp2=true`).
    fn emit_f64_exp_family(&mut self, dst: u16, x: u16, is_exp2: bool) -> Result<(), String> {
        let is_nan = self.emit_f64_is_nan(x)?;
        let inf_bits = self.emit_const(0x7FF0_0000_0000_0000)?;
        let zero_f = self.emit_const(0)?;
        let one_f = self.emit_const((1.0f64).to_bits() as i64)?;

        let (hi_lim_v, lo_lim_v) = if is_exp2 {
            (1024.0f64, -1075.0f64)
        } else {
            (709.782712893384f64, -745.1332191019412f64)
        };
        let hi_lim = self.emit_const(hi_lim_v.to_bits() as i64)?;
        let lo_lim = self.emit_const(lo_lim_v.to_bits() as i64)?;
        let is_ov = self.alloc_reg()?;
        self.emit(IrOp::FCmpLt64, is_ov, hi_lim, x, 0);
        let is_un = self.alloc_reg()?;
        self.emit(IrOp::FCmpLt64, is_un, x, lo_lim, 0);

        // Clamp working x into safe range before F64ToI64.
        let c1 = self.alloc_reg()?;
        self.emit_select_bits(c1, is_ov, hi_lim, x)?;
        let xc1 = self.alloc_reg()?;
        self.emit_select_bits(xc1, is_un, lo_lim, c1)?;
        let xc = self.alloc_reg()?;
        self.emit_select_bits(xc, is_nan, zero_f, xc1)?;

        let scaled = if is_exp2 {
            xc
        } else {
            let log2_e = self.emit_const(std::f64::consts::LOG2_E.to_bits() as i64)?;
            let s = self.alloc_reg()?;
            self.emit(IrOp::FMul64, s, xc, log2_e, 0);
            s
        };
        let kf = self.alloc_reg()?;
        self.emit_f64_round_op(kf, scaled, RoundMode::Round)?;
        let k = self.alloc_reg()?;
        self.emit(IrOp::F64ToI64, k, kf, 0, 0);

        let ln2_hi = self.emit_const((0.693147180369123816490f64).to_bits() as i64)?;
        let ln2_lo = self.emit_const((1.90821492927058770002e-10f64).to_bits() as i64)?;
        let r = if is_exp2 {
            let d = self.alloc_reg()?;
            self.emit(IrOp::FSub64, d, xc, kf, 0);
            let r_hi = self.alloc_reg()?;
            self.emit(IrOp::FMul64, r_hi, d, ln2_hi, 0);
            let r_lo = self.alloc_reg()?;
            self.emit(IrOp::FMul64, r_lo, d, ln2_lo, 0);
            let out = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, out, r_hi, r_lo, 0);
            out
        } else {
            let kh = self.alloc_reg()?;
            self.emit(IrOp::FMul64, kh, kf, ln2_hi, 0);
            let kl = self.alloc_reg()?;
            self.emit(IrOp::FMul64, kl, kf, ln2_lo, 0);
            let t1 = self.alloc_reg()?;
            self.emit(IrOp::FSub64, t1, xc, kh, 0);
            let out = self.alloc_reg()?;
            self.emit(IrOp::FSub64, out, t1, kl, 0);
            out
        };

        // Degree-12 Horner series for exp(r), |r| <= ln(2)/2 ~= 0.346574.
        const INV_FACT: [f64; 11] = [
            1.0 / 479001600.0,
            1.0 / 39916800.0,
            1.0 / 3628800.0,
            1.0 / 362880.0,
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            1.0 / 2.0,
        ];
        let mut poly = self.emit_const(INV_FACT[0].to_bits() as i64)?;
        for &coeff in &INV_FACT[1..] {
            let c = self.emit_const(coeff.to_bits() as i64)?;
            let p = self.alloc_reg()?;
            self.emit(IrOp::FMul64, p, poly, r, 0);
            let s = self.alloc_reg()?;
            self.emit(IrOp::FAdd64, s, p, c, 0);
            poly = s;
        }
        let r2 = self.alloc_reg()?;
        self.emit(IrOp::FMul64, r2, r, r, 0);
        let tail = self.alloc_reg()?;
        self.emit(IrOp::FMul64, tail, r2, poly, 0);
        let r_tail = self.alloc_reg()?;
        self.emit(IrOp::FAdd64, r_tail, r, tail, 0);
        let er = self.alloc_reg()?;
        self.emit(IrOp::FAdd64, er, one_f, r_tail, 0);

        let scaled_res = self.alloc_reg()?;
        self.emit_f64_ldexp(scaled_res, er, k)?;
        let r1 = self.alloc_reg()?;
        self.emit_select_bits(r1, is_ov, inf_bits, scaled_res)?;
        let r2_out = self.alloc_reg()?;
        self.emit_select_bits(r2_out, is_un, zero_f, r1)?;
        self.emit_select_bits(dst, is_nan, x, r2_out)
    }

    /// Lower 128-bit (`[lo, hi]`) arithmetic, bitwise, and constant/variable shift operations.
    fn emit_i128_binop(
        &mut self,
        d_lanes: &[u16],
        op: BinOpKind,
        lhs: &Val,
        rhs: &Val,
    ) -> Result<(), String> {
        let ty = LlvmType::Int(128);
        let l_lanes = self.materialize_agg_val(lhs, &ty)?;
        let (a_lo, a_hi) = (l_lanes[0], l_lanes[1]);
        let (d_lo, d_hi) = (d_lanes[0], d_lanes[1]);

        if matches!(op, BinOpKind::Shl | BinOpKind::LShr | BinOpKind::AShr) {
            if let Val::Int(c) = *rhs {
                let s = (c as u128).min(128) as u32;
                match op {
                    BinOpKind::Shl => {
                        if s == 0 {
                            self.emit(IrOp::Copy, d_lo, a_lo, 0, 0);
                            self.emit(IrOp::Copy, d_hi, a_hi, 0, 0);
                        } else if s < 64 {
                            let sc = self.emit_const(s as i64)?;
                            let inv = self.emit_const((64 - s) as i64)?;
                            let nlo = self.alloc_reg()?;
                            self.emit(IrOp::Shl, nlo, a_lo, sc, 0);
                            let hi_p = self.alloc_reg()?;
                            self.emit(IrOp::Shl, hi_p, a_hi, sc, 0);
                            let lo_c = self.alloc_reg()?;
                            self.emit_lshr(lo_c, a_lo, inv, 64)?;
                            self.emit(IrOp::Copy, d_lo, nlo, 0, 0);
                            self.emit(IrOp::BitOr, d_hi, hi_p, lo_c, 0);
                        } else if s == 64 {
                            let z = self.emit_const(0)?;
                            self.emit(IrOp::Copy, d_lo, z, 0, 0);
                            self.emit(IrOp::Copy, d_hi, a_lo, 0, 0);
                        } else if s < 128 {
                            let z = self.emit_const(0)?;
                            let kc = self.emit_const((s - 64) as i64)?;
                            let nhi = self.alloc_reg()?;
                            self.emit(IrOp::Shl, nhi, a_lo, kc, 0);
                            self.emit(IrOp::Copy, d_lo, z, 0, 0);
                            self.emit(IrOp::Copy, d_hi, nhi, 0, 0);
                        } else {
                            let z = self.emit_const(0)?;
                            self.emit(IrOp::Copy, d_lo, z, 0, 0);
                            self.emit(IrOp::Copy, d_hi, z, 0, 0);
                        }
                    }
                    BinOpKind::LShr | BinOpKind::AShr => {
                        let is_ashr = op == BinOpKind::AShr;
                        if s == 0 {
                            self.emit(IrOp::Copy, d_lo, a_lo, 0, 0);
                            self.emit(IrOp::Copy, d_hi, a_hi, 0, 0);
                        } else if s < 64 {
                            let sc = self.emit_const(s as i64)?;
                            let inv = self.emit_const((64 - s) as i64)?;
                            let lo_p = self.alloc_reg()?;
                            self.emit_lshr(lo_p, a_lo, sc, 64)?;
                            let hi_c = self.alloc_reg()?;
                            self.emit(IrOp::Shl, hi_c, a_hi, inv, 0);
                            let nhi = self.alloc_reg()?;
                            if is_ashr {
                                self.emit(IrOp::Shr, nhi, a_hi, sc, 0);
                            } else {
                                self.emit_lshr(nhi, a_hi, sc, 64)?;
                            }
                            self.emit(IrOp::BitOr, d_lo, lo_p, hi_c, 0);
                            self.emit(IrOp::Copy, d_hi, nhi, 0, 0);
                        } else if s == 64 {
                            let nhi = if is_ashr {
                                let c63 = self.emit_const(63)?;
                                let sign = self.alloc_reg()?;
                                self.emit(IrOp::Shr, sign, a_hi, c63, 0);
                                sign
                            } else {
                                self.emit_const(0)?
                            };
                            self.emit(IrOp::Copy, d_lo, a_hi, 0, 0);
                            self.emit(IrOp::Copy, d_hi, nhi, 0, 0);
                        } else if s < 128 {
                            let kc = self.emit_const((s - 64) as i64)?;
                            let nlo = self.alloc_reg()?;
                            let nhi = if is_ashr {
                                self.emit(IrOp::Shr, nlo, a_hi, kc, 0);
                                let c63 = self.emit_const(63)?;
                                let sign = self.alloc_reg()?;
                                self.emit(IrOp::Shr, sign, a_hi, c63, 0);
                                sign
                            } else {
                                self.emit_lshr(nlo, a_hi, kc, 64)?;
                                self.emit_const(0)?
                            };
                            self.emit(IrOp::Copy, d_lo, nlo, 0, 0);
                            self.emit(IrOp::Copy, d_hi, nhi, 0, 0);
                        } else {
                            let fill = if is_ashr {
                                let c63 = self.emit_const(63)?;
                                let sign = self.alloc_reg()?;
                                self.emit(IrOp::Shr, sign, a_hi, c63, 0);
                                sign
                            } else {
                                self.emit_const(0)?
                            };
                            self.emit(IrOp::Copy, d_lo, fill, 0, 0);
                            self.emit(IrOp::Copy, d_hi, fill, 0, 0);
                        }
                    }
                    _ => unreachable!(),
                }
                return Ok(());
            }

            // Variable 128-bit shift by `b_lo & 127`.
            let r_lanes = self.materialize_agg_val(rhs, &ty)?;
            let m127 = self.emit_const(127)?;
            let m63 = self.emit_const(63)?;
            let c64 = self.emit_const(64)?;
            let zero = self.emit_const(0)?;
            let s = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, s, r_lanes[0], m127, 0);
            let sh = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, sh, s, m63, 0);
            let sh_is0 = self.alloc_reg()?;
            self.emit(IrOp::CmpEq, sh_is0, sh, zero, 0);
            let ge64 = self.alloc_reg()?;
            self.emit(IrOp::CmpGe, ge64, s, c64, 0);
            let inv_raw = self.alloc_reg()?;
            self.emit(IrOp::Sub, inv_raw, c64, sh, 0);
            let inv = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, inv, inv_raw, m63, 0);

            match op {
                BinOpKind::Shl => {
                    let lo_lt = self.alloc_reg()?;
                    self.emit(IrOp::Shl, lo_lt, a_lo, sh, 0);
                    let hi_p = self.alloc_reg()?;
                    self.emit(IrOp::Shl, hi_p, a_hi, sh, 0);
                    let lo_c = self.alloc_reg()?;
                    self.emit_lshr(lo_c, a_lo, inv, 64)?;
                    let lo_c_safe = self.alloc_reg()?;
                    self.emit_select_bits(lo_c_safe, sh_is0, zero, lo_c)?;
                    let hi_lt = self.alloc_reg()?;
                    self.emit(IrOp::BitOr, hi_lt, hi_p, lo_c_safe, 0);
                    let hi_ge = lo_lt;
                    self.emit_select_bits(d_lo, ge64, zero, lo_lt)?;
                    self.emit_select_bits(d_hi, ge64, hi_ge, hi_lt)?;
                }
                BinOpKind::LShr | BinOpKind::AShr => {
                    let is_ashr = op == BinOpKind::AShr;
                    let lo_p = self.alloc_reg()?;
                    self.emit_lshr(lo_p, a_lo, sh, 64)?;
                    let hi_c = self.alloc_reg()?;
                    self.emit(IrOp::Shl, hi_c, a_hi, inv, 0);
                    let hi_c_safe = self.alloc_reg()?;
                    self.emit_select_bits(hi_c_safe, sh_is0, zero, hi_c)?;
                    let lo_lt = self.alloc_reg()?;
                    self.emit(IrOp::BitOr, lo_lt, lo_p, hi_c_safe, 0);
                    let hi_lt = self.alloc_reg()?;
                    if is_ashr {
                        self.emit(IrOp::Shr, hi_lt, a_hi, sh, 0);
                    } else {
                        self.emit_lshr(hi_lt, a_hi, sh, 64)?;
                    }
                    let hi_ge = if is_ashr {
                        let c63 = self.emit_const(63)?;
                        let sign = self.alloc_reg()?;
                        self.emit(IrOp::Shr, sign, a_hi, c63, 0);
                        sign
                    } else {
                        zero
                    };
                    self.emit_select_bits(d_lo, ge64, hi_lt, lo_lt)?;
                    self.emit_select_bits(d_hi, ge64, hi_ge, hi_lt)?;
                }
                _ => unreachable!(),
            }
            return Ok(());
        }

        let r_lanes = self.materialize_agg_val(rhs, &ty)?;
        let (b_lo, b_hi) = (r_lanes[0], r_lanes[1]);
        match op {
            BinOpKind::And => {
                self.emit(IrOp::BitAnd, d_lo, a_lo, b_lo, 0);
                self.emit(IrOp::BitAnd, d_hi, a_hi, b_hi, 0);
            }
            BinOpKind::Or => {
                self.emit(IrOp::BitOr, d_lo, a_lo, b_lo, 0);
                self.emit(IrOp::BitOr, d_hi, a_hi, b_hi, 0);
            }
            BinOpKind::Xor => {
                self.emit(IrOp::BitXor, d_lo, a_lo, b_lo, 0);
                self.emit(IrOp::BitXor, d_hi, a_hi, b_hi, 0);
            }
            BinOpKind::Add => {
                let sum_lo = self.alloc_reg()?;
                self.emit(IrOp::Add, sum_lo, a_lo, b_lo, 0);
                let carry = self.alloc_reg()?;
                self.emit_cmp_u64(carry, IrOp::CmpLt, sum_lo, a_lo)?;
                let t_hi = self.alloc_reg()?;
                self.emit(IrOp::Add, t_hi, a_hi, b_hi, 0);
                let sum_hi = self.alloc_reg()?;
                self.emit(IrOp::Add, sum_hi, t_hi, carry, 0);
                self.emit(IrOp::Copy, d_lo, sum_lo, 0, 0);
                self.emit(IrOp::Copy, d_hi, sum_hi, 0, 0);
            }
            BinOpKind::Sub => {
                let borrow = self.alloc_reg()?;
                self.emit_cmp_u64(borrow, IrOp::CmpLt, a_lo, b_lo)?;
                let diff_lo = self.alloc_reg()?;
                self.emit(IrOp::Sub, diff_lo, a_lo, b_lo, 0);
                let t_hi = self.alloc_reg()?;
                self.emit(IrOp::Sub, t_hi, a_hi, b_hi, 0);
                let diff_hi = self.alloc_reg()?;
                self.emit(IrOp::Sub, diff_hi, t_hi, borrow, 0);
                self.emit(IrOp::Copy, d_lo, diff_lo, 0, 0);
                self.emit(IrOp::Copy, d_hi, diff_hi, 0, 0);
            }
            BinOpKind::Mul => {
                let prod_lo = self.alloc_reg()?;
                self.emit(IrOp::Mul, prod_lo, a_lo, b_lo, 0);
                let hi0 = self.alloc_reg()?;
                self.emit_umul_hi_u64(hi0, a_lo, b_lo)?;
                let c1 = self.alloc_reg()?;
                self.emit(IrOp::Mul, c1, a_lo, b_hi, 0);
                let c2 = self.alloc_reg()?;
                self.emit(IrOp::Mul, c2, a_hi, b_lo, 0);
                let s1 = self.alloc_reg()?;
                self.emit(IrOp::Add, s1, hi0, c1, 0);
                let prod_hi = self.alloc_reg()?;
                self.emit(IrOp::Add, prod_hi, s1, c2, 0);
                self.emit(IrOp::Copy, d_lo, prod_lo, 0, 0);
                self.emit(IrOp::Copy, d_hi, prod_hi, 0, 0);
            }
            _ => return Err(format!("unsupported i128 binop `{op:?}`")),
        }
        Ok(())
    }

    fn lower_atomicrmw(
        &mut self,
        dst: &str,
        op: AtomicRmwOp,
        ty: &LlvmType,
        ptr: &Val,
        val: &Val,
    ) -> Result<(), String> {
        let (width_bytes, bit_width, is_f32): (u8, u32, bool) = match ty {
            LlvmType::Int(8) => (1, 8, false),
            LlvmType::Int(32) => (4, 32, false),
            LlvmType::Int(64) | LlvmType::Ptr | LlvmType::Double => (8, 64, false),
            LlvmType::Float => (4, 32, true),
            other => return Err(format!("unsupported atomicrmw type `{other:?}`")),
        };

        let hw_subop: Option<u8> = match op {
            AtomicRmwOp::Add if matches!(ty, LlvmType::Int(8 | 32 | 64)) => Some(0),
            AtomicRmwOp::Sub if matches!(ty, LlvmType::Int(8 | 32 | 64)) => Some(1),
            AtomicRmwOp::Xchg => Some(2),
            AtomicRmwOp::And if matches!(ty, LlvmType::Int(8 | 32 | 64)) => Some(3),
            AtomicRmwOp::Or if matches!(ty, LlvmType::Int(8 | 32 | 64)) => Some(4),
            AtomicRmwOp::Xor if matches!(ty, LlvmType::Int(8 | 32 | 64)) => Some(5),
            _ => None,
        };

        let d = self.ssa_vreg[dst];
        let ptr_reg = self.materialize_val(ptr, &LlvmType::Ptr)?;
        let val_raw = self.materialize_val(val, ty)?;

        if let Some(subop) = hw_subop {
            let val_mem = if is_f32 {
                let vm = self.alloc_reg()?;
                self.emit_f64_bits_to_f32_bits(vm, val_raw)?;
                vm
            } else {
                self.zext_width(val_raw, bit_width)?
            };
            let imm = (width_bytes as i64) | ((subop as i64) << 8);
            if is_f32 {
                let old_bits = self.alloc_reg()?;
                self.emit(IrOp::AtomicRmw, old_bits, ptr_reg, val_mem, imm);
                let clean = self.zext_width(old_bits, 32)?;
                self.emit_f32_bits_to_f64_bits(d, clean)?;
            } else if bit_width < 64 {
                let old_raw = self.alloc_reg()?;
                self.emit(IrOp::AtomicRmw, old_raw, ptr_reg, val_mem, imm);
                let clean = self.zext_width(old_raw, bit_width)?;
                self.emit(IrOp::Copy, d, clean, 0, 0);
            } else {
                self.emit(IrOp::AtomicRmw, d, ptr_reg, val_mem, imm);
            }
            return Ok(());
        }

        // CAS retry loop for `nand`, `max`, `min`, `umax`, `umin`, `fadd`, `fsub`, `fmax`, `fmin`.
        self.mem_loop_counter += 1;
        let cid = self.mem_loop_counter;
        let lbl_retry = format!("__armw_cas_{cid}");
        let lid = self.get_or_alloc_label(&lbl_retry)?;
        self.emit(IrOp::Label, 0, 0, 0, lid);

        let cur_mem = self.alloc_reg()?;
        self.emit_load_bytes_by_size(cur_mem, ptr_reg, width_bytes as u64)?;
        let cur_clean = self.zext_width(cur_mem, bit_width)?;

        let desired_mem = match op {
            AtomicRmwOp::Nand if matches!(ty, LlvmType::Int(8 | 32 | 64)) => {
                let vm = self.zext_width(val_raw, bit_width)?;
                let a = self.alloc_reg()?;
                self.emit(IrOp::BitAnd, a, cur_clean, vm, 0);
                let neg1 = self.emit_const(-1)?;
                let inv = self.alloc_reg()?;
                self.emit(IrOp::BitXor, inv, a, neg1, 0);
                self.zext_width(inv, bit_width)?
            }
            AtomicRmwOp::Max | AtomicRmwOp::Min | AtomicRmwOp::UMax | AtomicRmwOp::UMin
                if matches!(ty, LlvmType::Int(8 | 32 | 64)) =>
            {
                let intr = match op {
                    AtomicRmwOp::Max => "llvm.smax.",
                    AtomicRmwOp::Min => "llvm.smin.",
                    AtomicRmwOp::UMax => "llvm.umax.",
                    _ => "llvm.umin.",
                };
                let res = self.alloc_reg()?;
                self.emit_scalar_intrinsic(res, ty, ty, intr, &[cur_clean, val_raw])?;
                self.zext_width(res, bit_width)?
            }
            AtomicRmwOp::FAdd | AtomicRmwOp::FSub | AtomicRmwOp::FMax | AtomicRmwOp::FMin
                if ty.is_float_ty() =>
            {
                let cur_f64 = if is_f32 {
                    let cf = self.alloc_reg()?;
                    self.emit_f32_bits_to_f64_bits(cf, cur_clean)?;
                    cf
                } else {
                    cur_clean
                };
                let next_f64 = self.alloc_reg()?;
                match op {
                    AtomicRmwOp::FAdd => self.emit(IrOp::FAdd64, next_f64, cur_f64, val_raw, 0),
                    AtomicRmwOp::FSub => self.emit(IrOp::FSub64, next_f64, cur_f64, val_raw, 0),
                    AtomicRmwOp::FMax => self.emit_scalar_intrinsic(
                        next_f64,
                        ty,
                        ty,
                        "llvm.maxnum.",
                        &[cur_f64, val_raw],
                    )?,
                    AtomicRmwOp::FMin => self.emit_scalar_intrinsic(
                        next_f64,
                        ty,
                        ty,
                        "llvm.minnum.",
                        &[cur_f64, val_raw],
                    )?,
                    _ => unreachable!(),
                }
                if is_f32 {
                    let nb = self.alloc_reg()?;
                    self.emit_f64_bits_to_f32_bits(nb, next_f64)?;
                    nb
                } else {
                    next_f64
                }
            }
            _ => return Err(format!("unsupported atomicrmw `{op:?}` on `{ty:?}`")),
        };

        let imm = (width_bytes as i64) | ((desired_mem as i64) << 16);
        let old_raw = self.alloc_reg()?;
        self.emit(IrOp::AtomicCmpXchg, old_raw, ptr_reg, cur_clean, imm);
        let old_clean = self.zext_width(old_raw, bit_width)?;
        let ok = self.alloc_reg()?;
        self.emit(IrOp::CmpEq, ok, old_clean, cur_clean, 0);
        self.emit_br_if_zero(ok, &lbl_retry)?;

        if is_f32 {
            self.emit_f32_bits_to_f64_bits(d, old_clean)?;
        } else {
            self.emit(IrOp::Copy, d, old_clean, 0, 0);
        }
        Ok(())
    }

    fn lower_cmpxchg(
        &mut self,
        dst: &str,
        ty: &LlvmType,
        ptr: &Val,
        cmp: &Val,
        new_val: &Val,
    ) -> Result<(), String> {
        let (width_bytes, bit_width, is_f32): (u8, u32, bool) = match ty {
            LlvmType::Int(8) => (1, 8, false),
            LlvmType::Int(32) => (4, 32, false),
            LlvmType::Int(64) | LlvmType::Ptr | LlvmType::Double => (8, 64, false),
            LlvmType::Float => (4, 32, true),
            other => return Err(format!("unsupported cmpxchg type `{other:?}`")),
        };
        let d_lanes = self
            .ssa_agg_vregs
            .get(dst)
            .cloned()
            .ok_or_else(|| format!("missing aggregate vregs for cmpxchg `%{dst}`"))?;
        let ptr_reg = self.materialize_val(ptr, &LlvmType::Ptr)?;
        let cmp_raw = self.materialize_val(cmp, ty)?;
        let new_raw = self.materialize_val(new_val, ty)?;
        let (cmp_mem, new_mem) = if is_f32 {
            let cm = self.alloc_reg()?;
            self.emit_f64_bits_to_f32_bits(cm, cmp_raw)?;
            let nm = self.alloc_reg()?;
            self.emit_f64_bits_to_f32_bits(nm, new_raw)?;
            (cm, nm)
        } else {
            (
                self.zext_width(cmp_raw, bit_width)?,
                self.zext_width(new_raw, bit_width)?,
            )
        };
        // Single hardware `lock cmpxchg` (`want_flag = 0` returns zero-extended old value).
        // Success flag `lane 1` is computed directly via `old_clean == cmp_mem` without a second access!
        let imm = (width_bytes as i64) | ((new_mem as i64) << 16);
        let old_raw = self.alloc_reg()?;
        self.emit(IrOp::AtomicCmpXchg, old_raw, ptr_reg, cmp_mem, imm);
        let old_clean = self.zext_width(old_raw, bit_width)?;
        self.emit(IrOp::CmpEq, d_lanes[1], old_clean, cmp_mem, 0);
        if is_f32 {
            self.emit_f32_bits_to_f64_bits(d_lanes[0], old_clean)?;
        } else {
            self.emit(IrOp::Copy, d_lanes[0], old_clean, 0, 0);
        }
        Ok(())
    }

    fn emit_scalar_icmp(
        &mut self,
        d: u16,
        pred: ICmpPred,
        w: u32,
        l: u16,
        r: u16,
    ) -> Result<(), String> {
        match pred {
            ICmpPred::Eq | ICmpPred::Ne => {
                let zl = self.zext_width(l, w)?;
                let zr = self.zext_width(r, w)?;
                let op = if pred == ICmpPred::Eq {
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

    fn emit_scalar_fcmp(
        &mut self,
        d: u16,
        pred: FCmpPred,
        a: u16,
        b: u16,
    ) -> Result<(), String> {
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
            FCmpPred::Ord
            | FCmpPred::Uno
            | FCmpPred::Ole
            | FCmpPred::Oge
            | FCmpPred::Oeq
            | FCmpPred::Ult
            | FCmpPred::Ugt
            | FCmpPred::Une => {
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

    fn emit_scalar_cast(
        &mut self,
        d: u16,
        kind: CastKind,
        src_ty: &LlvmType,
        v: u16,
        dst_ty: &LlvmType,
    ) -> Result<(), String> {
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
            CastKind::Bitcast => match (src_ty, dst_ty) {
                (LlvmType::Int(32), LlvmType::Float) => {
                    self.emit_f32_bits_to_f64_bits(d, v)?;
                }
                (LlvmType::Float, LlvmType::Int(32)) => {
                    self.emit_f64_bits_to_f32_bits(d, v)?;
                }
                _ => self.emit(IrOp::Copy, d, v, 0, 0),
            },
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
                self.emit(IrOp::Copy, d, v, 0, 0);
            }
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
                if *ty == LlvmType::Int(128) {
                    let d_lanes = self.ssa_agg_vregs[dst].clone();
                    return self.emit_i128_binop(&d_lanes, *op, lhs, rhs);
                }
                if ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    let l = self.materialize_val(lhs, ty)?;
                    let r = self.materialize_val(rhs, ty)?;
                    let rc = match rhs {
                        Val::Int(c) => Some(*c),
                        _ => None,
                    };
                    return self.emit_scalar_binop(d, *op, ty, l, r, rc);
                }
                if let LlvmType::Vector(n, elem) = ty {
                    if *n <= MAX_VEC_LANES as u64 && elem.is_scalar_value() {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let l_lanes = self.materialize_agg_val(lhs, ty)?;
                        let r_lanes = self.materialize_agg_val(rhs, ty)?;
                        for i in 0..(d_lanes.len()) {
                            let rc = match rhs {
                                Val::Splat(_, inner) => match **inner {
                                    Val::Int(c) => Some(c),
                                    _ => None,
                                },
                                Val::Vector(elems) => match elems.get(i) {
                                    Some((_, Val::Int(c))) => Some(*c),
                                    _ => None,
                                },
                                _ => None,
                            };
                            self.emit_scalar_binop(
                                d_lanes[i], *op, elem, l_lanes[i], r_lanes[i], rc,
                            )?;
                        }
                        return Ok(());
                    }
                }
                Err(format!("unsupported binop type `{ty:?}`"))
            }
            ParsedInst::FNeg { dst, ty, val } => {
                if ty.is_float_ty() {
                    let d = self.ssa_vreg[dst];
                    let v = self.materialize_val(val, ty)?;
                    let sign = self.emit_const(i64::MIN)?;
                    self.emit(IrOp::BitXor, d, v, sign, 0);
                    return Ok(());
                }
                if let LlvmType::Vector(n, elem) = ty {
                    if *n <= MAX_VEC_LANES as u64 && elem.is_float_ty() {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v_lanes = self.materialize_agg_val(val, ty)?;
                        let sign = self.emit_const(i64::MIN)?;
                        for (&d, &v) in d_lanes.iter().zip(v_lanes.iter()) {
                            self.emit(IrOp::BitXor, d, v, sign, 0);
                        }
                        return Ok(());
                    }
                }
                Err(format!("unsupported fneg type `{ty:?}`"))
            }
            ParsedInst::ICmp {
                dst,
                pred,
                ty,
                lhs,
                rhs,
            } => {
                if *ty == LlvmType::Int(128) {
                    let d = self.ssa_vreg[dst];
                    let l_lanes = self.materialize_agg_val(lhs, ty)?;
                    let r_lanes = self.materialize_agg_val(rhs, ty)?;
                    let (l_lo, l_hi) = (l_lanes[0], l_lanes[1]);
                    let (r_lo, r_hi) = (r_lanes[0], r_lanes[1]);
                    match pred {
                        ICmpPred::Eq => {
                            let eq_lo = self.alloc_reg()?;
                            self.emit(IrOp::CmpEq, eq_lo, l_lo, r_lo, 0);
                            let eq_hi = self.alloc_reg()?;
                            self.emit(IrOp::CmpEq, eq_hi, l_hi, r_hi, 0);
                            self.emit(IrOp::BitAnd, d, eq_lo, eq_hi, 0);
                        }
                        ICmpPred::Ne => {
                            let ne_lo = self.alloc_reg()?;
                            self.emit(IrOp::CmpNe, ne_lo, l_lo, r_lo, 0);
                            let ne_hi = self.alloc_reg()?;
                            self.emit(IrOp::CmpNe, ne_hi, l_hi, r_hi, 0);
                            self.emit(IrOp::BitOr, d, ne_lo, ne_hi, 0);
                        }
                        ICmpPred::Ult
                        | ICmpPred::Ule
                        | ICmpPred::Ugt
                        | ICmpPred::Uge
                        | ICmpPred::Slt
                        | ICmpPred::Sle
                        | ICmpPred::Sgt
                        | ICmpPred::Sge => {
                            let hi_strict_pred = match pred {
                                ICmpPred::Ult | ICmpPred::Ule => ICmpPred::Ult,
                                ICmpPred::Ugt | ICmpPred::Uge => ICmpPred::Ugt,
                                ICmpPred::Slt | ICmpPred::Sle => ICmpPred::Slt,
                                _ => ICmpPred::Sgt,
                            };
                            let lo_pred = match pred {
                                ICmpPred::Ult | ICmpPred::Slt => ICmpPred::Ult,
                                ICmpPred::Ule | ICmpPred::Sle => ICmpPred::Ule,
                                ICmpPred::Ugt | ICmpPred::Sgt => ICmpPred::Ugt,
                                _ => ICmpPred::Uge,
                            };
                            let hi_eq = self.alloc_reg()?;
                            self.emit(IrOp::CmpEq, hi_eq, l_hi, r_hi, 0);
                            let hi_cmp = self.alloc_reg()?;
                            self.emit_scalar_icmp(hi_cmp, hi_strict_pred, 64, l_hi, r_hi)?;
                            let lo_cmp = self.alloc_reg()?;
                            self.emit_scalar_icmp(lo_cmp, lo_pred, 64, l_lo, r_lo)?;
                            self.emit_select_bits(d, hi_eq, lo_cmp, hi_cmp)?;
                        }
                    }
                    return Ok(());
                }
                if let Some(w) = ty.int_width() {
                    if w > 64 {
                        return Err(format!("unsupported icmp width i{w}"));
                    }
                    let d = self.ssa_vreg[dst];
                    let l = self.materialize_val(lhs, ty)?;
                    let r = self.materialize_val(rhs, ty)?;
                    return self.emit_scalar_icmp(d, *pred, w, l, r);
                }
                if let LlvmType::Vector(n, elem) = ty {
                    if *n <= MAX_VEC_LANES as u64 {
                        if let Some(w) = elem.int_width() {
                            if w <= 64 {
                                let d_lanes = self.ssa_agg_vregs[dst].clone();
                                let l_lanes = self.materialize_agg_val(lhs, ty)?;
                                let r_lanes = self.materialize_agg_val(rhs, ty)?;
                                for i in 0..d_lanes.len() {
                                    self.emit_scalar_icmp(
                                        d_lanes[i], *pred, w, l_lanes[i], r_lanes[i],
                                    )?;
                                }
                                return Ok(());
                            }
                        }
                    }
                }
                Err(format!("unsupported icmp type `{ty:?}`"))
            }
            ParsedInst::FCmp {
                dst,
                pred,
                ty,
                lhs,
                rhs,
            } => {
                if ty.is_float_ty() {
                    let d = self.ssa_vreg[dst];
                    let a = self.materialize_val(lhs, ty)?;
                    let b = self.materialize_val(rhs, ty)?;
                    return self.emit_scalar_fcmp(d, *pred, a, b);
                }
                if let LlvmType::Vector(n, elem) = ty {
                    if *n <= MAX_VEC_LANES as u64 && elem.is_float_ty() {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let a_lanes = self.materialize_agg_val(lhs, ty)?;
                        let b_lanes = self.materialize_agg_val(rhs, ty)?;
                        for i in 0..d_lanes.len() {
                            self.emit_scalar_fcmp(d_lanes[i], *pred, a_lanes[i], b_lanes[i])?;
                        }
                        return Ok(());
                    }
                }
                Err(format!("unsupported fcmp type `{ty:?}`"))
            }
            ParsedInst::Select {
                dst,
                cond_ty,
                cond,
                ty,
                tval,
                fval,
            } => {
                if *cond_ty == LlvmType::Int(1) && ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    let c = self.materialize_val(cond, cond_ty)?;
                    let c1 = self.zext_width(c, 1)?;
                    let tv = self.materialize_val(tval, ty)?;
                    let fv = self.materialize_val(fval, ty)?;
                    return self.emit_select_bits(d, c1, tv, fv);
                }
                if agg_lane_types(ty, self.structs).is_some() {
                    let d_lanes = self.ssa_agg_vregs[dst].clone();
                    let t_lanes = self.materialize_agg_val(tval, ty)?;
                    let f_lanes = self.materialize_agg_val(fval, ty)?;
                    if *cond_ty == LlvmType::Int(1) {
                        let c = self.materialize_val(cond, cond_ty)?;
                        let c1 = self.zext_width(c, 1)?;
                        for i in 0..d_lanes.len() {
                            self.emit_select_bits(d_lanes[i], c1, t_lanes[i], f_lanes[i])?;
                        }
                        return Ok(());
                    }
                    if let LlvmType::Vector(cn, celem) = cond_ty {
                        if **celem == LlvmType::Int(1) && *cn as usize == d_lanes.len() {
                            let c_lanes = self.materialize_agg_val(cond, cond_ty)?;
                            for i in 0..d_lanes.len() {
                                let c1 = self.zext_width(c_lanes[i], 1)?;
                                self.emit_select_bits(d_lanes[i], c1, t_lanes[i], f_lanes[i])?;
                            }
                            return Ok(());
                        }
                    }
                }
                Err(format!("unsupported select `{cond_ty:?}` / `{ty:?}`"))
            }
            ParsedInst::Cast {
                dst,
                kind,
                src_ty,
                val,
                dst_ty,
            } => {
                // Transparent pointer-alloca bitcast needs no IR emission.
                if *kind == CastKind::Bitcast
                    && *dst_ty == LlvmType::Ptr
                    && self.sroa.ptr_map.contains_key(dst)
                {
                    return Ok(());
                }
                if src_ty.is_scalar_value() && dst_ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    let v = self.materialize_val(val, src_ty)?;
                    return self.emit_scalar_cast(d, *kind, src_ty, v, dst_ty);
                }
                // Scalar integer <-> i128 casts (`zext`, `sext`, `trunc`) and `<2 x i64>` bitcasts.
                match (kind, src_ty, dst_ty) {
                    (CastKind::ZExt, LlvmType::Int(sw), LlvmType::Int(128)) if *sw <= 64 => {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v = self.materialize_val(val, src_ty)?;
                        let lo = self.zext_width(v, *sw)?;
                        self.emit(IrOp::Copy, d_lanes[0], lo, 0, 0);
                        self.emit(IrOp::ConstI64, d_lanes[1], 0, 0, 0);
                        return Ok(());
                    }
                    (CastKind::SExt, LlvmType::Int(sw), LlvmType::Int(128)) if *sw <= 64 => {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v = self.materialize_val(val, src_ty)?;
                        let lo = self.sext_width(v, *sw)?;
                        let c63 = self.emit_const(63)?;
                        self.emit(IrOp::Copy, d_lanes[0], lo, 0, 0);
                        self.emit(IrOp::Shr, d_lanes[1], lo, c63, 0);
                        return Ok(());
                    }
                    (CastKind::Trunc, LlvmType::Int(128), LlvmType::Int(dw)) if *dw <= 64 => {
                        let d = self.ssa_vreg[dst];
                        let v_lanes = self.materialize_agg_val(val, src_ty)?;
                        let res = self.zext_width(v_lanes[0], *dw)?;
                        self.emit(IrOp::Copy, d, res, 0, 0);
                        return Ok(());
                    }
                    (CastKind::Bitcast, LlvmType::Int(128), LlvmType::Vector(2, elem))
                        if matches!(elem.as_ref(), LlvmType::Int(64) | LlvmType::Double | LlvmType::Ptr) =>
                    {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v_lanes = self.materialize_agg_val(val, src_ty)?;
                        self.emit(IrOp::Copy, d_lanes[0], v_lanes[0], 0, 0);
                        self.emit(IrOp::Copy, d_lanes[1], v_lanes[1], 0, 0);
                        return Ok(());
                    }
                    (CastKind::Bitcast, LlvmType::Vector(2, elem), LlvmType::Int(128))
                        if matches!(elem.as_ref(), LlvmType::Int(64) | LlvmType::Double | LlvmType::Ptr) =>
                    {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v_lanes = self.materialize_agg_val(val, src_ty)?;
                        self.emit(IrOp::Copy, d_lanes[0], v_lanes[0], 0, 0);
                        self.emit(IrOp::Copy, d_lanes[1], v_lanes[1], 0, 0);
                        return Ok(());
                    }
                    _ => {}
                }
                // Elementwise vector-to-vector casts of identical lane count.
                if let (LlvmType::Vector(sn, se), LlvmType::Vector(dn, de)) = (src_ty, dst_ty) {
                    if *sn == *dn
                        && *sn <= MAX_VEC_LANES as u64
                        && se.is_scalar_value()
                        && de.is_scalar_value()
                    {
                        let d_lanes = self.ssa_agg_vregs[dst].clone();
                        let v_lanes = self.materialize_agg_val(val, src_ty)?;
                        for i in 0..d_lanes.len() {
                            self.emit_scalar_cast(d_lanes[i], *kind, se, v_lanes[i], de)?;
                        }
                        return Ok(());
                    }
                }
                // Vector <-> integer bitcasts (e.g., `<4 x i1> -> i4`, `<2 x i32> <-> i64`, `<2 x float> <-> i64`).
                if *kind == CastKind::Bitcast {
                    if let (LlvmType::Vector(n, se), LlvmType::Int(dw)) = (src_ty, dst_ty) {
                        let lane_bits = match se.as_ref() {
                            LlvmType::Int(w) => Some(*w),
                            LlvmType::Float => Some(32),
                            LlvmType::Double | LlvmType::Ptr => Some(64),
                            _ => None,
                        };
                        if let Some(lw) = lane_bits {
                            if *n <= MAX_VEC_LANES as u64 && (*n as u32) * lw == *dw && *dw <= 64 {
                                let d = self.ssa_vreg[dst];
                                let v_lanes = self.materialize_agg_val(val, src_ty)?;
                                let mut acc = self.emit_const(0)?;
                                for (i, &lv) in v_lanes.iter().enumerate() {
                                    let raw_bits = if **se == LlvmType::Float {
                                        let f32b = self.alloc_reg()?;
                                        self.emit_f64_bits_to_f32_bits(f32b, lv)?;
                                        f32b
                                    } else {
                                        self.zext_width(lv, lw)?
                                    };
                                    let shifted = if i == 0 {
                                        raw_bits
                                    } else {
                                        let sh = self.emit_const((i as u32 * lw) as i64)?;
                                        let s = self.alloc_reg()?;
                                        self.emit(IrOp::Shl, s, raw_bits, sh, 0);
                                        s
                                    };
                                    let next = self.alloc_reg()?;
                                    self.emit(IrOp::BitOr, next, acc, shifted, 0);
                                    acc = next;
                                }
                                self.emit(IrOp::Copy, d, acc, 0, 0);
                                return Ok(());
                            }
                        }
                    }
                    if let (LlvmType::Int(sw), LlvmType::Vector(n, de)) = (src_ty, dst_ty) {
                        let lane_bits = match de.as_ref() {
                            LlvmType::Int(w) => Some(*w),
                            LlvmType::Float => Some(32),
                            LlvmType::Double | LlvmType::Ptr => Some(64),
                            _ => None,
                        };
                        if let Some(lw) = lane_bits {
                            if *n <= MAX_VEC_LANES as u64 && (*n as u32) * lw == *sw && *sw <= 64 {
                                let v = self.materialize_val(val, src_ty)?;
                                let d_lanes = self.ssa_agg_vregs[dst].clone();
                                for (i, &dl) in d_lanes.iter().enumerate() {
                                    let shifted = if i == 0 {
                                        v
                                    } else {
                                        let sh = self.emit_const((i as u32 * lw) as i64)?;
                                        let s = self.alloc_reg()?;
                                        self.emit_lshr(s, v, sh, 64)?;
                                        s
                                    };
                                    let bits = self.zext_width(shifted, lw)?;
                                    if **de == LlvmType::Float {
                                        self.emit_f32_bits_to_f64_bits(dl, bits)?;
                                    } else {
                                        self.emit(IrOp::Copy, dl, bits, 0, 0);
                                    }
                                }
                                return Ok(());
                            }
                        }
                    }
                    // Vector <-> Vector bitcast with different lane counts of identical total bit width
                    // (e.g. `<16 x i8> <-> <2 x i64>`, `<16 x i8> <-> <4 x i32>`, `<8 x i16> <-> <4 x i32>`).
                    if let (LlvmType::Vector(sn, se), LlvmType::Vector(dn, de)) = (src_ty, dst_ty) {
                        let lane_bits = |t: &LlvmType| match t {
                            LlvmType::Int(w) if *w <= 64 => Some(*w),
                            LlvmType::Float => Some(32),
                            LlvmType::Double | LlvmType::Ptr => Some(64),
                            _ => None,
                        };
                        if let (Some(slw), Some(dlw)) = (lane_bits(se), lane_bits(de)) {
                            if *sn <= MAX_VEC_LANES as u64
                                && *dn <= MAX_VEC_LANES as u64
                                && (*sn as u32) * slw == (*dn as u32) * dlw
                                && (slw % dlw == 0 || dlw % slw == 0)
                            {
                                let v_lanes = self.materialize_agg_val(val, src_ty)?;
                                let d_lanes = self.ssa_agg_vregs[dst].clone();
                                if dlw > slw {
                                    // Pack `ratio` narrow source lanes into each wide destination lane.
                                    let ratio = (dlw / slw) as usize;
                                    for (di, &dl) in d_lanes.iter().enumerate() {
                                        let mut acc = self.emit_const(0)?;
                                        for k in 0..ratio {
                                            let lv = v_lanes[di * ratio + k];
                                            let raw_bits = if **se == LlvmType::Float {
                                                let f32b = self.alloc_reg()?;
                                                self.emit_f64_bits_to_f32_bits(f32b, lv)?;
                                                f32b
                                            } else {
                                                self.zext_width(lv, slw)?
                                            };
                                            let shifted = if k == 0 {
                                                raw_bits
                                            } else {
                                                let sh = self.emit_const((k as u32 * slw) as i64)?;
                                                let s = self.alloc_reg()?;
                                                self.emit(IrOp::Shl, s, raw_bits, sh, 0);
                                                s
                                            };
                                            let next = self.alloc_reg()?;
                                            self.emit(IrOp::BitOr, next, acc, shifted, 0);
                                            acc = next;
                                        }
                                        if **de == LlvmType::Float {
                                            self.emit_f32_bits_to_f64_bits(dl, acc)?;
                                        } else {
                                            self.emit(IrOp::Copy, dl, acc, 0, 0);
                                        }
                                    }
                                    return Ok(());
                                } else {
                                    // Unpack each wide source lane into `ratio` narrow destination lanes.
                                    let ratio = (slw / dlw) as usize;
                                    for (si, &sv) in v_lanes.iter().enumerate() {
                                        let src_bits = if **se == LlvmType::Float {
                                            let f32b = self.alloc_reg()?;
                                            self.emit_f64_bits_to_f32_bits(f32b, sv)?;
                                            f32b
                                        } else {
                                            sv
                                        };
                                        for k in 0..ratio {
                                            let dl = d_lanes[si * ratio + k];
                                            let shifted = if k == 0 {
                                                src_bits
                                            } else {
                                                let sh = self.emit_const((k as u32 * dlw) as i64)?;
                                                let s = self.alloc_reg()?;
                                                self.emit_lshr(s, src_bits, sh, 64)?;
                                                s
                                            };
                                            let bits = self.zext_width(shifted, dlw)?;
                                            if **de == LlvmType::Float {
                                                self.emit_f32_bits_to_f64_bits(dl, bits)?;
                                            } else {
                                                self.emit(IrOp::Copy, dl, bits, 0, 0);
                                            }
                                        }
                                    }
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
                Err(format!("unsupported cast `{src_ty:?}` -> `{dst_ty:?}`"))
            }
            ParsedInst::Freeze { dst, ty, val } => {
                if *ty == LlvmType::Ptr && self.sroa.ptr_map.contains_key(dst) {
                    return Ok(());
                }
                if ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    let v = self.materialize_val(val, ty)?;
                    self.emit(IrOp::Copy, d, v, 0, 0);
                    return Ok(());
                }
                if agg_lane_types(ty, self.structs).is_some() {
                    let d_lanes = self.ssa_agg_vregs[dst].clone();
                    let v_lanes = self.materialize_agg_val(val, ty)?;
                    for (&d, &v) in d_lanes.iter().zip(v_lanes.iter()) {
                        self.emit(IrOp::Copy, d, v, 0, 0);
                    }
                    return Ok(());
                }
                Err(format!("unsupported freeze type `{ty:?}`"))
            }
            ParsedInst::ExtractValue {
                dst,
                agg_ty,
                agg,
                indices,
            } => {
                let (lane_start, lane_cnt, sub_ty) =
                    resolve_agg_index_path(agg_ty, indices, self.structs)?;
                let src_lanes = self.materialize_agg_val(agg, agg_ty)?;
                if sub_ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    self.emit(IrOp::Copy, d, src_lanes[lane_start], 0, 0);
                } else {
                    let d_lanes = self.ssa_agg_vregs[dst].clone();
                    for i in 0..lane_cnt {
                        self.emit(IrOp::Copy, d_lanes[i], src_lanes[lane_start + i], 0, 0);
                    }
                }
                Ok(())
            }
            ParsedInst::InsertValue {
                dst,
                agg_ty,
                agg,
                elt_ty,
                elt,
                indices,
            } => {
                let (lane_start, lane_cnt, _) =
                    resolve_agg_index_path(agg_ty, indices, self.structs)?;
                let mut lanes = self.materialize_agg_val(agg, agg_ty)?;
                if elt_ty.is_scalar_value() {
                    let ev = self.materialize_val(elt, elt_ty)?;
                    lanes[lane_start] = ev;
                } else {
                    let evs = self.materialize_agg_val(elt, elt_ty)?;
                    for i in 0..lane_cnt {
                        lanes[lane_start + i] = evs[i];
                    }
                }
                let d_lanes = self.ssa_agg_vregs[dst].clone();
                for (&d, &s) in d_lanes.iter().zip(lanes.iter()) {
                    self.emit(IrOp::Copy, d, s, 0, 0);
                }
                Ok(())
            }
            ParsedInst::ExtractElement {
                dst,
                vec_ty,
                vec,
                idx_ty,
                idx,
            } => {
                let LlvmType::Vector(n, elem) = vec_ty else {
                    return Err(format!("extractelement on non-vector `{vec_ty:?}`"));
                };
                if *n > MAX_VEC_LANES as u64 || !elem.is_scalar_value() {
                    return Err(format!("unsupported extractelement type `{vec_ty:?}`"));
                }
                let d = self.ssa_vreg[dst];
                let v_lanes = self.materialize_agg_val(vec, vec_ty)?;
                if let Val::Int(k) = *idx {
                    if k >= 0 && (k as usize) < v_lanes.len() {
                        self.emit(IrOp::Copy, d, v_lanes[k as usize], 0, 0);
                        return Ok(());
                    }
                    let z = self.emit_const(0)?;
                    self.emit(IrOp::Copy, d, z, 0, 0);
                    return Ok(());
                }
                // Dynamic index for small vector (N <= 4): branchless select chain.
                let idx_w = idx_ty.int_width().unwrap_or(64);
                let idx_r = self.materialize_val(idx, idx_ty)?;
                let idx_z = self.zext_width(idx_r, idx_w)?;
                let mut cur = v_lanes[0];
                for (i, &lv) in v_lanes.iter().enumerate().skip(1) {
                    let ic = self.emit_const(i as i64)?;
                    let eq = self.alloc_reg()?;
                    self.emit(IrOp::CmpEq, eq, idx_z, ic, 0);
                    let next = self.alloc_reg()?;
                    self.emit_select_bits(next, eq, lv, cur)?;
                    cur = next;
                }
                self.emit(IrOp::Copy, d, cur, 0, 0);
                Ok(())
            }
            ParsedInst::InsertElement {
                dst,
                vec_ty,
                vec,
                elt_ty,
                elt,
                idx_ty,
                idx,
            } => {
                let LlvmType::Vector(n, elem) = vec_ty else {
                    return Err(format!("insertelement on non-vector `{vec_ty:?}`"));
                };
                if *n > MAX_VEC_LANES as u64 || !elem.is_scalar_value() {
                    return Err(format!("unsupported insertelement type `{vec_ty:?}`"));
                }
                let d_lanes = self.ssa_agg_vregs[dst].clone();
                let v_lanes = self.materialize_agg_val(vec, vec_ty)?;
                let ev = self.materialize_val(elt, elt_ty)?;
                if let Val::Int(k) = *idx {
                    for (i, (&dl, &vl)) in d_lanes.iter().zip(v_lanes.iter()).enumerate() {
                        let src = if i as i128 == k { ev } else { vl };
                        self.emit(IrOp::Copy, dl, src, 0, 0);
                    }
                    return Ok(());
                }
                let idx_w = idx_ty.int_width().unwrap_or(64);
                let idx_r = self.materialize_val(idx, idx_ty)?;
                let idx_z = self.zext_width(idx_r, idx_w)?;
                for (i, (&dl, &vl)) in d_lanes.iter().zip(v_lanes.iter()).enumerate() {
                    let ic = self.emit_const(i as i64)?;
                    let eq = self.alloc_reg()?;
                    self.emit(IrOp::CmpEq, eq, idx_z, ic, 0);
                    self.emit_select_bits(dl, eq, ev, vl)?;
                }
                Ok(())
            }
            ParsedInst::ShuffleVector {
                dst,
                vec_ty,
                v1,
                v2,
                mask_ty,
                mask,
            } => {
                let (LlvmType::Vector(n, elem), LlvmType::Vector(m, _)) = (vec_ty, mask_ty) else {
                    return Err(format!("unsupported shufflevector `{vec_ty:?}` / `{mask_ty:?}`"));
                };
                if *n > MAX_VEC_LANES as u64 || *m > MAX_VEC_LANES as u64 || !elem.is_scalar_value() {
                    return Err(format!("unsupported shufflevector `{vec_ty:?}` -> <{m} x ...>"));
                }
                let d_lanes = self.ssa_agg_vregs[dst].clone();
                let l1 = self.materialize_agg_val(v1, vec_ty)?;
                let l2 = self.materialize_agg_val(v2, vec_ty)?;
                let mask_indices: Vec<Option<usize>> = match mask {
                    Val::Int(0) => vec![Some(0); *m as usize],
                    Val::Undef => vec![None; *m as usize],
                    Val::Splat(_, inner) => match **inner {
                        Val::Int(k) if k >= 0 => vec![Some(k as usize); *m as usize],
                        _ => vec![None; *m as usize],
                    },
                    Val::Vector(elems) => elems
                        .iter()
                        .map(|(_, ev)| match *ev {
                            Val::Int(k) if k >= 0 => Some(k as usize),
                            _ => None,
                        })
                        .collect(),
                    _ => return Err(format!("unsupported shufflevector mask `{mask:?}`")),
                };
                if mask_indices.len() != d_lanes.len() {
                    return Err("shufflevector mask length mismatch".into());
                }
                let n_us = *n as usize;
                for (&dl, m_idx) in d_lanes.iter().zip(mask_indices.iter()) {
                    match m_idx {
                        Some(k) if *k < n_us => self.emit(IrOp::Copy, dl, l1[*k], 0, 0),
                        Some(k) if *k < 2 * n_us => self.emit(IrOp::Copy, dl, l2[*k - n_us], 0, 0),
                        _ => self.emit(IrOp::ConstI64, dl, 0, 0, 0),
                    }
                }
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
                // Vector GEP: `getelementptr T, ptr %base, ...` where one or more indices are `<N x iK>`
                if let Some(vec_n) = indices.iter().find_map(|(t, _)| match t {
                    LlvmType::Vector(n, _) => Some(*n),
                    _ => None,
                }) {
                    if vec_n == 0 || vec_n > MAX_VEC_LANES as u64 {
                        return Err(format!("unsupported vector GEP (> {MAX_VEC_LANES} lanes)"));
                    }
                    let base_r = self.materialize_val(base, &LlvmType::Ptr)?;
                    let mut cur_addrs = vec![base_r; vec_n as usize];
                    let (bsz, bal) = type_size_align(base_ty, self.structs, self.ptr_size, 0)?;
                    let base_stride = align_up(bsz, bal) as i64;

                    let apply_step = |em: &mut Self,
                                      addrs: &mut Vec<u16>,
                                      ity: &LlvmType,
                                      ival: &Val,
                                      stride: i64|
                     -> Result<(), String> {
                        if let LlvmType::Vector(n, idx_elem) = ity {
                            if *n != vec_n {
                                return Err("mismatched vector GEP lane count".into());
                            }
                            let iw = idx_elem.int_width().ok_or_else(|| {
                                format!("non-integer vector GEP index `{idx_elem:?}`")
                            })?;
                            let idx_lanes = em.materialize_agg_val(ival, ity)?;
                            for (a, &iv_raw) in addrs.iter_mut().zip(idx_lanes.iter()) {
                                let iv = em.sext_width(iv_raw, iw)?;
                                let scaled = if stride == 1 {
                                    iv
                                } else {
                                    let sc = em.emit_const(stride)?;
                                    let prod = em.alloc_reg()?;
                                    em.emit(IrOp::Mul, prod, iv, sc, 0);
                                    prod
                                };
                                let next = em.alloc_reg()?;
                                em.emit(IrOp::Add, next, *a, scaled, 0);
                                *a = next;
                            }
                        } else if !matches!(ival, Val::Int(0)) {
                            for a in addrs.iter_mut() {
                                *a = em.add_scaled_index(*a, ity, ival, stride)?;
                            }
                        }
                        Ok(())
                    };

                    apply_step(self, &mut cur_addrs, &indices[0].0, &indices[0].1, base_stride)?;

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
                                    self.ptr_size,
                                )?;
                                if foff != 0 {
                                    let c = self.emit_const(foff as i64)?;
                                    for a in &mut cur_addrs {
                                        let next = self.alloc_reg()?;
                                        self.emit(IrOp::Add, next, *a, c, 0);
                                        *a = next;
                                    }
                                }
                                cur_ty = fty;
                            }
                            LlvmType::Array(_, elem) => {
                                let (esz, eal) =
                                    type_size_align(&elem, self.structs, self.ptr_size, 0)?;
                                let stride = align_up(esz, eal) as i64;
                                apply_step(self, &mut cur_addrs, ity, ival, stride)?;
                                cur_ty = *elem;
                            }
                            other => {
                                return Err(format!(
                                    "unsupported vector GEP indexing into `{other:?}`"
                                ));
                            }
                        }
                    }

                    let d_lanes = self
                        .ssa_agg_vregs
                        .get(dst)
                        .cloned()
                        .ok_or_else(|| format!("missing vector vregs for GEP %{dst}"))?;
                    for (&dl, &a) in d_lanes.iter().zip(cur_addrs.iter()) {
                        self.emit(IrOp::Copy, dl, a, 0, 0);
                    }
                    return Ok(());
                }
                let d = self
                    .ssa_vreg
                    .get(dst)
                    .copied()
                    .ok_or_else(|| format!("missing scalar vreg for GEP %{dst}"))?;
                let mut cur_addr = self.materialize_val(base, &LlvmType::Ptr)?;
                if indices.is_empty() {
                    self.emit(IrOp::Copy, d, cur_addr, 0, 0);
                    return Ok(());
                }

                let (bsz, bal) = type_size_align(base_ty, self.structs, self.ptr_size, 0)?;
                let base_stride = align_up(bsz, bal) as i64;
                cur_addr =
                    self.add_scaled_index(cur_addr, &indices[0].0, &indices[0].1, base_stride)?;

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
                                self.ptr_size,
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
                            let (esz, eal) =
                                type_size_align(&elem, self.structs, self.ptr_size, 0)?;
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
                if ty.is_scalar_value() {
                    let d = self.ssa_vreg[dst];
                    if let Val::Local(p) = ptr {
                        if let Some(key) = self.sroa.ptr_map.get(p) {
                            let slot = self.sroa.slot_vregs[key];
                            self.emit(IrOp::Copy, d, slot, 0, 0);
                            return Ok(());
                        }
                    }
                    let addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                    return self.emit_scalar_load(d, addr, ty);
                }
                if let Ok(lane_offs) = agg_lane_byte_offsets(ty, self.structs, self.ptr_size) {
                    let d_lanes = self.ssa_agg_vregs[dst].clone();
                    if let Val::Local(p) = ptr {
                        if let Some((root, base_off)) = self.sroa.ptr_map.get(p).cloned() {
                            for (&dl, (loff, _)) in d_lanes.iter().zip(lane_offs.iter()) {
                                let slot = self.sroa.slot_vregs[&(root.clone(), base_off + *loff as i64)];
                                self.emit(IrOp::Copy, dl, slot, 0, 0);
                            }
                            return Ok(());
                        }
                    }
                    let base_addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                    // Fast packed 128-bit load for `<16 x i8>`: two 64-bit `Load64` + byte extract.
                    if matches!(ty, LlvmType::Vector(16, e) if **e == LlvmType::Int(8)) {
                        let c0 = self.emit_const(0)?;
                        let c1 = self.emit_const(1)?;
                        let c8 = self.emit_const(8)?;
                        let mff = self.emit_const(0xFF)?;
                        let w0 = self.alloc_reg()?;
                        self.emit(IrOp::Load64, w0, base_addr, c0, 0);
                        let w1 = self.alloc_reg()?;
                        self.emit(IrOp::Load64, w1, base_addr, c1, 0);
                        for (word_idx, word_reg) in [w0, w1].into_iter().enumerate() {
                            let mut cur = word_reg;
                            for b in 0..8usize {
                                self.emit(IrOp::BitAnd, d_lanes[word_idx * 8 + b], cur, mff, 0);
                                if b < 7 {
                                    let next = self.alloc_reg()?;
                                    self.emit(IrOp::Shr, next, cur, c8, 0);
                                    cur = next;
                                }
                            }
                        }
                        return Ok(());
                    }
                    for (&dl, (loff, lty)) in d_lanes.iter().zip(lane_offs.iter()) {
                        let addr = if *loff == 0 {
                            base_addr
                        } else {
                            let oc = self.emit_const(*loff as i64)?;
                            let p = self.alloc_reg()?;
                            self.emit(IrOp::Add, p, base_addr, oc, 0);
                            p
                        };
                        self.emit_scalar_load(dl, addr, lty)?;
                    }
                    return Ok(());
                }
                Err(format!("unsupported load type `{ty:?}`"))
            }
            ParsedInst::Store {
                ty,
                val,
                ptr,
                is_seq_cst,
            } => {
                if ty.is_scalar_value() {
                    let v = self.materialize_val(val, ty)?;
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
                            if *is_seq_cst {
                                self.emit(IrOp::Fence, 0, 0, 0, 0);
                            }
                            return Ok(());
                        }
                    }
                    let addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                    self.emit_scalar_store(v, addr, ty)?;
                    if *is_seq_cst {
                        self.emit(IrOp::Fence, 0, 0, 0, 0);
                    }
                    return Ok(());
                }
                if let Ok(lane_offs) = agg_lane_byte_offsets(ty, self.structs, self.ptr_size) {
                    let v_lanes = self.materialize_agg_val(val, ty)?;
                    if let Val::Local(p) = ptr {
                        if let Some((root, base_off)) = self.sroa.ptr_map.get(p).cloned() {
                            for (&vl, (loff, lty)) in v_lanes.iter().zip(lane_offs.iter()) {
                                let slot = self.sroa.slot_vregs[&(root.clone(), base_off + *loff as i64)];
                                let stored = if let LlvmType::Int(w) = lty {
                                    if *w < 64 {
                                        self.zext_width(vl, *w)?
                                    } else {
                                        vl
                                    }
                                } else {
                                    vl
                                };
                                self.emit(IrOp::Copy, slot, stored, 0, 0);
                            }
                            return Ok(());
                        }
                    }
                    let base_addr = self.materialize_val(ptr, &LlvmType::Ptr)?;
                    // Fast packed 128-bit store for `<16 x i8>`: pack 2x64-bit words + two `Store64`.
                    if matches!(ty, LlvmType::Vector(16, e) if **e == LlvmType::Int(8)) {
                        let c0 = self.emit_const(0)?;
                        let c1 = self.emit_const(1)?;
                        let c8 = self.emit_const(8)?;
                        let mff = self.emit_const(0xFF)?;
                        for (word_idx, idx_reg) in [c0, c1].into_iter().enumerate() {
                            let mut acc = self.alloc_reg()?;
                            self.emit(IrOp::BitAnd, acc, v_lanes[word_idx * 8 + 7], mff, 0);
                            for b in (0..7usize).rev() {
                                let sh = self.alloc_reg()?;
                                self.emit(IrOp::Shl, sh, acc, c8, 0);
                                let byte = self.alloc_reg()?;
                                self.emit(IrOp::BitAnd, byte, v_lanes[word_idx * 8 + b], mff, 0);
                                let next = self.alloc_reg()?;
                                self.emit(IrOp::BitOr, next, sh, byte, 0);
                                acc = next;
                            }
                            self.emit(IrOp::Store64, acc, base_addr, idx_reg, 0);
                        }
                        return Ok(());
                    }
                    for (&vl, (loff, lty)) in v_lanes.iter().zip(lane_offs.iter()) {
                        let addr = if *loff == 0 {
                            base_addr
                        } else {
                            let oc = self.emit_const(*loff as i64)?;
                            let p = self.alloc_reg()?;
                            self.emit(IrOp::Add, p, base_addr, oc, 0);
                            p
                        };
                        self.emit_scalar_store(vl, addr, lty)?;
                    }
                    return Ok(());
                }
                Err(format!("unsupported store type `{ty:?}`"))
            }
            ParsedInst::AtomicRmw {
                dst,
                op,
                ty,
                ptr,
                val,
            } => self.lower_atomicrmw(dst, *op, ty, ptr, val),
            ParsedInst::CmpXchg {
                dst,
                ty,
                ptr,
                cmp,
                new_val,
            } => self.lower_cmpxchg(dst, ty, ptr, cmp, new_val),
            ParsedInst::Fence { is_hw_seq_cst } => {
                if *is_hw_seq_cst {
                    self.emit(IrOp::Fence, 0, 0, 0, 0);
                }
                Ok(())
            }
            ParsedInst::Call {
                dst,
                ret_ty,
                callee,
                args,
                is_varargs,
            } => self.lower_call_or_invoke(dst.as_deref(), ret_ty, callee, args, *is_varargs),
            ParsedInst::Invoke { .. } => Ok(()),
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
                } else if let Some(sret_r) = self.sret_vreg {
                    // Win64 & SysV AMD64 ABI require `sret` functions to return the sret ptr in RAX.
                    self.emit(IrOp::Ret, 0, sret_r, 0, 0);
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

    /// Lower a direct (`Call` / `CallExtern`) or indirect (`CallIndirect`) call or `invoke`.
    fn lower_call_or_invoke(
        &mut self,
        dst: Option<&str>,
        ret_ty: &LlvmType,
        callee: &Callee,
        args: &[(LlvmType, Val)],
        is_varargs: bool,
    ) -> Result<(), String> {
        if let Callee::Direct(name) = callee {
            if is_ignorable_intrinsic(name) {
                return Ok(());
            }
            if name.starts_with("llvm.") {
                return self.lower_intrinsic(dst, ret_ty, name, args);
            }
            if !self.func_linkages.contains_key(name.as_str()) {
                if let Some(mapped_intr) = map_libm_to_llvm_intrinsic(name, ret_ty, args) {
                    if let Some(d_name) = dst {
                        return self.lower_intrinsic(Some(d_name), ret_ty, mapped_intr, args);
                    } else {
                        return Ok(());
                    }
                }
            }
        }
        if args.len() > MAX_PARAMS {
            return Err(format!(
                "call has {} args (max {MAX_PARAMS})",
                args.len()
            ));
        }
        if is_varargs && args.iter().any(|(aty, _)| aty.is_float_ty()) {
            return Err("vararg call with float arguments unsupported".into());
        }
        if *ret_ty != LlvmType::Void && !ret_ty.is_scalar_value() {
            return Err(format!("unsupported call return type `{ret_ty:?}`"));
        }
        let fn_ptr_reg = match callee {
            Callee::Direct(_) => None,
            Callee::Indirect(fp_val) => Some(self.materialize_val(fp_val, &LlvmType::Ptr)?),
        };
        let mut arg_regs = Vec::with_capacity(args.len());
        for (aty, aval) in args {
            if !aty.is_scalar_value() {
                return Err(format!("unsupported call arg type `{aty:?}`"));
            }
            arg_regs.push(self.materialize_val(aval, aty)?);
        }
        // Emit stack arguments (`idx >= 4` on Win64, `idx >= 6` on SysV) FIRST
        // by staging all arguments in descending index order (`n-1` down to `0`),
        // so stack-slot stores via `rax` never clobber already-staged register args.
        for (i, r) in arg_regs.into_iter().enumerate().rev() {
            self.emit(IrOp::Arg, 0, r, 0, i as i64);
        }
        let call_dst = match dst {
            Some(d) => self.ssa_vreg[d],
            None => self.alloc_reg()?,
        };
        match callee {
            Callee::Direct(name) => {
                let site_idx = self.insts.len();
                // Calls to WeakOdr (COMDAT / STB_WEAK) functions MUST emit CallExtern so the
                // native linker can redirect the call site if this TU's COMDAT copy is discarded.
                match self.func_linkages.get(name.as_str()).copied() {
                    Some(SymbolLinkage::External | SymbolLinkage::Internal) => {
                        self.emit(IrOp::Call, call_dst, 0, 0, 0);
                        self.call_sites.push((site_idx, name.clone()));
                    }
                    Some(SymbolLinkage::WeakOdr) | None => {
                        self.emit(IrOp::CallExtern, call_dst, 0, 0, 0);
                        self.extern_sym_refs.push((site_idx, name.clone()));
                    }
                }
            }
            Callee::Indirect(_) => {
                self.emit(IrOp::CallIndirect, call_dst, fn_ptr_reg.unwrap(), 0, 0);
            }
        }
        Ok(())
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

    fn emit_scalar_intrinsic(
        &mut self,
        d: u16,
        ret_ty: &LlvmType,
        arg0_ty: &LlvmType,
        callee: &str,
        args: &[u16],
    ) -> Result<(), String> {
        if (callee.starts_with("llvm.expect.")
            || callee.starts_with("llvm.expect.with.probability."))
            && !args.is_empty()
        {
            self.emit(IrOp::Copy, d, args[0], 0, 0);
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
            let (a, b) = (args[0], args[1]);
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

        if (callee.starts_with("llvm.uadd.sat.")
            || callee.starts_with("llvm.usub.sat.")
            || callee.starts_with("llvm.sadd.sat.")
            || callee.starts_with("llvm.ssub.sat."))
            && args.len() == 2
        {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            return self.emit_sat_op(d, callee, args[0], args[1], w);
        }

        if (callee.starts_with("llvm.scmp.") || callee.starts_with("llvm.ucmp.")) && args.len() == 2
        {
            let aw = arg0_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} arg type"))?;
            let rw = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} ret type"))?;
            let lt = self.alloc_reg()?;
            let gt = self.alloc_reg()?;
            if callee.starts_with("llvm.scmp.") {
                self.emit_scalar_icmp(lt, ICmpPred::Slt, aw, args[0], args[1])?;
                self.emit_scalar_icmp(gt, ICmpPred::Sgt, aw, args[0], args[1])?;
            } else {
                self.emit_scalar_icmp(lt, ICmpPred::Ult, aw, args[0], args[1])?;
                self.emit_scalar_icmp(gt, ICmpPred::Ugt, aw, args[0], args[1])?;
            }
            let diff = self.alloc_reg()?;
            self.emit(IrOp::Sub, diff, gt, lt, 0);
            let res = self.zext_width(diff, rw)?;
            self.emit(IrOp::Copy, d, res, 0, 0);
            return Ok(());
        }

        if callee.starts_with("llvm.abs.") && !args.is_empty() {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let sa = self.sext_width(args[0], w)?;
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
            let (a, b, c) = (args[0], args[1], args[2]);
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
                let a_m = self.zext_width(a, w)?;
                let hi = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi, a_m, s, 0);
                let lo = self.alloc_reg()?;
                self.emit_lshr(lo, b, inv_s, w)?;
                let comb = self.alloc_reg()?;
                self.emit(IrOp::BitOr, comb, hi, lo, 0);
                let comb_m = self.zext_width(comb, w)?;
                return self.emit_select_bits(d, s_zero, a_m, comb_m);
            } else {
                let b_m = self.zext_width(b, w)?;
                let lo = self.alloc_reg()?;
                self.emit_lshr(lo, b_m, s, w)?;
                let hi = self.alloc_reg()?;
                self.emit(IrOp::Shl, hi, a, inv_s, 0);
                let comb = self.alloc_reg()?;
                self.emit(IrOp::BitOr, comb, hi, lo, 0);
                let comb_m = self.zext_width(comb, w)?;
                return self.emit_select_bits(d, s_zero, b_m, comb_m);
            }
        }

        if callee.starts_with("llvm.bswap.") && args.len() == 1 {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            return self.emit_bswap(d, args[0], w);
        }

        if callee.starts_with("llvm.bitreverse.") && args.len() == 1 {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            return self.emit_bitreverse(d, args[0], w);
        }

        if callee.starts_with("llvm.ctpop.") && args.len() == 1 {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            return self.emit_ctpop(d, args[0], w);
        }

        if callee.starts_with("llvm.cttz.") && !args.is_empty() {
            let w = ret_ty
                .int_width()
                .ok_or_else(|| format!("unsupported {callee} type"))?;
            let zx = self.zext_width(args[0], w)?;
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
            let mut y = self.zext_width(args[0], w)?;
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

        if callee.starts_with("llvm.sqrt.") && args.len() == 1 && ret_ty.is_float_ty() {
            self.emit(IrOp::FSqrt64, d, args[0], 0, 0);
            return Ok(());
        }

        if (callee.starts_with("llvm.fmuladd.") || callee.starts_with("llvm.fma."))
            && args.len() == 3
            && ret_ty.is_float_ty()
        {
            let prod = self.alloc_reg()?;
            self.emit(IrOp::FMul64, prod, args[0], args[1], 0);
            self.emit(IrOp::FAdd64, d, prod, args[2], 0);
            return Ok(());
        }

        if callee.starts_with("llvm.fabs.") && args.len() == 1 && ret_ty.is_float_ty() {
            let mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
            self.emit(IrOp::BitAnd, d, args[0], mask, 0);
            return Ok(());
        }

        if callee.starts_with("llvm.copysign.") && args.len() == 2 && ret_ty.is_float_ty() {
            let mag_mask = self.emit_const(0x7FFF_FFFF_FFFF_FFFF)?;
            let sgn_mask = self.emit_const(i64::MIN)?;
            let a = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, a, args[0], mag_mask, 0);
            let b = self.alloc_reg()?;
            self.emit(IrOp::BitAnd, b, args[1], sgn_mask, 0);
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
            let lt = self.alloc_reg()?;
            if callee.starts_with("llvm.min") {
                self.emit(IrOp::FCmpLt64, lt, args[0], args[1], 0);
            } else {
                self.emit(IrOp::FCmpLt64, lt, args[1], args[0], 0);
            }
            let cmp_sel = self.alloc_reg()?;
            self.emit_select_bits(cmp_sel, lt, args[0], args[1])?;
            let nb = self.emit_f64_is_nan(args[1])?;
            if callee.starts_with("llvm.minnum.") || callee.starts_with("llvm.maxnum.") {
                return self.emit_select_bits(d, nb, args[0], cmp_sel);
            } else {
                let na = self.emit_f64_is_nan(args[0])?;
                let t1 = self.alloc_reg()?;
                self.emit_select_bits(t1, nb, args[1], cmp_sel)?;
                return self.emit_select_bits(d, na, args[0], t1);
            }
        }

        if callee.starts_with("llvm.fmod.") && args.len() == 2 && ret_ty.is_float_ty() {
            return self.emit_scalar_binop(d, BinOpKind::FRem, ret_ty, args[0], args[1], None);
        }

        if callee.starts_with("llvm.ldexp.") && args.len() == 2 && ret_ty.is_float_ty() {
            let k_sext = self.sext_width(args[1], 32)?;
            return self.emit_f64_ldexp(d, args[0], k_sext);
        }

        if callee.starts_with("llvm.log2.") && args.len() == 1 && ret_ty.is_float_ty() {
            return self.emit_f64_log_family(d, args[0], 1);
        }
        if callee.starts_with("llvm.log10.") && args.len() == 1 && ret_ty.is_float_ty() {
            return self.emit_f64_log_family(d, args[0], 2);
        }
        if callee.starts_with("llvm.log.") && args.len() == 1 && ret_ty.is_float_ty() {
            return self.emit_f64_log_family(d, args[0], 0);
        }

        if callee.starts_with("llvm.exp2.") && args.len() == 1 && ret_ty.is_float_ty() {
            return self.emit_f64_exp_family(d, args[0], true);
        }
        if callee.starts_with("llvm.exp.") && args.len() == 1 && ret_ty.is_float_ty() {
            return self.emit_f64_exp_family(d, args[0], false);
        }

        if (callee == "llvm.x86.sse2.pmulhu.w" || callee == "llvm.x86.sse2.pmulh.w")
            && args.len() == 2
        {
            let (a, b) = if callee == "llvm.x86.sse2.pmulhu.w" {
                (self.zext_width(args[0], 16)?, self.zext_width(args[1], 16)?)
            } else {
                (self.sext_width(args[0], 16)?, self.sext_width(args[1], 16)?)
            };
            let prod = self.alloc_reg()?;
            self.emit(IrOp::Mul, prod, a, b, 0);
            let c16 = self.emit_const(16)?;
            let hi = self.alloc_reg()?;
            self.emit(IrOp::Shr, hi, prod, c16, 0);
            let res = self.zext_width(hi, 16)?;
            self.emit(IrOp::Copy, d, res, 0, 0);
            return Ok(());
        }

        if args.len() == 1 && ret_ty.is_float_ty() {
            let mode = if callee.starts_with("llvm.trunc.") {
                Some(RoundMode::Trunc)
            } else if callee.starts_with("llvm.floor.") {
                Some(RoundMode::Floor)
            } else if callee.starts_with("llvm.ceil.") {
                Some(RoundMode::Ceil)
            } else if callee.starts_with("llvm.round.")
                || callee.starts_with("llvm.rint.")
                || callee.starts_with("llvm.nearbyint.")
                || callee.starts_with("llvm.roundeven.")
            {
                Some(RoundMode::Round)
            } else {
                None
            };
            if let Some(m) = mode {
                return self.emit_f64_round_op(d, args[0], m);
            }
        }

        Err(format!("unsupported LLVM intrinsic @{callee}"))
    }

    fn lower_intrinsic(
        &mut self,
        dst: Option<&str>,
        ret_ty: &LlvmType,
        callee: &str,
        args: &[(LlvmType, Val)],
    ) -> Result<(), String> {
        // Handle void memory intrinsics FIRST (before checking `dst`)!
        if is_memset_intrinsic(callee) {
            return self.emit_memset(args);
        }
        if is_memcpy_intrinsic(callee) {
            return self.emit_memcpy_or_memmove(false, args);
        }
        if is_memmove_intrinsic(callee) {
            return self.emit_memcpy_or_memmove(true, args);
        }

        let Some(dst_name) = dst else {
            return Err(format!("unsupported LLVM intrinsic @{callee}"));
        };

        // Overflow-checked arithmetic returning `{iN, i1}`.
        let ov_op = if callee.starts_with("llvm.uadd.with.overflow.") {
            Some(OverflowOp::UAdd)
        } else if callee.starts_with("llvm.usub.with.overflow.") {
            Some(OverflowOp::USub)
        } else if callee.starts_with("llvm.sadd.with.overflow.") {
            Some(OverflowOp::SAdd)
        } else if callee.starts_with("llvm.ssub.with.overflow.") {
            Some(OverflowOp::SSub)
        } else if callee.starts_with("llvm.umul.with.overflow.") {
            Some(OverflowOp::UMul)
        } else if callee.starts_with("llvm.smul.with.overflow.") {
            Some(OverflowOp::SMul)
        } else {
            None
        };
        if let Some(op) = ov_op {
            if args.len() == 2 && args[0].0.is_scalar_value() {
                let w = args[0]
                    .0
                    .int_width()
                    .ok_or_else(|| format!("unsupported {callee} type"))?;
                let a = self.materialize_val(&args[0].1, &args[0].0)?;
                let b = self.materialize_val(&args[1].1, &args[1].0)?;
                let d_lanes = self
                    .ssa_agg_vregs
                    .get(dst_name)
                    .cloned()
                    .ok_or_else(|| format!("missing aggregate vregs for `%{dst_name}`"))?;
                if d_lanes.len() != 2 {
                    return Err(format!("unexpected overflow return lanes for @{callee}"));
                }
                return self.emit_overflow_op(op, d_lanes[0], d_lanes[1], a, b, w);
            }
        }

        // Vector reduction intrinsics (`llvm.vector.reduce.{add,mul,and,or,xor,smin,smax,umin,umax,fadd,fmin,fmax}`).
        if let Some(rest) = callee.strip_prefix("llvm.vector.reduce.") {
            if let Some(vec_arg) = args.last() {
                if let LlvmType::Vector(n, elem) = &vec_arg.0 {
                    if *n <= MAX_VEC_LANES as u64 && elem.is_scalar_value() && ret_ty.is_scalar_value() {
                        let d = self.ssa_vreg[dst_name];
                        let lanes = self.materialize_agg_val(&vec_arg.1, &vec_arg.0)?;
                        let mut acc = if rest.starts_with("fadd.") && args.len() == 2 {
                            self.materialize_val(&args[0].1, &args[0].0)?
                        } else {
                            lanes[0]
                        };
                        let start_idx = if rest.starts_with("fadd.") && args.len() == 2 {
                            0
                        } else {
                            1
                        };
                        for &lv in &lanes[start_idx..] {
                            let next = self.alloc_reg()?;
                            if rest.starts_with("add.") {
                                self.emit(IrOp::Add, next, acc, lv, 0);
                            } else if rest.starts_with("mul.") {
                                self.emit(IrOp::Mul, next, acc, lv, 0);
                            } else if rest.starts_with("and.") {
                                self.emit(IrOp::BitAnd, next, acc, lv, 0);
                            } else if rest.starts_with("or.") {
                                self.emit(IrOp::BitOr, next, acc, lv, 0);
                            } else if rest.starts_with("xor.") {
                                self.emit(IrOp::BitXor, next, acc, lv, 0);
                            } else if rest.starts_with("fadd.") {
                                self.emit(IrOp::FAdd64, next, acc, lv, 0);
                            } else if rest.starts_with("smin.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.smin.", &[acc, lv])?;
                            } else if rest.starts_with("smax.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.smax.", &[acc, lv])?;
                            } else if rest.starts_with("umin.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.umin.", &[acc, lv])?;
                            } else if rest.starts_with("umax.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.umax.", &[acc, lv])?;
                            } else if rest.starts_with("fmin.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.minnum.", &[acc, lv])?;
                            } else if rest.starts_with("fmax.") {
                                self.emit_scalar_intrinsic(next, elem, elem, "llvm.maxnum.", &[acc, lv])?;
                            } else {
                                return Err(format!("unsupported LLVM intrinsic @{callee}"));
                            }
                            acc = next;
                        }
                        self.emit(IrOp::Copy, d, acc, 0, 0);
                        return Ok(());
                    }
                }
            }
        }

        // Elementwise small-vector intrinsics (`<N x T>` where `N <= MAX_VEC_LANES`).
        if let LlvmType::Vector(n, ret_elem) = ret_ty {
            if *n <= MAX_VEC_LANES as u64 && ret_elem.is_scalar_value() {
                let d_lanes = self.ssa_agg_vregs[dst_name].clone();
                let mut arg_lanes: Vec<Vec<u16>> = Vec::with_capacity(args.len());
                for (aty, aval) in args {
                    if let LlvmType::Vector(an, _) = aty {
                        if *an == *n {
                            arg_lanes.push(self.materialize_agg_val(aval, aty)?);
                        } else {
                            return Err(format!("unsupported vector intrinsic arg `{aty:?}` in @{callee}"));
                        }
                    } else if aty.is_scalar_value() {
                        let s = self.materialize_val(aval, aty)?;
                        arg_lanes.push(vec![s; *n as usize]);
                    } else {
                        return Err(format!("unsupported intrinsic arg `{aty:?}` in @{callee}"));
                    }
                }
                let arg0_elem = match args.first() {
                    Some((LlvmType::Vector(_, e), _)) => e.as_ref(),
                    Some((t, _)) => t,
                    None => ret_elem.as_ref(),
                };
                for i in 0..d_lanes.len() {
                    let lane_args: Vec<u16> = arg_lanes.iter().map(|v| v[i]).collect();
                    self.emit_scalar_intrinsic(d_lanes[i], ret_elem, arg0_elem, callee, &lane_args)?;
                }
                return Ok(());
            }
        }

        // 128-bit integer intrinsics (`bswap.i128`, `ctpop.i128`, `ctlz.i128`, `cttz.i128`).
        if *ret_ty == LlvmType::Int(128) {
            let d_lanes = self
                .ssa_agg_vregs
                .get(dst_name)
                .cloned()
                .ok_or_else(|| format!("missing i128 vregs for `%{dst_name}`"))?;
            if callee == "llvm.bswap.i128" && args.len() == 1 {
                let v = self.materialize_agg_val(&args[0].1, &args[0].0)?;
                self.emit_bswap(d_lanes[0], v[1], 64)?;
                self.emit_bswap(d_lanes[1], v[0], 64)?;
                return Ok(());
            }
            if callee == "llvm.ctpop.i128" && args.len() == 1 {
                let v = self.materialize_agg_val(&args[0].1, &args[0].0)?;
                let p0 = self.alloc_reg()?;
                self.emit_ctpop(p0, v[0], 64)?;
                let p1 = self.alloc_reg()?;
                self.emit_ctpop(p1, v[1], 64)?;
                self.emit(IrOp::Add, d_lanes[0], p0, p1, 0);
                self.emit(IrOp::ConstI64, d_lanes[1], 0, 0, 0);
                return Ok(());
            }
            if callee == "llvm.ctlz.i128" && !args.is_empty() {
                let v = self.materialize_agg_val(&args[0].1, &args[0].0)?;
                let lz_hi = self.alloc_reg()?;
                self.emit_scalar_intrinsic(
                    lz_hi,
                    &LlvmType::Int(64),
                    &LlvmType::Int(64),
                    "llvm.ctlz.i64",
                    &[v[1]],
                )?;
                let lz_lo = self.alloc_reg()?;
                self.emit_scalar_intrinsic(
                    lz_lo,
                    &LlvmType::Int(64),
                    &LlvmType::Int(64),
                    "llvm.ctlz.i64",
                    &[v[0]],
                )?;
                let c64 = self.emit_const(64)?;
                let lz_lo_plus = self.alloc_reg()?;
                self.emit(IrOp::Add, lz_lo_plus, lz_lo, c64, 0);
                let zero = self.emit_const(0)?;
                let hi_is0 = self.alloc_reg()?;
                self.emit(IrOp::CmpEq, hi_is0, v[1], zero, 0);
                self.emit_select_bits(d_lanes[0], hi_is0, lz_lo_plus, lz_hi)?;
                self.emit(IrOp::ConstI64, d_lanes[1], 0, 0, 0);
                return Ok(());
            }
            if callee == "llvm.cttz.i128" && !args.is_empty() {
                let v = self.materialize_agg_val(&args[0].1, &args[0].0)?;
                let tz_lo = self.alloc_reg()?;
                self.emit_scalar_intrinsic(
                    tz_lo,
                    &LlvmType::Int(64),
                    &LlvmType::Int(64),
                    "llvm.cttz.i64",
                    &[v[0]],
                )?;
                let tz_hi = self.alloc_reg()?;
                self.emit_scalar_intrinsic(
                    tz_hi,
                    &LlvmType::Int(64),
                    &LlvmType::Int(64),
                    "llvm.cttz.i64",
                    &[v[1]],
                )?;
                let c64 = self.emit_const(64)?;
                let tz_hi_plus = self.alloc_reg()?;
                self.emit(IrOp::Add, tz_hi_plus, tz_hi, c64, 0);
                let zero = self.emit_const(0)?;
                let lo_is0 = self.alloc_reg()?;
                self.emit(IrOp::CmpEq, lo_is0, v[0], zero, 0);
                self.emit_select_bits(d_lanes[0], lo_is0, tz_hi_plus, tz_lo)?;
                self.emit(IrOp::ConstI64, d_lanes[1], 0, 0, 0);
                return Ok(());
            }
        }

        // Standard scalar intrinsic.
        if !ret_ty.is_scalar_value() {
            return Err(format!("unsupported LLVM intrinsic @{callee}"));
        }
        let d = self.ssa_vreg[dst_name];
        let mut scalar_args = Vec::with_capacity(args.len());
        for (aty, aval) in args {
            if !aty.is_scalar_value() {
                return Err(format!("unsupported LLVM intrinsic @{callee}"));
            }
            scalar_args.push(self.materialize_val(aval, aty)?);
        }
        let arg0_ty = args.first().map(|(t, _)| t).unwrap_or(ret_ty);
        self.emit_scalar_intrinsic(d, ret_ty, arg0_ty, callee, &scalar_args)
    }
}

fn lower_single_function(
    orig: &ParsedFunc,
    structs: &HashMap<String, LlvmType>,
    ptr_size: u64,
    all_funcs: &HashMap<String, ParsedFunc>,
    func_linkages: &HashMap<String, SymbolLinkage>,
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

    // Clone and run LLVM-level pre-passes:
    // 1. `-O0` ptr-alloca propagation + alloca-escaping inlining.
    // 2. CFG simplification & jump-threading (folds empty trampolines / linear chains / dead blocks).
    let mut func = orig.clone();
    inline_alloca_escaping_calls(&mut func, all_funcs);
    simplify_cfg(&mut func);

    // Quick scan for parse-time unsupported instructions before doing heavier work.
    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Unsupported(reason) = inst {
                return Err(reason.clone());
            }
        }
    }

    // Pre-assign vregs: params first, then SROA slots, then all non-alloca SSA defs (scalar & agg).
    let mut next_reg: u16 = 0;
    let mut ssa_vreg: HashMap<String, u16> = HashMap::new();
    let mut ssa_agg_vregs: HashMap<String, Vec<u16>> = HashMap::new();

    for (_, pname) in &func.params {
        let r = next_reg;
        next_reg = next_reg
            .checked_add(1)
            .ok_or_else(|| "vreg overflow".to_string())?;
        ssa_vreg.insert(pname.clone(), r);
    }

    let sroa = analyze_sroa(&func, structs, ptr_size, &mut next_reg)?;

    for b in &func.blocks {
        for inst in &b.insts {
            if let Some((dst, ty)) = inst.dst_and_type(structs) {
                if sroa.ptr_map.contains_key(dst) {
                    continue;
                }
                if ty.is_scalar_value() {
                    if !ssa_vreg.contains_key(dst) {
                        let r = next_reg;
                        next_reg = next_reg
                            .checked_add(1)
                            .ok_or_else(|| "vreg overflow".to_string())?;
                        ssa_vreg.insert(dst.to_string(), r);
                    }
                } else if let Some(lanes) = agg_lane_types(&ty, structs) {
                    if !ssa_agg_vregs.contains_key(dst) {
                        let mut regs = Vec::with_capacity(lanes.len());
                        for _ in 0..lanes.len() {
                            let r = next_reg;
                            next_reg = next_reg
                                .checked_add(1)
                                .ok_or_else(|| "vreg overflow".to_string())?;
                            regs.push(r);
                        }
                        ssa_agg_vregs.insert(dst.to_string(), regs);
                    }
                }
            }
        }
    }

    // Collect PHI nodes per `(pred_block_label, target_block_label)`.
    // Also record which blocks use each PHI dst so we know when a critical edge must be split.
    let mut edge_phis: HashMap<(String, String), Vec<PhiCopyEntry>> = HashMap::new();
    let mut phi_dst_owner_block: HashMap<String, String> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let ParsedInst::Phi { dst, ty, incoming } = inst {
                phi_dst_owner_block.insert(dst.clone(), b.label.clone());
                if ty.is_scalar_value() {
                    let d_reg = ssa_vreg[dst];
                    for (val, pred) in incoming {
                        let entries = edge_phis
                            .entry((pred.clone(), b.label.clone()))
                            .or_default();
                        if !entries.iter().any(|e| e.dst_regs() == [d_reg]) {
                            entries.push(PhiCopyEntry::Scalar(d_reg, val.clone(), ty.clone()));
                        }
                    }
                } else if agg_lane_types(ty, structs).is_some() {
                    let d_lanes = ssa_agg_vregs[dst].clone();
                    for (val, pred) in incoming {
                        let entries = edge_phis
                            .entry((pred.clone(), b.label.clone()))
                            .or_default();
                        if !entries.iter().any(|e| e.dst_regs() == d_lanes.as_slice()) {
                            entries.push(PhiCopyEntry::Agg(
                                d_lanes.clone(),
                                val.clone(),
                                ty.clone(),
                            ));
                        }
                    }
                } else {
                    return Err(format!("unsupported phi type `{ty:?}`"));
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
    let mut phi_vreg_used_outside: HashSet<u16> = HashSet::new();
    for n in &phi_used_outside {
        if let Some(&r) = ssa_vreg.get(n) {
            phi_vreg_used_outside.insert(r);
        }
        if let Some(rs) = ssa_agg_vregs.get(n) {
            phi_vreg_used_outside.extend(rs.iter().copied());
        }
    }

    // Determine which blocks need labels (any block jumped to by a non-fallthrough branch/switch).
    let mut targeted_blocks: HashSet<String> = HashSet::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let next_lbl = func.blocks.get(bi + 1).map(|nb| nb.label.as_str());
        if let Some(term) = b.insts.last() {
            match term {
                ParsedInst::BrUncond { target }
                | ParsedInst::Invoke {
                    normal_target: target,
                    ..
                } => {
                    if Some(target.as_str()) != next_lbl {
                        targeted_blocks.insert(target.clone());
                    }
                }
                ParsedInst::BrCond {
                    true_target,
                    false_target,
                    ..
                } => {
                    if Some(true_target.as_str()) == next_lbl {
                        targeted_blocks.insert(false_target.clone());
                    } else if Some(false_target.as_str()) == next_lbl {
                        targeted_blocks.insert(true_target.clone());
                    } else {
                        targeted_blocks.insert(false_target.clone());
                        targeted_blocks.insert(true_target.clone());
                    }
                }
                ParsedInst::Switch {
                    default_target,
                    cases,
                    ..
                } => {
                    if Some(default_target.as_str()) != next_lbl {
                        targeted_blocks.insert(default_target.clone());
                    }
                    for (_, t) in cases {
                        targeted_blocks.insert(t.clone());
                    }
                }
                _ => {}
            }
        }
    }

    let sret_vreg = func
        .sret_param_idx
        .and_then(|idx| func.params.get(idx))
        .and_then(|(_, pname)| ssa_vreg.get(pname).copied());

    let mut em = FnEmitter {
        structs,
        ptr_size,
        func_linkages,
        insts: Vec::with_capacity(func.blocks.iter().map(|b| b.insts.len() * 2).sum()),
        call_sites: Vec::new(),
        extern_sym_refs: Vec::new(),
        next_reg,
        ssa_vreg,
        ssa_agg_vregs,
        sret_vreg,
        sroa,
        label_ids: HashMap::new(),
        next_label: 0,
        branch_count: 0,
        mem_loop_counter: 0,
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

    // Materialize local stack-frame addresses for escaping static allocas via `IrOp::StackAddr`.
    let stack_slots: Vec<(u16, u16, i64)> = em
        .sroa
        .stack_allocas
        .iter()
        .map(|s| (em.ssa_vreg[&s.name], s.size, s.offset as i64))
        .collect();
    for (r, sz, off) in stack_slots {
        em.emit(IrOp::StackAddr, r, sz, 0, off);
    }

    // Pending critical-edge trampolines: `(trampoline_label, real_target_label, phi_copies)`.
    let mut trampolines: Vec<(String, String, Vec<PhiCopyEntry>)> = Vec::new();
    let mut tramp_counter = 0usize;

    let mut make_trampoline = |pred: &str,
                               target: &str,
                               copies: Vec<PhiCopyEntry>,
                               tramps: &mut Vec<(String, String, Vec<PhiCopyEntry>)>|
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

                    let true_falls_through = Some(true_target.as_str()) == next_lbl;
                    let false_falls_through =
                        !true_falls_through && Some(false_target.as_str()) == next_lbl;

                    if true_falls_through {
                        // Branch to `false_target` when cond == 0, then emit `t_copies` inline
                        // on the fallthrough path into `true_target` (zero trampoline for true edge!).
                        let f_needs_tramp = f_copies.is_some_and(|fc| {
                            let conflicts_t = t_copies.is_some_and(|tc| {
                                fc.iter().any(|fe| {
                                    fe.dst_regs().iter().any(|fd| {
                                        tc.iter().any(|te| te.dst_regs().contains(fd))
                                    })
                                })
                            });
                            conflicts_t
                                || fc.iter().any(|fe| {
                                    fe.dst_regs().iter().any(|d| {
                                        *d == cond_reg || phi_vreg_used_outside.contains(d)
                                    })
                                })
                        });
                        let eff_false = if f_needs_tramp {
                            targeted_blocks.insert(false_target.clone());
                            make_trampoline(
                                &block.label,
                                false_target,
                                f_copies.unwrap().clone(),
                                &mut trampolines,
                            )
                        } else {
                            if let Some(fc) = f_copies {
                                em.emit_parallel_phi_copies(fc)?;
                            }
                            false_target.clone()
                        };
                        em.emit_br_if_zero(cond_reg, &eff_false)?;
                        if let Some(tc) = t_copies {
                            em.emit_parallel_phi_copies(tc)?;
                        }
                    } else if false_falls_through {
                        // Invert condition so `BrIfZero(not_cond, eff_true)` jumps when cond != 0,
                        // and falls through directly into `false_target` (saves 1 Jmp + 1 label!).
                        let c1 = em.zext_width(cond_reg, 1)?;
                        let one = em.emit_const(1)?;
                        let not_cond = em.alloc_reg()?;
                        em.emit(IrOp::BitXor, not_cond, c1, one, 0);

                        let t_needs_tramp = t_copies.is_some_and(|tc| {
                            let conflicts_f = f_copies.is_some_and(|fc| {
                                tc.iter().any(|te| {
                                    te.dst_regs().iter().any(|td| {
                                        fc.iter().any(|fe| fe.dst_regs().contains(td))
                                    })
                                })
                            });
                            conflicts_f
                                || tc.iter().any(|te| {
                                    te.dst_regs().iter().any(|d| {
                                        *d == not_cond
                                            || *d == cond_reg
                                            || phi_vreg_used_outside.contains(d)
                                    })
                                })
                        });
                        let eff_true = if t_needs_tramp {
                            targeted_blocks.insert(true_target.clone());
                            make_trampoline(
                                &block.label,
                                true_target,
                                t_copies.unwrap().clone(),
                                &mut trampolines,
                            )
                        } else {
                            if let Some(tc) = t_copies {
                                em.emit_parallel_phi_copies(tc)?;
                            }
                            true_target.clone()
                        };
                        em.emit_br_if_zero(not_cond, &eff_true)?;
                        if let Some(fc) = f_copies {
                            em.emit_parallel_phi_copies(fc)?;
                        }
                    } else {
                        // Neither target is next_lbl: standard `BrIfZero(cond, eff_false); Jmp(eff_true)`.
                        let conflict_between_edges = match (t_copies, f_copies) {
                            (Some(tc), Some(fc)) => tc.iter().any(|te| {
                                te.dst_regs()
                                    .iter()
                                    .any(|td| fc.iter().any(|fe| fe.dst_regs().contains(td)))
                            }),
                            _ => false,
                        };
                        let f_needs_tramp = f_copies.is_some_and(|fc| {
                            conflict_between_edges
                                || fc.iter().any(|fe| {
                                    fe.dst_regs().iter().any(|d| {
                                        *d == cond_reg || phi_vreg_used_outside.contains(d)
                                    })
                                })
                        });
                        let eff_false = if f_needs_tramp {
                            targeted_blocks.insert(false_target.clone());
                            make_trampoline(
                                &block.label,
                                false_target,
                                f_copies.unwrap().clone(),
                                &mut trampolines,
                            )
                        } else {
                            if let Some(fc) = f_copies {
                                em.emit_parallel_phi_copies(fc)?;
                            }
                            false_target.clone()
                        };
                        em.emit_br_if_zero(cond_reg, &eff_false)?;
                        // After `BrIfZero`, we are exclusively on the true edge: emit `t_copies`
                        // inline before `Jmp(true_target)` with ZERO trampoline needed!
                        if let Some(tc) = t_copies {
                            em.emit_parallel_phi_copies(tc)?;
                        }
                        em.emit_jmp(true_target)?;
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
                ParsedInst::Invoke {
                    dst,
                    ret_ty,
                    callee,
                    args,
                    is_varargs,
                    normal_target,
                    ..
                } => {
                    // Lower C++ `invoke` along the normal execution path (`-fno-exceptions`-equivalent
                    // ABI on offloaded code), then emit edge PHI copies and branch to `%normal`.
                    em.lower_call_or_invoke(
                        dst.as_deref(),
                        ret_ty,
                        callee,
                        args,
                        *is_varargs,
                    )?;
                    if let Some(copies) =
                        edge_phis.get(&(block.label.clone(), normal_target.clone()))
                    {
                        em.emit_parallel_phi_copies(copies)?;
                    }
                    if Some(normal_target.as_str()) != next_lbl {
                        em.emit_jmp(normal_target)?;
                    }
                }
                ParsedInst::Ret { .. } | ParsedInst::Unreachable => {
                    em.lower_inst(term)?;
                }
                _ => {}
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
        linkage: func.linkage,
        param_count: func.params.len() as u32,
        reg_count: em.next_reg as u32,
        insts: em.insts,
        call_sites: em.call_sites,
        extern_sym_refs: em.extern_sym_refs,
    })
}

// ============================================================================
// 6. Unit & End-to-End Real clang++ 23.1.5 + JIT Execution Tests
// ============================================================================

#[cfg(test)]
#[allow(unused_variables)]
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
            .args([
                "-std=c++20",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                "-S",
                "-emit-llvm",
                opt_flag,
                "-x",
                "c++",
                "-",
                "-o",
                "-",
            ])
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

    #[test]
    fn clang_memcpy_memmove_memset_jit() {
        let cpp = r#"
#include <cstdint>
#include <cstring>

extern "C" void copy_small(uint8_t* dst, const uint8_t* src) {
    std::memcpy(dst, src, 19);
}

extern "C" void copy_large(uint8_t* dst, const uint8_t* src) {
    std::memcpy(dst, src, 100);
}

extern "C" void copy_var(uint8_t* dst, const uint8_t* src, uint64_t n) {
    std::memcpy(dst, src, n);
}

extern "C" void move_small(uint8_t* dst, const uint8_t* src) {
    std::memmove(dst, src, 21);
}

extern "C" void move_var(uint8_t* dst, const uint8_t* src, uint64_t n) {
    std::memmove(dst, src, n);
}

extern "C" void fill_small(uint8_t* dst, uint8_t v) {
    std::memset(dst, v, 21);
}

extern "C" void fill_large(uint8_t* dst, uint8_t v) {
    std::memset(dst, v, 100);
}

extern "C" void fill_var(uint8_t* dst, uint8_t v, uint64_t n) {
    std::memset(dst, v, n);
}
"#;
        for opt in ["-O1", "-O2"] {
            let Some(ll) = emit_ll_with_clang(cpp, opt) else {
                return;
            };
            let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse mem ops IR");
            assert_eq!(
                report.imported_fns, 8,
                "[{opt}] expected all 8 mem functions imported, report={report:?}"
            );
            optimize_ir_module(&mut module);
            let res = codegen_module_cpu(&module, TargetAbi::host_default())
                .unwrap_or_else(|e| panic!("[{opt}] codegen failed: {e}"));

            #[cfg(windows)]
            {
                let mut src = [0u8; 128];
                for (i, b) in src.iter_mut().enumerate() {
                    *b = ((i * 7 + 13) & 0xFF) as u8;
                }

                // Small constant memcpy (19B)
                let mut dst = [0xAAu8; 32];
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "copy_small",
                    &[dst.as_mut_ptr() as i64, src.as_ptr() as i64],
                )
                .unwrap();
                assert_eq!(&dst[..19], &src[..19], "[{opt}] copy_small body");
                assert_eq!(dst[19], 0xAA, "[{opt}] copy_small sentinel");

                // Large constant memcpy (100B word loop + 4B tail)
                let mut dst_l = [0xBBu8; 110];
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "copy_large",
                    &[dst_l.as_mut_ptr() as i64, src.as_ptr() as i64],
                )
                .unwrap();
                assert_eq!(&dst_l[..100], &src[..100], "[{opt}] copy_large body");
                assert_eq!(dst_l[100], 0xBB, "[{opt}] copy_large sentinel");

                // Variable memcpy
                let mut dst_v = [0xCCu8; 64];
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "copy_var",
                    &[dst_v.as_mut_ptr() as i64, src.as_ptr() as i64, 37],
                )
                .unwrap();
                assert_eq!(&dst_v[..37], &src[..37], "[{opt}] copy_var body");
                assert_eq!(dst_v[37], 0xCC, "[{opt}] copy_var sentinel");

                // Small overlapping memmove backward (dst > src)
                let mut ov1 = [0u8; 32];
                for i in 0..32 {
                    ov1[i] = i as u8;
                }
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "move_small",
                    &[unsafe { ov1.as_mut_ptr().add(5) } as i64, ov1.as_ptr() as i64],
                )
                .unwrap();
                let expected_ov1: Vec<u8> = (0u8..21).collect();
                assert_eq!(&ov1[5..26], &expected_ov1[..], "[{opt}] move_small overlap bwd");

                // Large overlapping memmove backward AND forward (dst > src and dst < src)
                let mut ov2: Vec<u8> = (0u8..120).collect();
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "move_var",
                    &[unsafe { ov2.as_mut_ptr().add(11) } as i64, ov2.as_ptr() as i64, 75],
                )
                .unwrap();
                let expected_bwd: Vec<u8> = (0u8..75).collect();
                assert_eq!(&ov2[11..86], &expected_bwd[..], "[{opt}] move_var overlap bwd");

                let mut ov3: Vec<u8> = (0u8..120).collect();
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "move_var",
                    &[ov3.as_mut_ptr() as i64, unsafe { ov3.as_ptr().add(9) } as i64, 75],
                )
                .unwrap();
                let expected_fwd: Vec<u8> = (9u8..84).collect();
                assert_eq!(&ov3[..75], &expected_fwd[..], "[{opt}] move_var overlap fwd");

                // Small, large, and variable memset
                let mut f1 = [0u8; 32];
                gpucxx_codegen::jit_exec_i64(&res, "fill_small", &[f1.as_mut_ptr() as i64, 0x5A])
                    .unwrap();
                assert!(f1[..21].iter().all(|&b| b == 0x5A), "[{opt}] fill_small");
                assert_eq!(f1[21], 0, "[{opt}] fill_small sentinel");

                let mut f2 = [0u8; 110];
                gpucxx_codegen::jit_exec_i64(&res, "fill_large", &[f2.as_mut_ptr() as i64, 0x3C])
                    .unwrap();
                assert!(f2[..100].iter().all(|&b| b == 0x3C), "[{opt}] fill_large");
                assert_eq!(f2[100], 0, "[{opt}] fill_large sentinel");

                let mut f3 = [0u8; 64];
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "fill_var",
                    &[f3.as_mut_ptr() as i64, 0x7E, 29],
                )
                .unwrap();
                assert!(f3[..29].iter().all(|&b| b == 0x7E), "[{opt}] fill_var");
                assert_eq!(f3[29], 0, "[{opt}] fill_var sentinel");
            }
        }
    }

    #[test]
    fn unit_aggregate_ssa_overflow_saturating_bitreverse_and_round() {
        let ll = r#"
define dso_local i64 @test_agg_pair(i64 %a, i64 %b, i64 %flag) {
entry:
  %p0 = insertvalue { i64, i64 } undef, i64 %a, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 %b, 1
  %q0 = insertvalue { i64, i64 } zeroinitializer, i64 %b, 0
  %q1 = insertvalue { i64, i64 } %q0, i64 %a, 1
  %c = icmp ne i64 %flag, 0
  %sel = select i1 %c, { i64, i64 } %p1, { i64, i64 } %q1
  %x = extractvalue { i64, i64 } %sel, 0
  %y = extractvalue { i64, i64 } %sel, 1
  %d = sub i64 %x, %y
  ret i64 %d
}

define dso_local i64 @test_sat_ops(i64 %mode, i64 %a, i64 %b) {
entry:
  switch i64 %mode, label %def [
    i64 0, label %c0
    i64 1, label %c1
    i64 2, label %c2
    i64 3, label %c3
    i64 4, label %c4
  ]
c0:
  %r0 = call i64 @llvm.uadd.sat.i64(i64 %a, i64 %b)
  ret i64 %r0
c1:
  %r1 = call i64 @llvm.usub.sat.i64(i64 %a, i64 %b)
  ret i64 %r1
c2:
  %r2 = call i64 @llvm.sadd.sat.i64(i64 %a, i64 %b)
  ret i64 %r2
c3:
  %r3 = call i64 @llvm.ssub.sat.i64(i64 %a, i64 %b)
  ret i64 %r3
c4:
  %a32 = trunc i64 %a to i32
  %b32 = trunc i64 %b to i32
  %r4 = call i32 @llvm.usub.sat.i32(i32 %a32, i32 %b32)
  %z4 = zext i32 %r4 to i64
  ret i64 %z4
def:
  ret i64 0
}

define dso_local i64 @test_overflow_ops(i64 %mode, i64 %a, i64 %b, ptr %out_val) {
entry:
  switch i64 %mode, label %def [
    i64 0, label %c0
    i64 1, label %c1
    i64 2, label %c2
    i64 3, label %c3
    i64 4, label %c4
    i64 5, label %c5
  ]
c0:
  %o0 = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  %v0 = extractvalue { i64, i1 } %o0, 0
  %f0 = extractvalue { i64, i1 } %o0, 1
  store i64 %v0, ptr %out_val
  %z0 = zext i1 %f0 to i64
  ret i64 %z0
c1:
  %o1 = call { i64, i1 } @llvm.usub.with.overflow.i64(i64 %a, i64 %b)
  %v1 = extractvalue { i64, i1 } %o1, 0
  %f1 = extractvalue { i64, i1 } %o1, 1
  store i64 %v1, ptr %out_val
  %z1 = zext i1 %f1 to i64
  ret i64 %z1
c2:
  %o2 = call { i64, i1 } @llvm.sadd.with.overflow.i64(i64 %a, i64 %b)
  %v2 = extractvalue { i64, i1 } %o2, 0
  %f2 = extractvalue { i64, i1 } %o2, 1
  store i64 %v2, ptr %out_val
  %z2 = zext i1 %f2 to i64
  ret i64 %z2
c3:
  %o3 = call { i64, i1 } @llvm.ssub.with.overflow.i64(i64 %a, i64 %b)
  %v3 = extractvalue { i64, i1 } %o3, 0
  %f3 = extractvalue { i64, i1 } %o3, 1
  store i64 %v3, ptr %out_val
  %z3 = zext i1 %f3 to i64
  ret i64 %z3
c4:
  %o4 = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %a, i64 %b)
  %v4 = extractvalue { i64, i1 } %o4, 0
  %f4 = extractvalue { i64, i1 } %o4, 1
  store i64 %v4, ptr %out_val
  %z4 = zext i1 %f4 to i64
  ret i64 %z4
c5:
  %o5 = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %a, i64 %b)
  %v5 = extractvalue { i64, i1 } %o5, 0
  %f5 = extractvalue { i64, i1 } %o5, 1
  store i64 %v5, ptr %out_val
  %z5 = zext i1 %f5 to i64
  ret i64 %z5
def:
  ret i64 -1
}

define dso_local i64 @test_bitrev_scmp_round_i128(i64 %x, ptr %p1, ptr %p2) {
entry:
  %r8 = trunc i64 %x to i8
  %br8 = call i8 @llvm.bitreverse.i8(i8 %r8)
  %br8_64 = zext i8 %br8 to i64
  %a128 = load i128, ptr %p1
  %b128 = load i128, ptr %p2
  %eq128 = icmp eq i128 %a128, %b128
  %eq64 = zext i1 %eq128 to i64
  %fd = sitofp i64 %x to double
  %half = fmul double %fd, f0x3FE0000000000000
  %fl = call double @llvm.floor.f64(double %half)
  %cl = call double @llvm.ceil.f64(double %half)
  %sumf = fadd double %fl, %cl
  %sumi = fptosi double %sumf to i64
  %s1 = shl i64 %eq64, 16
  %s2 = add i64 %br8_64, %s1
  %out = add i64 %s2, %sumi
  ret i64 %out
}

define dso_local void @reject_unknown_void_intrinsic() {
entry:
  call void @llvm.definitely.unsupported.void.intrinsic()
  ret void
}
"#;
        let (mut module, report) = parse_llvm_ir_with_report(ll).expect("parse Wave 3 unit IR");
        assert_eq!(report.total_fns, 5);
        assert_eq!(report.imported_fns, 4, "skips={:?}", report.skip_reasons);
        assert_eq!(report.skipped_fns, 1);
        assert_eq!(report.skip_reasons[0].0, "reject_unknown_void_intrinsic");

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen");

        #[cfg(windows)]
        {
            // test_agg_pair
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_agg_pair", &[50, 12, 1]).unwrap(), 38);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_agg_pair", &[50, 12, 0]).unwrap(), -38);

            // test_sat_ops
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[0, -2, 10]).unwrap(), -1);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[0, 10, 20]).unwrap(), 30);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[1, 5, 10]).unwrap(), 0);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[1, 10, 3]).unwrap(), 7);
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[2, i64::MAX - 5, 10]).unwrap(),
                i64::MAX
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[2, i64::MIN + 5, -10]).unwrap(),
                i64::MIN
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[3, i64::MAX - 2, -5]).unwrap(),
                i64::MAX
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[3, i64::MIN + 2, 5]).unwrap(),
                i64::MIN
            );
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[4, 3, 10]).unwrap(), 0);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "test_sat_ops", &[4, 10, 3]).unwrap(), 7);

            // test_overflow_ops
            let mut out_val = 0i64;
            let ov = |mode: i64, a: i64, b: i64, slot: &mut i64| -> (i64, i64) {
                let flag = gpucxx_codegen::jit_exec_i64(
                    &res,
                    "test_overflow_ops",
                    &[mode, a, b, slot as *mut i64 as i64],
                )
                .unwrap();
                (*slot, flag)
            };
            assert_eq!(ov(0, -1, 1, &mut out_val), (0, 1)); // uadd overflow
            assert_eq!(ov(0, 10, 20, &mut out_val), (30, 0));
            assert_eq!(ov(1, 3, 5, &mut out_val), (-2, 1)); // usub underflow
            assert_eq!(ov(2, i64::MAX, 1, &mut out_val), (i64::MIN, 1)); // sadd overflow
            assert_eq!(ov(3, i64::MIN, 1, &mut out_val), (i64::MAX, 1)); // ssub overflow
            assert_eq!(ov(4, 1i64 << 32, 1i64 << 32, &mut out_val), (0, 1)); // umul 2^64 overflow
            assert_eq!(ov(4, 1_000_000, 2_000_000, &mut out_val), (2_000_000_000_000, 0));
            assert_eq!(ov(5, i64::MIN, -1, &mut out_val), (i64::MIN, 1)); // smul MIN * -1 overflow
            assert_eq!(ov(5, i64::MIN, 1, &mut out_val), (i64::MIN, 0)); // smul MIN * 1 ok
            assert_eq!(ov(5, -(1i64 << 32), 1i64 << 31, &mut out_val), (i64::MIN, 0)); // -2^63 ok
            assert_eq!(ov(5, 1i64 << 32, 1i64 << 31, &mut out_val), (i64::MIN, 1)); // +2^63 overflow

            // test_bitrev_scmp_round_i128
            let g1: [u64; 2] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
            let g2: [u64; 2] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
            let g3: [u64; 2] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF01];
            // x = -3: r8 = 0xFD (0b11111101) -> rev8 = 0b10111111 = 191;
            // half = -1.5 -> floor=-2, ceil=-1 -> sum=-3; eq=1 -> (1<<16) + 191 - 3 = 65724
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "test_bitrev_scmp_round_i128",
                    &[-3, g1.as_ptr() as i64, g2.as_ptr() as i64]
                )
                .unwrap(),
                (1 << 16) + 191 - 3
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "test_bitrev_scmp_round_i128",
                    &[-3, g1.as_ptr() as i64, g3.as_ptr() as i64]
                )
                .unwrap(),
                191 - 3
            );
        }
    }

    #[test]
    fn unit_cfg_jump_threading_unlocks_over_64_raw_blocks() {
        // Build an LLVM IR function with 80 raw basic blocks (> MAX_LABELS=64!):
        // - 35 empty jump-only trampoline blocks chained together
        // - 20 linear single-pred blocks that merge directly
        // - 10 unreachable dead blocks
        // - 12 duplicate `ret i64 42` blocks
        // - plus a real loop with PHI computing sum(1..=n)
        let mut ll = String::from("define dso_local i64 @deep_cfg(i64 %n) {\nentry:\n  %is_zero = icmp eq i64 %n, 0\n  br i1 %is_zero, label %ret_dup_0, label %tramp_0\n");
        for i in 0..35 {
            let next = if i + 1 < 35 {
                format!("tramp_{}", i + 1)
            } else {
                "lin_0".to_string()
            };
            ll.push_str(&format!("tramp_{i}:\n  br label %{next}\n"));
        }
        for i in 0..20 {
            let next = if i + 1 < 20 {
                format!("lin_{}", i + 1)
            } else {
                "loop_hdr".to_string()
            };
            ll.push_str(&format!("lin_{i}:\n  %t_{i} = add i64 %n, {i}\n  br label %{next}\n"));
        }
        ll.push_str(
            "loop_hdr:\n\
             %i = phi i64 [ 0, %lin_19 ], [ %i1, %loop_hdr ]\n\
             %acc = phi i64 [ 0, %lin_19 ], [ %acc1, %loop_hdr ]\n\
             %i1 = add i64 %i, 1\n\
             %acc1 = add i64 %acc, %i1\n\
             %done = icmp eq i64 %i1, %n\n\
             br i1 %done, label %exit, label %loop_hdr\n\
             exit:\n\
             ret i64 %acc1\n",
        );
        for i in 0..10 {
            ll.push_str(&format!("dead_{i}:\n  br label %ret_dup_{i}\n"));
        }
        for i in 0..12 {
            ll.push_str(&format!("ret_dup_{i}:\n  ret i64 42\n"));
        }
        ll.push_str("}\n");

        let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse deep_cfg");
        assert_eq!(
            report.imported_fns, 1,
            "CFG jump-threading should reduce 80 raw blocks well below MAX_LABELS=64: {report:?}"
        );
        let label_count = module
            .insts
            .iter()
            .filter(|i| i.op == IrOp::Label as u16)
            .count();
        assert!(
            label_count < 10,
            "expected < 10 final labels after jump-threading, got {label_count}"
        );

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen deep_cfg");

        #[cfg(windows)]
        {
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "deep_cfg", &[0]).unwrap(), 42);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "deep_cfg", &[10]).unwrap(), 55);
            assert_eq!(gpucxx_codegen::jit_exec_i64(&res, "deep_cfg", &[100]).unwrap(), 5050);
        }
    }

    #[test]
    fn unit_small_vector_slp_bitcast_and_sret_jit() {
        let ll = r#"
%struct.Bounds = type { i64, i32, i32 }

define dso_local void @make_bounds(ptr sret(%struct.Bounds) align 8 %out, i32 %lo, i32 %hi) {
entry:
  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 16, i1 false)
  %p_lo = getelementptr inbounds nuw i8, ptr %out, i64 8
  store i32 %lo, ptr %p_lo, align 4
  %p_hi = getelementptr inbounds nuw i8, ptr %out, i64 12
  store i32 %hi, ptr %p_hi, align 4
  ret void
}

define dso_local i64 @check_bounds_sroa(i32 %x, i32 %lo, i32 %hi) {
entry:
  %b = alloca %struct.Bounds, align 8
  call void @make_bounds(ptr sret(%struct.Bounds) align 8 %b, i32 %lo, i32 %hi)
  %p_lo = getelementptr inbounds nuw i8, ptr %b, i64 8
  %v_lo = load i32, ptr %p_lo, align 4
  %p_hi = getelementptr inbounds nuw i8, ptr %b, i64 12
  %v_hi = load i32, ptr %p_hi, align 4
  %ge = icmp sge i32 %x, %v_lo
  %le = icmp sle i32 %x, %v_hi
  %ok = and i1 %ge, %le
  %res = zext i1 %ok to i64
  ret i64 %res
}

define dso_local i64 @slp_vec4_check(ptr %p, i32 %seed) {
entry:
  %v0 = insertelement <4 x i32> poison, i32 %seed, i64 0
  %splat = shufflevector <4 x i32> %v0, <4 x i32> poison, <4 x i32> zeroinitializer
  %added = add <4 x i32> %splat, <i32 1, i32 2, i32 3, i32 4>
  store <4 x i32> %added, ptr %p, align 4
  %loaded = load <4 x i32>, ptr %p, align 4
  %cmp = icmp sgt <4 x i32> %loaded, splat (i32 10)
  %mask = bitcast <4 x i1> %cmp to i4
  %sum = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %loaded)
  %m64 = zext i4 %mask to i64
  %s64 = zext i32 %sum to i64
  %hi = shl i64 %m64, 32
  %out = or i64 %hi, %s64
  ret i64 %out
}
"#;
        let (mut module, report) = parse_llvm_ir_with_report(ll).expect("parse vector/sret IR");
        assert_eq!(report.imported_fns, 3, "skips={:?}", report.skip_reasons);
        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen");

        #[cfg(windows)]
        {
            // Direct sret call returns sret ptr in RAX and writes struct fields.
            #[repr(C)]
            struct Bounds {
                err: i64,
                lo: i32,
                hi: i32,
            }
            let mut b = Bounds {
                err: 999,
                lo: 0,
                hi: 0,
            };
            let ret_ptr = gpucxx_codegen::jit_exec_i64(
                &res,
                "make_bounds",
                &[&mut b as *mut Bounds as i64, -5, 25],
            )
            .unwrap();
            assert_eq!(ret_ptr, &mut b as *mut Bounds as i64);
            assert_eq!(b.err, 0);
            assert_eq!(b.lo, -5);
            assert_eq!(b.hi, 25);

            // Caller inlining sret + SROA memset!
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "check_bounds_sroa", &[10, -5, 25]).unwrap(),
                1
            );
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(&res, "check_bounds_sroa", &[30, -5, 25]).unwrap(),
                0
            );

            // SLP <4 x i32> + shufflevector + bitcast <4 x i1> to i4 + vector.reduce.add
            let mut buf = [0i32; 4];
            // seed = 8 -> [9, 10, 11, 12]; > 10 mask = 0b1100 = 12; sum = 42
            let got = gpucxx_codegen::jit_exec_i64(
                &res,
                "slp_vec4_check",
                &[buf.as_mut_ptr() as i64, 8],
            )
            .unwrap();
            assert_eq!(buf, [9, 10, 11, 12]);
            assert_eq!(got, (0b1100i64 << 32) | 42);
        }
    }

    #[test]
    fn clang_real_zstd_xxhash_o2_jit() {
        let Some(clang) = find_clangxx() else {
            return;
        };
        let xxhash_c = PathBuf::from(r"G:\gpucxx-test-corpus\zstd\lib\common\xxhash.c");
        if !xxhash_c.is_file() {
            return;
        }
        let out = Command::new(&clang)
            .args([
                "-x",
                "c",
                "-S",
                "-emit-llvm",
                "-O2",
                "-I",
                r"G:\gpucxx-test-corpus\zstd\lib",
                "-I",
                r"G:\gpucxx-test-corpus\zstd\lib\common",
            ])
            .arg(&xxhash_c)
            .args(["-o", "-"])
            .output()
            .expect("run clang on xxhash.c");
        assert!(out.status.success());
        let ll = String::from_utf8(out.stdout).expect("UTF-8 LLVM IR");
        let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse xxhash.ll");
        // All 15 non-malloc/free functions (including ZSTD_XXH32_reset & ZSTD_XXH32_copyState!) must import.
        assert!(
            report.imported_fns >= 15,
            "expected >= 15 imported xxhash fns, got {report:?}"
        );
        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen xxhash");

        #[cfg(windows)]
        {
            // Verify ZSTD_XXH32("", 0, 0) == 0x02CC5D05 and ZSTD_XXH64("", 0, 0) == 0xEF46DB3751D8E999
            let empty: [u8; 4] = [0; 4];
            let h32 = gpucxx_codegen::jit_exec_i64(
                &res,
                "ZSTD_XXH32",
                &[empty.as_ptr() as i64, 0, 0],
            )
            .unwrap() as u32;
            assert_eq!(h32, 0x02CC_5D05, "XXH32 empty hash mismatch");

            let h64 = gpucxx_codegen::jit_exec_i64(
                &res,
                "ZSTD_XXH64",
                &[empty.as_ptr() as i64, 0, 0],
            )
            .unwrap() as u64;
            assert_eq!(h64, 0xEF46_DB37_51D8_E999, "XXH64 empty hash mismatch");

            // Verify ZSTD_XXH32_reset (uses memset + <4 x i32> SLP vector!) + ZSTD_XXH32_copyState (uses memcpy!)
            let mut st1 = [0xFFu8; 48];
            let mut st2 = [0xAAu8; 48];
            assert_eq!(
                gpucxx_codegen::jit_exec_i64(
                    &res,
                    "ZSTD_XXH32_reset",
                    &[st1.as_mut_ptr() as i64, 0]
                )
                .unwrap(),
                0
            );
            gpucxx_codegen::jit_exec_i64(
                &res,
                "ZSTD_XXH32_copyState",
                &[st2.as_mut_ptr() as i64, st1.as_ptr() as i64],
            )
            .unwrap();
            assert_eq!(st1, st2, "XXH32_copyState must copy all 48 bytes faithfully");
            let dig = gpucxx_codegen::jit_exec_i64(
                &res,
                "ZSTD_XXH32_digest",
                &[st2.as_ptr() as i64],
            )
            .unwrap() as u32;
            assert_eq!(dig, 0x02CC_5D05, "XXH32 streaming reset+copyState+digest mismatch");
        }
    }

    #[test]
    fn wave4_eight_and_sixteen_param_calls_unit_and_clang_o2() {
        // 1. Unit IR: 8-param callee + 8-arg intra-module call + 16-param boundary + 17-param reject.
        let ll = r#"
define dso_local i64 @weighted_sum8(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7) {
entry:
  %s01 = add i64 %a0, %a1
  %s23 = add i64 %a2, %a3
  %s45 = add i64 %a4, %a5
  %s67 = add i64 %a6, %a7
  %l = add i64 %s01, %s23
  %r = add i64 %s45, %s67
  %tot = add i64 %l, %r
  ret i64 %tot
}

define dso_local i64 @dispatch8(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7) {
entry:
  %p7 = add i64 %a7, 1
  %res = call i64 @weighted_sum8(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %p7)
  ret i64 %res
}

define dso_local i64 @params16(
    i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7,
    i64 %p8, i64 %p9, i64 %p10, i64 %p11, i64 %p12, i64 %p13, i64 %p14, i64 %p15) {
entry:
  %a = add i64 %p0, %p15
  %b = add i64 %p7, %p8
  %c = add i64 %a, %b
  ret i64 %c
}

define dso_local i64 @too_many_params17(
    i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7,
    i64 %p8, i64 %p9, i64 %p10, i64 %p11, i64 %p12, i64 %p13, i64 %p14, i64 %p15, i64 %p16) {
entry:
  ret i64 %p16
}
"#;
        let (module, report) = parse_llvm_ir_with_report(ll).expect("parse 8/16 param IR");
        assert_eq!(report.total_fns, 4);
        assert_eq!(report.imported_fns, 3, "skips={:?}", report.skip_reasons);
        assert_eq!(report.skipped_fns, 1);
        assert!(
            report.skip_reasons[0].1.contains("has 17 parameters (max 16)"),
            "unexpected skip reason: {:?}",
            report.skip_reasons
        );

        let disp_idx = module
            .func_names
            .iter()
            .position(|n| n == "dispatch8")
            .expect("dispatch8 imported");
        let hdr = module.funcs[disp_idx];
        assert_eq!(hdr.param_count, 8);
        let slice = &module.insts[hdr.inst_offset as usize..(hdr.inst_offset + hdr.inst_count) as usize];
        let param_idxs: Vec<i64> = slice
            .iter()
            .filter(|i| i.op == IrOp::Param as u16)
            .map(|i| i.imm)
            .collect();
        assert_eq!(param_idxs, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        let arg_idxs: Vec<i64> = slice
            .iter()
            .filter(|i| i.op == IrOp::Arg as u16)
            .map(|i| i.imm)
            .collect();
        // Stack args (7, 6, 5, 4) MUST precede register args (3, 2, 1, 0) for both Win64 & SysV!
        assert_eq!(arg_idxs, vec![7, 6, 5, 4, 3, 2, 1, 0]);
        assert!(slice.iter().any(|i| i.op == IrOp::Call as u16));

        // 2. Real clang++ -O2 8-parameter caller + noinline 8-parameter callee.
        let cpp = r#"
#include <cstdint>

extern "C" __attribute__((noinline))
int64_t helper8(int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                int64_t a4, int64_t a5, int64_t a6, int64_t a7) {
    return a0 * 1 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8;
}

extern "C" int64_t caller8(int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                           int64_t a4, int64_t a5, int64_t a6, int64_t a7) {
    return helper8(a0 + 1, a1, a2, a3, a4, a5, a6, a7 ^ 3) + a4;
}
"#;
        if let Some(clang_ll) = emit_ll_with_clang(cpp, "-O2") {
            let (cmod, crep) = parse_llvm_ir_with_report(&clang_ll).expect("parse clang 8-param");
            assert_eq!(crep.imported_fns, 2, "clang 8-param skips={:?}", crep.skip_reasons);
            let ci = cmod
                .func_names
                .iter()
                .position(|n| n == "caller8")
                .expect("caller8 imported");
            let chdr = cmod.funcs[ci];
            assert_eq!(chdr.param_count, 8);
            let cslice =
                &cmod.insts[chdr.inst_offset as usize..(chdr.inst_offset + chdr.inst_count) as usize];
            let cargs: Vec<i64> = cslice
                .iter()
                .filter(|i| i.op == IrOp::Arg as u16)
                .map(|i| i.imm)
                .collect();
            assert_eq!(cargs, vec![7, 6, 5, 4, 3, 2, 1, 0]);
        }
    }

    #[test]
    fn wave4_escaping_stack_alloca_dynamic_index_call_memcpy_and_limits() {
        let ll = r#"
%struct.Pair = type { i64, i64 }

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)

define dso_local i64 @sum_arr_rec(ptr %p, i64 %i, i64 %n) {
entry:
  %done = icmp sge i64 %i, %n
  br i1 %done, label %ret0, label %rec
ret0:
  ret i64 0
rec:
  %elem_ptr = getelementptr inbounds i64, ptr %p, i64 %i
  %v = load i64, ptr %elem_ptr, align 8
  %next = add i64 %i, 1
  %rest = call i64 @sum_arr_rec(ptr %p, i64 %next, i64 %n)
  %sum = add i64 %v, %rest
  ret i64 %sum
}

define dso_local i64 @stack_alloca_workflow(i64 %idx, i64 %val, i64 %copy_bytes) {
entry:
  %arr = alloca [8 x i64], align 16
  %pair = alloca %struct.Pair, align 8
  %sroa_acc = alloca i64, align 8
  store i64 %val, ptr %sroa_acc, align 8
  %slot = getelementptr inbounds [8 x i64], ptr %arr, i64 0, i64 %idx
  store i64 %val, ptr %slot, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %pair, ptr %arr, i64 %copy_bytes, i1 false)
  %p1 = getelementptr inbounds %struct.Pair, ptr %pair, i64 0, i32 1
  %v1 = load i64, ptr %p1, align 8
  %sum = call i64 @sum_arr_rec(ptr %arr, i64 0, i64 8)
  %acc = load i64, ptr %sroa_acc, align 8
  %t1 = add i64 %sum, %v1
  %out = add i64 %t1, %acc
  ret i64 %out
}

define dso_local i64 @reject_vla(i64 %n) {
entry:
  %vla = alloca i8, i64 %n, align 1
  %v = load i8, ptr %vla, align 1
  %r = zext i8 %v to i64
  ret i64 %r
}

define dso_local i64 @reject_oversize_frame(i64 %i) {
entry:
  %huge = alloca [16385 x i8], align 8
  %p = getelementptr inbounds [16385 x i8], ptr %huge, i64 0, i64 %i
  %v = load i8, ptr %p, align 1
  %r = zext i8 %v to i64
  ret i64 %r
}
"#;
        let (module, report) = parse_llvm_ir_with_report(ll).expect("parse escaping alloca IR");
        assert_eq!(report.total_fns, 4);
        assert_eq!(report.imported_fns, 2, "skips={:?}", report.skip_reasons);
        assert_eq!(report.skipped_fns, 2);
        assert!(
            report
                .skip_reasons
                .iter()
                .any(|(n, r)| n == "reject_vla" && r.contains("dynamic VLA alloca")),
            "expected VLA reject: {:?}",
            report.skip_reasons
        );
        assert!(
            report
                .skip_reasons
                .iter()
                .any(|(n, r)| n == "reject_oversize_frame" && r.contains("16384")),
            "expected >16KiB frame reject: {:?}",
            report.skip_reasons
        );

        let wi = module
            .func_names
            .iter()
            .position(|n| n == "stack_alloca_workflow")
            .expect("stack_alloca_workflow imported");
        let whdr = module.funcs[wi];
        let wslice =
            &module.insts[whdr.inst_offset as usize..(whdr.inst_offset + whdr.inst_count) as usize];
        let stack_addrs: Vec<(u16, u16, i64)> = wslice
            .iter()
            .filter(|i| i.op == IrOp::StackAddr as u16)
            .map(|i| (i.dst, i.lhs, i.imm))
            .collect();
        // Exactly 2 StackAddr slots (`%arr` = 64B @ off 0, `%pair` = 16B @ off 64); `%sroa_acc` stays in SROA!
        assert_eq!(stack_addrs.len(), 2, "expected 2 StackAddr ops, got {stack_addrs:?}");
        assert_eq!(stack_addrs[0].1, 64, "arr size should be 64B");
        assert_eq!(stack_addrs[0].2, 0, "arr offset should be 0");
        assert_eq!(stack_addrs[1].1, 16, "pair size should be 16B");
        assert_eq!(stack_addrs[1].2, 64, "pair offset should be 64");

        // Verify the StackAddr vreg of `%arr` is passed directly into `IrOp::Arg` -> `IrOp::Call @sum_arr_rec`.
        let arr_vreg = stack_addrs[0].0;
        assert!(
            wslice
                .iter()
                .any(|i| i.op == IrOp::Arg as u16 && i.lhs == arr_vreg && i.imm == 0),
            "expected arr StackAddr vreg {arr_vreg} passed as arg 0 to sum_arr_rec"
        );
        assert!(wslice.iter().any(|i| i.op == IrOp::Call as u16));

        // Real clang++ -O2 escaping local array + recursive helper + stack struct memcpy.
        let cpp = r#"
#include <cstdint>
#include <cstring>

struct Pair { int64_t a; int64_t b; };

extern "C" __attribute__((noinline))
int64_t rec_sum(const int64_t* arr, int64_t i, int64_t n) {
    if (i >= n) return 0;
    return arr[i] + rec_sum(arr, i + 1, n);
}

extern "C" int64_t escaping_stack_demo(int64_t idx, int64_t val) {
    int64_t arr[8];
    for (int64_t i = 0; i < 8; ++i) {
        arr[i] = val + i * 3;
    }
    arr[idx & 7] ^= val;
    Pair p;
    std::memcpy(&p, &arr[idx & 3], sizeof(Pair));
    return rec_sum(arr, 0, 8) + p.a + p.b;
}
"#;
        if let Some(clang_ll) = emit_ll_with_clang(cpp, "-O2") {
            let (cmod, crep) =
                parse_llvm_ir_with_report(&clang_ll).expect("parse clang escaping stack demo");
            assert_eq!(
                crep.imported_fns, 2,
                "clang escaping stack demo skips={:?}",
                crep.skip_reasons
            );
            let di = cmod
                .func_names
                .iter()
                .position(|n| n == "escaping_stack_demo")
                .expect("escaping_stack_demo imported");
            let dhdr = cmod.funcs[di];
            let dslice =
                &cmod.insts[dhdr.inst_offset as usize..(dhdr.inst_offset + dhdr.inst_count) as usize];
            assert!(
                dslice.iter().any(|i| i.op == IrOp::StackAddr as u16),
                "expected at least one StackAddr in escaping_stack_demo"
            );
        }
    }

    #[test]
    fn wave4_large_90_arm_switch_cfg_exceeds_64_labels() {
        // Build a 90-arm state-machine switch where every arm performs distinct arithmetic
        // feeding into a PHI merge block so CFG simplification cannot collapse it below 64 blocks.
        let mut ll = String::from(
            "define dso_local i64 @state_machine_90(i32 %state, i64 %x) {\n\
             entry:\n\
               switch i32 %state, label %arm_default [\n",
        );
        for i in 0..90 {
            ll.push_str(&format!("    i32 {i}, label %arm_{i}\n"));
        }
        ll.push_str("  ]\n");
        for i in 0..90 {
            let k = (i as i64) * 17 + 3;
            ll.push_str(&format!(
                "arm_{i}:\n\
                   %v_{i} = mul i64 %x, {k}\n\
                   %r_{i} = xor i64 %v_{i}, {i}\n\
                   br label %merge\n"
            ));
        }
        ll.push_str(
            "arm_default:\n\
               %r_def = add i64 %x, 999\n\
               br label %merge\n\
             merge:\n\
               %res = phi i64 [ %r_def, %arm_default ]",
        );
        for i in 0..90 {
            ll.push_str(&format!(", [ %r_{i}, %arm_{i} ]"));
        }
        ll.push_str("\n  ret i64 %res\n}\n");

        let (module, report) = parse_llvm_ir_with_report(&ll).expect("parse 90-arm switch");
        assert_eq!(report.imported_fns, 1, "skips={:?}", report.skip_reasons);
        let hdr = module.funcs[0];
        let slice = &module.insts[hdr.inst_offset as usize..(hdr.inst_offset + hdr.inst_count) as usize];
        let label_count = slice.iter().filter(|i| i.op == IrOp::Label as u16).count();
        let fixup_count = slice
            .iter()
            .filter(|i| i.op == IrOp::Jmp as u16 || i.op == IrOp::BrIfZero as u16)
            .count();
        assert!(
            label_count > 64 && label_count <= MAX_LABELS,
            "expected 64 < label_count <= {MAX_LABELS}, got {label_count}"
        );
        assert!(
            fixup_count > 128 && fixup_count <= MAX_FIXUPS,
            "expected 128 < fixup_count <= {MAX_FIXUPS}, got {fixup_count}"
        );
    }

    #[test]
    fn wave5_external_call_string_literal_rdata_const_gep_and_skipped_callee() {
        let ll = r#"
@.str = private unnamed_addr constant [13 x i8] c"val=%lld\0A\00\5C\FF\00", align 1
@lut = internal constant [4 x i32] [i32 10, i32 20, i32 30, i32 40], align 16
@ext_vtable = external constant [2 x ptr]

declare ptr @malloc(i64)
declare i32 @printf(ptr, ...)
declare i64 @"?foo@@YA_J_J@Z"(i64)

define dso_local i64 @use_extern_and_rdata(i64 %x, i64 %idx) {
entry:
  %buf = call ptr @malloc(i64 64)
  %p_lut = getelementptr inbounds [4 x i32], ptr @lut, i64 0, i64 %idx
  %lv = load i32, ptr %p_lut, align 4
  %lv64 = zext i32 %lv to i64
  %r = call i64 @"?foo@@YA_J_J@Z"(i64 %lv64)
  %rc = call i32 (ptr, ...) @printf(ptr @.str, i64 %r)
  %sub_str = getelementptr inbounds i8, ptr getelementptr inbounds ([13 x i8], ptr @.str, i64 0, i64 4), i64 1
  %ch = load i8, ptr %sub_str, align 1
  %ch64 = zext i8 %ch to i64
  %vt = load ptr, ptr @ext_vtable, align 8
  %vti = ptrtoint ptr %vt to i64
  %sum = add i64 %r, %ch64
  %out = xor i64 %sum, %vti
  ret i64 %out
}

define dso_local i64 @skipped_exported(i64 %x) {
entry:
  %r = call i64 asm "nop", "=r,0"(i64 %x)
  ret i64 %r
}

define dso_local i64 @calls_skipped_exported(i64 %x) {
entry:
  %r = call i64 @skipped_exported(i64 %x)
  ret i64 %r
}

define internal i64 @skipped_internal(i64 %x) {
entry:
  %r = call i64 asm "nop", "=r,0"(i64 %x)
  ret i64 %r
}

define dso_local i64 @calls_skipped_internal(i64 %x) {
entry:
  %r = call i64 @skipped_internal(i64 %x)
  ret i64 %r
}
"#;
        let (mut module, report) = parse_llvm_ir_with_report(ll).expect("parse Wave 5 extern/rdata");
        // Imported: `use_extern_and_rdata` + `calls_skipped_exported` (converted to CallExtern!).
        // Skipped: `skipped_exported` (asm), `skipped_internal` (asm), `calls_skipped_internal` (internal callee!).
        assert_eq!(report.total_fns, 5);
        assert_eq!(report.imported_fns, 2, "skips={:?}", report.skip_reasons);
        assert_eq!(report.skipped_fns, 3);
        assert!(module.func_names.iter().any(|n| n == "use_extern_and_rdata"));
        assert!(module.func_names.iter().any(|n| n == "calls_skipped_exported"));
        assert!(
            report
                .skip_reasons
                .iter()
                .any(|(n, r)| n == "calls_skipped_internal" && r.contains("skipped internal")),
            "expected internal callee skip: {:?}",
            report.skip_reasons
        );

        // Verify extern_symbols contains malloc, ?foo@@YA_J_J@Z, printf, .str, lut, ext_vtable, skipped_exported.
        for sym in [
            "malloc",
            "?foo@@YA_J_J@Z",
            "printf",
            ".str",
            "lut",
            "ext_vtable",
            "skipped_exported",
        ] {
            assert!(
                module.extern_symbols.iter().any(|s| s == sym),
                "missing extern symbol `{sym}` in {:?}",
                module.extern_symbols
            );
        }

        // Verify data_symbols has ONLY `.str` and `lut` (NOT `ext_vtable`!).
        assert_eq!(module.data_symbols.len(), 2, "data_symbols={:?}", module.data_symbols);
        let str_ds = module
            .data_symbols
            .iter()
            .find(|d| d.name == ".str")
            .expect(".str DataSymbol");
        assert_eq!(str_ds.align, 1);
        assert_eq!(
            str_ds.bytes,
            vec![b'v', b'a', b'l', b'=', b'%', b'l', b'l', b'd', 0x0A, 0x00, 0x5C, 0xFF, 0x00]
        );
        let lut_ds = module
            .data_symbols
            .iter()
            .find(|d| d.name == "lut")
            .expect("lut DataSymbol");
        assert_eq!(lut_ds.align, 16);
        let mut expected_lut = Vec::new();
        for v in [10u32, 20, 30, 40] {
            expected_lut.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(lut_ds.bytes, expected_lut);

        // Verify IR emits both CallExtern and GlobalAddr, and compiles cleanly through codegen!
        assert!(module.insts.iter().any(|i| i.op == IrOp::CallExtern as u16));
        assert!(module.insts.iter().any(|i| i.op == IrOp::GlobalAddr as u16));
        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen Wave 5 extern/rdata");
        assert!(!res.relocs.is_empty(), "expected CallRel32/RipRel32 relocations");
    }

    #[test]
    fn wave5_indirect_and_virtual_dispatch_clang_o2() {
        let cpp = r#"
#include <cstdint>

struct Shape {
    virtual ~Shape() = default;
    virtual int64_t area(int64_t scale) const = 0;
};

struct Rect final : Shape {
    int64_t w;
    int64_t h;
    Rect(int64_t w_, int64_t h_) : w(w_), h(h_) {}
    int64_t area(int64_t scale) const override {
        return w * h * scale;
    }
};

extern "C" int64_t dispatch_shape(const Shape* s, int64_t scale) {
    return s->area(scale);
}

extern "C" int64_t apply_cb(int64_t (*cb)(int64_t, int64_t), int64_t a, int64_t b) {
    return cb(a + 1, b * 2) + 5;
}
"#;
        let Some(ll) = emit_ll_with_clang(cpp, "-O2") else {
            return;
        };
        let (mut module, report) = parse_llvm_ir_with_report(&ll).expect("parse virtual dispatch IR");
        assert!(
            module.func_names.iter().any(|n| n == "dispatch_shape"),
            "dispatch_shape not imported; skips={:?}\nLL:\n{ll}",
            report.skip_reasons
        );
        assert!(
            module.func_names.iter().any(|n| n == "apply_cb"),
            "apply_cb not imported; skips={:?}",
            report.skip_reasons
        );
        for fname in ["dispatch_shape", "apply_cb"] {
            let fi = module.func_names.iter().position(|n| n == fname).unwrap();
            let hdr = module.funcs[fi];
            let slice =
                &module.insts[hdr.inst_offset as usize..(hdr.inst_offset + hdr.inst_count) as usize];
            assert!(
                slice.iter().any(|i| i.op == IrOp::CallIndirect as u16),
                "expected IrOp::CallIndirect in {fname}"
            );
        }

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen indirect/virtual dispatch");

        #[cfg(windows)]
        {
            extern "C" fn test_cb(x: i64, y: i64) -> i64 {
                x * 10 + y
            }
            // apply_cb(test_cb, 4, 7) = test_cb(5, 14) + 5 = (50 + 14) + 5 = 69
            let got = gpucxx_codegen::jit_exec_i64(
                &res,
                "apply_cb",
                &[test_cb as *const () as usize as i64, 4, 7],
            )
            .unwrap();
            assert_eq!(got, 69, "CallIndirect callback JIT execution mismatch");
        }
    }

    #[test]
    fn wave5_cpp_invoke_raii_and_std_vector_clang_o2() {
        // 1. Unit IR with explicit `invoke` + normal PHI using invoke result + unreachable landingpad.
        let unit_ll = r#"
declare i64 @may_throw_callee(i64)
declare i32 @__gxx_personality_v0(...)

define dso_local i64 @invoke_normal_path(i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  %c = icmp sgt i64 %x, 0
  br i1 %c, label %do_inv, label %merge
do_inv:
  %r = invoke i64 @may_throw_callee(i64 %x)
          to label %merge unwind label %lpad
merge:
  %res = phi i64 [ 42, %entry ], [ %r, %do_inv ]
  ret i64 %res
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}
"#;
        let (mut umod, urep) = parse_llvm_ir_with_report(unit_ll).expect("parse unit invoke IR");
        assert_eq!(urep.imported_fns, 1, "unit invoke skips={:?}", urep.skip_reasons);
        assert!(umod.insts.iter().any(|i| i.op == IrOp::CallExtern as u16));
        assert!(umod.extern_symbols.iter().any(|s| s == "may_throw_callee"));
        optimize_ir_module(&mut umod);
        codegen_module_cpu(&umod, TargetAbi::host_default()).expect("codegen unit invoke");

        // 2. Real clang++ -O2 C++20 `std::vector` + RAII destructor emitting real `invoke` edges.
        let cpp = r#"
#include <cstdint>
#include <vector>

extern "C" void log_raii_exit(int64_t total);

struct RaiiGuard {
    int64_t* total;
    ~RaiiGuard() { log_raii_exit(*total); }
};

extern "C" int64_t sum_with_vector_and_raii(int64_t n) {
    int64_t total = 0;
    RaiiGuard guard{&total};
    std::vector<int64_t> v;
    v.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        v.push_back(i * 3 + 1);
    }
    for (int64_t x : v) {
        total += x;
    }
    return total;
}
"#;
        let Some(ll) = emit_ll_with_clang(cpp, "-O2") else {
            return;
        };
        assert!(
            ll.contains("invoke "),
            "expected real clang++ -O2 std::vector + RAII IR to contain `invoke `"
        );
        let (mut module, report) =
            parse_llvm_ir_with_report(&ll).expect("parse clang std::vector + RAII IR");
        assert!(
            module
                .func_names
                .iter()
                .any(|n| n == "sum_with_vector_and_raii"),
            "sum_with_vector_and_raii was skipped! skips={:?}",
            report.skip_reasons
        );
        optimize_ir_module(&mut module);
        codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen std::vector + RAII");
    }

    #[test]
    fn wave5_vec16_i8_zstd_lazy_pattern_jit() {
        let ll = r#"
define dso_local i64 @zstd_row_tag_match16(ptr %haystack, ptr %out, i8 %tag) {
entry:
  %v0 = insertelement <16 x i8> poison, i8 %tag, i64 0
  %splat = shufflevector <16 x i8> %v0, <16 x i8> poison, <16 x i32> zeroinitializer
  %chunk = load <16 x i8>, ptr %haystack, align 1
  %cmp = icmp eq <16 x i8> %chunk, %splat
  %mask16 = bitcast <16 x i1> %cmp to i16
  %xored = xor <16 x i8> %chunk, %splat
  %plus1 = add <16 x i8> %xored, splat (i8 1)
  store <16 x i8> %plus1, ptr %out, align 1
  %res = zext i16 %mask16 to i64
  ret i64 %res
}
"#;
        let (mut module, report) = parse_llvm_ir_with_report(ll).expect("parse <16 x i8> IR");
        assert_eq!(report.imported_fns, 1, "skips={:?}", report.skip_reasons);

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen <16 x i8>");

        #[cfg(windows)]
        {
            let tag: u8 = 0x5A;
            let haystack: [u8; 16] = [
                0x5A, 0x01, 0x5A, 0x03, 0x04, 0x5A, 0x06, 0x07,
                0x08, 0x09, 0x5A, 0x0B, 0x0C, 0x0D, 0x0E, 0x5A,
            ];
            let mut out = [0u8; 16];
            let got_mask = gpucxx_codegen::jit_exec_i64(
                &res,
                "zstd_row_tag_match16",
                &[haystack.as_ptr() as i64, out.as_mut_ptr() as i64, tag as i64],
            )
            .unwrap();
            // Matches at lanes 0, 2, 5, 10, 15:
            let expected_mask = (1i64 << 0) | (1 << 2) | (1 << 5) | (1 << 10) | (1 << 15);
            assert_eq!(got_mask, expected_mask, "<16 x i8> bitcast <16 x i1> to i16 mask mismatch");
            for i in 0..16 {
                assert_eq!(
                    out[i],
                    (haystack[i] ^ tag).wrapping_add(1),
                    "<16 x i8> store mismatch at lane {i}"
                );
            }
        }
    }

    #[test]
    fn wave6_atomics_rmw_cmpxchg_fence_unit_and_clang_o2() {
        // 1. Unit IR covering all 6 hardware `atomicrmw` subops (i8/i32/i64/ptr), CAS-loop `max`,
        //    single-access `cmpxchg` `{ <ty>, i1 }`, `load atomic`, `store atomic ... seq_cst`,
        //    `fence seq_cst` vs `fence acquire` / `syncscope("singlethread")`, and `alloca` escape!
        let unit_ll = r#"
define dso_local i64 @atomic_all_ops(ptr %p64, ptr %p32, ptr %p8, ptr %pptr) {
entry:
  %local_atom = alloca i32, align 4
  store i32 40, ptr %local_atom, align 4
  %la_old = atomicrmw add ptr %local_atom, i32 2 seq_cst, align 4

  store atomic i64 100, ptr %p64 release, align 8
  store atomic i64 200, ptr %p64 seq_cst, align 8
  %ld0 = load atomic volatile i64, ptr %p64 acquire, align 8

  %r_add = atomicrmw add ptr %p64, i64 10 seq_cst, align 8
  %r_sub = atomicrmw sub ptr %p64, i64 3 acq_rel, align 8
  %r_xchg = atomicrmw xchg ptr %p64, i64 500 monotonic, align 8
  %r_and = atomicrmw and ptr %p32, i32 255 acquire, align 4
  %r_or = atomicrmw or ptr %p32, i32 16 release, align 4
  %r_xor = atomicrmw xor ptr %p8, i8 15 seq_cst, align 1
  %r_ptr = atomicrmw xchg ptr %pptr, ptr %p64 seq_cst, align 8
  %r_max = atomicrmw max ptr %p64, i64 999 seq_cst, align 8

  %cas = cmpxchg weak volatile ptr %p64, i64 999, i64 1234 seq_cst acquire, align 8
  %cas_old = extractvalue { i64, i1 } %cas, 0
  %cas_ok = extractvalue { i64, i1 } %cas, 1
  %cas_bonus = select i1 %cas_ok, i64 10000, i64 0

  fence acquire
  fence syncscope("singlethread") seq_cst
  fence seq_cst

  %la_64 = zext i32 %la_old to i64
  %a32 = zext i32 %r_and to i64
  %o32 = zext i32 %r_or to i64
  %x8 = zext i8 %r_xor to i64
  %pi = ptrtoint ptr %r_ptr to i64
  %s0 = add i64 %ld0, %r_add
  %s1 = add i64 %s0, %r_sub
  %s2 = add i64 %s1, %r_xchg
  %s3 = add i64 %s2, %a32
  %s4 = add i64 %s3, %o32
  %s5 = add i64 %s4, %x8
  %s6 = add i64 %s5, %pi
  %s7 = add i64 %s6, %r_max
  %s8 = add i64 %s7, %cas_old
  %s9 = add i64 %s8, %cas_bonus
  %out = add i64 %s9, %la_64
  ret i64 %out
}
"#;
        let (umod, urep) = parse_llvm_ir_with_report(unit_ll).expect("parse unit atomics IR");
        assert_eq!(urep.imported_fns, 1, "skips={:?}", urep.skip_reasons);
        // `%local_atom` targeted by `atomicrmw` MUST be materialized as a real stack slot via `StackAddr`!
        assert!(
            umod.insts.iter().any(|i| i.op == IrOp::StackAddr as u16),
            "alloca targeted by atomicrmw must emit IrOp::StackAddr"
        );
        // Verify all 6 subops (0..=5) and widths {1, 4, 8} appear in `IrOp::AtomicRmw`.
        let rmw_imms: Vec<i64> = umod
            .insts
            .iter()
            .filter(|i| i.op == IrOp::AtomicRmw as u16)
            .map(|i| i.imm)
            .collect();
        assert_eq!(
            rmw_imms,
            vec![
                4 | (0 << 8), // i32 add on %local_atom
                8 | (0 << 8), // i64 add
                8 | (1 << 8), // i64 sub
                8 | (2 << 8), // i64 xchg
                4 | (3 << 8), // i32 and
                4 | (4 << 8), // i32 or
                1 | (5 << 8), // i8 xor
                8 | (2 << 8), // ptr xchg
            ]
        );
        // Exactly 2 `AtomicCmpXchg` ops: 1 for `atomicrmw max` CAS loop + 1 for `cmpxchg` (NEVER 2 for cmpxchg!).
        let cas_count = umod
            .insts
            .iter()
            .filter(|i| i.op == IrOp::AtomicCmpXchg as u16)
            .count();
        assert_eq!(cas_count, 2, "cmpxchg must emit only a single AtomicCmpXchg");
        // Exactly 2 `IrOp::Fence` ops: 1 for `store atomic ... seq_cst` + 1 for system-scope `fence seq_cst`!
        let fence_count = umod
            .insts
            .iter()
            .filter(|i| i.op == IrOp::Fence as u16)
            .count();
        assert_eq!(fence_count, 2, "expected 2 hardware mfence ops, got {fence_count}");

        // 2. Real clang++ -std=c++20 -O2 `std::atomic<int64_t>` & `std::atomic<int32_t>`.
        let cpp = r#"
#include <atomic>
#include <cstdint>

extern "C" int64_t run_cpp20_atomics(
    std::atomic<int64_t>* a64,
    std::atomic<int32_t>* a32,
    int64_t cas_expect)
{
    a64->store(10, std::memory_order_seq_cst);
    int64_t v0 = a64->fetch_add(5, std::memory_order_seq_cst);   // 10 -> 15
    int64_t v1 = a64->fetch_sub(3, std::memory_order_acq_rel);   // 15 -> 12
    int64_t v2 = a64->exchange(100, std::memory_order_seq_cst);  // 12 -> 100
    int32_t o32 = a32->fetch_or(0x0F, std::memory_order_relaxed);
    bool ok = a64->compare_exchange_strong(
        cas_expect, 777, std::memory_order_seq_cst, std::memory_order_acquire);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    int64_t cur = a64->load(std::memory_order_acquire);
    return v0 + v1 + v2 + static_cast<int64_t>(o32) + cur + (ok ? 1000 : 0) + cas_expect;
}
"#;
        let Some(ll) = emit_ll_with_clang(cpp, "-O2") else {
            return;
        };
        let (mut module, report) =
            parse_llvm_ir_with_report(&ll).expect("parse clang C++20 std::atomic IR");
        assert_eq!(
            report.skipped_fns, 0,
            "expected 100% of std::atomic functions imported, skips={:?}\nLL:\n{ll}",
            report.skip_reasons
        );
        assert!(module.func_names.iter().any(|n| n == "run_cpp20_atomics"));
        assert!(module.insts.iter().any(|i| i.op == IrOp::AtomicRmw as u16));
        assert!(module.insts.iter().any(|i| i.op == IrOp::AtomicCmpXchg as u16));

        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen C++20 std::atomic");
        #[cfg(windows)]
        {
            // Successful CAS (`cas_expect == 100` -> `a64` becomes `777`, `ok = true`)
            let mut v64: i64 = 0;
            let mut v32: i32 = 0x30;
            let got_ok = gpucxx_codegen::jit_exec_i64(
                &res,
                "run_cpp20_atomics",
                &[&mut v64 as *mut i64 as i64, &mut v32 as *mut i32 as i64, 100],
            )
            .unwrap();
            // v0=10, v1=15, v2=12, o32=0x30(48), cur=777, ok=1000, cas_expect=100 -> 1962
            assert_eq!(got_ok, 10 + 15 + 12 + 48 + 777 + 1000 + 100);
            assert_eq!(v64, 777);
            assert_eq!(v32, 0x3F);

            // Failing CAS (`cas_expect == 999` -> `a64` stays `100`, `cas_expect` updated to `100`, `ok = false`)
            let mut v64_fail: i64 = 0;
            let mut v32_fail: i32 = 0x10;
            let got_fail = gpucxx_codegen::jit_exec_i64(
                &res,
                "run_cpp20_atomics",
                &[
                    &mut v64_fail as *mut i64 as i64,
                    &mut v32_fail as *mut i32 as i64,
                    999,
                ],
            )
            .unwrap();
            // v0=10, v1=15, v2=12, o32=16, cur=100, ok=0, cas_expect=100 -> 253
            assert_eq!(got_fail, 10 + 15 + 12 + 16 + 100 + 100);
            assert_eq!(v64_fail, 100);
            assert_eq!(v32_fail, 0x1F);
        }
    }

    #[test]
    fn wave6_sqrt_fma_and_math_intrinsics_clang_o2() {
        // 1. Real clang++ -std=c++20 -O2 `std::sqrt(double)`, `std::sqrt(float)`, and `std::fma`.
        let cpp = r#"
#include <cmath>
#include <cstdint>

extern "C" int64_t eval_sqrt_and_fma(const double* dx, const float* fy) {
    double sd = std::sqrt(*dx);
    float sf = std::sqrt(*fy);
    double r = std::fma(sd, static_cast<double>(sf), 2.5);
    return static_cast<int64_t>(r * 1000.0);
}
"#;
        if let Some(ll) = emit_ll_with_clang(cpp, "-O2") {
            let (mut module, report) =
                parse_llvm_ir_with_report(&ll).expect("parse clang std::sqrt + std::fma IR");
            assert_eq!(
                report.skipped_fns, 0,
                "std::sqrt / std::fma skips={:?}\nLL:\n{ll}",
                report.skip_reasons
            );
            assert!(
                module.insts.iter().any(|i| i.op == IrOp::FSqrt64 as u16),
                "expected hardware IrOp::FSqrt64 emitted for std::sqrt"
            );
            assert!(
                !module
                    .extern_symbols
                    .iter()
                    .any(|s| s == "sqrt" || s == "sqrtf" || s == "fma" || s == "fmaf"),
                "libm math calls must lower in-register without GPR CallExtern: {:?}",
                module.extern_symbols
            );

            optimize_ir_module(&mut module);
            let res = codegen_module_cpu(&module, TargetAbi::host_default())
                .expect("codegen std::sqrt + std::fma");
            #[cfg(windows)]
            {
                let dx: f64 = 2.25; // sqrt = 1.5
                let fy: f32 = 16.0; // sqrt = 4.0 -> fma(1.5, 4.0, 2.5) = 8.5 -> 8500
                let got = gpucxx_codegen::jit_exec_i64(
                    &res,
                    "eval_sqrt_and_fma",
                    &[&dx as *const f64 as i64, &fy as *const f32 as i64],
                )
                .unwrap();
                assert_eq!(got, 8500);
            }
        }

        // 2. Unit IR + JIT verification for pure-register `@llvm.log.f64`, `@llvm.log2.f64`,
        //    `@llvm.exp.f64`, `@llvm.ldexp.f64.i32`, and `@llvm.fma.f64`.
        let math_ll = r#"
declare double @llvm.log.f64(double)
declare double @llvm.log2.f64(double)
declare double @llvm.exp.f64(double)
declare double @llvm.ldexp.f64.i32(double, i32)
declare double @llvm.fma.f64(double, double, double)

define dso_local i64 @math_reg_eval(ptr %in_ptr) {
entry:
  %x = load double, ptr %in_ptr, align 8
  %lnx = call double @llvm.log.f64(double %x)
  %ex = call double @llvm.exp.f64(double %lnx)
  %l2 = call double @llvm.log2.f64(double 8.000000e+00)
  %sc = call double @llvm.ldexp.f64.i32(double 1.500000e+00, i32 4)
  %comb = call double @llvm.fma.f64(double %ex, double %l2, double %sc)
  %scaled = fmul double %comb, 1.000000e+03
  %res = fptosi double %scaled to i64
  ret i64 %res
}
"#;
        let (mut mmod, mrep) = parse_llvm_ir_with_report(math_ll).expect("parse math_reg_eval");
        assert_eq!(mrep.imported_fns, 1, "skips={:?}", mrep.skip_reasons);
        optimize_ir_module(&mut mmod);
        let mres = codegen_module_cpu(&mmod, TargetAbi::host_default()).expect("codegen math_reg_eval");
        #[cfg(windows)]
        {
            // x = 7.25 -> exp(ln(7.25)) = 7.25, log2(8) = 3.0, ldexp(1.5, 4) = 24.0
            // fma(7.25, 3.0, 24.0) = 45.75 -> * 1000 = 45750
            let x: f64 = 7.25;
            let got =
                gpucxx_codegen::jit_exec_i64(&mres, "math_reg_eval", &[&x as *const f64 as i64])
                    .unwrap();
            assert!((got - 45750).abs() <= 1, "expected ~45750, got {got}");
        }
    }

    #[test]
    fn wave6_i128_arithmetic_shifts_casts_icmp_and_internal_inline() {
        // 1. Unit IR with `i128` add (with carry), sub (with borrow), mul (Dragonbox umul128),
        //    bitwise xor/or/and, constant & variable shifts, signed `ashr`, `icmp`, AND an
        //    `internal` helper taking/returning `i128` (inlined across non-scalar ABI!).
        let unit_ll = r#"
define internal i128 @mix_i128_internal(i128 %a, i128 %b) {
entry:
  %sum = add i128 %a, %b
  %diff = sub i128 %sum, 5
  %sh = shl i128 %diff, 4
  %xr = xor i128 %sh, %b
  ret i128 %xr
}

define dso_local i64 @test_i128_ops(i64 %a0, i64 %a1, i64 %b0, i64 %b1) {
entry:
  %za0 = zext i64 %a0 to i128
  %za1 = zext i64 %a1 to i128
  %za1_hi = shl i128 %za1, 64
  %a = or i128 %za0, %za1_hi

  %zb0 = zext i64 %b0 to i128
  %zb1 = zext i64 %b1 to i128
  %zb1_hi = shl i128 %zb1, 64
  %b = or i128 %zb0, %zb1_hi

  %m = call i128 @mix_i128_internal(i128 %a, i128 %b)
  %prod = mul i128 %za0, %zb0
  %prod_hi = lshr i128 %prod, 64
  %comb = add i128 %m, %prod_hi
  %gt = icmp ugt i128 %a, %b
  %hi_part = lshr i128 %comb, 64
  %lo64 = trunc i128 %comb to i64
  %hi64 = trunc i128 %hi_part to i64
  %flag = select i1 %gt, i64 1, i64 0
  %t = xor i64 %lo64, %hi64
  %out = add i64 %t, %flag
  ret i64 %out
}
"#;
        let (mut umod, urep) = parse_llvm_ir_with_report(unit_ll).expect("parse i128 unit IR");
        assert!(
            umod.func_names.iter().any(|n| n == "test_i128_ops"),
            "test_i128_ops must import after internal i128 helper inlining; skips={:?}",
            urep.skip_reasons
        );
        optimize_ir_module(&mut umod);
        let ures = codegen_module_cpu(&umod, TargetAbi::host_default()).expect("codegen i128 unit");

        #[cfg(windows)]
        {
            let a0 = 0xFFFF_FFFF_FFFF_FFF0u64;
            let a1 = 0x0000_0000_0000_0012u64;
            let b0 = 0x0000_0000_0000_0030u64;
            let b1 = 0x0000_0000_0000_0005u64;
            let a = ((a1 as u128) << 64) | (a0 as u128);
            let b = ((b1 as u128) << 64) | (b0 as u128);
            let m = ((a.wrapping_add(b).wrapping_sub(5)) << 4) ^ b;
            let prod_hi = ((a0 as u128) * (b0 as u128)) >> 64;
            let comb = m.wrapping_add(prod_hi);
            let expected =
                ((comb as u64) ^ ((comb >> 64) as u64)).wrapping_add(if a > b { 1 } else { 0 })
                    as i64;
            let got = gpucxx_codegen::jit_exec_i64(
                &ures,
                "test_i128_ops",
                &[a0 as i64, a1 as i64, b0 as i64, b1 as i64],
            )
            .unwrap();
            assert_eq!(got, expected, "i128 carry/borrow/mul/shift/icmp mismatch");
        }

        // 2. Real clang++ -std=c++20 -O2 `unsigned __int128` / `__int128` end-to-end JIT test.
        let cpp = r#"
#include <cstdint>

extern "C" uint64_t run_clang_i128(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) {
    unsigned __int128 a = (static_cast<unsigned __int128>(a_hi) << 64) | a_lo;
    unsigned __int128 b = (static_cast<unsigned __int128>(b_hi) << 64) | b_lo;
    unsigned __int128 sum = a + b;
    unsigned __int128 diff = a - b;
    unsigned __int128 x = (sum ^ (diff << 13)) + ((static_cast<unsigned __int128>(a_lo) * b_lo) >> 64);
    __int128 sa = static_cast<__int128>(a);
    __int128 sb = static_cast<__int128>(b);
    uint64_t cmp_bits = (a > b ? 1ULL : 0ULL) | (sa < sb ? 2ULL : 0ULL);
    return static_cast<uint64_t>(x) ^ static_cast<uint64_t>(x >> 64) ^ cmp_bits;
}
"#;
        if let Some(ll) = emit_ll_with_clang(cpp, "-O2") {
            let (mut cmod, crep) =
                parse_llvm_ir_with_report(&ll).expect("parse clang __int128 IR");
            assert_eq!(
                crep.imported_fns, 1,
                "clang __int128 skips={:?}\nLL:\n{ll}",
                crep.skip_reasons
            );
            optimize_ir_module(&mut cmod);
            let cres =
                codegen_module_cpu(&cmod, TargetAbi::host_default()).expect("codegen clang __int128");
            #[cfg(windows)]
            {
                for &(alo, ahi, blo, bhi) in &[
                    (0xFFFF_FFFF_FFFF_FFFFu64, 1u64, 5u64, 0u64),
                    (3u64, 0x8000_0000_0000_0000u64, 9u64, 2u64),
                ] {
                    let a = ((ahi as u128) << 64) | (alo as u128);
                    let b = ((bhi as u128) << 64) | (blo as u128);
                    let sum = a.wrapping_add(b);
                    let diff = a.wrapping_sub(b);
                    let x = (sum ^ (diff << 13)).wrapping_add(((alo as u128) * (blo as u128)) >> 64);
                    let cmp_bits =
                        (if a > b { 1u64 } else { 0 }) | (if (a as i128) < (b as i128) { 2 } else { 0 });
                    let exp = ((x as u64) ^ ((x >> 64) as u64) ^ cmp_bits) as i64;
                    let got = gpucxx_codegen::jit_exec_i64(
                        &cres,
                        "run_clang_i128",
                        &[alo as i64, ahi as i64, blo as i64, bhi as i64],
                    )
                    .unwrap();
                    assert_eq!(got, exp, "clang -O2 __int128 JIT mismatch for ({alo},{ahi},{blo},{bhi})");
                }
            }
        }
    }

    #[test]
    fn wave7_symbol_linkages_available_externally_and_writable_globals() {
        let ll = r#"
%"struct.std::_Atomic_padded" = type { i64 }

@g_accum = internal global { %"struct.std::_Atomic_padded" } { %"struct.std::_Atomic_padded" { i64 100 } }, align 8
@g_zero = internal global { %"struct.std::_Atomic_padded" } zeroinitializer, align 8
@"_OptionsStorage" = linkonce_odr dso_local global i64 0, comdat, align 8
@"comdat_tag" = linkonce_odr dso_local unnamed_addr constant [4 x i8] c"TAG\00", comdat, align 1
@g_exported = dso_local global i32 77, align 4
@g_ext_decl = external global i64, align 8
@g_reloc_skip = internal global ptr @g_accum, align 8

define available_externally dso_local i64 @avail_ext_hint(i64 %x) {
entry:
  %r = add i64 %x, 999
  ret i64 %r
}

define internal i64 @internal_helper(i64 %x) {
entry:
  %v = atomicrmw add ptr @g_accum, i64 %x seq_cst, align 8
  ret i64 %v
}

define linkonce_odr dso_local ptr @get_options_storage() comdat {
entry:
  ret ptr @"_OptionsStorage"
}

define dso_local i64 @entry_main(i64 %delta) {
entry:
  %old = call i64 @internal_helper(i64 %delta)
  %opt_p = call ptr @get_options_storage()
  %opt_old = atomicrmw add ptr %opt_p, i64 5 seq_cst, align 8
  %z = load i64, ptr @g_zero, align 8
  %t0 = load i8, ptr @"comdat_tag", align 1
  %t64 = zext i8 %t0 to i64
  %cur = load i64, ptr @g_accum, align 8
  %s1 = add i64 %old, %cur
  %s2 = add i64 %s1, %opt_old
  %s3 = add i64 %s2, %z
  %out = add i64 %s3, %t64
  ret i64 %out
}

define dso_local i64 @calls_avail_ext(i64 %x) {
entry:
  %r = call i64 @avail_ext_hint(i64 %x)
  ret i64 %r
}
"#;
        let (mut module, report) =
            parse_llvm_ir_with_report(ll).expect("parse wave7 linkage & globals IR");
        // `avail_ext_hint` MUST be excluded from `total_fns`, `imported_fns`, AND `skipped_fns`!
        assert_eq!(report.total_fns, 4);
        assert_eq!(report.imported_fns, 4);
        assert_eq!(report.skipped_fns, 0);
        assert!(!module.func_names.iter().any(|n| n == "avail_ext_hint"));

        // Verify exact function linkages in lockstep with `func_names`.
        assert_eq!(module.func_names.len(), module.func_linkages.len());
        let fn_lk = |name: &str| -> SymbolLinkage {
            let idx = module.func_names.iter().position(|n| n == name).unwrap();
            module.func_linkages[idx]
        };
        assert_eq!(fn_lk("internal_helper"), SymbolLinkage::Internal);
        assert_eq!(fn_lk("get_options_storage"), SymbolLinkage::WeakOdr);
        assert_eq!(fn_lk("entry_main"), SymbolLinkage::External);
        assert_eq!(fn_lk("calls_avail_ext"), SymbolLinkage::External);

        // Verify `entry_main` calls `internal_helper` via `IrOp::Call` and `get_options_storage`
        // (WeakOdr COMDAT) via `IrOp::CallExtern`, and `calls_avail_ext` calls `avail_ext_hint` via `CallExtern`!
        assert!(module.extern_symbols.iter().any(|s| s == "get_options_storage"));
        assert!(module.extern_symbols.iter().any(|s| s == "avail_ext_hint"));

        // Verify `data_symbols` captured `g_accum`, `g_zero`, `_OptionsStorage`, `comdat_tag`, and
        // unreferenced exported `g_exported`, while skipping `g_ext_decl` and pointer-relocated `g_reloc_skip`!
        let find_ds = |name: &str| module.data_symbols.iter().find(|d| d.name == name);
        let ds_acc = find_ds("g_accum").expect("g_accum DataSymbol");
        assert!(ds_acc.writable);
        assert_eq!(ds_acc.linkage, SymbolLinkage::Internal);
        assert_eq!(ds_acc.bytes, 100i64.to_le_bytes());

        let ds_zero = find_ds("g_zero").expect("g_zero DataSymbol");
        assert!(ds_zero.writable);
        assert_eq!(ds_zero.linkage, SymbolLinkage::Internal);
        assert_eq!(ds_zero.bytes, 0i64.to_le_bytes());

        let ds_opt = find_ds("_OptionsStorage").expect("_OptionsStorage DataSymbol");
        assert!(ds_opt.writable);
        assert_eq!(ds_opt.linkage, SymbolLinkage::WeakOdr);
        assert_eq!(ds_opt.bytes, 0i64.to_le_bytes());

        let ds_tag = find_ds("comdat_tag").expect("comdat_tag DataSymbol");
        assert!(!ds_tag.writable);
        assert_eq!(ds_tag.linkage, SymbolLinkage::WeakOdr);
        assert_eq!(ds_tag.bytes, b"TAG\0");

        let ds_exp = find_ds("g_exported").expect("g_exported DataSymbol");
        assert!(ds_exp.writable);
        assert_eq!(ds_exp.linkage, SymbolLinkage::External);
        assert_eq!(ds_exp.bytes, 77i32.to_le_bytes());

        assert!(find_ds("g_ext_decl").is_none());
        assert!(find_ds("g_reloc_skip").is_none());

        // Verify JIT execution patches both WeakOdr CallExtern (`get_options_storage`) and writable `.data`!
        optimize_ir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default()).expect("codegen wave7");
        #[cfg(windows)]
        {
            // delta = 25: old = 100, cur = 125, opt_old = 0, z = 0, 'T' = 84 -> 309
            let got = gpucxx_codegen::jit_exec_i64(&res, "entry_main", &[25]).unwrap();
            assert_eq!(got, 100 + 125 + 84);
        }
    }

    #[test]
    fn wave7_parallel_lowering_matches_sequential_bit_exact() {
        let ll = r#"
@g_counter = internal global i64 10, align 8
@g_exported_tbl = dso_local constant [4 x i64] [i64 1, i64 2, i64 3, i64 4], align 8
@g_weak_state = linkonce_odr global i64 0, comdat, align 8
@g_str = private unnamed_addr constant [6 x i8] c"wave7\00", align 1

declare dso_local i64 @ext_sink(i64, ptr)
declare dso_local i64 @ext_mix(i64, i64)

define available_externally dso_local i64 @avail_ext_ignored(i64 %x) {
entry:
  %r = add i64 %x, 1
  ret i64 %r
}

define internal i64 @int_leaf_0(i64 %a) {
entry:
  %v = atomicrmw add ptr @g_counter, i64 %a seq_cst, align 8
  ret i64 %v
}

define internal i64 @int_leaf_1(i64 %a, i64 %b) {
entry:
  %s = add i64 %a, %b
  %t = mul i64 %s, 3
  ret i64 %t
}

define linkonce_odr dso_local ptr @weak_get_state() comdat {
entry:
  ret ptr @g_weak_state
}

define linkonce_odr dso_local i64 @weak_bump(i64 %d) comdat {
entry:
  %p = call ptr @weak_get_state()
  %old = atomicrmw add ptr %p, i64 %d acq_rel, align 8
  ret i64 %old
}

define dso_local i64 @skipped_ext_va(i64 %x, ...) {
entry:
  ret i64 %x
}

define internal i64 @skipped_int_va(i64 %x, ...) {
entry:
  ret i64 %x
}

define dso_local i64 @caller_of_skipped_int(i64 %x) {
entry:
  %r = call i64 (i64, ...) @skipped_int_va(i64 %x)
  ret i64 %r
}

define dso_local i64 @caller_of_skipped_ext(i64 %x) {
entry:
  %r = call i64 (i64, ...) @skipped_ext_va(i64 %x)
  ret i64 %r
}

define dso_local i64 @worker_01(i64 %x) {
entry:
  %a = call i64 @int_leaf_0(i64 %x)
  %b = call i64 @ext_sink(i64 %a, ptr @g_str)
  ret i64 %b
}

define dso_local i64 @worker_02(i64 %x) {
entry:
  %a = call i64 @int_leaf_1(i64 %x, i64 7)
  %b = call i64 @weak_bump(i64 %a)
  ret i64 %b
}

define dso_local i64 @worker_03(i64 %x) {
entry:
  %v = load i64, ptr @g_exported_tbl, align 8
  %r = add i64 %x, %v
  ret i64 %r
}

define dso_local i64 @worker_04(i64 %x) {
entry:
  %a = call i64 @worker_01(i64 %x)
  %b = call i64 @worker_03(i64 %a)
  ret i64 %b
}

define dso_local i64 @worker_05(i64 %x) {
entry:
  %a = call i64 @ext_mix(i64 %x, i64 42)
  %b = call i64 @avail_ext_ignored(i64 %a)
  ret i64 %b
}

define dso_local i64 @worker_06(i64 %x) {
entry:
  %old = cmpxchg ptr @g_counter, i64 %x, i64 99 seq_cst monotonic, align 8
  %val = extractvalue { i64, i1 } %old, 0
  ret i64 %val
}

define dso_local i64 @worker_07(i64 %x) {
entry:
  %s = xor i64 %x, 12345
  %r = call i64 @int_leaf_1(i64 %s, i64 %x)
  ret i64 %r
}

define dso_local i64 @worker_08(i64 %x) {
entry:
  %p = call ptr @weak_get_state()
  %v = load i64, ptr %p, align 8
  %r = sub i64 %v, %x
  ret i64 %r
}

define dso_local i64 @worker_09(i64 %x) {
entry:
  %r = call i64 @caller_of_skipped_ext(i64 %x)
  %s = add i64 %r, 9
  ret i64 %s
}

define dso_local i64 @worker_10(i64 %x) {
entry:
  %a = call i64 @worker_02(i64 %x)
  %b = call i64 @worker_04(i64 %a)
  %c = call i64 @worker_06(i64 %b)
  ret i64 %c
}

define dso_local i64 @worker_11(i64 %x) {
entry:
  %a = call i64 @worker_05(i64 %x)
  %b = call i64 @worker_07(i64 %a)
  %c = call i64 @worker_08(i64 %b)
  ret i64 %c
}

define dso_local i64 @worker_12(i64 %x) {
entry:
  %a = call i64 @worker_09(i64 %x)
  %b = call i64 @worker_10(i64 %a)
  %c = call i64 @worker_11(i64 %b)
  ret i64 %c
}
"#;
        let (seq_mod, seq_report) =
            parse_llvm_ir_with_report_sequential(ll).expect("sequential parse");
        let (par_mod, par_report) = parse_llvm_ir_with_report(ll).expect("parallel parse");

        assert!(seq_report.total_fns >= 16);
        assert!(seq_report.skipped_fns >= 3);
        assert_eq!(par_report.imported_fns, seq_report.imported_fns);
        assert_eq!(par_report, seq_report);
        assert_eq!(par_mod, seq_mod);
    }

    #[test]
    fn wave8_data_relocs_fn_pointer_table_and_itanium_vtable() {
        let ll = r#"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.CliCmd = type { ptr, ptr, i32 }

@.str.help = private unnamed_addr constant [5 x i8] c"help\00", align 1
@.str.status = private unnamed_addr constant [16 x i8] c"cmd_status_long\00", align 1

; C function-pointer dispatch table with direct ptr, GEP+addend, and null
@cli_table = dso_local constant [2 x %struct.CliCmd] [
  %struct.CliCmd { ptr @.str.help, ptr @cmd_help, i32 1 },
  %struct.CliCmd { ptr getelementptr inbounds ([16 x i8], ptr @.str.status, i64 0, i64 4), ptr null, i32 2 }
], align 8

; C++ Itanium vtable (`@_ZTV3Foo`) with null offset-to-top, RTTI ptr, and virtual method ptrs
@_ZTV3Foo = dso_local unnamed_addr constant { [4 x ptr] } {
  [4 x ptr] [ptr null, ptr @_ZTI3Foo, ptr @_ZN3Foo3barEv, ptr @_ZN3Foo3bazEv]
}, align 8

; Complex MSVC RVA expression must still be safely skipped (not a simple ADDR64 reloc)
@msvc_rva_skip = internal constant i32 trunc (i64 sub (i64 ptrtoint (ptr @cmd_help to i64), i64 ptrtoint (ptr @__ImageBase to i64)) to i32), align 4

define dso_local i64 @cmd_help(i64 %x) {
entry:
  %r = add i64 %x, 10
  ret i64 %r
}

define dso_local i64 @_ZN3Foo3barEv(ptr %this) {
entry:
  ret i64 42
}

define dso_local i64 @_ZN3Foo3bazEv(ptr %this) {
entry:
  ret i64 99
}

define dso_local ptr @get_vtable() {
entry:
  ret ptr @_ZTV3Foo
}
"#;
        let (module, report) =
            parse_llvm_ir_with_report(ll).expect("parse wave8_data_relocs");
        assert_eq!(report.skipped_fns, 0, "skip_reasons: {:?}", report.skip_reasons);
        assert_eq!(report.imported_fns, 4);

        let find_ds = |name: &str| module.data_symbols.iter().find(|d| d.name == name);

        // MSVC RVA must be skipped cleanly.
        assert!(find_ds("msvc_rva_skip").is_none());

        // C function-pointer table: each %struct.CliCmd is { ptr (8), ptr (8), i32 (4), pad (4) } = 24 bytes.
        let cli = find_ds("cli_table").expect("cli_table DataSymbol");
        assert_eq!(cli.bytes.len(), 48);
        assert_eq!(
            cli.relocs,
            vec![
                DataReloc {
                    offset: 0,
                    symbol: ".str.help".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 8,
                    symbol: "cmd_help".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 24,
                    symbol: ".str.status".into(),
                    addend: 4,
                },
            ]
        );
        // Verify integer fields in bytes (1 at offset 16, 2 at offset 40) and 8-byte zero placeholders.
        assert_eq!(&cli.bytes[0..16], &[0u8; 16]);
        assert_eq!(u32::from_le_bytes(cli.bytes[16..20].try_into().unwrap()), 1);
        assert_eq!(&cli.bytes[24..40], &[0u8; 16]);
        assert_eq!(u32::from_le_bytes(cli.bytes[40..44].try_into().unwrap()), 2);

        // Internal strings referenced via DataReloc must be transitively emitted!
        let s_help = find_ds(".str.help").expect(".str.help transitive DataSymbol");
        assert_eq!(s_help.bytes, b"help\0");
        let s_status = find_ds(".str.status").expect(".str.status transitive DataSymbol");
        assert_eq!(s_status.bytes, b"cmd_status_long\0");

        // C++ Itanium vtable: 4 pointers * 8 bytes = 32 bytes, 3 non-null relocs.
        let vtbl = find_ds("_ZTV3Foo").expect("_ZTV3Foo DataSymbol");
        assert_eq!(vtbl.bytes.len(), 32);
        assert_eq!(vtbl.bytes, vec![0u8; 32]);
        assert_eq!(
            vtbl.relocs,
            vec![
                DataReloc {
                    offset: 8,
                    symbol: "_ZTI3Foo".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 16,
                    symbol: "_ZN3Foo3barEv".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 24,
                    symbol: "_ZN3Foo3bazEv".into(),
                    addend: 0,
                },
            ]
        );
    }

    #[test]
    fn wave8_wide_simd_shufflevector_freeze_and_arm32_layout() {
        // 1. Wide SIMD (<8 x f32>, <8 x i32>, <32 x i8>), shufflevector, insertelement/extractelement
        //    (const + dynamic), multi-index vector GEP, freeze, float<->int casts, bit intrinsics.
        let simd_ll = r#"
declare i16 @llvm.bswap.i16(i16)
declare i8 @llvm.cttz.i8(i8, i1)
declare i8 @llvm.ctlz.i8(i8, i1)
declare i8 @llvm.ctpop.i8(i8)
declare i16 @llvm.fshl.i16(i16, i16, i16)
declare i16 @llvm.fshr.i16(i16, i16, i16)
declare i16 @llvm.bitreverse.i16(i16)

define dso_local i64 @simd_and_bits(i64 %a, i64 %idx, ptr %arr) {
entry:
  %fa = sitofp i64 %a to float
  %v0 = insertelement <8 x float> poison, float %fa, i32 0
  %splat = shufflevector <8 x float> %v0, <8 x float> poison, <8 x i32> zeroinitializer
  %v1 = insertelement <8 x float> %splat, float 3.0, i64 %idx
  %rev = shufflevector <8 x float> %v1, <8 x float> %splat, <8 x i32> <i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  %picked = extractelement <8 x float> %rev, i64 %idx
  %frz = freeze float %picked
  %iv = fptosi float %frz to i32
  %z32 = zext i32 %iv to i64

  ; Vector GEP with scalar base + multi-index vector offsets
  %ptrs = getelementptr inbounds [16 x i32], ptr %arr, i64 0, <8 x i64> <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
  %p3 = extractelement <8 x ptr> %ptrs, i32 3
  %loaded = load i32, ptr %p3, align 4
  %ld64 = sext i32 %loaded to i64

  ; Wide <32 x i8> splat + shuffle with poison lane
  %b0 = insertelement <32 x i8> poison, i8 7, i32 0
  %bsplat = shufflevector <32 x i8> %b0, <32 x i8> poison, <32 x i32> zeroinitializer
  %bshuf = shufflevector <32 x i8> %bsplat, <32 x i8> poison, <4 x i32> <i32 0, i32 31, i32 poison, i32 15>
  %be = extractelement <4 x i8> %bshuf, i32 1
  %be64 = zext i8 %be to i64

  ; Embedded C99/C11 bit intrinsics across i8/i16
  %x8 = trunc i64 %a to i8
  %x16 = trunc i64 %a to i16
  %tz = call i8 @llvm.cttz.i8(i8 %x8, i1 false)
  %lz = call i8 @llvm.ctlz.i8(i8 %x8, i1 false)
  %pop = call i8 @llvm.ctpop.i8(i8 %x8)
  %bs = call i16 @llvm.bswap.i16(i16 %x16)
  %br = call i16 @llvm.bitreverse.i16(i16 %x16)
  %fl = call i16 @llvm.fshl.i16(i16 %x16, i16 %x16, i16 4)
  %fr = call i16 @llvm.fshr.i16(i16 %x16, i16 %x16, i16 4)
  %u1 = zext i8 %tz to i64
  %u2 = zext i8 %lz to i64
  %u3 = zext i8 %pop to i64
  %u4 = zext i16 %bs to i64
  %u5 = zext i16 %br to i64
  %u6 = zext i16 %fl to i64
  %u7 = zext i16 %fr to i64

  %s0 = add i64 %z32, %ld64
  %s1 = add i64 %s0, %be64
  %s2 = add i64 %s1, %u1
  %s3 = add i64 %s2, %u2
  %s4 = add i64 %s3, %u3
  %s5 = add i64 %s4, %u4
  %s6 = add i64 %s5, %u5
  %s7 = add i64 %s6, %u6
  %s8 = add i64 %s7, %u7
  ret i64 %s8
}
"#;
        let (simd_mod, simd_rep) =
            parse_llvm_ir_with_report(simd_ll).expect("parse wide simd + bit intrinsics");
        assert_eq!(simd_rep.skipped_fns, 0, "skip_reasons: {:?}", simd_rep.skip_reasons);
        assert_eq!(simd_mod.funcs.len(), 1);

        // 2. Embedded ARM32 (`thumbv7em-none-eabihf` + `p:32:32`) pointer layout (4 bytes per ptr).
        let arm32_ll = r#"
target datalayout = "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
target triple = "thumbv7em-none-eabihf"

%struct.Driver = type { ptr, i32 }

@arm_drivers = dso_local constant [2 x %struct.Driver] [
  %struct.Driver { ptr @drv_init, i32 100 },
  %struct.Driver { ptr @drv_poll, i32 200 }
], align 4

define dso_local i32 @drv_init() {
entry:
  ret i32 1
}

define dso_local i32 @drv_poll() {
entry:
  ret i32 2
}

define dso_local ptr @load_driver_fn(ptr %slot) {
entry:
  %p = load ptr, ptr %slot, align 4
  ret ptr %p
}
"#;
        let (arm_mod, arm_rep) =
            parse_llvm_ir_with_report(arm32_ll).expect("parse arm32 thumbv7em module");
        assert_eq!(arm_rep.skipped_fns, 0, "skip_reasons: {:?}", arm_rep.skip_reasons);
        assert_eq!(arm_mod.funcs.len(), 3);

        // Each %struct.Driver is { ptr (4), i32 (4) } = 8 bytes -> 2 elements = 16 bytes!
        let drv = arm_mod
            .data_symbols
            .iter()
            .find(|d| d.name == "arm_drivers")
            .expect("arm_drivers DataSymbol");
        assert_eq!(drv.bytes.len(), 16);
        assert_eq!(drv.align, 4);
        assert_eq!(
            drv.relocs,
            vec![
                DataReloc {
                    offset: 0,
                    symbol: "drv_init".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 8,
                    symbol: "drv_poll".into(),
                    addend: 0,
                },
            ]
        );
        assert_eq!(u32::from_le_bytes(drv.bytes[4..8].try_into().unwrap()), 100);
        assert_eq!(u32::from_le_bytes(drv.bytes[12..16].try_into().unwrap()), 200);

        // Verify `load_driver_fn` uses 32-bit `IrOp::Load32` for 4-byte ARM pointers.
        let load_fn_idx = arm_mod
            .func_names
            .iter()
            .position(|n| n == "load_driver_fn")
            .unwrap();
        let hdr = arm_mod.funcs[load_fn_idx];
        let fn_insts =
            &arm_mod.insts[hdr.inst_offset as usize..(hdr.inst_offset + hdr.inst_count) as usize];
        assert!(
            fn_insts.iter().any(|i| i.op == IrOp::Load32 as u16),
            "expected Load32 for 32-bit ARM ptr load, got: {fn_insts:?}"
        );
    }
}
