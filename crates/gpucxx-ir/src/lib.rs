//! Flat, VRAM-ready `#[repr(C)]` IR shared identically by CPU crates and CUDA kernels.
//! Zero heap pointers inside GPU-transferred structs (`Token`, `IrFuncHeader`, `IrInst`, `CodegenFuncMeta`).

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Eof = 0,
    Ident = 1,
    IntLit = 2,
    FloatLit = 3,
    StringLit = 4,
    CharLit = 5,

    // C++ keywords
    KwNamespace = 10,
    KwClass = 11,
    KwStruct = 12,
    KwPublic = 13,
    KwPrivate = 14,
    KwProtected = 15,
    KwConst = 16,
    KwConstexpr = 17,
    KwStatic = 18,
    KwInline = 19,
    KwExtern = 20,
    KwTemplate = 21,
    KwTypename = 22,
    KwAuto = 23,
    KwVoid = 24,
    KwBool = 25,
    KwChar = 26,
    KwShort = 27,
    KwInt = 28,
    KwLong = 29,
    KwUnsigned = 30,
    KwSigned = 31,
    KwFloat = 32,
    KwDouble = 33,
    KwInt64 = 34,
    KwUint64 = 35,
    KwInt32 = 36,
    KwUint32 = 37,
    KwUint8 = 38,
    KwSizeT = 39,
    KwIf = 40,
    KwElse = 41,
    KwWhile = 42,
    KwFor = 43,
    KwDo = 44,
    KwSwitch = 45,
    KwCase = 46,
    KwDefault = 47,
    KwBreak = 48,
    KwContinue = 49,
    KwReturn = 50,
    KwTrue = 51,
    KwFalse = 52,
    KwNullptr = 53,
    KwThis = 54,
    KwSizeof = 55,
    KwUsing = 56,
    KwTypedef = 57,

    // Delimiters & punctuation
    LParen = 70,
    RParen = 71,
    LBrace = 72,
    RBrace = 73,
    LBracket = 74,
    RBracket = 75,
    Comma = 76,
    Colon = 77,
    ColonColon = 78, // ::
    Semi = 79,
    Dot = 80,
    Arrow = 81,      // ->
    Question = 82,   // ?

    // Operators
    Plus = 90,
    Minus = 91,
    Star = 92,
    Slash = 93,
    Percent = 94,
    Amp = 95,
    Pipe = 96,
    Caret = 97,
    Tilde = 98,
    Bang = 99,
    Assign = 100,
    PlusPlus = 101,
    MinusMinus = 102,
    PlusAssign = 103,
    MinusAssign = 104,
    StarAssign = 105,
    SlashAssign = 106,
    PercentAssign = 107,
    AmpAssign = 108,
    PipeAssign = 109,
    CaretAssign = 110,
    Shl = 111,
    Shr = 112,
    ShlAssign = 113,
    ShrAssign = 114,
    EqEq = 115,
    NotEq = 116,
    Lt = 117,
    Le = 118,
    Gt = 119,
    Ge = 120,
    AndAnd = 121,
    OrOr = 122,

    Unknown = 255,
}

/// Flat 12-byte token span (zero heap allocation, VRAM-friendly).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: u16,
    pub flags: u16,
    pub start: u32,
    pub len: u32,
}

impl Token {
    #[inline]
    pub const fn new(kind: TokenKind, start: u32, len: u32) -> Self {
        Self { kind: kind as u16, flags: 0, start, len }
    }

    #[inline]
    pub fn slice<'a>(&self, src: &'a [u8]) -> &'a [u8] {
        let s = self.start as usize;
        let e = (s + self.len as usize).min(src.len());
        &src[s..e]
    }
}

/// Flat opcode set shared identically between CPU codegen and CUDA `k_ir_to_x86_64*`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrOp {
    Nop = 0,
    ConstI64 = 1,
    Copy = 2,
    Add = 3,
    Sub = 4,
    Mul = 5,
    Div = 6,
    Rem = 7,
    BitAnd = 8,
    BitOr = 9,
    BitXor = 10,
    Shl = 11,
    Shr = 12,
    Neg = 13,
    CmpEq = 14,
    CmpNe = 15,
    CmpLt = 16,
    CmpLe = 17,
    CmpGt = 18,
    CmpGe = 19,
    Label = 20,
    Jmp = 21,
    BrIfZero = 22,
    Ret = 23,
    Param = 24,
    /// Stage call argument `lhs` into ABI arg register `imm` (0..3).
    Arg = 25,
    /// Direct relative call to function index `imm`; result into `dst`.
    Call = 26,
    /// Scaled 64-bit load: `dst = *(int64_t*)(lhs + rhs * 8)`.
    Load64 = 27,
    /// Scaled 64-bit store: `*(int64_t*)(lhs + rhs * 8) = dst`.
    Store64 = 28,
    /// Zero-extending 8-bit load: `dst = *(uint8_t*)lhs`.
    Load8 = 29,
    /// 8-bit store: `*(uint8_t*)lhs = rhs as uint8_t`.
    Store8 = 30,
    /// Zero-extending 32-bit load: `dst = *(uint32_t*)lhs`.
    Load32 = 31,
    /// 32-bit store: `*(uint32_t*)lhs = rhs as uint32_t`.
    Store32 = 32,
    /// IEEE-754 f64 arithmetic (stored as raw 64-bit payload in standard vregs).
    FAdd64 = 33,
    FSub64 = 34,
    FMul64 = 35,
    FDiv64 = 36,
    I64ToF64 = 37,
    F64ToI64 = 38,
    /// NaN-safe IEEE-754 `lhs < rhs` -> 1 or 0.
    FCmpLt64 = 39,
    /// Address of a per-function local stack-frame alloca slot:
    /// `dst = &local_alloca_frame[imm]`, where `lhs` is the slot byte size (u16, >= 1)
    /// and `imm` is the byte offset (>= 0) within the function's local alloca region.
    StackAddr = 40,
    /// Direct call to an external linker symbol `extern_symbols[imm as usize]`; result in `dst`.
    /// Emits `E8 00 00 00 00` + `RelocKind::CallRel32` relocation.
    CallExtern = 41,
    /// RIP-relative address of symbol `extern_symbols[imm as usize]` (either `.rdata`/`.rodata`
    /// constant or external symbol); pointer stored in `dst`.
    /// Emits `48 8D 05 00 00 00 00` + `RelocKind::RipRel32` relocation.
    GlobalAddr = 42,
    /// Indirect call through function pointer in `lhs` (virtual methods, callbacks, lambdas);
    /// loads `lhs` into `r10` (scratch in both Win64 & SysV) and emits `call r10` (`41 FF D2`),
    /// storing return value (`rax`) into `dst`.
    CallIndirect = 43,
    /// Atomic read-modify-write (`atomicrmw`):
    /// `lhs` = pointer vreg, `rhs` = operand vreg, `dst` = previous value loaded atomically.
    /// `imm` encodes `(width_bytes & 0xFF) | ((subop & 0xFF) << 8)` where:
    /// `width_bytes` in `{1, 4, 8}` and `subop`: `0=Add`, `1=Sub`, `2=Xchg`, `3=And`, `4=Or`, `5=Xor`.
    AtomicRmw = 44,
    /// Atomic compare-exchange (`cmpxchg`):
    /// `lhs` = pointer vreg, `rhs` = expected vreg, `(imm >> 16) as u16` = desired vreg,
    /// `width_bytes = (imm & 0xFF)` in `{1, 4, 8}`, `want_success_flag = ((imm >> 8) & 1) != 0`.
    /// Emits `lock cmpxchg [ptr], desired` and stores either old value (`RAX`, zero-extended)
    /// or `ZF` (`0`/`1` success flag) into `dst`.
    AtomicCmpXchg = 45,
    /// Hardware `mfence` memory barrier (`0F AE F0`) for `fence seq_cst`.
    Fence = 46,
    /// Hardware SSE2 `sqrtsd`: `dst_f64_bits = sqrt(lhs_f64_bits)` (`F2 0F 51 C0`).
    FSqrt64 = 47,
}

/// Relocation kind for emitted x86-64 machine code (shared between CPU and CUDA backends).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    /// 32-bit PC-relative call (`IMAGE_REL_AMD64_REL32` / `R_X86_64_PLT32`).
    CallRel32 = 1,
    /// 32-bit RIP-relative data/symbol address (`IMAGE_REL_AMD64_REL32` / `R_X86_64_PC32`).
    RipRel32 = 2,
}

/// Flat 12-byte relocation entry (identical layout to `GpuCodeReloc` in `cuda/gpucxx_kernels.cu`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeReloc {
    /// Byte offset of the 4-byte displacement inside `CodegenResult::code`.
    pub code_offset: u32,
    /// Index into `CodegenResult::extern_symbols`.
    pub symbol_idx: u32,
    /// `RelocKind as u32` (`1` = CallRel32, `2` = RipRel32).
    pub kind: u32,
}

/// Symbol linkage & deduplication semantics shared across LLVM importer and COFF/ELF64 writers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SymbolLinkage {
    #[default]
    External = 0,
    Internal = 1,
    WeakOdr = 2,
}

/// Relocation inside a `.rdata`/`.rodata`/`.data` symbol (e.g. C++ vtables, function-pointer tables).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DataReloc {
    /// Byte offset inside `DataSymbol::bytes` to patch (`ADDR64` on x86-64, `ABS32` on ARM32).
    pub offset: u32,
    /// Target symbol name (defined function, data symbol, or external symbol).
    pub symbol: String,
    /// Signed addend in bytes.
    pub addend: i64,
}

/// Module-local or exported data blob emitted into `.rdata`/`.data` (COFF) or `.rodata`/`.data` (ELF).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DataSymbol {
    pub name: String,
    pub align: u32,
    pub bytes: Vec<u8>,
    pub writable: bool,
    pub linkage: SymbolLinkage,
    pub relocs: Vec<DataReloc>,
}

/// Flat 16-byte IR instruction (identical layout to `GpuIrInst` in `cuda/gpucxx_kernels.cu`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrInst {
    pub op: u16,
    pub dst: u16,
    pub lhs: u16,
    pub rhs: u16,
    pub imm: i64,
}

impl IrInst {
    #[inline]
    pub const fn new(op: IrOp, dst: u16, lhs: u16, rhs: u16, imm: i64) -> Self {
        Self { op: op as u16, dst, lhs, rhs, imm }
    }
}

/// Flat 16-byte function header (identical layout to `GpuIrFunc` in CUDA).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrFuncHeader {
    pub inst_offset: u32,
    pub inst_count: u32,
    pub reg_count: u32,
    pub param_count: u32,
}

/// Complete flat module ready for single-copy H2D transfer to GPU VRAM.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IrModule {
    pub func_names: Vec<String>,
    /// Optional per-function symbol linkage (`External` when omitted or shorter than `func_names`).
    pub func_linkages: Vec<SymbolLinkage>,
    pub funcs: Vec<IrFuncHeader>,
    pub insts: Vec<IrInst>,
    /// Symbols referenced by `IrOp::CallExtern` and `IrOp::GlobalAddr`.
    /// Entries whose name also appears in `data_symbols` resolve to `.rdata`/`.rodata`/`.data`;
    /// all others are emitted as external undefined symbols for the native linker.
    pub extern_symbols: Vec<String>,
    /// Constant and mutable static data blobs (string literals, lookup tables, scalar/struct globals).
    pub data_symbols: Vec<DataSymbol>,
}

/// Target calling convention & object format.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetAbi {
    /// Windows x64 (`rcx, rdx, r8, r9`, 32B shadow space, COFF `.obj`)
    Win64 = 0,
    /// Linux / macOS System V AMD64 (`rdi, rsi, rdx, rcx`, ELF64 `.o`)
    SysV = 1,
    /// Embedded ARM Cortex-M4/M7/H7 Thumb-2 (`ARMv7E-M` + VFP, AAPCS `r0..r3`, ELF32 `EM_ARM` `.o`)
    ArmThumb2M = 2,
}

impl TargetAbi {
    pub const fn host_default() -> Self {
        #[cfg(windows)]
        { TargetAbi::Win64 }
        #[cfg(not(windows))]
        { TargetAbi::SysV }
    }
}

/// Flat 16-byte per-function codegen output metadata (identical to `GpuCodegenMeta` in CUDA).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodegenFuncMeta {
    pub code_offset: u32,
    pub code_len: u32,
    pub status: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone)]
pub struct CodegenResult {
    pub abi: TargetAbi,
    pub func_names: Vec<String>,
    pub func_linkages: Vec<SymbolLinkage>,
    pub metas: Vec<CodegenFuncMeta>,
    pub code: Vec<u8>,
    pub extern_symbols: Vec<String>,
    pub data_symbols: Vec<DataSymbol>,
    pub relocs: Vec<CodeReloc>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn gpu_struct_layouts_are_exact() {
        assert_eq!(size_of::<Token>(), 12);
        assert_eq!(size_of::<IrInst>(), 16);
        assert_eq!(size_of::<CodeReloc>(), 12);
        assert_eq!(size_of::<IrFuncHeader>(), 16);
        assert_eq!(size_of::<CodegenFuncMeta>(), 16);
    }
}
