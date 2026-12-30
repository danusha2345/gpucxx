//! x86-64 machine-code emitter (Win64 & System V ABI), COFF/ELF64 object
//! writers, IR optimizer, and in-memory Windows JIT executor for `gpucxx`.
//!
//! The `emit_function_x86_64_with_relocs` instruction stream matches
//! `k_ir_to_x86_64` / `k_ir_to_x86_64_small` in `cuda/gpucxx_kernels.cu`
//! byte-for-byte so GPU-compiled functions can be cross-checked directly
//! against this CPU oracle.

use gpucxx_ir::{
    CodeReloc, CodegenFuncMeta, CodegenResult, IrFuncHeader, IrInst, IrModule, IrOp, RelocKind,
    TargetAbi,
};
use std::collections::HashMap;

/// Maximum label count per function (matches CUDA general kernel).
pub const MAX_LABELS: usize = 256;
/// Maximum jump fixups per function (matches CUDA general kernel).
pub const MAX_FIXUPS: usize = 512;
/// Maximum virtual registers tracked for physical register allocation (matches CUDA kernel).
const MAX_TRACKED_REGS: usize = 256;

/// Intra-module direct `call rel32` relocation site produced during codegen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallReloc {
    pub patch_offset: u32,
    pub target_func: u32,
}

#[inline]
fn emit_push(buf: &mut Vec<u8>, reg: u8) {
    if reg < 8 {
        buf.push(0x50 + reg);
    } else {
        buf.extend_from_slice(&[0x41, 0x50 + (reg & 7)]);
    }
}

#[inline]
fn emit_pop(buf: &mut Vec<u8>, reg: u8) {
    if reg < 8 {
        buf.push(0x58 + reg);
    } else {
        buf.extend_from_slice(&[0x41, 0x58 + (reg & 7)]);
    }
}

#[inline]
fn emit_alu_rr(buf: &mut Vec<u8>, op_mr: u8, dst: u8, src: u8) {
    let rex = 0x48 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
    let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
    buf.extend_from_slice(&[rex, op_mr, modrm]);
}

#[inline]
fn emit_alu_imm(buf: &mut Vec<u8>, reg: u8, ext: u8, imm: i32) {
    let rex = 0x48 | ((reg >> 3) & 1);
    let modrm = 0xC0 | (ext << 3) | (reg & 7);
    if (-128..=127).contains(&imm) {
        buf.extend_from_slice(&[rex, 0x83, modrm, (imm as i8) as u8]);
    } else {
        buf.extend_from_slice(&[rex, 0x81, modrm]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn emit_shift_imm(buf: &mut Vec<u8>, reg: u8, ext_base: u8, imm: u8) {
    let rex = 0x48 | ((reg >> 3) & 1);
    let modrm = ext_base | (reg & 7);
    if imm == 1 {
        buf.extend_from_slice(&[rex, 0xD1, modrm]);
    } else {
        buf.extend_from_slice(&[rex, 0xC1, modrm, imm]);
    }
}

#[inline]
fn emit_imul_imm(buf: &mut Vec<u8>, dst: u8, src: u8, imm: i32) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
    if (-128..=127).contains(&imm) {
        buf.extend_from_slice(&[rex, 0x6B, modrm, (imm as i8) as u8]);
    } else {
        buf.extend_from_slice(&[rex, 0x69, modrm]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn emit_mov_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    emit_alu_rr(buf, 0x89, dst, src);
}

#[inline]
fn emit_rbp_mem(buf: &mut Vec<u8>, op: u8, reg: u8, disp: i32) {
    let rex = 0x48 | (((reg >> 3) & 1) << 2);
    if (-128..=127).contains(&disp) {
        let modrm = 0x45 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm, (disp as i8) as u8]);
    } else {
        let modrm = 0x85 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_rsp_store_rax(buf: &mut Vec<u8>, disp: i32) {
    if (0..=127).contains(&disp) {
        buf.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, disp as u8]);
    } else {
        buf.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_imul_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
    buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm]);
}

#[inline]
fn emit_imul_rm_rbp(buf: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2);
    if (-128..=127).contains(&disp) {
        let modrm = 0x45 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm, (disp as i8) as u8]);
    } else {
        let modrm = 0x85 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_mov_imm64_reg(buf: &mut Vec<u8>, dst: u8, imm: i64) {
    if imm == 0 {
        if dst < 8 {
            buf.extend_from_slice(&[0x31, 0xC0 | (dst << 3) | dst]);
        } else {
            let d = dst & 7;
            buf.extend_from_slice(&[0x45, 0x31, 0xC0 | (d << 3) | d]);
        }
    } else if imm > 0 && imm <= 0xFFFF_FFFF {
        if dst < 8 {
            buf.push(0xB8 + dst);
        } else {
            buf.extend_from_slice(&[0x41, 0xB8 + (dst & 7)]);
        }
        buf.extend_from_slice(&(imm as u32).to_le_bytes());
    } else if (-0x8000_0000..0).contains(&imm) {
        let rex = 0x48 | ((dst >> 3) & 1);
        buf.extend_from_slice(&[rex, 0xC7, 0xC0 | (dst & 7)]);
        buf.extend_from_slice(&(imm as i32).to_le_bytes());
    } else {
        let rex = 0x48 | ((dst >> 3) & 1);
        buf.extend_from_slice(&[rex, 0xB8 + (dst & 7)]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn is_foldable_const(insts: &[IrInst], k: usize, reg_uses: &[u16; MAX_TRACKED_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    if cur.op != IrOp::ConstI64 as u16 {
        return false;
    }
    let c = cur.dst;
    if (c as usize) >= MAX_TRACKED_REGS || reg_uses[c as usize] != 2 {
        return false;
    }
    let nxt = insts[k + 1];
    if nxt.rhs != c || nxt.lhs == c {
        return false;
    }
    match nxt.op {
        3 | 4 | 5 | 8 | 9 | 10 | 14..=19 => (-0x8000_0000..=0x7FFF_FFFF).contains(&cur.imm),
        11 | 12 => (0..=63).contains(&cur.imm),
        _ => false,
    }
}

#[inline]
fn can_elide_spill_store(
    insts: &[IrInst],
    k: usize,
    dst: u16,
    reg_uses: &[u16; MAX_TRACKED_REGS],
) -> bool {
    if (dst as usize) >= MAX_TRACKED_REGS || reg_uses[dst as usize] != 2 {
        return false;
    }
    let mut nk = k + 1;
    if nk < insts.len() && is_foldable_const(insts, nk, reg_uses) {
        nk += 1;
    }
    if nk >= insts.len() {
        return false;
    }
    let nxt = insts[nk];
    if nxt.lhs == dst {
        matches!(nxt.op, 2..=19 | 22 | 23 | 27..=39)
    } else if nxt.rhs == dst && nk == k + 1 {
        matches!(nxt.op, 3 | 5 | 8 | 9 | 10)
    } else {
        false
    }
}

struct RegAlloc {
    reg_uses: [u16; MAX_TRACKED_REGS],
    vreg_phys: [i8; MAX_TRACKED_REGS],
    vreg_spill: [i16; MAX_TRACKED_REGS],
    saved_regs: [u8; 8],
    n_saved: usize,
    n_spills_tracked: i32,
    alloca_base_disp: i32,
    sub_rsp: i32,
}

impl RegAlloc {
    fn build(func: &IrFuncHeader, insts: &[IrInst], abi: TargetAbi) -> Self {
        let mut reg_uses = [0u16; MAX_TRACKED_REGS];
        let mut reg_score = [0u32; MAX_TRACKED_REGS];
        let mut has_call = false;
        let mut max_param: i64 = -1;
        let mut max_call_args: u32 = 0;
        let mut local_alloca_bytes: u32 = 0;

        // Detect loop back-edges (Jmp to an already-seen Label) to weight inner-loop regs higher.
        let mut label_idx = [u32::MAX; MAX_LABELS];
        let mut loops = [(0usize, 0usize); 16];
        let mut n_loops = 0usize;
        for (k, inst) in insts.iter().enumerate() {
            if inst.op == IrOp::Label as u16 {
                let id = inst.imm as usize;
                if inst.imm >= 0 && id < MAX_LABELS {
                    label_idx[id] = k as u32;
                }
            } else if inst.op == IrOp::Jmp as u16 {
                let id = inst.imm as usize;
                if inst.imm >= 0
                    && id < MAX_LABELS
                    && label_idx[id] != u32::MAX
                    && (label_idx[id] as usize) < k
                    && n_loops < 16
                {
                    loops[n_loops] = (label_idx[id] as usize, k);
                    n_loops += 1;
                }
            }
        }

        let bump = |uses: &mut [u16; MAX_TRACKED_REGS],
                    scores: &mut [u32; MAX_TRACKED_REGS],
                    r: u16,
                    w: u32| {
            let idx = r as usize;
            if idx < MAX_TRACKED_REGS {
                uses[idx] = uses[idx].saturating_add(1);
                scores[idx] = scores[idx].saturating_add(w);
            }
        };

        for (k, inst) in insts.iter().enumerate() {
            let mut w: u32 = 1;
            for l in 0..n_loops {
                if k >= loops[l].0 && k <= loops[l].1 && w < 64 {
                    w *= 8;
                }
            }
            match inst.op {
                0 | 20 | 21 => {}
                1 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
                2 | 13 | 29 | 31 | 37 | 38 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                30 | 32 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                3..=12 | 14..=19 | 27 | 28 | 33..=36 | 39 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                22 | 23 => bump(&mut reg_uses, &mut reg_score, inst.lhs, w),
                24 => {
                    if inst.imm > max_param {
                        max_param = inst.imm;
                    }
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
                25 => {
                    has_call = true;
                    if inst.imm >= 0 {
                        let cnt = ((inst.imm + 1) as u32).min(16);
                        if cnt > max_call_args {
                            max_call_args = cnt;
                        }
                    }
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                26 | 41 => {
                    has_call = true;
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
                40 => {
                    if inst.imm >= 0 {
                        let sz = (inst.lhs as u32).max(1);
                        let end = (inst.imm as u32).saturating_add(sz);
                        if end > local_alloca_bytes {
                            local_alloca_bytes = end;
                        }
                    }
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
                42 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
                43 => {
                    has_call = true;
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                _ => {}
            }
        }

        // Physical register pool (up to 11 Win64 / 9 SysV registers):
        // - Leaf functions (!has_call) use caller-saved scratch regs first (0 prologue/epilogue cost)
        //   followed by callee-saved regs (rbx, r12..r15, and rsi/rdi on Win64).
        // - Non-leaf functions use only callee-saved regs so values survive IrOp::Call untouched.
        let mut pool = [0u8; 12];
        let mut pool_len = 0usize;
        if !has_call {
            pool[pool_len] = 10;
            pool_len += 1; // r10
            pool[pool_len] = 11;
            pool_len += 1; // r11
            if (abi == TargetAbi::Win64 && max_param < 2)
                || (abi == TargetAbi::SysV && max_param < 4)
            {
                pool[pool_len] = 8;
                pool_len += 1; // r8
                pool[pool_len] = 9;
                pool_len += 1; // r9
            }
        }
        pool[pool_len] = 3;
        pool_len += 1; // rbx
        pool[pool_len] = 12;
        pool_len += 1; // r12
        pool[pool_len] = 13;
        pool_len += 1; // r13
        pool[pool_len] = 14;
        pool_len += 1; // r14
        pool[pool_len] = 15;
        pool_len += 1; // r15
        if abi == TargetAbi::Win64 {
            pool[pool_len] = 6;
            pool_len += 1; // rsi
            pool[pool_len] = 7;
            pool_len += 1; // rdi
        }

        let mut vreg_phys = [-1i8; MAX_TRACKED_REGS];
        let mut vreg_spill = [-1i16; MAX_TRACKED_REGS];
        let mut saved_regs = [0u8; 8];
        let mut n_saved = 0usize;

        for &phys in &pool[..pool_len] {
            let mut best_r: usize = MAX_TRACKED_REGS;
            let mut best_s: u32 = 0;
            for r in 0..MAX_TRACKED_REGS {
                if vreg_phys[r] == -1 && reg_score[r] > best_s {
                    best_s = reg_score[r];
                    best_r = r;
                }
            }
            if best_r == MAX_TRACKED_REGS {
                break;
            }
            vreg_phys[best_r] = phys as i8;
            if phys == 3 || phys == 6 || phys == 7 || phys >= 12 {
                saved_regs[n_saved] = phys;
                n_saved += 1;
            }
        }

        let mut n_spills_tracked: i32 = 0;
        for r in 0..MAX_TRACKED_REGS {
            if vreg_phys[r] == -1 && reg_uses[r] > 0 {
                vreg_spill[r] = n_spills_tracked as i16;
                n_spills_tracked += 1;
            }
        }

        let extra_spills = if (func.reg_count as usize) > MAX_TRACKED_REGS {
            (func.reg_count as i32) - (MAX_TRACKED_REGS as i32)
        } else {
            0
        };
        let n_spills = n_spills_tracked + extra_spills;
        let local_alloca_aligned = ((local_alloca_bytes + 15) & !15) as i32;
        let out_call_bytes: i32 = if !has_call {
            0
        } else if abi == TargetAbi::Win64 {
            let stack_args = max_call_args.saturating_sub(4);
            let raw = 32 + stack_args * 8;
            ((raw + 15) & !15) as i32
        } else {
            let stack_args = max_call_args.saturating_sub(6);
            let raw = stack_args * 8;
            ((raw + 15) & !15) as i32
        };
        let alloca_base_disp = -(((n_saved as i32) + n_spills) * 8 + local_alloca_aligned);
        let total_needed =
            ((n_saved as i32) + n_spills) * 8 + local_alloca_aligned + out_call_bytes;
        let total_aligned = (total_needed + 15) & !15;
        let sub_rsp = total_aligned - (n_saved as i32) * 8;

        Self {
            reg_uses,
            vreg_phys,
            vreg_spill,
            saved_regs,
            n_saved,
            n_spills_tracked,
            alloca_base_disp,
            sub_rsp,
        }
    }

    #[inline]
    fn phys(&self, reg: u16) -> i8 {
        let idx = reg as usize;
        if idx < MAX_TRACKED_REGS {
            self.vreg_phys[idx]
        } else {
            -1
        }
    }

    #[inline]
    fn spill_disp(&self, reg: u16) -> i32 {
        let idx = reg as usize;
        let slot = if idx < MAX_TRACKED_REGS {
            self.vreg_spill[idx] as i32
        } else {
            self.n_spills_tracked + (reg as i32 - MAX_TRACKED_REGS as i32)
        };
        -((self.n_saved as i32 + slot + 1) * 8)
    }

    #[inline]
    fn emit_load(&self, buf: &mut Vec<u8>, dst_phys: u8, vreg: u16, rax_vreg: &mut i32) {
        if dst_phys == 0 && *rax_vreg == vreg as i32 {
            return;
        }
        let p = self.phys(vreg);
        if p >= 0 {
            if (p as u8) != dst_phys {
                emit_mov_rr(buf, dst_phys, p as u8);
            }
        } else {
            emit_rbp_mem(buf, 0x8B, dst_phys, self.spill_disp(vreg));
        }
        if dst_phys == 0 {
            *rax_vreg = vreg as i32;
        }
    }

    #[inline]
    fn emit_store(&self, buf: &mut Vec<u8>, vreg: u16, src_phys: u8) {
        let p = self.phys(vreg);
        if p >= 0 {
            if (p as u8) != src_phys {
                emit_mov_rr(buf, p as u8, src_phys);
            }
        } else {
            emit_rbp_mem(buf, 0x89, src_phys, self.spill_disp(vreg));
        }
    }

    #[inline]
    fn emit_store_rax_or_elide(
        &self,
        buf: &mut Vec<u8>,
        insts: &[IrInst],
        k: usize,
        dst: u16,
        rax_vreg: &mut i32,
    ) {
        let pd = self.phys(dst);
        if pd >= 0 {
            emit_mov_rr(buf, pd as u8, 0);
        } else if !can_elide_spill_store(insts, k, dst, &self.reg_uses) {
            emit_rbp_mem(buf, 0x89, 0, self.spill_disp(dst));
        }
        *rax_vreg = dst as i32;
    }
}

/// Fast, deterministic IR optimization pass run before dispatching `IrModule`
/// to either GPU or CPU x86-64 codegen (preserving 100% byte-for-byte parity).
///
/// Performs intra-basic-block constant propagation & folding, algebraic strength
/// reduction, copy propagation, multi-pass fixed-point dead-instruction
/// elimination (DCE), and instruction compaction. Loop-safe across `Label` /
/// `Jmp` / `BrIfZero` / `Call` / `Store*` barriers.
pub fn optimize_ir_module(module: &mut IrModule) {
    let mut new_insts = Vec::with_capacity(module.insts.len());
    let mut func_insts: Vec<IrInst> = Vec::new();
    let mut const_val: Vec<Option<i64>> = Vec::new();
    let mut copy_of: Vec<Option<u16>> = Vec::new();
    let mut use_count: Vec<u32> = Vec::new();

    for func in &mut module.funcs {
        let start = func.inst_offset as usize;
        let end = start
            .saturating_add(func.inst_count as usize)
            .min(module.insts.len());
        let src_slice = &module.insts[start..end];

        let mut max_reg = func.reg_count as usize;
        for inst in src_slice {
            if inst.op == IrOp::StackAddr as u16
                || inst.op == IrOp::CallExtern as u16
                || inst.op == IrOp::GlobalAddr as u16
            {
                max_reg = max_reg.max(inst.dst as usize + 1);
            } else if inst.op == IrOp::CallIndirect as u16 {
                max_reg = max_reg
                    .max(inst.dst as usize + 1)
                    .max(inst.lhs as usize + 1);
            } else {
                max_reg = max_reg
                    .max(inst.dst as usize + 1)
                    .max(inst.lhs as usize + 1)
                    .max(inst.rhs as usize + 1);
            }
        }
        let mut next_reg = max_reg;

        const_val.clear();
        const_val.resize(max_reg, None);
        copy_of.clear();
        copy_of.resize(max_reg, None);

        func_insts.clear();
        func_insts.reserve(src_slice.len());

        let reset_block = |cv: &mut [Option<i64>], co: &mut [Option<u16>]| {
            cv.fill(None);
            co.fill(None);
        };

        let invalidate_reg = |r: u16, cv: &mut [Option<i64>], co: &mut [Option<u16>]| {
            let idx = r as usize;
            if idx < cv.len() {
                cv[idx] = None;
                co[idx] = None;
            }
            for slot in co.iter_mut() {
                if *slot == Some(r) {
                    *slot = None;
                }
            }
        };

        let resolve_copy = |r: u16, co: &[Option<u16>]| -> u16 {
            let idx = r as usize;
            if idx < co.len() {
                co[idx].unwrap_or(r)
            } else {
                r
            }
        };

        let get_const = |r: u16, cv: &[Option<i64>]| -> Option<i64> {
            let idx = r as usize;
            if idx < cv.len() { cv[idx] } else { None }
        };

        for &orig in src_slice {
            let mut inst = orig;
            let op = inst.op;

            if op == IrOp::Nop as u16 {
                continue;
            }
            if op == IrOp::Label as u16 || op == IrOp::Jmp as u16 {
                reset_block(&mut const_val, &mut copy_of);
                func_insts.push(inst);
                continue;
            }

            // Copy-propagate read operands
            match op {
                x if x == IrOp::Copy as u16
                    || x == IrOp::Neg as u16
                    || x == IrOp::BrIfZero as u16
                    || x == IrOp::Ret as u16
                    || x == IrOp::Arg as u16
                    || x == IrOp::Load8 as u16
                    || x == IrOp::Load32 as u16
                    || x == IrOp::I64ToF64 as u16
                    || x == IrOp::F64ToI64 as u16
                    || x == IrOp::CallIndirect as u16 =>
                {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                }
                x if (x >= IrOp::Add as u16 && x <= IrOp::Shr as u16)
                    || (x >= IrOp::CmpEq as u16 && x <= IrOp::CmpGe as u16)
                    || x == IrOp::Load64 as u16
                    || x == IrOp::Store8 as u16
                    || x == IrOp::Store32 as u16
                    || (x >= IrOp::FAdd64 as u16 && x <= IrOp::FDiv64 as u16)
                    || x == IrOp::FCmpLt64 as u16 =>
                {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                    inst.rhs = resolve_copy(inst.rhs, &copy_of);
                }
                x if x == IrOp::Store64 as u16 => {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                    inst.rhs = resolve_copy(inst.rhs, &copy_of);
                    inst.dst = resolve_copy(inst.dst, &copy_of);
                }
                _ => {}
            }

            // Block barriers that read operands before resetting state
            if op == IrOp::BrIfZero as u16
                || op == IrOp::Ret as u16
                || op == IrOp::Call as u16
                || op == IrOp::CallExtern as u16
                || op == IrOp::CallIndirect as u16
                || op == IrOp::Store64 as u16
                || op == IrOp::Store8 as u16
                || op == IrOp::Store32 as u16
            {
                reset_block(&mut const_val, &mut copy_of);
                func_insts.push(inst);
                continue;
            }

            if op == IrOp::Arg as u16 {
                func_insts.push(inst);
                continue;
            }
            if op == IrOp::Param as u16
                || op == IrOp::Load64 as u16
                || op == IrOp::Load8 as u16
                || op == IrOp::Load32 as u16
                || op == IrOp::StackAddr as u16
                || op == IrOp::GlobalAddr as u16
            {
                invalidate_reg(inst.dst, &mut const_val, &mut copy_of);
                func_insts.push(inst);
                continue;
            }

            let cl = get_const(inst.lhs, &const_val);
            let cr = get_const(inst.rhs, &const_val);

            let mut folded_const: Option<i64> = None;
            let mut simplified_copy: Option<u16> = None;
            let mut emit_mul_shift: Option<(u16, i64)> = None;

            match op {
                x if x == IrOp::ConstI64 as u16 => {
                    folded_const = Some(inst.imm);
                }
                x if x == IrOp::Copy as u16 => {
                    if inst.dst == inst.lhs {
                        continue;
                    }
                    if let Some(v) = cl {
                        folded_const = Some(v);
                    } else {
                        simplified_copy = Some(inst.lhs);
                    }
                }
                x if x == IrOp::Neg as u16 => {
                    if let Some(a) = cl {
                        folded_const = Some(a.wrapping_neg());
                    }
                }
                x if x == IrOp::Add as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a.wrapping_add(b)),
                    (_, Some(0)) => simplified_copy = Some(inst.lhs),
                    (Some(0), _) => simplified_copy = Some(inst.rhs),
                    _ => {}
                },
                x if x == IrOp::Sub as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a.wrapping_sub(b)),
                    (_, Some(0)) => simplified_copy = Some(inst.lhs),
                    _ if inst.lhs == inst.rhs => folded_const = Some(0),
                    _ => {}
                },
                x if x == IrOp::Mul as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a.wrapping_mul(b)),
                    (_, Some(0)) | (Some(0), _) => folded_const = Some(0),
                    (_, Some(1)) => simplified_copy = Some(inst.lhs),
                    (Some(1), _) => simplified_copy = Some(inst.rhs),
                    (_, Some(-1)) => {
                        inst = IrInst::new(IrOp::Neg, inst.dst, inst.lhs, 0, 0);
                    }
                    (Some(-1), _) => {
                        inst = IrInst::new(IrOp::Neg, inst.dst, inst.rhs, 0, 0);
                    }
                    (_, Some(c))
                        if c > 1
                            && (c as u64).is_power_of_two()
                            && next_reg < MAX_TRACKED_REGS =>
                    {
                        emit_mul_shift = Some((inst.lhs, (c as u64).trailing_zeros() as i64));
                    }
                    (Some(c), _)
                        if c > 1
                            && (c as u64).is_power_of_two()
                            && next_reg < MAX_TRACKED_REGS =>
                    {
                        emit_mul_shift = Some((inst.rhs, (c as u64).trailing_zeros() as i64));
                    }
                    _ => {}
                },
                x if x == IrOp::Div as u16 => match (cl, cr) {
                    (Some(a), Some(b)) if b != 0 && !(a == i64::MIN && b == -1) => {
                        folded_const = Some(a / b);
                    }
                    (_, Some(1)) => simplified_copy = Some(inst.lhs),
                    _ => {}
                },
                x if x == IrOp::Rem as u16 => match (cl, cr) {
                    (Some(a), Some(b)) if b != 0 && !(a == i64::MIN && b == -1) => {
                        folded_const = Some(a % b);
                    }
                    (_, Some(1)) => folded_const = Some(0),
                    _ => {}
                },
                x if x == IrOp::BitAnd as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a & b),
                    (_, Some(0)) | (Some(0), _) => folded_const = Some(0),
                    (_, Some(-1)) => simplified_copy = Some(inst.lhs),
                    (Some(-1), _) => simplified_copy = Some(inst.rhs),
                    _ if inst.lhs == inst.rhs => simplified_copy = Some(inst.lhs),
                    _ => {}
                },
                x if x == IrOp::BitOr as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a | b),
                    (_, Some(0)) => simplified_copy = Some(inst.lhs),
                    (Some(0), _) => simplified_copy = Some(inst.rhs),
                    (_, Some(-1)) | (Some(-1), _) => folded_const = Some(-1),
                    _ if inst.lhs == inst.rhs => simplified_copy = Some(inst.lhs),
                    _ => {}
                },
                x if x == IrOp::BitXor as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a ^ b),
                    (_, Some(0)) => simplified_copy = Some(inst.lhs),
                    (Some(0), _) => simplified_copy = Some(inst.rhs),
                    _ if inst.lhs == inst.rhs => folded_const = Some(0),
                    _ => {}
                },
                x if x == IrOp::Shl as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a.wrapping_shl((b as u32) & 63)),
                    (_, Some(b)) if (b & 63) == 0 => simplified_copy = Some(inst.lhs),
                    (Some(0), _) => folded_const = Some(0),
                    _ => {}
                },
                x if x == IrOp::Shr as u16 => match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a.wrapping_shr((b as u32) & 63)),
                    (_, Some(b)) if (b & 63) == 0 => simplified_copy = Some(inst.lhs),
                    (Some(0), _) => folded_const = Some(0),
                    _ => {}
                },
                x if x >= IrOp::CmpEq as u16 && x <= IrOp::CmpGe as u16 => {
                    if let (Some(a), Some(b)) = (cl, cr) {
                        let cond = match x {
                            o if o == IrOp::CmpEq as u16 => a == b,
                            o if o == IrOp::CmpNe as u16 => a != b,
                            o if o == IrOp::CmpLt as u16 => a < b,
                            o if o == IrOp::CmpLe as u16 => a <= b,
                            o if o == IrOp::CmpGt as u16 => a > b,
                            _ => a >= b,
                        };
                        folded_const = Some(cond as i64);
                    }
                }
                _ => {}
            }

            if let Some(val) = folded_const {
                let dst = inst.dst;
                invalidate_reg(dst, &mut const_val, &mut copy_of);
                if (dst as usize) < const_val.len() {
                    const_val[dst as usize] = Some(val);
                }
                func_insts.push(IrInst::new(IrOp::ConstI64, dst, 0, 0, val));
            } else if let Some(src_reg) = simplified_copy {
                let dst = inst.dst;
                if dst == src_reg {
                    continue;
                }
                invalidate_reg(dst, &mut const_val, &mut copy_of);
                if (dst as usize) < copy_of.len() {
                    copy_of[dst as usize] = Some(src_reg);
                }
                func_insts.push(IrInst::new(IrOp::Copy, dst, src_reg, 0, 0));
            } else if let Some((var_reg, shift_amt)) = emit_mul_shift {
                let dst = inst.dst;
                let shift_reg = next_reg as u16;
                next_reg += 1;
                const_val.push(Some(shift_amt));
                copy_of.push(None);
                invalidate_reg(dst, &mut const_val, &mut copy_of);
                func_insts.push(IrInst::new(IrOp::ConstI64, shift_reg, 0, 0, shift_amt));
                func_insts.push(IrInst::new(IrOp::Shl, dst, var_reg, shift_reg, 0));
            } else {
                invalidate_reg(inst.dst, &mut const_val, &mut copy_of);
                func_insts.push(inst);
            }
        }

        // Dead-instruction elimination (DCE): iterate to fixed point so chained dead defs vanish.
        loop {
            use_count.clear();
            use_count.resize(next_reg, 0);
            for inst in &func_insts {
                match inst.op {
                    x if x == IrOp::Nop as u16
                        || x == IrOp::ConstI64 as u16
                        || x == IrOp::Label as u16
                        || x == IrOp::Jmp as u16
                        || x == IrOp::Param as u16
                        || x == IrOp::Call as u16
                        || x == IrOp::StackAddr as u16
                        || x == IrOp::CallExtern as u16
                        || x == IrOp::GlobalAddr as u16 => {}
                    x if x == IrOp::Copy as u16
                        || x == IrOp::Neg as u16
                        || x == IrOp::BrIfZero as u16
                        || x == IrOp::Ret as u16
                        || x == IrOp::Arg as u16
                        || x == IrOp::Load8 as u16
                        || x == IrOp::Load32 as u16
                        || x == IrOp::I64ToF64 as u16
                        || x == IrOp::F64ToI64 as u16
                        || x == IrOp::CallIndirect as u16 =>
                    {
                        if (inst.lhs as usize) < use_count.len() {
                            use_count[inst.lhs as usize] =
                                use_count[inst.lhs as usize].saturating_add(1);
                        }
                    }
                    x if (x >= IrOp::Add as u16 && x <= IrOp::Shr as u16)
                        || (x >= IrOp::CmpEq as u16 && x <= IrOp::CmpGe as u16)
                        || x == IrOp::Load64 as u16
                        || x == IrOp::Store8 as u16
                        || x == IrOp::Store32 as u16
                        || (x >= IrOp::FAdd64 as u16 && x <= IrOp::FDiv64 as u16)
                        || x == IrOp::FCmpLt64 as u16 =>
                    {
                        if (inst.lhs as usize) < use_count.len() {
                            use_count[inst.lhs as usize] =
                                use_count[inst.lhs as usize].saturating_add(1);
                        }
                        if (inst.rhs as usize) < use_count.len() {
                            use_count[inst.rhs as usize] =
                                use_count[inst.rhs as usize].saturating_add(1);
                        }
                    }
                    x if x == IrOp::Store64 as u16 => {
                        if (inst.lhs as usize) < use_count.len() {
                            use_count[inst.lhs as usize] =
                                use_count[inst.lhs as usize].saturating_add(1);
                        }
                        if (inst.rhs as usize) < use_count.len() {
                            use_count[inst.rhs as usize] =
                                use_count[inst.rhs as usize].saturating_add(1);
                        }
                        if (inst.dst as usize) < use_count.len() {
                            use_count[inst.dst as usize] =
                                use_count[inst.dst as usize].saturating_add(1);
                        }
                    }
                    _ => {}
                }
            }

            let mut changed = false;
            for inst in &mut func_insts {
                let is_pure = matches!(
                    inst.op,
                    x if x == IrOp::ConstI64 as u16
                        || x == IrOp::Copy as u16
                        || x == IrOp::Add as u16
                        || x == IrOp::Sub as u16
                        || x == IrOp::Mul as u16
                        || (x >= IrOp::BitAnd as u16 && x <= IrOp::CmpGe as u16)
                        || (x >= IrOp::FAdd64 as u16 && x <= IrOp::FCmpLt64 as u16)
                );
                if is_pure
                    && (inst.dst as usize) < use_count.len()
                    && use_count[inst.dst as usize] == 0
                {
                    *inst = IrInst::new(IrOp::Nop, 0, 0, 0, 0);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Compact instructions (skip Nops) and update IrFuncHeader
        let new_offset = new_insts.len() as u32;
        for inst in &func_insts {
            if inst.op != IrOp::Nop as u16 {
                new_insts.push(*inst);
            }
        }
        func.inst_offset = new_offset;
        func.inst_count = (new_insts.len() as u32) - new_offset;
        func.reg_count = next_reg.min(u16::MAX as usize) as u32;
    }

    module.insts = new_insts;
}

/// Emit real x86-64 machine code for a single flat IR function, returning
/// emitted bytes, intra-module `CallReloc` sites, and external/data `CodeReloc`
/// sites (all relative to offset 0).
fn emit_function_x86_64_full(
    func: &IrFuncHeader,
    insts: &[IrInst],
    abi: TargetAbi,
) -> Result<(Vec<u8>, Vec<CallReloc>, Vec<CodeReloc>), String> {
    let ra = RegAlloc::build(func, insts, abi);
    let mut out = Vec::with_capacity(insts.len() * 14 + 64);

    // Prologue: push rbp; mov rbp, rsp; push saved_regs...; sub rsp, sub_rsp
    out.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
    for i in 0..ra.n_saved {
        emit_push(&mut out, ra.saved_regs[i]);
    }
    if ra.sub_rsp > 0 {
        if ra.sub_rsp <= 127 {
            out.extend_from_slice(&[0x48, 0x83, 0xEC, ra.sub_rsp as u8]);
        } else {
            out.extend_from_slice(&[0x48, 0x81, 0xEC]);
            out.extend_from_slice(&ra.sub_rsp.to_le_bytes());
        }
    }

    let mut label_pos = [0usize; MAX_LABELS];
    let mut fixups: Vec<(usize, usize)> = Vec::new(); // (patch_offset, label_id)
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut code_relocs: Vec<CodeReloc> = Vec::new();
    let mut rax_vreg: i32 = -1;
    let mut has_folded_imm = false;
    let mut folded_imm: i64 = 0;

    let mut k = 0usize;
    while k < insts.len() {
        let inst = insts[k];
        if !has_folded_imm && is_foldable_const(insts, k, &ra.reg_uses) {
            has_folded_imm = true;
            folded_imm = inst.imm;
            k += 1;
            continue;
        }
        let use_imm = has_folded_imm;
        let imm_val = folded_imm;
        has_folded_imm = false;

        match inst.op {
            x if x == IrOp::Nop as u16 => {}
            x if x == IrOp::Param as u16 => {
                if inst.imm < 0 || inst.imm >= 16 {
                    return Err(format!("param index {} out of range 0..16", inst.imm));
                }
                let reg_arg: Option<u8> = match (abi, inst.imm) {
                    (TargetAbi::Win64, 0) => Some(1), // rcx
                    (TargetAbi::Win64, 1) => Some(2), // rdx
                    (TargetAbi::Win64, 2) => Some(8), // r8
                    (TargetAbi::Win64, 3) => Some(9), // r9
                    (TargetAbi::SysV, 0) => Some(7),  // rdi
                    (TargetAbi::SysV, 1) => Some(6),  // rsi
                    (TargetAbi::SysV, 2) => Some(2),  // rdx
                    (TargetAbi::SysV, 3) => Some(1),  // rcx
                    (TargetAbi::SysV, 4) => Some(8),  // r8
                    (TargetAbi::SysV, 5) => Some(9),  // r9
                    _ => None,
                };
                if let Some(src_reg) = reg_arg {
                    ra.emit_store(&mut out, inst.dst, src_reg);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    let disp = if abi == TargetAbi::Win64 {
                        48 + ((inst.imm as i32) - 4) * 8
                    } else {
                        16 + ((inst.imm as i32) - 6) * 8
                    };
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        emit_rbp_mem(&mut out, 0x8B, pd as u8, disp);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        emit_rbp_mem(&mut out, 0x8B, 0, disp);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == IrOp::Arg as u16 => {
                if inst.imm < 0 || inst.imm >= 16 {
                    return Err(format!("arg index {} out of range 0..16", inst.imm));
                }
                let reg_arg: Option<u8> = match (abi, inst.imm) {
                    (TargetAbi::Win64, 0) => Some(1), // rcx
                    (TargetAbi::Win64, 1) => Some(2), // rdx
                    (TargetAbi::Win64, 2) => Some(8), // r8
                    (TargetAbi::Win64, 3) => Some(9), // r9
                    (TargetAbi::SysV, 0) => Some(7),  // rdi
                    (TargetAbi::SysV, 1) => Some(6),  // rsi
                    (TargetAbi::SysV, 2) => Some(2),  // rdx
                    (TargetAbi::SysV, 3) => Some(1),  // rcx
                    (TargetAbi::SysV, 4) => Some(8),  // r8
                    (TargetAbi::SysV, 5) => Some(9),  // r9
                    _ => None,
                };
                if let Some(dst_reg) = reg_arg {
                    ra.emit_load(&mut out, dst_reg, inst.lhs, &mut rax_vreg);
                } else {
                    let disp = if abi == TargetAbi::Win64 {
                        32 + ((inst.imm as i32) - 4) * 8
                    } else {
                        ((inst.imm as i32) - 6) * 8
                    };
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    emit_rsp_store_rax(&mut out, disp);
                }
            }
            x if x == IrOp::Call as u16 => {
                out.push(0xE8); // call rel32
                let patch_pos = out.len() as u32;
                out.extend_from_slice(&[0, 0, 0, 0]);
                call_relocs.push(CallReloc {
                    patch_offset: patch_pos,
                    target_func: inst.imm as u32,
                });
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::StackAddr as u16 => {
                if inst.imm < 0 {
                    return Err(format!("negative StackAddr offset {}", inst.imm));
                }
                let disp = ra.alloca_base_disp + (inst.imm as i32);
                let pd = ra.phys(inst.dst);
                if pd >= 0 {
                    emit_rbp_mem(&mut out, 0x8D, pd as u8, disp);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    emit_rbp_mem(&mut out, 0x8D, 0, disp);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == IrOp::CallExtern as u16 => {
                if inst.imm < 0 {
                    return Err(format!("negative CallExtern symbol index {}", inst.imm));
                }
                out.push(0xE8); // call rel32
                let disp_pos = out.len() as u32;
                out.extend_from_slice(&[0, 0, 0, 0]);
                code_relocs.push(CodeReloc {
                    code_offset: disp_pos,
                    symbol_idx: inst.imm as u32,
                    kind: RelocKind::CallRel32 as u32,
                });
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::GlobalAddr as u16 => {
                if inst.imm < 0 {
                    return Err(format!("negative GlobalAddr symbol index {}", inst.imm));
                }
                out.extend_from_slice(&[0x48, 0x8D, 0x05]); // lea rax, [rip + disp32]
                let disp_pos = out.len() as u32;
                out.extend_from_slice(&[0, 0, 0, 0]);
                code_relocs.push(CodeReloc {
                    code_offset: disp_pos,
                    symbol_idx: inst.imm as u32,
                    kind: RelocKind::RipRel32 as u32,
                });
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::CallIndirect as u16 => {
                ra.emit_load(&mut out, 10, inst.lhs, &mut rax_vreg); // r10
                out.extend_from_slice(&[0x41, 0xFF, 0xD2]); // call r10
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Load64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8]); // mov rax, [rax + rcx*8]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Store64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x8D, 0x04, 0xC8]); // lea rax, [rax + rcx*8]
                rax_vreg = -1;
                ra.emit_load(&mut out, 1, inst.dst, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
            }
            x if x == IrOp::Load8 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[0x0F, 0xB6, 0x00]); // movzx eax, byte ptr [rax]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Store8 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x88, 0x08]); // mov byte ptr [rax], cl
            }
            x if x == IrOp::Load32 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[0x8B, 0x00]); // mov eax, dword ptr [rax]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Store32 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x89, 0x08]); // mov dword ptr [rax], ecx
            }
            x if x == IrOp::FAdd64 as u16
                || x == IrOp::FSub64 as u16
                || x == IrOp::FMul64 as u16
                || x == IrOp::FDiv64 as u16 =>
            {
                let sse_op: u8 = match x {
                    o if o == IrOp::FAdd64 as u16 => 0x58, // addsd
                    o if o == IrOp::FSub64 as u16 => 0x5C, // subsd
                    o if o == IrOp::FMul64 as u16 => 0x59, // mulsd
                    _ => 0x5E,                             // divsd
                };
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
                    0xF2, 0x0F, sse_op, 0xC1,     // {add,sub,mul,div}sd xmm0, xmm1
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::I64ToF64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0xF2, 0x48, 0x0F, 0x2A, 0xC0, // cvtsi2sd xmm0, rax
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::F64ToI64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0xF2, 0x48, 0x0F, 0x2C, 0xC0, // cvttsd2si rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::FCmpLt64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
                    0x31, 0xC0,                   // xor eax, eax
                    0x66, 0x0F, 0x2E, 0xC8,       // ucomisd xmm1, xmm0
                    0x0F, 0x97, 0xC0,             // seta al (true iff xmm1 > xmm0 && !NaN)
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::ConstI64 as u16 => {
                let pd = ra.phys(inst.dst);
                if pd >= 0 {
                    emit_mov_imm64_reg(&mut out, pd as u8, inst.imm);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else if (-0x8000_0000..=0x7FFF_FFFF).contains(&inst.imm) {
                    emit_rbp_mem(&mut out, 0xC7, 0, ra.spill_disp(inst.dst));
                    out.extend_from_slice(&(inst.imm as i32).to_le_bytes());
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    emit_mov_imm64_reg(&mut out, 0, inst.imm);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == IrOp::Copy as u16 => {
                if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    let pl = ra.phys(inst.lhs);
                    if rax_vreg == inst.lhs as i32 {
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    } else if pd >= 0 && pl >= 0 {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 {
                        emit_rbp_mem(&mut out, 0x8B, pd as u8, ra.spill_disp(inst.lhs));
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pl >= 0 {
                        emit_rbp_mem(&mut out, 0x89, pl as u8, ra.spill_disp(inst.dst));
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == IrOp::Add as u16
                || x == IrOp::Sub as u16
                || x == IrOp::BitAnd as u16
                || x == IrOp::BitOr as u16
                || x == IrOp::BitXor as u16 =>
            {
                let (op_mr, op_rm, imm_ext, is_comm): (u8, u8, u8, bool) = match x {
                    o if o == IrOp::Add as u16 => (0x01, 0x03, 0, true),
                    o if o == IrOp::Sub as u16 => (0x29, 0x2B, 5, false),
                    o if o == IrOp::BitAnd as u16 => (0x21, 0x23, 4, true),
                    o if o == IrOp::BitOr as u16 => (0x09, 0x0B, 1, true),
                    _ => (0x31, 0x33, 6, true), // BitXor
                };
                let pd = ra.phys(inst.dst);
                if use_imm {
                    if inst.dst == inst.lhs && pd >= 0 {
                        emit_alu_imm(&mut out, pd as u8, imm_ext, imm_val as i32);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_alu_imm(&mut out, 0, imm_ext, imm_val as i32);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                } else {
                    let mut lhs = inst.lhs;
                    let mut rhs = inst.rhs;
                    if inst.dst == lhs && pd >= 0 {
                        let pr = ra.phys(rhs);
                        if pr >= 0 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, 0);
                        } else {
                            emit_rbp_mem(&mut out, op_rm, pd as u8, ra.spill_disp(rhs));
                        }
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        if is_comm && rax_vreg == rhs as i32 && rax_vreg != lhs as i32 {
                            core::mem::swap(&mut lhs, &mut rhs);
                        }
                        ra.emit_load(&mut out, 0, lhs, &mut rax_vreg);
                        let pr = ra.phys(rhs);
                        if pr >= 0 {
                            emit_alu_rr(&mut out, op_mr, 0, pr as u8);
                        } else {
                            emit_rbp_mem(&mut out, op_rm, 0, ra.spill_disp(rhs));
                        }
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == IrOp::Mul as u16 => {
                let pd = ra.phys(inst.dst);
                if use_imm {
                    if inst.dst == inst.lhs && pd >= 0 {
                        emit_imul_imm(&mut out, pd as u8, pd as u8, imm_val as i32);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        let pl = ra.phys(inst.lhs);
                        if pd >= 0 && pl >= 0 {
                            emit_imul_imm(&mut out, pd as u8, pl as u8, imm_val as i32);
                            if rax_vreg == inst.dst as i32 {
                                rax_vreg = -1;
                            }
                        } else {
                            ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                            emit_imul_imm(&mut out, 0, 0, imm_val as i32);
                            ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                        }
                    }
                } else {
                    let mut lhs = inst.lhs;
                    let mut rhs = inst.rhs;
                    if inst.dst == lhs && pd >= 0 {
                        let pr = ra.phys(rhs);
                        if pr >= 0 {
                            emit_imul_rr(&mut out, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_imul_rr(&mut out, pd as u8, 0);
                        } else {
                            emit_imul_rm_rbp(&mut out, pd as u8, ra.spill_disp(rhs));
                        }
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        if rax_vreg == rhs as i32 && rax_vreg != lhs as i32 {
                            core::mem::swap(&mut lhs, &mut rhs);
                        }
                        ra.emit_load(&mut out, 0, lhs, &mut rax_vreg);
                        let pr = ra.phys(rhs);
                        if pr >= 0 {
                            emit_imul_rr(&mut out, 0, pr as u8);
                        } else {
                            emit_imul_rm_rbp(&mut out, 0, ra.spill_disp(rhs));
                        }
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == IrOp::Div as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Rem as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                rax_vreg = -1;
                ra.emit_store(&mut out, inst.dst, 2); // rdx
            }
            x if x == IrOp::Shl as u16 || x == IrOp::Shr as u16 => {
                let ext: u8 = if x == IrOp::Shl as u16 { 0xE0 } else { 0xF8 };
                let pd = ra.phys(inst.dst);
                if use_imm {
                    if inst.dst == inst.lhs && pd >= 0 {
                        emit_shift_imm(&mut out, pd as u8, ext, imm_val as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_shift_imm(&mut out, 0, ext, imm_val as u8);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                } else if inst.dst == inst.lhs && pd >= 0 {
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    let p = pd as u8;
                    let rex = 0x48 | ((p >> 3) & 1);
                    out.extend_from_slice(&[rex, 0xD3, ext | (p & 7)]);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0xD3, ext]);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == IrOp::Neg as u16 => {
                let pd = ra.phys(inst.dst);
                if inst.dst == inst.lhs && pd >= 0 {
                    let p = pd as u8;
                    let rex = 0x48 | ((p >> 3) & 1);
                    out.extend_from_slice(&[rex, 0xF7, 0xD8 | (p & 7)]);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x >= IrOp::CmpEq as u16 && x <= IrOp::CmpGe as u16 => {
                let setcc: u8 = match x {
                    o if o == IrOp::CmpEq as u16 => 0x94,
                    o if o == IrOp::CmpNe as u16 => 0x95,
                    o if o == IrOp::CmpLt as u16 => 0x9C,
                    o if o == IrOp::CmpLe as u16 => 0x9E,
                    o if o == IrOp::CmpGt as u16 => 0x9F,
                    _ => 0x9D, // CmpGe
                };
                let pl = ra.phys(inst.lhs);
                if use_imm {
                    if pl >= 0 {
                        emit_alu_imm(&mut out, pl as u8, 7, imm_val as i32);
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_alu_imm(&mut out, 0, 7, imm_val as i32);
                    }
                } else {
                    let pr = ra.phys(inst.rhs);
                    if pl >= 0 {
                        if pr >= 0 {
                            emit_alu_rr(&mut out, 0x39, pl as u8, pr as u8);
                        } else if rax_vreg == inst.rhs as i32 {
                            emit_alu_rr(&mut out, 0x39, pl as u8, 0);
                        } else {
                            emit_rbp_mem(&mut out, 0x3B, pl as u8, ra.spill_disp(inst.rhs));
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        if pr >= 0 {
                            emit_alu_rr(&mut out, 0x39, 0, pr as u8);
                        } else {
                            emit_rbp_mem(&mut out, 0x3B, 0, ra.spill_disp(inst.rhs));
                        }
                    }
                }
                // Fuse Cmp* + BrIfZero when cmp result is single-use
                if k + 1 < insts.len()
                    && insts[k + 1].op == IrOp::BrIfZero as u16
                    && insts[k + 1].lhs == inst.dst
                    && (inst.dst as usize) < MAX_TRACKED_REGS
                    && ra.reg_uses[inst.dst as usize] == 2
                {
                    let br_imm = insts[k + 1].imm;
                    if br_imm < 0 || (br_imm as usize) >= MAX_LABELS {
                        return Err("label id out of range".into());
                    }
                    if fixups.len() >= MAX_FIXUPS {
                        return Err("too many branch fixups".into());
                    }
                    let inv_jcc = (setcc - 0x10) ^ 1;
                    out.extend_from_slice(&[0x0F, inv_jcc]);
                    let patch = out.len();
                    out.extend_from_slice(&[0, 0, 0, 0]);
                    fixups.push((patch, br_imm as usize));
                    k += 2;
                    continue;
                }
                // setcc al; movzx eax, al (zero-extends to rax)
                out.extend_from_slice(&[0x0F, setcc, 0xC0, 0x0F, 0xB6, 0xC0]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Label as u16 => {
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("too many labels".into());
                }
                let id = inst.imm as usize;
                label_pos[id] = out.len();
                rax_vreg = -1;
            }
            x if x == IrOp::Jmp as u16 => {
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("label id out of range".into());
                }
                if fixups.len() >= MAX_FIXUPS {
                    return Err("too many branch fixups".into());
                }
                let id = inst.imm as usize;
                out.push(0xE9); // jmp rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id));
                rax_vreg = -1;
            }
            x if x == IrOp::BrIfZero as u16 => {
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("label id out of range".into());
                }
                if fixups.len() >= MAX_FIXUPS {
                    return Err("too many branch fixups".into());
                }
                let id = inst.imm as usize;
                let pl = ra.phys(inst.lhs);
                if pl >= 0 {
                    emit_alu_rr(&mut out, 0x85, pl as u8, pl as u8); // test pl, pl
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                }
                out.extend_from_slice(&[0x0F, 0x84]); // je rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id));
            }
            x if x == IrOp::Ret as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                if ra.sub_rsp > 0 {
                    if ra.n_saved == 0 {
                        out.extend_from_slice(&[0x48, 0x89, 0xEC]); // mov rsp, rbp
                    } else {
                        let disp = -((ra.n_saved as i8) * 8);
                        out.extend_from_slice(&[0x48, 0x8D, 0x65, disp as u8]); // lea rsp, [rbp - n_saved*8]
                    }
                }
                for i in (0..ra.n_saved).rev() {
                    emit_pop(&mut out, ra.saved_regs[i]);
                }
                out.extend_from_slice(&[0x5D, 0xC3]); // pop rbp; ret
                rax_vreg = -1;
            }
            other => return Err(format!("unsupported IrOp {other}")),
        }
        k += 1;
    }

    for (patch, lbl) in fixups {
        let target = label_pos[lbl] as i64;
        let next_ip = (patch + 4) as i64;
        let rel = (target - next_ip) as i32;
        out[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
    }

    Ok((out, call_relocs, code_relocs))
}

/// Emit real x86-64 machine code for a single flat IR function, returning both
/// the emitted bytes and any intra-module `CallReloc` sites (relative to offset 0).
pub fn emit_function_x86_64_with_relocs(
    func: &IrFuncHeader,
    insts: &[IrInst],
    abi: TargetAbi,
) -> Result<(Vec<u8>, Vec<CallReloc>), String> {
    emit_function_x86_64_full(func, insts, abi).map(|(bytes, calls, _)| (bytes, calls))
}

/// Emit real x86-64 machine code for a single flat IR function.
pub fn emit_function_x86_64(
    func: &IrFuncHeader,
    insts: &[IrInst],
    abi: TargetAbi,
) -> Result<Vec<u8>, String> {
    emit_function_x86_64_with_relocs(func, insts, abi).map(|(bytes, _)| bytes)
}

/// Compile every function in an `IrModule` on the CPU oracle and resolve all
/// intra-module `call rel32` fixups.
pub fn codegen_module_cpu(module: &IrModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    let mut code = Vec::with_capacity(module.insts.len() * 24 + module.funcs.len() * 64);
    let mut metas = Vec::with_capacity(module.funcs.len());
    let mut all_relocs: Vec<CallReloc> = Vec::new();
    let mut all_code_relocs: Vec<CodeReloc> = Vec::new();

    for f in &module.funcs {
        // Align each function to 16 bytes
        while (code.len() & 15) != 0 {
            code.push(0xCC);
        }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        let (bytes, relocs, code_relocs) = emit_function_x86_64_full(f, slice, abi)?;
        let len = bytes.len() as u32;
        code.extend_from_slice(&bytes);
        metas.push(CodegenFuncMeta {
            code_offset: start,
            code_len: len,
            status: 0,
            reserved: 0,
        });
        for r in relocs {
            all_relocs.push(CallReloc {
                patch_offset: start + r.patch_offset,
                target_func: r.target_func,
            });
        }
        for r in code_relocs {
            all_code_relocs.push(CodeReloc {
                code_offset: start + r.code_offset,
                symbol_idx: r.symbol_idx,
                kind: r.kind,
            });
        }
    }

    for r in all_relocs {
        let target_idx = r.target_func as usize;
        if target_idx >= metas.len() {
            return Err(format!("call target func index {target_idx} out of bounds"));
        }
        let target_off = metas[target_idx].code_offset as i64;
        let patch_pos = r.patch_offset as usize;
        let rel = (target_off - (patch_pos as i64 + 4)) as i32;
        code[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    Ok(CodegenResult {
        abi,
        func_names: module.func_names.clone(),
        metas,
        code,
        extern_symbols: module.extern_symbols.clone(),
        data_symbols: module.data_symbols.clone(),
        relocs: all_code_relocs,
    })
}

/// Write a valid relocatable Windows x64 COFF `.obj` file with `.text`,
/// optional `.rdata` constant data section, `.text` relocations (`IMAGE_REL_AMD64_REL32`),
/// symbol table, and string table.
pub fn write_coff_x64(res: &CodegenResult) -> Vec<u8> {
    let has_rdata = !res.data_symbols.is_empty();
    let num_sections: u16 = if has_rdata { 2 } else { 1 };

    // Pack .rdata section with per-symbol alignment
    let mut rdata_buf: Vec<u8> = Vec::new();
    let mut rdata_offsets: HashMap<&str, u32> = HashMap::new();
    let mut rdata_max_align: u32 = 16;
    if has_rdata {
        for ds in &res.data_symbols {
            let align = ds.align.max(1) as usize;
            if ds.align > rdata_max_align {
                rdata_max_align = ds.align;
            }
            let rem = rdata_buf.len() % align;
            if rem != 0 {
                rdata_buf.resize(rdata_buf.len() + (align - rem), 0);
            }
            let off = rdata_buf.len() as u32;
            rdata_offsets.insert(ds.name.as_str(), off);
            rdata_buf.extend_from_slice(&ds.bytes);
        }
    }

    let mut str_table = vec![0u8; 4]; // length placeholder
    let mut syms: Vec<u8> = Vec::with_capacity((res.func_names.len() + res.extern_symbols.len()) * 18);
    let mut sym_count: u32 = 0;
    let mut sym_map: HashMap<&str, u32> = HashMap::new();

    let push_sym = |syms: &mut Vec<u8>,
                    str_table: &mut Vec<u8>,
                    sym_count: &mut u32,
                    name: &str,
                    value: u32,
                    section_number: i16,
                    sym_type: u16,
                    storage_class: u8|
     -> u32 {
        let idx = *sym_count;
        *sym_count += 1;
        let mut sym = [0u8; 18];
        let nb = name.as_bytes();
        if nb.len() <= 8 {
            sym[..nb.len()].copy_from_slice(nb);
        } else {
            let off = str_table.len() as u32;
            str_table.extend_from_slice(nb);
            str_table.push(0);
            sym[4..8].copy_from_slice(&off.to_le_bytes());
        }
        sym[8..12].copy_from_slice(&value.to_le_bytes());
        sym[12..14].copy_from_slice(&section_number.to_le_bytes());
        sym[14..16].copy_from_slice(&sym_type.to_le_bytes());
        sym[16] = storage_class;
        syms.extend_from_slice(&sym);
        idx
    };

    // 1. All defined functions in .text (SectionNumber = 1, Type = 0x20, EXTERNAL = 2)
    for (i, name) in res.func_names.iter().enumerate() {
        let idx = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            name,
            res.metas[i].code_offset,
            1,
            0x20,
            2,
        );
        sym_map.insert(name.as_str(), idx);
    }

    // 2. Symbols referenced by CallExtern / GlobalAddr
    let mut extern_sym_indices: Vec<u32> = Vec::with_capacity(res.extern_symbols.len());
    for name in &res.extern_symbols {
        if let Some(&existing) = sym_map.get(name.as_str()) {
            extern_sym_indices.push(existing);
        } else if let Some(&off) = rdata_offsets.get(name.as_str()) {
            // Module-local .rdata symbol (SectionNumber = 2, STATIC = 3)
            let idx = push_sym(&mut syms, &mut str_table, &mut sym_count, name, off, 2, 0, 3);
            sym_map.insert(name.as_str(), idx);
            extern_sym_indices.push(idx);
        } else {
            // Undefined external symbol (SectionNumber = 0, EXTERNAL = 2)
            let idx = push_sym(&mut syms, &mut str_table, &mut sym_count, name, 0, 0, 0, 2);
            sym_map.insert(name.as_str(), idx);
            extern_sym_indices.push(idx);
        }
    }

    let st_len = str_table.len() as u32;
    str_table[0..4].copy_from_slice(&st_len.to_le_bytes());

    // Build .text relocations (10 bytes each: IMAGE_RELOCATION)
    let mut reloc_entries: Vec<(u32, u32, u16)> = Vec::with_capacity(res.relocs.len());
    for r in &res.relocs {
        if let Some(&sym_idx) = extern_sym_indices.get(r.symbol_idx as usize) {
            // IMAGE_REL_AMD64_REL32 (0x0004) handles both CallRel32 and RipRel32
            reloc_entries.push((r.code_offset, sym_idx, 0x0004u16));
        }
    }
    let reloc_ovfl = reloc_entries.len() > 0xFFFF;
    let total_reloc_records = if reloc_ovfl {
        reloc_entries.len() + 1
    } else {
        reloc_entries.len()
    };
    let reloc_bytes_len = (total_reloc_records * 10) as u32;

    let text_len = res.code.len() as u32;
    let rdata_len = rdata_buf.len() as u32;
    let header_size = 20u32;
    let sec_hdr_size = 40u32 * (num_sections as u32);
    let text_raw_ptr = header_size + sec_hdr_size;
    let text_reloc_ptr = if reloc_entries.is_empty() {
        0u32
    } else {
        text_raw_ptr + text_len
    };
    let after_text_and_relocs = text_raw_ptr + text_len + reloc_bytes_len;
    let rdata_raw_ptr = if has_rdata && rdata_len > 0 {
        (after_text_and_relocs + 15) & !15
    } else {
        0u32
    };
    let sym_table_ptr = if has_rdata && rdata_len > 0 {
        rdata_raw_ptr + rdata_len
    } else {
        after_text_and_relocs
    };

    let mut text_chars: u32 = 0x6050_0020; // CNT_CODE | ALIGN_16 | MEM_EXEC | MEM_READ
    let text_num_relocs: u16 = if reloc_ovfl {
        text_chars |= 0x0100_0000; // IMAGE_SCN_LNK_NRELOC_OVFL
        0xFFFF
    } else {
        reloc_entries.len() as u16
    };

    // .rdata characteristics: CNT_INITIALIZED_DATA | MEM_READ | ALIGN_N
    let rdata_align_flag: u32 = if rdata_max_align <= 16 {
        0x0050_0000 // ALIGN_16BYTES
    } else if rdata_max_align <= 32 {
        0x0060_0000 // ALIGN_32BYTES
    } else if rdata_max_align <= 64 {
        0x0070_0000 // ALIGN_64BYTES
    } else {
        0x0080_0000 // ALIGN_128BYTES
    };
    let rdata_chars: u32 = 0x4000_0040 | rdata_align_flag; // 0x4050_0040 for <= 16B align

    let mut out = Vec::with_capacity((sym_table_ptr as usize) + syms.len() + str_table.len());
    // COFF File Header (20 bytes)
    out.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    out.extend_from_slice(&num_sections.to_le_bytes()); // NumberOfSections
    out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    out.extend_from_slice(&sym_table_ptr.to_le_bytes());
    out.extend_from_slice(&sym_count.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
    out.extend_from_slice(&0u16.to_le_bytes()); // Characteristics

    // Section 1 Header: ".text" (40 bytes)
    out.extend_from_slice(b".text\0\0\0");
    out.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
    out.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
    out.extend_from_slice(&text_len.to_le_bytes()); // SizeOfRawData
    out.extend_from_slice(&text_raw_ptr.to_le_bytes());
    out.extend_from_slice(&text_reloc_ptr.to_le_bytes()); // PointerToRelocations
    out.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
    out.extend_from_slice(&text_num_relocs.to_le_bytes()); // NumberOfRelocations
    out.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
    out.extend_from_slice(&text_chars.to_le_bytes());

    // Section 2 Header (optional): ".rdata" (40 bytes)
    if has_rdata {
        out.extend_from_slice(b".rdata\0\0");
        out.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
        out.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
        out.extend_from_slice(&rdata_len.to_le_bytes()); // SizeOfRawData
        out.extend_from_slice(&rdata_raw_ptr.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // PointerToRelocations
        out.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
        out.extend_from_slice(&0u16.to_le_bytes()); // NumberOfRelocations
        out.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
        out.extend_from_slice(&rdata_chars.to_le_bytes());
    }

    // Raw .text payload
    out.extend_from_slice(&res.code);

    // .text relocations
    if reloc_ovfl {
        let ovfl_count = (reloc_entries.len() + 1) as u32;
        out.extend_from_slice(&ovfl_count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    for (vaddr, sym_idx, rtype) in reloc_entries {
        out.extend_from_slice(&vaddr.to_le_bytes());
        out.extend_from_slice(&sym_idx.to_le_bytes());
        out.extend_from_slice(&rtype.to_le_bytes());
    }

    // Raw .rdata payload (padded to rdata_raw_ptr)
    if has_rdata && rdata_len > 0 {
        while (out.len() as u32) < rdata_raw_ptr {
            out.push(0);
        }
        out.extend_from_slice(&rdata_buf);
    }

    // Symbol table + string table
    out.extend_from_slice(&syms);
    out.extend_from_slice(&str_table);
    out
}

/// Write a valid relocatable Linux x86-64 ELF64 `.o` object file containing
/// `.text`, optional `.rodata`, optional `.rela.text`, `.symtab`, `.strtab`,
/// and `.shstrtab`.
pub fn write_elf64_x86_64(res: &CodegenResult) -> Vec<u8> {
    let has_rodata = !res.data_symbols.is_empty();

    // Pack .rodata with per-symbol alignment
    let mut rodata_buf: Vec<u8> = Vec::new();
    let mut rodata_info: HashMap<&str, (u32, u64)> = HashMap::new(); // name -> (offset, size)
    let mut rodata_align: u64 = 16;
    if has_rodata {
        for ds in &res.data_symbols {
            let align = ds.align.max(1) as usize;
            if (align as u64) > rodata_align {
                rodata_align = align as u64;
            }
            let rem = rodata_buf.len() % align;
            if rem != 0 {
                rodata_buf.resize(rodata_buf.len() + (align - rem), 0);
            }
            let off = rodata_buf.len() as u32;
            rodata_info.insert(ds.name.as_str(), (off, ds.bytes.len() as u64));
            rodata_buf.extend_from_slice(&ds.bytes);
        }
    }

    let has_rela = !res.relocs.is_empty();

    // Assign section indices:
    // [0] NULL, [1] .text, [optional .rodata], [optional .rela.text], .symtab, .strtab, .shstrtab
    let mut next_shndx: u16 = 2;
    let rodata_shndx: Option<u16> = if has_rodata {
        let idx = next_shndx;
        next_shndx += 1;
        Some(idx)
    } else {
        None
    };
    let rela_shndx: Option<u16> = if has_rela {
        let idx = next_shndx;
        next_shndx += 1;
        Some(idx)
    } else {
        None
    };
    let symtab_shndx = next_shndx;
    let strtab_shndx = next_shndx + 1;
    let shstrtab_shndx = next_shndx + 2;
    let num_sections = shstrtab_shndx + 1;

    // Section header string table (.shstrtab)
    let mut shstrtab = vec![0u8];
    let sh_text_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_rodata_name = if has_rodata {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rodata\0");
        off
    } else {
        0
    };
    let sh_rela_name = if has_rela {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rela.text\0");
        off
    } else {
        0
    };
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    // Symbol string table (.strtab) + Symbol table (.symtab)
    // ELF64 invariant: ALL STB_LOCAL symbols MUST precede ALL STB_GLOBAL symbols,
    // and .symtab sh_info = index of first STB_GLOBAL symbol.
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity((res.func_names.len() + res.extern_symbols.len() + 1) * 24);
    let mut sym_count: u32 = 1; // Symbol 0 = STN_UNDEF
    symtab.extend_from_slice(&[0u8; 24]);

    let mut sym_map: HashMap<&str, u32> = HashMap::new();
    let func_name_set: HashMap<&str, usize> = res
        .func_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    let push_elf_sym = |symtab: &mut Vec<u8>,
                        strtab: &mut Vec<u8>,
                        sym_count: &mut u32,
                        name: &str,
                        st_info: u8,
                        st_shndx: u16,
                        st_value: u64,
                        st_size: u64|
     -> u32 {
        let idx = *sym_count;
        *sym_count += 1;
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&name_off.to_le_bytes()); // st_name
        symtab.push(st_info);
        symtab.push(0u8); // st_other: STV_DEFAULT
        symtab.extend_from_slice(&st_shndx.to_le_bytes());
        symtab.extend_from_slice(&st_value.to_le_bytes());
        symtab.extend_from_slice(&st_size.to_le_bytes());
        idx
    };

    // 1. STB_LOCAL symbols: module-local .rodata symbols referenced by extern_symbols
    if let Some(ro_idx) = rodata_shndx {
        for name in &res.extern_symbols {
            if !sym_map.contains_key(name.as_str())
                && !func_name_set.contains_key(name.as_str())
            {
                if let Some(&(off, sz)) = rodata_info.get(name.as_str()) {
                    // STB_LOCAL (0 << 4) | STT_OBJECT (1)
                    let idx = push_elf_sym(
                        &mut symtab,
                        &mut strtab,
                        &mut sym_count,
                        name,
                        1u8,
                        ro_idx,
                        off as u64,
                        sz,
                    );
                    sym_map.insert(name.as_str(), idx);
                }
            }
        }
    }

    let first_global_sym = sym_count;

    // 2. STB_GLOBAL defined .text function symbols
    for (i, name) in res.func_names.iter().enumerate() {
        let meta = res.metas[i];
        // STB_GLOBAL (1 << 4) | STT_FUNC (2)
        let idx = push_elf_sym(
            &mut symtab,
            &mut strtab,
            &mut sym_count,
            name,
            (1u8 << 4) | 2u8,
            1u16,
            meta.code_offset as u64,
            meta.code_len as u64,
        );
        sym_map.insert(name.as_str(), idx);
    }

    // 3. STB_GLOBAL undefined external symbols
    for name in &res.extern_symbols {
        if !sym_map.contains_key(name.as_str()) {
            // STB_GLOBAL (1 << 4) | STT_NOTYPE (0), SHN_UNDEF (0)
            let idx = push_elf_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                name,
                1u8 << 4,
                0u16,
                0u64,
                0u64,
            );
            sym_map.insert(name.as_str(), idx);
        }
    }

    // Build .rela.text payload (24 bytes per Elf64_Rela)
    let mut rela_buf: Vec<u8> = Vec::with_capacity(res.relocs.len() * 24);
    if has_rela {
        for r in &res.relocs {
            if let Some(name) = res.extern_symbols.get(r.symbol_idx as usize) {
                if let Some(&sym_idx) = sym_map.get(name.as_str()) {
                    let r_type: u64 = if r.kind == RelocKind::CallRel32 as u32 {
                        4 // R_X86_64_PLT32
                    } else {
                        2 // R_X86_64_PC32
                    };
                    let r_info: u64 = ((sym_idx as u64) << 32) | r_type;
                    rela_buf.extend_from_slice(&(r.code_offset as u64).to_le_bytes()); // r_offset
                    rela_buf.extend_from_slice(&r_info.to_le_bytes()); // r_info
                    rela_buf.extend_from_slice(&(-4i64).to_le_bytes()); // r_addend
                }
            }
        }
    }

    // Compute section file offsets
    let ehdr_size = 64u64;
    let text_off = ehdr_size; // 64 (16-byte aligned)
    let text_len = res.code.len() as u64;
    let mut cursor = text_off + text_len;

    let rodata_off = if has_rodata {
        let a = rodata_align.max(1);
        let rem = cursor % a;
        if rem != 0 {
            cursor += a - rem;
        }
        let off = cursor;
        cursor += rodata_buf.len() as u64;
        off
    } else {
        0
    };
    let rodata_len = rodata_buf.len() as u64;

    let rela_off = if has_rela {
        cursor = (cursor + 7) & !7;
        let off = cursor;
        cursor += rela_buf.len() as u64;
        off
    } else {
        0
    };
    let rela_len = rela_buf.len() as u64;

    let symtab_off = (cursor + 7) & !7;
    let symtab_len = symtab.len() as u64;

    let strtab_off = symtab_off + symtab_len;
    let strtab_len = strtab.len() as u64;

    let shstrtab_off = strtab_off + strtab_len;
    let shstrtab_len = shstrtab.len() as u64;

    let shoff = (shstrtab_off + shstrtab_len + 7) & !7;

    let mut out = Vec::with_capacity((shoff as usize) + (num_sections as usize) * 64);

    // ELF64 Header (64 bytes)
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        2,                      // ELFCLASS64
        1,                      // ELFDATA2LSB
        1,                      // EV_CURRENT
        0,                      // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    out.extend_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    out.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    out.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    out.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&num_sections.to_le_bytes()); // e_shnum
    out.extend_from_slice(&shstrtab_shndx.to_le_bytes()); // e_shstrndx

    // Section payloads
    out.extend_from_slice(&res.code);
    if has_rodata {
        while (out.len() as u64) < rodata_off {
            out.push(0);
        }
        out.extend_from_slice(&rodata_buf);
    }
    if has_rela {
        while (out.len() as u64) < rela_off {
            out.push(0);
        }
        out.extend_from_slice(&rela_buf);
    }
    while (out.len() as u64) < symtab_off {
        out.push(0);
    }
    out.extend_from_slice(&symtab);
    out.extend_from_slice(&strtab);
    out.extend_from_slice(&shstrtab);
    while (out.len() as u64) < shoff {
        out.push(0);
    }

    // Helper to append a 64-byte Elf64_Shdr
    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     sh_type: u32,
                     flags: u64,
                     offset: u64,
                     size: u64,
                     link: u32,
                     info: u32,
                     addralign: u64,
                     entsize: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&sh_type.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
        buf.extend_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&addralign.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    // [0] SHT_NULL
    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text (SHT_PROGBITS = 1, SHF_ALLOC | SHF_EXECINSTR = 6)
    push_shdr(&mut out, sh_text_name, 1, 0x6, text_off, text_len, 0, 0, 16, 0);
    // [optional] .rodata (SHT_PROGBITS = 1, SHF_ALLOC = 2)
    if has_rodata {
        push_shdr(
            &mut out,
            sh_rodata_name,
            1,
            0x2,
            rodata_off,
            rodata_len,
            0,
            0,
            rodata_align,
            0,
        );
    }
    // [optional] .rela.text (SHT_RELA = 4, SHF_INFO_LINK = 0x40, link = symtab, info = .text)
    if has_rela {
        let _ = rela_shndx;
        push_shdr(
            &mut out,
            sh_rela_name,
            4,
            0x40,
            rela_off,
            rela_len,
            symtab_shndx as u32,
            1,
            8,
            24,
        );
    }
    // .symtab (SHT_SYMTAB = 2, link = strtab, info = first_global_sym)
    push_shdr(
        &mut out,
        sh_symtab_name,
        2,
        0,
        symtab_off,
        symtab_len,
        strtab_shndx as u32,
        first_global_sym,
        8,
        24,
    );
    // .strtab (SHT_STRTAB = 3)
    push_shdr(&mut out, sh_strtab_name, 3, 0, strtab_off, strtab_len, 0, 0, 1, 0);
    // .shstrtab (SHT_STRTAB = 3)
    push_shdr(&mut out, sh_shstrtab_name, 3, 0, shstrtab_off, shstrtab_len, 0, 0, 1, 0);

    out
}

/// Execute a compiled x86-64 function directly in memory (Windows x64 JIT).
/// Copies the entire module buffer so intra-module calls & recursion work seamlessly.
#[cfg(windows)]
pub fn jit_exec_i64(res: &CodegenResult, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
        fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const MEM_RELEASE: u32 = 0x8000;

    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!(
            "function '{fn_name}' failed codegen with status {}",
            meta.status
        ));
    }
    let end = (meta.code_offset as usize).saturating_add(meta.code_len as usize);
    if end > res.code.len() || res.code.is_empty() {
        return Err(format!("function '{fn_name}' code range out of bounds"));
    }
    let alloc_sz = res.code.len().max(4096);
    unsafe {
        let mem = VirtualAlloc(
            core::ptr::null_mut(),
            alloc_sz,
            MEM_COMMIT_RESERVE,
            PAGE_EXECUTE_READWRITE,
        );
        if mem.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem, res.code.len());
        let entry = mem.add(meta.code_offset as usize);
        let a = |i: usize| -> i64 { *args.get(i).unwrap_or(&0) };
        let ret = if args.len() <= 4 {
            let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(entry);
            f(a(0), a(1), a(2), a(3))
        } else {
            let f: extern "C" fn(
                i64, i64, i64, i64, i64, i64, i64, i64,
                i64, i64, i64, i64, i64, i64, i64, i64,
            ) -> i64 = core::mem::transmute(entry);
            f(
                a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7),
                a(8), a(9), a(10), a(11), a(12), a(13), a(14), a(15),
            )
        };
        VirtualFree(mem, 0, MEM_RELEASE);
        Ok(ret)
    }
}

#[cfg(test)]
#[allow(unused_variables)]
mod tests {
    use super::*;

    #[test]
    fn jit_executes_iterative_fibonacci_and_arithmetic() {
        let mut m = IrModule::default();
        // int64_t fib(int64_t n) { int64_t a=0, b=1, i=0; while (i < n) { int64_t t=a+b; a=b; b=t; i=i+1; } return a; }
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = n
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0),    // r1 = a = 0
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1),    // r2 = b = 1
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 0),    // r3 = i = 0
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 1),    // r4 = 1
            IrInst::new(IrOp::Label, 0, 0, 0, 0),       // L0:
            IrInst::new(IrOp::CmpLt, 5, 3, 0, 0),       // r5 = i < n
            IrInst::new(IrOp::BrIfZero, 0, 5, 0, 1),    // if !r5 goto L1
            IrInst::new(IrOp::Add, 6, 1, 2, 0),         // r6 = a + b
            IrInst::new(IrOp::Copy, 1, 2, 0, 0),        // a = b
            IrInst::new(IrOp::Copy, 2, 6, 0, 0),        // b = t
            IrInst::new(IrOp::Add, 3, 3, 4, 0),         // i = i + 1
            IrInst::new(IrOp::Jmp, 0, 0, 0, 0),         // goto L0
            IrInst::new(IrOp::Label, 0, 0, 0, 1),       // L1:
            IrInst::new(IrOp::Ret, 0, 1, 0, 0),         // return a
        ];
        m.func_names.push("fib".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 7,
            param_count: 1,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let coff = write_coff_x64(&res);
        assert_eq!(&coff[0..2], &0x8664u16.to_le_bytes());

        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res, "fib", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res, "fib", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res, "fib", &[20]).unwrap(), 6765);
        }
    }

    #[test]
    fn jit_executes_recursive_fib_rec_15() {
        // int64_t fib_rec(int64_t n) { if (n <= 1) return n; return fib_rec(n-1) + fib_rec(n-2); }
        let mut m = IrModule::default();
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = n
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 1),    // r1 = 1
            IrInst::new(IrOp::CmpLe, 2, 0, 1, 0),       // r2 = n <= 1
            IrInst::new(IrOp::BrIfZero, 0, 2, 0, 0),    // if !r2 goto L0
            IrInst::new(IrOp::Ret, 0, 0, 0, 0),         // return n
            IrInst::new(IrOp::Label, 0, 0, 0, 0),       // L0:
            IrInst::new(IrOp::Sub, 3, 0, 1, 0),         // r3 = n - 1
            IrInst::new(IrOp::Arg, 0, 3, 0, 0),         // arg0 = r3
            IrInst::new(IrOp::Call, 4, 0, 0, 0),        // r4 = fib_rec(n - 1)
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 2),    // r5 = 2
            IrInst::new(IrOp::Sub, 6, 0, 5, 0),         // r6 = n - 2
            IrInst::new(IrOp::Arg, 0, 6, 0, 0),         // arg0 = r6
            IrInst::new(IrOp::Call, 7, 0, 0, 0),        // r7 = fib_rec(n - 2)
            IrInst::new(IrOp::Add, 8, 4, 7, 0),         // r8 = r4 + r7
            IrInst::new(IrOp::Ret, 0, 8, 0, 0),         // return r8
        ];
        m.func_names.push("fib_rec".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 9,
            param_count: 1,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[1]).unwrap(), 1);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[15]).unwrap(), 610);
        }
    }

    #[test]
    fn jit_executes_multi_function_call_chain() {
        // int64_t main(int64_t a, int64_t b) { return helper(a, b, 10, 20) + 1; }
        // int64_t helper(int64_t w, int64_t x, int64_t y, int64_t z) { return w * x + y - z; }
        let mut m = IrModule::default();
        let main_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = a
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // r1 = b
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 10),   // r2 = 10
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 20),   // r3 = 20
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 1, 0, 1),
            IrInst::new(IrOp::Arg, 0, 2, 0, 2),
            IrInst::new(IrOp::Arg, 0, 3, 0, 3),
            IrInst::new(IrOp::Call, 4, 0, 0, 1),        // r4 = helper(...)
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 1),
            IrInst::new(IrOp::Add, 6, 4, 5, 0),
            IrInst::new(IrOp::Ret, 0, 6, 0, 0),
        ];
        let helper_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // w
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // x
            IrInst::new(IrOp::Param, 2, 0, 0, 2),       // y
            IrInst::new(IrOp::Param, 3, 0, 0, 3),       // z
            IrInst::new(IrOp::Mul, 4, 0, 1, 0),         // w * x
            IrInst::new(IrOp::Add, 5, 4, 2, 0),         // + y
            IrInst::new(IrOp::Sub, 6, 5, 3, 0),         // - z
            IrInst::new(IrOp::Ret, 0, 6, 0, 0),
        ];
        m.func_names.push("main".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: main_insts.len() as u32,
            reg_count: 7,
            param_count: 2,
        });
        let h_off = main_insts.len() as u32;
        m.func_names.push("helper".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: h_off,
            inst_count: helper_insts.len() as u32,
            reg_count: 7,
            param_count: 4,
        });
        m.insts.extend(main_insts);
        m.insts.extend(helper_insts);

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(windows)]
        {
            // helper(6, 7, 10, 20) + 1 = (42 + 10 - 20) + 1 = 33
            assert_eq!(jit_exec_i64(&res, "main", &[6, 7]).unwrap(), 33);
        }
    }

    #[test]
    fn jit_executes_load64_store64_array_sum() {
        let mut m = IrModule::default();
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = base
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // r1 = n
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 0),    // r2 = acc = 0
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 0),    // r3 = i = 0
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 1),    // r4 = 1
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 2),    // r5 = 2
            IrInst::new(IrOp::Label, 0, 0, 0, 0),       // L0:
            IrInst::new(IrOp::CmpLt, 6, 3, 1, 0),       // r6 = i < n
            IrInst::new(IrOp::BrIfZero, 0, 6, 0, 1),    // if !r6 goto L1
            IrInst::new(IrOp::Load64, 7, 0, 3, 0),      // r7 = base[i]
            IrInst::new(IrOp::Add, 2, 2, 7, 0),         // acc += r7
            IrInst::new(IrOp::Mul, 8, 7, 5, 0),         // r8 = r7 * 2
            IrInst::new(IrOp::Store64, 8, 0, 3, 0),     // base[i] = r8
            IrInst::new(IrOp::Add, 3, 3, 4, 0),         // i += 1
            IrInst::new(IrOp::Jmp, 0, 0, 0, 0),         // goto L0
            IrInst::new(IrOp::Label, 0, 0, 0, 1),       // L1:
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),         // return acc
        ];
        m.func_names.push("sum_and_double".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 9,
            param_count: 2,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(windows)]
        {
            let mut data: [i64; 5] = [10, 20, 30, 40, 50];
            let ptr = data.as_mut_ptr() as i64;
            let sum = jit_exec_i64(&res, "sum_and_double", &[ptr, data.len() as i64]).unwrap();
            assert_eq!(sum, 150);
            assert_eq!(data, [20, 40, 60, 80, 100]);
        }
    }

    #[test]
    fn elf64_and_coff_headers_are_valid() {
        let mut m = IrModule::default();
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Ret, 0, 0, 0, 0),
        ];
        m.func_names.push("identity_fn".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 1,
            param_count: 1,
        });
        m.insts = insts;

        // Validate ELF64 (SysV)
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        let elf = write_elf64_x86_64(&res_sysv);
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(elf[4], 2); // ELFCLASS64
        assert_eq!(elf[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
        assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 5); // e_shnum
        assert_eq!(u16::from_le_bytes([elf[62], elf[63]]), 4); // e_shstrndx
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        assert_eq!(elf.len(), shoff + 5 * 64);

        // Validate COFF (Win64)
        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let coff = write_coff_x64(&res_win);
        assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664); // AMD64
        assert_eq!(u16::from_le_bytes([coff[2], coff[3]]), 1); // 1 section
        assert_eq!(&coff[20..25], b".text");
    }

    #[test]
    fn optimize_ir_preserves_fib_and_fib_rec_jit_results() {
        let mut m_fib = IrModule::default();
        let fib_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1),
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 1),
            IrInst::new(IrOp::Label, 0, 0, 0, 0),
            IrInst::new(IrOp::CmpLt, 5, 3, 0, 0),
            IrInst::new(IrOp::BrIfZero, 0, 5, 0, 1),
            IrInst::new(IrOp::Add, 6, 1, 2, 0),
            IrInst::new(IrOp::Copy, 1, 2, 0, 0),
            IrInst::new(IrOp::Copy, 2, 6, 0, 0),
            IrInst::new(IrOp::Add, 3, 3, 4, 0),
            IrInst::new(IrOp::Jmp, 0, 0, 0, 0),
            IrInst::new(IrOp::Label, 0, 0, 0, 1),
            IrInst::new(IrOp::Ret, 0, 1, 0, 0),
        ];
        m_fib.func_names.push("fib".into());
        m_fib.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: fib_insts.len() as u32,
            reg_count: 7,
            param_count: 1,
        });
        m_fib.insts = fib_insts;
        optimize_ir_module(&mut m_fib);
        let res_fib = codegen_module_cpu(&m_fib, TargetAbi::host_default()).unwrap();

        let mut m_rec = IrModule::default();
        let rec_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 1),
            IrInst::new(IrOp::CmpLe, 2, 0, 1, 0),
            IrInst::new(IrOp::BrIfZero, 0, 2, 0, 0),
            IrInst::new(IrOp::Ret, 0, 0, 0, 0),
            IrInst::new(IrOp::Label, 0, 0, 0, 0),
            IrInst::new(IrOp::Sub, 3, 0, 1, 0),
            IrInst::new(IrOp::Arg, 0, 3, 0, 0),
            IrInst::new(IrOp::Call, 4, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 2),
            IrInst::new(IrOp::Sub, 6, 0, 5, 0),
            IrInst::new(IrOp::Arg, 0, 6, 0, 0),
            IrInst::new(IrOp::Call, 7, 0, 0, 0),
            IrInst::new(IrOp::Add, 8, 4, 7, 0),
            IrInst::new(IrOp::Ret, 0, 8, 0, 0),
        ];
        m_rec.func_names.push("fib_rec".into());
        m_rec.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: rec_insts.len() as u32,
            reg_count: 9,
            param_count: 1,
        });
        m_rec.insts = rec_insts;
        optimize_ir_module(&mut m_rec);
        let res_rec = codegen_module_cpu(&m_rec, TargetAbi::host_default()).unwrap();

        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[20]).unwrap(), 6765);

            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[1]).unwrap(), 1);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[15]).unwrap(), 610);
        }
    }

    #[test]
    fn optimize_ir_shrinks_redundant_and_constant_expressions() {
        let mut m = IrModule::default();
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = x
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 10),   // r1 = 10
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 20),   // r2 = 20
            IrInst::new(IrOp::Add, 3, 1, 2, 0),         // r3 = 30 (dead)
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 3),    // r4 = 3
            IrInst::new(IrOp::Mul, 5, 3, 4, 0),         // r5 = 90 (dead)
            IrInst::new(IrOp::ConstI64, 6, 0, 0, 6),    // r6 = 6
            IrInst::new(IrOp::ConstI64, 7, 0, 0, 2),    // r7 = 2
            IrInst::new(IrOp::Shl, 8, 6, 7, 0),         // r8 = 24
            IrInst::new(IrOp::ConstI64, 9, 0, 0, 7),    // r9 = 7
            IrInst::new(IrOp::BitXor, 10, 8, 9, 0),     // r10 = 31
            IrInst::new(IrOp::ConstI64, 11, 0, 0, 4),   // r11 = 4
            IrInst::new(IrOp::Neg, 12, 11, 0, 0),       // r12 = -4
            IrInst::new(IrOp::Add, 13, 10, 12, 0),      // r13 = 27
            IrInst::new(IrOp::ConstI64, 14, 0, 0, 0),   // r14 = 0
            IrInst::new(IrOp::Add, 15, 0, 14, 0),       // r15 = x + 0
            IrInst::new(IrOp::ConstI64, 16, 0, 0, 1),   // r16 = 1
            IrInst::new(IrOp::Mul, 17, 15, 16, 0),      // r17 = r15 * 1
            IrInst::new(IrOp::BitOr, 18, 17, 14, 0),    // r18 = r17 | 0
            IrInst::new(IrOp::ConstI64, 19, 0, 0, 8),   // r19 = 8
            IrInst::new(IrOp::Mul, 20, 18, 19, 0),      // r20 = x * 8 -> shl x, 3
            IrInst::new(IrOp::Add, 21, 20, 13, 0),      // r21 = r20 + 27
            IrInst::new(IrOp::Copy, 22, 21, 0, 0),      // r22 = r21
            IrInst::new(IrOp::Ret, 0, 22, 0, 0),        // return r22
        ];
        let orig_len = insts.len();
        m.func_names.push("fold_test".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: orig_len as u32,
            reg_count: 23,
            param_count: 1,
        });
        m.insts = insts;

        let unopt_res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        optimize_ir_module(&mut m);
        assert!(
            m.insts.len() <= 7,
            "expected <= 7 IR insts after opt (was {orig_len}), got {}: {:?}",
            m.insts.len(),
            m.insts
        );
        assert_eq!(m.funcs[0].inst_offset, 0);
        assert_eq!(m.funcs[0].inst_count as usize, m.insts.len());
        assert!(
            m.insts.iter().any(|i| i.op == IrOp::Shl as u16),
            "expected Mul(x, 8) to strength-reduce to Shl"
        );
        assert!(
            !m.insts.iter().any(|i| i.op == IrOp::Mul as u16),
            "expected all Mul instructions to be eliminated"
        );

        let opt_res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        assert!(
            opt_res.code.len() < unopt_res.code.len(),
            "expected smaller x86-64 code: opt={} vs unopt={}",
            opt_res.code.len(),
            unopt_res.code.len()
        );
        #[cfg(windows)]
        {
            for x in [-100i64, -1, 0, 5, 42] {
                let expected = x * 8 + 27;
                assert_eq!(jit_exec_i64(&unopt_res, "fold_test", &[x]).unwrap(), expected);
                assert_eq!(jit_exec_i64(&opt_res, "fold_test", &[x]).unwrap(), expected);
            }
        }
    }

    #[test]
    fn jit_executes_load8_store8_and_load32_store32() {
        let mut m = IrModule::default();
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = p8
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // r1 = p32
            IrInst::new(IrOp::Load8, 2, 0, 0, 0),       // r2 = *(u8*)r0
            IrInst::new(IrOp::Load32, 3, 1, 0, 0),      // r3 = *(u32*)r1
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 0xAA), // r4 = 0xAA
            IrInst::new(IrOp::BitXor, 5, 2, 4, 0),      // r5 = r2 ^ 0xAA
            IrInst::new(IrOp::Store8, 0, 0, 5, 0),      // *(u8*)r0 = r5 as u8
            IrInst::new(IrOp::ConstI64, 6, 0, 0, 1),    // r6 = 1
            IrInst::new(IrOp::Add, 7, 3, 6, 0),         // r7 = r3 + 1
            IrInst::new(IrOp::Store32, 0, 1, 7, 0),     // *(u32*)r1 = r7 as u32
            IrInst::new(IrOp::Add, 8, 2, 3, 0),         // r8 = r2 + r3
            IrInst::new(IrOp::Ret, 0, 8, 0, 0),
        ];
        m.func_names.push("rw_subword".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 9,
            param_count: 2,
        });
        m.insts = insts;

        // Ensure optimize_ir_module preserves Store8/Store32 side effects.
        optimize_ir_module(&mut m);
        assert!(m.insts.iter().any(|i| i.op == IrOp::Store8 as u16));
        assert!(m.insts.iter().any(|i| i.op == IrOp::Store32 as u16));

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let _sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();

        #[cfg(windows)]
        {
            let mut bytes: [u8; 4] = [0xFF, 0x11, 0x22, 0x33];
            let mut words: [u32; 2] = [0xDEAD_BEEF, 0xCAFE_BABE];
            let ret = jit_exec_i64(
                &res,
                "rw_subword",
                &[bytes.as_mut_ptr() as i64, words.as_mut_ptr() as i64],
            )
            .unwrap();
            assert_eq!(ret, 0xFFi64 + 0xDEAD_BEEFi64);
            // Adjacent bytes/words must be untouched!
            assert_eq!(bytes, [0x55, 0x11, 0x22, 0x33]);
            assert_eq!(words, [0xDEAD_BEF0, 0xCAFE_BABE]);
        }
    }

    #[test]
    fn jit_executes_f64_sse2_arithmetic_and_nan_safe_cmp() {
        let mut m = IrModule::default();

        // (((a as double) + (b as double)) * 3.5 - 1.25) / 2.0 -> as int64_t
        let f1 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::I64ToF64, 2, 0, 0, 0),
            IrInst::new(IrOp::I64ToF64, 3, 1, 0, 0),
            IrInst::new(IrOp::FAdd64, 4, 2, 3, 0),
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 3.5f64.to_bits() as i64),
            IrInst::new(IrOp::FMul64, 6, 4, 5, 0),
            IrInst::new(IrOp::ConstI64, 7, 0, 0, 1.25f64.to_bits() as i64),
            IrInst::new(IrOp::FSub64, 8, 6, 7, 0),
            IrInst::new(IrOp::ConstI64, 9, 0, 0, 2.0f64.to_bits() as i64),
            IrInst::new(IrOp::FDiv64, 10, 8, 9, 0),
            IrInst::new(IrOp::F64ToI64, 11, 10, 0, 0),
            IrInst::new(IrOp::Ret, 0, 11, 0, 0),
        ];

        // (a < b) as int64_t (NaN-safe)
        let f2 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::FCmpLt64, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];

        m.func_names.push("f64_formula".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f1.len() as u32,
            reg_count: 12,
            param_count: 2,
        });
        let f2_off = f1.len() as u32;
        m.func_names.push("f64_lt_bits".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: f2_off,
            inst_count: f2.len() as u32,
            reg_count: 3,
            param_count: 2,
        });
        m.insts.extend(f1);
        m.insts.extend(f2);

        optimize_ir_module(&mut m);
        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let _sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();

        #[cfg(windows)]
        {
            // (((10 + 5) * 3.5) - 1.25) / 2.0 = (52.5 - 1.25) / 2.0 = 25.625 -> 25
            assert_eq!(jit_exec_i64(&res, "f64_formula", &[10, 5]).unwrap(), 25);
            // (((-10 + -4) * 3.5) - 1.25) / 2.0 = (-49.0 - 1.25) / 2.0 = -25.125 -> -25
            assert_eq!(jit_exec_i64(&res, "f64_formula", &[-10, -4]).unwrap(), -25);

            let lt = |a: f64, b: f64| -> i64 {
                jit_exec_i64(&res, "f64_lt_bits", &[a.to_bits() as i64, b.to_bits() as i64])
                    .unwrap()
            };
            assert_eq!(lt(1.5, 2.5), 1);
            assert_eq!(lt(2.5, 1.5), 0);
            assert_eq!(lt(2.5, 2.5), 0);
            assert_eq!(lt(-0.0, 0.0), 0);
            assert_eq!(lt(-1.0, 0.0), 1);
            // IEEE-754 NaN comparisons must ALL return 0 (false)
            assert_eq!(lt(f64::NAN, 1.0), 0);
            assert_eq!(lt(1.0, f64::NAN), 0);
            assert_eq!(lt(f64::NAN, f64::NAN), 0);
        }
    }

    #[test]
    fn jit_executes_8_and_16_param_calls_win64_and_sysv_emit() {
        // func 0: caller8(a0..a7) -> callee8(a0, a1, a2, a3, a4, a5, a6, a7) + a7
        // func 1: callee8(p0..p7) -> sum_{i=0..7} (i + 1) * p_i
        // func 2: sum16(p0..p15)  -> sum_{i=0..15} (i + 1) * p_i
        let mut m = IrModule::default();

        let mut caller8 = Vec::new();
        for i in 0..8u16 {
            caller8.push(IrInst::new(IrOp::Param, i, 0, 0, i as i64));
        }
        for i in 0..8u16 {
            caller8.push(IrInst::new(IrOp::Arg, 0, i, 0, i as i64));
        }
        caller8.push(IrInst::new(IrOp::Call, 8, 0, 0, 1)); // r8 = callee8(...)
        caller8.push(IrInst::new(IrOp::Add, 9, 8, 7, 0));  // r9 = r8 + a7
        caller8.push(IrInst::new(IrOp::Ret, 0, 9, 0, 0));

        let mut callee8 = Vec::new();
        for i in 0..8u16 {
            callee8.push(IrInst::new(IrOp::Param, i, 0, 0, i as i64));
        }
        callee8.push(IrInst::new(IrOp::ConstI64, 8, 0, 0, 0)); // acc = r8
        let mut next_r = 9u16;
        for i in 0..8u16 {
            let c = next_r;
            let prod = next_r + 1;
            next_r += 2;
            callee8.push(IrInst::new(IrOp::ConstI64, c, 0, 0, (i as i64) + 1));
            callee8.push(IrInst::new(IrOp::Mul, prod, i, c, 0));
            callee8.push(IrInst::new(IrOp::Add, 8, 8, prod, 0));
        }
        callee8.push(IrInst::new(IrOp::Ret, 0, 8, 0, 0));

        let mut sum16 = Vec::new();
        for i in 0..16u16 {
            sum16.push(IrInst::new(IrOp::Param, i, 0, 0, i as i64));
        }
        sum16.push(IrInst::new(IrOp::ConstI64, 16, 0, 0, 0)); // acc = r16
        let mut next_r16 = 17u16;
        for i in 0..16u16 {
            let c = next_r16;
            let prod = next_r16 + 1;
            next_r16 += 2;
            sum16.push(IrInst::new(IrOp::ConstI64, c, 0, 0, (i as i64) + 1));
            sum16.push(IrInst::new(IrOp::Mul, prod, i, c, 0));
            sum16.push(IrInst::new(IrOp::Add, 16, 16, prod, 0));
        }
        sum16.push(IrInst::new(IrOp::Ret, 0, 16, 0, 0));

        let off0 = 0u32;
        let off1 = caller8.len() as u32;
        let off2 = off1 + callee8.len() as u32;

        m.func_names.push("caller8".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off0,
            inst_count: caller8.len() as u32,
            reg_count: 10,
            param_count: 8,
        });
        m.func_names.push("callee8".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: callee8.len() as u32,
            reg_count: next_r as u32,
            param_count: 8,
        });
        m.func_names.push("sum16".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off2,
            inst_count: sum16.len() as u32,
            reg_count: next_r16 as u32,
            param_count: 16,
        });
        m.insts.extend(caller8);
        m.insts.extend(callee8);
        m.insts.extend(sum16);

        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        assert_eq!(res_sysv.metas.len(), 3);
        for meta in &res_sysv.metas {
            assert_eq!(meta.status, 0);
            assert!(meta.code_len > 0);
        }

        #[cfg(windows)]
        {
            let args8 = [3i64, 5, 7, 11, 13, 17, 19, 23];
            let expected_callee8: i64 = args8
                .iter()
                .enumerate()
                .map(|(i, &v)| ((i as i64) + 1) * v)
                .sum();
            assert_eq!(
                jit_exec_i64(&res_win, "callee8", &args8).unwrap(),
                expected_callee8
            );
            assert_eq!(
                jit_exec_i64(&res_win, "caller8", &args8).unwrap(),
                expected_callee8 + args8[7]
            );

            let args16: [i64; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
            let expected_sum16: i64 = args16
                .iter()
                .enumerate()
                .map(|(i, &v)| ((i as i64) + 1) * v)
                .sum();
            assert_eq!(
                jit_exec_i64(&res_win, "sum16", &args16).unwrap(),
                expected_sum16
            );
        }
    }

    #[test]
    fn jit_executes_stack_addr_local_array_and_callee_mutation() {
        // func 0: caller(seed):
        //   allocates 64-byte local stack array via StackAddr(dst=r1, lhs=64, imm=0)
        //   arr[0] = seed, arr[1] = seed + 10 (via Store64)
        //   writes u32 at byte offset 16 (arr + 16) via StackAddr(dst=r6, lhs=4, imm=16) + Store32
        //   calls mutate_buf(arr) -> adds 100 to arr[0] and doubles arr[1]
        //   reads back arr[0] + arr[1] + *(u32*)(arr + 16)
        // func 1: mutate_buf(ptr):
        //   ptr[0] = ptr[0] + 100
        //   ptr[1] = ptr[1] * 2
        //   return ptr[0] + ptr[1]
        let mut m = IrModule::default();

        let caller = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),          // r0 = seed
            IrInst::new(IrOp::StackAddr, 1, 64, 0, 0),     // r1 = &local[0] (size 64)
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 0),       // r2 = 0
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 1),       // r3 = 1
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 10),      // r4 = 10
            IrInst::new(IrOp::Add, 5, 0, 4, 0),            // r5 = seed + 10
            IrInst::new(IrOp::Store64, 0, 1, 2, 0),        // local_i64[0] = seed
            IrInst::new(IrOp::Store64, 5, 1, 3, 0),        // local_i64[1] = seed + 10
            IrInst::new(IrOp::StackAddr, 6, 4, 0, 16),     // r6 = &local[16] (size 4)
            IrInst::new(IrOp::ConstI64, 7, 0, 0, 77),      // r7 = 77
            IrInst::new(IrOp::Store32, 0, 6, 7, 0),        // *(u32*)&local[16] = 77
            IrInst::new(IrOp::Arg, 0, 1, 0, 0),            // arg0 = r1
            IrInst::new(IrOp::Call, 8, 0, 0, 1),           // r8 = mutate_buf(r1)
            IrInst::new(IrOp::Load64, 9, 1, 2, 0),         // r9 = local_i64[0]
            IrInst::new(IrOp::Load64, 10, 1, 3, 0),        // r10 = local_i64[1]
            IrInst::new(IrOp::Load32, 11, 6, 0, 0),        // r11 = *(u32*)&local[16]
            IrInst::new(IrOp::Add, 12, 9, 10, 0),          // r12 = r9 + r10
            IrInst::new(IrOp::Add, 13, 12, 11, 0),         // r13 = r12 + r11
            IrInst::new(IrOp::Add, 14, 13, 8, 0),          // r14 = r13 + r8 (verify callee return too)
            IrInst::new(IrOp::Ret, 0, 14, 0, 0),
        ];

        let mutate = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),          // r0 = ptr
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0),       // r1 = 0
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1),       // r2 = 1
            IrInst::new(IrOp::Load64, 3, 0, 1, 0),         // r3 = ptr[0]
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 100),     // r4 = 100
            IrInst::new(IrOp::Add, 5, 3, 4, 0),            // r5 = ptr[0] + 100
            IrInst::new(IrOp::Store64, 5, 0, 1, 0),        // ptr[0] = r5
            IrInst::new(IrOp::Load64, 6, 0, 2, 0),         // r6 = ptr[1]
            IrInst::new(IrOp::ConstI64, 7, 0, 0, 2),       // r7 = 2
            IrInst::new(IrOp::Mul, 8, 6, 7, 0),            // r8 = ptr[1] * 2
            IrInst::new(IrOp::Store64, 8, 0, 2, 0),        // ptr[1] = r8
            IrInst::new(IrOp::Add, 9, 5, 8, 0),            // r9 = r5 + r8
            IrInst::new(IrOp::Ret, 0, 9, 0, 0),
        ];

        m.func_names.push("stack_caller".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: caller.len() as u32,
            reg_count: 15,
            param_count: 1,
        });
        let off1 = caller.len() as u32;
        m.func_names.push("mutate_buf".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: mutate.len() as u32,
            reg_count: 10,
            param_count: 1,
        });
        m.insts.extend(caller);
        m.insts.extend(mutate);

        // Optimizer must preserve StackAddr and not inflate reg_count with lhs byte size (64).
        optimize_ir_module(&mut m);
        assert!(m.funcs[0].reg_count < 32, "StackAddr lhs inflated reg_count to {}", m.funcs[0].reg_count);
        assert_eq!(
            m.insts.iter().filter(|i| i.op == IrOp::StackAddr as u16).count(),
            2
        );

        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        assert_eq!(res_sysv.metas[0].status, 0);

        #[cfg(windows)]
        {
            // seed = 5 -> arr[0] = 105, arr[1] = (5+10)*2 = 30, u32 = 77
            // mutate_buf returns 135; caller returns (105 + 30 + 77) + 135 = 347
            assert_eq!(jit_exec_i64(&res_win, "stack_caller", &[5]).unwrap(), 347);
            // seed = 20 -> arr[0] = 120, arr[1] = 60, u32 = 77
            // mutate_buf returns 180; caller returns (120 + 60 + 77) + 180 = 437
            assert_eq!(jit_exec_i64(&res_win, "stack_caller", &[20]).unwrap(), 437);
        }
    }

    #[test]
    fn jit_executes_90_labels_and_150_branches() {
        // Build a function with 90 labels (> 64) and 150 branches (> 128):
        // Chain 75 stages, each with 2 branches (BrIfZero + Jmp) -> 150 branches,
        // plus 15 extra chained labels -> 90 labels total.
        // For input n, accumulates +1 for each stage i < n (for i in 0..75),
        // returning min(max(n, 0), 75).
        let mut m = IrModule::default();
        let mut insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),    // r0 = n
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0), // r1 = acc = 0
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1), // r2 = 1
        ];

        for i in 0..75i64 {
            // if (i < n) { acc += 1; goto L_{i+1}; } else goto L_{i+1};
            insts.push(IrInst::new(IrOp::Label, 0, 0, 0, i));
            insts.push(IrInst::new(IrOp::ConstI64, 3, 0, 0, i));
            insts.push(IrInst::new(IrOp::CmpLt, 4, 3, 0, 0));
            insts.push(IrInst::new(IrOp::BrIfZero, 0, 4, 0, i + 1)); // branch #1
            insts.push(IrInst::new(IrOp::Add, 1, 1, 2, 0));
            insts.push(IrInst::new(IrOp::Jmp, 0, 0, 0, i + 1));      // branch #2
        }
        // Labels 75..90 (15 more labels -> 90 labels total)
        for i in 75..90i64 {
            insts.push(IrInst::new(IrOp::Label, 0, 0, 0, i));
        }
        insts.push(IrInst::new(IrOp::Ret, 0, 1, 0, 0));

        let label_count = insts.iter().filter(|x| x.op == IrOp::Label as u16).count();
        let branch_count = insts
            .iter()
            .filter(|x| x.op == IrOp::Jmp as u16 || x.op == IrOp::BrIfZero as u16)
            .count();
        assert_eq!(label_count, 90);
        assert_eq!(branch_count, 150);

        m.func_names.push("many_labels".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 5,
            param_count: 1,
        });
        m.insts = insts;

        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        assert_eq!(res_sysv.metas[0].status, 0);

        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res_win, "many_labels", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_win, "many_labels", &[37]).unwrap(), 37);
            assert_eq!(jit_exec_i64(&res_win, "many_labels", &[75]).unwrap(), 75);
            assert_eq!(jit_exec_i64(&res_win, "many_labels", &[100]).unwrap(), 75);
        }
    }

    #[test]
    fn coff_and_elf64_relocs_extern_call_rdata_and_indirect_call() {
        use gpucxx_ir::DataSymbol;

        // extern "C" int64_t wave5_entry(int64_t x, int64_t (*cb)(int64_t)) {
        //     int64_t a = host_add_and_tag("gpucxx-wave5", x);
        //     int64_t b = cb(a);
        //     return b + 7;
        // }
        let mut m = IrModule::default();
        m.extern_symbols.push(".str.wave5_tag".into()); // idx 0 -> .rdata/.rodata
        m.extern_symbols.push("host_add_and_tag".into()); // idx 1 -> undefined external
        m.data_symbols.push(DataSymbol {
            name: ".str.wave5_tag".into(),
            align: 16,
            bytes: b"gpucxx-wave5\0".to_vec(),
        });

        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = x
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // r1 = cb (fn ptr)
            IrInst::new(IrOp::GlobalAddr, 2, 0, 0, 0),  // r2 = &"gpucxx-wave5"
            IrInst::new(IrOp::Arg, 0, 2, 0, 0),         // arg0 = tag ptr
            IrInst::new(IrOp::Arg, 0, 0, 0, 1),         // arg1 = x
            IrInst::new(IrOp::CallExtern, 3, 0, 0, 1),  // r3 = host_add_and_tag(r2, r0)
            IrInst::new(IrOp::Copy, 4, 1, 0, 0),        // r4 = cb (tests copy-prop into CallIndirect)
            IrInst::new(IrOp::Arg, 0, 3, 0, 0),         // arg0 = r3
            IrInst::new(IrOp::CallIndirect, 5, 4, 0, 0),// r5 = cb(r3)
            IrInst::new(IrOp::ConstI64, 6, 0, 0, 7),    // r6 = 7
            IrInst::new(IrOp::Add, 7, 5, 6, 0),         // r7 = r5 + 7
            IrInst::new(IrOp::Ret, 0, 7, 0, 0),         // return r7
        ];
        m.func_names.push("wave5_entry".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 8,
            param_count: 2,
        });
        m.insts = insts;

        // Optimizer must preserve GlobalAddr, CallExtern, and CallIndirect!
        optimize_ir_module(&mut m);
        assert_eq!(m.insts.iter().filter(|i| i.op == IrOp::GlobalAddr as u16).count(), 1);
        assert_eq!(m.insts.iter().filter(|i| i.op == IrOp::CallExtern as u16).count(), 1);
        assert_eq!(m.insts.iter().filter(|i| i.op == IrOp::CallIndirect as u16).count(), 1);

        // --- 1. Validate Win64 COFF .obj ---
        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        assert_eq!(res_win.relocs.len(), 2);
        assert_eq!(res_win.relocs[0].symbol_idx, 0);
        assert_eq!(res_win.relocs[0].kind, RelocKind::RipRel32 as u32);
        assert_eq!(res_win.relocs[1].symbol_idx, 1);
        assert_eq!(res_win.relocs[1].kind, RelocKind::CallRel32 as u32);
        // Verify exact machine code bytes around relocation sites
        let g_off = res_win.relocs[0].code_offset as usize;
        assert_eq!(&res_win.code[g_off - 3..g_off + 4], &[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
        let c_off = res_win.relocs[1].code_offset as usize;
        assert_eq!(&res_win.code[c_off - 1..c_off + 4], &[0xE8, 0, 0, 0, 0]);
        // Verify `call r10` (`41 FF D2`) is emitted
        assert!(res_win.code.windows(3).any(|w| w == [0x41, 0xFF, 0xD2]));

        let coff = write_coff_x64(&res_win);
        assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664); // AMD64
        assert_eq!(u16::from_le_bytes([coff[2], coff[3]]), 2); // .text + .rdata
        let sym_ptr = u32::from_le_bytes(coff[8..12].try_into().unwrap()) as usize;
        let sym_cnt = u32::from_le_bytes(coff[12..16].try_into().unwrap());
        assert_eq!(sym_cnt, 3); // wave5_entry, .str.wave5_tag, host_add_and_tag
        assert_eq!(&coff[20..25], b".text");
        assert_eq!(&coff[60..66], b".rdata");
        let text_reloc_ptr = u32::from_le_bytes(coff[44..48].try_into().unwrap()) as usize;
        let text_nreloc = u16::from_le_bytes(coff[52..54].try_into().unwrap());
        assert_eq!(text_nreloc, 2);
        // Check both 10-byte COFF relocations have type IMAGE_REL_AMD64_REL32 (0x0004)
        for ri in 0..2usize {
            let base = text_reloc_ptr + ri * 10;
            let vaddr = u32::from_le_bytes(coff[base..base + 4].try_into().unwrap());
            let rsym = u32::from_le_bytes(coff[base + 4..base + 8].try_into().unwrap());
            let rtype = u16::from_le_bytes(coff[base + 8..base + 10].try_into().unwrap());
            assert_eq!(vaddr, res_win.relocs[ri].code_offset);
            assert_eq!(rsym, (ri + 1) as u32);
            assert_eq!(rtype, 0x0004);
        }
        // Check symbol table sections & storage classes
        assert_eq!(i16::from_le_bytes(coff[sym_ptr + 12..sym_ptr + 14].try_into().unwrap()), 1); // wave5_entry in .text
        assert_eq!(coff[sym_ptr + 16], 2); // EXTERNAL
        assert_eq!(i16::from_le_bytes(coff[sym_ptr + 18 + 12..sym_ptr + 18 + 14].try_into().unwrap()), 2); // .str.wave5_tag in .rdata
        assert_eq!(coff[sym_ptr + 18 + 16], 3); // STATIC
        assert_eq!(i16::from_le_bytes(coff[sym_ptr + 36 + 12..sym_ptr + 36 + 14].try_into().unwrap()), 0); // host_add_and_tag UNDEF
        assert_eq!(coff[sym_ptr + 36 + 16], 2); // EXTERNAL

        // --- 2. Validate SysV ELF64 .o ---
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        assert_eq!(res_sysv.relocs.len(), 2);
        let elf = write_elf64_x86_64(&res_sysv);
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
        // Sections: [0] NULL, [1] .text, [2] .rodata, [3] .rela.text, [4] .symtab, [5] .strtab, [6] .shstrtab
        assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 7);
        assert_eq!(u16::from_le_bytes([elf[62], elf[63]]), 6);
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        assert_eq!(elf.len(), shoff + 7 * 64);

        let read_shdr = |idx: usize| -> (u32, u64, u64, u32, u32) {
            let b = shoff + idx * 64;
            let sh_type = u32::from_le_bytes(elf[b + 4..b + 8].try_into().unwrap());
            let sh_offset = u64::from_le_bytes(elf[b + 24..b + 32].try_into().unwrap());
            let sh_size = u64::from_le_bytes(elf[b + 32..b + 40].try_into().unwrap());
            let sh_link = u32::from_le_bytes(elf[b + 40..b + 44].try_into().unwrap());
            let sh_info = u32::from_le_bytes(elf[b + 44..b + 48].try_into().unwrap());
            (sh_type, sh_offset, sh_size, sh_link, sh_info)
        };
        let (ro_type, ro_off, ro_sz, _, _) = read_shdr(2);
        assert_eq!(ro_type, 1); // SHT_PROGBITS
        assert_eq!(&elf[ro_off as usize..(ro_off + ro_sz) as usize], b"gpucxx-wave5\0");

        let (rela_type, rela_off, rela_sz, rela_link, rela_info) = read_shdr(3);
        assert_eq!(rela_type, 4); // SHT_RELA
        assert_eq!(rela_sz, 48); // 2 * 24 bytes
        assert_eq!(rela_link, 4); // .symtab
        assert_eq!(rela_info, 1); // .text

        let (sym_type, elf_sym_off, elf_sym_sz, sym_link, sym_first_global) = read_shdr(4);
        assert_eq!(sym_type, 2); // SHT_SYMTAB
        assert_eq!(elf_sym_sz, 4 * 24); // UNDEF + local .str + global wave5_entry + global host_add_and_tag
        assert_eq!(sym_link, 5); // .strtab
        assert_eq!(sym_first_global, 2); // [0]=UNDEF, [1]=local .str, [2]=wave5_entry, [3]=host_add_and_tag
        // Verify local symbol binding (0) before first_global, global (1) at/after first_global
        assert_eq!(elf[elf_sym_off as usize + 24 + 4] >> 4, 0); // STB_LOCAL
        assert_eq!(elf[elf_sym_off as usize + 48 + 4] >> 4, 1); // STB_GLOBAL
        assert_eq!(elf[elf_sym_off as usize + 72 + 4] >> 4, 1); // STB_GLOBAL

        // Verify .rela.text entries
        let r0_off = u64::from_le_bytes(elf[rela_off as usize..rela_off as usize + 8].try_into().unwrap());
        let r0_info = u64::from_le_bytes(elf[rela_off as usize + 8..rela_off as usize + 16].try_into().unwrap());
        let r0_add = i64::from_le_bytes(elf[rela_off as usize + 16..rela_off as usize + 24].try_into().unwrap());
        assert_eq!(r0_off, res_sysv.relocs[0].code_offset as u64);
        assert_eq!(r0_info >> 32, 1); // .str.wave5_tag
        assert_eq!(r0_info & 0xFFFF_FFFF, 2); // R_X86_64_PC32
        assert_eq!(r0_add, -4);

        let r1_off = u64::from_le_bytes(elf[rela_off as usize + 24..rela_off as usize + 32].try_into().unwrap());
        let r1_info = u64::from_le_bytes(elf[rela_off as usize + 32..rela_off as usize + 40].try_into().unwrap());
        let r1_add = i64::from_le_bytes(elf[rela_off as usize + 40..rela_off as usize + 48].try_into().unwrap());
        assert_eq!(r1_off, res_sysv.relocs[1].code_offset as u64);
        assert_eq!(r1_info >> 32, 3); // host_add_and_tag
        assert_eq!(r1_info & 0xFFFF_FFFF, 4); // R_X86_64_PLT32
        assert_eq!(r1_add, -4);

        // --- 3. Real Link-and-Execute test with clang++ on Windows ---
        #[cfg(windows)]
        {
            use std::path::Path;
            use std::process::Command;
            let clang_candidates = [
                "clang++",
                r"C:\Program Files\LLVM\bin\clang++.exe",
                r"O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang++.exe",
            ];
            let clang_bin = clang_candidates.iter().copied().find(|&cand| {
                (cand == "clang++" || Path::new(cand).is_file())
                    && Command::new(cand)
                        .arg("--version")
                        .output()
                        .map(|o| o.status.success())
                        .unwrap_or(false)
            });
            if let Some(clang) = clang_bin {
                let tmp = std::env::temp_dir().join(format!(
                    "gpucxx_wave5_link_{}",
                    std::process::id()
                ));
                let _ = std::fs::create_dir_all(&tmp);
                let obj_path = tmp.join("wave5_mod.obj");
                let cpp_path = tmp.join("main.cpp");
                let exe_path = tmp.join("wave5_test.exe");

                std::fs::write(&obj_path, &coff).expect("write wave5_mod.obj");
                let main_cpp = r#"
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" int64_t host_add_and_tag(const char* tag, int64_t x) {
    int64_t len = static_cast<int64_t>(std::strlen(tag));
    std::printf("TAG=%s LEN=%lld X=%lld\n", tag, (long long)len, (long long)x);
    return x * 10 + len;
}

extern "C" int64_t triple_cb(int64_t v) {
    return v * 3;
}

extern "C" int64_t wave5_entry(int64_t x, int64_t (*cb)(int64_t));

int main() {
    int64_t out = wave5_entry(5, &triple_cb);
    std::printf("RES=%lld\n", (long long)out);
    // host_add_and_tag("gpucxx-wave5", 5) = 5*10 + 12 = 62
    // triple_cb(62) = 186; + 7 = 193
    return (out == 193) ? 0 : 1;
}
"#;
                std::fs::write(&cpp_path, main_cpp).expect("write main.cpp");

                let link_out = Command::new(clang)
                    .arg("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
                    .arg(&cpp_path)
                    .arg(&obj_path)
                    .arg("-o")
                    .arg(&exe_path)
                    .output()
                    .expect("failed to invoke clang++");
                assert!(
                    link_out.status.success(),
                    "clang++ ({clang}) link failed:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&link_out.stdout),
                    String::from_utf8_lossy(&link_out.stderr)
                );

                let run_out = Command::new(&exe_path)
                    .output()
                    .expect("failed to execute linked wave5_test.exe");
                let stdout = String::from_utf8_lossy(&run_out.stdout);
                let stderr = String::from_utf8_lossy(&run_out.stderr);
                let _ = std::fs::remove_dir_all(&tmp);

                assert!(
                    run_out.status.success(),
                    "wave5_test.exe failed (code={:?})\nstdout: {stdout}\nstderr: {stderr}",
                    run_out.status.code()
                );
                let norm = stdout.replace("\r\n", "\n");
                assert_eq!(norm, "TAG=gpucxx-wave5 LEN=12 X=5\nRES=193\n");
            }
        }
    }
}
