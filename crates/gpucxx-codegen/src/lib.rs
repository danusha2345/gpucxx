//! x86-64 machine-code emitter (Win64 & System V ABI), COFF/ELF64 object
//! writers, IR optimizer, and in-memory Windows JIT executor for `gpucxx`.
//!
//! The `emit_function_x86_64_with_relocs` instruction stream matches
//! `k_ir_to_x86_64` / `k_ir_to_x86_64_small` in `cuda/gpucxx_kernels.cu`
//! byte-for-byte so GPU-compiled functions can be cross-checked directly
//! against this CPU oracle.

use gpucxx_ir::{
    CodeReloc, CodegenFuncMeta, CodegenResult, IrFuncHeader, IrInst, IrModule, IrOp, RelocKind,
    SymbolLinkage, TargetAbi,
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
                0 | 20 | 21 | 46 => {}
                1 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
                2 | 13 | 29 | 31 | 37 | 38 | 47 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                30 | 32 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                3..=12 | 14..=19 | 27 | 28 | 33..=36 | 39 | 44 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                45 => {
                    let desired = ((inst.imm >> 16) & 0xFFFF) as u16;
                    bump(&mut reg_uses, &mut reg_score, desired, w);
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
            if inst.op == IrOp::Fence as u16 {
                continue;
            } else if inst.op == IrOp::StackAddr as u16
                || inst.op == IrOp::CallExtern as u16
                || inst.op == IrOp::GlobalAddr as u16
            {
                max_reg = max_reg.max(inst.dst as usize + 1);
            } else if inst.op == IrOp::CallIndirect as u16 || inst.op == IrOp::FSqrt64 as u16 {
                max_reg = max_reg
                    .max(inst.dst as usize + 1)
                    .max(inst.lhs as usize + 1);
            } else if inst.op == IrOp::AtomicCmpXchg as u16 {
                let desired = ((inst.imm >> 16) & 0xFFFF) as usize;
                max_reg = max_reg
                    .max(inst.dst as usize + 1)
                    .max(inst.lhs as usize + 1)
                    .max(inst.rhs as usize + 1)
                    .max(desired + 1);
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
                    || x == IrOp::CallIndirect as u16
                    || x == IrOp::FSqrt64 as u16 =>
                {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                }
                x if (x >= IrOp::Add as u16 && x <= IrOp::Shr as u16)
                    || (x >= IrOp::CmpEq as u16 && x <= IrOp::CmpGe as u16)
                    || x == IrOp::Load64 as u16
                    || x == IrOp::Store8 as u16
                    || x == IrOp::Store32 as u16
                    || (x >= IrOp::FAdd64 as u16 && x <= IrOp::FDiv64 as u16)
                    || x == IrOp::FCmpLt64 as u16
                    || x == IrOp::AtomicRmw as u16 =>
                {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                    inst.rhs = resolve_copy(inst.rhs, &copy_of);
                }
                x if x == IrOp::AtomicCmpXchg as u16 => {
                    inst.lhs = resolve_copy(inst.lhs, &copy_of);
                    inst.rhs = resolve_copy(inst.rhs, &copy_of);
                    let desired = resolve_copy(((inst.imm >> 16) & 0xFFFF) as u16, &copy_of);
                    inst.imm = (inst.imm & !(0xFFFFi64 << 16)) | ((desired as i64) << 16);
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
                || op == IrOp::AtomicRmw as u16
                || op == IrOp::AtomicCmpXchg as u16
                || op == IrOp::Fence as u16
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
                        || x == IrOp::GlobalAddr as u16
                        || x == IrOp::Fence as u16 => {}
                    x if x == IrOp::Copy as u16
                        || x == IrOp::Neg as u16
                        || x == IrOp::BrIfZero as u16
                        || x == IrOp::Ret as u16
                        || x == IrOp::Arg as u16
                        || x == IrOp::Load8 as u16
                        || x == IrOp::Load32 as u16
                        || x == IrOp::I64ToF64 as u16
                        || x == IrOp::F64ToI64 as u16
                        || x == IrOp::CallIndirect as u16
                        || x == IrOp::FSqrt64 as u16 =>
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
                        || x == IrOp::FCmpLt64 as u16
                        || x == IrOp::AtomicRmw as u16 =>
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
                    x if x == IrOp::AtomicCmpXchg as u16 => {
                        if (inst.lhs as usize) < use_count.len() {
                            use_count[inst.lhs as usize] =
                                use_count[inst.lhs as usize].saturating_add(1);
                        }
                        if (inst.rhs as usize) < use_count.len() {
                            use_count[inst.rhs as usize] =
                                use_count[inst.rhs as usize].saturating_add(1);
                        }
                        let desired = ((inst.imm >> 16) & 0xFFFF) as usize;
                        if desired < use_count.len() {
                            use_count[desired] = use_count[desired].saturating_add(1);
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
                        || x == IrOp::FSqrt64 as u16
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
            x if x == IrOp::AtomicRmw as u16 => {
                let width = (inst.imm & 0xFF) as u8;
                let subop = ((inst.imm >> 8) & 0xFF) as u8;
                if !(width == 1 || width == 4 || width == 8) || subop > 5 {
                    return Err(format!("invalid AtomicRmw imm {:#x}", inst.imm));
                }
                if subop <= 2 {
                    ra.emit_load(&mut out, 1, inst.lhs, &mut rax_vreg); // rcx = ptr
                    ra.emit_load(&mut out, 0, inst.rhs, &mut rax_vreg); // rax = operand
                    if subop == 1 {
                        out.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                    }
                    if subop <= 1 {
                        match width {
                            8 => out.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x01]), // lock xadd [rcx], rax
                            4 => out.extend_from_slice(&[0xF0, 0x0F, 0xC1, 0x01]),       // lock xadd [rcx], eax
                            _ => out.extend_from_slice(&[
                                0xF0, 0x0F, 0xC0, 0x01, // lock xadd [rcx], al
                                0x0F, 0xB6, 0xC0,       // movzx eax, al
                            ]),
                        }
                    } else {
                        match width {
                            8 => out.extend_from_slice(&[0x48, 0x87, 0x01]), // xchg [rcx], rax
                            4 => out.extend_from_slice(&[0x87, 0x01]),       // xchg [rcx], eax
                            _ => out.extend_from_slice(&[
                                0x86, 0x01,       // xchg [rcx], al
                                0x0F, 0xB6, 0xC0, // movzx eax, al
                            ]),
                        }
                    }
                } else {
                    let alu_op: u8 = match subop {
                        3 => 0x21, // and rdx, rax
                        4 => 0x09, // or  rdx, rax
                        _ => 0x31, // xor rdx, rax
                    };
                    ra.emit_load(&mut out, 1, inst.lhs, &mut rax_vreg); // rcx = ptr
                    ra.emit_load(&mut out, 2, inst.rhs, &mut rax_vreg); // rdx = operand
                    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC2]); // movq xmm0, rdx
                    match width {
                        8 => out.extend_from_slice(&[0x48, 0x8B, 0x01]), // mov rax, [rcx]
                        4 => out.extend_from_slice(&[0x8B, 0x01]),       // mov eax, [rcx]
                        _ => out.extend_from_slice(&[0x0F, 0xB6, 0x01]), // movzx eax, byte ptr [rcx]
                    }
                    let loop_top = out.len();
                    out.extend_from_slice(&[
                        0x66, 0x48, 0x0F, 0x7E, 0xC2, // movq rdx, xmm0
                        0x48, alu_op, 0xC2,           // {and,or,xor} rdx, rax
                    ]);
                    out.push(0xF0);
                    if width == 8 {
                        out.push(0x48);
                    }
                    out.extend_from_slice(&[0x0F, if width == 1 { 0xB0 } else { 0xB1 }, 0x11]);
                    out.push(0x75); // jnz loop_top
                    let rel8 = ((loop_top as i32) - ((out.len() as i32) + 1)) as i8 as u8;
                    out.push(rel8);
                    if width == 1 {
                        out.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
                    }
                }
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::AtomicCmpXchg as u16 => {
                let width = (inst.imm & 0xFF) as u8;
                let want_flag = ((inst.imm >> 8) & 1) != 0;
                let desired = ((inst.imm >> 16) & 0xFFFF) as u16;
                if !(width == 1 || width == 4 || width == 8) {
                    return Err(format!("invalid AtomicCmpXchg width {width}"));
                }
                ra.emit_load(&mut out, 1, inst.lhs, &mut rax_vreg); // rcx = ptr
                ra.emit_load(&mut out, 2, desired, &mut rax_vreg);  // rdx = desired
                ra.emit_load(&mut out, 0, inst.rhs, &mut rax_vreg); // rax = expected
                out.push(0xF0);
                if width == 8 {
                    out.push(0x48);
                }
                out.extend_from_slice(&[0x0F, if width == 1 { 0xB0 } else { 0xB1 }, 0x11]);
                if want_flag {
                    out.extend_from_slice(&[0x0F, 0x94, 0xC0, 0x0F, 0xB6, 0xC0]); // sete al; movzx eax, al
                } else if width == 1 {
                    out.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
                } else if width == 4 {
                    out.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax
                }
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == IrOp::Fence as u16 => {
                out.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
                rax_vreg = -1;
            }
            x if x == IrOp::FSqrt64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0xF2, 0x0F, 0x51, 0xC0,       // sqrtsd xmm0, xmm0
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                ]);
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
/// intra-module `call` fixups (x86-64 `call rel32` or ARM Thumb-2 `bl rel24`).
pub fn codegen_module_cpu(module: &IrModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    let mut code = Vec::with_capacity(module.insts.len() * 24 + module.funcs.len() * 64);
    let mut metas = Vec::with_capacity(module.funcs.len());
    let mut all_relocs: Vec<CallReloc> = Vec::new();
    let mut all_code_relocs: Vec<CodeReloc> = Vec::new();

    for (func_idx, f) in module.funcs.iter().enumerate() {
        if abi == TargetAbi::ArmThumb2M {
            while (code.len() & 3) != 0 {
                code.push(0x00);
            }
        } else {
            // Align each x86-64 function to 16 bytes
            while (code.len() & 15) != 0 {
                code.push(0xCC);
            }
        }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        let (bytes, relocs, code_relocs) = if abi == TargetAbi::ArmThumb2M {
            codegen_func_thumb2(slice, f.reg_count, f.param_count, func_idx, module.funcs.len())?
        } else {
            emit_function_x86_64_full(f, slice, abi)?
        };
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
        if abi == TargetAbi::ArmThumb2M {
            let (hw1, hw2) = encode_thumb2_bl_checked(rel)?;
            code[patch_pos..patch_pos + 2].copy_from_slice(&hw1.to_le_bytes());
            code[patch_pos + 2..patch_pos + 4].copy_from_slice(&hw2.to_le_bytes());
        } else {
            code[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
        }
    }

    Ok(CodegenResult {
        abi,
        func_names: module.func_names.clone(),
        func_linkages: module.func_linkages.clone(),
        metas,
        code,
        extern_symbols: module.extern_symbols.clone(),
        data_symbols: module.data_symbols.clone(),
        relocs: all_code_relocs,
    })
}

// ============================================================================
// ARM Cortex-M4/M7/H7 Thumb-2 (`ARMv7E-M` + FPv4-SP) Machine-Code Emitter
// Matches `k_ir_to_thumb2` in `cuda/gpucxx_kernels.cu` byte-for-byte.
// ============================================================================

#[inline]
fn t2_emit_hw(out: &mut Vec<u8>, hw: u16) {
    out.extend_from_slice(&hw.to_le_bytes());
}

#[inline]
fn t2_emit_w(out: &mut Vec<u8>, hw1: u16, hw2: u16) {
    out.extend_from_slice(&hw1.to_le_bytes());
    out.extend_from_slice(&hw2.to_le_bytes());
}

#[inline]
fn t2_movw(out: &mut Vec<u8>, rd: u8, imm16: u16) {
    let imm4 = (imm16 >> 12) & 0xF;
    let i = (imm16 >> 11) & 1;
    let imm3 = (imm16 >> 8) & 7;
    let imm8 = imm16 & 0xFF;
    let hw1 = 0xF240u16 | (i << 10) | imm4;
    let hw2 = (imm3 << 12) | (((rd as u16) & 0xF) << 8) | imm8;
    t2_emit_w(out, hw1, hw2);
}

#[inline]
fn t2_movt(out: &mut Vec<u8>, rd: u8, imm16: u16) {
    let imm4 = (imm16 >> 12) & 0xF;
    let i = (imm16 >> 11) & 1;
    let imm3 = (imm16 >> 8) & 7;
    let imm8 = imm16 & 0xFF;
    let hw1 = 0xF2C0u16 | (i << 10) | imm4;
    let hw2 = (imm3 << 12) | (((rd as u16) & 0xF) << 8) | imm8;
    t2_emit_w(out, hw1, hw2);
}

#[inline]
fn t2_mov_rr(out: &mut Vec<u8>, rd: u8, rm: u8) {
    if rd != rm {
        let hw = 0x4600u16
            | ((((rd as u16) & 8) << 4))
            | (((rm as u16) & 0xF) << 3)
            | ((rd as u16) & 7);
        t2_emit_hw(out, hw);
    }
}

#[inline]
fn t2_cmp_rr(out: &mut Vec<u8>, rn: u8, rm: u8) {
    if rn < 8 && rm < 8 {
        t2_emit_hw(out, 0x4280u16 | (((rm as u16) & 7) << 3) | ((rn as u16) & 7));
    } else {
        let hw = 0x4500u16
            | ((((rn as u16) & 8) << 4))
            | (((rm as u16) & 0xF) << 3)
            | ((rn as u16) & 7);
        t2_emit_hw(out, hw);
    }
}

#[inline]
fn t2_mov_imm32(out: &mut Vec<u8>, rd: u8, val: u32) {
    if val <= 255 && rd < 8 {
        t2_emit_hw(out, 0x2000u16 | (((rd as u16) & 7) << 8) | (val as u16));
        return;
    }
    let lo = (val & 0xFFFF) as u16;
    let hi = ((val >> 16) & 0xFFFF) as u16;
    t2_movw(out, rd, lo);
    if hi != 0 {
        t2_movt(out, rd, hi);
    }
}

#[inline]
fn t2_add_imm(out: &mut Vec<u8>, rd: u8, rn: u8, imm: u32) {
    if rd == 13 && rn == 13 && imm <= 508 && (imm & 3) == 0 {
        if imm > 0 {
            t2_emit_hw(out, 0xB000u16 | ((imm >> 2) as u16));
        }
        return;
    }
    if imm <= 4095 {
        let i = ((imm >> 11) & 1) as u16;
        let imm3 = ((imm >> 8) & 7) as u16;
        let imm8 = (imm & 0xFF) as u16;
        let hw1 = 0xF200u16 | (i << 10) | ((rn as u16) & 0xF);
        let hw2 = (imm3 << 12) | (((rd as u16) & 0xF) << 8) | imm8;
        t2_emit_w(out, hw1, hw2);
    } else {
        t2_mov_imm32(out, 12, imm);
        // add.w rd, rn, r12
        t2_emit_w(out, 0xEB00u16 | ((rn as u16) & 0xF), (((rd as u16) & 0xF) << 8) | 12);
    }
}

#[inline]
fn t2_sub_imm(out: &mut Vec<u8>, rd: u8, rn: u8, imm: u32) {
    if rd == 13 && rn == 13 && imm <= 508 && (imm & 3) == 0 {
        if imm > 0 {
            t2_emit_hw(out, 0xB080u16 | ((imm >> 2) as u16));
        }
        return;
    }
    if imm <= 4095 {
        let i = ((imm >> 11) & 1) as u16;
        let imm3 = ((imm >> 8) & 7) as u16;
        let imm8 = (imm & 0xFF) as u16;
        let hw1 = 0xF2A0u16 | (i << 10) | ((rn as u16) & 0xF);
        let hw2 = (imm3 << 12) | (((rd as u16) & 0xF) << 8) | imm8;
        t2_emit_w(out, hw1, hw2);
    } else {
        t2_mov_imm32(out, 12, imm);
        // sub.w rd, rn, r12
        t2_emit_w(out, 0xEBA0u16 | ((rn as u16) & 0xF), (((rd as u16) & 0xF) << 8) | 12);
    }
}

#[inline]
fn t2_ldr_off(out: &mut Vec<u8>, rt: u8, rn: u8, off: u32) {
    if rn == 13 && rt < 8 && off <= 1020 && (off & 3) == 0 {
        t2_emit_hw(out, 0x9800u16 | (((rt as u16) & 7) << 8) | ((off >> 2) as u16));
    } else if off <= 4095 {
        t2_emit_w(
            out,
            0xF8D0u16 | ((rn as u16) & 0xF),
            (((rt as u16) & 0xF) << 12) | ((off as u16) & 0xFFF),
        );
    } else {
        t2_mov_imm32(out, 12, off);
        t2_emit_w(out, 0xEB00u16 | ((rn as u16) & 0xF), (12u16 << 8) | 12);
        t2_emit_w(out, 0xF8DCu16, ((rt as u16) & 0xF) << 12);
    }
}

#[inline]
fn t2_str_off(out: &mut Vec<u8>, rt: u8, rn: u8, off: u32) {
    if rn == 13 && rt < 8 && off <= 1020 && (off & 3) == 0 {
        t2_emit_hw(out, 0x9000u16 | (((rt as u16) & 7) << 8) | ((off >> 2) as u16));
    } else if off <= 4095 {
        t2_emit_w(
            out,
            0xF8C0u16 | ((rn as u16) & 0xF),
            (((rt as u16) & 0xF) << 12) | ((off as u16) & 0xFFF),
        );
    } else {
        t2_mov_imm32(out, 12, off);
        t2_emit_w(out, 0xEB00u16 | ((rn as u16) & 0xF), (12u16 << 8) | 12);
        t2_emit_w(out, 0xF8CCu16, ((rt as u16) & 0xF) << 12);
    }
}

/// Encode 32-bit Thumb-2 unconditional branch `b.w rel24` (B T4).
#[inline]
pub fn encode_thumb2_b_w(offset: i32) -> (u16, u16) {
    let u = offset as u32;
    let s = (u >> 24) & 1;
    let i1 = (u >> 23) & 1;
    let i2 = (u >> 22) & 1;
    let j1 = (!(i1 ^ s)) & 1;
    let j2 = (!(i2 ^ s)) & 1;
    let imm10 = (u >> 12) & 0x3FF;
    let imm11 = (u >> 1) & 0x7FF;
    let hw1 = (0xF000u32 | (s << 10) | imm10) as u16;
    let hw2 = (0x9000u32 | (j1 << 13) | (j2 << 11) | imm11) as u16;
    (hw1, hw2)
}

/// Encode 32-bit Thumb-2 branch-with-link `bl rel24` (BL T1).
#[inline]
pub fn encode_thumb2_bl(offset: i32) -> (u16, u16) {
    let u = offset as u32;
    let s = (u >> 24) & 1;
    let i1 = (u >> 23) & 1;
    let i2 = (u >> 22) & 1;
    let j1 = (!(i1 ^ s)) & 1;
    let j2 = (!(i2 ^ s)) & 1;
    let imm10 = (u >> 12) & 0x3FF;
    let imm11 = (u >> 1) & 0x7FF;
    let hw1 = (0xF000u32 | (s << 10) | imm10) as u16;
    let hw2 = (0xD000u32 | (j1 << 13) | (j2 << 11) | imm11) as u16;
    (hw1, hw2)
}

/// Encode 32-bit Thumb-2 conditional branch `b<cond>.w rel20` (B T3).
#[inline]
pub fn encode_thumb2_bcond_w(cond: u8, offset: i32) -> (u16, u16) {
    let u = offset as u32;
    let s = (u >> 20) & 1;
    let j2 = (u >> 19) & 1;
    let j1 = (u >> 18) & 1;
    let imm6 = (u >> 12) & 0x3F;
    let imm11 = (u >> 1) & 0x7FF;
    let hw1 = (0xF000u32 | (s << 10) | (((cond as u32) & 0xF) << 6) | imm6) as u16;
    let hw2 = (0x8000u32 | (j1 << 13) | (j2 << 11) | imm11) as u16;
    (hw1, hw2)
}

/// Checked 32-bit Thumb-2 unconditional branch `b.w rel24` (B T4):
/// validates halfword alignment and signed 25-bit range `[-16777216, 16777214]`.
#[inline]
pub fn encode_thumb2_b_w_checked(offset: i32) -> Result<(u16, u16), String> {
    if (offset & 1) != 0 || !(-16_777_216..=16_777_214).contains(&offset) {
        return Err(format!("Thumb-2 b.w offset {offset} out of range or misaligned"));
    }
    Ok(encode_thumb2_b_w(offset))
}

/// Checked 32-bit Thumb-2 branch-with-link `bl rel24` (BL T1):
/// validates halfword alignment and signed 25-bit range `[-16777216, 16777214]`.
#[inline]
pub fn encode_thumb2_bl_checked(offset: i32) -> Result<(u16, u16), String> {
    if (offset & 1) != 0 || !(-16_777_216..=16_777_214).contains(&offset) {
        return Err(format!("Thumb-2 bl offset {offset} out of range or misaligned"));
    }
    Ok(encode_thumb2_bl(offset))
}

/// Checked 32-bit Thumb-2 conditional branch `b<cond>.w rel20` (B T3):
/// validates halfword alignment and signed 21-bit range `[-1048576, 1048574]`.
#[inline]
pub fn encode_thumb2_bcond_w_checked(cond: u8, offset: i32) -> Result<(u16, u16), String> {
    if (offset & 1) != 0 || !(-1_048_576..=1_048_574).contains(&offset) {
        return Err(format!("Thumb-2 bcond.w offset {offset} out of range or misaligned"));
    }
    Ok(encode_thumb2_bcond_w(cond, offset))
}

/// Emit valid 32-bit little-endian ARMv7E-M Thumb-2 (+ FPv4-SP) machine code for a single
/// flat IR function, matching `k_ir_to_thumb2` in `cuda/gpucxx_kernels.cu` byte-for-byte.
///
/// Uses a deterministic 7-register allocator assigning the 7 hottest vregs (`0..256`) to
/// callee-saved ARM registers `[r4, r5, r6, r8, r9, r10, r11]`, emitting direct reg-to-reg
/// Thumb-2/Thumb-16 instructions and zero stack-frame overhead on register-resident leaf functions.
/// Intra-module `IrOp::Call` emits a `bl 0` (`0xF7FF, 0xFFFE`, `-4` SHT_REL addend) plus a
/// `CodeReloc` with `symbol_idx = 0x8000_0000 | target_func` (`R_ARM_THM_CALL`), enabling
/// per-function `.text.<fn>` sections and universal `--gc-sections` dead-code elimination.
pub fn codegen_func_thumb2(
    insts: &[IrInst],
    reg_count: u32,
    param_count: u32,
    _func_idx: usize,
    num_funcs: usize,
) -> Result<(Vec<u8>, Vec<CallReloc>, Vec<CodeReloc>), String> {
    const T2_REG_POOL: [u8; 7] = [4, 5, 6, 8, 9, 10, 11];

    let mut reg_uses = [0u16; MAX_TRACKED_REGS];
    let mut max_call_args: u32 = 0;
    let mut local_alloca_bytes: u32 = 0;
    let mut max_reg = reg_count;
    let mut has_call = false;
    let mut seen_non_param = false;
    let mut need_param_save = false;

    let bump_use = |uses: &mut [u16; MAX_TRACKED_REGS], r: u16| {
        let idx = r as usize;
        if idx < MAX_TRACKED_REGS {
            uses[idx] = uses[idx].saturating_add(1);
        }
    };

    for inst in insts {
        if inst.op != 0 && inst.op != 24 {
            seen_non_param = true;
        }
        match inst.op {
            0 | 20 | 21 | 46 => {}
            1 | 42 => bump_use(&mut reg_uses, inst.dst),
            2 | 13 | 29 | 31 | 37 | 38 | 47 => {
                bump_use(&mut reg_uses, inst.dst);
                bump_use(&mut reg_uses, inst.lhs);
            }
            30 | 32 => {
                bump_use(&mut reg_uses, inst.lhs);
                bump_use(&mut reg_uses, inst.rhs);
            }
            3..=12 | 14..=19 | 27 | 28 | 33..=36 | 39 | 44 => {
                bump_use(&mut reg_uses, inst.dst);
                bump_use(&mut reg_uses, inst.lhs);
                bump_use(&mut reg_uses, inst.rhs);
            }
            22 | 23 => bump_use(&mut reg_uses, inst.lhs),
            24 => {
                if seen_non_param && inst.imm < 4 {
                    need_param_save = true;
                }
                bump_use(&mut reg_uses, inst.dst);
            }
            25 => {
                has_call = true;
                if inst.imm >= 0 {
                    let cnt = ((inst.imm + 1) as u32).min(16);
                    if cnt > max_call_args {
                        max_call_args = cnt;
                    }
                }
                bump_use(&mut reg_uses, inst.lhs);
            }
            26 | 41 => {
                has_call = true;
                bump_use(&mut reg_uses, inst.dst);
            }
            40 => {
                if inst.imm >= 0 {
                    let sz = (inst.lhs as u32).max(1);
                    let end = (inst.imm as u32).saturating_add(sz);
                    if end > local_alloca_bytes {
                        local_alloca_bytes = end;
                    }
                }
                if (inst.dst as u32) + 1 > max_reg {
                    max_reg = (inst.dst as u32) + 1;
                }
                bump_use(&mut reg_uses, inst.dst);
            }
            43 => {
                has_call = true;
                bump_use(&mut reg_uses, inst.dst);
                bump_use(&mut reg_uses, inst.lhs);
            }
            45 => {
                let desired = ((inst.imm >> 16) & 0xFFFF) as u16;
                bump_use(&mut reg_uses, desired);
                bump_use(&mut reg_uses, inst.dst);
                bump_use(&mut reg_uses, inst.lhs);
                bump_use(&mut reg_uses, inst.rhs);
            }
            _ => {}
        }
    }

    // Greedy deterministic 7-register allocation over callee-saved [r4, r5, r6, r8, r9, r10, r11]
    let mut vreg_phys = [-1i8; MAX_TRACKED_REGS];
    let mut vreg_spill = [-1i16; MAX_TRACKED_REGS];
    let mut save_mask: u16 = 0;

    for &phys in &T2_REG_POOL {
        let mut best_r: usize = MAX_TRACKED_REGS;
        let mut best_u: u16 = 0;
        for r in 0..MAX_TRACKED_REGS {
            if vreg_phys[r] == -1 && reg_uses[r] > best_u {
                best_u = reg_uses[r];
                best_r = r;
            }
        }
        if best_r == MAX_TRACKED_REGS {
            break;
        }
        vreg_phys[best_r] = phys as i8;
        save_mask |= 1u16 << phys;
    }

    let mut n_spills_tracked: u32 = 0;
    for r in 0..MAX_TRACKED_REGS {
        if vreg_phys[r] == -1 && reg_uses[r] > 0 {
            vreg_spill[r] = n_spills_tracked as i16;
            n_spills_tracked += 1;
        }
    }
    let extra_spills = if (max_reg as usize) > MAX_TRACKED_REGS {
        max_reg - (MAX_TRACKED_REGS as u32)
    } else {
        0
    };
    let n_spills = n_spills_tracked + extra_spills;

    let need_push = save_mask != 0 || has_call;
    let pushed_bytes: u32 = if need_push {
        (save_mask.count_ones() + 1) * 4 // saved regs + lr
    } else {
        0
    };

    // Stack frame layout (all offsets from SP):
    //   [sp + 0 .. out_arg_bytes]                 : outgoing stack args (arg4..arg15)
    //   [sp + param_save_base .. +param_save_bytes]: saved incoming r0..r3 (only if Param after non-Param)
    //   [sp + spill_base + 4*slot]                : spilled 32-bit vregs only
    //   [sp + alloca_base + imm]                  : local StackAddr alloca region
    // Padded to 8-byte SP alignment at call sites when has_call == true.
    let out_arg_bytes = max_call_args.saturating_sub(4) * 4;
    let param_save_base = out_arg_bytes;
    let param_save_bytes = if need_param_save && param_count > 0 {
        16u32
    } else {
        0u32
    };
    let spill_base = param_save_base + param_save_bytes;
    let alloca_base = (spill_base + n_spills * 4 + 3) & !3;
    let local_alloca_aligned = (local_alloca_bytes + 3) & !3;
    let raw_frame = alloca_base + local_alloca_aligned;
    let mut frame = (raw_frame + 3) & !3;
    if has_call && ((pushed_bytes + frame) & 7) != 0 {
        frame += 4;
    }

    let mut out = Vec::with_capacity(insts.len() * 8 + 32);
    let mut label_pos = [0usize; MAX_LABELS];
    let mut fixups: Vec<(usize, usize, bool)> = Vec::new(); // (patch_off, label_id, is_beq)
    let call_relocs: Vec<CallReloc> = Vec::new();
    let mut code_relocs: Vec<CodeReloc> = Vec::new();

    // Compact Prologue: only push used callee-saved regs (+ lr if needed), skip sub sp when frame == 0
    if need_push {
        if (save_mask & 0x0F00) == 0 {
            t2_emit_hw(&mut out, 0xB500u16 | (save_mask & 0xFF)); // push {low_regs, lr}
        } else {
            t2_emit_w(&mut out, 0xE92D, 0x4000u16 | save_mask); // push.w {regs, lr}
        }
    }
    if frame > 0 {
        t2_sub_imm(&mut out, 13, 13, frame);
    }
    if need_param_save {
        let save_regs = param_count.min(4);
        for p in 0..save_regs {
            t2_str_off(&mut out, p as u8, 13, param_save_base + p * 4);
        }
    }

    let phys_of = |r: u16| -> i8 {
        let idx = r as usize;
        if idx < MAX_TRACKED_REGS {
            vreg_phys[idx]
        } else {
            -1
        }
    };
    let spill_off = |r: u16| -> u32 {
        let idx = r as usize;
        let slot = if idx < MAX_TRACKED_REGS {
            vreg_spill[idx].max(0) as u32
        } else {
            n_spills_tracked + (r as u32 - MAX_TRACKED_REGS as u32)
        };
        spill_base + slot * 4
    };
    let load_vreg = |out: &mut Vec<u8>, scratch: u8, r: u16| -> u8 {
        let p = phys_of(r);
        if p >= 0 {
            p as u8
        } else {
            t2_ldr_off(out, scratch, 13, spill_off(r));
            scratch
        }
    };
    let load_vreg_into = |out: &mut Vec<u8>, dst_phys: u8, r: u16| {
        let p = phys_of(r);
        if p >= 0 {
            t2_mov_rr(out, dst_phys, p as u8);
        } else {
            t2_ldr_off(out, dst_phys, 13, spill_off(r));
        }
    };
    let store_vreg = |out: &mut Vec<u8>, r: u16, src_phys: u8| {
        let p = phys_of(r);
        if p >= 0 {
            t2_mov_rr(out, p as u8, src_phys);
        } else {
            t2_str_off(out, src_phys, 13, spill_off(r));
        }
    };
    let dst_reg = |r: u16, fallback: u8| -> u8 {
        let p = phys_of(r);
        if p >= 0 { p as u8 } else { fallback }
    };
    let finish_dst = |out: &mut Vec<u8>, r: u16, reg_used: u8| {
        if phys_of(r) < 0 {
            t2_str_off(out, reg_used, 13, spill_off(r));
        }
    };

    for &inst in insts {
        match inst.op {
            0 => {} // Nop
            1 => {
                // ConstI64 (low 32 bits)
                let rd = dst_reg(inst.dst, 0);
                t2_mov_imm32(&mut out, rd, inst.imm as u32);
                finish_dst(&mut out, inst.dst, rd);
            }
            2 => {
                // Copy
                let pd = phys_of(inst.dst);
                let pl = phys_of(inst.lhs);
                if pd >= 0 && pl >= 0 {
                    t2_mov_rr(&mut out, pd as u8, pl as u8);
                } else if pd >= 0 {
                    t2_ldr_off(&mut out, pd as u8, 13, spill_off(inst.lhs));
                } else if pl >= 0 {
                    t2_str_off(&mut out, pl as u8, 13, spill_off(inst.dst));
                } else {
                    t2_ldr_off(&mut out, 0, 13, spill_off(inst.lhs));
                    t2_str_off(&mut out, 0, 13, spill_off(inst.dst));
                }
            }
            3 => {
                // Add
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                if rd < 8 && rn < 8 && rm < 8 {
                    t2_emit_hw(
                        &mut out,
                        0x1800u16 | ((rm as u16) << 6) | ((rn as u16) << 3) | (rd as u16),
                    );
                } else {
                    t2_emit_w(&mut out, 0xEB00u16 | (rn as u16), ((rd as u16) << 8) | (rm as u16));
                }
                finish_dst(&mut out, inst.dst, rd);
            }
            4 => {
                // Sub
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                if rd < 8 && rn < 8 && rm < 8 {
                    t2_emit_hw(
                        &mut out,
                        0x1A00u16 | ((rm as u16) << 6) | ((rn as u16) << 3) | (rd as u16),
                    );
                } else {
                    t2_emit_w(&mut out, 0xEBA0u16 | (rn as u16), ((rd as u16) << 8) | (rm as u16));
                }
                finish_dst(&mut out, inst.dst, rd);
            }
            5 => {
                // Mul: mul.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(
                    &mut out,
                    0xFB00u16 | (rn as u16),
                    0xF000u16 | ((rd as u16) << 8) | (rm as u16),
                );
                finish_dst(&mut out, inst.dst, rd);
            }
            6 => {
                // Div: sdiv rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(
                    &mut out,
                    0xFB90u16 | (rn as u16),
                    0xF0F0u16 | ((rd as u16) << 8) | (rm as u16),
                );
                finish_dst(&mut out, inst.dst, rd);
            }
            7 => {
                // Rem: sdiv r2, rn, rm; mls rd, r2, rm, rn
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xFB90u16 | (rn as u16), 0xF2F0u16 | (rm as u16));
                t2_emit_w(
                    &mut out,
                    0xFB02u16,
                    ((rn as u16) << 12) | ((rd as u16) << 8) | 0x0010u16 | (rm as u16),
                );
                finish_dst(&mut out, inst.dst, rd);
            }
            8 => {
                // BitAnd: and.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEA00u16 | (rn as u16), ((rd as u16) << 8) | (rm as u16));
                finish_dst(&mut out, inst.dst, rd);
            }
            9 => {
                // BitOr: orr.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEA40u16 | (rn as u16), ((rd as u16) << 8) | (rm as u16));
                finish_dst(&mut out, inst.dst, rd);
            }
            10 => {
                // BitXor: eor.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEA80u16 | (rn as u16), ((rd as u16) << 8) | (rm as u16));
                finish_dst(&mut out, inst.dst, rd);
            }
            11 => {
                // Shl: lsl.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(
                    &mut out,
                    0xFA00u16 | (rn as u16),
                    0xF000u16 | ((rd as u16) << 8) | (rm as u16),
                );
                finish_dst(&mut out, inst.dst, rd);
            }
            12 => {
                // Shr (arithmetic): asr.w rd, rn, rm
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(
                    &mut out,
                    0xFA40u16 | (rn as u16),
                    0xF000u16 | ((rd as u16) << 8) | (rm as u16),
                );
                finish_dst(&mut out, inst.dst, rd);
            }
            13 => {
                // Neg
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                if rd < 8 && rn < 8 {
                    t2_emit_hw(&mut out, 0x4240u16 | ((rn as u16) << 3) | (rd as u16));
                } else {
                    t2_emit_w(&mut out, 0xF1C0u16 | (rn as u16), (rd as u16) << 8);
                }
                finish_dst(&mut out, inst.dst, rd);
            }
            14..=19 => {
                // CmpEq, CmpNe, CmpLt, CmpLe, CmpGt, CmpGe
                let it_hw: u16 = match inst.op {
                    14 => 0xBF0C, // ite eq
                    15 => 0xBF14, // ite ne
                    16 => 0xBFB4, // ite lt
                    17 => 0xBFD4, // ite le
                    18 => 0xBFCC, // ite gt
                    _ => 0xBFAC,  // ite ge
                };
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                t2_cmp_rr(&mut out, rn, rm);
                t2_emit_hw(&mut out, it_hw);
                let pd = phys_of(inst.dst);
                if pd >= 0 && pd < 8 {
                    let rd = pd as u16;
                    t2_emit_hw(&mut out, 0x2001u16 | (rd << 8));
                    t2_emit_hw(&mut out, 0x2000u16 | (rd << 8));
                } else {
                    t2_emit_hw(&mut out, 0x2001);
                    t2_emit_hw(&mut out, 0x2000);
                    store_vreg(&mut out, inst.dst, 0);
                }
            }
            20 => {
                // Label
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("too many labels".into());
                }
                label_pos[inst.imm as usize] = out.len();
            }
            21 => {
                // Jmp: b.w rel24
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("label id out of range".into());
                }
                if fixups.len() >= MAX_FIXUPS {
                    return Err("too many branch fixups".into());
                }
                let patch = out.len();
                t2_emit_w(&mut out, 0xF000, 0x9000);
                fixups.push((patch, inst.imm as usize, false));
            }
            22 => {
                // BrIfZero: cmp rn, #0; beq.w rel20
                if inst.imm < 0 || (inst.imm as usize) >= MAX_LABELS {
                    return Err("label id out of range".into());
                }
                if fixups.len() >= MAX_FIXUPS {
                    return Err("too many branch fixups".into());
                }
                let rn = load_vreg(&mut out, 0, inst.lhs);
                if rn < 8 {
                    t2_emit_hw(&mut out, 0x2800u16 | ((rn as u16) << 8));
                } else {
                    t2_emit_w(&mut out, 0xF1B0u16 | (rn as u16), 0x0F00);
                }
                let patch = out.len();
                t2_emit_w(&mut out, 0xF000, 0x8000);
                fixups.push((patch, inst.imm as usize, true));
            }
            23 => {
                // Ret
                load_vreg_into(&mut out, 0, inst.lhs);
                if frame > 0 {
                    t2_add_imm(&mut out, 13, 13, frame);
                }
                if need_push {
                    if (save_mask & 0x0F00) == 0 {
                        t2_emit_hw(&mut out, 0xBD00u16 | (save_mask & 0xFF)); // pop {low_regs, pc}
                    } else {
                        t2_emit_w(&mut out, 0xE8BD, 0x8000u16 | save_mask); // pop.w {regs, pc}
                    }
                } else {
                    t2_emit_hw(&mut out, 0x4770); // bx lr
                }
            }
            24 => {
                // Param
                if inst.imm < 0 || inst.imm >= 16 {
                    return Err("param index out of range".into());
                }
                let p = inst.imm as u32;
                if p < 4 {
                    if need_param_save && param_count > 0 {
                        let rd = dst_reg(inst.dst, 0);
                        t2_ldr_off(&mut out, rd, 13, param_save_base + p * 4);
                        finish_dst(&mut out, inst.dst, rd);
                    } else {
                        store_vreg(&mut out, inst.dst, p as u8);
                    }
                } else {
                    let stack_off = frame + pushed_bytes + (p - 4) * 4;
                    let rd = dst_reg(inst.dst, 12);
                    t2_ldr_off(&mut out, rd, 13, stack_off);
                    finish_dst(&mut out, inst.dst, rd);
                }
            }
            25 => {
                // Arg
                if inst.imm < 0 || inst.imm >= 16 {
                    return Err("arg index out of range".into());
                }
                let a = inst.imm as u32;
                if a < 4 {
                    load_vreg_into(&mut out, a as u8, inst.lhs);
                } else {
                    let rn = load_vreg(&mut out, 12, inst.lhs);
                    t2_str_off(&mut out, rn, 13, (a - 4) * 4);
                }
            }
            26 => {
                // Call (intra-module direct bl 0 with R_ARM_THM_CALL reloc for --gc-sections)
                if inst.imm < 0 || (inst.imm as u64) >= (num_funcs as u64) {
                    return Err(format!(
                        "Thumb-2 Call target {} out of bounds (num_funcs={num_funcs})",
                        inst.imm
                    ));
                }
                let patch = out.len() as u32;
                t2_emit_w(&mut out, 0xF7FF, 0xFFFE); // bl placeholder (-4 addend)
                code_relocs.push(CodeReloc {
                    code_offset: patch,
                    symbol_idx: 0x8000_0000u32 | (inst.imm as u32),
                    kind: RelocKind::CallRel32 as u32,
                });
                store_vreg(&mut out, inst.dst, 0);
            }
            27 => {
                // Load64 (32-bit word at base + idx*8 on 32-bit MCU)
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEB00u16 | (rn as u16), 0x00C0u16 | (rm as u16)); // add.w r0, rn, rm, lsl #3
                t2_emit_w(&mut out, 0xF8D0, (rd as u16) << 12); // ldr.w rd, [r0, #0]
                finish_dst(&mut out, inst.dst, rd);
            }
            28 => {
                // Store64 (32-bit word at base + idx*8)
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rv = load_vreg(&mut out, 2, inst.dst);
                t2_emit_w(&mut out, 0xEB00u16 | (rn as u16), 0x00C0u16 | (rm as u16)); // add.w r0, rn, rm, lsl #3
                t2_emit_w(&mut out, 0xF8C0, (rv as u16) << 12); // str.w rv, [r0, #0]
            }
            29 => {
                // Load8: ldrb.w rd, [rn, #0]
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xF890u16 | (rn as u16), (rd as u16) << 12);
                finish_dst(&mut out, inst.dst, rd);
            }
            30 => {
                // Store8: strb.w rm, [rn, #0]
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                t2_emit_w(&mut out, 0xF880u16 | (rn as u16), (rm as u16) << 12);
            }
            31 => {
                // Load32: ldr.w rd, [rn, #0]
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xF8D0u16 | (rn as u16), (rd as u16) << 12);
                finish_dst(&mut out, inst.dst, rd);
            }
            32 => {
                // Store32: str.w rm, [rn, #0]
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                t2_emit_w(&mut out, 0xF8C0u16 | (rn as u16), (rm as u16) << 12);
            }
            33..=36 => {
                // FAdd64/FSub64/FMul64/FDiv64 via VFPv4-SP (Cortex-M4F/M7/H7)
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEE00, ((rn as u16) << 12) | 0x0A10); // vmov s0, rn
                t2_emit_w(&mut out, 0xEE00, ((rm as u16) << 12) | 0x0A90); // vmov s1, rm
                match inst.op {
                    33 => t2_emit_w(&mut out, 0xEE30, 0x0A20), // vadd.f32 s0, s0, s1
                    34 => t2_emit_w(&mut out, 0xEE30, 0x0A60), // vsub.f32 s0, s0, s1
                    35 => t2_emit_w(&mut out, 0xEE20, 0x0A20), // vmul.f32 s0, s0, s1
                    _ => t2_emit_w(&mut out, 0xEE80, 0x0A20),  // vdiv.f32 s0, s0, s1
                }
                t2_emit_w(&mut out, 0xEE10, ((rd as u16) << 12) | 0x0A10); // vmov rd, s0
                finish_dst(&mut out, inst.dst, rd);
            }
            37 => {
                // I64ToF64 -> vcvt.f32.s32 s0, s0
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEE00, ((rn as u16) << 12) | 0x0A10); // vmov s0, rn
                t2_emit_w(&mut out, 0xEEB8, 0x0AC0); // vcvt.f32.s32 s0, s0
                t2_emit_w(&mut out, 0xEE10, ((rd as u16) << 12) | 0x0A10); // vmov rd, s0
                finish_dst(&mut out, inst.dst, rd);
            }
            38 => {
                // F64ToI64 -> vcvt.s32.f32 s0, s0
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEE00, ((rn as u16) << 12) | 0x0A10); // vmov s0, rn
                t2_emit_w(&mut out, 0xEEBD, 0x0AC0); // vcvt.s32.f32 s0, s0
                t2_emit_w(&mut out, 0xEE10, ((rd as u16) << 12) | 0x0A10); // vmov rd, s0
                finish_dst(&mut out, inst.dst, rd);
            }
            39 => {
                // FCmpLt64 -> vcmp.f32 s0, s1; vmrs apsr_nzcv, fpscr; ite mi; mov rd, #1; mov rd, #0
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rm = load_vreg(&mut out, 1, inst.rhs);
                t2_emit_w(&mut out, 0xEE00, ((rn as u16) << 12) | 0x0A10); // vmov s0, rn
                t2_emit_w(&mut out, 0xEE00, ((rm as u16) << 12) | 0x0A90); // vmov s1, rm
                t2_emit_w(&mut out, 0xEEB4, 0x0A60); // vcmp.f32 s0, s1
                t2_emit_w(&mut out, 0xEEF1, 0xFA10); // vmrs apsr_nzcv, fpscr
                t2_emit_hw(&mut out, 0xBF4C); // ite mi
                let pd = phys_of(inst.dst);
                if pd >= 0 && pd < 8 {
                    let rd = pd as u16;
                    t2_emit_hw(&mut out, 0x2001u16 | (rd << 8));
                    t2_emit_hw(&mut out, 0x2000u16 | (rd << 8));
                } else {
                    t2_emit_hw(&mut out, 0x2001);
                    t2_emit_hw(&mut out, 0x2000);
                    store_vreg(&mut out, inst.dst, 0);
                }
            }
            40 => {
                // StackAddr: add.w rd, sp, #(alloca_base + imm)
                let off = alloca_base.saturating_add(inst.imm.max(0) as u32);
                let rd = dst_reg(inst.dst, 0);
                t2_add_imm(&mut out, rd, 13, off);
                finish_dst(&mut out, inst.dst, rd);
            }
            41 => {
                // CallExtern: bl 0 (-4 stub) + RelocKind::CallRel32 -> R_ARM_THM_CALL (10)
                let patch = out.len() as u32;
                t2_emit_w(&mut out, 0xF7FF, 0xFFFE);
                code_relocs.push(CodeReloc {
                    code_offset: patch,
                    symbol_idx: inst.imm as u32,
                    kind: RelocKind::CallRel32 as u32,
                });
                store_vreg(&mut out, inst.dst, 0);
            }
            42 => {
                // GlobalAddr: align to 4, then:
                //   ldr.w rd, [pc, #4]  (0xF8DF, (rd << 12) | 4)
                //   b.n   +6            (0xE002)
                //   nop                 (0xBF00)
                //   .word 0             -> RelocKind::RipRel32 -> R_ARM_ABS32 (2)
                if (out.len() & 3) != 0 {
                    t2_emit_hw(&mut out, 0xBF00);
                }
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xF8DF, ((rd as u16) << 12) | 0x0004);
                t2_emit_hw(&mut out, 0xE002);
                t2_emit_hw(&mut out, 0xBF00);
                let word_off = out.len() as u32;
                out.extend_from_slice(&0u32.to_le_bytes());
                code_relocs.push(CodeReloc {
                    code_offset: word_off,
                    symbol_idx: inst.imm as u32,
                    kind: RelocKind::RipRel32 as u32,
                });
                finish_dst(&mut out, inst.dst, rd);
            }
            43 => {
                // CallIndirect: blx rn; store r0 -> dst
                let rn = load_vreg(&mut out, 12, inst.lhs);
                t2_emit_hw(&mut out, 0x4780u16 | ((rn as u16) << 3)); // blx rn
                store_vreg(&mut out, inst.dst, 0);
            }
            44 => {
                // AtomicRmw: dmb sy; ldrex/op/strex loop; dmb sy
                // 32-bit ARMv7E-M only supports 1-byte (ldrexb/strexb) and 4-byte (ldrex/strex)
                // single-register exclusives; reject width == 8 instead of silently truncating.
                let width = (inst.imm & 0xFF) as u8;
                let subop = ((inst.imm >> 8) & 0xFF) as u8;
                if !(width == 1 || width == 4) || subop > 5 {
                    return Err(format!("invalid Thumb-2 AtomicRmw width={width} subop={subop}"));
                }
                load_vreg_into(&mut out, 1, inst.lhs); // r1 = ptr
                load_vreg_into(&mut out, 2, inst.rhs); // r2 = val
                t2_emit_w(&mut out, 0xF3BF, 0x8F5F); // dmb sy
                let loop_pos = out.len();
                if width == 1 {
                    t2_emit_w(&mut out, 0xE8D1, 0x0F4F); // ldrexb r0, [r1]
                } else {
                    t2_emit_w(&mut out, 0xE851, 0x0F00); // ldrex r0, [r1, #0]
                }
                match subop {
                    0 => t2_emit_w(&mut out, 0xEB00, 0x0302), // add.w r3, r0, r2
                    1 => t2_emit_w(&mut out, 0xEBA0, 0x0302), // sub.w r3, r0, r2
                    2 => t2_emit_hw(&mut out, 0x4613),        // mov r3, r2
                    3 => t2_emit_w(&mut out, 0xEA00, 0x0302), // and.w r3, r0, r2
                    4 => t2_emit_w(&mut out, 0xEA40, 0x0302), // orr.w r3, r0, r2
                    _ => t2_emit_w(&mut out, 0xEA80, 0x0302), // eor.w r3, r0, r2
                }
                if width == 1 {
                    t2_emit_w(&mut out, 0xE8C1, 0x3F4C); // strexb r12, r3, [r1]
                } else {
                    t2_emit_w(&mut out, 0xE841, 0x3C00); // strex r12, r3, [r1, #0]
                }
                t2_emit_w(&mut out, 0xF1BC, 0x0F00); // cmp.w r12, #0
                let br_pos = out.len();
                let (hw1, hw2) =
                    encode_thumb2_bcond_w_checked(1, (loop_pos as i32) - (br_pos as i32 + 4))?;
                t2_emit_w(&mut out, hw1, hw2); // bne.w loop_pos
                t2_emit_w(&mut out, 0xF3BF, 0x8F5F); // dmb sy
                store_vreg(&mut out, inst.dst, 0);
            }
            45 => {
                // AtomicCmpXchg: dmb sy; ldrex/cmp/strex loop; dmb sy
                // Reject 64-bit width == 8 on 32-bit ARMv7E-M instead of silently truncating.
                let width = (inst.imm & 0xFF) as u8;
                let want_flag = ((inst.imm >> 8) & 1) != 0;
                let desired = ((inst.imm >> 16) & 0xFFFF) as u16;
                if !(width == 1 || width == 4) {
                    return Err(format!("invalid Thumb-2 AtomicCmpXchg width={width}"));
                }
                load_vreg_into(&mut out, 1, inst.lhs); // r1 = ptr
                load_vreg_into(&mut out, 2, inst.rhs); // r2 = expected
                load_vreg_into(&mut out, 3, desired);  // r3 = desired
                if width == 1 {
                    t2_emit_hw(&mut out, 0xB2D2); // uxtb r2, r2
                }
                t2_emit_w(&mut out, 0xF3BF, 0x8F5F); // dmb sy
                let loop_pos = out.len();
                if width == 1 {
                    t2_emit_w(&mut out, 0xE8D1, 0x0F4F); // ldrexb r0, [r1]
                } else {
                    t2_emit_w(&mut out, 0xE851, 0x0F00); // ldrex r0, [r1, #0]
                }
                t2_emit_hw(&mut out, 0x4290); // cmp r0, r2
                let fail_br_pos = out.len();
                t2_emit_w(&mut out, 0xF000, 0x8000); // bne.w fail_label (patched below)
                if width == 1 {
                    t2_emit_w(&mut out, 0xE8C1, 0x3F4C); // strexb r12, r3, [r1]
                } else {
                    t2_emit_w(&mut out, 0xE841, 0x3C00); // strex r12, r3, [r1, #0]
                }
                t2_emit_w(&mut out, 0xF1BC, 0x0F00); // cmp.w r12, #0
                let retry_br_pos = out.len();
                let (rhw1, rhw2) = encode_thumb2_bcond_w_checked(
                    1,
                    (loop_pos as i32) - (retry_br_pos as i32 + 4),
                )?;
                t2_emit_w(&mut out, rhw1, rhw2); // bne.w loop_pos
                if want_flag {
                    t2_emit_hw(&mut out, 0x2001); // mov r0, #1
                    t2_emit_hw(&mut out, 0xE000); // b.n +2 (skip mov r0, #0)
                }
                let fail_pos = out.len();
                let (fhw1, fhw2) = encode_thumb2_bcond_w_checked(
                    1,
                    (fail_pos as i32) - (fail_br_pos as i32 + 4),
                )?;
                out[fail_br_pos..fail_br_pos + 2].copy_from_slice(&fhw1.to_le_bytes());
                out[fail_br_pos + 2..fail_br_pos + 4].copy_from_slice(&fhw2.to_le_bytes());
                if want_flag {
                    t2_emit_hw(&mut out, 0x2000); // mov r0, #0
                }
                t2_emit_w(&mut out, 0xF3BF, 0x8F5F); // dmb sy
                store_vreg(&mut out, inst.dst, 0);
            }
            46 => {
                // Fence: dmb sy
                t2_emit_w(&mut out, 0xF3BF, 0x8F5F);
            }
            47 => {
                // FSqrt64: vmov s0, rn; vsqrt.f32 s0, s0; vmov rd, s0
                let rn = load_vreg(&mut out, 0, inst.lhs);
                let rd = dst_reg(inst.dst, 0);
                t2_emit_w(&mut out, 0xEE00, ((rn as u16) << 12) | 0x0A10); // vmov s0, rn
                t2_emit_w(&mut out, 0xEEB1, 0x0AC0); // vsqrt.f32 s0, s0
                t2_emit_w(&mut out, 0xEE10, ((rd as u16) << 12) | 0x0A10); // vmov rd, s0
                finish_dst(&mut out, inst.dst, rd);
            }
            other => return Err(format!("unsupported Thumb-2 IrOp {other}")),
        }
    }

    for (patch, lbl, is_beq) in fixups {
        let target = label_pos[lbl] as i32;
        let rel = target - (patch as i32 + 4);
        let (hw1, hw2) = if is_beq {
            encode_thumb2_bcond_w_checked(0, rel)?
        } else {
            encode_thumb2_b_w_checked(rel)?
        };
        out[patch..patch + 2].copy_from_slice(&hw1.to_le_bytes());
        out[patch + 2..patch + 4].copy_from_slice(&hw2.to_le_bytes());
    }

    // Pad function end to 4-byte boundary with 16-bit Thumb NOP (0xBF00)
    if (out.len() & 3) != 0 {
        t2_emit_hw(&mut out, 0xBF00);
    }

    Ok((out, call_relocs, code_relocs))
}

#[inline]
fn res_func_linkage(res: &CodegenResult, idx: usize) -> SymbolLinkage {
    res.func_linkages
        .get(idx)
        .copied()
        .unwrap_or(SymbolLinkage::External)
}

#[inline]
fn coff_align_flag(align: u32) -> u32 {
    if align <= 16 {
        0x0050_0000 // IMAGE_SCN_ALIGN_16BYTES
    } else if align <= 32 {
        0x0060_0000 // IMAGE_SCN_ALIGN_32BYTES
    } else if align <= 64 {
        0x0070_0000 // IMAGE_SCN_ALIGN_64BYTES
    } else if align <= 128 {
        0x0080_0000 // IMAGE_SCN_ALIGN_128BYTES
    } else if align <= 256 {
        0x0090_0000 // IMAGE_SCN_ALIGN_256BYTES
    } else if align <= 512 {
        0x00A0_0000 // IMAGE_SCN_ALIGN_512BYTES
    } else if align <= 1024 {
        0x00B0_0000 // IMAGE_SCN_ALIGN_1024BYTES
    } else if align <= 2048 {
        0x00C0_0000 // IMAGE_SCN_ALIGN_2048BYTES
    } else if align <= 4096 {
        0x00D0_0000 // IMAGE_SCN_ALIGN_4096BYTES
    } else {
        0x00E0_0000 // IMAGE_SCN_ALIGN_8192BYTES
    }
}

/// Write a valid relocatable Windows x64 COFF `.obj` file with `.text`,
/// optional `.rdata` constant data section, optional `.data` writable data section,
/// per-symbol `IMAGE_SCN_LNK_COMDAT` (`IMAGE_COMDAT_SELECT_ANY`) `.text`/`.rdata`/`.data`
/// sections for `SymbolLinkage::WeakOdr`, `.text` relocations (`IMAGE_REL_AMD64_REL32`),
/// symbol table (with Aux Format 5 section definitions), and string table.
pub fn write_coff_x64(res: &CodegenResult) -> Vec<u8> {
    let potential_comdat_funcs = (0..res.func_names.len())
        .filter(|&i| res_func_linkage(res, i) == SymbolLinkage::WeakOdr)
        .count();
    let potential_comdat_data = res
        .data_symbols
        .iter()
        .filter(|d| d.linkage == SymbolLinkage::WeakOdr)
        .count();
    let use_comdat = 3usize
        .saturating_add(potential_comdat_funcs)
        .saturating_add(potential_comdat_data)
        <= 32_000;

    // Pack non-COMDAT .rdata and .data sections with per-symbol alignment, and collect COMDAT data.
    let mut rdata_buf: Vec<u8> = Vec::new();
    let mut rdata_offsets: HashMap<&str, (u32, SymbolLinkage)> = HashMap::new();
    let mut rdata_raw_relocs: Vec<(u32, &str)> = Vec::new();
    let mut rdata_max_align: u32 = 16;
    let mut has_rdata = false;

    let mut data_buf: Vec<u8> = Vec::new();
    let mut data_offsets: HashMap<&str, (u32, SymbolLinkage)> = HashMap::new();
    let mut data_raw_relocs: Vec<(u32, &str)> = Vec::new();
    let mut data_max_align: u32 = 16;
    let mut has_data = false;

    let mut comdat_data_indices: Vec<usize> = Vec::new();
    let mut comdat_data_bufs: Vec<Vec<u8>> = Vec::new();
    let mut comdat_data_raw_relocs: Vec<Vec<(u32, &str)>> = Vec::new();

    for (di, ds) in res.data_symbols.iter().enumerate() {
        if use_comdat && ds.linkage == SymbolLinkage::WeakOdr {
            let mut cbuf = ds.bytes.clone();
            let mut crels = Vec::with_capacity(ds.relocs.len());
            for r in &ds.relocs {
                let roff = r.offset as usize;
                if roff.saturating_add(8) <= cbuf.len() {
                    cbuf[roff..roff + 8].copy_from_slice(&r.addend.to_le_bytes());
                }
                crels.push((r.offset, r.symbol.as_str()));
            }
            comdat_data_indices.push(di);
            comdat_data_bufs.push(cbuf);
            comdat_data_raw_relocs.push(crels);
            continue;
        }
        let eff_linkage = if ds.linkage == SymbolLinkage::Internal {
            SymbolLinkage::Internal
        } else {
            SymbolLinkage::External
        };
        let align = ds.align.max(1) as usize;
        if ds.writable {
            has_data = true;
            if ds.align > data_max_align {
                data_max_align = ds.align;
            }
            let rem = data_buf.len() % align;
            if rem != 0 {
                data_buf.resize(data_buf.len() + (align - rem), 0);
            }
            let off = data_buf.len() as u32;
            data_offsets.insert(ds.name.as_str(), (off, eff_linkage));
            data_buf.extend_from_slice(&ds.bytes);
            for r in &ds.relocs {
                let pos = (off as usize).saturating_add(r.offset as usize);
                if pos.saturating_add(8) <= data_buf.len() {
                    data_buf[pos..pos + 8].copy_from_slice(&r.addend.to_le_bytes());
                }
                data_raw_relocs.push((off.saturating_add(r.offset), r.symbol.as_str()));
            }
        } else {
            has_rdata = true;
            if ds.align > rdata_max_align {
                rdata_max_align = ds.align;
            }
            let rem = rdata_buf.len() % align;
            if rem != 0 {
                rdata_buf.resize(rdata_buf.len() + (align - rem), 0);
            }
            let off = rdata_buf.len() as u32;
            rdata_offsets.insert(ds.name.as_str(), (off, eff_linkage));
            rdata_buf.extend_from_slice(&ds.bytes);
            for r in &ds.relocs {
                let pos = (off as usize).saturating_add(r.offset as usize);
                if pos.saturating_add(8) <= rdata_buf.len() {
                    rdata_buf[pos..pos + 8].copy_from_slice(&r.addend.to_le_bytes());
                }
                rdata_raw_relocs.push((off.saturating_add(r.offset), r.symbol.as_str()));
            }
        }
    }

    let comdat_func_indices: Vec<usize> = if use_comdat {
        (0..res.func_names.len())
            .filter(|&i| res_func_linkage(res, i) == SymbolLinkage::WeakOdr)
            .collect()
    } else {
        Vec::new()
    };

    // Assign 1-based COFF section numbers:
    // [1] main .text
    // [opt] non-COMDAT .rdata
    // [opt] non-COMDAT .data
    // [opt...] COMDAT .text per WeakOdr function
    // [opt...] COMDAT .rdata/.data per WeakOdr DataSymbol
    let mut next_sec: u16 = 2;
    let rdata_sec_num: Option<i16> = if has_rdata {
        let s = next_sec as i16;
        next_sec += 1;
        Some(s)
    } else {
        None
    };
    let data_sec_num: Option<i16> = if has_data {
        let s = next_sec as i16;
        next_sec += 1;
        Some(s)
    } else {
        None
    };
    let mut comdat_func_sec_nums: Vec<i16> = Vec::with_capacity(comdat_func_indices.len());
    for _ in &comdat_func_indices {
        comdat_func_sec_nums.push(next_sec as i16);
        next_sec += 1;
    }
    let mut comdat_data_sec_nums: Vec<i16> = Vec::with_capacity(comdat_data_indices.len());
    for _ in &comdat_data_indices {
        comdat_data_sec_nums.push(next_sec as i16);
        next_sec += 1;
    }
    let num_sections: u16 = next_sec - 1;

    // Partition valid relocations between main .text (Section 1) and COMDAT .text sections.
    // Sorted `(start, end, comdat_slot)` table allows binary-searching each relocation's owner.
    let mut comdat_spans: Vec<(u32, u32, usize)> = comdat_func_indices
        .iter()
        .enumerate()
        .map(|(slot, &fi)| {
            let m = res.metas[fi];
            (m.code_offset, m.code_offset.saturating_add(m.code_len), slot)
        })
        .collect();
    comdat_spans.sort_unstable_by_key(|&(s, _, _)| s);

    let mut main_raw_relocs: Vec<(u32, usize)> = Vec::new();
    let mut comdat_raw_relocs: Vec<Vec<(u32, usize)>> =
        vec![Vec::new(); comdat_func_indices.len()];

    for r in &res.relocs {
        let sym_pos = r.symbol_idx as usize;
        if sym_pos >= res.extern_symbols.len() {
            continue;
        }
        let pp = comdat_spans.partition_point(|&(s, _, _)| s <= r.code_offset);
        if pp > 0 && r.code_offset < comdat_spans[pp - 1].1 {
            let (base_off, _, slot) = comdat_spans[pp - 1];
            comdat_raw_relocs[slot].push((r.code_offset - base_off, sym_pos));
        } else {
            main_raw_relocs.push((r.code_offset, sym_pos));
        }
    }

    let mut str_table = vec![0u8; 4]; // length placeholder
    let mut syms: Vec<u8> = Vec::with_capacity(
        (res.func_names.len()
            + res.extern_symbols.len()
            + res.data_symbols.len()
            + (comdat_func_indices.len() + comdat_data_indices.len()) * 2)
            * 18,
    );
    let mut sym_count: u32 = 0;
    let mut sym_map: HashMap<&str, u32> = HashMap::new();

    let push_sym = |syms: &mut Vec<u8>,
                    str_table: &mut Vec<u8>,
                    sym_count: &mut u32,
                    name: &str,
                    value: u32,
                    section_number: i16,
                    sym_type: u16,
                    storage_class: u8,
                    num_aux: u8|
     -> u32 {
        let idx = *sym_count;
        *sym_count += 1 + (num_aux as u32);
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
        sym[17] = num_aux;
        syms.extend_from_slice(&sym);
        idx
    };

    let push_comdat_sec_aux = |syms: &mut Vec<u8>, sec_len: u32, nrelocs: usize| {
        let mut aux = [0u8; 18];
        let nrel_u16 = nrelocs.min(0xFFFF) as u16;
        aux[0..4].copy_from_slice(&sec_len.to_le_bytes()); // Length
        aux[4..6].copy_from_slice(&nrel_u16.to_le_bytes()); // NumberOfRelocations
        // NumberOfLinenumbers (6..8) = 0, CheckSum (8..12) = 0, Number (12..14) = 0
        aux[14] = 2u8; // Selection = IMAGE_COMDAT_SELECT_ANY (2)
        syms.extend_from_slice(&aux);
    };

    // 1a. Strong / Internal functions in main .text (SectionNumber = 1, Type = 0x20)
    for (i, name) in res.func_names.iter().enumerate() {
        let lk = res_func_linkage(res, i);
        if use_comdat && lk == SymbolLinkage::WeakOdr {
            continue;
        }
        let storage_class = if lk == SymbolLinkage::Internal { 3u8 } else { 2u8 };
        let idx = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            name,
            res.metas[i].code_offset,
            1,
            0x20,
            storage_class,
            0,
        );
        sym_map.insert(name.as_str(), idx);
    }

    // 1b. COMDAT WeakOdr functions: Section Definition Symbol + Aux Format 5 + External Leader Symbol
    for (slot, &fi) in comdat_func_indices.iter().enumerate() {
        let sec_num = comdat_func_sec_nums[slot];
        let meta = res.metas[fi];
        let name = res.func_names[fi].as_str();
        let _ = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            ".text",
            0,
            sec_num,
            0,
            3, // IMAGE_SYM_CLASS_STATIC
            1, // NumberOfAuxSymbols = 1 (Aux Format 5)
        );
        push_comdat_sec_aux(&mut syms, meta.code_len, comdat_raw_relocs[slot].len());
        let leader_idx = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            name,
            0, // Value = 0 within its dedicated COMDAT section
            sec_num,
            0x20, // DTYPE_FUNCTION
            2,    // IMAGE_SYM_CLASS_EXTERNAL
            0,
        );
        sym_map.insert(name, leader_idx);
    }

    // 1c. COMDAT WeakOdr DataSymbols (.rdata / .data): Section Definition Symbol + Aux Format 5 + Leader
    for (slot, &di) in comdat_data_indices.iter().enumerate() {
        let sec_num = comdat_data_sec_nums[slot];
        let ds = &res.data_symbols[di];
        let sec_name = if ds.writable { ".data" } else { ".rdata" };
        let _ = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            sec_name,
            0,
            sec_num,
            0,
            3, // IMAGE_SYM_CLASS_STATIC
            1, // NumberOfAuxSymbols = 1 (Aux Format 5)
        );
        push_comdat_sec_aux(
            &mut syms,
            ds.bytes.len() as u32,
            comdat_data_raw_relocs[slot].len(),
        );
        let leader_idx = push_sym(
            &mut syms,
            &mut str_table,
            &mut sym_count,
            ds.name.as_str(),
            0,
            sec_num,
            0,
            2, // IMAGE_SYM_CLASS_EXTERNAL
            0,
        );
        sym_map.insert(ds.name.as_str(), leader_idx);
    }

    // 2. Symbols referenced by CallExtern / GlobalAddr
    let mut extern_sym_indices: Vec<u32> = Vec::with_capacity(res.extern_symbols.len());
    for name in &res.extern_symbols {
        if let Some(&existing) = sym_map.get(name.as_str()) {
            extern_sym_indices.push(existing);
        } else if let (Some(sec_num), Some(&(off, lk))) =
            (rdata_sec_num, rdata_offsets.get(name.as_str()))
        {
            let sc = if lk == SymbolLinkage::Internal { 3u8 } else { 2u8 };
            let idx = push_sym(&mut syms, &mut str_table, &mut sym_count, name, off, sec_num, 0, sc, 0);
            sym_map.insert(name.as_str(), idx);
            extern_sym_indices.push(idx);
        } else if let (Some(sec_num), Some(&(off, lk))) =
            (data_sec_num, data_offsets.get(name.as_str()))
        {
            let sc = if lk == SymbolLinkage::Internal { 3u8 } else { 2u8 };
            let idx = push_sym(&mut syms, &mut str_table, &mut sym_count, name, off, sec_num, 0, sc, 0);
            sym_map.insert(name.as_str(), idx);
            extern_sym_indices.push(idx);
        } else {
            // Undefined external symbol (SectionNumber = 0, EXTERNAL = 2)
            let idx = push_sym(&mut syms, &mut str_table, &mut sym_count, name, 0, 0, 0, 2, 0);
            sym_map.insert(name.as_str(), idx);
            extern_sym_indices.push(idx);
        }
    }

    // 3. Emit any remaining non-COMDAT defined DataSymbols not already referenced in extern_symbols
    for ds in &res.data_symbols {
        if sym_map.contains_key(ds.name.as_str()) {
            continue;
        }
        if let (Some(sec_num), Some(&(off, lk))) =
            (rdata_sec_num, rdata_offsets.get(ds.name.as_str()))
        {
            let sc = if lk == SymbolLinkage::Internal { 3u8 } else { 2u8 };
            let idx = push_sym(
                &mut syms,
                &mut str_table,
                &mut sym_count,
                ds.name.as_str(),
                off,
                sec_num,
                0,
                sc,
                0,
            );
            sym_map.insert(ds.name.as_str(), idx);
        } else if let (Some(sec_num), Some(&(off, lk))) =
            (data_sec_num, data_offsets.get(ds.name.as_str()))
        {
            let sc = if lk == SymbolLinkage::Internal { 3u8 } else { 2u8 };
            let idx = push_sym(
                &mut syms,
                &mut str_table,
                &mut sym_count,
                ds.name.as_str(),
                off,
                sec_num,
                0,
                sc,
                0,
            );
            sym_map.insert(ds.name.as_str(), idx);
        }
    }

    // 4. Emit any undefined external symbols referenced by DataSymbol::relocs
    for ds in &res.data_symbols {
        for r in &ds.relocs {
            if !sym_map.contains_key(r.symbol.as_str()) {
                let idx = push_sym(
                    &mut syms,
                    &mut str_table,
                    &mut sym_count,
                    r.symbol.as_str(),
                    0,
                    0,
                    0,
                    2, // IMAGE_SYM_CLASS_EXTERNAL (undefined)
                    0,
                );
                sym_map.insert(r.symbol.as_str(), idx);
            }
        }
    }

    let st_len = str_table.len() as u32;
    str_table[0..4].copy_from_slice(&st_len.to_le_bytes());

    // Build main .text, COMDAT .text, and .rdata/.data relocation tables (10 bytes per IMAGE_RELOCATION)
    let build_reloc_vec = |raw: &[(u32, usize)]| -> Vec<(u32, u32, u16)> {
        raw.iter()
            .map(|&(vaddr, sym_pos)| (vaddr, extern_sym_indices[sym_pos], 0x0004u16))
            .collect()
    };
    let build_data_reloc_vec = |raw: &[(u32, &str)]| -> Vec<(u32, u32, u16)> {
        raw.iter()
            .filter_map(|&(vaddr, name)| sym_map.get(name).map(|&si| (vaddr, si, 0x0001u16))) // IMAGE_REL_AMD64_ADDR64
            .collect()
    };
    let main_relocs = build_reloc_vec(&main_raw_relocs);
    let comdat_relocs: Vec<Vec<(u32, u32, u16)>> = comdat_raw_relocs
        .iter()
        .map(|raw| build_reloc_vec(raw))
        .collect();
    let rdata_relocs = build_data_reloc_vec(&rdata_raw_relocs);
    let data_relocs = build_data_reloc_vec(&data_raw_relocs);
    let comdat_data_relocs: Vec<Vec<(u32, u32, u16)>> = comdat_data_raw_relocs
        .iter()
        .map(|raw| build_data_reloc_vec(raw))
        .collect();

    let reloc_byte_size = |n: usize| -> u32 {
        let records = if n > 0xFFFF { n + 1 } else { n };
        (records * 10) as u32
    };

    let text_len = res.code.len() as u32;
    let rdata_len = rdata_buf.len() as u32;
    let data_len = data_buf.len() as u32;
    let header_size = 20u32;
    let sec_hdr_size = 40u32 * (num_sections as u32);
    let text_raw_ptr = header_size + sec_hdr_size;

    let mut cursor = text_raw_ptr + text_len;
    let text_reloc_ptr = if main_relocs.is_empty() {
        0u32
    } else {
        let p = cursor;
        cursor += reloc_byte_size(main_relocs.len());
        p
    };

    let mut comdat_func_reloc_ptrs: Vec<u32> = Vec::with_capacity(comdat_relocs.len());
    for crels in &comdat_relocs {
        if crels.is_empty() {
            comdat_func_reloc_ptrs.push(0);
        } else {
            let p = cursor;
            cursor += reloc_byte_size(crels.len());
            comdat_func_reloc_ptrs.push(p);
        }
    }

    let rdata_raw_ptr = if has_rdata && rdata_len > 0 {
        cursor = (cursor + 15) & !15;
        let p = cursor;
        cursor += rdata_len;
        p
    } else {
        0u32
    };
    let rdata_reloc_ptr = if rdata_relocs.is_empty() {
        0u32
    } else {
        let p = cursor;
        cursor += reloc_byte_size(rdata_relocs.len());
        p
    };

    let data_raw_ptr = if has_data && data_len > 0 {
        cursor = (cursor + 15) & !15;
        let p = cursor;
        cursor += data_len;
        p
    } else {
        0u32
    };
    let data_reloc_ptr = if data_relocs.is_empty() {
        0u32
    } else {
        let p = cursor;
        cursor += reloc_byte_size(data_relocs.len());
        p
    };

    let mut comdat_data_raw_ptrs: Vec<u32> = Vec::with_capacity(comdat_data_indices.len());
    let mut comdat_data_reloc_ptrs: Vec<u32> = Vec::with_capacity(comdat_data_indices.len());
    for (slot, &di) in comdat_data_indices.iter().enumerate() {
        let ds = &res.data_symbols[di];
        if ds.bytes.is_empty() {
            comdat_data_raw_ptrs.push(0);
        } else {
            let a = ds.align.clamp(16, 4096);
            let rem = cursor % a;
            if rem != 0 {
                cursor += a - rem;
            }
            let p = cursor;
            cursor += ds.bytes.len() as u32;
            comdat_data_raw_ptrs.push(p);
        }
        if comdat_data_relocs[slot].is_empty() {
            comdat_data_reloc_ptrs.push(0);
        } else {
            let p = cursor;
            cursor += reloc_byte_size(comdat_data_relocs[slot].len());
            comdat_data_reloc_ptrs.push(p);
        }
    }

    let sym_table_ptr = cursor;

    let main_reloc_ovfl = main_relocs.len() > 0xFFFF;
    let mut text_chars: u32 = 0x6050_0020; // CNT_CODE | ALIGN_16 | MEM_EXEC | MEM_READ
    let text_num_relocs: u16 = if main_reloc_ovfl {
        text_chars |= 0x0100_0000; // IMAGE_SCN_LNK_NRELOC_OVFL
        0xFFFF
    } else {
        main_relocs.len() as u16
    };

    let mut rdata_chars: u32 = 0x4000_0040 | coff_align_flag(rdata_max_align);
    let rdata_num_relocs: u16 = if rdata_relocs.len() > 0xFFFF {
        rdata_chars |= 0x0100_0000;
        0xFFFF
    } else {
        rdata_relocs.len() as u16
    };
    let mut data_chars: u32 = 0xC000_0040 | coff_align_flag(data_max_align);
    let data_num_relocs: u16 = if data_relocs.len() > 0xFFFF {
        data_chars |= 0x0100_0000;
        0xFFFF
    } else {
        data_relocs.len() as u16
    };

    let mut out = Vec::with_capacity((sym_table_ptr as usize) + syms.len() + str_table.len());
    // COFF File Header (20 bytes)
    out.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    out.extend_from_slice(&num_sections.to_le_bytes()); // NumberOfSections
    out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    out.extend_from_slice(&sym_table_ptr.to_le_bytes());
    out.extend_from_slice(&sym_count.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
    out.extend_from_slice(&0u16.to_le_bytes()); // Characteristics

    let push_coff_shdr = |buf: &mut Vec<u8>,
                          name: &[u8; 8],
                          raw_size: u32,
                          raw_ptr: u32,
                          reloc_ptr: u32,
                          num_relocs: u16,
                          chars: u32| {
        buf.extend_from_slice(name);
        buf.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
        buf.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
        buf.extend_from_slice(&raw_size.to_le_bytes()); // SizeOfRawData
        buf.extend_from_slice(&raw_ptr.to_le_bytes()); // PointerToRawData
        buf.extend_from_slice(&reloc_ptr.to_le_bytes()); // PointerToRelocations
        buf.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
        buf.extend_from_slice(&num_relocs.to_le_bytes()); // NumberOfRelocations
        buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
        buf.extend_from_slice(&chars.to_le_bytes()); // Characteristics
    };

    // Section 1 Header: main ".text"
    push_coff_shdr(
        &mut out,
        b".text\0\0\0",
        text_len,
        text_raw_ptr,
        text_reloc_ptr,
        text_num_relocs,
        text_chars,
    );

    // Optional non-COMDAT ".rdata"
    if has_rdata {
        push_coff_shdr(
            &mut out,
            b".rdata\0\0",
            rdata_len,
            rdata_raw_ptr,
            rdata_reloc_ptr,
            rdata_num_relocs,
            rdata_chars,
        );
    }

    // Optional non-COMDAT ".data"
    if has_data {
        push_coff_shdr(
            &mut out,
            b".data\0\0\0",
            data_len,
            data_raw_ptr,
            data_reloc_ptr,
            data_num_relocs,
            data_chars,
        );
    }

    // COMDAT ".text" headers (pointing directly into each function's slice in res.code!)
    for (slot, &fi) in comdat_func_indices.iter().enumerate() {
        let meta = res.metas[fi];
        let crels = &comdat_relocs[slot];
        let ovfl = crels.len() > 0xFFFF;
        let mut cchars: u32 = 0x6050_1020; // CNT_CODE | LNK_COMDAT | ALIGN_16 | MEM_EXEC | MEM_READ
        let cnrel: u16 = if ovfl {
            cchars |= 0x0100_0000;
            0xFFFF
        } else {
            crels.len() as u16
        };
        let cptr = if meta.code_len > 0 {
            text_raw_ptr + meta.code_offset
        } else {
            0
        };
        push_coff_shdr(
            &mut out,
            b".text\0\0\0",
            meta.code_len,
            cptr,
            comdat_func_reloc_ptrs[slot],
            cnrel,
            cchars,
        );
    }

    // COMDAT ".rdata" / ".data" headers
    for (slot, &di) in comdat_data_indices.iter().enumerate() {
        let ds = &res.data_symbols[di];
        let sec_name: &[u8; 8] = if ds.writable { b".data\0\0\0" } else { b".rdata\0\0" };
        let base_chars: u32 = if ds.writable {
            0xC000_1040 // CNT_INITIALIZED_DATA | LNK_COMDAT | MEM_READ | MEM_WRITE
        } else {
            0x4000_1040 // CNT_INITIALIZED_DATA | LNK_COMDAT | MEM_READ
        };
        let cd_rels = &comdat_data_relocs[slot];
        let mut chars = base_chars | coff_align_flag(ds.align);
        let cd_nrel: u16 = if cd_rels.len() > 0xFFFF {
            chars |= 0x0100_0000;
            0xFFFF
        } else {
            cd_rels.len() as u16
        };
        push_coff_shdr(
            &mut out,
            sec_name,
            ds.bytes.len() as u32,
            comdat_data_raw_ptrs[slot],
            comdat_data_reloc_ptrs[slot],
            cd_nrel,
            chars,
        );
    }

    // Raw .text payload
    out.extend_from_slice(&res.code);

    let emit_reloc_block = |buf: &mut Vec<u8>, rels: &[(u32, u32, u16)]| {
        if rels.len() > 0xFFFF {
            let ovfl_count = (rels.len() + 1) as u32;
            buf.extend_from_slice(&ovfl_count.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
        for &(vaddr, sym_idx, rtype) in rels {
            buf.extend_from_slice(&vaddr.to_le_bytes());
            buf.extend_from_slice(&sym_idx.to_le_bytes());
            buf.extend_from_slice(&rtype.to_le_bytes());
        }
    };

    // Main .text relocations + COMDAT .text relocations
    emit_reloc_block(&mut out, &main_relocs);
    for crels in &comdat_relocs {
        emit_reloc_block(&mut out, crels);
    }

    // Raw non-COMDAT .rdata payload + relocs
    if has_rdata && rdata_len > 0 {
        while (out.len() as u32) < rdata_raw_ptr {
            out.push(0);
        }
        out.extend_from_slice(&rdata_buf);
    }
    emit_reloc_block(&mut out, &rdata_relocs);

    // Raw non-COMDAT .data payload + relocs
    if has_data && data_len > 0 {
        while (out.len() as u32) < data_raw_ptr {
            out.push(0);
        }
        out.extend_from_slice(&data_buf);
    }
    emit_reloc_block(&mut out, &data_relocs);

    // Raw COMDAT .rdata / .data payloads + relocs
    for (slot, cbuf) in comdat_data_bufs.iter().enumerate() {
        let raw_ptr = comdat_data_raw_ptrs[slot];
        if !cbuf.is_empty() {
            while (out.len() as u32) < raw_ptr {
                out.push(0);
            }
            out.extend_from_slice(cbuf);
        }
        emit_reloc_block(&mut out, &comdat_data_relocs[slot]);
    }

    while (out.len() as u32) < sym_table_ptr {
        out.push(0);
    }

    // Symbol table + string table
    out.extend_from_slice(&syms);
    out.extend_from_slice(&str_table);
    out
}

/// Write a valid relocatable Linux x86-64 ELF64 `.o` object file containing
/// `.text`, optional `.rodata`, optional `.data`, optional `.rela.text`, `.symtab`
/// (with `STB_LOCAL`, `STB_GLOBAL`, and `STB_WEAK`), `.strtab`, and `.shstrtab`.
pub fn write_elf64_x86_64(res: &CodegenResult) -> Vec<u8> {
    let has_rodata = res.data_symbols.iter().any(|d| !d.writable);
    let has_data = res.data_symbols.iter().any(|d| d.writable);

    // Pack .rodata and .data with per-symbol alignment
    let mut rodata_buf: Vec<u8> = Vec::new();
    let mut rodata_info: HashMap<&str, (u32, u64)> = HashMap::new(); // name -> (offset, size)
    let mut rodata_align: u64 = 16;

    let mut data_buf: Vec<u8> = Vec::new();
    let mut data_info: HashMap<&str, (u32, u64)> = HashMap::new(); // name -> (offset, size)
    let mut data_align: u64 = 16;

    for ds in &res.data_symbols {
        let align = ds.align.max(1) as usize;
        if ds.writable {
            if (align as u64) > data_align {
                data_align = align as u64;
            }
            let rem = data_buf.len() % align;
            if rem != 0 {
                data_buf.resize(data_buf.len() + (align - rem), 0);
            }
            let off = data_buf.len() as u32;
            data_info.insert(ds.name.as_str(), (off, ds.bytes.len() as u64));
            data_buf.extend_from_slice(&ds.bytes);
        } else {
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
    let has_rela_rodata = res.data_symbols.iter().any(|d| !d.writable && !d.relocs.is_empty());
    let has_rela_data = res.data_symbols.iter().any(|d| d.writable && !d.relocs.is_empty());

    // Assign section indices:
    // [0] NULL, [1] .text, [opt .rodata], [opt .data], [opt .rela.text], [opt .rela.rodata], [opt .rela.data], .symtab, .strtab, .shstrtab
    let mut next_shndx: u16 = 2;
    let rodata_shndx: Option<u16> = if has_rodata {
        let idx = next_shndx;
        next_shndx += 1;
        Some(idx)
    } else {
        None
    };
    let data_shndx: Option<u16> = if has_data {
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
    let _rela_rodata_shndx: Option<u16> = if has_rela_rodata {
        let idx = next_shndx;
        next_shndx += 1;
        Some(idx)
    } else {
        None
    };
    let _rela_data_shndx: Option<u16> = if has_rela_data {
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
    let sh_data_name = if has_data {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".data\0");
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
    let sh_rela_rodata_name = if has_rela_rodata {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rela.rodata\0");
        off
    } else {
        0
    };
    let sh_rela_data_name = if has_rela_data {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rela.data\0");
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
    // ELF64 invariant: ALL STB_LOCAL (0 << 4) symbols MUST precede ALL STB_GLOBAL/STB_WEAK symbols,
    // and .symtab sh_info = index of first non-local symbol (`first_global_sym`).
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity(
        (res.func_names.len() + res.data_symbols.len() + res.extern_symbols.len() + 1) * 24,
    );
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

    // 1a. STB_LOCAL functions (`SymbolLinkage::Internal` -> STB_LOCAL (0 << 4) | STT_FUNC (2))
    for (i, name) in res.func_names.iter().enumerate() {
        if res_func_linkage(res, i) == SymbolLinkage::Internal {
            let meta = res.metas[i];
            let idx = push_elf_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                name,
                2u8, // (0 << 4) | STT_FUNC
                1u16,
                meta.code_offset as u64,
                meta.code_len as u64,
            );
            sym_map.insert(name.as_str(), idx);
        }
    }

    // 1b. STB_LOCAL data symbols (`SymbolLinkage::Internal` -> STB_LOCAL (0 << 4) | STT_OBJECT (1))
    for ds in &res.data_symbols {
        if ds.linkage == SymbolLinkage::Internal
            && !sym_map.contains_key(ds.name.as_str())
            && !func_name_set.contains_key(ds.name.as_str())
        {
            let loc = if ds.writable {
                data_shndx.zip(data_info.get(ds.name.as_str()).copied())
            } else {
                rodata_shndx.zip(rodata_info.get(ds.name.as_str()).copied())
            };
            if let Some((shndx, (off, sz))) = loc {
                let idx = push_elf_sym(
                    &mut symtab,
                    &mut strtab,
                    &mut sym_count,
                    ds.name.as_str(),
                    1u8, // (0 << 4) | STT_OBJECT
                    shndx,
                    off as u64,
                    sz,
                );
                sym_map.insert(ds.name.as_str(), idx);
            }
        }
    }

    let first_global_sym = sym_count;

    // 2a. STB_GLOBAL / STB_WEAK defined .text function symbols
    for (i, name) in res.func_names.iter().enumerate() {
        let lk = res_func_linkage(res, i);
        if lk == SymbolLinkage::Internal {
            continue;
        }
        let meta = res.metas[i];
        let bind: u8 = if lk == SymbolLinkage::WeakOdr { 2u8 } else { 1u8 };
        let idx = push_elf_sym(
            &mut symtab,
            &mut strtab,
            &mut sym_count,
            name,
            (bind << 4) | 2u8,
            1u16,
            meta.code_offset as u64,
            meta.code_len as u64,
        );
        sym_map.insert(name.as_str(), idx);
    }

    // 2b. STB_GLOBAL / STB_WEAK defined .rodata / .data symbols
    for ds in &res.data_symbols {
        if ds.linkage == SymbolLinkage::Internal || sym_map.contains_key(ds.name.as_str()) {
            continue;
        }
        let loc = if ds.writable {
            data_shndx.zip(data_info.get(ds.name.as_str()).copied())
        } else {
            rodata_shndx.zip(rodata_info.get(ds.name.as_str()).copied())
        };
        if let Some((shndx, (off, sz))) = loc {
            let bind: u8 = if ds.linkage == SymbolLinkage::WeakOdr { 2u8 } else { 1u8 };
            let idx = push_elf_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                ds.name.as_str(),
                (bind << 4) | 1u8, // STT_OBJECT
                shndx,
                off as u64,
                sz,
            );
            sym_map.insert(ds.name.as_str(), idx);
        }
    }

    // 3. STB_GLOBAL undefined external symbols (from extern_symbols and DataSymbol::relocs)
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
    for ds in &res.data_symbols {
        for r in &ds.relocs {
            if !sym_map.contains_key(r.symbol.as_str()) {
                let idx = push_elf_sym(
                    &mut symtab,
                    &mut strtab,
                    &mut sym_count,
                    r.symbol.as_str(),
                    1u8 << 4,
                    0u16,
                    0u64,
                    0u64,
                );
                sym_map.insert(r.symbol.as_str(), idx);
            }
        }
    }

    // Build .rela.text, .rela.rodata, and .rela.data payloads (24 bytes per Elf64_Rela)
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
    let mut rela_rodata_buf: Vec<u8> = Vec::new();
    let mut rela_data_buf: Vec<u8> = Vec::new();
    for ds in &res.data_symbols {
        if ds.relocs.is_empty() {
            continue;
        }
        if ds.writable {
            if let Some(&(sym_off, _)) = data_info.get(ds.name.as_str()) {
                for r in &ds.relocs {
                    if let Some(&sym_idx) = sym_map.get(r.symbol.as_str()) {
                        let r_info: u64 = ((sym_idx as u64) << 32) | 1u64; // R_X86_64_64 = 1
                        rela_data_buf.extend_from_slice(&((sym_off + r.offset) as u64).to_le_bytes());
                        rela_data_buf.extend_from_slice(&r_info.to_le_bytes());
                        rela_data_buf.extend_from_slice(&r.addend.to_le_bytes());
                    }
                }
            }
        } else if let Some(&(sym_off, _)) = rodata_info.get(ds.name.as_str()) {
            for r in &ds.relocs {
                if let Some(&sym_idx) = sym_map.get(r.symbol.as_str()) {
                    let r_info: u64 = ((sym_idx as u64) << 32) | 1u64; // R_X86_64_64 = 1
                    rela_rodata_buf
                        .extend_from_slice(&((sym_off + r.offset) as u64).to_le_bytes());
                    rela_rodata_buf.extend_from_slice(&r_info.to_le_bytes());
                    rela_rodata_buf.extend_from_slice(&r.addend.to_le_bytes());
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

    let data_off = if has_data {
        let a = data_align.max(1);
        let rem = cursor % a;
        if rem != 0 {
            cursor += a - rem;
        }
        let off = cursor;
        cursor += data_buf.len() as u64;
        off
    } else {
        0
    };
    let data_len = data_buf.len() as u64;

    let rela_off = if has_rela {
        cursor = (cursor + 7) & !7;
        let off = cursor;
        cursor += rela_buf.len() as u64;
        off
    } else {
        0
    };
    let rela_len = rela_buf.len() as u64;

    let rela_rodata_off = if has_rela_rodata {
        cursor = (cursor + 7) & !7;
        let off = cursor;
        cursor += rela_rodata_buf.len() as u64;
        off
    } else {
        0
    };
    let rela_rodata_len = rela_rodata_buf.len() as u64;

    let rela_data_off = if has_rela_data {
        cursor = (cursor + 7) & !7;
        let off = cursor;
        cursor += rela_data_buf.len() as u64;
        off
    } else {
        0
    };
    let rela_data_len = rela_data_buf.len() as u64;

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
    if has_data {
        while (out.len() as u64) < data_off {
            out.push(0);
        }
        out.extend_from_slice(&data_buf);
    }
    if has_rela {
        while (out.len() as u64) < rela_off {
            out.push(0);
        }
        out.extend_from_slice(&rela_buf);
    }
    if has_rela_rodata {
        while (out.len() as u64) < rela_rodata_off {
            out.push(0);
        }
        out.extend_from_slice(&rela_rodata_buf);
    }
    if has_rela_data {
        while (out.len() as u64) < rela_data_off {
            out.push(0);
        }
        out.extend_from_slice(&rela_data_buf);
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
    // [optional] .data (SHT_PROGBITS = 1, SHF_ALLOC | SHF_WRITE = 3)
    if has_data {
        push_shdr(
            &mut out,
            sh_data_name,
            1,
            0x3,
            data_off,
            data_len,
            0,
            0,
            data_align,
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
    // [optional] .rela.rodata (SHT_RELA = 4, SHF_INFO_LINK = 0x40, link = symtab, info = .rodata)
    if has_rela_rodata {
        push_shdr(
            &mut out,
            sh_rela_rodata_name,
            4,
            0x40,
            rela_rodata_off,
            rela_rodata_len,
            symtab_shndx as u32,
            rodata_shndx.unwrap_or(0) as u32,
            8,
            24,
        );
    }
    // [optional] .rela.data (SHT_RELA = 4, SHF_INFO_LINK = 0x40, link = symtab, info = .data)
    if has_rela_data {
        push_shdr(
            &mut out,
            sh_rela_data_name,
            4,
            0x40,
            rela_data_off,
            rela_data_len,
            symtab_shndx as u32,
            data_shndx.unwrap_or(0) as u32,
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

/// Write a valid relocatable 32-bit little-endian ARM Cortex-M Thumb-2 ELF32 (`EM_ARM`)
/// object file (`.o`) with per-function `.text.<fn>` & `.rel.text.<fn>` sections (enabling
/// universal `--gc-sections` dead-code elimination; falls back to monolithic `.text` if
/// section count would reach `SHN_LORESERVE = 0xFF00`), optional `.rodata`/`.data`,
/// optional `.rel.rodata`/`.rel.data` (`SHT_REL`), `.ARM.attributes` (`ARMv7E-M`, Thumb-2,
/// FPv4-D16 hard-float), `.symtab` (with Thumb bit `st_value | 1` on `STT_FUNC` symbols),
/// `.strtab`, and `.shstrtab`.
pub fn write_elf32_arm_thumb2(res: &CodegenResult) -> Vec<u8> {
    let has_rodata = res.data_symbols.iter().any(|d| !d.writable);
    let has_data = res.data_symbols.iter().any(|d| d.writable);

    let mut rodata_buf: Vec<u8> = Vec::new();
    let mut rodata_info: HashMap<&str, (u32, u32)> = HashMap::new();
    let mut rodata_align: u32 = 4;

    let mut data_buf: Vec<u8> = Vec::new();
    let mut data_info: HashMap<&str, (u32, u32)> = HashMap::new();
    let mut data_align: u32 = 4;

    for ds in &res.data_symbols {
        let align = ds.align.max(1) as usize;
        if ds.writable {
            if (align as u32) > data_align {
                data_align = align as u32;
            }
            let rem = data_buf.len() % align;
            if rem != 0 {
                data_buf.resize(data_buf.len() + (align - rem), 0);
            }
            let off = data_buf.len() as u32;
            data_info.insert(ds.name.as_str(), (off, ds.bytes.len() as u32));
            data_buf.extend_from_slice(&ds.bytes);
            for r in &ds.relocs {
                let pos = (off as usize).saturating_add(r.offset as usize);
                if pos.saturating_add(4) <= data_buf.len() {
                    data_buf[pos..pos + 4].copy_from_slice(&(r.addend as i32).to_le_bytes());
                }
            }
        } else {
            if (align as u32) > rodata_align {
                rodata_align = align as u32;
            }
            let rem = rodata_buf.len() % align;
            if rem != 0 {
                rodata_buf.resize(rodata_buf.len() + (align - rem), 0);
            }
            let off = rodata_buf.len() as u32;
            rodata_info.insert(ds.name.as_str(), (off, ds.bytes.len() as u32));
            rodata_buf.extend_from_slice(&ds.bytes);
            for r in &ds.relocs {
                let pos = (off as usize).saturating_add(r.offset as usize);
                if pos.saturating_add(4) <= rodata_buf.len() {
                    rodata_buf[pos..pos + 4].copy_from_slice(&(r.addend as i32).to_le_bytes());
                }
            }
        }
    }

    let n_funcs = res.func_names.len().min(res.metas.len());
    let mut per_func_relocs: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); n_funcs];
    if n_funcs > 0 && !res.relocs.is_empty() {
        let mut ranges: Vec<(u32, u32, usize)> = (0..n_funcs)
            .map(|i| {
                let m = res.metas[i];
                (m.code_offset, m.code_offset.saturating_add(m.code_len), i)
            })
            .collect();
        ranges.sort_unstable_by_key(|&(start, _, _)| start);
        for r in &res.relocs {
            let p = ranges.partition_point(|&(start, _, _)| start <= r.code_offset);
            if p > 0 {
                let (start, end, fi) = ranges[p - 1];
                if r.code_offset >= start && r.code_offset < end {
                    per_func_relocs[fi].push((r.code_offset - start, r.symbol_idx, r.kind));
                }
            }
        }
    }

    let n_func_rel_sections = per_func_relocs.iter().filter(|v| !v.is_empty()).count();
    let has_rel_rodata = res.data_symbols.iter().any(|d| !d.writable && !d.relocs.is_empty());
    let has_rel_data = res.data_symbols.iter().any(|d| d.writable && !d.relocs.is_empty());

    // ELF32 e_shnum is u16 and values >= 0xFF00 (SHN_LORESERVE) are reserved.
    let per_func_shnum = 1usize
        + n_funcs
        + (has_rodata as usize)
        + (has_data as usize)
        + n_func_rel_sections
        + (has_rel_rodata as usize)
        + (has_rel_data as usize)
        + 4;
    let use_per_func = n_funcs > 0 && per_func_shnum < 0xFF00;
    let has_rel_text_mono = !use_per_func && !res.relocs.is_empty();

    // Section indices:
    // Per-function mode:
    //   [0] NULL, [1..=n_funcs] .text.<fn_i>, [opt .rodata], [opt .data],
    //   [opt .rel.text.<fn_i>...], [opt .rel.rodata], [opt .rel.data],
    //   .ARM.attributes, .symtab, .strtab, .shstrtab
    // Monolithic fallback:
    //   [0] NULL, [1] .text, [opt .rodata], [opt .data], [opt .rel.text],
    //   [opt .rel.rodata], [opt .rel.data], .ARM.attributes, .symtab, .strtab, .shstrtab
    let mut next_shndx: u16 = 1;
    let mut func_shndx: Vec<u16> = Vec::with_capacity(n_funcs);
    if use_per_func {
        for _ in 0..n_funcs {
            func_shndx.push(next_shndx);
            next_shndx += 1;
        }
    } else {
        next_shndx = 2; // [1] = monolithic .text
        for _ in 0..n_funcs {
            func_shndx.push(1);
        }
    }
    let rodata_shndx = if has_rodata {
        let i = next_shndx;
        next_shndx += 1;
        Some(i)
    } else {
        None
    };
    let data_shndx = if has_data {
        let i = next_shndx;
        next_shndx += 1;
        Some(i)
    } else {
        None
    };
    if use_per_func {
        next_shndx += n_func_rel_sections as u16;
    } else if has_rel_text_mono {
        next_shndx += 1;
    }
    if has_rel_rodata {
        next_shndx += 1;
    }
    if has_rel_data {
        next_shndx += 1;
    }
    let _arm_attr_shndx = next_shndx;
    next_shndx += 1;
    let symtab_shndx = next_shndx;
    let strtab_shndx = next_shndx + 1;
    let shstrtab_shndx = next_shndx + 2;
    let num_sections = shstrtab_shndx + 1;

    // .shstrtab
    let mut shstrtab = vec![0u8];
    let mut sh_func_text_names: Vec<u32> = Vec::new();
    let mut sh_text_mono_name = 0u32;
    if use_per_func {
        sh_func_text_names.reserve(n_funcs);
        for name in &res.func_names[..n_funcs] {
            let o = shstrtab.len() as u32;
            shstrtab.extend_from_slice(b".text.");
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
            sh_func_text_names.push(o);
        }
    } else {
        sh_text_mono_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".text\0");
    }
    let sh_rodata_name = if has_rodata {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rodata\0");
        o
    } else {
        0
    };
    let sh_data_name = if has_data {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".data\0");
        o
    } else {
        0
    };
    let mut sh_func_rel_names: Vec<u32> = Vec::new();
    let mut sh_rel_text_mono_name = 0u32;
    if use_per_func {
        sh_func_rel_names.resize(n_funcs, 0);
        for i in 0..n_funcs {
            if !per_func_relocs[i].is_empty() {
                let o = shstrtab.len() as u32;
                shstrtab.extend_from_slice(b".rel.text.");
                shstrtab.extend_from_slice(res.func_names[i].as_bytes());
                shstrtab.push(0);
                sh_func_rel_names[i] = o;
            }
        }
    } else if has_rel_text_mono {
        sh_rel_text_mono_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rel.text\0");
    }
    let sh_rel_rodata_name = if has_rel_rodata {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rel.rodata\0");
        o
    } else {
        0
    };
    let sh_rel_data_name = if has_rel_data {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rel.data\0");
        o
    } else {
        0
    };
    let sh_arm_attr_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".ARM.attributes\0");
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    // .ARM.attributes (EABI v5: ARMv7E-M, 'M' profile, Thumb-2, FPv4-D16, VFP hard-float ABI)
    let file_attrs: [u8; 12] = [
        6, 13,   // Tag_CPU_arch = 13 (ARMv7E-M)
        7, b'M', // Tag_CPU_arch_profile = 'M' (Microcontroller)
        8, 0,    // Tag_ARM_ISA_use = 0 (No ARM ISA)
        9, 2,    // Tag_THUMB_ISA_use = 2 (Thumb-2)
        10, 6,   // Tag_FP_arch = 6 (FPv4-D16)
        28, 1,   // Tag_ABI_VFP_args = 1 (VFP/hard-float)
    ];
    let file_sub_len: u32 = 1 + 4 + (file_attrs.len() as u32);
    let aeabi_sub_len: u32 = 4 + 6 + file_sub_len; // length + "aeabi\0" + file_sub
    let mut arm_attrs: Vec<u8> = Vec::with_capacity(1 + aeabi_sub_len as usize);
    arm_attrs.push(b'A'); // format version 'A'
    arm_attrs.extend_from_slice(&aeabi_sub_len.to_le_bytes());
    arm_attrs.extend_from_slice(b"aeabi\0");
    arm_attrs.push(1u8); // Tag_File
    arm_attrs.extend_from_slice(&file_sub_len.to_le_bytes());
    arm_attrs.extend_from_slice(&file_attrs);

    // .symtab (16-byte Elf32_Sym; strict STB_LOCAL before first_global_sym; Thumb bit | 1 on STT_FUNC)
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity(
        (n_funcs + res.data_symbols.len() + res.extern_symbols.len() + 1) * 16,
    );
    let mut sym_count: u32 = 1;
    symtab.extend_from_slice(&[0u8; 16]); // STN_UNDEF

    let mut sym_map: HashMap<&str, u32> = HashMap::new();
    let mut func_sym_idx: Vec<u32> = vec![0u32; n_funcs];
    let func_name_set: HashMap<&str, usize> = res.func_names[..n_funcs]
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    let push_elf32_sym = |symtab: &mut Vec<u8>,
                          strtab: &mut Vec<u8>,
                          sym_count: &mut u32,
                          name: &str,
                          st_value: u32,
                          st_size: u32,
                          st_info: u8,
                          st_shndx: u16|
     -> u32 {
        let idx = *sym_count;
        *sym_count += 1;
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&name_off.to_le_bytes()); // st_name
        symtab.extend_from_slice(&st_value.to_le_bytes()); // st_value
        symtab.extend_from_slice(&st_size.to_le_bytes()); // st_size
        symtab.push(st_info); // st_info
        symtab.push(0u8); // st_other
        symtab.extend_from_slice(&st_shndx.to_le_bytes()); // st_shndx
        idx
    };

    // 1a. STB_LOCAL functions (with Thumb bit `st_value | 1`)
    for (i, name) in res.func_names[..n_funcs].iter().enumerate() {
        if res_func_linkage(res, i) == SymbolLinkage::Internal {
            let meta = res.metas[i];
            let st_val = if use_per_func { 1u32 } else { meta.code_offset | 1 };
            let idx = push_elf32_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                name,
                st_val,
                meta.code_len,
                2u8, // STB_LOCAL | STT_FUNC
                func_shndx[i],
            );
            func_sym_idx[i] = idx;
            sym_map.insert(name.as_str(), idx);
        }
    }

    // 1b. STB_LOCAL data symbols
    for ds in &res.data_symbols {
        if ds.linkage == SymbolLinkage::Internal
            && !sym_map.contains_key(ds.name.as_str())
            && !func_name_set.contains_key(ds.name.as_str())
        {
            let loc = if ds.writable {
                data_shndx.zip(data_info.get(ds.name.as_str()).copied())
            } else {
                rodata_shndx.zip(rodata_info.get(ds.name.as_str()).copied())
            };
            if let Some((shndx, (off, sz))) = loc {
                let idx = push_elf32_sym(
                    &mut symtab,
                    &mut strtab,
                    &mut sym_count,
                    ds.name.as_str(),
                    off,
                    sz,
                    1u8, // STB_LOCAL | STT_OBJECT
                    shndx,
                );
                sym_map.insert(ds.name.as_str(), idx);
            }
        }
    }

    let first_global_sym = sym_count;

    // 2a. STB_GLOBAL / STB_WEAK functions (with Thumb bit `st_value | 1`)
    for (i, name) in res.func_names[..n_funcs].iter().enumerate() {
        let lk = res_func_linkage(res, i);
        if lk == SymbolLinkage::Internal {
            continue;
        }
        let meta = res.metas[i];
        let bind: u8 = if lk == SymbolLinkage::WeakOdr { 2u8 } else { 1u8 };
        let st_val = if use_per_func { 1u32 } else { meta.code_offset | 1 };
        let idx = push_elf32_sym(
            &mut symtab,
            &mut strtab,
            &mut sym_count,
            name,
            st_val,
            meta.code_len,
            (bind << 4) | 2u8, // STT_FUNC
            func_shndx[i],
        );
        func_sym_idx[i] = idx;
        sym_map.insert(name.as_str(), idx);
    }

    // 2b. STB_GLOBAL / STB_WEAK data symbols
    for ds in &res.data_symbols {
        if ds.linkage == SymbolLinkage::Internal || sym_map.contains_key(ds.name.as_str()) {
            continue;
        }
        let loc = if ds.writable {
            data_shndx.zip(data_info.get(ds.name.as_str()).copied())
        } else {
            rodata_shndx.zip(rodata_info.get(ds.name.as_str()).copied())
        };
        if let Some((shndx, (off, sz))) = loc {
            let bind: u8 = if ds.linkage == SymbolLinkage::WeakOdr { 2u8 } else { 1u8 };
            let idx = push_elf32_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                ds.name.as_str(),
                off,
                sz,
                (bind << 4) | 1u8, // STT_OBJECT
                shndx,
            );
            sym_map.insert(ds.name.as_str(), idx);
        }
    }

    // 3. STB_GLOBAL undefined externals
    for name in &res.extern_symbols {
        if !sym_map.contains_key(name.as_str()) {
            let idx = push_elf32_sym(
                &mut symtab,
                &mut strtab,
                &mut sym_count,
                name,
                0,
                0,
                1u8 << 4, // STB_GLOBAL | STT_NOTYPE
                0u16,     // SHN_UNDEF
            );
            sym_map.insert(name.as_str(), idx);
        }
    }
    for ds in &res.data_symbols {
        for r in &ds.relocs {
            if !sym_map.contains_key(r.symbol.as_str()) {
                let idx = push_elf32_sym(
                    &mut symtab,
                    &mut strtab,
                    &mut sym_count,
                    r.symbol.as_str(),
                    0,
                    0,
                    1u8 << 4,
                    0u16,
                );
                sym_map.insert(r.symbol.as_str(), idx);
            }
        }
    }

    let resolve_code_reloc = |symbol_idx: u32, kind: u32| -> Option<(u32, u32)> {
        if (symbol_idx & 0x8000_0000) != 0 {
            let target_fn = (symbol_idx & 0x7FFF_FFFF) as usize;
            let sym_idx = *func_sym_idx.get(target_fn)?;
            if sym_idx == 0 {
                return None;
            }
            Some((sym_idx, 10u32)) // R_ARM_THM_CALL
        } else {
            let name = res.extern_symbols.get(symbol_idx as usize)?;
            let &sym_idx = sym_map.get(name.as_str())?;
            let r_type: u32 = if kind == RelocKind::CallRel32 as u32 {
                10 // R_ARM_THM_CALL
            } else {
                2 // R_ARM_ABS32
            };
            Some((sym_idx, r_type))
        }
    };

    // Build .rel.text.<fn_i> (or monolithic .rel.text), .rel.rodata, .rel.data
    let mut func_rel_bufs: Vec<Vec<u8>> = Vec::new();
    let mut rel_text_mono_buf: Vec<u8> = Vec::new();
    if use_per_func {
        func_rel_bufs.reserve(n_funcs);
        for rels in &per_func_relocs {
            let mut buf = Vec::with_capacity(rels.len() * 8);
            for &(rel_off, sym_id, kind) in rels {
                if let Some((sym_idx, r_type)) = resolve_code_reloc(sym_id, kind) {
                    let r_info = (sym_idx << 8) | (r_type & 0xFF);
                    buf.extend_from_slice(&rel_off.to_le_bytes());
                    buf.extend_from_slice(&r_info.to_le_bytes());
                }
            }
            func_rel_bufs.push(buf);
        }
    } else if has_rel_text_mono {
        rel_text_mono_buf.reserve(res.relocs.len() * 8);
        for r in &res.relocs {
            if let Some((sym_idx, r_type)) = resolve_code_reloc(r.symbol_idx, r.kind) {
                let r_info = (sym_idx << 8) | (r_type & 0xFF);
                rel_text_mono_buf.extend_from_slice(&r.code_offset.to_le_bytes());
                rel_text_mono_buf.extend_from_slice(&r_info.to_le_bytes());
            }
        }
    }

    let mut rel_rodata_buf: Vec<u8> = Vec::new();
    let mut rel_data_buf: Vec<u8> = Vec::new();
    for ds in &res.data_symbols {
        if ds.relocs.is_empty() {
            continue;
        }
        if ds.writable {
            if let Some(&(sym_off, _)) = data_info.get(ds.name.as_str()) {
                for r in &ds.relocs {
                    if let Some(&sym_idx) = sym_map.get(r.symbol.as_str()) {
                        let r_info = (sym_idx << 8) | 2u32; // R_ARM_ABS32 = 2
                        rel_data_buf.extend_from_slice(&(sym_off + r.offset).to_le_bytes());
                        rel_data_buf.extend_from_slice(&r_info.to_le_bytes());
                    }
                }
            }
        } else if let Some(&(sym_off, _)) = rodata_info.get(ds.name.as_str()) {
            for r in &ds.relocs {
                if let Some(&sym_idx) = sym_map.get(r.symbol.as_str()) {
                    let r_info = (sym_idx << 8) | 2u32; // R_ARM_ABS32 = 2
                    rel_rodata_buf.extend_from_slice(&(sym_off + r.offset).to_le_bytes());
                    rel_rodata_buf.extend_from_slice(&r_info.to_le_bytes());
                }
            }
        }
    }

    // Compute section file offsets
    let ehdr_size = 52u32;
    let mut cursor = ehdr_size; // 52 (4-byte aligned)

    let mut func_text_offs: Vec<u32> = Vec::new();
    let mut text_mono_off = 0u32;
    let text_mono_len = res.code.len() as u32;
    if use_per_func {
        func_text_offs.reserve(n_funcs);
        for i in 0..n_funcs {
            cursor = (cursor + 3) & !3;
            func_text_offs.push(cursor);
            cursor += res.metas[i].code_len;
        }
    } else {
        text_mono_off = cursor;
        cursor += text_mono_len;
    }

    let rodata_off = if has_rodata {
        let a = rodata_align.max(1);
        let rem = cursor % a;
        if rem != 0 {
            cursor += a - rem;
        }
        let o = cursor;
        cursor += rodata_buf.len() as u32;
        o
    } else {
        0
    };
    let rodata_len = rodata_buf.len() as u32;

    let data_off = if has_data {
        let a = data_align.max(1);
        let rem = cursor % a;
        if rem != 0 {
            cursor += a - rem;
        }
        let o = cursor;
        cursor += data_buf.len() as u32;
        o
    } else {
        0
    };
    let data_len = data_buf.len() as u32;

    let mut func_rel_offs: Vec<u32> = Vec::new();
    let mut rel_text_mono_off = 0u32;
    let rel_text_mono_len = rel_text_mono_buf.len() as u32;
    if use_per_func {
        func_rel_offs.resize(n_funcs, 0);
        for i in 0..n_funcs {
            if !per_func_relocs[i].is_empty() {
                cursor = (cursor + 3) & !3;
                func_rel_offs[i] = cursor;
                cursor += func_rel_bufs[i].len() as u32;
            }
        }
    } else if has_rel_text_mono {
        cursor = (cursor + 3) & !3;
        rel_text_mono_off = cursor;
        cursor += rel_text_mono_len;
    }

    let rel_rodata_off = if has_rel_rodata {
        cursor = (cursor + 3) & !3;
        let o = cursor;
        cursor += rel_rodata_buf.len() as u32;
        o
    } else {
        0
    };
    let rel_rodata_len = rel_rodata_buf.len() as u32;

    let rel_data_off = if has_rel_data {
        cursor = (cursor + 3) & !3;
        let o = cursor;
        cursor += rel_data_buf.len() as u32;
        o
    } else {
        0
    };
    let rel_data_len = rel_data_buf.len() as u32;

    let arm_attr_off = cursor;
    let arm_attr_len = arm_attrs.len() as u32;
    cursor += arm_attr_len;

    let symtab_off = (cursor + 3) & !3;
    let symtab_len = symtab.len() as u32;
    let strtab_off = symtab_off + symtab_len;
    let strtab_len = strtab.len() as u32;
    let shstrtab_off = strtab_off + strtab_len;
    let shstrtab_len = shstrtab.len() as u32;
    let shoff = (shstrtab_off + shstrtab_len + 3) & !3;

    let mut out = Vec::with_capacity((shoff as usize) + (num_sections as usize) * 40);

    // ELF32 Header (52 bytes)
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        1,                      // ELFCLASS32
        1,                      // ELFDATA2LSB
        1,                      // EV_CURRENT
        0,                      // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    out.extend_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    out.extend_from_slice(&40u16.to_le_bytes()); // e_machine = EM_ARM (40)
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT
    out.extend_from_slice(&0u32.to_le_bytes()); // e_entry
    out.extend_from_slice(&0u32.to_le_bytes()); // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0x0500_0400u32.to_le_bytes()); // EF_ARM_EABI_VER5 | EF_ARM_ABI_FLOAT_HARD
    out.extend_from_slice(&52u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&40u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&num_sections.to_le_bytes()); // e_shnum
    out.extend_from_slice(&shstrtab_shndx.to_le_bytes()); // e_shstrndx

    // Section payloads
    if use_per_func {
        for i in 0..n_funcs {
            while (out.len() as u32) < func_text_offs[i] {
                out.push(0);
            }
            let m = res.metas[i];
            let s = m.code_offset as usize;
            let e = s.saturating_add(m.code_len as usize).min(res.code.len());
            out.extend_from_slice(&res.code[s..e]);
        }
    } else {
        out.extend_from_slice(&res.code);
    }
    if has_rodata {
        while (out.len() as u32) < rodata_off {
            out.push(0);
        }
        out.extend_from_slice(&rodata_buf);
    }
    if has_data {
        while (out.len() as u32) < data_off {
            out.push(0);
        }
        out.extend_from_slice(&data_buf);
    }
    if use_per_func {
        for i in 0..n_funcs {
            if !per_func_relocs[i].is_empty() {
                while (out.len() as u32) < func_rel_offs[i] {
                    out.push(0);
                }
                out.extend_from_slice(&func_rel_bufs[i]);
            }
        }
    } else if has_rel_text_mono {
        while (out.len() as u32) < rel_text_mono_off {
            out.push(0);
        }
        out.extend_from_slice(&rel_text_mono_buf);
    }
    if has_rel_rodata {
        while (out.len() as u32) < rel_rodata_off {
            out.push(0);
        }
        out.extend_from_slice(&rel_rodata_buf);
    }
    if has_rel_data {
        while (out.len() as u32) < rel_data_off {
            out.push(0);
        }
        out.extend_from_slice(&rel_data_buf);
    }
    out.extend_from_slice(&arm_attrs);
    while (out.len() as u32) < symtab_off {
        out.push(0);
    }
    out.extend_from_slice(&symtab);
    out.extend_from_slice(&strtab);
    out.extend_from_slice(&shstrtab);
    while (out.len() as u32) < shoff {
        out.push(0);
    }

    // 40-byte Elf32_Shdr helper
    let push_shdr32 = |buf: &mut Vec<u8>,
                       name: u32,
                       sh_type: u32,
                       flags: u32,
                       offset: u32,
                       size: u32,
                       link: u32,
                       info: u32,
                       addralign: u32,
                       entsize: u32| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&sh_type.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // sh_addr
        buf.extend_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&addralign.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    // [0] SHT_NULL
    push_shdr32(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1..=n_funcs] .text.<fn> (or [1] monolithic .text)
    if use_per_func {
        for i in 0..n_funcs {
            push_shdr32(
                &mut out,
                sh_func_text_names[i],
                1,   // SHT_PROGBITS
                0x6, // SHF_ALLOC | SHF_EXECINSTR
                func_text_offs[i],
                res.metas[i].code_len,
                0,
                0,
                4,
                0,
            );
        }
    } else {
        push_shdr32(
            &mut out,
            sh_text_mono_name,
            1,
            0x6,
            text_mono_off,
            text_mono_len,
            0,
            0,
            4,
            0,
        );
    }
    if has_rodata {
        push_shdr32(&mut out, sh_rodata_name, 1, 0x2, rodata_off, rodata_len, 0, 0, rodata_align, 0);
    }
    if has_data {
        push_shdr32(&mut out, sh_data_name, 1, 0x3, data_off, data_len, 0, 0, data_align, 0);
    }
    if use_per_func {
        for i in 0..n_funcs {
            if !per_func_relocs[i].is_empty() {
                push_shdr32(
                    &mut out,
                    sh_func_rel_names[i],
                    9,    // SHT_REL
                    0x40, // SHF_INFO_LINK
                    func_rel_offs[i],
                    func_rel_bufs[i].len() as u32,
                    symtab_shndx as u32,
                    func_shndx[i] as u32,
                    4,
                    8,
                );
            }
        }
    } else if has_rel_text_mono {
        push_shdr32(
            &mut out,
            sh_rel_text_mono_name,
            9, // SHT_REL
            0x40,
            rel_text_mono_off,
            rel_text_mono_len,
            symtab_shndx as u32,
            1,
            4,
            8,
        );
    }
    if has_rel_rodata {
        push_shdr32(
            &mut out,
            sh_rel_rodata_name,
            9,
            0x40,
            rel_rodata_off,
            rel_rodata_len,
            symtab_shndx as u32,
            rodata_shndx.unwrap_or(0) as u32,
            4,
            8,
        );
    }
    if has_rel_data {
        push_shdr32(
            &mut out,
            sh_rel_data_name,
            9,
            0x40,
            rel_data_off,
            rel_data_len,
            symtab_shndx as u32,
            data_shndx.unwrap_or(0) as u32,
            4,
            8,
        );
    }
    // .ARM.attributes (SHT_ARM_ATTRIBUTES = 0x70000003)
    push_shdr32(
        &mut out,
        sh_arm_attr_name,
        0x7000_0003,
        0,
        arm_attr_off,
        arm_attr_len,
        0,
        0,
        1,
        0,
    );
    // .symtab (SHT_SYMTAB = 2)
    push_shdr32(
        &mut out,
        sh_symtab_name,
        2,
        0,
        symtab_off,
        symtab_len,
        strtab_shndx as u32,
        first_global_sym,
        4,
        16,
    );
    // .strtab (SHT_STRTAB = 3)
    push_shdr32(&mut out, sh_strtab_name, 3, 0, strtab_off, strtab_len, 0, 0, 1, 0);
    // .shstrtab (SHT_STRTAB = 3)
    push_shdr32(&mut out, sh_shstrtab_name, 3, 0, shstrtab_off, shstrtab_len, 0, 0, 1, 0);

    out
}

/// Execute a compiled x86-64 function directly in memory (Windows x64 JIT).
/// Allocates `res.code` + `res.data_symbols` inside one RWX buffer and patches any
/// intra-module `CallRel32` / `RipRel32` relocations targeting defined functions
/// (including `WeakOdr` COMDAT functions) or module `DataSymbol`s (`.rdata` & `.data`).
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

    // Lay out `res.code` followed by aligned `res.data_symbols` in the same <2GiB RWX allocation.
    let mut cursor = res.code.len();
    let mut data_layout: Vec<(usize, usize)> = Vec::with_capacity(res.data_symbols.len());
    let mut sym_targets: HashMap<&str, usize> = HashMap::new();
    for (fi, name) in res.func_names.iter().enumerate() {
        if let Some(fm) = res.metas.get(fi) {
            if fm.status == 0 {
                sym_targets.insert(name.as_str(), fm.code_offset as usize);
            }
        }
    }
    for (di, ds) in res.data_symbols.iter().enumerate() {
        let align = (ds.align.clamp(1, 64) as usize).next_power_of_two();
        let rem = cursor % align;
        if rem != 0 {
            cursor += align - rem;
        }
        let off = cursor;
        sym_targets.entry(ds.name.as_str()).or_insert(off);
        data_layout.push((di, off));
        cursor += ds.bytes.len().max(1);
    }

    let alloc_sz = cursor.max(4096);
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
        for &(di, off) in &data_layout {
            let ds = &res.data_symbols[di];
            let bytes = &ds.bytes;
            if !bytes.is_empty() {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), mem.add(off), bytes.len());
            }
            for r in &ds.relocs {
                let roff = r.offset as usize;
                if roff.saturating_add(8) > bytes.len() {
                    continue;
                }
                let Some(&target_off) = sym_targets.get(r.symbol.as_str()) else {
                    continue;
                };
                let target_ptr = (mem as usize as i64)
                    .wrapping_add(target_off as i64)
                    .wrapping_add(r.addend);
                core::ptr::copy_nonoverlapping(
                    target_ptr.to_le_bytes().as_ptr(),
                    mem.add(off + roff),
                    8,
                );
            }
        }
        // Patch intra-module CallRel32 and RipRel32 relocations (`disp32 = target - (disp_pos + 4)`).
        for r in &res.relocs {
            let disp_pos = r.code_offset as usize;
            if disp_pos.saturating_add(4) > res.code.len() {
                continue;
            }
            let Some(sym_name) = res.extern_symbols.get(r.symbol_idx as usize) else {
                continue;
            };
            let Some(&target_off) = sym_targets.get(sym_name.as_str()) else {
                continue;
            };
            let rel = (target_off as i64) - ((disp_pos as i64) + 4);
            if let Ok(disp32) = i32::try_from(rel) {
                core::ptr::copy_nonoverlapping(
                    disp32.to_le_bytes().as_ptr(),
                    mem.add(disp_pos),
                    4,
                );
            }
        }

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
            writable: false,
            linkage: SymbolLinkage::Internal,
            relocs: Vec::new(),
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

    #[test]
    fn jit_executes_atomic_rmw_cmpxchg_fence_and_fsqrt64() {
        let rmw_imm = |width: i64, subop: i64| -> i64 { (width & 0xFF) | ((subop & 0xFF) << 8) };
        let cas_imm = |width: i64, want_flag: bool, desired: u16| -> i64 {
            (width & 0xFF) | ((want_flag as i64) << 8) | ((desired as i64) << 16)
        };

        // Build a comprehensive module testing:
        // 0. atomic_rmw_fn(ptr, val) for each (width in {8, 4, 1}, subop in {0..=5}) + Fence
        // 1. atomic_cas_old_8(ptr, exp, des), atomic_cas_flag_8(ptr, exp, des)
        // 2. atomic_cas_old_4(ptr, exp, des), atomic_cas_flag_4(ptr, exp, des)
        // 3. atomic_cas_old_1(ptr, exp, des), atomic_cas_flag_1(ptr, exp, des)
        // 4. fsqrt64_fn(bits)
        let mut m = IrModule::default();
        let mut add_fn = |name: &str, param_count: u32, reg_count: u32, insts: Vec<IrInst>| {
            let off = m.insts.len() as u32;
            let cnt = insts.len() as u32;
            m.func_names.push(name.into());
            m.funcs.push(IrFuncHeader {
                inst_offset: off,
                inst_count: cnt,
                reg_count,
                param_count,
            });
            m.insts.extend(insts);
        };

        for &w in &[8i64, 4, 1] {
            for subop in 0..=5i64 {
                let name = format!("rmw_w{w}_s{subop}");
                add_fn(
                    &name,
                    2,
                    5,
                    vec![
                        IrInst::new(IrOp::Param, 0, 0, 0, 0), // ptr
                        IrInst::new(IrOp::Param, 1, 0, 0, 1), // val
                        IrInst::new(IrOp::Copy, 2, 1, 0, 0),  // copy-prop into AtomicRmw
                        IrInst::new(IrOp::AtomicRmw, 3, 0, 2, rmw_imm(w, subop)),
                        IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                        IrInst::new(IrOp::Ret, 0, 3, 0, 0),
                    ],
                );
            }
            for &want_flag in &[false, true] {
                let suffix = if want_flag { "flag" } else { "old" };
                let name = format!("cas_w{w}_{suffix}");
                add_fn(
                    &name,
                    3,
                    6,
                    vec![
                        IrInst::new(IrOp::Param, 0, 0, 0, 0), // ptr
                        IrInst::new(IrOp::Param, 1, 0, 0, 1), // expected
                        IrInst::new(IrOp::Param, 2, 0, 0, 2), // desired
                        IrInst::new(IrOp::Copy, 3, 2, 0, 0),  // copy-prop & DCE test on desired!
                        IrInst::new(IrOp::AtomicCmpXchg, 4, 0, 1, cas_imm(w, want_flag, 3)),
                        IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                        IrInst::new(IrOp::Ret, 0, 4, 0, 0),
                    ],
                );
            }
        }

        // Also test single-use ConstI64 passed ONLY as `desired` of AtomicCmpXchg across DCE!
        add_fn(
            "cas_const_desired",
            2,
            4,
            vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),         // ptr
                IrInst::new(IrOp::Param, 1, 0, 0, 1),         // expected
                IrInst::new(IrOp::ConstI64, 2, 0, 0, 0x7777), // single-use desired const!
                IrInst::new(IrOp::AtomicCmpXchg, 3, 0, 1, cas_imm(8, false, 2)),
                IrInst::new(IrOp::Ret, 0, 3, 0, 0),
            ],
        );

        // FSqrt64 + Fence
        add_fn(
            "fsqrt64_fn",
            1,
            4,
            vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),
                IrInst::new(IrOp::Copy, 1, 0, 0, 0),
                IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                IrInst::new(IrOp::FSqrt64, 2, 1, 0, 0),
                IrInst::new(IrOp::Ret, 0, 2, 0, 0),
            ],
        );

        optimize_ir_module(&mut m);
        // Ensure Fence, AtomicRmw, AtomicCmpXchg, FSqrt64, and ConstI64(0x7777) survived DCE!
        assert!(m.insts.iter().any(|i| i.op == IrOp::Fence as u16));
        assert!(m.insts.iter().any(|i| i.op == IrOp::FSqrt64 as u16));
        assert!(
            m.insts
                .iter()
                .any(|i| i.op == IrOp::ConstI64 as u16 && i.imm == 0x7777),
            "DCE must preserve ConstI64 used only as AtomicCmpXchg desired_vreg"
        );

        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        assert!(res_sysv.metas.iter().all(|mt| mt.status == 0));
        // Verify mfence (`0F AE F0`) and sqrtsd (`F2 0F 51 C0`) machine bytes are present
        assert!(res_win.code.windows(3).any(|w| w == [0x0F, 0xAE, 0xF0]));
        assert!(res_win.code.windows(4).any(|w| w == [0xF2, 0x0F, 0x51, 0xC0]));

        #[cfg(windows)]
        {
            // 1. 64-bit AtomicRmw: Add, Sub, Xchg, And, Or, Xor
            let mut v64: u64 = 100;
            let p64 = (&mut v64 as *mut u64) as i64;
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s0", &[p64, 25]).unwrap(), 100);
            assert_eq!(v64, 125);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s1", &[p64, 35]).unwrap(), 125);
            assert_eq!(v64, 90);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s2", &[p64, 0xF0F0]).unwrap(), 90);
            assert_eq!(v64, 0xF0F0);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s3", &[p64, 0xFF00]).unwrap(), 0xF0F0);
            assert_eq!(v64, 0xF000);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s4", &[p64, 0x00AA]).unwrap(), 0xF000);
            assert_eq!(v64, 0xF0AA);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w8_s5", &[p64, 0xFFFF]).unwrap(), 0xF0AA);
            assert_eq!(v64, 0x0F55);

            // 2. 32-bit AtomicRmw (verify neighboring 32-bit lane is untouched + zero-ext return)
            let mut v32: [u32; 2] = [0x8000_0010, 0xCAFE_BABE];
            let p32 = v32.as_mut_ptr() as i64;
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s0", &[p32, 5]).unwrap(),
                0x8000_0010i64
            );
            assert_eq!(v32, [0x8000_0015, 0xCAFE_BABE]);
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s1", &[p32, 0x15]).unwrap(),
                0x8000_0015i64
            );
            assert_eq!(v32, [0x8000_0000, 0xCAFE_BABE]);
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s2", &[p32, 0x1234_5678]).unwrap(),
                0x8000_0000i64
            );
            assert_eq!(v32, [0x1234_5678, 0xCAFE_BABE]);
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s3", &[p32, 0x0000_FFFF]).unwrap(),
                0x1234_5678i64
            );
            assert_eq!(v32, [0x0000_5678, 0xCAFE_BABE]);
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s4", &[p32, 0xA000_0001]).unwrap(),
                0x0000_5678i64
            );
            assert_eq!(v32, [0xA000_5679, 0xCAFE_BABE]);
            assert_eq!(
                jit_exec_i64(&res_win, "rmw_w4_s5", &[p32, 0xA000_0009]).unwrap(),
                0xA000_5679i64
            );
            assert_eq!(v32, [0x0000_5670, 0xCAFE_BABE]);

            // 3. 8-bit AtomicRmw (verify neighboring bytes untouched + zero-ext return)
            let mut v8: [u8; 4] = [0xF0, 0x11, 0x22, 0x33];
            let p8 = v8.as_mut_ptr() as i64;
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s0", &[p8, 0x05]).unwrap(), 0xF0);
            assert_eq!(v8, [0xF5, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s1", &[p8, 0x05]).unwrap(), 0xF5);
            assert_eq!(v8, [0xF0, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s2", &[p8, 0xAA]).unwrap(), 0xF0);
            assert_eq!(v8, [0xAA, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s3", &[p8, 0x0F]).unwrap(), 0xAA);
            assert_eq!(v8, [0x0A, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s4", &[p8, 0x50]).unwrap(), 0x0A);
            assert_eq!(v8, [0x5A, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "rmw_w1_s5", &[p8, 0xFF]).unwrap(), 0x5A);
            assert_eq!(v8, [0xA5, 0x11, 0x22, 0x33]);

            // 4. AtomicCmpXchg (64-bit, 32-bit, 8-bit; old value + i1 flag; success + failure)
            v64 = 1000;
            assert_eq!(jit_exec_i64(&res_win, "cas_w8_old", &[p64, 999, 2000]).unwrap(), 1000);
            assert_eq!(v64, 1000);
            assert_eq!(jit_exec_i64(&res_win, "cas_w8_old", &[p64, 1000, 2000]).unwrap(), 1000);
            assert_eq!(v64, 2000);
            assert_eq!(jit_exec_i64(&res_win, "cas_w8_flag", &[p64, 1000, 3000]).unwrap(), 0);
            assert_eq!(v64, 2000);
            assert_eq!(jit_exec_i64(&res_win, "cas_w8_flag", &[p64, 2000, 3000]).unwrap(), 1);
            assert_eq!(v64, 3000);
            assert_eq!(jit_exec_i64(&res_win, "cas_const_desired", &[p64, 3000]).unwrap(), 3000);
            assert_eq!(v64, 0x7777);

            // Pass negative i64 (-5 = 0xFFFF_FFFF_FFFF_FFFB) to verify 32-bit zero-ext on match!
            v32[0] = (-5i32) as u32;
            assert_eq!(
                jit_exec_i64(&res_win, "cas_w4_old", &[p32, -5i64, 77]).unwrap(),
                ((-5i32) as u32) as i64
            );
            assert_eq!(v32, [77, 0xCAFE_BABE]);
            assert_eq!(jit_exec_i64(&res_win, "cas_w4_flag", &[p32, 0, 88]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_win, "cas_w4_flag", &[p32, 77, 88]).unwrap(), 1);
            assert_eq!(v32, [88, 0xCAFE_BABE]);

            v8[0] = 0xFE;
            assert_eq!(jit_exec_i64(&res_win, "cas_w1_old", &[p8, -2i64, 0x42]).unwrap(), 0xFE);
            assert_eq!(v8, [0x42, 0x11, 0x22, 0x33]);
            assert_eq!(jit_exec_i64(&res_win, "cas_w1_flag", &[p8, 0x00, 0x99]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_win, "cas_w1_flag", &[p8, 0x42, 0x99]).unwrap(), 1);
            assert_eq!(v8, [0x99, 0x11, 0x22, 0x33]);

            // 5. FSqrt64: sqrt(2.25) == 1.5, sqrt(144.0) == 12.0
            let r_1_5 = jit_exec_i64(&res_win, "fsqrt64_fn", &[2.25f64.to_bits() as i64]).unwrap();
            assert_eq!(r_1_5 as u64, 1.5f64.to_bits());
            let r_12 = jit_exec_i64(&res_win, "fsqrt64_fn", &[144.0f64.to_bits() as i64]).unwrap();
            assert_eq!(r_12 as u64, 12.0f64.to_bits());
        }
    }

    #[test]
    fn coff_comdat_and_elf64_weak_local_writable_data_and_jit() {
        use gpucxx_ir::DataSymbol;

        // Build a module exercising ALL 3 SymbolLinkages (`External`, `Internal`, `WeakOdr`)
        // on both functions and data symbols (read-only `.rdata`/`.rodata` AND writable `.data`):
        // - fn 0 `entry_ext` (External): calls `internal_bump` (Internal via Call) and `comdat_fn`
        //   (WeakOdr via CallExtern), reads `.rdata` constant `ro_const`, mutates `.data` `g_accum`.
        // - fn 1 `internal_bump` (Internal): `x + 10`
        // - fn 2 `comdat_fn` (WeakOdr): loads & increments COMDAT `.data` `_OptionsStorage`, adds `x`.
        let mut m = IrModule::default();
        m.extern_symbols.push("comdat_fn".into());       // 0 -> WeakOdr function
        m.extern_symbols.push("ro_const".into());        // 1 -> Internal .rdata/.rodata
        m.extern_symbols.push("g_accum".into());         // 2 -> Internal writable .data
        m.extern_symbols.push("_OptionsStorage".into()); // 3 -> WeakOdr writable COMDAT .data
        m.extern_symbols.push("comdat_str".into());      // 4 -> WeakOdr read-only COMDAT .rdata

        m.data_symbols.push(DataSymbol {
            name: "ro_const".into(),
            align: 8,
            bytes: 42i64.to_le_bytes().to_vec(),
            writable: false,
            linkage: SymbolLinkage::Internal,
            relocs: Vec::new(),
        });
        m.data_symbols.push(DataSymbol {
            name: "g_accum".into(),
            align: 8,
            bytes: 100i64.to_le_bytes().to_vec(),
            writable: true,
            linkage: SymbolLinkage::Internal,
            relocs: Vec::new(),
        });
        m.data_symbols.push(DataSymbol {
            name: "_OptionsStorage".into(),
            align: 8,
            bytes: 7i64.to_le_bytes().to_vec(),
            writable: true,
            linkage: SymbolLinkage::WeakOdr,
            relocs: Vec::new(),
        });
        m.data_symbols.push(DataSymbol {
            name: "comdat_str".into(),
            align: 8,
            bytes: b"OK\0\0\0\0\0\0".to_vec(),
            writable: false,
            linkage: SymbolLinkage::WeakOdr,
            relocs: Vec::new(),
        });
        m.data_symbols.push(DataSymbol {
            name: "exported_data".into(),
            align: 8,
            bytes: 999i64.to_le_bytes().to_vec(),
            writable: true,
            linkage: SymbolLinkage::External,
            relocs: Vec::new(),
        });

        // fn 0: entry_ext(x):
        //   r1 = internal_bump(x)          [Call fn 1]
        //   r2 = comdat_fn(r1)             [CallExtern sym 0]
        //   p_ro = &ro_const               [GlobalAddr sym 1]
        //   v_ro = *p_ro (42)
        //   p_acc = &g_accum               [GlobalAddr sym 2]
        //   old_acc = atomic_fetch_add(p_acc, v_ro) (100 -> 142)
        //   new_acc = *p_acc (142)
        //   return r2 + old_acc + new_acc
        let f0 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::Call, 1, 0, 0, 1),
            IrInst::new(IrOp::Arg, 0, 1, 0, 0),
            IrInst::new(IrOp::CallExtern, 2, 0, 0, 0),
            IrInst::new(IrOp::GlobalAddr, 3, 0, 0, 1),
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 0),
            IrInst::new(IrOp::Load64, 5, 3, 4, 0),
            IrInst::new(IrOp::GlobalAddr, 6, 0, 0, 2),
            IrInst::new(IrOp::AtomicRmw, 7, 6, 5, 8), // width=8, subop=0 (Add)
            IrInst::new(IrOp::Load64, 8, 6, 4, 0),
            IrInst::new(IrOp::Add, 9, 2, 7, 0),
            IrInst::new(IrOp::Add, 10, 9, 8, 0),
            IrInst::new(IrOp::Ret, 0, 10, 0, 0),
        ];
        // fn 1: internal_bump(x) -> x + 10
        let f1 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 10),
            IrInst::new(IrOp::Add, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];
        // fn 2: comdat_fn(y): loads `_OptionsStorage` (7) + first byte of `comdat_str` ('O'=79) + y
        let f2 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::GlobalAddr, 1, 0, 0, 3),
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 0),
            IrInst::new(IrOp::Load64, 3, 1, 2, 0),
            IrInst::new(IrOp::GlobalAddr, 4, 0, 0, 4),
            IrInst::new(IrOp::Load8, 5, 4, 0, 0),
            IrInst::new(IrOp::Add, 6, 0, 3, 0),
            IrInst::new(IrOp::Add, 7, 6, 5, 0),
            IrInst::new(IrOp::Ret, 0, 7, 0, 0),
        ];

        let mut push_f = |name: &str, lk: SymbolLinkage, pc: u32, rc: u32, body: Vec<IrInst>| {
            let off = m.insts.len() as u32;
            let cnt = body.len() as u32;
            m.func_names.push(name.into());
            m.func_linkages.push(lk);
            m.funcs.push(IrFuncHeader {
                inst_offset: off,
                inst_count: cnt,
                reg_count: rc,
                param_count: pc,
            });
            m.insts.extend(body);
        };
        push_f("entry_ext", SymbolLinkage::External, 1, 11, f0);
        push_f("internal_bump", SymbolLinkage::Internal, 1, 3, f1);
        push_f("comdat_fn", SymbolLinkage::WeakOdr, 1, 8, f2);

        // --- 1. COFF x64 validation ---
        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let coff = write_coff_x64(&res_win);
        assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664);
        // Sections:
        // [1] main .text (0x6050_0020)
        // [2] non-COMDAT .rdata (0x4050_0040)
        // [3] non-COMDAT .data  (0xC050_0040)
        // [4] COMDAT .text for `comdat_fn` (0x6050_1020)
        // [5] COMDAT .data for `_OptionsStorage` (0xC050_1040)
        // [6] COMDAT .rdata for `comdat_str` (0x4050_1040)
        assert_eq!(u16::from_le_bytes([coff[2], coff[3]]), 6);

        let shdr_chars = |sec_idx_0: usize| -> u32 {
            let b = 20 + sec_idx_0 * 40;
            u32::from_le_bytes(coff[b + 36..b + 40].try_into().unwrap())
        };
        assert_eq!(shdr_chars(0), 0x6050_0020);
        assert_eq!(shdr_chars(1), 0x4050_0040);
        assert_eq!(shdr_chars(2), 0xC050_0040);
        assert_eq!(shdr_chars(3), 0x6050_1020);
        assert_eq!(shdr_chars(4), 0xC050_1040);
        assert_eq!(shdr_chars(5), 0x4050_1040);

        // Verify COMDAT .text section [4] has 2 relocations with section-relative VirtualAddress < code_len!
        let ctext_b = 20 + 3 * 40;
        let ctext_sz = u32::from_le_bytes(coff[ctext_b + 16..ctext_b + 20].try_into().unwrap());
        let ctext_rel_ptr =
            u32::from_le_bytes(coff[ctext_b + 24..ctext_b + 28].try_into().unwrap()) as usize;
        let ctext_nrel = u16::from_le_bytes(coff[ctext_b + 32..ctext_b + 34].try_into().unwrap());
        assert_eq!(ctext_sz, res_win.metas[2].code_len);
        assert_eq!(ctext_nrel, 2);
        for ri in 0..2usize {
            let rb = ctext_rel_ptr + ri * 10;
            let vaddr = u32::from_le_bytes(coff[rb..rb + 4].try_into().unwrap());
            assert!(
                vaddr + 4 <= ctext_sz,
                "COMDAT reloc VirtualAddress {vaddr} must be relative to COMDAT section (size {ctext_sz})"
            );
        }

        // Verify COFF symbol table: `entry_ext` (EXTERNAL=2), `internal_bump` (STATIC=3),
        // followed by COMDAT section symbol (.text, STATIC=3, num_aux=1) + Aux Format 5 (Selection=2) + leader (`comdat_fn`, Value=0, Sec=4, EXTERNAL=2)
        let sym_ptr = u32::from_le_bytes(coff[8..12].try_into().unwrap()) as usize;
        assert_eq!(coff[sym_ptr + 16], 2); // entry_ext -> EXTERNAL
        assert_eq!(coff[sym_ptr + 18 + 16], 3); // internal_bump -> STATIC
        let csec_sym = sym_ptr + 2 * 18;
        assert_eq!(&coff[csec_sym..csec_sym + 8], b".text\0\0\0");
        assert_eq!(i16::from_le_bytes(coff[csec_sym + 12..csec_sym + 14].try_into().unwrap()), 4);
        assert_eq!(coff[csec_sym + 16], 3); // STATIC
        assert_eq!(coff[csec_sym + 17], 1); // 1 Aux record
        let csec_aux = csec_sym + 18;
        assert_eq!(
            u32::from_le_bytes(coff[csec_aux..csec_aux + 4].try_into().unwrap()),
            ctext_sz
        );
        assert_eq!(u16::from_le_bytes(coff[csec_aux + 4..csec_aux + 6].try_into().unwrap()), 2);
        assert_eq!(coff[csec_aux + 14], 2); // IMAGE_COMDAT_SELECT_ANY = 2
        let cleader = csec_aux + 18;
        assert_eq!(u32::from_le_bytes(coff[cleader + 8..cleader + 12].try_into().unwrap()), 0); // Value = 0
        assert_eq!(i16::from_le_bytes(coff[cleader + 12..cleader + 14].try_into().unwrap()), 4); // Section 4
        assert_eq!(u16::from_le_bytes(coff[cleader + 14..cleader + 16].try_into().unwrap()), 0x20); // DTYPE_FUNCTION
        assert_eq!(coff[cleader + 16], 2); // EXTERNAL

        // Verify Windows JIT patches WeakOdr CallExtern + .rdata + mutable .data seamlessly!
        #[cfg(windows)]
        {
            // x = 5:
            //   internal_bump(5) = 15
            //   comdat_fn(15) = 15 + 7 + 79 ('O') = 101
            //   old_acc = 100, new_acc = 142
            //   total = 101 + 100 + 142 = 343
            assert_eq!(jit_exec_i64(&res_win, "entry_ext", &[5]).unwrap(), 343);
        }

        // --- 2. ELF64 x86-64 validation ---
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        let elf = write_elf64_x86_64(&res_sysv);
        assert_eq!(&elf[0..4], b"\x7FELF");
        // Sections: [0] NULL, [1] .text, [2] .rodata, [3] .data, [4] .rela.text, [5] .symtab, [6] .strtab, [7] .shstrtab
        assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 8);
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;

        // Check .data section header flags == SHF_ALLOC | SHF_WRITE (0x3)
        let data_sh = shoff + 3 * 64;
        let data_flags = u64::from_le_bytes(elf[data_sh + 8..data_sh + 16].try_into().unwrap());
        assert_eq!(data_flags, 0x3);

        // Check .symtab ordering: ALL symbols < sh_info must have STB_LOCAL (0),
        // and ALL symbols >= sh_info must have STB_GLOBAL (1) or STB_WEAK (2)!
        let sym_sh = shoff + 5 * 64;
        let elf_sym_off =
            u64::from_le_bytes(elf[sym_sh + 24..sym_sh + 32].try_into().unwrap()) as usize;
        let elf_sym_sz =
            u64::from_le_bytes(elf[sym_sh + 32..sym_sh + 40].try_into().unwrap()) as usize;
        let first_global =
            u32::from_le_bytes(elf[sym_sh + 44..sym_sh + 48].try_into().unwrap()) as usize;
        let nsyms = elf_sym_sz / 24;
        // [0]=UNDEF, [1]=internal_bump (LOCAL FUNC), [2]=ro_const (LOCAL OBJ), [3]=g_accum (LOCAL OBJ)
        assert_eq!(first_global, 4);
        assert_eq!(nsyms, 9); // + entry_ext(GLOBAL), comdat_fn(WEAK), _OptionsStorage(WEAK), comdat_str(WEAK), exported_data(GLOBAL)
        let mut saw_weak_func = false;
        let mut saw_weak_obj = false;
        for si in 1..nsyms {
            let st_info = elf[elf_sym_off + si * 24 + 4];
            let bind = st_info >> 4;
            let stype = st_info & 0x0F;
            if si < first_global {
                assert_eq!(bind, 0, "symbol #{si} before first_global must be STB_LOCAL");
            } else {
                assert!(
                    bind == 1 || bind == 2,
                    "symbol #{si} at/after first_global must be STB_GLOBAL or STB_WEAK (got {bind})"
                );
                if bind == 2 && stype == 2 {
                    saw_weak_func = true;
                }
                if bind == 2 && stype == 1 {
                    saw_weak_obj = true;
                }
            }
        }
        assert!(saw_weak_func, "expected STB_WEAK | STT_FUNC in ELF64 .symtab");
        assert!(saw_weak_obj, "expected STB_WEAK | STT_OBJECT in ELF64 .symtab");
    }

    #[test]
    fn coff_and_elf64_data_section_relocs_for_vtable_and_fn_table() {
        use gpucxx_ir::{DataReloc, DataSymbol};

        // Module with:
        // - fn 0 `impl_double(x)`: returns x * 2
        // - fn 1 `call_via_vtable(x)`: loads vtable[0] (from `.rdata`) and invokes it via CallIndirect
        // - `.rdata` `vtable_shape` with DataReloc -> `impl_double` (offset 0) & external `ext_dtor` (offset 8, addend 16)
        // - `.data` `fn_table` with DataReloc -> `impl_double` (offset 0, addend 0)
        // - COMDAT `.rdata` `weak_vtable` with DataReloc -> `impl_double` (offset 0)
        let mut m = IrModule::default();
        m.extern_symbols.push("vtable_shape".into());
        m.data_symbols.push(DataSymbol {
            name: "vtable_shape".into(),
            align: 8,
            bytes: vec![0u8; 16],
            writable: false,
            linkage: SymbolLinkage::External,
            relocs: vec![
                DataReloc {
                    offset: 0,
                    symbol: "impl_double".into(),
                    addend: 0,
                },
                DataReloc {
                    offset: 8,
                    symbol: "ext_dtor".into(),
                    addend: 16,
                },
            ],
        });
        m.data_symbols.push(DataSymbol {
            name: "fn_table".into(),
            align: 8,
            bytes: vec![0u8; 8],
            writable: true,
            linkage: SymbolLinkage::External,
            relocs: vec![DataReloc {
                offset: 0,
                symbol: "impl_double".into(),
                addend: 0,
            }],
        });
        m.data_symbols.push(DataSymbol {
            name: "weak_vtable".into(),
            align: 8,
            bytes: vec![0u8; 8],
            writable: false,
            linkage: SymbolLinkage::WeakOdr,
            relocs: vec![DataReloc {
                offset: 0,
                symbol: "impl_double".into(),
                addend: 8,
            }],
        });

        let f0 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 2),
            IrInst::new(IrOp::Mul, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];
        let f1 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::GlobalAddr, 1, 0, 0, 0), // &vtable_shape
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 0),
            IrInst::new(IrOp::Load64, 3, 1, 2, 0), // vtable_shape[0] == &impl_double
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::CallIndirect, 4, 3, 0, 0),
            IrInst::new(IrOp::Ret, 0, 4, 0, 0),
        ];
        m.func_names.push("impl_double".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f0.len() as u32,
            reg_count: 3,
            param_count: 1,
        });
        let f1_off = f0.len() as u32;
        m.func_names.push("call_via_vtable".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: f1_off,
            inst_count: f1.len() as u32,
            reg_count: 5,
            param_count: 1,
        });
        m.insts.extend(f0);
        m.insts.extend(f1);

        // 1. Validate COFF x64 `.rdata`, `.data`, and COMDAT `.rdata` ADDR64 relocations
        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let coff = write_coff_x64(&res_win);
        // Sections: [0]=.text, [1]=.rdata, [2]=.data, [3]=COMDAT .rdata (weak_vtable)
        assert_eq!(u16::from_le_bytes([coff[2], coff[3]]), 4);
        let read_coff_sh = |idx: usize| -> (u32, u32, u32, u16) {
            let b = 20 + idx * 40;
            let raw_ptr = u32::from_le_bytes(coff[b + 20..b + 24].try_into().unwrap());
            let rel_ptr = u32::from_le_bytes(coff[b + 24..b + 28].try_into().unwrap());
            let chars = u32::from_le_bytes(coff[b + 36..b + 40].try_into().unwrap());
            let nrel = u16::from_le_bytes(coff[b + 32..b + 34].try_into().unwrap());
            (raw_ptr, rel_ptr, chars, nrel)
        };
        let (rdata_raw, rdata_rel_ptr, _, rdata_nrel) = read_coff_sh(1);
        assert_eq!(rdata_nrel, 2);
        // Inline addend 16 stored at rdata[8..16]
        assert_eq!(
            i64::from_le_bytes(coff[rdata_raw as usize + 8..rdata_raw as usize + 16].try_into().unwrap()),
            16
        );
        // Both relocs must have IMAGE_REL_AMD64_ADDR64 (0x0001)
        for ri in 0..2usize {
            let rb = rdata_rel_ptr as usize + ri * 10;
            let vaddr = u32::from_le_bytes(coff[rb..rb + 4].try_into().unwrap());
            let rtype = u16::from_le_bytes(coff[rb + 8..rb + 10].try_into().unwrap());
            assert_eq!(vaddr, (ri * 8) as u32);
            assert_eq!(rtype, 0x0001);
        }
        let (_, data_rel_ptr, _, data_nrel) = read_coff_sh(2);
        assert_eq!(data_nrel, 1);
        assert_eq!(
            u16::from_le_bytes(coff[data_rel_ptr as usize + 8..data_rel_ptr as usize + 10].try_into().unwrap()),
            0x0001
        );
        let (cd_raw, cd_rel_ptr, _, cd_nrel) = read_coff_sh(3);
        assert_eq!(cd_nrel, 1);
        assert_eq!(
            i64::from_le_bytes(coff[cd_raw as usize..cd_raw as usize + 8].try_into().unwrap()),
            8
        );
        assert_eq!(
            u16::from_le_bytes(coff[cd_rel_ptr as usize + 8..cd_rel_ptr as usize + 10].try_into().unwrap()),
            0x0001
        );

        // Windows JIT must patch vtable_shape[0] -> &impl_double so indirect virtual call works!
        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res_win, "call_via_vtable", &[21]).unwrap(), 42);
        }

        // 2. Validate ELF64 `.rela.rodata` and `.rela.data` with R_X86_64_64 (1)
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        let elf = write_elf64_x86_64(&res_sysv);
        // Sections: [0]=NULL, [1]=.text, [2]=.rodata, [3]=.data, [4]=.rela.text, [5]=.rela.rodata, [6]=.rela.data, [7]=.symtab, [8]=.strtab, [9]=.shstrtab
        assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 10);
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let read_sh = |idx: usize| -> (u32, u64, u64, u32, u32, u64) {
            let b = shoff + idx * 64;
            (
                u32::from_le_bytes(elf[b + 4..b + 8].try_into().unwrap()),
                u64::from_le_bytes(elf[b + 24..b + 32].try_into().unwrap()),
                u64::from_le_bytes(elf[b + 32..b + 40].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 40..b + 44].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 44..b + 48].try_into().unwrap()),
                u64::from_le_bytes(elf[b + 56..b + 64].try_into().unwrap()),
            )
        };
        let (rr_ty, rr_off, rr_sz, rr_link, rr_info, rr_entsz) = read_sh(5);
        assert_eq!(rr_ty, 4); // SHT_RELA
        assert_eq!(rr_sz, 3 * 24); // 2 in vtable_shape + 1 in weak_vtable
        assert_eq!(rr_link, 7); // .symtab
        assert_eq!(rr_info, 2); // .rodata
        assert_eq!(rr_entsz, 24);
        // Second entry in .rela.rodata has r_offset=8, r_type=1 (R_X86_64_64), r_addend=16
        let r1 = rr_off as usize + 24;
        assert_eq!(u64::from_le_bytes(elf[r1..r1 + 8].try_into().unwrap()), 8);
        assert_eq!(u64::from_le_bytes(elf[r1 + 8..r1 + 16].try_into().unwrap()) & 0xFFFF_FFFF, 1);
        assert_eq!(i64::from_le_bytes(elf[r1 + 16..r1 + 24].try_into().unwrap()), 16);

        let (rd_ty, rd_off, rd_sz, rd_link, rd_info, rd_entsz) = read_sh(6);
        assert_eq!(rd_ty, 4); // SHT_RELA
        assert_eq!(rd_sz, 24);
        assert_eq!(rd_link, 7); // .symtab
        assert_eq!(rd_info, 3); // .data
        assert_eq!(rd_entsz, 24);
        assert_eq!(u64::from_le_bytes(elf[rd_off as usize + 8..rd_off as usize + 16].try_into().unwrap()) & 0xFFFF_FFFF, 1);
    }

    #[test]
    fn arm_thumb2_codegen_and_elf32_em_arm_writer() {
        use gpucxx_ir::{DataReloc, DataSymbol};

        let mut m = IrModule::default();
        m.extern_symbols.push("arm_ext_log".into()); // 0
        m.extern_symbols.push("arm_const".into());   // 1
        m.data_symbols.push(DataSymbol {
            name: "arm_const".into(),
            align: 4,
            bytes: 0x1234_5678u32.to_le_bytes().to_vec(),
            writable: false,
            linkage: SymbolLinkage::Internal,
            relocs: Vec::new(),
        });
        m.data_symbols.push(DataSymbol {
            name: "arm_vtable".into(),
            align: 4,
            bytes: vec![0u8; 4],
            writable: false,
            linkage: SymbolLinkage::External,
            relocs: vec![DataReloc {
                offset: 0,
                symbol: "fib_arm".into(),
                addend: 0,
            }],
        });

        // fn 0: fib_arm(n) (iterative loop + branch fixups)
        let f_fib = vec![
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

        // fn 1: mcu_entry(x, ptr, fp_bits) -> tests Call, CallExtern, GlobalAddr, AtomicRmw, Fence, FSqrt64
        let f_entry = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::Param, 2, 0, 0, 2),
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::Call, 3, 0, 0, 0),          // fib_arm(x)
            IrInst::new(IrOp::GlobalAddr, 4, 0, 0, 1),    // &arm_const
            IrInst::new(IrOp::Arg, 0, 4, 0, 0),
            IrInst::new(IrOp::CallExtern, 5, 0, 0, 0),    // arm_ext_log(&arm_const)
            IrInst::new(IrOp::AtomicRmw, 6, 1, 3, 4),     // width=4, subop=Add
            IrInst::new(IrOp::Fence, 0, 0, 0, 0),         // dmb sy
            IrInst::new(IrOp::FSqrt64, 7, 2, 0, 0),       // vsqrt.f32
            IrInst::new(IrOp::Add, 8, 5, 6, 0),
            IrInst::new(IrOp::Add, 9, 8, 7, 0),
            IrInst::new(IrOp::Ret, 0, 9, 0, 0),
        ];

        m.func_names.push("fib_arm".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f_fib.len() as u32,
            reg_count: 7,
            param_count: 1,
        });
        let off1 = f_fib.len() as u32;
        m.func_names.push("mcu_entry".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: f_entry.len() as u32,
            reg_count: 10,
            param_count: 3,
        });
        m.insts.extend(f_fib);
        m.insts.extend(f_entry);

        let res = codegen_module_cpu(&m, TargetAbi::ArmThumb2M).unwrap();
        assert_eq!(res.abi, TargetAbi::ArmThumb2M);
        assert_eq!(res.metas.len(), 2);
        assert_eq!(res.code.len() % 4, 0);
        // Compact 7-reg allocator: fib_arm has 7 vregs -> all in {r4..r6, r8..r11}, frame == 0!
        // Prologue is push.w {r4..r6, r8..r11, lr} = (0xE92D, 0x4F70) -> [2D E9 70 4F]
        assert_eq!(&res.code[0..4], &[0x2D, 0xE9, 0x70, 0x4F]);
        // fib_arm shrank from 148 bytes (all-stack) to <= 68 bytes (>2.1x smaller!)
        assert!(
            res.metas[0].code_len <= 68,
            "expected compact fib_arm <= 68 bytes, got {}",
            res.metas[0].code_len
        );
        // Verify dmb sy (BF F3 5F 8F) and vsqrt.f32 (B1 EE C0 0A)
        assert!(res.code.windows(4).any(|w| w == [0xBF, 0xF3, 0x5F, 0x8F]));
        assert!(res.code.windows(4).any(|w| w == [0xB1, 0xEE, 0xC0, 0x0A]));
        // 3 relocs in mcu_entry: intra-module Call(fib_arm) [0x8000_0000 | 0], GlobalAddr(arm_const), CallExtern(arm_ext_log)
        assert_eq!(res.relocs.len(), 3);
        assert_eq!(res.relocs[0].symbol_idx, 0x8000_0000);
        assert_eq!(res.relocs[0].kind, RelocKind::CallRel32 as u32);

        let elf = write_elf32_arm_thumb2(&res);
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(elf[4], 1); // ELFCLASS32
        assert_eq!(elf[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 40); // EM_ARM
        assert_eq!(u32::from_le_bytes(elf[36..40].try_into().unwrap()), 0x0500_0400); // EABI5 | HARD_FLOAT

        let shoff = u32::from_le_bytes(elf[32..36].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes([elf[48], elf[49]]) as usize;
        let shstrndx = u16::from_le_bytes([elf[50], elf[51]]) as usize;
        // Per-function sections for --gc-sections:
        // [0] NULL, [1] .text.fib_arm, [2] .text.mcu_entry, [3] .rodata,
        // [4] .rel.text.mcu_entry, [5] .rel.rodata, [6] .ARM.attributes, [7] .symtab, [8] .strtab, [9] .shstrtab
        assert_eq!(shnum, 10);
        assert_eq!(shstrndx, 9);
        assert_eq!(elf.len(), shoff + shnum * 40);

        let read_sh32 = |idx: usize| -> (u32, u32, u32, u32, u32, u32) {
            let b = shoff + idx * 40;
            (
                u32::from_le_bytes(elf[b..b + 4].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 4..b + 8].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 16..b + 20].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 20..b + 24].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 24..b + 28].try_into().unwrap()),
                u32::from_le_bytes(elf[b + 28..b + 32].try_into().unwrap()),
            )
        };
        let (_, _, shstr_off, shstr_sz, _, _) = read_sh32(shstrndx);
        let shstr = &elf[shstr_off as usize..(shstr_off + shstr_sz) as usize];
        let sh_name_str = |name_off: u32| -> &str {
            let s = &shstr[name_off as usize..];
            let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            std::str::from_utf8(&s[..end]).unwrap()
        };

        let (n1, t1, _, sz1, _, _) = read_sh32(1);
        assert_eq!(sh_name_str(n1), ".text.fib_arm");
        assert_eq!(t1, 1);
        assert_eq!(sz1, res.metas[0].code_len);

        let (n2, t2, _, sz2, _, _) = read_sh32(2);
        assert_eq!(sh_name_str(n2), ".text.mcu_entry");
        assert_eq!(t2, 1);
        assert_eq!(sz2, res.metas[1].code_len);

        // Check .rel.text.mcu_entry: SHT_REL (9), sh_info = 2 (.text.mcu_entry), 3 relocs (24 bytes):
        //   r0: R_ARM_THM_CALL (10) -> fib_arm (sym #2)
        //   r1: R_ARM_ABS32    (2)  -> arm_const
        //   r2: R_ARM_THM_CALL (10) -> arm_ext_log
        let (rt_nm, rt_ty, rt_off, rt_sz, rt_link, rt_info) = read_sh32(4);
        assert_eq!(sh_name_str(rt_nm), ".rel.text.mcu_entry");
        assert_eq!(rt_ty, 9);
        assert_eq!(rt_sz, 24);
        assert_eq!(rt_link, 7); // .symtab
        assert_eq!(rt_info, 2); // .text.mcu_entry
        let r0_info = u32::from_le_bytes(elf[rt_off as usize + 4..rt_off as usize + 8].try_into().unwrap());
        let r1_info = u32::from_le_bytes(elf[rt_off as usize + 12..rt_off as usize + 16].try_into().unwrap());
        let r2_info = u32::from_le_bytes(elf[rt_off as usize + 20..rt_off as usize + 24].try_into().unwrap());
        assert_eq!(r0_info & 0xFF, 10); // R_ARM_THM_CALL (intra-module fib_arm)
        assert_eq!(r0_info >> 8, 2);    // sym #2 = fib_arm
        assert_eq!(r1_info & 0xFF, 2);  // R_ARM_ABS32 (GlobalAddr arm_const)
        assert_eq!(r2_info & 0xFF, 10); // R_ARM_THM_CALL (CallExtern arm_ext_log)

        // Check .ARM.attributes (SHT_ARM_ATTRIBUTES = 0x70000003, starts with 'A' + len + "aeabi\0")
        let (_, attr_ty, attr_off, attr_sz, _, _) = read_sh32(6);
        assert_eq!(attr_ty, 0x7000_0003);
        assert!(attr_sz >= 20);
        assert_eq!(elf[attr_off as usize], b'A');
        assert_eq!(&elf[attr_off as usize + 5..attr_off as usize + 11], b"aeabi\0");

        // Check .symtab: STT_FUNC symbols must have st_value == 1 (offset 0 | Thumb bit) & distinct st_shndx!
        let (_, sym_ty, sym_off, sym_sz, _, first_global) = read_sh32(7);
        assert_eq!(sym_ty, 2);
        let nsyms = (sym_sz / 16) as usize;
        assert_eq!(first_global, 2); // [0]=UNDEF, [1]=arm_const (LOCAL)
        let mut func_shndxs = Vec::new();
        for si in 1..nsyms {
            let sb = sym_off as usize + si * 16;
            let st_value = u32::from_le_bytes(elf[sb + 4..sb + 8].try_into().unwrap());
            let st_info = elf[sb + 12];
            let st_shndx = u16::from_le_bytes([elf[sb + 14], elf[sb + 15]]);
            let stype = st_info & 0x0F;
            if stype == 2 {
                assert_eq!(st_value, 1, "per-function ARM Thumb-2 STT_FUNC symbol #{si} must have st_value == 1");
                func_shndxs.push(st_shndx);
            }
        }
        assert_eq!(func_shndxs, vec![1u16, 2u16]);
    }

    #[test]
    fn arm_thumb2_compact_regalloc_crc_and_leaf_zero_frame() {
        // 1. Leaf function with 2 vregs: add(a, b) -> a + b -> frame == 0, 16-bit push/pop!
        let f_add = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::Add, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];
        // 2. CRC-32 style bitwise inner loop (10 vregs: 7 in r4..r11, 3 spilled)
        let f_crc = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),         // crc
            IrInst::new(IrOp::Param, 1, 0, 0, 1),         // byte
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 0xEDB88320u32 as i64), // poly
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 8),      // limit
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 0),      // i = 0
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 1),      // one
            IrInst::new(IrOp::BitXor, 0, 0, 1, 0),        // crc ^= byte
            IrInst::new(IrOp::Label, 0, 0, 0, 0),
            IrInst::new(IrOp::CmpLt, 6, 4, 3, 0),         // i < 8
            IrInst::new(IrOp::BrIfZero, 0, 6, 0, 1),
            IrInst::new(IrOp::BitAnd, 7, 0, 5, 0),        // bit = crc & 1
            IrInst::new(IrOp::Shr, 0, 0, 5, 0),           // crc >>= 1
            IrInst::new(IrOp::BrIfZero, 0, 7, 0, 2),
            IrInst::new(IrOp::BitXor, 0, 0, 2, 0),        // crc ^= poly
            IrInst::new(IrOp::Label, 0, 0, 0, 2),
            IrInst::new(IrOp::Add, 4, 4, 5, 0),           // i += 1
            IrInst::new(IrOp::Jmp, 0, 0, 0, 0),
            IrInst::new(IrOp::Label, 0, 0, 0, 1),
            IrInst::new(IrOp::Ret, 0, 0, 0, 0),
        ];

        let mut m = IrModule::default();
        m.func_names.push("leaf_add".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f_add.len() as u32,
            reg_count: 3,
            param_count: 2,
        });
        let off = f_add.len() as u32;
        m.func_names.push("crc32_byte".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off,
            inst_count: f_crc.len() as u32,
            reg_count: 8,
            param_count: 2,
        });
        m.insts.extend(f_add);
        m.insts.extend(f_crc);

        let res = codegen_module_cpu(&m, TargetAbi::ArmThumb2M).unwrap();
        // leaf_add: push {r4,r5,r6,lr} (2B) + movx2 (4B) + adds (2B) + mov r0 (2B) + pop {r4,r5,r6,pc} (2B) = 12 bytes!
        assert!(
            res.metas[0].code_len <= 16,
            "expected leaf_add <= 16 bytes, got {}",
            res.metas[0].code_len
        );
        // crc32_byte: 19 IR insts -> previously ~184B, now <= 88B (>2x smaller!)
        assert!(
            res.metas[1].code_len <= 88,
            "expected crc32_byte <= 88 bytes, got {}",
            res.metas[1].code_len
        );
    }

    #[test]
    fn lean4_verified_thumb2_safety_checks() {
        // Bug 1: Thumb-2 AtomicRmw / AtomicCmpXchg must reject width == 8 instead of truncating to 32-bit ldrex/strex
        for op in [IrOp::AtomicRmw, IrOp::AtomicCmpXchg] {
            let mut m = IrModule::default();
            m.func_names.push("atomic64".into());
            let insts = vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),
                IrInst::new(IrOp::Param, 1, 0, 0, 1),
                IrInst::new(op, 2, 0, 1, 8), // width = 8
                IrInst::new(IrOp::Ret, 0, 2, 0, 0),
            ];
            m.funcs.push(IrFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                reg_count: 3,
                param_count: 2,
            });
            m.insts = insts;
            assert!(
                codegen_module_cpu(&m, TargetAbi::ArmThumb2M).is_err(),
                "Thumb-2 {:?} width=8 must be rejected",
                op
            );
        }

        // Bug 2: CPU codegen_func_thumb2 must reject out-of-bounds Call targets (-1 and 0x8000_0000)
        for bad_target in [-1i64, 1i64, 0x8000_0000i64] {
            let mut m = IrModule::default();
            m.func_names.push("caller".into());
            let insts = vec![
                IrInst::new(IrOp::Call, 0, 0, 0, bad_target),
                IrInst::new(IrOp::Ret, 0, 0, 0, 0),
            ];
            m.funcs.push(IrFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                reg_count: 1,
                param_count: 0,
            });
            m.insts = insts;
            assert!(
                codegen_module_cpu(&m, TargetAbi::ArmThumb2M).is_err(),
                "Thumb-2 Call target {bad_target} must be rejected when num_funcs=1"
            );
        }

        // Bug 3: Checked Thumb-2 branch encoders must reject out-of-range and odd offsets
        assert!(encode_thumb2_bcond_w_checked(0, -1_048_576).is_ok());
        assert!(encode_thumb2_bcond_w_checked(0, 1_048_574).is_ok());
        assert!(encode_thumb2_bcond_w_checked(0, 1_048_576).is_err());
        assert!(encode_thumb2_bcond_w_checked(0, -1_048_578).is_err());
        assert!(encode_thumb2_bcond_w_checked(0, 3).is_err());

        assert!(encode_thumb2_b_w_checked(-16_777_216).is_ok());
        assert!(encode_thumb2_b_w_checked(16_777_214).is_ok());
        assert!(encode_thumb2_b_w_checked(16_777_216).is_err());
        assert!(encode_thumb2_b_w_checked(-16_777_218).is_err());
        assert!(encode_thumb2_b_w_checked(3).is_err());

        assert!(encode_thumb2_bl_checked(-16_777_216).is_ok());
        assert!(encode_thumb2_bl_checked(16_777_214).is_ok());
        assert!(encode_thumb2_bl_checked(16_777_216).is_err());
        assert!(encode_thumb2_bl_checked(1).is_err());
    }
}
