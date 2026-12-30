//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner
//! for `gpucxx_kernels.fatbin` / `gpucxx_kernels.ptx`.

#[cfg(unix)]
mod unix_loader;

use core::ffi::{c_char, c_int, c_uint, c_void};
use gpucxx_ir::{CodegenFuncMeta, CodegenResult, IrFuncHeader, IrInst, IrModule, TargetAbi};
use std::ffi::CString;
use std::path::Path;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

struct CudaApi {
    #[cfg(unix)]
    _lib: unix_loader::DynLib,
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
}

#[cfg(windows)]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    let lib_name = CString::new("nvcuda.dll").unwrap();
    let h = unsafe { LoadLibraryA(lib_name.as_ptr()) };
    if h.is_null() {
        return Err("nvcuda.dll not found".into());
    }
    macro_rules! sym {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing CUDA symbol {}", $name));
            }
            unsafe { core::mem::transmute(p) }
        }};
    }
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
        cu_launch_kernel: sym!("cuLaunchKernel"),
        cu_ctx_synchronize: sym!("cuCtxSynchronize"),
    })
}

#[cfg(unix)]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    let lib = unix_loader::DynLib::open_cuda()?;
    macro_rules! sym {
        ($name:literal) => {{
            let p = unsafe { lib.symbol(concat!($name, "\0").as_bytes())? };
            unsafe { core::mem::transmute(p) }
        }};
    }
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
        cu_launch_kernel: sym!("cuLaunchKernel"),
        cu_ctx_synchronize: sym!("cuCtxSynchronize"),
        _lib: lib,
    })
}

#[cfg(not(any(windows, unix)))]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    Err("CUDA Driver API dynamic loading is supported on Windows and Unix".into())
}

pub struct GpuCompilerContext {
    api: CudaApi,
    ctx: CuContext,
    module: CuModule,
    k_dfa_block_scan: CuFunction,
    k_dfa_scan_blocks: CuFunction,
    k_dfa_apply_prefix: CuFunction,
    k_token_stats: CuFunction,
    k_ir_x86: CuFunction,
    k_ir_x86_small: CuFunction,
    pub device_name: String,
}

impl GpuCompilerContext {
    /// Initialize CUDA device 0 and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    pub fn try_new(kernel_path: &Path) -> Result<Self, String> {
        let mut kernel_bytes = std::fs::read(kernel_path)
            .map_err(|e| format!("failed to read kernel module {}: {e}", kernel_path.display()))?;
        let is_binary_module = kernel_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("fatbin") || e.eq_ignore_ascii_case("cubin"))
            .unwrap_or(false)
            || kernel_bytes.starts_with(&[0x50, 0xED, 0x55, 0xBA]) // CUDA fatbin magic (0xBA55ED50 LE)
            || kernel_bytes.starts_with(&[0x7F, b'E', b'L', b'F']); // ELF cubin
        if !is_binary_module {
            // Text PTX must be NUL-terminated for cuModuleLoadData.
            kernel_bytes.push(0);
        }

        unsafe {
            let api = load_cuda_api()?;
            let rc = (api.cu_init)(0);
            if rc != 0 {
                return Err(format!("cuInit failed (rc={rc})"));
            }
            let mut count = 0;
            let rc = (api.cu_device_get_count)(&mut count);
            if rc != 0 || count <= 0 {
                return Err(format!("no CUDA GPU available (rc={rc}, count={count})"));
            }
            let mut dev = 0;
            if (api.cu_device_get)(&mut dev, 0) != 0 {
                return Err("cuDeviceGet(0) failed".into());
            }
            let mut name_buf = [0u8; 128];
            let _ = (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

            let mut ctx = core::ptr::null_mut();
            let rc = (api.cu_ctx_create)(&mut ctx, 0, dev);
            if rc != 0 {
                return Err(format!("cuCtxCreate_v2 failed (rc={rc})"));
            }

            let mut module = core::ptr::null_mut();
            let rc =
                (api.cu_module_load_data)(&mut module, kernel_bytes.as_ptr() as *const c_void);
            if rc != 0 {
                let _ = (api.cu_ctx_destroy)(ctx);
                return Err(format!("cuModuleLoadData failed (rc={rc})"));
            }

            let get_fn = |name: &str| -> Result<CuFunction, String> {
                let c = CString::new(name).unwrap();
                let mut f = core::ptr::null_mut();
                let r = (api.cu_module_get_function)(&mut f, module, c.as_ptr());
                if r != 0 {
                    Err(format!("cuModuleGetFunction({name}) failed (rc={r})"))
                } else {
                    Ok(f)
                }
            };

            let k_ir_x86 = get_fn("k_ir_to_x86_64")?;
            let k_ir_x86_small = get_fn("k_ir_to_x86_64_small").unwrap_or(k_ir_x86);

            Ok(Self {
                k_dfa_block_scan: get_fn("k_dfa_block_scan")?,
                k_dfa_scan_blocks: get_fn("k_dfa_scan_blocks")?,
                k_dfa_apply_prefix: get_fn("k_dfa_apply_prefix")?,
                k_token_stats: get_fn("k_token_stats_gpu")?,
                k_ir_x86,
                k_ir_x86_small,
                api,
                ctx,
                module,
                device_name,
            })
        }
    }

    /// Run the 3-pass block-level shared-memory 9-state DFA monoid lexer on CUDA cores.
    pub fn dfa_lex_gpu(&self, src: &[u8]) -> Result<Vec<u8>, String> {
        let n = src.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_u32 = n as u32;
        let num_blocks = n_u32.div_ceil(1024);

        // Single contiguous device buffer: [src | states | block_totals] (16-byte aligned)
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let total_bytes = off_totals + totals_bytes;

        unsafe {
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 {
                return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}"));
            }

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;

            let res = (|| -> Result<Vec<u8>, String> {
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(src) failed rc={rc}"));
                }

                // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
                let mut n_arg = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan,
                    num_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    p_pass1.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_block_scan failed rc={rc}"));
                }

                // Pass 2: Single-block inclusive scan over block_totals
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        core::ptr::null_mut(),
                        p_pass2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                    }
                }

                // Pass 3: Apply block prefix and emit final uint8_t states
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix,
                    num_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    p_pass3.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
                }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize failed rc={rc}"));
                }

                let mut out = vec![0u8; n];
                let rc = (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_st, n);
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(states) failed rc={rc}"));
                }
                Ok(out)
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
            res
        }
    }

    /// Internal helper: runs 3-pass DFA lexing + `k_token_stats_gpu` in a single VRAM allocation
    /// (zero extra H2D). Optionally skips D2H of the `states` buffer when only stats are needed.
    fn run_dfa_and_stats_gpu(
        &self,
        src: &[u8],
        copy_states_dtoh: bool,
    ) -> Result<(Vec<u8>, [u64; 4]), String> {
        let n = src.len();
        if n == 0 {
            return Ok((Vec::new(), [0u64; 4]));
        }
        let n_u32 = n as u32;
        let num_blocks = n_u32.div_ceil(1024);

        // Single contiguous device buffer: [src | states | block_totals | stats_out] (16-byte aligned)
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_stats = (off_totals + totals_bytes + 15) & !15;
        let stats_bytes = 4 * core::mem::size_of::<u64>();
        let total_bytes = off_stats + stats_bytes;

        unsafe {
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 {
                return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}"));
            }

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_stats = d_buf + off_stats as u64;

            let res = (|| -> Result<(Vec<u8>, [u64; 4]), String> {
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(src) failed rc={rc}"));
                }

                let zero_stats = [0u64; 4];
                let rc = (self.api.cu_memcpy_htod)(
                    d_stats,
                    zero_stats.as_ptr() as *const c_void,
                    stats_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(stats_zero) failed rc={rc}"));
                }

                // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
                let mut n_arg = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan,
                    num_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    p_pass1.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_block_scan failed rc={rc}"));
                }

                // Pass 2: Single-block inclusive scan over block_totals
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        core::ptr::null_mut(),
                        p_pass2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                    }
                }

                // Pass 3: Apply block prefix and emit final uint8_t states
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix,
                    num_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    p_pass3.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
                }

                // Pass 4: Parallel GPU token & C++ keyword scanner directly on (d_src, d_st) in VRAM
                let mut n_arg4 = n_u32;
                let mut p_pass4: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg4 as *mut _ as *mut c_void,
                    &mut d_stats as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_token_stats,
                    num_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    p_pass4.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_token_stats_gpu failed rc={rc}"));
                }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize failed rc={rc}"));
                }

                let mut stats = [0u64; 4];
                let rc = (self.api.cu_memcpy_dtoh)(
                    stats.as_mut_ptr() as *mut c_void,
                    d_stats,
                    stats_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(stats) failed rc={rc}"));
                }

                let states = if copy_states_dtoh {
                    let mut out = vec![0u8; n];
                    let rc = (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_st, n);
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoH(states) failed rc={rc}"));
                    }
                    out
                } else {
                    Vec::new()
                };

                Ok((states, stats))
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
            res
        }
    }

    /// Run 3-pass DFA lexing + GPU-side parallel token/keyword stats in one VRAM pass.
    /// Returns `(states, [total_tokens, class_count, struct_count, namespace_count])`.
    pub fn corpus_lex_and_count_gpu(&self, src: &[u8]) -> Result<(Vec<u8>, [u64; 4]), String> {
        self.run_dfa_and_stats_gpu(src, true)
    }

    /// Run 3-pass DFA lexing + GPU-side parallel token/keyword stats without copying
    /// the per-byte `states` array back to host memory.
    /// Returns `[total_tokens, class_count, struct_count, namespace_count]`.
    pub fn corpus_stats_only_gpu(&self, src: &[u8]) -> Result<[u64; 4], String> {
        let (_, stats) = self.run_dfa_and_stats_gpu(src, false)?;
        Ok(stats)
    }

    /// Compile all functions in an `IrModule` in parallel on CUDA cores (1 thread per function).
    pub fn codegen_module_gpu(
        &self,
        module: &IrModule,
        abi: TargetAbi,
    ) -> Result<CodegenResult, String> {
        let nf = module.funcs.len();
        if nf == 0 {
            return Ok(CodegenResult {
                abi,
                func_names: Vec::new(),
                metas: Vec::new(),
                code: Vec::new(),
            });
        }
        let max_insts = module
            .funcs
            .iter()
            .map(|f| f.inst_count)
            .max()
            .unwrap_or(1) as usize;
        let max_reg_count = module
            .funcs
            .iter()
            .map(|f| f.reg_count)
            .max()
            .unwrap_or(0);
        let stride = ((max_insts * 36 + 128 + 15) & !15) as u32;
        let use_small_kernel = max_reg_count <= 64 && stride <= u16::MAX as u32;
        let code_bytes = nf * stride as usize;
        let funcs_bytes = nf * core::mem::size_of::<IrFuncHeader>();
        let insts_bytes = module.insts.len().max(1) * core::mem::size_of::<IrInst>();
        let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();

        // Single contiguous device buffer: [funcs | insts | code | metas] (16-byte aligned)
        let off_insts = (funcs_bytes + 15) & !15;
        let off_code = (off_insts + insts_bytes + 15) & !15;
        let off_meta = (off_code + code_bytes + 15) & !15;
        let total_bytes = off_meta + metas_bytes;

        unsafe {
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 {
                return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}"));
            }

            let mut d_funcs = d_buf;
            let mut d_insts = d_buf + off_insts as u64;
            let mut d_code = d_buf + off_code as u64;
            let mut d_meta = d_buf + off_meta as u64;

            let res = (|| -> Result<CodegenResult, String> {
                let rc = (self.api.cu_memcpy_htod)(
                    d_funcs,
                    module.funcs.as_ptr() as *const c_void,
                    funcs_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(funcs) failed rc={rc}"));
                }
                if !module.insts.is_empty() {
                    let rc = (self.api.cu_memcpy_htod)(
                        d_insts,
                        module.insts.as_ptr() as *const c_void,
                        insts_bytes,
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyHtoD(insts) failed rc={rc}"));
                    }
                }

                let mut nf_u32 = nf as u32;
                let mut abi_u32 = abi as u32;
                let mut stride_u32 = stride;
                let block_dim = 64u32;
                let blocks = nf_u32.div_ceil(block_dim);
                let kernel = if use_small_kernel {
                    self.k_ir_x86_small
                } else {
                    self.k_ir_x86
                };
                let mut params: [*mut c_void; 7] = [
                    &mut d_funcs as *mut _ as *mut c_void,
                    &mut d_insts as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut abi_u32 as *mut _ as *mut c_void,
                    &mut stride_u32 as *mut _ as *mut c_void,
                    &mut d_code as *mut _ as *mut c_void,
                    &mut d_meta as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    kernel,
                    blocks,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    core::ptr::null_mut(),
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    let kname = if use_small_kernel {
                        "k_ir_to_x86_64_small"
                    } else {
                        "k_ir_to_x86_64"
                    };
                    return Err(format!("{kname} failed rc={rc}"));
                }
                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize failed rc={rc}"));
                }

                let mut code = vec![0u8; code_bytes];
                let mut metas = vec![
                    CodegenFuncMeta {
                        code_offset: 0,
                        code_len: 0,
                        status: 0,
                        reserved: 0,
                    };
                    nf
                ];
                let rc = (self.api.cu_memcpy_dtoh)(
                    code.as_mut_ptr() as *mut c_void,
                    d_code,
                    code_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(code) failed rc={rc}"));
                }
                let rc = (self.api.cu_memcpy_dtoh)(
                    metas.as_mut_ptr() as *mut c_void,
                    d_meta,
                    metas_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(metas) failed rc={rc}"));
                }

                Ok(CodegenResult {
                    abi,
                    func_names: module.func_names.clone(),
                    metas,
                    code,
                })
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
            res
        }
    }
}

impl Drop for GpuCompilerContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cu_module_unload)(self.module);
            let _ = (self.api.cu_ctx_destroy)(self.ctx);
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use gpucxx_ir::IrOp;
    use std::path::PathBuf;

    fn try_open_ctx() -> Option<GpuCompilerContext> {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpucxx_kernels.fatbin");
        match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                None
            }
        }
    }

    fn jit_eval_i64(res: &CodegenResult, idx: usize, a0: i64, a1: i64) -> i64 {
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
            fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
        }
        let meta = res.metas[idx];
        assert_eq!(meta.status, 0, "codegen status != 0 for {}", res.func_names[idx]);
        unsafe {
            let mem = VirtualAlloc(
                core::ptr::null_mut(),
                res.code.len().max(4096),
                0x3000,
                0x40,
            );
            assert!(!mem.is_null());
            core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem, res.code.len());
            let f: extern "C" fn(i64, i64) -> i64 =
                core::mem::transmute(mem.add(meta.code_offset as usize));
            let v = f(a0, a1);
            VirtualFree(mem, 0, 0x8000);
            v
        }
    }

    #[test]
    fn gpu_dfa_lex_and_cpp_token_stats_multiblock() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        // Multi-block (> 2048 B) C++ input with comments, strings, class, struct, namespace
        let mut src = String::from(
            "// comment: class Fake {}; struct Ignored {}; namespace Nope {}\n\
             /* block comment: class A; struct B; namespace C; */\n",
        );
        let reps = 40usize;
        for i in 0..reps {
            src.push_str(&format!(
                "namespace ns_{i} {{\n\
                 struct Point_{i} {{ int64_t x; int64_t y; }};\n\
                 class Vec_{i} {{ public: const char* s = \"class struct namespace \\\"esc\\\"\"; }};\n\
                 }}\n"
            ));
        }
        let bytes = src.as_bytes();
        assert!(bytes.len() > 2048);

        let states = ctx.dfa_lex_gpu(bytes).expect("dfa_lex_gpu failed");
        let (states2, stats) = ctx
            .corpus_lex_and_count_gpu(bytes)
            .expect("corpus_lex_and_count_gpu failed");
        let stats_only = ctx
            .corpus_stats_only_gpu(bytes)
            .expect("corpus_stats_only_gpu failed");

        assert_eq!(states.len(), bytes.len());
        assert_eq!(states, states2);
        assert_eq!(stats, stats_only);
        // [total_tokens, class_count, struct_count, namespace_count]
        assert!(stats[0] > (reps as u64) * 10);
        assert_eq!(stats[1], reps as u64, "class_count mismatch");
        assert_eq!(stats[2], reps as u64, "struct_count mismatch");
        assert_eq!(stats[3], reps as u64, "namespace_count mismatch");
    }

    #[test]
    fn gpu_codegen_executes_fib_fib_rec_subword_and_f64_sse2() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        let mut m = IrModule::default();

        // 0: fib_rec(n) (tests recursive Call)
        let f_rec = vec![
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

        // 1: f64_lt(a_bits, b_bits) (tests SSE2 FCmpLt64)
        let f_lt = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::FCmpLt64, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];

        // 2: rw_subword(p8, p32) (tests Load8/Store8/Load32/Store32)
        let f_sub = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::Load8, 2, 0, 0, 0),
            IrInst::new(IrOp::Load32, 3, 1, 0, 0),
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 0xAA),
            IrInst::new(IrOp::BitXor, 5, 2, 4, 0),
            IrInst::new(IrOp::Store8, 0, 0, 5, 0),
            IrInst::new(IrOp::ConstI64, 6, 0, 0, 1),
            IrInst::new(IrOp::Add, 7, 3, 6, 0),
            IrInst::new(IrOp::Store32, 0, 1, 7, 0),
            IrInst::new(IrOp::Add, 8, 2, 3, 0),
            IrInst::new(IrOp::Ret, 0, 8, 0, 0),
        ];

        m.func_names.push("fib_rec".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f_rec.len() as u32,
            reg_count: 9,
            param_count: 1,
        });
        let off1 = f_rec.len() as u32;
        m.func_names.push("f64_lt".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: f_lt.len() as u32,
            reg_count: 3,
            param_count: 2,
        });
        let off2 = off1 + f_lt.len() as u32;
        m.func_names.push("rw_subword".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off2,
            inst_count: f_sub.len() as u32,
            reg_count: 9,
            param_count: 2,
        });
        m.insts.extend(f_rec);
        m.insts.extend(f_lt);
        m.insts.extend(f_sub);

        let res = ctx
            .codegen_module_gpu(&m, TargetAbi::Win64)
            .expect("codegen_module_gpu failed");

        assert_eq!(jit_eval_i64(&res, 0, 15, 0), 610);
        assert_eq!(
            jit_eval_i64(&res, 1, 1.5f64.to_bits() as i64, 2.5f64.to_bits() as i64),
            1
        );
        assert_eq!(
            jit_eval_i64(&res, 1, f64::NAN.to_bits() as i64, 1.0f64.to_bits() as i64),
            0
        );

        let mut bytes: [u8; 4] = [0xFF, 0x11, 0x22, 0x33];
        let mut words: [u32; 2] = [0xDEAD_BEEF, 0xCAFE_BABE];
        let ret = jit_eval_i64(
            &res,
            2,
            bytes.as_mut_ptr() as i64,
            words.as_mut_ptr() as i64,
        );
        assert_eq!(ret, 0xFFi64 + 0xDEAD_BEEFi64);
        assert_eq!(bytes, [0x55, 0x11, 0x22, 0x33]);
        assert_eq!(words, [0xDEAD_BEF0, 0xCAFE_BABE]);

        // Also exercise the 256-vreg fallback kernel (`k_ir_to_x86_64`) with reg_count > 64
        let mut m_large = IrModule::default();
        let mut large_insts = vec![IrInst::new(IrOp::Param, 0, 0, 0, 0)];
        for r in 1u16..80u16 {
            large_insts.push(IrInst::new(IrOp::ConstI64, r, 0, 0, 1));
            large_insts.push(IrInst::new(IrOp::Add, 0, 0, r, 0));
        }
        large_insts.push(IrInst::new(IrOp::Ret, 0, 0, 0, 0));
        m_large.func_names.push("add79".into());
        m_large.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: large_insts.len() as u32,
            reg_count: 80,
            param_count: 1,
        });
        m_large.insts = large_insts;

        let res_large = ctx
            .codegen_module_gpu(&m_large, TargetAbi::Win64)
            .expect("codegen_module_gpu (256-vreg fallback) failed");
        assert_eq!(jit_eval_i64(&res_large, 0, 21, 0), 100);
    }
}
