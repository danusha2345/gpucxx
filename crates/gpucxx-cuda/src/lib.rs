//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner
//! for `gpucxx_kernels.fatbin` / `gpucxx_kernels.ptx`.

#[cfg(unix)]
mod unix_loader;

use core::ffi::{c_char, c_int, c_uint, c_void};
use gpucxx_ir::{
    CodeReloc, CodegenFuncMeta, CodegenResult, IrFuncHeader, IrInst, IrModule, IrOp, TargetAbi,
};
use std::cell::RefCell;
use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;

/// Serializes dynamic library lookup (`dlopen`/`dlsym`/`LoadLibraryA`) and first-time
/// `cuInit(0)` so multiple worker threads can initialize distinct CUDA devices concurrently
/// without racing on `dlerror()` or driver startup.
static CUDA_INIT_LOCK: Mutex<()> = Mutex::new(());

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuDevicePtr = u64;

const CU_STREAM_NON_BLOCKING: c_uint = 1;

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
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    // Optional Wave 7 pinned host staging & non-blocking async stream symbols
    cu_mem_host_alloc: Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult>,
    cu_mem_free_host: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
    cu_stream_create: Option<unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult>,
    cu_stream_destroy: Option<unsafe extern "C" fn(CuStream) -> CuResult>,
    cu_stream_synchronize: Option<unsafe extern "C" fn(CuStream) -> CuResult>,
    cu_memcpy_htod_async:
        Option<unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult>,
    cu_memcpy_dtoh_async:
        Option<unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult>,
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
    macro_rules! opt_sym {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { core::mem::transmute(p) })
            }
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
        cu_mem_host_alloc: opt_sym!("cuMemHostAlloc"),
        cu_mem_free_host: opt_sym!("cuMemFreeHost"),
        cu_stream_create: opt_sym!("cuStreamCreate"),
        cu_stream_destroy: opt_sym!("cuStreamDestroy_v2"),
        cu_stream_synchronize: opt_sym!("cuStreamSynchronize"),
        cu_memcpy_htod_async: opt_sym!("cuMemcpyHtoDAsync_v2"),
        cu_memcpy_dtoh_async: opt_sym!("cuMemcpyDtoHAsync_v2"),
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
    macro_rules! opt_sym {
        ($name:literal) => {{
            match unsafe { lib.symbol(concat!($name, "\0").as_bytes()) } {
                Ok(p) => Some(unsafe { core::mem::transmute(p) }),
                Err(_) => None,
            }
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
        cu_mem_host_alloc: opt_sym!("cuMemHostAlloc"),
        cu_mem_free_host: opt_sym!("cuMemFreeHost"),
        cu_stream_create: opt_sym!("cuStreamCreate"),
        cu_stream_destroy: opt_sym!("cuStreamDestroy_v2"),
        cu_stream_synchronize: opt_sym!("cuStreamSynchronize"),
        cu_memcpy_htod_async: opt_sym!("cuMemcpyHtoDAsync_v2"),
        cu_memcpy_dtoh_async: opt_sym!("cuMemcpyDtoHAsync_v2"),
        _lib: lib,
    })
}

#[cfg(not(any(windows, unix)))]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    Err("CUDA Driver API dynamic loading is supported on Windows and Unix".into())
}

/// Reusable grow-only VRAM allocation owned by `GpuCompilerContext` and freed on `Drop`.
struct ReusableDevBuf {
    ptr: CuDevicePtr,
    cap: usize,
}

impl ReusableDevBuf {
    const fn new() -> Self {
        Self { ptr: 0, cap: 0 }
    }

    unsafe fn ensure(&mut self, api: &CudaApi, needed: usize) -> Result<CuDevicePtr, String> {
        if needed == 0 {
            return Ok(self.ptr);
        }
        if self.ptr != 0 && self.cap >= needed {
            return Ok(self.ptr);
        }
        if self.ptr != 0 {
            let old = self.ptr;
            self.ptr = 0;
            self.cap = 0;
            let _ = unsafe { (api.cu_mem_free)(old) };
        }
        let new_cap = ((needed + 4095) & !4095).max(64 * 1024);
        let mut d_buf: CuDevicePtr = 0;
        let rc = unsafe { (api.cu_mem_alloc)(&mut d_buf, new_cap) };
        if rc != 0 {
            return Err(format!("cuMemAlloc({new_cap}) failed rc={rc}"));
        }
        self.ptr = d_buf;
        self.cap = new_cap;
        Ok(d_buf)
    }

    unsafe fn free(&mut self, api: &CudaApi) {
        if self.ptr != 0 {
            let old = self.ptr;
            self.ptr = 0;
            self.cap = 0;
            let _ = unsafe { (api.cu_mem_free)(old) };
        }
    }
}

/// Reusable grow-only page-locked (pinned) host staging buffer for async PCIe DMA transfers.
struct PinnedHostBuf {
    ptr: *mut u8,
    cap: usize,
}

impl PinnedHostBuf {
    const fn new() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            cap: 0,
        }
    }

    unsafe fn ensure(&mut self, api: &CudaApi, needed: usize) -> Option<*mut u8> {
        let (Some(alloc_fn), Some(free_fn)) = (api.cu_mem_host_alloc, api.cu_mem_free_host) else {
            return None;
        };
        if needed == 0 {
            return None;
        }
        if !self.ptr.is_null() && self.cap >= needed {
            return Some(self.ptr);
        }
        if !self.ptr.is_null() {
            let old = self.ptr as *mut c_void;
            self.ptr = core::ptr::null_mut();
            self.cap = 0;
            let _ = unsafe { free_fn(old) };
        }
        let new_cap = ((needed + 4095) & !4095).max(64 * 1024);
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { alloc_fn(&mut raw, new_cap, 0) };
        if rc != 0 || raw.is_null() {
            return None;
        }
        self.ptr = raw as *mut u8;
        self.cap = new_cap;
        Some(self.ptr)
    }

    unsafe fn free(&mut self, api: &CudaApi) {
        if !self.ptr.is_null() {
            let old = self.ptr as *mut c_void;
            self.ptr = core::ptr::null_mut();
            self.cap = 0;
            if let Some(free_fn) = api.cu_mem_free_host {
                let _ = unsafe { free_fn(old) };
            }
        }
    }
}

struct GpuBufPool {
    dev_primary: ReusableDevBuf,
    dev_secondary: ReusableDevBuf,
    host_in: PinnedHostBuf,
    host_out: PinnedHostBuf,
}

impl GpuBufPool {
    const fn new() -> Self {
        Self {
            dev_primary: ReusableDevBuf::new(),
            dev_secondary: ReusableDevBuf::new(),
            host_in: PinnedHostBuf::new(),
            host_out: PinnedHostBuf::new(),
        }
    }
}

pub struct GpuCompilerContext {
    api: CudaApi,
    ctx: CuContext,
    module: CuModule,
    stream: CuStream,
    pool: RefCell<GpuBufPool>,
    k_dfa_block_scan: CuFunction,
    k_dfa_scan_blocks: CuFunction,
    k_dfa_apply_prefix: CuFunction,
    k_token_stats: CuFunction,
    k_brace_block_scan: Option<CuFunction>,
    k_brace_scan_blocks: Option<CuFunction>,
    k_cxx_span_count_blocks: Option<CuFunction>,
    k_u32_scan_blocks: Option<CuFunction>,
    k_find_cxx_spans_ordered: Option<CuFunction>,
    k_parse_cxx_gpu: Option<CuFunction>,
    k_optimize_ir_gpu: Option<CuFunction>,
    k_compact_code_block_sums: Option<CuFunction>,
    k_compact_code_scan_blocks: Option<CuFunction>,
    k_compact_code_copy: Option<CuFunction>,
    k_ir_x86: CuFunction,
    k_ir_x86_small: CuFunction,
    k_ir_thumb2: Option<CuFunction>,
    pub device_index: i32,
    pub device_name: String,
}

impl GpuCompilerContext {
    /// Return the number of available CUDA devices, or `0` if the NVIDIA driver
    /// is unavailable or `cuInit` fails.
    pub fn device_count() -> usize {
        let _guard = CUDA_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(api) = load_cuda_api() else {
                return 0;
            };
            if (api.cu_init)(0) != 0 {
                return 0;
            }
            let mut count: c_int = 0;
            if (api.cu_device_get_count)(&mut count) != 0 || count <= 0 {
                return 0;
            }
            count as usize
        }
    }

    /// Return the names of all detected CUDA devices in device-index order
    /// (`0..device_count()`), or an empty vector if CUDA is unavailable.
    pub fn device_names() -> Vec<String> {
        let _guard = CUDA_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(api) = load_cuda_api() else {
                return Vec::new();
            };
            if (api.cu_init)(0) != 0 {
                return Vec::new();
            }
            let mut count: c_int = 0;
            if (api.cu_device_get_count)(&mut count) != 0 || count <= 0 {
                return Vec::new();
            }
            let mut names = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let mut dev: CuDevice = 0;
                if (api.cu_device_get)(&mut dev, idx) != 0 {
                    names.push(format!("CUDA Device {idx}"));
                    continue;
                }
                let mut name_buf = [0u8; 128];
                let rc = (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
                if rc != 0 {
                    names.push(format!("CUDA Device {idx}"));
                } else {
                    let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
                    names.push(String::from_utf8_lossy(&name_buf[..nul]).into_owned());
                }
            }
            names
        }
    }

    /// Initialize CUDA device 0 and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    pub fn try_new(kernel_path: &Path) -> Result<Self, String> {
        Self::try_new_on_device(kernel_path, 0)
    }

    /// Initialize the specified CUDA device (`device_idx` in `0..device_count()`) on
    /// the calling OS thread and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    ///
    /// Safe to invoke concurrently from multiple OS threads targeting distinct devices;
    /// each returned context owns its `CUcontext` on the calling thread until `Drop`.
    pub fn try_new_on_device(kernel_path: &Path, device_idx: i32) -> Result<Self, String> {
        if device_idx < 0 {
            return Err(format!("invalid negative CUDA device index {device_idx}"));
        }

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
            let api = {
                let _guard = CUDA_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let api = load_cuda_api()?;
                let rc = (api.cu_init)(0);
                if rc != 0 {
                    return Err(format!("cuInit failed (rc={rc})"));
                }
                api
            };

            let mut count = 0;
            let rc = (api.cu_device_get_count)(&mut count);
            if rc != 0 || count <= 0 {
                return Err(format!("no CUDA GPU available (rc={rc}, count={count})"));
            }
            if device_idx >= count {
                return Err(format!(
                    "CUDA device index {device_idx} out of range (detected {count} device(s))"
                ));
            }
            let mut dev = 0;
            if (api.cu_device_get)(&mut dev, device_idx) != 0 {
                return Err(format!("cuDeviceGet({device_idx}) failed"));
            }
            let mut name_buf = [0u8; 128];
            let _ = (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

            let mut ctx = core::ptr::null_mut();
            let rc = (api.cu_ctx_create)(&mut ctx, 0, dev);
            if rc != 0 {
                return Err(format!("cuCtxCreate_v2(dev={device_idx}) failed (rc={rc})"));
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
            let k_dfa_block_scan = get_fn("k_dfa_block_scan")?;
            let k_dfa_scan_blocks = get_fn("k_dfa_scan_blocks")?;
            let k_dfa_apply_prefix = get_fn("k_dfa_apply_prefix")?;
            let k_token_stats = get_fn("k_token_stats_gpu")?;

            let mut stream: CuStream = core::ptr::null_mut();
            if let (Some(create_fn), Some(_), Some(_)) = (
                api.cu_stream_create,
                api.cu_stream_destroy,
                api.cu_stream_synchronize,
            ) {
                let mut s: CuStream = core::ptr::null_mut();
                if (create_fn)(&mut s, CU_STREAM_NON_BLOCKING) == 0 && !s.is_null() {
                    stream = s;
                }
            }

            Ok(Self {
                k_dfa_block_scan,
                k_dfa_scan_blocks,
                k_dfa_apply_prefix,
                k_token_stats,
                k_brace_block_scan: get_fn("k_brace_block_scan").ok(),
                k_brace_scan_blocks: get_fn("k_brace_scan_blocks").ok(),
                k_cxx_span_count_blocks: get_fn("k_cxx_span_count_blocks").ok(),
                k_u32_scan_blocks: get_fn("k_u32_scan_blocks").ok(),
                k_find_cxx_spans_ordered: get_fn("k_find_cxx_spans_ordered").ok(),
                k_parse_cxx_gpu: get_fn("k_parse_cxx_gpu").ok(),
                k_optimize_ir_gpu: get_fn("k_optimize_ir_gpu").ok(),
                k_compact_code_block_sums: get_fn("k_compact_code_block_sums").ok(),
                k_compact_code_scan_blocks: get_fn("k_compact_code_scan_blocks").ok(),
                k_compact_code_copy: get_fn("k_compact_code_copy").ok(),
                k_ir_x86,
                k_ir_x86_small,
                k_ir_thumb2: get_fn("k_ir_to_thumb2").ok(),
                api,
                ctx,
                module,
                stream,
                pool: RefCell::new(GpuBufPool::new()),
                device_index: device_idx,
                device_name,
            })
        }
    }

    #[inline]
    unsafe fn sync_stream(&self, label: &str) -> Result<(), String> {
        if !self.stream.is_null() {
            if let Some(sync_fn) = self.api.cu_stream_synchronize {
                let rc = unsafe { sync_fn(self.stream) };
                if rc != 0 {
                    return Err(format!("cuStreamSynchronize({label}) failed rc={rc}"));
                }
                return Ok(());
            }
        }
        let rc = unsafe { (self.api.cu_ctx_synchronize)() };
        if rc != 0 {
            return Err(format!("cuCtxSynchronize({label}) failed rc={rc}"));
        }
        Ok(())
    }

    #[inline]
    unsafe fn htod_staged_or_sync(
        &self,
        dst: CuDevicePtr,
        src_ptr: *const c_void,
        bytes: usize,
        staging_ptr: Option<*mut u8>,
        label: &str,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if !self.stream.is_null() {
            if let Some(htod_async) = self.api.cu_memcpy_htod_async {
                if let Some(pinned) = staging_ptr {
                    unsafe {
                        core::ptr::copy_nonoverlapping(src_ptr as *const u8, pinned, bytes);
                    }
                    let rc = unsafe { htod_async(dst, pinned as *const c_void, bytes, self.stream) };
                    if rc != 0 {
                        return Err(format!("cuMemcpyHtoDAsync({label}) failed rc={rc}"));
                    }
                    return Ok(());
                }
            }
        }
        let rc = unsafe { (self.api.cu_memcpy_htod)(dst, src_ptr, bytes) };
        if rc != 0 {
            return Err(format!("cuMemcpyHtoD({label}) failed rc={rc}"));
        }
        Ok(())
    }

    #[inline]
    unsafe fn dtoh_staged_or_sync(
        &self,
        fallback_dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
        staging_ptr: Option<*mut u8>,
        label: &str,
    ) -> Result<bool, String> {
        if bytes == 0 {
            return Ok(false);
        }
        if !self.stream.is_null() {
            if let Some(dtoh_async) = self.api.cu_memcpy_dtoh_async {
                if let Some(pinned) = staging_ptr {
                    let rc = unsafe { dtoh_async(pinned as *mut c_void, src, bytes, self.stream) };
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoHAsync({label}) failed rc={rc}"));
                    }
                    return Ok(true);
                }
            }
        }
        if !self.stream.is_null() {
            unsafe { self.sync_stream(label)? };
        }
        let rc = unsafe { (self.api.cu_memcpy_dtoh)(fallback_dst, src, bytes) };
        if rc != 0 {
            return Err(format!("cuMemcpyDtoH({label}) failed rc={rc}"));
        }
        Ok(false)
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

        let mut pool_guard = self.pool.borrow_mut();
        let pool = &mut *pool_guard;

        unsafe {
            let d_buf = pool.dev_primary.ensure(&self.api, total_bytes)?;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;

            let stage_in = pool.host_in.ensure(&self.api, n);
            self.htod_staged_or_sync(d_src, src.as_ptr() as *const c_void, n, stage_in, "src")?;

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
                self.stream,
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
                    self.stream,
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
                self.stream,
                p_pass3.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
            }

            let mut out = vec![0u8; n];
            let stage_out = pool.host_out.ensure(&self.api, n);
            let async_d2h = self.dtoh_staged_or_sync(
                out.as_mut_ptr() as *mut c_void,
                d_st,
                n,
                stage_out,
                "states",
            )?;
            if async_d2h {
                self.sync_stream("dfa_lex")?;
                core::ptr::copy_nonoverlapping(stage_out.unwrap(), out.as_mut_ptr(), n);
            }
            Ok(out)
        }
    }

    /// Internal helper: runs 3-pass DFA lexing + `k_token_stats_gpu` in a single pooled VRAM
    /// buffer with pinned staging & async stream transfers. Optionally skips D2H of the
    /// `states` buffer when only stats are needed.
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

        let mut pool_guard = self.pool.borrow_mut();
        let pool = &mut *pool_guard;

        unsafe {
            let d_buf = pool.dev_primary.ensure(&self.api, total_bytes)?;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_stats = d_buf + off_stats as u64;

            let zero_stats = [0u64; 4];
            let stage_in_off_zero = (n + 15) & !15;
            let stage_in_base = pool.host_in.ensure(&self.api, stage_in_off_zero + stats_bytes);
            self.htod_staged_or_sync(
                d_src,
                src.as_ptr() as *const c_void,
                n,
                stage_in_base,
                "src",
            )?;
            self.htod_staged_or_sync(
                d_stats,
                zero_stats.as_ptr() as *const c_void,
                stats_bytes,
                stage_in_base.map(|p| p.add(stage_in_off_zero)),
                "stats_zero",
            )?;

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
                self.stream,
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
                    self.stream,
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
                self.stream,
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
                self.stream,
                p_pass4.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_token_stats_gpu failed rc={rc}"));
            }

            let mut stats = [0u64; 4];
            let mut states = if copy_states_dtoh {
                vec![0u8; n]
            } else {
                Vec::new()
            };

            let stage_out_off_st = (stats_bytes + 15) & !15;
            let stage_out_needed = if copy_states_dtoh {
                stage_out_off_st + n
            } else {
                stats_bytes
            };
            let stage_out_base = pool.host_out.ensure(&self.api, stage_out_needed);

            let stats_async = self.dtoh_staged_or_sync(
                stats.as_mut_ptr() as *mut c_void,
                d_stats,
                stats_bytes,
                stage_out_base,
                "stats",
            )?;
            let states_async = if copy_states_dtoh {
                self.dtoh_staged_or_sync(
                    states.as_mut_ptr() as *mut c_void,
                    d_st,
                    n,
                    stage_out_base.map(|p| p.add(stage_out_off_st)),
                    "states",
                )?
            } else {
                false
            };

            if stats_async || states_async {
                self.sync_stream("dfa_stats")?;
                let base = stage_out_base.unwrap();
                if stats_async {
                    core::ptr::copy_nonoverlapping(
                        base,
                        stats.as_mut_ptr() as *mut u8,
                        stats_bytes,
                    );
                }
                if states_async {
                    core::ptr::copy_nonoverlapping(
                        base.add(stage_out_off_st),
                        states.as_mut_ptr(),
                        n,
                    );
                }
            }

            Ok((states, stats))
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
    ///
    /// When `module.funcs.len() >= 16` with heterogeneous function sizes, applies Longest-
    /// Processing-Time-First (LPT) scheduling so heavy functions launch on SMs first, remapping
    /// intra-module `IrOp::Call` targets and un-permuting `CodegenFuncMeta` back to the
    /// original function index order (100% bit-exact with `--backend verify`).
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
                func_linkages: Vec::new(),
                metas: Vec::new(),
                code: Vec::new(),
                extern_symbols: module.extern_symbols.clone(),
                data_symbols: module.data_symbols.clone(),
                relocs: Vec::new(),
            });
        }

        let mut min_insts = u32::MAX;
        let mut max_insts_u32 = 0u32;
        let mut max_reg_count = 0u32;
        for f in &module.funcs {
            min_insts = min_insts.min(f.inst_count);
            max_insts_u32 = max_insts_u32.max(f.inst_count);
            max_reg_count = max_reg_count.max(f.reg_count);
        }
        let max_insts = max_insts_u32.max(1) as usize;
        let is_thumb2 = abi == TargetAbi::ArmThumb2M;
        let per_inst_bytes = if is_thumb2 { 64 } else { 48 };
        let stride = ((max_insts * per_inst_bytes + 128 + 15) & !15) as u32;
        let mut use_small_kernel = !is_thumb2 && max_reg_count <= 64 && stride <= u16::MAX as u32;

        // LPT (Longest-Processing-Time-First) scheduling for >= 16 heterogeneous functions
        let (lpt_perm, sorted_funcs_opt, remapped_insts_opt) = if nf >= 16 && min_insts < max_insts_u32 {
            let mut perm: Vec<usize> = (0..nf).collect();
            perm.sort_unstable_by(|&a, &b| {
                module.funcs[b]
                    .inst_count
                    .cmp(&module.funcs[a].inst_count)
                    .then_with(|| a.cmp(&b))
            });
            let mut inv_perm = vec![0usize; nf];
            for (new_i, &old_i) in perm.iter().enumerate() {
                inv_perm[old_i] = new_i;
            }
            let sorted_funcs: Vec<IrFuncHeader> =
                perm.iter().map(|&old_i| module.funcs[old_i]).collect();
            let has_intra_call = !is_thumb2
                && module.insts.iter().any(|inst| inst.op == IrOp::Call as u16);
            let remapped_insts = if has_intra_call {
                let mut cloned = module.insts.clone();
                for inst in &mut cloned {
                    if inst.op == IrOp::Call as u16 && inst.imm >= 0 && (inst.imm as usize) < nf {
                        inst.imm = inv_perm[inst.imm as usize] as i64;
                    }
                }
                Some(cloned)
            } else {
                None
            };
            (Some(perm), Some(sorted_funcs), remapped_insts)
        } else {
            (None, None, None)
        };

        let dispatch_funcs: &[IrFuncHeader] = sorted_funcs_opt
            .as_deref()
            .unwrap_or(module.funcs.as_slice());
        let dispatch_insts: &[IrInst] = remapped_insts_opt
            .as_deref()
            .unwrap_or(module.insts.as_slice());

        let mut fn_reloc_offsets = Vec::with_capacity(nf);
        let mut total_relocs: usize = 0;
        for f in dispatch_funcs {
            fn_reloc_offsets.push(total_relocs as u32);
            let start = f.inst_offset as usize;
            let end = start
                .saturating_add(f.inst_count as usize)
                .min(dispatch_insts.len());
            let mut branches = 0usize;
            for inst in &dispatch_insts[start..end] {
                if inst.op == IrOp::CallExtern as u16
                    || inst.op == IrOp::GlobalAddr as u16
                    || (is_thumb2 && inst.op == IrOp::Call as u16)
                {
                    total_relocs += 1;
                }
                if use_small_kernel {
                    if inst.op == IrOp::Label as u16 {
                        if inst.imm < 0 || inst.imm >= 64 {
                            use_small_kernel = false;
                        }
                    } else if inst.op == IrOp::Jmp as u16 || inst.op == IrOp::BrIfZero as u16 {
                        branches += 1;
                        if inst.imm < 0 || inst.imm >= 64 || branches > 128 {
                            use_small_kernel = false;
                        }
                    }
                }
            }
        }
        let code_bytes = nf * stride as usize;
        let funcs_bytes = nf * core::mem::size_of::<IrFuncHeader>();
        let insts_bytes = dispatch_insts.len().max(1) * core::mem::size_of::<IrInst>();
        let insts_copy_bytes = dispatch_insts.len() * core::mem::size_of::<IrInst>();
        let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();
        let reloc_offsets_bytes = if total_relocs > 0 {
            nf * core::mem::size_of::<u32>()
        } else {
            0
        };
        let relocs_bytes = total_relocs * core::mem::size_of::<CodeReloc>();

        // Single contiguous device buffer:
        // [funcs | insts | code | metas | opt_fn_reloc_offsets | opt_relocs] (16-byte aligned)
        let off_insts = (funcs_bytes + 15) & !15;
        let off_code = (off_insts + insts_bytes + 15) & !15;
        let off_meta = (off_code + code_bytes + 15) & !15;
        let off_reloc_offsets = (off_meta + metas_bytes + 15) & !15;
        let off_relocs = (off_reloc_offsets + reloc_offsets_bytes + 15) & !15;
        let total_bytes = off_relocs + relocs_bytes;

        let mut pool_guard = self.pool.borrow_mut();
        let pool = &mut *pool_guard;

        unsafe {
            let d_buf = pool.dev_primary.ensure(&self.api, total_bytes)?;

            let mut d_funcs = d_buf;
            let mut d_insts = d_buf + off_insts as u64;
            let mut d_code = d_buf + off_code as u64;
            let mut d_meta = d_buf + off_meta as u64;
            let mut d_reloc_offsets: CuDevicePtr = if total_relocs > 0 {
                d_buf + off_reloc_offsets as u64
            } else {
                0
            };
            let mut d_relocs: CuDevicePtr = if total_relocs > 0 {
                d_buf + off_relocs as u64
            } else {
                0
            };

            // Stage H2D inputs at disjoint offsets in pinned host_in
            let h2d_off_insts = (funcs_bytes + 15) & !15;
            let h2d_off_ro = (h2d_off_insts + insts_copy_bytes + 15) & !15;
            let h2d_total = h2d_off_ro + reloc_offsets_bytes;
            let stage_in_base = pool.host_in.ensure(&self.api, h2d_total);

            self.htod_staged_or_sync(
                d_funcs,
                dispatch_funcs.as_ptr() as *const c_void,
                funcs_bytes,
                stage_in_base,
                "funcs",
            )?;
            if !dispatch_insts.is_empty() {
                self.htod_staged_or_sync(
                    d_insts,
                    dispatch_insts.as_ptr() as *const c_void,
                    insts_copy_bytes,
                    stage_in_base.map(|p| p.add(h2d_off_insts)),
                    "insts",
                )?;
            }
            if total_relocs > 0 {
                self.htod_staged_or_sync(
                    d_reloc_offsets,
                    fn_reloc_offsets.as_ptr() as *const c_void,
                    reloc_offsets_bytes,
                    stage_in_base.map(|p| p.add(h2d_off_ro)),
                    "fn_reloc_offsets",
                )?;
            }

            let mut nf_u32 = nf as u32;
            let mut abi_u32 = abi as u32;
            let mut stride_u32 = stride;
            let block_dim = 64u32;
            let blocks = nf_u32.div_ceil(block_dim);
            let kernel = if is_thumb2 {
                self.k_ir_thumb2.ok_or_else(|| {
                    "kernel k_ir_to_thumb2 not found in loaded CUDA module".to_string()
                })?
            } else if use_small_kernel {
                self.k_ir_x86_small
            } else {
                self.k_ir_x86
            };
            let mut params: [*mut c_void; 9] = [
                &mut d_funcs as *mut _ as *mut c_void,
                &mut d_insts as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut abi_u32 as *mut _ as *mut c_void,
                &mut stride_u32 as *mut _ as *mut c_void,
                &mut d_code as *mut _ as *mut c_void,
                &mut d_meta as *mut _ as *mut c_void,
                &mut d_reloc_offsets as *mut _ as *mut c_void,
                &mut d_relocs as *mut _ as *mut c_void,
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
                self.stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                let kname = if is_thumb2 {
                    "k_ir_to_thumb2"
                } else if use_small_kernel {
                    "k_ir_to_x86_64_small"
                } else {
                    "k_ir_to_x86_64"
                };
                return Err(format!("{kname} failed rc={rc}"));
            }

            let mut code = vec![0u8; code_bytes];
            let mut raw_metas = vec![
                CodegenFuncMeta {
                    code_offset: 0,
                    code_len: 0,
                    status: 0,
                    reserved: 0,
                };
                nf
            ];
            let mut relocs = if total_relocs > 0 {
                vec![
                    CodeReloc {
                        code_offset: 0,
                        symbol_idx: 0,
                        kind: 0,
                    };
                    total_relocs
                ]
            } else {
                Vec::new()
            };

            let d2h_off_meta = (code_bytes + 15) & !15;
            let d2h_off_relocs = (d2h_off_meta + metas_bytes + 15) & !15;
            let d2h_total = d2h_off_relocs + relocs_bytes;
            let stage_out_base = pool.host_out.ensure(&self.api, d2h_total);

            let code_async = self.dtoh_staged_or_sync(
                code.as_mut_ptr() as *mut c_void,
                d_code,
                code_bytes,
                stage_out_base,
                "code",
            )?;
            let meta_async = self.dtoh_staged_or_sync(
                raw_metas.as_mut_ptr() as *mut c_void,
                d_meta,
                metas_bytes,
                stage_out_base.map(|p| p.add(d2h_off_meta)),
                "metas",
            )?;
            let reloc_async = if total_relocs > 0 {
                self.dtoh_staged_or_sync(
                    relocs.as_mut_ptr() as *mut c_void,
                    d_relocs,
                    relocs_bytes,
                    stage_out_base.map(|p| p.add(d2h_off_relocs)),
                    "relocs",
                )?
            } else {
                false
            };

            if code_async || meta_async || reloc_async {
                self.sync_stream("codegen")?;
                let base = stage_out_base.unwrap();
                if code_async {
                    core::ptr::copy_nonoverlapping(base, code.as_mut_ptr(), code_bytes);
                }
                if meta_async {
                    core::ptr::copy_nonoverlapping(
                        base.add(d2h_off_meta),
                        raw_metas.as_mut_ptr() as *mut u8,
                        metas_bytes,
                    );
                }
                if reloc_async {
                    core::ptr::copy_nonoverlapping(
                        base.add(d2h_off_relocs),
                        relocs.as_mut_ptr() as *mut u8,
                        relocs_bytes,
                    );
                }
            }

            let metas = if let Some(perm) = lpt_perm {
                let mut orig = vec![
                    CodegenFuncMeta {
                        code_offset: 0,
                        code_len: 0,
                        status: 0,
                        reserved: 0,
                    };
                    nf
                ];
                for (new_i, &old_i) in perm.iter().enumerate() {
                    orig[old_i] = raw_metas[new_i];
                }
                orig
            } else {
                raw_metas
            };

            Ok(CodegenResult {
                abi,
                func_names: module.func_names.clone(),
                func_linkages: module.func_linkages.clone(),
                metas,
                code,
                extern_symbols: module.extern_symbols.clone(),
                data_symbols: module.data_symbols.clone(),
                relocs,
            })
        }
    }

    /// Run 3-pass DFA lexing + deterministic block-prefix-sum brace-depth & top-level C++
    /// function span discovery entirely in VRAM (zero per-byte `states` D2H copy, zero
    /// `atomicAdd`, zero CPU sort). Returns sorted `(fn_start, fn_end)` byte offsets
    /// (inclusive of closing `}`).
    pub fn find_cxx_spans_gpu(&self, src: &[u8]) -> Result<Vec<(u32, u32)>, String> {
        let n = src.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let k_brace_block_scan = self
            .k_brace_block_scan
            .ok_or_else(|| "kernel k_brace_block_scan not found in loaded module".to_string())?;
        let k_brace_scan_blocks = self
            .k_brace_scan_blocks
            .ok_or_else(|| "kernel k_brace_scan_blocks not found in loaded module".to_string())?;
        let k_cxx_span_count_blocks = self.k_cxx_span_count_blocks.ok_or_else(|| {
            "kernel k_cxx_span_count_blocks not found in loaded module".to_string()
        })?;
        let k_u32_scan_blocks = self
            .k_u32_scan_blocks
            .ok_or_else(|| "kernel k_u32_scan_blocks not found in loaded module".to_string())?;
        let k_find_cxx_spans_ordered = self.k_find_cxx_spans_ordered.ok_or_else(|| {
            "kernel k_find_cxx_spans_ordered not found in loaded module".to_string()
        })?;

        let n_u32 = n as u32;
        let num_blocks = n_u32.div_ceil(1024);
        let max_fns = ((n / 8) + 64).min(n.max(64)) as u32;

        // Single contiguous device buffer (16-byte aligned):
        // [src | states | dfa_totals | brace_deltas | blk_starts | blk_ends | counts(2*u32) | fn_starts | fn_ends]
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_bdeltas = (off_totals + totals_bytes + 15) & !15;
        let bdeltas_bytes = (num_blocks as usize) * core::mem::size_of::<i32>();
        let blk_cnt_bytes = (num_blocks as usize) * core::mem::size_of::<u32>();
        let off_blk_starts = (off_bdeltas + bdeltas_bytes + 15) & !15;
        let off_blk_ends = (off_blk_starts + blk_cnt_bytes + 15) & !15;
        let off_counts = (off_blk_ends + blk_cnt_bytes + 15) & !15;
        let counts_bytes = 2 * core::mem::size_of::<u32>();
        let off_starts = (off_counts + counts_bytes + 15) & !15;
        let spans_bytes = (max_fns as usize) * core::mem::size_of::<u32>();
        let off_ends = (off_starts + spans_bytes + 15) & !15;
        let total_bytes = off_ends + spans_bytes;

        let mut pool_guard = self.pool.borrow_mut();
        let pool = &mut *pool_guard;

        unsafe {
            let d_buf = pool.dev_primary.ensure(&self.api, total_bytes)?;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_bdeltas = d_buf + off_bdeltas as u64;
            let mut d_blk_starts = d_buf + off_blk_starts as u64;
            let mut d_blk_ends = d_buf + off_blk_ends as u64;
            let mut d_counts = d_buf + off_counts as u64;
            let mut d_starts = d_buf + off_starts as u64;
            let mut d_ends = d_buf + off_ends as u64;

            let stage_in = pool.host_in.ensure(&self.api, n);
            self.htod_staged_or_sync(d_src, src.as_ptr() as *const c_void, n, stage_in, "src")?;

            // Pass 1: DFA block scan
            let mut n_arg1 = n_u32;
            let mut p_pass1: [*mut c_void; 3] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut n_arg1 as *mut _ as *mut c_void,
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
                self.stream,
                p_pass1.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_dfa_block_scan failed rc={rc}"));
            }

            // Pass 2: DFA block prefix scan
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
                    self.stream,
                    p_pass2.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                }
            }

            // Pass 3: DFA apply prefix -> d_st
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
                self.stream,
                p_pass3.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
            }

            // Pass 4: Brace block net delta scan
            let mut n_arg4 = n_u32;
            let mut p_pass4: [*mut c_void; 4] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg4 as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_brace_block_scan,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass4.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_brace_block_scan failed rc={rc}"));
            }

            // Pass 5: Brace block prefix sum
            if num_blocks > 1 {
                let mut nb_arg5 = num_blocks;
                let mut p_pass5: [*mut c_void; 2] = [
                    &mut d_bdeltas as *mut _ as *mut c_void,
                    &mut nb_arg5 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_brace_scan_blocks,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    p_pass5.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_brace_scan_blocks failed rc={rc}"));
                }
            }

            // Pass 6a: Block-level top-level C++ fn start & closing `}` counts
            let mut n_arg6a = n_u32;
            let mut p_pass6a: [*mut c_void; 6] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg6a as *mut _ as *mut c_void,
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_cxx_span_count_blocks,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6a.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_cxx_span_count_blocks failed rc={rc}"));
            }

            // Pass 6b: Single-block prefix sum over block counts -> d_counts[0..2]
            let mut nb_arg6b = num_blocks;
            let mut p_pass6b: [*mut c_void; 4] = [
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
                &mut nb_arg6b as *mut _ as *mut c_void,
                &mut d_counts as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_u32_scan_blocks,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6b.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_u32_scan_blocks failed rc={rc}"));
            }

            // Pass 6c: Deterministic ordered span emission directly into VRAM
            let mut n_arg6c = n_u32;
            let mut max_fns_arg = max_fns;
            let mut p_pass6c: [*mut c_void; 9] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
                &mut n_arg6c as *mut _ as *mut c_void,
                &mut d_starts as *mut _ as *mut c_void,
                &mut d_ends as *mut _ as *mut c_void,
                &mut max_fns_arg as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_find_cxx_spans_ordered,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6c.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_find_cxx_spans_ordered failed rc={rc}"));
            }

            let mut counts = [0u32; 2];
            let stage_counts = pool.host_out.ensure(&self.api, counts_bytes);
            if self.dtoh_staged_or_sync(
                counts.as_mut_ptr() as *mut c_void,
                d_counts,
                counts_bytes,
                stage_counts,
                "counts",
            )? {
                self.sync_stream("find_cxx_spans_counts")?;
                core::ptr::copy_nonoverlapping(
                    stage_counts.unwrap(),
                    counts.as_mut_ptr() as *mut u8,
                    counts_bytes,
                );
            }
            let start_count = counts[0];
            let end_count = counts[1];
            if start_count > max_fns || end_count > max_fns {
                return Err(format!(
                    "cxx span buffer overflow: starts={start_count}, ends={end_count}, max={max_fns}"
                ));
            }
            if start_count == 0 {
                return Ok(Vec::new());
            }

            let starts_bytes = (start_count as usize) * core::mem::size_of::<u32>();
            let ends_bytes = (end_count as usize) * core::mem::size_of::<u32>();
            let mut starts = vec![0u32; start_count as usize];
            let mut ends = vec![0u32; end_count as usize];

            let off_ends_out = (starts_bytes + 15) & !15;
            let stage_spans = pool.host_out.ensure(&self.api, off_ends_out + ends_bytes);
            let s_async = self.dtoh_staged_or_sync(
                starts.as_mut_ptr() as *mut c_void,
                d_starts,
                starts_bytes,
                stage_spans,
                "fn_starts",
            )?;
            let e_async = if end_count > 0 {
                self.dtoh_staged_or_sync(
                    ends.as_mut_ptr() as *mut c_void,
                    d_ends,
                    ends_bytes,
                    stage_spans.map(|p| p.add(off_ends_out)),
                    "fn_ends",
                )?
            } else {
                false
            };
            if s_async || e_async {
                self.sync_stream("find_cxx_spans")?;
                let base = stage_spans.unwrap();
                if s_async {
                    core::ptr::copy_nonoverlapping(
                        base,
                        starts.as_mut_ptr() as *mut u8,
                        starts_bytes,
                    );
                }
                if e_async {
                    core::ptr::copy_nonoverlapping(
                        base.add(off_ends_out),
                        ends.as_mut_ptr() as *mut u8,
                        ends_bytes,
                    );
                }
            }

            let mut spans = Vec::with_capacity(starts.len());
            let mut ei = 0usize;
            for (si, &s) in starts.iter().enumerate() {
                while ei < ends.len() && ends[ei] <= s {
                    ei += 1;
                }
                if ei >= ends.len() {
                    return Err(format!("unclosed top-level C++ fn starting at byte {s}"));
                }
                let e = ends[ei];
                if si + 1 < starts.len() && starts[si + 1] < e {
                    return Err(format!(
                        "overlapping top-level C++ fn at byte {} before closing brace {}",
                        starts[si + 1],
                        e
                    ));
                }
                spans.push((s, e));
                ei += 1;
            }
            Ok(spans)
        }
    }

    /// 100% VRAM-resident end-to-end GPU C++ compilation pipeline:
    /// 1. 3-pass DFA lexer + 5-pass zero-sort brace-depth C++ function span discovery (`lex_ms`)
    /// 2. Back-to-back on Stream 0 with a single `cuCtxSynchronize`:
    ///    - `k_parse_cxx_gpu` (0-spill per-function C++ parser)
    ///    - `k_optimize_ir_gpu` (0-spill VRAM IR optimizer: const-fold, copy-prop, 4-iter DCE, compact)
    ///    - `k_ir_to_x86_64_small` (0-spill per-function x86-64 codegen)
    ///    - `k_compact_code_*` (2-pass VRAM code compaction reusing dead `d_insts` memory, 16B aligned)
    ///
    /// Returns `Ok(Some((res, lex_ms, parse_ms, cg_ms)))` when the GPU E2E fast path
    /// succeeds for all functions, or `Ok(None)` when any construct falls outside the
    /// GPU parser fast path (calls, pointers, classes/methods, `double`, `switch`,
    /// `extern "C" { ... }`, `> 16` locals, `> 64` vregs) so the caller can seamlessly
    /// fall back to the full CPU frontend.
    pub fn compile_source_gpu_e2e(
        &self,
        src: &[u8],
        abi: TargetAbi,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        let n = src.len();
        if n == 0 {
            return Ok(Some((
                CodegenResult {
                    abi,
                    func_names: Vec::new(),
                    func_linkages: Vec::new(),
                    metas: Vec::new(),
                    code: Vec::new(),
                    extern_symbols: Vec::new(),
                    data_symbols: Vec::new(),
                    relocs: Vec::new(),
                },
                0.0,
                0.0,
                0.0,
            )));
        }
        let (
            Some(k_brace_block_scan),
            Some(k_brace_scan_blocks),
            Some(k_cxx_span_count_blocks),
            Some(k_u32_scan_blocks),
            Some(k_find_cxx_spans_ordered),
            Some(k_parse_cxx_gpu),
        ) = (
            self.k_brace_block_scan,
            self.k_brace_scan_blocks,
            self.k_cxx_span_count_blocks,
            self.k_u32_scan_blocks,
            self.k_find_cxx_spans_ordered,
            self.k_parse_cxx_gpu,
        ) else {
            return Ok(None);
        };

        let t0 = std::time::Instant::now();
        let n_u32 = n as u32;
        let num_blocks = n_u32.div_ceil(1024);
        let max_fns = ((n / 8) + 64).min(n.max(64)) as u32;

        // Buffer 1 (16-byte aligned):
        // [src | states | dfa_totals | brace_deltas | blk_starts | blk_ends | counts(2*u32) | fn_starts | fn_ends]
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_bdeltas = (off_totals + totals_bytes + 15) & !15;
        let bdeltas_bytes = (num_blocks as usize) * core::mem::size_of::<i32>();
        let blk_cnt_bytes = (num_blocks as usize) * core::mem::size_of::<u32>();
        let off_blk_starts = (off_bdeltas + bdeltas_bytes + 15) & !15;
        let off_blk_ends = (off_blk_starts + blk_cnt_bytes + 15) & !15;
        let off_counts = (off_blk_ends + blk_cnt_bytes + 15) & !15;
        let counts_bytes = 2 * core::mem::size_of::<u32>();
        let off_starts = (off_counts + counts_bytes + 15) & !15;
        let spans_bytes = (max_fns as usize) * core::mem::size_of::<u32>();
        let off_ends = (off_starts + spans_bytes + 15) & !15;
        let lex_total_bytes = off_ends + spans_bytes;

        let mut pool_guard = self.pool.borrow_mut();
        let pool = &mut *pool_guard;

        unsafe {
            let d_lex_buf = pool.dev_primary.ensure(&self.api, lex_total_bytes)?;

            let mut d_src = d_lex_buf;
            let mut d_st = d_lex_buf + off_st as u64;
            let mut d_totals = d_lex_buf + off_totals as u64;
            let mut d_bdeltas = d_lex_buf + off_bdeltas as u64;
            let mut d_blk_starts = d_lex_buf + off_blk_starts as u64;
            let mut d_blk_ends = d_lex_buf + off_blk_ends as u64;
            let mut d_counts = d_lex_buf + off_counts as u64;
            let mut d_starts = d_lex_buf + off_starts as u64;
            let mut d_ends = d_lex_buf + off_ends as u64;

            let stage_in = pool.host_in.ensure(&self.api, n);
            self.htod_staged_or_sync(d_src, src.as_ptr() as *const c_void, n, stage_in, "src")?;

            // Pass 1: DFA block scan
            let mut n_arg1 = n_u32;
            let mut p_pass1: [*mut c_void; 3] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut n_arg1 as *mut _ as *mut c_void,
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
                self.stream,
                p_pass1.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_dfa_block_scan failed rc={rc}"));
            }

            // Pass 2: DFA block prefix scan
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
                    self.stream,
                    p_pass2.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                }
            }

            // Pass 3: DFA apply prefix -> d_st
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
                self.stream,
                p_pass3.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
            }

            // Pass 4: Brace block net delta scan
            let mut n_arg4 = n_u32;
            let mut p_pass4: [*mut c_void; 4] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg4 as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_brace_block_scan,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass4.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_brace_block_scan failed rc={rc}"));
            }

            // Pass 5: Brace block prefix sum
            if num_blocks > 1 {
                let mut nb_arg5 = num_blocks;
                let mut p_pass5: [*mut c_void; 2] = [
                    &mut d_bdeltas as *mut _ as *mut c_void,
                    &mut nb_arg5 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_brace_scan_blocks,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    p_pass5.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_brace_scan_blocks failed rc={rc}"));
                }
            }

            // Pass 6a: Block-level top-level C++ fn start & closing `}` count
            let mut n_arg6a = n_u32;
            let mut p_pass6a: [*mut c_void; 6] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg6a as *mut _ as *mut c_void,
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_cxx_span_count_blocks,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6a.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_cxx_span_count_blocks failed rc={rc}"));
            }

            // Pass 6b: Single-block inclusive prefix sum of block counts -> d_counts[0..2]
            let mut nb_arg6b = num_blocks;
            let mut p_pass6b: [*mut c_void; 4] = [
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
                &mut nb_arg6b as *mut _ as *mut c_void,
                &mut d_counts as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_u32_scan_blocks,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6b.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_u32_scan_blocks failed rc={rc}"));
            }

            // Pass 6c: Deterministic pre-sorted span emission directly into VRAM
            let mut n_arg6c = n_u32;
            let mut max_fns_arg = max_fns;
            let mut p_pass6c: [*mut c_void; 9] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut d_blk_starts as *mut _ as *mut c_void,
                &mut d_blk_ends as *mut _ as *mut c_void,
                &mut n_arg6c as *mut _ as *mut c_void,
                &mut d_starts as *mut _ as *mut c_void,
                &mut d_ends as *mut _ as *mut c_void,
                &mut max_fns_arg as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_find_cxx_spans_ordered,
                num_blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                p_pass6c.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_find_cxx_spans_ordered failed rc={rc}"));
            }

            // Copy back ONLY 8 bytes (total_starts, total_ends) via pinned staging + stream sync.
            let mut counts = [0u32; 2];
            let stage_counts = pool.host_out.ensure(&self.api, counts_bytes);
            if self.dtoh_staged_or_sync(
                counts.as_mut_ptr() as *mut c_void,
                d_counts,
                counts_bytes,
                stage_counts,
                "counts",
            )? {
                self.sync_stream("e2e_counts")?;
                core::ptr::copy_nonoverlapping(
                    stage_counts.unwrap(),
                    counts.as_mut_ptr() as *mut u8,
                    counts_bytes,
                );
            }
            let start_count = counts[0];
            let end_count = counts[1];
            if start_count == 0
                || start_count != end_count
                || start_count > max_fns
                || end_count > max_fns
            {
                return Ok(None);
            }
            let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // Phase 2 + 2b + 3 + 3b: Fused back-to-back VRAM parse -> IR opt -> x86-64 codegen -> compact
            let t1 = std::time::Instant::now();
            let nf = start_count as usize;
            let inst_stride = if nf <= 1024 {
                128u32
            } else {
                let avg_span = (n as u32) / (nf as u32);
                ((avg_span / 4) + 24).clamp(48, 128)
            };
            let bytes_per_inst = if self.k_optimize_ir_gpu.is_some() { 12 } else { 18 };
            let code_stride = (((inst_stride * bytes_per_inst) + 128 + 15) & !15).min(65520);

            let funcs_bytes = nf * core::mem::size_of::<IrFuncHeader>();
            let insts_bytes = nf * (inst_stride as usize) * core::mem::size_of::<IrInst>();
            let fail_bytes = core::mem::size_of::<u32>();
            let code_bytes = nf * (code_stride as usize);
            let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();

            let compact_kernels = match (
                self.k_compact_code_block_sums,
                self.k_compact_code_scan_blocks,
                self.k_compact_code_copy,
            ) {
                (Some(k1), Some(k2), Some(k3)) => Some((k1, k2, k3)),
                _ => None,
            };
            let compact_blocks = (nf as u32).div_ceil(256);
            let compact_sums_bytes = if compact_kernels.is_some() {
                (compact_blocks as usize) * core::mem::size_of::<u32>()
            } else {
                0
            };
            let compact_total_bytes_sz = if compact_kernels.is_some() {
                core::mem::size_of::<u32>()
            } else {
                0
            };
            // Reuse d_insts (dead after k_ir_to_x86_64_small) for compacted code when large enough!
            let reuse_insts_for_compact = insts_bytes >= code_bytes;
            let extra_compact_code_bytes =
                if compact_kernels.is_some() && !reuse_insts_for_compact {
                    code_bytes
                } else {
                    0
                };

            // Buffer 2 (16-byte aligned, pooled in dev_secondary):
            // [funcs | insts | fail_flag | code | metas | compact_sums | compact_total | opt_compact_code]
            let off_insts = (funcs_bytes + 15) & !15;
            let off_fail = (off_insts + insts_bytes + 15) & !15;
            let off_code = (off_fail + fail_bytes + 15) & !15;
            let off_meta = (off_code + code_bytes + 15) & !15;
            let off_compact_sums = (off_meta + metas_bytes + 15) & !15;
            let off_compact_total = (off_compact_sums + compact_sums_bytes + 15) & !15;
            let off_compact_code = (off_compact_total + compact_total_bytes_sz + 15) & !15;
            let cg_total_bytes = off_compact_code + extra_compact_code_bytes;

            let d_cg_buf = pool.dev_secondary.ensure(&self.api, cg_total_bytes)?;

            let mut d_funcs = d_cg_buf;
            let mut d_insts = d_cg_buf + off_insts as u64;
            let mut d_fail = d_cg_buf + off_fail as u64;
            let mut d_code = d_cg_buf + off_code as u64;
            let mut d_meta = d_cg_buf + off_meta as u64;
            let mut d_compact_sums = d_cg_buf + off_compact_sums as u64;
            let mut d_compact_total = d_cg_buf + off_compact_total as u64;
            let mut d_dst_code = if reuse_insts_for_compact {
                d_insts
            } else {
                d_cg_buf + off_compact_code as u64
            };

            let zero_fail = 0u32;
            let stage_fail = pool.host_in.ensure(&self.api, fail_bytes);
            self.htod_staged_or_sync(
                d_fail,
                &zero_fail as *const u32 as *const c_void,
                fail_bytes,
                stage_fail,
                "fail_zero",
            )?;

            let mut nf_u32 = nf as u32;
            let mut inst_stride_arg = inst_stride;
            let block_dim = 64u32;
            let blocks = nf_u32.div_ceil(block_dim);

            // 1. Parse directly from VRAM-resident pre-sorted (d_starts, d_ends)
            let mut p_parse: [*mut c_void; 8] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_starts as *mut _ as *mut c_void,
                &mut d_ends as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut inst_stride_arg as *mut _ as *mut c_void,
                &mut d_funcs as *mut _ as *mut c_void,
                &mut d_insts as *mut _ as *mut c_void,
                &mut d_fail as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                k_parse_cxx_gpu,
                blocks,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                self.stream,
                p_parse.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_parse_cxx_gpu failed rc={rc}"));
            }

            // 2. Back-to-back VRAM IR optimizer (no host sync barrier)
            if let Some(k_optimize_ir_gpu) = self.k_optimize_ir_gpu {
                let mut p_opt: [*mut c_void; 4] = [
                    &mut d_funcs as *mut _ as *mut c_void,
                    &mut d_insts as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut inst_stride_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_optimize_ir_gpu,
                    blocks,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    self.stream,
                    p_opt.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_optimize_ir_gpu failed rc={rc}"));
                }
            }

            // 3. Back-to-back VRAM x86-64 codegen on self.stream
            let mut abi_u32 = abi as u32;
            let mut stride_u32 = code_stride;
            let mut d_null_reloc_offsets: CuDevicePtr = 0;
            let mut d_null_relocs: CuDevicePtr = 0;
            let mut p_cg: [*mut c_void; 9] = [
                &mut d_funcs as *mut _ as *mut c_void,
                &mut d_insts as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut abi_u32 as *mut _ as *mut c_void,
                &mut stride_u32 as *mut _ as *mut c_void,
                &mut d_code as *mut _ as *mut c_void,
                &mut d_meta as *mut _ as *mut c_void,
                &mut d_null_reloc_offsets as *mut _ as *mut c_void,
                &mut d_null_relocs as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(
                self.k_ir_x86_small,
                blocks,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                self.stream,
                p_cg.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("k_ir_to_x86_64_small failed rc={rc}"));
            }

            // 4. Back-to-back 2-pass VRAM code compaction on self.stream (16-byte aligned)
            if let Some((k_sums, k_scan, k_copy)) = compact_kernels {
                let mut p_csums: [*mut c_void; 3] = [
                    &mut d_meta as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut d_compact_sums as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_sums,
                    compact_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    p_csums.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_compact_code_block_sums failed rc={rc}"));
                }

                let mut cb_arg = compact_blocks;
                let mut p_cscan: [*mut c_void; 3] = [
                    &mut d_compact_sums as *mut _ as *mut c_void,
                    &mut cb_arg as *mut _ as *mut c_void,
                    &mut d_compact_total as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_scan,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    p_cscan.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_compact_code_scan_blocks failed rc={rc}"));
                }

                let mut p_ccopy: [*mut c_void; 6] = [
                    &mut d_code as *mut _ as *mut c_void,
                    &mut stride_u32 as *mut _ as *mut c_void,
                    &mut d_meta as *mut _ as *mut c_void,
                    &mut d_compact_sums as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut d_dst_code as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_copy,
                    compact_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    p_ccopy.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_compact_code_copy failed rc={rc}"));
                }
            }

            // Batch async D2H of [fail_flag | metas | opt_compact_total | fn_starts] in 1 sync
            let starts_bytes = nf * core::mem::size_of::<u32>();
            let m_off_metas = (fail_bytes + 15) & !15;
            let m_off_ctotal = (m_off_metas + metas_bytes + 15) & !15;
            let m_off_starts = (m_off_ctotal + compact_total_bytes_sz + 15) & !15;
            let m_total = m_off_starts + starts_bytes;

            let mut fail_flag = 0u32;
            let mut metas = vec![
                CodegenFuncMeta {
                    code_offset: 0,
                    code_len: 0,
                    status: 0,
                    reserved: 0,
                };
                nf
            ];
            let mut total_compact_bytes = 0u32;
            let mut starts = vec![0u32; nf];

            let stage_meta_base = pool.host_out.ensure(&self.api, m_total);
            let a_fail = self.dtoh_staged_or_sync(
                &mut fail_flag as *mut u32 as *mut c_void,
                d_fail,
                fail_bytes,
                stage_meta_base,
                "fail_flag",
            )?;
            let a_meta = self.dtoh_staged_or_sync(
                metas.as_mut_ptr() as *mut c_void,
                d_meta,
                metas_bytes,
                stage_meta_base.map(|p| p.add(m_off_metas)),
                "metas",
            )?;
            let a_ctotal = if compact_kernels.is_some() {
                self.dtoh_staged_or_sync(
                    &mut total_compact_bytes as *mut u32 as *mut c_void,
                    d_compact_total,
                    compact_total_bytes_sz,
                    stage_meta_base.map(|p| p.add(m_off_ctotal)),
                    "total_compact_bytes",
                )?
            } else {
                false
            };
            let a_starts = self.dtoh_staged_or_sync(
                starts.as_mut_ptr() as *mut c_void,
                d_starts,
                starts_bytes,
                stage_meta_base.map(|p| p.add(m_off_starts)),
                "fn_starts",
            )?;

            if a_fail || a_meta || a_ctotal || a_starts {
                self.sync_stream("e2e_meta")?;
                let base = stage_meta_base.unwrap();
                if a_fail {
                    core::ptr::copy_nonoverlapping(
                        base,
                        &mut fail_flag as *mut u32 as *mut u8,
                        fail_bytes,
                    );
                }
                if a_meta {
                    core::ptr::copy_nonoverlapping(
                        base.add(m_off_metas),
                        metas.as_mut_ptr() as *mut u8,
                        metas_bytes,
                    );
                }
                if a_ctotal {
                    core::ptr::copy_nonoverlapping(
                        base.add(m_off_ctotal),
                        &mut total_compact_bytes as *mut u32 as *mut u8,
                        compact_total_bytes_sz,
                    );
                }
                if a_starts {
                    core::ptr::copy_nonoverlapping(
                        base.add(m_off_starts),
                        starts.as_mut_ptr() as *mut u8,
                        starts_bytes,
                    );
                }
            }

            if fail_flag != 0 || metas.iter().any(|m| m.status != 0) {
                return Ok(None);
            }

            let code = if compact_kernels.is_some() {
                let compact_len = total_compact_bytes as usize;
                if compact_len > code_bytes {
                    return Err(format!(
                        "compact_len ({compact_len}) exceeds code_bytes ({code_bytes})"
                    ));
                }
                let mut buf = vec![0u8; compact_len];
                if compact_len > 0 {
                    let stage_code = pool.host_out.ensure(&self.api, compact_len);
                    if self.dtoh_staged_or_sync(
                        buf.as_mut_ptr() as *mut c_void,
                        d_dst_code,
                        compact_len,
                        stage_code,
                        "compact_code",
                    )? {
                        self.sync_stream("e2e_compact_code")?;
                        core::ptr::copy_nonoverlapping(
                            stage_code.unwrap(),
                            buf.as_mut_ptr(),
                            compact_len,
                        );
                    }
                }
                buf
            } else {
                let mut buf = vec![0u8; code_bytes];
                let stage_code = pool.host_out.ensure(&self.api, code_bytes);
                if self.dtoh_staged_or_sync(
                    buf.as_mut_ptr() as *mut c_void,
                    d_code,
                    code_bytes,
                    stage_code,
                    "code",
                )? {
                    self.sync_stream("e2e_code")?;
                    core::ptr::copy_nonoverlapping(
                        stage_code.unwrap(),
                        buf.as_mut_ptr(),
                        code_bytes,
                    );
                }
                buf
            };

            let mut func_names = Vec::with_capacity(nf);
            for &s in &starts {
                match extract_cxx_fn_name_from_start(src, s) {
                    Some(name) => func_names.push(name),
                    None => return Ok(None),
                }
            }

            let cg_ms = t1.elapsed().as_secs_f64() * 1000.0;

            Ok(Some((
                CodegenResult {
                    abi,
                    func_names,
                    func_linkages: Vec::new(),
                    metas,
                    code,
                    extern_symbols: Vec::new(),
                    data_symbols: Vec::new(),
                    relocs: Vec::new(),
                },
                lex_ms,
                0.0,
                cg_ms,
            )))
        }
    }
}

#[inline]
fn extract_cxx_fn_name_from_start(src: &[u8], start: u32) -> Option<String> {
    let mut i = start as usize;
    let n = src.len();
    let mut last_ident: Option<(usize, usize)> = None;
    while i < n {
        let b = src[i];
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < n && src[i + 1] == b'/' {
            i += 2;
            while i < n && src[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < n && src[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(src[i] == b'*' && src[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        if b == b'"' {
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
            continue;
        }
        if b == b'(' {
            break;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let s = i;
            i += 1;
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                i += 1;
            }
            last_ident = Some((s, i));
            continue;
        }
        return None;
    }
    let (s, e) = last_ident?;
    core::str::from_utf8(&src[s..e]).ok().map(|x| x.to_owned())
}

impl Drop for GpuCompilerContext {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                if let Some(sync_fn) = self.api.cu_stream_synchronize {
                    let _ = sync_fn(self.stream);
                }
            }
            let pool = self.pool.get_mut();
            pool.dev_primary.free(&self.api);
            pool.dev_secondary.free(&self.api);
            pool.host_in.free(&self.api);
            pool.host_out.free(&self.api);
            if !self.stream.is_null() {
                if let Some(destroy_fn) = self.api.cu_stream_destroy {
                    let _ = destroy_fn(self.stream);
                }
                self.stream = core::ptr::null_mut();
            }
            let _ = (self.api.cu_module_unload)(self.module);
            let _ = (self.api.cu_ctx_destroy)(self.ctx);
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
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

    #[test]
    fn gpu_codegen_executes_8param_stack_addr_and_90_labels() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        // 1. 8-param caller -> callee + StackAddr
        let mut m = IrModule::default();
        // func 0: caller(a, b) -> sum8(a, b, 3, 4, 5, 6, 7, 8) + *(local_arr[0])
        let f_caller = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::StackAddr, 2, 64, 0, 0),
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 42),
            IrInst::new(IrOp::Store64, 4, 2, 3, 0),
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 3),
            IrInst::new(IrOp::ConstI64, 6, 0, 0, 4),
            IrInst::new(IrOp::ConstI64, 7, 0, 0, 5),
            IrInst::new(IrOp::ConstI64, 8, 0, 0, 6),
            IrInst::new(IrOp::ConstI64, 9, 0, 0, 7),
            IrInst::new(IrOp::ConstI64, 10, 0, 0, 8),
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 1, 0, 1),
            IrInst::new(IrOp::Arg, 0, 5, 0, 2),
            IrInst::new(IrOp::Arg, 0, 6, 0, 3),
            IrInst::new(IrOp::Arg, 0, 7, 0, 4),
            IrInst::new(IrOp::Arg, 0, 8, 0, 5),
            IrInst::new(IrOp::Arg, 0, 9, 0, 6),
            IrInst::new(IrOp::Arg, 0, 10, 0, 7),
            IrInst::new(IrOp::Call, 11, 0, 0, 1),
            IrInst::new(IrOp::Load64, 12, 2, 3, 0),
            IrInst::new(IrOp::Add, 13, 11, 12, 0),
            IrInst::new(IrOp::Ret, 0, 13, 0, 0),
        ];
        // func 1: sum8(p0..p7)
        let mut f_sum8 = Vec::new();
        for i in 0..8u16 {
            f_sum8.push(IrInst::new(IrOp::Param, i, 0, 0, i as i64));
        }
        f_sum8.push(IrInst::new(IrOp::ConstI64, 8, 0, 0, 0));
        for i in 0..8u16 {
            f_sum8.push(IrInst::new(IrOp::Add, 8, 8, i, 0));
        }
        f_sum8.push(IrInst::new(IrOp::Ret, 0, 8, 0, 0));

        m.func_names.push("caller".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f_caller.len() as u32,
            reg_count: 14,
            param_count: 2,
        });
        let off1 = f_caller.len() as u32;
        m.func_names.push("sum8".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: f_sum8.len() as u32,
            reg_count: 9,
            param_count: 8,
        });
        m.insts.extend(f_caller);
        m.insts.extend(f_sum8);

        let res = ctx
            .codegen_module_gpu(&m, TargetAbi::Win64)
            .expect("codegen_module_gpu (8param + StackAddr) failed");
        // sum8(10, 20, 3, 4, 5, 6, 7, 8) + 42 = 63 + 42 = 105
        assert_eq!(jit_eval_i64(&res, 0, 10, 20), 105);

        // 2. 90 labels (> 64) and 150 branches (> 128) -> forces k_ir_to_x86_64 general kernel
        let mut m_lbl = IrModule::default();
        let mut insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1),
        ];
        for i in 0..75i64 {
            insts.push(IrInst::new(IrOp::Label, 0, 0, 0, i));
            insts.push(IrInst::new(IrOp::ConstI64, 3, 0, 0, i));
            insts.push(IrInst::new(IrOp::CmpLt, 4, 3, 0, 0));
            insts.push(IrInst::new(IrOp::BrIfZero, 0, 4, 0, i + 1));
            insts.push(IrInst::new(IrOp::Add, 1, 1, 2, 0));
            insts.push(IrInst::new(IrOp::Jmp, 0, 0, 0, i + 1));
        }
        for i in 75..90i64 {
            insts.push(IrInst::new(IrOp::Label, 0, 0, 0, i));
        }
        insts.push(IrInst::new(IrOp::Ret, 0, 1, 0, 0));
        m_lbl.func_names.push("many_labels".into());
        m_lbl.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            reg_count: 5,
            param_count: 1,
        });
        m_lbl.insts = insts;

        let res_lbl = ctx
            .codegen_module_gpu(&m_lbl, TargetAbi::Win64)
            .expect("codegen_module_gpu (90 labels / 150 branches) failed");
        assert_eq!(jit_eval_i64(&res_lbl, 0, 42, 0), 42);
    }

    #[test]
    fn gpu_codegen_relocs_extern_call_global_addr_and_indirect_call() {
        use gpucxx_ir::{DataSymbol, RelocKind};
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        // 1. Small kernel (<= 64 vregs): GlobalAddr + CallExtern + CallIndirect
        let mut m = IrModule::default();
        m.extern_symbols.push(".str.gpu_wave5".into());
        m.extern_symbols.push("ext_fn".into());
        m.data_symbols.push(DataSymbol {
            name: ".str.gpu_wave5".into(),
            align: 16,
            bytes: b"gpu\0".to_vec(),
            writable: false,
            linkage: gpucxx_ir::SymbolLinkage::Internal,
            relocs: Vec::new(),
        });

        let f0 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::GlobalAddr, 2, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 2, 0, 0),
            IrInst::new(IrOp::Arg, 0, 0, 0, 1),
            IrInst::new(IrOp::CallExtern, 3, 0, 0, 1),
            IrInst::new(IrOp::Arg, 0, 3, 0, 0),
            IrInst::new(IrOp::CallIndirect, 4, 1, 0, 0),
            IrInst::new(IrOp::Ret, 0, 4, 0, 0),
        ];
        // f1: pure CallIndirect callable via JIT
        let f1 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),       // r0 = x
            IrInst::new(IrOp::Param, 1, 0, 0, 1),       // r1 = cb(x)
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::CallIndirect, 2, 1, 0, 0),
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 5),
            IrInst::new(IrOp::Add, 4, 2, 3, 0),
            IrInst::new(IrOp::Ret, 0, 4, 0, 0),
        ];

        m.func_names.push("reloc_fn".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f0.len() as u32,
            reg_count: 5,
            param_count: 2,
        });
        let off1 = f0.len() as u32;
        m.func_names.push("indirect_jit_fn".into());
        m.funcs.push(IrFuncHeader {
            inst_offset: off1,
            inst_count: f1.len() as u32,
            reg_count: 5,
            param_count: 2,
        });
        m.insts.extend(f0);
        m.insts.extend(f1);

        let res = ctx
            .codegen_module_gpu(&m, TargetAbi::Win64)
            .expect("codegen_module_gpu (relocs + indirect) failed");
        assert_eq!(res.metas[0].status, 0);
        assert_eq!(res.metas[1].status, 0);
        assert_eq!(res.relocs.len(), 2);
        assert_eq!(res.relocs[0].symbol_idx, 0);
        assert_eq!(res.relocs[0].kind, RelocKind::RipRel32 as u32);
        assert_eq!(res.relocs[1].symbol_idx, 1);
        assert_eq!(res.relocs[1].kind, RelocKind::CallRel32 as u32);
        let g_off = res.relocs[0].code_offset as usize;
        assert_eq!(&res.code[g_off - 3..g_off + 4], &[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
        let c_off = res.relocs[1].code_offset as usize;
        assert_eq!(&res.code[c_off - 1..c_off + 4], &[0xE8, 0, 0, 0, 0]);

        extern "C" fn rust_cb(v: i64) -> i64 {
            v * 7 + 1
        }
        // rust_cb(10) + 5 = 71 + 5 = 76
        assert_eq!(
            jit_eval_i64(&res, 1, 10, rust_cb as *const () as usize as i64),
            76
        );

        // 2. General kernel (> 64 vregs): verify CallExtern & GlobalAddr reloc recording
        let mut m_big = IrModule::default();
        m_big.extern_symbols.push("big_sym".into());
        let mut big_insts = vec![IrInst::new(IrOp::GlobalAddr, 0, 0, 0, 0)];
        for r in 1u16..70u16 {
            big_insts.push(IrInst::new(IrOp::ConstI64, r, 0, 0, 1));
            big_insts.push(IrInst::new(IrOp::Add, 0, 0, r, 0));
        }
        big_insts.push(IrInst::new(IrOp::CallExtern, 70, 0, 0, 0));
        big_insts.push(IrInst::new(IrOp::Ret, 0, 70, 0, 0));
        m_big.func_names.push("big_reloc".into());
        m_big.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: big_insts.len() as u32,
            reg_count: 71,
            param_count: 0,
        });
        m_big.insts = big_insts;

        let res_big = ctx
            .codegen_module_gpu(&m_big, TargetAbi::Win64)
            .expect("codegen_module_gpu (big relocs) failed");
        assert_eq!(res_big.metas[0].status, 0);
        assert_eq!(res_big.relocs.len(), 2);
        assert_eq!(res_big.relocs[0].kind, RelocKind::RipRel32 as u32);
        assert_eq!(res_big.relocs[1].kind, RelocKind::CallRel32 as u32);
    }

    #[test]
    fn gpu_codegen_executes_atomic_rmw_cmpxchg_fence_and_fsqrt64() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        let rmw_imm = |width: i64, subop: i64| -> i64 { (width & 0xFF) | ((subop & 0xFF) << 8) };
        let cas_imm = |width: i64, want_flag: bool, desired: u16| -> i64 {
            (width & 0xFF) | ((want_flag as i64) << 8) | ((desired as i64) << 16)
        };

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

        // 0..17: 3 widths (8, 4, 1) x 6 subops (Add, Sub, Xchg, And, Or, Xor) + Fence
        for &w in &[8i64, 4, 1] {
            for subop in 0..=5i64 {
                add_fn(
                    &format!("rmw_w{w}_s{subop}"),
                    2,
                    3,
                    vec![
                        IrInst::new(IrOp::Param, 0, 0, 0, 0),
                        IrInst::new(IrOp::Param, 1, 0, 0, 1),
                        IrInst::new(IrOp::AtomicRmw, 2, 0, 1, rmw_imm(w, subop)),
                        IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                        IrInst::new(IrOp::Ret, 0, 2, 0, 0),
                    ],
                );
            }
        }

        // 18..23: AtomicCmpXchg across widths 8, 4, 1 (old value & i1 flag, desired = ConstI64 0x42)
        for &w in &[8i64, 4, 1] {
            for &want_flag in &[false, true] {
                add_fn(
                    &format!("cas_w{w}_f{}", want_flag as u8),
                    2,
                    4,
                    vec![
                        IrInst::new(IrOp::Param, 0, 0, 0, 0),      // ptr
                        IrInst::new(IrOp::Param, 1, 0, 0, 1),      // expected
                        IrInst::new(IrOp::ConstI64, 2, 0, 0, 0x42),// desired = 0x42
                        IrInst::new(IrOp::AtomicCmpXchg, 3, 0, 1, cas_imm(w, want_flag, 2)),
                        IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                        IrInst::new(IrOp::Ret, 0, 3, 0, 0),
                    ],
                );
            }
        }

        // 24: FSqrt64 + Fence
        add_fn(
            "fsqrt64_fn",
            1,
            3,
            vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),
                IrInst::new(IrOp::Fence, 0, 0, 0, 0),
                IrInst::new(IrOp::FSqrt64, 1, 0, 0, 0),
                IrInst::new(IrOp::Ret, 0, 1, 0, 0),
            ],
        );

        let res = ctx
            .codegen_module_gpu(&m, TargetAbi::Win64)
            .expect("codegen_module_gpu (Wave 6 atomics & fsqrt64) failed");
        for (idx, mt) in res.metas.iter().enumerate() {
            assert_eq!(mt.status, 0, "func {idx} ({}) failed with status {}", m.func_names[idx], mt.status);
        }
        // Also test SysV ABI compilation on GPU
        let res_sysv = ctx
            .codegen_module_gpu(&m, TargetAbi::SysV)
            .expect("codegen_module_gpu SysV (Wave 6) failed");
        assert!(res_sysv.metas.iter().all(|mt| mt.status == 0));

        // 1. 64-bit AtomicRmw (funcs 0..6)
        let mut v64: u64 = 100;
        let p64 = (&mut v64 as *mut u64) as i64;
        assert_eq!(jit_eval_i64(&res, 0, p64, 25), 100);
        assert_eq!(v64, 125);
        assert_eq!(jit_eval_i64(&res, 1, p64, 35), 125);
        assert_eq!(v64, 90);
        assert_eq!(jit_eval_i64(&res, 2, p64, 0xF0F0), 90);
        assert_eq!(v64, 0xF0F0);
        assert_eq!(jit_eval_i64(&res, 3, p64, 0xFF00), 0xF0F0);
        assert_eq!(v64, 0xF000);
        assert_eq!(jit_eval_i64(&res, 4, p64, 0x00AA), 0xF000);
        assert_eq!(v64, 0xF0AA);
        assert_eq!(jit_eval_i64(&res, 5, p64, 0xFFFF), 0xF0AA);
        assert_eq!(v64, 0x0F55);

        // 2. 32-bit AtomicRmw (funcs 6..12)
        let mut v32: [u32; 2] = [0x8000_0010, 0xCAFE_BABE];
        let p32 = v32.as_mut_ptr() as i64;
        assert_eq!(jit_eval_i64(&res, 6, p32, 5), 0x8000_0010);
        assert_eq!(v32, [0x8000_0015, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 7, p32, 0x15), 0x8000_0015);
        assert_eq!(v32, [0x8000_0000, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 8, p32, 0x1234_5678), 0x8000_0000);
        assert_eq!(v32, [0x1234_5678, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 9, p32, 0x0000_FFFF), 0x1234_5678);
        assert_eq!(v32, [0x0000_5678, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 10, p32, 0xA000_0001), 0x0000_5678);
        assert_eq!(v32, [0xA000_5679, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 11, p32, 0xA000_0009), 0xA000_5679);
        assert_eq!(v32, [0x0000_5670, 0xCAFE_BABE]);

        // 3. 8-bit AtomicRmw (funcs 12..18)
        let mut v8: [u8; 4] = [0xF0, 0x11, 0x22, 0x33];
        let p8 = v8.as_mut_ptr() as i64;
        assert_eq!(jit_eval_i64(&res, 12, p8, 0x05), 0xF0);
        assert_eq!(v8, [0xF5, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 13, p8, 0x05), 0xF5);
        assert_eq!(v8, [0xF0, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 14, p8, 0xAA), 0xF0);
        assert_eq!(v8, [0xAA, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 15, p8, 0x0F), 0xAA);
        assert_eq!(v8, [0x0A, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 16, p8, 0x50), 0x0A);
        assert_eq!(v8, [0x5A, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 17, p8, 0xFF), 0x5A);
        assert_eq!(v8, [0xA5, 0x11, 0x22, 0x33]);

        // 4. AtomicCmpXchg (funcs 18..24)
        v64 = 777;
        assert_eq!(jit_eval_i64(&res, 18, p64, 555), 777); // mismatch -> returns old
        assert_eq!(v64, 777);
        assert_eq!(jit_eval_i64(&res, 18, p64, 777), 777); // match -> writes 0x42
        assert_eq!(v64, 0x42);
        v64 = 888;
        assert_eq!(jit_eval_i64(&res, 19, p64, 111), 0); // mismatch -> flag 0
        assert_eq!(jit_eval_i64(&res, 19, p64, 888), 1); // match -> flag 1
        assert_eq!(v64, 0x42);

        v32[0] = (-5i32) as u32;
        assert_eq!(jit_eval_i64(&res, 20, p32, -5i64), ((-5i32) as u32) as i64);
        assert_eq!(v32, [0x42, 0xCAFE_BABE]);
        assert_eq!(jit_eval_i64(&res, 21, p32, 0), 0);
        v32[0] = 99;
        assert_eq!(jit_eval_i64(&res, 21, p32, 99), 1);
        assert_eq!(v32, [0x42, 0xCAFE_BABE]);

        v8[0] = 0xFE;
        assert_eq!(jit_eval_i64(&res, 22, p8, -2i64), 0xFE);
        assert_eq!(v8, [0x42, 0x11, 0x22, 0x33]);
        assert_eq!(jit_eval_i64(&res, 23, p8, 0), 0);
        v8[0] = 0x77;
        assert_eq!(jit_eval_i64(&res, 23, p8, 0x77), 1);
        assert_eq!(v8, [0x42, 0x11, 0x22, 0x33]);

        // 5. FSqrt64 (func 24): sqrt(2.25) == 1.5, sqrt(144.0) == 12.0
        assert_eq!(
            jit_eval_i64(&res, 24, 2.25f64.to_bits() as i64, 0) as u64,
            1.5f64.to_bits()
        );
        assert_eq!(
            jit_eval_i64(&res, 24, 144.0f64.to_bits() as i64, 0) as u64,
            12.0f64.to_bits()
        );

        // 6. General kernel (> 64 vregs): exercise AtomicRmw, AtomicCmpXchg, Fence, FSqrt64
        let mut m_big = IrModule::default();
        let mut big = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0), // ptr
            IrInst::new(IrOp::Param, 1, 0, 0, 1), // f64 bits
        ];
        for r in 2u16..70u16 {
            big.push(IrInst::new(IrOp::ConstI64, r, 0, 0, 1));
        }
        big.push(IrInst::new(IrOp::AtomicRmw, 70, 0, 69, rmw_imm(8, 0))); // *ptr += 1 -> old
        big.push(IrInst::new(IrOp::ConstI64, 71, 0, 0, 500));
        big.push(IrInst::new(IrOp::ConstI64, 72, 0, 0, 101));
        big.push(IrInst::new(IrOp::AtomicCmpXchg, 73, 0, 72, cas_imm(8, true, 71))); // *ptr: 101 -> 500 (flag=1)
        big.push(IrInst::new(IrOp::Fence, 0, 0, 0, 0));
        big.push(IrInst::new(IrOp::FSqrt64, 74, 1, 0, 0)); // sqrt(144.0) -> 12.0
        big.push(IrInst::new(IrOp::F64ToI64, 75, 74, 0, 0)); // 12
        big.push(IrInst::new(IrOp::Add, 76, 70, 73, 0)); // 100 + 1 = 101
        big.push(IrInst::new(IrOp::Add, 77, 76, 75, 0)); // 101 + 12 = 113
        big.push(IrInst::new(IrOp::Ret, 0, 77, 0, 0));
        m_big.func_names.push("big_wave6".into());
        m_big.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: big.len() as u32,
            reg_count: 78,
            param_count: 2,
        });
        m_big.insts = big;

        let res_big = ctx
            .codegen_module_gpu(&m_big, TargetAbi::Win64)
            .expect("codegen_module_gpu (big Wave 6) failed");
        v64 = 100;
        assert_eq!(
            jit_eval_i64(&res_big, 0, p64, 144.0f64.to_bits() as i64),
            113
        );
        assert_eq!(v64, 500);
    }

    #[test]
    fn gpu_find_cxx_spans_matches_expected_byte_offsets() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        // Multi-block (> 2048 bytes) C++ source with #include, comments containing braces,
        // extern "C", static inline, nested for/if braces.
        let mut src = String::from(
            "#include <cstdint>\n\
             // comment: int64_t fake(int64_t x) { return x; }\n\
             /* block comment: int64_t fake2(int64_t y) { return y; } */\n\n",
        );
        let n = 64usize;
        for i in 0..n {
            let prefix = if i % 2 == 0 {
                "extern \"C\" int64_t"
            } else {
                "static inline long long"
            };
            src.push_str(&format!(
                "{prefix} f_{i}(int64_t x) {{\n\
                 \x20   int64_t acc = x + {};\n\
                 \x20   for (int64_t k = 0; k < 4; ++k) {{\n\
                 \x20       acc = acc + k * {} + 1;\n\
                 \x20   }}\n\
                 \x20   return acc;\n\
                 }}\n\n",
                (i % 13) + 1,
                (i % 7) + 1,
            ));
        }
        let bytes = src.as_bytes();
        assert!(bytes.len() > 2048, "test should span multiple 1024-byte CUDA blocks");

        let spans = ctx
            .find_cxx_spans_gpu(bytes)
            .expect("find_cxx_spans_gpu failed");
        assert_eq!(spans.len(), n);
        for (i, &(s, e)) in spans.iter().enumerate() {
            let slice = std::str::from_utf8(&bytes[s as usize..=e as usize]).unwrap();
            let expected_prefix = if i % 2 == 0 {
                format!("extern \"C\" int64_t f_{i}(")
            } else {
                format!("static inline long long f_{i}(")
            };
            assert!(
                slice.starts_with(&expected_prefix),
                "span {i} started with {:?}, expected {:?}",
                &slice[..slice.len().min(40)],
                expected_prefix
            );
            assert!(slice.ends_with('}'), "span {i} did not end with '}}'");
        }
    }

    #[test]
    fn gpu_e2e_compile_executes_cxx_correctly() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        let src = br#"
#include <cstdint>

// Benchmark-style for loop with prefix ++i
extern "C" int64_t f_bench(int64_t x) {
    int64_t acc = x + 3;
    for (int64_t i = 0; i < 4; ++i) {
        acc = acc + i * 2 + 1;
    }
    return acc;
}

// Iterative fibonacci (from examples/fib.cpp)
extern "C" int64_t fib(int64_t n) {
    if (n <= 1) {
        return n;
    }
    int64_t a = 0;
    int64_t b = 1;
    for (int64_t i = 2; i <= n; ++i) {
        int64_t c = a + b;
        a = b;
        b = c;
    }
    return b;
}

// sum_squares with compound +=
extern "C" int64_t sum_squares(int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 1; i <= n; ++i) {
        acc += i * i;
    }
    return acc;
}

// while, if/else-if/else, unary - / ~ / !, hex & bool literals, auto
static inline int64_t f_branch(int64_t a, int64_t b) {
    auto r = 0LL;
    if (a < b) {
        r = -(a - b) * 3;
    } else if (a == b) {
        r = 0x10ULL + (!0) + (~(-2));
    } else {
        int64_t q = a / b;
        int64_t rem = a % b;
        r = q + rem;
    }
    return r;
}

// All compound assignments & prefix/postfix ++/--
constexpr long long f_ops(int64_t a, int64_t b) {
    uint64_t x = (a & b) | (a ^ b);
    x <<= 2;
    x >>= 1;
    x -= 5;
    x *= 3;
    x += 2;
    x |= 1;
    x ^= 4;
    x &= 0xFF;
    int64_t t = x++;
    int64_t u = --x;
    return t + u + (true ? 0 : 0);
}
"#;
        // Note: ternary `?` is unsupported, so replace the last line with pure ops in a second test.
        let src_ok = std::str::from_utf8(src)
            .unwrap()
            .replace("return t + u + (true ? 0 : 0);", "int64_t z = true + false;\n    int64_t k = 0;\n    while (k < 3) { z += k++; }\n    return t + u + z;");

        let (res, lex_ms, parse_ms, cg_ms) = ctx
            .compile_source_gpu_e2e(src_ok.as_bytes(), TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error")
            .expect("expected GPU E2E fast path to succeed");
        assert_eq!(
            res.func_names,
            vec!["f_bench", "fib", "sum_squares", "f_branch", "f_ops"]
        );
        assert!(lex_ms >= 0.0 && parse_ms >= 0.0 && cg_ms >= 0.0);
        // Verify code compaction packed tightly (every offset 16-byte aligned and compact)
        for m in &res.metas {
            assert_eq!(m.status, 0);
            assert_eq!(m.code_offset % 16, 0);
            assert!((m.code_offset + m.code_len) as usize <= res.code.len());
        }

        // f_bench(10): 13 + (0+1) + (2+1) + (4+1) + (6+1) = 13 + 16 = 29
        assert_eq!(jit_eval_i64(&res, 0, 10, 0), 29);
        // fib(15) == 610, fib(0) == 0, fib(1) == 1
        assert_eq!(jit_eval_i64(&res, 1, 15, 0), 610);
        assert_eq!(jit_eval_i64(&res, 1, 0, 0), 0);
        assert_eq!(jit_eval_i64(&res, 1, 1, 0), 1);
        // sum_squares(5) == 1 + 4 + 9 + 16 + 25 == 55
        assert_eq!(jit_eval_i64(&res, 2, 5, 0), 55);
        // f_branch
        assert_eq!(jit_eval_i64(&res, 3, 3, 10), 21);
        // 0x10 + (!0 == 1) + (~(-2) == 1) = 16 + 1 + 1 = 18
        assert_eq!(jit_eval_i64(&res, 3, 5, 5), 18);
        assert_eq!(jit_eval_i64(&res, 3, 17, 5), 5);
        // f_ops(12, 5):
        // (12&5)|(12^5)=13, <<2=52, >>1=26, -5=21, *3=63, +2=65, |1=65, ^4=69, &0xFF=69
        // t = x++ -> t=69, x=70; u = --x -> x=69, u=69; z = 1 + 0 + 0 + 1 + 2 = 4 -> 69 + 69 + 4 = 142
        assert_eq!(jit_eval_i64(&res, 4, 12, 5), 142);
    }

    #[test]
    fn gpu_e2e_compile_falls_back_on_unsupported() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        let cases: &[(&str, &[u8])] = &[
            (
                "recursive_call",
                b"extern \"C\" int64_t fib_rec(int64_t n) { if (n <= 1) { return n; } return fib_rec(n - 1) + fib_rec(n - 2); }",
            ),
            (
                "pointer_param",
                b"extern \"C\" int64_t load0(int64_t* p) { return p[0]; }",
            ),
            (
                "double_type",
                b"extern \"C\" double add_f(double a, double b) { return a + b; }",
            ),
            (
                "struct_def",
                b"struct Point { int64_t x; int64_t y; };\nextern \"C\" int64_t f(int64_t a) { return a + 1; }",
            ),
            (
                "extern_c_block",
                b"extern \"C\" { int64_t f(int64_t a) { return a + 1; } }",
            ),
            (
                "namespace_block",
                b"namespace math { int64_t f(int64_t a) { return a + 1; } }",
            ),
            (
                "switch_stmt",
                b"extern \"C\" int64_t sw(int64_t x) { switch (x) { case 1: return 10; default: return 0; } }",
            ),
        ];

        for &(label, src) in cases {
            let res = ctx
                .compile_source_gpu_e2e(src, TargetAbi::Win64)
                .expect("compile_source_gpu_e2e returned Err instead of Ok(None)");
            assert!(
                res.is_none(),
                "expected Ok(None) fallback for unsupported case `{label}`"
            );
        }
    }

    #[test]
    fn extract_cxx_fn_name_parses_all_signatures() {
        let cases: &[(&[u8], &str)] = &[
            (b"extern \"C\" int64_t f_0(int64_t x) { return x; }", "f_0"),
            (b"static inline constexpr unsigned long long compute_42 (int a, int b) {}", "compute_42"),
            (b"int64_t /* comment */ fib /* c2 */ (int64_t n) { return n; }", "fib"),
            (b"extern \"C\"\nint64_t sum_squares(int64_t n) { return n; }", "sum_squares"),
            (b"void noop(void) {}", "noop"),
        ];
        for &(src, expected) in cases {
            assert_eq!(
                extract_cxx_fn_name_from_start(src, 0).as_deref(),
                Some(expected),
                "failed on {:?}",
                std::str::from_utf8(src).unwrap()
            );
        }
    }

    #[test]
    fn gpu_multi_device_concurrent_contexts() {
        let count = GpuCompilerContext::device_count();
        if count == 0 {
            return;
        }
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpucxx_kernels.fatbin");
        if !fatbin.is_file() {
            return;
        }

        let n_threads = count.min(4);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(n_threads));
        let mut handles = Vec::with_capacity(n_threads);
        for dev_idx in 0..n_threads {
            let p = fatbin.clone();
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || -> Result<[u64; 4], String> {
                let ctx = GpuCompilerContext::try_new_on_device(&p, dev_idx as i32)?;
                assert_eq!(ctx.device_index, dev_idx as i32);
                b.wait();
                ctx.corpus_stats_only_gpu(b"namespace a { struct S { int x; }; class C {}; }\n")
            }));
        }
        for h in handles {
            let stats = h.join().expect("thread panicked").expect("GPU stats failed");
            assert_eq!(stats[1], 1); // class
            assert_eq!(stats[2], 1); // struct
            assert_eq!(stats[3], 1); // namespace
        }
    }

    #[test]
    fn gpu_lpt_scheduling_remaps_calls_and_reuses_pooled_buffers() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        // Build >= 20 functions with heterogeneous sizes so LPT scheduling triggers.
        // Put tiny functions first, a recursive fib_rec in the middle, a caller that calls
        // both a tiny leaf and the heaviest function at the end, and the heaviest function last.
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

        // 0..16: tiny leaf functions f_leaf_i(x) = x + i
        for i in 0..16i64 {
            add_fn(
                &format!("leaf_{i}"),
                1,
                3,
                vec![
                    IrInst::new(IrOp::Param, 0, 0, 0, 0),
                    IrInst::new(IrOp::ConstI64, 1, 0, 0, i),
                    IrInst::new(IrOp::Add, 2, 0, 1, 0),
                    IrInst::new(IrOp::Ret, 0, 2, 0, 0),
                ],
            );
        }

        // 16: recursive fib_rec(n) (medium size, self-call target = 16)
        add_fn(
            "fib_rec",
            1,
            9,
            vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),
                IrInst::new(IrOp::ConstI64, 1, 0, 0, 1),
                IrInst::new(IrOp::CmpLe, 2, 0, 1, 0),
                IrInst::new(IrOp::BrIfZero, 0, 2, 0, 0),
                IrInst::new(IrOp::Ret, 0, 0, 0, 0),
                IrInst::new(IrOp::Label, 0, 0, 0, 0),
                IrInst::new(IrOp::Sub, 3, 0, 1, 0),
                IrInst::new(IrOp::Arg, 0, 3, 0, 0),
                IrInst::new(IrOp::Call, 4, 0, 0, 16),
                IrInst::new(IrOp::ConstI64, 5, 0, 0, 2),
                IrInst::new(IrOp::Sub, 6, 0, 5, 0),
                IrInst::new(IrOp::Arg, 0, 6, 0, 0),
                IrInst::new(IrOp::Call, 7, 0, 0, 16),
                IrInst::new(IrOp::Add, 8, 4, 7, 0),
                IrInst::new(IrOp::Ret, 0, 8, 0, 0),
            ],
        );

        // 17: dispatch_caller(x, y) = leaf_5(x) + fib_rec(y) + heavy_fn(x)
        add_fn(
            "dispatch_caller",
            2,
            8,
            vec![
                IrInst::new(IrOp::Param, 0, 0, 0, 0),
                IrInst::new(IrOp::Param, 1, 0, 0, 1),
                IrInst::new(IrOp::Arg, 0, 0, 0, 0),
                IrInst::new(IrOp::Call, 2, 0, 0, 5),  // leaf_5(x) = x + 5
                IrInst::new(IrOp::Arg, 0, 1, 0, 0),
                IrInst::new(IrOp::Call, 3, 0, 0, 16), // fib_rec(y)
                IrInst::new(IrOp::Arg, 0, 0, 0, 0),
                IrInst::new(IrOp::Call, 4, 0, 0, 18), // heavy_fn(x) = x + 40
                IrInst::new(IrOp::Add, 5, 2, 3, 0),
                IrInst::new(IrOp::Add, 6, 5, 4, 0),
                IrInst::new(IrOp::Ret, 0, 6, 0, 0),
            ],
        );

        // 18: heavy_fn(x) = x + 40 (heaviest function -> LPT must place it at dispatch slot 0!)
        let mut heavy = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 1),
        ];
        for _ in 0..40 {
            heavy.push(IrInst::new(IrOp::Add, 0, 0, 1, 0));
        }
        heavy.push(IrInst::new(IrOp::Ret, 0, 0, 0, 0));
        add_fn("heavy_fn", 1, 2, heavy);

        // Run twice to exercise VRAM & pinned host buffer pool reuse
        for _ in 0..2 {
            let res = ctx
                .codegen_module_gpu(&m, TargetAbi::Win64)
                .expect("codegen_module_gpu (LPT) failed");
            assert_eq!(res.metas.len(), 19);
            assert!(res.metas.iter().all(|mt| mt.status == 0));
            // LPT places heaviest function (index 18) at slot 0 -> code_offset == 0
            assert_eq!(
                res.metas[18].code_offset, 0,
                "expected LPT to schedule heaviest function at dispatch slot 0"
            );
            assert_eq!(jit_eval_i64(&res, 5, 10, 0), 15);
            assert_eq!(jit_eval_i64(&res, 16, 10, 0), 55);
            assert_eq!(jit_eval_i64(&res, 18, 10, 0), 50);
            // dispatch_caller(10, 10) = leaf_5(10) + fib_rec(10) + heavy_fn(10) = 15 + 55 + 50 = 120
            assert_eq!(jit_eval_i64(&res, 17, 10, 10), 120);
        }

        // Verify pool buffers were allocated and retained for reuse
        let pool = ctx.pool.borrow();
        assert!(pool.dev_primary.cap > 0);
        if !ctx.stream.is_null() {
            assert!(pool.host_in.cap > 0);
            assert!(pool.host_out.cap > 0);
        }
    }

    #[test]
    fn gpu_thumb2_codegen_matches_cpu_bit_exact() {
        let Some(ctx) = try_open_ctx() else {
            return;
        };

        let mut m = IrModule::default();
        m.extern_symbols.push("arm_ext_fn".into());
        m.extern_symbols.push("arm_ro_val".into());

        // 0: fib_iter(n)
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

        // 1: fib_rec(n) (self-recursive bl rel24 -> displacement is identical on CPU & GPU!)
        let f_rec = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 1),
            IrInst::new(IrOp::CmpLe, 2, 0, 1, 0),
            IrInst::new(IrOp::BrIfZero, 0, 2, 0, 0),
            IrInst::new(IrOp::Ret, 0, 0, 0, 0),
            IrInst::new(IrOp::Label, 0, 0, 0, 0),
            IrInst::new(IrOp::Sub, 3, 0, 1, 0),
            IrInst::new(IrOp::Arg, 0, 3, 0, 0),
            IrInst::new(IrOp::Call, 4, 0, 0, 1),
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 2),
            IrInst::new(IrOp::Sub, 6, 0, 5, 0),
            IrInst::new(IrOp::Arg, 0, 6, 0, 0),
            IrInst::new(IrOp::Call, 7, 0, 0, 1),
            IrInst::new(IrOp::Add, 8, 4, 7, 0),
            IrInst::new(IrOp::Ret, 0, 8, 0, 0),
        ];

        // 2: mcu_full(x, ptr, fp_bits, cb) -> exercises Div, Rem, BitAnd/Or/Xor, Shl/Shr, Neg,
        //    Load/Store, StackAddr, GlobalAddr, CallExtern, CallIndirect, AtomicRmw, AtomicCmpXchg,
        //    Fence, VFP FAdd/FSub/FMul/FDiv/I64ToF64/F64ToI64/FCmpLt64/FSqrt64
        let cas_imm = 4i64 | (1i64 << 8) | (5i64 << 16);
        let f_full = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::Param, 2, 0, 0, 2),
            IrInst::new(IrOp::Param, 3, 0, 0, 3),
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 0x1234_5678),
            IrInst::new(IrOp::ConstI64, 5, 0, 0, 7),
            IrInst::new(IrOp::Div, 6, 0, 5, 0),
            IrInst::new(IrOp::Rem, 7, 0, 5, 0),
            IrInst::new(IrOp::BitAnd, 8, 6, 7, 0),
            IrInst::new(IrOp::BitOr, 8, 8, 4, 0),
            IrInst::new(IrOp::BitXor, 8, 8, 5, 0),
            IrInst::new(IrOp::Shl, 8, 8, 5, 0),
            IrInst::new(IrOp::Shr, 8, 8, 5, 0),
            IrInst::new(IrOp::Neg, 8, 8, 0, 0),
            IrInst::new(IrOp::StackAddr, 9, 16, 0, 0),
            IrInst::new(IrOp::Store32, 0, 9, 8, 0),
            IrInst::new(IrOp::Load32, 10, 9, 0, 0),
            IrInst::new(IrOp::GlobalAddr, 11, 0, 0, 1),
            IrInst::new(IrOp::Arg, 0, 11, 0, 0),
            IrInst::new(IrOp::CallExtern, 12, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 12, 0, 0),
            IrInst::new(IrOp::CallIndirect, 13, 3, 0, 0),
            IrInst::new(IrOp::AtomicRmw, 14, 1, 5, 4),
            IrInst::new(IrOp::AtomicCmpXchg, 15, 1, 14, cas_imm),
            IrInst::new(IrOp::Fence, 0, 0, 0, 0),
            IrInst::new(IrOp::I64ToF64, 16, 0, 0, 0),
            IrInst::new(IrOp::FAdd64, 17, 16, 2, 0),
            IrInst::new(IrOp::FSub64, 17, 17, 2, 0),
            IrInst::new(IrOp::FMul64, 17, 17, 2, 0),
            IrInst::new(IrOp::FDiv64, 17, 17, 2, 0),
            IrInst::new(IrOp::FSqrt64, 17, 17, 0, 0),
            IrInst::new(IrOp::FCmpLt64, 18, 17, 2, 0),
            IrInst::new(IrOp::F64ToI64, 19, 17, 0, 0),
            IrInst::new(IrOp::Add, 20, 10, 13, 0),
            IrInst::new(IrOp::Add, 20, 20, 15, 0),
            IrInst::new(IrOp::Add, 20, 20, 18, 0),
            IrInst::new(IrOp::Add, 20, 20, 19, 0),
            IrInst::new(IrOp::Ret, 0, 20, 0, 0),
        ];

        let mut add_fn = |name: &str, pc: u32, rc: u32, body: Vec<IrInst>| {
            let off = m.insts.len() as u32;
            let cnt = body.len() as u32;
            m.func_names.push(name.into());
            m.funcs.push(IrFuncHeader {
                inst_offset: off,
                inst_count: cnt,
                reg_count: rc,
                param_count: pc,
            });
            m.insts.extend(body);
        };
        add_fn("fib_iter", 1, 7, f_fib);
        add_fn("fib_rec", 1, 9, f_rec);
        add_fn("mcu_full", 4, 21, f_full);

        let cpu_res = gpucxx_codegen::codegen_module_cpu(&m, TargetAbi::ArmThumb2M)
            .expect("CPU Thumb-2 codegen failed");
        let gpu_res = ctx
            .codegen_module_gpu(&m, TargetAbi::ArmThumb2M)
            .expect("GPU Thumb-2 codegen failed");

        assert_eq!(gpu_res.metas.len(), cpu_res.metas.len());
        for i in 0..cpu_res.metas.len() {
            let cm = cpu_res.metas[i];
            let gm = gpu_res.metas[i];
            assert_eq!(gm.status, 0, "GPU Thumb-2 func {} failed with status {}", m.func_names[i], gm.status);
            assert_eq!(
                gm.code_len, cm.code_len,
                "Thumb-2 code_len mismatch for {}",
                m.func_names[i]
            );
            let cbytes = &cpu_res.code[cm.code_offset as usize..(cm.code_offset + cm.code_len) as usize];
            let gbytes = &gpu_res.code[gm.code_offset as usize..(gm.code_offset + gm.code_len) as usize];
            assert_eq!(
                gbytes, cbytes,
                "GPU vs CPU Thumb-2 machine code mismatch for {}",
                m.func_names[i]
            );
        }

        // Verify relocations match (function-relative offset, symbol_idx, kind):
        //   2 intra-module Call relocs in fib_rec (0x8000_0001) + 2 relocs in mcu_full (GlobalAddr + CallExtern)
        assert_eq!(gpu_res.relocs.len(), cpu_res.relocs.len());
        assert_eq!(cpu_res.relocs.len(), 4);
        let rel_fn_offset = |res: &CodegenResult, abs_off: u32| -> (usize, u32) {
            for (fi, m) in res.metas.iter().enumerate() {
                if abs_off >= m.code_offset && abs_off < m.code_offset + m.code_len {
                    return (fi, abs_off - m.code_offset);
                }
            }
            panic!("reloc offset {abs_off} outside all function ranges");
        };
        for (gr, cr) in gpu_res.relocs.iter().zip(cpu_res.relocs.iter()) {
            assert_eq!(
                rel_fn_offset(&gpu_res, gr.code_offset),
                rel_fn_offset(&cpu_res, cr.code_offset)
            );
            assert_eq!(gr.symbol_idx, cr.symbol_idx);
            assert_eq!(gr.kind, cr.kind);
        }
    }
}

#[cfg(test)]
mod common_tests {
    use super::*;

    #[test]
    fn device_count_and_names_consistent() {
        let count = GpuCompilerContext::device_count();
        let names = GpuCompilerContext::device_names();
        assert_eq!(names.len(), count);
        for n in &names {
            assert!(!n.is_empty());
        }
    }

    #[test]
    fn try_new_on_device_rejects_negative_index() {
        let err = GpuCompilerContext::try_new_on_device(Path::new("nonexistent.fatbin"), -1)
            .err()
            .expect("expected error for negative device index");
        assert!(err.contains("negative"), "unexpected error: {err}");
    }
}
