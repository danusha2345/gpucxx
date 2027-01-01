//! Persistent Hot-VRAM CUDA compilation daemon (`gpucxxd` / `gpucxx daemon`)
//! and low-latency loopback TCP client for `gpucxx-cli`.
//!
//! Eliminates per-process CUDA driver initialization (`cuInit` + `cuCtxCreate` +
//! `cuModuleLoadData` of `gpucxx_kernels.fatbin`, ~40-80 ms per translation unit)
//! during multi-file CMake/Ninja/Make builds by keeping `Option<GpuCompilerContext>`
//! resident in VRAM on `127.0.0.1:<port>` (default `45901`).
//!
//! Binary loopback protocol (zero external dependencies):
//! - Request frame:
//!   `[magic: 4B "GCXD"][op: u8][payload_len: u32 LE][payload bytes]`
//!   - `op = 1` (`STATUS`): empty payload ->
//!     `[status: u8 (0=OK)][len: u32 LE][JSON bytes]`
//!   - `op = 2` (`STOP`): empty payload ->
//!     `[status: u8 (0=OK)][0u32 LE]` and graceful shutdown
//!   - `op = 3` (`COMPILE_IR`):
//!     `[abi: u8 (0=Win64, 1=SysV)][emit: u8 (0=COFF, 1=ELF)][opt: u8 (0/1)]`
//!     `[num_funcs: u32 LE][num_insts: u32 LE]`
//!     `[func_names: (len_u16 LE + utf8)...]`
//!     `[funcs: 16B IrFuncHeader LE...]`
//!     `[insts: 16B IrInst LE...]`
//!     `[optional v0.5+ tail:`
//!     `  num_externs: u32 LE, (len_u16 LE + utf8)...,`
//!     `  num_data: u32 LE, (name_len_u16 LE + name_utf8 + align_u32 LE + bytes_len_u32 LE + bytes)...]`
//!     -> on `status = 0`:
//!     `[0u8][backend_len: u16 LE][backend_utf8][codegen_ms: f64 LE][text_bytes: u32 LE][obj_len: u32 LE][obj_bytes]`
//!     -> on `status = 1`:
//!     `[1u8][err_len: u32 LE][err_utf8]`

//!   - `op = 4` (`CACHE_GET`):
//!     `[key: 16B u128 LE]` ->
//!     `[status: u8 (0=OK)][found: u8 (0/1)]` + if `found == 1`:
//!     `[obj_len: u32 LE][obj_bytes][dep_len: u32 LE][dep_bytes][meta_len: u32 LE][meta_bytes]`
//!   - `op = 5` (`CACHE_PUT`):
//!     `[key: 16B u128 LE][obj_len: u32 LE][obj_bytes][dep_len: u32 LE][dep_bytes][meta_len: u32 LE][meta_bytes]`
//!     -> `[status: u8 (0=OK)][0u32 LE]`

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
#[cfg(not(windows))]
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf32_arm_thumb2,
    write_elf64_x86_64,
};
use gpucxx_cuda::GpuCompilerContext;
use gpucxx_ir::{
    CodeReloc, CodegenFuncMeta, CodegenResult, DataReloc, DataSymbol, IrFuncHeader, IrInst,
    IrModule, IrOp, SymbolLinkage, TargetAbi,
};

use crate::{find_kernel_binary, format_gpu_device_label};
use crate::wrapper::json_escape;

/// Default loopback port for `gpucxx daemon`.
pub const DEFAULT_PORT: u16 = 45901;

const FRAME_MAGIC: [u8; 4] = *b"GCXD";
const L2_ENTRY_MAGIC: [u8; 4] = *b"GCL2";
const V06_LINKAGE_MAGIC: [u8; 4] = *b"GCV6";
const V08_DATA_RELOCS_MAGIC: [u8; 4] = *b"GCV8";
const OP_STATUS: u8 = 1;
const OP_STOP: u8 = 2;
const OP_COMPILE_IR: u8 = 3;
const OP_CACHE_GET: u8 = 4;
const OP_CACHE_PUT: u8 = 5;

const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;

/// Upper bound on single frame payload (256 MiB) to guard against corrupt frames.
const MAX_PAYLOAD_LEN: usize = 256 * 1024 * 1024;
/// Bounded L2 background persistence channel capacity.
const L2_CHANNEL_CAPACITY: usize = 4096;
/// Fast TCP probe timeout for `ensure_daemon_running`.
#[allow(dead_code)]
const AUTOSTART_PROBE_TIMEOUT: Duration = Duration::from_millis(40);
/// Maximum wait for a newly spawned daemon to begin accepting connections.
#[allow(dead_code)]
const AUTOSTART_WAIT_TIMEOUT: Duration = Duration::from_millis(800);
/// Poll interval while waiting for a newly spawned daemon to come up.
#[allow(dead_code)]
const AUTOSTART_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Stale lockfile age threshold for `ensure_daemon_running`.
#[allow(dead_code)]
const AUTOSTART_STALE_LOCK_AGE: Duration = Duration::from_secs(10);
/// Default idle timeout passed when auto-starting a background daemon.
#[allow(dead_code)]
const AUTOSTART_IDLE_TIMEOUT_SECS: u64 = 1800;
/// Bounded in-memory content-addressed `.obj`/`.o` cache limits.
const MAX_CACHE_ENTRIES: usize = 65_536;
const MIN_ADAPTIVE_CACHE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ADAPTIVE_CACHE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const FALLBACK_CACHE_BYTES: u64 = 256 * 1024 * 1024;
const MIN_ENV_CACHE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ENV_CACHE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// GPU micro-batch coalescing limits per worker launch.
const MAX_BATCH_JOBS: usize = 32;
const MAX_BATCH_INSTS: usize = 200_000;
/// Short TCP connect timeout so unreachable daemons fall back immediately.
const CLIENT_CONNECT_TIMEOUT: Duration = Duration::from_millis(150);
const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(30);
const SERVER_IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Default `127.0.0.1:45901` address string.
pub fn default_addr() -> String {
    format!("127.0.0.1:{DEFAULT_PORT}")
}

fn resolve_l2_cache_dir_from(
    enabled_env: Option<&str>,
    l2_dir_env: Option<&str>,
    cache_dir_env: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw) = enabled_env {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => return None,
            _ => {}
        }
    }
    if let Some(dir) = l2_dir_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(dir) = cache_dir_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    Some(std::env::temp_dir().join("gpucxx_l2_cache"))
}

/// Resolve the persistent L2 disk cache directory for `gpucxx` daemon:
/// - Disabled (`None`) if `GPUCXX_DAEMON_L2` is `"0"`, `"false"`, `"no"`, or `"off"`.
/// - Uses `GPUCXX_DAEMON_L2_DIR` or `GPUCXX_CACHE_DIR` if set and non-empty.
/// - Otherwise defaults to `<temp_dir>/gpucxx_l2_cache`.
pub fn resolve_l2_cache_dir() -> Option<PathBuf> {
    let enabled = std::env::var("GPUCXX_DAEMON_L2").ok();
    let l2_dir = std::env::var("GPUCXX_DAEMON_L2_DIR").ok();
    let cache_dir = std::env::var("GPUCXX_CACHE_DIR").ok();
    resolve_l2_cache_dir_from(enabled.as_deref(), l2_dir.as_deref(), cache_dir.as_deref())
}

/// Ensure a `gpucxx` daemon is listening on `addr`, spawning one in the background
/// if unreachable. Uses a non-blocking cross-process lockfile so parallel build
/// workers do not race to spawn duplicate daemons.
#[allow(dead_code)]
pub fn ensure_daemon_running(addr: &str) -> bool {
    let Some(sock_addr) = addr.to_socket_addrs().ok().and_then(|mut it| it.next()) else {
        return false;
    };

    if TcpStream::connect_timeout(&sock_addr, AUTOSTART_PROBE_TIMEOUT).is_ok() {
        return true;
    }

    let port = sock_addr.port();
    let lock_path = std::env::temp_dir().join(format!("gpucxx_daemon_{port}.lock"));

    let mut is_lock_owner = false;
    let open_lock = || {
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&lock_path)
    };

    let lock_file = match open_lock() {
        Ok(f) => Some(f),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            let stale = std::fs::metadata(&lock_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > AUTOSTART_STALE_LOCK_AGE);
            if stale {
                let _ = std::fs::remove_file(&lock_path);
                open_lock().ok()
            } else {
                None
            }
        }
        Err(_) => None,
    };

    if let Some(mut f) = lock_file {
        is_lock_owner = true;
        let _ = writeln!(f, "{}", std::process::id());
        drop(f);

        if let Ok(exe) = std::env::current_exe() {
            spawn_detached_daemon(&exe, port, AUTOSTART_IDLE_TIMEOUT_SECS);
        }
    }

    let deadline = Instant::now() + AUTOSTART_WAIT_TIMEOUT;
    let mut reachable = false;
    while Instant::now() < deadline {
        if TcpStream::connect_timeout(&sock_addr, AUTOSTART_PROBE_TIMEOUT).is_ok() {
            reachable = true;
            break;
        }
        thread::sleep(AUTOSTART_POLL_INTERVAL);
    }
    if !reachable {
        reachable = TcpStream::connect_timeout(&sock_addr, AUTOSTART_PROBE_TIMEOUT).is_ok();
    }

    if is_lock_owner {
        let _ = std::fs::remove_file(&lock_path);
    }

    reachable
}

/// Spawn `gpucxx daemon start --port <port> --idle-timeout <secs>` as a fully
/// detached background process that inherits ZERO parent handles (prevents
/// Ninja `.ninja_log` locks, PowerShell pipeline hangs, and SSH session hangs).
#[cfg(windows)]
fn spawn_detached_daemon(exe: &Path, port: u16, idle_timeout_secs: u64) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        lp_reserved: *mut u16,
        lp_desktop: *mut u16,
        lp_title: *mut u16,
        dw_x: u32,
        dw_y: u32,
        dw_x_size: u32,
        dw_y_size: u32,
        dw_x_count_chars: u32,
        dw_y_count_chars: u32,
        dw_fill_attribute: u32,
        dw_flags: u32,
        w_show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        h_std_input: isize,
        h_std_output: isize,
        h_std_error: isize,
    }

    #[repr(C)]
    struct ProcessInformation {
        h_process: isize,
        h_thread: isize,
        dw_process_id: u32,
        dw_thread_id: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateProcessW(
            lp_application_name: *const u16,
            lp_command_line: *mut u16,
            lp_process_attributes: *mut core::ffi::c_void,
            lp_thread_attributes: *mut core::ffi::c_void,
            b_inherit_handles: i32,
            dw_creation_flags: u32,
            lp_environment: *mut core::ffi::c_void,
            lp_current_directory: *const u16,
            lp_startup_info: *const StartupInfoW,
            lp_process_information: *mut ProcessInformation,
        ) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let cmdline = format!(
        "\"{}\" daemon start --port {} --idle-timeout {}",
        exe.display(),
        port,
        idle_timeout_secs
    );
    let mut cmd_wide: Vec<u16> = OsStr::new(&cmdline).encode_wide().chain(Some(0)).collect();
    let app_wide: Vec<u16> = exe.as_os_str().encode_wide().chain(Some(0)).collect();

    let si = StartupInfoW {
        cb: std::mem::size_of::<StartupInfoW>() as u32,
        lp_reserved: ptr::null_mut(),
        lp_desktop: ptr::null_mut(),
        lp_title: ptr::null_mut(),
        dw_x: 0,
        dw_y: 0,
        dw_x_size: 0,
        dw_y_size: 0,
        dw_x_count_chars: 0,
        dw_y_count_chars: 0,
        dw_fill_attribute: 0,
        dw_flags: 0,
        w_show_window: 0,
        cb_reserved2: 0,
        lp_reserved2: ptr::null_mut(),
        h_std_input: 0,
        h_std_output: 0,
        h_std_error: 0,
    };
    let mut pi = ProcessInformation {
        h_process: 0,
        h_thread: 0,
        dw_process_id: 0,
        dw_thread_id: 0,
    };

    let ok = unsafe {
        CreateProcessW(
            app_wide.as_ptr(),
            cmd_wide.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            0, // bInheritHandles = FALSE (CRITICAL: inherit ZERO parent handles!)
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
            ptr::null_mut(),
            ptr::null(),
            &si,
            &mut pi,
        )
    };
    if ok != 0 {
        unsafe {
            if pi.h_thread != 0 {
                CloseHandle(pi.h_thread);
            }
            if pi.h_process != 0 {
                CloseHandle(pi.h_process);
            }
        }
    }
}

#[cfg(not(windows))]
fn spawn_detached_daemon(exe: &Path, port: u16, idle_timeout_secs: u64) {
    let _ = Command::new(exe)
        .args([
            "daemon",
            "start",
            "--port",
            &port.to_string(),
            "--idle-timeout",
            &idle_timeout_secs.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Detect currently available physical RAM in bytes from the host OS
/// (zero external crate dependencies).
#[cfg(windows)]
pub fn detect_available_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms as *mut MemoryStatusEx) };
    if ok != 0 {
        Some(ms.ull_avail_phys)
    } else {
        None
    }
}

/// Detect currently available physical RAM in bytes from `/proc/meminfo` on Linux.
#[cfg(target_os = "linux")]
pub fn detect_available_ram_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Fallback available-RAM detector on other platforms.
#[cfg(not(any(windows, target_os = "linux")))]
pub fn detect_available_ram_bytes() -> Option<u64> {
    None
}

fn compute_adaptive_cache_budget_bytes_from(
    env_mb: Option<&str>,
    avail_ram: Option<u64>,
) -> usize {
    if let Some(raw) = env_mb {
        if let Ok(mb) = raw.trim().parse::<u64>() {
            let bytes = mb
                .saturating_mul(1024 * 1024)
                .clamp(MIN_ENV_CACHE_BYTES, MAX_ENV_CACHE_BYTES);
            return usize::try_from(bytes).unwrap_or(usize::MAX);
        }
    }
    let bytes = match avail_ram {
        Some(avail) => (avail / 4).clamp(MIN_ADAPTIVE_CACHE_BYTES, MAX_ADAPTIVE_CACHE_BYTES),
        None => FALLBACK_CACHE_BYTES,
    };
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// Compute the adaptive in-memory object cache byte budget:
/// - If `GPUCXX_DAEMON_CACHE_MB` is set and parses as `u64` (in MiB), clamps
///   `mb * 1024 * 1024` to `[16 MiB, 16 GiB]`.
/// - Otherwise takes 25% of `detect_available_ram_bytes()`, clamped to
///   `[128 MiB, 8 GiB]` (falling back to `256 MiB` if OS query fails).
pub fn compute_adaptive_cache_budget_bytes() -> usize {
    let env_mb = std::env::var("GPUCXX_DAEMON_CACHE_MB").ok();
    compute_adaptive_cache_budget_bytes_from(env_mb.as_deref(), detect_available_ram_bytes())
}

/// Resolve the `GPUCXX_DAEMON` environment variable into a `host:port` address.
///
/// - Unset, empty, `0`, `false`, `no`, `off` -> `None`
/// - `1`, `true`, `yes`, `on`, `auto` -> `Some("127.0.0.1:45901")`
/// - Bare port number (e.g. `45905`) -> `Some("127.0.0.1:45905")`
/// - Explicit `host:port` (e.g. `127.0.0.1:45905`) -> `Some("127.0.0.1:45905")`
pub fn resolve_daemon_addr(env_val: Option<&str>) -> Option<String> {
    let raw = env_val?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "false" | "no" | "off" => None,
        "1" | "true" | "yes" | "on" | "auto" => Some(default_addr()),
        _ => {
            if let Ok(port) = raw.parse::<u16>() {
                Some(format!("127.0.0.1:{port}"))
            } else if raw.starts_with(':') {
                Some(format!("127.0.0.1{raw}"))
            } else {
                Some(raw.to_string())
            }
        }
    }
}

/// Result returned by `daemon_compile_ir` on a successful compile RPC.
#[derive(Debug, Clone)]
pub struct DaemonCompileReply {
    pub backend: String,
    pub codegen_ms: f64,
    pub text_bytes: u32,
    pub obj_bytes: Vec<u8>,
}

struct DaemonStats {
    started_at: Instant,
    last_activity_ms: AtomicU64,
    requests: AtomicU64,
    funcs_compiled: AtomicU64,
    text_bytes: AtomicU64,
    cache_hits: AtomicU64,
    l2_hits: AtomicU64,
    l2_writes: AtomicU64,
    batches_coalesced: AtomicU64,
    stopping: AtomicBool,
}

impl DaemonStats {
    fn new() -> Self {
        Self {
            started_at: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            funcs_compiled: AtomicU64::new(0),
            text_bytes: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            l2_hits: AtomicU64::new(0),
            l2_writes: AtomicU64::new(0),
            batches_coalesced: AtomicU64::new(0),
            stopping: AtomicBool::new(false),
        }
    }

    fn touch_activity(&self) {
        let elapsed_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_activity_ms.store(elapsed_ms, Ordering::Relaxed);
    }

    fn idle_elapsed_ms(&self) -> u64 {
        let now_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let last_ms = self.last_activity_ms.load(Ordering::Relaxed);
        now_ms.saturating_sub(last_ms)
    }

    fn status_json(
        &self,
        backend: &str,
        device: &str,
        gpus: usize,
        cache_budget_mb: u64,
        cache_used_bytes: u64,
        idle_timeout_s: u64,
    ) -> String {
        let uptime_s = self.started_at.elapsed().as_secs_f64();
        let requests = self.requests.load(Ordering::Relaxed);
        let funcs_compiled = self.funcs_compiled.load(Ordering::Relaxed);
        let text_bytes = self.text_bytes.load(Ordering::Relaxed);
        let cache_hits = self.cache_hits.load(Ordering::Relaxed);
        let l2_hits = self.l2_hits.load(Ordering::Relaxed);
        let l2_writes = self.l2_writes.load(Ordering::Relaxed);
        let batches_coalesced = self.batches_coalesced.load(Ordering::Relaxed);
        format!(
            "{{\"version\":\"{}\",\"backend\":\"{}\",\"device\":\"{}\",\"gpus\":{},\"uptime_s\":{:.3},\"requests\":{},\"funcs_compiled\":{},\"text_bytes\":{},\"cache_hits\":{},\"batches_coalesced\":{},\"cache_budget_mb\":{},\"cache_used_bytes\":{},\"l2_hits\":{},\"l2_writes\":{},\"idle_timeout_s\":{}}}",
            json_escape(env!("CARGO_PKG_VERSION")),
            json_escape(backend),
            json_escape(device),
            gpus,
            uptime_s,
            requests,
            funcs_compiled,
            text_bytes,
            cache_hits,
            batches_coalesced,
            cache_budget_mb,
            cache_used_bytes,
            l2_hits,
            l2_writes,
            idle_timeout_s
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    h1: u64,
    h2: u64,
    len: usize,
}

#[derive(Clone)]
struct CachedObject {
    backend_label: String,
    text_bytes: u32,
    compiled_funcs: u64,
    obj_bytes: Vec<u8>,
}

/// Thread-safe bounded content-addressed `.obj`/`.o` cache (FIFO eviction,
/// capped at `MAX_CACHE_ENTRIES` entries and adaptive `max_bytes` total bytes).
struct ObjCache {
    map: HashMap<CacheKey, CachedObject>,
    order: VecDeque<CacheKey>,
    total_bytes: usize,
    max_bytes: usize,
}

impl ObjCache {
    fn with_budget(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, key: &CacheKey) -> Option<CachedObject> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: CacheKey, value: CachedObject) {
        let entry_bytes = value.obj_bytes.len();
        if entry_bytes > self.max_bytes {
            return;
        }
        if self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= MAX_CACHE_ENTRIES
            || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes
        {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.map.remove(&evict_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.obj_bytes.len());
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.map.insert(key, value);
        self.order.push_back(key);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RawCacheEntry {
    obj_bytes: Vec<u8>,
    dep_bytes: Vec<u8>,
    meta_bytes: Vec<u8>,
}

impl RawCacheEntry {
    fn byte_len(&self) -> usize {
        self.obj_bytes.len() + self.dep_bytes.len() + self.meta_bytes.len()
    }
}

static L2_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn l2_entry_path(l2_dir: &Path, key: u128) -> (PathBuf, PathBuf) {
    let key_hex = format!("{key:032x}");
    let shard_dir = l2_dir.join(&key_hex[..2]);
    let file_path = shard_dir.join(format!("{key_hex}.gcl2"));
    (shard_dir, file_path)
}

fn encode_l2_entry(entry: &RawCacheEntry) -> Result<Vec<u8>, String> {
    let obj_len = u32::try_from(entry.obj_bytes.len())
        .map_err(|_| "L2 entry obj_bytes exceeds u32::MAX".to_string())?;
    let dep_len = u32::try_from(entry.dep_bytes.len())
        .map_err(|_| "L2 entry dep_bytes exceeds u32::MAX".to_string())?;
    let meta_len = u32::try_from(entry.meta_bytes.len())
        .map_err(|_| "L2 entry meta_bytes exceeds u32::MAX".to_string())?;

    let total_len = 16usize
        .saturating_add(entry.obj_bytes.len())
        .saturating_add(entry.dep_bytes.len())
        .saturating_add(entry.meta_bytes.len());
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&L2_ENTRY_MAGIC);
    buf.extend_from_slice(&obj_len.to_le_bytes());
    buf.extend_from_slice(&dep_len.to_le_bytes());
    buf.extend_from_slice(&meta_len.to_le_bytes());
    buf.extend_from_slice(&entry.obj_bytes);
    buf.extend_from_slice(&entry.dep_bytes);
    buf.extend_from_slice(&entry.meta_bytes);
    Ok(buf)
}

fn decode_l2_entry(data: &[u8]) -> Result<RawCacheEntry, String> {
    if data.len() < 16 {
        return Err(format!(
            "truncated L2 entry ({} bytes, expected >= 16)",
            data.len()
        ));
    }
    if data[0..4] != L2_ENTRY_MAGIC {
        return Err("invalid L2 entry magic (expected GCL2)".to_string());
    }
    let obj_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let dep_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let meta_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;

    let expected_len = 16usize
        .checked_add(obj_len)
        .and_then(|v| v.checked_add(dep_len))
        .and_then(|v| v.checked_add(meta_len))
        .ok_or_else(|| "L2 entry length overflow".to_string())?;
    if expected_len != data.len() {
        return Err(format!(
            "L2 entry length mismatch: expected {expected_len} bytes, got {}",
            data.len()
        ));
    }

    let obj_start = 16;
    let dep_start = obj_start + obj_len;
    let meta_start = dep_start + dep_len;
    Ok(RawCacheEntry {
        obj_bytes: data[obj_start..dep_start].to_vec(),
        dep_bytes: data[dep_start..meta_start].to_vec(),
        meta_bytes: data[meta_start..expected_len].to_vec(),
    })
}

fn write_l2_entry_atomic(l2_dir: &Path, key: u128, entry: &RawCacheEntry) -> Result<(), String> {
    let (shard_dir, final_path) = l2_entry_path(l2_dir, key);
    std::fs::create_dir_all(&shard_dir)
        .map_err(|e| format!("failed to create L2 shard dir `{}`: {e}", shard_dir.display()))?;
    let encoded = encode_l2_entry(entry)?;

    let seq = L2_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = shard_dir.join(format!("{key:032x}.{}.{seq}.tmp", std::process::id()));
    let write_res = std::fs::File::create(&tmp_path).and_then(|mut f| {
        f.write_all(&encoded)?;
        f.flush()
    });
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write L2 temp file `{}`: {e}", tmp_path.display()));
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to rename L2 temp file to `{}`: {e}",
            final_path.display()
        ));
    }
    Ok(())
}

fn read_l2_entry(l2_dir: &Path, key: u128) -> Option<RawCacheEntry> {
    let (_, path) = l2_entry_path(l2_dir, key);
    let data = std::fs::read(&path).ok()?;
    decode_l2_entry(&data).ok()
}

/// Thread-safe bounded RAM-first object cache for `OP_CACHE_GET` / `OP_CACHE_PUT`
/// (FIFO eviction, capped at `MAX_CACHE_ENTRIES` entries and adaptive `max_bytes`).
struct RawObjCache {
    map: HashMap<u128, RawCacheEntry>,
    order: VecDeque<u128>,
    total_bytes: usize,
    max_bytes: usize,
}

impl RawObjCache {
    fn with_budget(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, key: u128) -> Option<RawCacheEntry> {
        self.map.get(&key).cloned()
    }

    fn insert(&mut self, key: u128, entry: RawCacheEntry) {
        let entry_bytes = entry.byte_len();
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(prev) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.byte_len());
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.map.len() >= MAX_CACHE_ENTRIES
            || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes
        {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.map.remove(&evict_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len());
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.map.insert(key, entry);
        self.order.push_back(key);
    }
}

/// Dual-seed 128-bit FNV-1a hash + payload length for content-addressed caching
/// (zero external crate dependencies). The `OP_COMPILE_IR` payload begins with
/// `(abi, emit_elf, optimize)` followed by the entire serialized `IrModule`.
fn compute_payload_cache_key(payload: &[u8]) -> CacheKey {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ ((payload.len() as u64).rotate_left(17));
    for (idx, &b) in payload.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(FNV_PRIME);
        h2 ^= (b as u64).wrapping_add((idx as u64) & 0xFF);
        h2 = h2.wrapping_mul(FNV_PRIME).rotate_left(5);
    }
    CacheKey {
        h1,
        h2,
        len: payload.len(),
    }
}

#[derive(Debug, Clone, Copy)]
struct BatchJobSlice {
    func_base: usize,
    func_count: usize,
    extern_base: u32,
}

/// Concatenate multiple `IrModule`s into a single combined `IrModule` for a single
/// coalesced GPU kernel launch (shifting `inst_offset`, remapping `IrOp::Call`
/// targets by per-job `func_base`, and remapping `CallExtern`/`GlobalAddr`
/// `symbol_idx` into disjoint ranges of `combined.extern_symbols`).
fn coalesce_ir_batch(modules: &[&IrModule]) -> (IrModule, Vec<BatchJobSlice>) {
    let total_funcs: usize = modules.iter().map(|m| m.funcs.len()).sum();
    let total_insts: usize = modules.iter().map(|m| m.insts.len()).sum();
    let total_externs: usize = modules.iter().map(|m| m.extern_symbols.len()).sum();

    let mut combined = IrModule {
        func_names: Vec::with_capacity(total_funcs),
        func_linkages: Vec::with_capacity(total_funcs),
        funcs: Vec::with_capacity(total_funcs),
        insts: Vec::with_capacity(total_insts),
        extern_symbols: Vec::with_capacity(total_externs),
        data_symbols: Vec::new(),
    };
    let mut slices = Vec::with_capacity(modules.len());

    let call_op = IrOp::Call as u16;
    let call_extern_op = IrOp::CallExtern as u16;
    let global_addr_op = IrOp::GlobalAddr as u16;

    for m in modules {
        let func_base = combined.funcs.len();
        let inst_base = combined.insts.len() as u32;
        let extern_base = combined.extern_symbols.len() as u32;

        combined.func_names.extend(m.func_names.iter().cloned());
        for f_idx in 0..m.funcs.len() {
            let lk = m
                .func_linkages
                .get(f_idx)
                .copied()
                .unwrap_or(SymbolLinkage::External);
            combined.func_linkages.push(lk);
        }

        for f in &m.funcs {
            combined.funcs.push(IrFuncHeader {
                inst_offset: f.inst_offset + inst_base,
                inst_count: f.inst_count,
                reg_count: f.reg_count,
                param_count: f.param_count,
            });
        }

        for inst in &m.insts {
            let mut remapped = *inst;
            if remapped.op == call_op {
                remapped.imm += func_base as i64;
            } else if remapped.op == call_extern_op || remapped.op == global_addr_op {
                remapped.imm += extern_base as i64;
            }
            combined.insts.push(remapped);
        }

        combined
            .extern_symbols
            .extend(m.extern_symbols.iter().cloned());

        slices.push(BatchJobSlice {
            func_base,
            func_count: m.funcs.len(),
            extern_base,
        });
    }

    (combined, slices)
}

/// Slice a coalesced `CodegenResult` cleanly back into one `CodegenResult` per
/// original `IrModule` in the batch, preserving exact per-job `code`, `metas`,
/// `relocs`, `func_names`, `func_linkages`, `extern_symbols`, and `data_symbols`.
fn split_codegen_batch(
    combined: &CodegenResult,
    slices: &[BatchJobSlice],
    orig_modules: &[&IrModule],
) -> Vec<CodegenResult> {
    let mut results = Vec::with_capacity(slices.len());

    for (slice, orig) in slices.iter().zip(orig_modules.iter()) {
        let f_start = slice.func_base;
        let f_end = f_start + slice.func_count;
        let job_metas_raw = &combined.metas[f_start..f_end];

        let mut min_off = u32::MAX;
        let mut max_end = 0u32;
        for m in job_metas_raw {
            if m.code_len > 0 {
                min_off = min_off.min(m.code_offset);
                max_end = max_end.max(m.code_offset.saturating_add(m.code_len));
            }
        }

        let (code, base_off) = if min_off <= max_end && max_end as usize <= combined.code.len() {
            (combined.code[min_off as usize..max_end as usize].to_vec(), min_off)
        } else {
            (Vec::new(), 0)
        };

        let metas: Vec<CodegenFuncMeta> = job_metas_raw
            .iter()
            .map(|m| CodegenFuncMeta {
                code_offset: if m.code_len > 0 {
                    m.code_offset - base_off
                } else {
                    0
                },
                code_len: m.code_len,
                status: m.status,
                reserved: m.reserved,
            })
            .collect();

        let extern_end = slice.extern_base.saturating_add(orig.extern_symbols.len() as u32);
        let relocs: Vec<CodeReloc> = if min_off <= max_end {
            combined
                .relocs
                .iter()
                .filter_map(|r| {
                    if r.code_offset < min_off || r.code_offset >= max_end {
                        return None;
                    }
                    if combined.abi == TargetAbi::ArmThumb2M && (r.symbol_idx & 0x8000_0000) != 0 {
                        let target_func = (r.symbol_idx & 0x7FFF_FFFF) as usize;
                        if target_func >= f_start && target_func < f_end {
                            return Some(CodeReloc {
                                code_offset: r.code_offset - base_off,
                                symbol_idx: 0x8000_0000 | ((target_func - f_start) as u32),
                                kind: r.kind,
                            });
                        }
                        return None;
                    }
                    if r.symbol_idx >= slice.extern_base && r.symbol_idx < extern_end {
                        Some(CodeReloc {
                            code_offset: r.code_offset - base_off,
                            symbol_idx: r.symbol_idx - slice.extern_base,
                            kind: r.kind,
                        })
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        results.push(CodegenResult {
            abi: combined.abi,
            func_names: orig.func_names.clone(),
            func_linkages: orig.func_linkages.clone(),
            metas,
            code,
            extern_symbols: orig.extern_symbols.clone(),
            data_symbols: orig.data_symbols.clone(),
            relocs,
        });
    }

    results
}

struct GpuCompileJob {
    module: IrModule,
    abi: TargetAbi,
    reply_tx: mpsc::Sender<Result<(CodegenResult, f64), String>>,
}

struct DaemonState {
    workers: Vec<Mutex<mpsc::Sender<GpuCompileJob>>>,
    next_worker: AtomicUsize,
    num_gpus: usize,
    backend_kind: String,
    device_name: String,
    backend_label: String,
    wake_addr: SocketAddr,
    idle_timeout_secs: u64,
    l2_dir: Option<PathBuf>,
    l2_tx: Option<Mutex<mpsc::SyncSender<(u128, RawCacheEntry)>>>,
    stats: Arc<DaemonStats>,
    cache_budget_bytes: usize,
    obj_cache: Mutex<ObjCache>,
    raw_cache: Mutex<RawObjCache>,
    in_flight: (Mutex<usize>, Condvar),
}

struct InFlightGuard {
    state: Arc<DaemonState>,
}

impl InFlightGuard {
    fn acquire(state: Arc<DaemonState>) -> Self {
        let (lock, _) = &state.in_flight;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        drop(count);
        Self { state }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &self.state.in_flight;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cvar.notify_all();
        }
    }
}

/// Handle to a running background `gpucxx` daemon thread (bound on `127.0.0.1:<port>`
/// or ephemeral `127.0.0.1:0`).
pub struct DaemonServer {
    addr: SocketAddr,
    backend_label: String,
    handle: JoinHandle<Result<(), String>>,
}

impl DaemonServer {
    /// Bind `bind_addr`, initialize persistent CUDA contexts on all detected GPUs
    /// (falling back cleanly to CPU if no CUDA GPU or kernel binary is present),
    /// and begin serving requests.
    #[allow(dead_code)]
    pub fn bind(bind_addr: &str) -> Result<Self, String> {
        Self::bind_with_options(bind_addr, None, 0, resolve_l2_cache_dir())
    }

    /// Bind `bind_addr` with an optional cap (`max_gpus`) on the number of CUDA GPU
    /// worker threads to initialize. When `max_gpus` is `None`, all detected CUDA
    /// devices are used.
    #[allow(dead_code)]
    pub fn bind_with_gpus(bind_addr: &str, max_gpus: Option<usize>) -> Result<Self, String> {
        Self::bind_with_options(bind_addr, max_gpus, 0, resolve_l2_cache_dir())
    }

    /// Bind `bind_addr` with explicit GPU cap, idle auto-shutdown timeout
    /// (`0` = never auto-shutdown), and optional persistent L2 disk cache directory.
    pub fn bind_with_options(
        bind_addr: &str,
        max_gpus: Option<usize>,
        idle_timeout_secs: u64,
        l2_dir: Option<PathBuf>,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| format!("failed to bind daemon on `{bind_addr}`: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query daemon local_addr: {e}"))?;

        let (ready_tx, ready_rx) = mpsc::channel::<String>();
        let handle = thread::Builder::new()
            .name("gpucxxd".to_string())
            .spawn(move || serve_loop(listener, max_gpus, idle_timeout_secs, l2_dir, ready_tx))
            .map_err(|e| format!("failed to spawn daemon thread: {e}"))?;

        let backend_label = ready_rx
            .recv()
            .map_err(|_| "daemon thread terminated before completing initialization".to_string())?;

        Ok(Self {
            addr,
            backend_label,
            handle,
        })
    }

    /// Actual bound socket address (useful when binding `127.0.0.1:0`).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Human-readable backend label (`gpu (<device>)` or `cpu`).
    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Wait for the daemon thread to exit (after `daemon_stop` or fatal socket error).
    pub fn join(self) -> Result<(), String> {
        match self.handle.join() {
            Ok(res) => res,
            Err(_) => Err("daemon thread panicked".to_string()),
        }
    }
}

/// Start the persistent hot-VRAM compilation daemon in the foreground on `bind_addr`.
#[allow(dead_code)]
pub fn run_daemon(bind_addr: &str) -> Result<(), String> {
    run_daemon_with_gpus(bind_addr, None)
}

/// Start the persistent hot-VRAM compilation daemon in the foreground on `bind_addr`
/// using up to `max_gpus` CUDA devices (`None` = all detected GPUs).
#[allow(dead_code)]
pub fn run_daemon_with_gpus(bind_addr: &str, max_gpus: Option<usize>) -> Result<(), String> {
    run_daemon_with_options(bind_addr, max_gpus, 0, resolve_l2_cache_dir())
}

/// Start the persistent hot-VRAM compilation daemon in the foreground on `addr`
/// with explicit GPU cap, idle auto-shutdown timeout (`0` = never auto-shutdown),
/// and optional persistent L2 disk cache directory.
pub fn run_daemon_with_options(
    addr: &str,
    max_gpus: Option<usize>,
    idle_timeout_secs: u64,
    l2_dir: Option<PathBuf>,
) -> Result<(), String> {
    let server = DaemonServer::bind_with_options(addr, max_gpus, idle_timeout_secs, l2_dir)?;
    println!(
        "gpucxx daemon v{} listening on {} | backend={}",
        env!("CARGO_PKG_VERSION"),
        server.addr(),
        server.backend_label()
    );
    server.join()
}

fn spawn_gpu_workers(
    kernel_path: &PathBuf,
    target_gpus: usize,
    stats: &Arc<DaemonStats>,
) -> (
    Vec<Mutex<mpsc::Sender<GpuCompileJob>>>,
    Vec<String>,
    Vec<JoinHandle<()>>,
) {
    let mut pending = Vec::with_capacity(target_gpus);
    for dev_idx in 0..target_gpus {
        let (job_tx, job_rx) = mpsc::channel::<GpuCompileJob>();
        let (init_tx, init_rx) = mpsc::channel::<Result<String, String>>();
        let kp = kernel_path.clone();
        let stats_clone = Arc::clone(stats);
        let spawn_res = thread::Builder::new()
            .name(format!("gpucxxd-gpu-{dev_idx}"))
            .spawn(move || {
                // Create and own the CUDA context exclusively on this dedicated OS thread.
                let ctx = match GpuCompilerContext::try_new_on_device(&kp, dev_idx as i32) {
                    Ok(c) => {
                        let _ = init_tx.send(Ok(c.device_name.clone()));
                        c
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                gpu_worker_loop(&ctx, &job_rx, &stats_clone);
            });

        if let Ok(handle) = spawn_res {
            pending.push((init_rx, job_tx, handle));
        }
    }

    let mut worker_txs = Vec::with_capacity(pending.len());
    let mut device_names = Vec::with_capacity(pending.len());
    let mut worker_handles = Vec::with_capacity(pending.len());

    for (init_rx, job_tx, handle) in pending {
        match init_rx.recv() {
            Ok(Ok(name)) => {
                worker_txs.push(Mutex::new(job_tx));
                device_names.push(name);
                worker_handles.push(handle);
            }
            _ => {
                drop(job_tx);
                let _ = handle.join();
            }
        }
    }

    (worker_txs, device_names, worker_handles)
}

fn gpu_worker_loop(
    ctx: &GpuCompilerContext,
    job_rx: &mpsc::Receiver<GpuCompileJob>,
    stats: &DaemonStats,
) {
    let mut pending_next: Option<GpuCompileJob> = None;

    loop {
        let first = match pending_next.take() {
            Some(job) => job,
            None => match job_rx.recv() {
                Ok(job) => job,
                Err(_) => break,
            },
        };

        let batch_abi = first.abi;
        let mut total_insts = first.module.insts.len();
        let mut batch = vec![first];

        // Drain any already-queued jobs matching `batch_abi` up to MAX_BATCH_JOBS / MAX_BATCH_INSTS.
        while batch.len() < MAX_BATCH_JOBS {
            match job_rx.try_recv() {
                Ok(next_job) => {
                    let next_insts = next_job.module.insts.len();
                    if next_job.abi == batch_abi
                        && total_insts.saturating_add(next_insts) <= MAX_BATCH_INSTS
                    {
                        total_insts += next_insts;
                        batch.push(next_job);
                    } else {
                        pending_next = Some(next_job);
                        break;
                    }
                }
                Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected) => break,
            }
        }

        if batch.len() == 1 {
            let job = batch.pop().unwrap();
            let t_cg = Instant::now();
            let res = ctx.codegen_module_gpu(&job.module, job.abi);
            let codegen_ms = t_cg.elapsed().as_secs_f64() * 1000.0;
            let _ = job.reply_tx.send(res.map(|r| (r, codegen_ms)));
        } else {
            let mod_refs: Vec<&IrModule> = batch.iter().map(|j| &j.module).collect();
            let (combined, slices) = coalesce_ir_batch(&mod_refs);
            let t_cg = Instant::now();
            let res = ctx.codegen_module_gpu(&combined, batch_abi);
            let codegen_ms = t_cg.elapsed().as_secs_f64() * 1000.0;

            match res {
                Ok(combined_res) => {
                    stats.batches_coalesced.fetch_add(1, Ordering::Relaxed);
                    let per_job_ms = codegen_ms / (batch.len() as f64);
                    let split = split_codegen_batch(&combined_res, &slices, &mod_refs);
                    for (job, job_res) in batch.into_iter().zip(split.into_iter()) {
                        let _ = job.reply_tx.send(Ok((job_res, per_job_ms)));
                    }
                }
                Err(err) => {
                    for job in batch {
                        let _ = job.reply_tx.send(Err(err.clone()));
                    }
                }
            }
        }
    }
}

fn compute_wake_addr(local_addr: SocketAddr) -> SocketAddr {
    if local_addr.ip().is_unspecified() {
        match local_addr {
            SocketAddr::V4(v4) => SocketAddr::from(([127, 0, 0, 1], v4.port())),
            SocketAddr::V6(v6) => SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], v6.port())),
        }
    } else {
        local_addr
    }
}

fn serve_loop(
    listener: TcpListener,
    max_gpus: Option<usize>,
    idle_timeout_secs: u64,
    l2_dir: Option<PathBuf>,
    ready_tx: mpsc::Sender<String>,
) -> Result<(), String> {
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to query daemon local_addr: {e}"))?;
    let wake_addr = compute_wake_addr(local_addr);

    if idle_timeout_secs > 0 {
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set daemon listener nonblocking: {e}"))?;
    }

    let stats = Arc::new(DaemonStats::new());

    let (workers, device_names, worker_handles) = match find_kernel_binary() {
        Some(kp) => {
            let detected = GpuCompilerContext::device_count();
            let target_gpus = if detected > 0 {
                match max_gpus {
                    Some(limit) => limit.clamp(1, detected),
                    None => detected,
                }
            } else {
                0
            };
            if target_gpus > 0 {
                spawn_gpu_workers(&kp, target_gpus, &stats)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    let (l2_tx, l2_handle) = if let Some(ref dir) = l2_dir {
        let (tx, rx) = mpsc::sync_channel::<(u128, RawCacheEntry)>(L2_CHANNEL_CAPACITY);
        let dir_clone = dir.clone();
        let stats_clone = Arc::clone(&stats);
        let handle = thread::Builder::new()
            .name("gpucxxd-l2".to_string())
            .spawn(move || {
                while let Ok((key, entry)) = rx.recv() {
                    if write_l2_entry_atomic(&dir_clone, key, &entry).is_ok() {
                        stats_clone.l2_writes.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
            .ok();
        if handle.is_some() {
            (Some(Mutex::new(tx)), handle)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let num_gpus = workers.len();
    let (backend_kind, device_name, backend_label) = if num_gpus > 0 {
        let dev_label = format_gpu_device_label(&device_names);
        (
            "gpu".to_string(),
            dev_label.clone(),
            format!("gpu ({dev_label})"),
        )
    } else {
        ("cpu".to_string(), "cpu".to_string(), "cpu".to_string())
    };

    let cache_budget_bytes = compute_adaptive_cache_budget_bytes();
    let state = Arc::new(DaemonState {
        workers,
        next_worker: AtomicUsize::new(0),
        num_gpus,
        backend_kind,
        device_name,
        backend_label: backend_label.clone(),
        wake_addr,
        idle_timeout_secs,
        l2_dir,
        l2_tx,
        stats,
        cache_budget_bytes,
        obj_cache: Mutex::new(ObjCache::with_budget(cache_budget_bytes)),
        raw_cache: Mutex::new(RawObjCache::with_budget(cache_budget_bytes)),
        in_flight: (Mutex::new(0), Condvar::new()),
    });

    state.stats.touch_activity();
    let _ = ready_tx.send(backend_label);

    let idle_timeout_ms = idle_timeout_secs.saturating_mul(1000);
    loop {
        if state.stats.stopping.load(Ordering::Acquire) {
            break;
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                if state.stats.stopping.load(Ordering::Acquire) {
                    break;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(SERVER_IO_TIMEOUT));
                let _ = stream.set_write_timeout(Some(SERVER_IO_TIMEOUT));

                let guard = InFlightGuard::acquire(Arc::clone(&state));
                let st_clone = Arc::clone(&state);
                if let Err(e) = thread::Builder::new()
                    .name("gpucxxd-conn".to_string())
                    .spawn(move || {
                        let _guard = guard;
                        if let Err(err) = handle_connection(&mut stream, &st_clone) {
                            eprintln!("[gpucxxd] request error: {err}");
                        }
                    })
                {
                    eprintln!("[gpucxxd] failed to spawn connection handler thread: {e}");
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if idle_timeout_secs > 0 && state.stats.idle_elapsed_ms() >= idle_timeout_ms {
                    let (lock, _) = &state.in_flight;
                    let active = *lock.lock().unwrap_or_else(|e| e.into_inner());
                    if active == 0 {
                        state.stats.stopping.store(true, Ordering::Release);
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                if state.stats.stopping.load(Ordering::Acquire) {
                    break;
                }
                eprintln!("[gpucxxd] accept error: {e}");
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    // Wait for all in-flight client handlers to finish before shutting down workers.
    {
        let (lock, cvar) = &state.in_flight;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }

    // Drop state (and all worker/L2 senders) so GPU workers and the L2 writer flush and exit cleanly.
    drop(state);
    if let Some(h) = l2_handle {
        let _ = h.join();
    }
    for h in worker_handles {
        let _ = h.join();
    }

    Ok(())
}

fn dispatch_codegen(
    state: &DaemonState,
    module: IrModule,
    abi: TargetAbi,
) -> Result<(CodegenResult, f64), String> {
    if state.workers.is_empty() {
        let t_cg = Instant::now();
        let res = codegen_module_cpu(&module, abi)?;
        let codegen_ms = t_cg.elapsed().as_secs_f64() * 1000.0;
        return Ok((res, codegen_ms));
    }

    let idx = state.next_worker.fetch_add(1, Ordering::Relaxed) % state.workers.len();
    let (reply_tx, reply_rx) = mpsc::channel();
    let send_res = {
        let tx = state.workers[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tx.send(GpuCompileJob {
            module,
            abi,
            reply_tx,
        })
    };
    send_res.map_err(|_| format!("GPU worker #{idx} channel closed"))?;
    reply_rx
        .recv()
        .map_err(|_| format!("GPU worker #{idx} terminated before replying"))?
}

fn handle_connection(stream: &mut TcpStream, state: &DaemonState) -> Result<(), String> {
    let mut header = [0u8; 9];
    stream
        .read_exact(&mut header)
        .map_err(|e| format!("failed to read request header: {e}"))?;

    if header[0..4] != FRAME_MAGIC {
        let _ = write_error_response(stream, "invalid frame magic (expected GCXD)");
        return Err("invalid frame magic".to_string());
    }

    let op = header[4];
    let payload_len = u32::from_le_bytes(header[5..9].try_into().unwrap()) as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        let _ = write_error_response(stream, "request payload exceeds maximum allowed size");
        return Err(format!("payload too large: {payload_len} bytes"));
    }

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        stream
            .read_exact(&mut payload)
            .map_err(|e| format!("failed to read request payload ({payload_len} B): {e}"))?;
    }

    match op {
        OP_STATUS => {
            state.stats.touch_activity();
            let obj_used = state
                .obj_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .total_bytes;
            let raw_used = state
                .raw_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .total_bytes;
            let cache_budget_mb = (state.cache_budget_bytes as u64) / (1024 * 1024);
            let cache_used_bytes = (obj_used.saturating_add(raw_used)) as u64;
            let json = state.stats.status_json(
                &state.backend_kind,
                &state.device_name,
                state.num_gpus,
                cache_budget_mb,
                cache_used_bytes,
                state.idle_timeout_secs,
            );
            let json_bytes = json.as_bytes();
            let mut resp = Vec::with_capacity(5 + json_bytes.len());
            resp.push(STATUS_OK);
            resp.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            resp.extend_from_slice(json_bytes);
            stream
                .write_all(&resp)
                .and_then(|_| stream.flush())
                .map_err(|e| format!("failed to write STATUS response: {e}"))?;
            Ok(())
        }
        OP_STOP => {
            state.stats.stopping.store(true, Ordering::Release);
            // Unblock `listener.accept()` so the accept loop wakes and drains cleanly.
            let _ = TcpStream::connect_timeout(&state.wake_addr, Duration::from_millis(100));
            let resp = [STATUS_OK, 0, 0, 0, 0];
            stream
                .write_all(&resp)
                .and_then(|_| stream.flush())
                .map_err(|e| format!("failed to write STOP response: {e}"))?;
            Ok(())
        }
        OP_COMPILE_IR => {
            state.stats.touch_activity();
            let cache_key = compute_payload_cache_key(&payload);
            let cached_hit = {
                let cache = state.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.get(&cache_key)
            };

            let (resp_backend, codegen_ms, text_bytes_u32, obj_bytes) =
                if let Some(hit) = cached_hit {
                    state.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                    state.stats.requests.fetch_add(1, Ordering::Relaxed);
                    state
                        .stats
                        .funcs_compiled
                        .fetch_add(hit.compiled_funcs, Ordering::Relaxed);
                    state
                        .stats
                        .text_bytes
                        .fetch_add(hit.text_bytes as u64, Ordering::Relaxed);
                    (hit.backend_label, 0.0_f64, hit.text_bytes, hit.obj_bytes)
                } else {
                    let decoded = match decode_compile_payload(&payload) {
                        Ok(d) => d,
                        Err(err) => {
                            let _ = write_error_response(stream, &err);
                            return Err(err);
                        }
                    };

                    let (abi, emit_elf, optimize, mut module) = decoded;
                    if optimize {
                        optimize_ir_module(&mut module);
                    }

                    let (res, codegen_ms) = match dispatch_codegen(state, module, abi) {
                        Ok(r) => r,
                        Err(err) => {
                            let _ = write_error_response(stream, &err);
                            return Err(err);
                        }
                    };

                    let compiled_funcs = res.metas.iter().filter(|m| m.status == 0).count() as u64;
                    let text_bytes_u64: u64 = res
                        .metas
                        .iter()
                        .filter(|m| m.status == 0)
                        .map(|m| m.code_len as u64)
                        .sum();
                    let text_bytes_u32 = u32::try_from(text_bytes_u64).unwrap_or(u32::MAX);

                    let obj_bytes = if abi == TargetAbi::ArmThumb2M {
                        write_elf32_arm_thumb2(&res)
                    } else if emit_elf {
                        write_elf64_x86_64(&res)
                    } else {
                        write_coff_x64(&res)
                    };

                    state.stats.requests.fetch_add(1, Ordering::Relaxed);
                    state
                        .stats
                        .funcs_compiled
                        .fetch_add(compiled_funcs, Ordering::Relaxed);
                    state
                        .stats
                        .text_bytes
                        .fetch_add(text_bytes_u64, Ordering::Relaxed);

                    {
                        let mut cache = state.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.insert(
                            cache_key,
                            CachedObject {
                                backend_label: state.backend_label.clone(),
                                text_bytes: text_bytes_u32,
                                compiled_funcs,
                                obj_bytes: obj_bytes.clone(),
                            },
                        );
                    }

                    (state.backend_label.clone(), codegen_ms, text_bytes_u32, obj_bytes)
                };

            state.stats.touch_activity();
            let backend_bytes = resp_backend.as_bytes();
            let backend_len = u16::try_from(backend_bytes.len())
                .map_err(|_| "backend label exceeds u16::MAX".to_string())?;
            let obj_len = u32::try_from(obj_bytes.len())
                .map_err(|_| "object output exceeds u32::MAX".to_string())?;

            let mut resp = Vec::with_capacity(1 + 2 + backend_bytes.len() + 8 + 4 + 4 + obj_bytes.len());
            resp.push(STATUS_OK);
            resp.extend_from_slice(&backend_len.to_le_bytes());
            resp.extend_from_slice(backend_bytes);
            resp.extend_from_slice(&codegen_ms.to_le_bytes());
            resp.extend_from_slice(&text_bytes_u32.to_le_bytes());
            resp.extend_from_slice(&obj_len.to_le_bytes());
            resp.extend_from_slice(&obj_bytes);

            stream
                .write_all(&resp)
                .and_then(|_| stream.flush())
                .map_err(|e| format!("failed to write COMPILE_IR response: {e}"))?;
            Ok(())
        }
        OP_CACHE_GET => {
            state.stats.touch_activity();
            if payload.len() != 16 {
                let msg = format!(
                    "invalid CACHE_GET payload length {} (expected 16)",
                    payload.len()
                );
                let _ = write_error_response(stream, &msg);
                return Err(msg);
            }
            let key = u128::from_le_bytes(payload[0..16].try_into().unwrap());
            let mut hit = {
                let cache = state.raw_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.get(key)
            };
            if hit.is_none() {
                if let Some(ref l2_dir) = state.l2_dir {
                    if let Some(l2_entry) = read_l2_entry(l2_dir, key) {
                        state.stats.l2_hits.fetch_add(1, Ordering::Relaxed);
                        {
                            let mut cache =
                                state.raw_cache.lock().unwrap_or_else(|e| e.into_inner());
                            cache.insert(key, l2_entry.clone());
                        }
                        hit = Some(l2_entry);
                    }
                }
            }
            match hit {
                Some(entry) => {
                    state.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                    let obj_len = u32::try_from(entry.obj_bytes.len())
                        .map_err(|_| "cached obj_bytes exceeds u32::MAX".to_string())?;
                    let dep_len = u32::try_from(entry.dep_bytes.len())
                        .map_err(|_| "cached dep_bytes exceeds u32::MAX".to_string())?;
                    let meta_len = u32::try_from(entry.meta_bytes.len())
                        .map_err(|_| "cached meta_bytes exceeds u32::MAX".to_string())?;
                    let mut resp = Vec::with_capacity(
                        2 + 12
                            + entry.obj_bytes.len()
                            + entry.dep_bytes.len()
                            + entry.meta_bytes.len(),
                    );
                    resp.push(STATUS_OK);
                    resp.push(1u8);
                    resp.extend_from_slice(&obj_len.to_le_bytes());
                    resp.extend_from_slice(&entry.obj_bytes);
                    resp.extend_from_slice(&dep_len.to_le_bytes());
                    resp.extend_from_slice(&entry.dep_bytes);
                    resp.extend_from_slice(&meta_len.to_le_bytes());
                    resp.extend_from_slice(&entry.meta_bytes);
                    stream
                        .write_all(&resp)
                        .and_then(|_| stream.flush())
                        .map_err(|e| format!("failed to write CACHE_GET hit response: {e}"))?;
                }
                None => {
                    let resp = [STATUS_OK, 0u8];
                    stream
                        .write_all(&resp)
                        .and_then(|_| stream.flush())
                        .map_err(|e| format!("failed to write CACHE_GET miss response: {e}"))?;
                }
            }
            Ok(())
        }
        OP_CACHE_PUT => {
            state.stats.touch_activity();
            if payload.len() < 16 + 12 {
                let msg = format!("truncated CACHE_PUT payload ({} bytes)", payload.len());
                let _ = write_error_response(stream, &msg);
                return Err(msg);
            }
            let key = u128::from_le_bytes(payload[0..16].try_into().unwrap());
            let mut pos = 16usize;

            let read_slice = |pos: &mut usize, label: &str| -> Result<Vec<u8>, String> {
                if *pos + 4 > payload.len() {
                    return Err(format!("truncated CACHE_PUT {label} length"));
                }
                let len = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                if *pos + len > payload.len() {
                    return Err(format!("truncated CACHE_PUT {label} bytes ({len} B)"));
                }
                let data = payload[*pos..*pos + len].to_vec();
                *pos += len;
                Ok(data)
            };

            let obj_bytes = match read_slice(&mut pos, "obj") {
                Ok(b) => b,
                Err(err) => {
                    let _ = write_error_response(stream, &err);
                    return Err(err);
                }
            };
            let dep_bytes = match read_slice(&mut pos, "dep") {
                Ok(b) => b,
                Err(err) => {
                    let _ = write_error_response(stream, &err);
                    return Err(err);
                }
            };
            let meta_bytes = match read_slice(&mut pos, "meta") {
                Ok(b) => b,
                Err(err) => {
                    let _ = write_error_response(stream, &err);
                    return Err(err);
                }
            };

            let entry = RawCacheEntry {
                obj_bytes,
                dep_bytes,
                meta_bytes,
            };

            {
                let mut cache = state.raw_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.insert(key, entry.clone());
            }

            if let Some(ref tx_mutex) = state.l2_tx {
                let tx = tx_mutex.lock().unwrap_or_else(|e| e.into_inner());
                let _ = tx.try_send((key, entry));
            }

            let resp = [STATUS_OK, 0, 0, 0, 0];
            stream
                .write_all(&resp)
                .and_then(|_| stream.flush())
                .map_err(|e| format!("failed to write CACHE_PUT response: {e}"))?;
            Ok(())
        }
        other => {
            let msg = format!("unknown daemon opcode {other}");
            let _ = write_error_response(stream, &msg);
            Err(msg)
        }
    }
}

fn write_error_response(stream: &mut TcpStream, msg: &str) -> std::io::Result<()> {
    let bytes = msg.as_bytes();
    let len = bytes.len().min(u32::MAX as usize) as u32;
    let mut resp = Vec::with_capacity(5 + len as usize);
    resp.push(STATUS_ERR);
    resp.extend_from_slice(&len.to_le_bytes());
    resp.extend_from_slice(&bytes[..len as usize]);
    stream.write_all(&resp)?;
    stream.flush()
}

/// Encode a `COMPILE_IR` request payload (abi, emit format, optimize flag, and flat `IrModule`
/// including `extern_symbols`, `data_symbols`, `func_linkages`, and data mutability/linkage).
pub fn encode_compile_payload(
    module: &IrModule,
    abi: TargetAbi,
    emit_elf: bool,
    optimize: bool,
) -> Result<Vec<u8>, String> {
    if module.func_names.len() != module.funcs.len() {
        return Err(format!(
            "IrModule func_names len ({}) != funcs len ({})",
            module.func_names.len(),
            module.funcs.len()
        ));
    }
    if module.func_linkages.len() > module.funcs.len() {
        return Err(format!(
            "IrModule func_linkages len ({}) > funcs len ({})",
            module.func_linkages.len(),
            module.funcs.len()
        ));
    }
    let num_funcs = u32::try_from(module.funcs.len())
        .map_err(|_| "IrModule function count exceeds u32::MAX".to_string())?;
    let num_insts = u32::try_from(module.insts.len())
        .map_err(|_| "IrModule instruction count exceeds u32::MAX".to_string())?;
    let num_externs = u32::try_from(module.extern_symbols.len())
        .map_err(|_| "IrModule extern_symbols count exceeds u32::MAX".to_string())?;
    let num_data = u32::try_from(module.data_symbols.len())
        .map_err(|_| "IrModule data_symbols count exceeds u32::MAX".to_string())?;
    let emit_v08_tail = module.data_symbols.iter().any(|d| !d.relocs.is_empty());
    let emit_v06_tail = !module.func_linkages.is_empty() || !module.data_symbols.is_empty();
    let v06_tail_bytes = if emit_v06_tail {
        4 + 4 + module.func_linkages.len() + module.data_symbols.len() * 2
    } else {
        0
    };
    let v08_tail_bytes = if emit_v08_tail {
        4 + module
            .data_symbols
            .iter()
            .map(|d| {
                4 + d
                    .relocs
                    .iter()
                    .map(|r| 4 + 8 + 4 + r.symbol.len())
                    .sum::<usize>()
            })
            .sum::<usize>()
    } else {
        0
    };

    let names_bytes: usize = module.func_names.iter().map(|n| 2 + n.len()).sum();
    let externs_bytes: usize = module.extern_symbols.iter().map(|s| 2 + s.len()).sum();
    let data_bytes: usize = module
        .data_symbols
        .iter()
        .map(|d| 2 + d.name.len() + 4 + 4 + d.bytes.len())
        .sum();
    let total_cap = 11
        + names_bytes
        + module.funcs.len() * 16
        + module.insts.len() * 16
        + 4
        + externs_bytes
        + 4
        + data_bytes
        + v06_tail_bytes
        + v08_tail_bytes;
    let mut buf = Vec::with_capacity(total_cap);

    let abi_byte: u8 = match abi {
        TargetAbi::Win64 => 0,
        TargetAbi::SysV => 1,
        TargetAbi::ArmThumb2M => 2,
    };
    buf.push(abi_byte);
    buf.push(u8::from(emit_elf));
    buf.push(u8::from(optimize));
    buf.extend_from_slice(&num_funcs.to_le_bytes());
    buf.extend_from_slice(&num_insts.to_le_bytes());

    for name in &module.func_names {
        let nb = name.as_bytes();
        let nlen = u16::try_from(nb.len())
            .map_err(|_| format!("function name `{name}` exceeds 65535 bytes"))?;
        buf.extend_from_slice(&nlen.to_le_bytes());
        buf.extend_from_slice(nb);
    }

    for f in &module.funcs {
        buf.extend_from_slice(&f.inst_offset.to_le_bytes());
        buf.extend_from_slice(&f.inst_count.to_le_bytes());
        buf.extend_from_slice(&f.reg_count.to_le_bytes());
        buf.extend_from_slice(&f.param_count.to_le_bytes());
    }

    for inst in &module.insts {
        buf.extend_from_slice(&inst.op.to_le_bytes());
        buf.extend_from_slice(&inst.dst.to_le_bytes());
        buf.extend_from_slice(&inst.lhs.to_le_bytes());
        buf.extend_from_slice(&inst.rhs.to_le_bytes());
        buf.extend_from_slice(&inst.imm.to_le_bytes());
    }

    // Appended v0.5+ relocation/data section (backwards-friendly binary framing).
    buf.extend_from_slice(&num_externs.to_le_bytes());
    for sym in &module.extern_symbols {
        let sb = sym.as_bytes();
        let slen = u16::try_from(sb.len())
            .map_err(|_| format!("extern symbol `{sym}` exceeds 65535 bytes"))?;
        buf.extend_from_slice(&slen.to_le_bytes());
        buf.extend_from_slice(sb);
    }

    buf.extend_from_slice(&num_data.to_le_bytes());
    for ds in &module.data_symbols {
        let nb = ds.name.as_bytes();
        let nlen = u16::try_from(nb.len())
            .map_err(|_| format!("data symbol name `{}` exceeds 65535 bytes", ds.name))?;
        let blen = u32::try_from(ds.bytes.len())
            .map_err(|_| format!("data symbol `{}` exceeds u32::MAX bytes", ds.name))?;
        buf.extend_from_slice(&nlen.to_le_bytes());
        buf.extend_from_slice(nb);
        buf.extend_from_slice(&ds.align.to_le_bytes());
        buf.extend_from_slice(&blen.to_le_bytes());
        buf.extend_from_slice(&ds.bytes);
    }

    // Appended v0.6+ linkage & writable-data metadata section.
    if emit_v06_tail {
        let num_fl = u32::try_from(module.func_linkages.len())
            .map_err(|_| "IrModule func_linkages count exceeds u32::MAX".to_string())?;
        buf.extend_from_slice(&V06_LINKAGE_MAGIC);
        buf.extend_from_slice(&num_fl.to_le_bytes());
        for &lk in &module.func_linkages {
            buf.push(lk as u8);
        }
        for ds in &module.data_symbols {
            buf.push(u8::from(ds.writable));
            buf.push(ds.linkage as u8);
        }
    }

    // Appended v0.8+ DataSymbol::relocs metadata section (`"GCV8"`).
    if emit_v08_tail {
        buf.extend_from_slice(&V08_DATA_RELOCS_MAGIC);
        for ds in &module.data_symbols {
            let reloc_count = u32::try_from(ds.relocs.len())
                .map_err(|_| format!("data symbol `{}` reloc count exceeds u32::MAX", ds.name))?;
            buf.extend_from_slice(&reloc_count.to_le_bytes());
            for r in &ds.relocs {
                let sb = r.symbol.as_bytes();
                let slen = u32::try_from(sb.len())
                    .map_err(|_| format!("data reloc symbol `{}` exceeds u32::MAX", r.symbol))?;
                buf.extend_from_slice(&r.offset.to_le_bytes());
                buf.extend_from_slice(&r.addend.to_le_bytes());
                buf.extend_from_slice(&slen.to_le_bytes());
                buf.extend_from_slice(sb);
            }
        }
    }

    Ok(buf)
}

/// Decode a `COMPILE_IR` request payload back into `(abi, emit_elf, optimize, IrModule)`.
/// Accepts both v0.5+ frames (with appended `extern_symbols` and `data_symbols`) and
/// legacy frames ending right after `insts`.
pub fn decode_compile_payload(payload: &[u8]) -> Result<(TargetAbi, bool, bool, IrModule), String> {
    if payload.len() < 11 {
        return Err(format!(
            "truncated COMPILE_IR header ({} bytes, expected >= 11)",
            payload.len()
        ));
    }

    let abi = match payload[0] {
        0 => TargetAbi::Win64,
        1 => TargetAbi::SysV,
        2 => TargetAbi::ArmThumb2M,
        other => return Err(format!("invalid ABI byte `{other}` in COMPILE_IR payload")),
    };
    let emit_elf = match payload[1] {
        0 => false,
        1 => true,
        other => return Err(format!("invalid emit byte `{other}` in COMPILE_IR payload")),
    };
    let optimize = match payload[2] {
        0 => false,
        1 => true,
        other => return Err(format!("invalid opt byte `{other}` in COMPILE_IR payload")),
    };
    let num_funcs = u32::from_le_bytes(payload[3..7].try_into().unwrap()) as usize;
    let num_insts = u32::from_le_bytes(payload[7..11].try_into().unwrap()) as usize;

    let mut pos = 11usize;

    let mut func_names = Vec::with_capacity(num_funcs.min(payload.len().saturating_sub(pos) / 2));
    for idx in 0..num_funcs {
        if pos + 2 > payload.len() {
            return Err(format!("truncated func_name length at func #{idx}"));
        }
        let nlen = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
        pos += 2;
        if pos + nlen > payload.len() {
            return Err(format!("truncated func_name bytes at func #{idx}"));
        }
        let s = std::str::from_utf8(&payload[pos..pos + nlen])
            .map_err(|e| format!("invalid UTF-8 in func_name #{idx}: {e}"))?;
        func_names.push(s.to_string());
        pos += nlen;
    }

    let funcs_bytes = num_funcs
        .checked_mul(16)
        .ok_or_else(|| "func header byte length overflow".to_string())?;
    let insts_bytes = num_insts
        .checked_mul(16)
        .ok_or_else(|| "instruction byte length overflow".to_string())?;
    let core_end = pos
        .checked_add(funcs_bytes)
        .and_then(|v| v.checked_add(insts_bytes))
        .ok_or_else(|| "payload size overflow".to_string())?;

    if core_end > payload.len() {
        return Err(format!(
            "COMPILE_IR payload truncated: expected >= {core_end} bytes, got {}",
            payload.len()
        ));
    }

    let mut funcs = Vec::with_capacity(num_funcs);
    for idx in 0..num_funcs {
        let inst_offset = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
        let inst_count = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap());
        let reg_count = u32::from_le_bytes(payload[pos + 8..pos + 12].try_into().unwrap());
        let param_count = u32::from_le_bytes(payload[pos + 12..pos + 16].try_into().unwrap());
        pos += 16;

        let end = (inst_offset as usize)
            .checked_add(inst_count as usize)
            .ok_or_else(|| format!("func #{idx} instruction range overflow"))?;
        if end > num_insts {
            return Err(format!(
                "func #{idx} instruction slice [{inst_offset}..{end}) exceeds num_insts ({num_insts})"
            ));
        }

        funcs.push(IrFuncHeader {
            inst_offset,
            inst_count,
            reg_count,
            param_count,
        });
    }

    let mut insts = Vec::with_capacity(num_insts);
    for _ in 0..num_insts {
        let op = u16::from_le_bytes(payload[pos..pos + 2].try_into().unwrap());
        let dst = u16::from_le_bytes(payload[pos + 2..pos + 4].try_into().unwrap());
        let lhs = u16::from_le_bytes(payload[pos + 4..pos + 6].try_into().unwrap());
        let rhs = u16::from_le_bytes(payload[pos + 6..pos + 8].try_into().unwrap());
        let imm = i64::from_le_bytes(payload[pos + 8..pos + 16].try_into().unwrap());
        pos += 16;
        insts.push(IrInst {
            op,
            dst,
            lhs,
            rhs,
            imm,
        });
    }

    // Backwards-friendly optional v0.5+ tail: extern_symbols + data_symbols (+ optional v0.6 linkage tail).
    let mut extern_symbols = Vec::new();
    let mut data_symbols = Vec::new();
    let mut func_linkages = Vec::new();
    if pos < payload.len() {
        if pos + 4 > payload.len() {
            return Err("truncated COMPILE_IR extern_symbols count".to_string());
        }
        let num_externs = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        extern_symbols.reserve(num_externs.min(payload.len().saturating_sub(pos) / 2));
        for idx in 0..num_externs {
            if pos + 2 > payload.len() {
                return Err(format!("truncated extern_symbol length at #{idx}"));
            }
            let slen = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
            pos += 2;
            if pos + slen > payload.len() {
                return Err(format!("truncated extern_symbol bytes at #{idx}"));
            }
            let s = std::str::from_utf8(&payload[pos..pos + slen])
                .map_err(|e| format!("invalid UTF-8 in extern_symbol #{idx}: {e}"))?;
            extern_symbols.push(s.to_string());
            pos += slen;
        }

        if pos + 4 > payload.len() {
            return Err("truncated COMPILE_IR data_symbols count".to_string());
        }
        let num_data = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        data_symbols.reserve(num_data.min(payload.len().saturating_sub(pos) / 10));
        for idx in 0..num_data {
            if pos + 2 > payload.len() {
                return Err(format!("truncated data_symbol name length at #{idx}"));
            }
            let nlen = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
            pos += 2;
            if pos + nlen > payload.len() {
                return Err(format!("truncated data_symbol name bytes at #{idx}"));
            }
            let name = std::str::from_utf8(&payload[pos..pos + nlen])
                .map_err(|e| format!("invalid UTF-8 in data_symbol name #{idx}: {e}"))?
                .to_string();
            pos += nlen;

            if pos + 8 > payload.len() {
                return Err(format!("truncated data_symbol metadata at #{idx}"));
            }
            let align = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            let blen = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;

            if pos + blen > payload.len() {
                return Err(format!("truncated data_symbol bytes at #{idx}"));
            }
            let bytes = payload[pos..pos + blen].to_vec();
            pos += blen;

            data_symbols.push(DataSymbol {
                name,
                align,
                bytes,
                writable: false,
                linkage: SymbolLinkage::External,
                relocs: Vec::new(),
            });
        }

        // Optional v0.6 linkage & writable-data tail (`"GCV6"`).
        if pos < payload.len() {
            if pos + 8 > payload.len() || payload[pos..pos + 4] != V06_LINKAGE_MAGIC {
                return Err(format!(
                    "COMPILE_IR payload has {} unexpected trailing byte(s)",
                    payload.len() - pos
                ));
            }
            pos += 4;
            let num_fl = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if num_fl > num_funcs {
                return Err(format!(
                    "COMPILE_IR func_linkages count ({num_fl}) exceeds num_funcs ({num_funcs})"
                ));
            }
            let needed = num_fl
                .checked_add(num_data.saturating_mul(2))
                .ok_or_else(|| "COMPILE_IR v0.6 tail size overflow".to_string())?;
            if pos + needed > payload.len() {
                return Err("truncated COMPILE_IR v0.6 linkage metadata".to_string());
            }
            let decode_lk = |b: u8| -> Result<SymbolLinkage, String> {
                match b {
                    0 => Ok(SymbolLinkage::External),
                    1 => Ok(SymbolLinkage::Internal),
                    2 => Ok(SymbolLinkage::WeakOdr),
                    other => Err(format!("invalid SymbolLinkage byte `{other}`")),
                }
            };
            func_linkages.reserve(num_fl);
            for _ in 0..num_fl {
                func_linkages.push(decode_lk(payload[pos])?);
                pos += 1;
            }
            for ds in &mut data_symbols {
                ds.writable = match payload[pos] {
                    0 => false,
                    1 => true,
                    other => return Err(format!("invalid DataSymbol writable byte `{other}`")),
                };
                ds.linkage = decode_lk(payload[pos + 1])?;
                pos += 2;
            }

            // Optional v0.8 DataSymbol::relocs tail (`"GCV8"`).
            if pos < payload.len() {
                if pos + 4 > payload.len() || payload[pos..pos + 4] != V08_DATA_RELOCS_MAGIC {
                    return Err(format!(
                        "COMPILE_IR payload has {} unexpected trailing byte(s) after GCV6",
                        payload.len() - pos
                    ));
                }
                pos += 4;
                for (ds_idx, ds) in data_symbols.iter_mut().enumerate() {
                    if pos + 4 > payload.len() {
                        return Err(format!(
                            "truncated GCV8 reloc count for data_symbol #{ds_idx}"
                        ));
                    }
                    let count =
                        u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    ds.relocs.reserve(count.min(payload.len().saturating_sub(pos) / 16));
                    for r_idx in 0..count {
                        if pos + 16 > payload.len() {
                            return Err(format!(
                                "truncated GCV8 reloc header #{r_idx} for data_symbol #{ds_idx}"
                            ));
                        }
                        let offset = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
                        let addend = i64::from_le_bytes(payload[pos + 4..pos + 12].try_into().unwrap());
                        let sym_len =
                            u32::from_le_bytes(payload[pos + 12..pos + 16].try_into().unwrap())
                                as usize;
                        pos += 16;
                        if pos + sym_len > payload.len() {
                            return Err(format!(
                                "truncated GCV8 reloc symbol #{r_idx} for data_symbol #{ds_idx}"
                            ));
                        }
                        let symbol = std::str::from_utf8(&payload[pos..pos + sym_len])
                            .map_err(|e| {
                                format!(
                                    "invalid UTF-8 in GCV8 reloc symbol #{r_idx} for data_symbol #{ds_idx}: {e}"
                                )
                            })?
                            .to_string();
                        pos += sym_len;
                        ds.relocs.push(DataReloc {
                            offset,
                            symbol,
                            addend,
                        });
                    }
                }
            }
        }

        if pos != payload.len() {
            return Err(format!(
                "COMPILE_IR payload has {} unexpected trailing byte(s)",
                payload.len() - pos
            ));
        }
    }

    Ok((
        abi,
        emit_elf,
        optimize,
        IrModule {
            func_names,
            func_linkages,
            funcs,
            insts,
            extern_symbols,
            data_symbols,
        },
    ))
}

fn connect_daemon(addr: &str) -> Result<TcpStream, String> {
    let sock_addr = addr
        .to_socket_addrs()
        .map_err(|e| format!("invalid daemon address `{addr}`: {e}"))?
        .next()
        .ok_or_else(|| format!("could not resolve daemon address `{addr}`"))?;

    let stream = TcpStream::connect_timeout(&sock_addr, CLIENT_CONNECT_TIMEOUT)
        .map_err(|e| format!("failed to connect to daemon at `{addr}`: {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
    Ok(stream)
}

fn write_request_frame(stream: &mut TcpStream, op: u8, payload: &[u8]) -> Result<(), String> {
    let len = u32::try_from(payload.len())
        .map_err(|_| "request payload exceeds u32::MAX".to_string())?;
    let mut frame = Vec::with_capacity(9 + payload.len());
    frame.extend_from_slice(&FRAME_MAGIC);
    frame.push(op);
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(payload);
    stream
        .write_all(&frame)
        .and_then(|_| stream.flush())
        .map_err(|e| format!("failed to send daemon request: {e}"))
}

fn read_error_body(stream: &mut TcpStream) -> String {
    let mut len_buf = [0u8; 4];
    if stream.read_exact(&mut len_buf).is_err() {
        return "daemon returned error status".to_string();
    }
    let len = (u32::from_le_bytes(len_buf) as usize).min(64 * 1024);
    let mut msg = vec![0u8; len];
    if stream.read_exact(&mut msg).is_err() {
        return "daemon returned truncated error message".to_string();
    }
    String::from_utf8_lossy(&msg).into_owned()
}

/// Query live JSON status from a running `gpucxx` daemon.
pub fn daemon_status(addr: &str) -> Result<String, String> {
    let mut stream = connect_daemon(addr)?;
    write_request_frame(&mut stream, OP_STATUS, &[])?;

    let mut hdr = [0u8; 5];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed to read STATUS response header: {e}"))?;
    let status = hdr[0];
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
    if len > MAX_PAYLOAD_LEN {
        return Err(format!("STATUS response too large: {len} bytes"));
    }

    let mut body = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|e| format!("failed to read STATUS response body: {e}"))?;
    }

    let text = String::from_utf8(body)
        .map_err(|e| format!("STATUS response is not valid UTF-8: {e}"))?;
    if status != STATUS_OK {
        return Err(format!("daemon STATUS error: {text}"));
    }
    Ok(text)
}

/// Request graceful shutdown of a running `gpucxx` daemon.
pub fn daemon_stop(addr: &str) -> Result<(), String> {
    let mut stream = connect_daemon(addr)?;
    write_request_frame(&mut stream, OP_STOP, &[])?;

    let mut hdr = [0u8; 5];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed to read STOP response header: {e}"))?;
    let status = hdr[0];
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;

    if status != STATUS_OK {
        let mut body = vec![0u8; len.min(64 * 1024)];
        if !body.is_empty() {
            let _ = stream.read_exact(&mut body);
        }
        return Err(format!(
            "daemon STOP error: {}",
            String::from_utf8_lossy(&body)
        ));
    }
    Ok(())
}

/// Send an `IrModule` to a running `gpucxx` daemon for hot-VRAM (or CPU fallback)
/// compilation and COFF/ELF object emission.
pub fn daemon_compile_ir(
    addr: &str,
    module: &IrModule,
    abi: TargetAbi,
    emit_elf: bool,
    optimize: bool,
) -> Result<DaemonCompileReply, String> {
    let payload = encode_compile_payload(module, abi, emit_elf, optimize)?;
    let mut stream = connect_daemon(addr)?;
    write_request_frame(&mut stream, OP_COMPILE_IR, &payload)?;

    let mut status_buf = [0u8; 1];
    stream
        .read_exact(&mut status_buf)
        .map_err(|e| format!("failed to read COMPILE_IR status: {e}"))?;
    if status_buf[0] != STATUS_OK {
        return Err(format!("daemon compile error: {}", read_error_body(&mut stream)));
    }

    let mut blen_buf = [0u8; 2];
    stream
        .read_exact(&mut blen_buf)
        .map_err(|e| format!("failed to read backend length: {e}"))?;
    let backend_len = u16::from_le_bytes(blen_buf) as usize;
    let mut backend_bytes = vec![0u8; backend_len];
    if backend_len > 0 {
        stream
            .read_exact(&mut backend_bytes)
            .map_err(|e| format!("failed to read backend string: {e}"))?;
    }
    let backend = String::from_utf8(backend_bytes)
        .map_err(|e| format!("invalid UTF-8 in backend label: {e}"))?;

    let mut tail_hdr = [0u8; 16];
    stream
        .read_exact(&mut tail_hdr)
        .map_err(|e| format!("failed to read COMPILE_IR metadata: {e}"))?;
    let codegen_ms = f64::from_le_bytes(tail_hdr[0..8].try_into().unwrap());
    let text_bytes = u32::from_le_bytes(tail_hdr[8..12].try_into().unwrap());
    let obj_len = u32::from_le_bytes(tail_hdr[12..16].try_into().unwrap()) as usize;
    if obj_len > MAX_PAYLOAD_LEN {
        return Err(format!("daemon object output too large: {obj_len} bytes"));
    }

    let mut obj_bytes = vec![0u8; obj_len];
    if obj_len > 0 {
        stream
            .read_exact(&mut obj_bytes)
            .map_err(|e| format!("failed to read object payload ({obj_len} B): {e}"))?;
    }

    Ok(DaemonCompileReply {
        backend,
        codegen_ms,
        text_bytes,
        obj_bytes,
    })
}

/// Fetch a cached `(obj_bytes, dep_bytes, meta_bytes)` tuple from the daemon's
/// RAM-first object cache by 128-bit content key. Returns `Ok(None)` on miss.
pub fn daemon_cache_get(
    addr: &str,
    key: u128,
) -> Result<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>, String> {
    let mut stream = connect_daemon(addr)?;
    write_request_frame(&mut stream, OP_CACHE_GET, &key.to_le_bytes())?;

    let mut status_buf = [0u8; 1];
    stream
        .read_exact(&mut status_buf)
        .map_err(|e| format!("failed to read CACHE_GET status: {e}"))?;
    if status_buf[0] != STATUS_OK {
        return Err(format!("daemon CACHE_GET error: {}", read_error_body(&mut stream)));
    }

    let mut found_buf = [0u8; 1];
    stream
        .read_exact(&mut found_buf)
        .map_err(|e| format!("failed to read CACHE_GET found flag: {e}"))?;
    if found_buf[0] == 0 {
        return Ok(None);
    }

    let mut read_vec = |label: &str| -> Result<Vec<u8>, String> {
        let mut len_buf = [0u8; 4];
        stream
            .read_exact(&mut len_buf)
            .map_err(|e| format!("failed to read CACHE_GET {label} length: {e}"))?;
        let len = u32::from_le_bytes(len_buf) as usize;
        if len > MAX_PAYLOAD_LEN {
            return Err(format!("CACHE_GET {label} too large: {len} bytes"));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            stream
                .read_exact(&mut buf)
                .map_err(|e| format!("failed to read CACHE_GET {label} bytes ({len} B): {e}"))?;
        }
        Ok(buf)
    };

    let obj_bytes = read_vec("obj")?;
    let dep_bytes = read_vec("dep")?;
    let meta_bytes = read_vec("meta")?;
    Ok(Some((obj_bytes, dep_bytes, meta_bytes)))
}

/// Store a compiled `(obj, dep, meta)` tuple into the daemon's RAM-first object cache.
pub fn daemon_cache_put(
    addr: &str,
    key: u128,
    obj: &[u8],
    dep: &[u8],
    meta: &[u8],
) -> Result<(), String> {
    let obj_len = u32::try_from(obj.len())
        .map_err(|_| "CACHE_PUT obj exceeds u32::MAX".to_string())?;
    let dep_len = u32::try_from(dep.len())
        .map_err(|_| "CACHE_PUT dep exceeds u32::MAX".to_string())?;
    let meta_len = u32::try_from(meta.len())
        .map_err(|_| "CACHE_PUT meta exceeds u32::MAX".to_string())?;

    let total_len = 16 + 4 + obj.len() + 4 + dep.len() + 4 + meta.len();
    if total_len > MAX_PAYLOAD_LEN {
        return Err(format!("CACHE_PUT payload too large: {total_len} bytes"));
    }

    let mut payload = Vec::with_capacity(total_len);
    payload.extend_from_slice(&key.to_le_bytes());
    payload.extend_from_slice(&obj_len.to_le_bytes());
    payload.extend_from_slice(obj);
    payload.extend_from_slice(&dep_len.to_le_bytes());
    payload.extend_from_slice(dep);
    payload.extend_from_slice(&meta_len.to_le_bytes());
    payload.extend_from_slice(meta);

    let mut stream = connect_daemon(addr)?;
    write_request_frame(&mut stream, OP_CACHE_PUT, &payload)?;

    let mut hdr = [0u8; 5];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed to read CACHE_PUT response header: {e}"))?;
    if hdr[0] != STATUS_OK {
        let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
        let mut body = vec![0u8; len.min(64 * 1024)];
        if !body.is_empty() {
            let _ = stream.read_exact(&mut body);
        }
        return Err(format!(
            "daemon CACHE_PUT error: {}",
            String::from_utf8_lossy(&body)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucxx_ir::IrOp;

    fn build_fib_module() -> IrModule {
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),    // r0 = n
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0), // r1 = a = 0
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 1), // r2 = b = 1
            IrInst::new(IrOp::ConstI64, 3, 0, 0, 0), // r3 = i = 0
            IrInst::new(IrOp::ConstI64, 4, 0, 0, 1), // r4 = 1
            IrInst::new(IrOp::Label, 0, 0, 0, 0),    // L0:
            IrInst::new(IrOp::CmpLt, 5, 3, 0, 0),    // r5 = i < n
            IrInst::new(IrOp::BrIfZero, 0, 5, 0, 1), // if !r5 goto L1
            IrInst::new(IrOp::Add, 6, 1, 2, 0),      // r6 = a + b
            IrInst::new(IrOp::Copy, 1, 2, 0, 0),     // a = b
            IrInst::new(IrOp::Copy, 2, 6, 0, 0),     // b = t
            IrInst::new(IrOp::Add, 3, 3, 4, 0),      // i = i + 1
            IrInst::new(IrOp::Jmp, 0, 0, 0, 0),      // goto L0
            IrInst::new(IrOp::Label, 0, 0, 0, 1),    // L1:
            IrInst::new(IrOp::Ret, 0, 1, 0, 0),      // return a
        ];
        IrModule {
            func_names: vec!["fib".to_string()],
            func_linkages: Vec::new(),
            funcs: vec![IrFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                reg_count: 7,
                param_count: 1,
            }],
            insts,
            extern_symbols: Vec::new(),
            data_symbols: Vec::new(),
        }
    }

    fn extract_json_u64(json: &str, key: &str) -> u64 {
        let needle = format!("\"{key}\":");
        let start = json
            .find(&needle)
            .unwrap_or_else(|| panic!("missing key `{key}` in JSON: {json}"))
            + needle.len();
        let rest = &json[start..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end]
            .parse::<u64>()
            .unwrap_or_else(|e| panic!("failed to parse `{key}` in JSON `{json}`: {e}"))
    }

    #[test]
    fn daemon_roundtrip_status_coff_elf_and_stop() {
        let server = DaemonServer::bind("127.0.0.1:0").expect("bind ephemeral daemon");
        let addr = server.addr().to_string();

        // 1. Initial STATUS check
        let status_before = daemon_status(&addr).expect("initial daemon_status");
        for field in [
            "\"version\":",
            "\"backend\":",
            "\"device\":",
            "\"gpus\":",
            "\"uptime_s\":",
            "\"requests\":",
            "\"funcs_compiled\":",
            "\"text_bytes\":",
        ] {
            assert!(
                status_before.contains(field),
                "missing field {field} in status JSON: {status_before}"
            );
        }
        assert_eq!(extract_json_u64(&status_before, "requests"), 0);
        assert_eq!(extract_json_u64(&status_before, "funcs_compiled"), 0);

        // 2. Compile `fib` IrModule to Win64 COFF (`magic 0x8664`)
        let fib = build_fib_module();
        let coff_reply = daemon_compile_ir(&addr, &fib, TargetAbi::Win64, false, true)
            .expect("daemon_compile_ir COFF");
        assert!(
            coff_reply.obj_bytes.len() >= 20,
            "COFF object unexpectedly small: {} B",
            coff_reply.obj_bytes.len()
        );
        assert_eq!(
            u16::from_le_bytes([coff_reply.obj_bytes[0], coff_reply.obj_bytes[1]]),
            0x8664,
            "expected AMD64 COFF magic 0x8664"
        );
        assert!(coff_reply.text_bytes > 0);
        assert!(!coff_reply.backend.is_empty());

        // 3. Compile `fib` IrModule to SysV ELF64 (`\x7fELF`)
        let elf_reply = daemon_compile_ir(&addr, &fib, TargetAbi::SysV, true, true)
            .expect("daemon_compile_ir ELF64");
        assert!(
            elf_reply.obj_bytes.len() >= 64,
            "ELF64 object unexpectedly small: {} B",
            elf_reply.obj_bytes.len()
        );
        assert_eq!(
            &elf_reply.obj_bytes[0..4],
            b"\x7fELF",
            "expected ELF64 magic \\x7fELF"
        );
        assert!(elf_reply.text_bytes > 0);

        // 4. Verify live stats incremented
        let status_after = daemon_status(&addr).expect("post-compile daemon_status");
        assert!(
            extract_json_u64(&status_after, "requests") >= 2,
            "expected requests >= 2, got: {status_after}"
        );
        assert!(
            extract_json_u64(&status_after, "funcs_compiled") >= 2,
            "expected funcs_compiled >= 2, got: {status_after}"
        );
        assert!(
            extract_json_u64(&status_after, "text_bytes")
                >= (coff_reply.text_bytes as u64 + elf_reply.text_bytes as u64),
            "expected text_bytes >= sum of compiled functions, got: {status_after}"
        );

        // 5. Graceful STOP and join
        daemon_stop(&addr).expect("daemon_stop");
        server.join().expect("daemon server thread exited cleanly");
    }

    #[test]
    fn ir_module_serialization_roundtrip_multi_func() {
        let f0_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Param, 1, 0, 0, 1),
            IrInst::new(IrOp::Add, 2, 0, 1, 0),
            IrInst::new(IrOp::ConstI64, 3, 0, 0, -42),
            IrInst::new(IrOp::Mul, 4, 2, 3, 0),
            IrInst::new(IrOp::Ret, 0, 4, 0, 0),
        ];
        let f1_insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 0x1234_5678_9ABC_DEF0u64 as i64),
            IrInst::new(IrOp::BitXor, 2, 0, 1, 0),
            IrInst::new(IrOp::Arg, 0, 2, 0, 0),
            IrInst::new(IrOp::Arg, 0, 0, 0, 1),
            IrInst::new(IrOp::Call, 3, 0, 0, 0),
            IrInst::new(IrOp::Ret, 0, 3, 0, 0),
        ];
        let mut module = IrModule::default();
        module.func_names.push("scale_sum".to_string());
        module.funcs.push(IrFuncHeader {
            inst_offset: 0,
            inst_count: f0_insts.len() as u32,
            reg_count: 5,
            param_count: 2,
        });
        let f1_off = f0_insts.len() as u32;
        module.func_names.push("mix_and_call_αβγ".to_string());
        module.funcs.push(IrFuncHeader {
            inst_offset: f1_off,
            inst_count: f1_insts.len() as u32,
            reg_count: 4,
            param_count: 1,
        });
        module.insts.extend(f0_insts);
        module.insts.extend(f1_insts);

        let encoded = encode_compile_payload(&module, TargetAbi::SysV, true, false)
            .expect("encode_compile_payload");
        let (abi, emit_elf, optimize, decoded) =
            decode_compile_payload(&encoded).expect("decode_compile_payload");

        assert_eq!(abi, TargetAbi::SysV);
        assert!(emit_elf);
        assert!(!optimize);
        assert_eq!(decoded, module);

        // Truncated payload must return Err, not panic.
        assert!(decode_compile_payload(&encoded[..encoded.len() - 1]).is_err());
        assert!(decode_compile_payload(&encoded[..5]).is_err());
    }

    #[test]
    fn ir_module_serialization_roundtrip_with_externs_and_data_symbols() {
        let insts = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),      // r0 = idx
            IrInst::new(IrOp::GlobalAddr, 1, 0, 0, 1), // r1 = &.str.0
            IrInst::new(IrOp::GlobalAddr, 2, 0, 0, 2), // r2 = &LUT
            IrInst::new(IrOp::Load64, 3, 2, 0, 0),     // r3 = LUT[idx]
            IrInst::new(IrOp::Arg, 0, 1, 0, 0),
            IrInst::new(IrOp::Arg, 0, 3, 0, 1),
            IrInst::new(IrOp::CallExtern, 4, 0, 0, 0), // r4 = host_format_tag(.str.0, r3)
            IrInst::new(IrOp::Ret, 0, 4, 0, 0),
        ];

        let mut lut_bytes = Vec::with_capacity(64);
        for v in [3i64, 11, 29, 7, 41, 13, 53, 19] {
            lut_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let module = IrModule {
            func_names: vec!["format_lut".to_string()],
            func_linkages: vec![SymbolLinkage::WeakOdr],
            funcs: vec![IrFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                reg_count: 5,
                param_count: 1,
            }],
            insts,
            extern_symbols: vec![
                "host_format_tag".to_string(),
                ".str.0".to_string(),
                "LUT".to_string(),
            ],
            data_symbols: vec![
                DataSymbol {
                    name: ".str.0".to_string(),
                    align: 1,
                    bytes: b"gpucxx-real-cpp\0".to_vec(),
                    writable: false,
                    linkage: SymbolLinkage::Internal,
                    relocs: Vec::new(),
                },
                DataSymbol {
                    name: "LUT".to_string(),
                    align: 8,
                    bytes: lut_bytes,
                    writable: true,
                    linkage: SymbolLinkage::WeakOdr,
                    relocs: Vec::new(),
                },
            ],
        };

        let encoded = encode_compile_payload(&module, TargetAbi::Win64, false, true)
            .expect("encode_compile_payload with externs & data_symbols");
        let (abi, emit_elf, optimize, decoded) =
            decode_compile_payload(&encoded).expect("decode_compile_payload");

        assert_eq!(abi, TargetAbi::Win64);
        assert!(!emit_elf);
        assert!(optimize);
        assert_eq!(decoded, module);

        // Truncated tail payloads must fail cleanly without panicking.
        assert!(decode_compile_payload(&encoded[..encoded.len() - 1]).is_err());
        assert!(decode_compile_payload(&encoded[..encoded.len() - 32]).is_err());

        // Legacy v0.4 frame (without appended extern/data tail) must still decode cleanly.
        let legacy_mod = build_fib_module();
        let full_legacy_encoded =
            encode_compile_payload(&legacy_mod, TargetAbi::SysV, true, true).expect("encode");
        // Strip the trailing 8 bytes (`num_externs=0u32`, `num_data=0u32`) to simulate a v0.4 client.
        let v04_frame = &full_legacy_encoded[..full_legacy_encoded.len() - 8];
        let (l_abi, l_elf, l_opt, l_mod) =
            decode_compile_payload(v04_frame).expect("decode legacy v0.4 frame");
        assert_eq!(l_abi, TargetAbi::SysV);
        assert!(l_elf);
        assert!(l_opt);
        assert_eq!(l_mod, legacy_mod);
    }

    #[test]
    fn resolves_daemon_env_var_modes() {
        assert_eq!(resolve_daemon_addr(None), None);
        assert_eq!(resolve_daemon_addr(Some("")), None);
        assert_eq!(resolve_daemon_addr(Some("0")), None);
        assert_eq!(resolve_daemon_addr(Some("false")), None);
        assert_eq!(
            resolve_daemon_addr(Some("1")),
            Some(format!("127.0.0.1:{DEFAULT_PORT}"))
        );
        assert_eq!(
            resolve_daemon_addr(Some("auto")),
            Some(format!("127.0.0.1:{DEFAULT_PORT}"))
        );
        assert_eq!(
            resolve_daemon_addr(Some("45905")),
            Some("127.0.0.1:45905".to_string())
        );
        assert_eq!(
            resolve_daemon_addr(Some("127.0.0.1:45905")),
            Some("127.0.0.1:45905".to_string())
        );
    }

    #[test]
    fn daemon_handles_concurrent_parallel_clients() {
        let server =
            DaemonServer::bind_with_gpus("127.0.0.1:0", Some(2)).expect("bind daemon with max_gpus");
        let addr = server.addr().to_string();

        let n_clients = 8usize;
        let barrier = Arc::new(std::sync::Barrier::new(n_clients));
        let mut handles = Vec::with_capacity(n_clients);
        for i in 0..n_clients {
            let addr_c = addr.clone();
            let bar = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let fib = build_fib_module();
                let emit_elf = i % 2 == 1;
                let abi = if emit_elf {
                    TargetAbi::SysV
                } else {
                    TargetAbi::Win64
                };
                bar.wait();
                let reply = daemon_compile_ir(&addr_c, &fib, abi, emit_elf, true)
                    .expect("concurrent daemon_compile_ir");
                if emit_elf {
                    assert_eq!(&reply.obj_bytes[0..4], b"\x7fELF");
                } else {
                    assert_eq!(
                        u16::from_le_bytes([reply.obj_bytes[0], reply.obj_bytes[1]]),
                        0x8664
                    );
                }
                assert!(reply.text_bytes > 0);
            }));
        }

        for h in handles {
            h.join().expect("client thread panicked");
        }

        let status = daemon_status(&addr).expect("status after concurrent compiles");
        assert_eq!(extract_json_u64(&status, "requests"), n_clients as u64);
        assert_eq!(extract_json_u64(&status, "funcs_compiled"), n_clients as u64);
        assert!(status.contains("\"gpus\":"));

        daemon_stop(&addr).expect("daemon_stop");
        server.join().expect("daemon exited cleanly");
    }

    #[test]
    fn daemon_content_cache_hits_on_identical_ir() {
        let server = DaemonServer::bind("127.0.0.1:0").expect("bind ephemeral daemon");
        let addr = server.addr().to_string();

        let status0 = daemon_status(&addr).expect("initial status");
        assert!(status0.contains("\"cache_hits\":0"));
        assert!(status0.contains("\"batches_coalesced\":0"));

        let fib = build_fib_module();
        let first = daemon_compile_ir(&addr, &fib, TargetAbi::Win64, false, true)
            .expect("first compile (miss)");
        let second = daemon_compile_ir(&addr, &fib, TargetAbi::Win64, false, true)
            .expect("second compile (hit)");

        assert_eq!(first.obj_bytes, second.obj_bytes);
        assert_eq!(first.text_bytes, second.text_bytes);
        assert_eq!(second.codegen_ms, 0.0);

        let status1 = daemon_status(&addr).expect("post-hit status");
        assert_eq!(extract_json_u64(&status1, "requests"), 2);
        assert_eq!(extract_json_u64(&status1, "cache_hits"), 1);

        // Different ABI/emit format must NOT collide in cache.
        let elf = daemon_compile_ir(&addr, &fib, TargetAbi::SysV, true, true)
            .expect("third compile (different abi/format -> miss)");
        assert_eq!(&elf.obj_bytes[0..4], b"\x7fELF");
        let status2 = daemon_status(&addr).expect("post-elf status");
        assert_eq!(extract_json_u64(&status2, "cache_hits"), 1);

        daemon_stop(&addr).expect("daemon_stop");
        server.join().expect("daemon exited cleanly");
    }

    #[test]
    fn daemon_batch_coalescing_produces_exact_per_job_objects() {
        // Job 0: single-function fib.
        let job0 = build_fib_module();

        // Job 1: two functions with intra-module IrOp::Call (remapped by func_base).
        let j1_f0 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::ConstI64, 1, 0, 0, 3),
            IrInst::new(IrOp::Mul, 2, 0, 1, 0),
            IrInst::new(IrOp::Ret, 0, 2, 0, 0),
        ];
        let j1_f1 = vec![
            IrInst::new(IrOp::Param, 0, 0, 0, 0),
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::Call, 1, 0, 0, 0), // calls local func 0 -> must remap to func_base + 0
            IrInst::new(IrOp::ConstI64, 2, 0, 0, 7),
            IrInst::new(IrOp::Add, 3, 1, 2, 0),
            IrInst::new(IrOp::Ret, 0, 3, 0, 0),
        ];
        let mut job1 = IrModule {
            func_names: vec!["triple".to_string(), "triple_plus_7".to_string()],
            func_linkages: vec![SymbolLinkage::Internal, SymbolLinkage::External],
            funcs: vec![
                IrFuncHeader {
                    inst_offset: 0,
                    inst_count: j1_f0.len() as u32,
                    reg_count: 3,
                    param_count: 1,
                },
                IrFuncHeader {
                    inst_offset: j1_f0.len() as u32,
                    inst_count: j1_f1.len() as u32,
                    reg_count: 4,
                    param_count: 1,
                },
            ],
            insts: Vec::new(),
            extern_symbols: Vec::new(),
            data_symbols: Vec::new(),
        };
        job1.insts.extend(j1_f0);
        job1.insts.extend(j1_f1);

        // Job 2: function using GlobalAddr + CallExtern + DataSymbol (remapped by extern_base).
        let j2_insts = vec![
            IrInst::new(IrOp::GlobalAddr, 0, 0, 0, 1), // &.str.tag
            IrInst::new(IrOp::Arg, 0, 0, 0, 0),
            IrInst::new(IrOp::CallExtern, 1, 0, 0, 0), // ext_sink(&.str.tag)
            IrInst::new(IrOp::Ret, 0, 1, 0, 0),
        ];
        let job2 = IrModule {
            func_names: vec!["emit_tag".to_string()],
            func_linkages: vec![SymbolLinkage::WeakOdr],
            funcs: vec![IrFuncHeader {
                inst_offset: 0,
                inst_count: j2_insts.len() as u32,
                reg_count: 2,
                param_count: 0,
            }],
            insts: j2_insts,
            extern_symbols: vec!["ext_sink".to_string(), ".str.tag".to_string()],
            data_symbols: vec![DataSymbol {
                name: ".str.tag".to_string(),
                align: 1,
                bytes: b"batch-ok\0".to_vec(),
                writable: false,
                linkage: SymbolLinkage::Internal,
                relocs: Vec::new(),
            }],
        };

        let jobs: Vec<&IrModule> = vec![&job0, &job1, &job2];
        let (combined, slices) = coalesce_ir_batch(&jobs);
        assert_eq!(combined.funcs.len(), 4);

        // Verify byte-for-byte identical COFF & ELF64 output on CPU codegen.
        for abi in [TargetAbi::Win64, TargetAbi::SysV] {
            let combined_cpu = codegen_module_cpu(&combined, abi).expect("combined CPU codegen");
            let split_cpu = split_codegen_batch(&combined_cpu, &slices, &jobs);
            assert_eq!(split_cpu.len(), jobs.len());

            for (idx, (orig, batched)) in jobs.iter().zip(split_cpu.iter()).enumerate() {
                let single = codegen_module_cpu(orig, abi).expect("single CPU codegen");
                assert_eq!(
                    write_coff_x64(batched),
                    write_coff_x64(&single),
                    "COFF mismatch on CPU for job #{idx} ({abi:?})"
                );
                assert_eq!(
                    write_elf64_x86_64(batched),
                    write_elf64_x86_64(&single),
                    "ELF64 mismatch on CPU for job #{idx} ({abi:?})"
                );
            }
        }

        // If a CUDA GPU + kernel binary is present, verify byte-for-byte identical GPU batching too!
        if let Some(kp) = find_kernel_binary() {
            if let Ok(ctx) = GpuCompilerContext::try_new(&kp) {
                let abi = TargetAbi::host_default();
                let combined_gpu = ctx
                    .codegen_module_gpu(&combined, abi)
                    .expect("combined GPU codegen");
                let split_gpu = split_codegen_batch(&combined_gpu, &slices, &jobs);
                for (idx, (orig, batched)) in jobs.iter().zip(split_gpu.iter()).enumerate() {
                    let single = ctx
                        .codegen_module_gpu(orig, abi)
                        .expect("single GPU codegen");
                    assert_eq!(
                        write_coff_x64(batched),
                        write_coff_x64(&single),
                        "COFF mismatch on GPU for job #{idx}"
                    );
                    assert_eq!(
                        write_elf64_x86_64(batched),
                        write_elf64_x86_64(&single),
                        "ELF64 mismatch on GPU for job #{idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn daemon_roundtrip_data_relocs_and_arm_thumb2_elf32() {
        let mut module = build_fib_module();
        module.func_linkages = vec![SymbolLinkage::External];
        module.data_symbols = vec![DataSymbol {
            name: "fn_table".to_string(),
            align: 4,
            bytes: vec![0u8; 8],
            writable: false,
            linkage: SymbolLinkage::Internal,
            relocs: vec![
                DataReloc {
                    offset: 0,
                    symbol: "fib".to_string(),
                    addend: 0,
                },
                DataReloc {
                    offset: 4,
                    symbol: "ext_handler".to_string(),
                    addend: 4,
                },
            ],
        }];

        // 1. Payload roundtrip for TargetAbi::ArmThumb2M + GCV8 DataRelocs
        let encoded = encode_compile_payload(&module, TargetAbi::ArmThumb2M, true, true)
            .expect("encode GCV8 ArmThumb2M payload");
        assert!(encoded.windows(4).any(|w| w == b"GCV6"));
        assert!(encoded.windows(4).any(|w| w == b"GCV8"));

        let (abi, emit_elf, optimize, decoded) =
            decode_compile_payload(&encoded).expect("decode GCV8 ArmThumb2M payload");
        assert_eq!(abi, TargetAbi::ArmThumb2M);
        assert!(emit_elf);
        assert!(optimize);
        assert_eq!(decoded, module);
        assert!(decode_compile_payload(&encoded[..encoded.len() - 1]).is_err());

        // 2. Live daemon roundtrip returning ELF32 EM_ARM object
        let server = DaemonServer::bind("127.0.0.1:0").expect("bind ephemeral daemon");
        let addr = server.addr().to_string();

        let arm_reply = daemon_compile_ir(&addr, &module, TargetAbi::ArmThumb2M, true, true)
            .expect("daemon_compile_ir ArmThumb2M");
        assert!(
            arm_reply.obj_bytes.len() >= 52,
            "ELF32 ARM object unexpectedly small: {} B",
            arm_reply.obj_bytes.len()
        );
        assert_eq!(&arm_reply.obj_bytes[0..4], b"\x7fELF");
        assert_eq!(arm_reply.obj_bytes[4], 1, "expected ELFCLASS32 (1)");
        assert_eq!(
            u16::from_le_bytes([arm_reply.obj_bytes[18], arm_reply.obj_bytes[19]]),
            40,
            "expected EM_ARM (40)"
        );
        assert!(arm_reply.text_bytes > 0);

        daemon_stop(&addr).expect("daemon_stop");
        server.join().expect("daemon exited cleanly");
    }

    #[test]
    fn adaptive_ram_budget_and_ram_cache_rpc_roundtrip() {
        // 1. OS RAM detection & adaptive budget clamping logic
        #[cfg(any(windows, target_os = "linux"))]
        {
            let avail = detect_available_ram_bytes()
                .expect("detect_available_ram_bytes should succeed on Windows/Linux");
            assert!(avail > 0, "available RAM should be > 0 bytes");
        }
        let budget = compute_adaptive_cache_budget_bytes();
        assert!(
            budget >= MIN_ENV_CACHE_BYTES as usize && budget <= MAX_ENV_CACHE_BYTES as usize,
            "budget {budget} out of expected range"
        );

        // Verify env override clamping [16 MiB, 16 GiB] and adaptive 25% clamping [128 MiB, 8 GiB]
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(Some("1"), Some(64 * 1024 * 1024 * 1024)),
            16 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(Some("512"), Some(64 * 1024 * 1024 * 1024)),
            512 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(Some("999999"), Some(0)),
            16 * 1024 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(None, Some(256 * 1024 * 1024)),
            128 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(None, Some(4 * 1024 * 1024 * 1024)),
            1024 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(None, Some(128 * 1024 * 1024 * 1024)),
            8 * 1024 * 1024 * 1024
        );
        assert_eq!(
            compute_adaptive_cache_budget_bytes_from(None, None),
            256 * 1024 * 1024
        );

        // 2. Live daemon RAM cache RPC roundtrip (miss -> put -> hit + STATUS telemetry)
        let server = DaemonServer::bind_with_options("127.0.0.1:0", None, 0, None)
            .expect("bind ephemeral daemon");
        let addr = server.addr().to_string();

        let status0 = daemon_status(&addr).expect("initial status");
        assert!(
            status0.contains("\"cache_budget_mb\":"),
            "missing cache_budget_mb in status JSON: {status0}"
        );
        assert!(
            status0.contains("\"cache_used_bytes\":"),
            "missing cache_used_bytes in status JSON: {status0}"
        );
        assert!(extract_json_u64(&status0, "cache_budget_mb") >= 16);
        assert_eq!(extract_json_u64(&status0, "cache_used_bytes"), 0);

        let key: u128 = 0xdead_beef_cafe_babe_0123_4567_89ab_cdef;
        assert_eq!(
            daemon_cache_get(&addr, key).expect("initial miss"),
            None
        );

        let obj_payload = b"\x64\x86\x01\x00gpucxx-ram-obj-bytes".to_vec();
        let dep_payload = b"out.obj: src.cpp hdr.h\n".to_vec();
        let meta_payload = b"42\t1700000000\thdr.h\n".to_vec();
        let expected_used = (obj_payload.len() + dep_payload.len() + meta_payload.len()) as u64;

        daemon_cache_put(&addr, key, &obj_payload, &dep_payload, &meta_payload)
            .expect("daemon_cache_put");

        let hit = daemon_cache_get(&addr, key)
            .expect("daemon_cache_get hit")
            .expect("expected cached entry");
        assert_eq!(hit.0, obj_payload);
        assert_eq!(hit.1, dep_payload);
        assert_eq!(hit.2, meta_payload);

        let status1 = daemon_status(&addr).expect("post-put status");
        assert_eq!(extract_json_u64(&status1, "cache_used_bytes"), expected_used);
        assert_eq!(extract_json_u64(&status1, "cache_hits"), 1);

        // 3. Eviction under tight RawObjCache budget
        let mut tiny = RawObjCache::with_budget(32);
        tiny.insert(
            1,
            RawCacheEntry {
                obj_bytes: vec![1u8; 20],
                dep_bytes: Vec::new(),
                meta_bytes: Vec::new(),
            },
        );
        tiny.insert(
            2,
            RawCacheEntry {
                obj_bytes: vec![2u8; 20],
                dep_bytes: Vec::new(),
                meta_bytes: Vec::new(),
            },
        );
        assert!(tiny.get(1).is_none(), "oldest entry should be evicted");
        assert!(tiny.get(2).is_some(), "newest entry should remain");
        assert_eq!(tiny.total_bytes, 20);

        daemon_stop(&addr).expect("daemon_stop");
        server.join().expect("daemon exited cleanly");
    }

    #[test]
    fn l2_binary_entry_roundtrip_and_corrupt_rejection() {
        let entry = RawCacheEntry {
            obj_bytes: b"\x7fELF\x02\x01\x01\x00fake-object-payload".to_vec(),
            dep_bytes: b"foo.o: foo.cpp bar.hpp\n".to_vec(),
            meta_bytes: b"128\t1700000001\tbar.hpp\n".to_vec(),
        };

        let encoded = encode_l2_entry(&entry).expect("encode_l2_entry");
        assert_eq!(&encoded[0..4], b"GCL2");
        let decoded = decode_l2_entry(&encoded).expect("decode_l2_entry");
        assert_eq!(decoded, entry);

        // Corrupt magic must be rejected.
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(decode_l2_entry(&bad_magic).is_err());

        // Truncated header / payload and trailing garbage must be rejected.
        assert!(decode_l2_entry(&encoded[..8]).is_err());
        assert!(decode_l2_entry(&encoded[..encoded.len() - 1]).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0xFF);
        assert!(decode_l2_entry(&trailing).is_err());

        // Verify resolve_l2_cache_dir_from env precedence and disable flags.
        assert_eq!(resolve_l2_cache_dir_from(Some("0"), None, None), None);
        assert_eq!(resolve_l2_cache_dir_from(Some("false"), Some("/tmp/x"), None), None);
        assert_eq!(resolve_l2_cache_dir_from(Some("NO"), None, Some("/tmp/y")), None);
        assert_eq!(resolve_l2_cache_dir_from(Some("off"), None, None), None);
        assert_eq!(
            resolve_l2_cache_dir_from(None, Some("/custom/l2"), Some("/custom/cache")),
            Some(PathBuf::from("/custom/l2"))
        );
        assert_eq!(
            resolve_l2_cache_dir_from(None, Some("   "), Some("/custom/cache")),
            Some(PathBuf::from("/custom/cache"))
        );
        assert_eq!(
            resolve_l2_cache_dir_from(None, None, None),
            Some(std::env::temp_dir().join("gpucxx_l2_cache"))
        );
    }

    #[test]
    fn l2_persistent_cache_promotion_across_daemon_restart() {
        let unique = format!(
            "gpucxx_test_l2_{}_{}",
            std::process::id(),
            L2_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let l2_dir = std::env::temp_dir().join(unique);
        let _ = std::fs::remove_dir_all(&l2_dir);

        let key: u128 = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01;
        let obj_payload = b"\x64\x86\x01\x00l2-persisted-obj".to_vec();
        let dep_payload = b"unit.obj: unit.cpp common.h\n".to_vec();
        let meta_payload = b"99\t1700000123\tcommon.h\n".to_vec();

        // Phase 1: Start daemon #1, put entry into L1 (queued async to L2), stop & join to flush L2.
        {
            let server1 = DaemonServer::bind_with_options(
                "127.0.0.1:0",
                None,
                0,
                Some(l2_dir.clone()),
            )
            .expect("bind daemon #1");
            let addr1 = server1.addr().to_string();

            assert_eq!(daemon_cache_get(&addr1, key).expect("cold miss"), None);
            daemon_cache_put(&addr1, key, &obj_payload, &dep_payload, &meta_payload)
                .expect("put into L1+L2");

            // Immediate L1 hit before restart
            let l1_hit = daemon_cache_get(&addr1, key)
                .expect("L1 hit")
                .expect("entry in L1");
            assert_eq!(l1_hit, (obj_payload.clone(), dep_payload.clone(), meta_payload.clone()));

            daemon_stop(&addr1).expect("stop daemon #1");
            server1.join().expect("daemon #1 flushed L2 and exited cleanly");
        }

        // Verify .gcl2 shard file exists on disk after clean shutdown flush.
        let (_, expected_file) = l2_entry_path(&l2_dir, key);
        assert!(
            expected_file.is_file(),
            "expected flushed L2 file at {}",
            expected_file.display()
        );

        // Phase 2: Start fresh daemon #2 (empty L1 RAM) pointing at the same L2 dir.
        {
            let server2 = DaemonServer::bind_with_options(
                "127.0.0.1:0",
                None,
                0,
                Some(l2_dir.clone()),
            )
            .expect("bind daemon #2");
            let addr2 = server2.addr().to_string();

            // First GET misses L1, hits L2, promotes to L1!
            let promoted = daemon_cache_get(&addr2, key)
                .expect("L2-promoted GET")
                .expect("entry promoted from L2");
            assert_eq!(
                promoted,
                (obj_payload.clone(), dep_payload.clone(), meta_payload.clone())
            );

            let status_after_l2 = daemon_status(&addr2).expect("status after L2 hit");
            assert_eq!(extract_json_u64(&status_after_l2, "l2_hits"), 1);
            assert_eq!(extract_json_u64(&status_after_l2, "cache_hits"), 1);
            assert_eq!(extract_json_u64(&status_after_l2, "l2_writes"), 0);
            assert_eq!(extract_json_u64(&status_after_l2, "idle_timeout_s"), 0);

            // Second GET must be served directly from promoted L1 (l2_hits remains 1, cache_hits becomes 2).
            let l1_again = daemon_cache_get(&addr2, key)
                .expect("post-promotion L1 GET")
                .expect("entry in promoted L1");
            assert_eq!(l1_again, (obj_payload, dep_payload, meta_payload));

            let status_after_l1 = daemon_status(&addr2).expect("status after L1 hit");
            assert_eq!(extract_json_u64(&status_after_l1, "l2_hits"), 1);
            assert_eq!(extract_json_u64(&status_after_l1, "cache_hits"), 2);

            daemon_stop(&addr2).expect("stop daemon #2");
            server2.join().expect("daemon #2 exited cleanly");
        }

        let _ = std::fs::remove_dir_all(&l2_dir);
    }

    #[test]
    fn daemon_idle_timeout_auto_shutdown() {
        let server = DaemonServer::bind_with_options("127.0.0.1:0", None, 1, None)
            .expect("bind daemon with 1s idle timeout");
        let addr = server.addr().to_string();

        // Fast-path probe on already-running daemon must succeed immediately.
        assert!(ensure_daemon_running(&addr));

        // Verify STATUS reports idle_timeout_s=1 and resets activity timer.
        let status = daemon_status(&addr).expect("status on idle-timeout daemon");
        assert_eq!(extract_json_u64(&status, "idle_timeout_s"), 1);

        // Wait for automatic idle shutdown without sending OP_STOP.
        let started_wait = Instant::now();
        server
            .join()
            .expect("daemon should auto-shutdown cleanly on idle timeout");
        let elapsed = started_wait.elapsed();
        assert!(
            elapsed >= Duration::from_millis(900) && elapsed <= Duration::from_secs(4),
            "expected idle shutdown in ~1-2s, took {elapsed:?}"
        );
    }
}
