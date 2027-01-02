use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

const ORT_API_VERSIONS: [u32; 3] = [24, 20, 17];

const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_SESSION_EXECUTION_MODE: usize = 13;
const IDX_DISABLE_MEM_PATTERN: usize = 17;
const IDX_SET_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_THREADS: usize = 24;
const IDX_SET_INTER_OP_THREADS: usize = 25;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_DIMENSIONS_COUNT: usize = 61;
const IDX_GET_DIMENSIONS: usize = 62;
const IDX_GET_TENSOR_SHAPE_ELEM_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_ADD_FREE_DIMENSION_OVERRIDE_BY_NAME: usize = 124;
const IDX_GET_AVAILABLE_PROVIDERS: usize = 125;
const IDX_RELEASE_AVAILABLE_PROVIDERS: usize = 126;
const IDX_ADD_SESSION_CONFIG_ENTRY: usize = 130;
const IDX_RUN_WITH_BINDING: usize = 133;
const IDX_CREATE_IO_BINDING: usize = 134;
const IDX_RELEASE_IO_BINDING: usize = 135;
const IDX_BIND_INPUT: usize = 136;
const IDX_BIND_OUTPUT: usize = 137;
const IDX_GET_EXECUTION_PROVIDER_API: usize = 195;
const IDX_SYNCHRONIZE_BOUND_OUTPUTS: usize = 203;

const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_SEQUENTIAL: c_int = 0;
const ORT_ENABLE_ALL: c_int = 99;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;

#[cfg(windows)]
type OrtChar = u16;
#[cfg(not(windows))]
type OrtChar = c_char;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(u32) -> *const *const c_void,
    get_version_string: unsafe extern "system" fn() -> *const c_char,
}

type FnOrtGetApiBase = unsafe extern "system" fn() -> *const OrtApiBase;
type FnGetErrorMessage = unsafe extern "system" fn(*const c_void) -> *const c_char;
type FnCreateEnv = unsafe extern "system" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
type FnCreateSession =
    unsafe extern "system" fn(*const c_void, *const OrtChar, *const c_void, *mut *mut c_void) -> *mut c_void;
type FnRun = unsafe extern "system" fn(
    *mut c_void,
    *const c_void,
    *const *const c_char,
    *const *const c_void,
    usize,
    *const *const c_char,
    usize,
    *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionOptions = unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void;
type FnSetSessionExecutionMode = unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void;
type FnDisableMemPattern = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
type FnSetGraphOptLevel = unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void;
type FnSetThreads = unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void;
type FnCreateTensorWithData = unsafe extern "system" fn(
    *const c_void,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorMutableData = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetDimensionsCount = unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void;
type FnGetDimensions = unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void;
type FnGetTensorShapeElemCount = unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void;
type FnGetTensorTypeAndShape = unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void;
type FnCreateCpuMemoryInfo = unsafe extern "system" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
type FnRelease = unsafe extern "system" fn(*mut c_void);
type FnAddFreeDimensionOverrideByName =
    unsafe extern "system" fn(*mut c_void, *const c_char, i64) -> *mut c_void;
type FnGetAvailableProviders =
    unsafe extern "system" fn(*mut *mut *mut c_char, *mut c_int) -> *mut c_void;
type FnReleaseAvailableProviders =
    unsafe extern "system" fn(*mut *mut c_char, c_int) -> *mut c_void;
type FnAddSessionConfigEntry =
    unsafe extern "system" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void;
type FnRunWithBinding =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void) -> *mut c_void;
type FnCreateIoBinding =
    unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnBindInput =
    unsafe extern "system" fn(*mut c_void, *const c_char, *const c_void) -> *mut c_void;
type FnBindOutput =
    unsafe extern "system" fn(*mut c_void, *const c_char, *const c_void) -> *mut c_void;
type FnSyncBinding = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
type FnGetExecutionProviderApi =
    unsafe extern "system" fn(*const c_char, u32, *mut *const c_void) -> *mut c_void;
type FnDmlAppendEp = unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void;

#[cfg(windows)]
mod dynlib {
    use std::ffi::{CStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    pub fn open_ort(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let handle = unsafe {
            LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
        };
        if handle.is_null() {
            let code = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryExW failed for '{}' (Win32 error {code})",
                path.display()
            ));
        }
        Ok(handle)
    }

    pub fn get_symbol(handle: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
        let sym = unsafe { GetProcAddress(handle, name.as_ptr()) };
        if sym.is_null() {
            let code = unsafe { GetLastError() };
            return Err(format!(
                "GetProcAddress('{}') failed (Win32 error {code})",
                name.to_string_lossy()
            ));
        }
        Ok(sym)
    }

    pub fn system_directml_available() -> bool {
        let name: Vec<u16> = "DirectML.dll".encode_utf16().chain(Some(0)).collect();
        let handle = unsafe { LoadLibraryW(name.as_ptr()) };
        !handle.is_null()
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 0x0002;
    const RTLD_LOCAL: c_int = 0x0000;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    unsafe fn last_dlerror() -> String {
        let err = unsafe { dlerror() };
        if err.is_null() {
            "unknown dynamic loader error".to_owned()
        } else {
            unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
        }
    }

    pub fn open_ort(path: &Path) -> Result<*mut c_void, String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("invalid path with NUL byte: '{}'", path.display()))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { last_dlerror() };
            return Err(format!("dlopen failed for '{}': {err}", path.display()));
        }
        Ok(handle)
    }

    pub fn get_symbol(handle: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
        let sym = unsafe { dlsym(handle, name.as_ptr()) };
        if sym.is_null() {
            let err = unsafe { last_dlerror() };
            return Err(format!(
                "dlsym('{}') failed: {err}",
                name.to_string_lossy()
            ));
        }
        Ok(sym)
    }

    pub fn system_directml_available() -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtExecBackend {
    Cpu,
    DirectMl,
}

#[inline]
unsafe fn api_slot<T: Copy>(api: *const *const c_void, index: usize) -> T {
    let ptr = unsafe { api.add(index).read() };
    debug_assert!(!ptr.is_null(), "OrtApi slot {index} is null");
    unsafe { std::mem::transmute_copy(&ptr) }
}

unsafe fn check_status(api: *const *const c_void, status: *mut c_void, ctx: &str) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    let get_msg: FnGetErrorMessage = unsafe { api_slot(api, IDX_GET_ERROR_MESSAGE) };
    let release_status: FnRelease = unsafe { api_slot(api, IDX_RELEASE_STATUS) };
    let msg_ptr = unsafe { get_msg(status) };
    let msg = if msg_ptr.is_null() {
        "unknown ORT error".to_owned()
    } else {
        unsafe { CStr::from_ptr(msg_ptr) }.to_string_lossy().into_owned()
    };
    unsafe { release_status(status) };
    Err(format!("{ctx}: {msg}"))
}

fn encode_model_path(path: &Path) -> Result<Vec<OrtChar>, String> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        Ok(path.as_os_str().encode_wide().chain(Some(0)).collect())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("model path contains NUL byte: '{}'", path.display()))?;
        Ok(c.into_bytes_with_nul()
            .into_iter()
            .map(|b| b as c_char)
            .collect())
    }
}

struct SessionOptionsGuard {
    api: *const *const c_void,
    ptr: *mut c_void,
}

impl SessionOptionsGuard {
    fn new(api: *const *const c_void) -> Result<Self, String> {
        let create: FnCreateSessionOptions = unsafe { api_slot(api, IDX_CREATE_SESSION_OPTIONS) };
        let mut opts = ptr::null_mut();
        unsafe { check_status(api, create(&mut opts), "CreateSessionOptions")? };
        Ok(Self { api, ptr: opts })
    }
}

impl Drop for SessionOptionsGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let release: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_SESSION_OPTIONS) };
            unsafe { release(self.ptr) };
        }
    }
}

struct OrtValueGuard {
    api: *const *const c_void,
    ptr: *mut c_void,
}

impl Drop for OrtValueGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let release: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_VALUE) };
            unsafe { release(self.ptr) };
        }
    }
}

struct TensorInfoGuard {
    api: *const *const c_void,
    ptr: *mut c_void,
}

impl Drop for TensorInfoGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let release: FnRelease =
                unsafe { api_slot(self.api, IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO) };
            unsafe { release(self.ptr) };
        }
    }
}

/// Dynamically loaded ONNX Runtime environment cached per canonical library path so
/// the underlying DLL/SO is never unloaded mid-process.
pub struct OrtRuntime {
    api: *const *const c_void,
    api_version: u32,
    env: *mut c_void,
    cpu_mem_info: *mut c_void,
    version_string: String,
}

// ONNX Runtime documents OrtApi*, OrtEnv*, and OrtMemoryInfo* as safe to share across threads.
unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        if !self.cpu_mem_info.is_null() {
            let release: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_MEMORY_INFO) };
            unsafe { release(self.cpu_mem_info) };
        }
        if !self.env.is_null() {
            let release: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_ENV) };
            unsafe { release(self.env) };
        }
    }
}

fn runtime_cache() -> &'static Mutex<HashMap<PathBuf, Arc<OrtRuntime>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OrtRuntime>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

impl OrtRuntime {
    pub fn load(lib_path: &Path) -> Result<Arc<Self>, String> {
        let key = std::fs::canonicalize(lib_path).unwrap_or_else(|_| lib_path.to_path_buf());
        if let Ok(guard) = runtime_cache().lock()
            && let Some(existing) = guard.get(&key)
        {
            return Ok(Arc::clone(existing));
        }

        let handle = dynlib::open_ort(lib_path)?;
        let sym = dynlib::get_symbol(handle, c"OrtGetApiBase")?;
        let get_api_base: FnOrtGetApiBase = unsafe { std::mem::transmute(sym) };
        let base_ptr = unsafe { get_api_base() };
        if base_ptr.is_null() {
            return Err("OrtGetApiBase returned null".to_owned());
        }
        let base = unsafe { &*base_ptr };

        let version_ptr = unsafe { (base.get_version_string)() };
        let version_string = if version_ptr.is_null() {
            "unknown".to_owned()
        } else {
            unsafe { CStr::from_ptr(version_ptr) }
                .to_string_lossy()
                .into_owned()
        };

        let mut chosen_api = ptr::null();
        let mut chosen_ver = 0u32;
        for ver in ORT_API_VERSIONS {
            let candidate = unsafe { (base.get_api)(ver) };
            if !candidate.is_null() {
                chosen_api = candidate;
                chosen_ver = ver;
                break;
            }
        }
        if chosen_api.is_null() {
            return Err(format!(
                "ONNX Runtime {version_string} does not support API versions {ORT_API_VERSIONS:?}"
            ));
        }

        let create_env: FnCreateEnv = unsafe { api_slot(chosen_api, IDX_CREATE_ENV) };
        let mut env = ptr::null_mut();
        unsafe {
            check_status(
                chosen_api,
                create_env(ORT_LOGGING_LEVEL_ERROR, c"rustle-tse".as_ptr(), &mut env),
                "CreateEnv",
            )?;
        }

        let create_mem: FnCreateCpuMemoryInfo =
            unsafe { api_slot(chosen_api, IDX_CREATE_CPU_MEMORY_INFO) };
        let mut cpu_mem_info = ptr::null_mut();
        if let Err(err) = unsafe {
            check_status(
                chosen_api,
                create_mem(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut cpu_mem_info),
                "CreateCpuMemoryInfo",
            )
        } {
            let release_env: FnRelease = unsafe { api_slot(chosen_api, IDX_RELEASE_ENV) };
            unsafe { release_env(env) };
            return Err(err);
        }

        let runtime = Arc::new(Self {
            api: chosen_api,
            api_version: chosen_ver,
            env,
            cpu_mem_info,
            version_string,
        });
        if let Ok(mut guard) = runtime_cache().lock() {
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&runtime));
            return Ok(Arc::clone(entry));
        }
        Ok(runtime)
    }

    #[inline]
    pub fn version(&self) -> &str {
        &self.version_string
    }

    pub fn available_providers(&self) -> Vec<String> {
        let get_providers: FnGetAvailableProviders =
            unsafe { api_slot(self.api, IDX_GET_AVAILABLE_PROVIDERS) };
        let release_providers: FnReleaseAvailableProviders =
            unsafe { api_slot(self.api, IDX_RELEASE_AVAILABLE_PROVIDERS) };
        let mut ptr_arr: *mut *mut c_char = ptr::null_mut();
        let mut count: c_int = 0;
        if unsafe { check_status(self.api, get_providers(&mut ptr_arr, &mut count), "GetAvailableProviders") }
            .is_err()
            || ptr_arr.is_null()
            || count <= 0
        {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let item = unsafe { ptr_arr.add(i).read() };
            if !item.is_null() {
                out.push(unsafe { CStr::from_ptr(item) }.to_string_lossy().into_owned());
            }
        }
        let _ = unsafe { release_providers(ptr_arr, count) };
        out
    }

    unsafe fn dml_append_ep_fn(&self) -> Option<FnDmlAppendEp> {
        let get_ep_api: FnGetExecutionProviderApi =
            unsafe { api_slot(self.api, IDX_GET_EXECUTION_PROVIDER_API) };
        for ver in [self.api_version, 17] {
            let mut ep_api: *const c_void = ptr::null();
            let status = unsafe { get_ep_api(c"DML".as_ptr(), ver, &mut ep_api) };
            if status.is_null() && !ep_api.is_null() {
                let slot0 = unsafe { (ep_api as *const *const c_void).read() };
                if !slot0.is_null() {
                    return Some(unsafe { std::mem::transmute_copy(&slot0) });
                }
            } else if !status.is_null() {
                let release_status: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_STATUS) };
                unsafe { release_status(status) };
            }
        }
        None
    }

    pub fn supports_directml(&self) -> bool {
        if !dynlib::system_directml_available() {
            return false;
        }
        if !self
            .available_providers()
            .iter()
            .any(|p| p == "DmlExecutionProvider")
        {
            return false;
        }
        unsafe { self.dml_append_ep_fn().is_some() }
    }

    fn create_session_raw(
        &self,
        model_path_enc: &[OrtChar],
        opts: *const c_void,
    ) -> Result<*mut c_void, String> {
        let create_sess: FnCreateSession = unsafe { api_slot(self.api, IDX_CREATE_SESSION) };
        let mut session = ptr::null_mut();
        unsafe {
            check_status(
                self.api,
                create_sess(self.env, model_path_enc.as_ptr(), opts, &mut session),
                "CreateSession",
            )?;
        }
        if session.is_null() {
            return Err("CreateSession returned null".to_owned());
        }
        Ok(session)
    }

    pub fn create_session(
        self: &Arc<Self>,
        model_path: &Path,
        prefer_directml: bool,
        intra_threads: usize,
    ) -> Result<(OrtSession, OrtExecBackend), String> {
        self.create_session_with_dim_overrides(model_path, prefer_directml, intra_threads, &[])
    }

    pub fn create_session_with_dim_overrides(
        self: &Arc<Self>,
        model_path: &Path,
        prefer_directml: bool,
        intra_threads: usize,
        dim_overrides: &[(&CStr, i64)],
    ) -> Result<(OrtSession, OrtExecBackend), String> {
        if !model_path.is_file() {
            return Err(format!("ONNX model file not found: '{}'", model_path.display()));
        }
        let encoded = encode_model_path(model_path)?;
        let set_opt: FnSetGraphOptLevel = unsafe { api_slot(self.api, IDX_SET_GRAPH_OPT_LEVEL) };
        let set_exec: FnSetSessionExecutionMode =
            unsafe { api_slot(self.api, IDX_SET_SESSION_EXECUTION_MODE) };
        let disable_mem: FnDisableMemPattern =
            unsafe { api_slot(self.api, IDX_DISABLE_MEM_PATTERN) };
        let set_intra: FnSetThreads = unsafe { api_slot(self.api, IDX_SET_INTRA_OP_THREADS) };
        let set_inter: FnSetThreads = unsafe { api_slot(self.api, IDX_SET_INTER_OP_THREADS) };
        let add_free_dim: FnAddFreeDimensionOverrideByName =
            unsafe { api_slot(self.api, IDX_ADD_FREE_DIMENSION_OVERRIDE_BY_NAME) };
        let release_status: FnRelease = unsafe { api_slot(self.api, IDX_RELEASE_STATUS) };

        let apply_dim_overrides = |opts_ptr: *mut c_void| {
            for &(dim_name, dim_val) in dim_overrides {
                let status = unsafe { add_free_dim(opts_ptr, dim_name.as_ptr(), dim_val) };
                if !status.is_null() {
                    unsafe { release_status(status) };
                }
            }
        };

        if prefer_directml && self.supports_directml() {
            let dml_attempt = (|| -> Result<*mut c_void, String> {
                let opts = SessionOptionsGuard::new(self.api)?;
                unsafe {
                    check_status(
                        self.api,
                        set_opt(opts.ptr, ORT_ENABLE_ALL),
                        "SetSessionGraphOptimizationLevel(DML)",
                    )?;
                    check_status(
                        self.api,
                        set_exec(opts.ptr, ORT_SEQUENTIAL),
                        "SetSessionExecutionMode(DML)",
                    )?;
                    check_status(self.api, disable_mem(opts.ptr), "DisableMemPattern(DML)")?;
                    apply_dim_overrides(opts.ptr);
                    let append_dml = self
                        .dml_append_ep_fn()
                        .ok_or_else(|| "OrtDmlApi unavailable".to_owned())?;
                    check_status(
                        self.api,
                        append_dml(opts.ptr, 0),
                        "SessionOptionsAppendExecutionProvider_DML",
                    )?;
                }
                self.create_session_raw(&encoded, opts.ptr)
            })();
            if let Ok(sess) = dml_attempt {
                return Ok((
                    OrtSession {
                        runtime: Arc::clone(self),
                        session: sess,
                    },
                    OrtExecBackend::DirectMl,
                ));
            }
        }

        let opts = SessionOptionsGuard::new(self.api)?;
        let threads = intra_threads.clamp(1, 16) as c_int;
        let add_cfg: FnAddSessionConfigEntry =
            unsafe { api_slot(self.api, IDX_ADD_SESSION_CONFIG_ENTRY) };
        unsafe {
            check_status(
                self.api,
                set_opt(opts.ptr, ORT_ENABLE_ALL),
                "SetSessionGraphOptimizationLevel(CPU)",
            )?;
            check_status(
                self.api,
                set_exec(opts.ptr, ORT_SEQUENTIAL),
                "SetSessionExecutionMode(CPU)",
            )?;
            check_status(self.api, set_intra(opts.ptr, threads), "SetIntraOpNumThreads")?;
            check_status(self.api, set_inter(opts.ptr, 1), "SetInterOpNumThreads")?;
            apply_dim_overrides(opts.ptr);
            if threads > 1 {
                check_status(
                    self.api,
                    add_cfg(
                        opts.ptr,
                        c"session.intra_op.allow_spinning".as_ptr(),
                        c"0".as_ptr(),
                    ),
                    "AddSessionConfigEntry(allow_spinning)",
                )?;
            }
        }
        let sess = self.create_session_raw(&encoded, opts.ptr)?;
        Ok((
            OrtSession {
                runtime: Arc::clone(self),
                session: sess,
            },
            OrtExecBackend::Cpu,
        ))
    }
}

pub struct OrtIoBinding {
    runtime: Arc<OrtRuntime>,
    ptr: *mut c_void,
    pinned_values: Vec<OrtValueGuard>,
}

// Bound OrtIoBinding is accessed exclusively via &mut self alongside its owning session.
unsafe impl Send for OrtIoBinding {}

impl Drop for OrtIoBinding {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let release: FnRelease =
                unsafe { api_slot(self.runtime.api, IDX_RELEASE_IO_BINDING) };
            unsafe { release(self.ptr) };
            self.ptr = ptr::null_mut();
        }
        // `pinned_values` drops after `ReleaseIoBinding`.
    }
}

impl OrtIoBinding {
    /// Binds a static input buffer once so ORT/DirectML uploads it once instead of every run.
    ///
    /// # Safety
    /// Caller must ensure `data` stays alive at a stable memory address until after this
    /// `OrtIoBinding` is dropped.
    pub unsafe fn bind_static_input_f32(
        &mut self,
        name: &CStr,
        shape: &[i64],
        data: &[f32],
    ) -> Result<(), String> {
        let api = self.runtime.api;
        let create_tensor: FnCreateTensorWithData =
            unsafe { api_slot(api, IDX_CREATE_TENSOR_WITH_DATA) };
        let bind_input: FnBindInput = unsafe { api_slot(api, IDX_BIND_INPUT) };
        let mut tensor = ptr::null_mut();
        unsafe {
            check_status(
                api,
                create_tensor(
                    self.runtime.cpu_mem_info,
                    data.as_ptr() as *mut c_void,
                    std::mem::size_of_val(data),
                    shape.as_ptr(),
                    shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut tensor,
                ),
                "CreateTensorWithDataAsOrtValue(static input)",
            )?;
        }
        let guard = OrtValueGuard { api, ptr: tensor };
        unsafe {
            check_status(
                api,
                bind_input(self.ptr, name.as_ptr(), guard.ptr),
                "OrtIoBinding::BindInput(static)",
            )?;
        }
        self.pinned_values.push(guard);
        Ok(())
    }

    /// Binds a pre-allocated output buffer once to avoid per-run output heap allocations.
    ///
    /// # Safety
    /// Caller must ensure `data` stays alive at a stable memory address until after this
    /// `OrtIoBinding` is dropped.
    pub unsafe fn bind_output_f32(
        &mut self,
        name: &CStr,
        shape: &[i64],
        data: &mut [f32],
    ) -> Result<(), String> {
        let api = self.runtime.api;
        let create_tensor: FnCreateTensorWithData =
            unsafe { api_slot(api, IDX_CREATE_TENSOR_WITH_DATA) };
        let bind_output: FnBindOutput = unsafe { api_slot(api, IDX_BIND_OUTPUT) };
        let mut tensor = ptr::null_mut();
        unsafe {
            check_status(
                api,
                create_tensor(
                    self.runtime.cpu_mem_info,
                    data.as_mut_ptr() as *mut c_void,
                    std::mem::size_of_val(data),
                    shape.as_ptr(),
                    shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut tensor,
                ),
                "CreateTensorWithDataAsOrtValue(output)",
            )?;
        }
        let guard = OrtValueGuard { api, ptr: tensor };
        unsafe {
            check_status(
                api,
                bind_output(self.ptr, name.as_ptr(), guard.ptr),
                "OrtIoBinding::BindOutput",
            )?;
        }
        self.pinned_values.push(guard);
        Ok(())
    }
}

pub struct OrtSession {
    runtime: Arc<OrtRuntime>,
    session: *mut c_void,
}

// OrtSession::run_f32 takes &mut self, preventing concurrent execution on the same session.
unsafe impl Send for OrtSession {}

impl Drop for OrtSession {
    fn drop(&mut self) {
        if !self.session.is_null() {
            let release: FnRelease =
                unsafe { api_slot(self.runtime.api, IDX_RELEASE_SESSION) };
            unsafe { release(self.session) };
        }
    }
}

pub type OrtTensorOutput = (Vec<i64>, Vec<f32>);

impl OrtSession {
    pub fn create_io_binding(&self) -> Result<OrtIoBinding, String> {
        let api = self.runtime.api;
        let create_fn: FnCreateIoBinding = unsafe { api_slot(api, IDX_CREATE_IO_BINDING) };
        let mut binding = ptr::null_mut();
        unsafe {
            check_status(
                api,
                create_fn(self.session, &mut binding),
                "CreateIoBinding",
            )?;
        }
        if binding.is_null() {
            return Err("CreateIoBinding returned null".to_owned());
        }
        Ok(OrtIoBinding {
            runtime: Arc::clone(&self.runtime),
            ptr: binding,
            pinned_values: Vec::new(),
        })
    }

    pub fn run_with_binding(
        &mut self,
        binding: &mut OrtIoBinding,
        dynamic_inputs: &[(&CStr, &[i64], &[f32])],
    ) -> Result<(), String> {
        let api = self.runtime.api;
        let create_tensor: FnCreateTensorWithData =
            unsafe { api_slot(api, IDX_CREATE_TENSOR_WITH_DATA) };
        let bind_input: FnBindInput = unsafe { api_slot(api, IDX_BIND_INPUT) };
        let run_with_binding_fn: FnRunWithBinding =
            unsafe { api_slot(api, IDX_RUN_WITH_BINDING) };

        let mut temp_guards = Vec::with_capacity(dynamic_inputs.len());
        for &(name, shape, data) in dynamic_inputs {
            let mut tensor = ptr::null_mut();
            unsafe {
                check_status(
                    api,
                    create_tensor(
                        self.runtime.cpu_mem_info,
                        data.as_ptr() as *mut c_void,
                        std::mem::size_of_val(data),
                        shape.as_ptr(),
                        shape.len(),
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        &mut tensor,
                    ),
                    "CreateTensorWithDataAsOrtValue(dynamic input)",
                )?;
            }
            let guard = OrtValueGuard { api, ptr: tensor };
            unsafe {
                check_status(
                    api,
                    bind_input(binding.ptr, name.as_ptr(), guard.ptr),
                    "OrtIoBinding::BindInput(dynamic)",
                )?;
            }
            temp_guards.push(guard);
        }

        unsafe {
            check_status(
                api,
                run_with_binding_fn(self.session, ptr::null(), binding.ptr),
                "OrtSession::RunWithBinding",
            )?;
        }

        if self.runtime.api_version >= 17 {
            let sync_out: FnSyncBinding =
                unsafe { api_slot(api, IDX_SYNCHRONIZE_BOUND_OUTPUTS) };
            let status = unsafe { sync_out(binding.ptr) };
            if !status.is_null() {
                let release_status: FnRelease = unsafe { api_slot(api, IDX_RELEASE_STATUS) };
                unsafe { release_status(status) };
            }
        }

        drop(temp_guards);
        Ok(())
    }
    pub fn run_f32(
        &mut self,
        inputs: &[(&str, &[i64], &[f32])],
        output_names: &[&str],
    ) -> Result<Vec<OrtTensorOutput>, String> {
        let api = self.runtime.api;
        let create_tensor: FnCreateTensorWithData =
            unsafe { api_slot(api, IDX_CREATE_TENSOR_WITH_DATA) };
        let run_fn: FnRun = unsafe { api_slot(api, IDX_RUN) };
        let get_type_shape: FnGetTensorTypeAndShape =
            unsafe { api_slot(api, IDX_GET_TENSOR_TYPE_AND_SHAPE) };
        let get_dim_count: FnGetDimensionsCount =
            unsafe { api_slot(api, IDX_GET_DIMENSIONS_COUNT) };
        let get_dims: FnGetDimensions = unsafe { api_slot(api, IDX_GET_DIMENSIONS) };
        let get_elem_count: FnGetTensorShapeElemCount =
            unsafe { api_slot(api, IDX_GET_TENSOR_SHAPE_ELEM_COUNT) };
        let get_mut_data: FnGetTensorMutableData =
            unsafe { api_slot(api, IDX_GET_TENSOR_MUTABLE_DATA) };

        let mut in_cnames = Vec::with_capacity(inputs.len());
        let mut in_guards = Vec::with_capacity(inputs.len());
        let mut in_ptrs = Vec::with_capacity(inputs.len());

        for &(name, shape, data) in inputs {
            let c_name =
                CString::new(name).map_err(|_| format!("input name contains NUL: {name}"))?;
            let mut tensor = ptr::null_mut();
            let byte_len = std::mem::size_of_val(data);
            unsafe {
                check_status(
                    api,
                    create_tensor(
                        self.runtime.cpu_mem_info,
                        data.as_ptr() as *mut c_void,
                        byte_len,
                        shape.as_ptr(),
                        shape.len(),
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        &mut tensor,
                    ),
                    "CreateTensorWithDataAsOrtValue",
                )?;
            }
            in_cnames.push(c_name);
            in_ptrs.push(tensor as *const c_void);
            in_guards.push(OrtValueGuard { api, ptr: tensor });
        }

        let in_name_ptrs: Vec<*const c_char> = in_cnames.iter().map(|s| s.as_ptr()).collect();
        let mut out_cnames = Vec::with_capacity(output_names.len());
        for &name in output_names {
            out_cnames.push(
                CString::new(name).map_err(|_| format!("output name contains NUL: {name}"))?,
            );
        }
        let out_name_ptrs: Vec<*const c_char> = out_cnames.iter().map(|s| s.as_ptr()).collect();
        let mut out_raw_ptrs: Vec<*mut c_void> = vec![ptr::null_mut(); output_names.len()];

        unsafe {
            check_status(
                api,
                run_fn(
                    self.session,
                    ptr::null(),
                    in_name_ptrs.as_ptr(),
                    in_ptrs.as_ptr(),
                    in_ptrs.len(),
                    out_name_ptrs.as_ptr(),
                    out_name_ptrs.len(),
                    out_raw_ptrs.as_mut_ptr(),
                ),
                "OrtSession::Run",
            )?;
        }

        // Wrap every returned OrtValue immediately so early error returns never leak.
        let out_guards: Vec<OrtValueGuard> = out_raw_ptrs
            .into_iter()
            .map(|p| OrtValueGuard { api, ptr: p })
            .collect();

        // Keep input guards alive strictly through Run completion.
        drop(in_guards);

        let mut results = Vec::with_capacity(out_guards.len());
        for guard in &out_guards {
            if guard.ptr.is_null() {
                return Err("ORT returned null output tensor".to_owned());
            }
            let mut info_ptr = ptr::null_mut();
            unsafe {
                check_status(
                    api,
                    get_type_shape(guard.ptr, &mut info_ptr),
                    "GetTensorTypeAndShape",
                )?;
            }
            let info_guard = TensorInfoGuard { api, ptr: info_ptr };

            let mut ndim: usize = 0;
            unsafe {
                check_status(
                    api,
                    get_dim_count(info_guard.ptr, &mut ndim),
                    "GetDimensionsCount",
                )?;
            }
            let mut shape = vec![0i64; ndim];
            if ndim > 0 {
                unsafe {
                    check_status(
                        api,
                        get_dims(info_guard.ptr, shape.as_mut_ptr(), ndim),
                        "GetDimensions",
                    )?;
                }
            }
            let mut elem_count: usize = 0;
            unsafe {
                check_status(
                    api,
                    get_elem_count(info_guard.ptr, &mut elem_count),
                    "GetTensorShapeElementCount",
                )?;
            }

            let data = if elem_count == 0 {
                Vec::new()
            } else {
                let mut raw_data = ptr::null_mut();
                unsafe {
                    check_status(
                        api,
                        get_mut_data(guard.ptr, &mut raw_data),
                        "GetTensorMutableData",
                    )?;
                }
                if raw_data.is_null() {
                    return Err("ORT output tensor data pointer is null".to_owned());
                }
                unsafe { std::slice::from_raw_parts(raw_data as *const f32, elem_count) }.to_vec()
            };
            results.push((shape, data));
        }
        Ok(results)
    }
}

pub fn probe_directml_runtime(runtime_path: &Path) -> Result<bool, String> {
    let rt = OrtRuntime::load(runtime_path)?;
    Ok(rt.supports_directml())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ort_lib_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("RUSTLE_TEST_ORT_LIB") {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
        let spike = PathBuf::from(
            "/tmp/tse_spike/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        );
        spike.is_file().then_some(spike)
    }

    #[test]
    fn load_missing_library_returns_error() {
        let err = OrtRuntime::load(Path::new("/nonexistent/path/libonnxruntime_missing.so"))
            .err()
            .expect("missing ORT library must return Err");
        assert!(
            !err.is_empty() && err != "not implemented",
            "expected descriptive load error, got: {err}"
        );
    }

    #[test]
    fn linux_real_ort_load_and_run_voxlock_enroll_if_present() {
        let Some(lib_path) = test_ort_lib_path() else {
            return;
        };
        let model_path = Path::new("/tmp/tse_spike/models/voxlock/enroll.onnx");
        if !model_path.is_file() {
            return;
        }
        let rt = OrtRuntime::load(&lib_path).expect("failed to load real ORT library");
        assert!(!rt.version().is_empty(), "ORT version string should be non-empty");
        let providers = rt.available_providers();
        assert!(
            providers.iter().any(|p| p == "CPUExecutionProvider"),
            "expected CPUExecutionProvider in {providers:?}"
        );
        let (mut sess, backend) = rt
            .create_session(model_path, false, 2)
            .expect("failed to create enroll.onnx session");
        assert_eq!(backend, OrtExecBackend::Cpu);

        let enroll_wav = vec![0.01f32; 48_000];
        let outputs = sess
            .run_f32(&[("enroll", &[1, 48_000], &enroll_wav)], &["enroll_n", "k", "v"])
            .expect("failed to run enroll.onnx");
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].0, vec![257, 376]);
        assert_eq!(outputs[1].0, vec![32, 2, 64, 298]);
        assert_eq!(outputs[2].0, vec![32, 2, 298, 64]);
        for (idx, (_, data)) in outputs.iter().enumerate() {
            assert!(
                data.iter().all(|v| v.is_finite()),
                "output {idx} contained non-finite values"
            );
        }
    }
}
