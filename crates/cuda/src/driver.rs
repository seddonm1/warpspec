//! The CUDA driver API, loaded from the NVIDIA driver's own library when first needed, with
//! the few safe wrappers a BFS host loop needs: a device and its primary context, modules,
//! u64-word buffers and kernel launches
//!
//! Nothing here links CUDA, so the crate builds where no driver is installed. Loading the
//! library and resolving its entry points calls none of them; the first call is `cuInit`,
//! made once by [`Driver::device`] or [`Driver::device_count`]
//!
//! Every call runs on the legacy default stream, so a copy waits for the kernels launched
//! before it and a download sees their writes without an explicit synchronize. A [`Device`]
//! and what it hands out are tied to the thread that made them (none is `Send`), because a
//! context is current per thread; each call makes its device's context current first, so
//! several devices can share a thread

use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use libloading::Library;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
const CUDA_ERROR_NO_DEVICE: CuResult = 100;
// CUdevice_attribute values from cuda.h
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// Why the CUDA driver could not be loaded or a call to it failed
#[derive(Clone, Debug)]
pub enum DriverError {
    /// No driver library loaded; each candidate tried and why it failed
    Missing(Vec<String>),
    /// The driver library lacks an entry point, so it predates what warpspec needs
    Symbol {
        /// The entry point
        name: &'static str,
        /// The library it is missing from
        path: String,
    },
    /// A driver call returned an error
    Call {
        /// The entry point that failed
        call: &'static str,
        /// The `CUresult` it returned
        code: i32,
        /// The driver's name for the code, such as `CUDA_ERROR_OUT_OF_MEMORY`
        name: String,
        /// The driver's description of the code
        text: String,
    },
    /// The device ordinal is not below the number of devices
    NoDevice {
        /// The ordinal asked for
        ordinal: usize,
        /// How many devices the driver sees
        count: usize,
    },
    /// The arguments to a wrapper were wrong before the driver was asked
    Invalid {
        /// The wrapper or entry point refused
        call: &'static str,
        /// What was wrong
        why: String,
    },
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(tried) => {
                write!(
                    f,
                    "could not load the CUDA driver library, which --gpu needs to run on an NVIDIA \
                     GPU; install the NVIDIA driver or set WARPSPEC_LIBCUDA to the library's path"
                )?;
                if tried.is_empty() {
                    write!(f, " (this platform has no CUDA driver)")
                } else {
                    write!(f, ". Tried:\n  {}", tried.join("\n  "))
                }
            }
            Self::Symbol { name, path } => write!(
                f,
                "the CUDA driver library {path} has no {name}; update the NVIDIA driver"
            ),
            Self::Call {
                call,
                code,
                name,
                text,
            } => write!(f, "{call} failed: {name} ({text}, code {code})"),
            Self::NoDevice { ordinal, count } => write!(
                f,
                "no CUDA device {ordinal}: the driver sees {count} device{}",
                if *count == 1 { "" } else { "s" }
            ),
            Self::Invalid { call, why } => write!(f, "{call}: {why}"),
        }
    }
}

impl std::error::Error for DriverError {}

impl DriverError {
    /// Whether the driver ran out of device memory, which a caller can answer with a
    /// smaller search rather than a failure
    pub fn is_out_of_memory(&self) -> bool {
        matches!(
            self,
            Self::Call {
                code: CUDA_ERROR_OUT_OF_MEMORY,
                ..
            }
        )
    }

    /// Whether the driver sees no CUDA device at all, as `cuInit` reports on a machine whose
    /// GPUs are hidden or absent
    pub fn is_no_device(&self) -> bool {
        matches!(
            self,
            Self::Call {
                code: CUDA_ERROR_NO_DEVICE,
                ..
            }
        )
    }
}

/// The library names to try: an explicit WARPSPEC_LIBCUDA alone, else the driver's names on
/// this platform for the loader to search
fn candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("WARPSPEC_LIBCUDA").filter(|p| !p.is_empty()) {
        return vec![PathBuf::from(p)];
    }
    let names: &[&str] = if cfg!(windows) {
        &["nvcuda.dll"]
    } else if cfg!(target_os = "macos") {
        // NVIDIA has shipped no CUDA driver for macOS since 10.13
        &[]
    } else {
        // the unversioned name exists only with the development package, so the soname first
        &["libcuda.so.1", "libcuda.so"]
    };
    names.iter().map(PathBuf::from).collect()
}

type InitFn = unsafe extern "system" fn(c_uint) -> CuResult;
type IntOutFn = unsafe extern "system" fn(*mut c_int) -> CuResult;
type DeviceGetFn = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
type DeviceGetNameFn = unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type DeviceGetAttributeFn = unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type DeviceTotalMemFn = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
type PrimaryCtxRetainFn = unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult;
type PrimaryCtxReleaseFn = unsafe extern "system" fn(CuDevice) -> CuResult;
type CtxSetCurrentFn = unsafe extern "system" fn(CuContext) -> CuResult;
type CtxSynchronizeFn = unsafe extern "system" fn() -> CuResult;
type MemGetInfoFn = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;
type ModuleLoadDataExFn = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type ModuleUnloadFn = unsafe extern "system" fn(CuModule) -> CuResult;
type ModuleGetFunctionFn =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type MemAllocFn = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
type MemFreeFn = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
type MemcpyHtoDFn = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type MemcpyDtoHFn = unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type MemcpyDtoDFn = unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
type MemsetD8Fn = unsafe extern "system" fn(CuDevicePtr, u8, usize) -> CuResult;
type LaunchKernelFn = unsafe extern "system" fn(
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
) -> CuResult;
type ErrorTextFn = unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult;

/// The resolved entry points, valid while `_lib` is loaded
struct Api {
    init: InitFn,
    driver_get_version: IntOutFn,
    device_get_count: IntOutFn,
    device_get: DeviceGetFn,
    device_get_name: DeviceGetNameFn,
    device_get_attribute: DeviceGetAttributeFn,
    device_total_mem: DeviceTotalMemFn,
    primary_ctx_retain: PrimaryCtxRetainFn,
    primary_ctx_release: PrimaryCtxReleaseFn,
    ctx_set_current: CtxSetCurrentFn,
    ctx_synchronize: CtxSynchronizeFn,
    mem_get_info: MemGetInfoFn,
    module_load_data_ex: ModuleLoadDataExFn,
    module_unload: ModuleUnloadFn,
    module_get_function: ModuleGetFunctionFn,
    mem_alloc: MemAllocFn,
    mem_free: MemFreeFn,
    memcpy_htod: MemcpyHtoDFn,
    memcpy_dtoh: MemcpyDtoHFn,
    memcpy_dtod: MemcpyDtoDFn,
    memset_d8: MemsetD8Fn,
    launch_kernel: LaunchKernelFn,
    get_error_name: ErrorTextFn,
    get_error_string: ErrorTextFn,
    /// cuInit's outcome, which every later call needs and which runs once per process
    init_result: OnceLock<Result<(), DriverError>>,
    /// The library's file, for reports
    path: String,
    // dropped last, after the copies of its entry points above are unreachable
    _lib: Library,
}

impl Api {
    fn load(lib: Library, path: String) -> Result<Self, DriverError> {
        macro_rules! sym {
            ($name:literal) => {{
                // SAFETY: each field's type is the entry point's C signature from cuda.h, and
                // the copied pointer lives in the same struct as the library it points into
                let s = unsafe { lib.get(concat!($name, "\0").as_bytes()) };
                *s.map_err(|_| DriverError::Symbol {
                    name: $name,
                    path: path.clone(),
                })?
            }};
        }
        Ok(Self {
            init: sym!("cuInit"),
            driver_get_version: sym!("cuDriverGetVersion"),
            device_get_count: sym!("cuDeviceGetCount"),
            device_get: sym!("cuDeviceGet"),
            device_get_name: sym!("cuDeviceGetName"),
            device_get_attribute: sym!("cuDeviceGetAttribute"),
            device_total_mem: sym!("cuDeviceTotalMem_v2"),
            primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
            primary_ctx_release: sym!("cuDevicePrimaryCtxRelease_v2"),
            ctx_set_current: sym!("cuCtxSetCurrent"),
            ctx_synchronize: sym!("cuCtxSynchronize"),
            mem_get_info: sym!("cuMemGetInfo_v2"),
            module_load_data_ex: sym!("cuModuleLoadDataEx"),
            module_unload: sym!("cuModuleUnload"),
            module_get_function: sym!("cuModuleGetFunction"),
            mem_alloc: sym!("cuMemAlloc_v2"),
            mem_free: sym!("cuMemFree_v2"),
            memcpy_htod: sym!("cuMemcpyHtoD_v2"),
            memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
            memcpy_dtod: sym!("cuMemcpyDtoD_v2"),
            memset_d8: sym!("cuMemsetD8_v2"),
            launch_kernel: sym!("cuLaunchKernel"),
            get_error_name: sym!("cuGetErrorName"),
            get_error_string: sym!("cuGetErrorString"),
            init_result: OnceLock::new(),
            path,
            _lib: lib,
        })
    }

    /// The driver's text for `code` from `f`, or None when it has none
    fn error_text(f: ErrorTextFn, code: CuResult) -> Option<String> {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: p is a valid out pointer; the driver stores a static string or nothing
        let r = unsafe { f(code, &mut p) };
        if r != CUDA_SUCCESS || p.is_null() {
            return None;
        }
        // SAFETY: the driver's error strings are static and NUL-terminated
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    fn check(&self, call: &'static str, code: CuResult) -> Result<(), DriverError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        Err(DriverError::Call {
            call,
            code,
            name: Self::error_text(self.get_error_name, code)
                .unwrap_or_else(|| "CUDA_ERROR_UNKNOWN".into()),
            text: Self::error_text(self.get_error_string, code)
                .unwrap_or_else(|| "no description".into()),
        })
    }

    fn ensure_init(&self) -> Result<(), DriverError> {
        self.init_result
            .get_or_init(|| {
                // SAFETY: cuInit takes only flags, which must be 0
                self.check("cuInit", unsafe { (self.init)(0) })
            })
            .clone()
    }
}

/// A loaded CUDA driver library; cheap to clone, and usable from any thread
#[derive(Clone)]
pub struct Driver {
    api: Arc<Api>,
}

impl fmt::Debug for Driver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Driver")
            .field("path", &self.api.path)
            .finish()
    }
}

impl Driver {
    /// The first driver library that loads with every entry point warpspec uses; calls
    /// nothing in it
    pub fn load() -> Result<Self, DriverError> {
        let mut tried = Vec::new();
        for path in candidates() {
            // SAFETY: loading the driver runs only its own initializers
            match unsafe { Library::new(&path) } {
                Ok(lib) => {
                    let api = Api::load(lib, path.display().to_string())?;
                    return Ok(Self { api: Arc::new(api) });
                }
                Err(e) => tried.push(format!("{}: {e}", path.display())),
            }
        }
        Err(DriverError::Missing(tried))
    }

    /// The library's file, for reports
    pub fn path(&self) -> &str {
        &self.api.path
    }

    /// The CUDA version the driver supports, major and minor, such as (13, 2)
    pub fn version(&self) -> Result<(i32, i32), DriverError> {
        let mut v = 0;
        // SAFETY: v is a valid out pointer; this call needs no cuInit
        self.api.check("cuDriverGetVersion", unsafe {
            (self.api.driver_get_version)(&mut v)
        })?;
        Ok((v / 1000, v % 1000 / 10))
    }

    /// How many CUDA devices the driver sees
    pub fn device_count(&self) -> Result<usize, DriverError> {
        self.api.ensure_init()?;
        let mut n = 0;
        // SAFETY: n is a valid out pointer, after cuInit
        self.api.check("cuDeviceGetCount", unsafe {
            (self.api.device_get_count)(&mut n)
        })?;
        Ok(usize::try_from(n).unwrap_or(0))
    }

    /// What the driver reports of device `ordinal`, which CUDA_VISIBLE_DEVICES and
    /// CUDA_DEVICE_ORDER number, without creating a context on it
    pub fn info(&self, ordinal: usize) -> Result<DeviceInfo, DriverError> {
        self.info_of(ordinal).map(|(info, _)| info)
    }

    /// [`Driver::info`] for every device the driver sees, in ordinal order
    pub fn devices(&self) -> Result<Vec<DeviceInfo>, DriverError> {
        (0..self.device_count()?).map(|i| self.info(i)).collect()
    }

    fn info_of(&self, ordinal: usize) -> Result<(DeviceInfo, CuDevice), DriverError> {
        let count = self.device_count()?;
        if ordinal >= count {
            return Err(DriverError::NoDevice { ordinal, count });
        }
        let api = &self.api;
        let mut dev: CuDevice = 0;
        // SAFETY: dev is a valid out pointer and ordinal is below the device count
        api.check("cuDeviceGet", unsafe {
            (api.device_get)(&mut dev, ordinal as c_int)
        })?;

        let mut name = [0 as c_char; 256];
        // SAFETY: name holds the 256 bytes passed as its length
        api.check("cuDeviceGetName", unsafe {
            (api.device_get_name)(name.as_mut_ptr(), name.len() as c_int, dev)
        })?;
        // SAFETY: the driver NUL-terminates the name within the buffer
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let attr = |a: c_int| -> Result<i32, DriverError> {
            let mut v = 0;
            // SAFETY: v is a valid out pointer and dev a device the driver returned
            api.check("cuDeviceGetAttribute", unsafe {
                (api.device_get_attribute)(&mut v, a, dev)
            })?;
            Ok(v)
        };
        let cc = (
            attr(ATTR_COMPUTE_CAPABILITY_MAJOR)?,
            attr(ATTR_COMPUTE_CAPABILITY_MINOR)?,
        );
        let multiprocessors = attr(ATTR_MULTIPROCESSOR_COUNT)?;
        let mut total_mem = 0usize;
        // SAFETY: total_mem is a valid out pointer
        api.check("cuDeviceTotalMem_v2", unsafe {
            (api.device_total_mem)(&mut total_mem, dev)
        })?;
        let info = DeviceInfo {
            ordinal,
            name,
            cc,
            multiprocessors,
            total_mem,
        };
        Ok((info, dev))
    }

    /// Device `ordinal` with its primary context retained and current on this thread
    pub fn device(&self, ordinal: usize) -> Result<Device, DriverError> {
        let (info, dev) = self.info_of(ordinal)?;
        let api = &self.api;
        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: ctx is a valid out pointer; the retain is released when DeviceCtx drops
        api.check("cuDevicePrimaryCtxRetain", unsafe {
            (api.primary_ctx_retain)(&mut ctx, dev)
        })?;
        let ctx = Rc::new(DeviceCtx {
            api: self.api.clone(),
            dev,
            ctx,
        });
        ctx.bind()?;
        Ok(Device { ctx, info })
    }
}

/// A device as the driver describes it, read with no context on it
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// The ordinal the driver numbers it by, after CUDA_VISIBLE_DEVICES
    pub ordinal: usize,
    /// The marketing name, such as `NVIDIA GeForce RTX 5090`
    pub name: String,
    /// The compute capability, major and minor
    pub cc: (i32, i32),
    /// Streaming multiprocessors
    pub multiprocessors: i32,
    /// Device memory in bytes
    pub total_mem: usize,
}

impl DeviceInfo {
    /// The real architecture of the compute capability, such as `sm_120`
    pub fn arch(&self) -> String {
        format!("sm_{}{}", self.cc.0, self.cc.1)
    }
}

/// A retained primary context, released when the last handle drops
struct DeviceCtx {
    api: Arc<Api>,
    dev: CuDevice,
    ctx: CuContext,
}

impl DeviceCtx {
    /// Makes the context current on this thread, which is cheap and needed only when this
    /// thread last used another device
    fn bind(&self) -> Result<(), DriverError> {
        // SAFETY: ctx is a retained primary context
        self.api.check("cuCtxSetCurrent", unsafe {
            (self.api.ctx_set_current)(self.ctx)
        })
    }

    fn call(&self, call: &'static str, code: CuResult) -> Result<(), DriverError> {
        self.api.check(call, code)
    }
}

impl Drop for DeviceCtx {
    fn drop(&mut self) {
        // SAFETY: balances the retain in Driver::device; modules and buffers hold this
        // context alive, so none is left on it
        unsafe { (self.api.primary_ctx_release)(self.dev) };
    }
}

/// A CUDA device with its primary context
pub struct Device {
    ctx: Rc<DeviceCtx>,
    info: DeviceInfo,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.info.ordinal)
            .field("name", &self.info.name)
            .field("arch", &self.arch())
            .finish()
    }
}

/// `CU_JIT_OPTIMIZATION_LEVEL` in `CUjit_option`
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

/// The JIT optimisation level `WARPSPEC_PTX_OPT_LEVEL` sets for loading PTX: none when it is
/// unset or empty, so the driver keeps its default (4). Lower levels JIT a large module much
/// faster. A value that is not 0 to 4 is the error, naming the variable
pub fn ptx_opt_level() -> Result<Option<c_uint>, String> {
    parse_ptx_opt_level(std::env::var_os("WARPSPEC_PTX_OPT_LEVEL").as_deref())
}

/// [`ptx_opt_level`] for `WARPSPEC_PTX_OPT_LEVEL` set to `value`
fn parse_ptx_opt_level(value: Option<&OsStr>) -> Result<Option<c_uint>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    match value.to_str().and_then(|v| v.parse::<c_uint>().ok()) {
        Some(level @ 0..=4) => Ok(Some(level)),
        _ => Err(format!(
            "WARPSPEC_PTX_OPT_LEVEL={} is not a JIT optimisation level, 0 to 4",
            value.to_string_lossy()
        )),
    }
}

/// A kernel image for [`Device::load_module`]: PTX text, or a CUBIN the driver loads as is
pub struct Image {
    kind: ImageKind,
}

enum ImageKind {
    Ptx(CString),
    // in u64 words, since the driver reads the ELF's headers in place and an aligned copy
    // spares it any unaligned access; the length in bytes rides alongside
    Cubin(Vec<u64>, usize),
}

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];

impl Image {
    /// PTX text, which the driver JIT-compiles for the device
    pub fn ptx(text: &str) -> Result<Self, DriverError> {
        let text = CString::new(text).map_err(|_| DriverError::Invalid {
            call: "Image::ptx",
            why: "the PTX contains a NUL byte".into(),
        })?;
        Ok(Self {
            kind: ImageKind::Ptx(text),
        })
    }

    /// A CUBIN, as NVRTC returns for a real architecture; refused unless it is a 64-bit ELF
    /// whose header tables and sections lie inside `bytes`, since the driver trusts the
    /// header's sizes and would read past a truncated image
    pub fn cubin(bytes: &[u8]) -> Result<Self, DriverError> {
        check_elf(bytes).map_err(|why| DriverError::Invalid {
            call: "Image::cubin",
            why: format!("not a CUBIN: {why}"),
        })?;
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        for (w, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            *w = u64::from_ne_bytes(b);
        }
        Ok(Self {
            kind: ImageKind::Cubin(words, bytes.len()),
        })
    }

    fn as_ptr(&self) -> *const c_void {
        match &self.kind {
            ImageKind::Ptx(text) => text.as_ptr().cast(),
            ImageKind::Cubin(words, _) => words.as_ptr().cast(),
        }
    }
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ImageKind::Ptx(text) => write!(f, "Image::Ptx({} bytes)", text.as_bytes().len()),
            ImageKind::Cubin(_, len) => write!(f, "Image::Cubin({len} bytes)"),
        }
    }
}

/// Checks that `b` is a little-endian ELF64 whose program and section header tables, and
/// every section with file contents, lie inside it
fn check_elf(b: &[u8]) -> Result<(), String> {
    let u16_at = |o: usize| {
        b.get(o..o + 2)
            .map(|s| u16::from_le_bytes([s[0], s[1]]) as u64)
    };
    let u32_at = |o: usize| {
        b.get(o..o + 4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as u64)
    };
    let u64_at = |o: usize| {
        b.get(o..o + 8)
            .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
    };
    let len = b.len() as u64;
    if b.len() < 64 || b[..4] != ELF_MAGIC {
        return Err("no ELF header".into());
    }
    // class 2 is 64-bit, data 1 little-endian
    if b[4] != 2 || b[5] != 1 {
        return Err("not a little-endian 64-bit ELF".into());
    }
    let short = || "truncated ELF header".to_string();
    let table = |off: u64, entsize: u64, num: u64, what: &str| -> Result<(), String> {
        let end = entsize
            .checked_mul(num)
            .and_then(|n| n.checked_add(off))
            .ok_or_else(|| format!("{what} size overflows"))?;
        if num > 0 && end > len {
            return Err(format!(
                "{what} ends at {end}, past the image's {len} bytes"
            ));
        }
        Ok(())
    };
    let (phoff, shoff) = (
        u64_at(0x20).ok_or_else(short)?,
        u64_at(0x28).ok_or_else(short)?,
    );
    let (phentsize, phnum) = (
        u16_at(0x36).ok_or_else(short)?,
        u16_at(0x38).ok_or_else(short)?,
    );
    let (shentsize, shnum) = (
        u16_at(0x3a).ok_or_else(short)?,
        u16_at(0x3c).ok_or_else(short)?,
    );
    table(phoff, phentsize, phnum, "the program header table")?;
    table(shoff, shentsize, shnum, "the section header table")?;
    if shnum > 0 && shentsize < 64 {
        return Err("section headers too small".into());
    }
    for i in 0..shnum {
        let h = (shoff + i * shentsize) as usize;
        let kind = u32_at(h + 4).ok_or_else(short)?;
        let (off, size) = (
            u64_at(h + 0x18).ok_or_else(short)?,
            u64_at(h + 0x20).ok_or_else(short)?,
        );
        // SHT_NOBITS (8) occupies no file space
        if kind != 8 && off.checked_add(size).is_none_or(|end| end > len) {
            return Err(format!("section {i} lies past the image's {len} bytes"));
        }
    }
    Ok(())
}

/// A loaded module, unloaded when it and every [`Function`] from it drop
pub struct Module {
    inner: Rc<ModuleInner>,
}

struct ModuleInner {
    ctx: Rc<DeviceCtx>,
    raw: CuModule,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: raw came from cuModuleLoadData and no Function outlives this
            unsafe { (self.ctx.api.module_unload)(self.raw) };
        }
    }
}

/// A kernel in a loaded module
pub struct Function {
    module: Rc<ModuleInner>,
    raw: CuFunction,
    name: String,
}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Function({})", self.name)
    }
}

impl Function {
    /// The kernel's name in its module
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Module {
    /// The `extern "C"` kernel `name`
    pub fn function(&self, name: &str) -> Result<Function, DriverError> {
        let c = CString::new(name).map_err(|_| DriverError::Invalid {
            call: "cuModuleGetFunction",
            why: format!("the kernel name {name:?} contains a NUL byte"),
        })?;
        let ctx = &self.inner.ctx;
        ctx.bind()?;
        let mut raw: CuFunction = std::ptr::null_mut();
        // SAFETY: raw is a valid out pointer, the module is loaded and c NUL-terminated
        ctx.call("cuModuleGetFunction", unsafe {
            (ctx.api.module_get_function)(&mut raw, self.inner.raw, c.as_ptr())
        })
        .map_err(|e| match e {
            DriverError::Call {
                call,
                code,
                name: err,
                text,
            } => DriverError::Call {
                call,
                code,
                name: err,
                text: format!("{text}, looking up kernel {name}"),
            },
            other => other,
        })?;
        Ok(Function {
            module: self.inner.clone(),
            raw,
            name: name.to_string(),
        })
    }
}

/// Device memory of u64 words, freed on drop
pub struct Buffer {
    ctx: Rc<DeviceCtx>,
    // 0 for an empty buffer, which the driver refuses to allocate
    ptr: CuDevicePtr,
    words: usize,
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Buffer({} words)", self.words)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ptr != 0 && self.ctx.bind().is_ok() {
            // SAFETY: ptr came from cuMemAlloc_v2 and is freed once
            unsafe { (self.ctx.api.mem_free)(self.ptr) };
        }
    }
}

impl Buffer {
    /// The buffer's length in u64 words
    pub fn len(&self) -> usize {
        self.words
    }

    /// Whether the buffer holds no words
    pub fn is_empty(&self) -> bool {
        self.words == 0
    }

    /// The device address, for a kernel argument
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    fn range(&self, call: &'static str, offset: usize, n: usize) -> Result<(), DriverError> {
        match offset.checked_add(n) {
            Some(end) if end <= self.words => Ok(()),
            _ => Err(DriverError::Invalid {
                call,
                why: format!(
                    "{n} words at word {offset} overrun a buffer of {} words",
                    self.words
                ),
            }),
        }
    }

    /// Copies `data` to the start of the buffer
    pub fn upload(&mut self, data: &[u64]) -> Result<(), DriverError> {
        self.upload_at(0, data)
    }

    /// Copies `data` into the buffer from word `offset`
    pub fn upload_at(&mut self, offset: usize, data: &[u64]) -> Result<(), DriverError> {
        self.range("Buffer::upload_at", offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: the range check keeps the copy inside the allocation, and data is valid for
        // its length in bytes
        self.ctx.call("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.api.memcpy_htod)(
                self.ptr + (offset * 8) as u64,
                data.as_ptr().cast(),
                std::mem::size_of_val(data),
            )
        })
    }

    /// Fills `out` from the start of the buffer
    pub fn download(&self, out: &mut [u64]) -> Result<(), DriverError> {
        self.download_at(0, out)
    }

    /// Fills `out` from the buffer's words starting at word `offset`
    pub fn download_at(&self, offset: usize, out: &mut [u64]) -> Result<(), DriverError> {
        self.range("Buffer::download_at", offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: the range check keeps the copy inside the allocation, and out is valid for
        // writes of its length in bytes
        self.ctx.call("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.api.memcpy_dtoh)(
                out.as_mut_ptr().cast(),
                self.ptr + (offset * 8) as u64,
                std::mem::size_of_val(out),
            )
        })
    }

    /// The buffer's first `n` words
    pub fn download_prefix(&self, n: usize) -> Result<Vec<u64>, DriverError> {
        self.range("Buffer::download_prefix", 0, n)?;
        let mut out = vec![0u64; n];
        self.download(&mut out)?;
        Ok(out)
    }

    /// Copies `src`'s first `words` words to the start of this buffer, on the device and in
    /// stream order with the kernels around it
    pub fn copy_from(&mut self, src: &Buffer, words: usize) -> Result<(), DriverError> {
        src.range("Buffer::copy_from", 0, words)?;
        self.range("Buffer::copy_from", 0, words)?;
        if !Rc::ptr_eq(&src.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "Buffer::copy_from",
                why: "the source is a buffer of another device handle".into(),
            });
        }
        if words == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both ranges lie inside their allocations, in this context
        self.ctx.call("cuMemcpyDtoD_v2", unsafe {
            (self.ctx.api.memcpy_dtod)(self.ptr, src.ptr, words * 8)
        })
    }

    /// Sets every word to zero
    pub fn zero(&mut self) -> Result<(), DriverError> {
        if self.words == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: the allocation holds words * 8 bytes
        self.ctx.call("cuMemsetD8_v2", unsafe {
            (self.ctx.api.memset_d8)(self.ptr, 0, self.words * 8)
        })
    }
}

/// A kernel argument: a u64 value or a buffer's device address, each passed as 8 bytes
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    /// A `ws_u64` parameter
    U64(u64),
    /// A `ws_u64*` parameter
    Buf(&'a Buffer),
}

impl Device {
    /// The ordinal the device was opened with
    pub fn ordinal(&self) -> usize {
        self.info.ordinal
    }

    /// The device's marketing name, such as `NVIDIA GeForce RTX 5090`
    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// The compute capability, major and minor
    pub fn compute_capability(&self) -> (i32, i32) {
        self.info.cc
    }

    /// The real architecture NVRTC targets for this device, such as `sm_120`
    pub fn arch(&self) -> String {
        self.info.arch()
    }

    /// The number of streaming multiprocessors
    pub fn multiprocessors(&self) -> i32 {
        self.info.multiprocessors
    }

    /// The device's memory in bytes
    pub fn total_mem(&self) -> usize {
        self.info.total_mem
    }

    /// The free and total device memory in bytes now
    pub fn mem_info(&self) -> Result<(usize, usize), DriverError> {
        self.ctx.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: two valid out pointers, with this device's context current
        self.ctx.call("cuMemGetInfo_v2", unsafe {
            (self.ctx.api.mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// Loads `image` into this device's context. The driver JIT-compiles PTX at its default
    /// optimisation level (4) unless `WARPSPEC_PTX_OPT_LEVEL` names another, 0 to 4; a
    /// CUBIN is already compiled and loads as is
    pub fn load_module(&self, image: Image) -> Result<Module, DriverError> {
        let level = match &image.kind {
            ImageKind::Ptx(_) => ptx_opt_level().map_err(|why| DriverError::Invalid {
                call: "cuModuleLoadDataEx",
                why,
            })?,
            ImageKind::Cubin(..) => None,
        };
        let mut options = [CU_JIT_OPTIMIZATION_LEVEL];
        // the driver reads an unsigned option's value from the pointer's bits
        let mut values = [std::ptr::without_provenance_mut::<c_void>(
            level.unwrap_or(0) as usize,
        )];
        let count = c_uint::from(level.is_some());
        self.ctx.bind()?;
        let mut raw: CuModule = std::ptr::null_mut();
        // SAFETY: the image is NUL-terminated PTX or a CUBIN whose ELF tables lie inside it;
        // the driver reads `count` (0 or 1) entries of the two option arrays, which outlive
        // the synchronous call
        self.ctx.call("cuModuleLoadDataEx", unsafe {
            (self.ctx.api.module_load_data_ex)(
                &mut raw,
                image.as_ptr(),
                count,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        })?;
        Ok(Module {
            inner: Rc::new(ModuleInner {
                ctx: self.ctx.clone(),
                raw,
            }),
        })
    }

    /// A zero-length buffer allocates nothing and has device address 0
    pub fn alloc(&self, words: usize) -> Result<Buffer, DriverError> {
        let bytes = words.checked_mul(8).ok_or_else(|| DriverError::Invalid {
            call: "cuMemAlloc_v2",
            why: format!("{words} words overflow a byte count"),
        })?;
        let mut ptr: CuDevicePtr = 0;
        if bytes > 0 {
            self.ctx.bind()?;
            // SAFETY: ptr is a valid out pointer; Buffer frees it on drop
            self.ctx.call("cuMemAlloc_v2", unsafe {
                (self.ctx.api.mem_alloc)(&mut ptr, bytes)
            })?;
        }
        Ok(Buffer {
            ctx: self.ctx.clone(),
            ptr,
            words,
        })
    }

    /// Launches `f` on `grid` blocks of `block` threads on the default stream, without
    /// waiting for it
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's parameters in number and order, each 8 bytes (a
    /// `ws_u64` or a pointer), since the driver reads one parameter pointer per declared
    /// parameter; and every buffer must be large enough for what the kernel reads and
    /// writes through it given the other arguments
    pub unsafe fn launch(
        &self,
        f: &Function,
        grid: u32,
        block: u32,
        args: &[Arg<'_>],
    ) -> Result<(), DriverError> {
        if !Rc::ptr_eq(&f.module.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "cuLaunchKernel",
                why: format!("kernel {} belongs to another device handle", f.name),
            });
        }
        let mut values = Vec::with_capacity(args.len());
        for a in args {
            values.push(match a {
                Arg::U64(v) => *v,
                Arg::Buf(b) => {
                    if !Rc::ptr_eq(&b.ctx, &self.ctx) {
                        return Err(DriverError::Invalid {
                            call: "cuLaunchKernel",
                            why: format!(
                                "an argument to {} is a buffer of another device handle",
                                f.name
                            ),
                        });
                    }
                    b.ptr
                }
            });
        }
        // one pointer per parameter, each at the u64 holding its value; values is not
        // touched again until the launch returns, so the pointers stay valid
        let mut params: Vec<*mut c_void> =
            values.iter_mut().map(|v| (v as *mut u64).cast()).collect();
        self.ctx.bind()?;
        // SAFETY: f is loaded in this context; params points at args.len() live u64s, which
        // the caller guarantees match the kernel's parameters
        self.ctx.call("cuLaunchKernel", unsafe {
            (self.ctx.api.launch_kernel)(
                f.raw,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }

    /// Waits for everything launched on this device, reporting a kernel's fault
    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.ctx.bind()?;
        // SAFETY: no arguments, with this device's context current
        self.ctx.call("cuCtxSynchronize", unsafe {
            (self.ctx.api.ctx_synchronize)()
        })
    }
}

impl warpspec_gpu::GpuDevice for Device {
    type Buffer = Buffer;
    type Error = DriverError;

    fn name(&self) -> String {
        self.info.name.clone()
    }

    fn memory_bytes(&self) -> u64 {
        self.info.total_mem as u64
    }

    fn alloc(&self, words: u64) -> Result<Buffer, DriverError> {
        let len = usize::try_from(words).map_err(|_| DriverError::Invalid {
            call: "cuMemAlloc_v2",
            why: format!("{words} words do not fit in usize"),
        })?;
        Device::alloc(self, len)
    }

    fn try_alloc(&self, words: u64) -> Result<Option<Buffer>, DriverError> {
        match <Self as warpspec_gpu::GpuDevice>::alloc(self, words) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.is_out_of_memory() => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn zero(&self, buf: &mut Buffer) -> Result<(), DriverError> {
        if !Rc::ptr_eq(&buf.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "GpuDevice::zero",
                why: "the buffer belongs to another device handle".into(),
            });
        }
        buf.zero()
    }

    fn upload(&self, buf: &mut Buffer, offset_words: u64, data: &[u64]) -> Result<(), DriverError> {
        if !Rc::ptr_eq(&buf.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "GpuDevice::upload",
                why: "the buffer belongs to another device handle".into(),
            });
        }
        let off = usize::try_from(offset_words).map_err(|_| DriverError::Invalid {
            call: "Buffer::upload_at",
            why: format!("offset {offset_words} overflows usize"),
        })?;
        buf.upload_at(off, data)
    }

    fn download(
        &self,
        buf: &Buffer,
        offset_words: u64,
        out: &mut [u64],
    ) -> Result<(), DriverError> {
        if !Rc::ptr_eq(&buf.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "GpuDevice::download",
                why: "the buffer belongs to another device handle".into(),
            });
        }
        let off = usize::try_from(offset_words).map_err(|_| DriverError::Invalid {
            call: "Buffer::download_at",
            why: format!("offset {offset_words} overflows usize"),
        })?;
        buf.download_at(off, out)
    }

    fn copy(&self, dst: &mut Buffer, src: &Buffer, words: u64) -> Result<(), DriverError> {
        if !Rc::ptr_eq(&dst.ctx, &self.ctx) || !Rc::ptr_eq(&src.ctx, &self.ctx) {
            return Err(DriverError::Invalid {
                call: "GpuDevice::copy",
                why: "a buffer belongs to another device handle".into(),
            });
        }
        let len = usize::try_from(words).map_err(|_| DriverError::Invalid {
            call: "Buffer::copy_from",
            why: format!("{words} words overflow usize"),
        })?;
        dst.copy_from(src, len)
    }

    fn synchronize(&self) -> Result<(), DriverError> {
        Device::synchronize(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_opt_level_takes_zero_to_four() {
        assert_eq!(parse_ptx_opt_level(None), Ok(None));
        assert_eq!(parse_ptx_opt_level(Some(OsStr::new(""))), Ok(None));
        for level in 0..=4 {
            let v = level.to_string();
            assert_eq!(parse_ptx_opt_level(Some(OsStr::new(&v))), Ok(Some(level)));
        }
        for bad in ["5", "-1", "1.0", " 1", "high"] {
            assert_eq!(
                parse_ptx_opt_level(Some(OsStr::new(bad))),
                Err(format!(
                    "WARPSPEC_PTX_OPT_LEVEL={bad} is not a JIT optimisation level, 0 to 4"
                ))
            );
        }
    }

    #[test]
    fn elf_checks_refuse_truncated_images() {
        assert!(check_elf(b"\x7fELF").is_err());
        let mut h = vec![0u8; 64];
        h[..4].copy_from_slice(&ELF_MAGIC);
        h[4] = 2;
        h[5] = 1;
        assert_eq!(check_elf(&h), Ok(()));
        // one 64-byte section header at offset 64 that is not there
        h[0x28..0x30].copy_from_slice(&64u64.to_le_bytes());
        h[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        h[0x3c..0x3e].copy_from_slice(&1u16.to_le_bytes());
        assert!(check_elf(&h).unwrap_err().contains("section header table"));
        // the header present, its section 1000 bytes past the end
        h.resize(128, 0);
        h[64 + 4] = 1;
        h[64 + 0x18..64 + 0x20].copy_from_slice(&100u64.to_le_bytes());
        h[64 + 0x20..64 + 0x28].copy_from_slice(&1000u64.to_le_bytes());
        assert!(check_elf(&h).unwrap_err().contains("section 0"));
        // a NOBITS section takes no file space
        h[64 + 4] = 8;
        assert_eq!(check_elf(&h), Ok(()));
        assert!(Image::cubin(&h).is_ok());
        assert!(Image::ptx("a\0b").is_err());
    }

    /// Loads the driver library and resolves every entry point, calling none of them
    #[test]
    fn driver_resolves_every_entry_point() {
        match Driver::load() {
            Ok(d) => assert!(!d.path().is_empty()),
            Err(DriverError::Missing(tried)) => {
                eprintln!("skipped: no CUDA driver; tried {tried:?}")
            }
            Err(e) => panic!("{e}"),
        }
    }
}
