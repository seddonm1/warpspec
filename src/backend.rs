//! Choosing between the CPU and GPU drivers, and finding what a GPU run needs: on macOS a
//! Metal device, which needs nothing more; elsewhere an NVIDIA GPU, whose kernels warpspec-ptx
//! writes as PTX itself for the driver to compile. NVRTC, CUDA's runtime compiler, compiles
//! the model's CUDA C++ instead for a model the PTX emitter refuses or PTX the driver cannot
//! load, and is found (or installed) only then. `WARPSPEC_CUDA_BACKEND=ptx` and
//! `WARPSPEC_CUDA_BACKEND=nvrtc` each pick one of the two with no fallback, and
//! `WARPSPEC_CUDA_BACKEND=oxide` builds the model's Rust kernels with cuda-oxide at the pinned
//! revision instead, the older path kept to compare against

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use warpspec_cuda::driver::{DeviceInfo, Driver, DriverError};
use warpspec_cuda::nvrtc::Nvrtc;
use warpspec_lir::gpu::{Blocker, Kind, SubjectKind};

use crate::download::Consent;
use crate::eligibility::Gpu;
use crate::nvrtc_advice::Route;

/// The cuda-rust revision kernels/ builds against (scripts/env.sh)
pub const OXIDE_REPO: &str = "https://github.com/NVIDIA/cuda-rust.git";
pub const OXIDE_REV: &str = "8d825486993f806903d8968232214ddafa8ed7da";
/// The toolchain kernels/rust-toolchain.toml pins
pub const OXIDE_TOOLCHAIN: &str = "1.99.1";

/// What the user asked for
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    /// The GPU when one and the toolchain are present, else the CPU
    Auto,
    Cpu,
    Gpu,
}

impl BackendChoice {
    pub fn from_flags(cpu: bool, gpu: bool) -> Self {
        match (cpu, gpu) {
            (true, _) => Self::Cpu,
            (_, true) => Self::Gpu,
            _ => Self::Auto,
        }
    }
}

/// The backend a check runs on
#[derive(Clone, Debug)]
pub enum Backend {
    Cpu,
    Gpu(GpuToolchain),
    /// Apple silicon through Metal, on the named device
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(String),
}

/// Everything a CUDA run needs, found on this machine
#[derive(Clone, Debug)]
pub struct GpuToolchain {
    pub device: String,
    /// The PTX target, such as `sm_120`
    pub arch: String,
    pub build: CudaBuild,
}

/// How a CUDA check compiles the model's kernels
#[derive(Clone, Debug)]
pub enum CudaBuild {
    /// The model lowered to CUDA C++ and compiled in this process by the NVRTC found:
    /// `WARPSPEC_CUDA_BACKEND=nvrtc`
    Nvrtc(Arc<Nvrtc>),
    /// The model's kernels written as PTX by warpspec-ptx, which the driver compiles
    Ptx(DirectPtx),
    /// The model's Rust kernels built by cuda-oxide into a per-spec runner
    Oxide(Oxide),
}

impl CudaBuild {
    /// Whether a check of this build may compile with NVRTC
    pub fn nvrtc_route(&self) -> Route {
        match self {
            Self::Ptx(DirectPtx::Chosen) | Self::Oxide(_) => Route::NvrtcOff,
            Self::Nvrtc(_) | Self::Ptx(DirectPtx::Default(_)) => Route::Nvrtc,
        }
    }
}

/// Why a CUDA check writes its kernels as PTX itself
#[derive(Clone, Debug)]
pub enum DirectPtx {
    /// `WARPSPEC_CUDA_BACKEND=ptx`: what the emitter refuses goes to the CPU
    Chosen,
    /// The default, `WARPSPEC_CUDA_BACKEND` unset: NVRTC compiles what the emitter refuses
    Default(NvrtcFallback),
}

/// Where the default CUDA backend finds NVRTC when the direct PTX emitter refuses a model or
/// the driver cannot load its PTX; nothing is looked up or downloaded before then
#[derive(Clone, Debug)]
pub struct NvrtcFallback {
    /// The cache warpspec keeps its own NVRTC in
    pub cache_root: PathBuf,
    /// Consent to download NVRTC when none is found
    pub consent: Consent,
    /// Progress lines on stderr
    pub progress: bool,
}

impl NvrtcFallback {
    /// NVRTC for `arch`, found or, with consent, installed into the cache
    pub fn find(&self, arch: &str) -> Result<Arc<Nvrtc>, Blocker> {
        find_nvrtc(&self.cache_root, arch, self.consent, self.progress)
    }
}

/// How `WARPSPEC_CUDA_BACKEND` asks CUDA kernels to be compiled
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compiler {
    /// Unset: direct PTX, NVRTC for what it refuses
    Default,
    Nvrtc,
    Ptx,
    Oxide,
}

/// The cuda-oxide toolchain `WARPSPEC_CUDA_BACKEND=oxide` builds with
#[derive(Clone, Debug)]
pub struct Oxide {
    /// `CARGO_HOME` holding the pinned `cargo-oxide`, when `cargo xtask build install-oxide` put
    /// it in its own home; `None` uses the one on PATH
    pub cargo_home: Option<PathBuf>,
    /// The toolchain's own `llc`, so a stray one on PATH cannot change codegen
    pub llc: PathBuf,
    pub cuda_home: PathBuf,
}

impl GpuToolchain {
    /// The cuda-oxide toolchain, for a check that builds the per-spec GPU runner
    pub fn oxide(&self) -> Option<&Oxide> {
        match &self.build {
            CudaBuild::Oxide(o) => Some(o),
            CudaBuild::Nvrtc(_) | CudaBuild::Ptx(_) => None,
        }
    }
}

/// The setup step that installs the pinned cargo-oxide and its toolchain
fn install_oxide() -> String {
    format!(
        "run `cargo xtask build install-oxide` from a warpspec checkout, which installs Rust {OXIDE_TOOLCHAIN} with rust-src, rustc-dev and llvm-tools and cargo-oxide at {OXIDE_REPO}@{}",
        &OXIDE_REV[..12]
    )
}

/// A missing piece of the GPU setup, and how to supply it
fn missing(reason: impl Into<String>, hint: impl Into<String>) -> Blocker {
    Blocker::new(Kind::Device, reason, hint)
}

/// What finding the GPU toolchain may use beyond what is installed: the cache warpspec keeps
/// its own NVRTC in, and whether it may download one there
#[derive(Clone, Copy, Debug)]
pub struct GpuSetup<'a> {
    pub cache_root: &'a Path,
    /// Consent to download NVRTC when none is found (`nvrtc_install::consent`)
    pub nvrtc: Consent,
    /// Progress lines on stderr
    pub progress: bool,
    /// A `--simulate` check, which cuda-oxide's runner has no kernels for
    pub simulate: bool,
    /// The auto choice on a check whose CPU backend runs neither cargo nor rustc, which then
    /// runs neither for cuda-oxide: its toolchain probes and runner build need both
    pub no_compiler: bool,
    /// `--gpu-device`: the CUDA device to check on, numbered as the driver numbers them
    /// after CUDA_VISIBLE_DEVICES
    pub device: usize,
}

impl Backend {
    /// Resolves `choice`: the backend, or for a GPU this machine cannot use, which GPU backend
    /// this build has and what is missing for it. A build with the Metal backend (macOS) uses
    /// Metal as its GPU
    pub fn resolve(choice: BackendChoice, setup: GpuSetup) -> Result<Self, (Gpu, NoGpu)> {
        if choice == BackendChoice::Cpu {
            return Ok(Self::Cpu);
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            // Metal compiles models itself, with no NVRTC to find or install. A Mac whose GPU
            // Metal cannot use, an Intel Mac's among them, has no GPU for warpspec at all
            if setup.device != 0 {
                return Err((Gpu::Metal, NoGpu::Unusable(metal_device(setup.device))));
            }
            return crate::metal::detect()
                .map(Self::Metal)
                .map_err(|b| (Gpu::Metal, NoGpu::Absent(b)));
        }
        #[allow(unreachable_code)]
        detect_gpu(setup).map(Self::Gpu).map_err(|e| (Gpu::Cuda, e))
    }

    /// The GPU backend this is, if any
    pub fn gpu(&self) -> Option<Gpu> {
        match self {
            Self::Cpu => None,
            Self::Gpu(_) => Some(Gpu::Cuda),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Some(Gpu::Metal),
        }
    }

    /// The GPU this backend checks on, as a report names it; None for the CPU
    pub fn device(&self) -> Option<String> {
        match self {
            Self::Cpu => None,
            Self::Gpu(tc) => Some(format!("{} ({})", tc.device, tc.arch)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Some(format!("{dev} (Metal)")),
        }
    }

    /// Whether this is the Metal backend, which only a Metal build has
    pub fn is_metal(&self) -> bool {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        return matches!(self, Self::Metal(_));
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        return false;
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu(_) => "gpu",
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => "metal",
        }
    }
}

/// The blocker of a `--gpu-device` other than 0 on Metal, which checks on the system's one
/// GPU
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
fn metal_device(device: usize) -> Blocker {
    missing(
        format!("--gpu-device {device}: Metal checks on the system's GPU, device 0"),
        "drop --gpu-device, which picks among NVIDIA GPUs",
    )
    .about(SubjectKind::Flag, "--gpu-device")
}

/// Why this machine's GPU backend cannot run a check
#[derive(Debug)]
pub enum NoGpu {
    /// There is no GPU for it, or `WARPSPEC_NO_GPU` keeps it off: under the auto choice the
    /// check goes to the CPU without a note on stderr
    Absent(Blocker),
    /// A GPU whose setup is incomplete, or that a setting refuses, which the check says
    Unusable(Blocker),
}

impl From<Blocker> for NoGpu {
    fn from(b: Blocker) -> Self {
        Self::Unusable(b)
    }
}

/// `WARPSPEC_NO_GPU` set, which keeps every GPU backend off
pub fn no_gpu_env() -> Option<Blocker> {
    // WARPSPEC_NO_GPU forces the CPU, for tests and for machines whose GPU is busy
    std::env::var_os("WARPSPEC_NO_GPU")
        .is_some_and(|v| !v.is_empty())
        .then(|| {
            missing(
                "WARPSPEC_NO_GPU is set",
                "unset WARPSPEC_NO_GPU (it keeps every check off the GPU)",
            )
            .about(SubjectKind::Env, "WARPSPEC_NO_GPU")
        })
}

/// The compiler `WARPSPEC_CUDA_BACKEND` (`var`) names, None for a value that names none
fn parse_compiler(var: Option<&str>) -> Option<Compiler> {
    match var {
        None | Some("") => Some(Compiler::Default),
        Some("nvrtc") => Some(Compiler::Nvrtc),
        Some("ptx") => Some(Compiler::Ptx),
        Some("oxide") => Some(Compiler::Oxide),
        Some(_) => None,
    }
}

/// Whether `WARPSPEC_CUDA_BACKEND`, as set now, lets a check compile with NVRTC, for reports
/// made outside a check (`doctor`); a value naming no compiler stops the check before it
/// looks for NVRTC, so it lets none
#[cfg(not(target_os = "macos"))]
pub fn nvrtc_route_from_env() -> Route {
    nvrtc_route(std::env::var("WARPSPEC_CUDA_BACKEND").ok().as_deref())
}

/// [`nvrtc_route_from_env`] for `WARPSPEC_CUDA_BACKEND` set to `var`
#[cfg(not(target_os = "macos"))]
fn nvrtc_route(var: Option<&str>) -> Route {
    match parse_compiler(var) {
        Some(Compiler::Default | Compiler::Nvrtc) => Route::Nvrtc,
        Some(Compiler::Ptx | Compiler::Oxide) | None => Route::NvrtcOff,
    }
}

/// The compiler `WARPSPEC_CUDA_BACKEND` (`var`) picks, or why the CUDA backend it picks
/// cannot run the check. A simulation is refused cuda-oxide, which writes no simulation
/// kernels, before any toolchain is looked for, as installing one would not help; so is a
/// build with no cuda-oxide kernel crate (`kernels`, [`crate::runtime::cuda_oxide_kernels`]) and
/// a check that may run no compiler (`no_compiler`), before any `rustc` probe
fn compiler_choice(
    var: Option<&str>,
    simulate: bool,
    no_compiler: bool,
    kernels: Result<(), &'static str>,
) -> Result<Compiler, Blocker> {
    let compiler = match parse_compiler(var) {
        Some(compiler) => compiler,
        None => {
            let other = var.unwrap_or_default();
            return Err(missing(
                format!("WARPSPEC_CUDA_BACKEND={other} is none of nvrtc, ptx and oxide"),
                "unset WARPSPEC_CUDA_BACKEND to write the kernels as PTX (with NVRTC for a model the PTX emitter refuses), or set it to nvrtc or ptx to use only that compiler, or to oxide to build with cuda-oxide",
            )
            .about(SubjectKind::Env, "WARPSPEC_CUDA_BACKEND"));
        }
    };
    match compiler {
        Compiler::Oxide if simulate => return Err(crate::gpu_sim::oxide_blocker()),
        Compiler::Oxide if let Err(why) = kernels => {
            return Err(Blocker::new(
                Kind::Mode,
                format!("WARPSPEC_CUDA_BACKEND=oxide builds the model's kernels from the cuda-oxide kernel crate, but {why}"),
                "unset WARPSPEC_CUDA_BACKEND to write the kernels as PTX, or build warpspec from the repository to use cuda-oxide",
            )
            .about(SubjectKind::Env, "WARPSPEC_CUDA_BACKEND"));
        }
        Compiler::Oxide if no_compiler => {
            return Err(Blocker::new(
                Kind::Mode,
                "WARPSPEC_CUDA_BACKEND=oxide builds the model with cargo and rustc, which the default backend never runs",
                "pass --gpu to build with cuda-oxide, or unset WARPSPEC_CUDA_BACKEND to write the kernels as PTX",
            )
            .about(SubjectKind::Env, "WARPSPEC_CUDA_BACKEND"));
        }
        // cuda-oxide and its toolchain layout are built and tested on Linux only
        Compiler::Oxide if cfg!(windows) => {
            return Err(missing(
                "cuda-oxide builds run on Linux only",
                "unset WARPSPEC_CUDA_BACKEND to write the model's kernels as PTX, which Windows runs",
            )
            .about(SubjectKind::Env, "WARPSPEC_CUDA_BACKEND"));
        }
        _ => {}
    }
    Ok(compiler)
}

/// The GPU toolchain, or what is missing from it; NVRTC, when no install has one, downloaded
/// into the cache with `setup`'s consent
pub fn detect_gpu(setup: GpuSetup) -> Result<GpuToolchain, NoGpu> {
    #[cfg(debug_assertions)]
    hold_probe_for_test();
    if let Some(b) = no_gpu_env() {
        return Err(NoGpu::Absent(b));
    }
    let compiler = compiler_choice(
        std::env::var("WARPSPEC_CUDA_BACKEND").ok().as_deref(),
        setup.simulate,
        setup.no_compiler,
        crate::runtime::cuda_oxide_kernels(),
    )?;

    // WARPSPEC_ARCH builds for that arch without probing a GPU, so a machine without one can
    // compile a model's kernels (`--build-only`) ahead of the run on the GPU machine
    let (device, arch) = match arch_override() {
        Some(arch) => {
            if !(arch.starts_with("sm_")
                && arch.len() > 3
                && arch[3..].chars().all(|c| c.is_ascii_digit()))
            {
                return Err(missing(
                    format!("WARPSPEC_ARCH={arch} is not a PTX target such as sm_120"),
                    "set WARPSPEC_ARCH to the GPU's compute capability as sm_XY, such as sm_120, or unset it to probe the GPU",
                )
                .about(SubjectKind::Env, "WARPSPEC_ARCH")
                .into());
            }
            ("GPU not probed (WARPSPEC_ARCH)".to_string(), arch)
        }
        None => probe_gpu(setup.device)?,
    };
    // checked before any kernel is built, so a bad value stops the check naming the variable
    // rather than reading as a driver that refused the model's PTX
    if let Err(reason) = warpspec_cuda::driver::ptx_opt_level() {
        return Err(missing(
            reason,
            "set WARPSPEC_PTX_OPT_LEVEL to a level from 0 to 4, or unset it for the driver's default (4)",
        )
        .about(SubjectKind::Env, "WARPSPEC_PTX_OPT_LEVEL")
        .into());
    }

    let build = match compiler {
        // the per-spec runner opens CUDA device 0
        Compiler::Oxide if setup.device != 0 => {
            return Err(missing(
                format!("--gpu-device {}: cuda-oxide's runner checks on CUDA device 0", setup.device),
                "unset WARPSPEC_CUDA_BACKEND to write the kernels as PTX, which runs on any device, or set CUDA_VISIBLE_DEVICES to list this GPU first",
            )
            .about(SubjectKind::Flag, "--gpu-device")
            .into());
        }
        Compiler::Oxide => CudaBuild::Oxide(detect_oxide()?),
        Compiler::Ptx => CudaBuild::Ptx(DirectPtx::Chosen),
        Compiler::Default => CudaBuild::Ptx(DirectPtx::Default(NvrtcFallback {
            cache_root: setup.cache_root.to_path_buf(),
            consent: setup.nvrtc,
            progress: setup.progress,
        })),
        Compiler::Nvrtc => CudaBuild::Nvrtc(find_nvrtc(
            setup.cache_root,
            &arch,
            setup.nvrtc,
            setup.progress,
        )?),
    };
    Ok(GpuToolchain {
        device,
        arch,
        build,
    })
}

/// Holds the GPU probe open, as a slow driver load does, while `WARPSPEC_TEST_PROBE_GATE`
/// names a directory: writes `probe-marker` there and waits for `probe-go`, so a test can
/// watch what the CPU's speculative generation does while the probe is pending. Debug builds
/// only, as no machine without a GPU driver has a probe that waits otherwise
#[cfg(debug_assertions)]
fn hold_probe_for_test() {
    let Some(dir) = std::env::var_os("WARPSPEC_TEST_PROBE_GATE").map(PathBuf::from) else {
        return;
    };
    let _ = std::fs::write(dir.join("probe-marker"), b"");
    while !dir.join("probe-go").exists() {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// NVRTC for `arch`, found or, with `consent`, downloaded into the cache under `cache_root`
fn find_nvrtc(
    cache_root: &Path,
    arch: &str,
    consent: Consent,
    progress: bool,
) -> Result<Arc<Nvrtc>, Blocker> {
    let found = crate::nvrtc_install::find_or_install(cache_root, arch, consent, progress)?;
    if let Some(dir) = &found.installed
        && progress
    {
        eprintln!(
            "warpspec: installed NVRTC {}.{} into {}",
            found.nvrtc.version.0,
            found.nvrtc.version.1,
            dir.display()
        );
    }
    Ok(Arc::new(found.nvrtc))
}

/// The pinned cuda-oxide toolchain, or what is missing from it
fn detect_oxide() -> Result<Oxide, Blocker> {
    let cargo_home = oxide_home();
    let on_path = which("cargo-oxide");
    if cargo_home.is_none() && on_path.is_none() {
        return Err(missing("cargo-oxide is not installed", install_oxide()));
    }

    // the probes run as process groups too, so a killed warpspec takes them with it
    let sysroot = crate::proc::output(
        Command::new("rustc")
            .arg(format!("+{OXIDE_TOOLCHAIN}"))
            .args(["--print", "sysroot"])
            .env_remove("RUSTUP_TOOLCHAIN"),
    )
    .ok()
    .filter(|o| o.status.success())
    .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
    .ok_or_else(|| {
        missing(
            format!("Rust {OXIDE_TOOLCHAIN} is not installed"),
            install_oxide(),
        )
    })?;
    let host = crate::proc::output(
        Command::new("rustc")
            .arg(format!("+{OXIDE_TOOLCHAIN}"))
            .arg("-vV")
            .env_remove("RUSTUP_TOOLCHAIN"),
    )
    .ok()
    .and_then(|o| {
        String::from_utf8_lossy(&o.stdout)
            .lines()
            .find_map(|l| l.strip_prefix("host: ").map(str::to_string))
    })
    .ok_or_else(|| {
        missing(
            format!("rustc +{OXIDE_TOOLCHAIN} reports no host triple"),
            format!("reinstall the toolchain: rustup toolchain install {OXIDE_TOOLCHAIN}"),
        )
    })?;
    let llc = sysroot.join("lib/rustlib").join(host).join("bin/llc");
    if !llc.is_file() {
        return Err(missing(
            format!("no llc for Rust {OXIDE_TOOLCHAIN}"),
            format!("rustup component add llvm-tools --toolchain {OXIDE_TOOLCHAIN}"),
        ));
    }

    let cuda_home = std::env::var_os("CUDA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    if !cuda_home.join("nvvm/libdevice/libdevice.10.bc").is_file() {
        return Err(missing(
            format!("no CUDA toolkit at {}", cuda_home.display()),
            "install the CUDA toolkit, or set CUDA_HOME to the one installed",
        )
        .about(SubjectKind::Env, "CUDA_HOME"));
    }

    Ok(Oxide {
        cargo_home,
        llc,
        cuda_home,
    })
}

/// The PTX target `WARPSPEC_ARCH` names, under which a CUDA check builds for that arch
/// without probing a GPU
pub fn arch_override() -> Option<String> {
    std::env::var("WARPSPEC_ARCH")
        .ok()
        .filter(|v| !v.is_empty())
}

/// The name and PTX target of CUDA device `device`: asked of the CUDA driver library, which
/// numbers devices after CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER exactly as the search
/// will, and costs no subprocess; from nvidia-smi only where the library does not load
pub fn probe_gpu(device: usize) -> Result<(String, String), NoGpu> {
    // neither probe can find a GPU without the kernel driver, which Linux shows under /proc
    // and /dev, or WSL's GPU device; loading the library and nvidia-smi both took longer to
    // fail than a small check takes
    if cfg!(target_os = "linux") && driver_absent(Path::new("/")) {
        return Err(NoGpu::Absent(missing(
            "no NVIDIA GPU found (no NVIDIA kernel driver is loaded)",
            "load the NVIDIA kernel driver; `nvidia-smi` should list the GPU",
        )));
    }
    match Driver::load() {
        Ok(driver) => match driver.devices() {
            Ok(devices) => pick_device(&devices, device).map_err(NoGpu::from),
            Err(e) => Err(NoGpu::Absent(driver_failed(&e))),
        },
        Err(_) => probe_smi(device),
    }
}

/// Why a CUDA driver that loaded finds no GPU to check on: none visible, or a driver that
/// fails, as one whose library and kernel module disagree does
fn driver_failed(e: &DriverError) -> Blocker {
    if e.is_no_device() {
        missing(
            "no NVIDIA GPU found (the CUDA driver sees none)",
            "check that CUDA_VISIBLE_DEVICES leaves a GPU visible and `nvidia-smi` lists it",
        )
        .about(SubjectKind::Env, "CUDA_VISIBLE_DEVICES")
    } else {
        missing(
            format!("the CUDA driver cannot list the GPUs: {e}"),
            "check the NVIDIA driver: `nvidia-smi` should list the GPU, and its library should match the loaded kernel module",
        )
    }
}

/// Device `device` of the GPUs the CUDA driver lists, as its name and PTX target
fn pick_device(devices: &[DeviceInfo], device: usize) -> Result<(String, String), Blocker> {
    match devices.get(device) {
        Some(d) => Ok((d.name.clone(), d.arch())),
        None if devices.is_empty() => Err(missing(
            "no NVIDIA GPU found (the CUDA driver lists none)",
            "check that CUDA_VISIBLE_DEVICES leaves a GPU visible and `nvidia-smi` lists it",
        )
        .about(SubjectKind::Env, "CUDA_VISIBLE_DEVICES")),
        None => Err(no_such_device(device, devices.len())),
    }
}

/// The blocker of a `--gpu-device` past the `count` GPUs there are
fn no_such_device(device: usize, count: usize) -> Blocker {
    missing(
        format!(
            "--gpu-device {device}: the CUDA driver sees {count} GPU{}, numbered from 0",
            if count == 1 { "" } else { "s" }
        ),
        "pass a --gpu-device below the number of GPUs, which CUDA_VISIBLE_DEVICES narrows and renumbers; `nvidia-smi -L` lists them",
    )
    .about(SubjectKind::Flag, "--gpu-device")
}

/// The name and PTX target of GPU `device` from nvidia-smi, for a machine whose CUDA driver
/// library does not load
fn probe_smi(device: usize) -> Result<(String, String), NoGpu> {
    let smi = crate::proc::output(
        Command::new("nvidia-smi").args(["--query-gpu=name,compute_cap", "--format=csv,noheader"]),
    );
    match smi {
        Ok(o) if o.status.success() => {
            gpu_target(&String::from_utf8_lossy(&o.stdout), device).map_err(NoGpu::Unusable)
        }
        Ok(_) => Err(NoGpu::Absent(missing(
            "no NVIDIA GPU found (nvidia-smi cannot reach a driver)",
            "load the NVIDIA kernel driver; `nvidia-smi` should list the GPU",
        ))),
        Err(_) => Err(NoGpu::Absent(missing(
            "no NVIDIA GPU found (neither the CUDA driver library nor nvidia-smi is installed)",
            "install the NVIDIA driver, which provides both, or set WARPSPEC_LIBCUDA to the library's path",
        ))),
    }
}

/// Whether the system under `root` surely has no NVIDIA driver nvidia-smi could reach: none
/// of the kernel module's /proc entry, its control and first GPU devices, which a container
/// may be given without that /proc entry, or WSL's GPU device, through which WSL's nvidia-smi
/// reaches the Windows driver. A path that cannot be checked, as a restricted /proc leaves
/// it, might be there, so nvidia-smi decides
fn driver_absent(root: &Path) -> bool {
    [
        "proc/driver/nvidia",
        "dev/nvidiactl",
        "dev/nvidia0",
        "dev/dxg",
    ]
    .iter()
    .all(|p| matches!(root.join(p).try_exists(), Ok(false)))
}

/// GPU `device`'s name and PTX target from nvidia-smi's `name, compute_cap` rows. nvidia-smi
/// numbers every GPU, ignoring CUDA_VISIBLE_DEVICES, so a row is CUDA device `device` only
/// when all are alike or nothing hides any: GPUs of different architectures need
/// WARPSPEC_ARCH here
fn gpu_target(rows: &str, device: usize) -> Result<(String, String), Blocker> {
    let gpus = rows
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            l.rsplit_once(", ")
                .map(|(name, cap)| {
                    (
                        name.trim().to_string(),
                        format!("sm_{}", cap.trim().replace('.', "")),
                    )
                })
                .ok_or_else(|| {
                    missing(
                        format!("unexpected nvidia-smi output {l:?}"),
                        "set WARPSPEC_ARCH to the GPU's compute capability as sm_XY, such as sm_120, to skip the probe",
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if gpus.is_empty() {
        return Err(missing(
            "no NVIDIA GPU found (nvidia-smi lists none)",
            "check that CUDA_VISIBLE_DEVICES leaves a GPU visible and `nvidia-smi` lists it",
        ));
    }
    let Some((name, arch)) = gpus.get(device).cloned() else {
        return Err(no_such_device(device, gpus.len()));
    };
    if let Some((_, other)) = gpus.iter().find(|(_, a)| *a != arch) {
        return Err(missing(
            format!("GPUs of different architectures ({arch}, {other})"),
            "set WARPSPEC_ARCH to the architecture of the GPU --gpu-device picks, such as sm_120, or install the driver's CUDA library, which tells them apart",
        )
        .about(SubjectKind::Env, "WARPSPEC_ARCH"));
    }

    Ok((name, arch))
}

/// The `CARGO_HOME` scripts/install-oxide.sh installs cargo-oxide into, when its stamp
/// names the pinned revision
fn oxide_home() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = Path::new(&home)
        .join(".cache/tla-gpu")
        .join(format!("cargo-oxide-{}", &OXIDE_REV[..12]));
    let stamp = std::fs::read_to_string(dir.join("cargo-oxide.rev")).ok()?;
    (stamp.trim() == format!("{OXIDE_REPO} {OXIDE_REV}") && dir.join("bin/cargo-oxide").is_file())
        .then_some(dir)
}

fn which(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(&file))
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `doctor` offers NVRTC only where the check would compile with it: a value naming no
    /// backend stops the check first, so it needs unsetting just as ptx and oxide do
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn only_the_default_and_nvrtc_backends_route_to_nvrtc() {
        for var in [None, Some(""), Some("nvrtc")] {
            assert_eq!(nvrtc_route(var), Route::Nvrtc, "{var:?}");
        }
        for var in [Some("ptx"), Some("oxide"), Some("clang"), Some("nvrct")] {
            assert_eq!(nvrtc_route(var), Route::NvrtcOff, "{var:?}");
        }
    }

    #[test]
    fn a_driver_shows_in_proc_or_dev_or_as_wsl_s_gpu_device() {
        let root = tempfile::tempdir().unwrap();
        assert!(driver_absent(root.path()));
        for marker in [
            "proc/driver/nvidia",
            "dev/nvidiactl",
            "dev/nvidia0",
            "dev/dxg",
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join(marker);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "").unwrap();
            assert!(!driver_absent(root.path()), "{marker}");
        }
    }

    /// A /proc the check cannot look into might hold the driver
    #[cfg(unix)]
    #[test]
    fn an_unreadable_proc_is_not_taken_as_no_driver() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let proc = root.path().join("proc");
        std::fs::create_dir_all(proc.join("driver")).unwrap();
        std::fs::set_permissions(&proc, std::fs::Permissions::from_mode(0o000)).unwrap();
        // root reads it anyway, so the case exists only for other users
        let blocked = std::fs::read_dir(&proc).is_err();
        let absent = driver_absent(root.path());
        std::fs::set_permissions(&proc, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(absent, !blocked);
    }

    #[test]
    fn gpu_target_needs_one_architecture() {
        let alike = "NVIDIA GeForce RTX 5090, 12.0\nNVIDIA GeForce RTX 5090, 12.0\n";
        assert_eq!(
            gpu_target(alike, 1),
            Ok(("NVIDIA GeForce RTX 5090".to_string(), "sm_120".to_string()))
        );
        let past = gpu_target(alike, 2).expect_err("two GPUs");
        assert!(past.reason.contains("sees 2 GPUs"), "{past}");
        assert_eq!(
            past.subject.as_ref().map(|s| s.name.as_str()),
            Some("--gpu-device")
        );
        let mixed = gpu_target(
            "NVIDIA GeForce RTX 5090, 12.0\nNVIDIA A100-SXM4-80GB, 8.0\n",
            0,
        )
        .expect_err("mixed architectures are ambiguous");
        assert!(mixed.reason.contains("sm_120, sm_80"), "{mixed}");
        assert!(mixed.hint.contains("WARPSPEC_ARCH"), "{mixed}");
        assert!(gpu_target("", 0).is_err());
    }

    fn gpu(ordinal: usize, name: &str, cc: (i32, i32)) -> DeviceInfo {
        DeviceInfo {
            ordinal,
            name: name.into(),
            cc,
            multiprocessors: 170,
            total_mem: 32 << 30,
        }
    }

    /// The driver's own list tells a mixed workstation's GPUs apart, so each device gets
    /// its architecture where nvidia-smi's rows could not
    #[test]
    fn the_driver_picks_each_device_of_a_mixed_workstation() {
        let gpus = [
            gpu(0, "NVIDIA GeForce RTX 5090", (12, 0)),
            gpu(1, "NVIDIA A100-SXM4-80GB", (8, 0)),
        ];
        assert_eq!(
            pick_device(&gpus, 0),
            Ok(("NVIDIA GeForce RTX 5090".to_string(), "sm_120".to_string()))
        );
        assert_eq!(
            pick_device(&gpus, 1),
            Ok(("NVIDIA A100-SXM4-80GB".to_string(), "sm_80".to_string()))
        );
        let past = pick_device(&gpus, 2).expect_err("two GPUs");
        assert_eq!(past.kind, Kind::Device);
        assert!(past.reason.contains("--gpu-device 2"), "{past}");
        assert!(past.reason.contains("sees 2 GPUs"), "{past}");
        assert!(past.hint.contains("CUDA_VISIBLE_DEVICES"), "{past}");
        let one = pick_device(&gpus[..1], 3).expect_err("one GPU");
        assert!(one.reason.contains("sees 1 GPU,"), "{one}");
        let none = pick_device(&[], 0).expect_err("no GPU");
        assert_eq!(
            none.subject.as_ref().map(|s| s.name.as_str()),
            Some("CUDA_VISIBLE_DEVICES")
        );
    }

    /// cuInit's CUDA_ERROR_NO_DEVICE is a machine with no visible GPU; any other failure
    /// names the driver's error
    #[test]
    fn driver_failures_say_whether_any_gpu_is_visible() {
        let call = |code, name: &str| DriverError::Call {
            call: "cuInit",
            code,
            name: name.into(),
            text: "text".into(),
        };
        let none = driver_failed(&call(100, "CUDA_ERROR_NO_DEVICE"));
        assert!(none.reason.contains("sees none"), "{none}");
        let broken = driver_failed(&call(803, "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"));
        assert!(
            broken.reason.contains("CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"),
            "{broken}"
        );
        assert!(broken.subject.is_none());
    }

    #[test]
    fn metal_checks_on_device_zero_only() {
        let b = metal_device(1);
        assert_eq!(b.kind, Kind::Device);
        assert_eq!(
            b.subject.as_ref().map(|s| s.name.as_str()),
            Some("--gpu-device")
        );
    }

    /// A simulation under WARPSPEC_CUDA_BACKEND=oxide is a mode blocker that points at the
    /// default compiler, found before any cuda-oxide toolchain is looked for, so it never asks
    /// for an install that could not run it; direct PTX and NVRTC simulate
    fn compiler_choice_(var: Option<&str>, simulate: bool) -> Result<Compiler, Blocker> {
        compiler_choice(var, simulate, false, Ok(()))
    }

    /// The default backend never runs cargo or rustc, so its GPU probe refuses cuda-oxide
    /// before any toolchain probe, and the check goes on on the CPU; `--gpu` builds with it
    #[test]
    fn oxide_is_refused_where_no_compiler_may_run() {
        let b = compiler_choice(Some("oxide"), false, true, Ok(())).expect_err("no cargo or rustc");
        assert_eq!(b.kind, Kind::Mode, "{b}");
        assert!(b.reason.contains("never runs"), "{b}");
        assert!(b.hint.contains("--gpu"), "{b}");
        assert_eq!(
            compiler_choice(Some("ptx"), false, true, Ok(())),
            Ok(Compiler::Ptx)
        );
        assert_eq!(
            compiler_choice(None, false, true, Ok(())),
            Ok(Compiler::Default)
        );
    }

    /// A build from crates.io has no cuda-oxide kernel crate: cuda-oxide is refused before any
    /// toolchain is looked for, while direct PTX and NVRTC, which need none, still run
    #[test]
    fn oxide_needs_the_kernel_crate_but_ptx_and_nvrtc_do_not() {
        let none = Err(crate::runtime::NO_CUDA_OXIDE_KERNELS);
        let b = compiler_choice(Some("oxide"), false, false, none).expect_err("no kernel crate");
        assert_eq!(b.kind, Kind::Mode, "{b}");
        assert_eq!(
            b.subject.as_ref().map(|s| s.name.as_str()),
            Some("WARPSPEC_CUDA_BACKEND")
        );
        assert!(b.reason.contains("crates.io"), "{b}");
        assert!(!b.hint.contains("cargo-oxide"), "{b}");
        assert_eq!(
            compiler_choice(Some("ptx"), false, false, none),
            Ok(Compiler::Ptx)
        );
        assert_eq!(
            compiler_choice(Some("nvrtc"), false, false, none),
            Ok(Compiler::Nvrtc)
        );
        assert_eq!(
            compiler_choice(None, false, false, none),
            Ok(Compiler::Default)
        );
    }

    #[test]
    fn oxide_refuses_a_simulation_before_any_toolchain() {
        let b = compiler_choice_(Some("oxide"), true).expect_err("cuda-oxide has no simulation");
        assert_eq!(b.kind, Kind::Mode, "{b}");
        assert_eq!(
            b.subject.as_ref().map(|s| s.name.as_str()),
            Some("WARPSPEC_CUDA_BACKEND")
        );
        assert!(b.hint.contains("unset WARPSPEC_CUDA_BACKEND"), "{b}");
        assert!(!b.hint.contains("cargo-oxide"), "{b}");
        // direct PTX writes the simulation's kernels too, so a simulation needs no NVRTC
        assert_eq!(compiler_choice_(None, true), Ok(Compiler::Default));
        assert_eq!(compiler_choice_(Some("ptx"), true), Ok(Compiler::Ptx));
        assert_eq!(compiler_choice_(None, false), Ok(Compiler::Default));
        assert_eq!(compiler_choice_(Some(""), false), Ok(Compiler::Default));
        assert_eq!(compiler_choice_(Some("nvrtc"), false), Ok(Compiler::Nvrtc));
        assert_eq!(compiler_choice_(Some("nvrtc"), true), Ok(Compiler::Nvrtc));
        assert_eq!(compiler_choice_(Some("ptx"), false), Ok(Compiler::Ptx));
        if !cfg!(windows) {
            assert_eq!(compiler_choice_(Some("oxide"), false), Ok(Compiler::Oxide));
        }
        let bad = compiler_choice_(Some("clang"), true).expect_err("none of nvrtc, ptx and oxide");
        assert_eq!(bad.kind, Kind::Device, "{bad}");
    }
}
