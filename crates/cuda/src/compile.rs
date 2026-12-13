//! Compiling a model's whole program (prelude, model, kernels) with NVRTC, and caching what
//! NVRTC made on disk, so a second check of the same model loads its kernels without
//! compiling. The cache key covers everything that changes the output: the source, the
//! target, the options and NVRTC's own version
//!
//! [`compile_direct`] writes the same kernels as PTX with warpspec-ptx instead, with no NVRTC,
//! which the driver compiles when it loads them, and [`compile_direct_program`] the
//! simulation's too

use std::fmt;
use std::io::Read;
use std::time::Instant;

use sha2::{Digest, Sha256};

use warpspec_cachefile::{CacheDir, Replace};
use warpspec_lir::gpu::Blocker;
use warpspec_ptx::Target;

use crate::nvrtc::{Nvrtc, NvrtcError};
use crate::{Model, Program};

/// A model's kernels, compiled or read from the cache, with the model they were compiled
/// from. Only [`compile`] makes one, so the state layout the search sizes its buffers by is
/// always the one the kernels were built for
#[derive(Clone, Debug)]
pub struct Kernels {
    model: Model,
    program: Program,
    arch: String,
    cubin: Option<Vec<u8>>,
    ptx: Option<String>,
    key: String,
    cached: bool,
    cache_written: bool,
    compile_s: f64,
    compiler: Compiler,
}

/// What made a model's kernels
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Compiler {
    /// NVRTC, of this version as `major.minor`
    Nvrtc(String),
    /// warpspec-ptx's direct PTX emitter, which needs no NVRTC
    DirectPtx,
}

impl fmt::Display for Compiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvrtc(v) => write!(f, "NVRTC {v}"),
            Self::DirectPtx => f.write_str("the built-in direct PTX emitter"),
        }
    }
}

impl Kernels {
    /// The model they were compiled from
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Which kernels they are
    pub fn program(&self) -> Program {
        self.program
    }

    /// The target they were compiled for, such as `sm_120`
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// The machine code for the arch, which the driver loads without compiling again
    pub fn cubin(&self) -> Option<&[u8]> {
        self.cubin.as_deref()
    }

    /// The PTX, which the driver compiles for the GPU it runs on
    pub fn ptx(&self) -> Option<&str> {
        self.ptx.as_deref()
    }

    /// The cache key: a hash of everything that went into the compile
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Whether they came from the cache
    pub fn cached(&self) -> bool {
        self.cached
    }

    /// Whether this compile actually wrote a new cache file on disk
    pub fn cache_written(&self) -> bool {
        self.cache_written
    }

    /// Seconds spent compiling, or reading the cache
    pub fn compile_s(&self) -> f64 {
        self.compile_s
    }

    /// What compiled them
    pub fn compiler(&self) -> &Compiler {
        &self.compiler
    }
}

/// Why a model's kernels could not be had
#[derive(Debug)]
pub enum CompileError {
    /// This NVRTC does not compile for the target, as a toolkit newer than an old GPU does not
    UnsupportedArch {
        arch: String,
        /// NVRTC's version, as `major.minor`
        nvrtc: String,
        /// The compute capabilities it does compile for, such as 120 for sm_120, in order
        supported: Vec<u32>,
    },
    /// The program did not compile; NVRTC's log says why
    Compile { log: String },
    /// No NVRTC, or an NVRTC call failed outside compilation
    Nvrtc(NvrtcError),
    /// The direct PTX emitter does not translate the model
    Direct(Blocker),
    /// The GPU is older than the direct PTX emitter's oldest target ([`warpspec_ptx::MIN_SM`]);
    /// the caller says what compiles for it, as only it knows which compilers a check may use
    ArchTooOld { arch: String },
    /// The model holds integers wider than NVRTC compiles on this platform ([`NVRTC_INT_BITS`])
    WideInteger { bits: u32, limit: u32 },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArch {
                arch,
                nvrtc,
                supported,
            } => {
                write!(f, "NVRTC {nvrtc} does not compile for {arch}")?;
                match (supported.first(), supported.last()) {
                    (Some(lo), Some(hi)) => write!(f, "; it supports sm_{lo} to sm_{hi}"),
                    _ => Ok(()),
                }
            }
            Self::Compile { log } => write!(f, "NVRTC could not compile the model:\n{log}"),
            Self::Nvrtc(e) => write!(f, "{e}"),
            Self::Direct(b) => write!(f, "{b}"),
            Self::ArchTooOld { arch } => write!(
                f,
                "the {} backend targets sm_{} and newer, not {arch}",
                warpspec_ptx::BACKEND,
                warpspec_ptx::MIN_SM
            ),
            Self::WideInteger { bits, limit } => write!(
                f,
                "the model holds {bits}-bit integers, and NVRTC's on this platform hold at most {limit} bits"
            ),
        }
    }
}

impl std::error::Error for CompileError {}

/// The widest integer NVRTC compiles here: the lowering writes __int128 for values wider
/// than 64 bits, which NVRTC accepts only when asked (`--device-int128`) and only where the
/// host's C++ has it, as MSVC on Windows does not
pub const NVRTC_INT_BITS: u32 = if cfg!(windows) { 64 } else { 128 };

/// NVRTC's options for `arch`
pub fn options(arch: &str) -> Vec<String> {
    let mut o = vec![
        format!("--gpu-architecture={arch}"),
        "-std=c++17".to_string(),
    ];
    if NVRTC_INT_BITS == 128 {
        o.push("--device-int128".to_string());
    }
    o
}

/// Whether NVRTC, whose integers hold `limit` bits, compiles `model`, refused before NVRTC
/// meets an `__int128` it would fail on with a log that reads like a fault in the model
fn fits_nvrtc(model: &Model, limit: u32) -> Result<(), CompileError> {
    match model.meta.int_bits {
        bits if bits > limit => Err(CompileError::WideInteger { bits, limit }),
        _ => Ok(()),
    }
}

/// The search kernels of `model` for `arch` (such as `sm_120`): from `cache`, a directory,
/// when it holds them, else compiled with `nvrtc` and stored there
pub fn compile(
    nvrtc: &Nvrtc,
    model: &Model,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    compile_program(nvrtc, model, Program::Search, arch, cache)
}

/// `compile`, for the kernels `program` names
pub fn compile_program(
    nvrtc: &Nvrtc,
    model: &Model,
    program: Program,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    fits_nvrtc(model, NVRTC_INT_BITS)?;
    let start = Instant::now();
    let version = format!("{}.{}", nvrtc.version.0, nvrtc.version.1);
    let src = model.program_source(program);
    let opts = options(arch);
    let key = {
        let mut h = Sha256::new();
        for part in [version.as_str(), arch, &opts.join(" "), &src] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        let d = h.finalize();
        d.iter()
            .take(10)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };

    if let Some(dir) = cache
        && let Some((cubin, ptx)) = read_cached(dir, &key)
    {
        return Ok(Kernels {
            model: model.clone(),
            program,
            arch: arch.to_string(),
            cubin,
            ptx,
            key,
            cached: true,
            cache_written: false,
            compile_s: start.elapsed().as_secs_f64(),
            compiler: Compiler::Nvrtc(version.clone()),
        });
    }

    // a target this NVRTC dropped fails here with what it does support, rather than as a
    // compile error that reads like a fault in the model; an NVRTC that cannot list its
    // targets leaves the check to the compile
    if let (Some(cap), Ok(supported)) = (capability(arch), nvrtc.supported_archs())
        && !supported.contains(&cap)
    {
        return Err(CompileError::UnsupportedArch {
            arch: arch.to_string(),
            nvrtc: version,
            supported,
        });
    }
    let out = nvrtc
        .compile(&src, &format!("{}.cu", model.meta.name), &opts)
        .map_err(|e| match e {
            NvrtcError::Compile { log } => CompileError::Compile { log },
            e => CompileError::Nvrtc(e),
        })?;
    // a cache that cannot be written costs the next check a compile, nothing more; a cubin
    // that landed before the PTX failed still grew the cache, so the session trims it
    let cache_written = cache.is_some_and(|dir| {
        write_kernels(dir, &key, out.cubin.as_deref(), out.ptx.as_deref()).landed > 0
    });
    Ok(Kernels {
        model: model.clone(),
        program,
        arch: arch.to_string(),
        cubin: out.cubin,
        ptx: out.ptx,
        key,
        cached: false,
        cache_written,
        compile_s: start.elapsed().as_secs_f64(),
        compiler: Compiler::Nvrtc(version),
    })
}

/// The search kernels of `model` for `arch` written as PTX by warpspec-ptx from `rs`, the
/// generator's Rust model, with no NVRTC: [`compile_direct_program`] for
/// [`Program::Search`]
pub fn compile_direct(
    model: &Model,
    rs: &str,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    compile_direct_program(model, rs, Program::Search, arch, cache)
}

/// Direct PTX compilation of [`Program::Search`] directly from an [`warpspec_lir::ir::Module`]
/// without re-parsing Rust source.
pub fn compile_direct_from_module(
    model: &Model,
    lir: &warpspec_lir::ir::Module,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    compile_direct_program_from_module(model, lir, Program::Search, arch, cache)
}

/// Direct PTX compilation of `program` from an already-constructed [`warpspec_lir::ir::Module`],
/// avoiding Rust-source re-parsing when `.lir` or direct IR is already available. The cache is
/// keyed on a deterministic digest of `lir` in a dedicated IR namespace after validating that
/// `lir.meta` agrees with `model.meta`.
pub fn compile_direct_program_from_module(
    model: &Model,
    lir: &warpspec_lir::ir::Module,
    program: Program,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    let start = Instant::now();
    let target = target(arch)?;
    // Validate the IR against the host metadata and pruned-check soundness rules before touching
    // the cache so mismatched or unchecked modules can never receive cached kernels.
    agrees(lir, &model.meta).map_err(CompileError::Direct)?;
    if lir.meta.pruned_checks && !lir.meta.pruned_lowered {
        return Err(CompileError::Direct(Blocker::pruned_checks(
            warpspec_ptx::BACKEND,
        )));
    }
    let ir_digest = warpspec_lir::wire::module_digest(lir)
        .map_err(|why| CompileError::Direct(Blocker::construct(warpspec_ptx::BACKEND, why)))?;
    let agreed = format!(
        "words={} view={} init_error={} symmetry={} actions={:?} pruned={:?}",
        model.meta.words,
        model.meta.view,
        model.meta.view_init_error,
        model.meta.symmetry,
        model.meta.view_actions(),
        model.meta.pruned
    );
    let which = match program {
        Program::Search => "search",
        Program::Simulate => "simulate",
    };
    let key = {
        let mut h = Sha256::new();
        for part in [
            "warpspec-ptx-ir",
            warpspec_ptx::SOURCES,
            which,
            arch,
            &agreed,
            &ir_digest,
        ] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        let d = h.finalize();
        d.iter()
            .take(10)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let kernels = |ptx: String, cached: bool, cache_written: bool| Kernels {
        model: model.clone(),
        program,
        arch: arch.to_string(),
        cubin: None,
        ptx: Some(ptx),
        key: key.clone(),
        cached,
        cache_written,
        compile_s: start.elapsed().as_secs_f64(),
        compiler: Compiler::DirectPtx,
    };
    if let Some(dir) = cache
        && let Some((_, Some(ptx))) = read_cached(dir, &key)
    {
        return Ok(kernels(ptx, true, false));
    }
    let ptx = match program {
        Program::Search => warpspec_ptx::emit(lir, target),
        Program::Simulate => warpspec_ptx::emit_simulation(lir, target),
    }
    .map_err(CompileError::Direct)?;
    let cache_written = cache.is_some_and(|dir| write_cached(dir, &key, None, Some(&ptx)).is_ok());
    Ok(kernels(ptx, false, cache_written))
}

/// The kernels `program` names of `model` for `arch` written as PTX by warpspec-ptx from
/// `rs`, the generator's Rust model, with no NVRTC; the driver compiles the PTX when the
/// search or the simulator loads it. A model that checks the states its CONSTRAINT prunes is
/// lowered with those checks ([`warpspec_ptx::lower_model`]), which both programs make. The
/// PTX goes into `cache`, a directory, under a hash of what decides it: the program, the Rust,
/// the arch, the emitter's sources ([`warpspec_ptx::SOURCES`]) and what the metadata must
/// agree with the IR on (the state's width, the VIEW, `INIT_ERROR`, the SYMMETRY, the pruned
/// checks and the dense key's width), so a second check of the same model and metadata reads it
/// back without lowering or emitting again, and metadata that disagrees with the Rust misses
/// the cache and is refused. Lowering and emitting recurse as deeply as the model's expressions nest, so a large model needs a
/// thread with a large stack
pub fn compile_direct_program(
    model: &Model,
    rs: &str,
    program: Program,
    arch: &str,
    cache: Option<&CacheDir>,
) -> Result<Kernels, CompileError> {
    let start = Instant::now();
    let target = target(arch)?;
    let agreed = format!(
        "words={} view={} init_error={} symmetry={} actions={:?} pruned={:?} dense_key_bits={}",
        model.meta.words,
        model.meta.view,
        model.meta.view_init_error,
        model.meta.symmetry,
        model.meta.view_actions(),
        model.meta.pruned,
        model.meta.dense_key_bits
    );
    let which = match program {
        Program::Search => "search",
        Program::Simulate => "simulate",
    };
    let key = {
        let mut h = Sha256::new();
        for part in [
            "warpspec-ptx",
            warpspec_ptx::SOURCES,
            which,
            arch,
            &agreed,
            rs,
        ] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        let d = h.finalize();
        d.iter()
            .take(10)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let kernels = |ptx: String, cached: bool, cache_written: bool| Kernels {
        model: model.clone(),
        program,
        arch: arch.to_string(),
        cubin: None,
        ptx: Some(ptx),
        key: key.clone(),
        cached,
        cache_written,
        compile_s: start.elapsed().as_secs_f64(),
        compiler: Compiler::DirectPtx,
    };
    if let Some(dir) = cache
        && let Some((_, Some(ptx))) = read_cached(dir, &key)
    {
        return Ok(kernels(ptx, true, false));
    }
    let lir = warpspec_ptx::lower_model(rs).map_err(CompileError::Direct)?;
    agrees(&lir, &model.meta).map_err(CompileError::Direct)?;
    let ptx = match program {
        Program::Search => warpspec_ptx::emit(&lir, target),
        Program::Simulate => warpspec_ptx::emit_simulation(&lir, target),
    }
    .map_err(CompileError::Direct)?;
    // a cache that cannot be written costs nothing: the PTX is in hand
    let cache_written = cache.is_some_and(|dir| write_cached(dir, &key, None, Some(&ptx)).is_ok());
    Ok(kernels(ptx, false, cache_written))
}

/// Whether the IR lowered from the Rust model agrees with the metadata the host runs it by:
/// the state's width, and the VIEW and `INIT_ERROR`, since the host stops after Init by the
/// metadata's, and the dense key's width, which sizes the bitmap the kernels set bits in
fn agrees(
    module: &warpspec_lir::ir::Module,
    meta: &warpspec_lir::meta::ModelMeta,
) -> Result<(), Blocker> {
    let ir = &module.meta;
    let actions = match &module.live {
        warpspec_lir::ir::Liveness::Lowered(l) if ir.view && !ir.symmetry && !ir.pruned_checks => {
            let live = l
                .meta()
                .map_err(|why| Blocker::construct(warpspec_ptx::BACKEND, why))?;
            live.actions_only().then_some(live)
        }
        _ => None,
    };
    if actions.as_ref() != meta.view_actions() {
        return Err(Blocker::construct(
            warpspec_ptx::BACKEND,
            "the IR and metadata disagree on the VIEW step checks",
        ));
    }
    if ir.words != meta.words as u64 {
        return Err(Blocker::construct(
            warpspec_ptx::BACKEND,
            format!(
                "the IR has {} words per state and the metadata {}",
                ir.words, meta.words
            ),
        ));
    }
    if (ir.view, ir.view_init_error) != (meta.view, meta.view_init_error) {
        return Err(Blocker::construct(
            warpspec_ptx::BACKEND,
            "the IR's VIEW and its metadata's disagree",
        ));
    }
    if ir.symmetry != meta.symmetry {
        return Err(Blocker::construct(
            warpspec_ptx::BACKEND,
            "the IR's SYMMETRY and its metadata's disagree",
        ));
    }
    match &meta.pruned {
        warpspec_lir::meta::Pruned::None => {
            if ir.pruned_checks {
                return Err(Blocker::construct(
                    warpspec_ptx::BACKEND,
                    "the IR checks pruned states, but the metadata reports none",
                ));
            }
        }
        warpspec_lir::meta::Pruned::Skipped => {
            return Err(Blocker::pruned_checks(warpspec_ptx::BACKEND));
        }
        warpspec_lir::meta::Pruned::Checked(codes) => {
            if !ir.pruned_checks || !ir.pruned_lowered {
                return Err(Blocker::construct(
                    warpspec_ptx::BACKEND,
                    "the metadata requires pruned-state checks, but the IR does not carry them",
                ));
            }
            if ir.pruned_property != codes.property
                || ir.pruned_truncated != codes.truncated
                || ir.init_pruned != codes.init
            {
                return Err(Blocker::construct(
                    warpspec_ptx::BACKEND,
                    "the IR's pruned-state codes and its metadata's disagree",
                ));
            }
        }
    }
    if ir.dense_key_bits != meta.dense_key_bits {
        return Err(Blocker::construct(
            warpspec_ptx::BACKEND,
            format!(
                "the IR's dense key has {} bits and the metadata's {}",
                ir.dense_key_bits, meta.dense_key_bits
            ),
        ));
    }
    Ok(())
}

/// The direct PTX emitter's target for `arch`, or [`CompileError::ArchTooOld`]
pub(crate) fn target(arch: &str) -> Result<Target, CompileError> {
    Target::parse(arch).ok_or_else(|| CompileError::ArchTooOld {
        arch: arch.to_string(),
    })
}

/// The compute capability a target names, such as 120 for `sm_120`, `compute_120` or
/// `sm_120a`
fn capability(arch: &str) -> Option<u32> {
    let rest = arch
        .strip_prefix("sm_")
        .or_else(|| arch.strip_prefix("compute_"))?;
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..digits].parse().ok()
}

type Cached = (Option<Vec<u8>>, Option<String>);

/// How many leading bytes of a cached kernel file [`is_kernel_head`] reads
pub const KERNEL_HEAD: u64 = 8192;

/// Ownership header prepended to every `.ptx` file written to the cache (`v1/ptx/`, `v1/cuda/`)
/// so a foreign PTX file from another CUDA tool is never mistaken for warpspec's own
pub const PTX_CACHE_HEADER: &str = "// warpspec-ptx-v1\n";

/// Ownership magic prepended to every `.cubin` file written to the cache (`v1/cuda/`) so a
/// foreign ELF binary or CUBIN is never mistaken for warpspec's own
pub const CUBIN_CACHE_MAGIC: &[u8] = b"WSCUBIN1";

/// Leading bytes of a cached CUBIN: warpspec's magic followed by the ELF header
const CUBIN_FULL_HEAD: &[u8] = b"WSCUBIN1\x7fELF";

/// Whether `bytes` starts with `head` (or, for a `partial` write, is a prefix of `head`)
fn starts_as(bytes: &[u8], head: &[u8], partial: bool) -> bool {
    if partial {
        let n = bytes.len().min(head.len());
        bytes[..n] == head[..n]
    } else {
        bytes.starts_with(head)
    }
}

/// Whether `head`, at most the first [`KERNEL_HEAD`] bytes of a cached kernel file, is one
/// warpspec writes: a CUBIN (`cubin`) starts with [`CUBIN_CACHE_MAGIC`] followed by an ELF
/// header, and PTX text starts with [`PTX_CACHE_HEADER`] and has its `.version` directive near
/// the top. A `partial` file a writer may have stopped in the middle of need only start with
/// that header. This is the one rule for the `ptx/` and `cuda/` areas: a lookup reads only such
/// a file, a write replaces only one, and the cache's maintenance counts and removes only one,
/// so a file another tool left at a kernel's name — even a valid PTX or ELF file — is never
/// read, overwritten or deleted
pub fn is_kernel_head(cubin: bool, head: &[u8], partial: bool) -> bool {
    if cubin {
        return starts_as(head, CUBIN_FULL_HEAD, partial);
    }
    if partial {
        return starts_as(head, PTX_CACHE_HEADER.as_bytes(), true);
    }
    let Some(body) = head.strip_prefix(PTX_CACHE_HEADER.as_bytes()) else {
        return false;
    };
    std::str::from_utf8(body)
        .ok()
        .or_else(|| {
            // a head cut inside a multibyte character still reads up to it
            let valid = std::str::from_utf8(body).err()?.valid_up_to();
            std::str::from_utf8(&body[..valid]).ok()
        })
        .is_some_and(|t| t.lines().any(|l| l.trim_start().starts_with(".version")))
}

/// Whether the open kernel `file` holds what [`is_kernel_head`] accepts
fn owns_kernel(cubin: bool, file: &mut std::fs::File) -> bool {
    let mut head = Vec::new();
    file.take(KERNEL_HEAD).read_to_end(&mut head).is_ok() && is_kernel_head(cubin, &head, false)
}

/// The cached CUBIN and PTX under `key`, when there is at least one. A file lacking warpspec's
/// cache header ([`is_kernel_head`]), as another tool may leave, reads as absent after reading
/// at most [`KERNEL_HEAD`] bytes, so the caller compiles again and keeps the file. Valid hits
/// refresh stale modification times at most once per hour so LRU pruning keeps recently used
/// kernels
pub(crate) fn read_cached(dir: &CacheDir, key: &str) -> Option<Cached> {
    read_cached_with_prefix(dir, key, None)
}

/// Like [`read_cached`], requiring any cached PTX body (after [`PTX_CACHE_HEADER`]) to start
/// with `ptx_prefix` when given before accepting it or refreshing its modification time
pub(crate) fn read_cached_with_prefix(
    dir: &CacheDir,
    key: &str,
    ptx_prefix: Option<&str>,
) -> Option<Cached> {
    let cubin = read_owned_kernel(dir, &format!("{key}.cubin"), true, |c| {
        Some(c[CUBIN_CACHE_MAGIC.len()..].to_vec())
    });
    let ptx = read_owned_kernel(dir, &format!("{key}.ptx"), false, |bytes| {
        let text = String::from_utf8(bytes).ok()?;
        let body = text.strip_prefix(PTX_CACHE_HEADER)?;
        ptx_prefix
            .is_none_or(|prefix| body.starts_with(prefix))
            .then(|| body.to_string())
    });
    (cubin.is_some() || ptx.is_some()).then_some((cubin, ptx))
}

/// Reads the cached kernel `name` under `dir` only after verifying its first [`KERNEL_HEAD`]
/// bytes with [`is_kernel_head`], never following a symlink and never reading the body of a
/// foreign file into memory. Refreshes stale modification times through the same handle when
/// `parse` accepts it
fn read_owned_kernel<T>(
    dir: &CacheDir,
    name: &str,
    cubin: bool,
    parse: impl FnOnce(Vec<u8>) -> Option<T>,
) -> Option<T> {
    let mut file = dir.open_regular(name).ok()?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(KERNEL_HEAD)
        .read_to_end(&mut bytes)
        .ok()?;
    if !is_kernel_head(cubin, &bytes, false) {
        return None;
    }
    file.read_to_end(&mut bytes).ok()?;
    let parsed = parse(bytes)?;
    warpspec_cachefile::touch_if_stale(&file);
    Some(parsed)
}

/// What [`write_kernels`] put in the cache. Each file lands whole or not at all, and the first
/// that fails stops the write, so the files before it stay: a write that stops short may still
/// have grown the cache
pub(crate) struct KernelWrite {
    /// How many files landed
    pub(crate) landed: usize,
    /// Why the write stopped short, when it did
    pub(crate) error: Option<std::io::Error>,
}

/// Stores what NVRTC or direct PTX made under `key`, stamped with [`CUBIN_CACHE_MAGIC`] /
/// [`PTX_CACHE_HEADER`]; each file goes in under a temporary name and is renamed into place
/// through the root-anchored cache directory, so a concurrent check never reads half a file and
/// a symlink is never followed or overwritten. A file at either name that [`is_kernel_head`]
/// does not own is foreign and kept, failing the write
pub(crate) fn write_kernels(
    dir: &CacheDir,
    key: &str,
    cubin: Option<&[u8]>,
    ptx: Option<&str>,
) -> KernelWrite {
    let mut landed = 0;
    let mut write = |name: String, bytes: &[u8], cubin: bool| -> std::io::Result<()> {
        let owns = |f: &mut std::fs::File| owns_kernel(cubin, f);
        dir.write_atomic(name, bytes, Replace::Owned(&owns))?;
        landed += 1;
        Ok(())
    };
    let wrote = (|| -> std::io::Result<()> {
        if let Some(c) = cubin {
            let mut stamped = Vec::with_capacity(CUBIN_CACHE_MAGIC.len() + c.len());
            stamped.extend_from_slice(CUBIN_CACHE_MAGIC);
            stamped.extend_from_slice(c);
            write(format!("{key}.cubin"), &stamped, true)?;
        }
        if let Some(p) = ptx {
            let stamped = format!("{PTX_CACHE_HEADER}{p}");
            write(format!("{key}.ptx"), stamped.as_bytes(), false)?;
        }
        Ok(())
    })();
    KernelWrite {
        landed,
        error: wrote.err(),
    }
}

/// [`write_kernels`], as whether every file landed
pub(crate) fn write_cached(
    dir: &CacheDir,
    key: &str,
    cubin: Option<&[u8]>,
    ptx: Option<&str>,
) -> std::io::Result<()> {
    match write_kernels(dir, key, cubin, ptx).error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::time::{Duration, SystemTime};

    use super::*;

    #[test]
    fn targets_name_their_compute_capability() {
        assert_eq!(capability("sm_120"), Some(120));
        assert_eq!(capability("compute_75"), Some(75));
        assert_eq!(capability("sm_90a"), Some(90));
        assert_eq!(capability("sm_100f"), Some(100));
        assert_eq!(capability("gfx90a"), None);
        assert_eq!(capability("sm_"), None);
    }

    /// A file another tool left at the exact names NVRTC's kernels go to is neither read nor
    /// replaced, while warpspec's own kernels there are read and replaced
    #[test]
    fn a_foreign_file_at_a_kernel_name_is_never_read_or_replaced() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let key = "0123456789abcdef0123";
        let ptx = ".version 8.0\n.target sm_89\n";
        let cubin = b"\x7fELF\x02\x01";
        let notes = "My own notes\n";
        for name in [format!("{key}.cubin"), format!("{key}.ptx")] {
            std::fs::write(dir.path().join(&name), notes).unwrap();
        }
        assert!(read_cached(&cache, key).is_none());
        // the foreign cubin stops the write before anything lands
        let refused = write_kernels(&cache, key, Some(cubin), Some(ptx));
        assert_eq!(refused.landed, 0);
        let refused = refused.error.expect("the foreign cubin stops the write");
        assert_eq!(refused.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read_to_string(dir.path().join(format!("{key}.cubin"))).unwrap(),
            notes
        );
        std::fs::remove_file(dir.path().join(format!("{key}.cubin"))).unwrap();
        // the cubin lands before the foreign PTX stops the write, and the write says so, so
        // the session that made it still trims the cache
        let partial = write_kernels(&cache, key, Some(cubin), Some(ptx));
        assert_eq!(partial.landed, 1);
        let refused = partial.error.expect("the foreign PTX stops the write");
        assert_eq!(refused.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(read_cached(&cache, key), Some((Some(cubin.to_vec()), None)));
        assert_eq!(
            std::fs::read_to_string(dir.path().join(format!("{key}.ptx"))).unwrap(),
            notes
        );

        // even a foreign valid ELF binary or foreign valid PTX lacking warpspec's cache header
        // is refused and kept intact
        std::fs::write(dir.path().join(format!("{key}.cubin")), cubin).unwrap();
        std::fs::write(dir.path().join(format!("{key}.ptx")), ptx).unwrap();
        assert!(read_cached(&cache, key).is_none());
        assert_eq!(
            write_cached(&cache, key, Some(cubin), Some(ptx))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            std::fs::read(dir.path().join(format!("{key}.cubin"))).unwrap(),
            cubin
        );
        std::fs::remove_file(dir.path().join(format!("{key}.cubin"))).unwrap();
        assert_eq!(
            write_cached(&cache, key, Some(cubin), Some(ptx))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join(format!("{key}.ptx"))).unwrap(),
            ptx
        );

        std::fs::remove_file(dir.path().join(format!("{key}.ptx"))).unwrap();
        write_cached(&cache, key, Some(cubin), Some(ptx)).unwrap();
        let newer = ".version 8.5\n.target sm_89\n";
        write_cached(&cache, key, Some(cubin), Some(newer)).unwrap();
        assert_eq!(
            read_cached(&cache, key),
            Some((Some(cubin.to_vec()), Some(newer.to_string())))
        );
    }

    /// VariantMsgs, whose 124-bit state variable the model holds in 128-bit integers
    fn wide_model() -> (Model, &'static str) {
        let rs = include_str!("../../ptx/fixtures/variant_msgs.rs");
        let low = warpspec_lir::lower_model(rs, "variant_msgs", warpspec_lir::Dialect::Cuda)
            .expect("the CUDA lowering takes 128-bit integers on every platform");
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        (model, rs)
    }

    /// The metadata carries the model's widest integer, so NVRTC without 128-bit integers
    /// refuses the model before compiling, while one with them takes it
    #[test]
    fn nvrtc_refuses_integers_wider_than_its_own() {
        let (model, _) = wide_model();
        assert_eq!(model.meta.int_bits, 128);
        match fits_nvrtc(&model, 64) {
            Err(CompileError::WideInteger {
                bits: 128,
                limit: 64,
            }) => {}
            other => panic!("{other:?}"),
        }
        assert!(fits_nvrtc(&model, 128).is_ok());
        assert_eq!(
            options("sm_89").contains(&"--device-int128".to_string()),
            NVRTC_INT_BITS == 128
        );
    }

    /// The direct PTX of each program of a model that checks pruned states: the simulation's
    /// kernels and the search's, its counterexample kernels included, cached apart
    #[test]
    fn direct_ptx_writes_each_program_with_its_pruned_checks() {
        let rs = include_str!("../../../model/gen/trace_pruned.rs");
        let low = warpspec_lir::lower_model(rs, "trace_pruned", warpspec_lir::Dialect::Cuda)
            .expect("the CUDA lowering");
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let at = Some(&cache);
        let search = compile_direct(&model, rs, "sm_89", at).expect("the search's PTX");
        let sim = compile_direct_program(&model, rs, Program::Simulate, "sm_89", at)
            .expect("the simulation's PTX");
        assert_eq!(
            (search.program(), sim.program()),
            (Program::Search, Program::Simulate)
        );
        assert_ne!(search.key(), sim.key());
        let (sp, mp) = (search.ptx().expect("PTX"), sim.ptx().expect("PTX"));
        for k in ["ws_expand", "ws_tr_eval", "ws_tr_count", "ws_tr_emit"] {
            assert!(sp.contains(&format!(".entry {k}(")), "{k}");
        }
        for k in [
            "ws_sim_start",
            "ws_sim_walk",
            "ws_sim_replay",
            "ws_sim_init",
        ] {
            assert!(mp.contains(&format!(".entry {k}(")), "{k}");
            assert!(!sp.contains(&format!(".entry {k}(")), "{k}");
        }
        let again = compile_direct_program(&model, rs, Program::Simulate, "sm_89", at)
            .expect("the simulation's PTX");
        assert!(again.cached());
        assert_eq!(
            (again.program(), again.ptx()),
            (Program::Simulate, Some(mp))
        );
    }

    /// A file at a kernel's PTX name that is empty or has no `.version` is not one warpspec
    /// writes, whose atomic writes never leave either: it is never handed to the driver, and it
    /// is kept while the kernels are compiled in memory
    #[test]
    fn a_ptx_name_holding_no_ptx_is_compiled_around_and_kept() {
        let (model, rs) = wide_model();
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let first = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(!first.cached);
        assert!(first.cache_written());
        let path = dir.path().join(format!("{}.ptx", first.key));
        let whole = first.ptx.clone().expect("the compiled PTX");
        let on_disk = std::fs::read_to_string(&path).expect("the cached PTX");
        assert!(on_disk.starts_with(PTX_CACHE_HEADER), "{on_disk:.80}");
        let again = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(again.cached);
        assert!(!again.cache_written());
        for foreign in [
            "",
            "// written by warpspec-ptx\n.target sm_89\n",
            ".version 8.0\n.target sm_89\n// foreign PTX\n",
        ] {
            std::fs::write(&path, foreign).expect("plant the file");
            let k = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
            assert!(!k.cached, "{foreign:?} read as a cache hit");
            assert!(!k.cache_written(), "{foreign:?} replaced");
            assert_eq!(k.ptx.as_deref(), Some(whole.as_str()));
            assert_eq!(std::fs::read_to_string(&path).expect("kept"), foreign);
        }
    }

    /// A VIEW model whose view fails on an initial state
    fn view_model() -> (Model, &'static str) {
        let rs = include_str!("../../ptx/fixtures/view_init_error.rs");
        let low = warpspec_lir::lower_model(rs, "view_init_error", warpspec_lir::Dialect::Cuda)
            .expect("the CUDA lowering takes a VIEW");
        assert!(low.meta.view && low.meta.view_init_error);
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        (model, rs)
    }

    /// Metadata that disagrees with the Rust on the VIEW is refused, even once the PTX of the
    /// agreeing pair is cached
    #[test]
    fn a_cached_ptx_never_runs_by_metadata_of_another_view() {
        let (model, rs) = view_model();
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let first = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(!first.cached);
        assert!(
            compile_direct(&model, rs, "sm_89", Some(&cache))
                .expect("PTX")
                .cached
        );
        for (view, init_error) in [(true, false), (false, false)] {
            let mut other = model.clone();
            other.meta.view = view;
            other.meta.view_init_error = init_error;
            match compile_direct(&other, rs, "sm_89", Some(&cache)) {
                Err(CompileError::Direct(b)) => {
                    assert!(b.reason.contains("VIEW"), "{b:?}")
                }
                Ok(k) => panic!("view {view} init_error {init_error}: cached {}", k.cached),
                Err(e) => panic!("{e:?}"),
            }
        }
    }

    /// Metadata that disagrees with the Rust on the dense key's width is refused, before and
    /// after the PTX of the agreeing pair is cached, since that width sizes the bitmap
    #[test]
    fn a_cached_ptx_never_runs_by_metadata_of_another_dense_key() {
        let rs = include_str!("../../../model/gen/trace_diehard.rs");
        let low = warpspec_lir::lower_model(rs, "trace_diehard", warpspec_lir::Dialect::Cuda)
            .expect("the CUDA lowering");
        assert_eq!(low.meta.dense_key_bits, 10);
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let narrow = |m: &Model| {
            let mut other = m.clone();
            other.meta.dense_key_bits = 6;
            match compile_direct(&other, rs, "sm_89", Some(&cache)) {
                Err(CompileError::Direct(b)) => assert!(b.reason.contains("dense key"), "{b:?}"),
                Ok(k) => panic!("a 6-bit key compiled, cached {}", k.cached),
                Err(e) => panic!("{e:?}"),
            }
        };
        narrow(&model);
        assert!(
            !compile_direct(&model, rs, "sm_89", Some(&cache))
                .expect("PTX")
                .cached
        );
        assert!(
            compile_direct(&model, rs, "sm_89", Some(&cache))
                .expect("PTX")
                .cached
        );
        narrow(&model);
    }

    /// A warm PTX cache hit refreshes a modification time older than an hour and leaves a
    /// recent one untouched; a cache that cannot be written reports `cache_written() == false`
    #[test]
    fn ptx_cache_hits_refresh_stale_mtimes_hourly_and_report_actual_writes() {
        let (model, rs) = wide_model();
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = CacheDir::root(dir.path());
        let first = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(first.cache_written());
        let path = dir.path().join(format!("{}.ptx", first.key));

        // fresh hit: mtime unchanged
        let fresh_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let warm_fresh = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(warm_fresh.cached() && !warm_fresh.cache_written());
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            fresh_mtime
        );

        // stale (>1h) hit: mtime refreshed
        let old = SystemTime::now() - Duration::from_secs(7200);
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(old)
            .unwrap();
        let warm_stale = compile_direct(&model, rs, "sm_89", Some(&cache)).expect("PTX");
        assert!(warm_stale.cached() && !warm_stale.cache_written());
        let after = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert!(
            after > SystemTime::now() - Duration::from_secs(60),
            "stale PTX hit did not refresh mtime"
        );

        // unwritable cache path (a regular file standing in for a directory): compile succeeds
        // but reports `cache_written() == false`
        let not_a_dir = dir.path().join("blocked");
        std::fs::write(&not_a_dir, b"x").unwrap();
        let blocked = CacheDir::under(dir.path(), "blocked");
        let uncached = compile_direct(&model, rs, "sm_89", Some(&blocked)).expect("PTX");
        assert!(!uncached.cached() && !uncached.cache_written());
    }

    /// A symlinked `ptx/` (or intermediate ancestor) beneath the cache root is never followed for
    /// reading, touching or writing cached PTX files
    #[cfg(unix)]
    #[test]
    fn symlinked_ptx_cache_dir_never_reads_touches_or_writes_outside() {
        use std::os::unix::fs::symlink;

        let (model, rs) = wide_model();
        let t = tempfile::tempdir().expect("a temporary directory");
        let external = t.path().join("external");
        let ext_dir = CacheDir::root(&external);
        let warm = compile_direct(&model, rs, "sm_89", Some(&ext_dir)).expect("PTX");
        let ext_ptx = external.join(format!("{}.ptx", warm.key));
        let old = SystemTime::now() - Duration::from_secs(7200);
        File::options()
            .write(true)
            .open(&ext_ptx)
            .unwrap()
            .set_modified(old)
            .unwrap();
        let before = std::fs::metadata(&ext_ptx).unwrap().modified().unwrap();

        let cache = t.path().join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        symlink(&external, cache.join("ptx")).unwrap();
        let anchored = CacheDir::under(&cache, "ptx");
        let res = compile_direct(&model, rs, "sm_89", Some(&anchored)).expect("PTX");
        assert!(!res.cached(), "followed symlinked ptx/ for a cache hit");
        assert!(!res.cache_written(), "wrote through symlinked ptx/");
        assert_eq!(
            std::fs::metadata(&ext_ptx).unwrap().modified().unwrap(),
            before,
            "touched external PTX through symlinked ptx/"
        );
    }

    /// A multi-gigabyte sparse foreign `.ptx` or `.cubin` file at a cache key must be rejected
    /// after reading only its leading header bytes, never allocating or reading the full file into
    /// memory
    #[test]
    fn read_cached_rejects_huge_sparse_foreign_kernel_without_reading_body() {
        use std::io::Write;
        let t = tempfile::tempdir().expect("tempdir");
        let dir = CacheDir::root(t.path());
        let key = "0123456789abcdef0123";
        for ext in ["ptx", "cubin"] {
            let path = t.path().join(format!("{key}.{ext}"));
            let mut f = File::create(&path).unwrap();
            f.write_all(b"foreign cache file\n").unwrap();
            f.set_len(5u64 << 30).unwrap();
        }
        assert!(read_cached(&dir, key).is_none());
    }

    #[test]
    fn direct_module_compile_rejects_mismatched_pruned_metadata() {
        let pruned_rs = include_str!("../../../model/gen/trace_pruned.rs");
        let ovf_rs = include_str!("../../../model/gen/trace_overflow.rs");
        let pruned_low =
            warpspec_lir::lower_model(pruned_rs, "trace_pruned", warpspec_lir::Dialect::Cuda)
                .expect("trace_pruned lowers");
        let ovf_ir = warpspec_ptx::lower_model(ovf_rs).expect("trace_overflow lowers");
        let pruned_model = Model {
            meta: pruned_low.meta,
            cu: pruned_low.code,
        };
        let err = compile_direct_from_module(&pruned_model, &ovf_ir, "sm_89", None)
            .expect_err("pruned metadata paired with non-pruned IR must be refused");
        assert!(
            matches!(err, CompileError::Direct(ref b) if b.reason.contains("pruned")),
            "unexpected error: {err}"
        );
    }

    /// Ordered expansion owns the step checks. A cache hit must not let
    /// metadata route the search to the unchecked expansion instead.
    #[test]
    fn cached_view_steps_require_matching_action_tables() {
        let mut m =
            warpspec_lir::lower(include_str!("../../../model/gen/live_counter_action.rs")).unwrap();
        m.meta.view = true;
        m.meta.dense_key_bits = 0;
        let low = warpspec_lir::lower_module(m, "counter", warpspec_lir::Dialect::Cuda).unwrap();
        let mut model = Model {
            meta: low.meta,
            cu: low.code,
        };
        let dir = tempfile::tempdir().unwrap();
        let cache = CacheDir::root(dir.path());
        let build =
            |model: &Model| compile_direct_from_module(model, &low.module, "sm_89", Some(&cache));
        assert!(!build(&model).unwrap().cached);
        assert!(build(&model).unwrap().cached);
        model.meta.liveness = None;
        let err = build(&model).expect_err("missing step checks");
        assert!(matches!(err, CompileError::Direct(ref b) if b.reason.contains("VIEW step")));
    }

    #[test]
    fn direct_module_compile_matches_rust_source_ptx() {
        let rs = include_str!("../../../model/gen/trace_pruned.rs");
        let low = warpspec_lir::lower_model(rs, "trace_pruned", warpspec_lir::Dialect::Cuda)
            .expect("trace_pruned lowers");
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        let from_rs = compile_direct(&model, rs, "sm_89", None).expect("from Rust");
        let from_ir =
            compile_direct_from_module(&model, &low.module, "sm_89", None).expect("from IR");
        assert_eq!(
            from_rs.ptx(),
            from_ir.ptx(),
            "typed IR and Rust PTX must match byte-for-byte"
        );
        assert_ne!(
            from_rs.key(),
            from_ir.key(),
            "typed IR cache namespace must stay distinct from Rust-source namespace"
        );
    }
}
