//! The cuda-oxide toolchain and the PTX and GPU host builds: `cargo xtask build env`,
//! `install-oxide`, `oxide-setup`, `ptx` and `gpu`

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::LazyLock;

use color_eyre::eyre::{Context, Result, bail, eyre};
use regex::Regex;

use crate::util::{self, capture_now, merged_now, tail_lines};

/// The cuda-rust repository cargo-oxide comes from
pub const OXIDE_REPO: &str = "https://github.com/NVIDIA/cuda-rust.git";
/// The pinned cuda-rust commit, which `kernels/Cargo.toml` pins too
pub const OXIDE_REV: &str = "8d825486993f806903d8968232214ddafa8ed7da";
/// The Rust toolchain cargo-oxide builds with, as `kernels/rust-toolchain.toml` names it
pub const TOOLCHAIN: &str = "1.99.1";
/// The kernels crate's package name
pub const KERNELS_PACKAGE: &str = "tla-gpu-kernels";
/// The kernels crate feature that compiles the hand-written kernels and model/gen
pub const KERNELS_BUILTIN_FEATURE: &str = "builtin-models";

/// A CUDA compute capability such as `sm_89`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arch(String);

impl FromStr for Arch {
    type Err = color_eyre::Report;

    fn from_str(s: &str) -> Result<Self> {
        static ARCH: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^sm_\d+$").expect("static regex"));
        if !ARCH.is_match(s) {
            bail!("the arch must look like sm_89, not {s:?}");
        }

        Ok(Self(s.to_string()))
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Arch {
    /// The arch the host embeds PTX for (`kernels/ptx/tla_gpu.sm_120.ptx`)
    pub fn host_default() -> Self {
        Self("sm_120".into())
    }
}

/// The environment cargo-oxide runs in: a project-owned `CARGO_HOME` holding cargo-oxide
/// and its one-slot backend cache, CUDA, libclang and libdevice
#[derive(Clone, Debug)]
pub struct Oxide {
    /// The checkout whose `kernels/` crate builds
    pub root: PathBuf,
    /// The project `CARGO_HOME`, keyed by the pinned revision
    pub cargo_home: PathBuf,
    /// The PTX target directory prefix (`TLAGPU_TARGET`), on disk rather than tmpfs
    pub target: PathBuf,
    /// `CUDA_HOME`
    pub cuda_home: PathBuf,
    /// `LIBCLANG_PATH`
    pub libclang: PathBuf,
    /// `CUDA_OXIDE_LIBDEVICE`
    pub libdevice: PathBuf,
}

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

impl Oxide {
    /// The environment for `root`, with `TLAGPU_TARGET`, `CUDA_HOME`, `LIBCLANG_PATH` and
    /// `CUDA_OXIDE_LIBDEVICE` taken from the caller when set
    pub fn from_env(root: &Path) -> Result<Self> {
        let cache = util::cache_dir()?;
        let cuda_home = env_path("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into());
        Ok(Self {
            root: root.to_path_buf(),
            cargo_home: cache.join(format!("cargo-oxide-{}", &OXIDE_REV[..12])),
            target: env_path("TLAGPU_TARGET").unwrap_or_else(|| cache.join("target")),
            libclang: env_path("LIBCLANG_PATH").unwrap_or_else(|| "/usr/lib/llvm-21/lib".into()),
            libdevice: env_path("CUDA_OXIDE_LIBDEVICE")
                .unwrap_or_else(|| cuda_home.join("nvvm/libdevice/libdevice.10.bc")),
            cuda_home,
        })
    }

    /// `PATH` with the project cargo-oxide and CUDA's tools first
    pub fn path(&self) -> Result<OsString> {
        let mut dirs = vec![self.cargo_home.join("bin"), self.cuda_home.join("bin")];
        dirs.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        Ok(std::env::join_paths(dirs)?)
    }

    /// Every variable the environment sets, in the order `build env` prints them
    pub fn vars(&self) -> Result<Vec<(&'static str, OsString)>> {
        Ok(vec![
            ("TLAGPU_ROOT", self.root.clone().into()),
            ("TLAGPU_OXIDE_REPO", OXIDE_REPO.into()),
            ("TLAGPU_OXIDE_REV", OXIDE_REV.into()),
            ("TLAGPU_TOOLCHAIN", TOOLCHAIN.into()),
            ("CARGO_HOME", self.cargo_home.clone().into()),
            ("TLAGPU_TARGET", self.target.clone().into()),
            ("CUDA_HOME", self.cuda_home.clone().into()),
            ("PATH", self.path()?),
            ("LIBCLANG_PATH", self.libclang.clone().into()),
            ("CUDA_OXIDE_LIBDEVICE", self.libdevice.clone().into()),
        ])
    }

    /// A command in this environment, without the toolchain overrides that would beat
    /// `+toolchain`
    pub fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Result<Command> {
        let mut cmd = Command::new(program);
        util::scrub_toolchain_env(&mut cmd);
        for (k, v) in self.vars()? {
            cmd.env(k, v);
        }

        Ok(cmd)
    }

    /// `cargo +TOOLCHAIN` in this environment
    pub fn cargo(&self) -> Result<Command> {
        let mut cmd = self.command("cargo")?;
        cmd.arg(format!("+{TOOLCHAIN}"));
        Ok(cmd)
    }

    /// `rustc +TOOLCHAIN` in this environment
    pub fn rustc(&self) -> Result<Command> {
        let mut cmd = self.command("rustc")?;
        cmd.arg(format!("+{TOOLCHAIN}"));
        Ok(cmd)
    }

    fn stamp_path(&self) -> PathBuf {
        self.cargo_home.join("cargo-oxide.rev")
    }

    fn stamp_wanted() -> String {
        format!("{OXIDE_REPO} {OXIDE_REV}")
    }

    /// Whether the installed cargo-oxide is the pinned one
    pub fn at_pin(&self) -> bool {
        fs::read_to_string(self.stamp_path())
            .is_ok_and(|s| s.trim_end_matches('\n') == Self::stamp_wanted())
    }

    /// The toolchain's own llc, so a stray llc on PATH can't change codegen
    pub fn llc(&self) -> Result<PathBuf> {
        let vv = capture_now(self.rustc()?.arg("-vV"))?;
        let host = vv
            .stdout
            .lines()
            .find_map(|l| l.strip_prefix("host: "))
            .ok_or_else(|| eyre!("rustc +{TOOLCHAIN} -vV names no host"))?
            .to_string();
        let sysroot = capture_now(self.rustc()?.args(["--print", "sysroot"]))?;
        if !sysroot.status.success() {
            bail!(
                "rustc +{TOOLCHAIN} --print sysroot failed: {}",
                sysroot.stderr.trim()
            );
        }

        Ok(PathBuf::from(sysroot.stdout.trim()).join(format!("lib/rustlib/{host}/bin/llc")))
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-+:=,@%".contains(&b))
    {
        return s.to_string();
    }

    format!("'{}'", s.replace('\'', r"'\''"))
}

/// `cargo xtask build env`: prints the environment as shell exports (for `eval`), and with
/// `check` reports on stderr which pieces of the toolchain are missing
pub fn env(root: &Path, check: bool) -> Result<bool> {
    let ox = Oxide::from_env(root)?;
    for (k, v) in ox.vars()? {
        util::say(&format!("export {k}={}", shell_quote(&v.to_string_lossy())));
    }

    util::say("unset RUSTUP_TOOLCHAIN CARGO RUSTC");
    if !check {
        return Ok(true);
    }

    let mut ok = true;
    let mut report = |good: bool, what: String| {
        eprintln!("{} {what}", if good { "ok     " } else { "MISSING" });
        ok &= good;
    };
    report(
        ox.at_pin(),
        format!(
            "cargo-oxide at {OXIDE_REV} ({}); run cargo xtask build install-oxide",
            ox.stamp_path().display()
        ),
    );
    let rustc = capture_now(ox.rustc()?.arg("-V")).is_ok_and(|c| c.status.success());
    report(rustc, format!("toolchain {TOOLCHAIN}"));
    match ox.llc() {
        Ok(llc) => report(
            llc.is_file(),
            format!(
                "llc at {}; rustup component add llvm-tools --toolchain {TOOLCHAIN}",
                llc.display()
            ),
        ),
        Err(e) => report(false, format!("llc: {e}")),
    }

    report(
        ox.cuda_home.join("bin/ptxas").is_file(),
        format!("ptxas in {}/bin", ox.cuda_home.display()),
    );
    report(
        ox.libdevice.is_file(),
        format!("libdevice at {}", ox.libdevice.display()),
    );
    report(
        ox.libclang.is_dir(),
        format!("libclang in {}", ox.libclang.display()),
    );
    Ok(ok)
}

/// `cargo xtask build install-oxide`: installs cargo-oxide at the pin under the project
/// `CARGO_HOME`, unless its stamp says it is there already
pub fn install_oxide(root: &Path) -> Result<()> {
    let ox = Oxide::from_env(root)?;
    fs::create_dir_all(&ox.cargo_home)?;
    // rustup, its toolchains and its cargo proxy stay the user's own
    let rustup_home = env_path("RUSTUP_HOME").unwrap_or(util::home()?.join(".rustup"));
    let user_cargo_home = env_path("CARGO_HOME").unwrap_or(util::home()?.join(".cargo"));
    if !ox.at_pin() {
        let mut add = ox.command("rustup")?;
        add.env("RUSTUP_HOME", &rustup_home).args([
            "component",
            "add",
            "rust-src",
            "rustc-dev",
            "llvm-tools",
            "--toolchain",
            TOOLCHAIN,
        ]);
        util::run_checked(&mut add)?;
        // the proxy by its path, as the command's PATH and CARGO_HOME are the project's
        let mut install = ox.command(user_cargo_home.join("bin/cargo"))?;
        install
            .env("RUSTUP_HOME", &rustup_home)
            .arg(format!("+{TOOLCHAIN}"))
            .args([
                "install",
                "--locked",
                "--force",
                "--git",
                OXIDE_REPO,
                "--rev",
                OXIDE_REV,
                "cargo-oxide",
            ]);
        util::run_checked(&mut install)?;
        fs::write(ox.stamp_path(), format!("{}\n", Oxide::stamp_wanted()))?;
    }

    util::run_checked(Command::new("ls").arg("-la").arg(ox.cargo_home.join("bin")))
}

/// `cargo xtask build oxide-setup`: builds cargo-oxide's codegen backend into the project
/// `CARGO_HOME` (tool setup, no kernels)
pub fn oxide_setup(root: &Path) -> Result<()> {
    let ox = Oxide::from_env(root)?;
    let mut setup = ox.cargo()?;
    setup
        .args(["oxide", "setup"])
        .current_dir(root.join("kernels"));
    let (status, text) = merged_now(&mut setup)?;
    print!("{}", tail_lines(&text, 15));
    if !status.success() {
        bail!("cargo oxide setup failed: {status}");
    }

    let backend = ox.cargo_home.join("cuda-oxide");
    let mut names: Vec<String> = fs::read_dir(&backend)
        .wrap_err_with(|| format!("cargo oxide setup left no {}", backend.display()))?
        .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_>>()?;
    names.sort();
    for n in names.iter().take(10) {
        util::say(n);
    }

    Ok(())
}

/// One PTX build of a kernels crate with cargo-oxide
#[derive(Clone, Debug)]
pub struct PtxJob {
    /// The crate to build (`kernels/`, or a shard written beside it)
    pub crate_dir: PathBuf,
    /// The arch to build for
    pub arch: Arch,
    /// `CARGO_TARGET_DIR`; each concurrent build needs its own
    pub target_dir: PathBuf,
    /// `CARGO_BUILD_BUILD_DIR`, when a config's shared build dir would serialize builds
    pub build_dir: Option<PathBuf>,
    /// Where the PTX goes
    pub ptx: PathBuf,
    /// Where `ptxas -v`'s register and spill report goes
    pub ptxas_stats: PathBuf,
    /// Where the tool versions go, if anywhere
    pub tools: Option<PathBuf>,
    /// Compile the kernels crate's `builtin-models` (the hand-written kernels and model/gen),
    /// which host/'s own runs load; a shard compiles only the models its `src/models.rs` lists
    pub builtin_models: bool,
}

impl PtxJob {
    /// The standard build of `root/kernels`: `kernels/ptx/tla_gpu.<arch>.ptx` with its
    /// `ptxas.<arch>.txt` and `tools.txt`, in `<target>/<arch>`
    pub fn kernels(root: &Path, arch: &Arch, target: &Path) -> Self {
        let out = root.join("kernels/ptx");
        Self {
            crate_dir: root.join("kernels"),
            arch: arch.clone(),
            target_dir: target.join(arch.to_string()),
            build_dir: None,
            ptx: out.join(format!("tla_gpu.{arch}.ptx")),
            ptxas_stats: out.join(format!("ptxas.{arch}.txt")),
            tools: Some(out.join("tools.txt")),
            builtin_models: true,
        }
    }

    /// Builds the PTX, refuses one with a `call`, runs `ptxas -v` on it and records the
    /// tools; returns the report the shell script printed (cargo's tail, ptxas's
    /// statistics, the `.version` line)
    pub fn run(&self, ox: &Oxide) -> Result<String> {
        let mut report = String::new();
        for p in [
            Some(&self.ptx),
            Some(&self.ptxas_stats),
            self.tools.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(dir) = p.parent() {
                fs::create_dir_all(dir)?;
            }
        }

        fs::create_dir_all(&self.target_dir)?;
        if !ox.at_pin() {
            bail!("cargo-oxide not at the pin; run cargo xtask build install-oxide");
        }

        let llc = ox.llc()?;
        if !llc.is_file() {
            bail!(
                "no llc at {}; rustup component add llvm-tools --toolchain {TOOLCHAIN}",
                llc.display()
            );
        }

        let tool = |name: &str| llc.with_file_name(name);
        let with_llvm = |cmd: &mut Command| {
            cmd.env("CUDA_OXIDE_LLC", &llc)
                .env("CUDA_OXIDE_OPT", tool("opt"))
                .env("CUDA_OXIDE_LLVM_LINK", tool("llvm-link"));
            if let Some(b) = &self.build_dir {
                cmd.env("CARGO_BUILD_BUILD_DIR", b);
            }
        };

        // cargo-oxide only writes PTX when the crate itself recompiles; a crate never built
        // in this target dir has nothing to clean, which is fine
        let mut clean = ox.cargo()?;
        clean
            .args(["clean", "-q", "--target-dir"])
            .arg(&self.target_dir)
            .args(["-p", KERNELS_PACKAGE])
            .current_dir(&self.crate_dir);
        with_llvm(&mut clean);
        let _ = capture_now(&mut clean);

        let tmp = self.target_dir.join("xtask-ptx-out");
        if tmp.exists() {
            fs::remove_dir_all(&tmp)?;
        }

        fs::create_dir_all(&tmp)?;
        // a rustc wrapper like sccache in ~/.cargo/config.toml skips the cuda-oxide backend on a
        // cache hit and emits no PTX; empty env vars override the config entry
        let mut build = ox.cargo()?;
        build
            .args(["oxide", "build", "--arch", &self.arch.to_string()])
            .args(
                self.builtin_models
                    .then_some(["--features", KERNELS_BUILTIN_FEATURE])
                    .into_iter()
                    .flatten(),
            )
            .current_dir(&self.crate_dir)
            .env("CARGO_TARGET_DIR", &self.target_dir)
            .env("CUDA_OXIDE_PTX_DIR", &tmp)
            .env("RUSTC_WRAPPER", "")
            .env("CARGO_BUILD_RUSTC_WRAPPER", "")
            .env("RUSTC_WORKSPACE_WRAPPER", "")
            .env("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "");
        with_llvm(&mut build);
        let (status, text) = merged_now(&mut build)?;
        report.push_str(&tail_lines(&text, 30));
        if !status.success() {
            bail!(
                "cargo oxide build of {} failed ({status}):\n{report}",
                self.crate_dir.display()
            );
        }

        let mut ptxs: Vec<PathBuf> = fs::read_dir(&tmp)?
            .map(|e| Ok(e?.path()))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "ptx"))
            .collect();
        ptxs.sort();
        let first = ptxs.first().ok_or_else(|| {
            eyre!(
                "cargo oxide build of {} wrote no PTX:\n{report}",
                self.crate_dir.display()
            )
        })?;
        util::copy(first, &self.ptx)?;
        fs::remove_dir_all(&tmp)?;

        let ptx = fs::read_to_string(&self.ptx)?;
        let calls = ptx_calls(&ptx);
        if !calls.is_empty() {
            bail!(
                "PTX has a call:\n{}",
                calls
                    .iter()
                    .take(10)
                    .map(|(n, l)| format!("{n}:{l}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }

        let (status, stats) = merged_now(
            ox.command("ptxas")?
                .arg(format!("-arch={}", self.arch))
                .args(["-v", "-o", "/dev/null"])
                .arg(&self.ptx),
        )?;
        fs::write(&self.ptxas_stats, &stats)?;
        if !status.success() {
            bail!(
                "ptxas rejected {}:\n{}",
                self.ptx.display(),
                tail_lines(&stats, 20)
            );
        }

        report.push_str(&stats);
        if let Some(tools) = &self.tools {
            let rustc = capture_now(ox.rustc()?.arg("-V"))?.stdout;
            let llc_v = capture_now(Command::new(&llc).arg("--version"))?.stdout;
            let ptxas_v = capture_now(ox.command("ptxas")?.arg("--version"))?.stdout;
            let llc_head: String = llc_v.split_inclusive('\n').take(2).collect();
            fs::write(
                tools,
                format!(
                    "cuda-rust {OXIDE_REV}\n{rustc}{llc_head}{}",
                    tail_lines(&ptxas_v, 1)
                ),
            )?;
        }

        let version = ptx
            .lines()
            .find(|l| l.starts_with(".version"))
            .ok_or_else(|| eyre!("{} has no .version line", self.ptx.display()))?;
        report.push_str(version);
        report.push('\n');
        Ok(report)
    }
}

/// The lines of `ptx` that call a function (1-based line number and text); the kernels
/// must inline everything
pub fn ptx_calls(ptx: &str) -> Vec<(usize, &str)> {
    ptx.lines()
        .enumerate()
        .filter(|(_, l)| l.trim_start().starts_with("call"))
        .map(|(i, l)| (i + 1, l))
        .collect()
}

/// `cargo xtask build ptx`: `kernels/` to PTX for `arch`
pub fn ptx(root: &Path, arch: &Arch) -> Result<()> {
    let ox = Oxide::from_env(root)?;
    let report = PtxJob::kernels(root, arch, &ox.target).run(&ox)?;
    print!("{report}");
    Ok(())
}

/// `cargo xtask build gpu`: the sm_120 PTX, then the GPU host binary. CPU only, so it runs
/// as a homebased task before the GPU job, never inside one, where it would hold the GPU
/// for minutes without using it
pub fn gpu(root: &Path) -> Result<()> {
    ptx(root, &Arch::host_default())?;
    let mut host = util::cargo();
    host.args(["build", "--release", "--features", "gpu"])
        .current_dir(root.join("host"))
        .env(
            "CARGO_TARGET_DIR",
            util::cache_dir()?.join("target-host-gpu"),
        );
    let (status, text) = merged_now(&mut host)?;
    print!("{}", tail_lines(&text, 3));
    if !status.success() {
        bail!("GPU host build failed: {status}");
    }

    Ok(())
}
