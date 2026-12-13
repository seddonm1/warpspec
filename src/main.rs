//! `warpspec`: checks a TLA+ spec with one command. `warpspec check Spec.tla` runs the
//! generator, compiles the generated model against the host driver into a cached runner,
//! runs it on the GPU or the CPU and prints a TLC-style summary or one JSON object
//!
//! Exit codes are TLC's: 0 no error, 10 an assumption that is false or fails to evaluate, 11
//! deadlock, 12 an invariant or a `[]P` property violated, 13 a temporal, initial-state or
//! action (`[][A]_v`) property violated, 76 an error evaluating an invariant, 75 one computing
//! a successor, 150 a spec that is missing or that SANY rejects, 151 a cfg that is missing,
//! does not parse or names what the spec does not define, and 1 for anything else that stopped
//! the check itself (usage, an unsupported construct, a build failure, a full table). A check paused at a checkpoint
//! (`--checkpoint`, then Ctrl-C or SIGTERM) exits 3 and resumes with `--recover`
//!
//! `warpspec tlc` takes TLC's own command line (`-config`, `-workers`, `-tool`, ...) and prints
//! TLC's messages; see `tlc.rs`. `warpspec sany` parses and checks specs as SANY does, in
//! process with no Java (`sany.rs`), and `warpspec java` takes a `java` command line that runs
//! `tlc2.TLC`, `tla2sany.SANY` or `pcal.trans` and runs `warpspec tlc`, `warpspec sany` or
//! `warpspec pcal` (`java.rs`)
//!
//! On macOS the GPU is Metal: the generator also lowers the model to MSL, which the CLI
//! compiles and searches in-process, so a GPU check needs no rustc (`metal` feature, on by
//! default)

mod alias;
mod backend;
mod cache;
mod cache_cmd;
mod capability;
mod check;
mod conform;
mod cpu_backend;
mod cuda;
mod cuda_live;
mod doctor;
mod download;
mod eligibility;
mod explain;
mod generator;
mod gpu_build;
mod gpu_report;
mod gpu_sim;
mod gpu_trace;
mod interp;
mod java;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
mod nvrtc_advice;
mod nvrtc_install;
mod outcome;
mod pause;
mod pcal;
mod postcondition;
mod proc;
mod progress;
mod report;
mod runner;
mod runtime;
mod sany;
mod sany_xml;
mod sim_file;
mod symmetry_liveness;
mod tlc;
mod trace_dump;
mod widen;
mod zero_rustc;

mod upgrade;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgGroup, Args, Parser, Subcommand};

use crate::backend::BackendChoice;
use crate::check::CheckOptions;
use crate::cpu_backend::CpuBackendChoice;
use crate::outcome::{Stop, StopKind};
use crate::symmetry_liveness::SymmetryRequest;

#[derive(Parser)]
#[command(
    name = "warpspec",
    version,
    about = "Explicit-state TLA+ model checker for GPUs and CPUs"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Model-check a TLA+ spec
    Check(Box<CheckArgs>),
    /// Model-check with TLC's command line and exit codes
    #[command(disable_help_flag = true)]
    Tlc(PassedArgs),
    /// Check a JSON Lines or JSON array state log against a spec
    ///
    /// Exits 0 if the log conforms, 20 if the first observation matches no initial state, 21 if a
    /// later observation matches no reachable state, and 22 on an invariant or property violation.
    Conform(Box<ConformArgs>),
    /// Parse and check TLA+ modules without Java
    #[command(disable_help_flag = true)]
    Sany(PassedArgs),
    /// Run java command lines for tlc2.TLC, tla2sany.SANY, or pcal.trans
    #[command(disable_help_flag = true)]
    Java(PassedArgs),
    /// Generate the Rust model for a spec and cfg
    Gen(GenArgs),
    /// Translate a PlusCal algorithm to TLA+
    ///
    /// Rewrites the translation between `\* BEGIN TRANSLATION` and `\* END TRANSLATION`, saves
    /// File.old, and writes File.cfg. Accepts pcal.trans single-dash options such as -wf and -nocfg.
    Pcal(Box<pcal::PcalArgs>),
    /// Inspect, clean, or prune the cache
    #[command(subcommand)]
    Cache(CacheCmd),
    /// Check system GPU, CPU, and cache setup
    ///
    /// Exits 0 when CPU model checking can run, and 1 when embedded runtime sources are missing or
    /// the cache is not writable.
    Doctor(DoctorArgs),
    /// Update warpspec to the latest release
    ///
    /// Downloads the GitHub release archive and verifies its SHA-256 before replacing the binary.
    /// Installs managed by Homebrew, cargo, or npm print the manager's update command instead.
    Upgrade(upgrade::UpgradeArgs),
    /// Runs the CPU drivers in this process over a model compiled without rustc; `check`
    /// starts it, with the command line a rustc-built runner takes
    #[command(name = "__runner", hide = true)]
    Runner(RunnerArgs),
    /// Runs the built-in model generator as a subprocess (used for cancellable speculative
    /// generation beside a GPU probe and by `cargo xtask gen models`)
    #[command(
        name = "__gen",
        hide = true,
        disable_help_flag = true,
        disable_version_flag = true
    )]
    InternalGen(PassedArgs),
}

/// A command line passed on whole to a command that parses it itself, as the tool it stands
/// in for does: TLC's for `tlc`, SANY's for `sany`, java's for `java`
#[derive(Args)]
struct PassedArgs {
    /// Arguments passed through to the tool
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    args: Vec<OsString>,
}

#[derive(Subcommand)]
enum CacheCmd {
    /// Show cache path, size by area, and entry counts
    Status(CacheStatusArgs),
    /// Remove cached entries
    ///
    /// Removes all warpspec cache areas except downloaded NVRTC unless area flags or --all are
    /// passed. Refuses to run while another warpspec process is using the cache.
    Clean(CacheCleanArgs),
    /// Trim managed cache entries by age or size
    ///
    /// Removes stale versions first, then least recently used entries until the cache fits
    /// --max-age, --max-bytes, or $WARPSPEC_CACHE_MAX [default: 128 MiB]. Leaves NVRTC, active
    /// runtime files, and pre-v0.3 legacy entries alone; checks remove legacy entries unchanged
    /// for 7 days, and `warpspec cache clean --legacy` removes them now. Refuses to run while
    /// another warpspec process is using the cache.
    #[command(group(ArgGroup::new("limit").args(["max_age", "max_bytes"])))]
    Prune(CachePruneArgs),
}

#[derive(Args)]
struct CacheDirArgs {
    /// Cache directory to operate on [default: $WARPSPEC_CACHE_DIR or OS cache dir]
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Output JSON instead of text
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct CacheStatusArgs {
    #[command(flatten)]
    common: CacheDirArgs,
}

#[derive(Args)]
struct CacheCleanArgs {
    #[command(flatten)]
    common: CacheDirArgs,
    /// Remove generated models and runners
    #[arg(long)]
    models: bool,
    /// Remove Cranelift-compiled model code
    #[arg(long)]
    code: bool,
    /// Remove Cargo build directories
    #[arg(long)]
    target: bool,
    /// Remove downloaded NVRTC
    #[arg(long)]
    nvrtc: bool,
    /// Remove only legacy entries written by releases before v0.3, without waiting 7 days
    #[arg(long, conflicts_with = "nvrtc")]
    legacy: bool,
    /// Remove every cache area, including NVRTC
    #[arg(long, conflicts_with_all = ["models", "code", "target", "nvrtc", "legacy"])]
    all: bool,
}

#[derive(Args)]
struct CachePruneArgs {
    #[command(flatten)]
    common: CacheDirArgs,
    /// Remove managed entries unused for more than DAYS days
    #[arg(long, value_name = "DAYS", allow_hyphen_values = true, value_parser = cache_cmd::parse_days)]
    max_age: Option<cache_cmd::MaxAge>,
    /// Shrink managed cache to at most BYTES, e.g. 128M or 2G [default: $WARPSPEC_CACHE_MAX or 128M]
    #[arg(long, value_name = "BYTES", allow_hyphen_values = true, value_parser = cache_cmd::parse_bytes)]
    max_bytes: Option<u64>,
    /// Show what would be removed without deleting files
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct DoctorArgs {
    /// Output JSON instead of text
    #[arg(long)]
    json: bool,
    /// Cache directory to check [default: $WARPSPEC_CACHE_DIR or OS cache dir]
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
}

#[derive(Args)]
struct RunnerArgs {
    /// The generated model to run, compiled with Cranelift
    #[arg(long, value_name = "MODEL_RS", requires = "description")]
    model: Option<PathBuf>,
    /// The generator's description of the model's CPU lowering (its metadata and state
    /// layout), for the Cranelift JIT
    #[arg(long, value_name = "JSON", requires = "model")]
    description: Option<PathBuf>,
    /// The warpspec cache whose code cache holds the model compiled, or files it once compiled
    #[arg(long, value_name = "DIR", requires = "model")]
    code_cache: Option<PathBuf>,
    /// The runner's command line
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    args: Vec<OsString>,
}

impl RunnerArgs {
    /// The model to install before the drivers run, which clap's requirements make whole
    fn installed(&self) -> Option<runner::ZeroModel> {
        Some(runner::ZeroModel {
            model: self.model.clone()?,
            description: self.description.clone()?,
        })
    }
}

#[derive(Args)]
struct GeneratorFlags {
    /// Extra directory to search for EXTENDS and INSTANCE modules; repeatable
    #[arg(long = "lib", value_name = "DIR")]
    libs: Vec<PathBuf>,
    /// Bit width for unbounded integers, 1 to 32
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=32))]
    int_bits: Option<u32>,
    /// Use TLC's 32-bit integer semantics and overflow exit codes
    ///
    /// Matches TLC's signed 32-bit integer bounds, arithmetic overflow errors, and exit codes.
    /// Always enabled by `warpspec tlc`.
    #[arg(long, conflicts_with = "int_bits")]
    tlc_ints: bool,
    /// 64-bit words reserved per unbounded sequence, 1 to 16
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=16))]
    seq_words: Option<u32>,
    /// Reserve one extra element in sequences capped by a CONSTRAINT
    ///
    /// Lets invariants and guards inspect the extra element on a pruned successor before the
    /// CONSTRAINT drops it. Enabled automatically by `check` when needed.
    #[arg(long)]
    seq_cap_room: bool,
    /// Member capacity for unbounded sparse sets, 1 to 64 (default 16)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=64))]
    set_cap: Option<u32>,
    /// Skip liveness, action, and initial-state PROPERTY checks
    #[arg(long)]
    skip_liveness: bool,
    /// Maximum generated Rust size in MB (default retries past 16, refuses past 64; 0 for no limit)
    ///
    /// Past the limit, the generator holds the widest set variable as interned handles and
    /// generates the model again, and refuses a model still past it. The limit keeps rustc's
    /// build time down; the default CPU backend's JIT compiles the model without rustc.
    #[arg(long, value_name = "MB")]
    max_code_mb: Option<u64>,
    /// Maximum temporaries the generator stages (default 4000000). Above the default this
    /// also sets the branch-copy budget (normally 2500000) and proportionally raises the inline domain
    /// limit for PROPERTY atoms (normally 256). 0 removes all three limits
    #[arg(long, value_name = "N")]
    max_temps: Option<u64>,
}

impl GeneratorFlags {
    /// How the generator encodes an integer with an open side, which clap's conflict keeps
    /// to one of the two flags
    fn ints(&self) -> generator::Ints {
        match (self.tlc_ints, self.int_bits) {
            (true, _) => generator::Ints::Tlc,
            (false, Some(n)) => generator::Ints::Bits(n),
            (false, None) => generator::Ints::Default,
        }
    }
}

#[derive(Args)]
#[command(
    group(ArgGroup::new("checkpointing").args(["checkpoint", "recover"]).multiple(true)),
    group(ArgGroup::new("random_walk").args(["simulate", "generate"]))
)]
struct CheckArgs {
    /// Root TLA+ module
    spec: PathBuf,
    /// TLC config file [default: SPEC.cfg]
    cfg: Option<PathBuf>,
    /// Force CPU execution even when a GPU is available
    #[arg(long, conflicts_with = "gpu")]
    cpu: bool,
    /// CPU execution backend [default: $WARPSPEC_CPU_BACKEND or auto]
    #[arg(long, value_name = "BACKEND", value_enum, conflicts_with = "gpu")]
    cpu_backend: Option<CpuBackendChoice>,
    /// Require GPU execution on Metal or CUDA
    #[arg(long)]
    gpu: bool,
    /// Download NVIDIA NVRTC into the cache without prompting if needed
    #[arg(long, conflicts_with = "cpu")]
    install_nvrtc: bool,
    /// CPU worker threads, or `auto` for one per core
    #[arg(long, value_name = "N|auto", default_value = "auto", value_parser = check::parse_threads)]
    threads: check::Threads,
    /// Fixed fingerprint-table capacity in 8-byte slots, e.g. 2^24
    ///
    /// Stops with `table full` once filled. Without it, the table grows automatically and spills
    /// to disk past half of available RAM on CPU.
    #[arg(long, value_name = "N", value_parser = check::parse_slots)]
    slots: Option<u64>,
    /// Use a compact visited table of BUCKETS 64-byte buckets, ~6 bytes per state
    #[arg(long, value_name = "BUCKETS", value_parser = check::parse_count)]
    compact: Option<u64>,
    /// Key the visited set on 128-bit fingerprints instead of 64-bit ones
    ///
    /// Two states share a 64-bit fingerprint with odds of about n^2 / 2^65 across n distinct
    /// states, so a run of billions of states may merge two of them without knowing; at 128
    /// bits that is negligible. Each table slot takes 16 bytes instead of 8. Runs on the CPU
    /// with the plain fingerprint table: not with --gpu, --compact (and its --spill tier),
    /// --simulate or --generate. A cold check the interpreter settles compares whole states,
    /// which no collision can merge
    #[arg(long, conflicts_with_all = ["gpu", "compact", "random_walk"])]
    fp128: bool,
    /// Keep the fingerprint table for a model whose state packs into one word of at most 28
    /// used bits, which otherwise searches with a bitmap of one bit per possible state
    ///
    /// The bitmap holds the same states as the table, so it changes no verdict, count or
    /// trace; this flag is for comparing the two. A fixed table (`--slots`) is never a bitmap.
    #[arg(long)]
    no_dense_bitmap: bool,
    /// Fixed GPU frontier capacity in states, e.g. 2^24
    #[arg(long, value_name = "N", value_parser = check::parse_count, conflicts_with = "cpu")]
    frontier: Option<u64>,
    /// CUDA device index [default: 0]
    #[arg(long, value_name = "N", value_parser = check::parse_gpu_device, conflicts_with = "cpu")]
    gpu_device: Option<usize>,
    /// Directory for spilling visited sets or liveness graphs to disk
    #[arg(long, value_name = "DIR")]
    spill: Option<PathBuf>,
    /// Host RAM limit before spilling to disk, e.g. 512M or 64G
    #[arg(long, value_name = "BYTES", requires = "spill", value_parser = check::parse_bytes)]
    spill_ram: Option<u64>,
    /// CPU safety BFS without --slots or --compact: host memory the fingerprint table and the
    /// frontier may take before the run moves to the compact set and spills to files, such as
    /// 64G; the spill tier then keeps its runs and frontier in what is left of it beside its
    /// own tables (liveness passes size their graph separately) [default: half the memory
    /// available when the run starts]
    #[arg(
        long,
        value_name = "BYTES",
        value_parser = check::parse_bytes,
        conflicts_with_all = ["gpu", "gpu_report", "slots", "compact", "dfid", "simulate", "generate", "dump_dot", "dump_states", "coverage"]
    )]
    auto_ram: Option<u64>,
    /// Save CPU BFS checkpoints to DIR; resume with --recover DIR
    ///
    /// Saves at level boundaries every --checkpoint-interval seconds and on Ctrl-C or SIGTERM,
    /// exiting 3. Checks safety only, so it takes neither --continue nor --dfid.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["gpu", "continue_search", "dfid"])]
    checkpoint: Option<PathBuf>,
    /// Minimum seconds between checkpoints; 0 saves every level [default: 300]
    #[arg(long, value_name = "SECS", requires = "checkpointing")]
    checkpoint_interval: Option<u64>,
    /// Resume a checkpoint saved in DIR
    #[arg(long, value_name = "DIR", conflicts_with_all = ["gpu", "continue_search", "dfid"])]
    recover: Option<PathBuf>,
    #[command(flatten)]
    generator: GeneratorFlags,
    /// Check temporal PROPERTIES on the symmetry-reduced graph like TLC
    ///
    /// Faster under large SYMMETRY groups, but unsound: it can miss violations or report
    /// spurious counterexamples. Tableau properties still run on the full graph.
    #[arg(long, conflicts_with = "skip_liveness")]
    unsafe_symmetry_liveness: bool,
    /// Depth-first iterative deepening up to MAX_DEPTH states
    #[arg(
        long,
        value_name = "MAX_DEPTH",
        value_parser = check::parse_depth,
        conflicts_with_all = ["gpu", "compact", "spill", "spill_ram", "frontier", "slots", "trace_limit", "continue_search"]
    )]
    dfid: Option<std::num::NonZeroU32>,
    /// Explore random behaviors instead of exhaustive BFS
    #[arg(
        long,
        conflicts_with_all = ["slots", "compact", "frontier", "spill", "trace_limit", "continue_search", "dfid", "checkpoint", "recover"]
    )]
    simulate: bool,
    /// Explore random behaviors by probabilistically generating one successor per step (TLC -generate)
    #[arg(
        long,
        conflicts_with_all = ["gpu", "slots", "compact", "frontier", "spill", "trace_limit", "continue_search", "dfid", "checkpoint", "recover", "dump_dot", "dump_states", "coverage"]
    )]
    generate: bool,
    /// Number of random behaviors to walk with --simulate or --generate [default: 10000]
    #[arg(long, alias = "traces", value_name = "N", value_parser = check::parse_traces, requires = "random_walk")]
    num_traces: Option<u64>,
    /// Maximum steps per behavior with --simulate or --generate, or -1 for unbounded [default: 100]
    #[arg(long, value_name = "N", allow_hyphen_values = true, value_parser = check::parse_sim_depth, requires = "random_walk")]
    depth: Option<u64>,
    /// Random seed for --simulate or --generate
    #[arg(long, value_name = "N", requires = "random_walk")]
    seed: Option<u64>,
    /// Aril mixed into the simulation RNG seed for --simulate or --generate [default: 0]
    #[arg(
        long,
        value_name = "N",
        allow_hyphen_values = true,
        requires = "random_walk"
    )]
    aril: Option<i64>,
    /// Replay a single behavior index N from a --simulate/--generate --seed run
    #[arg(long, value_name = "N", requires_all = ["random_walk", "seed"], conflicts_with = "gpu")]
    replay: Option<u64>,
    /// Disable deadlock checking even if CHECK_DEADLOCK is true in the cfg
    #[arg(long)]
    no_deadlock: bool,
    /// Stop on encoding overflow instead of widening --int-bits or --seq-words
    #[arg(long)]
    no_auto_widen: bool,
    /// Skip counterexample trace reconstruction
    #[arg(long)]
    no_trace: bool,
    /// Maximum states kept during trace reconstruction, e.g. 2^20
    #[arg(long, value_name = "N", value_parser = check::parse_count)]
    trace_limit: Option<u64>,
    /// Keep checking past violations and report all shortest traces
    #[arg(long = "continue")]
    continue_search: bool,
    /// Write the explored state graph to PATH in Graphviz DOT format
    #[arg(long, value_name = "PATH", conflicts_with_all = ["gpu", "compact", "continue_search", "dfid", "simulate", "checkpoint", "recover", "slots"])]
    dump_dot: Option<PathBuf>,
    /// Write all distinct states to PATH in TLC dump format
    #[arg(long, value_name = "PATH", conflicts_with_all = ["dump_dot", "gpu", "compact", "continue_search", "dfid", "simulate", "checkpoint", "recover", "slots"])]
    dump_states: Option<PathBuf>,
    /// Report generated and distinct state counts per action
    #[arg(long, conflicts_with_all = ["gpu", "compact", "continue_search", "dfid", "simulate", "checkpoint", "recover", "slots"])]
    coverage: bool,
    /// Show only changed variables after the first state in traces
    #[arg(long)]
    diff_trace: bool,
    /// Write the counterexample trace to PATH as JSON
    #[arg(long, value_name = "PATH", conflicts_with_all = ["continue_search", "dfid"])]
    dump_trace_json: Option<PathBuf>,
    /// Write the counterexample trace to PATH as a TLA+ module
    #[arg(long, value_name = "PATH", value_parser = trace_dump::module_path, conflicts_with_all = ["continue_search", "dfid"])]
    dump_trace_tla: Option<PathBuf>,
    /// Output JSON instead of text; implies --quiet
    #[arg(long)]
    json: bool,
    /// Suppress notes and live progress on stderr
    #[arg(long, short = 'q')]
    quiet: bool,
    /// Cache directory [default: $WARPSPEC_CACHE_DIR or OS cache dir]
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Managed cache size cap, e.g. 128M, 2G, 0, or unlimited [default: $WARPSPEC_CACHE_MAX or 128M]
    #[arg(long, value_name = "BYTES|unlimited", allow_hyphen_values = true, value_parser = cache::parse_limit)]
    cache_max: Option<cache::CacheLimit>,
    /// Build in a scratch directory without reading or writing the cache
    #[arg(long)]
    no_cache: bool,
    /// Generate and compile the model into the cache without running it
    #[arg(long, conflicts_with = "no_cache")]
    build_only: bool,
    /// Report whether this build's GPU backend can check the spec, and why not, without checking it
    ///
    /// Lists every blocker with its place in the spec and how to make the spec GPU-eligible, and
    /// whether this machine has a usable GPU. Exits 0 once the report is made, whatever it says.
    /// The spec's prints, writes and processes are never performed.
    #[arg(
        long,
        conflicts_with_all = [
            "cpu", "cpu_backend", "gpu", "install_nvrtc", "build_only", "dfid", "generate",
            "replay", "checkpoint", "recover", "dump_dot", "dump_states", "coverage",
            "dump_trace_json", "dump_trace_tla", "diff_trace", "no_trace", "trace_limit",
        ]
    )]
    gpu_report: bool,
}

#[derive(Args)]
struct ConformArgs {
    /// Root TLA+ module
    spec: PathBuf,
    /// TLC config file
    cfg: PathBuf,
    /// JSON Lines or JSON array log of observed states and optional action names
    log: PathBuf,
    /// Maximum unobserved Next steps allowed before each logged state
    #[arg(long, value_name = "N", default_value_t = 0)]
    hidden: u32,
    /// Disallow stuttering steps between consecutive log lines
    #[arg(long)]
    no_stutter: bool,
    /// Skip invariant and property checks along the log
    #[arg(long)]
    no_invariants: bool,
    /// Maximum spec states matched per line or hidden step
    #[arg(long, value_name = "N", default_value = "2^20", value_parser = check::parse_count)]
    max_frontier: u64,
    /// Number of matched and nearest states shown on a mismatch
    #[arg(long, value_name = "N", default_value_t = 3)]
    nearest: usize,
    /// Print a full-state spec behavior matching the log when it conforms
    #[arg(long)]
    behavior: bool,
    /// CPU backend that compiles the model; `interp` means `auto` here [default: $WARPSPEC_CPU_BACKEND or auto]
    #[arg(long, value_name = "BACKEND", value_enum)]
    cpu_backend: Option<CpuBackendChoice>,
    #[command(flatten)]
    generator: GeneratorFlags,
    /// Output JSON instead of text
    #[arg(long)]
    json: bool,
    /// Cache directory [default: $WARPSPEC_CACHE_DIR or OS cache dir]
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Managed cache size cap, e.g. 128M, 2G, 0, or unlimited [default: $WARPSPEC_CACHE_MAX or 128M]
    #[arg(long, value_name = "BYTES|unlimited", allow_hyphen_values = true, value_parser = cache::parse_limit)]
    cache_max: Option<cache::CacheLimit>,
    /// Build in a scratch directory without reading or writing the cache
    #[arg(long)]
    no_cache: bool,
}

#[derive(Args)]
struct GenArgs {
    /// Root TLA+ module
    spec: PathBuf,
    /// TLC config file
    cfg: PathBuf,
    /// File to write the generated Rust model to (one `.rs` source file)
    out: PathBuf,
    #[command(flatten)]
    generator: GeneratorFlags,
    /// Cache directory [default: $WARPSPEC_CACHE_DIR or OS cache dir]
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
}

fn main() -> ExitCode {
    // SAFETY: no other thread has started yet
    unsafe { zero_rustc::inproc::take_runner_env() };
    interp::one_heap_under_an_address_limit();
    warpspec_gen::set_process_runner(proc::output);
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    if raw_args.get(1).is_some_and(|a| a == "__gen") {
        let _ = color_eyre::install();
        proc::install_signal_handlers();
        return warpspec_gen::run_cli(
            std::iter::once(OsString::from("warpspec-gen")).chain(raw_args.into_iter().skip(2)),
        );
    }
    let args = pcal::rewrite_java_options(raw_args);
    let is_pcal = pcal::is_pcal_command(&args);
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(e) => {
            // clap's own exit code for a usage error is 2, which TLC reserves for nothing; the
            // CLI's errors are 1
            let _ = e.print();
            if !e.use_stderr() {
                return ExitCode::SUCCESS;
            }
            // a script that asked for JSON gets its one object even when the flags are wrong
            if flag_given("--json") && is_pcal {
                println!("{}", pcal::usage_error_json(&usage_message(&e)));
            } else if flag_given("--json")
                && std::env::args_os().nth(1).is_some_and(|a| a == "conform")
            {
                let report = conform::Report {
                    draft: report::Draft::new(None),
                    log: PathBuf::new(),
                    outcome: conform::Outcome::Stopped(Stop::new(
                        StopKind::Usage,
                        usage_message(&e),
                    )),
                };
                println!("{}", report.to_json());
            } else if flag_given("--json") {
                let mut draft = report::Draft::new(None);
                if flag_given("--simulate") || flag_given("--generate") {
                    draft.mode = report::Mode::Simulate;
                } else if flag_given("--dfid") {
                    draft.mode = report::Mode::Dfid;
                }
                let report = report::Report {
                    draft,
                    verdict: Stop::new(StopKind::Usage, usage_message(&e)).into(),
                };
                println!("{}", report.to_json());
            }
            return ExitCode::from(1);
        }
    };
    // `__runner` is the runner a check starts, so a signal reaches it as it reaches a
    // runner rustc built: a checkpointing search pauses on SIGINT and SIGTERM
    if !matches!(cli.cmd, Cmd::Runner(_)) {
        proc::install_signal_handlers();
    }

    match cli.cmd {
        Cmd::Check(args) => {
            let json = args.json;
            // the report checks nothing, so no CPU backend is chosen for it
            if args.gpu_report {
                return gpu_report::main(check_options(*args, CpuBackendChoice::Auto), json);
            }
            let env = std::env::var(cpu_backend::ENV).ok();
            let report = match CpuBackendChoice::resolve(args.cpu_backend, env.as_deref()) {
                Ok(choice) => {
                    let generate = args.generate;
                    let opts = check_options(*args, choice);
                    // the live line goes before the report prints
                    let _live = opts.progress.then(|| {
                        let (render, cadence) = progress::Human::for_stderr();
                        progress::Reporter::start(render, cadence)
                    });
                    if generate {
                        check::run_generate(opts)
                    } else {
                        check::run(opts)
                    }
                }
                Err(e) => report::Report {
                    draft: report::Draft::new(Some(&args.spec)),
                    verdict: Stop::new(StopKind::Usage, e).into(),
                },
            };
            finish(&report, json)
        }
        Cmd::Conform(args) => run_conform(*args),
        Cmd::Runner(args) => {
            let cache = args.code_cache.clone();
            zero_rustc::runner_main(args.installed(), cache, args.args)
        }
        Cmd::InternalGen(_) => {
            unreachable!("__gen is dispatched before top-level CLI parsing")
        }
        Cmd::Tlc(args) => tlc::main(
            &args.args,
            &java::ModulePath::default(),
            &generator::JvmProperties::default(),
        ),
        // clap drops a `--`, which SANY's command line and java's pass on, so these two read
        // their arguments as given
        Cmd::Sany(_) => sany::main(&passed_args(), sany::Search::Warpspec),
        Cmd::Java(_) => java::main(&passed_args()),
        Cmd::Gen(args) => {
            let flags = generator::GenFlags {
                ints: args.generator.ints(),
                seq_words: args.generator.seq_words,
                seq_cap_room: args.generator.seq_cap_room,
                set_cap: args.generator.set_cap,
                libs: args.generator.libs,
                lib_first: Vec::new(),
                skip_liveness: args.generator.skip_liveness,
                max_code_mb: args.generator.max_code_mb,
                max_temps: args.generator.max_temps,
                init: generator::InitStates::Distinct,
                after_assigned: warpspec_interp::AfterAssigned::Test,
                max_set_size: None,
                // `-D` properties come only from a `java` command line (`warpspec java`)
                jvm_properties: generator::JvmProperties::default(),
                postconditions: Vec::new(),
                generate_spec_te: !warpspec_interp::is_te_spec_file(&args.spec),
                ..Default::default()
            };
            match check::gen_only(
                &args.spec,
                &args.cfg,
                &args.out,
                &flags,
                args.cache_dir.as_deref(),
            ) {
                Ok(()) => ExitCode::SUCCESS,
                Err(verdict) => {
                    eprintln!("warpspec: {}", report::describe(&verdict));
                    // a generator's error, before any check could run
                    ExitCode::from(verdict.exit_code(report::Mode::Exhaustive))
                }
            }
        }
        Cmd::Pcal(args) => pcal::run(&args),
        Cmd::Cache(cmd) => cache_command(cmd),
        Cmd::Upgrade(args) => upgrade::run(&args),
        Cmd::Doctor(args) => {
            let report = doctor::run(args.cache_dir.as_deref());
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string(&report).expect("a doctor report")
                );
            } else {
                doctor::print(&report);
            }
            if report.ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
    }
}

/// `warpspec cache status|clean|prune`: exits 1 when the cache cannot be read, is in use, or
/// an entry cannot be removed
fn cache_command(cmd: CacheCmd) -> ExitCode {
    let common = match &cmd {
        CacheCmd::Status(a) => &a.common,
        CacheCmd::Clean(a) => &a.common,
        CacheCmd::Prune(a) => &a.common,
    };
    let json = common.json;
    let fail = |msg: String| {
        if json {
            println!("{}", serde_json::json!({ "error": msg }));
        } else {
            eprintln!("warpspec: {msg}");
        }
        ExitCode::from(1)
    };
    let root = match cache::Cache::resolve(common.cache_dir.as_deref())
        .map_err(|e| format!("{e:#}"))
        .and_then(cache_cmd::Root::open)
    {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    let unreadable = |e: std::io::Error| fail(format!("read {}: {e}", root.path().display()));
    let emit = |value: serde_json::Value, failed: bool| {
        if json {
            println!("{value}");
        }
        if failed {
            ExitCode::from(1)
        } else {
            ExitCode::SUCCESS
        }
    };
    match cmd {
        CacheCmd::Status(_) => match cache_cmd::status(&root) {
            Ok(s) => {
                if !json {
                    cache_cmd::print_status(&s);
                }
                emit(serde_json::to_value(&s).expect("a cache status"), false)
            }
            Err(e) => unreadable(e),
        },
        CacheCmd::Clean(a) => {
            let selection = cache_cmd::CleanSelection {
                models: a.models,
                code: a.code,
                target: a.target,
                nvrtc: a.nvrtc,
                legacy: a.legacy,
                all: a.all,
            };
            let c = match cache_cmd::clean(&root, &selection.plan()) {
                Ok(c) => c,
                Err(e) => return unreadable(e),
            };
            if !json {
                cache_cmd::print_clean(&c);
            }
            emit(
                serde_json::to_value(&c).expect("a cache clean"),
                !c.complete(),
            )
        }
        CacheCmd::Prune(a) => {
            let limit = match (a.max_age, a.max_bytes) {
                (Some(age), _) => cache_cmd::Limit::MaxAge(age),
                (None, Some(bytes)) => cache_cmd::Limit::MaxBytes(bytes),
                (None, None) => match cache::CachePolicy::resolve_total(None) {
                    Ok(cache::CacheLimit::Bytes(bytes)) => cache_cmd::Limit::MaxBytes(bytes),
                    Ok(cache::CacheLimit::Unlimited) => {
                        return fail(format!(
                            "{} is unlimited; pass --max-bytes or --max-age to prune",
                            cache::ENV_MAX
                        ));
                    }
                    Err(e) => return fail(e),
                },
            };
            match cache_cmd::prune(&root, limit, a.dry_run, std::time::SystemTime::now()) {
                Ok(p) => {
                    if !json {
                        cache_cmd::print_prune(&p);
                    }
                    emit(
                        serde_json::to_value(&p).expect("a cache prune"),
                        !p.complete(),
                    )
                }
                Err(e) => unreadable(e),
            }
        }
    }
}

/// The options `warpspec check` runs with, from its arguments
fn check_options(args: CheckArgs, cpu_backend: CpuBackendChoice) -> CheckOptions {
    // the runner may run elsewhere than here, and the report names the file it wrote
    let absolute = |p: PathBuf| std::path::absolute(&p).unwrap_or(p);
    let dump = match (args.dump_dot, args.dump_states) {
        (Some(p), _) => Some(runner::StateDump {
            path: absolute(p),
            format: runner::DumpFormat::Dot {
                labels: true,
                colorize: false,
            },
        }),
        (None, Some(p)) => Some(runner::StateDump {
            path: absolute(p),
            format: runner::DumpFormat::States,
        }),
        (None, None) => None,
    };
    let diagnostics = runner::Diagnostics {
        dump,
        coverage: args.coverage,
        possible_log: None,
        dump_stage: None,
    };
    let mut trace_output = trace_dump::TraceOutput::default();
    trace_output.diff = args.diff_trace;
    for (format, path) in [
        (trace_dump::TraceFormat::Json, args.dump_trace_json),
        (trace_dump::TraceFormat::Tla, args.dump_trace_tla),
    ] {
        if let Some(path) = path {
            trace_output.add(format, path, trace_dump::ModuleName::Stem, 0);
        }
    }
    CheckOptions {
        spec: args.spec,
        cfg: args.cfg,
        // the depth-first search, and the labeled search --dump-dot and --coverage need, run
        // on the CPU only
        backend: BackendChoice::from_flags(
            args.cpu
                || args.dfid.is_some()
                || args.replay.is_some()
                || args.generate
                || diagnostics.any(),
            args.gpu,
        ),
        cpu_backend,
        simulate: (args.simulate || args.generate).then(|| {
            let depth = args.depth.unwrap_or(runner::Simulate::DEFAULT_DEPTH);
            let unbounded_depth = args.depth == Some(runner::Simulate::UNBOUNDED_DEPTH);
            runner::Simulate::total(
                args.num_traces.unwrap_or(runner::Simulate::DEFAULT_TRACES),
                generator::TlcWorkers::of(args.threads),
                depth,
                unbounded_depth,
                runner::SimSeed::Own(args.seed.unwrap_or_else(check::random_seed)),
                args.aril.unwrap_or(0),
            )
        }),
        replay: args.replay,
        seed: args.seed,
        threads: args.threads,
        view_order: check::ViewOrder::of(args.threads),
        slots: args.slots,
        compact: args.compact,
        fp128: args.fp128,
        no_dense_bitmap: args.no_dense_bitmap,
        frontier: args.frontier,
        gpu_device: args.gpu_device,
        spill: args.spill.map(|dir| runner::Spill {
            dir,
            ram: args.spill_ram,
        }),
        auto_ram: args.auto_ram,
        checkpoint: (args.checkpoint.is_some() || args.recover.is_some()).then_some(
            runner::Checkpoint {
                dir: args.checkpoint,
                interval: args.checkpoint_interval,
                recover: args.recover,
            },
        ),
        generator: generator::GenFlags {
            ints: args.generator.ints(),
            seq_words: args.generator.seq_words,
            seq_cap_room: args.generator.seq_cap_room,
            set_cap: args.generator.set_cap,
            libs: args.generator.libs,
            lib_first: Vec::new(),
            skip_liveness: args.generator.skip_liveness,
            max_code_mb: args.generator.max_code_mb,
            max_temps: args.generator.max_temps,
            init: generator::InitStates::Distinct,
            after_assigned: warpspec_interp::AfterAssigned::Test,
            max_set_size: None,
            // `-D` properties come only from a `java` command line (`warpspec java`)
            jvm_properties: generator::JvmProperties::default(),
            postconditions: Vec::new(),
            // `TLCGet("config").worker` is the threads the check asks for
            workers: generator::TlcWorkers::of(args.threads),
            ..Default::default()
        },
        dfid: args.dfid,
        no_deadlock: args.no_deadlock,
        auto_widen: !args.no_auto_widen,
        no_trace: args.no_trace,
        trace_limit: args.trace_limit,
        max_set_size: None,
        continue_search: args.continue_search,
        cache_dir: args.cache_dir,
        cache_max: args.cache_max,
        no_cache: args.no_cache,
        build_only: args.build_only,
        install_nvrtc: args.install_nvrtc,
        progress: !args.json && !args.quiet,
        diagnostics,
        trace_output,
        symmetry_liveness: Some(SymmetryRequest::check(args.unsafe_symmetry_liveness)),
        lncheck_off: false,
    }
}

/// Prints a finished check and gives its exit code
fn run_conform(args: ConformArgs) -> ExitCode {
    let json = args.json;
    let generate_spec_te = !warpspec_interp::is_te_spec_file(&args.spec);
    let env = std::env::var(cpu_backend::ENV).ok();
    let report = match CpuBackendChoice::resolve(args.cpu_backend, env.as_deref()) {
        Ok(cpu_backend) => conform::run(conform::ConformOptions {
            spec: args.spec,
            cfg: args.cfg,
            log: args.log,
            hidden: args.hidden,
            stutter: !args.no_stutter,
            invariants: !args.no_invariants,
            max_frontier: args.max_frontier,
            nearest: args.nearest,
            behavior: args.behavior,
            cpu_backend,
            generator: generator::GenFlags {
                ints: args.generator.ints(),
                seq_words: args.generator.seq_words,
                seq_cap_room: args.generator.seq_cap_room,
                set_cap: args.generator.set_cap,
                libs: args.generator.libs,
                lib_first: Vec::new(),
                skip_liveness: args.generator.skip_liveness,
                max_code_mb: args.generator.max_code_mb,
                max_temps: args.generator.max_temps,
                init: generator::InitStates::All,
                after_assigned: warpspec_interp::AfterAssigned::Test,
                max_set_size: None,
                // `-D` properties come only from a `java` command line (`warpspec java`)
                jvm_properties: generator::JvmProperties::default(),
                postconditions: Vec::new(),
                generate_spec_te,
                ..Default::default()
            },
            cache_dir: args.cache_dir,
            cache_max: args.cache_max,
            no_cache: args.no_cache,
            progress: !json,
        }),
        Err(e) => conform::Report {
            draft: report::Draft::new(Some(&args.spec)),
            log: args.log,
            outcome: conform::Outcome::Stopped(Stop::new(StopKind::Usage, e)),
        },
    };
    if json {
        println!("{}", report.to_json());
    } else {
        report.print_human();
    }
    ExitCode::from(report.exit_code())
}

fn finish(report: &report::Report, json: bool) -> ExitCode {
    if json {
        println!("{}", report.to_json());
    } else {
        report.print_human();
    }

    ExitCode::from(report.exit_code())
}

/// Whether the command line names `flag`, alone or as `flag=value`, before any `--`, after
/// which every argument is a positional value such as a spec named `--simulate`
fn flag_given(flag: &str) -> bool {
    std::env::args_os()
        .skip(1)
        .take_while(|a| a != "--")
        .filter_map(|a| a.into_string().ok())
        .any(|a| {
            a.strip_prefix(flag)
                .is_some_and(|v| v.is_empty() || v.starts_with('='))
        })
}

/// The arguments after the subcommand, exactly as given: `warpspec` takes no option before it
fn passed_args() -> Vec<OsString> {
    std::env::args_os().skip(2).collect()
}

/// clap's error without its `error: ` prefix and closing `--help` advice
fn usage_message(e: &clap::Error) -> String {
    let text = e.render().to_string();
    let text = text.strip_prefix("error: ").unwrap_or(&text);
    text.split("\n\nFor more information")
        .next()
        .unwrap_or(text)
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {

    use crate::download::Consent;

    use super::*;

    #[test]
    fn checkpoints_refuse_continue_and_dfid() {
        // a checkpoint saves the breadth-first search that stops at its first failure
        for flag in ["--checkpoint", "--recover"] {
            for other in [&["--continue"][..], &["--dfid", "5"], &["--gpu"]] {
                let mut argv = vec!["warpspec", "check", "S.tla", flag, "d"];
                argv.extend_from_slice(other);
                let err = Cli::try_parse_from(&argv).err().expect("a usage error");
                assert_eq!(
                    err.kind(),
                    clap::error::ErrorKind::ArgumentConflict,
                    "{argv:?}"
                );
            }
        }
        let ok = Cli::try_parse_from(["warpspec", "check", "S.tla", "--checkpoint", "d", "--cpu"]);
        assert!(ok.is_ok());
    }

    #[test]
    fn install_nvrtc_is_for_gpu_checks() {
        let err = Cli::try_parse_from(["warpspec", "check", "S.tla", "--install-nvrtc", "--cpu"])
            .err()
            .expect("a usage error");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
        let cli = Cli::try_parse_from(["warpspec", "check", "S.tla", "--install-nvrtc"])
            .expect("the arguments parse");
        let Cmd::Check(args) = cli.cmd else {
            panic!("a check")
        };
        let opts = check_options(*args, CpuBackendChoice::Auto);
        assert!(opts.install_nvrtc);
        assert_eq!(check::nvrtc_consent(&opts, None, false), Consent::Granted);

        // without the flag a terminal asks, but a JSON check at the same terminal never does
        let opts = |argv: &[&str]| {
            let Cmd::Check(args) = Cli::try_parse_from(argv).expect("the arguments parse").cmd
            else {
                panic!("a check")
            };
            check_options(*args, CpuBackendChoice::Auto)
        };
        let human = opts(&["warpspec", "check", "S.tla"]);
        let json = opts(&["warpspec", "check", "S.tla", "--json"]);
        assert_eq!(check::nvrtc_consent(&human, None, true), Consent::Ask);
        assert_eq!(check::nvrtc_consent(&human, None, false), Consent::Refused);
        assert_eq!(check::nvrtc_consent(&json, None, true), Consent::Refused);
        assert_eq!(
            check::nvrtc_consent(&json, Some("1"), true),
            Consent::Granted
        );
        // NVRTC installs only through a check that needs it, never a command of its own
        assert!(Cli::try_parse_from(["warpspec", "install-nvrtc"]).is_err());
    }

    /// Every table indexes at most 2^32 slots, so a larger --slots never reaches a backend,
    /// where it would wrap Metal's rounding to a power of two or abort the CPU runner
    #[test]
    fn slots_stop_at_two_to_the_32() {
        let slots = |v: &str| {
            Cli::try_parse_from(["warpspec", "check", "S.tla", "--slots", v]).map(|cli| {
                let Cmd::Check(args) = cli.cmd else {
                    panic!("a check")
                };
                args.slots
            })
        };
        assert_eq!(slots("2^32").expect("2^32 parses"), Some(1 << 32));
        assert_eq!(slots("4294967296").expect("2^32 parses"), Some(1 << 32));
        for v in ["4294967297", "2^61", "2^63", "9223372036854775809"] {
            let err = slots(v).expect_err(v).to_string();
            assert!(err.contains("at most 2^32 slots"), "{v}: {err}");
        }
    }

    #[test]
    fn frontier_reaches_the_gpu_runner() {
        let cli = Cli::try_parse_from(["warpspec", "check", "S.tla", "--frontier", "2^20"])
            .expect("the arguments parse");
        let Cmd::Check(args) = cli.cmd else {
            panic!("a check")
        };
        let plan = check::run_plan(&check_options(*args, CpuBackendChoice::Auto), true);
        let args: Vec<String> = runner::command_for(&runner::Exe::Built("/r".into()), &plan)
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2).any(|w| w == ["--frontier", "1048576"]),
            "{args:?}"
        );
    }

    #[test]
    fn simulate_defaults_and_refuses_bfs_sizing() {
        let opts = |extra: &[&str]| {
            let cli = Cli::try_parse_from([&["warpspec", "check", "S.tla"], extra].concat())?;
            let Cmd::Check(args) = cli.cmd else {
                panic!("a check")
            };
            Ok::<_, clap::Error>(check_options(*args, CpuBackendChoice::Auto))
        };
        // TLC's four workers each walk a quarter of the behaviors, and an explicit --seed
        // keeps its provenance on opts.seed
        let given =
            opts(&["--simulate", "--seed", "5", "--threads", "4"]).expect("the arguments parse");
        assert_eq!(given.seed, Some(5));
        let sim = given.simulate.expect("a simulation");
        assert_eq!(
            sim,
            runner::Simulate {
                traces: 10_000,
                depth: 100,
                seed: runner::SimSeed::Own(5),
                aril: 0,
                file: None,
                unbounded_depth: false,
                workers: 4,
                num: Some(2_500),
            }
        );
        // no TLC run walks 10,000 behaviors on three workers
        let odd = opts(&["--simulate", "--threads", "3"]).expect("the arguments parse");
        assert_eq!(odd.seed, None);
        assert_eq!(
            odd.simulate.map(|s| (s.traces, s.num)),
            Some((10_000, None))
        );
        let random = opts(&["--simulate", "--num-traces", "2^4", "--depth", "7"])
            .expect("the arguments parse")
            .simulate
            .expect("a simulation");
        assert_eq!((random.traces, random.depth), (16, 7));
        assert!(random.seed.bits() < 1 << 53);
        for flag in [
            &["--compact", "64"][..],
            &["--slots", "64"],
            &["--spill", "/s"],
            &["--frontier", "64"],
            &["--trace-limit", "64"],
            &["--continue"],
            &["--dfid", "3"],
            &["--checkpoint", "/c"],
            &["--recover", "/c"],
        ] {
            assert!(opts(&[&["--simulate"], flag].concat()).is_err(), "{flag:?}");
        }
        assert!(opts(&["--seed", "1"]).is_err(), "--seed needs --simulate");
        assert!(opts(&["--simulate", "--depth", "0"]).is_err());
    }

    #[test]
    fn generate_defaults_and_conflicts() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from([&["warpspec", "check", "S.tla"], extra].concat()).map(|cli| {
                let Cmd::Check(args) = cli.cmd else {
                    panic!("a check")
                };
                let g = args.generate;
                (g, check_options(*args, CpuBackendChoice::Auto))
            })
        };
        let (is_gen, opts) = parse(&[
            "--generate",
            "--num-traces",
            "8",
            "--depth",
            "12",
            "--seed",
            "7",
            "--aril",
            "3",
        ])
        .expect("--generate parses");
        assert!(is_gen);
        assert_eq!(opts.backend, BackendChoice::Cpu);
        let sim = opts.simulate.expect("generate populates simulate plan");
        assert_eq!(
            (sim.traces, sim.depth, sim.seed, sim.aril),
            (8, 12, runner::SimSeed::Own(7), 3)
        );
        for conflict in [
            &["--simulate"][..],
            &["--gpu"],
            &["--continue"],
            &["--dfid", "3"],
            &["--coverage"],
            &["--dump-dot", "g.dot"],
            &["--dump-states", "s.dump"],
            &["--checkpoint", "/c"],
            &["--recover", "/c"],
        ] {
            assert!(
                parse(&[&["--generate"], conflict].concat()).is_err(),
                "{conflict:?}"
            );
        }
        assert!(parse(&["--generate", "--seed", "7", "--replay", "0"]).is_ok());
    }

    /// A CUDA check that found a violation keeps it when the CPU hand-off for its trace
    /// cannot start, such as `--cpu-backend jit` refusing a model past the model ABI's 64
    /// words: the verdict stands with a note, and only a check with no GPU verdict stops
    #[test]
    fn a_gpu_verdict_stands_when_its_trace_cannot_run() {
        use crate::check::without_trace;
        use crate::cuda::Found;
        use crate::outcome::{Stop, StopKind, Verdict};
        use crate::report::Draft;

        let cli = Cli::try_parse_from(["warpspec", "check", "S.tla", "--simulate", "--gpu"])
            .expect("the arguments parse");
        let Cmd::Check(args) = cli.cmd else {
            panic!("a check")
        };
        let opts = check_options(*args, CpuBackendChoice::Jit);
        let found = Found {
            gpu: crate::eligibility::Gpu::Cuda,
            verdict: Verdict::Violated {
                property: "Inv".into(),
            },
            level: Vec::new(),
            replay: Some(0),
            view: false,
            level_overflow: false,
            settles: crate::cuda::Settles::Gpu,
        };
        let refused = Stop::new(
            StopKind::Usage,
            "--cpu-backend jit: the zero-rustc CPU backend cannot lower this model: 70-word states",
        );
        let mut report = Draft::new(None);
        let v = without_trace(&opts, &mut report, Some(&found), refused.clone(), "")
            .expect("the GPU verdict stands");
        assert!(
            matches!(&v, Verdict::Violated { property } if property == "Inv"),
            "{v:?}"
        );
        assert_eq!(
            report.notes,
            vec![format!("no counterexample trace: {}", refused.message)]
        );

        let stop = without_trace(&opts, &mut Draft::new(None), None, refused, "")
            .expect_err("a CPU check stops");
        assert!(stop.message.contains("70-word states"), "{}", stop.message);
    }

    /// `--gpu-device` takes a CUDA device number, refuses what is none, and sits beside
    /// `--gpu` but not `--cpu`
    #[test]
    fn gpu_device_parses_a_device_number() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from([&["warpspec", "check", "S.tla"], extra].concat()).map(|cli| {
                let Cmd::Check(args) = cli.cmd else {
                    panic!("a check")
                };
                check_options(*args, CpuBackendChoice::Auto).device()
            })
        };
        assert_eq!(parse(&[]).expect("parses"), 0);
        assert_eq!(parse(&["--gpu-device", "1"]).expect("parses"), 1);
        assert_eq!(parse(&["--gpu", "--gpu-device", "7"]).expect("parses"), 7);
        for bad in ["-1", "one", "1.5", "70000", ""] {
            // the `=` form reaches the parser even for `-1`, which clap would read as a flag
            let e = parse(&[&format!("--gpu-device={bad}")]).expect_err(bad);
            assert!(e.to_string().contains("CUDA device number"), "{bad}: {e}");
        }
        assert!(parse(&["--cpu", "--gpu-device", "1"]).is_err());
    }

    #[test]
    fn conform_parses_behavior_flag() {
        let cli = Cli::try_parse_from(["warpspec", "conform", "S.tla", "S.cfg", "log.json"])
            .expect("conform parses");
        let Cmd::Conform(args) = cli.cmd else {
            panic!("conform")
        };
        assert!(!args.behavior);

        let cli = Cli::try_parse_from([
            "warpspec",
            "conform",
            "S.tla",
            "S.cfg",
            "log.json",
            "--behavior",
        ])
        .expect("conform --behavior parses");
        let Cmd::Conform(args) = cli.cmd else {
            panic!("conform")
        };
        assert!(args.behavior);
    }
}
