//! warpspec-gen: compiles a TLA+ spec and its .cfg into a `no_std` Rust model file in
//! the shape of the hand-compiled `host/src/shared/lamport.rs`, which the CPU and GPU drivers run
//!
//!   warpspec-gen SPEC.tla CFG.cfg OUT.rs [--int-bits N] [--lib DIR]...
//!
//! CommunityModules and TLC's TLCExt, Randomization and Bags are built in (`bundled.rs`); a
//! `--lib` directory or the spec's own directory overrides them
//!
//! The front end is `warpspec-syntax`, which parses and checks the spec as SANY does and
//! lowers each module to the expression tree evaluated here. See `stage.rs` for values, `act.rs` for successor enumeration,
//! `ty.rs` for types and layout, and `emit.rs` for the generated file

mod act;
mod alias;
mod bundled;
mod cbor;
mod cfg;
mod compile;
mod const_eval;
mod cv;
mod emit;
mod explain;
mod fp64;
mod frontend;
mod gpu;
mod layout;
mod level;
mod liveness;
mod locate;
mod meta;
mod model;
mod possible;
mod postcondition;
mod rt;
mod shadow;
mod stage;
mod startup;
mod subst;
mod sym;
#[cfg(test)]
mod tests;
mod text;
mod ty;
mod view;

pub(crate) use frontend::{Front, OptionScope, front, postcondition_scope, spec_library};
pub use frontend::{PostconditionOp, postcondition_def};
pub use model::{
    InitFail, InitPruned, Invariant, Invariants, Model, Pruned, Report, ShownSuccessor, Slot,
    SlotConstraint, ViewCode,
};
pub(crate) use startup::{
    CfgValues, NO_NEXT, PerUse, builtins_config, check_assumes, conjoin_inits, new_gen,
    new_option_gen, perform_effects, report_effects, startup_defs,
};

use compile::{CodeSize, generate_nullable, too_large};
use startup::{JvmProfileArg, parse_workers};

use clap::Parser as _;
use color_eyre::eyre::{Result, bail, eyre};
use cv::CV;
use stage::{Cx, Env, Gen, V};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use ty::Layout;
use warpspec_lir::gpu::{Blocker, Kind};
use warpspec_lir::{Dialect, LiveOff};
use warpspec_syntax::lower::pinst;
use warpspec_syntax::lower::{Ast, Def, Module};
use warpspec_trace::gen_meta::{GenFailure, GenHint, Site as MetaSite, Summary, TemporalFailure};

#[derive(Clone, clap::Parser)]
#[command(version)]
pub(crate) struct Args {
    pub(crate) spec: PathBuf,
    pub(crate) cfg: PathBuf,
    pub(crate) out: PathBuf,
    /// Bits for an integer whose type and constraints leave a side unbounded: 1 to 32, as
    /// TLC's integers are 32-bit, 5 when not given. Given explicitly, it also gives an
    /// integer typed only by Init's values that much room below them when Next may store
    /// a value below them
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=32))]
    pub(crate) int_bits: Option<u32>,
    /// TLC's integers: an integer whose type and constraints leave a side open is encoded
    /// out to TLC's 32-bit bound on that side (`--int-bits 32`, kept within TLC's range), or
    /// with 16, 8 or the default bits of room when that cannot be staged, and an integer
    /// overflow TLC raises in an action is checked as the model runs even where no guard
    /// precedes it
    #[arg(long, conflicts_with = "int_bits")]
    pub(crate) tlc_ints: bool,
    /// Walk the conjuncts of Next still to come as actions even once every variable is
    /// assigned, as TLC does under -nowarning, which turns off its shortcut of testing them as
    /// Booleans (Tool.java `getNextStatesAllAssigned`, `TLCGlobals.warn`)
    #[arg(long)]
    pub(crate) no_assigned_shortcut: bool,
    /// Skip loading `_TLCTrace.tla` at startup, matching TLC's `-noGenerateSpecTE` / `-noTE` /
    /// `-noGenerateSpecTEBin` / `-noTEBin` / `-tool` / `-continue` and `*_TTrace*` spec files
    #[arg(long)]
    pub(crate) no_generate_spec_te: bool,
    /// Words for a sequence whose type and constraints give no length bound: it holds as
    /// many elements as that many 64-bit words fit, 1 to 16. When not given, one word, or
    /// two when one holds fewer than 8 elements
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub(crate) seq_words: Option<u32>,
    /// A sequence a CONSTRAINT's `Len(s) <= k` caps holds k + 1 elements, so a successor the
    /// CONSTRAINT prunes keeps the element TLC reads on it, and the CONSTRAINT is checked on
    /// each successor rather than as the sequence's bound
    #[arg(long)]
    pub(crate) seq_cap_room: bool,
    /// Member capacity for a sparse set whose invariants and constraints give no Cardinality
    /// bound, 1 to 64 (default 16)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub(crate) set_cap: Option<u32>,
    /// Write what the run tells warpspec here as typed JSON (`warpspec_trace::gen_meta`):
    /// first the contract it is read under (`warpspec_trace::GENERATOR_CONTRACT`), then,
    /// once the run ends, its notes, prints, effects, overflow sites, actions and failure
    #[arg(long, hide = true, value_name = "PATH")]
    pub(crate) meta_out: Option<PathBuf>,
    /// Extra directories to look for EXTENDS modules in, before the built-in CommunityModules
    #[arg(long)]
    pub(crate) lib: Vec<PathBuf>,
    /// Directories to look for EXTENDS modules in before the spec's own directory, as TLC
    /// looks in its working directory first
    #[arg(long, value_name = "DIR")]
    pub(crate) lib_first: Vec<PathBuf>,
    /// TLC's `-postCondition MOD!OP`: MOD is loaded beside the root module, in a scope of its
    /// own, and once the check is done OP is evaluated, before the cfg's _POSSIBLE predicates
    /// and POSTCONDITIONs; may be given more than once
    #[arg(long = "postcondition", value_name = "MOD!OP", value_parser = PostconditionOp::parse)]
    pub(crate) postconditions: Vec<PostconditionOp>,
    /// The module of a TLC `-postCondition` the run never evaluates, as TLC's depth-first
    /// search never does: MOD is parsed beside the root module, as TLC parses it, but its
    /// operator is not looked up; may be given more than once
    #[arg(long = "parse-module", value_name = "MOD")]
    pub(crate) parsed_modules: Vec<String>,
    /// Check safety only: PROPERTY entries other than `[]P` are left unchecked instead of
    /// lowered for the liveness pass; the model's header and the generator's output name them
    #[arg(long)]
    pub(crate) skip_liveness: bool,
    /// Keep every initial state, without VIEW deduplication or early stops on failing checks,
    /// and evaluate no VIEW on them, so that a conformance check (`warpspec conform`), which
    /// fingerprints none, can match any state Init allows even past one whose VIEW raises
    #[arg(long)]
    pub(crate) all_init: bool,
    /// The most generated Rust, in MB: past it the widest set variable is held as interned
    /// handles and the model is generated again, and a model still past it is refused. 0
    /// sets no limit; omitted retries past 16 MB and refuses past 64 MB. The limit keeps
    /// rustc's build time down; the default CPU backend's JIT compiles the model without rustc
    #[arg(long, value_name = "MB")]
    pub(crate) max_code_mb: Option<u64>,
    /// The most temporaries staging may make before it stops, as staging unrolls runtime set
    /// operations per element. Above 4000000 this also sets the cumulative branch-copy
    /// limit (normally 2500000) and proportionally raises the inline domain
    /// limit for PROPERTY atoms (normally 256). 0 removes all three limits
    #[arg(long, value_name = "N", default_value_t = stage::DEFAULT_MAX_TEMPS)]
    pub(crate) max_temps: usize,
    /// TLC's -maxSetSize bound on constructed enumerated sets (default 1,000,000)
    #[arg(long, default_value_t = cv::DEFAULT_MAX_SET_SIZE, value_name = "N")]
    pub(crate) max_set_size: u64,
    /// Keep every state Init emits, in Init's order: a state two branches emit twice, and each
    /// state of a VIEW, as TLC's simulator checks each emission's invariants and picks a
    /// behavior's first state among them (`warpspec check --simulate`)
    #[arg(long, conflicts_with = "all_init")]
    pub(crate) emitted_init: bool,
    /// Also lower the model to MSL for the Metal backend: writes this .metal file and its
    /// metadata beside it as .json, unless the lowering refuses the model, which
    /// --gpu-eligibility then says why
    #[arg(long)]
    pub(crate) emit_msl: Option<PathBuf>,
    /// Also lower the model to CUDA C++ for the NVRTC backend: writes this .cu file and its
    /// metadata beside it as .json, unless the lowering refuses the model, which
    /// --gpu-eligibility then says why
    #[arg(long)]
    pub(crate) emit_cuda: Option<PathBuf>,
    /// Also lower the model for the CPU runner's Cranelift JIT, which checks it with no rustc:
    /// writes the IR to this .lir file, liveness atoms and the checks of pruned states included,
    /// so the JIT never parses the Rust model again, and its metadata and state layout beside
    /// it as .json, unless the lowering refuses the model, which
    /// --gpu-eligibility then says why. The path must end in .lir, where the JIT looks for
    /// the IR beside the .json
    #[arg(long, value_parser = lir_path)]
    pub(crate) emit_lir: Option<PathBuf>,
    /// Write what keeps the model off the GPU here, as `{"blockers": [...]}` (warpspec-lir's
    /// `gpu::Blocker`s): PROPERTIES that need the liveness pass and, with one of --emit-msl,
    /// --emit-cuda or --emit-lir, what that lowering refused; an empty list when nothing does
    #[arg(long)]
    pub(crate) gpu_eligibility: Option<PathBuf>,
    /// TLC's seed, which the command line gave: `TLCGet("config").seed` reports it, and a
    /// draw on constants is refused, as TLC's draws for it are its own. Without it or
    /// `--picked-seed` TLC picks one at random, so reading it is refused
    #[arg(long, conflicts_with = "picked_seed")]
    pub(crate) seed: Option<u64>,
    /// A seed warpspec picked for a simulation whose command line gave none, as TLC picks its
    /// own: `TLCGet("config").seed` reports it, and `RandomElement` on constants draws from it
    #[arg(long)]
    pub(crate) picked_seed: Option<u64>,
    /// TLC's `-fp`: which of TLC's fingerprint polynomials `TLCGet("config").fingerprint`
    /// reports; without it TLC picks one at random, so reading it is refused
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..fp64::POLYS.len() as i64))]
    pub(crate) fp: Option<u8>,
    /// TLC's `-simulate num=N`, the Java long TLC parsed, 9223372036854775807 when the run
    /// gave none: the run is TLC's simulation, whose `TLCGet("config").traces` is N times the
    /// workers as a Java int, with `--simulate-depth`; without them it is TLC's breadth-first
    /// search
    #[arg(long, requires = "simulate_depth", allow_negative_numbers = true)]
    pub(crate) simulate_num: Option<i64>,
    /// TLC's `-depth N` under `-simulate`, a Java int: the most steps a behavior takes; the
    /// run is a simulation, whose `TLCGet("config").traces` is not known without
    /// `--simulate-num`
    #[arg(long, value_parser = clap::value_parser!(u64).range(0..=i32::MAX as u64))]
    pub(crate) simulate_depth: Option<u64>,
    /// TLC's `-dfid`: `DFIDModelChecker` inherits `AbstractChecker`'s `-1` counters for
    /// `TLCGet("distinct" / "generated" / "queue" / "diameter")`
    #[arg(long, conflicts_with = "simulate_depth")]
    pub(crate) dfid: bool,
    /// TLC's workers, which `TLCGet("config").worker` reports and each keep a copy of every
    /// register
    #[arg(long, default_value = "1", value_parser = parse_workers)]
    pub(crate) workers: const_eval::Workers,
    /// TLC's `-deadlock`: `TLCGet("config").deadlock` is FALSE whatever the cfg's
    /// CHECK_DEADLOCK; the model's own deadlock check is the runner's to skip
    #[arg(long)]
    pub(crate) no_deadlock: bool,
    /// The directory relative file names given to IOUtils, Json and CSV operators resolve
    /// against, TLC's working directory; the generator's own by default
    #[arg(long)]
    pub(crate) io_dir: Option<PathBuf>,
    /// Evaluate the constants without writing the files their IOUtils, CBOR, CSV and Json
    /// operators write, starting the processes IOUtils starts, or printing what they print,
    /// for a second run over inputs a first run already did that for, or a run whose model may
    /// be set aside: a process the --io-replay record does not hold is an error rather than
    /// run, and the `effects:` lines still name what it skipped
    #[arg(long)]
    pub(crate) no_effects: bool,
    /// After performing the file writes, record here what a second run needs to see what
    /// this one saw, as a JSON object of `files` (each written file's bytes before this run
    /// wrote it, null when it did not exist), `ran` (each process's exit value and output),
    /// `seen` (each file read, as the read found it, by the processes run before it),
    /// `probed` (each lookup of a directory, link or permission that resolving or checking
    /// a path made, likewise) and `times` (each `JavaTime` read, by the frame that read it).
    /// With --no-effects, `files` is empty, as the run wrote nothing
    #[arg(long)]
    pub(crate) io_record: Option<PathBuf>,
    /// Read files and process results from an `--io-record`, as they were for that run, so a
    /// second run over the same inputs sees what the first saw; a part the record leaves
    /// out is empty, so `{}` replays a run that wrote, ran and read nothing
    #[arg(long)]
    pub(crate) io_replay: Option<PathBuf>,
    /// `KEY=VALUE`, or `KEY` alone to leave it out: what `IOEnv` reports for a variable the
    /// caller set for the generator alone, such as `RUST_BACKTRACE`
    #[arg(long = "ioenv", value_name = "KEY[=VALUE]")]
    pub(crate) ioenv: Vec<String>,
    /// `NAME=VALUE`: a Java system property the TLC run was given (`java -DNAME=VALUE`), which
    /// `TLCGet("-DNAME")` reads; a name given twice takes its last value. Under `--jvm-profile
    /// native` (the default), `tlc2.tool.impl.Tool.cdot` defaults to `true`; under `--jvm-profile
    /// java` (`warpspec java`), only properties explicitly passed are set, matching plain Java
    #[arg(long = "jvm-property", value_name = "NAME=VALUE")]
    pub(crate) jvm_property: Vec<String>,
    /// Which Java system-property defaults apply: `native` (`tlc2.tool.impl.Tool.cdot=true`
    /// unless overridden) or `java` (only explicit `--jvm-property` values are set)
    #[arg(long = "jvm-profile", value_enum, default_value_t = JvmProfileArg::Native)]
    pub(crate) jvm_profile: JvmProfileArg,
    /// Leaves Init gives integers, by path, that stay integers when Next also stores a value
    /// of another kind there, so storing it stops the run as an overflow, rather than being
    /// typed as an enum of every value; set for leaves whose enum fails (see `generate`)
    #[arg(skip)]
    pub(crate) int_leaves: BTreeSet<String>,
    /// Variables held as handles into the model's interned arena (`Ty::Dyn`), each with why
    /// no packed type holds it; set for variables whose packed type fails (see
    /// `generate_interned`)
    #[arg(skip)]
    pub(crate) dyn_vars: BTreeMap<String, String>,
    /// Why the model computes temporaries in the interned arena, when a runtime set has no
    /// packed type but no variable stores it; set by `generate_interned`
    #[arg(skip)]
    pub(crate) arena_temps: Option<String>,
    /// Walk an action-level `\E` over a runtime set of more than `WITNESS_ELEMS` members in a
    /// loop rather than unrolling up to `FAMILY_ELEMS` of them; set when the unrolled code is
    /// over the size limit (see `run`)
    #[arg(skip)]
    pub(crate) member_loops: bool,
    /// Inferred universes, by tag, held to the integer room Init gives them (see `cv::IntRoom`
    /// and `stage::PAST_ROOM`); set by `generate_rounds`
    #[arg(skip)]
    pub(crate) held_rooms: BTreeSet<String>,
    /// Instead of generating a model, print counterexample states through the cfg's ALIAS:
    /// reads `{"states": [{var: TLA+ text}], "steps": [[state, next state]]}` from this file
    /// and writes each step's aliased state to OUT as `{"alias", "steps": [...]}`; with
    /// `"view": true` in the file, through the cfg's VIEW, as TLC's `-view` prints them, as
    /// `{"view", "steps": [...]}`
    #[arg(long, conflicts_with_all = ["emit_msl", "emit_cuda", "emit_lir", "gpu_eligibility"])]
    pub(crate) eval_alias: Option<PathBuf>,
    /// Instead of generating a model, find the error TLC raises at a counterexample's last
    /// state: reads `{"state": {var: TLA+ text}, "site": "next" | "invariant", "invariant":
    /// name}` from this file and writes `{"error", "refused"}` to OUT (see `explain.rs`)
    #[arg(long, conflicts_with_all = ["emit_msl", "emit_cuda", "emit_lir", "gpu_eligibility", "eval_alias"])]
    pub(crate) explain_error: Option<PathBuf>,
    /// Instead of generating a model, evaluate the cfg's POSTCONDITIONs over a finished run:
    /// reads `{"mode", "counters", "stats", "missing", "counterexample": {"states", "actions"}}`
    /// from this file and writes each POSTCONDITION's outcome, in cfg order up to the first
    /// that does not hold, to OUT as `{"results": [...], "printed": [...]}`
    #[arg(long, conflicts_with_all = ["emit_msl", "emit_cuda", "emit_lir", "gpu_eligibility", "eval_alias", "explain_error"])]
    pub(crate) eval_postcondition: Option<PathBuf>,
    /// Also write `successors_inline`, `successors` with the emit code at every slot, which only
    /// the drivers' `--inline` ablation runs; without it that name calls `successors`, which
    /// keeps a large model's file, and the CPU JIT's parse of it, to the code a check runs
    #[arg(long)]
    pub(crate) inline: bool,
}

/// How `Rejected::Init` starts for a check TLC makes as it computes the initial states, such as
/// a constant invariant, whose evaluation raises an error
pub(crate) const INIT_EVAL_ERROR: &str = "Evaluating the initial states failed";

/// The `--int-bits` an integer with an unbounded side gets when the flag is not given
pub(crate) const DEFAULT_INT_BITS: u32 = 5;

impl Args {
    /// The soft and hard code-size limits, in bytes (`--max-code-mb`): omitted keeps the
    /// default 16 MB retry and 64 MB refusal thresholds; 0 sets no limit; a positive value
    /// sets both to that many MB
    pub(crate) fn code_limits(&self) -> compile::CodeLimits {
        match self.max_code_mb {
            None => compile::CodeLimits {
                soft: Some(compile::SOFT_MAX_BYTES),
                hard: Some(compile::HARD_MAX_BYTES),
            },
            Some(0) => compile::CodeLimits {
                soft: None,
                hard: None,
            },
            Some(mb) => {
                let bytes = usize::try_from(mb)
                    .ok()
                    .and_then(|n| n.checked_mul(1 << 20));
                compile::CodeLimits {
                    soft: bytes,
                    hard: bytes,
                }
            }
        }
    }

    /// The most temporaries staging makes (`--max-temps`), `usize::MAX` for no limit
    pub(crate) fn temps_limit(&self) -> usize {
        match self.max_temps {
            0 => usize::MAX,
            n => n,
        }
    }
}

/// A module `warpspec_syntax::lower` cannot lower, though SANY accepts it; an INSTANCE of it
/// the model never uses is skipped, unlike any other error loading it
#[derive(Debug)]
pub(crate) struct NotLowered(String);

impl std::fmt::Display for NotLowered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotLowered {}

/// A spec or cfg that TLC rejects too. The generator exits with TLC's exit code for it, so the
/// CLI reports it as TLC does
#[derive(Debug)]
pub enum Rejected {
    /// SANY rejects the spec, or a module it needs cannot be read: TLC's exit 150
    Spec(String),
    /// The cfg does not parse, or names what the spec does not define: TLC's exit 151
    Config(String),
    /// `--tlc-ints`: a numeral outside TLC's 32-bit integers, in a loaded module or the cfg,
    /// which TLC fails on before it computes a state: its exit 255
    TooBig { numeral: String, in_cfg: bool },
    /// Evaluating Init, or a check TLC makes as it computes the initial states, raises an error
    /// TLC raises too, such as a false Assert or a division by zero: TLC's exit 75
    Init(String),
    /// An ASSUME is false, or evaluating it fails as TLC's evaluation does
    Assumption(String),
    /// The cfg's INVARIANT names a definition above state level, with primes or temporal
    /// operators: TLC's `EC.TLC_INVARIANT_VIOLATED_LEVEL`, exit 76
    InvariantLevel { invariant: String },
    /// The PROPERTYs' temporal conjuncts are tautologies by TLC's simplification, so their
    /// negation has no behavior to search for: TLC's `EC.TLC_LIVE_FORMULA_TAUTOLOGY`, exit 77
    Tautology,
    /// A constant part of a PROPERTY fails to evaluate, or is no Boolean, as TLC builds its
    /// liveness tableau before it checks the ASSUMEs: TLC's general error, exit 255
    Temporal {
        property: String,
        error: liveness::TableauError,
    },
}

impl Rejected {
    /// TLC's exit code for the rejection
    fn exit_code(&self) -> i32 {
        match self {
            Self::Spec(_) => 150,
            Self::Config(_) => 151,
            Self::TooBig { .. } => 255,
            Self::Init(_) => 75,
            Self::Assumption(_) => 1,
            Self::InvariantLevel { .. } => 76,
            Self::Tautology => 77,
            Self::Temporal { .. } => 255,
        }
    }

    /// The failure warpspec reads from the `--meta-out` record
    fn failure(&self) -> GenFailure {
        match self {
            Self::Spec(m) => GenFailure::Spec(m.clone()),
            Self::Config(m) => GenFailure::Config(m.clone()),
            Self::TooBig { numeral, in_cfg } => GenFailure::TooBig {
                numeral: numeral.clone(),
                in_cfg: *in_cfg,
            },
            Self::Init(m) => GenFailure::Init(m.clone()),
            Self::Assumption(m) => GenFailure::Assumption(m.clone()),
            Self::InvariantLevel { invariant } => GenFailure::InvariantLevel {
                invariant: invariant.clone(),
            },
            Self::Tautology => GenFailure::Tautology,
            Self::Temporal { property, error } => GenFailure::Temporal {
                property: property.clone(),
                failure: match error {
                    liveness::TableauError::NotBoolean(e) => TemporalFailure::NotBoolean(e.clone()),
                    liveness::TableauError::ActionForm => TemporalFailure::ActionForm,
                    liveness::TableauError::DivisionByZero => TemporalFailure::DivisionByZero,
                    liveness::TableauError::StackOverflow => TemporalFailure::StackOverflow,
                    liveness::TableauError::CannotHandleFormula(loc) => {
                        TemporalFailure::CannotHandleFormula(loc.clone())
                    }
                    liveness::TableauError::Eval(m) => TemporalFailure::Eval(m.clone()),
                },
            },
        }
    }
}

/// An error carrying a typed [`GenHint`] so `warpspec` attaches the right hint without
/// scanning error strings
#[derive(Debug)]
pub(crate) struct Hinted {
    message: String,
    hint: GenHint,
}

impl std::fmt::Display for Hinted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Hinted {}

pub(crate) fn hinted(hint: GenHint, message: impl Into<String>) -> color_eyre::Report {
    color_eyre::Report::new(Hinted {
        message: message.into(),
        hint,
    })
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spec(m) | Self::Config(m) | Self::Init(m) | Self::Assumption(m) => f.write_str(m),
            Self::InvariantLevel { invariant } => {
                write!(f, "{INVARIANT_LEVEL}{invariant}{INVARIANT_LEVEL_END}")
            }
            Self::Tautology => f.write_str(TAUTOLOGY),
            Self::Temporal { property, error } => write!(f, "{TEMPORAL}{property}: {error}"),
            Self::TooBig { numeral, in_cfg } => {
                let place = if *in_cfg { " in the cfg" } else { "" };
                write!(f, "{TOO_BIG}{place}: {numeral}")
            }
        }
    }
}

impl std::error::Error for Rejected {}

/// TLC's words for a numeral outside its 32-bit integers
pub const TOO_BIG: &str = "TLC can't handle a number this big";

/// The first LET definition without parameters, in `m` or a module nested in it, whose value
/// writes a TLC register. TLC evaluates such a definition once per LET when it reads the LET as
/// an expression, and again at each use when it walks the LET as an action; the staged model
/// evaluates it once per LET everywhere, and an ASSUME's at each use
pub(crate) fn let_register_write<'m>(
    m: &'m Module,
    defs: &HashMap<String, &Def>,
) -> Option<&'m str> {
    fn writes(a: &Ast, defs: &HashMap<String, &Def>, seen: &mut HashSet<String>) -> bool {
        if let Ast::Apply(n, args) = a
            && n.strip_prefix(stage::STANDARD).unwrap_or(n) == "TLCSet"
            && !matches!(args.first(), Some(Ast::Str(_)))
        {
            return true;
        }
        let called = match a {
            Ast::Ident(n) | Ast::Apply(n, _) if seen.insert(n.clone()) => defs.get(n.as_str()),
            _ => None,
        };
        called.is_some_and(|d| writes(&d.body, defs, seen))
            || warpspec_syntax::lower::children(a)
                .into_iter()
                .any(|c| writes(c, defs, seen))
    }
    fn walk<'m>(a: &'m Ast, defs: &HashMap<String, &Def>) -> Option<&'m str> {
        if let Ast::Let(ds, _) = a
            && let Some(d) = ds
                .iter()
                .find(|d| d.params.is_empty() && writes(&d.body, defs, &mut HashSet::new()))
        {
            return Some(&d.name);
        }
        warpspec_syntax::lower::children(a)
            .into_iter()
            .find_map(|c| walk(c, defs))
    }
    m.defs
        .iter()
        .map(|d| &d.body)
        .chain(m.assumes.iter().map(|a| &a.expr))
        .chain(
            m.instances
                .iter()
                .flat_map(|i| i.subs.iter().map(|(_, e)| e)),
        )
        .find_map(|a| walk(a, defs))
        .or_else(|| m.inner.iter().find_map(|m| let_register_write(m, defs)))
}

/// TLC's words for an INVARIANT above state level, around the invariant's name
pub const INVARIANT_LEVEL: &str = "The invariant ";
pub const INVARIANT_LEVEL_END: &str =
    " is not a state predicate (one with no primes or temporal operators).";

/// TLC's words for PROPERTYs whose negation is unsatisfiable by its simplification
pub const TAUTOLOGY: &str = "Temporal formula is a tautology (its negation is unsatisfiable).";

/// How the generator words a PROPERTY whose constant part TLC fails to evaluate, before the
/// property's name and TLC's error
pub const TEMPORAL: &str = "Evaluating a constant part of the temporal formula failed in PROPERTY ";

/// `--tlc-ints`: the first numeral of `m`, or of a module nested in it, outside TLC's 32-bit
/// integers; a numeral is never negative, as `-` is an operator
pub(crate) fn too_big(m: &Module) -> Option<i64> {
    fn walk(a: &Ast) -> Option<i64> {
        match a {
            Ast::Num(n) if i32::try_from(*n).is_err() => Some(*n),
            _ => warpspec_syntax::lower::children(a)
                .into_iter()
                .find_map(walk),
        }
    }
    m.defs
        .iter()
        .map(|d| &d.body)
        .chain(m.assumes.iter().map(|a| &a.expr))
        .chain(
            m.instances
                .iter()
                .flat_map(|i| i.subs.iter().map(|(_, e)| e)),
        )
        .find_map(walk)
        .or_else(|| m.inner.iter().find_map(too_big))
}

/// The error enumerating Init gave: TLC's evaluation error when it is one TLC raises too,
/// otherwise what the generator could not lower, under `context`
pub(crate) fn init_failed(context: &str, m: String) -> color_eyre::Report {
    match crate::cv::eval_message(&m) {
        Some(why) => init_eval_error(why),
        None => eyre!("{context}{m}"),
    }
}

/// How TLC's error evaluating Init is worded, before why it failed
/// The end of the note on a slot whose branch count can pass `stage::MULT_MAX`, which the
/// runner's overflow hint looks for
pub(crate) const BRANCH_COUNT_NOTE: &str =
    "which a run cannot count, so reaching that stops it as an encoding overflow";

pub(crate) const INIT_FAILED: &str = "Evaluating Init failed: ";

/// Records prints collected in `start` into `builtins` before returning an early Init error
pub(crate) fn flush_init_prints<'s>(
    builtins: &const_eval::EffectBuiltins,
    start: impl IntoIterator<Item = &'s rt::Start>,
) {
    for x in start {
        if let rt::StartKind::Print(parts) = &x.what {
            builtins.record_print(parts.join("  "));
        }
    }
}

/// Whether an invariant could fail on, or run effects on, the initial state `assigns`, as
/// far as the generator can tell: one it cannot settle to TRUE counts
pub(crate) fn init_invariants_may_fail(
    g: &Gen<'_>,
    assigns: &BTreeMap<String, V>,
    invariants: &[(String, &Ast, Env<'_>)],
    lay: &Layout,
) -> bool {
    if invariants.is_empty() {
        return false;
    }
    if !lay
        .vars
        .iter()
        .all(|(n, _)| assigns.get(n).is_some_and(|v| g.const_cv(v).is_some()))
    {
        return true;
    }
    invariants.iter().any(|(_, p, env)| {
        let mut cx = Cx {
            init: true,
            when: rt::When::InitState,
            assigns: assigns.clone(),
            ..Default::default()
        };
        let (held, used) = g.pure_probe(|g| g.ev(&mut cx, env, p));
        used || !cx.checks.is_empty() || !matches!(held, Ok(V::C(CV::Bool(true))))
    })
}

/// Whether Init's branches `later`, which a stop on an initial state leaves out, print, write
/// or check something the generator has not settled; TLC's `-dfid` and `-simulate` compute
/// all of Init before they check a state, so they meet these first
pub(crate) fn later_init_acts(later: &[Cx], started: &BTreeSet<u64>) -> bool {
    later.iter().any(|b| {
        b.effects.start().iter().any(|x| !started.contains(&x.id))
            || !b.checks.is_empty()
            || (!b.dead && !b.err_at.is_empty())
    })
}

/// TLC's error evaluating Init, for `why`
pub(crate) fn init_eval_error(why: &str) -> color_eyre::Report {
    Rejected::Init(format!("{INIT_FAILED}{why}")).into()
}

/// Where TLC stops computing the initial states, after the last of `Model::init`
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InitStop {
    /// Evaluating the cfg's VIEW of the next initial state fails
    View,
    /// The next branch of Init raises TLC's error, worded as the run reports it
    Eval(String),
    /// Evaluating a CONSTRAINT on the next initial state raises TLC's error, worded as the run
    /// reports it; unlike an Init branch error, TLC's `-dfid` and `-simulate` check earlier
    /// initial states before stopping on it
    Constraint(String),
}

/// A cfg that names what the spec does not define, or that does not parse
pub fn config_error(message: impl Into<String>) -> color_eyre::Report {
    Rejected::Config(message.into()).into()
}

/// `--eval-alias`: each step of the trace states in `input` printed through the cfg's ALIAS,
/// written to `args.out`
fn eval_alias(args: &Args, input: &Path) -> Result<()> {
    let Front {
        modules,
        option_scopes,
        mut uses,
        cfg,
        scoped_values,
        cdot,
        levels,
        all_params,
        view_written,
        order,
        tables,
        java_methods,
        skipped_defs,
        name_order: _name_order,
        ..
    } = front(args)?;
    let builtins = const_eval::EffectBuiltins::new(
        builtins_config(args, &cfg, &scoped_values)?,
        order.clone(),
    );
    let mut g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &scoped_values,
            tables: &tables,
            java_methods,
            skipped_defs,
        },
        cdot,
        order.clone(),
        builtins.clone(),
        args.temps_limit(),
    );
    let mut opt_gens: Vec<Gen<'_>> = option_scopes
        .iter()
        .map(|opt| {
            new_option_gen(
                opt,
                &modules,
                &cfg,
                CfgValues {
                    scoped: &scoped_values,
                    tables: &tables,
                    java_methods: HashMap::new(),
                    skipped_defs: HashMap::new(),
                },
                order.clone(),
                builtins.clone(),
                args.temps_limit(),
            )
        })
        .collect();
    let req: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(input)?)?;
    // TLC prints the trace through the values its startup computed, as a POSTCONDITION reads
    // them
    postcondition::replay_startup(&mut g, &modules, &option_scopes, &mut opt_gens, &req)?;
    // the states list every set, so the ALIAS reads each variable as the model read it
    alias::hold_stored_sets(&g, &req)?;
    // TLC's -view prints each state through the cfg's VIEW instead
    let through = match req["view"].as_bool() == Some(true) {
        true => {
            let name = cfg
                .view
                .as_deref()
                .ok_or_else(|| eyre!("{} names no VIEW", args.cfg.display()))?;
            let def = view_written.ok_or_else(|| eyre!("VIEW {name}: no operator is defined"))?;
            let params = all_params.get(&def.name).cloned().unwrap_or_default();
            Through::View(view::View::new(name, def, &params, &g.vars))
        }
        false => {
            let name = cfg
                .alias
                .as_deref()
                .ok_or_else(|| eyre!("{} names no ALIAS", args.cfg.display()))?;
            Through::Alias(alias::Alias::new(&g, name, &levels).map_err(|m| eyre!(m))?)
        }
    };
    let models = alias::model_values(&g);
    let mut states = Vec::new();
    for s in req["states"]
        .as_array()
        .ok_or(eyre!("no states in {}", input.display()))?
    {
        let s = s.as_object().ok_or(eyre!("a state is not an object"))?;
        if s.len() != g.vars.len() || !g.vars.iter().all(|v| s.contains_key(v)) {
            bail!(
                "a trace state gives the variables {:?}, not the spec's {:?}",
                s.keys().collect::<Vec<_>>(),
                g.vars
            );
        }
        let mut vals = Vec::new();
        for v in &g.vars {
            let text = s[v]
                .as_str()
                .ok_or(eyre!("{v} is not given as TLA+ text"))?;
            vals.push((
                v.clone(),
                alias::parse_value(text, &models).map_err(|m| eyre!("{v}: {m}"))?,
            ));
        }
        states.push(vals);
    }
    let map = |i: usize| -> Result<BTreeMap<String, CV>> {
        Ok(states
            .get(i)
            .ok_or(eyre!("no state {i}"))?
            .iter()
            .cloned()
            .collect())
    };
    // each state as Trace holds it, made once for every step that reads it
    let records: std::rc::Rc<[CV]> = states.iter().map(|s| CV::rec(s.clone())).collect();
    let mut steps = Vec::new();
    for st in req["steps"]
        .as_array()
        .ok_or(eyre!("no steps in {}", input.display()))?
    {
        let ix = |k: usize| -> Result<usize> {
            st.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|i| i as usize)
                .ok_or(eyre!("a step is not [state, next state, first state]"))
        };
        let (cur, next) = (ix(0)?, ix(1)?);
        // TLCExt's Trace is the behavior up to this state, from the first state of its trace
        let first = ix(2).unwrap_or(cur);
        if first > cur || cur >= records.len() {
            bail!("a step's trace starts after its state");
        }
        g.builtins.set_trace(Some(const_eval::Behavior {
            states: records.clone(),
            span: first..cur + 1,
        }));
        // a state the ALIAS cannot be folded on prints its variables, and the rest keep theirs
        // a state's level is its place in its behavior, from the first state of its trace
        let level = |i: usize| i.saturating_sub(first) as i64 + 1;
        let levels = alias::StepLevel {
            cur: level(cur),
            next: level(next),
        };
        let out = match &through {
            Through::Alias(a) => a.step(&g, &map(cur)?, &map(next)?, levels, &states[cur]),
            Through::View(v) => v.step(&g, &states[cur]),
        };
        steps.push(out);
    }
    std::fs::write(
        &args.out,
        serde_json::to_string(&match &through {
            Through::Alias(a) => serde_json::json!({"alias": a.name(), "steps": steps}),
            Through::View(v) => serde_json::json!({"view": v.name(), "steps": steps}),
        })?,
    )?;
    Ok(())
}

/// What `--eval-alias` prints each state through
enum Through<'a> {
    /// The cfg's ALIAS
    Alias(alias::Alias<'a>),
    /// The cfg's VIEW, for TLC's `-view`
    View(view::View),
}

/// Which file a path names, to tell whether two paths name one file before either is written
#[derive(Debug)]
struct FileId {
    /// The file's canonical path when it exists, else its directory's joined with its name,
    /// so `sub/../m.json` and `m.json` compare equal
    path: PathBuf,
    /// The existing file's device and inode, which two hard links to it share though their
    /// paths differ; None for a path with no file yet, which no other path can link to, and
    /// on a platform without inodes
    node: Option<(u64, u64)>,
}

impl PartialEq for FileId {
    fn eq(&self, other: &Self) -> bool {
        match (self.node, other.node) {
            (Some(a), Some(b)) => a == b,
            _ => self.path == other.path,
        }
    }
}

/// Where `p` leads ([`FileId`])
fn file_identity(p: &Path) -> FileId {
    #[cfg(unix)]
    let node = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino()))
    };
    #[cfg(not(unix))]
    let node = None;
    if let Ok(path) = p.canonicalize() {
        return FileId { path, node };
    }
    // follow a dangling symlink so a link pointing at a searched module path (e.g. Naturals.tla)
    // compares equal to that target path
    let resolved;
    let target = match std::fs::read_link(p) {
        Ok(link) => {
            resolved = if link.is_absolute() {
                link
            } else {
                p.parent().map_or(link.clone(), |d| d.join(link))
            };
            resolved.as_path()
        }
        Err(_) => p,
    };
    let dir = match target.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let path = match (dir.canonicalize(), target.file_name()) {
        (Ok(d), Some(name)) => d.join(name),
        _ => std::path::absolute(target).unwrap_or_else(|_| target.to_path_buf()),
    };
    FileId { path, node }
}

/// Removes an output an earlier run left at `p`, if there is one
fn remove_stale(p: &Path) -> Result<()> {
    match std::fs::remove_file(p) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            bail!("remove the stale {}: {e}", p.display())
        }
        _ => Ok(()),
    }
}

/// Refuses outputs that would overwrite an input or each other, each `(flag, path)`
fn distinct_outputs(inputs: &[(&str, &Path)], outputs: &[(&str, &Path)]) -> Result<()> {
    for (i, (flag, path)) in outputs.iter().enumerate() {
        let id = file_identity(path);
        if let Some((other, _)) = inputs
            .iter()
            .chain(&outputs[..i])
            .find(|(_, p)| file_identity(p) == id)
        {
            bail!(
                "{flag} {} is the same file as {other}; give each output its own path",
                path.display()
            );
        }
    }
    Ok(())
}

/// The generator thread's stack. Staging recurses through several frames per nested operator
/// call, so a RECURSIVE operator `stage::MAX_CALL_DEPTH` levels deep needs far more than the
/// main thread's 8 MiB; the pages are only reserved until touched
pub(crate) const GEN_STACK: usize = 1 << 30;

/// Every file the command line names to read, each `(flag, path)`: SPEC, CFG, the
/// `--io-replay` record and an evaluation's request
fn inputs(args: &Args) -> Vec<(&'static str, &Path)> {
    let read = [
        ("--io-replay", &args.io_replay),
        ("--explain-error", &args.explain_error),
        ("--eval-postcondition", &args.eval_postcondition),
        ("--eval-alias", &args.eval_alias),
    ];
    let mut inputs: Vec<(&str, &Path)> = vec![("SPEC", &args.spec), ("CFG", &args.cfg)];
    inputs.extend(
        read.into_iter()
            .filter_map(|(flag, p)| Some((flag, p.as_deref()?))),
    );
    inputs
}

/// All resolved on-disk imported modules for `args.spec` when at least one checked path
/// already exists on disk (a nonexistent output path cannot alias an existing module file)
fn existing_module_inputs(args: &Args, paths: &[&Path]) -> Vec<PathBuf> {
    if !paths.iter().any(|p| std::fs::symlink_metadata(p).is_ok()) {
        return Vec::new();
    }
    warpspec_syntax::resolved_paths(&args.spec, &spec_library(args))
}

/// Refuses a run, a generation or an evaluation after the check, whose outputs would
/// overwrite one of its [`inputs`], any resolved imported module, or each other
fn refuse_shared_outputs(args: &Args) -> Result<()> {
    with_outputs(args, |outputs| {
        let paths: Vec<&Path> = outputs.iter().map(|(_, p)| *p).collect();
        let modules = existing_module_inputs(args, &paths);
        let mut all_inputs = inputs(args);
        all_inputs.extend(modules.iter().map(|p| ("imported module", p.as_path())));
        distinct_outputs(&all_inputs, outputs)
    })
}

/// All module search-path locations for `args.spec` that `--meta-out` could either overwrite
/// or shadow by creating a new `.tla` file before the loader runs
fn meta_module_inputs(args: &Args, meta: &Path) -> Vec<PathBuf> {
    let exists = std::fs::symlink_metadata(meta).is_ok();
    let is_tla = meta
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tla"));
    if !exists && !is_tla {
        return Vec::new();
    }
    warpspec_syntax::searched_paths_with(&args.spec, &spec_library(args), !args.no_generate_spec_te)
}

/// Refuses a `--meta-out` that is the same file as an input, an imported module (or a search
/// path where creating it would shadow an imported module), or another output: the record is
/// opened first, so warpspec reads it even from a run that crashes, and opening it replaces
/// or creates the file before the loader runs
fn refuse_shared_meta(args: &Args, meta: &Path) -> Result<()> {
    let modules = meta_module_inputs(args, meta);
    with_outputs(args, |outputs| {
        let mut others = inputs(args);
        others.extend(modules.iter().map(|p| ("imported module", p.as_path())));
        others.extend_from_slice(outputs);
        distinct_outputs(&others, &[("--meta-out", meta)])
    })
}

/// `f` of every output the command line names, each `(flag, path)`
fn with_outputs<R>(args: &Args, f: impl FnOnce(&[(&str, &Path)]) -> R) -> R {
    let lowerings = lowerings(args);
    // a lowering writes its metadata beside its code
    let metas: Vec<PathBuf> = lowerings
        .iter()
        .map(|(_, p)| p.with_extension("json"))
        .collect();
    let mut outputs: Vec<(&str, &Path)> = vec![("OUT", args.out.as_path())];
    for ((target, code), meta) in lowerings.iter().zip(&metas) {
        let (flag, of_meta) = match target {
            Target::Gpu(Dialect::Msl) => ("--emit-msl", "--emit-msl's metadata"),
            Target::Gpu(Dialect::Cuda) => ("--emit-cuda", "--emit-cuda's metadata"),
            Target::Cpu => ("--emit-lir", "--emit-lir's metadata"),
        };
        outputs.extend([(flag, code.as_path()), (of_meta, meta.as_path())]);
    }
    outputs.extend(
        args.gpu_eligibility
            .as_deref()
            .map(|p| ("--gpu-eligibility", p)),
    );
    outputs.extend(args.io_record.as_deref().map(|p| ("--io-record", p)));
    f(&outputs)
}

/// Function that executes an external `IOExec` child process and captures its output
pub type ProcessRunner = fn(&mut std::process::Command) -> std::io::Result<std::process::Output>;

static PROCESS_RUNNER: std::sync::OnceLock<ProcessRunner> = std::sync::OnceLock::new();

/// Registers the process runner `IOExec` uses to spawn external commands, such as the CLI's
/// tracked process-group runner so `SIGTERM`/`SIGINT` kills `IOExec` children cleanly
pub fn set_process_runner(runner: ProcessRunner) {
    let _ = PROCESS_RUNNER.set(runner);
}

/// Runs an external `IOExec` command through the registered runner, or `Command::output`
pub(crate) fn run_external_command(
    cmd: &mut std::process::Command,
) -> std::io::Result<std::process::Output> {
    match PROCESS_RUNNER.get() {
        Some(runner) => runner(cmd),
        None => cmd.output(),
    }
}

/// Outcome of an in-process generator run (`run_in_process`)
#[derive(Debug)]
pub struct RunOutput {
    /// Exit status: `None` on success, `Some(code)` on failure (TLC's exit code for a
    /// [`Rejected`] spec/cfg/init error, or `1` otherwise)
    pub exit_code: Option<i32>,
    /// Typed metadata recorded by the run, matching `--meta-out`
    pub meta: warpspec_trace::gen_meta::GenMeta,
    /// Protocol and diagnostic text that CLI mode writes to stderr
    pub stderr: String,
}

/// Converts a generator error into the typed failure and optional hint written into `GenMeta`
fn to_failure(e: &color_eyre::Report) -> (GenFailure, Option<GenHint>) {
    if let Some(r) = e.downcast_ref::<Rejected>() {
        return (r.failure(), None);
    }
    if let Some(h) = e.downcast_ref::<Hinted>() {
        return (GenFailure::Other(cv::unmarked(&h.message)), Some(h.hint));
    }
    (GenFailure::Other(cv::unmarked(&format!("{e:#}"))), None)
}

/// Runs the generator in-process on a fresh `GEN_STACK` worker thread from `argv` (whose
/// element 0 is the program name), returning its exit code, typed [`GenMeta`], and captured
/// protocol lines without writing to stderr or spawning a subprocess
pub fn run_in_process<I, T>(argv: I) -> RunOutput
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let args = match Args::try_parse_from(argv) {
        Ok(args) => args,
        Err(e) => {
            let msg = e.to_string();
            return RunOutput {
                exit_code: if e.use_stderr() { Some(1) } else { None },
                meta: warpspec_trace::gen_meta::GenMeta {
                    finished: true,
                    failure: e.use_stderr().then(|| GenFailure::Other(msg.clone())),
                    generator_id: meta::identity(),
                    ..warpspec_trace::gen_meta::GenMeta::started()
                },
                stderr: msg,
            };
        }
    };
    let worker = std::thread::Builder::new()
        .name("warpspec-gen".into())
        .stack_size(GEN_STACK)
        .spawn(move || {
            meta::enter_in_process();
            let out = dispatch_on_worker(args);
            let (exit_code, failure, err_line) = match &out {
                Ok(()) => (None, None, None),
                Err(e) => {
                    let code = e.downcast_ref::<Rejected>().map_or(1, Rejected::exit_code);
                    (
                        Some(code),
                        Some(to_failure(e)),
                        Some(format!("Error: {e:?}\n")),
                    )
                }
            };
            let (meta, mut stderr) = meta::leave_in_process(failure);
            if let Some(line) = err_line {
                stderr.push_str(&line);
            }
            RunOutput {
                exit_code,
                meta,
                stderr,
            }
        });
    match worker {
        Ok(handle) => match handle.join() {
            Ok(out) => out,
            Err(panic) => {
                let msg = panic
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "generator thread panicked".to_string());
                RunOutput {
                    exit_code: Some(1),
                    meta: warpspec_trace::gen_meta::GenMeta {
                        finished: false,
                        failure: Some(GenFailure::Other(msg.clone())),
                        generator_id: meta::identity(),
                        ..warpspec_trace::gen_meta::GenMeta::started()
                    },
                    stderr: format!("{msg}\n"),
                }
            }
        },
        Err(e) => {
            let msg = format!("spawn generator thread: {e}");
            RunOutput {
                exit_code: Some(1),
                meta: warpspec_trace::gen_meta::GenMeta {
                    finished: true,
                    failure: Some(GenFailure::Other(msg.clone())),
                    generator_id: meta::identity(),
                    ..warpspec_trace::gen_meta::GenMeta::started()
                },
                stderr: format!("{msg}\n"),
            }
        }
    }
}

/// Runs the generator CLI from `argv` (whose element 0 is the program name), printing
/// protocol lines and diagnostics to stderr and writing `--meta-out` when requested
pub fn run_cli<I, T>(argv: I) -> std::process::ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let args = match Args::try_parse_from(argv) {
        Ok(args) => args,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() {
                std::process::ExitCode::from(2)
            } else {
                std::process::ExitCode::SUCCESS
            };
        }
    };
    // first, so warpspec reads the contract even from a run that crashes
    if let Some(p) = &args.meta_out
        && let Err(e) = refuse_shared_meta(&args, p).and_then(|()| meta::write_started(p))
    {
        eprintln!("Error: {e:?}");
        return std::process::ExitCode::from(1);
    }
    let meta_out = args.meta_out.clone();
    let worker = match std::thread::Builder::new()
        .name("warpspec-gen".into())
        .stack_size(GEN_STACK)
        .spawn(move || {
            meta::enter_cli(meta_out);
            let out = dispatch_on_worker(args);
            let failure = out.as_ref().err().map(to_failure);
            let finish = meta::leave_cli(failure);
            (out, finish)
        }) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Error: spawn generator thread: {e}");
            return std::process::ExitCode::from(1);
        }
    };
    let (out, finish) = match worker.join() {
        Ok(r) => r,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    if let Err(e) = finish {
        eprintln!("Error: {e:?}");
        return std::process::ExitCode::from(1);
    }
    match out {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e:?}");
            let code = e
                .downcast_ref::<Rejected>()
                .map_or(1, |r| u8::try_from(r.exit_code()).unwrap_or(1));
            std::process::ExitCode::from(code)
        }
    }
}

/// Checks the command line's outputs, then dispatches on the current `GEN_STACK` worker thread
fn dispatch_on_worker(mut args: Args) -> Result<()> {
    // TLC's integers are 32-bit, so an open side gets as many bits, clamped to TLC's range
    if args.tlc_ints {
        args.int_bits = Some(32);
    }
    // the same check for a generation and each evaluation after the check, so none of them
    // writes over what it reads, its --io-replay record or imported modules included
    refuse_shared_outputs(&args)?;
    if let Some(input) = &args.explain_error {
        return explain::explain_error(&args, input);
    }
    if let Some(input) = &args.eval_postcondition {
        return postcondition::evaluate(&args, input);
    }
    if let Some(input) = &args.eval_alias {
        return eval_alias(&args, input);
    }
    let lowerings = lowerings(&args);
    // the file lists one backend's blockers, so it cannot say which of two lowerings refused
    if args.gpu_eligibility.is_some() && lowerings.len() > 1 {
        bail!(
            "--gpu-eligibility lists one backend's blockers; pass one of --emit-msl, --emit-cuda and --emit-lir"
        );
    }
    run(&args)
}

/// Parses `--emit-lir`'s path, which must end in .lir: the JIT finds the IR by swapping the
/// description's .json for .lir, so IR written under another extension would never be read
fn lir_path(s: &str) -> std::result::Result<PathBuf, String> {
    let p = PathBuf::from(s);
    match p.extension() {
        Some(e) if e == "lir" => Ok(p),
        _ => Err(format!(
            "{s} does not end in .lir, where the JIT looks for the IR beside its .json description"
        )),
    }
}

/// What a lowering is for: a GPU backend's dialect, or the CPU runner's JIT
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    Gpu(Dialect),
    Cpu,
}

impl Target {
    /// The backend that runs the lowering, as notes name it
    fn backend(self) -> &'static str {
        match self {
            Target::Gpu(d) => d.backend(),
            Target::Cpu => "zero-rustc CPU",
        }
    }
}

/// Each lowering asked for, with the path its code or IR goes to
fn lowerings(args: &Args) -> Vec<(Target, &PathBuf)> {
    [
        (Target::Gpu(Dialect::Msl), &args.emit_msl),
        (Target::Gpu(Dialect::Cuda), &args.emit_cuda),
        (Target::Cpu, &args.emit_lir),
    ]
    .into_iter()
    .filter_map(|(d, p)| p.as_ref().map(|p| (d, p)))
    .collect()
}

fn run(args: &Args) -> Result<()> {
    let lowerings = lowerings(args);
    let (model, report, src) = generate_nullable(args).map_err(|e| {
        // TLC printed and wrote what the constants did before the ASSUME that failed
        let io = const_eval::failed_io();
        if let Some(io) = &io {
            if !args.no_effects {
                for line in &io.printed {
                    meta::print(line);
                }
            }
            if let Err(w) = perform_effects(args, io) {
                meta::note(format!("{w}"));
            }
        }
        report_effects(io.as_ref());
        // a refusal of an operator TLC evaluates for each state says where the spec calls it;
        // preserve typed error wrappers such as `OverLimit`
        if e.downcast_ref::<compile::OverLimit>().is_none() {
            let msg = format!("{e:#}");
            if let Some(at) =
                const_eval::refused_call(&msg).and_then(|op| locate::call_site(&args.spec, &op))
            {
                return eyre!("{msg} (at {at})");
            }
            // recursion the generator cannot stage says where the operator is defined
            if let Some(at) = const_eval::refused_recursion(&msg)
                .and_then(|op| locate::Source::read(&args.spec)?.definition(&op))
            {
                return eyre!("{msg} (defined at {at})");
            }
        }
        e
    })?;
    // before the writes and the size check, either of which may fail the run
    report_effects(Some(&report.io));
    // TLC prints and writes these before its search, once, so only the final round of
    // `generate` does
    perform_effects(args, &report.io)?;
    let limits = args.code_limits();
    if limits.classify(src.len()) == CodeSize::TooLarge
        && let Some(limit) = limits.hard
    {
        let msg = too_large(src.len(), limit, model.live.on());
        if model.live.on() {
            return Err(hinted(GenHint::SkipLiveness, msg));
        }
        bail!("{msg}");
    }
    std::fs::write(&args.out, &src)?;
    // how the written model reads its variables' sets, which the evaluations after the check
    // read a printed state through
    meta::stored_sets(&model.stored_sets);
    let spec_src = locate::Source::read(&args.spec);
    let name = args
        .out
        .file_stem()
        .map_or_else(|| "model".into(), |s| s.to_string_lossy());
    // each lowering's own blockers: what it refused or, when it lowered the model, the
    // PROPERTIES whose liveness pass that backend cannot run
    let mut refused: Vec<(Target, Vec<Blocker>)> = Vec::new();
    let described = (!lowerings.is_empty()).then(|| layout::describe(&model));
    let held = gpu::interned(&model, spec_src.as_ref());
    for (target, path) in &lowerings {
        // a caller that loads the paths must not find an earlier model's code there
        let stale = || -> Result<()> {
            for p in [path.to_path_buf(), path.with_extension("json")] {
                remove_stale(&p)?;
            }
            Ok(())
        };
        // every reason the target refuses the model before lowering it, in this order, so a
        // report lists them all rather than the first; a GPU kernel has no arena to read
        // handles from, so nothing lowers there, and the CPU lowering refuses through
        // `layout::describe`
        let mut before: Vec<Blocker> = Vec::new();
        if let Target::Gpu(dialect) = target {
            before.extend(held.iter().cloned());
            // TLC's runtime operators run on the CPU only, the JIT among the lowered backends
            if let Some(r) = &model.rt {
                before.extend(rt::blockers(&r.ops, &args.spec, dialect.backend()));
            }
        }
        // only the Rust model checks PROPERTIES on TLC's graph of views
        before.extend(gpu::view_properties(&model, spec_src.as_ref(), *target));
        // only the CPU runners detect safety-temporal accepting sinks mid-BFS as TLC does
        before.extend(gpu::safety_temporal_properties(
            &model,
            spec_src.as_ref(),
            *target,
        ));
        if let Target::Gpu(_) = target {
            before.extend(gpu::init_raises(&model));
            before.extend(gpu::asserts(&model));
            before.extend(gpu::raises_generated(&model));
        }
        if !before.is_empty() {
            stale()?;
            refused.push((*target, before));
            continue;
        }
        let described = described.as_ref().expect("described for every lowering");
        let blockers = match target {
            Target::Gpu(dialect) => lower_gpu(
                &src,
                &name,
                *dialect,
                path,
                described,
                &model,
                spec_src.as_ref(),
            )?,
            Target::Cpu => lower_cpu(&src, &name, path, described, &model, spec_src.as_ref())?,
        };
        refused.push((*target, blockers));
    }
    match &args.gpu_eligibility {
        Some(path) => {
            let mut blockers: Vec<Blocker> = refused.into_iter().flat_map(|(_, bs)| bs).collect();
            // with no lowering the backend is cuda-oxide, which has no liveness pass and, as
            // built, checks no pruned state
            if lowerings.is_empty() {
                blockers = held.clone();
                blockers.extend(gpu::liveness(
                    &model,
                    spec_src.as_ref(),
                    gpu::NoPass::Gpu(&LiveOff::Backend, "CUDA"),
                ));
                blockers.extend(gpu::oxide_pruned_checks(&model, spec_src.as_ref()));
                blockers.extend(gpu::asserts(&model));
                blockers.extend(gpu::raises_generated(&model));
                blockers.extend(gpu::init_raises(&model));
                if let Some(r) = &model.rt {
                    blockers.extend(rt::blockers(&r.ops, &args.spec, "CUDA"));
                }
            }
            std::fs::write(
                path,
                serde_json::to_string(&serde_json::json!({ "blockers": blockers }))?,
            )?
        }
        None => {
            for (target, bs) in &refused {
                for b in bs {
                    meta::note(format!(
                        "the {} backend cannot check this model: {b}; {}",
                        target.backend(),
                        b.hint
                    ));
                }
            }
        }
    }
    // each overflow site a slot's `build` may leave in t[0], which a run that stops on an
    // overflow reports and `warpspec check` reads to widen the encoding
    meta::sites(
        model
            .sites
            .iter()
            .enumerate()
            .map(|(i, site)| MetaSite {
                id: i as u64 + 1,
                kind: site.why.kind(),
                at: site.at.clone(),
                detail: site.detail.clone(),
            })
            .collect(),
    );
    meta::summary(
        &args.out,
        Summary {
            words: model.layout.words as u64,
            slots: model.slots.len() as u64,
            initial_states: model.init.len() as u64,
            deadlock: model.check_deadlock,
            liveness_checks: model.live.checks.len() as u64,
        },
    );
    if model.no_next_action {
        meta::no_next_action();
    }
    for n in &report.notes {
        meta::note(n.clone());
    }
    if let Some(u) = &model.live.under_symmetry {
        meta::symmetry_liveness(u);
    }
    if !args.no_effects {
        for line in &report.io.printed {
            meta::print(line);
        }
    }
    meta::actions(&report.actions);
    Ok(())
}

/// Writes the GPU lowering of the generated Rust `src` to `dialect` at `path`, its metadata
/// and the state layout `described` beside it as .json, and gives its blockers: what the
/// lowering refused or, when it lowered the model, the PROPERTIES whose liveness pass that
/// backend cannot run
fn lower_gpu(
    src: &str,
    name: &str,
    dialect: Dialect,
    path: &Path,
    described: &std::result::Result<warpspec_trace::Layout, String>,
    model: &Model,
    spec_src: Option<&locate::Source>,
) -> Result<Vec<Blocker>> {
    // a model the lowering refuses still checks on the CPU, and the blockers say why
    match warpspec_lir::lower_model(src, name, dialect) {
        Ok(low) => {
            std::fs::write(path, &low.code)?;
            let mut meta = serde_json::to_value(&low.meta)?;
            // the state layout rides along, so a GPU backend decodes a counterexample without
            // compiling the Rust model's decoders; one the decoder cannot describe costs only
            // the GPU trace, never the GPU search
            match described
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|l| serde_json::to_value(l).map_err(|e| e.to_string()))
            {
                Ok(l) => meta["layout"] = l,
                Err(e) => meta["layout_error"] = e.into(),
            }
            std::fs::write(path.with_extension("json"), serde_json::to_string(&meta)?)?;
            Ok(low.live_off.as_ref().map_or_else(Vec::new, |off| {
                gpu::liveness(model, spec_src, gpu::NoPass::Gpu(off, dialect.backend()))
            }))
        }
        Err(b) => {
            // a caller that loads the paths must not find an earlier model's code there
            for p in [path.to_path_buf(), path.with_extension("json")] {
                remove_stale(&p)?;
            }
            Ok(gpu::lowering(dialect.backend(), b, model, spec_src))
        }
    }
}

/// Writes the CPU lowering of the generated Rust `src` at `path`: its IR there, which only
/// saves the JIT a lowering (with its liveness atoms and its checks of pruned states), and its metadata and the state layout `described` beside it as
/// .json, which the JIT reads for everything but the code; gives its blockers, which send the
/// model to the rustc runner
fn lower_cpu(
    src: &str,
    name: &str,
    path: &Path,
    described: &std::result::Result<warpspec_trace::Layout, String>,
    model: &Model,
    spec_src: Option<&locate::Source>,
) -> Result<Vec<Blocker>> {
    let meta_path = path.with_extension("json");
    // the drivers decode counterexample states by the layout, so the CPU needs one
    let lowered = described
        .as_ref()
        .map_err(|e| {
            Blocker::new(
                Kind::UnsupportedConstruct,
                format!("the state layout cannot be described for the CPU runner's decoder: {e}"),
                "none in the spec: report it with the spec",
            )
        })
        .and_then(|layout| {
            let low = warpspec_lir::lower_cpu(src, name)?;
            if layout.words() != low.meta.words {
                return Err(Blocker::new(
                    Kind::UnsupportedConstruct,
                    format!(
                        "a {}-word state layout for {}-word states",
                        layout.words(),
                        low.meta.words
                    ),
                    "none in the spec: report it with the spec",
                ));
            }
            Ok((low, layout))
        });
    match lowered {
        Ok((low, layout)) => {
            // the JIT runs a model that checks pruned states with those checks, which the
            // lowering above leaves out; a module the file cannot hold, or a lowering with the
            // checks that fails, leaves none, and the JIT lowers the Rust model itself
            let checking;
            let module = if low.module.meta.pruned_checks {
                checking = warpspec_lir::rust::lower_checking_pruned(src).ok();
                checking.as_ref()
            } else {
                Some(&low.module)
            };
            // optimized here once, so the JIT compiles it without optimizing on each check
            let module = module.map(warpspec_lir::opt::optimize_lowered);
            match module.and_then(|m| warpspec_lir::wire::to_string(&m, src)) {
                Some(text) => std::fs::write(path, text)?,
                None => remove_stale(path)?,
            }
            let mut meta = serde_json::to_value(&low.meta)?;
            meta["layout"] = serde_json::to_value(layout)?;
            std::fs::write(&meta_path, serde_json::to_string(&meta)?)?;
            Ok(Vec::new())
        }
        Err(b) => {
            // a caller that loads the paths must not find an earlier model's lowering there
            for p in [path, meta_path.as_path()] {
                remove_stale(p)?;
            }
            // liveness atoms the lowering cannot translate keep the model off the JIT, said
            // once per PROPERTY; any other refusal stands alone, since the liveness
            // PROPERTIES would not lift it
            Ok(if b.kind == Kind::Liveness {
                gpu::liveness(model, spec_src, gpu::NoPass::Cpu(&b.reason))
            } else {
                gpu::lowering(Target::Cpu.backend(), b, model, spec_src)
            })
        }
    }
}
