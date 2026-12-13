//! The Metal backend on Apple silicon: the generator lowers the model to MSL
//! (`--emit-msl`), and warpspec-metal compiles and searches it in this process, so a check
//! needs neither rustc nor a toolchain beyond the OS
//!
//! The search reports through the runner's own formats (its JSON summary, and a
//! `checker error:` message on a stop), so `outcome::parse_runner` ranks a Metal result
//! exactly as it ranks a CPU or CUDA one. A stop on a failed invariant, a deadlock or a
//! successor that overflowed is traced on the GPU too (`warpspec_metal::trace`), and its
//! states are decoded with the layout the generator wrote beside the MSL, so a counterexample
//! needs no rustc either; one that ends at a state the CONSTRAINT pruned decodes that state
//! from its parent with the generated decoders (`warpspec_lir::pruned`)
//!
//! `--compact` and `--spill` run the compact search (`warpspec_metal::compact`), which keeps
//! the visited set in a compact set and, with `--spill`, spills it and the frontier to host
//! memory and files; its counterexamples come from the same GPU trace search
//!
//! `--simulate` walks random behaviors with msl/sim.metal (`warpspec_metal::sim`) instead of
//! searching; a failing behavior is walked again alone on the GPU, and the trace kernels name
//! each step's action, so its counterexample needs no rustc either
//!
//! A model whose PROPERTIES need the liveness pass runs the plain search first, which sizes
//! the liveness pass's recording (`warpspec_metal::live`); a lasso it finds is rendered on the
//! GPU too, each step's action found by the trace kernels

use std::path::Path;

use serde_json::json;
use warpspec_metal::bfs::{
    self, ERR_DEADLOCK, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INVARIANT, ERR_TABLE_FULL,
    MAX_FRONTIER, MAX_SLOTS_LOG2, MIN_SLOTS_LOG2, Options,
};
use warpspec_metal::compact::{self, Full, Limit, MAX_CANDS, SpillOptions};
use warpspec_metal::live;
use warpspec_metal::runtime::{AllocError, ArchiveUse, CompileError, Gpu as MetalGpu};
use warpspec_metal::sim::{CHUNK, Options as SimOptions, Simulator};
use warpspec_metal::trace::Tracer;
use warpspec_metal::{Liveness, Model, ModelMeta};
use warpspec_trace::{DEFAULT_LIMIT, Failure, Rendered};

use warpspec_lir::gpu::{Blocker, Kind, SubjectKind};

use crate::backend::{Backend, no_gpu_env};
use crate::check::{CheckOptions, describe, note_to};
use crate::eligibility::{Gpu, off_gpu};
use crate::gpu_sim::{self, Cause, Ended, InitAt, Walked};
use crate::gpu_trace::{self, NoTrace, TraceLayout, take_layout};
use crate::outcome::{Stop, StopKind, Verdict, parse_runner};
use crate::report::Draft;
use crate::runner::{Simulate, Spill};

/// The table a search starts with when `--slots` leaves it out: 2^22 slots (32 MiB), which
/// grows whenever it is half full. A small model then never allocates or clears
/// more than it needs
const START_SLOTS_LOG2: u32 = 22;
/// Threads per threadgroup
const GROUP: usize = 256;

/// The Metal device's name, or why there is none
pub fn detect() -> Result<String, Blocker> {
    // WARPSPEC_NO_GPU forces the CPU, as it does for CUDA
    if let Some(b) = no_gpu_env() {
        return Err(b);
    }
    MetalGpu::new().map(|g| g.name()).map_err(|e| {
        Blocker::new(
            Kind::Device,
            format!("no Metal device ({e})"),
            "Metal checks need Apple silicon and macOS 15 or later",
        )
    })
}

/// What keeps the model's liveness pass off Metal before anything compiles; a flag the pass
/// cannot run under stops the check
pub fn liveness_refusal(opts: &CheckOptions, meta: &ModelMeta) -> Result<Option<Blocker>, Stop> {
    match &meta.liveness {
        // the generator's eligibility names each PROPERTY this blocks, so only metadata from
        // another generator gets here
        Some(Liveness::Unsupported(why)) => Ok(Some(Blocker::new(
            Kind::Liveness,
            format!(
                "the cfg's PROPERTIES need the liveness pass, which the Metal backend cannot run for this model: {why}"
            ),
            "rerun with --skip-liveness to check safety on the GPU, leaving the liveness PROPERTIES unchecked",
        ))),
        // the CPU runner refuses this too, so the CPU is no way out
        Some(Liveness::Lowered(_)) if opts.compact.is_some() => {
            let why = crate::capability::support(
                crate::capability::Engine::Metal,
                warpspec_abi::check_order::CheckMode::Bfs,
                crate::capability::StorageMode::Compact,
                crate::capability::SpecFeature::Liveness,
            )
            .refused()
            .expect("compact refuses liveness");
            Err(Stop::new(StopKind::Usage, why).with_hint(
                "pass --skip-liveness to check safety only under --compact, or drop --compact and --spill to check the PROPERTIES",
            ))
        }
        _ => Ok(None),
    }
}

/// The lowered model the generator wrote to `msl`, with how its states decode, from its
/// metadata beside it as .json; the generator writes them only for a model its GPU
/// eligibility leaves on Metal
pub fn load(msl: &Path) -> Result<(Model, TraceLayout), Stop> {
    let read = |p: &Path| {
        std::fs::read_to_string(p).map_err(|e| {
            Stop::new(
                StopKind::Generation,
                format!("read the MSL model {}: {e}", p.display()),
            )
        })
    };
    let bad_meta = |why: String| {
        Stop::new(
            StopKind::Generation,
            format!("the MSL model's metadata: {why}"),
        )
    };
    let mut json: serde_json::Value = serde_json::from_str(&read(&msl.with_extension("json"))?)
        .map_err(|e| bad_meta(e.to_string()))?;
    let words = json["words"].as_u64().unwrap_or(0) as usize;
    let layout = take_layout(&mut json, words).map_err(bad_meta)?;
    // through `parse`, which reads an older generator's metadata too
    let meta = ModelMeta::parse(json).map_err(|e| bad_meta(e.to_string()))?;
    let w = meta.words;
    // the kernels and the trace index states by these, so nothing past here re-checks them
    let wrong = if w == 0 {
        Some(format!("{w}-word states"))
    } else if !meta.init.len().is_multiple_of(w) {
        Some(format!(
            "{} words of initial states, not whole {w}-word states",
            meta.init.len()
        ))
    } else {
        None
    };
    if let Some(wrong) = wrong {
        return Err(bad_meta(wrong));
    }
    let model = Model {
        meta,
        msl: read(msl)?,
        defines: Vec::new(),
        pipeline_cache: None,
    };
    Ok((model, layout))
}

/// A finished Metal search, in the runner's output formats
pub struct Ran {
    pub success: bool,
    /// The JSON summary line, when the search finished
    pub stdout: String,
    /// `Error: checker error: ...` when it stopped
    pub stderr: String,
    /// Why the search stopped, when the kernels stopped it
    pub stop: Option<warpspec_metal::Stop>,
    pub compile_s: f64,
    /// Setup and search
    pub run_s: f64,
    /// Restarts with a larger frontier
    pub notes: Vec<String>,
    /// The liveness pass's counterexample, when a temporal property failed
    pub lasso: Option<warpspec_trace::Lasso>,
    /// The initial state, in Init's order, on which a PROPERTY's initial predicate is false,
    /// when one is
    pub initial_violation: Option<warpspec_lir::meta::InitItem>,
    /// TLC's counts when an error stopped the search inside Init
    pub stopped_bfs: Option<crate::outcome::BfsTotals>,
}

impl Ran {
    /// A run that has done nothing yet
    fn new() -> Self {
        Ran {
            success: false,
            stdout: String::new(),
            stderr: String::new(),
            stop: None,
            compile_s: 0.0,
            run_s: 0.0,
            notes: Vec::new(),
            lasso: None,
            initial_violation: None,
            stopped_bfs: None,
        }
    }
}

/// What a plain Metal search leaves for the check
pub enum Searched {
    Ran(Ran),
    /// The liveness pass cannot decide this model on Metal, for the reason the blocker gives
    Cpu(Blocker),
}

/// The capacity blocker for a `--frontier` past the most states the plain search's kernels
/// count, whatever memory the GPU has
fn frontier_too_large(f: u64) -> Option<Blocker> {
    (f > MAX_FRONTIER).then(|| {
        Blocker::new(
            Kind::Capacity,
            format!("--frontier {f}: the Metal frontier holds at most 2^32 - 1 states"),
            "lower --frontier to 2^32 - 1 or less",
        )
        .about(SubjectKind::Flag, "--frontier")
    })
}

/// Compiles `model` and, unless `compile_only`, searches it; `slots` and `frontier` as the
/// flags give them. Without `--slots` the table starts small and grows in place as far as
/// Metal's working set allows; without `--frontier` a frontier that fills restarts the
/// search with fourfold buffers. A model with lowered liveness checks then runs the liveness
/// pass, sized by that search
pub fn run(
    model: &Model,
    slots: Option<u64>,
    frontier: Option<u64>,
    levels: bool,
    compile_only: bool,
    dense: bool,
) -> Result<Searched, Stop> {
    let gpu = MetalGpu::new().map_err(|e| Stop::new(StopKind::GpuUnavailable, format!("{e:#}")))?;
    let mut ran = Ran::new();
    if compile_only {
        let src = match model.live_meta() {
            Some(_) => model.live_source(),
            None => model.source(),
        };
        let lib = gpu
            .compile(&src)
            .map_err(|e| Stop::new(StopKind::Build, format!("{e:#}")))?;
        ran.success = true;
        ran.compile_s = lib.compile_s;
        return Ok(Searched::Ran(ran));
    }
    let init = model.init_states() as u64;
    // a frontier smaller than Init stops the safety search before it starts, so it sizes no
    // liveness pass, and the CPU may find a failure TLC reports before Init's capacity error
    if model.live_meta().is_some()
        && let Some(f) = frontier
        && init > f
    {
        return Ok(Searched::Cpu(
            Blocker::new(
                Kind::Capacity,
                format!(
                    "--frontier {f}: the safety search that sizes the Metal liveness pass cannot start, as Init has {init} states"
                ),
                format!("raise --frontier to {init} or more, or leave it out so it grows"),
            )
            .about(SubjectKind::Flag, "--frontier"),
        ));
    }
    let Some((out, cap)) = safety(&gpu, model, slots, frontier, levels, dense, &mut ran)? else {
        return Ok(Searched::Ran(ran));
    };
    if model.meta.view_actions().is_none() && model.live_meta().is_some() {
        return live(model, &out, slots, frontier, ran);
    }
    if let Some(stop) = out.stop {
        ran.stdout = crate::outcome::gpu_stop_record(&model.meta, &stop).to_string();
        ran.stderr = format!("Error: {}", model.meta.stop_message(&stop));
        ran.stopped_bfs = crate::outcome::BfsTotals::of_stop(&model.meta, &stop);
        ran.stop = Some(stop);
        return Ok(Searched::Ran(ran));
    }

    let t = out.totals;
    let secs = out.seconds.max(1e-9);
    let summary = json!({
        "spec": model.meta.name, "mode": "metal", "generated_model": true,
        "state_bytes": 8 * model.meta.words as u64, "init": t.init,
        "init_generated": model.meta.init_generated, "distinct": t.distinct,
        "generated_all": t.gen_all, "generated_in_model": t.gen_in,
        "depth": t.depth, "widest_level": t.widest, "seconds": out.seconds,
        "distinct_per_s": t.distinct as f64 / secs, "generated_per_s": t.gen_all as f64 / secs,
        "extra": {
            "device": out.device, "slots": 1u64 << out.slots_log2, "frontier": cap,
            // the bitmap takes the table's buffer, whose smallest size may pass the key's bits
            "dense": out.dense.map(|k| json!({"bits": k.bits(), "bytes": 8u64 << out.slots_log2})),
            "table_grows": out.grows,
            "compile_s": out.compile_s, "setup_s": out.setup_s, "gpu_s": out.gpu_s,
            "levels": out.per_level,
        },
    });
    ran.success = true;
    ran.stdout = summary.to_string();
    Ok(Searched::Ran(ran))
}

/// The plain search, restarted with fourfold frontiers while one fills and `--frontier`
/// leaves them free: its last outcome and frontier size, or None when Metal failed, with the
/// runner's error in `ran.stderr`
fn safety(
    gpu: &MetalGpu,
    model: &Model,
    slots: Option<u64>,
    frontier: Option<u64>,
    levels: bool,
    dense: bool,
    ran: &mut Ran,
) -> Result<Option<(bfs::Outcome, u64)>, Stop> {
    let state_bytes = 8 * model.meta.words as u64;

    let fixed = match slots {
        // the table is a power of two; a count between two is rounded up
        Some(s) => {
            // past u64's last power of two is past any table too
            let k = s
                .checked_next_power_of_two()
                .map_or(64, u64::trailing_zeros)
                .max(MIN_SLOTS_LOG2);
            if k > MAX_SLOTS_LOG2 {
                return Err(Stop::new(
                    StopKind::Capacity,
                    format!("--slots: the Metal table holds at most 2^{MAX_SLOTS_LOG2} slots"),
                )
                .with_hint(format!("lower --slots to 2^{MAX_SLOTS_LOG2} or less")));
            }
            Some(k)
        }
        None => None,
    };
    if let Some(b) = frontier.and_then(frontier_too_large) {
        return Err(Stop::new(StopKind::Capacity, b.reason).with_hint(b.hint));
    }
    // the two frontiers take at most half the working set and a buffer each, so a wide
    // state starts with fewer states a frontier, which a full frontier quadruples below
    let budget = (gpu.working_set() / 2).min(2 * gpu.max_buffer() as u64);
    let mut cap = frontier.unwrap_or_else(|| model.meta.default_frontier(budget));
    // a growing table briefly holds the old table beside the new one, at most half its size
    let fits = |k: u32, cap: u64| {
        let table = 8u64 << k;
        let buf = cap.saturating_mul(state_bytes);
        let peak = if fixed.is_some() {
            table
        } else {
            table + table / 2
        };
        k <= MAX_SLOTS_LOG2
            && cap <= MAX_FRONTIER
            && table <= gpu.max_buffer() as u64
            && buf <= gpu.max_buffer() as u64
            && peak.saturating_add(buf.saturating_mul(2)) <= gpu.working_set()
    };
    let k = fixed.unwrap_or(START_SLOTS_LOG2);
    if !fits(k, cap) {
        return Err(Stop::new(
            StopKind::Capacity,
            format!(
                "a 2^{k}-slot table and two {cap}-state frontiers exceed the GPU's {} GiB working set",
                gpu.working_set() >> 30
            ),
        )
        .with_hint("lower --slots or --frontier"));
    }

    loop {
        let max_k = match fixed {
            Some(k) => k,
            None => (k..=MAX_SLOTS_LOG2)
                .rev()
                .find(|&m| fits(m, cap))
                .unwrap_or(k),
        };
        let opts = Options {
            slots_log2: k,
            frontier: cap,
            group: GROUP,
            levels,
            batch: bfs::BATCH,
            max_slots_log2: max_k,
            grow_load: 0.5,
            progress: crate::progress::gpu_hook(),
            dense,
        };
        let out = match bfs::run(model, &opts) {
            Ok(o) => o,
            Err(e) => {
                let msg = format!("{e:#}");
                return if e.downcast_ref::<CompileError>().is_some() {
                    Err(Stop::new(StopKind::Build, msg))
                } else {
                    if let Some(limit) = e.downcast_ref::<warpspec_gpu::CapacityLimit>() {
                        ran.stdout =
                            crate::outcome::gpu_capacity_stop_record(limit.kind, &limit.message)
                                .to_string();
                    }
                    ran.stderr = format!("Error: {msg}");
                    Ok(None)
                };
            }
        };
        ran.compile_s += out.compile_s;
        ran.run_s += out.setup_s + out.seconds;

        if let Some(stop) = out.stop {
            // a full frontier lost states the table holds, so only a restart redoes it; a
            // table that also filled skipped invariant checks, so any spec error recorded in
            // the same level is incomplete and still needs a restart
            let fills = ERR_FRONTIER_FULL | ERR_TABLE_FULL;
            let grow_front = stop.err & ERR_FRONTIER_FULL != 0
                && (stop.err & !fills == 0 || stop.err & ERR_TABLE_FULL != 0)
                && frontier.is_none();
            if grow_front && fits(k, cap * 4) {
                cap *= 4;
                ran.notes.push(format!(
                    "the Metal search filled its frontier and restarted with {cap}-state frontiers"
                ));
                continue;
            }
        }
        return Ok(Some((out, cap)));
    }
}

/// The liveness pass of `model`, sized by its plain search `pre`; `slots` and `frontier` as
/// the flags give them, which a blocker names when they kept `pre` from sizing the pass
fn live(
    model: &Model,
    pre: &bfs::Outcome,
    slots: Option<u64>,
    frontier: Option<u64>,
    mut ran: Ran,
) -> Result<Searched, Stop> {
    // the recording stops where the plain search stops on the spec, or sooner on a property.
    // A plain search that stopped for anything else, such as a full table or frontier, sizes
    // nothing, and a failure it found need not be the first one TLC reports: an initial or
    // `[][A]_v` property can fail before it
    let spec_errs = ERR_INVARIANT | ERR_ENCODING | ERR_DEADLOCK;
    if let Some(stop) = pre.stop
        && stop.err & !spec_errs != 0
    {
        let mut b = Blocker::new(
            Kind::Capacity,
            format!(
                "the safety search that sizes the Metal liveness pass stopped early: {}",
                model
                    .meta
                    .stop_message(&stop)
                    .replace("checker error: ", "")
            ),
            "raise --frontier or --slots, or leave them out so they grow",
        );
        // a lone flag is what kept the search small
        if let (Some(_), None) | (None, Some(_)) = (slots, frontier) {
            b = b.about(
                SubjectKind::Flag,
                if slots.is_some() {
                    "--slots"
                } else {
                    "--frontier"
                },
            );
        }
        return Ok(Searched::Cpu(b));
    }
    let t = pre.totals;
    // the recording's table never grows, so a table the plain search left over half full
    // gets one more doubling, unless --slots fixed its size
    let k = pre.slots_log2;
    let k = if slots.is_none() && t.distinct.saturating_mul(2) > 1u64 << k {
        (k + 1).min(MAX_SLOTS_LOG2)
    } else {
        k
    };
    let opts = live::Options {
        slots_log2: k,
        states: t.distinct,
        edges: t.gen_in.saturating_sub(model.init_states() as u64),
        group: GROUP,
    };
    let out = match live::run(model, &opts) {
        Ok(o) => o,
        Err(e) => {
            let msg = format!("{e:#}");
            if e.downcast_ref::<live::TooLarge>().is_some() {
                return Ok(Searched::Cpu(Blocker::new(
                    Kind::Capacity,
                    format!("the Metal liveness pass does not fit: {msg}"),
                    "shrink the state graph with smaller CONSTANTS or a tighter CONSTRAINT in the \
                     .cfg, or rerun with --skip-liveness to check safety only on the GPU",
                )));
            }
            if e.downcast_ref::<live::TableFull>().is_some() {
                let filled = format!(
                    "the Metal liveness pass's table of 2^{k} slots filled recording {} states",
                    t.distinct
                );
                let shrink = "shrink the state graph with smaller CONSTANTS or a tighter \
                              CONSTRAINT in the .cfg, or rerun with --skip-liveness to check \
                              safety only on the GPU";
                let bigger = 1u64 << (k + 1);
                let b = match slots {
                    _ if k >= MAX_SLOTS_LOG2 => Blocker::new(Kind::Capacity, filled, shrink),
                    Some(s) => Blocker::new(
                        Kind::Capacity,
                        format!("--slots {s}: {filled}"),
                        format!("raise --slots to {bigger}, or leave it out so the table grows"),
                    )
                    .about(SubjectKind::Flag, "--slots"),
                    None => Blocker::new(
                        Kind::Capacity,
                        filled,
                        format!("rerun with --slots {bigger} to give it a larger table"),
                    ),
                };
                return Ok(Searched::Cpu(b));
            }
            if e.downcast_ref::<CompileError>().is_some() {
                return Err(Stop::new(StopKind::Build, msg));
            }
            ran.stderr = format!("Error: {msg}");
            return Ok(Searched::Ran(ran));
        }
    };
    ran.compile_s += out.compile_s;
    ran.run_s += out.setup_s + out.search_s + out.check_s;
    let meta = model.live_meta().expect("a lowered liveness pass");
    let tot = out.totals;
    let secs = pre.seconds + out.search_s + out.check_s;
    let per_s = secs.max(1e-9);
    let mut summary = json!({
        "spec": model.meta.name, "mode": "metal-liveness", "generated_model": true,
        "state_bytes": 8 * model.meta.words as u64, "init": tot.init,
        "init_generated": model.meta.init_generated,
        "distinct": tot.distinct, "generated_all": tot.gen_all, "generated_in_model": tot.gen_in,
        "depth": tot.depth, "widest_level": tot.widest, "seconds": secs,
        "distinct_per_s": tot.distinct as f64 / per_s, "generated_per_s": tot.gen_all as f64 / per_s,
        "extra": {
            "device": out.device, "compile_s": ran.compile_s, "setup_s": out.setup_s,
            "gpu_s": pre.gpu_s + out.gpu_s,
            "safety_search": {"seconds": pre.seconds, "slots": 1u64 << pre.slots_log2},
            "liveness": {
                "states": tot.distinct, "steps": out.steps, "checks": meta.checks.len(),
                "fairness": meta.fair.len(), "slots": 1u64 << k, "search_s": out.search_s,
                "check_s": out.check_s, "product_nodes": out.product_nodes,
                "dispatches": out.dispatches,
            },
        },
    });
    match out.verdict {
        live::Verdict::Holds => {
            summary["status"] = json!("ok");
            ran.success = true;
            ran.stdout = summary.to_string();
        }
        live::Verdict::Stopped(stop) => {
            ran.stdout = crate::outcome::gpu_stop_record(&model.meta, &stop).to_string();
            ran.stderr = format!("Error: {}", model.meta.stop_message(&stop));
            ran.stopped_bfs = crate::outcome::BfsTotals::of_stop(&model.meta, &stop);
            ran.stop = Some(stop);
        }
        // TLC follows a temporal atom's error on an initial state with a second pass over
        // Init, with every check forced, which decides its report: the CPU replays it
        live::Verdict::AtomError(e) if e.phase == warpspec_lir::meta::AtomPhase::Initial => {
            return Ok(Searched::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "the Metal liveness pass found an error evaluating {} on an initial state, after which TLC checks Init again, which only the CPU replays",
                    e.atom
                ),
                "rerun with --skip-liveness to check safety only on the GPU",
            )));
        }
        // the kernels evaluate no atom's checks apart, so the CPU pass tells a false Assert
        // from another error the search meets, as TLC exits apart on them, and gives the
        // behavior TLC prints
        live::Verdict::AtomError(e) if e.phase == warpspec_lir::meta::AtomPhase::Search => {
            return Ok(Searched::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "evaluating the liveness atom {} raised an error, which the Metal liveness pass cannot tell apart as TLC does, nor trace",
                    e.atom
                ),
                "rerun with --skip-liveness to check safety only on the GPU",
            )));
        }
        live::Verdict::AtomError(e) => {
            ran.stdout = crate::outcome::liveness_atom_error_record(&e).to_string();
            if let warpspec_lir::meta::AtomPhase::Init(cut) = e.phase {
                ran.stopped_bfs = Some(crate::outcome::BfsTotals::of_init_cutoff(cut));
            }
        }
        live::Verdict::InitialViolated { property, at } => {
            summary["status"] = json!("property_violated");
            summary["kind"] = json!("initial");
            summary["property"] = json!(property);
            ran.stdout = summary.to_string();
            ran.initial_violation = Some(at);
        }
        live::Verdict::Temporal {
            property,
            check,
            lasso,
        } => {
            summary["status"] = json!("liveness_violated");
            summary["kind"] = json!("temporal");
            summary["property"] = json!(property);
            summary["check"] = json!(check);
            summary["lasso"] = json!({"stem": lasso.stem_steps(), "cycle": lasso.cycle_steps()});
            ran.stdout = summary.to_string();
            ran.lasso = Some(lasso);
        }
        live::Verdict::Unordered(why) => {
            return Ok(Searched::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "the Metal liveness pass cannot tell which failure TLC reports first: {why}, \
                     and the GPU keeps no order within a depth"
                ),
                "rerun with --skip-liveness to check safety only on the GPU",
            )));
        }
    }
    Ok(Searched::Ran(ran))
}

/// The most candidates a compact search takes when `--frontier` leaves it out, 2^24 states
/// as on CUDA, fewer where the GPU cannot hold that many of the model's states
const DEFAULT_CANDS: u64 = 1 << 24;
/// The fewest candidates [`default_cands`] halves to before it leaves the capacity check to
/// say what does not fit
const MIN_DEFAULT_CANDS: u64 = 1 << 10;
/// Fewest buckets a compact set takes, store/src/cset.rs's `MIN_NB`
const MIN_BUCKETS: u64 = warpspec_metal::cset::MIN_NB;
/// A frontier chunk of a compact search is this fraction of the candidate buffer, so a
/// chunk's level-new successors mostly fit in one dispatch
const CHUNK_DIV: u64 = 8;

/// log2 of the power of two at or above `n`, 64 when there is none in a u64
fn ceil_log2(n: u64) -> u32 {
    n.checked_next_power_of_two()
        .map_or(64, u64::trailing_zeros)
}

/// A compact search's buffers for `cands` candidates, with a level table of 2^`slots_log2`
/// slots or, when `--slots` leaves it out, four slots a candidate as far as the table goes (a
/// smaller table only splits spans)
fn compact_options(
    buckets: u64,
    slots_log2: Option<u32>,
    cands: u64,
    spill: Option<SpillOptions>,
) -> compact::Options {
    compact::Options {
        buckets,
        level_slots_log2: slots_log2.unwrap_or_else(|| {
            ceil_log2(cands.saturating_mul(4)).clamp(MIN_SLOTS_LOG2, MAX_SLOTS_LOG2)
        }),
        chunk: (cands / CHUNK_DIV).max(1),
        cands,
        group: GROUP,
        levels: false,
        spill,
    }
}

/// A compact search's buffers when `--frontier` leaves the candidates out: [`DEFAULT_CANDS`],
/// halved until the candidate and frontier buffers, and the level table they size, fit one
/// Metal buffer and the working set beside the compact set, as the exact search sizes its
/// frontier by the state's width and the GPU's limits. Below [`MIN_DEFAULT_CANDS`] the
/// capacity check says what does not fit
fn default_cands(
    gpu: &Limits,
    words: usize,
    buckets: u64,
    slots_log2: Option<u32>,
    spill: Option<SpillOptions>,
) -> compact::Options {
    let mut cands = DEFAULT_CANDS;
    while cands > MIN_DEFAULT_CANDS {
        let opts = compact_options(buckets, slots_log2, cands, None);
        if fits_compact(gpu, &opts, words, slots_log2.is_some(), false).is_ok() {
            break;
        }
        cands /= 2;
    }
    compact_options(buckets, slots_log2, cands, spill)
}

/// How a compact search ended
pub enum Compacted {
    /// It ran as far as the runner's formats report, a verdict or a stop
    Ran(Ran),
    /// It reached the compact set's or a buffer's limit mid-search. This is the check's own
    /// capacity stop, not a GPU too small for the flags, so the CPU does not take it over
    Limit(Stop),
    /// The flags size buffers past what the GPU holds, so it did not start; the blocker names
    /// the flag when one alone is to blame
    TooLarge(Blocker),
}

/// Compiles `model` with the compact kernels and, unless `compile_only`, searches it with a
/// compact set of `buckets` buckets, spilling past it when `spill` is given. `--frontier`
/// sizes the candidate buffer (a frontier chunk is an eighth of it) and `--slots` the level
/// table, four times the candidate buffer by default, so that device memory is fixed whatever
/// the level width
pub fn run_compact(
    model: &Model,
    buckets: u64,
    slots: Option<u64>,
    frontier: Option<u64>,
    spill: Option<&Spill>,
    compile_only: bool,
) -> Result<Compacted, Stop> {
    let usage = |m: String| Stop::new(StopKind::Usage, m);
    let gpu = MetalGpu::new().map_err(|e| Stop::new(StopKind::GpuUnavailable, format!("{e:#}")))?;
    if compile_only {
        let lib = gpu
            .compile(&model.compact_source())
            .map_err(|e| Stop::new(StopKind::Build, format!("{e:#}")))?;
        return Ok(Compacted::Ran(Ran {
            success: true,
            stdout: String::new(),
            stderr: String::new(),
            stop: None,
            compile_s: lib.compile_s,
            run_s: 0.0,
            notes: Vec::new(),
            lasso: None,
            initial_violation: None,
            stopped_bfs: None,
        }));
    }
    if !(MIN_BUCKETS..=1 << 32).contains(&buckets) {
        return Err(usage(format!(
            "--compact {buckets}: the compact set takes {MIN_BUCKETS} to 2^32 buckets"
        ))
        .with_hint(format!("pass --compact {MIN_BUCKETS} or more")));
    }
    let limits = Limits {
        max_buffer: gpu.max_buffer() as u64,
        working_set: gpu.working_set(),
        device: gpu.name(),
    };
    let fixed = match slots {
        Some(s) => {
            let k = ceil_log2(s).max(MIN_SLOTS_LOG2);
            if k > MAX_SLOTS_LOG2 {
                return Ok(Compacted::TooLarge(
                    Blocker::new(
                        Kind::Capacity,
                        format!(
                            "--slots {s}: the Metal level table holds at most 2^{MAX_SLOTS_LOG2} slots"
                        ),
                        format!("lower --slots to 2^{MAX_SLOTS_LOG2} or less"),
                    )
                    .about(SubjectKind::Flag, "--slots"),
                ));
            }
            Some(k)
        }
        None => None,
    };
    let spill = spill.map(|s| SpillOptions {
        dir: s.dir.clone(),
        ram: s.ram,
    });
    let words = model.meta.words;
    let opts = match frontier {
        Some(f) => compact_options(buckets, fixed, f.max(1), spill),
        None => default_cands(&limits, words, buckets, fixed, spill),
    };
    let cands = opts.cands;
    if cands > MAX_CANDS {
        return Ok(Compacted::TooLarge(
            Blocker::new(
                Kind::Capacity,
                format!(
                    "--frontier {cands}: under --compact the Metal candidate buffer holds at most 2^31 - 1 states"
                ),
                "lower --frontier to 2^31 - 1 or less",
            )
            .about(SubjectKind::Flag, "--frontier"),
        ));
    }
    if let Err(b) = fits_compact(&limits, &opts, words, slots.is_some(), frontier.is_some()) {
        return Ok(Compacted::TooLarge(b));
    }

    let out = match compact::run(model, &opts) {
        Ok(o) => o,
        Err(e) => {
            if let Some(limit) = e.downcast_ref::<Limit>() {
                return Ok(Compacted::Limit(limit_stop(limit, &opts)));
            }
            let msg = format!("{e:#}");
            return if e.downcast_ref::<CompileError>().is_some() {
                Err(Stop::new(StopKind::Build, msg))
            } else {
                let stdout = e
                    .downcast_ref::<warpspec_gpu::CapacityLimit>()
                    .map(|l| {
                        crate::outcome::gpu_capacity_stop_record(l.kind, &l.message).to_string()
                    })
                    .unwrap_or_default();
                Ok(Compacted::Ran(Ran {
                    success: false,
                    stdout,
                    stderr: format!("Error: {msg}"),
                    stop: None,
                    compile_s: 0.0,
                    run_s: 0.0,
                    notes: Vec::new(),
                    lasso: None,
                    initial_violation: None,
                    stopped_bfs: None,
                }))
            };
        }
    };
    let (compile_s, run_s) = (out.compile_s, out.setup_s + out.seconds);
    if let Some(stop) = out.stop {
        return Ok(Compacted::Ran(Ran {
            success: false,
            stdout: crate::outcome::gpu_stop_record(&model.meta, &stop).to_string(),
            stderr: format!("Error: {}", model.meta.stop_message(&stop)),
            stopped_bfs: crate::outcome::BfsTotals::of_stop(&model.meta, &stop),
            stop: Some(stop),
            compile_s,
            run_s,
            notes: Vec::new(),
            lasso: None,
            initial_violation: None,
        }));
    }

    let t = out.totals;
    let g = out.geo;
    let secs = out.seconds.max(1e-9);
    let summary = json!({
        "spec": model.meta.name, "mode": "metal", "generated_model": true,
        "state_bytes": 8 * model.meta.words as u64, "init": t.init,
        "init_generated": model.meta.init_generated, "distinct": t.distinct,
        "generated_all": t.gen_all, "generated_in_model": t.gen_in,
        "depth": t.depth, "widest_level": t.widest, "seconds": out.seconds,
        "distinct_per_s": t.distinct as f64 / secs, "generated_per_s": t.gen_all as f64 / secs,
        "extra": {
            "device": out.device, "level_slots": 1u64 << opts.level_slots_log2, "chunk": opts.chunk,
            "candidates": cands, "compile_s": out.compile_s, "setup_s": out.setup_s,
            "gpu_s": out.gpu_s, "levels": out.per_level,
            "compact": {
                "buckets": g.nb, "entry_bits": g.wbits, "per_bucket": g.per, "bytes": g.bytes(),
                "bytes_per_state": g.bytes() as f64 / t.distinct.max(1) as f64,
            },
            "spill": out.spill,
        },
    });
    Ok(Compacted::Ran(Ran {
        success: true,
        stdout: summary.to_string(),
        stderr: String::new(),
        stop: None,
        compile_s,
        run_s,
        notes: Vec::new(),
        lasso: None,
        initial_violation: None,
        stopped_bfs: None,
    }))
}

/// The hint that names `--spill` when the search would keep only what the GPU holds
fn or_spill(opts: &compact::Options) -> &'static str {
    if opts.spill.is_some() {
        ""
    } else {
        ", or add --spill DIR to keep what the compact set cannot hold in host memory and files"
    }
}

/// What a GPU holds, apart from the device, so the sizing checks can be tested with any
struct Limits {
    /// Bytes one buffer may take
    max_buffer: u64,
    /// Bytes Metal recommends a process keeps resident
    working_set: u64,
    device: String,
}

/// Whether the buffers `opts` sizes fit Metal's one-buffer limit and the GPU's working set;
/// else a capacity blocker that names the buffer, the limit and the flag that sized it, given
/// whether `--slots` and `--frontier` were passed
fn fits_compact(
    gpu: &Limits,
    opts: &compact::Options,
    words: usize,
    slots: bool,
    frontier: bool,
) -> Result<(), Blocker> {
    let mib = |b: u64| b >> 20;
    let state = 8 * words as u64;
    let set = opts.buckets.saturating_mul(64);
    let level = 8u64 << opts.level_slots_log2;
    let cand = opts.cands.saturating_mul(state);
    let max_buf = gpu.max_buffer;
    let device = &gpu.device;
    let one = |what: String, bytes: u64, hint: String, flag: Option<&str>| {
        let b = Blocker::new(
            Kind::Capacity,
            format!(
                "{what} takes {} MiB, more than the {} MiB Metal allows in one buffer on {device}",
                mib(bytes),
                mib(max_buf)
            ),
            hint,
        );
        Err(match flag {
            Some(f) => b.about(SubjectKind::Flag, f),
            None => b,
        })
    };
    if set > max_buf {
        return one(
            format!(
                "--compact {}: a compact set of {} buckets",
                opts.buckets, opts.buckets
            ),
            set,
            format!(
                "lower --compact to at most {} buckets{}",
                max_buf / 64,
                or_spill(opts)
            ),
            Some("--compact"),
        );
    }
    if level > max_buf {
        // without --slots the level table is four times the candidate buffer
        let (flag, hint) = match (slots, frontier) {
            (true, _) => (
                "--slots",
                format!("lower --slots to at most {}", max_buf / 8),
            ),
            (false, true) => (
                "--frontier",
                "lower --frontier, or pass a smaller --slots".to_string(),
            ),
            (false, false) => ("--slots", format!("pass --slots {} or less", max_buf / 8)),
        };
        return one(
            format!("a level table of 2^{} slots", opts.level_slots_log2),
            level,
            hint,
            (slots || frontier).then_some(flag),
        );
    }
    if cand > max_buf {
        return one(
            format!(
                "--frontier {}: a candidate buffer of {} states",
                opts.cands, opts.cands
            ),
            cand,
            format!("lower --frontier to at most {}", max_buf / state),
            frontier.then_some("--frontier"),
        );
    }
    let need = opts.device_bytes(words);
    let ws = gpu.working_set;
    if need > ws {
        let rest = need - set;
        let hint = if rest < ws {
            format!(
                "lower --compact to at most {} buckets{}, or lower --frontier or --slots",
                (ws - rest) / 64,
                or_spill(opts)
            )
        } else {
            "lower --frontier or --slots".to_string()
        };
        // several buffers share the working set, so no one flag is to blame
        return Err(Blocker::new(
            Kind::Capacity,
            format!(
                "the compact set ({} MiB), level table ({} MiB) and candidate and frontier buffers ({} MiB) take {} MiB, more than the {} MiB working set Metal recommends for {device}",
                mib(set),
                mib(level),
                mib(rest - level),
                mib(need),
                mib(ws)
            ),
            hint,
        ));
    }
    Ok(())
}

/// The stop for a buffer limit the compact search reached, naming the flag that sizes it
fn limit_stop(limit: &Limit, opts: &compact::Options) -> Stop {
    match *limit {
        Limit::Span(Full::Candidates) => Stop::new(
            StopKind::Capacity,
            format!(
                "one state has more new successors than the Metal candidate buffer holds ({} states)",
                opts.cands
            ),
        )
        .with_hint(format!(
            "raise --frontier above {} (under --compact it sizes the candidate buffer)",
            opts.cands
        )),
        Limit::Span(Full::LevelTable) => Stop::new(
            StopKind::Capacity,
            format!(
                "one state's successors fill the Metal level table (2^{} slots)",
                opts.level_slots_log2
            ),
        )
        .with_hint(format!(
            "raise --slots above 2^{} (under --compact it sizes the level table)",
            opts.level_slots_log2
        )),
        Limit::SetFull { cap, buckets, .. } => {
            Stop::new(StopKind::Capacity, limit.to_string().replace("checker error: ", ""))
                .with_hint(format!(
                    "raise --compact above {buckets} buckets, which hold at most {cap} states{}",
                    or_spill(opts)
                ))
        }
    }
}

/// What the Metal search leaves for the rest of a check
pub enum Stage {
    /// The final verdict
    Done(Verdict),
    /// Go on with this backend, the CPU when Metal cannot check the model
    Then(Backend),
    /// Metal found this failure, which the CPU runner reruns to trace; the CPU's verdict
    /// settles it as for CUDA, so the CPU can name its action but never lose it
    Trace(crate::cuda::Found),
}

/// The shortest counterexample to `failure`, found and decoded on the GPU with no rustc, a
/// pruned state it ends in decoded from the generated Rust model at `rs`; returns [`NoTrace`]
/// when the GPU cannot trace it so the caller can hand off to the CPU runner
fn trace(
    model: &Model,
    layout: &TraceLayout,
    failure: &Failure,
    limit: u64,
    rs: &Path,
) -> Result<gpu_trace::Traced, NoTrace> {
    gpu_trace::ready(layout).and_then(|layout| {
        let mut tracer = Tracer::new(model).map_err(gpu_trace::kernels)?;
        gpu_trace::search(
            &mut tracer,
            &model.meta,
            layout,
            failure,
            (limit, model.meta.view),
            rs,
        )
    })
}

/// The liveness pass's counterexample to `property`, decoded on the GPU with each step's
/// action found by the trace kernels, or the note saying why there is none
fn lasso_trace(
    model: &Model,
    layout: &TraceLayout,
    property: &str,
    lasso: &warpspec_trace::Lasso,
) -> Result<Rendered, String> {
    let layout = match layout {
        TraceLayout::Ready(l) => l,
        TraceLayout::Unavailable(why) => {
            return Err(format!(
                "no counterexample trace: the GPU cannot decode this model's states ({why}); rerun with --cpu for the CPU runner's trace"
            ));
        }
    };
    let cpu = "rerun with --cpu for the CPU runner's trace";
    let mut tracer = Tracer::new(model).map_err(|e| {
        format!("no counterexample trace: the GPU trace kernels failed ({e:#}); {cpu}")
    })?;
    warpspec_trace::render_lasso(&mut tracer, layout, property, lasso).map_err(|e| match e {
        warpspec_trace::lasso::Error::Expand(e) => {
            format!("no counterexample trace: the GPU trace kernels failed ({e:#}); {cpu}")
        }
        e => format!("no counterexample trace: {e}, a bug in the Metal liveness pass; {cpu}"),
    })
}

/// The initial state, at `item` in Init's order, that violates an initial-state conjunct of
/// the PROPERTY `property`, decoded on the host, or the note saying why there is none
fn initial_trace(
    model: &Model,
    layout: &TraceLayout,
    property: &str,
    item: warpspec_lir::meta::InitItem,
) -> Result<Rendered, String> {
    let cpu = "rerun with --cpu for the CPU runner's trace";
    let layout = match layout {
        TraceLayout::Ready(l) => l,
        TraceLayout::Unavailable(why) => {
            return Err(format!(
                "no counterexample trace: the GPU cannot decode this model's states ({why}); {cpu}"
            ));
        }
    };
    let w = model.meta.words;
    match item {
        warpspec_lir::meta::InitItem::Kept(i) => model
            .meta
            .init
            .get(i * w..(i + 1) * w)
            .map(|state| warpspec_trace::render_initial(layout, property, state))
            .ok_or_else(|| {
                format!(
                    "no counterexample trace: Init has no state {i}, a bug in the Metal liveness pass; {cpu}"
                )
            }),
        // the liveness lowering refuses a model that checks pruned states
        warpspec_lir::meta::InitItem::Pruned(_) => Err(format!(
            "no counterexample trace: the Metal liveness pass does not hold the pruned initial state that violates {property}; {cpu}"
        )),
    }
}

/// The cache key of the model directory, `models/<key>/`, that keeps the compiled Metal
/// pipelines of the generated model whose source has SHA-256 `digest`; each archive in it is
/// named by its program's MSL and the machine, so another lowering or OS build never loads it
pub fn cache_key(digest: &str) -> String {
    crate::cache::hash_parts([b"metal-pipelines".as_slice(), digest.as_bytes()])[..20].to_string()
}

/// Notes a write to the session once the Metal search ends, when it wrote a pipeline archive
struct ArchiveWriteGuard<'a> {
    cache: &'a crate::cache::Cache,
    before: u64,
}

impl Drop for ArchiveWriteGuard<'_> {
    fn drop(&mut self) {
        if warpspec_metal::runtime::archive_writes() != self.before {
            self.cache.note_write();
        }
    }
}

/// Runs the Metal search of a check on `backend`, from the generator's lowering at `msl`,
/// which the check's GPU eligibility already cleared, keeping its compiled pipelines under
/// `pipelines` when given; a counterexample that ends at a pruned state decodes it from the
/// generated Rust model at `rs`. Under the auto choice, MSL that Metal fails to compile and
/// tables too large for the GPU go to the CPU; `--gpu` refuses them
pub fn stage(
    opts: &CheckOptions,
    msl: &Path,
    rs: &Path,
    pipelines: Option<warpspec_cachefile::CacheDir>,
    report: &mut Draft,
    backend: Backend,
    cache: &crate::cache::Cache,
) -> Result<Stage, Stop> {
    if !backend.is_metal() {
        return Ok(Stage::Then(backend));
    }
    // the archive's model directory is used like a CPU model's, so this session's trim keeps it,
    // and is prepared as warpspec's before an archive goes in; an unstamped foreign directory is
    // refused and not used
    let pipelines = pipelines.filter(|dir| cache.prepare_model_dir(dir).is_ok());
    if let Some(dir) = &pipelines {
        cache.protect(&dir.path());
    }
    let _archive_guard = pipelines.is_some().then(|| ArchiveWriteGuard {
        cache,
        before: warpspec_metal::runtime::archive_writes(),
    });
    let (mut model, layout) = load(msl)?;
    model.pipeline_cache = pipelines;
    // the kernels take deadlock at run time, so --no-deadlock turns the cfg's check off in
    // the model the searches, the walks and the tracer all read it from
    model.meta.check_deadlock = gpu_sim::deadlock(opts, &model.meta);
    if let Some(stop) =
        crate::eligibility::view_mode(opts, crate::eligibility::Gpu::Metal, &model.meta)
    {
        return Err(stop);
    }
    if let Some(plan) = &opts.simulate {
        return simulate(opts, plan, &model, &layout, rs, report);
    }
    let off = |report: &mut Draft, b: Blocker| -> Result<Stage, Stop> {
        off_gpu(opts, report, Gpu::Metal, vec![b])?;
        describe(report, opts, &Backend::Cpu);
        Ok(Stage::Then(Backend::Cpu))
    };
    crate::progress::search_starts(report);
    if let Some(b) = liveness_refusal(opts, &model.meta)? {
        return off(report, b);
    }
    let ran = match opts.compact {
        Some(buckets) => match run_compact(
            &model,
            buckets,
            opts.slots,
            opts.frontier,
            opts.spill.as_ref(),
            opts.build_only,
        ) {
            Ok(Compacted::Ran(r)) => Ok(r),
            Ok(Compacted::Limit(stop)) => return Err(stop),
            // the GPU's limit alone, as for the plain search below
            Ok(Compacted::TooLarge(b)) => {
                off_gpu(opts, report, Gpu::Metal, vec![b])?;
                describe(report, opts, &Backend::Cpu);
                return Ok(Stage::Then(Backend::Cpu));
            }
            Err(stop) => Err(stop),
        },
        None => match opts.frontier.and_then(frontier_too_large) {
            Some(b) => {
                off_gpu(opts, report, Gpu::Metal, vec![b])?;
                describe(report, opts, &Backend::Cpu);
                return Ok(Stage::Then(Backend::Cpu));
            }
            None => match run(
                &model,
                opts.slots,
                opts.frontier,
                false,
                opts.build_only,
                !opts.no_dense_bitmap
                    && opts.slots.is_none()
                    && crate::capability::supports_dense_bitmap(
                        crate::capability::Engine::Metal,
                        warpspec_abi::check_order::CheckMode::Bfs,
                    ),
            ) {
                Ok(Searched::Ran(r)) => Ok(r),
                // the liveness pass's limit or order alone: the CPU checks it whole
                Ok(Searched::Cpu(b)) => return off(report, b),
                Err(stop) => Err(stop),
            },
        },
    };
    let mut ran = match ran {
        // a lowering the MSL compiler refuses is the lowering's bug, which the CPU sidesteps
        Err(stop) if stop.kind == StopKind::Build => {
            let b = Blocker::new(
                Kind::KernelCompile,
                format!("Metal's compiler refused the model's MSL: {}", stop.message),
                "none in the spec: a spec TLC accepts that stops here is a bug in warpspec's MSL lowering, worth reporting with the spec",
            );
            off_gpu(opts, report, Gpu::Metal, vec![b])?;
            describe(report, opts, &Backend::Cpu);
            return Ok(Stage::Then(Backend::Cpu));
        }
        // the GPU's limit alone: the CPU keeps its table in host memory and ignores
        // --frontier, so the auto choice goes on there
        Err(stop) if stop.kind == StopKind::Capacity => {
            let set: Vec<&str> = [
                ("--slots", opts.slots.is_some()),
                ("--frontier", opts.frontier.is_some()),
            ]
            .into_iter()
            .filter_map(|(f, set)| set.then_some(f))
            .collect();
            let mut b = Blocker::new(
                Kind::Capacity,
                stop.message,
                stop.hint
                    .unwrap_or_else(|| "lower --slots or --frontier".into()),
            );
            // a lone flag is what sized past the GPU; with both, the reason names each size
            if let [f] = set[..] {
                b = b.about(SubjectKind::Flag, f);
            }
            off_gpu(opts, report, Gpu::Metal, vec![b])?;
            describe(report, opts, &Backend::Cpu);
            return Ok(Stage::Then(Backend::Cpu));
        }
        r => r?,
    };
    report.timings.build_s = ran.compile_s;
    if let Some(stop) = ran.stop
        && stop.err & warpspec_abi::ERR_ACTION != 0
    {
        return Ok(Stage::Trace(crate::cuda::Found::action(
            Gpu::Metal,
            stop.err,
        )));
    }
    if opts.build_only {
        note_to(
            report,
            opts,
            "Metal compiles the model in-process on every check, so --build-only only confirmed \
             that its MSL compiles; nothing was cached"
                .to_string(),
        );
        return Ok(Stage::Done(Verdict::Built));
    }
    report.timings.run_s = ran.run_s;
    for n in std::mem::take(&mut ran.notes) {
        note_to(report, opts, n);
    }
    let parsed = parse_runner(ran.success, &ran.stdout, &ran.stderr);
    // the stop names an overflow beside the invariant its level failed, as the CPU runner's
    // does, so the check settles it with a wider layout
    let level_overflow = parsed.level_overflow;
    if let Some(stats) = parsed.verdict.stats() {
        report.timings.search_s = stats.search.seconds;
    }
    report.runner_log = parsed.log;
    report.runner = parsed.raw;
    report.stopped_bfs = parsed
        .stopped_bfs
        .or(ran.stopped_bfs.map(crate::outcome::StopTotals::Compiled));
    report.init_generated = parsed.init_generated;
    let mut verdict = parsed.verdict;
    // a level that failed more than one way goes to the CPU runner, which replays it in TLC's
    // order: an overflow beside the invariant its level failed may be an error TLC raises,
    // which every layout raises, rather than a value a wider layout holds
    let overflow_unsettled = ran
        .stop
        .as_ref()
        .is_some_and(|stop| crate::outcome::gpu_capacity_invalidates_verdict(&model.meta, stop));
    // and so does an invariant's error whose exit TLC's replay of the step decides
    let ambiguous = crate::cuda::same_level(&verdict, level_overflow)
        || gpu_trace::replay_unsettled(&verdict, opts.simulate.is_some())
        || ran
            .stop
            .as_ref()
            .is_some_and(|stop| crate::cuda::ambiguous_gpu_stop(&model.meta, stop));
    let settles = if overflow_unsettled {
        crate::cuda::Settles::CpuAfterOverflow
    } else if ambiguous || gpu_trace::first_failure_unsettled(&model.meta, &verdict) {
        crate::cuda::Settles::Cpu
    } else {
        crate::cuda::Settles::Gpu
    };
    // the CPU runner, rerun for the trace, settles the failure among those the GPU's last
    // level found, in TLC's order; the report keeps Metal as the backend that ran the search
    let to_cpu_trace = |verdict: Verdict| {
        Stage::Trace(crate::cuda::Found {
            gpu: crate::eligibility::Gpu::Metal,
            level: crate::cuda::level_verdicts(&model.meta, ran.stop.as_ref()),
            verdict,
            replay: None,
            view: model.meta.view,
            level_overflow,
            settles,
        })
    };
    if ambiguous {
        return Ok(to_cpu_trace(verdict));
    }
    let failed = ran
        .stop
        .as_ref()
        .and_then(|stop| gpu_trace::failure(&model.meta, &verdict, stop))
        .filter(|_| opts.traces(gpu_trace::settled_by_trace(&model.meta, &verdict)));
    // --tlc-ints tells TLC's integer overflow from the trace's last state, which only the CPU
    // runner's trace gives, so the check goes on there
    if failed == Some(Failure::Overflow) && opts.generator.ints == crate::generator::Ints::Tlc {
        note_to(
            report,
            opts,
            "--tlc-ints tells TLC's integer overflow from the trace of a successor that \
             overflowed the encoding, which only the CPU runner's trace does; checking on the CPU"
                .to_string(),
        );
        return Ok(to_cpu_trace(verdict));
    }
    if let Some(f) = failed {
        let start = std::time::Instant::now();
        // the trace is extra: Metal's verdict stands without it, as the CPU runner's does,
        // but for a failed invariant TLC may meet another failure before, which only a search
        // in TLC's order settles
        let traced = trace(
            &model,
            &layout,
            &f,
            opts.trace_limit.unwrap_or(DEFAULT_LIMIT),
            rs,
        );
        report.timings.run_s += start.elapsed().as_secs_f64();
        match traced {
            Ok(t) => {
                t.settle(&mut verdict);
                // the trace may find TLC's first failure an invariant's error on a successor,
                // whose exit TLC's replay of the step decides, as CUDA's check does
                if gpu_trace::replay_unsettled(&verdict, opts.simulate.is_some()) {
                    return Ok(to_cpu_trace(verdict));
                }
                let r = t.rendered;
                report.trace = r.json.get("trace").cloned();
                report.trace_text = Some(r.text.trim_end().to_string());
            }
            // only a search in TLC's order tells which failed invariant TLC meets first, and
            // so the verdict and its exit code, which the CPU runner's settles past any trace
            // limit, as CUDA's check does
            Err(NoTrace::Final(note))
                if gpu_trace::first_failure_unsettled(&model.meta, &verdict) =>
            {
                note_to(report, opts, gpu_trace::settled_on_cpu(&note));
                return Ok(to_cpu_trace(verdict));
            }
            Err(NoTrace::Final(note)) => note_to(report, opts, note),
            Err(NoTrace::Gpu(why)) => {
                // a CONSTRAINT or ACTION_CONSTRAINT fault on a successor (or any other GPU
                // trace failure) is traced and classified by the CPU runner, matching CUDA
                note_to(
                    report,
                    opts,
                    format!(
                        "the GPU could not trace the violation ({why}); the CPU runner traces it"
                    ),
                );
                return Ok(to_cpu_trace(verdict));
            }
        }
    }
    if let (Verdict::PropertyViolated { property, .. }, Some(item)) =
        (&verdict, ran.initial_violation)
        && !opts.no_trace
    {
        let start = std::time::Instant::now();
        // as for a safety trace, the verdict stands without it
        match initial_trace(&model, &layout, property, item) {
            Ok(r) => {
                report.trace = r.json.get("trace").cloned();
                report.trace_text = Some(r.text.trim_end().to_string());
            }
            Err(note) => note_to(report, opts, note),
        }
        report.timings.run_s += start.elapsed().as_secs_f64();
    }
    if let (Some(lasso), Verdict::LivenessViolated { property, .. }) = (&ran.lasso, &verdict)
        && !opts.no_trace
    {
        let start = std::time::Instant::now();
        // as for a safety trace, the verdict stands without it
        match lasso_trace(&model, &layout, property, lasso) {
            Ok(r) => {
                report.lasso_trace = Some(r.json);
                report.trace_text = Some(r.text.trim_end().to_string());
            }
            Err(note) => note_to(report, opts, note),
        }
        report.timings.run_s += start.elapsed().as_secs_f64();
    }
    report.level_overflow = level_overflow;
    Ok(Stage::Done(verdict))
}

/// A `--simulate` check on Metal: the random walks of msl/sim.metal, and the failing
/// behavior's counterexample, walked again alone and decoded on the GPU, so it needs no
/// rustc. MSL Metal's compiler refuses goes to the CPU under the auto choice, as for the search
fn simulate(
    opts: &CheckOptions,
    plan: &Simulate,
    model: &Model,
    layout: &TraceLayout,
    rs: &Path,
    report: &mut Draft,
) -> Result<Stage, Stop> {
    // the CPU runner checks the PROPERTIES on each behavior, the kernels do not
    let props = gpu_sim::property_blockers(opts, &model.meta);
    if !props.is_empty() {
        off_gpu(opts, report, Gpu::Metal, props)?;
        describe(report, opts, &Backend::Cpu);
        return Ok(Stage::Then(Backend::Cpu));
    }
    let sim = match Simulator::new(model) {
        Ok(s) => s,
        Err(e) if e.downcast_ref::<CompileError>().is_some() => {
            let b = Blocker::new(
                Kind::KernelCompile,
                format!("Metal's compiler refused the model's MSL: {e:#}"),
                "none in the spec: a spec TLC accepts that stops here is a bug in warpspec's MSL lowering, worth reporting with the spec",
            );
            off_gpu(opts, report, Gpu::Metal, vec![b])?;
            describe(report, opts, &Backend::Cpu);
            return Ok(Stage::Then(Backend::Cpu));
        }
        Err(e) if e.downcast_ref::<AllocError>().is_some() => {
            return sim_off_gpu(opts, report, e);
        }
        Err(e) => return Err(Stop::new(StopKind::GpuUnavailable, format!("{e:#}"))),
    };
    report.timings.build_s = sim.compile_s;
    if opts.build_only {
        let note = match sim.archive {
            ArchiveUse::On { stored: true, .. } => {
                "Metal compiles the model's MSL in-process on every check; --build-only \
                 confirmed that its simulation kernels compile and kept their pipelines in the \
                 cache, which the next --simulate check loads"
            }
            _ => {
                "Metal compiles the model in-process on every check, so --build-only only \
                 confirmed that its simulation kernels compile; nothing was cached"
            }
        };
        note_to(report, opts, note.to_string());
        return Ok(Stage::Done(Verdict::Built));
    }

    let start = std::time::Instant::now();
    let o = SimOptions {
        traces: plan.traces,
        depth: plan.depth,
        seed: plan.rng_seed(),
        deadlock: gpu_sim::deadlock(opts, &model.meta),
        chunk: CHUNK,
        group: GROUP,
    };
    // TLC checks every initial state before it walks from any, the CONSTRAINT's pruned ones
    // included, so one that fails stops the run even when Init keeps no state
    let codes = match model.init_states() {
        0 => Vec::new(),
        _ => match sim.init_codes() {
            Ok(c) => c,
            Err(e) => return sim_off_gpu(opts, report, e),
        },
    };
    let init_failure = gpu_sim::init_failure(&codes, &model.meta);
    // the runner's own words, which parse to the same stop
    if init_failure.is_none() && model.init_states() == 0 {
        let msg = "no initial state satisfies Init and the CONSTRAINT, so --simulate has no behavior to walk";
        return Ok(Stage::Done(Stop::new(StopKind::Runner, msg).into()));
    }
    let (walked, ended, seconds, extra) = match init_failure {
        Some(e) => (
            Walked::default(),
            e,
            start.elapsed().as_secs_f64(),
            json!({"device": sim.device()}),
        ),
        None => {
            // the walks' buffers, allocated per run, may not fit beside the model's
            let out = match sim.run(&o) {
                Ok(out) => out,
                Err(e) => return sim_off_gpu(opts, report, e),
            };
            let t = out.totals;
            let ended = match out.failed {
                None => Ended::Passed,
                Some(f) => Ended::Failed {
                    id: f.id,
                    steps: f.steps,
                    err: f.err,
                    code: f.code,
                },
            };
            let walked = Walked {
                completed: t.completed,
                steps: t.steps,
                generated: t.generated,
                max_depth: t.max_depth,
            };
            let extra = json!({
                "device": out.device, "walks_at_once": o.chunk.min(plan.traces),
                "compile_s": sim.compile_s, "gpu_s": out.gpu_s, "chunks": out.chunks,
                "command_buffers": out.command_buffers,
            });
            (walked, ended, out.seconds, extra)
        }
    };
    let ran = gpu_sim::ran(&model.meta, plan, &walked, ended, seconds, extra);
    let parsed = parse_runner(ran.success, &ran.stdout, &ran.stderr);
    report.runner_log = parsed.log;
    report.runner = parsed.raw;
    if let (Some(s), Some(run)) = (report.simulation.as_mut(), parsed.simulation) {
        report.timings.search_s = run.seconds;
        s.run = Some(run);
    }
    let mut verdict = parsed.verdict;
    if let Some(cause) = ran.cause.filter(|c| opts.traces(*c == Cause::Overflow)) {
        match sim_trace(&sim, model, layout, &o, ended, cause, rs) {
            Ok(r) => {
                gpu_trace::name_overflow(&mut verdict, &r);
                if matches!(ended, Ended::Failed { .. }) {
                    gpu_sim::adjust_next_overflow_generated(report, &verdict);
                }
                report.trace = r.json.get("trace").cloned();
                report.trace_text = Some(r.text.trim_end().to_string());
            }
            Err(NoTrace::Final(note)) => {
                if matches!(ended, Ended::Failed { .. }) {
                    gpu_sim::adjust_next_overflow_generated(report, &verdict);
                }
                note_to(report, opts, note);
            }
            Err(NoTrace::Gpu(why)) => {
                let behavior = match ended {
                    Ended::Passed => None,
                    Ended::Init { .. } => Some(0),
                    Ended::Failed { id, .. } => Some(id),
                };
                if let Some(b) = behavior {
                    report.timings.run_s = start.elapsed().as_secs_f64();
                    note_to(
                        report,
                        opts,
                        format!(
                            "the GPU could not trace the violation ({why}); the CPU runner traces it"
                        ),
                    );
                    return Ok(Stage::Trace(crate::cuda::Found {
                        gpu: crate::eligibility::Gpu::Metal,
                        level: vec![verdict.clone()],
                        verdict,
                        replay: Some(b),
                        view: model.meta.view,
                        // a simulation stops at its behavior's first failure
                        level_overflow: false,
                        settles: crate::cuda::Settles::Gpu,
                    }));
                }
                note_to(
                    report,
                    opts,
                    format!(
                        "no counterexample trace: {why}; rerun with --cpu for the CPU runner's trace"
                    ),
                );
            }
        }
    } else if matches!(ended, Ended::Failed { .. }) {
        gpu_sim::adjust_next_overflow_generated(report, &verdict);
    }
    report.timings.run_s = start.elapsed().as_secs_f64();
    Ok(Stage::Done(verdict))
}

/// A simulation that failed with `e`: a buffer Metal could not give goes to the CPU under the
/// auto choice with a capacity blocker, as the CUDA simulation's does, and `--gpu` refuses
/// it; any other failure stops the check
fn sim_off_gpu(
    opts: &CheckOptions,
    report: &mut Draft,
    e: color_eyre::eyre::Report,
) -> Result<Stage, Stop> {
    if e.downcast_ref::<AllocError>().is_none() {
        return Err(Stop::new(
            StopKind::Runner,
            format!("the Metal simulation: {e:#}"),
        ));
    }
    let b = Blocker::new(
        Kind::Capacity,
        format!("the simulation's walks do not fit on the GPU: {e:#}"),
        "lower --num-traces, which bounds the walks the GPU holds at once, or check on the CPU",
    )
    .about(SubjectKind::Flag, "--num-traces");
    off_gpu(opts, report, Gpu::Metal, vec![b])?;
    describe(report, opts, &Backend::Cpu);
    Ok(Stage::Then(Backend::Cpu))
}

/// The counterexample of a simulation that `ended` on `cause`: the failing behavior walked
/// again alone on the GPU, each step's action named by the trace kernels, or [`NoTrace`]
fn sim_trace(
    sim: &Simulator,
    model: &Model,
    layout: &TraceLayout,
    o: &SimOptions,
    ended: Ended,
    cause: Cause,
    rs: &Path,
) -> Result<Rendered, NoTrace> {
    gpu_trace::ready(layout).and_then(|layout| {
        let failure = gpu_trace::of_cause(&model.meta, cause)?;
        let w = model.meta.words;
        match ended {
            Ended::Passed => Err(NoTrace::Final(
                "no counterexample trace: no behavior failed".to_string(),
            )),
            Ended::Init {
                at: InitAt::Kept(i),
                ..
            } => {
                let path = warpspec_trace::Path {
                    states: vec![model.meta.init[i * w..(i + 1) * w].to_vec()],
                    slots: Vec::new(),
                    end: warpspec_trace::End::Last,
                };
                gpu_trace::finish(layout, &path, &failure, rs)
            }
            Ended::Init {
                at: InitAt::Pruned(j),
                ..
            } => gpu_trace::finish(layout, &warpspec_trace::pruned_init(j), &failure, rs),
            Ended::Failed {
                id,
                steps,
                err,
                code,
            } => {
                let (states, walk) = sim
                    .replay(o, id, steps + 1)
                    .map_err(gpu_trace::kernels)?;
                if (walk.steps, u64::from(walk.err), walk.code) != (steps, err, code) {
                    return Err(NoTrace::Gpu(format!(
                        "behavior {id}, walked again alone, ended otherwise than in the run, a bug in the Metal simulation"
                    )));
                }
                let mut tracer = Tracer::new(model).map_err(gpu_trace::kernels)?;
                gpu_trace::walk(&mut tracer, layout, &failure, states, rs)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(extra: &[&str]) -> CheckOptions {
        use clap::Parser;
        let cli = crate::Cli::try_parse_from([&["warpspec", "check", "S.tla"], extra].concat())
            .expect("the arguments parse");
        let crate::Cmd::Check(args) = cli.cmd else {
            panic!("a check")
        };
        crate::check_options(*args, crate::cpu_backend::CpuBackendChoice::Auto)
    }

    /// A PROPERTY's initial predicate false on x = 1, Init's second state: the liveness pass
    /// carries that state, which the check traces as TLC prints it, and the summary parses to
    /// the initial property's violation (exit 13), with or without the trace
    #[test]
    fn an_initial_property_violation_traces_the_state_the_pass_carries() {
        use warpspec_lir::meta::InitItem;
        use warpspec_trace::layout::{Lay, Pos, Ty, Var};
        let meta = ModelMeta::parse(json!({
            "name": "M", "words": 1, "init": [0, 1, 2], "init_generated": 3,
            "check_deadlock": false, "invariant_names": [],
            "inv_eval_error": 1u32 << 31, "inv_overflow": 1u32 << 30, "liveness": null,
            "symmetry": false,
        }))
        .expect("metadata");
        let model = Model {
            meta,
            msl: String::new(),
            defines: Vec::new(),
            pipeline_cache: None,
        };
        let x = Var {
            name: "x".into(),
            lay: Lay::Leaf {
                at: Pos {
                    word: 0,
                    off: 0,
                    width: 2,
                },
                ty: Ty::Int { lo: 0 },
            },
        };
        let layout = TraceLayout::Ready(
            warpspec_trace::Layout::new(1, vec![x], vec!["Next".into()], vec![]).expect("a layout"),
        );
        let at = InitItem::Kept(1);
        let summary = json!({
            "init": 3, "distinct": 2, "generated_all": 2, "depth": 1, "widest_level": 0,
            "seconds": 0.01, "distinct_per_s": 200.0, "generated_per_s": 200.0,
            "status": "property_violated", "kind": "initial", "property": "P",
        });
        let verdict = parse_runner(false, &summary.to_string(), "").verdict;
        assert_eq!(verdict.exit_code(crate::report::Mode::Exhaustive), 13);
        assert!(
            matches!(&verdict, Verdict::PropertyViolated { kind, property, .. } if kind == "initial" && property == "P"),
            "{verdict:?}"
        );
        let r = initial_trace(&model, &layout, "P", at).expect("a trace");
        assert_eq!(
            r.text,
            "Error: Property P is violated by the initial state:\nx = 1\n\n"
        );
        assert_eq!(r.json["trace"][0]["vars"], json!({"x": 1}));
        assert_eq!(r.json["trace"][0]["action"], "Initial predicate");
        // the pass never carries a pruned state, which the lowering refuses
        assert!(initial_trace(&model, &layout, "P", InitItem::Pruned(0)).is_err());
    }

    /// Walks whose buffers Metal cannot give go to the CPU with a capacity blocker under the
    /// auto choice, as the CUDA simulation's do, and `--gpu` refuses them with it; any other
    /// failure stops the check
    #[test]
    fn a_simulation_past_metal_s_memory_goes_to_the_cpu() {
        let oom = || {
            color_eyre::eyre::Report::new(AllocError(
                "the walks' states: Metal could not allocate 68719476736 bytes".into(),
            ))
        };
        let mut report = Draft::new(None);
        let stage = sim_off_gpu(&check(&["--simulate"]), &mut report, oom()).expect("to the CPU");
        assert!(matches!(stage, Stage::Then(Backend::Cpu)));
        let off = report.gpu_ineligible.expect("a blocker");
        assert_eq!(off.blockers[0].kind, Kind::Capacity);
        assert_eq!(
            off.blockers[0].subject.as_ref().map(|s| s.name.as_str()),
            Some("--num-traces")
        );
        assert_eq!(report.backend, Some("cpu"));

        let mut report = Draft::new(None);
        assert!(sim_off_gpu(&check(&["--simulate", "--gpu"]), &mut report, oom()).is_err());
        let refused = report.gpu_ineligible.expect("the blocker it refused with");
        assert_eq!(refused.blockers[0].kind, Kind::Capacity);

        let stop = sim_off_gpu(
            &check(&["--simulate"]),
            &mut Draft::new(None),
            color_eyre::eyre::eyre!("a command buffer failed"),
        )
        .err()
        .expect("any other failure stops the check");
        assert_eq!(stop.kind, StopKind::Runner);
    }

    /// An M4 Pro's limits: 28 GiB a buffer, a 36 GiB working set
    fn m4_pro() -> Limits {
        Limits {
            max_buffer: 28 << 30,
            working_set: 36 << 30,
            device: "Apple M4 Pro".into(),
        }
    }

    fn sized(buckets: u64, level_slots_log2: u32, cands: u64) -> compact::Options {
        compact::Options {
            buckets,
            level_slots_log2,
            chunk: cands / CHUNK_DIV,
            cands,
            group: GROUP,
            levels: false,
            spill: None,
        }
    }

    fn subject(b: &Blocker) -> Option<&str> {
        b.subject.as_ref().map(|s| s.name.as_str())
    }

    /// Each buffer past one Metal buffer names the flag that sized it, and a sum past the
    /// working set names none, since every flag adds to it
    #[test]
    fn compact_sizing_names_the_flag_past_the_gpus_limits() {
        let gpu = m4_pro();
        assert!(fits_compact(&gpu, &sized(1 << 24, 26, 1 << 24), 2, false, false).is_ok());

        let set = fits_compact(&gpu, &sized(1 << 32, 26, 1 << 24), 2, false, false).unwrap_err();
        assert_eq!(subject(&set), Some("--compact"));
        assert!(
            set.hint
                .contains("lower --compact to at most 469762048 buckets"),
            "{}",
            set.hint
        );
        assert!(set.hint.contains("--spill DIR"), "{}", set.hint);

        let level = fits_compact(&gpu, &sized(16, 32, 1 << 24), 1, true, false).unwrap_err();
        assert_eq!(subject(&level), Some("--slots"));
        // without --slots, --frontier sized the level table
        let level = fits_compact(&gpu, &sized(16, 32, 1 << 30), 1, false, true).unwrap_err();
        assert_eq!(subject(&level), Some("--frontier"));

        let cand = fits_compact(&gpu, &sized(16, 26, 1 << 30), 8, false, true).unwrap_err();
        assert_eq!(subject(&cand), Some("--frontier"));
        assert!(cand.reason.contains("candidate buffer"), "{}", cand.reason);

        // a 16 GiB set and 8 GiB candidate and miss buffers each fit a buffer, but the 37.5
        // GiB they take with the rest do not fit the working set
        let sum = fits_compact(&gpu, &sized(1 << 28, 26, 1 << 28), 4, false, true).unwrap_err();
        assert_eq!(subject(&sum), None);
        assert!(sum.reason.contains("working set"), "{}", sum.reason);
    }

    /// Without --frontier, a 512-word state takes fewer candidates than 2^24, whose 64 GiB
    /// candidate buffer no Metal buffer holds, and a narrow state keeps 2^24
    #[test]
    fn default_candidates_fit_the_gpu_for_the_state_width() {
        let gpu = m4_pro();
        let narrow = default_cands(&gpu, 2, 1 << 24, None, None);
        assert_eq!(narrow.cands, DEFAULT_CANDS);
        assert_eq!(narrow.level_slots_log2, 26);

        let wide = default_cands(&gpu, 512, 1 << 24, None, None);
        assert_eq!(wide.cands, 1 << 22);
        assert!(fits_compact(&gpu, &wide, 512, false, false).is_ok());
        // 2^24 candidates at 512 words do not fit one buffer
        let full = compact_options(1 << 24, None, DEFAULT_CANDS, None);
        assert!(fits_compact(&gpu, &full, 512, false, false).is_err());

        // a fixed --slots table keeps its size as the candidates halve
        let fixed = default_cands(&gpu, 512, 1 << 24, Some(20), None);
        assert_eq!(fixed.level_slots_log2, 20);
        assert!(fits_compact(&gpu, &fixed, 512, true, false).is_ok());

        // a compact set that alone fills the working set leaves the check to name it
        let full_set = default_cands(&gpu, 2, 1 << 32, None, None);
        assert_eq!(full_set.cands, MIN_DEFAULT_CANDS);
        let b = fits_compact(&gpu, &full_set, 2, false, false).unwrap_err();
        assert_eq!(subject(&b), Some("--compact"));
    }

    /// Where the Metal search kept x = 2 for the view of cli/tests/specs/ViewShared.tla and
    /// failed Inv, the trace search, in Next's order, keeps x = 1 and cannot reach it: it
    /// says so, and leaves the violation standing, rather than call it a bug
    #[test]
    fn a_trace_that_keeps_another_state_for_a_view_says_so() {
        let msl = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/view_shared.metal");
        let (model, layout) = load(&msl).map_err(|s| s.message).expect("loads");
        assert!(model.meta.view);
        // the trace runs on the GPU, which a VM's paravirtual device is not one Metal accepts;
        // gpu_trace's tests check the note on every platform
        if let Err(e) = MetalGpu::new() {
            eprintln!("skipping: {e:#}");
            return;
        }
        let inv = Failure::Invariant {
            code: 1,
            kind: warpspec_trace::InvKind::Violated,
            name: "Inv".into(),
        };
        assert_eq!(
            // the trace ends at a kept state, so it reads no generated Rust
            trace(&model, &layout, &inv, 1000, Path::new("unused.rs")).err(),
            Some(NoTrace::Final(gpu_trace::unreached_under_view()))
        );
    }

    /// The count limits hold whatever memory the GPU has
    #[test]
    fn frontier_past_the_kernels_counts_is_refused() {
        assert!(frontier_too_large(MAX_FRONTIER).is_none());
        let b = frontier_too_large(MAX_FRONTIER + 1).expect("past the count");
        assert_eq!(subject(&b), Some("--frontier"));
    }

    /// A generator from before the Metal liveness pass wrote `live` where `liveness` now is;
    /// its metadata still loads, the safety-only model searching on Metal and a model with
    /// PROPERTIES left to the CPU
    #[test]
    fn older_metadata_still_loads() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let msl = dir.path().join("model.metal");
        std::fs::write(&msl, "// the model").expect("write the MSL");
        let load_with = |live: bool| {
            let meta = json!({
                "name": "Old", "words": 1, "init": [0], "init_generated": 1,
                "check_deadlock": true, "invariant_names": ["Safe"],
                "inv_eval_error": 1u32 << 31, "inv_overflow": 1u32 << 30, "live": live,
                "symmetry": false, "layout_error": "no layout",
            });
            std::fs::write(msl.with_extension("json"), meta.to_string()).expect("write the JSON");
            load(&msl).map_err(|s| s.message)
        };
        let (model, layout) = load_with(false).expect("loads");
        assert_eq!(model.meta.name, "Old");
        assert_eq!(model.meta.invariant_names, ["Safe"]);
        assert_eq!(model.meta.liveness, None);
        assert!(matches!(layout, TraceLayout::Unavailable(why) if why == "no layout"));
        let (model, _) = load_with(true).expect("loads");
        assert!(matches!(
            model.meta.liveness,
            Some(Liveness::Unsupported(_))
        ));
    }
}
