//! The CUDA liveness pass in a check: warpspec-ptx writes its kernels from the generator's
//! Rust model beside the search's, and once the safety search has counted the states and
//! steps, `warpspec_cuda::live` records the state graph and checks the temporal PROPERTIES on
//! the GPU. Only the direct PTX build has the pass: a model NVRTC compiles, one whose atoms
//! the lowering refused, a graph past the GPU's memory and a level whose failures the GPU
//! cannot order go to the CPU under the auto choice, and `--gpu` refuses them. The verdict
//! reads as the CPU runner's, and a violation goes to the CPU runner for its trace, as the
//! safety search's do

use serde_json::json;
use warpspec_cuda::live::{self, LiveError, LiveKernels, Verdict};
use warpspec_cuda::search::{ERR_DEADLOCK, ERR_ENCODING, ERR_INVARIANT, Options, Searched};
use warpspec_cuda::{CompileError, Model};
use warpspec_lir::gpu::{Blocker, Kind, SubjectKind};
use warpspec_lir::meta::{Liveness, ModelMeta};

use crate::backend::GpuToolchain;
use crate::check::CheckOptions;
use crate::cuda::Ran;
use crate::outcome::{Stop, StopKind};

/// The error bits of a safety search that stopped on the spec rather than on a limit
const SPEC_ERRS: u64 = ERR_INVARIANT | ERR_ENCODING | ERR_DEADLOCK;

const SKIP: &str = "rerun with --skip-liveness to check safety on the GPU, leaving the liveness PROPERTIES unchecked";

/// Whether the check runs the liveness pass the cfg's PROPERTIES need
pub fn needed(opts: &CheckOptions, meta: &ModelMeta) -> bool {
    meta.live()
        && meta.view_actions().is_none()
        && !opts.generator.skip_liveness
        && opts.simulate.is_none()
}

/// What keeps the model's liveness pass off the GPU before anything compiles, given whether
/// NVRTC builds the kernels; a flag the pass cannot run under stops the check
pub fn refusal(
    opts: &CheckOptions,
    meta: &ModelMeta,
    nvrtc: bool,
) -> Result<Option<Blocker>, Stop> {
    if !needed(opts, meta) {
        return Ok(None);
    }
    match &meta.liveness {
        // the generator's eligibility names each PROPERTY this blocks, so only metadata from
        // another generator gets here
        Some(Liveness::Unsupported(why)) => Ok(Some(Blocker::new(
            Kind::Liveness,
            format!(
                "the cfg's PROPERTIES need the liveness pass, which the CUDA backend cannot run for this model: {why}"
            ),
            SKIP,
        ))),
        // the CPU runner refuses this too, so the CPU is no way out
        Some(Liveness::Lowered(_)) if opts.compact.is_some() => {
            let why = crate::capability::support(
                crate::capability::Engine::Cuda,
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
        Some(Liveness::Lowered(_)) if nvrtc => Ok(Some(no_nvrtc_pass(NvrtcBy::Chosen))),
        _ => Ok(None),
    }
}

/// Why NVRTC would compile a model's kernels
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvrtcBy {
    /// `WARPSPEC_CUDA_BACKEND=nvrtc`, which unsetting gives the direct PTX backend back
    Chosen,
    /// The default backend's fallback, taken only once direct PTX has refused the model
    Fallback,
}

/// The blocker of a model with liveness PROPERTIES whose kernels NVRTC would compile, for the
/// reason `by`
pub fn no_nvrtc_pass(by: NvrtcBy) -> Blocker {
    let hint = match by {
        NvrtcBy::Chosen => {
            format!("unset WARPSPEC_CUDA_BACKEND to write the kernels as PTX, or {SKIP}")
        }
        // direct PTX has refused already, so only skipping the pass keeps the check on the GPU
        NvrtcBy::Fallback => SKIP.to_string(),
    };
    Blocker::new(
        Kind::Liveness,
        "the cfg's PROPERTIES need the liveness pass, which CUDA runs only with the kernels warpspec-ptx writes, not NVRTC's",
        hint,
    )
}

/// What keeps a safety search with `o` from sizing the liveness pass before it starts: a
/// fixed `--frontier` smaller than Init stops it at once, and the CPU, which ignores
/// `--frontier`, may meet a failure TLC reports before that
pub fn frontier_too_small(meta: &ModelMeta, o: &Options) -> Option<Blocker> {
    let init = meta.init_states() as u64;
    (init > o.max_frontier).then(|| {
        Blocker::new(
            Kind::Capacity,
            format!(
                "--frontier {}: the safety search that sizes the CUDA liveness pass cannot start, as Init has {init} states",
                o.max_frontier
            ),
            format!("raise --frontier to {init} or more, or leave it out so it grows"),
        )
        .about(SubjectKind::Flag, "--frontier")
    })
}

/// The liveness kernels of `model` from its Rust `src`, or the blocker that keeps the pass off
/// the GPU
pub fn compile(
    model: &Model,
    src: &str,
    tc: &GpuToolchain,
    cache: Option<&warpspec_cachefile::CacheDir>,
) -> Result<Result<LiveKernels, Blocker>, Stop> {
    match live::compile_direct_live(model, src, &tc.arch, cache) {
        Ok(k) => Ok(Ok(k)),
        Err(CompileError::Direct(b)) => Ok(Err(b)),
        Err(e @ CompileError::ArchTooOld { .. }) => {
            Ok(Err(crate::cuda::arch_too_old(&e, tc, true)))
        }
        Err(e) => Err(Stop::new(StopKind::Build, e.to_string())),
    }
}

/// How the pass ended
pub enum Live {
    /// It ran as far as the runner's formats report, a verdict or a stop
    Ran(Ran),
    /// It cannot give the verdict, for the reason given: the CPU checks the model instead
    Cpu(Blocker),
}

/// Runs the liveness pass of `kernels` sized by the safety search `pre`, which searched with
/// `o`
pub fn run(
    meta: &ModelMeta,
    kernels: &LiveKernels,
    tc: &GpuToolchain,
    o: &Options,
    pre: Searched,
) -> Result<Live, Stop> {
    let Some(lm) = kernels.model.live_meta() else {
        return Err(Stop::new(
            StopKind::Runner,
            "the CUDA liveness pass's model has no lowered liveness pass",
        ));
    };
    // the recording stops where the safety search stops on the spec, or sooner on a property.
    // A safety search that stopped for anything else, such as a full table, sizes nothing,
    // and a failure it found need not be the first one TLC reports: an initial or `[][A]_v`
    // property can fail before it
    if let Some(stop) = pre.stop
        && stop.err & !SPEC_ERRS != 0
    {
        return Ok(Live::Cpu(Blocker::new(
            Kind::Capacity,
            format!(
                "the safety search that sizes the CUDA liveness pass stopped early: {}",
                meta.stop_message(&stop).replace("checker error: ", "")
            ),
            "raise --slots, or leave it out so the table grows",
        )));
    }
    let t = pre.totals;
    let lo = live::Options {
        states: t.distinct,
        edges: t.gen_in.saturating_sub(meta.init_states() as u64),
        deadlock: o.deadlock,
        device: o.device,
    };
    let fits = |what: String| {
        Live::Cpu(Blocker::new(
            Kind::Capacity,
            format!("the CUDA liveness pass does not fit: {what}"),
            format!(
                "shrink the state graph with smaller CONSTANTS or a tighter CONSTRAINT in the .cfg, or {SKIP}"
            ),
        ))
    };
    let out = match live::run_cuda(kernels, &lo) {
        Ok(o) => o,
        Err(LiveError::TooLarge(e)) => return Ok(fits(e)),
        Err(e @ LiveError::TableFull { .. }) => return Ok(fits(e.to_string())),
        Err(LiveError::Device(e)) => {
            return Ok(Live::Cpu(Blocker::new(
                Kind::Device,
                format!("the CUDA driver cannot run the liveness pass: {e}"),
                "install or update the NVIDIA driver so `nvidia-smi` lists the GPU",
            )));
        }
        Err(LiveError::Load(e)) => {
            return Ok(Live::Cpu(Blocker::new(
                Kind::KernelCompile,
                format!("the CUDA driver could not load the liveness kernels: {e}"),
                format!(
                    "set WARPSPEC_ARCH to this GPU's architecture if it is not {}, or update the NVIDIA driver",
                    tc.arch
                ),
            )));
        }
        Err(LiveError::Failed(msg)) => {
            return Ok(Live::Ran(Ran {
                success: false,
                stdout: String::new(),
                stderr: format!("Error: {msg}"),
                seconds: pre.setup_s + pre.seconds,
                stopped: None,
                stop: None,
                stopped_bfs: None,
            }));
        }
    };
    // the safety search reports the sizes its table and frontiers grew to
    let mut sized = pre.extra;
    if sized.get("slots").is_none() {
        sized["slots"] = json!(o.slots);
    }
    sized["seconds"] = json!(pre.seconds);
    let tot = out.totals;
    let secs = pre.seconds + out.search_s + out.check_s;
    let per_s = secs.max(1e-9);
    let mut summary = json!({
        "spec": meta.name, "mode": "cuda-liveness", "generated_model": true,
        "state_bytes": meta.words * 8, "init": tot.init,
        "init_generated": meta.init_generated,
        "distinct": tot.distinct, "generated_all": tot.gen_all, "generated_in_model": tot.gen_in,
        "depth": tot.depth, "widest_level": tot.widest, "seconds": secs,
        "distinct_per_s": tot.distinct as f64 / per_s, "generated_per_s": tot.gen_all as f64 / per_s,
        "extra": {
            "device": format!("{} ({})", out.device, tc.arch),
            "compile_s": kernels.compile_s, "setup_s": pre.setup_s + out.setup_s,
            "safety_search": sized,
            "liveness": {
                "states": tot.distinct, "steps": out.steps, "checks": lm.checks.len(),
                "fairness": lm.fair.len(), "slots": out.slots, "search_s": out.search_s,
                "check_s": out.check_s, "product_nodes": out.product_nodes,
                "launches": out.launches,
            },
        },
    });
    let mut ran = Ran {
        success: false,
        stdout: String::new(),
        stderr: String::new(),
        seconds: pre.setup_s + pre.seconds + out.setup_s + out.search_s + out.check_s,
        stopped: None,
        stop: None,
        stopped_bfs: None,
    };
    match out.verdict {
        Verdict::Holds => {
            summary["status"] = json!("ok");
            ran.success = true;
            ran.stdout = summary.to_string();
        }
        Verdict::Stopped(stop) => {
            ran.stdout = crate::outcome::gpu_stop_record(meta, &stop).to_string();
            ran.stderr = format!("Error: {}", meta.stop_message(&stop));
            ran.stopped = Some(json!({"extra": summary["extra"]}));
            ran.stopped_bfs = crate::outcome::BfsTotals::of_stop(meta, &stop);
            // the same failure the safety search's kernels stop on, so the GPU can trace it
            ran.stop = Some(stop);
        }
        // TLC follows a temporal atom's error on an initial state with a second pass over
        // Init, with every check forced, which decides its report: the CPU replays it
        Verdict::AtomError(e) if e.phase == warpspec_lir::meta::AtomPhase::Initial => {
            return Ok(Live::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "the CUDA liveness pass found an error evaluating {} on an initial state, after which TLC checks Init again, which only the CPU replays",
                    e.atom
                ),
                SKIP,
            )));
        }
        // the kernels evaluate no atom's checks apart, so the CPU pass tells a false Assert
        // from another error the search meets, as TLC exits apart on them, and gives the
        // behavior TLC prints
        Verdict::AtomError(e) if e.phase == warpspec_lir::meta::AtomPhase::Search => {
            return Ok(Live::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "evaluating the liveness atom {} raised an error, which the CUDA liveness pass cannot tell apart as TLC does, nor trace",
                    e.atom
                ),
                SKIP,
            )));
        }
        Verdict::AtomError(e) => {
            ran.stdout = crate::outcome::liveness_atom_error_record(&e).to_string();
            if let warpspec_lir::meta::AtomPhase::Init(cut) = e.phase {
                ran.stopped_bfs = Some(crate::outcome::BfsTotals::of_init_cutoff(cut));
            }
        }
        Verdict::InitialViolated(property) => {
            summary["status"] = json!("property_violated");
            summary["kind"] = json!("initial");
            summary["property"] = json!(property);
            ran.stdout = summary.to_string();
        }
        Verdict::Temporal {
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
        }
        Verdict::Unordered(why) => {
            return Ok(Live::Cpu(Blocker::new(
                Kind::Liveness,
                format!(
                    "the CUDA liveness pass cannot tell which failure TLC reports first: {why}, and the GPU keeps no order within a depth"
                ),
                SKIP,
            )));
        }
    }
    Ok(Live::Ran(ran))
}
