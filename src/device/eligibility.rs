//! Choose a device before search and keep its refusal separate from CPU selection
use super::{BOUNDED_REASON, Path, execute};
use crate::{
    device::{
        Backend, ConstraintNames, CudaCompiler, DeviceStop, Mismatch, cpu_blocker, run_package,
    },
    report,
    request::{Backend as Selection, Cpu, CudaBackend},
    runner::canonical,
};
use serde::Serialize;
use std::time::Instant;
use warpspec_abi::stop::StopKind;
use warpspec_abi::wire::NonEmpty;
use warpspec_abi::wire::claim::{SearchExit, Stop as ClaimStop};
use warpspec_gen::pipeline::{
    self, CheckKind, CompileOptions, CompileRequest, CompileTarget, DeclineReason,
    lower::LowerError,
};
use warpspec_interp::{
    BoundClaim, CompiledRegisters, CompiledSeenStates, ReadyRun, Recorded, Stop,
};
use warpspec_lir::{
    Blocker,
    gpu::{Kind, SubjectKind},
};

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Platform {
    Metal,
    Cuda,
}

impl Platform {
    fn label(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Refused,
    CpuFallback,
}

#[derive(Serialize)]
pub(crate) struct Decline {
    backend: Platform,
    outcome: Outcome,
    blockers: [Blocker; 1],
}

impl Decline {
    pub(crate) fn is_refused(&self) -> bool {
        self.outcome == Outcome::Refused
    }

    pub(crate) fn is_fallback(&self) -> bool {
        self.outcome == Outcome::CpuFallback
    }

    pub(crate) fn stop_kind(&self) -> StopKind {
        match self.blockers[0].kind {
            Kind::Device => StopKind::GpuUnavailable,
            Kind::KernelCompile => StopKind::Build,
            Kind::Capacity => StopKind::Capacity,
            Kind::WideInteger { .. }
            | Kind::UnsupportedConstruct
            | Kind::Liveness
            | Kind::Mode
            | Kind::CpuOnlyBuiltin
            | Kind::InternedHandle
            | Kind::PrunedChecks => StopKind::Runner,
        }
    }

    pub(crate) fn hint(&self) -> Option<&str> {
        let hint = self.blockers[0].hint.as_str();
        (!hint.is_empty()).then_some(hint)
    }

    pub(crate) fn note(&self) -> String {
        format!(
            "note: {} GPU ineligible ({}); falling back to CPU",
            self.backend.label(),
            self.blockers[0].reason
        )
    }
}

fn platform(cuda: Option<CudaBackend>) -> Platform {
    if cfg!(target_os = "macos") && cuda.is_none() {
        Platform::Metal
    } else {
        Platform::Cuda
    }
}

pub(super) fn mode(cuda: Option<CudaBackend>, why: &str, output: &mut report::Output) -> Stop {
    refuse(platform(cuda), cpu_blocker(Kind::Mode, why), output)
}

pub(super) fn mode_without_cpu(
    cuda: Option<CudaBackend>,
    why: &str,
    output: &mut report::Output,
) -> Stop {
    refuse(
        platform(cuda),
        Blocker::new(Kind::Mode, why.to_owned(), ""),
        output,
    )
}

fn refuse(backend: Platform, why: Blocker, output: &mut report::Output) -> Stop {
    let stop = Stop::Unsupported(why.reason.clone());
    output.decline = Some(Decline {
        backend,
        outcome: Outcome::Refused,
        blockers: [why],
    });
    stop
}

enum Attempt<T> {
    Claim(T),
    Declined(Blocker),
    // broken evidence or an internal device/claim defect stops in both forced and automatic modes
    Damaged(Stop),
}

fn settle_attempt<S, T>(
    attempt: Attempt<T>,
    state: S,
    backend: Platform,
    forced: bool,
    output: &mut report::Output,
    on_claim: impl FnOnce(S, T) -> Result<report::Completion, Stop>,
    on_fallback: impl FnOnce(S, &mut report::Output) -> Result<report::Completion, Stop>,
) -> Result<report::Completion, Stop> {
    match attempt {
        Attempt::Claim(claim) => on_claim(state, claim),
        Attempt::Damaged(stop) => Err(stop),
        Attempt::Declined(why) if forced => Err(refuse(backend, why, output)),
        Attempt::Declined(why) => {
            output.decline = Some(Decline {
                backend,
                outcome: Outcome::CpuFallback,
                blockers: [why],
            });
            on_fallback(state, output)
        }
    }
}

pub(super) fn dispatch(
    ready: ReadyRun<'_, Recorded>,
    selection: Selection,
    bounded: bool,
    opts: CompileOptions,
    cache: Option<&crate::cache::Store>,
    output: &mut report::Output,
) -> Result<report::Completion, Stop> {
    let (cuda, fallback_cpu, forced) = match selection {
        Selection::Cpu(cpu) => return execute(ready, cpu, bounded, opts, cache, output),
        // an explicit non-auto --cpu-backend selects that CPU engine directly
        Selection::Automatic {
            cpu: cpu @ (Cpu::Interp | Cpu::Jit | Cpu::Rustc),
            ..
        } => return execute(ready, cpu, bounded, opts, cache, output),
        Selection::Automatic {
            cpu: Cpu::Auto,
            cuda,
        } => (cuda, Cpu::Auto, false),
        Selection::Gpu { cuda } => (cuda, Cpu::Auto, true),
    };
    let backend = platform(cuda);
    let outcome = match (backend, cuda) {
        (_, Some(CudaBackend::Oxide)) => Attempt::Declined(
            cpu_blocker(Kind::Mode, "unsupported CUDA compiler: oxide")
                .about(SubjectKind::Env, "WARPSPEC_CUDA_BACKEND"),
        ),
        (Platform::Metal, _) => attempt(&ready, Backend::Metal, bounded, opts, cache, output),
        (Platform::Cuda, Some(CudaBackend::Nvrtc)) => attempt(
            &ready,
            Backend::Cuda(CudaCompiler::Nvrtc),
            bounded,
            opts,
            cache,
            output,
        ),
        (Platform::Cuda, _) => attempt(
            &ready,
            Backend::Cuda(CudaCompiler::DirectPtx),
            bounded,
            opts,
            cache,
            output,
        ),
    };
    settle_attempt(
        outcome,
        ready,
        backend,
        forced,
        output,
        |ready, claim| {
            let (run, verified) = ready.accept_claim(claim)?;
            Ok(report::Completion::finished(run.finish(verified)?))
        },
        |ready, output| execute(ready, fallback_cpu, bounded, opts, cache, output),
    )
}

fn unsupported(why: impl ToString) -> Blocker {
    cpu_blocker(Kind::UnsupportedConstruct, why)
}

fn compile_error(error: DeclineReason) -> Blocker {
    let kind = match &error {
        DeclineReason::UncompiledCheck {
            kind: CheckKind::Temporal,
            name,
        } => return cpu_blocker(Kind::Liveness, &error).about(SubjectKind::Property, name),
        DeclineReason::Encoding { name, .. } => {
            return cpu_blocker(Kind::Capacity, &error).about(SubjectKind::Variable, name);
        }
        DeclineReason::Budget { .. }
        | DeclineReason::ResourceLimit { .. }
        | DeclineReason::LayoutLimit { .. } => Kind::Capacity,
        // no initial state exists to start a device search
        DeclineReason::InitialEvaluation => Kind::Mode,
        DeclineReason::UnsupportedEffect { .. } => Kind::CpuOnlyBuiltin,
        DeclineReason::UncompiledCheck {
            kind: CheckKind::Init | CheckKind::Invariant | CheckKind::Action,
            name,
        } => return unsupported(&error).about(SubjectKind::Property, name),
        DeclineReason::UnsupportedFeature { .. }
        | DeclineReason::IdentitySensitive { .. }
        | DeclineReason::StartupAdmission { .. }
        | DeclineReason::UnboundedRecursion { .. } => Kind::UnsupportedConstruct,
    };
    cpu_blocker(kind, error)
}

fn no_gpu_env() -> Option<Blocker> {
    std::env::var_os("WARPSPEC_NO_GPU")
        .is_some_and(|v| !v.is_empty())
        .then(|| {
            Blocker::new(
                Kind::Device,
                "WARPSPEC_NO_GPU is set",
                "unset WARPSPEC_NO_GPU (it keeps every check off the GPU)",
            )
            .about(SubjectKind::Env, "WARPSPEC_NO_GPU")
        })
}

fn probe_device(target: Backend) -> Result<(), Blocker> {
    if let Some(b) = no_gpu_env() {
        return Err(b);
    }
    match target {
        Backend::Metal => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                warpspec_metal::runtime::Gpu::new()
                    .map(|_| ())
                    .map_err(|e| cpu_blocker(Kind::Device, e))
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                Err(cpu_blocker(Kind::Device, crate::device::metal::UNAVAILABLE))
            }
        }
        Backend::Cuda(_) => {
            // checked before any kernel is built, so a bad value stops the check naming the
            // variable rather than reading as a driver that refused the model's PTX
            if let Err(reason) = warpspec_cuda::driver::ptx_opt_level() {
                return Err(Blocker::new(
                    Kind::Device,
                    reason,
                    "set WARPSPEC_PTX_OPT_LEVEL to a level from 0 to 4, or unset it for the driver's default (4)",
                )
                .about(SubjectKind::Env, "WARPSPEC_PTX_OPT_LEVEL"));
            }
            let count = warpspec_cuda::driver::Driver::load()
                .and_then(|driver| driver.device_count())
                .map_err(|e| cpu_blocker(Kind::Device, e))?;
            if count == 0 {
                return Err(cpu_blocker(Kind::Device, "no CUDA device found"));
            }
            Ok(())
        }
    }
}

fn constraint_names(
    (state, action): (Vec<Option<&str>>, Vec<Option<&str>>),
) -> Result<ConstraintNames, Blocker> {
    let parse = |list: Vec<Option<&str>>, what: &str| {
        list.into_iter()
            .map(|name| {
                name.and_then(|n| NonEmpty::try_from(n.to_owned()).ok())
                    .ok_or_else(|| unsupported(format!("unnamed {what} constraint")))
            })
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(ConstraintNames {
        state: parse(state, "state")?,
        action: parse(action, "action")?,
    })
}

// pre-execution, capacity, and known GPU evidence-format declines may retry on CPU (GPU
// models have no effects); driver faults, metadata corruption, and contradictory evidence
// stop in both forced and automatic modes
fn attempt<'a>(
    ready: &ReadyRun<'a, Recorded>,
    target: Backend,
    bounded: bool,
    opts: CompileOptions,
    cache: Option<&crate::cache::Store>,
    output: &mut report::Output,
) -> Attempt<BoundClaim<'a>> {
    if bounded {
        return Attempt::Declined(cpu_blocker(Kind::Mode, BOUNDED_REASON));
    }
    let snapshot = match ready.snapshot() {
        Ok(s) => s.clone(),
        Err(e) => return Attempt::Declined(unsupported(e)),
    };
    let input = match snapshot.compiler_input(CompileRequest::verdict(CompileTarget::Gpu)) {
        Ok(i) => i,
        Err(e) => return Attempt::Declined(unsupported(e)),
    };
    // check cheap obligation/feature blockers before probing hardware or compiling GPU code
    if let Some(first) = input.checks.temporal.first() {
        return Attempt::Declined(
            cpu_blocker(
                Kind::Liveness,
                format!(
                    "temporal property {} is not supported on GPU",
                    first.source.name
                ),
            )
            .about(SubjectKind::Property, &first.source.name),
        );
    }
    if input.plan.view.is_some() && !input.permutations.is_empty() {
        return Attempt::Declined(unsupported(
            "GPU search does not support VIEW with SYMMETRY",
        ));
    }
    let Some(registers) = ready.prove_unused() else {
        return Attempt::Declined(unsupported("finalizers need registers"));
    };
    let Some(seen) = ready.prove_unused() else {
        return Attempt::Declined(unsupported("finalizers need seen states"));
    };
    let constraints = match constraint_names(input.constraint_names()) {
        Ok(c) => c,
        Err(b) => return Attempt::Declined(b),
    };
    if let Err(b) = probe_device(target) {
        return Attempt::Declined(b);
    }
    let package = match pipeline::compile(&input, opts) {
        Ok(package) => package,
        Err(LowerError::Declined(reason)) => return Attempt::Declined(compile_error(reason)),
        Err(LowerError::Internal(error)) => {
            return Attempt::Damaged(Stop::Unsupported(format!("compiler defect: {error}")));
        }
    };
    let Some(model) = package.lir() else {
        return Attempt::Damaged(Stop::Unsupported(Mismatch::Package.to_string()));
    };
    if model.meta.view && model.meta.symmetry {
        return Attempt::Declined(unsupported(
            "GPU search does not support VIEW with SYMMETRY",
        ));
    }
    let Some(bound) = ready.bind_input(&input) else {
        return Attempt::Damaged(Stop::Unsupported(
            "compiler input belongs to another run".into(),
        ));
    };
    let words = model.meta.words;
    let request = match ready.claim_request_words(&bound, words) {
        Ok(req) => req,
        Err(e) => return Attempt::Declined(unsupported(e.message())),
    };
    let started = Instant::now();
    let session = match target {
        Backend::Cuda(compiler) => cache.and_then(|store| store.cuda_session(compiler)),
        Backend::Metal => None,
    };
    let exit = match run_package(target, &package, request, constraints, session) {
        Ok(exit) => exit,
        Err(error) => return classify_device_stop(error),
    };
    if let SearchExit::Stopped(stop) = exit.claim().outcome() {
        return classify_claim_stop(&stop.reason);
    }
    let Some(name) = exit.device.clone() else {
        return Attempt::Damaged(Stop::Unsupported(
            "GPU search returned a claim without a device name".into(),
        ));
    };
    output.start_at(Path::Device(target, name), started);
    match ready.bind_packed_claim(
        &bound,
        words,
        exit.into_claim(),
        CompiledRegisters::Unused(registers),
        CompiledSeenStates::Unused(seen),
        |state| canonical(package.layout(), &input.startup.tree, state),
    ) {
        Ok(claim) => Attempt::Claim(claim),
        Err(stop) => Attempt::Damaged(stop),
    }
}

fn classify_claim_stop<T>(reason: &ClaimStop) -> Attempt<T> {
    match reason {
        ClaimStop::Capacity { limit } => Attempt::Declined(cpu_blocker(
            Kind::Capacity,
            format!("GPU search reached its {} capacity limit", limit.as_wire()),
        )),
        ClaimStop::Encoding { site } => Attempt::Declined(cpu_blocker(
            Kind::UnsupportedConstruct,
            format!("GPU encoding overflow at site {site}"),
        )),
        ClaimStop::Refusal { reason } => {
            Attempt::Declined(cpu_blocker(Kind::UnsupportedConstruct, reason.as_str()))
        }
        ClaimStop::Internal { message } => Attempt::Damaged(Stop::Unsupported(format!(
            "GPU search failed: {}",
            message.as_str()
        ))),
    }
}

fn classify_device_stop<T>(error: DeviceStop) -> Attempt<T> {
    match error.into_decline_blocker() {
        Ok(b) => Attempt::Declined(b),
        Err(damaged) => Attempt::Damaged(Stop::Unsupported(damaged.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Evidence, Metadata, Mismatch};
    use std::num::NonZeroU64;
    use warpspec_abi::SiteRef;
    use warpspec_abi::stop::CapacityKind;
    use warpspec_abi::wire::claim::ClaimError;
    use warpspec_gpu::Inconsistency;
    use warpspec_gpu::trace::OrderedRecordError;

    #[test]
    fn generation_and_layout_limits_are_capacity_blockers_before_search() {
        use warpspec_gen::pipeline::types::{Budget, EncodingLimit, GenerationLimit};
        for what in [Budget::CodeBytes, Budget::Temporaries] {
            let blocker = compile_error(DeclineReason::Budget {
                what,
                size: 6,
                limit: GenerationLimit::Requested(NonZeroU64::new(5).unwrap()),
            });
            assert_eq!(blocker.kind, Kind::Capacity);
        }
        let blocker = compile_error(DeclineReason::Encoding {
            name: "x".into(),
            limit: EncodingLimit::Integer {
                bits: 7,
                available: 6,
            },
        });
        assert_eq!(blocker.kind, Kind::Capacity);
        let subject = blocker.subject.unwrap();
        assert_eq!(subject.kind, SubjectKind::Variable);
        assert_eq!(subject.name, "x");
        assert_eq!(
            compile_error(DeclineReason::InitialEvaluation).kind,
            Kind::Mode
        );
    }

    #[test]
    fn broken_evidence_and_internal_errors_are_damaged_not_declines() {
        for err in [
            DeviceStop::Driver("checker error: visited set inconsistency".into()),
            DeviceStop::Evidence(Evidence::DisplayOnly),
            DeviceStop::Evidence(Evidence::Device(Inconsistency::EmptyStop)),
            DeviceStop::Evidence(Evidence::Broken(0)),
            DeviceStop::Evidence(Evidence::UnknownInvariant(0)),
            DeviceStop::Evidence(Evidence::Code(0)),
            DeviceStop::Evidence(Evidence::Index),
            DeviceStop::Evidence(Evidence::OrderedRecord(OrderedRecordError::Length)),
            DeviceStop::Evidence(Evidence::OrderedRecord(OrderedRecordError::Outcome {
                at: 0,
            })),
            DeviceStop::Evidence(Evidence::OrderedRecord(OrderedRecordError::Copy { at: 0 })),
            DeviceStop::Evidence(Evidence::OrderedRecord(OrderedRecordError::Fault {
                at: 0,
                code: 0,
            })),
            DeviceStop::Evidence(Evidence::OrderedRecord(OrderedRecordError::Site {
                at: 0,
                site: SiteRef::Fork,
            })),
            DeviceStop::Claim(ClaimError::Evidence),
            DeviceStop::Request(Mismatch::Model),
            DeviceStop::Metadata(Metadata::NoSlots),
        ] {
            assert!(
                matches!(classify_device_stop::<()>(err), Attempt::Damaged(_)),
                "expected Damaged stop"
            );
        }
        let Attempt::Damaged(Stop::Unsupported(msg)) =
            classify_claim_stop::<()>(&ClaimStop::Internal {
                message: "kernel fault".to_owned().try_into().unwrap(),
            })
        else {
            panic!("expected Damaged stop");
        };
        assert_eq!(msg, "GPU search failed: kernel fault");
    }

    #[test]
    fn unsupported_gpu_evidence_formats_are_declines_not_damage() {
        for evidence in [
            Evidence::InitView,
            Evidence::UnraisedInvariant(0),
            Evidence::PrunedProperty(0),
            Evidence::OrderedRecord(OrderedRecordError::Constraint { at: 0 }),
            Evidence::OrderedRecord(OrderedRecordError::Unassigned { at: 0 }),
            Evidence::OrderedRecord(OrderedRecordError::Site {
                at: 0,
                site: SiteRef::Generated,
            }),
        ] {
            let Attempt::Declined(b) = classify_device_stop::<()>(DeviceStop::Evidence(evidence))
            else {
                panic!("expected Declined for unsupported GPU evidence");
            };
            assert_eq!(b.kind, Kind::UnsupportedConstruct);
            assert_eq!(b.hint, "run with --cpu");
        }
    }

    #[test]
    fn pre_execution_and_capacity_stops_are_declines_with_specific_stop_kinds() {
        let cases = [
            (
                DeviceStop::Device("no GPU".into()),
                Kind::Device,
                StopKind::GpuUnavailable,
            ),
            (
                DeviceStop::Load("compile failed".into()),
                Kind::KernelCompile,
                StopKind::Build,
            ),
            (
                DeviceStop::Memory("out of VRAM".into()),
                Kind::Capacity,
                StopKind::Capacity,
            ),
            (
                DeviceStop::Request(Mismatch::Liveness),
                Kind::Liveness,
                StopKind::Runner,
            ),
        ];
        for (err, expected_kind, expected_stop_kind) in cases {
            let Attempt::Declined(b) = classify_device_stop::<()>(err) else {
                panic!("expected Declined");
            };
            assert_eq!(b.kind, expected_kind);
            let decline = Decline {
                backend: Platform::Cuda,
                outcome: Outcome::Refused,
                blockers: [b],
            };
            assert_eq!(decline.stop_kind(), expected_stop_kind);
        }
        let Attempt::Declined(cap) = classify_claim_stop::<()>(&ClaimStop::Capacity {
            limit: CapacityKind::TableFull,
        }) else {
            panic!("expected Declined for Capacity");
        };
        assert_eq!(cap.kind, Kind::Capacity);
        assert_eq!(
            cap.reason,
            "GPU search reached its table_full capacity limit"
        );
        let Attempt::Declined(enc) = classify_claim_stop::<()>(&ClaimStop::Encoding {
            site: NonZeroU64::new(7).unwrap(),
        }) else {
            panic!("expected Declined for Encoding");
        };
        assert_eq!(enc.kind, Kind::UnsupportedConstruct);
        assert_eq!(enc.reason, "GPU encoding overflow at site 7");
        let decline = Decline {
            backend: Platform::Cuda,
            outcome: Outcome::Refused,
            blockers: [enc],
        };
        assert_eq!(decline.stop_kind(), StopKind::Runner);
    }

    #[test]
    fn automatic_mode_stops_on_damaged_evidence_without_cpu_fallback() {
        let mut output = report::Output::default();
        let mut fell_back = false;
        let result = settle_attempt(
            Attempt::<()>::Damaged(Stop::Unsupported("corrupt GPU trace".into())),
            (),
            Platform::Cuda,
            false,
            &mut output,
            |_, _| unreachable!(),
            |_, _| {
                fell_back = true;
                unreachable!()
            },
        );
        assert!(!fell_back, "automatic mode must never fall back on damage");
        assert!(output.decline.is_none());
        let Err(Stop::Unsupported(msg)) = result else {
            panic!("expected Stop::Unsupported");
        };
        assert_eq!(msg, "corrupt GPU trace");
    }
}
