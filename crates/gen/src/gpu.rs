//! What keeps a model off the GPU backends: the blockers the lowering finds, made specific
//! with what only the generator knows (which constraints prune checked states, which
//! PROPERTIES need the liveness pass) and where the spec declares them

use warpspec_lir::LiveOff;
use warpspec_lir::gpu::{Blocker, Kind, SubjectKind};

use crate::locate::Source;
use crate::{Model, Target};

/// The backend that runs no liveness pass for the cfg's PROPERTIES
#[derive(Clone, Copy, Debug)]
pub enum NoPass<'a> {
    /// A GPU backend, named second, for the reason given
    Gpu(&'a LiveOff, &'a str),
    /// The CPU lowering (`--emit-lir`), which the CPU runs without rustc, that cannot translate
    /// the liveness atoms, for the reason given: only the rustc runner, which runs the
    /// generated Rust atoms, can check them
    Cpu(&'a str),
    /// A GPU lowering, for the backend given, of a model whose cfg has the VIEW named: TLC
    /// checks temporal PROPERTIES on the graph of views, testing a tableau's state atoms on each
    /// successor as Next generates it, which only the CPU runners do (the model ABI's
    /// `live_tableau`)
    View(&'a str, &'a str),
    /// A GPU lowering, for the backend given, of a model with a safety-temporal PROPERTY
    /// (`L :: []P`, `[]~<>P`, `~<>P`, `[][]P`, `[](P => []Q)`, etc.) whose violation TLC
    /// detects mid-BFS during `LiveCheck.addNextState` (exit 12 with a finite trace), which
    /// only the CPU runners perform
    SafetyTemporal(&'a str),
}

/// One blocker for each PROPERTY whose liveness checks survived simplification, which the
/// backend does not run, as `off` says: the names come from the lowered checks, so a
/// PROPERTY that folds to TRUE or to invariants blocks nothing
pub fn liveness(model: &Model, src: Option<&Source>, off: NoPass) -> Vec<Blocker> {
    let l = &model.live;
    let mut names: Vec<&str> = Vec::new();
    // The ordered VIEW frontier discharges step predicates by itself. The
    // recording pass still owns initial predicates and tableaux.
    let steps = l
        .actions
        .iter()
        .map(|(n, _)| n)
        .filter(|_| !matches!(off, NoPass::View(..)));
    let all = l.inits.iter().map(|(n, _)| n).chain(steps);
    for n in all.chain(l.checks.iter().map(|(n, _)| n)) {
        if !names.contains(&n.as_str()) {
            names.push(n);
        }
    }
    let at = |n: &str| src.and_then(|s| s.definition(n));
    // in the spec's order where it is known, as the cfg usually lists them
    names.sort_by_key(|n| at(n).map(|l| (l.line, l.column)));
    let skip = "rerun with --skip-liveness to check safety on the GPU, leaving the liveness PROPERTIES unchecked";
    let (why, hint) = match off {
        NoPass::Cpu(w) => (
            format!(
                "and the zero-rustc CPU backend cannot translate its atoms ({w}), so only the rustc runner checks it"
            ),
            "rerun with --skip-liveness to check safety without rustc, leaving the liveness \
             PROPERTIES unchecked"
                .to_string(),
        ),
        NoPass::Gpu(LiveOff::Backend, _) => {
            ("which runs on the CPU only".to_string(), skip.to_string())
        }
        NoPass::Gpu(LiveOff::Atoms(w), backend) => (
            format!("and the {backend} lowering cannot translate its atoms: {w}"),
            skip.to_string(),
        ),
        NoPass::View(backend, view) => (
            format!(
                "which the {backend} backend does not run under the cfg's VIEW {view}: the ordered frontier checks step predicates only, and only the CPU tests a tableau's atoms on each successor as TLC does"
            ),
            skip.to_string(),
        ),
        NoPass::Gpu(LiveOff::Symmetry, backend) => (
            format!(
                "which the {backend} backend does not run under the cfg's SYMMETRY: its pass \
                 keeps every state, not one per symmetry class"
            ),
            format!("{skip}, or drop SYMMETRY from the cfg"),
        ),
        NoPass::SafetyTemporal(backend) => (
            format!(
                "which the {backend} backend does not run for safety-temporal PROPERTIES: only the CPU detects accepting sinks mid-BFS as TLC does"
            ),
            skip.to_string(),
        ),
    };
    names
        .into_iter()
        .map(|n| {
            Blocker::new(
                Kind::Liveness,
                format!("PROPERTY {n} needs the liveness pass, {why}"),
                hint.clone(),
            )
            .about(SubjectKind::Property, n)
            .at(at(n))
        })
        .collect()
}

/// One blocker per state variable held as handles into the model's interned arena, which
/// only the CPU keeps: where the spec declares it, why it has no packed type, and how to give
/// it one
pub fn interned(model: &Model, src: Option<&Source>) -> Vec<Blocker> {
    let temps = model.layout.arena_temps.iter().map(|why| {
        // the generator's reasons name the invariant or operator they come from first
        let def = why
            .split_once(':')
            .and_then(|(head, _)| head.split_whitespace().nth(1))
            .filter(|n| why.starts_with("invariant ") && !n.is_empty());
        let b = Blocker::new(
            Kind::InternedHandle,
            format!("the model computes values in the interned-value arena, which only the CPU keeps: {why}"),
            "bound the set's members in an invariant such as TypeOK so each has a packed type",
        );
        match def {
            Some(n) => b.about(SubjectKind::Operator, n).at(src.and_then(|s| s.definition(n))),
            None => b,
        }
    });
    let vars = model
        .interned
        .iter()
        .map(|(name, why)| {
            // the generator's reasons lead with the variable's path, which the blocker names
            let why = why.strip_prefix(&format!("{name}: ")).unwrap_or(why);
            Blocker::new(
                Kind::InternedHandle,
                format!(
                    "variable `{name}` holds handles into the interned-value arena, which only the CPU keeps: {why}"
                ),
                format!(
                    "bound `{name}`'s shape in an invariant such as TypeOK (a small set of elements for a set, `Len({name}) <= k` for a sequence, narrow ranges for its integers) so it packs into the state"
                ),
            )
            .about(SubjectKind::Variable, name)
            .at(src.and_then(|s| s.variable(name)))
        });
    vars.chain(temps).collect()
}

/// The ordered VIEW frontier checks `[][A]_v` on each generated edge without
/// building a graph. Keep other PROPERTY conjuncts off the GPU: its recording
/// pass neither preserves the first representative nor checks tableau atoms
/// on each incoming edge.
pub(crate) fn view_properties(model: &Model, src: Option<&Source>, target: Target) -> Vec<Blocker> {
    match (&model.view, target) {
        (Some(v), Target::Gpu(d)) => liveness(model, src, NoPass::View(d.backend(), &v.name)),
        _ => Vec::new(),
    }
}

/// The blockers for a GPU target when the model has a safety-temporal PROPERTY that TLC checks
/// mid-BFS during `LiveCheck.addNextState` (exit 12 with a finite trace)
pub(crate) fn safety_temporal_properties(
    model: &Model,
    src: Option<&Source>,
    target: Target,
) -> Vec<Blocker> {
    let has_safety_temporal = model.live.fair.is_empty()
        && model
            .live
            .checks
            .iter()
            .any(|(_, t)| t.safety_sink.is_some());
    match (has_safety_temporal, target) {
        (true, Target::Gpu(d)) => liveness(model, src, NoPass::SafetyTemporal(d.backend())),
        _ => Vec::new(),
    }
}

/// The blocker for a GPU target when a branch of Init raises TLC's error after the initial
/// states before it, which the GPU searches do not stop at; none otherwise
pub(crate) fn init_raises(model: &Model) -> Option<Blocker> {
    let Some(crate::InitStop::Eval(why) | crate::InitStop::Constraint(why)) = &model.init_error
    else {
        return None;
    };
    Some(
        Blocker::new(
            Kind::UnsupportedConstruct,
            format!("a branch of Init raises TLC's error after the initial states before it ({why}), where the GPU search does not stop"),
            "the CPU runner checks those states and then stops on the error, as TLC does",
        )
        .about(SubjectKind::Operator, "Init"),
    )
}

/// The blocker for a GPU target when an action of Next or a PROPERTY's `[][A]_v` conjunct can
/// fail an Assert: the kernels report it as an encoding overflow or another error, while TLC
/// exits 14 for it, which the CPU runner tells apart; none when nothing asserts
pub(crate) fn asserts(model: &Model) -> Option<Blocker> {
    fn asserts<C>(checks: &[(C, crate::stage::Kind)]) -> bool {
        checks.iter().any(|(_, k)| *k == crate::stage::Kind::Assert)
    }
    // a [][A]_v conjunct that asserts, whose failure TLC exits 14 for too
    let property = model.live.actions.iter().find(|(_, k)| {
        model
            .live
            .step
            .get(*k)
            .is_some_and(|(_, _, oks)| asserts(oks))
    });
    if let Some((name, _)) = property {
        return Some(
            Blocker::new(
                Kind::UnsupportedConstruct,
                format!(
                    "PROPERTY {name} calls Assert in a [][A]_v conjunct, whose failure the GPU reports as an error other than a false Assert, where TLC exits 14"
                ),
                "the CPU runner reports a false Assert as TLC does",
            )
            .about(SubjectKind::Property, name.as_str()),
        );
    }
    let slot = model.slots.iter().find(|s| asserts(&s.cx.checks))?;
    let action = slot.label.as_str();
    Some(
        Blocker::new(
            Kind::UnsupportedConstruct,
            format!(
                "action {action} calls Assert, whose failure the GPU kernels report as an encoding overflow where TLC exits 14"
            ),
            "the CPU runner reports a false Assert as TLC does",
        )
        .about(SubjectKind::Operator, action),
    )
}

/// The blocker for a GPU target when a CONSTRAINT or ACTION_CONSTRAINT can raise TLC's error on
/// a successor Next generated: TLC counts that successor and its trace ends in it, while the
/// kernels report the error as their parent's overflow; none when no such check raises
pub(crate) fn raises_generated(model: &Model) -> Option<Blocker> {
    fn raises<C>(checks: &[(C, crate::stage::Kind)]) -> bool {
        checks.iter().any(|(_, k)| k.raises())
    }
    let slot = model.slots.iter().find(|s| {
        s.constraint.as_ref().is_some_and(|c| raises(&c.checks))
            || raises(&s.cx.checks[s.cx.stages.past_next(s.cx.checks.len())])
    })?;
    let action = slot.label.as_str();
    Some(
        Blocker::new(
            Kind::UnsupportedConstruct,
            format!(
                "the CONSTRAINT or ACTION_CONSTRAINT can raise an error on a successor of action {action}, which TLC counts as generated and ends its trace in, where the GPU kernels report an overflow of its parent"
            ),
            "the CPU runner counts and prints that successor as TLC does",
        )
        .about(SubjectKind::Operator, action),
    )
}

/// The blockers for `backend` behind the lowering's blocker `b`: the checks on pruned states,
/// which the lowering keeps but the backend's liveness pass does not make, become one per
/// constraint, named with the checks it leaves to the CPU
pub fn lowering(backend: &str, b: Blocker, model: &Model, src: Option<&Source>) -> Vec<Blocker> {
    match b.kind {
        Kind::PrunedChecks => {
            pruned_checks(&format!("the {backend} liveness pass skips"), b, model, src)
        }
        _ => vec![b],
    }
}

/// The blockers that keep a model whose pruned states have checks off cuda-oxide, whose
/// kernels skip those checks unless built with `--cfg warpspec_gpu_pruned_checks`, which no
/// GPU run has verified yet; none for a model with no such checks
pub fn oxide_pruned_checks(model: &Model, src: Option<&Source>) -> Vec<Blocker> {
    // the same test the lowering makes: a `pruned_<k>` function or a pruned initial state
    if model.slots.iter().all(|s| s.pruned.is_none()) && model.init_pruned.is_empty() {
        return Vec::new();
    }
    let skips = "cuda-oxide's kernels skip";
    pruned_checks(skips, Blocker::pruned_checks("cuda-oxide"), model, src)
}

/// One blocker per CONSTRAINT and ACTION_CONSTRAINT for a model whose pruned states have
/// checks that, as `skips` says, a backend skips, naming those checks: the invariants and `[]P` properties on a
/// pruned state, the `[][A]_v` properties on a pruned step, and the PROPERTY conjuncts a
/// pruned initial state fails
fn pruned_checks(skips: &str, b: Blocker, model: &Model, src: Option<&Source>) -> Vec<Blocker> {
    let action = |j: usize| model.live.actions.get(j).map(|(n, _)| n.as_str());
    let pruned = model.slots.iter().filter_map(|s| s.pruned.as_ref());
    let on_successors = pruned.flat_map(|p| {
        let invs = p.invs.iter().map(|i| i.name.as_str());
        invs.chain((0..p.actions.len()).filter_map(action))
    });
    let on_init = model.init_pruned.iter().filter_map(|p| match p.fail {
        crate::InitFail::Invariant { at, .. } => {
            model.invariants.each.get(at).map(|v| v.name.as_str())
        }
        crate::InitFail::Property { at, .. } => model.live.inits.get(at).map(|(n, _)| n.as_str()),
    });
    let mut checks: Vec<&str> = Vec::new();
    for n in on_successors.chain(on_init) {
        if !checks.contains(&n) {
            checks.push(n);
        }
    }
    // a slot that only cuts a sequence short has no check to name, but stops the run on the CPU
    let what = match checks.as_slice() {
        [] => "the sequences it cuts short".to_string(),
        cs => cs.join(", "),
    };
    if model.constraints.is_empty() {
        return vec![b];
    }
    model
        .constraints
        .iter()
        .map(|(kw, c)| {
            Blocker::new(
                Kind::PrunedChecks,
                format!("{kw} {c} prunes states TLC still checks ({what}), which {skips}"),
                b.hint.clone(),
            )
            .about(SubjectKind::Operator, c)
            .at(src.and_then(|s| s.definition(c)))
        })
        .collect()
}
