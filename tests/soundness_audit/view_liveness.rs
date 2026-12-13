//! Liveness under a VIEW on the graph of views: TLC evaluates a PROPERTY's state predicates
//! only on the states it explores and tests its tableaux on each successor Next generates, and
//! a tableau node first reached at a view TLC has explored it expands from the successor that
//! reached it. The check once evaluated every atom on each successor, raising an error TLC
//! never raises, and expanded such a node from the view's state, reporting a violation TLC
//! does not; it now evaluates the tableau's atoms alone there and refuses the late node. Under
//! a VIEW it selects the first fair accepting component Tarjan's search completes, matching
//! TLC's component order when one minimal component dominates the rest, and stops with an error
//! whenever concrete first-of-view replay fails, any fair accepting component has a
//! view-colliding step whose concrete target cannot continue replay, or multiple incomparable
//! fair accepting components make TLC's counterexample depend on its fingerprint order, or
//! some shortest stem into the selected component, which TLC may replay in place of the
//! check's own, cannot be replayed concretely; it never substitutes an alternate stem. The JIT
//! and the rustc runner share the check, and tier 0 checks the same graph of views on its own,
//! so each case holds on the interpreter, both compiled backends and a cold default check

use serde_json::Value;

use crate::harness::{AUTO_COLD, counts, json, repo, run};
use crate::support::arg;

/// Every CPU backend that checks liveness under a VIEW, tier 0 alone and through a cold default
/// check among them
const BACKENDS: [&str; 4] = ["interp", "jit", "rustc", AUTO_COLD];

/// The exit code and report of checking specs/regress/`spec` with `cfg` on `backend`, with
/// `extra` arguments
fn check(spec: &str, cfg: &str, backend: &str, extra: &[&str]) -> (Option<i32>, Value) {
    let tla = repo().join(format!("specs/regress/{spec}.tla"));
    let conf = repo().join(format!("specs/regress/{cfg}.cfg"));
    let mut args = vec![
        "check",
        arg(&tla),
        arg(&conf),
        "--cpu",
        "--threads",
        "1",
        "--cpu-backend",
        backend,
        "--json",
    ];
    args.extend_from_slice(extra);
    let out = run(&args);
    (out.status.code(), json(&out))
}

/// Asserts that tier 0 answered a check it can answer: on `interp` and on a cold default check
/// in the exact mode, where nothing sends the check to the compiled pipeline
fn assert_tier0(backend: &str, mode: &[&str], v: &Value, at: &str) {
    if backend == "interp" || (backend == AUTO_COLD && mode.is_empty()) {
        assert_eq!(v["cpu_backend"], "interp", "{at}: {v}");
        assert_eq!(v["tier0"]["outcome"], "checked", "{at}: {v}");
    }
}

/// Each check's modes on `backend`: exact, a spilled liveness graph, and the labeled search
/// `--coverage --dump-dot` runs, which the interpreter refuses outright, so `interp` runs the
/// exact mode alone
fn modes(dir: &std::path::Path, backend: &str) -> Vec<Vec<String>> {
    let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let spill = dir
        .join("spill")
        .to_str()
        .expect("a UTF-8 path")
        .to_string();
    let dot = dir
        .join("graph.dot")
        .to_str()
        .expect("a UTF-8 path")
        .to_string();
    match backend {
        "interp" => vec![s(&[])],
        _ => vec![
            s(&[]),
            s(&["--spill", &spill, "--spill-ram", "256"]),
            s(&["--coverage", "--dump-dot", &dot]),
        ],
    }
}

/// [`modes`] on `backend`, then each flag of `extra` alone
fn modes_with(dir: &std::path::Path, backend: &str, extra: &[&str]) -> Vec<Vec<String>> {
    let mut all = modes(dir, backend);
    all.extend(extra.iter().map(|x| vec![x.to_string()]));
    all
}

/// TLC: 2 states generated, 1 distinct, depth 1, for both properties and RecurringSafe
/// alone (results/tlc/regress/view_mixed_atoms-w1.log)
#[test]
fn a_successor_its_view_stands_for_raises_no_other_atoms_error() {
    let dir = tempfile::tempdir().expect("a temp dir");
    for cfg in ["ViewMixedAtoms", "ViewMixedAtomsRecurring"] {
        for backend in BACKENDS {
            for mode in modes(dir.path(), backend) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let (code, v) = check("ViewMixedAtoms", cfg, backend, &mode);
                let at = format!("{cfg} {backend} {mode:?}");
                assert_eq!(code, Some(0), "{at}: {v}");
                assert_eq!(counts(&v), (1, 2, 1), "{at}: {v}");
                assert_tier0(backend, &mode, &v, &at);
            }
        }
    }
}

/// TLC: Response holds, 2 states generated, 1 distinct, depth 1
/// (results/tlc/regress/view_late_pair-w1.log); the check reports no violation, and refuses
/// the node it cannot expand as TLC does
#[test]
fn a_tableau_node_reached_late_at_another_state_of_its_view_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    for backend in BACKENDS {
        for mode in modes(dir.path(), backend) {
            let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
            let (code, v) = check("ViewLatePair", "ViewLatePair", backend, &mode);
            let at = format!("{backend} {mode:?}");
            assert_eq!(code, Some(1), "{at}: {v}");
            assert_ne!(v["result"], "violation", "{at}: {v}");
            let message = v["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains("VIEW"), "{at}: {v}");
            assert!(message.contains("Response's tableau"), "{at}: {v}");
        }
    }
}

/// On ViewEdgeOrder / ViewEdgeOrderFirst (and ViewEdge), TLC with 1 worker flips its verdict
/// between `-fp 0` and `-fp 34` because two edges from one state reach the same (view,
/// tableau) node with different action atoms, so whichever edge TLC's fingerprint order keeps
/// decides fairness. Refused across exact, spilled, and labeled searches on every CPU backend
#[test]
fn same_view_edges_with_differing_action_atoms_are_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    for (spec, cfg, prop) in [
        ("ViewEdgeOrder", "ViewEdgeOrder", "Live"),
        ("ViewEdgeOrder", "ViewEdgeOrderFirst", "Live"),
        ("ViewEdge", "ViewEdge", "ReachesTwo"),
    ] {
        for backend in BACKENDS {
            for mode in modes(dir.path(), backend) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let (code, v) = check(spec, cfg, backend, &mode);
                let at = format!("{cfg} {backend} {mode:?}");
                assert_eq!(code, Some(1), "{at}: {v}");
                assert_ne!(v["result"], "violation", "{at}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(message.contains("VIEW"), "{at}: {v}");
                assert!(message.contains("different action atoms"), "{at}: {v}");
                assert!(message.contains(prop), "{at}: {v}");
            }
        }
    }
}

/// Under VIEW, TLC replays a lasso concretely from each printed state to the first successor
/// in the next node's view and stops with exit 1 ("Failed to recover the next state from its
/// fingerprint") when that concrete state cannot continue. ViewReplayTrap fails replay under
/// every `-fp` seed (results/tlc/regress/view_replay_trap-w1.log), and ViewLasso flips between
/// exit 13 and exit 1 across `-fp` seeds. Neither may substitute an alternate stem or report
/// exit 13 without a matching replay; both are refused across exact, `--no-trace`, spilled,
/// and labeled runs on every CPU backend
#[test]
fn a_view_lasso_with_unreplayable_step_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let all_modes = |backend| modes_with(dir.path(), backend, &["--no-trace"]);
    for spec in ["ViewReplayTrap", "ViewLasso"] {
        for backend in BACKENDS {
            for mode in &all_modes(backend) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let (code, v) = check(spec, spec, backend, &mode);
                let at = format!("{spec} {backend} {mode:?}");
                assert_eq!(code, Some(1), "{at}: {v}");
                assert_ne!(v["result"], "violation", "{at}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(message.contains("VIEW"), "{at}: {v}");
                assert!(message.contains("replay"), "{at}: {v}");
            }
        }
    }
}

/// Under VIEW, TLC replays a stem it finds by a breadth-first search whose successor order
/// follows its fingerprints. On ViewStemReplay, `x = 3` and `x = 4` share a view and both
/// `x = 1` and `x = 2` step into it: under `-fp 0` TLC replays `0 -> 1 -> 3 -> 5` and reports
/// P violated (results/tlc/regress/view_stem_replay-w1.log), while under `-fp 6` and `-fp 8`
/// it takes `0 -> 2 -> 4`, where `x = 4` has no step to `x = 5`, and stops with "Failed to
/// recover the next state from its fingerprint" (view_stem_replay_fp6-w1.log,
/// view_stem_replay_fp8-w1.log). The check replayed only its own stem and reported P
/// violated; every shortest stem into the component is now replayed, and the run refused
/// across exact, spilled, labeled and `--no-trace` runs
#[test]
fn a_view_stem_with_an_unreplayable_alternate_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let all_modes = |backend| modes_with(dir.path(), backend, &["--no-trace"]);
    for backend in BACKENDS {
        for mode in &all_modes(backend) {
            let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
            let at = format!("ViewStemReplay {backend} {mode:?}");
            let (code, v) = check("ViewStemReplay", "ViewStemReplay", backend, &mode);
            assert_eq!(code, Some(1), "{at}: {v}");
            assert_ne!(v["result"], "violation", "{at}: {v}");
            let message = v["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains("VIEW"), "{at}: {v}");
            assert!(
                message.contains("replay") && message.contains("stem"),
                "{at}: {v}"
            );
        }
    }
}

/// Under VIEW, TLC checks strongly connected components in Tarjan completion (sink-first)
/// order: on ViewSinkScc both `{1}` (sink) and `{0, 5, 3}` (upstream) are fair accepting
/// components, and TLC always prints `0 -> 1` stuttering (10 states generated, 4 distinct,
/// depth 3 under `-fp 0` and `-fp 34`, results/tlc/regress/view_sink_scc-w1.log)
#[test]
fn view_liveness_selects_tlcs_sink_component() {
    let dir = tempfile::tempdir().expect("a temp dir");
    for backend in BACKENDS {
        for mode in modes(dir.path(), backend) {
            let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
            let (code, v) = check("ViewSinkScc", "ViewSinkScc", backend, &mode);
            let at = format!("{backend} {mode:?}");
            assert_eq!(code, Some(13), "{at}: {v}");
            assert_eq!(v["violation"]["property"], "P", "{at}: {v}");
            assert_eq!(counts(&v), (4, 10, 3), "{at}: {v}");
            assert_tier0(backend, &mode, &v, &at);
            let lasso = &v["lasso_trace"];
            let states: Vec<(Value, Value)> = ["stem", "cycle"]
                .iter()
                .flat_map(|k| {
                    lasso[k]
                        .as_array()
                        .unwrap_or_else(|| panic!("a lasso trace: {at}: {v}"))
                        .clone()
                })
                .map(|s| (s["action"].clone(), s["vars"]["x"].clone()))
                .collect();
            assert_eq!(
                states,
                [
                    (Value::from("Initial predicate"), Value::from(0)),
                    (Value::from("Edge0to1"), Value::from(1)),
                ],
                "{at}: {v}"
            );
            assert_eq!(lasso["stem"].as_array().map(Vec::len), Some(1), "{at}: {v}");
            assert_eq!(lasso["back_to"]["action"], "Stuttering", "{at}: {v}");
        }
    }
}

/// Under VIEW, which fair accepting component TLC's search completes first depends on its
/// fingerprint order. ViewSiblingReplay8 has two: the sink `x = 1`, and the views of
/// `x = 2, 3, 4`, whose every step goes to a concrete alias that can only hold. TLC completes
/// the second and stops with "Failed to recover the next state from its fingerprint" under
/// `-fp 0` and `-fp 34` (results/tlc/regress/view_sibling_replay8-w1.log,
/// view_sibling_replay8_fp34-w1.log), where the check selected the sink and reported P
/// violated; every fair accepting component is now checked for such a trap. ViewBranch and
/// ViewSiblingsReverse each have two incomparable sibling sinks (`x = 1` and `x = 2`) with no
/// replay trap, where TLC flips its counterexample between `0 -> 2` and `0 -> 1` across `-fp`
/// seeds (results/tlc/regress/view_branch-w1.log, view_branch_fp3-w1.log,
/// view_siblings_reverse-w1.log, view_siblings_reverse_fp34-w1.log); both are refused under
/// VIEW rather than reporting a trace that disagrees with TLC
#[test]
fn a_sibling_component_with_a_replay_trap_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let all_modes = |backend| modes_with(dir.path(), backend, &["--no-trace", "--tlc-ints"]);
    for backend in BACKENDS {
        for mode in &all_modes(backend) {
            let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
            let at = format!("ViewSiblingReplay8 {backend} {mode:?}");
            let (code, v) = check("ViewSiblingReplay8", "ViewSiblingReplay8", backend, &mode);
            assert_eq!(code, Some(1), "{at}: {v}");
            assert_ne!(v["result"], "violation", "{at}: {v}");
            let message = v["error"]["message"].as_str().unwrap_or_default();
            assert!(
                message.contains("VIEW") && message.contains("replay"),
                "{at}: {v}"
            );

            for spec in ["ViewBranch", "ViewSiblingsReverse"] {
                let at = format!("{spec} {backend} {mode:?}");
                let (code, v) = check(spec, spec, backend, &mode);
                assert_eq!(code, Some(1), "{at}: {v}");
                assert_ne!(v["result"], "violation", "{at}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.contains("VIEW")
                        && message.contains("multiple fair accepting components"),
                    "{at}: {v}"
                );
            }
        }
    }
}

/// Under VIEW, a cycle inside an accepting component can follow two or more consecutive
/// aliased steps before failing concrete replay on a later step or closing step.
/// DeepCycleReplay (2 aliased steps: `0 -> 2 -> 5 -> 6`, where `x = 6` cannot step back to
/// view 0) and Deep3CycleReplay (3 aliased steps: `0 -> 2 -> 6 -> 7 -> 8`, where `x = 8`
/// cannot step back to view 0) both exit 13 under TLC `-fp 0` and exit 1 under `-fp 3,4,6,8`.
/// Both are refused across exact, spilled, labeled, and `--no-trace` modes on every CPU backend.
/// Conversely, OneViewComponent has a single replayable component under identity VIEW `V == x`
/// and matches TLC's exit 13, counts `(3, 5, 2)`, and `-fp 0` cycle `0 -> 1 -> 0`
#[test]
fn deep_aliased_view_cycles_are_refused_and_replayable_single_component_matches_tlc() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let all_modes = |backend| modes_with(dir.path(), backend, &["--no-trace"]);
    for spec in ["DeepCycleReplay", "Deep3CycleReplay"] {
        for backend in BACKENDS {
            for mode in &all_modes(backend) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let at = format!("{spec} {backend} {mode:?}");
                let (code, v) = check(spec, spec, backend, &mode);
                assert_eq!(code, Some(1), "{at}: {v}");
                assert_ne!(v["result"], "violation", "{at}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(message.contains("VIEW"), "{at}: {v}");
                assert!(message.contains("replay"), "{at}: {v}");
            }
        }
    }
    for backend in BACKENDS {
        for mode in modes(dir.path(), backend) {
            let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
            let at = format!("OneViewComponent {backend} {mode:?}");
            let (code, v) = check("OneViewComponent", "OneViewComponent", backend, &mode);
            assert_eq!(code, Some(13), "{at}: {v}");
            assert_eq!(v["violation"]["property"], "P", "{at}: {v}");
            assert_eq!(counts(&v), (3, 5, 2), "{at}: {v}");
            assert_tier0(backend, &mode, &v, &at);
            let lasso = &v["lasso_trace"];
            let xs: Vec<Value> = lasso["cycle"]
                .as_array()
                .unwrap_or_else(|| panic!("a cycle: {at}: {v}"))
                .iter()
                .map(|s| s["vars"]["x"].clone())
                .collect();
            assert_eq!(xs, [Value::from(0), Value::from(1)], "{at}: {v}");
            assert_eq!(lasso["back_to"]["action"], "Return", "{at}: {v}");
        }
    }
}

/// MCDistributedReplicatedLog's VIEW drops the logs' common prefix, so each view stands for
/// states whose unbounded logs differ, and TLC replays its InSync counterexample through them:
/// TLC `-workers 1` exits 13 with InSync violated, 271 states generated, 37 distinct, depth 4,
/// under `-fp 0`, `1`, `34` and `104`, whose lassos differ
/// (results/tlc/examples/finitemonotonic_mcdistributedreplicatedlog-w1.log). Tier 0 once
/// declined liveness under a VIEW, and the compiled pipeline's replay check, which bounds a
/// cycle by its returns alone, refuses it; tier 0 also bounds a cycle by the steps TLC's
/// search for one can take, so it answers, alone and on a cold default check, with a lasso
/// that replays from the stem's state
#[test]
fn unbounded_sequences_under_a_view_check_their_liveness_on_tier_0() {
    let dir = repo().join("corpus/examples/specifications/FiniteMonotonic");
    let tla = dir.join("MCDistributedReplicatedLog.tla");
    let cfg = dir.join("MCDistributedReplicatedLog.cfg");
    let log = |n1: usize, n2: usize, n3: usize| {
        let v = |n: usize| Value::from(vec!["v"; n]);
        serde_json::json!({ "n1": v(n1), "n2": v(n2), "n3": v(n3) })
    };
    for backend in ["interp", AUTO_COLD] {
        // the unoptimized test binary takes longer than tier 0's default time limit to search
        let out = crate::harness::warpspec(&[
            "check",
            arg(&tla),
            arg(&cfg),
            "--cpu",
            "--threads",
            "1",
            "--cpu-backend",
            backend,
            "--json",
        ])
        .env("WARPSPEC_TIER0_MAX_MS", "600000")
        .output()
        .expect("run warpspec");
        let v = json(&out);
        let at = format!("MCDistributedReplicatedLog {backend}");
        assert_eq!(out.status.code(), Some(13), "{at}: {v}");
        assert_eq!(v["violation"]["property"], "InSync", "{at}: {v}");
        assert_eq!(counts(&v), (37, 271, 4), "{at}: {v}");
        assert_tier0(backend, &[], &v, &at);
        let lasso = &v["lasso_trace"];
        let states: Vec<(Value, Value)> = ["stem", "cycle"]
            .iter()
            .flat_map(|k| {
                lasso[k]
                    .as_array()
                    .unwrap_or_else(|| panic!("a lasso trace: {at}: {v}"))
                    .clone()
            })
            .map(|s| (s["action"].clone(), s["vars"]["cLogs"].clone()))
            .collect();
        assert_eq!(
            states,
            [
                (Value::from("Initial predicate"), log(0, 0, 0)),
                (Value::from("Extend"), log(1, 0, 0)),
                (Value::from("Extend"), log(2, 0, 0)),
                (Value::from("Copy"), log(2, 1, 0)),
            ],
            "{at}: {v}"
        );
        // Copy(n3) gives the logs [v, v], [v], [v], whose view is the second state's
        assert_eq!(lasso["back_to"]["state"], 2, "{at}: {v}");
        assert_eq!(lasso["back_to"]["call"], "Copy(n3)", "{at}: {v}");
    }
}

/// The lasso's states as (action, x, y)
fn xy_states(v: &Value, at: &str) -> Vec<(Value, Value, Value)> {
    let lasso = &v["lasso_trace"];
    ["stem", "cycle"]
        .iter()
        .flat_map(|k| {
            lasso[k]
                .as_array()
                .unwrap_or_else(|| panic!("a lasso trace: {at}: {v}"))
                .clone()
        })
        .map(|s| {
            (
                s["action"].clone(),
                s["vars"]["x"].clone(),
                s["vars"]["y"].clone(),
            )
        })
        .collect()
}

/// TLC's replay of a lasso under a VIEW walks Init and Next with no CONSTRAINT or
/// ACTION_CONSTRAINT, so it starts from and steps to the first state in each view, pruned or
/// not. TLC `-workers 1`, under `-fp 0` and `-fp 34`, prints Live violated through the pruned
/// `<<1, 1>>`, 5 states generated, 2 distinct, depth 2 for ViewPrunedSucc
/// (results/tlc/regress/view_pruned_succ-w1.log, view_pruned_succ_act-w1.log), and from the
/// pruned initial `<<0, 0>>`, 4 generated, 2 distinct, depth 2 for ViewPrunedInit
/// (view_pruned_init-w1.log), whose ACTION_CONSTRAINT prunes nothing
/// (view_pruned_init_act-w1.log). The compiled pipeline's model generates the kept states
/// alone, and once its search pruned one it refuses the counterexample rather than print a
/// trace through the kept states, as it once did; tier 0 replays the pruned states as TLC does
#[test]
fn a_view_lasso_replays_through_states_the_constraints_prune() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let i = |n: i64| Value::from(n);
    let s = |a: &str| Value::from(a);
    let cases = [
        ("ViewPrunedSucc", "ViewPrunedSucc", (2, 5, 2), true),
        ("ViewPrunedSucc", "ViewPrunedSuccAct", (2, 5, 2), true),
        ("ViewPrunedInit", "ViewPrunedInit", (2, 4, 2), true),
        ("ViewPrunedInit", "ViewPrunedInitAct", (2, 4, 2), false),
    ];
    for (spec, cfg, want, pruned) in cases {
        let expected = [(s("Initial predicate"), i(0), i(0)), (s("A"), i(1), i(1))];
        for backend in BACKENDS {
            for mode in modes(dir.path(), backend) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let (code, v) = check(spec, cfg, backend, &mode);
                let at = format!("{cfg} {backend} {mode:?}");
                let compiled = backend == "jit" || backend == "rustc" || !mode.is_empty();
                if pruned && compiled {
                    assert_eq!(code, Some(1), "{at}: {v}");
                    assert_ne!(v["result"], "violation", "{at}: {v}");
                    let message = v["error"]["message"].as_str().unwrap_or_default();
                    assert!(
                        message.contains("VIEW") && message.contains("CONSTRAINT"),
                        "{at}: {v}"
                    );
                    continue;
                }
                assert_eq!(code, Some(13), "{at}: {v}");
                assert_eq!(v["violation"]["property"], "Live", "{at}: {v}");
                assert_eq!(counts(&v), want, "{at}: {v}");
                assert_tier0(backend, &mode, &v, &at);
                assert_eq!(xy_states(&v, &at), expected, "{at}: {v}");
                assert_eq!(v["lasso_trace"]["back_to"]["state"], 1, "{at}: {v}");
                assert_eq!(v["lasso_trace"]["back_to"]["action"], "C", "{at}: {v}");
            }
        }
    }
}

/// ViewPrunedTrap's replay steps to the pruned `<<1, 1>>`, from which no successor is in the
/// initial view: TLC `-workers 1` prints Live violated, then fails to recover the next state
/// and exits 1 under `-fp 0` and `-fp 34` (results/tlc/regress/view_pruned_trap-w1.log,
/// view_pruned_trap_act-w1.log). ViewPrunedCycle's replay through `<<1, 1>>` replays back to
/// the initial view, but one that takes the step to the third view, which only the kept
/// `<<1, 2>>` has, fails (TLC exits 13 there, view_pruned_cycle-w1.log, with a cycle its
/// fingerprint order picks). Every CPU backend stops with an error on both, never printing a
/// trace through the kept states
#[test]
fn a_view_lasso_whose_replay_through_pruned_states_can_fail_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    for (spec, cfg) in [
        ("ViewPrunedTrap", "ViewPrunedTrap"),
        ("ViewPrunedTrap", "ViewPrunedTrapAct"),
        ("ViewPrunedCycle", "ViewPrunedCycle"),
        ("ViewPrunedCycle", "ViewPrunedCycleAct"),
    ] {
        for backend in BACKENDS {
            for mode in modes_with(dir.path(), backend, &["--no-trace"]) {
                let mode: Vec<&str> = mode.iter().map(String::as_str).collect();
                let (code, v) = check(spec, cfg, backend, &mode);
                let at = format!("{cfg} {backend} {mode:?}");
                assert_eq!(code, Some(1), "{at}: {v}");
                assert_ne!(v["result"], "violation", "{at}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.contains("VIEW") && message.contains("replay"),
                    "{at}: {v}"
                );
            }
        }
    }
}

/// EWD998ChanID checks EWD998ChanSpec and EWD998Live under a VIEW that drops the message
/// ids, with a CONSTRAINT: TLC `-workers 1` exits 0 with 15 states generated, 14 distinct,
/// depth 14 (results/tlc/examples/ewd998_ewd998chanid-w1.log). Tier 0 answers it, alone and
/// on a cold default check
#[test]
fn liveness_under_a_view_with_a_constraint_checks_on_tier_0() {
    let dir = repo().join("corpus/examples/specifications/ewd998");
    let tla = dir.join("EWD998ChanID.tla");
    let cfg = dir.join("EWD998ChanID.cfg");
    for backend in ["interp", AUTO_COLD] {
        let out = run(&[
            "check",
            arg(&tla),
            arg(&cfg),
            "--cpu",
            "--threads",
            "1",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        let at = format!("EWD998ChanID {backend}");
        assert_eq!(out.status.code(), Some(0), "{at}: {v}");
        assert_eq!(counts(&v), (14, 15, 14), "{at}: {v}");
        assert_tier0(backend, &[], &v, &at);
    }
}

/// The second transition reaches the initial view with n = 2. Checking only
/// insertions misses NoTwo, while checking the representative breaks Advances.
/// The competing n = 3 successor must lose to the first representative.
/// The trailing sibling ensures replay stops counting at the failing step.
#[test]
fn view_actions_check_concrete_revisits() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("ViewStep.tla");
    let cfg = dir.path().join("ViewStep.cfg");
    std::fs::write(
        &spec,
        r#"---- MODULE ViewStep ----
EXTENDS Naturals
VARIABLES x, n
vars == <<x, n>>
Init == x = 0 /\ n = 0
Next == \/ x' = 1 - x /\ n' = (n + 1) % 4
        \/ x = 0 /\ x' = 1 /\ n' = 3
        \/ x = 1 /\ UNCHANGED vars
View == x
Advances == [][n' = n + 1 \/ (x = 0 /\ n' = 3)]_vars
NoTwo == [][n' # 2]_vars
====
"#,
    )
    .unwrap();
    for (property, code, generated) in [("Advances", 0, 5), ("NoTwo", 13, 4)] {
        std::fs::write(
            &cfg,
            format!("INIT Init\nNEXT Next\nVIEW View\nPROPERTY {property}\n"),
        )
        .unwrap();
        let base = ["check", arg(&spec), arg(&cfg), "--json"];
        for backend in BACKENDS.into_iter().chain(["gpu"]) {
            let gpu = backend == "gpu";
            let flags = if gpu {
                vec!["--gpu"]
            } else {
                vec!["--cpu", "--cpu-backend", backend, "--threads", "1"]
            };
            let out = run(&[&base[..], &flags].concat());
            let v = json(&out);
            if gpu
                && v["error"]["kind"] == "gpu_unavailable"
                && v["gpu_ineligible"]["blockers"]
                    .as_array()
                    .is_some_and(|bs| !bs.is_empty() && bs.iter().all(|b| b["kind"] == "device"))
            {
                continue;
            }
            assert_eq!(out.status.code(), Some(code), "{backend}: {v}");
            assert_eq!(counts(&v), (2, generated, 2), "{backend}: {v}");
            if gpu {
                assert_eq!(v["backend"], "gpu", "{v}");
            }
            if code == 13 {
                assert_eq!(v["violation"]["property"], property, "{v}");
                let path: Vec<_> = v["trace"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| {
                        (
                            s["vars"]["x"].as_u64().unwrap(),
                            s["vars"]["n"].as_u64().unwrap(),
                        )
                    })
                    .collect();
                assert_eq!(path, [(0, 0), (1, 1), (0, 2)], "{v}");
            }
        }
    }
}
