//! CLI answers pinned against TLC with one worker
use serde_json::{Value, json};
use std::{path::PathBuf, process::Command, sync::OnceLock};

fn binary() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let build = Command::new(env!("CARGO"))
            .args([
                "build",
                "--locked",
                "--bin",
                "warpspec",
                "--message-format=json",
            ])
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        String::from_utf8(build.stdout)
            .unwrap()
            .lines()
            .filter_map(|s| serde_json::from_str::<Value>(s).ok())
            .find_map(|v| v["executable"].as_str().map(PathBuf::from))
            .unwrap()
    })
}

fn cut(extra: &str) -> String {
    format!(
        "---- MODULE Cut ----\nEXTENDS Naturals, TLC, TLCExt\n{extra}\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 3\nP == [](x < 2)\nKeep == x < 2\nStep == x' < 2\nInv == x < 2\nLive == <> (x = 2)\nShow == [count |-> x]\nPost == PrintT(TLCGet(\"distinct\"))\n====\n"
    )
}

fn run(extra: &str, cfg: &str, backend: &str, exit: i32) -> Value {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("Cut.tla");
    std::fs::write(&spec, cut(extra)).unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        format!("INIT Init\nNEXT Next\n{cfg}\n"),
    )
    .unwrap();
    let mut cmd = Command::new(binary());
    cmd.arg("check").arg(spec).arg("--json");
    if backend == "gpu" {
        cmd.arg("--gpu");
    } else {
        cmd.args(["--cpu", "--cpu-backend", backend]);
    }
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(exit), "{backend} {cfg}: {out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn packed_verdict_and_first_failure() {
    for backend in ["auto", "jit", "rustc"] {
        let selected = if backend == "auto" { "jit" } else { backend };
        let pass = run("", "", backend, 0);
        assert_eq!(pass["cpu_backend"], selected);
        assert_counts(&pass, 4, 3, 3);
        for (cfg, name, distinct) in [
            ("PROPERTY P", "P", 3),
            ("CONSTRAINT Keep\nINVARIANT Inv", "Inv", 2),
            ("ACTION_CONSTRAINT Step\nINVARIANT Inv", "Inv", 2),
        ] {
            let r = run("", cfg, backend, 12);
            assert_eq!(r["cpu_backend"], selected);
            assert_eq!(r["violation"]["property"], name);
            assert_eq!(r["stats"]["generated"], 3);
            assert_eq!(r["stats"]["distinct"], distinct);
            let rows = r["trace"].as_array().unwrap();
            assert_eq!(
                rows.iter().map(|s| &s["vars"]["x"]).collect::<Vec<_>>(),
                vec![&json!(0), &json!(1), &json!(2)]
            );
            assert_eq!(rows[2]["pruned"] == true, distinct == 2);
        }
    }
}

#[test]
fn compiled_assignments_count_lazy_repeats_but_not_normalized_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("Assignments.tla");
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init NEXT Next CHECK_DEADLOCK FALSE",
    )
    .unwrap();
    for (body, generated, distinct) in [
        (
            r#"S(k) == {<<k,k>>} \cup ((k..k) \X (k..k))
Init == x = <<0,0>>
Next == x = <<0,0>> /\ x' \in S(1)"#,
            3,
            2,
        ),
        (
            r#"Z == UNION {{0, 1}, {1, 2}}
Init == x = 0
Next == x' \in Z \cup {1}"#,
            10,
            3,
        ),
    ] {
        std::fs::write(
            &spec,
            format!("---- MODULE Assignments ----\nEXTENDS Integers\nVARIABLE x\n{body}\n===="),
        )
        .unwrap();
        for backend in ["jit", "rustc", "auto", "interp"] {
            let out = Command::new(binary())
                .args(["check", "--json", "--cpu", "--cpu-backend", backend])
                .arg(&spec)
                .output()
                .unwrap();
            let result: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(out.status.code(), Some(0), "{backend}: {result}");
            assert_eq!(
                result["cpu_backend"],
                if backend == "auto" { "jit" } else { backend }
            );
            assert_counts(&result, generated, distinct, 2);
        }
    }
}

#[test]
fn an_empty_interval_function_cannot_prove_record_nonmembership() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("Interval.tla");
    std::fs::write(
        &spec,
        r#"---- MODULE Interval ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = IF x = 0 THEN 1 ELSE x
Inv == x \in 0..1 /\ ([i \in 2..1 |-> x] \notin [a: {0}])
===="#,
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init NEXT Next INVARIANT Inv",
    )
    .unwrap();
    for backend in ["jit", "rustc", "auto"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        let result: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(out.status.code(), Some(1), "{backend}: {result}");
        assert_eq!(result["result"], "stopped");
        assert_eq!(result["error"]["reason"], "unsupported");
        assert_eq!(result.get("stats"), Some(&Value::Null));
    }
}

#[test]
fn startup_print_is_not_repeated_on_decline() {
    for (backend, exit) in [("auto", 13), ("jit", 1), ("rustc", 1), ("gpu", 1)] {
        let r = run("ASSUME PrintT(\"once\")", "PROPERTY Live", backend, exit);
        assert_eq!(r["prints"], json!(["\"once\""]));
        if backend == "auto" {
            assert_eq!(r["cpu_backend"], "interp");
            assert_eq!(r["stats"]["generated"], 4);
            assert_eq!(r["stats"]["distinct"], 3);
            assert_eq!(r["backend"], "cpu");
            assert!(r.get("decline").is_none());
        } else {
            assert_eq!(r["error"]["reason"], "unsupported");
            assert_eq!(r.get("stats"), Some(&Value::Null));
        }
    }
}

#[test]
fn failure_replay_finishes_alias_and_postcondition_once() {
    for backend in ["jit", "rustc"] {
        let pass = run("", "POSTCONDITION Post", backend, 0);
        assert_eq!(pass["cpu_backend"], backend);
        assert_eq!(pass["prints"], json!(["3"]));
        let r = run(
            "",
            "PROPERTY P\nALIAS Show\nPOSTCONDITION Post",
            backend,
            12,
        );
        assert_eq!(r["cpu_backend"], backend);
        assert_eq!(r["prints"], json!(["3"]));
        let rows = r["trace"].as_array().unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row["vars"].clone())
                .collect::<Vec<_>>(),
            [json!({"count":0}), json!({"count":1}), json!({"count":2})]
        );
    }
}

#[test]
fn postcondition_cannot_replace_the_first_failure() {
    let post = r#"Bad == TLCGet("distinct") = 99"#;
    let failed = run(post, "POSTCONDITION Bad", "jit", 10);
    assert_eq!(failed["result"], "violation");
    assert_eq!(failed["violation"]["kind"], "postcondition");
    let earlier = run(post, "INVARIANT Inv\nPOSTCONDITION Bad", "jit", 12);
    assert_eq!(earlier["violation"]["property"], "Inv");
    let missing = run("", "POSTCONDITION Missing", "jit", 255);
    assert_eq!(missing["result"], "error");
}

#[test]
fn stopped_without_snapshot_preserves_startup_output() {
    for backend in ["jit", "rustc", "gpu"] {
        let r = run(
            "ASSUME PrintT(42)\nF(k) == TLCCache(k + 1, k)\nASSUME F(1) = 2",
            "",
            backend,
            1,
        );
        assert_eq!(r["prints"], json!(["42"]));
        assert_eq!(r["result"], "stopped");
    }
}

#[test]
fn liveness_counterexample_shows_alias() {
    let r = run("", "PROPERTY Live\nALIAS Show", "auto", 13);
    assert_eq!(r["lasso_trace"]["cycle"][0]["vars"], json!({"count":0}));
}

#[test]
fn resource_limit_falls_back_in_auto_and_stops_when_forced() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("BigFnSet.tla");
    std::fs::write(
        &spec,
        "---- MODULE BigFnSet ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 3\nInvBig == \\E f \\in [1..4 -> 1..9] : f[1] = x + 1\n====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT InvBig\n",
    )
    .unwrap();
    let run_backend = |backend: &str, exit: i32| -> Value {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(exit), "{backend}: {out:?}");
        serde_json::from_slice(&out.stdout).unwrap()
    };

    let auto = run_backend("auto", 0);
    assert_eq!(auto["cpu_backend"], "interp");
    assert_counts(&auto, 4, 3, 3);
    assert_eq!(auto["backend"], "cpu");
    assert!(auto.get("decline").is_none());

    for backend in ["jit", "rustc"] {
        let forced = run_backend(backend, 1);
        assert_eq!(forced["result"], "stopped");
        assert_eq!(forced["error"]["kind"], "capacity");
        let msg = forced["error"]["message"].as_str().unwrap();
        assert!(msg.contains("is too large"), "{backend}: {msg}");
        assert!(!msg.contains("TooLarge {"), "{backend}: {msg}");
    }
}

#[test]
fn initial_invariant_violation_omits_closing_totals() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("InitInv.tla");
    std::fs::write(
        &spec,
        "---- MODULE InitInv ----\nEXTENDS Naturals\nVARIABLE x\nInit == x \\in 0..4\nNext == UNCHANGED x\nInv == x # 3\n====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();
    for backend in ["auto", "jit", "rustc", "interp"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(12), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["violation"]["property"], "Inv");
        assert_eq!(r.get("stats"), Some(&Value::Null), "{backend}: {r}");
    }
    let out = Command::new(binary())
        .args(["check"])
        .arg(&spec)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(12), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(!text.contains("states generated"), "{text}");
}

#[test]
fn non_scalar_seen_states_and_violations_work_across_all_cpu_backends() {
    let dir = tempfile::tempdir().unwrap();

    // Non-scalar spec whose POSTCONDITION demands compiled SeenStates (PickSuccessor)
    let seen_spec = dir.path().join("NonScalarSeen.tla");
    std::fs::write(
        &seen_spec,
        "---- MODULE NonScalarSeen ----\n\
         EXTENDS TLCExt\n\
         VARIABLE s\n\
         Init == s \\in {\"a\", \"b\"}\n\
         Next == s' = s\n\
         Post == IF FALSE THEN PickSuccessor(TRUE) ELSE TRUE\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        seen_spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nPOSTCONDITION Post\n",
    )
    .unwrap();
    for (backend, expected_engine) in [
        ("auto", "jit"),
        ("jit", "jit"),
        ("rustc", "rustc"),
        ("interp", "interp"),
    ] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&seen_spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "ok", "{backend}: {r}");
        assert_eq!(r["cpu_backend"], expected_engine, "{backend}: {r}");
        assert_eq!(r["stats"]["distinct"], 2, "{backend}: {r}");
        assert_eq!(r["stats"]["generated"], 4, "{backend}: {r}");
    }

    // Non-scalar invariant violation decodes through compiled trace replay
    let inv_spec = dir.path().join("NonScalarInv.tla");
    std::fs::write(
        &inv_spec,
        "---- MODULE NonScalarInv ----\n\
         VARIABLES s, rec, flags\n\
         Init == s = \"start\" /\\ rec = [count |-> 0, label |-> \"red\"] /\\ flags = {1, 3}\n\
         Next == s' = \"bad\" /\\ rec' = [count |-> 1, label |-> \"blue\"] /\\ flags' = {2}\n\
         Inv == s # \"bad\"\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        inv_spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();
    let mut interp_trace: Option<Value> = None;
    for (backend, expected_engine) in [
        ("interp", "interp"),
        ("auto", "jit"),
        ("jit", "jit"),
        ("rustc", "rustc"),
    ] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&inv_spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(12), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["cpu_backend"], expected_engine, "{backend}: {r}");
        assert_eq!(r["violation"]["property"], "Inv", "{backend}: {r}");
        assert_eq!(r["stats"]["distinct"], 2, "{backend}: {r}");
        let trace = r["trace"].clone();
        assert_eq!(
            trace.as_array().map(Vec::len),
            Some(2),
            "{backend}: expected 2-state trace, got {r}"
        );
        if let Some(expected) = &interp_trace {
            assert_eq!(&trace, expected, "{backend}: trace diverged from interp");
        } else {
            interp_trace = Some(trace);
        }
    }

    // Non-scalar pruned invariant violation decodes through compiled pruned replay on all engines
    let pruned_spec = dir.path().join("NonScalarPruned.tla");
    std::fs::write(
        &pruned_spec,
        "---- MODULE NonScalarPruned ----\n\
         VARIABLES s, rec, flags\n\
         Init == s = \"start\" /\\ rec = [count |-> 0, label |-> \"red\"] /\\ flags = {1, 3}\n\
         Next == s' = \"bad\" /\\ rec' = [count |-> 1, label |-> \"blue\"] /\\ flags' = {2}\n\
         C == s # \"bad\"\n\
         Inv == s # \"bad\"\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        pruned_spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\n",
    )
    .unwrap();
    let mut pruned_interp_trace: Option<Value> = None;
    for (backend, expected_engine) in [
        ("interp", "interp"),
        ("auto", "jit"),
        ("jit", "jit"),
        ("rustc", "rustc"),
    ] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&pruned_spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(12), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["cpu_backend"], expected_engine, "{backend}: {r}");
        assert_eq!(r["violation"]["property"], "Inv", "{backend}: {r}");
        assert_eq!(r["stats"]["distinct"], 1, "{backend}: {r}");
        let trace = r["trace"].clone();
        assert_eq!(
            trace.as_array().map(Vec::len),
            Some(2),
            "{backend}: expected 2-state pruned trace, got {r}"
        );
        if let Some(expected) = &pruned_interp_trace {
            assert_eq!(
                &trace, expected,
                "{backend}: pruned trace diverged from interp"
            );
        } else {
            pruned_interp_trace = Some(trace);
        }
    }
}

#[test]
fn invariant_encoding_overflow_falls_back_under_auto_and_stops_when_compiled_required() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("InvOverflow.tla");
    std::fs::write(
        &spec,
        "---- MODULE InvOverflow ----\n\
         EXTENDS Sequences, Integers\n\
         VARIABLE q\n\
         Init == q = <<1, 2>>\n\
         Next == q' = q\n\
         Inv == {q[1] + 2} # {1}\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();

    for backend in ["interp", "auto"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "ok", "{backend}: {r}");
        assert_eq!(r["cpu_backend"], "interp", "{backend}: {r}");
        assert_eq!(r["stats"]["distinct"], 1, "{backend}: {r}");
        assert_eq!(r["stats"]["generated"], 2, "{backend}: {r}");
    }

    for backend in ["jit", "rustc"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "stopped", "{backend}: {r}");
        assert_eq!(r["error"]["kind"], "encoding_overflow");
        assert_eq!(r["trace"][0]["vars"]["q"], json!([1, 2]));
        assert_eq!(r["compiled_bfs"]["distinct"], 1);
        assert_eq!(r["compiled_bfs"]["init"], Value::Null);
        assert_eq!(r["stats"], Value::Null);
    }
}

fn assert_counts(report: &Value, generated: u64, distinct: u64, depth: u64) {
    let stats = &report["stats"];
    assert_eq!(stats["generated"], generated);
    assert_eq!(stats["distinct"], distinct);
    assert_eq!(stats["depth"], depth);
}

#[test]
fn cut_before_and_after_optimization() {
    use warpspec_gen::pipeline::{
        CompileRequest, CompileTarget, CompiledArtifact, EffectGrant,
        analysis::analyze,
        core_ir::verify_core,
        lower::{lower, lower_raw},
        schema::infer_schema,
        specialize::specialize,
    };
    use warpspec_interp::{RunConfig, StartupOutcome, startup};
    use warpspec_lir::{
        interp::{Error, Interp, Sink, Value},
        ir::Int,
        traced::{Event, Outcome, TraceWalk},
    };

    #[derive(Default)]
    struct Edge(Option<(u64, Outcome)>);
    impl Sink for Edge {
        fn generated(&mut self) {
            panic!()
        }
        fn overflow(&mut self) {
            panic!()
        }
        fn emit(&mut self, _: Value) {
            panic!()
        }
        fn pruned(&mut self, _: u32) {
            panic!()
        }
        fn trace(&mut self, event: Event<'_>) -> Result<bool, Error> {
            let Event::Build {
                slot: 0,
                copies: 1,
                state: [x],
                outcome,
                ..
            } = event
            else {
                panic!("{event:?}")
            };
            assert!(self.0.replace((*x, outcome)).is_none());
            Ok(false)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("Cut.tla");
    let cfg = spec.with_extension("cfg");
    std::fs::write(&spec, cut("")).unwrap();
    for (checks, expected) in [
        ("", (0, 4, 3, false)),
        ("PROPERTY P", (12, 3, 3, false)),
        ("CONSTRAINT Keep\nINVARIANT Inv", (12, 3, 2, true)),
        ("ACTION_CONSTRAINT Step\nINVARIANT Inv", (12, 3, 2, true)),
    ] {
        std::fs::write(&cfg, format!("INIT Init\nNEXT Next\n{checks}\n")).unwrap();
        let snapshot = startup(
            &spec,
            &cfg,
            RunConfig::recorded(Default::default(), Default::default()),
            |out| {
                let StartupOutcome::Ready(ready) = out else {
                    panic!()
                };
                Ok(ready.snapshot().unwrap().clone())
            },
        )
        .unwrap();
        let input = snapshot
            .compiler_input(CompileRequest::verdict(CompileTarget::Cpu(
                EffectGrant::Denied,
            )))
            .unwrap();
        let schema = infer_schema(analyze(&input, Default::default()).unwrap()).unwrap();
        let core = verify_core(specialize(schema).unwrap()).unwrap();
        let (CompiledArtifact::Verdict(raw), _) = lower_raw(&core).unwrap() else {
            panic!()
        };
        let package = lower(core).unwrap();
        let opt = package.lir().unwrap();
        assert!(!raw.meta.optimized && opt.meta.optimized);
        for model in [&raw, opt] {
            let it = Interp::new(model).unwrap();
            let state = |x: u64| Value::Array(vec![Value::int(Int::U64, x.into())]);
            let mut path = model.meta.init.clone();
            assert_eq!(path, [0]);
            let mut generated = model.meta.init_generated;
            let mut distinct = path.len();
            let (exit, pruned) = loop {
                let mut edge = Edge::default();
                it.call(
                    TraceWalk::Ordered.name(),
                    &mut [state(*path.last().unwrap())],
                    Some(&mut edge),
                )
                .unwrap();
                let (x, outcome) = edge.0.unwrap();
                generated += 1;
                if path.contains(&x) {
                    assert_eq!(outcome, Outcome::Kept);
                    break (0, false);
                }
                path.push(x);
                assert!(path.len() <= 3);
                match outcome {
                    Outcome::Kept => {
                        distinct += 1;
                        let code = it
                            .call("invariants_hold", &mut [state(x)], None)
                            .unwrap()
                            .bits()
                            .unwrap();
                        if code != 0 {
                            assert_eq!(code, 1);
                            break (12, false);
                        }
                    }
                    Outcome::Pruned { code: 1 } => break (12, true),
                    other => panic!("{other:?}"),
                }
            };
            assert_eq!(path, [0, 1, 2]);
            assert_eq!((exit, generated, distinct, pruned), expected, "{checks}");
        }
    }
}

#[test]
fn always_empty_sequence_compiles_on_cpu_and_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("EmptySeq.tla");
    std::fs::write(
        &spec,
        "---- MODULE EmptySeq ----\n\
         EXTENDS Naturals, Sequences\n\
         VARIABLES log, q, rec\n\
         Init == log = <<>> /\\ q = <<1, 2>> /\\ rec = [empty |-> <<>>, n |-> 0]\n\
         Next == log' = <<>> /\\ q' = q /\\ rec' = [empty |-> <<>>, n |-> (rec.n + 1) % 3]\n\
         Inv == Len(log) = 0 /\\ log = <<>> /\\ DOMAIN log = {} /\\ rec.empty = <<>> /\\ Len(q) = 2\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();

    for backend in ["interp", "jit", "rustc", "auto"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "ok", "{backend}: {r}");
        assert_counts(&r, 4, 3, 3);
        let expected_backend = if backend == "auto" { "jit" } else { backend };
        assert_eq!(r["cpu_backend"], expected_backend, "{backend}: {r}");
    }

    let gpu_out = Command::new(binary())
        .args(["check", "--json", "--gpu"])
        .arg(&spec)
        .output()
        .unwrap();
    let gpu: Value = serde_json::from_slice(&gpu_out.stdout).unwrap();
    if gpu["error"]["kind"] != "gpu_unavailable" {
        assert_eq!(gpu_out.status.code(), Some(0), "gpu: {gpu_out:?}");
        assert_eq!(gpu["result"], "ok", "gpu: {gpu}");
        assert!(
            matches!(gpu["backend"].as_str(), Some("gpu" | "metal")),
            "gpu: {gpu}"
        );
        assert_counts(&gpu, 4, 3, 3);
    }
}

#[test]
fn pure_startup_interval_definition_compiles_on_cpu_and_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("NamedInterval.tla");
    std::fs::write(
        &spec,
        "---- MODULE NamedInterval ----\n\
         EXTENDS Naturals\n\
         CONSTANT N\n\
         VARIABLES x, cfg\n\
         Reqs == 1..N\n\
         Initial == [i \\in 1..N |-> [id |-> i - 1, address |-> i]]\n\
         Init == x \\in Reqs /\\ cfg = Initial\n\
         Next == \\E r \\in Reqs : x' = cfg[r].address /\\ cfg' = cfg\n\
         Inv == x \\in Reqs /\\ cfg[x].id = x - 1\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "CONSTANT N = 3\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();

    for backend in ["interp", "jit", "rustc", "auto"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "ok", "{backend}: {r}");
        assert_counts(&r, 12, 3, 1);
        let expected_backend = if backend == "auto" { "jit" } else { backend };
        assert_eq!(r["cpu_backend"], expected_backend, "{backend}: {r}");
    }

    let gpu_out = Command::new(binary())
        .args(["check", "--json", "--gpu"])
        .arg(&spec)
        .output()
        .unwrap();
    let gpu: Value = serde_json::from_slice(&gpu_out.stdout).unwrap();
    if gpu["error"]["kind"] != "gpu_unavailable" {
        assert_eq!(gpu_out.status.code(), Some(0), "gpu: {gpu_out:?}");
        assert_eq!(gpu["result"], "ok", "gpu: {gpu}");
        assert!(
            matches!(gpu["backend"].as_str(), Some("gpu" | "metal")),
            "gpu: {gpu}"
        );
        assert_counts(&gpu, 12, 3, 1);
    }

    // An effectful interval definition must still be rejected at startup admission so its
    // side effect is never replayed during compilation.
    let noisy = dir.path().join("NoisyInterval.tla");
    std::fs::write(
        &noisy,
        "---- MODULE NoisyInterval ----\n\
         EXTENDS Naturals, TLC\n\
         VARIABLE x\n\
         Reqs == IF PrintT(\"once\") THEN 1..2 ELSE 1..2\n\
         Init == x \\in Reqs\n\
         Next == x' = x\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(noisy.with_extension("cfg"), "INIT Init\nNEXT Next\n").unwrap();
    let out = Command::new(binary())
        .args(["check", "--json", "--cpu", "--cpu-backend", "jit"])
        .arg(&noisy)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "noisy: {out:?}");
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(r["prints"], json!(["\"once\""]));
    assert_eq!(r["error"]["reason"], "unsupported");
}

#[test]
fn large_compound_set_membership_does_not_materialize() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("LargeTypeOK.tla");
    std::fs::write(
        &spec,
        "---- MODULE LargeTypeOK ----\n\
         EXTENDS Naturals, Sequences\n\
         VARIABLES f, r, s, p\n\
         Entry == [a: 0..99, b: 0..99]\n\
         Init ==\n\
           /\\ f = [i \\in 1..4 |-> [a |-> i, b |-> 0]]\n\
           /\\ r = [a |-> 0, b |-> 1]\n\
           /\\ s = {1, 2}\n\
           /\\ p = <<1, 2>>\n\
         Next ==\n\
           /\\ f' = [f EXCEPT ![1].b = (@ + 1) % 3]\n\
           /\\ r' = [r EXCEPT !.a = (@ + 1) % 3]\n\
           /\\ s' = s\n\
           /\\ p' = p\n\
         TypeOK ==\n\
           /\\ f \\in [1..4 -> Entry]\n\
           /\\ r \\in Entry\n\
           /\\ s \\in SUBSET (1..16)\n\
           /\\ p \\in (1..100) \\X (1..100)\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        spec.with_extension("cfg"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
    )
    .unwrap();

    for backend in ["interp", "jit", "rustc", "auto"] {
        let out = Command::new(binary())
            .args(["check", "--json", "--cpu", "--cpu-backend", backend])
            .arg(&spec)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{backend}: {out:?}");
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"], "ok", "{backend}: {r}");
        assert_counts(&r, 4, 3, 3);
        let expected_backend = if backend == "auto" { "jit" } else { backend };
        assert_eq!(r["cpu_backend"], expected_backend, "{backend}: {r}");
    }

    let gpu_out = Command::new(binary())
        .args(["check", "--json", "--gpu"])
        .arg(&spec)
        .output()
        .unwrap();
    let gpu: Value = serde_json::from_slice(&gpu_out.stdout).unwrap();
    if gpu["error"]["kind"] != "gpu_unavailable" {
        assert_eq!(gpu_out.status.code(), Some(0), "gpu: {gpu_out:?}");
        assert_eq!(gpu["result"], "ok", "gpu: {gpu}");
        assert!(
            matches!(gpu["backend"].as_str(), Some("gpu" | "metal")),
            "gpu: {gpu}"
        );
        assert_counts(&gpu, 4, 3, 3);
    }
}

#[test]
fn view_runs_on_gpu_and_matches_cpu_pass_and_violation() {
    let dir = tempfile::tempdir().unwrap();
    // 1. Passing VIEW that collapses an unbounded counter `step`, including multiple initial
    //    states sharing the same view key.
    let pass = dir.path().join("ViewPass.tla");
    std::fs::write(
        &pass,
        "---- MODULE ViewPass ----\n\
         EXTENDS Naturals\n\
         VARIABLES x, step\n\
         Init == x = 0 /\\ step \\in {0, 1}\n\
         Next == x' = (x + 1) % 3 /\\ step' = step + 1\n\
         View == x\n\
         Inv == x < 3\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        pass.with_extension("cfg"),
        "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\n",
    )
    .unwrap();

    let cpu_pass = Command::new(binary())
        .args(["check", "--json", "--cpu", "--cpu-backend", "interp"])
        .arg(&pass)
        .output()
        .unwrap();
    assert_eq!(cpu_pass.status.code(), Some(0), "cpu pass: {cpu_pass:?}");
    let cpu_pass_v: Value = serde_json::from_slice(&cpu_pass.stdout).unwrap();

    let gpu_pass = Command::new(binary())
        .args(["check", "--json", "--gpu"])
        .arg(&pass)
        .output()
        .unwrap();
    let gpu_pass_v: Value = serde_json::from_slice(&gpu_pass.stdout).unwrap();
    if gpu_pass_v["error"]["kind"] == "gpu_unavailable" {
        return;
    }
    assert_eq!(gpu_pass.status.code(), Some(0), "gpu pass: {gpu_pass_v}");
    assert_eq!(gpu_pass_v["result"], "ok", "gpu pass: {gpu_pass_v}");
    assert!(
        matches!(gpu_pass_v["backend"].as_str(), Some("gpu" | "metal")),
        "gpu pass: {gpu_pass_v}"
    );
    assert_eq!(
        gpu_pass_v["stats"]["distinct"],
        cpu_pass_v["stats"]["distinct"]
    );
    assert_eq!(
        gpu_pass_v["stats"]["generated"],
        cpu_pass_v["stats"]["generated"]
    );
    assert_eq!(gpu_pass_v["stats"]["depth"], cpu_pass_v["stats"]["depth"]);

    // 2. Violated invariant under VIEW: counts, property name, and trace must match interp.
    let fail = dir.path().join("ViewFail.tla");
    std::fs::write(
        &fail,
        "---- MODULE ViewFail ----\n\
         EXTENDS Naturals\n\
         VARIABLES x, step\n\
         Init == x = 0 /\\ step = 0\n\
         Next == x' = (x + 1) % 4 /\\ step' = step + 1\n\
         View == x\n\
         Inv == x < 3\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        fail.with_extension("cfg"),
        "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\n",
    )
    .unwrap();

    let cpu_fail = Command::new(binary())
        .args(["check", "--json", "--cpu", "--cpu-backend", "interp"])
        .arg(&fail)
        .output()
        .unwrap();
    assert_eq!(cpu_fail.status.code(), Some(12), "cpu fail: {cpu_fail:?}");
    let cpu_fail_v: Value = serde_json::from_slice(&cpu_fail.stdout).unwrap();

    let gpu_fail = Command::new(binary())
        .args(["check", "--json", "--gpu"])
        .arg(&fail)
        .output()
        .unwrap();
    assert_eq!(gpu_fail.status.code(), Some(12), "gpu fail: {gpu_fail:?}");
    let gpu_fail_v: Value = serde_json::from_slice(&gpu_fail.stdout).unwrap();
    assert!(
        matches!(gpu_fail_v["backend"].as_str(), Some("gpu" | "metal")),
        "gpu fail: {gpu_fail_v}"
    );
    assert_eq!(
        gpu_fail_v["violation"]["property"],
        cpu_fail_v["violation"]["property"]
    );
    assert_eq!(
        gpu_fail_v["stats"]["distinct"],
        cpu_fail_v["stats"]["distinct"]
    );
    assert_eq!(
        gpu_fail_v["stats"]["generated"],
        cpu_fail_v["stats"]["generated"]
    );
    assert_eq!(gpu_fail_v["trace"], cpu_fail_v["trace"]);

    // 3. Initial-state VIEW evaluation error: GPU declines cleanly via Evidence::InitView
    //    and automatic mode falls back to CPU matching interp.
    let init_err = dir.path().join("ViewInitErr.tla");
    std::fs::write(
        &init_err,
        "---- MODULE ViewInitErr ----\n\
         EXTENDS Integers\n\
         VARIABLE x\n\
         Init == x = 0\n\
         Next == x' = 1\n\
         View == 1 \\div x\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(
        init_err.with_extension("cfg"),
        "INIT Init\nNEXT Next\nVIEW View\n",
    )
    .unwrap();

    let cpu_ie = Command::new(binary())
        .args(["check", "--json", "--cpu", "--cpu-backend", "interp"])
        .arg(&init_err)
        .output()
        .unwrap();
    let cpu_ie_v: Value = serde_json::from_slice(&cpu_ie.stdout).unwrap();

    let auto_ie = Command::new(binary())
        .args(["check", "--json"])
        .arg(&init_err)
        .output()
        .unwrap();
    assert_eq!(auto_ie.status.code(), cpu_ie.status.code());
    let auto_ie_v: Value = serde_json::from_slice(&auto_ie.stdout).unwrap();
    assert_eq!(auto_ie_v["result"], cpu_ie_v["result"]);
}
