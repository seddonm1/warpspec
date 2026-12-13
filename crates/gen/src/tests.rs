use super::{
    Args, CodeSize, InitStop, Report, distinct_outputs, emit, refuse_shared_meta,
    refuse_shared_outputs, too_large,
};
use crate::compile::{HARD_MAX_BYTES, SOFT_MAX_BYTES, compile, generate};
use crate::ty::{Edge, Past, Reach, Ty};
use clap::Parser;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use warpspec_lir::Dialect;

/// Code past 16 MB is generated again with loops and interned variables, and refused only
/// past 64 MB, with its size rounded up so it never reads as the limit itself
#[test]
fn generated_code_retries_past_16_mb_and_stops_past_64_mb() {
    assert_eq!((SOFT_MAX_BYTES, HARD_MAX_BYTES), (16 << 20, 64 << 20));
    for (bytes, want) in [
        (0, CodeSize::Small),
        (16 << 20, CodeSize::Small),
        ((16 << 20) + 1, CodeSize::Large),
        (40 << 20, CodeSize::Large),
        (64 << 20, CodeSize::Large),
        ((64 << 20) + 1, CodeSize::TooLarge),
        (317 << 20, CodeSize::TooLarge),
    ] {
        assert_eq!(CodeSize::of(bytes), want, "{bytes} bytes");
    }
    assert_eq!(
        too_large((64 << 20) + 1, HARD_MAX_BYTES, false),
        "generated code is 65 MB, over the 64 MB limit (--max-code-mb 65 lets it through): runtime set operations unroll per element"
    );
    assert_eq!(
        too_large(91 << 20, HARD_MAX_BYTES, true),
        "generated code is 91 MB, over the 64 MB limit (--max-code-mb 91 lets it through): runtime set operations unroll per element (--skip-liveness checks safety only)"
    );
    assert_eq!(
        too_large(1_500_000, 1 << 20, false),
        "generated code is 2 MB, over the 1 MB limit (--max-code-mb 2 lets it through): runtime set operations unroll per element"
    );
    let parsed = |extra: &[&str]| {
        Args::try_parse_from([&["tla-gpu-gen", "S.tla", "S.cfg", "out.rs"][..], extra].concat())
            .expect("args")
    };
    assert_eq!(
        parsed(&[]).code_limits(),
        crate::compile::CodeLimits {
            soft: Some(SOFT_MAX_BYTES),
            hard: Some(HARD_MAX_BYTES),
        }
    );
    assert_eq!(
        parsed(&["--max-code-mb", "0"]).code_limits(),
        crate::compile::CodeLimits {
            soft: None,
            hard: None,
        }
    );
    assert_eq!(
        parsed(&["--max-code-mb", "32"]).code_limits(),
        crate::compile::CodeLimits {
            soft: Some(32 << 20),
            hard: Some(32 << 20),
        }
    );
    assert_eq!(parsed(&[]).temps_limit(), crate::stage::DEFAULT_MAX_TEMPS);
    assert_eq!(parsed(&["--max-temps", "0"]).temps_limit(), usize::MAX);
    assert_eq!(parsed(&["--max-temps", "1000"]).temps_limit(), 1000);
    let copies = |args: &[&str]| crate::stage::branch_work_limit(parsed(args).temps_limit());
    assert_eq!(copies(&[]), 2_500_000);
    assert_eq!(copies(&["--max-temps", "1000"]), 2_500_000);
    assert_eq!(copies(&["--max-temps", "8000000"]), 8_000_000);
    assert_eq!(copies(&["--max-temps", "0"]), usize::MAX);
}

/// Raising the staging budget must keep the last candidate, not truncate
/// a step predicate to its default inline bound.
#[test]
fn a_larger_budget_unrolls_the_whole_step_domain() {
    let body = r"EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {257}
TypeOK == s \subseteq 1..257
Step == [][\A i \in s' : i # 257]_s";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Step\n";
    let files = [("Main", body)];
    let err = in_spec_dir("step-default", &files, cfg, &[], crate::run).unwrap_err();
    assert!(err.to_string().contains("257 candidates"), "{err}");
    in_spec_dir(
        "step-large",
        &files,
        cfg,
        &["--max-temps", "8000000"],
        crate::run,
    )
    .unwrap();
}

/// --emit-lir takes only a .lir path, where the JIT looks for the IR beside the .json
#[test]
fn emit_lir_requires_the_lir_extension() {
    let parse = |p: &str| {
        Args::try_parse_from(["tla-gpu-gen", "S.tla", "S.cfg", "out.rs", "--emit-lir", p])
    };
    let args = parse("cpu.lir").expect("a .lir path parses");
    assert_eq!(args.emit_lir, Some(std::path::PathBuf::from("cpu.lir")));
    for bad in ["cpu.ir", "cpu", "cpu.lir.json"] {
        let Err(err) = parse(bad) else {
            panic!("{bad} parsed")
        };
        let err = err.to_string();
        assert!(err.contains("does not end in .lir"), "{bad}: {err}");
    }
}

/// f[a] and f[b] get different integer encodings from the invariant, so permuting a and
/// b can't copy bits between them; TLC counts 3/7/1 here, and copying gave 4/8/1
#[test]
fn symmetry_refuses_fields_with_different_encodings() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let out = std::env::temp_dir().join("tla-gpu-gen-symbounds.rs");
    let args = Args::parse_from([
        "tla-gpu-gen",
        &format!("{dir}/SymBounds.tla"),
        &format!("{dir}/SymBounds.cfg"),
        out.to_str().unwrap(),
    ]);
    let err = compile(
        &args,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &mut BTreeSet::new(),
    )
    .err()
    .expect("SymBounds must be refused");
    assert!(
        format!("{err:?}").contains("its type differs from its symmetric image's"),
        "{err:?}"
    );
}

/// Compiled SYMMETRY refuses moved fields whose values may be incomparable in TLC (such as
/// `{u, FALSE, b_1}` or equal-sized functions `(FALSE :> 1)` vs `(0 :> 1)`), while accepting
/// functions that TLC orders by cardinality first
#[test]
fn symmetry_refuses_incomparable_types_and_allows_diff_len_functions() {
    let scalar_cycle = "\
EXTENDS TLC
CONSTANTS b_1, u, p1, p2, p3
VARIABLE x
Sym == Permutations({p1, p2, p3})
TypeOK == x \\in [{p1, p2, p3} -> {u, FALSE, b_1}]
Init ==
    \\/ x = (p1 :> u) @@ (p2 :> FALSE) @@ (p3 :> b_1)
    \\/ x = (p1 :> b_1) @@ (p2 :> u) @@ (p3 :> FALSE)
    \\/ x = (p1 :> FALSE) @@ (p2 :> b_1) @@ (p3 :> u)
Next == UNCHANGED x
";
    let scalar_cfg = "CONSTANTS b_1 = b_1 u = u p1 = p1 p2 = p2 p3 = p3\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    assert!(
        compile_main("sym-incomp-scalar", &[("Main", scalar_cycle)], scalar_cfg).is_err(),
        "incomparable scalar cycle must be refused"
    );
    let scalar_typed_cfg = format!("{scalar_cfg}INVARIANT TypeOK\n");
    assert!(
        compile_main(
            "sym-incomp-scalar-typed",
            &[("Main", scalar_cycle)],
            &scalar_typed_cfg
        )
        .is_err(),
        "typed incomparable scalar cycle must be refused"
    );

    let eq_len_fun = "\
EXTENDS Integers, TLC
CONSTANTS p1, p2
VARIABLE x
Sym == Permutations({p1, p2})
Init ==
    \\/ x = (p1 :> (FALSE :> 1)) @@ (p2 :> (0 :> 1))
    \\/ x = (p1 :> (0 :> 1)) @@ (p2 :> (FALSE :> 1))
Next == UNCHANGED x
";
    let eq_len_cfg =
        "CONSTANTS p1 = p1 p2 = p2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let err = compile_main("sym-incomp-fun-eq", &[("Main", eq_len_fun)], eq_len_cfg)
        .expect_err("equal-sized incomparable function domains must be refused");
    assert!(format!("{err:?}").contains("incomparable"), "{err:?}");

    let diff_len_fun = "\
EXTENDS Integers, TLC
CONSTANTS p1, p2, p3
VARIABLE x
F1 == (FALSE :> 1)
F2 == (0 :> 1 @@ 1 :> 1)
F3 == (-1 :> 1 @@ 2 :> 1)
Sym == Permutations({p1, p2, p3})
Init ==
    \\/ x = (p1 :> F1) @@ (p2 :> F2) @@ (p3 :> F3)
    \\/ x = (p1 :> F2) @@ (p2 :> F3) @@ (p3 :> F1)
    \\/ x = (p1 :> F3) @@ (p2 :> F1) @@ (p3 :> F2)
Next == UNCHANGED x
";
    let diff_len_cfg = "CONSTANTS p1 = p1 p2 = p2 p3 = p3\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let err = compile_main(
        "sym-map-mixed-keys",
        &[("Main", diff_len_fun)],
        diff_len_cfg,
    )
    .expect_err("Lay::Map with mixed incomparable domain keys must be refused");
    assert!(
        format!("{err:?}").contains("incomparable domain keys"),
        "{err:?}"
    );

    let diff_len_tup = "\
EXTENDS Integers, TLC
CONSTANTS p1, p2, p3
VARIABLE x
T1 == <<FALSE>>
T2 == <<0, 1>>
T3 == <<-1, 2>>
Sym == Permutations({p1, p2, p3})
TypeOK == x \\in [{p1, p2, p3} -> {T1, T2, T3}]
Init ==
    \\/ x = (p1 :> T1) @@ (p2 :> T2) @@ (p3 :> T3)
    \\/ x = (p1 :> T2) @@ (p2 :> T3) @@ (p3 :> T1)
    \\/ x = (p1 :> T3) @@ (p2 :> T1) @@ (p3 :> T2)
Next == UNCHANGED x
";
    let diff_len_tup_cfg = format!("{diff_len_cfg}INVARIANT TypeOK\n");
    let (m, _) = compile_model(
        "sym-comp-tup-diff",
        &[("Main", diff_len_tup)],
        &diff_len_tup_cfg,
    )
    .expect("different-length tuples compare by length in TLC");
    assert!(m.canon.is_some());

    let eq_len_tup = "\
EXTENDS Integers, TLC
CONSTANTS p1, p2
VARIABLE x
Sym == Permutations({p1, p2})
TypeOK == x \\in [{p1, p2} -> {<<FALSE>>, <<0>>}]
Init ==
    \\/ x = (p1 :> <<FALSE>>) @@ (p2 :> <<0>>)
    \\/ x = (p1 :> <<0>>) @@ (p2 :> <<FALSE>>)
Next == UNCHANGED x
";
    let eq_len_tup_cfg = format!("{eq_len_cfg}INVARIANT TypeOK\n");
    let err = compile_main(
        "sym-incomp-tup-eq",
        &[("Main", eq_len_tup)],
        &eq_len_tup_cfg,
    )
    .expect_err("equal-length incomparable tuples must be refused");
    assert!(format!("{err:?}").contains("incomparable types"), "{err:?}");

    // Interned (`Ty::Dyn`) variable whose TypeOK singleton `{F}` becomes incomparable with
    // its symmetric image `swap(F)` must be refused under SYMMETRY
    let dyn_incomp = "\
EXTENDS Naturals, Sequences, TLC
CONSTANTS p1, p2
VARIABLE q
F == (p1 :> 0) @@ (p2 :> FALSE)
Sym == Permutations({p1, p2})
Init == q = << >>
Grow == Len(q) < 2 /\\ q' = Append(q, <<F>>)
Prune == q # << >> /\\ q' = SelectSeq(Tail(q), LAMBDA s : Len(s) > 0)
Next == Grow \\/ Prune
TypeOK == q \\in Seq(Seq({F}))
";
    let dyn_incomp_cfg = "CONSTANTS p1 = p1 p2 = p2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    let dyn_dir =
        std::env::temp_dir().join(format!("tla-gpu-gen-dyn-incomp-{}", std::process::id()));
    std::fs::create_dir_all(&dyn_dir).unwrap();
    std::fs::write(
        dyn_dir.join("Main.tla"),
        format!("---- MODULE Main ----\n{dyn_incomp}\n====\n"),
    )
    .unwrap();
    std::fs::write(dyn_dir.join("Main.cfg"), dyn_incomp_cfg).unwrap();
    let dyn_args = Args::parse_from([
        "tla-gpu-gen",
        dyn_dir.join("Main.tla").to_str().unwrap(),
        dyn_dir.join("Main.cfg").to_str().unwrap(),
        dyn_dir.join("out.rs").to_str().unwrap(),
    ]);
    let err = crate::compile::generate_nullable(&dyn_args)
        .err()
        .expect("interned singleton whose symmetric image is incomparable must be refused");
    let _ = std::fs::remove_dir_all(&dyn_dir);
    assert!(format!("{err:?}").contains("symmetric images"), "{err:?}");
}

/// Fixed-variable `VIEW` + `SYMMETRY` lowers cleanly to LIR, Metal (MSL), and CUDA (NVRTC),
/// executes to TLC's exact counts in the LIR interpreter, and rejects unfingerprintable values
/// written to variables omitted from `VIEW` (matching TLC's `deepNormalize` pass)
#[test]
fn view_with_symmetry_lowers_to_lir_msl_and_cuda_and_checks_omitted_vars() {
    use warpspec_lir::interp::{Interp, Sink, Value};
    struct Collector {
        emitted: Vec<Vec<u64>>,
        generated: u64,
        overflows: u64,
    }
    impl Sink for Collector {
        fn generated(&mut self) {
            self.generated += 1;
        }
        fn overflow(&mut self) {
            self.overflows += 1;
        }
        fn pruned(&mut self, _: u32) {}
        fn emit(&mut self, state: Value) {
            if let Value::Array(ws) = state {
                self.emitted.push(
                    ws.iter()
                        .map(|v| v.bits().expect("a word") as u64)
                        .collect(),
                );
            }
        }
    }
    let to_val = |s: &[u64]| {
        Value::Array(
            s.iter()
                .map(|&w| Value::Int(warpspec_lir::ir::Int::U64, i128::from(w)))
                .collect(),
        )
    };

    let main = "\
EXTENDS Naturals, TLC
CONSTANTS s1, s2
VARIABLES x, y
Sym == Permutations({s1, s2})
V == y
Init == x \\in {s1, s2} /\\ y = 0
Next == y < 2 /\\ x' \\in {s1, s2} /\\ y' = y + 1
";
    let cfg = "CONSTANTS s1 = s1 s2 = s2\nSYMMETRY Sym\nVIEW V\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let (model, report) = compile_model("view-sym-lir", &[("Main", main)], cfg)
        .expect("fixed-variable VIEW + SYMMETRY compiles");
    let src = emit::file(&model, &report);

    // 1. LIR lowering + execution
    let lir = warpspec_lir::lower(&src).expect("VIEW + SYMMETRY lowers to LIR");
    assert!(lir.meta.view && lir.meta.symmetry);
    let it = Interp::new(&lir).expect("an interpreter");
    let mut seen = BTreeSet::new();
    let mut frontier = Vec::new();
    let mut generated = model.init_generated as u64;
    for s in &model.init {
        let fp = it
            .call("fingerprint", &mut [to_val(s)], None)
            .expect("fingerprint runs")
            .bits()
            .expect("u64 fp") as u64;
        if seen.insert(fp) {
            frontier.push(s.clone());
        }
    }
    assert_eq!((model.init.len(), seen.len()), (1, 1));
    let mut depth = 0u64;
    while !frontier.is_empty() {
        depth += 1;
        let mut next = Vec::new();
        for s in &frontier {
            let mut col = Collector {
                emitted: Vec::new(),
                generated: 0,
                overflows: 0,
            };
            it.call("successors", &mut [to_val(s)], Some(&mut col))
                .expect("successors runs");
            assert_eq!(col.overflows, 0, "unexpected overflow");
            generated += col.generated;
            for succ in col.emitted {
                let fp = it
                    .call("fingerprint", &mut [to_val(&succ)], None)
                    .expect("fp")
                    .bits()
                    .expect("u64 fp") as u64;
                if seen.insert(fp) {
                    next.push(succ);
                }
            }
        }
        frontier = next;
    }
    assert_eq!((seen.len() as u64, generated, depth), (3, 6, 3));

    // 2. Metal (MSL) and CUDA (NVRTC) dialect lowering
    for d in [crate::Dialect::Msl, crate::Dialect::Cuda] {
        let low = warpspec_lir::lower_model(&src, "ViewSymFixed", d)
            .unwrap_or_else(|e| panic!("ViewSymFixed {d:?}: {}", e.reason));
        assert!(low.code.contains("canon("), "missing canon in {d:?}");
    }

    // 3. Unfingerprintable successor written to a variable omitted from VIEW is caught
    // (either refused at compile time or stops with overflow in LIR, never succeeding cleanly)
    let omitted = "\
EXTENDS TLC
CONSTANTS s1, s2
VARIABLES x, s
Sym == Permutations({s1, s2})
V == x
Init == x = 0 /\\ s = {}
Next == x' = 1 /\\ s' = {1, TRUE}
";
    if let Ok((m2, r2)) = compile_model("view-sym-omitted", &[("Main", omitted)], cfg) {
        let src2 = emit::file(&m2, &r2);
        let lir2 = warpspec_lir::lower(&src2).expect("omitted lowers");
        let it2 = Interp::new(&lir2).expect("an interpreter");
        let mut col = Collector {
            emitted: Vec::new(),
            generated: 0,
            overflows: 0,
        };
        it2.call("successors", &mut [to_val(&m2.init[0])], Some(&mut col))
            .expect("successors runs");
        assert!(
            col.overflows > 0,
            "omitted unfingerprintable variable must stop with overflow, not succeed"
        );
    }
}

/// With Strict TRUE, the lemma G(Succ)!Grows fails for the graph with no edges, and TLC
/// stops on the false ASSUME; with Strict FALSE it holds and TLC finds no state
#[test]
fn parameterized_instance_assume_is_staged() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let run = |cfg: &str| {
        let out = std::env::temp_dir().join(format!("tla-gpu-gen-{cfg}.rs"));
        let args = Args::parse_from([
            "tla-gpu-gen",
            &format!("{dir}/ParamAssume.tla"),
            &format!("{dir}/{cfg}.cfg"),
            out.to_str().unwrap(),
        ]);
        compile(
            &args,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut BTreeSet::new(),
        )
    };
    let err = run("ParamAssumeFalse")
        .err()
        .expect("a false ASSUME must be refused");
    assert!(
        format!("{err:?}")
            .contains("Assumption line 8, col 8 to line 8, col 58 of module ParamAssume is false"),
        "{err:?}"
    );
    let (model, _) = run("ParamAssume").expect("a true ASSUME generates");
    assert_eq!((model.init.len(), model.init_generated), (0, 0));
    assert!(model.slots.is_empty());
}

/// Init's overlapping disjuncts keep each distinct initial state once (in the order first
/// reached, so a simulation picks each as often as any other), while counting every
/// complete state Init generates as TLC does (4 generated, 3 distinct for `0..1 \/ 1..2`);
/// once all variables are assigned, a later disjunction is a Boolean guard and does not
/// fork again (1 generated, 1 distinct for `x \in 0..2 /\ (x = 0 \/ x = 0)`)
#[test]
fn init_keeps_each_state_once() {
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-initdup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
            dir.join("InitDup.tla"),
            "---- MODULE InitDup ----\nEXTENDS Naturals\nVARIABLE x\nInit == (x \\in 0..1) \\/ (x \\in 1..2)\nNext == x' = x\n====\n",
        )
        .unwrap();
    std::fs::write(dir.join("InitDup.cfg"), "INIT Init\nNEXT Next\n").unwrap();
    let args = Args::parse_from([
        "tla-gpu-gen",
        dir.join("InitDup.tla").to_str().unwrap(),
        dir.join("InitDup.cfg").to_str().unwrap(),
        dir.join("out.rs").to_str().unwrap(),
    ]);
    let (model, _) = compile(
        &args,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &mut BTreeSet::new(),
    )
    .expect("InitDup generates");
    // TLC reports "4 states generated, with 3 of them distinct" on InitDup: Init keeps each
    // distinct state once while counting every generated initial state
    assert_eq!((model.init.len(), model.init_generated), (3, 4));
    assert_eq!(
        model
            .init
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3,
        "{:?}",
        model.init
    );
    std::fs::write(
            dir.join("InitGuard.tla"),
            "---- MODULE InitGuard ----\nEXTENDS Naturals\nVARIABLE x\nInit == x \\in 0..2 /\\ (x = 0 \\/ x = 0)\nNext == x' = x\n====\n",
        )
        .unwrap();
    std::fs::write(dir.join("InitGuard.cfg"), "INIT Init\nNEXT Next\n").unwrap();
    let args = Args::parse_from([
        "tla-gpu-gen",
        dir.join("InitGuard.tla").to_str().unwrap(),
        dir.join("InitGuard.cfg").to_str().unwrap(),
        dir.join("out_guard.rs").to_str().unwrap(),
    ]);
    let (guard, _) = compile(
        &args,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &mut BTreeSet::new(),
    )
    .expect("InitGuard generates");
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!((guard.init.len(), guard.init_generated), (1, 1));
}

/// An Init whose last conjunct ranges over a filter of a record set TLC keeps lazy lists
/// the members the filter keeps as one branch, filtering the record set once for both
/// enumerations of Init; it lists the same initial states in the same order as the same
/// Init written as a quantifier, which takes the generic walk one member at a time
#[test]
fn a_filtered_record_set_init_lists_the_states_tlc_lists() {
    let dir =
        std::env::temp_dir().join(format!("tla-gpu-gen-filtered-init-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = |name: &str, init: &str| {
        std::fs::write(
            dir.join(format!("{name}.tla")),
            format!(
                "---- MODULE {name} ----\nEXTENDS Naturals\nVARIABLE can\n\
                     Can == [black : 0..40, white : 0..40]\nInit == {init}\n\
                     Next == UNCHANGED can\nTypeOK == can \\in Can\n====\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join(format!("{name}.cfg")),
            "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
        )
        .unwrap();
        let args = Args::parse_from([
            "tla-gpu-gen",
            dir.join(format!("{name}.tla")).to_str().unwrap(),
            dir.join(format!("{name}.cfg")).to_str().unwrap(),
            dir.join(format!("{name}.rs")).to_str().unwrap(),
        ]);
        compile(
            &args,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut BTreeSet::new(),
        )
        .unwrap_or_else(|e| panic!("{name} generates: {e:#}"))
        .0
    };
    let filtered = model(
        "FilteredInit",
        "can \\in {c \\in Can : c.black + c.white \\in 1..40}",
    );
    let walked = model(
        "WalkedInit",
        "\\E c \\in Can : c.black + c.white \\in 1..40 /\\ can = c",
    );
    std::fs::remove_dir_all(&dir).unwrap();
    // TLC: 860 initial states, each generated once (41 * 42 / 2 - 1 cans of 1 to 40 beans)
    assert_eq!((filtered.init.len(), filtered.init_generated), (860, 860));
    assert_eq!(filtered.init, walked.init);
    assert_eq!(filtered.init_at, walked.init_at);
    assert_eq!(filtered.init_generated, walked.init_generated);
}

/// A CONSTRAINT that raises TLC's error on an initial state after the first stops the run
/// once the states before it are checked, which the model's `INIT_CONSTRAINT_ERROR` says in
/// TLC's words; an Init branch that raises after the first states is `INIT_EVAL_ERROR`. A
/// model with neither writes no constant for them, so its code, and its checkpoints'
/// identity, stay what they were
#[test]
fn init_constraint_errors_are_recorded_where_tlc_stops() {
    let model = |case: &str, body: &str, cfg: &str| {
        let (m, r) = compile_model(case, &[("Main", body)], cfg).expect(case);
        let src = emit::file(&m, &r);
        (m, src)
    };
    let cfg = |rest: &str| format!("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n{rest}");
    let base = "EXTENDS Integers, TLC\nVARIABLE x\nInit == x \\in 0..2\nNext == UNCHANGED x\n";

    // nothing fails before the CONSTRAINT's error on x = 2, which TLC reports in its words
    let (m, src) = model(
        "init-constraint-error",
        &format!("{base}Keep == IF x = 2 THEN Assert(FALSE, \"l\u{e9}te\") ELSE TRUE\nInv == TRUE"),
        &cfg("CONSTRAINT Keep\nINVARIANT Inv\n"),
    );
    assert_eq!(m.init.len(), 2);
    assert!(
        matches!(m.init_error, Some(InitStop::Constraint(_))),
        "{:?}",
        m.init_error
    );
    let line = src
        .lines()
        .find(|l| l.starts_with("pub const INIT_CONSTRAINT_ERROR"))
        .expect("the constant");
    assert!(line.contains("Evaluating Init failed"), "{line}");
    assert!(line.is_ascii(), "{line}");

    // the branch that raises TLC's error after x = 0 is Init's own error
    let (m, src) = model(
        "init-fault-order",
        "EXTENDS Naturals\nVARIABLE x\nInit == x = 0 \\/ x = (1 \\div 0)\nNext == UNCHANGED x\nInv == x # 0",
        &cfg("INVARIANT Inv\n"),
    );
    assert_eq!(m.init.len(), 1);
    assert!(
        matches!(m.init_error, Some(InitStop::Eval(_))),
        "{:?}",
        m.init_error
    );
    assert!(!src.contains("INIT_CONSTRAINT_ERROR"), "{src}");

    // an unchanged model writes none of the constants
    let (m, src) = model(
        "init-unchanged",
        &format!("{base}Inv == x \\in 0..2"),
        &cfg("INVARIANT Inv\n"),
    );
    assert_eq!((m.init.len(), m.init_error.as_ref()), (3, None));
    assert!(!src.contains("INIT_CONSTRAINT_ERROR"), "{src}");
}

/// Specs SANY accepts that the tla-mc front end refused now generate: SanyFront has a proof
/// after a named theorem, Bitwise's infix `|`, non-ASCII strings and a nested module, and a
/// module may write `\\cdot` and define its own `\\oslash`, which `\\cdot` used to be read as
#[test]
fn specs_only_sany_reads_generate() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let out = std::env::temp_dir().join("tla-gpu-gen-sanyfront.rs");
    let args = Args::parse_from([
        "tla-gpu-gen",
        &format!("{dir}/SanyFront.tla"),
        &format!("{dir}/SanyFront.cfg"),
        out.to_str().unwrap(),
    ]);
    let (model, report) = compile(
        &args,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &mut BTreeSet::new(),
    )
    .expect("SanyFront generates");
    assert_eq!(model.init.len(), 1);
    assert!(
        report.types.iter().any(|t| t == "tag: enum of 2"),
        "{:?}",
        report.types
    );
    let both = compile_main(
        "cdotoslash",
        &[(
            "Main",
            "EXTENDS Naturals\nVARIABLE x\na \\oslash b == a + b\nA == x' = x \\oslash 1\nInit == x = 0\nNext == x < 2 /\\ (A \\cdot A)",
        )],
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
    );
    assert!(both.is_ok(), "{both:?}");
}

/// The generator evaluates ASSUMEs, so each case compiles only if it reads the instance as
/// TLC does; the wrong reading makes the ASSUME false
#[test]
fn nested_names_stay_apart() {
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let leaf = (
        "Leaf",
        "EXTENDS Naturals\nCONSTANTS a, b, C\nValue == a + C",
    );
    let middle = (
        "Middle",
        "CONSTANT C\nP(a, b) == INSTANCE Leaf\nOuter == P(2, 3)!Value",
    );
    let main = |want: u32| {
        format!(
            "VARIABLE x\nP(a) == INSTANCE Middle WITH C <- a\nASSUME P(1)!Outer = {want}\nInit == x = 0\nNext == UNCHANGED x"
        )
    };
    // TLC: C is the outer argument 1, so Outer is 2 + 1
    let right = compile_main("nestedparam", &[leaf, middle, ("Main", &main(3))], cfg);
    assert!(right.is_ok(), "{right:?}");
    let wrong = compile_main("nestedparam", &[leaf, middle, ("Main", &main(4))], cfg);
    assert!(wrong.is_err());
    // TLC reads ValB as 2, from B's own Inner
    let a = (
        "A",
        "---- MODULE Inner ----\nValue == 1\n====\nIA == INSTANCE Inner\nValA == IA!Value",
    );
    let b = (
        "B",
        "---- MODULE Inner ----\nValue == 2\n====\nIB == INSTANCE Inner\nValB == IB!Value",
    );
    let main = (
        "Main",
        "EXTENDS A, B\nVARIABLE x\nASSUME ValA = 1 /\\ ValB = 2\nInit == x = 0\nNext == UNCHANGED x",
    );
    let shared = compile_main("nestedname", &[a, b, main], cfg).unwrap_err();
    assert!(
        shared
            .to_string()
            .contains("two loaded modules are named Inner"),
        "{shared}"
    );
    // TLC: Inner's C is A's LOCAL C, 1, not Main's
    let a = (
        "A",
        "LOCAL C == 1\n---- MODULE Inner ----\nValue == C\n====",
    );
    let main = (
        "Main",
        "EXTENDS A\nVARIABLE x\nC == 2\nI == INSTANCE Inner\nASSUME I!Value = 1\nInit == x = 0\nNext == UNCHANGED x",
    );
    let local = compile_main("nestedlocal", &[a, main], cfg);
    let local = local.unwrap_err();
    assert!(
        local
            .to_string()
            .contains("C is defined in both A and Main"),
        "{local}"
    );
    // TLC: Nat is the nested module's {42}
    let main = (
        "Main",
        "---- MODULE Naturals ----\nNat == {42}\n====\nINSTANCE Naturals\nVARIABLE x\nASSUME 42 \\in Nat\nInit == x = 0\nNext == UNCHANGED x",
    );
    let standard = compile_main("nestednat", &[main], cfg).unwrap_err();
    assert!(
        standard
            .to_string()
            .contains("a nested module is named Naturals"),
        "{standard}"
    );
}

/// A local copy of a standard module the generator evaluates natively is refused unless
/// it is the built-in text, and a local proof module is refused when it holds anything TLC
/// evaluates or the generator would read as a standard operator; TLC loads the copy
#[test]
fn local_standard_and_proof_module_copies_are_refused_unless_skippable() {
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let nat = "EXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x";
    let tlaps = "EXTENDS TLAPS\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x";
    let refused = [
        (
            "Naturals",
            "Nat == {0}\na + b == 0",
            "EXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1",
            "Naturals.tla: local copy of standard module Naturals differs from the built-in one",
        ),
        (
            "Naturals",
            "ASSUME FALSE",
            nat,
            "local copy of standard module Naturals differs",
        ),
        (
            "Sequences",
            "Len(s) == 7",
            "EXTENDS Sequences\nVARIABLE x\nInit == x = Len(<<>>)\nNext == UNCHANGED x",
            "local copy of standard module Sequences differs",
        ),
        (
            "TLC",
            "PrintT(v) == FALSE",
            "EXTENDS TLC\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x",
            "local copy of standard module TLC differs",
        ),
        (
            "TLAPS",
            "ASSUME FALSE",
            tlaps,
            "TLAPS.tla: local proof module TLAPS contains an ASSUME, which the generator skips",
        ),
        (
            "TLAPS",
            "AXIOM FALSE",
            tlaps,
            "local proof module TLAPS contains an ASSUME",
        ),
        (
            "NaturalsInduction",
            "ASSUME FALSE",
            "EXTENDS NaturalsInduction\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x",
            "local proof module NaturalsInduction contains an ASSUME",
        ),
        (
            "TLAPS",
            "Len(s) == 999",
            tlaps,
            "local proof module TLAPS defines Len, which shadows an operator the generator evaluates itself",
        ),
        (
            "TLAPS",
            "Range(s) == {0}",
            "EXTENDS TLAPS\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nInv == Range(<<1>>) # {0}",
            "local proof module TLAPS defines Range, which shadows an operator the generator evaluates itself",
        ),
        (
            "TLAPS",
            "EXTENDS TLC\nHello == PrintT(\"hi\")",
            tlaps,
            "local proof module TLAPS EXTENDS TLC, and TLC evaluates its definitions at startup",
        ),
        (
            "TLAPS",
            "a + b == 0",
            "EXTENDS TLAPS\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1",
            "local proof module TLAPS defines operator +, which the generator only evaluates as a standard operator",
        ),
        (
            "TLAPS",
            "INSTANCE Helper",
            tlaps,
            "local proof module TLAPS contains an INSTANCE, which the generator skips",
        ),
        (
            "TLAPS",
            "H == INSTANCE Helper",
            tlaps,
            "local proof module TLAPS contains an INSTANCE",
        ),
        (
            "TLAPS",
            "EXTENDS Helper",
            tlaps,
            "local proof module TLAPS EXTENDS Helper, which the generator skips",
        ),
        (
            "TLAPS",
            "---- MODULE Inner ----\nASSUME FALSE\n====",
            tlaps,
            "local proof module TLAPS contains a nested module, which the generator skips",
        ),
        (
            "TLAPS",
            "CONSTANT C",
            tlaps,
            "local proof module TLAPS declares C, which the generator skips",
        ),
        (
            "TLAPS",
            "VARIABLE y",
            tlaps,
            "local proof module TLAPS declares y",
        ),
    ];
    for (module, body, main, message) in refused {
        let err = compile_main(
            "local-copy",
            &[(module, body), ("Helper", "ASSUME FALSE"), ("Main", main)],
            cfg,
        )
        .expect_err(message)
        .to_string();
        assert!(err.contains(message), "{module} {body:?}: {err}");
    }
    // a theorem-only proof module holds nothing TLC evaluates
    compile_main(
        "local-theorems",
        &[
            ("TLAPS", "THEOREM T == TRUE = TRUE\nOBVIOUS\nZenon == TRUE"),
            ("Main", tlaps),
        ],
        cfg,
    )
    .expect("a theorem-only local proof module compiles");
    // the built-in text on disk, as is, with CRLF line endings, trailing whitespace or
    // another comment, is the built-in module; whitespace that moves a token is refused,
    // as it may move a junction's bullets
    let naturals = warpspec_syntax::standard_source("Naturals").unwrap();
    let tlaps_text = warpspec_modules::source("TLAPS").unwrap();
    let copies = [
        ("Naturals", naturals.to_string(), nat, true),
        ("Naturals", naturals.replace('\n', "\r\n"), nat, true),
        ("Naturals", naturals.replacen('\n', " \n", 1), nat, true),
        (
            "Naturals",
            naturals.replacen('\n', "\n(* a note *)\n", 1),
            nat,
            true,
        ),
        (
            "Naturals",
            naturals.replacen("a+b       ==", "a+b        ==", 1),
            nat,
            false,
        ),
        ("TLAPS", tlaps_text.to_string(), tlaps, true),
    ];
    for (module, text, main, accepted) in copies {
        let res = in_spec_dir("copy", &[("Main", main)], cfg, &[], |args| {
            let dir = args.spec.parent().unwrap();
            std::fs::write(dir.join(format!("{module}.tla")), &text).unwrap();
            compile(
                args,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &mut BTreeSet::new(),
            )
        });
        match res {
            Ok(_) => assert!(accepted, "{module} {text:?} compiled"),
            Err(e) => assert!(
                !accepted
                    && e.to_string()
                        .contains("local copy of standard module Naturals differs"),
                "{module}: {e}"
            ),
        }
    }
}

/// Writes `files` (module name, body) and the cfg into a fresh directory and compiles Main
fn compile_main(case: &str, files: &[(&str, &str)], cfg: &str) -> color_eyre::Result<()> {
    compile_report(case, files, cfg).map(|_| ())
}

/// `compile_main`, keeping the report of what the generator inferred
fn compile_report(case: &str, files: &[(&str, &str)], cfg: &str) -> color_eyre::Result<Report> {
    compile_model(case, files, cfg).map(|(_, report)| report)
}

/// `compile_main`, keeping the model and the report
fn compile_model(
    case: &str,
    files: &[(&str, &str)],
    cfg: &str,
) -> color_eyre::Result<(crate::Model, Report)> {
    in_spec_dir(case, files, cfg, &[], |args| {
        compile(
            args,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut BTreeSet::new(),
        )
    })
}

/// The spec generated with these generator flags, every round as the binary runs them
fn generate_with(
    case: &str,
    files: &[(&str, &str)],
    cfg: &str,
    flags: &[&str],
) -> color_eyre::Result<(crate::Model, Report)> {
    in_spec_dir(case, files, cfg, flags, generate)
}

/// `f` on the arguments for the spec of `files` and `cfg` with these flags, written into a
/// fresh directory that is removed afterwards
fn in_spec_dir<T>(
    case: &str,
    files: &[(&str, &str)],
    cfg: &str,
    flags: &[&str],
    f: impl FnOnce(&Args) -> T,
) -> T {
    // tests run in parallel and may reuse a case name, so each call gets its own directory
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-{case}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, body) in files {
        let src = format!("---- MODULE {name} ----\n{body}\n====\n");
        std::fs::write(dir.join(format!("{name}.tla")), src).unwrap();
    }
    std::fs::write(dir.join("Main.cfg"), cfg).unwrap();
    let args = Args::parse_from(
        [
            "tla-gpu-gen",
            dir.join("Main.tla").to_str().unwrap(),
            dir.join("Main.cfg").to_str().unwrap(),
            dir.join("out.rs").to_str().unwrap(),
        ]
        .into_iter()
        .chain(flags.iter().copied()),
    );
    let r = f(&args);
    std::fs::remove_dir_all(&dir).unwrap();
    r
}

/// A case name, its modules (name, body), and its cfg
type CfgCase<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str);

/// TLC fingerprints a state by its VIEW: the view is hashed in `fingerprint` from words of
/// its own, so the state keeps the words it has without a VIEW, Init lists the first state
/// with each view (every state, for a model with temporal PROPERTIES, whose search keeps
/// the first with each view), and an error evaluating the view stops the run where TLC
/// stops
#[test]
fn view_fingerprints_the_view_without_state_words() {
    let main = "EXTENDS Naturals, Sequences\nVARIABLES x, tag, hist\nInit == x \\in 0..2 /\\ tag \\in {\"a\", \"b\"} /\\ hist = <<>>\nNext == x < 3 /\\ x' = x + 1 /\\ UNCHANGED tag /\\ hist' = Append(hist, x)\nW == [i \\in 0..2 |-> i * 10]\nPlain == x\nPicky == W[x]\nPair == <<x, {x, 3 - x}, [k |-> tag]>>";
    let cfg = |view: &str| format!("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n{view}");
    let (base, _) = compile_model("view-none", &[("Main", main)], &cfg("")).unwrap();
    for v in ["Plain", "Picky", "Pair"] {
        let (m, r) =
            compile_model("view", &[("Main", main)], &cfg(&format!("VIEW {v}\n"))).unwrap();
        assert_eq!(
            m.layout.words, base.layout.words,
            "{v}: the state takes no view words"
        );
        let vc = m.view.as_ref().expect("a VIEW model has view code");
        assert!(!vc.writes.is_empty(), "{v}: the view packs some bits");
        assert!(
            r.notes.iter().any(|n| n.contains("exploration order")),
            "{v}"
        );
        // six initial states, three views: with no temporal PROPERTY, Init lists the first
        // state of each view alone, and counts all six as generated
        assert_eq!((base.init.len(), base.init_generated), (6, 6));
        let kept = if v == "Pair" { 6 } else { 3 };
        assert_eq!(m.init.len(), kept, "{v}");
        assert_eq!(
            (
                m.init_views,
                m.init_generated,
                m.init_error == Some(crate::InitStop::View)
            ),
            (kept, 6, false),
            "{v}"
        );
        let src = emit::file(&m, &r);
        assert!(src.contains("let mut view = [0u64;"), "{v}");
        // W[x] fails at x = 3, which the build checks before the successor is kept
        if v == "Picky" {
            assert!(src.contains("if !view_ok(t)"), "{v}");
            assert!(vc.ok.code().contains("<= 2"), "{v}: {}", vc.ok);
        }
    }
    // TLC stops on the first initial state whose view fails, after checking those before
    let init_fail = main.replace("x \\in 0..2", "x \\in {1, 2, 3, 0}");
    let (m, _) = compile_model("view-init", &[("Main", &init_fail)], &cfg("VIEW Picky\n")).unwrap();
    assert_eq!(m.init_error, Some(crate::InitStop::View));
    // the set is enumerated in value order, so x = 0, 1 and 2 come before x = 3, the first
    // tag of each listed for its view
    assert_eq!((m.init.len(), m.init_views), (3, 3));
    // a temporal PROPERTY lists both tags of each, for TLC's second pass over Init after a
    // temporal atom's error, at the places Init generated them
    let live = format!("{init_fail}\nLive == <>(x = 2)");
    let (m, _) = compile_model(
        "view-init-live",
        &[("Main", &live)],
        &cfg("VIEW Picky\nPROPERTY Live\n"),
    )
    .unwrap();
    assert_eq!((m.init.len(), m.init_views), (6, 3));
    // and in TLC's value order, which takes strings by when TLC interned each, so a VIEW
    // every state shares keeps the first written, whatever its text
    let strings = "VARIABLE x\nInit == x \\in {\"zz_kept\", \"aa_dropped\"}\nNext == UNCHANGED x\nV == 0\nInv == x # \"aa_dropped\"";
    let cfg_strings = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let (all, _) = compile_model("view-init-strings", &[("Main", strings)], cfg_strings).unwrap();
    let (m, _) = compile_model(
        "view-init-strings",
        &[("Main", strings)],
        &format!("{cfg_strings}VIEW V\n"),
    )
    .unwrap();
    // x packs as its code in the enum, which lists the strings in TLC's order: "zz_kept"
    // is 0 and "aa_dropped" 1
    assert_eq!(all.init, [[0], [1]], "x = \"zz_kept\" comes first");
    assert_eq!(m.init_generated, 2);
    // the first listed for the one view, at its place in Init's order
    assert_eq!(m.init, [[0]], "the VIEW keeps x = \"zz_kept\"");
    assert_eq!((m.init_at.as_slice(), m.init_views), (&[0][..], 1));
    // a view shared by a later state leaves that state's place counted
    let later = strings
        .replace(
            "{\"zz_kept\", \"aa_dropped\"}",
            "{\"zz_kept\", \"aa_dropped\", \"mm_new\"}",
        )
        .replace("V == 0", "V == x = \"mm_new\"");
    let (m, _) = compile_model(
        "view-init-places",
        &[("Main", &later)],
        &format!("{cfg_strings}VIEW V\n"),
    )
    .unwrap();
    assert_eq!(
        (m.init.len(), m.init_at.as_slice(), m.init_generated),
        (2, &[0, 2][..], 3)
    );
}

/// The view TLC evaluates is the cfg's substitute for it, and one that fails, or that TLC
/// cannot fingerprint, stops the run at the first state the constraints keep
/// TLC refuses a name on both sides of a `<-`, in any order, a variable as the
/// replacement, and a replacement above constant level for a declared CONSTANT
#[test]
fn substitutions_follow_tlcs_cfg_rules() {
    let main = "EXTENDS Naturals, TLC\nCONSTANT C\nVARIABLE x\nInit == x \\in 0..2\nNext == x < 3 /\\ x' = x + 1\nPass == x\nTwo == 1 + 1\nUses == C >= 0\nA == x\nB == x\nIfTrue == IF TRUE THEN 2 ELSE x\nIfX == IF x = 0 THEN 2 ELSE 3\nEnTrue == ENABLED TRUE\nI == INSTANCE Param WITH D <- 0, Missing <- 0\nD == x + 1\nShown == PrintT(x)\nGuardShown == IF TRUE THEN PrintT(1) ELSE x\nPrinted == Print(x, 2)\nBack == C\nArg(p) == p";
    // constants only the named instance declares, one of them a root definition too
    let param = "CONSTANT D, Missing\nPD == <<D, Missing>>";
    let run = |rest: &str| {
        let cfg = format!("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n{rest}");
        compile_model("subst", &[("Main", main), ("Param", param)], &cfg).map(|_| ())
    };
    let both = "appears on the right-hand side of a <- after already appearing";
    let cases = [
        (
            "CONSTANT C = 1\nCONSTANT A <- B\nCONSTANT B <- Pass\nVIEW A\n",
            both,
        ),
        (
            "CONSTANT C = 1\nCONSTANT B <- Pass\nCONSTANT A <- B\nINVARIANT Uses\n",
            both,
        ),
        (
            "CONSTANT C = 1\nCONSTANT A <- B\nCONSTANT B <- A\nVIEW A\n",
            both,
        ),
        ("CONSTANT C = 1\nCONSTANT A <- A\n", both),
        ("CONSTANT C <- x\nINVARIANT Uses\n", "the variable x"),
        ("CONSTANT C <- Pass\nVIEW C\n", "non-constant Pass"),
        ("CONSTANT C <- Pass\nINVARIANT Uses\n", "non-constant Pass"),
        ("CONSTANT C <- IfX\nINVARIANT Uses\n", "non-constant IfX"),
        (
            "CONSTANT C = 1\nCONSTANT Missing <- Pass\nVIEW Missing\n",
            "the identifier Missing does not appear in the specification",
        ),
        (
            "CONSTANT C = 1\nCONSTANT Missing <- Pass\n",
            "the identifier Missing does not appear in the specification",
        ),
        (
            "CONSTANT C = 1\nCONSTANT x <- Two\n",
            "the identifier x does not appear in the specification",
        ),
        // TLC evaluates what Print and PrintT print
        (
            "CONSTANT C <- Shown\nINVARIANT Uses\n",
            "non-constant Shown",
        ),
        (
            "CONSTANT C <- Printed\nINVARIANT Uses\n",
            "non-constant Printed",
        ),
        // TLC computes it, printing, and computes it again at each use of C
        (
            "CONSTANT C <- GuardShown\nINVARIANT Uses\n",
            "TLC computes anew at each use",
        ),
        ("CONSTANT C <- Back\n", "Back refers back to C"),
        (
            "CONSTANT C = 1\nCONSTANT Arg <- Two\n",
            "substitutes for Arg with Two of different number of arguments",
        ),
        (
            "CONSTANT C = 1\nVIEW Arg\nCONSTANT Arg <- Pass\n",
            "substitutes for Arg with Pass of different number of arguments",
        ),
    ];
    for (rest, want) in cases {
        let err = run(rest).expect_err(rest);
        assert!(format!("{err:?}").contains(want), "{rest}: {err:?}");
    }
    // TLC evaluates the replacement, so a branch it never takes and ENABLED stand
    for ok in [
        "CONSTANT C <- Two\nINVARIANT Uses\n",
        "CONSTANT C <- IfTrue\nINVARIANT Uses\n",
        "CONSTANT C <- EnTrue\n",
        // the root's D is a definition, whatever the instance declares
        "CONSTANT C = 1\nCONSTANT D <- Two\n",
        // a replacement with a cfg value is that value
        "CONSTANT C <- Pass\nCONSTANT Pass = 0\nINVARIANT Uses\n",
    ] {
        run(ok).unwrap_or_else(|e| panic!("{ok}: {e:?}"));
    }
}

#[test]
fn view_takes_the_body_its_module_wrote() {
    let main = "EXTENDS Sub\nInit == x \\in 0..2\nNext == x < 3 /\\ x' = x + 1";
    let sub = "EXTENDS Naturals\nVARIABLE x\nViewOp == x\nRep == x \\div 2";
    let kept = |rest: &str| {
        let cfg = format!("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nVIEW ViewOp\n{rest}");
        let (m, _) = compile_model("scoped", &[("Main", main), ("Sub", sub)], &cfg).unwrap();
        m.init_views
    };
    // TLC's view stays x past a module-scoped override, and takes Rep through `<-`
    assert_eq!(kept("CONSTANT ViewOp <-[Sub] Rep\n"), 3);
    assert_eq!(kept("CONSTANT ViewOp <- Rep\n"), 2);
    // a cfg value is the view's value, which TLC rejects as a constant
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nVIEW ViewOp\nCONSTANT ViewOp <-[Sub] Rep\nCONSTANT ViewOp = 0\n";
    let Err(err) = compile_model("scoped", &[("Main", main), ("Sub", sub)], cfg) else {
        panic!("a VIEW with a cfg value is refused");
    };
    assert!(
        format!("{err:?}").contains("cannot be a constant"),
        "{err:?}"
    );
}

#[test]
fn view_errors_and_substitutions_follow_tlc() {
    let main = "EXTENDS Naturals, TLC\nVARIABLE x\nInit == x \\in 0..2\nNext == x < 3 /\\ x' = x + 1\nZero == 0\nPass == x\nNatPair == <<x, Nat>>\nMixed == {TRUE, x}\nPicky == Assert(x < 2, \"bad view\")\nDivZero == 1 \\div 0\nLow == x < 5\nNone == x > 5\nSometimes == IF x = 0 THEN {TRUE} ELSE {TRUE, 1}\nTups == IF x = 0 THEN {<<1>>} ELSE {<<1>>, <<TRUE>>}\nTupRec == IF x = 0 THEN {<<1>>} ELSE {<<1>>, [a |-> 1]}\nNatOnly == Nat\nSeven == 7\nYes == TRUE\nWord == \"w\"\nSum == 1 + 1\nFn == [i \\in 1..2 |-> i]\nEnTrue == ENABLED TRUE\nMixedConst == {TRUE, 1}\nNestConst == {<<1>>, <<TRUE>>}\nRecConst == {[a |-> 1], [a |-> TRUE]}\nTupFirst == {<<0, 1>>, <<1, TRUE>>}\nRecFirst == {[a |-> 0, b |-> 1], [a |-> 1, b |-> TRUE]}\nTupLen == {<<1>>, <<TRUE, 1>>}\nTupThree == {<<0, TRUE>>, <<1, 1>>, <<1, TRUE>>}\nRecLast == {[a |-> 1, b |-> 0], [a |-> TRUE, b |-> 1]}\nShown == IF PrintT(1 \\div x) THEN x ELSE 0";
    let cfg = |rest: &str| format!("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n{rest}");
    let run = |rest: &str| {
        compile_model("view-err", &[("Main", main)], &cfg(rest))
            .unwrap()
            .0
    };
    // (cfg, distinct views among the initial states, init error, the view fails everywhere)
    let cases = [
        ("VIEW Zero\nCONSTANT Zero <- Pass\n", 3, false, false),
        // TLC keeps a numeral or string literal a definition, so every state has one view
        ("VIEW Zero\n", 1, false, false),
        ("VIEW Word\n", 1, false, false),
        ("VIEW Pass\nCONSTANT Pass <- Zero\n", 1, false, false),
        // `n <- m` binds the view to m's definition, which TLC never replaces by its value
        ("VIEW Pass\nCONSTANT Pass <- Sum\n", 1, false, false),
        ("VIEW Pass\nCONSTANT Pass <- Yes\n", 1, false, false),
        ("VIEW Pass\nCONSTANT Pass <- Fn\n", 1, false, false),
        ("VIEW Pass\nCONSTANT Pass <- NatOnly\n", 0, true, true),
        ("VIEW Pass\nCONSTANT Pass <- DivZero\n", 0, true, true),
        // ENABLED lifts it above constant level, so TLC never evaluates it ahead
        ("VIEW EnTrue\n", 1, false, false),
        // TLC fails to normalize it ahead, so it stays a definition and fails per state
        ("VIEW MixedConst\n", 0, true, true),
        ("VIEW NestConst\n", 0, true, true),
        ("VIEW RecConst\n", 0, true, true),
        ("VIEW TupThree\n", 0, true, true),
        ("VIEW RecLast\n", 0, true, true),
        // TLC evaluates what PrintT prints, so x = 0 fails
        ("VIEW Shown\n", 0, true, false),
        ("VIEW NatPair\n", 0, true, true),
        ("VIEW Mixed\n", 0, true, true),
        // the view is TRUE wherever it holds, so x = 0 stands for x = 1, and x = 2 fails
        ("VIEW Picky\n", 1, true, false),
        ("VIEW DivZero\nCONSTRAINT Low\n", 0, true, true),
        // TLC never fingerprints a state when the constraint keeps none
        ("VIEW DivZero\nCONSTRAINT None\n", 0, false, true),
    ];
    for (rest, kept, init_error, fails) in cases {
        let m = run(rest);
        let vc = m.view.as_ref().expect("a VIEW model has view code");
        assert_eq!(
            (
                m.init_views,
                m.init_error == Some(crate::InitStop::View),
                vc.ok.is_false()
            ),
            (kept, init_error, fails),
            "{rest}"
        );
    }
    // TLC fails only on the states whose view holds both TRUE and 1, and compares tuples'
    // contents and functions' domains, which the generator refuses rather than models
    for v in ["Sometimes", "Tups", "TupRec"] {
        let Err(err) = compile_model("view-err", &[("Main", main)], &cfg(&format!("VIEW {v}\n")))
        else {
            panic!("{v}: a view that can be a set TLC cannot order is refused");
        };
        assert!(
            format!("{err:?}").contains("TLC cannot order"),
            "{v}: {err:?}"
        );
    }
    // TLC rejects a constant-level view once it evaluates, as a constant, except
    // a numeral or string literal, which it never evaluates ahead, or a substitute for the
    // view; a substitute with a cfg value is that value
    for v in [
        "NatOnly",
        "Yes",
        "Sum",
        "Seven\nCONSTANT Seven = 7",
        "Pass\nCONSTANT Pass <- Seven\nCONSTANT Seven = 7",
        // TLC stops comparing two tuples or records at their first difference
        "TupFirst",
        "RecFirst",
        "TupLen",
    ] {
        let Err(err) = compile_model("view-err", &[("Main", main)], &cfg(&format!("VIEW {v}\n")))
        else {
            panic!("{v}: a constant view is refused");
        };
        assert!(
            format!("{err:?}").contains("cannot be a constant"),
            "{v}: {err:?}"
        );
    }
    // a typed model value compares with no integer
    let typed = format!("{main}\nCONSTANT A\nTyped == {{A, x}}");
    let (m, _) = compile_model(
        "view-err",
        &[("Main", &typed)],
        &cfg("VIEW Typed\nCONSTANT A = a_1\n"),
    )
    .unwrap();
    assert_eq!(m.view.as_ref().map(|v| v.ok.code()), Some("false"));
    assert_eq!(m.init_error, Some(crate::InitStop::View));
}

/// TLC fingerprints the view of each orbit's least state in its own order: a VIEW that
/// reads a variable moved by SYMMETRY, or combines VIEW + SYMMETRY with temporal PROPERTIES,
/// is refused in compiled mode, while a pure VIEW reading only fixed variables compiles; a
/// VIEW that names no definition is refused, and liveness under a VIEW without SYMMETRY is
/// checked over the graph of views, as TLC checks it
#[test]
fn view_refusals_name_the_reason() {
    let main = "EXTENDS Naturals, TLC\nCONSTANT P\nVARIABLES x, n, p\nInit == x = 0 /\\ n = 0 /\\ p \\in P\nNext == x' = 1 - x /\\ n' = (n + 1) % 3 /\\ p' = p\nView == x\nViewMoved == p\nViewOf(a) == a\nSpec == Init /\\ [][Next]_<<x, n, p>> /\\ WF_<<x, n, p>>(Next)\nLive == []<>(x = 1)\nSym == Permutations(P)";
    let (m, report) = compile_model(
        "view-live",
        &[("Main", main)],
        "SPECIFICATION Spec\nCONSTANT P = {p1, p2}\nVIEW View\nPROPERTY Live\n",
    )
    .expect("liveness under the VIEW generates");
    assert!(m.view.is_some() && m.live.on());
    assert!(
        report
            .notes
            .iter()
            .any(|n| n.starts_with("VIEW View with temporal PROPERTIES")),
        "{:?}",
        report.notes
    );
    for d in [Dialect::Cuda, Dialect::Msl] {
        let target = crate::Target::Gpu(d);
        let blocked = crate::gpu::view_properties(&m, None, target);
        assert_eq!(blocked.len(), 1);
        assert!(blocked[0].reason.contains("PROPERTY Live"));
        assert!(blocked[0].reason.contains("VIEW View"));
        let step = format!("{main}\nStep == [][n' # 2]_<<x, n, p>>\nInitial == x = 0");
        for properties in ["Step", "Step Live", "Step Initial"] {
            let cfg = format!(
                "INIT Init\nNEXT Next\nCONSTANT P = {{p1, p2}}\nVIEW View\nPROPERTIES {properties}\n"
            );
            let (model, report) = compile_model("view-step", &[("Main", &step)], &cfg).unwrap();
            let blockers = crate::gpu::view_properties(&model, None, target);
            if properties == "Step" {
                assert!(blockers.is_empty(), "{blockers:?}");
                let low =
                    warpspec_lir::lower_model(&emit::file(&model, &report), "step", d).unwrap();
                assert_eq!(low.meta.view_actions().unwrap().action[0].0, "Step");
            } else {
                assert_eq!(blockers.len(), 1, "{blockers:?}");
                let name = properties.split_whitespace().last().unwrap();
                assert!(blockers[0].reason.contains(&format!("PROPERTY {name}")));
            }
        }
    }
    // Pure VIEW reading only fixed variables compiles soundly alongside SYMMETRY
    let (m_fixed, _) = compile_model(
        "view-sym-fixed",
        &[("Main", main)],
        "INIT Init\nNEXT Next\nCONSTANT P = {p1, p2}\nVIEW View\nSYMMETRY Sym\n",
    )
    .expect("fixed-variable VIEW with SYMMETRY generates");
    assert!(m_fixed.view.is_some() && m_fixed.canon.is_some());
    let cases = [
        (
            "INIT Init\nNEXT Next\nCONSTANT P = {p1, p2}\nVIEW ViewMoved\nSYMMETRY Sym\n",
            "VIEW ViewMoved together with SYMMETRY Sym is not supported",
        ),
        (
            "SPECIFICATION Spec\nCONSTANT P = {p1, p2}\nVIEW View\nSYMMETRY Sym\nPROPERTY Live\n",
            "VIEW View together with SYMMETRY Sym and temporal PROPERTIES is not supported",
        ),
        (
            "INIT Init\nNEXT Next\nCONSTANT P = {p1, p2}\nVIEW x\n",
            "VIEW x: the view function is not defined",
        ),
        (
            "INIT Init\nNEXT Next\nCONSTANT P = {p1, p2}\nVIEW ViewOf\n",
            "VIEW ViewOf takes arguments",
        ),
    ];
    for (i, (cfg, want)) in cases.into_iter().enumerate() {
        let err =
            compile_main(&format!("view{i}"), &[("Main", main)], cfg).expect_err("must be refused");
        assert!(format!("{err:?}").contains(want), "{err:?}");
    }
    // --skip-liveness leaves the property unchecked, so safety under the VIEW generates
    let cfg = "SPECIFICATION Spec\nCONSTANT P = {p1, p2}\nVIEW View\nPROPERTY Live\n";
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-view-skip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("Main.tla"),
        format!("---- MODULE Main ----\n{main}\n====\n"),
    )
    .unwrap();
    std::fs::write(dir.join("Main.cfg"), cfg).unwrap();
    let args = Args::parse_from([
        "tla-gpu-gen",
        dir.join("Main.tla").to_str().unwrap(),
        dir.join("Main.cfg").to_str().unwrap(),
        dir.join("out.rs").to_str().unwrap(),
        "--skip-liveness",
    ]);
    let r = compile(
        &args,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &mut BTreeSet::new(),
    );
    std::fs::remove_dir_all(&dir).unwrap();
    let (m, _) = r.expect("safety only under the VIEW generates");
    assert!(m.view.is_some() && !m.live.on());
}

/// A case name, its modules (name, body), its cfg, and what the refusal must mention
type Case<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str, &'a str);

/// Each Main here is one TLC v1.8.0 rejects or finds a false ASSUME in, where expanding the
/// instance naively, or skipping a check, would let the model pass
#[test]
fn unsound_instances_and_assumes_are_refused() {
    let m = ("M", "EXTENDS Naturals\nCONSTANT k\nGet == k");
    let cases: &[Case] = &[
        // TLC: P takes one argument
        (
            "arity",
            &[("Main", "P(k) == INSTANCE M\nASSUME P(1, 2)!Get = 1"), m],
            "",
            "The operator P requires 1 arguments",
        ),
        // TLC: assumption false; a naive expansion calls the root's F instead of Inc
        (
            "opsubst",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nF(v) == v + 1\nInc(v) == v + 2\nP(k) == INSTANCE N WITH F <- Inc\nASSUME P(1)!Get = 2",
                ),
                ("N", "CONSTANTS k, F(_)\nGet == F(k)"),
            ],
            "",
            "Assumption line 6, col 8 to line 6, col 19 of module Main is false",
        ),
        // TLC: assumption false; Parent's LOCAL Scale is not Child's
        (
            "local",
            &[
                ("Main", "P(k) == INSTANCE Child\nASSUME P(0)!Value = 2"),
                (
                    "Parent",
                    "EXTENDS Naturals\nCONSTANT k\nLOCAL Scale(v) == v + 1\nValue == Scale(k)",
                ),
                ("Child", "EXTENDS Parent, Naturals\nScale(v) == v + 2"),
            ],
            "",
            "Assumption line 3, col 8 to line 3, col 21 of module Main is false",
        ),
        // TLC: assumption false; \oplus inside N is N's
        (
            "infix",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\na \\oplus b == a + b\nP(k) == INSTANCE N\nASSUME P(1)!Get = 3",
                ),
                (
                    "N",
                    "EXTENDS Naturals\nCONSTANT k\na \\oplus b == a * b\nGet == k \\oplus 2",
                ),
            ],
            "",
            "Assumption line 5, col 8 to line 5, col 19 of module Main is false",
        ),
        // TLC: the assumption is false before any state is computed
        (
            "behavior",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE M\nASSUME FALSE\nInit == x = P(1)!Get\nNext == UNCHANGED x",
                ),
                m,
            ],
            "INIT Init\nNEXT Next\n",
            "of module Main is false",
        ),
        // TLC: Unused has no value
        (
            "unassigned",
            &[("Main", "CONSTANT Unused\nASSUME TRUE")],
            "",
            "constant Unused",
        ),
        // TLC: N's C has nothing to be substituted by
        (
            "implicit",
            &[
                ("Main", "P(k) == INSTANCE N\nASSUME TRUE"),
                ("N", "CONSTANTS k, C\nGet == C"),
            ],
            "",
            "Substitution missing for symbol C",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        assert!(format!("{err:?}").contains(want), "{case}: {err:?}");
    }
}

/// Each Main uses an operator TLC replaces with Java whose result the generator cannot
/// reproduce, from a built-in module no --lib names; a definition placeholder such as
/// `Trace == TRUE` would otherwise pass for TLC's value
#[test]
fn java_overrides_are_refused() {
    let behavior = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let cases: &[Case] = &[
        (
            "trace",
            &[(
                "Main",
                "EXTENDS Naturals, TLCExt\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\nInv == Trace # <<>>",
            )],
            behavior,
            "TLCExt!Trace is implemented by TLC in Java",
        ),
        (
            "random",
            &[(
                "Main",
                "EXTENDS Naturals, Randomization\nVARIABLE x\nInit == x \\in RandomSubset(1, {1, 2})\nNext == x' = x\nInv == TRUE",
            )],
            behavior,
            "RandomSubset needs a new value each time TLC evaluates it, for each state",
        ),
        (
            "io",
            &[(
                "Main",
                "EXTENDS Naturals, IOUtils\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == IOExec(<<\"true\">>).exitValue = 0",
            )],
            behavior,
            "IOExec needs a process TLC runs each time it evaluates the call",
        ),
        // TLC: the second call reuses the first's value, so Inv fails
        (
            "cache",
            &[(
                "Main",
                "EXTENDS Naturals, TLCExt\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == TLCCache(1, {}) # TLCCache(2, {})",
            )],
            behavior,
            "TLCExt!TLCCache is implemented by TLC in Java",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        let err = format!("{err:?}");
        assert!(err.contains(want), "{case}: {err}");
    }

    // a draw in an ASSUME is TLC's own draw, so a false one fails as TLC's does
    let err = compile_main(
            "assume",
            &[(
                "Main",
                "EXTENDS FiniteSets, Randomization\nVARIABLE x\nASSUME Cardinality(RandomSubset(1, {1, 2})) = 0\nInit == x = 0\nNext == x' = x\nInv == TRUE",
            )],
            behavior,
        )
        .expect_err("the draw has one element");
    assert!(
        format!("{err}").ends_with("of module Main is false"),
        "{err}"
    );
}

/// What TLC's Java computes for each state is refused naming the operator and where the
/// spec calls it; a file write for a state stops the run where it is reached instead, so
/// a model that never reaches it still generates
#[test]
fn java_operators_for_each_state_are_refused_or_stop_the_run() {
    let behavior = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    // the level and the registers TLC keeps as it explores run in the checker's runtime
    // (`rt.rs`), so a model that reads or writes them for each state generates
    for (case, src) in [
        (
            "level",
            "EXTENDS Naturals, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\nInv == TLCGet(\"level\") < 9",
        ),
        (
            "register",
            "EXTENDS Naturals, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x /\\ TLCSet(1, x)\nInv == TRUE",
        ),
    ] {
        let (model, _) = compile_model(case, &[("Main", src)], behavior)
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        assert!(model.rt.is_some(), "{case} runs the checker's runtime");
    }
    let cases: &[Case] = &[
        // TLC draws again for each state, so the generator draws only for a constant
        (
            "draw",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = RandomElement({0, 1})\nInv == TRUE",
            )],
            behavior,
            "RandomElement needs",
        ),
        (
            "draw-state",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nVARIABLE x\nPick == IF x = 0 THEN RandomElement({0, 1}) ELSE 1\nInit == x = 0\nNext == x' = Pick\nInv == TRUE",
            )],
            behavior,
            "each time TLC evaluates Pick",
        ),
        // TLC computes R once but evaluates it again at each use of the C it substitutes,
        // drawing again: 10 distinct states where `x' = R` gives 2
        (
            "draw-subst",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nCONSTANT C\nVARIABLE x\nR == RandomElement(1 .. 128)\nInit == x = 0\nNext == x' = C\nInv == TRUE",
            )],
            "CONSTANT C <- R\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            "each time TLC evaluates C, which the cfg substitutes by R",
        ),
        (
            "time-state",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\nInv == IF x = 0 THEN JavaTime > 0 ELSE TRUE",
            )],
            behavior,
            "JavaTime needs",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        let err = format!("{err:?}");
        assert!(
            err.contains(want) && err.contains(crate::const_eval::PER_STATE),
            "{case}: {err}"
        );
    }
    // a constant drawn once, as TLC draws it, generates, as does an export the
    // invariant reaches only if Inv fails, which stops the run there
    let report = compile_report(
            "ok",
            &[(
                "Main",
                "EXTENDS Naturals, TLC, Json\nVARIABLE x\nStart == RandomElement({0, 1})\nInit == x = Start\nNext == x' = 1 - x\nInv == x \\in {0, 1} \\/ (JsonSerialize(\"t.json\", <<x>>) /\\ TLCSet(\"exit\", TRUE))",
            )],
            behavior,
        )
        .expect("generates");
    assert!(
        report
            .notes
            .iter()
            .any(|n| n.starts_with("Json!JsonSerialize for a state stops the run")),
        "{:?}",
        report.notes
    );
    assert!(report.io.writes.is_empty(), "{:?}", report.io.writes);
}

/// Json and CSV calls in the ASSUMEs read and write files once, after the last round of
/// widening, and report it so a cached generation never stands in for them
#[test]
fn assume_file_operators_write_once_and_read_their_writes() {
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-io-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // the writes name files by their canonical path, and the temp dir may be a link
    let dir = dir.canonicalize().unwrap();
    let data = dir.join("in.json");
    std::fs::write(&data, "{\"n\": 2, \"xs\": [1, 2]}").unwrap();
    let out = dir.join("out.json");
    let csv = dir.join("out.csv");
    let spec = format!(
        "EXTENDS Naturals, Json, CSV\nVARIABLE x\nIn == JsonDeserialize({:?})\nASSUME In = [n |-> 2, xs |-> <<1, 2>>]\nASSUME JsonSerialize({:?}, <<In.n, In.xs>>) /\\ JsonDeserialize({:?}) = <<2, <<1, 2>>>>\nASSUME CSVWrite(\"%1$s#%2$s\", <<In.n, {{3}}>>, {:?})\nInit == x \\in 1 .. In.n\nNext == x' = x\nInv == TRUE",
        data.display().to_string(),
        out.display().to_string(),
        out.display().to_string(),
        csv.display().to_string()
    );
    let report = compile_report(
        "io",
        &[("Main", spec.as_str())],
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .expect("generates");
    // nothing is written until the generator applies the final round's writes
    assert!(!out.exists() && !csv.exists());
    let before = report.io.apply().unwrap();
    assert_eq!(
        before.files.get(&out),
        Some(&crate::const_eval::FileWas::Missing)
    );
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "[2,[1,2]]");
    assert_eq!(std::fs::read_to_string(&csv).unwrap().trim_end(), "2#{3}");
    assert!(
        report
            .io
            .effects
            .iter()
            .any(|e| matches!(e, warpspec_trace::gen_meta::Effect::Reads(_)))
    );
    assert!(
        report
            .io
            .effects
            .iter()
            .any(|e| matches!(e, warpspec_trace::gen_meta::Effect::Writes(_)))
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each Main follows what TLC does with the same spec (`specs/regress/JavaEffects.tla`
/// checks the passing ones against it): constant definitions first, registers read at
/// each use, an ASSUME whose Java fails is false, and what came before a false ASSUME
/// stands
#[test]
fn startup_registers_and_failed_assumptions_follow_tlc() {
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();
    let out = dir.join("export.json").display().to_string();
    let behavior = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let report = compile_report(
            "startup",
            &[(
                "Main",
                &format!(
                    "EXTENDS Naturals, TLC, Json\nVARIABLE x\nExport == JsonSerialize({out:?}, <<1>>)\nP == PrintT(\"def P\")\nR == TLCGet(1)\nS == TLCSet(1, 7)\nASSUME PrintT(\"assume 1\")\nASSUME JsonDeserialize({out:?}) = <<1>>\nASSUME TLCSet(1, 1) /\\ R = 1 /\\ TLCSet(1, 2) /\\ R = 2\nASSUME S /\\ R = 7\nASSUME TLCSet(1, 3)\nASSUME S /\\ R = 7\nInit == x = 0\nNext == x < 3 /\\ x' = x + 1 /\\ TLCSet(\"exit\", FALSE)\nInv == PrintT(x) /\\ x < 9"
                ),
            )],
            behavior,
        )
        .expect("generates");
    assert_eq!(report.io.printed, ["\"def P\"", "\"assume 1\""]);
    assert_eq!(report.io.writes.len(), 1, "{:?}", report.io.writes);
    assert!(
        !report.notes.iter().any(|n| n.contains("stops the run")),
        "{:?}",
        report.notes
    );

    // a write inside a print still stops the run where it is reached
    let report = compile_report(
            "printwrite",
            &[(
                "Main",
                "EXTENDS Naturals, TLC, Json\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 4\nInv == PrintT(x < 3 \\/ JsonSerialize(\"p.json\", <<x>>))",
            )],
            behavior,
        )
        .expect("generates");
    assert!(
        report
            .notes
            .iter()
            .any(|n| n.starts_with("Json!JsonSerialize for a state stops the run")),
        "{:?}",
        report.notes
    );

    // TLC exits 10 on each: a Java failure in an ASSUME is not an ASSUME left unchecked
    for (case, body) in [
        (
            "atoi",
            "EXTENDS Naturals, IOUtils\nVARIABLE x\nASSUME atoi(\"bad\") = 0",
        ),
        (
            "missing",
            "EXTENDS Naturals, Json\nVARIABLE x\nASSUME JsonDeserialize(\"/nonexistent/m.json\") = 1",
        ),
        (
            "sortrec",
            "EXTENDS Naturals, TLC\nVARIABLE x\nASSUME SortSeq([a |-> 1], <) = <<>>",
        ),
        (
            "csvdir",
            "EXTENDS Naturals, CSV\nVARIABLE x\nASSUME CSVWrite(\"%s\", <<1>>, \"/nonexistent/c.csv\")",
        ),
        (
            "csvconv",
            "EXTENDS Naturals, CSV\nVARIABLE x\nASSUME CSVWrite(\"%d\", <<1>>, \"c.csv\")",
        ),
        (
            "csvwidth",
            "EXTENDS Naturals, CSV\nVARIABLE x\nASSUME CSVWrite(\"%99999999999999999999s\", <<1>>, \"c.csv\")",
        ),
        (
            "csvpad",
            "EXTENDS Naturals, CSV\nVARIABLE x\nASSUME CSVWrite(\"%2000000000s\", <<1>>, \"c.csv\")",
        ),
        (
            "csvdot",
            "EXTENDS Naturals, CSV\nVARIABLE x\nASSUME CSVWrite(\"%.s\", <<1>>, \"c.csv\")",
        ),
        (
            "sortint",
            "EXTENDS Naturals, TLC\nVARIABLE x\nASSUME SortSeq(<<2, 1>>, LAMBDA a, b: 1) = <<>>",
        ),
    ] {
        let spec = format!("{body}\nInit == x = 0\nNext == x' = x\nInv == TRUE");
        let err = compile_main(case, &[("Main", &spec)], behavior)
            .err()
            .unwrap_or_else(|| panic!("{case} must fail"));
        assert!(
            format!("{err}").starts_with("ASSUME at line 4, col 8 to line 4, col "),
            "{case}: {err}"
        );
    }

    // TLC wrote the file before the false ASSUME
    let kept = dir.join("kept.json").display().to_string();
    let err = compile_main(
            "falseafter",
            &[(
                "Main",
                &format!("EXTENDS Naturals, Json\nVARIABLE x\nASSUME JsonSerialize({kept:?}, <<1>>)\nASSUME FALSE\nInit == x = 0\nNext == x' = x\nInv == TRUE"),
            )],
            behavior,
        )
        .expect_err("the second ASSUME is false");
    assert_eq!(
        format!("{err}"),
        "Assumption line 5, col 8 to line 5, col 12 of module Main is false"
    );
    let io = crate::const_eval::failed_io().expect("the writes before it");
    assert_eq!(io.writes.len(), 1);
    assert_eq!(io.writes[0].path.display().to_string(), kept);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each Main is one TLC v1.8.0 decides as the comment above it says
#[test]
fn draws_registers_and_paths_follow_tlc() {
    let behavior = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-draws-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("real/sub")).unwrap();
    let dir = dir.canonicalize().unwrap();
    let at = |name: &str| dir.join(name).display().to_string();

    // TLC draws R again at each use of C, so the two sides differ but for one draw in 128
    let err = compile_main(
            "drawtwice",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nCONSTANT C\nVARIABLE x\nR == RandomElement(1 .. 128)\nASSUME C = C\nInit == x = 0\nNext == x' = x\nInv == TRUE",
            )],
            &format!("CONSTANT C <- R\n{behavior}"),
        )
        .expect_err("the draws differ");
    assert_eq!(
        format!("{err}"),
        "Assumption line 6, col 8 to line 6, col 12 of module Main is false"
    );

    // R draws for itself, apart from Q, and each use of C evaluates R's body against Q's
    // value: TLC printed <<56, 34, 56, 56>> for <<C, R, C, Q>>
    let err = compile_main(
            "drawvia",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nCONSTANT C\nVARIABLE x\nQ == RandomElement(1 .. 128)\nR == Q\nASSUME C = C /\\ C = Q\nASSUME C = R\nInit == x = 0\nNext == x' = x\nInv == TRUE",
            )],
            &format!("CONSTANT C <- R\n{behavior}"),
        )
        .expect_err("R draws apart from Q");
    assert_eq!(
        format!("{err}"),
        "Assumption line 8, col 8 to line 8, col 12 of module Main is false"
    );

    // the same two hops away, where TLC printed <<380, 877, 380, 380>> for <<C, R, P, Q>>,
    // and C read for each state is Q's value, which TLC checks as one state
    let hops = "EXTENDS Naturals, TLC\nCONSTANT C\nVARIABLE x\nQ == RandomElement(1 .. 128)\nP == Q\nR == P\nASSUME C = C /\\ C = P /\\ C = Q";
    let cfg = format!("CONSTANT C <- R\n{behavior}");
    let err = compile_main(
        "drawhops",
        &[(
            "Main",
            &format!("{hops}\nASSUME C = R\nInit == x = 0\nNext == x' = x\nInv == TRUE"),
        )],
        &cfg,
    )
    .expect_err("R draws apart from P and Q");
    assert_eq!(
        format!("{err}"),
        "Assumption line 9, col 8 to line 9, col 12 of module Main is false"
    );
    compile_main(
        "drawstate",
        &[(
            "Main",
            &format!("{hops}\nInit == x = C\nNext == x' = C\nInv == x = Q"),
        )],
        &cfg,
    )
    .expect("C is Q's value in every state");

    // a constant read before a constant write to the same file reads what was there
    let file = at("old.json");
    std::fs::write(&file, "[1]").unwrap();
    compile_main(
            "readfirst",
            &[(
                "Main",
                &format!(
                    "EXTENDS Naturals, Json\nVARIABLE x\nOld == JsonDeserialize({file:?})\nNew == JsonSerialize({file:?}, <<2>>)\nASSUME Old = <<1>>\nInit == x = 0\nNext == x' = x\nInv == TRUE"
                ),
            )],
            behavior,
        )
        .expect("Old reads [1]");

    // TLC computes Rep, the substitution, before the module's definitions but keeps only
    // Rep's value then: Get is computed again in its own place, after Update wrote
    let file = at("substituted.json");
    std::fs::write(&file, "[1]").unwrap();
    compile_main(
            "subafter",
            &[(
                "Main",
                &format!(
                    "EXTENDS Naturals, Json\nCONSTANT C\nVARIABLE x\nUpdate == JsonSerialize({file:?}, <<2>>)\nGet == JsonDeserialize({file:?})\nRep == IF Get = <<1>> THEN 0 ELSE 1\nASSUME Get = <<2>>\nInit == x = 0\nNext == x' = x\nInv == TRUE"
                ),
            )],
            &format!("{behavior}CONSTANT C <- Rep\n"),
        )
        .expect("Get reads what Update wrote");

    // a comparator reading a register sorts by the register's value at each call
    compile_main(
            "sortreg",
            &[(
                "Main",
                "EXTENDS Naturals, TLC\nVARIABLE x\nCmp(a, b) == IF TLCGet(1) = 0 THEN a < b ELSE a > b\nASSUME TLCSet(1, 0) /\\ SortSeq(<<2, 1>>, Cmp) = <<1, 2>> /\\ TLCSet(1, 1) /\\ SortSeq(<<2, 1>>, Cmp) = <<2, 1>>\nInit == x = 0\nNext == x' = x\nInv == TRUE",
            )],
            behavior,
        )
        .expect("each sort reads its register");

    #[cfg(unix)]
    {
        // `..` after a link leaves the link's target, and after a directory a write makes it
        // leaves that directory
        std::fs::write(dir.join("real/data.json"), "[3]").unwrap();
        std::os::unix::fs::symlink(dir.join("real/sub"), dir.join("link")).unwrap();
        let report = compile_report(
                "links",
                &[(
                    "Main",
                    &format!(
                        "EXTENDS Naturals, Json, CSV\nVARIABLE x\nASSUME JsonDeserialize({linked:?}) = <<3>>\nASSUME JsonSerialize({made:?}, <<1>>) /\\ CSVWrite(\"%s\", <<1>>, {back:?})\nInit == x = 0\nNext == x' = x\nInv == TRUE",
                        linked = at("link/../data.json"),
                        made = at("new/a.json"),
                        back = at("new/../c.csv"),
                    ),
                )],
                behavior,
            )
            .expect("both resolve");
        let written: Vec<_> = report.io.writes.iter().map(|w| w.path.clone()).collect();
        assert_eq!(written, [dir.join("new/a.json"), dir.join("c.csv")]);
    }

    // a file whose bytes are not text is kept as its bytes, and still takes its write
    let bin = dir.join("bin.json");
    std::fs::write(&bin, [0xff, 0xfe]).unwrap();
    let report = compile_report(
            "binary",
            &[(
                "Main",
                &format!(
                    "EXTENDS Naturals, Json\nVARIABLE x\nASSUME JsonSerialize({:?}, <<1>>)\nInit == x = 0\nNext == x' = x\nInv == TRUE",
                    bin.display().to_string()
                ),
            )],
            behavior,
        )
        .expect("generates");
    let before = report.io.apply().expect("the write goes ahead");
    assert_eq!(
        before.files.get(&bin),
        Some(&crate::const_eval::FileWas::Bytes(vec![0xff, 0xfe]))
    );
    assert_eq!(std::fs::read_to_string(&bin).unwrap(), "[1]");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A second run over the same inputs, such as the CPU lowering of a model a GPU check hands
/// to the CPU, reads the files as the first run found them, not as it left them
#[test]
fn a_replayed_run_reads_what_the_first_run_read() {
    let dir = std::env::temp_dir().join(format!("tla-gpu-gen-replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.join("d.json");
    std::fs::write(&data, "[0]").unwrap();
    let spec = format!(
        "---- MODULE Main ----\nEXTENDS Naturals, Json\nVARIABLE x\nASSUME JsonDeserialize({d:?}) = <<0>>\nASSUME JsonSerialize({d:?}, <<1>>)\nASSUME JsonDeserialize({d:?}) = <<1>>\nInit == x = 0\nNext == x' = x\nInv == TRUE\n====\n",
        d = data.display().to_string()
    );
    std::fs::write(dir.join("Main.tla"), spec).unwrap();
    std::fs::write(
        dir.join("Main.cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .unwrap();
    let record = dir.join("io.json");
    let run = |extra: &[&str]| {
        let mut argv = vec![
            "tla-gpu-gen".to_string(),
            dir.join("Main.tla").display().to_string(),
            dir.join("Main.cfg").display().to_string(),
            dir.join("out.rs").display().to_string(),
        ];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let args = Args::parse_from(argv);
        crate::const_eval::begin_generation();
        compile(
            &args,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &mut BTreeSet::new(),
        )
        .map(|(_, r)| r)
    };
    let first = run(&[]).expect("the first run passes");
    let before = first.io.apply().unwrap();
    std::fs::write(&record, before.to_json().unwrap()).unwrap();
    assert_eq!(std::fs::read_to_string(&data).unwrap(), "[1]");
    // the file now holds the first run's write, which ASSUME 1 would read
    assert!(run(&["--no-effects"]).is_err());
    run(&["--no-effects", "--io-replay", record.to_str().unwrap()])
        .expect("the replayed run passes");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each Main is one where the generator's single namespace, or a check it skipped, would
/// read a definition other than the one TLC v1.8.0 uses, or pass a value TLC stops on
#[test]
fn hidden_definitions_and_bad_domains_are_refused() {
    let behavior = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let cases: &[Case] = &[
        // TLC: Half calls DyadicRationals' LOCAL Reduce, so Inv fails
        (
            "localreduce",
            &[(
                "Main",
                "EXTENDS Naturals, DyadicRationals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nReduce(r) == [num |-> 0, den |-> 1]\nInv == Half(One) = Zero",
            )],
            behavior,
            "Reduce is defined in both DyadicRationals and Main",
        ),
        // TLC: the instance's F is Lib's LOCAL one, so Inv fails
        (
            "identity",
            &[
                (
                    "Main",
                    "EXTENDS Naturals, Lib\nVARIABLE x\nInit == x = 0\nNext == x' = x\nF(z) == 10\nInv == Value = 10",
                ),
                (
                    "Lib",
                    "LOCAL F(z) == 7\nLOCAL I == INSTANCE Base WITH F <- F\nValue == I!FromBase(0)",
                ),
                ("Base", "CONSTANT F(_)\nFromBase(n) == F(n)"),
            ],
            behavior,
            "F <- F",
        ),
        // TLC: comparing the domain 0 with a set is an error
        (
            "domain",
            &[(
                "Main",
                "EXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([i \\in {1} |-> 1] \\in [x -> {1}])",
            )],
            behavior,
            "may not be a set",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        assert!(format!("{err:?}").contains(want), "{case}: {err:?}");
    }
}

/// A SPECIFICATION TLC rejects reading the cfg, and an action-level PROPERTY, give TLC's
/// messages; a print the liveness checker would repeat is refused, while a CONSTRAINT on
/// `TLCGet("level")` is checked with the liveness pass
#[test]
fn spec_parts_and_runtime_operators_under_liveness_follow_tlc() {
    let base = "EXTENDS Integers, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\n";
    let main = |extra: &str| format!("{base}{extra}");
    let refused = [
        (
            "falsespec",
            main("Sane == 1 > 2\nSpec == Init /\\ [][Next]_x /\\ Sane"),
            "SPECIFICATION Spec\n",
            "The spec is trivially false because Sane is false.",
        ),
        (
            "varspec",
            main("Spec == Init /\\ x"),
            "SPECIFICATION Spec\n",
            "The operator x, which is a variable, cannot be used as a spec",
        ),
        (
            "actionprop",
            main("Spec == Init /\\ [][Next]_x\nGrows == x' >= x"),
            "SPECIFICATION Spec\nPROPERTY Grows\n",
            "The formula Grows at line 7, col 10 to line 7, col 16 of module Main is an \
             action-level formula",
        ),
        (
            "printlive",
            main(
                "Step == PrintT(x) /\\ Next\nSpec == Init /\\ [][Step]_x /\\ WF_x(Step)\nP == <>(x = 1)",
            ),
            "SPECIFICATION Spec\nPROPERTY P\n",
            "PrintT with liveness PROPERTIES is not supported",
        ),
    ];
    for (case, src, cfg, want) in &refused {
        let err = compile_main(case, &[("Main", src)], cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        assert!(format!("{err:?}").contains(want), "{case}: {err:?}");
    }
    let level = main(
        "Spec == Init /\\ [][Next]_x /\\ WF_x(Next)\nBound == TLCGet(\"level\") < 4\nP == <>(x = 1)",
    );
    compile_main(
        "levellive",
        &[("Main", &level)],
        "SPECIFICATION Spec\nCONSTRAINT Bound\nPROPERTY P\n",
    )
    .expect("a CONSTRAINT on the level is checked with liveness");
}

/// Stateful parameterized instances and `X = [M]v` cfg values the generator cannot model
/// as TLC does are refused, never checked some other way
#[test]
fn stateful_instances_and_scoped_values_it_cannot_model_are_refused() {
    let behavior = "INIT Init\nNEXT Next\n";
    let c = (
        "C",
        "EXTENDS Naturals\nVARIABLE ctr\nInit == ctr = 0\nInc == ctr < 2 /\\ ctr' = ctr + 1\nFair == WF_ctr(Inc)",
    );
    let cases: &[Case] = &[
        // the parameter stands for C's variable, which C's ENABLED primes as C's own
        (
            "paramvar",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nVARIABLE x\nP(ctr) == INSTANCE C\nInit == x = 0\nNext == P(x)!Inc\nSpec == Init /\\ [][Next]_x\nLive == P(x)!Fair",
                ),
                c,
            ],
            "SPECIFICATION Spec\nPROPERTY Live\n",
            "under ENABLED of a parameterized instance is not supported",
        ),
        // a variable stands for a state function, never x'
        (
            "primedsub",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE C WITH ctr <- x'\nInit == x = 0\nNext == P(1)!Inc",
                ),
                c,
            ],
            behavior,
            "Level error in instantiating module 'C'",
        ),
        // TLC primes ctr under C's ENABLED as a variable of its own
        (
            "enabled",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nVARIABLE x\nP(k) == INSTANCE C WITH ctr <- k\nInit == x = 0\nNext == P(x)!Inc\nSpec == Init /\\ [][Next]_x\nLive == P(x)!Fair",
                ),
                c,
            ],
            "SPECIFICATION Spec\nPROPERTY Live\n",
            "under ENABLED of a parameterized instance is not supported",
        ),
        (
            "nodef",
            &[
                (
                    "Main",
                    "VARIABLE x\nI == INSTANCE N\nInit == x = I!Get\nNext == UNCHANGED x",
                ),
                ("N", "Get == 1"),
            ],
            "CONSTANT Nope = [N]v\nINIT Init\nNEXT Next\n",
            "no loaded module N defines Nope",
        ),
        (
            "args",
            &[
                (
                    "Main",
                    "VARIABLE x\nI == INSTANCE N\nInit == x = I!Get(1)\nNext == UNCHANGED x",
                ),
                ("N", "Get(a) == a"),
            ],
            "CONSTANT Get = [N]v\nINIT Init\nNEXT Next\n",
            "I!Get takes arguments",
        ),
        // TLC primes C's variables under C's ENABLED as variables of their own, where
        // substituting both by x' would make CanGo false
        (
            "enabledinv",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE D WITH c <- k, d <- k\nInit == x = 0\nNext == UNCHANGED x\nInv == P(x)!CanGo",
                ),
                (
                    "D",
                    "VARIABLES c, d\nStep == c' = 1 /\\ d' = 2\nCanGo == ENABLED Step",
                ),
            ],
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            "under ENABLED of a parameterized instance is not supported",
        ),
        // TLC: semantic error, x' is action-level
        (
            "viadef",
            &[
                (
                    "Main",
                    "VARIABLE x\nBad == x'\nP(k) == INSTANCE C WITH ctr <- Bad\nInit == x = 0\nNext == x' = 0 /\\ P(1)!Inc",
                ),
                c,
            ],
            behavior,
            "Level error in instantiating module 'C'",
        ),
        // TLC: semantic error, nothing substitutes C's v
        (
            "implicitvar",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE E WITH c <- k\nInit == x = P(1)!Read\nNext == UNCHANGED x",
                ),
                ("E", "VARIABLES c, v\nRead == c"),
            ],
            behavior,
            "Substitution missing for symbol v",
        ),
        // TLC: semantic error, the parameter redeclares Main's x
        (
            "shadow",
            &[
                (
                    "Main",
                    "VARIABLES x, y\nP(y) == INSTANCE C WITH ctr <- y\nInit == x = 0 /\\ y = 0\nNext == P(x)!Inc /\\ UNCHANGED y",
                ),
                c,
            ],
            behavior,
            "Multiply-defined symbol 'y'",
        ),
        // the value tells A's LOCAL Val apart from B's, which one namespace cannot
        (
            "local",
            &[
                (
                    "Main",
                    "EXTENDS A, B\nVARIABLE x\nInit == x = Read\nNext == UNCHANGED x",
                ),
                ("A", "LOCAL Val == 0\nRead == Val"),
                ("B", "Val == 0"),
            ],
            "CONSTANT Val = [A]1\nINIT Init\nNEXT Next\n",
            "Val is defined in both A and B",
        ),
        // TLC: semantic errors even though nothing uses P
        (
            "unusedlevel",
            &[
                (
                    "Main",
                    "VARIABLE x\nBad == x'\nP(k) == INSTANCE C WITH ctr <- Bad\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Level error in instantiating module 'C'",
        ),
        (
            "implicitlevel",
            &[
                (
                    "Main",
                    "VARIABLE x\nctr == x'\nP(k) == INSTANCE C\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Level error in instantiating module 'C'",
        ),
        (
            "unusedmissing",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE E WITH c <- k\nInit == x = 0\nNext == UNCHANGED x",
                ),
                ("E", "VARIABLES c, v\nRead == c"),
            ],
            behavior,
            "Substitution missing for symbol v",
        ),
        (
            "dupparam",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k, k) == INSTANCE C WITH ctr <- k\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Multiply-defined symbol 'k'",
        ),
        (
            "dupinst",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE C WITH ctr <- k\nP(k, q) == INSTANCE C WITH ctr <- k\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Multiply-defined symbol 'P",
        ),
        (
            "dupwith",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE C WITH ctr <- 0, ctr <- 1\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Multiple substitutions for symbol 'ctr'",
        ),
        (
            "badtarget",
            &[
                (
                    "Main",
                    "VARIABLE x\nI == INSTANCE C WITH nope <- x, ctr <- x\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Identifier 'nope' is not a legal target of a substitution",
        ),
        (
            "cdot",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE C WITH ctr <- (TRUE \\cdot TRUE)\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Level error in instantiating module 'C'",
        ),
        (
            "plainparam",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE C WITH ctr <- k\nP == INSTANCE C WITH ctr <- 0\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Multiply-defined symbol 'P",
        ),
        // TLC rejects N, though Main never uses its instance of it
        (
            "nestedmissing",
            &[
                (
                    "Main",
                    "VARIABLE x\nP(k) == INSTANCE N\nInit == x = 0\nNext == UNCHANGED x",
                ),
                ("N", "INSTANCE C"),
                c,
            ],
            behavior,
            "module N at line 2, col 1 to line 2, col 10: Substitution missing for symbol ctr",
        ),
        (
            "arity",
            &[
                (
                    "Main",
                    "VARIABLE x\nctr(k) == k\nP(k) == INSTANCE C\nInit == x = 0\nNext == UNCHANGED x",
                ),
                c,
            ],
            behavior,
            "Wrong number of arguments (0) given to operator 'ctr'",
        ),
        // B's INSTANCE sees only B's names, not those of A, which Main also extends
        (
            "sibling",
            &[
                (
                    "Main",
                    "EXTENDS A, B\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x",
                ),
                ("A", "ctr == 0"),
                ("B", "I == INSTANCE C"),
                c,
            ],
            behavior,
            "module B at line 2, col 1 to line 2, col 15: Substitution missing for symbol ctr",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg)
            .err()
            .unwrap_or_else(|| panic!("{case} must be refused"));
        assert!(format!("{err:?}").contains(want), "{case}: {err:?}");
    }
}

/// A union of record sets types its members as one variant record, while any other union
/// that mixes in an infinite set leaves the type to be inferred from Init, as before
#[test]
fn unions_type_records_as_variants_and_others_from_init() {
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let msgs = compile_report(
            "unionrecs",
            &[(
                "Main",
                "EXTENDS Naturals\nVARIABLE m\nMsg == [t : {\"a\"}] \\cup [t : {\"b\"}, q : Nat]\nInit == m = [t |-> \"a\"]\nNext == m' = IF m.t = \"a\" THEN [t |-> \"b\", q |-> 2] ELSE [t |-> \"a\"]\nTypeOK == m \\in Msg",
            )],
            cfg,
        )
        .expect("a union of record sets is a variant record");
    assert!(
        msgs.types.iter().any(|t| t.contains("one of 2 records")),
        "{:?}",
        msgs.types
    );
    let buf = compile_report(
            "unionint",
            &[(
                "Main",
                "EXTENDS Integers\nVARIABLE b\nInit == b = [i \\in 1..2 |-> \"none\"]\nNext == b' = [b EXCEPT ![1] = \"none\"]\nTypeOK == b \\in [1..2 -> {\"none\"} \\cup Int]",
            )],
            cfg,
        )
        .expect("a union with Int falls back to Init's values");
    assert!(
        buf.notes
            .iter()
            .any(|n| n.contains("b: the invariant's set has no encoding")),
        "{:?}",
        buf.notes
    );
}

/// A variant record tested against what TLC stops on is refused rather than given a value
/// TLC never computes, while an invariant that raises TLC's error in every state raises it
/// on the first, after the invariants before it
#[test]
fn variant_records_refuse_what_tlc_stops_on() {
    let main = |extra: &str, inv: &str| {
        format!(
            "EXTENDS Naturals, TLC\nCONSTANT P\nVARIABLES m, d\nTypeOK == m \\in [q : Nat] \\cup [who : P]\nInit == m = [q |-> 0] /\\ d = {{\"q\"}}\nNext == m' = [who |-> CHOOSE p \\in P : TRUE] /\\ d' = d\n{extra}\nInv == {inv}"
        )
    };
    let cfg = "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    let cases = [
            // TLC: comparing a record with an integer is an error, in every state
            (
                "varint",
                main("", "m /= 0"),
                cfg.to_string(),
                None,
            ),
            // TLC: testing a record for membership in Nat is an error
            (
                "varnat",
                main("", "m \\notin Nat"),
                cfg.to_string(),
                Some("membership of a record whose fields vary"),
            ),
            // TLC: [q |-> 0] is in [d -> Nat] while d = {"q"}
            (
                "varfuncset",
                main("", "m \\in [d -> Nat] \\/ m.who \\in P"),
                cfg.to_string(),
                Some("membership of a record whose fields vary"),
            ),
            // TLC: comparing a record with a Boolean is an error, which the arm for Booleans
            // must not take as unequal
            (
                "varbool",
                main("", "m # (d = {})"),
                cfg.to_string(),
                None,
            ),
            // TLC: comparing a record with a typed model value is an error
            (
                "vartyped",
                main("", "m # (CHOOSE p \\in P : TRUE)"),
                cfg.replace("{p1, p2}", "{a_1, a_2}"),
                None,
            ),
            // TLC types a model value by its first character whatever that is, and stops
            // sorting the cfg's {1_x, 2_x} at startup, so `[who |-> 1_x] \\in [who : P]`
            // has no order TLC searches P in that the generator could follow: TypeOK stops
            // the run where that order decides it (asserted below)
            (
                "vardigit",
                main("", "m # (CHOOSE p \\in P : TRUE)"),
                cfg.replace("{p1, p2}", "{1_x, 2_x}"),
                Some("holds a set TLC cannot sort"),
            ),
            // TLC: tests "val" \in Nat, its error, before it reaches the names x and z
            (
                "varsetorder",
                "EXTENDS Naturals\nVARIABLES m, s\nTypeOK == m \\in [a : {\"val\"}, x : Nat] \\cup [a : {\"val\"}, y : BOOLEAN]\nInit == m \\in {[a |-> \"val\", x |-> 0], [a |-> \"val\", y |-> TRUE]} /\\ s = {0}\nNext == UNCHANGED <<m, s>>\nInv == m \\notin [a : Nat, z : s]".to_string(),
                cfg.to_string(),
                None,
            ),
        ];
    for (case, body, cfg, refusal) in cases {
        let out = compile_model(case, &[("Main", &body)], &cfg);
        match refusal {
            Some(want) => {
                let err = out
                    .err()
                    .unwrap_or_else(|| panic!("{case} must be refused"));
                assert!(format!("{err:?}").contains(want), "{case}: {err:?}");
            }
            // Inv, checked after TypeOK, raises the error whatever the state
            None => {
                let (model, _) = out.unwrap_or_else(|e| panic!("{case}: {e:?}"));
                let type_ok = &model.invariants.each[0];
                assert_eq!(type_ok.name, "TypeOK", "{case}");
                assert_eq!(
                    type_ok.overflows.is_empty(),
                    case != "vardigit",
                    "{case}: {:?}",
                    type_ok.overflows
                );
                let inv = &model.invariants.each[1];
                assert_eq!(inv.name, "Inv", "{case}");
                assert_eq!(inv.errors, ["(false)"], "{case}");
            }
        }
    }
}

/// `{E \in SUBSET Y : \A e \in E : P}` becomes `SUBSET {e \in Y : P}` only when P cannot
/// read E and is a Boolean that raises nothing on each member of Y, so any other predicate
/// still has to enumerate the subsets
#[test]
fn subset_filter_reads_only_members() {
    let cfg = "INIT Init\nNEXT Next\n";
    let main = |pred: &str| {
        format!(
            "EXTENDS Naturals, TLC\nVARIABLE s\nInit == s \\in {{E \\in SUBSET (1..21) : \\A e \\in E : {pred}}}\nNext == s' = s"
        )
    };
    compile_main("subsetmembers", &[("Main", &main("e % 7 = 0"))], cfg)
        .expect("a predicate on members is SUBSET of the members that satisfy it");
    // TLC: a membership test evaluates P only on the members of the set tested, so an
    // error P raises on some other member of Y is never reached; and a predicate that
    // is not a Boolean is TLC's error, not a false one
    for (case, pred) in [
        ("subsetwhole", "e \\in E"),
        ("subsetassert", "Assert(e # 2, \"e = 2\")"),
        ("subsetint", "e"),
    ] {
        let err = compile_main(case, &[("Main", &main(pred))], cfg)
            .expect_err("only a Boolean predicate on members that raises nothing is rewritten");
        assert!(
            format!("{err:?}").contains("too large to enumerate"),
            "{case}: {err:?}"
        );
    }
    // P reads s', which Next fixes to 1 and Other to 2, so the filter is not one value
    let prime = "EXTENDS Naturals, FiniteSets\nVARIABLE s\nF == {E \\in SUBSET (1..21) : \\A e \\in E : e = s'}\nInit == s = 0\nOther == s' = 2 /\\ {2} \\in F\nNext == s' = 1 /\\ Cardinality(F) = 2 /\\ ENABLED Other\nInv == s = 0";
    let err = compile_main(
        "subsetprime",
        &[("Main", prime)],
        &format!("{cfg}INVARIANT Inv\n"),
    )
    .expect_err("a predicate that reads the state is not rewritten");
    assert!(
        format!("{err:?}").contains("too large to enumerate"),
        "subsetprime: {err:?}"
    );
    // the Assert on member 2 raises the check an earlier Assert raised, which merges
    // into it rather than adding one
    let merged = "EXTENDS Naturals, TLC, FiniteSets\nVARIABLE s\nInit == s = 0\nNext == s' = s\nInv == /\\ IF s = 1 THEN Assert(FALSE, \"earlier\") ELSE TRUE\n       /\\ Cardinality({E \\in SUBSET (1..21) : \\A e \\in E : Assert(e # 2, \"e = 2\") /\\ e = 1}) = 2";
    let err = compile_main(
        "subsetmerged",
        &[("Main", merged)],
        &format!("{cfg}INVARIANT Inv\n"),
    )
    .expect_err("a check merged into an earlier one is still raised");
    assert!(
        format!("{err:?}").contains("too large to enumerate"),
        "subsetmerged: {err:?}"
    );
}

/// TLC's constant Tail and SubSeq: an empty SubSeq range is <<>> whatever its bounds,
/// while Tail(<<>>) and a nonempty range outside 1..Len(s) fail an ASSUME that reaches
/// them and leave one whose IF never takes them checked
#[test]
fn constant_tail_and_subseq_follow_tlc() {
    let cfg = "INIT Init\nNEXT Next\n";
    let ok = r#"EXTENDS Integers, Sequences
VARIABLE x
ASSUME SubSeq(<<>>, 1, 0) = <<>> /\ SubSeq(<<1, 2>>, 2, 1) = <<>> /\ SubSeq(<<1>>, 0, -1) = <<>>
ASSUME SubSeq(<<1, 2, 3>>, 2, 3) = <<2, 3>> /\ SubSeq(<<1, 2, 3>>, 1, 3) = <<1, 2, 3>>
ASSUME Tail(<<1, 2>>) = <<2>> /\ Tail(<<1>>) = <<>>
ASSUME IF Len(<<>>) = 1 THEN Tail(<<>>) = <<>> ELSE TRUE
ASSUME IF Len(<<>>) = 1 THEN Tail([i \in 2..3 |-> i]) = <<3>> ELSE TRUE
Init == x = 0
Next == x' = x"#;
    compile_main("seqok", &[("Main", ok)], cfg).expect("TLC accepts every ASSUME");
    for (name, bad) in [
        ("tailempty", "Tail(<<>>) = <<>>"),
        ("subseqlow", "SubSeq(<<1, 2>>, 0, 1) = <<1>>"),
        ("subseqhigh", "SubSeq(<<1, 2>>, 1, 3) = <<1, 2>>"),
        ("subseqempty", "SubSeq(<<>>, 1, 1) = <<>>"),
        ("tailnonseq", "Tail([i \\in 2..3 |-> i]) = <<3>>"),
        ("subseqnonseq", "SubSeq([i \\in 2..3 |-> i], 2, 1) = <<>>"),
    ] {
        let main = format!(
            "EXTENDS Integers, Sequences\nVARIABLE x\nASSUME {bad}\nInit == x = 0\nNext == x' = x"
        );
        let err = compile_main(name, &[("Main", &main)], cfg)
            .expect_err("TLC fails evaluating the ASSUME");
        assert!(format!("{err:?}").contains("ASSUME at"), "{name}: {err:?}");
    }
}

/// One powerset is one value whichever way it is reached: listed by SUBSET, by a filter
/// or by listing its members, and held as SUBSET past 12 members of its base
#[test]
fn powersets_take_one_form() {
    let main = r#"EXTENDS Naturals, FiniteSets
ASSUME Cardinality({SUBSET {1}, {{}, {1}}}) = 1
ASSUME {E \in SUBSET (1..13) : TRUE} = SUBSET (1..13)
ASSUME Cardinality({{E \in SUBSET (1..13) : TRUE}, SUBSET (1..13)}) = 1
ASSUME (SUBSET {1}) \in SUBSET SUBSET {1, 2}
ASSUME Cardinality({{E \in SUBSET [a : 1..21] : \A e \in E : e.a = 1}, SUBSET [a : {1}]}) = 1
ASSUME (SUBSET (1..13)) \in SUBSET {E \in SUBSET (1..21) : \A e \in E : e <= 13}"#;
    let ok = compile_main("powersets", &[("Main", main)], "");
    assert!(ok.is_ok(), "{ok:?}");
    let wrong = compile_main(
        "powersetsdiffer",
        &[(
            "Main",
            "EXTENDS Naturals\nASSUME SUBSET (1..13) = SUBSET (1..14)",
        )],
        "",
    );
    assert!(
        format!("{:?}", wrong.err()).contains("of module Main is false"),
        "different powersets must differ"
    );
}

/// TLC checks invariants on the successors CONSTRAINT prunes, so one the generator cannot
/// stage over a pruned successor's values is refused rather than skipped
#[test]
fn unstageable_pruned_checks_are_refused() {
    // TLC: ENABLED Next holds on the pruned x = 2, so the model passes; the bound narrows x
    // to 0..1, so neither the staged values nor a packed state can evaluate it there
    let err = compile_main(
            "prunedenabled",
            &[(
                "Main",
                "EXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\nBound == x <= 1\nInv == ENABLED Next",
            )],
            "INIT Init\nNEXT Next\nCONSTRAINT Bound\nINVARIANT Inv\n",
        )
        .expect_err("ENABLED on a pruned successor must be refused");
    let msg = format!("{err:?}");
    assert!(
        msg.contains(
            "invariant Inv on a successor CONSTRAINT or ACTION_CONSTRAINT prunes, which TLC checks"
        ) && msg.contains("ENABLED"),
        "{msg}"
    );
}

/// A guard of Next over an Append past a CONSTRAINT cap reads the length the Append gives,
/// held apart from the cut-short value's wrapped field, so `Len(Append(s, 1)) > 12` is
/// staged as the model runs rather than folded false by the cap; the audit's
/// `a_length_past_its_field_folds_no_check` checks TLC's counts for it
#[test]
fn guard_over_a_cut_short_append_reads_its_full_length() {
    // TLC: Len(Append(s, 1)) = 13, so Next steps to x = 1, which Bound prunes
    let out = compile_main(
        "cutshortguard",
        &[(
            "Main",
            "EXTENDS Integers, Sequences\nVARIABLES s, x\nInit == s = <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>> /\\ x = 0\nNext == Len(Append(s, 1)) > 12 /\\ UNCHANGED s /\\ x' = 1\nBound == Len(s) <= 12 /\\ x <= 0\nTypeOK == s \\in Seq(Int)",
        )],
        "INIT Init\nNEXT Next\nCONSTRAINT Bound\nINVARIANT TypeOK\n",
    );
    assert!(
        out.is_ok(),
        "a guard over the full length must compile: {:?}",
        out.err()
    );
}

/// CommunityModules and TLCExt load from the generator itself when no --lib is given, and
/// a module of the same name in the spec's directory replaces the built-in one
#[test]
fn built_in_modules_load_and_the_spec_directory_wins() {
    let bundled = compile_main(
        "bundled",
        &[(
            "Main",
            "EXTENDS Naturals, FiniteSetsExt, Functions, DyadicRationals, TLCExt\nASSUME Max({1, 3}) = 3\nASSUME Half(One) = [num |-> 1, den |-> 2]\nASSUME TLCNoOp(2) = 2",
        )],
        "",
    );
    assert!(bundled.is_ok(), "{bundled:?}");
    let own = compile_main(
        "own",
        &[
            ("Main", "EXTENDS Functions\nASSUME Marker = 7"),
            ("Functions", "Marker == 7"),
        ],
        "",
    );
    assert!(own.is_ok(), "{own:?}");
    let missing = compile_main(
        "missing",
        &[("Main", "EXTENDS NoSuchModule\nASSUME TRUE")],
        "",
    );
    let err = format!("{:?}", missing.expect_err("an unknown module is refused"));
    assert!(
        err.contains("cannot find source file for module NoSuchModule"),
        "{err}"
    );
}

/// The types each InvBound fixture generates with: every invariant bound Next or Init
/// steps past is widened so the violating state is encoded, and only those bounds
fn fixture_types(name: &str) -> Vec<String> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let out = std::env::temp_dir().join(format!("tla-gpu-gen-{name}.rs"));
    let args = Args::parse_from([
        "tla-gpu-gen",
        &format!("{dir}/{name}.tla"),
        &format!("{dir}/{name}.cfg"),
        out.to_str().unwrap(),
    ]);
    generate(&args).expect(name).1.types
}

/// Up to `n` of the model's states in breadth-first order from Init, through the IR's
/// interpreter, as the search would meet them before reducing by the SYMMETRY
fn reachable_states(model: &crate::Model, report: &crate::Report, n: usize) -> Vec<Vec<u64>> {
    use warpspec_lir::interp::{Interp, Sink, Value};
    struct Kept(Vec<Vec<u64>>);
    impl Sink for Kept {
        fn generated(&mut self) {}
        fn overflow(&mut self) {}
        fn pruned(&mut self, _: u32) {}
        fn emit(&mut self, state: Value) {
            if let Value::Array(ws) = state {
                self.0.push(
                    ws.iter()
                        .map(|v| v.bits().expect("a word") as u64)
                        .collect(),
                );
            }
        }
    }
    let m = warpspec_lir::lower(&emit::file(model, report)).expect("the model lowers");
    // the callers run on a thread of GEN_STACK, where an unoptimized build's frames for a
    // large model's nested successors pass the interpreter's default budget
    let it = Interp::new(&m)
        .expect("an interpreter")
        .with_stack_budget(crate::GEN_STACK / 2);
    let mut seen = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<Vec<u64>> = model.init.iter().cloned().collect();
    let mut out = Vec::new();
    while let Some(s) = queue.pop_front() {
        if out.len() >= n {
            break;
        }
        if !seen.insert(s.clone()) {
            continue;
        }
        let mut kept = Kept(Vec::new());
        let words = s
            .iter()
            .map(|&w| Value::Int(warpspec_lir::ir::Int::U64, i128::from(w)))
            .collect();
        it.call("successors", &mut [Value::Array(words)], Some(&mut kept))
            .expect("successors");
        queue.extend(kept.0);
        out.push(s);
    }
    out
}

/// A product of 64 two-element groups has order 2^64, past `usize`; the note gives it
/// exactly, and `canon` takes the 65 images factor by factor
#[test]
fn a_symmetry_past_usize_reports_its_order() {
    std::thread::Builder::new()
            .stack_size(crate::GEN_STACK)
            .spawn(|| {
                let pairs: Vec<(String, String)> =
                    (1..=64).map(|i| (format!("a{i}"), format!("b{i}"))).collect();
                let names: Vec<&str> = pairs
                    .iter()
                    .flat_map(|(a, b)| [a.as_str(), b.as_str()])
                    .collect();
                let perms: Vec<String> = pairs
                    .iter()
                    .map(|(a, b)| format!("Permutations({{{a}, {b}}})"))
                    .collect();
                let spec = format!(
                    "---- MODULE FactorOrder ----\nEXTENDS TLC\nCONSTANTS {}\nVARIABLE f\nS == {{{}}}\nInit == f = [v \\in S |-> FALSE]\nNext == \\E v \\in S : f' = [f EXCEPT ![v] = TRUE]\nPerms == {}\n====\n",
                    names.join(", "),
                    names.join(", "),
                    perms.join(" \\cup ")
                );
                let consts: Vec<String> = names.iter().map(|n| format!("{n} = {n}")).collect();
                let cfg = format!(
                    "CONSTANTS {}\nINIT Init\nNEXT Next\nSYMMETRY Perms\n",
                    consts.join("\n")
                );
                let dir = std::env::temp_dir().join("tla-gpu-gen-factor-order");
                std::fs::create_dir_all(&dir).unwrap();
                let (tla, cfg_path, out) = (
                    dir.join("FactorOrder.tla"),
                    dir.join("FactorOrder.cfg"),
                    dir.join("model.rs"),
                );
                std::fs::write(&tla, spec).unwrap();
                std::fs::write(&cfg_path, cfg).unwrap();
                let args = Args::parse_from([
                    "tla-gpu-gen",
                    tla.to_str().unwrap(),
                    cfg_path.to_str().unwrap(),
                    out.to_str().unwrap(),
                ]);
                let (model, report) = generate(&args).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(model.sym_gens.len(), 64);
                let note = report
                    .notes
                    .iter()
                    .find(|n| n.starts_with("SYMMETRY"))
                    .expect("a note");
                assert!(
                    note.contains("18446744073709551616 images, found factor by factor over 65 images"),
                    "{note}"
                );
            })
            .unwrap()
            .join()
            .unwrap();
}

/// `canon` finds the least image factor by factor only for a product group whose factors'
/// images are independent, and then exactly the whole group's (checked against the orbits
/// enumerated in full); groups whose sets meet in a variable are walked whole
#[test]
fn symmetry_factors_only_when_exact() {
    // generating and lowering FastPaxos nests deeper than a test thread's stack
    std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(|| {
            // (spec, cfg, whether canon finds the least image factor by factor)
            let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
            let cases = [
                (
                    "specs/regress/SymFactor.tla",
                    "specs/regress/SymFactor.cfg",
                    true,
                ),
                (
                    "specs/regress/SymFactor.tla",
                    "specs/regress/SymFactor3.cfg",
                    true,
                ),
                (
                    "specs/regress/SymFactorCoupled.tla",
                    "specs/regress/SymFactorCoupled.cfg",
                    false,
                ),
                (
                    "specs/sym/SimplifiedFastPaxos/Paxos.tla",
                    "specs/sym/SimplifiedFastPaxos/Paxos.cfg",
                    false,
                ),
                (
                    "specs/sym/Paxos/MCVoting.tla",
                    "specs/sym/Paxos/MCVoting.cfg",
                    false,
                ),
                (
                    "specs/sym/GermanProtocol/MCGermanData.tla",
                    "specs/sym/GermanProtocol/MCGermanData.cfg",
                    false,
                ),
                (
                    "specs/kvs/MCKVS.tla",
                    "specs/kvs/MCKVSSafetyMedium.cfg",
                    false,
                ),
                (
                    "specs/regress/SymNested.tla",
                    "specs/regress/SymNested.cfg",
                    false,
                ),
                (
                    "specs/regress/SymShapes.tla",
                    "specs/regress/SymShapes.cfg",
                    false,
                ),
                (
                    "specs/regress/SymMapBag.tla",
                    "specs/regress/SymMapBag.cfg",
                    false,
                ),
            ];
            let out = std::env::temp_dir().join("tla-gpu-gen-sym-factors.rs");
            let mut coupled_misses = 0;
            for (spec, cfg, factors) in cases {
                let args = Args::parse_from([
                    "tla-gpu-gen",
                    &format!("{root}/{spec}"),
                    &format!("{root}/{cfg}"),
                    out.to_str().unwrap(),
                    "--skip-liveness",
                ]);
                let (model, report) = generate(&args).unwrap_or_else(|e| panic!("{cfg}: {e}"));
                assert!(!model.sym_gens.is_empty(), "{cfg}: a SYMMETRY");
                let reachable = reachable_states(&model, &report, 120);
                assert!(reachable.len() > 10, "{cfg}: {} states", reachable.len());
                let d = crate::sym::test_support::differential(
                    &model.layout,
                    &model.sym_gens,
                    &reachable,
                    2000,
                )
                .unwrap_or_else(|e| panic!("{cfg}: {e}"));
                assert_eq!(d.factored, factors, "{cfg}");
                let note = report
                    .notes
                    .iter()
                    .find(|n| n.starts_with("SYMMETRY"))
                    .expect("a note");
                assert_eq!(note.contains("factor by factor"), factors, "{cfg}: {note}");
                if cfg.contains("Coupled") || cfg.contains("Paxos.cfg") {
                    coupled_misses += d.naive_misses;
                }
            }
            // where the sets meet, the least image taken one factor at a time is not the orbit's,
            // which is why those groups are walked whole
            assert!(
                coupled_misses > 0,
                "factor-by-factor least images of coupled sets"
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A primeless fork past MULT_MAX copies of one successor packs as 0, constant or computed
/// at run time, rather than wrapping `build`'s u32 to a count it then emits that many
/// times; nested forks past i32 saturate rather than raise TLC's integer overflow, and the
/// traced successors of Metal and CUDA read the 0 as one copy and an overflow
#[test]
fn wide_branch_counts_pack_as_zero_on_every_dialect() {
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let fork = |n: u32, body: &str| {
        (0..3)
            .map(|i| {
                format!(
                    "/\\ \\E a{i} \\in 1..{n} : {}",
                    body.replace('@', &format!("a{i}"))
                )
            })
            .collect::<Vec<_>>()
            .join("\n    ")
    };
    let spec = |forks: &str| {
        format!(
            "EXTENDS Naturals\nVARIABLE x\nInit == x \\in 0..1\nNext ==\n    {forks}\n    /\\ x' = 1\nInv == x = 0"
        )
    };
    // (case, spec, what `build` packs the count as, whether the count is noted as wide);
    // `@` in a fork's body is its bound variable
    let cases = [
        // 1024^3 = 2^30, one past MULT_MAX
        (
            "const-wide",
            spec(&fork(1024, "TRUE")),
            "let k: u32 = 0u32;",
            true,
        ),
        // 1023 * 1023 * 1023 fits
        (
            "const-fits",
            spec(&fork(1023, "TRUE")),
            "let k: u32 = 1070599167u32;",
            false,
        ),
        // each count is known only at run time, up to 1024 each
        (
            "runtime",
            spec(&fork(1024, "@ > x")),
            "let k: u32 = if km3 > 1073741823u64 { 0u32 } else { km3 as u32 };",
            true,
        ),
        // 2^31 branches: past i32, still no integer overflow
        (
            "nested",
            spec("/\\ \\A i \\in 1..31 : (TRUE \\/ TRUE)"),
            "let k: u32 = 0u32;",
            true,
        ),
    ];
    for (case, main, packed, noted) in cases {
        let (m, r) = compile_model(case, &[("Main", &main)], cfg)
            .unwrap_or_else(|e| panic!("{case}: {e}\n{main}"));
        let src = emit::file(&m, &r);
        assert!(src.contains(packed), "{case}: no `{packed}`\n{src}");
        // the product `build` once packed, which wraps past u32
        assert!(
            !src.contains(") as u32) * (("),
            "{case}: a wrapping u32 product"
        );
        assert_eq!(
            r.notes.iter().any(|n| n.contains(crate::BRANCH_COUNT_NOTE)),
            noted,
            "{case}: {:?}",
            r.notes
        );
        for d in [Dialect::Msl, Dialect::Cuda] {
            let low = warpspec_lir::lower_model(&src, case, d)
                .unwrap_or_else(|e| panic!("{case} {d:?}: {}", e.reason));
            assert!(low.code.contains("bool wide"), "{case} {d:?}");
        }
    }
}
/// A union of records the variable's type does not list, stored into the sparse set it
/// extends, rekeys its operands into the variable's type: the variable's slots keep their
/// keys and no successor builds the wider union, which only the invariant that compares it
/// still builds (specs/regress/SparseStoreWide.tla)
#[test]
fn sparse_stores_rekey_union_operands() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let out = std::env::temp_dir().join("tla-gpu-gen-sparse-store-wide.rs");
    let args = Args::parse_from([
        "tla-gpu-gen",
        &format!("{dir}/SparseStoreWide.tla"),
        &format!("{dir}/SparseStoreWide.cfg"),
        out.to_str().unwrap(),
    ]);
    let (model, report) = generate(&args).expect("SparseStoreWide");
    let src = crate::emit::file(&model, &report);
    let build =
        &src[src.find("fn build(").expect("build")..src.find("pub fn fault(").expect("fault")];
    // msgs has 6 slots: Send's union holds 7 members and Fan's 7, then 8
    for wide in ["sp_build_7_7(", "sp_build_8_8("] {
        assert!(!build.contains(wide), "a successor builds {wide}");
    }
    assert!(build.contains("sp_build_6_7(") && build.contains("sp_build_6_8("));
    assert!(src.contains("= sp_build_7_7("), "Inv builds its union");
}

/// Sparse sets lower to MSL for Metal and to CUDA C++ for NVRTC: their helpers are spelled
/// out per size, and a set member's order key reverses its bits
#[test]
fn sparse_sets_lower_to_every_dialect() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    for (name, reverses) in [("SparseSet", false), ("SparseNested", true)] {
        let out = std::env::temp_dir().join(format!("tla-gpu-gen-msl-{name}.rs"));
        let args = Args::parse_from([
            "tla-gpu-gen",
            &format!("{dir}/{name}.tla"),
            &format!("{dir}/{name}.cfg"),
            out.to_str().unwrap(),
        ]);
        let (model, report) = generate(&args).expect(name);
        let src = crate::emit::file(&model, &report);
        assert!(src.contains("fn sp_build_"), "{name}: no sparse helper");
        for (d, call) in [
            (crate::Dialect::Msl, "ws_reverse_bits("),
            (crate::Dialect::Cuda, "ws_reverse_bits("),
        ] {
            let low = warpspec_lir::lower_model(&src, name, d)
                .unwrap_or_else(|e| panic!("{name} {d:?}: {}", e.reason));
            assert!(low.code.contains("sp_build_"), "{name} {d:?}");
            assert_eq!(low.code.contains(call), reverses, "{name} {d:?}");
        }
    }
    // a sparse set of strings TLC interns only as the constants make them, "zz" before
    // "aa", packs in TLC's order, which the values take as the startup makes them, so
    // ranging over it reorders nothing and lowers to both GPU dialects
    let made = tempfile::tempdir().expect("a temp dir");
    let spec = std::fs::read_to_string(format!("{dir}/SparseMemberOrder.tla"))
        .expect("SparseMemberOrder.tla")
        .replace(
            "EXTENDS Naturals, FiniteSets",
            "EXTENDS Naturals, FiniteSets, Sequences",
        )
        .replace(
            "VARIABLES phase, x, s",
            "ZZ == \"z\" \\o \"z\"\nAA == \"a\" \\o \"a\"\nVARIABLES phase, x, s",
        )
        .replace("\"zz\"", "ZZ")
        .replace("\"aa\"", "AA");
    assert!(spec.contains("{<<ZZ, 0>>, <<AA, 0>>}"), "{spec}");
    let (tla, cfg) = (
        made.path().join("SparseMemberOrder.tla"),
        made.path().join("SparseMemberOrderNoView.cfg"),
    );
    std::fs::write(&tla, spec).expect("write the spec");
    std::fs::copy(format!("{dir}/SparseMemberOrderNoView.cfg"), &cfg).expect("copy the cfg");
    let out = made
        .path()
        .join("tla-gpu-gen-msl-SparseMemberOrderNoView.rs");
    let args = Args::parse_from([
        "tla-gpu-gen",
        tla.to_str().unwrap(),
        cfg.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    let (model, report) = generate(&args).expect("SparseMemberOrderNoView");
    let src = crate::emit::file(&model, &report);
    assert!(
        !src.contains("fn sp_build_"),
        "a TLC-order key for strings in TLC's order"
    );
    for d in [crate::Dialect::Msl, crate::Dialect::Cuda] {
        warpspec_lir::lower_model(&src, "SparseMemberOrderNoView", d)
            .unwrap_or_else(|e| panic!("SparseMemberOrderNoView {d:?}: {}", e.reason));
    }
    // a sparse set whose element type holds nested sets of strings Init makes, which TLC
    // interns as its search makes them, in an order the generator does not know, cannot
    // be keyed in TLC order and is refused cleanly when enumerated in successor order
    let unkeyable_set = "\
EXTENDS Naturals, FiniteSets, Sequences
Zz(u) == \"z\" \\o \"z\"
Aa(u) == \"a\" \\o \"a\"
VARIABLES x, s
Init == x = <<{Zz(0)}, 0>> /\\ s = {<<{Zz(0)}, 0>>, <<{Aa(0)}, 0>>}
Next == x' \\in s /\\ UNCHANGED s
TypeOK == x \\in ((SUBSET {Zz(0), Aa(0)}) \\X (0..3000)) /\\ s \\subseteq ((SUBSET {Zz(0), Aa(0)}) \\X (0..3000)) /\\ Cardinality(s) <= 4
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let err = match compile_model("sparse-unkeyable-set", &[("Main", unkeyable_set)], cfg) {
        Ok(_) => panic!("sparse set of nested sets must refuse ordered enumeration"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        err.contains("sparse set") && err.contains("TLC order"),
        "{err}"
    );
}

/// A union of a sparse set with a bitset over a universe too wide to list beside its slots
/// is a bitset over that universe, so no sparse set of MAX_ITEMS slots lists the bitset's
/// members and unrolls per slot; the sparse operand stays sparse, and all new sparse forms
/// lower to MSL and CUDA C++
#[test]
fn a_wide_bitset_takes_a_sparse_sets_members_in_a_union() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
    let name = "SparseBitsetUnion";
    let out = std::env::temp_dir().join(format!("tla-gpu-gen-{name}.rs"));
    let args = Args::parse_from([
        "tla-gpu-gen",
        &format!("{dir}/{name}.tla"),
        &format!("{dir}/{name}.cfg"),
        out.to_str().unwrap(),
    ]);
    let (model, report) = generate(&args).expect(name);
    let src = crate::emit::file(&model, &report);
    assert!(
        src.contains("fn sp_build_14_14("),
        "New is a sparse set of 14 slots"
    );
    assert!(
        !src.contains("fn sp_build_260_"),
        "a union listed msgs' members"
    );
    assert!(src.len() < 8 << 20, "{} bytes", src.len());
    for d in [Dialect::Msl, Dialect::Cuda] {
        let low = warpspec_lir::lower_model(&src, name, d)
            .unwrap_or_else(|e| panic!("{name} {d:?}: {}", e.reason));
        assert!(!low.code.is_empty(), "{name} {d:?}");
    }

    // verify MSL and CUDA lowering parity across the other new sparse-set fixtures
    for fixture in [
        "SparseNatField",
        "SparseGuardedCup",
        "SparseStoreWide",
        "SparseUnionNewBitset",
    ] {
        let out = std::env::temp_dir().join(format!("tla-gpu-gen-gpu-{fixture}.rs"));
        let args = Args::parse_from([
            "tla-gpu-gen",
            &format!("{dir}/{fixture}.tla"),
            &format!("{dir}/{fixture}.cfg"),
            out.to_str().unwrap(),
        ]);
        let (model, report) = generate(&args).unwrap_or_else(|e| panic!("{fixture}: {e:#}"));
        let src = crate::emit::file(&model, &report);
        for d in [Dialect::Msl, Dialect::Cuda] {
            let low = warpspec_lir::lower_model(&src, fixture, d)
                .unwrap_or_else(|e| panic!("{fixture} {d:?}: {}", e.reason));
            assert!(!low.code.is_empty(), "{fixture} {d:?}");
        }
    }
}

#[test]
fn sparse_init_fits_open_nat_field_past_default_range() {
    use crate::ty::Lay;
    let dir = std::env::temp_dir().join(format!(
        "tla-gpu-gen-sparse-init-fit-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tla = dir.join("SparseInitFit.tla");
    let cfg = dir.join("SparseInitFit.cfg");
    let out = dir.join("out.rs");
    std::fs::write(
        &tla,
        "---- MODULE SparseInitFit ----\n\
         EXTENDS Naturals\n\
         VARIABLE s\n\
         TypeOK == s \\in SUBSET [k : {1, 2}, v : Nat]\n\
         Init == s = {[k |-> 1, v |-> 40]}\n\
         Next == s' = s\n\
         ====\n",
    )
    .unwrap();
    std::fs::write(&cfg, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n").unwrap();
    let args = Args::parse_from([
        "tla-gpu-gen",
        tla.to_str().unwrap(),
        cfg.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    let (model, report) = generate(&args).expect("SparseInitFit generates");
    let (_, lay) = model
        .layout
        .vars
        .iter()
        .find(|(n, _)| n == "s")
        .expect("var s");
    assert!(
        matches!(lay, Lay::Sparse(..)),
        "s must remain Lay::Sparse when Init starts past default Nat bound 31, got {lay:?}"
    );
    let src = crate::emit::file(&model, &report);
    for d in [Dialect::Msl, Dialect::Cuda] {
        let low = warpspec_lir::lower_model(&src, "SparseInitFit", d)
            .unwrap_or_else(|e| panic!("SparseInitFit {d:?}: {}", e.reason));
        assert!(!low.code.is_empty(), "{d:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The layout descriptor Metal prints traces with maps a sparse set's order keys back to
/// the members the generator packed, in slot order and up to the count
#[test]
fn sparse_layouts_decode_members_from_their_keys() {
    // `generate` stages on the generator's own stack in a run, which these specs' nesting needs
    std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(|| {
            use crate::stage::Gen;
            use crate::ty::Lay;
            use warpspec_trace::Layout;
            use warpspec_trace::layout::{Lay as DLay, Pos as DPos, Var};

            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/regress");
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut checked = 0;
            for name in ["SparseSet", "SparseInts", "SparseNested", "SparseMem"] {
                let out = std::env::temp_dir().join(format!("tla-gpu-gen-layout-{name}.rs"));
                let args = Args::parse_from([
                    "tla-gpu-gen",
                    &format!("{dir}/{name}.tla"),
                    &format!("{dir}/{name}.cfg"),
                    out.to_str().unwrap(),
                ]);
                let (model, _) = generate(&args).expect(name);
                let desc = crate::layout::describe(&model).expect(name);
                let json = serde_json::to_value(&desc).unwrap();
                let univs: Vec<Vec<warpspec_trace::Val>> =
                    serde_json::from_value(json["univs"].clone()).unwrap();
                let vars: Vec<Var> = serde_json::from_value(json["vars"].clone()).unwrap();
                for (var, lay) in &model.layout.vars {
                    let Lay::Sparse(t, n, ps) = lay else {
                        continue;
                    };
                    let Ty::Sparse { elem, .. } = &**t else {
                        unreachable!()
                    };
                    let w = elem.width().unwrap();
                    let Some(DLay::Sparse { ty, .. }) =
                        vars.iter().find(|v| v.name == *var).map(|v| v.lay.clone())
                    else {
                        panic!("{name}: {var} is not described as sparse")
                    };
                    // one leaf holding a member's packed bits, as the decoder of record
                    let leaf = Layout::new(
                        1,
                        vec![Var {
                            name: "x".into(),
                            lay: DLay::Leaf {
                                at: DPos {
                                    word: 0,
                                    off: 0,
                                    width: w,
                                },
                                ty,
                            },
                        }],
                        vec![],
                        univs.clone(),
                    )
                    .unwrap();
                    let member = |c: u64| leaf.decode(&[c])[0].1.clone();
                    for _ in 0..50 {
                        // codes the key keeps whole, two members of three slots used
                        let mut code = || {
                            let r = next() & (u64::MAX >> (64 - w.max(1)));
                            <Gen>::code_bits(elem, <Gen>::key_bits(elem, r).unwrap()).unwrap()
                        };
                        let (a, b) = (code(), code());
                        let mut s = vec![0u64; model.layout.words];
                        let mut put = |p: &crate::ty::Pos, v: u64| s[p.w] |= v << p.off;
                        put(n, 2);
                        put(&ps[0], <Gen>::key_bits(elem, a).unwrap());
                        put(&ps[1], <Gen>::key_bits(elem, b).unwrap());
                        if ps.len() > 2 {
                            put(&ps[2], <Gen>::key_bits(elem, a ^ b).unwrap());
                        }
                        let got = desc.decode(&s);
                        let got = &got.iter().find(|(v, _)| v == var).unwrap().1;
                        assert_eq!(
                            *got,
                            warpspec_trace::Val::Set(vec![member(a), member(b)]),
                            "{name}: {var} with codes {a:#x} and {b:#x}"
                        );
                        checked += 1;
                    }
                }
            }
            // sets of integers, records, variant records and sets each took a turn
            assert!(checked >= 6 * 50, "{checked}");
        })
        .expect("spawn the generator thread")
        .join()
        .expect("the layout checks");
}

#[test]
fn invariant_bounds_widen_to_what_next_reaches() {
    // x < 2 and x \in 0..1 with x' = x + 1 under x < 3: one step reaches 2
    assert_eq!(fixture_types("InvBoundLt"), ["x: 0..2"]);
    assert_eq!(fixture_types("InvBoundIn"), ["x: 0..2"]);
    // x' \in 0..3 reaches 3 from any state
    assert_eq!(fixture_types("InvBoundLe"), ["x: 0..3"]);
    // x \in Nat decremented reaches -1, keeping the 31 values of slack above 0; f[1] <= 1
    // incremented reaches 2, while f[2], which Next leaves alone, keeps TypeOK's 0..3
    assert_eq!(
        fixture_types("InvBoundNat"),
        ["x: -1..31", "f: [1: 0..2, 2: 0..3]"]
    );
    // an initial state past the bound widens it to that state, and Next adds nothing
    assert_eq!(fixture_types("InvBoundInit"), ["x: 0..5"]);
}

#[test]
fn bounds_next_stays_inside_are_not_widened() {
    // (x + 1) % 4 stays in TypeOK's 0..3
    assert_eq!(fixture_types("InvBoundKept"), ["x: 0..3"]);
}

#[test]
fn invariant_bounds_widen_past_a_looser_constraint() {
    // TLC checks invariants on a successor before pruning it, so x' = 3, past Inv's
    // x <= 1 and CONSTRAINT x <= 2 alike, is encoded and reported as violating Inv
    assert_eq!(fixture_types("InvBoundCon"), ["x: 0..3"]);
    // x + 1 reaches 2, inside CONSTRAINT x <= 5
    assert_eq!(fixture_types("InvBoundConViol"), ["x: 0..2"]);
}

#[test]
fn invariant_bounds_stay_under_a_runtime_constraint() {
    // x \in 0..2 stays a runtime CONSTRAINT predicate, which prunes before invariants
    // are checked, so widening Inv's x <= 1 would let it hide x = 3's violation
    assert_eq!(fixture_types("InvBoundConPred"), ["x: 0..1"]);
}

#[test]
fn a_widened_successor_grows_inferred_universes() {
    // s'[2] = 3 lies past TypeOK's 0..2, and seen' = {s'[2]} stores it in the same step,
    // so seen's universe grows from 0..2 to 0..3
    assert_eq!(
        fixture_types("InvBoundSeen"),
        ["s: Seq(0..3) cap 2[c]", "seen: subset of 4 values"]
    );
}

#[test]
fn sequence_elements_widen_only_within_their_bits() {
    let int = |lo, hi| Ty::Int {
        lo: Some(lo),
        hi: Some(hi),
        lo_e: Edge::Invariant("s[_]".into()),
        hi_e: Edge::Invariant("s[_]".into()),
    };
    let seq = |elem| Ty::Seq {
        elem: Box::new(elem),
        cap: Some(3),
        cap_c: true,
    };
    let reach = BTreeMap::from([(
        Rc::from("s[_]"),
        Reach {
            below: None,
            above: Some(Past::To(3)),
        },
    )]);
    // 0..2 and 0..3 both take 2 bits
    let mut t = seq(int(0, 2));
    t.widen(5, &reach, &mut Vec::new());
    assert_eq!(t, seq(int(0, 3)));
    // 0..1 takes 1 bit and 0..3 would take 2
    let mut t = seq(int(0, 1));
    t.widen(5, &reach, &mut Vec::new());
    assert_eq!(t, seq(int(0, 1)));
}

/// CHOOSE and set equality follow TLC's value order, which puts smaller tuples, sets,
/// records and functions first and makes a function on strings a record: each ASSUME of
/// `tlc` holds in TLC, and `lex` expects the pick lexicographic order would give
#[test]
fn choose_follows_tlc_value_order() {
    let tlc = compile_main(
        "tlcorder",
        &[(
            "Main",
            r#"EXTENDS FiniteSets, Naturals
ASSUME (CHOOSE t \in {<<0, 0>>, <<1>>} : TRUE) = <<1>>
ASSUME (CHOOSE E \in SUBSET {1, 2} : 2 \in E) = {2}
ASSUME (CHOOSE r \in {[a |-> 0, b |-> 0], [z |-> 1]} : TRUE) = [z |-> 1]
ASSUME (CHOOSE f \in {[i \in {2, 3} |-> 0], [i \in {5} |-> 0]} : TRUE) = [i \in {5} |-> 0]
ASSUME (CHOOSE f \in {<<0, 0>>, [i \in {7} |-> 0]} : TRUE) = [i \in {7} |-> 0]
ASSUME [a |-> 0] = [i \in {"a"} |-> 0]
ASSUME Cardinality({[a |-> 0], [i \in {"a"} |-> 0]}) = 1
ASSUME Cardinality({[{} -> Nat], [{1} -> {0, 1}]} \cup {{<<0>>, <<1>>, <<2>>}, [{} -> Nat]}) = 3
ASSUME (CHOOSE S \in {{<<0>>}, [{} -> Nat], [{1} -> {0, 1}]} : TRUE) = {<<>>}"#,
        )],
        "",
    );
    assert!(tlc.is_ok(), "{tlc:?}");
    let lex = compile_main(
        "lexorder",
        &[(
            "Main",
            r#"ASSUME (CHOOSE E \in SUBSET {1, 2} : 2 \in E) = {1, 2}"#,
        )],
        "",
    );
    let err = format!(
        "{:?}",
        lex.expect_err("the lexicographic pick is not TLC's")
    );
    assert!(err.contains("of module Main is false"), "{err}");
    // TLC orders these by members this order cannot see: sets of one size too large to
    // list, and one set in two forms
    for (name, body) in [
        (
            "large",
            r#"ASSUME (CHOOSE S \in {(1..512) \X (1..256), (2..257) \X (1..512)} : TRUE) # {}"#,
        ),
        (
            "forms",
            r#"ASSUME <<{0} \X {0}>> \in {<<{<<0, 0>>}>>, <<{<<1, 1>>, <<2, 2>>}>>}"#,
        ),
    ] {
        let err = format!(
            "{:?}",
            compile_main(name, &[("Main", &format!("EXTENDS Naturals\n{body}"))], "")
                .expect_err("the order is not TLC's")
        );
        assert!(err.contains("TLC orders the sets"), "{name}: {err}");
    }
}

/// Each Main defines a name that a LOCAL definition elsewhere also has; TLC v1.8.0 finds
/// every ASSUME true, which holds only if each use reads its own scope's definition
#[test]
fn local_definitions_are_renamed_within_their_scope() {
    let lib = (
        "Lib",
        "EXTENDS Naturals\nLOCAL Step(n) == n + 2\nLOCAL Cap == 6\nBump(n) == IF Step(n) > Cap THEN 0 ELSE Step(n)",
    );
    let cases: &[(&str, &[(&str, &str)])] = &[
        // Lib's LOCALs, which only Lib sees, in the module Main extends
        (
            "extends",
            &[
                (
                    "Main",
                    "EXTENDS Naturals, Lib\nStep(n) == n + 1\nCap == 3\nASSUME Bump(5) = 0 /\\ Bump(3) = 5 /\\ Step(3) = 4 /\\ Cap = 3",
                ),
                lib,
            ],
        ),
        // the same, through an unnamed INSTANCE in Main itself
        (
            "instance",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nINSTANCE Lib\nStep(n) == n + 1\nCap == 3\nASSUME Bump(5) = 0 /\\ Bump(3) = 5 /\\ Step(3) = 4 /\\ Cap = 3",
                ),
                lib,
            ],
        ),
        // a Cap that Mid's LOCAL INSTANCE brings in, which Main does not see
        (
            "localinstance",
            &[
                (
                    "Main",
                    "EXTENDS Naturals, Mid\nCap == 3\nASSUME Wrap(4) = 5 /\\ Wrap(5) = 0 /\\ Cap = 3",
                ),
                (
                    "Mid",
                    "EXTENDS Naturals\nLOCAL INSTANCE Caps\nWrap(n) == IF n + 1 > Cap THEN 0 ELSE n + 1",
                ),
                ("Caps", "Cap == 5"),
            ],
        ),
        // a WITH expression is Main's, so its Step is Main's, not Sub's LOCAL Step
        (
            "with",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nStep == 5\nINSTANCE Sub WITH c <- Step\nASSUME Val = 6 /\\ Step = 5",
                ),
                (
                    "Sub",
                    "EXTENDS Naturals\nCONSTANT c\nLOCAL Step == 1\nVal == c + Step",
                ),
            ],
        ),
        // the instance's LOCAL Pick is not the Pick Main's ASSUME reads, even when the
        // instance brings all of Main's definitions
        (
            "assume",
            &[
                (
                    "Main",
                    "EXTENDS Outer\nINSTANCE Inner\nASSUME Pick = 9 /\\ Read = 1",
                ),
                ("Outer", "Pick == 9"),
                ("Inner", "LOCAL Pick == 1\nRead == Pick"),
            ],
        ),
        // TLC: true; Lib's LOCAL ++ and -., whose applications call them by name, are
        // renamed beside Main's ++ and Integers' -.
        (
            "localinfix",
            &[
                (
                    "Main",
                    "EXTENDS Integers, Lib\na ++ b == a + b\nASSUME Val = 103 /\\ 1 ++ 2 = 3 /\\ -2 = 0 - 2",
                ),
                (
                    "Lib",
                    "EXTENDS Naturals\nLOCAL a ++ b == a + b + 10\nLOCAL -. a == 100 - a\nVal == (1 ++ 2) + -10",
                ),
            ],
        ),
        // TLC: true; Lib's LOCAL Len, beside the Len of Sequences that Main reads
        (
            "localstandard",
            &[
                (
                    "Main",
                    "EXTENDS Sequences, Lib\nASSUME Val = 5 /\\ Len(<<1, 2>>) = 2",
                ),
                ("Lib", "LOCAL Len(s) == 5\nVal == Len(<<1, 2>>)"),
            ],
        ),
        // TLC: true; Parent's LOCAL Scale and Child's Scale, both in one named instance's
        // group, each read by its own module
        (
            "group",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nI == INSTANCE Child\nASSUME I!Value = 2 /\\ I!Scale(0) = 2 /\\ I!Both = 5",
                ),
                (
                    "Parent",
                    "EXTENDS Naturals\nLOCAL Scale(v) == v + 1\nLOCAL a ** b == a + b\nValue == Scale(1)",
                ),
                (
                    "Child",
                    "EXTENDS Parent, Naturals\nScale(v) == v + 2\na ** b == a * b\nBoth == Value + (1 ** 3)",
                ),
            ],
        ),
        // TLC: true; Lib, which Mid instantiates, binds a Step of its own, which the rename
        // of Mid's LOCAL Step leaves alone, as it does every name Lib's copies read
        (
            "binder",
            &[
                (
                    "Main",
                    "EXTENDS Naturals, Mid\nStep(n) == n + 1\nASSUME Bump(1) = 3 /\\ Step(1) = 2",
                ),
                (
                    "Mid",
                    "EXTENDS Naturals\nLOCAL Step(n) == n + 2\nINSTANCE Lib\nBump(n) == Step(n)",
                ),
                ("Lib", "Any == \\E Step \\in {1} : Step = 1"),
            ],
        ),
        // TLC: true; Wrap's LOCAL + and Len reach neither the + and Len of Sequences in
        // what its instance of Lib copies, nor Main, which defines + itself
        (
            "copied",
            &[
                (
                    "Main",
                    "EXTENDS Wrap\na + b == 8\nASSUME Read = 4 /\\ 1 + 1 = 8",
                ),
                (
                    "Wrap",
                    "LOCAL a + b == 7\nLOCAL Len(s) == 9\nI == INSTANCE Lib\nRead == I!Read",
                ),
                (
                    "Lib",
                    "EXTENDS Naturals, Sequences\nRead == 1 + 2 + Len(<<1>>)",
                ),
            ],
        ),
        // the bundled Bags' LOCAL Sum, beside a Sum of Main's own, as in Huang
        (
            "bags",
            &[(
                "Main",
                "EXTENDS Naturals, Bags\nSum(a, b) == a + b\nASSUME Sum(1, 2) = 3 /\\ BagCardinality(SetToBag({1, 2, 3})) = 3",
            )],
        ),
    ];
    for (case, files) in cases {
        let r = compile_main(case, files, "");
        assert!(r.is_ok(), "{case}: {r:?}");
    }
    // with a cfg's scoped overrides, which find a renamed definition by where it was written
    let with_cfg: &[CfgCase] = &[
        // TLC: true; the substituted Cap is Main's, not Lib's LOCAL Cap
        (
            "scopedcfg",
            &[
                ("Main", "EXTENDS Naturals, Lib\nCap == 4\nASSUME Use = 4"),
                (
                    "Lib",
                    "EXTENDS Naturals\nLOCAL Cap == 6\nLimit == 3\nUse == Limit + 0 * Cap",
                ),
            ],
            "CONSTANT Limit <- [Lib] Cap\n",
        ),
        // TLC: true; the value is Lib's LOCAL Pick's, beside Main's own Pick and Other's
        (
            "scopedvalue",
            &[
                (
                    "Main",
                    "EXTENDS Other\nINSTANCE Lib\nPick == 9\nASSUME Read = 2 /\\ Pick = 9 /\\ OtherPick = 3",
                ),
                ("Lib", "LOCAL Pick == 1\nRead == Pick"),
                ("Other", "LOCAL Pick == 3\nOtherPick == Pick"),
            ],
            "CONSTANT Pick = [Lib]2\n",
        ),
        // TLC: true; the value is B's LOCAL Pick's alone, though A's has the same name
        (
            "scopedtwo",
            &[
                (
                    "Main",
                    "EXTENDS Global\nINSTANCE A\nINSTANCE B\nASSUME ReadA = 1 /\\ ReadB = 3 /\\ Other = 9",
                ),
                ("Global", "Pick == 9\nOther == 7"),
                ("A", "LOCAL Pick == 1\nReadA == Pick"),
                ("B", "LOCAL Pick == 2\nReadB == Pick"),
            ],
            "CONSTANT Pick = [B]3\nCONSTANT Other <- [Global] Pick\n",
        ),
    ];
    for (case, files, cfg) in with_cfg {
        let r = compile_main(case, files, cfg);
        assert!(r.is_ok(), "{case}: {r:?}");
    }
}

/// Clashes the generator cannot rename apart, which it refuses rather than read as one
#[test]
fn local_clashes_that_cannot_be_renamed_are_refused() {
    let cases: &[Case] = &[
        // TLC: Step is defined twice in Main, through the INSTANCE and by Main
        (
            "twice",
            &[
                (
                    "Main",
                    "EXTENDS Naturals\nINSTANCE Lib\nStep(n) == n + 1\nASSUME Step(1) = 2",
                ),
                ("Lib", "EXTENDS Naturals\nStep(n) == n + 2"),
            ],
            "",
            "Operator Step already defined or declared",
        ),
        // TLC: true; Mid's constant Pick, which the WITH substitutes, is no LOCAL of Inner's,
        // but the expansion would put 5 in Inner's uses of its LOCAL Pick
        (
            "withconstant",
            &[
                ("Main", "INSTANCE Mid WITH Pick <- 5\nASSUME Read = 1"),
                ("Mid", "CONSTANT Pick\nINSTANCE Inner\nMidRead == Pick"),
                ("Inner", "LOCAL Pick == 1\nRead == Pick"),
            ],
            "",
            "Pick is declared by Mid and defined by a module it instantiates",
        ),
        // TLC: true; A's and B's LOCAL Picks are alike, so stay one definition, which a
        // value for B's alone cannot single out
        (
            "scopedalike",
            &[
                (
                    "Main",
                    "INSTANCE A\nINSTANCE B\nASSUME ReadA = 1 /\\ ReadB = 3",
                ),
                ("A", "LOCAL Pick == 1\nReadA == Pick"),
                ("B", "LOCAL Pick == 1\nReadB == Pick"),
            ],
            "CONSTANT Pick = [B]3\n",
            "a module holds B's Pick and another of that name",
        ),
    ];
    for (case, files, cfg, want) in cases {
        let err = compile_main(case, files, cfg).expect_err(case);
        let err = format!("{err:?}");
        assert!(err.contains(want), "{case}: {err}");
    }
}

/// An invariant's Len bound leaves room for one 10-bit element more: a bound of 11 fits
/// two words, one of 12 three, and one of 100 sixteen, the most a sequence spans. A
/// bound of 101 is its own cap, as room past it would need 1027 bits, and a bound of
/// 102 needs 1027 bits itself
#[test]
fn sequences_span_up_to_sixteen_words() {
    let main = |k: u32| {
        format!(
            "EXTENDS Naturals, Sequences\nVARIABLE s\nTypeOK == s \\in Seq(0..1023) /\\ Len(s) <= {k}\nInit == s = <<>>\nNext == Len(s) < {k} /\\ s' = Append(s, 1023)"
        )
    };
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    for (k, words) in [(11, 2), (12, 3), (100, 16), (101, 16)] {
        let (m, _) = compile_model(&format!("wide{k}"), &[("Main", &main(k))], cfg)
            .unwrap_or_else(|e| panic!("bound {k}: {e:?}"));
        assert_eq!(m.layout.words, words, "bound {k}");
    }
    // an Append a guard keeps within the cap is stored as is, so it keeps its one-word
    // carrier rather than a u128 temporary, which MSL lacks
    let (m, r) = compile_model("guarded5", &[("Main", &main(5))], cfg).expect("generates");
    assert_eq!(m.layout.words, 1);
    assert!(!crate::emit::file(&m, &r).contains("u128"));
    let err = compile_main("wide102", &[("Main", &main(102))], cfg)
        .expect_err("a 1027-bit sequence is refused");
    assert!(
        format!("{err:?}").contains("a sequence of 1027 bits does not fit 16 words"),
        "{err:?}"
    );
    // a function whose domain is not 1..n is no sequence, though its values would fit one
    let off = compile_main(
            "offdomain",
            &[(
                "Main",
                "EXTENDS Naturals, Sequences\nVARIABLE s\nTypeOK == s \\in Seq(0..1023) /\\ Len(s) <= 12\nInit == s = [i \\in 2..13 |-> 1023]\nNext == UNCHANGED s",
            )],
            "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
        )
        .expect_err("a function on 2..13 is refused");
    assert!(format!("{off:?}").contains("does not fit Seq"), "{off:?}");
    // an unbounded sequence that is another's element stays in one word, as it must
    let nested = compile_report(
            "nested",
            &[(
                "Main",
                "EXTENDS Naturals, Sequences\nVARIABLE s\nTypeOK == s \\in Seq(Seq(0..1023)) /\\ Len(s) <= 1\nInit == s = <<>>\nNext == s' = IF Len(s) = 0 THEN << <<1023>> >> ELSE <<>>",
            )],
            cfg,
        )
        .expect("a nested sequence generates");
    assert!(
        nested
            .notes
            .iter()
            .any(|n| n.contains("s[_]: no length bound; encoded up to length 6")),
        "{:?}",
        nested.notes
    );
}
/// The I/O record is an output, so it may not name the spec it records the run of
#[test]
fn refuses_an_io_record_over_the_spec() {
    let dir = std::env::temp_dir().join(format!("ws-record-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let spec = dir.join("Spec.tla");
    std::fs::write(&spec, "").unwrap();
    let path = |name: &str| dir.join(name).display().to_string();
    let args = |record: &str| {
        Args::parse_from([
            "tla-gpu-gen".to_string(),
            path("Spec.tla"),
            path("Spec.cfg"),
            path("m.rs"),
            "--io-record".into(),
            record.to_string(),
        ])
    };
    let err = refuse_shared_outputs(&args(&path("Spec.tla"))).unwrap_err();
    assert!(
        err.to_string().starts_with("--io-record ")
            && err.to_string().contains("is the same file as SPEC"),
        "{err}"
    );
    refuse_shared_outputs(&args(&path("io.json"))).expect("a path of its own passes");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--meta-out` and other outputs cannot overwrite an imported module the spec EXTENDS
#[test]
fn refuses_meta_out_over_imported_module() {
    let dir = std::env::temp_dir().join(format!("ws-meta-mod-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let spec = dir.join("MetaCollision.tla");
    let cfg = dir.join("MetaCollision.cfg");
    let lib = dir.join("ReviewLibrary.tla");
    let original = "---- MODULE ReviewLibrary ----\nStartValue == TRUE\n====\n";
    std::fs::write(
            &spec,
            "---- MODULE MetaCollision ----\nEXTENDS ReviewLibrary\nVARIABLE x\nInit == x = StartValue\nNext == UNCHANGED x\n====\n",
        )
        .unwrap();
    std::fs::write(&cfg, "INIT Init\nNEXT Next\n").unwrap();
    std::fs::write(&lib, original).unwrap();
    let path = |p: &std::path::Path| p.display().to_string();
    let args = Args::parse_from([
        "tla-gpu-gen".to_string(),
        path(&spec),
        path(&cfg),
        path(&dir.join("out.rs")),
        "--meta-out".into(),
        path(&lib),
    ]);
    let err = refuse_shared_meta(&args, &lib).unwrap_err();
    assert!(
        err.to_string().contains("imported module"),
        "expected imported module refusal, got: {err}"
    );
    assert_eq!(std::fs::read_to_string(&lib).unwrap(), original);
    let _ = std::fs::remove_dir_all(&dir);
}

/// TLC evaluates each constant part of a temporal PROPERTY once as it sets up the liveness
/// checks (`Liveness.astToLive`), so a false constant Assert there is the run's error
/// (TLC exits 255 for each refused one), walking only the branch a constant IF guard
/// picks and each instance of a bounded quantifier; a true one, or one that reads a
/// variable, waits for the search
#[test]
fn liveness_setup_evaluates_the_constant_parts_tlc_does() {
    let cases = [
        (r#"<>[](x # 1 \/ Assert(FALSE, "a"))"#, true),
        (r#"<>[](x # 1 \/ Assert(TRUE, "a"))"#, false),
        (r#"<>[](x # 1 \/ Assert(x = 0, "a"))"#, false),
        (r#"IF TRUE THEN <>(x = 0) ELSE <>Assert(FALSE, "b")"#, false),
        (r#"IF FALSE THEN <>(x = 0) ELSE <>Assert(FALSE, "b")"#, true),
        (r#"\A i \in {1} : <>(x = 0 \/ Assert(FALSE, "q"))"#, true),
    ];
    for (goal, raises) in cases {
        let body = format!(
            "EXTENDS Integers, TLC\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nGoal == {goal}"
        );
        let got = generate_with(
            "livesetup",
            &[("Main", &body)],
            "INIT Init\nNEXT Next\nPROPERTY Goal\n",
            &[],
        );
        match (got, raises) {
            (Err(e), true) => assert!(
                matches!(e.downcast_ref::<super::Rejected>(), Some(super::Rejected::Temporal { property, .. }) if property == "Goal"),
                "{goal}: {e:?}"
            ),
            (Ok(_), false) => {}
            (got, _) => panic!("{goal}: {:?}", got.map(|_| ())),
        }
    }
}

/// TLC unfolds a PROPERTY's call before it sorts its conjuncts by level, so `Drop(x = 1,
/// x' = 0)` with `Drop(a, b) == a` is the state predicate `x = 1`, checked on the initial
/// states as `Drop`
#[test]
fn a_property_call_is_named_by_the_operator_called() {
    let body = "EXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nDrop(a, b) == a\nProperty == Drop(x = 1, x' = 0)";
    let (model, _) = generate_with(
        "dropname",
        &[("Main", body)],
        "INIT Init\nNEXT Next\nPROPERTY Property\n",
        &[],
    )
    .unwrap();
    let names: Vec<&str> = model.live.inits.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["Drop"]);
    assert!(model.live.checks.is_empty());
}

/// A liveness step keeps its checks in TLC's order, and each reuse of a definition replays the
/// checks its staging logged. A check logged again with nothing of another kind between merges
/// into its entry, so a chain of definitions, each reusing the last under both arms of an IF,
/// stages a step that grows with the chain rather than with its 3^n paths, which once ran the
/// generator out of memory past a dozen levels
#[test]
fn a_liveness_step_over_reused_definitions_grows_with_their_number() {
    let staged = |depth: usize| {
        let mut body = String::from(
            "EXTENDS Naturals\nVARIABLES f, k\nInit == f = [i \\in 1..2 |-> 0] /\\ k = 1\nA0 == f[k]\n",
        );
        for i in 1..=depth {
            let p = i - 1;
            body += &format!(
                "A{i} == IF f[1] = {} THEN A{p} + A{p} ELSE A{p} + 1\n",
                i % 2
            );
        }
        body += &format!(
            "Next == \\/ k' = 1 /\\ f' = [f EXCEPT ![1] = A{depth} % 2]\n        \\/ k' = 2 /\\ f' = [f EXCEPT ![2] = A{depth} % 2]\nSpec == Init /\\ [][Next]_<<f, k>>\nStep == k' \\in 1..2 /\\ A{depth} >= 0\nProp == [][Step]_<<f, k>>\n"
        );
        let (model, _) = generate_with(
            "reusedstep",
            &[("Main", &body)],
            "SPECIFICATION Spec\nPROPERTY Prop\n",
            &[],
        )
        .unwrap();
        model
            .live
            .step
            .iter()
            .map(|(stmts, _, oks)| stmts.len() + oks.len())
            .sum::<usize>()
    };
    let (small, large) = (staged(6), staged(10));
    assert!(small > 0 && large < 2 * small, "{small} -> {large}");
}

/// An integer Next steps below its Init values gets the `2^N - 1` values of room an
/// explicit `--int-bits N` promises past those values on each side, above the greatest too
#[test]
fn int_bits_room_is_past_each_side_of_init() {
    let body = "EXTENDS Integers\nVARIABLE x\nInit == x \\in {0, 1}\nNext == \\/ x = 0 /\\ x' = -1\n        \\/ x = 1 /\\ x' = 4\n        \\/ x \\in {-1, 4} /\\ UNCHANGED x";
    let (_, report) = generate_with(
        "introom",
        &[("Main", body)],
        "INIT Init\nNEXT Next\n",
        &["--int-bits", "2"],
    )
    .unwrap();
    assert!(
        report.types.iter().any(|t| t == "x: -3..4"),
        "{:?}",
        report.types
    );
}

/// A recursive operator that never bottoms out is refused at the call depth limit, also in
/// the conjuncts an invariant splits into, rather than overflowing the stack
#[test]
fn unbounded_recursion_is_refused() {
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let cases = [
        // an invariant's conjuncts through a call
        "RECURSIVE R(_)\nR(n) == R(n + 1)\nInit == x = 0\nNext == UNCHANGED x\nInv == R(0)",
        // an invariant's conjuncts through a definition without parameters
        "RECURSIVE R\nR == R\nInit == x = 0\nNext == UNCHANGED x\nInv == R",
        // the actions Next splits into
        "RECURSIVE R(_)\nR(n) == x' = x /\\ R(n)\nInit == x = 0\nNext == R(0)\nInv == TRUE",
        // a definition without parameters inside an expression
        "RECURSIVE R\nR == IF x = 0 THEN R ELSE TRUE\nInit == x = 0\nNext == UNCHANGED x\nInv == R",
    ];
    for body in cases {
        let err = std::thread::Builder::new()
            .stack_size(crate::GEN_STACK)
            .spawn(move || {
                compile_main(
                    "reclimit",
                    &[("Main", &format!("EXTENDS Integers\nVARIABLE x\n{body}"))],
                    cfg,
                )
                .expect_err("R never bottoms out")
                .to_string()
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(err.contains("R: calls nest past 4096"), "{body}: {err}");
    }
}

/// A tail call guarded by an Assert lowers to a loop, as one guarded by another error does,
/// rather than unrolling past every depth the runtime value allows
#[test]
fn runtime_recursion_with_an_assert_lowers_to_a_loop() {
    let body = "EXTENDS Naturals, TLC\nNodes == 1..2\nRECURSIVE Root(_, _)\nRoot(p, n) == IF Assert(p[n] # n + 1, \"root check\") /\\ p[n] = n THEN n ELSE Root(p, p[n])\nVARIABLE parent\nInit == parent = [n \\in Nodes |-> n]\nNext == \\E a, b \\in Nodes : parent[a] = a /\\ Root(parent, b) # a /\\ parent' = [parent EXCEPT ![a] = b]\nInv == \\A n \\in Nodes : parent[Root(parent, n)] = Root(parent, n)";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let (next, inv) = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            let (m, _) = compile_model("recassert", &[("Main", body)], cfg).expect("generates");
            let next: Vec<String> = m
                .slots
                .iter()
                .flat_map(|s| s.cx.stmts.iter().map(ToString::to_string))
                .collect();
            (
                next.join(" "),
                crate::stage::Stmt::join_rendered(&m.invariants.stmts),
            )
        })
        .unwrap()
        .join()
        .unwrap();
    for (what, code) in [("Next", &next), ("Inv", &inv)] {
        assert!(code.contains(" loop { "), "{what} unrolls Root: {code}");
    }
}

/// Recursion over a runtime value that neither lowers to a loop nor splits into few enough
/// cases is refused with the line that defines the operator
#[test]
fn runtime_recursion_refusal_names_the_definition() {
    let body = "EXTENDS Integers\nVARIABLE x\nRECURSIVE Sum(_)\nSum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)\nInit == x = 0\nNext == x' = IF x >= 993 THEN x - 993 ELSE x + 7\nTypeOK == x \\in 0..999\nInv == Sum(x) >= 0";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    let err = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            in_spec_dir("recrefuse", &[("Main", body)], cfg, &[], crate::run)
                .expect_err("Sum recurses on a runtime value with 1000 cases")
                .to_string()
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(err.contains("Sum: calls nest past 4096"), "{err}");
    // the module header line comes first, so `Sum` is defined on line 5
    assert!(err.contains("Main.tla:5:1)"), "{err}");
}

/// Outputs that reach an input or each other through `..` are refused before anything is
/// written, and distinct ones pass
#[test]
fn refuses_outputs_that_name_one_file() {
    let dir = std::env::temp_dir().join(format!("ws-outputs-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let spec = dir.join("Spec.tla");
    std::fs::write(&spec, "").unwrap();
    let cfg = dir.join("Spec.cfg");
    let inputs = [("SPEC", spec.as_path()), ("CFG", cfg.as_path())];
    let via_sub = |name: &str| dir.join("sub").join("..").join(name);

    let over_spec = via_sub("Spec.tla");
    let err = distinct_outputs(&inputs, &[("--gpu-eligibility", &over_spec)]).unwrap_err();
    assert!(
        err.to_string().contains("is the same file as SPEC"),
        "{err}"
    );

    // neither file exists yet, so only their directories resolve
    let (json, elig) = (dir.join("m.json"), via_sub("m.json"));
    let err = distinct_outputs(
        &inputs,
        &[
            ("--emit-msl's metadata", &json),
            ("--gpu-eligibility", &elig),
        ],
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("--gpu-eligibility")
            && err.to_string().contains("--emit-msl's metadata"),
        "{err}"
    );

    let (out, gpu) = (dir.join("m.rs"), via_sub("gpu.json"));
    distinct_outputs(&inputs, &[("OUT", &out), ("--gpu-eligibility", &gpu)]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A runtime `SUBSET` family loop whose continuation forks into multiple disjuncts folds
/// into one family slot with an inner arm odometer level instead of unrolling `2^N`
/// subsets, while an arm with runtime effects still declines folding
#[test]
fn family_loop_with_forking_continuation_folds_into_arm_odometer() {
    let body = "\
EXTENDS Naturals, FiniteSets
VARIABLES s, pc, rcvd
Init == s = 1..10 /\\ pc = \"V0\" /\\ rcvd = {}
Step == /\\ \\E m \\in SUBSET s : rcvd' = rcvd \\cup m
        /\\ \\/ (pc = \"V0\" /\\ Cardinality(rcvd') >= 4 /\\ pc' = \"SE\")
           \\/ (pc = \"V0\" /\\ Cardinality(rcvd') >= 7 /\\ pc' = \"AC\")
           \\/ (pc = \"SE\" /\\ Cardinality(rcvd') >= 7 /\\ pc' = \"AC\")
           \\/ (pc = \"AC\" /\\ pc' = \"AC\")
Next == (Step /\\ UNCHANGED s) \\/ UNCHANGED <<s, pc, rcvd>>
TypeOK == s \\subseteq 1..10 /\\ pc \\in {\"V0\", \"SE\", \"AC\"} /\\ rcvd \\subseteq 1..10
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let (slots, levels, src_len) = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            let (m, rep) = compile_model("foldfam", &[("Main", body)], cfg).expect("generates");
            let src = crate::emit::file(&m, &rep);
            let max_levels = m.slots.iter().map(|s| s.cx.family.len()).max().unwrap_or(0);
            (m.slots.len(), max_levels, src.len())
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(slots, 2, "expected 1 folded Step slot + 1 UNCHANGED slot");
    assert_eq!(levels, 2, "expected outer SUBSET level + inner arm level");
    assert!(
        src_len < 128 * 1024,
        "folded model should stay compact, got {src_len} bytes"
    );
}

/// A runtime-domain function-set comprehension that explodes candidate count stops cleanly
/// at the staging budget without exhausting memory or retrying pointless member loops
#[test]
fn runtime_funcset_explosion_stops_within_staging_budget() {
    let body = "\
EXTENDS Naturals
Nodes == 1..5
VARIABLES a, b
Init == a \\in SUBSET Nodes /\\ b \\in SUBSET Nodes
Next == \\E f \\in {g \\in [a -> b] : \\A v \\in a : g[v] \\in b} :
          \\/ (a' = a /\\ b' = {f[v] : v \\in a})
          \\/ (a' = b /\\ b' = a)
TypeOK == a \\subseteq Nodes /\\ b \\subseteq Nodes
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let err = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            in_spec_dir("funcsetcap", &[("Main", body)], cfg, &[], crate::run)
                .expect_err("exploding runtime FuncSet must be refused within budget")
                .to_string()
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(
        err.contains("temporaries") || err.contains("candidates"),
        "expected staging budget refusal, got: {err}"
    );
}

/// Pure `Cx::memo` entries stay capped while volatile expression-LET entries (such as
/// `PrintT`) are always kept so TLC's once-per-LET semantics stays intact even after
/// `MAX_CX_MEMO` pure entries are cached
#[test]
fn cx_memo_preserves_volatile_expression_let_under_heavy_memoization() {
    let body = "\
EXTENDS Naturals, TLC
VARIABLE x
Id(k) == k + x
Init == x = 0
Next == x' = LET s == {Id(k) : k \\in 1..1200}
                 r == PrintT(\"once\")
             IN  IF (1 \\in s) /\\ r /\\ r THEN 1 ELSE 0
TypeOK == x \\in 0..1
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let (slots, effects) = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            let (m, _) = compile_model("memocap", &[("Main", body)], cfg).expect("generates");
            (m.slots.len(), m.slots[0].cx.effects.run().len())
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(slots, 1);
    // `s` fills `Cx::memo` to `MAX_CX_MEMO` first, then `r` is referenced twice in
    // `r /\ r`; TLC evaluates an expression LET once, so only one `PrintT` effect is staged
    assert_eq!(
        effects, 1,
        "volatile expression LET must still be cached once despite >1024 pure calls"
    );
}

#[test]
fn interval_difference_at_i64_endpoints_is_exact() {
    use crate::cv::{CV, Sym};
    use crate::frontend::Uses;
    use crate::{CfgValues, cfg, const_eval, new_gen, stage};
    use std::collections::HashMap;
    let modules = Vec::new();
    let mut uses = Uses::default();
    let cfg = cfg::Base {
        spec: None,
        init: None,
        next: None,
        constants: Vec::new(),
        substitutions: Vec::new(),
        scoped_substitutions: Vec::new(),
        tables: Vec::new(),
        invariants: Vec::new(),
        properties: Vec::new(),
        constraints: Vec::new(),
        action_constraints: Vec::new(),
        symmetry: None,
        view: None,
        alias: None,
        postconditions: Vec::new(),
        possible: Vec::new(),
        rl_reward: None,
        check_deadlock: true,
    };
    let order = stage::TlcOrder::default();
    let builtins = const_eval::EffectBuiltins::default();
    let g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &[],
            tables: &[],
            java_methods: HashMap::new(),
            skipped_defs: HashMap::new(),
        },
        true,
        order,
        builtins,
        stage::DEFAULT_MAX_TEMPS,
    );
    let iv = |lo, hi| CV::Sym(Box::new(Sym::Interval(lo, hi)));

    assert_eq!(
        g.interval_diff(&iv(i64::MIN, i64::MIN + 10), &iv(i64::MIN, i64::MIN + 10))
            .unwrap(),
        CV::Set(vec![])
    );
    assert_eq!(
        g.interval_diff(&iv(i64::MAX - 10, i64::MAX), &iv(i64::MAX - 10, i64::MAX))
            .unwrap(),
        CV::Set(vec![])
    );
    assert_eq!(
        g.interval_diff(&iv(i64::MIN, i64::MAX), &iv(i64::MIN, i64::MAX))
            .unwrap(),
        CV::Set(vec![])
    );
    assert_eq!(
        g.interval_diff(&iv(i64::MIN, i64::MAX), &iv(i64::MIN + 1, i64::MAX - 1))
            .unwrap(),
        CV::Set(vec![CV::Int(i64::MIN), CV::Int(i64::MAX)])
    );
    assert_eq!(
        g.interval_diff(&iv(i64::MIN, i64::MIN + 2), &iv(i64::MIN + 1, i64::MAX))
            .unwrap(),
        CV::Set(vec![CV::Int(i64::MIN)])
    );
    assert_eq!(
        g.interval_diff(&iv(i64::MAX - 2, i64::MAX), &iv(i64::MIN, i64::MAX - 1))
            .unwrap(),
        CV::Set(vec![CV::Int(i64::MAX)])
    );
}

#[test]
fn record_union_comparability_and_never_equal_handle_edge_cases() {
    use crate::cv::{CV, Sym, Univ};
    use crate::frontend::Uses;
    use crate::stage::V;
    use crate::ty::Ty;
    use crate::{CfgValues, cfg, const_eval, new_gen, stage};
    use std::collections::HashMap;
    use std::rc::Rc;

    let modules = Vec::new();
    let mut uses = Uses::default();
    let cfg = cfg::Base {
        spec: None,
        init: None,
        next: None,
        constants: Vec::new(),
        substitutions: Vec::new(),
        scoped_substitutions: Vec::new(),
        tables: Vec::new(),
        invariants: Vec::new(),
        properties: Vec::new(),
        constraints: Vec::new(),
        action_constraints: Vec::new(),
        symmetry: None,
        view: None,
        alias: None,
        postconditions: Vec::new(),
        possible: Vec::new(),
        rl_reward: None,
        check_deadlock: true,
    };
    let g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &[],
            tables: &[],
            java_methods: HashMap::new(),
            skipped_defs: HashMap::new(),
        },
        true,
        stage::TlcOrder::default(),
        const_eval::EffectBuiltins::default(),
        stage::DEFAULT_MAX_TEMPS,
    );

    // never_equal: symbolic interval {1, 2} equals listed set {1, 2}, so must NOT claim unequal
    let rec_sym = V::Rec(vec![
        ("s".into(), V::C(CV::Sym(Box::new(Sym::Interval(1, 2))))),
        ("x".into(), V::I("x".into())),
    ]);
    let rec_set = CV::rec(vec![
        ("s".into(), CV::set(vec![CV::Int(1), CV::Int(2)])),
        ("x".into(), CV::Int(1)),
    ]);
    assert!(!g.never_equal(&rec_sym, &rec_set));

    // never_equal: different field counts and missing fields are always unequal
    let rec_bye = CV::rec(vec![("kind".into(), CV::Str("Bye".into()))]);
    assert!(g.never_equal(&rec_sym, &rec_bye));

    // vals_compare: constant records with same size and one incomparable shared field must be false
    // even when another earlier-sorted field differs
    let r1 = V::C(CV::rec(vec![
        ("a".into(), CV::Int(1)),
        ("b".into(), CV::Int(2)),
    ]));
    let r2 = V::C(CV::rec(vec![
        ("a".into(), CV::Int(3)),
        ("b".into(), CV::Str("bad".into())),
    ]));
    assert!(!g.vals_compare(&r1, &r2));

    // vals_compare: runtime enum with mixed int/string values is NOT self-comparable
    let mixed = Rc::new(Univ::new(vec![CV::Int(1), CV::Str("a".into())]));
    let e_int = Rc::new(Univ::new(vec![CV::Int(1)]));
    let e_str = Rc::new(Univ::new(vec![CV::Str("a".into())]));
    let rm1 = V::Rec(vec![("k".into(), V::E(mixed.clone(), "k1".into()))]);
    let rm2 = V::Rec(vec![("k".into(), V::E(mixed, "k2".into()))]);
    assert!(!g.vals_compare(&rm1, &rm2));
    assert!(!g.vals_compare(
        &V::Rec(vec![("k".into(), V::E(e_int, "k1".into()))]),
        &V::Rec(vec![("k".into(), V::E(e_str, "k2".into()))]),
    ));

    // vals_compare: record with packed int sequence compares cleanly with constant tuple record
    let seq_ty = Rc::new(Ty::Seq {
        elem: Box::new(Ty::int_range(0, 2)),
        cap: Some(2),
        cap_c: false,
    });
    let r_seq = V::Rec(vec![
        ("kind".into(), V::C(CV::Str("Log".into()))),
        (
            "h".into(),
            V::Seq(seq_ty.clone(), "h".into(), stage::Repr::Tuple),
        ),
    ]);
    let r_const = V::C(CV::rec(vec![
        ("kind".into(), CV::Str("Log".into())),
        ("h".into(), CV::Tup(vec![CV::Int(1)])),
    ]));
    assert!(g.vals_compare(&r_seq, &r_const));

    // vals_compare: set-valued fields `{<<0>>}` vs `{[i \in {M} |-> 0]}` (untyped model value M)
    // must NOT be treated as comparable, because TLC rejects comparing a tuple's integer domain
    // with an explicit function's non-integer domain
    let r_tup_set = V::C(CV::rec(vec![(
        "s".into(),
        CV::set(vec![CV::Tup(vec![CV::Int(0)])]),
    )]));
    let r_fun_set = V::C(CV::rec(vec![(
        "s".into(),
        CV::set(vec![CV::fun(vec![(CV::Model("M".into()), CV::Int(0))])]),
    )]));
    assert!(!g.vals_compare(&r_tup_set, &r_fun_set));

    // vals_compare: same-size records with DIFFERENT field-name sets compare their domains first
    // in TLC and never compare shared field values (such as `tag: 0` vs `tag: "X"`)
    let r_shape_a = V::C(CV::rec(vec![
        ("tag".into(), CV::Int(0)),
        ("other".into(), CV::Int(0)),
    ]));
    let r_shape_b = V::Rec(vec![
        ("tag".into(), V::C(CV::Str("X".into()))),
        (
            "hist".into(),
            V::Seq(seq_ty, "h".into(), stage::Repr::Tuple),
        ),
    ]);
    assert!(g.vals_compare(&r_shape_a, &r_shape_b));

    // vals_compare: comparable function-valued fields `{[i \in {2} |-> 0]}` compare with
    // themselves, while same-size integer-domain vs untyped-model-domain functions stay false
    let f_int = CV::fun(vec![(CV::Int(2), CV::Int(0))]);
    let r_fun_self = V::C(CV::rec(vec![("items".into(), CV::set(vec![f_int]))]));
    assert!(g.vals_compare(&r_fun_self, &r_fun_self));
    let f_int2 = CV::fun(vec![(CV::Int(2), CV::Int(0)), (CV::Int(3), CV::Int(0))]);
    let f_mod2 = CV::fun(vec![
        (CV::Model("M".into()), CV::Int(0)),
        (CV::Model("N".into()), CV::Int(0)),
    ]);
    assert!(!g.vals_compare(
        &V::C(CV::rec(vec![("f".into(), f_int2)])),
        &V::C(CV::rec(vec![("f".into(), f_mod2)])),
    ));

    // vals_compare: deeply nested singleton sets wrapping a heterogeneous tuple stay linear
    let mut nested = CV::Tup(vec![CV::Int(0), CV::Bool(true)]);
    for _ in 0..25 {
        nested = CV::set(vec![nested]);
    }
    let r_nested = V::C(CV::rec(vec![("s".into(), nested)]));
    assert!(g.vals_compare(&r_nested, &r_nested));

    // vals_compare: functions keyed by large symbolic intervals must not set UNDECIDED_ORDER
    // (both across two singleton functions and within one multi-key function)
    crate::cv::UNDECIDED_ORDER.with(|u| u.take());
    let f_iv1 = CV::Fun(vec![(
        CV::Sym(Box::new(Sym::Interval(0, 1_000_000))),
        CV::Int(0),
    )]);
    let f_iv2 = CV::Fun(vec![(
        CV::Sym(Box::new(Sym::Interval(1, 1_000_001))),
        CV::Int(0),
    )]);
    let f_multi = CV::Fun(vec![
        (CV::Sym(Box::new(Sym::Interval(0, 1_000_000))), CV::Int(0)),
        (CV::Sym(Box::new(Sym::Interval(1, 1_000_001))), CV::Int(1)),
    ]);
    assert!(!g.vals_compare(
        &V::C(CV::rec(vec![("f".into(), f_iv1)])),
        &V::C(CV::rec(vec![("f".into(), f_iv2)])),
    ));
    assert!(!g.vals_compare(
        &V::C(CV::rec(vec![("f".into(), f_multi.clone())])),
        &V::C(CV::rec(vec![("f".into(), f_multi)])),
    ));
    assert!(
        crate::cv::UNDECIDED_ORDER.with(|u| u.borrow().is_none()),
        "vals_compare must not trigger UNDECIDED_ORDER on symbolic function keys"
    );

    // vals_compare: tuples of different lengths compare without inspecting symbolic elements
    let t_sym = CV::Tup(vec![CV::Sym(Box::new(Sym::Interval(0, 1_000_000)))]);
    let t_pair = CV::Tup(vec![CV::Int(0), CV::Int(0)]);
    assert!(g.vals_compare(
        &V::C(CV::rec(vec![("t".into(), t_sym)])),
        &V::C(CV::rec(vec![("t".into(), t_pair)])),
    ));
}

/// A function into {<<>>} has one possible value per key. The empty tuple
/// packs exactly, while a genuinely empty set still supplies no element type.
#[test]
fn an_empty_tuple_needs_no_element_type() {
    use crate::cv::CV;
    assert!(Ty::of_set(&CV::set(vec![])).is_err());
    let empty = CV::Tup(vec![]);
    let Ty::Enum(u) = Ty::of_set(&CV::set(vec![empty.clone()])).unwrap() else {
        panic!("an exact singleton");
    };
    assert_eq!(u.list, [empty]);
    let main = r"EXTENDS Naturals, Sequences
VARIABLES logs, x
Init == logs = [i \in 1..2 |-> <<>>] /\ x = 0
Next == logs' = logs /\ x' = 1 - x
TypeOK == logs \in [1..2 -> {<<>>}] /\ x \in 0..1
Empty == /\ SubSeq(logs[1], 1, x - x) = <<>>
         /\ SubSeq([i \in 1..Len(logs[2]) |-> i], 1, 0) = <<>>";
    let (model, report) = compile_model(
        "empty-logs",
        &[("Main", main)],
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK Empty\n",
    )
    .unwrap();
    assert_eq!(reachable_states(&model, &report, 3).len(), 2);
    let src = emit::file(&model, &report);
    for d in [Dialect::Msl, Dialect::Cuda] {
        warpspec_lir::lower_model(&src, "empty_logs", d).unwrap();
    }
}

#[test]
fn listed_subseq_and_append_edge_cases_never_overflow_or_emit_empty_univ() {
    use crate::cv::{CV, Univ};
    use crate::frontend::Uses;
    use crate::stage::{Cx, Kind, Raise, V};
    use crate::{CfgValues, cfg, const_eval, new_gen, stage};
    use std::collections::HashMap;
    use std::rc::Rc;

    let modules = Vec::new();
    let mut uses = Uses::default();
    let cfg = cfg::Base {
        spec: None,
        init: None,
        next: None,
        constants: Vec::new(),
        substitutions: Vec::new(),
        scoped_substitutions: Vec::new(),
        tables: Vec::new(),
        invariants: Vec::new(),
        properties: Vec::new(),
        constraints: Vec::new(),
        action_constraints: Vec::new(),
        symmetry: None,
        view: None,
        alias: None,
        postconditions: Vec::new(),
        possible: Vec::new(),
        rl_reward: None,
        check_deadlock: true,
    };
    let g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &[],
            tables: &[],
            java_methods: HashMap::new(),
            skipped_defs: HashMap::new(),
        },
        true,
        stage::TlcOrder::default(),
        const_eval::EffectBuiltins::default(),
        stage::DEFAULT_MAX_TEMPS,
    );

    let u_empty = Rc::new(Univ::new(vec![]));
    let u = Rc::new(Univ::new(vec![
        CV::Tup(vec![]),
        CV::Tup(vec![CV::Int(1)]),
        CV::Tup(vec![CV::Int(1), CV::Int(2)]),
    ]));

    // Empty universe returns None cleanly for both SubSeq and Append
    let mut cx = Cx::default();
    assert!(
        g.listed_subseq(&mut cx, &u_empty, "s", &V::C(CV::Int(1)), &V::C(CV::Int(1)))
            .unwrap()
            .is_none()
    );
    assert!(
        g.listed_append(&mut cx, &u_empty, "s", &V::C(CV::Int(1)))
            .unwrap()
            .is_none()
    );

    // Extreme i64::MIN..=i64::MAX bounds do not overflow i64 and produce a non-empty Univ
    let mut cx = Cx::default();
    let m = g.ti(&mut cx, "m".into(), Some((i64::MIN, i64::MAX)));
    let k = g.ti(&mut cx, "k".into(), Some((i64::MIN, i64::MAX)));
    let res = g.listed_subseq(&mut cx, &u, "s", &m, &k).unwrap();
    match res {
        Some(V::E(w, _)) => assert!(!w.list.is_empty()),
        other => panic!("expected non-empty enum for wide SubSeq, got {other:?}"),
    }

    // All-out-of-range SubSeq (empty outs, !has_empty) emits Raise::Module and returns <<>>
    let mut cx = Cx::default();
    let res = g
        .listed_subseq(&mut cx, &u, "s", &V::C(CV::Int(1)), &V::C(CV::Int(5)))
        .unwrap();
    assert!(
        matches!(res, Some(V::C(CV::Tup(ref xs))) if xs.is_empty()),
        "expected <<>> for all-out-of-range SubSeq, got {res:?}"
    );
    assert!(
        cx.checks
            .iter()
            .any(|(_, k)| *k == Kind::Error(Raise::Module)),
        "expected Raise::Module check for all-out-of-range SubSeq"
    );

    // m > k out of bounds yields constant <<>> with no error check
    let mut cx = Cx::default();
    let res = g
        .listed_subseq(&mut cx, &u, "s", &V::C(CV::Int(5)), &V::C(CV::Int(3)))
        .unwrap();
    assert!(
        matches!(res, Some(V::C(CV::Tup(ref xs))) if xs.is_empty()),
        "expected <<>> for m > k SubSeq, got {res:?}"
    );
    assert!(cx.checks.is_empty());

    // Append with empty possible listing (empty enum) returns None cleanly
    let mut cx = Cx::default();
    assert!(
        g.listed_append(&mut cx, &u, "s", &V::E(u_empty, "x".into()))
            .unwrap()
            .is_none()
    );

    // Append of a constant symbolic interval copies it without comparing or sizing it
    let mut cx = Cx::default();
    let huge_iv = V::C(CV::Sym(Box::new(crate::cv::Sym::Interval(
        0,
        i32::MAX as i64,
    ))));
    let res = g.listed_append(&mut cx, &u, "s", &huge_iv).unwrap();
    match res {
        Some(V::E(w, _)) => assert_eq!(w.list.len(), u.list.len()),
        other => panic!("expected enum for constant-interval Append, got {other:?}"),
    }

    // Append of an integer whose static bounds span > i64::MAX must not overflow or panic
    let mut cx = Cx::default();
    let huge_int = g.ti(
        &mut cx,
        "x".into(),
        Some((-8_000_000_000_000_000_000i64, 8_000_000_000_000_000_000i64)),
    );
    assert!(
        g.listed_append(&mut cx, &u, "s", &huge_int)
            .unwrap()
            .is_none()
    );
}

#[test]
fn with_enabled_sub_restores_slot_on_unwind() {
    use crate::cv::CV;
    use crate::frontend::Uses;
    use crate::stage::{Cx, V};
    use crate::{CfgValues, cfg, const_eval, new_gen, stage};
    use std::collections::HashMap;
    use warpspec_syntax::lower::Ast;

    let modules = Vec::new();
    let mut uses = Uses::default();
    let cfg = cfg::Base {
        spec: None,
        init: None,
        next: None,
        constants: Vec::new(),
        substitutions: Vec::new(),
        scoped_substitutions: Vec::new(),
        tables: Vec::new(),
        invariants: Vec::new(),
        properties: Vec::new(),
        constraints: Vec::new(),
        action_constraints: Vec::new(),
        symmetry: None,
        view: None,
        alias: None,
        postconditions: Vec::new(),
        possible: Vec::new(),
        rl_reward: None,
        check_deadlock: true,
    };
    let g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &[],
            tables: &[],
            java_methods: HashMap::new(),
            skipped_defs: HashMap::new(),
        },
        true,
        stage::TlcOrder::default(),
        const_eval::EffectBuiltins::default(),
        stage::DEFAULT_MAX_TEMPS,
    );

    // Top-level unwind with a shorter-lived AST node must restore `None` before the node drops
    {
        let local_unch = Ast::Bool(false);
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            g.with_enabled_sub(&local_unch, &None, || panic!("boom"));
        }));
        assert!(err.is_err());
    }
    assert!(g.enabled_sub.borrow().is_none());
    assert!(g.enabled_changed(&mut Cx::default()).is_err());

    // Nested unwind must restore the outer subscript rather than leaving the dropped inner one
    let outer_unch = Ast::Bool(false);
    g.with_enabled_sub(&outer_unch, &None, || {
        {
            let inner_unch = Ast::Bool(true);
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.with_enabled_sub(&inner_unch, &None, || panic!("inner boom"));
            }));
            assert!(err.is_err());
        }
        let changed = g
            .enabled_changed(&mut Cx::default())
            .expect("outer subscript remains active");
        assert!(matches!(changed, Some(V::C(CV::Bool(true)))));
    });
    assert!(g.enabled_sub.borrow().is_none());
}

/// A TLA+ `RECURSIVE` operator staged as a runtime loop (the pattern used by `AtomicLog.tla`)
/// must lower to MSL and CUDA C++ without C++ lambdas, GNU statement expressions, or `goto`.
#[test]
fn recursive_operator_lowers_to_lambda_free_msl_and_cuda() {
    let spec = r#"
EXTENDS Integers
VARIABLE n

RECURSIVE SumTo(_, _)
SumTo(k, acc) == IF k = 0 THEN acc ELSE SumTo(k - 1, acc + k)

Init == n = 0
Next == n' = IF n >= 993 THEN n - 993 ELSE n + 7
TypeOK == n \in 0..999
Inv == SumTo(n, 0) >= 0
"#;
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    let src = std::thread::Builder::new()
        .stack_size(crate::GEN_STACK)
        .spawn(move || {
            let (m, r) = compile_model("RecMsl", &[("Main", spec)], cfg)?;
            Ok::<_, color_eyre::Report>(emit::file(&m, &r))
        })
        .unwrap()
        .join()
        .unwrap()
        .expect("RecMsl compiles");
    for d in [Dialect::Msl, Dialect::Cuda] {
        let low = warpspec_lir::lower_model(&src, "RecMsl", d)
            .unwrap_or_else(|e| panic!("RecMsl {d:?}: {}", e.reason));
        assert!(
            low.code.contains("ws_blk"),
            "RecMsl {d:?} should exercise hoisted expression block lowering:\n{}",
            low.code
        );
        assert!(
            !low.code.contains("[&]"),
            "RecMsl {d:?} emitted an invalid C++ lambda:\n{}",
            low.code
        );
        assert!(
            !low.code.contains("({"),
            "RecMsl {d:?} emitted a GNU statement expression:\n{}",
            low.code
        );
        assert!(
            !low.code.contains("goto "),
            "RecMsl {d:?} emitted a goto statement:\n{}",
            low.code
        );
    }
}

#[test]
fn choose_lazy_func_set_is_effect_free_on_probe_and_bounded() {
    // Speculative lazy function-set probe must not double-print an effectful domain.
    let report = compile_report(
        "choose_print_domain",
        &[(
            "Main",
            "EXTENDS Naturals, TLC\nVARIABLE x\nASSUME (CHOOSE v \\in Print(\"domain\", {1}) : TRUE) = 1\nInit == x = 0\nNext == x' = x",
        )],
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
    )
    .expect("compiles");
    assert_eq!(report.io.printed, vec!["\"domain\"  {1}"]);

    // Function sets past the lazy CHOOSE budget (e.g. [1..80 -> BOOLEAN]) must promptly raise
    // TLC's maxSetSize error instead of enumerating 2^80 candidates.
    let err = compile_main(
        "choose_huge_func_set",
        &[(
            "Main",
            "EXTENDS Naturals\nVARIABLE x\nASSUME (CHOOSE f \\in [1..80 -> BOOLEAN] : FALSE)[1]\nInit == x = 0\nNext == x' = x",
        )],
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
    )
    .expect_err("2^80 function set CHOOSE must promptly fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("too many elements"),
        "unexpected error for [1..80 -> BOOLEAN]: {msg}"
    );

    // Function sets exceeding a lowered --max-set-size (e.g. 2048 > 1024) must also fail
    // like TLC rather than falling back to unconstrained enumeration.
    let err = generate_with(
        "choose_max_set_size_1024",
        &[(
            "Main",
            "EXTENDS Naturals\nVARIABLE x\nASSUME (CHOOSE f \\in [1..11 -> BOOLEAN] : TRUE)[1] \\in BOOLEAN\nInit == x = 0\nNext == x' = x",
        )],
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        &["--max-set-size", "1024"],
    )
    .map(|_| ())
    .expect_err("2048 > maxSetSize 1024 must fail as TLC does");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("too many elements (>1024)"),
        "expected maxSetSize 1024 error, got: {msg}"
    );
}

#[test]
fn sparse_var_widens_existing_rec_field_from_rec_source() {
    use crate::CV;
    use crate::ty::Edge;
    // Destination sparse set holds Ty::Var with shapes {a} and {b} (narrow `a`), while the
    // source sparse set holds Ty::Rec with shape {a} and a wider integer range for `a`.
    // Widening must include the wider `a` values instead of skipping the existing {a} shape.
    let int_range = |lo, hi| Ty::Int {
        lo: Some(lo),
        hi: Some(hi),
        lo_e: Edge::Encoding,
        hi_e: Edge::Encoding,
    };
    let have = Ty::Var {
        shapes: crate::cv::Univ::new(vec![
            CV::set(vec![CV::Str("a".into())]),
            CV::set(vec![CV::Str("b".into())]),
        ])
        .into(),
        fields: vec![("a".into(), int_range(0, 1)), ("b".into(), int_range(0, 0))],
    };
    let got = Ty::Rec(vec![("a".into(), int_range(0, 50))]);
    assert!(!crate::stage::ty_covered_by(&have, &got));
    let mut missing = Vec::new();
    crate::stage::collect_missing_sparse_vals(&have, &got, &mut missing);
    assert!(
        missing.contains(&CV::rec(vec![("a".into(), CV::Int(50))])),
        "missing samples must include wider existing field `a = 50`, got {missing:?}"
    );

    // Same shape with already-covered range emits no redundant samples.
    let narrow_got = Ty::Rec(vec![("a".into(), int_range(0, 1))]);
    assert!(crate::stage::ty_covered_by(&have, &narrow_got));
    let mut none = Vec::new();
    crate::stage::collect_missing_sparse_vals(&have, &narrow_got, &mut none);
    assert!(
        none.is_empty(),
        "covered Rec must add no samples, got {none:?}"
    );

    // End-to-end compile check for a sparse Ty::Var set unioned with a wider sparse Ty::Rec set.
    let spec = r#"
EXTENDS Naturals
VARIABLES dst, src
Init ==
    /\ dst \in {{[a |-> 0], [b |-> x]} : x \in 0..300}
    /\ src \in {{[a |-> x]} : x \in 0..300}
Next ==
    /\ dst' = dst \cup src
    /\ src' = src
"#;
    let out = compile_report(
        "sparse_var_widens_existing_rec_field",
        &[("Main", spec)],
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
    )
    .expect("widening existing Ty::Var record field from Ty::Rec source must compile");
    let dst_line = out
        .types
        .iter()
        .find(|s| s.starts_with("dst:"))
        .expect("dst type summary");
    assert!(
        dst_line.contains("300") || dst_line.contains("302"),
        "dst's inferred sparse Var type must widen `a` to cover 0..300, got: {dst_line}"
    );
}
