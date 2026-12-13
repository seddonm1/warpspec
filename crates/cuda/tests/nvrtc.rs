//! NVRTC compiles the BFS program, prelude.cuh and bfs.cuh around a small model, to PTX and
//! to a CUBIN; skipped with a note where no NVRTC is installed. Nothing here calls the CUDA
//! driver

use warpspec_cuda::compile::{CompileError, compile, options};
use warpspec_cuda::driver::Image;
use warpspec_cuda::nvrtc::{Nvrtc, NvrtcError};
use warpspec_cuda::{Model, ModelMeta, Program};

/// Two counters that each step up to 3, the shape of the generator's CUDA output
const TOY: &str = r#"
WS_CONST bool CHECK_DEADLOCK = true;
WS_CONST ws_u32 PRUNED_PROPERTY = 0u;
WS_CONST ws_u32 PRUNED_TRUNCATED = 0u;

template <typename S> WS_FN ws_u32 successors(const State& s, S& sink) {
    ws_u32 n = 0;
    for (ws_u32 i = 0; i < 2; i++) {
        sink.generated();
        if (s[i] < 3) {
            State t = s;
            t[i] = ws_wadd(t[i], (ws_u64)1);
            sink.emit(t);
            n++;
        }
    }
    return n;
}

// what the trace kernels expand with: the same successors, each with the slot that built it
template <typename F> WS_FN ws_u32 traced_successors(const State& s, F& f) {
    ws_u32 n = 0;
    for (ws_u32 i = 0; i < 2; i++) {
        if (s[i] < 3) {
            State t = s;
            t[i] = ws_wadd(t[i], (ws_u64)1);
            f.emit(i, t);
        }
        n++;
    }
    return n;
}

WS_FN ws_u32 invariants_hold(const State& s) { return s[0] + s[1] <= 6 ? 0u : 1u; }

WS_FN ws_u64 fingerprint(const State& s) {
    ws_u64 h = 0x9e3779b97f4a7c15ull;
    for (ws_u32 i = 0; i < WS_W; i++) {
        h = (h ^ s[i]) * 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    }
    return h == 0 ? 1 : h;
}
"#;

const KERNELS: [&str; 11] = [
    "ws_seed",
    "ws_expand",
    "ws_step",
    "ws_rehash",
    "ws_check",
    "ws_fingerprints",
    "ws_filter",
    "ws_vinsert",
    "ws_tr_eval",
    "ws_tr_count",
    "ws_tr_emit",
];

fn nvrtc() -> Option<Nvrtc> {
    match Nvrtc::load() {
        Ok(n) => Some(n),
        Err(e @ NvrtcError::Missing { .. }) => {
            eprintln!("skipped: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// The newest real and virtual targets this NVRTC compiles for, such as `sm_120` and
/// `compute_120`, so the tests run with whichever toolkit is installed
fn targets(nvrtc: &Nvrtc) -> (String, String) {
    let archs = nvrtc.supported_archs().expect("NVRTC lists its targets");
    let cap = archs.last().expect("NVRTC supports at least one target");
    (format!("sm_{cap}"), format!("compute_{cap}"))
}

fn toy() -> Model {
    Model {
        meta: ModelMeta {
            name: "toy".into(),
            words: 2,
            init: vec![0, 0],
            init_generated: 1,
            check_deadlock: true,
            invariant_names: vec!["Bounded".into()],
            inv_eval_error: 0,
            inv_overflow: 0,
            liveness: None,
            runtime: None,
            pruned: Default::default(),
            init_at: Vec::new(),
            symmetry: false,
            view: false,
            view_init_error: false,
            inv_one_code: false,
            dense_key_bits: 0,
            int_bits: 64,
        },
        cu: TOY.into(),
    }
}

fn assert_no_calls(ptx: &str) {
    let calls: Vec<&str> = ptx
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("call"))
        .collect();
    assert!(
        calls.is_empty(),
        "the PTX calls out instead of inlining: {calls:?}"
    );
}

#[test]
fn compiles_a_bare_kernel_to_ptx_and_cubin() {
    let Some(nvrtc) = nvrtc() else { return };
    let (real, virt) = targets(&nvrtc);
    let src = r#"extern "C" __global__ void bump(unsigned long long* p) { p[threadIdx.x] += 1; }"#;

    let virt = nvrtc.compile(src, "bump.cu", &options(&virt)).unwrap();
    assert!(virt.ptx.as_deref().unwrap().contains(".entry bump("));
    assert!(
        virt.cubin.is_none(),
        "a virtual architecture yields no CUBIN"
    );

    let real = nvrtc.compile(src, "bump.cu", &options(&real)).unwrap();
    assert!(real.cubin.as_deref().unwrap().starts_with(b"\x7fELF"));
}

#[test]
fn compiles_the_bfs_program_around_a_model() {
    let Some(nvrtc) = nvrtc() else { return };
    let (real, virt) = targets(&nvrtc);
    let src = toy().source();

    let compiled = nvrtc
        .compile(&src, "toy.cu", &options(&virt))
        .unwrap_or_else(|e| panic!("NVRTC {:?} at {}: {e}", nvrtc.version, nvrtc.path));
    let ptx = compiled.ptx.expect("a virtual architecture yields PTX");
    for k in KERNELS {
        assert!(
            ptx.contains(&format!(".entry {k}(")),
            "no kernel {k} in the PTX"
        );
    }
    assert_no_calls(&ptx);

    let compiled = nvrtc.compile(&src, "toy.cu", &options(&real)).unwrap();
    let cubin = compiled.cubin.expect("a real architecture yields a CUBIN");
    assert!(cubin.starts_with(b"\x7fELF"));
    // the driver's image check accepts what NVRTC makes, without calling the driver
    Image::cubin(&cubin).unwrap();
    for k in KERNELS {
        // the ELF's string table names each kernel
        assert!(
            cubin
                .windows(k.len() + 1)
                .any(|w| w[..k.len()] == *k.as_bytes() && w[k.len()] == 0)
        );
    }

    // With SYMMETRY enabled, NVRTC also compiles and inlines ws_expand_sym and ws_sym_commit.
    let mut sym_model = toy();
    sym_model.meta.symmetry = true;
    let sym_src = sym_model.source();
    let sym_ptx = nvrtc
        .compile(&sym_src, "toy_sym.cu", &options(&virt))
        .unwrap_or_else(|e| panic!("NVRTC symmetry compile failed: {e}"))
        .ptx
        .expect("PTX");
    for k in ["ws_expand_sym", "ws_sym_commit"] {
        assert!(
            sym_ptx.contains(&format!(".entry {k}(")),
            "no kernel {k} in symmetry PTX"
        );
    }
    assert_no_calls(&sym_ptx);
    let sym_cubin = nvrtc
        .compile(&sym_src, "toy_sym.cu", &options(&real))
        .unwrap()
        .cubin
        .expect("CUBIN");
    Image::cubin(&sym_cubin).unwrap();
}

/// The generator's CUDA C++ for specs/regress/ViewRecord.tla, a model with a VIEW, whose
/// successors check `view_ok` and whose fingerprint hashes the view, compiles with every
/// kernel inlined
#[test]
fn compiles_a_generated_model_with_a_view() {
    let json = include_str!("fixtures/view_record.json");
    let meta = ModelMeta::parse(serde_json::from_str(json).unwrap()).unwrap();
    assert!(meta.view && !meta.view_init_error);
    let model = Model {
        meta,
        cu: include_str!("fixtures/view_record.cu").into(),
    };
    assert!(model.cu.contains("m_view_ok(t)"));
    let src = model.source();

    let Some(nvrtc) = nvrtc() else { return };
    let (real, virt) = targets(&nvrtc);
    let ptx = nvrtc
        .compile(&src, "view_record.cu", &options(&virt))
        .unwrap_or_else(|e| panic!("NVRTC {:?} at {}: {e}", nvrtc.version, nvrtc.path))
        .ptx
        .expect("a virtual architecture yields PTX");
    for k in KERNELS {
        assert!(ptx.contains(&format!(".entry {k}(")), "no kernel {k}");
    }
    assert_no_calls(&ptx);
    let cubin = nvrtc
        .compile(&src, "view_record.cu", &options(&real))
        .unwrap()
        .cubin
        .expect("a real architecture yields a CUBIN");
    Image::cubin(&cubin).unwrap();
}

/// The ordered kernel includes the step check before its visited-table probe.
#[test]
fn compiles_an_ordered_view_with_step_checks() {
    let mut m =
        warpspec_lir::lower(include_str!("../../../model/gen/live_counter_action.rs")).unwrap();
    m.meta.view = true;
    m.meta.dense_key_bits = 0;
    let low = warpspec_lir::lower_module(m, "counter", warpspec_lir::Dialect::Cuda).unwrap();
    assert!(low.meta.ordered_gpu_frontier());
    let model = Model {
        meta: low.meta,
        cu: low.code,
    };
    let Some(nvrtc) = nvrtc() else { return };
    let (_, virt) = targets(&nvrtc);
    let ptx = nvrtc
        .compile(&model.source(), "view_step.cu", &options(&virt))
        .unwrap()
        .ptx
        .unwrap();
    assert!(ptx.contains(".entry ws_expand_sym("));
}

#[test]
fn reports_the_log_when_the_model_does_not_compile() {
    let Some(nvrtc) = nvrtc() else { return };
    let (_, virt) = targets(&nvrtc);
    let mut model = toy();
    model.cu = model.cu.replace("return n;", "return m;");
    match nvrtc.compile(&model.source(), "broken.cu", &options(&virt)) {
        Err(NvrtcError::Compile { log }) => assert!(log.contains("\"m\""), "{log}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("a model using an undefined name compiled"),
    }
}

#[test]
fn compiles_a_64_bit_model_without_128_bit_integers() {
    let Some(nvrtc) = nvrtc() else { return };
    let (real, _) = targets(&nvrtc);
    // the options on Windows, where NVRTC refuses --device-int128 for want of MSVC support
    let opts: Vec<String> = options(&real)
        .into_iter()
        .filter(|o| o != "--device-int128")
        .collect();
    let compiled = nvrtc
        .compile(&toy().source(), "toy.cu", &opts)
        .unwrap_or_else(|e| panic!("{e}"));
    let ptx = compiled.ptx.expect("PTX");
    for k in KERNELS {
        assert!(ptx.contains(&format!(".entry {k}(")), "no kernel {k}");
    }
}

/// The prelude's 128-bit bit counts and 16-bit products, which tests/prelude.rs checks on the
/// host, compile under NVRTC too
#[test]
#[cfg(not(windows))]
fn compiles_the_wide_and_narrow_integer_helpers() {
    let Some(nvrtc) = nvrtc() else { return };
    let (real, _) = targets(&nvrtc);
    let mut model = toy();
    model.cu = model.cu.replace(
        "// what the trace kernels expand with: the same successors, each with the slot that built it
template <typename F> WS_FN ws_u32 traced_successors(const State& s, F& f) {
    ws_u32 n = 0;
    for (ws_u32 i = 0; i < 2; i++) {
        if (s[i] < 3) {
            State t = s;
            t[i] = ws_wadd(t[i], (ws_u64)1);
            f.emit(i, t);
        }
        n++;
    }
    return n;
}

WS_FN ws_u32 invariants_hold(const State& s) { return s[0] + s[1] <= 6 ? 0u : 1u; }",
        "// what the trace kernels expand with: the same successors, each with the slot that built it
template <typename F> WS_FN ws_u32 traced_successors(const State& s, F& f) {
    ws_u32 n = 0;
    for (ws_u32 i = 0; i < 2; i++) {
        if (s[i] < 3) {
            State t = s;
            t[i] = ws_wadd(t[i], (ws_u64)1);
            f.emit(i, t);
        }
        n++;
    }
    return n;
}

WS_FN ws_u32 invariants_hold(const State& s) {
    ws_u128 x = ((ws_u128)s[0] << 64) | s[1];
    ws_u32 bits = ws_count_ones(x) + ws_trailing_zeros(x) + ws_leading_zeros((ws_i128)x);
    ws_i16 p = ws_wmul((ws_i16)s[0], (ws_i16)s[1]);
    return bits + (ws_u32)(ws_u16)p <= 1000 ? 0u : 1u;
}",
    );
    assert!(model.cu.contains("ws_u128 x"), "the toy's invariant moved");
    let compiled = nvrtc
        .compile(&model.source(), "wide.cu", &options(&real))
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(compiled.cubin.is_some());
}

/// A target the installed NVRTC dropped (or never had) is refused before compiling, with the
/// targets it does have
#[test]
fn refuses_a_target_nvrtc_does_not_support() {
    let Some(nvrtc) = nvrtc() else { return };
    let archs = nvrtc.supported_archs().expect("NVRTC lists its targets");
    match compile(&nvrtc, &toy(), "sm_10", None) {
        Err(e @ CompileError::UnsupportedArch { .. }) => {
            let CompileError::UnsupportedArch {
                arch, supported, ..
            } = &e
            else {
                unreachable!()
            };
            assert_eq!(arch, "sm_10");
            assert_eq!(supported, &archs);
            let msg = e.to_string();
            assert!(msg.contains("does not compile for sm_10"), "{msg}");
            assert!(
                msg.contains(&format!("sm_{}", archs.last().unwrap())),
                "{msg}"
            );
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("NVRTC compiled for sm_10"),
    }
}

/// A model whose CONSTRAINT prunes states TLC still checks compiles as the generator lowers
/// it: the search's sink folds `sink.pruned`, the trace kernels record the failing pruned
/// successors with their cursors, and the walks rank a pruned failure against the kept ones
#[test]
fn compiles_a_model_that_checks_its_pruned_states() {
    let Some(nvrtc) = nvrtc() else { return };
    let (_, virt) = targets(&nvrtc);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for name in ["trace_pruned", "trace_pruned_init", "lm_c6"] {
        let src = std::fs::read_to_string(root.join(format!("model/gen/{name}.rs"))).unwrap();
        let low = warpspec_lir::lower_model(&src, name, warpspec_lir::Dialect::Cuda)
            .unwrap_or_else(|b| panic!("{name}: {b}"));
        assert!(low.code.contains(".pruned("), "{name}");
        let model = Model {
            meta: low.meta,
            cu: low.code,
        };
        for program in [Program::Search, Program::Simulate] {
            let compiled = nvrtc
                .compile(&model.program_source(program), "m.cu", &options(&virt))
                .unwrap_or_else(|e| panic!("{name} {program:?}: {e}"));
            let ptx = compiled.ptx.expect("PTX");
            let entries: &[&str] = match program {
                Program::Search => &["ws_expand", "ws_tr_count", "ws_tr_emit"],
                Program::Simulate => &["ws_sim_walk", "ws_sim_replay"],
            };
            for k in entries {
                assert!(ptx.contains(&format!(".entry {k}(")), "{name}: no {k}");
            }
            assert_no_calls(&ptx);
        }
    }
}
