//! `warpspec check` end to end: the generator, the cached runner build and the search on the
//! CPU, and on macOS the Metal backend, compared against TLC's counts and exit codes

#[path = "support/harness.rs"]
mod harness;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Instant;

use serde_json::Value;

use harness::{
    AUTO_COLD, cache_dir, counts, gen_cmd, json, repo, run, stdout, target, tier0, warpspec,
};

#[test]
fn ewd998_n3_matches_tlc_in_human_and_json_output() {
    // CommunityModules is bundled into tla-gpu-gen, so EWD998 checks with no --lib
    let args = [
        "check",
        "specs/ewd998/EWD998.tla",
        "specs/ewd998/EWD998_N3_safety.cfg",
        "--cpu",
        "--threads",
        "8",
    ];
    let human = run(&args);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(0), "{text}");
    assert!(
        text.contains("Model checking completed. No error has been found."),
        "{text}"
    );
    assert!(
        text.contains(
            "11238019 states generated, 1520618 distinct states found, 0 states left on queue."
        ),
        "{text}"
    );
    assert!(
        text.contains("The depth of the complete state graph search is 59."),
        "{text}"
    );
    assert!(text.contains("on the CPU (8 threads)"), "{text}");

    let out = run(&[&args[..], &["--json"]].concat());
    assert_eq!(out.status.code(), Some(0));
    let v = json(&out);
    assert_eq!(v["result"], "ok");
    assert_eq!(v["exit_code"], 0);
    assert_eq!(v["backend"], "cpu");
    assert_eq!(v["threads"], 8);
    assert_eq!(counts(&v), (1_520_618, 11_238_019, 59));
    // the human run just compiled this model
    assert_eq!(v["cache"]["hit"], true);
    assert!(v["violation"].is_null() && v["error"].is_null());
}

#[test]
fn spill_to_files_keeps_tlc_counts() {
    // a compact set of 1,024 buckets holds about 8,000 states, so EWD998 N = 3 flushes it
    // into runs many times, and 64 KiB of host memory sends most runs and chunks to files
    let dir = target().join("spill-cli");
    std::fs::create_dir_all(&dir).expect("spill dir");
    let out = run(&[
        "check",
        "specs/ewd998/EWD998.tla",
        "specs/ewd998/EWD998_N3_safety.cfg",
        "--cpu",
        "--threads",
        "8",
        "--compact",
        "1024",
        "--slots",
        "2^16",
        "--spill",
        dir.to_str().expect("utf-8"),
        "--spill-ram",
        "64K",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (1_520_618, 11_238_019, 59));
    let spill = &v["runner"]["extra"]["spill"];
    assert!(spill["flushes"].as_u64().expect("flushes") > 100, "{v}");
    assert!(spill["file_runs"].as_u64().expect("file runs") > 0, "{v}");
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);

    // without --compact, --spill spills the liveness pass, which a safety-only cfg lacks
    let usage = run(&[
        "check",
        "specs/ewd998/EWD998.tla",
        "specs/ewd998/EWD998_N3_safety.cfg",
        "--cpu",
        "--spill",
        dir.to_str().expect("utf-8"),
    ]);
    assert_eq!(usage.status.code(), Some(1));
    assert!(
        stdout(&usage)
            .contains("this run has no liveness pass; --spill keeps the hot tier of the safety search's visited set in the compact set, so it needs --compact"),
        "{usage:?}"
    );
}

/// A frontier of wide states spills in chunks and batches a byte budget sizes, not a count of
/// states: WideFan's one state has 20,000 successors of 3 KiB each, which chunks of an
/// eighth of the 2^27-slot level table and batches of at least 65,536 misses held in host
/// memory whole, about 400 MiB at its peak where the plain search needs 200 MiB
#[test]
fn a_wide_frontier_spills_within_a_byte_budget() {
    let dir = target().join("spill-wide");
    std::fs::create_dir_all(&dir).expect("spill dir");
    let check = |extra: &[&str]| {
        let base = [
            "check",
            "tests/specs/WideFan.tla",
            "tests/specs/WideFan.cfg",
            "--cpu",
            "--cpu-backend",
            "jit",
            "--threads",
            "1",
            "--json",
        ];
        let out = run(&[&base[..], extra].concat());
        let v = json(&out);
        // TLC 2026.11.28: 20,001 states generated, 20,001 distinct, depth 2
        assert_eq!(out.status.code(), Some(0), "{extra:?}: {v}");
        assert_eq!(counts(&v), (20_001, 20_001, 2), "{extra:?}: {v}");
        v
    };
    let plain = check(&[]);
    let spilled = check(&[
        "--compact",
        "65536",
        "--spill",
        dir.to_str().expect("utf-8"),
        "--spill-ram",
        "64K",
    ]);
    let r = &spilled["runner"];
    let spill = &r["extra"]["spill"];
    let state = r["state_bytes"].as_u64().expect("state bytes");
    assert!(state >= 3 << 10, "{spilled}");
    for k in ["chunk", "batch"] {
        let n = spill[k].as_u64().expect(k);
        assert!(n * state <= 16 << 20, "a {k} of {n} states: {spilled}");
    }
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
    // peak RSS comes from /proc, so other systems report none
    if cfg!(target_os = "linux") {
        let peak = |v: &Value| v["runner"]["extra"]["peak_rss"].as_u64().expect("peak RSS");
        let (plain, spilled) = (peak(&plain), peak(&spilled));
        assert!(
            spilled < plain + (160 << 20),
            "spilled peak RSS {spilled} beside the plain search's {plain}"
        );
    }
}

/// What a `gen-cpu-bfs` of `spec`'s runner, built by `warpspec check --build-only`, gives
/// with `args`
fn runner_bfs_output(spec: &str, args: &[&str]) -> Output {
    let built = run(&[
        "check",
        spec,
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--build-only",
        "--json",
    ]);
    let v = json(&built);
    assert_eq!(built.status.code(), Some(0), "{v}");
    let runner = Path::new(v["cache"]["dir"].as_str().expect("a cache dir")).join("runner");
    Command::new(runner)
        .args([
            "gen-cpu-bfs",
            "--model",
            "user_spec",
            "--skip-liveness",
            "--no-trace",
        ])
        .args(args)
        .output()
        .expect("run the runner")
}

/// The JSON summary `runner_bfs_output` prints, and whether it succeeded
fn runner_bfs(spec: &str, args: &[&str]) -> (bool, Value) {
    let out = runner_bfs_output(spec, args);
    let summary = stdout(&out)
        .lines()
        .last()
        .and_then(|l| serde_json::from_str(l).ok())
        .unwrap_or(Value::Null);
    (out.status.success(), summary)
}

fn runner_counts(v: &Value) -> (u64, u64, u64) {
    (
        v["distinct"].as_u64().expect("distinct"),
        v["generated_all"].as_u64().expect("generated"),
        v["depth"].as_u64().expect("depth"),
    )
}

#[test]
fn symmetry_copies_of_visited_states_pass_unchecked_after_a_spill() {
    // the wrapped state breaks Inv, but its orbit's representative is Init's state, which a
    // run already holds once the search has spilled, so TLC never checks it
    let spec = "tests/specs/SymWrap.tla";
    let (ok, fixed) = runner_bfs(spec, &["--threads", "4", "--slots", "1024"]);
    assert!(ok, "{fixed}");
    assert_eq!(runner_counts(&fixed), (41, 42, 41));
    let mut spilled = 0;
    for ram in ["256", "1K", "4K"] {
        let dir = target().join("symwrap-spill").join(ram);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("spill dir");
        let (ok, v) = runner_bfs(
            spec,
            &[
                "--threads",
                "4",
                "--auto-start",
                "16",
                "--auto-ram",
                ram,
                "--auto-spill-dir",
                dir.to_str().expect("utf-8"),
            ],
        );
        assert!(ok, "--auto-ram {ram}: {v}");
        assert_eq!(runner_counts(&v), (41, 42, 41), "--auto-ram {ram}");
        spilled += usize::from(v["extra"]["auto"]["spilled"] == true);
        assert_eq!(
            std::fs::read_dir(&dir).expect("spill dir").count(),
            0,
            "--auto-ram {ram}"
        );
    }
    assert!(spilled > 0, "no budget spilled");
}

/// 80,000 initial states share one VIEW and no temporal PROPERTY reads them again, so the
/// model lists one initial state, as before Init's order was kept: the run fits a 128 KiB
/// budget and counts each generated state, as TLC does (80,001 generated, 1 distinct)
#[test]
fn initial_states_sharing_a_view_cost_one_state_without_temporal_properties() {
    let (ok, v) = runner_bfs(
        "tests/specs/ViewPressure.tla",
        &["--threads", "1", "--auto-ram", "128K"],
    );
    assert!(ok, "{v}");
    assert_eq!(runner_counts(&v), (1, 80_001, 1), "{v}");
}

#[test]
fn a_register_writing_model_grows_its_table_mid_level_only_within_the_budget() {
    // one state's 1,024 successors overflow a 16-slot table many times over in one expansion:
    // each that finds no room is checked at once and owed to the table, which doubles once
    // the chunk ends. A 2 KiB budget holds the old and doubled table of no more than 64 slots,
    // and a model that writes registers cannot spill, so the run stops at the budget. Its one
    // word is its own key, so by default it keeps a 256-byte dense bitmap, which never fills
    // but keeps the budget too: its frontier of 1,024 states passes it the same way
    for (flags, set) in [
        (&[][..], "the dense bitmap and frontier reached"),
        (&["--no-dense-bitmap"][..], "the 2 KiB memory budget"),
    ] {
        let mut args = vec!["--threads", "1", "--auto-start", "16", "--auto-ram", "2048"];
        args.extend_from_slice(flags);
        let out = runner_bfs_output("tests/specs/RegisterFan.tla", &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{flags:?}: {stderr}");
        assert!(
            stderr.contains(set)
                && stderr.contains("the 2 KiB memory budget")
                && stderr.contains("writes TLC's registers")
                && stderr.contains("so the search stops here"),
            "{flags:?}: {stderr}"
        );
    }
    let out = runner_bfs_output(
        "tests/specs/RegisterFan.tla",
        &[
            "--threads",
            "1",
            "--auto-start",
            "16",
            "--auto-ram",
            "2048",
            "--no-dense-bitmap",
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr
        .lines()
        .filter(|l| l.starts_with("fingerprint table grown to 2^"))
    {
        let k: u32 = line["fingerprint table grown to 2^".len()..]
            .split(' ')
            .next()
            .and_then(|k| k.parse().ok())
            .unwrap_or_else(|| panic!("{line}"));
        // the old table, the doubled one and its rehash all fit the budget
        assert!(3 * (1u64 << (k - 1)) * 8 <= 2048, "{stderr}");
    }
}

/// A dense bitmap keeps the auto-sized run's memory budget: once it and the frontier reach the
/// budget mid-level, its keys go to the spill tier as the fingerprints the table would have held,
/// and the run ends with TLC's counts (8,192 distinct, 262,145 generated, depth 4), as the
/// fingerprint table's run under the same budget does, on one worker and on four
#[test]
fn a_dense_bitmap_spills_within_the_budget_with_tlcs_counts() {
    let spec = "tests/specs/DenseSpill.tla";
    let (ok, v) = runner_bfs(spec, &["--threads", "4"]);
    assert!(ok, "{v}");
    assert_eq!(runner_counts(&v), (8_192, 262_145, 4), "{v}");
    let bits = v["extra"]["dense"]["bits"]
        .as_u64()
        .expect("a dense bitmap");
    assert!(bits <= 15, "{v}");
    for threads in ["1", "4"] {
        for dense in [true, false] {
            let at = format!("--threads {threads} dense {dense}");
            let dir = target().join("dense-spill").join(at.replace(' ', "_"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("spill dir");
            let mut args = vec![
                "--threads",
                threads,
                "--auto-start",
                "16",
                "--auto-ram",
                "16K",
                "--auto-spill-dir",
                dir.to_str().expect("utf-8"),
            ];
            if !dense {
                args.push("--no-dense-bitmap");
            }
            let (ok, v) = runner_bfs(spec, &args);
            assert!(ok, "{at}: {v}");
            assert_eq!(runner_counts(&v), (8_192, 262_145, 4), "{at}: {v}");
            assert_eq!(v["extra"]["auto"]["spilled"], true, "{at}: {v}");
            assert_eq!(v["extra"]["dense"].is_object(), dense, "{at}: {v}");
            assert_eq!(
                std::fs::read_dir(&dir).expect("spill dir").count(),
                0,
                "{at}"
            );
        }
    }
}

/// A level's last parent or worker chunk can take both frontiers past the budget after the
/// level's last mid-level check. The finished level still answers to the budget: a plain model
/// whose two-state level fans out to 4,096 states spills with TLC's counts (4,099 distinct,
/// 8,195 generated, depth 3), past what the packed frontier saves, and a model that writes
/// TLC's registers, whose last state of a level fans out alike, stops. With four workers the
/// dense bitmap meets the plain model's overrun only at the level's end; the table, which must
/// grow, meets the budget earlier, and both visited sets must agree
#[test]
fn a_finished_level_still_keeps_the_memory_budget() {
    for threads in ["1", "4"] {
        for dense in [true, false] {
            let at = format!("--threads {threads} dense {dense}");
            let dir = target().join("level-end-spill").join(at.replace(' ', "_"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("spill dir");
            let mut args = vec![
                "--threads",
                threads,
                "--auto-start",
                "16",
                "--auto-ram",
                "6K",
                "--auto-spill-dir",
                dir.to_str().expect("utf-8"),
            ];
            if !dense {
                args.push("--no-dense-bitmap");
            }
            let (ok, v) = runner_bfs("tests/specs/LevelEndSpill.tla", &args);
            assert!(ok, "{at}: {v}");
            assert_eq!(runner_counts(&v), (4_099, 8_195, 3), "{at}: {v}");
            assert_eq!(v["extra"]["auto"]["spilled"], true, "{at}: {v}");
            assert_eq!(v["extra"]["dense"].is_object(), dense, "{at}: {v}");

            let mut args = vec![
                "--threads",
                threads,
                "--auto-start",
                "16",
                "--auto-ram",
                "6K",
            ];
            if !dense {
                args.push("--no-dense-bitmap");
            }
            let out = runner_bfs_output("tests/specs/LevelEndFan.tla", &args);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{at}: {stderr}");
            assert!(
                stderr.contains("the 6 KiB memory budget")
                    && stderr.contains("writes TLC's registers")
                    && stderr.contains("so the search stops here"),
                "{at}: {stderr}"
            );
        }
    }
}

#[test]
fn a_view_run_stops_at_the_budget_rather_than_spill() {
    // the compact set would check the invariants of states whose view it already holds
    let dir = target().join("view-spill");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let out = runner_bfs_output(
        "specs/regress/ViewHistory.tla",
        &[
            "--threads",
            "4",
            "--auto-start",
            "16",
            "--auto-ram",
            "128",
            "--auto-spill-dir",
            dir.to_str().expect("utf-8"),
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains("a run under the cfg's VIEW cannot move to the compact set and spill"),
        "{stderr}"
    );
    // the hint names warpspec's own flags, not the runner's internal budget flag
    assert!(
        stderr.contains("set a fixed table large enough with --slots")
            && !stderr.contains("--auto-ram"),
        "{stderr}"
    );
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
    // the table it starts with holds the search when the budget does
    let (ok, v) = runner_bfs("specs/regress/ViewHistory.tla", &["--threads", "4"]);
    assert!(ok, "{v}");
    assert_eq!(v["extra"]["auto"]["spilled"], false, "{v}");
}

#[test]
fn a_printing_model_stops_at_the_budget_rather_than_spill_out_of_order() {
    // spilling expands a batch before checking its new states' invariants, which would print
    // Next's PrintT calls ahead of Inv's PrintT calls; both plain and --continue auto-spill
    // must stop at the budget instead. The table asked for takes the whole budget at its
    // smallest, where the model's one-word dense bitmap would fit beside the frontier
    let dir = target().join("print-spill");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let spill = dir.to_str().expect("utf-8");
    for mode in [&[][..], &["--continue"]] {
        let mut args = vec![
            "--threads",
            "1",
            "--auto-start",
            "16",
            "--auto-ram",
            "128",
            "--auto-spill-dir",
            spill,
            "--no-dense-bitmap",
        ];
        args.extend_from_slice(mode);
        let out = runner_bfs_output("tests/specs/SpillPrint.tla", &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{mode:?}: {stderr}");
        assert!(
            stderr.contains("the 128 B memory budget")
                && stderr.contains("Print or PrintT")
                && stderr.contains("so the search stops here"),
            "{mode:?}: {stderr}"
        );
        assert_eq!(
            std::fs::read_dir(&dir).expect("spill dir").count(),
            0,
            "{mode:?}"
        );
    }
}

#[test]
fn check_auto_ram_reaches_the_cpu_search_and_skips_tier0() {
    // `--auto-ram` configures the compiled CPU search's budget (never silently bypassed by tier 0)
    for backend in ["jit", "rustc"] {
        let out = run(&[
            "check",
            "specs/regress/ViewHistory.tla",
            "--cpu-backend",
            backend,
            "--auto-ram",
            "128",
            "--json",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{backend}: {stderr}");
        let v = json(&out);
        assert_eq!(v["result"], "stopped", "{backend}: {v}");
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("a run under the cfg's VIEW cannot move to the compact set and spill"),
            "{backend}: {v}"
        );
    }

    // on a regular spec, --auto-ram reaches the runner and matches TLC's exact counts (5 / 5 / 3)
    for backend in ["jit", "rustc"] {
        let out = run(&[
            "check",
            "tests/specs/SpillPrint.tla",
            "--cpu-backend",
            backend,
            "--threads",
            "2",
            "--auto-ram",
            "16M",
            "--json",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{backend}: {stderr}");
        let v = json(&out);
        assert_eq!(v["result"], "ok", "{backend}: {v}");
        assert_eq!(v["stats"]["distinct"], 5, "{backend}: {v}");
        assert_eq!(v["stats"]["generated"], 5, "{backend}: {v}");
        assert_eq!(v["stats"]["depth"], 3, "{backend}: {v}");
        assert_eq!(
            v["runner"]["extra"]["auto"]["ram_budget"],
            16u64 << 20,
            "{backend}: {v}"
        );

        // with 1 worker and a 128 B budget, SpillPrint must stop at the budget rather than spill
        // out of print order, proving --auto-ram reached the runner. The table asked for takes
        // the whole budget at its smallest, where the model's one-word dense bitmap would fit
        // beside the frontier
        let tight = run(&[
            "check",
            "tests/specs/SpillPrint.tla",
            "--cpu-backend",
            backend,
            "--threads",
            "1",
            "--auto-ram",
            "128",
            "--no-dense-bitmap",
            "--json",
        ]);
        let t_stderr = String::from_utf8_lossy(&tight.stderr);
        assert!(!tight.status.success(), "{backend}: {t_stderr}");
        let tv = json(&tight);
        let msg = tv["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("the 128 B memory budget") && msg.contains("Print or PrintT"),
            "{backend}: {tv}"
        );
    }

    // --auto-ram conflicts with fixed-table / compact / GPU flags
    for bad in [
        &[
            "check",
            "tests/specs/MultiLabel.tla",
            "--auto-ram",
            "1M",
            "--slots",
            "1024",
        ][..],
        &[
            "check",
            "tests/specs/MultiLabel.tla",
            "--auto-ram",
            "1M",
            "--compact",
            "1024",
        ][..],
        &[
            "check",
            "tests/specs/MultiLabel.tla",
            "--auto-ram",
            "1M",
            "--gpu",
        ][..],
    ] {
        let out = run(bad);
        assert!(!out.status.success(), "{bad:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("cannot be used with"), "{bad:?}: {stderr}");
    }
}

/// A `--continue` search that spills keeps where its one failure was raised: the spill tier
/// checks a level's states apart from the states that generated them, so it cannot order two
/// failures in a level, yet the first and only one it meets, `x = 500`'s pruned successor
/// whose `Assert` fails, stays a pruned failure with its state, from which `check` exits 14
/// as TLC 2026.11.28's `-continue` does (500 distinct, 501 generated), under each CPU backend
#[test]
fn a_continued_search_keeps_a_pruned_failure_through_a_spill() {
    let dir = target().join("continue-spill");
    let _ = std::fs::remove_dir_all(&dir);
    let spill = dir.join("spill");
    std::fs::create_dir_all(&spill).expect("spill dir");
    let spill = spill.to_str().expect("utf-8");
    let flags = [
        "--threads",
        "1",
        "--continue",
        "--auto-start",
        "16",
        "--auto-ram",
        "4096",
        "--auto-spill-dir",
        spill,
    ];
    let spec = "tests/specs/ContinueSpill.tla";
    // the JIT, through the runner command line `check` hands it
    let model = dir.join("model.rs");
    let lowered = gen_cmd()
        .arg(repo().join(spec))
        .arg(repo().join("tests/specs/ContinueSpill.cfg"))
        .arg(&model)
        .arg("--emit-lir")
        .arg(dir.join("model.lir"))
        .output()
        .expect("run the generator");
    assert!(
        lowered.status.success(),
        "{}",
        String::from_utf8_lossy(&lowered.stderr)
    );
    let jit = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .arg("__runner")
        .arg("--model")
        .arg(&model)
        .arg("--description")
        .arg(dir.join("model.json"))
        .args([
            "--",
            "gen-cpu-bfs",
            "--installed",
            "--skip-liveness",
            "--no-trace",
        ])
        .args(flags)
        .output()
        .expect("run the zero-rustc runner");
    let rustc = runner_bfs_output(spec, &flags);
    for (backend, out) in [("jit", jit), ("rustc", rustc)] {
        let v: Value = stdout(&out)
            .lines()
            .last()
            .and_then(|l| serde_json::from_str(l).ok())
            .unwrap_or(Value::Null);
        assert_eq!(v["extra"]["auto"]["spilled"], true, "{backend}: {v}");
        assert_eq!(runner_counts(&v), (500, 501, 500), "{backend}: {v}");
        let found = &v["violations"];
        assert_eq!(found.as_array().map(Vec::len), Some(1), "{backend}: {v}");
        let f = &found[0];
        assert_eq!(
            (&f["kind"], &f["name"], &f["states"], &f["depth"]),
            (
                &Value::from("evaluation"),
                &Value::from("Inv"),
                &Value::from(1),
                &Value::from(501)
            ),
            "{backend}: {v}"
        );
        assert_eq!(f["raised_on"], "pruned", "{backend}: {v}");
        assert_eq!(f["pruned_state"]["tla"]["x"], "500", "{backend}: {v}");
        assert_eq!(
            std::fs::read_dir(spill).expect("spill dir").count(),
            0,
            "{backend}"
        );
    }
    // the same report from a search that never spills is TLC's exit 14
    let out = run(&[
        "check",
        spec,
        "--cpu",
        "--threads",
        "1",
        "--continue",
        "--no-trace",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(14), "{v}");
    assert_eq!(counts(&v), (500, 501, 500), "{v}");
}

#[test]
fn a_full_table_checks_a_register_writers_successor_as_next_generates_it() {
    // Init's state and successors 1 to 15 fill 16 slots, so x = 16 finds no room, and x = 17
    // sets the register Inv reads on x = 16: TLC finds Inv false there, as a checked run must,
    // plain, continued or checkpointed
    let spec = "tests/specs/RegisterRoom.tla";
    let dir = target().join("register-room");
    let _ = std::fs::remove_dir_all(&dir);
    let ck = dir.join("ck");
    let ck = ck.to_str().expect("utf-8");
    for mode in [&[][..], &["--continue"], &["--checkpoint", ck]] {
        let mut args = vec!["--threads", "1", "--auto-start", "16"];
        args.extend_from_slice(mode);
        let out = runner_bfs_output(spec, &args);
        let all = format!("{}{}", stdout(&out), String::from_utf8_lossy(&out.stderr));
        assert!(!out.status.success(), "{mode:?}: {all}");
        assert!(
            all.contains("invariant violated: Inv") || all.contains("\"Inv\""),
            "{mode:?}: {all}"
        );
    }
}

#[test]
fn a_search_that_spills_among_inits_states_stops_on_inits_later_error() {
    // Init's x = 0 passes Inv, then its second branch divides by zero, where TLC stops (exit
    // 75): a budget of nothing hands Init's level to the spill tier, checkpointed or not, and
    // the tier must stop there too rather than expand Next and pass
    let spec = "tests/specs/tlc/InitFaultPasses.tla";
    let dir = target().join("init-fault-spill");
    let _ = std::fs::remove_dir_all(&dir);
    let spill = dir.join("spill");
    std::fs::create_dir_all(&spill).expect("spill dir");
    let ck = dir.join("ck");
    let (spill, ck) = (spill.to_str().expect("utf-8"), ck.to_str().expect("utf-8"));
    for mode in [&[][..], &["--checkpoint", ck]] {
        let mut args = vec![
            "--threads",
            "1",
            "--auto-start",
            "16",
            "--auto-ram",
            "0",
            "--auto-spill-dir",
            spill,
        ];
        args.extend_from_slice(mode);
        let out = runner_bfs_output(spec, &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{mode:?}: {stderr}");
        assert!(
            stderr.contains("moving to the compact set and spilling"),
            "{mode:?}: {stderr}"
        );
        assert!(stderr.contains("checker error:"), "{mode:?}: {stderr}");
    }
}

#[test]
fn symmetry_keeps_inits_first_state_of_an_orbit_on_any_thread_count() {
    // Init lists x = a first in each orbit, and only x = b has a second successor
    let spec = "tests/specs/SymInitWide.tla";
    for threads in ["1", "8"] {
        for table in [&[][..], &["--slots", "4096"][..]] {
            let mut args = vec!["--threads", threads];
            args.extend_from_slice(table);
            let (ok, v) = runner_bfs(spec, &args);
            assert!(ok, "{args:?}: {v}");
            assert_eq!(runner_counts(&v), (600, 1800, 1), "{args:?}");
        }
    }
}

#[test]
fn a_full_level_table_checks_only_new_successors() {
    // the level table holds one of the state's two successors, the copy of Init's state
    // that breaks Inv, and a visited state stands for it, so the run stops on the full
    // table alone
    let spec = "tests/specs/SymFan.tla";
    let dir = target().join("symfan-spill");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let spill = |slots| {
        let mut args = vec![
            "--threads",
            "2",
            "--compact",
            "16",
            "--slots",
            slots,
            "--spill",
        ];
        args.extend([dir.to_str().expect("utf-8"), "--spill-ram", "0"]);
        args
    };
    let (ok, v) = runner_bfs(spec, &spill("64"));
    assert!(ok, "{v}");
    assert_eq!(runner_counts(&v), (7, 9, 7));
    let out = runner_bfs_output(spec, &spill("1"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(stderr.contains("checker error: table full"), "{stderr}");
    assert!(!stderr.contains("Inv"), "{stderr}");
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
}

#[test]
fn a_failing_spill_level_never_checks_a_copy_of_a_state_it_reached() {
    // depth 1 breaks Second first and then reaches more states than a batch, the last a
    // SYMMETRY copy of one far back that breaks First; TLC drops the copy and reports Second
    let dir = target().join("withheldcopy-spill");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let out = run(&[
        "check",
        "tests/specs/WithheldCopy.tla",
        "--cpu",
        "--threads",
        "1",
        "--skip-liveness",
        "--compact",
        "16",
        "--slots",
        "1024",
        "--spill",
        dir.to_str().expect("utf-8"),
        "--spill-ram",
        "0",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(v["violation"]["property"], "Second", "{v}");
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(2), "{v}");
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
}

#[test]
fn a_full_table_hands_a_step_property_to_the_liveness_pass() {
    // the plain search checks [][A]_v PROPERTIES, but the liveness pass reports them and takes
    // no --slots, so two slots for three states stop neither run (nor tier 0) as they would a
    // safety check
    for (label, use_tier0) in [("compiled", false), ("tier0", true)] {
        let check = |cfg: &str| {
            let args = [
                "check",
                "tests/specs/StepSlots.tla",
                cfg,
                "--cpu",
                "--slots",
                "2",
                "--json",
            ];
            let out = if use_tier0 {
                tier0(&args)
                    .arg("--no-cache")
                    .output()
                    .expect("run warpspec")
            } else {
                run(&args)
            };
            (out.status.code(), json(&out))
        };
        let (code, v) = check("tests/specs/StepSlots.cfg");
        assert_eq!(code, Some(13), "{label}: {v}");
        assert_eq!(v["violation"]["property"], "StepOK", "{label}: {v}");
        let xs: Vec<u64> = v["trace"]
            .as_array()
            .expect("a trace")
            .iter()
            .map(|s| s["vars"]["x"].as_u64().expect("x"))
            .collect();
        assert_eq!(xs, [0, 1, 2], "{label}: {v}");

        let (code, v) = check("tests/specs/StepSlotsFine.cfg");
        assert_eq!(code, Some(0), "{label}: {v}");
        assert_eq!(v["stats"]["distinct"], 3, "{label}: {v}");
    }
}

#[test]
fn a_step_property_under_symmetry_keeps_the_liveness_pass() {
    // the plain search checks the steps of the state each orbit keeps, which its workers race
    // to insert, so only a model without a SYMMETRY has it check a [][A]_v PROPERTY; the
    // liveness pass keeps the state a one-worker search meets first, as TLC does
    let mode = |spec: &str, cfg: &str| {
        let out = run(&["check", spec, cfg, "--cpu", "--threads", "4", "--json"]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        v["runner"]["mode"].as_str().expect("a mode").to_string()
    };
    assert_eq!(
        mode("tests/specs/StepSlots.tla", "tests/specs/StepSlotsFine.cfg"),
        "cpu"
    );
    assert_eq!(
        mode("specs/regress/SymFactor.tla", "specs/regress/SymFactor.cfg"),
        "cpu-liveness"
    );
}

/// What TLC reports: a pass with (distinct, generated, depth) or a failed invariant, or, for
/// a control run, a search stopped on a full buffer
#[derive(Clone, Copy, Debug)]
enum Verdict {
    Passes((u64, u64, u64)),
    Fails(&'static str),
    Overflows,
}

/// One spec of `compact_and_spill_check_invariants_only_on_new_orbits`
#[derive(Clone, Copy)]
struct OrbitCase {
    spec: &'static str,
    cfg: &'static str,
    /// The flags that bound the CPU's compact search, and the GPU's
    cpu: &'static [&'static str],
    gpu: &'static [&'static str],
    /// The verdict of the exact search, and of the compact and spill searches
    exact: Verdict,
    compact: Verdict,
}

/// The flags that keep one state's five successors from fitting the CPU's compact search
const CPU_TIGHT: &[&str] = &["--slots", "4"];
/// The same for the GPU's: Metal rounds --slots up to 2^18, so its candidate buffer, which
/// --frontier sizes under --compact, holds two states
#[cfg(all(target_os = "macos", feature = "metal"))]
const GPU_TIGHT: &[&str] = &["--frontier", "2"];
#[cfg(not(all(target_os = "macos", feature = "metal")))]
const GPU_TIGHT: &[&str] = &["--slots", "4"];
/// The flags that keep one state's three successors from fitting, with the CPU's states
/// expanded in Init's order, as one TLC worker does
const CPU_TIGHTER: &[&str] = &["--slots", "2", "--threads", "1"];
#[cfg(all(target_os = "macos", feature = "metal"))]
const GPU_TIGHTER: &[&str] = GPU_TIGHT;
#[cfg(not(all(target_os = "macos", feature = "metal")))]
const GPU_TIGHTER: &[&str] = &["--slots", "2"];

/// The compact set and the spill tier forget which member of an orbit they hold, so a search
/// over them checks a successor's invariants only once they have dropped the states they hold:
/// SymWrap's last state is a SYMMETRY copy of Init's that breaks Inv, which TLC never checks.
/// Under SymWrapSpill the compact set has flushed Init's orbit to a file run by then, which
/// the spill tier reads back. A new orbit that breaks an invariant still fails (SymAsymBad),
/// and so does one state whose successors overflow the bounded buffers, on the ones it kept
/// rather than on the full buffer (WideViol), which without the invariant the same flags fill
/// (WideViolTypeOK). Under a SYMMETRY a full buffer that dropped a successor stops the search
/// on the full buffer, since a later copy of it is no new orbit, never on an invariant the
/// copy breaks (OverflowOrbit). The exact search, and the compact and spill searches on the CPU and the
/// GPU (Metal, or CUDA's direct PTX and NVRTC where a device runs it), all give TLC's verdict.
/// With Metal the test is `metal::`'s, which macOS CI runs when the runner has a GPU
#[cfg(not(all(target_os = "macos", feature = "metal")))]
#[test]
fn compact_and_spill_check_invariants_only_on_new_orbits() {
    orbit_checks();
}

/// The body of `compact_and_spill_check_invariants_only_on_new_orbits`
fn orbit_checks() {
    let dir = target().join("compact-sym-defer");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let spill = dir.to_str().expect("utf-8");
    let case = |spec, cfg, (cpu, gpu), exact, compact| OrbitCase {
        spec,
        cfg,
        cpu,
        gpu,
        exact,
        compact,
    };
    let open: (&[&str], &[&str]) = (&[], &[]);
    let tight = (CPU_TIGHT, GPU_TIGHT);
    let tighter = (CPU_TIGHTER, GPU_TIGHTER);
    let cases = [
        case(
            "tests/specs/SymWrap.tla",
            "tests/specs/SymWrap.cfg",
            open,
            Verdict::Passes((41, 42, 41)),
            Verdict::Passes((41, 42, 41)),
        ),
        case(
            "tests/specs/SymWrap.tla",
            "tests/specs/SymWrapSpill.cfg",
            open,
            Verdict::Passes((501, 502, 501)),
            Verdict::Passes((501, 502, 501)),
        ),
        case(
            "tests/specs/SymAsymBad.tla",
            "tests/specs/SymAsymBad.cfg",
            open,
            Verdict::Fails("Inv"),
            Verdict::Fails("Inv"),
        ),
        case(
            "tests/specs/WideViol.tla",
            "tests/specs/WideViol.cfg",
            tight,
            Verdict::Fails("Inv"),
            Verdict::Fails("Inv"),
        ),
        case(
            "tests/specs/WideViol.tla",
            "tests/specs/WideViolTypeOK.cfg",
            tight,
            Verdict::Passes((6, 31, 2)),
            Verdict::Overflows,
        ),
        case(
            "tests/specs/OverflowOrbit.tla",
            "tests/specs/OverflowOrbit.cfg",
            tighter,
            Verdict::Passes((5, 6, 2)),
            Verdict::Overflows,
        ),
    ];
    let compact: &[&str] = &["--compact", "64"];
    let spilled: &[&str] = &["--compact", "64", "--spill", spill, "--spill-ram", "0"];
    let verdict = |what: &str, out: &Output, want: Verdict| {
        let v = json(out);
        match want {
            Verdict::Passes(c) => {
                assert_eq!(out.status.code(), Some(0), "{what}: {v}");
                assert_eq!(counts(&v), c, "{what}: {v}");
            }
            Verdict::Fails(inv) => {
                assert_eq!(out.status.code(), Some(12), "{what}: {v}");
                assert_eq!(v["violation"]["property"], inv, "{what}: {v}");
            }
            Verdict::Overflows => {
                assert_eq!(v["result"], "stopped", "{what}: {v}");
                assert_eq!(v["error"]["kind"], "capacity", "{what}: {v}");
            }
        }
        v
    };
    // SymWrapSpill's wrapped state is dropped by a read of the file run that holds Init's
    // orbit, not by the hot tier
    let read_back = |what: &str, c: &OrbitCase, v: &Value| {
        if c.cfg.ends_with("SymWrapSpill.cfg") {
            let s = &v["runner"]["extra"]["spill"];
            assert!(
                s["file_runs"].as_u64().expect("file runs") > 0,
                "{what}: {v}"
            );
            assert!(
                s["found_in_runs"].as_u64().expect("found in runs") > 0,
                "{what}: {v}"
            );
        }
    };

    for c in &cases {
        let out = run(&["check", c.spec, c.cfg, "--cpu", "--json"]);
        verdict(&format!("{} exact", c.cfg), &out, c.exact);
        let mut args = vec!["check", c.spec, c.cfg, "--cpu", "--json"];
        args.extend(c.cpu);
        args.extend(spilled);
        let what = format!("{args:?}");
        let v = verdict(&what, &run(&args), c.compact);
        read_back(&what, c, &v);
    }

    // the GPU backends this machine runs: Metal, or CUDA's direct PTX and NVRTC
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let backends: Vec<Option<&str>> = vec![None];
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    let backends: Vec<Option<&str>> = match warpspec_cuda::nvrtc::Nvrtc::load() {
        Ok(_) => vec![Some("ptx"), Some("nvrtc")],
        Err(e) => {
            eprintln!("no NVRTC on this machine ({e}): only direct PTX runs");
            vec![Some("ptx")]
        }
    };
    for backend in backends {
        for c in &cases {
            for store in [compact, spilled] {
                let mut args = vec!["check", c.spec, c.cfg, "--gpu", "--no-trace", "--json"];
                args.extend(c.gpu);
                args.extend(store);
                let mut cmd = warpspec(&args);
                if let Some(b) = backend {
                    cmd.env("WARPSPEC_CUDA_BACKEND", b);
                }
                let out = cmd.output().expect("run warpspec");
                let v = json(&out);
                if v["error"]["kind"] == "gpu_unavailable" {
                    eprintln!("skipped: no GPU runs the search here: {v}");
                    return;
                }
                let what = format!("{backend:?} {args:?}");
                let v = verdict(&what, &out, c.compact);
                if store == spilled {
                    read_back(&what, c, &v);
                }
                #[cfg(all(target_os = "macos", feature = "metal"))]
                assert_eq!(v["backend"], "metal", "{v}");
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                assert_eq!(v["backend"], "gpu", "{v}");
            }
        }
    }
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
}
#[cfg(unix)]
#[test]
fn a_level_that_already_failed_writes_no_spill_file() {
    use std::os::unix::process::CommandExt;

    // Init's fifth state breaks Inv in the first chunk, and the table can neither hold the
    // rest of the level nor grow; a spill now would write its runs to a file larger than
    // the process may write, and that error would stand in for the violation
    let spec = "tests/specs/WideInitInv.tla";
    let built = run(&[
        "check",
        spec,
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--build-only",
        "--json",
    ]);
    let v = json(&built);
    let runner = Path::new(v["cache"]["dir"].as_str().expect("a cache dir")).join("runner");
    let dir = target().join("wideinitinv-spill");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("spill dir");
    let mut cmd = Command::new(runner);
    cmd.args([
        "gen-cpu-bfs",
        "--model",
        "user_spec",
        "--skip-liveness",
        "--no-trace",
    ])
    .args([
        "--threads",
        "4",
        "--auto-start",
        "16",
        "--auto-ram",
        "64K",
        "--auto-spill-dir",
    ])
    .arg(&dir);
    // SAFETY: signal and setrlimit are plain system calls, safe between fork and exec
    unsafe {
        cmd.pre_exec(|| {
            // past the limit a write fails with EFBIG rather than killing the process
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            let small = libc::rlimit {
                rlim_cur: 4096,
                rlim_max: 4096,
            };
            libc::setrlimit(libc::RLIMIT_FSIZE, &small);
            Ok(())
        });
    }
    let out = cmd.output().expect("run the runner");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains("checker error: invariant violated: Inv"),
        "{stderr}"
    );
    assert!(!stderr.contains("spilling"), "{stderr}");
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);
}

/// A guard of 1500 conjuncts nests the model's IR 1500 deep, which lowering, compiling,
/// cloning and dropping it recurse through; none of that may run on a main thread, whose
/// stack here is 1 MiB, Windows' default, in the CLI or in the runner, nor may the trace's
/// compile. A main thread doing any of it overflows there, while the CLI's argument parsing,
/// which a debug build gives larger frames, still fits
#[cfg(unix)]
#[test]
fn a_deeply_nested_model_checks_and_traces_on_a_small_main_stack() {
    use std::os::unix::process::CommandExt;

    let dir = tempfile::tempdir().expect("a temporary directory");
    // `% (k + 7) # k + 5` keeps each conjunct runtime-valued, so the generator folds none
    let guard: String = (1..=1500)
        .map(|k| format!("        /\\ (x * {k} + y) % {} # {}\n", k + 7, k + 5))
        .collect();
    let spec = dir.path().join("DeepGuard.tla");
    std::fs::write(
        &spec,
        format!(
            "---- MODULE DeepGuard ----\nEXTENDS Naturals\nVARIABLES x, y\n\
             Init == x = 0 /\\ y = 0\nNext ==\n{guard}        \
             /\\ x' = (x + 1) % 3\n        /\\ y' = (y + x) % 5\n\
             Small == x + y < 3\n====\n"
        ),
    )
    .expect("write the spec");
    std::fs::write(
        dir.path().join("DeepGuard.cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Small\n",
    )
    .expect("write the cfg");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
    cmd.arg("check")
        .arg(&spec)
        .args(["--cpu", "--cpu-backend", "jit", "--threads", "1", "--json"])
        .arg("--cache-dir")
        .arg(dir.path().join("cache"))
        .current_dir(repo());
    // SAFETY: setrlimit is a plain system call, safe between fork and exec
    unsafe {
        cmd.pre_exec(|| {
            // the main thread's stack is RLIMIT_STACK at exec, and the CLI's children
            // inherit it
            let small = libc::rlimit {
                rlim_cur: 1 << 20,
                rlim_max: 1 << 20,
            };
            libc::setrlimit(libc::RLIMIT_STACK, &small);
            Ok(())
        });
    }
    let out = cmd.output().expect("run warpspec");
    let v = json(&out);
    assert_eq!(v["result"], "violation", "{v}");
    assert_eq!(v["violation"]["property"], "Small", "{v}");
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(3), "{v}");
    assert_eq!(
        v["trace"][2]["vars"],
        serde_json::json!({"x": 2, "y": 1}),
        "{v}"
    );
}

#[test]
fn a_level_waiting_on_a_full_table_ends_promptly() {
    // most of the level waits for room in the table, and the states that wait are checked
    // in one pass over it, where probing the nearly full table for each took seconds; the
    // model's word fits a dense bitmap, which never fills, so the table is asked for
    let spec = "tests/specs/FanFill.tla";
    let (ok, v) = runner_bfs(
        spec,
        &[
            "--threads",
            "4",
            "--auto-start",
            "131072",
            "--no-dense-bitmap",
        ],
    );
    assert!(ok, "{v}");
    assert_eq!(runner_counts(&v), (308_224, 615_424, 2));
    assert!(v["extra"]["auto"]["grows"].as_u64() >= Some(1), "{v}");
    let secs = v["seconds"].as_f64().expect("seconds");
    assert!(secs < 5.0, "{secs} s");
}

#[test]
fn lamport_mutex_finds_its_cfg_and_matches_tlc() {
    let out = run(&[
        "check",
        "specs/lamport_mutex/MCLamportMutex.tla",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert!(
        v["cfg"]
            .as_str()
            .expect("cfg")
            .ends_with("specs/lamport_mutex/MCLamportMutex.cfg"),
        "{v}"
    );
    assert_eq!(counts(&v), (724_274, 2_729_079, 61));
}

/// The drivers parse their command line in warpspec's own process as a runner process does: a
/// usage error is the run's error, with clap's message, rather than an exit of warpspec with
/// its output still captured
#[test]
fn a_runner_usage_error_reports_alike_in_process_and_isolated() {
    let args = [
        "check",
        "tests/specs/Jugs.tla",
        "--cpu",
        "--json",
        "--compact",
        "16",
        "--spill=-spill",
    ];
    let mut got = Vec::new();
    for isolate in [false, true] {
        let mut cmd = warpspec(&args);
        if isolate {
            cmd.env("WARPSPEC_ISOLATE_RUNNER", "1");
        } else {
            cmd.env_remove("WARPSPEC_ISOLATE_RUNNER");
        }
        let out = cmd.output().expect("run warpspec");
        let v = json(&out);
        assert_eq!(v["result"], "stopped", "isolate {isolate}: {v}");
        assert_eq!(v["error"]["kind"], "runner", "isolate {isolate}: {v}");
        let message = v["error"]["message"].as_str().expect("a message");
        assert!(
            message.contains("unexpected argument '-s' found"),
            "isolate {isolate}: {v}"
        );
        got.push((out.status.code(), v["error"].clone()));
    }
    assert_eq!(got[0], got[1]);
}

/// A state dump past the file size limit stops the run with a report, in process as in a
/// runner child: the signal the write raises must not kill `warpspec` before it prints
#[cfg(unix)]
#[test]
fn a_dump_past_the_file_size_limit_still_reports_alike_in_process_and_isolated() {
    use std::os::unix::process::CommandExt;

    let dir = tempfile::tempdir().expect("a temporary directory");
    // 10,000 states, whose dump runs to about 200 KB
    let spec = dir.path().join("Count.tla");
    std::fs::write(
        &spec,
        "---- MODULE Count ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n\
         Next == x' = (x + 1) % 10000\nTypeOK == x \\in 0..9999\n====\n",
    )
    .expect("write the spec");
    std::fs::write(
        dir.path().join("Count.cfg"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
    )
    .expect("write the cfg");
    let dump = dir.path().join("states.dump");
    let (spec, dump_arg) = (spec.to_str().expect("utf-8"), dump.to_str().expect("utf-8"));
    // the model and its code are cached first, so the limited runs write only the dump
    let warm = run(&["check", spec, "--cpu", "--json", "--build-only"]);
    assert_eq!(warm.status.code(), Some(0), "{}", stdout(&warm));
    let args = ["check", spec, "--cpu", "--json", "--dump-states", dump_arg];
    let mut got = Vec::new();
    for isolate in [false, true] {
        let _ = std::fs::remove_file(&dump);
        let mut cmd = warpspec(&args);
        if isolate {
            cmd.env("WARPSPEC_ISOLATE_RUNNER", "1");
        } else {
            cmd.env_remove("WARPSPEC_ISOLATE_RUNNER");
        }
        // SAFETY: setrlimit is a plain system call, safe between fork and exec
        unsafe {
            cmd.pre_exec(|| {
                let limit = libc::rlimit {
                    rlim_cur: 64 << 10,
                    rlim_max: 64 << 10,
                };
                libc::setrlimit(libc::RLIMIT_FSIZE, &limit);
                Ok(())
            });
        }
        let out = cmd.output().expect("run warpspec");
        let v = json(&out);
        assert_eq!(v["result"], "stopped", "isolate {isolate}: {v}");
        assert_eq!(v["error"]["kind"], "runner", "isolate {isolate}: {v}");
        got.push((out.status.code(), v["result"].clone()));
    }
    assert_eq!(got[0], got[1]);
}

/// The drivers running in `warpspec` see the `RUST_LIB_BACKTRACE=0` a runner child gets, so
/// the report a search stops on resolves no backtrace when `RUST_BACKTRACE` is set, which in
/// a debug build takes most of a second and longer on a loaded machine
#[cfg(unix)]
#[test]
fn a_violation_in_process_costs_no_backtrace_under_rust_backtrace() {
    let spec = "tests/specs/Jugs.tla";
    let warm = run(&["check", spec, "--cpu", "--json", "--build-only"]);
    assert_eq!(warm.status.code(), Some(0), "{}", stdout(&warm));
    let run_s = |backtrace: &str| {
        let out = warpspec(&["check", spec, "--cpu", "--json"])
            .env_remove("WARPSPEC_ISOLATE_RUNNER")
            .env_remove("RUST_LIB_BACKTRACE")
            .env("RUST_BACKTRACE", backtrace)
            .output()
            .expect("run warpspec");
        let v = json(&out);
        assert_eq!(v["result"], "violation", "RUST_BACKTRACE={backtrace}: {v}");
        v["timings"]["run_s"].as_f64().expect("run_s")
    };
    let (quiet, asked) = (run_s("0"), run_s("1"));
    assert!(
        asked < quiet + 0.4,
        "run {asked:.3} s with RUST_BACKTRACE=1, {quiet:.3} s without"
    );
}

#[test]
fn invariant_violation_exits_12_and_names_the_invariant() {
    let json_run = run(&["check", "tests/specs/Jugs.tla", "--cpu", "--json"]);
    assert_eq!(json_run.status.code(), Some(12));
    let v = json(&json_run);
    assert_eq!(v["result"], "violation");
    assert_eq!(v["exit_code"], 12);
    assert_eq!(v["violation"]["property"], "NotSolved");
    assert!(v["stats"].is_null());
    // the report has these fields only when --coverage, the dumps and the trace dumps ask
    // for them
    for key in [
        "coverage",
        "coverage_constraint_pruned",
        "dump_dot",
        "dump_states",
        "trace_dumps",
    ] {
        assert!(v.get(key).is_none(), "{key} in {v}");
    }

    let human = run(&["check", "tests/specs/Jugs.tla", "--cpu"]);
    assert_eq!(human.status.code(), Some(12));
    assert!(
        stdout(&human).contains("Error: Invariant NotSolved is violated."),
        "{}",
        stdout(&human)
    );
}

#[test]
fn one_levels_failures_weigh_alike_in_every_search() {
    // the level after x = 1 holds a kept x = 3, a pruned x = 4 and the deadlock at x = 2.
    // With no deadlock check TLC stops on Inv at the pruned x = 4 (LevelFailures.cfg), and on
    // Early at the kept x = 3 before Late at x = 4 (LevelFailuresOrder.cfg). With deadlock
    // checking on, TLC still stops on Inv at x = 4 first (LevelFailuresDead.cfg), because its
    // queue expands x = 1 before x = 2, and every search mode must agree with TLC
    let dir = target().join("spill-level-failures");
    std::fs::create_dir_all(&dir).expect("spill dir");
    let spill = dir.to_str().expect("utf-8");
    for (cfg, name, trace) in [
        ("LevelFailures.cfg", "Inv", &["0", "1", "4"][..]),
        ("LevelFailuresOrder.cfg", "Early", &["0", "1", "3"][..]),
        ("LevelFailuresDead.cfg", "Inv", &["0", "1", "4"][..]),
    ] {
        let cfg = format!("tests/specs/{cfg}");
        for mode in [
            &[][..],
            &["--compact", "1024"][..],
            &["--compact", "1024", "--spill", spill][..],
        ] {
            let args = [
                &[
                    "check",
                    "tests/specs/LevelFailures.tla",
                    &cfg,
                    "--cpu",
                    "--json",
                ][..],
                mode,
            ]
            .concat();
            let out = run(&args);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{args:?}: {v}");
            assert_eq!(v["violation"]["property"], name, "{args:?}: {v}");
            let xs: Vec<&str> = v["trace"]
                .as_array()
                .expect("a trace")
                .iter()
                .map(|s| s["tla"]["x"].as_str().expect("x"))
                .collect();
            assert_eq!(xs, trace, "{args:?}: {v}");
        }
    }
}

#[test]
fn a_full_table_or_another_worker_keeps_the_levels_invariant() {
    // a level's failed invariant wins over a full level table, at Init (a kept or a pruned
    // state) and after it, and its deadlock over an invariant another worker found failed, in
    // every search, as the plain search on one worker weighs them. TLC agrees on all five: on
    // WorkerFailures it stops on the deadlock at x = 0, the first state it expands
    let dir = target().join("spill-full-table");
    std::fs::create_dir_all(&dir).expect("spill dir");
    let spill = dir.to_str().expect("utf-8");
    let tiny = &["--slots", "2", "--threads", "1"][..];
    for (spec, cfg, name, trace, extra, runs) in [
        ("FullInit", "FullInitKept", "Kept", &["0"][..], tiny, 1),
        ("FullInit", "FullInitPruned", "Pruned", &["3"][..], tiny, 1),
        ("FullSpan", "FullSpan", "Inv", &["0", "1"][..], tiny, 1),
        ("LaterSpan", "LaterSpan", "Inv", &["1", "5"][..], tiny, 1),
        // the workers race for chunks, so a few runs give the deadlocks a chance to land first
        (
            "WorkerFailures",
            "WorkerFailures",
            "deadlock",
            &["0"][..],
            &["--threads", "8"][..],
            4,
        ),
    ] {
        let (spec, cfg) = (
            format!("tests/specs/{spec}.tla"),
            format!("tests/specs/{cfg}.cfg"),
        );
        for mode in [
            &[][..],
            &["--compact", "4096"][..],
            &["--compact", "4096", "--spill", spill][..],
        ] {
            let args = [&["check", &spec, &cfg, "--cpu", "--json"][..], extra, mode].concat();
            for _ in 0..runs {
                let out = run(&args);
                let v = json(&out);
                if name == "deadlock" {
                    assert_eq!(out.status.code(), Some(11), "{args:?}: {v}");
                    assert_eq!(v["result"], "deadlock", "{args:?}: {v}");
                } else {
                    assert_eq!(out.status.code(), Some(12), "{args:?}: {v}");
                    assert_eq!(v["violation"]["property"], name, "{args:?}: {v}");
                }
                let xs: Vec<&str> = v["trace"]
                    .as_array()
                    .expect("a trace")
                    .iter()
                    .map(|s| s["tla"]["x"].as_str().expect("x"))
                    .collect();
                assert_eq!(xs, trace, "{args:?}: {v}");
            }
        }
    }

    // past an overflow the spill search checks, in a fresh table, successors the others' full
    // table never took, and fails another invariant there (Preferred at x = 7), but the level's
    // first failure in TLC's order names the verdict in every search (TLC: EarlierSeen)
    let (spec, cfg) = ("tests/specs/LaterKept.tla", "tests/specs/LaterKept.cfg");
    let small = ["--slots", "4", "--threads", "1"];
    for mode in [
        &[][..],
        &["--compact", "4096"][..],
        &["--compact", "4096", "--spill", spill][..],
    ] {
        let (name, trace) = ("EarlierSeen", ["0", "2"]);
        let args = [&["check", spec, cfg, "--cpu", "--json"][..], &small, mode].concat();
        let out = run(&args);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{args:?}: {v}");
        assert_eq!(v["violation"]["property"], name, "{args:?}: {v}");
        let xs: Vec<&str> = v["trace"]
            .as_array()
            .expect("a trace")
            .iter()
            .map(|s| s["tla"]["x"].as_str().expect("x"))
            .collect();
        assert_eq!(xs, trace, "{args:?}: {v}");
    }
}

#[test]
fn deadlock_exits_11() {
    let out = run(&["check", "tests/specs/Countdown.tla", "--cpu", "--json"]);
    assert_eq!(out.status.code(), Some(11));
    assert_eq!(json(&out)["result"], "deadlock");

    let human = run(&["check", "tests/specs/Countdown.tla", "--cpu"]);
    assert_eq!(human.status.code(), Some(11));
    assert!(stdout(&human).contains("Error: Deadlock reached."));
}

/// A runtime tree pruned of its completion marker, as a CI cache's cleanup of `target/`
/// leaves it, is replaced safely even when concurrent checks race on the same pruned cache
#[test]
fn a_pruned_runtime_tree_is_rewritten() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let check = |spec: &str, backend: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
        cmd.env("WARPSPEC_TIER0", "off");
        cmd.args(["check", spec, "--cpu", "--cpu-backend", backend, "--json"])
            .arg("--cache-dir")
            .arg(cache.path())
            .current_dir(repo());
        json(&cmd.output().expect("run warpspec"))
    };

    // only a rustc build reads the tree, so a JIT check never writes it
    let jit = check("tests/specs/Jugs.tla", "jit");
    assert_eq!(jit["result"], "violation", "{jit}");
    assert!(!cache.path().join("v1/runtime").exists());

    // another spec builds the tree, so the racing Jugs checks below each build a runner
    let first = check("tests/specs/Countdown.tla", "rustc");
    assert_eq!(first["result"], "deadlock", "{first}");
    let trees: Vec<PathBuf> = std::fs::read_dir(cache.path().join("v1/runtime"))
        .expect("a runtime directory")
        .map(|e| e.expect("an entry").path())
        .collect();
    assert_eq!(trees.len(), 1, "{trees:?}");
    let tree = &trees[0];
    std::fs::remove_file(tree.join(".complete")).expect("the marker");
    std::fs::remove_dir_all(tree.join("host")).expect("the host sources");

    // four concurrent rustc checks race on the pruned tree: each invokes cargo against
    // runtime/<hash>/host, so a second process moving the first's tree aside would fail cargo
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let barrier = barrier.clone();
            let cache_dir = cache.path().to_path_buf();
            std::thread::spawn(move || {
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
                cmd.env("WARPSPEC_TIER0", "off");
                cmd.args([
                    "check",
                    "tests/specs/Jugs.tla",
                    "--cpu",
                    "--cpu-backend",
                    "rustc",
                    "--json",
                ])
                .arg("--cache-dir")
                .arg(&cache_dir)
                .current_dir(repo());
                barrier.wait();
                json(&cmd.output().expect("run warpspec"))
            })
        })
        .collect();
    for handle in handles {
        let v = handle.join().expect("worker panicked");
        assert_eq!(v["result"], "violation", "{v}");
    }
    assert!(tree.join(".complete").is_file());
    assert!(tree.join("host/Cargo.toml").is_file());
}

/// Bag keys holding a token whose q each pass adds a count to, with no TypeOK, settle at the
/// integer room rather than widen every generation round until the round limit, and the model
/// matches TLC's counts; a room of 3 keeps the model small
#[test]
fn bag_keys_built_by_arithmetic_settle_and_match_tlc() {
    let out = run(&[
        "check",
        "specs/regress/MapBagArith.tla",
        "specs/regress/MapBagArith.cfg",
        "--cpu",
        "--json",
        "--int-bits",
        "2",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(counts(&v), (36, 85, 9));
}

/// A set that creeps past its integer room is still held there when an unrelated variable
/// holds the values it creeps through, a finite set that creeps once widens, so a violation
/// past a widened invariant bound is reported rather than an overflow, and a copy of another
/// variable's members widens past the room however it is reached
#[test]
fn room_holds_only_what_creeps_on_and_matches_tlc() {
    // TLC's distinct states, states generated and depth, or the invariant it reports violated
    // with the trace's length
    for (spec, cfg, bits, want) in [
        ("SetUnrelated", "SetUnrelated", "1", Ok((2, 4, 1))),
        ("MapBagUnrelated", "MapBagUnrelated", "2", Ok((36, 85, 9))),
        ("WideHeld", "WideHeld", "2", Err(("TypeOK", 2))),
        ("CopyEnumSet", "CopyEnumSet", "2", Ok((5, 6, 5))),
        ("CopyEnumSet", "CopyEnumViolation", "2", Err(("Inv", 3))),
        ("CopySelect", "CopySelect", "2", Ok((24, 32, 5))),
    ] {
        let tla = format!("specs/regress/{spec}.tla");
        let cfg = format!("specs/regress/{cfg}.cfg");
        let out = run(&[
            "check",
            &tla,
            &cfg,
            "--cpu",
            "--threads",
            "1",
            "--json",
            "--int-bits",
            bits,
        ]);
        let v = json(&out);
        match want {
            Ok(want) => {
                assert_eq!(out.status.code(), Some(0), "{cfg}: {v}");
                assert_eq!(counts(&v), want, "{cfg}: {v}");
            }
            Err((name, len)) => {
                assert_eq!(out.status.code(), Some(12), "{cfg}: {v}");
                assert_eq!(v["violation"]["property"], name, "{cfg}: {v}");
                assert_eq!(v["trace"].as_array().map(Vec::len), Some(len), "{cfg}: {v}");
            }
        }
    }
}

#[test]
fn sparse_set_past_its_capacity_stops_and_its_bound_matches_tlc() {
    let spec = "tests/specs/SparseOverflow.tla";
    for backend in ["jit", "rustc"] {
        // TLC accepts this spec; with no Cardinality bound the set starts at 16 members, so with
        // auto-widening off the 17th must stop the run rather than vanish from the state
        let out = run(&[
            "check",
            spec,
            "tests/specs/SparseOverflow.cfg",
            "--cpu",
            "--cpu-backend",
            backend,
            "--no-auto-widen",
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(1), "{backend}");
        let v = json(&out);
        assert_eq!(v["error"]["kind"], "encoding_overflow", "{backend}: {v}");
        assert!(v["stats"].is_null(), "{backend}: {v}");
        assert!(
            v["error"]["hint"]
                .as_str()
                .unwrap()
                .contains("Cardinality(s) <= k"),
            "{backend}: {v}"
        );
        assert_eq!(
            v["notes"][0],
            "s: no Cardinality bound; encoded up to 16 members (overflow is detected)",
            "{backend}"
        );

        // With auto-widening on, --set-cap widens past 16 and finishes with TLC's exact counts
        let widened = json(&run(&[
            "check",
            spec,
            "tests/specs/SparseOverflow.cfg",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]));
        assert_eq!(widened["result"], "ok", "{backend}: {widened}");
        assert_eq!(widened["cpu_backend"], backend, "{widened}");
        assert_eq!(counts(&widened), (131_072, 131_072, 18), "{backend}");
        assert!(
            widened["auto_widen"]["steps"]
                .as_array()
                .is_some_and(|s| !s.is_empty()),
            "{backend}: {widened}"
        );

        // TLC 2026.11.28, one worker: 131072 generated, 131072 distinct, depth 18
        let bounded = json(&run(&[
            "check",
            spec,
            "tests/specs/SparseOverflowBounded.cfg",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]));
        assert_eq!(bounded["result"], "ok", "{backend}: {bounded}");
        assert_eq!(bounded["cpu_backend"], backend, "{bounded}");
        assert_eq!(counts(&bounded), (131_072, 131_072, 18), "{backend}");
    }
}

/// A set member's unbounded integer field, `sv : Nat` in SparseNatFieldOverflow's TypeOK, is
/// packed in `--int-bits` bits as an unbounded scalar is: TLC counts sv to 40, past the 31 that
/// 5 bits hold, so without widening the run must stop with an encoding overflow rather than
/// wrap sv to 0, and widened, by `warpspec check` itself or by `--int-bits 6`, it reaches
/// TLC's counts
#[test]
fn a_set_members_unbounded_field_overflows_rather_than_wraps() {
    let (spec, cfg, result, want) = regress_verdict("SparseNatFieldOverflow");
    assert_eq!(result, "success");
    for backend in ["jit", "rustc"] {
        let check = |extra: &[&str]| {
            let mut args = vec![
                "check",
                spec.as_str(),
                cfg.as_str(),
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ];
            args.extend_from_slice(extra);
            let out = run(&args);
            let v = json(&out);
            (out.status.code(), v)
        };
        let (code, v) = check(&["--no-auto-widen"]);
        assert_eq!(code, Some(1), "{backend}: {v}");
        assert_eq!(v["error"]["kind"], "encoding_overflow", "{backend}: {v}");
        assert!(v["stats"].is_null(), "{backend}: {v}");
        assert_eq!(
            v["notes"][0], "msgs{_}.sv: no upper bound; encoded up to 31 (overflow is detected)",
            "{backend}"
        );
        for extra in [&[][..], &["--int-bits", "6", "--no-auto-widen"]] {
            let (code, v) = check(extra);
            assert_eq!(code, Some(0), "{backend} {extra:?}: {v}");
            assert_eq!(v["cpu_backend"], backend, "{v}");
            assert_eq!(Some(counts(&v)), want, "{backend} {extra:?}: {v}");
        }
    }
    // tier 0 default cold check agrees with TLC too
    let out = run(&["check", &spec, &cfg, "--cpu", "--json"]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "auto: {v}");
    assert_eq!(Some(counts(&v)), want, "auto: {v}");
}

/// A union stored into a sparse set of a narrower member type rekeys its operands into the
/// set's type, and still stops the run as an encoding overflow where TLC finds TypeOK violated:
/// past the set's slots, or with a record the type cannot hold. A union the variable's type
/// does not list matches TLC's counts (specs/regress/SparseStoreWide.tla)
#[test]
fn sparse_store_of_a_wider_union_matches_tlc_or_overflows() {
    for backend in ["jit", "rustc"] {
        let (spec, cfg, result, want) = regress_verdict("SparseStoreWide");
        let check = |spec: &str, cfg: &str| {
            let out = run(&[
                "check",
                spec,
                cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ]);
            let v = json(&out);
            (out, v)
        };
        let (out, v) = check(&spec, &cfg);
        assert!(
            !v["notes"].to_string().contains("held as handles"),
            "{backend}: {v}"
        );
        assert_tlc_verdict(backend, &out, &v, &result, want);
        for cfg in ["SparseStoreOverflow", "SparseStoreOutside"] {
            let (out, v) = check(
                "tests/specs/SparseStoreOverflow.tla",
                &format!("tests/specs/{cfg}.cfg"),
            );
            assert_eq!(out.status.code(), Some(1), "{cfg} {backend}: {v}");
            assert_eq!(
                v["error"]["kind"], "encoding_overflow",
                "{cfg} {backend}: {v}"
            );
        }
    }
}

/// Sparse sets of records take the sets an action builds for them as TLC's sets do and stay
/// sparse, rather than falling back to the interned arena: each fixture's counts are TLC's
/// (specs/regress/manifest.json) on each CPU backend and storage mode
#[test]
fn sparse_fixtures_stay_sparse_and_match_tlc() {
    // `IF c THEN {[...]} ELSE {}` over records too many to list, in \cup, \, UNION and IF
    const MODULES: &[&str] = &["SparseGuardedCup", "SparseNatField", "SparseStoreWide"];
    for name in MODULES {
        let (spec, cfg, result, want) = regress_verdict(name);
        for backend in ["auto", "jit", "rustc"] {
            let out = run(&[
                "check",
                &spec,
                &cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ]);
            let v = json(&out);
            let tag = format!("{name} {backend}");
            assert!(
                !v["notes"].to_string().contains("held as handles"),
                "{tag}: {v}"
            );
            assert_tlc_verdict(&tag, &out, &v, &result, want);
        }
        // compact and spill storage modes on JIT agree too
        let spill = tempfile::tempdir().expect("spill dir");
        for (mode, extra) in [
            ("compact", vec!["--compact", "4096"]),
            (
                "spill",
                vec![
                    "--compact",
                    "4096",
                    "--spill",
                    spill.path().to_str().expect("utf-8"),
                    "--spill-ram",
                    "16M",
                ],
            ),
        ] {
            let mut args = vec![
                "check",
                &spec,
                &cfg,
                "--cpu",
                "--cpu-backend",
                "jit",
                "--json",
            ];
            args.extend_from_slice(&extra);
            let out = run(&args);
            let v = json(&out);
            assert_tlc_verdict(&format!("{name} {mode}"), &out, &v, &result, want);
        }
    }
}

/// A CONSTRAINT bound on a sparse set's size leaves room for one member more; a successor
/// past even that is checked against the invariants on the values its action built, all its
/// members kept, and then pruned, as TLC does. The JIT checks those pruned states as the rustc
/// runner does
#[test]
fn sparse_set_past_its_constraint_room_is_checked_then_pruned() {
    let check = |cfg: &str, backend: &str| {
        let out = run(&[
            "check",
            "tests/specs/SparseConstraintJump.tla",
            cfg,
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        (out.status.code(), v)
    };
    for backend in ["jit", "rustc"] {
        // TLC: no error, 2 states generated, 1 distinct
        let (code, v) = check("tests/specs/SparseConstraintJump.cfg", backend);
        assert_eq!(code, Some(0), "{backend}: {v}");
        assert_eq!(v["stats"]["distinct"], 1, "{backend}: {v}");
        assert_eq!(v["stats"]["generated"], 2, "{backend}: {v}");
        // TLC: Small is violated by the pruned {1, 2, 3}, all three members counted
        let (code, v) = check("tests/specs/SparseConstraintJumpSmall.cfg", backend);
        assert_eq!(code, Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Small", "{backend}: {v}");
    }
}

/// A counterexample through sparse sets of records with set fields prints the same states
/// whichever backend decodes them
#[test]
fn sparse_trace_decodes_alike_on_every_cpu_backend() {
    let traces: Vec<Value> = ["jit", "rustc"]
        .into_iter()
        .map(|backend| {
            let v = json(&run(&[
                "check",
                "specs/regress/SparseNested.tla",
                "specs/regress/SparseNestedTrace.cfg",
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ]));
            assert_eq!(v["result"], "violation", "{backend}: {v}");
            assert_eq!(v["cpu_backend"], backend, "{v}");
            v["trace"].clone()
        })
        .collect();
    let states = traces[0].as_array().expect("a trace");
    assert_eq!(states.len(), 2, "{}", traces[0]);
    assert!(traces[0].to_string().contains("<<"), "{}", traces[0]);
    assert_eq!(traces[1], traces[0], "rustc");
}

#[test]
fn false_assumption_exits_10() {
    let out = run(&[
        "check",
        "specs/regress/ParamAssume.tla",
        "specs/regress/ParamAssumeFalse.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(10));
    let v = json(&out);
    assert_eq!(v["result"], "error");
    assert_eq!(v["error"]["kind"], "assumption");
    // TLC's words, byte for byte
    assert_eq!(
        v["error"]["message"],
        "Error: Assumption line 8, col 8 to line 8, col 58 of module ParamAssume is false."
    );
}

/// Modules after the root in its file, nested instance paths, a nested module instantiated
/// with its variables as parameters or under an explicit WITH, operator constants substituted
/// by a LAMBDA and passed on, a spec with only ASSUMEs, SubSeq of a function on 1..n, and a
/// subset of a filter over Nat, each against TLC's counts and exit codes
#[test]
fn nested_modules_instances_and_assumption_only_specs_match_tlc() {
    for (spec, cfg, want) in [
        ("NestFwd", "NestFwd", (13, 30, 5)),
        ("NestParam", "NestParam", (35, 59, 8)),
        ("AssumeOnly", "AssumeOnly", (0, 0, 0)),
        ("SubSeqFun", "SubSeqFun", (64, 96, 2)),
        ("SubSeqConst", "SubSeqConst", (7, 11, 2)),
        ("ParamPassOp", "ParamPassOp", (3, 3, 3)),
        ("ParamVarWith", "ParamVarWith", (4, 4, 4)),
        ("SubsetLazy", "SubsetLazy", (2, 4, 1)),
        ("SubsetNested", "SubsetNested", (2, 4, 1)),
        ("AssumeLazy", "AssumeLazy", (0, 0, 0)),
    ] {
        let out = run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{cfg}.cfg"),
            "--cpu",
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(0), "{spec}: {}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["result"], "ok", "{spec}");
        assert_eq!(counts(&v), want, "{spec}");
    }
    let out = run(&[
        "check",
        "specs/regress/AssumeOnly.tla",
        "specs/regress/AssumeOnlyFalse.cfg",
        "--cpu",
    ]);
    assert_eq!(out.status.code(), Some(10));
    assert!(
        stdout(&out).contains(
            "Error: Assumption line 7, col 8 to line 7, col 46 of module AssumeOnly is false."
        ),
        "{}",
        stdout(&out)
    );
    // TLC evaluates the set a filter ranges over though the subset tested is empty, builds a
    // filter over a set it can list, and stops on an ASSUME it fails to evaluate in a spec
    // with behaviors too, so none of these passes
    for (spec, want) in [
        ("AssumeBase", "division by zero in 1 \\div 0"),
        ("AssumeFilter", "division by zero in 1 \\div 0"),
        ("AssumeNext", "division by zero in 1 \\div 0"),
        (
            "AssumeAssert",
            "evaluating it fails (a false Assert or an evaluation error)",
        ),
        ("AssumeNonBool", "its value 42 is not a Boolean"),
    ] {
        let out = run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{spec}.cfg"),
            "--cpu",
        ]);
        assert_eq!(out.status.code(), Some(10), "{spec}: {}", stdout(&out));
        assert!(stdout(&out).contains(want), "{spec}: {}", stdout(&out));
    }
    // TLC computes Bitwise's shiftR in Java through a named instance, also of a module that
    // instantiates Bitwise without a name, which the generator does not, so the check is
    // refused rather than pass without the ASSUME or report a failure TLC decides
    for spec in ["QualWrapper", "QualNative"] {
        let out = run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{spec}.cfg"),
            "--cpu",
        ]);
        let text = stdout(&out);
        assert_eq!(out.status.code(), Some(1), "{spec}: {text}");
        assert!(
            text.contains("unsupported: the generator cannot evaluate the ASSUME")
                && text.contains("Bitwise!shiftR is computed by TLC in Java, which the generator reproduces only for the operator in scope unqualified, not through a named instance"),
            "{spec}: {text}"
        );
    }
    // the set a filter over Nat ranges over is evaluated though no element is tested
    let out = run(&[
        "check",
        "specs/regress/SubsetBaseCheck.tla",
        "specs/regress/SubsetBaseCheck.cfg",
        "--cpu",
    ]);
    assert_ne!(out.status.code(), Some(0), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("Error: Evaluating invariant Inv failed on an initial state."),
        "{}",
        stdout(&out)
    );
}

/// Generator gaps found against TLC, each now checked as TLC checks it: IF over a singleton
/// literal set, unions of runtime records, Init values of differing shapes, Init's evaluation
/// errors, `[j \in 1..n |-> e]` past a word, `<-` with a built-in constant, a PROPERTY or
/// INVARIANT that is a constant, EXCEPT and SelectSeq over empty or enum-typed functions,
/// `:>` and `@@` with runtime keys, set operations mixing model values with integers, Bags'
/// IsABag as TLC's Java computes it, on records and functions over runtime sets too, ENABLED
/// of an operator argument or a LET in an instance, sequences of tuples checked by index, a
/// SPECIFICATION over no variables, without Init or that is a constant, a function over a
/// domain Next has not widened yet applied to a runtime value, a cfg `<-` of a defined
/// INVARIANT or PROPERTY, an invariant that is no Boolean or fails on an initial state, even one
/// a CONSTRAINT prunes, and `\o` of sequences whose joined elements need a wider word. The
/// verdict and a pass's counts are TLC's, read from specs/regress/manifest.json, whose TLC
/// logs are under results/tlc/regress
#[test]
fn generator_parity_fixtures_match_tlc() {
    const MODULES: &[&str] = &[
        "IfRecordSingleton",
        "IfIntSingleton",
        "GrowFixpoint",
        "SetMapImages",
        "UnionOverflow",
        "ShapeTupLonger",
        "ShapeTupShorter",
        "ShapeTupBool",
        "ShapeTupEmpty",
        "ShapeRecFields",
        "ShapeTupAppend",
        "InitTailEmpty",
        "InitAssertFails",
        "HeadTailUnreached",
        "FuncLitWide",
        "FuncLitRuntimeN",
        "FuncLitRuntimeTyped",
        "SubstFalse",
        "SubstFalseUnused",
        "SubstBuiltin",
        "PropConst",
        "PropConstFalse",
        "InvConstFalse",
        "EmptyExcept",
        "EmptySelect",
        "SelectSeqTuple",
        "EmptyEnumOps",
        "EnumSelect",
        "FunMerge",
        "FunMergeOver",
        "SetMinusModel",
        "ConcatEnum",
        "BagsOverride",
        "EnabledInstanceArg",
        "EnabledInstanceTlc",
        "SeqTupleInv",
        "StatelessInit",
        "StatelessSpec",
        "SpecWithoutInit",
        "EmptyDomainApply",
        "EnabledLetScope",
        "CfgConstOverride",
        "CfgInvUndefined",
        "ConcatWidenWord",
        "SelectorFn",
        "SelectorLambda",
        "SelectorChain",
        "SelectorBadChain",
        "StatelessProperty",
        "BagNonFunction",
        "BagValue",
        "InvNotBoolean",
        "ConstPropError",
        "InitInvariantError",
        "CfgOverrideDefined",
        "StatelessSpecValue",
        "StatelessSpecError",
        "StatelessSpecDiv",
        "ConcatCutCap",
        "ConcatTwoPacked",
        "BagRuntime",
        "BagSparse",
        "BagVarRecord",
        "VarRecordDomain",
        "SparseNatField",
        "NatSubsetKey",
        "NatSubsetVariant",
        "InvRuntimeNotBoolean",
        "InitPrunedInvError",
        "SparseBitsetUnion",
        "SparseUnionNewBitset",
    ];
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(repo().join("specs/regress/manifest.json")).expect("manifest"),
    )
    .expect("manifest json");
    let mut models = Vec::new();
    for m in MODULES {
        let path = format!("specs/regress/{m}.tla");
        let entry = manifest["modules"]
            .as_array()
            .expect("modules")
            .iter()
            .find(|e| e["path"] == path.as_str())
            .unwrap_or_else(|| panic!("{path} is in the manifest"));
        for model in entry["models"].as_array().expect("models") {
            models.push((path.clone(), model.clone()));
        }
    }
    // each check spends most of its time starting up, so they run side by side
    let failures: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = models
            .iter()
            .map(|(spec, model)| {
                scope.spawn(move || {
                    let cfg = model["path"].as_str().expect("cfg");
                    let out = run(&["check", spec, cfg, "--cpu", "--json"]);
                    let v = json(&out);
                    let result = model["result"].as_str().expect("result");
                    let code = out.status.code();
                    let fine = match result {
                        "success" => {
                            let want = (
                                model["distinctStates"].as_u64().expect("distinct"),
                                model["totalStates"].as_u64().expect("total"),
                                model["stateDepth"].as_u64().expect("depth"),
                            );
                            code == Some(0) && counts(&v) == want
                        }
                        "evaluation error" => code == Some(75) && v["result"] == "error",
                        "config error" => code == Some(151),
                        "initial property failure" => code == Some(13),
                        r => {
                            let inv = r.strip_prefix("safety failure: ").expect("a verdict");
                            code == Some(12) && v["violation"]["property"] == inv
                        }
                    };
                    (!fine).then(|| format!("{cfg}: TLC {result}, warpspec {code:?} {v}"))
                })
            })
            .collect();
        runs.into_iter()
            .filter_map(|r| r.join().expect("a check"))
            .collect()
    });
    assert!(failures.is_empty(), "{failures:#?}");
}

/// An invariant whose evaluation fails on an initial state is TLC's error computing the
/// initial states, exit 75, which the runner tells without a trace: under --no-trace, and
/// under a --trace-limit too small to hold the initial states
#[test]
fn an_initial_states_invariant_error_needs_no_trace() {
    for extra in [
        &[][..],
        &["--no-trace"],
        &["--trace-limit", "1"],
        &["--dfid", "5"],
    ] {
        let mut args = vec![
            "check",
            "specs/regress/InitInvariantError.tla",
            "specs/regress/InitInvariantError.cfg",
            "--cpu",
            "--json",
        ];
        args.extend_from_slice(extra);
        let out = run(&args);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(75), "{extra:?}: {v}");
        assert_eq!(v["error"]["invariant"], "Inv", "{extra:?}: {v}");
        assert_eq!(
            v["error"]["message"], "Error: Evaluating invariant Inv failed on an initial state.",
            "{extra:?}: {v}"
        );
    }
}

/// Subexpression selectors evaluate as TLC evaluates them: Selectors holds with TLC's counts,
/// and SelectorsViolated breaks `Q!(3)` on TLC's trace, x = 0, 2, 4
#[test]
fn subexpression_selectors_match_tlc() {
    let out = run(&[
        "check",
        "specs/regress/Selectors.tla",
        "specs/regress/Selectors.cfg",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(counts(&v), (5, 11, 3), "{v}");
    let out = run(&[
        "check",
        "specs/regress/SelectorsViolated.tla",
        "specs/regress/SelectorsViolated.cfg",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    let xs: Vec<&str> = v["trace"]
        .as_array()
        .expect("a trace")
        .iter()
        .map(|s| s["tla"]["x"].as_str().expect("x"))
        .collect();
    assert_eq!(xs, ["0", "2", "4"], "{v}");
}

/// What TLC 2026.12.01 (faafd17, one worker, `-Dtlc2.tool.impl.Tool.cdot=true`) gives for a
/// SPECIFICATION it splits without a top-level `[][Next]_v`, with or without checks that need
/// one, an action-level PROPERTY, a `\cdot` followed by more conjuncts, the states and levels
/// its actions read, an error in its first action after a branch that composes, a primed
/// variable read before Next assigns it, with or without a guard before it, an ALIAS and a
/// CONSTRAINT reading `TLCGet("level")`, a liveness search that prints stopping at its first
/// failure, and `Tail(<<>>)` in Init, on both CPU backends
#[test]
fn spec_parts_action_properties_cdot_and_primes_match_tlc() {
    /// What TLC reported: its exit code, and its counts on a pass
    struct Case {
        spec: &'static str,
        cfg: &'static str,
        code: i32,
        counts: Option<(u64, u64, u64)>,
        message: Option<&'static str>,
    }
    let case = |spec, cfg, code, counts, message| Case {
        spec,
        cfg,
        code,
        counts,
        message,
    };
    let cases = [
        // TLC_STATES_AND_NO_NEXT_ACTION, on the first state it would expand
        case("SpecParts", "SpecPartsInitOnly", 75, None, None),
        // an initial predicate PROPERTY needs no Next
        case("SpecParts", "SpecPartsInitOnlyStarts", 75, None, None),
        // TLC_CONFIG_MISSING_NEXT, before any state is computed
        case(
            "SpecParts",
            "SpecPartsInitOnlyInv",
            151,
            None,
            Some("did not specify the next state predicate"),
        ),
        case(
            "SpecParts",
            "SpecPartsInitOnlyProp",
            151,
            None,
            Some("did not specify the next state predicate"),
        ),
        case("SpecParts", "SpecPartsLetBoxed", 0, Some((2, 3, 2)), None),
        case(
            "SpecParts",
            "SpecPartsFalseConjunct",
            151,
            None,
            Some("The spec is trivially false because Sane is false."),
        ),
        case(
            "SpecParts",
            "SpecPartsVarSpec",
            151,
            None,
            Some("The operator x, which is a variable, cannot be used as a spec"),
        ),
        case(
            "ActProp",
            "ActProp",
            151,
            None,
            Some(
                "The formula Grows at line 8, col 10 to line 8, col 16 of module ActProp is an \
                 action-level formula",
            ),
        ),
        case("CdotRest", "CdotRest", 0, Some((2, 4, 2)), None),
        // the first action reads x' as x's current value, so x' = x holds there
        case("CdotState", "CdotStatePrior", 12, None, None),
        case("CdotState", "CdotStateEnabled", 0, Some((2, 5, 2)), None),
        // each step holds only where each action and conjunct reads TLC's level
        case("CdotState", "CdotStateLevel", 0, Some((3, 5, 3)), None),
        // TLC exits 255 for an error evaluating a [][A]_v property
        case("CdotAFail", "CdotAFailProp", 255, None, None),
        case(
            "CdotAFail",
            "CdotAFailEnabled",
            75,
            None,
            Some("Evaluating invariant CanCompose failed"),
        ),
        case(
            "PrimeOrder",
            "PrimeOrderReached",
            75,
            None,
            Some("computing a successor with action Reached"),
        ),
        case(
            "PrimeOrder",
            "PrimeOrderUnreached",
            0,
            Some((1, 2, 1)),
            None,
        ),
        case(
            "PrimeUnguarded",
            "PrimeUnguarded",
            75,
            None,
            Some("computing a successor with action Next"),
        ),
        // the invariant x = 0's successor fails, not the deadlock of x = 1 after it, and the
        // disjunct after the failing one never prints
        case("LiveFirst", "LiveFirst", 12, None, None),
        case("AliasLevel", "AliasLevel", 12, None, None),
        case("AliasLevel", "AliasLevelNext", 12, None, None),
        // the ACTION_CONSTRAINT reads the step's source level, so x = 2 is admitted from
        // x = 0 and its step to x = 4 fails the invariant
        case("CdotConstraint", "CdotConstraint", 12, None, None),
        // [][A \cdot B]_x is tested on the step to the pruned state, which it holds on and
        // [][A]_x does not
        case("CdotPruned", "CdotPruned", 0, Some((1, 3, 1)), None),
        case("CdotPruned", "CdotPrunedBad", 13, None, None),
        // TLC_CANT_HANDLE_CONJUNCT, an action outside [][Next]_v
        case(
            "SpecAction",
            "SpecAction",
            151,
            None,
            Some("TLC cannot handle this conjunct of the spec"),
        ),
        // the cycle back to x = 0 meets a state that is not new, whose invariants hold only at
        // level 1
        case(
            "LiveRuntimeReturn",
            "LiveRuntimeReturn",
            0,
            Some((101, 102, 101)),
            None,
        ),
        // the first initial state fails, and the invariant never prints the second
        case("LiveRuntimeInit", "LiveRuntimeInit", 12, None, None),
        // the first initial state fails its initial property before the second's invariant
        // runs
        case("LiveInitProp", "LiveInitProp", 13, None, None),
        // x = 257, reached from initial states in two chunks, is checked once
        case(
            "LiveChunkShared",
            "LiveChunkShared",
            13,
            Some((258, 515, 2)),
            None,
        ),
        // the successors after the violating step are not generated
        case("LiveActionStops", "LiveActionStops", 13, None, None),
        // A's successor in a Boolean A \cdot B is at TLC's initial level
        case("CdotConstraintLevel", "CdotConstraintLevel", 12, None, None),
        // ENABLED Next is an initial predicate, so the spec has no next-state action
        case("SpecLevels", "SpecLevelsEnabled", 75, None, None),
        case(
            "SpecLevels",
            "SpecLevelsAngle",
            151,
            None,
            Some("TLC cannot handle this conjunct of the spec"),
        ),
        case("SpecLevels", "SpecLevelsIgnore", 0, Some((2, 3, 2)), None),
        case("PropIgnoreArg", "PropIgnoreArg", 0, Some((2, 3, 2)), None),
        // the late y' read is never reached in the property, and is reached under ENABLED
        case(
            "CdotPrimeLate",
            "CdotPrimeLateProp",
            0,
            Some((2, 3, 2)),
            None,
        ),
        case(
            "CdotPrimeLate",
            "CdotPrimeLateEnabled",
            75,
            None,
            Some("Evaluating invariant Can failed"),
        ),
        // the second composition follows the first, and only the first's A counts
        case("CdotSeq", "CdotSeq", 0, Some((2, 3, 2)), None),
        case("CdotSeq", "CdotSeqInv", 12, None, None),
        // TLC keeps no state the CONSTRAINT rejects, and finds no behavior failing either
        // PROPERTY in what it keeps
        case("LevelLive", "LevelLive", 0, Some((3, 4, 3)), None),
        case("LevelLive", "LevelLiveViolated", 0, Some((3, 4, 3)), None),
        case(
            "InitTailEmpty",
            "InitTailEmpty",
            75,
            None,
            Some("Attempted to apply Tail to the empty sequence"),
        ),
        // with x assigned, A \cdot B is a Boolean, false where B leaves x at 1, so Next's step
        // to x = 1 holds
        case("CdotAssigned", "CdotAssigned", 12, None, None),
        // a disjunction after every variable is assigned is a Boolean and forks no successor
        case("CdotAssigned", "CdotAssignedFork", 0, Some((2, 3, 2)), None),
        case("CdotAssigned", "CdotAssignedOr", 0, Some((2, 3, 2)), None),
        case(
            "SpecCall",
            "SpecCall",
            151,
            None,
            Some("The spec is trivially false because FALSE is false."),
        ),
        case(
            "SpecCall",
            "SpecCallDef",
            151,
            None,
            Some("The spec is trivially false because F is false."),
        ),
        case("SpecCall", "SpecCallState", 0, Some((2, 3, 2)), None),
        // WF over A \cdot B: enabled where B's x differs from A's, which x = 1 never is
        case("LiveCdotFair", "LiveCdotFair", 13, Some((2, 3, 2)), None),
        case("LiveCdotFair", "LiveCdotFairOn", 0, Some((3, 3, 3)), None),
        case(
            "LiveCdotFair",
            "LiveCdotFairOnBad",
            13,
            Some((3, 3, 3)),
            None,
        ),
        // each initial state's invariants, then its PROPERTIES' initial predicates in turn,
        // the states the CONSTRAINT prunes in their place among them
        case("LiveInitOrder", "LiveInitOrder", 13, None, None),
        case(
            "LiveInitOrder",
            "LiveInitOrderError",
            75,
            None,
            Some("FailsOnZero"),
        ),
        case("LiveInitOrder", "LiveInitOrderFalse", 13, None, None),
        case("LiveInitOrder", "LiveInitOrderKeptInv", 12, None, None),
        case("LiveInitOrder", "LiveInitOrderPruned", 13, None, None),
        case("LiveInitOrder", "LiveInitOrderPrunedInv", 13, None, None),
        case("LiveInitPropOrder", "LiveInitPropOrder", 13, None, None),
        case("LivePrunedOrder", "LivePrunedOrder", 13, None, None),
        case("LiveInitPrint", "LiveInitPrint", 13, None, None),
        // a composition in the first action of a Boolean composition is a Boolean
        case("CdotNested", "CdotNested", 13, None, None),
        case("CdotNested", "CdotNestedConstraint", 12, None, None),
        // the domain once, before the argument
        case("ActionFnOrder", "ActionFnOrder", 0, Some((2, 3, 2)), None),
    ];
    // the trace TLC reports, as x in each state, and the PROPERTY or invariant that fails
    let traced: &[(&str, &str, &[i64])] = &[
        ("LiveInitOrder", "NotZero", &[0]),
        ("LiveInitOrderFalse", "NotZero", &[0]),
        ("LiveInitOrderKeptInv", "NotZero", &[0]),
        ("LiveInitOrderPruned", "NotOne", &[1]),
        ("LiveInitOrderPrunedInv", "NotZero", &[0]),
        ("LiveInitPropOrder", "First", &[0]),
        ("LivePrunedOrder", "Initially", &[0]),
        ("LiveInitPrint", "Initially", &[0]),
        ("CdotNested", "Prop", &[0, 1]),
        ("CdotNestedConstraint", "Inv", &[0, 1, 2]),
    ];
    // TLC's distinct and generated states at a violation; its depth there is the trace's
    let stopped: &[(&str, u64, u64)] = &[("LiveActionStops", 2, 2), ("CdotNested", 2, 2)];
    // cfgs checked under --compact and --spill too, which store the states another way
    let stored = ["CdotNestedConstraint"];
    let spill = tempfile::tempdir().expect("a temporary directory");
    let spill = spill.path().to_str().expect("utf-8 path");
    // each check spends most of its time starting up or compiling, so they run side by side
    let failures: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = cases
            .iter()
            .flat_map(|c| ["jit", "rustc"].map(move |b| (c, b)))
            .flat_map(|(c, b)| {
                let modes: &[&str] = if stored.contains(&c.cfg) {
                    &["exact", "compact", "spill"]
                } else {
                    &["exact"]
                };
                modes.iter().map(move |m| (c, b, *m))
            })
            .map(|(c, backend, mode)| {
                scope.spawn(move || {
                    let spec = format!("specs/regress/{}.tla", c.spec);
                    let cfg = format!("specs/regress/{}.cfg", c.cfg);
                    let dir = format!("{spill}/{}-{backend}", c.cfg);
                    let mut args = vec![
                        "check",
                        &spec,
                        &cfg,
                        "--cpu",
                        "--cpu-backend",
                        backend,
                        "--json",
                    ];
                    match mode {
                        "compact" => args.extend(["--compact", "64"]),
                        "spill" => {
                            args.extend(["--compact", "64", "--spill", &dir, "--spill-ram", "0"])
                        }
                        _ => {}
                    }
                    let out = run(&args);
                    let v = json(&out);
                    let mut why = Vec::new();
                    if out.status.code() != Some(c.code) {
                        why.push(format!("exit {:?}, TLC {}", out.status.code(), c.code));
                    }
                    if let Some(want) = c.counts
                        && (v["stats"].is_null() || counts(&v) != want)
                    {
                        why.push(format!("counts {}, TLC {want:?}", v["stats"]));
                    }
                    if let Some(m) = c.message
                        && !v["error"]["message"]
                            .as_str()
                            .unwrap_or_default()
                            .contains(m)
                    {
                        why.push(format!("message {}, TLC {m}", v["error"]["message"]));
                    }
                    if c.cfg == "LiveFirst" && v["prints"] != serde_json::json!([]) {
                        why.push(format!("prints {}, TLC none", v["prints"]));
                    }
                    if let Some(&(_, name, xs)) = traced.iter().find(|t| t.0 == c.cfg) {
                        let failed = v["violation"]["property"].as_str();
                        let trace: Vec<Value> = v["trace"]
                            .as_array()
                            .map(|t| t.iter().map(|s| s["vars"]["x"].clone()).collect())
                            .unwrap_or_default();
                        let want: Vec<Value> = xs.iter().map(|&x| Value::from(x)).collect();
                        if failed != Some(name) || trace != want {
                            why.push(format!(
                                "failed {failed:?} on {trace:?}, TLC {name} on x = {xs:?}"
                            ));
                        }
                    }
                    if let Some(&(_, distinct, generated)) = stopped.iter().find(|t| t.0 == c.cfg)
                        && (v["stats"]["distinct"] != distinct
                            || v["stats"]["generated"] != generated)
                    {
                        why.push(format!(
                            "stats {}, TLC {distinct} distinct of {generated} generated",
                            v["stats"]
                        ));
                    }
                    if matches!(c.cfg, "LiveRuntimeInit" | "LiveInitProp" | "LiveInitPrint")
                        && v["prints"] != serde_json::json!(["0"])
                    {
                        why.push(format!("prints {}, TLC 0", v["prints"]));
                    }
                    if c.cfg == "LiveChunkShared"
                        && v["prints"] != serde_json::json!(["\"check 257\""])
                    {
                        why.push(format!("prints {}, TLC \"check 257\" once", v["prints"]));
                    }
                    if c.cfg == "AliasLevelNext" {
                        // the primed level and x' are the next state's, and the last state's
                        // next is itself
                        let vars = |k: &str| -> Vec<Value> {
                            v["trace"]
                                .as_array()
                                .map(|t| t.iter().map(|s| s["vars"][k].clone()).collect())
                                .unwrap_or_default()
                        };
                        if vars("after") != [2, 3, 4, 4].map(Value::from)
                            || vars("nextX") != [1, 2, 3, 3].map(Value::from)
                        {
                            why.push(format!(
                                "ALIAS after {:?} nextX {:?}, TLC 2,3,4,4 and 1,2,3,3",
                                vars("after"),
                                vars("nextX")
                            ));
                        }
                    }
                    if c.cfg == "AliasLevel" {
                        // TLC prints each state's level, 1 to 4, through the ALIAS
                        let levels: Vec<Value> = v["trace"]
                            .as_array()
                            .map(|t| t.iter().map(|s| s["vars"]["level"].clone()).collect())
                            .unwrap_or_default();
                        if levels != [1, 2, 3, 4].map(Value::from) {
                            why.push(format!("ALIAS levels {levels:?}, TLC 1 to 4"));
                        }
                    }
                    (!why.is_empty())
                        .then(|| format!("{} {backend} {mode}: {}: {v}", c.cfg, why.join("; ")))
                })
            })
            .collect();
        runs.into_iter()
            .filter_map(|r| r.join().expect("a check"))
            .collect()
    });
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A print in Next is refused with liveness PROPERTIES whose fairness evaluates Next again,
/// The compiled pipeline refuses `PrintT` under `WF_x(Next)`, where TLC's liveness checker
/// evaluates the action again; tier 0 follows TLC's exact `OrderOfSolution` schedule and
/// reproduces all 4 prints per state before deadlock at `x = 2`
#[test]
fn printt_with_fairness_is_refused() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(
        dir.path().join("PrintLive.tla"),
        "---- MODULE PrintLive ----\nEXTENDS Integers, TLC\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ PrintT(x) /\\ x' = x + 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nDone == <>(x = 2)\n====\n",
    )
    .expect("write the spec");
    std::fs::write(
        dir.path().join("PrintLive.cfg"),
        "SPECIFICATION Spec\nPROPERTY Done\n",
    )
    .expect("write the cfg");
    let spec = dir.path().join("PrintLive.tla");
    let cfg = dir.path().join("PrintLive.cfg");
    let out = run(&[
        "check",
        spec.to_str().unwrap(),
        cfg.to_str().unwrap(),
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("PrintT with liveness PROPERTIES is not supported"),
        "{v}"
    );

    let t0_out = tier0(&[
        "check",
        spec.to_str().unwrap(),
        cfg.to_str().unwrap(),
        "--cpu",
        "--no-cache",
        "--json",
    ])
    .output()
    .expect("run warpspec tier0");
    assert_eq!(t0_out.status.code(), Some(11));
    let tv = json(&t0_out);
    assert_eq!(tv["result"], "deadlock", "{tv}");
    let prints: Vec<&str> = tv["prints"]
        .as_array()
        .expect("prints")
        .iter()
        .map(|p| p.as_str().expect("print string"))
        .collect();
    assert_eq!(prints, ["0", "0", "0", "0", "1", "1", "1", "1"], "{tv}");
}

/// Tree and mutual recursion that walks a ledger the state holds, whose calls may reach
/// themselves as far as the generator can tell, is staged to a bound and matches TLC's counts
#[test]
fn recursion_walking_state_data_matches_tlc() {
    let out = run(&[
        "check",
        "specs/regress/RecDataWalk.tla",
        "specs/regress/RecDataWalk.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok");
    assert_eq!(counts(&v), (36, 469, 3));
}
/// The VIEW fails on Init's second state (ViewEvalErrorInit), or on its first, so that no
/// initial state is kept (ViewEvalErrorNat): TLC's exit 75, named for the view rather than for
/// a successor's encoding, which wider ints cannot fix
#[test]
fn view_error_on_an_initial_state_exits_75() {
    for cfg in ["ViewEvalErrorInit", "ViewEvalErrorNat"] {
        let out = run(&[
            "check",
            "specs/regress/ViewEvalError.tla",
            &format!("specs/regress/{cfg}.cfg"),
            "--cpu",
            "--json",
            "--cpu-backend",
            "rustc",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(75), "{cfg}: {v}");
        assert_eq!(v["result"], "error", "{cfg}");
        assert_eq!(v["error"]["kind"], "view_evaluation", "{cfg}");
        assert_eq!(
            v["error"]["message"], "Error: Evaluating the cfg's VIEW on an initial state failed.",
            "{cfg}"
        );
        assert!(
            !v["error"]["hint"].to_string().contains("--int-bits"),
            "{cfg}: {v}"
        );
    }
}

/// Liveness under a VIEW walks the graph of views, as TLC does: Done fails by stuttering
/// at x = 2, the last new view, with TLC's counts (2 distinct, 3 generated, depth 2)
#[test]
fn view_liveness_finds_tlcs_counterexample() {
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownViewLive.cfg",
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(13), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "violation", "{v}");
    assert_eq!(v["violation"]["property"], "Done", "{v}");
    let stats = &v["stats"];
    assert_eq!(
        (&stats["distinct"], &stats["generated"], &stats["depth"]),
        (
            &serde_json::json!(2),
            &serde_json::json!(3),
            &serde_json::json!(2)
        ),
        "{v}"
    );
}

/// Every CPU backend checks liveness PROPERTIES on TLC's graph of views, so a VIEW model with
/// them gives TLC's verdict, counts and lasso on the default backend, the JIT, the rustc
/// runner and tier 0 alike, and `--skip-liveness` checks its safety alone
#[test]
fn view_liveness_runs_on_every_cpu_backend() {
    let args = [
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownViewLive.cfg",
        "--cpu",
        "--json",
    ];
    // each state of the lasso, the closing step last, by its variables and action
    let steps = |v: &Value| -> Vec<(Value, Value)> {
        let l = &v["lasso_trace"];
        ["stem", "cycle"]
            .iter()
            .flat_map(|k| l[k].as_array().cloned().unwrap_or_default())
            .map(|s| (s["vars"].clone(), s["action"].clone()))
            .chain([(
                l["back_to"]["state"].clone(),
                l["back_to"]["action"].clone(),
            )])
            .collect()
    };
    let rustc = json(&run(&[&args[..], &["--cpu-backend", "rustc"]].concat()));
    assert_eq!(rustc["cpu_backend"], "rustc", "{rustc}");
    assert!(steps(&rustc).len() > 1, "{rustc}");
    for backend in [&[][..], &["--cpu-backend", "jit"]] {
        let out = run(&[&args[..], backend].concat());
        let v = json(&out);
        assert_eq!(out.status.code(), Some(13), "{backend:?}: {v}");
        assert_eq!(v["cpu_backend"], "jit", "{backend:?}: {v}");
        assert_eq!(v["violation"]["property"], "Done", "{backend:?}: {v}");
        assert_eq!(counts(&v), (2, 3, 2), "{backend:?}: {v}");
        assert_eq!(steps(&v), steps(&rustc), "{backend:?}: {v}");
    }
    let out = run(&[&args[..], &["--cpu-backend", "interp"]].concat());
    let v = json(&out);
    assert_eq!(out.status.code(), Some(13), "{v}");
    assert_eq!(v["cpu_backend"], "interp", "{v}");
    assert_eq!(v["violation"]["property"], "Done", "{v}");
    assert_eq!(counts(&v), (2, 3, 2), "{v}");
    assert_eq!(steps(&v), steps(&rustc), "{v}");
    let out = run(&[&args[..], &["--skip-liveness"]].concat());
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(counts(&v), (2, 3, 2), "{v}");
}

/// A function set too large to list is refused at once, named with its size, rather than
/// listed until memory runs out
#[test]
fn a_function_set_too_large_to_list_is_refused_with_its_size() {
    let out = run(&[
        "check",
        "specs/regress/FuncSetTooMany.tla",
        "specs/regress/FuncSetTooMany.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "generation", "{v}");
    let message = v["error"]["message"].as_str().expect("a message");
    assert!(
        message.contains("[1..5 -> 1..121] has 25,937,424,601 members, too many to enumerate"),
        "{message}"
    );
}

/// TLC's counts for models whose generation once ran out of memory: an Init over a filter
/// of 80,600 records, written as runs of states, on each CPU backend; and the permutations
/// of a runtime sequence, as Quicksort's PermsOf takes them
#[test]
fn wide_inits_and_runtime_permutations_match_tlc() {
    // TLC 2026.11.28: (distinct, generated, depth)
    for (spec, backend, want) in [
        ("InitFilterRuns", "jit", (80601, 160800, 2)),
        ("InitFilterRuns", "rustc", (80601, 160800, 2)),
        ("PermsOfRuntime", "jit", (120, 588, 1)),
    ] {
        let tla = format!("specs/regress/{spec}.tla");
        let cfg = format!("specs/regress/{spec}.cfg");
        let out = run(&[
            "check",
            &tla,
            &cfg,
            "--cpu",
            "--json",
            "--cpu-backend",
            backend,
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{spec} {backend}: {v}");
        let s = &v["stats"];
        assert_eq!(
            (&s["distinct"], &s["generated"], &s["depth"]),
            (&want.0.into(), &want.1.into(), &want.2.into()),
            "{spec} {backend}: {v}"
        );
    }
}

/// TLC keeps the first state found with each view: x = 1 repeats x = 3's parity, so the
/// countdown stops there with TLC's counts and never deadlocks
/// The backends that check a VIEW on this machine: each CPU backend, single-threaded so the
/// state kept for each view is the first in Next's order, and Metal where it is built
fn view_backends() -> Vec<(&'static str, Vec<&'static str>)> {
    let mut b: Vec<(&str, Vec<&str>)> = ["jit", "rustc"]
        .into_iter()
        .map(|c| (c, vec!["--cpu", "--cpu-backend", c, "--threads", "1"]))
        .collect();
    if cfg!(all(target_os = "macos", feature = "metal")) {
        b.push(("metal", vec!["--gpu"]));
    }
    b
}

/// Every successor of x = 0 shares one view and all but x = 1 violate Inv
/// (tests/specs/ViewShared.tla): TLC with one worker keeps x = 1 and passes with 2
/// distinct states of 17 generated. Every backend does the same, the GPU too: one parent's
/// successors come from one call in Next's order, so the first, x = 1, takes the view
#[test]
fn a_view_shared_by_a_violating_state_passes_as_tlc() {
    let tla = "tests/specs/ViewShared.tla";
    let cfg = "tests/specs/ViewShared.cfg";
    for (backend, flags) in view_backends() {
        let runs = if backend == "metal" { 8 } else { 1 };
        for _ in 0..runs {
            let out = run(&[&["check", tla, cfg, "--json"][..], &flags].concat());
            let v = json(&out);
            assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
            assert_eq!(counts(&v), (2, 17, 2), "{backend}: {v}");
        }
    }
}

/// Two distinct frontier states at depth 1 (x = 1 and x = 2) both transition to depth-2
/// states sharing one view (tests/specs/ViewSharedFrontier.tla): TLC with one worker
/// expands x = 1 first, keeps (1, 1) for the shared view, and passes with 3 distinct states
/// of 4 generated at depth 2. On the GPU separate threads expand x = 1 and x = 2 concurrently
/// and race to insert the shared view: whichever wins either passes as TLC or reports Inv
/// violated in a real behavior
#[test]
fn two_frontier_states_with_a_shared_view_pass_as_tlc_or_keep_the_violation() {
    let tla = "tests/specs/ViewSharedFrontier.tla";
    let cfg = "tests/specs/ViewSharedFrontier.cfg";
    for (backend, flags) in view_backends() {
        let runs = if backend == "metal" { 8 } else { 1 };
        for _ in 0..runs {
            let out = run(&[&["check", tla, cfg, "--json"][..], &flags].concat());
            let v = json(&out);
            match out.status.code() {
                Some(0) => assert_eq!(counts(&v), (3, 4, 2), "{backend}: {v}"),
                Some(12) if backend == "metal" => {
                    assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
                    match v["trace"].as_array() {
                        Some(t) => {
                            let last = &t.last().expect("a step")["vars"];
                            assert_eq!(
                                (last["x"].as_u64(), last["y"].as_u64()),
                                (Some(2), Some(1)),
                                "{backend}: {v}"
                            );
                        }
                        None => assert!(
                            v["notes"].as_array().expect("notes").iter().any(|n| n
                                .as_str()
                                .is_some_and(
                                    |n| n.contains("kept another state for one of the cfg's views")
                                )),
                            "{backend}: {v}"
                        ),
                    }
                }
                code => panic!("{backend}: exit {code:?}: {v}"),
            }
        }
    }
}

/// ViewSharedFrontier with Inv turned around (tests/specs/ViewFrontierFail.tla): TLC with
/// one worker keeps (1, 1), x = 1's successor, for the shared view and reports it violating
/// Inv (exit 12). The GPU's racing parents may let (2, 1) win the view and pass instead, as
/// TLC with several workers may, which is why one worker's order is the CPU's
#[test]
fn two_frontier_states_with_a_shared_view_fail_as_tlc() {
    let tla = "tests/specs/ViewFrontierFail.tla";
    let cfg = "tests/specs/ViewFrontierFail.cfg";
    for (backend, flags) in view_backends() {
        let runs = if backend == "metal" { 8 } else { 1 };
        for _ in 0..runs {
            let out = run(&[&["check", tla, cfg, "--json"][..], &flags].concat());
            let v = json(&out);
            match out.status.code() {
                Some(12) => {
                    assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
                    let steps: Vec<_> = v["trace"]
                        .as_array()
                        .expect("a trace")
                        .iter()
                        .map(|s| (s["vars"]["x"].as_u64(), s["vars"]["y"].as_u64()))
                        .collect();
                    assert_eq!(
                        steps,
                        [(Some(1), Some(0)), (Some(1), Some(1))],
                        "{backend}: {v}"
                    );
                }
                Some(0) if backend == "metal" => {
                    assert_eq!(counts(&v), (3, 4, 2), "{backend}: {v}")
                }
                code => panic!("{backend}: exit {code:?}: {v}"),
            }
        }
    }
}

/// One worker under the cfg's VIEW is TLC's queue order, which the GPU searches do not keep:
/// `--threads 1` without a backend checks on one CPU thread and says so, to TLC's verdicts on
/// ViewSharedFrontier (pass, 3 of 4) and ViewFrontierFail (exit 12), and `--gpu --threads 1`
/// is refused rather than checked in another order
#[test]
fn one_worker_under_a_view_checks_on_the_cpu() {
    let cases = [
        ("ViewSharedFrontier", Some(0)),
        ("ViewFrontierFail", Some(12)),
    ];
    for (name, exit) in cases {
        let tla = format!("tests/specs/{name}.tla");
        let cfg = format!("tests/specs/{name}.cfg");
        let out = run(&["check", &tla, &cfg, "--threads", "1", "--json"]);
        let v = json(&out);
        assert_eq!(out.status.code(), exit, "{name}: {v}");
        assert_eq!(v["backend"], "cpu", "{name}: {v}");
        assert_eq!(v["threads"], 1, "{name}: {v}");
        if exit == Some(0) {
            assert_eq!(counts(&v), (3, 4, 2), "{name}: {v}");
        }
        assert!(
            v["notes"].as_array().expect("notes").iter().any(|n| n
                .as_str()
                .is_some_and(|n| n.starts_with("checking on one CPU thread"))),
            "{name}: {v}"
        );

        let out = run(&["check", &tla, &cfg, "--gpu", "--threads", "1", "--json"]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(1), "{name} --gpu: {v}");
        assert_eq!(v["error"]["kind"], "usage", "{name} --gpu: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.starts_with("--gpu with --threads 1 is not supported")),
            "{name} --gpu: {v}"
        );
    }

    // without a VIEW one worker's order picks no state over another, so nothing is said
    let out = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "tests/specs/Jugs.cfg",
        "--threads",
        "1",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(v["threads"], 1, "{v}");
    assert!(
        !v["notes"]
            .to_string()
            .contains("checking on one CPU thread"),
        "{v}"
    );
}

/// The cfg's VIEW checks to TLC's verdict, counts and trace on every backend: TLC's counts
/// from specs/regress/manifest.json, and ViewViolation's trace from
/// results/tlc/regress/view_violation-w1.log, which dedupes by the view (hist differs)
#[test]
fn view_specs_match_tlc_on_every_backend() {
    let ok = [
        ("ViewHistory", (4, 7, 4)),
        ("ViewTuple", (12, 25, 7)),
        ("ViewRecord", (27, 106, 7)),
        ("ViewInitCollapse", (4, 12, 2)),
    ];
    for (backend, flags) in view_backends() {
        for (name, tlc) in ok {
            let tla = format!("specs/regress/{name}.tla");
            let cfg = format!("specs/regress/{name}.cfg");
            let out = run(&[&["check", &tla, &cfg, "--json"][..], &flags].concat());
            let v = json(&out);
            assert_eq!(out.status.code(), Some(0), "{backend} {name}: {v}");
            assert_eq!(counts(&v), tlc, "{backend} {name}: {v}");
        }

        let out = run(&[
            &[
                "check",
                "specs/regress/ViewViolation.tla",
                "specs/regress/ViewViolation.cfg",
                "--json",
            ][..],
            &flags,
        ]
        .concat());
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
        let steps: Vec<(String, String, String, String)> = v["trace"]
            .as_array()
            .unwrap_or_else(|| panic!("{backend}: a trace in {v}"))
            .iter()
            .map(|s| {
                let t = &s["tla"];
                let f = |k: &str| t[k].as_str().expect("a TLA+ value").to_string();
                (
                    s["action"].as_str().expect("an action").to_string(),
                    f("x"),
                    f("y"),
                    f("hist"),
                )
            })
            .collect();
        let want = [
            ("Initial predicate", "0", "0", "<<>>"),
            ("IncX", "1", "0", "<<\"x\">>"),
            ("IncX", "2", "0", "<<\"x\", \"x\">>"),
            ("IncY", "2", "1", "<<\"x\", \"x\", \"y\">>"),
        ]
        .map(|(a, x, y, h)| (a.into(), x.into(), y.into(), h.into()));
        assert_eq!(steps, want, "{backend}: {v}");

        // an error evaluating the view stops where TLC does: after Init, or on a successor,
        // where the model cannot tell TLC's error from its own limit and so stops on it (exit
        // 1); an invariant an initial state before the failing view violates comes first
        for (cfg, code, kind) in [
            ("ViewEvalErrorInit", 75, Some("view_evaluation")),
            ("ViewEvalErrorNat", 75, Some("view_evaluation")),
            ("ViewEvalError", 1, Some("encoding_overflow")),
            ("ViewEvalErrorInitInv", 12, None),
        ] {
            let cfg_path = format!("specs/regress/{cfg}.cfg");
            let out = run(&[
                &[
                    "check",
                    "specs/regress/ViewEvalError.tla",
                    &cfg_path,
                    "--json",
                ][..],
                &flags,
            ]
            .concat());
            let v = json(&out);
            assert_eq!(out.status.code(), Some(code), "{backend} {cfg}: {v}");
            if let Some(kind) = kind {
                assert_eq!(v["error"]["kind"], kind, "{backend} {cfg}: {v}");
            }
            // a successor's failing view names its action and the trace to the state it
            // builds from, x = 3, on the GPU as on the CPU
            if cfg == "ViewEvalError" {
                assert_eq!(v["error"]["action"], "Next", "{backend}: {v}");
                let xs: Vec<&str> = v["trace"]
                    .as_array()
                    .unwrap_or_else(|| panic!("{backend}: a trace in {v}"))
                    .iter()
                    .map(|s| s["tla"]["x"].as_str().expect("a TLA+ value"))
                    .collect();
                assert_eq!(xs, ["0", "1", "2", "3"], "{backend}: {v}");
            }
        }

        // Init's 41 states with a view stop the run before Next, which would break Inv
        let out = run(&[
            &["check", "tests/specs/ViewInitGrow.tla", "--json"][..],
            &flags,
        ]
        .concat());
        let v = json(&out);
        assert_eq!(out.status.code(), Some(75), "{backend}: {v}");
        assert_eq!(v["error"]["kind"], "view_evaluation", "{backend}: {v}");
    }
}

#[test]
fn view_collapses_states_with_one_view() {
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownView.cfg",
        "--cpu",
        "--json",
        "--cpu-backend",
        "rustc",
    ]);
    assert_eq!(out.status.code(), Some(0));
    let v = json(&out);
    assert_eq!(v["result"], "ok");
    let stats = &v["stats"];
    assert_eq!(
        (&stats["distinct"], &stats["generated"], &stats["depth"]),
        (
            &serde_json::json!(2),
            &serde_json::json!(3),
            &serde_json::json!(2)
        )
    );
    assert_eq!(v["cpu_backend"], "rustc", "{v}");
    assert!(v["notes"].to_string().contains("VIEW"), "{v}");
    // a cold check on the default backend runs the VIEW on the tier-0 interpreter, with
    // TLC's counts
    let v = json(
        &tier0(&[
            "check",
            "tests/specs/Countdown.tla",
            "tests/specs/CountdownView.cfg",
            "--cpu",
            "--json",
        ])
        .output()
        .expect("run warpspec"),
    );
    assert_eq!(v["cpu_backend"], "interp", "{v}");
    assert_eq!(counts(&v), (2, 3, 2), "{v}");
    // and the JIT checks it too
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownView.cfg",
        "--cpu",
        "--json",
        "--cpu-backend",
        "jit",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(counts(&v), (2, 3, 2), "{v}");

    // a compact run checks invariants before it drops views it has seen, so it is refused
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownView.cfg",
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--compact",
        "1024",
    ]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        all.contains("--compact under the cfg's VIEW is not supported"),
        "{all}"
    );

    // --continue would step past a view's evaluation error, --dfid keeps a state per view in
    // an order TLC randomizes, and --simulate could not start from every initial state
    for mode in [&["--continue"][..], &["--dfid", "5"], &["--simulate"]] {
        let out = run(&[
            &[
                "check",
                "tests/specs/Countdown.tla",
                "tests/specs/CountdownView.cfg",
                "--cpu",
                "--cpu-backend",
                "rustc",
            ][..],
            mode,
        ]
        .concat());
        assert_eq!(out.status.code(), Some(1), "{mode:?} {out:?}");
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            all.contains(&format!(
                "{} under the cfg's VIEW is not supported",
                mode[0]
            )),
            "{all}"
        );
    }

    // --coverage runs under a VIEW on the rustc runner, which tier 0 and the JIT leave it to,
    // and lists what TLC 2026.12.01 lists for it
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "tests/specs/CountdownView.cfg",
        "--cpu",
        "--coverage",
        "--cpu-backend",
        "rustc",
    ]);
    let text = stdout(&out);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    for row in [
        "  <Init line 11, col 1 to line 11, col 4 of module Countdown>: 1:1\n",
        "  <Next line 13, col 1 to line 13, col 4 of module Countdown>: 1:2\n",
    ] {
        assert!(text.contains(row), "{text}");
    }
}

#[test]
fn missing_gpu_gives_a_setup_hint() {
    let gpu = if cfg!(all(target_os = "macos", feature = "metal")) {
        "metal"
    } else {
        "cuda"
    };
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--gpu", "--json"])
        .env("WARPSPEC_NO_GPU", "1")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "gpu_unavailable");
    assert_eq!(
        v["error"]["hint"],
        "unset WARPSPEC_NO_GPU (it keeps every check off the GPU), or rerun with --cpu",
        "{v}"
    );
    let off = &v["gpu_ineligible"];
    assert_eq!(off["backend"], gpu, "{v}");
    assert_eq!(off["outcome"], "refused", "{v}");
    assert_eq!(off["blockers"][0]["kind"], "device", "{v}");
    assert_eq!(off["blockers"][0]["subject"]["kind"], "env", "{v}");
    assert_eq!(
        off["blockers"][0]["subject"]["name"], "WARPSPEC_NO_GPU",
        "{v}"
    );

    // the default backend checks on the CPU instead, and says why
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--json", "--no-trace"])
        .env("WARPSPEC_NO_GPU", "1")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(12));
    let v = json(&out);
    assert_eq!(v["backend"], "cpu");
    assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
    assert!(
        v["notes"]
            .as_array()
            .expect("notes")
            .iter()
            .any(|n| n == "checking on the CPU (--cpu skips this probe): WARPSPEC_NO_GPU is set"),
        "{v}"
    );

    // a machine with no GPU is told nothing on stderr on every check it runs
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--no-trace"])
        .env("WARPSPEC_NO_GPU", "1")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(12));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !err.contains("WARPSPEC_NO_GPU") && !err.contains("skips this probe"),
        "{err}"
    );

    // and --gpu names the reason and its hint once
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--gpu"])
        .env("WARPSPEC_NO_GPU", "1")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(all.matches("WARPSPEC_NO_GPU is set").count(), 1, "{all}");
    assert_eq!(
        all.matches("unset WARPSPEC_NO_GPU (it keeps every check off the GPU)")
            .count(),
        1,
        "{all}"
    );
}

/// A one-word model whose sequence of a one-value type may grow past the 65,536 elements the
/// trace decoder takes, so Metal searches it but cannot decode its states; it reaches
/// `<<0, 0>>`, which violates Inv
fn long_seq_spec(dir: &Path) -> PathBuf {
    std::fs::write(
        dir.join("LongSeq.tla"),
        "---- MODULE LongSeq ----\nEXTENDS Naturals, Sequences\nVARIABLE x\nTypeOK == x \\in Seq({0}) /\\ Len(x) <= 65537\nInit == x = <<>>\nNext == Len(x) < 65537 /\\ x' = Append(x, 0)\nInv == x /= <<0, 0>>\n====\n",
    )
    .expect("write spec");
    std::fs::write(
        dir.join("LongSeq.cfg"),
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
    )
    .expect("write cfg");
    dir.join("LongSeq.tla")
}

/// WARPSPEC_CUDA_BACKEND picks how CUDA kernels compile, and a value that names no way stops
/// `--gpu` with the variable named
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn cuda_backend_names_a_compiler() {
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--gpu", "--json"])
        .env("WARPSPEC_CUDA_BACKEND", "clang")
        .env("WARPSPEC_ARCH", "sm_120")
        // WARPSPEC_NO_GPU, set for the runs that must stay on the CPU, would stop it first
        .env_remove("WARPSPEC_NO_GPU")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "gpu_unavailable", "{v}");
    let b = &v["gpu_ineligible"]["blockers"][0];
    assert_eq!(b["kind"], "device", "{v}");
    assert_eq!(b["subject"]["name"], "WARPSPEC_CUDA_BACKEND", "{v}");
    assert_eq!(
        b["reason"], "WARPSPEC_CUDA_BACKEND=clang is none of nvrtc, ptx and oxide",
        "{v}"
    );
}

/// WARPSPEC_PTX_OPT_LEVEL outside 0 to 4 stops `--gpu` with the variable named, before any
/// kernel is built, rather than as a driver that refused the model's PTX
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn ptx_opt_level_names_a_jit_level() {
    let out = warpspec(&["check", "tests/specs/Jugs.tla", "--gpu", "--json"])
        .env("WARPSPEC_PTX_OPT_LEVEL", "5")
        .env("WARPSPEC_ARCH", "sm_120")
        // WARPSPEC_NO_GPU, set for the runs that must stay on the CPU, would stop it first
        .env_remove("WARPSPEC_NO_GPU")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "gpu_unavailable", "{v}");
    let b = &v["gpu_ineligible"]["blockers"][0];
    assert_eq!(b["kind"], "device", "{v}");
    assert_eq!(b["subject"]["name"], "WARPSPEC_PTX_OPT_LEVEL", "{v}");
    assert_eq!(
        b["reason"], "WARPSPEC_PTX_OPT_LEVEL=5 is not a JIT optimisation level, 0 to 4",
        "{v}"
    );
}

/// Each JIT optimisation level WARPSPEC_PTX_OPT_LEVEL sets loads the direct PTX emitter's
/// kernels to the same verdict, counts and trace as the driver's default, and those to the
/// CPU's verdict and counts: a pass and an invariant violation. The driver's own JIT cache
/// is off, so each level compiles the PTX afresh
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn every_ptx_opt_level_finds_the_same_states() {
    for cfg in ["tests/specs/JugsTypeOK.cfg", "tests/specs/Jugs.cfg"] {
        let args = ["check", "tests/specs/Jugs.tla", cfg, "--json"];
        let cpu = json(&run(&[&args[..], &["--cpu"]].concat()));
        let mut default = None;
        for level in [None, Some("0"), Some("1"), Some("2"), Some("3"), Some("4")] {
            let mut cmd = warpspec(&[&args[..], &["--gpu", "--no-cache"]].concat());
            cmd.env("WARPSPEC_CUDA_BACKEND", "ptx")
                .env("CUDA_CACHE_DISABLE", "1")
                .env_remove("WARPSPEC_PTX_OPT_LEVEL");
            if let Some(l) = level {
                cmd.env("WARPSPEC_PTX_OPT_LEVEL", l);
            }
            let v = json(&cmd.output().expect("run warpspec"));
            if v["error"]["kind"] == "gpu_unavailable" {
                eprintln!("skipped: no GPU runs the search here: {v}");
                return;
            }
            assert_eq!(v["backend"], "gpu", "{level:?}: {v}");
            let got = verdict(&v);
            match &default {
                None => {
                    assert_eq!(got["exit_code"], verdict(&cpu)["exit_code"], "{cfg}: {v}");
                    assert_eq!(got["stats"], verdict(&cpu)["stats"], "{cfg}: {v}");
                    default = Some(got);
                }
                Some(d) => assert_eq!(&got, d, "{cfg} at level {level:?}"),
            }
        }
    }
}

/// cuda-oxide's kernels skip the checks TLC makes on pruned states, so a model that has them
/// stops `--gpu` and checks on the CPU by default, where only a pruned state fails Inv. The
/// refusal comes from the model, so a stand-in toolchain that only answers the backend's
/// probes takes the real one's place, and the test runs where cuda-oxide is not installed
#[test]
#[cfg(all(unix, not(all(target_os = "macos", feature = "metal"))))]
fn cuda_oxide_refuses_a_model_with_pruned_checks() {
    use std::os::unix::fs::PermissionsExt;

    // a cargo-oxide that records any call and fails, a rustc that answers the pinned
    // toolchain's sysroot and host probes and runs the real one otherwise, the llc and
    // libdevice files the probes look for, and an arch, so no GPU is probed. The directory
    // sits in the target directory, so the CPU runner's cargo build stays on its disk
    let dir = tempfile::tempdir_in(target()).expect("temp dir");
    let (bin, sysroot, cuda) = (
        dir.path().join("bin"),
        dir.path().join("sysroot"),
        dir.path().join("cuda"),
    );
    let calls = dir.path().join("oxide-calls");
    let real_rustc = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|d| d.join("rustc"))
        .find(|p| p.is_file())
        .expect("rustc on PATH");
    let vv = Command::new(&real_rustc)
        .arg("-vV")
        .output()
        .expect("rustc -vV");
    let host = String::from_utf8_lossy(&vv.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(str::to_string))
        .expect("a host triple");
    for d in [
        &bin,
        &sysroot.join(format!("lib/rustlib/{host}/bin")),
        &cuda.join("nvvm/libdevice"),
    ] {
        std::fs::create_dir_all(d).expect("create dir");
    }
    std::fs::write(sysroot.join(format!("lib/rustlib/{host}/bin/llc")), "").expect("write llc");
    std::fs::write(cuda.join("nvvm/libdevice/libdevice.10.bc"), "").expect("write libdevice");
    // the toolchain kernels/rust-toolchain.toml pins, which the backend probes
    let pins = std::fs::read_to_string(repo().join("crates/kernels/rust-toolchain.toml"))
        .expect("read kernels/rust-toolchain.toml");
    let pin = pins
        .lines()
        .find_map(|l| l.trim().strip_prefix("channel = "))
        .map(|v| format!("+{}", v.trim_matches('"')))
        .expect("a channel in kernels/rust-toolchain.toml");
    let rustc = format!(
        "if [ \"$1\" = '{pin}' ]; then\n  case \"$2 $3\" in\n    '--print sysroot') echo '{}'; exit 0;;\n    '-vV ') echo 'host: {host}'; exit 0;;\n  esac\n  echo rustc \"$@\" >> '{}'; exit 1\nfi\nexec '{}' \"$@\"\n",
        sysroot.display(),
        calls.display(),
        real_rustc.display()
    );
    let oxide = format!("echo cargo-oxide \"$@\" >> '{}'\nexit 1\n", calls.display());
    for (tool, body) in [("cargo-oxide", oxide), ("rustc", rustc)] {
        let script = bin.join(tool);
        std::fs::write(&script, format!("#!/bin/sh\n{body}")).expect("write stand-in");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod stand-in");
    }
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH");
    let cache = dir.path().join("cache");
    let run = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args([
                "check",
                "specs/regress/PrunedChecks.tla",
                "specs/regress/PrunedChecksAction.cfg",
                "--json",
                "--no-trace",
            ])
            .args(extra)
            .arg("--cache-dir")
            .arg(&cache)
            .env("WARPSPEC_CUDA_BACKEND", "oxide")
            .env("WARPSPEC_ARCH", "sm_120")
            .env("PATH", &path)
            .env("CUDA_HOME", &cuda)
            .env_remove("WARPSPEC_NO_GPU")
            .stdin(std::process::Stdio::null())
            .current_dir(repo())
            .output()
            .expect("run warpspec");
        (out.status.code(), json(&out))
    };
    let reason = "ACTION_CONSTRAINT StepOk prunes states TLC still checks (Inv), which cuda-oxide's kernels skip";
    let (code, v) = run(&["--gpu"]);
    assert_eq!(code, Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "usage", "{v}");
    let off = &v["gpu_ineligible"];
    assert_eq!(off["outcome"], "refused", "{v}");
    assert_eq!(off["blockers"][0]["kind"], "pruned_checks", "{v}");
    assert_eq!(off["blockers"][0]["reason"], reason, "{v}");
    // the default backend never runs cargo or rustc, so it never takes cuda-oxide
    let (code, v) = run(&[]);
    assert_eq!(code, Some(12), "{v}");
    assert_eq!(v["backend"], "cpu", "{v}");
    assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
    assert_eq!(
        v["gpu_ineligible"]["blockers"][0]["reason"],
        "WARPSPEC_CUDA_BACKEND=oxide builds the model with cargo and rustc, which the default backend never runs",
        "{v}"
    );
    // the backend took the stand-ins for cuda-oxide, and built nothing with them
    assert!(!calls.exists(), "{:?}", std::fs::read_to_string(&calls));
}

/// A `--gpu --build-only` check for sm_120 on the default CUDA backend (a test sets
/// `WARPSPEC_CUDA_BACKEND` for another): no GPU probe, nothing downloaded unless a test allows
/// it, and a fresh cache
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn nvrtc_check(cache: &Path, extra: &[&str]) -> Command {
    nvrtc_check_of(&["tests/specs/Jugs.tla"], cache, extra)
}

/// [`nvrtc_check`] of the spec (and cfg) `spec`
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn nvrtc_check_of(spec: &[&str], cache: &Path, extra: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
    cmd.env("WARPSPEC_TIER0", "off");
    cmd.arg("check")
        .args(spec)
        .args(["--gpu", "--build-only"])
        .args(extra)
        .arg("--cache-dir")
        .arg(cache)
        .env("WARPSPEC_ARCH", "sm_120")
        .env_remove("WARPSPEC_CUDA_BACKEND")
        .env_remove("WARPSPEC_NO_GPU")
        .env_remove("WARPSPEC_INSTALL_NVRTC")
        .stdin(std::process::Stdio::null())
        .current_dir(repo());
    cmd
}

/// Under `WARPSPEC_CUDA_BACKEND=nvrtc`, a WARPSPEC_NVRTC that does not load stops `--gpu`
/// with the variable named, and even `--install-nvrtc` downloads nothing in its place
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn a_broken_nvrtc_override_is_never_replaced_by_a_download() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check(cache.path(), &["--json", "--install-nvrtc"])
        .env("WARPSPEC_CUDA_BACKEND", "nvrtc")
        .env("WARPSPEC_NVRTC", "/nowhere/libnvrtc.so.13")
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "gpu_unavailable", "{v}");
    let b = &v["gpu_ineligible"]["blockers"][0];
    assert_eq!(b["kind"], "device", "{v}");
    assert_eq!(b["subject"]["kind"], "env", "{v}");
    assert_eq!(b["subject"]["name"], "WARPSPEC_NVRTC", "{v}");
    let hint = b["hint"].as_str().expect("a hint");
    assert!(hint.starts_with("point WARPSPEC_NVRTC at an NVRTC"), "{v}");
    assert!(!hint.contains("WARPSPEC_INSTALL_NVRTC"), "{v}");
    let reason = b["reason"].as_str().expect("a reason");
    assert!(
        reason.starts_with("WARPSPEC_NVRTC=/nowhere/libnvrtc.so.13 does not load"),
        "{v}"
    );
    assert!(!cache.path().join("nvrtc").exists());
}

/// With `WARPSPEC_CUDA_BACKEND` unset the kernels are written as PTX by the built-in emitter,
/// with no note asking for NVRTC and nothing looked up or downloaded: a check with `--json`
/// (or any run without a terminal) never asks, whether or not this machine has NVRTC. A model
/// with 128-bit integers takes the same path
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn the_default_cuda_backend_writes_ptx_and_fetches_nothing() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    for spec in [&["tests/specs/Jugs.tla"][..], &WIDE[..]] {
        let out = nvrtc_check_of(spec, cache.path(), &["--json"])
            .env_remove("WARPSPEC_NVRTC")
            .output()
            .expect("run warpspec");
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{spec:?}: {v}");
        assert_eq!(v["result"], "built", "{v}");
        assert_eq!(
            Path::new(v["cache"]["dir"].as_str().expect("a dir")),
            cache.path().join("v1/ptx"),
            "{v}"
        );
        let notes = v["notes"].to_string();
        assert!(
            notes.contains("with the built-in direct PTX emitter"),
            "{v}"
        );
        assert!(
            !notes.contains("NVRTC") && !notes.contains("install-nvrtc"),
            "{v}"
        );
    }
    assert!(!cache.path().join("v1/cuda").exists());
    assert!(!cache.path().join("nvrtc").exists());
}

/// A download `--install-nvrtc` asks for that fails (here a `curl` that cannot connect), for a
/// model the direct PTX emitter refuses (an arch older than sm_70), is named among the
/// check's blockers, ahead of the refusal. Linux only, where warpspec pins a download and the
/// fake `curl` runs. Skipped where an NVRTC is installed
#[test]
#[cfg(target_os = "linux")]
fn a_failed_nvrtc_download_is_named_where_direct_ptx_refuses() {
    use std::os::unix::fs::PermissionsExt;

    if let Ok(n) = warpspec_cuda::nvrtc::Nvrtc::load() {
        eprintln!(
            "skipped: this machine has NVRTC at {} ({})",
            n.path,
            n.source.name()
        );
        return;
    }
    let bin = tempfile::tempdir().expect("a temporary directory");
    let curl = bin.path().join("curl");
    std::fs::write(
        &curl,
        "#!/bin/sh\necho 'curl: (7) Failed to connect' >&2\nexit 7\n",
    )
    .expect("write the fake curl");
    std::fs::set_permissions(&curl, std::fs::Permissions::from_mode(0o755))
        .expect("make the fake curl executable");
    let path = std::env::join_paths(std::iter::once(bin.path().to_path_buf()).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .expect("a PATH");
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check(cache.path(), &["--json", "--install-nvrtc"])
        .env_remove("WARPSPEC_NVRTC")
        .env("WARPSPEC_ARCH", "sm_61")
        .env("PATH", &path)
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    let reasons: Vec<&str> = v["gpu_ineligible"]["blockers"]
        .as_array()
        .expect("blockers")
        .iter()
        .map(|b| b["reason"].as_str().expect("a reason"))
        .collect();
    assert_eq!(reasons.len(), 2, "{v}");
    assert!(
        reasons[0].starts_with("could not install NVRTC")
            && reasons[0].contains("curl")
            && reasons[0].contains("Failed to connect"),
        "{v}"
    );
    assert_eq!(
        reasons[1], "the direct PTX backend targets sm_70 and newer, not sm_61",
        "{v}"
    );
}

/// A model whose state packs into a 124-bit integer, which the direct PTX backend holds as a
/// pair of 64-bit integers on every platform, and NVRTC as an `__int128` off Windows
#[cfg(not(all(target_os = "macos", feature = "metal")))]
const WIDE: [&str; 2] = [
    "specs/regress/VariantMsgs.tla",
    "specs/regress/VariantMsgsTrace.cfg",
];

/// What the direct PTX emitter refuses, an arch older than sm_70, the default backend hands
/// to NVRTC, found only then: where NVRTC compiles it the check says why it did, and
/// otherwise the refusal names both reasons, downloading nothing without consent
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn the_default_cuda_backend_takes_nvrtc_for_what_direct_ptx_refuses() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check(cache.path(), &["--json"])
        .env("WARPSPEC_ARCH", "sm_61")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    let refusal = "the direct PTX backend targets sm_70 and newer, not sm_61";
    if out.status.code() == Some(0) {
        assert_eq!(v["result"], "built", "{v}");
        assert_eq!(
            Path::new(v["cache"]["dir"].as_str().expect("a dir")),
            cache.path().join("v1/cuda"),
            "{v}"
        );
        assert!(
            v["notes"].to_string().contains(&format!(
                "compiled with NVRTC: the direct PTX backend cannot run this model ({refusal})"
            )),
            "{v}"
        );
    } else {
        // no NVRTC, or one too new for sm_61: both reasons, the PTX emitter's among them
        assert_eq!(v["gpu_ineligible"]["outcome"], "refused", "{v}");
        let reasons: Vec<&str> = v["gpu_ineligible"]["blockers"]
            .as_array()
            .expect("blockers")
            .iter()
            .map(|b| b["reason"].as_str().expect("a reason"))
            .collect();
        assert_eq!(reasons.len(), 2, "{v}");
        assert!(reasons.contains(&refusal), "{v}");
    }
    assert!(!cache.path().join("nvrtc").exists());
    let ptx = cache.path().join("v1/ptx");
    assert!(
        !ptx.exists() || std::fs::read_dir(&ptx).expect("ptx/").next().is_none(),
        "{v}"
    );
}

/// `WARPSPEC_CUDA_BACKEND=ptx` on a GPU older than sm_70 refuses the model with advice the
/// check can follow: NVRTC compiles for it only once that setting is unset, so the hint says
/// that before naming any download
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn direct_ptx_alone_on_an_old_gpu_says_to_unset_the_backend() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check(cache.path(), &["--json", "--install-nvrtc"])
        .env("WARPSPEC_CUDA_BACKEND", "ptx")
        .env("WARPSPEC_ARCH", "sm_61")
        .env_remove("WARPSPEC_NVRTC")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    let blockers = v["gpu_ineligible"]["blockers"]
        .as_array()
        .expect("blockers");
    assert_eq!(blockers.len(), 1, "{v}");
    let b = &blockers[0];
    assert_eq!(
        b["reason"], "the direct PTX backend targets sm_70 and newer, not sm_61",
        "{v}"
    );
    let hint = b["hint"].as_str().expect("a hint");
    assert!(
        hint.starts_with("unset WARPSPEC_CUDA_BACKEND (or set it to nvrtc)"),
        "{v}"
    );
    assert!(
        hint.ends_with("or set WARPSPEC_ARCH if the GPU is not sm_61"),
        "{v}"
    );
    // the flag never downloads where the backend cannot use NVRTC
    assert!(!cache.path().join("nvrtc").exists());
}

/// A liveness check on a GPU older than sm_70 offers no NVRTC download and no backend change:
/// CUDA runs the liveness pass only with the direct PTX backend's kernels, so `--install-nvrtc`
/// downloads nothing and no hint names it
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn a_liveness_check_on_an_old_gpu_offers_no_nvrtc() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check_of(
        &[
            "tests/specs/tier0_liveness/Cycle.tla",
            "tests/specs/tier0_liveness/CycleOften.cfg",
        ],
        cache.path(),
        &["--json", "--install-nvrtc"],
    )
    .env("WARPSPEC_ARCH", "sm_61")
    .env_remove("WARPSPEC_NVRTC")
    .env_remove("WARPSPEC_CUDA_BACKEND")
    .output()
    .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    let blockers = v["gpu_ineligible"]["blockers"]
        .as_array()
        .expect("blockers");
    assert_eq!(
        blockers[0]["reason"], "the direct PTX backend targets sm_70 and newer, not sm_61",
        "{v}"
    );
    assert_eq!(
        blockers[0]["hint"],
        "check on the CPU, as CUDA runs the liveness pass only with the direct PTX backend's kernels, which no NVRTC replaces; or set WARPSPEC_ARCH if the GPU is not sm_61",
        "{v}"
    );
    // WARPSPEC_CUDA_BACKEND is unset and direct PTX has refused, so only skipping helps
    assert_eq!(blockers.len(), 2, "{v}");
    assert_eq!(blockers[1]["kind"], "liveness", "{v}");
    assert_eq!(
        blockers[1]["hint"],
        "rerun with --skip-liveness to check safety on the GPU, leaving the liveness PROPERTIES unchecked",
        "{v}"
    );
    assert!(!cache.path().join("nvrtc").exists());
}

/// `WARPSPEC_CUDA_BACKEND=ptx` writes a model with a 124-bit state variable as PTX, its
/// 128-bit integers in register pairs, on Windows too, whose NVRTC has no 128-bit integers
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn direct_ptx_writes_a_128_bit_model() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check_of(&WIDE, cache.path(), &["--json"])
        .env("WARPSPEC_CUDA_BACKEND", "ptx")
        .env("WARPSPEC_ARCH", "sm_89")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["result"], "built", "{v}");
    assert!(v["gpu_ineligible"].is_null(), "{v}");
    let key = v["cache"]["key"].as_str().expect("a key");
    let text =
        std::fs::read_to_string(cache.path().join(format!("v1/ptx/{key}.ptx"))).expect("the PTX");
    // the 128-bit subtraction in Next borrows from the low half into the high
    assert!(
        text.contains("sub.cc.u64") && text.contains("subc.u64"),
        "{text:.300}"
    );
}

/// `--simulate` writes its kernels as PTX too, so a GPU simulation needs no NVRTC: with none
/// to load, unset and under `WARPSPEC_CUDA_BACKEND=ptx`, the build writes the simulation's
/// kernels under `ptx/`, keyed apart from the search's
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn direct_ptx_writes_the_simulation_without_nvrtc() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let build = |backend: Option<&str>, extra: &[&str]| {
        let mut cmd = nvrtc_check(cache.path(), extra);
        cmd.env("WARPSPEC_ARCH", "sm_89")
            .env("WARPSPEC_NVRTC", "/nowhere/libnvrtc.so.13")
            .env("CUDA_HOME", "/nowhere");
        if let Some(b) = backend {
            cmd.env("WARPSPEC_CUDA_BACKEND", b);
        }
        let out = cmd.output().expect("run warpspec");
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["result"], "built", "{v}");
        assert!(v["gpu_ineligible"].is_null(), "{v}");
        assert!(
            v["notes"]
                .to_string()
                .contains("with the built-in direct PTX emitter"),
            "{v}"
        );
        v
    };
    for backend in [None, Some("ptx")] {
        let v = build(backend, &["--simulate", "--json"]);
        let key = v["cache"]["key"].as_str().expect("a key");
        let text = std::fs::read_to_string(cache.path().join(format!("v1/ptx/{key}.ptx")))
            .expect("the PTX");
        for k in [
            "ws_sim_init",
            "ws_sim_start",
            "ws_sim_walk",
            "ws_sim_replay",
        ] {
            assert!(text.contains(&format!(".entry {k}(")), "{k} is missing");
        }
        assert!(
            !text.contains(".entry ws_expand("),
            "only the simulation's kernels"
        );
    }
    let search = build(Some("ptx"), &["--json"]);
    let simulate = build(Some("ptx"), &["--simulate", "--json"]);
    assert_eq!(simulate["cache"]["hit"], true, "{simulate}");
    assert_ne!(search["cache"]["key"], simulate["cache"]["key"]);
    assert!(!cache.path().join("v1/cuda").exists());
}

/// `WARPSPEC_CUDA_BACKEND=ptx` writes the kernels as PTX even where NVRTC is installed, and
/// caches them under `ptx/`, apart from NVRTC's `cuda/`: an NVRTC build of the same model
/// (where there is one) keys and stores its own, and a second PTX check reads its PTX back,
/// keyed by the model, so it lowers and emits nothing
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn direct_ptx_kernels_cache_apart_from_nvrtc() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let ptx = || {
        let out = nvrtc_check(cache.path(), &["--json"])
            .env("WARPSPEC_CUDA_BACKEND", "ptx")
            .env("WARPSPEC_ARCH", "sm_89")
            .output()
            .expect("run warpspec");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        json(&out)
    };
    let cold = ptx();
    assert_eq!(cold["result"], "built", "{cold}");
    assert_eq!(cold["cache"]["hit"], false, "{cold}");
    let dir = cache.path().join("v1/ptx");
    assert_eq!(
        Path::new(cold["cache"]["dir"].as_str().expect("a dir")),
        dir,
        "{cold}"
    );
    let key = cold["cache"]["key"].as_str().expect("a key").to_string();
    let text = std::fs::read_to_string(dir.join(format!("{key}.ptx"))).expect("the PTX");
    assert!(text.contains(".target sm_89"), "{text:.200}");
    for k in [
        "ws_seed",
        "ws_expand",
        "ws_check",
        "ws_filter",
        "ws_vinsert",
        "ws_fingerprints",
    ] {
        assert!(text.contains(&format!(".entry {k}(")), "{k}");
    }
    let notes = cold["notes"].to_string();
    assert!(!notes.contains("fallback"), "{cold}");
    assert!(
        notes.contains("with the built-in direct PTX emitter"),
        "{cold}"
    );
    assert!(!cache.path().join("v1/cuda").exists());
    let warm = ptx();
    assert_eq!(warm["cache"]["hit"], true, "{warm}");
    assert_eq!(warm["cache"]["key"], key.as_str(), "{warm}");
    // reading the PTX back is all a warm build does
    let build_s = warm["timings"]["build_s"].as_f64().expect("build_s");
    assert!(build_s < 0.05, "{warm}");

    if warpspec_cuda::nvrtc::Nvrtc::load().is_err() {
        eprintln!("no NVRTC here: the NVRTC half is skipped");
        return;
    }
    let out = nvrtc_check(cache.path(), &["--json"])
        .env("WARPSPEC_CUDA_BACKEND", "nvrtc")
        .env("WARPSPEC_ARCH", "sm_89")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(v["result"], "built", "{v}");
    assert_eq!(v["cache"]["hit"], false, "{v}");
    assert_ne!(v["cache"]["key"], key.as_str(), "{v}");
    assert_eq!(
        Path::new(v["cache"]["dir"].as_str().expect("a dir")),
        cache.path().join("v1/cuda"),
        "{v}"
    );
}

/// `warpspec check --install-nvrtc` against NVIDIA's server, on a machine with no NVRTC: the
/// pinned archive downloads, matches its SHA-256 and unpacks NVRTC beside its builtins in the
/// cache, and the check compiles the model's kernels with that copy, which is on no loader
/// path. Needs the network, so run it by name:
/// `cargo test -p warpspec --test check -- --ignored installs_nvidia_s_nvrtc`
#[test]
#[ignore = "downloads about 75-115 MB from NVIDIA"]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn installs_nvidia_s_nvrtc_and_compiles_with_it() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = nvrtc_check(cache.path(), &["--json", "--install-nvrtc"])
        .env("WARPSPEC_CUDA_BACKEND", "nvrtc")
        .env_remove("WARPSPEC_NVRTC")
        .output()
        .expect("run warpspec");
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out);
    assert_eq!(v["result"], "built", "{v}");
    // NVRTC and its builtins land side by side under the cache's nvrtc/ directory, unless
    // discovery found an NVRTC that compiles for sm_120, which leaves nothing to download
    let installed = cache.path().join("nvrtc");
    if !installed.exists() {
        eprintln!("skipped: an NVRTC on this machine compiles for sm_120, so nothing downloaded");
        return;
    }
    let mut files = Vec::new();
    let mut dirs = vec![installed.clone()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).expect("the installed NVRTC") {
            let e = e.expect("an entry");
            if e.file_type().expect("a type").is_dir() {
                dirs.push(e.path());
            } else {
                files.push(e.path());
            }
        }
    }
    let named = |prefix: &str| {
        files.iter().find(|f| {
            f.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().starts_with(prefix))
        })
    };
    let library = named("libnvrtc.so")
        .or_else(|| named("nvrtc64"))
        .unwrap_or_else(|| panic!("no NVRTC library under {}: {files:?}", installed.display()));
    let builtins = named("libnvrtc-builtins")
        .or_else(|| named("nvrtc-builtins64"))
        .unwrap_or_else(|| panic!("no builtins under {}: {files:?}", installed.display()));
    assert_eq!(library.parent(), builtins.parent(), "{files:?}");
}

/// `--build-only` for an arch, on a machine with NVRTC and no GPU: the model compiles in this
/// process, with no runner built, and a second check of it loads the kernels from the cache
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn nvrtc_builds_kernels_ahead_without_a_gpu() {
    let nvrtc = match warpspec_cuda::nvrtc::Nvrtc::load() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipped: no NVRTC on this machine ({e})");
            return;
        }
    };
    // the newest target this NVRTC has, so the test runs with whichever toolkit is installed
    let archs = nvrtc.supported_archs().expect("NVRTC lists its targets");
    let arch = format!("sm_{}", archs.last().expect("a target"));
    let cache = tempfile::tempdir().expect("a temporary directory");
    let build = || {
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args([
                "check",
                "tests/specs/Jugs.tla",
                "--gpu",
                "--build-only",
                "--json",
            ])
            .arg("--cache-dir")
            .arg(cache.path())
            .env("WARPSPEC_ARCH", &arch)
            .env("WARPSPEC_CUDA_BACKEND", "nvrtc")
            .env_remove("WARPSPEC_NO_GPU")
            .current_dir(repo())
            .output()
            .expect("run warpspec");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        json(&out)
    };
    let cold = build();
    assert_eq!(cold["result"], "built", "{cold}");
    assert_eq!(cold["backend"], "gpu", "{cold}");
    assert_eq!(cold["cache"]["hit"], false, "{cold}");
    let key = cold["cache"]["key"].as_str().expect("a cache key");
    let kernels = cache.path().join("v1/cuda");
    assert_eq!(
        Path::new(cold["cache"]["dir"].as_str().expect("a dir")),
        kernels
    );
    let cubin = std::fs::read(kernels.join(format!("{key}.cubin"))).expect("the CUBIN");
    assert_eq!(&cubin[..12], b"WSCUBIN1\x7fELF");
    let ptx = std::fs::read_to_string(kernels.join(format!("{key}.ptx"))).expect("the PTX");
    for k in [
        "ws_seed",
        "ws_expand",
        "ws_check",
        "ws_filter",
        "ws_vinsert",
        "ws_fingerprints",
    ] {
        assert!(
            ptx.contains(&format!(".entry {k}(")),
            "{k} is missing from the PTX"
        );
    }
    // nothing of the per-spec runner: no model directory and no cargo target
    assert!(!cache.path().join("v1/models").exists());
    assert!(!cache.path().join("v1/target").exists());

    let warm = build();
    assert_eq!(warm["cache"]["hit"], true, "{warm}");
    assert_eq!(warm["cache"]["key"], key, "{warm}");
}

/// A target the installed NVRTC does not compile for stops `--gpu` with the toolkit and the
/// targets it has named, not as a fault in the model's lowering
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn nvrtc_names_a_target_it_does_not_support() {
    if let Err(e) = warpspec_cuda::nvrtc::Nvrtc::load() {
        eprintln!("skipped: no NVRTC on this machine ({e})");
        return;
    }
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .args([
            "check",
            "tests/specs/Jugs.tla",
            "--gpu",
            "--build-only",
            "--json",
        ])
        .arg("--cache-dir")
        .arg(cache.path())
        .env("WARPSPEC_ARCH", "sm_10")
        .env("WARPSPEC_CUDA_BACKEND", "nvrtc")
        .env_remove("WARPSPEC_NO_GPU")
        .current_dir(repo())
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["error"]["kind"], "gpu_unavailable", "{v}");
    let b = &v["gpu_ineligible"]["blockers"][0];
    assert_eq!(b["kind"], "device", "{v}");
    assert_eq!(b["subject"]["name"], "WARPSPEC_ARCH", "{v}");
    let reason = b["reason"].as_str().expect("a reason");
    assert!(
        reason.contains("does not compile for sm_10; it supports sm_"),
        "{v}"
    );
}

/// A violation the exhaustive CUDA search finds gets its counterexample trace from the
/// zero-rustc CPU runner, with no cargo on PATH: the search's rerun lowers the model for the
/// Cranelift JIT as a CPU check does. Skipped where no CUDA device runs the search
#[test]
#[cfg(target_os = "linux")]
fn a_cuda_violation_is_traced_without_cargo() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .args(["check", "tests/specs/Jugs.tla", "--gpu", "--json"])
        .arg("--cache-dir")
        .arg(cache.path())
        // cargo and rustup live under ~/.cargo/bin, which this PATH leaves out
        .env("PATH", "/usr/bin:/bin")
        .env_remove("WARPSPEC_CUDA_BACKEND")
        .env_remove("WARPSPEC_CPU_BACKEND")
        .env_remove("WARPSPEC_NO_GPU")
        .env_remove("WARPSPEC_ARCH")
        .env_remove("WARPSPEC_INSTALL_NVRTC")
        .stdin(std::process::Stdio::null())
        .current_dir(repo())
        .output()
        .expect("run warpspec");
    let v = json(&out);
    if v["error"]["kind"] == "gpu_unavailable" {
        eprintln!("skipped: no CUDA device runs the search here: {v}");
        return;
    }
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["backend"], "gpu", "{v}");
    assert_eq!(v["violation"]["property"], "NotSolved", "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert!(v["trace"].as_array().is_some_and(|t| t.len() > 1), "{v}");
    assert!(
        v["notes"]
            .to_string()
            .contains("the CPU runner reconstructed its trace"),
        "{v}"
    );
}

/// A model that checks the states its CONSTRAINT prunes, as TLC does, builds for direct PTX
/// and NVRTC, whose kernels make those checks and whose trace kernels end a counterexample at
/// the pruned state; where a CUDA device runs the search it finds TLC's violation with the
/// CPU runner's trace, reconstructed on the GPU
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn pruned_state_checks_run_on_the_gpu() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let check = |extra: &[&str], env: &[(&str, &str)]| {
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args(["check", "specs/regress/TracePruned.tla", "--json"])
            .args(extra)
            .arg("--cache-dir")
            .arg(cache.path())
            .envs(env.iter().copied())
            .env_remove("WARPSPEC_NO_GPU")
            .env_remove("WARPSPEC_INSTALL_NVRTC")
            .stdin(std::process::Stdio::null())
            .current_dir(repo())
            .output()
            .expect("run warpspec");
        (out.status.code(), json(&out))
    };

    let built = |backend: &str, arch: &str, dir: &str| {
        let (code, v) = check(
            &["--gpu", "--build-only"],
            &[("WARPSPEC_ARCH", arch), ("WARPSPEC_CUDA_BACKEND", backend)],
        );
        assert_eq!(code, Some(0), "{v}");
        assert_eq!(v["result"], "built", "{v}");
        assert!(v["gpu_ineligible"].is_null(), "{v}");
        let key = v["cache"]["key"].as_str().expect("a cache key");
        let ptx =
            std::fs::read_to_string(cache.path().join("v1").join(dir).join(format!("{key}.ptx")))
                .expect("the PTX");
        for k in ["ws_expand", "ws_tr_eval", "ws_tr_count", "ws_tr_emit"] {
            assert!(
                ptx.contains(&format!(".entry {k}(")),
                "{backend}: {k} is missing"
            );
        }
    };
    built("ptx", "sm_89", "ptx");
    match warpspec_cuda::nvrtc::Nvrtc::load() {
        Ok(nvrtc) => {
            let archs = nvrtc.supported_archs().expect("NVRTC lists its targets");
            built(
                "nvrtc",
                &format!("sm_{}", archs.last().expect("a target")),
                "cuda",
            );
        }
        Err(e) => eprintln!("no NVRTC on this machine ({e}): the NVRTC build is skipped"),
    }

    // TLC: Inv is violated at x = 4, a successor Small prunes
    let (code, cpu) = check(&["--cpu"], &[]);
    assert_eq!(code, Some(12), "{cpu}");
    assert_eq!(cpu["violation"]["property"], "Inv", "{cpu}");
    let trace = cpu["trace"].as_array().expect("a trace");
    assert_eq!(trace.len(), 3, "{cpu}");
    assert_eq!(trace[2]["pruned"], true, "{cpu}");
    assert_eq!(trace[2]["tla"]["r"], "[a |-> 4, b |-> \"hi\"]", "{cpu}");

    let (code, v) = check(&["--gpu"], &[]);
    if v["error"]["kind"] == "gpu_unavailable" {
        eprintln!("skipped: no CUDA device runs the search here: {v}");
        return;
    }
    assert_eq!(code, Some(12), "{v}");
    assert_eq!(v["backend"], "gpu", "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    assert_eq!(v["trace"], cpu["trace"], "{v}");
    assert!(
        !v["notes"].to_string().contains("the CPU runner"),
        "the GPU traces it: {v}"
    );
}

/// Init's only state is one the CONSTRAINT prunes, and it fails Inv: TLC reports it, so every
/// CUDA search and the simulation must too, though the GPU has no initial state to expand.
/// Skipped where no CUDA device runs the search
#[test]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn an_initial_state_the_constraint_prunes_fails_on_cuda() {
    let cache = tempfile::tempdir().expect("a temporary directory");
    let spill = tempfile::tempdir().expect("a spill directory");
    let spill = spill.path().to_str().expect("utf-8 path");
    let cpu = json(&run(&[
        "check",
        "specs/regress/SpillAllPruned.tla",
        "--cpu",
        "--json",
    ]));
    assert_eq!(cpu["violation"]["property"], "Inv", "{cpu}");
    for extra in [
        &[][..],
        &["--compact", "1024"][..],
        &["--compact", "1024", "--spill", spill][..],
        &["--simulate"][..],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .args([
                "check",
                "specs/regress/SpillAllPruned.tla",
                "--gpu",
                "--json",
            ])
            .args(extra)
            .arg("--cache-dir")
            .arg(cache.path())
            .env_remove("WARPSPEC_CUDA_BACKEND")
            .env_remove("WARPSPEC_NO_GPU")
            .env_remove("WARPSPEC_ARCH")
            .stdin(std::process::Stdio::null())
            .current_dir(repo())
            .output()
            .expect("run warpspec");
        let v = json(&out);
        if v["error"]["kind"] == "gpu_unavailable" {
            eprintln!("skipped: no CUDA device runs the search here: {v}");
            return;
        }
        assert_eq!(out.status.code(), Some(12), "{extra:?}: {v}");
        assert_eq!(v["backend"], "gpu", "{extra:?}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{extra:?}: {v}");
        assert_eq!(v["trace"], cpu["trace"], "{extra:?}: {v}");
    }
}

/// The generator's `--gpu-eligibility`: what keeps a model off the GPU, named and placed in
/// the spec, with how to make it GPU-eligible
#[test]
fn generator_names_what_keeps_a_model_off_the_gpu() {
    let dir = tempfile::tempdir().expect("temp dir");
    let generate = |spec: &str, cfg: &str, extra: &[&str]| -> Value {
        let gpu = dir.path().join("gpu.json");
        let status = gen_cmd()
            .arg(repo().join(spec))
            .arg(repo().join(cfg))
            .arg(dir.path().join("model.rs"))
            .arg("--gpu-eligibility")
            .arg(&gpu)
            .args(extra)
            .output()
            .expect("run tla-gpu-gen");
        assert!(
            status.status.success(),
            "{spec}: {}",
            String::from_utf8_lossy(&status.stderr)
        );
        serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON")
    };
    let msl = dir.path().join("model.metal");
    let meta = msl.with_extension("json");
    let msl = msl.to_str().expect("utf-8 path");

    // a model Metal holds leaves its MSL, for the next model to replace or remove
    generate(
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        &["--skip-liveness", "--emit-msl", msl],
    );
    assert!(Path::new(msl).exists() && meta.exists());

    // only the CPU lowering writes the IR, so a refused MSL lowering leaves a `.lir` beside it
    let lir = Path::new(msl).with_extension("lir");
    std::fs::write(&lir, "not the generator's").expect("write the file");

    // box's 15 records take 124 bits, which MSL holds in its prelude's two-word integers
    let v = generate(
        "specs/regress/VariantMsgs.tla",
        "specs/regress/VariantMsgsTrace.cfg",
        &["--emit-msl", msl],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    assert!(
        std::fs::read_to_string(msl)
            .expect("the MSL")
            .contains("ws_u128"),
        "the 124-bit sequence is a ws_u128"
    );

    // a model the MSL lowering refuses leaves no MSL, not even the last model's: Metal's
    // liveness pass skips the checks TLC makes on the states a constraint prunes
    let v = generate(
        "specs/regress/PrunedStart.tla",
        "specs/regress/PrunedStartProp.cfg",
        &["--emit-msl", msl],
    );
    assert_eq!(v["blockers"].as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(v["blockers"][0]["kind"], "pruned_checks", "{v}");
    assert_eq!(v["blockers"][0]["subject"]["name"], "Small", "{v}");
    assert_eq!(
        v["blockers"][0]["reason"],
        "CONSTRAINT Small prunes states TLC still checks (Low), which the Metal liveness pass skips",
        "{v}"
    );
    assert!(
        !Path::new(msl).exists() && !meta.exists(),
        "no MSL, not even the last model's, for a model Metal cannot check"
    );
    assert_eq!(
        std::fs::read_to_string(&lir).expect("the file beside the MSL"),
        "not the generator's"
    );

    // the lowerings check the states a constraint prunes, so a model that has them lowers
    // for Metal and CUDA; cuda-oxide's kernels skip those checks, which keeps it off them with
    // the constraint named and the checks it prunes past
    let cu = dir.path().join("model.cu");
    let cu = cu.to_str().expect("utf-8 path");
    for lower in [&["--emit-msl", msl][..], &["--emit-cuda", cu][..]] {
        let v = generate(
            "specs/regress/PrunedChecks.tla",
            "specs/regress/PrunedChecksAction.cfg",
            lower,
        );
        assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
        assert!(
            std::fs::read_to_string(lower[1])
                .expect("the lowered code")
                .contains(".pruned("),
            "{} checks the pruned states",
            lower[0]
        );
    }
    let v = generate(
        "specs/regress/PrunedChecks.tla",
        "specs/regress/PrunedChecksAction.cfg",
        &[],
    );
    let b = &v["blockers"][0];
    assert_eq!(v["blockers"].as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(b["kind"], "pruned_checks", "{v}");
    assert_eq!(b["subject"]["kind"], "operator", "{v}");
    assert_eq!(b["subject"]["name"], "StepOk", "{v}");
    assert_eq!(b["location"]["line"], 16, "{v}");
    assert_eq!(
        b["reason"],
        "ACTION_CONSTRAINT StepOk prunes states TLC still checks (Inv), which cuda-oxide's kernels skip",
        "{v}"
    );

    // the eligibility file may not take the MSL metadata's place
    let out = gen_cmd()
        .arg(repo().join("specs/regress/LiveCounter.tla"))
        .arg(repo().join("specs/regress/LiveCounter.cfg"))
        .arg(dir.path().join("model.rs"))
        .args(["--emit-msl", msl, "--gpu-eligibility"])
        .arg(&meta)
        .output()
        .expect("run tla-gpu-gen");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("is the same file as --emit-msl's metadata"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // a layout the trace decoder refuses costs only the GPU trace, so Metal still searches
    let specs = tempfile::tempdir().expect("temp dir");
    let long = long_seq_spec(specs.path());
    let long = long.to_str().expect("utf-8 temp dir");
    let v = generate(long, &long.replace(".tla", ".cfg"), &["--emit-msl", msl]);
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(&meta).expect("metadata")).expect("JSON");
    assert!(Path::new(msl).exists() && m["layout"].is_null(), "{m}");
    assert_eq!(
        m["layout_error"],
        "variable x: a sequence of up to 65538 elements, past the 65536 a state can hold",
        "{m}"
    );

    // the CUDA lowering holds 128 bits too, so nothing keeps it off cuda-oxide either
    let v = generate(
        "specs/regress/VariantMsgs.tla",
        "specs/regress/VariantMsgsTrace.cfg",
        &[],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");

    // each liveness PROPERTY, at its definition; --skip-liveness leaves none
    let v = generate(
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        &[],
    );
    let names: Vec<(&str, u64)> = v["blockers"]
        .as_array()
        .expect("blockers")
        .iter()
        .map(|b| {
            assert_eq!(b["kind"], "liveness", "{v}");
            assert_eq!(b["subject"]["kind"], "property", "{v}");
            (
                b["subject"]["name"].as_str().expect("name"),
                b["location"]["line"].as_u64().expect("line"),
            )
        })
        .collect();
    assert_eq!(
        names,
        [
            ("ReachesN", 16),
            ("InfOftenZero", 17),
            ("ZeroLeadsToN", 18),
            ("Steps", 19)
        ]
    );
    let v = generate(
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        &["--skip-liveness"],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    // Metal runs the liveness pass its lowering translated, so nothing keeps it off
    let v = generate(
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        &["--emit-msl", msl],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(&meta).expect("metadata")).expect("JSON");
    assert_eq!(
        m["liveness"]["lowered"]["checks"].as_array().map(Vec::len),
        Some(3),
        "{m}"
    );
    // and so does CUDA, with the kernels warpspec-ptx writes
    let cu_live = dir.path().join("live.cu");
    let v = generate(
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        &["--emit-cuda", cu_live.to_str().expect("utf-8 path")],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    let m: Value = serde_json::from_str(
        &std::fs::read_to_string(cu_live.with_extension("json")).expect("metadata"),
    )
    .expect("JSON");
    assert_eq!(
        m["liveness"]["lowered"]["checks"].as_array().map(Vec::len),
        Some(3),
        "{m}"
    );

    // but not under a SYMMETRY, whose classes its pass does not reduce by
    let spec = dir.path().join("SymOwner.tla");
    std::fs::write(
        &spec,
        "---- MODULE SymOwner ----\nEXTENDS TLC\nCONSTANTS A, B\nVARIABLE owner\n\
         Init == owner \\in {A, B}\nNext == owner' \\in {A, B}\n\
         Spec == Init /\\ [][Next]_owner\nPerms == Permutations({A, B})\n\
         Owned == [][owner' \\in {A, B}]_owner\n====\n",
    )
    .expect("write SymOwner.tla");
    let cfg = dir.path().join("SymOwner.cfg");
    std::fs::write(
        &cfg,
        "CONSTANTS A = A B = B\nSPECIFICATION Spec\nSYMMETRY Perms\nPROPERTY Owned\n",
    )
    .expect("write SymOwner.cfg");
    let v = generate(
        spec.to_str().expect("utf-8 path"),
        cfg.to_str().expect("utf-8 path"),
        &["--emit-msl", msl],
    );
    let b = &v["blockers"][0];
    assert_eq!(v["blockers"].as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(
        (&b["kind"], &b["subject"]["name"]),
        (&"liveness".into(), &"Owned".into()),
        "{v}"
    );
    assert!(
        b["reason"].as_str().expect("reason").contains("SYMMETRY"),
        "{v}"
    );
    assert!(
        b["hint"].as_str().expect("hint").contains("drop SYMMETRY"),
        "{v}"
    );
    // nor CUDA's
    let v = generate(
        spec.to_str().expect("utf-8 path"),
        cfg.to_str().expect("utf-8 path"),
        &["--emit-cuda", cu_live.to_str().expect("utf-8 path")],
    );
    let b = &v["blockers"][0];
    assert_eq!(
        (&b["kind"], &b["subject"]["name"]),
        (&"liveness".into(), &"Owned".into()),
        "{v}"
    );
    assert!(
        b["reason"]
            .as_str()
            .expect("reason")
            .contains("CUDA backend does not run"),
        "{v}"
    );

    // a PROPERTY that folds to TRUE leaves the liveness pass nothing to check
    let spec = dir.path().join("Toggle.tla");
    std::fs::write(
        &spec,
        "---- MODULE Toggle ----\nVARIABLE b\nInit == b = FALSE\nNext == b' = ~b\n\
         Spec == Init /\\ [][Next]_b\nTrivial == <>TRUE\n====\n",
    )
    .expect("write Toggle.tla");
    let cfg = dir.path().join("Toggle.cfg");
    std::fs::write(&cfg, "SPECIFICATION Spec\nPROPERTY Trivial\n").expect("write Toggle.cfg");
    let v = generate(
        spec.to_str().expect("utf-8 path"),
        cfg.to_str().expect("utf-8 path"),
        &[],
    );
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
}

/// The Metal backend: the model lowered to MSL and searched in-process, with no runner build
#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal {
    use super::*;

    /// PaxosCommit with RM = 2 and 3 acceptors: TLC finds 1,321,761 distinct states,
    /// 16,959,159 generated, depth 28
    const PAXOS_COMMIT: [&str; 2] = [
        "specs/paxos_commit/PaxosCommit.tla",
        "specs/paxos_commit/PaxosCommit.cfg",
    ];
    const PAXOS_COMMIT_COUNTS: (u64, u64, u64) = (1_321_761, 16_959_159, 28);

    #[test]
    fn an_append_stored_past_its_operands_cap_keeps_the_successor_on_metal() {
        let out = run(&[
            "check",
            "tests/specs/PrunedAppendWide.tla",
            "--gpu",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(11), "{v}");
        assert_eq!(v["backend"], "metal", "{v}");
        let trace = v["trace"].as_array().expect("a trace");
        assert_eq!(trace.len(), 2, "{v}");
        assert_eq!(
            trace[1]["vars"]["t"].as_array().map(Vec::len),
            Some(26),
            "{v}"
        );
    }

    #[test]
    fn paxos_commit_matches_tlc_on_metal() {
        let out = run(&["check", PAXOS_COMMIT[0], PAXOS_COMMIT[1], "--gpu", "--json"]);
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["backend"], "metal");
        assert!(
            v["device"].as_str().expect("device").ends_with("(Metal)"),
            "{v}"
        );
        assert_eq!(counts(&v), PAXOS_COMMIT_COUNTS);
        // no runner was built or cached
        assert!(v["cache"].is_null(), "{v}");
    }

    #[test]
    fn metal_refuses_the_modes_a_view_breaks() {
        // the compact set checks invariants before it drops views it holds, and the generated
        // Init keeps one state per view, so neither runs, on Metal as on the CPU
        for (mode, why) in [
            (&["--compact", "4096"][..], "--compact under the cfg's VIEW"),
            (&["--simulate"][..], "--simulate under the cfg's VIEW"),
        ] {
            let out = run(&[
                &[
                    "check",
                    "tests/specs/Countdown.tla",
                    "tests/specs/CountdownView.cfg",
                    "--gpu",
                    "--json",
                ][..],
                mode,
            ]
            .concat());
            let v = json(&out);
            assert_eq!(out.status.code(), Some(1), "{mode:?}: {v}");
            assert!(
                v["error"]["message"].to_string().contains(why),
                "{mode:?}: {v}"
            );
        }
    }

    #[test]
    fn ewd998_pruned_checks_run_on_metal() {
        // EWD998's CONSTRAINT prunes states TLC still checks, which the Metal lowering checks
        // too, so Metal searches it with TLC's counts
        let cfg = [
            "specs/ewd998/EWD998.tla",
            "specs/ewd998/EWD998_N3_safety.cfg",
        ];
        let out = run(&["check", cfg[0], cfg[1], "--gpu", "--json"]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["backend"], "metal", "{v}");
        assert!(v["gpu_ineligible"].is_null(), "{v}");
        assert_eq!(counts(&v), (1_520_618, 11_238_019, 59));
    }

    #[test]
    fn an_initial_state_the_constraint_prunes_fails_on_metal() {
        // Init's only state is one the CONSTRAINT prunes, and it fails Inv: TLC reports it, so
        // every Metal search and the simulation must too, with no initial state to expand
        let spec = "specs/regress/SpillAllPruned.tla";
        let cpu = json(&run(&["check", spec, "--cpu", "--json"]));
        assert_eq!(cpu["violation"]["property"], "Inv", "{cpu}");
        let spill = tempfile::tempdir().expect("a spill directory");
        let spill = spill.path().to_str().expect("utf-8 path");
        for extra in [
            &[][..],
            &["--compact", "1024"][..],
            &["--compact", "1024", "--spill", spill][..],
            &["--simulate"][..],
        ] {
            let args = [&["check", spec, "--gpu", "--json"][..], extra].concat();
            let out = run(&args);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{extra:?}: {v}");
            assert_eq!(v["backend"], "metal", "{extra:?}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{extra:?}: {v}");
            assert_eq!(v["trace"], cpu["trace"], "{extra:?}: {v}");
        }
    }

    #[test]
    fn a_pruned_violation_on_metal_matches_the_cpu() {
        // TLC: Inv is violated at x = 4, a successor Small prunes; Metal traces it to the
        // pruned state as the CPU runner does
        let cfg = [
            "specs/regress/TracePruned.tla",
            "specs/regress/TracePruned.cfg",
        ];
        let cpu = json(&run(&["check", cfg[0], cfg[1], "--cpu", "--json"]));
        let out = run(&["check", cfg[0], cfg[1], "--gpu", "--json"]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(v["trace"], cpu["trace"], "{v}");
        assert_eq!(v["trace"].as_array().map(Vec::len), Some(3), "{v}");
        assert_eq!(v["trace"][2]["pruned"], true, "{v}");
    }

    #[test]
    fn compact_and_spill_on_metal_keep_tlc_counts() {
        // 1,024 buckets hold about 8,000 states, so PaxosCommit's 1.3 M flush the compact set
        // into runs many times, and 64 KiB of host memory sends most runs and chunks to files
        let dir = target().join("spill-cli-metal");
        std::fs::create_dir_all(&dir).expect("spill dir");
        let out = run(&[
            "check",
            PAXOS_COMMIT[0],
            PAXOS_COMMIT[1],
            "--gpu",
            "--compact",
            "1024",
            "--frontier",
            "2^12",
            "--spill",
            dir.to_str().expect("utf-8"),
            "--spill-ram",
            "64K",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["backend"], "metal");
        assert_eq!(counts(&v), PAXOS_COMMIT_COUNTS);
        let spill = &v["runner"]["extra"]["spill"];
        assert!(spill["flushes"].as_u64().expect("flushes") > 100, "{v}");
        assert!(spill["file_runs"].as_u64().expect("file runs") > 0, "{v}");
        assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);

        // without --spill a set too small for the model stops as a capacity error
        let full = run(&[
            "check",
            PAXOS_COMMIT[0],
            PAXOS_COMMIT[1],
            "--gpu",
            "--compact",
            "2^14",
            "--json",
        ]);
        let v = json(&full);
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["error"]["kind"], "capacity", "{v}");
        assert!(
            v["error"]["hint"]
                .as_str()
                .expect("hint")
                .contains("--compact"),
            "{v}"
        );
    }

    #[test]
    fn symmetry_on_metal_keeps_the_orbit_member_init_lists_first() {
        // which member of an orbit is expanded sets the generated count, and parallel seeding
        // raced for it, so one run in a few could pass by luck
        for _ in 0..8 {
            let out = run(&["check", "specs/regress/SymSeedOrder.tla", "--gpu", "--json"]);
            assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
            let v = json(&out);
            assert_eq!(v["backend"], "metal");
            assert_eq!(counts(&v), (64, 192, 1), "{v}");
        }
    }

    #[test]
    fn violation_on_metal_names_the_invariant_with_its_gpu_trace() {
        // a single-invariant check settles and traces on the GPU alone, building no CPU runner
        let dir = tempfile::tempdir().expect("temp dir");
        let one_inv = dir.path().join("OneInv.cfg");
        std::fs::write(&one_inv, "INIT Init\nNEXT Next\nINVARIANT NotSolved\n").expect("write cfg");
        let gpu_only = run(&[
            "check",
            "tests/specs/Jugs.tla",
            one_inv.to_str().expect("utf-8"),
            "--gpu",
            "--json",
        ]);
        assert_eq!(gpu_only.status.code(), Some(12), "{}", stdout(&gpu_only));
        let v = json(&gpu_only);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "NotSolved", "{v}");
        let steps = v["trace"].as_array().expect("trace array");
        assert_eq!(steps.len(), 7, "{v}");
        assert_eq!(steps[6]["vars"]["big"], 4, "{v}");
        assert!(v["cache"].is_null(), "{v}");

        // with multiple invariants, Metal runs the search and hands TLC-order settling and the
        // trace to the CPU runner while keeping Metal as the reported backend
        let out = run(&["check", "tests/specs/Jugs.tla", "--gpu", "--json"]);
        assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "NotSolved");
        let steps = v["trace"].as_array().expect("trace array");
        assert_eq!(steps.len(), 7, "{v}");
        assert_eq!(steps[6]["vars"]["big"], 4, "{v}");

        let bare = run(&[
            "check",
            "tests/specs/Jugs.tla",
            "--gpu",
            "--json",
            "--no-trace",
        ]);
        assert_eq!(bare.status.code(), Some(12));
        let v = json(&bare);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "NotSolved");
        assert!(v["trace"].is_null(), "{v}");
    }

    /// A directory whose `cargo`, `rustc` and `rustup` log their arguments to `calls` and fail
    fn failing_toolchain(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let calls = dir.join("calls");
        for tool in ["cargo", "rustc", "rustup"] {
            let shim = dir.join(tool);
            std::fs::write(
                &shim,
                format!(
                    "#!/bin/sh\necho \"{tool} $*\" >> '{}'\nexit 1\n",
                    calls.display()
                ),
            )
            .expect("write shim");
            std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755))
                .expect("make shim executable");
        }
        calls
    }

    /// `warpspec check --gpu` where the only `cargo` and `rustc` on PATH fail
    fn run_without_rust(dir: &Path, args: &[&str]) -> Output {
        let mut cmd = warpspec(args);
        cmd.env("PATH", format!("{}:/usr/bin:/bin", dir.display()))
            .env("CARGO", dir.join("cargo"))
            .env("RUSTC", dir.join("rustc"))
            .env_remove("RUSTC_WRAPPER")
            .env_remove("RUSTUP_TOOLCHAIN");
        cmd.output().expect("run warpspec")
    }

    /// The trace in a human report: from its `Error:` line up to the times
    fn trace_text(o: &Output) -> String {
        let out = stdout(o);
        let start = out
            .find("Error: ")
            .unwrap_or_else(|| panic!("no trace in {out}"));
        let end = out.find("Times: ").unwrap_or(out.len());
        out[start..end].to_string()
    }

    #[test]
    fn metal_traces_need_no_rust_toolchain() {
        let dir = tempfile::tempdir().expect("temp dir");
        let calls = failing_toolchain(dir.path());

        // a violation with sets, sequences, records, functions and model values, as TLC prints it
        let rich = run_without_rust(
            dir.path(),
            &["check", "specs/regress/TraceRich.tla", "--gpu"],
        );
        assert_eq!(rich.status.code(), Some(12), "{}", stdout(&rich));
        assert!(stdout(&rich).contains("(Metal)"), "{}", stdout(&rich));
        assert_eq!(
            trace_text(&rich),
            r#"Error: Invariant Safe is violated.
Error: The behavior up to this point is:
State 1: <Initial predicate>
/\ pc = (p1 :> "idle" @@ p2 :> "idle" @@ p3 :> "idle")
/\ queue = <<>>
/\ msgs = {}
/\ info = [count |-> 0, last |-> p1, ok |-> FALSE]
/\ seen = <<FALSE, FALSE>>
/\ pair = <<0, "x">>
/\ trail = <<>>
/\ hist = (p1 :> {} @@ p2 :> {} @@ p3 :> {})

State 2: <Enqueue>
/\ pc = (p1 :> "wait" @@ p2 :> "idle" @@ p3 :> "idle")
/\ queue = <<p1>>
/\ msgs = {}
/\ info = [count |-> 0, last |-> p1, ok |-> FALSE]
/\ seen = <<TRUE, FALSE>>
/\ pair = <<0, "x">>
/\ trail = <<>>
/\ hist = (p1 :> {} @@ p2 :> {} @@ p3 :> {})

State 3: <Enqueue>
/\ pc = (p1 :> "wait" @@ p2 :> "wait" @@ p3 :> "idle")
/\ queue = <<p1, p2>>
/\ msgs = {}
/\ info = [count |-> 0, last |-> p1, ok |-> FALSE]
/\ seen = <<TRUE, FALSE>>
/\ pair = <<0, "x">>
/\ trail = <<>>
/\ hist = (p1 :> {} @@ p2 :> {} @@ p3 :> {})

State 4: <Enqueue>
/\ pc = (p1 :> "wait" @@ p2 :> "wait" @@ p3 :> "wait")
/\ queue = <<p1, p2, p3>>
/\ msgs = {}
/\ info = [count |-> 0, last |-> p1, ok |-> FALSE]
/\ seen = <<TRUE, FALSE>>
/\ pair = <<0, "x">>
/\ trail = <<>>
/\ hist = (p1 :> {} @@ p2 :> {} @@ p3 :> {})

State 5: <Send>
/\ pc = (p1 :> "done" @@ p2 :> "wait" @@ p3 :> "wait")
/\ queue = <<p1, p2, p3>>
/\ msgs = {[from |-> p1, val |-> 0]}
/\ info = [count |-> 1, last |-> p1, ok |-> TRUE]
/\ seen = <<TRUE, TRUE>>
/\ pair = <<0, "x">>
/\ trail = <<[who |-> p1, n |-> 0]>>
/\ hist = (p1 :> {0, 7} @@ p2 :> {} @@ p3 :> {})

State 6: <Send>
/\ pc = (p1 :> "done" @@ p2 :> "done" @@ p3 :> "wait")
/\ queue = <<p1, p2, p3>>
/\ msgs = {[from |-> p1, val |-> 0], [from |-> p2, val |-> 1]}
/\ info = [count |-> 2, last |-> p2, ok |-> TRUE]
/\ seen = <<TRUE, FALSE>>
/\ pair = <<0, "x">>
/\ trail = <<[who |-> p1, n |-> 0], [who |-> p2, n |-> 0]>>
/\ hist = (p1 :> {0, 7} @@ p2 :> {1, 7} @@ p3 :> {})
"#
        );

        let dead = run_without_rust(
            dir.path(),
            &[
                "check",
                "specs/regress/TraceDeadlock.tla",
                "--gpu",
                "--json",
            ],
        );
        assert_eq!(dead.status.code(), Some(11), "{}", stdout(&dead));
        let v = json(&dead);
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["result"], "deadlock");
        assert!(v["cache"].is_null(), "{v}");
        assert_eq!(
            v["trace"],
            serde_json::json!([
                {"action": "Initial predicate", "state": 1,
                 "tla": {"owner": "[a |-> None, b |-> None]", "pc": "(P :> 0 @@ Q :> 0)"},
                 "vars": {"owner": {"a": "None", "b": "None"}, "pc": {"P": 0, "Q": 0}}},
                {"action": "Acquire", "call": "Acquire(P)", "slot": 1, "state": 2,
                 "tla": {"owner": "[a |-> P, b |-> None]", "pc": "(P :> 1 @@ Q :> 0)"},
                 "vars": {"owner": {"a": "P", "b": "None"}, "pc": {"P": 1, "Q": 0}}},
                {"action": "Acquire", "call": "Acquire(Q)", "slot": 4, "state": 3,
                 "tla": {"owner": "[a |-> P, b |-> Q]", "pc": "(P :> 1 @@ Q :> 1)"},
                 "vars": {"owner": {"a": "P", "b": "Q"}, "pc": {"P": 1, "Q": 1}}}
            ]),
            "{v}"
        );

        // an error evaluating an invariant, on a lone variable
        let eval = run_without_rust(
            dir.path(),
            &[
                "check",
                "specs/regress/ChooseNone.tla",
                "specs/regress/ChooseNoneInv.cfg",
                "--gpu",
            ],
        );
        assert_eq!(eval.status.code(), Some(76), "{}", stdout(&eval));
        assert_eq!(
            trace_text(&eval),
            "Error: Evaluating invariant InvNone failed.\nError: The behavior up to this point is:\nState 1: <Initial predicate>\nx = 0\n\nState 2: <Next>\nx = 1\nhint: TLC reports an error evaluating this invariant too, such as a failed Assert or a function applied outside its domain\n"
        );

        let logged = std::fs::read_to_string(&calls).unwrap_or_default();
        assert!(
            logged.is_empty(),
            "warpspec ran the Rust toolchain:\n{logged}"
        );
    }

    #[test]
    fn gpu_trace_limit_counts_every_copy_of_a_successor() {
        // TLC counts x' = 1 once for each i, so the level holds three successors before
        // they are deduplicated, and the CPU runner needs a limit of 3 to keep them
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dir.path().join("Repeats.tla"),
            "---- MODULE Repeats ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == (\\E i \\in 1..3 : i > x) /\\ x' = 1\nInv == x = 0\n====\n",
        )
        .expect("write spec");
        std::fs::write(
            dir.path().join("Repeats.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .expect("write cfg");
        let spec = dir.path().join("Repeats.tla");
        let spec = spec.to_str().expect("utf-8 temp dir");

        let short = run(&["check", spec, "--gpu", "--json", "--trace-limit", "2"]);
        assert_eq!(short.status.code(), Some(12), "{}", stdout(&short));
        let v = json(&short);
        assert_eq!(v["backend"], "metal");
        assert!(v["trace"].is_null(), "{v}");
        assert!(
            v["notes"].as_array().expect("notes").contains(&Value::from(
                "no counterexample trace: the trace search passed --trace-limit (2 states); rerun with a higher --trace-limit, which bounds the states the trace search keeps"
            )),
            "{v}"
        );

        let enough = run(&["check", spec, "--gpu", "--json", "--trace-limit", "3"]);
        assert_eq!(enough.status.code(), Some(12), "{}", stdout(&enough));
        let v = json(&enough);
        let steps = v["trace"].as_array().expect("trace");
        assert_eq!(steps.len(), 2, "{v}");
        assert_eq!(steps[1]["vars"]["x"], 1, "{v}");
    }

    #[test]
    fn a_layout_the_gpu_cannot_decode_still_checks_on_metal() {
        let dir = tempfile::tempdir().expect("temp dir");
        let spec = long_seq_spec(dir.path());
        let spec = spec.to_str().expect("utf-8 temp dir");
        let decode_why = "the GPU cannot decode this model's states (variable x: a sequence of up to 65538 elements, past the 65536 a state can hold)";

        // with two invariants, neither Metal nor the zero-rustc CPU runner can decode the state
        // layout to settle which invariant TLC meets first, so the check refuses instead of
        // guessing
        let two_inv = run(&["check", spec, "--gpu", "--json"]);
        assert_eq!(two_inv.status.code(), Some(1), "{}", stdout(&two_inv));
        let v = json(&two_inv);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["error"]["kind"], "generation", "{v}");

        // with a single invariant that keeps the 65,537-element bound, Metal's verdict is
        // settled on the GPU even though no trace can be decoded
        let one_tla = dir.path().join("LongSeqOne.tla");
        std::fs::write(
            &one_tla,
            "---- MODULE LongSeqOne ----\nEXTENDS Naturals, Sequences\nVARIABLE x\nInit == x = <<>>\nNext == Len(x) < 65537 /\\ x' = Append(x, 0)\nInv == x \\in Seq({0}) /\\ Len(x) <= 65537 /\\ x /= <<0, 0>>\n====\n",
        )
        .expect("write spec");
        let one_inv = dir.path().join("LongSeqOne.cfg");
        std::fs::write(
            &one_inv,
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .expect("write cfg");
        let one_tla = one_tla.to_str().expect("utf-8 temp dir");
        let one_inv = one_inv.to_str().expect("utf-8 temp dir");

        let traced = run(&["check", one_tla, one_inv, "--gpu", "--json"]);
        assert_eq!(traced.status.code(), Some(12), "{}", stdout(&traced));
        let v = json(&traced);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert!(v["trace"].is_null(), "{v}");
        let notes = v["notes"].as_array().expect("notes");
        assert!(
            notes
                .iter()
                .any(|n| n.as_str().is_some_and(|s| s.contains(decode_why))),
            "{v}"
        );
        assert!(
            notes.iter().any(|n| n
                .as_str()
                .is_some_and(|s| s.starts_with("no counterexample trace:"))),
            "{v}"
        );

        let untraced = run(&["check", one_tla, one_inv, "--gpu", "--json", "--no-trace"]);
        assert_eq!(untraced.status.code(), Some(12), "{}", stdout(&untraced));
        let v = json(&untraced);
        assert_eq!(v["backend"], "metal", "{v}");
        assert!(
            !v["notes"].as_array().into_iter().flatten().any(|n| n
                .as_str()
                .is_some_and(|n| n.starts_with("no counterexample trace"))),
            "{v}"
        );
    }

    #[test]
    fn full_compact_set_on_metal_still_reports_the_violation() {
        // without the invariant the same search fills its set in the initial level
        let spec = "tests/specs/CompactFull.tla";
        let sized = ["--gpu", "--compact", "16", "--frontier", "2^16", "--json"];
        let mut args = vec!["check", spec, "tests/specs/CompactFullNoInv.cfg"];
        args.extend(sized);
        let v = json(&run(&args));
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["error"]["kind"], "capacity", "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .expect("message")
                .contains("compact set full at depth 0"),
            "{v}"
        );

        // with it, the violation in that level, seeded after the set filled, comes first, as
        // the plain search reports it
        let mut args = vec!["check", spec, "tests/specs/CompactFull.cfg"];
        args.extend(sized);
        let out = run(&args);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["violation"]["property"], "Small", "{v}");
    }

    #[test]
    fn spilled_violation_on_metal_has_its_gpu_trace() {
        // the walk fills a 16-bucket compact set long before the violation, so the search
        // reaches it only by spilling, and the GPU traces it all the same
        let dir = target().join("spill-cli-metal-trace");
        std::fs::create_dir_all(&dir).expect("spill dir");
        let spec = "tests/specs/SpillTrace.tla";
        let spilled = ["--spill", dir.to_str().expect("utf-8"), "--spill-ram", "0"];
        let mut args = vec![
            "check",
            spec,
            "--gpu",
            "--compact",
            "16",
            "--frontier",
            "64",
        ];
        args.extend(spilled);
        args.push("--json");
        let out = run(&args);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["violation"]["property"], "NotFar", "{v}");
        let steps = v["trace"].as_array().expect("trace array");
        assert_eq!(steps.len(), 121, "{v}");
        assert_eq!(steps[0]["vars"]["x"], 0, "{v}");
        assert_eq!(steps[120]["vars"]["x"], 60, "{v}");
        assert_eq!(steps[120]["vars"]["y"], 60, "{v}");
        assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);

        // the same set without --spill fills before the violation's level
        let full = run(&[
            "check",
            spec,
            "--gpu",
            "--compact",
            "16",
            "--frontier",
            "64",
            "--json",
        ]);
        let v = json(&full);
        assert_eq!(v["backend"], "metal");
        assert_eq!(v["error"]["kind"], "capacity", "{v}");
    }

    /// `compact_and_spill_check_invariants_only_on_new_orbits` on Metal
    #[test]
    fn compact_and_spill_on_metal_check_invariants_only_on_new_orbits() {
        orbit_checks();
    }

    /// A state of the level past a full frontier still has its invariants checked, and the
    /// violation outranks the full frontier, as TLC, with no frontier, reports it
    #[test]
    fn an_invariant_past_a_full_frontier_on_metal_still_fails() {
        let out = run(&[
            "check",
            "tests/specs/LateFrontierInvariant.tla",
            "--gpu",
            "--frontier",
            "2",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(v["trace"].as_array().map(Vec::len), Some(2), "{v}");
    }

    #[test]
    fn deadlock_on_metal_exits_11() {
        let out = run(&[
            "check",
            "tests/specs/Countdown.tla",
            "--gpu",
            "--json",
            "--no-trace",
        ]);
        assert_eq!(out.status.code(), Some(11), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["result"], "deadlock");
        assert_eq!(v["backend"], "metal");
    }

    #[test]
    fn liveness_checks_on_metal_with_a_gpu_lasso() {
        let ok = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounter.cfg",
            "--gpu",
            "--json",
        ]);
        assert_eq!(ok.status.code(), Some(0), "{}", stdout(&ok));
        let v = json(&ok);
        assert_eq!(v["backend"], "metal");
        assert_eq!(counts(&v), (4, 5, 4));

        // with no fairness any state may stutter forever; neither pass looks for the
        // shortest lasso, so Metal's need not be the CPU runner's, but its trace matches the
        // lengths it reports and starts at an initial state
        let fail = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounterUnfair.cfg",
            "--json",
        ]);
        assert_eq!(fail.status.code(), Some(13), "{}", stdout(&fail));
        let v = json(&fail);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["violation"]["kind"], "temporal");
        assert_eq!(v["violation"]["property"], "ReachesN");
        let lasso = &v["lasso_trace"];
        let len = |k: &str| lasso[k].as_array().map_or(0, Vec::len) as u64;
        assert_eq!(
            v["violation"]["lasso"],
            serde_json::json!({"stem": len("stem"), "cycle": len("cycle")}),
            "{v}"
        );
        assert_eq!(len("cycle"), 1, "{v}");
        let first = if len("stem") > 0 {
            &lasso["stem"][0]
        } else {
            &lasso["cycle"][0]
        };
        assert_eq!(first["action"], "Initial predicate", "{v}");
        assert_eq!(first["vars"]["x"], 0, "{v}");
        assert_eq!(
            lasso["back_to"],
            serde_json::json!({"state": len("stem") + 1, "action": "Stuttering"}),
            "{v}"
        );

        let stays_low = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounterStaysLow.cfg",
            "--gpu",
        ]);
        assert_eq!(stays_low.status.code(), Some(13));
        let text = stdout(&stays_low);
        assert!(
            text.contains(concat!(
                "Error: Temporal property StaysLow was violated.\n\n",
                "Error: The following behavior constitutes a counter-example:\n\n",
                "State 1: <Initial predicate>\nx = 0\n\n",
            )),
            "{text}"
        );
        assert!(
            text.contains("State 4: <Inc>\nx = 3\n\nBack to state 1: <Reset>\n"),
            "{text}"
        );

        // an action PROPERTY violation keeps no within-depth order on Metal, so --gpu refuses
        // it and the default backend hands it to the CPU runner for TLC's first failure
        let action_gpu = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounterAction.cfg",
            "--gpu",
            "--json",
        ]);
        assert_eq!(action_gpu.status.code(), Some(1), "{}", stdout(&action_gpu));
        let v = json(&action_gpu);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["error"]["kind"], "usage", "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "refused", "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("OnlyInc") && m.contains("keeps no order")),
            "{v}"
        );
        let action_auto = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounterAction.cfg",
            "--json",
        ]);
        assert_eq!(
            action_auto.status.code(),
            Some(13),
            "{}",
            stdout(&action_auto)
        );
        let v = json(&action_auto);
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
        assert_eq!(v["violation"]["kind"], "action", "{v}");
        assert_eq!(v["violation"]["property"], "OnlyInc", "{v}");
        assert_eq!(
            super::action_trace(&v),
            ["Initial predicate", "Inc", "Inc", "Inc", "Reset"]
        );

        // the CPU runner refuses --compact with the liveness pass too, so Metal stops
        let compact = run(&[
            "check",
            "specs/regress/LiveCounter.tla",
            "specs/regress/LiveCounter.cfg",
            "--compact",
            "16",
            "--json",
        ]);
        assert_eq!(compact.status.code(), Some(1), "{}", stdout(&compact));
        let v = json(&compact);
        assert_eq!(v["error"]["kind"], "usage", "{v}");
        assert!(
            v["error"]["hint"]
                .as_str()
                .expect("hint")
                .contains("--skip-liveness"),
            "{v}"
        );
    }

    /// A fixed --slots sizes the liveness recording's table too, though the safety search left
    /// it over half full
    #[test]
    fn a_fixed_slots_sizes_the_liveness_pass() {
        let out = run(&[
            "check",
            "tests/specs/LiveSlots.tla",
            "tests/specs/LiveSlots.cfg",
            "--gpu",
            "--slots",
            "262144",
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["stats"]["distinct"], 160_000, "{v}");
        assert_eq!(v["runner"]["extra"]["liveness"]["slots"], 262_144, "{v}");
    }

    /// A safety search that fills a fixed frontier sizes no liveness pass, and the invariant it
    /// found violated is not the failure TLC reports first, so the CPU checks the model
    #[test]
    fn an_unsized_liveness_pass_goes_to_the_cpu() {
        let args = [
            "check",
            "tests/specs/LiveFrontier.tla",
            "tests/specs/LiveFrontier.cfg",
            "--frontier",
            "1",
            "--no-trace",
            "--json",
        ];
        let auto = run(&args);
        assert_eq!(auto.status.code(), Some(13), "{}", stdout(&auto));
        let v = json(&auto);
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(v["violation"]["kind"], "initial", "{v}");
        assert_eq!(v["violation"]["property"], "P", "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
        let b = &v["gpu_ineligible"]["blockers"][0];
        assert_eq!(b["kind"], "capacity", "{v}");
        assert_eq!(b["subject"]["name"], "--frontier", "{v}");
        assert!(
            b["reason"]
                .as_str()
                .expect("reason")
                .contains("sizes the Metal liveness pass"),
            "{v}"
        );

        let gpu = run(&[&args[..], &["--gpu"]].concat());
        assert_eq!(gpu.status.code(), Some(1), "{}", stdout(&gpu));
        let v = json(&gpu);
        assert_eq!(v["error"]["kind"], "capacity", "{v}");
        let message = v["error"]["message"].as_str().expect("a message");
        assert!(
            message.starts_with("--gpu: the safety search that sizes"),
            "{v}"
        );
        let hint = v["error"]["hint"].as_str().expect("a hint");
        assert!(hint.contains("raise --frontier"), "{v}");
        assert!(hint.contains("without --frontier"), "{v}");

        // Init alone overfills the frontier, so the safety search never starts
        let init = run(&[
            "check",
            "tests/specs/LiveFrontier.tla",
            "tests/specs/LiveFrontierInit.cfg",
            "--frontier",
            "1",
            "--no-trace",
            "--json",
        ]);
        assert_eq!(init.status.code(), Some(13), "{}", stdout(&init));
        let v = json(&init);
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(v["violation"]["property"], "P", "{v}");
        let b = &v["gpu_ineligible"]["blockers"][0];
        assert!(
            b["hint"]
                .as_str()
                .expect("hint")
                .contains("raise --frontier to 2"),
            "{v}"
        );
    }

    /// A state variable that packs into more than 64 bits is a 128-bit integer, which MSL
    /// holds in its prelude's two-word structs: such a model checks on Metal with the CPU's
    /// counts, and its counterexample decodes on the GPU to the CPU's trace
    #[test]
    fn wide_sequences_check_on_metal_as_on_the_cpu() {
        for (spec, cfg, want) in [
            ("VariantMsgs", "VariantMsgs", (78, 109, 13)),
            ("DyadicMsgs", "DyadicMsgs", (10, 22, 6)),
        ] {
            let tla = format!("specs/regress/{spec}.tla");
            let cfg = format!("specs/regress/{cfg}.cfg");
            let both = ["--gpu", "--cpu"].map(|b| {
                let out = run(&["check", &tla, &cfg, b, "--json"]);
                assert_eq!(out.status.code(), Some(0), "{spec} {b}: {}", stdout(&out));
                json(&out)
            });
            for v in &both {
                let s = &v["stats"];
                assert_eq!(
                    (&s["distinct"], &s["generated"], &s["depth"]),
                    (&want.0.into(), &want.1.into(), &want.2.into()),
                    "{v}"
                );
                assert_eq!(v["gpu_ineligible"], Value::Null, "{v}");
            }
            assert_eq!(both[0]["backend"], "metal", "{}", both[0]);
        }

        // box's 124 bits decode for the trace on the GPU, as the CPU decodes them
        let traces = ["--gpu", "--cpu"].map(|b| {
            let out = run(&[
                "check",
                "specs/regress/VariantMsgs.tla",
                "specs/regress/VariantMsgsTrace.cfg",
                b,
                "--json",
            ]);
            assert_eq!(out.status.code(), Some(12), "{b}: {}", stdout(&out));
            json(&out)
        });
        assert_eq!(traces[0]["backend"], "metal", "{}", traces[0]);
        assert_eq!(traces[0]["violation"]["property"], "Inv");
        let tla = |v: &Value| -> Vec<Value> {
            v["trace"]
                .as_array()
                .expect("a trace")
                .iter()
                .map(|s| s["tla"].clone())
                .collect()
        };
        assert_eq!(tla(&traces[0]).len(), 4, "{}", traces[0]);
        assert_eq!(tla(&traces[0]), tla(&traces[1]));
    }

    #[test]
    fn frontier_past_metals_counts_names_the_flag() {
        // the kernels count states in uints, so these sizes are past any Mac's GPU and none
        // allocates: 2^31 candidates under --compact, 2^32 frontier states without it, and a
        // --frontier whose level table would pass u64
        let cases: [&[&str]; 4] = [
            &["--compact", "16", "--frontier", "2^31"],
            &["--compact", "16", "--frontier", "2^62"],
            &["--frontier", "2^32"],
            &["--slots", "2^20", "--frontier", "2^32"],
        ];
        for flags in cases {
            let mut args = vec!["check", "tests/specs/Jugs.tla", "--gpu", "--json"];
            args.extend(flags);
            let out = run(&args);
            assert_eq!(out.status.code(), Some(1), "{flags:?}: {}", stdout(&out));
            let v = json(&out);
            let b = &v["gpu_ineligible"]["blockers"][0];
            assert_eq!(b["kind"], "capacity", "{v}");
            assert_eq!(b["subject"]["kind"], "flag", "{v}");
            assert_eq!(b["subject"]["name"], "--frontier", "{v}");
        }

        // the default backend checks it on the CPU instead, which ignores --frontier
        let out = run(&[
            "check",
            "tests/specs/Jugs.tla",
            "--compact",
            "16",
            "--frontier",
            "2^62",
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
    }

    /// `--simulate --build-only` builds the simulation kernels' pipelines into the model's
    /// archive and says so, where the search's `--build-only` only compiles the MSL
    #[test]
    fn simulate_build_only_on_metal_keeps_its_pipelines() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let build = |extra: &[&str]| {
            let args = [
                &[
                    "check",
                    "tests/specs/Jugs.tla",
                    "--gpu",
                    "--build-only",
                    "--json",
                ][..],
                extra,
            ]
            .concat();
            // a cache of its own, so the archive count is this test's alone
            let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
                .env("WARPSPEC_TIER0", "off")
                .args(&args)
                .arg("--cache-dir")
                .arg(dir.path())
                .env_remove("WARPSPEC_CACHE_DIR")
                .env_remove("WARPSPEC_NO_GPU")
                .current_dir(repo())
                .output()
                .expect("run warpspec");
            assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
            json(&out)["notes"].to_string()
        };
        let archives = || {
            let mut n = 0;
            for model in std::fs::read_dir(dir.path().join("v1/models"))
                .into_iter()
                .flatten()
            {
                let files = std::fs::read_dir(model.expect("an entry").path());
                n += files
                    .into_iter()
                    .flatten()
                    .filter(|f| {
                        f.as_ref().is_ok_and(|f| {
                            f.path().extension().is_some_and(|x| x == "metalarchive")
                        })
                    })
                    .count();
            }
            n
        };

        let search = build(&[]);
        assert!(search.contains("nothing was cached"), "{search}");
        assert_eq!(archives(), 0);
        let sim = build(&["--simulate"]);
        assert!(sim.contains("kept their pipelines in the cache"), "{sim}");
        assert_eq!(archives(), 1);
    }

    /// `--simulate` walks the CPU runner's behaviors from the same seed, so the failure, its
    /// trace and the counts are the CPU's, under `--gpu` and the default backend alike
    #[test]
    fn simulate_walks_the_cpu_s_behaviors_on_metal() {
        let sim = |spec: &str, backend: &[&str], code: i32| {
            let args = [
                &["check", spec, "--simulate", "--seed", "3", "--json"][..],
                backend,
            ]
            .concat();
            let out = warpspec(&args)
                .env_remove("WARPSPEC_NO_GPU")
                .output()
                .expect("run warpspec");
            assert_eq!(
                out.status.code(),
                Some(code),
                "{backend:?}: {}",
                stdout(&out)
            );
            json(&out)
        };
        for (spec, code) in [
            ("tests/specs/Jugs.tla", 12),
            ("tests/specs/Countdown.tla", 11),
            // a standard-module division by zero computing a successor, whose trace names the
            // action and exits 255 as TLC does
            ("specs/regress/TraceOverflow.tla", 255),
        ] {
            let cpu = sim(spec, &["--cpu"], code);
            for backend in [&["--gpu"][..], &[]] {
                let gpu = sim(spec, backend, code);
                assert_eq!(gpu["backend"], "metal", "{gpu}");
                assert_eq!(gpu["result"], cpu["result"], "{gpu}");
                assert_eq!(gpu["violation"], cpu["violation"], "{gpu}");
                assert_eq!(gpu["trace"], cpu["trace"], "{gpu}");
                assert_eq!(gpu["error"], cpu["error"], "{gpu}");
                assert_eq!(simulation_counts(&gpu), simulation_counts(&cpu), "{gpu}");
            }
        }
        let quiet = sim("tests/specs/Jugs.tla", &["--gpu", "--no-trace"], 12);
        assert!(quiet["trace"].is_null(), "{quiet}");

        // the kernels check invariants and deadlock only, so --gpu refuses a model with
        // PROPERTIES, naming each, and the default backend simulates it on the CPU
        let live = |backend: &[&str]| {
            let args = [
                &[
                    "check",
                    "specs/regress/LiveCounter.tla",
                    "specs/regress/LiveCounter.cfg",
                    "--simulate",
                    "--json",
                ][..],
                backend,
            ]
            .concat();
            warpspec(&args)
                .env_remove("WARPSPEC_NO_GPU")
                .output()
                .expect("run warpspec")
        };
        let out = live(&["--gpu"]);
        assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["error"]["kind"], "usage", "{v}");
        let hint = v["error"]["hint"].as_str().expect("hint");
        assert!(
            hint.contains("--skip-liveness") && hint.contains("--cpu"),
            "{v}"
        );
        let off = &v["gpu_ineligible"];
        assert_eq!(off["outcome"], "refused", "{v}");
        let named: Vec<&str> = off["blockers"]
            .as_array()
            .expect("blockers")
            .iter()
            .map(|b| {
                assert_eq!(b["kind"], "liveness", "{v}");
                b["subject"]["name"].as_str().expect("a property")
            })
            .collect();
        assert_eq!(
            named,
            ["Steps", "ReachesN", "InfOftenZero", "ZeroLeadsToN"],
            "{v}"
        );
        assert!(
            off["blockers"][0]["reason"]
                .as_str()
                .expect("reason")
                .contains("PROPERTY Steps is checked on each simulated behavior"),
            "{v}"
        );

        let out = live(&[]);
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
        let v = json(&out);
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");

        // without the PROPERTIES, the GPU simulates
        let out = live(&["--gpu", "--skip-liveness"]);
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
        assert_eq!(json(&out)["backend"], "metal");
    }

    /// Capacity overflow beside a deadlock or Next evaluation error on Metal must never report
    /// the secondary deadlock/error when dropped successors skipped an invariant check: compact,
    /// spill, and plain fixed-table/frontier runs all settle to TLC's invariant violation, while
    /// SYMMETRY span overflows and VIEW runs that hit a full table first fail closed with Capacity.
    #[test]
    fn capacity_overflow_beside_fault_on_metal_settles_to_tlc_verdict() {
        let dir = tempfile::tempdir().expect("temp dir");
        let spill = dir.path().join("spill");
        std::fs::create_dir_all(&spill).expect("spill dir");
        let spill_str = spill.to_str().expect("utf-8");

        let write_spec = |name: &str, tla: &str, cfg: &str| {
            let p = dir.path().join(format!("{name}.tla"));
            std::fs::write(&p, tla).expect("write tla");
            std::fs::write(dir.path().join(format!("{name}.cfg")), cfg).expect("write cfg");
            p.to_str().expect("utf-8").to_string()
        };

        let det_dl = write_spec(
            "DetTblDl",
            "---- MODULE DetTblDl ----\n\
             EXTENDS Naturals\n\
             VARIABLES x, y\n\
             Init == x = 0 /\\ y = 0\n\
             Next ==\n\
               \\/ (x = 0 /\\ x' = 1 /\\ y' \\in {0, 1})\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 3 /\\ y' \\in 1..300)\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 2 /\\ y' = 0)\n\
               \\/ (x \\in {2, 3} /\\ UNCHANGED <<x, y>>)\n\
             Inv == x # 2\n\
             ====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        let sym_dl = write_spec(
            "CompactSymDl",
            "---- MODULE CompactSymDl ----\n\
             EXTENDS Naturals, TLC\n\
             CONSTANTS a, b\n\
             VARIABLES x, y, p\n\
             Init == x = 0 /\\ y = 0 /\\ p = a\n\
             Next ==\n\
               \\/ (x = 0 /\\ x' = 1 /\\ y' \\in {0, 1} /\\ p' = p)\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 3 /\\ y' \\in 1..300 /\\ p' = p)\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 2 /\\ y' = 0 /\\ p' = b)\n\
               \\/ (x \\in {2, 3} /\\ UNCHANGED <<x, y, p>>)\n\
             Inv == x # 2\n\
             Perms == Permutations({a, b})\n\
             ====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANTS\n  a = a\n  b = b\nSYMMETRY Perms\n",
        );
        let det_enc = write_spec(
            "DetTblEnc",
            "---- MODULE DetTblEnc ----\n\
             EXTENDS Integers\n\
             VARIABLES x, y\n\
             Init == x = 0 /\\ y = 0\n\
             Next ==\n\
               \\/ (x = 0 /\\ x' = 1 /\\ y' \\in {0, 1})\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 3 /\\ y' \\in 1..300)\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 2 /\\ y' = 0)\n\
               \\/ (x = 1 /\\ y = 1 /\\ x' = 1 \\div (x - 1) /\\ y' = 1)\n\
               \\/ (x \\in {2, 3} /\\ UNCHANGED <<x, y>>)\n\
             Inv == x # 2\n\
             ====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        let plain_dl = write_spec(
            "MetalPlainTblDl",
            "---- MODULE MetalPlainTblDl ----\n\
             EXTENDS Naturals\n\
             VARIABLES x, y, z\n\
             Init == x = 0 /\\ y = 0 /\\ z = 0\n\
             Next ==\n\
               \\/ (x = 0 /\\ x' = 1 /\\ y' \\in 0..600 /\\ z' = 0)\n\
               \\/ (x = 1 /\\ y < 600 /\\ x' = 3 /\\ y' = y /\\ z' \\in 1..600)\n\
               \\/ (x = 1 /\\ y = 0 /\\ x' = 2 /\\ y' = 0 /\\ z' = 0)\n\
               \\/ (x \\in {2, 3} /\\ UNCHANGED <<x, y, z>>)\n\
             Inv == x # 2\n\
             ====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        let view_late = write_spec(
            "MetalViewLateInv",
            "---- MODULE MetalViewLateInv ----\n\
             EXTENDS Naturals\n\
             VARIABLES x, y, z\n\
             Init == x = 0 /\\ y = 0 /\\ z = 0\n\
             Next ==\n\
               \\/ (x = 0 /\\ x' = 1 /\\ y' \\in 0..600 /\\ z' = 0)\n\
               \\/ (x = 1 /\\ y < 600 /\\ x' = 3 /\\ y' = y /\\ z' \\in 1..600)\n\
               \\/ (x = 1 /\\ y = 599 /\\ x' = 2 /\\ y' = 599 /\\ z' = 0)\n\
               \\/ (x \\in {2, 3} /\\ UNCHANGED <<x, y, z>>)\n\
             Inv == x # 2\n\
             V == <<x, y, z>>\n\
             ====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nVIEW V\n",
        );

        let compact: &[&str] = &["--gpu", "--compact", "64", "--frontier", "32", "--json"];
        let compact_quiet: &[&str] = &[
            "--gpu",
            "--compact",
            "64",
            "--frontier",
            "32",
            "--no-trace",
            "--json",
        ];
        let spilled: &[&str] = &[
            "--gpu",
            "--compact",
            "64",
            "--frontier",
            "32",
            "--spill",
            spill_str,
            "--spill-ram",
            "0",
            "--json",
        ];
        for (spec, extra, want_trace) in [
            (det_dl.as_str(), compact, true),
            (det_dl.as_str(), compact_quiet, false),
            (det_dl.as_str(), spilled, true),
            (det_enc.as_str(), compact, true),
            (
                plain_dl.as_str(),
                &["--gpu", "--slots", "262144", "--no-trace", "--json"][..],
                false,
            ),
            (
                plain_dl.as_str(),
                &[
                    "--gpu",
                    "--slots",
                    "262144",
                    "--frontier",
                    "1024",
                    "--no-trace",
                    "--json",
                ][..],
                false,
            ),
        ] {
            let mut args = vec!["check", spec];
            args.extend_from_slice(extra);
            let out = run(&args);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{args:?}: {v}");
            assert_eq!(v["backend"], "metal", "{args:?}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{args:?}: {v}");
            if want_trace {
                assert_eq!(
                    v["trace"].as_array().map(Vec::len),
                    Some(3),
                    "{args:?}: {v}"
                );
            }
        }

        // A SYMMETRY state whose successors overflow one span cannot be checked against a
        // partial orbit, so compact and spill runs stop with Capacity (exit 1) instead of
        // checking what fit, and never report the secondary Deadlock (exit 11)
        for extra in [compact, spilled] {
            let mut args = vec!["check", sym_dl.as_str()];
            args.extend_from_slice(extra);
            let out = run(&args);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(1), "{args:?}: {v}");
            assert_eq!(v["backend"], "metal", "{args:?}: {v}");
            assert_eq!(v["error"]["kind"], "capacity", "{args:?}: {v}");
        }
        assert_eq!(std::fs::read_dir(&spill).expect("spill dir").count(), 0);

        // Under VIEW when the CPU rerun also hits the fixed table limit before reaching the late
        // invariant violation, fail closed with Capacity (exit 1), never Deadlock (exit 11).
        let out = run(&[
            "check",
            &view_late,
            "--gpu",
            "--slots",
            "262144",
            "--no-trace",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(1), "{v}");
        assert_eq!(v["backend"], "metal", "{v}");
        assert_eq!(v["error"]["kind"], "capacity", "{v}");
        assert_eq!(std::fs::read_dir(&spill).expect("spill dir").count(), 0);
    }
}

#[test]
fn second_run_reuses_the_cached_rustc_runner() {
    // a constant no other run used, so the first check must compile; the search itself
    // stays four states long whatever the constant
    let dir = tempfile::tempdir().expect("temp dir");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos()
        % 1_000_000_000
        + 10;
    let spec = "---- MODULE Countdown ----\nEXTENDS Integers\nCONSTANT N\nVARIABLE x\nTypeOK == x \\in N - 3..N\nInit == x = N\nNext == x > N - 3 /\\ x' = x - 1\n====\n";
    std::fs::write(dir.path().join("Countdown.tla"), spec).expect("write spec");
    std::fs::write(
        dir.path().join("Countdown.cfg"),
        format!("CONSTANT N = {nonce}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n"),
    )
    .expect("write cfg");
    let spec = dir.path().join("Countdown.tla");
    let args = [
        "check",
        spec.to_str().expect("utf-8 path"),
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--json",
    ];

    let t = Instant::now();
    let cold = json(&run(&args));
    let cold_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let warm = json(&run(&args));
    let warm_s = t.elapsed().as_secs_f64();

    assert_eq!(cold["result"], "deadlock");
    assert_eq!(warm["result"], "deadlock");
    assert_eq!(cold["cache"]["hit"], false, "{cold}");
    assert!(cold["timings"]["build_s"].as_f64().expect("build_s") > 0.0);
    assert_eq!(warm["cache"]["hit"], true, "{warm}");
    assert_eq!(warm["timings"]["build_s"], 0.0);
    assert_eq!(warm["cache"]["key"], cold["cache"]["key"]);
    assert!(
        warm_s < 2.0 && warm_s < cold_s,
        "cached run took {warm_s:.2} s, cold {cold_s:.2} s"
    );
}

#[test]
fn gen_writes_the_model() {
    let dir = tempfile::tempdir().expect("temp dir");
    let out_rs = dir.path().join("jugs.rs");
    let out = warpspec(&[
        "gen",
        "tests/specs/Jugs.tla",
        "tests/specs/Jugs.cfg",
        out_rs.to_str().expect("utf-8 path"),
    ])
    .output()
    .expect("run warpspec gen");
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let src = std::fs::read_to_string(&out_rs).expect("generated model");
    assert!(
        src.contains("pub const INVARIANT_NAMES"),
        "no invariant table in the generated model"
    );
    assert!(src.contains("\"NotSolved\""));
}

#[test]
fn skill_example_passes_and_its_documented_bug_is_caught() {
    let out = run(&[
        "check",
        "skills/warpspec/examples/Lock.tla",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(counts(&json(&out)), (20, 49, 5));

    // SKILL.md: without the `~lock` guard, MutualExclusion fails
    let dir = tempfile::tempdir().expect("temp dir");
    let spec = std::fs::read_to_string(repo().join("skills/warpspec/examples/Lock.tla"))
        .expect("read Lock.tla");
    let buggy = spec.replace("              /\\ ~lock\n", "");
    assert_ne!(
        buggy, spec,
        "Lock.tla no longer has the guard SKILL.md tells readers to delete"
    );
    std::fs::write(dir.path().join("Lock.tla"), buggy).expect("write spec");
    std::fs::copy(
        repo().join("skills/warpspec/examples/Lock.cfg"),
        dir.path().join("Lock.cfg"),
    )
    .expect("copy cfg");
    let out = run(&[
        "check",
        dir.path().join("Lock.tla").to_str().expect("utf-8 path"),
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(12));
    assert_eq!(json(&out)["violation"]["property"], "MutualExclusion");
}

#[test]
fn function_set_assumes_are_checked_and_an_unevaluable_one_stops() {
    // TLC tests `Cap \in [{"a"} -> {n \in Nat : n > 0}]` without listing Nat, as the
    // generator now does: each value against the filter
    let out = run(&[
        "check",
        "tests/specs/UncheckedAssume.tla",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok");
    assert_eq!(v["stats"]["distinct"], 2, "{v}");

    // a value outside the codomain is TLC's false assumption, exit 10
    let out = run(&[
        "check",
        "tests/specs/FnSetAssumeFalse.tla",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "error", "{v}");
    assert_eq!(v["error"]["kind"], "assumption", "{v}");
    assert_eq!(
        v["error"]["message"],
        "Error: Assumption line 5, col 8 to line 5, col 45 of module FnSetAssumeFalse is false.",
        "{v}"
    );

    // a number tested against a set of functions is TLC's evaluation error, exit 10, which
    // the negation around it must not turn into a pass
    let out = run(&[
        "check",
        "tests/specs/FnSetAssumeNotFn.tla",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "error", "{v}");

    // one the generator cannot evaluate stops the check rather than pass without it, which
    // would hide a FALSE one
    let out = run(&[
        "check",
        "tests/specs/AssumeUnevaluable.tla",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "stopped", "{v}");
    assert_eq!(v["error"]["kind"], "generation", "{v}");
    let message = v["error"]["message"].as_str().expect("a message");
    assert!(
        message.starts_with(
            "unsupported: the generator cannot evaluate the ASSUME at line 4, col 8 to line 4, col 28 of module AssumeUnevaluable (cannot enumerate the infinite set Nat)"
        ),
        "{message}"
    );

    // a failed Assert stops TLC before any state, with exit 10
    let out = run(&["check", "tests/specs/AssertAssume.tla", "--cpu"]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    assert!(
        stdout(&out).contains(
            "Error: ASSUME at line 4, col 8 to line 4, col 38 of module AssertAssume: evaluating it fails (a false Assert or an evaluation error)."
        ),
        "{}",
        stdout(&out)
    );
}

#[test]
fn an_assume_whose_assert_fails_exits_as_tlc_does() {
    // TLC fails evaluating the ASSUME and exits 10, as for a false one
    let out = run(&["check", "tests/specs/AssertAssume.tla", "--cpu", "--json"]);
    assert_eq!(out.status.code(), Some(10));
    let v = json(&out);
    assert_eq!(v["exit_code"], 10, "{v}");
}

#[test]
fn usage_error_with_json_prints_one_object() {
    let out = run(&["check", "tests/specs/Jugs.tla", "--json", "--threads", "0"]);
    assert_eq!(out.status.code(), Some(1));
    let v = json(&out);
    assert_eq!(v["result"], "stopped");
    assert_eq!(v["exit_code"], 1);
    assert_eq!(v["error"]["kind"], "usage");
    assert_eq!(v["spec"], Value::Null);
    let message = v["error"]["message"].as_str().expect("a message");
    assert!(message.contains("--threads"), "{message}");

    // the CPU driver has no frontier buffers to size
    let frontier = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--json",
        "--cpu",
        "--frontier",
        "2^20",
    ]);
    assert_eq!(frontier.status.code(), Some(1));
    let v = json(&frontier);
    assert_eq!(v["error"]["kind"], "usage");
    let message = v["error"]["message"].as_str().expect("a message");
    assert!(message.contains("--frontier"), "{message}");

    // the labeled search behind --dump-dot and --coverage is a breadth-first search on the
    // CPU with its own visited set, which stops at the first violation, saves no checkpoint
    // and has no fixed table for --slots to size
    for flags in [
        &["--dump-dot", "g.dot", "--gpu"][..],
        &["--coverage", "--gpu"],
        &["--coverage", "--compact", "2^10"],
        &["--coverage", "--continue"],
        &["--dump-dot", "g.dot", "--continue"],
        &["--coverage", "--dfid", "3"],
        &["--coverage", "--simulate"],
        &["--dump-dot", "g.dot", "--checkpoint", "ck"],
        &["--coverage", "--recover", "ck"],
        &["--coverage", "--slots", "1"],
        &["--dump-dot", "g.dot", "--slots", "2^20"],
        &["--dump-states", "s.dump", "--continue"],
        &["--dump-states", "s.dump", "--dump-dot", "g.dot"],
        // a TLA+ file whose name is no module name, which SANY would not read back
        &["--dump-trace-tla", "broken-name.tla"],
        // TLC writes no counterexample file under -continue or -dfid
        &["--dump-trace-json", "t.json", "--continue"],
        &["--dump-trace-tla", "t.tla", "--dfid", "3"],
    ] {
        let out = run(&[&["check", "tests/specs/Jugs.tla", "--json"][..], flags].concat());
        assert_eq!(out.status.code(), Some(1), "{flags:?}");
        let v = json(&out);
        assert_eq!(v["error"]["kind"], "usage", "{flags:?}");
        let message = v["error"]["message"].as_str().expect("a message");
        let other = flags.iter().rfind(|f| f.starts_with("--")).expect("a flag");
        assert!(message.contains(other), "{flags:?}: {message}");
    }
    // two dumps into one file, which TLC writes one over the other
    let both = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--json",
        "--dump-trace-json",
        "both",
        "--dump-trace-tla",
        "both",
    ]);
    assert_eq!(both.status.code(), Some(1));
    let v = json(&both);
    assert_eq!(v["error"]["kind"], "usage", "{v}");
    let message = v["error"]["message"].as_str().expect("a message");
    assert!(
        message.starts_with(
            "the json counterexample and the tla counterexample would both be written to "
        ),
        "{message}"
    );
}

/// A cargo config's build.target moves the runner under target/<triple>/, which must not
/// leave warpspec copying a missing or stale binary
#[test]
fn cargo_build_target_config_still_runs_this_spec() {
    let host = Command::new("rustc")
        .arg("-vV")
        .output()
        .expect("run rustc -vV");
    let host = String::from_utf8_lossy(&host.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(str::to_string))
        .expect("rustc reports its host");
    let cache = harness::cache_dir().with_file_name("cli-test-cache-build-target");
    // the cache outlives the test, and another warpspec build left its own target directory
    match std::fs::remove_dir_all(cache.join("v1/targets")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => panic!("clear targets/: {e}"),
        _ => {}
    }
    std::fs::create_dir_all(cache.join(".cargo")).expect("create the cache's .cargo");
    std::fs::write(
        cache.join(".cargo/config.toml"),
        format!("[build]\ntarget = \"{host}\"\n"),
    )
    .expect("write the cargo config");

    let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .args([
            "check",
            "tests/specs/Jugs.tla",
            "--cpu",
            "--cpu-backend",
            "rustc",
            "--json",
            "--no-cache",
        ])
        .arg("--cache-dir")
        .arg(&cache)
        .env_remove("WARPSPEC_CACHE_DIR")
        .current_dir(repo())
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
    assert_eq!(json(&out)["violation"]["property"], "NotSolved");
    // one runtime, so one target directory, keyed by its hash
    let targets: Vec<PathBuf> = std::fs::read_dir(cache.join("v1/targets"))
        .expect("read targets/")
        .map(|e| e.expect("directory entry").path())
        .collect();
    assert_eq!(targets.len(), 1, "{targets:?}");
    assert!(
        targets[0].join(&host).join("release").is_dir(),
        "the config moved the build under targets/<hash>/{host}"
    );
}

#[test]
fn violation_prints_counterexample_trace_and_no_trace_omits_it() {
    let human = run(&["check", "tests/specs/Jugs.tla", "--cpu"]);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(12), "{text}");
    assert!(
        text.contains("Error: Invariant NotSolved is violated."),
        "{text}"
    );
    assert!(text.contains("State 1: <Initial predicate>"), "{text}");
    assert!(text.contains("big = 4"), "{text}");

    let with_trace = run(&["check", "tests/specs/Jugs.tla", "--cpu", "--json"]);
    assert_eq!(with_trace.status.code(), Some(12));
    let v = json(&with_trace);
    let steps = v["trace"].as_array().expect("trace array");
    assert_eq!(steps.len(), 7, "{v}");
    assert_eq!(steps[6]["vars"]["big"], 4, "{v}");

    let without_trace = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--cpu",
        "--json",
        "--no-trace",
    ]);
    assert_eq!(without_trace.status.code(), Some(12));
    assert!(json(&without_trace)["trace"].is_null());
}

#[test]
fn liveness_and_action_properties_check_with_tlc_exit_codes() {
    let ok = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(ok.status.code(), Some(0), "{}", stdout(&ok));
    assert_eq!(json(&ok)["result"], "ok");

    let live_fail = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterUnfair.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(live_fail.status.code(), Some(13), "{}", stdout(&live_fail));
    let v = json(&live_fail);
    assert_eq!(v["result"], "violation");
    assert_eq!(v["violation"]["kind"], "temporal");
    assert_eq!(v["violation"]["property"], "ReachesN");
    // with no fairness x may stutter at 0 forever, the shortest lasso; TLC's search
    // prints a longer one that climbs to 2 first
    assert_eq!(
        v["violation"]["lasso"],
        serde_json::json!({"stem": 0, "cycle": 1})
    );
    let lasso = &v["lasso_trace"];
    assert_eq!(lasso["stem"].as_array().map(Vec::len), Some(0), "{v}");
    assert_eq!(lasso["cycle"][0]["vars"]["x"], 0);
    assert_eq!(
        lasso["back_to"],
        serde_json::json!({"state": 1, "action": "Stuttering"})
    );
    assert!(v["trace"].is_null());

    let stays_low = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterStaysLow.cfg",
        "--cpu",
    ]);
    assert_eq!(stays_low.status.code(), Some(13));
    let text = stdout(&stays_low);
    assert!(
        text.contains(concat!(
            "Error: Temporal property StaysLow was violated.\n\n",
            "Error: The following behavior constitutes a counter-example:\n\n",
            "State 1: <Initial predicate>\nx = 0\n\n",
        )),
        "{text}"
    );
    assert!(
        text.contains("State 4: <Inc>\nx = 3\n\nBack to state 1: <Reset>\n"),
        "{text}"
    );
    let quiet = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterStaysLow.cfg",
        "--cpu",
        "--json",
        "--no-trace",
    ]);
    assert_eq!(quiet.status.code(), Some(13));
    let v = json(&quiet);
    assert!(v["lasso_trace"].is_null(), "{v}");
    assert_eq!(
        v["violation"]["lasso"],
        serde_json::json!({"stem": 0, "cycle": 4})
    );

    let act_fail = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterAction.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(act_fail.status.code(), Some(13), "{}", stdout(&act_fail));
    let v = json(&act_fail);
    assert_eq!(v["result"], "violation");
    assert_eq!(v["violation"]["kind"], "action");
    assert_eq!(v["violation"]["property"], "OnlyInc");
    // a shortest behavior through the step that violates it, as TLC prints one
    assert_eq!(
        action_trace(&v),
        ["Initial predicate", "Inc", "Inc", "Inc", "Reset"]
    );
}

/// The action into each state of a check's `trace`
fn action_trace(v: &serde_json::Value) -> Vec<&str> {
    v["trace"]
        .as_array()
        .unwrap_or_else(|| panic!("a trace: {v}"))
        .iter()
        .map(|s| s["action"].as_str().expect("an action"))
        .collect()
}

/// SYMMETRY over sequences, functions and variant records holding model values counts as TLC
/// does, and refuses a value whose image leaves its type. Temporal PROPERTIES under SYMMETRY are
/// checked over every state, reaching the verdict and lasso the spec has without SYMMETRY
#[test]
fn symmetry_nested_values_and_liveness_match_tlc() {
    const NOTE: &str = "the liveness check searches every state, not one per symmetry class";
    let notes = |v: &Value| v["notes"].to_string();
    let check = |spec: &str, cfg: &str| {
        run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{cfg}.cfg"),
            "--cpu",
            "--json",
        ])
    };
    let check_on = |spec: &str, cfg: &str, backend: &str| {
        run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{cfg}.cfg"),
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ])
    };
    // TLC's counts, on each CPU backend, the zero-rustc ones lowering `canon`'s tables
    for (spec, want) in [
        ("SymSeqRec", (62, 131, 10)),
        ("SymNested", (1648, 4074, 18)),
        ("SymVariant", (16, 30, 6)),
        ("SymAcross", (24, 93, 2)),
        ("SymZeroWidth", (2, 3, 2)),
        ("SymShapes", (131, 17031, 3)),
        ("SymShapeSet", (131, 17031, 3)),
        ("SymEmptySeq", (1, 4, 1)),
    ] {
        for backend in ["jit", "rustc"] {
            let o = run(&[
                "check",
                &format!("specs/regress/{spec}.tla"),
                &format!("specs/regress/{spec}.cfg"),
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ]);
            let v = json(&o);
            assert_eq!(o.status.code(), Some(0), "{spec} {backend}: {v}");
            assert_eq!(v["cpu_backend"], backend, "{spec}: {v}");
            assert_eq!(counts(&v), want, "{spec} {backend}");
        }
    }

    // swapping a and b takes the marker field outside {a}, where TLC counts 3 states
    let singleton = check("SymSingleton", "SymSingleton");
    assert_eq!(singleton.status.code(), Some(1), "{}", stdout(&singleton));
    let msg = |o: &Output| json(o)["error"]["message"].to_string();
    assert!(
        msg(&singleton).contains("q.marker: holds a but not its symmetric image b"),
        "{}",
        stdout(&singleton)
    );

    // initial-state, [][A]_v and []P properties: the reduced search checks them, as TLC's does
    let safety = check("SymLive", "SymLiveSafety");
    assert_eq!(safety.status.code(), Some(0), "{}", stdout(&safety));
    let v = json(&safety);
    assert_eq!(counts(&v), (9, 17, 6));
    assert!(!notes(&v).contains(NOTE), "{v}");

    // temporal PROPERTIES are checked over every state: the verdict and the lasso are the
    // spec's without SYMMETRY (TLC's under SYMMETRY differ for SymEdges, SymFairExit and
    // SymMutexSFStarve), and the counts the reduced search's, as TLC's are, on each CPU backend
    let dir = target().join(format!("cli-test-sym-live-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the cfg dir");
    for (spec, cfg, want, reduced) in [
        ("SymLive", "SymLiveLive", None, Some((9, 17, 6))),
        ("SymLive", "SymLiveFail", Some("NeverAllDone"), None),
        ("SymMutex", "SymMutexWFSome", None, Some((21, 55, 11))),
        ("SymMutex", "SymMutexWFFreed", None, Some((21, 55, 11))),
        ("SymMutex", "SymMutexWFStarve", Some("Starve"), None),
        ("SymMutex", "SymMutexSFStarve", None, Some((21, 55, 11))),
        ("SymMutex", "SymMutexSFServed", Some("ServedCycles"), None),
        ("SymEdges", "SymEdges", Some("Prop"), None),
        ("SymTableau", "SymTableau", Some("Prop"), None),
        ("SymFairExit", "SymFairExit", None, Some((4, 8, 3))),
        ("SymReplay", "SymReplay", Some("Prop"), None),
        ("SymTwist", "SymTwist", Some("Prop"), None),
    ] {
        let text =
            std::fs::read_to_string(repo().join(format!("specs/regress/{cfg}.cfg"))).expect("cfg");
        assert!(text.contains("SYMMETRY"), "{cfg}");
        let plain = dir.join(format!("{cfg}.cfg"));
        let without: String = text
            .lines()
            .filter(|l| !l.starts_with("SYMMETRY"))
            .map(|l| format!("{l}\n"))
            .collect();
        std::fs::write(&plain, without).expect("write the cfg");
        let concrete = run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            plain.to_str().expect("utf-8"),
            "--cpu",
            "--json",
        ]);
        let vc = json(&concrete);
        for backend in ["jit", "rustc"] {
            let sym = check_on(spec, cfg, backend);
            let vs = json(&sym);
            assert_eq!(vs["cpu_backend"], backend, "{cfg}: {vs}");
            assert!(notes(&vs).contains(NOTE), "{cfg} {backend}: {vs}");
            assert_eq!(vs["symmetry_liveness"]["mode"], "unreduced", "{cfg}: {vs}");
            assert_eq!(vs["symmetry_liveness"]["sound"], true, "{cfg}: {vs}");
            match want {
                Some(prop) => {
                    assert_eq!(sym.status.code(), Some(13), "{cfg} {backend}: {vs}");
                    assert_eq!(vs["violation"]["property"], prop, "{cfg} {backend}: {vs}");
                    // the same behavior, state by state, as without SYMMETRY
                    assert!(
                        vs["lasso_trace"]["cycle"]
                            .as_array()
                            .is_some_and(|c| !c.is_empty()),
                        "{cfg} {backend}: {vs}"
                    );
                    assert_eq!(vs["lasso_trace"], vc["lasso_trace"], "{cfg} {backend}");
                }
                None => {
                    assert_eq!(sym.status.code(), Some(0), "{cfg} {backend}: {vs}");
                    assert_eq!(Some(counts(&vs)), reduced, "{cfg} {backend}");
                }
            }
            assert_eq!(
                sym.status.code(),
                concrete.status.code(),
                "{cfg} {backend}: {vc}"
            );
        }
    }

    // InvA and InitA hold on x = a, the state of its orbit TLC keeps, and fail on x = b, which
    // only the search over every state meets: that search reports Live alone, as TLC does.
    // In SymInitError and SymActError the initial and [][A]_v properties raise an error there,
    // so that search must not evaluate them at all
    for spec in ["SymMixed", "SymInitError", "SymActError"] {
        for backend in ["jit", "rustc"] {
            let o = check_on(spec, spec, backend);
            let v = json(&o);
            assert_eq!(o.status.code(), Some(13), "{spec} {backend}: {v}");
            assert_eq!(v["violation"]["property"], "Live", "{spec} {backend}: {v}");
            let lasso = &v["lasso_trace"];
            assert_eq!(
                lasso["stem"],
                serde_json::json!([]),
                "{spec} {backend}: {v}"
            );
            assert_eq!(lasso["cycle"][0]["vars"]["x"], "a", "{spec} {backend}: {v}");
            assert_eq!(
                lasso["back_to"],
                serde_json::json!({"state": 1, "action": "Stuttering"}),
                "{spec} {backend}"
            );
        }
    }

    // SymTwist's cycle goes through both states of an orbit before it closes
    let v = json(&check("SymTwist", "SymTwist"));
    let xs: Vec<&Value> = v["lasso_trace"]["cycle"]
        .as_array()
        .expect("a cycle")
        .iter()
        .map(|s| &s["vars"]["x"])
        .collect();
    assert!(
        xs.contains(&&serde_json::json!("a")) && xs.contains(&&serde_json::json!("b")),
        "{v}"
    );
    assert_eq!(v["lasso_trace"]["back_to"]["action"], "Flip", "{v}");
}

/// `--unsafe-symmetry-liveness` checks temporal PROPERTIES over the symmetry-reduced graph, as
/// TLC does: each fixture whose PROPERTIES need no tableau gets TLC's verdict, TLC's unsound
/// ones included, from a graph of the orbits alone, on each CPU backend. One that needs a
/// tableau is still checked over every state. The default check says on stderr why it searches
/// every state and which flags change that, and the JSON report carries the same
#[test]
fn unsafe_symmetry_liveness_checks_orbits_as_tlc_does() {
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(repo().join("specs/regress/manifest.json")).expect("manifest"),
    )
    .expect("manifest JSON");
    // TLC's verdict and counts for a cfg, as the manifest records them
    let tlc = |cfg: &str| -> (String, Option<(u64, u64, u64)>) {
        let path = format!("specs/regress/{cfg}.cfg");
        let m = manifest["modules"]
            .as_array()
            .expect("the manifest's modules")
            .iter()
            .flat_map(|s| s["models"].as_array().into_iter().flatten())
            .find(|m| m["path"] == path.as_str())
            .unwrap_or_else(|| panic!("{cfg} in the manifest"));
        let n = |k: &str| m[k].as_u64();
        let counts = match (n("distinctStates"), n("totalStates"), n("stateDepth")) {
            (Some(d), Some(t), Some(s)) => Some((d, t, s)),
            _ => None,
        };
        (m["result"].as_str().expect("a result").to_string(), counts)
    };
    let check = |spec: &str, cfg: &str, backend: &str, extra: &[&str]| {
        run(&[
            &[
                "check",
                &format!("specs/regress/{spec}.tla"),
                &format!("specs/regress/{cfg}.cfg"),
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ][..],
            extra,
        ]
        .concat())
    };

    // the PROPERTIES of these need no tableau, so TLC checks them over the orbits' graph
    for (spec, cfg) in [
        ("SymEdges", "SymEdges"),
        ("SymFairExit", "SymFairExit"),
        ("SymReplay", "SymReplay"),
        ("SymTwist", "SymTwist"),
        ("SymLive", "SymLiveFail"),
        ("SymMutex", "SymMutexWFFreed"),
        ("SymMutex", "SymMutexSFServed"),
    ] {
        let (result, want) = tlc(cfg);
        for backend in ["jit", "rustc"] {
            let o = check(spec, cfg, backend, &["--unsafe-symmetry-liveness"]);
            let v = json(&o);
            assert_eq!(v["cpu_backend"], backend, "{cfg}: {v}");
            let sym = &v["symmetry_liveness"];
            assert_eq!(sym["mode"], "orbits", "{cfg} {backend}: {v}");
            assert_eq!(sym["sound"], false, "{cfg} {backend}: {v}");
            assert_eq!(sym["tableau_properties"], serde_json::json!([]), "{cfg}");
            assert!(
                sym["reason"]
                    .as_str()
                    .is_some_and(|r| r.contains("unsound")),
                "{cfg}: {sym}"
            );
            let live = &v["runner"]["extra"]["liveness"];
            assert_eq!(live["symmetry"], "orbits", "{cfg} {backend}: {v}");
            // the pass's graph holds the orbits alone, no state outside the reduced search's
            assert_eq!(
                live["states"], v["stats"]["distinct"],
                "{cfg} {backend}: {v}"
            );
            match result.strip_prefix("liveness failure") {
                Some(_) => {
                    assert_eq!(o.status.code(), Some(13), "{cfg} {backend}: {v}");
                    assert_eq!(v["violation"]["kind"], "temporal", "{cfg} {backend}: {v}");
                    assert!(
                        v["lasso_trace"]["cycle"]
                            .as_array()
                            .is_some_and(|c| !c.is_empty()),
                        "{cfg} {backend}: {v}"
                    );
                }
                None => {
                    assert_eq!(result, "success", "{cfg}");
                    assert_eq!(o.status.code(), Some(0), "{cfg} {backend}: {v}");
                    assert_eq!(Some(counts(&v)), want, "{cfg} {backend}");
                }
            }
        }
    }

    // a PROPERTY that needs a tableau keeps the check over every state, whose verdict is the
    // spec's without SYMMETRY: SymMutexSFStarve holds, where TLC reports a violation
    for (spec, cfg, prop, code) in [
        ("SymMutex", "SymMutexSFStarve", "Starve", 0),
        ("SymTableau", "SymTableau", "Prop", 13),
    ] {
        for backend in ["jit", "rustc"] {
            let o = check(spec, cfg, backend, &["--unsafe-symmetry-liveness"]);
            let v = json(&o);
            assert_eq!(o.status.code(), Some(code), "{cfg} {backend}: {v}");
            let sym = &v["symmetry_liveness"];
            assert_eq!(sym["mode"], "unreduced", "{cfg} {backend}: {v}");
            assert_eq!(sym["requested"], "orbits", "{cfg}: {v}");
            assert_eq!(
                sym["tableau_properties"],
                serde_json::json!([prop]),
                "{cfg}"
            );
            assert_eq!(
                v["runner"]["extra"]["liveness"]["symmetry"], "unreduced",
                "{cfg}"
            );
        }
        // so the default names only the flag that changes something
        let o = check(spec, cfg, "jit", &[]);
        let v = json(&o);
        let sym = &v["symmetry_liveness"];
        assert_eq!(
            sym["alternatives"],
            serde_json::json!([{
                "flag": "--skip-liveness",
                "effect": "check safety only, leaving the liveness PROPERTIES unchecked",
            }]),
            "{cfg}: {v}"
        );
        let reason = sym["reason"].as_str().expect("a reason");
        assert!(
            reason.contains("need a tableau") || reason.contains("needs a tableau"),
            "{reason}"
        );
        assert!(!reason.contains("--unsafe-symmetry-liveness"), "{reason}");
    }

    // the default check is sound; the note goes to stderr only for a human, and the flags it
    // names are in the report either way
    let human = warpspec(&["check", "specs/regress/SymFairExit.tla", "--cpu"])
        .output()
        .expect("run warpspec");
    let err = String::from_utf8_lossy(&human.stderr);
    assert_eq!(human.status.code(), Some(0), "{err}");
    for flag in ["--unsafe-symmetry-liveness", "--skip-liveness"] {
        assert!(
            err.lines().any(
                |l| l.starts_with("warpspec: note: SYMMETRY with temporal PROPERTIES")
                    && l.contains(flag)
            ),
            "{err}"
        );
    }
    let o = run(&["check", "specs/regress/SymFairExit.tla", "--cpu", "--json"]);
    let v = json(&o);
    assert!(
        !String::from_utf8_lossy(&o.stderr).contains("note:"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let flags: Vec<&str> = v["symmetry_liveness"]["alternatives"]
        .as_array()
        .expect("alternatives")
        .iter()
        .map(|a| a["flag"].as_str().expect("a flag"))
        .collect();
    assert_eq!(
        flags,
        ["--unsafe-symmetry-liveness", "--skip-liveness"],
        "{v}"
    );
    // the search by states holds more than the reduced search counts
    let live = &v["runner"]["extra"]["liveness"];
    assert_eq!(live["symmetry"], "unreduced", "{v}");
    assert!(
        live["states"].as_u64() > v["stats"]["distinct"].as_u64(),
        "{v}"
    );

    // a cfg with no temporal PROPERTY has nothing to say about it
    let safety = run(&[
        "check",
        "specs/regress/SymLive.tla",
        "specs/regress/SymLiveSafety.cfg",
        "--cpu",
        "--json",
        "--unsafe-symmetry-liveness",
    ]);
    assert_eq!(
        json(&safety)["symmetry_liveness"],
        Value::Null,
        "{}",
        stdout(&safety)
    );

    // nor does a check that runs no liveness pass
    for flags in [&["--build-only"][..], &["--skip-liveness"]] {
        let args = [
            &["check", "specs/regress/SymFairExit.tla", "--cpu", "--json"][..],
            flags,
        ]
        .concat();
        let o = run(&args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(
            json(&o)["symmetry_liveness"],
            Value::Null,
            "{flags:?}: {}",
            stdout(&o)
        );
        assert!(!err.contains("SYMMETRY with temporal"), "{flags:?}: {err}");
        let human = warpspec(
            &[
                &["check", "specs/regress/SymFairExit.tla", "--cpu"][..],
                flags,
            ]
            .concat(),
        )
        .output()
        .expect("run warpspec");
        let err = String::from_utf8_lossy(&human.stderr);
        assert!(!err.contains("SYMMETRY with temporal"), "{flags:?}: {err}");
    }
    // nor one whose runner refuses the run before the pass
    let refused = run(&[
        "check",
        "specs/regress/SymTwist.tla",
        "--cpu",
        "--compact",
        "64",
        "--json",
    ]);
    let v = json(&refused);
    assert_eq!(refused.status.code(), Some(1), "{v}");
    assert_eq!(v["symmetry_liveness"], Value::Null, "{v}");

    // a lasso through orbits whose rebuild as a behavior meets an ACTION_CONSTRAINT that is
    // not symmetric (which TLC's rebuild ignores) still reports the violation, without a trace
    for backend in ["jit", "rustc"] {
        for extra in [&[][..], &["--no-trace"]] {
            let o = run(&[
                &[
                    "check",
                    "tests/specs/OrbitConstraint.tla",
                    "--cpu",
                    "--cpu-backend",
                    backend,
                    "--json",
                    "--unsafe-symmetry-liveness",
                ][..],
                extra,
            ]
            .concat());
            let v = json(&o);
            assert_eq!(o.status.code(), Some(13), "{backend} {extra:?}: {v}");
            assert_eq!(v["result"], "violation", "{backend} {extra:?}: {v}");
            assert_eq!(
                v["violation"]["property"], "Prop",
                "{backend} {extra:?}: {v}"
            );
            assert_eq!(v["lasso_trace"], Value::Null, "{backend} {extra:?}: {v}");
            assert_eq!(v["symmetry_liveness"]["mode"], "orbits", "{backend}: {v}");
        }
    }
}

/// SYMMETRY over a sparse set, whose permuted members' keys the image sorts again, and over
/// sequences wider than a word, one of whose model value fields crosses the boundary between
/// its words, finds TLC's orbits on both CPU backends; the counts are TLC's, from
/// specs/regress/manifest.json
#[test]
fn symmetry_over_sparse_sets_and_wide_sequences_matches_tlc() {
    for (spec, want) in [
        ("specs/regress/SymSparse.tla", (7, 13, 3)),
        ("specs/regress/SymWideSeq.tla", (4, 5, 3)),
        ("specs/regress/SymWideSplit.tla", (24, 27, 17)),
    ] {
        for backend in ["jit", "rustc"] {
            let o = run(&[
                "check",
                spec,
                "--cpu",
                "--threads",
                "1",
                "--cpu-backend",
                backend,
                "--json",
            ]);
            let v = json(&o);
            assert_eq!(o.status.code(), Some(0), "{spec} {backend}: {v}");
            assert_eq!(counts(&v), want, "{spec} {backend}: {v}");
        }
    }
}

/// An action's `\E` and the `ENABLED` its fairness asks for walk a 300-member universe in
/// loops, a `[][A]_v` property whose `A` forks into 2^36 branches is staged as one Boolean,
/// and liveness under a VIEW is checked on the graph of views; each verdict and pass's counts
/// are TLC's, from specs/regress/manifest.json
#[test]
fn loops_wide_steps_and_view_liveness_match_tlc() {
    for (spec, cfg, code, want) in [
        ("LoopMembers", "LoopMembers", 0, Some((2107, 4201, 4))),
        ("LoopMembers", "LoopMembersUnfair", 13, None),
        ("BoxFork", "BoxFork", 0, Some((64, 194, 7))),
        ("BoxFork", "BoxForkFail", 13, None),
        ("ViewLive", "ViewLive", 0, Some((2, 3, 2))),
        ("ViewLive", "ViewLiveFail", 13, None),
    ] {
        let tla = format!("specs/regress/{spec}.tla");
        let cfg = format!("specs/regress/{cfg}.cfg");
        let o = run(&["check", &tla, &cfg, "--cpu", "--threads", "1", "--json"]);
        let v = json(&o);
        assert_eq!(o.status.code(), Some(code), "{cfg}: {v}");
        match want {
            Some(want) => assert_eq!(counts(&v), want, "{cfg}: {v}"),
            None => assert_eq!(v["result"], "violation", "{cfg}: {v}"),
        }
    }
    // the failing property is the one TLC names
    let v = json(&run(&[
        "check",
        "specs/regress/BoxFork.tla",
        "specs/regress/BoxForkFail.cfg",
        "--cpu",
        "--json",
    ]));
    assert_eq!(v["violation"]["property"], "Fails", "{v}");
}

/// Under a VIEW the tableau reads each successor Next generates rather than its view's state,
/// a tableau node first reached at an explored view through another of its states is refused,
/// parallel steps to a view with different action atoms (where TLC's verdict flips with `-fp`)
/// are refused, and a lasso closes on a state of its first state's view with the step TLC
/// takes; a witness search tries every disjunct at a value, with the conjuncts after it,
/// before the next value; `[A]_v` and `<<A>>_v` in an action skip the subscript A decides,
/// `<<A>>_v` walks A first, and `ENABLED [A]_v` reads v only where A has no witness; and an
/// inferred set widens past its integer room for a few rounds. Each verdict and pass's counts
/// are TLC's, from specs/regress/manifest.json
#[test]
fn view_edges_witness_order_and_subscripts_match_tlc() {
    enum Tlc {
        /// Distinct states, states generated and depth
        Pass(u64, u64, u64),
        /// An error evaluating the named invariant
        EvalError(&'static str),
        /// An error evaluating the named action property
        ActionEvalError(&'static str),
        /// An error evaluating an atom of the named temporal property, TLC's general error
        LivenessEvalError(&'static str),
        /// The named invariant violated by a trace of the given length
        Violation(&'static str, usize),
        /// TLC's verdict on the named temporal property rests on a tableau node it expands
        /// from a successor the graph of views does not hold, so the check refuses it
        Refused(&'static str),
        /// Two steps from one state reach the same (view, tableau) node with different action
        /// atoms, where TLC's verdict depends on `-fp`, so the check refuses it
        RefusedEdge(&'static str),
    }
    for (spec, cfg, want) in [
        // TLC flips on ViewEdge between -fp 0 (violated) and -fp 34 (passes) because Left and
        // the stutter both reach (view 0, q0) with different <<Next>>_x bits
        ("ViewEdge", "ViewEdge", Tlc::RefusedEdge("ReachesTwo")),
        // TLC reports Response violated with 1 distinct state: x = 1 reaches the node
        // pending x = 2 at x = 0's view, explored already, which TLC expands from x = 1
        (
            "ViewTableau",
            "ViewTableauResponse",
            Tlc::Refused("Response"),
        ),
        ("ViewTableau", "ViewTableauReaches", Tlc::Pass(1, 2, 1)),
        (
            "ViewTableau",
            "ViewTableauError",
            Tlc::LivenessEvalError("ReachesOneError"),
        ),
        // TLC flips on both ViewEdgeOrder configs between -fp 0 and -fp 34 because Wrong and
        // Right both reach (view 0, q0) with different <<Right>>_x bits
        ("ViewEdgeOrder", "ViewEdgeOrder", Tlc::RefusedEdge("Live")),
        (
            "ViewEdgeOrder",
            "ViewEdgeOrderFirst",
            Tlc::RefusedEdge("Live"),
        ),
        ("WitnessOrder", "WitnessOrder", Tlc::EvalError("Inv")),
        (
            "ActionWitnessOrder",
            "ActionWitnessOrder",
            Tlc::ActionEvalError("Prop"),
        ),
        ("WitnessNested", "WitnessNestedErr", Tlc::EvalError("Inv")),
        ("WitnessNested", "WitnessNestedOk", Tlc::Pass(2, 4, 1)),
        ("BoxShortCircuit", "BoxShortCircuit", Tlc::Pass(2, 4, 1)),
        ("AngleShortCircuit", "AngleShortCircuit", Tlc::Pass(2, 4, 1)),
        ("SetRoom", "SetRoom", Tlc::Pass(4, 8, 2)),
        (
            "WitnessSuffix",
            "WitnessSuffixErr",
            Tlc::EvalError("InvErr"),
        ),
        ("WitnessSuffix", "WitnessSuffixOk", Tlc::Pass(2, 4, 1)),
        ("SetRoomRounds", "SetRoomRounds", Tlc::Pass(5, 7, 3)),
        ("CopyBagRoom", "CopyBagRoom", Tlc::Pass(7, 11, 3)),
        ("CopyUnionRoom", "CopyUnionRoom", Tlc::Pass(3, 4, 3)),
        ("WideSetRoom", "WideSetRoom", Tlc::Violation("TypeOK", 2)),
        ("AngleWalk", "AngleWalk", Tlc::Pass(2, 3, 2)),
        ("AngleWitness", "AngleWitness", Tlc::Pass(2, 4, 1)),
        (
            "BoxEnabledShortCircuit",
            "BoxEnabledShortCircuit",
            Tlc::Pass(2, 4, 1),
        ),
    ] {
        let tla = format!("specs/regress/{spec}.tla");
        let cfg = format!("specs/regress/{cfg}.cfg");
        let o = run(&["check", &tla, &cfg, "--cpu", "--threads", "1", "--json"]);
        let v = json(&o);
        match want {
            Tlc::Pass(d, g, depth) => {
                assert_eq!(o.status.code(), Some(0), "{cfg}: {v}");
                assert_eq!(counts(&v), (d, g, depth), "{cfg}: {v}");
            }
            Tlc::EvalError(name) => {
                assert_eq!(v["error"]["kind"], "evaluation", "{cfg}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.starts_with(&format!("Error: Evaluating invariant {name}")),
                    "{cfg}: {v}"
                );
            }
            Tlc::ActionEvalError(name) => {
                assert_eq!(
                    v["error"]["kind"], "action_property_evaluation",
                    "{cfg}: {v}"
                );
                assert_eq!(v["error"]["property"], name, "{cfg}: {v}");
            }
            Tlc::LivenessEvalError(name) => {
                assert_eq!(o.status.code(), Some(255), "{cfg}: {v}");
                assert_eq!(v["error"]["kind"], "liveness_evaluation", "{cfg}: {v}");
                let atom = v["error"]["atom"].as_str().unwrap_or_default();
                assert!(atom.starts_with(&format!("{name}:")), "{cfg}: {v}");
            }
            Tlc::Violation(name, len) => {
                assert_eq!(o.status.code(), Some(12), "{cfg}: {v}");
                assert_eq!(v["violation"]["property"], name, "{cfg}: {v}");
                assert_eq!(v["trace"].as_array().map(Vec::len), Some(len), "{cfg}: {v}");
            }
            Tlc::Refused(name) => {
                assert_eq!(o.status.code(), Some(1), "{cfg}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(message.contains(&format!("{name}'s tableau")), "{cfg}: {v}");
            }
            Tlc::RefusedEdge(name) => {
                assert_eq!(o.status.code(), Some(1), "{cfg}: {v}");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.contains("different action atoms") && message.contains(name),
                    "{cfg}: {v}"
                );
            }
        }
    }
    // TLC's lasso: x = 0, n = 0 steps to x = 1, n = 1, whose step to x = 0, n = 2 is back to
    // state 1's view
    let v = json(&run(&[
        "check",
        "specs/regress/ViewLive.tla",
        "specs/regress/ViewLiveFail.cfg",
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--threads",
        "1",
        "--json",
    ]));
    let lasso = &v["lasso_trace"];
    let states: Vec<_> = lasso["cycle"]
        .as_array()
        .expect("a cycle")
        .iter()
        .map(|s| (s["vars"]["x"].clone(), s["vars"]["n"].clone()))
        .collect();
    assert_eq!(
        states,
        [
            (serde_json::json!(0), serde_json::json!(0)),
            (serde_json::json!(1), serde_json::json!(1))
        ],
        "{v}"
    );
    assert_eq!(lasso["stem"], serde_json::json!([]), "{v}");
    assert_eq!(lasso["back_to"]["state"], 1, "{v}");
    assert_eq!(lasso["back_to"]["action"], "Next", "{v}");
}

#[test]
fn liveness_action_guard_and_temporal_if_preserve_eval_errors() {
    let dir = target().join(format!("cli-test-live-eval-err-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp spec dir");

    // a later false guard (x' = 1 on 0 -> 0) must not hide an earlier Assert(FALSE, ...)
    let act_tla = dir.join("ActAssert.tla");
    let act_cfg = dir.join("ActAssert.cfg");
    std::fs::write(
        &act_tla,
        "\
---- MODULE ActAssert ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x' \\in 0..1
Prop == [][Assert(FALSE, \"boom\") /\\ x' = 1]_x
====
",
    )
    .expect("write ActAssert.tla");
    std::fs::write(&act_cfg, "INIT Init\nNEXT Next\nPROPERTY Prop\n").expect("write ActAssert.cfg");
    let act = run(&[
        "check",
        act_tla.to_str().unwrap(),
        act_cfg.to_str().unwrap(),
        "--cpu",
        "--json",
    ]);
    // TLC stops on the Assert with its exit code for one, 14
    assert_eq!(act.status.code(), Some(14), "{}", stdout(&act));
    let act_v = json(&act);
    assert_eq!(act_v["result"], "error");
    assert_eq!(act_v["error"]["kind"], "action_property_assert");

    // folding IF Assert(FALSE, ...) THEN ... ELSE ... must not drop the failed Assert
    let if_tla = dir.join("IfAssert.tla");
    let if_cfg = dir.join("IfAssert.cfg");
    std::fs::write(
        &if_tla,
        "\
---- MODULE IfAssert ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x' = x
Prop == IF Assert(FALSE, \"boom\") THEN <>(x = 0) ELSE <>(x = 1)
====
",
    )
    .expect("write IfAssert.tla");
    std::fs::write(&if_cfg, "INIT Init\nNEXT Next\nPROPERTY Prop\n").expect("write IfAssert.cfg");
    let if_out = run(&[
        "check",
        if_tla.to_str().unwrap(),
        if_cfg.to_str().unwrap(),
        "--cpu",
        "--json",
    ]);
    let _ = std::fs::remove_dir_all(&dir);
    // TLC evaluates the constant guard as it builds the tableau and stops with its general
    // error, 255
    assert_eq!(if_out.status.code(), Some(255), "{}", stdout(&if_out));
    let if_v = json(&if_out);
    assert_eq!(if_v["result"], "error");
    assert_eq!(if_v["error"]["kind"], "temporal_evaluation");
}

/// `--continue` against TLC's `-continue`, whose single-worker logs are in
/// `results/tlc/regress/continue_*`
mod continue_search {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;

    /// What a TLC log reports: its totals, how many states failed each invariant, the first
    /// trace printed for each invariant and for a deadlock as (variable, value) lists
    struct Tlc {
        generated: u64,
        distinct: u64,
        depth: u64,
        failed: BTreeMap<String, u64>,
        first: BTreeMap<String, Vec<BTreeMap<String, String>>>,
    }

    fn tlc(log: &str) -> Tlc {
        let path = repo().join("results/tlc/regress").join(log);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let number = |line: &str, i: usize| -> u64 {
            line.split_whitespace()
                .nth(i)
                .and_then(|n| n.trim_end_matches('.').parse().ok())
                .unwrap_or_else(|| panic!("no number in {line:?}"))
        };
        let mut t = Tlc {
            generated: 0,
            distinct: 0,
            depth: 0,
            failed: BTreeMap::new(),
            first: BTreeMap::new(),
        };
        // the failure whose trace is being read, and its states so far
        let mut open: Option<(String, Vec<BTreeMap<String, String>>)> = None;
        let close = |open: &mut Option<(String, Vec<BTreeMap<String, String>>)>, t: &mut Tlc| {
            if let Some((what, states)) = open.take() {
                t.first.entry(what).or_insert(states);
            }
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("Error: Invariant ") {
                close(&mut open, &mut t);
                // a name may be a location, `line 23, col 9 to ... of module M`
                let name = rest
                    .split(" is violated")
                    .next()
                    .expect("a name")
                    .to_string();
                *t.failed.entry(name.clone()).or_default() += 1;
                open = Some((name, Vec::new()));
            } else if line == "Error: Deadlock reached." {
                close(&mut open, &mut t);
                open = Some(("deadlock".to_string(), Vec::new()));
            } else if line.contains("states generated, ") {
                close(&mut open, &mut t);
                t.generated = number(line, 0);
                t.distinct = number(line, 3);
            } else if line.starts_with("The depth of the complete state graph search is") {
                t.depth = number(line, 9);
            } else if let Some((_, states)) = &mut open {
                if line.starts_with("State ") {
                    states.push(BTreeMap::new());
                } else if let Some((var, val)) = line.trim_start_matches("/\\ ").split_once(" = ")
                    && let Some(s) = states.last_mut()
                {
                    s.insert(var.to_string(), val.to_string());
                }
            }
        }
        t
    }

    /// The trace of a reported failure as (variable, value) lists, values as TLC prints them
    fn steps(trace: &Value) -> Vec<BTreeMap<String, String>> {
        trace
            .as_array()
            .expect("a trace")
            .iter()
            .map(|s| {
                s["tla"]
                    .as_object()
                    .expect("TLA+ values")
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_str().expect("text").to_string()))
                    .collect()
            })
            .collect()
    }

    fn continued(args: &[&str]) -> (Output, Value) {
        let out = run(&[args, &["--cpu", "--continue", "--json"]].concat());
        let v = json(&out);
        (out, v)
    }

    #[test]
    fn every_invariant_is_reported_with_tlc_counts_and_traces() {
        // NotXTwo fails at depth 3 and SumBelowSix at depth 7, and the search carries on from
        // the states that fail: all 20 are reached, as TLC -continue reaches them
        let want = tlc("continue_grid-continue-w1.log");
        let (out, v) = continued(&["check", "tests/specs/ContinueGrid.tla"]);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["result"], "violation");
        assert_eq!(v["violation"]["property"], "NotXTwo");
        assert_eq!(counts(&v), (want.distinct, want.generated, want.depth));
        assert_eq!(counts(&v), (20, 32, 8));

        let found = v["violations"].as_array().expect("violations");
        let names: Vec<&str> = found
            .iter()
            .map(|f| f["name"].as_str().expect("name"))
            .collect();
        assert_eq!(names, ["NotXTwo", "SumBelowSix"]);
        for f in found {
            let name = f["name"].as_str().expect("name");
            assert_eq!(f["kind"], "invariant");
            assert_eq!(f["states"].as_u64(), Some(want.failed[name]), "{name}");
            // each shortest trace is the first one TLC prints for that invariant
            let first = &want.first[name];
            assert_eq!(f["depth"].as_u64(), Some(first.len() as u64), "{name}");
            assert_eq!(&steps(&f["trace"]), first, "{name}");
        }
        assert_eq!(v["trace"], found[0]["trace"]);

        let human = run(&[
            "check",
            "tests/specs/ContinueGrid.tla",
            "--cpu",
            "--continue",
        ]);
        let text = stdout(&human);
        assert_eq!(human.status.code(), Some(12), "{text}");
        for line in [
            "Model checking completed. Found 2 kinds of error:",
            "  Invariant NotXTwo is violated in 4 states; the shortest trace has 3 states.",
            "  Invariant SumBelowSix is violated in 3 states; the shortest trace has 7 states.",
            "32 states generated, 20 distinct states found, 0 states left on queue.",
            "The depth of the complete state graph search is 8.",
        ] {
            assert!(text.contains(line), "{line:?} in {text}");
        }
        assert_eq!(
            text.matches("Error: The behavior up to this point is:")
                .count(),
            2
        );

        // without --continue the check stops at the first violation, and the JSON has no list
        let first = run(&["check", "tests/specs/ContinueGrid.tla", "--cpu", "--json"]);
        let v = json(&first);
        assert_eq!(first.status.code(), Some(12), "{v}");
        assert_eq!(v["violation"]["property"], "NotXTwo");
        assert!(v["stats"].is_null() && v.get("violations").is_none(), "{v}");
    }

    #[test]
    fn deadlock_and_invariant_are_both_reported() {
        // TLC -continue stops at its first deadlock, x = 11 at depth 2; warpspec reports it and
        // the deadlock at x = 5 too, and searches every state as TLC -continue -deadlock does
        let stops = tlc("continue_deadlock-continue-w1.log");
        let full = tlc("continue_deadlock-continue-nodeadlock-w1.log");
        let (out, v) = continued(&["check", "tests/specs/ContinueDeadlock.tla"]);
        // the invariant outranks the deadlock for the exit code, as in one level of the
        // default search
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(counts(&v), (full.distinct, full.generated, full.depth));
        assert_eq!(counts(&v), (8, 8, 6));

        let found = v["violations"].as_array().expect("violations");
        assert_eq!(found.len(), 2, "{v}");
        assert_eq!(
            (&found[0]["kind"], &found[0]["name"]),
            (&json!("invariant"), &json!("NotTwo"))
        );
        assert_eq!(found[0]["states"].as_u64(), Some(stops.failed["NotTwo"]));
        assert_eq!(steps(&found[0]["trace"]), stops.first["NotTwo"]);
        assert_eq!(
            (&found[1]["kind"], &found[1]["name"]),
            (&json!("deadlock"), &Value::Null)
        );
        assert_eq!(found[1]["states"], 2);
        assert_eq!(found[1]["depth"], 2);
        assert_eq!(steps(&found[1]["trace"]), stops.first["deadlock"]);
    }

    #[test]
    fn pruned_states_count_once_per_generated_copy() {
        // Next generates each step twice and the CONSTRAINT prunes x = 3: TLC -continue reports
        // Small at the kept x = 2 once and at the pruned x = 3 once for each copy
        let want = tlc("continue_pruned-continue-w1.log");
        let (out, v) = continued(&["check", "tests/specs/ContinuePruned.tla"]);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(counts(&v), (want.distinct, want.generated, want.depth));
        assert_eq!(counts(&v), (3, 7, 3));
        let found = v["violations"].as_array().expect("violations");
        assert_eq!(found.len(), 1, "{v}");
        assert_eq!(found[0]["name"], "Small");
        assert_eq!(found[0]["states"].as_u64(), Some(want.failed["Small"]));
        assert_eq!(want.failed["Small"], 3);
        assert_eq!(steps(&found[0]["trace"]), want.first["Small"]);
    }

    #[test]
    fn no_violation_passes_as_without_continue() {
        let want = tlc("continue_grid_clean-continue-w1.log");
        let plain = tlc("continue_grid_clean-w1.log");
        assert_eq!(
            (want.distinct, want.generated, want.depth),
            (plain.distinct, plain.generated, plain.depth)
        );
        let args = [
            "check",
            "tests/specs/ContinueGrid.tla",
            "tests/specs/ContinueGridClean.cfg",
        ];
        let (out, v) = continued(&args);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["result"], "ok");
        assert_eq!(v["violations"], json!([]));
        assert_eq!(counts(&v), (want.distinct, want.generated, want.depth));

        let default = run(&[&args[..], &["--cpu", "--json"]].concat());
        let d = json(&default);
        assert_eq!(default.status.code(), Some(0), "{d}");
        assert_eq!(counts(&d), counts(&v));
        assert!(d.get("violations").is_none(), "{d}");
    }

    #[test]
    fn wide_levels_give_the_same_report_on_any_thread_count() {
        // levels of up to a few thousand states, so every worker reaches successors others
        // reach too
        let want = tlc("continue_wide-continue-w1.log");
        let report = |threads: &str| {
            let out = run(&[
                "check",
                "tests/specs/ContinueWide.tla",
                "--cpu",
                "--continue",
                "--json",
                "--threads",
                threads,
            ]);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{v}");
            v
        };
        let one = report("1");
        assert_eq!(counts(&one), (want.distinct, want.generated, want.depth));
        assert_eq!(counts(&one), (32_768, 143_361, 36));
        assert!(
            one["stats"]["widest_level"].as_u64().expect("widest") > 2048,
            "{one}"
        );
        let found = one["violations"].as_array().expect("violations");
        let names: Vec<&str> = found
            .iter()
            .map(|f| f["name"].as_str().expect("name"))
            .collect();
        assert_eq!(names, ["SumNotTwo", "NotCorner"]);
        for f in found {
            let name = f["name"].as_str().expect("name");
            assert_eq!(f["states"].as_u64(), Some(want.failed[name]), "{name}");
            assert_eq!(
                f["depth"].as_u64(),
                Some(want.first[name].len() as u64),
                "{name}"
            );
        }

        let many = report("8");
        assert_eq!(counts(&many), counts(&one));
        assert_eq!(many["violations"], one["violations"]);
    }

    #[test]
    fn a_property_of_several_clauses_is_a_failure_for_each() {
        // TLC names each []P clause of Both by where it is written and reports 4 and 3 states,
        // the first at depth 3 and the second at depth 7
        let want = tlc("continue_grid_property-continue-w1.log");
        let (out, v) = continued(&[
            "check",
            "tests/specs/ContinueGrid.tla",
            "tests/specs/ContinueGridProperty.cfg",
        ]);
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(counts(&v), (want.distinct, want.generated, want.depth));
        let found = v["violations"].as_array().expect("violations");
        let clauses = [
            (
                "line 23, col 9 to line 23, col 17 of module ContinueGrid",
                4,
                3,
            ),
            (
                "line 23, col 22 to line 23, col 34 of module ContinueGrid",
                3,
                7,
            ),
        ];
        assert_eq!(found.len(), clauses.len(), "{v}");
        for (f, (name, states, depth)) in found.iter().zip(clauses) {
            assert_eq!(f["name"], name, "{v}");
            assert_eq!(f["states"].as_u64(), Some(want.failed[name]), "{name}");
            assert_eq!(f["states"], states, "{name}");
            assert_eq!(f["depth"], depth, "{name}");
            assert_eq!(steps(&f["trace"]), want.first[name], "{name}");
        }
    }

    /// Every invariant an initial state fails, on the backend a machine without cargo runs: the
    /// JIT checks each invariant alone through the model ABI, as the rustc runner does, and
    /// stops at one it fails to evaluate, as TLC -continue stops
    #[test]
    fn co_failing_invariants_are_reported_without_cargo() {
        let path = path_without_cargo();
        // a cache of its own, so no runner an earlier check built with cargo stands in
        let cache = tempfile::tempdir().expect("temp dir");
        let check = |spec: &str, backend: &str| {
            let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
                .env("WARPSPEC_TIER0", "off")
                .args(["check", spec, "--cpu", "--continue", "--json"])
                .args(["--cpu-backend", backend, "--cache-dir"])
                .arg(cache.path())
                .env("PATH", &path)
                .env_remove("WARPSPEC_CACHE_DIR")
                .env_remove("WARPSPEC_CPU_BACKEND")
                .current_dir(repo())
                .output()
                .expect("run warpspec");
            let v = json(&out);
            assert_eq!(v["cpu_backend"], backend, "{v}");
            let found: Vec<(String, String)> = v["violations"]
                .as_array()
                .expect("violations")
                .iter()
                .map(|f| (f["kind"].to_string(), f["name"].to_string()))
                .collect();
            (out.status.code(), v, found)
        };
        let pair = |kind: &str, name: &str| (format!("{kind:?}"), format!("{name:?}"));
        let backend = "jit";
        // TLC -continue on ContinueAll reports Inv1 and Inv2 on its one initial state
        let (code, v, found) = check("specs/regress/ContinueAll.tla", backend);
        assert_eq!(code, Some(12), "{backend}: {v}");
        assert_eq!(
            found,
            [pair("invariant", "Inv1"), pair("invariant", "Inv2")],
            "{backend}: {v}"
        );
        for f in v["violations"].as_array().expect("violations") {
            assert_eq!(f["states"].as_u64(), Some(1), "{backend}: {v}");
            assert_eq!(
                f["trace"].as_array().map(Vec::len),
                Some(1),
                "{backend}: {v}"
            );
        }

        // Inv1 divides by zero there, so Inv2, which fails too, is never checked; TLC exits
        // 75 inside Init with 1 distinct, 1 generated, depth 1
        let (code, v, found) = check("tests/specs/ContinueAllEvalError.tla", backend);
        assert_eq!(code, Some(75), "{backend}: {v}");
        assert_eq!(counts(&v), (1, 1, 1), "{backend}: {v}");
        assert_eq!(found, [pair("evaluation", "Inv1")], "{backend}: {v}");
        assert_eq!(v["error"]["invariant"], "Inv1", "{backend}: {v}");
    }

    #[test]
    fn a_skipped_successor_is_reported_with_partial_totals() {
        // 10 \div (2 - x) fails at x = 2, where the default run stops, and the search goes on
        // to x = 3; the action that failed still counts as generated
        let (out, v) = continued(&["check", "specs/regress/GuardErr.tla"]);
        // the Integers module's error, which TLC -continue exits 255 on
        assert_eq!(out.status.code(), Some(255), "{v}");
        let found = v["violations"].as_array().expect("violations");
        assert_eq!(found.len(), 1, "{v}");
        assert_eq!(found[0]["kind"], "next_evaluation");
        assert_eq!(found[0]["name"], "Next", "{v}");
        assert_eq!(
            (found[0]["states"].as_u64(), found[0]["depth"].as_u64()),
            (Some(1), Some(3))
        );
        assert_eq!(counts(&v), (4, 5, 4));
        assert!(
            v["notes"].as_array().expect("notes").iter().any(|n| n
                .as_str()
                .is_some_and(|n| n.contains("cover the states reached"))),
            "{v}"
        );

        // each message once: the human report prints them from the summary, not the runner's log
        let human = run(&["check", "specs/regress/GuardErr.tla", "--cpu", "--continue"]);
        let text = stdout(&human);
        assert_eq!(human.status.code(), Some(255), "{text}");
        assert_eq!(
            text.matches("Error: Evaluating action Next failed").count(),
            1,
            "{text}"
        );
        let limited = run(&[
            "check",
            "tests/specs/ContinueGrid.tla",
            "--cpu",
            "--continue",
            "--trace-limit",
            "2",
        ]);
        let text = stdout(&limited);
        assert_eq!(limited.status.code(), Some(12), "{text}");
        assert_eq!(
            text.matches("No counterexample trace: ").count(),
            2,
            "{text}"
        );
        assert!(!text.contains("no counterexample trace for"), "{text}");

        let (full, v) = continued(&["check", "tests/specs/ContinueGrid.tla", "--slots", "2"]);
        assert_eq!(full.status.code(), Some(1), "{v}");
        assert_eq!(v["error"]["kind"], "capacity");
        let hint = v["error"]["hint"].as_str().expect("hint");
        assert!(
            hint.contains("--slots") && !hint.contains("--compact"),
            "{hint}"
        );
    }

    #[test]
    fn gpu_and_compact_are_usage_errors() {
        for extra in [&["--gpu"][..], &["--compact", "1024"][..]] {
            let out = run(&[
                &[
                    "check",
                    "tests/specs/ContinueGrid.tla",
                    "--continue",
                    "--json",
                ][..],
                extra,
            ]
            .concat());
            assert_eq!(out.status.code(), Some(1), "{extra:?}");
            let v = json(&out);
            assert_eq!(v["error"]["kind"], "usage", "{v}");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .expect("message")
                    .contains("--continue"),
                "{v}"
            );
        }
    }
}

/// A fresh directory under the target directory
fn fresh_dir(name: &str) -> PathBuf {
    let d = target().join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn checkpoint_pauses_and_recover_ends_with_tlc_counts() {
    let dir = fresh_dir("checkpoint-cli");
    let spill = target().join("checkpoint-cli-spill");
    std::fs::create_dir_all(&spill).expect("spill dir");
    let (d, sp) = (dir.to_str().expect("utf-8"), spill.to_str().expect("utf-8"));
    let spec = [
        "check",
        "specs/ewd998/EWD998.tla",
        "specs/ewd998/EWD998_N3_safety.cfg",
        "--threads",
        "8",
        "--json",
    ];
    // no --cpu: a checkpointing check runs on the CPU; the testing hook pauses it at depth 30
    // as Ctrl-C would, saving the spill tier's runs to resume without --spill
    let save = [
        "--checkpoint",
        d,
        "--checkpoint-interval",
        "0",
        "--compact",
        "1024",
        "--slots",
        "2^16",
        "--spill",
        sp,
        "--spill-ram",
        "64K",
    ];
    let paused = warpspec(&[&spec[..], &save].concat())
        .env("TLAGPU_PAUSE_AT_DEPTH", "30")
        .output()
        .expect("run warpspec");
    let v = json(&paused);
    assert_eq!(paused.status.code(), Some(3), "{v}");
    assert_eq!(
        (v["result"].as_str(), v["exit_code"].as_u64()),
        (Some("paused"), Some(3))
    );
    assert_eq!(v["backend"], "cpu");
    assert_eq!(v["stats"]["depth"], 30, "{v}");
    assert_eq!(v["checkpoint"]["dir"], d, "{v}");
    assert!(dir.join("manifest.json").is_file());

    let done = run(&[&spec[..], &["--recover", d]].concat());
    let v = json(&done);
    assert_eq!(done.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (1_520_618, 11_238_019, 59));
    assert_eq!(v["checkpoint"]["recovered_depth"], 30, "{v}");

    // checkpoints save the CPU search
    let gpu = run(&[
        "check",
        "specs/ewd998/EWD998.tla",
        "--gpu",
        "--checkpoint",
        d,
    ]);
    assert_eq!(gpu.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&gpu.stderr).contains("--checkpoint"),
        "{gpu:?}"
    );
    let lone = run(&[
        "check",
        "specs/ewd998/EWD998.tla",
        "--checkpoint-interval",
        "5",
    ]);
    assert_eq!(lone.status.code(), Some(1));
    // a checkpoint of another spec is refused, naming why
    let other = run(&["check", "tests/specs/Jugs.tla", "--json", "--recover", d]);
    let v = json(&other);
    assert_eq!(other.status.code(), Some(1), "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("the checkpoint is of a different model")),
        "{v}"
    );
    // the liveness pass keeps no checkpoint, so asking for one with it is a usage error
    let live_dir = fresh_dir("checkpoint-cli-live");
    let live = run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterUnfair.cfg",
        "--json",
        "--checkpoint",
        live_dir.to_str().expect("utf-8"),
    ]);
    let v = json(&live);
    assert_eq!(live.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "usage", "{v}");
}

#[test]
fn violation_after_recover_prints_the_trace_from_init() {
    let dir = fresh_dir("checkpoint-cli-jugs");
    let d = dir.to_str().expect("utf-8");
    let paused = warpspec(&[
        "check",
        "tests/specs/Jugs.tla",
        "--checkpoint",
        d,
        "--checkpoint-interval",
        "0",
    ])
    .env("TLAGPU_PAUSE_AT_DEPTH", "2")
    .output()
    .expect("run warpspec");
    let text = stdout(&paused);
    assert_eq!(paused.status.code(), Some(3), "{text}");
    assert!(text.contains("Paused: the search is saved"), "{text}");
    assert!(
        text.contains(&format!("Resume with: --recover {d}")),
        "{text}"
    );

    let human = run(&["check", "tests/specs/Jugs.tla", "--recover", d]);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(12), "{text}");
    assert!(
        text.contains("Error: Invariant NotSolved is violated."),
        "{text}"
    );
    assert!(text.contains("State 1: <Initial predicate>"), "{text}");
    let out = run(&["check", "tests/specs/Jugs.tla", "--json", "--recover", d]);
    let v = json(&out);
    let steps = v["trace"].as_array().expect("trace array");
    assert_eq!(steps.len(), 7, "{v}");
    assert_eq!(steps[0]["action"], "Initial predicate", "{v}");
    assert_eq!(steps[6]["vars"]["big"], 4, "{v}");
}

/// A model with values no packed layout holds keeps them as handles into an interned arena:
/// its counts match TLC's, its traces print the values, and a checkpoint saves the arena so a
/// recovered search reads the same handles
#[test]
fn interned_values_match_tlc_and_survive_a_checkpoint() {
    let spec = "specs/regress/InternSymSeqs.tla";
    let cpu = |spec: &str, cfg: &str, extra: &[&str]| -> (Output, Value) {
        let out = run(&[&["check", spec, cfg, "--cpu", "--json"][..], extra].concat());
        let v = json(&out);
        (out, v)
    };

    // a sequence of sequences that SelectSeq filters, which SYMMETRY permutes inside: no
    // length bound packs it, so it is interned and canonicalized by permuting the arena's
    // values
    let (out, v) = cpu(spec, "specs/regress/InternSymSeqs.cfg", &[]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (115, 223, 8), "{v}");
    assert!(v["notes"].to_string().contains("held as handles"), "{v}");

    // a set of sets over a universe of 2^15 values that SYMMETRY permutes packs as a sparse
    // set, whose slots each image sorts again, and its trace prints the sets
    let sym = "specs/regress/InternSym.tla";
    let (out, v) = cpu(sym, "specs/regress/InternSym.cfg", &[]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (31, 86, 3), "{v}");
    assert!(!v["notes"].to_string().contains("held as handles"), "{v}");
    let (out, v) = cpu(sym, "specs/regress/InternSymTrace.cfg", &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Small", "{v}");
    let steps = v["trace"].as_array().expect("trace array");
    assert_eq!(steps.len(), 3, "{v}");
    assert_eq!(steps[0]["tla"]["groups"], "{}", "{v}");
    let last = steps[2]["vars"]["groups"]
        .as_array()
        .expect("groups as a JSON list");
    assert_eq!(last.len(), 2, "{v}");
    assert!(
        last.iter()
            .all(|t| t.as_array().is_some_and(|t| t.len() == 13)),
        "{v}"
    );

    // a set of sets with no SYMMETRY packs statically as a sparse set instead
    let sets = run(&[
        "check",
        "specs/regress/InternSetOfSets.tla",
        "--cpu",
        "--json",
    ]);
    let v = json(&sets);
    assert_eq!(sets.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (482, 1366, 4), "{v}");
    assert!(!v["notes"].to_string().contains("held as handles"), "{v}");

    // nested sequences filtered with a LAMBDA, and membership in Seq(Seq(Nat)) and Int
    // tested without listing them
    let shapes = run(&["check", "specs/regress/InternShapes.tla", "--cpu", "--json"]);
    let v = json(&shapes);
    assert_eq!(shapes.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (107, 152, 9), "{v}");

    // an invariant's set of runtime sequences too many to list, computed in the arena
    // though no variable holds a handle
    let temps = run(&["check", "specs/regress/InternTemps.tla", "--cpu", "--json"]);
    let v = json(&temps);
    assert_eq!(temps.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (121, 121, 5), "{v}");

    // the trace decodes each handle back into the sequence it names, the least image of
    // each state as TLC prints it
    let trace_cfg = "specs/regress/InternSymSeqsTrace.cfg";
    let trace = [
        "<<>>",
        "<<<<p1>>>>",
        "<<<<p1>>, <<p1, p1>>>>",
        "<<<<p1>>, <<p1, p1>>, <<p1, p1, p1, p1>>>>",
    ];
    let tla = |v: &Value| -> Vec<String> {
        v["trace"]
            .as_array()
            .expect("trace array")
            .iter()
            .map(|s| s["tla"]["q"].as_str().expect("q as TLA+").to_string())
            .collect()
    };
    let (out, v) = cpu(spec, trace_cfg, &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Short", "{v}");
    assert_eq!(tla(&v), trace, "{v}");

    // a paused search saves the arena beside the frontier, and recovering it ends with
    // TLC's counts and a trace whose handles still decode
    // the trace's violation is four states deep, so its search pauses two levels in
    for (name, cfg, code, pause) in [
        (
            "checkpoint-interned",
            "specs/regress/InternSymSeqs.cfg",
            0,
            "3",
        ),
        ("checkpoint-interned-trace", trace_cfg, 12, "2"),
    ] {
        let dir = fresh_dir(name);
        let d = dir.to_str().expect("utf-8");
        let paused = warpspec(&[
            "check",
            spec,
            cfg,
            "--json",
            "--checkpoint",
            d,
            "--checkpoint-interval",
            "0",
        ])
        .env("TLAGPU_PAUSE_AT_DEPTH", pause)
        .output()
        .expect("run warpspec");
        let v = json(&paused);
        assert_eq!(paused.status.code(), Some(3), "{v}");
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest JSON");
        let data = dir.join(manifest["data"].as_str().expect("data dir"));
        let arena = std::fs::metadata(data.join("arena.bin")).expect("arena.bin");
        assert_eq!(
            manifest["intern"]["bytes"].as_u64(),
            Some(arena.len()),
            "{manifest}"
        );

        let (done, v) = cpu(spec, cfg, &["--recover", d]);
        assert_eq!(done.status.code(), Some(code), "{v}");
        if code == 0 {
            assert_eq!(v["checkpoint"]["recovered_depth"], 3, "{v}");
            assert_eq!(counts(&v), (115, 223, 8), "{v}");
            continue;
        }
        assert_eq!(tla(&v), trace, "{v}");

        // the recovered states' handles mean nothing without their arena, so a damaged one
        // stops the recovery
        let path = data.join("arena.bin");
        let mut bytes = std::fs::read(&path).expect("read arena.bin");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes).expect("write arena.bin");
        let (bad, v) = cpu(spec, cfg, &["--recover", d]);
        assert_eq!(bad.status.code(), Some(1), "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("arena.bin is truncated or corrupt")),
            "{v}"
        );
    }
}

/// Loops over interned values evaluate as TLC does: each iteration's `TLCSet` acts, strings
/// follow TLC's order, the first of several bounds varies fastest, a tuple bound or a body
/// that is no Boolean raises TLC's error, and a function set's described domain is listed.
/// Each spec's counts or verdict are TLC's (`specs/regress/manifest.json`)
#[test]
fn interned_loops_follow_tlc() {
    // each spec with what TLC reports for it
    enum Tlc {
        /// Distinct states, states generated and depth
        Pass(u64, u64, u64),
        /// An error evaluating invariant `Bad`
        EvalError,
        /// Invariant `Bad` violated
        Violation,
    }
    let cases = [
        ("InternLoopEffects", Tlc::Pass(4, 4, 4)),
        ("InternChooseStrings", Tlc::Pass(2, 2, 2)),
        ("InternLoopBool", Tlc::EvalError),
        ("InternTupleBind", Tlc::EvalError),
        ("InternLoopOrder", Tlc::Pass(3, 3, 3)),
        ("InternLazyProduct", Tlc::Pass(2, 2, 2)),
        ("InternLazyDomain", Tlc::Pass(2, 2, 2)),
        ("InternNewNames", Tlc::Violation),
        ("InternLazyKind", Tlc::EvalError),
        ("InternModelNat", Tlc::Pass(2, 2, 2)),
        ("InternFunDomain", Tlc::Pass(2, 2, 2)),
        ("InternProdStop", Tlc::Pass(1, 1, 1)),
        ("InternSkippedNames", Tlc::Violation),
        ("InternDomainKinds", Tlc::EvalError),
        ("InternRecFieldOrder", Tlc::EvalError),
        ("InternRecFieldOrderRev", Tlc::Pass(2, 2, 2)),
        ("InternSkippedMemo", Tlc::Violation),
        ("InternSkippedMemoNest", Tlc::Violation),
    ];
    for (name, want) in cases {
        let spec = format!("specs/regress/{name}.tla");
        let out = run(&["check", &spec, "--cpu", "--json"]);
        let v = json(&out);
        // the bug each spec pins sits in the arena's loops, so the model must reach them
        assert!(
            v["notes"].to_string().contains("held as handles"),
            "{name}: {v}"
        );
        match want {
            Tlc::Pass(d, g, depth) => {
                assert_eq!(out.status.code(), Some(0), "{name}: {v}");
                assert_eq!(counts(&v), (d, g, depth), "{name}: {v}");
            }
            Tlc::EvalError => {
                // TLC's exit for an invariant it fails to evaluate
                assert_eq!(out.status.code(), Some(76), "{name}: {v}");
                assert_eq!(v["error"]["kind"], "evaluation", "{name}: {v}");
                assert_eq!(
                    v["error"]["message"], "Error: Evaluating invariant Bad failed.",
                    "{name}: {v}"
                );
            }
            Tlc::Violation => {
                assert_eq!(out.status.code(), Some(12), "{name}: {v}");
                assert_eq!(v["violation"]["property"], "Bad", "{name}: {v}");
            }
        }
    }
}

/// `warpspec check` where `cargo` and `rustc` name nothing, so a check that reached for either
/// fails rather than finding the toolchain on PATH
fn run_without_toolchain(args: &[&str]) -> Output {
    warpspec(args)
        .env("CARGO", "/nonexistent")
        .env("RUSTC", "/nonexistent")
        .env_remove("RUSTC_WRAPPER")
        .output()
        .expect("run warpspec")
}

/// TLC's verdict for a regress model, from specs/regress/manifest.json: its spec, cfg and
/// result, with its distinct states, states generated and depth when it passes
fn regress_verdict(cfg_stem: &str) -> (String, String, String, Option<(u64, u64, u64)>) {
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(repo().join("specs/regress/manifest.json")).expect("manifest"),
    )
    .expect("manifest JSON");
    let cfg = format!("specs/regress/{cfg_stem}.cfg");
    for module in manifest["modules"].as_array().expect("modules") {
        for m in module["models"].as_array().expect("models") {
            if m["path"] == cfg.as_str() {
                let n = |k: &str| m[k].as_u64();
                let counts = match (n("distinctStates"), n("totalStates"), n("stateDepth")) {
                    (Some(d), Some(g), Some(depth)) => Some((d, g, depth)),
                    _ => None,
                };
                return (
                    module["path"].as_str().expect("spec").to_string(),
                    cfg,
                    m["result"].as_str().expect("result").to_string(),
                    counts,
                );
            }
        }
    }
    panic!("{cfg} is not in specs/regress/manifest.json")
}

/// Asserts a JSON report gives TLC's `result` (as specs/regress/manifest.json words it), with
/// its counts when it passes
fn assert_tlc_verdict(
    name: &str,
    out: &Output,
    v: &Value,
    result: &str,
    want: Option<(u64, u64, u64)>,
) {
    let code = out.status.code();
    match result.split_once(": ") {
        None if result == "success" => {
            assert_eq!(code, Some(0), "{name}: {v}");
            assert_eq!(Some(counts(v)), want, "{name}: {v}");
        }
        None if result == "evaluation error" => {
            assert_eq!(code, Some(76), "{name}: {v}");
            assert_eq!(v["error"]["kind"], "evaluation", "{name}: {v}");
        }
        None if result == "deadlock failure" => assert_eq!(code, Some(11), "{name}: {v}"),
        Some(("safety failure", p)) => {
            assert_eq!(code, Some(12), "{name}: {v}");
            assert_eq!(v["violation"]["property"], p, "{name}: {v}");
        }
        Some(("liveness failure", p)) => {
            assert_eq!(code, Some(13), "{name}: {v}");
            assert_eq!(v["violation"]["property"], p, "{name}: {v}");
        }
        _ => panic!("{name}: no assertion for TLC's {result}"),
    }
}

/// `--max-code-mb` and `--max-temps` set the generator's limits and key the cached model: a
/// set over 400 values packs as a bitset under the default limit and matches TLC; under a
/// 1 MB limit it is held as interned handles, where this model's Recv, which forks at a
/// member, is refused, so the error names the bitset's size and the limit that lets it
/// through; and a staging limit stops generation with the flag that raises it
#[test]
fn generator_limits_are_flags_that_key_the_model() {
    let spec = "specs/regress/CodeLimit.tla";
    let check = |extra: &[&str]| -> (Output, Value) {
        let out = run(&[
            &["check", spec, "--cpu", "--cpu-backend", "jit", "--json"][..],
            extra,
        ]
        .concat());
        let v = json(&out);
        (out, v)
    };
    let message = |v: &Value| v["error"]["message"].as_str().unwrap_or("").to_string();

    // TLC's counts (results/tlc/regress/code_limit-w1.log), on tier 0 and JIT
    let out_auto = run(&["check", spec, "--cpu", "--json"]);
    let v_auto = json(&out_auto);
    assert_eq!(out_auto.status.code(), Some(0), "{v_auto}");
    assert_eq!(counts(&v_auto), (602, 1002, 3), "{v_auto}");

    let (out, v) = check(&[]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (602, 1002, 3), "{v}");
    let (out, v) = check(&["--max-code-mb", "0"]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (602, 1002, 3), "{v}");

    // the model the default limit cached is not the one a 1 MB limit gives
    let (out, v) = check(&["--max-code-mb", "1"]);
    assert_eq!(out.status.code(), Some(1), "{v}");
    let msg = message(&v);
    assert!(
        msg.starts_with("generated code is ")
            && msg.contains("MB, over the 1 MB limit (--max-code-mb ")
            && msg.contains("lets it through), and the model does not generate with msgs held as interned handles instead: "),
        "{v}"
    );
    // the limit it names lets the bitset through
    let through = msg
        .split("(--max-code-mb ")
        .nth(1)
        .and_then(|r| r.split(' ').next())
        .expect("a limit");
    let (out, v) = check(&["--max-code-mb", through]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (602, 1002, 3), "{v}");

    let (out, v) = check(&["--max-temps", "1000"]);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert!(
        message(&v).contains("staged code passed 1000 temporaries")
            && message(&v).contains("--max-temps raises the limit"),
        "{v}"
    );
}

/// An action's `\E` over a set of interned values that assigns inside walks the members as a
/// loop level of one slot, beside a second bound or inside another `\E`, with the members'
/// parts indexing packed functions, through a nested EXCEPT path too, and deciding IFs and
/// CASEs; an error in the body stops the run at the state and action where TLC stops,
/// whether a member raises it or every member does. Each verdict and count is TLC's
/// (specs/regress/manifest.json), on one worker and on four
#[test]
fn interned_action_exists_follows_tlc() {
    for (cfg, action) in [
        ("InternActionExists", None),
        ("InternActionNest", None),
        ("InternActionRecords", None),
        ("InternActionError", Some("Past")),
        ("InternActionErrorNone", Some("None")),
    ] {
        let (spec, cfg_path, result, want) = regress_verdict(cfg);
        for threads in ["1", "4"] {
            let out = run_without_toolchain(&[
                "check",
                &spec,
                &cfg_path,
                "--cpu",
                "--cpu-backend",
                "jit",
                "--threads",
                threads,
                "--json",
            ]);
            let v = json(&out);
            let tag = format!("{cfg} {threads}");
            assert_eq!(v["cpu_backend"], "jit", "{tag}: {v}");
            // the loop runs over the arena's members, so the set must be interned; SYMMETRY
            // keeps InternActionRecords's records packed as a sparse set, which permutes them
            if cfg != "InternActionRecords" {
                assert!(
                    v["notes"].to_string().contains("msgs: held as handles"),
                    "{tag}: {v}"
                );
            }
            let Some(action) = action else {
                assert_tlc_verdict(&tag, &out, &v, &result, want);
                continue;
            };
            assert_eq!(result, "evaluation error", "{tag}");
            // TLC's exit for an error computing a successor, after Init and one Grow
            assert_eq!(out.status.code(), Some(75), "{tag}: {v}");
            assert_eq!(v["error"]["kind"], "next_evaluation", "{tag}: {v}");
            assert_eq!(v["error"]["action"], action, "{tag}: {v}");
            let steps: Vec<&str> = v["trace"]
                .as_array()
                .expect("a trace")
                .iter()
                .map(|s| s["action"].as_str().expect("an action"))
                .collect();
            assert_eq!(steps, ["Initial predicate", "Grow"], "{tag}: {v}");
        }
        // rustc backend agrees too
        let out = run(&[
            "check",
            &spec,
            &cfg_path,
            "--cpu",
            "--cpu-backend",
            "rustc",
            "--threads",
            "1",
            "--json",
        ]);
        let v = json(&out);
        if let Some(action) = action {
            assert_eq!(out.status.code(), Some(75), "{cfg} rustc: {v}");
            assert_eq!(v["error"]["kind"], "next_evaluation", "{cfg} rustc: {v}");
            assert_eq!(v["error"]["action"], action, "{cfg} rustc: {v}");
        } else {
            assert_tlc_verdict(&format!("{cfg} rustc"), &out, &v, &result, want);
        }
    }
    // a body that forks at a member would walk the members out of TLC's order, one arm's loop
    // before the other's, and a set only the arena lists cannot unroll: it is refused, where
    // TLC finds 49 distinct states of 80 generated
    let out = run_without_toolchain(&[
        "check",
        "tests/specs/InternActionFork.tla",
        "--cpu",
        "--cpu-backend",
        "jit",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("forks inside")),
        "{v}"
    );
}

/// Regression tests for soundness edge cases in interned `\E` loops and sparse-bitset unions:
/// an empty later bound does not hide a non-set earlier bound (`InternActionBadDom` and
/// `InternActionBadDomTup`), an earlier member's invariant violation is reported before a
/// later member's guard error (`InternActionEarlyInv`), a packed record EXCEPT with an
/// arena-held key succeeds for strings (`InternActionRecKeyGood`) and stops with TLC's exit
/// 75 for an untyped model value (`InternActionRecKey`), and neither an invariant union nor a
/// set difference dropping out-of-universe members falsely overflows against a wide bitset
/// variable's universe (`SparseBitsetTransientUnion`)
#[test]
fn interned_action_exists_and_sparse_union_edge_cases_match_tlc() {
    for backend in ["auto", "jit", "rustc"] {
        // Non-set first bound (arena int or tuple) before an empty bound -> exit 75
        for cfg in [
            "tests/specs/InternActionBadDom.cfg",
            "tests/specs/InternActionBadDomTup.cfg",
        ] {
            let out = run(&[
                "check",
                "tests/specs/InternActionBadDom.tla",
                cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--threads",
                "1",
                "--json",
            ]);
            let v = json(&out);
            if backend != "auto" {
                assert!(
                    v["notes"].to_string().contains("msgs: held as handles"),
                    "{cfg} {backend} must exercise arena path: {v}"
                );
            }
            assert_eq!(out.status.code(), Some(75), "{cfg} {backend}: {v}");
            assert_eq!(
                v["error"]["kind"], "next_evaluation",
                "{cfg} {backend}: {v}"
            );
        }

        // Earlier member violates Inv before later member raises index error (exit 12)
        let out = run(&[
            "check",
            "tests/specs/InternActionEarlyInv.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--threads",
            "1",
            "--json",
        ]);
        let v = json(&out);
        if backend != "auto" {
            assert!(
                v["notes"].to_string().contains("msgs: held as handles"),
                "EarlyInv {backend} must exercise arena path: {v}"
            );
        }
        assert_eq!(out.status.code(), Some(12), "EarlyInv {backend}: {v}");
        assert_eq!(v["result"], "violation", "EarlyInv {backend}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "EarlyInv {backend}: {v}");

        // Untyped model value arena key on packed record EXCEPT -> exit 75;
        // valid string arena key on packed record EXCEPT -> TLC counts (9, 9, 4)
        let out = run(&[
            "check",
            "tests/specs/InternActionRecKey.tla",
            "tests/specs/InternActionRecKey.cfg",
            "--cpu",
            "--cpu-backend",
            backend,
            "--threads",
            "1",
            "--json",
        ]);
        let v = json(&out);
        if backend != "auto" {
            assert!(
                v["notes"].to_string().contains("msgs: held as handles"),
                "RecKeyBad {backend} must exercise arena path: {v}"
            );
        }
        assert_eq!(out.status.code(), Some(75), "RecKeyBad {backend}: {v}");
        assert_eq!(
            v["error"]["kind"], "next_evaluation",
            "RecKeyBad {backend}: {v}"
        );

        let out = run(&[
            "check",
            "tests/specs/InternActionRecKey.tla",
            "tests/specs/InternActionRecKeyGood.cfg",
            "--cpu",
            "--cpu-backend",
            backend,
            "--threads",
            "1",
            "--json",
        ]);
        let v = json(&out);
        if backend != "auto" {
            assert!(
                v["notes"].to_string().contains("msgs: held as handles"),
                "RecKeyGood {backend} must exercise arena path: {v}"
            );
        }
        assert_eq!(out.status.code(), Some(0), "RecKeyGood {backend}: {v}");
        assert_eq!(counts(&v), (34, 34, 6), "RecKeyGood {backend}: {v}");

        // Transient wide-bitset \cup sparse singleton (in Inv and in `\`) succeeds
        let out = run(&[
            "check",
            "tests/specs/SparseBitsetTransientUnion.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--threads",
            "1",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "TransientUnion {backend}: {v}");
        assert_eq!(counts(&v), (1, 2, 1), "TransientUnion {backend}: {v}");
    }
}

/// Every interned regress model checks on the Cranelift JIT with no Rust toolchain, as
/// `--cpu-backend cranelift` and as the default backend's choice, on one worker and on four
/// that share the arena: each verdict and count is TLC's (specs/regress/manifest.json)
#[test]
fn interned_specs_check_on_cranelift_without_a_rust_toolchain() {
    let models = [
        "InternActionExists",
        "InternActionNest",
        "InternActionRecords",
        "InternChooseStrings",
        "InternDomainKinds",
        "InternFunDomain",
        "InternLazyDomain",
        "InternLazyKind",
        "InternLazyProduct",
        "InternLoopBool",
        "InternLoopEffects",
        "InternLoopOrder",
        "InternModelNat",
        "InternNewNames",
        "InternProdStop",
        "InternRecFieldOrder",
        "InternRecFieldOrderRev",
        "InternSetOfSets",
        "InternSetOfSetsTrace",
        "InternShapes",
        "InternSkippedMemo",
        "InternSkippedMemoNest",
        "InternSkippedNames",
        "InternSymSeqs",
        "InternSymSeqsTrace",
        "InternTemps",
        "InternTupleBind",
        "EmptyFunApply",
        "KeySubset",
        "KeyTyped",
        "RecAgeBound",
        "RecShapeWiden",
        "SetMapCard",
        "TupleToSeq",
        "InternLive",
        "InternLiveFail",
        "InternLiveConstraint",
        "InternLivePost",
        "InternLiveDeadlock",
        "InternLivePruned",
        "InternEnabledSome",
        "InternEnabledNone",
        "InternEnabledOr",
        "InternEnabledStay",
        "InternEnabledStrong",
        "InternEnabledWeak",
        "InternEnabledMerge",
        "InternEnabledMergeSF",
    ];
    for name in models {
        let (spec, cfg, result, want) = regress_verdict(name);
        for (backend, threads) in [("cranelift", "1"), ("auto", "4")] {
            let out = run_without_toolchain(&[
                "check",
                &spec,
                &cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--threads",
                threads,
                "--json",
            ]);
            let v = json(&out);
            let tag = format!("{name} {backend} {threads}");
            assert_eq!(v["cpu_backend"], "jit", "{tag}: {v}");
            assert_tlc_verdict(&tag, &out, &v, &result, want);
        }
    }
}

/// SYMMETRY over interned values on the Cranelift JIT: a trace decodes each handle from the
/// JIT's arena exactly as the rustc runner's does, and a checkpoint saves that arena, so a
/// search paused on either backend recovers on the JIT with no Rust toolchain and reads the
/// same handles
#[test]
fn interned_traces_and_checkpoints_match_on_cranelift_and_rustc() {
    let spec = "specs/regress/InternSymSeqs.tla";
    let trace_cfg = "specs/regress/InternSymSeqsTrace.cfg";
    let jit = |cfg: &str, extra: &[&str]| {
        let out = run_without_toolchain(
            &[
                &[
                    "check",
                    spec,
                    cfg,
                    "--cpu",
                    "--cpu-backend",
                    "cranelift",
                    "--json",
                ][..],
                extra,
            ]
            .concat(),
        );
        let v = json(&out);
        assert_eq!(v["cpu_backend"], "jit", "{v}");
        (out, v)
    };
    let rustc = run(&[
        "check",
        spec,
        trace_cfg,
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--json",
    ]);
    let rustc = json(&rustc);
    assert_eq!(rustc["cpu_backend"], "rustc", "{rustc}");
    let (out, v) = jit(trace_cfg, &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Short", "{v}");
    assert_eq!(v["trace"], rustc["trace"], "{v}");
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(4), "{v}");

    // --continue reports every violation, each with its shortest trace
    let (out, v) = jit(trace_cfg, &["--continue"]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(counts(&v), (115, 223, 8), "{v}");

    // a paused search saves the JIT's arena beside the frontier; one the rustc runner paused
    // saves its own, which the JIT installs before it first interns a value
    for (name, cfg, pauser, pause) in [
        (
            "cranelift-ckpt-sym",
            "specs/regress/InternSymSeqs.cfg",
            "cranelift",
            "2",
        ),
        ("cranelift-ckpt-trace", trace_cfg, "cranelift", "1"),
        ("cranelift-ckpt-from-rustc", trace_cfg, "rustc", "1"),
    ] {
        let dir = fresh_dir(name);
        let d = dir.to_str().expect("utf-8");
        let mut cmd = warpspec(&[
            "check",
            spec,
            cfg,
            "--cpu",
            "--cpu-backend",
            pauser,
            "--json",
            "--checkpoint",
            d,
            "--checkpoint-interval",
            "0",
        ]);
        if pauser == "cranelift" {
            cmd.env("CARGO", "/nonexistent")
                .env("RUSTC", "/nonexistent");
        }
        let paused = cmd
            .env("TLAGPU_PAUSE_AT_DEPTH", pause)
            .output()
            .expect("run warpspec");
        let pv = json(&paused);
        assert_eq!(paused.status.code(), Some(3), "{name}: {pv}");
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest JSON");
        let data = dir.join(manifest["data"].as_str().expect("data dir"));
        let arena = std::fs::metadata(data.join("arena.bin")).expect("arena.bin");
        assert_eq!(
            manifest["intern"]["bytes"].as_u64(),
            Some(arena.len()),
            "{name}"
        );

        let (done, v) = jit(cfg, &["--recover", d]);
        if cfg == trace_cfg {
            assert_eq!(done.status.code(), Some(12), "{name}: {v}");
            assert_eq!(v["trace"], rustc["trace"], "{name}: {v}");
        } else {
            assert_eq!(done.status.code(), Some(0), "{name}: {v}");
            assert_eq!(v["checkpoint"]["recovered_depth"], 2, "{name}: {v}");
            assert_eq!(counts(&v), (115, 223, 8), "{name}: {v}");
        }
    }
}

/// The liveness pass and the simulator over a variable held as interned handles, on the
/// Cranelift JIT with no Rust toolchain: the temporal atoms read the search's arena, and the
/// verdicts, the lasso and the POSTCONDITION's failure under simulation are TLC's
#[test]
fn interned_liveness_and_simulation_run_on_cranelift() {
    let spec = "specs/regress/InternLive.tla";
    let check = |cfg: &str, extra: &[&str]| {
        let cfg = format!("specs/regress/{cfg}.cfg");
        let out = run_without_toolchain(
            &[
                &[
                    "check",
                    spec,
                    &cfg[..],
                    "--cpu",
                    "--cpu-backend",
                    "cranelift",
                    "--json",
                ][..],
                extra,
            ]
            .concat(),
        );
        let v = json(&out);
        assert_eq!(v["cpu_backend"], "jit", "{cfg}: {v}");
        (out, v)
    };
    // TLC: NeverFull fails on the lasso Init, Grow, Grow, Grow, back to Init by Drain
    let lasso = |v: &Value| -> Vec<String> {
        let cycle = v["lasso_trace"]["cycle"].as_array().expect("a lasso cycle");
        cycle
            .iter()
            .map(|s| s["tla"]["q"].as_str().expect("q").to_string())
            .chain([v["lasso_trace"]["back_to"]["action"].to_string()])
            .collect()
    };
    let want = [
        "<<>>",
        "<<<<>>>>",
        "<<<<>>, <<1>>>>",
        "<<<<>>, <<1>>, <<1, 2>>>>",
        "\"Drain\"",
    ];
    let (out, v) = check("InternLiveFail", &[]);
    assert_eq!(out.status.code(), Some(13), "{v}");
    assert_eq!(lasso(&v), want, "{v}");

    for cfg in ["InternLive", "InternLiveFail"] {
        let (out, v) = check(cfg, &["--simulate", "--seed", "1", "--depth", "20"]);
        if cfg == "InternLive" {
            assert_eq!(out.status.code(), Some(0), "{v}");
        } else {
            assert_eq!(out.status.code(), Some(13), "{v}");
            assert_eq!(v["violation"]["property"], "NeverFull", "{v}");
            assert_eq!(lasso(&v), want, "{v}");
        }
    }

    // TLC's simulator counts no distinct states, so the POSTCONDITION that reads them fails
    let (out, v) = check(
        "InternLivePost",
        &["--simulate", "--seed", "1", "--depth", "20"],
    );
    assert_eq!(out.status.code(), Some(10), "{v}");

    // the CONSTRAINT prunes the state that fails the invariant, whose trace the decoders
    // print by computing its interned values in the search's arena, as TLC prints it
    let (out, v) = check("InternLivePruned", &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    let qs: Vec<&str> = v["trace"]
        .as_array()
        .expect("a trace")
        .iter()
        .map(|s| s["tla"]["q"].as_str().expect("q"))
        .collect();
    assert_eq!(qs, want[..4], "{v}");
    // the rustc runner's generated decoders reach the same arena and print the same trace
    let rustc = run(&[
        "check",
        spec,
        "specs/regress/InternLivePruned.cfg",
        "--cpu",
        "--cpu-backend",
        "rustc",
        "--json",
    ]);
    assert_eq!(rustc.status.code(), Some(12), "{}", stdout(&rustc));
    assert_eq!(json(&rustc)["trace"], v["trace"], "{v}");

    // the deadlock TLC reports, which --no-deadlock waives
    let (out, v) = check("InternLiveDeadlock", &["--no-deadlock"]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (4, 4, 4), "{v}");
}

/// The corpus models whose variables are interned check on the Cranelift JIT with no Rust
/// toolchain, to TLC's verdicts: a successor family over a set of sets (SlidingPuzzles) and
/// packed sets built into arena values (SDP_Verification)
#[test]
fn interned_corpus_models_check_on_cranelift() {
    let sdp = "corpus/examples/specifications/SDP_Verification";
    for (spec, cfg, extra, code, want) in [
        (
            "corpus/examples/specifications/SlidingPuzzles/SlidingPuzzles.tla".to_string(),
            "corpus/examples/specifications/SlidingPuzzles/SlidingPuzzles.cfg".to_string(),
            &[][..],
            12,
            "KlotskiGoal",
        ),
        (
            format!("{sdp}/SDP_Attack_Spec/MC.tla"),
            format!("{sdp}/SDP_Attack_Spec/MC.cfg"),
            &[][..],
            12,
            "DataAccessSafeLaw",
        ),
        (
            format!("{sdp}/SDP_Attack_New_Solution_Spec/MC.tla"),
            format!("{sdp}/SDP_Attack_New_Solution_Spec/MC.cfg"),
            &["--int-bits", "16"][..],
            0,
            "",
        ),
    ] {
        let out = run_without_toolchain(
            &[
                &[
                    "check",
                    &spec[..],
                    &cfg[..],
                    "--cpu",
                    "--cpu-backend",
                    "cranelift",
                    "--json",
                ][..],
                extra,
            ]
            .concat(),
        );
        let v = json(&out);
        assert_eq!(v["cpu_backend"], "jit", "{spec}: {v}");
        assert_eq!(out.status.code(), Some(code), "{spec}: {v}");
        if code == 0 {
            assert_eq!(counts(&v), (2881, 6826, 21), "{spec}: {v}");
        } else {
            assert_eq!(v["violation"]["property"], want, "{spec}: {v}");
            // TLC's counterexamples: 117 states to the solved puzzle, 11 to the data access
            let n = if want == "KlotskiGoal" { 117 } else { 11 };
            assert_eq!(v["trace"].as_array().map(Vec::len), Some(n), "{spec}: {v}");
        }
    }
}

/// --coverage and --dump-dot over interned states print the same on the Cranelift JIT as on
/// the rustc runner
#[test]
fn interned_coverage_and_state_graph_match_on_cranelift_and_rustc() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut seen = Vec::new();
    for backend in ["cranelift", "rustc"] {
        let dot = dir.path().join(format!("{backend}.dot"));
        let args = [
            "check",
            "specs/regress/InternShapes.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--coverage",
            "--dump-dot",
            dot.to_str().expect("utf-8"),
        ];
        let out = if backend == "cranelift" {
            run_without_toolchain(&args)
        } else {
            run(&args)
        };
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
        let text = stdout(&out);
        let coverage: Vec<String> = text
            .lines()
            .filter(|l| l.starts_with("  <"))
            .map(str::to_string)
            .collect();
        seen.push((
            coverage,
            std::fs::read_to_string(&dot).expect("the dot file"),
        ));
    }
    assert_eq!(
        seen[0].0,
        [
            "  <Init line 8, col 1 to line 8, col 4 of module InternShapes>: 1:1",
            "  <Grow line 11, col 1 to line 11, col 4 of module InternShapes>: 66:66",
            "  <Prune line 15, col 1 to line 15, col 5 of module InternShapes>: 40:85",
        ],
        "{seen:?}"
    );
    assert_eq!(seen[0], seen[1]);
}

/// An interned model stays off the GPU: --gpu refuses it naming the variable, where the spec
/// declares it and how to bound it, and the default backend checks it on the CPU
#[cfg(not(all(target_os = "macos", feature = "metal")))]
#[test]
fn interned_values_keep_a_model_on_the_cpu() {
    let cache = fresh_dir("interned-gpu-cache");
    let spec = ["specs/regress/InternSymSeqs.tla"];
    let out = nvrtc_check_of(&spec, &cache, &["--json"])
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "generation", "{v}");
    let message = v["error"]["message"].as_str().expect("message");
    assert!(
        message.starts_with("--gpu: variable `q` holds handles into the interned-value arena")
            && message.ends_with("(InternSymSeqs.tla:7:10)"),
        "{v}"
    );
    let hint = v["error"]["hint"].as_str().expect("hint");
    assert!(
        hint.starts_with("bound `q`'s shape") && hint.ends_with(", or rerun with --cpu"),
        "{v}"
    );
    let b = &v["gpu_ineligible"]["blockers"][0];
    assert_eq!(v["gpu_ineligible"]["outcome"], "refused", "{v}");
    assert_eq!(b["kind"], "interned_handle", "{v}");
    assert_eq!(
        (&b["subject"]["kind"], &b["subject"]["name"]),
        (&"variable".into(), &"q".into())
    );
    assert_eq!(
        (&b["location"]["line"], &b["location"]["column"]),
        (&7.into(), &10.into())
    );

    // WARPSPEC_ARCH skips the probe and no device is visible, so the check can only pass if
    // the blocker sends it to the CPU before anything runs on a GPU
    let default_check = |extra: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
        cmd.args(["check", spec[0], "--json", "--cache-dir"])
            .arg(&cache)
            .args(extra)
            .env("WARPSPEC_ARCH", "sm_120")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env_remove("WARPSPEC_CUDA_BACKEND")
            .env_remove("WARPSPEC_NO_GPU")
            .stdin(std::process::Stdio::null())
            .current_dir(repo());
        let out = cmd.output().expect("run warpspec");
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(counts(&v), (115, 223, 8), "{v}");
        v
    };
    // a model this small finishes on the tier-0 interpreter before any GPU is considered
    let v = default_check(&[]);
    assert_eq!(v["cpu_backend"], "interp", "{v}");
    // the compiled model is where the blocker decides between the GPU and the CPU
    let v = default_check(&["--cpu-backend", "jit"]);
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(v["gpu_ineligible"]["outcome"], "cpu_fallback", "{v}");
    assert_eq!(
        v["gpu_ineligible"]["blockers"][0]["kind"], "interned_handle",
        "{v}"
    );

    // the generator alone reports the same blocker for Metal, and writes no MSL
    let dir = tempfile::tempdir().expect("temp dir");
    let (gpu, msl) = (dir.path().join("gpu.json"), dir.path().join("model.metal"));
    let gen_out = gen_cmd()
        .arg(repo().join(spec[0]))
        .arg(repo().join("specs/regress/InternSymSeqs.cfg"))
        .arg(dir.path().join("model.rs"))
        .arg("--gpu-eligibility")
        .arg(&gpu)
        .arg("--emit-msl")
        .arg(&msl)
        .output()
        .expect("run tla-gpu-gen");
    assert!(gen_out.status.success(), "{gen_out:?}");
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON");
    assert_eq!(v["blockers"][0]["kind"], "interned_handle", "{v}");
    assert_eq!(v["blockers"][0]["subject"]["name"], "q", "{v}");
    assert!(!msl.exists(), "no MSL for a model Metal cannot hold");

    // while the CPU lowering, which the Cranelift JIT runs, holds the arena's calls
    let (cpu, lir) = (dir.path().join("cpu.json"), dir.path().join("model.lir"));
    let gen_out = gen_cmd()
        .arg(repo().join(spec[0]))
        .arg(repo().join("specs/regress/InternSym.cfg"))
        .arg(dir.path().join("model.rs"))
        .arg("--gpu-eligibility")
        .arg(&cpu)
        .arg("--emit-lir")
        .arg(&lir)
        .output()
        .expect("run tla-gpu-gen");
    assert!(gen_out.status.success(), "{gen_out:?}");
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(&cpu).expect("cpu.json")).expect("JSON");
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");
    assert!(lir.exists(), "the CPU lowering's IR");

    // a set of sets that SYMMETRY permutes packs as a sparse set, which the GPU holds
    let gen_out = gen_cmd()
        .arg(repo().join("specs/regress/InternSym.tla"))
        .arg(repo().join("specs/regress/InternSym.cfg"))
        .arg(dir.path().join("sym.rs"))
        .arg("--gpu-eligibility")
        .arg(&gpu)
        .output()
        .expect("run tla-gpu-gen");
    assert!(gen_out.status.success(), "{gen_out:?}");
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON");
    assert_eq!(v["blockers"], serde_json::json!([]), "{v}");

    // a model that computes in the arena with no interned variable names the invariant
    let gen_out = gen_cmd()
        .arg(repo().join("specs/regress/InternTemps.tla"))
        .arg(repo().join("specs/regress/InternTemps.cfg"))
        .arg(dir.path().join("temps.rs"))
        .arg("--gpu-eligibility")
        .arg(&gpu)
        .output()
        .expect("run tla-gpu-gen");
    assert!(gen_out.status.success(), "{gen_out:?}");
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON");
    let b = &v["blockers"][0];
    assert_eq!(b["kind"], "interned_handle", "{v}");
    assert_eq!(
        (&b["subject"]["kind"], &b["subject"]["name"]),
        (&"operator".into(), &"TypeOK".into()),
        "{v}"
    );
    assert_eq!(b["location"]["line"], 15, "{v}");
}

/// Starts `cmd` with SIGINT, SIGQUIT, SIGHUP and SIGTERM at their defaults and with no core
/// dump: a shell without job control, such as a background task's, starts commands with some
/// of them ignored, which warpspec keeps, so a signal a test sends would never arrive, and
/// SIGQUIT's default dumps core, which the test has no use for
#[cfg(unix)]
fn default_signals(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: signal and setrlimit are plain system calls, safe between fork and exec
    unsafe {
        cmd.pre_exec(|| {
            for sig in [libc::SIGINT, libc::SIGQUIT, libc::SIGHUP, libc::SIGTERM] {
                libc::signal(sig, libc::SIG_DFL);
            }
            let none = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            libc::setrlimit(libc::RLIMIT_CORE, &none);
            Ok(())
        });
    }
}

#[cfg(unix)]
#[test]
fn a_signal_to_warpspec_pauses_the_check() {
    // SIGTERM as a supervisor sends it, and SIGINT as `kill -INT` sends it, to warpspec's pid
    // alone; the runner sits in its own process group, so it hears of either only from warpspec
    for sig in ["TERM", "INT"] {
        let dir = fresh_dir(&format!("checkpoint-cli-sig{sig}"));
        let mut cmd = warpspec(&[
            "check",
            "specs/ewd998/EWD998.tla",
            "specs/ewd998/EWD998_N3_safety.cfg",
            "--threads",
            "1",
            "--json",
            "--checkpoint",
            dir.to_str().expect("utf-8"),
            "--checkpoint-interval",
            "0",
        ]);
        default_signals(&mut cmd);
        let child = cmd
            .env_remove("TLAGPU_PAUSE_AT_DEPTH")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("run warpspec");
        let start = Instant::now();
        while !dir.join("manifest.json").exists() {
            assert!(start.elapsed().as_secs() < 600, "no checkpoint appeared");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let sent = Command::new("kill")
            .args([format!("-{sig}"), child.id().to_string()])
            .status()
            .expect("run kill");
        assert!(sent.success());
        let out = child.wait_with_output().expect("wait for warpspec");
        let v = json(&out);
        assert_eq!(out.status.code(), Some(3), "SIG{sig}: {v}");
        assert_eq!(v["result"], "paused", "SIG{sig}: {v}");
        assert!(
            v["stats"]["depth"].as_u64().is_some_and(|d| d < 59),
            "SIG{sig}: {v}"
        );
    }
}

/// A `--simulate` run's counts, without the timings that differ from run to run
fn simulation_counts(v: &Value) -> Value {
    let mut s = v["simulation"].clone();
    let o = s.as_object_mut().expect("a simulation object");
    o.remove("seconds");
    o.remove("states_per_s");
    s
}

#[test]
fn simulate_finds_the_same_violation_on_any_thread_count() {
    let sim = |threads: &str| {
        let out = run(&[
            "check",
            "tests/specs/Jugs.tla",
            "--simulate",
            "--seed",
            "3",
            "--threads",
            threads,
            "--cpu",
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
        json(&out)
    };
    let one = sim("1");
    let four = sim("4");
    assert_eq!(one["result"], "violation");
    assert_eq!(one["mode"], "simulate");
    assert_eq!(one["violation"]["property"], "NotSolved");
    assert_eq!(one["backend"], "cpu");
    assert!(one["stats"].is_null(), "{one}");
    let s = &one["simulation"];
    assert_eq!(
        (&s["seed"], &s["traces"], &s["depth"]),
        (
            &serde_json::json!(3),
            &serde_json::json!(10_000),
            &serde_json::json!(100)
        )
    );
    let failing = s["failing_trace"].as_u64().expect("the failing behavior");
    assert_eq!(s["traces_completed"].as_u64(), Some(failing), "{s}");
    assert!(s["states_generated"].as_u64().expect("states") > 0, "{s}");
    let steps = one["trace"].as_array().expect("the behavior's states");
    assert!(steps.len() as u64 <= 101, "{one}");
    assert_eq!(steps[0]["action"], "Initial predicate");
    assert_eq!(
        steps.last().expect("a last state")["vars"]["big"],
        4,
        "{one}"
    );
    // the seed alone fixes the behaviors, the failure and the counts
    assert_eq!(one["trace"], four["trace"]);
    assert_eq!(simulation_counts(&one), simulation_counts(&four));

    let human = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--simulate",
        "--seed",
        "3",
        "--cpu",
    ]);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(12), "{text}");
    assert!(
        text.contains("simulating Jugs.tla with Jugs.cfg on the CPU"),
        "{text}"
    );
    assert!(
        text.contains("Error: Invariant NotSolved is violated."),
        "{text}"
    );
    assert!(
        text.contains(&format!("State {}: <", steps.len())),
        "{text}"
    );
    assert!(
        text.contains("rerun with --seed 3 to reproduce it"),
        "{text}"
    );

    let quiet = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--simulate",
        "--seed",
        "3",
        "--cpu",
        "--no-trace",
        "--json",
    ]);
    assert_eq!(quiet.status.code(), Some(12));
    let v = json(&quiet);
    assert!(v["trace"].is_null(), "{v}");
    assert_eq!(simulation_counts(&v), simulation_counts(&one));
}

#[test]
fn simulate_deadlock_exits_11_with_its_path() {
    let out = run(&[
        "check",
        "tests/specs/Countdown.tla",
        "--simulate",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(11), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "deadlock");
    let xs: Vec<Option<u64>> = v["trace"]
        .as_array()
        .expect("the behavior's states")
        .iter()
        .map(|s| s["vars"]["x"].as_u64())
        .collect();
    assert_eq!(xs, [Some(3), Some(2), Some(1), Some(0)]);
    // a random seed is reported, to repeat the run
    assert!(
        v["simulation"]["seed"]
            .as_u64()
            .is_some_and(|s| s < 1 << 53),
        "{v}"
    );
    assert_eq!(v["simulation"]["failing_trace"], 0);
}

/// TLC's simulator checks every successor, a pruned one too, before it calls a state whose
/// successors the CONSTRAINT all prunes deadlocked: a pruned successor that fails an invariant
/// is the failure, and only when none fails is the state a deadlock. The search, as TLC's, calls
/// no such state deadlocked
#[test]
fn simulate_checks_pruned_successors_before_a_deadlock() {
    let xs = |v: &Value| -> Vec<Option<u64>> {
        v["trace"]
            .as_array()
            .expect("the behavior's states")
            .iter()
            .map(|s| s["vars"]["x"].as_u64())
            .collect()
    };
    let sim = |cfg: &str| {
        run(&[
            "check",
            "tests/specs/SimAllPruned.tla",
            cfg,
            "--simulate",
            "--seed",
            "1",
            "--cpu",
            "--json",
        ])
    };
    let out = sim("tests/specs/SimAllPruned.cfg");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    assert_eq!(xs(&v), [Some(0), Some(1)], "{v}");
    assert_eq!(v["trace"][1]["pruned"], true, "{v}");

    let out = sim("tests/specs/SimAllPrunedDead.cfg");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(11), "{v}");
    assert_eq!(v["result"], "deadlock", "{v}");
    assert_eq!(xs(&v), [Some(0)], "{v}");

    let out = run(&[
        "check",
        "tests/specs/SimAllPruned.tla",
        "tests/specs/SimAllPrunedDead.cfg",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
}

/// A pruned successor whose sequence its capacity cut short stops the check as an encoding
/// overflow, with the trace to the state it was built from and the action that built it.
/// Widening gives the sequence room for the 13th element past Cap's cap (`--seq-cap-room`),
/// whatever its elements' width, and TLC passes with 1 distinct state of 2 generated
#[test]
fn a_pruned_successor_cut_short_names_its_action() {
    let check = |spec: &str, mode: &[&str], widen: bool| {
        let path = format!("tests/specs/{spec}.tla");
        let mut args = vec!["check", path.as_str(), "--cpu", "--json"];
        args.extend(mode);
        if !widen {
            args.push("--no-auto-widen");
        }
        let out = run(&args);
        (out.status.code(), json(&out))
    };
    for mode in [&[][..], &["--compact", "1024"], &["--dfid", "4"]] {
        for spec in ["PrunedTruncated", "PrunedTruncatedWide"] {
            let what = format!("{spec} {mode:?}");
            let (code, v) = check(spec, mode, false);
            assert_eq!(code, Some(1), "{what} unwidened: {v}");
            assert_eq!(v["error"]["kind"], "encoding_overflow", "{what}: {v}");
            assert_eq!(v["error"]["action"], "Grow", "{what}: {v}");
            assert_eq!(v["error"]["cause"]["kind"], "cut", "{what}: {v}");
            let trace = v["trace"].as_array().expect("a trace");
            assert_eq!(trace.len(), 1, "{what}: {v}");
            assert_eq!(trace[0]["action"], "Initial predicate", "{what}: {v}");

            let (code, v) = check(spec, mode, true);
            assert_eq!(code, Some(0), "{what}: {v}");
            assert_eq!(
                (&v["stats"]["distinct"], &v["stats"]["generated"]),
                (&1.into(), &2.into()),
                "{what}: {v}"
            );
            // one step, which moves only the cap's room
            let steps = v["auto_widen"]["steps"].as_array().expect("steps");
            assert_eq!(steps.len(), 1, "{what}: {v}");
            assert_eq!(steps[0]["cause"]["kind"], "cut", "{what}: {v}");
            assert_eq!(
                steps[0]["to"],
                serde_json::json!({"int_bits": 5, "seq_words": null, "seq_cap_room": true}),
                "{what}: {v}"
            );
        }
    }
}

// TLC prunes by CONSTRAINT before it evaluates ACTION_CONSTRAINT or packs
// the successor, so neither may stop a run on a state the constraint prunes
#[test]
fn a_state_constraint_prunes_before_later_successor_checks() {
    for (spec, last) in [("ConstraintOrder", 1), ("ConstraintOutOfRange", 9999)] {
        for mode in [&[][..], &["--compact", "1024"], &["--dfid", "4"]] {
            let out = run(&[
                &[
                    "check",
                    &format!("tests/specs/{spec}.tla"),
                    "--cpu",
                    "--json",
                ][..],
                mode,
            ]
            .concat());
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{spec} {mode:?}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{spec} {mode:?}: {v}");
            let xs: Vec<_> = v["trace"]
                .as_array()
                .expect("a trace")
                .iter()
                .map(|s| s["vars"]["x"].as_u64())
                .collect();
            assert_eq!(xs, [Some(0), Some(last)], "{spec} {mode:?}: {v}");
            assert_eq!(v["trace"][1]["pruned"], true, "{spec} {mode:?}: {v}");
        }
    }
    // a conjunct that prunes the successor keeps TLC from evaluating the failing one after it
    let out = run(&[
        "check",
        "tests/specs/ConstraintGuardOrder.tla",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["stats"]["distinct"], 1, "{v}");
    assert_eq!(v["stats"]["generated"], 2, "{v}");
}

// TLC reports TypeOK on GuardCutDirect and GuardCutMemo (exit 12) and passes
// GuardCutUnread; the default layout cannot read the cut-short value, so it must stop on
// the cut rather than let a guard over that value pass the spec, and widening its integer
// elements then gives it room for TLC's verdict
#[test]
fn a_guard_reading_a_cut_short_value_stops_on_the_cut() {
    let check = |cfg: &str, widen: bool| {
        let cfg = format!("tests/specs/GuardCut{cfg}.cfg");
        let mut args = vec![
            "check",
            "tests/specs/GuardCut.tla",
            cfg.as_str(),
            "--cpu",
            "--json",
        ];
        if !widen {
            args.push("--no-auto-widen");
        }
        let out = run(&args);
        let v = json(&out);
        (out.status.code(), v)
    };
    for next in ["Direct", "Memo"] {
        let (code, v) = check(next, false);
        assert_eq!(code, Some(1), "{next}: {v}");
        assert_eq!(v["error"]["kind"], "encoding_overflow", "{next}: {v}");
        assert_eq!(v["error"]["action"], next, "{next}: {v}");
        assert_eq!(v["error"]["cause"]["kind"], "cut", "{next}: {v}");
        assert_eq!(v["trace"].as_array().map(Vec::len), Some(1), "{next}: {v}");
        let (code, v) = check(next, true);
        assert_eq!(code, Some(12), "{next}: {v}");
        assert_eq!(v["violation"]["property"], "TypeOK", "{next}: {v}");
        let trace = v["trace"].as_array().expect("a trace");
        assert_eq!(trace.len(), 2, "{next}: {v}");
        assert_eq!(trace[1]["action"], next, "{next}: {v}");
    }
    for widen in [false, true] {
        let (code, v) = check("Unread", widen);
        assert_eq!(code, Some(0), "{v}");
        assert_eq!(v["result"], "ok", "{v}");
    }
}

/// An Append past its operand's CONSTRAINT cap prunes only a successor that stores it back
/// under that cap: stored into a variable that holds more, it is kept, as TLC keeps it
#[test]
fn an_append_stored_past_its_operands_cap_keeps_the_successor() {
    for backend in ["jit", "rustc"] {
        let out = run(&[
            "check",
            "tests/specs/PrunedAppendWide.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        // TLC: deadlock after Grow, with t = s \o <<6>>
        assert_eq!(out.status.code(), Some(11), "{backend}: {v}");
        let trace = v["trace"].as_array().expect("a trace");
        assert_eq!(trace.len(), 2, "{backend}: {v}");
        assert_eq!(trace[1]["action"], "Grow", "{backend}: {v}");
        let t = trace[1]["vars"]["t"].as_array().expect("t");
        assert_eq!(t.len(), 26, "{backend}: {v}");
        assert_eq!(t[25], 6, "{backend}: {v}");
    }
}

// TLC reports Inv on the 13-element successor under every cfg (exit 12); the default layout
// has no room for it, so it must stop on the cut rather than let a folded guard or IF drop
// the successor (Fold, FoldLet, FoldParam, FoldIf) or a CONSTRAINT prune it and its checks
// read the cut-short value (Prune, and Reuse, whose ACTION_CONSTRAINT stages the same
// Append). Widening then gives it room: the Fold cfgs' cap-sized sequence once its integer
// elements round its words up, the others' once `--seq-words` does
#[test]
fn an_append_cut_short_stops_before_a_fold_or_a_prune_hides_it() {
    for (next, cause) in [
        ("Fold", "cut"),
        ("Prune", "seq_len"),
        ("FoldLet", "cut"),
        ("FoldParam", "cut"),
        ("FoldIf", "cut"),
        ("Reuse", "seq_len"),
    ] {
        let check = |widen: bool| {
            let cfg = format!("tests/specs/AppendCut{next}.cfg");
            let mut args = vec![
                "check",
                "tests/specs/AppendCut.tla",
                cfg.as_str(),
                "--cpu",
                "--json",
            ];
            if !widen {
                args.push("--no-auto-widen");
            }
            let out = run(&args);
            (out.status.code(), json(&out))
        };
        let (code, v) = check(false);
        assert_eq!(code, Some(1), "{next}: {v}");
        assert_eq!(v["error"]["kind"], "encoding_overflow", "{next}: {v}");
        assert_eq!(v["error"]["action"], next, "{next}: {v}");
        assert_eq!(v["error"]["cause"]["kind"], cause, "{next}: {v}");
        let (code, v) = check(true);
        assert_eq!(code, Some(12), "{next}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{next}: {v}");
    }
}

// TLC evaluates CONSTRAINTs, then ACTION_CONSTRAINTs, then the invariants of a pruned state,
// each in the cfg's order and stopping at the first that is false; an error a later one
// would raise must not stop the run (TLC passes the first two, with 1 distinct state out of
// 3 and 2 generated, and reports First on the third)
#[test]
fn constraints_and_invariants_stop_in_tlc_order() {
    let check = |spec: &str, cfg: &str| {
        let out = run(&[
            "check",
            &format!("tests/specs/{spec}.tla"),
            &format!("tests/specs/{cfg}.cfg"),
            "--cpu",
            "--json",
        ]);
        (out.status.code(), json(&out))
    };
    let (code, v) = check("ConstraintsInOrder", "ConstraintsInOrder");
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(
        (&v["stats"]["distinct"], &v["stats"]["generated"]),
        (&1.into(), &3.into()),
        "{v}"
    );
    for next in ["Jump", "Step"] {
        let (code, v) = check(
            "ActionConstraintsInOrder",
            &format!("ActionConstraintsInOrder{next}"),
        );
        assert_eq!(code, Some(0), "{next}: {v}");
        assert_eq!(
            (&v["stats"]["distinct"], &v["stats"]["generated"]),
            (&1.into(), &2.into()),
            "{next}: {v}"
        );
    }
    let (code, v) = check("InvariantsInOrder", "InvariantsInOrder");
    assert_eq!(code, Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "First", "{v}");
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(2), "{v}");
}

// a constant TRUE CONSTRAINT prunes nothing, so it must not block ENABLED
#[test]
fn a_vacuous_constraint_keeps_enabled_checkable() {
    let out = run(&["check", "tests/specs/VacuousKeep.tla", "--cpu", "--json"]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(v["stats"]["distinct"], 1, "{v}");
}

#[test]
fn simulate_safe_spec_walks_every_trace() {
    let args = [
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        "--simulate",
        "--skip-liveness",
        "--num-traces",
        "500",
        "--depth",
        "20",
        "--seed",
        "11",
        "--cpu",
    ];
    let out = run(&[&args[..], &["--json"]].concat());
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok");
    let s = &v["simulation"];
    assert_eq!(s["traces_completed"], 500, "{v}");
    assert!(s["failing_trace"].is_null());
    assert!(
        s["states_generated"].as_u64().expect("states") >= 500,
        "{v}"
    );
    assert!(s["max_depth_reached"].as_u64().expect("depth") <= 20, "{v}");
    assert!(v["trace"].is_null() && v["violation"].is_null());

    let human = run(&args);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(0), "{text}");
    assert!(
        text.contains(
            "Simulation completed. No error has been found in 500 behaviors of up to 20 steps."
        ),
        "{text}"
    );
    assert!(text.contains("rerun with --seed 11"), "{text}");
}

/// `--simulate` checks each behavior it walks against the cfg's PROPERTIES as TLC's simulator
/// does, finding TLC's own counterexample from the same seed here: an action property on every
/// step, and a temporal one over the behavior with each of its states stuttering
#[test]
fn simulate_checks_each_behaviors_properties() {
    let sim = |cfg: &str, extra: &[&str]| {
        let cfg = format!("tests/specs/tlc/{cfg}.cfg");
        let args = [
            &[
                "check",
                "tests/specs/tlc/Counter.tla",
                &cfg,
                "--simulate",
                "--traces",
                "5",
                "--depth",
                "5",
                "--seed",
                "1",
                "--cpu",
            ][..],
            extra,
        ]
        .concat();
        run(&args)
    };
    let xs = |v: &Value| -> Vec<Value> {
        v.as_array()
            .expect("steps")
            .iter()
            .map(|s| s["vars"]["x"].clone())
            .collect()
    };

    // TLC 2026.12.01 with -simulate num=5 -depth 5 -seed 1 prints this trace too
    let out = sim("CounterActionProperty", &["--json"]);
    assert_eq!(out.status.code(), Some(13), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "violation", "{v}");
    assert_eq!(v["violation"]["kind"], "action", "{v}");
    assert_eq!(v["violation"]["property"], "Increases", "{v}");
    assert_eq!(xs(&v["trace"]), [0, 1, 2, 0], "{v}");
    let text = stdout(&sim("CounterActionProperty", &[]));
    assert!(
        text.contains(
            "Error: Action property Increases is violated.\nError: The behavior up to this point is:\nState 1: <Initial predicate>\nx = 0\n"
        ),
        "{text}"
    );

    // the failing behavior walks alone under --replay, to the same trace
    let failing = v["simulation"]["failing_trace"].as_u64().expect("failing");
    let replay = sim(
        "CounterActionProperty",
        &["--replay", &failing.to_string(), "--json"],
    );
    assert_eq!(replay.status.code(), Some(13), "{}", stdout(&replay));
    assert_eq!(json(&replay)["trace"], v["trace"]);

    // TLC's lasso: the initial state stuttering forever never reaches 5
    let out = sim("CounterLiveness", &["--json"]);
    assert_eq!(out.status.code(), Some(13), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["violation"]["kind"], "temporal", "{v}");
    assert_eq!(v["violation"]["property"], "ReachesFive", "{v}");
    let lasso = &v["lasso_trace"];
    assert_eq!(xs(&lasso["cycle"]), [0], "{v}");
    assert_eq!(lasso["back_to"]["action"], "Stuttering", "{v}");
    let text = stdout(&sim("CounterLiveness", &[]));
    assert!(
        text.contains("Error: Temporal property ReachesFive was violated."),
        "{text}"
    );
    assert!(text.contains("State 2: Stuttering"), "{text}");

    // every successor fails the action property and the CONSTRAINT prunes it: TLC checks the
    // property before it calls the state deadlocked
    let out = run(&[
        "check",
        "tests/specs/tlc/DeadPruned.tla",
        "--simulate",
        "--traces",
        "3",
        "--depth",
        "5",
        "--seed",
        "1",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(13), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["violation"]["kind"], "action", "{v}");
    assert_eq!(v["violation"]["property"], "Still", "{v}");
    assert_eq!(xs(&v["trace"]), [0, 1], "{v}");

    // --skip-liveness leaves the PROPERTIES unchecked, as before
    let skipped = sim("CounterLiveness", &["--skip-liveness", "--json"]);
    assert_eq!(skipped.status.code(), Some(0), "{}", stdout(&skipped));
}

/// TLC's simulator skips initial-state PROPERTY predicates (it exits 0 on this cfg), where its
/// breadth-first search checks them; warpspec's simulation matches TLC and exits 0
#[test]
fn simulate_skips_initial_state_properties() {
    let args = [
        "check",
        "tests/specs/tlc/Counter.tla",
        "tests/specs/tlc/CounterInitProperty.cfg",
        "--simulate",
        "--traces",
        "5",
        "--depth",
        "5",
        "--seed",
        "1",
        "--cpu",
    ];
    let out = run(&[&args[..], &["--json"]].concat());
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(v["simulation"]["traces_completed"], 5, "{v}");
}

/// Fair behaviors satisfy every PROPERTY of the cfg, temporal and action alike
#[test]
fn simulate_passes_a_fair_spec_s_properties() {
    let out = run(&[
        "check",
        "tests/specs/tlc/LiveCounter.tla",
        "--simulate",
        "--traces",
        "50",
        "--depth",
        "20",
        "--seed",
        "7",
        "--cpu",
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(v["simulation"]["traces_completed"], 50, "{v}");
}

#[test]
fn simulate_refuses_search_only_flags() {
    let bfs_flag = run(&[
        "check",
        "tests/specs/Jugs.tla",
        "--simulate",
        "--compact",
        "64",
        "--json",
    ]);
    assert_eq!(bfs_flag.status.code(), Some(1));
    let v = json(&bfs_flag);
    assert_eq!(v["error"]["kind"], "usage");
    assert_eq!(v["mode"], "simulate");

    // after `--`, `--simulate` is a spec's name, so a usage error is no simulation's
    let positional = run(&["check", "--json", "--threads", "0", "--", "--simulate"]);
    assert_eq!(positional.status.code(), Some(1));
    assert_eq!(json(&positional)["mode"], "exhaustive");
}

#[test]
fn deadlock_outranks_an_overflow_in_the_same_level() {
    // x = 0 deadlocks in the same level whose x = 1 overflows the encoding; TLC, which has no
    // encoding limit, expands x = 0 first and reports the deadlock, as warpspec does
    let spec = [
        "check",
        "tests/specs/DeadlockOverflow.tla",
        "--cpu",
        "--threads",
        "1",
    ];
    let out = run(&[&spec[..], &["--json"]].concat());
    assert_eq!(out.status.code(), Some(11), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "deadlock", "{v}");
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(v["trace"][0]["vars"]["x"], 0, "{v}");
    let text = stdout(&run(&spec));
    assert!(text.contains("Deadlock reached"), "{text}");
    assert!(!text.contains("Error: Encoding overflow"), "{text}");
}

#[test]
fn one_worker_under_a_view_stops_where_tlc_does_between_a_deadlock_and_a_view_error() {
    // the initial state other than Src deadlocks, and Src's successor has a view applied
    // outside its domain; TLC reports whichever it expands first, x = 0: 75 for Src = 0 and 11
    // for Src = 1. One worker under a VIEW expands in TLC's order, so it stops there too, on
    // the JIT and on tier 0. The JIT cannot tell the view's error from its own limit, so it
    // stops on the view (exit 1) where tier 0 raises TLC's error
    for (src, code, tier0_code) in [("0", 1, 75), ("1", 11, 11)] {
        let cfg = format!("tests/specs/ViewDeadlock{src}.cfg");
        let args = [
            "check",
            "tests/specs/ViewDeadlock.tla",
            &cfg,
            "--cpu",
            "--threads",
            "1",
            "--json",
        ];
        let out = run(&args);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(code), "Src = {src}: {v}");
        let result = if code == 11 { "deadlock" } else { "stopped" };
        assert_eq!(v["result"], result, "Src = {src}: {v}");
        assert_eq!(
            v["trace"].as_array().map(Vec::len),
            Some(1),
            "Src = {src}: {v}"
        );
        assert_eq!(v["trace"][0]["vars"]["x"], 0, "Src = {src}: {v}");
        let out = tier0(&args).output().expect("run warpspec");
        assert_eq!(
            out.status.code(),
            Some(tier0_code),
            "Src = {src} tier 0: {}",
            json(&out)
        );
    }
}

#[test]
fn simulate_follows_tlcs_simulator_at_its_edges() {
    // an Init no state satisfies has no behavior to walk, which is no pass
    let empty = run(&[
        "check",
        "specs/regress/ParamAssume.tla",
        "specs/regress/ParamAssume.cfg",
        "--simulate",
        "--cpu",
        "--json",
    ]);
    assert_eq!(empty.status.code(), Some(1), "{}", stdout(&empty));
    let v = json(&empty);
    assert!(
        v["error"]["message"]
            .as_str()
            .expect("message")
            .contains("no initial state"),
        "{v}"
    );

    // TLC's simulator calls a state whose successors the CONSTRAINT all prunes a deadlock
    let pruned = run(&[
        "check",
        "specs/regress/Compose.tla",
        "specs/regress/Compose.cfg",
        "--simulate",
        "--seed",
        "1",
        "--num-traces",
        "2",
        "--depth",
        "20",
        "--cpu",
        "--json",
    ]);
    assert_eq!(pruned.status.code(), Some(11), "{}", stdout(&pruned));
    let v = json(&pruned);
    let last = &v["trace"]
        .as_array()
        .expect("the behavior's states")
        .last()
        .expect("a state")["vars"];
    assert_eq!(
        (&last["x"], &last["y"]),
        (&serde_json::json!(6), &serde_json::json!(3)),
        "{v}"
    );

    // a successor that fails to evaluate is no deadlock, even with no successor kept: the
    // run stops as the error, with the error's trace and not a deadlock's, as the search does
    let error = |json: bool| {
        let base = [
            "check",
            "specs/regress/ConstraintErrorOrder.tla",
            "--simulate",
            "--seed",
            "1",
            "--cpu",
        ];
        run(&[&base[..], if json { &["--json"][..] } else { &[] }].concat())
    };
    let out = error(true);
    // TLC's simulator exits 255 for any error computing a successor
    assert_eq!(out.status.code(), Some(255), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "error");
    assert_eq!(v["error"]["kind"], "next_evaluation");
    assert_eq!(v["error"]["action"], "Next", "{v}");
    assert_eq!(
        v["trace"][0]["vars"],
        serde_json::json!({"x": 1, "y": 0}),
        "{v}"
    );
    assert_eq!(v["trace"].as_array().map(Vec::len), Some(1), "{v}");
    let text = stdout(&error(false));
    assert!(!text.contains("Deadlock"), "{text}");
    assert!(
        text.contains(
            "Error: Evaluating the CONSTRAINT failed on the successor of state 1 that action Next built."
        ),
        "{text}"
    );

    // an error evaluating an invariant prints the behavior that leads to it; on an initial
    // state it is TLC's error computing initial states, which TLC's simulator exits 255 on
    let eval = run(&[
        "check",
        "specs/regress/SearchOrder.tla",
        "specs/regress/SearchOrderEmptyBound.cfg",
        "--simulate",
        "--seed",
        "1",
        "--cpu",
    ]);
    let text = stdout(&eval);
    assert_eq!(eval.status.code(), Some(255), "{text}");
    assert_eq!(
        text.matches("Evaluating invariant InvEmptyBound failed")
            .count(),
        1,
        "{text}"
    );
    assert!(
        text.contains("State 1: <Initial predicate>\nx = 0"),
        "{text}"
    );
}

/// Every file under `dir`, recursively
#[cfg(unix)]
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read cache directory") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                found.push(path);
            }
        }
    }
    found
}

// shell-script stand-ins for the tools
#[cfg(unix)]
#[test]
fn cpu_checks_never_touch_the_gpu_toolchain() {
    use std::os::unix::fs::PermissionsExt;

    // GPU tools first on PATH that record any call and fail, a rustc that does the same for
    // the toolchain the kernels pin and runs the real one otherwise, and an arch
    // that would otherwise make a GPU build go ahead without probing a GPU. The directory
    // sits in the target directory, so the nested cargo build stays on its disk
    let dir = tempfile::tempdir_in(target()).expect("temp dir");
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).expect("create bin");
    let calls = dir.path().join("gpu-calls");
    let real_rustc = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|d| d.join("rustc"))
        .find(|p| p.is_file())
        .expect("rustc on PATH");
    let pins = std::fs::read_to_string(repo().join("crates/kernels/rust-toolchain.toml"))
        .expect("read kernels/rust-toolchain.toml");
    let gpu_toolchain = pins
        .lines()
        .find_map(|l| l.trim().strip_prefix("channel = "))
        .map(|v| v.trim_matches('"'))
        .expect("a channel in kernels/rust-toolchain.toml");
    let rustc = format!(
        "case \"$1\" in +{gpu_toolchain}) echo rustc \"$@\" >> '{}'; exit 1;; esac\nexec '{}' \"$@\"\n",
        calls.display(),
        real_rustc.display()
    );
    for (tool, body) in [
        ("cargo-oxide", None),
        ("nvidia-smi", None),
        ("nvcc", None),
        ("rustc", Some(rustc)),
    ] {
        let script = bin.join(tool);
        let body = body
            .unwrap_or_else(|| format!("echo {tool} \"$@\" >> '{}'\nexit 1\n", calls.display()));
        std::fs::write(&script, format!("#!/bin/sh\n{body}")).expect("write fake tool");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake tool");
    }
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH");
    // a fresh cache, so the check writes the runtime sources and compiles the host library
    // from nothing
    let cache = dir.path().join("cache");
    let check = |extra: &[&str], arch: Option<&str>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_warpspec"));
        cmd.env("WARPSPEC_TIER0", "off");
        cmd.args(["check", "tests/specs/Jugs.tla", "--json", "--no-trace"])
            .args(extra)
            .arg("--cache-dir")
            .arg(&cache)
            .current_dir(repo())
            .env_remove("WARPSPEC_CACHE_DIR")
            .env("PATH", &path)
            .env_remove("WARPSPEC_NO_GPU");
        match arch {
            Some(a) => cmd.env("WARPSPEC_ARCH", a),
            None => cmd.env_remove("WARPSPEC_ARCH"),
        };
        json(&cmd.output().expect("run warpspec"))
    };

    // without an arch, a GPU probe would run the fake nvidia-smi
    let probe = check(&["--cpu"], None);
    assert_eq!(probe["backend"], "cpu", "{probe}");
    assert_eq!(probe["result"], "violation", "{probe}");
    assert_eq!(probe["cache"]["hit"], false, "{probe}");
    let cpu = check(&["--cpu"], Some("sm_120"));
    assert_eq!(cpu["backend"], "cpu", "{cpu}");
    assert_eq!(cpu["result"], "violation", "{cpu}");
    assert_eq!(cpu["violation"]["property"], "NotSolved", "{cpu}");
    assert_eq!(cpu["cache"]["hit"], true, "{cpu}");
    // without --cpu, an arch that is not a PTX target sends the check to the CPU; a Metal
    // build checks on Metal instead and never reads WARPSPEC_ARCH
    if !cfg!(all(target_os = "macos", feature = "metal")) {
        let auto = check(&[], Some("not-an-arch"));
        assert_eq!(auto["backend"], "cpu", "{auto}");
        assert_eq!(auto["result"], "violation", "{auto}");
        assert!(
            auto["notes"].to_string().contains("checking on the CPU"),
            "{auto}"
        );
    }

    assert!(
        !calls.exists(),
        "a GPU tool ran: {:?}",
        std::fs::read_to_string(&calls)
    );
    let gpu_files: Vec<_> = files_under(&cache)
        .into_iter()
        .filter(|p| {
            let p = p.strip_prefix(&cache).expect("under the cache");
            p.components().any(|c| {
                matches!(
                    c.as_os_str().to_str(),
                    Some("kernels" | "gpu-src" | "ptx-out" | "target-oxide")
                )
            }) || p.extension().is_some_and(|e| e == "ptx")
        })
        .collect();
    assert!(
        gpu_files.is_empty(),
        "GPU build files in the cache: {gpu_files:?}"
    );
}

#[test]
fn unchanged_inputs_skip_the_generator_and_a_module_edit_reruns_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    let write = |name: &str, text: &str| {
        std::fs::write(dir.path().join(name), text).expect("write spec file");
    };
    write(
        "Wrap.tla",
        "---- MODULE Wrap ----\nEXTENDS Naturals, Limits\nVARIABLE x\nInit == x = 0\nNext == x' = IF x < Limit THEN x + 1 ELSE 0\n====\n",
    );
    write("Limits.tla", "---- MODULE Limits ----\nLimit == 3\n====\n");
    write("Wrap.cfg", "INIT Init\nNEXT Next\n");
    let spec = dir.path().join("Wrap.tla");
    let lib = dir.path().join("lib");
    let check_with = |extra: &[&str]| {
        let mut args = vec![
            "check",
            spec.to_str().expect("utf-8 path"),
            "--cpu",
            "--json",
        ];
        args.extend(extra);
        let v = json(&run(&args));
        assert_eq!(v["result"], "ok", "{v}");
        (
            v["cache"]["inputs_hit"].as_bool().expect("inputs_hit"),
            v["stats"]["distinct"].as_u64().expect("distinct"),
        )
    };
    let check = || check_with(&[]);

    assert_eq!(check(), (false, 4));
    assert_eq!(check(), (true, 4));
    // an edit to a module the spec extends, not to the spec, changes the model
    write("Limits.tla", "---- MODULE Limits ----\nLimit == 5\n====\n");
    assert_eq!(check(), (false, 6));
    assert_eq!(check(), (true, 6));
    // so does a module put in front of it on the search path: a spec-directory copy of a
    // module the generator has built in
    write(
        "Wrap.tla",
        "---- MODULE Wrap ----\nEXTENDS Naturals, Limits, Functions\nVARIABLE x\nInit == x = 0\nNext == x' = IF x < Limit THEN x + 1 ELSE 0\n====\n",
    );
    assert_eq!(check(), (false, 6));
    write(
        "Functions.tla",
        "---- MODULE Functions ----\nEXTENDS Naturals\nStart == 0\n====\n",
    );
    assert_eq!(check(), (false, 6));
    // and the cfg
    std::fs::remove_file(dir.path().join("Functions.tla")).expect("remove Functions.tla");
    assert_eq!(check(), (true, 6));
    write("Wrap.cfg", "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    assert_eq!(check(), (false, 6));
    // and a module the spec instances from a --lib directory
    std::fs::create_dir(&lib).expect("create lib");
    let bounds = |cap: u32| {
        std::fs::write(
            lib.join("Bounds.tla"),
            format!("---- MODULE Bounds ----\nCap == {cap}\n====\n"),
        )
        .expect("write Bounds.tla")
    };
    bounds(2);
    write(
        "Wrap.tla",
        "---- MODULE Wrap ----\nEXTENDS Naturals\nVARIABLE x\nB == INSTANCE Bounds\nInit == x = 0\nNext == x' = IF x < B!Cap THEN x + 1 ELSE 0\n====\n",
    );
    let lib_arg = ["--lib", lib.to_str().expect("utf-8 path")];
    assert_eq!(check_with(&lib_arg), (false, 3));
    assert_eq!(check_with(&lib_arg), (true, 3));
    bounds(4);
    assert_eq!(check_with(&lib_arg), (false, 5));
    assert_eq!(check_with(&lib_arg), (true, 5));
    // a module name that is no file, which the generator may fail to load, turns the
    // shortcut off while it is there, whatever the extension's case
    let stray = lib.join("Stray.TLA");
    std::fs::create_dir(&stray).expect("create a directory named like a module");
    assert_eq!(check_with(&lib_arg), (false, 5));
    assert_eq!(check_with(&lib_arg), (false, 5));
    std::fs::remove_dir(&stray).expect("remove the directory");
    assert_eq!(check_with(&lib_arg), (true, 5));
}

#[test]
fn a_changed_environment_variable_reaches_ioenv_on_the_next_check() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("Env.tla"),
        "---- MODULE Env ----\nEXTENDS IOUtils, TLC\nVARIABLE x\n\
         ASSUME PrintT(IOEnv.WS_ENV_PROBE)\nASSUME PrintT(IOEnv.RUST_BACKTRACE)\n\
         Init == x = 0\nNext == x' = x\n====\n",
    )
    .expect("write Env.tla");
    std::fs::write(dir.path().join("Env.cfg"), "INIT Init\nNEXT Next\n").expect("write Env.cfg");
    let spec = dir.path().join("Env.tla");
    let check = |value: &str| {
        let v = json(
            &warpspec(&[
                "check",
                spec.to_str().expect("utf-8 path"),
                "--cpu",
                "--json",
            ])
            .env("WS_ENV_PROBE", value)
            // warpspec quiets the generator's backtraces, but IOEnv sees the caller's
            .env("RUST_BACKTRACE", "1")
            .output()
            .expect("run warpspec"),
        );
        assert_eq!(v["result"], "ok", "{v}");
        assert_eq!(v["cache"]["inputs_hit"], false, "{v}");
        v["prints"].clone()
    };
    assert_eq!(check("one"), serde_json::json!(["\"one\"", "\"1\""]));
    assert_eq!(check("two"), serde_json::json!(["\"two\"", "\"1\""]));
}

#[test]
fn prints_before_a_false_assumption_are_kept() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("Said.tla"),
        "---- MODULE Said ----\nEXTENDS TLC\nVARIABLE x\n\
         ASSUME PrintT(\"before\")\nASSUME FALSE\n\
         Init == x = 0\nNext == x' = x\n====\n",
    )
    .expect("write Said.tla");
    std::fs::write(dir.path().join("Said.cfg"), "INIT Init\nNEXT Next\n").expect("write Said.cfg");
    let spec = dir.path().join("Said.tla");
    let check = |extra: &[&str]| {
        let mut argv = vec!["check", spec.to_str().expect("utf-8 path"), "--cpu"];
        argv.extend(extra);
        warpspec(&argv)
            .current_dir(dir.path())
            .output()
            .expect("run warpspec")
    };

    let out = check(&["--json"]);
    assert_eq!(out.status.code(), Some(10));
    let v = json(&out);
    assert_eq!(
        v["error"]["message"],
        "Error: Assumption line 5, col 8 to line 5, col 12 of module Said is false.",
        "{v}"
    );
    assert_eq!(v["prints"], serde_json::json!(["\"before\""]), "{v}");

    let out = check(&[]);
    assert_eq!(out.status.code(), Some(10));
    // on the same stream as a passing run's prints, as TLC does
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\n\"before\"\n"), "{stdout}");
    // the record of what the writes replaced stays in warpspec's own scratch space
    let left: Vec<_> = std::fs::read_dir(dir.path())
        .expect("list the spec's directory")
        .map(|e| e.expect("entry").file_name())
        .collect();
    assert_eq!(left.len(), 2, "{left:?}");
}

#[test]
fn assume_effects_run_on_every_check_and_a_reached_write_stops_the_search() {
    let dir = tempfile::tempdir().expect("temp dir");
    let write = |name: &str, text: &str| {
        std::fs::write(dir.path().join(name), text).expect("write spec file");
    };
    write(
        "Effects.tla",
        "---- MODULE Effects ----\nEXTENDS Naturals, TLC, Json\nVARIABLE x\n\
         ASSUME PrintT(<<\"mode\", TLCGet(\"config\").mode>>)\n\
         ASSUME JsonSerialize(\"out.json\", <<1, 2>>)\n\
         ASSUME JsonDeserialize(\"out.json\") = <<1, 2>>\n\
         Init == x = 0\nNext == x' = (x + 1) % 4\n\
         Inv == x < 3 \\/ JsonSerialize(\"late.json\", <<x>>)\n====\n",
    );
    write("Effects.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    let spec = dir.path().join("Effects.tla");
    // file names resolve against the directory warpspec runs in, as against TLC's
    let check = || {
        let out = warpspec(&[
            "check",
            spec.to_str().expect("utf-8 path"),
            "--cpu",
            "--json",
        ])
        .current_dir(dir.path())
        .output()
        .expect("run warpspec");
        (out.status.code(), json(&out))
    };

    for _ in 0..2 {
        let (code, v) = check();
        // the generation prints and writes, so it is never served from the cache
        assert_eq!(v["cache"]["inputs_hit"], false, "{v}");
        assert_eq!(
            v["prints"],
            serde_json::json!(["<<\"mode\", \"bfs\">>"]),
            "{v}"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("out.json")).expect("out.json"),
            "[1,2]"
        );
        // the invariant's write is reached at x = 3 and stops the search there
        assert_eq!(code, Some(76), "{v}");
        assert_eq!(v["result"], "error", "{v}");
        assert!(!dir.path().join("late.json").exists());
    }
}

/// A state graph dump with each fingerprint replaced by its state's text, as the tests compare
/// two dumps: TLC picks new fingerprints each run. Panics on a line that is not part of the
/// form TLC's `-dump dot,actionlabels` writes
#[derive(Debug, PartialEq)]
struct Dot {
    /// Every state's text, sorted
    states: Vec<String>,
    initial: Vec<String>,
    /// (from, to, action) in file order
    edges: Vec<(String, String, String)>,
    /// Each `rank = same` group's states, sorted, in file order
    ranks: Vec<Vec<String>>,
}

impl Dot {
    /// TLC, as it stops at an error in a state's successors, writes that state's steps up to
    /// the error a second time, the same edges of its strict digraph; drops the second copy
    fn drop_rewritten_steps(&mut self) {
        let Some((from, _, _)) = self.edges.last() else {
            return;
        };
        let tail = self.edges.iter().rev().take_while(|e| &e.0 == from).count();
        let start = self.edges.len() - tail;
        let half = tail / 2;
        if tail % 2 == 0 && self.edges[start..start + half] == self.edges[start + half..] {
            self.edges.truncate(start + half);
        }
    }
}

fn parse_dot(text: &str) -> Dot {
    let body = text
        .strip_prefix("strict digraph DiskGraph {\nnode [shape=box,style=rounded]\nnodesep=0.35;\nsubgraph cluster_graph {\ncolor=\"white\";\n")
        // TLC ends the file without a newline
        .and_then(|b| b.trim_end_matches('\n').strip_suffix("}\n}"))
        .unwrap_or_else(|| panic!("not a TLC-style DOT graph:\n{text}"));
    let mut label = std::collections::HashMap::new();
    let (mut initial, mut edges, mut ranks) = (Vec::new(), Vec::new(), Vec::new());
    for line in body.lines() {
        if let Some(group) = line
            .strip_prefix("{rank = same; ")
            .and_then(|l| l.strip_suffix(";}"))
        {
            ranks.push(group.split(';').map(str::to_string).collect::<Vec<_>>());
            continue;
        }
        let (head, attrs) = line
            .split_once(" [label=\"")
            .unwrap_or_else(|| panic!("not a node or an edge: {line}"));
        if let Some((from, to)) = head.split_once(" -> ") {
            let action = attrs
                .strip_suffix("\",color=\"black\",fontcolor=\"black\"];")
                .unwrap_or_else(|| panic!("edge attributes: {line}"));
            edges.push((from.to_string(), to.to_string(), action.to_string()));
            continue;
        }
        let fp: i64 = head.parse().unwrap_or_else(|_| panic!("node id: {line}"));
        let (text, init) = match attrs.strip_suffix("\",style = filled]") {
            Some(t) => (t, true),
            None => {
                let (t, tip) = attrs
                    .strip_suffix("\"];")
                    .and_then(|a| a.split_once("\",tooltip=\""))
                    .unwrap_or_else(|| panic!("node attributes: {line}"));
                assert_eq!(t, tip, "{line}");
                (t, false)
            }
        };
        // TLC's dump may list the variables in another order than the spec declares them
        let mut conjuncts: Vec<&str> = text.split("\\n").collect();
        conjuncts.sort_unstable();
        let text = conjuncts.join("\\n");
        if init {
            initial.push(text.clone());
        }
        assert!(label.insert(fp, text).is_none(), "state {fp} twice");
    }
    let name = |fp: &str| {
        label
            .get(&fp.parse::<i64>().expect("edge end"))
            .unwrap_or_else(|| panic!("edge to undeclared state {fp}"))
            .clone()
    };
    let edges = edges
        .iter()
        .map(|(a, b, l)| (name(a), name(b), l.clone()))
        .collect();
    let ranks = ranks
        .iter()
        .map(|g| {
            let mut g: Vec<String> = g.iter().map(|fp| name(fp)).collect();
            g.sort();
            g
        })
        .collect();
    let mut states: Vec<String> = label.into_values().collect();
    states.sort();
    initial.sort();
    Dot {
        states,
        initial,
        edges,
        ranks,
    }
}

/// `--coverage` lists an action the generator proves can never be taken at 0:0, and each row
/// where the spec defines its operator, as TLC does (`java tlc2.TLC -workers 1 -coverage 1`)
#[test]
fn coverage_lists_untaken_actions_where_the_spec_defines_them() {
    let spec = "tests/specs/CoverageDead.tla";
    let out = run(&["check", spec, "--cpu", "--coverage", "--json"]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(
        coverage_rows(&v),
        [
            ("Init".to_string(), 1, 1),
            ("Up".to_string(), 2, 2),
            ("Reset".to_string(), 0, 0),
            ("Step".to_string(), 0, 0),
            ("Down".to_string(), 0, 2)
        ]
    );
    assert_eq!(
        v["coverage"][2]["location"], "line 8, col 1 to line 8, col 5 of module CoverageDead",
        "{v}"
    );

    let human = run(&["check", spec, "--cpu", "--coverage"]);
    let text = stdout(&human);
    for row in [
        "  <Init line 6, col 1 to line 6, col 4 of module CoverageDead>: 1:1\n",
        "  <Step line 9, col 1 to line 9, col 7 of module CoverageDead>: 0:0  <- never generated a state\n",
        "  <Down line 10, col 1 to line 10, col 4 of module CoverageDead>: 0:2\n",
    ] {
        assert!(text.contains(row), "{row:?} in:\n{text}");
    }

    // TLC 2026.12.01's rows (`java tlc2.TLC -coverage 1`): a dead Next that is the only
    // action, never an operator that only calls another, and each action by where the spec
    // defines it, an instance's where the spec names the instance, module by module
    for (spec, want) in [
        (
            "DeadOnly",
            &[
                "  <Init line 4, col 1 to line 4, col 4 of module DeadOnly>: 1:1\n",
                "  <Next line 5, col 1 to line 5, col 4 of module DeadOnly>: 0:0",
            ][..],
        ),
        (
            "Wrapper",
            &[
                "  <Init line 6, col 1 to line 6, col 4 of module Wrapper>: 1:1\n",
                "  <Dead line 7, col 1 to line 7, col 4 of module Wrapper>: 0:0",
                "  <A line 8, col 1 to line 8, col 1 of module Wrapper>: 0:1\n",
            ],
        ),
        (
            "CoverageOuter",
            &[
                "  <Init line 7, col 1 to line 7, col 4 of module CoverageOuter>: 1:1\n",
                "  <I!Zed line 6, col 1 to line 6, col 1 of module CoverageOuter>: 2:2\n",
                "  <Back line 8, col 1 to line 8, col 4 of module CoverageOuter>: 0:1\n",
                "  <Aaa line 9, col 1 to line 9, col 3 of module CoverageOuter>: 0:1\n",
            ],
        ),
        // the root module's actions, then each extended module's in the order it names them
        (
            "CoverageModules",
            &[
                "  <Init line 5, col 1 to line 5, col 4 of module CoverageModules>: 1:1\n",
                "  <Here line 6, col 1 to line 6, col 4 of module CoverageModules>: 1:5\n",
                "  <Second line 3, col 1 to line 3, col 6 of module CoverageFromB>: 1:5\n",
                "  <First line 3, col 1 to line 3, col 5 of module CoverageFromA>: 1:5\n",
                "  <Third line 4, col 1 to line 4, col 5 of module CoverageFromA>: 1:5\n",
            ],
        ),
    ] {
        let path = format!("tests/specs/tlc/{spec}.tla");
        let out = run(&["check", &path, "--cpu", "--coverage"]);
        let text = stdout(&out);
        let rows: Vec<&str> = text.lines().filter(|l| l.starts_with("  <")).collect();
        assert_eq!(rows.len(), want.len(), "{spec}:\n{text}");
        for (row, want) in rows.iter().zip(want) {
            assert!(
                format!("{row}\n").starts_with(want),
                "{spec}: {row:?} is not {want:?}:\n{text}"
            );
        }
    }
}

/// `--dump-dot` and `--coverage` under a VIEW search the graph of views, keeping the first
/// state of each view, as TLC does (`java tlc2.TLC -workers 1 -coverage 1 -dump
/// dot,actionlabels`, results/tlc/dump/viewhistory.dot), and stop where the plain search does
/// on an error evaluating the view of an initial state
#[test]
fn dump_dot_and_coverage_under_a_view_match_tlc() {
    let dir = tempfile::tempdir_in(target()).expect("temp dir");
    let dot = dir.path().join("view.dot");
    let out = run(&[
        "check",
        "specs/regress/ViewHistory.tla",
        "--cpu",
        "--coverage",
        "--dump-dot",
        dot.to_str().expect("utf-8 path"),
        "--json",
        "--cpu-backend",
        "rustc",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    let tlc = std::fs::read_to_string(repo().join("results/tlc/dump/viewhistory.dot"))
        .expect("TLC's dump");
    assert_eq!(
        parse_dot(&std::fs::read_to_string(&dot).expect("the dump")),
        parse_dot(&tlc)
    );
    assert_eq!(
        coverage_rows(&v),
        [
            ("Init".to_string(), 1, 1),
            ("Up".to_string(), 3, 3),
            ("Down".to_string(), 0, 3)
        ]
    );

    let out = run(&[
        "check",
        "specs/regress/ViewEvalError.tla",
        "specs/regress/ViewEvalErrorInit.cfg",
        "--cpu",
        "--coverage",
        "--json",
        "--cpu-backend",
        "rustc",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(75), "{v}");
    assert_eq!(v["error"]["kind"], "view_evaluation", "{v}");

    // with liveness PROPERTIES the liveness pass on the graph of views runs first and gives
    // the plain search's verdict, TLC's: Live holds, and Settles fails
    for (cfg, code, property) in [("ViewLive", 0, None), ("ViewLiveFail", 13, Some("Settles"))] {
        let out = run(&[
            "check",
            "specs/regress/ViewLive.tla",
            &format!("specs/regress/{cfg}.cfg"),
            "--cpu",
            "--cpu-backend",
            "rustc",
            "--coverage",
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(code), "{cfg}: {v}");
        match property {
            None => assert_eq!(counts(&v), (2, 3, 2), "{cfg}: {v}"),
            Some(p) => assert_eq!(v["violation"]["property"], p, "{cfg}: {v}"),
        }
    }
}

/// Coverage rows as (action, distinct, generated)
fn coverage_rows(v: &Value) -> Vec<(String, u64, u64)> {
    v["coverage"]
        .as_array()
        .expect("a coverage array")
        .iter()
        .map(|r| {
            (
                r["action"].as_str().expect("action").to_string(),
                r["distinct"].as_u64().expect("distinct"),
                r["generated"].as_u64().expect("generated"),
            )
        })
        .collect()
}

/// `--dump-dot` labels each edge with the action's whole call as TLC 2026.11.28's
/// `-workers 1 -dump dot,actionlabels` does (`results/tlc/dump/dotlabels.dot`): its arguments
/// with no space between them, and a bare name for an action with none, on every CPU backend.
/// Under `colorize` an operator's calls share one color, numbered in the order TLC meets them
#[test]
fn dump_dot_labels_each_call_as_tlc_does_on_every_cpu_backend() {
    let spec = "tests/specs/DotLabels.tla";
    let tlc = parse_dot(
        &std::fs::read_to_string(repo().join("results/tlc/dump/dotlabels.dot"))
            .expect("TLC's dump"),
    );
    let mut labels: Vec<&str> = tlc.edges.iter().map(|e| e.2.as_str()).collect();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(
        labels,
        [
            "Done",
            "RMPrepare(r1)",
            "RMPrepare(r2)",
            "Send(r1,r2)",
            "Send(r2,r1)"
        ]
    );
    assert_eq!(tlc.edges.len(), 17);

    let dir = tempfile::tempdir().expect("temp dir");
    for backend in [AUTO_COLD, "jit", "rustc"] {
        let dot = dir.path().join(format!("{backend}.dot"));
        let dot_arg = dot.to_str().expect("utf-8 path");
        let out = run(&[
            "check",
            spec,
            "--cpu",
            "--cpu-backend",
            backend,
            "--dump-dot",
            dot_arg,
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
        assert_eq!(v["dump_dot"]["nodes"], 9, "{backend}: {v}");
        assert_eq!(v["dump_dot"]["edges"], 17, "{backend}: {v}");
        let ours = parse_dot(&std::fs::read_to_string(&dot).expect("the dump"));
        assert_eq!(ours, tlc, "{backend}");

        // the colors come from each call's operator, as TLC numbers them from 2
        let colored = dir.path().join(format!("{backend}-colorize.dot"));
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .args(["tlc", "-workers", "1", "-dump", "dot,actionlabels,colorize"])
            .arg(&colored)
            .arg(spec)
            .env("WARPSPEC_CPU_BACKEND", harness::cpu_backend(backend))
            .env("WARPSPEC_CACHE_DIR", cache_dir())
            .env("WARPSPEC_NO_GPU", "1")
            .current_dir(repo())
            .output()
            .expect("run warpspec tlc");
        assert_eq!(out.status.code(), Some(0), "{backend}: {}", stdout(&out));
        let text = std::fs::read_to_string(&colored).expect("the colored dump");
        let mut colors: Vec<(&str, &str)> = text
            .lines()
            .filter(|l| l.contains(" -> "))
            .map(|l| {
                let attrs = l.split_once(" [label=\"").expect("an edge").1;
                let (label, rest) = attrs.split_once("\",color=\"").expect("a color");
                let (color, _) = rest.split_once('"').expect("a closed color");
                (label, color)
            })
            .collect();
        colors.sort_unstable();
        colors.dedup();
        assert_eq!(
            colors,
            [
                ("Done", "4"),
                ("RMPrepare(r1)", "2"),
                ("RMPrepare(r2)", "2"),
                ("Send(r1,r2)", "3"),
                ("Send(r2,r1)", "3"),
            ],
            "{backend}"
        );
        for legend in [
            "Done [label=\"Done\",fillcolor=4]",
            "RMPrepare [label=\"RMPrepare\",fillcolor=2]",
            "Send [label=\"Send\",fillcolor=3]",
        ] {
            assert!(text.lines().any(|l| l == legend), "{backend}: {legend}");
        }
    }
}

#[test]
fn dump_dot_and_coverage_match_tlc() {
    struct Case {
        args: &'static [&'static str],
        /// TLC 2026.11.28's `-workers 1 -dump dot,actionlabels` of the same model
        oracle: &'static str,
        exit: i32,
        /// TLC's `-coverage` rows (distinct:generated), with an action's disjuncts summed
        /// and the successors the CONSTRAINT pruned taken out; `None` when the run stops
        /// early, where TLC's counts include its trace search
        coverage: Option<&'static [(&'static str, u64, u64)]>,
        pruned: u64,
    }
    let cases = [
        Case {
            args: &["tests/specs/Jugs.tla", "tests/specs/JugsTypeOK.cfg"],
            oracle: "jugs-ok",
            exit: 0,
            coverage: Some(&[
                ("Init", 1, 1),
                ("FillSmall", 3, 16),
                ("FillBig", 3, 16),
                ("EmptySmall", 2, 16),
                ("EmptyBig", 1, 16),
                ("SmallToBig", 3, 16),
                ("BigToSmall", 3, 16),
            ]),
            pruned: 0,
        },
        Case {
            // TLC: Inc 3:8, two of which the CONSTRAINT pruned; Stuck is never enabled
            args: &["tests/specs/Coverage.tla"],
            oracle: "coverage",
            exit: 0,
            coverage: Some(&[
                ("Init", 1, 1),
                ("Inc", 3, 6),
                ("Dec", 0, 6),
                ("Flip", 4, 24),
                ("Wait", 0, 20),
                ("Stuck", 0, 0),
            ]),
            pruned: 2,
        },
        Case {
            // TLC lists Decide's two disjuncts apart, 7:12 and 13:54, and Init as TCInit
            args: &["corpus/examples/specifications/transaction_commit/TCommit.tla"],
            oracle: "tcommit",
            exit: 0,
            coverage: Some(&[("Init", 1, 1), ("Prepare", 13, 27), ("Decide", 20, 66)]),
            pruned: 0,
        },
        Case {
            // the dump stops after the state that violates NotSolved, as TLC's does
            args: &["tests/specs/Jugs.tla"],
            oracle: "jugs-notsolved",
            exit: 12,
            coverage: None,
            pruned: 0,
        },
        Case {
            // and before the state with no successor
            args: &["tests/specs/Countdown.tla"],
            oracle: "countdown",
            exit: 11,
            coverage: None,
            pruned: 0,
        },
        Case {
            // Big's step to x = 2 fails Small before Div's division by zero runs, so TLC exits
            // 12 on Small and writes Big's step to the dump
            args: &["tests/specs/DivStep.tla"],
            oracle: "divstep",
            exit: 12,
            coverage: None,
            pruned: 0,
        },
        Case {
            // A builds x = 1 once and B, the next action, three times: each copy keeps the
            // action that built it
            args: &["tests/specs/MultiLabel.tla"],
            oracle: "multilabel",
            exit: 0,
            coverage: Some(&[("Init", 1, 1), ("A", 1, 1), ("B", 0, 3)]),
            pruned: 0,
        },
        Case {
            // the CONSTRAINT prunes the initial state's only successor, and TLC still ranks it
            args: &["tests/specs/OnlyPruned.tla"],
            oracle: "onlypruned",
            exit: 0,
            coverage: Some(&[("Init", 1, 1), ("Next", 0, 0)]),
            pruned: 1,
        },
        Case {
            // the first rank group holds both initial states, though only x = 1 has a successor
            args: &["tests/specs/InitRank.tla"],
            oracle: "initrank",
            exit: 0,
            coverage: Some(&[("Init", 2, 2), ("Next", 1, 1)]),
            pruned: 0,
        },
        Case {
            // and when x = 0 deadlocks before x = 1 is expanded
            args: &["tests/specs/InitRank.tla", "tests/specs/InitRankDead.cfg"],
            oracle: "initrank-dead",
            exit: 11,
            coverage: None,
            pruned: 0,
        },
        Case {
            // TLC lists Unused, which can never be taken, at 0:0; the generated model has no
            // slot for it, so its row comes from the generator's list of Next's actions
            args: &["tests/specs/MissingAction.tla"],
            oracle: "missingaction",
            exit: 0,
            coverage: Some(&[("Init", 1, 1), ("Stay", 0, 1), ("Unused", 0, 0)]),
            pruned: 0,
        },
    ];

    let dir = tempfile::tempdir().expect("temp dir");
    for c in &cases {
        let dot = dir.path().join(format!("{}.dot", c.oracle));
        let dot_arg = dot.to_str().expect("utf-8 path");
        let mut args = vec!["check"];
        args.extend(c.args);
        args.extend([
            "--threads",
            "4",
            "--coverage",
            "--dump-dot",
            dot_arg,
            "--json",
        ]);
        let out = run(&args);
        assert_eq!(out.status.code(), Some(c.exit), "{}", c.oracle);
        let v = json(&out);
        // the labeled search runs on the CPU even when a GPU is present
        assert_eq!(v["backend"], "cpu", "{}", c.oracle);

        let tlc_text =
            std::fs::read_to_string(repo().join(format!("results/tlc/dump/{}.dot", c.oracle)))
                .expect("TLC's dump");
        let ours = parse_dot(&std::fs::read_to_string(&dot).expect("the dump"));
        let tlc = parse_dot(&tlc_text);
        assert_eq!(ours, tlc, "{}", c.oracle);
        assert_eq!(v["dump_dot"]["path"], dot_arg, "{}", c.oracle);
        assert_eq!(
            v["dump_dot"]["nodes"],
            tlc.states.len() as u64,
            "{}",
            c.oracle
        );
        assert_eq!(
            v["dump_dot"]["edges"],
            tlc.edges.len() as u64,
            "{}",
            c.oracle
        );

        let rows = coverage_rows(&v);
        assert_eq!(rows[0].0, "Init", "{}", c.oracle);
        if let Some(want) = c.coverage {
            let want: Vec<(String, u64, u64)> = want
                .iter()
                .map(|&(a, d, g)| (a.to_string(), d, g))
                .collect();
            assert_eq!(rows, want, "{}", c.oracle);
            assert_eq!(v["coverage_constraint_pruned"], c.pruned, "{}", c.oracle);
            let (distinct, generated, _) = counts(&v);
            assert_eq!(rows.iter().map(|r| r.1).sum::<u64>(), distinct);
            assert_eq!(rows.iter().map(|r| r.2).sum::<u64>() + c.pruned, generated);
        } else if c.exit != 75 {
            assert!(
                !v["trace"].as_array().expect("a trace").is_empty(),
                "{}",
                c.oracle
            );
        }
    }

    // a violating state Next generates three times is one edge, as the dump stops at it
    let dot = dir.path().join("repeat.dot");
    let dot_arg = dot.to_str().expect("utf-8 path");
    let out = run(&[
        "check",
        "tests/specs/RepeatBad.tla",
        "--coverage",
        "--dump-dot",
        dot_arg,
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(12));
    let v = json(&out);
    assert_eq!(coverage_rows(&v)[1], ("Next".to_string(), 1, 3));
    let g = parse_dot(&std::fs::read_to_string(&dot).expect("the dump"));
    assert_eq!(
        g.edges,
        [("x = 0".to_string(), "x = 1".to_string(), "Next".to_string())]
    );
    assert_eq!(
        (
            v["dump_dot"]["nodes"].as_u64(),
            v["dump_dot"]["edges"].as_u64()
        ),
        (Some(2), Some(1))
    );

    // the flags leave the verdict of a model with liveness PROPERTIES to the liveness pass,
    // which reports the initial state's violation before the deadlock or the failed
    // division after it, and the diagnostics stop where it stopped: before any state, as TLC
    // writes Init's states only once they all pass
    let live = dir.path().join("live.dot");
    let live_arg = live.to_str().expect("utf-8 path");
    for spec in ["LiveStop", "LiveDiv"] {
        let tla = format!("tests/specs/{spec}.tla");
        for extra in [&[][..], &["--coverage", "--dump-dot", live_arg][..]] {
            let mut args = vec!["check", tla.as_str(), "--cpu", "--json"];
            args.extend(extra);
            let out = run(&args);
            assert_eq!(out.status.code(), Some(13), "{spec} {extra:?}");
            let v = json(&out);
            assert_eq!(v["violation"]["property"], "StartsHigh", "{spec} {extra:?}");
            if !extra.is_empty() {
                assert_eq!(
                    coverage_rows(&v),
                    [("Init".to_string(), 1, 1), ("Next".to_string(), 0, 0)],
                    "{spec}"
                );
                let g = parse_dot(&std::fs::read_to_string(&live).expect("the dump"));
                assert_eq!(
                    (g.states, g.edges, g.ranks),
                    (vec![], vec![], vec![]),
                    "{spec}"
                );
            }
        }
    }

    // TLC writes no state when an initial state fails an invariant or a PROPERTY's state
    // predicate, even the initial states before it that pass
    for (spec, code) in [("InvBoundInit", 12), ("InitProp", 13)] {
        let tla = format!("tests/specs/{spec}.tla");
        let out = run(&[
            "check",
            tla.as_str(),
            "--cpu",
            "--dump-dot",
            live_arg,
            "--json",
        ]);
        assert_eq!(out.status.code(), Some(code), "{spec}: {}", stdout(&out));
        let v = json(&out);
        assert_eq!(
            (
                v["dump_dot"]["nodes"].as_u64(),
                v["dump_dot"]["edges"].as_u64()
            ),
            (Some(0), Some(0)),
            "{spec}"
        );
        let g = parse_dot(&std::fs::read_to_string(&live).expect("the dump"));
        assert_eq!((g.states, g.ranks), (vec![], vec![]), "{spec}");
    }

    // an action PROPERTY's dump stops at the first step that fails it, as TLC's does, and
    // its coverage counts the whole level, as the run's totals do
    let act = dir.path().join("actfirst.dot");
    let act_arg = act.to_str().expect("utf-8 path");
    let out = run(&[
        "check",
        "tests/specs/ActFirst.tla",
        "--cpu",
        "--coverage",
        "--dump-dot",
        act_arg,
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(13), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["violation"]["property"], "NoStep");
    let tlc =
        std::fs::read_to_string(repo().join("results/tlc/dump/actfirst.dot")).expect("TLC's dump");
    assert_eq!(
        parse_dot(&std::fs::read_to_string(&act).expect("the dump")),
        parse_dot(&tlc)
    );
    assert_eq!(
        coverage_rows(&v),
        [("Init".to_string(), 1, 1), ("Next".to_string(), 2, 2)]
    );

    // and at the first step whose action PROPERTY fails to evaluate: A's step to x = 1, so
    // B's step from the same state is not written. TLC writes that edge twice, the same edge
    // of its strict digraph
    let act = dir.path().join("actionfail.dot");
    let act_arg = act.to_str().expect("utf-8 path");
    let out = run(&[
        "check",
        "tests/specs/ActionFail.tla",
        "--cpu",
        "--coverage",
        "--dump-dot",
        act_arg,
        "--json",
    ]);
    // TLC's exit for a false Assert evaluating an action property
    assert_eq!(out.status.code(), Some(14), "{}", stdout(&out));
    let mut tlc = parse_dot(
        &std::fs::read_to_string(repo().join("results/tlc/dump/actionfail.dot"))
            .expect("TLC's dump"),
    );
    tlc.drop_rewritten_steps();
    let ours = parse_dot(&std::fs::read_to_string(&act).expect("the dump"));
    assert_eq!(ours, tlc);
    assert_eq!(
        ours.edges,
        [("x = 0".to_string(), "x = 1".to_string(), "A".to_string())]
    );

    // a run that ends in an error still reports what it explored: a step that fails to
    // evaluate stops LiveDiv's search before any state is new, and Prop's conjunct fails to
    // evaluate on LiveAssert's first step, x = 0 to itself, where TLC's dump stops too while
    // the counts take the whole level
    for (spec, extra, code, next, graph) in [
        // Next's division by zero, the Integers module's error, exits 255 as in TLC
        ("LiveDiv", &["--skip-liveness"][..], 255, (0, 0), (1, 0)),
        ("LiveAssert", &[][..], 14, (1, 2), (1, 1)),
    ] {
        let tla = format!("tests/specs/{spec}.tla");
        let mut args = vec![
            "check",
            tla.as_str(),
            "--cpu",
            "--coverage",
            "--dump-dot",
            live_arg,
            "--json",
        ];
        args.extend(extra);
        let out = run(&args);
        assert_eq!(out.status.code(), Some(code), "{spec}: {}", stdout(&out));
        let v = json(&out);
        assert_eq!(
            coverage_rows(&v),
            [
                ("Init".to_string(), 1, 1),
                ("Next".to_string(), next.0, next.1)
            ],
            "{spec}"
        );
        assert_eq!(v["coverage_constraint_pruned"], 0, "{spec}");
        assert_eq!(
            (
                v["dump_dot"]["nodes"].as_u64(),
                v["dump_dot"]["edges"].as_u64()
            ),
            (Some(graph.0), Some(graph.1)),
            "{spec}"
        );
    }

    // a successor that fails to evaluate is not one the CONSTRAINT pruned
    let out = run(&["check", "tests/specs/DivStep.tla", "--coverage", "--json"]);
    assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["coverage_constraint_pruned"], 0);

    // the human report prints TLC's coverage lines and flags the action that did nothing
    let human = run(&["check", "tests/specs/Coverage.tla", "--coverage"]);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(0), "{text}");
    for line in [
        "Coverage (distinct states found:states generated, per action):",
        "  <Inc line 11, col 1 to line 11, col 3 of module Coverage>: 3:6\n",
        "  <Stuck line 15, col 1 to line 15, col 5 of module Coverage>: 0:0  <- generated no state the CONSTRAINT kept",
        "Warning: 1 action generated no states the CONSTRAINT kept (zero coverage): Stuck.",
        "2 generated successors the CONSTRAINT pruned",
    ] {
        assert!(text.contains(line), "{line:?} in\n{text}");
    }
    assert!(!text.contains("Wrote the state graph"), "{text}");
}

#[test]
fn no_deadlock_reuses_the_cached_runner() {
    let spec = "specs/regress/TraceDeadlock.tla";
    let checked = run(&["check", spec, "--cpu", "--json"]);
    assert_eq!(checked.status.code(), Some(11));
    let checked = json(&checked);
    assert_eq!(checked["result"], "deadlock");
    let model = checked["model"].as_str().unwrap_or_default();
    assert!(model.contains("deadlock check true"), "{checked}");

    let unchecked = run(&["check", spec, "--cpu", "--json", "--no-deadlock"]);
    assert_eq!(unchecked.status.code(), Some(0), "{}", stdout(&unchecked));
    let unchecked = json(&unchecked);
    assert_eq!(unchecked["result"], "ok");
    let model = unchecked["model"].as_str().unwrap_or_default();
    assert!(
        model.contains("deadlock check false (--no-deadlock)"),
        "{unchecked}"
    );
    // the flag reaches the runner at run time, so the same binary serves both checks
    assert_eq!(unchecked["cache"]["hit"], true, "{unchecked}");
    assert_eq!(unchecked["cache"]["key"], checked["cache"]["key"]);
    // TLC v1.8.0 with CHECK_DEADLOCK FALSE: 13 distinct, 15 generated, depth 7
    assert_eq!(counts(&unchecked), (13, 15, 7));
}

#[test]
fn error_in_next_prints_its_trace_and_names_the_action() {
    let spec = "specs/regress/TraceOverflow.tla";
    let out = run(&["check", spec, "--cpu", "--json"]);
    // a division by zero, the Integers module's error, which TLC exits 255 on
    assert_eq!(out.status.code(), Some(255));
    let v = json(&out);
    assert_eq!(v["result"], "error");
    assert_eq!(v["error"]["kind"], "next_evaluation");
    assert_eq!(v["error"]["action"], "Div", "{v}");
    assert!(v["error"]["invariant"].is_null());
    let xs: Vec<i64> = v["trace"]
        .as_array()
        .expect("a trace")
        .iter()
        .map(|s| s["vars"]["x"].as_i64().expect("x"))
        .collect();
    // TLC's trace for the division by zero: results/tlc/regress/trace_overflow-w1.log
    assert_eq!(xs, [0, 1, 2]);

    let human = run(&["check", spec, "--cpu"]);
    let text = stdout(&human);
    assert_eq!(human.status.code(), Some(255), "{text}");
    assert!(
        text.contains("Error: Evaluating action Div failed computing a successor of state 3.\nError: The behavior up to this point is:\nState 1: <Initial predicate>\nx = 0"),
        "{text}"
    );
    assert!(text.contains("State 3: <Inc>\nx = 2"), "{text}");
    assert!(text.contains("hint: "), "{text}");

    // --dfid and --simulate stop with the path they hold, ending at x = 2, and exit 255 as
    // TLC does for any error computing a successor there
    for mode in [
        &["--dfid", "10"][..],
        &["--simulate", "--num-traces", "50", "--seed", "3"][..],
    ] {
        let out = run(&[&["check", spec, "--cpu", "--json"][..], mode].concat());
        assert_eq!(out.status.code(), Some(255), "{mode:?}");
        let v = json(&out);
        assert_eq!(v["error"]["action"], "Div", "{mode:?}: {v}");
        let xs: Vec<i64> = v["trace"]
            .as_array()
            .expect("a trace")
            .iter()
            .map(|s| s["vars"]["x"].as_i64().expect("x"))
            .collect();
        assert_eq!(
            (xs.first(), xs.last()),
            (Some(&0), Some(&2)),
            "{mode:?}: {v}"
        );
    }
}

/// The pid of `parent`'s child whose command line holds `arg`, once it has one, or why it
/// has none
#[cfg(target_os = "linux")]
fn child_with_arg(
    parent: &mut std::process::Child,
    arg: &str,
    within: std::time::Duration,
) -> Result<i32, String> {
    let start = Instant::now();
    while start.elapsed() < within {
        if let Some(status) = parent.try_wait().map_err(|e| e.to_string())? {
            return Err(format!(
                "warpspec exited with {status} before starting {arg}"
            ));
        }
        for entry in std::fs::read_dir("/proc")
            .map_err(|e| e.to_string())?
            .flatten()
        {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|p| p.parse::<i32>().ok())
            else {
                continue;
            };
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
            // the fields after the parenthesised command name: state, then ppid
            let ppid = stat
                .rsplit_once(") ")
                .and_then(|(_, rest)| rest.split(' ').nth(1))
                .and_then(|p| p.parse::<u32>().ok());
            let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
            if ppid == Some(parent.id()) && cmdline.split(|&b| b == 0).any(|a| a == arg.as_bytes())
            {
                return Ok(pid);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Err(format!("no {arg} within {within:?}"))
}

/// The state letter `/proc/<pid>/stat` gives, or none once `pid` is reaped
#[cfg(target_os = "linux")]
fn state(pid: i32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(") ")
        .and_then(|(_, rest)| rest.chars().next())
}

/// Whether `pid` has exited, reaped or not
#[cfg(target_os = "linux")]
fn gone(pid: i32) -> bool {
    matches!(state(pid), None | Some('Z' | 'X'))
}

/// Waits up to 5 s for `pid`'s state to be stopped or not, as `stopped` says
#[cfg(target_os = "linux")]
fn await_stopped(pid: i32, stopped: bool) {
    let start = Instant::now();
    while (state(pid) == Some('T')) != stopped {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "{pid} is in state {:?}, want stopped {stopped}",
            state(pid)
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// SIGKILLs a `warpspec` the test has not reaped when it panics, so a stopped one and its
/// runner do not outlive the test; the runner dies with it by its parent-death signal
#[cfg(target_os = "linux")]
struct KillOnPanic(Option<i32>);

#[cfg(target_os = "linux")]
impl Drop for KillOnPanic {
    fn drop(&mut self) {
        if let Some(pid) = self.0
            && std::thread::panicking()
        {
            // SAFETY: kill has no memory-safety preconditions
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_checkpointing_spill_killed_by_a_signal_leaves_no_spill_directory() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;

    // a checkpointing runner pauses on SIGINT and SIGTERM, but SIGHUP and SIGQUIT kill it,
    // and warpspec removes the spill directory it leaves before dying of the signal too
    let log = target().join("checkpoint_spill_signal.log");
    for sig in [libc::SIGHUP, libc::SIGQUIT] {
        let spill = fresh_dir(&format!("checkpoint-spill-sig{sig}"));
        std::fs::create_dir_all(&spill).expect("spill dir");
        let ck = fresh_dir(&format!("checkpoint-spill-sig{sig}-ck"));
        let mut cmd = warpspec(&[
            "check",
            "tests/specs/Slow.tla",
            "--cpu",
            "--threads",
            "2",
            "--compact",
            "1024",
            "--slots",
            "2^10",
            "--spill",
            spill.to_str().expect("utf-8"),
            "--spill-ram",
            "0",
            "--checkpoint",
            ck.to_str().expect("utf-8"),
        ]);
        default_signals(&mut cmd);
        let mut child = cmd
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).expect("create the log"))
            .spawn()
            .expect("spawn warpspec");
        let mut guard = KillOnPanic(Some(child.id() as i32));
        let start = Instant::now();
        while !std::fs::read_dir(&spill)
            .expect("spill dir")
            .flatten()
            .any(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("warpspec-spill-")
            })
        {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(900),
                "no spill directory appeared: {}",
                std::fs::read_to_string(&log).unwrap_or_default()
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        // SAFETY: kill has no memory-safety preconditions
        assert_eq!(unsafe { libc::kill(child.id() as i32, sig) }, 0);
        let status = child.wait().expect("wait for warpspec");
        guard.0 = None;
        assert_eq!(status.signal(), Some(sig), "warpspec exits by the signal");
        let left: Vec<_> = std::fs::read_dir(&spill)
            .expect("spill dir")
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert!(left.is_empty(), "signal {sig} left {left:?}");
    }
}

/// A spilling check that runs in warpspec's own process, ended by a signal, dies of it and
/// leaves no spill directory, as one whose runner is a child does
#[cfg(unix)]
#[test]
fn a_spilling_check_in_process_killed_by_a_signal_leaves_no_spill_directory() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;

    let log = target().join("inproc_spill_signal.log");
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT] {
        let spill = fresh_dir(&format!("inproc-spill-sig{sig}"));
        std::fs::create_dir_all(&spill).expect("spill dir");
        let mut cmd = warpspec(&[
            "check",
            "tests/specs/Slow.tla",
            "--cpu",
            "--threads",
            "2",
            "--compact",
            "1024",
            "--spill",
            spill.to_str().expect("utf-8"),
            "--spill-ram",
            "0",
        ]);
        cmd.env_remove("WARPSPEC_ISOLATE_RUNNER");
        default_signals(&mut cmd);
        let mut child = cmd
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).expect("create the log"))
            .spawn()
            .expect("spawn warpspec");
        let pid = child.id();
        // the spill tier names its directory by the pid of the process that searches, which
        // here is warpspec itself
        let ours = format!("warpspec-spill-{pid}-");
        let start = Instant::now();
        while !std::fs::read_dir(&spill)
            .expect("spill dir")
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with(&ours))
        {
            if start.elapsed() > std::time::Duration::from_secs(900) {
                let _ = child.kill();
                panic!(
                    "no spill directory of {pid} appeared: {}",
                    std::fs::read_to_string(&log).unwrap_or_default()
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        // SAFETY: kill has no memory-safety preconditions
        assert_eq!(unsafe { libc::kill(pid as i32, sig) }, 0);
        let status = child.wait().expect("wait for warpspec");
        assert_eq!(status.signal(), Some(sig), "warpspec exits by the signal");
        let left: Vec<_> = std::fs::read_dir(&spill)
            .expect("spill dir")
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert!(left.is_empty(), "signal {sig} left {left:?}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn killing_warpspec_kills_its_runner() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;

    // SIGKILL runs no handler in warpspec: the runner's parent-death signal ends it. A check
    // runs in warpspec's own process unless asked to isolate it
    let log = target().join("killing_warpspec.log");
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGQUIT, libc::SIGKILL] {
        let mut cmd = warpspec(&["check", "tests/specs/Slow.tla", "--cpu", "--threads", "2"]);
        cmd.env("WARPSPEC_ISOLATE_RUNNER", "1");
        default_signals(&mut cmd);
        let mut child = cmd
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).expect("create the log"))
            .spawn()
            .expect("spawn warpspec");
        let mut guard = KillOnPanic(Some(child.id() as i32));
        // the first run compiles the runner
        let runner = child_with_arg(
            &mut child,
            "gen-cpu-bfs",
            std::time::Duration::from_secs(900),
        )
        .unwrap_or_else(|e| panic!("{e}: {}", std::fs::read_to_string(&log).unwrap_or_default()));
        let pid = child.id() as i32;
        if sig == libc::SIGTERM {
            // Ctrl-Z stops the runner with warpspec, and continuing warpspec continues it
            // SAFETY: kill has no memory-safety preconditions
            assert_eq!(unsafe { libc::kill(pid, libc::SIGTSTP) }, 0);
            await_stopped(pid, true);
            await_stopped(runner, true);
            // SAFETY: as above
            assert_eq!(unsafe { libc::kill(pid, libc::SIGCONT) }, 0);
            await_stopped(pid, false);
            await_stopped(runner, false);
        }

        // SAFETY: kill has no memory-safety preconditions
        assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
        let status = child.wait().expect("wait for warpspec");
        guard.0 = None;
        assert_eq!(
            status.signal(),
            Some(sig),
            "warpspec exits by the signal: {status:?}"
        );

        let start = Instant::now();
        while !gone(runner) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "the runner {runner} outlived warpspec after signal {sig}"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

/// A check of a model whose state, at `--int-bits 32`, is wider than the 512 words the model
/// ABI's drivers take, so only the rustc runner runs it
const WIDTH: [&str; 7] = [
    "check",
    "tests/specs/Width.tla",
    "tests/specs/Width.cfg",
    "--cpu",
    "--int-bits",
    "32",
    "--json",
];

/// The fields of a JSON report every CPU backend must agree on: the verdict, its exit code,
/// the counts, and the violation (or `--continue`'s violations), error and trace
fn verdict(v: &Value) -> Value {
    let s = &v["stats"];
    serde_json::json!({
        "result": v["result"],
        "exit_code": v["exit_code"],
        "stats": [s["distinct"], s["generated"], s["depth"]],
        "violation": v["violation"],
        "violations": v["violations"],
        "error": v["error"],
        "trace": v["trace"],
    })
}

/// Each CPU backend checks a model to the same verdict, counts and trace, which are TLC's: a
/// pass, invariant violations and a deadlock with their traces, an error in Next with the
/// action that raised it, an invariant's evaluation error, one past a widened encoding
/// included, and under `--no-deadlock` the pass or the violation past the deadlock
#[test]
fn cpu_backends_agree_with_each_other_and_tlc() {
    let cases: [(&str, &[&str], &str, i32); 10] = [
        ("ChooseOrderVar", &[], "ok", 0),
        ("TraceRich", &[], "violation", 12),
        ("TraceValues", &[], "violation", 12),
        ("TraceDeadlock", &[], "deadlock", 11),
        ("TraceDeadlock", &["--no-deadlock"], "ok", 0),
        ("DeadBeforeInv", &[], "deadlock", 11),
        ("DeadBeforeInv", &["--no-deadlock"], "violation", 12),
        // x outgrows its 5-bit encoding, and the check widened past it reaches TLC's 32-bit
        // overflow evaluating Inv at x = 128
        ("IntOverflow", &[], "error", 76),
        // a division by zero, which TLC exits 255 on
        ("TraceOverflow", &[], "error", 255),
        ("MemoChecks", &[], "error", 76),
    ];
    for (name, flags, result, code) in cases {
        let spec = format!("specs/regress/{name}.tla");
        let cfg = format!("specs/regress/{name}.cfg");
        let mut seen: Vec<(&str, Value)> = Vec::new();
        for backend in ["jit", "rustc"] {
            let mut args = vec![
                "check",
                &spec,
                &cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--threads",
                "4",
                "--json",
            ];
            args.extend_from_slice(flags);
            let out = run(&args);
            let v = json(&out);
            assert_eq!(v["cpu_backend"], backend, "{name} {flags:?} {backend}: {v}");
            assert_eq!(v["result"], result, "{name} {flags:?} {backend}: {v}");
            assert_eq!(
                out.status.code(),
                Some(code),
                "{name} {flags:?} {backend}: {v}"
            );
            if name == "TraceOverflow" {
                assert_eq!(v["error"]["action"], "Div", "{backend}: {v}");
            }
            seen.push((backend, verdict(&v)));
        }
        let (_, rustc) = seen.last().expect("two backends");
        for (backend, v) in &seen {
            assert_eq!(v, rustc, "{name} {flags:?}: {backend} and rustc disagree");
        }
    }
    // TLC's counts for the pass, from specs/regress/manifest.json
    let v = json(&run(&[
        "check",
        "specs/regress/ChooseOrderVar.tla",
        "--cpu",
        "--cpu-backend",
        "jit",
        "--json",
    ]));
    assert_eq!(counts(&v), (216, 494, 6), "{v}");
    let v = json(&run(&[
        "check",
        "specs/regress/TraceRich.tla",
        "--cpu",
        "--cpu-backend",
        "jit",
        "--json",
    ]));
    assert!(
        v["trace"].as_array().is_some_and(|t| t.len() > 1),
        "a trace with its states: {v}"
    );
}

/// Integer arithmetic the generator got wrong and initial states it could not encode, found by
/// differential fuzzing against TLC: `\div` floors for a negative divisor, `(-1) + (IF ...)`
/// keeps its negation on the constant, and an initial state past an invariant's bound is that
/// invariant's violation. Each verdict, failing invariant and pass's counts are TLC's, from
/// specs/regress/manifest.json
#[test]
fn negative_arithmetic_and_initial_states_past_bounds_match_tlc() {
    struct Case {
        module: &'static str,
        cfg: &'static str,
        result: &'static str,
        code: i32,
        /// The failing invariant, which the initial state violates
        property: Option<&'static str>,
        /// A pass's distinct, generated and depth
        counts: Option<(u64, u64, u64)>,
        /// The CPU backends that check it: the JIT, and the rustc runner too for a model that
        /// checks the states a CONSTRAINT prunes
        backends: &'static [&'static str],
    }
    let case = |module, cfg, result, code, property, counts| Case {
        module,
        cfg,
        result,
        code,
        property,
        counts,
        backends: &["jit"],
    };
    let cases = [
        case("FloorDiv", "FloorDiv", "ok", 0, None, Some((90, 180, 1))),
        // TLC's % stops on a divisor that is not positive, here while computing the initial
        // states
        case("FloorDiv", "FloorDivModErr", "error", 75, None, None),
        case(
            "NegLiteral",
            "NegLiteral",
            "violation",
            12,
            Some("Inv"),
            None,
        ),
        case(
            "NegLiteral",
            "NegLiteralExact",
            "ok",
            0,
            None,
            Some((3, 6, 1)),
        ),
        // IntInv is checked on the states CONSTRAINT Bounds prunes too
        Case {
            backends: &["jit", "rustc"],
            ..case(
                "InitPastBound",
                "InitPastBound",
                "violation",
                12,
                Some("IntInv"),
                None,
            )
        },
        case(
            "InitPastBound",
            "InitPastBoundSeq",
            "violation",
            12,
            Some("SeqInv"),
            None,
        ),
    ];
    // each check spends most of its time starting up, so they run side by side
    std::thread::scope(|scope| {
        for c in &cases {
            for &backend in c.backends {
                scope.spawn(move || {
                    let spec = format!("specs/regress/{}.tla", c.module);
                    let cfg = format!("specs/regress/{}.cfg", c.cfg);
                    let out = run(&[
                        "check",
                        &spec,
                        &cfg,
                        "--cpu",
                        "--cpu-backend",
                        backend,
                        "--json",
                    ]);
                    let v = json(&out);
                    let at = format!("{} {backend}: {v}", c.cfg);
                    assert_eq!(v["result"], c.result, "{at}");
                    assert_eq!(out.status.code(), Some(c.code), "{at}");
                    if c.result == "error" {
                        assert_eq!(v["error"]["kind"], "evaluation", "{at}");
                    }
                    if let Some(p) = c.property {
                        assert_eq!(v["violation"]["property"], p, "{at}");
                        assert_eq!(v["trace"].as_array().map(Vec::len), Some(1), "{at}");
                    }
                    if let Some(want) = c.counts {
                        assert_eq!(counts(&v), want, "{at}");
                    }
                });
            }
        }
    });
}

/// Several successors of one state failing at once (two actions, one of them once per value
/// of a set, beside kept successors) reach the same report under jit and rustc: the
/// model ABI's backend sends one overflow event and counts the rest, so the generated totals
/// under `--continue`, and the stop on a violation whose level also raised an error, match
#[test]
fn several_overflows_from_one_state_agree_across_cpu_backends() {
    struct Case {
        cfg: &'static str,
        flags: &'static [&'static str],
        result: &'static str,
        code: i32,
        // the action the error names, where the case checks one
        action: Option<&'static str>,
    }
    let case = |cfg, flags, result, code, action| Case {
        cfg,
        flags,
        result,
        code,
        action,
    };
    // a division by zero is the Integers module's error, which TLC exits 255 on
    let cases = [
        case("MultiOverflow", &[], "error", 255, Some("DivA")),
        case(
            "MultiOverflow",
            &["--no-deadlock"],
            "error",
            255,
            Some("DivA"),
        ),
        case("MultiOverflow", &["--continue"], "error", 255, None),
        // TLC meets DivA's error first and exits 255; the violation in its level is not
        // surely TLC's, so the run stops on the error
        case("MultiOverflowInv", &[], "error", 255, None),
        case("MultiOverflowInv", &["--no-deadlock"], "error", 255, None),
        case("MultiOverflowInv", &["--continue"], "violation", 12, None),
    ];
    for Case {
        cfg,
        flags,
        result,
        code,
        action,
    } in cases
    {
        let cfg = format!("tests/specs/{cfg}.cfg");
        let mut seen: Vec<(&str, Value)> = Vec::new();
        for backend in ["jit", "rustc"] {
            let mut args = vec![
                "check",
                "tests/specs/MultiOverflow.tla",
                &cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ];
            args.extend_from_slice(flags);
            let out = run(&args);
            let v = json(&out);
            let at = format!("{cfg} {flags:?} {backend}");
            assert_eq!(v["cpu_backend"], backend, "{at}: {v}");
            assert_eq!(v["result"], result, "{at}: {v}");
            assert_eq!(out.status.code(), Some(code), "{at}: {v}");
            if let Some(a) = action {
                assert_eq!(v["error"]["action"], a, "{at}: {v}");
            }
            if flags == ["--continue"] {
                assert_eq!(counts(&v), (12, 60, 4), "{at}: {v}");
            }
            seen.push((backend, verdict(&v)));
        }
        let (_, rustc) = seen.last().expect("two backends");
        for (backend, v) in &seen {
            assert_eq!(v, rustc, "{cfg} {flags:?}: {backend} and rustc disagree");
        }
    }
}

/// A JSON report without what may differ between two runs of the same check: timings, rates,
/// memory and the table sized from it, the cache, the CPU backend, the name the runner gives
/// the model, and the bytes the liveness checks allocated, which depend on which worker's
/// pool each check drew from
fn comparable(mut v: Value) -> Value {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(m) => {
                m.retain(|k, _| {
                    !(k == "seconds"
                        || k.ends_with("_s")
                        || k.ends_with("per_s")
                        || k == "peak_rss"
                        || k == "timings"
                        || k == "cache"
                        || k == "cpu_backend")
                });
                m.values_mut().for_each(strip);
            }
            Value::Array(xs) => xs.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut v);
    if let Some(r) = v.get_mut("runner").and_then(Value::as_object_mut) {
        r.remove("spec");
        // the fingerprint table is sized from the memory free when the run starts
        if let Some(x) = r.get_mut("extra").and_then(Value::as_object_mut) {
            x.remove("slots");
            x.remove("auto");
            if let Some(l) = x.get_mut("liveness").and_then(Value::as_object_mut) {
                l.remove("array_bytes");
            }
        }
    }
    v
}

/// The liveness pass runs on every CPU backend, with no rustc for jit and c: each reaches the
/// same report as the rustc runner, field for field (lasso counterexamples and fairness
/// included), and TLC's verdict, on the regress liveness models (WF, SF, `~>`, `[]<>`, `<>[]`,
/// initial and `[][A]_v` conjuncts, ENABLED), a two-process lock under strong and weak
/// fairness, atoms that raise evaluation errors or leave TLC's integers in state, ENABLED and
/// step atoms, `[][A]_v` under a SYMMETRY, and the same models under `--skip-liveness`
#[test]
fn cpu_backends_agree_on_liveness() {
    let r = "specs/regress";
    let t = "tests/specs";
    let cases: Vec<(String, String, &[&str], &str, i32)> = [
        (r, "LiveCounter", "LiveCounter", &[][..], "ok", 0),
        (
            r,
            "LiveCounter",
            "LiveCounter",
            &["--skip-liveness"],
            "ok",
            0,
        ),
        (r, "LiveCounter", "LiveCounterUnfair", &[], "violation", 13),
        (
            r,
            "LiveCounter",
            "LiveCounterUnfair",
            &["--skip-liveness"],
            "ok",
            0,
        ),
        (
            r,
            "LiveCounter",
            "LiveCounterUnfairInf",
            &[],
            "violation",
            13,
        ),
        (
            r,
            "LiveCounter",
            "LiveCounterUnfairLeads",
            &[],
            "violation",
            13,
        ),
        (
            r,
            "LiveCounter",
            "LiveCounterStaysLow",
            &[],
            "violation",
            13,
        ),
        (
            r,
            "LiveCounter",
            "LiveCounterStaysLow",
            &["--no-trace"],
            "violation",
            13,
        ),
        (r, "LiveCounter", "LiveCounterAction", &[], "violation", 13),
        (r, "LiveCounter", "LiveCounterInit", &[], "violation", 13),
        (r, "LiveTerm", "LiveTerm", &[], "ok", 0),
        (r, "LiveTerm", "LiveTermEachDone", &[], "violation", 13),
        (r, "LiveLoop", "LiveLoop", &[], "violation", 13),
        (r, "LiveStrong", "LiveStrong", &[], "ok", 0),
        (r, "LiveStrong", "LiveWeak", &[], "violation", 13),
        (r, "LiveIdle", "LiveIdle", &[], "violation", 13),
        (r, "LiveReview", "LiveReviewFairOrder", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewInitOnly", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewImpliedStutter", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewImpliedError", &[], "error", 14),
        (
            r,
            "LiveReview",
            "LiveReviewAngleStutter",
            &[],
            "violation",
            13,
        ),
        (r, "LiveReview", "LiveReviewNamed", &[], "violation", 13),
        (r, "LiveReview", "LiveReviewAngle", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewEnabled", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewIf", &[], "ok", 0),
        (r, "LiveReview", "LiveReviewInitMany", &[], "violation", 13),
        (r, "LiveReview", "LiveReviewMixed", &[], "violation", 13),
        (
            r,
            "LiveReview",
            "LiveReviewActionFirst",
            &[],
            "violation",
            13,
        ),
        (r, "ParamStateLive", "ParamStateLive", &[], "ok", 0),
        (
            r,
            "ParamStateLive",
            "ParamStateLiveBack",
            &[],
            "violation",
            13,
        ),
        (r, "FairScope", "FairScope", &[], "ok", 0),
        (r, "FairScope", "FairScopeArgs", &[], "ok", 0),
        (r, "FairScope", "FairScopeOwn", &[], "violation", 13),
        // its atom raises on the initial state, where TLC exits 255 (TLC 2026.11.28)
        (r, "SearchOrder", "SearchOrderLiveFails", &[], "error", 255),
        // a step atom raises only the errors TLC's evaluation of A reaches
        (r, "LiveStepEval", "LiveStepEvalOr", &[], "ok", 0),
        (r, "LiveStepEval", "LiveStepEvalExists", &[], "ok", 0),
        (
            r,
            "LiveStepEval",
            "LiveStepEvalForall",
            &[],
            "violation",
            13,
        ),
        (r, "LiveStepEval", "LiveStepEvalFork", &[], "ok", 0),
        (r, "LiveStepEval", "LiveStepEvalReached", &[], "error", 255),
        (r, "LiveStepEval", "LiveStepEvalAction", &[], "ok", 0),
        (r, "LiveStepEval", "LiveStepEvalBox", &[], "ok", 0),
        (r, "LiveStepEvalArena", "LiveStepEvalArena", &[], "ok", 0),
        (
            r,
            "LiveStepEvalArena",
            "LiveStepEvalArenaAction",
            &[],
            "ok",
            0,
        ),
        (
            r,
            "LiveStepEvalArena",
            "LiveStepEvalArenaBox",
            &[],
            "error",
            255,
        ),
        // [A]_v in a temporal formula evaluates A first, on every edge, then v where A is false
        (r, "LiveBoxOrder", "LiveBoxOrderStutter", &[], "error", 255),
        (r, "LiveBoxOrder", "LiveBoxOrderSame", &[], "error", 255),
        (r, "LiveBoxOrder", "LiveBoxOrderConst", &[], "error", 255),
        (r, "LiveBoxOrder", "LiveBoxOrderLet", &[], "error", 255),
        (r, "LiveBoxOrder", "LiveBoxOrderSub", &[], "ok", 0),
        // ENABLED <<A>>_v over an interned set reaches an error past a stuttering member on the
        // initial state, where TLC exits 255
        (r, "InternEnabled", "InternEnabledBad", &[], "error", 255),
        // ENABLED <<A>>_v of an A that leaves a variable of v unassigned is TLC's error, on the
        // initial state, and at x = 1 for the CASE with no arm there, where TLC exits 255 too
        (
            r,
            "EnabledUnassigned",
            "EnabledUnassignedPlain",
            &[],
            "error",
            255,
        ),
        (
            r,
            "EnabledUnassigned",
            "EnabledUnassignedDom",
            &[],
            "error",
            255,
        ),
        (
            r,
            "EnabledUnassigned",
            "EnabledUnassignedLoop",
            &[],
            "error",
            255,
        ),
        (
            r,
            "EnabledUnassigned",
            "EnabledUnassignedCase",
            &[],
            "error",
            255,
        ),
        (
            r,
            "InternEnabled",
            "InternEnabledUnassigned",
            &[],
            "error",
            255,
        ),
        (
            r,
            "InternEnabled",
            "InternEnabledUnassignedPlain",
            &[],
            "error",
            255,
        ),
        (t, "MiniLock", "MiniLock", &[], "ok", 0),
        (t, "MiniLock", "MiniLockWeak", &[], "violation", 13),
        (t, "MiniLock", "MiniLockWeak", &["--skip-liveness"], "ok", 0),
        // its atom raises on the initial state, where TLC exits 255 (TLC 2026.11.28)
        (t, "LiveAtomErrors", "LiveAtomStateErr", &[], "error", 255),
        (
            t,
            "LiveAtomErrors",
            "LiveAtomStateOverflow",
            &[],
            "error",
            255,
        ),
        (t, "LiveAtomErrors", "LiveAtomFairErr", &[], "error", 255),
        (t, "LiveAtomErrors", "LiveAtomStepErr", &[], "error", 255),
        (
            t,
            "LiveAtomErrors",
            "LiveAtomStepOverflow",
            &[],
            "error",
            255,
        ),
        // TLC 2026.11.28 exits 75 for its core evaluator's error in a [][A]_v property
        (t, "LiveAtomErrors", "LiveAtomActionErr", &[], "error", 75),
        (
            t,
            "LiveAtomErrors",
            "LiveAtomActionErr",
            &["--skip-liveness"],
            "deadlock",
            11,
        ),
        (t, "SymOwner", "SymOwner", &[], "ok", 0),
        (t, "SymOwner", "SymOwnerStays", &[], "violation", 13),
        (t, "SymOwner", "SymOwnerOne", &[], "ok", 0),
    ]
    .into_iter()
    .map(|(dir, tla, cfg, flags, result, code)| {
        (
            format!("{dir}/{tla}.tla"),
            format!("{dir}/{cfg}.cfg"),
            flags,
            result,
            code,
        )
    })
    .collect();
    let mut lassos = 0;
    for (spec, cfg, flags, result, code) in &cases {
        let mut seen: Vec<(&str, Value)> = Vec::new();
        for backend in ["jit", "rustc"] {
            let mut args = vec![
                "check",
                spec,
                cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--threads",
                "4",
                "--json",
            ];
            args.extend_from_slice(flags);
            let out = run(&args);
            let v = json(&out);
            let at = format!("{cfg} {flags:?} {backend}");
            assert_eq!(v["cpu_backend"], backend, "{at}: {v}");
            assert_eq!(v["result"], *result, "{at}: {v}");
            assert_eq!(out.status.code(), Some(*code), "{at}: {v}");
            // no note says the check fell back or ran without its PROPERTIES
            assert!(
                !v["notes"].to_string().contains("rustc runner"),
                "{at}: {v}"
            );
            seen.push((backend, comparable(v)));
        }
        let (_, rustc) = seen.last().expect("two backends");
        for (backend, v) in &seen {
            assert_eq!(v, rustc, "{cfg} {flags:?}: {backend} and rustc disagree");
        }
        if !rustc["lasso_trace"].is_null() {
            lassos += 1;
        }
        if flags.contains(&"--skip-liveness") {
            assert!(
                rustc["notes"].to_string().contains("SAFETY ONLY"),
                "{cfg}: {rustc}"
            );
        }
    }
    // the temporal failures carry their lassos
    assert!(lassos >= 12, "{lassos} lasso traces");
}

/// PATH without the directories that hold cargo or rustc, as on a machine that installed
/// only warpspec's binaries
fn path_without_cargo() -> std::ffi::OsString {
    let exe = |dir: &Path, tool: &str| {
        dir.join(format!("{tool}{}", std::env::consts::EXE_SUFFIX))
            .is_file()
    };
    let kept: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .filter(|d| !exe(d, "cargo") && !exe(d, "rustc"))
        .collect();
    std::env::join_paths(kept).expect("a PATH")
}

/// With no cargo on PATH a check runs on the JIT, and a model only rustc can run stops with
/// what to install, rather than a cargo error
#[test]
fn checks_run_without_cargo_on_path() {
    let path = path_without_cargo();
    // a cache of its own, so no runner an earlier check built with cargo stands in
    let cache = tempfile::tempdir().expect("temp dir");
    let check = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args(args)
            .arg("--cache-dir")
            .arg(cache.path())
            .env("PATH", &path)
            .env_remove("WARPSPEC_CACHE_DIR")
            .env_remove("WARPSPEC_CPU_BACKEND")
            .current_dir(repo())
            .output()
            .expect("run warpspec")
    };
    for backend in ["auto", "jit"] {
        let out = check(&[
            "check",
            "specs/regress/ChooseOrderVar.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
        assert_eq!(counts(&v), (216, 494, 6), "{backend}: {v}");
        assert_eq!(v["cpu_backend"], "jit", "{backend}: {v}");
    }

    // the liveness pass runs on the JIT too, so a liveness check needs no cargo
    let out = check(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounterStaysLow.cfg",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(13), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(v["violation"]["property"], "StaysLow", "{v}");
    assert!(v["lasso_trace"]["cycle"].is_array(), "{v}");

    // auto never reaches for rustc: with tier 0 off, a model only the rustc runner runs
    // stops with why and how to ask for it
    let out = check(&WIDTH);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "generation", "{v}");
    let msg = v["error"]["message"].as_str().expect("a message");
    assert!(
        msg.contains("past the 512"),
        "says why the JIT refused it: {v}"
    );
    assert!(
        v["error"]["hint"]
            .as_str()
            .is_some_and(|h| h.contains("--cpu-backend rustc")),
        "{v}"
    );
    // asked for, the rustc runner needs cargo
    let out = check(&[&WIDTH[..], &["--cpu-backend", "rustc"]].concat());
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["result"], "stopped", "{v}");
    assert_eq!(v["error"]["kind"], "build", "{v}");
    let msg = v["error"]["message"].as_str().expect("a message");
    assert!(msg.contains("cargo is not on PATH"), "{v}");
    assert!(
        msg.contains("--cpu-backend rustc"),
        "says why rustc was needed: {v}"
    );
    assert!(
        v["error"]["hint"]
            .as_str()
            .is_some_and(|h| h.contains("rustup")),
        "{v}"
    );
    // --skip-liveness leaves a model the JIT runs
    let out = check(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        "--cpu",
        "--skip-liveness",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
}

/// A GPU simulation's trace replays its failing behavior on the CPU runner
/// (`gen-cpu-simulate --replay`), which the zero-rustc runner runs with no cargo on PATH:
/// the behavior it walks alone is the one the whole run reported, with the same trace
#[test]
fn simulation_replays_without_cargo_on_path() {
    let path = path_without_cargo();
    let cache = tempfile::tempdir().expect("temp dir");
    let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .args([
            "check",
            "tests/specs/Jugs.tla",
            "--simulate",
            "--seed",
            "3",
            "--cpu",
            "--json",
        ])
        .arg("--cache-dir")
        .arg(cache.path())
        .env("PATH", &path)
        .env_remove("WARPSPEC_CACHE_DIR")
        .env_remove("WARPSPEC_CPU_BACKEND")
        .current_dir(repo())
        .output()
        .expect("run warpspec");
    let run = json(&out);
    assert_eq!(out.status.code(), Some(12), "{run}");
    assert_eq!(run["cpu_backend"], "jit", "{run}");
    let failing = run["simulation"]["failing_trace"]
        .as_u64()
        .expect("a failing behavior");

    // the model and its CPU lowering, as a check that handed its model to the CPU lowers it
    let dir = tempfile::tempdir().expect("temp dir");
    let model = dir.path().join("model.rs");
    let lowered = gen_cmd()
        .arg(repo().join("tests/specs/Jugs.tla"))
        .arg(repo().join("tests/specs/Jugs.cfg"))
        .arg(&model)
        .arg("--emit-lir")
        .arg(dir.path().join("model.lir"))
        .output()
        .expect("run the generator");
    assert!(
        lowered.status.success(),
        "{}",
        String::from_utf8_lossy(&lowered.stderr)
    );
    let replay = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .arg("__runner")
        .arg("--model")
        .arg(&model)
        .arg("--description")
        .arg(dir.path().join("model.json"))
        .args(["--", "gen-cpu-simulate", "--installed", "--threads", "1"])
        .args(["--num-traces", "10000", "--depth", "100", "--seed", "3"])
        .args(["--replay", &failing.to_string()])
        .env("PATH", &path)
        .output()
        .expect("run the zero-rustc runner");
    let v: Value = serde_json::from_str(stdout(&replay).trim())
        .unwrap_or_else(|e| panic!("{e}: {}", stdout(&replay)));
    assert!(!replay.status.success(), "{v}");
    assert_eq!(v["simulation"]["failing_trace"], failing, "{v}");
    assert_eq!(v["trace"], run["trace"], "{v}");
}

/// `auto` hands a model the zero-rustc backend cannot lower to the tier-0 interpreter, and
/// with tier 0 off stops with why and a hint naming `--cpu-backend rustc`, the only choice
/// that compiles with rustc; an explicit `jit` refuses it with what to change; a bad variable
/// or the removed `c` backend is a usage error
#[test]
fn cpu_backend_choice_falls_back_or_refuses() {
    // a liveness check is the JIT's under auto, with no note
    let v = json(&run(&[
        "check",
        "specs/regress/LiveCounter.tla",
        "specs/regress/LiveCounter.cfg",
        "--cpu",
        "--json",
    ]));
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(v["result"], "ok", "{v}");
    assert!(!v["notes"].to_string().contains("zero-rustc"), "{v}");

    let wide = WIDTH;
    let out = run(&wide);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "generation", "{v}");
    assert!(
        v["error"]["message"].to_string().contains("zero-rustc"),
        "{v}"
    );
    assert!(
        v["error"]["hint"]
            .to_string()
            .contains("--cpu-backend rustc"),
        "{v}"
    );
    let v = json(&tier0(&wide).output().expect("run warpspec"));
    assert_eq!(v["cpu_backend"], "interp", "{v}");
    assert_eq!(v["result"], "ok", "{v}");
    let v = json(&run(&[&wide[..], &["--cpu-backend", "rustc"]].concat()));
    assert_eq!(v["cpu_backend"], "rustc", "{v}");
    assert!(!v["notes"].to_string().contains("zero-rustc"), "{v}");

    let out = run(&[&wide[..], &["--cpu-backend", "jit"]].concat());
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "usage", "{v}");
    let msg = v["error"]["message"].as_str().expect("a message");
    assert!(msg.contains("--cpu-backend jit"), "{v}");
    let hint = v["error"]["hint"].as_str().expect("a hint");
    assert!(hint.contains("--int-bits"), "{v}");

    // the C model library backend is gone: the flag names the backends left, and so does
    // the variable
    let out = run(&[&wide[..], &["--cpu-backend", "c"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains("invalid value 'c'")
            && err.contains("possible values: auto, jit, interp, rustc"),
        "{err}"
    );
    let out = warpspec(&wide)
        .env("WARPSPEC_CPU_BACKEND", "c")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("WARPSPEC_CPU_BACKEND=c names no CPU backend")),
        "{v}"
    );

    let out = warpspec(&wide)
        .env("WARPSPEC_CPU_BACKEND", "llvm")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("WARPSPEC_CPU_BACKEND=llvm")),
        "{v}"
    );
    // the variable picks the backend when the flag does not
    let out = warpspec(&[
        "check",
        "specs/regress/ChooseOrderVar.tla",
        "--cpu",
        "--json",
    ])
    .env("WARPSPEC_CPU_BACKEND", "rustc")
    .output()
    .expect("run warpspec");
    assert_eq!(json(&out)["cpu_backend"], "rustc");
}

/// A model that checks the states its CONSTRAINT prunes, as TLC does, runs on the Cranelift
/// JIT, which makes those checks: `auto` finds the violation only a pruned state shows and
/// prints its trace as the rustc runner does
#[test]
fn pruned_state_checks_run_on_the_jit() {
    let args = ["check", "specs/regress/TracePruned.tla", "--cpu", "--json"];
    // TLC: Inv is violated at x = 4, a successor Small prunes
    let out = run(&args);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    let rustc = run(&[&args[..], &["--cpu-backend", "rustc"]].concat());
    let r = json(&rustc);
    assert_eq!(rustc.status.code(), Some(12), "{r}");
    assert_eq!(v["trace"], r["trace"], "{v}\n{r}");
    let last = &v["trace"][2];
    assert_eq!(last["pruned"], true, "{v}");
    assert_eq!(last["tla"]["pair"], "{2, 4}", "{v}");
    assert_eq!(last["tla"]["r"], "[a |-> 4, b |-> \"hi\"]", "{v}");

    // a PROPERTY's state predicate, checked on the initial states the constraint prunes,
    // fails there as under the rustc runner
    let args = [
        "check",
        "specs/regress/PrunedStart.tla",
        "specs/regress/PrunedStartProp.cfg",
        "--cpu",
        "--json",
    ];
    let out = run(&[&args[..], &["--cpu-backend", "jit"]].concat());
    let v = json(&out);
    let rustc = run(&[&args[..], &["--cpu-backend", "rustc"]].concat());
    let r = json(&rustc);
    assert_eq!(out.status.code(), Some(13), "{v}");
    assert_eq!(rustc.status.code(), Some(13), "{r}");
    assert_eq!(v["violation"], r["violation"], "{v}\n{r}");
    assert_eq!(v["trace"], r["trace"], "{v}\n{r}");
}

/// The code Cranelift compiled is cached, so a second check maps it and compiles nothing;
/// the human report names the backend
#[test]
fn zero_rustc_backends_cache_their_model() {
    let dir = tempfile::tempdir().expect("temp dir");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos()
        % 1_000_000_000
        + 10;
    std::fs::write(
        dir.path().join("Up.tla"),
        "---- MODULE Up ----\nEXTENDS Naturals\nCONSTANT N\nVARIABLE x\n\
         Init == x = N\nNext == x < N + 5 /\\ x' = x + 1\nInv == x <= N + 5\n====\n",
    )
    .expect("write spec");
    std::fs::write(
        dir.path().join("Up.cfg"),
        format!(
            "CONSTANT N = {nonce}\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n"
        ),
    )
    .expect("write cfg");
    let spec = dir.path().join("Up.tla");
    let spec = spec.to_str().expect("utf-8 path");
    let args = ["check", spec, "--cpu", "--cpu-backend", "jit", "--json"];
    let cold = json(&run(&args));
    let warm = json(&run(&args));
    for v in [&cold, &warm] {
        assert_eq!(v["result"], "ok", "{v}");
        assert_eq!(counts(v), (6, 6, 6), "{v}");
        assert_eq!(v["cpu_backend"], "jit", "{v}");
    }
    assert_eq!(cold["cache"]["hit"], false, "{cold}");
    assert_eq!(warm["cache"]["hit"], true, "{warm}");
    // the hit is the code cache's: one compiled model there, which the warm check read
    let code: Vec<_> = std::fs::read_dir(cache_dir().join("v1/code"))
        .expect("the code cache")
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".wscode"))
        .collect();
    assert!(!code.is_empty(), "no .wscode file in the code cache");
    let human = run(&[
        "check",
        spec,
        "--cpu",
        "--cpu-backend",
        "jit",
        "--threads",
        "2",
    ]);
    assert!(
        stdout(&human).contains("on the CPU (2 threads) with the Cranelift JIT"),
        "{}",
        stdout(&human)
    );
}

/// A cached CPU lowering is used only as the generator hashed it: a description whose checks
/// were dropped, or a safety-only `model.lir` in place of the IR beside a description with
/// liveness checks, is lowered again rather than passing a property nothing checked, and the JIT refuses a
/// description whose liveness tables are not its model's however it is handed one
#[test]
fn a_cached_lowering_cannot_drop_a_liveness_check() {
    let cache = tempfile::tempdir().expect("temp dir");
    let check = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args([
                "check",
                "specs/regress/LiveCounter.tla",
                "specs/regress/LiveCounterStaysLow.cfg",
                "--cpu",
                "--cpu-backend",
                "jit",
                "--json",
            ])
            .args(flags)
            .arg("--cache-dir")
            .arg(cache.path())
            .env_remove("WARPSPEC_CACHE_DIR")
            .env_remove("WARPSPEC_CPU_BACKEND")
            .current_dir(repo())
            .output()
            .expect("run warpspec")
    };
    // v1/models/<key>/zero/<lowering>/, each with its model.json and model.lir
    let lowerings = || -> Vec<PathBuf> {
        std::fs::read_dir(cache.path().join("v1/models"))
            .expect("the cache's models")
            .filter_map(|m| std::fs::read_dir(m.ok()?.path().join("zero")).ok())
            .flatten()
            .filter_map(|l| Some(l.ok()?.path()))
            .filter(|d| d.join("model.json").is_file())
            .collect()
    };
    let checks = |dir: &Path| -> usize {
        let d: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.json")).expect("read the description"),
        )
        .expect("a description");
        d["liveness"]["lowered"]["checks"]
            .as_array()
            .map_or(0, Vec::len)
    };
    let violated = |out: &Output, what: &str| {
        let v = json(out);
        assert_eq!(out.status.code(), Some(13), "{what}: {v}");
        assert_eq!(v["result"], "violation", "{what}: {v}");
        assert!(!v["lasso_trace"].is_null(), "{what}: {v}");
    };

    violated(&check(&[]), "cold");
    let live = match &lowerings()[..] {
        [one] => one.clone(),
        all => panic!("one lowering: {all:?}"),
    };
    assert_eq!(checks(&live), 1, "StaysLow's check");

    // the description's checks dropped
    let desc = live.join("model.json");
    let mut d: Value =
        serde_json::from_str(&std::fs::read_to_string(&desc).expect("read")).expect("json");
    d["liveness"]["lowered"]["checks"] = Value::Array(Vec::new());
    std::fs::write(&desc, d.to_string()).expect("edit the description");
    violated(&check(&[]), "checks dropped");
    assert_eq!(checks(&live), 1, "lowered again");

    // the IR of the same spec's safety-only model beside the description with its check
    let out = check(&["--skip-liveness"]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let safety = lowerings()
        .into_iter()
        .find(|l| checks(l) == 0)
        .expect("the safety-only lowering");
    let ir = std::fs::read(live.join("model.lir")).expect("a liveness model has its IR");
    std::fs::copy(safety.join("model.lir"), live.join("model.lir")).expect("swap the IR");
    violated(&check(&[]), "safety-only IR");
    assert_eq!(
        std::fs::read(live.join("model.lir")).expect("the IR"),
        ir,
        "the stray IR is replaced by the model's own"
    );

    // past the cache, the JIT itself refuses a description whose tables are not the model's
    let edited = tempfile::tempdir().expect("temp dir");
    let desc = edited.path().join("model.json");
    let mut d: Value = serde_json::from_str(
        &std::fs::read_to_string(live.join("model.json")).expect("read the description"),
    )
    .expect("a description");
    d["liveness"]["lowered"]["checks"] = Value::Array(Vec::new());
    std::fs::write(&desc, d.to_string()).expect("write the description");
    let model = live
        .parent()
        .and_then(Path::parent)
        .expect("the model's directory")
        .join("model.rs");
    let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
        .env("WARPSPEC_TIER0", "off")
        .arg("__runner")
        .arg("--model")
        .arg(&model)
        .arg("--description")
        .arg(&desc)
        .args(["--", "gen-cpu-bfs", "--installed", "--threads", "1"])
        .output()
        .expect("run the runner");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains("the model's liveness atoms and its description's liveness tables disagree"),
        "{err}"
    );
}

/// Models of 70 words, past the 64 the model ABI's drivers and the GPU lowerings once took,
/// and of 512, the most they take, whose last word decides the violation, check on every CPU
/// backend and on Metal to TLC's verdict, counts and trace: the violation with its trace, and
/// the pass
#[test]
fn a_model_past_64_words_runs_on_every_backend_as_tlc() {
    // TLC: Inv violated with x[1] = 2 and x[last] = 1; and with no invariant 13 generated, 9
    // distinct, depth 5
    let cases = [
        ("WideTrace", "WideTrace", "violation", 12, None, 139),
        ("WideTrace", "WideTraceOk", "ok", 0, Some((9, 13, 5)), 139),
        ("WideMax", "WideMax", "violation", 12, None, 1023),
        ("WideMax", "WideMaxOk", "ok", 0, Some((9, 13, 5)), 1023),
    ];
    for (spec, cfg, result, code, want, last) in cases {
        let spec = format!("tests/specs/{spec}.tla");
        let spec = spec.as_str();
        let cfg = format!("tests/specs/{cfg}.cfg");
        let mut seen: Vec<(&str, Value)> = Vec::new();
        let mut backends: Vec<(&str, Vec<&str>)> = ["jit", "rustc"]
            .into_iter()
            .map(|b| (b, vec!["--cpu", "--cpu-backend", b, "--threads", "2"]))
            .collect();
        if cfg!(all(target_os = "macos", feature = "metal")) {
            backends.insert(0, ("metal", vec!["--gpu"]));
        }
        for (backend, flags) in backends {
            let out = run(&[
                &["check", spec, &cfg, "--int-bits", "32", "--json"][..],
                &flags,
            ]
            .concat());
            let v = json(&out);
            if backend == "metal" {
                assert_eq!(v["backend"], "metal", "{cfg}: {v}");
            } else {
                assert_eq!(v["cpu_backend"], backend, "{cfg} {backend}: {v}");
            }
            assert_eq!(v["result"], result, "{cfg} {backend}: {v}");
            assert_eq!(out.status.code(), Some(code), "{cfg} {backend}: {v}");
            // a run stopped by a violation reports no totals, as TLC's counts there follow its order
            if let Some(want) = want {
                assert_eq!(counts(&v), want, "{cfg} {backend}: TLC's counts: {v}");
            }
            seen.push((backend, verdict(&v)));
        }
        let (_, rustc) = seen.last().expect("every backend");
        for (backend, v) in &seen {
            assert_eq!(v, rustc, "{cfg}: {backend} and rustc disagree");
        }
        if result == "violation" {
            let trace = rustc["trace"].as_array().expect("a trace");
            let ends: Vec<(Value, Value)> = trace
                .iter()
                .map(|s| (s["vars"]["x"][0].clone(), s["vars"]["x"][last].clone()))
                .collect();
            let n = |a: i64, b: i64| (serde_json::json!(a), serde_json::json!(b));
            assert_eq!(ends, vec![n(0, 0), n(1, 0), n(2, 0), n(2, 1)], "{rustc}");
        }
    }
}

/// A 512-word model runs in `--compact` and `--compact --spill` without reserving gigabytes
/// for a tiny level's candidate buffer, matching TLC's 9 distinct, 13 generated, depth 5
#[test]
fn a_512_word_model_runs_in_compact_and_spill_modes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let spill = dir.path().join("spill");
    let spill = spill.to_str().expect("utf-8");
    for backend in ["jit", "rustc"] {
        for mode in [
            &["--compact", "16", "--slots", "128"][..],
            &[
                "--compact",
                "16",
                "--slots",
                "128",
                "--spill",
                spill,
                "--spill-ram",
                "64M",
            ],
        ] {
            let _ = std::fs::remove_dir_all(spill);
            let args = [
                &[
                    "check",
                    "tests/specs/WideMax.tla",
                    "tests/specs/WideMaxOk.cfg",
                    "--int-bits",
                    "32",
                    "--cpu",
                    "--cpu-backend",
                    backend,
                    "--threads",
                    "1",
                    "--json",
                ][..],
                mode,
            ]
            .concat();
            let out = run(&args);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(0), "{backend} {mode:?}: {v}");
            assert_eq!(v["cpu_backend"], backend, "{backend} {mode:?}: {v}");
            assert_eq!(counts(&v), (9, 13, 5), "{backend} {mode:?}: {v}");
        }
    }
}

/// A model wider than the 512 words the model ABI's drivers take goes to the tier-0
/// interpreter under `auto`, never to rustc, which only `--cpu-backend rustc` runs; an
/// explicit `--cpu-backend jit` refuses it before compiling anything
#[test]
fn a_model_past_the_abi_width_goes_to_the_interpreter() {
    let args = WIDTH;
    let out = tier0(&args)
        .env("WARPSPEC_TIER0_MAX_STATES", "1")
        .output()
        .expect("run warpspec");
    let v = json(&out);
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(counts(&v), (3, 3, 3), "TLC's counts: {v}");
    assert_eq!(v["cpu_backend"], "interp", "{v}");
    assert_eq!(v["tier0"]["outcome"], "fallback", "{v}");
    assert!(v["notes"].to_string().contains("past the 512"), "{v}");
    let v = json(&run(&[&args[..], &["--cpu-backend", "rustc"]].concat()));
    assert_eq!(counts(&v), (3, 3, 3), "TLC's counts: {v}");
    assert_eq!(v["cpu_backend"], "rustc", "{v}");
    let out = run(&[&args[..], &["--cpu-backend", "jit"]].concat());
    let v = json(&out);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("past the 512")),
        "{v}"
    );
}

/// The JIT loads the IR the generator wrote (`--emit-lir`) instead of lowering the Rust model
/// again, and lowers the model itself, to the same counts, when the file is of another
/// build's IR, was lowered from other generated Rust, or is not IR at all
#[test]
fn the_jit_runs_the_generators_ir_or_lowers_the_model_itself() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cache = dir.path().join("cache");
    let check = || {
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .args([
                "check",
                "specs/regress/ChooseOrderVar.tla",
                "--cpu",
                "--cpu-backend",
                "jit",
                "--json",
            ])
            .arg("--cache-dir")
            .arg(&cache)
            .env_remove("WARPSPEC_CACHE_DIR")
            .current_dir(repo())
            .output()
            .expect("run warpspec");
        (out.status.code(), json(&out))
    };
    let (code, v) = check();
    assert_eq!((code, counts(&v)), (Some(0), (216, 494, 6)), "{v}");
    assert_eq!(v["cpu_backend"], "jit", "{v}");
    let model_dir = Path::new(v["cache"]["dir"].as_str().expect("a model dir")).to_path_buf();
    let lowering = std::fs::read_dir(model_dir.join("zero"))
        .expect("the lowering")
        .next()
        .expect("one lowering")
        .expect("a directory entry")
        .path();
    let lir = lowering.join("model.lir");
    let ir: Value =
        serde_json::from_str(&std::fs::read_to_string(&lir).expect("the generator's IR"))
            .expect("the IR is JSON");
    assert!(
        ir["funcs"].as_array().is_some_and(|f| !f.is_empty()),
        "{ir}"
    );

    // the cache hashes the IR with the lowering, so an edited file is regenerated, never run
    std::fs::write(&lir, "not the IR").expect("write the IR");
    let (code, v) = check();
    assert_eq!((code, counts(&v)), (Some(0), (216, 494, 6)), "{v}");
    assert_eq!(v["cache"]["inputs_hit"], false, "{v}");
    std::fs::write(&lir, ir.to_string()).expect("restore the IR");

    // the runner, given the files directly, compiles what the IR file holds, so IR with no
    // functions fails; another build's IR, IR lowered from other generated Rust (the broken
    // IR, which would fail if the JIT ran it), and a file that is not IR leave the JIT to
    // lower the model
    let model = model_dir.join("model.rs");
    let files = tempfile::tempdir().expect("temp dir");
    std::fs::copy(lowering.join("model.json"), files.path().join("model.json"))
        .expect("copy the description");
    let runner = |text: &str| {
        std::fs::write(files.path().join("model.lir"), text).expect("write the IR");
        let out = Command::new(env!("CARGO_BIN_EXE_warpspec"))
            .env("WARPSPEC_TIER0", "off")
            .arg("__runner")
            .arg("--model")
            .arg(&model)
            .arg("--description")
            .arg(files.path().join("model.json"))
            .args(["--", "gen-cpu-bfs", "--installed", "--threads", "1"])
            .output()
            .expect("run the runner");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned()
                + &String::from_utf8_lossy(&out.stderr),
        )
    };
    let (code, out) = runner(&ir.to_string());
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("\"distinct\":216"), "{out}");
    let mut empty = ir.clone();
    empty["funcs"] = Value::Array(Vec::new());
    let (code, out) = runner(&empty.to_string());
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("successors"), "{out}");
    let mut other = ir.clone();
    other["format"] = Value::String("0000000000000000".into());
    let mut foreign = empty.clone();
    foreign["source"] = Value::String("0".repeat(64));
    for text in [
        other.to_string(),
        foreign.to_string(),
        "not the IR".to_string(),
    ] {
        let (code, out) = runner(&text);
        assert_eq!(code, Some(0), "{out}");
        assert!(out.contains("\"distinct\":216"), "{out}");
    }
}

/// Copies the checkpoint directory `from` to a fresh `to`, so each recovery resumes the same
/// save
fn copy_checkpoint(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).expect("checkpoint copy");
    for e in std::fs::read_dir(from).expect("checkpoint dir").flatten() {
        let dst = to.join(e.file_name());
        if e.file_type().expect("file type").is_dir() {
            copy_checkpoint(&e.path(), &dst);
        } else {
            std::fs::copy(e.path(), dst).expect("copy checkpoint file");
        }
    }
}

/// Checkpoints saved by master (6c8d40c5) before Init's order was recorded (`INIT_AT`) and
/// before the manifest counted the initial states resume here to TLC's counts, under each CPU
/// backend. `RecoverLine`'s model gained only an empty `INIT_AT`, and `GapLine`'s only places
/// that skip the initial state its CONSTRAINT prunes, which fails nothing: its identity leaves
/// out both
#[test]
fn a_checkpoint_master_saved_resumes() {
    let dir = fresh_dir("checkpoint-master");
    std::fs::create_dir_all(&dir).expect("dir");
    // the spec, the saved source hash, and TLC's (distinct, generated, depth)
    let cases = [
        ("RecoverLine", "c48517939f1742c6", (21, 22, 21)),
        ("GapLine", "b7f478664f091d22", (20, 22, 20)),
    ];
    for (name, hash, want) in cases {
        let saved = repo().join("tests/specs/master-checkpoint").join(name);
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(saved.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        assert_eq!(manifest["identity"]["source_hash"], hash, "{name}");
        assert!(
            manifest["totals"].get("init").is_none(),
            "{name}: {manifest}"
        );
        let (spec, cfg) = (
            format!("tests/specs/{name}.tla"),
            format!("tests/specs/{name}.cfg"),
        );
        for backend in ["jit", "rustc"] {
            let copy = dir.join(format!("{name}-{backend}"));
            copy_checkpoint(&saved, &copy);
            let out = run(&[
                "check",
                &spec,
                &cfg,
                "--cpu",
                "--cpu-backend",
                backend,
                "--threads",
                "1",
                "--slots",
                "128",
                "--recover",
                copy.to_str().expect("utf-8 path"),
                "--json",
            ]);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(0), "{name} {backend}: {v}");
            assert_eq!(counts(&v), want, "{name} {backend}: {v}");
            assert_eq!(
                v["checkpoint"]["recovered_depth"], 5,
                "{name} {backend}: {v}"
            );
        }
    }
}

/// A checkpoint names the generated model, not how it was compiled: one saved under jit or
/// rustc resumes under each of them and under auto to the uninterrupted run's counts. The
/// model is 17 words, which the model ABI's drivers pad to 20 and rustc's runner does not,
/// and the rustc runner's manifest orders its keys as the zero-rustc runner's does not
#[test]
fn checkpoints_resume_under_every_cpu_backend() {
    let dir = fresh_dir("checkpoint-backends");
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(
        dir.join("Wide17.tla"),
        "---- MODULE Wide17 ----\nEXTENDS Naturals\nVARIABLE x\n\
         Init == x = [i \\in 1..34 |-> 0]\n\
         Next == \\E i \\in 1..3 : x[i] < 2 /\\ x' = [x EXCEPT ![i] = @ + 1]\n====\n",
    )
    .expect("write spec");
    std::fs::write(
        dir.join("Wide17.cfg"),
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
    )
    .expect("write cfg");
    let spec = dir.join("Wide17.tla");
    let spec = spec.to_str().expect("utf-8 path");
    let check = |backend: &str, flag: &str, ckpt: &Path| -> Command {
        warpspec(&[
            "check",
            spec,
            "--cpu",
            "--int-bits",
            "32",
            "--cpu-backend",
            backend,
            flag,
            ckpt.to_str().expect("utf-8 path"),
            "--json",
        ])
    };
    for saved in ["jit", "rustc"] {
        let ckpt = dir.join(format!("saved-{saved}"));
        let out = check(saved, "--checkpoint", &ckpt)
            .env("TLAGPU_PAUSE_AT_DEPTH", "3")
            .output()
            .expect("run warpspec");
        let v = json(&out);
        assert_eq!(v["result"], "paused", "{saved}: {v}");
        assert_eq!(v["cpu_backend"], saved, "{v}");
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(ckpt.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        assert_eq!(
            manifest["identity"]["state_words"], 17,
            "{saved}: {manifest}"
        );
        for (resume, runs) in [("auto", "jit"), ("jit", "jit"), ("rustc", "rustc")] {
            let copy = dir.join(format!("{saved}-to-{resume}"));
            copy_checkpoint(&ckpt, &copy);
            let out = check(resume, "--recover", &copy)
                .output()
                .expect("run warpspec");
            let v = json(&out);
            assert_eq!(out.status.code(), Some(0), "{saved} -> {resume}: {v}");
            assert_eq!(v["cpu_backend"], runs, "{saved} -> {resume}: {v}");
            assert_eq!(counts(&v), (27, 55, 7), "{saved} -> {resume}: {v}");
            assert_eq!(
                v["checkpoint"]["recovered_depth"], 3,
                "{saved} -> {resume}: {v}"
            );
        }
    }
}

/// A checkpoint the previous generator saved (origin/master at 3b56af78, generator contract 7,
/// before the standard-module flag of the `fault` code) resumes under this one, whose model
/// differs from it only in that flag, to the uninterrupted run's counts on every CPU backend
#[test]
fn a_checkpoint_from_before_the_fault_flags_resumes() {
    let dir = fresh_dir("checkpoint-v021");
    std::fs::create_dir_all(&dir).expect("dir");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/specs/CheckpointV021");
    let spec = fixture.join("Wide17.tla");
    let spec = spec.to_str().expect("utf-8 path");
    for backend in ["jit", "rustc"] {
        let copy = dir.join(format!("to-{backend}"));
        copy_checkpoint(&fixture.join("saved"), &copy);
        let out = warpspec(&[
            "check",
            spec,
            "--cpu",
            "--int-bits",
            "32",
            "--cpu-backend",
            backend,
            "--recover",
            copy.to_str().expect("utf-8 path"),
            "--json",
        ])
        .output()
        .expect("run warpspec");
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
        assert_eq!(counts(&v), (27, 55, 7), "{backend}: {v}");
        assert_eq!(v["checkpoint"]["recovered_depth"], 3, "{backend}: {v}");
    }
}

/// The default CPU backend runs every mode on the Cranelift JIT when it can lower the model, so
/// no flag quietly builds the rustc runner with cargo
#[test]
fn auto_runs_every_mode_without_cargo() {
    let dir = tempfile::tempdir_in(target()).expect("temp dir");
    let d = |f: &str| dir.path().join(f).to_string_lossy().into_owned();
    let (dot, ck) = (d("a.dot"), d("ck"));
    let sym = "specs/regress/SymConstraint.tla";
    let live = "specs/regress/LiveCounter.tla";
    let cases: [(&str, Vec<&str>); 12] = [
        ("safety", vec![sym]),
        ("liveness", vec![live]),
        (
            "symmetric liveness",
            vec!["specs/regress/SymLive.tla", "specs/regress/SymLiveLive.cfg"],
        ),
        ("simulate", vec![sym, "--simulate", "--depth", "20"]),
        ("coverage", vec![sym, "--coverage"]),
        ("dump-dot", vec![sym, "--dump-dot", &dot]),
        ("int-bits", vec![sym, "--int-bits", "32"]),
        ("dfid", vec![sym, "--dfid", "5"]),
        ("checkpoint", vec![sym, "--checkpoint", &ck]),
        ("continue", vec![sym, "--continue"]),
        ("skip-liveness", vec![live, "--skip-liveness"]),
        ("PrintT", vec!["specs/regress/RuntimePrintPruned.tla"]),
    ];
    for (what, args) in cases {
        let out = run(&[
            &["check"][..],
            &args,
            &["--cpu", "--cpu-backend", "auto", "--json"],
        ]
        .concat());
        let v = json(&out);
        assert_eq!(v["cpu_backend"], "jit", "{what}: {v}");
    }
}

/// A pruned state's sequence of variable-domain maps prints as TLC prints it (`java tlc2.TLC
/// -workers 1`) on both CPU backends, where the JIT once printed no trace at all
#[test]
fn a_pruned_sequence_of_maps_prints_in_its_trace() {
    for backend in ["jit", "rustc"] {
        let out = run(&[
            "check",
            "tests/specs/PrunedSeqMaps.tla",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        let states: Vec<&str> = v["trace"]
            .as_array()
            .unwrap_or_else(|| panic!("{backend}: a trace: {v}"))
            .iter()
            .map(|t| t["tla"]["s"].as_str().expect("s"))
            .collect();
        assert_eq!(
            states,
            ["<<>>", "<<[a |-> 0]>>", "<<[a |-> 0], [a |-> 1, b |-> 1]>>"],
            "{backend}: {v}"
        );
        assert_eq!(v["trace"][2]["pruned"], true, "{backend}: {v}");
    }
}

/// TLCGet, TLCSet, Print and PrintT run as the CPU explores states, printing what TLC prints
/// (`java tlc2.TLC -workers 1` on each fixture) in its order and with its counts
mod runtime_builtins {
    use super::*;

    const BACKENDS: [&str; 2] = ["rustc", "jit"];

    /// A fixture, its distinct, generated and depth counts, and what it prints
    type Case = (&'static str, (u64, u64, u64), &'static [&'static str]);

    fn check(spec: &str, extra: &[&str]) -> (Output, Value) {
        let path = format!("specs/regress/{spec}.tla");
        let out = run(&[&["check", path.as_str(), "--json"][..], extra].concat());
        let v = json(&out);
        (out, v)
    }

    fn prints(v: &Value) -> Vec<&str> {
        v["prints"]
            .as_array()
            .expect("prints")
            .iter()
            .map(|p| p.as_str().expect("a printed line"))
            .collect()
    }

    /// What TLC prints for RuntimePrint: a line per print, and the 30-element tuple wrapped
    /// at 80 columns as TLC's pretty printer wraps it
    fn runtime_print_tlc() -> Vec<String> {
        let mut want = Vec::new();
        for x in 0..2 {
            want.push("\"pre\"".to_string());
            want.push(format!(
                "<<\"A\", {x}, {{{x}, 7}}, [a |-> {x}, b |-> \"s\"]>>"
            ));
            want.push(format!("{}  \"val\"", x + 1));
            want.push("<< 1000,".to_string());
            want.extend((2..30).map(|i| format!("   {},", i * 1000)));
            want.push("   30000 >>".to_string());
        }
        want.push("\"pre\"".to_string());
        want
    }

    #[test]
    fn prints_and_counts_match_tlc_on_every_cpu_backend() {
        let level = [
            "<<\"init\", 0>>",
            "<<\"con\", 0, 1>>",
            "<<\"inv\", 0, 1>>",
            "<<\"next\", 0, 1>>",
            "<<\"con\", 1, 2>>",
            "<<\"inv\", 1, 2>>",
            "<<\"next\", 1, 2>>",
            "<<\"con\", 2, 3>>",
            "<<\"inv\", 2, 3>>",
            "<<\"next\", 2, 3>>",
            "<<\"con\", 3, 4>>",
            "<<\"inv\", 3, 4>>",
        ];
        let print = runtime_print_tlc();
        let registers = ["<<0, 10>>", "<<1, 11>>", "<<2, 13>>"];
        for backend in BACKENDS {
            let one = ["--cpu", "--cpu-backend", backend, "--threads", "1"];
            let (_, v) = check("RuntimeLevel", &one);
            assert_eq!(v["result"], "ok", "{backend}: {v}");
            assert_eq!(counts(&v), (3, 4, 3), "{backend}: {v}");
            assert_eq!(prints(&v), level, "{backend}");

            let (_, v) = check("RuntimePrint", &one);
            assert_eq!(counts(&v), (3, 3, 3), "{backend}: {v}");
            assert_eq!(prints(&v), print, "{backend}");

            // TLCSet keeps the search on one worker however many threads it is given
            let (_, v) = check("RuntimeRegisters", &["--cpu", "--cpu-backend", backend]);
            assert_eq!(counts(&v), (4, 4, 4), "{backend}: {v}");
            assert_eq!(prints(&v), registers, "{backend}");
            assert_eq!(v["threads"], 1, "{backend}: {v}");
            assert!(
                v["notes"]
                    .to_string()
                    .contains("the search runs on one worker"),
                "{backend}: {v}"
            );
        }
    }

    /// A successor is checked against the registers as Next leaves them when it generates it,
    /// even when the auto-sized table, at 4,096 slots, has no room for it yet: Fan sets
    /// register 0 to `x` before building `x`'s successors, and a later state's TLCSet must not
    /// pass the violation at `x = 600, y = 1` (TLC: exit 12 there)
    #[test]
    fn a_successor_is_checked_with_the_registers_it_was_generated_under() {
        let spec = "tests/specs/RuntimeChunks.tla";
        for backend in BACKENDS {
            for sizing in [&[][..], &["--slots", "1048576"][..]] {
                let args = [
                    &["check", spec, "--cpu", "--json", "--cpu-backend", backend][..],
                    sizing,
                ]
                .concat();
                let out = run(&args);
                let v = json(&out);
                assert_eq!(out.status.code(), Some(12), "{backend} {sizing:?}: {v}");
                assert_eq!(v["result"], "violation", "{backend} {sizing:?}: {v}");
                let trace = v["trace"].as_array().expect("a trace");
                let last = &trace.last().expect("a state")["vars"];
                assert_eq!(
                    (&last["x"], &last["y"]),
                    (&serde_json::json!(600), &serde_json::json!(1)),
                    "{backend} {sizing:?}: {v}"
                );
            }
        }
    }

    /// Each successor's CONSTRAINT and invariant prints come as Next generates it, and a
    /// successor the CONSTRAINT prunes is still checked, on the model ABI's backends too
    #[test]
    fn print_order_follows_tlc_on_every_cpu_backend() {
        let tlc = [
            "<<\"con\", 0>>",
            "<<\"inv\", 0>>",
            "<<\"A\", 0>>",
            "<<\"con\", 1>>",
            "<<\"inv\", 1>>",
            "<<\"B\", 0>>",
            "<<\"con\", 2>>",
            "<<\"inv\", 2>>",
            "<<\"A\", 1>>",
            "<<\"con\", 2>>",
            "<<\"B\", 1>>",
            "<<\"con\", 3>>",
            "<<\"inv\", 3>>",
            "<<\"A\", 2>>",
            "<<\"B\", 2>>",
        ];
        for backend in BACKENDS {
            let one = ["--cpu", "--cpu-backend", backend, "--threads", "1"];
            let (_, v) = check("RuntimePrintOrder", &one);
            assert_eq!(counts(&v), (3, 5, 2), "{backend}: {v}");
            assert_eq!(prints(&v), tlc, "{backend}");
        }
    }

    /// A runtime interval's bounds are evaluated once per membership test, so `Print` in a
    /// bound prints once per state, as TLC prints it
    #[test]
    fn interval_bounds_print_once_on_every_cpu_backend() {
        let tlc = ["\"lower\"  0", "\"lower\"  1", "\"lower\"  2"];
        for backend in BACKENDS {
            let one = ["--cpu", "--cpu-backend", backend, "--threads", "1"];
            let (_, v) = check("RuntimeIntervalPrint", &one);
            assert_eq!(v["result"], "ok", "{backend}: {v}");
            assert_eq!(counts(&v), (3, 3, 3), "{backend}: {v}");
            assert_eq!(prints(&v), tlc, "{backend}");
        }
    }

    /// EWD998ChanID's bound, `TLCGet("level") < 8`, fails at the 8th state of the behavior as
    /// an INVARIANT, with TLC's trace, and bounds the search as a CONSTRAINT
    #[test]
    fn a_level_bound_fails_or_prunes_where_tlcs_does() {
        for backend in BACKENDS {
            let (out, v) = check("RuntimeLevelBound", &["--cpu", "--cpu-backend", backend]);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
            let trace = v["trace"].as_array().expect("trace");
            assert_eq!(trace.len(), 8, "{backend}: {v}");
            assert_eq!(
                (&trace[7]["vars"]["tok"], &trace[7]["vars"]["round"]),
                (&1.into(), &2.into()),
                "{backend}: {v}"
            );
            // TLC (2026.11.28) stops at 8 generated, 8 distinct, 0 queued, depth 8, which the
            // search placing the stop finds again from level 0, not the level the first left
            let at = &v["runner"]["stopped_bfs"];
            let totals = (
                &at["generated"],
                &at["distinct"],
                &at["queue"],
                &at["depth"],
            );
            assert_eq!(
                totals,
                (&8.into(), &8.into(), &0.into(), &8.into()),
                "{backend}: {v}"
            );

            let cfg = "specs/regress/RuntimeLevelBoundCon.cfg";
            let (_, v) = check(
                "RuntimeLevelBound",
                &[cfg, "--cpu", "--cpu-backend", backend],
            );
            assert_eq!(v["result"], "ok", "{backend}: {v}");
            assert_eq!(counts(&v), (7, 8, 7), "{backend}: {v}");
        }
    }

    /// Registers and the level read as TLC reads them: an IF whose THEN arm writes the register
    /// it tests takes one arm, an action whose guard fails writes nothing, a primed level is
    /// the successor's, and Init's writes reach each initial state's CONSTRAINT as TLC checks it
    #[test]
    fn registers_and_levels_read_as_tlcs_do() {
        // the spec, its distinct, generated and depth, and what TLC prints
        let cases: [Case; 3] = [
            (
                "RuntimeRegisterIf",
                (4, 4, 4),
                &["<<0, 0>>", "<<1, 1>>", "<<3, 0>>", "<<4, 1>>"],
            ),
            (
                "RuntimeLevelPrimed",
                (4, 4, 4),
                &["<<0, 0>>", "<<1, 21>>", "<<2, 32>>", "<<3, 43>>"],
            ),
            (
                "RuntimeInitRegister",
                (3, 6, 1),
                &[
                    "<<\"con\", 0, 0>>",
                    "<<\"con\", 1, 1>>",
                    "<<\"con\", 2, 2>>",
                    "<<\"con\", 0, 2>>",
                    "<<\"con\", 1, 2>>",
                    "<<\"con\", 2, 2>>",
                ],
            ),
        ];
        for backend in BACKENDS {
            for (spec, want, printed) in cases {
                let (_, v) = check(spec, &["--cpu", "--cpu-backend", backend]);
                assert_eq!(v["result"], "ok", "{spec} {backend}: {v}");
                assert_eq!(counts(&v), want, "{spec} {backend}: {v}");
                assert_eq!(prints(&v), printed, "{spec} {backend}");
            }
        }
    }

    /// An invariant on a register each expansion adds to fails at the state TLC checks after
    /// the third expansion, and the trace, rebuilt by exploring again, leads to that state
    #[test]
    fn a_register_failure_traces_to_the_state_tlc_fails() {
        for backend in BACKENDS {
            let (out, v) = check("RuntimeRegisterTrace", &["--cpu", "--cpu-backend", backend]);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
            let steps: Vec<(&str, u64)> = v["trace"]
                .as_array()
                .expect("trace")
                .iter()
                .map(|t| {
                    (
                        t["action"].as_str().expect("action"),
                        t["vars"]["x"].as_u64().expect("x"),
                    )
                })
                .collect();
            assert_eq!(
                steps,
                [("Initial predicate", 0), ("B", 2), ("B", 4)],
                "{backend}: {v}"
            );
        }
    }

    /// A model only whose Init calls TLCSet still writes the registers: the generator keeps it
    /// off the GPU, it runs on one worker, and the searches that would check it out of TLC's
    /// order, or resume it without its registers, refuse it
    #[test]
    fn an_init_only_tlcset_still_marks_a_register_writer() {
        let (out, v) = check("RuntimeInitSet", &["--cpu", "--threads", "4"]);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(counts(&v), (3, 3, 3), "{v}");
        assert_eq!(v["threads"], 1, "{v}");

        let dir = tempfile::tempdir().expect("temp dir");
        let ck = dir.path().join("ck");
        let ck = ck.to_str().expect("utf-8 path");
        for (extra, want) in [
            (&["--compact", "4096"][..], "--compact and --spill"),
            (&["--dfid", "10"][..], "--dfid"),
            (&["--recover", ck][..], "cannot resume from one"),
        ] {
            let (out, v) = check("RuntimeInitSet", &[&["--cpu"][..], extra].concat());
            assert_eq!(out.status.code(), Some(1), "{extra:?}: {v}");
            let msg = v["error"]["message"].as_str().expect("message");
            assert!(msg.contains(want), "{extra:?}: {v}");
        }

        let gpu = dir.path().join("gpu.json");
        let out = gen_cmd()
            .arg(repo().join("specs/regress/RuntimeInitSet.tla"))
            .arg(repo().join("specs/regress/RuntimeInitSet.cfg"))
            .arg(dir.path().join("model.rs"))
            .arg("--gpu-eligibility")
            .arg(&gpu)
            .output()
            .expect("run tla-gpu-gen");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: Value =
            serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON");
        let got: Vec<(&str, u64, u64)> = v["blockers"]
            .as_array()
            .expect("blockers")
            .iter()
            .map(|b| {
                (
                    b["subject"]["name"].as_str().expect("name"),
                    b["location"]["line"].as_u64().expect("line"),
                    b["location"]["column"].as_u64().expect("column"),
                )
            })
            .collect();
        assert_eq!(got, [("TLCSet", 6, 18), ("TLCGet(i)", 8, 8)], "{v}");
    }

    /// A register an ASSUME sets is where Init and the search start from, and reading it
    /// alone keeps every worker
    #[test]
    fn an_assume_seeds_the_registers_the_search_reads() {
        for backend in BACKENDS {
            let (_, v) = check(
                "RuntimeAssumeRegister",
                &["--cpu", "--cpu-backend", backend, "--threads", "2"],
            );
            assert_eq!(v["result"], "ok", "{backend}: {v}");
            assert_eq!(counts(&v), (3, 3, 3), "{backend}: {v}");
            assert_eq!(prints(&v), ["<<5, 5>>", "<<6, 5>>"], "{backend}");
            assert_eq!(v["threads"], 2, "{backend}: {v}");
        }
    }

    /// A definition at constant level prints once, when TLC computes it at startup, though
    /// an invariant, a constraint and Next read it on every state
    #[test]
    fn a_constant_definition_prints_once_at_startup() {
        for backend in BACKENDS {
            let (_, v) = check("RuntimeConstPrint", &["--cpu", "--cpu-backend", backend]);
            assert_eq!(v["result"], "ok", "{backend}: {v}");
            assert_eq!(counts(&v), (3, 3, 3), "{backend}: {v}");
            assert_eq!(
                prints(&v),
                [
                    "\"c\"  2",
                    "\"p\"",
                    "<<\"inv\", 2>>",
                    "\"con\"",
                    "<<\"d\", 0>>  0",
                    "<<\"d\", 1>>  1"
                ],
                "{backend}"
            );
        }
    }

    /// The steps of a trace, as (action, x)
    fn steps(v: &Value) -> Vec<(&str, u64)> {
        v["trace"]
            .as_array()
            .expect("trace")
            .iter()
            .map(|t| {
                let action = t["action"].as_str().expect("action");
                (action, t["vars"]["x"].as_u64().expect("x"))
            })
            .collect()
    }

    /// An effect runs only where TLC evaluates it: a CONSTRAINT's TLCSet or register read
    /// after a false conjunct does not, and a TLCSet before a FALSE guard, in Init or an
    /// action, does
    #[test]
    fn effects_follow_tlcs_short_circuits() {
        let cases: [Case; 6] = [
            (
                "RuntimeConstraintGuard",
                (3, 5, 3),
                &[
                    "<<\"next\", 0, 0>>",
                    "<<\"next\", 0, 2>>",
                    "<<\"next\", 2, 2>>",
                    "<<\"next\", 2, 4>>",
                ],
            ),
            (
                "RuntimeEffectBeforeFalse",
                (3, 3, 3),
                &["<<0, 1>>", "<<1, 1>>"],
            ),
            ("RuntimeFalseBranchWrite", (2, 2, 2), &[]),
            ("RuntimeConstraintOrder", (4, 4, 4), &[]),
            ("RuntimeConstraintRead", (1, 2, 1), &[]),
            ("RuntimeInitFalseWrite", (3, 4, 3), &[]),
        ];
        for backend in BACKENDS {
            for (spec, want, printed) in cases {
                let (_, v) = check(spec, &["--cpu", "--cpu-backend", backend]);
                assert_eq!(v["result"], "ok", "{spec} {backend}: {v}");
                assert_eq!(counts(&v), want, "{spec} {backend}: {v}");
                assert_eq!(prints(&v), printed, "{spec} {backend}");
            }
        }
    }

    /// The search stops at the first violation, as TLC's does, so nothing after it prints;
    /// an error in Next prints its line once, not again as its action is named; and a trace
    /// step a sibling's register write enables is named as TLC names it
    #[test]
    fn a_failure_prints_and_traces_as_tlcs_does() {
        for backend in BACKENDS {
            let args = ["--cpu", "--cpu-backend", backend, "--threads", "1"];
            let (out, v) = check("RuntimeStopAtViolation", &args);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(
                prints(&v),
                ["<<\"inv\", 0>>", "<<\"inv\", 10>>", "<<\"inv\", 1>>"],
                "{backend}"
            );
            assert_eq!(
                steps(&v),
                [("Initial predicate", 0), ("A", 1)],
                "{backend}: {v}"
            );

            let (out, v) = check("RuntimeFirstViolation", &args);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "IB", "{backend}: {v}");
            assert!(prints(&v).is_empty(), "{backend}: {v}");
            assert_eq!(
                steps(&v),
                [("Initial predicate", 0), ("A", 1)],
                "{backend}: {v}"
            );

            // a deadlock later in the level the violation stopped is never reached
            let (out, v) = check("RuntimeViolationFirst", &args);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
            assert_eq!(prints(&v), ["<<\"next\", 0>>"], "{backend}");
            assert_eq!(
                steps(&v),
                [("Initial predicate", 0), ("Next", 2)],
                "{backend}: {v}"
            );

            let (out, v) = check("RuntimeErrorPrint", &args);
            assert_eq!(out.status.code(), Some(14), "{backend}: {v}");
            assert_eq!(prints(&v), ["<<\"n\", 0>>", "<<\"n\", 1>>"], "{backend}");

            // naming the failing action reads TLCGet("level") at the failing state's level
            let (out, v) = check("RuntimeErrorLevel", &args);
            assert_eq!(out.status.code(), Some(14), "{backend}: {v}");
            assert_eq!(
                steps(&v),
                [("Initial predicate", 0), ("Next", 1)],
                "{backend}: {v}"
            );

            let (out, v) = check("RuntimeTraceSibling", &args);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(
                steps(&v),
                [("Initial predicate", 0), ("B", 1), ("B", 2), ("B", 3)],
                "{backend}: {v}"
            );

            // TLC's error names the state that reaches TLCSet(-1, 0), the initial one, and
            // TLCSet raises it as the TLC module's EvalException: TLC 2026.11.28 exits 255
            let (out, v) = check("RuntimeRegisterNegative", &args);
            assert_eq!(out.status.code(), Some(255), "{backend}: {v}");
            assert_eq!(steps(&v), [("Initial predicate", 0)], "{backend}: {v}");
        }
    }

    /// What TLC checks where warpspec does not refuses the model rather than reading other
    /// values or passing: TLC checks each initial state before Init finds the next, which the
    /// generator, evaluating Init whole, does not follow when registers cross between them;
    /// TLC checks the invariants on a successor a CONSTRAINT or ACTION_CONSTRAINT prunes,
    /// which a model running its operators does not yet; and TLC evaluates the
    /// ACTION_CONSTRAINT only on a successor the CONSTRAINT keeps
    #[test]
    fn checks_tlc_makes_where_warpspec_does_not_are_refused() {
        for (spec, why) in [
            (
                "RuntimeInitInvRegister",
                "an invariant reads a register that Init or the checks of its states write, and Init has several states",
            ),
            // TLC fails Inv on x = 0 (exit 12) before Init's next state writes register 1;
            // the run checks the invariants after all of Init's writes, so it refuses
            (
                "RuntimeInitExists",
                "an invariant reads a register that Init or the checks of its states write, and Init has several states",
            ),
            ("RuntimeInitConRegister", "Init reads a register"),
            ("RuntimeInitPruned", "Init reads a register"),
            (
                "RuntimePrunedInvariant",
                "may fail on a successor the CONSTRAINT prunes",
            ),
            ("RuntimeInitKeptInvSet", "Init reads a register"),
            // an invariant's TLCSet that a later branch of Next reads
            ("RuntimeBoundInvariantSet", "writes one that Next reads"),
            (
                "RuntimeActionConstraintSet",
                "only on a successor the CONSTRAINT keeps",
            ),
        ] {
            let path = format!("tests/specs/{spec}.tla");
            let out = run(&["check", path.as_str(), "--cpu", "--json"]);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(1), "{spec}: {v}");
            let msg = v["error"]["message"].as_str().expect("message");
            assert!(msg.contains(why), "{spec}: {v}");
            if spec.starts_with("RuntimeInit") && why.starts_with("an invariant") {
                assert!(
                    v["error"]["hint"].is_null(),
                    "invariant-only model should not get a --skip-liveness hint: {v}"
                );
            }
        }
    }

    /// A model whose Next prints checks the invariants on a successor the CONSTRAINT prunes,
    /// as TLC does, without printing again (`java tlc2.TLC -workers 1` on each fixture)
    #[test]
    fn a_printing_next_checks_its_pruned_successors() {
        let cases: [(&str, &[&str], &str); 2] = [
            (
                "RuntimePrintPruned",
                &["<<\"step\", 0>>", "<<\"step\", 1>>"],
                "x = 2",
            ),
            (
                "RuntimePrintPrunedFamily",
                &[
                    "<<\"step\", 0, 1>>",
                    "<<\"step\", 0, 2>>",
                    "<<\"step\", 1, 1>>",
                    "<<\"step\", 1, 2>>",
                ],
                "x = 3",
            ),
        ];
        // a CONSTRAINT that writes a register prunes x = 1, where TLC still checks Safe
        for backend in BACKENDS {
            let out = run(&[
                "check",
                "tests/specs/RuntimeConstraintPrunedCheck.tla",
                "--cpu",
                "--cpu-backend",
                backend,
                "--json",
            ]);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "Safe", "{backend}: {v}");
            assert_eq!(v["trace"][1]["tla"]["x"], "1", "{backend}: {v}");
        }
        for (spec, printed, last) in cases {
            for backend in BACKENDS {
                let (out, v) = check(spec, &["--cpu", "--cpu-backend", backend]);
                assert_eq!(out.status.code(), Some(12), "{spec} {backend}: {v}");
                assert_eq!(v["violation"]["property"], "Inv", "{spec} {backend}: {v}");
                assert_eq!(prints(&v), printed, "{spec} {backend}: {v}");
                let trace = v["trace"].as_array().expect("trace");
                assert_eq!(trace.len(), 3, "{spec} {backend}: {v}");
                assert_eq!(
                    format!("x = {}", trace[2]["tla"]["x"].as_str().expect("x")),
                    last,
                    "{spec} {backend}: {v}"
                );
            }
        }
    }

    /// TLCExt's AssertEq is TLA+ that TLC evaluates, so a failing one prints its values once,
    /// not again as the trace is rebuilt, and its PrintT is located at the spec's AssertEq
    #[test]
    fn a_failing_assert_eq_prints_as_tlcs_does() {
        for backend in BACKENDS {
            let (out, v) = check("RuntimeAssertEq", &["--cpu", "--cpu-backend", backend]);
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
            assert_eq!(
                v["trace"].as_array().map(Vec::len),
                Some(3),
                "{backend}: {v}"
            );
            assert_eq!(
                prints(&v),
                ["\"Assertion failed\"", "<<2>>", "<<0>>"],
                "{backend}"
            );

            // TLC's -continue checks on, and the summary keeps what each failure printed
            let (out, v) = check(
                "RuntimeAssertEq",
                &["--cpu", "--cpu-backend", backend, "--continue"],
            );
            assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
            assert_eq!(
                prints(&v),
                [
                    "\"Assertion failed\"",
                    "<<2>>",
                    "<<0>>",
                    "\"Assertion failed\"",
                    "<<3>>",
                    "<<1>>"
                ],
                "{backend}"
            );

            // a simulated failure's trace names its steps without printing again
            let (_, v) = check(
                "RuntimeAssertEq",
                &[
                    "--cpu",
                    "--cpu-backend",
                    backend,
                    "--simulate",
                    "--threads",
                    "1",
                ],
            );
            assert_eq!(
                prints(&v),
                ["\"Assertion failed\"", "<<2>>", "<<0>>"],
                "{backend}: {v}"
            );
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let gpu = dir.path().join("gpu.json");
        let out = gen_cmd()
            .arg(repo().join("specs/regress/RuntimeAssertEq.tla"))
            .arg(repo().join("specs/regress/RuntimeAssertEq.cfg"))
            .arg(dir.path().join("model.rs"))
            .args(["--gpu-eligibility"])
            .arg(&gpu)
            .output()
            .expect("run tla-gpu-gen");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: Value =
            serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json")).expect("JSON");
        let b = &v["blockers"][0];
        assert_eq!(b["subject"]["name"], "PrintT", "{v}");
        assert_eq!(
            (&b["location"]["line"], &b["location"]["column"]),
            (&8.into(), &8.into()),
            "{v}"
        );
        assert_eq!(b["hint"], "remove the AssertEq calls", "{v}");
        assert!(
            b["reason"]
                .as_str()
                .is_some_and(|r| r.starts_with("`PrintT`, which AssertEq calls, is a CPU-only")),
            "{v}"
        );
    }

    /// TLC's counters depend on the order it explores states in, which no parallel search
    /// shares, so they are refused rather than answered differently
    #[test]
    fn tlcs_counters_are_refused_by_name() {
        let (out, v) = check("RuntimeCounter", &["--cpu"]);
        assert_eq!(out.status.code(), Some(1), "{v}");
        let msg = v["error"]["message"].as_str().expect("message");
        assert!(msg.contains("TLCGet(\"distinct\")"), "{v}");
        assert!(msg.contains("the order TLC explores states in"), "{v}");
    }

    /// Safety models with runtime operators run --dump-dot and --coverage in TLC's order on one
    /// worker; liveness models with runtime operators are still refused so effects never run twice
    #[test]
    fn dump_dot_and_coverage_run_the_runtime_operators_in_order() {
        let want_prints = runtime_print_tlc();
        let dir = tempfile::tempdir().expect("temp dir");
        for backend in BACKENDS {
            let dot = dir.path().join(format!("runtime-print-{backend}.dot"));
            let (out, v) = check(
                "RuntimePrint",
                &[
                    "--cpu",
                    "--cpu-backend",
                    backend,
                    "--coverage",
                    "--dump-dot",
                    dot.to_str().expect("utf-8 path"),
                ],
            );
            assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
            assert_eq!(counts(&v), (3, 3, 3), "{backend}: {v}");
            assert_eq!(prints(&v), want_prints, "{backend}: {v}");
            let cov = v["coverage"].as_array().expect("coverage");
            assert_eq!(cov.len(), 2, "{backend}: {v}");
            assert_eq!(cov[0]["action"], "Init", "{backend}: {v}");
            assert_eq!(cov[0]["generated"], 1, "{backend}: {v}");
            assert_eq!(cov[0]["distinct"], 1, "{backend}: {v}");
            assert_eq!(cov[1]["action"], "Next", "{backend}: {v}");
            assert_eq!(cov[1]["generated"], 2, "{backend}: {v}");
            assert_eq!(cov[1]["distinct"], 2, "{backend}: {v}");
            let dot_text = std::fs::read_to_string(&dot).expect("dot output");
            assert!(dot_text.contains("digraph"), "{backend}: {dot_text}");
        }

        let tla = dir.path().join("RuntimePrintLive.tla");
        let cfg = dir.path().join("RuntimePrintLive.cfg");
        std::fs::write(
            &tla,
            "---- MODULE RuntimePrintLive ----\n\
             EXTENDS Naturals, TLC\n\
             VARIABLE x\n\
             Init == x = 0\n\
             Next == PrintT(x) /\\ x' = 1 - x\n\
             Spec == Init /\\ [][Next]_x /\\ WF_x(Next)\n\
             Live == <>(x = 1)\n\
             ====\n",
        )
        .expect("write tla");
        std::fs::write(&cfg, "SPECIFICATION Spec\nPROPERTY Live\n").expect("write cfg");
        let tla_s = tla.to_str().expect("utf-8 path");
        let cfg_s = cfg.to_str().expect("utf-8 path");
        for backend in BACKENDS {
            let out = run(&[
                "check",
                tla_s,
                cfg_s,
                "--cpu",
                "--cpu-backend",
                backend,
                "--coverage",
                "--json",
            ]);
            let v = json(&out);
            assert_eq!(out.status.code(), Some(1), "{backend}: {v}");
            let msg = v["error"]["message"].as_str().expect("message");
            assert!(msg.contains("PrintT"), "{backend}: {v}");
            assert!(msg.contains("liveness"), "{backend}: {v}");
        }
    }

    /// The prints come before the summary in the human report, one line each
    #[test]
    fn the_human_report_prints_what_tlc_prints() {
        let out = run(&["check", "specs/regress/RuntimeRegisters.tla", "--cpu"]);
        let text = stdout(&out);
        assert_eq!(out.status.code(), Some(0), "{text}");
        let at = text.find("<<0, 10>>\n<<1, 11>>\n<<2, 13>>\n").expect(&text);
        assert!(at < text.find("4 states generated").expect(&text), "{text}");
    }

    /// The generator names each runtime builtin that keeps a model off the GPU, where it is
    /// called, and how to check on the GPU, for Metal and CUDA alike
    #[test]
    fn the_generator_names_each_builtin_that_keeps_a_model_off_the_gpu() {
        let dir = tempfile::tempdir().expect("temp dir");
        let msl = dir.path().join("model.metal");
        for extra in [
            vec!["--emit-msl", msl.to_str().expect("utf-8 path")],
            vec![],
        ] {
            let gpu = dir.path().join("gpu.json");
            let out = gen_cmd()
                .arg(repo().join("specs/regress/RuntimePrint.tla"))
                .arg(repo().join("specs/regress/RuntimePrint.cfg"))
                .arg(dir.path().join("model.rs"))
                .arg("--gpu-eligibility")
                .arg(&gpu)
                .args(&extra)
                .output()
                .expect("run tla-gpu-gen");
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&gpu).expect("gpu.json"))
                .expect("JSON");
            let got: Vec<(&str, &str, u64, u64, &str)> = v["blockers"]
                .as_array()
                .expect("blockers")
                .iter()
                .map(|b| {
                    (
                        b["kind"].as_str().expect("kind"),
                        b["subject"]["name"].as_str().expect("name"),
                        b["location"]["line"].as_u64().expect("line"),
                        b["location"]["column"].as_u64().expect("column"),
                        b["hint"].as_str().expect("hint"),
                    )
                })
                .collect();
            assert_eq!(
                got,
                [
                    (
                        "cpu_only_builtin",
                        "PrintT",
                        7,
                        12,
                        "remove the PrintT calls"
                    ),
                    (
                        "cpu_only_builtin",
                        "Print",
                        10,
                        12,
                        "remove the Print calls"
                    ),
                ],
                "{extra:?}: {v}"
            );
            assert!(!msl.exists(), "no MSL for a model Metal cannot check");
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn gpu_refuses_by_name_and_auto_checks_on_the_cpu() {
        let human = run(&["check", "specs/regress/RuntimePrint.tla", "--gpu"]);
        let err = format!(
            "{}{}",
            String::from_utf8_lossy(&human.stderr),
            stdout(&human)
        );
        assert_eq!(human.status.code(), Some(1), "{err}");
        for want in [
            "`PrintT` is a CPU-only runtime builtin: it prints as states are explored",
            "(RuntimePrint.tla:7:12)",
            "`Print` is a CPU-only runtime builtin",
            "(RuntimePrint.tla:10:12)",
            "rerun with --cpu",
        ] {
            assert!(err.contains(want), "{want}: {err}");
        }

        let (out, v) = check("RuntimePrint", &["--gpu"]);
        assert_eq!(out.status.code(), Some(1), "{v}");
        assert_eq!(v["gpu_ineligible"]["outcome"], "refused", "{v}");
        assert_eq!(
            v["gpu_ineligible"]["blockers"][0]["kind"], "cpu_only_builtin",
            "{v}"
        );

        // without --gpu or --cpu the check goes to the CPU and prints as TLC does
        let (out, v) = check("RuntimePrint", &["--threads", "1"]);
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(v["backend"], "cpu", "{v}");
        assert_eq!(
            v["gpu_ineligible"]["blockers"][1]["subject"]["name"], "Print",
            "{v}"
        );
        assert_eq!(prints(&v), runtime_print_tlc(), "{v}");
    }
}

/// `--dump-dot` and `--coverage` under every CPU backend: the zero-rustc backend runs the
/// labeled search through the model ABI, so each writes the dump and counts rustc does and
/// reaches the plain search's verdict, with deadlock checked and under `--no-deadlock`, or
/// TLC's where the plain search ranks a level's failures and stops on one TLC never meets,
/// and each places a successor that fails to evaluate where `successors` met it and labels
/// each copy of a successor with the action that built it
#[test]
fn dump_dot_and_coverage_agree_across_cpu_backends() {
    let cases: [(&str, &[&str], &str, i32); 8] = [
        ("tests/specs/Coverage.tla", &[], "ok", 0),
        // each backend's labeled successors give each copy the action that built it
        ("tests/specs/MultiLabel.tla", &[], "ok", 0),
        // a state whose successors the CONSTRAINT all pruned is ranked
        ("tests/specs/OnlyPruned.tla", &[], "ok", 0),
        // Big's step fails Small before Div divides by zero, matching TLC (exit 12)
        ("tests/specs/DivStep.tla", &[], "violation", 12),
        ("specs/regress/TraceDeadlock.tla", &[], "deadlock", 11),
        (
            "specs/regress/TraceDeadlock.tla",
            &["--no-deadlock"],
            "ok",
            0,
        ),
        // the deadlock outranks the deeper invariant found expanding the same level
        ("specs/regress/DeadBeforeInv.tla", &[], "deadlock", 11),
        (
            "specs/regress/DeadBeforeInv.tla",
            &["--no-deadlock"],
            "violation",
            12,
        ),
    ];
    let dir = tempfile::tempdir().expect("temp dir");
    for (spec, flags, result, code) in cases {
        let mut args = vec!["check", spec, "--cpu", "--cpu-backend", "rustc", "--json"];
        args.extend_from_slice(flags);
        let plain = json(&run(&args));
        assert_eq!(plain["result"], result, "{spec} {flags:?}: {plain}");

        let mut seen = Vec::new();
        for backend in ["jit", "rustc"] {
            let dot = dir.path().join(format!("{backend}.dot"));
            let dot_arg = dot.to_str().expect("utf-8 path");
            // no --cpu: the flags take the check to the CPU themselves
            let mut args = vec![
                "check",
                spec,
                "--cpu-backend",
                backend,
                "--threads",
                "4",
                "--coverage",
                "--dump-dot",
                dot_arg,
                "--json",
            ];
            args.extend_from_slice(flags);
            let out = run(&args);
            let v = json(&out);
            let at = format!("{spec} {flags:?} {backend}");
            assert_eq!(v["cpu_backend"], backend, "{at}: {v}");
            assert_eq!(out.status.code(), Some(code), "{at}: {v}");
            if plain["exit_code"] == code {
                assert_eq!(verdict(&v), verdict(&plain), "{at}");
            } else {
                assert_eq!(v["violation"]["property"], "Small", "{at}: {v}");
                assert_eq!(v["trace"][1]["vars"]["x"], 2, "{at}: {v}");
            }
            let text = std::fs::read_to_string(&dot).expect("the dump");
            seen.push((backend, text, coverage_rows(&v)));
        }
        let (_, dot, rows) = seen.last().expect("two backends");
        assert!(
            dot.contains("style = filled"),
            "{spec} {flags:?}: a dump with its initial states"
        );
        for (backend, d, r) in &seen {
            assert_eq!(
                d, dot,
                "{spec} {flags:?}: {backend}'s dump differs from rustc's"
            );
            assert_eq!(r, rows, "{spec} {flags:?}: {backend}'s coverage differs");
        }
    }
}

/// `--dump-dot` and `--coverage` make the checks TLC makes on the states a CONSTRAINT prunes,
/// as the plain search does: an initial state (`PrunedStartInv`) and a successor
/// (`ConstraintOrder`) that fail an invariant TLC reports are reported
#[test]
fn dump_dot_and_coverage_check_pruned_states() {
    let dir = tempfile::tempdir().expect("temp dir");
    let dot = dir.path().join("pruned.dot");
    for (spec, cfg, inv, states) in [
        (
            "specs/regress/PrunedStart",
            "specs/regress/PrunedStartInv",
            "Low",
            1,
        ),
        (
            "tests/specs/ConstraintOrder",
            "tests/specs/ConstraintOrder",
            "Inv",
            2,
        ),
    ] {
        let out = run(&[
            "check",
            &format!("{spec}.tla"),
            &format!("{cfg}.cfg"),
            "--cpu-backend",
            "rustc",
            "--coverage",
            "--dump-dot",
            dot.to_str().expect("utf-8 path"),
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(12), "{cfg}: {v}");
        assert_eq!(v["violation"]["property"], inv, "{cfg}: {v}");
        assert_eq!(
            v["trace"].as_array().map(Vec::len),
            Some(states),
            "{cfg}: {v}"
        );
    }
}

/// A successor that fails to evaluate stops the dump where TLC stops, after the steps the
/// actions tried before it built, on every CPU backend: the model ABI's backends report each
/// failure in its place among the successors, and count every one, so none is taken for a
/// successor the CONSTRAINT pruned
#[test]
fn evaluation_failures_stop_the_dump_in_order_on_every_cpu_backend() {
    // FailOrder: A, then two actions that divide by zero, then B. OverflowRepeat: A builds
    // x = 1 once before Bad fails and B builds it three more times, so one copy is written.
    // Prefix: A and B build x = 1 before Bad fails and C three times after, so A's and B's
    // steps are written
    let dir = tempfile::tempdir().expect("temp dir");
    for name in ["FailOrder", "OverflowRepeat", "Prefix"] {
        let spec = format!("tests/specs/{name}.tla");
        let plain = json(&run(&[
            "check",
            &spec,
            "--cpu",
            "--cpu-backend",
            "rustc",
            "--json",
        ]));
        assert_eq!(plain["result"], "error", "{name}: {plain}");
        let mut tlc = parse_dot(
            &std::fs::read_to_string(
                repo().join(format!("results/tlc/dump/{}.dot", name.to_lowercase())),
            )
            .expect("TLC's dump"),
        );
        tlc.drop_rewritten_steps();
        let mut seen = Vec::new();
        for backend in ["jit", "rustc"] {
            let dot = dir.path().join(format!("{name}-{backend}.dot"));
            let dot_arg = dot.to_str().expect("utf-8 path");
            let out = run(&[
                "check",
                &spec,
                "--cpu-backend",
                backend,
                "--coverage",
                "--dump-dot",
                dot_arg,
                "--json",
            ]);
            let v = json(&out);
            let at = format!("{name} {backend}");
            assert_eq!(v["cpu_backend"], backend, "{at}: {v}");
            // each divides by zero, the Integers module's error, which TLC exits 255 on
            assert_eq!(out.status.code(), Some(255), "{at}: {v}");
            assert_eq!(verdict(&v), verdict(&plain), "{at}");
            assert_eq!(v["coverage_constraint_pruned"], 0, "{at}: {v}");
            let g = parse_dot(&std::fs::read_to_string(&dot).expect("the dump"));
            assert_eq!(g, tlc, "{at}");
            seen.push((backend, coverage_rows(&v)));
        }
        let (_, rows) = seen.last().expect("two backends");
        for (backend, r) in &seen {
            assert_eq!(r, rows, "{name}: {backend}'s coverage differs from rustc's");
        }
    }
}

#[test]
fn writes_tlcs_state_dump_and_counterexample_files() {
    let work = tempfile::tempdir().expect("a temporary directory");
    let (json_path, tla_path, dump) = (
        work.path().join("trace.json"),
        work.path().join("trace.tla"),
        work.path().join("states.dump"),
    );
    let path = |p: &Path| p.to_str().expect("a UTF-8 path").to_string();
    let out = run(&[
        "check",
        "tests/specs/tlc/Dumps.tla",
        "tests/specs/tlc/DumpsInvariant.cfg",
        "--cpu",
        "--diff-trace",
        "--dump-trace-json",
        &path(&json_path),
        "--dump-trace-tla",
        &path(&tla_path),
    ]);
    let text = stdout(&out);
    assert_eq!(out.status.code(), Some(12), "{text}");
    // --diff-trace prints only what each step changes, but the last state whole
    assert!(
        text.contains(
            "State 2: <Step>\n/\\ a = 1\n/\\ s = {0}\n/\\ w = <<0>>\n\nState 3: <Step>\n/\\ a = 2\n/\\ r = [k |-> \"p\"]\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "Wrote the counterexample to {}.",
            json_path.display()
        )),
        "{text}"
    );
    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("the json trace"))
            .expect("json");
    assert_eq!(written["vars"], serde_json::json!(["a", "r", "s", "w"]));
    assert_eq!(
        written["counterexample"]["state"][2],
        serde_json::json!([3, {"a": 2, "r": {"k": "p"}, "s": [0, 1], "w": [0, 1]}])
    );
    let tla = std::fs::read_to_string(&tla_path).expect("the tla trace");
    // named after the file, so it parses as a module wherever it is written
    assert!(tla.starts_with("---- MODULE trace ----\n"), "{tla}");
    assert!(
        tla.ends_with(
            "<<3, [a |-> 2, r |-> [k |-> \"p\"], s |-> {0, 1}, w |-> <<0, 1>>]>>}]\n\n===="
        ),
        "{tla}"
    );

    let states = run(&[
        "check",
        "tests/specs/tlc/Dumps.tla",
        "tests/specs/tlc/Dumps.cfg",
        "--cpu",
        "--json",
        "--dump-states",
        &path(&dump),
    ]);
    let v = json(&states);
    assert_eq!(states.status.code(), Some(0), "{v}");
    assert_eq!(v["dump_states"]["states"], 6, "{v}");
    let text = std::fs::read_to_string(&dump).expect("the state dump");
    assert!(
        text.starts_with(
            "State 1:\n/\\ a = 0\n/\\ r = [k |-> \"p\"]\n/\\ s = {}\n/\\ w = <<>>\n\nState 2:\n"
        ) && text.ends_with(
            "State 6:\n/\\ a = 2\n/\\ r = [k |-> \"q\"]\n/\\ s = {0, 1}\n/\\ w = <<7, 0, 1>>\n\n"
        ),
        "{text}"
    );
}

/// The cfg's POSTCONDITIONs, evaluated once the check is done over its counts, as TLC
/// 2026.12.01 does: the messages and exit codes below are TLC's
#[test]
fn postconditions_read_the_finished_run() {
    let post = |cfg: &str, extra: &[&str]| {
        let cfg = format!("tests/specs/tlc/{cfg}.cfg");
        let args = [
            &["check", "tests/specs/tlc/Post.tla", &cfg, "--cpu"][..],
            extra,
        ]
        .concat();
        run(&args)
    };

    // TLCGet's counters, the stats record, the level and an empty CounterExample
    let out = post("Post", &["--json"]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["postcondition"]["checked"][0]["name"], "Counted", "{v}");
    assert_eq!(v["postcondition"]["checked"][0]["outcome"], "true", "{v}");

    // the first that is FALSE is TLC's error, after those that hold
    let out = post("PostFalse", &["--json"]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(v["result"], "violation", "{v}");
    assert_eq!(v["violation"]["kind"], "postcondition", "{v}");
    assert_eq!(v["violation"]["property"], "Miscounted", "{v}");
    assert_eq!(v["stats"]["distinct"], 4, "{v}");
    let text = stdout(&post("PostFalse", &[]));
    assert!(
        text.contains(
            "Error: Postcondition Miscounted at line 17, col 15 to line 17, col 36 of module Post is false.\n4 states generated, 4 distinct states found, 0 states left on queue."
        ),
        "{text}"
    );
    assert!(!text.contains("No error has been found"), "{text}");

    let out = post("PostFailed", &[]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    assert!(
        stdout(&out).contains(
            "Error: Evaluating postcondition Undefined at line 18, col 14 to line 18, col 56 of module Post failed."
        ),
        "{}",
        stdout(&out)
    );

    // after a violation, CounterExample is its trace and the violation's exit code stands
    let out = post("PostViolated", &["--json"]);
    assert_eq!(out.status.code(), Some(12), "{}", stdout(&out));
    let v = json(&out);
    assert_eq!(
        v["postcondition"]["printed"],
        serde_json::json!(["<<[x |-> 0], [x |-> 1], [x |-> 2]>>", "2", "{\"Next\"}"]),
        "{v}"
    );

    // TLC's simulator counts no distinct states
    let out = post("Post", &["--simulate", "--seed", "1"]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("TLCGet(distinct) was undefined."),
        "{}",
        stdout(&out)
    );
}

/// EWD998ChanTrace's trace validation: a POSTCONDITION accepts the log when the search's
/// diameter reaches its end, and prints the first entry no behavior explains otherwise
#[test]
fn trace_validation_reads_the_diameter() {
    let check = |cfg: &str| {
        run(&[
            "check",
            "tests/specs/TraceLog.tla",
            &format!("tests/specs/TraceLog{cfg}.cfg"),
            "--cpu",
        ])
    };
    let out = check("Matched");
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let out = check("Unmatched");
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    assert!(
        stdout(&out).contains(
            "<<\"Failed matching the trace to (a prefix of) a behavior:\", 7>>  FALSE\nError: Postcondition TraceAccepted at line 19, col 5 to line 21, col 91 of module TraceLog is false."
        ),
        "{}",
        stdout(&out)
    );
}

/// What a POSTCONDITION reads of the run beyond its counts, each as TLC 2026.12.01 prints it
/// for the same command line
#[test]
fn postconditions_read_the_run_s_settings_and_counterexample() {
    let printed = |spec: &str, cfg: &str, extra: &[&str]| {
        let spec = format!("tests/specs/tlc/{spec}.tla");
        let cfg = format!("tests/specs/tlc/{cfg}.cfg");
        let args = [&["check", &spec, &cfg, "--cpu", "--json"][..], extra].concat();
        let out = run(&args);
        let v = json(&out);
        (out.status.code(), v["postcondition"]["printed"].clone(), v)
    };

    // TLCGet("config") is the run's: -simulate num=4 -depth 7 -seed 42 on one worker
    let sim = [
        "--simulate",
        "--traces",
        "4",
        "--depth",
        "7",
        "--seed",
        "42",
        "--threads",
        "1",
    ];
    let (code, p, v) = printed("Post", "PostSimFields", &sim);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(
        p[0], "<<\"simulate\", 4, 7, \"0\", \"random\", \"42\", 1, FALSE>>",
        "{v}"
    );
    // the whole record holds where TLC is installed, which warpspec does not know
    let (code, _, v) = printed("Post", "PostConfig", &sim);
    assert_eq!(code, Some(1), "{v}");
    assert!(
        v.to_string().contains(
            "TLCGet(\\\"config\\\").install: TLC reports the directory its own installation runs from"
        ),
        "{v}"
    );
    // a search's record holds the seed and the fingerprint polynomial, which TLC picks at
    // random without -seed and -fp, so it is refused, while its other fields read
    let (code, _, v) = printed("Post", "PostConfig", &["--threads", "2"]);
    assert_eq!(code, Some(1), "{v}");
    assert!(
        v.to_string()
            .contains("TLC picks its seed at random unless the command line gives one"),
        "{v}"
    );
    let (code, p, v) = printed("Post", "PostConfigFields", &["--threads", "2"]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(p[0], "<<\"bfs\", 2, FALSE>>", "{v}");

    // a lasso's CounterExample has the step closing its cycle, back to a state or stuttering
    let sim = ["--simulate", "--traces", "2", "--depth", "6", "--seed", "1"];
    let (code, p, v) = printed("PostLasso", "PostLasso", &sim);
    assert_eq!(code, Some(13), "{v}");
    let next = "[location |-> [beginColumn |-> 9, beginLine |-> 8, endColumn |-> 18, endLine |-> 8, module |-> \"PostLasso\"], name |-> \"Next\"]";
    assert_eq!(
        p,
        serde_json::json!([
            format!(
                "[state |-> {{<<1, [x |-> 0]>>, <<2, [x |-> 1]>>}}, action |-> {{<<<<1, [x |-> 0]>>, {next}, <<2, [x |-> 1]>>>>, <<<<2, [x |-> 1]>>, {next}, <<1, [x |-> 0]>>>>}}]"
            ),
            "<<[x |-> 0], [x |-> 1]>>",
        ]),
        "{v}"
    );
    let (code, p, v) = printed("PostLasso", "PostLassoUnfair", &sim);
    assert_eq!(code, Some(13), "{v}");
    assert_eq!(
        p[0],
        "[state |-> {<<1, [x |-> 0]>>}, action |-> {<<<<1, [x |-> 0]>>, [location |-> [beginColumn |-> 0, beginLine |-> 0, endColumn |-> 0, endLine |-> 0, module |-> \"--TLA+ BUILTINS--\"], name |-> \"UnnamedAction\"], <<1, [x |-> 0]>>>>}]",
        "{v}"
    );

    // --continue runs to its end, so its counts are TLC's, with no counterexample
    let (_, p, v) = printed("Post", "PostContinue", &["--continue"]);
    assert_eq!(p, serde_json::json!(["<<4, 4, 4, 0>>"]), "{v}");

    // --no-trace keeps the trace out of the report, not from the POSTCONDITION
    let (code, p, v) = printed("Post", "PostViolated", &["--no-trace"]);
    assert_eq!(code, Some(12), "{v}");
    assert!(v["trace"].is_null(), "{v}");
    assert_eq!(p[0], "<<[x |-> 0], [x |-> 1], [x |-> 2]>>", "{v}");
}

/// A variable that is NULL or one of many records, typed as a variant record, compared with
/// functions, constant or runtime tuples and packed sequences from either side and sets of
/// functions, joined with other model values and field sets, chosen by IF against model
/// values and tuples, given to DOMAIN, an EXCEPT with a runtime key and the arena, stored in
/// a function variable, or holding records of another field; records whose field is an
/// integer or a boolean by turns; an EXCEPT on a value that is a tuple or a record, or
/// records of other fields, by turns, whose index writes a register, whose key is no string,
/// a runtime record, one holding a sequence, or clashes inside a tuple with the domain's, or
/// whose replacement or path fails on a member never held there or at a key it lacks; an
/// EXCEPT on a sequence at an untyped model value or whose replacement fails only outside
/// it; and folds over a runtime set that write TLC's registers, skip their recursive call,
/// never reach their base, compare values of different kinds, at the top or inside records
/// and only where reached, or call an operator the config replaces, each against TLC
/// 2026.11.28's verdict and counts
#[test]
fn variant_records_and_set_folds_match_tlc() {
    let check = |spec: &str| {
        let out = run(&[
            "check",
            &format!("specs/regress/{spec}.tla"),
            &format!("specs/regress/{spec}.cfg"),
            "--cpu",
            "--json",
        ]);
        json(&out)
    };
    for (spec, want) in [
        ("VarNullFunEq", (132, 8582, 2)),
        ("VarModelJoin", (268, 17960, 2)),
        ("VarModelSelect", (264, 17164, 2)),
        ("EnumExceptKinds", (3, 7, 2)),
        ("FoldSkippedCall", (3, 6, 1)),
        ("FoldBaseUnreached", (4, 8, 1)),
        ("VarTupleEq", (66, 4291, 2)),
        ("VarFunctionSet", (66, 4291, 2)),
        ("VarMixedField", (67, 4423, 2)),
        ("VarSelectProduct", (132, 8582, 2)),
        ("VarExceptDynamicKey", (132, 8714, 2)),
        ("VarRecExceptKey", (132, 8582, 2)),
        ("VarInternEq", (132, 198, 2)),
        ("EnumExceptDomain", (3, 7, 2)),
        ("FoldOverrideLazy", (2, 4, 1)),
        ("VarRecordTuple", (66, 4291, 2)),
        ("VarInternDomain", (132, 198, 2)),
        ("ExceptGuardedReplacement", (3, 7, 2)),
        ("ExceptNestedFailed", (3, 7, 2)),
        ("ExceptAbsentReplacement", (3, 7, 2)),
        ("FoldMixedNestedUnreached", (1, 2, 1)),
        ("FoldDisjointNested", (2, 3, 2)),
        ("VarRuntimeTuple", (132, 8582, 2)),
        ("VarRuntimeTupleEq", (132, 8582, 2)),
        ("VarTransferShape", (4289, 8514, 2)),
        ("RecordKeyExcept", (2, 4, 1)),
        ("SeqAbsentReplacement", (2, 3, 2)),
        ("VarPackedTuple", (66, 4291, 2)),
        ("VarPackedTupleRight", (66, 4291, 2)),
        ("RecordPackedSequenceKey", (2, 3, 2)),
    ] {
        let v = check(spec);
        assert_eq!(v["result"], "ok", "{spec}: {v}");
        assert_eq!(counts(&v), want, "{spec}: {v}");
    }
    // TLC runs the outermost step first, so its register holds the first member last
    let v = check("FoldRegisterOrder");
    assert_eq!(v["result"], "violation", "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    // a NULL stored in a function variable, an EXCEPT whose index adds to a register once,
    // and a fold calling an operator the config replaces with one writing a register
    for spec in [
        "VarMapCoerce",
        "EnumExceptIndexEffect",
        "FoldOverrideEffects",
    ] {
        let v = check(spec);
        assert_eq!(v["result"], "violation", "{spec}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{spec}: {v}");
    }
    // DOMAIN of NULL, comparing `TRUE` or a record of `TRUE` with `{}` in a fold, an EXCEPT
    // on a record at an integer key, at a tuple key holding a Boolean where the domain's
    // holds an integer, or whose every replacement fails, a record compared with a tuple
    // on its right, and a sequence of one element compared with a record or a record with
    // a sequence are TLC's errors
    for spec in [
        "VarNullDomain",
        "FoldMixedSet",
        "FoldMixedNested",
        "ExceptMixedKey",
        "ExceptNestedKeyClash",
        "ExceptNullableNestedKey",
        "ExceptOnlyBadReplacement",
        "VarRuntimeTupleRight",
        "VarRuntimeTupleEqRight",
        "VarPackedTupleStop",
        "VarPackedTupleLeftStop",
    ] {
        let v = check(spec);
        assert_eq!(v["result"], "error", "{spec}: {v}");
        assert_eq!(v["error"]["kind"], "evaluation", "{spec}: {v}");
        assert_eq!(v["error"]["invariant"], "Inv", "{spec}: {v}");
    }
    // a model value as a sequence's EXCEPT key is TLC's error on a tuple but leaves
    // `[i \in {1} |-> 0]` as it is, which a packed sequence does not tell apart: a variable
    // every function the spec stores into is built alike follows that build, as TLC does
    let v = check("SeqFunctionModelKey");
    assert_eq!(v["result"], "ok", "{v}");
    assert_eq!(counts(&v), (2, 3, 2), "{v}");
    let v = check("RuntimeTupleModelKey");
    assert_eq!(v["result"], "error", "{v}");
    assert_eq!(v["exit_code"], 75, "{v}");
    assert_eq!(v["error"]["kind"], "evaluation", "{v}");
    assert_eq!(v["error"]["invariant"], "Inv", "{v}");
    // a tuple stored through an operator's parameter, an INSTANCE's substitution or another
    // variable may be what the EXCEPT updates, where TLC stops (exit 76): the run stops as
    // unsure (exit 1) rather than read the variable as the listed function Init gives it
    for spec in [
        "ParamStoreModelKey",
        "InstStoreModelKey",
        "VarCycleModelKey",
    ] {
        let v = check(spec);
        assert_eq!(v["result"], "stopped", "{spec}: {v}");
        assert_eq!(v["exit_code"], 1, "{spec}: {v}");
        assert_eq!(v["error"]["kind"], "encoding_overflow", "{spec}: {v}");
        assert_eq!(v["error"]["invariant"], "Inv", "{spec}: {v}");
    }
}

/// IOUtils, CSV, Randomization, TLCExt, SVG, Statistics and CBOR at startup, in a directory of their
/// own: every value the fixtures assume is TLC's, records print in TLC's field order (the
/// order names first appear), and the files they leave are the bytes TLC writes, which a
/// process run at startup already sees
#[test]
fn community_io_and_visualization_match_tlc() {
    for spec in [
        "CommunityIO",
        "CommunityViz",
        "CommunityCBOR",
        "CommunityIOEdges",
    ] {
        let dir = tempfile::tempdir().expect("a temporary directory");
        if spec == "CommunityIOEdges" {
            std::fs::create_dir(dir.path().join("adir")).expect("make adir");
            std::fs::write(dir.path().join("bad.txt"), b"a\xff").expect("write bad.txt");
            std::fs::write(dir.path().join("over.txt"), b"ab\xffcd").expect("write over.txt");
        }
        for ext in ["tla", "cfg"] {
            std::fs::copy(
                repo().join(format!("tests/specs/{spec}.{ext}")),
                dir.path().join(format!("{spec}.{ext}")),
            )
            .expect("copy the fixture");
        }
        let out = warpspec(&["check", &format!("{spec}.tla"), "--cpu"])
            .current_dir(dir.path())
            .output()
            .expect("run warpspec");
        let text = stdout(&out);
        assert_eq!(out.status.code(), Some(0), "{spec}: {text}");
        assert!(
            text.contains("2 states generated, 1 distinct states found, 0 states left on queue."),
            "{spec}: {text}"
        );
        let read = |f: &str| std::fs::read_to_string(dir.path().join(f)).expect("a written file");
        if spec == "CommunityIO" {
            assert_eq!(read("out.csv"), "1#\"x\"\nb#a\n{1, 2}#7\n");
            assert_eq!(read("note.txt"), "hello\nmore");
            assert!(
                text.contains(
                    "<<[b |-> \"\\\"x\\\"\", a |-> \"1\"], [b |-> \"a\", a |-> \"b\"], [b |-> \"7\", a |-> \"{1, 2}\"]>>"
                ),
                "{text}"
            );
        } else if spec == "CommunityIOEdges" {
            // the row written after the process emptied the file, and the bytes Serialize
            // left in place, are TLC's
            assert_eq!(read("rows.csv"), "2\n");
            assert_eq!(
                std::fs::read(dir.path().join("bad.txt")).expect("bad.txt"),
                b"xy"
            );
            assert_eq!(
                std::fs::read(dir.path().join("over.txt")).expect("over.txt"),
                b"XY\xffcd"
            );
        } else if spec == "CommunityCBOR" {
            let bytes = std::fs::read(dir.path().join("out.cbor")).expect("out.cbor");
            assert_eq!(
                bytes,
                [
                    163, 97, 97, 131, 1, 98, 195, 169, 217, 1, 2, 130, 216, 39, 97, 109, 216, 39,
                    97, 110, 97, 98, 217, 128, 232, 130, 130, 2, 245, 130, 5, 217, 1, 2, 128, 97,
                    99, 57, 1, 43
                ]
            );
        } else {
            let svg = "<svg style='x' xmlns:xlink='http://www.w3.org/1999/xlink' xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 50'><g id='g'><circle fill='red' stroke-width='2' cx='10' cy='20' r='3'></circle><text x='5' y='6'>&lt;&lt;a&gt;&gt;</text></g></svg>";
            assert_eq!(read("frame_007.svg"), svg);
            assert!(text.contains(&format!("{svg:?}")), "{text}");
        }
    }

    // TLC compares Any with nothing, itself included, which fails the ASSUME (exit 10)
    let out = run(&["check", "specs/regress/AnyEq.tla", "--cpu"]);
    assert_eq!(out.status.code(), Some(10), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("Attempted to compare ANY with the value"),
        "{}",
        stdout(&out)
    );

    // SetToSeq of strings a state holds lists them in TLC's order, not by their text
    let out = run(&[
        "check",
        "specs/regress/SetToSeqStrings.tla",
        "--cpu",
        "--json",
    ]);
    let v = json(&out);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(counts(&v), (8, 13, 4), "{v}");

    // a process run for each state is a side effect TLC repeats per state, which the
    // generator refuses rather than run once
    let dir = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(
        dir.path().join("R.tla"),
        "---- MODULE R ----\nEXTENDS Naturals, TLC, IOUtils\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ x' = x + 1\nInv == IOExec(<<\"echo\", ToString(x)>>).exitValue = 0\n====\n",
    )
    .expect("write R.tla");
    std::fs::write(
        dir.path().join("R.cfg"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
    .expect("write R.cfg");
    let out = warpspec(&["check", "R.tla", "--cpu"])
        .current_dir(dir.path())
        .output()
        .expect("run warpspec");
    assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
    assert!(
        stdout(&out).contains(
            "IOUtils!IOExec is implemented by TLC in Java, and runs a process, which the generator does only in an ASSUME, on constant arguments"
        ),
        "{}",
        stdout(&out)
    );
}

/// Each fixture in `specs/review` exits as TLC 1.8.0 with CommunityModules does: 0 when its
/// ASSUMEs or invariant hold, 10 when an ASSUME fails; `SetToSeqSparse`, which TLC passes, is
/// refused (1) rather than listed in an order that is not TLC's
#[test]
fn review_fixtures_exit_as_tlc_does() {
    for (spec, code) in [
        // Any prints as "ANY"
        ("AnyPrints", 10),
        // CBOR nested 512 deep decodes, as in TLC
        ("CborDeep", 0),
        // a CBOR set compares its records by TLC's field order, which here meets an int
        // against a string in one and two ints in the other
        ("CborSetUnordered", 10),
        ("CborSetOrdered", 0),
        // with all observed counts 0 the p-value is NaN, which ChiSquare does not reject
        ("ChiSquareZero", 10),
        // records Java builds print in its order, records the spec writes in TLC's
        ("ExecShapeBuilt", 0),
        ("ExecShapeLiteral", 10),
        ("CounterExampleLiteral", 10),
        // SetToSeq compares ints with strings, which TLC refuses, and lists strings in the
        // order TLC interns them
        ("SetToSeqMixed", 10),
        ("SetToSeqInterned", 0),
        ("SetToSeqSparse", 1),
        // two computed attribute names
        ("SvgComputedNames", 0),
        // malformed UTF-8 lengths and a read-only file, which the test makes
        ("TextErrors", 0),
        // Any, registers, CSVRead, ChiSquare's significance, functions where the Java takes
        // a tuple or record, and CBOR's strings, keys and model values
        ("JavaParity", 0),
        // reads and writes in definitions nothing uses, which TLC computes at startup
        ("StartupEffects", 0),
        // CREATE_NEW on a link that leads nowhere, and a file this user may only write
        ("TextLinks", 0),
    ] {
        let dir = tempfile::tempdir().expect("a temporary directory");
        if spec == "StartupEffects" {
            std::fs::write(dir.path().join("t.txt"), "old").expect("write t.txt");
            std::fs::write(dir.path().join("r.csv"), "y\n").expect("write r.csv");
            std::fs::write(dir.path().join("c.cbor"), [1]).expect("write c.cbor");
        }
        // the dangling link and the write-only file need Unix links and modes
        if spec == "TextLinks" && !plant_text_links(dir.path()) {
            continue;
        }
        if spec == "TextErrors" {
            for (f, b) in [
                ("f1", &b"a\xe2A"[..]),
                ("f2", b"a\xf0\x9f\x98Az"),
                ("f3", b"a\xf0\x9f"),
                ("f4", b"a\xf5A"),
                ("f5", b"a\xc3A"),
                ("f6", b"a\xed\xa0\x80z"),
                ("f7", b"a\xe0\x80\x80z"),
                ("f8", b"a\xf0\x9fA"),
                ("f9", b"a\xe0\x80"),
                ("f10", b"a\xf4\x90\x80\x80z"),
                ("f11", b"a\xc0\x80"),
                ("f12", b"a\xf0\x80"),
                ("trunc", b"a\xe2\x82"),
                ("mid", b"ab\xe2\x82cd"),
            ] {
                std::fs::write(dir.path().join(format!("{f}.txt")), b).expect("write a file");
            }
            let ro = dir.path().join("ro.txt");
            std::fs::write(&ro, "old").expect("write ro.txt");
            let mut perm = std::fs::metadata(&ro).expect("ro.txt").permissions();
            perm.set_readonly(true);
            std::fs::set_permissions(&ro, perm).expect("make ro.txt read-only");
            // root writes a read-only file, so TLC too would write it there
            if std::fs::OpenOptions::new().write(true).open(&ro).is_ok() {
                continue;
            }
        }
        for ext in ["tla", "cfg"] {
            std::fs::copy(
                repo().join(format!("tests/specs/review/{spec}.{ext}")),
                dir.path().join(format!("{spec}.{ext}")),
            )
            .expect("copy the fixture");
        }
        let out = warpspec(&["check", &format!("{spec}.tla"), "--cpu"])
            .current_dir(dir.path())
            .output()
            .expect("run warpspec");
        assert_eq!(out.status.code(), Some(code), "{spec}: {}", stdout(&out));
        if spec == "TextErrors" {
            assert_eq!(
                std::fs::read_to_string(dir.path().join("ro.txt")).expect("ro.txt"),
                "old"
            );
        }
        #[cfg(unix)]
        if spec == "TextLinks" {
            check_text_links(dir.path());
        }
        if spec == "StartupEffects" {
            assert!(dir.path().join("frame003.svg").exists());
            assert!(!dir.path().join("e.txt").exists());
        }
    }
}

/// Plants `TextLinks`' dangling link and write-only file in `dir`, returning whether it could
#[cfg(unix)]
fn plant_text_links(dir: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    std::os::unix::fs::symlink("target.txt", dir.join("dangling")).expect("link dangling");
    let wo = dir.join("writeonly.txt");
    std::fs::write(&wo, "old").expect("write writeonly.txt");
    let mut perm = std::fs::metadata(&wo).expect("writeonly.txt").permissions();
    perm.set_mode(0o200);
    std::fs::set_permissions(&wo, perm).expect("make writeonly.txt write-only");
    true
}

#[cfg(not(unix))]
fn plant_text_links(_dir: &Path) -> bool {
    false
}

/// Checks that `TextLinks` wrote through neither the dangling link nor past the write-only mode
#[cfg(unix)]
fn check_text_links(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;

    assert!(!dir.join("target.txt").exists());
    let wo = dir.join("writeonly.txt");
    let mut perm = std::fs::metadata(&wo).expect("writeonly.txt").permissions();
    perm.set_mode(0o600);
    std::fs::set_permissions(&wo, perm).expect("make writeonly.txt readable");
    assert_eq!(std::fs::read_to_string(&wo).expect("writeonly.txt"), "b");
}

/// TLC searches a set the spec writes in the order it was written, and comparing `Any` with
/// a value other than a model value stops it: `"a" \in {Any, "a"}` fails the ASSUME (exit
/// 10) where `"a" \in {"a", Any}` holds (exit 0), as TLC 2026.11.28 answers. The generator
/// keeps that order, so it gives each verdict
#[test]
fn any_before_a_match_stops_the_assume_as_tlc_does() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(dir.path().join("Rj.cfg"), "INIT Init\nNEXT Next\n").expect("write Rj.cfg");
    for (set, want, says) in [
        (
            r#"{Any, "a"}"#,
            10,
            // the value on its own line, as TLC prints it
            "Attempted to compare ANY with the value\n\"a\"",
        ),
        (r#"{"a", Any}"#, 0, "No error has been found"),
    ] {
        std::fs::write(
            dir.path().join("Rj.tla"),
            format!(
                "---- MODULE Rj ----\nEXTENDS TLC\nVARIABLE x\nASSUME \"a\" \\in {set}\nInit == x = 0\nNext == UNCHANGED x\n====\n"
            ),
        )
        .expect("write Rj.tla");
        let out = warpspec(&["check", "Rj.tla", "--cpu"])
            .current_dir(dir.path())
            .output()
            .expect("run warpspec");
        assert_eq!(out.status.code(), Some(want), "{set}: {}", stdout(&out));
        assert!(stdout(&out).contains(says), "{set}: {}", stdout(&out));
    }
}

/// An ASSUME on which TLC 1.8.0 with CommunityModules stops with an evaluation error (exit
/// 10), each checked against TLC: `Any` compared, a function where the Java takes a tuple
/// or record, a set whose members TLC cannot compare, and arguments of a type the Java
/// rejects
#[test]
fn review_rejections_exit_as_tlc_does() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    std::fs::create_dir(dir.path().join("adir")).expect("make adir");
    std::fs::write(
        dir.path().join("Rj.cfg"),
        "CONSTANT a_X = a_X\nINIT Init\nNEXT Next\n",
    )
    .expect("write Rj.cfg");
    for assume in [
        r##"Any \in {Any}"##,
        r##"Any \in {1}"##,
        r##"1 \in {Any}"##,
        r##"[Any -> {1}] = {}"##,
        r##"Any = {}"##,
        r##"{} = Any"##,
        r##"a_X = Any"##,
        r##"IOExec([i \in 1 .. 1 |-> "true"]).exitValue = 0"##,
        r##"IOExec(1 :> "true").exitValue = 0"##,
        r##"IOExec([[i \in 1 .. 1 |-> "true"] EXCEPT ![1] = "true"]).exitValue = 0"##,
        r##"IOExecTemplate(<<"echo", "%s">>, [i \in 1 .. 1 |-> "a"]).exitValue = 0"##,
        r##"SVGElemToString([k \in {"name", "attrs", "children", "innerText"} |-> IF k = "name" THEN "g" ELSE IF k = "attrs" THEN [a |-> "1"] ELSE IF k = "children" THEN <<>> ELSE ""]) # """##,
        r##"RandomSubset(0, {1, "a"}) = {}"##,
        r##"RandomSetOfSubsets(0, 0, {1, "a"}) = {}"##,
        r##"SetToSeq(<<1>>) = <<1>>"##,
        r##"CBORDeserialize(1) = 1"##,
        r##"CBORDeserialize("adir") = 1"##,
        r##"CBORSerialize(1, 2)"##,
        r##"CSVRead(1, "#", "nope.csv") = <<>>"##,
        r##"CSVWriteRecord([a |-> 1], "#", 1, "w.csv")"##,
        r##"ChiSquare(1, 2, "0.5")"##,
        r##"ChiSquare(<<1, 2>>, <<1, 2>>, 1)"##,
        r##"ChiSquare(<<1, 2>>, <<1, 2>>, "inf") \/ TRUE"##,
        r##"ChiSquare(<<1, 2>>, <<1, 2>>, "0x") \/ TRUE"##,
        r##"FromCBOR(<<217, 1, 2>> \o ToCBOR(<<(<<"zz">> :> "x") @@ (<<"aa">> :> 1), (<<"zz">> :> 3) @@ (<<"aa">> :> 2)>>)) # {}"##,
    ] {
        std::fs::write(
            dir.path().join("Rj.tla"),
            format!(
                "---- MODULE Rj ----\nEXTENDS Integers, Sequences, SequencesExt, TLC, IOUtils, CBOR, SVG, Statistics, Randomization, CSV\nCONSTANT a_X\nVARIABLE x\nASSUME {assume}\nInit == x = 0\nNext == UNCHANGED x\n====\n"
            ),
        )
        .expect("write Rj.tla");
        let out = warpspec(&["check", "Rj.tla", "--cpu"])
            .current_dir(dir.path())
            .output()
            .expect("run warpspec");
        assert_eq!(out.status.code(), Some(10), "{assume}: {}", stdout(&out));
    }
}

/// `warpspec check --simulate --seed N` passes explicit seed provenance to the generator, so a
/// fixed-seed `RandomElement` draw is refused identically to `warpspec tlc -simulate -seed N`
#[test]
fn check_simulate_seed_refuses_fixed_seed_random_element() {
    for backend in ["jit", "rustc"] {
        let out = run(&[
            "check",
            "tests/specs/tlc/SeedVerdict.tla",
            "--simulate",
            "--seed",
            "1",
            "--cpu",
            "--cpu-backend",
            backend,
            "--json",
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(1), "{backend}: {v}");
        assert_eq!(v["result"], "stopped", "{backend}: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("RandomElement under -seed 1"),
            "{backend}: {v}"
        );
    }
}

/// The JSON report and exit code of checking `tla` (module `name`) with `cfg` on `backend`
/// with one worker, written to `dir`
fn check_text(dir: &Path, name: &str, tla: &str, cfg: &str, backend: &str) -> (Option<i32>, Value) {
    let spec = dir.join(format!("{name}.tla"));
    let conf = dir.join(format!("{name}.cfg"));
    std::fs::write(&spec, tla).expect("write the spec");
    std::fs::write(&conf, cfg).expect("write the config");
    let out = run(&[
        "check",
        spec.to_str().expect("a UTF-8 path"),
        conf.to_str().expect("a UTF-8 path"),
        "--cpu",
        "--cpu-backend",
        backend,
        "--threads",
        "1",
        "--json",
    ]);
    (out.status.code(), json(&out))
}

/// UndirectedGraphs' ConnectedComponents, whose definition ranges over the infinite
/// `Seq(S)`, is computed as TLC's override computes it, on a graph a state holds and on a
/// constant one. TLC 2026.12.01 with CommunityModules: `Split` and `Const` hold over all 64
/// edge sets of 4 nodes (193 generated, depth 7, with CHECK_DEADLOCK FALSE), and `Apart`
/// fails first on the star `{{1, 2}, {1, 3}, {1, 4}}` (exit 12)
#[test]
fn connected_components_matches_tlcs_override() {
    let tla = "---- MODULE Cc ----
EXTENDS Naturals, FiniteSets, UndirectedGraphs
Nodes == 1..4
Edges == {{a, b} : a \\in Nodes, b \\in Nodes} \\ {{n} : n \\in Nodes}
Fixed == [node |-> Nodes, edge |-> {{1, 2}, {3}}]
VARIABLES es, cc
Init == es = {} /\\ cc = ConnectedComponents([node |-> Nodes, edge |-> {}])
Next == \\E e \\in Edges \\ es :
          /\\ es' = es \\cup {e}
          /\\ cc' = ConnectedComponents([node |-> Nodes, edge |-> es'])
Split == Cardinality(cc) >= 2 \\/ Cardinality(es) >= 3
Apart == ~IsStronglyConnected([node |-> Nodes, edge |-> es])
Const == ConnectedComponents(Fixed) = {{1, 2}, {3}, {4}}
====
";
    let dir = tempfile::tempdir().expect("a temporary directory");
    for backend in ["jit", "rustc"] {
        let (code, v) = check_text(
            dir.path(),
            "Cc",
            tla,
            "INIT Init\nNEXT Next\nINVARIANT Split Const\nCHECK_DEADLOCK FALSE\n",
            backend,
        );
        assert_eq!(code, Some(0), "{backend}: {v}");
        assert_eq!(counts(&v), (64, 193, 7), "{backend}: {v}");

        let (code, v) = check_text(
            dir.path(),
            "Cc",
            tla,
            "INIT Init\nNEXT Next\nINVARIANT Apart\n",
            backend,
        );
        assert_eq!(code, Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Apart", "{backend}: {v}");
        let trace: Vec<&str> = v["trace"]
            .as_array()
            .unwrap_or_else(|| panic!("{backend}: no trace: {v}"))
            .iter()
            .map(|s| s["tla"]["es"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(
            trace,
            [
                "{}",
                "{{1, 2}}",
                "{{1, 2}, {1, 3}}",
                "{{1, 2}, {1, 3}, {1, 4}}"
            ],
            "{backend}: {v}"
        );
    }
}

/// An IF between two sequences of records whose joined type needs more words than either
/// arm's carrier, as KeyValueStore's MCKVsnap builds: each arm is recast to the joined type.
/// TLC 2026.12.01: `Inv` fails at depth 13 on x = 0 after 13 generated and 13 distinct states
#[test]
fn an_if_between_sequences_joins_into_a_wider_carrier() {
    let tla = "---- MODULE IfJoin ----
EXTENDS Naturals, Sequences
VARIABLES x, a, b
Init == x = 0 /\\ a = <<>> /\\ b = <<>>
Next == /\\ x' = (x + 1) % 4
        /\\ a' = IF Len(a) < 12 THEN Append(a, [op |-> \"r\", v |-> x]) ELSE a
        /\\ b' = IF Len(b) < 3 THEN Append(b, [op |-> IF x = 1 THEN \"w\" ELSE \"r\", v |-> x]) ELSE b
Pick == IF x = 0 THEN a ELSE b
Inv == Len(Pick) = 0 \\/ Pick[Len(Pick)].v # 3 \\/ Len(Pick) # 12
====
";
    let dir = tempfile::tempdir().expect("a temporary directory");
    for backend in ["jit", "rustc"] {
        let (code, v) = check_text(
            dir.path(),
            "IfJoin",
            tla,
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            backend,
        );
        assert_eq!(code, Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
        let xs: Vec<&str> = v["trace"]
            .as_array()
            .unwrap_or_else(|| panic!("{backend}: no trace: {v}"))
            .iter()
            .map(|s| s["tla"]["x"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(xs.len(), 13, "{backend}: {v}");
        assert_eq!(xs.last(), Some(&"0"), "{backend}: {v}");
        let s = &v["runner"]["stopped_bfs"];
        assert_eq!(
            (s["distinct"].as_u64(), s["generated"].as_u64()),
            (Some(13), Some(13)),
            "{backend}: {v}"
        );
    }
}
