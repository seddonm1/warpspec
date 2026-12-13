//! The emitted PTX, run on the host simulator, against `warpspec_lir::interp`: the
//! differential fuzz cases of warpspec-lir (lir/tests/diff_fuzz), and over every checked-in
//! model (model/gen, and ptx/fixtures for what model/gen lacks, such as 128-bit integers and
//! a VIEW)
//! each entry point on reachable states and on those states with random bits flipped, then
//! whole searches through the real kernels, with the exact visited table and with the compact
//! set; [`trace_sim`] runs the pruned checks, the counterexample kernels and the
//! simulation's. `WARPSPEC_PTX_MODELS`, directories of generated models separated as PATH is,
//! adds models too large to check in, such as WideSeq's

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use warpspec_lir::interp::{self, Interp, Value};
use warpspec_lir::ir::{Int, Module};

use crate::Target;
use crate::isa::{Body, Class, Function, Inst, It, Kind, Module as Ptx, Reg, Src};
use crate::kernels::{
    ERR_DEADLOCK, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INVARIANT, ERR_TABLE_FULL, abi,
};
use crate::lower::{DataSet, ModuleCx, Val, reg_bits, translate};
use crate::test_support::{Machine, Stop};
use crate::wide;

// shared with warpspec-lir's differential tests, which use only part of each
#[allow(dead_code)]
#[path = "../../lir/tests/diff_fuzz/case.rs"]
mod case;
#[allow(dead_code)]
#[path = "../../lir/tests/diff_fuzz/curated.rs"]
mod curated;
#[allow(dead_code)]
#[path = "../../lir/tests/diff_fuzz/random.rs"]
mod random;

fn models() -> Vec<(String, Module)> {
    let rs_in = |dir: &Path| -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.expect("an entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "rs"))
            .collect();
        paths.sort();
        paths
    };
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = rs_in(&here.join("../../model/gen"));
    assert!(paths.len() >= 30, "{paths:?}");
    paths.extend(rs_in(&here.join("fixtures")));
    if let Some(dirs) = std::env::var_os("WARPSPEC_PTX_MODELS") {
        for d in std::env::split_paths(&dirs) {
            paths.extend(rs_in(&d));
        }
    }
    paths
        .iter()
        .map(|p| {
            let name = p
                .file_stem()
                .expect("a name")
                .to_string_lossy()
                .into_owned();
            let src = std::fs::read_to_string(p).expect("read the model");
            let m = warpspec_lir::lower(&src).unwrap_or_else(|b| panic!("{name}: {b}"));
            (name, m)
        })
        .collect()
}

/// The kernels `emit` builds, optimizer included, as instructions the simulator runs; the
/// tests compare them with the interpreter of the unoptimized module
fn ptx(m: &Module) -> Ptx {
    crate::kernels::module(m, Target::new(89).expect("sm_89")).expect("the kernels")
}

fn state(s: &[u64]) -> Value {
    Value::Array(
        s.iter()
            .map(|&w| Value::Int(Int::U64, i128::from(w)))
            .collect(),
    )
}

fn words(v: &Value) -> Vec<u64> {
    let Value::Array(ws) = v else {
        panic!("a state: {v:?}")
    };
    ws.iter()
        .map(|w| w.bits().expect("a word") as u64)
        .collect()
}

fn scalar(v: &Value) -> u64 {
    v.bits().expect("a scalar") as u64
}

mod trace_sim;

/// One sink event recorded by [`Rec`] in emission order, paired with `Rec::generated`
#[derive(Clone, Copy)]
enum RecEvent {
    Emit { idx: usize, at_gen: u64 },
    Pruned { code: u32, at_gen: u64 },
    Overflow { at_gen: u64 },
}

/// What `successors` reports, as the interpreter runs it
#[derive(Default)]
struct Rec {
    generated: u64,
    overflow: bool,
    emitted: Vec<Vec<u64>>,
    /// The codes of the failed checks on pruned successors, which only a module lowered with
    /// those checks reports
    pruned: Vec<u32>,
    /// Each pruned check code paired with how many kept successors were emitted before it
    pruned_at: Vec<(usize, u32)>,
    /// All events in emission order
    events: Vec<RecEvent>,
}

impl interp::Sink for Rec {
    fn generated(&mut self) {
        self.generated += 1;
    }
    fn overflow(&mut self) {
        self.overflow = true;
        self.events.push(RecEvent::Overflow {
            at_gen: self.generated,
        });
    }
    fn emit(&mut self, s: Value) {
        let idx = self.emitted.len();
        self.emitted.push(words(&s));
        self.events.push(RecEvent::Emit {
            idx,
            at_gen: self.generated,
        });
    }

    fn pruned(&mut self, code: u32) {
        self.pruned_at.push((self.emitted.len(), code));
        self.pruned.push(code);
        self.events.push(RecEvent::Pruned {
            code,
            at_gen: self.generated,
        });
    }
}

/// A call's result: a value, or a panic of a release build
fn interp_call(it: &Interp, f: &str, s: &[u64], sink: Option<&mut Rec>) -> Option<Value> {
    let sink = sink.map(|r| r as &mut dyn interp::Sink);
    match it.call(f, &mut [state(s)], sink) {
        Ok(v) => Some(v),
        Err(interp::Error::Panic(_)) => None,
        Err(e) => panic!("{f}: {e}"),
    }
}

fn sim<T>(r: Result<T, Stop>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(Stop::Trap) => None,
        Err(e) => panic!("the simulator stopped: {e:?}"),
    }
}

/// A small deterministic generator, so a failure reproduces
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Up to `n` states reachable from Init, breadth first, then each with a random bit flipped
fn sample(m: &Module, it: &Interp, n: usize) -> Vec<Vec<u64>> {
    let w = m.meta.words as usize;
    let mut seen = HashSet::new();
    let mut queue: std::collections::VecDeque<Vec<u64>> =
        m.meta.init.chunks(w).map(<[u64]>::to_vec).collect();
    let mut out = Vec::new();
    while let Some(s) = queue.pop_front() {
        if out.len() >= n {
            break;
        }
        if !seen.insert(s.clone()) {
            continue;
        }
        let mut rec = Rec::default();
        if interp_call(it, "successors", &s, Some(&mut rec)).is_some() {
            queue.extend(rec.emitted);
        }
        out.push(s);
    }
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let flipped: Vec<Vec<u64>> = out
        .iter()
        .map(|s| {
            let mut t = s.clone();
            let bit = rng.next() % (64 * w as u64);
            t[(bit / 64) as usize] ^= 1 << (bit % 64);
            t
        })
        .collect();
    out.extend(flipped);
    out
}

/// What one state gives under one build: fingerprint, invariant code, and from `successors`
/// the counters a level kernel flushes and the states it emitted
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    fingerprint: Option<u64>,
    invariants: Option<u64>,
    successors: Option<([u64; 5], Vec<Vec<u64>>)>,
}

/// Synthetic fingerprints and invariant codes for the `k`th emit of a state on a 4-slot table
/// with a 2-slot frontier, so `ws_expand`'s inlined emit path exercises new states, duplicates,
/// invariant failure folding (including high-bit eval errors), frontier overflow, table full,
/// and skipping probes once the table fills
const OUTCOME_TABLE_CAP: u64 = 4;
const OUTCOME_NEXT_CAP: u64 = 2;

fn made_up_fp(k: u64) -> u64 {
    match k {
        0 | 1 => 1,
        _ => k,
    }
}

fn made_up_inv(added_idx: u64) -> u64 {
    [0, 1 << 30 | 2, 5, 3][(added_idx % 4) as usize]
}

fn interp_outcome(m: &Module, it: &Interp, s: &[u64]) -> Outcome {
    let mut rec = Rec::default();
    let successors = interp_call(it, "successors", s, Some(&mut rec)).map(|n| {
        let mut st = [rec.generated, rec.emitted.len() as u64, 0, 0, 0];
        let mut inv = 0;
        let mut table = HashSet::new();
        let mut next_len = 0u64;
        // the kernel counts every emit, but skips probing once the table is full
        let mut emitted = Vec::new();
        for (k, t) in rec.emitted.into_iter().enumerate() {
            if st[3] & ERR_TABLE_FULL != 0 {
                break;
            }
            emitted.push(t);
            let fp = made_up_fp(k as u64);
            if table.contains(&fp) {
                continue;
            }
            if table.len() as u64 >= OUTCOME_TABLE_CAP {
                st[3] |= ERR_TABLE_FULL;
                continue;
            }
            table.insert(fp);
            let code = made_up_inv(st[2]);
            st[2] += 1;
            if code != 0 {
                st[3] |= ERR_INVARIANT;
                inv = if inv == 0 { code } else { inv.min(code) };
            }
            if next_len >= OUTCOME_NEXT_CAP {
                st[3] |= ERR_FRONTIER_FULL;
            }
            next_len += 1;
        }
        if rec.overflow {
            st[3] |= ERR_ENCODING;
        }
        if scalar(&n) == 0 && m.meta.check_deadlock {
            st[3] |= ERR_DEADLOCK;
        }
        if inv != 0 {
            st[4] = 0xffff_ffff - inv;
        }
        (st, emitted)
    });
    Outcome {
        fingerprint: interp_call(it, "fingerprint", s, None).map(|v| scalar(&v)),
        invariants: interp_call(it, "invariants_hold", s, None).map(|v| scalar(&v)),
        successors,
    }
}

fn ptx_outcome(p: &Ptx, w: u64, flags: u64, s: &[u64]) -> Outcome {
    let emitted = RefCell::new(Vec::new());
    let checked = std::cell::Cell::new(0u64);
    let mut mc = Machine::new(p);
    let fingerprint = sim(mc.call("ws_fingerprint", s)).map(|v| v.expect("a value"));
    let invariants = sim(mc.call("ws_invariants", s)).map(|v| v.expect("a value"));
    mc.hook(
        crate::kernels::FINGERPRINT_FN,
        Box::new(|_, args| {
            let mut e = emitted.borrow_mut();
            let k = e.len() as u64;
            e.push(args.to_vec());
            made_up_fp(k)
        }),
    );
    mc.hook(
        crate::kernels::INVARIANTS_FN,
        Box::new(|_, _| {
            let n = checked.get();
            checked.set(n + 1);
            made_up_inv(n)
        }),
    );
    let cur = mc.mem.buffer(w);
    mc.mem.write_words(cur, s);
    let (next, next_len, table, stats) = (
        mc.mem.buffer(OUTCOME_NEXT_CAP * w),
        mc.mem.buffer(1),
        mc.mem.buffer(OUTCOME_TABLE_CAP),
        mc.mem.buffer(5),
    );
    let ran = sim(mc.launch(
        "ws_expand",
        &[
            cur,
            1,
            next,
            next_len,
            OUTCOME_NEXT_CAP,
            table,
            OUTCOME_TABLE_CAP,
            stats,
            0,
            flags,
        ],
        1,
    ));
    let successors = ran.map(|()| {
        let st: [u64; 5] = mc.mem.words(stats, 5).try_into().expect("5 words");
        (st, emitted.take())
    });
    Outcome {
        fingerprint,
        invariants,
        successors,
    }
}

#[test]
fn entry_points_match_the_interpreter() {
    let mut failed = Vec::new();
    let mut checked = 0;
    for (name, m) in models() {
        let it = Interp::new(&m).expect("an interpreter");
        let p = ptx(&m);
        for s in sample(&m, &it, 60) {
            let (want, got) = (
                interp_outcome(&m, &it, &s),
                ptx_outcome(
                    &p,
                    m.meta.words,
                    u64::from(m.meta.check_deadlock) * abi::FLAG_DEADLOCK,
                    &s,
                ),
            );
            checked += 1;
            if want != got {
                failed.push(format!(
                    "{name} {s:x?}:\n  interp {want:?}\n  ptx    {got:?}"
                ));
                break;
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert!(checked > 3000, "{checked} states");
}

/// The counters after a launch: stats words, then the next frontier
type Level = ([u64; 5], Vec<u64>);

/// A search as the kernels run it, on the interpreter: the level table and its counters as
/// the expand kernel keeps them, level by level, until a level reports an error, a panic stops
/// it (`None`), the frontier empties or `limit` states are found
fn interp_search(m: &Module, it: &Interp, limit: u64, deadlock: bool) -> Vec<Option<Level>> {
    let w = m.meta.words as usize;
    let mut table = HashSet::new();
    let mut st = [0u64; 5];
    // shared by the emit closure and the pruned checks, which fold into it alike
    let inv = std::cell::Cell::new(0u64);
    let mut levels = Vec::new();
    let mut cur: Vec<Vec<u64>> = m.meta.init.chunks(w).map(<[u64]>::to_vec).collect();
    let mut seeding = true;
    loop {
        let mut next = Vec::new();
        let mut panicked = false;
        let mut emit = |t: Vec<u64>, st: &mut [u64; 5], next: &mut Vec<u64>| -> bool {
            st[1] += 1;
            let Some(fp) = interp_call(it, "fingerprint", &t, None) else {
                return false;
            };
            if !table.insert(scalar(&fp)) {
                return true;
            }
            st[2] += 1;
            let Some(c) = interp_call(it, "invariants_hold", &t, None) else {
                return false;
            };
            let c = scalar(&c);
            if c != 0 {
                st[3] |= ERR_INVARIANT;
                inv.set(if inv.get() == 0 { c } else { inv.get().min(c) });
            }
            next.extend(t);
            true
        };
        'states: for s in &cur {
            if seeding {
                if !emit(s.clone(), &mut st, &mut next) {
                    panicked = true;
                    break;
                }
                continue;
            }
            let mut rec = Rec::default();
            let Some(n) = interp_call(it, "successors", s, Some(&mut rec)) else {
                panicked = true;
                break;
            };
            st[0] += rec.generated;
            if rec.overflow {
                st[3] |= ERR_ENCODING;
            }
            // a pruned successor's failure, as host/src/generated.rs PrunedFail folds it
            let (trunc, prop) = (m.meta.pruned_truncated, m.meta.pruned_property);
            for c in rec.pruned {
                if trunc != 0 && c == trunc {
                    st[3] |= ERR_ENCODING;
                } else if c & prop == 0 {
                    st[3] |= ERR_INVARIANT;
                    let c = u64::from(c);
                    inv.set(if inv.get() == 0 { c } else { inv.get().min(c) });
                }
            }
            if scalar(&n) == 0 && deadlock {
                st[3] |= ERR_DEADLOCK;
            }
            for t in rec.emitted {
                if !emit(t, &mut st, &mut next) {
                    panicked = true;
                    break 'states;
                }
            }
        }
        if panicked {
            levels.push(None);
            return levels;
        }
        seeding = false;
        if inv.get() != 0 {
            st[4] = 0xffff_ffff - inv.get();
        }
        levels.push(Some((st, next.clone())));
        if st[3] != 0 || next.is_empty() || table.len() as u64 >= limit {
            return levels;
        }
        cur = next.chunks(w).map(<[u64]>::to_vec).collect();
    }
}

/// The counter's sole variable is its identity VIEW. OnlyInc fails on the
/// reset to the already visited initial state, which adds no frontier entry.
#[test]
fn a_view_step_is_checked_before_duplicate_elimination() {
    let mut m =
        warpspec_lir::lower(include_str!("../../../model/gen/live_counter_action.rs")).unwrap();
    m.meta.view = true;
    m.meta.dense_key_bits = 0;
    let kernels = ptx(&m);
    let mut mc = Machine::new(&kernels);
    let cur = mc.mem.buffer(1);
    let next = mc.mem.buffer(8);
    let len = mc.mem.buffer(1);
    let table = mc.mem.buffer(16);
    let stats = mc.mem.buffer(5);
    let fps = mc.mem.buffer(8);
    let keys = mc.mem.buffer(8);
    mc.mem.write_words(cur, &m.meta.init);
    sim(mc.launch(
        "ws_seed",
        &[cur, 1, next, len, 8, table, 16, stats, 0, 0],
        1,
    ))
    .unwrap();
    assert_eq!(mc.mem.words(stats, 5)[3], 0);
    for (parent, count, err) in [(0, 1, 0), (3, 0, warpspec_abi::ERR_ACTION)] {
        mc.mem.write_words(cur, &[parent]);
        mc.mem.write_words(len, &[0]);
        mc.mem.write_words(stats, &[0; 5]);
        sim(mc.launch(
            "ws_expand_sym",
            &[cur, 0, 1, next, fps, keys, len, 8, table, 16, stats, 0],
            1,
        ))
        .unwrap();
        assert_eq!(mc.mem.words(len, 1), [count]);
        assert_eq!(mc.mem.words(stats, 5), [1, 1, 0, err, 0]);
    }
}

/// The same search through the PTX kernels on the simulator, each level on at most
/// `threads` threads, which then loop over the level grid-stride
fn ptx_search(m: &Module, p: &Ptx, limit: u64, flags: u64, threads: u64) -> Vec<Option<Level>> {
    ptx_search_in(m, p, limit, flags, threads, 8 * limit).0
}

/// [`ptx_search`] on a table of `slots` words, a fingerprint table's slots or under
/// `FLAG_DENSE` the bitmap's u64 words, with the table's words once it stops
fn ptx_search_in(
    m: &Module,
    p: &Ptx,
    limit: u64,
    flags: u64,
    threads: u64,
    slots: u64,
) -> (Vec<Option<Level>>, Vec<u64>) {
    let w = m.meta.words;
    let frontier = 4 * limit;
    let mut mc = Machine::new(p);
    let cur = mc.mem.buffer(frontier * w);
    let next = mc.mem.buffer(frontier * w);
    let (next_len, table, stats) = (mc.mem.buffer(1), mc.mem.buffer(slots), mc.mem.buffer(5));
    let init = &m.meta.init;
    let mut n = init.len() as u64 / w;
    mc.mem.write_words(cur, init);
    let mut kernel = "ws_seed";
    let mut levels = Vec::new();
    loop {
        mc.mem.zero(next_len, 1);
        let ran = mc.launch(
            kernel,
            &[
                cur, n, next, next_len, frontier, table, slots, stats, 0, flags,
            ],
            n.min(threads).max(1),
        );
        if sim(ran).is_none() {
            levels.push(None);
            return (levels, mc.mem.words(table, slots));
        }
        kernel = "ws_expand";
        let st: [u64; 5] = mc.mem.words(stats, 5).try_into().expect("5 words");
        n = mc.mem.words(next_len, 1)[0];
        assert!(n <= frontier, "frontier overflow");
        let states = mc.mem.words(next, n * w);
        levels.push(Some((st, states.clone())));
        let distinct = st[2];
        if st[3] != 0 || n == 0 || distinct >= limit {
            return (levels, mc.mem.words(table, slots));
        }
        mc.mem.write_words(cur, &states);
    }
}

/// The compact-set search (--compact) through the PTX kernels, invariants checked by
/// `ws_check` after the filter: each level's states after the filter, then the distinct count,
/// or the reason it stopped
fn ptx_compact_search(m: &Module, p: &Ptx, limit: u64, nb: u64) -> (Vec<Vec<u64>>, u64) {
    let w = m.meta.words;
    let (frontier, slots) = (4 * limit, 8 * limit);
    let mut mc = Machine::new(p);
    let set = mc.mem.buffer(nb * 8);
    let cur = mc.mem.buffer(frontier * w);
    let cand = mc.mem.buffer(frontier * w);
    let next = mc.mem.buffer(frontier * w);
    let (cand_len, next_len, table) = (mc.mem.buffer(1), mc.mem.buffer(1), mc.mem.buffer(slots));
    let (stats, fstats) = (mc.mem.buffer(5), mc.mem.buffer(4));
    let init = &m.meta.init;
    let n_init = init.len() as u64 / w;
    mc.mem.write_words(cur, init);
    let defer = abi::FLAG_DEFER_INV;
    let level = [
        cur, n_init, cand, cand_len, frontier, table, slots, stats, 0, defer,
    ];
    sim(mc.launch("ws_seed", &level, n_init)).expect("the seed runs");
    let mut levels = Vec::new();
    loop {
        let st = mc.mem.words(stats, 5);
        assert_eq!(st[3], 0, "an error in a level the exact search passed");
        let n_cand = mc.mem.words(cand_len, 1)[0];
        mc.mem.zero(next_len, 1);
        let filter = [cand, n_cand, next, next_len, frontier, set, nb, fstats];
        sim(mc.launch("ws_filter", &filter, n_cand)).expect("the filter runs");
        let n_next = mc.mem.words(next_len, 1)[0];
        let f = mc.mem.words(fstats, 4);
        assert_eq!(f[3], 0, "the filter's error bits");
        sim(mc.launch("ws_check", &[next, n_next, stats], n_next)).expect("the check runs");
        let st = mc.mem.words(stats, 5);
        assert_eq!(
            st[3], 0,
            "an invariant failed in a level the exact search passed"
        );
        sim(mc.launch("ws_vinsert", &[next, n_next, set, nb, fstats], n_next))
            .expect("the insert runs");
        let f = mc.mem.words(fstats, 4);
        assert_eq!((f[0], f[3]), (0, 0), "the compact set lost a state");
        let states = mc.mem.words(next, n_next * w);
        levels.push(states.clone());
        if n_next == 0 || f[2] >= limit {
            return (levels, f[2]);
        }
        mc.mem.zero(table, slots);
        mc.mem.zero(cand_len, 1);
        mc.mem.write_words(cur, &states);
        let level = [
            cur, n_next, cand, cand_len, frontier, table, slots, stats, 0, defer,
        ];
        sim(mc.launch("ws_expand", &level, n_next)).expect("the expand runs");
    }
}

#[test]
fn searches_match_the_interpreter() {
    const LIMIT: u64 = 400;
    let mut failed = Vec::new();
    let mut compared = 0;
    for (name, m) in models() {
        let it = Interp::new(&m).expect("an interpreter");
        let p = ptx(&m);
        let dl = m.meta.check_deadlock;
        let want = interp_search(&m, &it, LIMIT, dl);
        let got = ptx_search(&m, &p, LIMIT, u64::from(dl) * abi::FLAG_DEADLOCK, u64::MAX);
        if want != got {
            let at = want.iter().zip(&got).position(|(a, b)| a != b);
            failed.push(format!(
                "{name}: levels {} vs {}, first difference at {at:?}: {:?} vs {:?}",
                want.len(),
                got.len(),
                at.map(|i| &want[i]),
                at.map(|i| &got[i]),
            ));
            continue;
        }
        compared += 1;

        // a search with no error and no panic runs the compact set the same way
        let clean = want
            .iter()
            .all(|l| matches!(l, Some((st, _)) if st[3] == 0));
        if clean && want.len() > 1 {
            let (levels, distinct) = ptx_compact_search(&m, &p, LIMIT, 256);
            let exact: Vec<Vec<u64>> = want.iter().map(|l| l.clone().expect("a level").1).collect();
            let found = want.last().expect("a level").as_ref().expect("a level").0[2];
            if levels != exact || distinct != found {
                failed.push(format!(
                    "{name}: compact search found {distinct} in {} levels, exact {found} in {}",
                    levels.len(),
                    exact.len()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert!(compared >= 30, "{compared} models");
}

/// Every model with a dense key searched with `FLAG_DENSE` sets bits in a bitmap of
/// `2^DENSE_KEY_BITS` bits in place of probing a fingerprint table, and must find the
/// interpreter's levels state for state: the same counts, frontiers and errors. A bitmap one
/// word long holds only keys below 64, so a search that reaches a larger key stops with
/// `ERR_TABLE_FULL` instead of setting a bit that belongs to another state
#[test]
fn dense_searches_match_the_interpreter_and_a_short_bitmap_fills() {
    const LIMIT: u64 = 400;
    let mut failed = Vec::new();
    let (mut compared, mut filled) = (0, 0);
    for (name, m) in models() {
        let bits = m.meta.dense_key_bits;
        // the simulator zeroes the bitmap word by word, so keep to widths it zeroes quickly
        if bits == 0 || bits > 22 || m.meta.words != 1 {
            continue;
        }
        let it = Interp::new(&m).expect("an interpreter");
        let p = ptx(&m);
        let dl = m.meta.check_deadlock;
        let flags = (u64::from(dl) * abi::FLAG_DEADLOCK) | abi::FLAG_DENSE;
        let want = interp_search(&m, &it, LIMIT, dl);
        let words = (1u64 << bits).div_ceil(64);
        let (got, bitmap) = ptx_search_in(&m, &p, LIMIT, flags, u64::MAX, words);
        if want != got {
            let at = want.iter().zip(&got).position(|(a, b)| a != b);
            failed.push(format!(
                "{name}: dense levels {} vs {}, first difference at {at:?}: {:?} vs {:?}",
                want.len(),
                got.len(),
                at.map(|i| &want[i]),
                at.map(|i| &got[i]),
            ));
            continue;
        }
        // the bitmap holds a bit at each state's own word, and nothing else
        let mut keys: Vec<u64> = m.meta.init.clone();
        keys.extend(
            want.iter()
                .flatten()
                .flat_map(|(_, states)| states.iter().copied()),
        );
        let set = |k: u64| bitmap[(k >> 6) as usize] >> (k & 63) & 1 == 1;
        let ones: u64 = bitmap.iter().map(|w| u64::from(w.count_ones())).sum();
        let distinct = want
            .last()
            .and_then(Option::as_ref)
            .map_or(0, |(st, _)| st[2]);
        if !keys.iter().all(|&k| set(k)) || ones != distinct {
            failed.push(format!(
                "{name}: {ones} bits set for {distinct} distinct states"
            ));
            continue;
        }
        compared += 1;
        let reaches_past_64 = want
            .iter()
            .flatten()
            .any(|(_, states)| states.iter().any(|&k| k >= 64));
        let init_below_64 = m.meta.init.iter().all(|&k| k < 64);
        if reaches_past_64 && init_below_64 {
            let (short, _) = ptx_search_in(&m, &p, LIMIT, flags, u64::MAX, 1);
            let last = short.last().and_then(Option::as_ref).map(|(st, _)| st[3]);
            if last.is_none_or(|e| e & ERR_TABLE_FULL == 0) {
                failed.push(format!("{name}: a one-word bitmap ended with {last:?}"));
            } else {
                filled += 1;
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert!(compared >= 10, "{compared} dense models");
    assert!(filled >= 1, "no model filled a one-word bitmap");
}

/// The totals of a finished search: stats words, depth and widest level
type Totals = ([u64; 5], u64, u64);

/// What the level-by-level search found, when it ran to its end clean before `limit`
fn finished_clean(levels: &[Option<Level>], w: u64, limit: u64) -> Option<Totals> {
    let mut depth = 0;
    let mut widest = 0;
    for l in levels {
        let (st, next) = l.as_ref()?;
        if st[3] != 0 {
            return None;
        }
        let n = next.len() as u64 / w;
        if n > 0 {
            depth += 1;
            widest = widest.max(n);
        }
    }
    let (st, next) = levels.last()?.as_ref()?;
    (next.is_empty() && st[2] < limit).then_some((*st, depth, widest))
}

/// The batched search as warpspec-cuda's host drives it, on the simulator: levels queued
/// `batch` at a time, each an expand that reads its size from the control words and a
/// `ws_step`, every expand on 3 threads; between batches a table that paused the search (at
/// `grow_at(slots)` states) or filled mid-level doubles through `ws_rehash`, and a filled
/// level runs again from its snapshot. The totals and how many times the table grew
fn ptx_batched_search(
    m: &Module,
    p: &Ptx,
    limit: u64,
    start_slots: u64,
    grow_at: impl Fn(u64) -> u64,
) -> (Totals, u32) {
    const BATCH: u64 = 4;
    let w = m.meta.words;
    let frontier = 4 * limit;
    let mut mc = Machine::new(p);
    let front = [mc.mem.buffer(frontier * w), mc.mem.buffer(frontier * w)];
    let (next_len, stats) = (mc.mem.buffer(1), mc.mem.buffer(5));
    let ctl = mc.mem.buffer(abi::CTL_WORDS as u64);
    let mut slots = start_slots;
    let mut table = mc.mem.buffer(slots);
    let init = &m.meta.init;
    let n_init = init.len() as u64 / w;
    mc.mem.write_words(front[0], init);
    let mut level = 0u64;
    let mut grows = 0;
    loop {
        for _ in 0..BATCH {
            let (cur, next) = (
                front[(level % 2) as usize],
                front[((level + 1) % 2) as usize],
            );
            let (kernel, n, c, threads) = if level == 0 {
                ("ws_seed", n_init, 0, n_init)
            } else {
                ("ws_expand", 0, ctl, 3)
            };
            let args = [cur, n, next, next_len, frontier, table, slots, stats, c, 0];
            sim(mc.launch(kernel, &args, threads)).expect("the level runs");
            let step = [next_len, stats, ctl, grow_at(slots), u64::MAX];
            sim(mc.launch("ws_step", &step, 1)).expect("the step runs");
            level += 1;
        }
        let c = mc.mem.words(ctl, abi::CTL_WORDS as u64);
        if c[abi::CTL_STOPPED] == 0 {
            continue;
        }
        let st = mc.mem.words(stats, 5);
        let paused = c[abi::CTL_STOPPED] == abi::STOP_PAUSE;
        let refill = st[3] == ERR_TABLE_FULL;
        if !(paused || refill) {
            assert_eq!(st[3], 0, "a clean search stopped on an error");
            let st: [u64; 5] = st.try_into().expect("5 words");
            return ((st, c[abi::CTL_DEPTH], c[abi::CTL_WIDEST]), grows);
        }
        let grown = mc.mem.buffer(2 * slots);
        let moved = mc.mem.buffer(4);
        let args = [table, slots, grown, 2 * slots, moved];
        sim(mc.launch("ws_rehash", &args, 5)).expect("the rehash runs");
        assert_eq!(mc.mem.words(moved, 4), [st[2], 0, 0, 0], "the rehash");
        (table, slots) = (grown, 2 * slots);
        grows += 1;
        if refill {
            let snap = &c[abi::CTL_SNAP..abi::CTL_SNAP + 2];
            mc.mem.write_words(stats, snap);
            mc.mem.write_words(stats + 24, &[0]);
        }
        mc.mem.write_words(ctl + 8 * abi::CTL_STOPPED as u64, &[0]);
        level = c[abi::CTL_DEPTH];
    }
}

/// Levels queued with no host round trip, sized by `ws_step`, find what the level-by-level
/// search finds, with a table that grows from 4 slots both before a level, once half full,
/// and after a level that filled it, which then runs again
#[test]
fn batched_searches_grow_the_table_and_match_the_interpreter() {
    const LIMIT: u64 = 300;
    let mut compared = 0;
    for (name, m) in models() {
        let it = Interp::new(&m).expect("an interpreter");
        let Some(want) = finished_clean(&interp_search(&m, &it, LIMIT, false), m.meta.words, LIMIT)
        else {
            continue;
        };
        let p = ptx(&m);
        let (got, grows) = ptx_batched_search(&m, &p, LIMIT, 4, |slots| slots / 2);
        assert_eq!(got, want, "{name}: paused growth");
        assert!(want.0[2] <= 2 || grows > 0, "{name}: the table never grew");
        let (got, _) = ptx_batched_search(&m, &p, LIMIT, 4, |_| u64::MAX);
        assert_eq!(got, want, "{name}: refilled levels");
        compared += 1;
    }
    assert!(compared >= 10, "{compared} models");
}

/// `p_flags` decides deadlock at run time, the same kernels reporting one with
/// FLAG_DEADLOCK and none without it, and an expand on fewer threads than its level covers
/// every state grid-stride
#[test]
fn deadlock_is_a_runtime_flag_and_levels_loop_grid_stride() {
    // the frontier, 4 * LIMIT states, holds every model's Init
    const LIMIT: u64 = 300;
    let (mut dead, mut compared) = (0, 0);
    for (name, m) in models() {
        let it = Interp::new(&m).expect("an interpreter");
        let p = ptx(&m);
        for deadlock in [false, true] {
            let want = interp_search(&m, &it, LIMIT, deadlock);
            let flags = if deadlock { abi::FLAG_DEADLOCK } else { 0 };
            // three threads take a level's states in another order than one at a time, and
            // under SYMMETRY the order picks which member of an orbit a level keeps
            let sorted = |ls: Vec<Option<Level>>| {
                let w = m.meta.words as usize;
                ls.into_iter()
                    .map(|l| {
                        l.map(|(st, next)| {
                            if m.meta.symmetry {
                                return (st, vec![next.len() as u64]);
                            }
                            let mut states: Vec<&[u64]> = next.chunks(w).collect();
                            states.sort_unstable();
                            (st, states.concat())
                        })
                    })
                    .collect::<Vec<_>>()
            };
            let (got, exp) = (
                sorted(ptx_search(&m, &p, LIMIT, flags, 3)),
                sorted(want.clone()),
            );
            let at = got.iter().zip(&exp).position(|(a, b)| a != b);
            assert!(
                got == exp,
                "{name}: deadlock {deadlock}: {} vs {} levels, first difference at {at:?}: {:?} vs {:?}",
                got.len(),
                exp.len(),
                at.map(|i| got[i].as_ref().map(|l| l.0)),
                at.map(|i| exp[i].as_ref().map(|l| l.0)),
            );
            let last = want.last().and_then(|l| l.as_ref()).map(|(st, _)| st[3]);
            if deadlock && last.is_some_and(|e| e & ERR_DEADLOCK != 0) {
                dead += 1;
                let off = interp_search(&m, &it, LIMIT, false);
                assert!(
                    off.iter()
                        .flatten()
                        .all(|(st, _)| st[3] & ERR_DEADLOCK == 0),
                    "{name}: a deadlock without the flag"
                );
            }
        }
        compared += 1;
    }
    assert!(dead >= 1, "no model deadlocks");
    assert!(compared >= 30, "{compared} models");
}

/// The emitted PTX names `%nctaid.x` for the grid-stride loops and never the cfg's
/// CHECK_DEADLOCK, which the kernels take at run time
#[test]
fn level_kernels_take_their_size_and_deadlock_at_run_time() {
    let (_, m) = models()
        .into_iter()
        .find(|(n, _)| n == "kvs_small")
        .expect("kvs_small");
    let text = crate::emit(&m, Target::parse("sm_80").expect("sm_80")).expect("PTX");
    for k in ["ws_seed", "ws_expand", "ws_step", "ws_rehash"] {
        assert!(text.contains(&format!(".entry {k}(")), "{k}");
    }
    assert!(text.contains("%nctaid.x"));
    assert!(text.contains("p_flags") && text.contains("p_ctl"));
}

/// A warp with no state of its level leaves before the warp reduction and the stats atomics:
/// the levels a batch queues after the search stopped, and the warps past a narrow level,
/// touch nothing. The simulator's threads are each lane 0 of their own block, so thread t
/// stands for a warp whose first index is t
#[test]
fn idle_warps_skip_the_stats_atomics() {
    let (_, m) = models()
        .into_iter()
        .find(|(n, _)| n == "kvs_small")
        .expect("kvs_small");
    let p = ptx(&m);
    let w = m.meta.words;
    let frontier = 64u64;
    let mut mc = Machine::new(&p);
    let (cur, next) = (mc.mem.buffer(frontier * w), mc.mem.buffer(frontier * w));
    let (next_len, stats, table) = (mc.mem.buffer(1), mc.mem.buffer(5), mc.mem.buffer(1 << 10));
    let ctl = mc.mem.buffer(abi::CTL_WORDS as u64);
    mc.mem.write_words(cur, &m.meta.init[..w as usize]);
    let mut c = vec![0; abi::CTL_WORDS];
    (c[abi::CTL_STOPPED], c[abi::CTL_N]) = (abi::STOP_DONE, 1);
    mc.mem.write_words(ctl, &c);
    let args = |kernel_ctl| {
        [
            cur,
            frontier,
            next,
            next_len,
            frontier,
            table,
            1 << 10,
            stats,
            kernel_ctl,
            0,
        ]
    };
    for k in ["ws_seed", "ws_expand"] {
        sim(mc.launch(k, &args(ctl), 64)).expect("the level runs");
    }
    sim(mc.launch("ws_rehash", &[table, 0, table, 1 << 10, stats], 64)).expect("the rehash runs");
    assert_eq!(
        mc.atomics, 0,
        "a stopped search's levels and an empty rehash flush nothing"
    );
    assert_eq!(mc.mem.words(stats, 5), [0; 5]);

    // one state on 64 threads: thread 0 inserts it, appends it and flushes its four counters
    let mut seed = args(0);
    seed[1] = 1;
    sim(mc.launch("ws_seed", &seed, 64)).expect("the seed runs");
    let st = mc.mem.words(stats, 5);
    assert_eq!(st[2], 1, "the seed adds its state");
    assert!(
        mc.atomics <= 8,
        "{} atomics from one busy thread",
        mc.atomics
    );
}

#[test]
fn fingerprints_kernel_matches_the_model() {
    let (name, m) = models()
        .into_iter()
        .find(|(n, _)| n == "kvs_small")
        .expect("kvs_small");
    let it = Interp::new(&m).expect("an interpreter");
    let states = sample(&m, &it, 50);
    let w = m.meta.words;
    let flat: Vec<u64> = states.concat();
    let n = states.len() as u64;
    let p = ptx(&m);
    let mut mc = Machine::new(&p);
    let (buf, out) = (mc.mem.buffer(n * w), mc.mem.buffer(n));
    mc.mem.write_words(buf, &flat);
    sim(mc.launch("ws_fingerprints", &[buf, n, out], n)).expect("runs");
    let want: Vec<u64> = states
        .iter()
        .map(|s| scalar(&interp_call(&it, "fingerprint", s, None).expect("a fingerprint")))
        .collect();
    assert_eq!(mc.mem.words(out, n), want, "{name}");
}

#[test]
fn targets_parse_to_the_nearest_known_arch() {
    let t = |a: &str| Target::parse(a).map(|t| (t.sm(), t.ptx_version()));
    assert_eq!(t("sm_89"), Some((89, (7, 8))));
    assert_eq!(t("sm_90a"), Some((90, (7, 8))));
    assert_eq!(t("compute_75"), Some((75, (6, 3))));
    // a GPU newer than every known arch runs the newest PTX
    assert_eq!(t("sm_130"), Some((121, (8, 8))));
    assert_eq!(t("sm_88"), Some((87, (7, 4))));
    assert_eq!(t("sm_61"), None);
    assert_eq!(t("gfx90a"), None);
}

/// A model that packs a variable into 128 bits emits PTX whose 128-bit arithmetic goes
/// through register pairs; the fixture keeps the model tests above covering them
#[test]
fn wide_integer_models_emit() {
    let src = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/variant_msgs.rs"),
    )
    .expect("read the fixture");
    let m = warpspec_lir::lower(&src).expect("lowers");
    assert_eq!(m.widest_int(), 128);
    let ptx = crate::emit_model(&src, Target::new(89).expect("sm_89")).expect("PTX");
    assert!(ptx.contains("shl.b64"), "128-bit shifts of both halves");
}

/// A device function computing fuzz case `c`'s function of its arguments, a bool result as
/// 0 or 1; a 128-bit argument or result is two registers, the low half first
fn case_function(cx: &ModuleCx, data: &mut DataSet, c: &case::Case) -> Result<Function, String> {
    let f = cx.func(&c.name)?;
    let mut b = Body::default();
    let class = |i: Int| {
        if i.bits() >= 64 {
            Class::B64
        } else {
            Class::B32
        }
    };
    let mut params = Vec::new();
    let mut args = Vec::new();
    for &i in &c.params {
        if i.bits() == 128 {
            let w = wide::var(&mut b);
            params.extend([w.lo, w.hi]);
            args.push(Val::W(w));
        } else {
            let r = b.reg(class(i));
            params.push(r);
            args.push(Val::S(r));
        }
    }
    let rets: Vec<Reg> = match c.ret {
        case::Ret::Int(i) if i.bits() == 128 => vec![b.reg(Class::B64), b.reg(Class::B64)],
        case::Ret::Int(i) => vec![b.reg(class(i))],
        case::Ret::Bool => vec![b.reg(Class::B32)],
    };
    let vals = match (c.ret, translate(cx, data, &mut b, f, args, None)?) {
        (case::Ret::Bool, Val::S(v)) => vec![b.selp(It::U32, 1u64, 0u64, v)],
        (case::Ret::Int(_), Val::S(v)) => vec![v],
        (case::Ret::Int(_), Val::W(w)) => vec![w.lo, w.hi],
        (_, v) => return Err(format!("a result {v:?}")),
    };
    if vals.len() != rets.len() {
        return Err(format!(
            "{} result registers for {}",
            vals.len(),
            rets.len()
        ));
    }
    for (&d, v) in rets.iter().zip(vals) {
        b.push(Inst::Mov { d, a: Src::Reg(v) });
    }
    b.push(Inst::Ret);
    Ok(Function {
        name: c.name.clone(),
        kind: Kind::Func { params, rets },
        body: b,
    })
}

/// `v` of type `i` as the registers that hold it: one, or a 128-bit value's two halves
fn int_regs(i: Int, v: i128) -> Vec<u64> {
    if i.bits() == 128 {
        let u = v as u128;
        vec![u as u64, (u >> 64) as u64]
    } else {
        vec![reg_bits(i, v)]
    }
}

fn env_num(name: &str) -> Option<u64> {
    let v = std::env::var(name).ok()?;
    let v = v.trim();
    let parsed = match v.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => v.parse(),
    };
    Some(parsed.unwrap_or_else(|_| panic!("{name}={v} is not a number")))
}

/// ptxas, when this machine has it: `WARPSPEC_PTXAS`, /usr/local/cuda/bin/ptxas or on PATH
fn ptxas() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("WARPSPEC_PTXAS") {
        return Some(p.into());
    }
    let cuda = PathBuf::from("/usr/local/cuda/bin/ptxas");
    if cuda.is_file() {
        return Some(cuda);
    }
    std::process::Command::new("ptxas")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|_| "ptxas".into())
}

/// The fuzz cases of warpspec-lir's differential tests, each row through the PTX on the
/// simulator against the interpreter, and the whole batch through ptxas where there is one.
/// `WARPSPEC_LIR_FUZZ_SEED` and `WARPSPEC_LIR_FUZZ_CASES` pick the random cases, as there
#[test]
fn fuzz_cases_match_the_interpreter() {
    let seed = env_num("WARPSPEC_LIR_FUZZ_SEED").unwrap_or(0x5eed_1a5e_d1ff_f022);
    let count = env_num("WARPSPEC_LIR_FUZZ_CASES").unwrap_or(300) as usize;
    let mut cases = curated::all();
    cases.extend(random::cases(seed, count, "r", 24));
    let wide_cases = cases.iter().filter(|c| c.src.contains("128")).count();
    assert!(wide_cases > 100, "{wide_cases} cases with 128-bit integers");
    let (rows, wide_rows, helpers) = run_cases(&cases, "fuzz");
    assert!(rows > 2000, "{rows} rows");
    assert!(wide_rows > 1000, "{wide_rows} rows with 128-bit integers");
    assert_eq!(helpers, 2, "both division helpers");
}

/// 128-bit integers where the fuzz cases seldom put them: in arrays and tuples kept in local
/// memory and written through an index known only at run time, in constant tables read from
/// global data, as a switch's scrutinee, as leaves of compared aggregates, and reversed
#[test]
fn wide_values_in_memory_match_the_interpreter() {
    use case::{boundary, cross};
    let small: Vec<i128> = (0..12).collect();
    let (u, i) = (boundary(Int::U128), boundary(Int::I128));
    let scrutinees = [
        0,
        1,
        2,
        3,
        0xffff_ffff_ffff_ffff_ffff,
        -1,
        1 << 64,
        i128::MAX,
    ];
    let cases = [
        wm(
            "wm_table",
            WM_TABLE,
            &[Int::U64],
            Int::U128,
            small.iter().map(|&a| vec![a]).collect(),
        ),
        wm(
            "wm_local",
            WM_LOCAL,
            &[Int::U64, Int::U128],
            Int::U128,
            cross(&[small.clone(), u.clone()], 200),
        ),
        wm(
            "wm_tuple",
            WM_TUPLE,
            &[Int::U64, Int::I128],
            Int::I128,
            cross(&[small.clone(), i.clone()], 200),
        ),
        wm(
            "wm_match",
            WM_MATCH,
            &[Int::U128],
            Int::U32,
            scrutinees.iter().chain(&u).map(|&v| vec![v]).collect(),
        ),
        wm(
            "wm_cmp",
            WM_CMP,
            &[Int::I128, Int::I128],
            Int::U32,
            cross(&[i.clone(), i], 200),
        ),
        wm(
            "wm_rev",
            WM_REV,
            &[Int::U128],
            Int::U128,
            u.iter().chain(&small).map(|&v| vec![v]).collect(),
        ),
    ];
    let (rows, _, _) = run_cases(&cases, "wide-memory");
    assert!(rows >= 300, "{rows} rows");
}

/// A case `name` of the Rust `src`, which takes `params` and gives `ret`, run on `rows`
fn wm(name: &str, src: &str, params: &[Int], ret: Int, rows: Vec<Vec<i128>>) -> case::Case {
    case::Case {
        name: name.to_string(),
        src: src.to_string(),
        params: params.to_vec(),
        ret: case::Ret::Int(ret),
        rows,
    }
}

const WM_REV: &str = "
fn wm_rev(a: u128) -> u128 {
    let n = (a as i128).reverse_bits() as u128;
    let w = ((a as u64).reverse_bits() as u128) << 3;
    let s = ((a as u32).reverse_bits() as u128) << 70;
    let b = ((a as u8).reverse_bits() as u128) << 120;
    a.reverse_bits() ^ (n >> 1) ^ w ^ s ^ b
}";

const WM_TABLE: &str = "
const WT: [u128; 4] = [0, 1, u128::MAX, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210];
const WS: [(u8, i128); 3] = [(1, -5), (2, i128::MIN), (3, i128::MAX)];
fn wm_table(a: u64) -> u128 {
    let (k, v) = WS[(a % 3) as usize];
    WT[(a % 4) as usize] ^ (v as u128) ^ (k as u128)
}";

const WM_LOCAL: &str = "
fn wm_local(a: u64, b: u128) -> u128 {
    let mut v = [b, !b, b.wrapping_mul(3), b >> 7, 5u128, b ^ 0xffu128, b << 100, 9u128];
    v[(a % 8) as usize] = v[((a + 1) % 8) as usize].wrapping_add(b);
    let mut s = 0u128;
    let mut k = 0;
    while k < 8 {
        s = s ^ (v[k] << k);
        k += 1;
    }
    s ^ v[((a * 3) % 8) as usize]
}";

const WM_TUPLE: &str = "
fn wm_tuple(a: u64, b: i128) -> i128 {
    let mut t: [(i128, u64); 3] = [(b, a), (b.wrapping_neg(), a ^ 1), (b >> 3, 7u64)];
    t[(a % 3) as usize].0 = t[((a + 2) % 3) as usize].0 ^ (a as i128);
    t[0].0 ^ t[1].0.wrapping_add(t[2].0) ^ (t[(a % 3) as usize].1 as i128)
}";

const WM_MATCH: &str = "
fn wm_match(b: u128) -> u32 {
    match b {
        0 => 1,
        1 | 2 => 2,
        0xffff_ffff_ffff_ffff_ffff => 3,
        340282366920938463463374607431768211455 => 4,
        _ => 5,
    }
}";

const WM_CMP: &str = "
fn wm_cmp(a: i128, b: i128) -> u32 {
    let x: (i128, [i128; 2]) = (a, [b, a]);
    let y: (i128, [i128; 2]) = (b, [a, b]);
    let lt = (x < y) as u32;
    let eq = (x == y) as u32;
    let ge = (x >= y) as u32;
    let gt = (x.1 > y.1) as u32;
    lt | eq << 1 | ge << 2 | gt << 3
}";

/// Runs each row of `cases` through the PTX on the simulator against the interpreter, then
/// assembles the batch with ptxas where there is one; gives the rows run, those of cases with
/// 128-bit integers, and the division helpers the batch needed
fn run_cases(cases: &[case::Case], tag: &str) -> (usize, usize, usize) {
    let mut src = String::from(case::PRELUDE);
    for c in cases {
        src.push('\n');
        src.push_str(&c.src);
        src.push('\n');
    }
    let m = warpspec_lir::lower(&src).expect("the cases lower");
    let it = Interp::new(&m).expect("an interpreter");
    let cx = ModuleCx::new(&m).expect("a context");
    let mut data = DataSet::default();
    let mut funcs = Vec::new();
    for c in cases {
        let f = case_function(&cx, &mut data, c).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        funcs.push(f);
    }
    // the division helpers, before the cases that call them
    let mut all = wide::helper_funcs(&data.helpers);
    let helpers = all.len();
    all.extend(funcs);
    let target = Target::new(89).expect("sm_89");
    let p = Ptx {
        version: target.ptx_version(),
        sm: target.sm(),
        data: data.data,
        funcs: all,
    };
    let mut mc = Machine::new(&p);
    let (mut failed, mut rows, mut wide_rows) = (Vec::new(), 0, 0);
    for c in cases {
        for row in &c.rows {
            let mut args: Vec<Value> = row
                .iter()
                .zip(&c.params)
                .map(|(&v, &i)| Value::int(i, v))
                .collect();
            let want = match it.call(&c.name, &mut args, None) {
                Ok(v) => Some(v.bits().expect("a scalar") as i128),
                Err(interp::Error::Panic(_)) => None,
                Err(interp::Error::OutOfFuel) => continue,
                Err(e) => panic!("{}: {e}", c.name),
            };
            let want = want.map(|v| match c.ret {
                case::Ret::Int(i) => int_regs(i, v),
                case::Ret::Bool => vec![v as u64],
            });
            let regs: Vec<u64> = row
                .iter()
                .zip(&c.params)
                .flat_map(|(&v, &i)| int_regs(i, v))
                .collect();
            mc.fuel = 1 << 26;
            let got = match mc.call_n(&c.name, &regs) {
                Ok(v) => Some(v),
                Err(Stop::Trap) => None,
                Err(Stop::OutOfFuel) => continue,
                Err(e) => panic!("{}: {e:?}\n{}", c.name, c.src),
            };
            rows += 1;
            if c.src.contains("128") {
                wide_rows += 1;
            }
            if want != got {
                failed.push(format!(
                    "{} {row:?}: interp {want:x?}, ptx {got:x?}\n{}",
                    c.name, c.src
                ));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} mismatches:\n{}",
        failed.len(),
        failed[..failed.len().min(5)].join("\n")
    );
    drop(mc);
    assembles(&p, tag);
    (rows, wide_rows, helpers)
}

/// Assembles `p`'s functions for sm_89 with ptxas, when this machine has it
fn assembles(p: &Ptx, tag: &str) {
    let Some(ptxas) = ptxas() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("warpspec-ptx-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch dir");
    let path = dir.join(format!("{tag}.ptx"));
    std::fs::write(&path, p.print()).expect("write the PTX");
    let out = std::process::Command::new(ptxas)
        .args(["--gpu-name", "sm_89", "-c", "-o"])
        .arg(dir.join(format!("{tag}.cubin")))
        .arg(&path)
        .output()
        .expect("run ptxas");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "{tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A store nothing reads at an index out of its array's range still traps once the
/// optimizer has folded the index to a literal, and one in range goes; a read out of range
/// traps where Rust reaches it and nowhere else
#[test]
fn literal_indices_out_of_range_trap_where_reached() {
    let src = format!(
        "{}\n{}",
        case::PRELUDE,
        r#"
pub fn dead_oob(x: u64) -> u64 {
    let mut a = [0u64; 1];
    a[((x & 0) + 1) as usize] = 42;
    7
}
pub fn dead_oob_inner(x: u64) -> u64 {
    let mut g = [[0u64; 2]; 1];
    g[0][((x & 0) + 2) as usize] = 1;
    7
}
pub fn dead_in_bounds(x: u64) -> u64 {
    let mut g = [[0u64; 2]; 1];
    g[0][((x & 0) + 1) as usize] = x;
    7
}
pub fn guarded_oob(x: u64) -> u64 {
    let a = [0u64; 1];
    let c = x != 0 && a[((x & 0) + 1) as usize] == 0;
    if c { 1 } else { 0 }
}
pub fn tabled_oob(x: u64) -> u64 {
    let a = [0u64; 1];
    let c = (a[((x & 0) + 1) as usize] == 0) && false;
    if c { 1 } else { 0 }
}
"#
    );
    let m = warpspec_lir::opt::optimize(&warpspec_lir::lower(&src).expect("lowers"));
    let cx = ModuleCx::new(&m).expect("a context");
    let mut data = DataSet::default();
    let names = [
        "dead_oob",
        "dead_oob_inner",
        "dead_in_bounds",
        "guarded_oob",
        "tabled_oob",
    ];
    let funcs = names
        .iter()
        .map(|&name| {
            let c = case::Case {
                name: name.to_string(),
                src: String::new(),
                params: vec![Int::U64],
                ret: case::Ret::Int(Int::U64),
                rows: Vec::new(),
            };
            case_function(&cx, &mut data, &c).unwrap_or_else(|e| panic!("{name}: {e}"))
        })
        .collect();
    let target = Target::new(89).expect("sm_89");
    let p = Ptx {
        version: target.ptx_version(),
        sm: target.sm(),
        data: data.data,
        funcs,
    };
    let mut mc = Machine::new(&p);
    for x in [0, 4, u64::MAX] {
        for name in ["dead_oob", "dead_oob_inner", "tabled_oob"] {
            let r = mc.call(name, &[x]);
            assert!(matches!(r, Err(Stop::Trap)), "{name}({x}): {r:?}");
        }
        assert_eq!(mc.call("dead_in_bounds", &[x]), Ok(Some(7)), "{x}");
        let r = mc.call("guarded_oob", &[x]);
        match x {
            0 => assert_eq!(r, Ok(Some(0)), "guarded_oob(0)"),
            _ => assert!(matches!(r, Err(Stop::Trap)), "guarded_oob({x}): {r:?}"),
        }
    }
    drop(mc);
    assembles(&p, "literal-indices");
}

/// Every checked-in model whose PROPERTIES need the liveness pass gets its liveness module:
/// the recording kernels and every check's sweeps, each named as the host launches them,
/// assembled by ptxas where there is one; a SYMMETRY model is refused, as the pass keeps
/// every state
#[test]
fn liveness_modules_emit_and_assemble() {
    let target = Target::new(89).expect("sm_89");
    let mut emitted = 0;
    for (name, m) in models() {
        let warpspec_lir::ir::Liveness::Lowered(l) = &m.live else {
            continue;
        };
        if m.meta.pruned_checks {
            continue;
        }
        if m.meta.symmetry {
            let e = crate::emit_live(&m, target).expect_err("a SYMMETRY model is refused");
            assert!(e.reason.contains("SYMMETRY"), "{name}: {e}");
            continue;
        }
        let p = crate::live::module(&m, target).unwrap_or_else(|e| panic!("{name}: {e}"));
        let checks = l.meta().expect("the tables").checks.len();
        let names: HashSet<&str> = p.funcs.iter().map(|f| f.name.as_str()).collect();
        for k in [crate::live::SEED, crate::live::EXPAND, crate::live::RESOLVE] {
            assert!(names.contains(k), "{name}: {k}");
        }
        for c in 0..checks {
            for s in crate::live::Sweep::ALL {
                assert!(names.contains(s.kernel(c).as_str()), "{name}: {s:?}");
            }
        }
        assembles(&p, &format!("live-{name}"));
        emitted += 1;
    }
    assert!(emitted >= 15, "{emitted} liveness modules");
}

/// The inlined emit path checks a new state's invariants unless `FLAG_DEFER_INV` leaves them
/// to `ws_check`, which takes the lowest failed code across its states grid-stride; a probe
/// that fills the table publishes it in the error bits at once, a probe 256 slots long stops
/// once they say the table is full, and an expand thread that finds it full there makes no
/// more emits, its successors still counted
#[test]
fn deferred_invariants_and_a_full_table_stop_the_probes() {
    use crate::kernels::{FINGERPRINT_FN, INVARIANTS_FN};
    use std::cell::Cell;

    // a model whose first initial state has two successors or more
    let (name, m, p) = models()
        .into_iter()
        .find_map(|(name, m)| {
            let p = ptx(&m);
            let w = m.meta.words;
            let mut mc = Machine::new(&p);
            let cur = mc.mem.buffer(w);
            mc.mem.write_words(cur, &m.meta.init[..w as usize]);
            let (next, next_len, table, stats) = (
                mc.mem.buffer(64 * w),
                mc.mem.buffer(1),
                mc.mem.buffer(1024),
                mc.mem.buffer(5),
            );
            let args = [cur, 1, next, next_len, 64, table, 1024, stats, 0, 0];
            sim(mc.launch("ws_expand", &args, 1))?;
            let st = mc.mem.words(stats, 5);
            let wide = st[1] >= 2 && st[3] == 0 && mc.mem.words(next_len, 1)[0] >= 2;
            drop(mc);
            wide.then_some((name, m, p))
        })
        .expect("a model with two successors");
    let w = m.meta.words;
    let s = m.meta.init[..w as usize].to_vec();

    // ws_seed on one state, every state failing invariant 3
    let failed = Cell::new(0u64);
    let publish_during_fp = Cell::new(false);
    let mut mc = Machine::new(&p);
    let fp = sim(mc.call(FINGERPRINT_FN, &s))
        .flatten()
        .expect("a fingerprint");
    const CAP: u64 = 1024;
    let (cur, table, next, next_len, stats) = (
        mc.mem.buffer(w),
        mc.mem.buffer(CAP),
        mc.mem.buffer(4 * w),
        mc.mem.buffer(1),
        mc.mem.buffer(5),
    );
    mc.mem.write_words(cur, &s);
    mc.hook(
        INVARIANTS_FN,
        Box::new(|_, _| {
            failed.set(failed.get() + 1);
            3
        }),
    );
    mc.hook(
        FINGERPRINT_FN,
        Box::new(|mem, _| {
            // simulates another warp publishing ERR_TABLE_FULL after adopt_full ran and right
            // before insert begins probing, so insert's 256-probe poll must stop it
            if publish_during_fp.get() {
                mem.write_words(stats + 24, &[ERR_TABLE_FULL]);
            }
            fp
        }),
    );
    let start = ((fp >> 32) * CAP) >> 32;
    // every slot taken by another key but `hole`
    let fill = |mc: &mut Machine, hole: Option<u64>| {
        let keys: Vec<u64> = (0..CAP)
            .map(|i| match hole {
                Some(h) if h == i => 0,
                _ => (i + 1) << 1 | 1 << 63,
            })
            .collect();
        assert!(!keys.contains(&fp), "{name}: a key collides");
        mc.mem.write_words(table, &keys);
        mc.mem.zero(next_len, 1);
    };
    let seed_one = |mc: &mut Machine, err_bits: u64, flags: u64| {
        mc.mem.write_words(stats, &[0, 0, 0, err_bits, 0]);
        let args = [cur, 1, next, next_len, 4, table, CAP, stats, 0, flags];
        sim(mc.launch("ws_seed", &args, 1)).expect("the seed runs");
        mc.mem.words(stats, 5)
    };
    mc.mem.zero(table, CAP);
    let st = seed_one(&mut mc, 0, 0);
    assert_eq!(
        st,
        [0, 1, 1, ERR_INVARIANT, 0xffff_ffff - 3],
        "{name}: checked"
    );
    assert_eq!(failed.get(), 1);
    mc.mem.zero(table, CAP);
    mc.mem.zero(next_len, 1);
    let st = seed_one(&mut mc, 0, abi::FLAG_DEFER_INV);
    assert_eq!(st, [0, 1, 1, 0, 0], "{name}: deferred");
    assert_eq!(
        failed.get(),
        1,
        "{name}: a deferred emit checked invariants"
    );

    // 300 probes find the hole, unless the error bits say the table filled
    let hole_idx = (start + 300) % CAP;
    fill(&mut mc, Some(hole_idx));
    let st = seed_one(&mut mc, 0, abi::FLAG_DEFER_INV);
    assert_eq!(st, [0, 1, 1, 0, 0], "{name}: the hole");
    fill(&mut mc, Some(hole_idx));
    publish_during_fp.set(true);
    let st = seed_one(&mut mc, 0, abi::FLAG_DEFER_INV);
    publish_during_fp.set(false);
    assert_eq!(st, [0, 1, 0, ERR_TABLE_FULL, 0], "{name}: the poll");
    assert_eq!(
        mc.mem.words(table + 8 * hole_idx, 1)[0],
        0,
        "{name}: poll stopped before the hole"
    );
    fill(&mut mc, None);
    let st = seed_one(&mut mc, ERR_INVARIANT, abi::FLAG_DEFER_INV);
    assert_eq!(
        st,
        [0, 1, 0, ERR_INVARIANT | ERR_TABLE_FULL, 0],
        "{name}: published"
    );
    drop(mc);

    // ws_check, one thread over three states: the lowest code of those that fail
    let codes = [5u64, 0, 3];
    let k = Cell::new(0usize);
    let mut mc = Machine::new(&p);
    mc.hook(
        INVARIANTS_FN,
        Box::new(|_, _| {
            k.set(k.get() + 1);
            codes[k.get() - 1]
        }),
    );
    let states = mc.mem.buffer(3 * w);
    mc.mem.write_words(states, &s.repeat(3));
    let stats = mc.mem.buffer(5);
    sim(mc.launch("ws_check", &[states, 3, stats], 1)).expect("the check runs");
    assert_eq!(k.get(), 3, "{name}: every state checked");
    assert_eq!(
        mc.mem.words(stats, 5),
        [0, 0, 0, ERR_INVARIANT, 0xffff_ffff - 3],
        "{name}: the check"
    );
    drop(mc);

    // two threads expand the state on a one-slot table: the first fills it, and the second,
    // run after it, takes the full table from the error bits and probes nothing
    let fps = Cell::new(0u64);
    let mut mc = Machine::new(&p);
    mc.hook(
        FINGERPRINT_FN,
        Box::new(|_, _| {
            fps.set(fps.get() + 1);
            fps.get()
        }),
    );
    let cur = mc.mem.buffer(2 * w);
    mc.mem.write_words(cur, &s.repeat(2));
    let (next, next_len, table, stats) = (
        mc.mem.buffer(64 * w),
        mc.mem.buffer(1),
        mc.mem.buffer(1),
        mc.mem.buffer(5),
    );
    let args = [cur, 2, next, next_len, 64, table, 1, stats, 0, 0];
    sim(mc.launch("ws_expand", &args, 2)).expect("the expand runs");
    let st = mc.mem.words(stats, 5);
    assert_eq!(fps.get(), 2, "{name}: probes after the table filled");
    assert_eq!(mc.mem.words(next_len, 1)[0], 1, "{name}: the next level");
    assert_eq!(st[3] & ERR_TABLE_FULL, ERR_TABLE_FULL, "{name}: {st:?}");
    assert!(
        st[1] >= 4 && st[1].is_multiple_of(2),
        "{name}: every successor counted: {st:?}"
    );
}

/// `ptx/fixtures/membership_guards.rs` exercises runtime subset-order, powerset, listed
/// EXCEPT, infinite union, and lazy apply guards: TLC passes `v = 0` and stops on `v = 2`
/// with invariant evaluation error `INV_EVAL_ERROR | 1` (`0x4000_0001`). Both the LIR
/// interpreter and the direct PTX search kernels agree on the levels, counts, and error code
#[test]
fn membership_guards_match_tlc_on_interp_and_ptx() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/membership_guards.rs");
    let src = std::fs::read_to_string(&path).expect("read membership_guards fixture");
    let m = warpspec_lir::lower(&src).expect("membership_guards lowers");
    let it = Interp::new(&m).expect("interpreter");
    let p = ptx(&m);

    let want = interp_search(&m, &it, 16, false);
    let got = ptx_search(&m, &p, 16, 0, u64::MAX);
    assert_eq!(got, want, "PTX and LIR interpreter must match");

    // level 0 (init): v = 0 passes; level 1 (depth 2): v = 2 fails with INV_EVAL_ERROR | 1
    assert_eq!(got.len(), 2, "two BFS levels: {got:?}");
    let (init_st, _) = got[0].as_ref().expect("initial level stats");
    assert_eq!(init_st[3], 0, "v = 0 passes Inv: {init_st:?}");
    let (step_st, _) = got[1].as_ref().expect("step level stats");
    assert_eq!(step_st[3], ERR_INVARIANT, "v = 2 fails Inv: {step_st:?}");
    let inv_eval_err = (1u64 << 30) | 1;
    assert_eq!(
        step_st[4],
        0xffff_ffff - inv_eval_err,
        "Inv evaluation error code: {step_st:?}"
    );
}

/// `ptx/fixtures/normalized_fn.rs` exercises cached function normalization (both multi-bound
/// application and lazy-domain EXCEPT) plus runtime interval union with `{}`: TLC passes
/// `v = 0` and stops on `v = 1` with `INV_EVAL_ERROR | 1` (`0x4000_0001`). Both the LIR
/// interpreter and the direct PTX search kernels agree on the levels, counts, and error code
#[test]
fn normalized_fn_matches_tlc_on_interp_and_ptx() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/normalized_fn.rs");
    let src = std::fs::read_to_string(&path).expect("read normalized_fn fixture");
    let m = warpspec_lir::lower(&src).expect("normalized_fn lowers");
    let it = Interp::new(&m).expect("interpreter");
    let p = ptx(&m);

    let want = interp_search(&m, &it, 16, false);
    let got = ptx_search(&m, &p, 16, 0, u64::MAX);
    assert_eq!(got, want, "PTX and LIR interpreter must match");

    assert_eq!(got.len(), 2, "two BFS levels: {got:?}");
    let (init_st, _) = got[0].as_ref().expect("initial level stats");
    assert_eq!(init_st[3], 0, "v = 0 passes Inv: {init_st:?}");
    let (step_st, _) = got[1].as_ref().expect("step level stats");
    assert_eq!(step_st[3], ERR_INVARIANT, "v = 1 fails Inv: {step_st:?}");
    let inv_eval_err = (1u64 << 30) | 1;
    assert_eq!(
        step_st[4],
        0xffff_ffff - inv_eval_err,
        "Inv evaluation error code: {step_st:?}"
    );
}

/// Direct PTX `ws_expand_sym` + `ws_sym_commit` on a SYMMETRY model (`voting.rs`): verifies
/// read-only `ws_contains` filtering, `(parent << 32) | ord` key generation, deterministic
/// winner selection, ordered frontier writes, and idempotent commit retry.
#[test]
fn symmetry_expand_and_commit_kernels_keep_earliest_orbit_member() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../model/gen/voting.rs");
    let src = std::fs::read_to_string(&path).expect("read voting.rs");
    let m = warpspec_lir::lower(&src).expect("voting lowers");
    assert!(m.meta.symmetry, "voting.rs is a SYMMETRY model");
    let target = Target::parse("sm_89").expect("target");
    let p = crate::kernels::module(&m, target).expect("emit symmetry PTX module");
    let w = m.meta.words;
    let init = &m.meta.init;
    assert!(!init.is_empty());

    let mut mc = Machine::new(&p);
    let slots = 64u64;
    let cap = 128u64;
    let n_init = (init.len() as u64) / w;
    let cur = mc.mem.buffer(cap * w);
    let next = mc.mem.buffer(cap * w);
    let next_len = mc.mem.buffer(1);
    let table = mc.mem.buffer(slots);
    let stats = mc.mem.buffer(5);
    mc.mem.write_words(cur, init);

    // Seed level 0 via ordered ws_seed
    sim(mc.launch(
        "ws_seed",
        &[cur, n_init, next, next_len, cap, table, slots, stats, 0, 0],
        1,
    ))
    .expect("ws_seed runs");
    let n1 = mc.mem.words(next_len, 1)[0];
    assert!(n1 >= 1);
    let seeded = mc.mem.words(stats, 5)[2];
    assert_eq!(seeded, n1);

    // Expand level 1 via ws_expand_sym against read-only `table`
    let cand = mc.mem.buffer(cap * w);
    let cand_fp = mc.mem.buffer(cap);
    let cand_key = mc.mem.buffer(cap);
    let cand_len = mc.mem.buffer(1);
    let exp_stats = mc.mem.buffer(5);
    sim(mc.launch(
        "ws_expand_sym",
        &[
            next, 0, n1, cand, cand_fp, cand_key, cand_len, cap, table, slots, exp_stats, 0,
        ],
        n1,
    ))
    .expect("ws_expand_sym runs");
    let n_cand = mc.mem.words(cand_len, 1)[0];
    let est = mc.mem.words(exp_stats, 5);
    assert_eq!(est[3], 0, "no expand error: {est:?}");
    assert!(
        n_cand > 0,
        "voting level 1 must emit non-visited candidates"
    );

    let fps = mc.mem.words(cand_fp, n_cand);
    let keys = mc.mem.words(cand_key, n_cand);
    // Select winners by (fp, key) keeping minimum key per fp, ordered by key
    let mut entries: Vec<(u64, u64, u32)> = fps
        .iter()
        .zip(keys.iter())
        .enumerate()
        .map(|(i, (&fp, &key))| (fp, key, i as u32))
        .collect();
    entries.sort_unstable();
    entries.dedup_by_key(|e| e.0);
    entries.sort_unstable_by_key(|e| e.1);
    let winners: Vec<u32> = entries.into_iter().map(|e| e.2).collect();
    let n_win = winners.len() as u64;
    assert!(n_win > 0);

    // Pack winners (u32[]) into u64 words and commit via ws_sym_commit
    let packed: Vec<u64> = winners
        .chunks(2)
        .map(|c| u64::from(c[0]) | (c.get(1).map_or(0, |&x| u64::from(x)) << 32))
        .collect();
    let win_buf = mc.mem.buffer(packed.len() as u64);
    mc.mem.write_words(win_buf, &packed);
    let out_front = mc.mem.buffer(cap * w);
    let cm_stats = mc.mem.buffer(5);
    sim(mc.launch(
        "ws_sym_commit",
        &[
            cand, cand_fp, win_buf, n_win, out_front, 0, cap, table, slots, cm_stats, 0,
        ],
        n_win,
    ))
    .expect("ws_sym_commit runs");
    let cst = mc.mem.words(cm_stats, 5);
    assert_eq!(cst[2], n_win, "all distinct winners inserted: {cst:?}");
    assert_eq!(cst[3], 0, "no commit error: {cst:?}");

    // Verify exact order of states written to out_front matches winners
    for (tid, &src) in winners.iter().enumerate() {
        let want = mc.mem.words(cand + u64::from(src) * w * 8, w);
        let got = mc.mem.words(out_front + (tid as u64) * w * 8, w);
        assert_eq!(got, want, "winner {tid} state mismatch");
    }

    // Re-running ws_sym_commit on the same winners is idempotent (adds 0 new keys)
    let cm_stats2 = mc.mem.buffer(5);
    sim(mc.launch(
        "ws_sym_commit",
        &[
            cand, cand_fp, win_buf, n_win, out_front, 0, cap, table, slots, cm_stats2, 0,
        ],
        n_win,
    ))
    .expect("idempotent ws_sym_commit runs");
    let cst2 = mc.mem.words(cm_stats2, 5);
    assert_eq!(cst2[2], 0, "retry adds 0 duplicate keys: {cst2:?}");
    assert_eq!(cst2[3], 0, "no retry error: {cst2:?}");
}
