//! The liveness pass's kernels written as PTX: the CUDA port of metal/msl/live.metal, which
//! warpspec-cuda's `live` module drives as the Metal host drives that file
//!
//! Recording. The search gives each state an id: Init's states are 0..n_init in Init's order,
//! and a new state takes the next id from a counter, so each BFS level is a contiguous id range.
//! A state's words and atom bits are stored at its id, and its table slot gets its id. Edge
//! e < n_states is state e's stuttering step; the steps Next generates follow from
//! `cap_states` on, each with its source id, its target's table slot (turned into the target's
//! id by [`RESOLVE`] once the search is over) and its step atom bits. The recording kernels
//! take, as u64 parameters in this order, [`REC_PARAMS`]: the visited set of fingerprints and
//! its slots, the u32 id of each slot, the states, their atom bits, the u32 edge sources and
//! targets, their atom bits, the control words (`R_*`, u64s), the states and real edges the
//! buffers hold, and the first state id and thread count of the launch; [`SEED`] adds the u32
//! state atom error of each initial state
//!
//! Product. One set of kernels per liveness check walks the product of the graph with the
//! check's tableau, cell `v = s * k + q` for state s and tableau node q, without building it:
//! each sweep runs one thread per edge or state and walks the tableau's nodes and successors,
//! which are unrolled into the kernel, so a tableau's literals become bit tests on registers.
//! Components come from coloring with trimming, as on Metal: colors spread forward by atomic
//! max to a fixed point, the cells of a root's color that reach it are its component, and the
//! rest go round again. Every per-cell array is u32 and 0 means unset; the sweeps take
//! [`PROD_PARAMS`], with the product's control words (`P_*`) u32s too
//!
//! Every word two threads may touch at once is read and written with relaxed atomics at GPU
//! scope, so a sweep never reads a stale cached copy of a cell another thread settled

use warpspec_lir::ir::{self, Int, Module, Pass, Ty};
use warpspec_lir::meta::{Check, LiveMeta};

use crate::Target;
use crate::isa::{
    Atom, Body, Class, Cmp, Function, Inst, It, Module as Ptx, Mt, Op2, PLogic, Reg, Space, Src,
};
pub use crate::kernels::abi::FLAG_DEADLOCK;
use crate::kernels::{
    BfsSink, ERR_DEADLOCK, ERR_INVARIANT, ERR_TABLE_FULL, FINGERPRINT_FN, INVARIANTS_FN, Kernels,
    MAX_PROBE, entry, entry_addr, flush, flush_inv, func, mov, params, poll_full, publish_full,
    ret_with, slot_of, store_state, tid, update,
};
use crate::lower::{DataSet, ModuleCx, PrunedCodes, R, Sink, Val, translate, translate_out};
use crate::wide;

/// The recording's control words, u64s: generated, generated in the model, unused, error
/// bits, the most of `u32::MAX - failed invariant code`, then the next state id and the real
/// edges so far
pub const R_GEN_ALL: usize = 0;
pub const R_GEN_IN: usize = 1;
pub const R_ERR: usize = 3;
pub const R_INV: usize = 4;
pub const R_STATES: usize = 5;
pub const R_EDGES: usize = 6;
/// The least and greatest `[][A]_v` failure key of a level, then of a step atom error, then of
/// a state atom error, each pair (min, max): the host resets the mins to `u64::MAX` and the
/// maxes to 0 before each level
pub const R_ACT_MIN: usize = 7;
/// Control words the recording's buffer holds
pub const R_WORDS: usize = 16;

/// More states than the recording holds
pub const ERR_STATES_FULL: u64 = warpspec_abi::ERR_STATES_FULL;
/// More edges than the recording holds
pub const ERR_EDGES_FULL: u64 = warpspec_abi::ERR_EDGES_FULL;
/// Two of Init's distinct states share a fingerprint
pub const ERR_INIT: u64 = warpspec_abi::ERR_INIT;
const FULL: u64 = ERR_TABLE_FULL | ERR_STATES_FULL | ERR_EDGES_FULL;

/// The product's control words, u32s: set by a sweep that changed something, the least root
/// of a fair accepting component (`u32::MAX` for none), set by a verdict that pruned a
/// component, set while cells remain to decompose, reachable cells, the lasso's component
/// root, a seek's start cell, the lasso's start cell, and a seek's hit: claimed, its cell and
/// the cell before it
pub const P_CHANGED: usize = 0;
pub const P_FOUND: usize = 1;
pub const P_AGAIN: usize = 2;
pub const P_ACTIVE: usize = 3;
pub const P_NODES: usize = 4;
pub const P_ROOT: usize = 5;
pub const P_CUR: usize = 6;
pub const P_START: usize = 7;
pub const P_HIT: usize = 8;
pub const P_HIT_V: usize = 9;
pub const P_HIT_U: usize = 10;
/// u32 control words the product's buffer holds
pub const P_WORDS: usize = 16;
/// A seek hit's `from` saying the seek's start already met its need
pub const HERE: u32 = u32::MAX;

/// Component flag bits, read at roots: the component has an internal edge, the verdict to
/// discard it, acceptance set i met at `F_ACCEPT + i`, then four bits per fairness constraint
/// ([`fair_bit`])
pub const F_CYCLIC: u32 = 0;
pub const F_DISCARD: u32 = 1;
pub const F_ACCEPT: u32 = 2;

/// What a seek looks for (the `p_need` parameter): a cell in acceptance set x, a cell where
/// constraint x's A is disabled, an edge that is constraint x's `<<A>>_v` step, any edge, or
/// cell x
pub const NEED_ACCEPT: u64 = 0;
pub const NEED_DISABLED: u64 = warpspec_abi::NEED_DISABLED;
pub const NEED_TAKEN: u64 = 2;
pub const NEED_ANY_EDGE: u64 = 3;
pub const NEED_CELL: u64 = 4;

/// The flag bit of fairness constraint j: `which` 0 for a state where A is enabled, 1 for one
/// where it is disabled, 2 for an internal `<<A>>_v` edge, 3 for the verdict to prune its
/// enabled states
pub fn fair_bit(n_acc: u32, j: u32, which: u32) -> u32 {
    F_ACCEPT + n_acc + 4 * j + which
}

/// u32 words of component flags per cell, for a tableau of `n_acc` acceptance sets
pub fn flag_words(n_acc: u32, n_fair: u32) -> u32 {
    (2 + n_acc + 4 * n_fair).div_ceil(32)
}

/// The kernel that seeds Init's states, the kernel that expands one level, and the one that
/// resolves real edges' target slots into ids
pub const SEED: &str = "lv_seed";
pub const EXPAND: &str = "lv_expand";
pub const RESOLVE: &str = "lv_resolve";

/// The recording kernels' parameters; [`SEED`] takes `p_init_err` after them, [`EXPAND`]
/// takes `p_flags` ([`FLAG_DEADLOCK`]), and [`RESOLVE`] takes [`RESOLVE_PARAMS`]
pub const REC_PARAMS: [&str; 13] = [
    "p_table",
    "p_cap",
    "p_ids",
    "p_states",
    "p_sbits",
    "p_src",
    "p_dst",
    "p_ebits",
    "p_ctl",
    "p_cap_states",
    "p_cap_edges",
    "p_lo",
    "p_n",
];
const REC_PTRS: [bool; 13] = [
    true, false, true, true, true, true, true, true, true, false, false, false, false,
];
pub const RESOLVE_PARAMS: [&str; 4] = ["p_ids", "p_dst", "p_lo", "p_n"];

/// The product sweeps' parameters: the recorded graph, the control words, the per-cell
/// arrays, the first item and the count, and a seek's round, need and its argument
pub const PROD_PARAMS: [&str; 17] = [
    "p_src", "p_dst", "p_sbits", "p_ebits", "p_pctl", "p_reach", "p_par", "p_lab", "p_col",
    "p_mark", "p_comp", "p_flags", "p_lo", "p_n", "p_round", "p_need", "p_need_x",
];
const PROD_PTRS: usize = 12;

/// Tableau edges a check may have, past which its unrolled sweeps would be too large to load
pub const MAX_TABLEAU_EDGES: usize = 4096;

/// The product sweeps, each a kernel per check ([`Sweep::kernel`])
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    /// Thread i: the cells of initial state lo + i the tableau may start in are reached
    ReachInit,
    /// Thread e: from each reached cell along edge e, reaches new cells and records parents
    ReachStep,
    /// Thread s: every reached cell is active with label 1; counts them
    LabInit,
    /// Thread s: each active cell's color is its own id
    ColInit,
    /// Thread e: spreads the greater color forward between cells of one label
    ColStep,
    /// Thread s: the roots, active cells whose color is their own id, are marked
    MarkInit,
    /// Thread e: a cell with a marked successor of its label and color is marked
    MarkStep,
    /// Thread s: marked cells join their root's component, the rest take a new label
    Settle,
    /// Thread s: adds what each settled cell holds to its root's flags
    FlagsCell,
    /// Thread e: an edge inside a component makes it cyclic and witnesses fairness
    FlagsEdge,
    /// Thread s: the verdict on each component rooted at the state's cells
    Verdict,
    /// Thread s: after a verdict with nothing found, cells leave or rejoin the search
    Prune,
    /// Thread s: the least cell of the lasso's component
    Start,
    /// Thread s: starts a seek from `P_CUR` inside the lasso's component
    SeekInit,
    /// Thread e: one breadth-first step of a seek
    SeekStep,
    /// Thread s: no active cell has an edge in or out yet
    TrimInit,
    /// Thread e: marks active cells with an edge out or in within their label
    TrimEdge,
    /// Thread s: active cells without an edge in or out settle alone
    TrimCell,
}

impl Sweep {
    pub const ALL: [Sweep; 18] = [
        Sweep::ReachInit,
        Sweep::ReachStep,
        Sweep::LabInit,
        Sweep::ColInit,
        Sweep::ColStep,
        Sweep::MarkInit,
        Sweep::MarkStep,
        Sweep::Settle,
        Sweep::FlagsCell,
        Sweep::FlagsEdge,
        Sweep::Verdict,
        Sweep::Prune,
        Sweep::Start,
        Sweep::SeekInit,
        Sweep::SeekStep,
        Sweep::TrimInit,
        Sweep::TrimEdge,
        Sweep::TrimCell,
    ];

    fn name(self) -> &'static str {
        match self {
            Sweep::ReachInit => "reach_init",
            Sweep::ReachStep => "reach_step",
            Sweep::LabInit => "lab_init",
            Sweep::ColInit => "col_init",
            Sweep::ColStep => "col_step",
            Sweep::MarkInit => "mark_init",
            Sweep::MarkStep => "mark_step",
            Sweep::Settle => "settle",
            Sweep::FlagsCell => "flags_cell",
            Sweep::FlagsEdge => "flags_edge",
            Sweep::Verdict => "verdict",
            Sweep::Prune => "prune",
            Sweep::Start => "start",
            Sweep::SeekInit => "seek_init",
            Sweep::SeekStep => "seek_step",
            Sweep::TrimInit => "trim_init",
            Sweep::TrimEdge => "trim_edge",
            Sweep::TrimCell => "trim_cell",
        }
    }

    /// The kernel of this sweep for liveness check `check`
    pub fn kernel(self, check: usize) -> String {
        format!("lv{check}_{}", self.name())
    }

    /// Whether the sweep runs a thread per edge rather than per state
    pub fn over_edges(self) -> bool {
        matches!(
            self,
            Sweep::ReachStep
                | Sweep::ColStep
                | Sweep::MarkStep
                | Sweep::FlagsEdge
                | Sweep::SeekStep
                | Sweep::TrimEdge
        )
    }
}

const INSERT_FN: &str = "lv_insert";
const ATOMS_FN: &str = "lv_atoms";
const STEP_FN: &str = "lv_step";
const EMIT_FN: &str = "lv_emit";

/// The liveness module of `m`, whose liveness atoms lowered, for `target`: the recording
/// kernels and every check's sweeps, the model's functions inlined into them
pub(crate) fn module(m: &Module, target: Target) -> R<Ptx> {
    let ir::Liveness::Lowered(l) = &m.live else {
        return Err("the model has no lowered liveness pass".into());
    };
    let live = l.meta()?;
    // the atoms are functions like any other here, optimized and inlined the same way
    let mut whole = m.clone();
    whole.funcs.extend(l.funcs.iter().cloned());
    whole.live = ir::Liveness::Off;
    crate::kernels::entry_points(&whole)?;
    live_entry_points(&whole, &live)?;
    for (c, chk) in live.checks.iter().enumerate() {
        let edges: usize = chk.nodes.iter().map(|n| n.succ.len()).sum();
        if edges > MAX_TABLEAU_EDGES {
            return Err(format!(
                "liveness check {c} of {} has a tableau of {edges} edges, more than the {MAX_TABLEAU_EDGES} the PTX liveness kernels unroll",
                chk.property
            ));
        }
    }
    let whole = warpspec_lir::opt::optimize(&whole);
    let cx = ModuleCx::new(&whole)?;
    let w = whole.meta.words;
    if w == 0 {
        return Err("a model of no words".into());
    }
    let mut data = DataSet::default();
    let rec = Rec {
        k: Kernels {
            cx: &cx,
            w,
            pruned: PrunedCodes::of(&whole.meta),
        },
        live: &live,
        sw: live.state_words() as u64,
        ew: live.step_words() as u64,
    };
    let mut funcs = vec![
        rec.k
            .state_fn(&mut data, FINGERPRINT_FN, "fingerprint", Class::B64)?,
        rec.k
            .state_fn(&mut data, INVARIANTS_FN, "invariants_hold", Class::B32)?,
        insert_fn(),
        rec.atoms_fn(&mut data)?,
        rec.step_fn(&mut data)?,
        rec.emit_fn(),
        rec.seed(),
        rec.expand(&mut data)?,
        resolve(),
    ];
    for (c, chk) in live.checks.iter().enumerate() {
        let p = Prod::new(c, chk, &live);
        funcs.extend(Sweep::ALL.iter().map(|&s| p.sweep(s)));
    }
    let mut all = wide::helper_funcs(&data.helpers);
    all.extend(funcs);
    Ok(Ptx {
        version: target.ptx_version(),
        sm: target.sm(),
        data: data.data,
        funcs: all,
    })
}

/// Checks that the atoms have the signatures the recording kernels call them with
pub(crate) fn live_entry_points(m: &Module, live: &LiveMeta) -> R<()> {
    let state = Ty::Array(Box::new(Ty::Int(Int::U64)), m.meta.words);
    let words = |n: usize| Ty::Array(Box::new(Ty::Int(Int::U64)), n as u64);
    for (name, args) in [
        (
            "live_state",
            vec![
                (Pass::Ref, state.clone()),
                (Pass::Value, Ty::Bool),
                (Pass::RefMut, words(live.state_words())),
            ],
        ),
        (
            "live_step",
            vec![
                (Pass::Ref, state.clone()),
                (Pass::Ref, state.clone()),
                (Pass::Value, Ty::Bool),
                (Pass::RefMut, words(live.step_words())),
            ],
        ),
    ] {
        let f = m
            .func(name)
            .ok_or_else(|| format!("the model has no {name}"))?;
        let params: Vec<(Pass, Ty)> = f
            .params
            .iter()
            .map(|p| (p.pass, f.locals[p.local.0 as usize].ty.clone()))
            .collect();
        if f.sink || f.ret != Ty::Int(Int::U32) || params != args {
            return Err(format!(
                "{name}: not the signature the liveness kernels call"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- small builders

/// Runs `f` where `p` holds
fn when(b: &mut Body, p: Reg, f: impl FnOnce(&mut Body)) {
    let skip = b.label();
    b.branch(p, false, skip);
    f(b);
    b.place(skip);
}

/// Runs `f` where `p` does not hold
fn unless(b: &mut Body, p: Reg, f: impl FnOnce(&mut Body)) {
    let skip = b.label();
    b.branch(p, true, skip);
    f(b);
    b.place(skip);
}

/// Runs `f` where `p` holds, or always when there is no `p`
fn when_opt(b: &mut Body, p: Option<Reg>, f: impl FnOnce(&mut Body)) {
    match p {
        Some(p) => when(b, p, f),
        None => f(b),
    }
}

/// Runs `yes` where `p` holds and `no` where it does not
fn if_else(b: &mut Body, p: Reg, yes: impl FnOnce(&mut Body), no: impl FnOnce(&mut Body)) {
    let (other, done) = (b.label(), b.label());
    b.branch(p, false, other);
    yes(b);
    b.goto(done);
    b.place(other);
    no(b);
    b.place(done);
}

/// A relaxed read of the u32 at `a + off`
fn ld32(b: &mut Body, a: Reg, off: u64) -> Reg {
    let d = b.reg(Class::B32);
    b.push(Inst::LdRelaxed {
        d,
        a,
        off: off as i64,
    });
    d
}

/// A relaxed write of the u32 `v` at `a + off`
fn st32(b: &mut Body, a: Reg, off: u64, v: impl Into<Src>) {
    b.push(Inst::StRelaxed {
        mt: Mt::U32,
        a,
        off: off as i64,
        v: v.into(),
    });
}

/// A plain write of the u32 `v`, nothing else reading it while the kernel runs
fn st32_plain(b: &mut Body, a: Reg, v: impl Into<Src>) {
    b.push(Inst::St {
        sp: Space::Global,
        mt: Mt::U32,
        a,
        off: 0,
        v: v.into(),
    });
}

/// An atomic `op` of `v` on the word at `a + off`, as wide as `class`; gives the old value
fn atom(b: &mut Body, op: Atom, class: Class, a: Reg, off: u64, v: impl Into<Src>) -> Reg {
    let d = b.reg(class);
    b.push(Inst::Atom {
        op,
        d,
        a,
        off: off as i64,
        b: v.into(),
        c: None,
    });
    d
}

/// Sets the u32 at `a + off` to `new` when it holds `old`; gives the value it held
fn cas32(b: &mut Body, a: Reg, off: u64, old: impl Into<Src>, new: impl Into<Src>) -> Reg {
    let d = b.reg(Class::B32);
    b.push(Inst::Atom {
        op: Atom::Cas,
        d,
        a,
        off: off as i64,
        b: old.into(),
        c: Some(new.into()),
    });
    d
}

fn eq32(b: &mut Body, a: impl Into<Src>, v: impl Into<Src>) -> Reg {
    b.setp(Cmp::Eq, It::U32, a, v)
}

fn ne32(b: &mut Body, a: impl Into<Src>, v: impl Into<Src>) -> Reg {
    b.setp(Cmp::Ne, It::U32, a, v)
}

fn and(b: &mut Body, x: Reg, y: Reg) -> Reg {
    b.plogic(PLogic::And, x, y)
}

fn or(b: &mut Body, x: Reg, y: Reg) -> Reg {
    b.plogic(PLogic::Or, x, y)
}

/// Whether bit `atom` of the atom bits `words` is set
fn bit(b: &mut Body, words: &[Reg], atom: u32) -> Reg {
    let w = words[(atom / 64) as usize];
    let x = b.op2(Op2::And, It::U64, w, 1u64 << (atom % 64));
    b.setp(Cmp::Ne, It::U64, x, 0)
}

/// Whether every literal of `lits` of one kind (step literals when `step`, else state
/// literals) holds over the atom bits `words`; None when there is none, which always holds
fn lits_ok(b: &mut Body, words: &[Reg], lits: &[u32], step: bool) -> Option<Reg> {
    let mut all: Option<Reg> = None;
    for &l in lits.iter().filter(|&&l| (l & 2 != 0) == step) {
        let set = bit(b, words, l >> 2);
        let ok = if l & 1 != 0 { set } else { b.pnot(set) };
        all = Some(match all {
            Some(a) => and(b, a, ok),
            None => ok,
        });
    }
    all
}

/// The `words` u64s of entry `i` of `base`, read through the read-only cache
fn words_at(b: &mut Body, base: Reg, i: Reg, words: u64) -> Vec<Reg> {
    let i = if i.class == Class::B32 {
        b.cvt(It::U64, It::U32, i)
    } else {
        i
    };
    let a = entry_addr(b, base, i, words);
    (0..words)
        .map(|j| b.ld(Space::GlobalNc, Mt::U64, a, 8 * j as i64))
        .collect()
}

/// The address of u32 entry `i` (a u32 or u64) of `base`
fn at32(b: &mut Body, base: Reg, i: Reg) -> Reg {
    let i = if i.class == Class::B32 {
        b.cvt(It::U64, It::U32, i)
    } else {
        i
    };
    let off = b.op2(Op2::Mul, It::U64, i, 4u64);
    b.op2(Op2::Add, It::U64, base, off)
}

/// Whether flag bit `bit` of the flags at `f` is set
fn flag(b: &mut Body, f: Reg, bit: u32) -> Reg {
    let w = ld32(b, f, u64::from(bit / 32) * 4);
    let x = b.op2(Op2::And, It::U32, w, 1u64 << (bit % 32));
    ne32(b, x, 0)
}

/// Sets flag bit `bit` of the flags at `f`
fn set_flag(b: &mut Body, f: Reg, bit: u32) {
    let off = u64::from(bit / 32) * 4;
    let m = 1u64 << (bit % 32);
    // most cells of a large component would set the same bit; a read first spares the atomic
    let w = ld32(b, f, off);
    let x = b.op2(Op2::And, It::U32, w, m);
    let clear = eq32(b, x, 0);
    when(b, clear, |b| {
        atom(b, Atom::Or, Class::B32, f, off, m);
    });
}

/// `lv_insert(table, cap, fp, err_word)`: inserts `fp` into the visited set as bfs.cuh's
/// ws_insert does, the launch's error bits at `err_word`; gives its slot shifted left two,
/// or'd with 0 when it was there, 1 when this call added it and 2 when the table is full
fn insert_fn() -> Function {
    let (mut f, p, r) = func(INSERT_FN, &[Class::B64; 4], Some(Class::B64));
    let ret = r.expect("a return register");
    let b = &mut f.body;
    let [table, cap, fp, err_word] = [p[0], p[1], p[2], p[3]];
    let i = slot_of(b, fp, cap);
    let i = b.copy(i);
    let probes = b.imm(Class::B32, 0);
    let (top, next_slot, full, present, added) =
        (b.label(), b.label(), b.label(), b.label(), b.label());
    b.place(top);
    let out = b.setp(Cmp::Ge, It::U32, probes, MAX_PROBE);
    b.branch(out, true, full);
    poll_full(b, probes, err_word, full);
    let at = entry_addr(b, table, i, 1);
    let cur = b.reg(Class::B64);
    b.push(Inst::LdRelaxed {
        d: cur,
        a: at,
        off: 0,
    });
    let same = b.setp(Cmp::Eq, It::U64, cur, fp);
    b.branch(same, true, present);
    let taken = b.setp(Cmp::Ne, It::U64, cur, 0);
    b.branch(taken, true, next_slot);
    let seen = b.reg(Class::B64);
    b.push(Inst::Atom {
        op: Atom::Cas,
        d: seen,
        a: at,
        off: 0,
        b: Src::Imm(0),
        c: Some(Src::Reg(fp)),
    });
    let won = b.setp(Cmp::Eq, It::U64, seen, 0);
    b.branch(won, true, added);
    let same = b.setp(Cmp::Eq, It::U64, seen, fp);
    b.branch(same, true, present);
    b.place(next_slot);
    update(b, Op2::Add, It::U64, i, 1);
    let wrap = b.setp(Cmp::Eq, It::U64, i, cap);
    b.push(Inst::Selp {
        t: It::U64,
        d: i,
        a: Src::Imm(0),
        b: Src::Reg(i),
        p: wrap,
    });
    update(b, Op2::Add, It::U32, probes, 1);
    b.goto(top);
    b.place(full);
    publish_full(b, err_word);
    ret_with(b, ret, 2);
    b.place(present);
    let v = b.op2(Op2::Shl, It::U64, i, 2);
    ret_with(b, ret, v);
    b.place(added);
    let v = b.op2(Op2::Shl, It::U64, i, 2);
    let v = b.op2(Op2::Or, It::U64, v, 1);
    ret_with(b, ret, v);
    f
}

/// `lv_resolve(ids, dst, lo, n)`: real edges `lo .. lo + n` name their target by its id
/// rather than its slot
fn resolve() -> Function {
    let mut b = Body::default();
    let p = params(&mut b, &RESOLVE_PARAMS, &[true, true, false, false]);
    let [ids, dst, lo, n] = [p[0], p[1], p[2], p[3]];
    let t = tid(&mut b);
    let done = b.label();
    let out = b.setp(Cmp::Ge, It::U64, t, n);
    b.branch(out, true, done);
    let e = b.op2(Op2::Add, It::U64, lo, t);
    let a = at32(&mut b, dst, e);
    let slot = b.ld(Space::Global, Mt::U32, a, 0);
    let ia = at32(&mut b, ids, slot);
    let id = b.ld(Space::Global, Mt::U32, ia, 0);
    st32_plain(&mut b, a, id);
    b.place(done);
    b.push(Inst::Ret);
    entry(RESOLVE, &RESOLVE_PARAMS, b)
}

// ---------------------------------------------------------------- the recording

/// The recording kernels of one model
struct Rec<'a, 'm> {
    k: Kernels<'a, 'm>,
    live: &'a LiveMeta,
    /// u64 words of state and of step atom bits
    sw: u64,
    ew: u64,
}

/// The counters a recording kernel flushes: generated, generated in the model, added and
/// error bits, u64s, and the lowest failed invariant code, a u32
struct Counts {
    gen_all: Reg,
    gen_in: Reg,
    added: Reg,
    err: Reg,
    inv: Reg,
}

impl Counts {
    fn new(b: &mut Body) -> Self {
        Counts {
            gen_all: b.imm(Class::B64, 0),
            gen_in: b.imm(Class::B64, 0),
            added: b.imm(Class::B64, 0),
            err: b.imm(Class::B64, 0),
            inv: b.imm(Class::B32, 0),
        }
    }

    fn flush(&self, b: &mut Body, ctl: Reg) {
        flush(b, ctl, [self.gen_all, self.gen_in, self.added, self.err]);
        flush_inv(b, ctl, self.inv);
    }
}

/// The frontier search needs just a failure bit. It stores no edge and never adds
/// a synthetic stutter. The ordered replay identifies the first false or raising atom.
pub(crate) fn actions_fn(cx: &ModuleCx<'_>, data: &mut DataSet, live: &LiveMeta) -> R<Function> {
    let w = cx.words as usize;
    let (mut f, p, ret) = func("ws_actions", &vec![Class::B64; 2 * w], Some(Class::B64));
    let b = &mut f.body;
    let real = ne32(b, 1, 0);
    let zero = b.imm(Class::B64, 0);
    let out = Val::Agg(vec![Val::S(zero); live.step_words()]);
    let (code, outs) = translate_out(
        cx,
        data,
        b,
        cx.func("live_step")?,
        vec![state_val(&p[..w]), state_val(&p[w..]), Val::S(real), out],
        None,
    )?;
    let bits = out_words(outs, live.step_words() as u64, "live_step")?;
    let Val::S(code) = code else {
        return Err("live_step returns no code".into());
    };
    let mut ok = eq32(b, code, 0);
    for &(_, at) in &live.action {
        let holds = bit(b, &bits, at);
        ok = b.plogic(PLogic::And, ok, holds);
    }
    let err = b.selp(It::U64, 0, warpspec_abi::ERR_ACTION, ok);
    ret_with(b, ret.expect("a return register"), err);
    Ok(f)
}

fn state_val(s: &[Reg]) -> Val {
    Val::Agg(s.iter().map(|&r| Val::S(r)).collect())
}

/// The u64 registers of the one `&mut` parameter a translated atom function left
fn out_words(outs: Vec<Val>, words: u64, what: &str) -> R<Vec<Reg>> {
    let [out] = <[Val; 1]>::try_from(outs).map_err(|_| format!("{what}: one out parameter"))?;
    let mut regs = Vec::new();
    out.leaves(&mut regs);
    if regs.len() as u64 != words || regs.iter().any(|r| r.class != Class::B64) {
        return Err(format!("{what}: not {words} words of atom bits"));
    }
    Ok(regs)
}

impl Rec<'_, '_> {
    /// `lv_atoms(sbits, id, init, words...)`: stores state `id`'s atom bits; gives
    /// live_state's error code
    fn atoms_fn(&self, data: &mut DataSet) -> R<Function> {
        let w = self.k.w as usize;
        let mut classes = vec![Class::B64, Class::B64, Class::B32];
        classes.extend(vec![Class::B64; w]);
        let (mut f, p, r) = func(ATOMS_FN, &classes, Some(Class::B32));
        let ret = r.expect("a return register");
        let b = &mut f.body;
        let [sbits, id, init] = [p[0], p[1], p[2]];
        let s = &p[3..];
        let init = ne32(b, init, 0);
        let zero = b.imm(Class::B64, 0);
        let out = Val::Agg(vec![Val::S(zero); self.sw as usize]);
        let cx = self.k.cx;
        let (code, outs) = translate_out(
            cx,
            data,
            b,
            cx.func("live_state")?,
            vec![state_val(s), Val::S(init), out],
            None,
        )?;
        let words = out_words(outs, self.sw, "live_state")?;
        let a = entry_addr(b, sbits, id, self.sw);
        store_state(b, a, &words);
        let Val::S(code) = code else {
            return Err("live_state returns no code".into());
        };
        ret_with(b, ret, code);
        Ok(f)
    }

    /// `lv_step(ebits, ctl, e, real, s..., t...)`: stores the step atoms of `s -> t` as edge
    /// `e`, and adds a step atom's error and, for a step Next took, the `[][A]_v` conjunct it
    /// fails to the level's least and greatest in the control words
    fn step_fn(&self, data: &mut DataSet) -> R<Function> {
        let w = self.k.w as usize;
        let mut classes = vec![Class::B64, Class::B64, Class::B64, Class::B32];
        classes.extend(vec![Class::B64; 2 * w]);
        let (mut f, p, _) = func(STEP_FN, &classes, None);
        let b = &mut f.body;
        let [ebits, ctl, e, real] = [p[0], p[1], p[2], p[3]];
        let (s, t) = (&p[4..4 + w], &p[4 + w..]);
        let real = ne32(b, real, 0);
        let zero = b.imm(Class::B64, 0);
        let out = Val::Agg(vec![Val::S(zero); self.ew as usize]);
        let cx = self.k.cx;
        let (code, outs) = translate_out(
            cx,
            data,
            b,
            cx.func("live_step")?,
            vec![state_val(s), state_val(t), Val::S(real), out],
            None,
        )?;
        let bits = out_words(outs, self.ew, "live_step")?;
        let a = entry_addr(b, ebits, e, self.ew);
        store_state(b, a, &bits);
        let Val::S(code) = code else {
            return Err("live_step returns no code".into());
        };
        let erred = ne32(b, code, 0);
        when(b, erred, |b| {
            let c = b.cvt(It::U64, It::U32, code);
            min_max(b, ctl, R_ACT_MIN + 2, c);
        });
        if !self.live.action.is_empty() {
            when(b, real, |b| {
                // which `[][A]_v` conjunct a real step fails, as the CPU pass decides it:
                // 2k + 1 for the first in order that is false, 2k + 2 for the first that errs
                let key = b.imm(Class::B64, 0);
                let done = b.label();
                for (i, (_, at)) in self.live.action.iter().enumerate() {
                    let i = i as u64;
                    let errs = eq32(b, code, u64::from(*at) + 1);
                    when(b, errs, |b| {
                        mov(b, key, 2 * i + 2);
                        b.goto(done);
                    });
                    let holds = bit(b, &bits, *at);
                    unless(b, holds, |b| {
                        mov(b, key, 2 * i + 1);
                        b.goto(done);
                    });
                }
                b.place(done);
                let failed = b.setp(Cmp::Ne, It::U64, key, 0);
                when(b, failed, |b| min_max(b, ctl, R_ACT_MIN, key));
            });
        }
        b.push(Inst::Ret);
        Ok(f)
    }

    /// `lv_emit(table, cap, ids, states, sbits, src, dst, ebits, ctl, cap_states, cap_edges,
    /// cur_id, cur..., t...)`: the recording sink's emit, msl/live.metal's `LiveSink::emit`.
    /// Inserts `t`, and when it is new gives it the next id, stores it and its atoms and checks
    /// its invariants; then records the step `cur -> t` as the next real edge. Returns what it
    /// did packed as the search's `ws_emit` does
    fn emit_fn(&self) -> Function {
        let w = self.k.w as usize;
        let (mut f, p, r) = func(EMIT_FN, &vec![Class::B64; 12 + 2 * w], Some(Class::B64));
        let ret = r.expect("a return register");
        let b = &mut f.body;
        let [
            table,
            cap,
            ids,
            states,
            sbits,
            src,
            dst,
            ebits,
            ctl,
            cap_states,
            cap_edges,
            cur_id,
        ] = [
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
        ];
        let (cur, t) = (&p[12..12 + w], &p[12 + w..]);
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), t.to_vec())
            .expect("a return register");
        let err_word = b.op2(Op2::Add, It::U64, ctl, 8 * R_ERR as u64);
        let r = b
            .call(INSERT_FN, Some(Class::B64), vec![table, cap, fp, err_word])
            .expect("a return register");
        let kind = b.op2(Op2::And, It::U64, r, 3);
        let slot = b.op2(Op2::Shr, It::U64, r, 2);
        let full = b.setp(Cmp::Eq, It::U64, kind, 2);
        when(b, full, |b| ret_with(b, ret, ERR_TABLE_FULL << 8));
        let err = b.imm(Class::B64, 0);
        let code = b.imm(Class::B32, 0);
        let new = b.imm(Class::B64, 0);
        let is_new = b.setp(Cmp::Eq, It::U64, kind, 1);
        when(b, is_new, |b| {
            let id = atom(b, Atom::Add, Class::B64, ctl, 8 * R_STATES as u64, 1u64);
            let over = b.setp(Cmp::Ge, It::U64, id, cap_states);
            when(b, over, |b| ret_with(b, ret, ERR_STATES_FULL << 8));
            mov(b, new, 1u64);
            let a = entry_addr(b, states, id, self.k.w);
            store_state(b, a, t);
            let ia = at32(b, ids, slot);
            let id32 = b.cvt(It::U32, It::U64, id);
            st32_plain(b, ia, id32);
            let c = b
                .call(INVARIANTS_FN, Some(Class::B32), t.to_vec())
                .expect("a return register");
            mov(b, code, c);
            let failed = ne32(b, c, 0);
            when(b, failed, |b| {
                update(b, Op2::Or, It::U64, err, ERR_INVARIANT)
            });
            let no = b.imm(Class::B32, 0);
            let mut args = vec![sbits, id, no];
            args.extend_from_slice(t);
            let ec = b
                .call(ATOMS_FN, Some(Class::B32), args)
                .expect("a return register");
            let erred = ne32(b, ec, 0);
            when(b, erred, |b| {
                let c = b.cvt(It::U64, It::U32, ec);
                min_max(b, ctl, R_ACT_MIN + 4, c);
            });
        });
        let pack = |b: &mut Body, err: Reg| {
            let c = b.cvt(It::U64, It::U32, code);
            let hi = b.op2(Op2::Shl, It::U64, c, 32);
            let e = b.op2(Op2::Shl, It::U64, err, 8);
            let v = b.op2(Op2::Or, It::U64, hi, e);
            b.op2(Op2::Or, It::U64, v, new)
        };
        let e = atom(b, Atom::Add, Class::B64, ctl, 8 * R_EDGES as u64, 1u64);
        let over = b.setp(Cmp::Ge, It::U64, e, cap_edges);
        when(b, over, |b| {
            let full = b.op2(Op2::Or, It::U64, err, ERR_EDGES_FULL);
            let v = pack(b, full);
            ret_with(b, ret, v);
        });
        let at = b.op2(Op2::Add, It::U64, cap_states, e);
        let sa = at32(b, src, at);
        let c32 = b.cvt(It::U32, It::U64, cur_id);
        st32_plain(b, sa, c32);
        let da = at32(b, dst, at);
        let s32 = b.cvt(It::U32, It::U64, slot);
        st32_plain(b, da, s32);
        let yes = b.imm(Class::B32, 1);
        let mut args = vec![ebits, ctl, at, yes];
        args.extend_from_slice(cur);
        args.extend_from_slice(t);
        b.call(STEP_FN, None, args);
        let v = pack(b, err);
        ret_with(b, ret, v);
        f
    }

    fn rec_params(b: &mut Body) -> Vec<Reg> {
        params(b, &REC_PARAMS, &REC_PTRS)
    }

    /// [`SEED`]: thread i adds initial state i, which the host stored at id i in Init's order
    /// with duplicates dropped: its table slot, invariants and atoms. Its state atom error
    /// goes to `init_err[i]`, so the host can name the first in Init's order
    fn seed(&self) -> Function {
        let mut b = Body::default();
        let p = Self::rec_params(&mut b);
        let ie = params(&mut b, &["p_init_err"], &[true])[0];
        let [table, cap, ids, states, sbits, ctl, n] = [p[0], p[1], p[2], p[3], p[4], p[8], p[12]];
        let k = Counts::new(&mut b);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, n);
        b.branch(out, true, done);
        let a = entry_addr(&mut b, states, t, self.k.w);
        let s: Vec<Reg> = (0..self.k.w)
            .map(|j| b.ld(Space::Global, Mt::U64, a, 8 * j as i64))
            .collect();
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), s.clone())
            .expect("a return register");
        let err_word = b.op2(Op2::Add, It::U64, ctl, 8 * R_ERR as u64);
        let r = b
            .call(INSERT_FN, Some(Class::B64), vec![table, cap, fp, err_word])
            .expect("a return register");
        let kind = b.op2(Op2::And, It::U64, r, 3);
        let slot = b.op2(Op2::Shr, It::U64, r, 2);
        let full = b.setp(Cmp::Eq, It::U64, kind, 2);
        let seen = b.setp(Cmp::Eq, It::U64, kind, 0);
        if_else(
            &mut b,
            full,
            |b| update(b, Op2::Or, It::U64, k.err, ERR_TABLE_FULL),
            |b| {
                if_else(
                    b,
                    seen,
                    |b| update(b, Op2::Or, It::U64, k.err, ERR_INIT),
                    |b| {
                        let ia = at32(b, ids, slot);
                        let t32 = b.cvt(It::U32, It::U64, t);
                        st32_plain(b, ia, t32);
                        let c = b
                            .call(INVARIANTS_FN, Some(Class::B32), s.clone())
                            .expect("a return register");
                        mov(b, k.inv, c);
                        let failed = ne32(b, c, 0);
                        when(b, failed, |b| {
                            update(b, Op2::Or, It::U64, k.err, ERR_INVARIANT)
                        });
                        let no = b.imm(Class::B32, 0);
                        let mut temp_args = vec![sbits, t, no];
                        temp_args.extend_from_slice(&s);
                        let temp_ec = b
                            .call(ATOMS_FN, Some(Class::B32), temp_args)
                            .expect("a return register");
                        let yes = b.imm(Class::B32, 1);
                        let mut args = vec![sbits, t, yes];
                        args.extend_from_slice(&s);
                        let ec = b
                            .call(ATOMS_FN, Some(Class::B32), args)
                            .expect("a return register");
                        // store (temporal atom error, init+temporal atom error, invariant code)
                        // per initial state so the host evaluates temporal atoms before invariants
                        // and initial-state properties in Init's order, as TLC does
                        let t2 = b.op2(Op2::Shl, It::U64, t, 1u64);
                        let t3 = b.op2(Op2::Add, It::U64, t2, t);
                        let ea = at32(b, ie, t3);
                        st32_plain(b, ea, temp_ec);
                        let sa = b.op2(Op2::Add, It::U64, ea, 4u64);
                        st32_plain(b, sa, ec);
                        let ca = b.op2(Op2::Add, It::U64, ea, 8u64);
                        st32_plain(b, ca, c);
                    },
                )
            },
        );
        b.place(done);
        k.flush(&mut b, ctl);
        b.push(Inst::Ret);
        let mut names = REC_PARAMS.to_vec();
        names.push("p_init_err");
        entry(SEED, &names, b)
    }

    /// [`EXPAND`]: expands states `lo .. lo + n`, one BFS level: each state's stuttering step,
    /// then its successors through `lv_emit`, the model's `successors` inlined; a state with
    /// none is a deadlock under [`FLAG_DEADLOCK`], as in the safety search's kernels
    fn expand(&self, data: &mut DataSet) -> R<Function> {
        let mut b = Body::default();
        let p = Self::rec_params(&mut b);
        let flags = params(&mut b, &["p_flags"], &[false])[0];
        let [states, src, dst, ebits, ctl, lo, n] = [p[3], p[5], p[6], p[7], p[8], p[11], p[12]];
        let k = Counts::new(&mut b);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, n);
        b.branch(out, true, done);
        // a full buffer stops the search, so the rest of the level need not be expanded
        let e3 = b.reg(Class::B64);
        b.push(Inst::LdRelaxed {
            d: e3,
            a: ctl,
            off: 8 * R_ERR as i64,
        });
        let full = b.op2(Op2::And, It::U64, e3, FULL);
        let stop = b.setp(Cmp::Ne, It::U64, full, 0);
        b.branch(stop, true, done);
        let id = b.op2(Op2::Add, It::U64, lo, t);
        let a = entry_addr(&mut b, states, id, self.k.w);
        // other threads store the next level's states into this buffer meanwhile
        let s: Vec<Reg> = (0..self.k.w)
            .map(|j| b.ld(Space::Global, Mt::U64, a, 8 * j as i64))
            .collect();
        let id32 = b.cvt(It::U32, It::U64, id);
        let sa = at32(&mut b, src, id);
        st32_plain(&mut b, sa, id32);
        let da = at32(&mut b, dst, id);
        st32_plain(&mut b, da, id32);
        let no = b.imm(Class::B32, 0);
        let mut args = vec![ebits, ctl, id, no];
        args.extend_from_slice(&s);
        args.extend_from_slice(&s);
        b.call(STEP_FN, None, args);
        let mut ctx = p[..11].to_vec();
        ctx.push(id);
        ctx.extend_from_slice(&s);
        let sink = LiveSink(BfsSink {
            ctx,
            gen_all: k.gen_all,
            gen_in: k.gen_in,
            added: k.added,
            err: k.err,
            inv: k.inv,
            pruned: self.k.pruned,
        });
        let f = self.k.cx.func("successors")?;
        let count = translate(self.k.cx, data, &mut b, f, vec![state_val(&s)], Some(&sink))?;
        let Val::S(count) = count else {
            return Err("successors returns no count".into());
        };
        let dl = b.op2(Op2::And, It::U64, flags, FLAG_DEADLOCK);
        let check = b.setp(Cmp::Ne, It::U64, dl, 0);
        let none = b.setp(Cmp::Eq, It::U32, count, 0);
        let dead = b.plogic(PLogic::And, none, check);
        let flag = b.selp(It::U64, ERR_DEADLOCK, 0, dead);
        update(&mut b, Op2::Or, It::U64, k.err, flag);
        b.place(done);
        k.flush(&mut b, ctl);
        b.push(Inst::Ret);
        let mut names = REC_PARAMS.to_vec();
        names.push("p_flags");
        Ok(entry(EXPAND, &names, b))
    }
}

/// The expand kernel's sink: the search's counters, its successors going to [`EMIT_FN`],
/// which records the edge as well as inserting the state
struct LiveSink(BfsSink);

impl Sink for LiveSink {
    fn generated(&self, b: &mut Body) {
        self.0.generated(b);
    }

    fn overflow(&self, b: &mut Body) {
        self.0.overflow(b);
    }

    fn emit(&self, b: &mut Body, state: Vec<Reg>) {
        self.0.emit_through(b, EMIT_FN, state);
    }

    // the pass refuses a model that checks pruned states, so its lowering makes no such call
    fn pruned(&self, b: &mut Body, code: Reg) {
        self.0.pruned(b, code);
    }
}

/// Folds the u64 `v` into the (min, max) pair of control words at `at`
fn min_max(b: &mut Body, ctl: Reg, at: usize, v: Reg) {
    atom(b, Atom::Min, Class::B64, ctl, 8 * at as u64, v);
    atom(b, Atom::Max, Class::B64, ctl, 8 * (at as u64 + 1), v);
}

// ---------------------------------------------------------------- the product

/// One liveness check's sweeps: its tableau and the model's fairness, unrolled
struct Prod<'a> {
    c: usize,
    chk: &'a Check,
    live: &'a LiveMeta,
    k: u32,
    n_acc: u32,
    fw: u32,
    sw: u64,
    ew: u64,
    /// The acceptance sets each node is in
    acc: Vec<Vec<u32>>,
}

/// A sweep's parameters
struct Pp {
    src: Reg,
    dst: Reg,
    sbits: Reg,
    ebits: Reg,
    pctl: Reg,
    reach: Reg,
    par: Reg,
    lab: Reg,
    col: Reg,
    mark: Reg,
    comp: Reg,
    flags: Reg,
    round: Reg,
    need: Reg,
    need_x: Reg,
}

/// A thread's state: its id, its cells' first id, and the byte offset of its row of cells
struct Row {
    s: Reg,
    sk: Reg,
    off: Reg,
}

/// An edge sweep's thread: its edge, source and target rows, the step and state literals of
/// every tableau node over its atoms, and whether it is a self-loop
struct Edge {
    eb: Vec<Reg>,
    tb: Vec<Reg>,
    s: Row,
    t: Row,
    sok: Vec<Option<Reg>>,
    tok: Vec<Option<Reg>>,
    self_loop: Reg,
}

impl<'a> Prod<'a> {
    fn new(c: usize, chk: &'a Check, live: &'a LiveMeta) -> Self {
        let k = chk.nodes.len() as u32;
        let n_acc = chk.accept.len() as u32;
        let mut acc = vec![Vec::new(); k as usize];
        for (i, set) in chk.accept.iter().enumerate() {
            for &q in set {
                acc[q as usize].push(i as u32);
            }
        }
        Prod {
            c,
            chk,
            live,
            k,
            n_acc,
            fw: flag_words(n_acc, live.fair.len() as u32),
            sw: live.state_words() as u64,
            ew: live.step_words() as u64,
            acc,
        }
    }

    fn lits(&self, q: u32) -> &[u32] {
        &self.chk.nodes[q as usize].lits
    }

    fn succ(&self, q: u32) -> &[u32] {
        &self.chk.nodes[q as usize].succ
    }

    fn fb(&self, j: usize, which: u32) -> u32 {
        fair_bit(self.n_acc, j as u32, which)
    }

    /// The row of state `s`, a u32
    fn row(&self, b: &mut Body, s: Reg) -> Row {
        let sk = b.op2(Op2::Mul, It::U32, s, u64::from(self.k));
        let s64 = b.cvt(It::U64, It::U32, s);
        let off = b.op2(Op2::Mul, It::U64, s64, u64::from(self.k) * 4);
        Row { s, sk, off }
    }

    /// The address of `base`'s cells of `row`; cell q is 4q bytes past it
    fn at(b: &mut Body, base: Reg, row: &Row) -> Reg {
        b.op2(Op2::Add, It::U64, base, row.off)
    }

    /// Cell q of `row`'s id
    fn cell(b: &mut Body, row: &Row, q: u32) -> Reg {
        b.op2(Op2::Add, It::U32, row.sk, u64::from(q))
    }

    /// The flags of the component whose root + 1 is `r`
    fn flags_of(&self, b: &mut Body, flags: Reg, r1: Reg) -> Reg {
        let r = b.op2(Op2::Sub, It::U32, r1, 1);
        let r64 = b.cvt(It::U64, It::U32, r);
        let off = b.op2(Op2::Mul, It::U64, r64, u64::from(self.fw) * 4);
        b.op2(Op2::Add, It::U64, flags, off)
    }

    /// The sweep's kernel
    fn sweep(&self, sweep: Sweep) -> Function {
        let mut b = Body::default();
        let ptrs: Vec<bool> = (0..PROD_PARAMS.len()).map(|i| i < PROD_PTRS).collect();
        let r = params(&mut b, &PROD_PARAMS, &ptrs);
        let p = Pp {
            src: r[0],
            dst: r[1],
            sbits: r[2],
            ebits: r[3],
            pctl: r[4],
            reach: r[5],
            par: r[6],
            lab: r[7],
            col: r[8],
            mark: r[9],
            comp: r[10],
            flags: r[11],
            round: r[14],
            need: r[15],
            need_x: r[16],
        };
        let (lo, n) = (r[12], r[13]);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, n);
        b.branch(out, true, done);
        let i = b.op2(Op2::Add, It::U64, lo, t);
        if sweep.over_edges() {
            let e = self.edge(&mut b, &p, i);
            match sweep {
                Sweep::ReachStep => self.reach_step(&mut b, &p, &e),
                Sweep::ColStep => self.col_step(&mut b, &p, &e),
                Sweep::MarkStep => self.mark_step(&mut b, &p, &e),
                Sweep::TrimEdge => self.trim_edge(&mut b, &p, &e),
                Sweep::FlagsEdge => self.flags_edge(&mut b, &p, &e),
                Sweep::SeekStep => self.seek_step(&mut b, &p, &e),
                _ => unreachable!("an edge sweep"),
            }
        } else {
            let s = b.cvt(It::U32, It::U64, i);
            let row = self.row(&mut b, s);
            match sweep {
                Sweep::ReachInit => self.reach_init(&mut b, &p, &row),
                Sweep::LabInit => self.lab_init(&mut b, &p, &row),
                Sweep::ColInit => self.col_init(&mut b, &p, &row),
                Sweep::MarkInit => self.mark_init(&mut b, &p, &row),
                Sweep::Settle => self.settle(&mut b, &p, &row),
                Sweep::FlagsCell => self.flags_cell(&mut b, &p, &row),
                Sweep::Verdict => self.verdict(&mut b, &p, &row),
                Sweep::Prune => self.prune(&mut b, &p, &row),
                Sweep::Start => self.start(&mut b, &p, &row),
                Sweep::SeekInit => self.seek_init(&mut b, &p, &row),
                Sweep::TrimInit => self.trim_init(&mut b, &p, &row),
                Sweep::TrimCell => self.trim_cell(&mut b, &p, &row),
                _ => unreachable!("a state sweep"),
            }
        }
        b.place(done);
        b.push(Inst::Ret);
        entry(&sweep.kernel(self.c), &PROD_PARAMS, b)
    }

    /// Edge `e`'s thread: its rows and its literals over every node
    fn edge(&self, b: &mut Body, p: &Pp, e: Reg) -> Edge {
        let sa = at32(b, p.src, e);
        let s = b.ld(Space::GlobalNc, Mt::U32, sa, 0);
        let da = at32(b, p.dst, e);
        let t = b.ld(Space::GlobalNc, Mt::U32, da, 0);
        let eb = words_at(b, p.ebits, e, self.ew);
        let tb = words_at(b, p.sbits, t, self.sw);
        let sok = (0..self.k)
            .map(|q| lits_ok(b, &eb, self.lits(q), true))
            .collect();
        let mut tok = vec![None; self.k as usize];
        let mut seen = vec![false; self.k as usize];
        for q in 0..self.k {
            for &q2 in self.succ(q) {
                if !seen[q2 as usize] {
                    seen[q2 as usize] = true;
                    tok[q2 as usize] = lits_ok(b, &tb, self.lits(q2), false);
                }
            }
        }
        let self_loop = eq32(b, s, t);
        let s = self.row(b, s);
        let t = self.row(b, t);
        Edge {
            eb,
            tb,
            s,
            t,
            sok,
            tok,
            self_loop,
        }
    }

    /// Calls `f(b, q2)` for each product successor (t, q2) of cell (s, q) along the edge
    fn each_succ(&self, b: &mut Body, e: &Edge, q: u32, f: &mut dyn FnMut(&mut Body, u32)) {
        when_opt(b, e.sok[q as usize], |b| {
            for &q2 in self.succ(q) {
                when_opt(b, e.tok[q2 as usize], |b| f(b, q2));
            }
        });
    }

    /// Repeats `body` while it asks to: a stuttering edge stays on one state, so its thread
    /// goes round until that state's cells settle. `body` gets `changed` and `again` flags
    /// (u32s), and sets `again` with [`Prod::changed`]
    fn settle_loop(b: &mut Body, p: &Pp, body: impl Fn(&mut Body, Reg, Reg)) {
        let changed = b.imm(Class::B32, 0);
        let again = b.imm(Class::B32, 0);
        let top = b.label();
        b.place(top);
        mov(b, again, 0u64);
        body(b, changed, again);
        let more = ne32(b, again, 0);
        b.branch(more, true, top);
        Self::report_changed(b, p, changed);
    }

    /// Records a change, and that the thread goes round again when its edge is a self-loop
    fn changed(b: &mut Body, e: &Edge, changed: Reg, again: Reg) {
        mov(b, changed, 1u64);
        b.push(Inst::Selp {
            t: It::U32,
            d: again,
            a: Src::Imm(1),
            b: Src::Reg(again),
            p: e.self_loop,
        });
    }

    fn report_changed(b: &mut Body, p: &Pp, changed: Reg) {
        let any = ne32(b, changed, 0);
        when(b, any, |b| st32(b, p.pctl, 4 * P_CHANGED as u64, 1u64));
    }

    fn reach_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let sb = words_at(b, p.sbits, row.s, self.sw);
        let reach = Self::at(b, p.reach, row);
        for q in 0..self.k {
            if !self.chk.nodes[q as usize].init {
                continue;
            }
            let ok = lits_ok(b, &sb, self.lits(q), false);
            when_opt(b, ok, |b| st32(b, reach, 4 * u64::from(q), 1u64));
        }
    }

    fn reach_step(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let (rs, rt) = (Self::at(b, p.reach, &e.s), Self::at(b, p.reach, &e.t));
        let pt = Self::at(b, p.par, &e.t);
        Self::settle_loop(b, p, |b, changed, again| {
            for q in 0..self.k {
                let r = ld32(b, rs, 4 * u64::from(q));
                let reached = ne32(b, r, 0);
                when(b, reached, |b| {
                    let u = Self::cell(b, &e.s, q);
                    self.each_succ(b, e, q, &mut |b, q2| {
                        let off = 4 * u64::from(q2);
                        let rv = ld32(b, rt, off);
                        let fresh = eq32(b, rv, 0);
                        when(b, fresh, |b| {
                            let old = cas32(b, rt, off, 0u64, 2u64);
                            let won = eq32(b, old, 0);
                            when(b, won, |b| {
                                st32(b, pt, off, u);
                                Self::changed(b, e, changed, again);
                            });
                        });
                    });
                });
            }
        });
    }

    fn lab_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (reach, lab) = (Self::at(b, p.reach, row), Self::at(b, p.lab, row));
        let cnt = b.imm(Class::B32, 0);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let r = ld32(b, reach, off);
            let reached = ne32(b, r, 0);
            when(b, reached, |b| {
                st32(b, lab, off, 1u64);
                update(b, Op2::Add, It::U32, cnt, 1);
            });
        }
        let any = ne32(b, cnt, 0);
        when(b, any, |b| {
            atom(b, Atom::Add, Class::B32, p.pctl, 4 * P_NODES as u64, cnt);
        });
    }

    fn col_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (lab, col) = (Self::at(b, p.lab, row), Self::at(b, p.col, row));
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, lab, off);
            let active = ne32(b, l, 0);
            when(b, active, |b| {
                let v = Self::cell(b, row, q);
                st32(b, col, off, v);
            });
        }
    }

    fn col_step(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let (ls, lt) = (Self::at(b, p.lab, &e.s), Self::at(b, p.lab, &e.t));
        let (cs, ct) = (Self::at(b, p.col, &e.s), Self::at(b, p.col, &e.t));
        Self::settle_loop(b, p, |b, changed, again| {
            for q in 0..self.k {
                let l = ld32(b, ls, 4 * u64::from(q));
                let active = ne32(b, l, 0);
                when(b, active, |b| {
                    let c = ld32(b, cs, 4 * u64::from(q));
                    self.each_succ(b, e, q, &mut |b, q2| {
                        let off = 4 * u64::from(q2);
                        let lv = ld32(b, lt, off);
                        let cv = ld32(b, ct, off);
                        let same = eq32(b, lv, l);
                        let less = b.setp(Cmp::Lt, It::U32, cv, c);
                        let go = and(b, same, less);
                        when(b, go, |b| {
                            atom(b, Atom::Max, Class::B32, ct, off, c);
                            Self::changed(b, e, changed, again);
                        });
                    });
                });
            }
        });
    }

    fn mark_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (lab, col, mark) = (
            Self::at(b, p.lab, row),
            Self::at(b, p.col, row),
            Self::at(b, p.mark, row),
        );
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, lab, off);
            let active = ne32(b, l, 0);
            when(b, active, |b| {
                let v = Self::cell(b, row, q);
                let c = ld32(b, col, off);
                let root = eq32(b, c, v);
                let m = b.selp(It::U32, 1u64, 0u64, root);
                st32(b, mark, off, m);
            });
        }
    }

    fn mark_step(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let (ls, lt) = (Self::at(b, p.lab, &e.s), Self::at(b, p.lab, &e.t));
        let (cs, ct) = (Self::at(b, p.col, &e.s), Self::at(b, p.col, &e.t));
        let (ms, mt) = (Self::at(b, p.mark, &e.s), Self::at(b, p.mark, &e.t));
        Self::settle_loop(b, p, |b, changed, again| {
            for q in 0..self.k {
                let off = 4 * u64::from(q);
                let l = ld32(b, ls, off);
                let m = ld32(b, ms, off);
                let active = ne32(b, l, 0);
                let unmarked = eq32(b, m, 0);
                let go = and(b, active, unmarked);
                when(b, go, |b| {
                    let c = ld32(b, cs, off);
                    let hit = b.imm(Class::B32, 0);
                    self.each_succ(b, e, q, &mut |b, q2| {
                        let o2 = 4 * u64::from(q2);
                        let lv = ld32(b, lt, o2);
                        let cv = ld32(b, ct, o2);
                        let mv = ld32(b, mt, o2);
                        let same_l = eq32(b, lv, l);
                        let same_c = eq32(b, cv, c);
                        let marked = ne32(b, mv, 0);
                        let x = and(b, same_l, same_c);
                        let x = and(b, x, marked);
                        b.push(Inst::Selp {
                            t: It::U32,
                            d: hit,
                            a: Src::Imm(1),
                            b: Src::Reg(hit),
                            p: x,
                        });
                    });
                    let any = ne32(b, hit, 0);
                    when(b, any, |b| {
                        st32(b, ms, off, 1u64);
                        // a marked cell of this state may mark another along the stuttering step
                        Self::changed(b, e, changed, again);
                    });
                });
            }
        });
    }

    fn settle(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (lab, col, mark, comp) = (
            Self::at(b, p.lab, row),
            Self::at(b, p.col, row),
            Self::at(b, p.mark, row),
            Self::at(b, p.comp, row),
        );
        let active = b.imm(Class::B32, 0);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, lab, off);
            let live = ne32(b, l, 0);
            when(b, live, |b| {
                let c = ld32(b, col, off);
                let c1 = b.op2(Op2::Add, It::U32, c, 1);
                let m = ld32(b, mark, off);
                let marked = ne32(b, m, 0);
                if_else(
                    b,
                    marked,
                    |b| {
                        st32(b, comp, off, c1);
                        st32(b, lab, off, 0u64);
                    },
                    |b| {
                        st32(b, lab, off, c1);
                        mov(b, active, 1u64);
                    },
                );
            });
        }
        let any = ne32(b, active, 0);
        when(b, any, |b| st32(b, p.pctl, 4 * P_ACTIVE as u64, 1u64));
    }

    fn trim_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (lab, col, mark) = (
            Self::at(b, p.lab, row),
            Self::at(b, p.col, row),
            Self::at(b, p.mark, row),
        );
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, lab, off);
            let active = ne32(b, l, 0);
            when(b, active, |b| {
                st32(b, col, off, 0u64);
                st32(b, mark, off, 0u64);
            });
        }
    }

    fn trim_edge(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let (ls, lt) = (Self::at(b, p.lab, &e.s), Self::at(b, p.lab, &e.t));
        let ct = Self::at(b, p.col, &e.t);
        let ms = Self::at(b, p.mark, &e.s);
        let moves = b.pnot(e.self_loop);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, ls, off);
            let active = ne32(b, l, 0);
            when(b, active, |b| {
                let out = b.imm(Class::B32, 0);
                self.each_succ(b, e, q, &mut |b, q2| {
                    let o2 = 4 * u64::from(q2);
                    let lv = ld32(b, lt, o2);
                    let same = eq32(b, lv, l);
                    // a cell other than itself: another node, or another state
                    let other = if q2 == q { and(b, same, moves) } else { same };
                    when(b, other, |b| {
                        mov(b, out, 1u64);
                        let c = ld32(b, ct, o2);
                        let none = eq32(b, c, 0);
                        when(b, none, |b| st32(b, ct, o2, 1u64));
                    });
                });
                let has_out = ne32(b, out, 0);
                when(b, has_out, |b| {
                    let m = ld32(b, ms, off);
                    let none = eq32(b, m, 0);
                    when(b, none, |b| st32(b, ms, off, 1u64));
                });
            });
        }
    }

    fn trim_cell(&self, b: &mut Body, p: &Pp, row: &Row) {
        let (lab, col, mark, comp) = (
            Self::at(b, p.lab, row),
            Self::at(b, p.col, row),
            Self::at(b, p.mark, row),
            Self::at(b, p.comp, row),
        );
        let changed = b.imm(Class::B32, 0);
        let active = b.imm(Class::B32, 0);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let l = ld32(b, lab, off);
            let live = ne32(b, l, 0);
            when(b, live, |b| {
                let c = ld32(b, col, off);
                let m = ld32(b, mark, off);
                let no_in = eq32(b, c, 0);
                let no_out = eq32(b, m, 0);
                let alone = or(b, no_in, no_out);
                if_else(
                    b,
                    alone,
                    |b| {
                        let v = Self::cell(b, row, q);
                        let v1 = b.op2(Op2::Add, It::U32, v, 1);
                        st32(b, comp, off, v1);
                        st32(b, lab, off, 0u64);
                        mov(b, changed, 1u64);
                    },
                    |b| mov(b, active, 1u64),
                );
            });
        }
        Self::report_changed(b, p, changed);
        let any = ne32(b, active, 0);
        when(b, any, |b| st32(b, p.pctl, 4 * P_ACTIVE as u64, 1u64));
    }

    fn flags_cell(&self, b: &mut Body, p: &Pp, row: &Row) {
        let sb = words_at(b, p.sbits, row.s, self.sw);
        let comp = Self::at(b, p.comp, row);
        for q in 0..self.k {
            let r = ld32(b, comp, 4 * u64::from(q));
            let settled = ne32(b, r, 0);
            when(b, settled, |b| {
                let f = self.flags_of(b, p.flags, r);
                for &i in &self.acc[q as usize] {
                    set_flag(b, f, F_ACCEPT + i);
                }
                for (j, fair) in self.live.fair.iter().enumerate() {
                    let en = bit(b, &sb, fair.enabled);
                    let (on, off) = (self.fb(j, 0), self.fb(j, 1));
                    if_else(b, en, |b| set_flag(b, f, on), |b| set_flag(b, f, off));
                }
            });
        }
    }

    fn flags_edge(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let (cs, ct) = (Self::at(b, p.comp, &e.s), Self::at(b, p.comp, &e.t));
        for q in 0..self.k {
            let r = ld32(b, cs, 4 * u64::from(q));
            let settled = ne32(b, r, 0);
            when(b, settled, |b| {
                let inside = b.imm(Class::B32, 0);
                self.each_succ(b, e, q, &mut |b, q2| {
                    let rv = ld32(b, ct, 4 * u64::from(q2));
                    let same = eq32(b, rv, r);
                    when(b, same, |b| mov(b, inside, 1u64));
                });
                let any = ne32(b, inside, 0);
                when(b, any, |b| {
                    let f = self.flags_of(b, p.flags, r);
                    set_flag(b, f, F_CYCLIC);
                    for (j, fair) in self.live.fair.iter().enumerate() {
                        let taken = bit(b, &e.eb, fair.step);
                        let fb = self.fb(j, 2);
                        when(b, taken, |b| set_flag(b, f, fb));
                    }
                });
            });
        }
    }

    fn verdict(&self, b: &mut Body, p: &Pp, row: &Row) {
        let comp = Self::at(b, p.comp, row);
        for q in 0..self.k {
            let v = Self::cell(b, row, q);
            let v1 = b.op2(Op2::Add, It::U32, v, 1);
            let r = ld32(b, comp, 4 * u64::from(q));
            let root = eq32(b, r, v1);
            when(b, root, |b| {
                let f = self.flags_of(b, p.flags, v1);
                let cyclic = flag(b, f, F_CYCLIC);
                let mut discard = b.pnot(cyclic);
                for i in 0..self.n_acc {
                    let met = flag(b, f, F_ACCEPT + i);
                    let missed = b.pnot(met);
                    discard = or(b, discard, missed);
                }
                let disc = b.selp(It::U32, 1u64, 0u64, discard);
                let prune = b.imm(Class::B32, 0);
                for (j, fair) in self.live.fair.iter().enumerate() {
                    let open = eq32(b, disc, 0);
                    when(b, open, |b| {
                        let taken = flag(b, f, self.fb(j, 2));
                        unless(b, taken, |b| {
                            if fair.strong {
                                let enabled = flag(b, f, self.fb(j, 0));
                                let fb = self.fb(j, 3);
                                when(b, enabled, |b| {
                                    set_flag(b, f, fb);
                                    mov(b, prune, 1u64);
                                });
                            } else {
                                // A is enabled throughout and never taken: no cycle here is fair
                                let disabled = flag(b, f, self.fb(j, 1));
                                unless(b, disabled, |b| mov(b, disc, 1u64));
                            }
                        });
                    });
                }
                let discarded = ne32(b, disc, 0);
                if_else(
                    b,
                    discarded,
                    |b| set_flag(b, f, F_DISCARD),
                    |b| {
                        let pruned = ne32(b, prune, 0);
                        if_else(
                            b,
                            pruned,
                            |b| st32(b, p.pctl, 4 * P_AGAIN as u64, 1u64),
                            |b| {
                                atom(b, Atom::Min, Class::B32, p.pctl, 4 * P_FOUND as u64, v);
                            },
                        );
                    },
                );
            });
        }
    }

    fn prune(&self, b: &mut Body, p: &Pp, row: &Row) {
        let sb = words_at(b, p.sbits, row.s, self.sw);
        let (comp, lab) = (Self::at(b, p.comp, row), Self::at(b, p.lab, row));
        let active = b.imm(Class::B32, 0);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let r = ld32(b, comp, off);
            let settled = ne32(b, r, 0);
            when(b, settled, |b| {
                let f = self.flags_of(b, p.flags, r);
                let dropped = flag(b, f, F_DISCARD);
                let keep = b.selp(It::U32, 0u64, 1u64, dropped);
                let pruned = b.imm(Class::B32, 0);
                for (j, fair) in self.live.fair.iter().enumerate() {
                    let kept = ne32(b, keep, 0);
                    when(b, kept, |b| {
                        let cut = flag(b, f, self.fb(j, 3));
                        when(b, cut, |b| {
                            mov(b, pruned, 1u64);
                            let en = bit(b, &sb, fair.enabled);
                            when(b, en, |b| mov(b, keep, 0u64));
                        });
                    });
                }
                st32(b, comp, off, 0u64);
                let k1 = ne32(b, keep, 0);
                let p1 = ne32(b, pruned, 0);
                let rejoin = and(b, k1, p1);
                when(b, rejoin, |b| {
                    st32(b, lab, off, r);
                    mov(b, active, 1u64);
                });
            });
        }
        let any = ne32(b, active, 0);
        when(b, any, |b| st32(b, p.pctl, 4 * P_ACTIVE as u64, 1u64));
    }

    /// The lasso's component root + 1
    fn root1(b: &mut Body, p: &Pp) -> Reg {
        let r = ld32(b, p.pctl, 4 * P_ROOT as u64);
        b.op2(Op2::Add, It::U32, r, 1)
    }

    fn start(&self, b: &mut Body, p: &Pp, row: &Row) {
        let r = Self::root1(b, p);
        let comp = Self::at(b, p.comp, row);
        for q in 0..self.k {
            let c = ld32(b, comp, 4 * u64::from(q));
            let inside = eq32(b, c, r);
            when(b, inside, |b| {
                let v = Self::cell(b, row, q);
                atom(b, Atom::Min, Class::B32, p.pctl, 4 * P_START as u64, v);
            });
        }
    }

    /// Whether cell `v` = (s, q), with `sb` the atom bits of s, meets the seek's need
    fn meets(&self, b: &mut Body, p: &Pp, v: Reg, sb: &[Reg], q: u32) -> Reg {
        let need = b.cvt(It::U32, It::U64, p.need);
        let x = b.cvt(It::U32, It::U64, p.need_x);
        let as_cell = eq32(b, need, NEED_CELL);
        let is_v = eq32(b, x, v);
        let mut met = and(b, as_cell, is_v);
        if !self.acc[q as usize].is_empty() {
            let as_accept = eq32(b, need, NEED_ACCEPT);
            for &i in &self.acc[q as usize] {
                let is_i = eq32(b, x, u64::from(i));
                let y = and(b, as_accept, is_i);
                met = or(b, met, y);
            }
        }
        if !self.live.fair.is_empty() {
            let as_disabled = eq32(b, need, NEED_DISABLED);
            for (j, fair) in self.live.fair.iter().enumerate() {
                let is_j = eq32(b, x, j as u64);
                let en = bit(b, sb, fair.enabled);
                let off = b.pnot(en);
                let y = and(b, as_disabled, is_j);
                let y = and(b, y, off);
                met = or(b, met, y);
            }
        }
        met
    }

    /// Reports `v`, reached from `u`, as the seek's hit unless another thread already did
    fn hit(b: &mut Body, p: &Pp, v: Reg, u: impl Into<Src> + Copy) {
        let h = ld32(b, p.pctl, 4 * P_HIT as u64);
        let free = eq32(b, h, 0);
        when(b, free, |b| {
            let old = cas32(b, p.pctl, 4 * P_HIT as u64, 0u64, 1u64);
            let won = eq32(b, old, 0);
            when(b, won, |b| {
                st32(b, p.pctl, 4 * P_HIT_V as u64, v);
                st32(b, p.pctl, 4 * P_HIT_U as u64, u);
            });
        });
    }

    fn seek_init(&self, b: &mut Body, p: &Pp, row: &Row) {
        let r = Self::root1(b, p);
        let cur = ld32(b, p.pctl, 4 * P_CUR as u64);
        let sb = words_at(b, p.sbits, row.s, self.sw);
        let (comp, mark) = (Self::at(b, p.comp, row), Self::at(b, p.mark, row));
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let c = ld32(b, comp, off);
            let inside = eq32(b, c, r);
            when(b, inside, |b| {
                let v = Self::cell(b, row, q);
                let here = eq32(b, v, cur);
                let m = b.selp(It::U32, 1u64, 0u64, here);
                st32(b, mark, off, m);
                when(b, here, |b| {
                    let met = self.meets(b, p, v, &sb, q);
                    when(b, met, |b| Self::hit(b, p, v, u64::from(HERE)));
                });
            });
        }
    }

    /// A seek parent goes in `col`, free once the components are settled
    fn seek_step(&self, b: &mut Body, p: &Pp, e: &Edge) {
        let r = Self::root1(b, p);
        let depth = b.cvt(It::U32, It::U64, p.round);
        let deeper = b.op2(Op2::Add, It::U32, depth, 1);
        let need = b.cvt(It::U32, It::U64, p.need);
        let x = b.cvt(It::U32, It::U64, p.need_x);
        let mut edge_ok = eq32(b, need, NEED_ANY_EDGE);
        if !self.live.fair.is_empty() {
            let as_taken = eq32(b, need, NEED_TAKEN);
            for (j, fair) in self.live.fair.iter().enumerate() {
                let is_j = eq32(b, x, j as u64);
                let taken = bit(b, &e.eb, fair.step);
                let y = and(b, as_taken, is_j);
                let y = and(b, y, taken);
                edge_ok = or(b, edge_ok, y);
            }
        }
        let (cs, ct) = (Self::at(b, p.comp, &e.s), Self::at(b, p.comp, &e.t));
        let (ms, mt) = (Self::at(b, p.mark, &e.s), Self::at(b, p.mark, &e.t));
        let ct_col = Self::at(b, p.col, &e.t);
        let changed = b.imm(Class::B32, 0);
        for q in 0..self.k {
            let off = 4 * u64::from(q);
            let c = ld32(b, cs, off);
            let m = ld32(b, ms, off);
            let inside = eq32(b, c, r);
            let at_depth = eq32(b, m, depth);
            let go = and(b, inside, at_depth);
            when(b, go, |b| {
                let u = Self::cell(b, &e.s, q);
                self.each_succ(b, e, q, &mut |b, q2| {
                    let o2 = 4 * u64::from(q2);
                    let cv = ld32(b, ct, o2);
                    let inside = eq32(b, cv, r);
                    when(b, inside, |b| {
                        let v = Self::cell(b, &e.t, q2);
                        when(b, edge_ok, |b| Self::hit(b, p, v, u));
                        let old = cas32(b, mt, o2, 0u64, deeper);
                        let won = eq32(b, old, 0);
                        when(b, won, |b| {
                            st32(b, ct_col, o2, u);
                            mov(b, changed, 1u64);
                            let met = self.meets(b, p, v, &e.tb, q2);
                            when(b, met, |b| Self::hit(b, p, v, u));
                        });
                    });
                });
            });
        }
        Self::report_changed(b, p, changed);
    }
}
