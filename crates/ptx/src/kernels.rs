//! The whole PTX module of a model: its functions and the BFS kernels around them
//!
//! These are the kernels of the CUDA backend's cu/bfs.cuh, with the same names, parameters,
//! counters, error bits and table layouts, so warpspec-cuda's search drives either the same
//! way: `ws_seed`, `ws_expand`, `ws_step` and `ws_rehash` of the batched search,
//! `ws_fingerprints`, `ws_filter` and `ws_vinsert` over the compact visited set, and the
//! counterexample kernels `ws_tr_eval`, `ws_tr_count` and `ws_tr_emit` ([`crate::trace`]).
//! As in bfs.cuh, `ws_seed` and `ws_expand` inline the emit path directly at their single
//! emit site: it inserts the state's fingerprint, checks the invariants of a new state and
//! appends it to the next frontier, updating [`BfsSink`]'s counters in place so ptxas
//! allocates registers across the emit path jointly with the caller. The model's
//! `fingerprint` and `invariants_hold` are device functions taking the state's words as
//! registers; `successors` is inlined into `ws_expand`, its sink calls into [`BfsSink`]'s
//! counters
//!
//! A model lowered with the checks on the states CONSTRAINT or ACTION_CONSTRAINT prunes
//! reports each failed one to the sink, which never inserts or appends a pruned state: a
//! sequence its slot cut short sets the encoding error, a failed invariant sets the invariant
//! error and competes for the lowest code as a new state's does, and a PROPERTY conjunct is
//! left to the liveness pass
//!
//! stats words: [generated, generated in model, added, error bits, u32::MAX - lowest failed
//! invariant code], all only ever touched atomically
//!
//! The level kernels loop over their states grid-stride, so a launch of any grid covers the
//! level, and take the level's size from the control words ([`abi`]) when the host passes
//! them, which lets it queue many levels with no round trip between them; the deadlock check
//! is a runtime flag, so `--no-deadlock` reuses the cached kernels

use warpspec_lir::ir::{Int, Module, Pass, Ty};

use crate::Target;
use crate::isa::{
    Atom, Body, Class, Cmp, Function, Inst, It, Kind, Module as Ptx, Mt, Op1, Op2, PLogic, Reg,
    Space, Src, Sreg,
};
use crate::lower::{DataSet, ModuleCx, PrunedCodes, R, Sink, Val, fold_first_failure, translate};
use crate::trace::Slots;
use crate::wide;

pub(crate) const ERR_INVARIANT: u64 = warpspec_abi::ERR_INVARIANT;
pub(crate) const ERR_FRONTIER_FULL: u64 = warpspec_abi::ERR_FRONTIER_FULL;
/// The error bit an encoding overflow sets, from `warpspec-abi`
pub(crate) const ERR_ENCODING: u64 = warpspec_abi::ERR_ENCODING;
pub(crate) const ERR_TABLE_FULL: u64 = warpspec_abi::ERR_TABLE_FULL;
pub(crate) const ERR_DEADLOCK: u64 = warpspec_abi::ERR_DEADLOCK;
pub(crate) const ERR_SET_FULL: u64 = warpspec_abi::ERR_SET_FULL;

/// A probe sequence this long means the table is effectively full
pub(crate) const MAX_PROBE: u64 = 1 << 16;

/// The words and flags the batched search's kernels share with the host, as cu/bfs.cuh
/// defines them too
pub mod abi {
    /// The control words a level kernel reads its size from and `ws_step` writes between
    /// levels: the states in the level, whether the search stopped ([`STOP_DONE`]) or paused
    /// for the host to grow a buffer ([`STOP_PAUSE`]), the depth and widest level so far, and
    /// the generated counters (stats words 0 and 1) as they stood before the level
    pub const CTL_N: usize = 0;
    pub const CTL_STOPPED: usize = 1;
    pub const CTL_DEPTH: usize = 2;
    pub const CTL_WIDEST: usize = 3;
    pub const CTL_SNAP: usize = 4;
    pub const CTL_WORDS: usize = 6;
    pub const STOP_DONE: u64 = 1;
    pub const STOP_PAUSE: u64 = 2;
    /// The level kernels' flags: report a state with no successor as a deadlock
    pub const FLAG_DEADLOCK: u64 = 1;
    /// Leave a new state's invariants to `ws_check`, which the compact and spill searches
    /// run once the visited set has dropped the states it holds: under a SYMMETRY a state
    /// whose orbit was visited may break an invariant the visited member holds, and TLC never
    /// checks it
    pub const FLAG_DEFER_INV: u64 = 2;
    /// Visited pointer in `ws_expand_sym` is a compact set (`nb` buckets) rather than an FpTable
    pub const FLAG_CSET: u64 = 4;
    /// The plain search's table is a dense bitmap of `cap` words indexed by a one-word state
    /// itself: the host sets it only for a model whose fingerprint is a bijection of that word,
    /// so a bit stands for exactly the state a fingerprint would. A model of more words ignores
    /// it
    pub const FLAG_DENSE: u64 = 8;
}

pub(crate) const FINGERPRINT_FN: &str = "ws_fingerprint";
pub(crate) const INVARIANTS_FN: &str = "ws_invariants";
const CSET_HAS_FN: &str = "ws_cset_has";
const CSET_ADD_FN: &str = "ws_cset_add";

// the compact visited set, store/src/cset.rs
const CSET_WORDS: u64 = 8;
const CSET_MAX_D: u64 = 7;
const CSET_COUNT_SHIFT: u64 = 56;
const CSET_WIDE_BITS: u64 = 40;
const CSET_WIDE_NB: u64 = 1 << 28;
const CSET_ENTRY_BITS: u64 = 7 * 64 + CSET_COUNT_SHIFT;
/// Most entries that start in one word: every layout's entries are at least WIDE_BITS wide
const CSET_PER_WORD: u64 = 2;

/// The PTX module of `m`. SYMMETRY and VIEW step checks require Init's
/// order and the ordered frontier, including when a view has several states.
pub(crate) fn module(m: &Module, target: Target) -> R<Ptx> {
    // Optimize once, including the step atoms only when the frontier checks them.
    let mut actions = None;
    let m = if m.meta.view
        && !m.meta.symmetry
        && !m.meta.pruned_checks
        && let warpspec_lir::ir::Liveness::Lowered(l) = &m.live
        && let live = l.meta()?
        && live.actions_only()
    {
        let mut whole = m.clone();
        whole.funcs.extend(l.funcs.iter().cloned());
        whole.live = warpspec_lir::ir::Liveness::Off;
        crate::live::live_entry_points(&whole, &live)?;
        actions = Some(live);
        warpspec_lir::opt::optimize(&whole)
    } else {
        warpspec_lir::opt::optimize(m)
    };
    let m = &m;
    let ordered_seed = m.meta.symmetry || actions.is_some();
    entry_points(m)?;
    let cx = ModuleCx::new(m)?;
    let w = m.meta.words;
    if w == 0 {
        return Err("a model of no words".into());
    }
    let slots = Slots::of(m, &cx)?;
    let mut data = DataSet::default();
    let k = Kernels {
        cx: &cx,
        w,
        pruned: PrunedCodes::of(&m.meta),
    };
    let mut funcs = Vec::new();
    if let Some(live) = &actions {
        funcs.push(crate::live::actions_fn(&cx, &mut data, live)?);
    }
    funcs.extend([
        k.state_fn(&mut data, FINGERPRINT_FN, "fingerprint", Class::B64)?,
        k.state_fn(&mut data, INVARIANTS_FN, "invariants_hold", Class::B32)?,
        k.cset_has_fn(),
        k.cset_add_fn(),
        if ordered_seed {
            k.ordered_seed()
        } else {
            k.seed()
        },
        k.expand(&mut data)?,
        k.tr_eval(),
        k.tr_count(&slots, &mut data)?,
        k.tr_emit(&slots, &mut data)?,
        k.step(),
        k.rehash(),
        k.check(),
        k.fingerprints(),
        k.filter(),
        k.vinsert(),
    ]);
    if ordered_seed {
        funcs.push(k.expand_sym(&mut data, actions.is_some())?);
        funcs.push(k.sym_commit());
    }
    // a function is declared before the first call to it: callees come first already, and
    // the 128-bit helpers, which call no model code, before them all
    let mut all = wide::helper_funcs(&data.helpers);
    all.extend(funcs);
    Ok(Ptx {
        version: target.ptx_version(),
        sm: target.sm(),
        data: data.data,
        funcs: all,
    })
}

/// Checks that the functions the kernels call have the signatures they assume
pub(crate) fn entry_points(m: &Module) -> R<()> {
    let state = Ty::Array(Box::new(Ty::Int(Int::U64)), m.meta.words);
    for (name, sink, ret) in [
        ("successors", true, Int::U32),
        ("invariants_hold", false, Int::U32),
        ("fingerprint", false, Int::U64),
    ] {
        let f = m
            .func(name)
            .ok_or_else(|| format!("the model has no {name}"))?;
        let ok = f.sink == sink
            && f.ret == Ty::Int(ret)
            && matches!(f.params.as_slice(), [p] if p.pass == Pass::Ref
                && f.locals[p.local.0 as usize].ty == state);
        if !ok {
            return Err(format!("{name}: not the signature the kernels call"));
        }
    }
    Ok(())
}

pub(crate) struct Kernels<'a, 'm> {
    pub cx: &'a ModuleCx<'m>,
    /// Words per state
    pub w: u64,
    pub pruned: PrunedCodes,
}

/// A kernel's u64 parameters, loaded, pointers converted to global addresses
pub(crate) fn params(b: &mut Body, names: &[&str], ptrs: &[bool]) -> Vec<Reg> {
    names
        .iter()
        .zip(ptrs)
        .map(|(n, &ptr)| {
            let d = b.reg(Class::B64);
            b.push(Inst::LdParam {
                d,
                name: n.to_string(),
            });
            if ptr {
                let g = b.reg(Class::B64);
                b.push(Inst::CvtaGlobal { d: g, a: d });
                g
            } else {
                d
            }
        })
        .collect()
}

pub(crate) fn entry(name: &str, params: &[&str], body: Body) -> Function {
    Function {
        name: name.to_string(),
        kind: Kind::Entry {
            params: params.iter().map(|p| p.to_string()).collect(),
        },
        body,
    }
}

/// `blockIdx.x * blockDim.x + threadIdx.x`, as a u64
pub(crate) fn tid(b: &mut Body) -> Reg {
    let (c, n, t) = (b.reg(Class::B32), b.reg(Class::B32), b.reg(Class::B32));
    b.push(Inst::Sreg {
        d: c,
        s: Sreg::CtaidX,
    });
    b.push(Inst::Sreg {
        d: n,
        s: Sreg::NtidX,
    });
    b.push(Inst::Sreg {
        d: t,
        s: Sreg::TidX,
    });
    let base = b.reg(Class::B64);
    b.push(Inst::MulWide {
        d: base,
        a: c,
        b: n,
    });
    let t64 = b.cvt(It::U64, It::U32, t);
    b.op2(Op2::Add, It::U64, base, t64)
}

/// `gridDim.x * blockDim.x`, the stride of a grid-stride loop, as a u64
fn nthreads(b: &mut Body) -> Reg {
    let (g, n) = (b.reg(Class::B32), b.reg(Class::B32));
    b.push(Inst::Sreg {
        d: g,
        s: Sreg::NctaidX,
    });
    b.push(Inst::Sreg {
        d: n,
        s: Sreg::NtidX,
    });
    let d = b.reg(Class::B64);
    b.push(Inst::MulWide { d, a: g, b: n });
    d
}

/// A grid-stride loop over `0..n`: the index register, and the labels of its test and its
/// end. The body ends with [`next_index`]
fn stride_loop(b: &mut Body, n: Reg) -> (Reg, u32, u32) {
    let t = tid(b);
    let i = b.copy(t);
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp(Cmp::Ge, It::U64, i, n);
    b.branch(out, true, end);
    (i, top, end)
}

/// Goes to `skip` when no lane of this thread's warp has an index below `n`, so that a warp
/// of a narrow or stopped level leaves before the warp reduction and the stats atomics
/// rather than add zeros to them; every lane of a warp shares the base, so all of them leave
fn skip_idle_warp(b: &mut Body, n: Reg, skip: u32) {
    let t = tid(b);
    let x = b.reg(Class::B32);
    b.push(Inst::Sreg {
        d: x,
        s: Sreg::TidX,
    });
    let lane = b.op2(Op2::And, It::U32, x, 31);
    let lane = b.cvt(It::U64, It::U32, lane);
    let base = b.op2(Op2::Sub, It::U64, t, lane);
    let idle = b.setp(Cmp::Ge, It::U64, base, n);
    b.branch(idle, true, skip);
}

/// Steps `i` of a [`stride_loop`] by the grid's threads and goes back to its test
fn next_index(b: &mut Body, i: Reg, top: u32) {
    let stride = nthreads(b);
    update(b, Op2::Add, It::U64, i, stride);
    b.goto(top);
}

/// Probes the table at `table` of `cap` slots for `fp` as bfs.cuh's ws_insert, going to
/// `present` when it holds `fp`, `added` when this call put it there and `full` when the
/// probe window is, or, given the launch's error bits `err_word`, once another thread found
/// the table full
#[allow(clippy::too_many_arguments)]
fn insert(
    b: &mut Body,
    table: Reg,
    cap: Reg,
    fp: Reg,
    err_word: Option<Reg>,
    present: u32,
    added: u32,
    full: u32,
) {
    let i = slot_of(b, fp, cap);
    let i = b.copy(i);
    // past every slot of a small table the window holds nothing more
    let window = b.op2(Op2::Min, It::U64, cap, MAX_PROBE);
    let probes = b.imm(Class::B64, 0);
    let (top, next_slot) = (b.label(), b.label());
    b.place(top);
    let out = b.setp(Cmp::Ge, It::U64, probes, window);
    b.branch(out, true, full);
    if let Some(e) = err_word {
        poll_full(b, probes, e, full);
    }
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
    update(b, Op2::Add, It::U64, probes, 1);
    b.goto(top);
}

/// Sets the bit of the one-word state `key` in the dense bitmap `bits` of `words` words, as
/// bfs.cuh's ws_dense_insert: goes to `present` when it was set already, `added` when this call
/// set it and `full` when the key lies past the bitmap. Every key, 0 included, is a state
fn dense_insert(
    b: &mut Body,
    bits: Reg,
    words: Reg,
    key: Reg,
    present: u32,
    added: u32,
    full: u32,
) {
    let w = b.op2(Op2::Shr, It::U64, key, 6);
    let past = b.setp(Cmp::Ge, It::U64, w, words);
    b.branch(past, true, full);
    let at = entry_addr(b, bits, w, 1);
    let bit = b.op2(Op2::And, It::U64, key, 63);
    let bit = b.cvt(It::U32, It::U64, bit);
    let one = b.imm(Class::B64, 1);
    let mask = b.op2(Op2::Shl, It::U64, one, bit);
    let old = b.reg(Class::B64);
    b.push(Inst::Atom {
        op: Atom::Or,
        d: old,
        a: at,
        off: 0,
        b: Src::Reg(mask),
        c: None,
    });
    let had = b.op2(Op2::And, It::U64, old, mask);
    let seen = b.setp(Cmp::Ne, It::U64, had, 0);
    b.branch(seen, true, present);
    b.goto(added);
}

/// Read-only probe of `table` (`cap` slots) for `fp`, branching to `present` if found or
/// `absent` if an empty slot is reached or the probe window expires. Must only run while no
/// thread writes to `table`.
fn contains(b: &mut Body, table: Reg, cap: Reg, fp: Reg, present: u32, absent: u32) {
    let i = slot_of(b, fp, cap);
    let window = b.op2(Op2::Min, It::U64, cap, MAX_PROBE);
    let probes = b.imm(Class::B64, 0);
    let top = b.label();
    b.place(top);
    let out = b.setp(Cmp::Ge, It::U64, probes, window);
    b.branch(out, true, absent);
    let at = entry_addr(b, table, i, 1);
    let cur = b.ld(Space::GlobalNc, Mt::U64, at, 0);
    let same = b.setp(Cmp::Eq, It::U64, cur, fp);
    b.branch(same, true, present);
    let empty = b.setp(Cmp::Eq, It::U64, cur, 0);
    b.branch(empty, true, absent);
    update(b, Op2::Add, It::U64, i, 1);
    let wrap = b.setp(Cmp::Eq, It::U64, i, cap);
    b.push(Inst::Selp {
        t: It::U64,
        d: i,
        a: Src::Imm(0),
        b: Src::Reg(i),
        p: wrap,
    });
    update(b, Op2::Add, It::U64, probes, 1);
    b.goto(top);
}

/// Goes to `full` once the error bits at `err_word` say the table is full, reading them every
/// 256 probes: near full every probe walks most of the window, so a thread stops with the
/// rest, and short probes never reach the load
pub(crate) fn poll_full(b: &mut Body, probes: Reg, err_word: Reg, full: u32) {
    let probe = b.label();
    let t = if probes.class == Class::B32 {
        It::U32
    } else {
        It::U64
    };
    let k = b.op2(Op2::And, t, probes, 255);
    let due = b.setp(Cmp::Eq, t, k, 255);
    b.branch(due, false, probe);
    let e = b.reg(Class::B64);
    b.push(Inst::LdRelaxed {
        d: e,
        a: err_word,
        off: 0,
    });
    let f = b.op2(Op2::And, It::U64, e, ERR_TABLE_FULL);
    let stopped = b.setp(Cmp::Ne, It::U64, f, 0);
    b.branch(stopped, true, full);
    b.place(probe);
}

/// Publishes a full table in the error bits at `err_word` at once, rather than at the
/// flush, so every other warp stops probing
pub(crate) fn publish_full(b: &mut Body, err_word: Reg) {
    let d = b.reg(Class::B64);
    b.push(Inst::Atom {
        op: Atom::Or,
        d,
        a: err_word,
        off: 0,
        b: Src::Imm(ERR_TABLE_FULL),
        c: None,
    });
}

/// The address of entry `i` of `words`-word entries at `base`
pub(crate) fn entry_addr(b: &mut Body, base: Reg, i: Reg, words: u64) -> Reg {
    let off = b.op2(Op2::Mul, It::U64, i, words * 8);
    b.op2(Op2::Add, It::U64, base, off)
}

/// The `w` words at `a`, from memory nothing writes while the kernel runs
pub(crate) fn load_state(b: &mut Body, a: Reg, w: u64) -> Vec<Reg> {
    (0..w)
        .map(|j| b.ld(Space::GlobalNc, Mt::U64, a, 8 * j as i64))
        .collect()
}

pub(crate) fn store_state(b: &mut Body, a: Reg, s: &[Reg]) {
    for (j, &v) in s.iter().enumerate() {
        b.push(Inst::St {
            sp: Space::Global,
            mt: Mt::U64,
            a,
            off: 8 * j as i64,
            v: Src::Reg(v),
        });
    }
}

/// `d = d op v`
pub(crate) fn update(b: &mut Body, op: Op2, t: It, d: Reg, v: impl Into<Src>) {
    b.push(Inst::Op2 {
        op,
        t,
        d,
        a: Src::Reg(d),
        b: v.into(),
    });
}

pub(crate) fn mov(b: &mut Body, d: Reg, v: impl Into<Src>) {
    b.push(Inst::Mov { d, a: v.into() });
}

/// The u64 `a` of the lane whose id is this one's xor `lane`
pub(crate) fn shfl64(b: &mut Body, a: Reg, lane: u32) -> Reg {
    let (lo, hi) = (b.reg(Class::B32), b.reg(Class::B32));
    b.push(Inst::Split { lo, hi, a });
    let (l2, h2) = (b.reg(Class::B32), b.reg(Class::B32));
    b.push(Inst::Shfl { d: l2, a: lo, lane });
    b.push(Inst::Shfl { d: h2, a: hi, lane });
    let d = b.reg(Class::B64);
    b.push(Inst::Join { d, lo: l2, hi: h2 });
    d
}

/// Warp-reduces the four counters and adds them into stats[0..4] from lane 0; every lane of
/// the warp must reach this, so callers guard work with branches around it, never a return
pub(crate) fn flush(b: &mut Body, stats: Reg, counts: [Reg; 4]) {
    let [a, g, c, e] = counts;
    for o in [16, 8, 4, 2, 1] {
        for (r, op) in [(a, Op2::Add), (g, Op2::Add), (c, Op2::Add), (e, Op2::Or)] {
            let x = shfl64(b, r, o);
            update(b, op, It::U64, r, x);
        }
    }
    let t = b.reg(Class::B32);
    b.push(Inst::Sreg {
        d: t,
        s: Sreg::TidX,
    });
    let lane = b.op2(Op2::And, It::U32, t, 31);
    let not0 = b.setp(Cmp::Ne, It::U32, lane, 0);
    let done = b.label();
    b.branch(not0, true, done);
    for (k, (r, op)) in [
        (a, Atom::Add),
        (g, Atom::Add),
        (c, Atom::Add),
        (e, Atom::Or),
    ]
    .into_iter()
    .enumerate()
    {
        let d = b.reg(Class::B64);
        b.push(Inst::Atom {
            op,
            d,
            a: stats,
            off: 8 * k as i64,
            b: Src::Reg(r),
            c: None,
        });
    }
    b.place(done);
}

/// Adds a thread's lowest failed-invariant code to stats[4] as `u32::MAX - inv`, so the most
/// of them is the lowest code and zero means none
pub(crate) fn flush_inv(b: &mut Body, stats: Reg, inv: Reg) {
    let none = b.setp(Cmp::Eq, It::U32, inv, 0);
    let done = b.label();
    b.branch(none, true, done);
    let key = b.op2(Op2::Sub, It::U32, 0xffff_ffffu64, inv);
    let key = b.cvt(It::U64, It::U32, key);
    let d = b.reg(Class::B64);
    b.push(Inst::Atom {
        op: Atom::Max,
        d,
        a: stats,
        off: 32,
        b: Src::Reg(key),
        c: None,
    });
    b.place(done);
}

/// The sink of a seed or expand kernel, bfs.cuh's DevSink: what the emit function takes
/// before the state (table, slots, next frontier, its length and capacity, the launch's error
/// bits and flags), and the counters the kernel flushes
pub(crate) struct BfsSink {
    pub ctx: Vec<Reg>,
    pub gen_all: Reg,
    pub gen_in: Reg,
    pub added: Reg,
    pub err: Reg,
    /// The lowest nonzero invariant code seen, 32 bits
    pub inv: Reg,
    pub pruned: PrunedCodes,
}

impl BfsSink {
    /// The sink over the emit function's `ctx`, its counters zero
    fn new(b: &mut Body, ctx: Vec<Reg>, pruned: PrunedCodes) -> Self {
        let zero64 = |b: &mut Body| b.imm(Class::B64, 0);
        BfsSink {
            ctx,
            gen_all: zero64(b),
            gen_in: zero64(b),
            added: zero64(b),
            err: zero64(b),
            inv: b.imm(Class::B32, 0),
            pruned,
        }
    }

    /// Inlines bfs.cuh's `DevSink::emit`: counts the state, skips probing when the table is
    /// already known full, inserts its fingerprint, checks invariants unless deferred, and
    /// appends a new state to the next frontier. Inlining at the single emit site of `ws_seed`
    /// and `ws_expand` avoids a `.func` call boundary and lets ptxas allocate registers across
    /// the emit path jointly with the caller
    fn emit_inline(&self, b: &mut Body, state: Vec<Reg>) {
        let [table, cap, next, next_len, next_cap, err_word, flags] = self.ctx[..] else {
            unreachable!("BfsSink::emit_inline expects the 7 level-sink context registers");
        };
        let w = state.len() as u64;
        update(b, Op2::Add, It::U64, self.gen_in, 1);
        let full_bit = b.op2(Op2::And, It::U64, self.err, ERR_TABLE_FULL);
        let stopped = b.setp(Cmp::Ne, It::U64, full_bit, 0);
        let done = b.label();
        b.branch(stopped, true, done);

        let (full, added) = (b.label(), b.label());
        if let [key] = state[..] {
            // a one-word state under FLAG_DENSE sets its own bit, as bfs.cuh's ws_dense_insert
            let hashed = b.label();
            let d = b.op2(Op2::And, It::U64, flags, abi::FLAG_DENSE);
            let dense = b.setp(Cmp::Ne, It::U64, d, 0);
            b.branch(dense, false, hashed);
            dense_insert(b, table, cap, key, done, added, full);
            b.place(hashed);
        }
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), state.clone())
            .expect("a return register");

        // insert, as bfs.cuh's ws_insert; a duplicate jumps straight to `done`
        insert(b, table, cap, fp, Some(err_word), done, added, full);
        b.place(full);
        publish_full(b, err_word);
        update(b, Op2::Or, It::U64, self.err, ERR_TABLE_FULL);
        b.goto(done);

        // a new state: count it, check its invariants unless deferred, then append to `next`
        b.place(added);
        update(b, Op2::Add, It::U64, self.added, 1);
        let checked = b.label();
        let d = b.op2(Op2::And, It::U64, flags, abi::FLAG_DEFER_INV);
        let defer = b.setp(Cmp::Ne, It::U64, d, 0);
        b.branch(defer, true, checked);
        let c = b
            .call(INVARIANTS_FN, Some(Class::B32), state.clone())
            .expect("a return register");
        let failed = b.setp(Cmp::Ne, It::U32, c, 0);
        let e = b.selp(It::U64, ERR_INVARIANT, 0, failed);
        update(b, Op2::Or, It::U64, self.err, e);
        fold_first_failure(b, self.inv, c);
        b.place(checked);

        let k = b.reg(Class::B64);
        b.push(Inst::Atom {
            op: Atom::Add,
            d: k,
            a: next_len,
            off: 0,
            b: Src::Imm(1),
            c: None,
        });
        let over = b.label();
        let fits = b.setp(Cmp::Lt, It::U64, k, next_cap);
        b.branch(fits, false, over);
        let at = entry_addr(b, next, k, w);
        store_state(b, at, &state);
        b.goto(done);
        b.place(over);
        update(b, Op2::Or, It::U64, self.err, ERR_FRONTIER_FULL);
        b.place(done);
    }

    /// Emits `state` through the emit function `func`, which takes the sink's context before
    /// the state, unless the table is full: that stops the level, which runs again or ends
    /// the search, and near full each probe walks the whole window
    pub(crate) fn emit_through(&self, b: &mut Body, func: &str, state: Vec<Reg>) {
        update(b, Op2::Add, It::U64, self.gen_in, 1);
        let full = b.op2(Op2::And, It::U64, self.err, ERR_TABLE_FULL);
        let stopped = b.setp(Cmp::Ne, It::U64, full, 0);
        let done = b.label();
        b.branch(stopped, true, done);
        let mut args = self.ctx.clone();
        args.extend(state);
        let r = b
            .call(func, Some(Class::B64), args)
            .expect("a return register");
        self.emit_result(b, r);
        b.place(done);
    }

    /// Takes a full table another thread found from the error bits at `err_word`, so this
    /// thread's later successors skip their probes; they still run, so a deadlock is never
    /// masked
    fn adopt_full(&self, b: &mut Body, err_word: Reg) {
        let e = b.reg(Class::B64);
        b.push(Inst::LdRelaxed {
            d: e,
            a: err_word,
            off: 0,
        });
        let f = b.op2(Op2::And, It::U64, e, ERR_TABLE_FULL);
        update(b, Op2::Or, It::U64, self.err, f);
    }

    /// Adds what one emit did, as an emit function's result packs it, to the counters: bit 0 a
    /// new state, bits 8..16 error bits, the high word an invariant code;
    /// [`BfsSink::emit_through`] counts the generated state
    pub(crate) fn emit_result(&self, b: &mut Body, r: Reg) {
        let new = b.op2(Op2::And, It::U64, r, 1);
        update(b, Op2::Add, It::U64, self.added, new);
        let e = b.op2(Op2::Shr, It::U64, r, 8);
        let e = b.op2(Op2::And, It::U64, e, 0xff);
        update(b, Op2::Or, It::U64, self.err, e);
        let c = b.op2(Op2::Shr, It::U64, r, 32);
        let c = b.cvt(It::U32, It::U64, c);
        fold_first_failure(b, self.inv, c);
    }
}

impl Sink for BfsSink {
    fn generated(&self, b: &mut Body) {
        update(b, Op2::Add, It::U64, self.gen_all, 1);
    }

    fn overflow(&self, b: &mut Body) {
        update(b, Op2::Or, It::U64, self.err, ERR_ENCODING);
    }

    fn emit(&self, b: &mut Body, state: Vec<Reg>) {
        self.emit_inline(b, state);
    }

    /// A pruned successor is never inserted or appended: a sequence cut short is an
    /// encoding error, a failed invariant counts as a kept state's does, and a PROPERTY
    /// conjunct is the liveness pass's
    fn pruned(&self, b: &mut Body, code: Reg) {
        let (truncated, inv) = self.pruned.classify(b, code);
        let e = b.selp(It::U64, ERR_ENCODING, 0, truncated);
        update(b, Op2::Or, It::U64, self.err, e);
        let e = b.selp(It::U64, ERR_INVARIANT, 0, inv);
        update(b, Op2::Or, It::U64, self.err, e);
        let c = b.selp(It::U32, code, 0, inv);
        fold_first_failure(b, self.inv, c);
    }
}

/// Sink for deterministic SYMMETRY span expansion (`ws_expand_sym`): probes the read-only
/// visited set (FpTable or CSet) and writes non-visited candidates with `(parent << 32) | ord`.
struct SymSink {
    /// Concrete parent of every emitted state in an action-only VIEW expansion.
    action_source: Option<Vec<Reg>>,
    visited: Reg,
    cap_or_nb: Reg,
    use_cset: Reg,
    cand: Reg,
    cand_fp: Reg,
    cand_key: Reg,
    cand_len: Reg,
    cand_cap: Reg,
    parent: Reg,
    ord: Reg,
    gen_all: Reg,
    gen_in: Reg,
    err: Reg,
    inv: Reg,
    pruned: PrunedCodes,
}

impl Sink for SymSink {
    fn generated(&self, b: &mut Body) {
        update(b, Op2::Add, It::U64, self.gen_all, 1);
    }

    fn overflow(&self, b: &mut Body) {
        update(b, Op2::Or, It::U64, self.err, ERR_ENCODING);
    }

    fn emit(&self, b: &mut Body, state: Vec<Reg>) {
        if let Some(s) = &self.action_source {
            let args = s.iter().chain(&state).copied().collect();
            let err = b
                .call("ws_actions", Some(Class::B64), args)
                .expect("a return register");
            update(b, Op2::Or, It::U64, self.err, err);
        }
        let w = state.len() as u64;
        update(b, Op2::Add, It::U64, self.gen_in, 1);
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), state.clone())
            .expect("a return register");
        let done = b.label();
        let emit_cand = b.label();
        let no_probe = b.setp(Cmp::Eq, It::U64, self.cap_or_nb, 0);
        b.branch(no_probe, true, emit_cand);
        let probe_cset = b.label();
        b.branch(self.use_cset, true, probe_cset);
        contains(b, self.visited, self.cap_or_nb, fp, done, emit_cand);

        b.place(probe_cset);
        let hit = b
            .call(
                CSET_HAS_FN,
                Some(Class::B32),
                vec![self.visited, self.cap_or_nb, fp],
            )
            .expect("a return register");
        let seen = b.setp(Cmp::Ne, It::U32, hit, 0);
        b.branch(seen, true, done);

        b.place(emit_cand);
        let my_ord = b.copy(self.ord);
        let inc = b.op2(Op2::Add, It::U32, self.ord, 1);
        let sat = b.setp(Cmp::Lt, It::U32, self.ord, 0xffff_ffffu64);
        b.push(Inst::Selp {
            t: It::U32,
            d: self.ord,
            a: Src::Reg(inc),
            b: Src::Reg(self.ord),
            p: sat,
        });
        let k = b.reg(Class::B64);
        b.push(Inst::Atom {
            op: Atom::Add,
            d: k,
            a: self.cand_len,
            off: 0,
            b: Src::Imm(1),
            c: None,
        });
        let over = b.label();
        let fits = b.setp(Cmp::Lt, It::U64, k, self.cand_cap);
        b.branch(fits, false, over);
        let at = entry_addr(b, self.cand, k, w);
        store_state(b, at, &state);
        let fp_at = entry_addr(b, self.cand_fp, k, 1);
        b.push(Inst::St {
            sp: Space::Global,
            mt: Mt::U64,
            a: fp_at,
            off: 0,
            v: Src::Reg(fp),
        });
        let hi = b.op2(Op2::Shl, It::U64, self.parent, 32);
        let lo = b.cvt(It::U64, It::U32, my_ord);
        let key = b.op2(Op2::Or, It::U64, hi, lo);
        let key_at = entry_addr(b, self.cand_key, k, 1);
        b.push(Inst::St {
            sp: Space::Global,
            mt: Mt::U64,
            a: key_at,
            off: 0,
            v: Src::Reg(key),
        });
        b.goto(done);
        b.place(over);
        update(b, Op2::Or, It::U64, self.err, ERR_FRONTIER_FULL);
        b.place(done);
    }

    fn pruned(&self, b: &mut Body, code: Reg) {
        let (truncated, inv) = self.pruned.classify(b, code);
        let e = b.selp(It::U64, ERR_ENCODING, 0, truncated);
        update(b, Op2::Or, It::U64, self.err, e);
        let e = b.selp(It::U64, ERR_INVARIANT, 0, inv);
        update(b, Op2::Or, It::U64, self.err, e);
        let c = b.selp(It::U32, code, 0, inv);
        fold_first_failure(b, self.inv, c);
    }
}

/// `bits` low bits set, all 64 for 64 or more
fn mask(b: &mut Body, bits: Reg) -> Reg {
    let one = b.imm(Class::B64, 1);
    let sh = b.op2(Op2::Shl, It::U64, one, bits);
    let m = b.op2(Op2::Sub, It::U64, sh, 1);
    let all = b.setp(Cmp::Ge, It::U32, bits, 64);
    b.selp(It::U64, u64::MAX, m, all)
}

/// The compact set's geometry for `nb` buckets, as cset::Geo::new: (rbits, wbits, per)
fn geo(b: &mut Body, nb: Reg) -> (Reg, Reg, Reg) {
    let lz = b.op1(Op1::Clz, It::U64, nb);
    let k = b.op2(Op2::Sub, It::U32, 63, lz);
    let narrow = b.op2(Op2::Sub, It::U32, 64, k);
    let wide = b.setp(Cmp::Ge, It::U64, nb, CSET_WIDE_NB);
    let rbits = b.selp(It::U32, CSET_WIDE_BITS - 4, narrow, wide);
    let wbits = b.op2(Op2::Add, It::U32, rbits, 4);
    let per = b.op2(Op2::Div, It::U32, CSET_ENTRY_BITS, wbits);
    (rbits, wbits, per)
}

fn cset_mix(b: &mut Body, x: Reg) -> Reg {
    let s = b.op2(Op2::Shr, It::U64, x, 33);
    let x = b.op2(Op2::Xor, It::U64, x, s);
    let x = b.op2(Op2::Mul, It::U64, x, 0xff51_afd7_ed55_8ccd);
    let s = b.op2(Op2::Shr, It::U64, x, 33);
    let x = b.op2(Op2::Xor, It::U64, x, s);
    let x = b.op2(Op2::Mul, It::U64, x, 0xc4ce_b9fe_1a85_ec53);
    let s = b.op2(Op2::Shr, It::U64, x, 33);
    b.op2(Op2::Xor, It::U64, x, s)
}

/// `((fp >> 32) * n) >> 32`, the start slot of `fp` among `n`, n <= 2^32
pub(crate) fn slot_of(b: &mut Body, fp: Reg, n: impl Into<Src>) -> Reg {
    let hi = b.op2(Op2::Shr, It::U64, fp, 32);
    let p = b.op2(Op2::Mul, It::U64, hi, n);
    b.op2(Op2::Shr, It::U64, p, 32)
}

/// `h + d`, wrapped past `nb`
fn cset_step(b: &mut Body, nb: Reg, h: Reg, d: impl Into<Src>) -> Reg {
    let j = b.op2(Op2::Add, It::U64, h, d);
    let over = b.setp(Cmp::Ge, It::U64, j, nb);
    let less = b.op2(Op2::Sub, It::U64, j, nb);
    b.selp(It::U64, less, j, over)
}

/// The remainder, home bucket and alternative bucket of `fp`
fn cset_homes(b: &mut Body, nb: Reg, rbits: Reg, fp: Reg) -> (Reg, Reg, Reg) {
    let m = mask(b, rbits);
    let rem = b.op2(Op2::And, It::U64, fp, m);
    let h1 = slot_of(b, fp, nb);
    let mix = cset_mix(b, rem);
    let nb1 = b.op2(Op2::Sub, It::U64, nb, 1);
    let off = slot_of(b, mix, nb1);
    let off = b.op2(Op2::Add, It::U64, off, 1);
    let h2 = cset_step(b, nb, h1, off);
    (rem, h1, h2)
}

/// `(rem << 4) | (c << 3) | d`
fn cset_entry(b: &mut Body, rem: Reg, c: impl Into<Src>, d: impl Into<Src>) -> Reg {
    let r = b.op2(Op2::Shl, It::U64, rem, 4);
    let c = b.op2(Op2::Shl, It::U64, c, 3);
    let x = b.op2(Op2::Or, It::U64, r, c);
    b.op2(Op2::Or, It::U64, x, d)
}

/// A device function of `params` registers of `classes`, its body empty
pub(crate) fn func(
    name: &str,
    classes: &[Class],
    ret: Option<Class>,
) -> (Function, Vec<Reg>, Option<Reg>) {
    let rets: Vec<Class> = ret.into_iter().collect();
    let (f, params, mut rets) = func_n(name, classes, &rets);
    (f, params, rets.pop())
}

/// [`func`] returning registers of `rets`, which must be 64-bit when there are several
pub(crate) fn func_n(
    name: &str,
    classes: &[Class],
    rets: &[Class],
) -> (Function, Vec<Reg>, Vec<Reg>) {
    let mut body = Body::default();
    let params: Vec<Reg> = classes.iter().map(|&c| body.reg(c)).collect();
    let rets: Vec<Reg> = rets.iter().map(|&c| body.reg(c)).collect();
    let f = Function {
        name: name.to_string(),
        kind: Kind::Func {
            params: params.clone(),
            rets: rets.clone(),
        },
        body,
    };
    (f, params, rets)
}

/// Returns `v` from a function whose return register is `ret`
pub(crate) fn ret_with(b: &mut Body, ret: Reg, v: impl Into<Src>) {
    mov(b, ret, v);
    b.push(Inst::Ret);
}

impl Kernels<'_, '_> {
    /// A device function of the state's words computing the model's `model_fn` of it
    pub(crate) fn state_fn(
        &self,
        data: &mut DataSet,
        name: &str,
        model_fn: &str,
        ret: Class,
    ) -> R<Function> {
        let w = self.w as usize;
        let (mut f, params, r) = func(name, &vec![Class::B64; w], Some(ret));
        let ret = r.expect("a return register");
        let b = &mut f.body;
        let state = Val::Agg(params.iter().map(|&p| Val::S(p)).collect());
        let v = translate(self.cx, data, b, self.cx.func(model_fn)?, vec![state], None)?;
        if let Val::S(v) = v {
            ret_with(b, ret, v);
        } else {
            return Err(format!("{model_fn} returns no scalar"));
        }
        Ok(f)
    }

    /// The seed and expand kernels' parameters. `p_ctl` is the control words ([`abi`]),
    /// or 0 for a level of `p_n` states; `p_flags` holds [`abi::FLAG_DEADLOCK`] and
    /// [`abi::FLAG_DEFER_INV`]
    const LEVEL: [&'static str; 10] = [
        "p_cur",
        "p_n",
        "p_next",
        "p_next_len",
        "p_next_cap",
        "p_table",
        "p_cap",
        "p_stats",
        "p_ctl",
        "p_flags",
    ];
    // p_ctl may be 0, so it is converted only once it is known not to be
    const LEVEL_PTRS: [bool; 10] = [
        true, false, true, true, false, true, false, true, false, false,
    ];

    /// The sink and the level kernels' parameters: (cur, states in the level, sink, stats,
    /// flags, the error bits' word in stats). With control words the level's size is theirs,
    /// and 0 once the search stopped
    fn level_prologue(&self, b: &mut Body) -> (Reg, Reg, BfsSink, Reg, Reg, Reg) {
        let p = params(b, &Self::LEVEL, &Self::LEVEL_PTRS);
        let [
            cur,
            n,
            next,
            next_len,
            next_cap,
            table,
            cap,
            stats,
            ctl,
            flags,
        ] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]];
        let err_word = b.op2(Op2::Add, It::U64, stats, 24);
        let sink = BfsSink::new(
            b,
            vec![table, cap, next, next_len, next_cap, err_word, flags],
            self.pruned,
        );
        let count = b.copy(n);
        let given = b.label();
        let none = b.setp(Cmp::Eq, It::U64, ctl, 0);
        b.branch(none, true, given);
        let g = b.reg(Class::B64);
        b.push(Inst::CvtaGlobal { d: g, a: ctl });
        let stopped = b.ld(Space::Global, Mt::U64, g, 8 * abi::CTL_STOPPED as i64);
        let len = b.ld(Space::Global, Mt::U64, g, 8 * abi::CTL_N as i64);
        let halted = b.setp(Cmp::Ne, It::U64, stopped, 0);
        let v = b.selp(It::U64, 0, len, halted);
        mov(b, count, v);
        b.place(given);
        (cur, count, sink, stats, flags, err_word)
    }

    /// Flushes the sink's counters, then `skip`, where an idle warp leaves
    fn level_epilogue(b: &mut Body, sink: &BfsSink, stats: Reg, skip: u32) {
        flush(b, stats, [sink.gen_all, sink.gen_in, sink.added, sink.err]);
        flush_inv(b, stats, sink.inv);
        b.place(skip);
        b.push(Inst::Ret);
    }

    /// Emits the state at `a` into the sink
    fn emit_at(&self, b: &mut Body, sink: &BfsSink, a: Reg) {
        let s = load_state(b, a, self.w);
        sink.emit(b, s);
    }

    /// `ws_seed`: inserts the initial states in `cur`, grid-stride, and appends the new ones
    /// to `next`
    fn seed(&self) -> Function {
        let mut b = Body::default();
        let (cur, n, sink, stats, _, err_word) = self.level_prologue(&mut b);
        let skip = b.label();
        skip_idle_warp(&mut b, n, skip);
        let (i, top, done) = stride_loop(&mut b, n);
        sink.adopt_full(&mut b, err_word);
        let a = entry_addr(&mut b, cur, i, self.w);
        self.emit_at(&mut b, &sink, a);
        next_index(&mut b, i, top);
        b.place(done);
        Self::level_epilogue(&mut b, &sink, stats, skip);
        entry("ws_seed", &Self::LEVEL, b)
    }

    /// `ws_seed` under SYMMETRY: inserts the initial states on one thread, in Init's order, as
    /// TLC keeps the first state Init lists for an orbit
    fn ordered_seed(&self) -> Function {
        let mut b = Body::default();
        let (cur, n, sink, stats, _, _) = self.level_prologue(&mut b);
        // only thread 0 works, so only its warp, and only for a level that has states
        let skip = b.label();
        let busy = b.op2(Op2::Min, It::U64, n, 1);
        skip_idle_warp(&mut b, busy, skip);
        let t = tid(&mut b);
        let done = b.label();
        let other = b.setp(Cmp::Ne, It::U64, t, 0);
        b.branch(other, true, done);
        let i = b.imm(Class::B64, 0);
        let top = b.label();
        b.place(top);
        let end = b.setp(Cmp::Ge, It::U64, i, n);
        b.branch(end, true, done);
        let a = entry_addr(&mut b, cur, i, self.w);
        self.emit_at(&mut b, &sink, a);
        update(&mut b, Op2::Add, It::U64, i, 1);
        b.goto(top);
        b.place(done);
        Self::level_epilogue(&mut b, &sink, stats, skip);
        entry("ws_seed", &Self::LEVEL, b)
    }

    /// `ws_expand`: expands every state of `cur` (one BFS level) into `next`, grid-stride,
    /// the model's `successors` inlined; a state with none is a deadlock under
    /// [`abi::FLAG_DEADLOCK`]
    fn expand(&self, data: &mut DataSet) -> R<Function> {
        let mut b = Body::default();
        let (cur, n, sink, stats, flags, err_word) = self.level_prologue(&mut b);
        let dl = b.op2(Op2::And, It::U64, flags, abi::FLAG_DEADLOCK);
        let check = b.setp(Cmp::Ne, It::U64, dl, 0);
        let skip = b.label();
        skip_idle_warp(&mut b, n, skip);
        let (i, top, done) = stride_loop(&mut b, n);
        sink.adopt_full(&mut b, err_word);
        let a = entry_addr(&mut b, cur, i, self.w);
        let s = load_state(&mut b, a, self.w);
        let state = Val::Agg(s.iter().map(|&r| Val::S(r)).collect());
        let f = self.cx.func("successors")?;
        let count = translate(
            self.cx,
            data,
            &mut b,
            f,
            vec![state],
            Some(&sink as &dyn Sink),
        )?;
        let Val::S(count) = count else {
            return Err("successors returns no count".into());
        };
        let none = b.setp(Cmp::Eq, It::U32, count, 0);
        let dead = b.plogic(PLogic::And, none, check);
        let flag = b.selp(It::U64, ERR_DEADLOCK, 0, dead);
        update(&mut b, Op2::Or, It::U64, sink.err, flag);
        next_index(&mut b, i, top);
        b.place(done);
        Self::level_epilogue(&mut b, &sink, stats, skip);
        Ok(entry("ws_expand", &Self::LEVEL, b))
    }

    /// `ws_expand_sym`: expands `cur[base_in..base_in + n]` in parallel under SYMMETRY against
    /// the read-only visited set, tagging non-visited candidates with `(local_parent << 32) | ord`
    fn expand_sym(&self, data: &mut DataSet, actions: bool) -> R<Function> {
        const P: [&str; 12] = [
            "p_cur",
            "p_base_in",
            "p_n",
            "p_cand",
            "p_cand_fp",
            "p_cand_key",
            "p_cand_len",
            "p_cand_cap",
            "p_visited",
            "p_cap_or_nb",
            "p_stats",
            "p_flags",
        ];
        const PTRS: [bool; 12] = [
            true, false, false, true, true, true, true, false, false, false, true, false,
        ];
        let mut b = Body::default();
        let p = params(&mut b, &P, &PTRS);
        let [
            cur,
            base_in,
            n,
            cand,
            cand_fp,
            cand_key,
            cand_len,
            cand_cap,
            visited_raw,
            cap_or_nb,
            stats,
            flags,
        ] = [
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
        ];
        let skip = b.label();
        skip_idle_warp(&mut b, n, skip);
        let visited = b.imm(Class::B64, 0);
        let got_vis = b.label();
        let no_vis = b.setp(Cmp::Eq, It::U64, cap_or_nb, 0);
        b.branch(no_vis, true, got_vis);
        let vg = b.reg(Class::B64);
        b.push(Inst::CvtaGlobal {
            d: vg,
            a: visited_raw,
        });
        mov(&mut b, visited, vg);
        b.place(got_vis);

        let dl = b.op2(Op2::And, It::U64, flags, abi::FLAG_DEADLOCK);
        let check = b.setp(Cmp::Ne, It::U64, dl, 0);
        let cs = b.op2(Op2::And, It::U64, flags, abi::FLAG_CSET);
        let use_cset = b.setp(Cmp::Ne, It::U64, cs, 0);
        let mut sink = SymSink {
            action_source: None,
            visited,
            cap_or_nb,
            use_cset,
            cand,
            cand_fp,
            cand_key,
            cand_len,
            cand_cap,
            parent: b.imm(Class::B64, 0),
            ord: b.imm(Class::B32, 0),
            gen_all: b.imm(Class::B64, 0),
            gen_in: b.imm(Class::B64, 0),
            err: b.imm(Class::B64, 0),
            inv: b.imm(Class::B32, 0),
            pruned: self.pruned,
        };
        let (i, top, done) = stride_loop(&mut b, n);
        mov(&mut b, sink.parent, i);
        mov(&mut b, sink.ord, 0u64);
        let src_idx = b.op2(Op2::Add, It::U64, base_in, i);
        let a = entry_addr(&mut b, cur, src_idx, self.w);
        let s = load_state(&mut b, a, self.w);
        let state = Val::Agg(s.iter().map(|&r| Val::S(r)).collect());
        sink.action_source = actions.then_some(s);
        let f = self.cx.func("successors")?;
        let count = translate(
            self.cx,
            data,
            &mut b,
            f,
            vec![state],
            Some(&sink as &dyn Sink),
        )?;
        let Val::S(count) = count else {
            return Err("successors returns no count".into());
        };
        let none = b.setp(Cmp::Eq, It::U32, count, 0);
        let dead = b.plogic(PLogic::And, none, check);
        let flag = b.selp(It::U64, ERR_DEADLOCK, 0, dead);
        update(&mut b, Op2::Or, It::U64, sink.err, flag);
        next_index(&mut b, i, top);
        b.place(done);
        let zero = b.imm(Class::B64, 0);
        flush(&mut b, stats, [sink.gen_all, sink.gen_in, zero, sink.err]);
        flush_inv(&mut b, stats, sink.inv);
        b.place(skip);
        b.push(Inst::Ret);
        Ok(entry("ws_expand_sym", &P, b))
    }

    /// `ws_sym_commit`: commits deduplicated, parent-ordered SYMMETRY winners `winners[0..n_win]`
    /// into `table` (when `cap != 0`), checks invariants unless `FLAG_DEFER_INV`, and stores them
    /// directly at `next[base_out + tid]`
    fn sym_commit(&self) -> Function {
        const P: [&str; 11] = [
            "p_cand",
            "p_cand_fp",
            "p_winners",
            "p_n_win",
            "p_next",
            "p_base_out",
            "p_next_cap",
            "p_table",
            "p_cap",
            "p_stats",
            "p_flags",
        ];
        const PTRS: [bool; 11] = [
            true, true, true, false, true, false, false, false, false, true, false,
        ];
        let mut b = Body::default();
        let p = params(&mut b, &P, &PTRS);
        let [
            cand,
            cand_fp,
            winners,
            n_win,
            next,
            base_out,
            next_cap,
            table_raw,
            cap,
            stats,
            flags,
        ] = [
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
        ];
        let skip = b.label();
        skip_idle_warp(&mut b, n_win, skip);
        let table = b.imm(Class::B64, 0);
        let got_tab = b.label();
        let no_tab = b.setp(Cmp::Eq, It::U64, cap, 0);
        b.branch(no_tab, true, got_tab);
        let tg = b.reg(Class::B64);
        b.push(Inst::CvtaGlobal {
            d: tg,
            a: table_raw,
        });
        mov(&mut b, table, tg);
        b.place(got_tab);

        let err_word = b.op2(Op2::Add, It::U64, stats, 24);
        let d = b.op2(Op2::And, It::U64, flags, abi::FLAG_DEFER_INV);
        let defer = b.setp(Cmp::Ne, It::U64, d, 0);
        let added = b.imm(Class::B64, 0);
        let err = b.imm(Class::B64, 0);
        let inv = b.imm(Class::B32, 0);

        let (i, top, done) = stride_loop(&mut b, n_win);
        let w_off = b.op2(Op2::Mul, It::U64, i, 4);
        let w_at = b.op2(Op2::Add, It::U64, winners, w_off);
        let src32 = b.ld(Space::GlobalNc, Mt::U32, w_at, 0);
        let src = b.cvt(It::U64, It::U32, src32);
        let s_at = entry_addr(&mut b, cand, src, self.w);
        let s = load_state(&mut b, s_at, self.w);

        let after_ins = b.label();
        let cont = b.label();
        let skip_ins = b.setp(Cmp::Eq, It::U64, cap, 0);
        b.branch(skip_ins, true, after_ins);
        let fp_at = entry_addr(&mut b, cand_fp, src, 1);
        let fp = b.ld(Space::GlobalNc, Mt::U64, fp_at, 0);
        let (full, won) = (b.label(), b.label());
        insert(&mut b, table, cap, fp, Some(err_word), cont, won, full);
        b.place(full);
        publish_full(&mut b, err_word);
        update(&mut b, Op2::Or, It::U64, err, ERR_TABLE_FULL);
        b.goto(cont);
        b.place(won);
        update(&mut b, Op2::Add, It::U64, added, 1);

        b.place(after_ins);
        let checked = b.label();
        b.branch(defer, true, checked);
        let c = b
            .call(INVARIANTS_FN, Some(Class::B32), s.clone())
            .expect("a return register");
        let failed = b.setp(Cmp::Ne, It::U32, c, 0);
        let e = b.selp(It::U64, ERR_INVARIANT, 0, failed);
        update(&mut b, Op2::Or, It::U64, err, e);
        fold_first_failure(&mut b, inv, c);
        b.place(checked);

        let dst = b.op2(Op2::Add, It::U64, base_out, i);
        let over = b.label();
        let fits = b.setp(Cmp::Lt, It::U64, dst, next_cap);
        b.branch(fits, false, over);
        let out_at = entry_addr(&mut b, next, dst, self.w);
        store_state(&mut b, out_at, &s);
        b.goto(cont);
        b.place(over);
        update(&mut b, Op2::Or, It::U64, err, ERR_FRONTIER_FULL);
        b.place(cont);
        next_index(&mut b, i, top);
        b.place(done);
        let z0 = b.imm(Class::B64, 0);
        let z1 = b.imm(Class::B64, 0);
        flush(&mut b, stats, [z0, z1, added, err]);
        flush_inv(&mut b, stats, inv);
        b.place(skip);
        b.push(Inst::Ret);
        entry("ws_sym_commit", &P, b)
    }

    /// `ws_step(next_len, stats, ctl, grow_at, front_at)`, on one thread between two levels:
    /// takes the level `next_len` counted as the next one, unless an error or an empty level
    /// stops the search, and pauses before it once the table holds `grow_at` states or the
    /// level `front_at`, for the host to grow them. A stop leaves the control words as the
    /// last level left them, so that the host can grow a table that filled and run the level
    /// again
    fn step(&self) -> Function {
        const P: [&str; 5] = ["p_next_len", "p_stats", "p_ctl", "p_grow_at", "p_front_at"];
        let mut b = Body::default();
        let p = params(&mut b, &P, &[true, true, true, false, false]);
        let [next_len, stats, ctl, grow_at, front_at] = [p[0], p[1], p[2], p[3], p[4]];
        let off = |i: usize| 8 * i as i64;
        let t = tid(&mut b);
        let (done, stop) = (b.label(), b.label());
        let other = b.setp(Cmp::Ne, It::U64, t, 0);
        b.branch(other, true, done);
        let stopped = b.ld(Space::Global, Mt::U64, ctl, off(abi::CTL_STOPPED));
        let halted = b.setp(Cmp::Ne, It::U64, stopped, 0);
        b.branch(halted, true, done);
        let n = b.ld(Space::Global, Mt::U64, next_len, 0);
        let err = b.ld(Space::Global, Mt::U64, stats, 24);
        let failed = b.setp(Cmp::Ne, It::U64, err, 0);
        b.branch(failed, true, stop);
        let empty = b.setp(Cmp::Eq, It::U64, n, 0);
        b.branch(empty, true, stop);
        let st = |b: &mut Body, a: Reg, o: i64, v: Src| {
            b.push(Inst::St {
                sp: Space::Global,
                mt: Mt::U64,
                a,
                off: o,
                v,
            })
        };
        st(&mut b, ctl, off(abi::CTL_N), Src::Reg(n));
        let depth = b.ld(Space::Global, Mt::U64, ctl, off(abi::CTL_DEPTH));
        let depth = b.op2(Op2::Add, It::U64, depth, 1);
        st(&mut b, ctl, off(abi::CTL_DEPTH), Src::Reg(depth));
        let widest = b.ld(Space::Global, Mt::U64, ctl, off(abi::CTL_WIDEST));
        let widest = b.op2(Op2::Max, It::U64, widest, n);
        st(&mut b, ctl, off(abi::CTL_WIDEST), Src::Reg(widest));
        for k in 0..2 {
            let v = b.ld(Space::Global, Mt::U64, stats, off(k));
            st(&mut b, ctl, off(abi::CTL_SNAP + k), Src::Reg(v));
        }
        st(&mut b, next_len, 0, Src::Imm(0));
        let added = b.ld(Space::Global, Mt::U64, stats, 16);
        let full = b.setp(Cmp::Ge, It::U64, added, grow_at);
        let wide = b.setp(Cmp::Ge, It::U64, n, front_at);
        let pause = b.plogic(PLogic::Or, full, wide);
        b.branch(pause, false, done);
        st(
            &mut b,
            ctl,
            off(abi::CTL_STOPPED),
            Src::Imm(abi::STOP_PAUSE),
        );
        b.goto(done);
        b.place(stop);
        st(&mut b, ctl, off(abi::CTL_STOPPED), Src::Imm(abi::STOP_DONE));
        b.place(done);
        b.push(Inst::Ret);
        entry("ws_step", &P, b)
    }

    /// `ws_rehash(old, old_cap, table, cap, stats)`: inserts every fingerprint of the table
    /// `old` into `table`, grid-stride, counting in stats [moved, already there, 0, error
    /// bits]; a key `table` has no room for sets [`ERR_TABLE_FULL`]
    fn rehash(&self) -> Function {
        const P: [&str; 5] = ["p_old", "p_old_cap", "p_table", "p_cap", "p_stats"];
        let mut b = Body::default();
        let p = params(&mut b, &P, &[true, false, true, false, true]);
        let [old, old_cap, table, cap, stats] = [p[0], p[1], p[2], p[3], p[4]];
        let moved = b.imm(Class::B64, 0);
        let dup = b.imm(Class::B64, 0);
        let zero = b.imm(Class::B64, 0);
        let err = b.imm(Class::B64, 0);
        let skip = b.label();
        skip_idle_warp(&mut b, old_cap, skip);
        let (i, top, done) = stride_loop(&mut b, old_cap);
        let at = entry_addr(&mut b, old, i, 1);
        let fp = b.ld(Space::GlobalNc, Mt::U64, at, 0);
        let (next, present, added, full) = (b.label(), b.label(), b.label(), b.label());
        let empty = b.setp(Cmp::Eq, It::U64, fp, 0);
        b.branch(empty, true, next);
        insert(&mut b, table, cap, fp, None, present, added, full);
        b.place(present);
        update(&mut b, Op2::Add, It::U64, dup, 1);
        b.goto(next);
        b.place(added);
        update(&mut b, Op2::Add, It::U64, moved, 1);
        b.goto(next);
        b.place(full);
        update(&mut b, Op2::Or, It::U64, err, ERR_TABLE_FULL);
        b.place(next);
        next_index(&mut b, i, top);
        b.place(done);
        flush(&mut b, stats, [moved, dup, zero, err]);
        b.place(skip);
        b.push(Inst::Ret);
        entry("ws_rehash", &P, b)
    }

    /// `ws_check(states, n, stats)`: checks the invariants of `n` new states, grid-stride,
    /// into stats' error bits and first failed invariant: the compact and spill searches'
    /// check under [`abi::FLAG_DEFER_INV`], once the visited set has dropped the states it
    /// holds
    fn check(&self) -> Function {
        const P: [&str; 3] = ["p_states", "p_n", "p_stats"];
        let mut b = Body::default();
        let p = params(&mut b, &P, &[true, false, true]);
        let [states, n, stats] = [p[0], p[1], p[2]];
        let zero = b.imm(Class::B64, 0);
        let err = b.imm(Class::B64, 0);
        let inv = b.imm(Class::B32, 0);
        let skip = b.label();
        skip_idle_warp(&mut b, n, skip);
        let (i, top, done) = stride_loop(&mut b, n);
        let a = entry_addr(&mut b, states, i, self.w);
        let s = load_state(&mut b, a, self.w);
        let c = b
            .call(INVARIANTS_FN, Some(Class::B32), s)
            .expect("a return register");
        let failed = b.setp(Cmp::Ne, It::U32, c, 0);
        let e = b.selp(It::U64, ERR_INVARIANT, 0, failed);
        update(&mut b, Op2::Or, It::U64, err, e);
        fold_first_failure(&mut b, inv, c);
        next_index(&mut b, i, top);
        b.place(done);
        let (z1, z2) = (b.copy(zero), b.copy(zero));
        flush(&mut b, stats, [zero, z1, z2, err]);
        flush_inv(&mut b, stats, inv);
        b.place(skip);
        b.push(Inst::Ret);
        entry("ws_check", &P, b)
    }

    /// `ws_fingerprints`: each state's fingerprint, for a host that keeps the visited set
    /// itself (--spill)
    fn fingerprints(&self) -> Function {
        const P: [&str; 3] = ["p_states", "p_n", "p_out"];
        let mut b = Body::default();
        let p = params(&mut b, &P, &[true, false, true]);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, p[1]);
        b.branch(out, true, done);
        let a = entry_addr(&mut b, p[0], t, self.w);
        let s = load_state(&mut b, a, self.w);
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), s)
            .expect("a return register");
        let at = entry_addr(&mut b, p[2], t, 1);
        store_state(&mut b, at, &[fp]);
        b.place(done);
        b.push(Inst::Ret);
        entry("ws_fingerprints", &P, b)
    }

    /// `ws_filter`: appends each candidate the compact set lacks to `next`
    fn filter(&self) -> Function {
        const P: [&str; 8] = [
            "p_cand",
            "p_n",
            "p_next",
            "p_next_len",
            "p_next_cap",
            "p_set",
            "p_nb",
            "p_stats",
        ];
        let mut b = Body::default();
        let p = params(
            &mut b,
            &P,
            &[true, false, true, true, false, true, false, true],
        );
        let [cand, n, next, next_len, next_cap, set, nb, stats] =
            [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]];
        let zero = b.imm(Class::B64, 0);
        let zero2 = b.imm(Class::B64, 0);
        let added = b.imm(Class::B64, 0);
        let err = b.imm(Class::B64, 0);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, n);
        b.branch(out, true, done);
        let a = entry_addr(&mut b, cand, t, self.w);
        let s = load_state(&mut b, a, self.w);
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), s.clone())
            .expect("a return register");
        let has = b
            .call(CSET_HAS_FN, Some(Class::B32), vec![set, nb, fp])
            .expect("a return register");
        let seen = b.setp(Cmp::Ne, It::U32, has, 0);
        b.branch(seen, true, done);
        set_to(&mut b, added, 1);
        let k = b.reg(Class::B64);
        b.push(Inst::Atom {
            op: Atom::Add,
            d: k,
            a: next_len,
            off: 0,
            b: Src::Imm(1),
            c: None,
        });
        let over = b.label();
        let fits = b.setp(Cmp::Lt, It::U64, k, next_cap);
        b.branch(fits, false, over);
        let at = entry_addr(&mut b, next, k, self.w);
        store_state(&mut b, at, &s);
        b.goto(done);
        b.place(over);
        set_to(&mut b, err, ERR_FRONTIER_FULL);
        b.place(done);
        flush(&mut b, stats, [zero, zero2, added, err]);
        b.push(Inst::Ret);
        entry("ws_filter", &P, b)
    }

    /// `ws_vinsert`: adds every state of `cur`, each new and distinct, to the compact set
    fn vinsert(&self) -> Function {
        const P: [&str; 5] = ["p_cur", "p_n", "p_set", "p_nb", "p_stats"];
        let mut b = Body::default();
        let p = params(&mut b, &P, &[true, false, true, false, true]);
        let [cur, n, set, nb, stats] = [p[0], p[1], p[2], p[3], p[4]];
        let lost = b.imm(Class::B64, 0);
        let zero = b.imm(Class::B64, 0);
        let zero2 = b.imm(Class::B64, 0);
        let err = b.imm(Class::B64, 0);
        let t = tid(&mut b);
        let done = b.label();
        let out = b.setp(Cmp::Ge, It::U64, t, n);
        b.branch(out, true, done);
        let a = entry_addr(&mut b, cur, t, self.w);
        let s = load_state(&mut b, a, self.w);
        let fp = b
            .call(FINGERPRINT_FN, Some(Class::B64), s)
            .expect("a return register");
        let ok = b
            .call(CSET_ADD_FN, Some(Class::B32), vec![set, nb, fp])
            .expect("a return register");
        let added = b.setp(Cmp::Ne, It::U32, ok, 0);
        b.branch(added, true, done);
        set_to(&mut b, lost, 1);
        set_to(&mut b, err, ERR_SET_FULL);
        b.place(done);
        flush(&mut b, stats, [lost, zero, zero2, err]);
        b.push(Inst::Ret);
        entry("ws_vinsert", &P, b)
    }

    /// `ws_cset_has(set, nb, fp)`: whether the compact set holds `fp`, 1 or 0; no insert may
    /// run concurrently
    fn cset_has_fn(&self) -> Function {
        let (mut f, p, r) = func(
            CSET_HAS_FN,
            &[Class::B64, Class::B64, Class::B64],
            Some(Class::B32),
        );
        let ret = r.expect("a return register");
        let b = &mut f.body;
        let [set, nb, fp] = [p[0], p[1], p[2]];
        let (rbits, wbits, per) = geo(b, nb);
        let (rem, h1, h2) = cset_homes(b, nb, rbits, fp);
        let m = mask(b, wbits);
        let found = b.label();
        for c in 0..2u64 {
            let h = if c == 0 { h1 } else { h2 };
            let d = b.imm(Class::B64, 0);
            let (top, chain_end) = (b.label(), b.label());
            b.place(top);
            let past = b.setp(Cmp::Gt, It::U64, d, CSET_MAX_D);
            b.branch(past, true, chain_end);
            let j = cset_step(b, nb, h, d);
            let at = entry_addr(b, set, j, CSET_WORDS);
            let words: Vec<Reg> = (0..CSET_WORDS)
                .map(|k| b.ld(Space::Global, Mt::U64, at, 8 * k as i64))
                .collect();
            let n = b.op2(Op2::Shr, It::U64, words[7], CSET_COUNT_SHIFT);
            let n = b.cvt(It::U32, It::U64, n);
            let upto = b.op2(Op2::Min, It::U32, n, per);
            let want = cset_entry(b, rem, c, d);
            scan(b, &words, wbits, upto, want, m, found);
            // nothing of this chain lies past a bucket that is not full
            let short = b.setp(Cmp::Lt, It::U32, n, per);
            b.branch(short, true, chain_end);
            update(b, Op2::Add, It::U64, d, 1);
            b.goto(top);
            b.place(chain_end);
        }
        ret_with(b, ret, 0);
        b.place(found);
        ret_with(b, ret, 1);
        f
    }

    /// `ws_cset_add(set, nb, fp)`: adds `fp`, absent from the set and distinct from every
    /// concurrent insert; 0 when the set is full along its chains, else 1
    fn cset_add_fn(&self) -> Function {
        let (mut f, p, r) = func(
            CSET_ADD_FN,
            &[Class::B64, Class::B64, Class::B64],
            Some(Class::B32),
        );
        let ret = r.expect("a return register");
        let b = &mut f.body;
        let [set, nb, fp] = [p[0], p[1], p[2]];
        let (rbits, wbits, per) = geo(b, nb);
        let (rem, h1, h2) = cset_homes(b, nb, rbits, fp);
        let count_of = |b: &mut Body, h: Reg| {
            let at = entry_addr(b, set, h, CSET_WORDS);
            let w7 = b.reg(Class::B64);
            b.push(Inst::LdRelaxed {
                d: w7,
                a: at,
                off: 56,
            });
            let n = b.op2(Op2::Shr, It::U64, w7, CSET_COUNT_SHIFT);
            b.cvt(It::U32, It::U64, n)
        };
        let c1 = count_of(b, h1);
        let c2 = count_of(b, h2);
        // the lighter of the two buckets first, which keeps chains short at high load
        let lighter = b.setp(Cmp::Lt, It::U32, c2, c1);
        let first = b.selp(It::U64, 1, 0, lighter);
        let d = b.imm(Class::B64, 0);
        let (top, full) = (b.label(), b.label());
        b.place(top);
        let past = b.setp(Cmp::Gt, It::U64, d, CSET_MAX_D);
        b.branch(past, true, full);
        for kk in 0..2u64 {
            let c = b.op2(Op2::Xor, It::U64, first, kk);
            let is_h1 = b.setp(Cmp::Eq, It::U64, c, 0);
            let h = b.selp(It::U64, h1, h2, is_h1);
            let j = cset_step(b, nb, h, d);
            let bucket = entry_addr(b, set, j, CSET_WORDS);

            // claim the bucket's next free entry, as ws_cset_claim
            let cur = b.reg(Class::B64);
            b.push(Inst::LdRelaxed {
                d: cur,
                a: bucket,
                off: 56,
            });
            let (retry, claimed, no_room) = (b.label(), b.label(), b.label());
            b.place(retry);
            let n = b.op2(Op2::Shr, It::U64, cur, CSET_COUNT_SHIFT);
            let n = b.cvt(It::U32, It::U64, n);
            let fullb = b.setp(Cmp::Ge, It::U32, n, per);
            b.branch(fullb, true, no_room);
            let bumped = b.op2(Op2::Add, It::U64, cur, 1u64 << CSET_COUNT_SHIFT);
            let seen = b.reg(Class::B64);
            b.push(Inst::Atom {
                op: Atom::Cas,
                d: seen,
                a: bucket,
                off: 56,
                b: Src::Reg(cur),
                c: Some(Src::Reg(bumped)),
            });
            let won = b.setp(Cmp::Eq, It::U64, seen, cur);
            b.branch(won, true, claimed);
            mov(b, cur, seen);
            b.goto(retry);

            // entry n of the bucket: write it in with atomic ors
            b.place(claimed);
            let e = cset_entry(b, rem, c, d);
            let pbits = b.op2(Op2::Mul, It::U32, n, wbits);
            let lo = b.op2(Op2::Shr, It::U32, pbits, 6);
            let sh = b.op2(Op2::And, It::U32, pbits, 63);
            let lo64 = b.cvt(It::U64, It::U32, lo);
            let word = entry_addr(b, bucket, lo64, 1);
            let low = b.op2(Op2::Shl, It::U64, e, sh);
            let x = b.reg(Class::B64);
            b.push(Inst::Atom {
                op: Atom::Or,
                d: x,
                a: word,
                off: 0,
                b: Src::Reg(low),
                c: None,
            });
            let end = b.op2(Op2::Add, It::U32, sh, wbits);
            let fits = b.setp(Cmp::Le, It::U32, end, 64);
            let ok = b.label();
            b.branch(fits, true, ok);
            let back = b.op2(Op2::Sub, It::U32, 64, sh);
            let hi = b.op2(Op2::Shr, It::U64, e, back);
            let zero = b.setp(Cmp::Eq, It::U64, hi, 0);
            b.branch(zero, true, ok);
            let y = b.reg(Class::B64);
            b.push(Inst::Atom {
                op: Atom::Or,
                d: y,
                a: word,
                off: 8,
                b: Src::Reg(hi),
                c: None,
            });
            b.place(ok);
            ret_with(b, ret, 1);
            b.place(no_room);
        }
        update(b, Op2::Add, It::U64, d, 1);
        b.goto(top);
        b.place(full);
        ret_with(b, ret, 0);
        f
    }
}

pub(crate) fn set_to(b: &mut Body, d: Reg, v: u64) {
    mov(b, d, Src::Imm(v));
}

/// Branches to `found` when `want` is among the first `upto` entries of `wbits` bits in the
/// bucket's `words`, as bfs.cuh's ws_cset_scan; walking the words in a fixed order keeps
/// every word index constant, so the words stay in registers
fn scan(b: &mut Body, words: &[Reg], wbits: Reg, upto: Reg, want: Reg, m: Reg, found: u32) {
    let i = b.imm(Class::B32, 0);
    let p = b.imm(Class::B32, 0);
    let zero = b.imm(Class::B64, 0);
    for k in 0..CSET_WORDS as usize {
        let lo = words[k];
        let hi = if k + 1 < words.len() {
            words[k + 1]
        } else {
            zero
        };
        let end = (k as u64 + 1) * 64;
        for _ in 0..CSET_PER_WORD {
            let skip = b.label();
            let more = b.setp(Cmp::Lt, It::U32, i, upto);
            let here = b.setp(Cmp::Lt, It::U32, p, end);
            let go = b.plogic(PLogic::And, more, here);
            b.branch(go, false, skip);
            let sh = b.op2(Op2::Sub, It::U32, p, k as u64 * 64);
            let v = b.op2(Op2::Shr, It::U64, lo, sh);
            // an entry that runs into the next word, sh > 0 here since an entry is at most
            // 64 bits
            let end_bit = b.op2(Op2::Add, It::U32, sh, wbits);
            let spans = b.setp(Cmp::Gt, It::U32, end_bit, 64);
            let back = b.op2(Op2::Sub, It::U32, 64, sh);
            let top = b.op2(Op2::Shl, It::U64, hi, back);
            let joined = b.op2(Op2::Or, It::U64, v, top);
            let v = b.selp(It::U64, joined, v, spans);
            let v = b.op2(Op2::And, It::U64, v, m);
            let hit = b.setp(Cmp::Eq, It::U64, v, want);
            b.branch(hit, true, found);
            update(b, Op2::Add, It::U32, i, 1);
            update(b, Op2::Add, It::U32, p, wbits);
            b.place(skip);
        }
    }
}
