//! What TLC's startup computed, frozen once as one store so another machine of the same run
//! starts where it ended without computing it again: the strings startup interned in TLC's
//! order, the values the cfg gives constants, the values and domains startup kept, the unions
//! they share, the registers, the model values startup made, the random stream and whether
//! IOUtils read its environment
//!
//! [`FrozenSemanticStore`] is the one codec every transfer of startup state goes through: the
//! parallel search's workers thaw it into their machines, and a [`StartupSnapshot`] carries it
//! across threads for whatever reads the run's startup without its machine. A store that
//! cannot be frozen faithfully is a [`CompileDecline`]: the run keeps its original machine and
//! no other engine starts from a copy
//!
//! A caller cannot seal an arbitrary view, even one copied from a real projection:
//!
//! ```compile_fail,E0423
//! use warpspec_sema::startup::{CompilerInput, CompilerView};
//! fn forge(view: CompilerView<'_>) -> CompilerInput<'_> {
//!     CompilerInput(view)
//! }
//! ```
//!
//! Safe code cannot register a producer that substitutes a different startup:
//!
//! ```compile_fail,E0200
//! use warpspec_sema::startup::{CompileRequest, CompilerView, StartupSource};
//! struct Foreign;
//! impl StartupSource for Foreign {
//!     type Decline = ();
//!     fn project(&self, _: CompileRequest) -> Result<CompilerView<'_>, ()> {
//!         unimplemented!()
//!     }
//! }
//! ```
//!
//! Owning the input does not grant write access, even when both borrows have the same lifetime:
//!
//! ```compile_fail,E0594
//! use warpspec_interp::CompilerInput;
//! fn mix<'s>(mut input: CompilerInput<'s>, other: &CompilerInput<'s>) {
//!     input.plan = other.plan;
//! }
//! ```
//!
//! A probe cannot be promoted to a verdict by replacing the request:
//!
//! ```compile_fail,E0594
//! use warpspec_interp::{CompilerInput, CompileRequest, CompileTarget};
//! fn promote(mut input: CompilerInput<'_>) {
//!     input.request = CompileRequest::verdict(CompileTarget::Gpu);
//! }
//! ```

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use warpspec_abi::effect_gate::EffectCount;
use warpspec_sema::hir::{BuiltinId, Expr, ExprKind, OpId, Ops};
use warpspec_sema::jvm::EnumerableRandom;
pub use warpspec_sema::startup::{
    CanonStartup, CheckerOptions, CompileRequest, CompileTarget, CompilerInput, EffectGrant,
    ProbePlatform, StartupOutput, StartupRegister,
};
use warpspec_sema::startup::{CompilerView, Permutation, StartupSource, UnderSymmetry};
use warpspec_sema::{Atom, Interner};
use warpspec_value::canon::{AdmissionError, CanonValue, Decline, Function, NameTable, Tree};

use crate::capability::CapturedInputs;
use crate::error::{Fault, R};
use crate::eval::{Draws, Machine, Queue, Register};
use crate::load::FrozenProgram;
use crate::par::{decode_value, encode_value, value_holds_opaque};
use crate::startup::{FrozenChecks, Started, program_nodes};
use crate::value::{self, Budget, Lazy, Value, visit_lazy_values};
use warpspec_tlc_value::{Dom, Normalization, RecordForm};

/// Why startup's state cannot leave the machine that computed it, so nothing but that machine
/// may continue the run
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileDecline {
    /// Startup interned strings in an order the interpreter cannot carry to another machine
    InternOrder,
    /// A value startup kept, or a register, holds a lazy function or filter, which lives in
    /// one machine's arena
    OpaqueValue,
    /// A register holds an unbuilt union a constant definition shares, whose sharing a copy
    /// would lose
    SharedUnionInRegister,
    /// Startup filled `TLCExt!TLCCache`, whose entries are keyed by one loaded program's
    /// expressions
    CacheFilled,
    /// An ASSUME stopped the queue before the first dequeue
    QueueStopped,
    /// A compiled continuation requested effects the original machine cannot perform
    RuntimeEffectsDenied,
    /// Startup drew random values, which a fresh evaluator cannot draw again
    StartupDraws,
    /// Startup could not split Next into its actions
    ActionSplit,
    /// An active check or action names an expression the frozen program does not hold
    UnresolvedCheck,
    /// A member of the evaluated symmetry group has no canonical model-value mapping
    Permutation(Decline),
}

impl std::fmt::Display for CompileDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InternOrder => {
                "startup interned strings in an order the interpreter cannot carry to another \
                 machine"
            }
            Self::OpaqueValue => {
                "startup kept a lazy function or filter, which lives in one machine"
            }
            Self::SharedUnionInRegister => {
                "a register holds a union a constant definition shares, which lives in one \
                 machine"
            }
            Self::CacheFilled => {
                "startup filled TLCExt!TLCCache, whose entries live in one machine"
            }
            Self::QueueStopped => "startup stopped the search queue before the first dequeue",
            Self::RuntimeEffectsDenied => "an effect-free startup cannot grant runtime effects",
            Self::StartupDraws => "startup drew random values a fresh evaluator cannot repeat",
            Self::ActionSplit => "startup could not split Next into its actions",
            Self::UnresolvedCheck => {
                "a check, temporal atom or action names an expression the frozen program does not hold"
            }
            Self::Permutation(why) => return write!(f, "cannot project SYMMETRY: {why}"),
        })
    }
}

/// Where a shared unbuilt union sits in the store: a kept value, or one bound of a kept
/// recursive function's domain
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CupRoot {
    Memo(usize),
    RecDom { op: usize, bound: usize },
}

/// The shared unions under one root, `(lazy index, definition name)` pairs in
/// [`visit_lazy_values`] order, so a machine thawing the root shares the same unions again
struct SharedCups {
    root: CupRoot,
    hits: Vec<(usize, String)>,
}

/// Everything startup left in one machine that a machine of the same run starts from, encoded
/// in one buffer against the strings startup interned, by rank
pub(crate) struct FrozenSemanticStore {
    /// Every string interned when startup ended, by rank
    names: Vec<String>,
    buf: Vec<u8>,
    /// The values the cfg gives constants, by [`warpspec_sema::hir::ConstId`]
    cfg: Vec<Range<usize>>,
    /// Each operator's kept value, by its id's index
    memos: Vec<Option<Range<usize>>>,
    /// Each recursive function's kept domain, a set per bound, by its id's index
    rec_doms: Vec<Option<Vec<Range<usize>>>>,
    shared_cups: Vec<SharedCups>,
    /// The registers, in key order so the store does not depend on hashing
    registers: Vec<(StartupRegister, Range<usize>)>,
    made_models: Vec<String>,
    rng: u64,
    enumerable: EnumerableRandom,
    environment_loaded: bool,
    draws: Draws,
    had_effects: bool,
}

impl FrozenSemanticStore {
    /// Freezes what `m` holds in one pass over its kept values and registers
    pub(crate) fn freeze(m: &Machine<'_>) -> Result<Self, CompileDecline> {
        let prog = m.prog;
        if !prog.interner.can_snapshot_order() {
            return Err(CompileDecline::InternOrder);
        }
        if !m.cache.borrow().is_empty() {
            return Err(CompileDecline::CacheFilled);
        }
        let names = prog.interner.names();
        let base_ranked = names.len();
        let has_shared_cups = m.has_shared_cups();
        let shared_in = |v: &Value| {
            let mut hits = Vec::new();
            if has_shared_cups {
                let mut lazy_idx = 0usize;
                visit_lazy_values(v, &mut |l| {
                    if let Some(name) = m.shared_cup_direct(l) {
                        hits.push((lazy_idx, name));
                    }
                    lazy_idx += 1;
                });
            }
            hits
        };
        let mut fresh = false;
        let mut buf = Vec::new();
        let mut encode = |buf: &mut Vec<u8>, v: &Value| -> Result<Range<usize>, CompileDecline> {
            if value_holds_opaque(v) {
                return Err(CompileDecline::OpaqueValue);
            }
            let s = buf.len();
            encode_value(buf, v, base_ranked, &mut fresh);
            Ok(s..buf.len())
        };
        let cfg = prog
            .consts
            .iter()
            .map(|v| encode(&mut buf, v))
            .collect::<Result<_, _>>()?;
        let mut shared_cups = Vec::new();
        let mut memos = Vec::with_capacity(prog.caches.len());
        let mut rec_doms = Vec::with_capacity(prog.caches.len());
        for (idx, op) in prog.caches.iter().enumerate() {
            memos.push(match op.memo.borrow().as_ref() {
                Some(v) => {
                    let hits = shared_in(v);
                    if !hits.is_empty() {
                        shared_cups.push(SharedCups {
                            root: CupRoot::Memo(idx),
                            hits,
                        });
                    }
                    Some(encode(&mut buf, v)?)
                }
                None => None,
            });
            rec_doms.push(match op.rec_dom.borrow().as_ref() {
                Some(sets) => {
                    let mut ranges = Vec::with_capacity(sets.len());
                    for (bound, v) in sets.iter().enumerate() {
                        let hits = shared_in(v);
                        if !hits.is_empty() {
                            shared_cups.push(SharedCups {
                                root: CupRoot::RecDom { op: idx, bound },
                                hits,
                            });
                        }
                        ranges.push(encode(&mut buf, v)?);
                    }
                    Some(ranges)
                }
                None => None,
            });
        }
        let regs = m.regs.borrow();
        let mut keyed: Vec<(StartupRegister, &Value)> = regs
            .iter()
            .map(|(k, v)| {
                let k = match k {
                    Register::Index(i) => StartupRegister::Index(*i),
                    Register::Named(a) => StartupRegister::Named(a.as_str().to_string()),
                };
                (k, v)
            })
            .collect();
        keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut registers = Vec::with_capacity(keyed.len());
        for (k, v) in keyed {
            if !shared_in(v).is_empty() {
                return Err(CompileDecline::SharedUnionInRegister);
            }
            registers.push((k, encode(&mut buf, v)?));
        }
        let had_effects = !m.prints.borrow().is_empty()
            || !m.pending_writes.borrow().is_empty()
            || !regs.is_empty()
            || m.changed_world.get()
            || m.io_utils_initialized()
            || !m.authority.draw_position().is_zero()
            || !matches!(m.draws.get(), Draws::None);
        Ok(FrozenSemanticStore {
            names,
            buf,
            cfg,
            memos,
            rec_doms,
            shared_cups,
            registers,
            made_models: m.made_models_order.borrow().clone(),
            rng: m.rng_state(),
            enumerable: m.enumerable.get(),
            environment_loaded: m.io_utils_initialized(),
            draws: m.draws.get(),
            had_effects,
        })
    }

    /// Every string startup left interned, by rank, which a thawed machine's interner starts
    /// with
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    /// The values the cfg gives constants, decoded into `interner`, whose first strings are
    /// `atoms` by rank as the frozen machine's were
    pub(crate) fn cfg_constants(
        &self,
        atoms: &[Atom],
        interner: &warpspec_sema::Interner,
    ) -> R<Vec<Value>> {
        self.cfg
            .iter()
            .map(|range| {
                // the loader builds the cfg's values outside any evaluation, so they are
                // decoded there too
                decode_value(
                    &self.buf[range.clone()],
                    atoms,
                    interner,
                    Budget::OUTSIDE_EVAL,
                )
            })
            .collect()
    }

    /// Writes the store into `m`, a machine over a program loaded with the same interned
    /// strings ([`crate::load::Program::instance`])
    pub(crate) fn thaw(&self, m: &Machine<'_>) -> R<()> {
        let prog = m.prog;
        let atoms: Vec<Atom> = self.names.iter().map(|n| prog.interner.atom(n)).collect();
        let decode = |range: &Range<usize>| -> R<Value> {
            let v = decode_value(&self.buf[range.clone()], &atoms, &prog.interner, m.budget())?;
            value::clear_inline_sources(&v);
            Ok(v)
        };
        for (op, range) in prog.caches.iter().zip(&self.memos) {
            if let Some(range) = range {
                *op.memo.borrow_mut() = Some(decode(range)?);
            }
        }
        for (op, ranges) in prog.caches.iter().zip(&self.rec_doms) {
            if let Some(ranges) = ranges {
                let sets = ranges.iter().map(decode).collect::<R<Vec<_>>>()?;
                *op.rec_dom.borrow_mut() = Some(sets);
            }
        }
        for SharedCups { root, hits } in &self.shared_cups {
            let share = |v: &Value| {
                let (mut lazy_idx, mut next) = (0usize, 0usize);
                visit_lazy_values(v, &mut |l| {
                    if let Some((target_idx, name)) = hits.get(next)
                        && *target_idx == lazy_idx
                    {
                        m.push_shared_cup(l.clone(), name.clone());
                        next += 1;
                    }
                    lazy_idx += 1;
                });
                next == hits.len()
            };
            let shared = match *root {
                CupRoot::Memo(idx) => prog.caches[idx].memo.borrow().as_ref().is_some_and(share),
                CupRoot::RecDom { op, bound } => prog.caches[op]
                    .rec_dom
                    .borrow()
                    .as_ref()
                    .and_then(|sets| sets.get(bound))
                    .is_some_and(share),
            };
            if !shared {
                return Err(Fault::unsupported(
                    "a shared union startup kept that its thawed value no longer holds",
                ));
            }
        }
        {
            let mut regs = m.regs.borrow_mut();
            for (k, range) in &self.registers {
                let k = match k {
                    StartupRegister::Index(i) => Register::Index(*i),
                    StartupRegister::Named(n) => Register::Named(prog.interner.atom(n)),
                };
                regs.insert(k, decode(range)?);
            }
        }
        for mv in &self.made_models {
            if m.made_models.borrow_mut().insert(mv.clone()) {
                m.made_models_order.borrow_mut().push(mv.clone());
            }
        }
        m.set_rng_state(self.rng);
        m.enumerable.set(self.enumerable);
        m.thaw_io_utils(self.environment_loaded);
        Ok(())
    }

    /// Projects startup's frozen values across the `Value::to_canon` seam into a single
    /// [`Tree`] ranked in TLC's intern order, keeping per-slot admission results so unused
    /// identity-sensitive values do not decline the whole run, and hands `also` the same
    /// admission for the encoded values it reads.
    ///
    /// A pure, stateless constant definition whose startup memo is a deterministic lazy set
    /// (such as `1..N`, `[D -> R]`, `[a: S, b: T]`, `SUBSET S`, or `S \X T`) is left unmemoized
    /// so the compiler evaluates its HIR body directly under the pipeline's exact TLC rules
    /// rather than rejecting the memo as non-canonical.
    fn canonicalize<T>(
        &self,
        ops: &Ops,
        also: impl FnOnce(&dyn Fn(&[u8]) -> Result<CanonValue, AdmissionError>) -> T,
    ) -> (CanonStartup, T) {
        let interner = Interner::with_order(self.names.iter().cloned());
        let atoms: Vec<Atom> = self.names.iter().map(|n| interner.atom(n)).collect();
        let tree = Tree::new(NameTable::new(self.names.iter().map(String::as_str)));
        let decode_one = |bytes: &[u8]| -> Result<Value, AdmissionError> {
            decode_value(bytes, &atoms, &interner, Budget::OUTSIDE_EVAL)
                .map_err(|e| AdmissionError::Decline(Decline::Layout(e.to_string())))
        };
        let admit_bytes = |bytes: &[u8]| -> Result<CanonValue, AdmissionError> {
            decode_one(bytes)?.to_canon(&interner, &tree, Budget::OUTSIDE_EVAL)
        };
        let admit = |range: &Range<usize>| admit_bytes(&self.buf[range.clone()]);
        let cfg = self.cfg.iter().map(admit).collect();
        let memos = self
            .memos
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let range = r.as_ref()?;
                let decoded = match decode_one(&self.buf[range.clone()]) {
                    Ok(v) => v,
                    Err(err) => return Some(Err(err)),
                };
                match decoded.to_canon(&interner, &tree, Budget::OUTSIDE_EVAL) {
                    Ok(c) => Some(Ok(c)),
                    Err(err) => {
                        let has_shared_cup = self
                            .shared_cups
                            .iter()
                            .any(|c| matches!(c.root, CupRoot::Memo(i) if i == idx));
                        if !has_shared_cup && pure_startup_definition(ops, OpId::from_index(idx)) {
                            if is_recomputable_lazy_set(&decoded) {
                                None
                            } else if let Ok(Some(c)) =
                                admit_nonempty_interval_fcn(&decoded, &interner, &tree)
                            {
                                Some(Ok(c))
                            } else {
                                Some(Err(err))
                            }
                        } else {
                            Some(Err(err))
                        }
                    }
                }
            })
            .collect();
        let rec_doms = self
            .rec_doms
            .iter()
            .map(|rs| rs.as_ref().map(|sets| sets.iter().map(admit).collect()))
            .collect();
        let registers = self
            .registers
            .iter()
            .map(|(k, r)| (k.clone(), admit(r)))
            .collect();
        let also = also(&admit_bytes);
        let startup = CanonStartup {
            tree,
            cfg,
            memos,
            rec_doms,
            registers,
            had_effects: self.had_effects,
        };
        (startup, also)
    }
}

/// What TLC's startup computed for one spec and cfg, frozen once, shared across threads. It
/// is a copy of the run's startup for whatever reads it apart from the run's own machine,
/// which continues the run
pub struct StartupSnapshot {
    program: Arc<FrozenProgram>,
    store: FrozenSemanticStore,
    /// The checks startup made active and Next's actions, as the check resolved them
    checks: FrozenChecks,
    config: CheckerOptions,
    output: Arc<StartupOutput>,
    inputs: CapturedInputs,
    draw_position: EffectCount,
    runtime_grant: EffectGrant,
    permutations: Vec<FrozenPermutation>,
    under_symmetry: Option<UnderSymmetry>,
}

/// The model names a group member moves, by rank in the frozen store
struct FrozenPermutation(Vec<(usize, usize)>);

impl FrozenPermutation {
    fn freeze(moves: &HashMap<Atom, Value>, names: &[String]) -> Result<Self, CompileDecline> {
        let rank = |a: &Atom| {
            if names.get(a.rank()).map(String::as_str) != Some(a.as_str()) {
                return Err(CompileDecline::InternOrder);
            }
            Ok(a.rank())
        };
        let mut pairs = Vec::with_capacity(moves.len());
        for (from, image) in moves {
            let Value::Model(to) = image else {
                return Err(CompileDecline::Permutation(Decline::Layout(
                    "a symmetry image is not a model value".into(),
                )));
            };
            pairs.push((rank(from)?, rank(to)?));
        }
        pairs.sort_unstable();
        Ok(Self(pairs))
    }

    fn project(&self, tree: &Tree, names: &[String]) -> Result<Permutation, CompileDecline> {
        let model = |rank: usize| {
            let name = names.get(rank).ok_or(CompileDecline::InternOrder)?;
            tree.model(tree.names().name(name))
                .map_err(CompileDecline::Permutation)
        };
        let moves = self
            .0
            .iter()
            .map(|&(a, b)| Ok((model(a)?, model(b)?)))
            .collect::<Result<_, CompileDecline>>()?;
        Ok(Permutation { moves })
    }
}

// a snapshot crosses to other threads, so nothing of one machine may enter it
const _: () = {
    const fn shared_across_threads<T: Send + Sync>() {}
    shared_across_threads::<StartupSnapshot>();
};

impl StartupSnapshot {
    /// The snapshot of `m` once startup ended, borrowing only the completed decisions
    pub(crate) fn freeze(
        m: &Machine<'_>,
        started: &Started<'_>,
        output: Arc<StartupOutput>,
    ) -> Result<Self, CompileDecline> {
        // a compiled runner would start a fresh queue and expand states TLC never visits
        if m.queue.get() != Queue::Running {
            return Err(CompileDecline::QueueStopped);
        }
        let prog = m.prog;
        let store = FrozenSemanticStore::freeze(m)?;
        let checks = FrozenChecks::freeze(m, started, store.names.len())?;
        let permutations = started
            .perms
            .iter()
            .map(|p| FrozenPermutation::freeze(p, store.names()))
            .collect::<Result<_, _>>()?;
        Ok(StartupSnapshot {
            program: Arc::clone(prog.frozen()),
            store,
            checks,
            config: CheckerOptions {
                after_assigned: prog.after_assigned,
                workers: prog.workers,
                fp: prog.fp,
                seed: prog.seed,
                check_deadlock: prog.check_deadlock,
                max_set_size: prog.max_set_size,
            },
            output,
            inputs: m.authority.captured_inputs(),
            draw_position: m.authority.draw_position(),
            runtime_grant: m.authority.runtime_grant(),
            permutations,
            under_symmetry: started.under_symmetry.clone(),
        })
    }

    /// The state variables, in TLC's order
    pub fn variables(&self) -> &[String] {
        &self.program.hir.vars
    }

    /// What startup printed and noted
    pub fn output(&self) -> &StartupOutput {
        &self.output
    }

    /// Inputs available at the end of startup, without permission to read the host again
    pub fn inputs(&self) -> &CapturedInputs {
        &self.inputs
    }

    /// Number of recorded startup calls, not the number of raw random words they needed.
    /// The machine retains their arguments and results until it hands them to the report
    pub fn draw_position(&self) -> EffectCount {
        self.draw_position
    }

    /// The run's checker options
    pub fn config(&self) -> &CheckerOptions {
        &self.config
    }

    /// What a compiler reads of this startup for `request`, declined where startup did what a
    /// compiled run cannot start from
    pub fn compiler_input(
        &self,
        request: CompileRequest,
    ) -> Result<CompilerInput<'_>, CompileDecline> {
        CompilerInput::project(self, request)
    }
}

// safety: only begin creates snapshots, from one completed startup. Every reference below
// belongs to that snapshot and every value is admitted into the same projection's tree
unsafe impl StartupSource for StartupSnapshot {
    type Decline = CompileDecline;

    fn project(&self, request: CompileRequest) -> Result<CompilerView<'_>, CompileDecline> {
        if self.runtime_grant == EffectGrant::Denied
            && request.target().effects() == EffectGrant::Runtime
        {
            return Err(CompileDecline::RuntimeEffectsDenied);
        }
        match self.store.draws {
            Draws::Startup => return Err(CompileDecline::StartupDraws),
            Draws::None | Draws::Other => {}
        }
        let (exprs, let_groups) = program_nodes(&self.program);
        let (startup, thawed) = self.store.canonicalize(&self.program.hir.ops, |admit| {
            self.checks.thaw(&exprs, admit)
        });
        let (checks, actions, temporal) = thawed?;
        let permutations = self
            .permutations
            .iter()
            .map(|p| p.project(&startup.tree, self.store.names()))
            .collect::<Result<_, _>>()?;
        Ok(CompilerView {
            program: &self.program.hir,
            plan: &self.program.plan,
            names: self.store.names(),
            made_models: &self.store.made_models,
            startup,
            config: &self.config,
            output: &self.output,
            checks,
            actions,
            permutations,
            under_symmetry: self.under_symmetry.as_ref(),
            temporal,
            let_groups,
            request,
        })
    }
}

/// Admits a non-empty `Dom::Interval` sequence/function (such as
/// `Initial == [i \in 1..N |-> ...]`), or a normalized container holding one, into `tree`.
/// Empty interval-domain functions stay declined because TLC distinguishes them from `<<>>`
/// in record-set membership.
fn admit_nonempty_interval_fcn(
    v: &Value,
    interner: &Interner,
    tree: &Tree,
) -> Result<Option<CanonValue>, AdmissionError> {
    if let Ok(c) = v.to_canon(interner, tree, Budget::OUTSIDE_EVAL) {
        return Ok(Some(c));
    }
    match v {
        Value::Seq(xs, Dom::Interval | Dom::Tuple) if !xs.is_empty() => {
            let mut elems = Vec::with_capacity(xs.len());
            for x in xs.iter() {
                let Some(c) = admit_nonempty_interval_fcn(x, interner, tree)? else {
                    return Ok(None);
                };
                elems.push(c);
            }
            Ok(Some(tree.seq(elems).map_err(|e| {
                AdmissionError::Decline(Decline::Layout(e.to_string()))
            })?))
        }
        Value::Fun(kv, Dom::Interval | Dom::Listed) if !kv.is_empty() => {
            let mut graph = Vec::with_capacity(kv.len());
            for (k, x) in kv.iter() {
                let Some(kc) = admit_nonempty_interval_fcn(k, interner, tree)? else {
                    return Ok(None);
                };
                let Some(xc) = admit_nonempty_interval_fcn(x, interner, tree)? else {
                    return Ok(None);
                };
                graph.push((kc, xc));
            }
            let n = graph.len();
            let f = Function::new(tree, graph)
                .map_err(|e| AdmissionError::Decline(Decline::Layout(e.to_string())))?;
            match &f {
                Function::Fun(g) if g.graph().len() == n => {
                    Ok(Some(f.build().map_err(|e| {
                        AdmissionError::Decline(Decline::Layout(e.to_string()))
                    })?))
                }
                Function::Seq(_) => {
                    Ok(Some(f.build().map_err(|e| {
                        AdmissionError::Decline(Decline::Layout(e.to_string()))
                    })?))
                }
                _ => Ok(None),
            }
        }
        Value::Rec(fs, RecordForm::Record) if !fs.is_empty() => {
            let mut fields = Vec::with_capacity(fs.len());
            for (name, x) in fs.iter() {
                let Some(xc) = admit_nonempty_interval_fcn(x, interner, tree)? else {
                    return Ok(None);
                };
                fields.push((tree.names().name(name.as_str()), xc));
            }
            Ok(Some(tree.record(fields).map_err(|e| {
                AdmissionError::Decline(Decline::Layout(e.to_string()))
            })?))
        }
        Value::Set(xs) if v.normalization() == Normalization::Normalized => {
            let mut members = Vec::with_capacity(xs.len());
            for x in xs.iter() {
                let Some(xc) = admit_nonempty_interval_fcn(x, interner, tree)? else {
                    return Ok(None);
                };
                members.push(xc);
            }
            Ok(Some(tree.set(members).map_err(|e| {
                AdmissionError::Decline(Decline::Layout(e.to_string()))
            })?))
        }
        _ => Ok(None),
    }
}

/// Whether `v` is a deterministic, stateless lazy set (such as `1..N`, `[D -> R]`,
/// `[a: S, b: T]`, `SUBSET S`, `S \X T`, `Seq(S)`, `Nat`, `Int`, or `STRING`) that the
/// compiled pipeline can re-evaluate directly from a pure HIR definition without losing
/// TLC's semantics or touching heap-order / shared-union identity
fn is_recomputable_lazy_set(v: &Value) -> bool {
    let Value::Lazy(lazy) = v else {
        return false;
    };
    match lazy.as_ref() {
        Lazy::Interval(..) | Lazy::Nat | Lazy::Int | Lazy::Strings => true,
        Lazy::Subset(inner) | Lazy::Seq(inner) => is_recomputable_lazy_part(inner),
        Lazy::FunSet(d, r) => is_recomputable_lazy_part(d) && is_recomputable_lazy_part(r),
        Lazy::RecSet(fs) => fs.iter().all(|(_, s)| is_recomputable_lazy_part(s)),
        Lazy::Product(ps) => ps.iter().all(is_recomputable_lazy_part),
        _ => false,
    }
}

fn is_recomputable_lazy_part(v: &Value) -> bool {
    match v {
        Value::Lazy(_) => is_recomputable_lazy_set(v),
        Value::Bool(_) | Value::Int(_) | Value::Str(_) | Value::Model(_) => true,
        Value::Set(xs) => {
            v.normalization() == Normalization::Normalized
                && xs.iter().all(is_recomputable_lazy_part)
        }
        _ => false,
    }
}

/// Whether `id` is a parameterless, constant, non-recursive definition whose HIR body
/// performs no effects, register reads, randomness, or opaque/Java calls, so re-evaluating
/// it during compilation is indistinguishable from reading its startup memo
fn pure_startup_definition(ops: &Ops, id: OpId) -> bool {
    let op = &ops[id];
    if !op.params.is_empty()
        || !op.constant
        || op.recursive
        || op.rec_fn
        || op.rec_dom_owner.is_some()
    {
        return false;
    }
    let mut visited = vec![false; ops.len()];
    visited[id.index()] = true;
    pure_startup_expr(ops, &op.body, &mut visited)
}

fn pure_startup_expr(ops: &Ops, e: &Expr, visited: &mut [bool]) -> bool {
    match &e.kind {
        ExprKind::EvalError(_)
        | ExprKind::Unsupported(_)
        | ExprKind::Var(_)
        | ExprKind::Primed(_)
        | ExprKind::Prime(_)
        | ExprKind::Fresh(_)
        | ExprKind::OpRef(_)
        | ExprKind::Enabled(_)
        | ExprKind::Temporal(..)
        | ExprKind::SquareAct(..)
        | ExprKind::AngleAct(..)
        | ExprKind::Compose(..)
        | ExprKind::Unchanged(_) => return false,
        ExprKind::Builtin(b, _) if !pure_startup_builtin(*b) => return false,
        ExprKind::Call(callee, _) => {
            let op = &ops[*callee];
            if !op.constant || op.recursive || op.rec_fn || op.rec_dom_owner.is_some() {
                return false;
            }
            if !visited[callee.index()] {
                visited[callee.index()] = true;
                if !pure_startup_expr(ops, &op.body, visited) {
                    return false;
                }
            }
        }
        _ => {}
    }
    let mut ok = true;
    e.each_child(&mut |child| {
        if ok && !pure_startup_expr(ops, child, visited) {
            ok = false;
        }
    });
    ok
}

fn pure_startup_builtin(b: BuiltinId) -> bool {
    matches!(
        b,
        BuiltinId::Plus
            | BuiltinId::Minus
            | BuiltinId::Times
            | BuiltinId::Div
            | BuiltinId::Mod
            | BuiltinId::Pow
            | BuiltinId::Lt
            | BuiltinId::Gt
            | BuiltinId::Le
            | BuiltinId::Ge
            | BuiltinId::Range
            | BuiltinId::Neg
            | BuiltinId::Nat
            | BuiltinId::IntSet
            | BuiltinId::Union
            | BuiltinId::Intersect
            | BuiltinId::SetMinus
            | BuiltinId::Subseteq
            | BuiltinId::Subset
            | BuiltinId::BigUnion
            | BuiltinId::Domain
            | BuiltinId::Boolean
            | BuiltinId::Strings
            | BuiltinId::Seq
            | BuiltinId::Len
            | BuiltinId::Concat
            | BuiltinId::Append
            | BuiltinId::Head
            | BuiltinId::Tail
            | BuiltinId::SubSeq
            | BuiltinId::IsFiniteSet
            | BuiltinId::Cardinality
            | BuiltinId::ColonGt
            | BuiltinId::AtAt
    )
}
