//! The only constructors of an evaluation's result, and every primitive operation on values
//!
//! An evaluation step is a [`Flow`]: every way it may end on some path, each a
//! [`Outcome::Return`] with its value and the path's context, a [`Outcome::Fault`] where TLC
//! stops with an error, or a [`Outcome::Prune`] where an action's guard is false. A construct
//! the analysis cannot follow is no outcome at all but a [`Halt`] that ends the whole analysis.
//! A flow's outcomes are built only here, by a primitive that states the success it covers
//! and the faults it checks: the rule dispatch in [`super::rules`] composes flows but cannot
//! make a value up. Where a primitive needs proof about an operand, such as that it is a
//! Boolean, a sequence, a set enumerated in TLC's normalized order, an operator of the right
//! arity or a value TLC prints as the canonical text, it takes a witness only a converter
//! here builds ([`BooleanResult`], [`AsSequence`], [`NormalizedMembers`], [`Callable`],
//! [`Renderable`]); the converter returns the operand's faults beside the witness, never
//! instead of a success
//!
//! Canonical operands go through the shared canonical operators (`warpspec_value::canon::ops`
//! and `warpspec_value::integer`), whose errors are TLC's and whose declines mean TLC's answer
//! depends on how its heap holds a value. Abstract operands (an integer interval, a sequence
//! or set known by its size) have a transfer only where its success cover and error predicate
//! are written out here; anything else halts

#![deny(clippy::wildcard_enum_match_arm)]

use std::cell::RefCell;
use std::rc::Rc;

use warpspec_sema::evaluation::{
    AfterAssigned, Constructor, Entry, FunctionTarget, JavaOperator, Walk,
};
use warpspec_sema::hir::{Expr, ExprId, Lambda, LetGroup, LocalSlot, OpId, VarId};
use warpspec_sema::plan::ResolvedProgram;
use warpspec_value::canon::{CanonValue, CheckError, Decline, Name, Node, OpError, Tree, ops};
use warpspec_value::error::ResourceStop;
use warpspec_value::integer::{Division, power};

use super::domain::{Cover, INT_MAX, INT_MIN, Iv, Lazy, Val};
use crate::pipeline::types::EffectSummary;

/// Members a set the analysis builds one by one may have; a larger interval is kept as a set
/// known by its size, and any other larger set is a [`Halt::Gap`]
pub(crate) const MEMBER_LIMIT: usize = 4096;

/// Why the analysis stops without a result
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Halt {
    /// A construct or value the analysis does not follow exactly
    Gap { expr: ExprId, why: String },
    /// TLC's result depends on the Java class, heap order or lazy form of a value (Class C)
    Identity { expr: ExprId, why: String },
    /// An effect no compiled runtime performs, or whose order the input cannot fix
    Effect { expr: ExprId, why: String },
    /// A limit of the engine stopped a value the analysis builds, which TLC would build
    Resource { expr: ExprId, stop: ResourceStop },
}

/// A step of the analysis, or why it stops
pub(crate) type R<T> = Result<T, Halt>;

pub(crate) fn gap<T>(at: &Expr, why: impl Into<String>) -> R<T> {
    Err(Halt::Gap {
        expr: at.id(),
        why: why.into(),
    })
}

/// A value past what the analysis lists, such as a set of more than [`MEMBER_LIMIT`]
/// members: an engine limit, so it stops on a typed resource limit, never a missing feature
pub(crate) fn too_large<T>(at: &Expr, what: &'static str, size: usize) -> R<T> {
    Err(Halt::Resource {
        expr: at.id(),
        stop: ResourceStop::TooLarge {
            what,
            size: u64::try_from(size).unwrap_or(u64::MAX),
        },
    })
}

pub(crate) fn identity<T>(at: &Expr, why: impl Into<String>) -> R<T> {
    Err(Halt::Identity {
        expr: at.id(),
        why: why.into(),
    })
}

/// What one expression's evaluations may do, over every context the analysis reached it in
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    /// Some evaluation may stop with TLC's error
    pub may_fault: bool,
    /// The effects some evaluation may perform, before an error or a pruned guard included
    pub effects: EffectSummary,
}

impl Summary {
    /// Both summaries' behaviors
    pub fn join(self, o: Summary) -> Summary {
        Summary {
            may_fault: self.may_fault || o.may_fault,
            effects: self.effects.join(o.effects),
        }
    }
}

// ---- frames ----

/// What one local slot holds
#[derive(Clone)]
pub(crate) enum Binding<'p> {
    /// A bound variable's value, computed when it was bound
    Val(Val),
    /// An operator argument, evaluated where it is used, in its caller's frames and the
    /// state of the use
    Deferred { e: &'p Expr, env: Env<'p> },
    /// Definition `idx` of the LET group whose frame holds this slot
    Def { group: &'p LetGroup, idx: usize },
    /// An operator handed to an operator parameter
    Op(Closure<'p>),
}

/// An operator a parameter is bound to
#[derive(Clone)]
pub(crate) enum Closure<'p> {
    Global(OpId),
    Lambda(&'p Lambda, Env<'p>),
    /// Definition `idx` of a LET group, whose frame is `frame`
    Def {
        group: &'p LetGroup,
        idx: usize,
        frame: Env<'p>,
    },
}

/// What a zero-argument LET definition evaluated to in its frame, kept so every use reads
/// the one value TLC computes
#[derive(Clone)]
pub(crate) enum Memo {
    Ret(Val, EffectSummary, SetForm),
    Fault(ExprId, EffectSummary),
}

struct Frame<'p> {
    slots: Vec<Binding<'p>>,
    parent: Env<'p>,
    memo: RefCell<Vec<Option<Rc<Vec<Memo>>>>>,
}

/// The local frames, innermost first
#[derive(Clone, Default)]
pub(crate) struct Env<'p>(Option<Rc<Frame<'p>>>);

impl<'p> Env<'p> {
    /// These frames with one more holding `slots`
    pub fn push(&self, slots: Vec<Binding<'p>>) -> Env<'p> {
        let n = slots.len();
        Env(Some(Rc::new(Frame {
            slots,
            parent: self.clone(),
            memo: RefCell::new(vec![None; n]),
        })))
    }

    /// What slot `s` holds, with the frames from the one holding it outwards
    pub fn lookup(&self, s: LocalSlot) -> Option<(Binding<'p>, Env<'p>)> {
        let mut at = self.clone();
        for _ in 0..s.depth {
            let parent = at.0.as_ref()?.parent.clone();
            at = parent;
        }
        let b = at.0.as_ref()?.slots.get(s.idx as usize)?.clone();
        Some((b, at))
    }

    /// The kept value of slot `idx` of the innermost frame
    pub fn memo(&self, idx: usize) -> Option<Rc<Vec<Memo>>> {
        self.0.as_ref()?.memo.borrow().get(idx).cloned().flatten()
    }

    /// Keeps the value of slot `idx` of the innermost frame
    pub fn keep(&self, idx: usize, m: Rc<Vec<Memo>>) {
        if let Some(f) = &self.0
            && let Some(slot) = f.memo.borrow_mut().get_mut(idx)
        {
            *slot = Some(m);
        }
    }
}

// ---- contexts ----

/// A state variable on one path
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    Unassigned,
    Assigned(Val),
}

/// Which variables an `x = e` or `x \in S` assigns
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// The unprimed variables, as `Init` assigns them
    Init,
    /// The primed variables, as `Next` assigns them
    Next,
    /// None: a value, invariant or constraint
    Neither,
}

/// Where an expression is evaluated on one path: its frames, the state its unprimed variables
/// read, the next state its primed ones read, what it assigns, and the effects the path has
/// performed
#[derive(Clone)]
pub(crate) struct Cx<'p> {
    pub env: Env<'p>,
    cur: Rc<Vec<Slot>>,
    next: Option<Rc<Vec<Slot>>>,
    target: Target,
    /// Whether the state read is a next state reached through a prime
    primed: bool,
    effects: EffectSummary,
}

impl<'p> Cx<'p> {
    /// Evaluating `Init`: no variable has a value yet
    pub fn init(nvars: usize) -> Self {
        Cx {
            env: Env::default(),
            cur: Rc::new(vec![Slot::Unassigned; nvars]),
            next: None,
            target: Target::Init,
            primed: false,
            effects: EffectSummary::default(),
        }
    }

    /// Evaluating `Next` from the state `pre`
    pub fn next(pre: Vec<Val>) -> Self {
        let n = pre.len();
        Cx {
            env: Env::default(),
            cur: Rc::new(pre.into_iter().map(Slot::Assigned).collect()),
            next: Some(Rc::new(vec![Slot::Unassigned; n])),
            target: Target::Next,
            primed: false,
            effects: EffectSummary::default(),
        }
    }

    /// Evaluating a state predicate or value on the state `st`
    pub fn state(st: Vec<Val>) -> Self {
        Cx {
            env: Env::default(),
            cur: Rc::new(st.into_iter().map(Slot::Assigned).collect()),
            next: None,
            target: Target::Neither,
            primed: false,
            effects: EffectSummary::default(),
        }
    }

    /// Evaluating an action predicate on the step from `pre` to `post`
    pub fn step(pre: Vec<Val>, post: Vec<Val>) -> Self {
        Cx {
            env: Env::default(),
            cur: Rc::new(pre.into_iter().map(Slot::Assigned).collect()),
            next: Some(Rc::new(post.into_iter().map(Slot::Assigned).collect())),
            target: Target::Neither,
            primed: false,
            effects: EffectSummary::default(),
        }
    }

    /// The same path in other frames
    pub fn with_env(&self, env: Env<'p>) -> Self {
        Cx {
            env,
            ..self.clone()
        }
    }

    /// Select the action continuation from the actual slots on this path
    pub fn entry(&self, after: AfterAssigned) -> Entry {
        let (walk, slots) = match self.target {
            Target::Init => (Walk::Init, &self.cur),
            Target::Next => (Walk::Next(after), self.next.as_ref().expect("next slots")),
            Target::Neither => return Entry::Value,
        };
        walk.entry(slots, |s| matches!(s, Slot::Assigned(_)))
    }

    /// What `x = e` or `x' = e` assigns here
    pub fn target(&self) -> Target {
        self.target
    }

    /// The slot of `v` an assignment here would fill, if it is still empty
    pub fn unassigned_target(&self, v: VarId) -> bool {
        let slots = match self.target {
            Target::Init => Some(&self.cur),
            Target::Next => self.next.as_ref(),
            Target::Neither => None,
        };
        slots.is_some_and(|s| s.get(v.index()) == Some(&Slot::Unassigned))
    }

    /// The same path evaluating `e'`: the next state is the one read, nothing is assigned,
    /// and no further next state exists
    pub fn primed(&self, at: &Expr) -> R<Self> {
        match &self.next {
            Some(n) => Ok(Cx {
                env: self.env.clone(),
                cur: n.clone(),
                next: None,
                target: Target::Neither,
                primed: true,
                effects: self.effects,
            }),
            None => gap(at, "a prime where no next state is defined"),
        }
    }

    /// Whether evaluation here reads one fixed state pair, so a LET definition that reads
    /// no primed variable has one value wherever its frame is used
    pub fn fixed(&self) -> bool {
        self.target != Target::Init && !self.primed
    }

    /// The path's context with `inner`'s effects, after evaluating something in a derived
    /// context that changed nothing else
    pub fn after(&self, inner: &Cx<'p>) -> Self {
        Cx {
            effects: inner.effects,
            ..self.clone()
        }
    }

    /// The assigned state of `target`, or none where a variable is left unassigned
    pub fn assigned(&self) -> Option<Vec<Val>> {
        let slots = match self.target {
            Target::Init => &self.cur,
            Target::Next => self.next.as_ref()?,
            Target::Neither => return None,
        };
        slots
            .iter()
            .map(|s| match s {
                Slot::Assigned(v) => Some(v.clone()),
                Slot::Unassigned => None,
            })
            .collect()
    }

    fn effect(mut self, f: EffectSummary) -> Self {
        self.effects = self.effects.join(f);
        self
    }

    /// The path with no effects performed yet, and the effects it had performed, so a step's
    /// own effects are recorded apart from those before it
    pub fn split(self) -> (Self, EffectSummary) {
        let before = self.effects;
        (
            Cx {
                effects: EffectSummary::default(),
                ..self
            },
            before,
        )
    }
}

// ---- flows ----

/// Canonicalization alone cannot distinguish an enumeration from a lazy set such as SUBSET
#[derive(Clone, Copy)]
pub(crate) enum SetForm {
    Unknown,
    Reducible,
}

/// One way an evaluation step may end
enum Outcome<'p, T> {
    /// It succeeds with this value, on this path
    Return(T, Cx<'p>, SetForm),
    /// TLC stops with an error at this expression, after these effects
    Fault(ExprId, EffectSummary),
    /// An action's guard is false on this path, after these effects
    Prune(EffectSummary),
}

/// Every way an evaluation step may end
#[must_use]
pub(crate) struct Flow<'p, T>(Vec<Outcome<'p, T>>);

impl<'p, T> Flow<'p, T> {
    fn ret(v: T, cx: Cx<'p>) -> Self {
        Flow(vec![Outcome::Return(v, cx, SetForm::Unknown)])
    }

    fn fault(at: &Expr, cx: &Cx<'p>) -> Self {
        Flow(vec![Outcome::Fault(at.id(), cx.effects)])
    }

    fn empty() -> Self {
        Flow(Vec::new())
    }

    fn push(&mut self, o: Outcome<'p, T>) {
        self.0.push(o);
    }

    /// The outcomes of both
    pub fn union(mut self, o: Flow<'p, T>) -> Self {
        self.0.extend(o.0);
        self
    }

    /// How many outcomes the step has
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Continues every returning path with `f`; faults and pruned paths end as they are
    pub fn bind<U>(self, mut f: impl FnMut(T, Cx<'p>) -> R<Flow<'p, U>>) -> R<Flow<'p, U>> {
        let mut out = Flow::empty();
        for o in self.0 {
            match o {
                Outcome::Return(v, cx, _) => out.0.extend(f(v, cx)?.0),
                Outcome::Fault(e, fx) => out.push(Outcome::Fault(e, fx)),
                Outcome::Prune(fx) => out.push(Outcome::Prune(fx)),
            }
        }
        Ok(out)
    }

    /// What the step may do
    pub fn summary(&self) -> Summary {
        let mut s = Summary::default();
        for o in &self.0 {
            match o {
                Outcome::Return(_, cx, _) => s.effects = s.effects.join(cx.effects),
                Outcome::Fault(_, fx) => {
                    s.may_fault = true;
                    s.effects = s.effects.join(*fx);
                }
                Outcome::Prune(fx) => s.effects = s.effects.join(*fx),
            }
        }
        s
    }

    /// The step as it ends on a path that had performed `base` before it
    pub fn after(self, base: EffectSummary) -> Self {
        Flow(
            self.0
                .into_iter()
                .map(|o| match o {
                    Outcome::Return(v, cx, form) => Outcome::Return(v, cx.effect(base), form),
                    Outcome::Fault(e, fx) => Outcome::Fault(e, fx.join(base)),
                    Outcome::Prune(fx) => Outcome::Prune(fx.join(base)),
                })
                .collect(),
        )
    }

    /// The same outcomes, each success carrying `f` of its value
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Flow<'p, U> {
        Flow(
            self.0
                .into_iter()
                .map(|o| match o {
                    Outcome::Return(v, cx, _) => Outcome::Return(f(v), cx, SetForm::Unknown),
                    Outcome::Fault(e, fx) => Outcome::Fault(e, fx),
                    Outcome::Prune(fx) => Outcome::Prune(fx),
                })
                .collect(),
        )
    }

    /// The same outcomes, each successful path continuing in the frames `env`, as a step
    /// evaluated in other frames (an argument, a definition's body) returns to its caller's
    pub fn rescope(self, env: &Env<'p>) -> Self {
        Flow(
            self.0
                .into_iter()
                .map(|o| match o {
                    Outcome::Return(v, cx, form) => {
                        Outcome::Return(v, cx.with_env(env.clone()), form)
                    }
                    Outcome::Fault(e, fx) => Outcome::Fault(e, fx),
                    Outcome::Prune(fx) => Outcome::Prune(fx),
                })
                .collect(),
        )
    }

    /// The outcomes of a value read in the next state, each successful path continuing on
    /// `outer` with the effects it performed
    pub fn unprime(self, outer: &Cx<'p>) -> Self {
        Flow(
            self.0
                .into_iter()
                .map(|o| match o {
                    Outcome::Return(v, cx, form) => Outcome::Return(v, outer.after(&cx), form),
                    Outcome::Fault(e, fx) => Outcome::Fault(e, fx),
                    Outcome::Prune(fx) => Outcome::Prune(fx),
                })
                .collect(),
        )
    }

    /// The successful paths, for a caller that has taken the step's summary
    pub fn returns(self) -> impl Iterator<Item = (T, Cx<'p>)> {
        self.0.into_iter().filter_map(|o| match o {
            Outcome::Return(v, cx, _) => Some((v, cx)),
            Outcome::Fault(..) | Outcome::Prune(_) => None,
        })
    }
}

impl<'p> Flow<'p, Val> {
    /// The largest bounded result a sequence expression can produce
    pub fn sequence_room(&self) -> u32 {
        self.0
            .iter()
            .filter_map(|o| match o {
                Outcome::Return(v, ..) => v.sequence_room(),
                Outcome::Fault(..) | Outcome::Prune(_) => None,
            })
            .max()
            .unwrap_or_default()
    }

    /// Every successful path supplies a set TLC materializes outside KeepLazy
    pub fn builds_entries(&self) -> bool {
        Constructor::of(
            false,
            self.0.iter().filter_map(|o| match o {
                Outcome::Return(_, _, form) => Some(matches!(form, SetForm::Reducible)),
                Outcome::Fault(..) | Outcome::Prune(_) => None,
            }),
        )
        .builds(FunctionTarget::Reduce)
    }

    /// Only producers of TLC enumerations and intervals can supply this evidence
    fn reducible(mut self) -> Self {
        for outcome in &mut self.0 {
            if let Outcome::Return(_, _, form) = outcome {
                *form = SetForm::Reducible;
            }
        }
        self
    }

    /// A target can be built only if every returning path proves the same reduction
    pub fn constructor_domain(self, at: &Expr, target: FunctionTarget) -> R<Self> {
        for outcome in &self.0 {
            if let Outcome::Return(v, _, form) = outcome {
                let reducible = match form {
                    SetForm::Reducible => true,
                    SetForm::Unknown if matches!(v, Val::Lazy(_)) => false,
                    SetForm::Unknown => return gap(at, "an unknown constructor domain form"),
                };
                if !Constructor::of(false, [reducible]).builds(target) {
                    return gap(at, "a target with an unbuilt or unproven constructor");
                }
            }
        }
        Ok(self)
    }

    /// Tool checks the target before evaluating any key
    pub fn built_function(self, at: &Expr) -> R<Self> {
        let mut proven = false;
        for outcome in &self.0 {
            if let Outcome::Return(f, ..) = outcome {
                if !matches!(f, Val::Seq { .. })
                    && !matches!(f, Val::Canon(v) if matches!(v.node(), Node::Seq(_) | Node::Fun(_) | Node::Rec(_)))
                {
                    return gap(at, "an application without a proven function value");
                }
                proven = true;
            }
        }
        if !proven {
            return gap(at, "a target with no proven value");
        }
        Ok(self)
    }

    /// The step's outcomes as they would replay from a kept LET value
    pub fn memo(&self) -> Vec<Memo> {
        self.0
            .iter()
            .filter_map(|o| match o {
                Outcome::Return(v, cx, form) => Some(Memo::Ret(v.clone(), cx.effects, *form)),
                Outcome::Fault(e, fx) => Some(Memo::Fault(*e, *fx)),
                Outcome::Prune(_) => None,
            })
            .collect()
    }

    /// A kept LET value read on the path `cx`
    pub fn replay(memo: &[Memo], cx: &Cx<'p>) -> Self {
        Flow(
            memo.iter()
                .map(|m| match m {
                    Memo::Ret(v, fx, form) => {
                        Outcome::Return(v.clone(), cx.clone().effect(*fx), *form)
                    }
                    Memo::Fault(e, fx) => Outcome::Fault(*e, fx.join(cx.effects)),
                })
                .collect(),
        )
    }
}

impl<'p> Flow<'p, ()> {
    /// The states the paths through an action assign in full; TLC stops with an error at
    /// `at` where a path leaves a variable unassigned
    pub fn complete(self, at: &Expr) -> Flow<'p, Vec<Val>> {
        let mut out = Flow::empty();
        for o in self.0 {
            match o {
                Outcome::Return((), cx, _) => match cx.assigned() {
                    Some(st) => out.push(Outcome::Return(st, cx, SetForm::Unknown)),
                    None => out.push(Outcome::Fault(at.id(), cx.effects)),
                },
                Outcome::Fault(e, fx) => out.push(Outcome::Fault(e, fx)),
                Outcome::Prune(fx) => out.push(Outcome::Prune(fx)),
            }
        }
        out
    }
}

// ---- witnesses ----

/// A value proven to be `TRUE` or `FALSE`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BooleanResult(bool);

impl BooleanResult {
    pub fn holds(self) -> bool {
        self.0
    }
}

/// The members of a finite canonical set, in TLC's normalized order (the canonical order of
/// the startup tree, whose names are ranked as TLC interned them)
pub(crate) struct NormalizedMembers(Vec<CanonValue>);

impl NormalizedMembers {
    pub fn members(&self) -> &[CanonValue] {
        &self.0
    }
}

/// A value proven to be a sequence (never a string)
pub(crate) enum AsSequence {
    Exact(Vec<CanonValue>),
    Abstract { len: Iv, elem: Option<Rc<Cover>> },
}

/// An operator of arity `N` that is a definition TLC applies, not a literal it resolved the
/// definition to
pub(crate) struct Callable<'p, const N: usize>(Closure<'p>);

impl<'p, const N: usize> Callable<'p, N> {
    pub fn closure(&self) -> &Closure<'p> {
        &self.0
    }
}

/// An operator argument as TLC hands it to a Java method
pub(crate) enum Operand<'p, const N: usize> {
    /// A definition the method may apply
    Applicable(Callable<'p, N>),
    /// A definition TLC resolved to its literal value, which the method refuses only where it
    /// would apply it
    Literal,
}

/// A value TLC prints as its canonical text, whatever Java class holds it
pub(crate) struct Renderable(Val);

// ---- primitives ----

/// The integer operators of the Naturals and Integers modules
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
}

/// The integer comparisons
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntCmp {
    Lt,
    Gt,
    Le,
    Ge,
}

/// The set operators the analysis builds canonically
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetOp {
    Union,
    Intersect,
    Minus,
}

/// The primitives, over the startup tree and the program they read
pub(crate) struct Kit<'a> {
    pub tree: &'a Tree,
    pub program: &'a ResolvedProgram,
}

/// Why a lazily built value with an operand of the wrong kind halts the analysis
const LAZY_OPERAND: &str = "a value TLC builds lazily from an operand of another kind, whose \
                            error TLC raises only where the value is used";

/// How a canonical operator's error reads: TLC's error is a fault on the path, a decline is
/// identity sensitivity or a gap
enum Failed {
    Fault,
    Halt(Halt),
}

fn decline(at: &Expr, d: Decline) -> Halt {
    let why = d.to_string();
    match d {
        Decline::Incomparable { .. } | Decline::Mixed { .. } | Decline::Identity(_) => {
            Halt::Identity { expr: at.id(), why }
        }
        Decline::Layout(_) | Decline::NameOrder(_) | Decline::Refused(_) => {
            Halt::Gap { expr: at.id(), why }
        }
    }
}

fn op_failed(at: &Expr, e: OpError) -> Failed {
    match e {
        OpError::Tlc(_) => Failed::Fault,
        OpError::Decline(d) => Failed::Halt(decline(at, d)),
        OpError::Stop(stop) => Failed::Halt(Halt::Resource {
            expr: at.id(),
            stop,
        }),
    }
}

fn check_failed(at: &Expr, e: CheckError) -> Failed {
    match e {
        CheckError::Tlc(_) => Failed::Fault,
        CheckError::Decline(d) => Failed::Halt(decline(at, d)),
    }
}

fn i32_of(i: i64) -> Option<i32> {
    i32::try_from(i).ok()
}

/// The kind of a canonical value, as TLC's Java classes tell kinds apart
#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueKind {
    Bool,
    Int,
    Str,
    Model,
    Set,
    Seq,
    Rec,
    Fun,
}

fn kind_of(v: &CanonValue) -> ValueKind {
    match v.node() {
        Node::Bool(_) => ValueKind::Bool,
        Node::Int(_) => ValueKind::Int,
        Node::Str(_) => ValueKind::Str,
        Node::Model(_) => ValueKind::Model,
        Node::Set(_) => ValueKind::Set,
        Node::Seq(_) => ValueKind::Seq,
        Node::Rec(_) => ValueKind::Rec,
        Node::Fun(_) => ValueKind::Fun,
    }
}

impl<'a> Kit<'a> {
    /// The flow of a canonical operator's result on `cx`
    fn canon<'p>(&self, at: &Expr, r: Result<CanonValue, OpError>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match r {
            Ok(v) => Ok(Flow::ret(Val::Canon(v), cx)),
            Err(e) => match op_failed(at, e) {
                Failed::Fault => Ok(Flow::fault(at, &cx)),
                Failed::Halt(h) => Err(h),
            },
        }
    }

    /// The flow of a canonical operator whose value TLC builds lazily: TLC checks the
    /// operands only where the value is used, which the analysis does not follow, so the
    /// error is a gap and never a fault that would end paths TLC continues
    fn lazy_canon<'p>(
        &self,
        at: &Expr,
        r: Result<CanonValue, OpError>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        match r {
            Ok(v) => Ok(Flow::ret(Val::Canon(v), cx)),
            Err(e) => match op_failed(at, e) {
                Failed::Fault => gap(at, LAZY_OPERAND),
                Failed::Halt(h) => Err(h),
            },
        }
    }

    fn boolean<'p>(&self, b: bool, cx: Cx<'p>) -> Flow<'p, Val> {
        Flow::ret(Val::Canon(self.tree.bool(b)), cx)
    }

    /// `TRUE`, `FALSE` or both, as a comparison may come out
    fn either<'p>(&self, t: bool, f: bool, cx: Cx<'p>) -> Flow<'p, Val> {
        let mut out = Flow::empty();
        if t {
            out = out.union(self.boolean(true, cx.clone()));
        }
        if f {
            out = out.union(self.boolean(false, cx));
        }
        out
    }

    /// The integer `iv` holds where it holds one, else the interval
    fn int_val(&self, iv: Iv) -> Val {
        match iv.single().and_then(i32_of) {
            Some(i) => Val::Canon(self.tree.int(i)),
            None => Val::Int(iv),
        }
    }

    /// The integers a value may be, none for a value of another kind
    fn ints(v: &Val) -> Option<Iv> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Int(i) => Some(Iv::closed(i64::from(i), i64::from(i))),
                Node::Bool(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => None,
            },
            Val::Int(iv) => Some(*iv),
            Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => None,
        }
    }

    // ---- literals and startup values ----

    /// An integer literal
    pub fn int_lit<'p>(&self, at: &Expr, i: i64, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match i32_of(i) {
            Some(i) => Ok(Flow::ret(Val::Canon(self.tree.int(i)), cx)),
            None => gap(at, "an integer literal past TLC's 32 bits"),
        }
    }

    /// A Boolean literal
    pub fn bool_lit<'p>(&self, b: bool, cx: Cx<'p>) -> Flow<'p, Val> {
        self.boolean(b, cx)
    }

    /// The canonical string of `text`, which startup must have ranked
    fn string(&self, at: &Expr, text: &str) -> R<CanonValue> {
        let Some(name) = self.tree.names().get(text) else {
            return gap(
                at,
                format!("the string {text:?} has no rank in TLC's order"),
            );
        };
        self.tree.str(name).map_err(|d| decline(at, d))
    }

    /// The ranked name of a record field
    fn field_name(&self, at: &Expr, text: &str) -> R<Name> {
        match self.tree.names().get(text) {
            Some(n) => Ok(n),
            None => gap(at, format!("the field {text:?} has no rank in TLC's order")),
        }
    }

    /// A string literal
    pub fn str_lit<'p>(&self, at: &Expr, text: &str, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        Ok(Flow::ret(Val::Canon(self.string(at, text)?), cx))
    }

    /// A canonical value startup computed and admitted
    pub fn startup<'p>(&self, v: &CanonValue, cx: Cx<'p>) -> Flow<'p, Val> {
        let flow = Flow::ret(Val::Canon(v.clone()), cx);
        if matches!(v.node(), Node::Set(_)) {
            flow.reducible()
        } else {
            flow
        }
    }

    /// One of the infinite sets TLC holds unconverted
    pub fn lazy<'p>(&self, l: Lazy, cx: Cx<'p>) -> Flow<'p, Val> {
        Flow::ret(Val::Lazy(l), cx)
    }

    /// `BOOLEAN`
    pub fn booleans<'p>(&self, at: &Expr, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let s = ops::set(self.tree, vec![self.tree.bool(false), self.tree.bool(true)]);
        self.canon(at, s, cx).map(Flow::reducible)
    }

    /// The `EvalError` TLC raises wherever it evaluates the construct
    pub fn eval_error<'p>(&self, at: &Expr, cx: Cx<'p>) -> Flow<'p, Val> {
        Flow::fault(at, &cx)
    }

    /// A kept LET value or an evaluated slot read where `cx` is
    pub fn bound<'p>(&self, v: &Val, cx: Cx<'p>) -> Flow<'p, Val> {
        Flow::ret(v.clone(), cx)
    }

    // ---- state ----

    /// The unprimed variable `v`: TLC's error where `Init` reads it before assigning it
    pub fn read_var<'p>(&self, at: &Expr, v: VarId, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match cx.cur.get(v.index()) {
            Some(Slot::Assigned(x)) => Ok(Flow::ret(x.clone(), cx)),
            Some(Slot::Unassigned) => Ok(Flow::fault(at, &cx)),
            None => gap(at, "a variable outside the state"),
        }
    }

    /// The primed variable `v'`: TLC's error where the action reads it before assigning it
    pub fn read_primed<'p>(&self, at: &Expr, v: VarId, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let Some(next) = cx.next.clone() else {
            return gap(at, "a primed variable where no next state is defined");
        };
        match next.get(v.index()) {
            Some(Slot::Assigned(x)) => Ok(Flow::ret(x.clone(), cx)),
            Some(Slot::Unassigned) => Ok(Flow::fault(at, &cx)),
            None => gap(at, "a variable outside the state"),
        }
    }

    /// Assigns `v` the value `x` on the path, which must not have assigned it
    pub fn assign<'p>(&self, at: &Expr, v: VarId, x: Val, mut cx: Cx<'p>) -> R<Flow<'p, ()>> {
        if let Val::Lazy(_) = x {
            return gap(
                at,
                "a state assigned an infinite set, which TLC cannot fingerprint",
            );
        }
        let slots = match cx.target {
            Target::Init => &mut cx.cur,
            Target::Next => match cx.next.as_mut() {
                Some(n) => n,
                None => return gap(at, "an assignment where no next state is defined"),
            },
            Target::Neither => return gap(at, "an assignment outside an action"),
        };
        let slots = Rc::make_mut(slots);
        match slots.get_mut(v.index()) {
            Some(slot @ Slot::Unassigned) => *slot = Slot::Assigned(x),
            Some(Slot::Assigned(_)) | None => {
                return gap(at, "an assignment to a variable already assigned");
            }
        }
        Ok(Flow::ret((), cx))
    }

    /// An action's guard: the path continues where it holds and is pruned where it does not
    pub fn guard<'p>(&self, b: BooleanResult, cx: Cx<'p>) -> Flow<'p, ()> {
        match b.0 {
            true => Flow::ret((), cx),
            false => Flow(vec![Outcome::Prune(cx.effects)]),
        }
    }

    /// An action part that holds without assigning or testing anything
    pub fn pass<'p>(&self, cx: Cx<'p>) -> Flow<'p, ()> {
        Flow::ret((), cx)
    }

    /// An action `\E` over the empty set, where TLC's walk finds no successor
    pub fn no_choice<'p>(&self, cx: Cx<'p>) -> Flow<'p, ()> {
        Flow(vec![Outcome::Prune(cx.effects)])
    }

    /// TLC's error where a CASE has no true arm and no OTHER
    pub fn case_exhausted<'p, T>(&self, at: &Expr, cx: &Cx<'p>) -> Flow<'p, T> {
        Flow::fault(at, cx)
    }

    // ---- witnesses ----

    /// The Boolean `v` is: TLC's error where it is not one
    pub fn as_bool<'p>(&self, at: &Expr, v: &Val, cx: Cx<'p>) -> Flow<'p, BooleanResult> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Bool(b) => Flow::ret(BooleanResult(b), cx),
                Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => Flow::fault(at, &cx),
            },
            Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => Flow::fault(at, &cx),
        }
    }

    /// The members of `v` in TLC's normalized order: TLC's error where it is no set, and a gap
    /// where the analysis holds it only by its size or as an infinite set
    pub fn members<'p>(
        &self,
        at: &Expr,
        v: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Rc<NormalizedMembers>>> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Set(xs) => Ok(Flow::ret(Rc::new(NormalizedMembers(xs.to_vec())), cx)),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => Ok(Flow::fault(at, &cx)),
            },
            Val::Set { .. } => gap(at, "enumerating a set the analysis knows only by its size"),
            Val::Lazy(_) => gap(at, "enumerating an infinite set"),
            Val::Int(_) | Val::Seq { .. } => Ok(Flow::fault(at, &cx)),
        }
    }

    /// The members of the domain of a construct TLC builds lazily (a set filter, a function
    /// constructor): a gap where `v` is no set, an error TLC raises only where the construct
    /// is used
    pub fn lazy_members<'p>(
        &self,
        at: &Expr,
        v: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Rc<NormalizedMembers>>> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Set(_) => self.members(at, v, cx),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => gap(at, LAZY_OPERAND),
            },
            Val::Set { .. } | Val::Lazy(_) => self.members(at, v, cx),
            Val::Int(_) | Val::Seq { .. } => gap(at, LAZY_OPERAND),
        }
    }

    /// The sequence `v` is: a gap for a string, whose TLC length counts UTF-16 units no
    /// canonical sequence holds, and TLC's error for any other value that is no sequence
    pub fn as_seq<'p>(&self, at: &Expr, v: &Val, cx: Cx<'p>) -> R<Flow<'p, AsSequence>> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Seq(xs) => Ok(Flow::ret(AsSequence::Exact(xs.to_vec()), cx)),
                Node::Str(_) => gap(at, "a sequence operation on a string"),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Rec(_)
                | Node::Fun(_) => Ok(Flow::fault(at, &cx)),
            },
            Val::Seq { len, elem } => Ok(Flow::ret(
                AsSequence::Abstract {
                    len: *len,
                    elem: elem.clone(),
                },
                cx,
            )),
            Val::Int(_) | Val::Set { .. } | Val::Lazy(_) => Ok(Flow::fault(at, &cx)),
        }
    }

    /// The operator a method is about to apply, and TLC's error where it was handed a literal
    pub fn apply_operand<'p, const N: usize>(
        &self,
        at: &Expr,
        o: &Operand<'p, N>,
        cx: Cx<'p>,
    ) -> Flow<'p, Closure<'p>> {
        match o {
            Operand::Applicable(c) => Flow::ret(c.closure().clone(), cx),
            Operand::Literal => Flow::fault(at, &cx),
        }
    }

    /// `c` as TLC hands an operator argument of arity `N` to a method: a gap where its arity
    /// differs
    pub fn operand<'p, const N: usize>(&self, at: &Expr, c: Closure<'p>) -> R<Operand<'p, N>> {
        let (arity, literal) = match &c {
            Closure::Global(id) => {
                let op = &self.program.ops[*id];
                (op.params.len(), op.literal_body)
            }
            Closure::Lambda(l, _) => (l.params as usize, l.literal_body),
            Closure::Def { group, idx, .. } => {
                let d = &group.defs[*idx];
                (d.params.len(), d.literal_body)
            }
        };
        if arity != N {
            return gap(
                at,
                format!("an operator of arity {arity} where {N} is needed"),
            );
        }
        Ok(match JavaOperator::of(literal) {
            JavaOperator::Literal => Operand::Literal,
            JavaOperator::Callable => Operand::Applicable(Callable(c)),
        })
    }

    /// `v` as TLC prints it: only scalars print as their canonical text whatever Java class
    /// holds them; a set's, record's or function's text depends on how TLC built it
    pub fn renderable(&self, at: &Expr, v: &Val) -> R<Renderable> {
        let scalar = match v {
            Val::Canon(c) => match c.node() {
                Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Model(_) => true,
                Node::Set(_) | Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => false,
            },
            Val::Int(_) => true,
            Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => false,
        };
        match scalar {
            true => Ok(Renderable(v.clone())),
            false => identity(
                at,
                "shows a set, sequence, record or function, whose text TLC builds from its \
                 Java class",
            ),
        }
    }

    // ---- integers ----

    /// `a op b` on TLC's 32-bit integers: TLC's error for an operand of another kind, a zero
    /// divisor, a divisor of `%` below one, `0^0`, a negative exponent, or a result past 32
    /// bits; every result within them is a success
    pub fn arith<'p>(
        &self,
        at: &Expr,
        op: IntOp,
        a: &Val,
        b: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let (Some(x), Some(y)) = (Self::ints(a), Self::ints(b)) else {
            return Ok(Flow::fault(at, &cx));
        };
        if let (Some(i), Some(j)) = (x.single(), y.single()) {
            let r = match op {
                IntOp::Add => i.checked_add(j).filter(|r| (INT_MIN..=INT_MAX).contains(r)),
                IntOp::Sub => i.checked_sub(j).filter(|r| (INT_MIN..=INT_MAX).contains(r)),
                IntOp::Mul => i.checked_mul(j).filter(|r| (INT_MIN..=INT_MAX).contains(r)),
                IntOp::Div => Division::Quotient.eval(i, j).ok(),
                IntOp::Mod => Division::Modulo.eval(i, j).ok(),
                IntOp::Pow => power(i, j).ok(),
            };
            return Ok(match r.and_then(i32_of) {
                Some(r) => Flow::ret(Val::Canon(self.tree.int(r)), cx),
                None => Flow::fault(at, &cx),
            });
        }
        let wide = |v: i64| i128::from(v);
        let (smin, smax, klo, khi, mut fault) = match op {
            IntOp::Add => (
                wide(x.min()) + wide(y.min()),
                wide(x.max()) + wide(y.max()),
                wide(x.lo) + wide(y.lo),
                wide(x.hi) + wide(y.hi),
                false,
            ),
            IntOp::Sub => (
                wide(x.min()) - wide(y.max()),
                wide(x.max()) - wide(y.min()),
                wide(x.lo) - wide(y.hi),
                wide(x.hi) - wide(y.lo),
                false,
            ),
            IntOp::Mul => {
                let span = |p: [i128; 4]| (p.into_iter().min(), p.into_iter().max());
                let (smin, smax) = span([
                    wide(x.min()) * wide(y.min()),
                    wide(x.min()) * wide(y.max()),
                    wide(x.max()) * wide(y.min()),
                    wide(x.max()) * wide(y.max()),
                ]);
                let (klo, khi) = span([
                    wide(x.lo) * wide(y.lo),
                    wide(x.lo) * wide(y.hi),
                    wide(x.hi) * wide(y.lo),
                    wide(x.hi) * wide(y.hi),
                ]);
                let (Some(smin), Some(smax), Some(klo), Some(khi)) = (smin, smax, klo, khi) else {
                    return gap(at, "an empty product");
                };
                (smin, smax, klo, khi, false)
            }
            IntOp::Div => {
                let Some(d) = y.single() else {
                    return gap(at, "integer division by a divisor of several values");
                };
                if d == 0 {
                    return Ok(Flow::fault(at, &cx));
                }
                let q = |n: i64| wide(warpspec_value::integer::floor_quotient(n, d).unwrap_or(n));
                let (a1, a2) = (q(x.min()), q(x.max()));
                let (k1, k2) = (q(x.lo), q(x.hi));
                (a1.min(a2), a1.max(a2), k1.min(k2), k1.max(k2), false)
            }
            IntOp::Mod => {
                if y.max() <= 0 {
                    return Ok(Flow::fault(at, &cx));
                }
                // a divisor that may be below one is TLC's error on those paths
                let fault = y.min() <= 0;
                let top = wide(y.max()) - 1;
                match y.single() {
                    Some(d) if x.min() >= 0 && x.max() < d => {
                        (wide(x.min()), wide(x.max()), wide(x.lo), wide(x.hi), fault)
                    }
                    Some(_) | None => (0, top, 0, top, fault),
                }
            }
            IntOp::Pow => return gap(at, "a power of an operand of several values"),
        };
        let range = wide(INT_MIN)..=wide(INT_MAX);
        if !range.contains(&smin) || !range.contains(&smax) {
            fault = true;
        }
        let (lo, hi) = (smin.max(wide(INT_MIN)), smax.min(wide(INT_MAX)));
        let mut out = match fault {
            true => Flow::fault(at, &cx),
            false => Flow::empty(),
        };
        if lo <= hi {
            let clip = |v: i128| v.clamp(lo, hi) as i64;
            let (lo, hi) = (lo as i64, hi as i64);
            let (klo, khi) = (clip(klo), clip(khi));
            let iv = Iv {
                lo: klo,
                hi: khi,
                open_lo: lo < klo && (x.open_lo || x.open_hi || y.open_lo || y.open_hi),
                open_hi: hi > khi && (x.open_lo || x.open_hi || y.open_lo || y.open_hi),
            };
            // a closed result is exactly lo..hi
            let iv = match iv.open_lo || iv.open_hi {
                true => iv,
                false => Iv::closed(lo, hi),
            };
            out = out.union(Flow::ret(self.int_val(iv), cx));
        }
        Ok(out)
    }

    /// `-a`
    pub fn neg<'p>(&self, at: &Expr, a: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let zero = Val::Canon(self.tree.int(0));
        self.arith(at, IntOp::Sub, &zero, a, cx)
    }

    /// An integer comparison: TLC's error for an operand of another kind
    pub fn compare<'p>(
        &self,
        at: &Expr,
        op: IntCmp,
        a: &Val,
        b: &Val,
        cx: Cx<'p>,
    ) -> Flow<'p, Val> {
        let (Some(x), Some(y)) = (Self::ints(a), Self::ints(b)) else {
            return Flow::fault(at, &cx);
        };
        let (t, f) = match op {
            IntCmp::Lt => (x.min() < y.max(), x.max() >= y.min()),
            IntCmp::Le => (x.min() <= y.max(), x.max() > y.min()),
            IntCmp::Gt => (x.max() > y.min(), x.min() <= y.max()),
            IntCmp::Ge => (x.max() >= y.min(), x.min() < y.max()),
        };
        self.either(t, f, cx)
    }

    /// `a .. b`: a canonical set up to [`MEMBER_LIMIT`] members, else a set known by its size
    pub fn range<'p>(&self, at: &Expr, a: &Val, b: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let (Some(x), Some(y)) = (Self::ints(a), Self::ints(b)) else {
            return Ok(Flow::fault(at, &cx));
        };
        if let (Some(lo), Some(hi)) = (x.single(), y.single()) {
            let n = (i128::from(hi) - i128::from(lo) + 1).max(0);
            if n <= MEMBER_LIMIT as i128 {
                let members = (lo..=hi).filter_map(i32_of).map(|i| self.tree.int(i));
                return self
                    .canon(at, ops::set(self.tree, members.collect()), cx)
                    .map(Flow::reducible);
            }
            let card = i64::try_from(n).unwrap_or(i64::MAX);
            return Ok(Flow::ret(
                Val::Set {
                    card: Iv::closed(card, card),
                    elem: Some(Rc::new(Cover::Int(Iv::closed(lo, hi)))),
                },
                cx,
            ));
        }
        let lo = x.min();
        let hi = y.max();
        let most = (i128::from(hi) - i128::from(lo) + 1).max(0);
        let least = (i128::from(y.min()) - i128::from(x.max()) + 1).max(0);
        let card = Iv {
            lo: i64::try_from(least).unwrap_or(i64::MAX),
            hi: i64::try_from(most).unwrap_or(i64::MAX),
            open_lo: false,
            open_hi: false,
        };
        let elem = (lo <= hi).then(|| Rc::new(Cover::Int(Iv::closed(lo, hi))));
        Ok(Flow::ret(Val::Set { card, elem }, cx))
    }

    // ---- equality and membership ----

    /// Whether the canonical value `v` is comparable with every value `c` covers, by TLC's
    /// order: a gap where the cover holds kinds the analysis cannot pair
    fn comparable_with(&self, at: &Expr, c: &Cover, v: &CanonValue) -> R<()> {
        let check = |u: &CanonValue| match self.tree.cmp(u, v) {
            Ok(_) => Ok(()),
            Err(e) => match check_failed(at, e) {
                // a clash of kinds TLC raises is no pairing the abstract transfer proves
                Failed::Fault => gap(at, "compares a value with one of another kind"),
                Failed::Halt(h) => Err(h),
            },
        };
        match c {
            Cover::Exact(us) => us.iter().try_for_each(check),
            Cover::Int(_) => match v.node() {
                Node::Int(_) => Ok(()),
                Node::Bool(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => gap(at, "compares an integer with another kind"),
            },
            // TLC compares a set with a set and a sequence with a sequence; a set against a
            // tuple is its error, which the abstract transfers do not pair
            Cover::Seq { elem, .. } => {
                let parts = match v.node() {
                    Node::Seq(xs) => xs,
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Model(_)
                    | Node::Set(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => {
                        return gap(at, "compares a sequence with another kind");
                    }
                };
                match elem {
                    Some(e) => parts
                        .iter()
                        .try_for_each(|p| self.comparable_with(at, e, p)),
                    None => Ok(()),
                }
            }
            Cover::Set { elem, .. } => {
                let parts = match v.node() {
                    Node::Set(xs) => xs,
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Model(_)
                    | Node::Seq(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => {
                        return gap(at, "compares a set with another kind");
                    }
                };
                match elem {
                    Some(e) => parts
                        .iter()
                        .try_for_each(|p| self.comparable_with(at, e, p)),
                    None => Ok(()),
                }
            }
        }
    }

    /// Whether two covers are comparable, by the kinds the abstract transfers pair
    fn covers_comparable(&self, at: &Expr, a: &Cover, b: &Cover) -> R<()> {
        match (a, b) {
            (Cover::Exact(us), other) | (other, Cover::Exact(us)) => us
                .iter()
                .try_for_each(|u| self.comparable_with(at, other, u)),
            (Cover::Int(_), Cover::Int(_)) => Ok(()),
            (Cover::Seq { elem: x, .. }, Cover::Seq { elem: y, .. })
            | (Cover::Set { elem: x, .. }, Cover::Set { elem: y, .. }) => match (x, y) {
                (Some(x), Some(y)) => self.covers_comparable(at, x, y),
                (Some(_), None) | (None, Some(_)) | (None, None) => Ok(()),
            },
            (Cover::Int(_) | Cover::Seq { .. } | Cover::Set { .. }, _) => {
                gap(at, "compares values of kinds the analysis cannot pair")
            }
        }
    }

    fn cover_of(at: &Expr, v: &Val) -> R<Cover> {
        Cover::of_val(v).map_err(|l| Halt::Gap {
            expr: at.id(),
            why: l.0,
        })
    }

    /// `a = b` by TLC's equality: TLC's error where it raises one, and identity sensitivity
    /// where the answer depends on how TLC holds the values
    pub fn equal<'p>(&self, at: &Expr, a: &Val, b: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match (a, b) {
            (Val::Canon(x), Val::Canon(y)) => match self.tree.eq(x, y) {
                Ok(t) => Ok(self.boolean(t, cx)),
                Err(e) => match check_failed(at, e) {
                    Failed::Fault => Ok(Flow::fault(at, &cx)),
                    Failed::Halt(h) => Err(h),
                },
            },
            (Val::Lazy(_), _) | (_, Val::Lazy(_)) => identity(
                at,
                "compares a set TLC holds unconverted, whose conversion may fail",
            ),
            (x, y) => {
                let (cx_, cy) = (Self::cover_of(at, x)?, Self::cover_of(at, y)?);
                self.covers_comparable(at, &cx_, &cy)?;
                // equal only where both may be one value
                let t = match (Self::ints(x), Self::ints(y)) {
                    (Some(p), Some(q)) => p.max() >= q.min() && q.max() >= p.min(),
                    (Some(_), None) | (None, Some(_)) | (None, None) => true,
                };
                Ok(self.either(t, true, cx))
            }
        }
    }

    /// `x \in s`
    pub fn member<'p>(&self, at: &Expr, x: &Val, s: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match s {
            Val::Canon(set) => {
                let members = match set.node() {
                    Node::Set(ms) => ms,
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Model(_)
                    | Node::Seq(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => return Ok(Flow::fault(at, &cx)),
                };
                match x {
                    Val::Canon(v) => match ops::mem::<_, OpError>(self.tree, v, set) {
                        Ok(t) => Ok(self.boolean(t, cx)),
                        Err(e) => match op_failed(at, e) {
                            Failed::Fault => Ok(Flow::fault(at, &cx)),
                            Failed::Halt(h) => Err(h),
                        },
                    },
                    Val::Int(iv) => {
                        self.comparable_with(
                            at,
                            &Cover::Exact(members.to_vec()),
                            &self.tree.int(0),
                        )?;
                        let inside = members
                            .iter()
                            .filter(|m| match m.node() {
                                Node::Int(i) => (iv.min()..=iv.max()).contains(&i64::from(i)),
                                Node::Bool(_)
                                | Node::Str(_)
                                | Node::Model(_)
                                | Node::Set(_)
                                | Node::Seq(_)
                                | Node::Rec(_)
                                | Node::Fun(_) => false,
                            })
                            .count();
                        let span = i128::from(iv.max()) - i128::from(iv.min()) + 1;
                        Ok(self.either(inside > 0, (inside as i128) < span, cx))
                    }
                    Val::Seq { .. } | Val::Set { .. } => {
                        let c = Self::cover_of(at, x)?;
                        for m in members {
                            self.comparable_with(at, &c, m)?;
                        }
                        Ok(self.either(!members.is_empty(), true, cx))
                    }
                    Val::Lazy(_) => identity(at, "tests membership of a set TLC holds unconverted"),
                }
            }
            Val::Set { elem, .. } => {
                let c = Self::cover_of(at, x)?;
                if let Some(e) = elem {
                    self.covers_comparable(at, &c, e)?;
                }
                Ok(self.either(elem.is_some(), true, cx))
            }
            Val::Lazy(l) => self.lazy_member(at, x, l, cx),
            Val::Int(_) | Val::Seq { .. } => Ok(Flow::fault(at, &cx)),
        }
    }

    /// Short-circuiting conjunction of `member(x_i, s_i)` in order, matching TLC's
    /// left-to-right membership tests for compound lazy sets
    fn all_members<'p>(
        &self,
        at: &Expr,
        pairs: impl IntoIterator<Item = (Val, Val)>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let mut flow = self.boolean(true, cx);
        for (x, s) in pairs {
            flow = flow.bind(|acc, c| {
                self.as_bool(at, &acc, c).bind(|b, c| {
                    if !b.holds() {
                        Ok(self.boolean(false, c))
                    } else {
                        self.member(at, &x, &s, c)
                    }
                })
            })?;
        }
        Ok(flow)
    }

    fn require_set_operand(&self, at: &Expr, v: &Val) -> R<()> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Set(_) => Ok(()),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => gap(at, LAZY_OPERAND),
            },
            Val::Set { .. } | Val::Lazy(_) => Ok(()),
            Val::Int(_) | Val::Seq { .. } => gap(at, LAZY_OPERAND),
        }
    }

    /// `SUBSET S` evaluated for membership without enumerating subsets
    pub fn lazy_subset<'p>(&self, at: &Expr, s: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        self.require_set_operand(at, s)?;
        Ok(Flow::ret(Val::Lazy(Lazy::Subset(Box::new(s.clone()))), cx))
    }

    /// `[S -> T]` evaluated for membership without enumerating all functions
    pub fn lazy_func_set<'p>(&self, at: &Expr, s: &Val, t: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let Val::Canon(sv) = s else {
            return gap(at, "a set of functions over sets not held exactly");
        };
        if !matches!(sv.node(), Node::Set(_)) {
            return gap(at, LAZY_OPERAND);
        }
        self.require_set_operand(at, t)?;
        Ok(Flow::ret(
            Val::Lazy(Lazy::FuncSet {
                dom: sv.clone(),
                rng: Box::new(t.clone()),
            }),
            cx,
        ))
    }

    /// `[a : S, b : T, ...]` evaluated for membership without enumerating all records
    pub fn lazy_record_set<'p>(
        &self,
        at: &Expr,
        fields: Vec<(&str, Val)>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let mut out = Vec::with_capacity(fields.len());
        for (name, s) in fields {
            self.require_set_operand(at, &s)?;
            out.push((self.field_name(at, name)?, s));
        }
        Ok(Flow::ret(Val::Lazy(Lazy::RecordSet(out)), cx))
    }

    /// `S \X T \X ...` evaluated for membership without enumerating all tuples
    pub fn lazy_product<'p>(&self, at: &Expr, sets: Vec<Val>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        for s in &sets {
            self.require_set_operand(at, s)?;
        }
        Ok(Flow::ret(Val::Lazy(Lazy::Product(sets)), cx))
    }

    /// Membership in a set TLC tests without enumerating (`Nat`, `Int`, `STRING`, `Seq(S)`,
    /// `SUBSET S`, `[D -> R]`, `[a : S, ...]`, `S \X T`)
    fn lazy_member<'p>(&self, at: &Expr, x: &Val, l: &Lazy, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        if matches!(x, Val::Lazy(_)) {
            return identity(at, "tests membership of a set TLC holds unconverted");
        }
        match l {
            Lazy::Nat | Lazy::Int | Lazy::Strings => match (l, x) {
                (Lazy::Nat, Val::Int(iv)) => Ok(self.either(iv.max() >= 0, iv.min() < 0, cx)),
                (Lazy::Int, Val::Int(_)) => Ok(self.boolean(true, cx)),
                (Lazy::Nat | Lazy::Int | Lazy::Strings, Val::Seq { .. } | Val::Set { .. })
                | (Lazy::Strings, Val::Int(_)) => Ok(Flow::fault(at, &cx)),
                (_, Val::Canon(v)) => match (l, v.node()) {
                    (Lazy::Nat, Node::Int(i)) => Ok(self.boolean(i >= 0, cx)),
                    (Lazy::Int, Node::Int(_)) | (Lazy::Strings, Node::Str(_)) => {
                        Ok(self.boolean(true, cx))
                    }
                    (_, Node::Model(_)) => {
                        gap(at, "membership of a model value in an infinite set")
                    }
                    (
                        Lazy::Nat | Lazy::Int | Lazy::Strings,
                        Node::Bool(_)
                        | Node::Int(_)
                        | Node::Str(_)
                        | Node::Set(_)
                        | Node::Seq(_)
                        | Node::Rec(_)
                        | Node::Fun(_),
                    ) => Ok(Flow::fault(at, &cx)),
                    (
                        Lazy::SeqOf(_)
                        | Lazy::Subset(_)
                        | Lazy::FuncSet { .. }
                        | Lazy::RecordSet(_)
                        | Lazy::Product(_),
                        _,
                    ) => unreachable!(),
                },
                (_, Val::Lazy(_)) => unreachable!(),
                (
                    Lazy::SeqOf(_)
                    | Lazy::Subset(_)
                    | Lazy::FuncSet { .. }
                    | Lazy::RecordSet(_)
                    | Lazy::Product(_),
                    _,
                ) => unreachable!(),
            },
            Lazy::SeqOf(s) => match x {
                Val::Seq { elem, .. } => {
                    if let Some(e) = elem
                        && let Val::Canon(c) = s.as_ref()
                        && let Node::Set(ms) = c.node()
                    {
                        for m in ms {
                            self.comparable_with(at, e, m)?;
                        }
                    }
                    Ok(self.either(true, true, cx))
                }
                Val::Int(_) | Val::Set { .. } => Ok(Flow::fault(at, &cx)),
                Val::Canon(v) => match v.node() {
                    Node::Model(_) => gap(at, "membership of a model value in an infinite set"),
                    Node::Str(_) => gap(at, "membership of a string in a set of sequences"),
                    Node::Seq(xs) => self.all_members(
                        at,
                        xs.iter().map(|e| (Val::Canon(e.clone()), (**s).clone())),
                        cx,
                    ),
                    Node::Bool(_) | Node::Int(_) | Node::Set(_) | Node::Rec(_) | Node::Fun(_) => {
                        Ok(Flow::fault(at, &cx))
                    }
                },
                Val::Lazy(_) => unreachable!(),
            },
            Lazy::Subset(base) => match x {
                Val::Set { elem, .. } => {
                    let Some(e) = elem else {
                        return Ok(self.boolean(true, cx));
                    };
                    if let Val::Canon(c) = base.as_ref()
                        && let Node::Set(ms) = c.node()
                    {
                        for m in ms {
                            self.comparable_with(at, e, m)?;
                        }
                    }
                    Ok(self.either(true, true, cx))
                }
                Val::Int(_) | Val::Seq { .. } => Ok(Flow::fault(at, &cx)),
                Val::Canon(v) => match v.node() {
                    Node::Model(_) => gap(at, "membership of a model value in a powerset"),
                    Node::Set(xs) => self.all_members(
                        at,
                        xs.iter().map(|e| (Val::Canon(e.clone()), (**base).clone())),
                        cx,
                    ),
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Seq(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => Ok(Flow::fault(at, &cx)),
                },
                Val::Lazy(_) => unreachable!(),
            },
            Lazy::FuncSet { dom, rng } => match x {
                Val::Int(_) | Val::Set { .. } => Ok(self.boolean(false, cx)),
                Val::Seq { len, elem } => {
                    let Node::Set(keys) = dom.node() else {
                        return gap(at, LAZY_OPERAND);
                    };
                    let is_seq_dom = keys.iter().enumerate().all(
                        |(i, k)| matches!(k.node(), Node::Int(n) if i64::from(n) == (i as i64) + 1),
                    );
                    let n = keys.len() as i64;
                    if !is_seq_dom || n < len.min() || n > len.max() {
                        return Ok(self.boolean(false, cx));
                    }
                    if n == 0 {
                        return Ok(self.either(true, len.max() > 0, cx));
                    }
                    if let Some(e) = elem
                        && let Val::Canon(c) = rng.as_ref()
                        && let Node::Set(ms) = c.node()
                    {
                        for m in ms {
                            self.comparable_with(at, e, m)?;
                        }
                    }
                    Ok(self.either(true, true, cx))
                }
                Val::Canon(v) => match v.node() {
                    Node::Model(_) => gap(at, "membership of a model value in a function set"),
                    Node::Str(_) => gap(at, "membership of a string in a function set"),
                    Node::Bool(_) | Node::Int(_) | Node::Set(_) => Ok(self.boolean(false, cx)),
                    Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => {
                        let have = match ops::domain::<_, OpError>(self.tree, v) {
                            Ok(d) => d,
                            Err(err) => match op_failed(at, err) {
                                Failed::Fault => return Ok(Flow::fault(at, &cx)),
                                Failed::Halt(h) => return Err(h),
                            },
                        };
                        match self.tree.eq(&have, dom) {
                            Ok(false) => return Ok(self.boolean(false, cx)),
                            Ok(true) => {}
                            Err(err) => match check_failed(at, err) {
                                Failed::Fault => return Ok(Flow::fault(at, &cx)),
                                Failed::Halt(h) => return Err(h),
                            },
                        }
                        let Node::Set(keys) = dom.node() else {
                            return gap(at, LAZY_OPERAND);
                        };
                        let mut pairs = Vec::with_capacity(keys.len());
                        for k in keys {
                            let val = match ops::apply::<_, OpError>(self.tree, v, k) {
                                Ok(val) => val,
                                Err(err) => match op_failed(at, err) {
                                    Failed::Fault => return Ok(Flow::fault(at, &cx)),
                                    Failed::Halt(h) => return Err(h),
                                },
                            };
                            pairs.push((Val::Canon(val), (**rng).clone()));
                        }
                        self.all_members(at, pairs, cx)
                    }
                },
                Val::Lazy(_) => unreachable!(),
            },
            Lazy::RecordSet(fs) => match x {
                Val::Int(_) | Val::Set { .. } | Val::Seq { .. } => Ok(self.boolean(false, cx)),
                Val::Canon(v) => match v.node() {
                    Node::Model(_) => gap(at, "membership of a model value in a record set"),
                    Node::Seq([]) => gap(at, "record-set membership of an empty sequence"),
                    Node::Fun(_) => gap(at, "record-set membership without a known record form"),
                    Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Set(_) | Node::Seq(_) => {
                        Ok(self.boolean(false, cx))
                    }
                    Node::Rec(kvs) => {
                        if kvs.len() != fs.len() {
                            return Ok(self.boolean(false, cx));
                        }
                        let mut pairs = Vec::with_capacity(fs.len());
                        for (name, set) in fs {
                            let Some((_, val)) = kvs.iter().find(|(n, _)| n == name) else {
                                return Ok(self.boolean(false, cx));
                            };
                            pairs.push((Val::Canon(val.clone()), set.clone()));
                        }
                        self.all_members(at, pairs, cx)
                    }
                },
                Val::Lazy(_) => unreachable!(),
            },
            Lazy::Product(factors) => match x {
                Val::Int(_) | Val::Set { .. } => Ok(self.boolean(false, cx)),
                Val::Seq { len, elem } => {
                    let n = factors.len() as i64;
                    if n < len.min() || n > len.max() {
                        return Ok(self.boolean(false, cx));
                    }
                    if let Some(e) = elem {
                        for fac in factors {
                            if let Val::Canon(c) = fac
                                && let Node::Set(ms) = c.node()
                            {
                                for m in ms {
                                    self.comparable_with(at, e, m)?;
                                }
                            }
                        }
                    }
                    Ok(self.either(true, true, cx))
                }
                Val::Canon(v) => match v.node() {
                    Node::Model(_) => gap(at, "membership of a model value in a product"),
                    Node::Seq(xs) => {
                        if xs.len() != factors.len() {
                            return Ok(self.boolean(false, cx));
                        }
                        let pairs = xs
                            .iter()
                            .zip(factors.iter())
                            .map(|(e, f)| (Val::Canon(e.clone()), f.clone()));
                        self.all_members(at, pairs, cx)
                    }
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Set(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => Ok(self.boolean(false, cx)),
                },
                Val::Lazy(_) => unreachable!(),
            },
        }
    }

    // ---- sets ----

    /// `{a, b, ...}`: canonical where every element is; TLC's sort of the members must be
    /// proven to compare them
    pub fn set_enum<'p>(&self, at: &Expr, xs: Vec<Val>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut canon = Vec::with_capacity(xs.len());
        for x in &xs {
            match x {
                Val::Canon(c) => canon.push(c.clone()),
                Val::Int(_) | Val::Seq { .. } | Val::Set { .. } => {
                    return self.abstract_set(at, &xs, cx);
                }
                Val::Lazy(_) => {
                    return identity(at, "a set holding a set TLC holds unconverted");
                }
            }
        }
        self.canon(at, ops::set(self.tree, canon), cx)
            .map(Flow::reducible)
    }

    /// A set of some abstract members, known by its size
    fn abstract_set<'p>(&self, at: &Expr, xs: &[Val], cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut elem: Option<Cover> = None;
        for x in xs {
            let c = Self::cover_of(at, x)?;
            if let Some(e) = &elem {
                self.covers_comparable(at, e, &c)?;
            }
            elem = Some(match elem {
                Some(e) => e.join(&c).map_err(|l| Halt::Gap {
                    expr: at.id(),
                    why: l.0,
                })?,
                None => c,
            });
        }
        let n = i64::try_from(xs.len()).unwrap_or(i64::MAX);
        Ok(Flow::ret(
            Val::Set {
                card: Iv::closed(n.min(1), n),
                elem: elem.map(Rc::new),
            },
            cx,
        ))
    }

    /// `a \cup b`, `a \cap b` or `a \ b`
    pub fn set_op<'p>(
        &self,
        at: &Expr,
        op: SetOp,
        a: &Val,
        b: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        match (a, b) {
            (Val::Canon(x), Val::Canon(y)) => {
                let r = match op {
                    SetOp::Union => ops::union(self.tree, x, y),
                    SetOp::Intersect => ops::intersect(self.tree, x, y),
                    SetOp::Minus => ops::diff(self.tree, x, y),
                };
                self.lazy_canon(at, r, cx)
            }
            (Val::Lazy(_), _) | (_, Val::Lazy(_)) => {
                gap(at, "a set operation on a set TLC holds unconverted")
            }
            (x, y) => {
                let (Some((ca, ea)), Some((cb, eb))) = (self.set_shape(x), self.set_shape(y))
                else {
                    return gap(at, LAZY_OPERAND);
                };
                if let (Some(p), Some(q)) = (&ea, &eb) {
                    self.covers_comparable(at, p, q)?;
                }
                let (card, elem) = match op {
                    SetOp::Union => {
                        let elem = match (ea, eb) {
                            (Some(p), Some(q)) => Some(p.join(&q).map_err(|l| Halt::Gap {
                                expr: at.id(),
                                why: l.0,
                            })?),
                            (p, q) => p.or(q),
                        };
                        let card = Iv {
                            lo: ca.lo.max(cb.lo),
                            hi: ca.hi.saturating_add(cb.hi),
                            open_lo: false,
                            open_hi: ca.open_hi || cb.open_hi,
                        };
                        (card, elem)
                    }
                    SetOp::Intersect | SetOp::Minus => {
                        let card = Iv {
                            lo: 0,
                            hi: ca.hi,
                            open_lo: false,
                            open_hi: ca.open_hi,
                        };
                        (card, ea)
                    }
                };
                Ok(Flow::ret(
                    Val::Set {
                        card,
                        elem: elem.map(Rc::new),
                    },
                    cx,
                ))
            }
        }
    }

    /// A set value's size and member cover, none for a value that is no set
    fn set_shape(&self, v: &Val) -> Option<(Iv, Option<Cover>)> {
        match v {
            Val::Canon(c) => match c.node() {
                Node::Set(ms) => {
                    let n = i64::try_from(ms.len()).unwrap_or(i64::MAX);
                    let elem = (!ms.is_empty()).then(|| Cover::Exact(ms.to_vec()));
                    Some((Iv::closed(n, n), elem))
                }
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => None,
            },
            Val::Set { card, elem } => Some((*card, elem.as_deref().cloned())),
            Val::Int(_) | Val::Seq { .. } | Val::Lazy(_) => None,
        }
    }

    /// `a \subseteq b`, which TLC answers by enumerating `a`
    pub fn subseteq<'p>(&self, at: &Expr, a: &Val, b: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match (a, b) {
            (Val::Canon(x), Val::Canon(y)) => {
                match ops::is_subseteq::<_, OpError>(self.tree, x, y) {
                    Ok(t) => Ok(self.boolean(t, cx)),
                    Err(e) => match op_failed(at, e) {
                        Failed::Fault => Ok(Flow::fault(at, &cx)),
                        Failed::Halt(h) => Err(h),
                    },
                }
            }
            (Val::Canon(_) | Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_), _) => {
                gap(
                    at,
                    "a subset test on a set the analysis does not hold exactly",
                )
            }
        }
    }

    /// A one-operand canonical set operator: `SUBSET`, `UNION`, `DOMAIN`
    pub fn set_unary<'p>(
        &self,
        at: &Expr,
        which: SetUnary,
        a: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        match (which, a) {
            (SetUnary::Subset, Val::Canon(x)) => {
                // the analysis follows fewer subsets than the store would build
                if let Node::Set(ms) = x.node()
                    && ms.len() > 12
                {
                    return too_large(at, "SUBSET of a set", ms.len());
                }
                self.lazy_canon(at, ops::subset(self.tree, x), cx)
            }
            (SetUnary::Union, Val::Canon(x)) => {
                self.lazy_canon(at, ops::big_union(self.tree, x), cx)
            }
            (SetUnary::Domain, Val::Canon(x)) => match x.node() {
                Node::Str(_) => gap(at, "DOMAIN of a string"),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => self.canon(at, ops::domain(self.tree, x), cx),
            },
            (SetUnary::Domain, Val::Seq { len, .. }) => {
                let top = len.max();
                let elem = (top >= 1).then(|| Rc::new(Cover::Int(Iv::closed(1, top))));
                Ok(Flow::ret(Val::Set { card: *len, elem }, cx))
            }
            (SetUnary::Subset | SetUnary::Union | SetUnary::Domain, Val::Lazy(_)) => {
                gap(at, "an operator on a set TLC holds unconverted")
            }
            (SetUnary::Subset | SetUnary::Union | SetUnary::Domain, Val::Set { .. })
            | (SetUnary::Subset | SetUnary::Union, Val::Seq { .. }) => gap(
                at,
                "an operator on a value the analysis knows only by its size",
            ),
            (SetUnary::Subset | SetUnary::Union, Val::Int(_)) => gap(at, LAZY_OPERAND),
            // TLC takes DOMAIN as it evaluates it
            (SetUnary::Domain, Val::Int(_)) => Ok(Flow::fault(at, &cx)),
        }
    }

    /// `Cardinality(s)`: TLC's error for a set of more members than its integers count
    pub fn cardinality<'p>(&self, at: &Expr, a: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match self.set_shape(a) {
            Some((card, elem)) => {
                // an open size stands for any size past its seed, so TLC's overflow error is
                // possible unless the members' own universe is no larger than TLC's limit
                let bounded = elem
                    .as_ref()
                    .and_then(Cover::count)
                    .is_some_and(|n| n <= INT_MAX as u64);
                let over = card.max() > INT_MAX || (card.open_hi && !bounded);
                let mut out = match over {
                    true => Flow::fault(at, &cx),
                    false => Flow::empty(),
                };
                if card.min() <= INT_MAX {
                    let iv = Iv {
                        lo: card.lo.min(INT_MAX),
                        hi: card.hi.min(INT_MAX),
                        open_lo: false,
                        open_hi: card.open_hi,
                    };
                    out = out.union(Flow::ret(self.int_val(iv), cx));
                }
                Ok(out)
            }
            None => match a {
                Val::Lazy(_) => gap(at, "Cardinality of an infinite set"),
                Val::Canon(_) | Val::Int(_) | Val::Seq { .. } | Val::Set { .. } => {
                    Ok(Flow::fault(at, &cx))
                }
            },
        }
    }

    /// `IsFiniteSet(s)`: true of every set the analysis holds by value or size; false of
    /// `Nat` and `Int`; a gap for any other set TLC holds unconverted, whose own test may fail
    pub fn is_finite<'p>(&self, at: &Expr, a: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match a {
            Val::Lazy(Lazy::Nat | Lazy::Int) => Ok(self.boolean(false, cx)),
            Val::Lazy(
                Lazy::Strings
                | Lazy::SeqOf(_)
                | Lazy::Subset(_)
                | Lazy::FuncSet { .. }
                | Lazy::RecordSet(_)
                | Lazy::Product(_),
            ) => gap(at, "IsFiniteSet of a set TLC holds unconverted"),
            Val::Set { .. } => Ok(self.boolean(true, cx)),
            Val::Canon(c) => match c.node() {
                Node::Set(_) => Ok(self.boolean(true, cx)),
                Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Model(_) => {
                    Ok(Flow::fault(at, &cx))
                }
                // TLC returns TRUE on tuples, records and reduced functions, but errors on
                // lazy FcnLambdaValue, which canonical values do not distinguish
                Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => {
                    identity(at, "IsFiniteSet on a function depends on its TLC class")
                }
            },
            Val::Seq { .. } => identity(at, "IsFiniteSet on a sequence depends on its TLC class"),
            Val::Int(_) => Ok(Flow::fault(at, &cx)),
        }
    }

    /// The canonical set of `members` this construct enumerated, none past
    /// [`MEMBER_LIMIT`]
    pub fn collected<'p>(
        &self,
        at: &Expr,
        members: Vec<CanonValue>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        if members.len() > MEMBER_LIMIT {
            return too_large(at, "a set", members.len());
        }
        self.canon(at, ops::set(self.tree, members), cx)
    }

    /// `S \X T \X ...` of canonical sets
    pub fn product<'p>(&self, at: &Expr, sets: Vec<Val>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut rows: Vec<Vec<CanonValue>> = vec![Vec::new()];
        for s in &sets {
            let Val::Canon(c) = s else {
                return gap(at, "a product of sets the analysis does not hold exactly");
            };
            let ms = match c.node() {
                Node::Set(ms) => ms,
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => return gap(at, LAZY_OPERAND),
            };
            if rows.len().saturating_mul(ms.len()) > MEMBER_LIMIT {
                return too_large(at, "a product of sets", rows.len().saturating_mul(ms.len()));
            }
            rows = rows
                .into_iter()
                .flat_map(|r| {
                    ms.iter().map(move |m| {
                        let mut r = r.clone();
                        r.push(m.clone());
                        r
                    })
                })
                .collect();
        }
        let mut tuples = Vec::with_capacity(rows.len());
        for r in rows {
            match ops::seq::<_, OpError>(self.tree, r) {
                Ok(t) => tuples.push(t),
                Err(e) => {
                    return match op_failed(at, e) {
                        Failed::Fault => gap(at, LAZY_OPERAND),
                        Failed::Halt(h) => Err(h),
                    };
                }
            }
        }
        self.collected(at, tuples, cx)
    }

    /// `[S -> T]` of canonical sets
    pub fn func_set<'p>(&self, at: &Expr, s: &Val, t: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let (Val::Canon(sv), Val::Canon(tv)) = (s, t) else {
            return gap(at, "a set of functions over sets not held exactly");
        };
        let (Node::Set(dom), Node::Set(rng)) = (sv.node(), tv.node()) else {
            return gap(at, LAZY_OPERAND);
        };
        let count = (rng.len() as f64).powi(dom.len() as i32);
        if count > MEMBER_LIMIT as f64 {
            return too_large(at, "a set of functions", count as usize);
        }
        let mut graphs: Vec<Vec<(CanonValue, CanonValue)>> = vec![Vec::new()];
        for k in dom {
            graphs = graphs
                .into_iter()
                .flat_map(|g| {
                    rng.iter().map(move |v| {
                        let mut g = g.clone();
                        g.push((k.clone(), v.clone()));
                        g
                    })
                })
                .collect();
        }
        let mut fs = Vec::with_capacity(graphs.len());
        for g in graphs {
            match ops::function::<_, OpError>(self.tree, g) {
                Ok(f) => fs.push(f),
                Err(e) => {
                    return match op_failed(at, e) {
                        Failed::Fault => gap(at, LAZY_OPERAND),
                        Failed::Halt(h) => Err(h),
                    };
                }
            }
        }
        self.collected(at, fs, cx)
    }

    // ---- sequences ----

    /// `Len(s)`
    pub fn len<'p>(&self, s: &AsSequence, cx: Cx<'p>) -> Flow<'p, Val> {
        match s {
            AsSequence::Exact(xs) => {
                let n = i32::try_from(xs.len()).unwrap_or(i32::MAX);
                Flow::ret(Val::Canon(self.tree.int(n)), cx)
            }
            AsSequence::Abstract { len, .. } => Flow::ret(self.int_val(*len), cx),
        }
    }

    /// The elements an abstract sequence's element cover holds, one path each
    fn elems<'p>(&self, at: &Expr, elem: &Option<Rc<Cover>>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let Some(e) = elem else {
            return gap(at, "an element of a sequence that is always empty");
        };
        let mut out = Flow::empty();
        for v in e.choices() {
            out = out.union(Flow::ret(v, cx.clone()));
        }
        Ok(out)
    }

    /// `Head(s)`: TLC's error on the empty sequence
    pub fn head<'p>(&self, at: &Expr, s: &AsSequence, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match s {
            AsSequence::Exact(xs) => match xs.first() {
                Some(x) => Ok(Flow::ret(Val::Canon(x.clone()), cx)),
                None => Ok(Flow::fault(at, &cx)),
            },
            AsSequence::Abstract { len, elem } => {
                let mut out = match len.min() <= 0 {
                    true => Flow::fault(at, &cx),
                    false => Flow::empty(),
                };
                if len.max() >= 1 {
                    out = out.union(self.elems(at, elem, cx)?);
                }
                Ok(out)
            }
        }
    }

    /// `Tail(s)`: TLC's error on the empty sequence
    pub fn tail<'p>(&self, at: &Expr, s: &AsSequence, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match s {
            AsSequence::Exact(xs) => match xs.split_first() {
                Some((_, rest)) => self.canon(at, ops::seq(self.tree, rest.to_vec()), cx),
                None => Ok(Flow::fault(at, &cx)),
            },
            AsSequence::Abstract { len, elem } => {
                let mut out = match len.min() <= 0 {
                    true => Flow::fault(at, &cx),
                    false => Flow::empty(),
                };
                if len.max() >= 1 {
                    let len = Iv {
                        lo: (len.lo - 1).max(0),
                        hi: (len.hi - 1).max(0),
                        open_lo: false,
                        open_hi: len.open_hi,
                    };
                    out = out.union(Flow::ret(
                        Val::Seq {
                            len,
                            elem: elem.clone(),
                        },
                        cx,
                    ));
                }
                Ok(out)
            }
        }
    }

    /// A sequence of length `len` with these elements, abstract where any is
    fn seq_of<'p>(&self, at: &Expr, len: Iv, parts: Vec<Cover>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut elem: Option<Cover> = None;
        for c in parts {
            if let Some(e) = &elem {
                self.covers_comparable(at, e, &c)?;
            }
            elem = Some(match elem {
                Some(e) => e.join(&c).map_err(|l| Halt::Gap {
                    expr: at.id(),
                    why: l.0,
                })?,
                None => c,
            });
        }
        Ok(Flow::ret(
            Val::Seq {
                len,
                elem: elem.map(Rc::new),
            },
            cx,
        ))
    }

    /// The element cover and length of a sequence
    fn seq_shape(s: &AsSequence) -> (Iv, Option<Cover>) {
        match s {
            AsSequence::Exact(xs) => {
                let n = i64::try_from(xs.len()).unwrap_or(i64::MAX);
                (
                    Iv::closed(n, n),
                    (!xs.is_empty()).then(|| Cover::Exact(xs.clone())),
                )
            }
            AsSequence::Abstract { len, elem } => (*len, elem.as_deref().cloned()),
        }
    }

    /// `Append(s, x)`
    pub fn append<'p>(&self, at: &Expr, s: &AsSequence, x: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match (s, x) {
            (AsSequence::Exact(xs), Val::Canon(v)) => {
                let mut all = xs.clone();
                all.push(v.clone());
                self.canon(at, ops::seq(self.tree, all), cx)
            }
            (AsSequence::Exact(_) | AsSequence::Abstract { .. }, Val::Lazy(_)) => {
                gap(at, "a sequence holding a set TLC holds unconverted")
            }
            (s, x) => {
                let (len, elem) = Self::seq_shape(s);
                let len = Iv {
                    lo: len.lo.saturating_add(1),
                    hi: len.hi.saturating_add(1),
                    ..len
                };
                let mut parts = vec![Self::cover_of(at, x)?];
                parts.extend(elem);
                self.seq_of(at, len, parts, cx)
            }
        }
    }

    /// `s \o t`
    pub fn concat<'p>(
        &self,
        at: &Expr,
        s: &AsSequence,
        t: &AsSequence,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        match (s, t) {
            (AsSequence::Exact(xs), AsSequence::Exact(ys)) => {
                let all = xs.iter().chain(ys).cloned().collect();
                self.canon(at, ops::seq(self.tree, all), cx)
            }
            (s, t) => {
                let ((a, x), (b, y)) = (Self::seq_shape(s), Self::seq_shape(t));
                let len = Iv {
                    lo: a.lo.saturating_add(b.lo),
                    hi: a.hi.saturating_add(b.hi),
                    open_lo: false,
                    open_hi: a.open_hi || b.open_hi,
                };
                self.seq_of(at, len, x.into_iter().chain(y).collect(), cx)
            }
        }
    }

    /// `SubSeq(s, m, n)` of a canonical sequence
    pub fn subseq<'p>(
        &self,
        at: &Expr,
        s: &AsSequence,
        m: &Val,
        n: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let (Some(m), Some(n)) = (Self::ints(m), Self::ints(n)) else {
            return Ok(Flow::fault(at, &cx));
        };
        match (s, m.single(), n.single()) {
            (AsSequence::Exact(xs), Some(m), Some(n)) => {
                let v = ops::seq::<_, OpError>(self.tree, xs.clone());
                match v {
                    Ok(v) => self.canon(at, ops::subseq(self.tree, &v, m, n), cx),
                    Err(e) => match op_failed(at, e) {
                        Failed::Fault => Ok(Flow::fault(at, &cx)),
                        Failed::Halt(h) => Err(h),
                    },
                }
            }
            (AsSequence::Exact(_) | AsSequence::Abstract { .. }, _, _) => {
                gap(at, "SubSeq of bounds or a sequence not held exactly")
            }
        }
    }

    // ---- functions and records ----

    /// `f[x]`
    pub fn apply<'p>(&self, at: &Expr, f: &Val, x: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match (f, x) {
            (Val::Canon(g), Val::Canon(k)) => {
                if let Node::Str(_) = g.node() {
                    return gap(at, "a string applied as a function");
                }
                self.canon(at, ops::apply(self.tree, g, k), cx)
            }
            (Val::Seq { len, elem }, x) => {
                let Some(i) = Self::ints(x) else {
                    return gap(at, "a sequence applied to a value that is no integer");
                };
                let outside = i.min() < 1 || i.max() > len.min();
                let inside = i.max() >= 1 && i.min() <= len.max();
                let mut out = match outside {
                    true => Flow::fault(at, &cx),
                    false => Flow::empty(),
                };
                if inside {
                    out = out.union(self.elems(at, elem, cx)?);
                }
                Ok(out)
            }
            (Val::Canon(g), Val::Int(iv)) => self.apply_at_interval(at, g, *iv, cx),
            (Val::Canon(_), Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_))
            | (Val::Int(_) | Val::Set { .. } | Val::Lazy(_), _) => gap(
                at,
                "a function application the analysis does not hold exactly",
            ),
        }
    }

    /// `g[i]` for some integer `i` of `iv`: the value at each key of the interval in `g`'s
    /// domain, and TLC's error where the interval holds an integer outside it; a gap where
    /// the domain holds keys of another kind, which TLC compares by their Java class
    fn apply_at_interval<'p>(
        &self,
        at: &Expr,
        g: &CanonValue,
        iv: Iv,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        match g.node() {
            Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => {}
            Node::Str(_) => return gap(at, "a string applied as a function"),
            Node::Bool(_) | Node::Int(_) | Node::Model(_) | Node::Set(_) => {
                return Ok(Flow::fault(at, &cx));
            }
        }
        let dom = match ops::domain::<_, OpError>(self.tree, g) {
            Ok(d) => d,
            Err(e) => {
                return match op_failed(at, e) {
                    Failed::Fault => Ok(Flow::fault(at, &cx)),
                    Failed::Halt(h) => Err(h),
                };
            }
        };
        let keys: Vec<CanonValue> = match dom.node() {
            Node::Set(ks) => ks.to_vec(),
            Node::Bool(_)
            | Node::Int(_)
            | Node::Str(_)
            | Node::Model(_)
            | Node::Seq(_)
            | Node::Rec(_)
            | Node::Fun(_) => return gap(at, "a function whose domain is no set"),
        };
        let mut out = Flow::empty();
        let mut inside: i128 = 0;
        for k in &keys {
            match k.node() {
                Node::Int(i) if (iv.min()..=iv.max()).contains(&i64::from(i)) => {
                    inside += 1;
                    out = out.union(self.canon(at, ops::apply(self.tree, g, k), cx.clone())?);
                }
                Node::Int(_) => {}
                Node::Bool(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => {
                    return gap(at, "an integer key against a domain of another kind");
                }
            }
        }
        let span = i128::from(iv.max()) - i128::from(iv.min()) + 1;
        if inside < span {
            out = out.union(Flow::fault(at, &cx));
        }
        Ok(out)
    }

    /// `r.name`
    pub fn field<'p>(&self, at: &Expr, r: &Val, name: &str, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let Val::Canon(v) = r else {
            return gap(at, "a field of a value not held exactly");
        };
        let n = self.field_name(at, name)?;
        self.canon(at, ops::field(self.tree, v, &n), cx)
    }

    /// `<<a, b, ...>>`
    pub fn tuple<'p>(&self, at: &Expr, xs: Vec<Val>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut canon = Vec::with_capacity(xs.len());
        for x in &xs {
            match x {
                Val::Canon(c) => canon.push(c.clone()),
                Val::Int(_) | Val::Seq { .. } | Val::Set { .. } => {
                    let n = i64::try_from(xs.len()).unwrap_or(i64::MAX);
                    let parts = xs
                        .iter()
                        .map(|x| Self::cover_of(at, x))
                        .collect::<R<Vec<_>>>()?;
                    return self.seq_of(at, Iv::closed(n, n), parts, cx);
                }
                Val::Lazy(_) => return gap(at, "a tuple holding a set TLC holds unconverted"),
            }
        }
        self.canon(at, ops::seq(self.tree, canon), cx)
    }

    /// `[a |-> x, b |-> y, ...]` of canonical fields
    pub fn record<'p>(&self, at: &Expr, fields: Vec<(&str, Val)>, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let mut fs = Vec::with_capacity(fields.len());
        for (name, v) in fields {
            let Val::Canon(c) = v else {
                return gap(at, "a record field not held exactly");
            };
            fs.push((self.field_name(at, name)?, c));
        }
        self.canon(at, ops::record(self.tree, fs), cx)
    }

    /// `[a : S, b : T, ...]` of canonical sets
    pub fn record_set<'p>(
        &self,
        at: &Expr,
        fields: Vec<(&str, Val)>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let mut rows: Vec<Vec<(Name, CanonValue)>> = vec![Vec::new()];
        for (name, s) in fields {
            let Val::Canon(c) = s else {
                return gap(at, "a set of records over sets not held exactly");
            };
            let Node::Set(ms) = c.node() else {
                return gap(at, LAZY_OPERAND);
            };
            if rows.len().saturating_mul(ms.len()) > MEMBER_LIMIT {
                return too_large(at, "a set of records", rows.len().saturating_mul(ms.len()));
            }
            let n = self.field_name(at, name)?;
            rows = rows
                .into_iter()
                .flat_map(|r| {
                    let n = n.clone();
                    ms.iter().map(move |m| {
                        let mut r = r.clone();
                        r.push((n.clone(), m.clone()));
                        r
                    })
                })
                .collect();
        }
        let mut recs = Vec::with_capacity(rows.len());
        for r in rows {
            match ops::record::<_, OpError>(self.tree, r) {
                Ok(v) => recs.push(v),
                Err(e) => {
                    return match op_failed(at, e) {
                        Failed::Fault => gap(at, LAZY_OPERAND),
                        Failed::Halt(h) => Err(h),
                    };
                }
            }
        }
        self.collected(at, recs, cx)
    }

    /// The function a constructor TLC builds lazily makes of `graph`, every key and value
    /// canonical
    pub fn function<'p>(
        &self,
        at: &Expr,
        graph: Vec<(CanonValue, CanonValue)>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        self.lazy_canon(at, ops::function(self.tree, graph), cx)
    }

    /// `a :> b`
    pub fn colon_gt<'p>(&self, at: &Expr, a: &Val, b: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let (Val::Canon(k), Val::Canon(v)) = (a, b) else {
            return gap(at, ":> of values not held exactly");
        };
        self.canon(at, ops::single(self.tree, k, v), cx)
    }

    /// `f @@ g`
    pub fn at_at<'p>(&self, at: &Expr, f: &Val, g: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let (Val::Canon(f), Val::Canon(g)) = (f, g) else {
            return gap(at, "@@ of values not held exactly");
        };
        self.canon(at, ops::merge_fcn(self.tree, f, g), cx)
    }

    /// The value at `key` of the canonical function `f`, as EXCEPT selects it: none where the
    /// key is outside the domain (TLC then leaves the function as it is and never evaluates
    /// the new value), and TLC's error where `f` is no function
    pub fn select<'p>(
        &self,
        at: &Expr,
        f: &Val,
        key: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Option<CanonValue>>> {
        let (Val::Canon(g), Val::Canon(k)) = (f, key) else {
            return gap(at, "EXCEPT on a value not held exactly");
        };
        match g.node() {
            Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => {}
            Node::Str(_) => return gap(at, "EXCEPT on a string"),
            Node::Bool(_) | Node::Int(_) | Node::Model(_) | Node::Set(_) => {
                return Ok(Flow::fault(at, &cx));
            }
        }
        let dom = match ops::domain::<_, OpError>(self.tree, g) {
            Ok(d) => d,
            Err(e) => {
                return match op_failed(at, e) {
                    Failed::Fault => Ok(Flow::fault(at, &cx)),
                    Failed::Halt(h) => Err(h),
                };
            }
        };
        match ops::mem::<_, OpError>(self.tree, k, &dom) {
            // TLC skips a key outside the domain only where its Java class compares the key
            // with the domain; an interval domain, a tuple or a record fails a key of another
            // kind, which the canonical form no longer tells apart
            Ok(false) => match dom.node() {
                Node::Set(ms) if !ms.is_empty() && ms.iter().all(|m| kind_of(m) == kind_of(k)) => {
                    Ok(Flow::ret(None, cx))
                }
                Node::Set(_)
                | Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => gap(
                    at,
                    "EXCEPT at a key outside the domain, whose kind TLC's Java class may reject",
                ),
            },
            Ok(true) => match ops::apply::<_, OpError>(self.tree, g, k) {
                Ok(v) => Ok(Flow::ret(Some(v), cx)),
                Err(e) => match op_failed(at, e) {
                    Failed::Fault => Ok(Flow::fault(at, &cx)),
                    Failed::Halt(h) => Err(h),
                },
            },
            Err(e) => match op_failed(at, e) {
                Failed::Fault => Ok(Flow::fault(at, &cx)),
                Failed::Halt(h) => Err(h),
            },
        }
    }

    /// `[f EXCEPT ![key] = v]` where `key` is in `f`'s domain
    pub fn except<'p>(
        &self,
        at: &Expr,
        f: &CanonValue,
        key: &CanonValue,
        v: &Val,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let Val::Canon(v) = v else {
            return gap(at, "EXCEPT with a value not held exactly");
        };
        self.canon(at, ops::except(self.tree, f, key, v), cx)
    }

    /// The canonical value of `v` where the analysis holds it exactly
    pub fn exact(at: &Expr, v: &Val) -> R<CanonValue> {
        match v {
            Val::Canon(c) => Ok(c.clone()),
            Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => gap(
                at,
                "a value not held exactly where its exact value is needed",
            ),
        }
    }

    // ---- quantifiers ----

    /// `\E` (or `\A` where `forall`) over members whose bodies gave `bodies`, as TLC may
    /// evaluate them in any order the set's Java form enumerates: true where some (every)
    /// member may give it, false where every (some) member may, and TLC's error where a body
    /// may fail before the answer is settled
    pub fn quantify<'p>(
        &self,
        at: &Expr,
        forall: bool,
        bodies: Vec<Flow<'p, BooleanResult>>,
        cx: Cx<'p>,
    ) -> Flow<'p, Val> {
        let mut effects = EffectSummary::default();
        let mut fault = false;
        let (mut some_decides, mut all_continue) = (false, true);
        for b in bodies {
            let s = b.summary();
            effects = effects.join(s.effects);
            fault |= s.may_fault;
            let (mut decides, mut continues) = (false, false);
            for (r, _) in b.returns() {
                match r.holds() != forall {
                    true => decides = true,
                    false => continues = true,
                }
            }
            some_decides |= decides;
            all_continue &= continues;
        }
        let cx = cx.effect(effects);
        let mut out = match fault {
            true => Flow::fault(at, &cx),
            false => Flow::empty(),
        };
        // `\E`'s deciding value is TRUE, `\A`'s is FALSE
        out = out.union(self.either(
            if forall { all_continue } else { some_decides },
            if forall { some_decides } else { all_continue },
            cx,
        ));
        out
    }

    /// `CHOOSE x \in S : P` over members whose predicates gave `bodies`: any member whose
    /// predicate may hold, in whatever order TLC enumerates the set; TLC's error where a
    /// predicate may fail, and where no member's predicate is sure to hold, since a state
    /// may then have no member that satisfies it
    pub fn choose<'p>(
        &self,
        at: &Expr,
        bodies: Vec<(CanonValue, Flow<'p, BooleanResult>)>,
        cx: Cx<'p>,
    ) -> Flow<'p, Val> {
        let mut effects = EffectSummary::default();
        let mut fault = false;
        let mut sure = false;
        let mut chosen = Vec::new();
        for (m, b) in bodies {
            let s = b.summary();
            effects = effects.join(s.effects);
            fault |= s.may_fault;
            let ends = b.len();
            let holds: Vec<bool> = b.returns().map(|(r, _)| r.holds()).collect();
            // only a predicate that ends every path TRUE settles the choice in every state
            sure |= !s.may_fault
                && !holds.is_empty()
                && holds.len() == ends
                && holds.iter().all(|h| *h);
            if holds.iter().any(|h| *h) {
                chosen.push(m);
            }
        }
        let cx = cx.effect(effects);
        let mut out = match fault || !sure {
            true => Flow::fault(at, &cx),
            false => Flow::empty(),
        };
        for m in chosen {
            out = out.union(Flow::ret(Val::Canon(m), cx.clone()));
        }
        out
    }

    /// The canonical results of a construct TLC evaluates for every member before it has a
    /// value (a set map) or on demand (a set filter, a function constructor), each member's
    /// part given by `parts`: where every part has one successful value and no error or
    /// effect, `build` makes the value; a part that may fail, vary or act is a gap for a
    /// lazy construct, whose error TLC raises only where the part is demanded, and TLC's
    /// error for an eager one
    pub fn each_member<'p, T>(
        &self,
        at: &Expr,
        lazy: bool,
        parts: Vec<Flow<'p, T>>,
        cx: Cx<'p>,
        build: impl FnOnce(Vec<T>, Cx<'p>) -> R<Flow<'p, Val>>,
    ) -> R<Flow<'p, Val>> {
        let mut vals = Vec::with_capacity(parts.len());
        let mut fault = false;
        for p in parts {
            let s = p.summary();
            if s.effects.any() {
                return gap(at, "a construct whose parts print or write registers");
            }
            fault |= s.may_fault;
            let mut rets: Vec<T> = p.returns().map(|(v, _)| v).collect();
            if !lazy && rets.is_empty() && s.may_fault {
                return Ok(Flow::fault(at, &cx));
            }
            if rets.len() != 1 {
                return gap(at, "a construct whose part has several values or none");
            }
            if let Some(v) = rets.pop() {
                vals.push(v);
            }
        }
        match (fault, lazy) {
            (false, true | false) => build(vals, cx),
            (true, true) => gap(
                at,
                "a construct TLC evaluates on demand, whose part may fail where demanded",
            ),
            // each part's one value is what every path that does not fail gives it
            (true, false) => {
                let fails = Flow::fault(at, &cx);
                Ok(fails.union(build(vals, cx)?))
            }
        }
    }

    // ---- TLC module ----

    /// `Print(out, val)`: prints both and returns `val`
    pub fn print<'p>(&self, out: Renderable, val: Renderable, cx: Cx<'p>) -> Flow<'p, Val> {
        let _shown = out.0;
        Flow::ret(
            val.0,
            cx.effect(EffectSummary {
                prints: true,
                ..EffectSummary::default()
            }),
        )
    }

    /// `PrintT(out)`
    pub fn print_t<'p>(&self, out: Renderable, cx: Cx<'p>) -> Flow<'p, Val> {
        let _shown = out.0;
        let cx = cx.effect(EffectSummary {
            prints: true,
            ..EffectSummary::default()
        });
        self.boolean(true, cx)
    }

    /// `Assert(c, msg)`: `TRUE` where `c` is, else TLC's error showing `msg`, whose text must
    /// then be TLC's
    pub fn assert<'p>(&self, at: &Expr, c: &Val, msg: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let holds = match c {
            Val::Canon(v) => match v.node() {
                Node::Bool(b) => b,
                Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => false,
            },
            Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => false,
        };
        if holds {
            return Ok(self.boolean(true, cx));
        }
        self.renderable(at, msg)?;
        Ok(Flow::fault(at, &cx))
    }

    /// `TLCSet(i, v)` of a numbered register
    pub fn tlc_set<'p>(&self, at: &Expr, key: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let numbered = Self::ints(key).is_some_and(|k| k.min() >= 0);
        if !numbered {
            return Err(Halt::Effect {
                expr: at.id(),
                why: "TLCSet of a named or negative register".into(),
            });
        }
        let cx = cx.effect(EffectSummary {
            writes_registers: true,
            ..EffectSummary::default()
        });
        Ok(self.boolean(true, cx))
    }

    /// `ToString(v)`: TLC's text of the value, a string startup must have ranked
    pub fn to_string<'p>(&self, at: &Expr, v: Renderable, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let text = match &v.0 {
            Val::Canon(c) => match c.node() {
                Node::Bool(b) => match b {
                    true => "TRUE".to_string(),
                    false => "FALSE".to_string(),
                },
                Node::Int(i) => i.to_string(),
                Node::Str(n) => {
                    let s = n.as_str();
                    if s.chars()
                        .any(|ch| ch == '"' || ch == '\\' || ch.is_control())
                    {
                        return gap(at, "ToString of a string TLC escapes");
                    }
                    format!("\"{s}\"")
                }
                Node::Model(n) => n.as_str().to_string(),
                Node::Set(_) | Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => {
                    return identity(at, "ToString of a compound value");
                }
            },
            Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => {
                return gap(at, "ToString of a value not held exactly");
            }
        };
        self.str_lit(at, &text, cx)
    }

    /// `Seq(S)` of a set, which TLC holds unconverted
    pub fn seq_set<'p>(&self, at: &Expr, s: &Val, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        match s {
            Val::Canon(c) => match c.node() {
                Node::Set(_) => Ok(Flow::ret(Val::Lazy(Lazy::SeqOf(Box::new(s.clone()))), cx)),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => gap(at, "Seq of a value that is no set"),
            },
            Val::Set { .. } | Val::Lazy(_) => {
                Ok(Flow::ret(Val::Lazy(Lazy::SeqOf(Box::new(s.clone()))), cx))
            }
            Val::Int(_) | Val::Seq { .. } => gap(at, "Seq of a value that is no set"),
        }
    }

    /// `x' \in S` (or `x \in S` in `Init`): one path assigning each member TLC may pick, and
    /// none from the empty set; TLC's error where `S` is no set
    pub fn assign_in<'p>(&self, at: &Expr, v: VarId, s: &Val, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        let picks: Vec<Val> = match s {
            Val::Canon(c) => match c.node() {
                Node::Set(ms) => ms.iter().cloned().map(Val::Canon).collect(),
                Node::Bool(_)
                | Node::Int(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => return Ok(Flow::fault(at, &cx)),
            },
            Val::Set { card, elem } => {
                let mut out = match card.min() <= 0 {
                    true => Flow(vec![Outcome::Prune(cx.effects)]),
                    false => Flow::empty(),
                };
                if let Some(e) = elem {
                    for pick in e.choices() {
                        out = out.union(self.assign(at, v, pick, cx.clone())?);
                    }
                }
                return Ok(out);
            }
            Val::Lazy(_) => return gap(at, "a variable drawn from an infinite set"),
            Val::Int(_) | Val::Seq { .. } => return Ok(Flow::fault(at, &cx)),
        };
        if picks.is_empty() {
            return Ok(Flow(vec![Outcome::Prune(cx.effects)]));
        }
        let mut out = Flow::empty();
        for pick in picks {
            out = out.union(self.assign(at, v, pick, cx.clone())?);
        }
        Ok(out)
    }

    /// The `n` parts a tuple binder binds of member `m`: TLC's error where it is no tuple of
    /// `n` parts
    pub fn untuple<'p>(&self, at: &Expr, m: &CanonValue, n: u32, cx: Cx<'p>) -> Flow<'p, Vec<Val>> {
        match m.node() {
            Node::Seq(xs) if xs.len() == n as usize => {
                Flow::ret(xs.iter().cloned().map(Val::Canon).collect(), cx)
            }
            Node::Seq(_)
            | Node::Bool(_)
            | Node::Int(_)
            | Node::Str(_)
            | Node::Model(_)
            | Node::Set(_)
            | Node::Rec(_)
            | Node::Fun(_) => Flow::fault(at, &cx),
        }
    }

    /// The tuple key of a function of several bounds
    pub fn key(&self, at: &Expr, parts: Vec<CanonValue>) -> R<CanonValue> {
        match ops::seq::<_, OpError>(self.tree, parts) {
            Ok(k) => Ok(k),
            Err(e) => match op_failed(at, e) {
                Failed::Fault => gap(at, "a function key TLC cannot build"),
                Failed::Halt(h) => Err(h),
            },
        }
    }
}

/// The one-operand set operators
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetUnary {
    Subset,
    Union,
    Domain,
}
