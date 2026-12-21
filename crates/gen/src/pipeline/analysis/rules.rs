//! The evaluation rule of every expression form, in value mode and in action mode
//!
//! [`Rules::eval`] evaluates an expression to the values it may take and [`Rules::act`] walks
//! an action (or `Init`) as TLC's successor walk does: conjunctions in order, every disjunct,
//! `x' = e`, `x' \in S` and `x' \subseteq S` assigning a variable the path has not assigned
//! yet, every other part tested as a guard. An assignment's target and an `UNCHANGED` part
//! name their variable through operator parameters, parameterless definitions, LET
//! definitions and labels as TLC resolves them; `UNCHANGED` compares any other value in both
//! states. Both are the only wrappers that record what an expression does:
//! each evaluation's [`Summary`] joins into the expression's proof, so an expression the
//! search never evaluates has no proof at all, and one it evaluates is proven to do exactly
//! what its flows did.
//!
//! The rules compose flows from [`super::transfer`]'s primitives and never make an outcome
//! up. Operator arguments and LET definitions are evaluated where they are used, in their
//! own frames and the state of the use, so `P(x)` with `P(a) == a'` reads `x` in the next
//! state as TLC does. A value quantifier answers every order the set may be enumerated in;
//! an action `\A` follows TLC's order, the first member of the normalized set and then the
//! rest from the last. Every form the rules do not follow exactly halts the analysis

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::HashMap;
use std::rc::Rc;

use warpspec_sema::evaluation::{Entry, FunctionTarget, JavaOperator};
use warpspec_sema::hir::{
    Bind, BuiltinId, Expr, ExprId, ExprKind, LetGroup, Literal, LocalSlot, OpId, PathEl, VarId,
};
use warpspec_sema::plan::ResolvedProgram;
use warpspec_sema::startup::CompilerInput;
use warpspec_value::canon::{CanonValue, Node};

use super::callgraph::kept;
use super::domain::{Lazy, Val};
use super::transfer::{
    AsSequence, Binding, BooleanResult, Closure, Cx, Env, Flow, Halt, IntCmp, IntOp, Kit,
    MEMBER_LIMIT, NormalizedMembers, Operand, R, SetOp, SetUnary, Summary, Target, gap, identity,
    too_large,
};
use super::{
    Application, Applications, OperatorCall, OperatorSource, Selection, application, saved,
};

/// Calls nested in one another before the analysis stops following a recursion
const CALL_DEPTH: usize = 200;

/// Expressions one analysis evaluates before it stops
const STEP_LIMIT: u64 = 50_000_000;

/// Paths one expression may end on before the analysis stops
const FLOW_LIMIT: usize = 4096;

/// A built-in operator the rules compute from its evaluated operands
#[derive(Clone, Debug)]
enum Prim {
    Arith(IntOp),
    Neg,
    Cmp(IntCmp),
    Range,
    Infinite(Lazy),
    Booleans,
    Sets(SetOp),
    Subseteq,
    Unary(SetUnary),
    SeqOf,
    Len,
    Head,
    Tail,
    Append,
    Concat,
    SubSeq,
    IsFinite,
    Cardinality,
    Print,
    PrintT,
    Assert,
    TlcSet,
    ColonGt,
    AtAt,
    ToString,
    TlcEval,
}

/// When TLC enumerates a bound's set: as it evaluates the construct (a quantifier, a CHOOSE,
/// a set map, an action `\E` or `\A`), or only where the value it builds is used (a set
/// filter, a function constructor), which checks that the set is one only then
#[derive(Clone, Copy)]
enum Demand {
    Eager,
    Lazy,
}

/// Resolving a built target already evaluated it, so do not enter it a second time
enum Step<'p> {
    Enter(Application<'p>),
    Applied(Flow<'p, Val>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    Value,
    Target(FunctionTarget),
    Domain,
}

#[derive(Clone, Copy)]
enum Reads {
    Value,
    Successor(ExprId),
    Domain(ExprId),
    Constraint,
    Length,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetUse {
    Value,
    Membership,
}

/// The evaluator, and the proof of every expression it has evaluated
pub(crate) struct Rules<'p> {
    pub kit: Kit<'p>,
    input: &'p CompilerInput<'p>,
    program: &'p ResolvedProgram,
    proofs: HashMap<ExprId, Summary>,
    applications: Applications<'p>,
    control: Control,
    reads: Reads,
    depth: usize,
    steps: u64,
}

impl<'p> Rules<'p> {
    pub fn new(input: &'p CompilerInput<'p>) -> Self {
        Rules {
            kit: Kit {
                tree: &input.startup.tree,
                program: input.program,
            },
            input,
            program: input.program,
            proofs: HashMap::new(),
            applications: Applications::default(),
            control: Control::Value,
            reads: Reads::Value,
            depth: 0,
            steps: 0,
        }
    }

    /// Joins `s` into `e`'s proof, for a step the caller completed past `e` itself
    pub fn prove(&mut self, e: &Expr, s: Summary) {
        self.record(e, s);
    }

    /// What every evaluated expression was proven to do
    pub fn into_proofs(self) -> (HashMap<ExprId, Summary>, Applications<'p>) {
        (self.proofs, self.applications)
    }

    fn plan(&mut self, e: &'p Expr, entry: Entry, cx: &Cx<'p>) -> R<Step<'p>> {
        if entry == Entry::Value
            && let ExprKind::Builtin(BuiltinId::Domain, args) = &e.kind
            && let [operand] = args.as_slice()
        {
            let plan = if self.control == Control::Target(FunctionTarget::KeepLazy) {
                Application::LazyDomain(operand)
            } else {
                Application::EagerOperands(BuiltinId::Domain, args)
            };
            self.prove_application(e, entry, plan.clone())?;
            return Ok(Step::Enter(plan));
        }
        if let ExprKind::App(f, args) = &e.kind
            && !matches!(entry, Entry::BoundInit | Entry::BoundNext)
        {
            return self.function(e, entry, f, args, cx);
        }
        let slot = self.applications.sites.entry((e.id(), entry));
        Ok(Step::Enter(match slot {
            std::collections::hash_map::Entry::Occupied(p) => p.get().clone(),
            std::collections::hash_map::Entry::Vacant(p) => p
                .insert(application(
                    self.input,
                    &mut self.applications.domains,
                    e,
                    entry,
                )?)
                .clone(),
        }))
    }

    #[cfg(feature = "fixtures")]
    pub(super) fn stored_target(
        at: &'p Expr,
        layout: &super::super::types::StateSchema,
    ) -> Option<Application<'p>> {
        let ExprKind::App(f, args) = &at.kind else {
            return None;
        };
        let ExprKind::Var(id) = f.kind else {
            return None;
        };
        let slot = layout.vars.get(id.index())?;
        (slot.var == id && slot.sort.is_function()).then_some(Application::EagerFunction(f, args))
    }

    /// Resolve each call in its own frames, never from a previous caller's proof
    fn function(
        &mut self,
        at: &'p Expr,
        entry: Entry,
        f: &'p Expr,
        args: &'p [Expr],
        cx: &Cx<'p>,
    ) -> R<Step<'p>> {
        let control = entry.function_target();
        let ops = &self.program.ops;
        let plan = if let ExprKind::Call(id, xs) = &f.kind
            && xs.is_empty()
            && ops[*id].rec_fn
        {
            let op = &ops[*id];
            if op.startup.keeps_domain()
                && let ExprKind::FuncCons(binds, body) = &op.body.kind
                && matches!(binds.as_slice(), [b] if b.n == 1 && !b.tuple)
            {
                saved(
                    self.input,
                    &mut self.applications.domains,
                    at,
                    args,
                    *id,
                    &op.body,
                    body,
                )?
            } else {
                return gap(at, "a recursive function without one saved bound");
            }
        } else if control == FunctionTarget::KeepLazy
            && let Some(ResolvedConstructor {
                scope,
                target,
                binds,
                body,
            }) = constructor(f, &cx.env)
        {
            let ([bind], [key]) = (binds, args) else {
                return gap(at, "a constructor without one key");
            };
            if bind.tuple || bind.n != 1 {
                return gap(at, "a constructor without one scalar bound");
            }
            Application::Selected(Selection::Constructor {
                scope,
                target,
                key,
                bind,
                body,
            })
        } else {
            let values = self
                .target_value(f, cx.clone(), control)?
                .built_function(at)?;
            self.prove_application(at, entry, Application::EagerFunction(f, args))?;
            return values
                .bind(|fv, c| {
                    let ks = self.without_target(|this| this.each(args, c))?;
                    ks.bind(|ks, c| match <[Val; 1]>::try_from(ks) {
                        Ok([k]) => self.kit.apply(at, &fv, &k, c),
                        Err(ks) => {
                            let key = self.kit.tuple(at, ks, c)?;
                            key.bind(|k, c| self.kit.apply(at, &fv, &k, c))
                        }
                    })
                })
                .map(Step::Applied);
        };
        self.prove_application(at, entry, plan.clone())?;
        Ok(Step::Enter(plan))
    }

    /// Propagate the control through calls and composite operands, but not to the key
    fn target_value(
        &mut self,
        e: &'p Expr,
        cx: Cx<'p>,
        control: FunctionTarget,
    ) -> R<Flow<'p, Val>> {
        self.controlled(Control::Target(control), |this| this.eval(e, cx))
    }

    /// Evaluate a subexpression outside any enclosing function-target control
    fn without_target<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.controlled(Control::Value, f)
    }

    fn controlled<T>(&mut self, control: Control, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let outer = std::mem::replace(&mut self.control, control);
        let result = f(self);
        self.control = outer;
        result
    }

    fn prove_application(&mut self, at: &Expr, entry: Entry, plan: Application<'p>) -> R<()> {
        let prior = self
            .applications
            .sites
            .entry((at.id(), entry))
            .or_insert_with(|| plan.clone());
        let same = match (&*prior, &plan) {
            (Application::Walk, Application::Walk)
            | (Application::Predicate, Application::Predicate)
            | (Application::Value, Application::Value) => true,
            (Application::Kept(a), Application::Kept(b)) => a == b,
            (
                Application::LazyOperator(OperatorCall::Global(a, _)),
                Application::LazyOperator(OperatorCall::Global(b, _)),
            ) => a == b,
            (
                Application::LazyOperator(OperatorCall::Local(a, _)),
                Application::LazyOperator(OperatorCall::Local(b, _)),
            ) => a == b,
            (Application::EagerOperands(a, _), Application::EagerOperands(b, _)) => a == b,
            (Application::LazyDomain(a), Application::LazyDomain(b)) => a.id() == b.id(),
            (Application::SelectSeq(_, a, _), Application::SelectSeq(_, b, _)) => a == b,
            (Application::EagerFunction(a, _), Application::EagerFunction(b, _)) => {
                a.id() == b.id()
            }
            (
                Application::Selected(Selection::Constructor { target: a, .. }),
                Application::Selected(Selection::Constructor { target: b, .. }),
            ) => a.id() == b.id(),
            (
                Application::Selected(Selection::SavedDomain { owner: a, .. }),
                Application::Selected(Selection::SavedDomain { owner: b, .. }),
            ) => a == b,
            (
                Application::Walk
                | Application::Predicate
                | Application::Value
                | Application::Kept(_)
                | Application::LazyOperator(_)
                | Application::EagerOperands(..)
                | Application::LazyDomain(_)
                | Application::SelectSeq(..)
                | Application::EagerFunction(..)
                | Application::Selected(_),
                _,
            ) => false,
        };
        if !same {
            return gap(at, "conflicting application contexts at one site");
        }
        Ok(())
    }

    fn record(&mut self, e: &Expr, s: Summary) {
        let p = self.proofs.entry(e.id()).or_default();
        *p = p.join(s);
    }

    fn tick(&mut self, e: &Expr) -> R<()> {
        self.steps += 1;
        match self.steps > STEP_LIMIT {
            true => gap(e, "the analysis evaluates more than its step budget"),
            false => Ok(()),
        }
    }

    fn bounded<T>(e: &Expr, f: &Flow<'p, T>) -> R<()> {
        match f.len() > FLOW_LIMIT {
            true => gap(
                e,
                format!("an expression ends on more than {FLOW_LIMIT} paths"),
            ),
            false => Ok(()),
        }
    }

    fn enter(&mut self, e: &Expr) -> R<()> {
        self.depth += 1;
        match self.depth > CALL_DEPTH {
            true => gap(e, format!("calls nested more than {CALL_DEPTH} deep")),
            false => Ok(()),
        }
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// Every value `e` may take on the path `cx`, recorded as `e`'s proof
    pub fn eval(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        self.eval_as(e, cx, SetUse::Value)
    }

    fn eval_as(&mut self, e: &'p Expr, cx: Cx<'p>, usage: SetUse) -> R<Flow<'p, Val>> {
        if self.control == Control::Domain
            && !matches!(
                e.kind,
                ExprKind::Local(_)
                    | ExprKind::Call(..)
                    | ExprKind::CallLocal(..)
                    | ExprKind::App(..)
                    | ExprKind::If(..)
                    | ExprKind::Case(..)
                    | ExprKind::Let(..)
                    | ExprKind::Label(_)
                    | ExprKind::FuncCons(..)
            )
        {
            let values = self.target_value(e, cx, FunctionTarget::KeepLazy)?;
            return self.materialized(e, values);
        }
        self.tick(e)?;
        let (cx, before) = cx.split();
        let f = if let ExprKind::Builtin(BuiltinId::SelectSeq, args) = &e.kind {
            self.select_seq(e, args, cx)?
        } else {
            match self.plan(e, Entry::Value, &cx)? {
                Step::Enter(plan) => self.value(e, cx, plan, usage)?,
                Step::Applied(f) => self.materialized(e, f)?,
            }
        };
        Self::bounded(e, &f)?;
        if matches!(
            e.kind,
            ExprKind::Builtin(BuiltinId::Append | BuiltinId::Concat, _)
        ) {
            let n = f.sequence_room();
            if n as usize > MEMBER_LIMIT {
                return too_large(e, "a sequence temporary", n as usize);
            }
            self.applications.sequence_room = self.applications.sequence_room.max(n);
        }
        self.record(e, f.summary());
        Ok(f.after(before))
    }

    /// A stored function has no constructor left to defer
    fn materialized(&self, at: &Expr, values: Flow<'p, Val>) -> R<Flow<'p, Val>> {
        if self.control == Control::Domain {
            values.bind(|v, c| self.kit.set_unary(at, SetUnary::Domain, &v, c))
        } else {
            Ok(values)
        }
    }

    /// Remember which current-state variables an action needs for static enumeration,
    /// following deferred arguments in their original frames
    pub fn successor(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        self.reading(Reads::Successor(e.id()), |this| this.act(e, cx))
    }

    /// Run a constraint with the caller's frame, including indirect length tests
    pub fn constraint(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, BooleanResult>> {
        self.reading(Reads::Constraint, |this| this.predicate(e, cx))
    }

    fn enumerating<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        match self.reads {
            Reads::Successor(root) => self.reading(Reads::Domain(root), f),
            Reads::Domain(_) | Reads::Value | Reads::Constraint | Reads::Length => f(self),
        }
    }

    fn reading<T>(&mut self, reads: Reads, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let outer = std::mem::replace(&mut self.reads, reads);
        let result = f(self);
        self.reads = outer;
        result
    }

    /// Every path the action `e` may take from `cx`, recorded as `e`'s proof
    pub fn act(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        self.tick(e)?;
        let (cx, before) = cx.split();
        let entry = cx.entry(self.input.config.after_assigned);
        let f = match self.plan(e, entry, &cx)? {
            Step::Applied(f) => f
                .bind(|v, c| Ok(self.kit.as_bool(e, &v, c)))?
                .bind(|t, c| Ok(self.kit.guard(t, c)))?,
            Step::Enter(plan) => match plan {
                Application::Predicate | Application::Kept(_) => self.test(e, cx)?,
                Application::Selected(selection) => self.selected(e, selection, cx, Self::act)?,
                Application::Walk => self.action(e, cx)?,
                Application::LazyOperator(OperatorCall::Global(id, args)) => {
                    let binds = self.bind_args(e, &self.program.ops[id].params, args, &cx)?;
                    self.apply_action(e, Closure::Global(id), binds, cx)?
                }
                Application::LazyOperator(OperatorCall::Local(slot, args)) => {
                    self.call_local_action(e, slot, args, cx)?
                }
                Application::Value
                | Application::EagerFunction(..)
                | Application::EagerOperands(..)
                | Application::LazyDomain(_)
                | Application::SelectSeq(..) => {
                    return gap(e, "value in an action walk");
                }
            },
        };
        Self::bounded(e, &f)?;
        self.record(e, f.summary());
        Ok(f.after(before))
    }

    /// The Boolean a checked predicate (an invariant, a constraint) takes, its error where it
    /// takes another value recorded as `e`'s
    pub fn predicate(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, BooleanResult>> {
        let (cx, before) = cx.split();
        let f = self.truth(e, cx)?;
        self.record(e, f.summary());
        Ok(f.after(before))
    }

    fn truth(&mut self, x: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, BooleanResult>> {
        // only a selected arm inherits the domain demand, not its guard
        let f = match self.control {
            Control::Domain => self.target_value(x, cx, FunctionTarget::KeepLazy)?,
            Control::Value | Control::Target(_) => self.eval(x, cx)?,
        };
        f.bind(|v, c| Ok(self.kit.as_bool(x, &v, c)))
    }

    /// `xs` evaluated left to right
    fn each_as(&mut self, xs: &'p [Expr], cx: Cx<'p>, usage: SetUse) -> R<Flow<'p, Vec<Val>>> {
        let mut f = self.kit.pass(cx).map(|()| Vec::new());
        for x in xs {
            f = f.bind(|vs, c| {
                Ok(self.eval_as(x, c, usage)?.map(|v| {
                    let mut vs = vs.clone();
                    vs.push(v);
                    vs
                }))
            })?;
        }
        Ok(f)
    }

    fn each(&mut self, xs: &'p [Expr], cx: Cx<'p>) -> R<Flow<'p, Vec<Val>>> {
        self.each_as(xs, cx, SetUse::Value)
    }

    fn pair(&mut self, a: &'p Expr, b: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, (Val, Val)>> {
        let fa = self.eval(a, cx)?;
        fa.bind(|x, c| Ok(self.eval(b, c)?.map(|y| (x.clone(), y))))
    }

    fn negate(&self, f: Flow<'p, Val>, at: &'p Expr) -> R<Flow<'p, Val>> {
        f.bind(|v, c| {
            self.kit
                .as_bool(at, &v, c)
                .bind(|b, c| Ok(self.kit.bool_lit(!b.holds(), c)))
        })
    }

    // ---- value mode ----

    fn value(
        &mut self,
        e: &'p Expr,
        cx: Cx<'p>,
        plan: Application<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        match plan {
            Application::LazyDomain(operand) => {
                return self.controlled(Control::Domain, |this| this.eval(operand, cx));
            }
            Application::Kept(v) => return self.materialized(e, self.kit.startup(v, cx)),
            Application::Selected(selection) => return self.selected(e, selection, cx, Self::eval),
            Application::LazyOperator(OperatorCall::Global(id, args)) => {
                return self.call_as(e, id, args, cx, usage);
            }
            Application::LazyOperator(OperatorCall::Local(slot, args)) => {
                return self.call_local_as(e, slot, args, cx, usage);
            }
            Application::EagerOperands(b, args) => return self.builtin_as(e, b, args, cx, usage),
            Application::Value => {}
            Application::EagerFunction(..)
            | Application::Walk
            | Application::Predicate
            | Application::SelectSeq(..) => {
                return gap(e, "invalid value entry");
            }
        }
        let program = self.program;
        match &e.kind {
            ExprKind::Lit(Literal::Int(i)) => self.kit.int_lit(e, *i, cx),
            ExprKind::Lit(Literal::Bool(b)) => Ok(self.kit.bool_lit(*b, cx)),
            ExprKind::Lit(Literal::Str(n)) => self.kit.str_lit(e, program.names.text(*n), cx),
            ExprKind::Const(c) => match self.input.startup.cfg.get(c.index()) {
                Some(Ok(v)) => Ok(self.kit.startup(v, cx)),
                Some(Err(_)) | None => gap(e, "a constant startup did not admit"),
            },
            ExprKind::EvalError(_) => Ok(self.kit.eval_error(e, cx)),
            ExprKind::Unsupported(why) => gap(e, why.to_string()),
            ExprKind::Local(s) => self.local_as(e, *s, cx, usage),
            ExprKind::Label(x) => self.eval_as(x, cx, usage),
            ExprKind::Var(v) => {
                match self.reads {
                    Reads::Domain(root) if cx.target() == Target::Next => {
                        self.applications
                            .domain_reads
                            .entry(root)
                            .or_default()
                            .insert(*v);
                    }
                    Reads::Length => {
                        self.applications.constrained_sequences.insert(*v);
                    }
                    Reads::Domain(_) | Reads::Value | Reads::Constraint | Reads::Successor(_) => {}
                }
                self.kit.read_var(e, *v, cx)
            }
            ExprKind::Primed(v) => self.kit.read_primed(e, *v, cx),
            ExprKind::Prime(x) => {
                let next = cx.primed(e)?;
                Ok(self.eval(x, next)?.unprime(&cx))
            }
            ExprKind::Fresh(_) => gap(e, "a variable an ENABLED primes apart"),
            ExprKind::Call(..) | ExprKind::CallLocal(..) | ExprKind::Builtin(..) => {
                gap(e, "missing call proof")
            }
            ExprKind::Lambda(_) | ExprKind::OpRef(_) => {
                gap(e, "an operator where a value is needed")
            }
            ExprKind::And(xs) => self.junction(xs, true, cx),
            ExprKind::Or(xs) => self.junction(xs, false, cx),
            ExprKind::Not(x) => {
                let f = self.without_target(|this| this.eval(x, cx))?;
                self.negate(f, x)
            }
            ExprKind::Implies(a, b) => {
                let fa = self.truth(a, cx)?;
                fa.bind(|t, c| match t.holds() {
                    false => Ok(self.kit.bool_lit(true, c)),
                    true => {
                        let fb = self.truth(b, c)?;
                        fb.bind(|u, c| Ok(self.kit.bool_lit(u.holds(), c)))
                    }
                })
            }
            ExprKind::Equiv(a, b) => {
                let fa = self.truth(a, cx)?;
                fa.bind(|t, c| {
                    let fb = self.truth(b, c)?;
                    fb.bind(|u, c| Ok(self.kit.bool_lit(t.holds() == u.holds(), c)))
                })
            }
            ExprKind::Eq(a, b) => {
                let f = self.pair(a, b, cx)?;
                f.bind(|(x, y), c| self.kit.equal(e, &x, &y, c))
            }
            ExprKind::Neq(a, b) => {
                let f = self.pair(a, b, cx)?;
                let eq = f.bind(|(x, y), c| self.kit.equal(e, &x, &y, c))?;
                self.negate(eq, e)
            }
            ExprKind::In(a, b) | ExprKind::NotIn(a, b) => {
                let m = self.eval(a, cx)?.bind(|x, c| {
                    self.eval_as(b, c, SetUse::Membership)?
                        .bind(|s, c| self.kit.member(e, &x, &s, c))
                })?;
                if matches!(e.kind, ExprKind::NotIn(..)) {
                    self.negate(m, e)
                } else {
                    Ok(m)
                }
            }
            ExprKind::If(c, a, b) => {
                let f = self.truth(c, cx)?;
                f.bind(|t, c| match t.holds() {
                    true => self.eval_as(a, c, usage),
                    false => self.eval_as(b, c, usage),
                })
            }
            ExprKind::Case(arms, other) => self.case_value(e, arms, other.as_deref(), cx),
            ExprKind::Let(g, body) => {
                let caller = cx.env.clone();
                let env = let_frame(g, &caller);
                Ok(self
                    .eval_as(body, cx.with_env(env), usage)?
                    .rescope(&caller))
            }
            ExprKind::Quant(forall, binds, body) => {
                self.without_target(|this| this.quant_value(e, *forall, binds, body, cx))
            }
            ExprKind::Choose(b, body) => self.without_target(|this| this.choose(e, b, body, cx)),
            ExprKind::SetEnum(xs) => {
                let f = self.each(xs, cx)?;
                f.bind(|vs, c| self.kit.set_enum(e, vs, c))
            }
            ExprKind::SetFilter(b, body) => self.without_target(|this| this.filter(e, b, body, cx)),
            ExprKind::SetMap(body, binds) => {
                self.without_target(|this| this.set_map(e, body, binds, cx))
            }
            ExprKind::FuncCons(binds, _) if self.control == Control::Domain => {
                let [b] = binds.as_slice() else {
                    return gap(e, "a lazy domain of several bounds");
                };
                self.target_value(&b.set, cx, FunctionTarget::KeepLazy)
            }
            ExprKind::FuncCons(binds, body) => self.func_cons(e, binds, body, cx),
            ExprKind::FuncSet(a, b) => {
                // membership lists the keys but tests the range at run time
                let keys = self.enumerating(|this| this.eval(a, cx))?;
                keys.bind(|s, c| {
                    let range = match usage {
                        SetUse::Membership => self.eval_as(b, c, SetUse::Membership)?,
                        SetUse::Value => self.enumerating(|this| this.eval(b, c))?,
                    };
                    range.bind(|t, c| match usage {
                        SetUse::Membership => self.kit.lazy_func_set(e, &s, &t, c),
                        SetUse::Value => self.kit.func_set(e, &s, &t, c),
                    })
                })
            }
            ExprKind::Record(fields) => {
                let f = self.fields(fields, cx)?;
                f.bind(|fs, c| self.kit.record(e, fs, c))
            }
            ExprKind::RecordSet(fields) => {
                let f = self.without_target(|this| this.fields_as(fields, cx, usage))?;
                f.bind(|fs, c| match usage {
                    SetUse::Membership => self.kit.lazy_record_set(e, fs, c),
                    SetUse::Value => self.kit.record_set(e, fs, c),
                })
            }
            ExprKind::Except(f, ups) => {
                let mut flow = self.eval(f, cx)?;
                for (path, rhs) in ups {
                    flow = flow.bind(|v, c| self.except_one(e, v, path, rhs, c))?;
                }
                Ok(flow)
            }
            ExprKind::App(..) => gap(e, "function without a call proof"),
            ExprKind::Field(r, n) => {
                let f = self.eval(r, cx)?;
                f.bind(|v, c| self.kit.field(e, &v, program.names.text(*n), c))
            }
            ExprKind::Tuple(xs) => {
                let f = self.each(xs, cx)?;
                f.bind(|vs, c| self.kit.tuple(e, vs, c))
            }
            ExprKind::Product(xs) => {
                let f = self.without_target(|this| this.each_as(xs, cx, usage))?;
                f.bind(|vs, c| match usage {
                    SetUse::Membership => self.kit.lazy_product(e, vs, c),
                    SetUse::Value => self.kit.product(e, vs, c),
                })
            }
            ExprKind::Unchanged(x) => self.same_value(e, x, cx),
            ExprKind::SquareAct(a, v) => {
                let fa = self.truth(a, cx)?;
                fa.bind(|t, c| match t.holds() {
                    true => Ok(self.kit.bool_lit(true, c)),
                    false => self.same_value(e, v, c),
                })
            }
            ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => gap(e, "a temporal or ENABLED form in a value"),
        }
    }

    /// `/\` (where `conj`) or `\/` of `xs`, left to right, stopping where one decides it
    fn junction(&mut self, xs: &'p [Expr], conj: bool, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let Some((x, rest)) = xs.split_first() else {
            return Ok(self.kit.bool_lit(conj, cx));
        };
        let f = self.truth(x, cx)?;
        f.bind(|t, c| match t.holds() == conj {
            true => self.junction(rest, conj, c),
            false => Ok(self.kit.bool_lit(!conj, c)),
        })
    }

    fn case_value(
        &mut self,
        at: &'p Expr,
        arms: &'p [(Expr, Expr)],
        other: Option<&'p Expr>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let Some(((guard, body), rest)) = arms.split_first() else {
            return match other {
                Some(o) => self.eval(o, cx),
                None => Ok(self.kit.case_exhausted(at, &cx)),
            };
        };
        let f = self.truth(guard, cx)?;
        f.bind(|t, c| match t.holds() {
            true => self.eval(body, c),
            false => self.case_value(at, rest, other, c),
        })
    }

    /// `v = v'`, as UNCHANGED or the stuttering half of `[A]_v` reads where it assigns nothing
    fn same_value(&mut self, at: &'p Expr, x: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, Val>> {
        self.without_target(|this| {
            let now = this.eval(x, cx)?;
            now.bind(|a, c| {
                let next = c.primed(at)?;
                let then = this.eval(x, next)?.unprime(&c);
                then.bind(|b, c| this.kit.equal(at, &a, &b, c))
            })
        })
    }

    fn fields_as(
        &mut self,
        fields: &'p [(warpspec_sema::hir::Name, Expr)],
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Vec<(&'p str, Val)>>> {
        let program = self.program;
        let mut f = self.kit.pass(cx).map(|()| Vec::new());
        for (n, x) in fields {
            let name = program.names.text(*n);
            f = f.bind(|fs, c| {
                Ok(self.eval_as(x, c, usage)?.map(|v| {
                    let mut fs = fs.clone();
                    fs.push((name, v));
                    fs
                }))
            })?;
        }
        Ok(f)
    }

    fn fields(
        &mut self,
        fields: &'p [(warpspec_sema::hir::Name, Expr)],
        cx: Cx<'p>,
    ) -> R<Flow<'p, Vec<(&'p str, Val)>>> {
        self.fields_as(fields, cx, SetUse::Value)
    }

    // ---- locals and calls ----

    fn local_as(
        &mut self,
        at: &'p Expr,
        s: LocalSlot,
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let Some((b, frame)) = cx.env.lookup(s) else {
            return gap(at, "a local outside its frame");
        };
        match b {
            Binding::Val(v) => self.materialized(at, self.kit.bound(&v, cx)),
            Binding::Deferred { e, env } => {
                let caller = cx.env.clone();
                Ok(self.eval_as(e, cx.with_env(env), usage)?.rescope(&caller))
            }
            Binding::Def { group, idx } => self.def_value_as(at, group, idx, frame, cx, usage),
            Binding::Op(c) => {
                let c = self.applied(at, c, 0)?;
                self.apply_value_as(at, c, Vec::new(), cx, usage)
            }
        }
    }

    /// A zero-argument LET definition's value, kept in its frame where it reads one state
    fn def_value_as(
        &mut self,
        at: &'p Expr,
        group: &'p LetGroup,
        idx: usize,
        frame: Env<'p>,
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let d = &group.defs[idx];
        if !d.params.is_empty() {
            return gap(at, "a LET operator used as a value");
        }
        let caller = cx.env.clone();
        if usage == SetUse::Value && d.memo && cx.fixed() && self.control == Control::Value {
            if let Some(m) = frame.memo(idx) {
                return Ok(Flow::replay(&m, &cx));
            }
            self.enter(at)?;
            let (inner, _) = cx.with_env(frame.clone()).split();
            let f = self.eval(&d.body, inner)?;
            self.leave();
            let m = Rc::new(f.memo());
            frame.keep(idx, m.clone());
            return Ok(Flow::replay(&m, &cx));
        }
        self.enter(at)?;
        let f = self.eval_as(&d.body, cx.with_env(frame), usage)?;
        self.leave();
        Ok(f.rescope(&caller))
    }

    /// `id(args)` for a global operator
    fn call_as(
        &mut self,
        at: &'p Expr,
        id: OpId,
        args: &'p [Expr],
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let op = &self.program.ops[id];
        let binds = self.bind_args(at, &op.params, args, &cx)?;
        self.apply_value_as(at, Closure::Global(id), binds, cx, usage)
    }

    /// A function's key is a value even when the selected body is an action
    fn selected<T>(
        &mut self,
        at: &'p Expr,
        plan: Selection<'p>,
        cx: Cx<'p>,
        run: fn(&mut Self, &'p Expr, Cx<'p>) -> R<Flow<'p, T>>,
    ) -> R<Flow<'p, T>> {
        let (domains, arg, body, base, root) = match plan {
            Selection::Constructor {
                scope,
                target,
                key,
                bind,
                body,
            } => {
                let base = match scope {
                    Some(slot) => {
                        let Some((_, frame)) = cx.env.lookup(slot) else {
                            return gap(at, "a constructor outside its LET frame");
                        };
                        frame
                    }
                    None => cx.env.clone(),
                };
                let domains = self
                    .target_value(
                        &bind.set,
                        cx.with_env(base.clone()),
                        FunctionTarget::KeepLazy,
                    )?
                    .rescope(&cx.env);
                self.record(target, domains.summary());
                (domains, key, body, base, None)
            }
            Selection::SavedDomain {
                key,
                domain,
                body,
                root,
                ..
            } => {
                if let ExprKind::App(f, _) = &at.kind {
                    self.record(f, Summary::default());
                }
                (
                    self.kit.startup(&domain, cx),
                    key,
                    body,
                    Env::default(),
                    Some(root),
                )
            }
        };
        domains.bind(|dom, c| {
            if !matches!(&dom, Val::Set { .. })
                && !matches!(&dom, Val::Canon(v) if matches!(v.node(), Node::Set(_)))
            {
                return gap(at, "an application without a finite set domain");
            }
            self.without_target(|this| this.eval(arg, c))?.bind(|a, c| {
                let (c, before) = c.split();
                let inside = self.kit.member(at, &a, &dom, c)?;
                let f = inside.bind(|t, c| {
                    self.kit.as_bool(at, &t, c).bind(|t, c| {
                        if !t.holds() {
                            return Ok(self.kit.case_exhausted(at, &c));
                        }
                        self.enter(at)?;
                        let caller = c.env.clone();
                        let env = base.push(vec![Binding::Val(a.clone())]);
                        let f = run(self, body, c.with_env(env))?;
                        self.leave();
                        Ok(f.rescope(&caller))
                    })
                })?;
                if let Some(root) = root {
                    self.record(root, f.summary());
                }
                Ok(f.after(before))
            })
        })
    }

    fn call_local_as(
        &mut self,
        at: &'p Expr,
        s: LocalSlot,
        args: &'p [Expr],
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let Some((b, frame)) = cx.env.lookup(s) else {
            return gap(at, "a local operator outside its frame");
        };
        match b {
            Binding::Op(c) => {
                let c = self.applied(at, c, args.len())?;
                let binds = self.bind_args(at, &self.params_of(&c), args, &cx)?;
                self.apply_value_as(at, c, binds, cx, usage)
            }
            Binding::Def { group, idx } => {
                if args.is_empty() {
                    return self.def_value_as(at, group, idx, frame, cx, usage);
                }
                let binds = self.bind_args(at, &group.defs[idx].params, args, &cx)?;
                self.apply_value_as(at, Closure::Def { group, idx, frame }, binds, cx, usage)
            }
            Binding::Val(_) | Binding::Deferred { .. } => match args.is_empty() {
                true => self.local_as(at, s, cx, usage),
                false => gap(at, "a value applied as an operator"),
            },
        }
    }

    /// Ordinary operator substitution does not perform Java's literal conversion
    fn applied(&self, at: &Expr, c: Closure<'p>, n: usize) -> R<Closure<'p>> {
        if self.params_of(&c).len() != n {
            return gap(at, "an operator parameter applied at the wrong arity");
        }
        Ok(c)
    }

    fn params_of(&self, c: &Closure<'p>) -> Vec<u32> {
        match c {
            Closure::Global(id) => self.program.ops[*id].params.clone(),
            Closure::Lambda(l, _) => vec![0; l.params as usize],
            Closure::Def { group, idx, .. } => group.defs[*idx].params.clone(),
        }
    }

    /// The bindings of `args` for parameters of arities `params`: a value argument evaluated
    /// where it is used, an operator argument as the operator it names
    fn bind_args(
        &mut self,
        at: &Expr,
        params: &[u32],
        args: &'p [Expr],
        cx: &Cx<'p>,
    ) -> R<Vec<Binding<'p>>> {
        if params.len() != args.len() {
            return gap(at, "an operator applied to another number of arguments");
        }
        params
            .iter()
            .zip(args)
            .map(|(&arity, a)| match arity {
                0 => Ok(Binding::Deferred {
                    e: a,
                    env: cx.env.clone(),
                }),
                _ => Ok(Binding::Op(self.operator(a, cx)?)),
            })
            .collect()
    }

    /// The operator an argument for an operator parameter names
    fn operator(&mut self, a: &'p Expr, cx: &Cx<'p>) -> R<Closure<'p>> {
        let Some(source) = OperatorSource::of(a) else {
            return gap(a, "an argument without an operator binding");
        };
        self.applications.operators.insert(a.id(), source);
        let slot = match source {
            OperatorSource::Global(id) => return Ok(Closure::Global(id)),
            OperatorSource::Lambda(l) => return Ok(Closure::Lambda(l, cx.env.clone())),
            OperatorSource::Local(s) => s,
        };
        match cx.env.lookup(slot) {
            Some((Binding::Op(c), _)) => Ok(c),
            Some((Binding::Def { group, idx }, frame)) => Ok(Closure::Def { group, idx, frame }),
            Some((Binding::Val(_) | Binding::Deferred { .. }, _)) | None => {
                gap(a, "a value passed where an operator is needed")
            }
        }
    }

    /// The body an operator runs and the frames it runs in, given its arguments' bindings
    fn body_of(&self, at: &Expr, c: Closure<'p>, args: Vec<Binding<'p>>) -> R<(&'p Expr, Env<'p>)> {
        match c {
            Closure::Global(id) => {
                let op = &self.program.ops[id];
                if kept(self.input, id) || op.rec_fn || op.rec_dom_owner.is_some() {
                    return gap(
                        at,
                        "a kept or recursive function definition passed as an operator",
                    );
                }
                let env = match args.is_empty() {
                    true => Env::default(),
                    false => Env::default().push(args),
                };
                Ok((&op.body, env))
            }
            Closure::Lambda(l, env) => Ok((&l.body, env.push(args))),
            Closure::Def { group, idx, frame } => {
                let env = match args.is_empty() {
                    true => frame,
                    false => frame.push(args),
                };
                Ok((&group.defs[idx].body, env))
            }
        }
    }

    fn apply_value_as(
        &mut self,
        at: &'p Expr,
        c: Closure<'p>,
        args: Vec<Binding<'p>>,
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let (body, env) = self.body_of(at, c, args)?;
        self.enter(at)?;
        let caller = cx.env.clone();
        let f = self.eval_as(body, cx.with_env(env), usage)?;
        self.leave();
        Ok(f.rescope(&caller))
    }

    fn apply_action(
        &mut self,
        at: &'p Expr,
        c: Closure<'p>,
        args: Vec<Binding<'p>>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, ()>> {
        let (body, env) = self.body_of(at, c, args)?;
        self.enter(at)?;
        let caller = cx.env.clone();
        let f = self.act(body, cx.with_env(env))?;
        self.leave();
        Ok(f.rescope(&caller))
    }

    // ---- bounds ----

    /// The sets of `binds`, each evaluated in the enclosing frames, a shared one once
    fn bind_sets(&mut self, binds: &'p [Bind], cx: Cx<'p>) -> R<Flow<'p, Vec<Val>>> {
        let mut f = self.kit.pass(cx).map(|()| Vec::new());
        for b in binds {
            f = f.bind(
                |sets: Vec<Val>, c| match (b.shares_set, sets.last().cloned()) {
                    (true, Some(prev)) => Ok(self.kit.pass(c).map(|()| {
                        let mut s = sets.clone();
                        s.push(prev.clone());
                        s
                    })),
                    (true, None) | (false, _) => {
                        Ok(self.without_target(|this| this.eval(&b.set, c))?.map(|v| {
                            let mut s = sets.clone();
                            s.push(v);
                            s
                        }))
                    }
                },
            )?;
        }
        Ok(f)
    }

    /// The members of each bound's set in TLC's normalized order, for a construct TLC
    /// evaluates as it meets it or, where `demand` is lazy, only where it is used
    fn bind_members(
        &mut self,
        at: &'p Expr,
        binds: &'p [Bind],
        demand: Demand,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Vec<Rc<NormalizedMembers>>>> {
        for b in binds {
            if b.tuple {
                tuple_proven(b)?;
            }
        }
        let sets = self.bind_sets(binds, cx)?;
        sets.bind(|sets, c| {
            let mut f = self.kit.pass(c).map(|()| Vec::new());
            for s in &sets {
                f = f.bind(|ms: Vec<Rc<NormalizedMembers>>, c| {
                    let members = match demand {
                        Demand::Eager => self.kit.members(at, s, c)?,
                        Demand::Lazy => self.kit.lazy_members(at, s, c)?,
                    };
                    Ok(members.map(|m| {
                        let mut ms = ms.clone();
                        ms.push(m);
                        ms
                    }))
                })?;
            }
            Ok(f)
        })
    }

    /// The frames one choice of members binds, one frame a bound
    fn frames(
        &self,
        at: &'p Expr,
        binds: &'p [Bind],
        combo: &[CanonValue],
        cx: Cx<'p>,
    ) -> R<Flow<'p, Env<'p>>> {
        let base = cx.env.clone();
        let mut f = self.kit.pass(cx).map(|()| base.clone());
        for (b, m) in binds.iter().zip(combo) {
            f = f.bind(|env, c| match b.tuple {
                true => Ok(self
                    .kit
                    .untuple(at, m, b.n, c)
                    .map(|parts| env.push(parts.into_iter().map(Binding::Val).collect()))),
                false => Ok(self
                    .kit
                    .pass(c)
                    .map(|()| env.push(vec![Binding::Val(Val::Canon(m.clone()))]))),
            })?;
        }
        Ok(f)
    }

    fn quant_value(
        &mut self,
        at: &'p Expr,
        forall: bool,
        binds: &'p [Bind],
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let doms = self.bind_members(at, binds, Demand::Eager, cx)?;
        doms.bind(|ms, c| {
            let mut bodies = Vec::new();
            for combo in combos(at, &ms)? {
                let envs = self.frames(at, binds, &combo, c.clone())?;
                bodies.push(envs.bind(|env, c| self.truth(body, c.with_env(env)))?);
            }
            Ok(self.kit.quantify(at, forall, bodies, c))
        })
    }

    fn choose(
        &mut self,
        at: &'p Expr,
        b: &'p Bind,
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let binds = std::slice::from_ref(b);
        let doms = self.enumerating(|this| this.bind_members(at, binds, Demand::Eager, cx))?;
        doms.bind(|ms, c| {
            let mut bodies = Vec::new();
            for combo in combos(at, &ms)? {
                let envs = self.frames(at, binds, &combo, c.clone())?;
                let t = envs.bind(|env, c| self.truth(body, c.with_env(env)))?;
                if let [m] = combo.as_slice() {
                    bodies.push((m.clone(), t));
                }
            }
            Ok(self.kit.choose(at, bodies, c))
        })
    }

    fn filter(
        &mut self,
        at: &'p Expr,
        b: &'p Bind,
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let binds = std::slice::from_ref(b);
        let doms = self.bind_members(at, binds, Demand::Lazy, cx)?;
        doms.bind(|ms, c| {
            let all = combos(at, &ms)?;
            let mut parts = Vec::new();
            for combo in &all {
                let envs = self.frames(at, binds, combo, c.clone())?;
                parts.push(envs.bind(|env, c| self.truth(body, c.with_env(env)))?);
            }
            self.kit.each_member(at, true, parts, c, |kept, c| {
                let members = all
                    .iter()
                    .zip(kept)
                    .filter(|(_, t)| t.holds())
                    .filter_map(|(combo, _)| combo.first().cloned())
                    .collect();
                self.kit.collected(at, members, c)
            })
        })
    }

    fn set_map(
        &mut self,
        at: &'p Expr,
        body: &'p Expr,
        binds: &'p [Bind],
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let doms = self.bind_members(at, binds, Demand::Eager, cx)?;
        doms.bind(|ms, c| {
            let mut parts = Vec::new();
            for combo in combos(at, &ms)? {
                let envs = self.frames(at, binds, &combo, c.clone())?;
                parts.push(envs.bind(|env, c| self.eval(body, c.with_env(env)))?);
            }
            // a member held only by its bounds makes a set known by its size
            self.kit.each_member(at, false, parts, c, |vals, c| {
                if vals.len() > MEMBER_LIMIT {
                    return too_large(at, "a set", vals.len());
                }
                self.kit.set_enum(at, vals, c)
            })
        })
    }

    fn func_cons(
        &mut self,
        at: &'p Expr,
        binds: &'p [Bind],
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        for b in binds {
            if b.tuple {
                tuple_proven(b)?;
            }
        }
        let (sets, lazy) = if let [bind] = binds {
            let domain = self.eval(&bind.set, cx)?;
            let domain = match self.control {
                Control::Target(control) => domain.constructor_domain(at, control)?,
                Control::Value => domain,
                Control::Domain => return gap(at, "a domain used as a function"),
            };
            let lazy = !domain.builds_entries();
            (domain.map(|set| vec![set]), lazy)
        } else if self.control != Control::Value {
            return gap(at, "a target constructor with multiple bounds");
        } else {
            (self.bind_sets(binds, cx)?, true)
        };
        sets.bind(|sets, c| {
            if sets.iter().any(matches_lazy) {
                return identity(
                    at,
                    "a function over an infinite domain, which TLC holds as its definition",
                );
            }
            let mut ms = self.kit.pass(c).map(|()| Vec::new());
            for s in &sets {
                ms = ms.bind(|acc: Vec<Rc<NormalizedMembers>>, c| {
                    Ok(self.kit.lazy_members(at, s, c)?.map(|m| {
                        let mut acc = acc.clone();
                        acc.push(m);
                        acc
                    }))
                })?;
            }
            ms.bind(|ms, c| {
                let all = combos(at, &ms)?;
                let keys = all
                    .iter()
                    .map(|combo| match combo.as_slice() {
                        [k] => Ok(k.clone()),
                        parts => self.kit.key(at, parts.to_vec()),
                    })
                    .collect::<R<Vec<_>>>()?;
                let mut parts = Vec::new();
                for combo in &all {
                    let envs = self.frames(at, binds, combo, c.clone())?;
                    parts.push(envs.bind(|env, c| {
                        self.without_target(|this| this.eval(body, c.with_env(env)))
                    })?);
                }
                self.kit.each_member(at, lazy, parts, c, |vals, c| {
                    let graph = keys
                        .iter()
                        .cloned()
                        .zip(vals.iter().map(|v| Kit::exact(at, v)))
                        .map(|(k, v)| v.map(|v| (k, v)))
                        .collect::<R<Vec<_>>>()?;
                    self.kit.function(at, graph, c)
                })
            })
        })
    }

    // ---- EXCEPT ----

    fn except_one(
        &mut self,
        at: &'p Expr,
        f: Val,
        path: &'p [PathEl],
        rhs: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let program = self.program;
        let mut keys = self.kit.pass(cx).map(|()| Vec::new());
        for el in path {
            keys = keys.bind(|ks: Vec<Val>, c| {
                let k = match el {
                    PathEl::Field(n) => self.kit.str_lit(at, program.names.text(*n), c)?,
                    PathEl::Idx(ix) => {
                        let vs = self.without_target(|this| this.each(ix, c))?;
                        vs.bind(|vs, c| match <[Val; 1]>::try_from(vs) {
                            Ok([k]) => Ok(self.kit.bound(&k, c)),
                            Err(vs) => self.kit.tuple(at, vs, c),
                        })?
                    }
                };
                Ok(k.map(|k| {
                    let mut ks = ks.clone();
                    ks.push(k);
                    ks
                }))
            })?;
        }
        keys.bind(|ks, c| self.except_at(at, &f, &ks, rhs, c))
    }

    /// `v` with the value at `keys` replaced by `rhs`, evaluated with `@` the value there; `v`
    /// itself where a key is outside its domain, with `rhs` never evaluated
    fn except_at(
        &mut self,
        at: &'p Expr,
        v: &Val,
        keys: &[Val],
        rhs: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let Some((k, rest)) = keys.split_first() else {
            let caller = cx.env.clone();
            let env = caller.push(vec![Binding::Val(v.clone())]);
            return Ok(self.eval(rhs, cx.with_env(env))?.rescope(&caller));
        };
        let sel = self.kit.select(at, v, k, cx)?;
        sel.bind(|old, c| match old {
            None => Ok(self.kit.bound(v, c)),
            Some(old) => {
                let inner = self.except_at(at, &Val::Canon(old), rest, rhs, c)?;
                let (fv, kv) = (Kit::exact(at, v)?, Kit::exact(at, k)?);
                inner.bind(|new, c| self.kit.except(at, &fv, &kv, &new, c))
            }
        })
    }

    // ---- built-in operators ----

    fn builtin_as(
        &mut self,
        at: &'p Expr,
        b: BuiltinId,
        args: &'p [Expr],
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let prim = match b {
            BuiltinId::Plus => Prim::Arith(IntOp::Add),
            BuiltinId::Minus => Prim::Arith(IntOp::Sub),
            BuiltinId::Times => Prim::Arith(IntOp::Mul),
            BuiltinId::Div => Prim::Arith(IntOp::Div),
            BuiltinId::Mod => Prim::Arith(IntOp::Mod),
            BuiltinId::Pow => Prim::Arith(IntOp::Pow),
            BuiltinId::Lt => Prim::Cmp(IntCmp::Lt),
            BuiltinId::Gt => Prim::Cmp(IntCmp::Gt),
            BuiltinId::Le => Prim::Cmp(IntCmp::Le),
            BuiltinId::Ge => Prim::Cmp(IntCmp::Ge),
            BuiltinId::Range => Prim::Range,
            BuiltinId::Neg => Prim::Neg,
            BuiltinId::Nat => Prim::Infinite(Lazy::Nat),
            BuiltinId::IntSet => Prim::Infinite(Lazy::Int),
            BuiltinId::Strings => Prim::Infinite(Lazy::Strings),
            BuiltinId::Boolean => Prim::Booleans,
            BuiltinId::Union => Prim::Sets(SetOp::Union),
            BuiltinId::Intersect => Prim::Sets(SetOp::Intersect),
            BuiltinId::SetMinus => Prim::Sets(SetOp::Minus),
            BuiltinId::Subseteq => Prim::Subseteq,
            BuiltinId::Subset => Prim::Unary(SetUnary::Subset),
            BuiltinId::BigUnion => Prim::Unary(SetUnary::Union),
            BuiltinId::Domain => Prim::Unary(SetUnary::Domain),
            BuiltinId::Seq => Prim::SeqOf,
            BuiltinId::Len => Prim::Len,
            BuiltinId::Concat => Prim::Concat,
            BuiltinId::Append => Prim::Append,
            BuiltinId::Head => Prim::Head,
            BuiltinId::Tail => Prim::Tail,
            BuiltinId::SubSeq => Prim::SubSeq,
            BuiltinId::SelectSeq => return gap(at, "SelectSeq without an operand proof"),
            BuiltinId::IsFiniteSet => Prim::IsFinite,
            BuiltinId::Cardinality => Prim::Cardinality,
            BuiltinId::Print => Prim::Print,
            BuiltinId::PrintT => Prim::PrintT,
            BuiltinId::Assert => Prim::Assert,
            BuiltinId::TlcSet => Prim::TlcSet,
            BuiltinId::ColonGt => Prim::ColonGt,
            BuiltinId::AtAt => Prim::AtAt,
            BuiltinId::ToString => Prim::ToString,
            BuiltinId::TlcEval => Prim::TlcEval,
            BuiltinId::JavaTime => {
                return Err(Halt::Effect {
                    expr: at.id(),
                    why: "JavaTime reads the clock".into(),
                });
            }
            BuiltinId::TlcGet => {
                return Err(Halt::Effect {
                    expr: at.id(),
                    why: "TLCGet reads TLC's registers or statistics, whose order no compiled \
                          search fixes"
                        .into(),
                });
            }
            BuiltinId::Any => return identity(at, "TLC's Any compares by its Java class"),
            BuiltinId::Real => return gap(at, "the reals"),
            BuiltinId::BagMethod(_) => return gap(at, "a Bags operator TLC computes in Java"),
            BuiltinId::Permutations | BuiltinId::SortSeq | BuiltinId::RandomElement => {
                return gap(at, "a TLC module operator the analysis does not follow");
            }
            BuiltinId::FoldSet
            | BuiltinId::FoldFunction
            | BuiltinId::FoldSeq
            | BuiltinId::FoldFunctionOnSet
            | BuiltinId::FoldLeft
            | BuiltinId::FoldRight
            | BuiltinId::FoldLeftDomain
            | BuiltinId::FoldRightDomain
            | BuiltinId::Quantify
            | BuiltinId::SelectInSeq
            | BuiltinId::SelectInSubSeq
            | BuiltinId::SelectLastInSeq
            | BuiltinId::SelectLastInSubSeq
            | BuiltinId::RemoveFirstMatch
            | BuiltinId::FoldBag
            | BuiltinId::DotDiGraph => {
                return gap(
                    at,
                    "a CommunityModules operator TLC computes in Java with an operator argument",
                );
            }
            BuiltinId::Java(_) => return gap(at, "an operator TLC computes in Java"),
        };
        let vals = if matches!((&prim, self.reads), (Prim::Len, Reads::Constraint)) {
            self.reading(Reads::Length, |this| this.each(args, cx))?
        } else if usage == SetUse::Membership
            && matches!(prim, Prim::Unary(SetUnary::Subset) | Prim::SeqOf)
        {
            self.each_as(args, cx, SetUse::Membership)?
        } else {
            self.each(args, cx)?
        };
        vals.bind(|vs, c| self.prim(at, &prim, &vs, c, usage))
    }

    fn prim(
        &self,
        at: &'p Expr,
        p: &Prim,
        vs: &[Val],
        cx: Cx<'p>,
        usage: SetUse,
    ) -> R<Flow<'p, Val>> {
        let k = &self.kit;
        let arity = |n: usize| -> R<()> {
            match vs.len() == n {
                true => Ok(()),
                false => gap(
                    at,
                    "a built-in operator applied to another number of operands",
                ),
            }
        };
        match p {
            Prim::Arith(op) => {
                arity(2)?;
                k.arith(at, *op, &vs[0], &vs[1], cx)
            }
            Prim::Neg => {
                arity(1)?;
                k.neg(at, &vs[0], cx)
            }
            Prim::Cmp(op) => {
                arity(2)?;
                Ok(k.compare(at, *op, &vs[0], &vs[1], cx))
            }
            Prim::Range => {
                arity(2)?;
                k.range(at, &vs[0], &vs[1], cx)
            }
            Prim::Infinite(l) => {
                arity(0)?;
                Ok(k.lazy(l.clone(), cx))
            }
            Prim::Booleans => {
                arity(0)?;
                k.booleans(at, cx)
            }
            Prim::Sets(op) => {
                arity(2)?;
                k.set_op(at, *op, &vs[0], &vs[1], cx)
            }
            Prim::Subseteq => {
                arity(2)?;
                k.subseteq(at, &vs[0], &vs[1], cx)
            }
            Prim::Unary(SetUnary::Subset) if usage == SetUse::Membership => {
                arity(1)?;
                k.lazy_subset(at, &vs[0], cx)
            }
            Prim::Unary(op) => {
                arity(1)?;
                k.set_unary(at, *op, &vs[0], cx)
            }
            Prim::SeqOf => {
                arity(1)?;
                k.seq_set(at, &vs[0], cx)
            }
            Prim::Len => {
                arity(1)?;
                k.as_seq(at, &vs[0], cx)?.bind(|s, c| Ok(k.len(&s, c)))
            }
            Prim::Head => {
                arity(1)?;
                k.as_seq(at, &vs[0], cx)?.bind(|s, c| k.head(at, &s, c))
            }
            Prim::Tail => {
                arity(1)?;
                k.as_seq(at, &vs[0], cx)?.bind(|s, c| k.tail(at, &s, c))
            }
            Prim::Append => {
                arity(2)?;
                k.as_seq(at, &vs[0], cx)?
                    .bind(|s, c| k.append(at, &s, &vs[1], c))
            }
            Prim::Concat => {
                arity(2)?;
                k.as_seq(at, &vs[0], cx)?.bind(|s, c| {
                    k.as_seq(at, &vs[1], c)?
                        .bind(|t, c| k.concat(at, &s, &t, c))
                })
            }
            Prim::SubSeq => {
                arity(3)?;
                k.as_seq(at, &vs[0], cx)?
                    .bind(|s, c| k.subseq(at, &s, &vs[1], &vs[2], c))
            }
            Prim::IsFinite => {
                arity(1)?;
                k.is_finite(at, &vs[0], cx)
            }
            Prim::Cardinality => {
                arity(1)?;
                k.cardinality(at, &vs[0], cx)
            }
            Prim::Print => {
                arity(2)?;
                let (out, val) = (k.renderable(at, &vs[0])?, k.renderable(at, &vs[1])?);
                Ok(k.print(out, val, cx))
            }
            Prim::PrintT => {
                arity(1)?;
                Ok(k.print_t(k.renderable(at, &vs[0])?, cx))
            }
            Prim::Assert => {
                arity(2)?;
                k.assert(at, &vs[0], &vs[1], cx)
            }
            Prim::TlcSet => {
                arity(2)?;
                k.tlc_set(at, &vs[0], cx)
            }
            Prim::ColonGt => {
                arity(2)?;
                k.colon_gt(at, &vs[0], &vs[1], cx)
            }
            Prim::AtAt => {
                arity(2)?;
                k.at_at(at, &vs[0], &vs[1], cx)
            }
            Prim::ToString => {
                arity(1)?;
                k.to_string(at, k.renderable(at, &vs[0])?, cx)
            }
            Prim::TlcEval => {
                arity(1)?;
                Ok(k.bound(&vs[0], cx))
            }
        }
    }

    /// `SelectSeq(s, Test)`, as TLC's Java method runs it: `Test` on each element in order,
    /// TLC's error where it gives no Boolean
    fn select_seq(&mut self, at: &'p Expr, args: &'p [Expr], cx: Cx<'p>) -> R<Flow<'p, Val>> {
        let [s, test] = args else {
            return gap(at, "SelectSeq of another number of operands");
        };
        let source = test;
        let op = self.operator(test, &cx)?;
        let test = self.kit.operand::<1>(at, op)?;
        let kind = match test {
            Operand::Applicable(_) => JavaOperator::Callable,
            Operand::Literal => JavaOperator::Literal,
        };
        self.prove_application(at, Entry::Value, Application::SelectSeq(s, kind, source))?;
        let fs = self.eval(s, cx)?;
        fs.bind(|sv, c| {
            let seq = self.kit.as_seq(at, &sv, c)?;
            seq.bind(|seq, c| match seq {
                // TLC returns the empty sequence before it looks at the test
                AsSequence::Exact(xs) if xs.is_empty() => self.kit.tuple(at, Vec::new(), c),
                AsSequence::Exact(xs) => {
                    let applied = self.kit.apply_operand(at, &test, c);
                    applied.bind(|test, c| self.select_each(at, &xs, test, c))
                }
                AsSequence::Abstract { .. } => gap(at, "SelectSeq of a sequence not held exactly"),
            })
        })
    }

    /// The members of `xs` the test keeps, in order, each test a Boolean
    fn select_each(
        &mut self,
        at: &'p Expr,
        xs: &[CanonValue],
        test: Closure<'p>,
        c: Cx<'p>,
    ) -> R<Flow<'p, Val>> {
        let mut kept = self.kit.pass(c).map(|()| Vec::new());
        for x in xs {
            kept = kept.bind(|ks: Vec<Val>, c| {
                let arg = vec![Binding::Val(Val::Canon(x.clone()))];
                let r = self.apply_value_as(at, test.clone(), arg, c, SetUse::Value)?;
                let t = r.bind(|v, c| Ok(self.kit.as_bool(at, &v, c)))?;
                Ok(t.map(|t| {
                    let mut ks = ks.clone();
                    if t.holds() {
                        ks.push(Val::Canon(x.clone()));
                    }
                    ks
                }))
            })?;
        }
        kept.bind(|ks, c| self.kit.tuple(at, ks, c))
    }

    // ---- action mode ----

    fn action(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        match &e.kind {
            ExprKind::Label(x) => self.act(x, cx),
            ExprKind::Local(s) => self.local_action(e, *s, cx),
            ExprKind::Call(..) | ExprKind::CallLocal(..) => gap(e, "operator without a call proof"),
            ExprKind::And(xs) => {
                let mut f = self.kit.pass(cx);
                for x in xs {
                    f = f.bind(|(), c| self.act(x, c))?;
                }
                Ok(f)
            }
            ExprKind::Or(xs) => {
                let Some((first, rest)) = xs.split_first() else {
                    return self.test(e, cx);
                };
                let mut f = self.act(first, cx.clone())?;
                for x in rest {
                    f = f.union(self.act(x, cx.clone())?);
                }
                Ok(f)
            }
            ExprKind::Implies(a, b) => {
                let fa = self.truth(a, cx)?;
                fa.bind(|t, c| match t.holds() {
                    true => self.act(b, c),
                    false => Ok(self.kit.pass(c)),
                })
            }
            ExprKind::If(c, a, b) => {
                let f = self.truth(c, cx)?;
                f.bind(|t, c| match t.holds() {
                    true => self.act(a, c),
                    false => self.act(b, c),
                })
            }
            ExprKind::Case(arms, other) => self.case_action(e, arms, other.as_deref(), cx),
            ExprKind::Let(g, body) => {
                let caller = cx.env.clone();
                let env = let_frame(g, &caller);
                Ok(self.act(body, cx.with_env(env))?.rescope(&caller))
            }
            ExprKind::Quant(false, binds, body) => self.exists_action(e, binds, body, cx),
            ExprKind::Quant(true, binds, body) => self.forall_action(e, binds, body, cx),
            ExprKind::Eq(a, b) => match self.target_var(e, a, &cx)? {
                Some(v) => {
                    let f = self.eval(b, cx)?;
                    f.bind(|x, c| self.kit.assign(e, v, x, c))
                }
                None => self.test(e, cx),
            },
            ExprKind::In(a, b) => match self.target_var(e, a, &cx)? {
                Some(v) => {
                    let f = self.eval(b, cx)?;
                    f.bind(|s, c| self.kit.assign_in(e, v, &s, c))
                }
                None => self.test(e, cx),
            },
            // TLC assigns an unassigned `x \subseteq S` each member of `SUBSET S`, as it does
            // `x \in SUBSET S`, and tests an assigned one
            ExprKind::Builtin(BuiltinId::Subseteq, xs) => match xs.as_slice() {
                [lhs, set] => match self.target_var(e, lhs, &cx)? {
                    Some(v) => {
                        let f = self.eval(set, cx)?;
                        f.bind(|s, c| {
                            let all = self.kit.set_unary(e, SetUnary::Subset, &s, c)?;
                            all.bind(|all, c| self.kit.assign_in(e, v, &all, c))
                        })
                    }
                    None => self.test(e, cx),
                },
                _ => self.test(e, cx),
            },
            ExprKind::Unchanged(x) => self.unchanged(e, x, cx),
            ExprKind::SquareAct(a, v) => {
                let step = self.act(a, cx.clone())?;
                Ok(step.union(self.unchanged(e, v, cx)?))
            }
            ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..)
            | ExprKind::Fresh(_) => gap(e, "an action form the analysis does not follow"),
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
            | ExprKind::Var(_)
            | ExprKind::Primed(_)
            | ExprKind::Prime(_)
            | ExprKind::Lambda(_)
            | ExprKind::OpRef(_)
            | ExprKind::Builtin(..)
            | ExprKind::Not(_)
            | ExprKind::Equiv(..)
            | ExprKind::Neq(..)
            | ExprKind::NotIn(..)
            | ExprKind::Choose(..)
            | ExprKind::SetEnum(_)
            | ExprKind::SetFilter(..)
            | ExprKind::SetMap(..)
            | ExprKind::FuncCons(..)
            | ExprKind::FuncSet(..)
            | ExprKind::Record(_)
            | ExprKind::RecordSet(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Tuple(_)
            | ExprKind::Product(_) => gap(e, "a predicate without a value entry"),
        }
    }

    /// An action part that assigns nothing: the path continues where it is `TRUE`
    fn test(&mut self, e: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        let f = self.truth(e, cx)?;
        f.bind(|t, c| Ok(self.kit.guard(t, c)))
    }

    fn local_action(&mut self, at: &'p Expr, s: LocalSlot, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        let Some((b, frame)) = cx.env.lookup(s) else {
            return gap(at, "a local outside its frame");
        };
        match b {
            Binding::Deferred { e, env } => {
                let caller = cx.env.clone();
                Ok(self.act(e, cx.with_env(env))?.rescope(&caller))
            }
            Binding::Def { group, idx } => {
                if !group.defs[idx].params.is_empty() {
                    return gap(at, "a LET operator used as an action");
                }
                self.apply_action(at, Closure::Def { group, idx, frame }, Vec::new(), cx)
            }
            Binding::Op(c) => {
                let c = self.applied(at, c, 0)?;
                self.apply_action(at, c, Vec::new(), cx)
            }
            Binding::Val(_) => self.test(at, cx),
        }
    }

    fn call_local_action(
        &mut self,
        at: &'p Expr,
        s: LocalSlot,
        args: &'p [Expr],
        cx: Cx<'p>,
    ) -> R<Flow<'p, ()>> {
        let Some((b, frame)) = cx.env.lookup(s) else {
            return gap(at, "a local operator outside its frame");
        };
        match b {
            Binding::Op(c) => {
                let c = self.applied(at, c, args.len())?;
                let binds = self.bind_args(at, &self.params_of(&c), args, &cx)?;
                self.apply_action(at, c, binds, cx)
            }
            Binding::Def { group, idx } => {
                let binds = self.bind_args(at, &group.defs[idx].params, args, &cx)?;
                self.apply_action(at, Closure::Def { group, idx, frame }, binds, cx)
            }
            Binding::Val(_) | Binding::Deferred { .. } => match args.is_empty() {
                true => self.local_action(at, s, cx),
                false => gap(at, "a value applied as an operator"),
            },
        }
    }

    fn case_action(
        &mut self,
        at: &'p Expr,
        arms: &'p [(Expr, Expr)],
        other: Option<&'p Expr>,
        cx: Cx<'p>,
    ) -> R<Flow<'p, ()>> {
        let Some(((guard, body), rest)) = arms.split_first() else {
            return match other {
                Some(o) => self.act(o, cx),
                None => Ok(self.kit.case_exhausted(at, &cx)),
            };
        };
        let f = self.truth(guard, cx)?;
        f.bind(|t, c| match t.holds() {
            true => self.act(body, c),
            false => self.case_action(at, rest, other, c),
        })
    }

    /// `\E` in an action: every member's paths
    fn exists_action(
        &mut self,
        at: &'p Expr,
        binds: &'p [Bind],
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, ()>> {
        let doms = self.bind_members(at, binds, Demand::Eager, cx)?;
        doms.bind(|ms, c| {
            let all = combos(at, &ms)?;
            let mut paths: Option<Flow<'p, ()>> = None;
            for combo in &all {
                let envs = self.frames(at, binds, combo, c.clone())?;
                let caller = c.env.clone();
                let f =
                    envs.bind(|env, c| Ok(self.act(body, c.with_env(env))?.rescope(&caller)))?;
                paths = Some(match paths {
                    Some(p) => p.union(f),
                    None => f,
                });
            }
            match paths {
                Some(p) => Ok(p),
                None => Ok(self.kit.no_choice(c)),
            }
        })
    }

    /// `\A` in an action, as TLC's walk takes the members: the first of the normalized set,
    /// then the rest from the last
    fn forall_action(
        &mut self,
        at: &'p Expr,
        binds: &'p [Bind],
        body: &'p Expr,
        cx: Cx<'p>,
    ) -> R<Flow<'p, ()>> {
        if binds.len() != 1 {
            return gap(
                at,
                "an action \\A of several bounds, whose order TLC's walk fixes otherwise",
            );
        }
        let doms = self.bind_members(at, binds, Demand::Eager, cx)?;
        doms.bind(|ms, c| {
            let all = combos(at, &ms)?;
            let mut order: Vec<&Vec<CanonValue>> = Vec::with_capacity(all.len());
            if let Some((first, rest)) = all.split_first() {
                order.push(first);
                order.extend(rest.iter().rev());
            }
            let caller = c.env.clone();
            let mut f = self.kit.pass(c);
            for combo in order {
                f = f.bind(|(), c| {
                    let envs = self.frames(at, binds, combo, c)?;
                    envs.bind(|env, c| Ok(self.act(body, c.with_env(env))?.rescope(&caller)))
                })?;
            }
            Ok(f)
        })
    }

    /// `UNCHANGED x`, as TLC's walk takes it: a variable the step has not assigned is
    /// assigned its value, a tuple part by part, a definition through its body, and any other
    /// expression compared with its value in the next state
    fn unchanged(&mut self, at: &'p Expr, x: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        self.tick(x)?;
        let (cx, before) = cx.split();
        let f = self.unchanged_node(at, x, cx)?;
        Self::bounded(x, &f)?;
        self.record(x, f.summary());
        Ok(f.after(before))
    }

    /// One part of an `UNCHANGED`, as TLC takes it once it follows the part's aliases: a
    /// variable the step has not assigned is assigned its value, a tuple is taken part by
    /// part, and anything else, an operator applied to arguments included, is compared with
    /// its value in the next state
    fn unchanged_node(&mut self, at: &'p Expr, x: &'p Expr, cx: Cx<'p>) -> R<Flow<'p, ()>> {
        let caller = cx.env.clone();
        let (e, env) = self.alias(at, x, caller.clone())?;
        let cx = cx.with_env(env);
        let f = match &e.kind {
            ExprKind::Var(v) if cx.target() == Target::Next && cx.unassigned_target(*v) => {
                let now = self.eval(e, cx)?;
                now.bind(|val, c| self.kit.assign(at, *v, val, c))?
            }
            ExprKind::Tuple(xs) => {
                self.enter(at)?;
                let mut f = self.kit.pass(cx);
                for y in xs {
                    f = f.bind(|(), c| self.unchanged(at, y, c))?;
                }
                self.leave();
                f
            }
            ExprKind::Fresh(_) => {
                return gap(at, "UNCHANGED of a variable ENABLED primes apart");
            }
            ExprKind::Var(_)
            | ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
            | ExprKind::Local(_)
            | ExprKind::Label(_)
            | ExprKind::Primed(_)
            | ExprKind::Prime(_)
            | ExprKind::Call(..)
            | ExprKind::CallLocal(..)
            | ExprKind::Lambda(_)
            | ExprKind::OpRef(_)
            | ExprKind::Builtin(..)
            | ExprKind::And(_)
            | ExprKind::Or(_)
            | ExprKind::Not(_)
            | ExprKind::Implies(..)
            | ExprKind::Equiv(..)
            | ExprKind::Eq(..)
            | ExprKind::Neq(..)
            | ExprKind::In(..)
            | ExprKind::NotIn(..)
            | ExprKind::If(..)
            | ExprKind::Case(..)
            | ExprKind::Let(..)
            | ExprKind::Quant(..)
            | ExprKind::Choose(..)
            | ExprKind::SetEnum(_)
            | ExprKind::SetFilter(..)
            | ExprKind::SetMap(..)
            | ExprKind::FuncCons(..)
            | ExprKind::FuncSet(..)
            | ExprKind::Record(_)
            | ExprKind::RecordSet(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Product(_)
            | ExprKind::Unchanged(_)
            | ExprKind::SquareAct(..)
            | ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => {
                let same = self.same_value(at, e, cx)?;
                same.bind(|v, c| {
                    self.kit
                        .as_bool(at, &v, c)
                        .bind(|t, c| Ok(self.kit.guard(t, c)))
                })?
            }
        };
        Ok(f.rescope(&caller))
    }

    // ---- names ----

    /// `e` as TLC reads it to find the variable an assignment or an `UNCHANGED` names: a
    /// label, a LET, a zero-argument definition it does not hold as a value, an operator
    /// argument and a zero-argument LET definition each stand for their text in its own
    /// frame
    fn alias(&self, at: &Expr, e: &'p Expr, env: Env<'p>) -> R<(&'p Expr, Env<'p>)> {
        let (mut e, mut env) = (e, env);
        for _ in 0..CALL_DEPTH {
            let next = match &e.kind {
                ExprKind::Label(x) => Some((&**x, env.clone())),
                ExprKind::Let(g, body) => Some((&**body, let_frame(g, &env))),
                ExprKind::Call(id, args) if args.is_empty() => self.aliased_op(*id),
                ExprKind::Local(s) => self.aliased_slot(*s, &env),
                ExprKind::CallLocal(s, args) if args.is_empty() => self.aliased_slot(*s, &env),
                ExprKind::Call(..)
                | ExprKind::CallLocal(..)
                | ExprKind::Lit(_)
                | ExprKind::Const(_)
                | ExprKind::EvalError(_)
                | ExprKind::Unsupported(_)
                | ExprKind::Var(_)
                | ExprKind::Primed(_)
                | ExprKind::Prime(_)
                | ExprKind::Fresh(_)
                | ExprKind::Lambda(_)
                | ExprKind::OpRef(_)
                | ExprKind::Builtin(..)
                | ExprKind::And(_)
                | ExprKind::Or(_)
                | ExprKind::Not(_)
                | ExprKind::Implies(..)
                | ExprKind::Equiv(..)
                | ExprKind::Eq(..)
                | ExprKind::Neq(..)
                | ExprKind::In(..)
                | ExprKind::NotIn(..)
                | ExprKind::If(..)
                | ExprKind::Case(..)
                | ExprKind::Quant(..)
                | ExprKind::Choose(..)
                | ExprKind::SetEnum(_)
                | ExprKind::SetFilter(..)
                | ExprKind::SetMap(..)
                | ExprKind::FuncCons(..)
                | ExprKind::FuncSet(..)
                | ExprKind::Record(_)
                | ExprKind::RecordSet(_)
                | ExprKind::Except(..)
                | ExprKind::App(..)
                | ExprKind::Field(..)
                | ExprKind::Tuple(_)
                | ExprKind::Product(_)
                | ExprKind::Unchanged(_)
                | ExprKind::SquareAct(..)
                | ExprKind::AngleAct(..)
                | ExprKind::Compose(..)
                | ExprKind::Enabled(_)
                | ExprKind::Temporal(..) => None,
            };
            match next {
                Some((x, en)) => (e, env) = (x, en),
                None => return Ok((e, env)),
            }
        }
        gap(at, format!("names aliased more than {CALL_DEPTH} deep"))
    }

    /// The text a zero-argument global definition stands for, unless TLC holds it as a value
    fn aliased_op(&self, id: OpId) -> Option<(&'p Expr, Env<'p>)> {
        let op = &self.program.ops[id];
        let text = op.params.is_empty()
            && !kept(self.input, id)
            && !op.rec_fn
            && op.rec_dom_owner.is_none();
        text.then(|| (&op.body, Env::default()))
    }

    /// The text a local slot stands for: an operator argument, or a zero-argument definition
    fn aliased_slot(&self, s: LocalSlot, env: &Env<'p>) -> Option<(&'p Expr, Env<'p>)> {
        let (b, frame) = env.lookup(s)?;
        match b {
            Binding::Deferred { e, env } => Some((e, env)),
            Binding::Def { group, idx } => {
                let d = &group.defs[idx];
                d.params.is_empty().then_some((&d.body, frame))
            }
            Binding::Op(Closure::Global(id)) => self.aliased_op(id),
            Binding::Op(Closure::Def { group, idx, frame }) => {
                let d = &group.defs[idx];
                d.params.is_empty().then_some((&d.body, frame))
            }
            Binding::Op(Closure::Lambda(..)) | Binding::Val(_) => None,
        }
    }

    /// The variable `e` names once its aliases are followed, and whether primed
    fn var_of(
        &self,
        at: &Expr,
        e: &'p Expr,
        env: Env<'p>,
        primed: bool,
    ) -> R<Option<(VarId, bool)>> {
        let (e, env) = self.alias(at, e, env)?;
        match &e.kind {
            ExprKind::Var(v) => Ok(Some((*v, primed))),
            ExprKind::Primed(v) => match primed {
                true => gap(at, "a primed expression inside a prime"),
                false => Ok(Some((*v, true))),
            },
            ExprKind::Prime(x) => match primed {
                true => gap(at, "a primed expression inside a prime"),
                false => self.var_of(at, x, env, true),
            },
            ExprKind::Fresh(_) => gap(at, "a variable ENABLED primes apart"),
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
            | ExprKind::Local(_)
            | ExprKind::Label(_)
            | ExprKind::Call(..)
            | ExprKind::CallLocal(..)
            | ExprKind::Lambda(_)
            | ExprKind::OpRef(_)
            | ExprKind::Builtin(..)
            | ExprKind::And(_)
            | ExprKind::Or(_)
            | ExprKind::Not(_)
            | ExprKind::Implies(..)
            | ExprKind::Equiv(..)
            | ExprKind::Eq(..)
            | ExprKind::Neq(..)
            | ExprKind::In(..)
            | ExprKind::NotIn(..)
            | ExprKind::If(..)
            | ExprKind::Case(..)
            | ExprKind::Let(..)
            | ExprKind::Quant(..)
            | ExprKind::Choose(..)
            | ExprKind::SetEnum(_)
            | ExprKind::SetFilter(..)
            | ExprKind::SetMap(..)
            | ExprKind::FuncCons(..)
            | ExprKind::FuncSet(..)
            | ExprKind::Record(_)
            | ExprKind::RecordSet(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Tuple(_)
            | ExprKind::Product(_)
            | ExprKind::Unchanged(_)
            | ExprKind::SquareAct(..)
            | ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => Ok(None),
        }
    }

    /// The variable `a` assigns on the path `cx`: one it names primed in `Next`, unprimed in
    /// `Init`, which the path has not assigned yet; any other `a` makes its part a test
    fn target_var(&self, at: &Expr, a: &'p Expr, cx: &Cx<'p>) -> R<Option<VarId>> {
        Ok(match self.var_of(at, a, cx.env.clone(), false)? {
            Some((v, primed)) => {
                let wanted = match primed {
                    true => Target::Next,
                    false => Target::Init,
                };
                (cx.target() == wanted && cx.unassigned_target(v)).then_some(v)
            }
            None => None,
        })
    }
}

/// The one domain TLC keeps for the recursive function `owner`: the set startup kept, or,
/// where startup never applied the function, the set its constant bound evaluates to with no
/// error, pruned path or effect, as TLC's constant processing would keep it
pub(crate) fn kept_domain<'p>(input: &'p CompilerInput<'p>, owner: OpId) -> Option<CanonValue> {
    match input.startup.rec_doms.get(owner.index()) {
        Some(Some(sets)) => {
            return match sets.as_slice() {
                [Ok(s)] => Some(s.clone()),
                _ => None,
            };
        }
        Some(None) => {}
        None => return None,
    }
    let op = &input.program.ops[owner];
    if !op.startup.keeps_domain() || !op.params.is_empty() {
        return None;
    }
    let set = match &op.body.kind {
        ExprKind::FuncCons(binds, _) => match binds.as_slice() {
            [b] if b.n == 1 && !b.tuple => &b.set,
            _ => return None,
        },
        ExprKind::Lit(_)
        | ExprKind::Const(_)
        | ExprKind::EvalError(_)
        | ExprKind::Unsupported(_)
        | ExprKind::Local(_)
        | ExprKind::Label(_)
        | ExprKind::Var(_)
        | ExprKind::Primed(_)
        | ExprKind::Prime(_)
        | ExprKind::Fresh(_)
        | ExprKind::Call(..)
        | ExprKind::CallLocal(..)
        | ExprKind::Lambda(_)
        | ExprKind::OpRef(_)
        | ExprKind::Builtin(..)
        | ExprKind::And(_)
        | ExprKind::Or(_)
        | ExprKind::Not(_)
        | ExprKind::Implies(..)
        | ExprKind::Equiv(..)
        | ExprKind::Eq(..)
        | ExprKind::Neq(..)
        | ExprKind::In(..)
        | ExprKind::NotIn(..)
        | ExprKind::If(..)
        | ExprKind::Case(..)
        | ExprKind::Let(..)
        | ExprKind::Quant(..)
        | ExprKind::Choose(..)
        | ExprKind::SetEnum(_)
        | ExprKind::SetFilter(..)
        | ExprKind::SetMap(..)
        | ExprKind::FuncSet(..)
        | ExprKind::Record(_)
        | ExprKind::RecordSet(_)
        | ExprKind::Except(..)
        | ExprKind::App(..)
        | ExprKind::Field(..)
        | ExprKind::Tuple(_)
        | ExprKind::Product(_)
        | ExprKind::Unchanged(_)
        | ExprKind::SquareAct(..)
        | ExprKind::AngleAct(..)
        | ExprKind::Compose(..)
        | ExprKind::Enabled(_)
        | ExprKind::Temporal(..) => return None,
    };
    let flow = Rules::new(input).eval(set, Cx::state(Vec::new())).ok()?;
    let ends = flow.len();
    let s = flow.summary();
    if s.may_fault || s.effects.any() || ends != 1 {
        return None;
    }
    let (v, _) = flow.returns().next()?;
    match v {
        Val::Canon(c) => match c.node() {
            Node::Set(_) => Some(c),
            Node::Bool(_)
            | Node::Int(_)
            | Node::Str(_)
            | Node::Model(_)
            | Node::Seq(_)
            | Node::Rec(_)
            | Node::Fun(_) => None,
        },
        Val::Int(_) | Val::Seq { .. } | Val::Set { .. } | Val::Lazy(_) => None,
    }
}

/// The frame of a LET's definitions
fn let_frame<'p>(g: &'p LetGroup, env: &Env<'p>) -> Env<'p> {
    env.push(
        (0..g.defs.len())
            .map(|idx| Binding::Def { group: g, idx })
            .collect(),
    )
}

/// A tuple bound is followed only over a set whose every member is proven a tuple by its
/// text: a product, or an enumeration of tuples
fn tuple_proven(b: &Bind) -> R<()> {
    let proven = match &b.set.kind {
        ExprKind::Product(_) => true,
        ExprKind::SetEnum(xs) => xs.iter().all(|x| match &x.kind {
            ExprKind::Tuple(_) => true,
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
            | ExprKind::Local(_)
            | ExprKind::Label(_)
            | ExprKind::Var(_)
            | ExprKind::Primed(_)
            | ExprKind::Prime(_)
            | ExprKind::Fresh(_)
            | ExprKind::Call(..)
            | ExprKind::CallLocal(..)
            | ExprKind::Lambda(_)
            | ExprKind::OpRef(_)
            | ExprKind::Builtin(..)
            | ExprKind::And(_)
            | ExprKind::Or(_)
            | ExprKind::Not(_)
            | ExprKind::Implies(..)
            | ExprKind::Equiv(..)
            | ExprKind::Eq(..)
            | ExprKind::Neq(..)
            | ExprKind::In(..)
            | ExprKind::NotIn(..)
            | ExprKind::If(..)
            | ExprKind::Case(..)
            | ExprKind::Let(..)
            | ExprKind::Quant(..)
            | ExprKind::Choose(..)
            | ExprKind::SetEnum(_)
            | ExprKind::SetFilter(..)
            | ExprKind::SetMap(..)
            | ExprKind::FuncCons(..)
            | ExprKind::FuncSet(..)
            | ExprKind::Record(_)
            | ExprKind::RecordSet(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Product(_)
            | ExprKind::Unchanged(_)
            | ExprKind::SquareAct(..)
            | ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => false,
        }),
        ExprKind::Lit(_)
        | ExprKind::Const(_)
        | ExprKind::EvalError(_)
        | ExprKind::Unsupported(_)
        | ExprKind::Local(_)
        | ExprKind::Label(_)
        | ExprKind::Var(_)
        | ExprKind::Primed(_)
        | ExprKind::Prime(_)
        | ExprKind::Fresh(_)
        | ExprKind::Call(..)
        | ExprKind::CallLocal(..)
        | ExprKind::Lambda(_)
        | ExprKind::OpRef(_)
        | ExprKind::Builtin(..)
        | ExprKind::And(_)
        | ExprKind::Or(_)
        | ExprKind::Not(_)
        | ExprKind::Implies(..)
        | ExprKind::Equiv(..)
        | ExprKind::Eq(..)
        | ExprKind::Neq(..)
        | ExprKind::In(..)
        | ExprKind::NotIn(..)
        | ExprKind::If(..)
        | ExprKind::Case(..)
        | ExprKind::Let(..)
        | ExprKind::Quant(..)
        | ExprKind::Choose(..)
        | ExprKind::SetFilter(..)
        | ExprKind::SetMap(..)
        | ExprKind::FuncCons(..)
        | ExprKind::FuncSet(..)
        | ExprKind::Record(_)
        | ExprKind::RecordSet(_)
        | ExprKind::Except(..)
        | ExprKind::App(..)
        | ExprKind::Field(..)
        | ExprKind::Tuple(_)
        | ExprKind::Unchanged(_)
        | ExprKind::SquareAct(..)
        | ExprKind::AngleAct(..)
        | ExprKind::Compose(..)
        | ExprKind::Enabled(_)
        | ExprKind::Temporal(..) => false,
    };
    match proven {
        true => Ok(()),
        false => gap(
            &b.set,
            "a tuple bound over a set whose members are not proven tuples by its text",
        ),
    }
}

fn matches_lazy(v: &Val) -> bool {
    match v {
        Val::Lazy(_) => true,
        Val::Canon(_) | Val::Int(_) | Val::Seq { .. } | Val::Set { .. } => false,
    }
}

/// Every choice of one member from each list, the first list outermost, none past
/// [`MEMBER_LIMIT`]
fn combos(at: &Expr, lists: &[Rc<NormalizedMembers>]) -> R<Vec<Vec<CanonValue>>> {
    let mut out: Vec<Vec<CanonValue>> = vec![Vec::new()];
    for l in lists {
        let ms = l.members();
        if out.len().saturating_mul(ms.len()) > MEMBER_LIMIT {
            return too_large(
                at,
                "the contexts of a bound",
                out.len().saturating_mul(ms.len()),
            );
        }
        out = out
            .into_iter()
            .flat_map(|prefix| {
                ms.iter().map(move |m| {
                    let mut p = prefix.clone();
                    p.push(m.clone());
                    p
                })
            })
            .collect();
    }
    Ok(out)
}

struct ResolvedConstructor<'p> {
    scope: Option<LocalSlot>,
    target: &'p Expr,
    binds: &'p [Bind],
    body: &'p Expr,
}

/// Resolve a constructor in its defining frame. The private application helper
/// already had its domain checked at selection, so only its result remains
fn constructor<'p>(f: &'p Expr, env: &Env<'p>) -> Option<ResolvedConstructor<'p>> {
    if let ExprKind::FuncCons(binds, body) = &f.kind {
        return Some(ResolvedConstructor {
            scope: None,
            target: f,
            binds,
            body,
        });
    }
    let ExprKind::Local(slot) = f.kind else {
        return None;
    };
    let (Binding::Def { group, idx }, _) = env.lookup(slot)? else {
        return None;
    };
    let def = &group.defs[idx];
    if !def.params.is_empty() {
        return None;
    }
    let ExprKind::FuncCons(binds, body) = &def.body.kind else {
        return None;
    };
    let mut result = body.as_ref();
    if let ExprKind::CallLocal(helper, _) = &body.kind
        && helper.depth == 1
        && let Some(app) = group.defs.get(helper.idx as usize)
        && app.name.strip_suffix("!app") == Some(&def.name)
    {
        result = app.body.function_result()?;
    }
    Some(ResolvedConstructor {
        scope: Some(slot),
        target: &def.body,
        binds,
        body: result,
    })
}
