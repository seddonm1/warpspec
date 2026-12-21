//! Sets where TLC does not simply list them: the domains of bounds and the iteration over
//! them, the stream `x' \in S` assigns from, and membership in a set TLC tests by its
//! definition
//!
//! - Every bound's domain is evaluated once, in source order (a bound that shares the set
//!   before it reuses it), and checked to be enumerable before the next is evaluated, as TLC's
//!   `ContextEnumerator` does; its contexts run with the first bound varying fastest, and a
//!   tuple bound is destructured only when its context is reached.
//! - `x' \in S` assigns the members of S in the order TLC's `elements()` gives them: a union
//!   of two reducible sets normalizes as any set does, one with a single reducible side puts
//!   that side first (repeats included), and one with two lazy sides keeps written order,
//!   while a quantifier ranges over the normalized set.
//! - Membership in `Nat`, `Int`, an interval, `SUBSET`, a function set, a record set or a
//!   filter evaluates the set's parts once, eagerly, and then tests the member against them,
//!   so a range or a field set with effects runs once; a filter over a set TLC reduces (an
//!   enumeration, an interval, a map, or a filter of one) is computed whole first, one over
//!   any other set tests the member alone

#![deny(clippy::wildcard_enum_match_arm)]

use warpspec_abi::FaultCause;
use warpspec_sema::evaluation::Entry;
use warpspec_sema::hir::{Bind, BuiltinId, Expr, ExprId, ExprKind};
use warpspec_value::canon::{CanonValue, Node, OpError, Reader, ops};

use super::env::{Bound, Callable, Env, let_frame, lookup, push};
use super::value::Demand;
use super::{
    Halt, MAX_UNROLL, R, Spec, St, members, model_member, sorts, static_bool, too_large,
    unsupported,
};
use crate::pipeline::analysis::{Application, OperatorCall};
use crate::pipeline::core_ir::{
    Bound as PlanBound, CoreBinOp, CoreExpr, CoreUnOp, CoreVal, IterPlan, Sort,
};
use crate::pipeline::types::DeclineReason;

/// The members `x' \in S` assigns, in TLC's order
pub(super) enum Stream {
    /// Known at compile time, repeats included
    Static(Vec<CanonValue>),
    /// A set known only at run time, whose members a loop visits in TLC's order
    Dynamic(CoreVal),
}

/// `env` with one frame per element of `frames`, in order
pub(super) fn push_frames<'a>(env: &Env<'a>, frames: Vec<Vec<Bound<'a>>>) -> Env<'a> {
    frames.into_iter().fold(env.clone(), |en, f| push(&en, f))
}

/// How TLC holds the value a set expression evaluates to, which decides whether a filter over
/// it is computed whole or tested one member at a time
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// An enumeration or interval (TLC's `Reducible` values): a filter over it is computed
    Reducible,
    /// A set TLC keeps lazily: a filter over it tests each member alone
    Lazy,
    /// A value whose form depends on how it was built (a variable, a constant)
    Unknown,
}

/// A set as membership tests it, its parts evaluated
enum SetVal<'a> {
    Value(CoreVal),
    Listed(Vec<CoreVal>),
    Nat,
    Int,
    Interval(CoreVal, CoreVal),
    Subset(Box<SetVal<'a>>),
    FuncSet(Box<SetVal<'a>>, Box<SetVal<'a>>),
    RecordSet(Vec<(CanonValue, SetVal<'a>)>),
    Product(Vec<SetVal<'a>>),
    /// `{x \in base : pred}` over a proven lazy base, tested one member at a time
    Filter {
        base: Box<SetVal<'a>>,
        pred: &'a Expr,
        env: Env<'a>,
    },
}

impl<'a> Spec<'a> {
    /// Each bound's domain, evaluated once in source order, each checked enumerable before
    /// the next is evaluated
    pub(super) fn bind_sets(
        &mut self,
        binds: &'a [Bind],
        env: &Env<'a>,
        st: &St,
        id: Option<ExprId>,
    ) -> R<Vec<CoreVal>> {
        let mut sets: Vec<CoreVal> = Vec::with_capacity(binds.len());
        for b in binds {
            let s = match sets.last() {
                Some(prev) if b.shares_set => prev.clone(),
                Some(_) | None => {
                    let v = self.value(&b.set, env, st)?;
                    self.enumerable(v, id)?
                }
            };
            sets.push(s);
        }
        Ok(sets)
    }

    /// `v` as a domain TLC can enumerate, its error for one it cannot
    pub(super) fn enumerable(&mut self, v: CoreVal, id: Option<ExprId>) -> R<CoreVal> {
        match &v {
            CoreVal::Static(c) => {
                self.set_members(c, id)?;
                Ok(v)
            }
            CoreVal::Dynamic(_, Sort::Set(_)) => Ok(v),
            CoreVal::Dynamic(_, Sort::Dynamic) => {
                unsupported("a bound whose domain's shape varies across states")
            }
            CoreVal::Dynamic(
                _,
                Sort::Bottom
                | Sort::Bool
                | Sort::Int
                | Sort::Str
                | Sort::Model
                | Sort::Seq(_)
                | Sort::Tuple(_)
                | Sort::Record(_)
                | Sort::Function { .. },
            ) => self.fail(
                FaultCause::EvalError,
                "TLC encountered a non-enumerable quantifier bound".into(),
                id,
            ),
        }
    }

    /// The contexts of bounds over the static `sets`, in TLC's `ContextEnumerator` order (the
    /// first bound varies fastest), each the member of each set
    pub(super) fn contexts(&mut self, sets: &[CanonValue]) -> R<Vec<Vec<CanonValue>>> {
        let dims = sets
            .iter()
            .map(|s| self.set_members(s, None))
            .collect::<R<_>>()?;
        let rows = ops::product_rows(dims, MAX_UNROLL, "the contexts of a bound");
        Ok(self.op(rows, FaultCause::EvalError, None)?.collect())
    }

    pub(super) fn set_members<'v>(
        &mut self,
        set: &'v CanonValue,
        id: Option<ExprId>,
    ) -> R<&'v [CanonValue]> {
        self.op(
            ops::set_members(&Reader, set, "enumeration"),
            FaultCause::EvalError,
            id,
        )
    }

    /// The frames one context of `binds` pushes, each tuple bound destructured now, TLC's
    /// error for a member of another length
    pub(super) fn bind_frames(
        &mut self,
        binds: &'a [Bind],
        ctx: &[CanonValue],
        id: Option<ExprId>,
    ) -> R<Vec<Vec<Bound<'a>>>> {
        let mut frames = Vec::with_capacity(binds.len());
        for (b, x) in binds.iter().zip(ctx) {
            frames.push(self.bind_slots(b, x, id)?);
        }
        Ok(frames)
    }

    fn bind_slots(&mut self, b: &Bind, x: &CanonValue, id: Option<ExprId>) -> R<Vec<Bound<'a>>> {
        if !b.tuple {
            return Ok(vec![Bound::Val(CoreVal::Static(x.clone()))]);
        }
        match super::tuple_parts(x) {
            Some(xs) if xs.len() == b.n as usize => Ok(xs
                .into_iter()
                .map(|c| Bound::Val(CoreVal::Static(c)))
                .collect()),
            Some(_) | None => self.fail(
                FaultCause::EvalError,
                format!("Attempted to bind a tuple of {} names to {x}", b.n),
                id,
            ),
        }
    }

    /// The plan of a loop over `sets`, none a tuple bound, with the environment its body
    /// reads each member in
    pub(super) fn plan(
        &mut self,
        binds: &'a [Bind],
        sets: Vec<CoreVal>,
        env: &Env<'a>,
    ) -> (IterPlan, Env<'a>) {
        let mut bounds = Vec::with_capacity(binds.len());
        let mut benv = env.clone();
        for set in sets {
            let sort = sorts::elem(&sorts::of(&set));
            let elem = self.b.fresh_temp(sort.clone());
            benv = push(
                &benv,
                vec![Bound::Val(CoreVal::Dynamic(elem, sort.clone()))],
            );
            bounds.push(PlanBound {
                elem,
                sort,
                domain: set,
            });
        }
        (IterPlan { bounds }, benv)
    }

    /// The members `x' \in e` assigns, in TLC's order
    pub(super) fn stream(&mut self, e: &'a Expr, env: &Env<'a>, st: &St) -> R<Stream> {
        let Some((e, source)) = self.set_source(e, env, 32) else {
            return unsupported("an assignment through deeply nested set definitions");
        };
        let env = &source;
        let id = Some(e.id());
        // evaluating the call as a canonical set would discard repeated assignments
        if let ExprKind::Call(_, args) = &e.kind
            && !args.is_empty()
            && let Application::LazyOperator(OperatorCall::Global(op, args)) =
                self.applications.get(e.id(), Entry::Value)?
        {
            let (body, inner) = self.call_frame(&Callable::Global(*op), args, env)?;
            return self.unfold(|s| s.stream(body, &inner, st));
        }
        if let ExprKind::Builtin(BuiltinId::BigUnion, args) = &e.kind
            && let [arg] = args.as_slice()
        {
            match self.big_union_class(arg, env) {
                Class::Reducible => return self.whole_stream(e, env, st),
                Class::Unknown => return unsupported("UNION with unknown enumeration order"),
                Class::Lazy => {
                    // normalize the outer set once, but keep overlaps between its members
                    let Stream::Static(sets) = self.whole_stream(arg, env, st)? else {
                        return unsupported("UNION known only at run time");
                    };
                    let mut out = Vec::new();
                    for set in sets {
                        let Some(xs) = members(&set) else {
                            return unsupported("a non-set member of UNION");
                        };
                        out.extend(xs);
                        if out.len() > MAX_UNROLL {
                            return too_large("UNION", Some(out.len()), id);
                        }
                    }
                    return Ok(Stream::Static(out));
                }
            }
        }
        if let ExprKind::Builtin(BuiltinId::Union, args) = &e.kind
            && let [a, b] = args.as_slice()
        {
            // TLC evaluates `\cup`'s left operand before its right, then asks the first side
            // that reduces to take the other: two that reduce make one normalized set; one
            // that reduces goes first in a lazy union (duplicates included); neither keeps
            // written order
            let swapped = match (self.class(a, env), self.class(b, env)) {
                (Class::Reducible, Class::Reducible) => return self.whole_stream(e, env, st),
                (Class::Reducible | Class::Lazy, Class::Lazy) => false,
                (Class::Lazy, Class::Reducible) => {
                    if self.has_effects(a, env) {
                        return Err(Halt::Decline(DeclineReason::IdentitySensitive {
                            op: None,
                            expr: id,
                            why: "an assignment from a union whose lazy left operand has effects \
                                  that may interleave with enumerating the right operand"
                                .into(),
                        }));
                    }
                    true
                }
                (Class::Unknown, Class::Reducible | Class::Lazy | Class::Unknown)
                | (Class::Reducible | Class::Lazy, Class::Unknown) => {
                    return Err(Halt::Decline(DeclineReason::IdentitySensitive {
                        op: None,
                        expr: id,
                        why: "an assignment from a union whose side TLC may or may not hold \
                              reduced, which decides the order it enumerates"
                            .into(),
                    }));
                }
            };
            let x = self.stream(a, env, st)?;
            let y = self.stream(b, env, st)?;
            return match (x, y) {
                (Stream::Static(mut p), Stream::Static(mut q)) => {
                    let out = if swapped {
                        q.extend(p);
                        q
                    } else {
                        p.extend(q);
                        p
                    };
                    if out.len() > MAX_UNROLL {
                        return too_large("a union", Some(out.len()), id);
                    }
                    Ok(Stream::Static(out))
                }
                (
                    Stream::Static(_) | Stream::Dynamic(_),
                    Stream::Static(_) | Stream::Dynamic(_),
                ) => unsupported("an assignment from a union known only at run time"),
            };
        }
        self.whole_stream(e, env, st)
    }

    /// The members of the set `e` evaluates to, in the order TLC enumerates a normalized set
    fn whole_stream(&mut self, e: &'a Expr, env: &Env<'a>, st: &St) -> R<Stream> {
        let id = Some(e.id());
        let v = self.value_by(e, env, st, Demand::Assignment)?;
        match self.enumerable(v, id)? {
            CoreVal::Static(c) => {
                let ms = self.set_members(&c, id)?;
                if ms.len() > MAX_UNROLL {
                    return too_large("an assignment's members", Some(ms.len()), id);
                }
                Ok(Stream::Static(ms.to_vec()))
            }
            v @ CoreVal::Dynamic(..) => Ok(Stream::Dynamic(v)),
        }
    }

    /// Follow transparent wrappers before deciding how TLC enumerates a set
    fn set_source(&self, e: &'a Expr, env: &Env<'a>, depth: usize) -> Option<(&'a Expr, Env<'a>)> {
        let next = depth.checked_sub(1)?;
        match &e.kind {
            ExprKind::Label(x) => self.set_source(x, env, next),
            ExprKind::Let(g, body) => self.set_source(body, &let_frame(g, env), next),
            ExprKind::Local(slot) => match lookup(env, *slot) {
                Some((Bound::Lazy(x, xenv), _)) => self.set_source(x, &xenv, next),
                Some((Bound::Let(def), at))
                    if def.params.is_empty() && !self.has_effects(&def.body, &at) =>
                {
                    self.set_source(&def.body, &at, next)
                }
                Some((Bound::Let(_) | Bound::Op(_) | Bound::Val(_), _)) | None => {
                    Some((e, env.clone()))
                }
            },
            ExprKind::Call(op, args) if args.is_empty() => {
                let def = &self.input.program.ops[*op];
                if def.params.is_empty() && !def.rec_fn && !self.has_effects(&def.body, &None) {
                    self.set_source(&def.body, &None, next)
                } else {
                    Some((e, env.clone()))
                }
            }
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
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
            | ExprKind::Temporal(..) => Some((e, env.clone())),
        }
    }

    /// Only an enumeration of enumerations is flattened eagerly by UnionValue.union
    fn big_union_class(&self, arg: &'a Expr, env: &Env<'a>) -> Class {
        let Some((outer, at)) = self.set_source(arg, env, 32) else {
            return Class::Unknown;
        };
        let ExprKind::SetEnum(sets) = &outer.kind else {
            return Class::Unknown;
        };
        let mut class = Class::Reducible;
        for set in sets {
            let Some((member, _)) = self.set_source(set, &at, 32) else {
                return Class::Unknown;
            };
            if matches!(member.kind, ExprKind::Builtin(BuiltinId::Range, _)) {
                class = Class::Lazy;
            } else if !matches!(member.kind, ExprKind::SetEnum(_)) {
                return Class::Unknown;
            }
        }
        class
    }

    /// The members `x' \subseteq S` assigns: each subset of S
    pub(super) fn subsets(
        &mut self,
        s: &'a Expr,
        env: &Env<'a>,
        st: &St,
        id: Option<ExprId>,
    ) -> R<Stream> {
        match self.value(s, env, st)? {
            CoreVal::Static(c) => {
                if let Some(n) = members(&c).map(|m| m.len()).filter(|&n| n > 12) {
                    return too_large("SUBSET of a set", Some(n), id);
                }
                let all = ops::subset::<_, OpError>(self.tree, &c);
                let all = self.op(all, FaultCause::EvalError, id)?;
                Ok(Stream::Static(self.set_members(&all, id)?.to_vec()))
            }
            CoreVal::Dynamic(..) => unsupported("the subsets of a set known only at run time"),
        }
    }

    /// Whether `x` is in the set `s` denotes, its parts evaluated once
    pub(super) fn member_of(
        &mut self,
        x: CoreVal,
        s: &'a Expr,
        env: &Env<'a>,
        st: &St,
    ) -> R<CoreVal> {
        let sv = self.set_val(s, env, st)?;
        self.member(x, &sv, st, Some(s.id()))
    }

    fn set_val(&mut self, e: &'a Expr, env: &Env<'a>, st: &St) -> R<SetVal<'a>> {
        let id = Some(e.id());
        if let ExprKind::Call(..) = &e.kind
            && let Application::LazyOperator(OperatorCall::Global(op, args)) =
                self.applications.get(e.id(), Entry::Value)?
        {
            let (body, inner) = self.call_frame(&Callable::Global(*op), args, env)?;
            return self.unfold(|s| s.set_val(body, &inner, st));
        }
        match &e.kind {
            ExprKind::Builtin(BuiltinId::Nat, args) if args.is_empty() => Ok(SetVal::Nat),
            ExprKind::Builtin(BuiltinId::IntSet, args) if args.is_empty() => Ok(SetVal::Int),
            ExprKind::Builtin(BuiltinId::Range, args) if args.len() == 2 => {
                let lo = self.value(&args[0], env, st)?;
                let lo = self.integer(lo, id)?;
                let hi = self.value(&args[1], env, st)?;
                let hi = self.integer(hi, id)?;
                Ok(SetVal::Interval(lo, hi))
            }
            ExprKind::Builtin(BuiltinId::Subset, args) if args.len() == 1 => {
                Ok(SetVal::Subset(Box::new(self.set_val(&args[0], env, st)?)))
            }
            ExprKind::FuncSet(d, r) => {
                let d = self.set_val(d, env, st)?;
                // evaluate a listed range once, without packing a temporary set whose
                // members need not occur in any stored set's universe
                let r = if let ExprKind::SetEnum(xs) = &r.kind {
                    let values = xs
                        .iter()
                        .map(|x| self.value(x, env, st))
                        .collect::<R<Vec<_>>>()?;
                    if values.iter().all(|v| matches!(v, CoreVal::Static(_))) {
                        SetVal::Value(self.make_set(values, Some(r.id()))?)
                    } else {
                        self.set_budget(values.len())?;
                        self.member_sort(&values, Some(r.id()))?;
                        SetVal::Listed(values)
                    }
                } else {
                    self.set_val(r, env, st)?
                };
                Ok(SetVal::FuncSet(Box::new(d), Box::new(r)))
            }
            ExprKind::RecordSet(fs) => {
                let mut out = Vec::with_capacity(fs.len());
                for (n, x) in fs {
                    let name = self.string(*n)?;
                    out.push((name, self.set_val(x, env, st)?));
                }
                Ok(SetVal::RecordSet(out))
            }
            ExprKind::Product(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(self.set_val(p, env, st)?);
                }
                Ok(SetVal::Product(out))
            }
            ExprKind::Builtin(
                BuiltinId::Union | BuiltinId::Intersect | BuiltinId::SetMinus,
                args,
            ) if args.len() == 2 => match (self.class(&args[0], env), self.class(&args[1], env)) {
                (Class::Reducible, Class::Reducible) => Ok(SetVal::Value(self.value(e, env, st)?)),
                _ => Err(Halt::Decline(DeclineReason::IdentitySensitive {
                    op: None,
                    expr: Some(e.id()),
                    why: "membership in a set combination with a non-reducible operand".into(),
                })),
            },
            ExprKind::Builtin(BuiltinId::BigUnion, args) if args.len() == 1 => {
                Err(Halt::Decline(DeclineReason::IdentitySensitive {
                    op: None,
                    expr: Some(e.id()),
                    why: "membership in a lazy UNION set".into(),
                }))
            }
            ExprKind::SetFilter(b, p) if !b.tuple => match self.class(&b.set, env) {
                Class::Reducible => {
                    let v = self.value(e, env, st)?;
                    Ok(SetVal::Value(v))
                }
                Class::Lazy => {
                    let base = self.set_val(&b.set, env, st)?;
                    Ok(SetVal::Filter {
                        base: Box::new(base),
                        pred: p,
                        env: env.clone(),
                    })
                }
                Class::Unknown => Err(Halt::Decline(DeclineReason::IdentitySensitive {
                    op: None,
                    expr: Some(e.id()),
                    why: "a filter over a set whose form TLC decides".into(),
                })),
            },
            ExprKind::Label(x) => self.set_val(x, env, st),
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
            | ExprKind::Local(_)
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
            | ExprKind::Record(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Tuple(_)
            | ExprKind::Unchanged(_)
            | ExprKind::SquareAct(..)
            | ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => Ok(SetVal::Value(self.value(e, env, st)?)),
        }
    }

    /// Whether TLC reduces the set `e` evaluates to (an enumeration, an interval, a map, or a
    /// filter of one), computing a filter over it whole
    pub(super) fn reduces(&self, e: &'a Expr, env: &Env<'a>) -> bool {
        self.class(e, env) == Class::Reducible
    }

    /// How TLC holds the set `e` evaluates to
    fn class(&self, e: &'a Expr, env: &Env<'a>) -> Class {
        self.class_at(e, env, 32)
    }

    fn class_at(&self, e: &'a Expr, env: &Env<'a>, depth: usize) -> Class {
        let Some(next) = depth.checked_sub(1) else {
            return Class::Unknown;
        };
        match &e.kind {
            ExprKind::SetEnum(_) | ExprKind::SetMap(..) => Class::Reducible,
            ExprKind::Builtin(BuiltinId::Range, _) => Class::Reducible,
            ExprKind::Builtin(BuiltinId::BigUnion, args) if args.len() == 1 => {
                self.big_union_class(&args[0], env)
            }
            ExprKind::SetFilter(b, _) => self.class_at(&b.set, env, next),
            // TLC asks the side that reduces to compute these: `\cup` reduces only when both
            // sides do, `\cap` when either does, and `\` when its left side does
            ExprKind::Builtin(BuiltinId::Union, args) if args.len() == 2 => {
                match (
                    self.class_at(&args[0], env, next),
                    self.class_at(&args[1], env, next),
                ) {
                    (Class::Reducible, Class::Reducible) => Class::Reducible,
                    (Class::Lazy, Class::Reducible | Class::Lazy | Class::Unknown)
                    | (Class::Reducible | Class::Unknown, Class::Lazy) => Class::Lazy,
                    (Class::Reducible | Class::Unknown, Class::Unknown)
                    | (Class::Unknown, Class::Reducible) => Class::Unknown,
                }
            }
            ExprKind::Builtin(BuiltinId::Intersect, args) if args.len() == 2 => {
                match (
                    self.class_at(&args[0], env, next),
                    self.class_at(&args[1], env, next),
                ) {
                    (Class::Reducible, Class::Reducible | Class::Lazy | Class::Unknown)
                    | (Class::Lazy | Class::Unknown, Class::Reducible) => Class::Reducible,
                    (Class::Lazy, Class::Lazy) => Class::Lazy,
                    (Class::Lazy | Class::Unknown, Class::Unknown)
                    | (Class::Unknown, Class::Lazy) => Class::Unknown,
                }
            }
            ExprKind::Builtin(BuiltinId::SetMinus, args) if args.len() == 2 => {
                self.class_at(&args[0], env, next)
            }
            ExprKind::Builtin(
                BuiltinId::Subset
                | BuiltinId::Union
                | BuiltinId::Intersect
                | BuiltinId::SetMinus
                | BuiltinId::Nat
                | BuiltinId::IntSet,
                _,
            )
            | ExprKind::FuncSet(..)
            | ExprKind::RecordSet(_)
            | ExprKind::Product(_) => Class::Lazy,
            ExprKind::Label(x) => self.class_at(x, env, next),
            ExprKind::Let(g, body) => self.class_at(body, &let_frame(g, env), next),
            ExprKind::Local(slot) => match lookup(env, *slot) {
                Some((Bound::Lazy(x, xenv), _)) => self.class_at(x, &xenv, next),
                Some((Bound::Let(def), at)) if def.params.is_empty() => {
                    self.class_at(&def.body, &at, next)
                }
                Some((Bound::Let(_) | Bound::Op(_) | Bound::Val(_), _)) | None => Class::Unknown,
            },
            ExprKind::Call(op, args) if args.is_empty() => {
                let def = &self.input.program.ops[*op];
                if def.params.is_empty() && !def.rec_fn {
                    self.class_at(&def.body, &None, next)
                } else {
                    Class::Unknown
                }
            }
            ExprKind::Lit(_)
            | ExprKind::Const(_)
            | ExprKind::EvalError(_)
            | ExprKind::Unsupported(_)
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
            | ExprKind::Quant(..)
            | ExprKind::Choose(..)
            | ExprKind::FuncCons(..)
            | ExprKind::Record(_)
            | ExprKind::Except(..)
            | ExprKind::App(..)
            | ExprKind::Field(..)
            | ExprKind::Tuple(_)
            | ExprKind::Unchanged(_)
            | ExprKind::SquareAct(..)
            | ExprKind::AngleAct(..)
            | ExprKind::Compose(..)
            | ExprKind::Enabled(_)
            | ExprKind::Temporal(..) => Class::Unknown,
        }
    }

    fn member(&mut self, x: CoreVal, s: &SetVal<'a>, st: &St, id: Option<ExprId>) -> R<CoreVal> {
        match s {
            SetVal::Value(set) => self.contains(x, set.clone(), id),
            SetVal::Listed(values) => {
                let mut found = self.bool(false);
                for v in values {
                    found = self.short(false, found, |s| s.eq(x.clone(), v.clone(), id))?;
                }
                Ok(found)
            }
            SetVal::Nat | SetVal::Int => {
                let Some(i) = self.int_member(&x, id)? else {
                    return Ok(self.bool(false));
                };
                match s {
                    SetVal::Nat => {
                        let zero = CoreVal::Static(self.tree.int(0));
                        self.compare(CoreBinOp::Ge, i, zero, id)
                    }
                    SetVal::Int
                    | SetVal::Interval(..)
                    | SetVal::Value(_)
                    | SetVal::Listed(_)
                    | SetVal::Subset(_)
                    | SetVal::FuncSet(..)
                    | SetVal::RecordSet(_)
                    | SetVal::Product(_)
                    | SetVal::Filter { .. } => Ok(self.bool(true)),
                }
            }
            SetVal::Interval(lo, hi) => {
                // TLC's IntervalValue.member returns FALSE for any value when hi < lo
                let non_empty = self.compare(CoreBinOp::Le, lo.clone(), hi.clone(), id)?;
                self.short(true, non_empty, |s| {
                    let Some(i) = s.int_member(&x, id)? else {
                        return Ok(s.bool(false));
                    };
                    let ge = s.compare(CoreBinOp::Ge, i.clone(), lo.clone(), id)?;
                    let le = s.compare(CoreBinOp::Le, i, hi.clone(), id)?;
                    Ok(s.connect(true, ge, le))
                })
            }
            SetVal::Subset(base) => {
                let b = match &**base {
                    SetVal::Value(b) => b.clone(),
                    SetVal::Interval(CoreVal::Static(lo), CoreVal::Static(hi)) => {
                        let (Node::Int(a), Node::Int(b)) = (lo.node(), hi.node()) else {
                            return unsupported(
                                "membership in the subsets of a non-integer interval",
                            );
                        };
                        let n = (i64::from(b) - i64::from(a) + 1).max(0) as usize;
                        if n > MAX_UNROLL {
                            return too_large("an interval", Some(n), id);
                        }
                        let elems: Vec<CanonValue> = (a..=b).map(|i| self.tree.int(i)).collect();
                        CoreVal::Static(self.op(self.tree.set(elems), FaultCause::EvalError, id)?)
                    }
                    SetVal::Nat
                    | SetVal::Int
                    | SetVal::Interval(..)
                    | SetVal::Listed(_)
                    | SetVal::Subset(_)
                    | SetVal::FuncSet(..)
                    | SetVal::RecordSet(_)
                    | SetVal::Product(_)
                    | SetVal::Filter { .. } => {
                        return unsupported("membership in the subsets of a set TLC keeps lazily");
                    }
                };
                match (&x, sorts::of(&x)) {
                    (CoreVal::Static(c), _) if members(c).is_none() => self.fail(
                        FaultCause::EvalError,
                        format!("Attempted to check if the value {c} is in a powerset"),
                        id,
                    ),
                    (_, Sort::Set(_)) | (CoreVal::Static(_), _) => self.subseteq(x, b, id),
                    (CoreVal::Dynamic(..), _) => {
                        unsupported("membership in a powerset of a value that may be no set")
                    }
                }
            }
            SetVal::FuncSet(d, r) => {
                let dom_c = match &**d {
                    SetVal::Value(CoreVal::Static(c)) => c.clone(),
                    SetVal::Value(CoreVal::Dynamic(..)) => {
                        return unsupported("a function set over a domain known only at run time");
                    }
                    SetVal::Interval(CoreVal::Static(lo), CoreVal::Static(hi)) => {
                        let (Node::Int(a), Node::Int(b)) = (lo.node(), hi.node()) else {
                            return unsupported("a function set over a non-integer interval");
                        };
                        let n = (i64::from(b) - i64::from(a) + 1).max(0) as usize;
                        if n > MAX_UNROLL {
                            return too_large("an interval", Some(n), id);
                        }
                        let elems: Vec<CanonValue> = (a..=b).map(|i| self.tree.int(i)).collect();
                        self.op(self.tree.set(elems), FaultCause::EvalError, id)?
                    }
                    SetVal::Nat
                    | SetVal::Int
                    | SetVal::Interval(..)
                    | SetVal::Listed(_)
                    | SetVal::Subset(_)
                    | SetVal::FuncSet(..)
                    | SetVal::RecordSet(_)
                    | SetVal::Product(_)
                    | SetVal::Filter { .. } => {
                        return unsupported("a function set over a domain TLC keeps lazily");
                    }
                };
                let Some(keys) = members(&dom_c) else {
                    return self.fail(
                        FaultCause::EvalError,
                        format!("the domain {dom_c} of a function set is no set"),
                        id,
                    );
                };
                if !self.function_like(&x, id)? {
                    return Ok(self.bool(false));
                }
                let have = self.domain(x.clone(), id)?;
                let dom_ok = self.eq(have, CoreVal::Static(dom_c), id)?;
                self.short(true, dom_ok, |s| {
                    let mut acc = s.bool(true);
                    for k in keys {
                        acc = s.short(true, acc, |s| {
                            let v = s.apply(x.clone(), CoreVal::Static(k), id)?;
                            s.member(v, r, st, id)
                        })?;
                    }
                    Ok(acc)
                })
            }
            SetVal::RecordSet(fs) => {
                let names: Vec<CanonValue> = fs.iter().map(|(n, _)| n.clone()).collect();
                let dom = self.op(self.tree.set(names), FaultCause::EvalError, id)?;
                if !self.function_like(&x, id)? {
                    return Ok(self.bool(false));
                }
                // TLC calls toRcd before comparing domains. Canonical sequences lose
                // whether an empty function came from an interval, which cannot convert
                if !matches!(sorts::of(&x), Sort::Record(_)) {
                    return unsupported("record-set membership without a known record form");
                }
                let have = self.domain(x.clone(), id)?;
                let dom_ok = self.eq(have, CoreVal::Static(dom), id)?;
                self.short(true, dom_ok, |s| {
                    let mut acc = s.bool(true);
                    for (n, set) in fs {
                        acc = s.short(true, acc, |s| {
                            let v = s.apply(x.clone(), CoreVal::Static(n.clone()), id)?;
                            s.member(v, set, st, id)
                        })?;
                    }
                    Ok(acc)
                })
            }
            SetVal::Product(factors) => match (&x, sorts::of(&x)) {
                (CoreVal::Static(c), _) => match c.node() {
                    Node::Model(_) => match model_member(&x, self.typed_models) {
                        Some(false) => Ok(self.bool(false)),
                        Some(true) | None => self.model_fault(&x, id),
                    },
                    Node::Bool(_)
                    | Node::Int(_)
                    | Node::Str(_)
                    | Node::Set(_)
                    | Node::Seq(_)
                    | Node::Rec(_)
                    | Node::Fun(_) => match super::tuple_parts(c) {
                        Some(xs) if xs.len() == factors.len() => {
                            let mut acc = self.bool(true);
                            for (elem, f) in xs.into_iter().zip(factors) {
                                acc = self.short(true, acc, |s| {
                                    s.member(CoreVal::Static(elem), f, st, id)
                                })?;
                            }
                            Ok(acc)
                        }
                        Some(_) => Ok(self.bool(false)),
                        None if matches!(
                            c.node(),
                            Node::Fun(kv) if kv.iter().all(|(k, _)| matches!(k.node(), Node::Int(_)))
                        ) =>
                        {
                            // TLC's `SetOfTuplesValue.member` returns FALSE for any function whose
                            // domain is an interval or contains only integers, faulting only on a
                            // non-integer key
                            Ok(self.bool(false))
                        }
                        None => self.fail(
                            FaultCause::EvalError,
                            format!(
                                "Attempted to check if non-tuple {c} is in a Cartesian product"
                            ),
                            id,
                        ),
                    },
                },
                (CoreVal::Dynamic(..), Sort::Tuple(xs)) => {
                    if xs.len() != factors.len() {
                        return Ok(self.bool(false));
                    }
                    let mut acc = self.bool(true);
                    for (i, f) in factors.iter().enumerate() {
                        acc = self.short(true, acc, |s| {
                            let k = CoreVal::Static(s.tree.int(i as i32 + 1));
                            let elem = s.apply(x.clone(), k, id)?;
                            s.member(elem, f, st, id)
                        })?;
                    }
                    Ok(acc)
                }
                (CoreVal::Dynamic(..), Sort::Seq(_)) => {
                    let len = self
                        .b
                        .bind(CoreExpr::Unary(CoreUnOp::Len, x.clone()), Sort::Int);
                    let want = CoreVal::Static(self.tree.int(factors.len() as i32));
                    let same = self.compare(CoreBinOp::Eq, len, want, id)?;
                    self.short(true, same, |s| {
                        let mut acc = s.bool(true);
                        for (i, f) in factors.iter().enumerate() {
                            acc = s.short(true, acc, |s| {
                                let k = CoreVal::Static(s.tree.int(i as i32 + 1));
                                let elem = s.apply(x.clone(), k, id)?;
                                s.member(elem, f, st, id)
                            })?;
                        }
                        Ok(acc)
                    })
                }
                (CoreVal::Dynamic(..), Sort::Model) => match model_member(&x, self.typed_models) {
                    Some(false) => Ok(self.bool(false)),
                    Some(true) | None => self.model_fault(&x, id),
                },
                (CoreVal::Dynamic(..), Sort::Function { .. } | Sort::Dynamic) => {
                    unsupported("membership of a function or dynamic value in a Cartesian product")
                }
                (
                    CoreVal::Dynamic(..),
                    Sort::Bottom
                    | Sort::Bool
                    | Sort::Int
                    | Sort::Str
                    | Sort::Set(_)
                    | Sort::Record(_),
                ) => self.fail(
                    FaultCause::EvalError,
                    "Attempted to check if a non-tuple is in a Cartesian product".into(),
                    id,
                ),
            },
            SetVal::Filter { base, pred, env } => {
                let inside = self.member(x.clone(), base, st, id)?;
                self.short(true, inside, |s| {
                    let benv = push(env, vec![Bound::Val(x)]);
                    s.truth(pred, &benv, st, "a set filter's predicate")
                })
            }
        }
    }

    /// Whether `x` is a value TLC tests against a set of functions: a function, or a model
    /// value an untyped model compares as no member; TLC's error for any other value
    fn function_like(&mut self, x: &CoreVal, id: Option<ExprId>) -> R<bool> {
        match sorts::of(x) {
            Sort::Seq(_) | Sort::Tuple(_) | Sort::Record(_) | Sort::Function { .. } => Ok(true),
            Sort::Model => match model_member(x, self.typed_models) {
                Some(false) => Ok(false),
                Some(true) | None => self.model_fault(x, id),
            },
            Sort::Dynamic => {
                unsupported("a set-of-functions membership of a value of varying shape")
            }
            Sort::Bottom | Sort::Bool | Sort::Int | Sort::Str | Sort::Set(_) => self.fail(
                FaultCause::EvalError,
                "Attempted to check if a value that is no function is in a set of functions".into(),
                id,
            ),
        }
    }

    /// `x` as an integer to test against `Nat`, `Int` or an interval: none for an untyped
    /// model value, which TLC says is in none of them, and TLC's error for another value
    fn int_member(&mut self, x: &CoreVal, id: Option<ExprId>) -> R<Option<CoreVal>> {
        match sorts::of(x) {
            Sort::Int => Ok(Some(x.clone())),
            Sort::Model => match model_member(x, self.typed_models) {
                Some(false) => Ok(None),
                Some(true) | None => self.model_fault(x, id),
            },
            Sort::Dynamic => unsupported("an integer membership of a value of varying shape"),
            Sort::Bottom
            | Sort::Bool
            | Sort::Str
            | Sort::Set(_)
            | Sort::Seq(_)
            | Sort::Tuple(_)
            | Sort::Record(_)
            | Sort::Function { .. } => self.fail(
                FaultCause::EvalError,
                format!(
                    "Attempted to check if a value of sort {:?} is in a set of integers",
                    sorts::of(x)
                ),
                id,
            ),
        }
    }

    /// TLC's error comparing a typed model value with a value of another kind, or a decline
    /// where whether it is typed is known only at run time
    fn model_fault<T>(&mut self, x: &CoreVal, id: Option<ExprId>) -> R<T> {
        match x {
            CoreVal::Static(c) => self.fail(
                FaultCause::EvalError,
                format!(
                    "Attempted to compare the typed model value {c} with a value of another kind"
                ),
                id,
            ),
            CoreVal::Dynamic(..) => {
                unsupported("a model value that may be typed, compared with another kind")
            }
        }
    }

    /// The value of a filter `{x \in S : P}` computed whole, over a set known at compile
    /// time: every member's predicate evaluated in order
    pub(super) fn filter(
        &mut self,
        b: &'a Bind,
        p: &'a Expr,
        env: &Env<'a>,
        st: &St,
        e: &'a Expr,
    ) -> R<CoreVal> {
        let id = Some(e.id());
        let set = self.value(&b.set, env, st)?;
        let set = self.enumerable(set, id)?;
        let CoreVal::Static(set) = set else {
            return unsupported("a set filter over a set known only at run time");
        };
        let ctxs = self.contexts(std::slice::from_ref(&set))?;
        let mut kept: Vec<CanonValue> = Vec::new();
        let mut maybe: Vec<(CoreVal, CanonValue)> = Vec::new();
        for ctx in ctxs {
            let frames = self.bind_frames(std::slice::from_ref(b), &ctx, id)?;
            let benv = push_frames(env, frames);
            let v = self.truth(p, &benv, st, "a set filter's predicate")?;
            let x = ctx.into_iter().next().expect("one bound");
            match static_bool(&v) {
                Some(true) => kept.push(x),
                Some(false) => {}
                None => maybe.push((v, x)),
            }
        }
        self.set_budget(kept.len() + maybe.len())?;
        let base = self.op(self.tree.set(kept), FaultCause::EvalError, id)?;
        let mut acc = CoreVal::Static(base);
        let empty = self.op(self.tree.set(Vec::new()), FaultCause::EvalError, id)?;
        for (c, x) in maybe {
            let one = self.op(self.tree.set(vec![x]), FaultCause::EvalError, id)?;
            let part = self.select(c, CoreVal::Static(one), CoreVal::Static(empty.clone()))?;
            let sort = sorts::join(&sorts::of(&acc), &sorts::of(&part));
            acc = self
                .b
                .bind(CoreExpr::Binary(CoreBinOp::SetUnion, acc, part), sort);
        }
        Ok(acc)
    }
}
