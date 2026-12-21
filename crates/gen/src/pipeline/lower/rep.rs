//! How a value of each compiler sort lives in an LIR register, and the finite universes the
//! set and function forms index
//!
//! A scalar is itself (`bool`, an `i64` integer, a `u32` index into its kind's universe for
//! a string or model value). A set is a `u64` bit mask over its element kind's universe, a
//! tuple or record a tuple of its parts (a record's in field-name order), and a function a
//! `(mask, [range; universe])` pair: the keys it is defined on and the value at each, every
//! absent entry the range's zero so plain equality is the value's
//!
//! A universe lists every value of a kind the model names, sorted in TLC's order, so walking
//! a mask from bit 0 walks a set in TLC's order. A value computed at run time outside it can
//! be no member of a represented set, and building a set or function from one stops the
//! search with an encoding error, never a wrong answer

#![deny(clippy::wildcard_enum_match_arm)]

use std::cmp::Ordering;
use std::collections::BTreeMap;

use warpspec_lir::build::{BuildError, BuildResult, StagedVal};
use warpspec_lir::ir::{Int, Ty};
use warpspec_value::canon::{CanonValue, Node, Tree};

use crate::pipeline::core_ir::{
    Action, Block, CoreExpr, CoreProgram, CoreUnOp, CoreVal, Def, Effect, End, Generated, IterPlan,
    Judge, Sort, Stmt,
};
use crate::pipeline::types::{DeclineReason, LayoutPlan, VarRepr};

/// The most members a represented set or function domain may have: one mask word
pub const MAX_UNIVERSE: usize = 64;

/// The kind of a scalar a set or function domain holds
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Bool,
    Int,
    Str,
    Model,
}

impl Kind {
    /// The kind of a scalar sort
    pub fn of(sort: &Sort) -> Option<Kind> {
        match sort {
            Sort::Bool => Some(Kind::Bool),
            Sort::Int => Some(Kind::Int),
            Sort::Str => Some(Kind::Str),
            Sort::Model => Some(Kind::Model),
            Sort::Bottom
            | Sort::Set(_)
            | Sort::Seq(_)
            | Sort::Tuple(_)
            | Sort::Record(_)
            | Sort::Function { .. }
            | Sort::Dynamic => None,
        }
    }

    /// The kind of a scalar value
    pub fn of_value(v: &CanonValue) -> Option<Kind> {
        match v.node() {
            Node::Bool(_) => Some(Kind::Bool),
            Node::Int(_) => Some(Kind::Int),
            Node::Str(_) => Some(Kind::Str),
            Node::Model(_) => Some(Kind::Model),
            Node::Set(_) | Node::Seq(_) | Node::Rec(_) | Node::Fun(_) => None,
        }
    }
}

/// The values of each scalar kind the model names, in TLC's order, and the longest sequence
/// a register holds
pub struct Universes {
    bools: Vec<CanonValue>,
    ints: Vec<CanonValue>,
    strs: Vec<CanonValue>,
    models: Vec<CanonValue>,
    /// The longest sequence the layout or the model names; a longer one computed at run time
    /// stops the search with an encoding error
    pub seq_cap: u32,
}

impl Universes {
    /// The scalars a represented set or function can hold: every string, model value and
    /// part of a compound constant in `model`, every integer in a key position (a set member,
    /// a membership test, a function key), and a layout's finite domains; with the positions
    /// `1..cap` of a sequence whose domain the model takes
    pub fn collect(
        program: &CoreProgram,
        layout: &LayoutPlan,
        tree: &Tree,
        sequence_room: u32,
    ) -> Result<Self, DeclineReason> {
        let mut seen: Vec<CanonValue> = Vec::new();
        let mut cap = sequence_room;
        for var in layout
            .schema
            .vars
            .iter()
            .chain(layout.view.iter().flat_map(|v| &v.vars))
        {
            repr_values(&var.repr, &mut |v| scalars(v, &mut seen));
            cap = cap.max(repr_seq_cap(&var.repr));
        }
        let mut seq_domains = false;
        visit_program(program, &mut |seen_now| match seen_now {
            Seen::Val(v, keyish) => {
                if let CoreVal::Static(c) = v {
                    cap = cap.max(value_seq_cap(c));
                    // a bare integer elsewhere (a bound, an addend) is no member of any set
                    if keyish || !matches!(c.node(), Node::Int(_)) {
                        scalars(c, &mut seen);
                    }
                }
            }
            Seen::Expr(CoreExpr::MakeSeq(vs)) => {
                cap = cap.max(u32::try_from(vs.len()).unwrap_or(u32::MAX));
            }
            Seen::Expr(CoreExpr::Unary(CoreUnOp::Domain, CoreVal::Dynamic(_, Sort::Seq(_)))) => {
                seq_domains = true;
            }
            Seen::Expr(_) => {}
        });
        if seq_domains {
            seen.extend((1..=cap).map(|i| tree.int(i32::try_from(i).unwrap_or(i32::MAX))));
        }
        let mut u = Universes {
            bools: vec![tree.bool(false), tree.bool(true)],
            ints: Vec::new(),
            strs: Vec::new(),
            models: Vec::new(),
            seq_cap: cap,
        };
        // each kind sorts apart, where TLC's order is total
        for k in [Kind::Int, Kind::Str, Kind::Model] {
            let mut xs: Vec<CanonValue> = Vec::new();
            for v in seen.iter().filter(|v| Kind::of_value(v) == Some(k)) {
                if !xs.contains(v) {
                    xs.push(v.clone());
                }
            }
            *u.values_mut(k) = canonical(xs, tree)?;
        }
        Ok(u)
    }

    fn values_mut(&mut self, k: Kind) -> &mut Vec<CanonValue> {
        match k {
            Kind::Bool => &mut self.bools,
            Kind::Int => &mut self.ints,
            Kind::Str => &mut self.strs,
            Kind::Model => &mut self.models,
        }
    }

    /// The universe of kind `k`
    pub fn values(&self, k: Kind) -> &[CanonValue] {
        match k {
            Kind::Bool => &self.bools,
            Kind::Int => &self.ints,
            Kind::Str => &self.strs,
            Kind::Model => &self.models,
        }
    }

    /// The position of the scalar `v` in its kind's universe
    pub fn index(&self, v: &CanonValue) -> Option<usize> {
        let k = Kind::of_value(v)?;
        self.values(k).iter().position(|x| x == v)
    }

    /// The universe's integers, which are all of `Int`'s
    pub fn int_values(&self) -> Vec<i64> {
        self.ints
            .iter()
            .filter_map(|v| match v.node() {
                Node::Int(i) => Some(i64::from(i)),
                Node::Bool(_)
                | Node::Str(_)
                | Node::Model(_)
                | Node::Set(_)
                | Node::Seq(_)
                | Node::Rec(_)
                | Node::Fun(_) => None,
            })
            .collect()
    }
}

/// Distinct scalars of one kind in TLC's order, strictly increasing so a position names one
/// value and a mask walk meets each member once; values TLC cannot order decline
fn canonical(mut xs: Vec<CanonValue>, tree: &Tree) -> Result<Vec<CanonValue>, DeclineReason> {
    let unordered = || DeclineReason::IdentitySensitive {
        op: None,
        expr: None,
        why: "values TLC cannot order against each other".into(),
    };
    let mut bad = false;
    xs.sort_by(|a, b| {
        tree.cmp(a, b).unwrap_or_else(|_| {
            bad = true;
            Ordering::Equal
        })
    });
    if bad {
        return Err(unordered());
    }
    for w in xs.windows(2) {
        if tree.cmp(&w[0], &w[1]).map_err(|_| unordered())? != Ordering::Less {
            return Err(unordered());
        }
    }
    Ok(xs)
}

/// The longest sequence a layout representation holds
fn repr_seq_cap(r: &VarRepr) -> u32 {
    match r {
        VarRepr::Seq { max_len, elem, .. } => (*max_len).max(repr_seq_cap(elem)),
        VarRepr::SparseSet { elem, .. } => repr_seq_cap(elem),
        VarRepr::Function { range, .. } => repr_seq_cap(range),
        VarRepr::Tuple(xs) => xs.iter().map(repr_seq_cap).max().unwrap_or(0),
        VarRepr::Record(fs) => fs.iter().map(|(_, x)| repr_seq_cap(x)).max().unwrap_or(0),
        VarRepr::Bool
        | VarRepr::Int { .. }
        | VarRepr::Enum { .. }
        | VarRepr::BitSet { .. }
        | VarRepr::Interned => 0,
    }
}

/// The longest sequence inside the constant `v`
fn value_seq_cap(v: &CanonValue) -> u32 {
    let len = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    match v.node() {
        Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Model(_) => 0,
        Node::Seq(xs) => xs.iter().map(value_seq_cap).fold(len(xs.len()), u32::max),
        Node::Set(xs) => xs.iter().map(value_seq_cap).max().unwrap_or(0),
        Node::Rec(fs) => fs.iter().map(|(_, x)| value_seq_cap(x)).max().unwrap_or(0),
        Node::Fun(kv) => kv
            .iter()
            .map(|(k, x)| value_seq_cap(k).max(value_seq_cap(x)))
            .max()
            .unwrap_or(0),
    }
}

/// Every scalar inside `v`, record field names aside
fn scalars(v: &CanonValue, out: &mut Vec<CanonValue>) {
    match v.node() {
        Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Model(_) => out.push(v.clone()),
        Node::Set(xs) | Node::Seq(xs) => xs.iter().for_each(|x| scalars(x, out)),
        Node::Rec(fs) => fs.iter().for_each(|(_, x)| scalars(x, out)),
        Node::Fun(kv) => kv.iter().for_each(|(k, x)| {
            scalars(k, out);
            scalars(x, out);
        }),
    }
}

/// Every value a layout representation names
fn repr_values(r: &VarRepr, add: &mut impl FnMut(&CanonValue)) {
    match r {
        VarRepr::Enum { values, .. } => values.iter().for_each(add),
        VarRepr::BitSet { universe, .. } => universe.iter().for_each(add),
        VarRepr::Function { keys, range } => {
            keys.iter().for_each(&mut *add);
            repr_values(range, add);
        }
        VarRepr::Tuple(xs) => xs.iter().for_each(|x| repr_values(x, add)),
        VarRepr::Record(fs) => fs.iter().for_each(|(_, x)| repr_values(x, add)),
        VarRepr::SparseSet { elem, .. } | VarRepr::Seq { elem, .. } => repr_values(elem, add),
        VarRepr::Bool | VarRepr::Int { .. } | VarRepr::Interned => {}
    }
}

/// What a walk over a model's statements meets: a bound expression, or an operand with whether
/// it stands where a set member or function key does
pub enum Seen<'a> {
    Expr(&'a CoreExpr),
    Val(&'a CoreVal, bool),
}

/// Calls `f` on every bound expression and every operand of `p`, with whether an operand
/// stands where a set member or function key does
pub fn visit_program(p: &CoreProgram, f: &mut impl FnMut(Seen<'_>)) {
    visit_action(&p.init, f);
    for s in &p.next {
        visit_action(&s.body, f);
    }
    for inv in &p.invariants {
        visit_block(&inv.body, f);
    }
    // a VIEW value is stored, so a constant one needs its atoms
    if let Some(v) = &p.view {
        visit_block(v, f);
    }
}

fn visit_plan(plan: &IterPlan, f: &mut impl FnMut(Seen<'_>)) {
    plan.bounds
        .iter()
        .for_each(|b| f(Seen::Val(&b.domain, false)));
}

fn visit_action(a: &Action, f: &mut impl FnMut(Seen<'_>)) {
    match a {
        Action::Disabled | Action::Raise(_) => {}
        Action::Do(stmts, rest) => {
            visit_stmts(stmts, f);
            visit_action(rest, f);
        }
        Action::Choose(xs) => xs.iter().for_each(|x| visit_action(x, f)),
        Action::If { cond, then, els } => {
            f(Seen::Val(cond, false));
            visit_action(then, f);
            visit_action(els, f);
        }
        Action::ForEach { plan, body } => {
            visit_plan(plan, f);
            visit_action(body, f);
        }
        Action::Generate(Generated::Incomplete { assigned, .. }) => assigned
            .iter()
            .flatten()
            .for_each(|v| f(Seen::Val(v, false))),
        Action::Generate(Generated::Complete { state, judge }) => {
            state.iter().for_each(|v| f(Seen::Val(v, false)));
            visit_judge(judge, f);
        }
    }
}

fn visit_judge(j: &Judge, f: &mut impl FnMut(Seen<'_>)) {
    match j {
        Judge::Keep | Judge::Prune | Judge::Raise(_) => {}
        Judge::Do(stmts, rest) => {
            visit_stmts(stmts, f);
            visit_judge(rest, f);
        }
        Judge::If { cond, then, els } => {
            f(Seen::Val(cond, false));
            visit_judge(then, f);
            visit_judge(els, f);
        }
    }
}

fn visit_block(b: &Block, f: &mut impl FnMut(Seen<'_>)) {
    visit_stmts(&b.stmts, f);
    match &b.end {
        End::Yield(v) => f(Seen::Val(v, false)),
        End::Raise(_) => {}
        End::If { cond, then, els } => {
            f(Seen::Val(cond, false));
            visit_block(then, f);
            visit_block(els, f);
        }
    }
}

fn visit_stmts(stmts: &[Stmt], f: &mut impl FnMut(Seen<'_>)) {
    for s in stmts {
        match s {
            Stmt::Let { def, .. } => match def {
                Def::Expr(expr) => {
                    f(Seen::Expr(expr));
                    visit_expr(expr, f);
                }
                Def::ReadRegister { .. } => {}
            },
            Stmt::Check { cond, .. } => f(Seen::Val(cond, false)),
            Stmt::Effect { effect, .. } => match effect {
                Effect::Print { value, label } => {
                    f(Seen::Val(value, false));
                    f(Seen::Val(label, false));
                }
                Effect::PrintT { value } | Effect::WriteRegister { value, .. } => {
                    f(Seen::Val(value, false));
                }
            },
            Stmt::If {
                cond, then, els, ..
            } => {
                f(Seen::Val(cond, false));
                visit_block(then, f);
                visit_block(els, f);
            }
            Stmt::Fold { plan, body, .. } => {
                visit_plan(plan, f);
                visit_block(body, f);
            }
        }
    }
}

fn visit_expr(e: &CoreExpr, f: &mut impl FnMut(Seen<'_>)) {
    use crate::pipeline::types::CoreBinOp;
    match e {
        CoreExpr::Val(v) | CoreExpr::Unary(_, v) => f(Seen::Val(v, false)),
        CoreExpr::ReadVar(_) | CoreExpr::ReadPrime(_) => {}
        CoreExpr::Binary(op, a, b) => {
            f(Seen::Val(a, *op == CoreBinOp::In));
            f(Seen::Val(b, *op == CoreBinOp::Apply));
        }
        CoreExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            f(Seen::Val(cond, false));
            f(Seen::Val(then_val, false));
            f(Seen::Val(else_val, false));
        }
        CoreExpr::MakeSet(vs) => vs.iter().for_each(|v| f(Seen::Val(v, true))),
        CoreExpr::MakeSeq(vs) => vs.iter().for_each(|v| f(Seen::Val(v, false))),
        CoreExpr::MakeRecord(fs) => fs.iter().for_each(|(_, v)| f(Seen::Val(v, false))),
        CoreExpr::Except { base, key, value } => {
            f(Seen::Val(base, false));
            f(Seen::Val(key, true));
            f(Seen::Val(value, false));
        }
        CoreExpr::InternOp { args, .. } => args.iter().for_each(|v| f(Seen::Val(v, false))),
    }
}

/// A register field or universe index must fit the LIR operand
pub(super) fn index(i: usize) -> BuildResult<u32> {
    u32::try_from(i).map_err(|_| BuildError::InvalidLayout("register index exceeds u32".into()))
}

/// How a value of one sort lives in a register
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rep {
    Bool,
    Int,
    /// An index into the string or model value universe
    Atom(Kind),
    /// A mask over the element kind's universe
    Set(Kind),
    Tuple(Vec<Rep>),
    /// Fields in name order
    Record(Vec<(String, Rep)>),
    /// The keys' mask over the domain kind's universe and the value at each
    Fun(Kind, Box<Rep>),
    /// A sequence of at most `cap` elements: its length and its elements, every position past
    /// the length holding the element form's zero, so plain equality is the value's
    Seq(Box<Rep>, u32),
}

impl Rep {
    /// The representation of sort `sort`, or why it has none
    pub fn of(sort: &Sort, u: &Universes) -> Result<Rep, DeclineReason> {
        let small = |k: Kind| {
            if u.values(k).len() <= MAX_UNIVERSE {
                Ok(())
            } else {
                Err(unsupported(format!(
                    "a set or function over more than {MAX_UNIVERSE} values of one kind"
                )))
            }
        };
        Ok(match sort {
            Sort::Bool => Rep::Bool,
            Sort::Int => Rep::Int,
            Sort::Str => Rep::Atom(Kind::Str),
            Sort::Model => Rep::Atom(Kind::Model),
            Sort::Set(e) => {
                let k = Kind::of(e)
                    .ok_or_else(|| unsupported(format!("a set of values of sort {e:?}")))?;
                small(k)?;
                Rep::Set(k)
            }
            Sort::Tuple(xs) if !xs.is_empty() => {
                Rep::Tuple(xs.iter().map(|x| Rep::of(x, u)).collect::<Result<_, _>>()?)
            }
            Sort::Record(fs) if !fs.is_empty() => Rep::Record(
                fs.iter()
                    .map(|(n, x)| Ok((n.clone(), Rep::of(x, u)?)))
                    .collect::<Result<_, DeclineReason>>()?,
            ),
            Sort::Function { dom, range } => {
                let k = Kind::of(dom)
                    .ok_or_else(|| unsupported(format!("a function on values of sort {dom:?}")))?;
                small(k)?;
                Rep::Fun(k, Box::new(Rep::of(range, u)?))
            }
            // An always-empty sequence (e.g. a variable typed in {<<>>}) has element sort Bottom;
            // its length is always 0 so no element slot is ever stored or read, and Bool supplies
            // a valid zero-length LIR array element type.
            Sort::Seq(e) if **e == Sort::Bottom => Rep::Seq(Box::new(Rep::Bool), 0),
            Sort::Seq(e) => Rep::Seq(Box::new(Rep::of(e, u)?), u.seq_cap),
            other @ Sort::Bottom
            | other @ Sort::Tuple(_)
            | other @ Sort::Record(_)
            | other @ Sort::Dynamic => {
                return Err(unsupported(format!("a value of sort {other:?}")));
            }
        })
    }

    /// The LIR type of the representation
    pub fn ty(&self, u: &Universes) -> Ty {
        match self {
            Rep::Bool => Ty::Bool,
            Rep::Int => Ty::Int(Int::I64),
            Rep::Atom(_) => Ty::Int(Int::U32),
            Rep::Set(_) => Ty::Int(Int::U64),
            Rep::Tuple(xs) => Ty::Tuple(xs.iter().map(|x| x.ty(u)).collect()),
            Rep::Record(fs) => Ty::Tuple(fs.iter().map(|(_, x)| x.ty(u)).collect()),
            Rep::Fun(k, r) => Ty::Tuple(vec![
                Ty::Int(Int::U64),
                Ty::Array(Box::new(r.ty(u)), u.values(*k).len() as u64),
            ]),
            Rep::Seq(e, cap) => Ty::Tuple(vec![
                Ty::Int(Int::U64),
                Ty::Array(Box::new(e.ty(u)), u64::from(*cap)),
            ]),
        }
    }

    /// The zero value, which every absent function entry holds
    pub fn zero(&self, u: &Universes) -> BuildResult<StagedVal> {
        Ok(match self {
            Rep::Bool => StagedVal::bool(false),
            Rep::Int => StagedVal::i64(0),
            Rep::Atom(_) => StagedVal::u32(0),
            Rep::Set(_) => StagedVal::u64(0),
            Rep::Tuple(xs) => {
                StagedVal::tuple(xs.iter().map(|x| x.zero(u)).collect::<BuildResult<_>>()?)
            }
            Rep::Record(fs) => StagedVal::tuple(
                fs.iter()
                    .map(|(_, x)| x.zero(u))
                    .collect::<BuildResult<_>>()?,
            ),
            Rep::Fun(k, r) => StagedVal::tuple(vec![
                StagedVal::u64(0),
                StagedVal::fill(r.zero(u)?, u.values(*k).len() as u64),
            ]),
            Rep::Seq(e, cap) => StagedVal::tuple(vec![
                StagedVal::u64(0),
                StagedVal::fill(e.zero(u)?, u64::from(*cap)),
            ]),
        })
    }

    /// A sequence of the register values `elems`, padded with the element form's zero
    pub fn seq(e: &Rep, cap: u32, elems: Vec<StagedVal>, u: &Universes) -> BuildResult<StagedVal> {
        let n = elems.len() as u64;
        let mut all = elems;
        while (all.len() as u64) < u64::from(cap) {
            all.push(e.zero(u)?);
        }
        Ok(StagedVal::tuple(vec![
            StagedVal::u64(n),
            StagedVal::array(e.ty(u), all)?,
        ]))
    }

    /// The constant `v` in this representation, or none when it has no such form (an
    /// operand of another shape, which can equal no value of this one)
    pub fn konst(&self, v: &CanonValue, u: &Universes) -> BuildResult<Option<StagedVal>> {
        Ok(match (self, v.node()) {
            (Rep::Bool, Node::Bool(b)) => Some(StagedVal::bool(b)),
            (Rep::Int, Node::Int(i)) => Some(StagedVal::i64(i64::from(i))),
            (Rep::Atom(k), _) if Kind::of_value(v) == Some(*k) => {
                u.index(v).map(index).transpose()?.map(StagedVal::u32)
            }
            (Rep::Set(k), Node::Set(xs)) => {
                let mut mask = 0u64;
                for x in xs {
                    if Kind::of_value(x) != Some(*k) {
                        return Ok(None);
                    }
                    let Some(i) = u.index(x) else { return Ok(None) };
                    mask |= 1 << i;
                }
                Some(StagedVal::u64(mask))
            }
            (Rep::Tuple(rs), Node::Seq(xs)) if rs.len() == xs.len() => {
                let mut parts = Vec::with_capacity(xs.len());
                for (r, x) in rs.iter().zip(xs) {
                    let Some(p) = r.konst(x, u)? else {
                        return Ok(None);
                    };
                    parts.push(p);
                }
                Some(StagedVal::tuple(parts))
            }
            (Rep::Seq(e, cap), Node::Seq(xs)) => {
                if xs.len() > *cap as usize {
                    return Ok(None);
                }
                let mut parts = Vec::with_capacity(xs.len());
                for x in xs {
                    let Some(p) = e.konst(x, u)? else {
                        return Ok(None);
                    };
                    parts.push(p);
                }
                Some(Rep::seq(e, *cap, parts, u)?)
            }
            (Rep::Record(fs), Node::Rec(xs)) if fs.len() == xs.len() => {
                let by: BTreeMap<&str, &CanonValue> =
                    xs.iter().map(|(n, x)| (n.as_str(), x)).collect();
                let mut parts = Vec::with_capacity(fs.len());
                for (n, r) in fs {
                    let Some(x) = by.get(n.as_str()) else {
                        return Ok(None);
                    };
                    let Some(p) = r.konst(x, u)? else {
                        return Ok(None);
                    };
                    parts.push(p);
                }
                Some(StagedVal::tuple(parts))
            }
            (Rep::Fun(k, r), _) => {
                let Some(graph) = graph(v, u) else {
                    return Ok(None);
                };
                let n = u.values(*k).len();
                let mut mask = 0u64;
                let mut vals: Vec<Option<StagedVal>> = vec![None; n];
                for (key, x) in graph {
                    if Kind::of_value(&key) != Some(*k) {
                        return Ok(None);
                    }
                    let Some(i) = u.index(&key) else {
                        return Ok(None);
                    };
                    let Some(p) = r.konst(&x, u)? else {
                        return Ok(None);
                    };
                    mask |= 1 << i;
                    vals[i] = Some(p);
                }
                let elems = vals
                    .into_iter()
                    .map(|x| x.map_or_else(|| r.zero(u), Ok))
                    .collect::<BuildResult<Vec<_>>>()?;
                Some(StagedVal::tuple(vec![
                    StagedVal::u64(mask),
                    StagedVal::array(r.ty(u), elems)?,
                ]))
            }
            _ => None,
        })
    }
}

/// A function value's graph, a sequence's and a record's included
pub fn graph(v: &CanonValue, u: &Universes) -> Option<Vec<(CanonValue, CanonValue)>> {
    match v.node() {
        Node::Fun(kv) => Some(kv.to_vec()),
        Node::Seq(xs) => {
            // a sequence is the function on 1..n, whose keys the int universe must name
            let ints = u.values(Kind::Int);
            xs.iter()
                .enumerate()
                .map(|(i, x)| {
                    let key = ints
                        .iter()
                        .find(|k| matches!(k.node(), Node::Int(j) if j as usize == i + 1))?;
                    Some((key.clone(), x.clone()))
                })
                .collect()
        }
        Node::Rec(fs) => {
            let strs = u.values(Kind::Str);
            fs.iter()
                .map(|(n, x)| {
                    let key = strs
                        .iter()
                        .find(|k| matches!(k.node(), Node::Str(s) if s.as_str() == n.as_str()))?;
                    Some((key.clone(), x.clone()))
                })
                .collect()
        }
        Node::Bool(_) | Node::Int(_) | Node::Str(_) | Node::Model(_) | Node::Set(_) => None,
    }
}

fn unsupported(why: String) -> DeclineReason {
    DeclineReason::UnsupportedFeature { why }
}
