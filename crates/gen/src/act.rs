//! Action enumeration into slots, following TLC's successor semantics
//!
//! TLC's `getNextStates` walks an action as a conjunction list with a continuation: a
//! disjunction, an `\E`, an `x' \in S`, or an action-level IF or CASE forks the walk,
//! and each completed branch yields one successor. So a guard `A \/ B` with both true
//! yields the successor twice. With the cfg's constants known every fork is over a
//! constant set, so the walk unrolls at generation time into a flat list of slots, each
//! with literal bindings: guards over the current state (which become one bit of the
//! enabled mask), guards that read primed variables, and the primed assignments

use crate::cv::{CV, EVAL_ERROR, R};
use crate::stage::Raise;
use crate::stage::{
    AssignedSet, Bind, CacheId, Cx, Env, FAMILY_COPY_BYTES, FAMILY_LEVELS, FAMILY_MIN, FAMILY_SPAN,
    Fresh, Gen, Kind, MAX_CALL_DEPTH, OriginTree, SetX, V, ViewNorm, WITNESS_ELEMS, bind,
    bound_before_enabled, is_fresh, lookup,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::rc::Rc;
use warpspec_syntax::lower::{Ast, Bound, Def};

pub(crate) mod listing;
pub(crate) mod shared;

/// Continuation callback for one bound of an action-level `\E`
type ExistsBody<'f, 'a> = dyn Fn(&Env<'a>, Cx, &Rc<Cont<'a>>) -> R<Walk<'a>> + 'f;

/// Continuation of an action walk (matching TLC's `ActionItemList`), so a lazy filter
/// enumerates one member, runs the remaining conjuncts (and their register effects), and
/// only then pulls the next member
pub(super) enum Cont<'a> {
    Done,
    Conj(&'a Ast, Env<'a>, Rc<Cont<'a>>),
    /// The instances of an action-level `\A` from the given one on, each the body in the
    /// scope binding its element with the condition under which that element is in the
    /// domain, then the continuation after the `\A` (TLC's `ActionItemList` holds the
    /// instances still to come, so a lazy filter in one instance pulls its next member only
    /// after the later instances ran). The index is always below the number of instances
    Instances(&'a Ast, Rc<[(Env<'a>, V)]>, usize, Rc<Cont<'a>>),
    RestoreFresh(Fresh, Rc<Cont<'a>>),
    RestoreDepth(u32, Rc<Cont<'a>>),
}

/// Whether `cont` still has conjuncts to run after the current step
fn has_conj(mut cont: &Cont<'_>) -> bool {
    loop {
        match cont {
            Cont::Done => return false,
            Cont::Conj(..) | Cont::Instances(..) => return true,
            Cont::RestoreFresh(_, next) | Cont::RestoreDepth(_, next) => cont = next,
        }
    }
}

/// Whether `cont` holds instances of an action-level `\A` still to come
fn has_instances(mut cont: &Cont<'_>) -> bool {
    loop {
        match cont {
            Cont::Done => return false,
            Cont::Instances(..) => return true,
            Cont::Conj(_, _, next) | Cont::RestoreFresh(_, next) | Cont::RestoreDepth(_, next) => {
                cont = next
            }
        }
    }
}

/// What walking part of an action leaves: finished branches, then at most one branch about
/// to run the remaining instances of an action-level `\A`. Handing that last step back as a
/// tail call, rather than running it, lets the trampoline in `Gen::force` take the next
/// instance, so a flat `\A` keeps a fixed number of Rust frames however many elements it
/// has. A caller that does more work after a walk must force it first, which keeps TLC's
/// depth-first order: the type has no other way to reach its branches
#[must_use]
pub(super) struct Walk<'a> {
    done: Vec<Cx>,
    // boxed, as a `Cx` inline would make every `R<Walk>` the walk's methods hold nearly a
    // kilobyte, which an unoptimized build keeps a slot for per temporary in each frame a
    // recursive action stacks
    tail: Option<Box<Tail<'a>>>,
}

/// A branch about to run the `\A` instances of `cont` (a `Cont::Instances`), with the call
/// depth and detached flag the walk had when it reached them
struct Tail<'a> {
    br: Cx,
    cont: Rc<Cont<'a>>,
    depth: u32,
    detached: bool,
}

impl<'a> Walk<'a> {
    /// The finished branches `before`, then what `rest` leaves
    fn after(mut before: Vec<Cx>, rest: Walk<'a>) -> Self {
        if before.is_empty() {
            return rest;
        }
        before.extend(rest.done);
        Walk {
            done: before,
            tail: rest.tail,
        }
    }
}

impl From<Vec<Cx>> for Walk<'_> {
    fn from(done: Vec<Cx>) -> Self {
        Walk { done, tail: None }
    }
}

/// Above this many members, an action-level `\E` over a constant set in a model that holds
/// interned values walks the set in one family slot rather than a slot per member
const FAMILY_CONST_MIN: usize = 64;

/// Structural equality of two staged values on branches sharing the same prefix, conservative
/// (returns false for complex wrappers so callers fall back to `select`)
fn same_staged(a: &V, b: &V) -> bool {
    match (a, b) {
        (V::C(x), V::C(y)) => x == y,
        (V::I(x), V::I(y)) | (V::B(x), V::B(y)) | (V::H(x), V::H(y)) => x == y,
        (V::E(ux, x), V::E(uy, y)) => Rc::ptr_eq(ux, uy) && x == y,
        (V::Set(ux, x), V::Set(uy, y)) => Rc::ptr_eq(ux, uy) && x == y,
        (V::Seq(tx, x, rx), V::Seq(ty, y, ry)) => Rc::ptr_eq(tx, ty) && x == y && rx == ry,
        (V::Sparse(tx, cx, sx), V::Sparse(ty, cy, sy)) => {
            Rc::ptr_eq(tx, ty) && cx == cy && sx == sy
        }
        (V::Tup(xs), V::Tup(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| same_staged(x, y))
        }
        (V::Rec(xs), V::Rec(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|((kx, vx), (ky, vy))| kx == ky && same_staged(vx, vy))
        }
        (V::Fun(xs), V::Fun(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|((kx, vx), (ky, vy))| kx == ky && same_staged(vx, vy))
        }
        (V::Var(ux, ix, xs), V::Var(uy, iy, ys)) => {
            Rc::ptr_eq(ux, uy)
                && ix == iy
                && xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|((kx, vx), (ky, vy))| kx == ky && same_staged(vx, vy))
        }
        (
            V::Map {
                keys: kx,
                dom: dx,
                vals: vx,
                repr: rx,
            },
            V::Map {
                keys: ky,
                dom: dy,
                vals: vy,
                repr: ry,
            },
        ) => {
            Rc::ptr_eq(kx, ky)
                && dx == dy
                && rx == ry
                && vx.len() == vy.len()
                && vx.iter().zip(vy).all(|(x, y)| same_staged(x, y))
        }
        _ => false,
    }
}

/// The code of an integer value
fn int_code(v: &V) -> String {
    match v {
        V::C(CV::Int(n)) => crate::stage::int_lit(*n),
        V::I(c) => c.clone(),
        _ => unreachable!("an integer"),
    }
}

/// The value TLC's startup (`SpecProcessor.processConstants`) gives `a` itself, which its
/// lookup of a definition whose body is `a` returns: a numeral's or a string's. A numeral past
/// TLC's integers stops TLC at startup wherever it is
fn startup_literal(a: &Ast) -> Option<CV> {
    match a {
        Ast::Num(n) if i32::try_from(*n).is_ok() => Some(CV::Int(*n)),
        Ast::Str(s) => Some(CV::Str(s.clone())),
        _ => None,
    }
}

/// Snapshot of action-enumeration side state, restored when a speculative family loop
/// attempt is discarded in favor of unrolling
struct EnumSnap {
    actions: Vec<String>,
    dead_actions: BTreeSet<String>,
    unrolled_members: bool,
    over_cap: bool,
    rt: crate::rt::RuntimeSnap,
    view_flat_deps: BTreeSet<String>,
    view_flat_flow: BTreeMap<String, BTreeSet<String>>,
}

/// Action composition
pub const CDOT: &str = "\\cdot";

/// How deep the walk of a SPECIFICATION follows names and calls, past which a definition
/// that names itself would recurse without end
const SPEC_DEPTH: usize = 64;

/// A scoped part of the SPECIFICATION
pub type Scoped<'a> = (&'a Ast, Env<'a>);

/// `UNCHANGED v` for an `ENABLED <<A>>_v` subscript with its scope, without its lifetime
pub type SubErased = (&'static Ast, Env<'static>);

/// Why the SPECIFICATION was not split
#[derive(Debug)]
pub enum SpecRefusal {
    /// TLC rejects the cfg too: its exit 151
    Config(String),
    /// TLC rejects a temporal formula in SPECIFICATION (`EC.TLC_LIVE_CANNOT_HANDLE_FORMULA`,
    /// exit 255), such as `[]P` for an `OpApplNode` `P` at constant or state level
    Temporal(String),
    /// outside what the generator lowers
    Unsupported(String),
}

/// What TLC's top-level `defns` table holds for a name in the cfg file
#[derive(Clone, Copy, Debug)]
pub enum CfgBinding<'s, 'a> {
    /// A standard module Java method (directly, even with a cfg value override, or via `x <- StdOp`)
    JavaMethod(&'s str),
    /// A spec definition, declared constant, cfg table, or user/built-in `<-` substitution
    Def(&'a Def),
    /// Defined in the root scope by an unlowered non-Java module (such as `TLAPS` or `Reals`),
    /// which TLC evaluates as a TLA+ definition but the generator skips
    Skipped(&'s str),
    /// Not defined in the spec
    Undefined,
}

impl<'a, B: crate::const_eval::BuiltinsAccess, C: std::borrow::Borrow<crate::stage::GenCore<'a>>>
    Gen<'a, B, C>
{
    /// Records the action a branch is named for, in the order Next reaches it, so coverage
    /// can list one no slot takes where TLC lists it
    pub(crate) fn note_action(&self, br: &Cx) {
        if let Some(n) = &br.act.name {
            let base = n.split_once('(').map_or(n.as_str(), |(b, _)| b);
            let mut seen = self.actions.borrow_mut();
            if !seen.iter().any(|a| a == base) {
                seen.push(base.to_string());
            }
        }
    }

    fn guard(&self, br: Cx, v: V) -> R<Option<Cx>> {
        self.note_action(&br);
        let mut br = br;
        Ok(match v {
            V::C(CV::Bool(true)) => Some(br),
            // errors, early encoding overflows and effects run before a guard that never
            // holds are still reached along the prefix before it
            V::C(CV::Bool(false))
                if br.err_at.is_empty()
                    && !br.checks.iter().any(|(_, k)| k.early_overflow())
                    && br.effects.run().is_empty()
                    && br.effects.start().is_empty() =>
            {
                // the action the branch is named for when it ends here, which TLC lists at 0:0
                // unless another branch of it builds a successor
                if let Some(n) = &br.act.name {
                    let base = n.split_once('(').map_or(n.as_str(), |(b, _)| b);
                    self.dead_actions.borrow_mut().insert(base.to_string());
                }
                None
            }
            V::C(CV::Bool(false)) => {
                // promote any early overflow checks not yet in err_at so the dead branch
                // still stops the run wherever the prefix guards before this false guard hold
                let pos = (
                    br.pre.len(),
                    br.post.len(),
                    br.family.len(),
                    br.effects.run().len(),
                );
                for (i, (code, kind)) in br.checks.iter().enumerate() {
                    if kind.early_overflow()
                        && !code.is_true()
                        && !br
                            .err_at
                            .iter()
                            .any(|(eo, _, _, _, _, ek, _)| eo == code && ek == kind)
                    {
                        br.err_at
                            .push((code.clone(), pos.0, pos.1, pos.2, pos.3, *kind, i));
                    }
                }
                br.dead = true;
                Some(br)
            }
            V::B(c) => {
                br.push_guard(c);
                Some(br)
            }
            // a guard read from the arena is TLC's error where it is no Boolean
            V::H(h) => {
                let b = self.h_bool(&mut br, &h);
                return self.guard(br, b);
            }
            _ => return Err(format!("action guard is not a boolean: {v:?}")),
        })
    }

    /// Folds a primeless fork into branch `br` as a guard plus a branch count, so its
    /// branches, which all yield the same successor, stay one slot
    fn count_guard(&self, mut br: Cx, env: &Env<'a>, e: &'a Ast) -> R<Option<Cx>> {
        br.used_prime = false;
        let sets = self.rt.sets();
        let m = self.mult(&mut br, env, e)?;
        // a fork of at most one branch, such as an action's `\A` whose instances do not fork,
        // runs every write before its one successor in TLC too
        let one_branch =
            matches!(m, V::C(CV::Int(0 | 1))) || self.irange(&m).is_some_and(|(_, hi)| hi <= 1);
        if self.rt.sets() > sets && !one_branch {
            self.forked_sets.set(true);
        }
        match m {
            V::C(CV::Int(0)) => self.guard(br, V::C(CV::Bool(false))),
            V::C(CV::Int(1)) => Ok(Some(br)),
            V::C(CV::Int(_)) => {
                br.mult.push(m);
                Ok(Some(br))
            }
            _ => {
                let g = self.positive(&mut br, m.clone())?;
                let used = br.used_prime;
                let Some(mut b) = self.guard(br, g)? else {
                    return Ok(None);
                };
                b.used_prime = used;
                b.mult.push(m);
                Ok(Some(b))
            }
        }
    }

    /// Evaluates `e` as a guard in branch `br`
    fn guard_expr(&self, mut br: Cx, env: &Env<'a>, e: &'a Ast) -> R<Option<Cx>> {
        br.used_prime = false;
        let truncs = br.truncs;
        let cut_from = br.cut.len();
        let (v, seen) = self.ev_watching(&mut br, env, e)?;
        match v {
            // the cap that cut the Append short also bounds its length, so a guard such as
            // `Len(Append(s, x)) > N` folds to false whatever TLC finds, and dropping the
            // branch would drop the check that catches the cut; where no successor is built the
            // check is kept where the guards before it hold, so the branch stays to raise it
            Some(V::C(CV::Bool(false))) if br.truncs > truncs && !br.builds_nothing() => Err(
                "a guard that appends past the sequence capacity a CONSTRAINT bounds, and is false by that bound alone, is not supported"
                    .into(),
            ),
            Some(v @ V::C(CV::Bool(_))) => {
                self.raise_folded_cuts_from(&mut br, &seen, cut_from);
                self.guard(br, v)
            }
            Some(v) => match self.branch_bool(&mut br, v)? {
                Some(v) => self.guard(br, v),
                None => Ok(Some(br)),
            },
            None => Ok(Some(br)),
        }
    }

    /// The condition `v` of a guard, IF or CASE arm in branch `br` as the Boolean TLC expects:
    /// where it may be none, TLC's error is a check on the states where it is none, and where
    /// it is never one the branch ends at that error as `ev_branch` ends it (None)
    fn branch_bool(&self, br: &mut Cx, v: V) -> R<Option<V>> {
        let mark = (br.checks.len(), br.err_at.len());
        match self.expect_bool(br, v) {
            Ok(v) => Ok(Some(v)),
            Err(m) => self.fail_branch(br, mark, m).map(|()| None),
        }
    }

    /// Evaluates `e` in branch `br` as `ev_branch` does, with the variables it reads primed
    fn ev_watching(
        &self,
        br: &mut Cx,
        env: &Env<'a>,
        e: &'a Ast,
    ) -> R<(Option<V>, BTreeSet<String>)> {
        let (r, seen) = br.watching_primed(|br| self.ev_branch(br, env, e));
        Ok((r?, seen))
    }

    /// Evaluates `e` in branch `br`, or ends the branch at a TLA+ evaluation error, which TLC
    /// raises only when the branch's guards so far hold. A branch with no guard would raise it
    /// in every state, more likely a gap in the staging than in the spec, so it stays fatal,
    /// unless a search for a witness may stop at an earlier branch first, or the error is a
    /// primed variable read before Next assigns it
    fn ev_branch(&self, br: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<Option<V>> {
        let mark = (br.checks.len(), br.err_at.len());
        match self.ev(br, env, e) {
            Ok(v) => Ok(Some(v)),
            Err(m) => self.fail_branch(br, mark, m).map(|()| None),
        }
    }

    /// Ends branch `br` at error `m`, raised by staging that began when the branch had the
    /// checks and errors `mark` counts, as `ev_branch` does; any other error stays fatal
    pub(crate) fn fail_branch(&self, br: &mut Cx, mark: (usize, usize), m: String) -> R<()> {
        // under --tlc-ints an error of TLC's integer arithmetic in an action (an overflow,
        // 0^0, a negative exponent) is TLC's error, never a gap in the staging
        let overflow = self.tlc_ints
            && !br.init
            && crate::cv::eval_message(&m).is_some_and(crate::stage::is_int_error);
        // an Init branch that raises ends there, as TLC finds the states before it first
        let in_init = br.when == crate::rt::When::Init;
        // a primed variable read before Next assigns it is the spec's error wherever the read
        // is reached, as TLC finds it on the first state it expands; an error reached after an
        // earlier raised sequence cut in the same expression may only be reached because the
        // cut-short sequence folded differently, so keep the cut check ahead of the error
        let has_prior_cut = br.err_at[mark.1..]
            .iter()
            .any(|(_, _, _, _, _, k, _)| k.is_cut());
        let guarded = br.witness
            || br.after_live
            || overflow
            || in_init
            || has_prior_cut
            || crate::stage::is_unassigned_prime(&m)
            || !(br.pre.is_empty() && br.post.is_empty());
        if !(m.starts_with(EVAL_ERROR) && guarded) {
            return Err(m);
        }
        // Keep earlier stopping checks (errors, assertions, and encoding overflows) ahead of
        // this evaluation error so an unreachable error arm reached via a cut-short or
        // overflowing value cannot shadow the overflow; neutralize non-stopping checks without
        // shifting check indices.
        let pos = (
            br.pre.len(),
            br.post.len(),
            br.family.len(),
            br.effects.run().len(),
        );
        for i in mark.0..br.checks.len() {
            let (code, kind) = br.checks[i].clone();
            if kind.overflows() && !code.is_true() {
                if !br
                    .err_at
                    .iter()
                    .any(|(eo, _, _, _, _, ek, _)| eo == &code && ek == &kind)
                {
                    br.err_at.push((code, pos.0, pos.1, pos.2, pos.3, kind, i));
                }
            } else if !kind.raises() && !br.err_at.iter().any(|e| e.6 == i) {
                br.checks[i].0 = "true".into();
            }
        }
        br.failed_check = Some(br.checks.len());
        br.checks
            .push(("false".into(), crate::stage::eval_error_check_kind(&m)));
        br.failed = crate::stage::BranchFailure::from_eval(&m);
        Ok(())
    }

    fn is_var(&self, n: &str) -> bool {
        self.vars.iter().any(|v| v == n)
    }

    /// The variable an assignment target names: `x'` in Next, `x` in Init, also through an
    /// operator parameter that was passed one, and through the substitution of a variable of a
    /// parameterized instance
    fn target(&self, br: &Cx, env: &Env<'a>, lhs: &'a Ast) -> Option<String> {
        self.target_at(br.init, &br.fresh, env, lhs, false)
    }

    /// `target` for `lhs`, which sits under a prime when `primed`, with the fresh variables
    /// `fresh` (`Cx::fresh`)
    fn target_at(
        &self,
        init: bool,
        fresh: &Fresh,
        env: &Env<'a>,
        lhs: &'a Ast,
        primed: bool,
    ) -> Option<String> {
        match lhs {
            Ast::Label(x) => self.target_at(init, fresh, env, x, primed),
            Ast::Prime(x) if !init && !primed => self.target_at(init, fresh, env, x, true),
            Ast::Ident(v) if primed && self.is_var(v) && lookup(env, v).is_none() => {
                Some(v.clone())
            }
            Ast::Ident(v) if primed && is_fresh(fresh, v) && lookup(env, v).is_none() => {
                Some(v.clone())
            }
            // TLC's getPrimedVar sees through LET to the target its body names
            Ast::Let(defs, body) => {
                let e2 = self.bind_let(env, defs);
                self.target_at(init, fresh, &e2, body, primed)
            }
            Ast::Ident(n) => match lookup(env, n) {
                // q' for a parameter q passed a variable
                Some(Bind::Lazy(a, e2, _))
                    if !primed || matches!(a, Ast::Ident(_) | Ast::Apply(..)) =>
                {
                    let e2 = e2.clone();
                    self.target_at(init, &self.narrowed(fresh, a), &e2, a, primed)
                }
                Some(_) => None,
                None if !primed && init && self.is_var(n) => Some(n.clone()),
                None => self
                    .alias(n)
                    .and_then(|a| self.target_at(init, fresh, &None, a, primed)),
            },
            // `P!__sub_v(k)` for `P(k) == INSTANCE M WITH v <- e`: the variable e names with the
            // instance's arguments; under ENABLED such a v is refused when primed (`Cx::fresh`)
            Ast::Apply(n, args)
                if !is_fresh(fresh, n)
                    && self.abstract_vars.contains(n)
                    && lookup(env, n).is_none() =>
            {
                let (body, e) = self.user_call(env, n, args).ok()??;
                self.target_at(init, fresh, &e, body, primed)
            }
            _ => None,
        }
    }

    /// The name a nullary definition such as `x == v` stands for, as INSTANCE's `contents <- v`
    /// defines one; `x` is then the variable `v` wherever it is assigned
    ///
    /// So is `a == x'`, whose use `a = e` assigns x as TLC's getPrimedVar finds it
    fn alias(&self, n: &str) -> Option<&'a Ast> {
        let n = self.resolve_subst(n)?;
        match self.defs.get(n).copied() {
            Some(d)
                if d.params.is_empty()
                    && !self.startup.iter().any(|s| s == n)
                    && matches!(&d.body, Ast::Ident(_) | Ast::Prime(_) | Ast::Let(..)) =>
            {
                Some(&d.body)
            }
            _ => None,
        }
    }

    /// For an `\E x \in D` over a large runtime domain, the branch with x bound to the
    /// value a new loop level of the slot is at, so one family slot walks the domain at run
    /// time instead of one slot per value. D is `SUBSET S` for a runtime set S of more than
    /// `FAMILY_MIN` candidates, or a range `a..b`, or a product of ranges, with runtime ends
    /// spanning more than `FAMILY_SPAN` values (a level per range)
    ///
    /// A subset level walks the subsets in increasing order from the empty set, as TLC's
    /// normalized enumeration does: its cursor is 0 before the empty set and after each
    /// subset holds the next with bit 63 set. A range level's cursor is 0 before `a`, or
    /// one more than the offset from `a`
    ///
    /// D may also be a set the arena lists: a set of interned values, `SUBSET` of one, or a
    /// large constant in a model that has an arena, whose level walks the members in TLC's
    /// order (`h_level`). The flag returned is whether only the arena lists D, so that no
    /// unrolling can stand in
    fn family(
        &self,
        br: &Cx,
        env: &Env<'a>,
        bounds: &'a [Bound],
        site: usize,
    ) -> R<Option<(Cx, Env<'a>, bool)>> {
        if br.init || br.no_family || self.unroll_sites.borrow().contains(&site) {
            return Ok(None);
        }
        let [b] = bounds else { return Ok(None) };
        if b.tuple || b.names.len() != 1 {
            return Ok(None);
        }
        let name = &b.names[0];
        // a witness search's loop steps a cursor of its own (`Gen::witness_loop`)
        let it: &str = br.cursor.as_deref().unwrap_or("it");
        let mut b0 = br.clone();
        b0.used_prime = false;
        let ranges: Option<Vec<(&'a Ast, &'a Ast)>> = match &b.set {
            Ast::Bin("..", lo, hi) => Some(vec![(&**lo, &**hi)]),
            Ast::Product(ps) => ps
                .iter()
                .map(|p| match p {
                    Ast::Bin("..", lo, hi) => Some((&**lo, &**hi)),
                    _ => None,
                })
                .collect(),
            _ => None,
        };
        let mut only = false;
        let value = if let Some(ranges) = ranges {
            if br.family.len() + ranges.len() > FAMILY_LEVELS {
                return Ok(None);
            }
            let mut ends = Vec::new();
            let mut span = 1i64;
            for (lo, hi) in &ranges {
                let lo = self.ev(&mut b0, env, lo)?;
                let hi = self.ev(&mut b0, env, hi)?;
                if !matches!(lo, V::C(CV::Int(_)) | V::I(_))
                    || !matches!(hi, V::C(CV::Int(_)) | V::I(_))
                {
                    return Ok(None);
                }
                span = match (self.irange(&lo), self.irange(&hi)) {
                    (Some((l, _)), Some((_, h))) => span.saturating_mul((h - l + 1).max(0)),
                    _ => i64::MAX,
                };
                ends.push((lo, hi));
            }
            if span <= FAMILY_SPAN
                || ends
                    .iter()
                    .all(|(l, h)| matches!((l, h), (V::C(_), V::C(_))))
            {
                return Ok(None);
            }
            let mut xs = Vec::new();
            for (lo, hi) in ends {
                let j = b0.family.len();
                let (Some((lmin, _)), Some((_, hmax))) = (self.irange(&lo), self.irange(&hi))
                else {
                    return Ok(None);
                };
                let (lo, hi) = (int_code(&lo), int_code(&hi));
                let x = self.ti(
                    &mut b0,
                    format!(
                        "if {it}[{j}] == 0 {{ {lo} }} else {{ {lo} + ({it}[{j}] - 1) as i64 }}"
                    ),
                    Some((lmin, hmax.max(lmin))),
                );
                let V::I(cur) = &x else { unreachable!() };
                let has = self.t(&mut b0, "bool", format!("{lo} <= {hi}"));
                let next = format!("if {cur} < {hi} {{ ({cur} - {lo} + 2) as u64 }} else {{ 0 }}");
                b0.family
                    .push(self.loop_level(site, cur.clone(), has, next));
                xs.push(x);
            }
            if xs.len() == 1 {
                xs.pop().unwrap()
            } else {
                V::Tup(xs)
            }
        } else {
            if br.family.len() >= FAMILY_LEVELS {
                return Ok(None);
            }
            let set = self.ev(&mut b0, env, &b.set)?;
            if let V::Set(u, ws) = &set {
                let Some((b1, x)) = self.member_level(br, b0, u, ws, it, site)? else {
                    return Ok(None);
                };
                let (b1, e2) = self.family_branch(br, b1, env, name, x);
                return Ok(Some((b1, e2, false)));
            }
            // a set of interned values, or SUBSET of one, which the arena lists: the level
            // walks its members in TLC's order
            let listed = match &set {
                V::H(h) => Some(h.clone()),
                // a large constant domain in a model that has an arena: one slot walks the
                // seeded set instead of one slot per member
                V::C(c)
                    if self.interned() && c.elems().is_ok_and(|xs| xs.len() > FAMILY_CONST_MIN) =>
                {
                    Some(self.h_const(c)?)
                }
                V::X(sx) => match &**sx {
                    SetX::Subset(V::H(h)) => Some(self.h_call(&mut b0, "u32", "powerset", h)),
                    // a runtime set too wide for the bitset cursor below: the arena lists
                    // the subsets of the members it holds
                    SetX::Subset(inner) if self.interned() => {
                        match self.materialize(&mut b0, inner)? {
                            s @ V::Set(..) if matches!(&s, V::Set(u, _) if u.len() > 63) => {
                                let h = self.lift(&mut b0, &s)?;
                                Some(self.h_call(&mut b0, "u32", "powerset", &h))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(h) = listed {
                let (cur, level) = self.h_level(&mut b0, &h, site);
                b0.family.push(level);
                only = Self::h_set(&set);
                cur
            } else {
                let V::X(sx) = set else {
                    return Ok(None);
                };
                let SetX::Subset(inner) = *sx else {
                    return Ok(None);
                };
                let V::Set(u, ws) = self.materialize(&mut b0, &inner)? else {
                    return Ok(None);
                };
                // bit 63 of the cursor marks a walk in progress. The cursor steps through the
                // submasks in TLC's order (`subset_next`) of the members' bits permuted into
                // TLC's order, where the universe lists them otherwise; a witness search, or
                // one whose order is not known, unrolls the powerset instead
                if u.len() > 63 || ws.len() != 1 || ws[0].1.count_ones() <= FAMILY_MIN || br.witness
                {
                    return Ok(None);
                }
                let perm = if self.in_tlc_order(&u.list) {
                    None
                } else {
                    match self.order.members(&u.list.iter().collect::<Vec<_>>()) {
                        Some(p) => Some(p),
                        None => return Ok(None),
                    }
                };
                let j = b0.family.len();
                let (code, may) = ws[0].clone();
                let avail = self.t(&mut b0, "u64", code);
                // bit `from` of `x` moved to bit `to`, for each pair a member may take
                let moved = |x: &str, pairs: &mut dyn Iterator<Item = (usize, usize)>| {
                    let terms: Vec<String> = pairs
                        .map(|(from, to)| format!("((({x}) >> {from}) & 1) << {to}"))
                        .collect();
                    if terms.is_empty() {
                        "0u64".to_string()
                    } else {
                        terms.join(" | ")
                    }
                };
                let held = |i: usize| may >> i & 1 == 1;
                let walked = match &perm {
                    None => avail.clone(),
                    Some(perm) => {
                        let e = moved(
                            &avail,
                            &mut perm
                                .iter()
                                .enumerate()
                                .filter(|&(_, &i)| held(i))
                                .map(|(q, &i)| (i, q)),
                        );
                        self.t(&mut b0, "u64", e)
                    }
                };
                let sub = self.t(&mut b0, "u64", format!("{it}[{j}] & !(1u64 << 63)"));
                self.subset_walk.set(true);
                let next = format!(
                    "if {sub} == {walked} {{ 0 }} else {{ subset_next({sub}, {walked}) | (1u64 << 63) }}"
                );
                let value = match &perm {
                    None => sub.clone(),
                    Some(perm) => {
                        let e = moved(
                            &sub,
                            &mut perm
                                .iter()
                                .enumerate()
                                .filter(|&(_, &i)| held(i))
                                .map(|(q, &i)| (q, i)),
                        );
                        self.t(&mut b0, "u64", e)
                    }
                };
                b0.family
                    .push(self.loop_level(site, sub, "true".into(), next));
                V::Set(u, vec![(value, may)])
            }
        };
        let (b0, e2) = self.family_branch(br, b0, env, name, value);
        Ok(Some((b0, e2, only)))
    }

    /// The branch `b0` of `\E name \in D` from `br`, with a new loop level, and its scope
    /// binding `name` to the level's `value`
    fn family_branch(
        &self,
        br: &Cx,
        mut b0: Cx,
        env: &Env<'a>,
        name: &str,
        value: V,
    ) -> (Cx, Env<'a>) {
        b0.used_prime = br.used_prime;
        b0.label.push(format!("{name}=*"));
        // TLC splits Next at an \E only over a constant domain
        b0.act.fixed = true;
        (b0, bind(env, name, Bind::Val(value)))
    }
    /// Runs `walk`, an action walked without the conjuncts after it (`Gen::cont` when
    /// `more` says some follow), so a lazy filter in it, whose members TLC interleaves with
    /// those conjuncts, refuses rather than pulling every member first
    fn detached<T>(&self, more: bool, walk: impl FnOnce() -> T) -> T {
        let outer = self.cont.replace(self.cont.get() || more);
        let r = walk();
        self.cont.set(outer);
        r
    }

    /// Runs `cont` on branch `br` unless `br` already failed or is dead. The instances of an
    /// `\A` are left to the caller as the walk's tail
    pub(super) fn run_cont(&self, mut br: Cx, cont: &Rc<Cont<'a>>) -> R<Walk<'a>> {
        if br.failed.is_some() || br.dead {
            return Ok(vec![br].into());
        }
        match cont.as_ref() {
            Cont::Done => {
                if !self.cont.get() && !self.in_family_trial.get() && !br.witness && !br.ghost {
                    br.touch_assigned();
                }
                Ok(vec![br].into())
            }
            Cont::RestoreFresh(was, next) => {
                br.fresh = was.clone();
                self.run_cont(br, next)
            }
            Cont::RestoreDepth(was, next) => {
                let cur = self.depth.replace(*was);
                let r = self.run_cont(br, next);
                self.depth.set(cur);
                r
            }
            // TLC takes the conjunct from its list of conjuncts still to come, which once every
            // variable is assigned it tests as a Boolean (Tool.java getNextStatesAllAssigned)
            Cont::Conj(e, env, next) if self.walks_assigned(&br) => {
                self.enumerate_guard(e, env, br, next)
            }
            Cont::Conj(e, env, next) => self.enumerate_cont(e, env, br, next),
            Cont::Instances(..) => Ok(Walk {
                done: Vec::new(),
                tail: Some(Box::new(Tail {
                    br,
                    cont: cont.clone(),
                    depth: self.depth.get(),
                    detached: self.cont.get(),
                })),
            }),
        }
    }

    /// The branches `w` leaves once its tail ran: the trampoline that takes one `\A`
    /// instance at a time, each with the call depth and detached flag it was reached with
    pub(super) fn force(&self, w: Walk<'a>) -> R<Vec<Cx>> {
        let Walk { mut done, mut tail } = w;
        while let Some(t) = tail.take() {
            let t = *t;
            let depth = self.depth.replace(t.depth);
            let detached = self.cont.replace(t.detached);
            let r = self.instance(t.br, &t.cont);
            self.depth.set(depth);
            self.cont.set(detached);
            let w = r?;
            done.extend(w.done);
            self.within_cap(&done)?;
            tail = w.tail;
        }
        Ok(done)
    }

    /// One instance of an action-level `\A` on `br`: the body for the element `cont` (a
    /// `Cont::Instances`) is at, with the instances after it, then the continuation after
    /// the `\A`, as what follows
    fn instance(&self, br: Cx, cont: &Rc<Cont<'a>>) -> R<Walk<'a>> {
        let Cont::Instances(body, items, at, next) = cont.as_ref() else {
            unreachable!("a tail runs the instances of an \\A")
        };
        let rest = if at + 1 < items.len() {
            Rc::new(Cont::Instances(body, items.clone(), at + 1, next.clone()))
        } else {
            next.clone()
        };
        let (env, g) = &items[*at];
        match g {
            V::C(CV::Bool(true)) => self.enumerate_instance(body, env, br, &rest),
            V::C(CV::Bool(false)) => self.run_cont(br, &rest),
            _ => {
                // an element outside a runtime domain has no instance
                let mut out = Vec::new();
                if let Some(x) = self.guard(br.clone(), g.clone())? {
                    out.extend(self.force(self.enumerate_instance(body, env, x, &rest)?)?);
                    self.within_cap(&out)?;
                }
                let mut b1 = br;
                let used = b1.used_prime;
                let ng = self.not(&mut b1, g.clone())?;
                b1.used_prime = used;
                match self.guard(b1, ng)? {
                    Some(y) => Ok(Walk::after(out, self.run_cont(y, &rest)?)),
                    None => Ok(out.into()),
                }
            }
        }
    }

    /// The body of one instance of an action-level `\A` on `br`, then `cont`. TLC puts every
    /// instance on its list of conjuncts still to come (Tool.java OPCODE_aa), so its successor
    /// walk tests each as a Boolean once every variable is assigned, as it does the conjuncts
    /// after the first
    fn enumerate_instance(
        &self,
        body: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if self.walks_assigned(&br) {
            return self.enumerate_guard(body, env, br, cont);
        }
        self.enumerate_cont(body, env, br, cont)
    }

    /// Runs `cont` on every branch in `brs` in order
    pub(super) fn run_cont_all(&self, brs: Vec<Cx>, cont: &Rc<Cont<'a>>) -> R<Walk<'a>> {
        if matches!(cont.as_ref(), Cont::Done) {
            if !self.cont.get() && !self.in_family_trial.get() {
                for b in &brs {
                    if !b.dead && b.failed.is_none() && !b.witness && !b.ghost {
                        b.touch_assigned();
                    }
                }
            }
            return Ok(brs.into());
        }
        let mut out = Vec::new();
        let n = brs.len();
        for (i, b) in brs.into_iter().enumerate() {
            if i + 1 == n {
                return Ok(Walk::after(out, self.run_cont(b, cont)?));
            }
            out.extend(self.force(self.run_cont(b, cont)?)?);
            self.within_cap(&out)?;
        }
        Ok(out.into())
    }

    /// The branch `b0` of `\E x \in S` over the runtime bitset S (universe `u`, words `ws`) with
    /// a loop level walking S's members in universe order, and the member it is at, an index
    /// into `u`; None where S's universe has at most `Gen::action_unroll` candidates (in a
    /// search with its own cursor, `ENABLED` or a liveness atom, `WITNESS_ELEMS`), which unroll
    /// unless that copies over `FAMILY_COPY_BYTES` of the branch's code, or where a witness
    /// search would walk them in an order other than TLC's. The level's
    /// cursor is 0 before the first member, else one more than the member's index
    fn member_level(
        &self,
        br: &Cx,
        mut b0: Cx,
        u: &Rc<crate::cv::Univ>,
        ws: &[(String, u64)],
        it: &str,
        site: usize,
    ) -> R<Option<(Cx, V)>> {
        let may: u32 = ws.iter().map(|(_, m)| m.count_ones()).sum();
        let unroll = if br.cursor.is_some() {
            WITNESS_ELEMS
        } else {
            self.action_unroll
        };
        let copies = || {
            b0.stmts
                .iter()
                .map(crate::stage::Stmt::rendered_len)
                .sum::<usize>()
                * may as usize
        };
        if (may <= unroll && copies() <= FAMILY_COPY_BYTES) || br.family.len() >= FAMILY_LEVELS {
            if may > WITNESS_ELEMS && br.cursor.is_none() {
                self.unrolled_members.set(true);
                crate::stage::UNROLLED_MEMBERS.with(|u| u.set(true));
            }
            return Ok(None);
        }
        // TLC enumerates a set in its own value order, which a universe need not list, as
        // it lists strings and field names by their text: the level then walks the members'
        // bits permuted into TLC's order, or unrolls where that order is not known
        let perm = if self.in_tlc_order(&u.list) {
            None
        } else {
            match self.order.members(&u.list.iter().collect::<Vec<_>>()) {
                Some(p) => Some(p),
                None => return Ok(None),
            }
        };
        let j = b0.family.len();
        let masked: Vec<(usize, String)> = ws
            .iter()
            .enumerate()
            .filter(|(_, (_, m))| *m != 0)
            .map(|(k, (c, m))| (k, self.t(&mut b0, "u64", format!("({c}) & {m}"))))
            .collect();
        // the words the level walks: the members' bits in universe order, or at TLC position
        // q the bit of member `perm[q]`
        let words: Vec<(usize, String)> = match &perm {
            None => masked,
            Some(perm) => {
                let mut out = Vec::new();
                for (pk, qs) in perm.chunks(64).enumerate() {
                    let terms: Vec<String> = qs
                        .iter()
                        .enumerate()
                        .filter_map(|(b, &i)| {
                            let (k, bit) = (i / 64, i % 64);
                            let (_, w) = masked.iter().find(|(mk, _)| *mk == k)?;
                            (ws[k].1 >> bit & 1 == 1)
                                .then(|| format!("((({w}) >> {bit}) & 1) << {b}"))
                        })
                        .collect();
                    if !terms.is_empty() {
                        out.push((pk, self.t(&mut b0, "u64", terms.join(" | "))));
                    }
                }
                out
            }
        };
        // the first member at or past word `from`'s bits `mask`, as its position plus one
        let first = |mask: &dyn Fn(usize) -> String| {
            let mut e = "0".to_string();
            for (k, w) in words.iter().rev() {
                let m = mask(*k);
                e = format!(
                    "if ({w} & {m}) != 0 {{ {} + ({w} & {m}).trailing_zeros() as u64 }} else {{ {e} }}",
                    k * 64 + 1
                );
            }
            e
        };
        let start = first(&|_| "u64::MAX".to_string());
        let cur = self.t(
            &mut b0,
            "u64",
            format!("(if {it}[{j}] == 0 {{ {start} }} else {{ {it}[{j}] }}).wrapping_sub(1)"),
        );
        let has = if words.is_empty() {
            "false".to_string()
        } else {
            words
                .iter()
                .map(|(_, w)| format!("{w} != 0"))
                .collect::<Vec<_>>()
                .join(" || ")
        };
        // the bits past `cur` in word k: none below its word, those above it in its word
        let next = first(&|k| {
            format!(
                "(if ({cur} >> 6) < {k} {{ u64::MAX }} else if ({cur} >> 6) == {k} {{ (u64::MAX << ({cur} & 63)) << 1 }} else {{ 0 }})"
            )
        });
        // the member at TLC position `cur`, as its index into the universe
        let member = match &perm {
            None => cur.clone(),
            Some(perm) => {
                fn pick(cur: &str, perm: &[usize], lo: usize) -> String {
                    if perm.len() == 1 {
                        return format!("{}u64", perm[0]);
                    }
                    let mid = perm.len() / 2;
                    format!(
                        "if {cur} < {} {{ {} }} else {{ {} }}",
                        lo + mid,
                        pick(cur, &perm[..mid], lo),
                        pick(cur, &perm[mid..], lo + mid)
                    )
                }
                self.t(&mut b0, "u64", pick(&cur, perm, 0))
            }
        };
        b0.family
            .push(self.loop_level(site, cur, format!("({has})"), next));
        Ok(Some((b0, V::E(u.clone(), member))))
    }

    /// `enumerate_cont` for `e`, code a call or an argument enters, with the branch's fresh
    /// variables narrowed to those that still enclose it (`Gen::narrowed`)
    fn enumerate_in_cont(
        &self,
        e: &'a Ast,
        env: &Env<'a>,
        mut br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if br.fresh.is_none() {
            return self.enumerate_cont(e, env, br, cont);
        }
        let was = br.fresh.clone();
        br.fresh = self.narrowed(&was, e);
        let next = Rc::new(Cont::RestoreFresh(was, cont.clone()));
        self.enumerate_cont(e, env, br, &next)
    }

    /// `v' \in s` where `s` is a sparse set, whose members are known only at run time: one
    /// branch per slot, in TLC's value order, each taken where its slot holds a member; None
    /// for any other set. Kept out of `enumerate`, whose frame every nested call of an action
    /// stacks
    #[inline(never)]
    fn pick_sparse(
        &self,
        b0: &mut Cx,
        v: &str,
        env: &Env<'a>,
        rhs: &'a Ast,
        s: &V,
        s_orig: &OriginTree,
    ) -> R<Option<Vec<Cx>>> {
        let Some(members) = self.sparse_members(b0, s)? else {
            return Ok(None);
        };
        // which runtime member holds a cached function is not known
        let cond = s_orig.flatten_conditional();
        self.record_fn_norm(b0, &cond)?;
        self.record_stored(b0, v, &cond)?;
        b0.act.fixed = true;
        let mut out = Vec::new();
        for (i, (x, g)) in members.into_iter().enumerate() {
            let Some(mut b) = self.guard(b0.clone(), g)? else {
                continue;
            };
            b.label.push(format!("{v}'=<member {i}>"));
            let x = self.stored_member(v, env, rhs, x);
            b.assigns.insert(v.to_string(), x);
            out.push(b);
        }
        if out.is_empty() {
            out.extend(self.guard(b0.clone(), V::C(CV::Bool(false)))?);
        }
        Ok(Some(out))
    }

    pub fn enumerate(&self, e: &'a Ast, env: &Env<'a>, br: Cx) -> R<Vec<Cx>> {
        let w = self.enumerate_cont(e, env, br, &Rc::new(Cont::Done))?;
        self.force(w)
    }

    fn enumerate_cont(
        &self,
        e: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // once Init has assigned every variable, TLC's getInitStates evaluates the rest
        // with eval (short-circuiting boolean guards, without branching or repeating states)
        if br.init && self.all_assigned(&br) {
            return self.enumerate_guard(e, env, br, cont);
        }
        // TLC splits Next into actions only through a label, `\/`, `\E`, LET and an operator
        // call (Tool.getActions, getActionsAppl): any other form, a conjunction list of one
        // included, is one action named for the operator the split last entered
        let mut br = br;
        if !matches!(
            e,
            Ast::Label(_)
                | Ast::Or(_)
                | Ast::Quant(false, ..)
                | Ast::Let(..)
                | Ast::Apply(..)
                | Ast::Ident(_)
        ) {
            br.act.fixed = true;
        }
        // every arm with locals of its own is a method, so a recursive action's frames stay
        // small even unoptimized, where each local and temporary keeps its own stack slot
        if let Some(folded) = self.enumerate_folded(e, env, &br)? {
            return self.run_cont_all(folded, cont);
        }
        if matches!(e, Ast::Quant(..))
            && self.interned()
            && let Some(brs) = self.enumerate_h_quant(e, env, &br, cont)?
        {
            return self.run_cont_all(brs, cont);
        }
        match e {
            Ast::Label(x) => self.enumerate_cont(x, env, br, cont),
            Ast::And(xs) => self.enumerate_and(xs, env, br, cont),
            // on a step whose successor is known, the composition is a Boolean
            Ast::Bin(op, ..) if *op == CDOT && self.cdot && br.step => {
                self.enumerate_guard(e, env, br, cont)
            }
            Ast::Bin(op, a, b) if *op == CDOT && self.cdot => {
                self.enumerate_cdot_cont(a, b, env, br, cont)
            }
            Ast::Or(xs) => self.enumerate_or(xs, env, br, cont),
            Ast::Quant(false, bounds, body) => {
                self.enumerate_exists(e, bounds, body, env, br, cont)
            }
            Ast::Quant(true, bounds, body) => self.enumerate_every(bounds, body, env, br, cont),
            Ast::If(c, a, b) => self.enumerate_if(br, env, c, a, Some(b), cont),
            // TLC walks Q as an action where P holds, so a fork in Q is searched with the
            // conjuncts after it (Tool.java getNextStates and enabled, OPCODE_implies)
            Ast::Bin("=>", p, q) => self.enumerate_if(br, env, p, q, None, cont),
            Ast::Case(arms, other) => self.enumerate_case(arms, other, env, br, cont),
            Ast::Let(defs, body) => self.enumerate_let(defs, body, env, br, cont),
            Ast::Apply(n, args) => self.enumerate_call(e, n, args, env, br, cont),
            Ast::App(f, args) if args.len() == 1 && self.action_fn(env, f).is_some() => {
                self.enumerate_fn_app(f, &args[0], env, br, cont)
            }
            Ast::Ident(n) => self.enumerate_ident(e, n, env, br, cont),
            Ast::Bin("=", lhs, rhs) => self.enumerate_eq(e, lhs, rhs, env, br, cont),
            Ast::Bin("\\in", lhs, rhs) => self.enumerate_member(e, lhs, rhs, env, br, cont),
            // TLC assigns each subset of S to an unassigned variable in `x' \subseteq S`, as
            // for `x' \in SUBSET S` (Tool.java getNextStates, OPCODE_subseteq), which the
            // generator does not stage; reading the variable instead would raise an error TLC
            // never raises
            Ast::Bin("\\subseteq", lhs, _)
                if self
                    .target(&br, env, lhs)
                    .is_some_and(|v| !br.assigns.contains_key(&v)) =>
            {
                Err(
                    "`\\subseteq` with a variable not yet assigned on its left, which TLC \
                     assigns each subset of the right side"
                        .into(),
                )
            }
            Ast::Unchanged(x) => self.enumerate_unchanged_cont(x, env, br, cont),
            Ast::Bool(true) => self.run_cont(br, cont),
            Ast::Bool(false) => self.enumerate_false(br, cont),
            // ENABLED is a state predicate, so in an action it is a guard
            Ast::Temporal("ENABLED", _) => self.enumerate_guard(e, env, br, cont),
            // [A]_v in an action is A \/ UNCHANGED v: TLC walks A's successors, then the
            // one leaving v unchanged (Tool.java getNextStates, OPCODE_sa)
            Ast::BoxAction(a, v) => self.enumerate_box_action(a, v, env, br, cont),
            // <<A>>_v walks A's successors, then keeps the ones that change v before the
            // conjuncts after it (Tool.java getNextStates and enabled, OPCODE_aa)
            Ast::Temporal("<<>>_", xs) if xs.len() == 2 => {
                self.enumerate_angle_action(&xs[0], &xs[1], env, br, cont)
            }
            Ast::Temporal(..) => Err("temporal operator inside an action".into()),
            _ => self.enumerate_guard(e, env, br, cont),
        }
    }

    /// `e` as a guard on `br`, then `cont` where it holds
    #[inline(never)]
    fn enumerate_guard(
        &self,
        e: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let Some(b) = self.guard_expr(br, env, e)? else {
            return Ok(Vec::new().into());
        };
        self.run_cont(b, cont)
    }

    /// `a \cdot b`, then `cont` on each branch it leaves
    #[inline(never)]
    fn enumerate_cdot_cont(
        &self,
        a: &'a Ast,
        b: &'a Ast,
        env: &Env<'a>,
        mut br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // TLC reads its property only when it reaches a composition, after the ASSUMEs; behind
        // a runtime guard or loop, stage the error so an unreached composition passes as in TLC
        if let Some(reason) = self.read_builtins(|b| b.cdot_disabled()) {
            let msg = format!(
                "action composition (\\cdot), which TLC evaluates only with -D{}=true, and {reason}",
                crate::const_eval::CDOT_PROPERTY
            );
            let guarded = br.witness
                || br.when == crate::rt::When::Init
                || !(br.pre.is_empty() && br.post.is_empty() && br.family.is_empty());
            if guarded {
                br.failed_check = Some(br.checks.len());
                br.checks.push(("false".into(), Kind::Error(Raise::Core)));
                br.failed = Some(crate::stage::BranchFailure::core(msg));
                return Ok(vec![br].into());
            }
            return Err(msg);
        }
        let (done, then) = self.enumerate_cdot(a, b, env, br, cont)?;
        Ok(Walk::after(done, self.run_cont_all(then, cont)?))
    }

    /// Each disjunct of `xs` in turn, each followed by `cont`
    #[inline(never)]
    fn enumerate_or(
        &self,
        xs: &'a [Ast],
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // SANY nests an infix chain, so `A \/ B \/ C` is walked as its flat list of
        // disjuncts, in the same order, rather than one frame per nesting level
        let xs = junction_leaves(xs, |x| match x {
            Ast::Or(ys) => Some(ys),
            _ => None,
        });
        // the last disjunct is a tail call; the others run their continuation before the next
        // disjunct is walked
        let mut out = Vec::new();
        let Some((last, init)) = xs.split_last() else {
            return Ok(out.into());
        };
        let mut had_live = br.after_live;
        for x in init {
            self.charge_clone(&br)?;
            let mut b = br.clone();
            b.after_live = had_live;
            let bs = self.force(self.enumerate_cont(x, env, b, cont)?)?;
            had_live |= bs.iter().any(|b| !b.dead && b.failed.is_none());
            out.extend(bs);
            self.within_cap(&out)?;
        }
        let mut last_br = br;
        last_br.after_live = had_live;
        Ok(Walk::after(
            out,
            self.enumerate_cont(last, env, last_br, cont)?,
        ))
    }

    /// `LET defs IN body`
    #[inline(never)]
    fn enumerate_let(
        &self,
        defs: &'a [Rc<Def>],
        body: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let env2 = self.bind_action_let(env, defs);
        self.enumerate_cont(body, &env2, br, cont)
    }

    /// `lhs = rhs`: an assignment where `lhs` is a primed variable not yet assigned, else a
    /// guard
    #[inline(never)]
    fn enumerate_eq(
        &self,
        e: &'a Ast,
        lhs: &'a Ast,
        rhs: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if let Some(v) = self.target(&br, env, lhs)
            && !br.assigns.contains_key(&v)
        {
            return self.assign_eq(br, &v, env, rhs, cont);
        }
        self.enumerate_guard(e, env, br, cont)
    }

    /// `UNCHANGED x`, then `cont` on each branch it leaves
    #[inline(never)]
    fn enumerate_unchanged_cont(
        &self,
        x: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let out = self.enumerate_unchanged(x, env, br)?;
        self.run_cont_all(out, cont)
    }

    /// `FALSE`, which leaves no branch, or the one a failure before it left
    #[inline(never)]
    fn enumerate_false(&self, br: Cx, cont: &Rc<Cont<'a>>) -> R<Walk<'a>> {
        let out: Vec<Cx> = self.guard(br, V::C(CV::Bool(false)))?.into_iter().collect();
        self.run_cont_all(out, cont)
    }

    /// The branches folding the primeless fork `e` leaves, or None to enumerate it instead
    fn enumerate_folded(&self, e: &'a Ast, env: &Env<'a>, br: &Cx) -> R<Option<Vec<Cx>>> {
        // the copies of Init's states TLC computes: with every variable assigned, it evaluates
        // the rest of Init as a Boolean
        if br.init_copies
            && matches!(e, Ast::Or(_) | Ast::Quant(..) | Ast::Bin("=>", ..))
            && self.vars.iter().all(|v| br.assigns.contains_key(v))
        {
            return Ok(Some(
                self.guard_expr(br.clone(), env, e)?.into_iter().collect(),
            ));
        }
        // in Init an unprimed `x \in S` assigns, so only Next folds primeless forks; once
        // every variable is assigned a primed one is a value too, which an arena model folds
        // as well, as its runtime sets can be too wide to fork per member
        if !br.init
            && (matches!(e, Ast::Or(_) | Ast::Quant(..) | Ast::Bin("=>", ..))
                || self.is_let_fn_app(env, e))
            && (self.is_primeless(e, env) || (self.interned() && self.all_assigned(br)))
        {
            let rt_snap = self.rt.snap();
            let rt_uses = self.rt.uses();
            let folded = self.count_guard(br.clone(), env, e);
            let rt_changed = self.rt.uses() != rt_uses
                || matches!(&folded, Ok(Some(b)) if b.effects.run().len() != br.effects.run().len() || b.effects.start().len() != br.effects.start().len());
            // a search for a witness stops at the first disjunct or instance that holds, so
            // one that can fail is walked in order as a fork instead; before all variables
            // are assigned, TLC also walks an action's \A first-then-reverse, which changes
            // the order of runtime effects and errors
            let fails = match &folded {
                // an error can also merge into one raised before, changing its guard
                Ok(Some(b)) => b.failed.is_some() || b.dead || b.err_at != br.err_at,
                Ok(None) => false,
                Err(m) => m.starts_with(EVAL_ERROR),
            };
            if (br.witness && fails)
                || (!self.all_assigned(br)
                    && !self.folds_forall_walk(br, env, e)
                    && (rt_changed || (fails && matches!(e, Ast::Quant(true, ..)))))
            {
                self.rt.restore(&rt_snap);
                return Ok(None);
            }
            return Ok(Some(folded?.into_iter().collect()));
        }
        Ok(None)
    }

    /// Whether folding `e` walks it as TLC walks an action-level `\A` before every variable is
    /// assigned, first-then-reverse: an `\A` of one bound over a set of interned values, whose
    /// runtime loop takes that order (`stage::dynv::Walk`)
    fn folds_forall_walk(&self, br: &Cx, env: &Env<'a>, e: &'a Ast) -> bool {
        let Ast::Quant(true, bounds, _) = e else {
            return false;
        };
        matches!(bounds.as_slice(), [b] if b.tuple || b.names.len() == 1)
            && self.pure_probe(|g| g.h_bounds(br, env, bounds)).0 == Ok(true)
    }

    /// Fails, and sets `over_cap`, where a conjunction has forked into more branches or more
    /// staged statements than the active cap allows, or where staging has passed `MAX_TEMPS`
    pub(super) fn within_cap(&self, brs: &[Cx]) -> R<()> {
        let step_fallback = self.branch_cap.get() < usize::MAX;
        if brs.len() > self.branch_cap.get() {
            self.over_cap.set(true);
            return Err(format!(
                "a conjunction forks into over {} branches",
                self.branch_cap.get()
            ));
        }
        if self.over_temps() {
            return Err(self.over_temps_err());
        }
        if brs.first().is_some_and(|b| b.init) {
            return Ok(());
        }
        let stmts: usize = brs.iter().map(|b| b.stmts.len()).sum();
        if stmts > self.branch_stmt_cap.get() {
            if step_fallback {
                self.over_cap.set(true);
                return Err(format!(
                    "a conjunction forks into over {} staged statements across {} branches",
                    self.branch_stmt_cap.get(),
                    brs.len()
                ));
            }
            return Err(format!(
                "staged code passed {} temporaries across {} branches: runtime set operations unroll per element",
                self.branch_stmt_cap.get(),
                brs.len()
            ));
        }
        Ok(())
    }

    /// Charges cloning `br` against the walk's cumulative statement-clone budget so repeated
    /// forks over heavy contexts stop before exhausting memory
    fn charge_clone(&self, br: &Cx) -> R<()> {
        if br.init {
            return Ok(());
        }
        let step_fallback = self.branch_cap.get() < usize::MAX;
        let limit = if step_fallback {
            self.branch_stmt_cap.get().saturating_mul(2)
        } else {
            crate::stage::branch_work_limit(self.max_temps)
        };
        let work = self
            .branch_work
            .get()
            .saturating_add(br.stmts.len().saturating_add(1));
        self.branch_work.set(work);
        if work > limit {
            if step_fallback {
                self.over_cap.set(true);
                return Err(format!(
                    "a conjunction cloned over {limit} staged statements"
                ));
            }
            return Err(format!(
                "staged code passed {limit} cloned temporaries across action branches: runtime set operations unroll per element (raise --max-temps above {} to allow more copies)",
                limit.max(crate::stage::DEFAULT_MAX_TEMPS)
            ));
        }
        if self.over_temps() {
            return Err(self.over_temps_err());
        }
        Ok(())
    }

    /// Snapshot of action-enumeration side state, restored when a speculative family loop
    /// attempt is discarded in favor of unrolling
    fn snap_enum(&self) -> EnumSnap {
        EnumSnap {
            actions: self.actions.borrow().clone(),
            dead_actions: self.dead_actions.borrow().clone(),
            unrolled_members: self.unrolled_members.get(),
            over_cap: self.over_cap.get(),
            rt: self.rt.snap(),
            view_flat_deps: self.view_flat_deps.borrow().clone(),
            view_flat_flow: self.view_flat_flow.borrow().clone(),
        }
    }

    fn restore_enum(&self, snap: &EnumSnap) {
        *self.actions.borrow_mut() = snap.actions.clone();
        *self.dead_actions.borrow_mut() = snap.dead_actions.clone();
        self.unrolled_members.set(snap.unrolled_members);
        self.over_cap.set(snap.over_cap);
        self.rt.restore(&snap.rt);
        *self.view_flat_deps.borrow_mut() = snap.view_flat_deps.clone();
        *self.view_flat_flow.borrow_mut() = snap.view_flat_flow.clone();
    }

    /// Each conjunct of `xs` in turn, depth-first through `cont` so lazy filter enumeration
    /// interleaves with later conjuncts as TLC's `ActionItemList` does. TLC's successor walk
    /// takes every conjunct after the first from that list, where once the successor has
    /// every variable assigned it evaluates the rest as Booleans, forking no `\/` or `\E` and
    /// composing no `\cdot` (Tool.java getNextStates0 and getNextStatesAllAssigned, with
    /// warnings on, as by default; `Gen::run_cont`)
    fn enumerate_and(
        &self,
        xs: &'a [Ast],
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // SANY nests an infix chain, so `A /\ B /\ C` is walked as its flat list of
        // conjuncts, in the same order, rather than one frame per nesting level
        let xs = junction_leaves(xs, |x| match x {
            Ast::And(ys) => Some(ys),
            _ => None,
        });
        let Some((first, rest)) = xs.split_first() else {
            return self.run_cont(br, cont);
        };
        let mut next = cont.clone();
        for x in rest.iter().rev() {
            next = Rc::new(Cont::Conj(x, env.clone(), next));
        }
        self.enumerate_cont(first, env, br, &next)
    }

    #[inline(never)]
    fn enumerate_box_action(
        &self,
        a: &'a Ast,
        v: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // TLC's split into actions stops at [A]_v, so the action holding it names both, not
        // the operators A reaches
        let mut br = br;
        br.act.fixed = true;
        let out = self.force(self.enumerate_cont(a, env, br.clone(), cont)?)?;
        self.within_cap(&out)?;
        let mut b = br;
        let mark = (b.checks.len(), b.err_at.len());
        let unch = match self.enumerate_unchanged(v, env, b.clone()) {
            Ok(bs) => bs,
            // a search for a witness reaches UNCHANGED v only where A has none
            // (Tool.java enabled, OPCODE_sa), so a v it cannot read there is an
            // error of that state, which TLC never raises while A has a witness
            Err(m)
                if b.witness
                    && (m.ends_with("read before it is assigned")
                        || crate::stage::is_unassigned_prime(&m)) =>
            {
                let m = if m.starts_with(EVAL_ERROR) {
                    m
                } else {
                    format!("{EVAL_ERROR}{m}")
                };
                self.fail_branch(&mut b, mark, m)?;
                vec![b]
            }
            Err(m) => {
                self.fail_branch(&mut b, mark, m)?;
                vec![b]
            }
        };
        Ok(Walk::after(out, self.run_cont_all(unch, cont)?))
    }

    #[inline(never)]
    fn enumerate_angle_action(
        &self,
        a: &'a Ast,
        v: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let mut out = Vec::new();
        for mut b in self.detached(has_conj(cont), || self.enumerate(a, env, br))? {
            if b.dead || b.failed.is_some() {
                out.push(b);
                continue;
            }
            let mark = (b.checks.len(), b.err_at.len());
            let moved = self
                .unchanged(&mut b, env, v)
                .and_then(|same| self.not(&mut b, same));
            match moved {
                Ok(moved) => {
                    b.used_prime = true;
                    out.extend(self.guard(b, moved)?);
                }
                Err(m) => {
                    self.fail_branch(&mut b, mark, m)?;
                    out.push(b);
                }
            }
        }
        self.run_cont_all(out, cont)
    }

    /// Whether TLC's successor walk evaluates the conjuncts it takes from its list as Booleans
    /// on branch `b`: once every variable is assigned, in Next and in the first action of any
    /// composition, a liveness atom's included. ENABLED's search, a step whose successor is
    /// given and Init are evaluated otherwise
    fn walks_assigned(&self, b: &Cx) -> bool {
        self.assigned_shortcut
            && b.walk == crate::stage::Walk::Successors
            && !b.step
            && !b.init
            && self.vars.iter().all(|v| b.assigns.contains_key(v))
    }

    // TLC (with tlc2.tool.impl.Tool.cdot) collects A's successors, each A followed by the
    // conjuncts after the composition (`cont`), then counts each as generated, then takes B
    // from each as the current state, starting again from the assignments made before the
    // composition, and followed by those conjuncts again (Tool.java getNextStatesApplSwitch).
    // A starts from a state in which each variable assigned before the composition holds its
    // current value (`s0.copyWith(s1)`), and all of A is searched before any is counted or
    // any B runs, so an error A raises stops the run with none of A's successors counted, and
    // no B hides one. An error TLC raises anywhere in the composition is its general error
    // (`composed_from`). ENABLED searches A alone and B with the conjuncts after it, and
    // builds no successor of A
    /// Returns the branches the composition ends, which `cont` already ran on where it
    /// follows A, then B's branches, which `cont` is still to run on
    fn enumerate_cdot(
        &self,
        a: &'a Ast,
        b: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<(Vec<Cx>, Vec<Cx>)> {
        if br.cdot_second || br.init {
            return Err("\\cdot inside the second action of \\cdot, or in Init".into());
        }
        // A is followed by the conjuncts after the composition, which only a walk holding
        // them in `cont` can run on it; a search for a witness walks A alone
        if !br.witness && self.cont.get() {
            return Err("\\cdot followed by more conjuncts".into());
        }
        let walk_rest = !br.witness && has_conj(cont);
        if walk_rest && has_instances(cont) {
            return Err("\\cdot followed by more conjuncts of a \\A".into());
        }
        let inner = br.cdot_inner;
        let mut br = br;
        br.composed_from.get_or_insert(br.checks.len());
        br.no_family = true;
        br.act.fixed = true;
        let before = std::mem::take(&mut br.assigns);
        let before_unreadable_next = std::mem::take(&mut br.unreadable_next);
        let before_sets = br.assigned_sets.clone();
        let mut pinned = BTreeMap::new();
        for v in before.keys() {
            pinned.insert(v.clone(), self.read_var(&mut br, v)?);
        }
        br.assigns = pinned;
        // a value staged reading the primed variables read the assignments before the
        // composition, which A does not see
        br.memo_retain(|_, m| !m.used_prime());
        let levels = br.step_levels;
        br.step_levels = levels.first();
        // TLC builds A's successors with its successor walk, under ENABLED too, and searches
        // B as the composition's caller does (Tool.java enabled, OPCODE_cdot)
        let walk = br.walk;
        br.walk = crate::stage::Walk::Successors;
        // A's successor is no step of the composition, so B compares the subscript
        let changed = std::mem::take(&mut br.changed);
        // A's failures, then the successors of A it counts, as TLC counts them only once A
        // is collected
        let mut firsts = Vec::new();
        let mut ghosts = Vec::new();
        let mut mids = Vec::new();
        for ab in self.isolated(|| self.enumerate(a, env, br))? {
            // TLC's count for a composition inside A differs from one per branch
            if ab.ghost {
                return Err("\\cdot inside the first action of \\cdot".into());
            }
            if ab.failed.is_some() || ab.dead {
                firsts.push(ab);
                continue;
            }
            let ts = if walk_rest {
                let mut ab = ab;
                ab.cdot_inner = true;
                self.force(self.run_cont(ab, cont)?)?
            } else {
                vec![ab]
            };
            for t in ts {
                if t.failed.is_some() || t.dead {
                    firsts.push(t);
                    continue;
                }
                if t.witness {
                    // the errors A raised on the way to t, which the search meets before any
                    // B, wherever no branch before the composition witnessed the action
                    if !t.err_at.is_empty() || t.checks.iter().any(|(_, k)| k.overflows()) {
                        let mut carrier = t.clone();
                        carrier.dead = true;
                        firsts.push(carrier);
                    }
                    mids.push(t);
                    continue;
                }
                // the errors and runtime effects A ran on the way to t, which TLC meets
                // collecting A, in A's branch order, before it counts any successor of A or
                // runs B
                if !t.err_at.is_empty() || !t.effects.run().is_empty() {
                    let mut carrier = t.clone();
                    carrier.dead = true;
                    firsts.push(carrier);
                }
                if !inner {
                    let mut ghost = t.clone();
                    ghost.ghost = true;
                    ghost.label.push("(first of \\cdot)".into());
                    ghosts.push(ghost);
                }
                mids.push(t);
            }
        }
        let mut done = firsts;
        done.extend(ghosts);
        let mut then = Vec::new();
        for t in mids {
            let mut b0 = t;
            let mid = std::mem::replace(&mut b0.assigns, before.clone());
            b0.unreadable_next = before_unreadable_next.clone();
            b0.assigned_sets = before_sets.clone();
            b0.over = Some(Rc::new(crate::stage::Over::vals(mid)));
            b0.over_keeps = std::mem::take(&mut b0.keeps);
            b0.cdot_second = true;
            b0.walk = walk;
            b0.changed = changed;
            b0.step_levels = levels.second();
            b0.src = None;
            b0.memo_clear();
            b0.used_prime = false;
            // the conjuncts after the composition, which `cont` runs next, are outside B and
            // may compose again, though uncounted as in A's walk
            let bs = self.detached(has_conj(cont), || self.enumerate(b, env, b0))?;
            then.extend(bs.into_iter().map(|mut c| {
                c.cdot_second = false;
                c.cdot_inner = true;
                c
            }));
        }
        Ok((done, then))
    }

    /// `f` with no conjuncts to follow, as an action searched on its own, such as the first
    /// action of a composition or an ENABLED, is walked
    pub fn isolated<T>(&self, f: impl FnOnce() -> T) -> T {
        let outer = self.cont.replace(false);
        let r = f();
        self.cont.set(outer);
        r
    }

    /// Runs `f` with `unch`, the `UNCHANGED v` of an `ENABLED <<A>>_v` subscript in scope
    /// `env`, as the subscript the search's branches compare (`enabled_changed`)
    pub fn with_enabled_sub<T>(&self, unch: &'a Ast, env: &Env<'a>, f: impl FnOnce() -> T) -> T {
        struct Reset<'s> {
            slot: &'s std::cell::RefCell<Option<SubErased>>,
            saved: Option<SubErased>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.replace(self.saved.take());
            }
        }
        // SAFETY: `_reset` restores `saved` on return or unwind, so nothing reads `erased`
        // after what it borrows may be gone; `enabled_changed` gives it back its lifetime
        // only within that extent
        let erased =
            unsafe { std::mem::transmute::<(&'a Ast, Env<'a>), SubErased>((unch, env.clone())) };
        let saved = self.enabled_sub.replace(Some(erased));
        let _reset = Reset {
            slot: &self.enabled_sub,
            saved,
        };
        f()
    }

    /// Compares the subscript of the `ENABLED <<A>>_v` being searched on branch `b`, a
    /// witness of A, and clears `b.changed`: whether the step changes v, or None when it
    /// builds no step. TLC raises an error comparing it where the guards and the checks
    /// before it hold, so that is a failure there (`b.failed`), never a false ENABLED, unless
    /// the branch raises an error wherever its guards hold, such as a CASE with no arm true,
    /// and never compares it
    pub fn enabled_changed(&self, b: &mut Cx) -> R<Option<V>> {
        b.changed = false;
        let Some((unch, env)) = self.enabled_sub.borrow().clone() else {
            return Err("ENABLED <<A>>_v compared outside its search".into());
        };
        // SAFETY: set by `with_enabled_sub`, whose extent this call is within
        let (unch, env) =
            unsafe { std::mem::transmute::<SubErased, (&'a Ast, Env<'a>)>((unch, env)) };
        let (n, ne) = (b.checks.len(), b.err_at.len());
        match self.ev(b, &env, unch) {
            Ok(same) => Ok(Some(self.not(b, same)?)),
            Err(m) => {
                let raised = b.checks[..n]
                    .iter()
                    .any(|(ok, k)| k.raises() && ok.is_false());
                b.checks.truncate(n);
                b.err_at.truncate(ne);
                b.forget_checks_from(n);
                if !raised {
                    // an error that is no TLA+ one is a gap in the staging
                    let Some(f) = crate::stage::BranchFailure::from_eval(&m) else {
                        return Err(m);
                    };
                    b.failed = Some(f);
                    b.failed_check = None;
                }
                Ok(None)
            }
        }
    }

    /// An action-level \\E: one fork per binding, staged as a loop where it can be
    fn enumerate_exists(
        &self,
        e: &'a Ast,
        bounds: &'a [Bound],
        body: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let site = e as *const Ast as usize;
        self.exists_in(site, bounds, env, br, cont, &|e2, b, cont| {
            self.enumerate_cont(body, e2, b, cont)
        })
    }

    /// Whether the bounds' sets begin with one only the arena lists and every such set comes
    /// before every other, staged on a copy of `br` inside a pure probe; a set that fails to
    /// stage there, or reaches a runtime effect operator (so staging every domain up front
    /// would evaluate it more than once), is taken as no interned prefix
    fn h_prefix(&self, br: &Cx, env: &Env<'a>, bounds: &'a [Bound]) -> bool {
        let (ok, used_rt) = self.pure_probe(|g| {
            let mut probe = br.clone();
            let mut held = Vec::with_capacity(bounds.len());
            for b in bounds {
                match g.ev(&mut probe, env, &b.set) {
                    Ok(v) => held.push(Self::h_set(&v)),
                    Err(_) => return false,
                }
            }
            !held.is_empty() && held[0] && held.windows(2).all(|w| w[0] || !w[1])
        });
        ok && !used_rt
    }

    /// `enumerate_exists` at `site` with `body` the branches that `then` makes of each
    /// binding. Over several bounds whose first ones range over sets only the arena lists,
    /// the bounds nest one by one, the last outermost: the interned ones become loop levels
    /// of the slot, the first innermost, and the others unroll into slots around them, so the
    /// first bound varies fastest as TLC enumerates them. TLC evaluates every domain, left to
    /// right, before it enumerates any, so they are all staged first, and an error in one
    /// fails the branch even past an empty domain. The bounds' names are new, so a later
    /// bound's set reads none of the earlier ones' as another
    fn exists_in(
        &self,
        site: usize,
        bounds: &'a [Bound],
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
        then: &ExistsBody<'_, 'a>,
    ) -> R<Walk<'a>> {
        if bounds.len() > 1
            && let Some((last, rest)) = bounds.split_last()
            && !br.witness
            && self.interned()
            && self.h_prefix(&br, env, bounds)
        {
            let mut b0 = br;
            let mark = (b0.checks.len(), b0.err_at.len());
            for b in bounds {
                let v = match self.ev(&mut b0, env, &b.set) {
                    Ok(v) => v,
                    Err(m) => {
                        self.fail_branch(&mut b0, mark, m)?;
                        return Ok(vec![b0].into());
                    }
                };
                // TLC checks that every bound's domain is an enumerable set left to right
                // before enumerating any, so a later empty bound cannot hide a non-set domain
                // on an earlier bound
                match &v {
                    V::H(h) => {
                        let ms = self.t(
                            &mut b0,
                            "(&[u32], bool)",
                            format!("gm::members(arena(), {h})"),
                        );
                        self.check(&mut b0, format!("{ms}.1"), Kind::Error(Raise::Core));
                    }
                    V::X(sx) if let SetX::Subset(V::H(h)) = &**sx => {
                        let p = self.h_call(&mut b0, "u32", "powerset", h);
                        let ms = self.t(
                            &mut b0,
                            "(&[u32], bool)",
                            format!("gm::members(arena(), {p})"),
                        );
                        self.check(&mut b0, format!("{ms}.1"), Kind::Error(Raise::Core));
                    }
                    V::Sparse(..) => {}
                    V::I(_)
                    | V::B(_)
                    | V::Tup(_)
                    | V::Rec(_)
                    | V::Fun(_)
                    | V::Seq(..)
                    | V::Map { .. }
                    | V::RtFun(..)
                    | V::Var(..) => {
                        self.fail_branch(
                            &mut b0,
                            mark,
                            crate::cv::eval_error(format!(
                                "cannot range over {v:?}, which is not a set"
                            )),
                        )?;
                        return Ok(vec![b0].into());
                    }
                    _ => {
                        if let Err(m) = self.domain_of(&mut b0, &v) {
                            if m.starts_with(EVAL_ERROR) {
                                self.fail_branch(&mut b0, mark, m)?;
                                return Ok(vec![b0].into());
                            }
                            return Err(m);
                        }
                    }
                }
            }
            return self.exists_in(
                site,
                std::slice::from_ref(last),
                env,
                b0,
                cont,
                &|e2, b, cont| self.exists_in(site, rest, e2, b, cont, then),
            );
        }
        // a body the loop cannot stage, or whose forks it would undercount, or that hits a
        // fatal evaluation error on one iteration, unrolls; over a set only the arena lists,
        // which cannot unroll, the loop raises the error where TLC reaches it, and a body it
        // cannot stage, or whose forks would each walk the members on their own, is refused
        // for its own reason
        let fam = match self.family(&br, env, bounds, site) {
            // a domain TLC fails to evaluate fails the branch below
            Err(m) if m.starts_with(EVAL_ERROR) => None,
            r => r?,
        };
        let (outer, witness) = (br.family.len(), br.witness);
        if let Some((b, e2, listed)) = fam {
            let snap = self.snap_enum();
            let base = (!witness && !br.init).then(|| b.clone());
            let new: Vec<usize> = b.family[outer..].iter().map(|l| l.id).collect();
            // each branch is a slot that walks the domain on its own, all its members before
            // the next branch's, where TLC tries every branch at a member before the next
            // member; running with `cont` ensures a branching later conjunct or `\A` instance
            // splits `new` here and either folds into an inner arm level or unrolls in TLC's
            // per-member order
            let one_slot = |out: &[Cx]| {
                witness
                    || new.iter().all(|&id| {
                        out.iter()
                            .filter(|b| b.family.iter().any(|l| l.id == id))
                            .count()
                            <= 1
                    })
            };
            let was_trial = self.in_family_trial.replace(true);
            let res = then(&e2, b, cont).and_then(|w| self.force(w));
            self.in_family_trial.set(was_trial);
            let res = match res {
                Err(m) if listed => return Err(m),
                r => r,
            };
            if let Ok(out) = res {
                let collapsed = out.iter().any(|b| b.collapsed);
                if !collapsed && !out.iter().any(|b| b.failed.is_some() && !listed) {
                    let kept = if one_slot(&out) {
                        Some(out)
                    } else if !listed && let Some(base) = &base {
                        self.fold_family_branches(base, outer, site, out)?
                    } else {
                        None
                    };
                    if let Some(out) = kept {
                        if !self.cont.get() && !was_trial {
                            for b in &out {
                                if !b.dead && b.failed.is_none() && !b.witness && !b.ghost {
                                    b.touch_assigned();
                                }
                            }
                        }
                        return Ok(out.into());
                    }
                }
                if listed && collapsed {
                    return Err(
                        "an action's \\E over a set of interned values forks inside as many \
                         times as a function or RECURSIVE operator applied to the member \
                         decides, which one loop over the members does not count"
                            .into(),
                    );
                }
                if listed {
                    return Err(
                        "an action's \\E over a set of interned values forks inside: each fork's \
                         loop would walk every member before the next fork's, where TLC tries \
                         every fork at a member before the next member, and the set cannot unroll"
                            .into(),
                    );
                }
            }
            self.restore_enum(&snap);
        }
        let mut b0 = br;
        let mark = (b0.checks.len(), b0.err_at.len());
        let combos = match self.search_bindings(&mut b0, env, bounds) {
            Ok(c) => c,
            Err(m) => {
                self.fail_branch(&mut b0, mark, m)?;
                return Ok(vec![b0].into());
            }
        };
        // an empty domain makes the \E false, after any error computing it was raised
        if combos.is_empty() {
            let out: Vec<Cx> = self.guard(b0, V::C(CV::Bool(false)))?.into_iter().collect();
            return self.run_cont_all(out, cont);
        }
        let mut out = Vec::new();
        let n = combos.len();
        // TLC splits Next at an \E only where it computes the domain with no state, and one
        // that reads a variable throws there and keeps the action whole, whatever it folds to
        let stateless =
            b0.act.fixed || bounds.iter().all(|bd| self.reads_no_variable(&bd.set, env));
        let mut had_live = b0.after_live;
        for (i, (e2, g, lab)) in combos.into_iter().enumerate() {
            self.charge_clone(&b0)?;
            let constant = stateless && matches!(g, V::C(CV::Bool(true)));
            let Some(mut b) = self.guard(b0.clone(), g)? else {
                continue;
            };
            b.after_live = had_live;
            if b.dead {
                out.push(b);
                self.within_cap(&out)?;
                continue;
            }
            b.label.extend(lab);
            // a domain known only at run time ends TLC's split of Next
            b.act.fixed |= !constant;
            let w = then(&e2, b, cont)?;
            if i + 1 == n {
                return Ok(Walk::after(out, w));
            }
            let bs = self.force(w)?;
            had_live |= bs.iter().any(|b| !b.dead && b.failed.is_none());
            out.extend(bs);
            self.within_cap(&out)?;
        }
        Ok(out.into())
    }

    /// Folds the `k >= 2` branches produced by a family-loop trial into a single family slot
    /// by adding an innermost odometer level `arm \in 0..k-1`, so the slot visits
    /// `(member_0, arm_0), ..., (member_0, arm_{k-1}), (member_1, arm_0), ...` in TLC's
    /// exact per-member order without unrolling the outer domain. Returns `Ok(None)` when
    /// any branch uses a feature that cannot be multiplexed across arms, letting the caller
    /// fall back to unrolling
    fn fold_family_branches(
        &self,
        base: &Cx,
        outer: usize,
        site: usize,
        out: Vec<Cx>,
    ) -> R<Option<Vec<Cx>>> {
        if base.init || base.witness || base.cursor.is_some() {
            return Ok(None);
        }
        let mut live = Vec::with_capacity(out.len());
        for b in out {
            if b.family.len() != base.family.len()
                || !b.family.iter().zip(&base.family).all(|(x, y)| x.id == y.id)
            {
                return Ok(None);
            }
            if b.dead {
                if !b.err_at.is_empty()
                    || !b.effects.run().is_empty()
                    || !b.effects.start().is_empty()
                {
                    return Ok(None);
                }
                continue;
            }
            live.push(b);
        }
        if live.len() <= 1 {
            return Ok(Some(live));
        }
        const MAX_FOLD_ARMS: usize = 64;
        if live.len() > MAX_FOLD_ARMS || base.family.len() >= FAMILY_LEVELS {
            return Ok(None);
        }
        if base.err_at.iter().any(|e| e.3 > outer) {
            return Ok(None);
        }
        let first_act = &live[0].act.name;
        let base_fn_norms = base.fn_norms.as_ref().map(Rc::as_ptr);
        for b in &live {
            if b.ghost
                || b.probe
                || b.collapsed
                || b.failed.is_some()
                || !b.effects.run().is_empty()
                || !b.effects.start().is_empty()
                || !b.mult.is_empty()
                || b.composed_from.is_some()
                || b.cdot_second
                || b.cdot_inner
                || b.truncs != base.truncs
                || b.cut.len() != base.cut.len()
                || b.stored_fn_norms.len() != base.stored_fn_norms.len()
                || b.fn_norms.as_ref().map(Rc::as_ptr) != base_fn_norms
                || &b.act.name != first_act
                || (self.has_view && b.view_assigned_deps.is_some())
                || b.stmts.len() < base.stmts.len()
                || b.checks.len() < base.checks.len()
                || b.pre.len() < base.pre.len()
                || b.post.len() < base.post.len()
                || b.err_at.len() < base.err_at.len()
                // merged branch statements run before arm guards, so arms with arena calls
                // or arena-held assignments stay unfolded without blocking unrelated packed
                // range/SUBSET loops in an interned model
                || b.arena_calls > base.arena_calls
                || b.assigns.values().any(Self::holds_h)
            {
                return Ok(None);
            }
            if b.stmts[base.stmts.len()..].iter().any(|s| !s.reusable()) {
                return Ok(None);
            }
            let b_full = (
                b.pre.len(),
                b.post.len(),
                b.family.len(),
                b.effects.run().len(),
            );
            if b.err_at[base.err_at.len()..]
                .iter()
                .any(|e| (e.1, e.2, e.3, e.4) != b_full)
            {
                return Ok(None);
            }
            if b.assigns.len() != live[0].assigns.len()
                || !b.assigns.keys().eq(live[0].assigns.keys())
            {
                return Ok(None);
            }
        }

        let mut merged = base.clone();
        merged.memo_clear();
        merged.cache.clear();
        let mut seen_temps: HashSet<crate::stage::temp::Temp> =
            merged.stmts.iter().map(|s| s.name()).collect();
        for b in &live {
            for s in &b.stmts[base.stmts.len()..] {
                if seen_temps.insert(s.name()) {
                    merged.stmts.push(s.clone());
                }
            }
            merged.vars_read.extend(b.vars_read.iter().cloned());
            merged.used_prime |= b.used_prime;
        }

        let j = merged.family.len();
        let hi = (live.len() - 1) as i64;
        let arm_v = self.ti(
            &mut merged,
            format!("if it[{j}] == 0 {{ 0i64 }} else {{ (it[{j}] - 1) as i64 }}"),
            Some((0, hi)),
        );
        let V::I(arm) = &arm_v else { unreachable!() };
        let arm = arm.clone();
        let next = format!("if {arm} < {hi}i64 {{ ({arm} + 2) as u64 }} else {{ 0u64 }}");
        merged
            .family
            .push(self.loop_level(site, arm.clone(), "true".into(), next));

        let mut arm_guard: Option<String> = None;
        for (i, b) in live.iter().enumerate().rev() {
            let extra: Vec<&str> = b.pre[base.pre.len()..]
                .iter()
                .chain(&b.post[base.post.len()..])
                .map(String::as_str)
                .collect();
            let g = if extra.is_empty() {
                "true".to_string()
            } else {
                format!("({})", extra.join(" && "))
            };
            arm_guard = Some(match arm_guard {
                None => g,
                Some(rest) => format!("if {arm} == {i}i64 {{ {g} }} else {{ {rest} }}"),
            });
        }
        if let Some(g) = arm_guard
            && g != "true"
        {
            let g_tmp = self.t(&mut merged, "bool", g);
            merged.push_guard_at(crate::stage::GuardAt::Build, g_tmp);
        }

        let full_after = (
            merged.pre.len(),
            merged.post.len(),
            merged.family.len(),
            merged.effects.run().len(),
        );
        for (i, b) in live.iter().enumerate() {
            for (idx, (c, kind)) in b.checks.iter().enumerate() {
                let is_new = idx >= base.checks.len() || b.checks[idx] != base.checks[idx];
                if !is_new || c.is_true() {
                    continue;
                }
                let guarded = self.t(&mut merged, "bool", format!("({arm} != {i}i64) || ({c})"));
                let check_ix = merged.checks.len();
                let guarded = crate::stage::Cond::from(guarded);
                merged.checks.push((guarded.clone(), *kind));
                if kind.raises() {
                    merged.err_at.push((
                        guarded,
                        full_after.0,
                        full_after.1,
                        full_after.2,
                        full_after.3,
                        *kind,
                        check_ix,
                    ));
                }
            }
        }

        let vars: Vec<String> = live[0].assigns.keys().cloned().collect();
        merged.assigns.clear();
        merged.keeps.clear();
        merged.assigned_sets.clear();
        for var in vars {
            let vals: Vec<&V> = live.iter().map(|b| &b.assigns[&var]).collect();
            let all_same = vals.windows(2).all(|w| same_staged(w[0], w[1]));
            if all_same {
                merged.assigns.insert(var.clone(), vals[0].clone());
                if live.iter().all(|b| b.keeps.contains(&var)) {
                    merged.keeps.insert(var.clone());
                }
                if let Some(a0) = live[0].assigned_sets.get(&var) {
                    let all_same_set = live.iter().all(|b| match (a0, b.assigned_sets.get(&var)) {
                        (AssignedSet::Built(x), Some(AssignedSet::Built(y))) => Rc::ptr_eq(x, y),
                        (AssignedSet::Held(x), Some(AssignedSet::Held(y))) => Rc::ptr_eq(x, y),
                        (AssignedSet::LazyFlat, Some(AssignedSet::LazyFlat))
                        | (AssignedSet::Normalized, Some(AssignedSet::Normalized))
                        | (AssignedSet::Opaque, Some(AssignedSet::Opaque)) => true,
                        _ => false,
                    });
                    let all_flat = live.iter().all(|b| {
                        matches!(
                            b.assigned_sets.get(&var),
                            Some(
                                AssignedSet::Built(_)
                                    | AssignedSet::LazyFlat
                                    | AssignedSet::Normalized
                            )
                        )
                    });
                    if all_same_set {
                        merged.assigned_sets.insert(var, a0.clone());
                    } else if all_flat {
                        merged.assigned_sets.insert(var, AssignedSet::LazyFlat);
                    } else {
                        merged.assigned_sets.insert(var, AssignedSet::Opaque);
                    }
                }
            } else {
                if vals.iter().any(|v| self.has_deferred_set(v)) {
                    return Ok(None);
                }
                let mut acc = vals[live.len() - 1].clone();
                for i in (0..live.len() - 1).rev() {
                    let eq = self.t(&mut merged, "bool", format!("{arm} == {i}i64"));
                    acc = match self.select(&mut merged, &V::B(eq), vals[i].clone(), acc) {
                        Ok(v) => v,
                        Err(_) => return Ok(None),
                    };
                }
                merged.assigns.insert(var.clone(), acc);
                if live.iter().any(|b| b.assigned_sets.contains_key(&var)) {
                    merged.assigned_sets.insert(var, AssignedSet::Opaque);
                }
            }
        }
        Ok(Some(vec![merged]))
    }

    // TLC walks an action-level \A as the conjunction of its instances, each one
    // an action, so an \E inside forks once per witness per instance
    // (Tool.java getNextStates, case OPCODE_bf)
    fn enumerate_every(
        &self,
        bounds: &'a [Bound],
        body: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let mut b0 = br;
        b0.act.fixed = true;
        let mark = (b0.checks.len(), b0.err_at.len());
        let mut combos = match self.search_bindings(&mut b0, env, bounds) {
            Ok(c) => c,
            Err(m) => {
                self.fail_branch(&mut b0, mark, m)?;
                return Ok(vec![b0].into());
            }
        };
        // an element never in the domain has no instance
        combos.retain(|(_, g, _)| !matches!(g, V::C(CV::Bool(false))));
        // the instances are conjoined, each one carrying the others after it in `cont`
        self.enumerate_forall(env, body, combos, b0, cont)
    }

    /// A CASE as TLC takes it: the first arm whose guard holds
    fn enumerate_case(
        &self,
        arms: &'a [(Ast, Ast)],
        other: &'a Option<Box<Ast>>,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        // TLC takes the first arm whose guard holds
        let mut out = Vec::new();
        let mut br = br;
        br.act.fixed = true;
        let mut rest = Some(br);
        for (c, x) in arms {
            let Some(mut b0) = rest.take() else { break };
            b0.used_prime = false;
            let cut_from = b0.cut.len();
            let (cv, seen) = self.ev_watching(&mut b0, env, c)?;
            let Some(cv) = cv else {
                out.push(b0);
                return Ok(out.into());
            };
            let Some(cv) = self.branch_bool(&mut b0, cv)? else {
                out.push(b0);
                return Ok(out.into());
            };
            if let V::C(CV::Bool(_)) = cv {
                self.raise_folded_cuts_from(&mut b0, &seen, cut_from);
            }
            let used = b0.used_prime;
            // a constant condition leaves one live side, which keeps the errors raised
            // so far, so the other side is dropped rather than kept as a dead branch
            if let Some(b) = self.guard(b0.clone(), cv.clone())?
                && !b.dead
            {
                // an arm that surely holds leaves the later arms unread, so it ends the walk
                if matches!(cv, V::C(CV::Bool(true))) {
                    return Ok(Walk::after(out, self.enumerate_cont(x, env, b, cont)?));
                }
                out.extend(self.force(self.enumerate_cont(x, env, b, cont)?)?);
                self.within_cap(&out)?;
            }
            let ncv = self.not(&mut b0, cv)?;
            b0.used_prime = used;
            rest = self.guard(b0, ncv)?.filter(|b| !b.dead);
        }
        match (rest, other) {
            (Some(b), Some(o)) => Ok(Walk::after(out, self.enumerate_cont(o, env, b, cont)?)),
            // no arm holds and there is no OTHER: TLC's error, a slot that stops the
            // run once the conditions' negations hold
            (Some(mut b), None) => {
                self.check(&mut b, "false".into(), Kind::Error(Raise::Core));
                Ok(Walk::after(out, self.run_cont(b, cont)?))
            }
            (None, _) => Ok(out.into()),
        }
    }

    /// A call of `n` as an action, which TLC may split Next into
    fn enumerate_call(
        &self,
        e: &'a Ast,
        n: &'a str,
        args: &'a [Ast],
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        match self.user_call(env, n, args)? {
            Some((body, e2)) => {
                let mut b = br;
                let mut argl = Vec::new();
                for a in args.iter() {
                    let mut probe = b.clone();
                    match self.ev(&mut probe, env, a) {
                        Ok(V::C(c)) => argl.push(c.to_string()),
                        _ => argl.push("_".into()),
                    }
                }
                // recursion on a runtime value never bottoms out as split actions, so a
                // recursive predicate stays one guard; only one with no `\/`, quantifier or
                // `=>`, whose successor walk is its Boolean evaluation, since `mult` takes a
                // recursive call on a runtime value as a Boolean and would skip the branches
                // TLC walks after one that holds, and their errors
                if argl.iter().any(|a| a == "_")
                    && self.is_recursive_name(env, n)
                    && self.is_primeless(e, env)
                    && self.is_forkless(e, env)
                {
                    let out: Vec<Cx> = self.count_guard(b, env, e)?.into_iter().collect();
                    return self.run_cont_all(out, cont);
                }
                // TLC splits Next into a call only when SANY levels each argument constant
                // and each evaluates with no state, and the slot is named `Op(a,b)` with
                // their values, which a trace prints as the bare operator, as TLC 1.7 does,
                // and reports as the step's call; a call with any other argument is one
                // action named for the operator, even one whose value folds to a constant,
                // such as `IF TRUE THEN 0 ELSE x`. An argument whose cfg replacement reads a
                // variable may or may not throw there, so the call stays whole, and the
                // depth-first search refuses where that decides which failure comes first
                let splits = b.act.fixed
                    || (!argl.iter().any(|a| a == "_")
                        && args.iter().all(|a| {
                            self.is_constant_level(a, env) && self.reads_no_variable(a, env)
                        }));
                if !splits {
                    b.act.enter(n);
                    b.act.fixed = true;
                } else if argl.is_empty() {
                    b.act.enter(n);
                } else {
                    b.act.enter(&format!("{n}({})", argl.join(",")));
                }
                // TLC never splits the body of a copy an INSTANCE with substitutions made
                b.act.fixed |= self
                    .substituted_copies
                    .contains(self.subst.get(n).map_or(n, String::as_str))
                    || self.let_substituted_copies.contains(n);
                self.note_action(&b);
                b.label.push(format!("{n}({})", argl.join(", ")));
                // a recursive operator's actions unroll only as deep as staging would;
                // RestoreDepth ensures later conjuncts run at the outer call depth
                let d = self.depth.get();
                if d >= MAX_CALL_DEPTH {
                    return self.nested(n, || Ok(Vec::new().into()));
                }
                self.depth.set(d + 1);
                let next = Rc::new(Cont::RestoreDepth(d, cont.clone()));
                let r = self.enumerate_in_cont(body, &e2, b, &next);
                self.depth.set(d);
                r
            }
            None => {
                let Some(b) = self.guard_expr(br, env, e)? else {
                    return Ok(Vec::new().into());
                };
                self.run_cont(b, cont)
            }
        }
    }

    /// The function `f` names when its body is an action, `f[x \in S] == A`, by LET or
    /// at the top level: its bound variable, domain, body and scope. TLC never builds such a
    /// function, as its body reads primes, so it walks the body as an action where it is applied.
    /// A definition `f[x \in S] == A` is lowered to `[x \in S |-> f!app(x)]`, whose operator
    /// checks the domain again (`warpspec_syntax::lower`), so its body is the arm of that check,
    /// over the operator's parameter
    #[allow(clippy::type_complexity)]
    fn action_fn(&self, env: &Env<'a>, f: &'a Ast) -> Option<(&'a str, &'a Ast, &'a Ast, Env<'a>)> {
        let Ast::Ident(n) = f else { return None };
        let (cons, e2) = match lookup(env, n) {
            Some(Bind::Lazy(a, e2, _)) => (*a, e2.clone()),
            Some(_) => return None,
            None if self.is_var(n) || self.consts.contains_key(n) => return None,
            None => {
                let r = self.subst.get(n).map_or(n.as_str(), String::as_str);
                let d = self.defs.get(r).copied()?;
                if !d.params.is_empty() || self.startup.iter().any(|s| s == r) {
                    return None;
                }
                (&d.body, None)
            }
        };
        match cons {
            Ast::FuncCons(bs, body)
                if bs.len() == 1
                    && bs[0].names.len() == 1
                    && !bs[0].tuple
                    && !self.is_primeless(body, &e2) =>
            {
                if let Ast::Apply(app, args) = &**body
                    && *app == format!("{n}!app")
                    && matches!(args.as_slice(), [Ast::Ident(a)] if *a == bs[0].names[0])
                {
                    return match self.op_named(&e2, app)? {
                        Bind::Op([param], _, Ast::Case(arms, None), op_env) if arms.len() == 1 => {
                            Some((param.as_str(), &bs[0].set, &arms[0].1, op_env))
                        }
                        _ => None,
                    };
                }
                Some((bs[0].names[0].as_str(), &bs[0].set, &**body, e2))
            }
            _ => None,
        }
    }

    /// `f[k]` for a function whose body is an action: the body as an action with its bound
    /// variable k, after TLC's check that k is in the domain (Tool.java getNextStates, case
    /// OPCODE_fa, and getFcnContext)
    fn enumerate_fn_app(
        &self,
        f: &'a Ast,
        arg: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let (x, dom, body, e2) = self.action_fn(env, f).expect("an action function");
        let mut b = br;
        let mark = (b.checks.len(), b.err_at.len());
        // TLC evaluates the function, and so its domain, before the argument
        let Some(d) = self.ev_branch(&mut b, &e2, dom)? else {
            return Ok(vec![b].into());
        };
        let Some(k) = self.ev_branch(&mut b, env, arg)? else {
            return Ok(vec![b].into());
        };
        match (&k, &d) {
            (V::C(kc), V::C(dc)) => {
                if !kc.member(dc, &self.order)? {
                    self.fail_branch(
                        &mut b,
                        mark,
                        format!(
                            "{EVAL_ERROR}Attempted to apply function {f:?} to argument {kc}, which is not in the domain of the function."
                        ),
                    )?;
                    return Ok(vec![b].into());
                }
            }
            _ => return Err("an action function applied to a value known only at run time".into()),
        }
        let e3 = bind(&e2, x, Bind::Val(k));
        // the body is one call deeper, and the conjuncts after it run at the outer depth
        let d = self.depth.get();
        if d >= MAX_CALL_DEPTH {
            return self.nested(x, || Ok(Vec::new().into()));
        }
        self.depth.set(d + 1);
        let next = Rc::new(Cont::RestoreDepth(d, cont.clone()));
        let r = self.enumerate_cont(body, &e3, b, &next);
        self.depth.set(d);
        r
    }

    /// A name as an action: a LET or parameter's action, a definition's body, else a guard
    fn enumerate_ident(
        &self,
        e: &'a Ast,
        n: &'a str,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if let Some(Bind::Lazy(a, e2, _)) = lookup(env, n) {
            let e2 = e2.clone();
            let mut br = br;
            if self.let_substituted_copies.contains(n) {
                let display = warpspec_syntax::lower::strip_hygiene_suffix(n);
                br.label.push(display.to_string());
                br.act.enter(display);
                br.act.fixed = true;
                self.note_action(&br);
            }
            if !bound_before_enabled(env, n, &br) {
                return self.enumerate_cont(a, &e2, br, cont);
            }
            // TLC substitutes into a LET or argument written outside the ENABLED before the
            // ENABLED sees it, primes included, so `LET d == A IN ENABLED d` and `B(A)` with
            // `B(d) == ENABLED d` in an instance prime the substitutes, while `ENABLED A`
            // stated there, or a LET written inside it, primes the instance's own variables
            let was = br.fresh.take();
            let next = Rc::new(Cont::RestoreFresh(was, cont.clone()));
            return self.enumerate_cont(a, &e2, br, &next);
        }
        if lookup(env, n).is_none() && !self.is_var(n) && !self.consts.contains_key(n) {
            let n2 = self.subst.get(n).map(|s| s.as_str()).unwrap_or(n);
            if let Some(d) = self.defs.get(n2)
                && d.params.is_empty()
                && !self.startup.iter().any(|s| s == n2)
            {
                let mut b = br;
                b.label.push(n.to_string());
                b.act.enter(n);
                // TLC never splits the body of a copy an INSTANCE with substitutions made
                b.act.fixed |= self.substituted_copies.contains(n2);
                self.note_action(&b);
                let depth = self.depth.get();
                if depth >= MAX_CALL_DEPTH {
                    return self.nested(n, || Ok(Vec::new().into()));
                }
                self.depth.set(depth + 1);
                let next = Rc::new(Cont::RestoreDepth(depth, cont.clone()));
                let r = self.enumerate_cont(&d.body, &None, b, &next);
                self.depth.set(depth);
                return r;
            }
        }
        let Some(b) = self.guard_expr(br, env, e)? else {
            return Ok(Vec::new().into());
        };
        self.run_cont(b, cont)
    }

    /// Records that branch `b` stores a value holding the cached function bindings
    /// `origins` in state variable `v`, which TLC normalizes when it fingerprints the state,
    /// or under a VIEW only as far as the view fingerprints `v`
    fn record_stored(&self, b: &mut Cx, v: &str, origins: &[(CacheId, bool)]) -> R<()> {
        match self.view_norm(v) {
            ViewNorm::Never => Ok(()),
            ViewNorm::Maybe => {
                let maybe: Vec<(CacheId, bool)> =
                    origins.iter().map(|(id, _)| (id.clone(), true)).collect();
                self.record_store_norm(b, &maybe)
            }
            ViewNorm::Always => self.record_store_norm(b, origins),
        }
    }

    /// `lhs \\in rhs`: one fork per member when it assigns a primed variable, else a guard
    fn enumerate_member(
        &self,
        e: &'a Ast,
        lhs: &'a Ast,
        rhs: &'a Ast,
        env: &Env<'a>,
        br: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if let Some(v) = self.target(&br, env, lhs)
            && !br.assigns.contains_key(&v)
        {
            return self.assign_member(e, br, &v, env, rhs, cont);
        }
        let Some(b) = self.guard_expr(br, env, e)? else {
            return Ok(Vec::new().into());
        };
        self.run_cont(b, cont)
    }

    /// For the one branch `b0` standing for an initial state per member of `members`, the
    /// members of `rhs` that `v \\in rhs` stores: what TLC's sort of the set normalizes, then
    /// what every member's state stores, which only a binding each member holds is
    /// normalized by in every state, and any other only in some
    fn record_members_stored(
        &self,
        b0: &mut Cx,
        v: &str,
        env: &Env<'a>,
        rhs: &'a Ast,
        s_orig: &OriginTree,
        members: &[CV],
    ) -> R<()> {
        if s_orig.is_empty() {
            return Ok(());
        }
        let ms: Vec<Option<CV>> = members.iter().cloned().map(Some).collect();
        let held = self.member_fn_origins(b0, env, rhs, s_orig, &ms);
        self.record_fn_norm(b0, &held.sorted)?;
        self.record_fn_norm(b0, &held.maybe)?;
        let per_flat: Vec<Vec<(CacheId, bool)>> =
            held.per.iter().map(OriginTree::flatten).collect();
        let mut all: Vec<(CacheId, bool)> = Vec::new();
        for per in &per_flat {
            for (id, cond) in per {
                let everywhere = !cond
                    && per_flat
                        .iter()
                        .all(|p| p.iter().any(|(pid, pc)| pid == id && !pc));
                if !all.iter().any(|(a, _)| a == id) {
                    all.push((id.clone(), !everywhere));
                }
            }
        }
        self.record_stored(b0, v, &all)
    }

    /// The one branch Init's last conjunct `v \\in S` over a constant set S with `members`
    /// leaves: every member's branch would be `b0` with `v` assigned, so it stays one branch
    /// listing them rather than a copy per member, which millions of initial states could not
    /// hold (`Cx::init_states`). How TLC holds the sets among the members, which no member's
    /// value carries, is kept beside them for `Gen::branch_set_reps`
    fn init_members(
        &self,
        mut b0: Cx,
        v: String,
        env: &Env<'a>,
        rhs: &'a Ast,
        members: Vec<CV>,
    ) -> Cx {
        b0.label.push(format!("{v}'=<{} members>", members.len()));
        let rep = self.members_set_rep(&v, env, rhs, &members);
        let nested = self.members_nested_reps(&v, &members);
        b0.init_members = Some(crate::stage::InitMembers {
            var: v,
            members: Rc::new(members),
            rep,
            nested,
        });
        b0
    }

    /// UNCHANGED `x`: assigns each variable not yet assigned and guards the others
    fn enumerate_unchanged(&self, x: &'a Ast, env: &Env<'a>, br: Cx) -> R<Vec<Cx>> {
        let mut b = br;
        // TLC's Init has no next state, so it stops where it reaches the `UNCHANGED`
        if b.init {
            self.check(&mut b, "false".into(), Kind::Error(Raise::Core));
        }
        let mut guards = Vec::new();
        let (mut vars, mut exprs) = (Vec::new(), Vec::new());
        self.unchanged_parts(env, x, &b.fresh, &mut vars, &mut exprs);
        for v in vars {
            let old = self.read_old(&mut b, &v)?;
            match b.assigns.get(&v).cloned() {
                None => {
                    let flat_view = !b.init
                        && !b.cdot_second
                        && self.has_view
                        && self.view_flat_vars.borrow().contains(&v);
                    let unchanged_set =
                        if !b.init && !b.cdot_second && (!self.has_view || flat_view) {
                            AssignedSet::Normalized
                        } else {
                            AssignedSet::Opaque
                        };
                    b.assigned_sets.insert(v.clone(), unchanged_set);
                    if flat_view {
                        Rc::make_mut(b.view_assigned_deps.get_or_insert_with(Default::default))
                            .insert(v.clone(), BTreeSet::from([v.clone()]));
                        if !b.witness {
                            self.view_flat_flow
                                .borrow_mut()
                                .entry(v.clone())
                                .or_default()
                                .insert(v.clone());
                        }
                    } else if let Some(m) = b.view_assigned_deps.as_mut() {
                        Rc::make_mut(m).remove(&v);
                    }
                    if !b.init && (b.over.is_none() || b.over_keeps.contains(&v)) {
                        b.keeps.insert(v.clone());
                    }
                    b.assigns.insert(v, old);
                }
                Some(new) => {
                    b.invalidate_held(&v);
                    let mark = (b.checks.len(), b.err_at.len());
                    match self.eq(&mut b, &new, &old) {
                        Ok(g) => guards.push(g),
                        Err(m) if b.witness => {
                            self.fail_branch(&mut b, mark, m)?;
                            return Ok(vec![b]);
                        }
                        Err(m) => return Err(m),
                    }
                }
            }
        }
        let mut out = Some(b);
        for g in guards {
            let Some(mut b) = out.take() else { break };
            b.used_prime = true;
            out = self.guard(b, g)?;
        }
        let Some(mut b) = out else {
            return Ok(Vec::new());
        };
        // a state function that is no variable is compared once the variables are set
        for (e2, env2) in exprs {
            let mark = (b.checks.len(), b.err_at.len());
            let g = match self.same_after(&mut b, &env2, e2) {
                Ok(g) => g,
                // in ENABLED, keep a failing subscript on its branch so a witness in A masks it
                // (Tool.java enabled, OPCODE_sa); Next's successor walk stays separate
                Err(m) if b.witness => {
                    self.fail_branch(&mut b, mark, m)?;
                    return Ok(vec![b]);
                }
                Err(m) => return Err(m),
            };
            b.used_prime = true;
            let Some(b1) = self.guard(b, g)? else {
                return Ok(Vec::new());
            };
            b = b1;
        }
        Ok(vec![b])
    }

    /// IF `c` THEN `a` ELSE `b` as an action, where a missing `b` holds without assigning
    fn enumerate_if(
        &self,
        br: Cx,
        env: &Env<'a>,
        c: &'a Ast,
        a: &'a Ast,
        b: Option<&'a Ast>,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let mut b0 = br;
        b0.act.fixed = true;
        b0.used_prime = false;
        let cut_from = b0.cut.len();
        let (cv, seen) = self.ev_watching(&mut b0, env, c)?;
        let Some(cv) = cv else {
            return Ok(vec![b0].into());
        };
        let Some(cv) = self.branch_bool(&mut b0, cv)? else {
            return Ok(vec![b0].into());
        };
        if let V::C(CV::Bool(_)) = cv {
            self.raise_folded_cuts_from(&mut b0, &seen, cut_from);
        }
        let other = |b1: Cx| match b {
            Some(b) => self.enumerate_cont(b, env, b1, cont),
            None => self.run_cont(b1, cont),
        };
        match cv {
            V::C(CV::Bool(true)) => self.enumerate_cont(a, env, b0, cont),
            V::C(CV::Bool(false)) => other(b0),
            _ => {
                let mut out = Vec::new();
                self.charge_clone(&b0)?;
                if let Some(x) = self.guard(b0.clone(), cv.clone())? {
                    out.extend(self.force(self.enumerate_cont(a, env, x, cont)?)?);
                    self.within_cap(&out)?;
                }
                let used = b0.used_prime;
                let mut b1 = b0;
                let ncv = self.not(&mut b1, cv)?;
                b1.used_prime = used;
                match self.guard(b1, ncv)? {
                    Some(y) => Ok(Walk::after(out, other(y)?)),
                    None => Ok(out.into()),
                }
            }
        }
    }

    /// `v' \\in S` for an interned set `S`: a family level walks its members in TLC's
    /// order. Apart from `enumerate` so its frame stays small for deep recursion
    fn assign_h_member(&self, e: &'a Ast, mut b0: Cx, v: &str, h: &str) -> R<Vec<Cx>> {
        let site = e as *const Ast as usize;
        if b0.no_family || self.unroll_sites.borrow().contains(&site) {
            return Err(format!(
                "{v}' \\in S over a set of interned values cannot be kept as a loop here without reordering successors"
            ));
        }
        if b0.family.len() >= FAMILY_LEVELS {
            return Err(format!(
                "{v}' \\in S over a set of interned values needs a loop level, \
                 past the {FAMILY_LEVELS} levels of an action"
            ));
        }
        let (cur, level) = self.h_level(&mut b0, h, site);
        b0.family.push(level);
        b0.act.fixed = true;
        b0.label.push(format!("{v}'=*"));
        b0.assigns.insert(v.to_string(), cur);
        Ok(vec![b0])
    }

    /// `enumerate` for a quantifier over a set of interned values that becomes a guard: in a
    /// search for a witness, or once every variable is assigned (a liveness step atom). None
    /// when the quantifier is enumerated as usual. Apart from `enumerate` so the latter's
    /// frame stays small for deep recursion
    fn enumerate_h_quant(
        &self,
        e: &'a Ast,
        env: &Env<'a>,
        br: &Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Option<Vec<Cx>>> {
        let Ast::Quant(all, bounds, body) = e else {
            return Ok(None);
        };
        let assigned = self.all_assigned(br);
        if *all {
            // a primeless \A searched for a witness, or one whose successor is known, is a
            // guard the loop evaluates, as for \E below
            if !((br.witness && self.is_primeless(e, env)) || assigned)
                || !self.h_bounds(br, env, bounds)?
            {
                return Ok(None);
            }
            return Ok(Some(
                self.guard_expr(br.clone(), env, e)?.into_iter().collect(),
            ));
        }
        if !(br.witness || assigned) || !self.h_bounds(br, env, bounds)? {
            return Ok(None);
        }
        // a search for a witness over a set of interned values: a primeless body, or one
        // whose successor is already known (a liveness step atom), is a guard whose bound no
        // later conjunct sees, so the loop that evaluates it stops where TLC's walk of the
        // witnesses would; the last step of the action is searched member by member
        if self.is_primeless(e, env) || assigned {
            return Ok(Some(
                self.guard_expr(br.clone(), env, e)?.into_iter().collect(),
            ));
        }
        if self.cont.get() || has_conj(cont) {
            return Err(
                "ENABLED of an action whose \\E over a set of interned values assigns before more conjuncts"
                    .into(),
            );
        }
        let Some((b, g)) = self.h_witness(br, env, bounds, body)? else {
            unreachable!("h_bounds found an interned set")
        };
        Ok(Some(self.guard(b, g)?.into_iter().collect()))
    }

    /// An action-level \\A over the instances `combos`. TLC walks the first instance, then
    /// pushes the rest onto its list of conjuncts to come, which takes them last first
    /// (Tool.java getInitStates, getNextStates and enabled, OPCODE_bf). That order decides
    /// which instance's error TLC reaches and, where instances fork, the order of the
    /// successors, so the state a VIEW keeps and the first trace TLC reports. Where the
    /// domain is known only at run time, so is its first member: the walk forks on it, or, in
    /// a search for a witness whose instances are plain tests, tests them in that order
    /// without forking. Value order is kept only where no instance raises an error and, for
    /// successors, at most one instance may fork, as a fork per first member multiplies the
    /// slots
    fn enumerate_forall(
        &self,
        env: &Env<'a>,
        body: &'a Ast,
        mut combos: Vec<(Env<'a>, V, Vec<String>)>,
        b0: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        let runtime = combos.iter().any(|(_, g, _)| !matches!(g, V::C(_)));
        if combos.len() < 2 {
            return self.enumerate_all(body, combos, b0, cont);
        }
        if !runtime {
            combos[1..].reverse();
            return self.enumerate_all(body, combos, b0, cont);
        }
        if b0.witness && self.is_primeless(body, env) && !self.action_forks(body, env) {
            let tested: Vec<Cx> = self.forall_tests(body, &combos, b0)?.into_iter().collect();
            return self.run_cont_all(tested, cont);
        }
        if !self.forall_order_matters(body, &combos, &b0) {
            return self.enumerate_all(body, combos, b0, cont);
        }
        let mut out = Vec::new();
        let mut b0 = b0;
        let mut none_before = V::C(CV::Bool(true));
        for f in 0..combos.len() {
            let g = combos[f].1.clone();
            let first = self.and(&mut b0, none_before.clone(), g.clone())?;
            let ng = self.not(&mut b0, g)?;
            none_before = self.and(&mut b0, none_before, ng)?;
            self.charge_clone(&b0)?;
            let Some(b) = self.guard(b0.clone(), first)? else {
                continue;
            };
            if b.dead {
                out.push(b);
                continue;
            }
            let mut order = vec![(
                combos[f].0.clone(),
                V::C(CV::Bool(true)),
                combos[f].2.clone(),
            )];
            order.extend(combos[f + 1..].iter().rev().cloned());
            out.extend(self.force(self.enumerate_all(body, order, b, cont)?)?);
            self.within_cap(&out)?;
        }
        // an empty domain makes the \\A true
        let empty: Vec<Cx> = self.guard(b0, none_before)?.into_iter().collect();
        Ok(Walk::after(out, self.run_cont_all(empty, cont)?))
    }

    /// Whether the order TLC walks the instances `combos` of an \\A in can change what it
    /// finds, as far as each instance's own branches on `b0` tell: one raises an error, stages
    /// a runtime effect or register read, or, outside a search for a witness, two may each
    /// take more than one successor, so their nesting orders the successors. An instance that
    /// cannot be walked alone counts as order-sensitive
    fn forall_order_matters(
        &self,
        body: &'a Ast,
        combos: &[(Env<'a>, V, Vec<String>)],
        b0: &Cx,
    ) -> bool {
        // the probes only look at the branches, so whatever they note is dropped
        let snap = self.snap_enum();
        let (matters, used_rt) = self.pure_probe(|g| {
            let mut forking = 0;
            for (e2, _, _) in combos {
                let Ok(brs) = g.enumerate(body, e2, b0.clone()) else {
                    return true;
                };
                if brs.iter().any(|b| {
                    b.failed.is_some()
                        || b.err_at != b0.err_at
                        || b.effects.run().len() != b0.effects.run().len()
                        || b.effects.start().len() != b0.effects.start().len()
                }) {
                    return true;
                }
                let live = brs.iter().filter(|b| !b.dead).count();
                let looped = brs.iter().any(|b| b.family.len() > b0.family.len());
                if !b0.witness && (live > 1 || looped) {
                    forking += 1;
                    if forking > 1 {
                        return true;
                    }
                }
            }
            false
        });
        self.restore_enum(&snap);
        matters || used_rt
    }

    /// A search's \\A over the instances `combos`, of a domain known only at run time, whose
    /// body neither primes nor forks: the instances are tests TLC evaluates in turn, the
    /// first member's, then the others last first, and each one's errors are raised where
    /// the instances before it held. Each instance is staged twice, as the first or not, so
    /// the size stays linear where a fork per member present or absent would double it
    fn forall_tests(
        &self,
        body: &'a Ast,
        combos: &[(Env<'a>, V, Vec<String>)],
        b0: Cx,
    ) -> R<Option<Cx>> {
        let mut b = b0;
        b.used_prime = false;
        let mark = (b.checks.len(), b.err_at.len());
        let tru = || V::C(CV::Bool(true));
        let mut none_before = tru();
        let mut firsts = Vec::new();
        let mut first_held = tru();
        let mut rest_held = tru();
        let r = (|| -> R<()> {
            for (e2, g, _) in combos {
                let first = self.and(&mut b, none_before.clone(), g.clone())?;
                let ng = self.not(&mut b, g.clone())?;
                none_before = self.and(&mut b, none_before.clone(), ng)?;
                firsts.push(first.clone());
                if matches!(first, V::C(CV::Bool(false))) {
                    continue;
                }
                // an instance whose error is raised has no value that matters
                if let Some(v) = self.member_ev(&mut b, e2, &first, body)? {
                    let nf = self.not(&mut b, first)?;
                    let ok = self.or(&mut b, nf, v)?;
                    first_held = self.and(&mut b, first_held.clone(), ok)?;
                }
            }
            for ((e2, g, _), first) in combos.iter().zip(&firsts).rev() {
                let nf = self.not(&mut b, first.clone())?;
                let rest = self.and(&mut b, g.clone(), nf)?;
                let held = self.and(&mut b, first_held.clone(), rest_held.clone())?;
                let reach = self.and(&mut b, rest.clone(), held)?;
                if matches!(reach, V::C(CV::Bool(false))) {
                    continue;
                }
                if let Some(v) = self.member_ev(&mut b, e2, &reach, body)? {
                    let nr = self.not(&mut b, rest)?;
                    let ok = self.or(&mut b, nr, v)?;
                    rest_held = self.and(&mut b, rest_held.clone(), ok)?;
                }
            }
            Ok(())
        })();
        if let Err(m) = r {
            self.fail_branch(&mut b, mark, m)?;
            return Ok(Some(b));
        }
        let all = self.and(&mut b, first_held, rest_held)?;
        self.guard(b, all)
    }

    /// Whether walking `e` as an action may fork, at a disjunction or a quantifier, so
    /// which part of it TLC reaches depends on what follows it
    fn action_forks(&self, e: &'a Ast, env: &Env<'a>) -> bool {
        fn walk<
            'a,
            B: crate::const_eval::BuiltinsAccess,
            C: std::borrow::Borrow<crate::stage::GenCore<'a>>,
        >(
            g: &Gen<'a, B, C>,
            a: &'a Ast,
            env: &Env<'a>,
            seen: &mut Vec<usize>,
        ) -> bool {
            match a {
                Ast::Or(_) | Ast::Quant(..) => true,
                Ast::And(xs) => xs.iter().any(|x| walk(g, x, env, seen)),
                Ast::If(_, x, y) => walk(g, x, env, seen) || walk(g, y, env, seen),
                Ast::Case(arms, other) => {
                    arms.iter().any(|(_, x)| walk(g, x, env, seen))
                        || other.as_ref().is_some_and(|o| walk(g, o, env, seen))
                }
                Ast::Bin("=>", _, q) => walk(g, q, env, seen),
                Ast::Let(defs, body) => {
                    let env2 = g.bind_let(env, defs);
                    walk(g, body, &env2, seen)
                }
                Ast::Ident(n) | Ast::Apply(n, _) => {
                    // an argument may be walked as an action inside the operator
                    if let Ast::Apply(_, args) = a
                        && args.iter().any(|x| walk(g, x, env, seen))
                    {
                        return true;
                    }
                    let (body, e2): (&'a Ast, Env<'a>) = match lookup(env, n) {
                        Some(Bind::Lazy(b, e2, _)) | Some(Bind::Op(_, _, b, e2)) => {
                            (*b, e2.clone())
                        }
                        Some(Bind::Val(_) | Bind::At(_)) => return false,
                        None => {
                            let n2 = g.subst.get(n.as_str()).map_or(n.as_str(), String::as_str);
                            match g.defs.get(n2) {
                                Some(d) => (&d.body, None),
                                // a variable, a constant or a built-in operator
                                None => return false,
                            }
                        }
                    };
                    let k = body as *const Ast as usize;
                    if seen.contains(&k) {
                        return false;
                    }
                    seen.push(k);
                    walk(g, body, &e2, seen)
                }
                _ => false,
            }
        }
        walk(self, e, env, &mut Vec::new())
    }

    /// The instances of an action-level \\A, conjoined: each instance runs with the instances
    /// after it and then `cont` as its continuation, as TLC's `ActionItemList` holds them, so
    /// a lazy filter in one instance pulls its next member only after the later instances
    /// (and their effects) ran for the member before. The instances are one continuation
    /// with a cursor, which `Gen::force` steps through, rather than a chain of them
    fn enumerate_all(
        &self,
        body: &'a Ast,
        combos: Vec<(Env<'a>, V, Vec<String>)>,
        b0: Cx,
        cont: &Rc<Cont<'a>>,
    ) -> R<Walk<'a>> {
        if combos.is_empty() {
            return self.run_cont(b0, cont);
        }
        let items: Rc<[(Env<'a>, V)]> = combos.into_iter().map(|(e2, g, _)| (e2, g)).collect();
        self.run_cont(b0, &Rc::new(Cont::Instances(body, items, 0, cont.clone())))
    }

    /// The definition without parameters a name in SPECIFICATION means, after the cfg's
    /// `x <- y` substitutions, as TLC reads it; none for a cfg constant
    fn spec_def(&self, n: &str) -> Option<&'a Def> {
        if self.consts.contains_key(n) {
            return None;
        }
        let n = self.subst.get(n).map_or(n, String::as_str);
        self.defs.get(n).copied().filter(|d| d.params.is_empty())
    }
}

impl<'a> Gen<'a> {
    /// What TLC's top-level `defns` table holds for a name in the cfg file: a standard Java
    /// method (even when the cfg gives it an expression-level value, or via `x <- StdOp`), a
    /// spec/substituted definition, a skipped non-Java module definition, or nothing
    pub fn cfg_binding<'s>(&'s self, n: &str) -> CfgBinding<'s, 'a> {
        // another module's LOCAL definition is no definition the cfg sees
        if self.cfg_hidden.contains(n) {
            return CfgBinding::Undefined;
        }
        if let Some(op) = self.java_methods.get(n) {
            return CfgBinding::JavaMethod(op.as_str());
        }
        if let Some(r) = self.subst.get(n) {
            if let Some(d) = self.defs.get(r.as_str()).copied() {
                return CfgBinding::Def(d);
            }
            if let Some(m) = self.skipped_defs.get(r.as_str()) {
                return CfgBinding::Skipped(m.as_str());
            }
        }
        if let Some(d) = self.defs.get(n).copied() {
            return CfgBinding::Def(d);
        }
        if let Some(m) = self.skipped_defs.get(n) {
            return CfgBinding::Skipped(m.as_str());
        }
        CfgBinding::Undefined
    }

    /// The definition an INVARIANT, PROPERTY or constraint of the cfg names: the one a `<-`
    /// puts in place of that name, constant or definition, which TLC checks under the name,
    /// else the definition of that name; none for a standard Java method or skipped module def
    pub fn cfg_def(&self, n: &str) -> Option<&'a Def> {
        match self.cfg_binding(n) {
            CfgBinding::Def(d) => Some(d),
            CfgBinding::JavaMethod(_) | CfgBinding::Skipped(_) | CfgBinding::Undefined => None,
        }
    }

    /// The parts of the cfg's SPECIFICATION as TLC's `processConfigSpec` splits it: its state
    /// predicates (conjoined into Init), its `[][Next]_v`, and its temporal conjuncts in order,
    /// each with the scope it evaluates in. Fails only where TLC fails while it splits the
    /// formula; a part TLC leaves for later, a missing Init or Next or a temporal conjunct the
    /// generator cannot check, is left for the caller to refuse in TLC's order. The walk goes through names, LET, and calls of operators,
    /// such as `id(Init /\ [][Next]_v)` or a parameterized instance's `P(7)!Spec`, binding
    /// their parameters to the arguments, as TLC inlines them
    pub fn spec_parts(&self, spec: &str) -> Result<SpecParts<'a>, SpecRefusal> {
        let d = self
            .cfg_def(spec)
            .filter(|d| !self.consts.contains_key(spec) && d.params.is_empty())
            .ok_or_else(|| {
                SpecRefusal::Unsupported(format!("no definition {spec} without parameters"))
            })?;
        let mut parts = SpecParts::default();
        self.spec_walk(&d.body, &None, &mut parts, 0)?;
        Ok(parts)
    }

    fn spec_walk(
        &self,
        a: &'a Ast,
        env: &Env<'a>,
        parts: &mut SpecParts<'a>,
        depth: usize,
    ) -> Result<(), SpecRefusal> {
        use SpecRefusal::{Config, Unsupported};
        if depth > SPEC_DEPTH {
            return Err(Unsupported(format!(
                "SPECIFICATION nests calls past {SPEC_DEPTH}"
            )));
        }
        // fairness matters only for liveness, which liveness.rs lowers when a property needs it
        if self.spec_fairness(a, env, depth) {
            parts.temporal.push(SpecTemporal::Fair((a, env.clone())));
            return Ok(());
        }
        let walk = |a: &'a Ast, env: &Env<'a>, parts: &mut SpecParts<'a>| {
            self.spec_walk(a, env, parts, depth + 1)
        };
        // TLC conjoins a state predicate into Init and refuses an action outside [][Next]_v
        // (SpecProcessor's TLC_CANT_HANDLE_CONJUNCT), rather than check it as Init
        let cant_handle = || {
            Config(
                "TLC cannot handle this conjunct of the spec:\nan action outside [][Next]_vars"
                    .into(),
            )
        };
        let init = |a: &'a Ast, env: &Env<'a>, parts: &mut SpecParts<'a>| {
            if crate::liveness::Live::level(self, a, env) == crate::liveness::Level::Action {
                return Err(cant_handle());
            }
            parts.init.push((a, env.clone()));
            Ok(())
        };
        match a {
            Ast::And(xs) => xs.iter().try_for_each(|x| walk(x, env, parts)),
            Ast::Let(defs, body) => {
                parts.let_defs.extend(
                    defs.iter()
                        .filter(|d| d.params.is_empty())
                        .map(|d| &d.body as *const Ast),
                );
                walk(body, &self.bind_let(env, defs), parts)
            }
            Ast::Temporal("[]", xs) => match &xs[0] {
                Ast::BoxAction(n, _) => {
                    if parts.next.is_some() {
                        // TLC's TLC_CANT_HANDLE_TOO_MANY_NEXT_STATE_RELS
                        return Err(Config(
                            "TLC cannot handle the temporal formula with two [][Next]_vars parts"
                                .into(),
                        ));
                    }
                    parts.next = Some((n, env.clone()));
                    Ok(())
                }
                // TLC rejects `[]P` in SPECIFICATION when `P` is a SANY `OpApplNode` at constant
                // or state level (`SpecProcessor.processConfigSpec`,
                // `EC.TLC_LIVE_CANNOT_HANDLE_FORMULA`, exit 255). Non-`OpApplNode` operands
                // (`LET`, labels, literals) and temporal operands go to `temporalVec`.
                x if !matches!(
                    x,
                    Ast::Num(_) | Ast::Str(_) | Ast::At | Ast::Label(_) | Ast::Let(..)
                ) && crate::level::Levels(self).sany(x, env)
                    <= warpspec_sema::level::Level::State =>
                {
                    let loc = self
                        .expr_loc(x)
                        .unwrap_or_else(|| "[]P in SPECIFICATION".into());
                    Err(SpecRefusal::Temporal(loc))
                }
                // TLC takes `[]F` for a temporal F as a temporal conjunct and refuses one
                // over a state predicate as it splits the formula
                x if self.spec_temporal(x, env, depth + 1) => {
                    parts.temporal.push(SpecTemporal::Unsupported(
                        a,
                        "a [] of a temporal formula in SPECIFICATION".into(),
                    ));
                    Ok(())
                }
                _ => {
                    parts.temporal.push(SpecTemporal::Unsupported(
                        a,
                        "[] of something other than [Next]_vars".into(),
                    ));
                    Ok(())
                }
            },
            // ENABLED makes a state predicate, which TLC conjoins into Init
            Ast::Temporal("ENABLED", _) => init(a, env, parts),
            // an action outside [][Next]_v, as `x' = 0` is
            Ast::Temporal("<<>>_", _) | Ast::BoxAction(..) => Err(cant_handle()),
            Ast::Temporal(op, _) => {
                parts.temporal.push(SpecTemporal::Unsupported(
                    a,
                    format!("unsupported temporal operator {op} in SPECIFICATION"),
                ));
                Ok(())
            }
            // a constant conjunct TLC computed at startup: TRUE drops out, FALSE makes the
            // spec trivially false, and any other value cannot be a spec
            Ast::Bool(true) => Ok(()),
            Ast::Bool(false) => Err(Config(
                "The spec is trivially false because FALSE is false.".into(),
            )),
            Ast::Ident(n) => match lookup(env, n) {
                // TLC takes a LET definition of state level as one initial predicate, as it
                // does a module's (`LET F == FALSE /\ x = 0 IN F` leaves no initial state),
                // and reads one of constant level through to its value
                Some(Bind::Lazy(b, e2, _))
                    if parts.let_defs.contains(&(*b as *const Ast))
                        && crate::liveness::Live::level(self, b, e2)
                            == crate::liveness::Level::State
                        && crate::liveness::Live::reads_state(self, b, e2, &mut Vec::new()) =>
                {
                    init(a, env, parts)
                }
                // TLC's lookup of a LET definition whose body is a numeral or a string
                // returns the value startup gave the literal, which cannot be a spec
                Some(Bind::Lazy(b, _, _))
                    if parts.let_defs.contains(&(*b as *const Ast))
                        && let Some(v) = startup_literal(b) =>
                {
                    Err(Config(format!(
                        "The operator {n}, which equals {v}, cannot be used as a spec"
                    )))
                }
                // a parameter or another LET definition stands for its argument in the
                // caller's scope
                Some(Bind::Lazy(b, e2, _)) => {
                    let (b, e2) = (*b, e2.clone());
                    walk(b, &e2, parts)
                }
                Some(Bind::Val(V::C(CV::Bool(true)))) => Ok(()),
                Some(Bind::Val(V::C(CV::Bool(false)))) => Err(Config(format!(
                    "The spec is trivially false because {n} is false."
                ))),
                Some(_) => init(a, env, parts),
                None if self.is_var(n) => Err(Config(format!(
                    "The operator {n}, which is a variable, cannot be used as a spec"
                ))),
                None => match self.spec_def(n) {
                    Some(d) if self.spec_temporal(&d.body, &None, depth) => {
                        walk(&d.body, &None, parts)
                    }
                    // anything else is a state predicate, which TLC conjoins into Init
                    _ => init(a, env, parts),
                },
            },
            // TLC inlines a call of an operator with arguments and splits its body, so a
            // FALSE or action conjunct an argument carries is found
            Ast::Apply(n, args) => match self.user_call(env, n, args) {
                Ok(Some((body, e2))) => walk(body, &e2, parts),
                _ => init(a, env, parts),
            },
            _ => init(a, env, parts),
        }
    }

    /// Whether `a` is a conjunction of fairness conjuncts: WF, SF, or `<>[][A]_v`, which
    /// constrains only infinite behaviors' suffixes, as fairness does
    fn spec_fairness(&self, a: &'a Ast, env: &Env<'a>, depth: usize) -> bool {
        if depth > SPEC_DEPTH {
            return false;
        }
        match a {
            Ast::Temporal("WF" | "SF", _) => true,
            Ast::Temporal("<>", xs) => matches!(
                xs.as_slice(),
                [Ast::Temporal("[]", ys)] if matches!(ys.as_slice(), [Ast::BoxAction(..)])
            ),
            Ast::Label(x) => self.spec_fairness(x, env, depth + 1),
            Ast::And(xs) => xs.iter().all(|x| self.spec_fairness(x, env, depth + 1)),
            Ast::Quant(_, _, body) => self.spec_fairness(body, env, depth + 1),
            // `c => WF_v(A)`, fairness under a condition on the quantifier's bound names
            Ast::Bin("=>", _, q) => self.spec_fairness(q, env, depth + 1),
            // `IF c THEN WF_v(A) ELSE TRUE` or `IF c THEN WF_v(A) ELSE SF_v(B)`
            Ast::If(_, x, y) => {
                let fx = self.spec_fairness(x, env, depth + 1);
                let fy = self.spec_fairness(y, env, depth + 1);
                (fx && (fy || matches!(&**y, Ast::Bool(true))))
                    || (fy && matches!(&**x, Ast::Bool(true)))
            }
            Ast::Let(defs, body) => self.spec_fairness(body, &self.bind_let(env, defs), depth + 1),
            Ast::Ident(n) => match lookup(env, n) {
                Some(Bind::Lazy(b, e2, _)) => self.spec_fairness(b, &e2.clone(), depth + 1),
                Some(_) => false,
                None => self
                    .spec_def(n)
                    .is_some_and(|d| self.spec_fairness(&d.body, &None, depth + 1)),
            },
            Ast::Apply(n, args) => match self.user_call(env, n, args) {
                Ok(Some((body, e2))) => self.spec_fairness(body, &e2, depth + 1),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether `a` has a temporal operator, through names, LET and operator calls, so
    /// `LiveSpec == Spec /\ Liveness` with `Spec == Init /\ [][Next]_v` is a conjunction of
    /// temporal parts too
    fn spec_temporal(&self, a: &'a Ast, env: &Env<'a>, depth: usize) -> bool {
        if depth > SPEC_DEPTH {
            return false;
        }
        match a {
            Ast::Label(x) => self.spec_temporal(x, env, depth + 1),
            Ast::Temporal(..) => true,
            Ast::And(xs) => xs.iter().any(|x| self.spec_temporal(x, env, depth + 1)),
            Ast::If(c, x, y) => {
                self.spec_temporal(c, env, depth + 1)
                    || self.spec_temporal(x, env, depth + 1)
                    || self.spec_temporal(y, env, depth + 1)
            }
            Ast::Let(defs, body) => self.spec_temporal(body, &self.bind_let(env, defs), depth + 1),
            Ast::Ident(n) => match lookup(env, n) {
                Some(Bind::Lazy(b, e2, _)) => self.spec_temporal(b, &e2.clone(), depth + 1),
                Some(_) => false,
                None => self
                    .spec_def(n)
                    .is_some_and(|d| self.spec_temporal(&d.body, &None, depth + 1)),
            },
            Ast::Apply(n, args) => match self.user_call(env, n, args) {
                Ok(Some((body, e2))) => self.spec_temporal(body, &e2, depth + 1),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether every argument evaluates to a constant outside any state
    fn const_args(&self, env: &Env<'a>, args: &'a [Ast]) -> bool {
        args.iter()
            .all(|a| matches!(self.ev(&mut Cx::default(), env, a), Ok(V::C(_))))
    }

    /// Flattens a predicate into conjuncts, unrolling `\A` over constant domains and
    /// expanding operators; each conjunct comes with the scope it evaluates in
    pub fn conjuncts(&self, e: &'a Ast, env: &Env<'a>, out: &mut Vec<(&'a Ast, Env<'a>)>) -> R<()> {
        match e {
            Ast::Label(x) => self.conjuncts(x, env, out),
            Ast::And(xs) => xs.iter().try_for_each(|x| self.conjuncts(x, env, out)),
            Ast::Quant(true, bounds, body) => {
                let mut cx = Cx::default();
                match self.bindings(&mut cx, env, bounds) {
                    Ok(combos)
                        if combos
                            .iter()
                            .all(|(_, g, _)| matches!(g, V::C(CV::Bool(true)))) =>
                    {
                        for (e2, _, _) in combos {
                            self.conjuncts(body, &e2, out)?;
                        }
                        Ok(())
                    }
                    _ => {
                        out.push((e, env.clone()));
                        Ok(())
                    }
                }
            }
            Ast::Ident(n)
                if lookup(env, n).is_none() && !self.is_var(n) && !self.consts.contains_key(n) =>
            {
                match self.defs.get(n.as_str()) {
                    Some(d) if d.params.is_empty() && !self.startup.contains(n) => {
                        self.nested(n, || self.conjuncts(&d.body, &None, out))
                    }
                    _ => {
                        out.push((e, env.clone()));
                        Ok(())
                    }
                }
            }
            // a recursive call on a runtime value stages as one conjunct, since its own
            // conjuncts would unroll without end
            Ast::Apply(n, args)
                if self.is_recursive_name(env, n) && !self.const_args(env, args) =>
            {
                out.push((e, env.clone()));
                Ok(())
            }
            Ast::Apply(n, args) => match self.user_call(env, n, args)? {
                // a recursive operator's conjuncts unroll only as deep as staging would
                Some((body, e2)) => self.nested(n, || self.conjuncts(body, &e2, out)),
                None => {
                    out.push((e, env.clone()));
                    Ok(())
                }
            },
            Ast::Let(defs, body) => {
                let env2 = self.bind_action_let(env, defs);
                self.conjuncts(body, &env2, out)
            }
            _ => {
                out.push((e, env.clone()));
                Ok(())
            }
        }
    }
}

/// A SPECIFICATION as TLC splits it (`Gen::spec_parts`), each part with its scope
#[derive(Default)]
pub struct SpecParts<'a> {
    /// Its state predicates, which TLC conjoins into Init
    pub init: Vec<Scoped<'a>>,
    /// The action of its `[][Next]_v`; TLC takes a spec without one, and stops once it has an
    /// initial state to explore
    pub next: Option<Scoped<'a>>,
    /// Its temporal conjuncts, in the order TLC builds its tableau from them
    pub temporal: Vec<SpecTemporal<'a>>,
    /// The bodies of the LET definitions without parameters the walk has bound, which TLC
    /// takes as one initial predicate when of state level, as it does a module's definition
    let_defs: HashSet<*const Ast>,
}

/// A temporal conjunct of the SPECIFICATION
pub enum SpecTemporal<'a> {
    /// Fairness, which liveness.rs lowers
    Fair(Scoped<'a>),
    /// A conjunct TLC takes as a liveness assumption and the generator cannot check, with
    /// why; refused once TLC would have stopped on an earlier error
    Unsupported(&'a Ast, String),
}

impl SpecTemporal<'_> {
    /// The conjunct
    pub fn ast(&self) -> &Ast {
        match self {
            Self::Fair((a, _)) | Self::Unsupported(a, _) => a,
        }
    }
}

/// The leaves of a nested `/\` or `\/` list `xs`, left to right, where `inner` gives the
/// items of a node of the same junction
fn junction_leaves<'a>(
    xs: &'a [Ast],
    inner: impl Fn(&'a Ast) -> Option<&'a Vec<Ast>>,
) -> Vec<&'a Ast> {
    let mut out = Vec::with_capacity(xs.len());
    let mut stack: Vec<&'a Ast> = xs.iter().rev().collect();
    while let Some(x) = stack.pop() {
        match inner(x) {
            Some(ys) => stack.extend(ys.iter().rev()),
            None => out.push(x),
        }
    }
    out
}
