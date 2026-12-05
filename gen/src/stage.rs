//! Staged evaluation: TLA+ expressions to constants or Rust code over packed words
//!
//! With the cfg's constants known, most of a spec folds at generation time: quantifier
//! domains, function domains, record shapes and set universes are all constants. What
//! is left depends on the state and becomes Rust code. A value is either a constant
//! (`V::C`) or a runtime piece: an i64, a bool, an index into a finite universe, the
//! words of a bitset, or a packed sequence. Records and functions over constant domains
//! stay generation-time aggregates of runtime pieces, so every field offset is a literal
//!
//! Every runtime piece is bound to a fresh `let vN` in the current block, so code size
//! stays linear in the spec; LLVM removes what a block doesn't use and merges repeats

use crate::cv::{CV, R, Sym, Univ, eval_error, model_type, set_eq};
use crate::ty::{Edge, Lay, Layout, Past, Pos, Reach, Ty, clog2};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use warpspec_syntax::lower::{Ast, Bound, Def, PathEl};

mod cycle;
pub mod dynv;
mod map;
mod rec;
mod words;
use map::holds_map;
use temp::Temp;
mod fold;
mod rtfun;
mod sparse;
pub mod temp;
pub use sparse::SparseHelpers;
pub use words::Word;
pub use words::{
    Helpers as WordHelpers, emitting as emitting_word_helpers, names as word_helper_names,
    reset as reset_word_helpers, source as word_helpers, take as take_word_helpers,
};
mod witness;
pub use witness::witness_groups;

#[derive(Clone, Debug)]
pub enum V {
    C(CV),
    /// i64 expression
    I(String),
    /// bool expression
    B(String),
    /// u64 index into the universe
    E(Rc<Univ>, String),
    Rec(Vec<(String, V)>),
    Fun(Vec<(CV, V)>),
    Tup(Vec<V>),
    /// packed sequence of type `Ty::Seq`
    Seq(Rc<Ty>, String),
    /// bitset over the universe: per word, its code and the bits that may be set
    Set(Rc<Univ>, Vec<(String, u64)>),
    /// a set literal with runtime elements, not yet placed in a universe
    Elems(Vec<V>),
    /// a set built from runtime sets by a set constructor, kept described like `Sym`
    X(Box<SetX>),
    /// a record of type `Ty::Var`: the index of its field set in the universe of field sets,
    /// and every field any of them has, sorted; a field the record lacks holds any value
    Var(Rc<Univ>, String, Vec<(String, V)>),
    /// a function whose domain is known only at run time: the domain as a bitset over the
    /// finite universe `keys` (per word, its code and the bits that may be set), and one value
    /// per key in universe order, which means nothing where the key's bit is clear
    Map {
        keys: Rc<Univ>,
        dom: Vec<(String, u64)>,
        vals: Vec<V>,
    },
    /// a u32 handle into the model's interned arena, any value (`dynv`)
    H(String),
    /// a set of members of one packed type, as `Ty::Sparse` stores it: the member type, the
    /// member count (u64), and one order key per slot, sorted ascending in the first `count`
    /// slots with the rest 0 (see `sparse`)
    Sparse(Rc<Ty>, String, Vec<String>),
    /// a function `[x \in S |-> e]` over a runtime set `S`: `S`, and for each member it may
    /// hold (a value of its bitset's universe, or a slot of a sparse set), that member,
    /// whether `S` holds it, and `e` there (see `rtfun`). Unlike `Map`, its members may be a
    /// sparse set's slots
    RtFun(Box<V>, Vec<(V, V, V)>),
}

/// A set described by runtime parts; it supports membership and ranging over its elements
#[derive(Clone, Debug)]
pub enum SetX {
    /// S1 \X S2 \X ...
    Product(Vec<V>),
    /// [D -> C], with D constant
    FuncSet(V, V),
    /// SUBSET S
    Subset(V),
    /// [f1 : S1, ...], fields sorted
    RecSet(Vec<(String, V)>),
    /// `{e : x \in S}` whose images are runtime values with no listing, such as functions whose
    /// domain varies: each image with the condition that it is a member. It supports
    /// membership and `\A`/`\E` over its members, which bind the runtime values
    Guarded(Vec<(V, V)>),
}

/// The most elements ranging over a described runtime set may enumerate
const MAX_RANGE: usize = 1 << 16;

/// The most candidates a liveness atom (`Cx::live`) unrolls a runtime domain into
const LIVE_UNROLL: usize = 256;

/// The widest sequence `[j \in 1..n |-> e]` builds, which shifts and ors its elements in a
/// u64 or u128 natively rather than through a wider carrier's helpers
const TWO_WORDS: u32 = 128;

/// An action-level `\E x \in SUBSET S` over a runtime S with more candidates than this
/// becomes a loop level of a family slot, walking the subsets at run time; smaller ones
/// unroll, as each unrolled subset is a constant the slot body folds
pub const FAMILY_MIN: u32 = 4;

/// An action-level `\E` over runtime integer ranges spanning more values than this
/// becomes loop levels of a family slot
pub const FAMILY_SPAN: i64 = 8;

/// The most loop levels a family slot nests
pub const FAMILY_LEVELS: usize = 4;

/// An action-level `\E x \in S` over a runtime bitset S whose universe holds more members
/// than this becomes a loop level of a family slot, walking S's members at run time; smaller
/// ones unroll, as each unrolled member is a constant the slot body folds, which costs less
/// code and infers tighter bounds than a loop's member read at run time (PaxosCommit's 188
/// messages triple in size as a loop), as many as a liveness atom unrolls. A model whose
/// code is then too large is generated again with `WITNESS_ELEMS` (`Gen::action_unroll`)
pub const FAMILY_ELEMS: u32 = LIVE_UNROLL as u32;

/// `FAMILY_ELEMS` for a search with its own cursor (`ENABLED` and the liveness atoms), whose
/// loop only decides whether some member makes the action hold, so no successor's bounds are
/// inferred from it and a loop is cheaper than unrolling past fewer members
pub const WITNESS_ELEMS: u32 = 64;

/// An action-level `\E x \in S` over a runtime bitset S of at most `FAMILY_ELEMS` members
/// still becomes a loop level where unrolling would copy more bytes than this of the code its
/// branch has staged so far, a copy per member: the copies outweigh what folding each member
/// saves, as when S is computed from a set as wide as `PermsOf` of a runtime sequence
pub const FAMILY_COPY_BYTES: usize = 1 << 20;

/// A value an Append past its room cut short
#[derive(Clone, Debug)]
pub struct Cut {
    /// The temp holding the cut-short value
    pub value: String,
    /// The condition of its check, which holds where nothing was cut
    pub ok: String,
    /// Truncated at a CONSTRAINT cap, else Overflow
    pub kind: Kind,
    /// Its check's index in `Cx::checks`, fixed when the Append is staged: a later check of
    /// the same condition that cannot merge with it, such as an ACTION_CONSTRAINT's, takes
    /// over the condition's `check_ix` entry, but this check still runs where it was raised
    pub ix: usize,
}

/// What a failed check means for a successor
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// outside a CONSTRAINT bound: generated, not explored
    Constrained,
    /// outside a CONSTRAINT bound like `Constrained`, where the value staged for the successor
    /// no longer holds it (an Append past the cap its carrier holds), so nothing TLC still
    /// evaluates on a pruned successor, such as an invariant, can be evaluated on it
    Truncated,
    /// outside the encoding: the run must stop with an error, which names the site
    Overflow(SiteId),
    /// an error TLC raises while building the successor, such as a function applied outside
    /// its domain: the run stops even if a CONSTRAINT or ACTION_CONSTRAINT would prune the
    /// successor
    Error,
    /// an `Assert` whose first argument is FALSE, an `Error` TLC reports apart (exit 14 in
    /// Next or an action property)
    Assert,
}

/// What decides whether two checks of one condition merge into one: overflow sites of one
/// kind do, keeping the first site, since either widens the same flag, so a condition checked
/// for several such sites is evaluated once
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckClass {
    Constrained,
    Truncated,
    Overflow(Why),
    Error,
    Assert,
}

impl Kind {
    /// Whether a failed check of this kind is an error TLC raises, which stops the run
    pub fn raises(self) -> bool {
        matches!(self, Kind::Error | Kind::Assert)
    }

    /// Whether a failed check of this kind prunes the successor rather than stopping the run
    pub fn prunes(self) -> bool {
        matches!(self, Kind::Constrained | Kind::Truncated)
    }

    /// The kind of the check that stops the run where a check of this kind in `Cx::err_at`
    /// fails: a value cut short is no error TLC raises, only one the encoding cannot hold
    pub fn stopping(self) -> Kind {
        match self {
            Kind::Truncated => cut(),
            Kind::Overflow(site) => Kind::Overflow(site),
            Kind::Assert => Kind::Assert,
            Kind::Error | Kind::Constrained => Kind::Error,
        }
    }

    /// Whether a failed check of this kind leaves the encoding, whatever its site
    pub fn overflows(self) -> bool {
        matches!(self, Kind::Overflow(_))
    }

    pub fn class(self) -> CheckClass {
        match self {
            Kind::Constrained => CheckClass::Constrained,
            Kind::Truncated => CheckClass::Truncated,
            Kind::Overflow(id) => {
                CheckClass::Overflow(SITES.with(|t| t.borrow().0[id.0 as usize - 1].why))
            }
            Kind::Error => CheckClass::Error,
            Kind::Assert => CheckClass::Assert,
        }
    }
}

/// One straight-line `let` binding staged into a context: its temp name, Rust type, right-hand
/// expression, and whether `emit::Block` may deduplicate and alias it onto an earlier identical
/// binding
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stmt {
    /// The temp it binds
    pub name: Temp,
    /// Rust type annotation
    pub ty: String,
    /// Right-hand expression, without a trailing semicolon
    pub expr: String,
    /// Whether the expression is pure and reusable across statements in one emitted block
    pub reusable: bool,
}

impl Stmt {
    /// A pure staging temp binding eligible for reuse in an emitted block
    pub fn pure(name: Temp, ty: String, expr: String) -> Self {
        Self {
            name,
            ty,
            expr,
            reusable: true,
        }
    }

    /// A one-shot temp binding (runtime effect, witness/recursive loop) kept as emitted
    pub fn impure(name: Temp, ty: String, expr: String) -> Self {
        Self {
            name,
            ty,
            expr,
            reusable: false,
        }
    }

    /// Approximate rendered byte length for code-size heuristics
    pub fn rendered_len(&self) -> usize {
        self.name.to_string().len() + self.ty.len() + self.expr.len() + 9
    }

    /// Renders `stmts` separated by spaces for inline block bodies
    pub fn join_rendered(stmts: &[Stmt]) -> String {
        let mut out = String::new();
        for (i, st) in stmts.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            use std::fmt::Write;
            let _ = write!(out, "{st}");
        }
        out
    }
}

impl std::fmt::Display for Stmt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "let {}: {} = {};", self.name, self.ty, self.expr)
    }
}

/// One evaluation context: a block of statements, plus, in an action, the branch so far
#[derive(Clone, Default)]
pub struct Cx {
    pub stmts: Vec<Stmt>,
    /// the state array the unprimed variables are read from
    pub src: Option<&'static str>,
    /// primed variables assigned so far (in Init: the variables themselves)
    pub assigns: BTreeMap<String, V>,
    pub init: bool,
    /// Each check as `!(guard) || (ok)`: it must hold when the guard does. Raise them with
    /// `Gen::check`, which merges checks of one condition into one with the guards OR-ed
    pub checks: Vec<(String, Kind)>,
    /// Where each condition's check is in `checks`, its guard temp (None: unguarded), and
    /// for `Kind::Error` its entry in `err_at`
    pub check_ix: HashMap<(String, CheckClass), CheckIx>,
    /// Checks before this index are not merged into, so a check raised for one invariant
    /// stays apart from the invariants before it
    pub check_floor: usize,
    /// While set, checks are appended unmerged, so truncating `checks` undoes them
    pub no_merge: bool,
    /// How many checks were raised through `check`, and how many were pushed past it
    pub raised: usize,
    pub unlogged: usize,
    /// How many `Kind::Truncated` checks were raised, so a guard can tell it read a value an
    /// Append past a CONSTRAINT cap cut short
    pub truncs: usize,
    /// Each value an Append past its room cut short, so a guard that reads the value raises
    /// its check before it
    pub cut: Vec<Cut>,
    /// While Some, the variables read primed since it was set, through LET definitions and
    /// operator parameters alike, so a guard that folds to a constant tells which successor
    /// values it read
    pub primed_seen: Option<BTreeSet<String>>,
    /// The temp holding each conjunction of conds a check was guarded by
    pub guard_tmps: HashMap<String, String>,
    /// The temp already bound to each `type = expr` on this branch, so a repeat reuses it
    pub cse: HashMap<String, String>,
    /// conditions of the runtime IF/CASE arms being evaluated, which guard checks
    pub conds: Vec<String>,
    pub used_prime: bool,
    /// inside `e'` for an expression e: variables read their primed values
    pub primed: bool,
    /// guards over the current state
    pub pre: Vec<String>,
    /// guards that read primed variables
    pub post: Vec<String>,
    pub cache: HashMap<String, V>,
    /// Values of lazily bound expressions, definitions and calls with constant arguments
    /// already staged on this branch, so each is staged once (call by need)
    pub memo: HashMap<String, Memo>,
    /// For each memoized staging in progress: how many conds were pushed when it began, and
    /// the checks it raised, each with the conds pushed since
    pub logs: Vec<Log>,
    pub label: Vec<String>,
    /// how many times the slot's successor is generated, as factors; TLC yields one
    /// successor per branch of a fork, so forks inside a primeless subformula count
    /// branches here instead of becoming one slot each
    pub mult: Vec<V>,
    /// nesting of LET-function bodies entered while counting branches
    pub fn_depth: usize,
    /// the TLC evaluation error that ends the branch: its later conjuncts are never evaluated,
    /// and the slot stops the run once its guards so far hold
    pub failed: Option<String>,
    /// in the second action of `A \\cdot B`: the state A produced, which B's unprimed
    /// variables read (`src` is then None, so nothing staged over the first state is reused);
    /// also a known state staged as constants (`--eval-alias`, `--explain-error`)
    pub over: Option<Rc<BTreeMap<String, V>>>,
    /// in the second action of `A \\cdot B`, which may not compose again
    pub cdot_second: bool,
    /// the level of the state being evaluated, when it is known while staging
    /// (`--explain-error`), which `TLCGet("level")` then reads as a constant
    pub level: Option<i64>,
    /// a successor of the first action of `A \\cdot B`, which TLC counts as generated, and
    /// so against a deadlock, but does not explore
    pub ghost: bool,
    /// The TLC action this branch belongs to, for counterexample traces
    pub act: Act,
    /// each Error check raised, with how many guards over the current state, over primed
    /// variables, and how many family levels preceded it: TLC raises it before evaluating
    /// the guards and domains after it. Where no successor is built (`builds_nothing`) a
    /// Truncated check is kept here too, with its kind, since the guards after it may read
    /// the value it cut short
    pub err_at: Vec<(String, usize, usize, usize, Kind)>,
    /// the branch ends at a guard that is false wherever it is evaluated, after raising errors
    /// that hold under the guards before them, so it yields only those errors
    pub dead: bool,
    /// a slot that only raises errors under a prefix of a branch's guards, and never builds
    pub probe: bool,
    /// For a family slot, the loop levels its builder walks, outermost first
    pub family: Vec<Level>,
    /// Set where a branch cannot be a family slot, as in an invariant, which needs each
    /// branch's guards whole
    pub no_family: bool,
    /// In a witness search (`ENABLED` and the liveness atoms that search an action), the
    /// cursor array its family levels read, which `Gen::witness_loop` steps in a loop of its
    /// own; None in a family slot, whose builder's cursor is `it`
    pub cursor: Option<Rc<str>>,
    /// Searching an action for a witness, as `ENABLED` and liveness atoms do: TLC's search
    /// stops at the first branch that yields a successor, so a branch that fails even with no
    /// guard fails only where no earlier branch witnessed the action
    pub witness: bool,
    /// Inside an `ENABLED` that an instantiated module states (`I!Spec`'s fairness, or an
    /// invariant `I!CanGo`): the substituted variables of the instances that enclose the
    /// statement, each primed as a variable of its own, unbound until the action assigns it,
    /// since substitution does not reach primes under `ENABLED`. Those of an instance M itself
    /// makes, or of the caller's, stay substituted
    pub fresh: Fresh,
    /// The frames made before the innermost `ENABLED` began (see `frames_made`): a LET or
    /// argument bound by one of them was written outside it, where the instance's
    /// substitution reached its primes, so its fresh variables do not apply to it
    pub enabled_at: u64,
    /// Staging a liveness atom, which unrolls each runtime domain into at most `LIVE_UNROLL`
    /// branches
    pub live: bool,
    /// Set when counting a fork collapsed a function or recursive operator applied to a
    /// loop level's value into one boolean, which counts its forks only for a constant
    /// argument; the family then unrolls instead
    pub collapsed: bool,
    /// When TLC evaluates this code, which decides what `TLCGet("level")` reads and whether
    /// Print, PrintT and TLCSet act while generating or when the model runs (`crate::rt`)
    pub when: crate::rt::When,
    /// The runtime effects (Print, PrintT, TLCSet) staged on this branch (`crate::rt`)
    pub effects: crate::rt::Effects,
    /// Inside a runtime loop: the code of a number for the iteration, which each effect's
    /// number is mixed with so every iteration's effect is its own (`rt::fx_at`)
    pub fx_salt: Option<String>,
    /// In Init, the variable Init's last conjunct `v \in S` assigns and the members of the
    /// constant set S, kept as this one branch rather than one per member: the branch stands
    /// for one initial state per member (`Cx::init_states`)
    pub init_members: Option<(String, Rc<Vec<CV>>)>,
}

/// The overflow site a failed check of kind `k` leaves in `t[0]`: its entry in the site
/// table, or 0 for an error TLC raises
pub fn site_of(k: Kind) -> u32 {
    match k {
        Kind::Overflow(site) => site.0,
        _ => 0,
    }
}

/// The kind of a raised check on a sequence an Append cut short at its CONSTRAINT cap, which
/// stops the run where TLC reads the longer value
pub fn cut() -> Kind {
    overflow(
        Why::Cut,
        "Append",
        "the capacity its CONSTRAINT's cap gives it",
    )
}

/// The kind of a check that fails for a value of kind `why` the encoding cannot hold where
/// `op` builds it, which the site names by the variable being stored when there is one
pub fn overflow(why: Why, op: &str, detail: impl Into<String>) -> Kind {
    let at = STORE
        .with(|s| s.borrow().clone())
        .as_deref()
        .unwrap_or(op)
        .to_string();
    Kind::Overflow(site_id(Site {
        why,
        at,
        detail: detail.into(),
    }))
}

/// The name TLC gives an action: the cfg's NEXT, or the last operator Next reaches through
/// disjunctions, existentials over constant domains, LETs and calls with constant arguments,
/// as TLC splits Next (Tool.getActions); a conjunction, IF, CASE, `\A` or `\E` over a domain
/// known only at run time ends the split, as does a call with a state-dependent argument
/// after naming the action for its operator, so operators entered past it leave the name
#[derive(Clone, Debug, Default)]
pub struct Act {
    pub name: Option<String>,
    pub fixed: bool,
}

impl Act {
    /// Entering the body of operator call `n`, named with its arguments; an argument
    /// only known at run time, in a family slot, is `_`
    pub fn enter(&mut self, n: &str) {
        if !self.fixed {
            self.name = Some(n.to_string());
        }
    }
}

impl Cx {
    pub fn on(src: &'static str) -> Cx {
        Cx {
            src: Some(src),
            ..Default::default()
        }
    }

    /// Whether this branch evaluates an action without building its successor, as a search
    /// for a witness (`ENABLED`) and a liveness atom on a step do: an Append past a
    /// CONSTRAINT cap prunes nothing there, and the guards after it read the value it cut
    pub fn builds_nothing(&self) -> bool {
        self.witness || self.live
    }

    /// How many initial states this Init branch stands for
    pub fn init_count(&self) -> usize {
        self.init_members.as_ref().map_or(1, |(_, ms)| ms.len())
    }

    /// The assignments of each initial state this Init branch stands for, in order: its own,
    /// or those with `init_members`' variable taking each member in turn
    pub fn init_states(&self) -> impl Iterator<Item = Cow<'_, BTreeMap<String, V>>> {
        let one = self
            .init_members
            .is_none()
            .then_some(Cow::Borrowed(&self.assigns));
        let each = self.init_members.iter().flat_map(move |(v, ms)| {
            ms.iter().map(move |m| {
                let mut a = self.assigns.clone();
                a.insert(v.clone(), V::C(m.clone()));
                Cow::Owned(a)
            })
        });
        one.into_iter().chain(each)
    }
}

/// Booleans split by `Gen::by_word`
struct ByWord {
    /// The bits tested, as (word code, mask)
    words: Vec<(String, u64)>,
    /// The other booleans' codes
    rest: Vec<String>,
    /// The constant booleans
    consts: Vec<bool>,
}

/// One loop level of a family slot, whose builder takes the level's value from cursor
/// `it[j]`: 0 is the first value of its domain, any other the one stepping left there
#[derive(Clone, Debug)]
pub struct Level {
    /// Which `\\E` binding the level walks, shared by the branches its body forks into, so a
    /// witness search walks them in one loop (see `Gen::witness_groups`)
    pub id: usize,
    /// AST node address of the quantifier or membership that introduced this level, used to
    /// force unrolling when a later conjunct splits it across multiple slots
    pub site: usize,
    /// The temp holding the value the level is at
    pub cur: String,
    /// Whether the domain has a value at all
    pub has: String,
    /// The cursor of the value after the current one, 0 after the last
    pub next: String,
}

/// A check's slot in `Cx::checks`, its guard temp (None: unguarded), and for a check kept
/// in `Cx::err_at` its slot there
pub type CheckIx = (usize, Option<String>, Option<usize>);

/// A check raised while staging a memoized value: the conds pushed inside that staging when
/// it was raised, its condition and its kind
pub type Logged = (Vec<String>, String, Kind);

/// The checks a memoized staging in progress raised
#[derive(Clone, Default)]
pub struct Log {
    /// how many conds were pushed when the staging began
    base: usize,
    /// the checks, those of one condition merged into one entry
    entries: Vec<Logged>,
    ix: HashMap<(String, Kind), usize>,
    /// how many checks were raised into it, merged or not
    count: usize,
}

/// A staged value with what staging it did that a reuse must repeat
#[derive(Clone, Debug)]
pub struct Memo {
    v: V,
    /// the checks staging it raised
    checks: Vec<Logged>,
    /// the conds staging it was under, which guard those checks on the branch already
    conds: Vec<String>,
    /// whether staging it read a state variable
    read_state: bool,
    /// whether staging it read a primed variable
    used_prime: bool,
    /// whether staging it emitted code that runs only where `conds` hold, such as a
    /// recursion loop, whose value elsewhere is no evaluation's
    reach: bool,
}

#[derive(Clone)]
pub enum Bind<'a> {
    Val(V),
    Lazy(&'a Ast, Env<'a>),
    /// an operator: parameters, their arities (None for a LAMBDA), body and scope
    Op(&'a [String], Option<&'a [usize]>, &'a Ast, Env<'a>),
}

pub struct Frame<'a> {
    name: String,
    b: Bind<'a>,
    up: Env<'a>,
    /// Unique for the run, so a memo key naming a scope never names a later one
    id: u64,
}

pub type Env<'a> = Option<Rc<Frame<'a>>>;

/// A function constructor `[x \in S |-> e]` as `Gen::cons_of` finds it: the scope its body
/// sees, its bound, its body, and the calls passed to reach it
type Cons<'a> = (Env<'a>, &'a Bound, &'a Ast, u32);

thread_local! {
    static FRAMES: Cell<u64> = const { Cell::new(0) };
}

pub fn bind<'a>(env: &Env<'a>, name: &str, b: Bind<'a>) -> Env<'a> {
    let id = FRAMES.with(|n| {
        n.set(n.get() + 1);
        n.get()
    });
    Some(Rc::new(Frame {
        name: name.to_string(),
        b,
        up: env.clone(),
        id,
    }))
}

/// The id of a scope's innermost frame, 0 for the top level
fn frame_id(env: &Env<'_>) -> u64 {
    env.as_ref().map_or(0, |f| f.id)
}

/// The id of the scope an operator with this body runs in, skipping the frame `call_rec`
/// adds at each call to bind a recursive LET operator to itself, so every call shares it
fn op_scope_id(body: &Ast, env: &Env<'_>) -> u64 {
    match env {
        Some(f) if matches!(&f.b, Bind::Op(_, _, b, _) if std::ptr::eq(*b, body)) => {
            frame_id(&f.up)
        }
        _ => frame_id(env),
    }
}

pub fn lookup<'e, 'a>(env: &'e Env<'a>, name: &str) -> Option<&'e Bind<'a>> {
    lookup_frame(env, name).map(|f| &f.b)
}

/// How many frames the run has made, which orders a frame against an `ENABLED`
pub fn frames_made() -> u64 {
    FRAMES.with(Cell::get)
}

/// Whether the frame binding `name` was made before the innermost `ENABLED` began, so
/// what it binds was written outside it
pub fn bound_before_enabled(env: &Env<'_>, name: &str, cx: &Cx) -> bool {
    cx.fresh.is_some() && lookup_frame(env, name).is_some_and(|f| f.id <= cx.enabled_at)
}

fn lookup_frame<'e, 'a>(env: &'e Env<'a>, name: &str) -> Option<&'e Frame<'a>> {
    let mut e = env;
    while let Some(f) = e {
        if f.name == name {
            return Some(f);
        }
        e = &f.up;
    }
    None
}

/// The prefix of a name that calls the evaluator's own operator, which no definition, operator
/// parameter or cfg substitution replaces: a named instance's `I!Len` of a standard module is
/// `!standard!Len` applied to its parameters. No TLA+ name starts with `!`
pub const STANDARD: &str = "!standard!";

/// A runtime bitset set by its universe's members and its words' codes
type SetKey = (Vec<CV>, Vec<String>);

pub struct Gen<'a> {
    pub defs: HashMap<String, &'a Def>,
    /// An action-level `\E x \in S` over a runtime bitset whose universe holds more members
    /// than this walks them in a loop level of a family slot rather than unrolling:
    /// `FAMILY_ELEMS`, or `WITNESS_ELEMS` where unrolling makes the code too large
    pub action_unroll: u32,
    /// Whether an action unrolled an `\E` over more than `WITNESS_ELEMS` members, which
    /// `action_unroll` set to `WITNESS_ELEMS` would walk in a loop instead
    pub unrolled_members: Cell<bool>,
    /// Whether a loop level walks a powerset through `subset_next`, which the model then
    /// defines (`emit::SUBSET_NEXT`)
    pub subset_walk: Cell<bool>,
    /// The most branches a conjunction may fork into while an action is walked, past which
    /// the walk fails and sets `over_cap`; unbounded but for a liveness step's action
    pub branch_cap: Cell<usize>,
    pub over_cap: Cell<bool>,
    /// AST addresses of quantifiers or memberships forced to unroll during the current
    /// conjunction retry because a later conjunct split their family loop across slots
    pub unroll_sites: RefCell<HashSet<usize>>,
    /// The operators in scope that are the ones TLC overrides in Java and the evaluator
    /// implements itself (`bundled::NATIVE`); any other definition of such a name is staged
    /// as written
    pub natives: HashSet<&'static str>,
    /// The operators of `bundled::BUILTIN` the evaluator computes itself, those whose
    /// definition in scope is their standard or CommunityModules module's own
    pub evaluated: HashSet<&'static str>,
    pub vars: Vec<String>,
    pub consts: HashMap<String, CV>,
    pub subst: HashMap<String, String>,
    /// The definitions `I!__sub_x` INSTANCE adds for each substituted variable x of a module,
    /// which take a parameterized instance's parameters when x's substitution reads them
    pub abstract_vars: HashSet<String>,
    /// Each piece of an instantiated module's code, by address, with the substituted
    /// variables of the instances that enclose it, which an `ENABLED` it states primes as its
    /// own (`Cx::fresh`, see `instance_scopes`)
    pub inst_scope: HashMap<usize, Rc<HashSet<String>>>,
    pub memo: RefCell<HashMap<String, CV>>,
    /// The names each memoizable subexpression (`memo_node`) uses, by its address
    pub uses: RefCell<HashMap<usize, Rc<HashSet<String>>>>,
    pub layout: Option<Layout>,
    pub tmp: Cell<usize>,
    /// temp name -> (state array, leaf id) for values read straight from a leaf
    pub reads: RefCell<HashMap<String, (&'static str, usize)>>,
    /// nesting of user operator calls being staged, to stop recursion that never folds
    pub depth: Cell<u32>,
    /// Nesting of recursive operator calls given a value read from the interned arena, which
    /// never folds at generation time
    pub h_rec: Cell<u32>,
    /// whether an operator (by name and body) calls itself
    pub rec_cache: RefCell<HashMap<(String, usize), bool>>,
    /// The loops recursive operators called on runtime values are lowered to (`rec`)
    pub rec: rec::Loops,
    /// The recursive operator bodies read as folds over a runtime set (`fold`)
    pub folds: fold::Folds,
    /// Bounds known at generation time for runtime integer temps, by temp name
    pub ibounds: RefCell<HashMap<String, (i64, i64)>>,
    /// The most members a runtime bitset can hold, by the codes of its words, where that is
    /// fewer than its universe allows: a set map has no more members than the bindings it maps
    pub card_bounds: RefCell<HashMap<String, i64>>,
    /// The runtime bitsets that always hold a run of consecutive integers, such as `a..b`
    /// with a runtime bound, by the codes of their words, with the bounds of where a run that
    /// is not empty starts
    pub intervals: RefCell<HashMap<String, (i64, i64)>>,
    /// The few values a runtime range `a..b` may be, by its bitset's universe and word temps:
    /// the ranges between the values its ends may take, where a bitset alone allows any
    /// subset of the members it may hold
    pub range_spaces: RefCell<HashMap<SetKey, Rc<Vec<CV>>>>,
    /// How many variable reads staging has made, so a named operator's value is memoized
    /// only when evaluating it read no state (current, primed or Init's)
    pub state_reads: Cell<u64>,
    /// How many times staging emitted code that runs only where the current conds hold,
    /// such as a recursion loop or an arena call in an arm TLC may skip, whose value
    /// elsewhere is no evaluation's: a staging that emitted one, or reused such a staging,
    /// is reused only where those conds hold (`Gen::memo_ev`)
    pub guarded_code: Cell<u64>,
    /// The cfg-substituted names whose replacement is being evaluated
    pub resolving: RefCell<HashSet<String>>,
    /// Whether a cfg substitution's replacement referred back to the name it replaces
    pub subst_cycle: Cell<bool>,
    /// Whether `eq` is staged for a caller that raises TLC's errors comparing sets itself,
    /// so it leaves them out (`Gen::same`)
    pub quiet_sets: Cell<bool>,
    /// whether more conjuncts follow the action being enumerated
    pub cont: Cell<bool>,
    /// whether a module writes `\\cdot`, so `act::CDOT` is action composition
    pub cdot: bool,
    /// Boolean temps that test one bit of a runtime bitset word: temp -> (word code, bit),
    /// so tests of many bits of one word combine into one masked test
    pub bits: RefCell<HashMap<String, (String, u32)>>,
    /// What the model's TLC runtime operators need: the registers while generating, and
    /// which operators the model calls as it runs (`crate::rt`)
    pub rt: crate::rt::Runtime,
    /// Each action name a branch is named for, its arguments dropped, in the order the
    /// enumeration meets them, wrappers that only call other actions among them
    pub actions: RefCell<Vec<String>>,
    /// The actions among `actions` with a branch a guard proves false, which builds no slot
    pub dead_actions: RefCell<BTreeSet<String>>,
    /// The TLC and CommunityModules operators TLC implements in Java that the generator
    /// evaluates on constants (`const_eval`), with their seed, registers and prints
    pub builtins: crate::const_eval::Builtins,
    /// The order TLC sorts values in, which is the order it compares a set's elements and
    /// a record's or function's members in
    pub order: TlcOrder,
    /// Per universe, by address, the pairs of its members TLC stops on comparing (see
    /// `stop_rows`), the universe kept so the address stays its own
    pub stops: RefCell<HashMap<usize, (Rc<Univ>, StopRows)>>,
    /// The constants the model interns, which its seed replays (`dynv`)
    pub seeds: RefCell<dynv::Seeds>,
    /// The sparse-set helpers the staged code calls, which the model defines
    pub sparse: RefCell<SparseHelpers>,
    /// The definitions TLC computes once at startup that print, draw, or read or write a file
    /// (`startup_defs`), in module order: a use reads the value computed then, so an
    /// invariant, constraint or action never inlines one and prints again for each state
    pub startup: Vec<String>,
    /// `--tlc-ints`: an integer overflow TLC raises in an action is its error wherever it is
    /// reached, so one no guard precedes is checked as the model runs instead of stopping
    /// generation
    pub tlc_ints: bool,
}

/// TLC's text for an operation whose result leaves its 32-bit integers, as its
/// `EC.TLC_MODULE_OVERFLOW` error reports it (`Naturals.java`, `Integers.java`)
pub fn overflow_text(x: i64, op: &str, y: i64) -> String {
    match op {
        "\\div" => format!("{x} \\div {y}"),
        _ => format!("{x}{op}{y}"),
    }
}

/// The message of TLC's integer overflow error, which `--explain-error` reports and the CLI
/// recognizes
pub const OVERFLOW_PREFIX: &str = "Overflow when computing ";

/// TLC's error for `0^0`
pub const ZERO_POW: &str = "0^0 is undefined.";

/// TLC's error for a negative exponent, followed by the exponent on a line of its own
pub const NEG_EXPONENT: &str =
    "The second argument of ^ should be a natural number, but instead it is:";

/// Whether `m` is one of TLC's errors in its 32-bit integer arithmetic, which `--tlc-ints`
/// checks as the model runs and the CLI reports with TLC's code
pub fn is_int_error(m: &str) -> bool {
    m.starts_with(OVERFLOW_PREFIX) || m == ZERO_POW || m.starts_with(NEG_EXPONENT)
}

/// The most values of a runtime key `[x \in S |-> e][k]` evaluates e at, each under the test
/// that k is it, rather than building the function
const MAX_KEYS: usize = 64;

/// The same where building a constant function fails at a key other than the one applied,
/// which TLC never evaluates
const MAX_WIDE_KEYS: usize = 4096;

/// Groups of a universe's members each paired with every member of a group of members
type StopRows = Rc<Vec<(Vec<usize>, Vec<usize>)>>;

/// Staging unrolls every call, so recursion must bottom out on generation-time values;
/// this many nested calls means it recurses on a runtime value and never will. The
/// generator thread's stack (`GEN_STACK` in main.rs) is sized to reach it
const MAX_CALL_DEPTH: u32 = 4096;
/// What the refusal of a RECURSIVE operator that neither lowers to a loop nor unrolls says
/// after the operator's name, so the generator can add where the spec defines it
pub const RUNTIME_RECURSION: &str = "RECURSIVE over a runtime value";

/// The most recursive calls given interned values that nest while staging: their recursion
/// depth is known only at run time, and each level copies the staged code so far
const MAX_H_RECURSION: u32 = 8;
/// The most constant cases a recursive call's runtime arguments are split into
const MAX_SPLIT: usize = 256;
/// The most `let` temporaries one generation stages before it gives up
pub const MAX_TEMPS: usize = 4_000_000;

/// Whether a sequence type's elements fit a word each, as reading one into a u64 needs
fn elem_fits_word(t: &Ty) -> bool {
    matches!(t, Ty::Seq { elem, .. } if elem.width().is_ok_and(|e| e <= 64))
}

pub fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// Whether the code of value `v` reads temp `t`, through the statements that define it
pub fn v_reads(stmts: &[Stmt], v: &V, t: &str) -> bool {
    let r = |c: &str| crate::emit::reads(stmts, c, t);
    match v {
        V::C(_) => false,
        V::I(c) | V::B(c) | V::E(_, c) | V::Seq(_, c) => r(c),
        V::Rec(fs) => fs.iter().any(|(_, x)| v_reads(stmts, x, t)),
        V::Fun(kv) => kv.iter().any(|(_, x)| v_reads(stmts, x, t)),
        V::Tup(xs) | V::Elems(xs) => xs.iter().any(|x| v_reads(stmts, x, t)),
        V::Set(_, ws) => ws.iter().any(|(c, _)| r(c)),
        V::Var(_, c, fs) => r(c) || fs.iter().any(|(_, x)| v_reads(stmts, x, t)),
        V::Sparse(_, n, ks) => r(n) || ks.iter().any(|k| r(k)),
        V::Map { dom, vals, .. } => {
            dom.iter().any(|(c, _)| r(c)) || vals.iter().any(|x| v_reads(stmts, x, t))
        }
        V::H(h) => r(h),
        V::RtFun(dom, es) => {
            v_reads(stmts, dom, t)
                || es.iter().any(|(m, held, x)| {
                    v_reads(stmts, m, t) || v_reads(stmts, held, t) || v_reads(stmts, x, t)
                })
        }
        // a described set is ranged over or tested rather than read whole, so assume it does
        V::X(_) => true,
    }
}

/// Whether `e` is a subexpression `Gen::ev` memoizes when it is closed: one whose staging
/// may unroll over a whole set
fn memo_node(e: &Ast) -> bool {
    matches!(
        e,
        Ast::Quant(..) | Ast::Choose(..) | Ast::SetFilter(..) | Ast::SetMap(..) | Ast::FuncCons(..)
    )
}

/// Every name `e` uses, bound inside it or not, with `@` for an `Ast::At`. An operator symbol
/// a LET or operator parameter binds is applied by name; `Ast::Bin` and `Ast::Neg` are the
/// evaluator's own operators, which no binding replaces
fn names_used(e: &Ast, out: &mut HashSet<String>) {
    match e {
        Ast::Ident(x) | Ast::Apply(x, _) => {
            out.insert(x.clone());
        }
        Ast::At => {
            out.insert("@".into());
        }
        _ => {}
    }
    for c in warpspec_syntax::lower::children(e) {
        names_used(c, out);
    }
}

/// Whether `a` names `n` anywhere, bound or free
fn mentions(a: &Ast, n: &str) -> bool {
    matches!(a, Ast::Ident(x) | Ast::Apply(x, _) if x == n)
        || warpspec_syntax::lower::children(a)
            .into_iter()
            .any(|c| mentions(c, n))
}

fn bv(v: &V) -> R<String> {
    match v {
        V::C(CV::Bool(b)) => Ok(b.to_string()),
        V::B(c) => Ok(c.clone()),
        _ => Err(format!("expected a boolean, got {v:?}")),
    }
}

/// The largest branch count `build` packs above its 2-bit outcome; a count past it packs as
/// 0, which a consumer reads as one copy and a run stopped by an overflow
pub const MULT_MAX: i64 = 0x3fff_ffff;

/// Where branch counts saturate, one past every count `build` packs: TLC never bounds a count
/// as it bounds integers, and two counts in `0..=MULT_CAP` multiply within an i64
pub const MULT_CAP: i64 = MULT_MAX + 1;

/// A slot's branch count, the product of its factors, as `build` packs it
#[derive(Clone, Debug, PartialEq)]
pub enum Mult {
    /// A count known at generation time, already 0 where it passes `MULT_MAX`
    Const(u32),
    /// A constant factor in `1..=MULT_MAX` and the runtime factors, i64 expressions that
    /// each hold a count the slot's guard keeps positive
    Runtime(u64, Vec<String>),
}

impl Mult {
    /// The count of factors `vs`, each a constant or runtime integer count
    pub fn of(vs: &[V]) -> R<Self> {
        let mut c: i64 = 1;
        let mut rt = Vec::new();
        for v in vs {
            match v {
                // a slot whose count is 0 builds nothing, so its guard drops it before here
                V::C(CV::Int(n)) if *n < 1 => {
                    return Err(format!("a branch count of {n} on a slot that builds"));
                }
                V::C(CV::Int(n)) => c = c.saturating_mul(*n).min(MULT_CAP),
                V::I(code) => rt.push(code.clone()),
                _ => return Err(format!("expected an integer branch count, got {v:?}")),
            }
        }
        let packed = |c: i64| u32::try_from(c).ok().filter(|_| c <= MULT_MAX).unwrap_or(0);
        Ok(match (c, rt.is_empty()) {
            (_, true) => Mult::Const(packed(c)),
            (MULT_CAP, false) => Mult::Const(0),
            (_, false) => Mult::Runtime(c as u64, rt),
        })
    }

    /// The expressions the count reads, which its statements must define
    pub fn roots(&self) -> &[String] {
        match self {
            Mult::Const(_) => &[],
            Mult::Runtime(_, rt) => rt,
        }
    }

    /// The statements that define `k: u32`, the packed count: each factor is capped at
    /// `MULT_CAP` before it multiplies, so the u64 product never wraps, and a product past
    /// `MULT_MAX` packs as 0
    pub fn define(&self, ind: &str) -> String {
        match self {
            Mult::Const(c) => format!("{ind}let k: u32 = {c}u32;\n"),
            Mult::Runtime(c, rt) => {
                let mut o = format!("{ind}let km0: u64 = {c}u64;\n");
                for (i, f) in rt.iter().enumerate() {
                    o.push_str(&format!(
                        "{ind}let km{}: u64 = (km{i} * (({f}) as u64).min({MULT_CAP}u64)).min({MULT_CAP}u64);\n",
                        i + 1
                    ));
                }
                o.push_str(&format!(
                    "{ind}let k: u32 = if km{n} > {MULT_MAX}u64 {{ 0u32 }} else {{ km{n} as u32 }};\n",
                    n = rt.len()
                ));
                o
            }
        }
    }
}

fn iv(v: &V) -> R<String> {
    match v {
        V::C(CV::Int(i)) => Ok(int_lit(*i)),
        V::I(c) => Ok(c.clone()),
        // TLC stops on a constant or Boolean that is no integer where it needs one, as in
        // `TRUE + 1`
        V::C(_) | V::B(_) => Err(eval_error(format!("expected an integer, got {v:?}"))),
        _ => Err(format!("expected an integer, got {v:?}")),
    }
}

/// An integer constant as an i64 literal that binds as tightly as a temp's name
///
/// Rust parses `-1i64.wrapping_add(v)` as `-(1i64.wrapping_add(v))`, so a negative literal
/// is parenthesized before it becomes a method's receiver
pub fn int_lit(i: i64) -> String {
    if i < 0 {
        format!("({i}i64)")
    } else {
        format!("{i}i64")
    }
}

/// TLC's `\div`, which rounds the quotient toward minus infinity for either sign of the
/// divisor; `None` for a zero divisor or an i64 overflow
fn div_floor(x: i64, y: i64) -> Option<i64> {
    let q = x.checked_div_euclid(y)?;
    // Euclid's remainder is never negative, so past a negative divisor it rounds q up
    Some(if y < 0 && x.rem_euclid(y) != 0 {
        q - 1
    } else {
        q
    })
}

pub fn is_const(v: &V) -> bool {
    matches!(v, V::C(_))
}

/// Folds an aggregate whose parts are all constant into a constant
fn norm(v: V) -> V {
    match v {
        V::Rec(fs) if fs.iter().all(|(_, v)| is_const(v)) => V::C(CV::rec(
            fs.into_iter()
                .map(|(k, v)| {
                    if let V::C(c) = v {
                        (k, c)
                    } else {
                        unreachable!()
                    }
                })
                .collect(),
        )),
        V::Fun(kv) if kv.iter().all(|(_, v)| is_const(v)) => V::C(CV::fun(
            kv.into_iter()
                .map(|(k, v)| {
                    if let V::C(c) = v {
                        (k, c)
                    } else {
                        unreachable!()
                    }
                })
                .collect(),
        )),
        V::Tup(xs) if xs.iter().all(is_const) => V::C(CV::Tup(
            xs.into_iter()
                .map(|v| if let V::C(c) = v { c } else { unreachable!() })
                .collect(),
        )),
        V::Elems(xs) if xs.iter().all(is_const) => V::C(CV::set(
            xs.into_iter()
                .map(|v| if let V::C(c) = v { c } else { unreachable!() })
                .collect(),
        )),
        v => v,
    }
}

thread_local! {
    /// Values a successor stored into an inferred universe that does not hold them, as
    /// (tag, value); the driver widens those universes and generates again
    pub static WIDEN: RefCell<Vec<(String, CV)>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// Values past an inferred universe's integer room (see `cv::IntRoom`) that widened it,
    /// by tag, with the encoding's slack. A finite set Next builds from other values widens
    /// past the room a step at a time, such as `{x + 100}` and then `{x + 200}`, while one
    /// built by arithmetic on its own members, such as a bag of tokens each passing on
    /// `tok.q + counter`, creeps on from its widest members by at most the slack each round.
    /// Both list a runtime integer's whole range, so the driver tells them apart by how far a
    /// round's values reach past the ones before: it holds a universe that creeps in
    /// `CREEP_ROUNDS` rounds, or that widened past its room for more than `PAST_ROOM_ROUNDS`
    /// rounds, to the room, dropping these values, and generates again. A value another
    /// universe had widened to hold before the round is a copy of what a variable may hold,
    /// as `dst' = src` stores a round after `src` widens, so it neither creeps nor is dropped
    pub static PAST_ROOM: RefCell<Vec<(String, CV, i64)>> = const { RefCell::new(Vec::new()) };
}

/// The rounds a universe may widen past its integer room before it is held there, for one
/// that steps further than the slack each round, which `PAST_ROOM` cannot tell from a finite
/// set Next builds from other values in a few steps
pub const PAST_ROOM_ROUNDS: usize = 4;

/// The rounds a universe may creep past its integer room before it is held there. Arithmetic
/// on its own members creeps every round, while a finite set Next builds from its own
/// members, as `s' = {IF 100 \in s THEN x + 101 ELSE x + 100}` does, creeps once and settles
pub const CREEP_ROUNDS: usize = 2;

thread_local! {
    /// How far successors were staged to reach past invariant integer bounds, by leaf; the
    /// driver widens those bounds and generates again (see `Ty::widen`)
    pub static REACH: RefCell<BTreeMap<Rc<str>, Reach>> = const { RefCell::new(BTreeMap::new()) };
}

/// What kind of value leaves the state encoding at an overflow site, which says what a
/// wider layout would have to hold
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Why {
    /// An integer past the range its encoding holds, which `--int-bits` sets where no
    /// invariant, TypeOK or CONSTRAINT bounds it
    Int,
    /// A sequence longer than its encoding holds, which `--seq-words` sets where no
    /// invariant, TypeOK or CONSTRAINT bounds its length
    SeqLen,
    /// A value no wider layout holds: one outside a finite universe, record shape or
    /// function domain, or an error TLC raises too
    Value,
    /// A sequence past the widest one the generator packs (`MAX_SEQ_BITS`), whatever the flags
    Limit,
    /// A sequence an Append cut short at the capacity a CONSTRAINT's cap gives it, read where
    /// TLC reads the longer value; `--seq-cap-room` gives it room for that element
    Cut,
}

impl Why {
    pub fn name(self) -> &'static str {
        match self {
            Why::Int => "int",
            Why::SeqLen => "seq_len",
            Why::Value => "value",
            Why::Limit => "limit",
            Why::Cut => "cut",
        }
    }
}

/// An overflow check's place in the site table (`SITES`), from 1: the model's `build`
/// leaves it in `t[0]` when the check fails, and 0 there is an evaluation error TLC raises
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SiteId(pub u32);

/// Where an overflow check is staged and why it fails
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Site {
    pub why: Why,
    /// The variable being stored, or the operator whose result leaves the encoding
    pub at: String,
    /// What the encoding holds there, such as `at most 36` or `at most 12 elements`
    pub detail: String,
}

thread_local! {
    /// The overflow sites one compile raised, in order, with the id each was given; the
    /// driver reads them out with the model the compile built
    pub static SITES: RefCell<(Vec<Site>, HashMap<Site, SiteId>)> =
        RefCell::new((Vec::new(), HashMap::new()));
}

thread_local! {
    /// The variable whose value is being stored into the state, which names the overflow
    /// sites its encoding raises; kept off `Cx` so the recursive staging frames stay small
    pub static STORE: RefCell<Option<Rc<str>>> = const { RefCell::new(None) };
}

thread_local! {
    /// How many `Tail`, `SubSeq` or `Head` arguments are being staged. There an `Append` or
    /// `\o` one past its operands' room may be trimmed back before it is stored, so it grows
    /// into a wider carrier; elsewhere its result keeps its carrier and is checked as TLC
    /// would check it stored, which needs no wider temporary (and no u128, which MSL lacks)
    static TRIM: Cell<u32> = const { Cell::new(0) };
}

/// Whether the expression being staged is an argument of an operator that trims a sequence
fn trimming() -> bool {
    TRIM.with(|t| t.get() > 0)
}

/// The variable an action assigns (`v' = e`) while `e` is staged
#[derive(Clone, Copy)]
struct Assigned {
    /// The most elements it holds, for a sequence variable: where it holds more than an
    /// Append's operand, the result grows into a carrier no wider than the variable's own
    cap: Option<usize>,
    /// Whether its values may hold a sequence (`Ty::holds_seq`): an Append past its operand's
    /// CONSTRAINT cap prunes the successor where its result may go into the successor, as
    /// TLC's CONSTRAINT prunes it, and is a value TLC reads at its full length where the
    /// variable cannot hold it, as in `x' = Len(Append(s, e))`; a guard's stays truncated,
    /// which the guard raises or refuses as it reads it
    holds_seq: bool,
}

thread_local! {
    /// The variable an action assigns while its value is staged, None outside an assignment
    static ASSIGNED: Cell<Option<Assigned>> = const { Cell::new(None) };
}

thread_local! {
    /// Whether an expression `Gen::ev` stages next is the value an action stores as is: the
    /// right side of `v' = e`, and from there an IF or CASE arm, a LET body or an operator's
    /// body. Anything else reads its value, as `Len(Append(s, x))` does
    static STORED: Cell<bool> = const { Cell::new(false) };
    /// Whether the node `Gen::ev` is staging is the value an action stores as is
    static HERE: Cell<bool> = const { Cell::new(false) };
}

/// Stages `f`, an expression whose value is the value of the node being staged, such as an
/// IF's arm, so it is stored as is where that node is
fn passing<T>(f: impl FnOnce() -> T) -> T {
    let was = STORED.with(|s| s.replace(HERE.with(Cell::get)));
    let r = f();
    STORED.with(|s| s.set(was));
    r
}

/// The kind of the check on an Append past its operand's CONSTRAINT cap: the successor is
/// pruned, as TLC's CONSTRAINT prunes it, only where the result is stored as is into a
/// variable that may hold a sequence. An assignment that reads the result otherwise, as
/// `x' = Len(Append(s, e))` or `s' = IF Len(Append(s, e)) > L THEN Tail(s) ELSE s` do, reads
/// it at its full length, which no CONSTRAINT prunes, so the run stops for --seq-cap-room's
/// room. A guard's stays truncated, which the guard raises or refuses as it reads it
fn truncation() -> Kind {
    match ASSIGNED.with(Cell::get) {
        Some(a) if !(a.holds_seq && HERE.with(Cell::get)) => cut(),
        _ => Kind::Truncated,
    }
}

/// Stages `f` as the value an action assigns to a variable of type `ty`
pub fn assigning<T>(ty: Option<&Ty>, f: impl FnOnce() -> T) -> T {
    let to = Assigned {
        cap: match ty {
            Some(Ty::Seq { cap: Some(cap), .. }) => Some(*cap),
            _ => None,
        },
        holds_seq: ty.is_none_or(Ty::holds_seq),
    };
    let was = ASSIGNED.with(|a| a.replace(Some(to)));
    let stored = STORED.with(|s| s.replace(true));
    let r = f();
    STORED.with(|s| s.set(stored));
    ASSIGNED.with(|a| a.set(was));
    r
}

/// The id of `site` in this compile's table, adding it the first time
pub fn site_id(site: Site) -> SiteId {
    SITES.with(|t| {
        let (list, ix) = &mut *t.borrow_mut();
        *ix.entry(site.clone()).or_insert_with(|| {
            list.push(site);
            SiteId(list.len() as u32)
        })
    })
}

/// Files a request to widen the invariant bounds of an integer leaf that a value in
/// `range` (None when unknown) is stored to and may cross, or to type again a leaf whose
/// lower bound Init's values gave and an explicit `--int-bits` may reopen, when the value
/// may fall below it
fn reach(range: Option<(i64, i64)>, lo: i64, hi: i64, lo_e: &Edge, hi_e: &Edge) {
    let file = |leaf: &Rc<str>, r: Reach| {
        REACH.with(|m| m.borrow_mut().entry(leaf.clone()).or_default().join(r));
    };
    if let Edge::Inferred { leaf, reopen: true } = lo_e
        && range.is_none_or(|(a, _)| a < lo)
    {
        let below = range.map_or(lo - 1, |(a, _)| a);
        WIDEN.with(|w| w.borrow_mut().push((leaf.to_string(), CV::Int(below))));
    }
    if let Edge::Invariant(leaf) = lo_e
        && range.is_none_or(|(a, _)| a < lo)
    {
        let below = range.map_or(Past::Unknown, |(a, _)| Past::To(a));
        file(
            leaf,
            Reach {
                below: Some(below),
                above: None,
            },
        );
    }
    if let Edge::Invariant(leaf) = hi_e
        && range.is_none_or(|(_, b)| b > hi)
    {
        let above = range.map_or(Past::Unknown, |(_, b)| Past::To(b));
        file(
            leaf,
            Reach {
                below: None,
                above: Some(above),
            },
        );
    }
}

thread_local! {
    /// Variables a successor stored a value into that no listing of a universe holds, each
    /// with why; the driver types them `Ty::Dyn` and generates again (see `dynv`)
    pub static DYN_WANT: RefCell<BTreeMap<String, String>> = const { RefCell::new(BTreeMap::new()) };
    /// Variables typed with a sparse set, which the driver holds as interned handles when
    /// the model fails to generate with them sparse
    pub static SPARSIFIED: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

/// Files a request to hold the variable `u` belongs to as interned handles, when `u` was
/// inferred for a variable and a value stored into it has no listing (`v`, for the reason)
fn want_dyn(u: &Univ, v: &V) {
    let Some(tag) = &u.tag else { return };
    let var: String = tag
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if var.is_empty() {
        return;
    }
    let what = match v {
        V::Rec(_) => "records whose fields have no small range",
        V::Tup(_) => "tuples whose elements have no small range",
        _ => "values with no small range",
    };
    DYN_WANT.with(|w| {
        w.borrow_mut()
            .entry(var)
            .or_insert_with(|| format!("Next stores {what} into it"));
    });
}

/// Files a request to widen `u` with `x`, when `u` was inferred and lacks it
pub fn want(u: &Univ, x: &CV) {
    if let Some(t) = &u.tag
        && !u.idx.contains_key(x)
    {
        WIDEN.with(|w| w.borrow_mut().push((t.clone(), x.clone())));
    }
}

/// Requests that a variable typed from Init's tuples of one length, laid out as `kv`, be
/// typed as a sequence, for a sequence of a runtime length Next stores into it. Only a layout
/// `Ty::infer` gave, on keys `1..n`, is widened; any other stays a refusal
fn widen_to_seq(kv: &[(CV, Lay)]) {
    let tuple = kv
        .iter()
        .enumerate()
        .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1));
    let Some((_, Lay::Leaf(_, t))) = kv.first() else {
        return;
    };
    let Some(path) = t.inferred_path().and_then(|p| p.strip_suffix("[_]")) else {
        return;
    };
    if tuple {
        want(
            &Univ::tagged(vec![], format!("{path}{}", crate::ty::SEQ_TAG)),
            &CV::Bool(true),
        );
    }
}

/// The path `Ty::infer` typed a record laid out as `fs` under, as `Ty::rec_path` reads it
fn lay_rec_path(fs: &[(String, Lay)]) -> Option<String> {
    fs.iter().find_map(|(n, l)| {
        let p = match l {
            Lay::Leaf(_, t) => t.inferred_path()?.to_string(),
            Lay::Rec(inner) => lay_rec_path(inner)?,
            _ => return None,
        };
        p.strip_suffix(&format!(".{n}")).map(str::to_string)
    })
}

/// The key `Gen::card_bounds` files a runtime bitset under: the codes of its words, which
/// decide how many members it holds wherever they are evaluated
fn set_key(ws: &[(String, u64)]) -> String {
    ws.iter()
        .map(|(c, m)| format!("{c}&{m:#x}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The tag under which a stored value whose shape an inferred type at `path` lacks is filed
/// (`WIDEN`), so `Ty::infer` types that path from Init's values and those shapes together
pub fn shape_tag(path: &str) -> String {
    format!("{path}#shape")
}

impl Gen<'_> {
    /// Files the shape of each part of `v`, stored into the type `t` that `Ty::infer` gave the
    /// variable `path`, whose domain differs from the type's: a tuple of another length or a
    /// record with other fields, which Init's values did not show
    pub fn want_shape(&self, path: &str, t: &Ty, v: &V) {
        let (keys, sub): (Vec<CV>, Vec<(String, &Ty)>) = match t {
            Ty::Rec(fs) => (
                fs.iter().map(|(n, _)| CV::Str(n.clone())).collect(),
                fs.iter()
                    .map(|(n, ft)| (format!("{path}.{n}"), ft))
                    .collect(),
            ),
            Ty::Fun(kv) => (
                kv.iter().map(|(k, _)| k.clone()).collect(),
                kv.iter()
                    .map(|(_, ft)| (format!("{path}[_]"), ft))
                    .collect(),
            ),
            Ty::Seq { elem, .. } => {
                if let Some(g) = graph(v) {
                    for (_, x) in &g {
                        self.want_shape(&format!("{path}[_]"), elem, x);
                    }
                }
                return;
            }
            _ => return,
        };
        // a sequence held at runtime stored where Init gave a tuple of one length: the empty
        // tuple stands for the lengths it may take, so the next round types a sequence
        if matches!(t, Ty::Fun(_)) && matches!(v, V::Seq(..)) {
            WIDEN.with(|w| w.borrow_mut().push((shape_tag(path), CV::Tup(vec![]))));
            return;
        }
        let Some(g) = graph(v) else { return };
        if !g.iter().map(|(k, _)| k).eq(keys.iter()) {
            if let Some(c) = shape(self, v) {
                WIDEN.with(|w| w.borrow_mut().push((shape_tag(path), c)));
            }
            return;
        }
        for ((_, x), (p, ft)) in g.iter().zip(sub) {
            self.want_shape(&p, ft, x);
        }
    }
}

/// Files a request to widen `u` with `x`, one of the values a runtime value may take, when
/// its integers lie in `u`'s room. Listing a runtime integer's whole range would widen a
/// universe built by arithmetic on its own members, such as a bag of tokens each passing on
/// `tok.q + counter`, a little further every round, so it would never settle. A value past
/// the room still widens the universe, filed in `PAST_ROOM`, until the driver holds it to its
/// room, and past a held room, as past an integer leaf's encoding, storing the value stops
/// the run as an overflow
pub fn want_listed(u: &Univ, x: &CV) {
    let (Some(room), Some((a, b)), Some(t)) = (u.room, x.int_extent(), &u.tag) else {
        want(u, x);
        return;
    };
    if (room.span.0 <= a && b <= room.span.1) || u.idx.contains_key(x) {
        want(u, x);
    } else if room.open {
        PAST_ROOM.with(|p| p.borrow_mut().push((t.clone(), x.clone(), room.slack)));
        want(u, x);
    }
}

/// One constant of the same shape as a runtime value, to infer its type from: the least
/// value a runtime integer can take (or zero when unbounded), and the first of an enum
fn shape(g: &Gen, v: &V) -> Option<CV> {
    Some(match v {
        V::C(c) => c.clone(),
        V::I(_) => CV::Int(g.irange(v).map_or(0, |(lo, _)| lo)),
        V::B(_) => CV::Bool(false),
        V::E(u, _) => u.list.first()?.clone(),
        V::Rec(fs) => CV::rec(
            fs.iter()
                .map(|(k, f)| Some((k.clone(), shape(g, f)?)))
                .collect::<Option<_>>()?,
        ),
        V::Tup(xs) => CV::Tup(xs.iter().map(|x| shape(g, x)).collect::<Option<_>>()?),
        V::Fun(kv) => CV::fun(
            kv.iter()
                .map(|(k, x)| Some((k.clone(), shape(g, x)?)))
                .collect::<Option<_>>()?,
        ),
        _ => return None,
    })
}

/// The non-negative greatest common divisor, 0 only for gcd(0, 0)
/// Whether every value `v` can take is a set
fn surely_set(v: &V) -> bool {
    match v {
        V::C(c) => matches!(c, CV::Set(_) | CV::Sym(_)),
        V::Set(..) | V::Elems(_) | V::X(_) | V::Sparse(..) => true,
        V::E(u, _) => u.list.iter().all(|c| matches!(c, CV::Set(_) | CV::Sym(_))),
        V::I(_)
        | V::B(_)
        | V::Rec(_)
        | V::Fun(_)
        | V::Tup(_)
        | V::Seq(..)
        | V::Var(..)
        | V::Map { .. }
        | V::H(_)
        | V::RtFun(..) => false,
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The most values `possible` lists for one runtime value
const MAX_POSSIBLE: usize = 4096;

/// The index in `u` of the first of `vals` where they lie there in one run, in their order
fn run_start(u: &Univ, vals: &[CV]) -> Option<usize> {
    let base = *u.idx.get(vals.first()?)?;
    vals.iter()
        .enumerate()
        .all(|(i, x)| u.idx.get(x) == Some(&(base + i)))
        .then_some(base)
}

/// Every constant a runtime value can take, when that is small and known: enums, Booleans,
/// integers with known bounds, records or tuples of them, and every subset of the elements a
/// runtime bitset may hold
fn possible(g: &Gen, v: &V) -> Option<Vec<CV>> {
    const MAX: usize = MAX_POSSIBLE;
    Some(match v {
        V::C(c) => vec![c.clone()],
        V::I(_) => {
            let (lo, hi) = g.irange(v)?;
            if hi - lo >= MAX as i64 {
                return None;
            }
            (lo..=hi).map(CV::Int).collect()
        }
        V::E(u, _) => u.list.clone(),
        V::B(_) => vec![CV::Bool(false), CV::Bool(true)],
        V::Rec(fs) => {
            let mut acc: Vec<Vec<(String, CV)>> = vec![vec![]];
            for (k, f) in fs {
                let ps = possible(g, f)?;
                if acc.len() * ps.len() > MAX {
                    return None;
                }
                acc = acc
                    .into_iter()
                    .flat_map(|a| {
                        ps.iter()
                            .map(move |p| [a.clone(), vec![(k.clone(), p.clone())]].concat())
                    })
                    .collect();
            }
            acc.into_iter().map(CV::rec).collect()
        }
        V::Fun(kv) => {
            let mut acc: Vec<Vec<(CV, CV)>> = vec![vec![]];
            for (k, f) in kv {
                let ps = possible(g, f)?;
                if acc.len() * ps.len() > MAX {
                    return None;
                }
                acc = acc
                    .into_iter()
                    .flat_map(|a| {
                        ps.iter()
                            .map(move |p| [a.clone(), vec![(k.clone(), p.clone())]].concat())
                    })
                    .collect();
            }
            acc.into_iter().map(CV::fun).collect()
        }
        V::Tup(xs) => {
            let mut acc: Vec<Vec<CV>> = vec![vec![]];
            for x in xs {
                let ps = possible(g, x)?;
                if acc.len() * ps.len() > MAX {
                    return None;
                }
                acc = acc
                    .into_iter()
                    .flat_map(|a| {
                        ps.iter()
                            .map(move |p| [a.clone(), vec![p.clone()]].concat())
                    })
                    .collect();
            }
            acc.into_iter().map(CV::Tup).collect()
        }
        // each shape's values: a model value the record may be instead, or the records of
        // a field set
        V::Var(u, _, fs) => {
            let mut out = Vec::new();
            for sh in &u.list {
                if crate::ty::is_atom_shape(sh) {
                    out.push(sh.clone());
                    continue;
                }
                let names = sh.elems().ok()?;
                let view: Vec<(String, V)> = fs
                    .iter()
                    .filter(|(n, _)| names.contains(&CV::Str(n.clone())))
                    .cloned()
                    .collect();
                out.extend(possible(g, &V::Rec(view))?);
                if out.len() > MAX {
                    return None;
                }
            }
            out
        }
        V::Set(u, ws) => {
            // every subset of the elements the bitset may hold
            let may: Vec<&CV> = u
                .list
                .iter()
                .enumerate()
                .filter(|(i, _)| ws[i / 64].1 >> (i % 64) & 1 != 0)
                .map(|(_, x)| x)
                .collect();
            if 1usize.checked_shl(may.len() as u32)? > MAX {
                return None;
            }
            (0..1usize << may.len())
                .map(|m| {
                    CV::set(
                        may.iter()
                            .enumerate()
                            .filter(|(i, _)| m >> i & 1 != 0)
                            .map(|(_, x)| (*x).clone())
                            .collect(),
                    )
                })
                .collect()
        }
        _ => return None,
    })
}

/// A set's members with the condition each is present under, for a listed constant, a set
/// literal or a guarded runtime set; None for any other set
fn guarded_members(v: &V) -> Option<Vec<(V, V)>> {
    let t = || V::C(CV::Bool(true));
    match v {
        V::C(c) => Some(
            c.elems()
                .ok()?
                .into_iter()
                .map(|x| (V::C(x), t()))
                .collect(),
        ),
        V::Elems(xs) => Some(xs.iter().map(|x| (x.clone(), t())).collect()),
        V::X(sx) => match &**sx {
            SetX::Guarded(ms) => Some(ms.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// The graph of a function-like value, constants lifted
fn graph(v: &V) -> Option<Vec<(CV, V)>> {
    match v {
        V::C(c) => c
            .graph()
            .map(|g| g.into_iter().map(|(k, v)| (k, V::C(v))).collect()),
        V::Fun(kv) => Some(kv.clone()),
        V::Rec(fs) => Some(
            fs.iter()
                .map(|(k, v)| (CV::Str(k.clone()), v.clone()))
                .collect(),
        ),
        V::Tup(xs) => Some(
            xs.iter()
                .enumerate()
                .map(|(i, v)| (CV::Int(i as i64 + 1), v.clone()))
                .collect(),
        ),
        _ => None,
    }
}

/// The fields of `v` by name when it is a record: a record, or a function whose nonempty
/// domain is all strings, which TLC holds to be the same value
fn rec_fields(v: &V) -> Option<Vec<(String, V)>> {
    if let V::Rec(fs) = v {
        return Some(fs.clone());
    }
    let mut fs = graph(v)?
        .into_iter()
        .map(|(k, v)| match k {
            CV::Str(s) => Some((s, v)),
            _ => None,
        })
        .collect::<Option<Vec<(String, V)>>>()?;
    if fs.is_empty() {
        return None;
    }
    fs.sort_by(|a, b| a.0.cmp(&b.0));
    Some(fs)
}

/// The graph of `v` when its domain is 1..n, so it is a sequence
fn seq_graph(v: &V) -> Option<Vec<(CV, V)>> {
    let g = graph(v)?;
    g.iter()
        .enumerate()
        .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1))
        .then_some(g)
}

/// A function-like value of the same kind as `like`, from a graph. A tuple stays one, as
/// TLC keeps the interval a tuple's domain is, while a constant on 1..n becomes a function
fn regraph(like: &V, g: Vec<(CV, V)>) -> V {
    let out = match like {
        V::Rec(_) | V::C(CV::Rec(_)) => V::Rec(
            g.into_iter()
                .map(|(k, v)| {
                    (
                        if let CV::Str(s) = k {
                            s
                        } else {
                            unreachable!()
                        },
                        v,
                    )
                })
                .collect(),
        ),
        // a constant on 1..n may be a function TLC built on a set rather than an interval
        V::Tup(_) => V::Tup(g.into_iter().map(|(_, v)| v).collect()),
        _ => V::Fun(g),
    };
    norm(out)
}

/// The field set of a record-like value and its fields: a constant set of names for a record
/// or a function on strings, or a runtime index into the field sets of a variant record
/// Requests that a function leaf `t` inferred from Init's values, into which a successor
/// stores `v`, which may be a value of another kind such as `NULL`, be typed again as an
/// enum of every value it holds (`Ty::infer`)
fn widen_kind(t: &Ty, v: &V) {
    let path = match t {
        Ty::Map { keys, .. } => map_path(keys),
        Ty::Fun(kv) => kv
            .first()
            .and_then(|(_, e)| e.inferred_path())
            .and_then(|t| t.strip_suffix("[_]")),
        _ => None,
    };
    if let Some(path) = path {
        widen_leaf(path, v);
    }
}

/// The path `Ty::infer` typed a map leaf under, read off its keys' universe
fn map_path(keys: &Univ) -> Option<&str> {
    keys.tag.as_deref().and_then(|t| t.strip_suffix("[dom]"))
}

/// Files each value `v` may be that is no function, for the leaf at `path` to hold
fn widen_leaf(path: &str, v: &V) {
    let others: Vec<&CV> = match v {
        V::C(x) => vec![x],
        V::Var(u, ..) => u
            .list
            .iter()
            .filter(|sh| crate::ty::is_atom_shape(sh))
            .collect(),
        V::E(u, _) => u.list.iter().collect(),
        _ => vec![],
    };
    for x in others.into_iter().filter(|x| x.graph().is_none()) {
        WIDEN.with(|w| w.borrow_mut().push((path.to_string(), x.clone())));
    }
}

fn rec_parts(v: &V) -> Option<(V, Vec<(String, V)>)> {
    if let V::Var(u, c, fs) = v {
        return Some((V::E(u.clone(), c.clone()), fs.clone()));
    }
    // an untyped model value a variant record may hold instead, such as `NULL`: its own
    // shape, with no fields
    if let V::C(x @ CV::Model(m)) = v
        && model_type(m).is_none()
    {
        return Some((V::C(x.clone()), vec![]));
    }
    if !matches!(v, V::Rec(_) | V::Fun(_) | V::C(CV::Rec(_) | CV::Fun(_))) {
        return None;
    }
    let mut fs = Vec::new();
    for (k, x) in graph(v)? {
        let CV::Str(n) = k else {
            return None;
        };
        fs.push((n, x));
    }
    fs.sort_by(|a, b| a.0.cmp(&b.0));
    let names = CV::set(fs.iter().map(|(n, _)| CV::Str(n.clone())).collect());
    Some((V::C(names), fs))
}

/// The class of values TLC can order `c` among when it normalizes a set: Booleans, integers,
/// strings, functions (records and tuples among them), sets, and each type of typed model
/// value; none for an untyped model value, which TLC orders before any other value
fn cv_kind(c: &CV) -> Option<u8> {
    match c {
        CV::Bool(_) => Some(0),
        CV::Int(_) => Some(1),
        CV::Str(_) => Some(2),
        CV::Tup(_) | CV::Rec(_) | CV::Fun(_) => Some(3),
        CV::Set(_) | CV::Sym(_) => Some(4),
        CV::Model(m) => model_type(m).map(|t| 5u8.saturating_add(t as u8)),
    }
}

/// What TLC compares a value by when it normalizes a set holding it: values whose shapes
/// unify compare without error. A function's shape is its domain's and each argument's
/// value's, since TLC compares two functions' domains, then their values argument by argument
#[derive(Clone, PartialEq)]
enum SortShape {
    /// an untyped model value or an empty collection, which compares with anything
    Any,
    Bool,
    Int,
    Str,
    /// a typed model value, by its type
    Model(char),
    Set(Box<SortShape>),
    Fun(Box<SortShape>, BTreeMap<CV, SortShape>),
    /// values TLC may fail to compare
    Bad,
}

impl SortShape {
    fn of(c: &CV) -> SortShape {
        let fun = |dom: SortShape, kv: BTreeMap<CV, SortShape>| SortShape::Fun(Box::new(dom), kv);
        match c {
            CV::Bool(_) => SortShape::Bool,
            CV::Int(_) => SortShape::Int,
            CV::Str(_) => SortShape::Str,
            CV::Model(m) => model_type(m).map_or(SortShape::Any, SortShape::Model),
            CV::Tup(xs) => fun(
                if xs.is_empty() {
                    SortShape::Any
                } else {
                    SortShape::Int
                },
                (1..)
                    .zip(xs)
                    .map(|(i, x)| (CV::Int(i), SortShape::of(x)))
                    .collect(),
            ),
            CV::Rec(fs) => fun(
                if fs.is_empty() {
                    SortShape::Any
                } else {
                    SortShape::Str
                },
                fs.iter()
                    .map(|(n, x)| (CV::Str(n.clone()), SortShape::of(x)))
                    .collect(),
            ),
            CV::Fun(kv) => fun(
                SortShape::all(kv.iter().map(|(k, _)| k)),
                kv.iter()
                    .map(|(k, x)| (k.clone(), SortShape::of(x)))
                    .collect(),
            ),
            CV::Set(xs) => SortShape::Set(Box::new(SortShape::all(xs.iter()))),
            CV::Sym(_) => match (c.finite(), c.elems()) {
                (Ok(true), Ok(xs)) => SortShape::of(&CV::Set(xs)),
                _ => SortShape::Bad,
            },
        }
    }

    /// The shape of values that compare with every one of `xs`
    fn all<'c>(xs: impl Iterator<Item = &'c CV>) -> SortShape {
        xs.fold(SortShape::Any, |a, x| a.unify(SortShape::of(x)))
    }

    fn unify(self, o: SortShape) -> SortShape {
        match (self, o) {
            (SortShape::Any, x) | (x, SortShape::Any) => x,
            (SortShape::Set(a), SortShape::Set(b)) => SortShape::Set(Box::new(a.unify(*b))),
            (SortShape::Fun(d1, mut m1), SortShape::Fun(d2, m2)) => {
                for (k, x) in m2 {
                    let y = match m1.remove(&k) {
                        Some(y) => y.unify(x),
                        None => x,
                    };
                    m1.insert(k, y);
                }
                SortShape::Fun(Box::new(d1.unify(*d2)), m1)
            }
            (a, b) if a == b && a != SortShape::Bad => a,
            _ => SortShape::Bad,
        }
    }

    fn bad(&self) -> bool {
        match self {
            SortShape::Bad => true,
            SortShape::Set(x) => x.bad(),
            SortShape::Fun(d, m) => d.bad() || m.values().any(SortShape::bad),
            _ => false,
        }
    }
}

/// Whether two of the known classes differ
fn mixed(ks: impl Iterator<Item = Option<u8>>) -> bool {
    let mut seen = None;
    for k in ks.flatten() {
        match seen {
            None => seen = Some(k),
            Some(s) if s != k => return true,
            _ => {}
        }
    }
    false
}

/// A value's kind, as TLC's equality tells kinds apart: tuples, records and functions are all
/// functions to it, and a model value is typed by `model_type`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Top {
    Int,
    Bool,
    Str,
    Model(Option<char>),
    Fcn,
    Set,
    /// TLC's `Any`, which compares with no value but a model value
    Any,
}

fn top_cv(c: &CV) -> Top {
    match c {
        CV::Int(_) => Top::Int,
        CV::Bool(_) => Top::Bool,
        CV::Str(_) => Top::Str,
        CV::Model(m) => Top::Model(model_type(m)),
        CV::Tup(_) | CV::Rec(_) | CV::Fun(_) => Top::Fcn,
        CV::Sym(s) if matches!(**s, crate::cv::Sym::Any) => Top::Any,
        CV::Set(_) | CV::Sym(_) => Top::Set,
    }
}

/// The kind of `v`; None for an index into a universe whose members differ in kind, or into
/// an empty one
fn top(v: &V) -> Option<Top> {
    Some(match v {
        V::C(c) => top_cv(c),
        V::I(_) => Top::Int,
        V::B(_) => Top::Bool,
        V::E(u, _) => {
            let mut ks = u.list.iter().map(top_cv);
            let first = ks.next()?;
            if !ks.all(|k| k == first) {
                return None;
            }
            first
        }
        // a variant record that may be a model value instead has no one kind
        V::Var(u, ..) if u.list.iter().any(crate::ty::is_atom_shape) => return None,
        V::Rec(_)
        | V::Fun(_)
        | V::Tup(_)
        | V::Seq(..)
        | V::Var(..)
        | V::Map { .. }
        | V::RtFun(..) => Top::Fcn,
        V::Set(..) | V::Elems(_) | V::X(_) | V::Sparse(..) => Top::Set,
        V::H(_) => return None,
    })
}

/// TLA+'s `a = b` as TLC evaluates it, which is equal, unequal, or an evaluation error
#[derive(Clone, Debug)]
struct Tri {
    /// Whether the two are equal, false wherever `err` holds
    eq: V,
    /// Whether TLC stops on comparing the two
    err: V,
}

impl Tri {
    fn val(eq: V) -> Self {
        Tri {
            eq,
            err: V::C(CV::Bool(false)),
        }
    }

    fn stop() -> Self {
        Tri {
            eq: V::C(CV::Bool(false)),
            err: V::C(CV::Bool(true)),
        }
    }
}

/// Whether both sides of a comparison have a member, and its two values
type Member = (V, V, V);

/// Two records' field sets and fields
type VarSides = ((V, Vec<(String, V)>), (V, Vec<(String, V)>));

/// What TLC's `=` makes of two values that it does not compare by value
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clash {
    /// an untyped model value is unequal to any value of another kind
    Unequal,
    /// TLC stops on comparing any other two kinds, or two differently typed model values
    Error,
}

fn clash(a: Top, b: Top) -> Option<Clash> {
    match (a, b) {
        // `Any = m` is false for any model value, where `a_X = Any` stops on a typed one,
        // and Any stops on itself
        (Top::Any, Top::Model(_)) => Some(Clash::Unequal),
        (Top::Any, _) | (_, Top::Any) => Some(Clash::Error),
        (Top::Model(None), Top::Model(_)) | (Top::Model(_), Top::Model(None)) => None,
        (Top::Model(Some(x)), Top::Model(Some(y))) => (x != y).then_some(Clash::Error),
        (Top::Model(None), _) | (_, Top::Model(None)) => Some(Clash::Unequal),
        (x, y) => (x != y).then_some(Clash::Error),
    }
}

/// The evaluation error TLC raises comparing `a` with `b`
fn clash_error(a: &V, b: &V) -> String {
    // TLC's AnyValue raises its own message, naming the value it was compared with
    let any = |v: &V| matches!(v, V::C(c) if c.is_any());
    if any(a) || any(b) {
        let other = if any(a) { b } else { a };
        let other = match other {
            V::C(c) if c.is_any() => "ANY".to_string(),
            V::C(c) => c.to_string(),
            v => format!("{v:?}"),
        };
        return eval_error(format!("Attempted to compare ANY with the value\n{other}"));
    }
    eval_error(format!(
        "cannot compare {a:?} and {b:?}, which TLC stops on"
    ))
}

/// The order TLC sorts values in (`compareTo`), which is the order it compares a set's
/// elements and a record's or function's members in. TLC orders strings and model values,
/// and so field names, by when it first interned each: a cfg's string and model values,
/// then the names `warpspec_syntax::tlc_interned_names` lists for the spec, then the
/// strings the constants make, as TLC interns each string value it makes
#[derive(Clone, Debug, Default)]
pub struct TlcOrder {
    /// The names TLC reads before evaluating anything, by when it read each
    read: HashMap<String, usize>,
    /// The strings evaluating the constants made that TLC had not read, by when each was
    /// made; shared by every clone, as the generator and its builtins evaluate together
    made: Rc<RefCell<HashMap<String, usize>>>,
}

impl TlcOrder {
    /// The order of `names`, each ranked by its first occurrence
    pub fn new(names: impl IntoIterator<Item = String>) -> Self {
        let mut read = HashMap::new();
        for n in names {
            let next = read.len();
            read.entry(n).or_insert(next);
        }
        TlcOrder {
            read,
            made: Rc::default(),
        }
    }

    /// When TLC interned `name`: among the names it read, or after them all among the
    /// strings the constants made, if either
    pub fn rank(&self, name: &str) -> Option<usize> {
        self.read.get(name).copied().or_else(|| {
            let made = self.made.borrow();
            made.get(name).map(|m| self.read.len() + m)
        })
    }

    /// Notes string `s`, which evaluating the constants made, as TLC interns it then
    pub fn intern(&self, s: &str) {
        if !self.read.contains_key(s) {
            let mut made = self.made.borrow_mut();
            let next = made.len();
            made.entry(s.to_string()).or_insert(next);
        }
    }

    /// The positions of record field `names` in TLC's order: the names TLC interned before
    /// its search by when it interned each, then one name the spec computed during it,
    /// which TLC interns after them all; None for two or more computed names, which TLC
    /// orders by when it first made each. Names TLC's Java interns itself are not in the
    /// table, so only a record the spec built may be ordered this way
    pub fn fields(&self, names: &[&str]) -> Option<Vec<usize>> {
        let (mut known, late): (Vec<usize>, Vec<usize>) =
            (0..names.len()).partition(|&i| self.rank(names[i]).is_some());
        if late.len() > 1 {
            return None;
        }
        known.sort_by_key(|&i| self.rank(names[i]));
        known.extend(late);
        Some(known)
    }

    /// The ranked names, first ranked first, which a model's interned arena orders its
    /// strings and model values by (`warpspec_intern::NameOrder`)
    pub fn names(&self) -> Vec<&str> {
        let mut ns: Vec<(&str, usize)> = self.read.iter().map(|(n, &r)| (n.as_str(), r)).collect();
        ns.sort_by_key(|&(_, r)| r);
        ns.into_iter().map(|(n, _)| n).collect()
    }

    /// TLC's order on values of one kind (`compareTo`), extended to a total order by
    /// ordering values TLC cannot compare by their kinds; None where it reaches a string or
    /// model value whose interning is not known
    fn cmp(&self, x: &CV, y: &CV) -> Option<Ordering> {
        let rank = |s: &String| self.rank(s);
        Some(match (x, y) {
            (CV::Int(a), CV::Int(b)) => a.cmp(b),
            (CV::Bool(a), CV::Bool(b)) => a.cmp(b),
            (CV::Str(a), CV::Str(b)) | (CV::Model(a), CV::Model(b)) if a == b => Ordering::Equal,
            (CV::Str(a), CV::Str(b)) | (CV::Model(a), CV::Model(b)) => rank(a)?.cmp(&rank(b)?),
            // by size, then the elements in order
            (CV::Set(a), CV::Set(b)) => match a.len().cmp(&b.len()) {
                Ordering::Equal => self.cmp_list(&self.sort(a)?, &self.sort(b)?)?,
                o => o,
            },
            (CV::Tup(a), CV::Tup(b)) => match a.len().cmp(&b.len()) {
                Ordering::Equal => self.cmp_list(a, b)?,
                o => o,
            },
            // by domain size, then the domains in order, then the values
            (CV::Tup(_) | CV::Rec(_) | CV::Fun(_), CV::Tup(_) | CV::Rec(_) | CV::Fun(_)) => {
                let (g, h) = (x.graph().unwrap(), y.graph().unwrap());
                match g.len().cmp(&h.len()) {
                    Ordering::Equal => {
                        let (g, h) = (self.sort_graph(g)?, self.sort_graph(h)?);
                        let (gk, hk): (Vec<CV>, Vec<CV>) = (
                            g.iter().map(|p| p.0.clone()).collect(),
                            h.iter().map(|p| p.0.clone()).collect(),
                        );
                        match self.cmp_list(&gk, &hk)? {
                            Ordering::Equal => {
                                let gv: Vec<CV> = g.into_iter().map(|p| p.1).collect();
                                let hv: Vec<CV> = h.into_iter().map(|p| p.1).collect();
                                self.cmp_list(&gv, &hv)?
                            }
                            o => o,
                        }
                    }
                    o => o,
                }
            }
            _ if x.kind() != y.kind() => x.kind().cmp(&y.kind()),
            _ => x.cmp(y),
        })
    }

    /// Two lists compared element by element
    fn cmp_list(&self, a: &[CV], b: &[CV]) -> Option<Ordering> {
        for (x, y) in a.iter().zip(b) {
            match self.cmp(x, y)? {
                Ordering::Equal => {}
                o => return Some(o),
            }
        }
        Some(a.len().cmp(&b.len()))
    }

    /// `xs` in TLC's order, when it is known
    pub(crate) fn sort(&self, xs: &[CV]) -> Option<Vec<CV>> {
        let order = self.members(&xs.iter().collect::<Vec<_>>())?;
        Some(order.into_iter().map(|i| xs[i].clone()).collect())
    }

    /// A function's graph in TLC's order of its domain, when it is known
    pub(crate) fn sort_graph(&self, g: Vec<(CV, CV)>) -> Option<Vec<(CV, CV)>> {
        let order = self.members(&g.iter().map(|p| &p.0).collect::<Vec<_>>())?;
        let mut g: Vec<Option<(CV, CV)>> = g.into_iter().map(Some).collect();
        Some(order.into_iter().map(|i| g[i].take().unwrap()).collect())
    }

    /// The positions of `keys` in TLC's order, which is the order it compares a set's
    /// elements and a function's or record's members in, or None where it is not known
    pub(crate) fn members(&self, keys: &[&CV]) -> Option<Vec<usize>> {
        let known = Cell::new(true);
        let mut ix: Vec<usize> = (0..keys.len()).collect();
        ix.sort_by(|&i, &j| {
            self.cmp(keys[i], keys[j])
                .unwrap_or_else(|| {
                    known.set(false);
                    Ordering::Equal
                })
                .then_with(|| keys[i].cmp(keys[j]))
        });
        known.get().then_some(ix)
    }
}

/// What decides whether TLC stops on comparing two constants without looking at their
/// values: their kinds, and an aggregate's keys and its members' signatures in TLC's order
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Sig {
    Int,
    Bool,
    Str,
    Model(Option<char>),
    /// a set's elements, in TLC's order
    Set(Vec<Sig>),
    /// a function's, tuple's or record's keys and values
    Fcn(Vec<(CV, Sig)>),
    /// a set with no listing
    Other,
}

fn sig(c: &CV, ord: &TlcOrder) -> Sig {
    match c {
        CV::Int(_) => Sig::Int,
        CV::Bool(_) => Sig::Bool,
        CV::Str(_) => Sig::Str,
        CV::Model(m) => Sig::Model(model_type(m)),
        // in an order not known here, the elements as listed: their kinds still decide
        CV::Set(xs) => Sig::Set(
            ord.sort(xs)
                .unwrap_or_else(|| xs.clone())
                .iter()
                .map(|x| sig(x, ord))
                .collect(),
        ),
        CV::Sym(_) => Sig::Other,
        _ => match c.graph() {
            Some(g) => Sig::Fcn(g.into_iter().map(|(k, v)| (k, sig(&v, ord))).collect()),
            None => Sig::Other,
        },
    }
}

fn sig_top(s: &Sig) -> Option<Top> {
    Some(match s {
        Sig::Int => Top::Int,
        Sig::Bool => Top::Bool,
        Sig::Str => Top::Str,
        Sig::Model(m) => Top::Model(*m),
        Sig::Set(_) => Top::Set,
        Sig::Fcn(_) => Top::Fcn,
        Sig::Other => return None,
    })
}

/// Whether TLC stops on comparing two values of given signatures
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stops {
    Always,
    Never,
    /// on some values of those signatures and not others
    Depends,
}

/// Whether TLC stops on comparing values of signatures `a` and `b`, and whether two such
/// values may be equal
fn sig_stops(a: &Sig, b: &Sig, ord: &TlcOrder) -> (Stops, bool) {
    match (sig_top(a), sig_top(b)) {
        (Some(x), Some(y)) => match clash(x, y) {
            Some(Clash::Error) => return (Stops::Always, false),
            Some(Clash::Unequal) => return (Stops::Never, false),
            None => {}
        },
        _ => return (Stops::Depends, true),
    }
    match (a, b) {
        // TLC sorts both sets before it compares their sizes or elements
        (Sig::Set(xs), Sig::Set(ys)) => {
            let sorting = match (unsortable(xs, ord), unsortable(ys, ord)) {
                (Stops::Always, _) | (_, Stops::Always) => return (Stops::Always, false),
                (Stops::Depends, _) | (_, Stops::Depends) => Stops::Depends,
                _ => Stops::Never,
            };
            let (s, eq) = if xs.len() != ys.len() {
                (Stops::Never, false)
            } else {
                in_order(xs.iter().zip(ys), ord)
            };
            match (s, sorting) {
                (Stops::Never, Stops::Depends) => (Stops::Depends, eq),
                _ => (s, eq),
            }
        }
        (Sig::Fcn(g), Sig::Fcn(h)) => {
            let keys: Vec<&CV> = g.iter().map(|(k, _)| k).collect();
            let other: Vec<&CV> = h.iter().map(|(k, _)| k).collect();
            if keys != other {
                let s =
                    if domains_stop(&keys, Shape::of_keys(&keys), &other, Shape::of_keys(&other)) {
                        Stops::Always
                    } else {
                        Stops::Never
                    };
                return (s, false);
            }
            match ord.members(&keys) {
                Some(order) => in_order(order.into_iter().map(|i| (&g[i].1, &h[i].1)), ord),
                // in an unknown order, TLC may reach any member first
                None => {
                    let each: Vec<(Stops, bool)> = g
                        .iter()
                        .zip(h)
                        .map(|((_, x), (_, y))| sig_stops(x, y, ord))
                        .collect();
                    let eq = each.iter().all(|(_, e)| *e);
                    let s = if each.iter().any(|(s, _)| *s == Stops::Always) {
                        Stops::Always
                    } else if each.iter().any(|(s, _)| *s == Stops::Depends) {
                        Stops::Depends
                    } else {
                        Stops::Never
                    };
                    (s, eq)
                }
            }
        }
        // values of one kind TLC compares by value
        _ => (Stops::Never, true),
    }
}

/// How TLC holds a function, which decides how it compares two domains: a record (`[a |-> 1]`)
/// and a tuple (`<<1>>`) each have their own form, while `"a" :> 1` and `2 :> 1` are plain
/// functions. Constants are one form here whatever made them, so a constant on strings is
/// taken as a record and one on 1..n as a tuple
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Record,
    Tuple,
    Function,
}

impl Shape {
    fn of_cv(c: &CV) -> Self {
        match c {
            CV::Rec(fs) if !fs.is_empty() => Shape::Record,
            CV::Tup(_) => Shape::Tuple,
            _ => Shape::Function,
        }
    }

    fn of(v: &V) -> Self {
        match v {
            V::Rec(_) | V::Var(..) => Shape::Record,
            V::Tup(_) | V::Seq(..) => Shape::Tuple,
            V::C(c) => Shape::of_cv(c),
            _ => Shape::Function,
        }
    }

    /// The form of a constant with the keys `ks`, which `CV::fun` gives it
    fn of_keys(ks: &[&CV]) -> Self {
        if !ks.is_empty() && ks.iter().all(|k| matches!(k, CV::Str(_))) {
            Shape::Record
        } else if ks
            .iter()
            .enumerate()
            .all(|(i, k)| **k == CV::Int(i as i64 + 1))
        {
            Shape::Tuple
        } else {
            Shape::Function
        }
    }
}

/// Whether TLC stops on `x = y` for functions, tuples or records of shapes `x` and `y` whose
/// domains `xs` and `ys` differ, before it compares any value. A record `x` stops on anything
/// with a key that is no string. Of two domains of one size, a tuple stops on keys that are no
/// integers, untyped model values included, and otherwise TLC compares the keys themselves,
/// stopping on two it cannot compare, though an untyped model value is merely unequal to them
fn domains_stop(xs: &[&CV], x: Shape, ys: &[&CV], y: Shape) -> bool {
    let names = |ks: &[&CV]| ks.iter().all(|k| matches!(k, CV::Str(_)));
    let ints = |ks: &[&CV]| ks.iter().all(|k| matches!(k, CV::Int(_)));
    (x == Shape::Record && !xs.is_empty() && !names(ys))
        || (xs.len() == ys.len()
            && ((x == Shape::Tuple && !ints(ys))
                || (y == Shape::Tuple && !ints(xs))
                || xs.iter().any(|k| {
                    ys.iter()
                        .any(|l| clash(top_cv(k), top_cv(l)) == Some(Clash::Error))
                })))
}

/// Whether TLC stops sorting a set whose elements have signatures `xs`: its sort compares
/// each element with its neighbors in the result, either way round, so two elements of kinds
/// it cannot compare always stop it, while two that stop it only on some values are taken as
/// stopping it wherever they meet
fn unsortable(xs: &[Sig], ord: &TlcOrder) -> Stops {
    let mut out = Stops::Never;
    for (i, x) in xs.iter().enumerate() {
        for (j, y) in xs.iter().enumerate() {
            if i == j {
                continue;
            }
            match sig_stops(x, y, ord).0 {
                Stops::Always => return Stops::Always,
                Stops::Depends => out = Stops::Depends,
                Stops::Never => {}
            }
        }
    }
    out
}

/// Whether TLC stops sorting the set `xs`, which it does before comparing it with anything:
/// whether two of its elements are ones it cannot compare (see `unsortable`)
pub(crate) fn sort_stops(xs: &[CV], ord: &TlcOrder) -> bool {
    let all = || xs.iter().enumerate();
    stop_rows(all(), all(), xs, xs, ord)
        .iter()
        .any(|(is, js)| is.iter().any(|i| js.iter().any(|j| i != j)))
}

/// Positions of variant record `shapes` in TLC's order: fewer fields first, then field names
/// sorted in TLC's interning order, or None where any needed field name's interning is unknown
fn var_shape_order(shapes: &Univ, ord: &TlcOrder) -> Option<Vec<usize>> {
    if sort_stops(&shapes.list, ord) {
        return None;
    }
    let refs: Vec<&CV> = shapes.list.iter().collect();
    ord.members(&refs)
}

/// Whether the values of packed type `t`, listed in value order as a sparse set lists them,
/// are in TLC's order: every string, model value, field name and key in TLC's order of their
/// text. Shapes whose order is not checked here answer false
fn packs_in_tlc_order(t: &Ty, ord: &TlcOrder) -> bool {
    let listed = |mut xs: Vec<CV>| {
        xs.sort();
        !sort_stops(&xs, ord)
            && ord
                .members(&xs.iter().collect::<Vec<_>>())
                .is_some_and(|ix| ix.iter().enumerate().all(|(i, &j)| i == j))
    };
    match t {
        Ty::Int { .. } | Ty::Bool => true,
        Ty::Enum(u) | Ty::Set(u) => listed(u.list.clone()),
        Ty::Rec(fs) => {
            listed(fs.iter().map(|(n, _)| CV::Str(n.clone())).collect())
                && fs.iter().all(|(_, t)| packs_in_tlc_order(t, ord))
        }
        Ty::Fun(kv) => {
            listed(kv.iter().map(|(k, _)| k.clone()).collect())
                && kv.iter().all(|(_, t)| packs_in_tlc_order(t, ord))
        }
        Ty::Var { shapes, fields } => {
            var_shape_order(shapes, ord)
                .is_some_and(|ix| ix.iter().enumerate().all(|(i, &j)| i == j))
                && listed(fields.iter().map(|(n, _)| CV::Str(n.clone())).collect())
                && fields.iter().all(|(_, t)| packs_in_tlc_order(t, ord))
        }
        Ty::Seq { elem, .. } => packs_in_tlc_order(elem, ord),
        Ty::Sparse { .. } | Ty::Map { .. } | Ty::Dyn => false,
    }
}

/// `sig_stops` for members TLC compares in order, stopping at the first that differs
fn in_order<'s>(pairs: impl Iterator<Item = (&'s Sig, &'s Sig)>, ord: &TlcOrder) -> (Stops, bool) {
    // whether every member before was compared, as none could differ
    let mut sure = true;
    for (x, y) in pairs {
        match sig_stops(x, y, ord) {
            (Stops::Always, _) => {
                return (if sure { Stops::Always } else { Stops::Depends }, false);
            }
            (Stops::Depends, _) => return (Stops::Depends, true),
            (Stops::Never, false) => return (Stops::Never, false),
            (Stops::Never, true) => sure = false,
        }
    }
    (Stops::Never, true)
}

/// Indices of `xs` grouped by signature
fn classes<'c>(
    xs: impl Iterator<Item = (usize, &'c CV)>,
    ord: &TlcOrder,
) -> Vec<(Sig, Vec<usize>)> {
    let mut by: BTreeMap<Sig, Vec<usize>> = BTreeMap::new();
    for (i, x) in xs {
        by.entry(sig(x, ord)).or_default().push(i);
    }
    by.into_iter().collect()
}

/// Pairs of two classes of values whose signatures leave it to their values whether TLC
/// stops are checked one by one up to this many
const PAIRWISE: usize = 1 << 16;

/// The pairs of members of `xs` and `ys` on which TLC stops, as groups of members of `xs`
/// each paired with every member of a group of `ys`. A pair of classes whose signatures
/// leave it to the values, with more pairs than `PAIRWISE`, is taken as one TLC stops on
/// throughout, so no error goes unraised
fn stop_rows<'c>(
    xs: impl Iterator<Item = (usize, &'c CV)>,
    ys: impl Iterator<Item = (usize, &'c CV)>,
    all_x: &[CV],
    all_y: &[CV],
    ord: &TlcOrder,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let (cx, cy) = (classes(xs, ord), classes(ys, ord));
    let mut rows = Vec::new();
    for (s, is) in &cx {
        for (t, js) in &cy {
            match sig_stops(s, t, ord).0 {
                Stops::Never => {}
                Stops::Depends if is.len() * js.len() <= PAIRWISE => {
                    let mut by: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
                    for &i in is {
                        let part: Vec<usize> = js
                            .iter()
                            .copied()
                            .filter(|&j| matches!(cv_tlc_eq(&all_x[i], &all_y[j], ord), Err(m) if m.starts_with(crate::cv::EVAL_ERROR)))
                            .collect();
                        if !part.is_empty() {
                            by.entry(part).or_default().push(i);
                        }
                    }
                    rows.extend(by.into_iter().map(|(js, is)| (is, js)));
                }
                Stops::Always | Stops::Depends => rows.push((is.clone(), js.clone())),
            }
        }
    }
    rows
}

/// `x = y` where either is a described set, as TLC's `x.equals(y)` dispatches it: two sets
/// of functions, of records or of tuples, or two powersets, compare their parts in order,
/// stopping at the first that differs, so `[1..2 -> {TRUE, 0}] # [1..3 -> {FALSE}]` never
/// sorts a range; any other pair compares as the listed sets TLC converts them to
fn sym_tlc_eq(x: &CV, y: &CV, ord: &TlcOrder) -> R<bool> {
    let all = |xs: &[&CV], ys: &[&CV]| -> R<bool> {
        for (p, q) in xs.iter().zip(ys) {
            if !cv_tlc_eq(p, q, ord)? {
                return Ok(false);
            }
        }
        Ok(true)
    };
    // TLC's Any compares with nothing, itself included, as `set_eq` finds
    if x.is_any() || y.is_any() {
        return set_eq(x, y);
    }
    if let (CV::Sym(a), CV::Sym(b)) = (x, y) {
        match (&**a, &**b) {
            (Sym::FuncSet(d, r), Sym::FuncSet(e, t)) => {
                // `[{} -> T]` is `{<<>>}` whatever T is, and `[S -> {}]` is empty
                let (u, v) = (set_empty(d, ord)?, set_empty(e, ord)?);
                if u || v {
                    return Ok(u == v);
                }
                let (u, v) = (set_empty(r, ord)?, set_empty(t, ord)?);
                if u || v {
                    return Ok(u == v);
                }
                return all(&[d, r], &[e, t]);
            }
            (Sym::RecSet(fs), Sym::RecSet(gs)) => {
                let (u, v) = (set_empty(x, ord)?, set_empty(y, ord)?);
                if u || v {
                    return Ok(u == v);
                }
                if fs.len() != gs.len() {
                    return Ok(false);
                }
                return rec_sets_eq(fs, gs, ord);
            }
            (Sym::Product(xs), Sym::Product(ys)) => {
                let (u, v) = (set_empty(x, ord)?, set_empty(y, ord)?);
                if u || v {
                    return Ok(u == v);
                }
                if xs.len() != ys.len() {
                    return Ok(false);
                }
                let xs: Vec<&CV> = xs.iter().collect();
                let ys: Vec<&CV> = ys.iter().collect();
                return all(&xs, &ys);
            }
            (Sym::Subset(p), Sym::Subset(q)) => return cv_tlc_eq(p, q, ord),
            _ => {}
        }
    }
    match (x.elems(), y.elems()) {
        (Ok(xs), Ok(ys)) => cv_tlc_eq(&CV::listed(xs), &CV::listed(ys), ord),
        // Nat, Int and the like, which TLC holds as one value each
        _ if x == y => Ok(true),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}

/// Two sets of records with as many fields, compared as TLC's SetOfRcdsValue does: field by
/// field in TLC's order of their names, each name and then its set, stopping at the first
/// that differs. Where that order is not known, a field TLC cannot compare is an error
/// unless another field already makes the sets unequal wherever it is
fn rec_sets_eq(fs: &[(String, CV)], gs: &[(String, CV)], ord: &TlcOrder) -> R<bool> {
    let names =
        |xs: &[(String, CV)]| -> Vec<CV> { xs.iter().map(|(n, _)| CV::Str(n.clone())).collect() };
    let (nf, ng) = (names(fs), names(gs));
    let order = |ns: &[CV]| ord.members(&ns.iter().collect::<Vec<_>>());
    let (Some(of), Some(og)) = (order(&nf), order(&ng)) else {
        // names whose interning is not known: every field is compared, so a field that
        // differs without error decides only when no other field stops TLC
        let each: Vec<R<bool>> = fs
            .iter()
            .zip(gs)
            .map(|((n, a), (m, b))| {
                if n == m {
                    cv_tlc_eq(a, b, ord)
                } else {
                    Ok(false)
                }
            })
            .collect();
        let differs = each.iter().any(|r| matches!(r, Ok(false)));
        return match each.into_iter().find(|r| r.is_err()) {
            Some(_) if differs => Err(
                "comparing sets of records whose field names TLC orders in an order the generator does not know, where one field differs and another stops TLC".into(),
            ),
            Some(e) => e,
            None => Ok(!differs),
        };
    };
    for (i, j) in of.into_iter().zip(og) {
        let ((n, a), (m, b)) = (&fs[i], &gs[j]);
        if n != m || !cv_tlc_eq(a, b, ord)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the constant set `c` is empty, as TLC's `isEmpty` finds without listing it
fn set_empty(c: &CV, ord: &TlcOrder) -> R<bool> {
    Ok(match c {
        CV::Set(xs) => xs.is_empty(),
        CV::Sym(s) => match &**s {
            Sym::FuncSet(d, r) => !set_empty(d, ord)? && set_empty(r, ord)?,
            Sym::RecSet(fs) => {
                let names: Vec<CV> = fs.iter().map(|(n, _)| CV::Str(n.clone())).collect();
                match ord.members(&names.iter().collect::<Vec<_>>()) {
                    Some(o) => any_empty(o.into_iter().map(|i| &fs[i].1), ord)?,
                    None => any_empty_unordered(fs.iter().map(|(_, v)| v), ord)?,
                }
            }
            Sym::Product(xs) => any_empty(xs.iter(), ord)?,
            Sym::Subset(_) | Sym::Nat | Sym::Int | Sym::Str | Sym::Seq(_) => false,
            // TLC's Any refuses the question, with its own message
            Sym::Any => {
                return Err(eval_error("Shouldn't call isEmpty() on value ANY".into()));
            }
            // TLC lists these to find
            Sym::Cup(_) | Sym::Diff(..) | Sym::Perms(_) => c.elems()?.is_empty(),
        },
        _ => return Err(format!("{c} is not a set")),
    })
}

/// Whether one of `sets` is empty, asked in order and stopping at the first that is, as TLC's
/// `isEmpty` of a set of records (in its order of their names) or tuples does, so a later set
/// TLC cannot ask, such as Any, raises nothing
fn any_empty<'c>(sets: impl IntoIterator<Item = &'c CV>, ord: &TlcOrder) -> R<bool> {
    for v in sets {
        if set_empty(v, ord)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// [`any_empty`] where TLC's order of the sets is not known: an empty one decides only when
/// no other stops TLC, as TLC may ask that one first
fn any_empty_unordered<'c>(sets: impl IntoIterator<Item = &'c CV>, ord: &TlcOrder) -> R<bool> {
    let each: Vec<R<bool>> = sets.into_iter().map(|v| set_empty(v, ord)).collect();
    let empty = each.iter().any(|r| matches!(r, Ok(true)));
    match each.into_iter().find(|r| r.is_err()) {
        Some(_) if empty => Err(
            "asking whether a set of records is empty, whose field names TLC orders in an order the generator does not know, where one field is empty and another stops TLC".into(),
        ),
        Some(e) => e,
        None => Ok(empty),
    }
}

/// TLA+'s `x = y` on two constants as TLC evaluates it: kinds first, then an aggregate's
/// members in TLC's order, stopping at the first that differs, so a member past it that TLC
/// cannot compare raises no error. Where that order is not known, as for a function on
/// model values, a member TLC cannot compare is an error wherever it is
fn cv_tlc_eq(x: &CV, y: &CV, ord: &TlcOrder) -> R<bool> {
    if let Some(c) = clash(top_cv(x), top_cv(y)) {
        return match c {
            Clash::Error => Err(clash_error(&V::C(x.clone()), &V::C(y.clone()))),
            Clash::Unequal => Ok(false),
        };
    }
    // TLC sorts a listed set before comparing it with any set, even one it does not list
    let unsorted = |c: &CV| matches!(c, CV::Set(a) if sort_stops(a, ord));
    if unsorted(x) || unsorted(y) {
        return Err(clash_error(&V::C(x.clone()), &V::C(y.clone())));
    }
    if matches!(x, CV::Sym(_)) || matches!(y, CV::Sym(_)) {
        return sym_tlc_eq(x, y, ord);
    }
    let pairs = match (x, y) {
        (CV::Set(a), CV::Set(b)) if a.len() == b.len() => match (ord.sort(a), ord.sort(b)) {
            (Some(a), Some(b)) => a.into_iter().zip(b).collect::<Vec<_>>(),
            // in an order not known here, TLC may pair any two first
            _ => {
                let each: Vec<R<bool>> =
                    a.iter().zip(b).map(|(p, q)| cv_tlc_eq(p, q, ord)).collect();
                if a.iter()
                    .any(|p| b.iter().any(|q| cv_tlc_eq(p, q, ord).is_err()))
                {
                    return Err(clash_error(&V::C(x.clone()), &V::C(y.clone())));
                }
                return Ok(each.into_iter().all(|r| r == Ok(true)));
            }
        },
        (CV::Set(_), CV::Set(_)) => return Ok(false),
        _ => match (x.graph(), y.graph()) {
            (Some(g), Some(h)) => {
                let keys: Vec<&CV> = g.iter().map(|(k, _)| k).collect();
                let other: Vec<&CV> = h.iter().map(|(k, _)| k).collect();
                if keys != other {
                    if domains_stop(&keys, Shape::of_cv(x), &other, Shape::of_cv(y)) {
                        return Err(clash_error(&V::C(x.clone()), &V::C(y.clone())));
                    }
                    return Ok(false);
                }
                let Some(order) = ord.members(&keys) else {
                    let each: Vec<R<bool>> = g
                        .iter()
                        .zip(&h)
                        .map(|((_, p), (_, q))| cv_tlc_eq(p, q, ord))
                        .collect();
                    if let Some(Err(m)) = each.iter().find(|r| r.is_err()) {
                        return Err(m.clone());
                    }
                    return Ok(each.into_iter().all(|r| r == Ok(true)));
                };
                order
                    .into_iter()
                    .map(|i| (g[i].1.clone(), h[i].1.clone()))
                    .collect()
            }
            _ => return Ok(x == y),
        },
    };
    for (p, q) in &pairs {
        if !cv_tlc_eq(p, q, ord)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A variant record from its field-set index into `u`; with one field set, a plain record
fn mk_var(u: Rc<Univ>, code: String, fields: Vec<(String, V)>) -> V {
    if u.len() == 1 {
        let names = &u.list[0];
        if crate::ty::is_atom_shape(names) {
            return V::C(names.clone());
        }
        return norm(V::Rec(
            fields
                .into_iter()
                .filter(|(n, _)| CV::Str(n.clone()).member(names).unwrap_or(false))
                .collect(),
        ));
    }
    V::Var(u, code, fields)
}

impl<'a> Gen<'a> {
    pub fn t(&self, cx: &mut Cx, ty: &str, expr: String) -> String {
        let key = format!("{ty}={expr}");
        if let Some(v) = cx.cse.get(&key) {
            return v.clone();
        }
        let n = self.tmp.get();
        self.tmp.set(n + 1);
        let name = Temp(n).to_string();
        cx.stmts.push(Stmt::pure(Temp(n), ty.to_string(), expr));
        cx.cse.insert(key, name.clone());
        name
    }

    /// A runtime integer temp, with the bounds known for it at generation time
    pub fn ti(&self, cx: &mut Cx, expr: String, r: Option<(i64, i64)>) -> V {
        let c = self.t(cx, "i64", expr);
        if let Some((lo, hi)) = r {
            // a temp reused for the same expression keeps both bounds, which both hold
            let mut ib = self.ibounds.borrow_mut();
            let r = match ib.get(&c) {
                Some(&(l, h)) => (l.max(lo), h.min(hi)),
                None => (lo, hi),
            };
            ib.insert(c.clone(), r);
        }
        V::I(c)
    }

    /// The bounds of an integer value, when they are known at generation time
    /// `want_dyn` for a value no listing of `u` holds, except an integer of a known range:
    /// its universe keeps the overflow check that stops a run storing a value past it, so a
    /// model whose values stay listed keeps its packed layout
    fn want_dyn(&self, u: &Univ, v: &V) {
        if matches!(v, V::I(_)) && self.irange(v).is_some() {
            return;
        }
        want_dyn(u, v);
    }

    pub fn irange(&self, v: &V) -> Option<(i64, i64)> {
        match v {
            V::C(CV::Int(i)) => Some((*i, *i)),
            V::I(c) => self.ibounds.borrow().get(c).copied(),
            _ => None,
        }
    }

    pub fn check(&self, cx: &mut Cx, ok: String, kind: Kind) {
        if ok == "true" {
            return;
        }
        self.log_check(cx, &ok, kind);
        // a check that one of its own guards states holds wherever it is evaluated
        if cx.conds.is_empty() || !cx.conds.contains(&ok) {
            let guard = self.conds_guard(cx);
            self.add_check(cx, guard, ok, kind);
        }
    }

    /// Notes that staging emitted code that runs only where the current conds hold
    pub fn mark_guarded(&self) {
        self.guarded_code.set(self.guarded_code.get() + 1);
    }

    /// The temp holding the conjunction of the conds of the arms being evaluated, true
    /// exactly where TLC evaluates them; None outside any arm
    pub fn conds_guard(&self, cx: &mut Cx) -> Option<String> {
        if cx.conds.is_empty() {
            return None;
        }
        let all = cx.conds.join(" && ");
        Some(match cx.guard_tmps.get(&all) {
            Some(t) => t.clone(),
            None => {
                let t = self.t(cx, "bool", all.clone());
                cx.guard_tmps.insert(all, t.clone());
                t
            }
        })
    }

    /// Records a check raised under the current conds in every memoized staging in
    /// progress, so a later use of that staging raises it again under its own guards
    fn log_check(&self, cx: &mut Cx, ok: &str, kind: Kind) {
        for i in 0..cx.logs.len() {
            let inner = cx.conds[cx.logs[i].base..].to_vec();
            cx.logs[i].count += 1;
            let key = (ok.to_string(), kind);
            match cx.logs[i].ix.get(&key).copied() {
                Some(j) if !cx.no_merge => {
                    // either set of conds raises it: one cond, their disjunction
                    let conj = |c: &[String]| {
                        if c.is_empty() {
                            "true".to_string()
                        } else {
                            format!("({})", c.join(" && "))
                        }
                    };
                    let old = &cx.logs[i].entries[j].0;
                    if *old != inner {
                        let (a, b) = (conj(old), conj(&inner));
                        let either = if a == "true" || b == "true" {
                            vec![]
                        } else {
                            vec![self.t(cx, "bool", format!("{a} | {b}"))]
                        };
                        cx.logs[i].entries[j].0 = either;
                    }
                }
                _ => {
                    let l = &mut cx.logs[i];
                    l.ix.insert(key, l.entries.len());
                    l.entries.push((inner, ok.to_string(), kind));
                }
            }
        }
        cx.raised += 1;
        if kind == Kind::Truncated {
            cx.truncs += 1;
        }
    }

    /// Records that `ok` must hold when `guard` does, merged into the check of the same
    /// condition when there is one (and at the same guard prefix for `Kind::Error`)
    fn add_check(&self, cx: &mut Cx, guard: Option<String>, ok: String, kind: Kind) {
        let render = |g: &Option<String>| match g {
            None => ok.clone(),
            Some(g) => format!("!{g} || ({ok})"),
        };
        let pos = (cx.pre.len(), cx.post.len(), cx.family.len());
        let key = (ok.clone(), kind.class());
        if !cx.no_merge
            && let Some((i, old, err_ix)) = cx.check_ix.get(&key).cloned()
            && i >= cx.check_floor
            && i < cx.checks.len()
            && err_ix.is_none_or(|ei| cx.err_at.get(ei).is_some_and(|e| (e.1, e.2, e.3) == pos))
        {
            let g = match (old, guard) {
                (None, _) | (_, None) => None,
                (Some(a), Some(b)) if a == b => Some(a),
                (Some(a), Some(b)) => Some(self.t(cx, "bool", format!("{a} | {b}"))),
            };
            let code = render(&g);
            cx.checks[i].0 = code.clone();
            if let Some(ei) = err_ix {
                cx.err_at[ei].0 = code;
            }
            cx.check_ix.insert(key, (i, g, err_ix));
            return;
        }
        let code = render(&guard);
        // where no successor is built, an Append past a CONSTRAINT cap prunes nothing, and the
        // guards after it would read the value it cut short: it stops the run wherever the
        // guards before it hold, as an error does
        let err_ix = if kind.raises() || (kind == Kind::Truncated && cx.builds_nothing()) {
            let ei = cx.err_at.len();
            cx.err_at.push((code.clone(), pos.0, pos.1, pos.2, kind));
            Some(ei)
        } else {
            None
        };
        cx.checks.push((code, kind));
        cx.check_ix
            .insert(key, (cx.checks.len() - 1, guard, err_ix));
    }

    /// Records a check whose code already carries its guards, past the memo's log
    fn push_check(&self, cx: &mut Cx, c: String, kind: Kind) {
        cx.unlogged += 1;
        self.add_check(cx, None, c, kind);
    }

    // ---- booleans and integers ---------------------------------------------

    pub fn and(&self, cx: &mut Cx, a: V, b: V) -> R<V> {
        let (a, b) = (self.unh_bool(cx, a), self.unh_bool(cx, b));
        Ok(match (&a, &b) {
            (V::C(CV::Bool(false)), _) | (_, V::C(CV::Bool(false))) => V::C(CV::Bool(false)),
            (V::C(CV::Bool(true)), _) => b,
            (_, V::C(CV::Bool(true))) => a,
            _ => V::B(self.t(cx, "bool", format!("{} & {}", bv(&a)?, bv(&b)?))),
        })
    }

    pub fn or(&self, cx: &mut Cx, a: V, b: V) -> R<V> {
        let (a, b) = (self.unh_bool(cx, a), self.unh_bool(cx, b));
        Ok(match (&a, &b) {
            (V::C(CV::Bool(true)), _) | (_, V::C(CV::Bool(true))) => V::C(CV::Bool(true)),
            (V::C(CV::Bool(false)), _) => b,
            (_, V::C(CV::Bool(false))) => a,
            _ => V::B(self.t(cx, "bool", format!("{} | {}", bv(&a)?, bv(&b)?))),
        })
    }

    pub fn not(&self, cx: &mut Cx, a: V) -> R<V> {
        let a = self.unh_bool(cx, a);
        Ok(match a {
            V::C(CV::Bool(b)) => V::C(CV::Bool(!b)),
            V::B(c) => V::B(self.t(cx, "bool", format!("!{c}"))),
            _ => return Err(format!("~ of a non-boolean {a:?}")),
        })
    }

    /// Bit `k` of the runtime bitset word `code`
    fn bit(&self, cx: &mut Cx, code: &str, k: u32) -> V {
        let c = self.t(cx, "bool", format!("({code} >> {k}) & 1 != 0"));
        self.bits
            .borrow_mut()
            .insert(c.clone(), (code.to_string(), k));
        V::B(c)
    }

    /// The word and bit a boolean tests, when it is one bit of a runtime bitset word
    fn bit_of(&self, v: &V) -> Option<(String, u32)> {
        match v {
            V::B(c) => self.bits.borrow().get(c).cloned(),
            _ => None,
        }
    }

    /// Splits booleans into the bits they test, grouped as (word code, mask) in order of
    /// first appearance, and the rest; a constant is returned as is
    fn by_word(&self, xs: Vec<V>) -> R<ByWord> {
        let mut words: Vec<(String, u64)> = Vec::new();
        let mut rest = Vec::new();
        let mut consts = Vec::new();
        for x in xs {
            match &x {
                V::C(CV::Bool(b)) => consts.push(*b),
                _ => match self.bit_of(&x) {
                    Some((w, k)) => match words.iter_mut().find(|(c, _)| *c == w) {
                        Some((_, m)) => *m |= 1 << k,
                        None => words.push((w, 1 << k)),
                    },
                    None => rest.push(bv(&x)?),
                },
            }
        }
        Ok(ByWord {
            words,
            rest,
            consts,
        })
    }

    /// The disjunction of many booleans, the bits of one bitset word tested with one mask
    pub fn any(&self, cx: &mut Cx, xs: Vec<V>) -> R<V> {
        if xs.len() <= 1 {
            return Ok(xs.into_iter().next().unwrap_or(V::C(CV::Bool(false))));
        }
        let ByWord {
            words,
            rest,
            consts,
        } = self.by_word(xs.clone())?;
        if consts.contains(&true) {
            return Ok(V::C(CV::Bool(true)));
        }
        if words.iter().all(|(_, m)| m.count_ones() == 1) {
            // nothing to group: the plain chain, as `or` builds it
            let mut acc = V::C(CV::Bool(false));
            for x in xs {
                acc = self.or(cx, acc, x)?;
            }
            return Ok(acc);
        }
        let mut parts: Vec<String> = words
            .iter()
            .map(|(w, m)| format!("(({w} & {m:#x}u64) != 0)"))
            .collect();
        parts.extend(rest.into_iter().map(|c| format!("({c})")));
        Ok(V::B(self.t(cx, "bool", parts.join(" || "))))
    }

    /// Whether none of many booleans holds, the bits of one bitset word tested with one mask
    pub fn none(&self, cx: &mut Cx, xs: Vec<V>) -> R<V> {
        if xs.len() <= 1 {
            let x = xs.into_iter().next().unwrap_or(V::C(CV::Bool(false)));
            return self.not(cx, x);
        }
        let ByWord {
            words,
            rest,
            consts,
        } = self.by_word(xs.clone())?;
        if consts.contains(&true) {
            return Ok(V::C(CV::Bool(false)));
        }
        if words.iter().all(|(_, m)| m.count_ones() == 1) {
            let mut acc = V::C(CV::Bool(true));
            for x in xs {
                let n = self.not(cx, x)?;
                acc = self.and(cx, acc, n)?;
            }
            return Ok(acc);
        }
        let mut parts: Vec<String> = words
            .iter()
            .map(|(w, m)| format!("(({w} & {m:#x}u64) == 0)"))
            .collect();
        parts.extend(rest.into_iter().map(|c| format!("!({c})")));
        Ok(V::B(self.t(cx, "bool", parts.join(" && "))))
    }

    /// How many of many booleans hold, the bits of one bitset word counted with one popcount
    /// per word and repeat count; a bit tested k times counts k times
    fn count(&self, cx: &mut Cx, xs: Vec<V>) -> R<V> {
        let n = xs.len() as i64;
        let mut sure = 0i64;
        // per word, how many times each bit is tested
        let mut words: Vec<(String, Vec<(u32, i64)>)> = Vec::new();
        let mut rest = Vec::new();
        for x in &xs {
            match x {
                V::C(CV::Bool(b)) => sure += *b as i64,
                _ => match self.bit_of(x) {
                    Some((w, k)) => {
                        let i = match words.iter().position(|(c, _)| *c == w) {
                            Some(i) => i,
                            None => {
                                words.push((w, Vec::new()));
                                words.len() - 1
                            }
                        };
                        let bits = &mut words[i].1;
                        match bits.iter_mut().find(|(b, _)| *b == k) {
                            Some((_, c)) => *c += 1,
                            None => bits.push((k, 1)),
                        }
                    }
                    None => rest.push(bv(x)?),
                },
            }
        }
        if words.iter().all(|(_, bits)| bits.len() == 1) {
            let mut acc = V::C(CV::Int(0));
            for x in xs {
                let one = self.select(cx, &x, V::C(CV::Int(1)), V::C(CV::Int(0)))?;
                acc = self.arith(cx, "+", acc, one)?;
            }
            return Ok(acc);
        }
        let mut parts: Vec<String> = Vec::new();
        for (w, bits) in &words {
            let mut reps: Vec<i64> = bits.iter().map(|(_, c)| *c).collect();
            reps.sort();
            reps.dedup();
            for r in reps {
                let m: u64 = bits
                    .iter()
                    .filter(|(_, c)| *c == r)
                    .fold(0, |m, (b, _)| m | 1 << b);
                let pc = format!("(({w} & {m:#x}u64).count_ones() as i64)");
                parts.push(if r == 1 { pc } else { format!("{pc} * {r}") });
            }
        }
        parts.extend(rest.into_iter().map(|c| format!("({c} as i64)")));
        if sure > 0 {
            parts.push(format!("{sure}i64"));
        }
        Ok(self.ti(cx, parts.join(" + "), Some((sure, n))))
    }

    fn arith(&self, cx: &mut Cx, op: &str, a: V, b: V) -> R<V> {
        self.arith_as(cx, op, a, b, false)
    }

    /// `arith`, where `neg` says `0 - b` is TLC's unary minus, whose overflow it reports as
    /// `--b`
    fn arith_as(&self, cx: &mut Cx, op: &str, a: V, b: V, neg: bool) -> R<V> {
        let a = self.int_of(cx, a)?;
        let b = self.int_of(cx, b)?;
        // identities on one constant operand
        match (op, &a, &b) {
            ("+", V::C(CV::Int(0)), V::I(_)) | ("*", V::C(CV::Int(1)), V::I(_)) => return Ok(b),
            ("+" | "-", V::I(_), V::C(CV::Int(0))) | ("*", V::I(_), V::C(CV::Int(1))) => {
                return Ok(a);
            }
            _ => {}
        }
        if let (V::C(CV::Int(x)), V::C(CV::Int(y))) = (&a, &b) {
            let (x, y) = (*x, *y);
            let ovf = || {
                crate::cv::eval_error(format!(
                    "integer overflow or division by zero in {x} {op} {y}"
                ))
            };
            // TLC's integers are 32-bit, and leaving that range is its error; it computes
            // 0 - x for a negated x, and reports that as --x
            let fit = |r: i64| {
                i32::try_from(r).map(i64::from).map_err(|_| {
                    let text = match (x, op) {
                        (0, "-") if neg => format!("-{y}"),
                        _ => overflow_text(x, op, y),
                    };
                    crate::cv::eval_error(format!("{OVERFLOW_PREFIX}{text}"))
                })
            };
            return Ok(V::C(match op {
                "+" => CV::Int(fit(x.checked_add(y).ok_or_else(ovf)?)?),
                "-" => CV::Int(fit(x.checked_sub(y).ok_or_else(ovf)?)?),
                "*" => CV::Int(fit(x.checked_mul(y).ok_or_else(ovf)?)?),
                "\\div" => CV::Int(fit(div_floor(x, y).ok_or_else(ovf)?)?),
                "%" if y > 0 => CV::Int(x.rem_euclid(y)),
                "%" => return Err(ovf()),
                // TLC rejects a negative exponent before it looks at 0^0
                "^" if y < 0 => {
                    return Err(crate::cv::eval_error(format!("{NEG_EXPONENT}\n{y}")));
                }
                "^" if x == 0 && y == 0 => return Err(crate::cv::eval_error(ZERO_POW.into())),
                "^" => CV::Int(fit(match (x, u32::try_from(y)) {
                    (0 | 1, _) => x,
                    (-1, _) => 1 - 2 * (y % 2),
                    // past i64 the result is past TLC's range too, which `fit` reports
                    (_, Ok(e)) => x.checked_pow(e).unwrap_or(i64::MAX),
                    (_, Err(_)) => i64::MAX,
                })?),
                "<" => CV::Bool(x < y),
                "<=" | "=<" | "\\leq" => CV::Bool(x <= y),
                ">" => CV::Bool(x > y),
                ">=" | "\\geq" => CV::Bool(x >= y),
                _ => return Err(format!("unknown integer operator {op}")),
            }));
        }
        let (x, y) = (iv(&a)?, iv(&b)?);
        // a temp compared with itself, such as SubSeq(s, m, Len(s))'s n <= Len(s)
        if x == y {
            match op {
                "<=" | "=<" | "\\leq" | ">=" | "\\geq" => return Ok(V::C(CV::Bool(true))),
                "<" | ">" => return Ok(V::C(CV::Bool(false))),
                _ => {}
            }
        }
        let (ra, rb) = (self.irange(&a), self.irange(&b));
        // comparisons the bounds decide fold to constants
        if let (Some((alo, ahi)), Some((blo, bhi))) = (ra, rb) {
            let known = match op {
                "<" if ahi < blo => Some(true),
                "<" if alo >= bhi => Some(false),
                "<=" | "=<" | "\\leq" if ahi <= blo => Some(true),
                "<=" | "=<" | "\\leq" if alo > bhi => Some(false),
                ">" if alo > bhi => Some(true),
                ">" if ahi <= blo => Some(false),
                ">=" | "\\geq" if alo >= bhi => Some(true),
                ">=" | "\\geq" if ahi < blo => Some(false),
                _ => None,
            };
            if let Some(k) = known {
                return Ok(V::C(CV::Bool(k)));
            }
        }
        let both = ra.zip(rb);
        Ok(match op {
            "+" | "-" | "*" => {
                let r = both.and_then(|((alo, ahi), (blo, bhi))| match op {
                    "+" => Some((alo.checked_add(blo)?, ahi.checked_add(bhi)?)),
                    "-" => Some((alo.checked_sub(bhi)?, ahi.checked_sub(blo)?)),
                    _ => {
                        let ps = [
                            alo.checked_mul(blo)?,
                            alo.checked_mul(bhi)?,
                            ahi.checked_mul(blo)?,
                            ahi.checked_mul(bhi)?,
                        ];
                        Some((*ps.iter().min()?, *ps.iter().max()?))
                    }
                });
                let v = self.ti(
                    cx,
                    format!(
                        "{x}.wrapping_{}({y})",
                        match op {
                            "+" => "add",
                            "-" => "sub",
                            _ => "mul",
                        }
                    ),
                    r,
                );
                // TLC's integers are 32-bit, and leaving that range is its error; operands in
                // that range cannot wrap an i64
                let (lo, hi) = (i64::from(i32::MIN), i64::from(i32::MAX));
                if !r.is_some_and(|(a, b)| a >= lo && b <= hi) {
                    let c = iv(&v)?;
                    self.check(
                        cx,
                        format!("({lo}i64 <= {c} && {c} <= {hi}i64)"),
                        Kind::Error,
                    );
                }
                v
            }
            // TLA+ \div and % floor towards minus infinity; a zero divisor is TLC's error
            // TLC's \\div stops on a zero divisor and its % on one that is not positive
            "\\div" | "%" => {
                let (ok, known) = match op {
                    "\\div" => (
                        format!("{y} != 0"),
                        rb.is_some_and(|(lo, hi)| lo > 0 || hi < 0),
                    ),
                    _ => (format!("0 < {y}"), rb.is_some_and(|(lo, _)| lo > 0)),
                };
                if !known {
                    self.check(cx, ok, Kind::Error);
                }
                let v = self.arith_div(cx, op, x, y, ra, &b)?;
                // TLC's only \div past its integers, -2147483648 \div -1, is its error
                let (lo, hi) = (i64::from(i32::MIN), i64::from(i32::MAX));
                if op == "\\div" && !self.irange(&v).is_some_and(|(a, b)| a >= lo && b <= hi) {
                    let c = iv(&v)?;
                    self.check(
                        cx,
                        format!("({lo}i64 <= {c} && {c} <= {hi}i64)"),
                        Kind::Error,
                    );
                }
                return Ok(v);
            }
            "<" => V::B(self.t(cx, "bool", format!("{x} < {y}"))),
            "<=" | "=<" | "\\leq" => V::B(self.t(cx, "bool", format!("{x} <= {y}"))),
            // written as < and <= so either spelling of one comparison shares a temp
            ">" => V::B(self.t(cx, "bool", format!("{y} < {x}"))),
            ">=" | "\\geq" => V::B(self.t(cx, "bool", format!("{y} <= {x}"))),
            _ => return Err(format!("integer operator {op} on runtime values")),
        })
    }

    /// A runtime \\div or %, its divisor already checked nonzero
    fn arith_div(
        &self,
        cx: &mut Cx,
        op: &str,
        x: String,
        y: String,
        ra: Option<(i64, i64)>,
        b: &V,
    ) -> R<V> {
        Ok(match op {
            "\\div" => {
                // flooring is monotone in x, decreasing for a negative divisor
                let r = match (ra, b) {
                    (Some((lo, hi)), V::C(CV::Int(d))) => {
                        let (a, b) = (div_floor(lo, *d), div_floor(hi, *d));
                        a.zip(b).map(|(a, b)| (a.min(b), a.max(b)))
                    }
                    // flooring by a nonzero integer never grows the magnitude, and a zero
                    // divisor stops the run before the value is used
                    (Some((lo, hi)), _) => {
                        let m = lo.unsigned_abs().max(hi.unsigned_abs());
                        i64::try_from(m).ok().map(|m| (-m, m))
                    }
                    _ => None,
                };
                // Rust's div_euclid floors only for a positive divisor; past a negative one
                // that leaves a remainder, the floor is one less
                let e = match &b {
                    V::C(CV::Int(d)) if *d > 0 => format!("{x}.div_euclid({y})"),
                    V::C(CV::Int(d)) if *d < 0 => {
                        format!("{x}.div_euclid({d}i64) - (({x}.rem_euclid({d}i64) != 0) as i64)")
                    }
                    _ => format!(
                        "if {y} == 0 {{ 0 }} else {{ {x}.div_euclid({y}) - (({y} < 0 && {x}.rem_euclid({y}) != 0) as i64) }}"
                    ),
                };
                self.ti(cx, e, r)
            }
            "%" => {
                let r = match b {
                    V::C(CV::Int(d)) if *d > 0 => Some((0, d - 1)),
                    _ => None,
                };
                let e = match &b {
                    V::C(CV::Int(d)) if *d != 0 => format!("{x}.rem_euclid({y})"),
                    _ => format!("if {y} == 0 {{ 0 }} else {{ {x}.rem_euclid({y}) }}"),
                };
                self.ti(cx, e, r)
            }
            _ => unreachable!("{op} is not a division"),
        })
    }

    // ---- equality, selection, membership -------------------------------------

    /// Whether `a` and `b` are the same value, where values of different kinds are simply
    /// different, as a lookup of a runtime value among a universe's members asks
    pub fn eq(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        self.eq_in(cx, a, b)
    }

    /// TLA+'s `a = b` as TLC evaluates it: values of different kinds are unequal where one is
    /// an untyped model value, and an evaluation error otherwise, also inside aggregates
    pub fn tlc_eq(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        if Self::any_h(a, b) {
            return self.h_eq(cx, a, b);
        }
        if let (Some(x), Some(y)) = (top(a), top(b))
            && clash(x, y) == Some(Clash::Error)
        {
            return Err(clash_error(a, b));
        }
        if let (V::C(x), V::C(y)) = (a, b) {
            return Ok(V::C(CV::Bool(cv_tlc_eq(x, y, &self.order)?)));
        }
        let t = self.tri(cx, a, b)?;
        // TLC stops wherever it compares the two, which is a run's error rather than the
        // generator's
        let ok = self.not(cx, t.err)?;
        if !matches!(ok, V::C(CV::Bool(true))) {
            self.check(cx, bv(&ok)?, Kind::Error);
        }
        Ok(t.eq)
    }

    /// `eq` without the errors TLC raises comparing members of two sets, for a caller
    /// that raises them itself under the guards where TLC reaches them, as the sparse
    /// clash walks do
    pub(super) fn same(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        let was = self.quiet_sets.replace(true);
        let r = self.eq_in(cx, a, b);
        self.quiet_sets.set(was);
        r
    }

    fn eq_in(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        use V::*;
        if Self::any_h(a, b) {
            return self.h_eq(cx, a, b);
        }
        // values of two kinds compare by kind alone, before any arm compares them by value
        if let (Some(x), Some(y)) = (top(a), top(b))
            && clash(x, y).is_some()
        {
            return Ok(C(CV::Bool(false)));
        }
        // before the arms for Booleans and enums, which would find any record unequal to
        // them; an enum of mixed kinds is compared member by member below
        if (matches!(a, Var(..)) || matches!(b, Var(..)))
            && !matches!((a, b), (E(..), _) | (_, E(..)))
        {
            return self.var_eq(cx, a, b);
        }
        if matches!(a, Sparse(..)) || matches!(b, Sparse(..)) {
            let (a, b) = (self.materialize(cx, a)?, self.materialize(cx, b)?);
            return self.sp_eq(cx, &a, &b);
        }
        if matches!(a, RtFun(..)) || matches!(b, RtFun(..)) {
            return self.rtfun_eq(cx, a, b);
        }
        Ok(match (a, b) {
            (C(x), C(y)) => C(CV::Bool(
                if matches!(x, CV::Sym(_)) || matches!(y, CV::Sym(_)) {
                    set_eq(x, y)?
                } else {
                    x == y
                },
            )),
            (I(_), I(_)) | (I(_), C(CV::Int(_))) | (C(CV::Int(_)), I(_)) => {
                // disjoint bounds decide it
                if let (Some((alo, ahi)), Some((blo, bhi))) = (self.irange(a), self.irange(b))
                    && (ahi < blo || bhi < alo)
                {
                    return Ok(C(CV::Bool(false)));
                }
                B(self.t(cx, "bool", format!("{} == {}", iv(a)?, iv(b)?)))
            }
            (I(_), C(_)) | (C(_), I(_)) => C(CV::Bool(false)),
            // an enum may hold Booleans, so it compares member by member below
            (B(_), _) | (_, B(_)) if !matches!((a, b), (E(..), _) | (_, E(..))) => match (a, b) {
                (B(_), B(_)) | (B(_), C(CV::Bool(_))) | (C(CV::Bool(_)), B(_)) => {
                    B(self.t(cx, "bool", format!("{} == {}", bv(a)?, bv(b)?)))
                }
                _ => C(CV::Bool(false)),
            },
            (E(u, c), C(x)) | (C(x), E(u, c)) => match u.idx.get(x) {
                None => C(CV::Bool(false)),
                Some(i) => B(self.t(cx, "bool", format!("{c} == {i}"))),
            },
            (E(u, c), E(w, d)) if u == w => B(self.t(cx, "bool", format!("{c} == {d}"))),
            (Map { .. }, Map { .. }) => self.map_eq(cx, a, b)?,
            (E(u, c), other) | (other, E(u, c)) => {
                // compare element by element of the universe
                let mut acc = C(CV::Bool(false));
                for (i, x) in u.list.iter().enumerate() {
                    let hit = format!("{c} == {i}");
                    let same =
                        Self::under(cx, &hit, true, |cx| self.eq_in(cx, &C(x.clone()), other));
                    let same = match same {
                        Ok(v) => v,
                        Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                            self.check(cx, format!("{c} != {i}"), Kind::Error);
                            continue;
                        }
                        Err(m) => return Err(m),
                    };
                    let hit = B(self.t(cx, "bool", hit));
                    let both = self.and(cx, hit, same)?;
                    acc = self.or(cx, acc, both)?;
                }
                acc
            }
            (Var(..), _) | (_, Var(..)) => self.var_eq(cx, a, b)?,
            (Map { .. }, _) | (_, Map { .. }) => self.map_eq(cx, a, b)?,
            (Seq(t, c), Seq(t2, d)) if t == t2 => B(self.t(cx, "bool", format!("{c} == {d}"))),
            (Seq(t, c), Seq(t2, d)) if Self::seq_kin(t, t2) => {
                let w = Self::seq_wider(t, t2);
                let x = self.seq_cast(cx, t, c, &w);
                let y = self.seq_cast(cx, t2, d, &w);
                B(self.t(cx, "bool", format!("{x} == {y}")))
            }
            (Seq(t, c), Seq(t2, d)) => {
                // different element types: equal lengths, then equal elements up to the length
                let (la, lb) = (self.seq_len(cx, t, c), self.seq_len(cx, t2, d));
                let mut acc = self.eq_in(cx, &la, &lb)?;
                for k in 1..=Self::seq_parts(t).2.min(Self::seq_parts(t2).2) {
                    let k = C(CV::Int(k as i64));
                    acc = self.and_eq(cx, acc, |cx| {
                        let inside = self.arith(cx, "<=", k.clone(), la.clone())?;
                        let same = self.and_eq(cx, inside.clone(), |cx| {
                            let x = self.seq_at(cx, t, c, &k)?;
                            let y = self.seq_at(cx, t2, d, &k)?;
                            self.eq_in(cx, &x, &y)
                        })?;
                        let outside = self.not(cx, inside)?;
                        self.or(cx, outside, same)
                    })?;
                }
                acc
            }
            (Seq(t, c), other) | (other, Seq(t, c)) => {
                // a function whose domain is not 1..n is no sequence
                let Some(g) = seq_graph(other) else {
                    return Ok(C(CV::Bool(false)));
                };
                let n = g.len();
                let Ty::Seq { cap, .. } = &**t else {
                    unreachable!()
                };
                if n > cap.unwrap() {
                    return Ok(C(CV::Bool(false)));
                }
                let len = self.seq_len(cx, t, c);
                let mut acc = self.eq_in(cx, &len, &C(CV::Int(n as i64)))?;
                for (i, (_, x)) in g.iter().enumerate() {
                    acc = self.and_eq(cx, acc, |cx| {
                        let e = self.seq_at(cx, t, c, &C(CV::Int(i as i64 + 1)))?;
                        self.eq_in(cx, &e, x)
                    })?;
                }
                acc
            }
            (Set(..), _) | (_, Set(..)) => {
                return self.set_eq(cx, a, b, !self.quiet_sets.get());
            }
            (Elems(_), _) | (_, Elems(_)) if let Some(u) = self.elems_univ(&[a, b]) => {
                let x = self.to_mask(cx, a, &u)?;
                let y = self.to_mask(cx, b, &u)?;
                self.masks_eq(cx, &x, &y)?
            }
            (Elems(_) | X(_) | C(_), Elems(_) | X(_) | C(_))
                if let (Some(xs), Some(ys)) = (guarded_members(a), guarded_members(b)) =>
            {
                // members with no listing: equal sets hold each other's members
                let all: Vec<(V, V)> = xs.iter().chain(&ys).cloned().collect();
                self.guarded_norm(cx, &all, true)?;
                let mut acc = C(CV::Bool(true));
                for (from, to) in [(&xs, &ys), (&ys, &xs)] {
                    for (x, g) in from {
                        acc = self.and_eq(cx, acc, |cx| {
                            let mut hit = C(CV::Bool(false));
                            for (y, h) in to {
                                let e = self.eq_in(cx, x, y)?;
                                let e = self.and(cx, h.clone(), e)?;
                                hit = self.or(cx, hit, e)?;
                            }
                            let absent = self.not(cx, g.clone())?;
                            self.or(cx, absent, hit)
                        })?;
                    }
                }
                acc
            }
            (Elems(_), _) | (_, Elems(_)) => {
                return Err(format!(
                    "equality on a set literal whose runtime elements have no known range: {a:?} = {b:?}"
                ));
            }
            (X(_), _) | (_, X(_)) => {
                let x = self.materialize(cx, a)?;
                let y = self.materialize(cx, b)?;
                return self.eq_in(cx, &x, &y);
            }
            _ => {
                let (Some(g), Some(h)) = (graph(a), graph(b)) else {
                    return Err(format!("cannot compare {a:?} and {b:?}"));
                };
                let ka: Vec<&CV> = g.iter().map(|(k, _)| k).collect();
                let kb: Vec<&CV> = h.iter().map(|(k, _)| k).collect();
                if ka != kb {
                    return Ok(C(CV::Bool(false)));
                }
                let items: Vec<(V, V, V)> = g
                    .into_iter()
                    .zip(h)
                    .map(|((_, x), (_, y))| (C(CV::Bool(true)), x, y))
                    .collect();
                self.members_eq(cx, &items)?
            }
        })
    }

    /// Whether two sets, at least one a runtime `V::Set`, are equal, raising TLC's errors
    /// comparing their members (`set_eq_clash`) where `clash` holds; `tri` leaves them to
    /// `set_stops`, which places them exactly
    fn set_eq(&self, cx: &mut Cx, a: &V, b: &V, clash: bool) -> R<V> {
        use V::*;
        // compare over every element either side may hold, so no bit is projected
        // away; a constant side outside a lone runtime universe makes them unequal
        let u = match (a, b) {
            (Set(..), Set(..)) => self.set_univ(a, b).unwrap(),
            (Set(..), Elems(_)) | (Elems(_), Set(..)) => self
                .elems_univ(&[a, b])
                .ok_or_else(|| format!("equality on a set literal whose runtime elements have no known range: {a:?} = {b:?}"))?,
            (Set(u, _), _) | (_, Set(u, _)) => u.clone(),
            _ => unreachable!(),
        };
        if !self.fits(a, &u)? || !self.fits(b, &u)? {
            // TLC still compares their members, and stops on two it cannot compare
            if let Some(w) = self.join_univ(a, b) {
                let x = self.to_mask(cx, a, &w)?;
                let y = self.to_mask(cx, b, &w)?;
                if clash {
                    self.set_eq_clash(cx, &w, &x, &y)?;
                }
            }
            return Ok(V::C(CV::Bool(false)));
        }
        let x = self.to_mask(cx, a, &u)?;
        let y = self.to_mask(cx, b, &u)?;
        if clash {
            self.set_eq_clash(cx, &u, &x, &y)?;
        }
        self.masks_eq(cx, &x, &y)
    }

    /// Whether two aggregates are equal member by member, each item being whether both have
    /// the member and its two values, a member staged only where every one before it is
    /// equal
    fn members_eq(&self, cx: &mut Cx, items: &[(V, V, V)]) -> R<V> {
        let mut acc = V::C(CV::Bool(true));
        for (has, x, y) in items {
            acc = self.and_eq(cx, acc, |cx| {
                self.where_has(cx, has, |cx| self.eq_in(cx, x, y))
            })?;
        }
        Ok(acc)
    }

    /// TLA+'s `a = b` as TLC evaluates it, as whether TLC stops on it and otherwise its value,
    /// so an aggregate can tell a member that differs from one TLC stops on
    fn tri(&self, cx: &mut Cx, a: &V, b: &V) -> R<Tri> {
        use V::*;
        // the arena raises TLC's errors comparing interned values
        if Self::any_h(a, b) {
            return Ok(Tri::val(self.h_eq(cx, a, b)?));
        }
        let no = || C(CV::Bool(false));
        if let (Some(x), Some(y)) = (top(a), top(b))
            && let Some(c) = clash(x, y)
        {
            return Ok(match c {
                Clash::Error => Tri::stop(),
                Clash::Unequal => Tri::val(no()),
            });
        }
        // a map raises TLC's errors where it is compared, which `tri` is staged under
        if matches!(a, Map { .. }) || matches!(b, Map { .. }) {
            return Ok(Tri::val(self.map_eq(cx, a, b)?));
        }
        if (matches!(a, Var(..)) || matches!(b, Var(..)))
            && !matches!((a, b), (E(..), _) | (_, E(..)))
        {
            return self.var_tri(cx, a, b);
        }
        // a sparse set, or a function over a runtime set, compares as `sp_eq` and `rtfun_eq`
        // compare it, which raise the errors TLC stops on as checks of their own
        if matches!(a, Sparse(..) | RtFun(..)) || matches!(b, Sparse(..) | RtFun(..)) {
            return Ok(Tri::val(self.eq_in(cx, a, b)?));
        }
        Ok(match (a, b) {
            (C(x), C(y)) => match cv_tlc_eq(x, y, &self.order) {
                Ok(e) => Tri::val(C(CV::Bool(e))),
                Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => Tri::stop(),
                Err(m) => return Err(m),
            },
            // integers and Booleans of one kind, which TLC compares by value
            (I(_) | B(_), _) | (_, I(_) | B(_)) if !matches!((a, b), (E(..), _) | (_, E(..))) => {
                Tri::val(self.eq_in(cx, a, b)?)
            }
            (E(u, c), C(x)) | (C(x), E(u, c)) => {
                // TLC compares x with the member the enum holds, which may be equal, unequal,
                // or a value it stops on, even one of the same kind such as `<<"s">>` and `<<1>>`
                let (mut same, mut stop) = (Vec::new(), Vec::new());
                for (i, y) in u.list.iter().enumerate() {
                    // TLC's `=` asks its left side, which may stop where the right would not
                    let r = if matches!(a, E(..)) {
                        cv_tlc_eq(y, x, &self.order)
                    } else {
                        cv_tlc_eq(x, y, &self.order)
                    };
                    match r {
                        Ok(true) => same.push(i),
                        Ok(false) => {}
                        Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => stop.push(i),
                        Err(m) => return Err(m),
                    }
                }
                Tri {
                    eq: self.one_of(cx, c, &same),
                    err: self.one_of(cx, c, &stop),
                }
            }
            (E(u, c), E(w, d)) if u == w => {
                let eq = B(self.t(cx, "bool", format!("{c} == {d}")));
                let mut alts = Vec::new();
                for (is, js) in self.univ_stops(u).iter() {
                    let p = self.one_of(cx, c, is);
                    let q = self.one_of(cx, d, js);
                    let both = self.and(cx, p, q)?;
                    alts.push(both);
                }
                let mut err = no();
                for x in alts {
                    err = self.or(cx, err, x)?;
                }
                Tri { eq, err }
            }
            (E(u, c), other) | (other, E(u, c)) => {
                // member by member of the universe, each where the enum holds it
                let (mut eq, mut err) = (no(), no());
                for (i, x) in u.list.iter().enumerate() {
                    let hit = B(self.t(cx, "bool", format!("{c} == {i}")));
                    let m = C(x.clone());
                    let (l, r) = if matches!(a, E(..)) {
                        (&m, other)
                    } else {
                        (other, &m)
                    };
                    let t = self.tri_where(cx, &hit, |cx| self.tri(cx, l, r))?;
                    let e = self.and(cx, hit.clone(), t.eq)?;
                    eq = self.or(cx, eq, e)?;
                    let s = self.and(cx, hit, t.err)?;
                    err = self.or(cx, err, s)?;
                }
                Tri { eq, err }
            }
            (Var(..), _) | (_, Var(..)) => self.var_tri(cx, a, b)?,
            // packed alike, the two compare as raw bits unless TLC may stop on two elements
            (Seq(t, _), Seq(t2, _))
                if (t == t2 || Self::seq_kin(t, t2)) && !self.may_stop(t) && !self.may_stop(t2) =>
            {
                Tri::val(self.eq_in(cx, a, b)?)
            }
            (Seq(t, c), Seq(t2, d)) => {
                // equal lengths, then element by element up to the length
                let (la, lb) = (self.seq_len(cx, t, c), self.seq_len(cx, t2, d));
                let same = self.eq_in(cx, &la, &lb)?;
                let n = Self::seq_parts(t).2.min(Self::seq_parts(t2).2);
                self.ordered_tri(
                    cx,
                    same,
                    n,
                    |cx, k| self.arith(cx, "<=", C(CV::Int(k as i64 + 1)), la.clone()),
                    |cx, k| {
                        let k = C(CV::Int(k as i64 + 1));
                        Ok((self.seq_at(cx, t, c, &k)?, self.seq_at(cx, t2, d, &k)?))
                    },
                )?
            }
            (Seq(t, c), other) | (other, Seq(t, c)) => {
                let Ty::Seq { cap, .. } = &**t else {
                    unreachable!()
                };
                // a function whose domain is not 1..n is no sequence, though TLC may stop on
                // comparing the two domains (see `domains_stop`)
                let Some(g) = seq_graph(other) else {
                    let Some(h) = graph(other) else {
                        return Ok(Tri::val(no()));
                    };
                    let keys: Vec<&CV> = h.iter().map(|(k, _)| k).collect();
                    let cap = cap.unwrap();
                    // the lengths whose domain 1..len TLC stops on
                    let stops: Vec<usize> = (0..=cap)
                        .filter(|&l| {
                            let idx: Vec<CV> = (1..=l as i64).map(CV::Int).collect();
                            let idx: Vec<&CV> = idx.iter().collect();
                            if matches!(a, Seq(..)) {
                                domains_stop(&idx, Shape::Tuple, &keys, Shape::of(other))
                            } else {
                                domains_stop(&keys, Shape::of(other), &idx, Shape::Tuple)
                            }
                        })
                        .collect();
                    let len = self.seq_len(cx, t, c);
                    let err = match stops[..] {
                        [] => no(),
                        // every length from the first, as one test
                        [lo, ..] if stops.len() > 1 && stops.len() == cap + 1 - lo => {
                            self.arith(cx, "<=", C(CV::Int(lo as i64)), len)?
                        }
                        _ => {
                            let mut err = no();
                            for l in stops {
                                let at = self.eq_in(cx, &len, &C(CV::Int(l as i64)))?;
                                err = self.or(cx, err, at)?;
                            }
                            err
                        }
                    };
                    return Ok(Tri { eq: no(), err });
                };
                let n = g.len();
                if n > cap.unwrap() {
                    return Ok(Tri::val(no()));
                }
                let len = self.seq_len(cx, t, c);
                let same = self.eq_in(cx, &len, &C(CV::Int(n as i64)))?;
                self.ordered_tri(
                    cx,
                    same,
                    n,
                    |_, _| Ok(C(CV::Bool(true))),
                    |cx, k| {
                        let e = self.seq_at(cx, t, c, &C(CV::Int(k as i64 + 1)))?;
                        // TLC's `=` asks its left side
                        Ok(if matches!(a, Seq(..)) {
                            (e, g[k].1.clone())
                        } else {
                            (g[k].1.clone(), e)
                        })
                    },
                )?
            }
            (Set(..), _) | (_, Set(..)) => Tri {
                eq: self.set_eq(cx, a, b, false)?,
                err: self.set_stops(cx, a, b)?,
            },
            (Elems(_), _) | (_, Elems(_)) => Tri {
                eq: self.eq_in(cx, a, b)?,
                err: self.set_stops(cx, a, b)?,
            },
            (X(_), _) | (_, X(_)) => {
                let x = self.materialize(cx, a)?;
                let y = self.materialize(cx, b)?;
                return self.tri(cx, &x, &y);
            }
            _ => {
                let (Some(g), Some(h)) = (graph(a), graph(b)) else {
                    return Err(format!("cannot compare {a:?} and {b:?}"));
                };
                let ka: Vec<&CV> = g.iter().map(|(k, _)| k).collect();
                let kb: Vec<&CV> = h.iter().map(|(k, _)| k).collect();
                if ka != kb {
                    return Ok(if domains_stop(&ka, Shape::of(a), &kb, Shape::of(b)) {
                        Tri::stop()
                    } else {
                        Tri::val(no())
                    });
                }
                let order = self.order.members(&ka);
                let items: Vec<(V, V, V)> = g
                    .into_iter()
                    .zip(h)
                    .map(|((_, x), (_, y))| (C(CV::Bool(true)), x, y))
                    .collect();
                match order {
                    Some(order) => self.members_in(cx, &items, &order)?,
                    None => self.members_tri(cx, &items)?,
                }
            }
        })
    }

    /// `c` as one of the members `ix` of its universe
    fn one_of(&self, cx: &mut Cx, c: &str, ix: &[usize]) -> V {
        match ix {
            [] => V::C(CV::Bool(false)),
            [i] => V::B(self.t(cx, "bool", format!("{c} == {i}"))),
            _ => {
                let mut ix = ix.to_vec();
                ix.sort_unstable();
                ix.dedup();
                // runs of three or more as ranges, so a large group stays one short test
                let mut pats = Vec::new();
                let mut k = 0;
                while k < ix.len() {
                    let mut end = k;
                    while end + 1 < ix.len() && ix[end + 1] == ix[end] + 1 {
                        end += 1;
                    }
                    if end - k >= 2 {
                        pats.push(format!("{}..={}", ix[k], ix[end]));
                    } else {
                        pats.extend(ix[k..=end].iter().map(|i| i.to_string()));
                    }
                    k = end + 1;
                }
                V::B(self.t(cx, "bool", format!("matches!({c}, {})", pats.join(" | "))))
            }
        }
    }

    /// The pairs of members of `u` TLC stops on comparing (see `stop_rows`)
    fn univ_stops(&self, u: &Rc<Univ>) -> StopRows {
        let key = Rc::as_ptr(u) as usize;
        if let Some((_, r)) = self.stops.borrow().get(&key) {
            return r.clone();
        }
        let all = || u.list.iter().enumerate();
        let r = Rc::new(stop_rows(all(), all(), &u.list, &u.list, &self.order));
        self.stops.borrow_mut().insert(key, (u.clone(), r.clone()));
        r
    }

    /// Whether TLC may stop on comparing two values of type `t`
    fn may_stop(&self, t: &Ty) -> bool {
        match t {
            Ty::Int { .. } | Ty::Bool => false,
            Ty::Enum(u) | Ty::Set(u) => !self.univ_stops(u).is_empty(),
            Ty::Rec(fs) | Ty::Var { fields: fs, .. } => fs.iter().any(|(_, t)| self.may_stop(t)),
            Ty::Fun(fs) => fs.iter().any(|(_, t)| self.may_stop(t)),
            Ty::Seq { elem, .. } | Ty::Sparse { elem, .. } => self.may_stop(elem),
            // a map's keys and values are compared by `map_eq`, which raises its own errors
            Ty::Map { .. } => true,
            // the arena raises TLC's errors comparing interned values
            Ty::Dyn => true,
        }
    }

    /// `f` staged where `guard` holds, an evaluation error it raises being TLC's stop there
    fn tri_where(&self, cx: &mut Cx, guard: &V, f: impl FnOnce(&mut Cx) -> R<Tri>) -> R<Tri> {
        let r = match guard {
            // never read where the guard fails
            V::C(CV::Bool(false)) => return Ok(Tri::val(V::C(CV::Bool(true)))),
            V::C(_) => f(cx),
            _ => {
                let g = bv(guard)?;
                Self::under(cx, &g, true, f)
            }
        };
        match r {
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => Ok(Tri::stop()),
            r => r,
        }
    }

    /// Members TLC compares in order, stopping at the first that differs or that it cannot
    /// compare, after `same` (such as equal lengths): member `k` is compared where `has(k)`,
    /// its values `vals(k)` staged only where every member before it is equal, so an error
    /// past the first difference is never raised and one before it is never masked
    fn ordered_tri(
        &self,
        cx: &mut Cx,
        same: V,
        n: usize,
        mut has: impl FnMut(&mut Cx, usize) -> R<V>,
        mut vals: impl FnMut(&mut Cx, usize) -> R<(V, V)>,
    ) -> R<Tri> {
        let (mut eq, mut err) = (same, V::C(CV::Bool(false)));
        for k in 0..n {
            if matches!(eq, V::C(CV::Bool(false))) {
                break;
            }
            let h = has(cx, k)?;
            let guard = self.and(cx, eq.clone(), h.clone())?;
            let t = self.tri_where(cx, &guard, |cx| {
                let (x, y) = vals(cx, k)?;
                self.tri(cx, &x, &y)
            })?;
            let stop = self.and(cx, guard, t.err)?;
            err = self.or(cx, err, stop)?;
            let lacks = self.not(cx, h)?;
            let fine = self.or(cx, lacks, t.eq)?;
            eq = self.and(cx, eq, fine)?;
        }
        Ok(Tri { eq, err })
    }

    /// Members in an order not known here, such as the fields of a function on model
    /// values: each item is whether both have the member and its two values. TLC may reach
    /// any member first, so one it cannot compare is its error wherever both have it, even
    /// where another member differs
    fn members_tri(&self, cx: &mut Cx, items: &[(V, V, V)]) -> R<Tri> {
        let (mut eq, mut err) = (V::C(CV::Bool(true)), V::C(CV::Bool(false)));
        for (has, x, y) in items {
            let m = self.tri_where(cx, has, |cx| self.tri(cx, x, y))?;
            let lacks = self.not(cx, has.clone())?;
            let fine = self.or(cx, lacks, m.eq)?;
            eq = self.and(cx, eq, fine)?;
            let stop = self.and(cx, has.clone(), m.err)?;
            err = self.or(cx, err, stop)?;
        }
        Ok(Tri { eq, err })
    }

    /// Members TLC compares in the order `order` gives their positions in `items` (see
    /// `members_tri`)
    fn members_in(&self, cx: &mut Cx, items: &[(V, V, V)], order: &[usize]) -> R<Tri> {
        self.ordered_tri(
            cx,
            V::C(CV::Bool(true)),
            order.len(),
            |_, k| Ok(items[order[k]].0.clone()),
            |_, k| Ok((items[order[k]].1.clone(), items[order[k]].2.clone())),
        )
    }

    /// Where TLC stops comparing two sets. Of equal size, TLC sorts both and compares
    /// their elements pairwise in order, stopping at the first pair that differs, so it
    /// stops where that pair is one it cannot compare, such as `0` and `"s"` in `{0} =
    /// {"s"}` or `<<0, 0>>` and `<<0, "s">>` in `{<<0, 0>>, <<1, 0>>} = {<<0, "s">>, <<1,
    /// "s">>}`. Over both sides' elements in TLC's order, the pair is the first element
    /// either holds from the first value only one holds on, as every value before is held
    /// by both or neither. Where that order is not known, any pair the two hold that TLC
    /// stops on raises the error
    fn set_stops(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        type Words = Option<Vec<(String, u64)>>;
        let (a, b) = (self.materialize(cx, a)?, self.materialize(cx, b)?);
        // a side's elements, and for a runtime set its words, an element's bit set where the
        // set may hold it
        let side = |v: &V| -> Option<(Vec<CV>, Words)> {
            match v {
                V::C(c) => Some((c.elems().ok()?, None)),
                V::Set(u, ws) => Some((u.list.clone(), Some(ws.clone()))),
                _ => None,
            }
        };
        let (Some((xs, wa)), Some((ys, wb))) = (side(&a), side(&b)) else {
            return Ok(V::C(CV::Bool(false)));
        };
        let may = |w: &Words, i: usize| {
            w.as_ref()
                .is_none_or(|ws| ws[i / 64].1 >> (i % 64) & 1 == 1)
        };
        let pa: Vec<(usize, &CV)> = xs
            .iter()
            .enumerate()
            .filter(|&(i, _)| may(&wa, i))
            .collect();
        let pb: Vec<(usize, &CV)> = ys
            .iter()
            .enumerate()
            .filter(|&(i, _)| may(&wb, i))
            .collect();
        // TLC sorts both sets first, which stops on two elements one holds that it cannot
        // compare, whatever the other holds
        let mut sorting = V::C(CV::Bool(false));
        for (p, w, all) in [(&pa, &wa, &xs), (&pb, &wb, &ys)] {
            for (is, js) in stop_rows(p.iter().copied(), p.iter().copied(), all, all, &self.order) {
                let two = self.two_held(cx, w, &is, &js)?;
                sorting = self.or(cx, sorting, two)?;
            }
        }
        let stops = stop_rows(
            pa.iter().copied(),
            pb.iter().copied(),
            &xs,
            &ys,
            &self.order,
        );
        if stops.is_empty() {
            return Ok(sorting);
        }
        let (na, nb) = (self.card(cx, &a)?, self.card(cx, &b)?);
        let size = self.eq_in(cx, &na, &nb)?;
        // the values either side may hold, in TLC's order, each with its index on each side
        let mut joint: BTreeMap<&CV, (Option<usize>, Option<usize>)> = BTreeMap::new();
        for &(i, x) in &pa {
            joint.entry(x).or_default().0 = Some(i);
        }
        for &(j, y) in &pb {
            joint.entry(y).or_default().1 = Some(j);
        }
        let values: Vec<&CV> = joint.keys().copied().collect();
        let Some(order) = self.order.members(&values) else {
            let mut err = V::C(CV::Bool(false));
            for (is, js) in &stops {
                let p = self.any_in(cx, &wa, is);
                let q = self.any_in(cx, &wb, js);
                let both = self.and(cx, p, q)?;
                err = self.or(cx, err, both)?;
            }
            let err = self.and(cx, size, err)?;
            return self.or(cx, sorting, err);
        };
        // per index on each side, whether it is that side's element of the first pair that
        // differs
        let (mut first_a, mut first_b) = (HashMap::new(), HashMap::new());
        let (mut alike, mut ok_a, mut ok_b) = (
            V::C(CV::Bool(true)),
            V::C(CV::Bool(true)),
            V::C(CV::Bool(true)),
        );
        for k in order {
            let (ia, ib) = joint[values[k]];
            let has_a = match ia {
                Some(i) => self.any_in(cx, &wa, &[i]),
                None => V::C(CV::Bool(false)),
            };
            let has_b = match ib {
                Some(j) => self.any_in(cx, &wb, &[j]),
                None => V::C(CV::Bool(false)),
            };
            let same = self.eq_in(cx, &has_a, &has_b)?;
            let next = self.and(cx, alike, same)?;
            let past = self.not(cx, next.clone())?;
            for (i, has, ok, first) in [
                (ia, has_a, &mut ok_a, &mut first_a),
                (ib, has_b, &mut ok_b, &mut first_b),
            ] {
                if let Some(i) = i {
                    let here = self.and(cx, has.clone(), past.clone())?;
                    let here = self.and(cx, here, ok.clone())?;
                    first.insert(i, here);
                }
                // every element this side holds so far is before the first difference
                let lacks = self.not(cx, has)?;
                let fine = self.or(cx, lacks, next.clone())?;
                *ok = self.and(cx, ok.clone(), fine)?;
            }
            alike = next;
        }
        let mut err = V::C(CV::Bool(false));
        for (is, js) in &stops {
            let mut p = V::C(CV::Bool(false));
            for i in is {
                p = self.or(cx, p, first_a[i].clone())?;
            }
            let mut q = V::C(CV::Bool(false));
            for j in js {
                q = self.or(cx, q, first_b[j].clone())?;
            }
            let both = self.and(cx, p, q)?;
            err = self.or(cx, err, both)?;
        }
        let err = self.and(cx, size, err)?;
        self.or(cx, sorting, err)
    }

    /// Whether a set holds two distinct members, one of `is` and one of `js`, of its universe,
    /// `ws` as for `any_in`
    fn two_held(
        &self,
        cx: &mut Cx,
        ws: &Option<Vec<(String, u64)>>,
        is: &[usize],
        js: &[usize],
    ) -> R<V> {
        let (i_only, j_only, both): (Vec<usize>, Vec<usize>, Vec<usize>) = (
            is.iter().copied().filter(|i| !js.contains(i)).collect(),
            js.iter().copied().filter(|j| !is.contains(j)).collect(),
            is.iter().copied().filter(|i| js.contains(i)).collect(),
        );
        // a member only of `is` with any of `js`, or one of both with one only of `js`
        let (p, q) = (self.any_in(cx, ws, &i_only), self.any_in(cx, ws, js));
        let mut out = self.and(cx, p, q)?;
        let (p, q) = (self.any_in(cx, ws, &both), self.any_in(cx, ws, &j_only));
        let pq = self.and(cx, p, q)?;
        out = self.or(cx, out, pq)?;
        // or two members of both
        let mut seen = V::C(CV::Bool(false));
        for k in both {
            let has = self.any_in(cx, ws, &[k]);
            let pair = self.and(cx, seen.clone(), has.clone())?;
            out = self.or(cx, out, pair)?;
            seen = self.or(cx, seen, has)?;
        }
        Ok(out)
    }

    /// Whether a set holds any of the members `ix` of its universe: a constant set (`ws`
    /// None) holds all of them, and a runtime set those whose bits its words `ws` set
    fn any_in(&self, cx: &mut Cx, ws: &Option<Vec<(String, u64)>>, ix: &[usize]) -> V {
        let Some(ws) = ws else {
            return V::C(CV::Bool(!ix.is_empty()));
        };
        let mut masks = vec![0u64; ws.len()];
        for &i in ix {
            masks[i / 64] |= 1 << (i % 64);
        }
        let parts: Vec<String> = ws
            .iter()
            .zip(&masks)
            .filter(|((_, may), m)| may & **m != 0)
            // parenthesized, since Rust will not chain `!=` across the words' `|`
            .map(|((w, may), m)| format!("(({w} & {:#x}u64) != 0)", may & m))
            .collect();
        if parts.is_empty() {
            return V::C(CV::Bool(false));
        }
        V::B(self.t(cx, "bool", parts.join(" | ")))
    }

    /// `has => f`, with `f` staged only where `has` holds
    fn where_has(&self, cx: &mut Cx, has: &V, f: impl FnOnce(&mut Cx) -> R<V>) -> R<V> {
        match has {
            V::C(CV::Bool(false)) => Ok(V::C(CV::Bool(true))),
            V::C(_) => f(cx),
            _ => {
                let g = bv(has)?;
                let e = Self::under(cx, &g, true, f)?;
                let lacks = self.not(cx, has.clone())?;
                self.or(cx, lacks, e)
            }
        }
    }

    /// `acc /\ next`, with `next` staged only where `acc` holds, as TLC compares an aggregate
    /// member by member and stops at the first that differs: an evaluation error in `next`
    /// is raised only where every member before it was equal
    fn and_eq(&self, cx: &mut Cx, acc: V, next: impl FnOnce(&mut Cx) -> R<V>) -> R<V> {
        match &acc {
            V::C(CV::Bool(false)) => Ok(acc),
            V::C(CV::Bool(true)) => next(cx),
            _ => {
                let g = bv(&acc)?;
                match Self::under(cx, &g, true, next) {
                    Ok(v) => self.and(cx, acc, v),
                    Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                        self.check(cx, format!("!({g})"), Kind::Error);
                        Ok(V::C(CV::Bool(false)))
                    }
                    Err(m) => Err(m),
                }
            }
        }
    }

    /// Whether two bitsets over one universe are equal
    fn masks_eq(&self, cx: &mut Cx, x: &[(String, u64)], y: &[(String, u64)]) -> R<V> {
        let parts: Vec<String> = x
            .iter()
            .zip(y)
            .filter(|((_, m), (_, n))| m | n != 0)
            .map(|((p, _), (q, _))| format!("({p} == {q})"))
            .collect();
        if parts.is_empty() {
            return Ok(V::C(CV::Bool(true)));
        }
        Ok(V::B(self.t(cx, "bool", parts.join(" & "))))
    }

    /// Whether a constant set's elements all lie in `u` (runtime sets are checked when built)
    fn fits(&self, v: &V, u: &Univ) -> R<bool> {
        Ok(match v {
            V::C(c) => c.elems()?.iter().all(|x| u.idx.contains_key(x)),
            _ => true,
        })
    }

    /// Whether a record whose field set is `shape` (a constant set of names or an index into
    /// a universe of them) has field `f`
    fn has_field(&self, cx: &mut Cx, shape: &V, f: &str) -> R<V> {
        let name = CV::Str(f.to_string());
        Ok(match shape {
            V::C(atom) if crate::ty::is_atom_shape(atom) => V::C(CV::Bool(false)),
            V::C(names) => V::C(CV::Bool(name.member(names)?)),
            V::E(u, c) => {
                let has: Vec<String> = u
                    .list
                    .iter()
                    .enumerate()
                    .filter(|(_, sh)| name.member(sh).unwrap_or(false))
                    .map(|(i, _)| i.to_string())
                    .collect();
                if has.len() == u.len() {
                    V::C(CV::Bool(true))
                } else if has.is_empty() {
                    V::C(CV::Bool(false))
                } else {
                    V::B(self.t(cx, "bool", format!("matches!({c}, {})", has.join(" | "))))
                }
            }
            _ => return Err(format!("field set {shape:?}")),
        })
    }

    /// The two sides of an equality where one is a variant record, as their field sets and
    /// fields; Err where TLC stops on comparing them, and None where they are simply unequal
    fn var_sides(a: &V, b: &V) -> Result<Option<VarSides>, ()> {
        let parts = |v: &V| match v {
            // the empty function, `<<>>` as TLC writes it, is a function with no fields, so it
            // differs from every record by its domain
            V::C(CV::Tup(xs)) if xs.is_empty() => Ok(Some((V::C(CV::set(vec![])), vec![]))),
            V::Tup(xs) if xs.is_empty() => Ok(Some((V::C(CV::set(vec![])), vec![]))),
            V::Var(..) | V::Rec(_) | V::Fun(_) | V::C(_) | V::Tup(_) | V::Seq(..) => {
                Ok(rec_parts(v))
            }
            _ => Err(()),
        };
        // TLC finds a record unequal to an untyped model value and stops on comparing it with
        // anything else that is not a record, such as an integer, a typed model value or a
        // function on other keys
        let untyped = |v: &V| matches!(v, V::C(CV::Model(m)) if model_type(m).is_none());
        match (parts(a)?, parts(b)?) {
            (Some(x), Some(y)) => Ok(Some((x, y))),
            _ if untyped(a) || untyped(b) => Ok(None),
            _ => Err(()),
        }
    }

    /// The fields two records of field sets `sa` and `sb`, the same where `same`, both have,
    /// as their names and items for `members_tri`
    fn shared_fields(
        &self,
        cx: &mut Cx,
        same: &V,
        (sa, fa): &(V, Vec<(String, V)>),
        fb: &[(String, V)],
    ) -> R<(Vec<CV>, Vec<Member>)> {
        let (mut names, mut items) = (Vec::new(), Vec::new());
        for (n, x) in fa {
            let Some((_, y)) = fb.iter().find(|(m, _)| m == n) else {
                continue;
            };
            // with the same field set, the field is in both or in neither
            let has = self.has_field(cx, sa, n)?;
            let has = self.and(cx, same.clone(), has)?;
            if !matches!(has, V::C(CV::Bool(false))) {
                names.push(CV::Str(n.clone()));
                items.push((has, x.clone(), y.clone()));
            }
        }
        Ok((names, items))
    }

    /// Equality where a side is a variant record: the same field set, and the same value in
    /// each field that set has, so a field the records lack is never compared
    fn var_eq(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        if matches!(a, V::Map { .. }) || matches!(b, V::Map { .. }) {
            return self.map_eq(cx, a, b);
        }
        let sides = match Self::var_sides(a, b) {
            Ok(sides) => sides,
            // unequal where the variant is a model value; `var_tri` raises TLC's error where
            // it is a record
            Err(()) if self.var_record(cx, a, b).is_some() => None,
            Err(()) => return Err(clash_error(a, b)),
        };
        let Some((x, (sb, fb))) = sides else {
            return Ok(V::C(CV::Bool(false)));
        };
        let same = self.eq_in(cx, &x.0, &sb)?;
        let (_, items) = self.shared_fields(cx, &same, &x, &fb)?;
        let fields = self.members_eq(cx, &items)?;
        self.and(cx, same, fields)
    }

    /// `var_eq` as TLC evaluates it, field by field in TLC's order of their names
    fn var_tri(&self, cx: &mut Cx, a: &V, b: &V) -> R<Tri> {
        let Ok(sides) = Self::var_sides(a, b) else {
            if let Some(t) = self.var_const_tri(cx, a, b)? {
                return Ok(t);
            }
            // a variant that may be a model value instead is unequal to a value of another
            // kind where it is one, and TLC stops on comparing it where it is a record
            return Ok(match self.var_record(cx, a, b) {
                Some(rec) => Tri {
                    eq: V::C(CV::Bool(false)),
                    err: rec,
                },
                None => Tri::stop(),
            });
        };
        let Some((x, (sb, fb))) = sides else {
            return Ok(Tri::val(V::C(CV::Bool(false))));
        };
        let same = self.eq_in(cx, &x.0, &sb)?;
        let (names, items) = self.shared_fields(cx, &same, &x, &fb)?;
        let names: Vec<&CV> = names.iter().collect();
        let fields = match self.order.members(&names) {
            Some(order) => self.members_in(cx, &items, &order)?,
            None => self.members_tri(cx, &items)?,
        };
        Ok(Tri {
            eq: self.and(cx, same, fields.eq)?,
            err: fields.err,
        })
    }

    /// TLC's `a = b` where one side is a variant record and the other a value that is no
    /// record, a constant, a tuple or a packed sequence, taken per field set the variant may
    /// have as TLC compares a value of that domain with the other: FALSE or TLC's error by
    /// side and size, as `<<1, 2>> = [f |-> 0]` is FALSE while `[f |-> 0] = <<1, 2>>` and
    /// `<<0>> = [f |-> 0]` stop TLC. A runtime tuple stands as one of its length, and a
    /// sequence as one of each length it may have, their elements never compared, as no
    /// record's field name is an integer. None for other sides, or where the outcome depends
    /// on the fields' or elements' values
    fn var_const_tri(&self, cx: &mut Cx, a: &V, b: &V) -> R<Option<Tri>> {
        let (u, c, other, var_left) = match (a, b) {
            (V::Var(u, c, _), V::C(_) | V::Tup(_) | V::Seq(..)) => (u, c, b, true),
            (V::C(_) | V::Tup(_) | V::Seq(..), V::Var(u, c, _)) => (u, c, a, false),
            _ => return Ok(None),
        };
        /// A value the other side may be
        enum Other<'c> {
            Const(&'c CV),
            /// A tuple of this length, its elements never compared
            Len(usize),
        }
        // each value the other side may be, where it is that one
        let others: Vec<(V, Other)> = match other {
            V::C(k) => vec![(V::C(CV::Bool(true)), Other::Const(k))],
            V::Tup(xs) => vec![(V::C(CV::Bool(true)), Other::Len(xs.len()))],
            V::Seq(t, sc) => {
                let Ty::Seq { cap: Some(cap), .. } = &**t else {
                    return Ok(None);
                };
                let len = self.seq_len(cx, t, sc);
                let mut out = Vec::new();
                for n in 0..=*cap {
                    let at = self.eq(cx, &len, &V::C(CV::Int(n as i64)))?;
                    out.push((at, Other::Len(n)));
                }
                out
            }
            _ => unreachable!(),
        };
        let outcome = |sh: &CV, other: &Other, filler: &CV| -> Option<bool> {
            let k = match other {
                Other::Const(k) => (*k).clone(),
                Other::Len(n) => CV::Tup(vec![filler.clone(); *n]),
            };
            let k = &k;
            let rep = match sh {
                CV::Set(names) => CV::Rec(
                    names
                        .iter()
                        .map(|n| match n {
                            CV::Str(n) => Some((n.clone(), filler.clone())),
                            _ => None,
                        })
                        .collect::<Option<_>>()?,
                ),
                atom => atom.clone(),
            };
            let r = if var_left {
                cv_tlc_eq(&rep, k, &self.order)
            } else {
                cv_tlc_eq(k, &rep, &self.order)
            };
            match r {
                Ok(true) => None,
                Ok(false) => Some(false),
                Err(_) => Some(true),
            }
        };
        let mut err = V::C(CV::Bool(false));
        for (at, o) in &others {
            if matches!(at, V::C(CV::Bool(false))) {
                continue;
            }
            let mut stops = Vec::new();
            for (i, sh) in u.list.iter().enumerate() {
                // the domains decide when two fillers of different kinds agree
                let Some(stop) = outcome(sh, o, &CV::Int(0)) else {
                    return Ok(None);
                };
                if outcome(sh, o, &CV::Str(String::new())) != Some(stop) {
                    return Ok(None);
                }
                if stop {
                    stops.push(i.to_string());
                }
            }
            let here = match stops.len() {
                0 => continue,
                n if n == u.list.len() => V::C(CV::Bool(true)),
                _ => V::B(self.t(cx, "bool", format!("matches!({c}, {})", stops.join(" | ")))),
            };
            let here = self.and(cx, at.clone(), here)?;
            err = self.or(cx, err, here)?;
        }
        Ok(Some(Tri {
            eq: V::C(CV::Bool(false)),
            err,
        }))
    }

    /// For a side of `a = b` that is a variant record that may be an untyped model value
    /// instead: whether it is a record. None when neither side is one
    fn var_record(&self, cx: &mut Cx, a: &V, b: &V) -> Option<V> {
        let v = [a, b].into_iter().find(|v| self.holds_record(v))?;
        self.is_record(cx, v)
    }

    /// Whether `v` is a variant record that may be an untyped model value instead
    fn holds_record(&self, v: &V) -> bool {
        matches!(v, V::Var(u, ..) if u.list.iter().any(crate::ty::is_atom_shape))
    }

    /// For a variant record that may be an untyped model value instead: whether it is a
    /// record. None for any other value
    fn is_record(&self, cx: &mut Cx, v: &V) -> Option<V> {
        let V::Var(u, c, _) = v else {
            return None;
        };
        if !self.holds_record(v) {
            return None;
        }
        let recs: Vec<String> = u
            .list
            .iter()
            .enumerate()
            .filter(|(_, sh)| !crate::ty::is_atom_shape(sh))
            .map(|(i, _)| i.to_string())
            .collect();
        Some(if recs.is_empty() {
            V::C(CV::Bool(false))
        } else {
            V::B(self.t(cx, "bool", format!("matches!({c}, {})", recs.join(" | "))))
        })
    }

    /// A variant record `x` in the record set `[n : s, ...]`, tested per field set `x` may
    /// have as TLC tests it: false for another number of fields, else field by field in
    /// name order, false at the first name that differs or value outside its set, so a
    /// value is tested only where every test before it held
    fn var_in_rec_set(&self, cx: &mut Cx, x: &V, fs: &[(String, V)]) -> R<V> {
        let (shape, rf) = rec_parts(x).ok_or_else(|| format!("{x:?} is not a record"))?;
        let mut fs: Vec<&(String, V)> = fs.iter().collect();
        fs.sort_by(|a, b| a.0.cmp(&b.0));
        let shapes = match &shape {
            V::E(u, _) => u.list.clone(),
            V::C(c) => vec![c.clone()],
            _ => unreachable!(),
        };
        let mut acc = V::C(CV::Bool(false));
        // a model value a variant record may hold is in no record set
        for sh in shapes
            .into_iter()
            .filter(|sh| !crate::ty::is_atom_shape(sh))
        {
            let names = sh.elems()?;
            let mut ok = self.eq(cx, &shape, &V::C(sh.clone()))?;
            if names.len() != fs.len() {
                continue;
            }
            for (have, (n, s)) in names.iter().zip(&fs) {
                if matches!(ok, V::C(CV::Bool(false))) || *have != CV::Str(n.clone()) {
                    ok = V::C(CV::Bool(false));
                    break;
                }
                let (_, v) = rf.iter().find(|(m, _)| m == n).ok_or("field of no shape")?;
                let inside = match &ok {
                    V::B(g) => Self::under(cx, g, true, |cx| self.mem(cx, v, s))?,
                    _ => self.mem(cx, v, s)?,
                };
                ok = self.and(cx, ok, inside)?;
            }
            acc = self.or(cx, acc, ok)?;
        }
        Ok(acc)
    }

    /// IF c THEN a ELSE b where a side is a variant record: the chosen field set, and each
    /// field from the side that has it, or from both when both may
    fn var_select(&self, cx: &mut Cx, c: &V, cs: &str, a: &V, b: &V) -> R<V> {
        // one of several untyped model values is its own field set, with no fields
        let parts = |v: &V| match v {
            V::E(u, _)
                if u.list
                    .iter()
                    .all(|x| matches!(x, CV::Model(m) if model_type(m).is_none())) =>
            {
                Some((v.clone(), vec![]))
            }
            _ => rec_parts(v),
        };
        let (Some((sa, fa)), Some((sb, fb))) = (parts(a), parts(b)) else {
            // a value of another kind, such as a tuple, joins the variant record as one of
            // the values either side may be
            return self.enum_select(cx, cs, a, b);
        };
        let mut list = Vec::new();
        for sh in [&sa, &sb] {
            match sh {
                V::E(w, _) => list.extend(w.list.iter().cloned()),
                V::C(x) => list.push(x.clone()),
                _ => unreachable!(),
            }
        }
        let CV::Set(list) = CV::set(list) else {
            unreachable!()
        };
        let u = Rc::new(Univ::new(list));
        let x = self.enum_code(cx, &sa, &u)?;
        let y = self.enum_code(cx, &sb, &u)?;
        let code = self.t(cx, "u64", format!("if {cs} {{ {x} }} else {{ {y} }}"));
        let mut names: Vec<&String> = fa.iter().chain(&fb).map(|(n, _)| n).collect();
        names.sort();
        names.dedup();
        let mut out = Vec::new();
        for n in names {
            let x = fa.iter().find(|(m, _)| m == n).map(|(_, v)| v.clone());
            let y = fb.iter().find(|(m, _)| m == n).map(|(_, v)| v.clone());
            let v = match (x, y) {
                (Some(x), Some(y)) => self.select(cx, c, x, y)?,
                (Some(v), None) | (None, Some(v)) => v,
                (None, None) => unreachable!(),
            };
            out.push((n.clone(), v));
        }
        Ok(mk_var(u, code, out))
    }

    /// IF c THEN a ELSE b as one of the values either side may be
    fn enum_select(&self, cx: &mut Cx, cs: &str, a: &V, b: &V) -> R<V> {
        let fail = || format!("cannot select between {a:?} and {b:?}");
        let mut list = possible(self, a).ok_or_else(fail)?;
        list.extend(possible(self, b).ok_or_else(fail)?);
        let CV::Set(list) = CV::set(list) else {
            unreachable!()
        };
        let u = Rc::new(Univ::new(list));
        let x = Self::under(cx, cs, true, |cx| self.enum_code(cx, a, &u))?;
        let y = Self::under(cx, cs, false, |cx| self.enum_code(cx, b, &u))?;
        let code = self.t(cx, "u64", format!("if {cs} {{ {x} }} else {{ {y} }}"));
        Ok(V::E(u, code))
    }

    /// IF c THEN a ELSE b, with c a runtime boolean
    pub fn select(&self, cx: &mut Cx, c: &V, a: V, b: V) -> R<V> {
        use V::*;
        let cs = match c {
            C(CV::Bool(true)) => return Ok(a),
            C(CV::Bool(false)) => return Ok(b),
            _ => bv(c)?,
        };
        if Self::any_h(&a, &b) {
            // each arm interned where it is taken, so its errors hold only there
            let x = Self::under(cx, &cs, true, |cx| self.lift(cx, &a))?;
            let y = Self::under(cx, &cs, false, |cx| self.lift(cx, &b))?;
            return Ok(H(self.t(
                cx,
                "u32",
                format!("if {cs} {{ {x} }} else {{ {y} }}"),
            )));
        }
        if let (C(x), C(y)) = (&a, &b)
            && x == y
        {
            return Ok(a);
        }
        Ok(match (&a, &b) {
            (I(_) | C(CV::Int(_)), I(_) | C(CV::Int(_))) => {
                let r = self
                    .irange(&a)
                    .zip(self.irange(&b))
                    .map(|((alo, ahi), (blo, bhi))| (alo.min(blo), ahi.max(bhi)));
                self.ti(
                    cx,
                    format!("if {cs} {{ {} }} else {{ {} }}", iv(&a)?, iv(&b)?),
                    r,
                )
            }
            (B(_) | C(CV::Bool(_)), B(_) | C(CV::Bool(_))) => B(self.t(
                cx,
                "bool",
                format!("if {cs} {{ {} }} else {{ {} }}", bv(&a)?, bv(&b)?),
            )),
            (Var(..), _) | (_, Var(..)) => self.var_select(cx, c, &cs, &a, &b)?,
            (Map { .. }, _) | (_, Map { .. }) => self.map_select(cx, c, a, b)?,
            (Sparse(..), _) | (_, Sparse(..)) => {
                let (a, b) = (self.materialize(cx, &a)?, self.materialize(cx, &b)?);
                self.sp_select(cx, &cs, &a, &b)?
            }
            (RtFun(..), _) | (_, RtFun(..)) => self.rtfun_select(cx, c, &a, &b)?,
            (X(sx), _) | (_, X(sx)) if matches!(**sx, SetX::Guarded(_)) => {
                self.guarded_select(cx, c, &a, &b)?
            }
            (E(..), _) | (_, E(..)) => {
                // the two sides can come from different universes: select in their union
                let u = match (&a, &b) {
                    (E(u, _), E(w, _)) if u == w => u.clone(),
                    _ => {
                        let mut list = Vec::new();
                        for v in [&a, &b] {
                            match v {
                                E(w, _) => list.extend(w.list.iter().cloned()),
                                C(x) => list.push(x.clone()),
                                _ => list.extend(possible(self, v).ok_or_else(|| {
                                    format!("cannot select between {a:?} and {b:?}")
                                })?),
                            }
                        }
                        let CV::Set(list) = CV::set(list) else {
                            unreachable!()
                        };
                        Rc::new(Univ::new(list))
                    }
                };
                let x = self.enum_code(cx, &a, &u)?;
                let y = self.enum_code(cx, &b, &u)?;
                E(
                    u,
                    self.t(cx, "u64", format!("if {cs} {{ {x} }} else {{ {y} }}")),
                )
            }
            (C(CV::Str(_) | CV::Model(_)), C(CV::Str(_) | CV::Model(_))) => {
                let CV::Set(list) = CV::set(vec![
                    if let C(x) = &a {
                        x.clone()
                    } else {
                        unreachable!()
                    },
                    if let C(y) = &b {
                        y.clone()
                    } else {
                        unreachable!()
                    },
                ]) else {
                    unreachable!()
                };
                let u = Rc::new(Univ::new(list));
                let x = self.enum_code(cx, &a, &u)?;
                let y = self.enum_code(cx, &b, &u)?;
                E(
                    u,
                    self.t(cx, "u64", format!("if {cs} {{ {x} }} else {{ {y} }}")),
                )
            }
            (Seq(t, _), _) | (_, Seq(t, _)) => {
                // the wider of two sequence types, so neither branch's cast checks a length
                let t = match (&a, &b) {
                    (Seq(x, _), Seq(y, _)) if Self::seq_kin(x, y) => Self::seq_wider(x, y),
                    // different element types: one holding both arms' elements, when it fits
                    (Seq(x, _), Seq(y, _)) => Self::ty_join(x, y)
                        .filter(|j| {
                            let room = Word::of(x).room().max(Word::of(y).room());
                            j.width().is_ok_and(|w| w <= room) && elem_fits_word(j)
                        })
                        .map(Rc::new)
                        .ok_or_else(|| {
                            format!("IF between sequences of types {x:?} and {y:?} with no common packed type")
                        })?,
                    _ => t.clone(),
                };
                // a literal arm with an element that type's elements cannot hold widens them
                let t = [&a, &b]
                    .into_iter()
                    .filter(|v| !matches!(v, Seq(..)))
                    .filter_map(seq_graph)
                    .flatten()
                    .fold(t, |t, (_, x)| self.seq_holding(&t, &x));
                // a literal arm longer than that type widens it, so the store checks the
                // length against the variable's own bound and a CONSTRAINT prunes the state
                let t = [&a, &b]
                    .into_iter()
                    .filter(|v| !matches!(v, Seq(..)))
                    .filter_map(seq_graph)
                    .fold(t, |t, g| Self::seq_room(&t, g.len()));
                let x = Self::under(cx, &cs, true, |cx| self.encode(cx, &t, &a))?;
                let y = Self::under(cx, &cs, false, |cx| self.encode(cx, &t, &b))?;
                let w = Word::of(&t);
                Seq(
                    t,
                    self.t(cx, &w.ty(), format!("if {cs} {{ {x} }} else {{ {y} }}")),
                )
            }
            (Set(..), _) | (_, Set(..)) => {
                let u = self
                    .join_univ(&a, &b)
                    .ok_or("IF whose arms are a runtime set and a value with no shared universe")?;
                self.select_set(cx, &cs, &a, &b, u)?
            }
            (Elems(_), Elems(_) | C(CV::Set(_))) | (C(CV::Set(_)), Elems(_)) => {
                // a set literal with runtime elements against another literal, as in
                // `IF c THEN {e} ELSE {}`: a bitset over what either may hold, or each arm's
                // members under its guard when their values have no known range
                match self.elems_univ(&[&a, &b]) {
                    Some(u) => self.select_set(cx, &cs, &a, &b, u)?,
                    None => self.guarded_select(cx, c, &a, &b)?,
                }
            }
            (C(CV::Set(x)), C(CV::Set(y))) => {
                let u = Rc::new(Univ::new(
                    if let CV::Set(l) = CV::set(x.iter().chain(y).cloned().collect()) {
                        l
                    } else {
                        unreachable!()
                    },
                ));
                self.select_set(cx, &cs, &a, &b, u)?
            }
            _ => {
                let same_dom = match (graph(&a), graph(&b)) {
                    (Some(g), Some(h)) => g.iter().map(|(k, _)| k).eq(h.iter().map(|(k, _)| k)),
                    _ => false,
                };
                if !same_dom {
                    // values of different kinds or shapes: an index into every value either
                    // side may take
                    let (Some(pa), Some(pb)) = (possible(self, &a), possible(self, &b)) else {
                        return Err(format!("cannot select between {a:?} and {b:?}"));
                    };
                    let CV::Set(list) = CV::set(pa.into_iter().chain(pb).collect()) else {
                        unreachable!()
                    };
                    let u = Rc::new(Univ::new(list));
                    let x = Self::under(cx, &cs, true, |cx| self.enum_code(cx, &a, &u))?;
                    let y = Self::under(cx, &cs, false, |cx| self.enum_code(cx, &b, &u))?;
                    return Ok(E(
                        u,
                        self.t(cx, "u64", format!("if {cs} {{ {x} }} else {{ {y} }}")),
                    ));
                }
                let (Some(g), Some(h)) = (graph(&a), graph(&b)) else {
                    unreachable!()
                };
                let mut out = Vec::new();
                for ((k, x), (_, y)) in g.into_iter().zip(h) {
                    out.push((k, self.select(cx, c, x, y)?));
                }
                // a tuple only where both are, as either may be what TLC holds
                let like = match (&a, &b) {
                    (V::Tup(_), V::Tup(_)) => a,
                    (V::Tup(_), _) | (_, V::Tup(_)) => V::Fun(vec![]),
                    _ => a,
                };
                regraph(&like, out)
            }
        })
    }

    /// `IF c THEN a ELSE b` over sets as a guarded set: either side's members, each under
    /// its arm, for sets whose members have no universe to place them in
    fn guarded_select(&self, cx: &mut Cx, c: &V, a: &V, b: &V) -> R<V> {
        use V::*;
        let mut out = Vec::new();
        for (side, want) in [(a, true), (b, false)] {
            let arm = if want {
                c.clone()
            } else {
                self.not(cx, c.clone())?
            };
            let ms: Vec<(V, V)> = match side {
                X(sx) if let SetX::Guarded(ms) = &**sx => ms.clone(),
                C(CV::Set(xs)) => xs
                    .iter()
                    .map(|x| (C(x.clone()), C(CV::Bool(true))))
                    .collect(),
                Elems(xs) => xs.iter().map(|x| (x.clone(), C(CV::Bool(true)))).collect(),
                _ => return Err(format!("cannot select between {a:?} and {b:?}")),
            };
            for (m, g) in ms {
                let g = self.and(cx, arm.clone(), g)?;
                if !matches!(g, C(CV::Bool(false))) {
                    out.push((m, g));
                }
            }
        }
        Ok(X(Box::new(SetX::Guarded(out))))
    }

    /// Evaluates `x` as TLC does only once `c` is `want`: its checks are guarded by that, and
    /// cannot fail when `c` is never `want`
    fn ev_after(&self, cx: &mut Cx, env: &Env<'a>, c: &V, want: bool, x: &'a Ast) -> R<V> {
        match c {
            V::B(cs) => Self::under(cx, cs, want, |cx| self.ev(cx, env, x)),
            V::C(CV::Bool(b)) if *b != want => {
                Self::under(cx, "false", true, |cx| self.ev(cx, env, x))
            }
            _ => self.ev(cx, env, x),
        }
    }

    /// Runs `f` with the checks it records guarded by `cs` (or by its negation when `taken`
    /// is false), so converting the arm an IF does not take cannot fail the state
    fn under<T>(cx: &mut Cx, cs: &str, taken: bool, f: impl FnOnce(&mut Cx) -> T) -> T {
        cx.conds.push(if taken {
            cs.to_string()
        } else {
            format!("!{cs}")
        });
        let r = f(cx);
        cx.conds.pop();
        r
    }

    /// A test `f` that TLC makes only once `reached` holds: the checks it raises are guarded
    /// by `reached`, an error it meets on constants is TLC's error where `reached` holds, and
    /// where `reached` cannot hold it is false
    pub(crate) fn test_reached(
        &self,
        cx: &mut Cx,
        reached: &V,
        f: impl FnOnce(&mut Cx) -> R<V>,
    ) -> R<V> {
        let r = match reached {
            V::C(CV::Bool(false)) => return Ok(V::C(CV::Bool(false))),
            V::C(CV::Bool(true)) => return f(cx),
            r => {
                let cs = bv(r)?;
                Self::under(cx, &cs, true, f)
            }
        };
        match r {
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                let ok = self.not(cx, reached.clone())?;
                self.check(cx, bv(&ok)?, Kind::Error);
                Ok(V::C(CV::Bool(false)))
            }
            r => r,
        }
    }

    /// `f` with the checks it records guarded by every one of `cs` holding
    fn under_all<T>(cx: &mut Cx, cs: &[&str], f: impl FnOnce(&mut Cx) -> T) -> T {
        let n = cx.conds.len();
        cx.conds.extend(cs.iter().map(|c| c.to_string()));
        let r = f(cx);
        cx.conds.truncate(n);
        r
    }

    fn select_set(&self, cx: &mut Cx, cs: &str, a: &V, b: &V, u: Rc<Univ>) -> R<V> {
        let x = Self::under(cx, cs, true, |cx| self.to_mask(cx, a, &u))?;
        let y = Self::under(cx, cs, false, |cx| self.to_mask(cx, b, &u))?;
        let mut ws = Vec::new();
        for ((p, m), (q, n)) in x.into_iter().zip(y) {
            ws.push((
                self.t(cx, "u64", format!("if {cs} {{ {p} }} else {{ {q} }}")),
                m | n,
            ));
        }
        Ok(V::Set(u, ws))
    }

    /// The index of an enum-like value in `u`
    fn enum_code(&self, cx: &mut Cx, v: &V, u: &Rc<Univ>) -> R<String> {
        match v {
            V::C(x) => match u.idx.get(x) {
                Some(i) => Ok(format!("{i}u64")),
                None => Err(format!("{x} is outside the universe {:?}", u.list)),
            },
            V::E(w, c) if w == u => Ok(c.clone()),
            V::E(w, c) => {
                // remap each index; one outside u cannot be encoded
                w.list.iter().for_each(|x| want(u, x));
                // a run of members that keep their order in u moves by one offset, as a
                // universe of records does into one with a few more members
                let mut runs: Vec<(usize, usize, usize)> = Vec::new();
                for (i, x) in w.list.iter().enumerate() {
                    let Some(&j) = u.idx.get(x) else { continue };
                    match runs.last_mut() {
                        Some((lo, hi, at)) if *hi + 1 == i && *at + (i - *lo) == j => *hi = i,
                        _ => runs.push((i, i, j)),
                    }
                }
                let mut e = "u64::MAX".to_string();
                for &(lo, hi, at) in runs.iter().rev() {
                    e = if lo == hi {
                        format!("if {c} == {lo} {{ {at}u64 }} else {{ {e} }}")
                    } else {
                        let to = match at.cmp(&lo) {
                            std::cmp::Ordering::Equal => format!("({c})"),
                            std::cmp::Ordering::Greater => format!("({c}) + {}", at - lo),
                            std::cmp::Ordering::Less => format!("({c}) - {}", lo - at),
                        };
                        format!("if {} {{ {to} }} else {{ {e} }}", run_in(c, lo, hi))
                    };
                }
                let r = self.t(cx, "u64", e);
                let k = overflow(Why::Value, "enum", "a value of its universe");
                self.check(cx, format!("{r} != u64::MAX"), k);
                Ok(r)
            }
            _ => {
                // any other runtime value with few possible values: its index by comparison,
                // or by offset for an integer whose whole range lies in a run of u
                // a map is one of the listed functions it equals
                let ps = match v {
                    V::Map { .. } => Some(u.list.clone()),
                    _ => possible(self, v),
                };
                let Some(ps) = ps else {
                    // an inferred universe that holds nothing yet takes the shape of the first
                    // record stored into it: the next round types its elements as records
                    // rather than listing every value one may take
                    if u.list.is_empty()
                        && matches!(v, V::Rec(_))
                        && let Some(rep) = shape(self, v)
                    {
                        want(u, &rep);
                    }
                    return Err(format!("expected a value of {:?}, got {v:?}", u.list));
                };
                ps.iter().for_each(|x| want(u, x));
                if let (V::I(c), Some(CV::Int(lo)), Some(CV::Int(hi))) = (v, ps.first(), ps.last())
                    && let Some(&base) = u.idx.get(&CV::Int(*lo))
                    && u.idx.get(&CV::Int(*hi)) == Some(&(base + (*hi - *lo) as usize))
                {
                    return Ok(self.t(cx, "u64", format!("({c} - {lo} + {base}) as u64")));
                }
                let mut e = "u64::MAX".to_string();
                for x in ps.iter().rev() {
                    let j = u
                        .idx
                        .get(x)
                        .map(|j| format!("{j}u64"))
                        .unwrap_or("u64::MAX".into());
                    let hit = self.eq(cx, v, &V::C(x.clone()))?;
                    e = match hit {
                        V::C(CV::Bool(true)) => j,
                        V::C(CV::Bool(false)) => e,
                        _ => format!("if {} {{ {j} }} else {{ {e} }}", bv(&hit)?),
                    };
                }
                let r = self.t(cx, "u64", e);
                let k = overflow(Why::Value, "enum", "a value of its universe");
                self.check(cx, format!("{r} != u64::MAX"), k);
                Ok(r)
            }
        }
    }

    /// An integer view of `v`; an enum that is not an integer fails the run, as TLC's
    /// arithmetic on a non-integer does
    fn int_of(&self, cx: &mut Cx, v: V) -> R<V> {
        if let V::H(h) = &v {
            return Ok(self.h_int(cx, h));
        }
        let V::E(u, c) = &v else { return Ok(v) };
        // an inferred universe nothing is stored into yet, as a sequence's elements are while
        // Init gives only <<>> and an invariant is staged before Next stores any: no state
        // holds one of its values, so any integer stands for it until a later round widens it
        if u.list.is_empty() && u.tag.is_some() {
            return Ok(V::C(CV::Int(0)));
        }
        // an empty universe no round widens holds no value, so reaching it stops the run as
        // an overflow
        if u.list.is_empty() {
            let k = overflow(Why::Value, "integer", "members of its universe");
            self.check(cx, "false".into(), k);
            return Ok(V::C(CV::Int(0)));
        }
        let ints: Vec<(usize, i64)> = u
            .list
            .iter()
            .enumerate()
            .filter_map(|(i, x)| {
                if let CV::Int(k) = x {
                    Some((i, *k))
                } else {
                    None
                }
            })
            .collect();
        let (Some(lo), Some(hi)) = (
            ints.iter().map(|x| x.1).min(),
            ints.iter().map(|x| x.1).max(),
        ) else {
            return Ok(v);
        };
        let ok = ints
            .iter()
            .map(|(i, _)| format!("{c} == {i}"))
            .collect::<Vec<_>>()
            .join(" || ");
        let k = overflow(Why::Value, "enum", "a value of its universe");
        self.check(cx, ok, k);
        let mut e = format!("{lo}i64");
        for (i, k) in ints.iter().rev() {
            e = format!("if {c} == {i} {{ {k}i64 }} else {{ {e} }}");
        }
        Ok(self.ti(cx, e, Some((lo, hi))))
    }

    /// The words of a set over universe `u`
    pub fn to_mask(&self, cx: &mut Cx, v: &V, u: &Rc<Univ>) -> R<Vec<(String, u64)>> {
        let nw = u.words();
        match v {
            V::C(c) => {
                let mut ws = vec![0u64; nw];
                for x in c.elems()? {
                    match u.idx.get(&x) {
                        Some(i) => ws[i / 64] |= 1 << (i % 64),
                        None => {
                            want(u, &x);
                            let k = overflow(Why::Value, "set", "members of its universe");
                            self.check(cx, "false".into(), k)
                        }
                    }
                }
                Ok(ws.into_iter().map(|w| (format!("{w:#x}u64"), w)).collect())
            }
            V::Set(w, ws) if w == u => Ok(ws.clone()),
            V::Set(w, ws) => {
                // bits that move from one source word by one shift into one target word move
                // as one mask: a term per bit would nest as deep as the word is wide, past
                // what the lowered model's reader takes (lir/tests/lower.rs)
                let mut moved: Vec<Vec<(usize, i32, u64)>> = vec![vec![]; nw];
                let mut may = vec![0u64; nw];
                for (i, x) in w.list.iter().enumerate() {
                    let (code, m) = &ws[i / 64];
                    if m >> (i % 64) & 1 == 0 {
                        continue;
                    }
                    match u.idx.get(x) {
                        Some(&j) => {
                            let shift = (j % 64) as i32 - (i % 64) as i32;
                            let to = &mut moved[j / 64];
                            match to.iter_mut().find(|(s, d, _)| *s == i / 64 && *d == shift) {
                                Some((_, _, m)) => *m |= 1 << (i % 64),
                                None => to.push((i / 64, shift, 1 << (i % 64))),
                            }
                            may[j / 64] |= 1 << (j % 64);
                        }
                        // a member of another universe may be one listed from a runtime
                        // value's range, so it widens this one only within its room, unless
                        // it is a copy (see `PAST_ROOM`)
                        None => {
                            want_listed(u, x);
                            let k = overflow(Why::Value, "set", "members of its universe");
                            self.check(cx, format!("(({code} >> {}) & 1) == 0", i % 64), k)
                        }
                    }
                }
                Ok(moved
                    .into_iter()
                    .zip(may)
                    .map(|(t, m)| {
                        if t.is_empty() {
                            return ("0u64".to_string(), 0);
                        }
                        let terms: Vec<String> = t
                            .into_iter()
                            .map(|(s, shift, mask)| {
                                let code = &ws[s].0;
                                match shift {
                                    0 => format!("({code} & {mask:#x}u64)"),
                                    d if d > 0 => format!("(({code} & {mask:#x}u64) << {d})"),
                                    d => format!("(({code} & {mask:#x}u64) >> {})", -d),
                                }
                            })
                            .collect();
                        (self.t(cx, "u64", terms.join(" | ")), m)
                    })
                    .collect())
            }
            V::Elems(xs) => {
                for x in xs {
                    match x {
                        V::C(c) => want(u, c),
                        _ => match possible(self, x) {
                            Some(ps) => ps.iter().for_each(|p| want_listed(u, p)),
                            None => self.want_dyn(u, x),
                        },
                    }
                }
                let mut terms: Vec<Vec<String>> = vec![vec![]; nw];
                let mut may = vec![0u64; nw];
                for x in xs {
                    let mut any = V::C(CV::Bool(false));
                    for (j, y) in u.list.iter().enumerate() {
                        let hit = self.eq(cx, x, &V::C(y.clone()))?;
                        match &hit {
                            V::C(CV::Bool(false)) => continue,
                            V::C(CV::Bool(true)) => {
                                terms[j / 64].push(format!("{:#x}u64", 1u64 << (j % 64)))
                            }
                            V::B(c) => terms[j / 64].push(format!("(({c} as u64) << {})", j % 64)),
                            _ => unreachable!(),
                        }
                        may[j / 64] |= 1 << (j % 64);
                        any = self.or(cx, any, hit)?;
                    }
                    let ok = bv(&any)?;
                    let k = overflow(Why::Value, "set", "members of its universe");
                    self.check(cx, ok, k);
                }
                Ok(terms
                    .into_iter()
                    .zip(may)
                    .map(|(t, m)| {
                        if t.is_empty() {
                            ("0u64".to_string(), 0)
                        } else {
                            (self.t(cx, "u64", t.join(" | ")), m)
                        }
                    })
                    .collect())
            }
            V::X(sx) if let SetX::Guarded(ms) = &**sx => {
                // each present member's bit in the target universe, which must hold it
                self.guarded_norm(cx, ms, false)?;
                let mut terms: Vec<Vec<String>> = vec![vec![]; nw];
                let mut may = vec![0u64; nw];
                for (x, g) in ms {
                    if matches!(g, V::C(CV::Bool(false))) {
                        continue;
                    }
                    match possible(self, x) {
                        Some(ps) => ps.iter().for_each(|p| want(u, p)),
                        None => self.want_dyn(u, x),
                    }
                    let mut any = V::C(CV::Bool(false));
                    for (j, y) in u.list.iter().enumerate() {
                        let eq = self.eq(cx, x, &V::C(y.clone()))?;
                        let hit = self.and(cx, g.clone(), eq)?;
                        match &hit {
                            V::C(CV::Bool(false)) => continue,
                            V::C(CV::Bool(true)) => {
                                terms[j / 64].push(format!("{:#x}u64", 1u64 << (j % 64)))
                            }
                            V::B(c) => terms[j / 64].push(format!("(({c} as u64) << {})", j % 64)),
                            _ => unreachable!(),
                        }
                        may[j / 64] |= 1 << (j % 64);
                        any = self.or(cx, any, hit)?;
                    }
                    let absent = self.not(cx, g.clone())?;
                    let ok = self.or(cx, absent, any)?;
                    let ok = bv(&ok)?;
                    let k = overflow(Why::Value, "set", "members of its universe");
                    self.check(cx, ok, k);
                }
                Ok(terms
                    .into_iter()
                    .zip(may)
                    .map(|(t, m)| {
                        if t.is_empty() {
                            ("0u64".to_string(), 0)
                        } else {
                            (self.t(cx, "u64", t.join(" | ")), m)
                        }
                    })
                    .collect())
            }
            V::X(_) => {
                let m = self.materialize(cx, v)?;
                self.to_mask(cx, &m, u)
            }
            // a sparse set's members, each tested against the universe's values; a member
            // outside the universe cannot be stored there
            V::Sparse(..) => {
                let mut bits = Vec::new();
                for x in &u.list {
                    bits.push(self.sp_mem(cx, &V::C(x.clone()), v)?);
                }
                let inside = self.card(cx, v)?;
                let n = self.count(cx, bits.clone())?;
                let all = self.eq(cx, &inside, &n)?;
                let ok = bv(&all)?;
                let k = overflow(Why::Value, "set", "members of its universe");
                self.check(cx, ok, k);
                let V::Set(_, ws) = self.bits_to_set(cx, u.clone(), bits)? else {
                    unreachable!()
                };
                Ok(ws)
            }
            _ => Err(format!("expected a set, got {v:?}")),
        }
    }

    /// Whether set `v` is finite, failing closed when a runtime set mixes with an infinite one
    fn is_finite_v(&self, v: &V) -> R<bool> {
        match v {
            V::C(x) => x.finite(),
            // a set staged at runtime ranges over a finite universe
            V::Set(..) | V::Elems(_) | V::Sparse(..) => Ok(true),
            V::X(sx) => match &**sx {
                SetX::Guarded(_) => Ok(true),
                SetX::Subset(inner) => self.is_finite_v(inner),
                SetX::Product(xs) => {
                    let mut all_finite = true;
                    let mut has_const_empty = false;
                    let mut has_runtime = false;
                    for x in xs {
                        if matches!(x, V::C(CV::Set(s)) if s.is_empty()) {
                            has_const_empty = true;
                        }
                        has_runtime |= !matches!(x, V::C(_));
                        all_finite &= self.is_finite_v(x)?;
                    }
                    if all_finite || has_const_empty {
                        Ok(true)
                    } else if has_runtime {
                        Err("IsFiniteSet of a runtime-and-infinite product".into())
                    } else {
                        Ok(false)
                    }
                }
                SetX::RecSet(fs) => {
                    let mut all_finite = true;
                    let mut has_const_empty = false;
                    let mut has_runtime = false;
                    for (_, x) in fs {
                        if matches!(x, V::C(CV::Set(s)) if s.is_empty()) {
                            has_const_empty = true;
                        }
                        has_runtime |= !matches!(x, V::C(_));
                        all_finite &= self.is_finite_v(x)?;
                    }
                    if all_finite || has_const_empty {
                        Ok(true)
                    } else if has_runtime {
                        Err("IsFiniteSet of a runtime-and-infinite record set".into())
                    } else {
                        Ok(false)
                    }
                }
                SetX::FuncSet(a, b) => {
                    let fa = self.is_finite_v(a)?;
                    let fb = self.is_finite_v(b)?;
                    if (fa && fb)
                        || matches!(a, V::C(CV::Set(s)) if s.is_empty())
                        || matches!(b, V::C(CV::Set(s)) if s.len() <= 1)
                    {
                        Ok(true)
                    } else if !matches!(a, V::C(_)) || !matches!(b, V::C(_)) {
                        Err("IsFiniteSet of a runtime-and-infinite function set".into())
                    } else {
                        Ok(false)
                    }
                }
            },
            _ => Err(format!("IsFiniteSet of non-set {v:?}")),
        }
    }

    /// Cardinality(s)
    pub fn card(&self, cx: &mut Cx, s: &V) -> R<V> {
        if let V::H(h) = s {
            let n = self.h_call(cx, "i64", "card", h);
            return Ok(self.ti(cx, n, Some((0, i32::MAX as i64))));
        }
        match s {
            // Permutations(S) past what is listed: |S|!, which TLC's 32-bit Cardinality holds
            // only up to 12 elements
            V::C(CV::Sym(sym)) if matches!(**sym, Sym::Perms(_)) => {
                let n = CV::Sym(sym.clone())
                    .count()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| {
                        eval_error(format!("Cardinality of {s:?} overflows TLC's integers"))
                    })?;
                Ok(V::C(CV::Int(n as i64)))
            }
            V::C(c) => Ok(V::C(CV::Int(c.elems()?.len() as i64))),
            V::Set(_, ws) => {
                let parts: Vec<String> = ws
                    .iter()
                    .filter(|(_, m)| *m != 0)
                    .map(|(c, _)| format!("({c}.count_ones() as i64)"))
                    .collect();
                let mut most: i64 = ws.iter().map(|(_, m)| m.count_ones() as i64).sum();
                if let Some(&b) = self.card_bounds.borrow().get(&set_key(ws)) {
                    most = most.min(b);
                }
                if most == 0 {
                    return Ok(V::C(CV::Int(0)));
                }
                Ok(self.ti(cx, parts.join(" + "), Some((0, most))))
            }
            V::Sparse(..) => Ok(self.sp_card(cx, s)),
            V::Elems(_) | V::X(_) => {
                let m = self.materialize(cx, s)?;
                self.card(cx, &m)
            }
            _ => Err(format!("Cardinality of {s:?}")),
        }
    }

    /// The universe for an operation on sets: the first runtime operand's
    fn set_univ(&self, a: &V, b: &V) -> Option<Rc<Univ>> {
        match (a, b) {
            (V::Set(u, _), V::Set(w, _)) if u != w => {
                let CV::Set(l) = CV::set(u.list.iter().chain(&w.list).cloned().collect()) else {
                    unreachable!()
                };
                Some(Rc::new(Univ::new(l)))
            }
            (V::Set(u, _), _) | (_, V::Set(u, _)) => Some(u.clone()),
            _ => None,
        }
    }

    /// A universe for a value that may be either of two sets, one a runtime bitset: theirs,
    /// widened by the constant elements of the other side it lacks, which to_mask could only
    /// fail on. A runtime element's possible values over-approximate it, so one outside
    /// keeps to_mask's check that the element really is
    fn join_univ(&self, a: &V, b: &V) -> Option<Rc<Univ>> {
        let u = self.set_univ(a, b)?;
        let mut extra = Vec::new();
        for v in [a, b] {
            match v {
                V::C(c) => extra.extend(c.elems().ok()?),
                V::Elems(xs) => {
                    for x in xs {
                        match x {
                            V::C(c) => extra.push(c.clone()),
                            // a runtime element outside the bitset's universe, such as a
                            // record of another kind than the bitset's, would otherwise have
                            // no place in the result and fail every state
                            _ => {
                                if let Some(ps) = possible(self, x)
                                    && extra.len() + ps.len() <= MAX_POSSIBLE
                                {
                                    extra.extend(ps.into_iter().filter(|p| !u.idx.contains_key(p)));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        extra.retain(|x| !u.idx.contains_key(x));
        if extra.is_empty() {
            return Some(u);
        }
        let CV::Set(list) = CV::set(u.list.iter().cloned().chain(extra).collect()) else {
            unreachable!()
        };
        Some(Rc::new(Univ::new(list)))
    }

    /// A universe holding every element the operands may hold, for sets with no runtime
    /// bitset among them: their constants plus each runtime element's possible values
    fn elems_univ(&self, vs: &[&V]) -> Option<Rc<Univ>> {
        let mut all = Vec::new();
        for v in vs {
            match v {
                V::C(c) => all.extend(c.elems().ok()?),
                V::Elems(xs) => {
                    for x in xs {
                        all.extend(possible(self, x)?);
                    }
                }
                V::Set(u, _) => all.extend(u.list.iter().cloned()),
                _ => return None,
            }
        }
        if all.len() > 4 * MAX_POSSIBLE {
            return None;
        }
        let CV::Set(list) = CV::set(all) else {
            unreachable!()
        };
        Some(Rc::new(Univ::new(list)))
    }

    /// A set literal with runtime elements, or a described runtime set, as a bitset over
    /// the elements it may hold
    pub fn materialize(&self, cx: &mut Cx, v: &V) -> R<V> {
        if let Some(s) = self.wide_elems(cx, v)? {
            return Ok(s);
        }
        match v {
            V::Elems(_) => {
                let Some(u) = self.elems_univ(&[v]) else {
                    // in a model with an arena, the members are interned instead
                    if self.interned() {
                        return Ok(V::H(self.lift(cx, v)?));
                    }
                    return Err(format!(
                        "a set literal whose runtime elements have no known range: {v:?}"
                    ));
                };
                let ws = self.to_mask(cx, v, &u)?;
                Ok(V::Set(u, ws))
            }
            V::X(sx) => {
                let dom = self.domain_x(cx, sx)?;
                self.dom_to_set(cx, dom)
            }
            _ => Ok(v.clone()),
        }
    }

    /// A set literal whose runtime members may take too many values to list, as a sparse
    /// set over their packed type; None for any other value
    fn wide_elems(&self, cx: &mut Cx, v: &V) -> R<Option<V>> {
        let V::Elems(xs) = v else { return Ok(None) };
        // an arena model interns them instead, looping over them at run time where a sparse
        // set would unroll per slot
        if self.interned()
            || self.elems_univ(&[v]).is_some()
            || xs.iter().any(|x| self.ty_of(x).is_none())
        {
            return Ok(None);
        }
        let picked = xs
            .iter()
            .map(|x| (x.clone(), V::C(CV::Bool(true))))
            .collect();
        self.sp_from_values(cx, picked).map(Some)
    }

    fn set_op(&self, cx: &mut Cx, op: &str, a: V, b: V) -> R<V> {
        if Self::any_h(&a, &b) {
            return self.h_set_op(cx, op, &a, &b);
        }
        let guarded = |v: &V| matches!(v, V::X(sx) if matches!(**sx, SetX::Guarded(_)));
        if op == "\\cup" && (guarded(&a) || guarded(&b)) {
            // members with no listing join a bitset in its universe, which files each value
            // they take to widen it, or stay guarded beside listed constants
            match (&a, &b) {
                (V::Set(u, _), _) | (_, V::Set(u, _)) => {
                    let u = u.clone();
                    return self.set_op_in(cx, op, a, b, u);
                }
                _ => {
                    let mut ms = Vec::new();
                    for side in [&a, &b] {
                        match side {
                            V::X(sx) if let SetX::Guarded(xs) = &**sx => ms.extend(xs.clone()),
                            V::C(c) if let Ok(xs) = c.elems() => {
                                ms.extend(xs.into_iter().map(|x| (V::C(x), V::C(CV::Bool(true)))))
                            }
                            V::Elems(xs) => {
                                ms.extend(xs.iter().map(|x| (x.clone(), V::C(CV::Bool(true)))))
                            }
                            _ => return Err(format!("\\cup of {a:?} and {b:?}")),
                        }
                    }
                    return Ok(V::X(Box::new(SetX::Guarded(ms))));
                }
            }
        }
        let (a, b) = match (&a, &b) {
            (V::X(_), _) | (_, V::X(_)) => (self.materialize(cx, &a)?, self.materialize(cx, &b)?),
            _ => (a, b),
        };
        if matches!(a, V::Sparse(..)) || matches!(b, V::Sparse(..)) {
            return self.sp_set_op(cx, op, a, b);
        }
        // an enum over constant sets beside a runtime bitset becomes a bitset over its
        // elements before the bitset's universe is taken for both, as no universe fits an
        // enum's index
        let (a, b) = match (&a, &b) {
            (V::E(..), V::Set(..)) | (V::Set(..), V::E(..)) => {
                (self.enum_as_set(cx, a)?, self.enum_as_set(cx, b)?)
            }
            _ => (a, b),
        };
        if let (V::C(x), V::C(y)) = (&a, &b) {
            if op == "\\cup" && (x.elems().is_err() || y.elems().is_err()) {
                return Ok(V::C(CV::cup(x.clone(), y.clone())?));
            }
            if op == "\\" && !x.finite()? && y.elems().is_ok() {
                return Ok(V::C(CV::Sym(Box::new(Sym::Diff(x.clone(), y.clone())))));
            }
            let (x, y) = (x.elems()?, y.elems()?);
            return Ok(V::C(CV::set(match op {
                "\\cup" => x.into_iter().chain(y).collect(),
                "\\cap" => x.into_iter().filter(|e| y.contains(e)).collect(),
                _ => x.into_iter().filter(|e| !y.contains(e)).collect(),
            })));
        }
        // a universe holding the constant elements of either side, so `Nodes \ DOMAIN f`
        // keeps model values the runtime side's universe of integers lacks
        let u = match self.set_univ(&a, &b) {
            Some(_) => self.join_univ(&a, &b),
            None if op != "\\cup" => self.elems_univ(&[&a, &b]),
            None => None,
        };
        let Some(u) = u else {
            // an enum whose members are constant sets (plus, say, a model value that TLC
            // would reject here) becomes a bitset over their elements, then the op is retried
            if matches!(a, V::E(..)) || matches!(b, V::E(..)) {
                let a = self.enum_as_set(cx, a)?;
                let b = self.enum_as_set(cx, b)?;
                // that bitset's universe is only the enum's elements, which no type states,
                // so it also takes every value a runtime element of the other side may take
                if let Some(u) = self.elems_univ(&[&a, &b]) {
                    return self.set_op_in(cx, op, a, b, u);
                }
                if matches!(a, V::Set(..)) || matches!(b, V::Set(..)) {
                    return self.set_op(cx, op, a, b);
                }
                return Err(format!("{op} on set literals with runtime elements"));
            }
            // literal sets with runtime elements: only union is closed without a universe
            if op == "\\cup" {
                let mut xs = match a {
                    V::Elems(xs) => xs,
                    V::C(c) => c.elems()?.into_iter().map(V::C).collect(),
                    _ => return Err("union of a non-set".into()),
                };
                match b {
                    V::Elems(ys) => xs.extend(ys),
                    V::C(c) => xs.extend(c.elems()?.into_iter().map(V::C)),
                    _ => return Err("union of a non-set".into()),
                }
                return Ok(V::Elems(xs));
            }
            if self.interned() {
                return self.h_set_op(cx, op, &a, &b);
            }
            return Err(format!("{op} on set literals with runtime elements"));
        };
        self.set_op_in(cx, op, a, b, u)
    }

    /// `a op b` as bitsets over `u`, which holds every element `a` may hold and, for a union,
    /// every element `b` may hold
    fn set_op_in(&self, cx: &mut Cx, op: &str, a: V, b: V, u: Rc<Univ>) -> R<V> {
        let x = self.to_mask(cx, &a, &u)?;
        // a \ b and a \cap b ignore elements of b outside the universe
        let y = if op == "\\cup" {
            self.to_mask(cx, &b, &u)?
        } else {
            self.to_mask_lenient(cx, &b, &u)?
        };
        // a constant b holds every element it may hold, so a \ b cannot hold them
        let sure = matches!(b, V::C(_));
        let mut ws = Vec::new();
        for ((p, m), (q, n)) in x.into_iter().zip(y) {
            let (e, may) = match op {
                "\\cup" => (format!("{p} | {q}"), m | n),
                "\\cap" => (format!("{p} & {q}"), m & n),
                _ if sure => (format!("{p} & !{q}"), m & !n),
                _ => (format!("{p} & !{q}"), m),
            };
            ws.push((
                if may == 0 {
                    "0u64".into()
                } else {
                    self.t(cx, "u64", e)
                },
                may,
            ));
        }
        Ok(V::Set(u, ws))
    }

    /// An enum over constant sets as a bitset over their elements; a member that is no set
    /// gets an Overflow check, as `domain_of` gives it
    fn enum_as_set(&self, cx: &mut Cx, v: V) -> R<V> {
        if !matches!(v, V::E(..)) {
            return Ok(v);
        }
        let dom = self.domain_of(cx, &v)?;
        self.dom_to_set(cx, dom)
    }

    /// A bitset of the elements `dom` lists, each present under its condition
    fn dom_to_set(&self, cx: &mut Cx, dom: Vec<(CV, V)>) -> R<V> {
        let u = Rc::new(Univ::new(dom.iter().map(|(x, _)| x.clone()).collect()));
        let mut bits = vec![V::C(CV::Bool(false)); u.len()];
        for (x, g) in dom {
            // a value listed twice is in the set under either condition
            let i = u.idx[&x];
            let had = std::mem::replace(&mut bits[i], V::C(CV::Bool(false)));
            bits[i] = self.or(cx, had, g)?;
        }
        self.bits_to_set(cx, u, bits)
    }

    fn to_mask_lenient(&self, cx: &mut Cx, v: &V, u: &Rc<Univ>) -> R<Vec<(String, u64)>> {
        match v {
            V::C(c) => {
                let inside: Vec<CV> = c
                    .elems()?
                    .into_iter()
                    .filter(|x| u.idx.contains_key(x))
                    .collect();
                self.to_mask(cx, &V::C(CV::set(inside)), u)
            }
            _ => {
                let n = cx.checks.len();
                let ne = cx.err_at.len();
                let raised = cx.raised;
                let logged: Vec<(usize, usize)> =
                    cx.logs.iter().map(|l| (l.entries.len(), l.count)).collect();
                // nor does it ask an inferred universe to widen for them
                let widen = WIDEN.with(|w| w.borrow().len());
                let was = std::mem::replace(&mut cx.no_merge, true);
                let r = self.to_mask(cx, v, u);
                cx.no_merge = was;
                WIDEN.with(|w| w.borrow_mut().truncate(widen));
                cx.checks.truncate(n);
                cx.err_at.truncate(ne);
                cx.check_ix.retain(|_, (i, _, _)| *i < n);
                cx.raised = raised;
                for (l, (k, count)) in cx.logs.iter_mut().zip(logged) {
                    l.entries.truncate(k);
                    l.ix.retain(|_, j| *j < k);
                    l.count = count;
                }
                r
            }
        }
    }

    /// x \in s
    pub fn mem(&self, cx: &mut Cx, x: &V, s: &V) -> R<V> {
        use V::*;
        if Self::any_h(x, s) {
            return self.h_mem(cx, x, s);
        }
        if matches!(x, RtFun(..)) {
            return self.rtfun_mem(cx, x, s);
        }
        match s {
            C(sc) => {
                if let C(xc) = x {
                    return Ok(C(CV::Bool(xc.member(sc)?)));
                }
                if let CV::Sym(sym) = sc {
                    if let Map { .. } = x {
                        return self.map_in_sym(cx, x, sym);
                    }
                    return self.mem_sym(cx, x, sym);
                }
                // a listed SUBSET is tested as one, by a set's members, not member by member
                if matches!(x, Set(..) | Sparse(..))
                    && let Some(b) = sc.powerset_base()
                {
                    return self.mem_sym(cx, x, &Sym::Subset(CV::Set(b)));
                }
                let xs = sc.elems()?;
                if let Map { keys, dom, vals } = x {
                    return self.map_in_listed(cx, keys, dom, vals, xs);
                }
                match x {
                    I(c) => {
                        let ints: Vec<i64> = xs
                            .iter()
                            .filter_map(|v| if let CV::Int(i) = v { Some(*i) } else { None })
                            .collect();
                        if ints.is_empty() {
                            return Ok(C(CV::Bool(false)));
                        }
                        let (lo, hi) = (*ints.iter().min().unwrap(), *ints.iter().max().unwrap());
                        if (hi - lo + 1) as usize == ints.len() {
                            return Ok(B(self.t(
                                cx,
                                "bool",
                                format!("({c} >= {lo}) & ({c} <= {hi})"),
                            )));
                        }
                    }
                    E(u, c) if u.len() <= 64 => {
                        let mut m = 0u64;
                        for (i, v) in u.list.iter().enumerate() {
                            if xs.binary_search(v).is_ok() {
                                m |= 1 << i;
                            }
                        }
                        return Ok(B(self.t(
                            cx,
                            "bool",
                            format!("({m:#x}u64 >> {c}) & 1 != 0"),
                        )));
                    }
                    _ => {}
                }
                if let Some(r) = self.mem_product(cx, x, &xs)? {
                    return Ok(r);
                }
                if let Some(r) = self.mem_rec_groups(cx, x, &xs)? {
                    return Ok(r);
                }
                let mut acc = C(CV::Bool(false));
                for y in xs {
                    let e = self.eq(cx, x, &C(y))?;
                    acc = self.or(cx, acc, e)?;
                }
                Ok(acc)
            }
            Set(u, ws) => {
                if let C(xc) = x {
                    return Ok(match u.idx.get(xc) {
                        Some(i) => {
                            let (code, m) = &ws[i / 64];
                            if m >> (i % 64) & 1 == 0 {
                                C(CV::Bool(false))
                            } else {
                                self.bit(cx, code, (i % 64) as u32)
                            }
                        }
                        None => C(CV::Bool(false)),
                    });
                }
                // an index into the set's own universe selects its bit
                if let E(w, c) = x
                    && w == u
                {
                    // a set over an empty universe, such as one typed from Init's `{}` before
                    // Next stores anything, holds nothing
                    if ws.is_empty() {
                        return Ok(C(CV::Bool(false)));
                    }
                    let word = if ws.len() == 1 {
                        format!("({} & {:#x}u64)", ws[0].0, ws[0].1)
                    } else {
                        let arms: Vec<String> = ws
                            .iter()
                            .enumerate()
                            .map(|(k, (code, m))| format!("{k} => {code} & {m:#x}u64,"))
                            .collect();
                        format!("(match {c} >> 6 {{ {} _ => 0u64 }})", arms.join(" "))
                    };
                    return Ok(B(self.t(
                        cx,
                        "bool",
                        format!("({word} >> ({c} & 63)) & 1 != 0"),
                    )));
                }
                if holds_map(x) {
                    return self.map_in_bits(cx, x, u, ws);
                }
                let mut hits = Vec::new();
                for (i, y) in u.list.iter().enumerate() {
                    let (code, m) = &ws[i / 64];
                    if m >> (i % 64) & 1 == 0 {
                        continue;
                    }
                    let e = self.eq(cx, x, &C(y.clone()))?;
                    if matches!(e, C(CV::Bool(false))) {
                        continue;
                    }
                    let bit = self.bit(cx, code, (i % 64) as u32);
                    hits.push(self.and(cx, e, bit)?);
                }
                self.any(cx, hits)
            }
            // TLC searches a literal in the order the spec writes it, and comparing a map with
            // a member may raise an error, so the search stops at the first equal member
            Elems(xs) if holds_map(x) || xs.iter().any(holds_map) => self.map_in_elems(cx, x, xs),
            Elems(xs) => {
                let mut acc = C(CV::Bool(false));
                for y in xs {
                    let e = self.eq(cx, x, y)?;
                    acc = self.or(cx, acc, e)?;
                }
                Ok(acc)
            }
            X(sx) => self.mem_x(cx, x, sx),
            Sparse(..) => self.sp_mem(cx, x, s),
            _ => Err(format!("membership in a non-set {s:?}")),
        }
    }

    /// `x \in S` for a listed `S` of many records with one field set, or tuples of one
    /// length, that holds every combination of its members' fields: field by field, rather
    /// than one comparison per member. None for any other set, or an `x` that is not a
    /// record or tuple of that shape
    fn mem_product(&self, cx: &mut Cx, x: &V, xs: &[CV]) -> R<Option<V>> {
        use V::C;
        if xs.len() <= 64 || !matches!(x, V::Rec(_) | V::Fun(_) | V::Tup(_)) {
            return Ok(None);
        }
        let Some(keys) = xs[0]
            .graph()
            .map(|g| g.into_iter().map(|(k, _)| k).collect::<Vec<_>>())
        else {
            return Ok(None);
        };
        // a record, a tuple and a function are one value when their graphs are, as in TLC,
        // so only the keys decide the shape
        let mut cols: Vec<Vec<CV>> = vec![Vec::new(); keys.len()];
        for y in xs {
            let Some(g) = y.graph() else { return Ok(None) };
            if g.len() != keys.len() || g.iter().zip(&keys).any(|((k, _), j)| k != j) {
                return Ok(None);
            }
            for (c, (_, v)) in cols.iter_mut().zip(g) {
                c.push(v);
            }
        }
        let cols: Vec<CV> = cols.into_iter().map(CV::set).collect();
        let mut total = 1usize;
        for c in &cols {
            total = total.saturating_mul(c.elems()?.len());
        }
        if total != xs.len() {
            return Ok(None);
        }
        let Some(g) = graph(x) else { return Ok(None) };
        let by_key: BTreeMap<&CV, &V> = g.iter().map(|(k, v)| (k, v)).collect();
        if by_key.len() != keys.len() || keys.iter().any(|k| !by_key.contains_key(k)) {
            return Ok(Some(C(CV::Bool(false))));
        }
        let mut acc = C(CV::Bool(true));
        for (k, col) in keys.iter().zip(&cols) {
            let inside = self.mem(cx, by_key[k], &C(col.clone()))?;
            acc = self.and(cx, acc, inside)?;
        }
        Ok(Some(acc))
    }

    /// `x \in S` for a record `x` (whose field set may vary) and a listed `S` of many records
    /// of several field sets, such as `[type : {"a"}, bal : 0..2] \cup [type : {"b"}, ...]`:
    /// each field set whose records are every combination of their fields is tested field
    /// by field, the others member by member. None when `S` holds anything but records
    fn mem_rec_groups(&self, cx: &mut Cx, x: &V, xs: &[CV]) -> R<Option<V>> {
        use V::C;
        if xs.len() <= 64 || !matches!(x, V::Var(..) | V::Rec(_)) {
            return Ok(None);
        }
        // field names to the field values of each record that has them
        let mut groups: BTreeMap<Vec<String>, Vec<Vec<CV>>> = BTreeMap::new();
        for y in xs {
            let CV::Rec(fs) = y else { return Ok(None) };
            let (names, vals) = fs.iter().cloned().unzip();
            groups.entry(names).or_default().push(vals);
        }
        let mut acc = C(CV::Bool(false));
        for (names, rows) in groups {
            let cols: Vec<CV> = (0..names.len())
                .map(|i| CV::set(rows.iter().map(|r| r[i].clone()).collect()))
                .collect();
            let mut total = 1usize;
            for c in &cols {
                total = total.saturating_mul(c.elems()?.len());
            }
            let hit = if total == rows.len() {
                let fs: Vec<(String, V)> =
                    names.iter().cloned().zip(cols.into_iter().map(C)).collect();
                self.var_in_rec_set(cx, x, &fs)?
            } else {
                let mut any = C(CV::Bool(false));
                for r in rows {
                    let y = CV::Rec(names.iter().cloned().zip(r).collect());
                    let e = self.eq(cx, x, &C(y))?;
                    any = self.or(cx, any, e)?;
                }
                any
            };
            acc = self.or(cx, acc, hit)?;
        }
        Ok(Some(acc))
    }

    /// x \in a described runtime set
    fn mem_x(&self, cx: &mut Cx, x: &V, sx: &SetX) -> R<V> {
        use V::*;
        // TLC tests the parts in order and stops at the first outside, so an error testing
        // a later part is raised only where the earlier ones are inside
        let all = |g: &Self, cx: &mut Cx, pairs: Vec<(V, &V)>| -> R<V> {
            let mut acc = C(CV::Bool(true));
            for (v, s) in pairs {
                let reached = acc.clone();
                let inside = g.test_reached(cx, &reached, |cx| g.mem(cx, &v, s))?;
                acc = g.and(cx, acc, inside)?;
                if matches!(acc, C(CV::Bool(false))) {
                    break;
                }
            }
            Ok(acc)
        };
        if let SetX::Guarded(_) = sx {
            return self.mem_guarded(cx, x, sx);
        }
        if let Map { .. } = x {
            return self.map_in_x(cx, x, sx);
        }
        // an enum (say of records with different fields) is in the set when it is one of its
        // members that is
        if let E(u, _) = x {
            let mut acc = C(CV::Bool(false));
            for m in u.list.clone() {
                let inside = match self.mem_x(cx, &C(m.clone()), sx) {
                    Ok(v) => v,
                    // a member TLC cannot test, such as a non-function against a function
                    // set, is its error where x holds it
                    Err(e) if e.starts_with(crate::cv::EVAL_ERROR) => {
                        let hit = self.eq(cx, x, &C(m))?;
                        let ok = self.not(cx, hit)?;
                        self.check(cx, bv(&ok)?, Kind::Error);
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                if matches!(inside, C(CV::Bool(false))) {
                    continue;
                }
                let hit = self.eq(cx, x, &C(m))?;
                let both = self.and(cx, hit, inside)?;
                acc = self.or(cx, acc, both)?;
            }
            return Ok(acc);
        }
        // of the described sets only a record set compares a record by its fields; the others
        // are refused rather than guessed, as TLC stops on testing a record against a product
        // or SUBSET, and a function set would need its domain matched to the field names
        if let Var(..) = x {
            return match sx {
                SetX::RecSet(fs) => self.var_in_rec_set(cx, x, fs),
                _ => Err(format!(
                    "membership of a record whose fields vary in {sx:?}"
                )),
            };
        }
        match sx {
            SetX::Product(ss) => {
                if let Seq(t, code) = x {
                    return self.seq_in(cx, t, code, ss);
                }
                let Some(g) = seq_graph(x) else {
                    return Ok(C(CV::Bool(false)));
                };
                if g.len() != ss.len() {
                    return Ok(C(CV::Bool(false)));
                }
                all(self, cx, g.into_iter().map(|(_, v)| v).zip(ss).collect())
            }
            SetX::FuncSet(d, c) => {
                let Some(g) = graph(x) else {
                    return match x {
                        Seq(..) => Err("membership of a packed sequence in a function set".into()),
                        // TLC's error whatever the domain, as for a constant domain
                        C(c) => c.outside_fn_set().map(|b| C(CV::Bool(b))),
                        I(_) | B(_) | Set(..) | Sparse(..) | Elems(_) | X(_) => {
                            self.check(cx, "false".into(), Kind::Error);
                            Ok(C(CV::Bool(false)))
                        }
                        _ => Ok(C(CV::Bool(false))),
                    };
                };
                let keys = CV::set(g.iter().map(|(k, _)| k.clone()).collect());
                // a runtime domain must equal the function's constant one
                let same = match d {
                    C(d) => C(CV::Bool(set_eq(&keys, d)?)),
                    _ => self.eq(cx, d, &C(keys))?,
                };
                if matches!(same, C(CV::Bool(false))) {
                    return Ok(same);
                }
                let vals = all(self, cx, g.into_iter().map(|(_, v)| (v, c)).collect())?;
                self.and(cx, same, vals)
            }
            SetX::Guarded(_) => unreachable!(),
            SetX::Subset(s) => self.subseteq(cx, x, s),
            SetX::RecSet(fs) => {
                let Some(rf) = rec_fields(x) else {
                    return Ok(C(CV::Bool(false)));
                };
                if rf.len() != fs.len() || rf.iter().zip(fs).any(|((a, _), (b, _))| a != b) {
                    return Ok(C(CV::Bool(false)));
                }
                all(
                    self,
                    cx,
                    rf.iter()
                        .map(|(_, v)| v.clone())
                        .zip(fs.iter().map(|(_, s)| s))
                        .collect(),
                )
            }
        }
    }

    /// x \subseteq y: every element x may hold is in y
    pub fn subseteq(&self, cx: &mut Cx, x: &V, y: &V) -> R<V> {
        if Self::any_h(x, y) {
            return self.h_subseteq(cx, x, y);
        }
        if matches!(x, V::Sparse(..)) || matches!(y, V::Sparse(..)) {
            let (x, y) = (self.materialize(cx, x)?, self.materialize(cx, y)?);
            return self.sp_subseteq(cx, &x, &y);
        }
        if let (V::C(p), V::C(q)) = (x, y) {
            // a described q, such as `Nat \ {0}`, is tested element by element
            let Ok(qs) = q.elems() else {
                for e in p.elems()? {
                    if !e.member(q)? {
                        return Ok(V::C(CV::Bool(false)));
                    }
                }
                return Ok(V::C(CV::Bool(true)));
            };
            return Ok(V::C(CV::Bool(p.elems()?.iter().all(|e| qs.contains(e)))));
        }
        let listed = matches!(y, V::Set(..)) || matches!(y, V::C(c) if c.elems().is_ok());
        if listed && matches!(x, V::C(_) | V::Set(..) | V::Elems(_)) {
            let d = self.set_op(cx, "\\", x.clone(), y.clone())?;
            return self.eq(cx, &d, &V::C(CV::Set(vec![])));
        }
        if let V::Elems(xs) = x {
            let mut acc = V::C(CV::Bool(true));
            for e in xs {
                let inside = self.mem(cx, e, y)?;
                acc = self.and(cx, acc, inside)?;
            }
            return Ok(acc);
        }
        let mut acc = V::C(CV::Bool(true));
        for (e, g) in self.domain_of(cx, x)? {
            let inside = self.mem(cx, &V::C(e), y)?;
            let ng = self.not(cx, g)?;
            let ok = self.or(cx, ng, inside)?;
            acc = self.and(cx, acc, ok)?;
            if matches!(acc, V::C(CV::Bool(false))) {
                break;
            }
        }
        Ok(acc)
    }

    /// Each image `x` of `{x : bounds}` that TLC evaluates, with whether it is a member
    fn map_images(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        x: &'a Ast,
        bounds: &'a [Bound],
    ) -> R<Vec<(V, V)>> {
        let mut picked: Vec<(V, V)> = Vec::new();
        for (e2, g, _) in self.bindings(cx, env, bounds)? {
            let Some(v) = self.member_ev(cx, &e2, &g, x)? else {
                continue;
            };
            picked.push((v, g));
        }
        Ok(picked)
    }

    /// The set of the values in `picked` whose guard holds
    fn set_of_picked(&self, cx: &mut Cx, picked: Vec<(V, V)>) -> R<V> {
        use V::C;
        // each binding maps to one member at most
        let members = picked
            .iter()
            .filter(|(_, g)| !matches!(g, C(CV::Bool(false))))
            .count() as i64;
        Ok(if picked.iter().any(|(v, _)| Self::holds_h(v)) {
            // images that hold interned values form an interned set
            self.h_guarded(cx, picked)?
        } else if picked.iter().any(|(v, _)| holds_map(v)) {
            // images such as functions whose domain varies have no listing: each stays a
            // runtime member under its member's condition
            V::X(Box::new(SetX::Guarded(
                picked
                    .into_iter()
                    .filter(|(_, g)| !matches!(g, C(CV::Bool(false))))
                    .collect(),
            )))
        } else if picked.iter().all(|(v, g)| is_const(v) && is_const(g)) {
            C(CV::set(
                picked
                    .into_iter()
                    .filter(|(_, g)| matches!(g, C(CV::Bool(true))))
                    .map(|(v, _)| if let C(c) = v { c } else { unreachable!() })
                    .collect(),
            ))
        } else if picked.iter().all(|(v, _)| is_const(v)) {
            // constant images of runtime members: a bitset over the images
            let CV::Set(list) = CV::set(
                picked
                    .iter()
                    .map(|(v, _)| {
                        if let C(c) = v {
                            c.clone()
                        } else {
                            unreachable!()
                        }
                    })
                    .collect(),
            ) else {
                unreachable!()
            };
            let u = Rc::new(Univ::new(list));
            let mut from: Vec<Vec<V>> = vec![Vec::new(); u.len()];
            for (v, g) in picked {
                let C(c) = v else { unreachable!() };
                from[u.idx[&c]].push(g);
            }
            let mut bits = Vec::new();
            for gs in from {
                bits.push(self.any(cx, gs)?);
            }
            let s = self.bits_to_set(cx, u, bits)?;
            self.bound_card(&s, members);
            s
        } else if picked.iter().all(|(_, g)| matches!(g, C(CV::Bool(true)))) {
            norm(V::Elems(picked.into_iter().map(|(v, _)| v).collect()))
        } else {
            // runtime images of runtime members: a bitset over every value an image
            // may take, each bit set when some present member maps to it; where they
            // may take too many values for a bitset, a sparse set of the images
            let each: Option<Vec<Vec<CV>>> =
                picked.iter().map(|(v, _)| possible(self, v)).collect();
            let all = each.as_ref().map(|e| CV::set(e.concat()));
            let wide = all.as_ref().is_none_or(|a| {
                a.elems()
                    .map_or(true, |l| l.len() > crate::ty::MAX_SET_BITS)
            });
            if wide && self.interned() {
                return self.h_guarded(cx, picked);
            }
            if wide && picked.iter().all(|(v, _)| self.sp_ty_of(v).is_some()) {
                return self.sp_from_values(cx, picked);
            }
            let (Some(CV::Set(list)), Some(each)) = (all, each) else {
                return Err(format!(
                    "set map with runtime images over a runtime set, the images' values unknown: {:?}",
                    picked.first().map(|(v, _)| v)
                ));
            };
            let u = Rc::new(Univ::new(list));
            let mut from: Vec<Vec<V>> = vec![Vec::new(); u.len()];
            // per word, the bits images set by their index, and the bits they may set
            let mut runs: Vec<(Vec<String>, u64)> = vec![(Vec::new(), 0); u.words()];
            for ((v, g), vals) in picked.into_iter().zip(each) {
                if matches!(g, C(CV::Bool(false))) {
                    continue;
                }
                // an image whose values lie in one run of the universe, in the order of the
                // code its parts give it, sets the bit that code past the run's start: one
                // index rather than a comparison with each value it may take, which for a set
                // map as wide as PermsOf over a runtime sequence is thousands
                if let Some(base) = run_start(&u, &vals)
                    && let Some(code) = self.radix_code(&v)
                {
                    let at = self.t(cx, "u64", format!("{base}u64 + {code}"));
                    let (first, last) = (base / 64, (base + vals.len() - 1) / 64);
                    for (w, (terms, may)) in runs.iter_mut().enumerate().take(last + 1).skip(first)
                    {
                        let mut conds = Vec::new();
                        if let V::B(c) = &g {
                            conds.push(c.clone());
                        }
                        if first != last {
                            conds.push(format!("({at} >> 6) == {w}"));
                        }
                        let bit = format!("(1u64 << ({at} & 63))");
                        terms.push(if conds.is_empty() {
                            bit
                        } else {
                            format!("(if {} {{ {bit} }} else {{ 0 }})", conds.join(" && "))
                        });
                        let (lo, hi) = (
                            base.max(64 * w) - 64 * w,
                            (base + vals.len()).min(64 * w + 64) - 64 * w,
                        );
                        *may |= (u64::MAX >> (64 - (hi - lo))) << lo;
                    }
                    continue;
                }
                // an image is compared only with the values it may take, as it equals no
                // other member of the universe
                for e in vals {
                    let hit = self.eq(cx, &v, &C(e.clone()))?;
                    from[u.idx[&e]].push(self.and(cx, g.clone(), hit)?);
                }
            }
            let mut bits = Vec::new();
            for gs in from {
                bits.push(self.any(cx, gs)?);
            }
            let V::Set(u, mut ws) = self.bits_to_set(cx, u, bits)? else {
                unreachable!()
            };
            for ((code, may), (terms, run)) in ws.iter_mut().zip(runs) {
                if !terms.is_empty() {
                    *code = self.t(cx, "u64", format!("{code} | {}", terms.join(" | ")));
                    *may |= run;
                }
            }
            let s = V::Set(u, ws);
            self.bound_card(&s, members);
            s
        })
    }

    /// `v` as a number: the position of its value among those `possible` lists for it,
    /// where `v` is made of parts whose positions are known, a part varying faster than
    /// the parts before it
    fn radix_code(&self, v: &V) -> Option<String> {
        let parts: Vec<&V> = match v {
            V::C(_) => return Some("0u64".into()),
            V::I(c) => {
                let (lo, _) = self.irange(v)?;
                return Some(format!("(({c}) - ({lo}i64)) as u64"));
            }
            V::E(_, c) => return Some(format!("({c})")),
            V::B(c) => return Some(format!("(({c}) as u64)")),
            V::Rec(fs) => fs.iter().map(|(_, f)| f).collect(),
            V::Fun(kv) => kv.iter().map(|(_, f)| f).collect(),
            V::Tup(xs) => xs.iter().collect(),
            _ => return None,
        };
        let mut code = "0u64".to_string();
        for p in parts {
            let n = possible(self, p)?.len();
            if n > 1 {
                code = format!("({code} * {n} + {})", self.radix_code(p)?);
            }
        }
        Some(code)
    }

    /// `UNION {x : bounds}`. Where images known only at run time are members only under a
    /// runtime guard, the union is the set of each image's members under both guards, as no
    /// set of those images can be staged; otherwise the union of that set
    fn union_map(&self, cx: &mut Cx, env: &Env<'a>, x: &'a Ast, bounds: &'a [Bound]) -> R<V> {
        let picked = self.map_images(cx, env, x, bounds)?;
        let all_const = picked.iter().all(|(v, _)| is_const(v));
        let all_in = picked
            .iter()
            .all(|(_, g)| matches!(g, V::C(CV::Bool(true))));
        if all_const || all_in {
            let set = self.set_of_picked(cx, picked)?;
            return self.union_of(cx, set);
        }
        self.union_guarded(cx, picked)
    }

    /// The union of sets each paired with whether it is a member: every member of each,
    /// under both guards
    fn union_guarded(&self, cx: &mut Cx, sets: Vec<(V, V)>) -> R<V> {
        let mut members = Vec::new();
        for (img, g) in sets {
            let inner = match img {
                V::Elems(xs) => xs.into_iter().map(|y| (y, V::C(CV::Bool(true)))).collect(),
                img => self.domain_vals_of(cx, &img, false)?,
            };
            for (y, h) in inner {
                let both = self.and(cx, g.clone(), h)?;
                if !matches!(both, V::C(CV::Bool(false))) {
                    members.push((y, both));
                }
            }
        }
        self.set_of_picked(cx, members)
    }

    /// UNION of a set of sets
    fn union_of(&self, cx: &mut Cx, v: V) -> R<V> {
        match v {
            V::H(h) => Ok(V::H(self.h_call(cx, "u32", "big_union", &h))),
            // a member that is infinite keeps the union described
            V::C(c) => {
                let mut acc = CV::Set(vec![]);
                for s in c.elems()? {
                    acc = CV::cup(acc, s)?;
                }
                Ok(V::C(acc))
            }
            V::Elems(xs) => {
                let mut acc = V::C(CV::Set(vec![]));
                for x in xs {
                    acc = self.set_op(cx, "\\cup", acc, x)?;
                }
                Ok(acc)
            }
            V::Set(u, ws) => {
                // element e is in the union when some present member holds it
                let mut elems = Vec::new();
                for m in &u.list {
                    elems.extend(m.elems()?);
                }
                let CV::Set(list) = CV::set(elems) else {
                    unreachable!()
                };
                let w = Rc::new(Univ::new(list));
                let mut from: Vec<Vec<V>> = vec![Vec::new(); w.len()];
                for (i, m) in u.list.iter().enumerate() {
                    let (code, may) = &ws[i / 64];
                    if may >> (i % 64) & 1 == 0 {
                        continue;
                    }
                    let here = self.bit(cx, code, (i % 64) as u32);
                    for e in m.elems()? {
                        from[w.idx[&e]].push(here.clone());
                    }
                }
                let mut bits = Vec::new();
                for gs in from {
                    bits.push(self.any(cx, gs)?);
                }
                self.bits_to_set(cx, w, bits)
            }
            sp @ V::Sparse(..) => {
                let sets = self.sp_members(cx, &sp)?;
                self.union_guarded(cx, sets)
            }
            V::X(sx) => match *sx {
                SetX::Subset(s) => Ok(s),
                sx => Err(format!("UNION of {sx:?}")),
            },
            v => Err(format!("UNION of {v:?}")),
        }
    }

    fn mem_sym(&self, cx: &mut Cx, x: &V, sym: &Sym) -> R<V> {
        use V::*;
        // a record is a function on its field names, which no arm below compares
        // and TLC stops on testing a record against numbers, strings, sequences, subsets or
        // tuples, which is refused rather than raised
        if let (
            Var(..),
            Sym::FuncSet(..)
            | Sym::Int
            | Sym::Nat
            | Sym::Str
            | Sym::Seq(_)
            | Sym::Subset(_)
            | Sym::Product(_),
        ) = (x, sym)
        {
            return Err(format!(
                "membership of a record whose fields vary in {sym:?}"
            ));
        }
        // one of several constants, such as tuples Next stored into an inferred enum, is in
        // the set when the member it is lies in it
        if let E(u, _) = x {
            let s = CV::Sym(Box::new(sym.clone()));
            let inside: Option<Vec<CV>> = u
                .list
                .iter()
                .map(|v| v.member(&s).ok().map(|m| m.then(|| v.clone())))
                .collect::<Option<Vec<_>>>()
                .map(|vs| vs.into_iter().flatten().collect());
            if let Some(sub) = inside {
                return self.mem(cx, x, &C(CV::set(sub)));
            }
        }
        Ok(match sym {
            Sym::Int | Sym::Nat | Sym::Str => match x {
                I(c) if *sym == Sym::Nat => B(self.t(cx, "bool", format!("{c} >= 0"))),
                I(_) => C(CV::Bool(*sym == Sym::Int)),
                // an enum is in Int or Nat when its value is one of the universe's members that is
                E(u, _) => {
                    let s = CV::Sym(Box::new(sym.clone()));
                    let sub: Vec<CV> = u
                        .list
                        .iter()
                        .filter(|v| v.member(&s).unwrap_or(false))
                        .cloned()
                        .collect();
                    return self.mem(cx, x, &C(CV::set(sub)));
                }
                _ => C(CV::Bool(false)),
            },
            Sym::Cup(ss) => {
                let mut acc = C(CV::Bool(false));
                for s in ss {
                    let inside = self.mem(cx, x, &C(s.clone()))?;
                    acc = self.or(cx, acc, inside)?;
                }
                acc
            }
            Sym::Diff(a, b) => {
                let inside = self.mem(cx, x, &C(a.clone()))?;
                let out = self.mem(cx, x, &C(b.clone()))?;
                let out = self.not(cx, out)?;
                self.and(cx, inside, out)?
            }
            Sym::Perms(_) => {
                return Err(format!(
                    "membership of a runtime value in {}, which is too large to list",
                    CV::Sym(Box::new(sym.clone()))
                ));
            }
            // TLC's Any holds every value
            Sym::Any => C(CV::Bool(true)),
            Sym::Seq(e) => match x {
                Seq(t, c) => {
                    let Ty::Seq { cap, .. } = &**t else {
                        unreachable!()
                    };
                    let len = self.seq_len(cx, t, c);
                    let mut acc = C(CV::Bool(true));
                    for k in 1..=cap.unwrap() {
                        let el = self.seq_at(cx, t, c, &C(CV::Int(k as i64)))?;
                        let inside = self.mem(cx, &el, &C(e.clone()))?;
                        let past = self.arith(cx, "<", len.clone(), C(CV::Int(k as i64)))?;
                        let ok = self.or(cx, past, inside)?;
                        acc = self.and(cx, acc, ok)?;
                    }
                    acc
                }
                _ => match graph(x) {
                    Some(g)
                        if g.iter()
                            .enumerate()
                            .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1)) =>
                    {
                        let mut acc = C(CV::Bool(true));
                        for (_, v) in g {
                            let inside = self.mem(cx, &v, &C(e.clone()))?;
                            acc = self.and(cx, acc, inside)?;
                        }
                        acc
                    }
                    _ => C(CV::Bool(false)),
                },
            },
            Sym::FuncSet(d, c) => {
                if let Seq(t, code) = x {
                    // a sequence's domain is 1..Len, so d must be 1..k for some k
                    let ds = d.elems()?;
                    if ds
                        .iter()
                        .enumerate()
                        .any(|(i, k)| *k != CV::Int(i as i64 + 1))
                    {
                        return Ok(C(CV::Bool(false)));
                    }
                    let sets = vec![C(c.clone()); ds.len()];
                    return self.seq_in(cx, t, code, &sets);
                }
                let g = match (graph(x), x) {
                    (Some(g), _) => g,
                    (None, C(c)) => return c.outside_fn_set().map(|b| C(CV::Bool(b))),
                    // an enum is in the set where its value is a member that is, and TLC's
                    // error where its value is no function, as for a constant
                    (None, E(u, _)) => {
                        let (mut inside, mut stop) = (Vec::new(), Vec::new());
                        let s = CV::Sym(Box::new(sym.clone()));
                        for v in &u.list {
                            match v.member(&s) {
                                Ok(true) => inside.push(v.clone()),
                                Ok(false) => {}
                                Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                                    stop.push(v.clone())
                                }
                                Err(m) => return Err(m),
                            }
                        }
                        if !stop.is_empty() {
                            let hit = self.mem(cx, x, &C(CV::set(stop)))?;
                            let ok = self.not(cx, hit)?;
                            self.check(cx, bv(&ok)?, Kind::Error);
                        }
                        return self.mem(cx, x, &C(CV::set(inside)));
                    }
                    // an integer, Boolean or set is no function, TLC's error where it is reached
                    (None, I(_) | B(_) | Set(..) | Sparse(..) | Elems(_) | X(_)) => {
                        self.check(cx, "false".into(), Kind::Error);
                        return Ok(C(CV::Bool(false)));
                    }
                    (None, _) => return Ok(C(CV::Bool(false))),
                };
                if !set_eq(&CV::set(g.iter().map(|(k, _)| k.clone()).collect()), d)? {
                    return Ok(C(CV::Bool(false)));
                }
                // TLC tests the values in domain order and stops at the first outside, so an
                // error testing a later one is raised only where the earlier ones are inside
                let mut acc = C(CV::Bool(true));
                for (_, v) in g {
                    let reached = acc.clone();
                    let inside =
                        self.test_reached(cx, &reached, |cx| self.mem(cx, &v, &C(c.clone())))?;
                    acc = self.and(cx, acc, inside)?;
                    if matches!(acc, C(CV::Bool(false))) {
                        break;
                    }
                }
                acc
            }
            Sym::Subset(b) => match x {
                Sparse(..) => self.subseteq(cx, x, &C(b.clone()))?,
                Set(u, ws) => {
                    // an infinite base such as Seq(S) is never listed. Its members are tested
                    // one by one, and a possible member outside it is refused: TLC can report
                    // testing it as an error (FALSE \in Seq({0})), which a false here would hide
                    let base = b.elems().ok();
                    let inside = |x: &CV| -> R<bool> {
                        match &base {
                            Some(list) => Ok(list.binary_search(x).is_ok()),
                            None if x.member(b)? => Ok(true),
                            None => Err(format!(
                                "{x} may be a member of a subset of {b} it is not in"
                            )),
                        }
                    };
                    let mut acc = C(CV::Bool(true));
                    for (w, (code, m)) in ws.iter().enumerate() {
                        let mut outside = 0u64;
                        for i in 0..64.min(u.len() - 64 * w) {
                            if m >> i & 1 == 1 && !inside(&u.list[64 * w + i])? {
                                outside |= 1 << i;
                            }
                        }
                        if outside != 0 {
                            let ok =
                                B(self.t(cx, "bool", format!("{code} & {outside:#x}u64 == 0")));
                            acc = self.and(cx, acc, ok)?;
                        }
                    }
                    acc
                }
                Elems(xs) => {
                    let mut acc = C(CV::Bool(true));
                    for y in xs {
                        let inside = self.mem(cx, y, &C(b.clone()))?;
                        acc = self.and(cx, acc, inside)?;
                    }
                    acc
                }
                // an enum is in the powerset when its value is one of the universe's members
                // that is, listed rather than canonical so the test does not come back here
                E(u, _) => {
                    let s = CV::Sym(Box::new(sym.clone()));
                    let mut sub = Vec::new();
                    for v in &u.list {
                        if v.member(&s)? {
                            sub.push(v.clone());
                        }
                    }
                    return self.mem(cx, x, &C(CV::listed(sub)));
                }
                _ => C(CV::Bool(false)),
            },
            Sym::RecSet(fs) => match x {
                Var(..) => {
                    let fs: Vec<(String, V)> =
                        fs.iter().map(|(n, s)| (n.clone(), C(s.clone()))).collect();
                    self.var_in_rec_set(cx, x, &fs)?
                }
                Rec(..) | Fun(..) | C(CV::Rec(_)) if rec_fields(x).is_some() => {
                    let rf = rec_fields(x).expect("a record");
                    let mut sorted = fs.clone();
                    sorted.sort_by(|a, b| a.0.cmp(&b.0));
                    if rf.len() != sorted.len()
                        || rf.iter().zip(&sorted).any(|((a, _), (b, _))| a != b)
                    {
                        return Ok(C(CV::Bool(false)));
                    }
                    let mut acc = C(CV::Bool(true));
                    for ((_, v), (_, s)) in rf.iter().zip(&sorted) {
                        let inside = self.mem(cx, v, &C(s.clone()))?;
                        acc = self.and(cx, acc, inside)?;
                    }
                    acc
                }
                E(..) => {
                    let s = CV::Sym(Box::new(sym.clone()));
                    let u = if let E(u, _) = x {
                        u.clone()
                    } else {
                        unreachable!()
                    };
                    let sub: Vec<CV> = u
                        .list
                        .iter()
                        .filter(|v| v.member(&s).unwrap_or(false))
                        .cloned()
                        .collect();
                    return self.mem(cx, x, &C(CV::set(sub)));
                }
                _ => C(CV::Bool(false)),
            },
            Sym::Product(ss) => {
                if let Seq(t, code) = x {
                    let sets: Vec<V> = ss.iter().map(|s| C(s.clone())).collect();
                    return self.seq_in(cx, t, code, &sets);
                }
                let Some(g) = graph(x) else {
                    return Ok(C(CV::Bool(false)));
                };
                if g.len() != ss.len() {
                    return Ok(C(CV::Bool(false)));
                }
                let mut acc = C(CV::Bool(true));
                for ((_, v), s) in g.iter().zip(ss) {
                    let inside = self.mem(cx, v, &C(s.clone()))?;
                    acc = self.and(cx, acc, inside)?;
                }
                acc
            }
        })
    }

    // ---- packed values ---------------------------------------------------------

    fn seq_parts(t: &Ty) -> (u32, u32, usize) {
        let Ty::Seq { elem, cap, .. } = t else {
            unreachable!()
        };
        let cap = cap.unwrap();
        (
            crate::ty::clog2(cap as u128 + 1),
            elem.width().unwrap(),
            cap,
        )
    }

    pub fn seq_len(&self, cx: &mut Cx, t: &Ty, c: &str) -> V {
        // one temp per sequence, so comparisons of its length with itself fold
        let key = format!("len#{c}");
        if let Some(v) = cx.cache.get(&key) {
            return v.clone();
        }
        let (lw, _, cap) = Self::seq_parts(t);
        let len = Word::of(t).low(c, lw);
        let v = self.ti(cx, format!("({len}) as i64"), Some((0, cap as i64)));
        cx.cache.insert(key, v.clone());
        v
    }

    /// s[i], 1-based; out of range reads padding, which TLC would report as an error
    pub fn seq_at(&self, cx: &mut Cx, t: &Ty, c: &str, i: &V) -> R<V> {
        let (lw, ew, _) = Self::seq_parts(t);
        let w = Word::of(t);
        let Ty::Seq { elem, .. } = t else {
            unreachable!()
        };
        let cap = Self::seq_parts(t).2 as i64;
        let raw = match i {
            // past the capacity is past the length, which TLC reports as an error
            V::C(CV::Int(k)) if *k < 1 || *k > cap => {
                self.check(cx, "false".into(), Kind::Error);
                "0u64".to_string()
            }
            V::C(CV::Int(k)) => {
                let at = lw + ew * (*k as u32 - 1);
                self.t(cx, "u64", w.field(c, at, ew))
            }
            _ => {
                let k = iv(i)?;
                let at = format!("(({lw} + {ew} * ({k} - 1)) as u32)");
                self.t(cx, "u64", w.field_dyn(c, &at, ew))
            }
        };
        self.decode(cx, elem, &raw)
    }

    /// A packed sequence as a function on the fixed domain `ks`, for storing where the type
    /// fixes the domain, as `[1..n -> S]` does; a length other than `n` cannot be encoded there,
    /// which is checked. None when the domain is no `1..n` or the sequence never that long
    fn seq_fixed(&self, cx: &mut Cx, ks: &[CV], v: &V) -> R<Option<V>> {
        let V::Seq(t, c) = v else { unreachable!() };
        let n = ks.len();
        let (_, _, cap) = Self::seq_parts(t);
        if !ks
            .iter()
            .enumerate()
            .all(|(i, k)| *k == CV::Int(i as i64 + 1))
        {
            let k = overflow(Why::Value, "sequence", "functions over 1..n");
            self.check(cx, "false".into(), k);
            return Ok(None);
        }
        if n > cap {
            let k = overflow(Why::SeqLen, "sequence", format!("at most {cap} elements"));
            self.check(cx, "false".into(), k);
            return Ok(None);
        }
        let len = self.seq_len(cx, t, c);
        let same = self.eq(cx, &len, &V::C(CV::Int(n as i64)))?;
        let k = overflow(Why::Value, "function", "its fixed domain");
        match same {
            V::C(CV::Bool(true)) => {}
            V::C(CV::Bool(false)) => {
                self.check(cx, "false".into(), k);
                return Ok(None);
            }
            b => self.check(cx, bv(&b)?, k),
        }
        let mut kv = Vec::new();
        for k in ks {
            kv.push((k.clone(), self.seq_at(cx, t, c, &V::C(k.clone()))?));
        }
        Ok(Some(norm(V::Fun(kv))))
    }

    /// s[i] as TLA+ reads it: an index outside 1..Len(s) is TLC's error
    fn seq_get(&self, cx: &mut Cx, t: &Ty, c: &str, i: &V) -> R<V> {
        let len = self.seq_len(cx, t, c);
        let lo = self.arith(cx, "<=", V::C(CV::Int(1)), i.clone())?;
        let hi = self.arith(cx, "<=", i.clone(), len)?;
        match self.and(cx, lo, hi)? {
            V::C(CV::Bool(true)) => {}
            ok => self.check(cx, bv(&ok)?, Kind::Error),
        }
        self.seq_at(cx, t, c, i)
    }

    /// Whether packed sequence `c` has one element per set in `sets`, each in its set: its
    /// membership in `S1 \X ... \X Sn`, or in `[1..n -> S]`
    fn seq_in(&self, cx: &mut Cx, t: &Ty, c: &str, sets: &[V]) -> R<V> {
        let (_, _, cap) = Self::seq_parts(t);
        if sets.len() > cap {
            return Ok(V::C(CV::Bool(false)));
        }
        let len = self.seq_len(cx, t, c);
        let mut acc = self.eq(cx, &len, &V::C(CV::Int(sets.len() as i64)))?;
        for (k, s) in sets.iter().enumerate() {
            let x = self.seq_at(cx, t, c, &V::C(CV::Int(k as i64 + 1)))?;
            let inside = self.mem(cx, &x, s)?;
            acc = self.and(cx, acc, inside)?;
        }
        Ok(acc)
    }

    fn seq_tail(&self, cx: &mut Cx, t: &Rc<Ty>, c: &str) -> V {
        let (lw, ew, _) = Self::seq_parts(t);
        let w = Word::of(t);
        let m = mask(lw);
        // a u64 or u128 carrier decrements in place, as models built before `[u64; n]`
        // carriers did, so their generated code is unchanged
        let len = if w.room() <= 128 {
            format!("({c} & {m:#x}).wrapping_sub(1) & {m:#x}")
        } else {
            w.up(&format!("({}).wrapping_sub(1) & {m:#x}", w.low(c, lw)))
        };
        // a one-element sequence filling the word has no second element to shift down
        if lw + ew >= w.room() {
            return V::Seq(t.clone(), self.t(cx, &w.ty(), len));
        }
        let rest = w.shl(&w.shr(c, lw + ew), lw);
        V::Seq(t.clone(), self.t(cx, &w.ty(), w.or(&rest, &len)))
    }

    fn seq_append(&self, cx: &mut Cx, t: &Rc<Ty>, c: &str, x: &V) -> R<V> {
        let (lw, ew, cap) = Self::seq_parts(t);
        let Ty::Seq { elem, cap_c, .. } = &**t else {
            unreachable!()
        };
        let raw = format!("({})", self.encode(cx, elem, x)?);
        // the result gets one more slot while its own carrier holds it, and under a Tail,
        // SubSeq or Head in a wider carrier when its own is full, so an Append trimmed back
        // (`Tail(Append(s, x))` at s's cap, or `IF Len(s) > L THEN Tail(s) ELSE s`) stays in
        // range; storing it into a variable checks the length against that variable's cap and
        // kind. The wider type is no CONSTRAINT bound. Outside a trim the carrier never grows,
        // so a guarded Append needs no wider temporary (and no u128, which MSL lacks)
        let trim = trimming();
        let assigned = ASSIGNED.with(Cell::get);
        let assigned_room = assigned.and_then(|a| a.cap).is_some_and(|c| c > cap);
        let wide = Ty::Seq {
            elem: elem.clone(),
            cap: Some(cap + 1),
            cap_c: false,
        };
        let (wl, _, _) = Self::seq_parts(&wide);
        let room = if trim || assigned_room {
            crate::ty::MAX_SEQ_BITS
        } else {
            Word::of(t).room()
        };
        if wl + ew * (cap as u32 + 1) <= room {
            let w = Word::of(&wide);
            let c = self.seq_cast(cx, t, c, &wide);
            let len = self.t(cx, "u64", w.low(&c, wl));
            let code = Self::seq_put(w, &c, (wl, ew), &raw, &len, wl + ew * (cap as u32 + 1));
            return Ok(V::Seq(Rc::new(wide), self.t(cx, &w.ty(), code)));
        }
        // stored as is, a result past a CONSTRAINT cap prunes the successor, as TLC prunes
        // it, and one past another cap overflows; trimmed back past the widest carrier it
        // must stop the run, as pruning would lose the state the trim keeps. Pruned, the value
        // staged here drops the appended element, so it is truncated rather than merely
        // constrained. Assigned to a variable that cannot hold it, it is a temporary TLC reads
        // at its full length, which no CONSTRAINT prunes: the run stops for --seq-cap-room's
        // room
        let w = Word::of(t);
        let len = self.t(cx, "u64", w.low(c, lw));
        let ok = format!("{len} < {cap}");
        let kind = if trim {
            overflow(
                Why::Limit,
                "Append",
                format!("at most {} bits", crate::ty::MAX_SEQ_BITS),
            )
        } else if *cap_c {
            truncation()
        } else {
            overflow(Why::SeqLen, "Append", format!("at most {cap} elements"))
        };
        self.check(cx, ok.clone(), kind);
        let ix = cx.check_ix.get(&(ok.clone(), kind.class())).map(|e| e.0);
        let code = Self::seq_put(w, c, (lw, ew), &raw, &len, lw + ew * cap as u32);
        let v = self.t(cx, &w.ty(), code);
        // a check one of its own conds states was never raised, so nothing is cut
        if let Some(ix) = ix {
            cx.cut.push(Cut {
                value: v.clone(),
                ok,
                kind,
                ix,
            });
        }
        Ok(V::Seq(t.clone(), v))
    }

    /// Sequence `c` in carrier `w`, of `lw`-bit length `len` and `ew`-bit elements, with
    /// element `raw` (a u64) put after its last and its length one more, keeping its low
    /// `full` bits
    fn seq_put(w: Word, c: &str, (lw, ew): (u32, u32), raw: &str, len: &str, full: u32) -> String {
        let at = format!("(({lw} + {ew} * {len}) as u32)");
        let body = w.and(c, &w.not_mask(lw));
        let elem = w.shl_dyn(&w.up(raw), &at);
        let next = w.up(&format!("({len} + 1)"));
        w.and(&w.or(&w.or(&body, &elem), &next), &w.mask(full))
    }

    /// Moves each Truncated check whose cut-short value guard `c` reads to `err_at`, at the
    /// guard's position: the guard would decide the branch on a value TLC never sees, so the
    /// cut stops the run wherever the guards before it hold, as an error does
    pub fn raise_cuts_read_by(&self, cx: &mut Cx, c: &str) {
        self.raise_cuts(cx, |stmts, t| crate::emit::reads(stmts, c, t));
    }

    /// Moves the check of each value cut short that `reads` says the next guard reads to
    /// `err_at`, at that guard's position, as `raise_cuts_read_by` does
    pub fn raise_cuts(&self, cx: &mut Cx, reads: impl Fn(&[Stmt], &str) -> bool) {
        let pos = (cx.pre.len(), cx.post.len(), cx.family.len());
        for c in &cx.cut {
            let Some((code, kind)) = cx.checks.get(c.ix).cloned() else {
                continue;
            };
            let key = (c.ok.clone(), c.kind.class());
            // the condition's entry is this check's unless a later one took it over; then
            // whether this one was raised shows in err_at
            let entry = cx.check_ix.get(&key).cloned().filter(|e| e.0 == c.ix);
            let raised = match &entry {
                Some((_, _, err_ix)) => err_ix.is_some(),
                None => cx
                    .err_at
                    .iter()
                    .any(|e| e.0 == code && e.4.class() == kind.class()),
            };
            // a merged check keeps the first site of its class, so the classes are compared
            if kind.class() != c.kind.class() || raised || !reads(&cx.stmts, &c.value) {
                continue;
            }
            if let Some((i, g, None)) = entry {
                cx.check_ix.insert(key, (i, g, Some(cx.err_at.len())));
            }
            cx.err_at.push((code, pos.0, pos.1, pos.2, kind));
        }
    }

    /// A packed sequence type's element type
    fn seq_parts_elem(t: &Ty) -> Ty {
        match t {
            Ty::Seq { elem, .. } => (**elem).clone(),
            _ => unreachable!(),
        }
    }

    /// Whether two packed sequence types differ only in their cap
    fn seq_kin(a: &Ty, b: &Ty) -> bool {
        matches!((a, b), (Ty::Seq { elem: x, .. }, Ty::Seq { elem: y, .. }) if x == y)
    }

    /// The wider of two packed sequence types with the same element type
    fn seq_wider(a: &Rc<Ty>, b: &Rc<Ty>) -> Rc<Ty> {
        if Self::seq_parts(b).2 > Self::seq_parts(a).2 {
            b.clone()
        } else {
            a.clone()
        }
    }

    /// `t` with room for `n` elements while that still fits its word. Past it the value
    /// can't be held, and a later `Tail` could have brought it back in range, so the type
    /// keeps `t`'s cap as an overflow bound rather than a CONSTRAINT that would prune it
    fn seq_room(t: &Rc<Ty>, n: usize) -> Rc<Ty> {
        let Ty::Seq {
            elem,
            cap: Some(cap),
            ..
        } = &**t
        else {
            return t.clone();
        };
        if n <= *cap {
            return t.clone();
        }

        let wide = Ty::Seq {
            elem: elem.clone(),
            cap: Some(n),
            cap_c: false,
        };
        if wide.width().is_ok_and(|w| w <= Word::of(t).room()) {
            Rc::new(wide)
        } else {
            Rc::new(Ty::Seq {
                elem: elem.clone(),
                cap: Some(*cap),
                cap_c: false,
            })
        }
    }

    /// `c`, a packed sequence of type `from`, repacked as `to`, a type with the same element
    /// type; a value longer than `to` holds fails a check of `to`'s kind
    fn seq_cast(&self, cx: &mut Cx, from: &Ty, c: &str, to: &Ty) -> String {
        let (fl, ew, fcap) = Self::seq_parts(from);
        let (tl, _, tcap) = Self::seq_parts(to);
        let (wf, wt) = (Word::of(from), Word::of(to));
        if fl == tl && fcap <= tcap {
            if wf == wt {
                return c.to_string();
            }
            return self.t(cx, &wt.ty(), Word::conv(wf, wt, c));
        }
        let len = self.t(cx, "u64", wf.low(c, fl));
        if fcap > tcap {
            let Ty::Seq { cap_c, .. } = to else {
                unreachable!()
            };
            let k = if *cap_c {
                Kind::Constrained
            } else {
                overflow(Why::SeqLen, "sequence", format!("at most {tcap} elements"))
            };
            self.check(cx, format!("{len} <= {tcap}"), k);
        }
        if fl == tl {
            // same length field, so only the slots past `to`'s cap go
            let kept = wf.and(c, &wf.mask(tl + ew * tcap as u32));
            return self.t(cx, &wt.ty(), Word::conv(wf, wt, &kept));
        }
        let body = wf.and(&wf.shr(c, fl), &wf.mask(ew * fcap.min(tcap) as u32));
        let moved = format!("({})", Word::conv(wf, wt, &body));
        self.t(cx, &wt.ty(), wt.or(&wt.shl(&moved, tl), &wt.up(&len)))
    }

    /// `c`, a packed sequence of type `from`, repacked as `to`, a sequence type with another
    /// element type: each element up to the length is decoded and encoded again, so one `to`
    /// cannot hold fails that encoding's check, and a value longer than `to` holds fails a
    /// check of `to`'s kind
    fn seq_recast(&self, cx: &mut Cx, from: &Ty, c: &str, to: &Ty) -> R<String> {
        let (fl, _, fcap) = Self::seq_parts(from);
        let (tl, tew, tcap) = Self::seq_parts(to);
        let (wf, wt) = (Word::of(from), Word::of(to));
        let Ty::Seq {
            elem: telem, cap_c, ..
        } = to
        else {
            unreachable!()
        };
        let len = self.t(cx, "u64", wf.low(c, fl));
        if fcap > tcap {
            let k = if *cap_c {
                Kind::Constrained
            } else {
                overflow(Why::SeqLen, "sequence", format!("at most {tcap} elements"))
            };
            self.check(cx, format!("{len} <= {tcap}"), k);
        }
        let mut parts = vec![wt.up(&len)];
        for k in 1..=fcap.min(tcap) {
            let inside = self.t(cx, "bool", format!("{k}u64 <= {len}"));
            let raw = Self::under(cx, &inside, true, |cx| {
                let x = self.seq_at(cx, from, c, &V::C(CV::Int(k as i64)))?;
                self.encode(cx, telem, &x)
            })?;
            if tew > 0 {
                let at = wt.shl(&wt.up(&format!("({raw})")), tl + tew * (k as u32 - 1));
                parts.push(format!("(if {inside} {{ {at} }} else {{ {} }})", wt.zero()));
            }
        }
        Ok(self.t(cx, &wt.ty(), wt.or_all(&parts)))
    }

    /// The packed type of a runtime value's every possible value, when it has one: integers
    /// with known bounds, Booleans, enums, constants, packed sequences, bitsets and
    /// aggregates of them
    fn ty_of(&self, v: &V) -> Option<Ty> {
        Some(match v {
            V::C(CV::Int(i)) => Ty::int_range(*i, *i),
            V::C(CV::Bool(_)) | V::B(_) => Ty::Bool,
            V::C(x @ (CV::Str(_) | CV::Model(_))) => Ty::Enum(Rc::new(Univ::new(vec![x.clone()]))),
            V::I(_) => {
                let (lo, hi) = self.irange(v)?;
                Ty::int_range(lo, hi)
            }
            V::E(u, _) => Ty::Enum(u.clone()),
            V::Seq(t, _) => (**t).clone(),
            V::Set(u, ws) if ws.len() == 1 => Ty::Set(u.clone()),
            V::Sparse(t, _, ks) => Ty::Sparse {
                elem: Box::new((**t).clone()),
                cap: Some(ks.len()),
            },
            V::Rec(fs) => Ty::Rec(
                fs.iter()
                    .map(|(n, x)| Some((n.clone(), self.ty_of(x)?)))
                    .collect::<Option<_>>()?,
            ),
            V::Var(u, _, fs) => Ty::Var {
                shapes: u.clone(),
                fields: fs
                    .iter()
                    .map(|(n, x)| Some((n.clone(), self.ty_of(x)?)))
                    .collect::<Option<_>>()?,
            },
            V::C(CV::Rec(_) | CV::Fun(_) | CV::Tup(_)) | V::Fun(_) | V::Tup(_) => {
                let g = graph(v)?;
                let kv: Vec<(CV, Ty)> = g
                    .iter()
                    .map(|(k, x)| Some((k.clone(), self.ty_of(x)?)))
                    .collect::<Option<_>>()?;
                match v {
                    V::C(CV::Rec(_)) => Ty::Rec(
                        kv.into_iter()
                            .map(|(k, t)| match k {
                                CV::Str(n) => (n, t),
                                _ => unreachable!(),
                            })
                            .collect(),
                    ),
                    _ => Ty::Fun(kv),
                }
            }
            _ => return None,
        })
    }

    /// The packed type of every value a VIEW staged as `v` can take, for a layout of the view's
    /// own: `ty_of`, extended to integers of unknown bounds, bitsets of any width, a runtime set
    /// literal whose members have such types, and a constant of any kind, which takes no bits
    pub(crate) fn view_ty(&self, v: &V) -> Option<Ty> {
        Some(match v {
            // an integer whose bounds staging lost is still one of TLC's 32-bit integers, as
            // the arithmetic producing it checks
            V::I(_) => match self.irange(v) {
                Some((lo, hi)) => Ty::int_range(lo, hi),
                None => Ty::int_range(i32::MIN.into(), i32::MAX.into()),
            },
            V::C(CV::Int(_) | CV::Bool(_) | CV::Str(_) | CV::Model(_)) => self.ty_of(v)?,
            V::C(CV::Rec(_) | CV::Fun(_) | CV::Tup(_)) | V::Fun(_) | V::Tup(_) => {
                let kv: Vec<(CV, Ty)> = graph(v)?
                    .iter()
                    .map(|(k, x)| Some((k.clone(), self.view_ty(x)?)))
                    .collect::<Option<_>>()?;
                match v {
                    V::C(CV::Rec(_)) => Ty::Rec(
                        kv.into_iter()
                            .map(|(k, t)| match k {
                                CV::Str(n) => Some((n, t)),
                                _ => None,
                            })
                            .collect::<Option<_>>()?,
                    ),
                    _ => Ty::Fun(kv),
                }
            }
            V::C(c) => Ty::Enum(Rc::new(Univ::new(vec![c.clone()]))),
            V::Set(u, _) => Ty::Set(u.clone()),
            V::Elems(xs) => {
                let mut all = Vec::new();
                for x in xs {
                    all.extend(Self::values_of(&self.view_ty(x)?)?);
                }
                Ty::Set(Rc::new(Univ::new(all)))
            }
            V::Rec(fs) => Ty::Rec(
                fs.iter()
                    .map(|(n, x)| Some((n.clone(), self.view_ty(x)?)))
                    .collect::<Option<_>>()?,
            ),
            V::Var(u, _, fs) => Ty::Var {
                shapes: u.clone(),
                fields: fs
                    .iter()
                    .map(|(n, x)| Some((n.clone(), self.view_ty(x)?)))
                    .collect::<Option<_>>()?,
            },
            _ => self.ty_of(v)?,
        })
    }

    /// Whether TLC fails to fingerprint every value a VIEW staged as `v` takes: it raises an
    /// error on an infinite set such as `Nat`, and on a set whose members it cannot order, such
    /// as `{TRUE, 1}`
    pub(crate) fn fingerprint_fails(v: &V) -> bool {
        match v {
            V::C(c) => !Self::printable(c),
            V::Rec(fs) | V::Var(_, _, fs) => fs.iter().any(|(_, x)| Self::fingerprint_fails(x)),
            V::Fun(kv) => kv
                .iter()
                .any(|(k, x)| !Self::printable(k) || Self::fingerprint_fails(x)),
            V::Tup(xs) => xs.iter().any(Self::fingerprint_fails),
            V::Elems(xs) => {
                xs.iter().any(Self::fingerprint_fails) || mixed(xs.iter().map(Self::v_kind))
            }
            _ => false,
        }
    }

    /// Whether some value of the view type `t` can be one TLC fails to fingerprint, as far as
    /// the generator can tell: a set whose universe holds values TLC cannot compare, such as
    /// `{TRUE, 1}` or `{<<1>>, <<TRUE>>}`, fails only on the states where it holds two of them
    pub(crate) fn ty_may_fail(t: &Ty) -> bool {
        match t {
            Ty::Int { .. } | Ty::Bool => false,
            Ty::Enum(u) => u.list.iter().any(|c| SortShape::of(c).bad()),
            Ty::Set(u) => SortShape::all(u.list.iter()).bad(),
            Ty::Rec(fs) | Ty::Var { fields: fs, .. } => {
                fs.iter().any(|(_, t)| Self::ty_may_fail(t))
            }
            Ty::Fun(kv) => {
                SortShape::all(kv.iter().map(|(k, _)| k)).bad()
                    || kv.iter().any(|(_, t)| Self::ty_may_fail(t))
            }
            Ty::Seq { elem, .. } => Self::ty_may_fail(elem),
            // one member type, so its members mix classes only where that type's values do
            Ty::Sparse { elem, .. } => {
                Self::ty_may_fail(elem)
                    || matches!(&**elem, Ty::Enum(u) if SortShape::all(u.list.iter()).bad())
            }
            Ty::Map { keys, val } => {
                SortShape::all(keys.list.iter()).bad() || Self::ty_may_fail(val)
            }
            // an interned value may be any set
            Ty::Dyn => true,
        }
    }

    /// Whether TLC fails to normalize the constant `c`, as it does when it evaluates a constant
    /// definition at startup: `c` holds a set with two values TLC cannot compare, such as
    /// {TRUE, 1} or {<<1>>, <<TRUE>>}. Of a bigger set TLC's sort compares only some pairs,
    /// so a set whose every failing pair TLC's sort skips is taken as failing too
    pub(crate) fn unnormalizable(c: &CV) -> bool {
        match c {
            CV::Tup(xs) => xs.iter().any(Self::unnormalizable),
            CV::Rec(fs) => fs.iter().any(|(_, x)| Self::unnormalizable(x)),
            CV::Fun(kv) => kv
                .iter()
                .any(|(k, x)| Self::unnormalizable(k) || Self::unnormalizable(x)),
            CV::Set(xs) => {
                xs.iter().any(Self::unnormalizable)
                    || xs
                        .iter()
                        .enumerate()
                        .any(|(i, a)| xs[i + 1..].iter().any(|b| Self::tlc_equal(a, b).is_none()))
            }
            CV::Sym(_) | CV::Bool(_) | CV::Int(_) | CV::Str(_) | CV::Model(_) => false,
        }
    }

    /// Whether the constants `a` and `b` are equal by TLC's comparison, or None where it fails:
    /// TLC compares tuples of one length, and records of one size, element by element and stops
    /// at the first that differs, so {<<0, 1>>, <<1, TRUE>>} compares and {<<1, 1>>, <<1, TRUE>>}
    /// does not
    fn tlc_equal(a: &CV, b: &CV) -> Option<bool> {
        match (a, b) {
            (CV::Tup(xs), CV::Tup(ys)) if xs.len() != ys.len() => Some(false),
            (CV::Tup(xs), CV::Tup(ys)) => {
                for (x, y) in xs.iter().zip(ys) {
                    if !Self::tlc_equal(x, y)? {
                        return Some(false);
                    }
                }
                Some(true)
            }
            (CV::Rec(fs), CV::Rec(gs)) if fs.len() != gs.len() => Some(false),
            // both lists are sorted by field name, the order TLC compares fields in
            (CV::Rec(fs), CV::Rec(gs)) => {
                for ((n, x), (m, y)) in fs.iter().zip(gs) {
                    if n != m || !Self::tlc_equal(x, y)? {
                        return Some(false);
                    }
                }
                Some(true)
            }
            _ => (!SortShape::all([a, b].into_iter()).bad()).then(|| a == b),
        }
    }

    /// Whether TLC fingerprints the constant `c` without error
    fn printable(c: &CV) -> bool {
        match c {
            CV::Tup(xs) => xs.iter().all(Self::printable),
            CV::Rec(fs) => fs.iter().all(|(_, x)| Self::printable(x)),
            CV::Fun(kv) => kv
                .iter()
                .all(|(k, x)| Self::printable(k) && Self::printable(x)),
            CV::Set(xs) => xs.iter().all(Self::printable) && !mixed(xs.iter().map(cv_kind)),
            // a described set TLC lists to fingerprint, as it can when it is finite; one too
            // big to list here is left to `view_ty` to refuse
            CV::Sym(_) => match c.finite() {
                Ok(true) => c.elems().map_or(true, |xs| Self::printable(&CV::Set(xs))),
                _ => false,
            },
            CV::Bool(_) | CV::Int(_) | CV::Str(_) | CV::Model(_) => true,
        }
    }

    /// The class of values TLC orders `v` among, as `cv_kind` gives for constants
    fn v_kind(v: &V) -> Option<u8> {
        match v {
            V::C(c) => cv_kind(c),
            V::B(_) => Some(0),
            V::I(_) => Some(1),
            V::E(u, _) => {
                let ks: Vec<Option<u8>> = u.list.iter().map(cv_kind).collect();
                if ks.windows(2).all(|w| w[0] == w[1]) {
                    ks.first().copied().flatten()
                } else {
                    None
                }
            }
            V::Rec(_)
            | V::Fun(_)
            | V::Tup(_)
            | V::Seq(..)
            | V::Var(..)
            | V::Map { .. }
            | V::RtFun(..) => Some(3),
            V::Set(..) | V::Elems(_) | V::X(_) | V::Sparse(..) => Some(4),
            V::H(_) => None,
        }
    }

    /// Every value of a scalar type, when there are at most `MAX_RANGE`
    fn values_of(t: &Ty) -> Option<Vec<CV>> {
        Some(match t {
            Ty::Bool => vec![CV::Bool(false), CV::Bool(true)],
            Ty::Enum(u) => u.list.clone(),
            Ty::Int {
                lo: Some(lo),
                hi: Some(hi),
                ..
            } if hi.checked_sub(*lo)? < MAX_RANGE as i64 => (*lo..=*hi).map(CV::Int).collect(),
            _ => return None,
        })
    }

    /// `t`, a packed sequence type, with elements wide enough to hold `x` too, when `x` has a
    /// packed type and the result fits a word; else `t`, whose encoding checks `x`
    fn seq_holding(&self, t: &Rc<Ty>, x: &V) -> Rc<Ty> {
        let Ty::Seq { elem, cap, .. } = &**t else {
            return t.clone();
        };
        let Some(xt) = self.ty_of(x) else {
            return t.clone();
        };
        if Self::ty_fits(&xt, elem) {
            return t.clone();
        }
        match Self::ty_join(elem, &xt) {
            Some(j) => {
                let w = Ty::Seq {
                    elem: Box::new(j),
                    cap: *cap,
                    cap_c: false,
                };
                // elements stay within a word even in a u128 sequence
                if w.width().is_ok_and(|b| b <= Word::of(t).room()) && elem_fits_word(&w) {
                    Rc::new(w)
                } else {
                    t.clone()
                }
            }
            None => t.clone(),
        }
    }

    /// Whether every value of type `a` has an encoding in type `b`
    fn ty_fits(a: &Ty, b: &Ty) -> bool {
        match (a, b) {
            _ if a == b => true,
            (
                Ty::Int {
                    lo: Some(alo),
                    hi: Some(ahi),
                    ..
                },
                Ty::Int {
                    lo: Some(blo),
                    hi: Some(bhi),
                    ..
                },
            ) => blo <= alo && ahi <= bhi,
            (Ty::Bool, Ty::Bool) => true,
            (Ty::Enum(u), Ty::Enum(w)) | (Ty::Set(u), Ty::Set(w)) => {
                u.list.iter().all(|x| w.idx.contains_key(x))
            }
            (Ty::Rec(x), Ty::Rec(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .zip(y)
                        .all(|((n, s), (m, t))| n == m && Self::ty_fits(s, t))
            }
            // each field set of `a` is one of `b`'s, and each field fits `b`'s field
            (Ty::Rec(x) | Ty::Var { fields: x, .. }, Ty::Var { shapes, fields: y }) => {
                let sa = match a {
                    Ty::Var { shapes, .. } => shapes.list.clone(),
                    _ => vec![CV::set(x.iter().map(|(n, _)| CV::Str(n.clone())).collect())],
                };
                sa.iter().all(|sh| shapes.idx.contains_key(sh))
                    && x.iter()
                        .all(|(n, s)| y.iter().any(|(m, t)| m == n && Self::ty_fits(s, t)))
            }
            (Ty::Fun(x), Ty::Fun(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .zip(y)
                        .all(|((n, s), (m, t))| n == m && Self::ty_fits(s, t))
            }
            (
                Ty::Seq {
                    elem: x,
                    cap: Some(c),
                    ..
                },
                Ty::Seq {
                    elem: y,
                    cap: Some(d),
                    ..
                },
            ) => c <= d && Self::ty_fits(x, y),
            _ => false,
        }
    }

    /// The narrowest packed type holding the values of both types, when they have one; an
    /// operand that already holds the other's values is kept as it is
    fn ty_join(a: &Ty, b: &Ty) -> Option<Ty> {
        if Self::ty_fits(b, a) {
            return Some(a.clone());
        }
        if Self::ty_fits(a, b) {
            return Some(b.clone());
        }
        Some(match (a, b) {
            (
                Ty::Int {
                    lo: Some(alo),
                    hi: Some(ahi),
                    ..
                },
                Ty::Int {
                    lo: Some(blo),
                    hi: Some(bhi),
                    ..
                },
            ) => Ty::int_range(*alo.min(blo), *ahi.max(bhi)),
            (Ty::Enum(u), Ty::Enum(w)) => {
                let CV::Set(list) = CV::set(u.list.iter().chain(&w.list).cloned().collect()) else {
                    unreachable!()
                };
                Ty::Enum(Rc::new(Univ::new(list)))
            }
            (Ty::Set(u), Ty::Set(w)) if u.tag.is_none() && w.tag.is_none() => {
                let CV::Set(list) = CV::set(u.list.iter().chain(&w.list).cloned().collect()) else {
                    unreachable!()
                };
                Ty::Set(Rc::new(Univ::new(list)))
            }
            (Ty::Rec(x), Ty::Rec(y))
                if x.len() == y.len() && x.iter().zip(y).all(|((n, _), (m, _))| n == m) =>
            {
                Ty::Rec(
                    x.iter()
                        .zip(y)
                        .map(|((n, s), (_, t))| Some((n.clone(), Self::ty_join(s, t)?)))
                        .collect::<Option<_>>()?,
                )
            }
            // records with different field sets: a variant record over both sides' sets
            (Ty::Rec(_) | Ty::Var { .. }, Ty::Rec(_) | Ty::Var { .. }) => {
                let parts = |t: &Ty| match t {
                    Ty::Var { shapes, fields } => (shapes.list.clone(), fields.clone()),
                    Ty::Rec(fs) => (
                        vec![CV::set(
                            fs.iter().map(|(n, _)| CV::Str(n.clone())).collect(),
                        )],
                        fs.clone(),
                    ),
                    _ => unreachable!(),
                };
                let ((sa, fa), (sb, fb)) = (parts(a), parts(b));
                let CV::Set(list) = CV::set(sa.into_iter().chain(sb).collect()) else {
                    unreachable!()
                };
                let mut fields = fa;
                for (n, t) in fb {
                    match fields.iter_mut().find(|(m, _)| *m == n) {
                        Some((_, s)) => *s = Self::ty_join(s, &t)?,
                        None => fields.push((n, t)),
                    }
                }
                fields.sort_by(|x, y| x.0.cmp(&y.0));
                Ty::Var {
                    shapes: Rc::new(Univ::new(list)),
                    fields,
                }
            }
            (Ty::Fun(x), Ty::Fun(y)) if x.len() == y.len() => Ty::Fun(
                x.iter()
                    .zip(y)
                    .map(|((n, s), (m, t))| {
                        (n == m).then(|| Some((n.clone(), Self::ty_join(s, t)?)))?
                    })
                    .collect::<Option<_>>()?,
            ),
            (
                Ty::Seq {
                    elem: x,
                    cap: Some(c),
                    ..
                },
                Ty::Seq {
                    elem: y,
                    cap: Some(d),
                    ..
                },
            ) => Ty::Seq {
                elem: Box::new(Self::ty_join(x, y)?),
                cap: Some(*c.max(d)),
                cap_c: false,
            },
            _ => return None,
        })
    }

    /// `[j \in 1..n |-> e]` with `n` a runtime integer: a packed sequence of `max(n, 0)`
    /// elements, each evaluated with its checks guarded by `j <= n`. None for any other
    /// function constructor, which the constant-domain path stages
    fn seq_cons(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        bounds: &'a [Bound],
        body: &'a Ast,
    ) -> R<Option<V>> {
        let [b] = bounds else { return Ok(None) };
        let (false, [name], Ast::Bin("..", lo, hi)) = (b.tuple, b.names.as_slice(), &b.set) else {
            return Ok(None);
        };
        if !matches!(self.ev(cx, env, lo)?, V::C(CV::Int(1))) {
            return Ok(None);
        }
        let n = self.ev(cx, env, hi)?;
        let n = self.int_of(cx, n)?;
        if !matches!(n, V::I(_)) {
            return Ok(None);
        }
        let Some((_, nhi)) = self.irange(&n) else {
            return Err("[j \\in 1..n |-> e] with n's range unknown".into());
        };
        if nhi < 1 {
            return Ok(Some(V::C(CV::Tup(vec![]))));
        }
        // past 128 elements no packed sequence fits two words, so none past them is staged
        let cap = (nhi as usize).min(TWO_WORDS as usize);
        let mut elems = Vec::new();
        let mut elem_ty: Option<Ty> = None;
        for k in 1..=cap {
            let inside = self.arith(cx, "<=", V::C(CV::Int(k as i64)), n.clone())?;
            if matches!(inside, V::C(CV::Bool(false))) {
                elems.push((inside, None));
                continue;
            }
            let e2 = bind(env, name, Bind::Val(V::C(CV::Int(k as i64))));
            let Some(x) = self.member_ev(cx, &e2, &inside, body)? else {
                elems.push((inside, None));
                continue;
            };
            let t = self.ty_of(&x).ok_or_else(|| {
                format!("[j \\in 1..n |-> e] whose element has no packed type: {x:?}")
            })?;
            elem_ty = Some(match elem_ty {
                None => t,
                Some(u) => Self::ty_join(&u, &t).ok_or_else(|| {
                    format!("[j \\in 1..n |-> e] whose elements have no common packed type: {u:?} and {t:?}")
                })?,
            });
            elems.push((inside, Some(x)));
        }
        // n's range is often wider than the values it reaches, as for a counter typed from
        // Init and bounded only by a guard: the sequence holds as many elements as fit two
        // words, and a run where n reaches past them stops as an overflow
        let elem = elem_ty.unwrap_or(Ty::Bool);
        let fits = |c: usize| {
            let t = Ty::Seq {
                elem: Box::new(elem.clone()),
                cap: Some(c),
                cap_c: false,
            };
            elem_fits_word(&t) && t.width().is_ok_and(|w| w <= TWO_WORDS)
        };
        let Some(cap) = (1..=cap).rev().find(|&c| fits(c)) else {
            return Err("[j \\in 1..n |-> e] whose element does not fit a word".into());
        };
        if (cap as i64) < nhi {
            let ni = iv(&n)?;
            // no wider layout moves the two-word cap
            let k = overflow(Why::Value, "sequence", format!("at most {cap} elements"));
            self.check(cx, format!("{ni} <= {cap}"), k);
            elems.truncate(cap);
        }
        let t = Ty::Seq {
            elem: Box::new(elem),
            cap: Some(cap),
            cap_c: false,
        };
        let (lw, ew, _) = Self::seq_parts(&t);
        let Ty::Seq { elem, .. } = &t else {
            unreachable!()
        };
        let w = Word::of(&t);
        let ni = iv(&n)?;
        let len = self.t(
            cx,
            "u64",
            format!("if {ni} < 0 {{ 0 }} else {{ {ni} as u64 }}"),
        );
        let mut parts = vec![w.up(&len)];
        for (k, (inside, x)) in elems.iter().enumerate() {
            let Some(x) = x else {
                continue;
            };
            let raw = match inside {
                V::B(g) => Self::under(cx, g, true, |cx| self.encode(cx, elem, x))?,
                _ => self.encode(cx, elem, x)?,
            };
            if ew == 0 {
                continue;
            }
            let at = format!("({} << {})", w.up(&raw), lw + ew * k as u32);
            parts.push(match inside {
                V::B(g) => format!("(if {g} {{ {at} }} else {{ {} }})", w.zero()),
                _ => at,
            });
        }
        let c = self.t(cx, &w.ty(), parts.join(" | "));
        Ok(Some(V::Seq(Rc::new(t), c)))
    }

    /// A value read from `raw`, a u64 holding exactly `t.width()` bits
    pub fn decode(&self, cx: &mut Cx, t: &Ty, raw: &str) -> R<V> {
        if let Ty::Dyn = t {
            return Ok(V::H(self.t(cx, "u32", format!("({raw}) as u32"))));
        }
        let w = t.width()?;
        // only a sequence is held in a u128; an aggregate holding one is never packed whole
        if w > 64 && !t.is_wide() {
            return Err(format!("a value of {w} bits does not fit a word: {t:?}"));
        }
        Ok(match t {
            Ty::Dyn => unreachable!("read above"),
            Ty::Int { lo, .. } if w == 0 => V::C(CV::Int(lo.unwrap())),
            Ty::Int { lo, hi, .. } => self.ti(
                cx,
                format!("({raw} as i64) + {}", lo.unwrap()),
                Some((lo.unwrap(), hi.unwrap())),
            ),
            Ty::Bool => V::B(self.t(cx, "bool", format!("{raw} != 0"))),
            // an empty universe (an inferred one Next has not widened yet) has no value to
            // fold to, so the read stays a runtime enum no constant equals
            Ty::Enum(u) if w == 0 && u.len() == 1 => V::C(u.list[0].clone()),
            Ty::Enum(u) => V::E(u.clone(), raw.to_string()),
            Ty::Set(u) => V::Set(u.clone(), vec![(raw.to_string(), mask(u.len() as u32))]),
            Ty::Seq { .. } => V::Seq(Rc::new(t.clone()), raw.to_string()),
            Ty::Sparse { .. } => return Err("a sparse set inside a packed value".into()),
            Ty::Rec(fs) => {
                let mut off = 0;
                let mut out = Vec::new();
                for (n, ft) in fs {
                    let fw = ft.width()?;
                    let sub = if fw == 0 {
                        "0u64".to_string()
                    } else {
                        self.t(cx, "u64", format!("({raw} >> {off}) & {:#x}", mask(fw)))
                    };
                    out.push((n.clone(), self.decode(cx, ft, &sub)?));
                    off += fw;
                }
                norm(V::Rec(out))
            }
            Ty::Fun(kv) => {
                let mut off = 0;
                let mut out = Vec::new();
                for (k, ft) in kv {
                    let fw = ft.width()?;
                    let sub = if fw == 0 {
                        "0u64".to_string()
                    } else {
                        self.t(cx, "u64", format!("({raw} >> {off}) & {:#x}", mask(fw)))
                    };
                    out.push((k.clone(), self.decode(cx, ft, &sub)?));
                    off += fw;
                }
                norm(V::Fun(out))
            }
            Ty::Var { shapes, fields } => {
                let sw = clog2(shapes.len() as u128);
                let code = self.t(cx, "u64", format!("{raw} & {:#x}", mask(sw)));
                let mut off = sw;
                let mut out = Vec::new();
                for (n, ft) in fields {
                    let fw = ft.width()?;
                    let sub = if fw == 0 {
                        "0u64".to_string()
                    } else {
                        self.t(cx, "u64", format!("({raw} >> {off}) & {:#x}", mask(fw)))
                    };
                    out.push((n.clone(), self.decode(cx, ft, &sub)?));
                    off += fw;
                }
                mk_var(shapes.clone(), code, out)
            }
            Ty::Map { keys, val } => self.decode_map(cx, keys, val, raw)?,
        })
    }

    /// Requests that a sequence inferred from an Init that gives only <<>>, such as an empty
    /// bag, widen into a map, for a function `g` stored into it that is no sequence: the keys
    /// no sequence of `cap` elements holds, and the values. A key in 1..cap widens the map
    /// later, if it is ever stored
    fn widen_to_map(&self, elem: &Ty, cap: usize, g: &[(CV, V)]) {
        let Ty::Enum(u) = elem else {
            return;
        };
        let Some(path) = u.tag.as_deref().and_then(|t| t.strip_suffix("[_]")) else {
            return;
        };
        let dom = Univ::tagged(vec![], format!("{path}[dom]"));
        for (k, x) in g {
            if !matches!(k, CV::Int(i) if (1..=cap as i64).contains(i)) {
                want(&dom, k);
            }
            if let Some(x) = shape(self, x) {
                want(u, &x);
            }
        }
    }

    /// Whether the constant `x` is of the kind values of the aggregate or boolean type `t`
    /// are, so encoding it yields its bits or a check on its shape rather than no encoding;
    /// a variant record also holds untyped model values, which file themselves as shapes
    fn holds_kind(t: &Ty, x: &CV) -> bool {
        match t {
            Ty::Bool => matches!(x, CV::Bool(_)),
            Ty::Var { .. } => x.graph().is_some() || rec_parts(&V::C(x.clone())).is_some(),
            _ => x.graph().is_some(),
        }
    }

    /// The `t.width()` bits that encode `v`, recording range checks: a u64, or a u128 for a
    /// sequence wider than a word
    pub fn encode(&self, cx: &mut Cx, t: &Ty, v: &V) -> R<String> {
        if let Ty::Dyn = t {
            return Ok(format!("(({}) as u64)", self.lift(cx, v)?));
        }
        // a handle stored into a packed type is decoded into it first
        if let V::H(h) = v {
            let d = self.unlift(cx, t, h)?;
            return self.encode(cx, t, &d);
        }
        if matches!(v, V::RtFun(..))
            && let Ty::Rec(_) | Ty::Fun(_) = t
        {
            let (keys, like): (Vec<CV>, V) = match t {
                Ty::Rec(fs) => (
                    fs.iter().map(|(n, _)| CV::Str(n.clone())).collect(),
                    V::Rec(vec![]),
                ),
                Ty::Fun(kv) => (kv.iter().map(|(k, _)| k.clone()).collect(), V::Fun(vec![])),
                _ => unreachable!(),
            };
            let g = self.rtfun_on(cx, v, &keys, &like)?;
            return self.encode(cx, t, &g);
        }
        // a value that is no function, such as `NULL` or the model value a variant record
        // may be instead, makes a function leaf inferred from Init an enum of every value
        widen_kind(t, v);
        let w = t.width()?;
        // only a sequence is held in a u128; an aggregate holding one is never packed whole
        if w > 64 && !t.is_wide() {
            return Err(format!("a value of {w} bits does not fit a word: {t:?}"));
        }
        // one of several constants into an aggregate type: each member's encoding, whose
        // checks hold only when the value is that member
        if let V::E(u, c) = v
            && matches!(
                t,
                Ty::Seq { .. }
                    | Ty::Rec(_)
                    | Ty::Fun(_)
                    | Ty::Var { .. }
                    | Ty::Map { .. }
                    | Ty::Bool
            )
        {
            let mut acc: Option<String> = None;
            for (i, x) in u.list.iter().enumerate().rev() {
                let hit = format!("{c} == {i}");
                cx.conds.push(hit.clone());
                // a member of another kind, such as the model value a variable holds before
                // it holds a record, is outside the encoding where the value is that member,
                // as a record of another shape is
                let e = if Self::holds_kind(t, x) {
                    self.encode(cx, t, &V::C(x.clone()))
                } else {
                    widen_kind(t, &V::C(x.clone()));
                    let k = overflow(Why::Value, "value", "members of its kind");
                    self.check(cx, "false".into(), k);
                    Ok(Word::of(t).zero())
                };
                cx.conds.pop();
                let e = e?;
                acc = Some(match acc {
                    None => e,
                    Some(rest) => format!("(if {hit} {{ {e} }} else {{ {rest} }})"),
                });
            }
            // an inferred universe Next has not widened yet holds no value
            return Ok(acc.unwrap_or_else(|| Word::of(t).zero()));
        }
        Ok(match t {
            Ty::Dyn => unreachable!("encoded above"),
            Ty::Int { lo, hi, lo_e, hi_e } => {
                let (lo, hi) = (lo.unwrap(), hi.unwrap());
                let kind = |e: &Edge, detail: String| {
                    if e.is_constraint() {
                        Kind::Constrained
                    } else {
                        overflow(Why::Int, "integer", detail)
                    }
                };
                let (klo, khi) = (
                    kind(lo_e, format!("at least {lo}")),
                    kind(hi_e, format!("at most {hi}")),
                );
                let v = &self.int_of(cx, v.clone())?;
                if matches!(v, V::C(CV::Int(_)) | V::I(_)) {
                    reach(self.irange(v), lo, hi, lo_e, hi_e);
                }
                match v {
                    V::C(CV::Int(x)) => {
                        if *x < lo {
                            self.check(cx, "false".into(), klo);
                        }
                        if *x > hi {
                            self.check(cx, "false".into(), khi);
                        }
                        // a range a CONSTRAINT emptied holds no value, and the checks above fail
                        format!("{}u64", (x - lo).clamp(0, (hi - lo).max(0)))
                    }
                    V::I(c) => {
                        self.check(cx, format!("{c} >= {lo}"), klo);
                        self.check(cx, format!("{c} <= {hi}"), khi);
                        if w == 0 {
                            "0u64".into()
                        } else {
                            format!("(({c} - {lo}) as u64)")
                        }
                    }
                    // a constant that is not an integer, such as a model value read from an
                    // inferred universe before it widens to hold integers: TLC would store it,
                    // so a successor that reaches here stops the run rather than being encoded,
                    // and a leaf typed from Init's values is typed again as an enum
                    V::C(x) if !matches!(x, CV::Int(_)) => {
                        if let Edge::Inferred { leaf, .. } = lo_e {
                            WIDEN.with(|w| w.borrow_mut().push((leaf.to_string(), x.clone())));
                        }
                        let k = overflow(Why::Value, "integer", "integers only");
                        self.check(cx, "false".into(), k);
                        "0u64".into()
                    }
                    // an inferred universe Next has not widened yet holds no value, as for
                    // the aggregates above
                    V::E(u, _) if u.list.is_empty() => "0u64".into(),
                    _ => return Err(format!("expected an integer for {t:?}, got {v:?}")),
                }
            }
            Ty::Bool => match v {
                V::C(CV::Bool(b)) => format!("{}u64", *b as u64),
                V::B(c) => format!("({c} as u64)"),
                _ => return Err(format!("expected a boolean, got {v:?}")),
            },
            Ty::Enum(u) => {
                let code = match v {
                    V::C(x) if !u.idx.contains_key(x) => {
                        want(u, x);
                        let k = overflow(Why::Value, "enum", "a value of its universe");
                        self.check(cx, "false".into(), k);
                        "0u64".into()
                    }
                    _ => self.enum_code(cx, v, u)?,
                };
                if w == 0 { "0u64".into() } else { code }
            }
            Ty::Set(u) => {
                // a set over an empty universe, such as a field typed SUBSET {}, has no bits
                let ws = self.to_mask(cx, v, u)?;
                ws.first().map_or_else(|| "0u64".into(), |(w, _)| w.clone())
            }
            Ty::Map { keys, val } => self.encode_map(cx, keys, val, v)?,
            // a map stored where its domain is fixed: that domain, then its values
            Ty::Rec(fs) if matches!(v, V::Map { .. }) => {
                let ks: Vec<CV> = fs.iter().map(|(n, _)| CV::Str(n.clone())).collect();
                let Some(fixed) = self.map_fixed(cx, &ks, true, v)? else {
                    return Ok("0u64".into());
                };
                return self.encode(cx, t, &fixed);
            }
            Ty::Fun(kv) if matches!(v, V::Map { .. }) => {
                let ks: Vec<CV> = kv.iter().map(|(k, _)| k.clone()).collect();
                let Some(fixed) = self.map_fixed(cx, &ks, false, v)? else {
                    return Ok("0u64".into());
                };
                return self.encode(cx, t, &fixed);
            }
            // a packed sequence stored where the type fixes the domain, as `[1..n -> S]`
            Ty::Rec(_) | Ty::Fun(_) if matches!(v, V::Seq(..)) => {
                let ks: Vec<CV> = match t {
                    Ty::Rec(fs) => fs.iter().map(|(n, _)| CV::Str(n.clone())).collect(),
                    Ty::Fun(kv) => kv.iter().map(|(k, _)| k.clone()).collect(),
                    _ => unreachable!(),
                };
                let Some(fixed) = self.seq_fixed(cx, &ks, v)? else {
                    return Ok("0u64".into());
                };
                return self.encode(cx, t, &fixed);
            }
            Ty::Sparse { .. } => return Err("a sparse set inside a packed value".into()),
            Ty::Seq { elem, cap, cap_c } => match v {
                V::Seq(t2, c) if **t2 == *t => c.clone(),
                V::Seq(t2, c) if Self::seq_kin(t2, t) => self.seq_cast(cx, t2, c, t),
                V::Seq(t2, c) => self.seq_recast(cx, t2, c, t)?,
                V::Map { keys, dom, vals } => self.map_to_seq(cx, t, keys, dom, vals)?,
                _ => {
                    let (lw, ew, _) = Self::seq_parts(t);
                    let wd = Word::of(t);
                    let g = graph(v).ok_or_else(|| format!("expected a sequence, got {v:?}"))?;
                    // a record or a function on another domain is no sequence, and packing its
                    // values as one would make it equal to one
                    if seq_graph(v).is_none() {
                        self.widen_to_map(elem, cap.unwrap_or(0), &g);
                        let k = overflow(Why::Value, "sequence", "sequences only");
                        self.check(cx, "false".into(), k);
                        return Ok(wd.zero());
                    }

                    if g.len() > cap.unwrap() {
                        let k = if *cap_c {
                            Kind::Constrained
                        } else {
                            let n = cap.unwrap();
                            overflow(Why::SeqLen, "sequence", format!("at most {n} elements"))
                        };
                        self.check(cx, "false".into(), k);
                        return Ok(wd.zero());
                    }
                    let mut parts = vec![wd.lit(g.len())];
                    for (i, (_, x)) in g.iter().enumerate() {
                        let e = self.encode(cx, elem, x)?;
                        parts.push(wd.shl(&wd.up(&e), lw + ew * i as u32));
                    }
                    format!("({})", wd.or_all(&parts))
                }
            },
            // the field set's index, then each field the record has; a field it lacks is
            // zero, so equal records encode the same
            Ty::Var { shapes, fields } => {
                let Some((shape, fs)) = rec_parts(v) else {
                    return Err(format!("expected a record for {t:?}, got {v:?}"));
                };
                let mut parts = Vec::new();
                match &shape {
                    V::C(x) if !shapes.idx.contains_key(x) => {
                        // a record of a field set the type lacks files its values, from which
                        // the next round types that field set's fields; a model value files
                        // itself
                        if crate::ty::is_atom_shape(x) {
                            want(shapes, x);
                        } else if shapes.tag.is_some() {
                            match possible(self, v) {
                                Some(ps) => ps.iter().for_each(|p| want(shapes, p)),
                                None => {
                                    if let Some(rep) = self::shape(self, v) {
                                        want(shapes, &rep);
                                    }
                                }
                            }
                        }
                        let k = overflow(Why::Value, "record", "records of its shapes");
                        self.check(cx, "false".into(), k);
                        return Ok("0u64".into());
                    }
                    _ => parts.push(self.enum_code(cx, &shape, shapes)?),
                }
                let mut off = clog2(shapes.len() as u128);
                for (n, ft) in fields {
                    let fw = ft.width()?;
                    if let Some((_, x)) = fs.iter().find(|(m, _)| m == n) {
                        let has = self.has_field(cx, &shape, n)?;
                        let e = match &has {
                            V::C(CV::Bool(false)) => None,
                            V::C(_) => Some(self.encode(cx, ft, x)?),
                            V::B(g) => {
                                let e = Self::under(cx, g, true, |cx| self.encode(cx, ft, x))?;
                                Some(format!("(if {g} {{ {e} }} else {{ 0u64 }})"))
                            }
                            _ => unreachable!(),
                        };
                        if let Some(e) = e
                            && fw > 0
                        {
                            parts.push(format!("({e} << {off})"));
                        }
                    }
                    off += fw;
                }
                format!("({})", parts.join(" | "))
            }
            Ty::Rec(_) | Ty::Fun(_) => {
                let kv: Vec<(CV, Ty)> = match t {
                    Ty::Rec(fs) => fs
                        .iter()
                        .map(|(n, t)| (CV::Str(n.clone()), t.clone()))
                        .collect(),
                    Ty::Fun(kv) => kv.clone(),
                    _ => unreachable!(),
                };
                let Some(g) = graph(v) else {
                    return Err(format!("expected an aggregate for {t:?}, got {v:?}"));
                };
                if g.len() != kv.len() || g.iter().zip(&kv).any(|((a, _), (b, _))| a != b) {
                    if let Ty::Rec(fs) = t {
                        self.widen_rec_shape(Ty::rec_path(fs), v);
                    }
                    let k = overflow(Why::Value, "function", "its fixed domain");
                    self.check(cx, "false".into(), k);
                    return Ok("0u64".into());
                }
                let mut off = 0;
                let mut parts = Vec::new();
                for ((_, x), (_, ft)) in g.iter().zip(&kv) {
                    let fw = ft.width()?;
                    let e = self.encode(cx, ft, x)?;
                    if fw > 0 {
                        parts.push(format!("({e} << {off})"));
                    }
                    off += fw;
                }
                if parts.is_empty() {
                    "0u64".into()
                } else {
                    format!("({})", parts.join(" | "))
                }
            }
        })
    }

    /// The constant bits of `v` (generation time, for initial states); only a sequence wider
    /// than a word has bits past the low 64
    pub fn encode_const(&self, t: &Ty, v: &CV) -> R<u128> {
        let bad = || format!("initial value {v} does not fit {t:?}");
        Ok(match t {
            Ty::Dyn => {
                let lit = self.h_const(v)?;
                lit.trim_end_matches("u32").parse::<u128>().unwrap()
            }
            Ty::Var { shapes, fields } => {
                // a model value the record may be instead: its index, and no fields
                if let CV::Model(_) = v {
                    return Ok(*shapes.idx.get(v).ok_or_else(bad)? as u128);
                }
                let CV::Rec(fs) = v else {
                    return Err(bad());
                };
                let names = CV::set(fs.iter().map(|(n, _)| CV::Str(n.clone())).collect());
                let mut m = *shapes.idx.get(&names).ok_or_else(bad)? as u128;
                let mut off = clog2(shapes.len() as u128);
                for (n, ft) in fields {
                    let fw = ft.width()?;
                    if let Some((_, x)) = fs.iter().find(|(k, _)| k == n) {
                        let bits = self.encode_const(ft, x)?;
                        // a zero-width field may sit at bit 64, past where a shift is defined
                        if fw > 0 {
                            m |= bits << off;
                        }
                    }
                    off += fw;
                }
                m
            }
            Ty::Int { lo, hi, .. } => {
                let x = v.as_int()?;
                if x < lo.unwrap() || x > hi.unwrap() {
                    return Err(bad());
                }
                (x - lo.unwrap()) as u128
            }
            Ty::Bool => v.as_bool()? as u128,
            Ty::Enum(u) => *u.idx.get(v).ok_or_else(bad)? as u128,
            Ty::Set(u) => {
                let mut m = 0u128;
                for x in v.elems()? {
                    m |= 1 << u.idx.get(&x).ok_or_else(bad)?;
                }
                m
            }
            Ty::Sparse { .. } => return Err("a sparse set inside a packed value".into()),
            Ty::Seq { elem, cap, .. } => {
                let (lw, ew, _) = Self::seq_parts(t);
                let g = v.graph().ok_or_else(bad)?;
                // a function whose domain is not 1..n is no sequence, though it may fit one
                let keyed = g
                    .iter()
                    .enumerate()
                    .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1));
                if g.len() > cap.unwrap() || !keyed {
                    return Err(bad());
                }
                let mut m = g.len() as u128;
                for (i, (_, x)) in g.iter().enumerate() {
                    m |= self.encode_const(elem, x)? << (lw + ew * i as u32);
                }
                m
            }
            Ty::Rec(_) | Ty::Fun(_) => {
                let kv: Vec<(CV, Ty)> = match t {
                    Ty::Rec(fs) => fs
                        .iter()
                        .map(|(n, t)| (CV::Str(n.clone()), t.clone()))
                        .collect(),
                    Ty::Fun(kv) => kv.clone(),
                    _ => unreachable!(),
                };
                let g = v.graph().ok_or_else(bad)?;
                if g.len() != kv.len() || g.iter().zip(&kv).any(|((a, _), (b, _))| a != b) {
                    return Err(bad());
                }
                let mut off = 0;
                let mut m = 0u128;
                for ((_, x), (_, ft)) in g.iter().zip(&kv) {
                    let fw = ft.width()?;
                    let bits = self.encode_const(ft, x)?;
                    // a zero-width field may sit at bit 64, past where a shift is defined
                    if fw > 0 {
                        m |= bits << off;
                    }
                    off += fw;
                }
                m
            }
            Ty::Map { keys, val } => self.encode_map_const(keys, val, v)?,
        })
    }

    /// The words of a constant sequence of type `t` spanning several words, low first
    fn encode_seq_words(&self, t: &Ty, v: &CV) -> R<Vec<u64>> {
        let bad = || format!("initial value {v} does not fit {t:?}");
        let Ty::Seq { elem, cap, .. } = t else {
            return Err(bad());
        };
        let (lw, ew, _) = Self::seq_parts(t);
        let g = v.graph().ok_or_else(bad)?;
        let keyed = g
            .iter()
            .enumerate()
            .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1));
        if g.len() > cap.unwrap() || !keyed {
            return Err(bad());
        }
        let mut ws = vec![0u64; t.width()?.div_ceil(64) as usize];
        let mut put = |at: u32, x: u64| {
            let (i, off) = ((at / 64) as usize, at % 64);
            ws[i] |= x << off;
            if off > 0 && i + 1 < ws.len() {
                ws[i + 1] |= x >> (64 - off);
            }
        };
        put(0, g.len() as u64);
        for (i, (_, x)) in g.iter().enumerate() {
            put(lw + ew * i as u32, self.encode_const(elem, x)? as u64);
        }
        Ok(ws)
    }

    /// Packs a constant variable value into `words`
    pub fn pack_const(&self, lay: &Lay, v: &CV, words: &mut [u64]) -> R<()> {
        match lay {
            Lay::Leaf(p, t) => {
                let bits = self.encode_const(t, v)? as u64;
                if p.width > 0 {
                    words[p.w] |= bits << p.off;
                }
            }
            Lay::Wide(ps, t) => {
                let ws = self.encode_seq_words(t, v)?;
                for (p, x) in ps.iter().zip(ws) {
                    words[p.w] |= x << p.off;
                }
            }
            Lay::Set(u, ps) => {
                for x in v.elems()? {
                    let i = *u
                        .idx
                        .get(&x)
                        .ok_or_else(|| format!("{x} outside the set's universe"))?;
                    let p = ps[i / 64];
                    words[p.w] |= 1 << (p.off + (i % 64) as u32);
                }
            }
            Lay::Sparse(t, n, ps) => self.pack_sparse(t, n, ps, v, words)?,
            Lay::Rec(_) | Lay::Fun(_) => {
                let kl: Vec<(CV, &Lay)> = match lay {
                    Lay::Rec(fs) => fs.iter().map(|(n, l)| (CV::Str(n.clone()), l)).collect(),
                    Lay::Fun(kv) => kv.iter().map(|(k, l)| (k.clone(), l)).collect(),
                    _ => unreachable!(),
                };
                let g = v
                    .graph()
                    .ok_or_else(|| format!("{v} is not an aggregate"))?;
                if g.len() != kl.len() || g.iter().zip(&kl).any(|((a, _), (b, _))| a != b) {
                    return Err(format!("{v} does not match its layout"));
                }
                for ((_, x), (_, l)) in g.iter().zip(kl) {
                    self.pack_const(l, x, words)?;
                }
            }
            Lay::Map { .. } => self.pack_map_const(lay, v, words)?,
        }
        Ok(())
    }

    // ---- state variables ------------------------------------------------------

    pub fn read_var(&self, cx: &mut Cx, v: &str) -> R<V> {
        self.state_reads.set(self.state_reads.get() + 1);
        if cx.primed {
            cx.used_prime = true;
            return cx
                .assigns
                .get(v)
                .cloned()
                .ok_or_else(|| format!("{v}' read before it is assigned"));
        }
        if cx.init {
            return cx
                .assigns
                .get(v)
                .cloned()
                .ok_or_else(|| format!("{v} read before Init assigns it"));
        }
        if let Some(o) = &cx.over {
            return o.get(v).cloned().ok_or_else(|| {
                format!(
                    "{v} read in the second action of \\cdot, which the first leaves unassigned"
                )
            });
        }
        // TLC evaluates a POSTCONDITION with no state, so a variable there is its error
        if cx.src.is_none() && self.builtins.in_post() {
            return Err(eval_error(format!(
                "In evaluation, the identifier {v} is either undefined or not an operator."
            )));
        }
        let src = cx
            .src
            .ok_or_else(|| format!("{v} read where there is no state"))?;
        let key = format!("{src}.{v}");
        if let Some(x) = cx.cache.get(&key) {
            return Ok(x.clone());
        }
        let lay = self
            .layout
            .as_ref()
            .ok_or("state read before the layout exists")?
            .vars
            .iter()
            .find(|(n, _)| n == v)
            .unwrap()
            .1
            .clone();
        let x = self.read_lay(cx, src, &lay)?;
        cx.cache.insert(key, x.clone());
        Ok(x)
    }

    /// The type the state layout stores variable `v` as, when it is stored in leaves of its
    /// own and the layout exists
    pub fn var_ty(&self, v: &str) -> Option<Ty> {
        let lay = self.layout.as_ref()?;
        match &lay.vars.iter().find(|(n, _)| n == v)?.1 {
            Lay::Leaf(_, t) | Lay::Wide(_, t) => Some(t.clone()),
            _ => None,
        }
    }

    pub fn read_lay(&self, cx: &mut Cx, src: &'static str, lay: &Lay) -> R<V> {
        Ok(match lay {
            Lay::Leaf(p, t) => {
                if p.width == 0 {
                    return self.decode(cx, t, "0u64");
                }
                let raw = self.t(
                    cx,
                    "u64",
                    format!("({src}[{}] >> {}) & {:#x}", p.w, p.off, mask(p.width)),
                );
                let v = self.decode(cx, t, &raw)?;
                if let V::I(c) | V::B(c) | V::E(_, c) | V::Seq(_, c) = &v {
                    self.reads.borrow_mut().insert(c.clone(), (src, p.id));
                }
                v
            }
            Lay::Wide(ps, t) => {
                let w = Word::of(t);
                // every part but the last fills its word
                let words: Vec<String> = ps
                    .iter()
                    .map(|p| match p.width {
                        64 => format!("{src}[{}]", p.w),
                        _ => format!("(({src}[{}] >> {}) & {:#x})", p.w, p.off, mask(p.width)),
                    })
                    .collect();
                let code = match words.as_slice() {
                    [lo, hi] => format!("({lo} as u128) | ({hi} as u128) << 64"),
                    _ => format!("[{}]", words.join(", ")),
                };
                let raw = self.t(cx, &w.ty(), code);
                self.reads.borrow_mut().insert(raw.clone(), (src, ps[0].id));
                V::Seq(Rc::new(t.clone()), raw)
            }
            Lay::Set(u, ps) => {
                let mut ws = Vec::new();
                for p in ps {
                    let c = self.t(
                        cx,
                        "u64",
                        format!("({src}[{}] >> {}) & {:#x}", p.w, p.off, mask(p.width)),
                    );
                    self.reads.borrow_mut().insert(c.clone(), (src, p.id));
                    ws.push((c, mask(p.width)));
                }
                V::Set(u.clone(), ws)
            }
            Lay::Sparse(t, n, ps) => self.read_sparse(cx, src, t, n, ps)?,
            Lay::Rec(fs) => V::Rec(
                fs.iter()
                    .map(|(n, l)| Ok((n.clone(), self.read_lay(cx, src, l)?)))
                    .collect::<R<_>>()?,
            ),
            Lay::Fun(kv) => norm(V::Fun(
                kv.iter()
                    .map(|(k, l)| Ok((k.clone(), self.read_lay(cx, src, l)?)))
                    .collect::<R<_>>()?,
            )),
            Lay::Map { .. } => self.read_map(cx, src, lay)?,
        })
    }

    /// Requests that a record type `Ty::infer` gave under `path` be typed again for a
    /// record `v` of other fields Next stores into it, such as one of several event kinds: one
    /// value of `v`'s shape filed under the record's path makes the next round type it as an
    /// enum of the records stored, which then widens by value. A record type an invariant
    /// gave stays a refusal
    fn widen_rec_shape(&self, path: Option<String>, v: &V) {
        let is_rec = match v {
            V::Rec(_) => true,
            V::C(c) => matches!(c, CV::Rec(_)),
            _ => false,
        };
        if let Some(path) = path
            && is_rec
            && let Some(rep) = shape(self, v)
        {
            want(&Univ::tagged(vec![], path), &rep);
        }
    }

    fn is_read(&self, code: &str, id: usize) -> bool {
        self.reads.borrow().get(code) == Some(&("s", id))
    }

    /// Writes of `v` into `t`, skipping leaves that still hold what was read from `s`
    pub fn write_lay(
        &self,
        cx: &mut Cx,
        lay: &Lay,
        v: &V,
        out: &mut Vec<(usize, u32, u32, String)>,
    ) -> R<()> {
        match lay {
            Lay::Leaf(p, t) => {
                if let V::I(c) | V::B(c) | V::E(_, c) | V::Seq(_, c) = v
                    && self.is_read(c, p.id)
                {
                    return Ok(());
                }
                let raw = self.encode(cx, t, v)?;
                if p.width > 0 {
                    out.push((p.w, p.off, p.width, raw));
                }
            }
            Lay::Wide(ps, t) => {
                if let V::Seq(_, c) = v
                    && self.is_read(c, ps[0].id)
                {
                    return Ok(());
                }
                let w = Word::of(t);
                let raw = self.encode(cx, t, v)?;
                let raw = self.t(cx, &w.ty(), raw);
                for (i, p) in ps.iter().enumerate() {
                    let word = match ps.len() {
                        2 if i == 0 => format!("({raw} as u64)"),
                        2 => format!("(({raw} >> 64) as u64)"),
                        _ => format!("{raw}[{i}]"),
                    };
                    out.push((p.w, p.off, p.width, word));
                }
            }
            Lay::Set(u, ps) => {
                let ws = self.to_mask(cx, v, u)?;
                for ((code, _), p) in ws.iter().zip(ps) {
                    if !self.is_read(code, p.id) {
                        out.push((p.w, p.off, p.width, code.clone()));
                    }
                }
            }
            Lay::Map { .. } => self.write_map(cx, lay, v, out)?,
            Lay::Rec(fs) if matches!(v, V::Map { .. }) => {
                let ks: Vec<CV> = fs.iter().map(|(n, _)| CV::Str(n.clone())).collect();
                if let Some(fixed) = self.map_fixed(cx, &ks, true, v)? {
                    self.write_lay(cx, lay, &fixed, out)?;
                }
            }
            Lay::Fun(kv) if matches!(v, V::Map { .. }) => {
                let ks: Vec<CV> = kv.iter().map(|(k, _)| k.clone()).collect();
                if let Some(fixed) = self.map_fixed(cx, &ks, false, v)? {
                    self.write_lay(cx, lay, &fixed, out)?;
                }
            }
            Lay::Rec(_) | Lay::Fun(_) if matches!(v, V::Seq(..)) => {
                let ks: Vec<CV> = match lay {
                    Lay::Rec(fs) => fs.iter().map(|(n, _)| CV::Str(n.clone())).collect(),
                    Lay::Fun(kv) => kv.iter().map(|(k, _)| k.clone()).collect(),
                    _ => unreachable!(),
                };
                if let Some(fixed) = self.seq_fixed(cx, &ks, v)? {
                    self.write_lay(cx, lay, &fixed, out)?;
                }
            }
            Lay::Sparse(..) => {
                let v = self.materialize(cx, v)?;
                self.write_sparse(cx, lay, &v, out)?
            }
            Lay::Rec(_) | Lay::Fun(_) => {
                let kl: Vec<(CV, &Lay)> = match lay {
                    Lay::Rec(fs) => fs.iter().map(|(n, l)| (CV::Str(n.clone()), l)).collect(),
                    Lay::Fun(kv) => kv.iter().map(|(k, l)| (k.clone(), l)).collect(),
                    _ => unreachable!(),
                };
                let on;
                let v = if matches!(v, V::RtFun(..)) {
                    let keys: Vec<CV> = kl.iter().map(|(k, _)| k.clone()).collect();
                    let like = if matches!(lay, Lay::Rec(_)) {
                        V::Rec(vec![])
                    } else {
                        V::Fun(vec![])
                    };
                    on = self.rtfun_on(cx, v, &keys, &like)?;
                    &on
                } else {
                    v
                };
                let Some(g) = graph(v) else {
                    if let (Lay::Fun(kv), V::Seq(..)) = (lay, v) {
                        widen_to_seq(kv);
                    }
                    return Err(format!("expected an aggregate, got {v:?}"));
                };
                if g.len() != kl.len() || g.iter().zip(&kl).any(|((a, _), (b, _))| a != b) {
                    if let Lay::Rec(fs) = lay {
                        self.widen_rec_shape(lay_rec_path(fs), v);
                    }
                    let k = overflow(Why::Value, "function", "its fixed domain");
                    self.check(cx, "false".into(), k);
                    return Ok(());
                }
                for ((_, x), (_, l)) in g.iter().zip(kl) {
                    self.write_lay(cx, l, x, out)?;
                }
            }
        }
        Ok(())
    }

    // ---- names and operators ----------------------------------------------------

    /// `body` for one element of a runtime set, its checks guarded by membership `g`. An
    /// element whose body TLC could not evaluate, such as one applying a function outside its
    /// domain, is TLC's error if it is ever a member, and is skipped (None)
    pub(crate) fn member_ev(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        g: &V,
        body: &'a Ast,
    ) -> R<Option<V>> {
        self.ev_reached(cx, env, g, true, body)
    }

    /// Evaluates `x` as `ev_after` does. Where `x` fails as TLC's evaluation fails, such as a
    /// CHOOSE over an empty set, and `c` is known only at run time, that is TLC's error where
    /// `c` is `want`, the only place TLC evaluates `x`: it becomes a check, and the value is
    /// None, so the caller goes on as if `x` were never reached
    pub(crate) fn ev_reached(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        c: &V,
        want: bool,
        x: &'a Ast,
    ) -> R<Option<V>> {
        match self.ev_after(cx, env, c, want, x) {
            Ok(v) => Ok(Some(v)),
            // never reached
            Err(m)
                if m.starts_with(crate::cv::EVAL_ERROR)
                    && matches!(c, V::C(CV::Bool(b)) if *b != want) =>
            {
                Ok(None)
            }
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) && matches!(c, V::B(_)) => {
                let ok = if want {
                    self.not(cx, c.clone())?
                } else {
                    c.clone()
                };
                self.check(cx, bv(&ok)?, Kind::Error);
                Ok(None)
            }
            Err(m) => Err(m),
        }
    }

    /// `\\A` (`forall`) or `\\E` over runtime members, such as functions whose domain varies,
    /// whose order TLC visits them in (value order) is not known at generation
    fn quant_unordered(
        &self,
        cx: &mut Cx,
        forall: bool,
        combos: Vec<(Env<'a>, V)>,
        body: &'a Ast,
    ) -> R<V> {
        self.search_unordered(cx, forall, combos, |cx, e2, g| {
            self.ev_after(cx, e2, g, true, body)
        })
    }

    /// `\\A` (`forall`) or `\\E` of `body` over `items`, each present where its guard holds,
    /// in an order TLC follows and the generator does not. Without an error the result is
    /// the same in any order. With one, TLC raises it when no item decides the search, since
    /// it then visits every item; when one does, whether TLC reaches the error first depends
    /// on that order, so the run stops as one it cannot reproduce
    pub(crate) fn search_unordered<T>(
        &self,
        cx: &mut Cx,
        forall: bool,
        items: Vec<(T, V)>,
        mut body: impl FnMut(&mut Cx, &T, &V) -> R<V>,
    ) -> R<V> {
        use V::*;
        let mut errs = Vec::new();
        let mut decides = Vec::new();
        let mut outs = Vec::new();
        for (t, g) in items {
            if matches!(g, C(CV::Bool(false))) {
                continue;
            }
            let (v, err) = self.errors_apart(cx, |cx| match body(cx, &t, &g) {
                Ok(v) => Ok(Some(v)),
                Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => Ok(None),
                Err(m) => Err(m),
            })?;
            // a body TLC cannot evaluate on this item is its error wherever it is present
            let Some(v) = v else {
                errs.push(g);
                continue;
            };
            let ok = self.not(cx, err.clone())?;
            let out = if forall { self.not(cx, v)? } else { v };
            let out = self.and(cx, g, out)?;
            decides.push(self.and(cx, out.clone(), ok)?);
            errs.push(err);
            outs.push(out);
        }
        let err = self.any(cx, errs)?;
        let decided = self.any(cx, decides)?;
        let undecided = self.not(cx, decided.clone())?;
        let raised = self.and(cx, err.clone(), undecided)?;
        let raised = self.not(cx, raised)?;
        self.check(cx, bv(&raised)?, Kind::Error);
        let unordered = self.and(cx, err, decided)?;
        let unordered = self.not(cx, unordered)?;
        let k = overflow(Why::Value, "comparison", "values it orders");
        self.check(cx, bv(&unordered)?, k);
        let some = self.any(cx, outs)?;
        if forall { self.not(cx, some) } else { Ok(some) }
    }

    /// Stages `f` with the TLC evaluation-error checks it raises taken out, returning when
    /// one of them fails, for the caller to raise as it decides; other checks stay raised
    fn errors_apart<T>(&self, cx: &mut Cx, f: impl FnOnce(&mut Cx) -> R<T>) -> R<(T, V)> {
        let n = cx.checks.len();
        let ne = cx.err_at.len();
        let raised = cx.raised;
        let logged: Vec<(usize, usize)> =
            cx.logs.iter().map(|l| (l.entries.len(), l.count)).collect();
        let was = std::mem::replace(&mut cx.no_merge, true);
        let r = f(cx);
        cx.no_merge = was;
        let added: Vec<(String, Kind)> = cx.checks.drain(n..).collect();
        cx.err_at.truncate(ne);
        cx.check_ix.retain(|_, (i, _, _)| *i < n);
        cx.raised = raised;
        for (l, (k, count)) in cx.logs.iter_mut().zip(logged) {
            l.entries.truncate(k);
            l.ix.retain(|_, j| *j < k);
            l.count = count;
        }
        let v = r?;
        let mut fails = Vec::new();
        for (code, kind) in added {
            if kind.raises() {
                fails.push(V::B(self.t(cx, "bool", format!("!({code})"))));
            } else {
                self.push_check(cx, code, kind);
            }
        }
        Ok((v, self.any(cx, fails)?))
    }

    /// Stages `f` once per branch under `key`: a later use on this branch, or on a branch
    /// forked from it, reuses the value and raises again the checks staging raised, guarded
    /// by that use's conds
    fn memo_ev(&self, cx: &mut Cx, key: String, f: impl FnOnce(&mut Cx) -> R<V>) -> R<V> {
        // Init assigns as it goes, so a read there can mean different values
        if cx.init {
            return f(cx);
        }
        let key = ctx_key(cx, key);
        // a value computed only where its staging's conds hold is no value where they may not
        if let Some(m) = cx
            .memo
            .get(&key)
            .filter(|m| !m.reach || cx.conds.starts_with(&m.conds))
            .cloned()
        {
            if m.read_state {
                self.state_reads.set(self.state_reads.get() + 1);
            }
            cx.used_prime |= m.used_prime;
            // a staging in progress that reuses a value only its conds give is bound by
            // them too
            if m.reach {
                self.mark_guarded();
            }
            // the checks staging raised must hold under this use's guards, as staging again
            // would make them; under the same guards or more they hold already, but a
            // staging in progress must still log them for its own later uses
            let held = cx.conds.starts_with(&m.conds);
            for (inner, c, k) in m.checks {
                let n = cx.conds.len();
                cx.conds.extend(inner);
                // a value a guard's staging cut short, read here by an assignment, is read at
                // its full length, as staging it here would have found
                if k == Kind::Truncated && truncation() != Kind::Truncated {
                    self.check(cx, c.clone(), truncation());
                }
                if held {
                    self.log_check(cx, &c, k);
                } else {
                    self.check(cx, c, k);
                }
                cx.conds.truncate(n);
            }
            return Ok(m.v);
        }
        let (reads, raised, unlogged, prime, uncached, guarded) = (
            self.state_reads.get(),
            cx.raised,
            cx.unlogged,
            cx.used_prime,
            self.builtins.uncached(),
            self.guarded_code.get(),
        );
        cx.used_prime = false;
        cx.logs.push(Log {
            base: cx.conds.len(),
            ..Default::default()
        });
        let r = f(cx);
        let log = cx.logs.pop().unwrap();
        let used_prime = cx.used_prime;
        cx.used_prime |= prime;
        let v = r?;
        // a check pushed past `check`, or dropped after it, is not in the log to replay, and
        // a register read or a draw TLC makes again at each evaluation
        if cx.raised == raised + log.count
            && cx.unlogged == unlogged
            && self.builtins.uncached() == uncached
        {
            let read_state = self.state_reads.get() != reads;
            let checks = self.fold_errors(cx, log.entries);
            cx.memo.insert(
                key,
                Memo {
                    v: v.clone(),
                    checks,
                    conds: cx.conds.clone(),
                    read_state,
                    used_prime,
                    reach: self.guarded_code.get() != guarded,
                },
            );
        }
        Ok(v)
    }

    /// A memoized staging's checks with those that stop the run folded into one per kind,
    /// an overflow's per site, which fails where any of them does: each reuse raises every
    /// check under its own guards, so a staging that reuses others, each with checks of their
    /// own, as recursion does, would raise them all again at every level
    fn fold_errors(&self, cx: &mut Cx, checks: Vec<Logged>) -> Vec<Logged> {
        let mut rest = Vec::new();
        let mut stops: Vec<(Kind, Vec<Logged>)> = Vec::new();
        for c in checks {
            if !matches!(c.2, Kind::Error | Kind::Overflow(_)) {
                rest.push(c);
                continue;
            }
            match stops.iter_mut().find(|(k, _)| *k == c.2) {
                Some((_, cs)) => cs.push(c),
                None => stops.push((c.2, vec![c])),
            }
        }
        for (kind, cs) in stops {
            if cs.len() < 2 {
                rest.extend(cs);
                continue;
            }
            let fails: Vec<String> = cs
                .into_iter()
                .map(|(mut inner, ok, _)| {
                    inner.push(format!("!({ok})"));
                    format!("({})", inner.join(" && "))
                })
                .collect();
            let any = self.t(cx, "bool", fails.join(" | "));
            rest.push((vec![], format!("!{any}"), kind));
        }
        rest
    }

    /// The value of `n`, which the cfg substitutes by `r`
    fn substituted_ident(&self, cx: &mut Cx, n: &str, r: &str) -> R<V> {
        // TLC evaluates the substituted definition's body at each use, against the other
        // definitions' values. Its own value comes first, which says whether it draws
        let v = self.ident(cx, &None, r)?;
        if let Some(d) = self.defs.get(r).filter(|d| d.params.is_empty()) {
            // a body that draws draws afresh at each use in an ASSUME, and is refused
            // outside one
            if self.builtins.drew(r) && self.builtins.in_assume() {
                let name = self.builtins.fresh_name(n, r);
                let was = self.builtins.redraw(false);
                self.builtins
                    .enter(crate::const_eval::FrameKind::Def, &name);
                let v = self.ev(cx, &None, &d.body);
                self.builtins.redraw(was);
                self.builtins.leave(true, &name)?;
                return v;
            }
            // one that only reads drawn values has their value at every use, while the
            // definition's own value drew apart from them
            if !self.builtins.drew(r) && self.builtins.draws_via(r) {
                let key = format!("{n} <- {r}");
                if let Some(c) = self.memo.borrow().get(&key) {
                    return Ok(V::C(c.clone()));
                }
                let was = self.builtins.redraw(false);
                self.builtins.enter(crate::const_eval::FrameKind::Def, &key);
                let v = self.ev(cx, &None, &d.body);
                self.builtins.redraw(was);
                let constant = matches!(v, Ok(V::C(_)));
                let left = self.builtins.leave(constant, &key)?;
                if let Ok(V::C(c)) = &v
                    && left.memoize
                {
                    self.memo.borrow_mut().insert(key, c.clone());
                }
                return v;
            }
        }
        self.builtins.substituted(n, r)?;
        Ok(v)
    }

    fn ident(&self, cx: &mut Cx, env: &Env<'a>, n: &str) -> R<V> {
        if let Some(n) = n.strip_prefix(STANDARD) {
            return self.standard_ident(n);
        }
        if let Some(f) = lookup_frame(env, n) {
            return match f.b.clone() {
                Bind::Val(v) => Ok(v),
                Bind::Lazy(a, e) if cx.fresh.is_some() && f.id <= cx.enabled_at => {
                    // written outside the ENABLED, where substitution reached its primes
                    let key = format!("L{:x}.{}.s", a as *const Ast as usize, frame_id(&e));
                    let was = cx.fresh.take();
                    let v = self.memo_ev(cx, key, |cx| self.ev(cx, &e, a));
                    cx.fresh = was;
                    v
                }
                Bind::Lazy(a, e) => {
                    let key = format!("L{:x}.{}", a as *const Ast as usize, frame_id(&e));
                    self.scoped(cx, a, |cx| self.memo_ev(cx, key, |cx| self.ev(cx, &e, a)))
                }
                Bind::Op(..) => Err(format!("operator {n} used as a value")),
            };
        }
        if self.vars.iter().any(|v| v == n) {
            return self.read_var(cx, n);
        }
        if cx.primed && is_fresh(&cx.fresh, n) {
            // a read of the state the ENABLED is trying, which no memo may outlive
            self.state_reads.set(self.state_reads.get() + 1);
            cx.used_prime = true;
            return cx
                .assigns
                .get(n)
                .cloned()
                .ok_or_else(|| format!("{n}' read under ENABLED before the action assigns it"));
        }
        if let Some(r) = self.subst.get(n)
            && r != n
        {
            // a replacement that refers back to the name it replaces would recurse without end
            if !self.resolving.borrow_mut().insert(n.to_string()) {
                self.subst_cycle.set(true);
                return Err(format!("the cfg's substitution for {n} refers back to {n}"));
            }
            let v = self.substituted_ident(cx, n, r);
            self.resolving.borrow_mut().remove(n);
            return v;
        }
        if let Some(c) = self.consts.get(n) {
            return Ok(V::C(c.clone()));
        }
        if let Some(d) = self.defs.get(n).copied() {
            if !d.params.is_empty() {
                return Err(format!("operator {n} used without arguments"));
            }
            // TLC computes a definition the cfg substitutes for a constant apart from the
            // others, so what the ones it reads drew is drawn again for it rather than lent
            if self.builtins.redrawing() && (self.builtins.drew(n) || self.builtins.draws_via(n)) {
                let name = self.builtins.redraw_name(n);
                self.builtins
                    .enter(crate::const_eval::FrameKind::Def, &name);
                let v = self.ev(cx, &None, &d.body);
                self.builtins.leave(matches!(v, Ok(V::C(_))), &name)?;
                return v;
            }
            if let Some(c) = self.memo.borrow().get(n) {
                self.builtins.read_def(n);
                return Ok(V::C(c.clone()));
            }
            let before = self.state_reads.get();
            let raised = (cx.raised, cx.unlogged);
            // TLC computes a constant definition once, so what its Java operators draw,
            // print or set is kept only when the value is memoized for the whole model
            self.builtins.enter(crate::const_eval::FrameKind::Def, n);
            // only a substituted definition's own body draws again, so the value memoized for
            // any other definition is the one TLC computes for it
            let was = self.builtins.redraw(self.subst.values().any(|r| r == n));
            let v = self.nested(n, || {
                self.memo_ev(cx, format!("D{n}"), |cx| self.ev(cx, &None, &d.body))
            });
            self.builtins.redraw(was);
            // a constant that came from reading a constant-valued variable (in Init, or a
            // primed read of an assigned constant) holds only in this branch, and one whose
            // evaluation raised checks must raise them again at each use, under its guards
            let constant = matches!(v, Ok(V::C(_)))
                && self.state_reads.get() == before
                && (cx.raised, cx.unlogged) == raised;
            let left = self.builtins.leave(constant, n)?;
            let v = v?;
            if let V::C(c) = &v
                && left.memoize
            {
                self.memo.borrow_mut().insert(n.to_string(), c.clone());
            }
            return Ok(v);
        }
        self.standard_ident(n)
    }

    /// The value of the name `n` the evaluator gives itself: `Nat`, `Int`, `STRING`, `BOOLEAN`
    /// or one of TLC's
    fn standard_ident(&self, n: &str) -> R<V> {
        Ok(V::C(match n {
            "Nat" => CV::Sym(Box::new(Sym::Nat)),
            "Int" => CV::Sym(Box::new(Sym::Int)),
            "STRING" => CV::Sym(Box::new(Sym::Str)),
            "BOOLEAN" => CV::set(vec![CV::Bool(false), CV::Bool(true)]),
            _ => match self.builtins.tlc_name(n) {
                Some(r) => r?,
                None => return Err(format!("unknown name {n}")),
            },
        }))
    }

    /// The operator an argument names, for an operator parameter
    fn op_arg(&self, env: &Env<'a>, a: &'a Ast) -> R<Bind<'a>> {
        match a {
            Ast::Lambda(ps, body) => Ok(Bind::Op(ps, None, body, env.clone())),
            Ast::Ident(n) | Ast::Apply(n, _) => {
                if let Some(b @ Bind::Op(..)) = lookup(env, n) {
                    return Ok(b.clone());
                }
                let d = self
                    .defs
                    .get(n.as_str())
                    .ok_or_else(|| format!("unknown operator {n}"))?;
                Ok(Bind::Op(&d.params, Some(&d.op_arity), &d.body, None))
            }
            _ => Err(format!("{a:?} passed as an operator")),
        }
    }

    /// The scope a call's body runs in: the operator's own scope plus its parameters
    pub fn bind_call(
        &self,
        callee: &Env<'a>,
        params: &'a [String],
        arity: Option<&'a [usize]>,
        args: &'a [Ast],
        caller: &Env<'a>,
    ) -> R<Env<'a>> {
        if params.len() != args.len() {
            return Err(format!(
                "{} arguments for {} parameters",
                args.len(),
                params.len()
            ));
        }
        let mut env = callee.clone();
        for (i, (p, a)) in params.iter().zip(args).enumerate() {
            let b = if arity.map(|ar| ar[i] > 0).unwrap_or(false) {
                self.op_arg(caller, a)?
            } else {
                Bind::Lazy(a, caller.clone())
            };
            env = bind(&env, p, b);
        }
        Ok(env)
    }

    /// Whether `e` reads no primed variable and has no UNCHANGED, so every branch TLC
    /// forks it into yields the same successor; unknown names count as primeless
    pub fn is_primeless(&self, e: &'a Ast, env: &Env<'a>) -> bool {
        !self.reaches(e, env, &|a| {
            matches!(
                a,
                Ast::Prime(_) | Ast::Unchanged(_) | Ast::BoxAction(..) | Ast::Temporal("<<>>_", _)
            )
        })
    }

    /// Whether `e` has no `\/`, quantifier or `=>`, so TLC's successor walk evaluates it as
    /// it evaluates a Boolean, walking no branch evaluation would skip; unknown names count
    /// as forkless
    pub fn is_forkless(&self, e: &'a Ast, env: &Env<'a>) -> bool {
        !self.reaches(e, env, &|a| {
            matches!(a, Ast::Or(_) | Ast::Quant(..) | Ast::Bin("=>", ..))
        })
    }

    /// Whether `e`, or a definition it names, has a subterm that `bad` holds of
    fn reaches(&self, e: &'a Ast, env: &Env<'a>, bad: &dyn Fn(&Ast) -> bool) -> bool {
        fn walk<'a>(
            g: &Gen<'a>,
            a: &'a Ast,
            env: &Env<'a>,
            bad: &dyn Fn(&Ast) -> bool,
            seen: &mut Vec<usize>,
        ) -> bool {
            if bad(a) {
                return true;
            }
            if let Ast::Ident(n) | Ast::Apply(n, _) = a {
                let body: Option<&'a Ast> = match lookup(env, n) {
                    Some(Bind::Lazy(b, _)) | Some(Bind::Op(_, _, b, _)) => Some(*b),
                    Some(Bind::Val(_)) => None,
                    None => g
                        .defs
                        .get(g.subst.get(n.as_str()).map(|s| s.as_str()).unwrap_or(n))
                        .map(|d| &d.body),
                };
                if let Some(b) = body {
                    let k = b as *const Ast as usize;
                    if !seen.contains(&k) {
                        seen.push(k);
                        if walk(g, b, env, bad, seen) {
                            return true;
                        }
                    }
                }
            }
            warpspec_syntax::lower::children(a)
                .into_iter()
                .any(|c| walk(g, c, env, bad, seen))
        }
        walk(self, e, env, bad, &mut Vec::new())
    }

    /// `a * b` (`mul`) or `a + b` of two branch counts, which TLC never bounds as it bounds
    /// integers: past `MULT_CAP` a count saturates there, rather than raising TLC's integer
    /// overflow, and `build` packs it as one past `MULT_MAX`
    fn mult_combine(&self, cx: &mut Cx, mul: bool, a: V, b: V) -> R<V> {
        use V::C;
        let op = |x: i64, y: i64| {
            if mul {
                x.saturating_mul(y)
            } else {
                x.saturating_add(y)
            }
        };
        match (&a, &b) {
            (C(CV::Int(x)), C(CV::Int(y))) => return Ok(C(CV::Int(op(*x, *y).min(MULT_CAP)))),
            (C(CV::Int(0)), _) | (_, C(CV::Int(0))) if mul => return Ok(C(CV::Int(0))),
            (C(CV::Int(1)), _) if mul => return Ok(b),
            (_, C(CV::Int(1))) if mul => return Ok(a),
            (C(CV::Int(0)), _) => return Ok(b),
            (_, C(CV::Int(0))) => return Ok(a),
            _ => {}
        }
        // each operand within 0..=MULT_CAP, so neither the sum nor the product leaves an i64
        let capped = |v: &V| -> R<(String, (i64, i64))> {
            let x = iv(v)?;
            Ok(match self.irange(v) {
                Some((lo, hi)) if hi <= MULT_CAP => (x, (lo.max(0), hi)),
                Some((lo, _)) => (
                    format!("{x}.min({MULT_CAP}i64)"),
                    (lo.clamp(0, MULT_CAP), MULT_CAP),
                ),
                None => (format!("{x}.min({MULT_CAP}i64)"), (0, MULT_CAP)),
            })
        };
        let (x, (alo, ahi)) = capped(&a)?;
        let (y, (blo, bhi)) = capped(&b)?;
        let sym = if mul { "*" } else { "+" };
        let hi = op(ahi, bhi);
        let e = if hi > MULT_CAP {
            format!("({x} {sym} {y}).min({MULT_CAP}i64)")
        } else {
            format!("{x} {sym} {y}")
        };
        Ok(self.ti(cx, e, Some((op(alo, blo).min(MULT_CAP), hi.min(MULT_CAP)))))
    }

    /// The number of branches TLC's successor walk forks a primeless `e` into: `\/`
    /// adds, `/\` and `\A` multiply, `\E` sums over its witnesses, IF and CASE take
    /// their arm (Tool.java getNextStates); any other formula is 1 if true, else 0
    pub fn mult(&self, cx: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<V> {
        use V::C;
        let one = || C(CV::Int(1));
        let zero = || C(CV::Int(0));
        Ok(match e {
            Ast::And(xs) => {
                let mut acc = one();
                for x in xs {
                    // TLC walks the conjuncts in order and stops once one yields nothing, so a
                    // later one's checks need the earlier ones to yield
                    let go = self.positive(cx, acc.clone())?;
                    let m = self.mult_after(cx, env, &go, true, x)?;
                    acc = self.mult_combine(cx, true, acc, m)?;
                    if matches!(acc, C(CV::Int(0))) {
                        break;
                    }
                }
                acc
            }
            Ast::Or(xs) => {
                let mut acc = zero();
                for x in xs {
                    let m = self.mult(cx, env, x)?;
                    acc = self.mult_combine(cx, false, acc, m)?;
                }
                acc
            }
            Ast::Quant(all, bounds, body)
                if self.interned()
                    && let Some(n) = self.h_mult(cx, env, *all, bounds, body)? =>
            {
                n
            }
            Ast::Quant(all, bounds, body) => {
                let mut acc = if *all { one() } else { zero() };
                // \E witnesses that fork once each, counted a bitset word at a time
                let mut ones = Vec::new();
                for (e2, g, _) in self.bindings(cx, env, bounds)? {
                    if matches!(g, C(CV::Bool(false))) {
                        continue;
                    }
                    // only a member's instance is walked
                    let m = self.mult_after(cx, &e2, &g, true, body)?;
                    if !*all && matches!(m, C(CV::Int(1))) {
                        ones.push(g);
                        continue;
                    }
                    let m = self.select(cx, &g, m, if *all { one() } else { zero() })?;
                    acc = self.mult_combine(cx, *all, acc, m)?;
                }
                if !ones.is_empty() {
                    let n = self.count(cx, ones)?;
                    acc = self.mult_combine(cx, false, acc, n)?;
                }
                acc
            }
            Ast::If(c, a, b) => {
                let cv = self.ev(cx, env, c)?;
                match cv {
                    C(CV::Bool(true)) => self.mult(cx, env, a)?,
                    C(CV::Bool(false)) => self.mult(cx, env, b)?,
                    _ => {
                        let x = self.mult_after(cx, env, &cv, true, a)?;
                        let y = self.mult_after(cx, env, &cv, false, b)?;
                        self.select(cx, &cv, x, y)?
                    }
                }
            }
            // TLC walks the first arm whose condition holds, and with none and no OTHER
            // stops with an error (Tool.java getNextStates, OPCODE_case)
            Ast::Case(arms, other) => {
                let mut none_before = C(CV::Bool(true));
                let mut taken = Vec::new();
                for (c, _) in arms {
                    let cv = self.ev_after(cx, env, &none_before, true, c)?;
                    let here = self.and(cx, none_before.clone(), cv.clone())?;
                    taken.push((cv.clone(), here));
                    let ncv = self.not(cx, cv)?;
                    none_before = self.and(cx, none_before, ncv)?;
                }
                let mut acc = match other {
                    Some(o) => self.mult_after(cx, env, &none_before, true, o)?,
                    None => {
                        let ok = self.not(cx, none_before.clone())?;
                        self.check(cx, bv(&ok)?, Kind::Error);
                        zero()
                    }
                };
                for ((_, x), (c, here)) in arms.iter().zip(taken).rev() {
                    if matches!(here, C(CV::Bool(false))) {
                        continue;
                    }
                    let m = self.mult_after(cx, env, &here, true, x)?;
                    acc = self.select(cx, &c, m, acc)?;
                }
                acc
            }
            Ast::Let(defs, body) => {
                let env2 = self.bind_let(env, defs);
                self.mult(cx, &env2, body)?
            }
            // TLC walks Q as an action when P holds (Tool.java getNextStates, OPCODE_implies)
            Ast::Bin("=>", p, q) => {
                let pv = self.ev(cx, env, p)?;
                match pv {
                    C(CV::Bool(false)) => one(),
                    C(CV::Bool(true)) => self.mult(cx, env, q)?,
                    _ => {
                        let m = self.mult_after(cx, env, &pv, true, q)?;
                        self.select(cx, &pv, m, one())?
                    }
                }
            }
            Ast::Apply(n, args)
                if self.op_named(env, n).is_some() && !self.is_recursive_name(env, n) =>
            {
                match self.user_call(env, n, args)? {
                    Some((body, e2)) => self.mult(cx, &e2, body)?,
                    None => self.mult_leaf(cx, env, e)?,
                }
            }
            // TLC walks a recursive operator's body as an action too; with constant
            // arguments each level unrolls here, and the depth cap stops a runaway
            Ast::Apply(n, args) if cx.fn_depth < 64 && self.op_named(env, n).is_some() => {
                let Some(op) = self.op_named(env, n) else {
                    unreachable!()
                };
                let Bind::Op(ps, _, body, e2) = op.clone() else {
                    unreachable!()
                };
                let mut ks = Vec::new();
                for a in args {
                    let mut probe = cx.clone();
                    match self.ev(&mut probe, env, a) {
                        Ok(k @ C(_)) => ks.push(k),
                        _ => break,
                    }
                }
                if ks.len() != ps.len() || ps.len() != args.len() {
                    self.mark_collapse(cx, env, args)?;
                    self.mult_leaf(cx, env, e)?
                } else {
                    let mut e3 = bind(&e2, n, op.clone());
                    for (p, k) in ps.iter().zip(ks) {
                        e3 = bind(&e3, p, Bind::Val(k));
                    }
                    cx.fn_depth += 1;
                    let m = self.mult(cx, &e3, body);
                    cx.fn_depth -= 1;
                    m?
                }
            }
            // TLC enters the body of a function not yet built as a record, as LET makes
            // one, when it is applied in an action, so a \/ or \E there forks
            // (Tool.java getNextStates, case OPCODE_fa); a top-level constant function is
            // left to evaluate, as TLC may have built it already
            Ast::App(f, args) if args.len() == 1 && matches!(&**f, Ast::Ident(_)) => {
                let Ast::Ident(fname) = &**f else {
                    unreachable!()
                };
                let app = format!("{fname}!app");
                let lazy = self.let_fn(env, fname);
                let mut probe = cx.clone();
                match (lazy, self.ev(&mut probe, env, &args[0])) {
                    (Some((x, body, e2, op)), Ok(k @ C(_))) if cx.fn_depth < 64 => {
                        // a recursive function sees itself in its body
                        let e3 = match op {
                            Some(op) => bind(&e2, &app, op),
                            None => e2,
                        };
                        let e3 = bind(&e3, x, Bind::Val(k));
                        cx.fn_depth += 1;
                        let m = self.mult(cx, &e3, body);
                        cx.fn_depth -= 1;
                        m?
                    }
                    (Some(_), _) => {
                        self.mark_collapse(cx, env, args)?;
                        self.mult_leaf(cx, env, e)?
                    }
                    _ => self.mult_leaf(cx, env, e)?,
                }
            }
            Ast::Ident(n) => match lookup(env, n) {
                Some(Bind::Lazy(a, e2)) => {
                    let e2 = e2.clone();
                    self.mult(cx, &e2, a)?
                }
                None if !self.vars.contains(n) && !self.consts.contains_key(n) => match self
                    .defs
                    .get(self.subst.get(n.as_str()).map(|s| s.as_str()).unwrap_or(n))
                {
                    Some(d) if d.params.is_empty() => self.mult(cx, &None, &d.body)?,
                    _ => self.mult_leaf(cx, env, e)?,
                },
                _ => self.mult_leaf(cx, env, e)?,
            },
            _ => self.mult_leaf(cx, env, e)?,
        })
    }

    /// Whether TLC holds the value of `e` as a function (`FcnRcdValue`) rather than as the
    /// tuple or record it may equal: a function constructor, `:>` or `@@`, or an EXCEPT of
    /// one, also through operators of no arguments. Any other form answers false
    fn built_as_function(&self, env: &Env<'a>, e: &'a Ast, depth: usize) -> bool {
        // a definition that names itself is not a constructor TLC evaluates
        if depth > 64 {
            return false;
        }
        match e {
            Ast::FuncCons(..) | Ast::Bin(":>" | "@@", ..) => true,
            Ast::Except(base, _) => self.built_as_function(env, base, depth + 1),
            Ast::Ident(n) => self
                .nullary_body(env, n)
                .is_some_and(|(body, scope)| self.built_as_function(&scope, body, depth + 1)),
            _ => false,
        }
    }

    /// The body and scope of the operator of no arguments `n` names, a LET definition, a
    /// module's or one a cfg substitution gives; None for any other name
    fn nullary_body(&self, env: &Env<'a>, n: &str) -> Option<(&'a Ast, Env<'a>)> {
        if let Some(f) = lookup_frame(env, n) {
            return match &f.b {
                Bind::Lazy(a, e) => Some((*a, e.clone())),
                Bind::Op([], _, body, e) => Some((*body, e.clone())),
                _ => None,
            };
        }
        if self.vars.iter().any(|v| v == n) || self.consts.contains_key(n) {
            return None;
        }
        if let Some(r) = self.subst.get(n)
            && r != n
        {
            return self.nullary_body(&None, r);
        }
        let d = self.defs.get(n).copied()?;
        d.params.is_empty().then_some((&d.body, None))
    }

    /// For a function LET defines, recursive or not: its bound variable, body, scope, and
    /// for a recursive one the `f!app` operator its body calls
    #[allow(clippy::type_complexity)]
    fn let_fn(
        &self,
        env: &Env<'a>,
        fname: &str,
    ) -> Option<(&'a str, &'a Ast, Env<'a>, Option<Bind<'a>>)> {
        match lookup(env, fname) {
            Some(Bind::Lazy(Ast::FuncCons(bs, body), e2))
                if bs.len() == 1 && bs[0].names.len() == 1 && !bs[0].tuple =>
            {
                Some((bs[0].names[0].as_str(), &**body, e2.clone(), None))
            }
            _ => match lookup(env, &format!("{fname}!app")) {
                Some(op @ Bind::Op(ps, _, body, e2)) if ps.len() == 1 => {
                    Some((ps[0].as_str(), *body, e2.clone(), Some(op.clone())))
                }
                _ => None,
            },
        }
    }

    /// Whether `e` applies a LET-defined function, whose body TLC walks as an action
    pub fn is_let_fn_app(&self, env: &Env<'a>, e: &Ast) -> bool {
        matches!(e, Ast::App(f, args) if args.len() == 1 && matches!(&**f, Ast::Ident(n) if self.let_fn(env, n).is_some()))
    }

    /// `mult` of `x` with the checks it records guarded by `c` being `want`, as `ev_after`
    fn mult_after(&self, cx: &mut Cx, env: &Env<'a>, c: &V, want: bool, x: &'a Ast) -> R<V> {
        let r = match c {
            V::B(cs) => Self::under(cx, cs, want, |cx| self.mult(cx, env, x)),
            V::C(CV::Bool(b)) if *b != want => {
                Self::under(cx, "false", true, |cx| self.mult(cx, env, x))
            }
            _ => self.mult(cx, env, x),
        };
        // as `ev_reached`: TLC raises an error in x only where c is `want`, so it is a check
        // there, and x is never reached where c is constantly the other value; either way the
        // count does not matter, as a run that reaches x stops
        match r {
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) && matches!(c, V::B(_)) => {
                let ok = if want {
                    self.not(cx, c.clone())?
                } else {
                    c.clone()
                };
                self.check(cx, bv(&ok)?, Kind::Error);
                Ok(V::C(CV::Int(1)))
            }
            Err(m)
                if m.starts_with(crate::cv::EVAL_ERROR)
                    && matches!(c, V::C(CV::Bool(b)) if *b != want) =>
            {
                Ok(V::C(CV::Int(1)))
            }
            r => r,
        }
    }

    /// Sets `collapsed` when an argument whose value is not constant reads a loop level
    fn mark_collapse(&self, cx: &mut Cx, env: &Env<'a>, args: &'a [Ast]) -> R<()> {
        if cx.family.is_empty() || cx.collapsed {
            return Ok(());
        }
        for a in args {
            let mut probe = cx.clone();
            let code = match self.ev(&mut probe, env, a) {
                Ok(V::C(_)) => continue,
                Ok(v) => format!("{v:?}"),
                // an argument that cannot be staged may still read a level
                Err(_) => {
                    cx.collapsed = true;
                    return Ok(());
                }
            };
            if cx
                .family
                .iter()
                .any(|l| crate::emit::reads(&probe.stmts, &code, &l.cur))
            {
                cx.collapsed = true;
                return Ok(());
            }
        }
        Ok(())
    }
    fn mult_leaf(&self, cx: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<V> {
        let v = self.ev(cx, env, e)?;
        self.select(cx, &v, V::C(CV::Int(1)), V::C(CV::Int(0)))
    }

    pub(crate) fn is_recursive_name(&self, env: &Env<'a>, n: &str) -> bool {
        match self.op_named(env, n) {
            Some(Bind::Op(_, _, body, _)) => self.is_recursive(n, body),
            _ => false,
        }
    }

    /// `a > 0` for a branch count
    pub fn positive(&self, cx: &mut Cx, a: V) -> R<V> {
        self.arith(cx, ">", a, V::C(CV::Int(0)))
    }

    /// Whether the evaluator implements `n` itself rather than staging its definition
    fn builtin(&self, n: &str) -> bool {
        match n {
            _ if self.natives.contains(n) => true,
            _ => self.evaluated.contains(n),
        }
    }

    /// The operator `n` names in scope
    fn op_named(&self, env: &Env<'a>, n: &str) -> Option<Bind<'a>> {
        match lookup(env, n) {
            Some(b @ Bind::Op(..)) => return Some(b.clone()),
            Some(_) => return None,
            None => {}
        }
        let n = match self.subst.get(n) {
            Some(r) if r != n && self.defs.contains_key(r.as_str()) => r.as_str(),
            _ if self.builtin(n) => return None,
            _ => n,
        };
        self.defs
            .get(n)
            .filter(|d| !d.params.is_empty())
            .map(|d| Bind::Op(&d.params, Some(&d.op_arity), &d.body, None))
    }

    /// The number of arguments of `f`, when the `f` in scope is the function `f[x \in S, ..]
    /// == e` that defines operator `app` (`f!app`), and not a parameter, a cfg value, or
    /// another definition of `f` that a `LOCAL` one's `f!app` outlives
    fn function_arity(&self, env: &Env<'a>, f: &str, app: &str) -> Option<usize> {
        let body = match lookup(env, f) {
            // a LET's function definition binds f and f!app together
            Some(Bind::Lazy(body, _)) => body,
            Some(_) => return None,
            None if self.subst.contains_key(f) || self.consts.contains_key(f) => return None,
            None => &self.defs.get(f)?.body,
        };
        match body {
            Ast::FuncCons(bounds, body) if matches!(&**body, Ast::Apply(x, _) if x == app) => {
                Some(bounds.len())
            }
            _ => None,
        }
    }

    /// Whether the body of operator `n` calls `n`, itself or through other top-level
    /// definitions
    fn is_recursive(&self, n: &str, body: &Ast) -> bool {
        fn mentions(a: &Ast, n: &str) -> bool {
            match a {
                Ast::Ident(x) | Ast::Apply(x, _) if x == n => true,
                _ => warpspec_syntax::lower::children(a)
                    .into_iter()
                    .any(|c| mentions(c, n)),
            }
        }
        let key = (n.to_string(), body as *const Ast as usize);
        if let Some(&r) = self.rec_cache.borrow().get(&key) {
            return r;
        }
        let top = self
            .defs
            .get(n)
            .is_some_and(|d| std::ptr::eq(&d.body, body));
        let r = mentions(body, n) || top && self.rec.mutual(&self.defs, n);
        self.rec_cache.borrow_mut().insert(key, r);
        r
    }

    /// Every value a runtime argument can take, when there are few: a set's subsets
    /// of its maybe-present elements, a Boolean, an enum
    fn small_space(&self, v: &V) -> Option<Vec<CV>> {
        match v {
            V::Set(u, ws)
                if let Some(space) = self
                    .range_spaces
                    .borrow()
                    .get(&(u.list.clone(), ws.iter().map(|(c, _)| c.clone()).collect())) =>
            {
                Some(space.to_vec())
            }
            V::Set(u, ws) => {
                let may: Vec<usize> = ws
                    .iter()
                    .enumerate()
                    .flat_map(|(c, (_, m))| {
                        (0..64)
                            .filter(move |b| m >> b & 1 == 1)
                            .map(move |b| c * 64 + b)
                    })
                    .collect();
                // a run of consecutive integers is empty or one of the runs its universe holds
                // that starts where it may
                if let Some(&(lo, hi)) = self.intervals.borrow().get(&set_key(ws)) {
                    let ints: Vec<i64> = may
                        .iter()
                        .map(|&e| u.list[e].as_int().ok())
                        .collect::<Option<_>>()?;
                    let mut out = vec![CV::Set(vec![])];
                    for i in (0..ints.len()).filter(|&i| (lo..=hi).contains(&ints[i])) {
                        for j in i..ints.len() {
                            if ints[j] - ints[i] != (j - i) as i64 {
                                break;
                            }
                            out.push(CV::set(ints[i..=j].iter().map(|&x| CV::Int(x)).collect()));
                        }
                    }
                    return (out.len() <= MAX_SPLIT).then_some(out);
                }
                if may.len() > 8 {
                    return None;
                }
                Some(
                    (0..1u32 << may.len())
                        .map(|bits| {
                            CV::set(
                                may.iter()
                                    .enumerate()
                                    .filter(|(k, _)| bits >> k & 1 == 1)
                                    .map(|(_, &e)| u.list[e].clone())
                                    .collect(),
                            )
                        })
                        .collect(),
                )
            }
            V::B(_) => Some(vec![CV::Bool(false), CV::Bool(true)]),
            V::E(u, _) if u.len() <= 16 => Some(u.list.clone()),
            V::I(_) => {
                let (lo, hi) = self.irange(v)?;
                (hi - lo < MAX_SPLIT as i64).then(|| (lo..=hi).map(CV::Int).collect())
            }
            _ => None,
        }
    }

    /// Calls a recursive operator. Its recursion has to bottom out at generation time,
    /// so a small runtime argument is split into cases: the call is staged once per
    /// constant value the argument can take, and the results are selected between
    fn call_rec(&self, cx: &mut Cx, op: &Bind<'a>, n: &str, args: Vec<V>) -> R<V> {
        // a LET-bound operator's scope is the one before its own definition, so bind
        // it in for the calls its body makes to itself
        let op = match op {
            Bind::Op(ps, ar, body, e) if lookup(e, n).is_none() && !self.defs.contains_key(n) => {
                Bind::Op(ps, *ar, body, bind(e, n, op.clone()))
            }
            _ => op.clone(),
        };
        // the call is noted around `nested`, not in a closure of its own, so each level of
        // the recursion takes no more stack than `nested` does
        self.rt.enter(n);
        // recursion given interned values nests per call; over other runtime values a loop
        // computes it when one can, and a fold of a scalar over a runtime set, which no loop
        // takes, stages once per member
        let r = if args.iter().any(Self::holds_h) {
            self.call_rec_h(cx, &op, n, args)
        } else {
            let looped = if args.iter().any(|v| !is_const(v)) {
                match self.nested(n, || self.rec_loop(cx, &op, n, &args)) {
                    Ok(None) => self.fold_set(cx, &op, n, &args),
                    r => r,
                }
            } else {
                Ok(None)
            };
            match looped {
                Ok(Some(v)) => Ok(v),
                Ok(None) => self.nested(n, || self.call_region(cx, &op, args)),
                Err(e) => Err(e),
            }
        };
        self.rt.leave();
        r
    }

    /// `call_rec` given an interned value, refused past `MAX_H_RECURSION` such calls; apart
    /// so the plain call's frame stays small for deep recursion that folds
    fn call_rec_h(&self, cx: &mut Cx, op: &Bind<'a>, n: &str, args: Vec<V>) -> R<V> {
        let d = self.h_rec.get();
        if d >= MAX_H_RECURSION {
            return Err(format!(
                "{n}: RECURSIVE over a value read from the interned arena recurses as deep as the value at run time, which does not unroll at generation time"
            ));
        }
        self.h_rec.set(d + 1);
        let r = self.nested(n, || self.call_split(cx, op, args));
        self.h_rec.set(d);
        r
    }

    /// `f` one user operator call deeper, refused past `MAX_CALL_DEPTH` nested calls
    pub(crate) fn nested<T>(&self, n: &str, f: impl FnOnce() -> R<T>) -> R<T> {
        let d = self.depth.get();
        if d >= MAX_CALL_DEPTH {
            return Err(format!(
                "{n}: calls nest past {MAX_CALL_DEPTH}; {RUNTIME_RECURSION} that is not a tail call or an accumulation does not lower to a loop, and has too many cases to unroll at generation time (TLC checks it)"
            ));
        }
        self.depth.set(d + 1);
        let r = f();
        self.depth.set(d);
        r
    }

    fn call_split(&self, cx: &mut Cx, op: &Bind<'a>, args: Vec<V>) -> R<V> {
        let spaces: Vec<Option<Vec<CV>>> = args
            .iter()
            .map(|v| {
                if matches!(v, V::C(_)) {
                    None
                } else {
                    self.small_space(v)
                }
            })
            .collect();
        let total: usize = spaces.iter().flatten().map(Vec::len).product();
        if spaces.iter().all(Option::is_none) || total > MAX_SPLIT {
            return self.call_frame(cx, op, args);
        }
        let mut combos: Vec<Vec<(usize, CV)>> = vec![vec![]];
        for (i, sp) in spaces.iter().enumerate() {
            let Some(sp) = sp else { continue };
            combos = combos
                .into_iter()
                .flat_map(|c| {
                    sp.iter()
                        .map(move |x| [c.clone(), vec![(i, x.clone())]].concat())
                })
                .collect();
        }
        self.select_cases(
            cx,
            combos.into_iter().rev(),
            |cx, combo| {
                let mut cond = V::C(CV::Bool(true));
                let mut a2 = args.clone();
                for (i, x) in combo {
                    // which case the arguments are picks it, a comparison TLC never makes, so
                    // it raises none of TLC's errors on comparing them
                    let e = self.same(cx, &args[i], &V::C(x.clone()))?;
                    cond = self.and(cx, cond, e)?;
                    a2[i] = V::C(x);
                }
                Ok((cond, a2))
            },
            |cx, a2| self.call_frame(cx, op, a2),
        )
    }

    /// The value of the case whose condition holds, of `cases` whose conditions are
    /// exhaustive and exclusive: `cond` gives a case's condition and what `val` stages the
    /// case's value from, and the values are selected between, the first case's outermost
    fn select_cases<T, A>(
        &self,
        cx: &mut Cx,
        cases: impl Iterator<Item = T>,
        cond: impl Fn(&mut Cx, T) -> R<(V, A)>,
        mut val: impl FnMut(&mut Cx, A) -> R<V>,
    ) -> R<V> {
        let mut acc: Option<V> = None;
        let mut failed = None;
        for case in cases {
            let (cond, a) = cond(cx, case)?;
            // checks staged inside a case hold only on that case's path
            let pushed = if let V::B(c) = &cond {
                cx.conds.push(c.clone());
                true
            } else {
                false
            };
            let v = val(cx, a);
            if pushed {
                cx.conds.pop();
            }
            // a case that does not stage, such as a function applied outside its domain,
            // is an error if a state ever takes it; the cases that do stage give the value
            let v = match v {
                Ok(v) => v,
                Err(m) if !matches!(cond, V::C(_)) => {
                    failed.get_or_insert(m);
                    let ok = self.not(cx, cond)?;
                    self.check(cx, bv(&ok)?, Kind::Error);
                    continue;
                }
                Err(m) => return Err(m),
            };
            acc = Some(match acc {
                None => v,
                Some(rest) => self.select(cx, &cond, v, rest)?,
            });
        }
        acc.ok_or_else(|| failed.unwrap_or_else(|| "empty case split".into()))
    }

    /// The filter `e`, `{f \in [S -> T] : P}` where S names a runtime set of few values,
    /// split on S's value so that S is a constant in each case: a function of [S -> T] exists
    /// only where S is its domain, so P, which may range over S as `Automorphisms(S)` does,
    /// folds for each candidate there rather than testing the runtime S for every candidate
    /// over every domain S may be
    fn fn_filter_split(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        e: &'a Ast,
        b: &'a Bound,
    ) -> R<Option<V>> {
        let Ast::FuncSet(d, _) = &b.set else {
            return Ok(None);
        };
        let Ast::Ident(n) = &**d else {
            return Ok(None);
        };
        if !matches!(lookup(env, n), Some(Bind::Lazy(..) | Bind::Val(_))) {
            return Ok(None);
        }
        // each case binds the domain's name to its current value, which a primed read of the
        // name must not see: TLC evaluates `D'` from the definition in the next state
        if !self.is_primeless(e, env) {
            return Ok(None);
        }
        let dv = self.ev(cx, env, d)?;
        if matches!(dv, V::C(_)) {
            return Ok(None);
        }
        let Some(space) = self.small_space(&dv) else {
            return Ok(None);
        };
        self.select_cases(
            cx,
            space.into_iter().rev(),
            // a split TLC never makes, so it raises none of TLC's errors on comparing sets
            |cx, dk| Ok((self.same(cx, &dv, &V::C(dk.clone()))?, dk)),
            |cx, dk| self.ev(cx, &bind(env, n, Bind::Val(V::C(dk))), e),
        )
        .map(Some)
    }

    /// Calls an operator with already-evaluated arguments
    fn call_vals(&self, cx: &mut Cx, op: &Bind<'a>, args: Vec<V>) -> R<V> {
        let Bind::Op(_, _, body, e) = op else {
            return Err("not an operator".into());
        };
        match args.iter().all(is_const) {
            true => {
                let k = format!(
                    "C{:x}.{}.{args:?}",
                    *body as *const Ast as usize,
                    op_scope_id(body, e)
                );
                self.memo_ev(cx, k, |cx| self.call_body(cx, op, args))
            }
            false => self.call_body(cx, op, args),
        }
    }

    /// Stages an operator's body on already-evaluated arguments
    fn call_body(&self, cx: &mut Cx, op: &Bind<'a>, args: Vec<V>) -> R<V> {
        let Bind::Op(ps, _, body, e) = op else {
            return Err("not an operator".into());
        };
        let mut env = e.clone();
        for (p, v) in ps.iter().zip(args) {
            env = bind(&env, p, Bind::Val(v));
        }
        self.ev(cx, &env, body)
    }

    /// The body and scope of a user operator call, if `n` names one
    pub fn user_call(
        &self,
        env: &Env<'a>,
        n: &str,
        args: &'a [Ast],
    ) -> R<Option<(&'a Ast, Env<'a>)>> {
        if let Some(Bind::Op(ps, ar, body, e)) = lookup(env, n).cloned() {
            return Ok(Some((body, self.bind_call(&e, ps, ar, args, env)?)));
        }
        if lookup(env, n).is_some() {
            return Ok(None);
        }
        // a cfg substitution such as `Seq <- LimitedSeq` replaces a built-in operator too
        let n = match self.subst.get(n) {
            Some(r) if r != n && self.defs.contains_key(r.as_str()) => r.as_str(),
            _ if self.builtin(n) => return Ok(None),
            _ => n,
        };
        match self.defs.get(n) {
            Some(d) if !d.params.is_empty() => Ok(Some((
                &d.body,
                self.bind_call(&None, &d.params, Some(&d.op_arity), args, env)?,
            ))),
            _ => Ok(None),
        }
    }

    fn apply_op(&self, cx: &mut Cx, env: &Env<'a>, n: &str, args: &'a [Ast]) -> R<V> {
        if let Some(n) = n.strip_prefix(STANDARD) {
            return self.apply_standard(cx, env, n, args);
        }
        // TLC primes a substituted variable under an instance's ENABLED as a variable of its
        // own, which for a parameterized instance's `P!__sub_v(k)` is not modeled
        if cx.primed && is_fresh(&cx.fresh, n) && lookup(env, n).is_none() {
            return Err(format!(
                "{n}' under ENABLED of a parameterized instance is not supported"
            ));
        }
        if let Some(op) = self.op_named(env, n)
            && let Bind::Op(ps, ar, body, _) = &op
        {
            let ops = ar.map(|ar| ar.iter().any(|&k| k > 0)).unwrap_or(false);
            if !ops && ps.len() == args.len() && self.is_recursive(n, body) {
                // a recursive call takes its arguments as values: left lazy, each level
                // would re-stage the whole chain of arguments above it
                let mut vs = Vec::new();
                for a in args {
                    vs.push(self.ev(cx, env, a)?);
                }
                return self.call_rec(cx, &op, n, vs);
            }
        }
        if let Some((body, e)) = self.user_call(env, n, args)? {
            let d = self.depth.get();
            if d >= MAX_CALL_DEPTH {
                return Err(format!("{n}: calls nest past {MAX_CALL_DEPTH}"));
            }
            self.depth.set(d + 1);
            // noted around the call, not in a closure, so each nested call takes no more stack
            self.rt.enter(n);
            let r = passing(|| self.scoped(cx, body, |cx| self.ev(cx, &e, body)));
            self.rt.leave();
            self.depth.set(d);
            return r;
        }
        self.apply_standard(cx, env, n, args)
    }

    /// `n` applied to `args` as the evaluator computes it itself: TLC's operators, the
    /// standard modules' and the natively computed ones of the bundled modules
    fn apply_standard(&self, cx: &mut Cx, env: &Env<'a>, n: &str, args: &'a [Ast]) -> R<V> {
        // a bundled module's infix operator the evaluator computes natively, Bitwise's `|`
        if let [x, y] = args
            && matches!(n, "^^" | "&" | "|")
            && self.natives.contains(n)
        {
            return self.bin(cx, env, n, x, y);
        }
        let mut a = Vec::new();
        let ev_args = |cx: &mut Cx, a: &mut Vec<V>| -> R<()> {
            let trim = matches!(n, "Tail" | "SubSeq" | "Head");
            if trim {
                TRIM.with(|t| t.set(t.get() + 1));
            }
            let r = args.iter().try_for_each(|x| {
                a.push(self.ev(cx, env, x)?);
                Ok(())
            });
            if trim {
                TRIM.with(|t| t.set(t.get() - 1));
            }
            r
        };
        // TLC's operators that read or change the checker's state as it explores
        if let Some(r) = self.runtime_op(cx, env, n, args) {
            return r;
        }
        match n {
            crate::bundled::JAVA_OVERRIDE => {
                let (op, params) = match args {
                    [Ast::Str(op), params @ ..] => (op.as_str(), params),
                    _ => ("an operator", &[][..]),
                };
                // a file TLC writes for each state stops the run where it is reached, so a
                // model that never reaches it, such as an export in the disjunct after an
                // invariant that holds, still checks
                if crate::const_eval::Builtins::is_effect(op) && !self.builtins.performs_effects() {
                    self.builtins.trap(op);
                    self.check(cx, "false".into(), Kind::Error);
                    return Ok(V::C(CV::Bool(true)));
                }
                let mut args = Vec::new();
                for p in params {
                    args.push(self.ev(cx, env, p)?);
                }
                // which arguments TLC holds as functions, which some Java takes only as a
                // tuple or record, though they are equal values
                let fcns: Vec<bool> = params
                    .iter()
                    .map(|p| self.built_as_function(env, p, 0))
                    .collect();
                // SetToSeq of a set known only at run time: its members in TLC's order, which
                // the Java sorts the set into
                if let ("SequencesExt!SetToSeq", [s]) = (op, args.as_slice())
                    && !matches!(s, V::C(_))
                {
                    return self.set_to_seq(cx, s);
                }
                // the Java's result on constant arguments, where the generator computes it
                let mut vals = Vec::new();
                for a in args {
                    match a {
                        V::C(c) => vals.push(c),
                        _ => return Err(crate::bundled::override_error(op)),
                    }
                }
                return match self.builtins.java(op, &vals, &fcns) {
                    Some(r) => r.map(V::C),
                    None => Err(crate::bundled::override_error(op)),
                };
            }
            crate::bundled::QUALIFIED_NATIVE => {
                let op = match args {
                    [Ast::Str(op)] => op.as_str(),
                    _ => "an operator",
                };
                return Err(crate::bundled::qualified_native_error(op));
            }
            // TLC's output and assertion operators: values only, checks for Assert. A print
            // TLC makes once, in an ASSUME or a constant definition, is printed when the model
            // is generated; one it makes for each state is not, and is noted
            // the argument is evaluated even where nothing is printed, as TLC evaluates it, so
            // a write or a refusal inside it still acts
            "PrintT" if args.len() == 1 => {
                let v = self.ev(cx, env, &args[0])?;
                if !self.builtins.prints_here() {
                    self.builtins.print_skipped("PrintT");
                    return Ok(V::C(CV::Bool(true)));
                }
                return match v {
                    V::C(v) => Ok(V::C(self.builtins.print_t(&v))),
                    _ => {
                        self.builtins.print_skipped("PrintT");
                        Ok(V::C(CV::Bool(true)))
                    }
                };
            }
            "Print" if args.len() == 2 => {
                let out = self.ev(cx, env, &args[0])?;
                let v = self.ev(cx, env, &args[1])?;
                if !self.builtins.prints_here() {
                    self.builtins.print_skipped("Print");
                    return Ok(v);
                }
                return match (out, v) {
                    (V::C(out), V::C(v)) => Ok(V::C(self.builtins.print2(&out, &v))),
                    (_, v) => {
                        self.builtins.print_skipped("Print");
                        Ok(v)
                    }
                };
            }
            // TLC's Java sorts a constant sequence by insertion, calling Op on two elements
            "SortSeq" if args.len() == 2 => {
                let s = self.ev(cx, env, &args[0])?;
                let op = self.op_arg(env, &args[1])?;
                let V::C(c) = s else {
                    return self.sort_seq(cx, &s, &op);
                };
                // TLC's Java takes a tuple, which a record or any other function is not
                let xs: Vec<CV> = match &c {
                    CV::Tup(xs) => xs.clone(),
                    CV::Fun(kv) if kv.is_empty() => Vec::new(),
                    _ => {
                        return Err(self.builtins.fail(eval_error(format!(
                            "SortSeq of {c}, which is not a sequence"
                        ))));
                    }
                };
                let sorted = crate::const_eval::sort_seq(xs, |a, b| {
                    match self.call_vals(cx, &op, vec![V::C(a.clone()), V::C(b.clone())])? {
                        V::C(CV::Bool(r)) => Ok(r),
                        // TLC's Java fails on a value it cannot compare by
                        V::C(v) => Err(self.builtins.fail(eval_error(format!(
                            "SortSeq's operator gave {v}, which is not a Boolean"
                        )))),
                        v => Err(format!(
                            "SortSeq's operator gave {v:?}, not a constant Boolean"
                        )),
                    }
                })?;
                return Ok(V::C(sorted));
            }
            "Assert" if args.len() == 2 => {
                let c = self.ev(cx, env, &args[0])?;
                match c {
                    V::C(CV::Bool(true)) => {}
                    V::C(CV::Bool(false)) => self.check(cx, "false".into(), Kind::Assert),
                    _ => {
                        let c = bv(&c)?;
                        self.check(cx, c, Kind::Assert);
                    }
                }
                return Ok(V::C(CV::Bool(true)));
            }
            "SelectSeq" if args.len() == 2 => {
                let s = self.ev(cx, env, &args[0])?;
                let op = self.op_arg(env, &args[1])?;
                return self.select_seq(cx, &s, &op);
            }
            "FoldFunctionOnSet" | "FoldSet" => {
                let op = self.op_arg(env, &args[0])?;
                let mut acc = self.ev(cx, env, &args[1])?;
                let (f, set) = if n == "FoldSet" {
                    (None, &args[2])
                } else {
                    (Some(self.ev(cx, env, &args[2])?), &args[3])
                };
                let dom = self.domain(cx, env, set)?;
                for (x, g) in dom {
                    let step = |cx: &mut Cx| -> R<V> {
                        let item = match &f {
                            Some(f) => self.apply(cx, f, &V::C(x))?,
                            None => V::C(x),
                        };
                        // the fold's order doesn't matter for the commutative ops TLC requires here
                        self.call_vals(cx, &op, vec![item, acc.clone()])
                    };
                    // an element outside a runtime domain, such as a sequence's slot past its
                    // length, is never folded, so the checks its step raises must not fail
                    let next = match &g {
                        V::C(CV::Bool(false)) => continue,
                        V::B(cs) => Self::under(cx, cs, true, step)?,
                        _ => step(cx)?,
                    };
                    acc = self.select(cx, &g, next, acc)?;
                }
                return Ok(acc);
            }
            _ => {}
        }
        ev_args(cx, &mut a)?;
        // a sequence held as one of a set of constant tuples, such as a variable typed by
        // {<<>>, <<1>>, <<1, 2>>}: the result for each, chosen by the value's index
        if let ("Len" | "Head" | "Tail", [V::E(u, c)]) = (n, a.as_slice())
            && u.list.iter().all(|x| matches!(x, CV::Tup(_)))
        {
            let (u, c) = (u.clone(), c.clone());
            let mut outs = Vec::new();
            for (i, x) in u.list.iter().enumerate() {
                let CV::Tup(xs) = x else { unreachable!() };
                let r = match n {
                    "Len" => Some(CV::Int(xs.len() as i64)),
                    "Head" => xs.first().cloned(),
                    _ => (!xs.is_empty()).then(|| CV::Tup(xs[1..].to_vec())),
                };
                match r {
                    Some(r) => outs.push((i, r)),
                    // Head or Tail of <<>> is TLC's error
                    None => self.check(cx, format!("{c} != {i}"), Kind::Error),
                }
            }
            if n == "Len" {
                let lens: Vec<i64> = outs.iter().map(|(_, r)| r.as_int()).collect::<R<_>>()?;
                let (lo, hi) = (
                    lens.iter().copied().min().unwrap_or(0),
                    lens.iter().copied().max().unwrap_or(0),
                );
                let mut code = "0i64".to_string();
                for ((i, _), l) in outs.iter().zip(&lens).rev() {
                    code = format!("if {c} == {i} {{ {l}i64 }} else {{ {code} }}");
                }
                return Ok(self.ti(cx, code, Some((lo, hi))));
            }
            let CV::Set(list) = CV::set(outs.iter().map(|(_, r)| r.clone()).collect()) else {
                unreachable!()
            };
            let w = Rc::new(Univ::new(list));
            let mut code = "0u64".to_string();
            for (i, r) in outs.iter().rev() {
                code = format!("if {c} == {i} {{ {}u64 }} else {{ {code} }}", w.idx[r]);
            }
            return Ok(V::E(w.clone(), self.t(cx, "u64", code)));
        }
        // SubSeq of such a sequence between bounds of known range: the result for each tuple
        // and pair of bounds, chosen by the three
        if let ("SubSeq", [V::E(u, c), m, k]) = (n, a.as_slice())
            && u.list.iter().all(|x| matches!(x, CV::Tup(_)))
            && let (Some((mlo, mhi)), Some((klo, khi))) = (self.irange(m), self.irange(k))
            && (mhi - mlo + 1)
                .saturating_mul(khi - klo + 1)
                .saturating_mul(u.len() as i64)
                <= MAX_POSSIBLE as i64
        {
            let (u, c) = (u.clone(), c.clone());
            let (mc, kc) = (iv(m)?, iv(k)?);
            let mut outs = Vec::new();
            for (i, x) in u.list.iter().enumerate() {
                let CV::Tup(xs) = x else { unreachable!() };
                let len = xs.len() as i64;
                for lo in mlo..=mhi {
                    for hi in klo..=khi {
                        let at = format!("{c} == {i} && {mc} == {lo}i64 && {kc} == {hi}i64");
                        // TLC's SubSeq is <<>> whenever m > k, and otherwise needs 1 <= m and
                        // k <= Len(s), an error where it is reached
                        if lo > hi {
                            outs.push((at, CV::Tup(Vec::new())));
                        } else if lo < 1 || hi > len {
                            self.check(cx, format!("!({at})"), Kind::Error);
                        } else {
                            outs.push((at, CV::Tup(xs[(lo - 1) as usize..hi as usize].to_vec())));
                        }
                    }
                }
            }
            let CV::Set(list) = CV::set(outs.iter().map(|(_, r)| r.clone()).collect()) else {
                unreachable!()
            };
            let w = Rc::new(Univ::new(list));
            let mut code = "0u64".to_string();
            for (at, r) in outs.iter().rev() {
                code = format!("if {at} {{ {}u64 }} else {{ {code} }}", w.idx[r]);
            }
            return Ok(V::E(w.clone(), self.t(cx, "u64", code)));
        }
        // Append to such a sequence of an element with a listing: the result for each tuple
        // and value, chosen by the two
        if let ("Append", [V::E(u, c), x]) = (n, a.as_slice())
            && u.list.iter().all(|t| matches!(t, CV::Tup(_)))
            && let Some(ps) = possible(self, x)
            && ps.len().saturating_mul(u.len()) <= MAX_POSSIBLE
        {
            let (u, c) = (u.clone(), c.clone());
            let mut outs = Vec::new();
            for p in &ps {
                let hit = self.eq(cx, x, &V::C(p.clone()))?;
                let hit = match hit {
                    V::C(CV::Bool(false)) => continue,
                    V::C(CV::Bool(true)) => "true".to_string(),
                    _ => bv(&hit)?,
                };
                for (i, t) in u.list.iter().enumerate() {
                    let CV::Tup(xs) = t else { unreachable!() };
                    let mut ys = xs.clone();
                    ys.push(p.clone());
                    outs.push((format!("{c} == {i} && {hit}"), CV::Tup(ys)));
                }
            }
            let CV::Set(list) = CV::set(outs.iter().map(|(_, r)| r.clone()).collect()) else {
                unreachable!()
            };
            let w = Rc::new(Univ::new(list));
            let mut code = "0u64".to_string();
            for (at, r) in outs.iter().rev() {
                code = format!("if {at} {{ {}u64 }} else {{ {code} }}", w.idx[r]);
            }
            return Ok(V::E(w.clone(), self.t(cx, "u64", code)));
        }
        if a.iter().any(Self::holds_h)
            && let Some(v) = self.h_seq_op(cx, n, &a)?
        {
            return Ok(v);
        }
        match (n, a.as_slice()) {
            ("Len", [s]) => match s {
                V::Seq(t, c) => Ok(self.seq_len(cx, t, c)),
                // TLC's Len counts a string's UTF-16 units, as Java's length does
                V::C(CV::Str(st)) => Ok(V::C(CV::Int(st.encode_utf16().count() as i64))),
                V::E(u, _) if u.list.iter().all(|x| matches!(x, CV::Str(_))) => {
                    let table = CV::fun(
                        u.list
                            .iter()
                            .map(|x| match x {
                                CV::Str(st) => {
                                    (x.clone(), CV::Int(st.encode_utf16().count() as i64))
                                }
                                _ => unreachable!(),
                            })
                            .collect(),
                    );
                    self.apply(cx, &V::C(table), s)
                }
                _ => {
                    let g = graph(s).ok_or("Len of a non-sequence")?;
                    // Len of a function whose domain is not 1..n, such as a record, is TLC's
                    // error where it is reached, as Tail's is
                    if seq_graph(s).is_none() {
                        self.check(cx, "false".into(), Kind::Error);
                    }
                    Ok(V::C(CV::Int(g.len() as i64)))
                }
            },
            ("Head", [s]) => match s {
                V::Seq(t, c) => self.seq_get(cx, t, c, &V::C(CV::Int(1))),
                _ => {
                    let g = graph(s).ok_or("Head of a non-sequence")?;
                    if seq_graph(s).is_none() {
                        self.check(cx, "false".into(), Kind::Error);
                    }
                    // Head(<<>>) has no value to go on with, so it is an evaluation error,
                    // which stops the run only where it is reached
                    g.into_iter().next().map(|(_, v)| v).ok_or_else(|| {
                        eval_error("Attempted to apply Head to the empty sequence".into())
                    })
                }
            },
            ("Tail", [s]) => match s {
                V::Seq(t, c) => {
                    // Tail(<<>>) is TLC's error
                    let len = self.seq_len(cx, t, c);
                    let ok = self.arith(cx, ">=", len, V::C(CV::Int(1)))?;
                    self.check(cx, bv(&ok)?, Kind::Error);
                    Ok(self.seq_tail(cx, t, c))
                }
                _ => {
                    let g = graph(s).ok_or("Tail of a non-sequence")?;
                    // Tail(<<>>), or Tail of a function whose domain is not 1..n, is TLC's
                    // error where it is reached, so an unreached branch holding one still checks
                    if g.is_empty() || seq_graph(s).is_none() {
                        self.check(cx, "false".into(), Kind::Error);
                    }
                    Ok(norm(V::Tup(
                        g.into_iter().skip(1).map(|(_, v)| v).collect(),
                    )))
                }
            },
            ("Append", [s, x]) => match s {
                V::Seq(t, c) => self.seq_append(cx, t, c, x),
                _ => {
                    let g = graph(s).ok_or("Append to a non-sequence")?;
                    if seq_graph(s).is_none() {
                        self.check(cx, "false".into(), Kind::Error);
                    }
                    let mut xs: Vec<V> = g.into_iter().map(|(_, v)| v).collect();
                    xs.push(x.clone());
                    Ok(norm(V::Tup(xs)))
                }
            },
            ("Seq", [V::C(s)]) => Ok(V::C(CV::Sym(Box::new(Sym::Seq(s.clone()))))),
            ("SubSeq", [V::Seq(t, c), m, k]) => self.seq_subseq(cx, t, c, m, k),
            ("SubSeq", [V::C(s), V::C(CV::Int(m)), V::C(CV::Int(k))]) => {
                let g = s.graph().ok_or("SubSeq of a non-sequence")?;
                let is_seq = g
                    .iter()
                    .enumerate()
                    .all(|(i, (d, _))| *d == CV::Int(i as i64 + 1));
                let xs: Vec<CV> = g.into_iter().map(|(_, v)| v).collect();
                let (m, k, len) = (*m, *k, xs.len() as i64);
                // TLC's SubSeq needs a sequence, is <<>> whenever m > k, and otherwise needs
                // 1 <= m and k <= Len(s), each an error where it is reached
                if !is_seq || (m <= k && (m < 1 || k > len)) {
                    self.check(cx, "false".into(), Kind::Error);
                }
                let (lo, hi) = (m.max(1), k.min(len));
                Ok(V::C(CV::Tup(if lo <= hi {
                    xs[(lo - 1) as usize..hi as usize].to_vec()
                } else {
                    Vec::new()
                })))
            }
            // a function on 1..n, such as `[1..2 -> S]`'s members or `[i \in 1..3 |-> i]`, is a
            // sequence; packed here when it or a bound is known only at run time
            ("SubSeq", [s, m, k]) if seq_graph(s).is_some() => {
                let g = seq_graph(s).unwrap_or_default();
                let mut elem: Option<Ty> = None;
                for (_, x) in &g {
                    let t = self.ty_of(x).ok_or_else(|| {
                        format!("SubSeq of a sequence whose element has no packed type: {x:?}")
                    })?;
                    elem = Some(match elem {
                        None => t,
                        Some(u) => Self::ty_join(&u, &t).ok_or_else(|| {
                            format!("SubSeq of a sequence whose elements have no common packed type: {u:?} and {t:?}")
                        })?,
                    });
                }
                let (t, c) = self.as_packed(cx, s, &elem.unwrap_or(Ty::Bool))?;
                self.seq_subseq(cx, &t, &c, m, k)
            }
            ("Cardinality", [s]) => self.card(cx, s),
            ("AreConnectedIn", [m, k, g]) => self.are_connected(cx, m, k, g),
            ("Reduce", [r]) => self.dyadic_reduce(cx, r),
            ("IsABag", [b]) if self.natives.contains("IsABag") => self.is_a_bag(cx, b),
            ("shiftR", [n, k]) if self.natives.contains("shiftR") => self.shift_r(cx, n, k),
            ("Not", [n]) if self.natives.contains("Not") => self.bit_not(cx, n),
            // an interned value is finite, and Cardinality raises TLC's error on a non-set
            ("IsFiniteSet", [V::H(h)]) => {
                self.h_call(cx, "i64", "card", h);
                Ok(V::C(CV::Bool(true)))
            }
            ("IsFiniteSet", [x]) => Ok(V::C(CV::Bool(self.is_finite_v(x)?))),
            // TLC's Permutations(S): every bijection on a constant set, as functions
            ("Permutations", [V::C(s)]) => crate::const_eval::permutations(s).map(V::C),
            ("Range", [V::Seq(t, c)]) => {
                // the elements present, over the universe of every value an element can take
                let Ty::Seq { cap, .. } = &**t else {
                    unreachable!()
                };
                let len = self.seq_len(cx, t, c);
                let mut els = Vec::new();
                for k in 1..=cap.unwrap() {
                    els.push(self.seq_at(cx, t, c, &V::C(CV::Int(k as i64)))?);
                }
                let Some(first) = els.first() else {
                    return Ok(V::C(CV::Set(vec![])));
                };
                let Some(ps) = possible(self, first) else {
                    // elements too varied to list: each slot is a runtime member under the
                    // condition that the sequence reaches it
                    let mut ms = Vec::new();
                    for (k, e) in els.into_iter().enumerate() {
                        let present =
                            self.arith(cx, "<=", V::C(CV::Int(k as i64 + 1)), len.clone())?;
                        ms.push((e, present));
                    }
                    return Ok(V::X(Box::new(SetX::Guarded(ms))));
                };
                let u = Rc::new(Univ::new(ps));
                let mut bits = Vec::new();
                for y in u.list.clone() {
                    let mut any = V::C(CV::Bool(false));
                    for (k, e) in els.iter().enumerate() {
                        let hit = self.eq(cx, e, &V::C(y.clone()))?;
                        let present =
                            self.arith(cx, "<=", V::C(CV::Int(k as i64 + 1)), len.clone())?;
                        let both = self.and(cx, present, hit)?;
                        any = self.or(cx, any, both)?;
                    }
                    bits.push(any);
                }
                self.bits_to_set(cx, u, bits)
            }
            ("Range", [f]) => {
                let g = graph(f).ok_or("Range of a non-function")?;
                Ok(norm(V::Elems(g.into_iter().map(|(_, v)| v).collect())))
            }
            // SequencesExt's definition ranges over every prefix of every member; the prefix
            // here grows while every member is that long and agrees with the first
            ("LongestCommonPrefix", [V::C(s)]) => {
                let seqs: Vec<Vec<CV>> = s
                    .elems()?
                    .into_iter()
                    .map(|x| match x {
                        CV::Tup(xs) => Ok(xs),
                        x => Err(format!("LongestCommonPrefix of a set holding {x}")),
                    })
                    .collect::<R<_>>()?;
                let first = seqs.first().ok_or("LongestCommonPrefix of {}")?;
                let n = (0..first.len())
                    .take_while(|&i| seqs.iter().all(|q| q.get(i) == Some(&first[i])))
                    .count();
                Ok(V::C(CV::Tup(first[..n].to_vec())))
            }
            // packed sequences of one element type, whose caps may differ: the prefix is no
            // longer than the shortest cap, and the result takes the first member's type
            ("LongestCommonPrefix", [V::Elems(xs)])
                if xs.iter().all(|x| match (x, &xs[0]) {
                    (V::Seq(t, _), V::Seq(t0, _)) => matches!(
                        (&**t, &**t0),
                        (Ty::Seq { elem, cap: Some(_), .. }, Ty::Seq { elem: e0, .. }) if elem == e0
                    ),
                    _ => false,
                }) =>
            {
                let V::Seq(t, c0) = &xs[0] else {
                    unreachable!()
                };
                if xs.iter().any(|x| matches!(x, V::Seq(t, _) if t.is_wide())) {
                    return Err("LongestCommonPrefix of sequences wider than a word".into());
                }
                let parts: Vec<(&str, u32, u32, usize)> = xs
                    .iter()
                    .map(|x| {
                        let V::Seq(t, c) = x else { unreachable!() };
                        let (lw, ew, cap) = Self::seq_parts(t);
                        (c.as_str(), lw, ew, cap)
                    })
                    .collect();
                let (_, lw, ew, _) = parts[0];
                let cap = parts.iter().map(|p| p.3).min().unwrap_or(0);
                let at = |(c, lw, ew, _): (&str, u32, u32, usize), i: usize| {
                    format!(
                        "(({c} >> {}) & {:#x})",
                        lw as usize + ew as usize * (i - 1),
                        mask(ew)
                    )
                };
                let mut run = "true".to_string();
                let mut count = Vec::new();
                for i in 1..=cap {
                    let mut conds: Vec<String> = parts
                        .iter()
                        .map(|(c, lw, _, _)| format!("({c} & {:#x}) >= {i}", mask(*lw)))
                        .collect();
                    for p in &parts[1..] {
                        conds.push(format!("{} == {}", at(*p, i), at(parts[0], i)));
                    }
                    run = self.t(cx, "bool", format!("{run} && {}", conds.join(" && ")));
                    count.push(format!("({run} as i64)"));
                }
                if count.is_empty() {
                    return Ok(V::Seq(t.clone(), "0u64".into()));
                }
                // the first member's first L elements, L <= its length by construction
                let l = self.t(cx, "u64", format!("({}) as u64", count.join(" + ")));
                let body = self.t(
                    cx,
                    "u64",
                    format!("({c0} >> {lw}) & (if {l} * {ew} >= 64 {{ u64::MAX }} else {{ (1u64 << ({l} * {ew})) - 1 }})"),
                );
                Ok(V::Seq(
                    t.clone(),
                    self.t(
                        cx,
                        "u64",
                        format!("if {l} == 0 {{ 0 }} else {{ ({body} << {lw}) | {l} }}"),
                    ),
                ))
            }
            ("TLCEval", [x]) => Ok(x.clone()),
            // ToString of a runtime scalar: the string of each value it may take, looked up
            // by its value
            ("ToString", [x])
                if !matches!(x, V::C(_))
                    && let Some(vals) = self.ty_of(x).as_ref().and_then(Self::values_of) =>
            {
                let table = CV::fun(
                    vals.into_iter()
                        .map(|v| {
                            let s = self.builtins.tlc_string(&v);
                            (v, CV::Str(s))
                        })
                        .collect(),
                );
                self.apply(cx, &V::C(table), x)
            }
            // TLCSet("exit", TRUE) for a state stops TLC's search, and stops the run here;
            // any other value leaves the search going
            ("TLCSet", [V::C(CV::Str(k)), v]) if k == "exit" && !self.builtins.in_assume() => {
                match v {
                    V::C(CV::Bool(true)) => {
                        self.builtins.trap("TLCSet(\"exit\")");
                        self.check(cx, "false".into(), Kind::Error);
                    }
                    V::C(_) => {}
                    v => {
                        self.builtins.trap("TLCSet(\"exit\")");
                        let stop = bv(v)?;
                        self.check(cx, format!("!({stop})"), Kind::Error);
                    }
                }
                Ok(V::C(CV::Bool(true)))
            }
            // the TLC module's other Java operators, on constants
            _ => {
                let consts: Option<Vec<CV>> = a
                    .iter()
                    .map(|v| match v {
                        V::C(c) => Some(c.clone()),
                        _ => None,
                    })
                    .collect();
                match consts.and_then(|cs| self.builtins.tlc(n, &cs)) {
                    Some(r) => r.map(V::C),
                    None => Err(crate::const_eval::Builtins::runtime_refusal(n)
                        .unwrap_or_else(|| format!("unsupported operator {n} on {a:?}"))),
                }
            }
        }
    }

    // ---- sets as domains --------------------------------------------------------

    /// `dom` in the order TLC enumerates a set it builds as a value, which is its value order
    /// (`TlcOrder`): strings and model values by when TLC interned each, not by their text.
    /// Refused where that order reaches a string or model value whose interning is not known
    pub fn tlc_sorted(&self, mut dom: Vec<(CV, V)>) -> R<Vec<(CV, V)>> {
        // value order is TLC's for most domains, so only a domain it misorders is re-sorted
        dom.sort_by(|a, b| a.0.cmp(&b.0));
        if self.in_tlc_order(dom.iter().map(|(x, _)| x)) {
            return Ok(dom);
        }
        let keys: Vec<&CV> = dom.iter().map(|(x, _)| x).collect();
        let order = self.order.members(&keys).ok_or_else(|| {
            "ranging over a set holding strings or model values in an order that depends on when TLC interned them, which is not known".to_string()
        })?;
        let mut slots: Vec<Option<(CV, V)>> = dom.into_iter().map(Some).collect();
        Ok(order.into_iter().filter_map(|i| slots[i].take()).collect())
    }

    /// Whether `xs` lists its values in TLC's value order (`TlcOrder`), as a loop over a
    /// universe's members, or the subsets of a set of them, needs its list to follow TLC
    pub fn in_tlc_order<'x>(&self, xs: impl IntoIterator<Item = &'x CV>) -> bool {
        let mut prev: Option<&CV> = None;
        for x in xs {
            if let Some(p) = prev
                && self.order.cmp(p, x) != Some(Ordering::Less)
            {
                return false;
            }
            prev = Some(x);
        }
        true
    }

    /// The elements a bound ranges over, each with the condition that it is in the set
    pub fn domain(&self, cx: &mut Cx, env: &Env<'a>, set: &'a Ast) -> R<Vec<(CV, V)>> {
        let s = self.ev(cx, env, set)?;
        self.domain_of(cx, &s)
    }

    /// The members a bound ranges over, each with the condition that it is one: constants,
    /// in TLC's order when `search` asks for it, or the slots of a sparse set, already in
    /// value order
    pub fn domain_vals(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        set: &'a Ast,
        search: bool,
    ) -> R<Vec<(V, V)>> {
        let s = self.ev(cx, env, set)?;
        self.domain_vals_of(cx, &s, search)
    }

    /// The slots of `s` as (member, whether the slot holds one), in TLC's value order, when it
    /// is a sparse set or a set literal too wide for a bitset that becomes one
    pub fn sparse_members(&self, cx: &mut Cx, s: &V) -> R<Option<Vec<(V, V)>>> {
        let wide = self.wide_elems(cx, s)?;
        match wide.as_ref().unwrap_or(s) {
            sp @ V::Sparse(..) => Ok(Some(self.sp_members_tlc(cx, sp)?)),
            _ => Ok(None),
        }
    }

    /// `domain_vals` of a staged set
    pub fn domain_vals_of(&self, cx: &mut Cx, s: &V, search: bool) -> R<Vec<(V, V)>> {
        let wide = self.wide_elems(cx, s)?;
        let s = wide.as_ref().unwrap_or(s);
        if matches!(s, V::Sparse(..)) {
            if cx.live {
                return Err("a liveness atom ranges over a sparse set".into());
            }
            return if search {
                self.sp_members_tlc(cx, s)
            } else {
                self.sp_members(cx, s)
            };
        }
        let mut dom = self.domain_of(cx, s)?;
        if search {
            dom = self.tlc_sorted(dom)?;
        }
        Ok(dom.into_iter().map(|(x, g)| (V::C(x), g)).collect())
    }

    pub fn domain_of(&self, cx: &mut Cx, s: &V) -> R<Vec<(CV, V)>> {
        let dom = self.domain_all(cx, s)?;
        // a liveness atom stages every branch inline, with no family slot to loop at run time
        if cx.live && !matches!(s, V::C(_)) && dom.len() > LIVE_UNROLL {
            return Err(format!(
                "a liveness atom ranges over a runtime set of {} candidates, over the {LIVE_UNROLL} it unrolls",
                dom.len()
            ));
        }
        Ok(dom)
    }

    fn domain_all(&self, cx: &mut Cx, s: &V) -> R<Vec<(CV, V)>> {
        match s {
            // ranging over a value that is no set is TLC's error
            V::C(c) if !matches!(c, CV::Set(_) | CV::Sym(_)) => Err(crate::cv::eval_error(
                format!("cannot range over {c}, which is not a set"),
            )),
            V::C(c) => Ok(c
                .elems()?
                .into_iter()
                .map(|x| (x, V::C(CV::Bool(true))))
                .collect()),
            V::Set(u, _) => {
                let mut out = Vec::new();
                for x in u.list.clone() {
                    let g = self.mem(cx, &V::C(x.clone()), s)?;
                    if !matches!(g, V::C(CV::Bool(false))) {
                        out.push((x, g));
                    }
                }
                Ok(out)
            }
            V::X(sx) => self.domain_x(cx, sx),
            // the arena lists it only at run time, where a quantifier loops over it; an
            // action that assigns inside would fork per member, which no loop holds
            V::H(_) => Err(
                "an action quantifies over a set of interned values and assigns inside: \
                 one runtime loop cannot fork into a successor per member"
                    .into(),
            ),
            V::Sparse(..) => {
                Err("cannot list the members of a sparse set as constants here".into())
            }
            V::Elems(xs) => {
                // each value an element may take, present when some element takes it
                let u = self.elems_univ(&[s]).ok_or_else(|| {
                    format!("cannot range over {s:?}: its elements have no known range")
                })?;
                let mut out = Vec::new();
                for e in &u.list {
                    let mut g = V::C(CV::Bool(false));
                    for x in xs {
                        let hit = self.eq(cx, x, &V::C(e.clone()))?;
                        g = self.or(cx, g, hit)?;
                    }
                    if !matches!(g, V::C(CV::Bool(false))) {
                        out.push((e.clone(), g));
                    }
                }
                Ok(out)
            }
            _ => {
                // a runtime value that is one of a few constant sets, such as an enum of sets
                let sets = possible(self, s).ok_or_else(|| {
                    format!("cannot range over {s:?}: its elements are not constants")
                })?;
                // a value that is no set cannot be ranged over, which TLC reports
                let (sets, others): (Vec<CV>, Vec<CV>) =
                    sets.into_iter().partition(|x| x.elems().is_ok());
                for x in others {
                    let hit = self.eq(cx, s, &V::C(x))?;
                    let ok = self.not(cx, hit)?;
                    let ok = bv(&ok)?;
                    self.check(cx, ok, Kind::Error);
                }
                let mut all = Vec::new();
                for x in &sets {
                    all.extend(x.elems()?);
                }
                let CV::Set(all) = CV::set(all) else {
                    unreachable!()
                };
                let mut out = Vec::new();
                for e in all {
                    let mut g = V::C(CV::Bool(false));
                    for x in &sets {
                        if x.elems()?.contains(&e) {
                            let hit = self.eq(cx, s, &V::C(x.clone()))?;
                            g = self.or(cx, g, hit)?;
                        }
                    }
                    out.push((e, g));
                }
                Ok(out)
            }
        }
    }

    /// The elements of a described runtime set in value order, each with the condition that
    /// it is in it
    fn domain_x(&self, cx: &mut Cx, sx: &SetX) -> R<Vec<(CV, V)>> {
        // subsets come in bitmask order, and functions over a runtime domain grouped by it
        let mut out = self.domain_x_any(cx, sx)?;
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// The elements of a described runtime set in the order its parts give them
    fn domain_x_any(&self, cx: &mut Cx, sx: &SetX) -> R<Vec<(CV, V)>> {
        // every combination of one element per part, the conditions conjoined
        let product = |g: &Self, cx: &mut Cx, parts: Vec<Vec<(CV, V)>>| -> R<Vec<(Vec<CV>, V)>> {
            let total = parts
                .iter()
                .map(Vec::len)
                .try_fold(1usize, |a, n| a.checked_mul(n));
            if total.is_none_or(|t| t > MAX_RANGE) {
                return Err(format!(
                    "ranging over a runtime set of over {MAX_RANGE} candidates"
                ));
            }
            let mut out: Vec<(Vec<CV>, V)> = vec![(vec![], V::C(CV::Bool(true)))];
            for p in parts {
                let mut next = Vec::new();
                for (xs, g0) in &out {
                    for (x, gx) in &p {
                        let gg = g.and(cx, g0.clone(), gx.clone())?;
                        if matches!(gg, V::C(CV::Bool(false))) {
                            continue;
                        }
                        let mut ys = xs.clone();
                        ys.push(x.clone());
                        next.push((ys, gg));
                    }
                }
                out = next;
            }
            Ok(out)
        };
        match sx {
            // members that are all constants range as those; runtime ones only bind in `\A` and `\E`
            SetX::Guarded(ms) => {
                let mut out: Vec<(CV, V)> = Vec::new();
                for (m, g) in ms {
                    let V::C(c) = m else {
                        return Err(format!(
                            "ranging over a set of runtime values with no listing, such as functions whose domain varies, outside \\A and \\E: {m:?}"
                        ));
                    };
                    match out.iter_mut().find(|(x, _)| x == c) {
                        Some((_, h)) => *h = self.or(cx, h.clone(), g.clone())?,
                        None => out.push((c.clone(), g.clone())),
                    }
                }
                out.sort_by(|a, b| a.0.cmp(&b.0));
                Ok(out)
            }
            SetX::Product(ss) => {
                let mut parts = Vec::new();
                for s in ss {
                    parts.push(self.domain_of(cx, s)?);
                }
                Ok(product(self, cx, parts)?
                    .into_iter()
                    .map(|(xs, g)| (CV::Tup(xs), g))
                    .collect())
            }
            SetX::FuncSet(d, c) => {
                // a runtime domain is split into the few constant sets it can be, each
                // function guarded by the domain being its own
                let doms: Vec<(CV, V)> = match d {
                    V::C(d) => vec![(d.clone(), V::C(CV::Bool(true)))],
                    _ => {
                        let space = self
                            .small_space(d)
                            .ok_or("function set over a runtime domain with many values")?;
                        let mut out = Vec::new();
                        for dk in space {
                            let hit = self.eq(cx, d, &V::C(dk.clone()))?;
                            if !matches!(hit, V::C(CV::Bool(false))) {
                                out.push((dk, hit));
                            }
                        }
                        out
                    }
                };
                let dc = self.domain_of(cx, c)?;
                let mut out = Vec::new();
                for (dk, hit) in doms {
                    let keys = dk.elems()?;
                    let parts = keys.iter().map(|_| dc.clone()).collect();
                    for (xs, g) in product(self, cx, parts)? {
                        let g = self.and(cx, hit.clone(), g)?;
                        if !matches!(g, V::C(CV::Bool(false))) {
                            out.push((CV::fun(keys.iter().cloned().zip(xs).collect()), g));
                        }
                    }
                }
                if out.len() > MAX_RANGE {
                    return Err(format!(
                        "ranging over a runtime set of over {MAX_RANGE} candidates"
                    ));
                }
                Ok(out)
            }
            SetX::RecSet(fs) => {
                let mut parts = Vec::new();
                for (_, s) in fs {
                    parts.push(self.domain_of(cx, s)?);
                }
                Ok(product(self, cx, parts)?
                    .into_iter()
                    .map(|(xs, g)| {
                        (
                            CV::rec(fs.iter().map(|(n, _)| n.clone()).zip(xs).collect()),
                            g,
                        )
                    })
                    .collect())
            }
            SetX::Subset(s) => {
                // each element of s on its own decides whether a subset may pick it
                let elems = self.domain_of(cx, s)?;
                if elems.len() > 16 {
                    return Err(format!(
                        "SUBSET of a runtime set of up to {} elements",
                        elems.len()
                    ));
                }
                let mut out = Vec::new();
                for m in 0u32..(1 << elems.len()) {
                    let mut g = V::C(CV::Bool(true));
                    let mut pick = Vec::new();
                    for (i, (x, gx)) in elems.iter().enumerate() {
                        if m >> i & 1 == 1 {
                            g = self.and(cx, g, gx.clone())?;
                            pick.push(x.clone());
                        }
                    }
                    if !matches!(g, V::C(CV::Bool(false))) {
                        out.push((CV::set(pick), g));
                    }
                }
                Ok(out)
            }
        }
    }

    /// Every combination of the bounds' values, with its scope and membership condition
    pub fn bindings(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        bounds: &'a [Bound],
    ) -> R<Vec<(Env<'a>, V, Vec<String>)>> {
        self.bindings_in(cx, env, bounds, false)
    }

    /// `bindings` in the order TLC enumerates each domain where that order is known, for a
    /// search that stops at the first element that decides it, as CHOOSE, a quantifier and
    /// ENABLED do, so errors past that element are not raised
    pub fn search_bindings(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        bounds: &'a [Bound],
    ) -> R<Vec<(Env<'a>, V, Vec<String>)>> {
        self.bindings_in(cx, env, bounds, true)
    }

    fn bindings_in(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        bounds: &'a [Bound],
        search: bool,
    ) -> R<Vec<(Env<'a>, V, Vec<String>)>> {
        // each combination with its element's position in each bound
        let mut out = vec![(env.clone(), V::C(CV::Bool(true)), vec![], vec![])];
        for b in bounds {
            let names: Vec<&String> = b.names.iter().collect();
            let groups = if b.tuple { 1 } else { names.len() };
            for gi in 0..groups {
                // TLC computes every bound's domain before it enumerates any, so an error in
                // one past an empty domain is still raised
                if out.is_empty() {
                    match self.domain(cx, env, &b.set) {
                        Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => return Err(m),
                        _ => continue,
                    }
                }
                let mut next = Vec::new();
                for (e, g, lab, pos) in out {
                    let dom = self.domain_vals(cx, &e, &b.set, search)?;
                    for (i, (x, gx)) in dom.into_iter().enumerate() {
                        let mut l2 = lab.clone();
                        let mut p2 = pos.clone();
                        p2.push(i);
                        let e2 = Self::bind_member(&e, b, gi, i, x, Some(&mut l2))?;
                        let g2 = self.and(cx, g.clone(), gx)?;
                        next.push((e2, g2, l2, p2));
                    }
                }
                out = next;
            }
        }
        // TLC's enumeration varies the first bound fastest
        out.sort_by_key(|(_, _, _, pos)| pos.iter().rev().copied().collect::<Vec<_>>());
        Ok(out.into_iter().map(|(e, g, l, _)| (e, g, l)).collect())
    }

    /// `env` with the `i`th member `x` of the bound `b` bound to its name `gi`, or taken apart
    /// into its names for a tuple bound; with `lab`, each binding's `name=value` label
    /// pushed onto it
    fn bind_member(
        env: &Env<'a>,
        b: &'a Bound,
        gi: usize,
        i: usize,
        x: V,
        mut lab: Option<&mut Vec<String>>,
    ) -> R<Env<'a>> {
        // a runtime member is named by its slot, as its value is not known
        let shown = |v: &V| match v {
            V::C(c) => c.to_string(),
            _ => format!("<member {i}>"),
        };
        let mut e2 = env.clone();
        if b.tuple {
            let parts: Vec<V> = match &x {
                V::C(CV::Tup(parts)) => parts.iter().cloned().map(V::C).collect(),
                V::C(_) => return Err("tuple bound over non-tuples".into()),
                _ => seq_graph(&x)
                    .ok_or("tuple bound over non-tuples")?
                    .into_iter()
                    .map(|(_, v)| v)
                    .collect(),
            };
            if parts.len() != b.names.len() {
                return Err("tuple bound over tuples of another length".into());
            }
            for (n, p) in b.names.iter().zip(parts) {
                if let Some(l) = lab.as_deref_mut() {
                    l.push(format!("{n}={}", shown(&p)));
                }
                e2 = bind(&e2, n, Bind::Val(p));
            }
        } else {
            if let Some(l) = lab {
                l.push(format!("{}={}", b.names[gi], shown(&x)));
            }
            e2 = bind(&e2, &b.names[gi], Bind::Val(x));
        }
        Ok(e2)
    }

    // ---- functions and records -------------------------------------------------

    pub fn apply(&self, cx: &mut Cx, f: &V, k: &V) -> R<V> {
        if Self::any_h(f, k) {
            let (a, b) = (self.lift(cx, f)?, self.lift(cx, k)?);
            return Ok(V::H(self.h_call(cx, "u32", "apply", &format!("{a}, {b}"))));
        }
        if matches!(f, V::RtFun(..)) {
            return self.rtfun_apply(cx, f, k);
        }
        if let (V::C(fc), V::C(kc)) = (f, k) {
            return Ok(V::C(fc.apply(kc)?));
        }
        if let V::Seq(t, c) = f {
            return self.seq_get(cx, t, c, k);
        }
        // r["f"] is r.f
        if let (V::Var(..), V::C(CV::Str(n))) = (f, k) {
            return self.field(cx, f, n);
        }
        if let V::Map { keys, dom, vals } = f {
            return self.map_apply(cx, keys, dom, vals, k);
        }
        if let V::E(u, c) = f {
            // members that give one constant share one arm, as a field the records of one
            // shape all hold does, so a large universe of records costs an arm per value
            // rather than one per member
            let mut arms: Vec<(V, Vec<usize>)> = Vec::new();
            let mut bad = Vec::new();
            for (i, x) in u.list.iter().enumerate().rev() {
                // the checks applying a member raises hold only when the value is that member
                cx.conds.push(format!("{c} == {i}"));
                let r = self.apply(cx, &V::C(x.clone()), k);
                cx.conds.pop();
                match r {
                    Ok(V::C(v)) => match arms
                        .iter_mut()
                        .find(|(w, _)| matches!(w, V::C(w) if *w == v))
                    {
                        Some((_, ix)) => ix.push(i),
                        None => arms.push((V::C(v), vec![i])),
                    },
                    Ok(v) => arms.push((v, vec![i])),
                    Err(_) => bad.push(i),
                }
            }
            // a member it cannot apply to is an error TLC reports if the value is it
            if !bad.is_empty() {
                self.check(cx, format!("!({})", members(c, &bad)), Kind::Error);
            }
            let mut acc = None;
            for (v, ix) in arms {
                acc = Some(match acc {
                    None => v,
                    Some(rest) => {
                        let hit = V::B(self.t(cx, "bool", members(c, &ix)));
                        self.select(cx, &hit, v, rest)?
                    }
                });
            }
            // an inferred universe Next has not widened yet holds no value, so neither can
            // what applying one gives
            return Ok(acc.unwrap_or_else(|| V::E(Rc::new(Univ::new(vec![])), "0u64".into())));
        }
        let g = graph(f).ok_or_else(|| format!("application of a non-function {f:?}"))?;
        if let V::C(kc) = k {
            return g
                .into_iter()
                .find(|(d, _)| d == kc)
                .map(|(_, v)| v)
                .ok_or_else(|| crate::cv::eval_error(format!("{kc} outside the domain")));
        }
        // runtime argument: a chain over the domain. An argument outside the domain is TLC's
        // error, checked for each value it can take outside it, or for every value when
        // those are unknown
        // every key lies outside an empty domain, so applying one is TLC's error wherever it is
        // evaluated, raised by the branch or arm that reaches it
        if g.is_empty() {
            return Err(crate::cv::eval_error(
                "application of an empty function".into(),
            ));
        }
        let dom: Vec<CV> = g.iter().map(|(d, _)| d.clone()).collect();
        self.check_in_domain(cx, k, &dom)?;
        let mut acc: Option<V> = None;
        for (d, v) in g.into_iter().rev() {
            acc = Some(match acc {
                None => v,
                Some(rest) => {
                    let hit = self.eq(cx, k, &V::C(d))?;
                    self.select(cx, &hit, v, rest)?
                }
            });
        }
        // the domain check above fails for every value of the argument, so the result is
        // never read; a domain Next has not widened yet is empty like an inferred universe
        Ok(acc.unwrap_or_else(|| V::E(Rc::new(Univ::new(vec![])), "0u64".into())))
    }

    /// `{E \in SUBSET Y : \A e \in E : P}`, where P does not name E, as `SUBSET {e \in Y : P}`:
    /// a subset of Y has only members satisfying P exactly when it is a subset of the members of
    /// Y that do. Taken only when Y is a listed constant set whose SUBSET is too large to list,
    /// which the filter would otherwise enumerate. TLC evaluates P on every member of Y when it
    /// enumerates the filter, through the singletons, but a membership test evaluates P only on
    /// the members of the set tested, so P must also be a constant Boolean that raises nothing
    /// on each member of Y
    fn subset_filter(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        b: &'a Bound,
        pred: &'a Ast,
    ) -> R<Option<V>> {
        let ([set_name], false) = (b.names.as_slice(), b.tuple) else {
            return Ok(None);
        };
        let (Ast::Prefix("SUBSET", y), Ast::Quant(true, qs, body)) = (&b.set, pred) else {
            return Ok(None);
        };
        let [q] = qs.as_slice() else {
            return Ok(None);
        };
        let ([elem], false, Ast::Ident(over)) = (q.names.as_slice(), q.tuple, &q.set) else {
            return Ok(None);
        };
        if over != set_name || elem == set_name || mentions(body, set_name) {
            return Ok(None);
        }
        let V::C(base) = self.ev(cx, env, y)? else {
            return Ok(None);
        };
        let Ok(ys) = base.elems() else {
            return Ok(None);
        };
        if ys.len() <= crate::cv::MAX_SUBSET_BASE {
            return Ok(None);
        }
        let mut keep = Vec::new();
        for x in ys {
            // a probe, so evaluating P leaves no checks or memos behind
            let mut probe = cx.clone();
            probe.used_prime = false;
            // counted per check raised, as one merged into an earlier check of the same
            // condition leaves `checks` as long as it was; and a P that reads the state is
            // constant only on this branch, which a memo of the filter would not record
            let raised = (probe.raised, probe.unlogged, probe.err_at.len());
            let reads = self.state_reads.get();
            let env2 = bind(env, elem, Bind::Val(V::C(x.clone())));
            let quiet = |p: &Cx| {
                (p.raised, p.unlogged, p.err_at.len()) == raised
                    && !p.used_prime
                    && self.state_reads.get() == reads
            };
            match self.ev(&mut probe, &env2, body) {
                Ok(V::C(CV::Bool(true))) if quiet(&probe) => keep.push(x),
                Ok(V::C(CV::Bool(false))) if quiet(&probe) => {}
                _ => return Ok(None),
            }
        }
        // in the one form any SUBSET of the same set takes, so it equals the sets it equals
        Ok(Some(V::C(CV::powerset(CV::set(keep)))))
    }

    /// `CHOOSE S \in SUBSET Y : P` where P holds on `{}` without raising anything: TLC
    /// enumerates a powerset from the empty set, so the CHOOSE is `{}` once Y is evaluated, for
    /// its errors, as a set. This keeps `CHOOSE S \in SUBSET Range(q) : \A x \in S : Q(x)`
    /// from enumerating the subsets of a runtime set whose members have no listing
    fn choose_empty_subset(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        b: &'a Bound,
        body: &'a Ast,
    ) -> R<Option<V>> {
        let ([name], false, Ast::Prefix("SUBSET", y)) = (b.names.as_slice(), b.tuple, &b.set)
        else {
            return Ok(None);
        };
        let mut probe = cx.clone();
        let base = self.ev(&mut probe, env, y)?;
        let is_set = match &base {
            V::C(c) => c.elems().is_ok(),
            V::Set(..) | V::Elems(_) | V::X(_) => true,
            _ => false,
        };
        if !is_set {
            return Ok(None);
        }
        // the body on `{}` is staged on a copy, so a body that reads the state, primes or
        // raises a check leaves nothing behind
        let mut body_probe = probe.clone();
        body_probe.used_prime = false;
        let raised = (
            body_probe.raised,
            body_probe.unlogged,
            body_probe.err_at.len(),
        );
        let reads = self.state_reads.get();
        let env2 = bind(env, name, Bind::Val(V::C(CV::Set(vec![]))));
        let holds = matches!(
            self.ev(&mut body_probe, &env2, body),
            Ok(V::C(CV::Bool(true)))
        );
        let quiet = (
            body_probe.raised,
            body_probe.unlogged,
            body_probe.err_at.len(),
        ) == raised
            && !body_probe.used_prime
            && self.state_reads.get() == reads;
        if !(holds && quiet) {
            return Ok(None);
        }
        *cx = probe;
        Ok(Some(V::C(CV::Set(vec![]))))
    }

    /// Raises TLC's error for a runtime argument outside a function's domain `dom`: a range
    /// test for an integer over a contiguous integer domain, one bitmask test for an enum,
    /// else a test per value the argument can take outside the domain
    fn check_in_domain(&self, cx: &mut Cx, k: &V, dom: &[CV]) -> R<()> {
        let ints: Option<Vec<i64>> = dom.iter().map(|d| d.as_int().ok()).collect();
        if let (V::I(_), Some(mut is)) = (k, ints) {
            is.sort();
            let (Some(&a), Some(&b)) = (is.first(), is.last()) else {
                self.check(cx, "false".into(), Kind::Error);
                return Ok(());
            };
            if b - a + 1 == is.len() as i64 {
                let lo = self.arith(cx, ">=", k.clone(), V::C(CV::Int(a)))?;
                let hi = self.arith(cx, "<=", k.clone(), V::C(CV::Int(b)))?;
                let ok = self.and(cx, lo, hi)?;
                if !matches!(ok, V::C(CV::Bool(true))) {
                    self.check(cx, bv(&ok)?, Kind::Error);
                }
                return Ok(());
            }
        }
        if let V::E(u, c) = k {
            let out: Vec<usize> = (0..u.len())
                .filter(|&i| !dom.contains(&u.list[i]))
                .collect();
            if out.is_empty() {
                return Ok(());
            }
            let test = if u.len() <= 64 {
                let m = out.iter().fold(0u64, |m, &i| m | 1 << i);
                format!("({m:#x}u64 >> {c}) & 1 == 0")
            } else {
                out.iter()
                    .map(|i| format!("{c} != {i}"))
                    .collect::<Vec<_>>()
                    .join(" && ")
            };
            self.check(cx, test, Kind::Error);
            return Ok(());
        }
        match possible(self, k) {
            Some(ps) => {
                for p in ps.into_iter().filter(|p| !dom.contains(p)) {
                    let hit = self.eq(cx, k, &V::C(p))?;
                    let ok = self.not(cx, hit)?;
                    if !matches!(ok, V::C(CV::Bool(true))) {
                        self.check(cx, bv(&ok)?, Kind::Error);
                    }
                }
            }
            None => {
                let mut inside = V::C(CV::Bool(false));
                for d in dom {
                    let hit = self.eq(cx, k, &V::C(d.clone()))?;
                    inside = self.or(cx, inside, hit)?;
                }
                if !matches!(inside, V::C(CV::Bool(true))) {
                    self.check(cx, bv(&inside)?, Kind::Error);
                }
            }
        }
        Ok(())
    }

    fn field(&self, cx: &mut Cx, r: &V, f: &str) -> R<V> {
        match r {
            V::H(h) => {
                let id = self.h_str(f)?;
                Ok(V::H(self.h_call(
                    cx,
                    "u32",
                    "field",
                    &format!("{h}, {id}u32"),
                )))
            }
            V::Rec(fs) => fs
                .iter()
                .find(|(n, _)| n == f)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| crate::cv::eval_error(format!("no field {f} in the record"))),
            V::C(c) => Ok(V::C(c.field(f)?)),
            V::E(..) | V::Map { .. } => self.apply(cx, r, &V::C(CV::Str(f.to_string()))),
            V::Var(u, c, fs) => {
                let x = fs
                    .iter()
                    .find(|(n, _)| n == f)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| format!("no field {f}"))?;
                // a record without the field is TLC's error where it is read
                let has = self.has_field(cx, &V::E(u.clone(), c.clone()), f)?;
                if !matches!(has, V::C(CV::Bool(true))) {
                    self.check(cx, bv(&has)?, Kind::Error);
                }
                Ok(x)
            }
            _ => Err(format!("field {f} of {r:?}")),
        }
    }

    /// [s EXCEPT ![k]... = e] on a packed sequence: the slot rewritten in place; a key
    /// outside 1..Len(s) leaves s as it is
    #[allow(clippy::too_many_arguments)]
    fn seq_except(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        t: &Rc<Ty>,
        c: &str,
        key: &V,
        rest: &[V],
        e: &'a Ast,
    ) -> R<V> {
        let (lw, ew, _) = Self::seq_parts(t);
        let Ty::Seq { elem, .. } = &**t else {
            unreachable!()
        };
        // TLC looks a key that is no integer up before the EXCEPT (`select`): the tuple
        // `<<0>>` and the function `[i \in 1..1 |-> 0]` stop on it, while `[i \in {1} |-> 0]`
        // compares it with its domain's keys, which stops on all but an untyped model value,
        // unequal to them, so that one leaves it as it is. Values here are kept by value, so
        // which TLC holds is not known: on such a key the run stops as unsure where the
        // sequence has elements, and on any other it is TLC's error. An empty one is taken as
        // the function built empty, such as `[p \in {} |-> 0]`, which TLC leaves as it is,
        // rather than the tuple <<>> (`specs/regress/EmptyExcept.tla`)
        if let Some(k) = top(key)
            && k != Top::Int
        {
            let kind = if k == Top::Model(None) {
                overflow(Why::Value, "sequence", "integer keys")
            } else {
                Kind::Error
            };
            let len = self.seq_len(cx, t, c);
            let empty = self.eq(cx, &len, &V::C(CV::Int(0)))?;
            if !matches!(empty, V::C(CV::Bool(true))) {
                self.check(cx, bv(&empty)?, kind);
            }
            return Ok(V::Seq(t.clone(), c.to_string()));
        }
        let len = self.seq_len(cx, t, c);
        let lo = self.arith(cx, "<=", V::C(CV::Int(1)), key.clone())?;
        let hi = self.arith(cx, "<=", key.clone(), len)?;
        let inside = self.and(cx, lo, hi)?;
        if matches!(inside, V::C(CV::Bool(false))) {
            return Ok(V::Seq(t.clone(), c.to_string()));
        }
        let pushed = if let V::B(g) = &inside {
            cx.conds.push(g.clone());
            true
        } else {
            false
        };
        let r = (|| {
            let old = self.seq_at(cx, t, c, key)?;
            let new = self.except_at(cx, env, old, rest, e)?;
            self.encode(cx, elem, &new)
        })();
        if pushed {
            cx.conds.pop();
        }
        // TLC evaluates the replacement only where the key is inside, so a replacement that
        // is TLC's own error is raised only there, as in `except_where`
        let raw = match r {
            Ok(raw) => raw,
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                let ok = self.not(cx, inside)?;
                self.check(cx, bv(&ok)?, Kind::Error);
                return Ok(V::Seq(t.clone(), c.to_string()));
            }
            Err(m) => return Err(m),
        };
        let shift = match key {
            V::C(CV::Int(k)) => format!("{}u32", lw as i64 + ew as i64 * (k - 1)),
            _ => format!("(({lw} + {ew} * ({} - 1)) as u32)", iv(key)?),
        };
        let m = mask(ew);
        let w = Word::of(t);
        let bits = w.up(&format!("(({raw}) & {m:#x})"));
        let slot = w.shl_dyn(&w.lit(format!("{m:#x}")), &shift);
        let hole = w.and(c, &w.not(&format!("({slot})")));
        let upd = self.t(cx, &w.ty(), w.or(&hole, &w.shl_dyn(&bits, &shift)));
        self.select(
            cx,
            &inside,
            V::Seq(t.clone(), upd),
            V::Seq(t.clone(), c.to_string()),
        )
    }

    /// A sequence value as a packed sequence of element type `elem`, for a tuple given whole
    fn as_packed(&self, cx: &mut Cx, v: &V, elem: &Ty) -> R<(Rc<Ty>, String)> {
        match v {
            V::Seq(t, c) => Ok((t.clone(), c.clone())),
            _ => {
                let g = seq_graph(v).ok_or_else(|| format!("expected a sequence, got {v:?}"))?;
                let t = Ty::Seq {
                    elem: Box::new(elem.clone()),
                    cap: Some(g.len()),
                    cap_c: false,
                };
                if t.width()? > 64 {
                    return Err(format!(
                        "a sequence literal of {} elements does not fit a word",
                        g.len()
                    ));
                }
                let c = self.encode(cx, &t, v)?;
                Ok((Rc::new(t), self.t(cx, "u64", c)))
            }
        }
    }

    /// A packed sequence of type `t` as one whose elements are `elem`, in the word `t` takes,
    /// with the cap cut where the wider elements need it (see `seq_recast_to`)
    fn seq_retype(&self, cx: &mut Cx, t: Rc<Ty>, c: String, elem: &Ty) -> R<(Rc<Ty>, String)> {
        let Ty::Seq { elem: e, .. } = &*t else {
            unreachable!()
        };
        if **e == *elem {
            return Ok((t, c));
        }
        let Some(to) = Self::seq_recast_to(&t, elem) else {
            return Ok((t, c));
        };
        let c = self.seq_recast(cx, &t, &c, &to)?;
        Ok((Rc::new(to), c))
    }

    /// The packed sequence type `t` with elements of type `elem`, in the word `t` is held in.
    /// Where `t`'s cap of the wider elements does not fit it, the cap is cut to what does, and
    /// recasting a value longer than that fails an overflow check, as a sequence's capacity
    /// is cut elsewhere; None when not even one element fits
    fn seq_recast_to(t: &Ty, elem: &Ty) -> Option<Ty> {
        let Ty::Seq { cap, cap_c, .. } = t else {
            return None;
        };
        let room = Word::of(t).room();
        let at = |cap: Option<usize>, cap_c: bool| Ty::Seq {
            elem: Box::new(elem.clone()),
            cap,
            cap_c,
        };
        let fits = |to: &Ty| to.width().is_ok_and(|w| w <= room) && elem_fits_word(to);
        let to = at(*cap, *cap_c);
        if fits(&to) {
            return Some(to);
        }
        let mut cut = (*cap)?;
        while cut > 1 && !fits(&at(Some(cut), false)) {
            cut -= 1;
        }
        Some(at(Some(cut), false)).filter(fits)
    }

    /// a \o b with a packed operand; the result has room for both while that fits a word,
    /// and past that a longer result fails the run
    fn seq_concat(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        // one element type for both: the packed sides' joined, widened by a literal side's
        // elements, as an enum of symbols and a constant symbol outside it need. Where a
        // literal element has no common type with a packed side's enum, such as a runtime
        // integer beside an enum of the integers stored so far, the enum stays, and encoding
        // the element widens its universe
        let mut elem: Option<Ty> = None;
        let (packed, literal): (Vec<&V>, Vec<&V>) =
            [a, b].into_iter().partition(|v| matches!(v, V::Seq(..)));
        for v in packed.into_iter().chain(literal) {
            let more: Vec<Ty> = match v {
                V::Seq(t, _) => match &**t {
                    Ty::Seq { elem, .. } => vec![(**elem).clone()],
                    _ => unreachable!(),
                },
                _ => seq_graph(v)
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|(_, x)| self.ty_of(x))
                    .collect(),
            };
            for t in more {
                elem = Some(match elem {
                    None => t,
                    Some(e) => Self::ty_join(&e, &t).unwrap_or(e),
                });
            }
        }
        let mut elem = elem.expect("a packed operand");
        // a packed side the joined type would take past its word keeps its own element type,
        // into which a literal other side is encoded, widening its universe for the next
        // round; two packed sides that cannot share a type are refused below
        let both_packed = matches!((a, b), (V::Seq(..), V::Seq(..)));
        if !both_packed
            && let Some(V::Seq(t, _)) = [a, b].into_iter().find(|v| {
                matches!(v, V::Seq(t, _) if Self::seq_parts_elem(t) != elem
                && Self::seq_recast_to(t, &elem).is_none())
            })
        {
            elem = Self::seq_parts_elem(t);
        }
        for v in [a, b] {
            if let Some(g) = seq_graph(v)
                && g.is_empty()
            {
                return Ok(if std::ptr::eq(v, a) {
                    b.clone()
                } else {
                    a.clone()
                });
            }
        }
        let (ta, ca) = self.as_packed(cx, a, &elem)?;
        let (tb, cb) = self.as_packed(cx, b, &elem)?;
        // a packed side whose elements the joined type widens is recast to it first
        let (ta, ca) = self.seq_retype(cx, ta, ca, &elem)?;
        let (tb, cb) = self.seq_retype(cx, tb, cb, &elem)?;
        if !Self::seq_kin(&ta, &tb) {
            return Err("\\o of sequences with different element types".into());
        }
        let (_, ew, capa) = Self::seq_parts(&ta);
        let (_, _, capb) = Self::seq_parts(&tb);
        let (wa, wb) = (Word::of(&ta), Word::of(&tb));
        // under a Tail, SubSeq or Head the result may grow past both operands' carriers, as
        // a trim may bring it back in range, and assigned to a variable that holds more than
        // either it may grow to that variable's length, which storing it checks; otherwise it
        // keeps the wider operand's carrier
        let trim = trimming();
        let assigned_room = ASSIGNED
            .with(Cell::get)
            .and_then(|a| a.cap)
            .is_some_and(|c| c > capa.max(capb));
        let room = if trim || assigned_room {
            crate::ty::MAX_SEQ_BITS
        } else {
            wa.room().max(wb.room())
        };
        let mut cap = capa + capb;
        while cap > 0
            && (Ty::Seq {
                elem: Box::new(elem.clone()),
                cap: Some(cap),
                cap_c: false,
            })
            .width()?
                > room
        {
            cap -= 1;
        }
        let t = Rc::new(Ty::Seq {
            elem: Box::new(elem),
            cap: Some(cap),
            cap_c: false,
        });
        let (lw, _, _) = Self::seq_parts(&t);
        let (la, _, _) = Self::seq_parts(&ta);
        let (lb, _, _) = Self::seq_parts(&tb);
        let w = Word::of(&t);
        let na = self.t(cx, "u64", wa.low(&ca, la));
        let nb = self.t(cx, "u64", wb.low(&cb, lb));
        let k = if (trim || assigned_room) && cap < capa + capb {
            overflow(
                Why::Limit,
                "\\o",
                format!("at most {} bits", crate::ty::MAX_SEQ_BITS),
            )
        } else {
            overflow(Why::SeqLen, "\\o", format!("at most {cap} elements"))
        };
        self.check(cx, format!("{na} + {nb} <= {cap}"), k);
        // each operand's elements, in the result's carrier; the check above keeps both in it
        let body_a = self.t(cx, &w.ty(), Word::conv(wa, w, &wa.shr(&ca, la)));
        let body_b = self.t(cx, &w.ty(), Word::conv(wb, w, &wb.shr(&cb, lb)));
        let both = w.or(
            &body_a,
            &w.shl_dyn(&body_b, &format!("(({ew} * {na}) as u32)")),
        );
        let n = w.up(&format!("({na} + {nb})"));
        let code = w.and(&w.or(&w.shl(&both, lw), &n), &w.mask(lw + ew * cap as u32));
        Ok(V::Seq(t, self.t(cx, &w.ty(), code)))
    }

    /// AreConnectedIn(m, n, G): a path of G's edges from m to n through nodes of G, as TLC's
    /// Graphs override computes it; edges that are no pair of nodes add no arc
    fn are_connected(&self, cx: &mut Cx, m: &V, n: &V, g: &V) -> R<V> {
        /// The most nodes the reachability below is unrolled over
        const MAX_NODES: usize = 64;
        let node = self.field(cx, g, "node")?;
        let edge = self.field(cx, g, "edge")?;
        let nodes = self.domain_of(cx, &node)?;
        if nodes.len() > MAX_NODES {
            return Err(format!(
                "AreConnectedIn over {} possible nodes",
                nodes.len()
            ));
        }
        let at: HashMap<&CV, usize> = nodes.iter().enumerate().map(|(i, (x, _))| (x, i)).collect();
        let k = nodes.len();
        let mut arc: Vec<Vec<V>> = vec![vec![V::C(CV::Bool(false)); k]; k];
        for (e, ge) in self.domain_of(cx, &edge)? {
            let CV::Tup(ends) = &e else { continue };
            let [a, b] = ends.as_slice() else { continue };
            let (Some(&i), Some(&j)) = (at.get(a), at.get(b)) else {
                continue;
            };
            let both = self.and(cx, nodes[i].1.clone(), nodes[j].1.clone())?;
            let hit = self.and(cx, ge, both)?;
            let old = std::mem::replace(&mut arc[i][j], V::C(CV::Bool(false)));
            arc[i][j] = self.or(cx, old, hit)?;
        }
        // nodes reachable from m in at most k - 1 steps; m itself only when it is a node
        let mut reach = Vec::new();
        for (x, gx) in &nodes {
            let hit = self.eq(cx, m, &V::C(x.clone()))?;
            reach.push(self.and(cx, hit, gx.clone())?);
        }
        for _ in 1..k {
            let mut next = reach.clone();
            for (i, ri) in reach.iter().enumerate() {
                for j in 0..k {
                    let step = self.and(cx, ri.clone(), arc[i][j].clone())?;
                    let old = std::mem::replace(&mut next[j], V::C(CV::Bool(false)));
                    next[j] = self.or(cx, old, step)?;
                }
            }
            reach = next;
        }
        let mut acc = V::C(CV::Bool(false));
        for ((x, _), r) in nodes.iter().zip(reach) {
            let hit = self.eq(cx, n, &V::C(x.clone()))?;
            let hit = self.and(cx, hit, r)?;
            acc = self.or(cx, acc, hit)?;
        }
        Ok(acc)
    }

    /// IsABag(b) as TLC's Java computes it: whether b is a function every value of which is
    /// a positive integer. Anything else, a value that is no function included, is not a bag,
    /// where the module's definition would stop on comparing a string with Nat
    fn is_a_bag(&self, cx: &mut Cx, b: &V) -> R<V> {
        let positive = |g: &Self, cx: &mut Cx, v: &V| -> R<V> {
            match v {
                V::C(CV::Int(n)) => Ok(V::C(CV::Bool(*n > 0))),
                V::I(_) => g.arith(cx, ">", v.clone(), V::C(CV::Int(0))),
                V::E(u, _) => {
                    let sub = u
                        .list
                        .iter()
                        .filter(|x| matches!(x, CV::Int(n) if *n > 0))
                        .cloned()
                        .collect();
                    g.mem(cx, v, &V::C(CV::set(sub)))
                }
                // a Boolean, a set, a record, a function or a tuple is no positive integer
                _ => Ok(V::C(CV::Bool(false))),
            }
        };
        let mut acc = V::C(CV::Bool(true));
        match b {
            V::C(c) => {
                let Some(g) = c.graph() else {
                    return Ok(V::C(CV::Bool(false)));
                };
                return Ok(V::C(CV::Bool(
                    g.iter().all(|(_, v)| matches!(v, CV::Int(n) if *n > 0)),
                )));
            }
            V::Map { dom, vals, .. } => {
                for (i, v) in vals.iter().enumerate() {
                    let has = self.dom_bit(cx, dom, i);
                    if matches!(has, V::C(CV::Bool(false))) {
                        continue;
                    }
                    let ok = positive(self, cx, v)?;
                    let out = self.not(cx, has)?;
                    let ok = self.or(cx, out, ok)?;
                    acc = self.and(cx, acc, ok)?;
                }
            }
            V::Seq(t, c) => {
                let Ty::Seq { cap, .. } = &**t else {
                    unreachable!()
                };
                let len = self.seq_len(cx, t, c);
                for k in 1..=cap.unwrap_or(0) as i64 {
                    let past = self.arith(cx, ">", V::C(CV::Int(k)), len.clone())?;
                    let v = self.seq_at(cx, t, c, &V::C(CV::Int(k)))?;
                    let ok = positive(self, cx, &v)?;
                    let ok = self.or(cx, past, ok)?;
                    acc = self.and(cx, acc, ok)?;
                }
            }
            // a record is a function of its fields, those of its field set
            V::Var(u, c, fields) => {
                let shape = V::E(u.clone(), c.clone());
                for (f, v) in fields {
                    let has = self.has_field(cx, &shape, f)?;
                    if matches!(has, V::C(CV::Bool(false))) {
                        continue;
                    }
                    let ok = positive(self, cx, v)?;
                    let out = self.not(cx, has)?;
                    let ok = self.or(cx, out, ok)?;
                    acc = self.and(cx, acc, ok)?;
                }
            }
            // a function over a runtime set: the values at the members it holds
            V::RtFun(_, members) => {
                for (_, has, v) in members {
                    if matches!(has, V::C(CV::Bool(false))) {
                        continue;
                    }
                    let ok = positive(self, cx, v)?;
                    let out = self.not(cx, has.clone())?;
                    let ok = self.or(cx, out, ok)?;
                    acc = self.and(cx, acc, ok)?;
                }
            }
            // one of several constants: those that are bags
            V::E(u, _) => {
                let bags = u
                    .list
                    .iter()
                    .filter(|x| {
                        matches!(
                            self.is_a_bag(cx, &V::C((*x).clone())),
                            Ok(V::C(CV::Bool(true)))
                        )
                    })
                    .cloned()
                    .collect();
                return self.mem(cx, b, &V::C(CV::set(bags)));
            }
            // an integer, a Boolean or a set is no function
            V::I(_) | V::B(_) | V::Set(..) | V::Elems(_) | V::X(_) | V::Sparse(..) => {
                return Ok(V::C(CV::Bool(false)));
            }
            _ => {
                let Some(g) = graph(b) else {
                    return Err(format!("IsABag of {b:?}"));
                };
                for (_, v) in &g {
                    let ok = positive(self, cx, v)?;
                    acc = self.and(cx, acc, ok)?;
                }
            }
        }
        Ok(acc)
    }

    /// DyadicRationals' Reduce as TLC's Java override computes it: the record [num, den]
    /// divided through by the gcd of its fields, which is the same record when that is 1
    fn dyadic_reduce(&self, cx: &mut Cx, r: &V) -> R<V> {
        let fields: Vec<&str> = match r {
            V::Rec(fs) => fs.iter().map(|(n, _)| n.as_str()).collect(),
            V::C(CV::Rec(fs)) => fs.iter().map(|(n, _)| n.as_str()).collect(),
            _ => return Err(format!("DyadicRationals!Reduce of {r:?}")),
        };
        if fields != ["den", "num"] {
            return Err(format!(
                "DyadicRationals!Reduce of a record with fields {fields:?}"
            ));
        }
        let n = self.field(cx, r, "num")?;
        let d = self.field(cx, r, "den")?;
        if let (V::C(CV::Int(n)), V::C(CV::Int(d))) = (&n, &d) {
            let g = gcd(*n, *d);
            // ArithmeticUtils.gcd fails on a gcd of 2^31, which only two operands of -2^31
            // give
            if g > i32::MAX as i64 {
                return Err(crate::cv::eval_error(
                    "DyadicRationals!Reduce: the gcd overflows an int".into(),
                ));
            }
            if g == 0 {
                return Err(crate::cv::eval_error(
                    "DyadicRationals!Reduce of 0/0".into(),
                ));
            }
            return Ok(V::C(CV::rec(vec![
                ("den".into(), CV::Int(d / g)),
                ("num".into(), CV::Int(n / g)),
            ])));
        }
        let (ni, di) = (iv(&n)?, iv(&d)?);
        // Euclid's algorithm on magnitudes, as ArithmeticUtils.gcd; 0 only for 0/0, which
        // Java's division then stops on, and 2^31 only for two operands of -2^31, which
        // ArithmeticUtils.gcd stops on
        let g = self.ti(
            cx,
            format!(
                "{{ let (mut a, mut b) = (({ni}).abs(), ({di}).abs()); while b != 0 {{ let t = a % b; a = b; b = t; }} a }}"
            ),
            None,
        );
        let gi = iv(&g)?;
        self.check(cx, format!("{gi} != 0 && {gi} <= 2147483647"), Kind::Error);
        // dividing by a positive gcd moves a field toward zero and keeps its sign
        let shrink = |v: &V| self.irange(v).map(|(lo, hi)| (lo.min(0), hi.max(0)));
        let (nr, dr) = (shrink(&n), shrink(&d));
        let n2 = self.ti(cx, format!("({ni}) / ({gi}).max(1)"), nr);
        let d2 = self.ti(cx, format!("({di}) / ({gi}).max(1)"), dr);
        Ok(V::Rec(vec![("den".into(), d2), ("num".into(), n2)]))
    }

    /// Bitwise's shiftR as TLC's Java computes it: `n >>> pos` on 32-bit ints, with the
    /// shift distance taken mod 32
    fn shift_r(&self, cx: &mut Cx, n: &V, k: &V) -> R<V> {
        let n = self.int_of(cx, n.clone())?;
        let k = self.int_of(cx, k.clone())?;
        if let (V::C(CV::Int(a)), V::C(CV::Int(b))) = (&n, &k) {
            return Ok(V::C(CV::Int(
                ((*a as i32 as u32) >> (*b as i32 as u32 & 31)) as i32 as i64,
            )));
        }
        let range = match self.irange(&n) {
            Some((lo, hi)) if lo >= 0 => (0, hi),
            _ => (i32::MIN as i64, i32::MAX as i64),
        };
        let (ns, ks) = (iv(&n)?, iv(&k)?);
        Ok(self.ti(
            cx,
            format!("((({ns}) as i32 as u32) >> (({ks}) as i32 as u32 & 31)) as i32 as i64"),
            Some(range),
        ))
    }

    /// Bitwise's Not as TLC's Java computes it: the complement of the bits up to the
    /// highest set one, and 0 for a negative or zero argument
    fn bit_not(&self, cx: &mut Cx, n: &V) -> R<V> {
        fn not(x: i32) -> i64 {
            // Java's `MAX_VALUE >> nlz - 1` takes the distance mod 32
            let mask = i32::MAX >> ((x.leading_zeros() as i32 - 1) & 31);
            (!x & mask) as i64
        }
        let n = self.int_of(cx, n.clone())?;
        if let V::C(CV::Int(a)) = &n {
            return Ok(V::C(CV::Int(not(*a as i32))));
        }
        let hi = match self.irange(&n) {
            Some((lo, hi)) if lo >= 0 && hi > 0 => (u64::MAX >> (hi as u64).leading_zeros()) as i64,
            _ => i32::MAX as i64,
        };
        let ns = iv(&n)?;
        Ok(self.ti(
            cx,
            format!(
                "{{ let x = ({ns}) as i32; (!x & (i32::MAX >> ((x.leading_zeros() as i32 - 1) & 31))) as i64 }}"
            ),
            Some((0, hi)),
        ))
    }

    /// SelectSeq(s, Test): the elements of s that pass Test, in order
    fn select_seq(&self, cx: &mut Cx, s: &V, op: &Bind<'a>) -> R<V> {
        // an interned sequence is filtered by a runtime loop over its elements
        if let V::H(h) = s {
            return self.h_loop(cx, h, dynv::Fold::Select, |sub, x| {
                self.call_vals(sub, op, vec![x])
            });
        }
        let V::Seq(t, c) = s else {
            let g = seq_graph(s).ok_or_else(|| format!("SelectSeq of a non-sequence {s:?}"))?;
            // staged on a copy, which is dropped if a test turns out to depend on the state
            let mut probe = cx.clone();
            let mut keep = Vec::new();
            let mut fixed = true;
            for (_, x) in &g {
                match self.call_vals(&mut probe, op, vec![x.clone()])? {
                    V::C(CV::Bool(true)) => keep.push(x.clone()),
                    V::C(CV::Bool(false)) => {}
                    _ => {
                        fixed = false;
                        break;
                    }
                }
            }
            if fixed {
                *cx = probe;
                return Ok(norm(V::Tup(keep)));
            }
            // a runtime test keeps a number of elements known only at run time, so the
            // elements are packed into one sequence type, which the packed case filters
            let mut elem: Option<Ty> = None;
            for (_, x) in &g {
                let xt = self.ty_of(x).ok_or_else(|| {
                    format!(
                        "SelectSeq with a runtime test of an element with no packed type: {x:?}"
                    )
                })?;
                elem = Some(match elem {
                    None => xt,
                    Some(e) => Self::ty_join(&e, &xt).ok_or(
                        "SelectSeq with a runtime test of elements with no common packed type",
                    )?,
                });
            }
            let Some(elem) = elem else {
                unreachable!("an empty sequence passes no test")
            };
            let (t, c) = self.as_packed(cx, s, &elem)?;
            return self.select_seq(cx, &V::Seq(t, c), op);
        };
        self.compact_seq(cx, t, c, &mut |cx, _, x| {
            self.call_vals(cx, op, vec![x.clone()])
        })
    }

    /// `SortSeq(s, Op)` of runtime sequence `s` as TLC's Java sorts it: by insertion, each
    /// element moving before its predecessor while `Op(element, predecessor)` holds, with each
    /// comparison staged only where TLC makes it
    fn sort_seq(&self, cx: &mut Cx, s: &V, op: &Bind<'a>) -> R<V> {
        // each element with whether the sequence holds it: every slot of a packed sequence,
        // past its length too, which stays where it is
        let items: Vec<(V, V)> = match s {
            V::Seq(t, c) => {
                let len = self.seq_len(cx, t, c);
                let mut out = Vec::new();
                for k in 1..=Self::seq_parts(t).2 {
                    let at = V::C(CV::Int(k as i64));
                    let x = self.seq_at(cx, t, c, &at)?;
                    let inside = self.arith(cx, "<=", at, len.clone())?;
                    out.push((x, inside));
                }
                out
            }
            _ => seq_graph(s)
                .ok_or_else(|| format!("SortSeq of a non-sequence {s:?}"))?
                .into_iter()
                .map(|(_, x)| (x, V::C(CV::Bool(true))))
                .collect(),
        };
        let mut cur: Vec<V> = Vec::with_capacity(items.len());
        for (i, (x, inside)) in items.iter().enumerate() {
            // moves[k]: x ends up before cur[k], as every comparison from cur[i - 1] down to
            // cur[k] held; TLC stops comparing at the first that does not
            let mut moves = vec![V::C(CV::Bool(false)); i];
            let mut run = inside.clone();
            for k in (0..i).rev() {
                run = self.and_eq(cx, run, |cx| {
                    let r = self.call_vals(cx, op, vec![x.clone(), cur[k].clone()])?;
                    match r {
                        V::C(CV::Bool(_)) | V::B(_) => Ok(r),
                        V::C(v) => Err(eval_error(format!(
                            "SortSeq's operator gave {v}, which is not a Boolean"
                        ))),
                        v => Err(format!("SortSeq's operator gave {v:?}, not a Boolean")),
                    }
                })?;
                moves[k] = run.clone();
            }
            let mut next = Vec::with_capacity(i + 1);
            for k in 0..=i {
                // the slot takes cur[k - 1] once x moved past it, x where x stops, and
                // otherwise keeps cur[k]
                let here = if k < i { cur[k].clone() } else { x.clone() };
                let v = match k {
                    _ if k < i => self.select(cx, &moves[k], x.clone(), here)?,
                    _ => here,
                };
                next.push(match k {
                    0 => v,
                    _ => self.select(cx, &moves[k - 1], cur[k - 1].clone(), v)?,
                });
            }
            cur = next;
        }
        let V::Seq(t, c) = s else {
            return Ok(norm(V::Tup(cur)));
        };
        let (lw, ew, _) = Self::seq_parts(t);
        let Ty::Seq { elem, .. } = &**t else {
            unreachable!()
        };
        let w = Word::of(t);
        // the length field stays, and each slot the sequence holds takes its sorted element
        let mut acc = w.and(c, &w.mask(lw));
        for (k, ((_, inside), x)) in items.iter().zip(&cur).enumerate() {
            let raw = w.up(&format!("({})", self.encode(cx, elem, x)?));
            let placed = w.shl(&raw, lw + ew * k as u32);
            let slot = match inside {
                V::C(CV::Bool(true)) => placed,
                V::C(CV::Bool(false)) => continue,
                _ => format!(
                    "(if {} {{ {placed} }} else {{ {} }})",
                    bv(inside)?,
                    w.zero()
                ),
            };
            acc = self.t(cx, &w.ty(), w.or(&acc, &slot));
        }
        Ok(V::Seq(t.clone(), acc))
    }

    /// SequencesExt's SetToSeq of runtime set `s`: its members in TLC's value order, as the
    /// Java normalizes the set before it lists it
    fn set_to_seq(&self, cx: &mut Cx, s: &V) -> R<V> {
        let mut dom = self.domain_vals_of(cx, s, true)?;
        // value order puts strings and model values by their text, where TLC puts them by
        // when it interned each
        let keys: Option<Vec<&CV>> = dom
            .iter()
            .map(|(x, _)| match x {
                V::C(c) => Some(c),
                _ => None,
            })
            .collect();
        if let Some(keys) = keys {
            // TLC normalizes the set first, which stops on members it cannot compare; which
            // members the set holds is known only at run time
            let cands: Vec<CV> = keys.iter().map(|&k| k.clone()).collect();
            if sort_stops(&cands, &self.order) {
                return Err(
                    "SetToSeq of a set that may hold members TLC cannot compare".to_string()
                );
            }
            let order = self.order.members(&keys).ok_or_else(|| {
                "SetToSeq of a set holding strings or model values whose TLC order is not known"
                    .to_string()
            })?;
            let mut slots: Vec<Option<(V, V)>> = dom.into_iter().map(Some).collect();
            dom = order.into_iter().filter_map(|i| slots[i].take()).collect();
        }
        let mut kept = Vec::new();
        let mut fixed = true;
        for (x, g) in &dom {
            match g {
                V::C(CV::Bool(true)) => kept.push(x.clone()),
                V::C(CV::Bool(false)) => {}
                _ => fixed = false,
            }
        }
        if fixed {
            return Ok(norm(V::Tup(kept)));
        }
        let mut elem: Option<Ty> = None;
        for (x, _) in &dom {
            let xt = self
                .ty_of(x)
                .ok_or_else(|| format!("SetToSeq of a member with no packed type: {x:?}"))?;
            elem = Some(match elem {
                None => xt,
                Some(e) => Self::ty_join(&e, &xt)
                    .ok_or("SetToSeq of members with no common packed type")?,
            });
        }
        let Some(elem) = elem else {
            unreachable!("a set with a runtime member has a candidate")
        };
        let all = V::Tup(dom.iter().map(|(x, _)| x.clone()).collect());
        let (t, c) = self.as_packed(cx, &all, &elem)?;
        self.compact_seq(cx, &t, &c, &mut |_, k, _| Ok(dom[k - 1].1.clone()))
    }

    /// The elements of packed sequence `c` for which `keep` (given the 1-based slot and the
    /// element) holds, in order, packed into the same type
    fn compact_seq(
        &self,
        cx: &mut Cx,
        t: &Rc<Ty>,
        c: &str,
        keep: &mut dyn FnMut(&mut Cx, usize, &V) -> R<V>,
    ) -> R<V> {
        let (lw, ew, cap) = Self::seq_parts(t);
        let Ty::Seq { elem, .. } = &**t else {
            unreachable!()
        };
        let len = self.seq_len(cx, t, c);
        let w = Word::of(t);
        // each kept element goes in the next free slot, the count of elements kept before it,
        // and the length field in the low bits takes the final count, which never passes
        // Len(s). Each step reads the previous count and body once: a step that read them
        // twice would make code that walks a value back through its definitions, as clippy's
        // unnecessary_cast does, take time exponential in the cap
        let mut n = "0u64".to_string();
        let mut body = w.zero();
        for k in 1..=cap {
            let x = self.seq_at(cx, t, c, &V::C(CV::Int(k as i64)))?;
            let inside = self.arith(cx, "<=", V::C(CV::Int(k as i64)), len.clone())?;
            // the test runs only on a slot the sequence holds, so its errors hold only there
            let keep = self.and_eq(cx, inside, |cx| keep(cx, k, &x))?;
            if matches!(keep, V::C(CV::Bool(false))) {
                continue;
            }
            let keep = bv(&keep)?;
            let raw = w.up(&format!("({})", self.encode(cx, elem, &x)?));
            let at = format!("(({lw} + {ew} * {n}) as u32)");
            let placed = w.shl_dyn(&raw, &at);
            let term = format!("if {keep} {{ {placed} }} else {{ {} }}", w.zero());
            body = self.t(cx, &w.ty(), w.or(&body, &term));
            n = self.t(cx, "u64", format!("{n} + (({keep}) as u64)"));
        }
        let acc = self.t(cx, &w.ty(), w.or(&body, &w.up(&n)));
        Ok(V::Seq(t.clone(), acc))
    }

    /// SubSeq(s, m, n) on a packed sequence; TLC requires 1 <= m and n <= Len(s) when m <= n
    fn seq_subseq(&self, cx: &mut Cx, t: &Rc<Ty>, c: &str, m: &V, n: &V) -> R<V> {
        let (lw, ew, cap) = Self::seq_parts(t);
        let len = self.seq_len(cx, t, c);
        let nonempty = self.arith(cx, "<=", m.clone(), n.clone())?;
        let lo = self.arith(cx, "<=", V::C(CV::Int(1)), m.clone())?;
        let hi = self.arith(cx, "<=", n.clone(), len)?;
        let inside = self.and(cx, lo, hi)?;
        let bad = self.not(cx, inside)?;
        let bad = self.and(cx, nonempty.clone(), bad)?;
        let ok = self.not(cx, bad)?;
        let k = overflow(Why::Value, "SubSeq", "indices inside the sequence");
        self.check(cx, bv(&ok)?, k);
        let (mi, ni) = (iv(m)?, iv(n)?);
        let k = self.t(
            cx,
            "u64",
            format!("if {ni} >= {mi} {{ ({ni} - {mi} + 1) as u64 }} else {{ 0 }}"),
        );
        let w = Word::of(t);
        let from = format!("(({ew} * ({mi} - 1)) as u32)");
        let kept = w.mask_dyn(&format!("(({k} * {ew}) as u32)"));
        let body = self.t(cx, &w.ty(), w.and(&w.shr_dyn(&w.shr(c, lw), &from), &kept));
        let _ = cap;
        let k_up = w.up(&k);
        let some = w.or(&w.shl(&body, lw), &k_up);
        Ok(V::Seq(
            t.clone(),
            self.t(
                cx,
                &w.ty(),
                format!("if {k} == 0 {{ {} }} else {{ {some} }}", w.zero()),
            ),
        ))
    }

    /// An enum of records, or of functions, as a record or function of its per-key values, so
    /// EXCEPT can rebuild it. With `largest`, the keys are those of the largest group of
    /// members sharing one domain, and the value being any other member stops the run;
    /// without it, an enum whose members differ in domain is left as it is, for EXCEPT to
    /// take member by member. Members that are no function at all, such as the model value a
    /// PlusCal variable starts at before it holds a record, raise TLC's error where the value
    /// is one of them. An enum that also holds functions of another kind, such as tuples, is
    /// left as it is
    fn unpack_enum(&self, cx: &mut Cx, v: V, largest: bool) -> R<V> {
        let V::E(u, _) = &v else { return Ok(v) };
        let u = u.clone();
        let (shaped, other): (Vec<&CV>, Vec<&CV>) = u
            .list
            .iter()
            .partition(|x| matches!(x, CV::Rec(_) | CV::Fun(_)));
        // functions of another kind, such as tuples, take the EXCEPT member by member
        if other.iter().any(|x| x.graph().is_some()) {
            return Ok(v);
        }
        let recs = !shaped.is_empty() && shaped.iter().all(|x| matches!(x, CV::Rec(_)));
        let funs = !shaped.is_empty() && shaped.iter().all(|x| matches!(x, CV::Fun(_)));
        if !(recs || funs) {
            return Ok(v);
        }
        let mut groups: BTreeMap<Vec<CV>, usize> = BTreeMap::new();
        for x in &shaped {
            let ks = x.graph().unwrap().into_iter().map(|(k, _)| k).collect();
            *groups.entry(ks).or_default() += 1;
        }
        if groups.len() > 1 && !largest {
            return Ok(v);
        }
        let Some((keys, _)) = groups.into_iter().max_by_key(|(_, n)| *n) else {
            return Ok(v);
        };
        for x in other {
            let hit = self.eq(cx, &v, &V::C(x.clone()))?;
            let ok = self.not(cx, hit)?;
            let ok = bv(&ok)?;
            self.check(cx, ok, Kind::Error);
        }
        for x in shaped {
            if x.graph().unwrap().iter().map(|(k, _)| k).ne(keys.iter()) {
                let hit = self.eq(cx, &v, &V::C(x.clone()))?;
                let ok = self.not(cx, hit)?;
                let ok = bv(&ok)?;
                let k = overflow(Why::Value, "record", "records of its shapes");
                self.check(cx, ok, k);
            }
        }
        let mut fs = Vec::new();
        for k in keys {
            let x = self.apply(cx, &v, &V::C(k.clone()))?;
            fs.push((k, x));
        }
        Ok(if recs {
            V::Rec(
                fs.into_iter()
                    .map(|(k, x)| match k {
                        CV::Str(k) => (k, x),
                        _ => unreachable!(),
                    })
                    .collect(),
            )
        } else {
            V::Fun(fs)
        })
    }

    /// The EXCEPT at the path `keys` of one of several constants, such as a tuple and a
    /// record, or records of different fields, a variable holds by turns: each member's own,
    /// where it is the one held, and TLC's error where the one held is no function
    fn enum_except(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        u: &Rc<Univ>,
        c: &str,
        keys: &[V],
        e: &'a Ast,
    ) -> R<V> {
        let mut acc: Option<V> = None;
        for (i, x) in u.list.iter().enumerate().rev() {
            let hit = format!("{c} == {i}");
            let one = Self::under(cx, &hit, true, |cx| {
                if x.graph().is_none() {
                    self.check(cx, "false".into(), Kind::Error);
                    return Ok(None);
                }
                match self.except_at(cx, env, V::C(x.clone()), keys, e) {
                    Ok(one) => Ok(Some(one)),
                    // TLC's own error on this member, such as `@ + 1` on a Boolean field, is
                    // raised where it is the one held, which may be nowhere the EXCEPT is
                    Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                        self.check(cx, "false".into(), Kind::Error);
                        Ok(None)
                    }
                    Err(m) => Err(m),
                }
            })?;
            let Some(one) = one else {
                continue;
            };
            acc = Some(match acc {
                None => one,
                Some(rest) => {
                    let held = V::B(self.t(cx, "bool", hit));
                    self.select(cx, &held, one, rest)?
                }
            });
        }
        // every member raised TLC's error where it is held, so no state uses the value
        Ok(acc.unwrap_or_else(|| V::E(u.clone(), c.to_string())))
    }

    /// `[v EXCEPT !path = e]`. TLC evaluates every index of the path once, before it looks
    /// any key up, so an index's effects happen once and an error in a later index is raised
    /// even where an earlier key is absent and the value stays as it is
    fn except(&self, cx: &mut Cx, env: &Env<'a>, v: V, path: &'a [PathEl], e: &'a Ast) -> R<V> {
        let mut keys = Vec::with_capacity(path.len());
        for el in path {
            keys.push(match el {
                PathEl::Field(f) => V::C(CV::Str(f.clone())),
                PathEl::Idx(args) => {
                    let mut ks = Vec::new();
                    for a in args {
                        ks.push(self.ev(cx, env, a)?);
                    }
                    if ks.len() == 1 {
                        ks.pop().unwrap()
                    } else {
                        norm(V::Tup(ks))
                    }
                }
            });
        }
        self.except_at(cx, env, v, &keys, e)
    }

    /// The EXCEPT of `v` at the evaluated path `keys`, with `@` the old value at its end
    pub(super) fn except_at(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        v: V,
        keys: &[V],
        e: &'a Ast,
    ) -> R<V> {
        let Some((key, rest)) = keys.split_first() else {
            let env2 = bind(env, "@", Bind::Val(v));
            return self.ev(cx, &env2, e);
        };
        if let V::H(f) = &v {
            return self.h_except(cx, env, f, key, rest, e);
        }
        if let V::Seq(t, c) = &v {
            return self.seq_except(cx, env, t, c, key, rest, e);
        }
        // a variant record changes the field where it has it, and is unchanged where it
        // lacks it, as a function is for a key outside its domain
        if let V::Var(u, c, fs) = &v {
            let V::C(CV::Str(f)) = key else {
                // TLC looks a record up by strings alone, and a model value the record may
                // be instead is no function; a runtime key is each field name it may be,
                // where it is that one
                self.key_stops(cx, key, |t| t != Top::Str)?;
                for (i, sh) in u.list.iter().enumerate() {
                    if crate::ty::is_atom_shape(sh) {
                        self.check(cx, format!("{c} != {i}"), Kind::Error);
                    }
                }
                let names = possible(self, key)
                    .ok_or_else(|| format!("EXCEPT on a record whose fields vary, at {key:?}"))?
                    .into_iter()
                    .filter(|p| matches!(p, CV::Str(_)));
                let mut acc = v.clone();
                for name in names {
                    let hit = self.eq(cx, key, &V::C(name.clone()))?;
                    let mut path = vec![V::C(name)];
                    path.extend_from_slice(rest);
                    // the names differ, so where this one is the key the value is as it was
                    acc = self.except_where(cx, env, &hit, acc, &path, e)?;
                }
                return Ok(acc);
            };
            // a model value the record may be instead is no function, so EXCEPT on it is
            // TLC's error
            for (i, sh) in u.list.iter().enumerate() {
                if crate::ty::is_atom_shape(sh) {
                    self.check(cx, format!("{c} != {i}"), Kind::Error);
                }
            }
            let Some(i) = fs.iter().position(|(n, _)| n == f) else {
                return Ok(v);
            };
            let old = fs[i].1.clone();
            let has = self.has_field(cx, &V::E(u.clone(), c.clone()), f)?;
            if matches!(has, V::C(CV::Bool(false))) {
                return Ok(v);
            }
            let new = self.except_where(cx, env, &has, old, rest, e)?;
            let mut fs = fs.clone();
            fs[i].1 = new;
            return Ok(V::Var(u.clone(), c.clone(), fs));
        }
        if let V::Map {
            keys: ks,
            dom,
            vals,
        } = v
        {
            return self.map_except(cx, env, ks, dom, vals, key, rest, e);
        }
        let v = match v {
            V::E(..) => self.unpack_enum(cx, v, false)?,
            v => v,
        };
        // an enum of no function, such as model values a record replaces in a later round,
        // is TLC's error wherever the EXCEPT is reached
        if let V::E(u, _) = &v
            && !u.list.iter().any(|x| x.graph().is_some())
        {
            self.check(cx, "false".into(), Kind::Error);
            return Ok(v);
        }
        let v = if let V::E(u, c) = &v {
            // the members' own EXCEPTs, where they can be joined into one value; else the
            // record or function of the largest group of members sharing one domain
            let mut tried = cx.clone();
            if let Ok(out) = self.enum_except(&mut tried, env, u, c, keys, e) {
                *cx = tried;
                return Ok(out);
            }
            match self.unpack_enum(cx, v.clone(), true)? {
                V::E(..) => return self.enum_except(cx, env, u, c, keys, e),
                v => v,
            }
        } else {
            v
        };
        let Some(g) = graph(&v) else {
            // a value that is no function, such as an integer the path reaches in one of the
            // values a variable may hold, is TLC's error wherever the EXCEPT is reached
            if matches!(v, V::C(_) | V::I(_) | V::B(_)) {
                self.check(cx, "false".into(), Kind::Error);
                return Ok(v);
            }
            return Err(format!("EXCEPT on a non-function {v:?}"));
        };
        // TLC looks a record up by strings alone, a tuple by integers alone, and a key of
        // another function by comparing it with the domain's keys, values inside included,
        // as `map_except` does
        match &v {
            V::Rec(_) | V::C(CV::Rec(_)) => self.key_stops(cx, key, |t| t != Top::Str)?,
            // an empty one is taken as the function built empty, which TLC leaves as it is,
            // as for sequences (`seq_except`)
            V::Tup(_) | V::C(CV::Tup(_)) if g.is_empty() => {}
            V::Tup(_) | V::C(CV::Tup(_)) => self.key_stops(cx, key, |t| t != Top::Int)?,
            _ => {
                let (mut sure, mut unsure) = (V::C(CV::Bool(false)), V::C(CV::Bool(false)));
                for (d, _) in &g {
                    let (s, u) = self.clash_with(cx, key, d)?;
                    sure = self.or(cx, sure, s)?;
                    unsure = self.or(cx, unsure, u)?;
                }
                self.raise_sure(cx, (sure, unsure))?;
            }
        }
        let mut out = Vec::new();
        for (d, old) in g {
            let hit = self.eq(cx, key, &V::C(d.clone()))?;
            let new = self.except_where(cx, env, &hit, old, rest, e)?;
            out.push((d, new));
        }
        Ok(regraph(&v, out))
    }

    /// The EXCEPT of `old` at the rest `keys` of a path where `hit`, its key being present,
    /// holds, and `old` elsewhere. TLC evaluates the replacement only where the key is
    /// present, so one that is TLC's own error, such as `@ + 1` on a Boolean, is raised only
    /// there
    pub(super) fn except_where(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        hit: &V,
        old: V,
        keys: &[V],
        e: &'a Ast,
    ) -> R<V> {
        match hit {
            V::C(CV::Bool(false)) => Ok(old),
            V::C(CV::Bool(true)) => self.except_at(cx, env, old, keys, e),
            _ => {
                let cs = bv(hit)?;
                match Self::under(cx, &cs, true, |cx| {
                    self.except_at(cx, env, old.clone(), keys, e)
                }) {
                    Ok(upd) => self.select(cx, hit, upd, old),
                    Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                        let ok = self.not(cx, hit.clone())?;
                        self.check(cx, bv(&ok)?, Kind::Error);
                        Ok(old)
                    }
                    Err(m) => Err(m),
                }
            }
        }
    }

    /// Raises TLC's error where the EXCEPT key `key` is of a kind `stops` says TLC cannot
    /// look up, as a record takes strings alone and a tuple integers alone
    fn key_stops(&self, cx: &mut Cx, key: &V, stops: impl Fn(Top) -> bool) -> R<()> {
        if let Some(t) = top(key) {
            if stops(t) {
                self.check(cx, "false".into(), Kind::Error);
            }
            return Ok(());
        }
        // a key of several kinds stops TLC where it is one of those
        let Some(ps) = possible(self, key) else {
            return Ok(());
        };
        let mut hit = V::C(CV::Bool(false));
        for p in ps.into_iter().filter(|p| stops(top_cv(p))) {
            let h = self.eq(cx, key, &V::C(p))?;
            hit = self.or(cx, hit, h)?;
        }
        let ok = self.not(cx, hit)?;
        if !matches!(ok, V::C(CV::Bool(true))) {
            self.check(cx, bv(&ok)?, Kind::Error);
        }
        Ok(())
    }

    // ---- the evaluator ------------------------------------------------------------

    /// Whether staging has passed `MAX_TEMPS` temporaries, after which every `ev` fails, so
    /// staging a value another way fails too
    pub fn over_temps(&self) -> bool {
        self.tmp.get() > MAX_TEMPS
    }

    pub fn ev(&self, cx: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<V> {
        // what `e` stages reads its value, but where `passing` says otherwise
        let at = STORED.with(|s| s.replace(false));
        let up = HERE.with(|h| h.replace(at));
        let r = self.ev_at(cx, env, e);
        HERE.with(|h| h.set(up));
        STORED.with(|s| s.set(at));
        r
    }

    #[inline(always)]
    fn ev_at(&self, cx: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<V> {
        // staging unrolls quantifiers and set operations, so a spec over large runtime
        // sets can grow without end; stop it with an error instead
        if self.over_temps() {
            return Err(format!(
                "staged code passed {MAX_TEMPS} temporaries: runtime set operations unroll per element"
            ));
        }
        if !memo_node(e) || !self.closed(env, e) {
            return self.ev_node(cx, env, e);
        }
        // a quantifier, CHOOSE or set or function constructor that names nothing bound around
        // it, inside an operator called with many arguments or a loop over many values, would
        // unroll again at each one; its value is that of the spec's constants alone when
        // staging it read no state and raised no check, as for a definition (`ident`)
        let key = format!("X{:x}", e as *const Ast as usize);
        if let Some(c) = self.memo.borrow().get(&key) {
            return Ok(V::C(c.clone()));
        }
        let before = self.state_reads.get();
        let raised = (cx.raised, cx.unlogged);
        let v = self.ev_node(cx, env, e)?;
        if let V::C(c) = &v
            && self.state_reads.get() == before
            && (cx.raised, cx.unlogged) == raised
        {
            self.memo.borrow_mut().insert(key, c.clone());
        }
        Ok(v)
    }

    /// Whether `e` uses no name `env` binds, `@` included
    fn closed(&self, env: &Env<'a>, e: &'a Ast) -> bool {
        let addr = e as *const Ast as usize;
        let uses = self
            .uses
            .borrow_mut()
            .entry(addr)
            .or_insert_with(|| {
                let mut out = HashSet::new();
                names_used(e, &mut out);
                Rc::new(out)
            })
            .clone();
        let mut f = env;
        while let Some(fr) = f {
            if uses.contains(&fr.name) {
                return false;
            }
            f = &fr.up;
        }
        true
    }

    /// `SUBSET`, `UNION` or `DOMAIN` of `x`; apart from `ev_node` so its frame stays small for
    /// deep recursion
    fn ev_prefix(&self, cx: &mut Cx, env: &Env<'a>, op: &str, x: &'a Ast) -> R<V> {
        use V::C;
        let v = self.ev(cx, env, x)?;
        Ok(match (op, v) {
            ("SUBSET", C(c)) => C(CV::powerset(c)),
            ("SUBSET", v @ (V::Set(..) | V::Elems(_) | V::H(_))) => V::X(Box::new(SetX::Subset(v))),
            // a runtime set with no listing, whose subsets the arena lists
            ("SUBSET", v @ V::X(_)) if self.interned() => {
                let h = self.lift(cx, &v)?;
                V::X(Box::new(SetX::Subset(V::H(h))))
            }
            ("UNION", v) => self.union_of(cx, v)?,
            ("DOMAIN", V::H(h)) => V::H(self.h_call(cx, "u32", "domain", &h)),
            ("DOMAIN", v) => match &v {
                V::Map { keys, dom, .. } => V::Set(keys.clone(), dom.clone()),
                V::RtFun(dom, _) => (**dom).clone(),
                // a variant record's field set, one of its universe's; an untyped model value
                // it may be instead is TLC's error
                V::Var(u, c, _) => {
                    if let Some(rec) = self.is_record(cx, &v)
                        && !matches!(rec, C(CV::Bool(true)))
                    {
                        self.check(cx, bv(&rec)?, Kind::Error);
                    }
                    V::E(u.clone(), c.clone())
                }
                V::Seq(t, c) => {
                    let len = self.seq_len(cx, t, c);
                    self.runtime_range(cx, &C(CV::Int(1)), &len)?
                }
                V::E(..) => self
                    .enum_domain(cx, &v)?
                    .ok_or("DOMAIN of a non-function")?,
                _ => C(CV::set(
                    graph(&v)
                        .ok_or("DOMAIN of a non-function")?
                        .into_iter()
                        .map(|(k, _)| k)
                        .collect(),
                )),
            },
            (op, v) => Err(format!("{op} of {v:?}"))?,
        })
    }

    fn ev_node(&self, cx: &mut Cx, env: &Env<'a>, e: &'a Ast) -> R<V> {
        use V::C;
        // binders over sets of interned values loop at run time
        if self.interned()
            && matches!(
                e,
                Ast::Quant(..)
                    | Ast::Choose(..)
                    | Ast::SetFilter(..)
                    | Ast::SetMap(..)
                    | Ast::FuncCons(..)
            )
            && let Some(v) = self.h_binder(cx, env, e)?
        {
            return Ok(v);
        }
        Ok(match e {
            Ast::Num(i) => C(CV::Int(*i)),
            Ast::Str(s) => C(CV::Str(s.clone())),
            Ast::Bool(b) => C(CV::Bool(*b)),
            Ast::Ident(n) => self.ident(cx, env, n)?,
            Ast::Apply(n, args) => self.apply_op(cx, env, n, args)?,
            Ast::At => match lookup(env, "@") {
                Some(Bind::Val(v)) => v.clone(),
                _ => return Err("@ outside EXCEPT".into()),
            },
            Ast::Prime(x) => match &**x {
                Ast::Ident(v) if self.vars.contains(v) => {
                    cx.used_prime = true;
                    self.state_reads.set(self.state_reads.get() + 1);
                    if let Some(seen) = &mut cx.primed_seen {
                        seen.insert(v.clone());
                    }
                    cx.assigns
                        .get(v)
                        .cloned()
                        .ok_or_else(|| format!("{v}' read before it is assigned"))?
                }
                _ if cx.init => return Err(format!("prime of {x:?} in Init")),
                // e' for an expression: e with every variable read primed
                _ => {
                    let was = cx.primed;
                    cx.primed = true;
                    let r = self.ev(cx, env, x);
                    cx.primed = was;
                    r?
                }
            },
            Ast::Unchanged(x) => self.unchanged(cx, env, x)?,
            Ast::Not(x) => {
                let v = self.ev(cx, env, x)?;
                self.not(cx, v)?
            }
            Ast::Neg(x) => {
                let v = self.ev(cx, env, x)?;
                self.arith_as(cx, "-", C(CV::Int(0)), v, true)?
            }
            Ast::And(xs) => {
                let mut acc = C(CV::Bool(true));
                for x in xs {
                    // TLC stops at the first false conjunct, so a later one's checks need the
                    // earlier ones to hold; one that fails wherever it is reached leaves the
                    // conjunction FALSE wherever it does not fail
                    let v = self.ev_reached(cx, env, &acc, true, x)?;
                    acc = self.and(cx, acc, v.unwrap_or(C(CV::Bool(false))))?;
                    if matches!(acc, C(CV::Bool(false))) {
                        break;
                    }
                }
                acc
            }
            Ast::Or(xs) => {
                let mut acc = C(CV::Bool(false));
                for x in xs {
                    let v = self.ev_reached(cx, env, &acc, false, x)?;
                    acc = self.or(cx, acc, v.unwrap_or(C(CV::Bool(true))))?;
                    if matches!(acc, C(CV::Bool(true))) {
                        break;
                    }
                }
                acc
            }
            Ast::Bin(op, a, b) => self.bin(cx, env, op, a, b)?,
            Ast::Product(xs) => {
                let mut vs = Vec::new();
                for x in xs {
                    vs.push(self.ev(cx, env, x)?);
                }
                if vs.iter().all(is_const) {
                    C(CV::Sym(Box::new(Sym::Product(
                        vs.into_iter()
                            .map(|v| if let C(c) = v { c } else { unreachable!() })
                            .collect(),
                    ))))
                } else {
                    V::X(Box::new(SetX::Product(vs)))
                }
            }
            // an arena model ranges over the images itself (`h_binder`), so its UNION takes
            // the set of images as any other set
            Ast::Prefix("UNION", inner)
                if matches!(&**inner, Ast::SetMap(..)) && !self.interned() =>
            {
                let Ast::SetMap(x, bounds) = &**inner else {
                    unreachable!()
                };
                self.union_map(cx, env, x, bounds)?
            }
            Ast::Prefix(op, x) => self.ev_prefix(cx, env, op, x)?,
            Ast::If(c, a, b) => {
                let cv = self.ev(cx, env, c)?;
                match cv {
                    C(CV::Bool(true)) => passing(|| self.ev(cx, env, a))?,
                    C(CV::Bool(false)) => passing(|| self.ev(cx, env, b))?,
                    _ => {
                        // an arm that fails wherever it is taken leaves the other one's value
                        let x = passing(|| self.ev_reached(cx, env, &cv, true, a))?;
                        let y = passing(|| self.ev_reached(cx, env, &cv, false, b))?;
                        match (x, y) {
                            (Some(x), Some(y)) => self.select(cx, &cv, x, y)?,
                            (Some(v), None) | (None, Some(v)) => v,
                            (None, None) => {
                                return Err(crate::cv::eval_error(
                                    "both arms of an IF fail".into(),
                                ));
                            }
                        }
                    }
                }
            }
            Ast::Case(arms, other) => {
                // TLC evaluates the conditions in order and takes the first true arm, so a
                // condition's checks are guarded by every earlier one being false, and an arm's
                // by its being the one taken; no true arm and no OTHER is TLC's error. A
                // condition or arm that fails wherever it is reached raises TLC's error there,
                // and its arm is never taken elsewhere
                let mut none_before = C(CV::Bool(true));
                let mut taken = Vec::new();
                let mut failed = false;
                for (c, _) in arms {
                    // TLC takes the first arm whose condition holds, never reaching a later one
                    if matches!(none_before, C(CV::Bool(false))) {
                        break;
                    }
                    let Some(cv) = self.ev_reached(cx, env, &none_before, true, c)? else {
                        // a condition that fails wherever it is reached ends the search there
                        failed = true;
                        none_before = C(CV::Bool(false));
                        break;
                    };
                    let here = self.and(cx, none_before.clone(), cv.clone())?;
                    taken.push((cv.clone(), here));
                    let ncv = self.not(cx, cv)?;
                    none_before = self.and(cx, none_before, ncv)?;
                }
                let mut acc = match other {
                    _ if matches!(none_before, C(CV::Bool(false))) => None,
                    Some(o) => {
                        let v = passing(|| self.ev_reached(cx, env, &none_before, true, o))?;
                        failed |= v.is_none();
                        v
                    }
                    None => {
                        let ok = self.not(cx, none_before.clone())?;
                        self.check(cx, bv(&ok)?, Kind::Error);
                        None
                    }
                };
                for ((_, x), (c, here)) in arms.iter().zip(taken).rev() {
                    if matches!(here, C(CV::Bool(false))) {
                        continue;
                    }
                    let Some(v) = passing(|| self.ev_reached(cx, env, &here, true, x))? else {
                        failed = true;
                        continue;
                    };
                    acc = Some(match acc {
                        None => v,
                        Some(rest) => self.select(cx, &c, v, rest)?,
                    });
                }
                match acc {
                    Some(v) => v,
                    None if failed => {
                        return Err(crate::cv::eval_error(
                            "every CASE arm that can be taken fails".into(),
                        ));
                    }
                    // no arm can hold: the check above fails whenever this is evaluated, and the
                    // last arm, staged where it never runs, gives the value its shape
                    None => {
                        let (_, x) = arms.last().ok_or("CASE with no arms")?;
                        passing(|| self.ev_after(cx, env, &C(CV::Bool(false)), true, x))
                            .map_err(|m| format!("CASE with no arm that can hold, and its last arm does not stage: {m}"))?
                    }
                }
            }
            Ast::Let(defs, body) => {
                let env2 = self.bind_let(env, defs);
                passing(|| self.ev(cx, &env2, body))?
            }
            Ast::Quant(forall, bounds, body) => {
                // \E: some member satisfies the body; \A: no member fails it. Members whose
                // body is a constant reduce to their membership tests, which `any` and `none`
                // combine a bitset word at a time. `open` tracks whether no earlier element
                // decided the quantifier, guarding later elements' checks (dropped by DCE
                // when no check references it)
                let mut hits = Vec::new();
                let mut fails = Vec::new();
                let mut oks = C(CV::Bool(true));
                let mut open = C(CV::Bool(true));
                // TLC visits a set's members in value order, which runtime members such as
                // functions whose domain varies have no static listing of
                let mut unordered = false;
                let combos: Vec<(Env<'a>, V)> = match &bounds[..] {
                    // one name over a set: a set of runtime members binds each member
                    [b] if !b.tuple && b.names.len() == 1 => {
                        let s = self.ev(cx, env, &b.set)?;
                        match &s {
                            // constant members range in value order, as `domain_of` lists them
                            V::X(sx)
                                if let SetX::Guarded(ms) = &**sx
                                    && ms.iter().any(|(m, _)| !is_const(m)) =>
                            {
                                unordered = ms.len() > 1;
                                // TLC sorts the set before it ranges over it
                                self.guarded_norm(cx, ms, true)?;
                                self.guarded_bindings(env, &b.names[0], ms)
                            }
                            // a set literal holding maps, each element always present
                            V::Elems(xs) if xs.iter().any(|x| matches!(x, V::Map { .. })) => {
                                let ms: Vec<(V, V)> =
                                    xs.iter().map(|x| (x.clone(), C(CV::Bool(true)))).collect();
                                unordered = ms.len() > 1;
                                self.guarded_norm(cx, &ms, true)?;
                                self.guarded_bindings(env, &b.names[0], &ms)
                            }
                            // a sparse set's slots are already in value order
                            _ => self
                                .domain_vals_of(cx, &s, true)?
                                .into_iter()
                                .map(|(x, g)| (bind(env, &b.names[0], Bind::Val(x)), g))
                                .collect(),
                        }
                    }
                    _ => self
                        .search_bindings(cx, env, bounds)?
                        .into_iter()
                        .map(|(e2, g, _)| (e2, g))
                        .collect(),
                };
                if unordered {
                    return self.quant_unordered(cx, *forall, combos, body);
                }
                for (e2, g) in combos {
                    if matches!(g, C(CV::Bool(false))) {
                        continue;
                    }
                    let reached = self.and(cx, g.clone(), open.clone())?;
                    let Some(v) = self.member_ev(cx, &e2, &reached, body)? else {
                        continue;
                    };
                    let decided = matches!(g, C(CV::Bool(true)))
                        && matches!(v, C(CV::Bool(b)) if b != *forall);
                    match (&v, *forall) {
                        (C(CV::Bool(true)), false) => {
                            let ng = self.not(cx, g.clone())?;
                            open = self.and(cx, open, ng)?;
                            hits.push(g);
                        }
                        (C(CV::Bool(false)), true) => {
                            let ng = self.not(cx, g.clone())?;
                            open = self.and(cx, open, ng)?;
                            fails.push(g);
                        }
                        (C(CV::Bool(_)), _) => {}
                        (_, false) => {
                            let hit = self.and(cx, g, v)?;
                            let nhit = self.not(cx, hit.clone())?;
                            open = self.and(cx, open, nhit)?;
                            hits.push(hit);
                        }
                        (_, true) => {
                            let ng = self.not(cx, g)?;
                            let ok = self.or(cx, ng, v)?;
                            open = self.and(cx, open, ok.clone())?;
                            oks = self.and(cx, oks, ok)?;
                        }
                    }
                    if decided {
                        break;
                    }
                }
                if *forall {
                    let clear = self.none(cx, fails)?;
                    self.and(cx, oks, clear)?
                } else {
                    self.any(cx, hits)?
                }
            }
            Ast::Choose(b, body) => {
                if let Some(v) = self.choose_empty_subset(cx, env, b, body)? {
                    return Ok(v);
                }
                // the first element in value order that satisfies the body, as TLC picks;
                // `domain` ranges over every set in that order
                let mut cands = Vec::new();
                let mut done = false;
                // TLC stops at the first element that satisfies the body, so a later one is
                // evaluated only where no earlier one did
                let mut open = C(CV::Bool(true));
                for (e2, g, _) in self.search_bindings(cx, env, std::slice::from_ref(&**b))? {
                    let reach = self.and(cx, g.clone(), open.clone())?;
                    let Some(v) = self.member_ev(cx, &e2, &reach, body)? else {
                        continue;
                    };
                    // the element a bound names, or the tuple a tuple bound takes apart
                    let mut parts = Vec::new();
                    for n in &b.names {
                        let Some(Bind::Val(x)) = lookup(&e2, n) else {
                            unreachable!()
                        };
                        parts.push(x.clone());
                    }
                    let x = if b.tuple {
                        norm(V::Tup(parts))
                    } else {
                        parts.swap_remove(0)
                    };
                    // the select below takes the first match, so `open` only guards checks,
                    // and DCE drops it where the body raises none
                    let ok = self.and(cx, g, v)?;
                    if matches!(ok, C(CV::Bool(false))) {
                        continue;
                    }
                    done = matches!(ok, C(CV::Bool(true)));
                    let miss = self.not(cx, ok.clone())?;
                    open = self.and(cx, open, miss)?;
                    cands.push((ok, x));
                    if done {
                        break;
                    }
                }
                // no element can satisfy the body: the CHOOSE fails wherever it is reached,
                // which a caller that evaluates it conditionally guards
                if cands.is_empty() {
                    return Err(crate::cv::eval_error(
                        "CHOOSE with no element that satisfies it".into(),
                    ));
                }
                // no element satisfying the body is TLC's error wherever this is evaluated
                if !done {
                    let oks = cands.iter().map(|(ok, _)| ok.clone()).collect();
                    let some = self.any(cx, oks)?;
                    self.check(cx, bv(&some)?, Kind::Error);
                }
                let mut acc: Option<V> = None;
                for (ok, x) in cands.into_iter().rev() {
                    acc = Some(match acc {
                        None => x,
                        Some(rest) => self.select(cx, &ok, x, rest)?,
                    });
                }
                acc.expect("a CHOOSE with candidates has a value")
            }
            Ast::SetEnum(xs) => {
                let mut vs = Vec::new();
                for x in xs {
                    vs.push(self.ev(cx, env, x)?);
                }
                norm(V::Elems(vs))
            }
            Ast::SetFilter(b, pred) => {
                if let Some(v) = self.subset_filter(cx, env, b, pred)? {
                    return Ok(v);
                }
                if let Some(v) = self.fn_filter_split(cx, env, e, b)? {
                    return Ok(v);
                }
                let s = self.ev(cx, env, &b.set)?;
                let s = self.wide_elems(cx, &s)?.unwrap_or(s);
                // over a sparse set, each slot's member is kept where it satisfies P
                if matches!(s, V::Sparse(..)) {
                    let mut keep = Vec::new();
                    for (e2, g, _) in self.bindings(cx, env, std::slice::from_ref(&**b))? {
                        keep.push(match self.member_ev(cx, &e2, &g, pred)? {
                            Some(v) => self.and(cx, g, v)?,
                            None => C(CV::Bool(false)),
                        });
                    }
                    return self.sp_keep(cx, &s, keep);
                }
                let (mut picked, mut kept) = (Vec::new(), Vec::new());
                // each member bound only while P is evaluated on it, rather than every binding
                // made first as `bindings` makes them, and a constant set's members built one
                // at a time: a filter over a constant set of millions of records, as an Init
                // may range over, would otherwise hold them all, several times over
                let dom: Box<dyn Iterator<Item = (V, V)>> = match self.ev(cx, env, &b.set)? {
                    C(c @ (CV::Set(_) | CV::Sym(_))) => {
                        Box::new(c.members()?.map(|x| (C(x), C(CV::Bool(true)))))
                    }
                    s => Box::new(self.domain_vals_of(cx, &s, false)?.into_iter()),
                };
                for (i, (x, gx)) in dom.enumerate() {
                    let e2 = Self::bind_member(env, b, 0, i, x, None)?;
                    let g = self.and(cx, C(CV::Bool(true)), gx)?;
                    let Some(v) = self.member_ev(cx, &e2, &g, pred)? else {
                        continue;
                    };
                    let ok = self.and(cx, g, v)?;
                    // a member P never keeps sets no bit, over a universe that is the set's own
                    // rather than the members picked (`set_from_bits`)
                    if matches!(ok, C(CV::Bool(false))) && matches!(s, C(_) | V::Set(..)) {
                        continue;
                    }
                    // the element a bound names, or the tuple a tuple bound takes apart
                    let mut parts = Vec::new();
                    for n in &b.names {
                        let Some(Bind::Val(V::C(x))) = lookup(&e2, n) else {
                            unreachable!()
                        };
                        parts.push(x.clone());
                    }
                    let x = if b.tuple {
                        CV::Tup(parts)
                    } else {
                        parts.swap_remove(0)
                    };
                    // a member surely kept is held without its guard
                    match ok {
                        C(CV::Bool(true)) => kept.push(x),
                        ok => picked.push((x, ok)),
                    }
                }
                if picked.is_empty() {
                    C(CV::set(kept))
                } else {
                    picked.extend(kept.into_iter().map(|x| (x, C(CV::Bool(true)))));
                    self.set_from_bits(cx, &s, picked)?
                }
            }
            Ast::SetMap(x, bounds) => {
                let picked = self.map_images(cx, env, x, bounds)?;
                self.set_of_picked(cx, picked)?
            }
            Ast::FuncCons(bounds, body) => {
                if let Some(v) = self.seq_cons(cx, env, bounds, body)? {
                    return Ok(v);
                }
                let mut kv = Vec::new();
                let combos = self.bindings(cx, env, bounds)?;
                let keyed = combos.iter().all(|(e2, _, _)| {
                    bounds
                        .iter()
                        .flat_map(|b| &b.names)
                        .all(|n| matches!(lookup(e2, n), Some(Bind::Val(C(_)))))
                });
                if keyed
                    && combos
                        .iter()
                        .any(|(_, g, _)| !matches!(g, C(CV::Bool(true))))
                {
                    // a domain known only at run time over constant keys: a map over the keys
                    // it may hold
                    let mut picked = Vec::new();
                    for (e2, g, _) in combos {
                        picked.push((self.bound_key(&e2, bounds), g, e2));
                    }
                    return self.map_cons(cx, picked, body);
                }
                // a domain whose members are known only at run time, such as a sparse set's
                if let Some(v) = self.rtfun_cons(cx, env, bounds, body)? {
                    return Ok(v);
                }
                if !keyed {
                    return Err("function over a runtime domain".into());
                }
                for (e2, _, _) in combos {
                    let k = self.bound_key(&e2, bounds);
                    kv.push((k, self.ev(cx, &e2, body)?));
                }
                kv.sort_by(|a, b| a.0.cmp(&b.0));
                // TLC keeps an interval domain, which decides how the function compares, so
                // a function on a set that happens to be 1..n is no tuple
                let like = if kv
                    .iter()
                    .enumerate()
                    .all(|(i, (k, _))| *k == CV::Int(i as i64 + 1))
                    && matches!(bounds.as_slice(), [b] if !b.tuple && self.interval_set(env, &b.set))
                {
                    V::Tup(vec![])
                } else {
                    V::Fun(vec![])
                };
                regraph(&like, kv)
            }
            Ast::FuncSet(d, c) => match (self.ev(cx, env, d)?, self.ev(cx, env, c)?) {
                (C(d), C(c)) => C(CV::Sym(Box::new(Sym::FuncSet(d, c)))),
                // TLC stops on a domain that is not a set when it compares it, where equality
                // with a function's domain would read as false
                (d, _) if !surely_set(&d) => {
                    return Err(format!(
                        "a function set over a runtime domain that may not be a set: {d:?}"
                    ));
                }
                (d, c) => V::X(Box::new(SetX::FuncSet(d, c))),
            },
            Ast::Record(fs) => {
                let mut out = Vec::new();
                for (n, x) in fs {
                    out.push((n.clone(), self.ev(cx, env, x)?));
                }
                out.sort_by(|a, b| a.0.cmp(&b.0));
                norm(V::Rec(out))
            }
            Ast::RecordSet(fs) => {
                let mut out = Vec::new();
                for (n, x) in fs {
                    out.push((n.clone(), self.ev(cx, env, x)?));
                }
                // sorted like record values, so [x : S, y : T] and [y : T, x : S] are one set
                out.sort_by(|a, b| a.0.cmp(&b.0));
                if out.iter().all(|(_, v)| is_const(v)) {
                    C(CV::Sym(Box::new(Sym::RecSet(
                        out.into_iter()
                            .map(|(n, v)| if let C(c) = v { (n, c) } else { unreachable!() })
                            .collect(),
                    ))))
                } else {
                    V::X(Box::new(SetX::RecSet(out)))
                }
            }
            Ast::Except(f, ups) => {
                let mut v = self.ev(cx, env, f)?;
                for (path, x) in ups {
                    v = self.except(cx, env, v, path, x)?;
                }
                v
            }
            Ast::App(f, args) => {
                // a function f[x \in S] == e is the operator f!app; applying it directly skips
                // building the whole function, whose domain may be runtime or infinite. A
                // recursive one's `f[a, b]` applies it to the tuple <<a, b>>, as its body's
                // own applications do
                if let Ast::Ident(fname) = &**f {
                    let app = format!("{fname}!app");
                    if let Some(arity) = self.function_arity(env, fname, &app)
                        && let Some(op @ Bind::Op(_, _, body, _)) = self.op_named(env, &app)
                        && (args.len() == 1
                            || (args.len() == arity && self.is_recursive(&app, body)))
                    {
                        let mut ks = Vec::new();
                        for a in args {
                            ks.push(self.ev(cx, env, a)?);
                        }
                        let k = if ks.len() == 1 {
                            ks.pop().unwrap()
                        } else {
                            norm(V::Tup(ks))
                        };
                        return self.call_rec(cx, &op, &app, vec![k]);
                    }
                }
                return self.ev_apply(cx, env, f, args);
            }
            Ast::Field(r, f) => {
                let rv = self.ev(cx, env, r)?;
                self.field(cx, &rv, f)?
            }
            Ast::Tuple(xs) => {
                let mut vs = Vec::new();
                for x in xs {
                    vs.push(self.ev(cx, env, x)?);
                }
                norm(V::Tup(vs))
            }
            Ast::Lambda(..) => return Err("LAMBDA as a value".into()),
            Ast::Temporal("ENABLED", xs) if xs.len() == 1 => self.enabled(cx, env, &xs[0])?,
            // [A]_v and <<A>>_v of a step whose variables are assigned: A \/ v' = v and
            // A /\ v' # v, where TLC evaluates v only once A leaves the value open
            Ast::BoxAction(a, v) if !cx.init => {
                let a = self.ev(cx, env, a)?;
                let open = self.not(cx, a.clone())?;
                let same = self.test_reached(cx, &open, |cx| self.unchanged(cx, env, v))?;
                self.or(cx, a, same)?
            }
            Ast::Temporal("<<>>_", xs) if xs.len() == 2 && !cx.init => {
                let a = self.ev(cx, env, &xs[0])?;
                let moved = self.test_reached(cx, &a, |cx| {
                    let same = self.unchanged(cx, env, &xs[1])?;
                    self.not(cx, same)
                })?;
                self.and(cx, a, moved)?
            }
            Ast::BoxAction(..) | Ast::Temporal(..) => {
                return Err(format!(
                    "temporal formula outside SPECIFICATION: {:.200}",
                    format!("{e:?}")
                ));
            }
        })
    }

    /// UNCHANGED `x` on a step whose primed variables `x` reads are assigned
    pub(crate) fn unchanged(&self, cx: &mut Cx, env: &Env<'a>, x: &'a Ast) -> R<V> {
        let mut acc = V::C(CV::Bool(true));
        let (mut vars, mut exprs) = (Vec::new(), Vec::new());
        self.unchanged_parts(env, x, &cx.fresh, &mut vars, &mut exprs);
        for (e2, env2) in exprs {
            let same = self.same_after(cx, &env2, e2)?;
            acc = self.and(cx, acc, same)?;
        }
        for v in vars {
            cx.used_prime = true;
            self.state_reads.set(self.state_reads.get() + 1);
            let new = cx
                .assigns
                .get(&v)
                .cloned()
                .ok_or_else(|| format!("{v}' read before it is assigned"))?;
            let old = self.read_old(cx, &v)?;
            let same = self.eq(cx, &new, &old)?;
            acc = self.and(cx, acc, same)?;
        }
        Ok(acc)
    }

    /// `f[args]` where `f` is no `f!app` operator. Kept out of `ev_node`, which nests once
    /// per call and would otherwise hold this arm's locals in every frame
    #[inline(never)]
    fn ev_apply(&self, cx: &mut Cx, env: &Env<'a>, f: &'a Ast, args: &'a [Ast]) -> R<V> {
        // TLC applies `[x \in S |-> e]` to k without building it, also where an
        // operator returns it: it evaluates e at k alone, and k outside S is its error
        let cons = match args {
            [a] => self.cons_of(cx, env, f, 0)?.map(|c| (a, c)),
            _ => None,
        };
        if let Some((a, (fenv, b, body, hops))) = &cons {
            let d = self.depth.get();
            if d + hops >= MAX_CALL_DEPTH {
                return Err(format!("calls nest past {MAX_CALL_DEPTH}"));
            }
            self.depth.set(d + hops);
            let r = self.apply_at(cx, env, fenv, b, body, a);
            self.depth.set(d);
            if let Some(v) = r? {
                return Ok(v);
            }
        }
        // building it is tried on a copy, so a build that fails leaves no code behind;
        // one that raises an error at some key may raise it where TLC, evaluating e at
        // the applied key alone, does not
        let Some((a, (fenv, b, body, _))) = &cons else {
            let fv = self.ev(cx, env, f)?;
            return self.apply_args(cx, env, &fv, args);
        };
        let mut probe = cx.clone();
        let why = match self.ev(&mut probe, env, f) {
            Ok(fv) if !Self::adds_checks(cx, &probe) => {
                *cx = probe;
                return self.apply_args(cx, env, &fv, args);
            }
            Ok(_) => "applying a function at one key, whose other keys may add checks".to_string(),
            Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => m,
            Err(m) => return Err(m),
        };
        // e at each value the key may take, past the usual limit
        let s = self.ev(cx, fenv, &b.set)?;
        let k = self.ev(cx, env, a)?;
        if !matches!(s, V::C(_)) {
            return Err(why);
        }
        let wide = self.apply_cons(cx, fenv, &b.names[0], &s, &k, body, MAX_WIDE_KEYS)?;
        wide.ok_or(why)
    }

    /// The constructor `[x \in S |-> e]` of one plain bound that `f` evaluates to, seen through
    /// calls of user operators, definitions and parameters bound to it, with the scope its
    /// body sees and the number of calls passed. None for any other `f`, and under ENABLED of
    /// an instance, whose fresh variables each call narrows
    fn cons_of(&self, cx: &Cx, env: &Env<'a>, f: &'a Ast, hops: u32) -> R<Option<Cons<'a>>> {
        /// The most definitions the generator follows to a constructor
        const MAX_HOPS: u32 = 32;
        if hops > MAX_HOPS || (hops > 0 && cx.fresh.is_some()) {
            return Ok(None);
        }
        match f {
            Ast::FuncCons(bounds, body) => Ok(match &bounds[..] {
                [b] if !b.tuple && b.names.len() == 1 => Some((env.clone(), b, &**body, hops)),
                _ => None,
            }),
            Ast::Apply(n, args) => {
                if let Some(Bind::Op(_, _, body, _)) = self.op_named(env, n)
                    && self.is_recursive(n, body)
                {
                    return Ok(None);
                }
                match self.user_call(env, n, args)? {
                    Some((body, e)) => self.cons_of(cx, &e, body, hops + 1),
                    None => Ok(None),
                }
            }
            // a parameter, a LET or module definition of no arguments, or a cfg substitution's
            Ast::Ident(n) => match self.nullary_body(env, n) {
                Some((body, e)) => self.cons_of(cx, &e, body, hops + 1),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// `[x \in S |-> e][a]`, the constructor in scope `fenv` and its argument `a` in `env`, at
    /// a alone; None where the whole function must be built
    fn apply_at(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        fenv: &Env<'a>,
        b: &'a Bound,
        body: &'a Ast,
        a: &'a Ast,
    ) -> R<Option<V>> {
        let s = self.ev(cx, fenv, &b.set)?;
        let k = self.ev(cx, env, a)?;
        if let Some(v) = self.apply_cons(cx, fenv, &b.names[0], &s, &k, body, MAX_KEYS)? {
            return Ok(Some(v));
        }
        // a runtime key into a constant domain keeps the function's own bounds
        if matches!(s, V::C(_)) && !matches!(k, V::C(_)) {
            return Ok(None);
        }
        let inside = self.mem(cx, &k, &s)?;
        let e2 = bind(fenv, &b.names[0], Bind::Val(k));
        let v = self.ev_reached(cx, &e2, &inside, true, body)?;
        match (v, &inside) {
            (Some(v), V::C(CV::Bool(true))) => Ok(Some(v)),
            (Some(v), V::B(c)) => {
                self.check(cx, c.clone(), Kind::Error);
                Ok(Some(v))
            }
            _ => Err(crate::cv::eval_error(format!(
                "applying a function outside its domain {s:?}, or where its value fails"
            ))),
        }
    }

    /// Whether set expression `s` is an interval `a..b`, possibly named through definitions
    /// without parameters, which TLC keeps as the domain of a function built on it
    fn interval_set(&self, env: &Env<'a>, s: &'a Ast) -> bool {
        /// The most names followed
        const MAX_NAMES: usize = 32;
        let (mut s, mut env) = (s, env.clone());
        for _ in 0..MAX_NAMES {
            let Ast::Ident(n) = s else {
                return matches!(s, Ast::Bin("..", ..));
            };
            (s, env) = match (lookup(&env, n), self.op_named(&env, n)) {
                (Some(Bind::Lazy(x, e)), _) => (*x, e.clone()),
                (_, Some(Bind::Op([], _, body, e))) => (body, e),
                _ => return false,
            };
        }
        false
    }

    /// `fv[a1, ...]`, the arguments as one key, or a tuple of them
    fn apply_args(&self, cx: &mut Cx, env: &Env<'a>, fv: &V, args: &'a [Ast]) -> R<V> {
        let mut ks = Vec::new();
        for a in args {
            ks.push(self.ev(cx, env, a)?);
        }
        let k = if ks.len() == 1 {
            ks.pop().unwrap()
        } else {
            norm(V::Tup(ks))
        };
        self.apply(cx, fv, &k)
    }

    /// Whether staging into `probe`, a copy of `cx`, added a check `cx` lacks, which would
    /// stop or prune the run at a key TLC never evaluates
    fn adds_checks(cx: &Cx, probe: &Cx) -> bool {
        cx.checks != probe.checks
    }

    /// `[x \in S |-> e][k]` as TLC evaluates it, at k alone, taken apart by each constant a
    /// runtime k may be: e is evaluated with x that constant under the test that k is it and
    /// it is in S, so x keeps its own bounds and an error in e is TLC's only there. None when
    /// k is a constant or may be more than `max` values
    #[allow(clippy::too_many_arguments)]
    fn apply_cons(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        name: &str,
        s: &V,
        k: &V,
        body: &'a Ast,
        max: usize,
    ) -> R<Option<V>> {
        if matches!(k, V::C(_)) {
            return Ok(None);
        }
        let Some(ks) = possible(self, k).filter(|ks| ks.len() <= max) else {
            return Ok(None);
        };
        let mut inside = V::C(CV::Bool(false));
        let mut picked = Vec::new();
        for c in ks {
            let at = self.eq(cx, k, &V::C(c.clone()))?;
            if matches!(at, V::C(CV::Bool(false))) {
                continue;
            }
            let held = self.mem(cx, &V::C(c.clone()), s)?;
            let g = self.and(cx, at, held)?;
            if matches!(g, V::C(CV::Bool(false))) {
                continue;
            }
            inside = self.or(cx, inside, g.clone())?;
            let e2 = bind(env, name, Bind::Val(V::C(c)));
            if let Some(v) = self.ev_reached(cx, &e2, &g, true, body)? {
                picked.push((g, v));
            }
        }
        let outside = || {
            crate::cv::eval_error(format!(
                "applying a function outside its domain {s:?}, or where its value fails"
            ))
        };
        match &inside {
            V::C(CV::Bool(true)) => {}
            V::C(_) => return Err(outside()),
            c => self.check(cx, bv(c)?, Kind::Error),
        }
        let mut acc: Option<V> = None;
        for (g, v) in picked.into_iter().rev() {
            acc = Some(match acc {
                None => v,
                Some(rest) => self.select(cx, &g, v, rest)?,
            });
        }
        acc.map(Some).ok_or_else(outside)
    }

    /// ENABLED A in the current state: some branch of A has its guards hold
    fn enabled(&self, cx: &mut Cx, env: &Env<'a>, a: &'a Ast) -> R<V> {
        // the branch enumeration below starts from the current state, so `(ENABLED A)'`
        // would be decided on the wrong state
        if cx.primed {
            return Err("ENABLED under a prime".into());
        }
        if cx.init {
            return Err("ENABLED in Init".into());
        }
        // a state known only at run time in the second action of `A \\cdot B` is not
        // searched; one held as constants, as an ALIAS's is, is searched from those values
        let over = match &cx.over {
            Some(o) if o.values().all(is_const) => Some(o.clone()),
            Some(_) => return Err("ENABLED in the second action of \\cdot".into()),
            None => None,
        };
        let known_state = over.is_some();
        let base = Cx {
            stmts: Vec::new(),
            src: cx.src,
            over,
            cache: cx.cache.clone(),
            // a value that read a primed variable read the outer action's successor
            memo: cx
                .memo
                .iter()
                .filter(|(_, m)| !m.used_prime)
                .map(|(k, m)| (k.clone(), m.clone()))
                .collect(),
            conds: cx.conds.clone(),
            cursor: Some(self.loop_cursor()),
            witness: true,
            // substitution does not reach the primes of an ENABLED that M states
            fresh: self.inst_scope.get(&(a as *const Ast as usize)).cloned(),
            enabled_at: frames_made(),
            ..Default::default()
        };
        let brs = self.enumerate(a, env, base)?;
        let mut seen: std::collections::HashSet<Stmt> = cx.stmts.iter().cloned().collect();
        // TLC searches A only where the IF and CASE conditions around the ENABLED hold
        let mut reach = V::C(CV::Bool(true));
        for c in cx.conds.clone() {
            reach = self.and(cx, reach, V::B(format!("({c})")))?;
        }
        let mut acc = V::C(CV::Bool(false));
        for group in witness_groups(brs) {
            let open = self.not(cx, acc.clone())?;
            let open = self.and(cx, reach.clone(), open)?;
            // the branches over a runtime domain walk it in a loop of their own, which holds
            // their statements
            if group.iter().any(|b| !b.family.is_empty()) {
                let (found, checks) = self.witness_loop(cx, &group, &seen, &open)?;
                for (c, k) in checks {
                    self.push_check(cx, c, k);
                }
                acc = self.or(cx, acc, found)?;
                if matches!(acc, V::C(CV::Bool(true))) {
                    break;
                }
                continue;
            }
            let Some(b) = group.into_iter().next() else {
                continue;
            };
            for st in &b.stmts {
                if seen.insert(st.clone()) {
                    cx.stmts.push(st.clone());
                }
            }
            let mut g = V::C(CV::Bool(true));
            for c in b.pre.iter().chain(&b.post) {
                g = self.and(cx, g, V::B(c.clone()))?;
            }
            // over a state held as constants, a branch that fails wherever the search reaches
            // it is TLC's error here, which no check at run time is left to raise
            if known_state
                && let Some(m) = &b.failed
                && matches!(self.and(cx, g.clone(), open.clone())?, V::C(CV::Bool(true)))
            {
                return Err(crate::cv::eval_error(m.clone()));
            }
            for (c, k) in self.witness_checks(cx, &b, &g, &open)? {
                self.push_check(cx, c, k);
            }
            // a branch that only raises errors witnesses nothing
            if b.dead || b.failed.is_some() {
                continue;
            }
            acc = self.or(cx, acc, g)?;
            if matches!(acc, V::C(CV::Bool(true))) {
                break;
            }
        }
        Ok(acc)
    }

    /// The checks branch `b` of an action raises while TLC searches the action for a
    /// witness, as for `ENABLED`: `gd` is the branch's guards and `open` holds where no
    /// earlier branch witnessed the action, since TLC's search stops at the first. An error
    /// is raised where the guards evaluated before it hold, so a later false guard cannot
    /// hide it, and a branch that fails or cannot be encoded fails where all its guards hold.
    /// The successor is never built, so CONSTRAINT checks do not apply, and an Append cut
    /// short at a CONSTRAINT cap stops the run as an overflow where the guards before it hold
    pub fn witness_checks(&self, out: &mut Cx, b: &Cx, gd: &V, open: &V) -> R<Vec<(String, Kind)>> {
        let mut oks = Vec::new();
        for (ok, np, nq, _, k) in &b.err_at {
            if ok == "true" {
                continue;
            }
            let mut pg = V::C(CV::Bool(true));
            for c in b.pre[..*np].iter().chain(&b.post[..*nq]) {
                pg = self.and(out, pg, V::B(c.clone()))?;
            }
            let reached = bv(&self.and(out, pg, open.clone())?)?;
            oks.push((format!("!({reached}) || ({ok})"), k.stopping()));
        }
        let all = bv(&self.and(out, gd.clone(), open.clone())?)?;
        if b.failed.is_some() {
            oks.push((format!("!({all}) || (false)"), Kind::Error));
        }
        for (ok, k) in &b.checks {
            if matches!(k, Kind::Overflow(_)) && ok != "true" {
                oks.push((format!("!({all}) || ({ok})"), *k));
            }
        }
        Ok(oks)
    }

    /// `a \in s` read through the syntax of `s` where its value would be a runtime set that
    /// cannot be built: `SUBSET y` of a runtime `y` is a subset test, and a filter
    /// `{v \in T : P}`, written out or named by a definition without parameters, is
    /// `a \in T /\ P(a)`, which is how TLC tests membership in it, P unevaluated when `a`
    /// is not in T. None when `s` is none of these, or when its value can be built, so a set
    /// that stages as a value keeps that lowering
    fn mem_syntax(&self, cx: &mut Cx, env: &Env<'a>, a: &'a Ast, s: &'a Ast) -> R<Option<V>> {
        if !self.set_syntax(env, s) {
            return Ok(None);
        }
        let x = match self.probe_set(cx, env, a, s)? {
            Some(x) => x,
            None => return Ok(None),
        };
        self.mem_through(cx, env, &x, s)
    }

    /// The value of `a` when `s` has no value, so `a \in s` or `a \subseteq s` is read through
    /// the syntax of `s`, after evaluating what TLC evaluates to make `s` a value; None when
    /// `s` has a value
    fn probe_set(&self, cx: &mut Cx, env: &Env<'a>, a: &'a Ast, s: &'a Ast) -> R<Option<V>> {
        let mut probe = cx.clone();
        if self.ev(&mut probe, env, s).is_ok() {
            return Ok(None);
        }
        // TLC evaluates `a` first
        let x = self.ev(cx, env, a)?;
        self.ev_set_parts(cx, env, s)?;
        Ok(Some(x))
    }

    /// Evaluates what TLC evaluates to make `s`, a set `set_syntax` accepts, a value, though
    /// no element is tested: the sets it is built from, with their checks and errors, and a
    /// filter over a set TLC lists, which TLC builds then, predicate and all
    fn ev_set_parts(&self, cx: &mut Cx, env: &Env<'a>, s: &'a Ast) -> R<()> {
        let base = match s {
            Ast::Prefix("SUBSET", y) => &**y,
            Ast::SetFilter(b, _) if self.listed_by_tlc(env, &b.set) => {
                let mut built = cx.clone();
                match self.ev(&mut built, env, s) {
                    Ok(_) => {
                        *cx = built;
                        return Ok(());
                    }
                    // TLC's error building the filter, where it fails as TLC's evaluation does
                    Err(m)
                        if m.starts_with(crate::cv::EVAL_ERROR)
                            || crate::bundled::is_override_error(&m) =>
                    {
                        return Err(m);
                    }
                    // a filter the generator cannot build is still tested element by element
                    Err(_) => &b.set,
                }
            }
            Ast::SetFilter(b, _) => &b.set,
            // TLC makes `[D -> R]` from the values of D and R
            Ast::FuncSet(d, c) => {
                self.ev(cx, env, d)?;
                &**c
            }
            Ast::Ident(n) => {
                return match self.global_set_def(env, n) {
                    Some(body) => self.ev_set_parts(cx, &None, body),
                    None => Ok(()),
                };
            }
            _ => return Ok(()),
        };
        if self.set_syntax(env, base) {
            self.ev_set_parts(cx, env, base)
        } else {
            self.ev(cx, env, base).map(drop)
        }
    }

    /// Whether TLC builds a filter over `t` when it evaluates it: when `t` is a set it lists,
    /// such as an enumeration, an interval or what `\cup` or a set map gives. Over `SUBSET`, a
    /// set of functions, records or tuples, `Seq` or `Nat`, TLC keeps the predicate and tests
    /// it on the elements a membership asks about
    fn listed_by_tlc(&self, env: &Env<'a>, t: &'a Ast) -> bool {
        match t {
            Ast::Prefix("SUBSET", _) | Ast::FuncSet(..) | Ast::RecordSet(_) | Ast::Product(_) => {
                false
            }
            Ast::Apply(n, _) if n.strip_prefix(STANDARD).unwrap_or(n) == "Seq" => false,
            Ast::Ident(n)
                if matches!(
                    n.strip_prefix(STANDARD).unwrap_or(n),
                    "Nat" | "Int" | "Real" | "STRING"
                ) =>
            {
                false
            }
            Ast::SetFilter(b, _) => self.listed_by_tlc(env, &b.set),
            Ast::Ident(n) => match self.global_def(env, n) {
                Some(body) => self.listed_by_tlc(&None, body),
                None => true,
            },
            _ => true,
        }
    }

    /// Whether every element of `x` passes `inside`, tested as TLC tests a subset: in order,
    /// each only where it is a member of `x` and every earlier one passed, so an element past
    /// the first that fails is never tested. None when `inside` gives None
    fn all_inside(
        &self,
        cx: &mut Cx,
        x: &V,
        mut inside: impl FnMut(&mut Cx, &V) -> R<Option<V>>,
    ) -> R<Option<V>> {
        let mut acc = V::C(CV::Bool(true));
        for (e, g) in self.domain_of(cx, x)? {
            let reach = self.and(cx, acc.clone(), g.clone())?;
            let e = V::C(e);
            let tested = match &reach {
                V::C(CV::Bool(false)) => continue,
                V::B(cs) => {
                    let cs = cs.clone();
                    Self::under(cx, &cs, true, |cx| inside(cx, &e))
                }
                _ => inside(cx, &e),
            };
            let ok = match tested {
                Ok(Some(v)) => v,
                Ok(None) => return Ok(None),
                // TLC's error where the element is reached, and the test stops there
                Err(m) if m.starts_with(crate::cv::EVAL_ERROR) && matches!(reach, V::B(_)) => {
                    let ok = self.not(cx, reach)?;
                    self.check(cx, bv(&ok)?, Kind::Error);
                    V::C(CV::Bool(false))
                }
                Err(m) => return Err(m),
            };
            let ng = self.not(cx, g)?;
            let ok = self.or(cx, ng, ok)?;
            acc = self.and(cx, acc, ok)?;
        }
        Ok(Some(acc))
    }

    /// `a \subseteq s` for `s` that `set_syntax` accepts and that has no value, such as
    /// `{n \in Nat : n > 0}`: every element of `a` is in `s`, tested through its syntax as TLC
    /// tests it. None when `s` has a value
    fn subseteq_syntax(&self, cx: &mut Cx, env: &Env<'a>, a: &'a Ast, s: &'a Ast) -> R<Option<V>> {
        if !self.set_syntax(env, s) {
            return Ok(None);
        }
        let x = match self.probe_set(cx, env, a, s)? {
            Some(x) => x,
            None => return Ok(None),
        };
        self.all_inside(cx, &x, |cx, e| self.mem_through(cx, env, e, s))
    }

    /// Whether `s` is a set `mem_through` reads through
    fn set_syntax(&self, env: &Env<'a>, s: &'a Ast) -> bool {
        match s {
            Ast::Prefix("SUBSET", _) => true,
            Ast::SetFilter(b, _) => !b.tuple && b.names.len() == 1,
            // `[D -> {n \in Nat : P}]`: TLC keeps the codomain unlisted and tests each value
            Ast::FuncSet(_, c) => self.set_syntax(env, c),
            Ast::Ident(n) => self.global_set_def(env, n).is_some(),
            _ => false,
        }
    }

    /// The body of the definition `n` names when that is a module-level one without
    /// parameters, not shadowed, substituted or given a value by the cfg
    fn global_def(&self, env: &Env<'a>, n: &str) -> Option<&'a Ast> {
        if lookup(env, n).is_some() || self.subst.contains_key(n) || self.consts.contains_key(n) {
            return None;
        }
        let d = self.defs.get(n).filter(|d| d.params.is_empty())?;
        Some(&d.body)
    }

    /// `global_def`'s body when it is a set `mem_through` reads through
    fn global_set_def(&self, env: &Env<'a>, n: &str) -> Option<&'a Ast> {
        self.global_def(env, n)
            .filter(|b| self.set_syntax(&None, b))
    }

    /// x \in s, for `s` that `set_syntax` accepts, or None when its value is a constant
    fn mem_through(&self, cx: &mut Cx, env: &Env<'a>, x: &V, s: &'a Ast) -> R<Option<V>> {
        // the membership of `x` in `t`, through its syntax when that applies
        let mem_in = |cx: &mut Cx, env: &Env<'a>, x: &V, t: &'a Ast| -> R<V> {
            if self.set_syntax(env, t)
                && let Some(r) = self.mem_through(cx, env, x, t)?
            {
                return Ok(r);
            }
            let tv = self.ev(cx, env, t)?;
            self.mem(cx, x, &tv)
        };
        match s {
            Ast::Prefix("SUBSET", y) => {
                if self.set_syntax(env, y) {
                    // every element of x is in y
                    return self.all_inside(cx, x, |cx, e| mem_in(cx, env, e, y).map(Some));
                }
                // x \in SUBSET y is x \subseteq y, which needs no SUBSET of a runtime y
                let yv = self.ev(cx, env, y)?;
                if matches!(yv, V::C(_)) {
                    return Ok(None);
                }
                let r = self.set_op(cx, "\\", x.clone(), yv)?;
                Ok(Some(self.eq(cx, &r, &V::C(CV::Set(vec![])))?))
            }
            Ast::SetFilter(b, pred) => {
                let inside = mem_in(cx, env, x, &b.set)?;
                if matches!(inside, V::C(CV::Bool(false))) {
                    return Ok(Some(inside));
                }
                let e2 = bind(env, &b.names[0], Bind::Val(x.clone()));
                // P is TLC's to evaluate only where x is in T, its error a check there
                let p = self
                    .ev_reached(cx, &e2, &inside, true, pred)?
                    .unwrap_or(V::C(CV::Bool(false)));
                Ok(Some(self.and(cx, inside, p)?))
            }
            Ast::FuncSet(d, c) => self.mem_fn_set(cx, env, x, d, c, &mem_in).map(Some),
            Ast::Ident(n) => match self.global_set_def(env, n) {
                Some(body) => self.mem_through(cx, &None, x, body),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// `x \in [d -> c]` for a codomain `c` with no value, as TLC tests a function against a
    /// set of functions: its domain against `d`, then each of its values against `c` in domain
    /// order, testing none past the first outside, with `mem_in` testing one value
    fn mem_fn_set(
        &self,
        cx: &mut Cx,
        env: &Env<'a>,
        x: &V,
        d: &'a Ast,
        c: &'a Ast,
        mem_in: &dyn Fn(&mut Cx, &Env<'a>, &V, &'a Ast) -> R<V>,
    ) -> R<V> {
        let V::C(d) = self.ev(cx, env, d)? else {
            return Err(format!(
                "membership in a function set over a runtime domain whose codomain {c:?} is not listed"
            ));
        };
        let g = match graph(x) {
            Some(g) => g,
            None if let V::C(c) = x => return c.outside_fn_set().map(|b| V::C(CV::Bool(b))),
            None => {
                return Err(format!(
                    "membership of a runtime value {x:?} in a function set whose codomain {c:?} is not listed"
                ));
            }
        };
        let dom = CV::set(g.iter().map(|(k, _)| k.clone()).collect());
        if !crate::cv::set_eq(&dom, &d)? {
            return Ok(V::C(CV::Bool(false)));
        }
        let mut g = g;
        g.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut acc = V::C(CV::Bool(true));
        for (_, v) in g {
            if matches!(acc, V::C(CV::Bool(false))) {
                break;
            }
            let reached = acc.clone();
            let inside = self.test_reached(cx, &reached, |cx| mem_in(cx, env, &v, c))?;
            acc = self.and(cx, acc, inside)?;
        }
        Ok(acc)
    }

    pub fn bind_let(&self, env: &Env<'a>, defs: &'a [Rc<Def>]) -> Env<'a> {
        let mut env2 = env.clone();
        for d in defs {
            let b = if d.params.is_empty() {
                Bind::Lazy(&d.body, env2.clone())
            } else {
                Bind::Op(&d.params, Some(&d.op_arity), &d.body, env2.clone())
            };
            env2 = bind(&env2, &d.name, b);
        }
        env2
    }

    /// A set from a per-element condition over the elements of `s`
    fn set_from_bits(&self, cx: &mut Cx, s: &V, picked: Vec<(CV, V)>) -> R<V> {
        if picked.iter().all(|(_, g)| is_const(g)) {
            return Ok(V::C(CV::set(
                picked
                    .into_iter()
                    .filter(|(_, g)| matches!(g, V::C(CV::Bool(true))))
                    .map(|(x, _)| x)
                    .collect(),
            )));
        }
        let list: Vec<CV> = match s {
            V::Set(u, _) => u.list.clone(),
            V::C(c) => c.elems()?,
            // a set of runtime elements was ranged over as the constants they can be, each
            // listed once, so those are the universe
            _ => {
                let mut l: Vec<CV> = picked.iter().map(|(x, _)| x.clone()).collect();
                l.sort();
                l.dedup();
                l
            }
        };
        let u = Rc::new(Univ::new(list));
        let mut bits = vec![V::C(CV::Bool(false)); u.len()];
        for (x, g) in picked {
            bits[u.idx[&x]] = g;
        }
        self.bits_to_set(cx, u, bits)
    }

    /// Records that the runtime bitset `s` holds at most `most` members, for `card`
    fn bound_card(&self, s: &V, most: i64) {
        let V::Set(u, ws) = s else { return };
        if (most as usize) < u.len() {
            let mut cb = self.card_bounds.borrow_mut();
            let b = cb.entry(set_key(ws)).or_insert(most);
            *b = (*b).min(most);
        }
    }

    fn bits_to_set(&self, cx: &mut Cx, u: Rc<Univ>, bits: Vec<V>) -> R<V> {
        let mut ws = Vec::new();
        for w in 0..u.words() {
            let mut cm = 0u64;
            let mut may = 0u64;
            let mut terms = Vec::new();
            // bits copied from one source word at one offset, which move as one mask
            let mut moved: Vec<(String, i32, u64)> = Vec::new();
            for i in 0..64.min(u.len() - 64 * w) {
                let b = &bits[64 * w + i];
                match b {
                    V::C(CV::Bool(false)) => {}
                    V::C(CV::Bool(true)) => {
                        cm |= 1 << i;
                        may |= 1 << i;
                    }
                    V::B(c) => {
                        may |= 1 << i;
                        match self.bit_of(b) {
                            Some((src, j)) => {
                                let shift = i as i32 - j as i32;
                                match moved.iter_mut().find(|(s, d, _)| *s == src && *d == shift) {
                                    Some((_, _, m)) => *m |= 1 << j,
                                    None => moved.push((src, shift, 1 << j)),
                                }
                            }
                            None => terms.push(format!("(({c} as u64) << {i})")),
                        }
                    }
                    _ => unreachable!(),
                }
            }
            for (src, shift, m) in moved {
                terms.push(if m.count_ones() == 1 {
                    // a lone bit stays as the test it was, like any other boolean
                    let j = m.trailing_zeros() as i32;
                    format!("((({src} >> {j}) & 1) << {})", j + shift)
                } else if shift == 0 {
                    format!("({src} & {m:#x}u64)")
                } else if shift > 0 {
                    format!("(({src} & {m:#x}u64) << {shift})")
                } else {
                    format!("(({src} & {m:#x}u64) >> {})", -shift)
                });
            }
            if cm != 0 || terms.is_empty() {
                terms.push(format!("{cm:#x}u64"));
            }
            ws.push((
                if may == cm {
                    format!("{cm:#x}u64")
                } else {
                    self.t(cx, "u64", terms.join(" | "))
                },
                may,
            ));
        }
        Ok(V::Set(u, ws))
    }

    fn bin(&self, cx: &mut Cx, env: &Env<'a>, op: &str, a: &'a Ast, b: &'a Ast) -> R<V> {
        use V::C;
        // Bitwise's operators as TLC's Java overrides compute them, on 32-bit signed integers
        // (Bitwise.java And, Or, Xor); the generated code's sign-extended i64 operands give
        // the same bits
        if matches!(op, "^^" | "&" | "|") && self.natives.contains(op) {
            let x = self.ev(cx, env, a)?;
            let x = self.int_of(cx, x)?;
            let y = self.ev(cx, env, b)?;
            let y = self.int_of(cx, y)?;
            if let (C(CV::Int(p)), C(CV::Int(q))) = (&x, &y) {
                return Ok(C(CV::Int(match op {
                    "^^" => p ^ q,
                    "&" => p & q,
                    _ => p | q,
                })));
            }
            let (xs, ys) = (iv(&x)?, iv(&y)?);
            let hi = match (self.irange(&x), self.irange(&y)) {
                (Some((l1, h1)), Some((l2, h2))) if l1 >= 0 && l2 >= 0 => {
                    let m = h1.max(h2) as u64;
                    let all = if m == 0 {
                        0
                    } else {
                        (u64::MAX >> m.leading_zeros()) as i64
                    };
                    Some((0, if op == "&" { h1.min(h2) } else { all }))
                }
                // an operand read from the arena has no known range, nor does the result,
                // which a packed variable then widens to from what Next reaches
                (None, _) | (_, None) if self.interned() => None,
                _ => Some((i32::MIN as i64, i32::MAX as i64)),
            };
            let sym = match op {
                "^^" => "^",
                "&" => "&",
                _ => "|",
            };
            return Ok(self.ti(cx, format!("({xs}) {sym} ({ys})"), hi));
        }
        if matches!(op, "\\in" | "\\notin")
            && let Some(r) = self.mem_syntax(cx, env, a, b)?
        {
            return if op == "\\in" { Ok(r) } else { self.not(cx, r) };
        }
        // an integer in a constant interval is two comparisons, not a test against every
        // member, which a filter over many candidates would list again for each one
        if matches!(op, "\\in" | "\\notin")
            && let Ast::Bin("..", lo, hi) = b
        {
            // each bound is evaluated once, as TLC does, so what it prints is printed once
            let x = self.ev(cx, env, a)?;
            let lv = self.ev(cx, env, lo)?;
            let hv = self.ev(cx, env, hi)?;
            if matches!(x, C(CV::Int(_)) | V::I(_))
                && let (C(CV::Int(l)), C(CV::Int(h))) = (&lv, &hv)
            {
                let (l, h) = (*l, *h);
                // the test `mem` makes of a listed interval, without listing it
                let r = match &x {
                    C(CV::Int(i)) => C(CV::Bool(l <= *i && *i <= h)),
                    V::I(c) if l <= h => {
                        V::B(self.t(cx, "bool", format!("({c} >= {l}) & ({c} <= {h})")))
                    }
                    _ => C(CV::Bool(false)),
                };
                return if op == "\\in" { Ok(r) } else { self.not(cx, r) };
            }
            let y = self.range(cx, &lv, &hv)?;
            let r = self.mem(cx, &x, &y)?;
            return if op == "\\in" { Ok(r) } else { self.not(cx, r) };
        }
        if op == "\\subseteq"
            && let Some(r) = self.subseteq_syntax(cx, env, a, b)?
        {
            return Ok(r);
        }
        // short-circuit forms first: TLC evaluates `=>` lazily
        if op == "=>" {
            let x = self.ev(cx, env, a)?;
            if matches!(x, C(CV::Bool(false))) {
                return Ok(C(CV::Bool(true)));
            }
            let nx = self.not(cx, x.clone())?;
            let y = self.ev_reached(cx, env, &x, true, b)?;
            return self.or(cx, nx, y.unwrap_or(C(CV::Bool(true))));
        }
        let x = self.ev(cx, env, a)?;
        let y = self.ev(cx, env, b)?;
        match op {
            "=" => self.tlc_eq(cx, &x, &y),
            "#" | "/=" => {
                let e = self.tlc_eq(cx, &x, &y)?;
                self.not(cx, e)
            }
            "<=>" | "\\equiv" => self.eq(cx, &x, &y),
            "\\in" => self.mem(cx, &x, &y),
            "\\notin" => {
                let m = self.mem(cx, &x, &y)?;
                self.not(cx, m)
            }
            "+" | "-" | "*" | "\\div" | "%" | "^" | "<" | "<=" | "=<" | ">" | ">=" | "\\leq"
            | "\\geq" => self.arith(cx, op, x, y),
            ".." => self.range(cx, &x, &y),
            "\\cup" | "\\cap" | "\\" => self.set_op(cx, op, x, y),
            "\\subseteq" => self.subseteq(cx, &x, &y),
            "\\supseteq" => self.subseteq(cx, &y, &x),
            "\\subset" => {
                let sub = self.subseteq(cx, &x, &y)?;
                let same = self.eq(cx, &x, &y)?;
                let differ = self.not(cx, same)?;
                self.and(cx, sub, differ)
            }
            "\\o" => self.concat(cx, x, y),
            ":>" => match x {
                C(k) => Ok(norm(V::Fun(vec![(k, y)]))),
                k => self
                    .map_single(cx, &k, y)?
                    .ok_or_else(|| ":> with a runtime key of too many values".into()),
            },
            "@@" => {
                let (Some(g), Some(h)) = (graph(&x), graph(&y)) else {
                    return self
                        .map_merge(cx, &x, &y)?
                        .ok_or_else(|| "@@ of non-functions".into());
                };
                let keys = |kv: &[(CV, V)]| kv.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
                self.graph_merge_clash(cx, &keys(&g), &keys(&h))?;
                let mut kv = g;
                for (k, v) in h {
                    if !kv.iter().any(|(d, _)| *d == k) {
                        kv.push((k, v));
                    }
                }
                kv.sort_by(|a, b| a.0.cmp(&b.0));
                Ok(norm(V::Fun(kv)))
            }
            op if op == crate::act::CDOT && self.cdot => Err("\\cdot outside an action".into()),
            _ => Err(format!("unsupported operator {op}")),
        }
    }

    fn concat(&self, cx: &mut Cx, x: V, y: V) -> R<V> {
        if Self::any_h(&x, &y) {
            let (a, b) = (self.lift(cx, &x)?, self.lift(cx, &y)?);
            return Ok(V::H(self.h_call(cx, "u32", "concat", &format!("{a}, {b}"))));
        }
        if let V::E(u, c) = &x {
            return self.per_member(cx, u, c, |g, cx, m| g.concat(cx, V::C(m), y.clone()));
        }
        if let V::E(u, c) = &y {
            return self.per_member(cx, u, c, |g, cx, m| g.concat(cx, x.clone(), V::C(m)));
        }
        if matches!(x, V::Map { .. }) || matches!(y, V::Map { .. }) {
            return Err("\\o of a function whose domain varies".into());
        }
        if matches!(x, V::Seq(..)) || matches!(y, V::Seq(..)) {
            return self.seq_concat(cx, &x, &y);
        }
        // TLC joins two strings too, and interns the string it makes
        if let (V::C(CV::Str(a)), V::C(CV::Str(b))) = (&x, &y) {
            let s = format!("{a}{b}");
            if self.builtins.evaluates_once() {
                self.order.intern(&s);
            }
            return Ok(V::C(CV::Str(s)));
        }
        // a record or a function on another domain is no sequence: TLC's error
        let (Some(g), Some(h)) = (seq_graph(&x), seq_graph(&y)) else {
            return Err(crate::cv::eval_error(format!("\\o of {x:?} and {y:?}")));
        };
        Ok(norm(V::Tup(
            g.into_iter().chain(h).map(|(_, v)| v).collect(),
        )))
    }

    /// `f` of each member of the value `c` holds one of in `u`, chosen by which member it is;
    /// each member's checks hold only when the value is that member
    fn per_member(
        &self,
        cx: &mut Cx,
        u: &Univ,
        c: &str,
        mut f: impl FnMut(&Self, &mut Cx, CV) -> R<V>,
    ) -> R<V> {
        let mut acc: Option<V> = None;
        for (i, m) in u.list.iter().enumerate().rev() {
            let hit = self.t(cx, "bool", format!("{c} == {i}"));
            cx.conds.push(hit.clone());
            let v = f(self, cx, m.clone());
            cx.conds.pop();
            // a member TLC could not evaluate f on is its error, when the value is that member
            let v = match v {
                Err(m) if m.starts_with(crate::cv::EVAL_ERROR) => {
                    self.check(cx, format!("{c} != {i}"), Kind::Error);
                    continue;
                }
                v => v?,
            };
            acc = Some(match acc {
                None => v,
                Some(rest) => self.select(cx, &V::B(hit), v, rest)?,
            });
        }
        // an inferred universe Next has not widened yet holds no value, so neither does f's
        Ok(acc.unwrap_or_else(|| V::E(Rc::new(Univ::new(vec![])), "0u64".into())))
    }

    /// The interval `x..y` of two evaluated bounds
    fn range(&self, cx: &mut Cx, x: &V, y: &V) -> R<V> {
        use V::C;
        for v in [x, y] {
            if let C(c) = v
                && !matches!(c, CV::Int(_))
            {
                return Err(crate::cv::eval_error(format!(
                    "a range bound {c} is not an integer"
                )));
            }
        }
        if let (C(CV::Int(lo)), C(CV::Int(hi))) = (x, y) {
            return Ok(C(CV::set((*lo..=*hi).map(CV::Int).collect())));
        }
        self.runtime_range(cx, x, y)
    }

    /// a..b with a runtime bound: a bitset over every integer the bounds' ranges allow
    fn runtime_range(&self, cx: &mut Cx, a: &V, b: &V) -> R<V> {
        let (Some((alo, _)), Some((_, bhi))) = (self.irange(a), self.irange(b)) else {
            if self.interned() {
                let h = self.h_call(cx, "u32", "interval", &format!("{}, {}", iv(a)?, iv(b)?));
                return Ok(V::H(h));
            }
            return Err("a..b with runtime bounds whose ranges are unknown".into());
        };
        if alo > bhi {
            return Ok(V::C(CV::Set(vec![])));
        }
        if bhi - alo >= MAX_POSSIBLE as i64 && self.interned() {
            // too wide to unroll: the arena lists it, and a binder over it loops at run time
            let h = self.h_call(cx, "u32", "interval", &format!("{}, {}", iv(a)?, iv(b)?));
            return Ok(V::H(h));
        }
        if bhi - alo >= MAX_POSSIBLE as i64 {
            return Err(format!("a..b with runtime bounds spanning {alo}..{bhi}"));
        }
        let u = Rc::new(Univ::new((alo..=bhi).map(CV::Int).collect()));
        let mut bits = Vec::new();
        for k in alo..=bhi {
            let lo_ok = self.arith(cx, "<=", a.clone(), V::C(CV::Int(k)))?;
            let hi_ok = self.arith(cx, "<=", V::C(CV::Int(k)), b.clone())?;
            bits.push(self.and(cx, lo_ok, hi_ok)?);
        }
        let set = self.bits_to_set(cx, u, bits)?;
        if let (V::Set(_, ws), Some(starts)) = (&set, self.irange(a)) {
            self.intervals.borrow_mut().insert(set_key(ws), starts);
        }
        // `DOMAIN s` of a runtime sequence s is 1..Len(s), one set per length, where its
        // bitset alone would split a function set over it into every subset (`small_space`);
        // a word known at generation time is a literal, which other sets share
        let (V::Set(u, ws), Some((_, ahi)), Some((blo, _))) =
            (&set, self.irange(a), self.irange(b))
        else {
            return Ok(set);
        };
        if (ahi - alo + 1).saturating_mul(bhi - blo + 1) <= MAX_SPLIT as i64
            && ws.iter().all(|(c, may)| temp::is_temp(c) || *may == 0)
        {
            let mut space = Vec::new();
            for lo in alo..=ahi {
                for hi in blo..=bhi {
                    space.push(CV::set((lo..=hi).map(CV::Int).collect()));
                }
            }
            let CV::Set(space) = CV::set(space) else {
                unreachable!()
            };
            let key = (u.list.clone(), ws.iter().map(|(c, _)| c.clone()).collect());
            self.range_spaces.borrow_mut().insert(key, Rc::new(space));
        }
        Ok(set)
    }

    /// What an UNCHANGED names: its variables, and each state function in it that is no
    /// variable, with its scope, which TLC compares as `e' = e` (Tool.java processUnchanged)
    ///
    /// With `fresh` (see `Cx::fresh`), a substituted variable of an instantiated module is a
    /// variable of its own
    pub fn unchanged_parts(
        &self,
        env: &Env<'a>,
        x: &'a Ast,
        fresh: &Fresh,
        vars: &mut Vec<String>,
        exprs: &mut Vec<(&'a Ast, Env<'a>)>,
    ) {
        match x {
            Ast::Ident(n) if self.vars.contains(n) => vars.push(n.clone()),
            Ast::Ident(n) => match lookup(env, n) {
                Some(Bind::Lazy(a, e)) => {
                    let e = e.clone();
                    self.unchanged_parts(&e, a, &self.narrowed(fresh, a), vars, exprs)
                }
                None if is_fresh(fresh, n) => vars.push(n.clone()),
                None if self
                    .defs
                    .get(n.as_str())
                    .is_some_and(|d| d.params.is_empty()) =>
                {
                    self.unchanged_parts(&None, &self.defs[n.as_str()].body, fresh, vars, exprs)
                }
                _ => exprs.push((x, env.clone())),
            },
            Ast::Tuple(xs) => xs
                .iter()
                .for_each(|x| self.unchanged_parts(env, x, fresh, vars, exprs)),
            // `P!__sub_v(k)`, a variable of a parameterized instance: what its substitution
            // names with the instance's arguments
            Ast::Apply(n, args)
                if !is_fresh(fresh, n)
                    && self.abstract_vars.contains(n)
                    && lookup(env, n).is_none() =>
            {
                match self.user_call(env, n, args) {
                    Ok(Some((body, e))) => {
                        self.unchanged_parts(&e, body, &self.narrowed(fresh, body), vars, exprs)
                    }
                    _ => exprs.push((x, env.clone())),
                }
            }
            _ => exprs.push((x, env.clone())),
        }
    }

    /// The value in the current state of a variable `unchanged_parts` lists
    pub fn read_old(&self, cx: &mut Cx, v: &str) -> R<V> {
        if self.vars.iter().any(|x| x == v) {
            self.read_var(cx, v)
        } else {
            // a substituted variable of an instantiated module: its substitution, unprimed
            self.ident(cx, &None, v)
        }
    }

    /// Whether state function `x` has the same value in the successor as in the current state
    pub fn same_after(&self, cx: &mut Cx, env: &Env<'a>, x: &'a Ast) -> R<V> {
        let was = cx.primed;
        cx.primed = true;
        let new = self.ev(cx, env, x);
        cx.primed = was;
        let new = new?;
        cx.used_prime = true;
        let old = self.ev(cx, env, x)?;
        self.eq(cx, &new, &old)
    }
}

/// The variables an `ENABLED` primes as its own (`Cx::fresh`), if any
pub type Fresh = Option<Rc<HashSet<String>>>;

/// Whether a staged value may be a Boolean: one that cannot, such as an integer, a set or a
/// record, is TLC's error where it expects one
pub fn may_be_bool(v: &V) -> bool {
    match v {
        V::C(c) => matches!(c, CV::Bool(_)),
        V::B(_) => true,
        V::E(u, _) => u.list.iter().any(|x| matches!(x, CV::Bool(_))),
        // an arena handle holds any value
        V::H(_) => true,
        _ => false,
    }
}

/// Whether enum code `c` is one of the member indices `ix`, as runs of consecutive indices
fn members(c: &str, ix: &[usize]) -> String {
    let mut ix = ix.to_vec();
    ix.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for i in ix {
        match runs.last_mut() {
            Some((_, hi)) if *hi + 1 == i => *hi = i,
            _ => runs.push((i, i)),
        }
    }
    runs.iter()
        .map(|&(lo, hi)| match hi - lo {
            0 => format!("({c} == {lo})"),
            _ => format!("({})", run_in(c, lo, hi)),
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Whether enum code `c` lies in `lo..=hi`, which holds at least two indices
fn run_in(c: &str, lo: usize, hi: usize) -> String {
    match lo {
        0 => format!("{c} <= {hi}"),
        _ => format!("({c} >= {lo}) & ({c} <= {hi})"),
    }
}

/// `key` with what a staging under `cx` reads differently from one elsewhere: primed
/// variables, and a fresh variable rather than the one its substitution names
fn ctx_key(cx: &Cx, key: String) -> String {
    match &cx.fresh {
        Some(f) => {
            let mut ns: Vec<&str> = f.iter().map(|n| n.as_str()).collect();
            ns.sort_unstable();
            format!("{key}/{}/{}", cx.primed as u8, ns.join(","))
        }
        None => format!("{key}/{}", cx.primed as u8),
    }
}

/// Whether `n` is one of the fresh variables `f`
pub fn is_fresh(f: &Fresh, n: &str) -> bool {
    f.as_ref().is_some_and(|s| s.contains(n))
}

impl Gen<'_> {
    /// The fresh variables `f` leaves for staging `at`, code an argument or operator closure
    /// carries from where it was written: an instance that encloses the `ENABLED` but not
    /// `at` substitutes into `at` before the `ENABLED` sees it, primes included
    pub fn narrowed(&self, f: &Fresh, at: &Ast) -> Fresh {
        let f = f.as_ref()?;
        let s = self.inst_scope.get(&(at as *const Ast as usize))?;
        if Rc::ptr_eq(f, s) || f.is_subset(s) {
            return Some(f.clone());
        }
        let both: HashSet<String> = f.intersection(s).cloned().collect();
        (!both.is_empty()).then(|| Rc::new(both))
    }

    /// Runs `k` with `cx.fresh` narrowed for `at` (see `narrowed`)
    fn scoped<T>(&self, cx: &mut Cx, at: &Ast, k: impl FnOnce(&mut Cx) -> T) -> T {
        if cx.fresh.is_none() {
            return k(cx);
        }
        let was = cx.fresh.clone();
        cx.fresh = self.narrowed(&was, at);
        let r = k(cx);
        cx.fresh = was;
        r
    }
}

/// Each node of a definition `fresh_sets` names, by address, with that definition's fresh
/// variables, so code keeps the scope it was written in wherever it is staged
pub fn instance_scopes(
    defs: &HashMap<String, &Def>,
    fresh_sets: &HashMap<String, Rc<HashSet<String>>>,
) -> HashMap<usize, Rc<HashSet<String>>> {
    fn walk(a: &Ast, set: &Rc<HashSet<String>>, out: &mut HashMap<usize, Rc<HashSet<String>>>) {
        out.insert(a as *const Ast as usize, set.clone());
        warpspec_syntax::lower::children(a)
            .into_iter()
            .for_each(|c| walk(c, set, out));
    }
    let mut out = HashMap::new();
    for (n, set) in fresh_sets {
        if let Some(d) = defs.get(n) {
            walk(&d.body, set, &mut out);
        }
    }
    out
}
