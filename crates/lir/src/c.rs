//! The C-family emitter: the IR as MSL for Metal or as CUDA C++ for NVRTC
//!
//! MSL and CUDA are C++ underneath, so they share this emitter and differ only in spellings:
//! type names, address-space qualifiers, how a constant and a function are
//! declared, literal suffixes. The output defines `successors`, `invariants_hold`,
//! `fingerprint` and `CHECK_DEADLOCK` over `State` for the backend's BFS kernels, which also
//! supply the prelude of `ws_*` helpers: metal/msl/prelude.metal for MSL, the CUDA backend's
//! prelude for CUDA. A module whose liveness atoms lowered also defines `live_state` and
//! `live_step`, which set atom bits in arrays of `LIVE_SW` and `LIVE_EW` words
//!
//! C++ leaves undefined or spells differently what Rust defines, so: signed `+ - *` and
//! negation wrap through helpers, a shift by an amount not known to be in range goes through
//! a helper that masks it, every binary expression is parenthesized (Rust ranks `&` above
//! `==`, C++ below), and an 8- or 16-bit result is cast back to its type, since C++ promotes
//! those operands to int. Labeled and expression blocks are hoisted into structured C/MSL
//! control flow (`do { ... } while (false);` plus an exit flag when an exit leaves a nested
//! loop or switch) with no lambdas, GNU statement expressions, or `goto`, so both CUDA/NVRTC
//! and Apple Metal MSL compile them identically

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

use crate::gpu::Blocker;
use crate::ir::{
    Arg, Arm, BinOp, Block, Const, ConstVal, Expr, ExprKind, Func, Int, Intrinsic, Label, Liveness,
    Module, Pass, Place, SinkCall, Stmt, Ty, UnOp,
};

type R<T> = Result<T, String>;

/// The language the emitter writes
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// Metal Shading Language, for metal/msl/bfs.metal; its 128-bit integers are the
    /// prelude's two-word `ws_u128` and `ws_i128`
    Msl,
    /// CUDA C++ for NVRTC; the same text compiles as host C++ under `WS_HOST`, where the
    /// prelude's `WS_FN` and `WS_CONST` drop the device qualifiers
    Cuda,
}

impl Dialect {
    /// The GPU backend that compiles this dialect
    pub fn backend(self) -> &'static str {
        match self {
            Dialect::Msl => "Metal",
            Dialect::Cuda => "CUDA",
        }
    }
}

/// The C++ dialects, which share this emitter
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cxx {
    Msl,
    Cuda,
}

impl Cxx {
    fn int(self, i: Int) -> R<&'static str> {
        Ok(match (self, i) {
            (Cxx::Msl, Int::I8) => "char",
            (Cxx::Msl, Int::I16) => "short",
            (Cxx::Msl, Int::I32) => "int",
            (Cxx::Msl, Int::I64) => "long",
            (Cxx::Msl, Int::U8) => "uchar",
            (Cxx::Msl, Int::U16) => "ushort",
            (Cxx::Msl, Int::U32) => "uint",
            (Cxx::Msl, Int::U64) => "ulong",
            (Cxx::Msl, Int::I128) => "ws_i128",
            (Cxx::Msl, Int::U128) => "ws_u128",
            (Cxx::Cuda, Int::I8) => "ws_i8",
            (Cxx::Cuda, Int::I16) => "ws_i16",
            (Cxx::Cuda, Int::I32) => "ws_i32",
            (Cxx::Cuda, Int::I64) => "ws_i64",
            (Cxx::Cuda, Int::I128) => "ws_i128",
            (Cxx::Cuda, Int::U8) => "ws_u8",
            (Cxx::Cuda, Int::U16) => "ws_u16",
            (Cxx::Cuda, Int::U32) => "ws_u32",
            (Cxx::Cuda, Int::U64) => "ws_u64",
            (Cxx::Cuda, Int::U128) => "ws_u128",
        })
    }

    /// The qualifier of a reference to a function's own memory
    fn thread(self) -> &'static str {
        match self {
            Cxx::Msl => "thread ",
            Cxx::Cuda => "",
        }
    }

    /// How a function is declared
    fn func(self) -> &'static str {
        match self {
            Cxx::Msl => "inline",
            Cxx::Cuda => "WS_FN",
        }
    }

    /// How a program-scope constant is declared
    fn constant(self) -> &'static str {
        match self {
            Cxx::Msl => "constant",
            Cxx::Cuda => "WS_CONST",
        }
    }

    fn array(self, elem: &str, n: u64) -> String {
        match self {
            Cxx::Msl => format!("array<{elem}, {n}>"),
            Cxx::Cuda => format!("ws_array<{elem}, {n}>"),
        }
    }

    /// An array value from its elements
    fn array_lit(self, ty: &str, parts: &[String]) -> String {
        match self {
            Cxx::Msl => format!("{ty}{{{}}}", parts.join(", ")),
            // ws_array is a struct around a C array
            Cxx::Cuda => format!("{ty}{{{{{}}}}}", parts.join(", ")),
        }
    }

    fn cast(self, ty: &str, code: &str) -> String {
        match self {
            Cxx::Msl => format!("{ty}({code})"),
            Cxx::Cuda => format!("(({ty})({code}))"),
        }
    }

    fn min_max(self, max: bool) -> &'static str {
        match (self, max) {
            (Cxx::Msl, false) => "min",
            (Cxx::Msl, true) => "max",
            (Cxx::Cuda, false) => "ws_min",
            (Cxx::Cuda, true) => "ws_max",
        }
    }

    /// `v` as a literal of type `i`, `v` in range (u128 above i128::MAX as its twin)
    fn lit(self, i: Int, v: i128) -> R<String> {
        let name = self.int(i)?;
        if !i.holds(v) && !(i == Int::U128 && v < 0) {
            return Err(format!("literal {v} is out of range for {i:?}"));
        }
        let (l, ul) = match self {
            Cxx::Msl => ("l", "ul"),
            Cxx::Cuda => ("ll", "ull"),
        };
        Ok(match i {
            Int::U64 => format!("{v}{ul}"),
            Int::U32 => format!("{v}u"),
            Int::U8 | Int::U16 => self.cast(name, &format!("{v}u")),
            // the most negative value has no positive literal to negate
            Int::I64 if v == i.min() => format!("(-9223372036854775807{l} - 1{l})"),
            Int::I64 => format!("{v}{l}"),
            Int::I32 if v == i.min() => "(-2147483647 - 1)".into(),
            Int::I32 => format!("{v}"),
            Int::I8 | Int::I16 => self.cast(name, &v.to_string()),
            // MSL's 128-bit integers are the prelude's structs, built from their halves
            Int::U128 | Int::I128 if self == Cxx::Msl => {
                let bits = v as u128;
                format!("{name}({}ul, {}ul)", bits as u64, (bits >> 64) as u64)
            }
            // C has no 128-bit literals: build one from its 64-bit halves
            Int::U128 | Int::I128 => {
                let bits = v as u128;
                let (hi, lo) = ((bits >> 64) as u64, bits as u64);
                let wide = if hi == 0 {
                    format!("((ws_u128){lo}{ul})")
                } else {
                    format!("((((ws_u128){hi}{ul}) << 64) | (ws_u128){lo}{ul})")
                };
                if i == Int::I128 {
                    format!("((ws_i128){wide})")
                } else {
                    wide
                }
            }
        })
    }
}

/// Emits `m` in dialect `d`, or gives the blocker for the construct it cannot write. Both
/// dialects hold the IR's 128-bit integers: CUDA C++ as `__int128` (NVRTC on Windows, which
/// cannot compile it, refuses such a model itself in warpspec_cuda), MSL as its prelude's
/// two-word structs
pub fn emit(m: &Module, d: Dialect) -> Result<String, Blocker> {
    let cxx = match d {
        Dialect::Msl => Cxx::Msl,
        Dialect::Cuda => Cxx::Cuda,
    };
    emit_text(m, cxx).map_err(|why| Blocker::construct(d.backend(), why))
}

/// The model's functions only the CPU runner calls, for its traces, its replay of Init, its
/// liveness pass under a VIEW and the second hash `--fp128` keys on, left out of the kernels
const CPU_TRACE_FNS: &[&str] = &[
    "fingerprint_hi",
    "fmix_hi",
    "fault",
    "live_step_fault",
    "live_init",
    "live_atom_fault",
    "live_tableau",
];

fn collect_calls_block<'a>(b: &'a Block, out: &mut Vec<&'a str>) {
    fn in_expr<'a>(e: &'a Expr, out: &mut Vec<&'a str>) {
        match &e.kind {
            ExprKind::Call { func, args, .. } => {
                out.push(func.as_str());
                for a in args {
                    match a {
                        Arg::Value(x) => in_expr(x, out),
                        Arg::Place(p) => in_place(p, out),
                    }
                }
            }
            ExprKind::Block { body, .. } => collect_calls_block(body, out),
            ExprKind::Unary(_, x)
            | ExprKind::Cast(x)
            | ExprKind::Field(x, _)
            | ExprKind::Fill(x)
            | ExprKind::Sink(SinkCall::Emit(x) | SinkCall::Pruned(x)) => in_expr(x, out),
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
                in_expr(a, out);
                in_expr(b, out);
            }
            ExprKind::Select(c, a, b) => {
                in_expr(c, out);
                in_expr(a, out);
                in_expr(b, out);
            }
            ExprKind::Intrinsic(_, xs)
            | ExprKind::Array(xs)
            | ExprKind::Tuple(xs)
            | ExprKind::Host(_, xs)
            | ExprKind::Arena(_, xs) => {
                for x in xs {
                    in_expr(x, out);
                }
            }
            _ => {}
        }
    }
    fn in_place<'a>(p: &'a Place, out: &mut Vec<&'a str>) {
        match p {
            Place::Local(_) => {}
            Place::Index(b, i) => {
                in_place(b, out);
                in_expr(i, out);
            }
            Place::Field(b, _) => in_place(b, out),
        }
    }
    for s in &b.stmts {
        match s {
            Stmt::Let { init: e, .. }
            | Stmt::Expr(e)
            | Stmt::Return(Some(e))
            | Stmt::Exit { value: Some(e), .. } => in_expr(e, out),
            Stmt::Assign { place, value } => {
                in_place(place, out);
                in_expr(value, out);
            }
            Stmt::LetRef { place, .. } => in_place(place, out),
            Stmt::If { cond, then, els } => {
                in_expr(cond, out);
                collect_calls_block(then, out);
                if let Some(els) = els {
                    collect_calls_block(els, out);
                }
            }
            Stmt::While { cond, body } => {
                in_expr(cond, out);
                collect_calls_block(body, out);
            }
            Stmt::Loop { body } | Stmt::Labeled { body, .. } | Stmt::Block(body) => {
                collect_calls_block(body, out);
            }
            Stmt::Switch { scrutinee, arms } => {
                in_expr(scrutinee, out);
                for a in arms {
                    collect_calls_block(&a.body, out);
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Return(None) | Stmt::Exit { value: None, .. } => {}
        }
    }
}

fn emit_text(m: &Module, d: Cxx) -> R<String> {
    let mut e = Emitter {
        d,
        tuples: Vec::new(),
    };
    let mut consts = String::new();
    for c in &m.consts {
        e.constant(c, &mut consts)
            .map_err(|err| format!("constant {}: {err}", c.name))?;
    }
    let mut protos = String::new();
    let mut fns = String::new();
    // Skip CPU-only trace/fault helpers unless an emitted GPU function actually calls them
    // (e.g. `live_state` delegating to `live_init`).
    let mut by_name: std::collections::HashMap<&str, &Func> = std::collections::HashMap::new();
    for f in m.all_funcs() {
        by_name.insert(f.name.as_str(), f);
    }
    let mut reachable: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut stack: Vec<&Func> = m
        .all_funcs()
        .filter(|f| !CPU_TRACE_FNS.contains(&f.name.as_str()))
        .collect();
    for f in &stack {
        reachable.insert(f.name.as_str());
    }
    while let Some(cur) = stack.pop() {
        let mut called = Vec::new();
        collect_calls_block(&cur.body, &mut called);
        for callee in called {
            if let Some(&target) = by_name.get(callee)
                && reachable.insert(target.name.as_str())
            {
                stack.push(target);
            }
        }
    }
    let const_names: std::collections::HashSet<&str> =
        m.consts.iter().map(|c| c.name.as_str()).collect();
    for f in m
        .all_funcs()
        .filter(|f| reachable.contains(f.name.as_str()))
    {
        if const_names.contains(f.name.as_str()) {
            return Err(format!(
                "function `{}` collides with a constant of the same name",
                f.name
            ));
        }
        let head = e.head(f).map_err(|err| format!("{}: {err}", f.name))?;
        writeln!(protos, "{head};").unwrap();
        let body = FnEmitter::new(&mut e, m, f)
            .run()
            .map_err(|err| format!("{}: {err}", f.name))?;
        write!(fns, "{head} {{\n{body}}}\n\n").unwrap();
    }
    entry_points(m)?;

    let mut out = String::from("// lowered from the generated Rust model by warpspec-lir\n\n");
    for i in 0..e.tuples.len() {
        let ts = e.tuples[i].clone();
        write!(out, "struct ws_tup{i} {{").unwrap();
        for (j, t) in ts.iter().enumerate() {
            write!(out, " {} f{j};", e.ty(t)?).unwrap();
        }
        out.push_str(" };\n");
    }
    out.push_str(&consts);
    out.push('\n');
    out.push_str(&protos);
    out.push('\n');
    out.push_str(&fns);
    let (t, k, f) = (d.thread(), d.constant(), d.func());
    let (u32_, u64_) = (d.int(Int::U32)?, d.int(Int::U64)?);
    writeln!(out, "{k} bool CHECK_DEADLOCK = {};", m.meta.check_deadlock).unwrap();
    // how the kernels' sinks read a code `sink.pruned` takes, 0 for a model with no such code
    writeln!(
        out,
        "{k} {u32_} PRUNED_PROPERTY = {}u;\n{k} {u32_} PRUNED_TRUNCATED = {}u;",
        m.meta.pruned_property, m.meta.pruned_truncated
    )
    .unwrap();
    writeln!(
        out,
        "template <typename S> {f} {u32_} successors({t}const State& s, {t}S& sink) {{ return m_successors(s, sink); }}"
    )
    .unwrap();
    writeln!(
        out,
        "{f} {u32_} invariants_hold({t}const State& s) {{ return m_invariants_hold(s); }}"
    )
    .unwrap();
    writeln!(
        out,
        "{f} {u64_} fingerprint({t}const State& s) {{ return m_fingerprint(s); }}"
    )
    .unwrap();
    if let Liveness::Lowered(l) = &m.live {
        let (sw, ew) = (l.state_words(), l.step_words());
        let u64_ = d.int(Int::U64)?;
        let (sa, ea) = (d.array(u64_, sw), d.array(u64_, ew));
        writeln!(out, "{k} {u32_} LIVE_SW = {sw};").unwrap();
        writeln!(out, "{k} {u32_} LIVE_EW = {ew};").unwrap();
        writeln!(
            out,
            "{f} {u32_} live_state({t}const State& s, bool init, {t}{sa}& out) {{ return m_live_state(s, init, out); }}"
        )
        .unwrap();
        writeln!(
            out,
            "{f} {u32_} live_step({t}const State& s, {t}const State& t, bool real, {t}{ea}& out) {{ return m_live_step(s, t, real, out); }}"
        )
        .unwrap();
        if m.meta.view && !m.meta.symmetry && !m.meta.pruned_checks {
            let live = l.meta()?;
            if live.actions_only() {
                writeln!(
                    out,
                    "{f} bool ws_actions_ok({t}const State& s, {t}const State& t) {{"
                )
                .unwrap();
                writeln!(out, "    {ea} bits = {{}};").unwrap();
                writeln!(
                    out,
                    "    if (live_step(s, t, true, bits) != 0u) return false;"
                )
                .unwrap();
                for (_, at) in live.action {
                    let mask = d.lit(Int::U64, 1i128 << (at % 64))?;
                    writeln!(
                        out,
                        "    if ((bits[{}] & {mask}) == 0) return false;",
                        at / 64
                    )
                    .unwrap();
                }
                writeln!(out, "    return true;\n}}").unwrap();
            }
        }
    }
    Ok(out)
}

/// Checks that the functions the kernels call have the signatures the wrappers assume
pub(crate) fn entry_points(m: &Module) -> R<()> {
    let state = Ty::Array(Box::new(Ty::Int(Int::U64)), m.meta.words);
    for (name, sink, ret) in [
        ("successors", true, Int::U32),
        ("invariants_hold", false, Int::U32),
        ("fingerprint", false, Int::U64),
    ] {
        let f = m
            .funcs
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("the model has no {name}"))?;
        let ok = f.sink == sink
            && f.ret == Ty::Int(ret)
            && matches!(f.params.as_slice(), [p] if p.pass == Pass::Ref
                && f.locals[p.local.0 as usize].ty == state);
        if !ok {
            return Err(format!("{name}: not the signature the kernels call"));
        }
    }
    if let Liveness::Lowered(l) = &m.live {
        let words = |n: u64| Ty::Array(Box::new(Ty::Int(Int::U64)), n);
        for (name, args) in [
            (
                "live_state",
                vec![
                    (Pass::Ref, state.clone()),
                    (Pass::Value, Ty::Bool),
                    (Pass::RefMut, words(l.state_words())),
                ],
            ),
            (
                "live_step",
                vec![
                    (Pass::Ref, state.clone()),
                    (Pass::Ref, state.clone()),
                    (Pass::Value, Ty::Bool),
                    (Pass::RefMut, words(l.step_words())),
                ],
            ),
        ] {
            let f = l
                .funcs
                .iter()
                .find(|f| f.name == name)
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
    }
    if let Some(c) = m.consts.iter().find(|c| c.name == "CHECK_DEADLOCK")
        && c.value != ConstVal::Bool(m.meta.check_deadlock)
    {
        return Err("CHECK_DEADLOCK constant disagrees with meta.check_deadlock".into());
    }
    Ok(())
}

struct Emitter {
    d: Cxx,
    /// The tuple types met so far, each one's own fields before it
    tuples: Vec<Vec<Ty>>,
}

impl Emitter {
    fn ty(&mut self, t: &Ty) -> R<String> {
        Ok(match t {
            Ty::Bool => "bool".into(),
            Ty::Int(i) => self.d.int(*i)?.into(),
            Ty::Array(e, n) => {
                let e = self.ty(e)?;
                self.d.array(&e, *n)
            }
            Ty::Tuple(ts) => {
                // a field's own tuple type is declared before the tuple
                for t in ts {
                    self.ty(t)?;
                }
                let i = match self.tuples.iter().position(|x| x == ts) {
                    Some(i) => i,
                    None => {
                        self.tuples.push(ts.clone());
                        self.tuples.len() - 1
                    }
                };
                format!("ws_tup{i}")
            }
            Ty::Unit => "void".into(),
        })
    }

    fn constant(&mut self, c: &Const, out: &mut String) -> R<()> {
        let k = self.d.constant();
        let name = &c.name;
        match &c.ty {
            Ty::Int(_) | Ty::Bool => {
                let t = self.ty(&c.ty)?;
                let v = self.const_init(&c.value, &c.ty)?;
                writeln!(out, "{k} {t} m_{name} = {v};").unwrap();
            }
            Ty::Array(..) => {
                // a C array, indexed like the Rust one
                let mut dims = String::new();
                let mut t = &c.ty;
                while let Ty::Array(e, n) = t {
                    write!(dims, "[{n}]").unwrap();
                    t = e;
                }
                let elem = self.ty(t)?;
                let init = self.const_init(&c.value, &c.ty)?;
                writeln!(out, "{k} {elem} m_{name}{dims} = {init};").unwrap();
            }
            other => return Err(format!("unsupported type {other:?}")),
        }
        Ok(())
    }

    /// The brace initializer of a constant of type `t`
    fn const_init(&mut self, v: &ConstVal, t: &Ty) -> R<String> {
        Ok(match (v, t) {
            (ConstVal::Int(v), Ty::Int(i)) => self.d.lit(*i, *v)?,
            (ConstVal::Bool(b), Ty::Bool) => b.to_string(),
            (ConstVal::Array(vs), Ty::Array(e, _)) => {
                let parts = vs
                    .iter()
                    .map(|v| self.const_init(v, e))
                    .collect::<R<Vec<_>>>()?;
                format!("{{{}}}", parts.join(", "))
            }
            (ConstVal::Tuple(vs), Ty::Tuple(ts)) => {
                self.ty(t)?;
                let parts = vs
                    .iter()
                    .zip(ts)
                    .map(|(v, t)| self.const_init(v, t))
                    .collect::<R<Vec<_>>>()?;
                format!("{{{}}}", parts.join(", "))
            }
            _ => return Err(format!("a constant value that is not a {t:?}")),
        })
    }

    fn head(&mut self, f: &Func) -> R<String> {
        let th = self.d.thread();
        let mut ps = Vec::new();
        for p in &f.params {
            let l = &f.locals[p.local.0 as usize];
            let t = self.ty(&l.ty)?;
            ps.push(match p.pass {
                Pass::Value => format!("{t} {}", l.name),
                Pass::Ref => format!("{th}const {t}& {}", l.name),
                Pass::RefMut => format!("{th}{t}& {}", l.name),
            });
        }
        if f.sink {
            ps.push(format!("{th}S& {SINK}"));
        }
        let tmpl = if f.sink { "template <typename S> " } else { "" };
        Ok(format!(
            "{tmpl}{} {} m_{}({})",
            self.d.func(),
            self.ty(&f.ret)?,
            f.name,
            ps.join(", ")
        ))
    }
}

/// The name of a function's sink parameter
const SINK: &str = "ws_sink";

/// Target of a labeled block on [`FnEmitter::labels`].
#[derive(Clone)]
enum BlockResult {
    /// `Stmt::Labeled`: exits must carry no value (`Exit { value: None }`).
    Stmt,
    /// Unit-typed `ExprKind::Block`: exits may carry no value or a `Ty::Unit` expression.
    UnitExpr,
    /// Value-producing `ExprKind::Block`: exits must assign a value into this hoisted temp.
    Value(String),
}

/// Active labeled block context on [`FnEmitter::labels`].
struct LabelFrame {
    label: Label,
    /// Kind of labeled block and optional hoisted result variable (`ws_blk<n>`).
    result: BlockResult,
    /// Exit flag (`ws_ex<n>`) when an `Exit` targeting `label` occurs inside a nested loop
    /// or native C++ `switch` within this block.
    exit_flag: Option<String>,
    /// Enclosing C++ `break`-capturing constructs (`while`, `loop`, native `switch`) inside
    /// this labeled block.
    break_depth: usize,
    /// Enclosing loops (`while`, `loop`) inside this labeled block.
    loop_depth: usize,
}

/// Whether `e` contains any `ExprKind::Block` subexpression.
fn contains_block(e: &Expr) -> bool {
    e.any(&|x| matches!(x.kind, ExprKind::Block { .. }))
}

/// Whether `p` has any index subexpression containing an `ExprKind::Block`.
fn place_contains_block(p: &Place) -> bool {
    p.any(&|x| matches!(x.kind, ExprKind::Block { .. }))
}

/// Whether `a` contains any `ExprKind::Block`.
fn arg_contains_block(a: &Arg) -> bool {
    match a {
        Arg::Value(x) => contains_block(x),
        Arg::Place(p) => place_contains_block(p),
    }
}

/// Whether `e` is a side-effect-free constant expression whose value cannot change across
/// subsequent hoisted statements.
fn is_trivial(e: &Expr) -> bool {
    matches!(
        e.kind,
        ExprKind::Int(_) | ExprKind::Bool(_) | ExprKind::Const(_)
    )
}

/// Whether `b` contains a `Stmt::Exit` targeting `target` inside a nested loop or native C++
/// `switch` (not descending into inner labeled/expression blocks, which cannot be crossed).
fn has_nested_exit(target: Label, b: &Block, d: Cxx, in_break_scope: bool) -> bool {
    b.stmts
        .iter()
        .any(|s| stmt_has_nested_exit(target, s, d, in_break_scope))
}

fn stmt_has_nested_exit(target: Label, s: &Stmt, d: Cxx, in_break_scope: bool) -> bool {
    match s {
        Stmt::Exit { label, .. } => *label == target && in_break_scope,
        Stmt::If { then, els, .. } => {
            has_nested_exit(target, then, d, in_break_scope)
                || els
                    .as_ref()
                    .is_some_and(|e| has_nested_exit(target, e, d, in_break_scope))
        }
        Stmt::While { body, .. } | Stmt::Loop { body } => has_nested_exit(target, body, d, true),
        Stmt::Block(b) => has_nested_exit(target, b, d, in_break_scope),
        Stmt::Switch { scrutinee, arms } => {
            let is_wide = d == Cxx::Msl && scrutinee.ty.int().is_some_and(|i| i.bits() == 128);
            let inner = in_break_scope || !is_wide;
            arms.iter()
                .any(|a| has_nested_exit(target, &a.body, d, inner))
        }
        // Inner labeled/expression blocks own their own exits and cannot be crossed.
        Stmt::Labeled { .. }
        | Stmt::Let { .. }
        | Stmt::LetRef { .. }
        | Stmt::Assign { .. }
        | Stmt::Expr(_)
        | Stmt::Break
        | Stmt::Continue
        | Stmt::Return(_) => false,
    }
}

/// Whether `b` directly contains any `Stmt::Exit` targeting `target` (outside inner labeled blocks).
fn block_exits_label(target: Label, b: &Block) -> bool {
    b.stmts.iter().any(|s| stmt_exits_label(target, s))
}

fn stmt_exits_label(target: Label, s: &Stmt) -> bool {
    match s {
        Stmt::Exit { label, .. } => *label == target,
        Stmt::If { then, els, .. } => {
            block_exits_label(target, then)
                || els.as_ref().is_some_and(|e| block_exits_label(target, e))
        }
        Stmt::While { body, .. } | Stmt::Loop { body } | Stmt::Block(body) => {
            block_exits_label(target, body)
        }
        Stmt::Switch { arms, .. } => arms.iter().any(|a| block_exits_label(target, &a.body)),
        Stmt::Labeled { .. }
        | Stmt::Let { .. }
        | Stmt::LetRef { .. }
        | Stmt::Assign { .. }
        | Stmt::Expr(_)
        | Stmt::Break
        | Stmt::Continue
        | Stmt::Return(_) => false,
    }
}

/// Emits one function's body
struct FnEmitter<'a> {
    e: &'a mut Emitter,
    m: &'a Module,
    f: &'a Func,
    /// Each reference local's root, the local it names through references to references
    aliases: HashMap<u32, u32>,
    d: Cxx,
    out: String,
    ind: usize,
    /// Active labeled blocks, innermost last.
    labels: Vec<LabelFrame>,
    /// Counter for unique hoisted temporary and exit-flag names.
    tmp: u32,
}

impl<'a> FnEmitter<'a> {
    fn new(e: &'a mut Emitter, m: &'a Module, f: &'a Func) -> Self {
        let d = e.d;
        FnEmitter {
            e,
            m,
            f,
            aliases: aliases(f),
            d,
            out: String::new(),
            ind: 1,
            labels: Vec::new(),
            tmp: 0,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.tmp;
        self.tmp += 1;
        format!("{prefix}{id}")
    }

    fn run(mut self) -> R<String> {
        self.block(&self.f.body)?;
        Ok(self.out)
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.ind {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn name(&self, l: crate::ir::Local) -> R<&'a str> {
        self.f
            .locals
            .get(l.0 as usize)
            .map(|d| d.name.as_str())
            .ok_or_else(|| format!("unknown local {}", l.0))
    }

    fn local_ty(&self, l: crate::ir::Local) -> R<&'a Ty> {
        self.f
            .locals
            .get(l.0 as usize)
            .map(|d| &d.ty)
            .ok_or_else(|| format!("unknown local {}", l.0))
    }

    fn block(&mut self, b: &Block) -> R<()> {
        b.stmts.iter().try_for_each(|s| self.stmt(s))
    }

    fn nested(&mut self, open: &str, b: &Block, close: &str) -> R<()> {
        self.line(open);
        self.ind += 1;
        self.block(b)?;
        self.ind -= 1;
        self.line(close);
        Ok(())
    }

    /// Emits a labeled block (statement or expression block) as structured `do { ... } while (false);`
    /// control flow, introducing a `bool` exit flag when an exit originates inside a nested loop
    /// or native `switch`.
    fn labeled_block(&mut self, label: Label, result: BlockResult, body: &Block) -> R<()> {
        let exit_flag = if has_nested_exit(label, body, self.d, false) {
            let flag = self.fresh("ws_ex");
            self.line(&format!("bool {flag} = false;"));
            Some(flag)
        } else {
            None
        };
        self.labels.push(LabelFrame {
            label,
            result,
            exit_flag,
            break_depth: 0,
            loop_depth: 0,
        });
        let res = self.nested("do {", body, "} while (false);");
        self.labels.pop();
        res
    }

    /// If inside a labeled block with an exit flag and `body_exits` is true, propagates the
    /// exit out of the enclosing loop or `do { ... } while (false);` block.
    fn maybe_propagate_exit(&mut self, body_exits: bool) {
        if body_exits && let Some(flag) = self.labels.last().and_then(|f| f.exit_flag.clone()) {
            self.line(&format!("if ({flag}) {{ break; }}"));
        }
    }

    /// Evaluates a unit-typed expression statement without producing a `(void)(...)` wrapper.
    fn unit_expr_stmt(&mut self, e: &Expr) -> R<()> {
        match &e.kind {
            ExprKind::Block { label, body } => {
                self.labeled_block(*label, BlockResult::UnitExpr, body)
            }
            ExprKind::Select(c, x, y) if contains_block(x) || contains_block(y) => {
                let cc = self.expr(c)?;
                self.line(&format!("if ({cc}) {{"));
                self.ind += 1;
                self.unit_expr_stmt(x)?;
                self.ind -= 1;
                self.line("} else {");
                self.ind += 1;
                self.unit_expr_stmt(y)?;
                self.ind -= 1;
                self.line("}");
                Ok(())
            }
            ExprKind::Call { .. } | ExprKind::Sink(_) => {
                let c = self.expr(e)?;
                self.line(&format!("{c};"));
                Ok(())
            }
            ExprKind::Tuple(parts) if parts.is_empty() => Ok(()),
            _ => {
                let c = self.expr(e)?;
                self.line(&format!("(void)({c});"));
                Ok(())
            }
        }
    }

    fn stmt(&mut self, s: &Stmt) -> R<()> {
        match s {
            Stmt::Let { local, init } => {
                let t = self.e.ty(self.local_ty(*local)?)?;
                let v = self.expr(init)?;
                let n = self.name(*local)?;
                self.line(&format!("{t} {n} = {v};"));
            }
            Stmt::LetRef {
                local,
                place,
                mutable,
            } => {
                let t = self.e.ty(self.local_ty(*local)?)?;
                let p = self.place(place)?;
                let n = self.name(*local)?;
                let q = if *mutable { "" } else { "const " };
                self.line(&format!("{}{q}{t}& {n} = {p};", self.d.thread()));
            }
            Stmt::Assign { place, value } => {
                if value.has_call() || place.any(&Expr::has_call) {
                    let mut at = Touch::default();
                    at.indices(self.m, place);
                    self.ordered(&[Touch::of(self.m, value), at])?;
                }
                // Rust evaluates the RHS before the LHS place indices.
                let mut v = self.expr(value)?;
                if place_contains_block(place) && !is_trivial(value) {
                    let t = self.e.ty(&value.ty)?;
                    let tmp = self.fresh("ws_val");
                    self.line(&format!("{t} {tmp} = {v};"));
                    v = tmp;
                }
                let p = self.place(place)?;
                self.line(&format!("{p} = {v};"));
            }
            Stmt::Expr(e) => {
                if e.ty == Ty::Unit {
                    self.unit_expr_stmt(e)?;
                } else {
                    let c = self.expr(e)?;
                    if matches!(e.kind, ExprKind::Call { .. } | ExprKind::Sink(_)) {
                        self.line(&format!("{c};"));
                    } else {
                        self.line(&format!("(void)({c});"));
                    }
                }
            }
            Stmt::If { cond, then, els } => {
                let c = self.expr(cond)?;
                match els {
                    None => self.nested(&format!("if ({c}) {{"), then, "}")?,
                    Some(els) => {
                        self.nested(&format!("if ({c}) {{"), then, "} else {")?;
                        self.ind += 1;
                        self.block(els)?;
                        self.ind -= 1;
                        self.line("}");
                    }
                }
            }
            Stmt::While { cond, body } => {
                let exits = self
                    .labels
                    .last()
                    .is_some_and(|f| block_exits_label(f.label, body));
                if contains_block(cond) {
                    self.line("while (true) {");
                    self.ind += 1;
                    let c = self.expr(cond)?;
                    self.line(&format!("if (!({c})) {{ break; }}"));
                    if let Some(f) = self.labels.last_mut() {
                        f.break_depth += 1;
                        f.loop_depth += 1;
                    }
                    let res = self.block(body);
                    if let Some(f) = self.labels.last_mut() {
                        f.break_depth -= 1;
                        f.loop_depth -= 1;
                    }
                    res?;
                    self.ind -= 1;
                    self.line("}");
                } else {
                    let c = self.expr(cond)?;
                    if let Some(f) = self.labels.last_mut() {
                        f.break_depth += 1;
                        f.loop_depth += 1;
                    }
                    let res = self.nested(&format!("while ({c}) {{"), body, "}");
                    if let Some(f) = self.labels.last_mut() {
                        f.break_depth -= 1;
                        f.loop_depth -= 1;
                    }
                    res?;
                }
                self.maybe_propagate_exit(exits);
            }
            Stmt::Loop { body } => {
                let exits = self
                    .labels
                    .last()
                    .is_some_and(|f| block_exits_label(f.label, body));
                if let Some(f) = self.labels.last_mut() {
                    f.break_depth += 1;
                    f.loop_depth += 1;
                }
                let res = self.nested("while (true) {", body, "}");
                if let Some(f) = self.labels.last_mut() {
                    f.break_depth -= 1;
                    f.loop_depth -= 1;
                }
                res?;
                self.maybe_propagate_exit(exits);
            }
            Stmt::Break => {
                if self.labels.last().is_some_and(|f| f.loop_depth == 0) {
                    return Err("a break or continue crosses a labeled block".into());
                }
                self.line("break;");
            }
            Stmt::Continue => {
                if self.labels.last().is_some_and(|f| f.loop_depth == 0) {
                    return Err("a break or continue crosses a labeled block".into());
                }
                self.line("continue;");
            }
            Stmt::Return(v) => {
                if !self.labels.is_empty() {
                    return Err("a return inside an expression block".into());
                }
                match v {
                    Some(v) if v.ty == Ty::Unit => {
                        self.unit_expr_stmt(v)?;
                        self.line("return;");
                    }
                    Some(v) => {
                        let c = self.expr(v)?;
                        self.line(&format!("return {c};"));
                    }
                    None => self.line("return;"),
                }
            }
            Stmt::Labeled { label, body } => {
                self.labeled_block(*label, BlockResult::Stmt, body)?;
            }
            Stmt::Exit { label, value } => {
                let (result, exit_flag, break_depth) = match self.labels.last() {
                    Some(f) if f.label == *label => {
                        (f.result.clone(), f.exit_flag.clone(), f.break_depth)
                    }
                    _ => return Err("an exit past the innermost labeled block".into()),
                };
                match (result, value) {
                    (BlockResult::Value(res), Some(v)) => {
                        let c = self.expr(v)?;
                        self.line(&format!("{res} = {c};"));
                    }
                    (BlockResult::Stmt, None) => {}
                    (BlockResult::UnitExpr, Some(v)) if v.ty == Ty::Unit => {
                        self.unit_expr_stmt(v)?;
                    }
                    (BlockResult::UnitExpr, Some(_)) => {
                        return Err("an exit with a non-unit value from a unit block".into());
                    }
                    (BlockResult::Value(_) | BlockResult::UnitExpr, None) => {
                        return Err("an exit without a value from a value block".into());
                    }
                    (BlockResult::Stmt, Some(_)) => {
                        return Err("an exit with a value from a statement block".into());
                    }
                }
                if let Some(flag) = exit_flag
                    && break_depth > 0
                {
                    self.line(&format!("{flag} = true;"));
                }
                self.line("break;");
            }
            Stmt::Block(b) => self.nested("{", b, "}")?,
            Stmt::Switch { scrutinee, arms } => {
                let it = scrutinee.ty.int().ok_or("switch on a non-integer")?;
                let c = self.expr(scrutinee)?;
                if self.d == Cxx::Msl && it.bits() == 128 {
                    return self.wide_switch(it, c, arms);
                }
                let exits = self
                    .labels
                    .last()
                    .is_some_and(|f| arms.iter().any(|a| block_exits_label(f.label, &a.body)));
                if let Some(f) = self.labels.last_mut() {
                    f.break_depth += 1;
                }
                let res = (|| -> R<()> {
                    self.line(&format!("switch ({c}) {{"));
                    for arm in arms {
                        for v in &arm.cases {
                            let l = self.d.lit(it, *v)?;
                            self.line(&format!("case {l}:"));
                        }
                        if arm.default {
                            self.line("default:");
                        }
                        self.ind += 1;
                        self.nested("{", &arm.body, "}")?;
                        self.ind -= 1;
                    }
                    self.line("}");
                    Ok(())
                })();
                if let Some(f) = self.labels.last_mut() {
                    f.break_depth -= 1;
                }
                res?;
                self.maybe_propagate_exit(exits);
            }
        }
        Ok(())
    }

    /// A switch on `c`, an MSL 128-bit struct, which C++ cannot switch on: an if chain over
    /// the value read once, the same since no arm falls through, with the default arm last
    fn wide_switch(&mut self, it: Int, c: String, arms: &[Arm]) -> R<()> {
        let t = self.d.int(it)?;
        let v = format!("ws_sw{}", self.ind);
        self.line("{");
        self.ind += 1;
        self.line(&format!("{t} {v} = {c};"));
        let mut open = "if";
        for arm in arms.iter().filter(|a| !a.default) {
            let tests = arm
                .cases
                .iter()
                .map(|k| Ok(format!("{v} == {}", self.d.lit(it, *k)?)))
                .collect::<R<Vec<_>>>()?;
            if tests.is_empty() {
                continue;
            }
            self.nested(
                &format!("{open} ({}) {{", tests.join(" || ")),
                &arm.body,
                "}",
            )?;
            open = "else if";
        }
        if let Some(arm) = arms.iter().find(|a| a.default) {
            if open == "if" {
                self.nested("{", &arm.body, "}")?;
            } else {
                self.nested("else {", &arm.body, "}")?;
            }
        }
        self.ind -= 1;
        self.line("}");
        Ok(())
    }

    /// Evaluates `e`, materializing it into a local temporary when `need_temp` is true and
    /// `e` is not a compile-time trivial constant, so subsequent hoisted block statements
    /// cannot observe or perturb earlier operands.
    fn expr_maybe_temp(&mut self, e: &Expr, need_temp: bool) -> R<String> {
        let val = self.expr(e)?;
        if need_temp && !is_trivial(e) {
            let t = self.e.ty(&e.ty)?;
            let tmp = self.fresh("ws_op");
            self.line(&format!("{t} {tmp} = {val};"));
            Ok(tmp)
        } else {
            Ok(val)
        }
    }

    /// Evaluates a slice of expressions left-to-right, materializing any expression before a
    /// later expression containing a hoisted block.
    fn expr_list(&mut self, xs: &[Expr]) -> R<Vec<String>> {
        let last_block = xs.iter().rposition(contains_block);
        let mut cs = Vec::with_capacity(xs.len());
        for (k, x) in xs.iter().enumerate() {
            let later_block = last_block.is_some_and(|last| k < last);
            cs.push(self.expr_maybe_temp(x, later_block)?);
        }
        Ok(cs)
    }

    fn place(&mut self, p: &Place) -> R<String> {
        self.place_with(p, false)
    }

    fn place_with(&mut self, p: &Place, materialize_indices: bool) -> R<String> {
        Ok(match p {
            Place::Local(l) => self.name(*l)?.to_string(),
            Place::Index(b, i) => {
                if i.has_call() || b.any(&Expr::has_call) {
                    let mut t = Touch::default();
                    t.indices(self.m, b);
                    self.ordered(&[t, Touch::of(self.m, i)])?;
                }
                let base = self.place_with(b, materialize_indices || contains_block(i))?;
                let idx = self.expr_maybe_temp(i, materialize_indices)?;
                format!("{base}[{idx}]")
            }
            Place::Field(b, j) => format!("{}.f{j}", self.place_with(b, materialize_indices)?),
        })
    }

    /// `code`, of integer type `i`, cast back to `i` when C++ would have promoted it
    fn narrow(&self, i: Option<Int>, code: String) -> R<String> {
        match i {
            Some(i) if i.bits() < 32 => Ok(self.d.cast(self.d.int(i)?, &code)),
            _ => Ok(code),
        }
    }

    /// A shift of `l` (type `i`) by `n`, masked to the width as Rust's release builds do
    fn shift(&mut self, right: bool, i: Int, l: &Expr, n: &Expr) -> R<String> {
        let lc = self.expr_maybe_temp(l, contains_block(n))?;
        let in_range = matches!(n.kind, ExprKind::Int(a) if (0..i128::from(i.bits())).contains(&a));
        // a constant amount in range shifts directly, except a signed value left, whose
        // overflow C++ leaves undefined
        if in_range && (right || !i.signed()) {
            let ExprKind::Int(a) = n.kind else {
                unreachable!("checked above")
            };
            let op = if right { ">>" } else { "<<" };
            return self.narrow(Some(i), format!("({lc} {op} {a})"));
        }
        let u32_ = self.d.int(Int::U32)?;
        let nc = self.expr(n)?;
        let mut amount = if n.ty == Ty::Int(Int::U32) {
            nc
        } else if self.d == Cxx::Msl && wide(&n.ty) {
            self.wide_cast(&n.ty, &Ty::Int(Int::U32), nc)?
        } else {
            self.d.cast(u32_, &nc)
        };
        if i.bits() < 32 {
            // the helpers take a promoted operand, so mask to the narrow width here
            amount = format!("({amount} & {}u)", i.bits() - 1);
        }
        let h = if right { "ws_shr" } else { "ws_shl" };
        self.narrow(Some(i), format!("{h}({lc}, {amount})"))
    }

    fn expr(&mut self, e: &Expr) -> R<String> {
        let int = e.ty.int();
        Ok(match &e.kind {
            ExprKind::Int(v) => self
                .d
                .lit(int.ok_or("an integer literal of no integer type")?, *v)?,
            ExprKind::Bool(b) => b.to_string(),
            ExprKind::Local(l) => self.name(*l)?.to_string(),
            // an array constant is a C array, so a whole one is copied out element by element
            ExprKind::Const(n) if e.ty.array().is_some() => {
                self.const_array(&format!("m_{n}"), &e.ty)?
            }
            ExprKind::Const(n) => format!("m_{n}"),
            ExprKind::Unary(op, x) => {
                let c = self.expr(x)?;
                match op {
                    UnOp::Not => format!("(!{c})"),
                    UnOp::BitNot => self.narrow(int, format!("(~{c})"))?,
                    UnOp::Neg => {
                        let i = int.ok_or("negation of a non-integer")?;
                        if !i.signed() {
                            let zero = self.d.lit(i, 0)?;
                            self.narrow(int, format!("({zero} - {c})"))?
                        } else if self.d == Cxx::Msl && i.bits() < 64 {
                            // MSL's prelude negates longs only
                            let long = self.d.cast("long", &c);
                            self.d.cast(self.d.int(i)?, &format!("ws_wneg({long})"))
                        } else {
                            // an 8- or 16-bit operand promotes to int, whose negation of
                            // MIN does not wrap back
                            self.narrow(int, format!("ws_wneg({c})"))?
                        }
                    }
                }
            }
            ExprKind::Binary(op, l, r) => self.binary(*op, l, r, e)?,
            ExprKind::Intrinsic(k, args) => self.intrinsic(*k, args, e)?,
            ExprKind::Cast(x) => {
                let c = self.expr(x)?;
                if x.ty == e.ty {
                    c
                } else if self.d == Cxx::Msl && (wide(&x.ty) || wide(&e.ty)) {
                    self.wide_cast(&x.ty, &e.ty, c)?
                } else {
                    let t = self.e.ty(&e.ty)?;
                    self.d.cast(&t, &c)
                }
            }
            ExprKind::Index(a, i) if e.ty.array().is_some() && const_rooted(a) => {
                // a row of an array constant is a C array too, copied out element by element,
                // which reads its indices once per element
                if a.has_call() || i.has_call() {
                    return Err("a call in the index of an array constant's row".into());
                }
                let c = format!("{}[{}]", self.indexed(a)?, self.expr(i)?);
                self.const_array(&c, &e.ty)?
            }
            ExprKind::Index(a, i) => {
                self.operands(&[a, i])?;
                let base = self.indexed_with(a, contains_block(i))?;
                format!("{base}[{}]", self.expr(i)?)
            }
            ExprKind::Field(b, j) => format!("{}.f{j}", self.expr(b)?),
            ExprKind::Call { func, args, sink } => {
                let calls = args.iter().any(|a| match a {
                    Arg::Value(x) => x.has_call(),
                    Arg::Place(p) => p.any(&Expr::has_call),
                });
                if calls {
                    let ts = args
                        .iter()
                        .map(|a| match a {
                            Arg::Value(x) => Touch::of(self.m, x),
                            Arg::Place(p) => {
                                let mut t = Touch::default();
                                t.place(self.m, p);
                                t
                            }
                        })
                        .collect::<Vec<_>>();
                    self.ordered(&ts)?;
                }
                let params = self
                    .m
                    .func(func)
                    .map(|f| f.params.as_slice())
                    .unwrap_or(&[]);
                let last_block = args.iter().rposition(arg_contains_block);
                let mut cs = Vec::new();
                for (k, a) in args.iter().enumerate() {
                    let later_block = last_block.is_some_and(|last| k < last);
                    let pass = params.get(k).map(|p| p.pass).unwrap_or(Pass::Value);
                    cs.push(match a {
                        // `Arg::Value` passed to `Pass::Ref` (`const T&`) must bind to a snapshot
                        // temporary rather than aliasing any lvalue (including `cond ? x : y`)
                        // if another argument mutates it.
                        Arg::Value(x) if pass == Pass::Ref => {
                            let ty = self.e.ty(&x.ty)?;
                            let val = self.expr_maybe_temp(x, later_block)?;
                            format!("{ty}({val})")
                        }
                        Arg::Value(x) => self.expr_maybe_temp(x, later_block)?,
                        Arg::Place(p) => self.place_with(p, later_block)?,
                    });
                }
                if *sink {
                    if !self.f.sink {
                        return Err(format!("{func}: a sink call from a function without one"));
                    }
                    cs.push(SINK.into());
                }
                format!("m_{func}({})", cs.join(", "))
            }
            // the generator refuses such a model with an InternedHandle blocker before lowering
            ExprKind::Arena(f, _) => {
                return Err(format!(
                    "gm::{} calls the model's interned-value arena, which only the CPU keeps",
                    f.name()
                ));
            }
            // the generator refuses such a model with a CpuOnlyBuiltin blocker before lowering
            ExprKind::Host(f, _) => {
                return Err(format!(
                    "rt::{} calls the checker's runtime, which only the CPU backends provide",
                    f.name()
                ));
            }
            ExprKind::Sink(s) => {
                if !self.f.sink {
                    return Err("a sink call from a function without one".into());
                }
                match s {
                    SinkCall::Generated => format!("{SINK}.generated()"),
                    SinkCall::Overflow => format!("{SINK}.overflow()"),
                    SinkCall::Emit(x) => format!("{SINK}.emit({})", self.expr(x)?),
                    SinkCall::Pruned(x) => format!("{SINK}.pruned({})", self.expr(x)?),
                }
            }
            ExprKind::Select(c, x, y) => {
                if contains_block(x) || contains_block(y) {
                    if e.ty == Ty::Unit {
                        return Err("a unit value".into());
                    }
                    let cc = self.expr(c)?;
                    let t = self.e.ty(&e.ty)?;
                    let tmp = self.fresh("ws_sel");
                    self.line(&format!("{t} {tmp};"));
                    self.line(&format!("if ({cc}) {{"));
                    self.ind += 1;
                    let xc = self.expr(x)?;
                    self.line(&format!("{tmp} = {xc};"));
                    self.ind -= 1;
                    self.line("} else {");
                    self.ind += 1;
                    let yc = self.expr(y)?;
                    self.line(&format!("{tmp} = {yc};"));
                    self.ind -= 1;
                    self.line("}");
                    tmp
                } else {
                    format!(
                        "({} ? {} : {})",
                        self.expr(c)?,
                        self.expr(x)?,
                        self.expr(y)?
                    )
                }
            }
            ExprKind::Array(parts) => {
                let t = self.e.ty(&e.ty)?;
                let cs = self.expr_list(parts)?;
                self.d.array_lit(&t, &cs)
            }
            ExprKind::Fill(v) => {
                let (et, n) = e.ty.array().ok_or("a fill of a non-array")?;
                let et = self.e.ty(et)?;
                format!("ws_fill<{et}, {n}>({})", self.expr(v)?)
            }
            ExprKind::Tuple(parts) => {
                if parts.is_empty() {
                    return Err("a unit value".into());
                }
                let t = self.e.ty(&e.ty)?;
                let cs = self.expr_list(parts)?;
                format!("{t}{{{}}}", cs.join(", "))
            }
            ExprKind::Block { label, body } => {
                if e.ty == Ty::Unit {
                    return Err("a unit value".into());
                }
                let t = self.e.ty(&e.ty)?;
                let tmp = self.fresh("ws_blk");
                self.line(&format!("{t} {tmp};"));
                self.labeled_block(*label, BlockResult::Value(tmp.clone()), body)?;
                tmp
            }
        })
    }

    /// `c`, of type `from`, cast to `to` where one is MSL's 128-bit struct: widening goes
    /// through a 64-bit value of the source's signedness, which the prelude zero- or
    /// sign-extends, and narrowing keeps the low half, then C++'s own conversion truncates it
    fn wide_cast(&self, from: &Ty, to: &Ty, c: String) -> R<String> {
        let to_int = to.int().ok_or("a cast to a non-integer")?;
        Ok(match (from, to_int.bits()) {
            (Ty::Int(f), 128) if f.bits() == 128 => format!("{}_of({c})", self.d.int(to_int)?),
            (_, 128) => {
                let via = match from {
                    Ty::Int(f) if f.signed() => "long",
                    _ => "ulong",
                };
                format!("{}_of({})", self.d.int(to_int)?, self.d.cast(via, &c))
            }
            _ => self.d.cast(self.d.int(to_int)?, &format!("ws_lo({c})")),
        })
    }

    /// `a` as the base of an index: an element of an array constant is read from its C array
    /// in place, checking operand order and materializing inner indices before any later hoisted
    /// block runs.
    fn indexed(&mut self, a: &Expr) -> R<String> {
        self.indexed_with(a, false)
    }

    fn indexed_with(&mut self, a: &Expr, materialize_indices: bool) -> R<String> {
        match &a.kind {
            ExprKind::Const(n) => Ok(format!("m_{n}")),
            ExprKind::Index(b, i) => {
                self.operands(&[b, i])?;
                let base = self.indexed_with(b, materialize_indices || contains_block(i))?;
                let idx = self.expr_maybe_temp(i, materialize_indices)?;
                Ok(format!("{base}[{idx}]"))
            }
            ExprKind::Local(_) => self.expr(a),
            _ => self.expr_maybe_temp(a, materialize_indices),
        }
    }

    /// The array value of `c`, an array constant's C array or an element of one, of type `t`
    /// Refuses operands C++ evaluates in an order it leaves open, unlike Rust's left to
    /// right, when one writes what another touches
    fn operands(&self, xs: &[&Expr]) -> R<()> {
        if xs.iter().any(|x| x.has_call()) {
            let ts = xs.iter().map(|x| Touch::of(self.m, x)).collect::<Vec<_>>();
            self.ordered(&ts)?;
        }
        Ok(())
    }

    fn ordered(&self, ts: &[Touch]) -> R<()> {
        // a reference touches the local it names
        let root = |l: &u32| {
            let mut l = *l;
            while let Some(r) = self.aliases.get(&l) {
                l = *r;
            }
            l
        };
        let ts = ts
            .iter()
            .map(|t| Touch {
                reads: t.reads.iter().map(root).collect(),
                writes: t.writes.iter().map(root).collect(),
                sink: t.sink,
            })
            .collect::<Vec<_>>();
        for (k, a) in ts.iter().enumerate() {
            if ts[k + 1..].iter().any(|b| a.clashes(b)) {
                return Err(
                    "operands whose order C++ leaves open, one writing what another \
                     touches: bind one with a let first"
                        .into(),
                );
            }
        }
        Ok(())
    }

    fn const_array(&mut self, c: &str, t: &Ty) -> R<String> {
        let Some((et, n)) = t.array() else {
            return Ok(c.to_string());
        };
        let parts = (0..n)
            .map(|k| self.const_array(&format!("{c}[{k}]"), et))
            .collect::<R<Vec<_>>>()?;
        let ty = self.e.ty(t)?;
        Ok(self.d.array_lit(&ty, &parts))
    }

    fn binary(&mut self, op: BinOp, l: &Expr, r: &Expr, e: &Expr) -> R<String> {
        let int = e.ty.int();
        if matches!(op, BinOp::And | BinOp::Or) && contains_block(r) {
            let lc = self.expr(l)?;
            let tmp = self.fresh("ws_sc");
            self.line(&format!("bool {tmp} = {lc};"));
            let cond = if op == BinOp::And {
                tmp.clone()
            } else {
                format!("(!{tmp})")
            };
            self.line(&format!("if ({cond}) {{"));
            self.ind += 1;
            let rc = self.expr(r)?;
            self.line(&format!("{tmp} = {rc};"));
            self.ind -= 1;
            self.line("}");
            return Ok(tmp);
        }
        if !matches!(op, BinOp::And | BinOp::Or) {
            self.operands(&[l, r])?;
        }
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let i = int.ok_or("a shift of a non-integer")?;
            return self.shift(op == BinOp::Shr, i, l, r);
        }
        if op.is_cmp() {
            // the preludes compare arrays of scalars, and C++ structs not at all
            let aggregate = |t: &Ty| matches!(t, Ty::Array(..) | Ty::Tuple(_));
            if matches!(&l.ty, Ty::Tuple(_)) || l.ty.array().is_some_and(|(e, _)| aggregate(e)) {
                return Err(format!("unsupported comparison of {:?}", l.ty));
            }
        }
        let lc = self.expr_maybe_temp(l, contains_block(r))?;
        let rc = self.expr(r)?;
        if op.is_cmp() && l.ty.array().is_some() {
            // arrays compare lexicographically, as Rust's do
            return Ok(match op {
                BinOp::Eq => format!("ws_eq({lc}, {rc})"),
                BinOp::Ne => format!("(!ws_eq({lc}, {rc}))"),
                BinOp::Lt => format!("ws_lt({lc}, {rc})"),
                BinOp::Gt => format!("ws_lt({rc}, {lc})"),
                BinOp::Le => format!("(!ws_lt({rc}, {lc}))"),
                _ => format!("(!ws_lt({lc}, {rc}))"),
            });
        }
        let signed = int.is_some_and(Int::signed);
        let sym = match op {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Rem => "%",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::Shl | BinOp::Shr => unreachable!("handled above"),
        };
        Ok(match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul if signed => {
                let h = match op {
                    BinOp::Add => "ws_wadd",
                    BinOp::Sub => "ws_wsub",
                    _ => "ws_wmul",
                };
                self.narrow(int, format!("{h}({lc}, {rc})"))?
            }
            // the operands promote to a signed int, which 0xffff * 0xffff overflows, so the
            // product is taken unsigned
            BinOp::Mul if int.is_some_and(|i| i.bits() < 32) => {
                let u = self.d.int(Int::U32)?;
                let (lu, ru) = (self.d.cast(u, &lc), self.d.cast(u, &rc));
                self.narrow(int, format!("({lu} * {ru})"))?
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor if e.ty == Ty::Bool => {
                self.d.cast("bool", &format!("{lc} {sym} {rc}"))
            }
            _ if op.is_cmp() || matches!(op, BinOp::And | BinOp::Or) => {
                format!("({lc} {sym} {rc})")
            }
            _ => self.narrow(int, format!("({lc} {sym} {rc})"))?,
        })
    }

    fn intrinsic(&mut self, k: Intrinsic, args: &[Expr], e: &Expr) -> R<String> {
        let int = e.ty.int();
        let arity = match k {
            Intrinsic::Abs
            | Intrinsic::CountOnes
            | Intrinsic::TrailingZeros
            | Intrinsic::LeadingZeros
            | Intrinsic::ReverseBits => 1,
            _ => 2,
        };
        if args.len() != arity {
            return Err(format!("{k:?} with {} arguments", args.len()));
        }
        self.operands(&args.iter().collect::<Vec<_>>())?;
        let arg_int = args[0]
            .ty
            .int()
            .ok_or("an integer method of a non-integer")?;
        match k {
            Intrinsic::WrappingShl | Intrinsic::WrappingShr => {
                return self.shift(k == Intrinsic::WrappingShr, arg_int, &args[0], &args[1]);
            }
            Intrinsic::ReverseBits if arg_int.bits() < 32 => {
                // reverse a narrow value's own bits, zero-extended to 32, which leaves them on top
                let x = self.expr(&args[0])?;
                let unsigned = match arg_int.bits() {
                    8 => Int::U8,
                    _ => Int::U16,
                };
                let wide = self.d.cast(
                    self.d.int(Int::U32)?,
                    &self.d.cast(self.d.int(unsigned)?, &x),
                );
                let bits = arg_int.bits();
                return self.narrow(int, format!("(ws_reverse_bits({wide}) >> {}u)", 32 - bits));
            }
            Intrinsic::CountOnes | Intrinsic::TrailingZeros | Intrinsic::LeadingZeros
                if arg_int.bits() < 32 =>
            {
                // count a narrow value's own bits, zero-extended to 32
                let x = self.expr(&args[0])?;
                let unsigned = match arg_int.bits() {
                    8 => Int::U8,
                    _ => Int::U16,
                };
                let wide = self.d.cast(
                    self.d.int(Int::U32)?,
                    &self.d.cast(self.d.int(unsigned)?, &x),
                );
                let bits = arg_int.bits();
                return Ok(match k {
                    Intrinsic::CountOnes => format!("ws_count_ones({wide})"),
                    Intrinsic::TrailingZeros => {
                        format!(
                            "{}(ws_trailing_zeros({wide}), {bits}u)",
                            self.d.min_max(false)
                        )
                    }
                    _ => format!("(ws_leading_zeros({wide}) - {}u)", 32 - bits),
                });
            }
            _ => {}
        }
        let cs = self.expr_list(args)?;
        let call = |h: &str| format!("{h}({})", cs.join(", "));
        match k {
            Intrinsic::DivEuclid => self.narrow(int, call("ws_div_euclid")),
            Intrinsic::RemEuclid => self.narrow(int, call("ws_rem_euclid")),
            Intrinsic::Min => Ok(call(self.d.min_max(false))),
            Intrinsic::Max => Ok(call(self.d.min_max(true))),
            Intrinsic::Abs => self.narrow(int, call("ws_abs")),
            Intrinsic::CountOnes => Ok(call("ws_count_ones")),
            Intrinsic::TrailingZeros => Ok(call("ws_trailing_zeros")),
            Intrinsic::LeadingZeros => Ok(call("ws_leading_zeros")),
            Intrinsic::ReverseBits => Ok(call("ws_reverse_bits")),
            Intrinsic::WrappingShl | Intrinsic::WrappingShr => unreachable!("handled above"),
        }
    }
}

/// Whether `t` is a 128-bit integer, a struct in MSL
fn wide(t: &Ty) -> bool {
    t.int().is_some_and(|i| i.bits() == 128)
}

/// Whether `e` reads a module constant through indices only, which the emitter keeps as a
/// C array
fn const_rooted(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Const(_) => true,
        ExprKind::Index(b, _) => const_rooted(b),
        _ => false,
    }
}

/// What evaluating an expression touches: the locals it reads and writes, a reference's
/// writes counted against the local it names, and whether it calls the sink
#[derive(Default)]
struct Touch {
    reads: BTreeSet<u32>,
    writes: BTreeSet<u32>,
    sink: bool,
}

impl Touch {
    fn of(m: &Module, e: &Expr) -> Self {
        let mut t = Touch::default();
        t.expr(m, e);
        t
    }

    /// Whether one writes what the other touches, or both call the sink, so the order they
    /// run in decides the result
    fn clashes(&self, o: &Touch) -> bool {
        (self.sink && o.sink)
            || self
                .writes
                .iter()
                .any(|l| o.reads.contains(l) || o.writes.contains(l))
            || o.writes.iter().any(|l| self.reads.contains(l))
    }

    fn expr(&mut self, m: &Module, e: &Expr) {
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Bool(_) | ExprKind::Const(_) => {}
            ExprKind::Local(l) => {
                self.reads.insert(l.0);
            }
            ExprKind::Unary(_, x)
            | ExprKind::Cast(x)
            | ExprKind::Field(x, _)
            | ExprKind::Fill(x) => self.expr(m, x),
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
                self.expr(m, a);
                self.expr(m, b);
            }
            ExprKind::Select(c, a, b) => {
                self.expr(m, c);
                self.expr(m, a);
                self.expr(m, b);
            }
            ExprKind::Intrinsic(_, xs)
            | ExprKind::Array(xs)
            | ExprKind::Tuple(xs)
            | ExprKind::Host(_, xs)
            | ExprKind::Arena(_, xs) => xs.iter().for_each(|x| self.expr(m, x)),
            ExprKind::Call { func, args, sink } => {
                self.sink |= *sink;
                let params = m.func(func).map(|f| f.params.as_slice()).unwrap_or(&[]);
                for (k, a) in args.iter().enumerate() {
                    match a {
                        Arg::Value(x) => self.expr(m, x),
                        Arg::Place(p) => {
                            self.place(m, p);
                            // an unknown callee is taken to write
                            if params.get(k).is_none_or(|q| q.pass == Pass::RefMut) {
                                self.writes.insert(p.root().0);
                            }
                        }
                    }
                }
            }
            ExprKind::Sink(s) => {
                self.sink = true;
                if let SinkCall::Emit(x) | SinkCall::Pruned(x) = s {
                    self.expr(m, x);
                }
            }
            ExprKind::Block { body, .. } => self.block(m, body),
        }
    }

    /// A place's local, read, and its indices
    fn place(&mut self, m: &Module, p: &Place) {
        self.reads.insert(p.root().0);
        self.indices(m, p);
    }

    fn indices(&mut self, m: &Module, p: &Place) {
        match p {
            Place::Local(_) => {}
            Place::Index(b, i) => {
                self.indices(m, b);
                self.expr(m, i);
            }
            Place::Field(b, _) => self.indices(m, b),
        }
    }

    fn block(&mut self, m: &Module, b: &Block) {
        b.stmts.iter().for_each(|s| self.stmt(m, s));
    }

    fn stmt(&mut self, m: &Module, s: &Stmt) {
        match s {
            Stmt::Let { init, .. } => self.expr(m, init),
            Stmt::LetRef { place, mutable, .. } => {
                self.place(m, place);
                if *mutable {
                    self.writes.insert(place.root().0);
                }
            }
            Stmt::Assign { place, value } => {
                self.expr(m, value);
                self.place(m, place);
                self.writes.insert(place.root().0);
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) | Stmt::Exit { value: Some(e), .. } => {
                self.expr(m, e)
            }
            Stmt::If { cond, then, els } => {
                self.expr(m, cond);
                self.block(m, then);
                if let Some(els) = els {
                    self.block(m, els);
                }
            }
            Stmt::While { cond, body } => {
                self.expr(m, cond);
                self.block(m, body);
            }
            Stmt::Loop { body } | Stmt::Labeled { body, .. } | Stmt::Block(body) => {
                self.block(m, body)
            }
            Stmt::Switch { scrutinee, arms } => {
                self.expr(m, scrutinee);
                arms.iter().for_each(|a| self.block(m, &a.body));
            }
            Stmt::Break | Stmt::Continue | Stmt::Return(None) | Stmt::Exit { value: None, .. } => {}
        }
    }
}

/// Each reference local of `f` and the local its place lies in, from its `let`, in
/// expression blocks too
fn aliases(f: &Func) -> HashMap<u32, u32> {
    fn block(b: &Block, out: &RefCell<HashMap<u32, u32>>) {
        for s in &b.stmts {
            match s {
                Stmt::LetRef { local, place, .. } => {
                    out.borrow_mut().insert(local.0, place.root().0);
                    indices(place, out);
                }
                Stmt::Let { init: e, .. }
                | Stmt::Expr(e)
                | Stmt::Return(Some(e))
                | Stmt::Exit { value: Some(e), .. } => {
                    expr(e, out);
                }
                Stmt::Assign { place, value } => {
                    indices(place, out);
                    expr(value, out);
                }
                Stmt::If { cond, then, els } => {
                    expr(cond, out);
                    block(then, out);
                    if let Some(els) = els {
                        block(els, out);
                    }
                }
                Stmt::While { cond, body } => {
                    expr(cond, out);
                    block(body, out);
                }
                Stmt::Loop { body } | Stmt::Labeled { body, .. } | Stmt::Block(body) => {
                    block(body, out)
                }
                Stmt::Switch { scrutinee, arms } => {
                    expr(scrutinee, out);
                    arms.iter().for_each(|a| block(&a.body, out));
                }
                Stmt::Break
                | Stmt::Continue
                | Stmt::Return(None)
                | Stmt::Exit { value: None, .. } => {}
            }
        }
    }
    fn indices(p: &Place, out: &RefCell<HashMap<u32, u32>>) {
        match p {
            Place::Local(_) => {}
            Place::Index(b, i) => {
                indices(b, out);
                expr(i, out);
            }
            Place::Field(b, _) => indices(b, out),
        }
    }
    // visits every expression block in `e`; always false, so `any` walks all of it
    fn expr(e: &Expr, out: &RefCell<HashMap<u32, u32>>) -> bool {
        e.any(&|x| {
            if let ExprKind::Block { body, .. } = &x.kind {
                block(body, out);
            }
            false
        })
    }
    let out = RefCell::new(HashMap::new());
    block(&f.body, &out);
    out.into_inner()
}
