//! Staged compilation pass: Init/Next/constraint/pruned staging and widening/interning rounds.

use crate::frontend::{Front, check_postcondition_ops, front};
use crate::model::{
    Applied, InitFail, InitPruned, Invariant, Invariants, Model, Pruned, Report, ShownSuccessor,
    Slot, SlotConstraint, bounded_rec_subset, bounded_seq_subset, describe, invariant_checks,
    leaf_name, type_set, typed_by_key, view_code,
};
use crate::startup::{
    CfgValues, NO_NEXT, Startup, StartupScope, builtins_config, cfg_def_written,
    check_assumes_only, check_cfg_names, check_constants, check_constraints, check_init_next,
    check_invariants, check_no_behavior, check_possible_syntax, check_possible_values,
    check_properties, check_specification, check_substitutes, check_tableau, checked,
    checked_names, missing_next, new_gen, new_option_gen, refuse_unsortable_cfg_sets, run_startup,
    spec_inits, startup_constant, startup_defs, startup_value, undefined_in_cfg,
};
use crate::{
    Args, BRANCH_COUNT_NOTE, DEFAULT_INT_BITS, INIT_FAILED, InitStop, Rejected, config_error,
    flush_init_prints, hinted, init_eval_error, init_failed, init_invariants_may_fail,
    later_init_acts, let_register_write,
};
use crate::{act, alias, const_eval, cv, emit, liveness, meta, rt, stage, sym, ty};
use act::{SpecParts, SpecTemporal};
use color_eyre::eyre::{Result, bail, eyre};
use cv::{CV, EVAL_ERROR};
use stage::{Cx, Env, Gen, Raise, V};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use ty::{Edge, Layout, Promotion, Reach, Ty};
use warpspec_syntax::lower::{Ast, Def, Module, PathEl};
use warpspec_syntax::resolved::Level;
use warpspec_trace::gen_meta::{GenHint, InitCut};

/// Generates the model. `extra` widens the universes inferred from Init, and `reach` the
/// invariant integer bounds, by how far successors were staged to reach past them
/// and `promoted` gets the integer leaves typed as enums of the other values Next stores
pub(crate) fn compile(
    args: &Args,
    extra: &BTreeMap<String, BTreeSet<CV>>,
    reach: &BTreeMap<Rc<str>, Reach>,
    promoted: &mut BTreeSet<String>,
) -> Result<(Model, Report)> {
    let mut seen = stage::Seen::default();
    for pass in 0.. {
        cv::UNDECIDED_ORDER.with(|u| u.take());
        cv::reset_empty_read();
        stage::SITES.with(|t| *t.borrow_mut() = Default::default());
        stage::reset_word_helpers();
        promoted.clear();
        let staged = Rc::new(RefCell::new(seen.clone()));
        let mut init_seen = None;
        let res =
            compile_staged(args, extra, reach, promoted, &staged, &mut init_seen).map_err(|e| {
                if promoted.is_empty() {
                    e
                } else {
                    Promoted {
                        leaves: promoted.clone(),
                        cause: e,
                    }
                    .into()
                }
            });
        // a set ordered apart from TLC may decide a CHOOSE, the order a set is ranged over, or
        // whether two forms of one set are equal, so neither the model nor an error such as a
        // false ASSUME would be TLC's
        if let Some(pair) = cv::UNDECIDED_ORDER.with(|u| u.take()) {
            bail!(
                "TLC orders the sets {pair} by their members, which are too many to list or held in two forms"
            );
        }
        // an intermediate widening round, a promoted leaf, or a temporaries-cap retry discards
        // this pass's result regardless, so skip settling `seen` until the round settles
        let will_widen = stage::WIDEN.with(|w| {
            w.borrow()
                .iter()
                .any(|(t, x)| !extra.get(t).is_some_and(|s| s.contains(x)))
        });
        let will_retry_loops = !args.member_loops
            && stage::UNROLLED_MEMBERS.with(|u| u.get())
            && res
                .as_ref()
                .is_err_and(|e| format!("{e}").contains("temporaries"));
        if will_widen || !promoted.is_empty() || will_retry_loops {
            return res;
        }
        // when nothing before Init finished read `seen`, `untracked` or `EMPTY_FORMS`,
        // Next/invariants/liveness already ran with Init's forms in place
        if let Some(after_init) = init_seen {
            seen = after_init;
        }
        // a pass reads each place as holding the forms the one before saw stored there, so
        // its model, or the error it stopped on, is TLC's only once staging sees no form it
        // did not read
        if !seen.merge(&staged.borrow()) {
            return res;
        }
        // each pass that changes adds at least one form at a place or to what was packed, so
        // a model whose places keep growing is refused rather than staged forever
        let bound = MIN_RESTAGES + 3 * (seen.places.len() + 1);
        if pass >= bound {
            bail!(
                "the forms of empty functions stored in the state did not settle after {bound} staging passes"
            );
        }
    }
    unreachable!()
}

/// Passes staging may take to settle the forms of empty functions beyond one per form it can
/// add (see `compile`)
const MIN_RESTAGES: usize = 4;

/// Resolves a lowered expression pointer `target` inside `modules` or `cfg_written` to SANY's
/// `"line a, col b to line c, col d of module M"` string using the parsed AST modules
fn locate_ast(
    modules: &[Module],
    cfg_written: &HashMap<String, Rc<Def>>,
    parsed: &HashMap<String, Rc<warpspec_syntax::ast::Module>>,
    target: *const Ast,
) -> Option<String> {
    for m in modules.iter().rev() {
        for d in m.defs.iter().rev() {
            if let Some(path) = warpspec_syntax::lower::ast_path(&d.body, target) {
                let (orig_mod, orig_def) = m
                    .origins
                    .get(&d.name)
                    .map(|(om, od)| (om.as_str(), od.as_str()))
                    .unwrap_or((m.name.as_str(), d.name.as_str()));
                let ast_mod = parsed.get(orig_mod)?;
                let range = warpspec_syntax::lower::expr_range(ast_mod, orig_def, &path)?;
                return Some(format!("{range} of module {orig_mod}"));
            }
        }
    }
    for d in cfg_written.values() {
        if let Some(path) = warpspec_syntax::lower::ast_path(&d.body, target) {
            for m in modules.iter().rev() {
                if m.defs.iter().any(|md| md.name == d.name) {
                    let (orig_mod, orig_def) = m
                        .origins
                        .get(&d.name)
                        .map(|(om, od)| (om.as_str(), od.as_str()))
                        .unwrap_or((m.name.as_str(), d.name.as_str()));
                    if let Some(ast_mod) = parsed.get(orig_mod)
                        && let Some(range) =
                            warpspec_syntax::lower::expr_range(ast_mod, orig_def, &path)
                    {
                        return Some(format!("{range} of module {orig_mod}"));
                    }
                }
            }
        }
    }
    None
}

/// Each variable's constant values over the initial states Init's branches `brs` stand for,
/// an empty function of any form folded to `<<>>` (`Gen::const_cv`)
fn init_values<'b>(g: &Gen, brs: &'b [Cx]) -> HashMap<&'b str, Vec<Cow<'b, CV>>> {
    let mut m: HashMap<&str, Vec<Cow<CV>>> = HashMap::new();
    for b in brs {
        for (n, x) in &b.assigns {
            let c = match x {
                V::C(c) => Some(Cow::Borrowed(c)),
                x => g.const_cv(x).map(Cow::Owned),
            };
            if let Some(c) = c {
                m.entry(n).or_default().push(c);
            }
        }
        if let Some(im) = &b.init_members {
            m.entry(&im.var)
                .or_default()
                .extend(im.members.iter().map(Cow::Borrowed));
        }
    }
    m
}

/// Which of Init's states the model lists, by the run that reads them. Each lists every state
/// Init emits up to the branch that raises TLC's error, whatever a pruned state fails: each
/// driver stops where its TLC mode does, BFS at the first failure in Init's order, `-dfid`
/// once all of Init is computed, and a conformance check never
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InitStream {
    /// Each distinct state once, for the exhaustive searches: TLC fingerprints a kept state, so
    /// the VIEW is evaluated on it and Init stops where that raises. A model with temporal
    /// PROPERTIES lists every state that shares a view, as TLC's second pass over Init after a
    /// temporal atom's error checks each, and the search keeps the first of each view as it
    /// admits them; any other lists only that first state, so a run never holds the others
    Search,
    /// Each distinct state once with no VIEW evaluated (`--all-init`), as a conformance check
    /// fingerprints none
    All,
    /// Every emission in Init's order, repeats included (`--emitted-init`), as TLC's simulator
    /// checks each and picks a behavior's first state among them
    Emitted,
}

impl InitStream {
    fn of(args: &Args) -> Self {
        match (args.all_init, args.emitted_init) {
            (_, true) => Self::Emitted,
            (true, false) => Self::All,
            (false, false) => Self::Search,
        }
    }
}

fn compile_staged(
    args: &Args,
    extra: &BTreeMap<String, BTreeSet<CV>>,
    reach: &BTreeMap<Rc<str>, Reach>,
    promoted: &mut BTreeSet<String>,
    staged: &Rc<RefCell<stage::Seen>>,
    init_seen: &mut Option<stage::Seen>,
) -> Result<(Model, Report)> {
    let int_bits = args.int_bits.unwrap_or(DEFAULT_INT_BITS);
    // a constant `<<>>` stands for any empty function the last pass folded or stored
    let untracked = staged.borrow().untracked();
    cv::set_empty_forms(untracked);
    let Front {
        modules,
        option_scopes,
        mut uses,
        skipped,
        cfg,
        scoped_values,
        cdot,
        levels,
        view_written,
        cfg_written,
        parsed,
        order,
        tables,
        held,
        builtin_substs,
        root_overridden,
        java_methods,
        skipped_defs,
        name_order,
        ..
    } = front(args)?;
    let named = checked_names(&cfg);
    let cfg_hidden = std::mem::take(&mut uses.cfg_hidden);
    let root_locals = args
        .spec
        .file_stem()
        .and_then(|s| uses.locals.get(&*s.to_string_lossy()))
        .map(|l| l.own.clone())
        .unwrap_or_default();
    let builtins = const_eval::EffectBuiltins::new(
        builtins_config(args, &cfg, &scoped_values)?,
        order.clone(),
    );
    let mut g = new_gen(
        &modules,
        &mut uses,
        &cfg,
        CfgValues {
            scoped: &scoped_values,
            tables: &tables,
            java_methods,
            skipped_defs,
        },
        cdot,
        order.clone(),
        builtins.clone(),
        args.temps_limit(),
    );
    g.shared_sets
        .scan_defs(cfg_written.values().chain(&view_written).map(|d| &**d));
    g.tlc_ints = args.tlc_ints;
    g.cfg_hidden = cfg_hidden;
    g.assigned_shortcut = !args.no_assigned_shortcut;
    g.seen = staged.clone();
    g.untracked = untracked.repr();
    g.expr_loc = Some(Rc::new({
        let (modules, cfg_written, parsed) = (&modules, &cfg_written, &parsed);
        move |a: &Ast| locate_ast(modules, cfg_written, parsed, a)
    }));
    if args.member_loops {
        g.action_unroll = stage::WITNESS_ELEMS;
    }
    check_constants(&modules, &cfg)?;
    if let Some(n) = modules.iter().find_map(|m| let_register_write(m, &g.defs)) {
        bail!(
            "the LET definition {n} writes a TLC register with TLCSet, which TLC evaluates once \
             per LET read as an expression but at each use in a LET walked as an action; \
             only tier 0 follows that"
        );
    }
    let e = |s: String| eyre!(s);
    // SANY refuses the module TLC generates for the cfg's `_POSSIBLE` names before any
    // constant definition is computed, and warpspec refuses an unknown `-postCondition`
    // operator before anything prints
    check_possible_syntax(&cfg, &root_locals)?;
    check_postcondition_ops(&modules, &option_scopes, &args.postconditions)?;
    // the cfg names the root module's scope: its constants and those of the modules it
    // extends, not those only a named instance declares
    let root_constants: HashSet<&str> = modules
        .iter()
        .flat_map(|m| &m.constants)
        .map(String::as_str)
        .collect();
    g.startup = startup_defs(&modules, &g)
        .into_iter()
        .map(String::from)
        .collect();
    // what the constants print and write from here on stands should the round fail
    let io = const_eval::KeepIo::new(&g.builtins);
    let mut opt_gens: Vec<Gen<'_>> = option_scopes
        .iter()
        .map(|opt| {
            let mut og = new_option_gen(
                opt,
                &modules,
                &cfg,
                CfgValues {
                    scoped: &scoped_values,
                    tables: &tables,
                    java_methods: HashMap::new(),
                    skipped_defs: HashMap::new(),
                },
                order.clone(),
                builtins.clone(),
                args.temps_limit(),
            );
            og.tlc_ints = args.tlc_ints;
            og
        })
        .collect();
    // TLC's startup, in its order: the constant definitions and the substitutions for
    // constants as it computes them, the cfg's INVARIANTs, its other names, its PROPERTYs,
    // its `_POSSIBLE` names, the liveness tableau, and last the ASSUMEs. The substitutions
    // are computed in their place in startup; whether TLC refuses one is checked after it
    let per_use = run_startup(&g, &modules, &option_scopes, &mut opt_gens)?;
    check_substitutes(&g, &cfg.substitutions, &root_constants)?;
    per_use.check()?;
    let startup = StartupScope {
        held: root_constants
            .iter()
            .copied()
            .chain(root_overridden.iter().map(String::as_str))
            .collect(),
        builtin_substs: &builtin_substs,
    };
    check_invariants(&g, &cfg, &cfg_written, &levels, &startup, &held)?;
    // TLC refuses the conflict while it reads the cfg, before it evaluates any ASSUME
    if cfg.spec.is_some() && (cfg.init.is_some() || cfg.next.is_some()) {
        return Err(config_error(
            "the cfg names SPECIFICATION and INIT or NEXT, where TLC takes one or the other",
        ));
    }
    check_init_next(&g, &cfg, &cfg_written, &startup)?;
    check_specification(&g, &cfg, &startup)?;
    // TLC reads the SPECIFICATION's constant conjuncts by their values before the PROPERTYs
    if let Some(s) = &cfg.spec {
        refuse_spec_constants(&g, &levels, &root_constants, s)?;
    }
    // TLC splits the SPECIFICATION as it reads the cfg, after its INVARIANTs and before its
    // PROPERTYs, and refuses a missing Init or Next only after the PROPERTYs
    let parts = match (&cfg.spec, &cfg.init, &cfg.next) {
        (Some(s), _, _) => Some(g.spec_parts(s).map_err(|r| {
            match r {
                act::SpecRefusal::Config(m) => config_error(m),
                act::SpecRefusal::Temporal(loc) => Rejected::Temporal {
                    property: s.clone(),
                    error: liveness::TableauError::CannotHandleFormula(loc),
                }
                .into(),
                act::SpecRefusal::Unsupported(m) => eyre!(m),
            }
        })?),
        _ => None,
    };
    // TLC checks each PROPERTY in cfg order (including empty `\A` tautologies) before
    // checking CONSTRAINT and remaining cfg names
    let startup_true =
        check_properties(&g, &cfg, &cfg_written, &startup, &held, args.skip_liveness)?;
    check_cfg_names(&g, &cfg)?;
    refuse_unsortable_cfg_sets(&g, &cfg)?;
    // a SPECIFICATION over no variables has no state to compute, so TLC only checks the
    // ASSUMEs, as it does with no behavior at all
    let stateless = g.vars.is_empty() && cfg.spec.is_some();
    let undefined = undefined_in_cfg;
    let missing_init =
        || config_error("The configuration file did not specify the initial state predicate.");
    let none: &'static Ast = Box::leak(Box::new(Ast::Bool(false)));
    // with no [][Next]_v in the SPECIFICATION TLC computes the initial states and stops on
    // the first it would explore
    let mut no_next = false;
    #[allow(clippy::type_complexity)]
    let ((init_ast, init_env), (next_ast, next_env), spec_temporal): (
        act::Scoped,
        act::Scoped,
        Vec<SpecTemporal>,
    ) = match (parts, &cfg.init, &cfg.next) {
        (Some(parts), _, _) => {
            // with no variables TLC drops Init as a constant, so a PROPERTY it checks on
            // behaviors finds no initial predicate; one that is constant and TRUE it
            // dropped at startup
            let on_behaviors = |n: &&String| {
                startup
                    .binding(&g, n)
                    .constant_body()
                    .is_none_or(|b| !matches!(startup_value(&g, b), Startup::Value(CV::Bool(true))))
            };
            if stateless && cfg.properties.iter().any(|n| on_behaviors(&n)) {
                return Err(missing_init());
            }
            let SpecParts {
                init,
                next,
                temporal,
                ..
            } = parts;
            if stateless {
                ((none, None), (none, None), temporal)
            } else {
                let Some(i) = spec_inits(&g, &levels, init)? else {
                    return Err(missing_init());
                };
                match next {
                    Some(n) => (i, n, temporal),
                    None => {
                        no_next = true;
                        (i, (none, None), temporal)
                    }
                }
            }
        }
        // TLC reads the definition a cfg `<-` puts in place of the named one, and the
        // written body where a module-scoped override replaced it
        (None, Some(i), Some(n)) => {
            let read = |what: &str, x: &String| {
                cfg_def_written(&g, &cfg_written, x)
                    .map(|d| &d.body)
                    .ok_or_else(|| undefined(what, x))
            };
            (
                (read("INIT", i)?, None),
                (read("NEXT", n)?, None),
                Vec::new(),
            )
        }
        (None, None, Some(_)) if !g.vars.is_empty() => return Err(missing_init()),
        (None, Some(_), None) => return Err(missing_next(&cfg)),
        (None, None, None) if g.vars.is_empty() => {
            check_no_behavior(&modules, &cfg, &skipped)?;
            // with no variables and no behavior, TLC checks the ASSUMEs and finds no state
            ((none, None), (none, None), Vec::new())
        }
        _ => {
            return Err(config_error(
                "the cfg names neither SPECIFICATION nor INIT and NEXT",
            ));
        }
    };
    check_constraints(&g, &cfg, &cfg_written, &startup)?;
    // TLC reads the cfg's `_POSSIBLE` names last of its sections (`processConfigPossible`)
    check_possible_values(&g, &cfg, &levels)?;
    // a constraint the cfg gives a value TLC checks once at startup, where only TRUE passes,
    // and never evaluates on a state
    let unvalued = |ns: &[String]| -> Vec<String> {
        ns.iter()
            .filter(|n| {
                let r = g.subst.get(n.as_str()).map_or(n.as_str(), String::as_str);
                !cfg.constants.iter().any(|(c, _)| c == r)
            })
            .cloned()
            .collect()
    };
    let (constraints, action_constraints) = (
        unvalued(&cfg.constraints),
        unvalued(&cfg.action_constraints),
    );
    check_tableau(
        &g,
        &cfg,
        &cfg_written,
        &startup_true,
        &spec_temporal,
        args.skip_liveness,
    )?;
    check_assumes_only(&g, &modules)?;
    g.close_startup().map_err(|m| eyre!(m))?;
    for og in &opt_gens {
        og.close_startup().map_err(|m| eyre!(m))?;
    }
    // TLC's registers keep what the ASSUMEs set, so Init and the search start from them
    for (i, v) in g.builtins.int_registers() {
        g.rt.seed(i, &v);
    }
    let fair_src: Vec<act::Scoped> = spec_temporal
        .iter()
        .filter_map(|t| match t {
            SpecTemporal::Fair(a) => Some(a.clone()),
            SpecTemporal::Unsupported(..) => None,
        })
        .collect();

    // a PROPERTY that is []P for a state predicate P is an invariant to TLC as well; the
    // rest is split by liveness.rs into initial predicates, action properties and temporal
    // formulas, all checked by the liveness pass
    let mut notes = Vec::new();
    let mut prop_invs: Vec<(String, &Ast, Env)> = Vec::new();
    let mut unchecked = Vec::new();
    let mut live = liveness::Live::with_fairness(fair_src);
    // whether a check TLC runs on steps or behaviors, which a SPECIFICATION without
    // [][Next]_v cannot give, was named: an INVARIANT that is not TRUE at startup, or a
    // PROPERTY beyond initial predicates
    let mut on_steps = cfg.invariants.iter().any(|n| {
        startup
            .binding(&g, n)
            .constant_body()
            .is_none_or(|b| !matches!(startup_value(&g, b), Startup::Value(CV::Bool(true))))
    });
    for n in &cfg.properties {
        let d = cfg_def_written(&g, &cfg_written, n).ok_or_else(|| undefined("PROPERTY", n))?;
        let mut ps = Vec::new();
        if no_next && !on_steps && d.params.is_empty() {
            let mut probe = liveness::Live::default();
            // an error reading the property is raised by the loop below, as before
            on_steps = probe.property(&g, n, &d.body, &None).is_ok()
                && !(probe.invs.is_empty()
                    && probe.actions.is_empty()
                    && probe.temporal.is_empty());
        }
        if d.params.is_empty() && g.boxed_state_preds(n, &d.body, &mut ps, 0) {
            notes.push(format!(
                "PROPERTY {n} is []P with P a state predicate, checked as an invariant"
            ));
            prop_invs.extend(ps.into_iter().map(|(by, p)| (by, p, None)));
        } else if args.skip_liveness {
            // TLC refuses a PROPERTY it cannot read as it reads the cfg, so skipping
            // liveness does not skip that
            if d.params.is_empty()
                && let Err(m) = liveness::Live::default().property(&g, n, &d.body, &None)
                && let Some(m) = m.strip_prefix(liveness::CONFIG_ERROR)
            {
                return Err(config_error(m));
            }
            // the []P conjuncts stay checked as invariants, as TLC checks them; the rest
            // needs the liveness pass. A formula whose conjuncts cannot be told apart is
            // refused, since dropping it could drop a []P that fails
            if !d.params.is_empty() {
                bail!("PROPERTY {n} takes parameters");
            }
            let mut scratch = liveness::Live::default();
            scratch
                .safety_property(&g, n, &d.body, &None)
                .map_err(|m| eyre!("{m}"))?;
            if !scratch.invs.is_empty() {
                notes.push(format!(
                    "PROPERTY {n} has a []P conjunct with P a state predicate, checked as an invariant"
                ));
                prop_invs.extend(scratch.invs);
            }
            unchecked.push(n.clone());
        } else {
            let before = live.invs.len();
            live.property(&g, n, &d.body, &None).map_err(|m| {
                if let Some(m) = m.strip_prefix(liveness::CONFIG_ERROR) {
                    return config_error(m);
                }
                let m = if m.starts_with("PROPERTY ") {
                    m
                } else {
                    format!("PROPERTY {n}: {m}")
                };
                hinted(
                    GenHint::SkipLiveness,
                    format!("{m} (--skip-liveness checks safety only)"),
                )
            })?;
            for _ in before..live.invs.len() {
                notes.push(format!(
                    "PROPERTY {n} has a []P conjunct with P a state predicate, checked as an invariant"
                ));
            }
            // TLC checks each PROPERTY's invariants in the cfg's order, so a later boxed-only
            // PROPERTY's come after these
            prop_invs.extend(live.invs.drain(before..));
        }
    }
    // TLC's TLC_CONFIG_MISSING_NEXT, raised after reading every check and before computing
    // a state (SpecProcessor.processSpec)
    if no_next && on_steps {
        return Err(config_error(
            "The configuration file did not specify the next state predicate.",
        ));
    }
    // TLC sets up the liveness checks after it reads the cfg and before it computes the
    // initial states, evaluating each constant part of a temporal formula once
    // (`Liveness.processLiveness`), so an error there stops the run before any state, as one
    // the tableau's translation meets does; fairness comes only from a SPECIFICATION
    match live.setup(&g, cfg.spec.as_deref().unwrap_or_default()) {
        Ok(()) => {}
        Err(liveness::SetupStop::Raises { property, error }) => {
            return Err(Rejected::Temporal { property, error }.into());
        }
        Err(liveness::SetupStop::Unsupported(m)) => {
            return Err(hinted(
                GenHint::SkipLiveness,
                format!(
                    "unsupported: {m}; TLC evaluates it once as it sets up the liveness checks, so the \
                     check stops rather than leave an error there to the search (--skip-liveness \
                     checks safety only)"
                ),
            ));
        }
    }
    for (n, p, env) in std::mem::take(&mut live.invs) {
        notes.push(format!(
            "PROPERTY {n} has a []P conjunct with P a state predicate, checked as an invariant"
        ));
        prop_invs.push((n, p, env));
    }
    if !unchecked.is_empty() {
        notes.push(format!(
            "SAFETY ONLY: PROPERTY {} not checked (--skip-liveness)",
            unchecked.join(", ")
        ));
    }

    // types from `v \in S` conjuncts of the invariants, then bounds; snapshot function
    // normalization state across type inference so speculative evaluations never leak
    let pre_infer_fn_snap = g.snap_fn_norms();
    let mut inv_conj = Vec::new();
    for n in &cfg.invariants {
        let d = cfg_def_written(&g, &cfg_written, n).ok_or_else(|| undefined("INVARIANT", n))?;
        g.conjuncts(&d.body, &None, &mut inv_conj).map_err(e)?;
    }
    let mut types: Vec<(String, Ty)> = Vec::new();
    // the types inferred from Init's values, which a stored value of another shape widens
    let mut inferred: HashMap<String, Ty> = HashMap::new();
    // Init's constant values, for variables TypeOK does not describe
    let mut init_vals: Option<HashMap<String, Vec<CV>>> = None;
    // the variables an Init branch gives a lazy \cap or \ that raises TLC's error, which TLC
    // raises only on a state the CONSTRAINT keeps, so the variable may have no value
    let mut init_raised: HashSet<String> = HashSet::new();
    if let Some(why) = &args.arena_temps {
        notes.push(format!(
            "the model computes values in its interned arena, so it runs on the CPU only: {why}"
        ));
    }
    // Variables that `Next` never primes (outside `UNCHANGED` of plain state variables or
    // tuples of them) keep their exact `Init` integer range instead of getting an open upper
    // bound and widening to 8+ bits of slack.
    let unchanged_vars = if no_next {
        g.vars.iter().cloned().collect()
    } else {
        unchanged_in_next(&g, next_ast, &next_env)
    };
    for v in &g.vars {
        if let Some(why) = args.dyn_vars.get(v) {
            notes.push(format!(
                "{v}: held as handles into the model's interned arena, so the model runs on the CPU only: {why}"
            ));
            types.push((v.clone(), Ty::Dyn));
            continue;
        }
        let mut found = None;
        for (a, env) in &inv_conj {
            // a bare `v = e` invariant is a claim to check, not a type: its violation must
            // report as one, so `=` counts only inside a disjunction
            if matches!(a, Ast::Bin("=", ..)) {
                continue;
            }
            if let Some(s) = type_set(&g, env, v, a) {
                // an invariant's bounds on the members' integer fields come before the
                // `--int-bits` such a field is otherwise given
                if let Some(t) = bounded_rec_subset(&g, &inv_conj, v, &s).map_err(e)? {
                    notes.push(format!(
                        "{v}: SUBSET of a record set bounded by its members' integer fields in an invariant"
                    ));
                    found = Some(t);
                    break;
                }
                // a set with no encoding of its own, such as `Int \cup {NULL}`, leaves the
                // type to Init and Next, and the invariant is still checked as written
                match Ty::of_set(&s) {
                    Ok(t) => found = Some(t),
                    Err(_)
                        if let Some(t) = bounded_seq_subset(&g, &inv_conj, v, &s).map_err(e)? =>
                    {
                        notes.push(format!(
                            "{v}: SUBSET Seq(...) bounded by its members' lengths in an invariant"
                        ));
                        found = Some(t);
                    }
                    Err(m)
                        if matches!(&s, CV::Sym(x) if matches!(**x, cv::Sym::Cup(_) | cv::Sym::Diff(..) | cv::Sym::Any))
                            || m.contains("has no encoding of its own") =>
                    {
                        notes.push(format!("{v}: the invariant's set has no encoding ({m})"));
                        continue;
                    }
                    Err(m) => bail!("{v}: {m}"),
                }
                break;
            }
        }
        let t = match found {
            // the invariant claims the type, so a value outside it violates that invariant
            Some(mut t) => {
                t.claimed(v);
                if typed_by_key(&g, &inv_conj, v, &mut t) {
                    notes.push(format!(
                        "{v}: the value at a key narrowed by an invariant's `{v}[k] \\in S` or `{v}[k] \\subseteq S`"
                    ));
                }
                t
            }
            None => {
                if init_vals.is_none() {
                    g.rt.restart();
                    let mut brs = g.enumerate(init_ast, &init_env, Cx { init: true, when: rt::When::Init, ..Default::default() }).map_err(|m| init_failed(&format!("{v}: no TypeOK type, and Init does not enumerate before a layout: "), m))?;
                    // a lazy \cap or \ TLC raises an error on gives no value, as TLC evaluates
                    // it only on a state the CONSTRAINT keeps
                    g.materialize_all_assigned(&mut brs).map_err(|m| {
                        init_failed(
                            &format!(
                                "{v}: no TypeOK type, and Init does not enumerate before a layout: "
                            ),
                            m,
                        )
                    })?;
                    // with no state to take a type from, TLC stops on Init's first error
                    if let Some(why) = brs
                        .iter()
                        .map(|b| b.failed.as_ref().map(|f| f.message.as_str()))
                        .collect::<Option<Vec<_>>>()
                        .and_then(|f| f.first().copied())
                    {
                        return Err(init_eval_error(why));
                    }
                    for b in &brs {
                        for (n, x) in &b.assigns {
                            if g.has_deferred_set(x) {
                                init_raised.insert(n.clone());
                            }
                        }
                    }
                    init_vals = Some(
                        init_values(&g, &brs)
                            .into_iter()
                            .map(|(n, vs)| {
                                (n.to_string(), vs.into_iter().map(Cow::into_owned).collect())
                            })
                            .collect(),
                    );
                }
                let vals = init_vals
                    .as_ref()
                    .unwrap()
                    .get(v)
                    .cloned()
                    .unwrap_or_default();
                let mut promote = Promotion {
                    stay: args.int_leaves.clone(),
                    made: BTreeSet::new(),
                    held: args.held_rooms.clone(),
                };
                let mut t = if vals.is_empty()
                    && init_raised.contains(v)
                    && extra.get(v.as_str()).is_none_or(|x| x.is_empty())
                {
                    // no state holds a value for it: Init's raises TLC's error where the
                    // CONSTRAINT keeps the state, and no state is reached where it prunes it
                    notes.push(format!(
                        "{v}: every value Init gives it is a lazy set TLC raises an error on, so no state holds it"
                    ));
                    Ty::Enum(Rc::new(cv::Univ::tagged(Vec::new(), v.clone())))
                } else {
                    let mut t = Ty::infer(v, &vals, extra, args.int_bits, &mut promote).map_err(|m| eyre!("no `{v} \\in S` or `{v} \\subseteq S` conjunct in an invariant to take its type from, and inferring from Init failed: {m}"))?;
                    if unchanged_vars.contains(v)
                        && matches!(t, Ty::Int { hi: None, .. })
                        && !vals.is_empty()
                        && vals.iter().all(|c| matches!(c, CV::Int(_)))
                    {
                        let lo = vals.iter().map(|c| c.as_int().unwrap()).min().unwrap();
                        let hi = vals.iter().map(|c| c.as_int().unwrap()).max().unwrap();
                        t = Ty::Int {
                            lo: Some(lo),
                            hi: Some(hi),
                            lo_e: Edge::Encoding,
                            hi_e: Edge::Encoding,
                        };
                    }
                    t
                };
                promoted.extend(promote.made);
                if typed_by_key(&g, &inv_conj, v, &mut t) {
                    notes.push(format!(
                        "{v}: the value at a key typed by an invariant's `{v}[k] \\in S` or `{v}[k] \\subseteq S`"
                    ));
                }
                notes.push(format!(
                    "{v}: type inferred from Init and widened from Next ({})",
                    describe(&t)
                ));
                inferred.insert(v.clone(), t.clone());
                t
            }
        };
        let mut t = t;
        t.sparsify(v).map_err(e)?;
        if t.holds_sparse() {
            stage::SPARSIFIED.with(|s| s.borrow_mut().insert(v.clone()));
        }
        types.push((v.clone(), t));
    }
    let mut con_conj = Vec::new();
    for n in &constraints {
        let c = checked(&g, &cfg_written, &named, n).ok_or_else(|| undefined("CONSTRAINT", n))?;
        g.conjuncts(c, &None, &mut con_conj).map_err(e)?;
    }
    let mut residual = Vec::new();
    // whether a CONSTRAINT conjunct became a bound, which prunes a successor in its slot
    let mut con_bounds = false;
    // TLC evaluates a constraint's conjuncts in order and stops at the first false one, so a
    // conjunct is a bound only while every one before it is: a bound after a residual conjunct
    // would prune a successor before TLC evaluates that conjunct on it, and narrow the types
    // it is staged under, hiding an error TLC raises there. A bound that sizes its type and
    // stays a conjunct raises no error, so the bounds after it still apply
    let mut opaque = false;
    for (a, env) in &con_conj {
        if g.const_true(env, a) {
            continue;
        }
        let applied = match g.bound_atom(env, a) {
            Some((path, is_len, lo, hi)) if !opaque => Gen::apply_bound(
                &mut types,
                &path,
                is_len,
                (lo, hi),
                Edge::Constraint,
                args.seq_cap_room,
            ),
            _ => Applied::No,
        };
        match applied {
            Applied::Bound => con_bounds = true,
            Applied::Checked => residual.push((*a, env.clone())),
            Applied::No => {
                opaque = true;
                residual.push((*a, env.clone()));
            }
        }
    }
    for (a, env) in &inv_conj {
        if let Some((path, is_len, lo, hi)) = g.bound_atom(env, a) {
            let leaf = Edge::Invariant(leaf_name(&path).into());
            Gen::apply_bound(&mut types, &path, is_len, (lo, hi), leaf, false);
        }
    }
    // Init's values, when Init enumerates before a layout, so an open integer bound covers
    // them; read from its branches, as a copy would hold millions of initial states twice
    let early_brs = match &init_vals {
        Some(_) => Vec::new(),
        None => g
            .enumerate(
                init_ast,
                &init_env,
                Cx {
                    init: true,
                    when: {
                        g.rt.restart();
                        rt::When::Init
                    },
                    ..Default::default()
                },
            )
            .and_then(|mut brs| {
                g.materialize_all_assigned(&mut brs)?;
                Ok(brs)
            })
            .unwrap_or_default(),
    };
    let init_cvs: HashMap<&str, Vec<Cow<CV>>> = match &init_vals {
        Some(m) => m
            .iter()
            .map(|(n, vs)| (n.as_str(), vs.iter().map(Cow::Borrowed).collect()))
            .collect(),
        None => init_values(&g, &early_brs),
    };
    // while the invariant bounds are still claimed, so an initial state past one is encoded
    // and reported as the violation TLC reports, whatever the CONSTRAINT
    for (n, t) in &mut types {
        if let Some(vals) = init_cvs.get(n.as_str()) {
            let vals: Vec<&CV> = vals.iter().map(|c| &**c).collect();
            t.fit_init(int_bits, n, &vals, &mut notes);
        }
    }
    // Init is enumerated again below, once the layout is known
    drop(init_cvs);
    drop(early_brs);
    g.restore_fn_norms(pre_infer_fn_snap);
    // a CONSTRAINT conjunct checked at run time prunes a successor before its invariants
    // are checked, where TLC checks them first; a successor widened past an invariant bound
    // could then be pruned and its violation missed, so the bounds stay as written (or as
    // far as Init's values) and such a successor stops the run as an overflow
    if !residual.is_empty() {
        types.iter_mut().for_each(|(_, t)| t.unclaim());
    }
    for (n, t) in &mut types {
        t.close(int_bits, args.seq_words, args.set_cap, n, &mut notes)
            .map_err(e)?;
        // after `close`, so the slack an open side gets still counts from the invariant's
        // bound rather than from past it
        t.widen(int_bits, reach, &mut notes);
    }
    let mut type_lines: Vec<String> = types
        .iter()
        .map(|(n, t)| format!("{n}: {}", describe(t)))
        .collect();
    let mut layout = Layout::build(&types).map_err(e)?;
    layout.arena_temps = args.arena_temps.clone();
    g.layout = Some(layout);

    // the cfg's VIEW, staged over `s` once the state's layout is known
    let view_def = match &cfg.view {
        None => None,
        Some(n) => {
            let d = match g.cfg_binding(n) {
                act::CfgBinding::JavaMethod(_) => {
                    return Err(config_error(format!(
                        "The view function {n} cannot be a constant."
                    )));
                }
                act::CfgBinding::Skipped(m) => {
                    bail!("VIEW {n}: defined in module {m}, which the generator skips");
                }
                act::CfgBinding::Def(d) => d,
                act::CfgBinding::Undefined => {
                    bail!("VIEW {n}: the view function is not defined in the specification");
                }
            };
            // the cfg's `n <- m` makes m the view, as TLC evaluates it; `check_substitutions`
            // refuses a chain of them
            let r = g.subst.get(n.as_str()).map_or(n.as_str(), String::as_str);
            // a module-scoped override (`<-[M]`) of the view's own definition does not reach
            // TLC's view, which takes the body as the module wrote it
            let written = view_written
                .as_deref()
                .filter(|w| !std::ptr::eq(*w, d) && w.params.is_empty())
                // a cfg value is the view's value, which TLC rejects as a constant
                .filter(|_| !g.consts.contains_key(r));
            let d = written.unwrap_or(d);
            if !d.params.is_empty() {
                bail!("VIEW {n} takes arguments");
            }
            // TLC replaces each constant definition by its value before it looks the view up,
            // and rejects a value, but leaves a numeral or string literal a definition, and
            // `n <- m` binds n to m's definition, which that replacement never reaches
            let kept = !g.consts.contains_key(r)
                && (r != n.as_str() || matches!(d.body, Ast::Num(_) | Ast::Str(_)));
            // staged by name, so a cfg value or substitution for it applies as anywhere else,
            // unless a scoped override replaced the body TLC takes
            let body: &'static Ast = Box::leak(Box::new(match written {
                Some(w) => w.body.clone(),
                None => Ast::Ident(n.clone()),
            }));
            Some((n.as_str(), body, kept))
        }
    };
    if let Some((_, body, _)) = view_def {
        g.view_norms = Some(g.compute_view_norms(body));
    }
    let mut view = match view_def {
        None => None,
        Some((n, body, kept)) => {
            let (code, line) =
                view_code(&g, n, body, kept, (int_bits, args.seq_words), &mut notes)?;
            type_lines.push(line);
            notes.push(format!(
                "VIEW {n}: states are fingerprinted by their view, so the first state found with each view stands for it, as in TLC; where states with one view differ in their successors, invariants or deadlock, which one is kept, and so the counts and verdict, depends on the exploration order, which follows TLC's on the CPU in exact storage and in the GPU's ordered frontier for step checks; ordinary parallel GPU insertion fixes no order"
            ));
            Some(code)
        }
    };

    let mut sym_gens = Vec::new();
    let canon = match &cfg.symmetry {
        None => None,
        Some(n) => {
            let d = g
                .defs
                .get(n.as_str())
                .ok_or_else(|| undefined("SYMMETRY", n))?;
            let few = g
                .sym_few(&None, &d.body)
                .map_err(|m| eyre!("SYMMETRY {n}: {m}"))?;
            if few.is_some() {
                // TLC warns that the set "contains less than two elements" and checks
                // every state, though its one member may be a permutation other than
                // the identity
                notes.push(format!(
                    "SYMMETRY {n}: the set has fewer than two elements, so TLC checks without symmetry"
                ));
                None
            } else {
                let mut gens = Vec::new();
                g.sym_gens(&None, &d.body, &mut gens)
                    .map_err(|m| eyre!("SYMMETRY {n}: {m}"))?;
                // For `Ty::Dyn` variables under non-trivial SYMMETRY, verify their `TypeOK`
                // set (closed under the symmetry group) is pairwise comparable in TLC so
                // `canon` never silently orders incomparable arena handles
                if !args.dyn_vars.is_empty() {
                    let dyn_group = sym::group(&gens).map_err(e)?;
                    for v in args.dyn_vars.keys() {
                        let ok = inv_conj.iter().any(|(a, env)| {
                            !matches!(a, Ast::Bin("=", ..))
                                && type_set(&g, env, v, a).is_some_and(|s| {
                                    <stage::Gen>::cv_set_comparable_under(&s, &dyn_group)
                                })
                        });
                        if !ok {
                            bail!(
                                "{v}: SYMMETRY over interned handles whose values (and symmetric images) are not proven pairwise comparable in TLC is not supported"
                            );
                        }
                    }
                }
                let c = sym::canon(g.layout.as_ref().unwrap(), &gens).map_err(e)?;
                notes.push(match c.walk {
                    sym::Walk::Whole { order } => format!(
                        "SYMMETRY {n}: fingerprints the least of each state's {order} images"
                    ),
                    sym::Walk::Factored { .. } => format!(
                        "SYMMETRY {n}: fingerprints the least of each state's {} images, found factor by factor over {} images, as its symmetry sets meet in no variable",
                        c.walk.order(),
                        c.walk.images()
                    ),
                });
                sym_gens = gens;
                Some(c.src)
            }
        }
    };
    if let (Some((vn, body, _)), Some(sn)) = (view_def, &cfg.symmetry)
        && canon.is_some()
    {
        if !live.temporal.is_empty() || !live.inits.is_empty() || !live.actions.is_empty() {
            bail!(
                "VIEW {vn} together with SYMMETRY {sn} and temporal PROPERTIES is not supported in compiled mode"
            );
        }
        let fixed = sym::fixed_vars(g.layout.as_ref().unwrap(), &sym_gens).map_err(e)?;
        if crate::startup::view_uses_unfixed_or_runtime(&g, body, &fixed) {
            bail!(
                "VIEW {vn} together with SYMMETRY {sn} is not supported: TLC fingerprints the view of each orbit's least state in its value order, which the generator's symmetry reduction does not reproduce"
            );
        }
    }

    // the cfg's INVARIANTs, then its `[]P` PROPERTIES, in the order TLC checks them
    let inv_list: Vec<(String, &Ast, Env)> = cfg
        .invariants
        .iter()
        .map(|n| {
            (
                n.clone(),
                checked(&g, &cfg_written, &named, n).unwrap(),
                None,
            )
        })
        .chain(prop_invs.iter().cloned())
        .collect();

    // Init: constant, enumerated now
    g.rt.restart();
    let reads_before_init = g.rt.reads();
    let init_brs = g
        .enumerate(
            init_ast,
            &init_env,
            Cx {
                init: true,
                init_copies: true,
                when: rt::When::Init,
                ..Default::default()
            },
        )
        .map_err(|m| init_failed("", m))?;
    // a VIEW staged before Init stored its sets read them as listed
    let mut reps_moved = g.settle_var_set_reps(g.branch_set_reps(&init_brs));
    g.promote_init_fn_norms(&init_brs);
    // what Init printed and set, each once though branches share it, then what the CONSTRAINT
    // and invariants evaluated on its states did, which the model replays as a run starts
    let mut start: Vec<(u64, rt::Start)> = Vec::new();
    let mut started = BTreeSet::new();
    let mut init = Vec::new();
    let mut init_at = Vec::new();
    let mut init_pruned = Vec::new();
    // monotonic count of states Init has emitted so far (including equal states from
    // separate branches, as TLC increments its generated count for every Init emission), which
    // gives each kept state, pruned failure and Init effect its place in Init's order
    let mut emitted: u64 = 0;
    // Init's branches can repeat a state, and Init is a set of states: kept once, in the
    // order first reached, so the search finds the same levels. One branch repeats none, as
    // the members of the set its last conjunct ranges over are distinct, so a set of millions
    // is not held twice. TLC's simulator keeps each emission instead ([`InitStream::Emitted`])
    let stream = InitStream::of(args);
    let mut seen = HashSet::new();
    let one_branch = init_brs.iter().filter(|b| !b.dead).count() == 1;
    let lay = g.layout.as_ref().unwrap();
    // the packed views of the initial states listed so far
    let mut init_views: HashSet<Vec<u64>> = HashSet::new();
    // whether Init lists the states that share an earlier state's view: only TLC's second pass
    // over Init, after a temporal atom raises on an initial state, checks them
    let view_copies = !live.state.is_empty();
    let mut init_error = None;
    let init_reads = g.rt.reads() > reads_before_init;
    let sets_before_checks = g.rt.sets();
    // TLC checks each initial state's CONSTRAINT and invariants as Init finds it, so they read
    // the registers as Init's effects up to that state and the checks before it left them
    g.rt.restart();
    // the Init branch that raises TLC's error after the states before it
    let mut cut = None;
    let mut kept_after_pruned_fail = false;
    let mut pruned_init_reads = false;
    let mut init_constraint_reads = false;
    let mut init_view_reads = false;
    'brs: for (i, b) in init_brs.iter().enumerate() {
        if !b.pre.is_empty() || !b.post.is_empty() {
            bail!("Init has a guard that is not constant");
        }
        // the branch's effects run once TLC has checked the states emitted before it
        let fx_at = emitted.min(u32::MAX as u64) as u32;
        for x in b.effects.start() {
            if started.insert(x.id) {
                g.rt.replay(x);
                start.push((u64::from(fx_at), x.clone()));
            }
        }
        // an Init that fails an Assert or a range check is a TLC error, not a state; Init is
        // constant, so a check that fails is constant false. TLC stops on it where no initial
        // state came before it, since an earlier one's failed invariant would be reported first
        if let Some((c, _)) = b.checks.first() {
            let raised = b.checks.iter().find_map(|(c, k)| match k {
                stage::Kind::Assert if c.is_false() => {
                    Some("the first argument of Assert evaluated to FALSE")
                }
                stage::Kind::Error(_) if c.is_false() => {
                    Some(b.failed.as_ref().map(|f| f.message.as_str()).unwrap_or(
                        "an evaluation error, such as a function applied outside its domain",
                    ))
                }
                _ => None,
            });
            let Some(why) = raised else {
                bail!("Init raises a check that may fail: {c}");
            };
            if emitted == 0 {
                flush_init_prints(&g.builtins, start.iter().map(|(_, x)| x));
                return Err(init_eval_error(why));
            }
            // TLC checks each initial state as Init finds it, so the run checks the states
            // before this branch and then stops on its error, as TLC's -continue does after
            // their violations
            notes.push(
                "Init raises TLC's error after its first initial states, so the run checks those and then stops on it, as TLC does".to_string(),
            );
            init_error = Some(InitStop::Eval(format!("{INIT_FAILED}{why}")));
            cut = Some(i);
            break 'brs;
        }
        // a branch false after its effects ran is no state, though TLC ran them
        if b.dead {
            if !b.err_at.is_empty() {
                bail!("Init raises a check that may fail before a false conjunct");
            }
            continue;
        }
        for mut assigns in b.init_states() {
            // TLC checks that Init assigns every variable before applying CONSTRAINT; a deferred
            // lazy \cap or \ satisfies that check only for its own variable
            for (n, _) in &lay.vars {
                match assigns.get(n) {
                    Some(v) if g.const_cv_ref(v).is_some() => {}
                    Some(v) if g.has_deferred_set(v) && <stage::Gen>::is_const_or_deferred(v) => {}
                    _ => bail!("Init leaves {n} unassigned or not constant"),
                }
            }
            let mut words = vec![0u64; lay.words];
            // TLC evaluates an initial state's CONSTRAINT before it fingerprints the state; with
            // none there is nothing to evaluate it in, which spares an Init of millions of
            // states a copy of each
            let mut cx = (!constraints.is_empty()).then(|| Cx {
                init: true,
                when: rt::When::InitState,
                assigns: assigns.clone().into_owned(),
                pre_fingerprint: true,
                ..Default::default()
            });
            let at = emitted.min(u32::MAX as u64) as u32;
            emitted = emitted.saturating_add(1);
            let mut ok = true;
            let reads = g.rt.reads();
            // TLC's error evaluating a CONSTRAINT on this state, which ends Init as one Init
            // raises
            let mut raised = None;
            for c in &constraints {
                // TLC stops at the first CONSTRAINT that is false, so the ones after it never
                // fail
                if !ok {
                    break;
                }
                let Some(cx) = cx.as_mut() else {
                    unreachable!("made for every CONSTRAINT")
                };
                match g.ev(cx, &None, checked(&g, &cfg_written, &named, c).unwrap()) {
                    Ok(V::C(CV::Bool(x))) => ok &= x,
                    // a constant that is no Boolean is TLC's error evaluating the CONSTRAINT,
                    // after any check staged before it, which raises below
                    Ok(V::C(_)) if cx.always_raises().is_none() => {
                        raised =
                            Some("TLC expected a boolean value, but did not find one".to_string());
                        break;
                    }
                    Ok(V::C(_)) => {}
                    Err(m) => match cv::eval_message(&m) {
                        Some(why) => {
                            raised = Some(why.to_string());
                            break;
                        }
                        None => return Err(e(m)),
                    },
                    Ok(v) => bail!("constraint {c} on an initial state is not constant: {v:?}"),
                }
                // the state is constant, so a check left is a false one, raised where it raises
                if let Some(k) = cx.always_raises() {
                    raised = Some(
                        match k {
                            stage::Kind::Assert => {
                                "the first argument of Assert evaluated to FALSE"
                            }
                            _ => {
                                "an evaluation error, such as a function applied outside its domain"
                            }
                        }
                        .to_string(),
                    );
                    break;
                }
            }
            if g.rt.reads() > reads && !init.is_empty() {
                init_constraint_reads = true;
            }
            // the CONSTRAINT's effects on this state, which TLC's -dfid does only once Init
            // is computed
            start.extend(
                cx.as_mut()
                    .map(|cx| cx.effects.take_start())
                    .unwrap_or_default()
                    .into_iter()
                    .map(|x| (u64::from(at) | rt::CHECK_EFFECT, x)),
            );
            if let Some(why) = raised {
                // TLC's --simulate checks a state's invariants before its CONSTRAINT, so where an
                // invariant could fail or run effects on this state, a CONSTRAINT error in the
                // search's order would hide that violation there
                let constraint_error = init_invariants_may_fail(&g, &assigns, &inv_list, lay);
                // TLC's -dfid and -simulate compute all of Init before they check a state
                let later_init = later_init_acts(&init_brs[i + 1..], &started);
                if at == 0 {
                    let cut = InitCut {
                        constraint_error,
                        later_init,
                        ..InitCut::default()
                    };
                    if cut != InitCut::default() {
                        meta::init_cut(cut);
                    }
                    flush_init_prints(&g.builtins, start.iter().map(|(_, x)| x));
                    return Err(init_eval_error(&why));
                }
                // as an Init branch that raises after the first initial states
                notes.push(
                    "a CONSTRAINT raises TLC's error on an initial state after the first, so the run checks those and then stops on it, as TLC does".to_string(),
                );
                // TLC's -continue, like its search, stops Init here, so only the modes that
                // compute all of Init first meet what its later branches do
                let left_out = InitCut {
                    constraint_error,
                    whole_init: later_init,
                    ..InitCut::default()
                };
                if left_out != InitCut::default() {
                    meta::init_cut(left_out);
                }
                init_error = Some(InitStop::Constraint(format!("{INIT_FAILED}{why}")));
                cut = Some(i + 1);
                break 'brs;
            }
            if let Some((c, _)) = cx.as_ref().and_then(|cx| cx.checks.first()) {
                bail!("a CONSTRAINT on an initial state raises a check that may fail: {c}");
            }
            // TLC fingerprints an initial state the CONSTRAINT keeps, which evaluates any lazy
            // \cap or \ it holds; one it prunes keeps them lazy for the invariants it still checks
            let mut lazy_raises = false;
            if assigns.values().any(|v| g.has_deferred_set(v)) {
                let mut m = Cx {
                    init: true,
                    assigns: assigns.clone().into_owned(),
                    ..Default::default()
                };
                match g.materialize_assigned(&mut m) {
                    Ok(None) => {
                        assigns = std::borrow::Cow::Owned(m.assigns);
                    }
                    // under a VIEW TLC fingerprints the view, so the set raises its error only
                    // where something reads it
                    Ok(Some(why)) if ok && view_def.is_some() => bail!(
                        "an initial state the CONSTRAINT keeps holds a lazy \\cap or \\ that raises TLC's error when evaluated ({why}), which TLC under the VIEW stores unevaluated"
                    ),
                    Ok(Some(why)) if ok => {
                        if at == 0 {
                            return Err(init_eval_error(&why));
                        }
                        notes.push(
                            "Init raises TLC's error after its first initial states, so the run checks those and then stops on it, as TLC does".to_string(),
                        );
                        // TLC's -dfid fingerprints the state only once all of Init is computed
                        // and the states before it checked, and its -simulate never does
                        meta::init_cut(InitCut {
                            whole_init: true,
                            ..InitCut::default()
                        });
                        init_error = Some(InitStop::Eval(format!("{INIT_FAILED}{why}")));
                        cut = Some(i + 1);
                        break 'brs;
                    }
                    Err(m) if ok => return Err(init_failed("", m)),
                    // TLC never fingerprints a pruned initial state, so a lazy set whose
                    // enumeration fails stays unevaluated unless a failing invariant needs to
                    // print the state
                    Ok(Some(_)) | Err(_) => lazy_raises = true,
                }
            }
            if !lazy_raises {
                for (n, _) in &lay.vars {
                    if !assigns.get(n).is_some_and(|v| g.const_cv_ref(v).is_some()) {
                        bail!("Init leaves {n} unassigned or not constant")
                    }
                }
            }
            // an initial state the CONSTRAINT prunes need not fit bounds the CONSTRAINT set,
            // but TLC still checks the invariants and the PROPERTIES' initial-state conjuncts
            // on it, so what fails is recorded for the run to report: every false invariant up
            // to the first that raises, as TLC's -continue reports each on an initial state,
            // else the first PROPERTY conjunct that fails
            if !ok {
                // whether the check fails on the state: Some(true) where evaluating it raises
                // TLC's error, which a value that is no Boolean is too
                let mut fails = |what: &str, env: &Env, p: &Ast| -> Result<Option<bool>> {
                    // TLC does not fingerprint an initial state the CONSTRAINT prunes
                    let mut cx = Cx {
                        init: true,
                        when: rt::When::InitState,
                        assigns: assigns.clone().into_owned(),
                        pre_fingerprint: true,
                        ..Default::default()
                    };
                    let reads = g.rt.reads();
                    let held = g.ev(&mut cx, env, p);
                    if !cx.effects.take_start().is_empty() {
                        bail!(
                            "{what} runs TLC's TLCSet, Print or PrintT on an initial state the \
                             CONSTRAINT prunes: TLC runs those effects in Init's order and stops on \
                             a failing invariant unless -continue is set, which is not supported"
                        );
                    }
                    if g.rt.reads() > reads && !init.is_empty() {
                        pruned_init_reads = true;
                    }
                    // the state's values are constants, so a check that is simply false, such
                    // as a failed Assert's, is one TLC raises evaluating it
                    let raised = cx.always_raises().is_some();
                    match held {
                        _ if raised => Ok(Some(true)),
                        Ok(V::C(CV::Bool(x))) if cx.checks.is_empty() => Ok((!x).then_some(false)),
                        Ok(V::C(_)) if cx.checks.is_empty() => Ok(Some(true)),
                        Err(m) if m.starts_with(EVAL_ERROR) => Ok(Some(true)),
                        Ok(v) => bail!(
                            "{what} on an initial state the CONSTRAINT prunes, which TLC checks, is not a constant boolean: {v:?}"
                        ),
                        Err(m) => bail!(
                            "{what} on an initial state the CONSTRAINT prunes, which TLC checks: {m}"
                        ),
                    }
                };
                // the state's first failure comes first, so a run that stops reports it alone
                let mut failed = Vec::new();
                for (j, (n, p, env)) in inv_list.iter().enumerate() {
                    if let Some(error) = fails(&format!("invariant {n}"), env, p)? {
                        failed.push(InitFail::Invariant { at: j, error });
                        if error {
                            break;
                        }
                    }
                }
                if failed.is_empty() {
                    for (k, (n, a)) in live.inits.iter().enumerate() {
                        let at = &live.state[*a];
                        if let Some(error) = fails(&format!("PROPERTY {n}"), &at.env, at.ast)? {
                            failed.push(InitFail::Property { at: k, error });
                            break;
                        }
                    }
                }
                if !failed.is_empty() {
                    if lazy_raises {
                        bail!(
                            "an invariant fails on an initial state the CONSTRAINT prunes that holds a lazy \\cap or \\ TLC cannot evaluate, which TLC evaluates printing the state"
                        );
                    }
                    let vals: Vec<CV> = lay
                        .vars
                        .iter()
                        .map(|(n, _)| match assigns.get(n).and_then(|x| g.const_cv(x)) {
                            Some(c) => c,
                            None => unreachable!("checked constant above"),
                        })
                        .collect();
                    init_pruned.extend(failed.into_iter().map(|fail| InitPruned {
                        fail,
                        at,
                        vals: vals.clone(),
                    }));
                }
                // TLC's exhaustive search stops Init at an initial state whose invariant raises
                // an error, even under -continue, but `-dfid` computes all of Init first and a
                // conformance check stops nowhere, so the later states stay listed and the
                // search stops at this one in Init's order
                continue;
            }
            // TLC fingerprints an initial state the CONSTRAINT keeps, by its view when the cfg
            // has one, and stops on a value it cannot fingerprint with an error whose exit code
            // depends on where its sort fails, which the generator does not reproduce
            if view_def.is_none() || canon.is_some() {
                for (n, _) in &lay.vars {
                    if let Some(v) = assigns.get(n).and_then(|x| g.const_cv_ref(x))
                        && g.unfingerprintable_cv(&v)
                    {
                        bail!(
                            "an initial state gives {n} the value {v}, which TLC cannot fingerprint (a set it cannot enumerate, or whose members it cannot compare), so TLC stops computing the initial states with an error the generator does not reproduce"
                        );
                    }
                }
            }
            // TLC fingerprints an initial state the CONSTRAINT keeps, so it evaluates the view
            // there and stops where that raises; the search keeps the first state of each view
            if let (Some((n, body, _)), Some(vc), InitStream::Search) = (view_def, &view, stream) {
                let mut cx = Cx {
                    init: true,
                    assigns: assigns.clone().into_owned(),
                    ..Default::default()
                };
                // on an initial state every check is constant, so one left is one that fails,
                // such as a false Assert
                let reads = g.rt.reads();
                let ev = match g.ev(&mut cx, &None, body) {
                    _ if vc.ok.is_false() => Err(cv::eval_error("it fails on every state".into())),
                    Ok(ref v) if g.const_cv(v).is_some() && !cx.checks.is_empty() => {
                        Err(cv::eval_error(format!("a check fails: {}", cx.checks[0].0)))
                    }
                    r => r,
                };
                if g.rt.reads() > reads && !init.is_empty() {
                    init_view_reads = true;
                }
                match ev {
                    Ok(v) if let Some(v) = g.const_cv(&v) => {
                        let mut vw = vec![0u64; vc.words];
                        g.pack_const(&vc.lay, &v, &mut vw)
                            .map_err(|m| eyre!("VIEW {n} of an initial state: {m}"))?;
                        // fingerprinting the initial state's view normalizes any cached function
                        // returned in its value before invariants or later states run
                        let mut always = Vec::new();
                        let mut cond = Vec::new();
                        for (id, c) in cx.fn_origins.flatten() {
                            if c {
                                cond.push(id);
                            } else {
                                always.push(id);
                            }
                        }
                        if let Some(norms) = cx.fn_norms.as_deref() {
                            for (id, rec) in norms {
                                if rec.sure.iter().any(|p| p.is_empty()) {
                                    always.push(id.clone());
                                } else {
                                    cond.push(id.clone());
                                }
                            }
                        }
                        g.promote_view_fn_norms(&always, &cond, true).map_err(e)?;
                        // TLC checks nothing more of a state whose view it has seen; its
                        // emission is counted and its effects keep their place
                        if !init_views.insert(vw) && !view_copies {
                            continue;
                        }
                    }
                    // TLC stops here, once the initial states before this one are checked
                    Err(m) if m.starts_with(cv::EVAL_ERROR) => {
                        notes.push(format!(
                            "VIEW {n}: evaluating it on an initial state fails ({}), so the run stops there, as TLC does",
                            cv::unmarked(&m)
                        ));
                        // TLC's -dfid evaluates the VIEW only once all of Init is computed
                        if later_init_acts(&init_brs[i + 1..], &started) {
                            meta::init_cut(InitCut {
                                whole_init: true,
                                ..InitCut::default()
                            });
                        }
                        init_error = Some(InitStop::View);
                        cut = Some(i + 1);
                        break 'brs;
                    }
                    Err(m) => bail!("VIEW {n} of an initial state: {m}"),
                    Ok(v) => bail!("VIEW {n} of an initial state is not constant: {v:?}"),
                }
            }
            for (n, l) in &lay.vars {
                let Some(raw) = assigns.get(n) else {
                    unreachable!()
                };
                g.record_var(n, raw);
                let Some(v) = g.const_cv_ref(raw) else {
                    unreachable!()
                };
                g.pack_const(l, &v, &mut words).map_err(e)?;
            }
            if stream == InitStream::Emitted || one_branch || seen.insert(words.clone()) {
                if !init_pruned.is_empty() {
                    kept_after_pruned_fail = true;
                }
                init.push(words);
                init_at.push(at);
            }
        }
    }
    // Init has now recorded every empty-function form stored by initial states; if nothing
    // before this point depended on `seen`, `untracked` or `EMPTY_FORMS`, expose Init's forms
    // before staging Next, invariants and liveness so the pass settles without a full restage
    // when Next adds no further form
    if !g.read_seen.get() && !cv::empty_was_read() && view_def.is_none() && init_pruned.is_empty() {
        let s = g.seen.borrow().clone();
        let u = s.untracked();
        g.untracked = u.repr();
        cv::set_empty_forms(u);
        *init_seen = Some(s);
    }
    // TLC never evaluates the branches from the one that raised its error
    let mut init_brs = init_brs;
    if let Some(i) = cut {
        init_brs.truncate(i);
    }
    if let Some(vc) = &view {
        g.promote_view_fn_norms(&vc.fn_always, &vc.fn_cond, !init.is_empty())
            .map_err(e)?;
    }

    // Init is evaluated whole before the checks of its states, where TLC evaluates the
    // CONSTRAINT on each state before it finds the next, or before a later branch of Init
    // turns out false
    let several_inits = init_brs.iter().map(Cx::init_count).sum::<usize>() > 1;
    // the kept states' invariants are staged below, and may write too
    let init_checks_set = g.rt.sets() > sets_before_checks;
    let init_brs: Vec<Cx> = init_brs.into_iter().filter(|b| !b.dead).collect();
    // under VIEW, state variables omitted from the view are not fingerprinted by TLC; a
    // variable whose every Init branch assigns a flat set (and whose every Next branch keeps
    // it flat, verified right after Next) still enumerates in TLC value order without repeats
    if g.has_view {
        let live_init: Vec<&Cx> = init_brs.iter().filter(|b| b.failed.is_none()).collect();
        if !live_init.is_empty() {
            let flat: BTreeSet<String> = g
                .vars
                .iter()
                .filter(|v| {
                    live_init.iter().all(|b| {
                        matches!(
                            b.assigned_sets.get(*v),
                            Some(
                                stage::AssignedSet::Built(_)
                                    | stage::AssignedSet::LazyFlat
                                    | stage::AssignedSet::Normalized
                            )
                        )
                    })
                })
                .cloned()
                .collect();
            *g.view_flat_vars.borrow_mut() = flat;
        }
    }
    let init_sets = start
        .iter()
        .any(|(_, x)| matches!(x.what, rt::StartKind::Set(..)));

    // which invariants run TLC's operators on a successor, which its slot's checks of a pruned
    // successor cannot, and whether the CONSTRAINT or one of them does, so the residual
    // CONSTRAINT is staged on the packed successor, where its effects and theirs run in the
    // order TLC runs them, rather than on each slot's values
    let prunes = !residual.is_empty() || !action_constraints.is_empty() || g.cdot;
    let inv_rt: Vec<bool> = inv_list
        .iter()
        .map(|(_, body, env)| {
            if !prunes {
                return false;
            }
            let (res, used_rt) = g.pure_probe(|pg| {
                let mut cx = Cx::on("s");
                cx.when = rt::When::Successor;
                pg.ev(&mut cx, env, body)
            });
            used_rt
                || (matches!(res, Err(ref m) if m == const_eval::PURE_EFFECT_REFUSAL)
                    && g.reaches_rt_ops(body, env))
        })
        .collect();
    let rt_checks = !residual.is_empty()
        && (inv_rt.iter().any(|&x| x) || {
            let (res, used_rt) = g.pure_probe(|pg| stage_rt_constraint(pg, &residual));
            used_rt
                || (matches!(res, Err(ref e) if e.to_string() == const_eval::PURE_EFFECT_REFUSAL)
                    && residual.iter().any(|(a, env)| g.reaches_rt_ops(a, env)))
        });
    if rt_checks && !action_constraints.is_empty() {
        bail!(
            "an ACTION_CONSTRAINT with a CONSTRAINT or invariant that runs TLC's TLCGet, TLCSet, \
             Print or PrintT is not supported: the CONSTRAINT then runs after the \
             ACTION_CONSTRAINT, where TLC runs it first"
        );
    }

    // Next: one slot per branch
    let mut cx = Cx::on("s");
    cx.when = rt::When::Next;
    // TLC names Next's actions after the cfg's NEXT until it splits Next at another operator
    if let (None, Some(n)) = (&cfg.spec, &cfg.next) {
        cx.act.enter(g.resolved(n));
    }
    // how each variable's set is held comes from the values the staged Init and Next store
    // in it: Next is staged again, from the same runtime state, while a read it staged
    // assumed another representation than its own writes then gave
    let reads_before_next = g.rt.reads();
    let rt_snap = g.rt.snap();
    let fn_snap = g.snap_fn_norms();
    let mut brs;
    let mut restaged = 0;
    loop {
        g.actions.borrow_mut().clear();
        g.dead_actions.borrow_mut().clear();
        g.view_flat_deps.borrow_mut().clear();
        g.view_flat_flow.borrow_mut().clear();
        g.branch_work.set(0);
        g.note_action(&cx);
        brs = if no_next {
            // TLC's TLC_STATES_AND_NO_NEXT_ACTION, raised on the first state it would explore
            let mut b = cx.clone();
            b.checks
                .push(("false".into(), stage::Kind::Error(Raise::Core)));
            b.failed = Some(stage::BranchFailure::core(NO_NEXT.into()));
            b.label.push("(no next-state action)".into());
            vec![b]
        } else {
            // a lazy \cap or \ a successor holds is evaluated after its constraints, below
            g.enumerate(next_ast, &next_env, cx.clone()).map_err(e)?
        };
        if !g.settle_var_set_reps(g.branch_set_reps(&brs)) {
            break;
        }
        reps_moved = true;
        restaged += 1;
        // each restage moves some variable, or some place inside one, up a lattice of
        // height three
        if restaged > 3 * g.set_rep_places() {
            bail!("the representations of the sets the state variables store did not settle");
        }
        g.rt.restore(&rt_snap);
        g.restore_fn_norms(fn_snap.clone());
    }
    // under VIEW, close the inductive flatness proof for state variables whose enumeration
    // relied on `view_flat_vars`: any variable that any live Next branch leaves unflat (or
    // whose flatness flowed from one) cannot be guaranteed normalized in TLC
    if g.has_view {
        let init_flat = g.view_flat_vars.borrow().clone();
        let live_next: Vec<&Cx> = brs
            .iter()
            .filter(|b| !b.dead && b.failed.is_none())
            .collect();
        let mut unflat: BTreeSet<String> = g
            .vars
            .iter()
            .filter(|v| {
                !init_flat.contains(*v)
                    || live_next.iter().any(|b| {
                        !matches!(
                            b.assigned_sets.get(*v),
                            Some(
                                stage::AssignedSet::Built(_)
                                    | stage::AssignedSet::LazyFlat
                                    | stage::AssignedSet::Normalized
                            )
                        )
                    })
            })
            .cloned()
            .collect();
        let flow = g.view_flat_flow.borrow();
        loop {
            let mut changed = false;
            for (v, deps) in flow.iter() {
                if !unflat.contains(v) && deps.iter().any(|u| unflat.contains(u)) {
                    unflat.insert(v.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        drop(flow);
        // refine `view_flat_vars` to the exact inductively-flat subset before invariants /
        // liveness `ENABLED` walks run
        g.view_flat_vars
            .borrow_mut()
            .retain(|v| !unflat.contains(v));
        for v in g.view_flat_deps.borrow().iter() {
            if unflat.contains(v) {
                bail!(
                    "enumerating state variable {v} where TLC's normalization cannot be guaranteed (under VIEW or \\cdot)"
                );
            }
        }
    }
    // the VIEW is staged again once its reads assume how the variables' sets are held
    if reps_moved && let Some((n, body, kept)) = view_def {
        let (code, _) = view_code(
            &g,
            n,
            body,
            kept,
            (int_bits, args.seq_words),
            &mut Vec::new(),
        )?;
        view = Some(code);
    }
    // no family loop level may span multiple slots, as each slot walks its loop in full before
    // the next slot runs
    {
        let mut seen_levels: std::collections::HashSet<usize> = Default::default();
        for b in &brs {
            for l in &b.family {
                if !seen_levels.insert(l.id) {
                    bail!(
                        "internal error: a runtime loop level was split across multiple action slots"
                    );
                }
            }
        }
    }
    let actions = g.actions.take();
    let dead_actions = g.dead_actions.take();
    let mut slots = Vec::new();
    let mut incomplete = Vec::new();
    let mut failing = Vec::new();
    let mut probes = BTreeSet::new();
    // variables assigned a deferred lazy \cap or \ under a runtime CONSTRAINT that either
    // could not be packed or added runtime fingerprint checks: the runtime CONSTRAINT and
    // pruned invariant effects read packed state `t` and must not read these variables
    let mut rt_lazy_unpacked: BTreeSet<String> = BTreeSet::new();
    let mut rt_lazy_checked: BTreeSet<String> = BTreeSet::new();
    for mut b in brs {
        // TLC raises an error before evaluating the guards and effects after it, so an error
        // that precedes some of the branch's guards or effects gets a slot of its own under
        // only the guards and effects before it
        let full = (
            b.pre.len(),
            b.post.len(),
            b.family.len(),
            b.effects.run().len(),
        );
        let mut at: BTreeMap<(usize, usize, usize, usize), Errs> = BTreeMap::new();
        for (ok, np, nq, nf, ne, k, check_ix) in &b.err_at {
            if b.dead || (*np, *nq, *nf, *ne) != full {
                let composed = b.composed_from.is_some_and(|c| c <= *check_ix);
                at.entry((*np, *nq, *nf, *ne)).or_default().push((
                    ok.clone(),
                    k.stopping(),
                    composed,
                    *check_ix,
                ));
            } else if *k == stage::Kind::Truncated
                && let Some((_, ck)) = b.checks.get_mut(*check_ix)
                && *ck == stage::Kind::Truncated
            {
                *ck = k.stopping();
            }
        }
        let mut early_probes = Vec::new();
        let mut min_pre = b.pre.len();
        for ((np, nq, nf, ne), mut oks) in at {
            oks.sort_by_key(|(_, _, composed, check_ix)| (*composed, *check_ix));
            let oks = with_witnesses(&b, oks);
            // for a live family slot, an error inside a loop level (nf > 0) stays inline on
            // the slot rather than splitting into a separate probe slot that would scan the
            // whole domain before earlier members' successors are built and checked
            if !b.dead && nf > 0 && ne == b.effects.run().len() {
                min_pre = min_pre.min(np);
                early_probes.push(crate::model::EarlyProbe {
                    family_len: nf,
                    guards: b.pre[..np].iter().chain(&b.post[..nq]).cloned().collect(),
                    checks: oks
                        .into_iter()
                        .map(|(c, k, _, check_ix)| (c, k, check_ix))
                        .collect(),
                });
                continue;
            }
            let fkey: Vec<(String, String, String)> = b.family[..nf]
                .iter()
                .map(|l| (l.cur.clone(), l.has.clone(), l.next.clone()))
                .collect();
            let key = (
                b.pre[..np].to_vec(),
                b.post[..nq].to_vec(),
                fkey,
                b.effects.run()[..ne].to_vec(),
                oks.iter().map(|(c, _, _, _)| c.clone()).collect::<Vec<_>>(),
            );
            if !probes.insert(key) {
                continue;
            }
            let mut p = b.clone();
            p.pre.truncate(np);
            p.post.truncate(nq);
            p.family.truncate(nf);
            // errors raised inside the composition are ordered after pre-composition checks
            p.composed_from = oks.iter().position(|(_, _, composed, _)| *composed);
            // the cuts name the probe's own checks
            p.cut = b
                .cut
                .iter()
                .filter_map(|c| {
                    let ix = oks.iter().position(|o| o.3 == c.ix)?;
                    Some(stage::Cut { ix, ..c.clone() })
                })
                .collect();
            p.check_ix.clear();
            p.checks = oks.into_iter().map(|(c, k, _, _)| (c, k)).collect();
            // its checks are all Next's
            p.stages = stage::CheckStages::default();
            p.mult.clear();
            p.probe = true;
            // keep only the effects evaluated before this error, so later ones do not run
            // before the check can stop the run
            p.effects.truncate_run(ne);
            // a family slot's guards over a loop level hold for some iterations only, so
            // they leave the enabled mask for the builder
            if !p.family.is_empty() {
                let (dep, pre): (Vec<String>, Vec<String>) =
                    std::mem::take(&mut p.pre).into_iter().partition(|c| {
                        let reads = p.stmts.reads([c.as_str()]);
                        p.family.iter().any(|l| reads.temp(&l.cur))
                    });
                p.pre = pre;
                p.post.splice(0..0, dep);
            }
            slots.push(Slot {
                label: format!("{} (error before a later guard)", b.label.join(" ")),
                cx: p,
                writes: Vec::new(),
                early_probes: Vec::new(),
                pruned: None,
                shown: None,
                constraint: None,
            });
        }
        if b.dead {
            // the effects TLC evaluated before the guard that never holds still happen, in a
            // slot that builds no successor
            if !b.effects.run().is_empty() {
                let mut p = b;
                p.checks.clear();
                p.mult.clear();
                p.probe = true;
                slots.push(Slot {
                    label: format!("{} (effects before a false guard)", p.label.join(" ")),
                    cx: p,
                    writes: Vec::new(),
                    early_probes: Vec::new(),
                    pruned: None,
                    shown: None,
                    constraint: None,
                });
            }
            continue;
        }
        let mut writes = Vec::new();
        let label = b.label.join(" ");
        let lay = g.layout.as_ref().unwrap();
        // only a successor that is built can be pruned and checked
        let mut pruned = None;
        let mut shown = None;
        let mut constraint = None;
        let mut missing = Vec::new();
        // packs the values of the successor's variables `pack` picks into `writes`, naming each
        // variable left unassigned
        let write_vars = |b: &mut Cx,
                          writes: &mut Vec<(usize, u32, u32, String)>,
                          missing: &mut Vec<String>,
                          pack: &dyn Fn(&str, &V) -> bool|
         -> Result<()> {
            for (n, l) in &lay.vars {
                match b.assigns.get(n).cloned() {
                    Some(v) if !pack(n, &v) => {}
                    Some(v) => {
                        g.record_var(n, &v);
                        // a packed variable given a value read from the arena takes values its
                        // inferred type never saw, so it is held in the arena too
                        if !l.holds_dyn() && <stage::Gen>::holds_h(&v) {
                            stage::DYN_WANT.with(|w| {
                                w.borrow_mut().entry(n.clone()).or_insert_with(|| {
                                    "Next stores values read from the interned arena into it".into()
                                });
                            });
                        }
                        if let Some(t) = inferred.get(n) {
                            g.want_shape(n, t, l, &v);
                        }
                        // under a VIEW alone TLC fingerprints only the view, whereas under
                        // VIEW + SYMMETRY TLC deep-normalizes every state variable before
                        // evaluating the view
                        let store = match (&cfg.view, &canon) {
                            (None, _) | (_, Some(_)) => stage::Store::State,
                            (Some(_), None) => stage::Store::Scratch,
                        };
                        stage::STORE.with(|s| *s.borrow_mut() = Some(n.as_str().into()));
                        let wrote = g.write_lay(b, l, &v, store, writes);
                        stage::STORE.with(|s| *s.borrow_mut() = None);
                        wrote.map_err(e)?
                    }
                    None => missing.push(n.clone()),
                }
            }
            Ok(())
        };
        // a variable holding a lazy \cap or \ is packed only once the constraints keep the
        // successor; the others are packed here, so a CONSTRAINT bound on one prunes the
        // successor before fingerprinting evaluates the lazy sets, as TLC prunes first
        let action_checks = b.checks.len();
        let lazy = !b.ghost && b.failed.is_none() && g.holds_lazy_sets(&b);
        if !b.ghost && b.failed.is_none() {
            write_vars(&mut b, &mut writes, &mut missing, &|_, v| {
                !g.has_deferred_set(v)
            })?;
        }
        if b.ghost {
            // A's successor in `A \\cdot B`: generated, then dropped like a constrained state,
            // which also keeps it from being a deadlock; errors evaluating A come first
            writes.clear();
            b.checks.push(("false".into(), stage::Kind::Constrained));
        } else if let Some(f) = &b.failed {
            // TLC raises the error before the successor exists, so the slot writes nothing and
            // no ACTION_CONSTRAINT applies
            failing.push(format!("{label} ({})", f.message));
            writes.clear();
        } else if !missing.is_empty() {
            // TLC reports a successor that leaves a variable unspecified as an error, so the
            // slot stops the run once its guards hold, before any CONSTRAINT could prune it;
            // keep any earlier action errors, form overflows, sequence cuts and err_at checks
            // ahead of Incomplete so an unreachable incomplete branch cannot shadow them
            incomplete.push(format!("{label} ({})", missing.join(", ")));
            b.checks.truncate(action_checks);
            b.forget_checks_from(action_checks);
            // a value staged past its encoding that nothing read is no fault TLC meets before
            // the missing variable, but one a check kept here reads is
            let mut keep: BTreeSet<usize> = b
                .cut
                .iter()
                .filter(|c| c.kind.overflows() && c.why == stage::CutWhy::Short)
                .map(|c| c.ix)
                .chain(b.err_at.iter().map(|e| e.6))
                .chain(b.checks.iter().enumerate().filter_map(|(i, (_, k))| {
                    (k.raises() || *k == stage::Kind::Incomplete || k.early_overflow()).then_some(i)
                }))
                .collect();
            loop {
                // a cut one kept check reads is one all of them, read together, read
                let kept = keep
                    .iter()
                    .filter_map(|&i| b.checks.get(i))
                    .map(|(ok, _)| ok.code());
                let reads = b.stmts.reads(kept);
                let read: Vec<usize> = b
                    .cut
                    .iter()
                    .filter(|c| c.kind.overflows() && !keep.contains(&c.ix))
                    .filter(|c| reads.temp(&c.value))
                    .map(|c| c.ix)
                    .collect();
                if read.is_empty() {
                    break;
                }
                keep.extend(read);
            }
            for (i, (c, _)) in b.checks.iter_mut().enumerate() {
                if !keep.contains(&i) {
                    *c = "true".into();
                }
            }
            b.checks.push(("false".into(), stage::Kind::Incomplete));
            writes.clear();
        } else {
            // an ACTION_CONSTRAINT prunes the transition as a CONSTRAINT prunes the state; its
            // unprimed variables and TLCGet("level") are the source state's, even after a
            // composition
            if b.over.take().is_some() {
                b.src = Some("s");
                b.memo_clear();
            }
            b.step_levels = stage::StepLevels::default();
            if !rt_checks {
                constraint = stage_constraint(&g, &mut b, &residual)
                    .map_err(|m| eyre!("{label}: CONSTRAINT: {m}"))?;
            }
            // the ACTION_CONSTRAINT's checks stay apart from Next's, as they run later
            b.enter_stage(stage::CheckStage::ActionConstraint);
            // TLC evaluates the ACTION_CONSTRAINTs in order and stops at the first that is false
            // or fails, so each one's checks hold only where the ones before it do
            let conds = b.conds.len();
            let effects_from = b.effects.run().len();
            for n in &action_constraints {
                let c = checked(&g, &cfg_written, &named, n)
                    .ok_or_else(|| undefined("ACTION_CONSTRAINT", n))?;
                // an Assert in the constraint is already a Kind::Error check, which fires before
                // the pruning; encoding checks stay after it, since TLC has no encoding
                match g
                    .ev(&mut b, &None, c)
                    .and_then(|v| g.expect_cond(&mut b, v))
                {
                    Ok(stage::Cond::Const(true)) => {}
                    Ok(stage::Cond::Const(false)) => {
                        b.checks.push(("false".into(), stage::Kind::Constrained));
                        break;
                    }
                    Ok(stage::Cond::Rt(c)) => {
                        g.check(&mut b, c.clone(), stage::Kind::Constrained);
                        b.conds.push(c);
                    }
                    // the step's values are known here, so an error TLC raises on them can be
                    // found while staging; it stops the run where the ones before it hold
                    Err(m) if m.starts_with(EVAL_ERROR) => {
                        g.check(&mut b, "false".into(), stage::Kind::Error(cv::raise_of(&m)));
                        break;
                    }
                    Err(m) => bail!("ACTION_CONSTRAINT {n}: {m}"),
                }
            }
            b.conds.truncate(conds);
            // stage checks on pruned successors before fingerprinting materializes any lazy
            // \cap or \, so a pruned state keeps its lazy sets unevaluated as TLC does
            let prunable = rt_checks
                || constraint.as_ref().is_some_and(|c| !c.holds.is_true())
                || b.checks.iter().any(|(_, k)| k.prunes());
            let checks = inv_rt.iter().any(|&rt| !rt) || !live.actions.is_empty();
            if prunable && checks {
                pruned = Some(
                    stage_pruned(&g, &b, &inv_list, &inv_rt, &live)
                        .map_err(|m| eyre!("{label}: {m}"))?,
                );
            }
            // TLC's trace ends at the successor its CONSTRAINT or ACTION_CONSTRAINT raised an
            // error on, which was never packed; staged before fingerprinting, which TLC never
            // reaches on it
            let raises = rt_checks
                || constraint
                    .as_ref()
                    .is_some_and(|c: &SlotConstraint| c.checks.iter().any(|(_, k)| k.raises()))
                || b.checks[b.stages.past_next(b.checks.len())]
                    .iter()
                    .any(|(_, k)| k.raises());
            if pruned.is_some() || raises {
                let after = pruned
                    .as_ref()
                    .map_or(&b.stmts[..], |p: &Pruned| &p.stmts[..]);
                shown = Some(stage_shown(&g, &b, after));
            }
            // TLC fingerprints a successor both constraints keep, which evaluates any lazy
            // \cap or \ it holds, so the errors of that come after all the pruning; a slot that
            // static constraints, or a CONSTRAINT bound a packed variable crosses, already prune
            // never reaches fingerprinting
            let statically_pruned = !rt_checks
                && (constraint.as_ref().is_some_and(|c| c.holds.is_false())
                    || b.checks.iter().any(|(c, k)| c.is_false() && k.prunes()));
            if lazy && !statically_pruned {
                let lazy_vars: Vec<String> = lay
                    .vars
                    .iter()
                    .filter(|(n, _)| b.assigns.get(n).is_some_and(|v| g.has_deferred_set(v)))
                    .map(|(n, _)| n.clone())
                    .collect();
                b.enter_stage(stage::CheckStage::Fingerprint);
                match g
                    .materialize_assigned(&mut b)
                    .map_err(|m| eyre!("{label}: {m}"))?
                {
                    None => {
                        let fp = b
                            .stages
                            .range(stage::CheckStage::Fingerprint, b.checks.len());
                        b.enter_stage(stage::CheckStage::Packing);
                        if rt_checks && !fp.is_empty() {
                            rt_lazy_checked.extend(lazy_vars.iter().cloned());
                        }
                        write_vars(&mut b, &mut writes, &mut missing, &|n, _| {
                            lazy_vars.iter().any(|l| l == n)
                        })?;
                        // the slot reads no packing check as pruning, and TLC prunes before
                        // it fingerprints, so a CONSTRAINT bound inside a value that held a
                        // lazy set cannot be checked in TLC's order
                        if b.checks[b.stages.range(stage::CheckStage::Packing, b.checks.len())]
                            .iter()
                            .any(|(_, k)| k.prunes())
                        {
                            bail!(
                                "{label}: a CONSTRAINT bound on {} is not supported: the variable holds a lazy \\cap or \\ that TLC evaluates only after the CONSTRAINT keeps the successor",
                                lazy_vars.join(", ")
                            );
                        }
                    }
                    // under a VIEW TLC fingerprints the view, so the set raises its error only
                    // where something reads it; a state holding it is one warpspec cannot pack
                    Some(why) if view_def.is_some() => {
                        if rt_checks {
                            rt_lazy_unpacked.extend(lazy_vars);
                        }
                        let k = stage::overflow(
                            stage::Why::EvalUncertain,
                            "Next",
                            format!(
                                "a lazy \\cap or \\ that raises TLC's error when evaluated, which TLC under the VIEW stores unevaluated ({why})"
                            ),
                        );
                        b.checks.push(("false".into(), k));
                        b.enter_stage(stage::CheckStage::Packing);
                    }
                    Some(why) => {
                        if rt_checks {
                            rt_lazy_unpacked.extend(lazy_vars);
                        }
                        failing.push(format!("{label} ({why})"));
                        b.checks
                            .push(("false".into(), stage::Kind::Error(Raise::Core)));
                        b.enter_stage(stage::CheckStage::Packing);
                    }
                }
            }
            // its effects run as the slot builds, before the CONSTRAINT can prune, where TLC
            // evaluates it only on a successor the CONSTRAINT keeps
            if b.effects.run().len() > effects_from && !constraints.is_empty() {
                bail!(
                    "an ACTION_CONSTRAINT that runs TLC's TLCSet, Print or PrintT beside a \
                     CONSTRAINT is not supported: TLC runs it only on a successor the \
                     CONSTRAINT keeps"
                );
            }
        }
        // a family slot's guards over the subset it is at hold for some subsets only, so
        // they leave the enabled mask for the builder; guards after an inline early probe
        // leave `enabled` too so the slot enters the loop and runs the probe first
        if !b.family.is_empty() {
            let mut dep = Vec::new();
            let mut pre = Vec::new();
            for (i, c) in std::mem::take(&mut b.pre).into_iter().enumerate() {
                let reads_level = || {
                    let reads = b.stmts.reads([c.as_str()]);
                    b.family.iter().any(|l| reads.temp(&l.cur))
                };
                if i >= min_pre || reads_level() {
                    dep.push(c);
                } else {
                    pre.push(c);
                }
            }
            b.pre = pre;
            b.post.splice(0..0, dep);
        }
        for (_, _, _, _, _, k, check_ix) in &b.err_at {
            if *k == stage::Kind::Truncated
                && let Some((_, ck)) = b.checks.get_mut(*check_ix)
                && *ck == stage::Kind::Truncated
            {
                *ck = k.stopping();
            }
        }
        slots.push(Slot {
            label,
            cx: b,
            writes,
            early_probes,
            pruned,
            shown,
            constraint,
        });
    }
    if !incomplete.is_empty() {
        notes.push(format!(
            "{} slots leave a variable unassigned and stop the run if enabled, as TLC does: {}",
            incomplete.len(),
            incomplete.join("; ")
        ));
    }
    // a \cdot the Java properties disable stops the generation where Next reaches it
    if g.cdot && g.builtins.cdot_disabled().is_none() {
        notes.push(
            "\\cdot follows TLC run with -Dtlc2.tool.impl.Tool.cdot=true; without it TLC reports an error"
                .into(),
        );
    }
    if !failing.is_empty() {
        notes.push(format!(
            "{} slots raise an evaluation error and stop the run if enabled, as TLC does: {}",
            failing.len(),
            failing.join("; ")
        ));
    }
    if !action_constraints.is_empty() {
        notes.push(format!(
            "ACTION_CONSTRAINT {} prunes transitions after they are generated",
            action_constraints.join(", ")
        ));
    }

    if !residual.is_empty() {
        notes.push(format!(
            "{} CONSTRAINT conjuncts are checked on each successor, not as bounds",
            residual.len()
        ));
    }
    let mut rt_constraint_vars: BTreeSet<String> = BTreeSet::new();
    let rt_constraint = if rt_checks {
        let (mut cx, parts) = stage_rt_constraint(&g, &residual)?;
        rt_constraint_vars = cx.vars_read;
        // a check raised while evaluating the constraint stops the run, as TLC's error
        // would, rather than pruning the successor
        let ovf: Vec<(String, stage::Kind)> = cx
            .checks
            .iter()
            .map(|(c, k)| (format!("({c})"), *k))
            .collect();
        let expr = if parts.is_empty() {
            "true".to_string()
        } else {
            parts.join(" && ")
        };
        let effects = cx.effects.take_run();
        Some(rt::RtConstraint {
            stmts: cx.stmts.into_vec(),
            holds: expr,
            checks: ovf,
            effects,
        })
    } else {
        None
    };
    if let Some(v) = rt_lazy_unpacked
        .union(&rt_lazy_checked)
        .find(|v| rt_constraint_vars.contains(*v))
    {
        bail!(
            "a CONSTRAINT that runs TLC's TLCGet, TLCSet, Print or PrintT reads {v}, which a \
             successor assigns a lazy \\cap or \\ that cannot be evaluated before the \
             CONSTRAINT runs"
        );
    }

    let mut cx = Cx::on("s");
    cx.when = rt::When::Successor;
    let mut each = Vec::new();
    let mut invariant_effects = Vec::new();
    let reads_before_invariants = g.rt.reads();
    let sets_before_invariants = g.rt.sets();
    // what Next and the checks of its successors read, which run as `successors` builds each
    // successor, before the runner checks any successor's invariants
    let next_reads = reads_before_invariants > reads_before_next;
    for (n, body, env) in inv_list {
        // the checks this invariant raises are its own, so a failed one names it; a value an
        // earlier invariant cached keeps that one's checks, which run first anyway
        let first = cx.checks.len();
        cx.check_floor = first;
        let effects_from = cx.effects.run().len();
        // TLC expects a Boolean, and stops with an evaluation error where the value is none
        let holds = match g
            .ev(&mut cx, &env, body)
            .and_then(|v| g.expect_cond(&mut cx, v))
        {
            Ok(holds) => holds,
            // an error TLC raises evaluating it wherever it is checked, which stops the run
            // as TLC's does, after the invariants before it pass; keep earlier checks (such as
            // an encoding overflow or cut-short sequence in a guard) ahead of the error so an
            // unreachable error arm cannot shadow them
            Err(m) if m.starts_with(cv::EVAL_ERROR) => {
                cx.checks
                    .push(("false".into(), stage::Kind::Error(stage::Raise::Core)));
                stage::Cond::Const(true)
            }
            Err(m) => bail!("invariant {n}: {m}"),
        };
        let (errors, overflows) = invariant_checks(&cx.checks[first..]);
        invariant_effects.push(cx.effects.run()[effects_from..].to_vec());
        each.push(Invariant {
            name: n,
            holds,
            errors,
            overflows,
        });
    }
    if init_reads && (init_checks_set || g.rt.sets() > sets_before_invariants) {
        bail!(
            "Init reads a register that the CONSTRAINT or an invariant writes: TLC evaluates \
             those checks on each initial state before it finds the next, which is not \
             supported"
        );
    }
    // the run checks the initial states' invariants after it has replayed all of Init's
    // effects, where TLC checks each state's as Init finds it
    if several_inits && init_sets && g.rt.reads() > reads_before_invariants {
        bail!(
            "an invariant reads a register that Init or the checks of its states write, and \
             Init has several states: TLC checks each initial state's invariants before it \
             finds the next, which is not supported"
        );
    }
    if kept_after_pruned_fail
        && let Some((i, _)) = each
            .iter()
            .zip(&invariant_effects)
            .find(|(_, fx)| !fx.is_empty())
    {
        bail!(
            "invariant {} runs TLC's TLCSet, Print or PrintT on a later initial state after an \
             initial state the CONSTRAINT prunes failed: TLC stops before checking the later \
             initial state unless -continue is set, which is not supported",
            i.name
        );
    }
    if pruned_init_reads && g.rt.sets() > sets_before_invariants {
        bail!(
            "an invariant reads a register on an initial state the CONSTRAINT prunes while an \
             invariant writes one on an earlier initial state: TLC checks each initial state's \
             invariants in Init's order, which is not supported"
        );
    }
    if init_constraint_reads && g.rt.sets() > sets_before_invariants {
        bail!(
            "a CONSTRAINT reads a register on an initial state while an invariant writes one on \
             an earlier initial state: TLC checks each initial state's invariants before the next \
             state's CONSTRAINT, which is not supported"
        );
    }
    if init_view_reads && g.rt.sets() > sets_before_invariants {
        bail!(
            "a VIEW reads a register on an initial state while an invariant writes one on an \
             earlier initial state: TLC checks each initial state's invariants before the next \
             state's VIEW, which is not supported"
        );
    }
    // past the initial states, TLC checks each successor's invariants before it evaluates the
    // next branch of Next, where the runner checks them once it has built the state's
    // successors, and a slot that folds a primeless fork runs every branch's write before its
    // one successor: a register one writes and the other reads would see another value
    let inv_reads = g.rt.reads() > reads_before_invariants;
    let inv_sets = g.rt.sets() > sets_before_invariants;
    if (g.forked_sets.get() && inv_reads) || (inv_sets && next_reads) {
        bail!(
            "an invariant reads a register that a fork of Next writes, or writes one that Next \
             reads: TLC checks each successor's invariants before it evaluates the next branch \
             of Next, which is not supported"
        );
    }
    // a successor the CONSTRAINT or ACTION_CONSTRAINT prunes has its invariants checked over
    // the values its slot computes, which leaves out one that runs TLC's operators there; so
    // one that runs them and may fail is refused
    if (!residual.is_empty() || !action_constraints.is_empty())
        && let Some(i) = each.iter().zip(&inv_rt).find_map(|(i, &rt)| {
            let may_fail = !i.holds.is_true() || !i.errors.is_empty() || !i.overflows.is_empty();
            (rt && may_fail).then_some(i)
        })
    {
        let by = if residual.is_empty() {
            "ACTION_CONSTRAINT"
        } else {
            "CONSTRAINT"
        };
        bail!(
            "invariant {} runs TLC's TLCGet, TLCSet, Print or PrintT and may fail on a \
             successor the {by} prunes, where TLC checks it and warpspec does not yet",
            i.name
        );
    }
    // TLC checks the invariants on every successor a CONSTRAINT bound or an ACTION_CONSTRAINT
    // prunes, which its slot drops before they run, so their effects would go missing there
    if (con_bounds || !action_constraints.is_empty())
        && let Some((i, _)) = each
            .iter()
            .zip(&invariant_effects)
            .find(|(_, fx)| !fx.is_empty())
    {
        let by = if con_bounds {
            "a CONSTRAINT bound"
        } else {
            "the ACTION_CONSTRAINT"
        };
        bail!(
            "invariant {} runs TLC's TLCSet, Print or PrintT, which TLC also runs on a successor \
             {by} prunes, where warpspec does not yet",
            i.name
        );
    }
    if invariant_effects.iter().any(|e| !e.is_empty())
        && let Some(v) = rt_lazy_unpacked
            .union(&rt_lazy_checked)
            .find(|v| cx.vars_read.contains(*v))
    {
        bail!(
            "an INVARIANT that runs TLC's TLCSet, Print or PrintT beside a runtime CONSTRAINT \
             reads {v}, which a successor assigns a lazy \\cap or \\ that cannot be evaluated \
             before the CONSTRAINT runs"
        );
    }
    // a check raised while evaluating an invariant stops the run rather than passing silently:
    // a failed Assert as the error TLC reports, a value outside the encoding as an overflow
    if !cx.checks.is_empty() {
        notes.push(format!(
            "{} checks raised in the INVARIANTs stop the run if they fail",
            cx.checks.len()
        ));
    }
    let invariants = Invariants {
        stmts: cx.stmts.into_vec(),
        each,
    };

    let (live, live_notes) = live.lower(&g, canon.is_some()).map_err(|m| {
        hinted(
            GenHint::SkipLiveness,
            format!("{m} (--skip-liveness checks safety only)"),
        )
    })?;
    // TLC checks them over the views' graph, with the first state found for each view standing
    // for it: its predicates and ENABLED are that state's, and its steps go to the views of
    // its own successors. The host's graph is keyed by `fingerprint`, which hashes the view,
    // so it is that graph, and a cycle in it need not be one of the behaviors'
    if let Some(n) = &cfg.view
        && !live.checks.is_empty()
    {
        notes.push(format!(
            "VIEW {n} with temporal PROPERTIES: as in TLC, the liveness graph has a node per view, standing for the first state found with it, whose successors are its edges; a cycle there need not be one of any behavior, and which state stands for a view, so the verdict, can depend on the exploration order"
        ));
    }
    notes.extend(live_notes);

    let ops = g.rt.ops();
    // a model that reads the registers as it runs starts from what the ASSUMEs set
    if !ops.is_empty() {
        start.splice(0..0, g.rt.seeded().into_iter().map(|x| (0, x)));
    }
    let rt = (!ops.is_empty() || !start.is_empty()).then(|| rt::RtModel {
        start,
        one_worker: g.rt.writes(),
        prints: g.rt.prints(),
        ops: ops.clone(),
        constraint: rt_constraint,
        invariants: invariant_effects,
    });
    // the liveness pass expands each state once, in the search's order, as TLC's search
    // does, so the level and the registers the ASSUMEs set read as TLC's. TLC's liveness
    // checker evaluates Next again for each step and ENABLED atom, printing each time,
    // which the pass's atoms do not, and checks the steps out of the order a register
    // write would need
    let prints = ops.iter().any(|o| o.name == "Print" || o.name == "PrintT");
    if live.on() && (g.rt.writes() || (prints && live.reevaluates_actions)) {
        return Err(hinted(
            GenHint::SkipLiveness,
            format!(
                "{} with liveness PROPERTIES is not supported: TLC's liveness checker evaluates the actions again as it checks steps and ENABLED (--skip-liveness checks safety only)",
                rt::names(&ops)
            ),
        ));
    }
    // the pass evaluates the atoms without their effects, so a print or register write TLC
    // makes each time it evaluates one would go missing
    if let Some(atom) = &live.effectful {
        return Err(hinted(
            GenHint::SkipLiveness,
            format!(
                "{atom} calls Print, PrintT or TLCSet, which TLC runs each time its liveness checker evaluates the formula: not supported (--skip-liveness checks safety only)"
            ),
        ));
    }
    if let Some(r) = &rt {
        notes.push(format!(
            "{} run as the CPU explores states, as TLC runs them{}",
            rt::names(&r.ops),
            if r.one_worker { ", on one worker" } else { "" }
        ));
    }

    // TLC counts every state Init emits as generated, including equal states emitted by
    // separate branches, before deduplicating into the fingerprint set
    let init_generated = usize::try_from(emitted).unwrap_or(usize::MAX);
    let init_views = if view.is_some() && stream == InitStream::Search {
        init_views.len()
    } else {
        init.len()
    };
    let pruned_slots = slots.iter().filter(|s| s.pruned.is_some()).count();
    if pruned_slots > 0 {
        notes.push(format!(
            "{pruned_slots} slots check the invariants{} on the successors CONSTRAINT or ACTION_CONSTRAINT prune, as TLC does",
            if live.actions.is_empty() { "" } else { " and [][A]_v conjuncts" }
        ));
    }
    // TLC counts each copy of a successor a primeless fork generates, which `build` packs
    // only up to MULT_MAX
    let wide: BTreeSet<&str> = slots
        .iter()
        .filter(|s| {
            let most = s.cx.mult.iter().fold(1i64, |m, v| {
                m.saturating_mul(g.irange(v).map_or(stage::MULT_CAP, |(_, hi)| hi))
            });
            most > stage::MULT_MAX
        })
        .map(|s| s.cx.act.name.as_deref().unwrap_or("Next"))
        .collect();
    let wide_forks = !wide.is_empty();
    for action in wide {
        notes.push(format!(
            "{action}: its primeless forks may generate one successor more than {} times, {BRANCH_COUNT_NOTE}",
            stage::MULT_MAX
        ));
    }
    for s in &slots {
        let Some(p) = &s.shown else { continue };
        for (n, v) in &p.vars {
            if let Err(m) = v {
                notes.push(format!(
                    "{}: a counterexample trace ending in a successor it builds and CONSTRAINT or ACTION_CONSTRAINT prunes or fails on cannot print {n} ({m}); the check itself still runs",
                    s.label
                ));
            }
        }
    }
    // the ALIAS changes no code, but one the stager cannot fold is refused now rather than
    // when a trace is printed, tried on an initial state stepping to itself. What it gives
    // there, a `_format` included, is left to the trace's own steps, whose successors differ
    if let Some(n) = &cfg.alias {
        let a = alias::Alias::new(&g, n, &levels).map_err(e)?;
        let consts = |a: &BTreeMap<String, V>| -> Option<BTreeMap<String, CV>> {
            g.vars
                .iter()
                .map(|v| Some((v.clone(), g.const_cv(a.get(v)?)?)))
                .collect()
        };
        if let Some(s) = init_brs
            .iter()
            .flat_map(Cx::init_states)
            .find_map(|a| consts(&a))
        {
            // the behavior TLCExt's Trace gives there is that one state
            let state = CV::rec(s.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
            g.builtins.set_trace(Some(const_eval::Behavior {
                states: std::rc::Rc::from([state]),
                span: 0..1,
            }));
            let tried = a.eval(&g, &s, &s, alias::StepLevel { cur: 1, next: 1 });
            g.builtins.set_trace(None);
            tried.map_err(e)?;
        }
    }
    let layout = g.layout.take().unwrap();
    let intern = if layout.uses_arena() {
        Some(g.seeds.take().prelude())
    } else {
        None
    };
    let interned = layout
        .vars
        .iter()
        .filter(|(_, l)| l.holds_dyn())
        .map(|(n, _)| (n.clone(), args.dyn_vars.get(n).cloned().unwrap_or_default()))
        .collect();
    let model = Model {
        names: name_order,
        intern,
        interned,
        layout,
        init,
        init_at,
        init_pruned,
        init_generated,
        init_views,
        slots,
        invariants,
        constraints: (constraints.iter().map(|c| ("CONSTRAINT", c.clone())))
            .chain(
                action_constraints
                    .iter()
                    .map(|c| ("ACTION_CONSTRAINT", c.clone())),
            )
            .collect(),
        check_deadlock: cfg.check_deadlock,
        canon,
        view,
        init_error,
        live,
        rt,
        inline: args.inline,
        sym_gens,
        sparse: g.sparse.take(),
        sites: stage::SITES.with(|t| t.borrow().0.clone()),
        word_helpers: stage::take_word_helpers(),
        no_next_action: no_next,
        wide_forks,
        unrolled_members: g.unrolled_members.get(),
        subset_walk: g.subset_walk.get(),
        stored_sets: g.stored_sets(),
    };
    notes.extend(g.builtins.take_notes());
    let report = Report {
        spec: args.spec.display().to_string(),
        cfg: args.cfg.display().to_string(),
        notes,
        types: type_lines,
        io: io.done(),
        // TLC lists an action that names a successor, or one a guard proves false; an operator
        // that only wraps others, Next among them, names neither
        actions: actions
            .into_iter()
            .filter(|a| {
                dead_actions.contains(a)
                    || model.slots.iter().any(|s| {
                        s.cx.act
                            .name
                            .as_deref()
                            .map(|n| n.split_once('(').map_or(n, |(b, _)| b))
                            == Some(a.as_str())
                    })
            })
            .collect(),
    };
    Ok((model, report))
}

/// Refuses a CONSTRAINT or ACTION_CONSTRAINT that may raise an error on a successor, whose
/// checks are `checks`: TLC traces the successor it was evaluating and exits by the error's
/// Java class (255 for `\div` by 0, 75 for a value outside a domain, 14 for Assert), where
/// the compiled run reports an error computing a successor of its predecessor
/// Refuses a SPECIFICATION that conjoins a constant TLC may not read as TRUE: TLC reads each
/// such conjunct by its value as it reads the cfg, between the INVARIANTs' and the
/// PROPERTYs' values, and stops on one that is FALSE ("The spec is trivially false"), which
/// the compiled model would read as an initial predicate with no state
fn refuse_spec_constants(
    g: &Gen,
    levels: &HashMap<String, Level>,
    constants: &HashSet<&str>,
    spec: &str,
) -> Result<()> {
    let r = g.subst.get(spec).map_or(spec, String::as_str);
    // a SPECIFICATION that is itself constant is refused with its value as Init is read
    if startup_constant(g, levels, r).is_some() {
        return Ok(());
    }
    // a SPECIFICATION the generator cannot split is refused where Init and Next are read
    let Ok(parts) = g.spec_parts(spec) else {
        return Ok(());
    };
    let is_constant = |n: &str| {
        g.vars.iter().all(|v| v != n)
            && (constants.contains(n)
                || startup_constant(g, levels, g.subst.get(n).map_or(n, String::as_str)).is_some())
    };
    // the walk has followed each LET and application to the conjuncts TLC reads, and
    // `spec_inits` reads a constant among them by its value; one whose value the generator
    // does not hold may not be TRUE
    for (a, env) in parts.init {
        let constant = match a {
            Ast::Ident(n) => stage::lookup(&env, n).is_none() && is_constant(n),
            _ => false,
        };
        if constant && !matches!(startup_value(g, a), Startup::Value(_)) {
            bail!(
                "a SPECIFICATION that conjoins a constant whose value the generator cannot \
                 compute is not supported: TLC reads it by its value as it reads the cfg"
            );
        }
    }
    Ok(())
}

/// The residual CONSTRAINT conjuncts on the successor branch `b` builds, staged over the values
/// it computes, which need not fit the layout: TLC evaluates the CONSTRAINT on the successor
/// before the ACTION_CONSTRAINT and needs no encoding for a value it prunes. Its statements join
/// the branch's; None when the conjuncts hold on every such successor and raise no check
/// Each error a probe checks, with whether it is raised inside an action composition and its
/// check index
type Errs = Vec<(stage::Cond, stage::Kind, bool, usize)>;

/// A probe's errors `oks`, in the order TLC raises them, each after the checks of the values
/// staged past their encoding that it reads and no error before it does: the probe checks only
/// its errors, so without them one would read the value the encoding holds in place of TLC's
fn with_witnesses(b: &Cx, oks: Errs) -> Errs {
    let mut placed: BTreeSet<usize> = oks.iter().map(|o| o.3).collect();
    let mut out = Vec::with_capacity(oks.len());
    for ok in oks {
        let mut reads: Option<emit::Reads> = None;
        for c in &b.cut {
            let Some((cond, k)) = b.checks.get(c.ix) else {
                continue;
            };
            if c.kind.overflows()
                && k.overflows()
                && !placed.contains(&c.ix)
                && reads
                    .get_or_insert_with(|| b.stmts.reads([ok.0.code()]))
                    .temp(&c.value)
            {
                placed.insert(c.ix);
                let composed = b.composed_from.is_some_and(|f| f <= c.ix);
                out.push((cond.clone(), k.stopping(), composed, c.ix));
            }
        }
        out.push(ok);
    }
    out
}

fn stage_constraint<'a>(
    g: &Gen<'a>,
    b: &mut Cx,
    residual: &[(&'a Ast, Env<'a>)],
) -> Result<Option<SlotConstraint>, String> {
    if residual.is_empty() {
        return Ok(None);
    }
    let mut cx = Cx {
        src: b.src,
        stmts: b.stmts.clone(),
        assigns: b.assigns.clone(),
        primed: true,
        no_family: true,
        ..Default::default()
    };
    // TLC evaluates the conjuncts in order and stops at the first that is false or fails,
    // so each one's checks hold only where the ones before it do
    let mut parts = Vec::new();
    for (a, env) in residual {
        match g
            .ev(&mut cx, env, a)
            .and_then(|v| g.expect_cond(&mut cx, v))
        {
            Ok(stage::Cond::Const(true)) => {}
            Ok(stage::Cond::Const(false)) => {
                parts.push("false".to_string());
                break;
            }
            Ok(stage::Cond::Rt(c)) => {
                cx.conds.push(c.clone());
                parts.push(c);
            }
            // the successor's values are known here, so an error TLC raises on them can be
            // found while staging; it still stops the run only where the conjuncts before it hold
            Err(m) if m.starts_with(EVAL_ERROR) => {
                g.check(
                    &mut cx,
                    "false".into(),
                    stage::Kind::Error(cv::raise_of(&m)),
                );
                break;
            }
            Err(m) => return Err(m),
        }
    }
    let checks = cx.checks;
    if parts.is_empty() && checks.is_empty() {
        return Ok(None);
    }
    b.stmts = cx.stmts;
    Ok(Some(SlotConstraint {
        checks,
        holds: if parts.is_empty() {
            stage::Cond::Const(true)
        } else {
            parts.join(" && ").into()
        },
    }))
}

/// The residual CONSTRAINT on the packed successor `t`, where TLC's operators it runs see the
/// registers as the successor's slot left them. TLC stops at the first false conjunct, so each
/// conjunct's checks and effects hold only where the conjuncts before it do
fn stage_rt_constraint<
    'a,
    B: const_eval::BuiltinsAccess,
    C: std::borrow::Borrow<stage::GenCore<'a>>,
>(
    g: &Gen<'a, B, C>,
    residual: &[(&'a Ast, Env<'a>)],
) -> Result<(Cx, Vec<String>)> {
    let e = |m: String| eyre!(m);
    let mut cx = Cx::on("t");
    cx.when = rt::When::Successor;
    let mut parts = Vec::new();
    let mut acc = V::C(CV::Bool(true));
    for (a, env) in residual {
        // TLC expects each conjunct to be a Boolean, and raises its error only where it
        // evaluates the conjunct
        let v = match g.reached_with(&mut cx, &acc, true, |cx| {
            let v = g.ev(cx, env, a)?;
            g.expect_bool(cx, v)
        }) {
            Ok(v) => v.unwrap_or(V::C(CV::Bool(false))),
            // an error wherever TLC evaluates the conjunct, which the conjuncts before it
            // never prune away, stops the run there
            Err(m) if m.starts_with(EVAL_ERROR) => {
                g.check(
                    &mut cx,
                    "false".into(),
                    stage::Kind::Error(cv::raise_of(&m)),
                );
                break;
            }
            Err(m) => return Err(e(m)),
        };
        acc = g.and(&mut cx, acc, v.clone()).map_err(e)?;
        match stage::bool_cond(&v).map_err(e)? {
            stage::Cond::Const(true) => {}
            stage::Cond::Const(false) => parts.push("false".to_string()),
            stage::Cond::Rt(c) => parts.push(c),
        }
        if matches!(acc, V::C(CV::Bool(false))) {
            break;
        }
    }
    Ok((cx, parts))
}

/// Stages what TLC checks on the successor slot `b` builds when CONSTRAINT or ACTION_CONSTRAINT
/// prunes it: each invariant read over the successor's values as the slot computes them
/// (`Inv'`), then each `[][A]_v` conjunct on the step to it
fn stage_pruned<'a>(
    g: &Gen<'a>,
    b: &Cx,
    invs: &[(String, &'a Ast, Env<'a>)],
    inv_rt: &[bool],
    live: &liveness::Live<'a>,
) -> Result<Pruned> {
    let mut cx = Cx {
        src: b.src,
        stmts: b.stmts.clone(),
        assigns: b.assigns.clone(),
        primed: true,
        no_family: true,
        ..Default::default()
    };
    let mut each = Vec::new();
    for ((n, body, env), &rt) in invs.iter().zip(inv_rt) {
        // one that runs TLC's operators is left to them, and refused where it may fail
        if rt {
            each.push(Invariant {
                name: n.clone(),
                holds: "true".into(),
                errors: Vec::new(),
                overflows: Vec::new(),
            });
            continue;
        }
        let first = cx.checks.len();
        cx.check_floor = first;
        // a value that is no Boolean is an error TLC raises evaluating the invariant
        let holds = match g
            .ev(&mut cx, env, body)
            .and_then(|v| g.expect_cond(&mut cx, v))
        {
            Ok(holds) => holds,
            // the successor's values are known here, so an error TLC raises evaluating this
            // invariant on them can be found while staging; the invariants before it are
            // checked first, earlier overflows/cuts in this invariant still win, and TLC
            // evaluates none after it
            Err(m) if m.starts_with(EVAL_ERROR) => {
                cx.checks
                    .push(("false".into(), stage::Kind::Error(stage::Raise::Core)));
                let (errors, overflows) = invariant_checks(&cx.checks[first..]);
                each.push(Invariant {
                    name: n.clone(),
                    holds: "true".into(),
                    errors,
                    overflows,
                });
                break;
            }
            Err(m) => bail!(
                "invariant {n} on a successor CONSTRAINT or ACTION_CONSTRAINT prunes, which TLC checks: {m}"
            ),
        };
        let (errors, overflows) = invariant_checks(&cx.checks[first..]);
        each.push(Invariant {
            name: n.clone(),
            holds,
            errors,
            overflows,
        });
    }
    cx.primed = false;
    let mut seen: std::collections::HashSet<stage::Stmt> = cx.stmts.iter().cloned().collect();
    let mut actions = Vec::new();
    for (n, k) in &live.actions {
        // the assignments hold the pruned successor, so `A \\cdot B` is tested on the step
        // as the unpruned check does, not walked into new successors
        let base = Cx {
            src: b.src,
            assigns: b.assigns.clone(),
            no_family: true,
            live: true,
            step: true,
            ..Default::default()
        };
        let a = liveness::implied_step(g, &live.step[*k], base, &mut cx, &mut seen).map_err(
            |m| eyre!("PROPERTY {n} on a transition CONSTRAINT or ACTION_CONSTRAINT prunes, which TLC checks: {m}"),
        )?;
        let (holds, oks) = a;
        actions.push((
            holds.into(),
            oks.into_iter().map(|(c, k)| (c.into(), k)).collect(),
        ));
    }
    Ok(Pruned {
        stmts: cx.stmts.into_vec(),
        invs: each,
        actions,
    })
}

/// The successor slot `b` builds as a trace prints it, staged after the statements `after`,
/// which start with the slot's own
fn stage_shown(g: &Gen, b: &Cx, after: &[stage::Stmt]) -> ShownSuccessor {
    let mut cx = Cx {
        src: b.src,
        stmts: after.to_vec().into(),
        assigns: b.assigns.clone(),
        primed: true,
        no_family: true,
        ..Default::default()
    };
    let mut vars = BTreeMap::new();
    for (n, v) in &b.assigns {
        let at = cx.stmts.len();
        let v = show(g, &mut cx, v);
        if v.is_err() {
            cx.stmts.truncate(at);
        }
        vars.insert(n.clone(), v);
    }
    ShownSuccessor {
        vars,
        stmts: cx.stmts.into_vec(),
    }
}

/// Why `show` gives no value for a set kept as sparse slots
const SPARSE_UNSHOWN: &str = "a set of runtime members kept as sparse slots";

/// `v` with each runtime set literal or described set inside it as a bitset over a universe,
/// which the trace decoders print like a stored set
fn show(g: &Gen, cx: &mut Cx, v: &V) -> cv::R<V> {
    Ok(match v {
        // the trace decoders list a set over a universe, which a set too large for one is not
        V::Elems(_) | V::X(_) => match g.materialize(cx, v)? {
            V::Sparse(..) => return Err(SPARSE_UNSHOWN.into()),
            m => m,
        },
        V::Sparse(..) => return Err(SPARSE_UNSHOWN.into()),
        // its domain's members are known only at run time, so the decoders have no shape for it
        V::RtFun(..) => return Err("a function over a runtime set".into()),
        // its domain varies, and the decoders read a function's keys from its type
        V::Map { .. } => return Err("a function whose domain varies".into()),
        V::Rec(fs) => V::Rec(
            fs.iter()
                .map(|(n, x)| Ok((n.clone(), show(g, cx, x)?)))
                .collect::<cv::R<_>>()?,
        ),
        V::Fun(kv) => V::Fun(
            kv.iter()
                .map(|(k, x)| Ok((k.clone(), show(g, cx, x)?)))
                .collect::<cv::R<_>>()?,
        ),
        V::Var(u, c, fs) => V::Var(
            u.clone(),
            c.clone(),
            fs.iter()
                .map(|(n, x)| Ok((n.clone(), show(g, cx, x)?)))
                .collect::<cv::R<_>>()?,
        ),
        V::Tup(xs) => V::Tup(xs.iter().map(|x| show(g, cx, x)).collect::<cv::R<_>>()?),
        _ => v.clone(),
    })
}

/// The generation rounds never stopped widening an inferred universe, with `leaves` the
/// integer leaves typed as enums of the other values Next stores
#[derive(Debug)]
struct StillWidening {
    leaves: BTreeSet<String>,
}

impl std::fmt::Display for StillWidening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("inferred types still widening after 64 rounds")
    }
}

impl std::error::Error for StillWidening {}

/// Generation failed with `leaves`, integer leaves, typed as enums of the other values Next
/// stores
#[derive(Debug)]
struct Promoted {
    leaves: BTreeSet<String>,
    cause: color_eyre::eyre::Report,
}

impl std::fmt::Display for Promoted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.cause)
    }
}

impl std::error::Error for Promoted {}

/// Generates the model, under `--tlc-ints` with the widest room for open-sided integers that
/// stages
pub(crate) fn generate(args: &Args) -> Result<(Model, Report)> {
    if !args.tlc_ints {
        return generate_leaves(args);
    }
    // TLC's whole range stages unless a value of an open-sided integer is stored where its
    // universe is listed (a sequence or set of them), which takes too many values to list;
    // a narrower room keeps the spec checkable, and a value past it stops the check as the
    // encoding's overflow, as it would without the flag
    let full = match generate_leaves(args) {
        Err(e) if !format!("{e:#}").contains(EVAL_ERROR) => e,
        out => return out,
    };
    let with = |int_bits| Args {
        int_bits,
        ..args.clone()
    };
    let mut out = generate_leaves(&with(None))?;
    let mut bits = DEFAULT_INT_BITS;
    for b in [16, 8] {
        if let Ok(o) = generate_leaves(&with(Some(b))) {
            (out, bits) = (o, b);
            break;
        }
    }
    out.1.notes.push(format!(
        "--tlc-ints: an integer with an open side gets {bits} bits of room past its known side rather than TLC's whole range, which could not be staged ({full}), so a value past that room stops the check as an encoding overflow"
    ));
    Ok(out)
}

/// The size past which generation tries again with an action's `\E` over many members as a
/// loop and with wide sets held as interned handles, which compile much faster than code
/// unrolled per member; the usual cause is a set operation over a runtime set
pub(crate) const SOFT_MAX_BYTES: usize = 16 << 20;

/// The size past which the model is refused: code still this large once looped and interned
/// takes rustc many minutes or more
pub(crate) const HARD_MAX_BYTES: usize = 64 << 20;

/// Code size thresholds for one generation: `soft` triggers member-loop and interned retries,
/// and `hard` refuses code that stays past it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CodeLimits {
    pub(crate) soft: Option<usize>,
    pub(crate) hard: Option<usize>,
}

impl Default for CodeLimits {
    fn default() -> Self {
        Self {
            soft: Some(SOFT_MAX_BYTES),
            hard: Some(HARD_MAX_BYTES),
        }
    }
}

impl CodeLimits {
    /// Where generated code of `bytes` stands against these limits
    pub(crate) fn classify(self, bytes: usize) -> CodeSize {
        if self.hard.is_some_and(|l| bytes > l) {
            CodeSize::TooLarge
        } else if self.soft.is_some_and(|l| bytes > l) {
            CodeSize::Large
        } else {
            CodeSize::Small
        }
    }
}

/// Where generated code of some size stands against [`CodeLimits`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodeSize {
    /// Within the soft limit: kept as generated
    Small,
    /// Past the soft limit and within the hard limit: generated again with loops and
    /// interned variables where those apply, and kept when neither does
    Large,
    /// Past the hard limit: refused
    TooLarge,
}

#[cfg(test)]
impl CodeSize {
    pub(crate) fn of(bytes: usize) -> Self {
        CodeLimits::default().classify(bytes)
    }
}

/// `bytes` in whole MB, rounded up so code just past a limit never reads as the limit itself
fn megabytes(bytes: usize) -> usize {
    bytes.div_ceil(1 << 20)
}

/// What generated code of `bytes` over a `--max-code-mb` limit of `limit` bytes says: its
/// size, the limit and the limit that lets it through
pub(crate) fn over_limit(bytes: usize, limit: usize) -> String {
    let mb = megabytes(bytes);
    format!(
        "generated code is {mb} MB, over the {} MB limit (--max-code-mb {mb} lets it through)",
        limit >> 20
    )
}

/// The refusal of a model whose generated code is `bytes`, past `limit`
pub(crate) fn too_large(bytes: usize, limit: usize, live: bool) -> String {
    // the liveness atoms restage the actions, so a model may fit without them
    let hint = if live {
        " (--skip-liveness checks safety only)"
    } else {
        ""
    };
    format!(
        "{}: runtime set operations unroll per element{hint}",
        over_limit(bytes, limit)
    )
}

/// Generates the model and its code with leaves of many records and untyped model values,
/// such as a variable that starts at `NULL` and later holds records, typed as variant
/// records, which do not unroll per value. Should that generation fail, as on an operation a
/// variant record does not take, it is made again with those leaves typed as enums, which
/// take every operation on constants
pub(crate) fn generate_nullable(args: &Args) -> Result<(Model, Report, String)> {
    ty::NULLABLE_RECORDS.set(ty::Nullable::Variant);
    let first = generate_interned(args);
    if first.is_ok() || ty::NULLABLE_RECORDS.get() != ty::Nullable::Used {
        return first;
    }
    ty::NULLABLE_RECORDS.set(ty::Nullable::Enum);
    let out = generate_interned(args);
    ty::NULLABLE_RECORDS.set(ty::Nullable::Variant);
    let (model, mut report, src) = match out {
        Ok(out) => out,
        // with variant records the model generated, over the code limit, so raising the limit
        // is what lets it through, whatever stopped the enums
        Err(e) => {
            return Err(match first {
                Err(over) if over.downcast_ref::<OverLimit>().is_some() => over,
                _ => e,
            });
        }
    };
    if let Err(e) = first {
        report.notes.push(format!(
            "variables of NULL or many records are enums, as typed as variant records the model failed to generate: {e:#}"
        ));
    }
    Ok((model, report, src))
}

/// What `generate_interned` puts around the failure of a model that generated over the code
/// limit and then failed with its sets interned
#[derive(Debug)]
pub(crate) struct OverLimit(String);

impl std::fmt::Display for OverLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The first generation whose code passed the soft code limit: its size, the limit, and the
/// variables interned to bring it under
struct Oversize {
    bytes: usize,
    limit: usize,
    vars: Vec<String>,
}

/// Generates the model and its code, holding a variable as interned handles (`Ty::Dyn`)
/// where no packed type holds its values: a set over a universe too wide for a bitset, a set
/// Next stores values with no small listing into, or sets whose unrolled code passes
/// `--max-code-mb` (16 MB by default). Each such variable is found by one failed or flagged
/// generation and typed again, so a model with none generates exactly as before. A model that
/// generated over the limit and then fails to generate with its sets interned says so, with
/// the limit that lets the first generation through, since that error alone would not say the
/// model generates
fn generate_interned(args: &Args) -> Result<(Model, Report, String)> {
    let mut oversize = None;
    intern_until_generated(args, &mut oversize).map_err(|e| match oversize {
        Some(Oversize { bytes, limit, vars }) if !vars.is_empty() => {
            e.wrap_err(OverLimit(format!(
                "{}, and the model does not generate with {} held as interned handles instead",
                over_limit(bytes, limit),
                vars.join(", ")
            )))
        }
        Some(Oversize { bytes, limit, .. }) => e.wrap_err(OverLimit(format!(
            "{}, and the model does not generate with member loops instead",
            over_limit(bytes, limit)
        ))),
        None => e,
    })
}

/// `generate_interned`'s rounds, recording in `oversize` the first generation over the code
/// limit
fn intern_until_generated(
    args: &Args,
    oversize: &mut Option<Oversize>,
) -> Result<(Model, Report, String)> {
    /// The most variables typed as interned handles one after another
    const MAX_DYN: usize = 64;
    let limits = args.code_limits();
    let mut args = args.clone();
    const_eval::begin_generation();
    // the failure that made the sparse variables interned, reported if the model still fails
    let mut sparse_err: Option<(Vec<String>, color_eyre::eyre::Report)> = None;
    // why an action's `\E` over many members walks them in a loop, noted on the result
    let mut loops_why: Option<String> = None;
    let loops_note = |why: &str| {
        format!(
            "an action's \\E over a runtime set of more than {} members walks them in a loop, as unrolling them {why}",
            stage::WITNESS_ELEMS
        )
    };
    let mut best_large: Option<(Model, Report, String)> = None;
    loop {
        stage::DYN_WANT.with(|w| w.borrow_mut().clear());
        stage::SPARSIFIED.with(|s| s.borrow_mut().clear());
        stage::UNROLLED_MEMBERS.with(|u| u.set(false));
        let res = generate(&args);
        let wanted = stage::DYN_WANT.with(|w| w.take());
        let sparse = stage::SPARSIFIED.with(|s| s.take());
        let unrolled = stage::UNROLLED_MEMBERS.with(|u| u.get());
        let mut grew = false;
        for (v, why) in wanted {
            if let Entry::Vacant(e) = args.dyn_vars.entry(v) {
                e.insert(why);
                grew = true;
            }
        }
        let err = match res {
            Ok(mut out) if !grew => {
                if let Some(why) = &loops_why {
                    out.1.notes.push(loops_note(why));
                }
                let src = emit::file(&out.0, &out.1);
                let size = limits.classify(src.len());
                let Some(limit) = limits.soft.filter(|&l| src.len() > l) else {
                    return Ok((out.0, out.1, src));
                };
                let first = oversize.get_or_insert_with(|| Oversize {
                    bytes: src.len(),
                    limit,
                    vars: Vec::new(),
                });
                let unrolled_here = out.0.unrolled_members;
                let widest = out
                    .0
                    .layout
                    .vars
                    .iter()
                    .filter(|(n, l)| !args.dyn_vars.contains_key(n) && l.set_bits() > 64)
                    .max_by_key(|(_, l)| l.set_bits())
                    .map(|(v, l)| (v.clone(), l.set_bits()));
                let src_len = src.len();
                let mut keep = Some((out.0, out.1, src));
                // Remember a valid `Large` (within the hard limit) build so an interned-handle
                // size-reduction retry that fails falls back to it instead of refusing the spec
                if size == CodeSize::Large
                    && best_large.as_ref().is_none_or(|b| src_len < b.2.len())
                {
                    best_large = keep.take();
                }
                // unrolling an action's `\E` over a set's members folds each one, which is
                // smaller than a loop for most models, but not where each member's branch is
                // large; a packed loop is tried before any variable is interned
                if !args.member_loops && unrolled_here {
                    args.member_loops = true;
                    loops_why = Some(format!(
                        "is over the {} MB limit (--max-code-mb)",
                        limit >> 20
                    ));
                    continue;
                }
                // the code unrolls a set operation per element of a wide set: held as a
                // handle, the set is looped over at run time instead
                if let Some((v, bits)) = widest {
                    let why = format!(
                        "its sets range over {bits} values, and the generated code unrolled per value is {} MB, over the {} MB limit (--max-code-mb)",
                        megabytes(src_len),
                        limit >> 20
                    );
                    first.vars.push(v.clone());
                    args.dyn_vars.insert(v, why);
                    continue;
                }
                // a sparse set's operations unroll per slot and member field instead
                if sparse.is_empty() {
                    return Ok(best_large.or(keep).unwrap());
                }
                for v in sparse {
                    let why = format!(
                        "its sets range over more than {} values, and the generated code unrolled per slot of the sparse set that packs them is {} MB, over the {} MB limit (--max-code-mb)",
                        ty::MAX_SET_BITS,
                        megabytes(src_len),
                        limit >> 20
                    );
                    first.vars.push(v.clone());
                    args.dyn_vars.insert(v, why);
                }
                continue;
            }
            Ok(_) => None,
            Err(e) => Some(e),
        };
        if let Some(e) = err {
            if grew {
                // a variable flagged during the failed run may be what failed it
            } else if !args.member_loops && unrolled && format!("{e}").contains("temporaries") {
                // staging an action's `\E` per member can pass the limit where a loop stays
                // within it
                args.member_loops = true;
                loops_why = Some(format!("passes {} temporaries", args.temps_limit()));
            } else if let Some((v, why)) = dyn_candidate(&format!("{e:#}"))
                && !args.dyn_vars.contains_key(&v)
            {
                args.dyn_vars.insert(v, why);
            } else if args.arena_temps.is_none()
                && let Some(why) = temp_candidate(&format!("{e:#}"))
            {
                args.arena_temps = Some(why);
            } else if sparse_err.is_none() && !sparse.is_empty() {
                // a sparse set packs a wide set statically but supports fewer operations: held
                // as handles, the variables take every operation the arena has
                for v in &sparse {
                    args.dyn_vars.entry(v.clone()).or_insert_with(|| {
                        format!(
                            "{v}: its sets range over more than {} values, and the sparse set that packs them does not support every operation the model applies to it",
                            ty::MAX_SET_BITS
                        )
                    });
                }
                sparse_err = Some((sparse.into_iter().collect(), e));
            } else if let Some(fallback) = best_large.take() {
                return Ok(fallback);
            } else if let Some((vars, first)) = sparse_err {
                return Err(first.wrap_err(format!(
                    "the model does not generate with {} held as interned handles either: {e:#}",
                    vars.join(", ")
                )));
            } else {
                return Err(e);
            }
        }
        if args.dyn_vars.len() > MAX_DYN {
            if let Some(fallback) = best_large.take() {
                return Ok(fallback);
            }
            bail!("more than {MAX_DYN} variables need interned handles");
        }
    }
}

/// The reason a generation error gives for a runtime set no packed type holds, when the
/// model can compute it in the interned arena instead
fn temp_candidate(msg: &str) -> Option<String> {
    const TEMP: [&str; 3] = [
        "a set literal whose runtime elements have no known range",
        "on set literals with runtime elements",
        "SUBSET of a runtime set of up to",
    ];
    let line = msg.lines().find(|l| TEMP.iter().any(|w| l.contains(w)))?;
    // the reason up to the value it quotes, which can run to pages
    let line = line
        .trim()
        .trim_start_matches(|c: char| c.is_ascii_digit() || c == ':')
        .trim();
    Some(line.split(": Elems(").next().unwrap_or(line).to_string())
}

/// The variable a generation error says no packed type holds, with why, when it is one an
/// interned handle holds instead
fn dyn_candidate(msg: &str) -> Option<(String, String)> {
    const WIDE: [&str; 5] = [
        "is too wide to pack as a bitset",
        "keys is too wide to pack",
        "leave no room for one in a word",
        "is too wide for a bitset",
        "SYMMETRY permutes the members of a sparse set",
    ];
    let line = msg.lines().find(|l| WIDE.iter().any(|w| l.contains(w)))?;
    let line = line
        .trim()
        .trim_start_matches(|c: char| c.is_ascii_digit() || c == ':' || c == ' ');
    let (path, why) = line.split_once(": ")?;
    let var: String = path
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    (!var.is_empty()).then(|| (var, format!("{path}: {why}")))
}

/// Generates the model. A leaf Init gives integers that Next also gives a model value or a
/// string is typed as an enum of every value it stores, which only settles when Next's
/// arithmetic on it does: a counter guarded by `x < 3` adds `x + 1` for every member, since
/// staging does not see the guard. When the rounds never settle, or generation fails, say
/// because Next also stores an integer of a range too wide to list there, every such leaf
/// stays an integer, so storing a value of another kind there stops the run as an
/// overflow. Then each is typed as an enum again where the model still generates, so only
/// the leaves whose enum fails stay integers
fn generate_leaves(args: &Args) -> Result<(Model, Report)> {
    let first = match generate_rounds(args) {
        Err(e) => e,
        out => return out,
    };
    let (leaves, why) = if let Some(w) = first.downcast_ref::<StillWidening>() {
        (
            w.leaves.clone(),
            "typing them as enums kept widening".to_string(),
        )
    } else if let Some(p) = first.downcast_ref::<Promoted>() {
        (
            p.leaves.clone(),
            format!("typing them as enums failed: {p}"),
        )
    } else {
        return Err(first);
    };
    if leaves.is_empty() {
        return Err(first);
    }
    let with = |stay: &BTreeSet<String>| Args {
        int_leaves: args.int_leaves.union(stay).cloned().collect(),
        ..args.clone()
    };
    let mut stay = leaves.clone();
    let mut out = match generate_rounds(&with(&stay)) {
        Ok(out) => out,
        // the enum's own failure, which the leaves staying integers did not get past
        Err(e) => {
            return match first.downcast::<Promoted>() {
                Ok(p) => Err(p.cause),
                Err(_) => Err(e),
            };
        }
    };
    for leaf in &leaves {
        let mut fewer = stay.clone();
        fewer.remove(leaf);
        if let Ok(o) = generate_rounds(&with(&fewer)) {
            stay = fewer;
            out = o;
        }
    }
    let names: Vec<&str> = stay.iter().map(String::as_str).collect();
    out.1.notes.push(format!(
        "{}: integer leaves that Next also stores other kinds of values into stay integers, so storing one stops the run as an overflow: {why}",
        names.join(", ")
    ));
    Ok(out)
}

/// The least and greatest integers `xs` hold
fn int_extent<'x>(xs: impl Iterator<Item = &'x CV>) -> Option<(i64, i64)> {
    xs.filter_map(CV::int_extent)
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
}

/// The inferred universes widened past their integer room across generation rounds (see
/// `stage::PAST_ROOM`)
#[derive(Default)]
struct Rooms {
    /// The values that widened each universe past its room, dropped if it is held there
    past: BTreeMap<String, BTreeSet<CV>>,
    /// The values that widened each universe past its room under the current invariant
    /// bounds, which a round's values creep on from
    phase: BTreeMap<String, BTreeSet<CV>>,
    /// The rounds under the current invariant bounds in which each universe widened past its
    /// room
    rounds: BTreeMap<String, usize>,
    /// The rounds under the current invariant bounds in which each universe crept on past
    /// its room
    creeps: BTreeMap<String, usize>,
}

impl Rooms {
    /// Starts the rounds under widened invariant bounds: a value listed from a widened
    /// integer's range reaches past the ones before by as much as the bound widened, which is
    /// no creep from the universe's own members, so creeping and rounds count afresh
    fn widened_bounds(&mut self) {
        self.phase.clear();
        self.rounds.clear();
        self.creeps.clear();
    }

    /// Widens `extra` by the round's `stage::WIDEN` requests and takes its `stage::PAST_ROOM`
    /// ones, holding each universe that keeps creeping on past its room, or widened past it
    /// too many rounds, to the room in `args` and dropping its values past the room from
    /// `extra`: whether a universe grew or was newly held, so the round must run again
    fn settle(&mut self, args: &mut Args, extra: &mut BTreeMap<String, BTreeSet<CV>>) -> bool {
        // a value another universe widened to hold in an earlier round is a copy of one a
        // variable may hold, as `dst' = src` stores a round after `src` widens, rather than
        // one listed from a runtime integer's range; a value only another variable's Init
        // gives, or one two universes reach in the same round, is listed
        let copied = |t: &str, x: &CV| extra.iter().any(|(w, xs)| w != t && xs.contains(x));
        let mut wider: BTreeMap<String, (Vec<CV>, i64)> = BTreeMap::new();
        for (t, x, slack) in stage::PAST_ROOM.with(|p| p.take()) {
            if !copied(&t, &x) {
                wider.entry(t).or_insert((Vec::new(), slack)).0.push(x);
            }
        }
        let mut grew = false;
        for (t, x) in stage::WIDEN.with(|w| w.take()) {
            grew |= extra.entry(t).or_default().insert(x);
        }
        for (t, (xs, slack)) in wider {
            let before = self.phase.get(&t).and_then(|p| int_extent(p.iter()));
            let creeps = match (before, int_extent(xs.iter())) {
                (Some((pl, ph)), Some((nl, nh))) => {
                    (ph < nh && nh - ph <= slack) || (nl < pl && pl - nl <= slack)
                }
                _ => false,
            };
            self.phase
                .entry(t.clone())
                .or_default()
                .extend(xs.iter().cloned());
            self.past.entry(t.clone()).or_default().extend(xs);
            let crept = self.creeps.entry(t.clone()).or_insert(0);
            *crept += usize::from(creeps);
            let n = self.rounds.entry(t.clone()).or_insert(0);
            *n += 1;
            if (*crept >= stage::CREEP_ROUNDS || *n > stage::PAST_ROOM_ROUNDS)
                && args.held_rooms.insert(t.clone())
            {
                if let (Some(e), Some(p)) = (extra.get_mut(&t), self.past.get(&t)) {
                    e.retain(|x| !p.contains(x));
                }
                grew = true;
            }
        }
        grew
    }
}

/// Generates the model, regenerating while inferred universes or invariant bounds widen
pub(crate) fn generate_rounds(args: &Args) -> Result<(Model, Report)> {
    // inferred universes grow until no successor stores a value outside them
    let mut extra: BTreeMap<String, BTreeSet<CV>> = BTreeMap::new();
    let mut round = 0;
    let none = BTreeMap::new();
    let mut promoted = BTreeSet::new();
    let mut args = args.clone();
    let mut rooms = Rooms::default();
    let out = loop {
        stage::WIDEN.with(|w| w.borrow_mut().clear());
        stage::REACH.with(|r| r.borrow_mut().clear());
        stage::PAST_ROOM.with(|p| p.borrow_mut().clear());
        let res = compile(&args, &extra, &none, &mut promoted);
        let grew = rooms.settle(&mut args, &mut extra);
        if !grew {
            let reach = stage::REACH.with(|r| r.take());
            if reach.is_empty() || res.is_err() {
                break res?;
            }
            // staged with every invariant bound as written, which every explored state is
            // inside, the successors reach `reach` past them; generating again with the
            // bounds widened that far encodes those successors so their violation is
            // checked. A value such a successor stores into an inferred universe, as
            // `seen' = {s'[2]}` does, grows it as before. The wider bounds can still fail a
            // check the first run passed, such as a symmetry whose keys widened apart; then
            // the bounds stay as written, and a successor past one stops the run as an
            // overflow, as before widening
            let mut wide_extra = extra.clone();
            let mut wide_round = 0;
            rooms.widened_bounds();
            let wide = loop {
                stage::WIDEN.with(|w| w.borrow_mut().clear());
                stage::PAST_ROOM.with(|p| p.borrow_mut().clear());
                let out = compile(&args, &wide_extra, &reach, &mut BTreeSet::new());
                // a successor past a widened bound can store into a universe past its room too
                let grew = rooms.settle(&mut args, &mut wide_extra);
                wide_round += 1;
                if out.is_err() || !grew || wide_round > 64 {
                    break out.and_then(|o| {
                        if grew {
                            bail!("inferred types still widening after 64 rounds")
                        } else {
                            Ok(o)
                        }
                    });
                }
            };
            break match wide {
                Ok(out) => out,
                Err(e) => {
                    let (model, mut report) = res?;
                    report.notes.push(format!(
                        "invariant bounds kept as written, so a successor past one stops the run as an overflow: widening them failed: {e}"
                    ));
                    (model, report)
                }
            };
        }
        round += 1;
        if round > 64 {
            return Err(StillWidening { leaves: promoted }.into());
        }
    };
    Ok(out)
}

/// Variables that `next_ast` never primes (outside `UNCHANGED` of plain state variables or
/// tuples of them), so no transition can assign them a value other than the one `Init` gave
/// them. Returns an empty set conservatively whenever any construct could prime an unknown
/// variable (such as a primed parameter, higher-order call, instantiated scope, or skipped def).
fn unchanged_in_next(g: &Gen, next_ast: &Ast, next_env: &Env) -> HashSet<String> {
    if next_env.is_some() {
        return HashSet::new();
    }
    let vars: HashSet<&str> = g.vars.iter().map(String::as_str).collect();
    let resolve_def = |n: &str| -> Option<&Def> {
        let r = g.subst.get(n).map_or(n, String::as_str);
        g.defs.get(r).copied()
    };
    let is_opaque = |n: &str| -> bool {
        let r = g.subst.get(n).map_or(n, String::as_str);
        g.skipped_defs.contains_key(r) || r.contains('!')
    };
    let is_inst_def = |d: &Def| -> bool { g.inst_scope.contains_key(&(d as *const Def as usize)) };

    struct Walk<'a, 'f> {
        vars: &'f HashSet<&'a str>,
        resolve_def: &'f dyn Fn(&str) -> Option<&'a Def>,
        is_opaque: &'f dyn Fn(&str) -> bool,
        is_inst_def: &'f dyn Fn(&Def) -> bool,
        primed: HashSet<&'a str>,
        seen: HashSet<(usize, bool)>,
    }

    impl<'a> Walk<'a, '_> {
        /// Whether `e` expands purely to state variables and tuples of them, so `UNCHANGED e`
        /// only copies each variable's current value to its primed slot
        fn pure_var_tuple(
            &self,
            e: &'a Ast,
            params: &HashSet<&str>,
            let_defs: &HashSet<&str>,
            seen: &mut HashSet<usize>,
        ) -> bool {
            match e {
                Ast::Ident(n) => {
                    if params.contains(n.as_str())
                        || let_defs.contains(n.as_str())
                        || (self.is_opaque)(n)
                    {
                        return false;
                    }
                    if self.vars.contains(n.as_str()) {
                        return true;
                    }
                    if let Some(d) = (self.resolve_def)(n)
                        && d.params.is_empty()
                    {
                        if (self.is_inst_def)(d) {
                            return false;
                        }
                        let ptr = d as *const Def as usize;
                        if !seen.insert(ptr) {
                            return false;
                        }
                        let empty = HashSet::new();
                        let ok = self.pure_var_tuple(&d.body, &empty, &empty, seen);
                        seen.remove(&ptr);
                        return ok;
                    }
                    false
                }
                Ast::Tuple(xs) => xs
                    .iter()
                    .all(|x| self.pure_var_tuple(x, params, let_defs, seen)),
                Ast::Label(x) => self.pure_var_tuple(x, params, let_defs, seen),
                _ => false,
            }
        }
        fn visit(
            &mut self,
            e: &'a Ast,
            params: &HashSet<&'a str>,
            let_defs: &HashSet<&'a str>,
            under_prime: bool,
        ) -> Option<()> {
            match e {
                Ast::Num(_) | Ast::Str(_) | Ast::Bool(_) | Ast::At => Some(()),
                Ast::Ident(n) => {
                    if params.contains(n.as_str()) || let_defs.contains(n.as_str()) {
                        return if under_prime { None } else { Some(()) };
                    }
                    if let Some(&v) = self.vars.get(n.as_str()) {
                        if under_prime {
                            self.primed.insert(v);
                        }
                        return Some(());
                    }
                    if (self.is_opaque)(n) {
                        return None;
                    }
                    if let Some(d) = (self.resolve_def)(n)
                        && d.params.is_empty()
                    {
                        if (self.is_inst_def)(d) {
                            return None;
                        }
                        let key = (d as *const Def as usize, under_prime);
                        if self.seen.insert(key) {
                            let empty = HashSet::new();
                            self.visit(&d.body, &empty, &empty, under_prime)?;
                        }
                    }
                    Some(())
                }
                Ast::Apply(n, args) => {
                    for a in args {
                        self.visit(a, params, let_defs, under_prime)?;
                    }
                    if params.contains(n.as_str()) {
                        return None;
                    }
                    if let_defs.contains(n.as_str()) {
                        return if under_prime { None } else { Some(()) };
                    }
                    if (self.is_opaque)(n) {
                        return None;
                    }
                    if let Some(d) = (self.resolve_def)(n) {
                        if (self.is_inst_def)(d) {
                            return None;
                        }
                        let key = (d as *const Def as usize, under_prime);
                        if self.seen.insert(key) {
                            let body_params: HashSet<&'a str> =
                                d.params.iter().map(String::as_str).collect();
                            let empty = HashSet::new();
                            self.visit(&d.body, &body_params, &empty, under_prime)?;
                        }
                    }
                    Some(())
                }
                Ast::Prime(x) => self.visit(x, params, let_defs, true),
                Ast::Unchanged(x) => {
                    let mut seen = HashSet::new();
                    if !under_prime && self.pure_var_tuple(x, params, let_defs, &mut seen) {
                        Some(())
                    } else {
                        self.visit(x, params, let_defs, true)
                    }
                }
                Ast::Label(x) | Ast::Not(x) | Ast::Neg(x) | Ast::Prefix(_, x) => {
                    self.visit(x, params, let_defs, under_prime)
                }
                Ast::And(xs)
                | Ast::Or(xs)
                | Ast::Product(xs)
                | Ast::SetEnum(xs)
                | Ast::Tuple(xs) => {
                    for x in xs {
                        self.visit(x, params, let_defs, under_prime)?;
                    }
                    Some(())
                }
                Ast::Bin(_, a, b) | Ast::FuncSet(a, b) => {
                    self.visit(a, params, let_defs, under_prime)?;
                    self.visit(b, params, let_defs, under_prime)
                }
                Ast::If(c, a, b) => {
                    self.visit(c, params, let_defs, under_prime)?;
                    self.visit(a, params, let_defs, under_prime)?;
                    self.visit(b, params, let_defs, under_prime)
                }
                Ast::Case(arms, other) => {
                    for (p, a) in arms {
                        self.visit(p, params, let_defs, under_prime)?;
                        self.visit(a, params, let_defs, under_prime)?;
                    }
                    if let Some(o) = other {
                        self.visit(o, params, let_defs, under_prime)?;
                    }
                    Some(())
                }
                Ast::Let(defs, body) => {
                    if under_prime {
                        return None;
                    }
                    let mut inner_lets = let_defs.clone();
                    for d in defs {
                        inner_lets.insert(d.name.as_str());
                    }
                    for d in defs {
                        let mut def_params = params.clone();
                        for p in &d.params {
                            def_params.insert(p.as_str());
                        }
                        self.visit(&d.body, &def_params, &inner_lets, false)?;
                    }
                    self.visit(body, params, &inner_lets, false)
                }
                Ast::Quant(_, bs, body) | Ast::SetMap(body, bs) | Ast::FuncCons(bs, body) => {
                    let mut inner_params = params.clone();
                    for b in bs {
                        self.visit(&b.set, &inner_params, let_defs, under_prime)?;
                        for n in &b.names {
                            inner_params.insert(n.as_str());
                        }
                    }
                    self.visit(body, &inner_params, let_defs, under_prime)
                }
                Ast::Choose(b, body) | Ast::SetFilter(b, body) => {
                    self.visit(&b.set, params, let_defs, under_prime)?;
                    let mut inner_params = params.clone();
                    for n in &b.names {
                        inner_params.insert(n.as_str());
                    }
                    self.visit(body, &inner_params, let_defs, under_prime)
                }
                Ast::Record(fs) | Ast::RecordSet(fs) => {
                    for (_, v) in fs {
                        self.visit(v, params, let_defs, under_prime)?;
                    }
                    Some(())
                }
                Ast::Except(base, ups) => {
                    self.visit(base, params, let_defs, under_prime)?;
                    for (path, val) in ups {
                        for el in path {
                            if let PathEl::Idx(ixs) = el {
                                for ix in ixs {
                                    self.visit(ix, params, let_defs, under_prime)?;
                                }
                            }
                        }
                        self.visit(val, params, let_defs, under_prime)?;
                    }
                    Some(())
                }
                Ast::App(f, args) => {
                    self.visit(f, params, let_defs, under_prime)?;
                    for a in args {
                        self.visit(a, params, let_defs, under_prime)?;
                    }
                    Some(())
                }
                Ast::Field(x, _) => self.visit(x, params, let_defs, under_prime),
                Ast::Lambda(ps, body) => {
                    if under_prime {
                        return None;
                    }
                    let mut inner_params = params.clone();
                    for p in ps {
                        inner_params.insert(p.as_str());
                    }
                    self.visit(body, &inner_params, let_defs, false)
                }
                Ast::BoxAction(a, sub) => {
                    self.visit(a, params, let_defs, under_prime)?;
                    let mut seen = HashSet::new();
                    if !under_prime && self.pure_var_tuple(sub, params, let_defs, &mut seen) {
                        Some(())
                    } else {
                        self.visit(sub, params, let_defs, true)
                    }
                }
                // ENABLED evaluates primes in its own scope without assigning outer primed vars
                Ast::Temporal("ENABLED", _) if !under_prime => Some(()),
                Ast::LetInstance(_, _) | Ast::Temporal(_, _) => None,
            }
        }
    }

    let mut walk = Walk {
        vars: &vars,
        resolve_def: &resolve_def,
        is_opaque: &is_opaque,
        is_inst_def: &is_inst_def,
        primed: HashSet::new(),
        seen: HashSet::new(),
    };
    let empty = HashSet::new();
    if walk.visit(next_ast, &empty, &empty, false).is_none() {
        return HashSet::new();
    }
    g.vars
        .iter()
        .filter(|v| !walk.primed.contains(v.as_str()))
        .cloned()
        .collect()
}
