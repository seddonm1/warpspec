//! What a GPU backend's host needs to know about a lowered model besides its code: words
//! per state, Init's states, the invariants' names, how a stopped search reads and the
//! liveness pass the PROPERTIES need. The generator writes it as JSON beside the MSL or CUDA
//! C++ it lowers, and the Metal and CUDA hosts read it back through [`ModelMeta::parse`]

use serde::{Deserialize, Serialize};

/// What the host needs to know about a model besides its code
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelMeta {
    /// The model's name, for reports
    pub name: String,
    /// u64 words per state
    pub words: usize,
    /// Init's states that satisfy the CONSTRAINT, `words` words each
    pub init: Vec<u64>,
    /// Init's states as TLC counts them generated, before the CONSTRAINT
    pub init_generated: u64,
    pub check_deadlock: bool,
    /// The cfg's invariants, in the order `invariants_hold` numbers them from 1
    pub invariant_names: Vec<String>,
    /// Flags on an invariant code for an evaluation error, or a value outside the encoding
    pub inv_eval_error: u32,
    pub inv_overflow: u32,
    /// The liveness pass the cfg's PROPERTIES need, or None when they need none. Required, so
    /// metadata that predates it fails to parse unless it goes through [`ModelMeta::parse`]
    // an explicit deserializer, since serde reads a missing Option field as None
    #[serde(deserialize_with = "Option::deserialize")]
    pub liveness: Option<Liveness>,
    /// Whether the cfg has a SYMMETRY, under which Init's states are seeded in order
    pub symmetry: bool,
    /// Whether the cfg's VIEW fingerprints the states, so one fingerprint can stand for
    /// several: a host refuses the modes that need one state per fingerprint. Absent when false
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub view: bool,
    /// Whether TLC stops with an error evaluating the VIEW of an initial state once Init's
    /// states before it are checked, as a host must stop too. Absent when false
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub view_init_error: bool,
    /// Whether `invariants_hold` fails with one code only: one invariant, whose evaluation
    /// raises no error and gives no value outside the encoding, so the lowest code a level
    /// reports is the first failure TLC meets. Absent when false
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inv_one_code: bool,
    /// Used bits of the one packed word that is each state's own key (the generated model's
    /// `DENSE_KEY_BITS`), which a plain search may keep in a dense bitmap
    /// (`warpspec_store::dense`) in place of its fingerprint table. 0, and absent, for every
    /// other model
    #[serde(default, skip_serializing_if = "is_zero")]
    pub dense_key_bits: u32,
    /// The widest integer the model's code holds, in bits, which decides whether a compiler
    /// without 128-bit integers can take it; 0 from a generator that predates it, whose
    /// lowerings held nothing wider than the platform's compiler
    #[serde(default)]
    pub int_bits: u32,
    /// For a model that calls the checker's runtime as it runs TLC's `TLCGet`, `TLCSet`,
    /// `Print` or `PrintT`; absent from the metadata of every other model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<Runtime>,
    /// The checks TLC makes on the states CONSTRAINT or ACTION_CONSTRAINT prunes, and whether
    /// the lowered code makes them; [`Pruned::None`] for a model without any, and absent then
    #[serde(default, skip_serializing_if = "Pruned::is_none")]
    pub pruned: Pruned,
    /// The place in Init's order of each kept initial state, then each entry of `pruned`'s
    /// `init`; empty when the places are the entries' own indices
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub init_at: Vec<u32>,
}

/// The checks a model makes on the states CONSTRAINT or ACTION_CONSTRAINT prunes, as the
/// lowered code has them
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Pruned {
    /// The model has no such checks
    #[default]
    None,
    /// It has them, and the lowered code skips them, so a backend that searches with it would
    /// pass a violation only a pruned state shows: a host refuses it
    Skipped,
    /// The lowered code makes them, reporting each failure to its sink's `pruned`
    Checked(PrunedCodes),
}

impl Pruned {
    pub fn is_none(&self) -> bool {
        matches!(self, Pruned::None)
    }

    /// The codes, for a model whose lowered code checks pruned states
    pub fn codes(&self) -> Option<&PrunedCodes> {
        match self {
            Pruned::Checked(c) => Some(c),
            Pruned::None | Pruned::Skipped => None,
        }
    }
}

/// How the codes of failed checks on pruned states read (host/src/generated.rs `PrunedFail`)
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrunedCodes {
    /// Init's states the CONSTRAINT prunes that fail a check, one code each
    pub init: Vec<u32>,
    /// The flag set in the code of a failed PROPERTY conjunct rather than an invariant
    pub property: u32,
    /// The code of a successor whose sequence its slot cut short, 0 when no slot does
    pub truncated: u32,
    /// The words of the family cursor a pruned successor's trace record carries
    #[serde(default = "one")]
    pub cursor_words: usize,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

fn one() -> usize {
    1
}

/// A failed check on a pruned state, parsed from its nonzero code
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrunedFail {
    /// An `invariants_hold` code
    Invariant(u32),
    /// A PROPERTY conjunct, which only the liveness pass checks
    Property,
    /// A sequence cut short at its capacity, which stops a run as an encoding overflow
    Truncated,
}

impl PrunedCodes {
    /// Flag masks for decoding pruned-state failure codes through `warpspec-abi`
    fn abi_codes(&self, eval_error: u32, overflow: u32) -> warpspec_abi::PrunedCodes {
        warpspec_abi::PrunedCodes {
            property: self.property,
            truncated: self.truncated,
            eval_error,
            overflow,
        }
    }

    /// The failure the nonzero `code` names
    pub fn parse(&self, code: u32) -> PrunedFail {
        match self
            .abi_codes(warpspec_abi::INV_EVAL_ERROR, warpspec_abi::INV_OVERFLOW)
            .decode_pruned(code)
        {
            Some(warpspec_abi::DecodedPrunedCode::Truncated) => PrunedFail::Truncated,
            Some(warpspec_abi::DecodedPrunedCode::Property { .. }) => PrunedFail::Property,
            Some(warpspec_abi::DecodedPrunedCode::Invariant(_)) | None => {
                PrunedFail::Invariant(code)
            }
        }
    }

    /// For a code where [`PrunedCodes::parse`] returned [`PrunedFail::Property`], returns
    /// `(init_index, is_error)`: the 0-based index into [`LiveMeta::init`] and whether the
    /// property failed with an evaluation or encoding error rather than evaluating false
    pub fn parse_property(
        &self,
        code: u32,
        inv_eval_error: u32,
        inv_overflow: u32,
    ) -> Option<(usize, bool)> {
        match self
            .abi_codes(inv_eval_error, inv_overflow)
            .decode_pruned(code)
        {
            Some(warpspec_abi::DecodedPrunedCode::Property {
                index,
                eval_error,
                overflow,
            }) => Some((index, eval_error || overflow)),
            _ => None,
        }
    }

    /// What Init's pruned states fail, as a search folds them into its first level: error bits
    /// (1 for an invariant, 4 for a sequence cut short) and the lowest invariant code
    pub fn init_failure(&self) -> Stop {
        let mut stop = Stop::new(0, 0);
        for &c in &self.init {
            if c == 0 {
                continue;
            }
            match self.parse(c) {
                PrunedFail::Invariant(c) => {
                    stop.err |= warpspec_abi::ERR_INVARIANT;
                    stop.inv = first_failure(stop.inv, c);
                }
                PrunedFail::Truncated => stop.err |= warpspec_abi::ERR_ENCODING,
                PrunedFail::Property => {}
            }
        }
        stop
    }
}

/// The failure of two invariant codes that a run reports: the lowest, 0 being none
pub fn first_failure(a: u32, b: u32) -> u32 {
    match (a, b) {
        (0, x) | (x, 0) => x,
        (a, b) => a.min(b),
    }
}

/// What the runner needs to know of a model that calls the checker's runtime
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Runtime {
    /// The search must run on one worker, as the model writes TLC's registers
    pub one_worker: bool,
    /// The model prints with Print or PrintT, so one worker checks in TLC's order
    #[serde(default)]
    pub prints: bool,
}

/// The liveness pass of a model whose PROPERTIES need one
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Liveness {
    /// The `live` module's atoms are in the code as `live_state` and `live_step`
    Lowered(LiveMeta),
    /// The backend cannot run the pass, for the reason given; the CPU checks liveness
    Unsupported(String),
}

/// The `live` module's tables (gen/src/emit.rs `live`), as the liveness kernels read them;
/// [`crate::ir::Live`] serializes as this
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LiveMeta {
    /// Atoms over one state, then atoms over a step `s -> t`
    pub state_atoms: u32,
    pub step_atoms: u32,
    /// Labels of the state atoms, then the step atoms
    pub atom_names: Vec<String>,
    /// The SPECIFICATION's fairness constraints
    pub fair: Vec<Fair>,
    /// Property conjuncts checked on the initial states: (property, state atom)
    pub init: Vec<(String, u32)>,
    /// `[][A]_v` property conjuncts checked on every step Next generates: (property, step atom)
    pub action: Vec<(String, u32)>,
    /// One tableau per liveness check
    pub checks: Vec<Check>,
    /// TLC's liveness solutions (`OrderOfSolution[]`), in evaluation order
    pub solutions: Vec<Solution>,
    /// Under a VIEW, the state atoms the tableaux read, which TLC tests on each successor as
    /// Next generates it (`live_tableau`); empty otherwise
    #[serde(default)]
    pub tableau_atoms: Vec<u32>,
    /// Per-check safety-temporal accepting sink node index (`u32::MAX` for none), parallel to
    /// [`Self::checks`]; empty when no check has a safety sink or on older generated models
    #[serde(default)]
    pub safety_sinks: Vec<u32>,
}

/// One TLC liveness solution: its `checkAction` entries (`atom << 1 | step`), its `checkState`
/// state atoms, and its particle-tableau nodes (the first `init_nodes` initial), each an
/// ordered list of state literals `atom << 1 | positive`
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Solution {
    pub action: Vec<u32>,
    pub state: Vec<u32>,
    pub init_nodes: usize,
    pub nodes: Vec<Vec<u32>>,
}

/// `WF_v(A)` or `SF_v(A)`: the state atom `ENABLED <<A>>_v` and the step atom `<<A>>_v`
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Fair {
    pub strong: bool,
    pub enabled: u32,
    pub step: u32,
}

/// One liveness check: the property, its tableau's nodes and acceptance sets (lists of node
/// indices)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Check {
    pub property: String,
    pub nodes: Vec<Node>,
    pub accept: Vec<Vec<u32>>,
}

/// A tableau node: whether a behavior may start in it, its literals
/// (`atom << 2 | step << 1 | positive`) and its successors
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Node {
    pub init: bool,
    pub lits: Vec<u32>,
    pub succ: Vec<u32>,
}

impl LiveMeta {
    /// Whether evaluating the step atoms on real transitions discharges every PROPERTY.
    /// The separate pass still owns Init predicates, fairness and tableaux.
    pub fn actions_only(&self) -> bool {
        !self.action.is_empty()
            && self.init.is_empty()
            && self.checks.is_empty()
            && self.fair.is_empty()
    }

    /// u64 words of state atom bits per state, one at least
    pub fn state_words(&self) -> usize {
        (self.state_atoms as usize).div_ceil(64).max(1)
    }

    /// u64 words of step atom bits per edge, one at least
    pub fn step_words(&self) -> usize {
        (self.step_atoms as usize).div_ceil(64).max(1)
    }

    /// Whether every index in the tables is in range: a name per atom, fairness and property
    /// atoms of their kind, and literals, successors and acceptance sets within their check.
    /// The model ABI passes the atom names without a length, so a host reads exactly
    /// `state_atoms + step_atoms` of them
    pub fn check(&self) -> Result<(), String> {
        let (sa, ea) = (self.state_atoms, self.step_atoms);
        let names = self.atom_names.len();
        if Some(names) != (sa as usize).checked_add(ea as usize) {
            return Err(format!(
                "{names} atom names for {sa} state and {ea} step atoms"
            ));
        }
        let atom = |a: u32, step: bool, what: &str| {
            let n = if step { ea } else { sa };
            if a < n {
                Ok(())
            } else {
                let kind = if step { "step" } else { "state" };
                Err(format!("{what} names {kind} atom {a} of {n}"))
            }
        };
        for f in &self.fair {
            atom(f.enabled, false, "a fairness constraint")?;
            atom(f.step, true, "a fairness constraint")?;
        }
        for (p, a) in &self.init {
            atom(*a, false, p)?;
        }
        for (p, a) in &self.action {
            atom(*a, true, p)?;
        }
        for c in &self.checks {
            let n = c.nodes.len();
            let node = |q: &u32| {
                if (*q as usize) < n {
                    Ok(())
                } else {
                    Err(format!("{} names node {q} of {n}", c.property))
                }
            };
            for nd in &c.nodes {
                for l in &nd.lits {
                    atom(l >> 2, l & 2 != 0, &c.property)?;
                }
                nd.succ.iter().try_for_each(node)?;
            }
            c.accept.iter().flatten().try_for_each(node)?;
        }
        if !self.safety_sinks.is_empty() {
            if self.safety_sinks.len() != self.checks.len() {
                return Err(format!(
                    "{} safety_sinks for {} checks",
                    self.safety_sinks.len(),
                    self.checks.len()
                ));
            }
            for (k, &sink) in self.safety_sinks.iter().enumerate() {
                if sink != u32::MAX {
                    let nodes = &self.checks[k].nodes;
                    if (sink as usize) >= nodes.len() {
                        return Err(format!(
                            "{} safety_sink {sink} past {} nodes",
                            self.checks[k].property,
                            nodes.len()
                        ));
                    }
                    let nd = &nodes[sink as usize];
                    if !nd.lits.is_empty() || nd.succ != [sink] {
                        return Err(format!(
                            "{} safety_sink node {sink} is not a literal-free self-loop",
                            self.checks[k].property
                        ));
                    }
                    if !self.checks[k].accept.iter().all(|acc| acc.contains(&sink)) {
                        return Err(format!(
                            "{} safety_sink node {sink} is not accepting",
                            self.checks[k].property
                        ));
                    }
                    if nodes.iter().any(|n| n.lits.iter().any(|&l| l & 2 != 0)) {
                        return Err(format!(
                            "{} safety_sink tableau contains a step literal",
                            self.checks[k].property
                        ));
                    }
                }
            }
        }
        for &a in &self.tableau_atoms {
            atom(a, false, "the tableaux's atoms")?;
        }
        for (k, s) in self.solutions.iter().enumerate() {
            let what = format!("solution {k}");
            for &entry in &s.action {
                atom(entry >> 1, entry & 1 != 0, &what)?;
            }
            for &a in &s.state {
                atom(a, false, &what)?;
            }
            if s.init_nodes > s.nodes.len() {
                return Err(format!(
                    "{what} names {} initial nodes of {}",
                    s.init_nodes,
                    s.nodes.len()
                ));
            }
            for nd in &s.nodes {
                for &lit in nd {
                    atom(lit >> 1, false, &what)?;
                }
            }
        }
        Ok(())
    }

    /// Whether state atom `code - 1` (from a live function's 1-based error code) is only
    /// evaluated on an initial state in `LiveCheck.addInitState` (never in an expansion-time
    /// check or non-initial tableau node)
    pub fn only_found_on_init(&self, code: u32) -> bool {
        let Some(a) = code.checked_sub(1) else {
            return false;
        };
        let in_init_tab = self.solutions.iter().any(|s| {
            s.nodes[..s.init_nodes.min(s.nodes.len())]
                .iter()
                .any(|nd| nd.iter().any(|&l| l >> 1 == a))
        });
        let in_expanded = self.solutions.iter().any(|s| {
            s.action.iter().any(|&e| e & 1 == 0 && e >> 1 == a)
                || s.state.contains(&a)
                || s.nodes[s.init_nodes.min(s.nodes.len())..]
                    .iter()
                    .any(|nd| nd.iter().any(|&l| l >> 1 == a))
        });
        in_init_tab && !in_expanded
    }

    /// Whether state atom `code - 1` (from a live function's 1-based error code) is only
    /// evaluated in a tableau on non-initial states (never as an expansion-time `checkAction`
    /// or `checkState` atom), so a GPU recording error on admission is unambiguous
    pub fn only_found_on_admission(&self, code: u32) -> bool {
        let Some(a) = code.checked_sub(1) else {
            return false;
        };
        let in_tab = self
            .solutions
            .iter()
            .any(|s| s.nodes.iter().any(|nd| nd.iter().any(|&l| l >> 1 == a)));
        let in_expanded = self
            .solutions
            .iter()
            .any(|s| s.action.iter().any(|&e| e & 1 == 0 && e >> 1 == a) || s.state.contains(&a));
        in_tab && !in_expanded
    }

    /// The label of state atom `code - 1` (`base` 0) or step atom `code - 1` (`base`
    /// `state_atoms`), from a live function's 1-based error code
    pub fn atom_name(&self, base: u32, code: u32) -> &str {
        (base + code)
            .checked_sub(1)
            .and_then(|i| self.atom_names.get(i as usize))
            .map_or("?", String::as_str)
    }

    /// The error evaluating state atom `code - 1` (`base` 0) or step atom `code - 1` (`base`
    /// `state_atoms`) raised, in `phase`
    pub fn atom_error(&self, base: u32, code: u32, phase: AtomPhase) -> AtomError {
        AtomError {
            atom: self.atom_name(base, code).to_string(),
            phase,
        }
    }

    /// Checks [`LiveMeta::init`] in cfg order against `bits` and `live_state`'s 1-based error
    /// `err` (0 when every atom evaluated). Relies on `live_state` evaluating state atoms in
    /// ascending index order and stopping at the first error `err`, so an atom `a` was
    /// evaluated iff `err == 0 || a + 1 < err`
    pub fn check_init_props(&self, bits: &[u64], err: u32) -> InitPropCheck {
        warpspec_abi::check_init_props(&self.init, bits, err)
    }
}

/// What TLC has counted when it stops inside Init at a failure
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitCutoff {
    /// Init's states generated up to and including the failing one, pruned ones too
    pub generated: u64,
    /// Distinct kept states among them, the failing one too when kept, all still on the queue
    pub distinct: u64,
}

/// When evaluating a liveness atom raised an error, which decides how TLC reports it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomPhase {
    /// A PROPERTY's initial predicate on an initial state, which TLC evaluates as it computes
    /// Init, so the error stops it there (exit 75), with TLC's counts at that point
    Init(InitCutoff),
    /// An ordinary temporal atom on a kept initial state, which TLC evaluates as it adds the
    /// state to its liveness graph: TLC then computes Init again with every check forced, and
    /// that second pass decides its report, which the CPU's search replays
    Initial,
    /// Any other atom, which TLC evaluates in its search (exit 76)
    Search,
}

/// An error evaluating a liveness atom, with the label of the atom and when it was evaluated
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomError {
    pub atom: String,
    pub phase: AtomPhase,
}

/// The result of checking a model's initial-state PROPERTY predicates on one state
pub use warpspec_abi::InitPropCheck;

/// One initial state the generator kept or pruned: its index in `init` or `pruned`'s `init`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitItem {
    Kept(usize),
    Pruned(usize),
}

/// The first initial state that fails an invariant or encoding check, in Init's order
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitStop {
    pub at: u32,
    pub item: InitItem,
    pub stop: Stop,
}

/// Why a search stopped before exhausting the state space: the kernels' error bits, the code
/// of the first invariant that failed when one did, and TLC's Init cutoff when the stop
/// happened while checking initial states
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stop {
    pub err: u64,
    pub inv: u32,
    pub init: Option<InitCutoff>,
}

impl Stop {
    /// A search-phase stop (depth > 0, or before Init ordering resolves it)
    pub const fn new(err: u64, inv: u32) -> Self {
        Self {
            err,
            inv,
            init: None,
        }
    }

    /// A stop inside Init's ordered walk, carrying TLC's counts at that point
    pub const fn in_init(err: u64, inv: u32, cutoff: InitCutoff) -> Self {
        Self {
            err,
            inv,
            init: Some(cutoff),
        }
    }
}

/// The error bit of a search its host stopped after Init's level, Init's own states having
/// passed, because the model's `INIT_ERROR` says the cfg's VIEW fails on the initial state
/// after them, where TLC stops (exit 75). No kernel sets it, and it sits above the bits the
/// kernels and Metal's liveness pass use
pub const ERR_INIT_VIEW: u64 = 1 << 10;

/// What the runner says of `ERR_INIT_VIEW`, as host/src/generated.rs `INIT_VIEW_ERROR` does
pub const INIT_VIEW_ERROR: &str = "error evaluating the cfg's VIEW on an initial state";

/// States each of a GPU search's two frontier buffers holds by default, for a narrow state
pub const DEFAULT_FRONTIER: u64 = 1 << 24;

/// A search mode a VIEW breaks, which every backend refuses in the CPU runner's words
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    /// `--compact`, and so `--spill`, checks the invariants of states whose view the compact
    /// set already holds
    Compact,
    /// `--simulate` would start walks only from the one initial state kept for each view
    Simulate,
}

impl ViewMode {
    /// Why the mode refuses a model with a VIEW, as host/src/generated.rs says it
    pub fn why(self) -> &'static str {
        match self {
            ViewMode::Compact => {
                "--compact under the cfg's VIEW is not supported: a compact run checks the invariants of states whose view it has already seen, so it can report a violation TLC does not"
            }
            ViewMode::Simulate => {
                "--simulate under the cfg's VIEW is not supported: the model's initial states are deduplicated by view, so a walk could not start from every one"
            }
        }
    }
}

/// The error bit of a failed invariant, whose code `Stop::inv` holds, as every kernel sets it
pub const ERR_INVARIANT: u64 = warpspec_abi::ERR_INVARIANT;

impl Stop {
    /// The stop of a search that failed the invariant with `code`
    pub fn invariant(code: u32) -> Self {
        Self::new(ERR_INVARIANT, code)
    }

    /// The stop of a search that checked Init's states clean and stops where `INIT_ERROR`
    /// says the VIEW of the next initial state fails, inside Init, where TLC had counted
    /// `cutoff`: every generated initial state and the distinct ones, all still queued
    pub fn init_view(cutoff: InitCutoff) -> Self {
        Self::in_init(ERR_INIT_VIEW, 0, cutoff)
    }
}

/// Why a state failed the invariants, from a nonzero `invariants_hold` code
pub type InvFailure = warpspec_abi::InvFailure<String>;

impl ModelMeta {
    /// The metadata of the lowered module `module`, named `name` in reports, whose PROPERTIES
    /// need `liveness`
    pub fn new(name: &str, module: &crate::ir::Module, liveness: Option<Liveness>) -> Self {
        let m = &module.meta;
        Self {
            name: name.to_string(),
            words: m.words as usize,
            init: m.init.clone(),
            init_generated: m.init_generated,
            check_deadlock: m.check_deadlock,
            invariant_names: m.invariant_names.clone(),
            inv_eval_error: m.inv_eval_error,
            inv_overflow: m.inv_overflow,
            liveness,
            symmetry: m.symmetry,
            view: m.view,
            view_init_error: m.view_init_error,
            inv_one_code: m.inv_one_code,
            dense_key_bits: m.dense_key_bits,
            int_bits: module.widest_int(),
            runtime: m.runtime.then_some(Runtime {
                one_worker: m.one_worker,
                prints: m.prints,
            }),
            pruned: match (m.pruned_checks, m.pruned_lowered) {
                (false, _) => Pruned::None,
                (true, false) => Pruned::Skipped,
                (true, true) => Pruned::Checked(PrunedCodes {
                    init: m.init_pruned.clone(),
                    property: m.pruned_property,
                    truncated: m.pruned_truncated,
                    cursor_words: crate::traced::cursor_words(module),
                }),
            },
            init_at: m.init_at.clone(),
        }
    }

    /// Parses the generator's metadata. A generator older than the liveness lowering writes
    /// `"live": true` where this one writes `liveness`; such a model's liveness counts as not
    /// lowered, so the CPU checks it rather than a GPU passing it unchecked
    pub fn parse(mut json: serde_json::Value) -> Result<Self, serde_json::Error> {
        if let Some(o) = json.as_object_mut()
            && !o.contains_key("liveness")
            && let Some(live) = o.remove("live")
        {
            let liveness = match live.as_bool() {
                Some(false) => serde_json::Value::Null,
                _ => serde_json::json!({
                    "unsupported": "the model was lowered by a generator that predates the GPU liveness pass; update warpspec-gen or clear the cache"
                }),
            };
            o.insert("liveness".into(), liveness);
        }
        // a generator that predates the GPU's checks of pruned states wrote whether the model
        // has them, which its lowering skipped
        if let Some(o) = json.as_object_mut()
            && !o.contains_key("pruned")
            && let Some(had) = o.remove("pruned_checks")
            && had.as_bool() == Some(true)
        {
            o.insert("pruned".into(), serde_json::json!("skipped"));
        }
        serde_json::from_value(json)
    }

    /// Whether the cfg's PROPERTIES need the liveness pass
    pub fn live(&self) -> bool {
        self.liveness.is_some()
    }

    /// A VIEW search whose plain GPU frontier checks every property at successor emission.
    /// A pruned successor never reaches that sink, so retain the pruned-check refusal.
    pub fn view_actions(&self) -> Option<&LiveMeta> {
        match &self.liveness {
            Some(Liveness::Lowered(l))
                if self.view && !self.symmetry && self.pruned.is_none() && l.actions_only() =>
            {
                Some(l)
            }
            _ => None,
        }
    }

    /// The GPU must keep the first concrete state for each orbit or view.
    /// Reuse SYMMETRY's ordered seed and parent/ordinal winner selection
    /// for VIEW step checks, whose source can depend on the representative.
    pub fn ordered_gpu_frontier(&self) -> bool {
        self.symmetry || self.view_actions().is_some()
    }

    pub fn init_states(&self) -> usize {
        self.init.len() / self.words.max(1)
    }

    /// Init's kept and pruned states in TLC's generation order (`init_at`), preserving ties in
    /// slice order
    pub fn init_items(&self) -> Vec<(u32, InitItem)> {
        let kept = self.init_states();
        let pruned = self.pruned.codes().map_or(0, |c| c.init.len());
        let mut order = Vec::with_capacity(kept + pruned);
        for i in 0..kept {
            let at = self.init_at.get(i).copied().unwrap_or(i as u32);
            order.push((at, InitItem::Kept(i)));
        }
        for j in 0..pruned {
            let at = self
                .init_at
                .get(kept + j)
                .copied()
                .unwrap_or((kept + j) as u32);
            order.push((at, InitItem::Pruned(j)));
        }
        order.sort_by_key(|&(at, _)| at);
        order
    }

    /// The first initial state, kept or pruned, that fails an invariant or encoding check in
    /// Init's order. When `kept_fps` is given, a kept state whose fingerprint an earlier kept
    /// state already took is skipped, matching TLC's `SYMMETRY` / duplicate-fingerprint
    /// deduplication
    pub fn first_init_failure(
        &self,
        kept_codes: &[u32],
        kept_fps: Option<&[u64]>,
    ) -> Option<InitStop> {
        let mut seen = kept_fps.map(|fps| std::collections::HashSet::with_capacity(fps.len()));
        let mut distinct: u64 = 0;
        let pruned = self.pruned.codes();
        let cutoff = |at: u32, distinct: u64| InitCutoff {
            generated: (u64::from(at) + 1).min(self.init_generated),
            distinct,
        };
        for (at, item) in self.init_items() {
            match item {
                InitItem::Kept(i) => {
                    if let (Some(fps), Some(seen)) = (kept_fps, seen.as_mut()) {
                        if let Some(&fp) = fps.get(i)
                            && !seen.insert(fp)
                        {
                            continue;
                        }
                        distinct = seen.len() as u64;
                    } else {
                        distinct += 1;
                    }
                    let c = kept_codes.get(i).copied().unwrap_or(0);
                    if c != 0 {
                        return Some(InitStop {
                            at,
                            item,
                            stop: Stop::in_init(1, c, cutoff(at, distinct)),
                        });
                    }
                }
                InitItem::Pruned(j) => {
                    let Some(p) = pruned else { continue };
                    let c = p.init.get(j).copied().unwrap_or(0);
                    if c == 0 {
                        continue;
                    }
                    match p.parse(c) {
                        PrunedFail::Invariant(code) => {
                            return Some(InitStop {
                                at,
                                item,
                                stop: Stop::in_init(1, code, cutoff(at, distinct)),
                            });
                        }
                        PrunedFail::Truncated => {
                            return Some(InitStop {
                                at,
                                item,
                                stop: Stop::in_init(4, 0, cutoff(at, distinct)),
                            });
                        }
                        PrunedFail::Property => {}
                    }
                }
            }
        }
        None
    }

    /// The failure an `invariants_hold` code names, decoded through `warpspec-abi`
    pub fn inv_failure(&self, code: u32) -> Option<InvFailure> {
        InvFailure::decode_with_flags(code, self.inv_eval_error, self.inv_overflow, |i| {
            self.invariant_names.get(i).cloned()
        })
    }

    /// The states each of a GPU search's two frontier buffers holds when `--frontier` leaves
    /// it free, with `budget` bytes for the two: `DEFAULT_FRONTIER`, halved until two
    /// frontiers of this model's states fit, so a wide state does not ask for more memory than
    /// the GPU has before the search starts, and never fewer than Init's states. A search
    /// whose frontier fills restarts with a bigger one where the backend can
    pub fn default_frontier(&self, budget: u64) -> u64 {
        let state = 8 * self.words.max(1) as u64;
        let mut f = DEFAULT_FRONTIER;
        while f > 1 && f.saturating_mul(2 * state) > budget {
            f /= 2;
        }
        f.max((self.init_states() as u64).next_power_of_two())
    }

    /// Refuses `mode` for a model with a VIEW, with the reason
    pub fn refuse_under_view(&self, mode: ViewMode) -> Result<(), &'static str> {
        if self.view { Err(mode.why()) } else { Ok(()) }
    }

    /// What TLC had counted when `stop` ended the search inside Init, which it reports as its
    /// totals after an error there (an invariant's evaluation error or overflow, or an
    /// encoding error), but not after a false invariant, as host/src/generated.rs
    /// `check_init_with` decides. None for a stop outside Init
    pub fn init_totals(&self, stop: &Stop) -> Option<InitCutoff> {
        let violated = stop.err & ERR_INVARIANT != 0
            && matches!(self.inv_failure(stop.inv), Some(InvFailure::Violated(_)));
        stop.init.filter(|_| !violated)
    }

    /// The runner's `checker error: ...` message for a stopped search, worded as the CPU and
    /// CUDA drivers word it (host/src/main.rs `err_message`), so the CLI ranks it the same way
    pub fn stop_message(&self, stop: &Stop) -> String {
        let inv = self.inv_failure(stop.inv).map_or_else(
            || "invariant violated".to_string(),
            |f| match f {
                InvFailure::EvalError(_) if stop.init.is_some() => {
                    format!("{f} on an initial state")
                }
                other => other.to_string(),
            },
        );
        let names: [(u64, &str); 7] = [
            (ERR_INVARIANT, &inv),
            (warpspec_abi::ERR_FRONTIER_FULL, "frontier full"),
            (warpspec_abi::ERR_ENCODING, "encoding overflow"),
            (warpspec_abi::ERR_TABLE_FULL, "table full"),
            (warpspec_abi::ERR_DEADLOCK, "deadlock"),
            (warpspec_abi::ERR_SET_FULL, "compact set full"),
            (ERR_INIT_VIEW, INIT_VIEW_ERROR),
        ];
        let hit: Vec<&str> = names
            .iter()
            .filter(|(b, _)| stop.err & b != 0)
            .map(|(_, s)| *s)
            .collect();
        format!("checker error: {}", hit.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A narrow state takes the default frontier; a wide one halves it until two fit the
    /// budget, never below Init's states
    #[test]
    fn the_default_frontier_fits_the_budget() {
        let mut m = meta();
        let budget = 16 << 30;
        assert_eq!(m.default_frontier(budget), DEFAULT_FRONTIER);
        // 70 words: 2^24 states of 560 bytes, two frontiers, take 18.8 GB
        m.words = 70;
        assert_eq!(m.default_frontier(budget), 1 << 23);
        // 512 words: 4 KiB a state
        m.words = 512;
        assert_eq!(m.default_frontier(budget), 1 << 21);
        assert!(2 * 8 * 512 * m.default_frontier(budget) <= budget);
        // Init's states fit whatever the budget
        m.init = vec![0; 512 * 3];
        assert_eq!(m.default_frontier(0), 4);
    }

    fn meta() -> ModelMeta {
        ModelMeta {
            name: "m".into(),
            words: 1,
            init: vec![0],
            init_generated: 1,
            check_deadlock: true,
            invariant_names: vec!["TypeOK".into(), "Safe".into()],
            inv_eval_error: 1 << 30,
            inv_overflow: 1 << 29,
            liveness: None,
            runtime: None,
            pruned: Pruned::None,
            init_at: Vec::new(),
            symmetry: false,
            view: false,
            view_init_error: false,
            inv_one_code: false,
            dense_key_bits: 0,
            int_bits: 64,
        }
    }

    /// TLC reports its totals after an error inside Init, but none after a false invariant
    /// there, and none for a stop outside Init
    #[test]
    fn init_totals_follow_tlcs_report() {
        let m = meta();
        let cut = InitCutoff {
            generated: 3,
            distinct: 2,
        };
        assert_eq!(m.init_totals(&Stop::in_init(1, 2, cut)), None);
        assert_eq!(
            m.init_totals(&Stop::in_init(1, 2 | (1 << 30), cut)),
            Some(cut)
        );
        assert_eq!(
            m.init_totals(&Stop::in_init(1, 1 | (1 << 29), cut)),
            Some(cut)
        );
        assert_eq!(m.init_totals(&Stop::in_init(4, 0, cut)), Some(cut));
        assert_eq!(m.init_totals(&Stop::new(1, 2 | (1 << 30))), None);
        // a GPU search that stops on the VIEW's error inside Init keeps the seed's counts, so
        // the CLI prints TLC's totals there and no Init completion line
        let view = Stop::init_view(cut);
        assert_eq!(view.err, ERR_INIT_VIEW);
        assert_eq!(view.err & warpspec_abi::ERR_ACTION, 0);
        assert_eq!(m.init_totals(&view), Some(cut));
        assert_eq!(
            m.stop_message(&view),
            format!("checker error: {INIT_VIEW_ERROR}")
        );
    }

    /// Metadata from a generator that predates the liveness lowering never reads as a model
    /// without liveness checks
    #[test]
    fn older_metadata_leaves_liveness_to_the_cpu() {
        let mut json = serde_json::to_value(meta()).expect("serialize");
        let o = json.as_object_mut().expect("an object");
        o.remove("liveness");
        let with = |live: Option<bool>| {
            let mut j = json.clone();
            if let Some(l) = live {
                j["live"] = serde_json::json!(l);
            }
            ModelMeta::parse(j)
        };
        assert!(matches!(
            with(Some(true)).expect("parses").liveness,
            Some(Liveness::Unsupported(_))
        ));
        assert_eq!(with(Some(false)).expect("parses").liveness, None);
        assert!(with(None).is_err());
        assert_eq!(
            ModelMeta::parse(serde_json::to_value(meta()).expect("serialize")).expect("parses"),
            meta()
        );
    }

    /// The model ABI reads `state_atoms + step_atoms` names with no length, and indices
    /// straight into its tables, so tables that disagree are refused before any host sees them
    #[test]
    fn inconsistent_liveness_tables_are_refused() {
        let good = LiveMeta {
            state_atoms: 2,
            step_atoms: 1,
            atom_names: vec!["p".into(), "q".into(), "<<A>>_v".into()],
            fair: vec![Fair {
                strong: false,
                enabled: 1,
                step: 0,
            }],
            init: vec![("Init".into(), 0)],
            action: vec![("Act".into(), 0)],
            checks: vec![Check {
                property: "Live".into(),
                nodes: vec![Node {
                    init: true,
                    lits: vec![1 << 2 | 1, 2],
                    succ: vec![0],
                }],
                accept: vec![vec![0]],
            }],
            solutions: vec![Solution {
                action: vec![1],
                state: vec![1],
                init_nodes: 1,
                nodes: vec![vec![0]],
            }],
            tableau_atoms: vec![1],
            safety_sinks: vec![u32::MAX],
        };
        assert_eq!(good.check(), Ok(()));
        let bad = |edit: fn(&mut LiveMeta)| {
            let mut l = good.clone();
            edit(&mut l);
            l.check().expect_err("refused")
        };
        assert_eq!(
            bad(|l| {
                l.atom_names.pop();
            }),
            "2 atom names for 2 state and 1 step atoms"
        );
        assert!(bad(|l| l.fair[0].step = 1).contains("step atom 1 of 1"));
        assert!(bad(|l| l.init[0].1 = 2).contains("state atom 2 of 2"));
        assert!(bad(|l| l.checks[0].nodes[0].lits[0] = 1 << 2 | 2).contains("step atom 1"));
        assert!(bad(|l| l.checks[0].nodes[0].succ[0] = 1).contains("node 1 of 1"));
        assert!(bad(|l| l.checks[0].accept[0][0] = 3).contains("node 3 of 1"));
        assert!(bad(|l| l.solutions[0].init_nodes = 2).contains("2 initial nodes of 1"));
        assert!(bad(|l| l.solutions[0].nodes[0][0] = 2 << 1).contains("state atom 2 of 2"));
        assert!(bad(|l| l.tableau_atoms[0] = 2).contains("state atom 2 of 2"));
    }

    #[test]
    fn stop_messages_match_the_runner() {
        let m = meta();
        assert_eq!(
            m.stop_message(&Stop::new(1, 2)),
            "checker error: invariant violated: Safe"
        );
        assert_eq!(
            m.stop_message(&Stop::new(1 | 16, 1 | (1 << 30))),
            "checker error: error evaluating invariant TypeOK, deadlock"
        );
        assert_eq!(
            m.stop_message(&Stop::in_init(
                1,
                1 | (1 << 30),
                InitCutoff {
                    generated: 2,
                    distinct: 2,
                },
            )),
            "checker error: error evaluating invariant TypeOK on an initial state"
        );
        assert_eq!(
            m.stop_message(&Stop::new(4, 0)),
            "checker error: encoding overflow"
        );
        assert_eq!(
            m.stop_message(&Stop::new(1, 2 | (1 << 29))),
            "checker error: encoding overflow in invariant Safe"
        );
    }

    #[test]
    fn first_init_failure_follows_init_at_order_and_dedups_fingerprints() {
        let mut m = meta();
        m.init = vec![0, 1];
        m.init_generated = 2;
        // state 0 fails inv 2, state 1 fails inv 1 -> state 0 (inv 2) wins in Init order
        assert_eq!(
            m.first_init_failure(&[2, 1], Some(&[10, 20])),
            Some(InitStop {
                at: 0,
                item: InitItem::Kept(0),
                stop: Stop::in_init(
                    1,
                    2,
                    InitCutoff {
                        generated: 1,
                        distinct: 1,
                    },
                ),
            })
        );
        // SYMMETRY orbit dedup: state 0 (fp 10) passes, state 1 (duplicate fp 10) is skipped
        // even though it breaks inv 1, and state 2 (fp 30) fails inv 2
        m.init = vec![0, 1, 2];
        m.init_generated = 3;
        assert_eq!(
            m.first_init_failure(&[0, 1, 2], Some(&[10, 10, 30])),
            Some(InitStop {
                at: 2,
                item: InitItem::Kept(2),
                stop: Stop::in_init(
                    1,
                    2,
                    InitCutoff {
                        generated: 3,
                        distinct: 2,
                    },
                ),
            })
        );
        // pruned state at init_at = 0 failing inv 2 beats kept state at init_at = 1 failing inv 1
        let pruned_codes = PrunedCodes {
            init: vec![2],
            property: 1 << 28,
            truncated: 1 << 27,
            cursor_words: 1,
        };
        m.init = vec![1, 2];
        m.init_generated = 3;
        m.pruned = Pruned::Checked(pruned_codes.clone());
        m.init_at = vec![1, 2, 0];
        assert_eq!(
            m.first_init_failure(&[1, 0], Some(&[11, 22])),
            Some(InitStop {
                at: 0,
                item: InitItem::Pruned(0),
                stop: Stop::in_init(
                    1,
                    2,
                    InitCutoff {
                        generated: 1,
                        distinct: 0,
                    },
                ),
            })
        );
        // pruned property codes parse index and error bit, and are ignored by first_init_failure
        assert_eq!(
            pruned_codes.parse_property((1 << 28) | 2, m.inv_eval_error, m.inv_overflow),
            Some((1, false))
        );
        assert_eq!(
            pruned_codes.parse_property(
                (1 << 28) | m.inv_eval_error | 1,
                m.inv_eval_error,
                m.inv_overflow
            ),
            Some((0, true))
        );
        m.pruned = Pruned::Checked(PrunedCodes {
            init: vec![(1 << 28) | 1, 1 << 27],
            ..pruned_codes
        });
        m.init_generated = 4;
        m.init_at = vec![2, 3, 0, 1];
        assert_eq!(
            m.first_init_failure(&[1, 0], Some(&[11, 22])),
            Some(InitStop {
                at: 1,
                item: InitItem::Pruned(1),
                stop: Stop::in_init(
                    4,
                    0,
                    InitCutoff {
                        generated: 2,
                        distinct: 0,
                    },
                ),
            })
        );
    }

    #[test]
    fn check_init_props_respects_cfg_order_and_ignores_unrelated_atom_errors() {
        let live = LiveMeta {
            state_atoms: 3,
            step_atoms: 0,
            atom_names: vec!["P: init".into(), "Q: init".into(), "R: temporal".into()],
            fair: Vec::new(),
            init: vec![("P".into(), 0), ("Q".into(), 1)],
            action: Vec::new(),
            checks: Vec::new(),
            solutions: Vec::new(),
            tableau_atoms: Vec::new(),
            safety_sinks: Vec::new(),
        };
        // PropOrder: atom 0 false, atom 1 errored -> Violated(0) beats Error(2)
        assert_eq!(live.check_init_props(&[0], 2), InitPropCheck::Violated(0));
        // atom 0 true, atom 1 errored -> Error(2)
        assert_eq!(live.check_init_props(&[1], 2), InitPropCheck::Error(2));
        // UnseenAtomError: both init atoms true, ordinary temporal atom 2 errored -> Holds
        assert_eq!(live.check_init_props(&[0b11], 3), InitPropCheck::Holds);
        // error on first init atom -> Error(1)
        assert_eq!(live.check_init_props(&[0], 1), InitPropCheck::Error(1));
        // error on an atom strictly before a later init atom (gap in indices) must report
        // Error(err) rather than reading the unevaluated zero bit as Violated
        let gapped = LiveMeta {
            init: vec![("P".into(), 0), ("R".into(), 2)],
            ..live
        };
        assert_eq!(gapped.check_init_props(&[1], 2), InitPropCheck::Error(2));
    }
}
