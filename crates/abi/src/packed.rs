//! Packed `build` results, successor step events, invariant/pruned codes, overflow site
//! sentinels, and search error bitmasks.

/// Low 2-bit mask selecting the [`BuildOutcome`] from a packed `build` return value.
pub const OUTCOME_MASK: u32 = 3;

/// Bit shift of the branch-multiplicity count inside `(count << COUNT_SHIFT) | outcome`.
pub const COUNT_SHIFT: u32 = 2;

/// `build` outcome: successor generated and kept by `CONSTRAINT` / `ACTION_CONSTRAINT`.
pub const BUILT: u32 = 0;
/// `build` outcome: successor generated and pruned by `CONSTRAINT` / `ACTION_CONSTRAINT`.
pub const CONSTRAINED: u32 = 1;
/// `build` outcome: slot disabled / guard false.
pub const DISABLED: u32 = 2;
/// `build` outcome: check failed (encoding limit or TLC evaluation error); site left in `t[0]`.
pub const OVERFLOW: u32 = 3;

/// Largest branch multiplicity count that fits in the upper 30 bits of a packed `build` result.
/// Any count strictly greater than `MULT_MAX` packs as `0` (overflow sentinel).
pub const MULT_MAX: u32 = 0x3fff_ffff;
/// [`MULT_MAX`] as `i64` for generator range arithmetic.
pub const MULT_MAX_I64: i64 = MULT_MAX as i64;
/// First branch count past [`MULT_MAX`], where runtime multiplicity counters saturate.
pub const MULT_CAP_I64: i64 = MULT_MAX_I64 + 1;

/// Overflow site sentinel: no overflow site named.
pub const NO_SITE: u64 = u64::MAX;
/// Overflow site sentinel: pruned successor whose sequence was cut short at its cap.
pub const TRUNCATED_SITE: u64 = u64::MAX - 1;
/// Overflow site sentinel: branch multiplicity exceeded [`MULT_MAX`].
pub const FORK_SITE: u64 = u64::MAX - 2;
/// Overflow site sentinel: successor left a state variable unassigned.
pub const INCOMPLETE_SITE: u64 = u64::MAX - 3;
/// Overflow site sentinel: TLC error raised inside action composition `A \cdot B`.
pub const COMPOSED_SITE: u64 = u64::MAX - 4;
/// Overflow site sentinel: TLC error raised on a successor already counted as generated
/// (`CONSTRAINT`, `ACTION_CONSTRAINT`, or fingerprinting).
pub const GENERATED_SITE: u64 = u64::MAX - 5;

/// Slot sentinel: no slot overflowed.
pub const NO_SLOT: u32 = u32::MAX;
/// Count saturation sentinel for two-pass GPU trace expansion.
pub const SATURATED: u32 = u32::MAX;

/// `successors` event: successor kept by `CONSTRAINT`.
pub const SUCC_KEPT: u32 = 0;
/// `successors` event: successor pruned by `CONSTRAINT`.
pub const SUCC_CONSTRAINED: u32 = 1;
/// `successors` event: successor left the encoding or raised a TLC error.
pub const SUCC_OVERFLOW: u32 = 2;
/// `successors` event: pruned successor failed a check TLC still evaluates on it.
pub const SUCC_PRUNED: u32 = 3;

/// Flag set in an `invariants_hold` code when evaluating the invariant raised a TLC error.
pub const INV_EVAL_ERROR: u32 = 1 << 30;
/// Flag set in an `invariants_hold` code when evaluating the invariant overflowed the encoding.
pub const INV_OVERFLOW: u32 = 1 << 29;
/// Flag set in a pruned-state failure code when it names a `PROPERTY` conjunct rather than an
/// invariant.
pub const PRUNED_PROPERTY: u32 = 1 << 28;
/// Pruned-state failure code for a successor whose sequence was cut short at its capacity.
pub const PRUNED_TRUNCATED: u32 = 1 << 27;
/// Mask extracting the 1-based invariant index from an `invariants_hold` code.
pub const INV_CODE_MASK: u32 = !(INV_EVAL_ERROR | INV_OVERFLOW);
/// Mask extracting the 1-based property index from a pruned-state `PRUNED_PROPERTY` code.
pub const PRUNED_PROPERTY_INDEX_MASK: u32 =
    !(INV_EVAL_ERROR | INV_OVERFLOW | PRUNED_PROPERTY | PRUNED_TRUNCATED);

/// `ValueVisitor::open` kind constants.
pub const KIND_SET: u32 = 0;
pub const KIND_SEQ: u32 = 1;
pub const KIND_REC: u32 = 2;
pub const KIND_FUN: u32 = 3;

/// Search error bit: an invariant failed, raised an error, or overflowed.
pub const ERR_INVARIANT: u64 = 1;
/// Search error bit: a GPU frontier or candidate buffer filled.
pub const ERR_FRONTIER_FULL: u64 = 2;
/// Search error bit: a successor left the encoding or raised a TLC error.
pub const ERR_ENCODING: u64 = 4;
/// Search error bit: the open-addressing fingerprint table filled.
pub const ERR_TABLE_FULL: u64 = 8;
/// Search error bit: a reachable state has no successor and deadlock checking is on.
pub const ERR_DEADLOCK: u64 = 16;
/// Search error bit: the compact visited set had no free entry for a new state.
pub const ERR_SET_FULL: u64 = 32;
/// Liveness recording error bit: more states than the state buffer holds.
pub const ERR_STATES_FULL: u64 = 64;
/// Liveness recording error bit: more edges than the edge buffers hold.
pub const ERR_EDGES_FULL: u64 = 128;
/// Liveness recording error bit: two distinct initial states share a fingerprint.
pub const ERR_INIT: u64 = 256;
/// A GPU step predicate failed or raised. Ordered replay must settle the first failure.
pub const ERR_ACTION: u64 = 512;
/// Mask of the three spec-level search error bits (as opposed to capacity bits).
pub const SPEC_ERRORS: u64 = ERR_DEADLOCK | ERR_INVARIANT | ERR_ENCODING;

/// Liveness kernel fairness need kind: action disabled.
pub const NEED_DISABLED: u64 = 1;

/// Low 2-bit outcome of a slot `build` call.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuildOutcome {
    Built = BUILT,
    Constrained = CONSTRAINED,
    Disabled = DISABLED,
    Overflow = OVERFLOW,
}

impl BuildOutcome {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & OUTCOME_MASK {
            BUILT => Self::Built,
            CONSTRAINED => Self::Constrained,
            DISABLED => Self::Disabled,
            _ => Self::Overflow,
        }
    }

    #[inline]
    pub const fn to_bits(self) -> u32 {
        self as u32
    }
}

/// Decoded components of a packed `(count << 2) | outcome` `build` return value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedBuild {
    pub outcome: BuildOutcome,
    /// Number of copies TLC counts for this build (`0` when disabled, `1` on fork overflow).
    pub copies: u32,
    /// `true` when the build was enabled and its multiplicity exceeded [`MULT_MAX`], which
    /// `build` encodes as a `0` upper count and stops the search as an overflow at [`FORK_SITE`].
    pub fork_overflow: bool,
}

impl DecodedBuild {
    /// Whether this build stops the search (either explicit `OVERFLOW` or multiplicity past
    /// [`MULT_MAX`]).
    #[inline]
    pub const fn stops_search(self) -> bool {
        matches!(self.outcome, BuildOutcome::Overflow) || self.fork_overflow
    }

    /// The overflow site to report when [`Self::stops_search`] is true, given `first_word`
    /// (`t[0]`).
    #[inline]
    pub const fn overflow_site(self, first_word: u64) -> u64 {
        match self.outcome {
            BuildOutcome::Overflow => first_word,
            _ => FORK_SITE,
        }
    }
}

/// Packs `(outcome, count)` into `(packed_count << 2) | outcome`.
///
/// - For [`BuildOutcome::Disabled`], returns `DISABLED` (`count` is ignored).
/// - For any other outcome, if `count == 0` or `count > MULT_MAX`, the upper 30 bits are
///   encoded as `0` (the fork-overflow sentinel).
#[inline]
pub const fn pack_build(outcome: BuildOutcome, count: u32) -> u32 {
    match outcome {
        BuildOutcome::Disabled => DISABLED,
        _ => {
            let packed = if count == 0 || count > MULT_MAX {
                0
            } else {
                count
            };
            (packed << COUNT_SHIFT) | outcome.to_bits()
        }
    }
}

/// Extracts the [`BuildOutcome`] from a packed `build` result.
#[inline]
pub const fn build_outcome(raw: u32) -> BuildOutcome {
    BuildOutcome::from_bits(raw)
}

/// Extracts the raw 30-bit multiplicity field (`raw >> 2`) from a packed `build` result.
#[inline]
pub const fn build_raw_count(raw: u32) -> u32 {
    raw >> COUNT_SHIFT
}

/// Returns `true` when an enabled `build` encoded a multiplicity past [`MULT_MAX`] as `0`.
#[inline]
pub const fn build_is_fork_overflow(raw: u32) -> bool {
    !matches!(build_outcome(raw), BuildOutcome::Disabled) && build_raw_count(raw) == 0
}

/// Returns `true` when `raw` stops the search (either `OVERFLOW` or fork overflow past
/// [`MULT_MAX`]).
#[inline]
pub const fn build_stops_search(raw: u32) -> bool {
    matches!(build_outcome(raw), BuildOutcome::Overflow) || build_is_fork_overflow(raw)
}

/// Returns the overflow site for a stopping `build` result `raw` given `t[0]`.
#[inline]
pub const fn build_overflow_site(raw: u32, first_word: u64) -> u64 {
    if matches!(build_outcome(raw), BuildOutcome::Overflow) {
        first_word
    } else {
        FORK_SITE
    }
}

/// Decodes a packed `(count << 2) | outcome` `build` return value.
#[inline]
pub const fn decode_build(raw: u32) -> DecodedBuild {
    let outcome = build_outcome(raw);
    let raw_count = build_raw_count(raw);
    let fork_overflow = !matches!(outcome, BuildOutcome::Disabled) && raw_count == 0;
    let copies = match outcome {
        BuildOutcome::Disabled => 0,
        _ if fork_overflow => 1,
        _ => raw_count,
    };
    DecodedBuild {
        outcome,
        copies,
        fork_overflow,
    }
}

/// Saturating `u32` addition for successor and copy counters so totals never silently wrap to
/// deadlock's `0`.
#[inline]
pub const fn saturating_copies_add(acc: u32, copies: u32) -> u32 {
    acc.saturating_add(copies)
}

/// Typed successor event passed across the C model ABI (`EmitSuccessor`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepEvent {
    Kept = SUCC_KEPT,
    Constrained = SUCC_CONSTRAINED,
    Overflow = SUCC_OVERFLOW,
    Pruned = SUCC_PRUNED,
}

impl StepEvent {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            SUCC_KEPT => Some(Self::Kept),
            SUCC_CONSTRAINED => Some(Self::Constrained),
            SUCC_OVERFLOW => Some(Self::Overflow),
            SUCC_PRUNED => Some(Self::Pruned),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

/// How an invariant check failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InvFailureKind {
    /// Invariant evaluated to `FALSE`.
    Violated,
    /// Evaluating the invariant raised a TLC error.
    EvalError,
    /// Evaluating the invariant left the state encoding.
    Overflow,
}

impl InvFailureKind {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Violated => "violated",
            Self::EvalError => "eval_error",
            Self::Overflow => "overflow",
        }
    }

    pub fn from_wire(s: &str) -> Option<Self> {
        match s {
            "violated" => Some(Self::Violated),
            "eval_error" => Some(Self::EvalError),
            "overflow" => Some(Self::Overflow),
            _ => None,
        }
    }
}

/// Decoded nonzero `invariants_hold` code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedInvCode {
    /// 0-based index into `INVARIANT_NAMES`.
    pub index: usize,
    pub kind: InvFailureKind,
}

/// Why a state failed the invariants, decoded from a nonzero `invariants_hold` code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InvFailure<S = &'static str> {
    /// The invariant evaluated to `FALSE`.
    Violated(S),
    /// Evaluating the invariant raised a TLC error, such as a failed `Assert`.
    EvalError(S),
    /// Evaluating the invariant gave a value outside the state encoding.
    Overflow(S),
}

impl<S> InvFailure<S> {
    /// Builds an [`InvFailure`] from its kind and resolved invariant name.
    #[inline]
    pub const fn from_kind(kind: InvFailureKind, name: S) -> Self {
        match kind {
            InvFailureKind::Violated => Self::Violated(name),
            InvFailureKind::EvalError => Self::EvalError(name),
            InvFailureKind::Overflow => Self::Overflow(name),
        }
    }

    /// Decodes a nonzero `invariants_hold` code using the canonical ABI flags and resolves
    /// its 0-based index with `name_of`.
    #[inline]
    pub fn decode(code: u32, name_of: impl FnOnce(usize) -> Option<S>) -> Option<Self> {
        let dec = decode_inv_code(code)?;
        Some(Self::from_kind(dec.kind, name_of(dec.index)?))
    }

    /// Decodes a nonzero `invariants_hold` code using custom flag masks and resolves its
    /// 0-based index with `name_of`.
    #[inline]
    pub fn decode_with_flags(
        code: u32,
        eval_error: u32,
        overflow: u32,
        name_of: impl FnOnce(usize) -> Option<S>,
    ) -> Option<Self> {
        let codes = PrunedCodes {
            property: PRUNED_PROPERTY,
            truncated: PRUNED_TRUNCATED,
            eval_error,
            overflow,
        };
        let dec = codes.decode_inv(code)?;
        Some(Self::from_kind(dec.kind, name_of(dec.index)?))
    }

    /// Returns the failure kind without the invariant name.
    #[inline]
    pub const fn kind(&self) -> InvFailureKind {
        match self {
            Self::Violated(_) => InvFailureKind::Violated,
            Self::EvalError(_) => InvFailureKind::EvalError,
            Self::Overflow(_) => InvFailureKind::Overflow,
        }
    }
}

impl<S: core::fmt::Display> core::fmt::Display for InvFailure<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Violated(n) => write!(f, "invariant violated: {n}"),
            Self::EvalError(n) => write!(f, "error evaluating invariant {n}"),
            Self::Overflow(n) => write!(f, "encoding overflow in invariant {n}"),
        }
    }
}

/// Flag masks describing how a model encodes invariant and pruned-state failure codes.
///
/// Current models always use [`Self::CANONICAL`]; metadata parsed from older generators may
/// carry custom masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrunedCodes {
    /// Flag set in a pruned-state failure code when it names a `PROPERTY` conjunct.
    pub property: u32,
    /// Whole code for a successor whose sequence was cut short at its capacity (`0` when unused).
    pub truncated: u32,
    /// Flag set when evaluating an invariant or property raised a TLC error.
    pub eval_error: u32,
    /// Flag set when evaluating an invariant or property overflowed the encoding.
    pub overflow: u32,
}

impl PrunedCodes {
    /// Canonical ABI flag masks emitted by current generators.
    pub const CANONICAL: Self = Self {
        property: PRUNED_PROPERTY,
        truncated: PRUNED_TRUNCATED,
        eval_error: INV_EVAL_ERROR,
        overflow: INV_OVERFLOW,
    };

    /// Decodes a nonzero `invariants_hold` code using `self`'s flag masks.
    /// Returns `None` for `0`, codes carrying pruned-state flags, or codes whose 1-based index
    /// is `0`.
    #[inline]
    pub const fn decode_inv(self, code: u32) -> Option<DecodedInvCode> {
        if code == 0 || (code & (self.property | self.truncated)) != 0 {
            return None;
        }
        let idx = code & !(self.eval_error | self.overflow);
        if idx == 0 {
            return None;
        }
        let kind = if self.overflow != 0 && code & self.overflow != 0 {
            // Overflow takes precedence when both flags are set.
            InvFailureKind::Overflow
        } else if self.eval_error != 0 && code & self.eval_error != 0 {
            InvFailureKind::EvalError
        } else {
            InvFailureKind::Violated
        };
        Some(DecodedInvCode {
            index: (idx - 1) as usize,
            kind,
        })
    }

    /// Decodes a nonzero pruned-state failure code using `self`'s flag masks.
    #[inline]
    pub const fn decode_pruned(self, code: u32) -> Option<DecodedPrunedCode> {
        if code == 0 {
            return None;
        }
        if self.truncated != 0 && code == self.truncated {
            return Some(DecodedPrunedCode::Truncated);
        }
        if self.property != 0 && code & self.property != 0 {
            if self.truncated != 0 && code & self.truncated != 0 {
                return None;
            }
            let mask = !(self.eval_error | self.overflow | self.property | self.truncated);
            let idx = code & mask;
            if idx == 0 {
                return None;
            }
            return Some(DecodedPrunedCode::Property {
                index: (idx - 1) as usize,
                eval_error: self.eval_error != 0 && code & self.eval_error != 0,
                overflow: self.overflow != 0 && code & self.overflow != 0,
            });
        }
        if self.truncated != 0 && code & self.truncated != 0 {
            return None;
        }
        match self.decode_inv(code) {
            Some(inv) => Some(DecodedPrunedCode::Invariant(inv)),
            None => None,
        }
    }
}

/// Decodes a nonzero `invariants_hold` code into `(0-based index, kind)`.
/// Returns `None` for `0`, codes carrying pruned-state flags (`PRUNED_PROPERTY` or
/// `PRUNED_TRUNCATED`), or codes whose 1-based index is `0`.
#[inline]
pub const fn decode_inv_code(code: u32) -> Option<DecodedInvCode> {
    PrunedCodes::CANONICAL.decode_inv(code)
}

/// Decodes a nonzero pruned-state failure code (`SUCC_PRUNED` / `INIT_PRUNED`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecodedPrunedCode {
    /// A sequence cut short at its capacity (`PRUNED_TRUNCATED`).
    Truncated,
    /// A `PROPERTY` conjunct (`PRUNED_PROPERTY` set): 0-based index and whether it raised an
    /// error (`INV_EVAL_ERROR` / `INV_OVERFLOW`) rather than evaluating to `FALSE`.
    Property {
        index: usize,
        eval_error: bool,
        overflow: bool,
    },
    /// An invariant failure on a pruned state.
    Invariant(DecodedInvCode),
}

/// Decodes a nonzero pruned-state failure code using the canonical ABI flag constants.
#[inline]
pub const fn decode_pruned_code(code: u32) -> Option<DecodedPrunedCode> {
    PrunedCodes::CANONICAL.decode_pruned(code)
}

/// Classification of an overflow site value left in `t[0]` or reported by trace kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiteRef {
    /// `0`: TLC evaluation error with no generator site table entry.
    EvalError,
    /// `1..GENERATED_SITE`: 1-based entry in the generator's overflow site table.
    Table(u64),
    /// [`GENERATED_SITE`]: TLC error on a successor already counted as generated.
    Generated,
    /// [`COMPOSED_SITE`]: TLC error inside action composition `A \cdot B`.
    Composed,
    /// [`INCOMPLETE_SITE`]: successor left a variable unassigned.
    Incomplete,
    /// [`FORK_SITE`]: branch count exceeded [`MULT_MAX`].
    Fork,
    /// [`TRUNCATED_SITE`]: pruned successor sequence cut short at its cap.
    Truncated,
    /// [`NO_SITE`]: no overflow site named.
    None,
}

#[inline]
pub const fn classify_site(site: u64) -> SiteRef {
    match site {
        0 => SiteRef::EvalError,
        NO_SITE => SiteRef::None,
        TRUNCATED_SITE => SiteRef::Truncated,
        FORK_SITE => SiteRef::Fork,
        INCOMPLETE_SITE => SiteRef::Incomplete,
        COMPOSED_SITE => SiteRef::Composed,
        GENERATED_SITE => SiteRef::Generated,
        id => SiteRef::Table(id),
    }
}
