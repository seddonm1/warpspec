//! Compile-time FNV-1a 64-bit contract hashing so changes to ABI constants, bitmasks, or
//! schema tags automatically move cache and contract fingerprints without manual version bumps.

use crate::fault::{
    FAULT_ACTION_CONSTRAINT, FAULT_ASSERT, FAULT_CONSTRAINT, FAULT_EVAL, FAULT_KIND_MASK,
    FAULT_MODULE, FAULT_OVERFLOW, FAULT_PRUNING, FAULT_UNDEFINED, FAULT_UNKNOWN, FaultCause,
    FaultStage, RaisedKind,
};
use crate::packed::{
    BUILT, COMPOSED_SITE, CONSTRAINED, COUNT_SHIFT, DISABLED, ERR_ACTION, ERR_DEADLOCK,
    ERR_EDGES_FULL, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INIT, ERR_INVARIANT, ERR_SET_FULL,
    ERR_STATES_FULL, ERR_TABLE_FULL, FORK_SITE, GENERATED_SITE, INCOMPLETE_SITE, INV_EVAL_ERROR,
    INV_OVERFLOW, InvFailureKind, KIND_FUN, KIND_REC, KIND_SEQ, KIND_SET, MULT_MAX, NEED_DISABLED,
    NO_SITE, NO_SLOT, OUTCOME_MASK, OVERFLOW, PRUNED_PROPERTY, PRUNED_TRUNCATED, SATURATED,
    SUCC_CONSTRAINED, SUCC_KEPT, SUCC_OVERFLOW, SUCC_PRUNED, TRUNCATED_SITE,
};
use crate::stop::{
    CapacityKind, CheckerCauseKind, GenHintKind, RaisedOn, StopKind, StopReason,
    TemporalFailureKind,
};
use crate::{ABI_VERSION, ENTRY_SYMBOL, MAX_WORDS, MIN_ABI_VERSION, WIDTHS};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// `const fn` FNV-1a 64-bit hasher for deriving schema and contract hashes at compile time.
#[derive(Clone, Copy, Debug)]
pub struct ConstHasher {
    state: u64,
}

impl ConstHasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: FNV_OFFSET_BASIS,
        }
    }

    #[inline]
    pub const fn write_byte(mut self, b: u8) -> Self {
        self.state ^= b as u64;
        self.state = self.state.wrapping_mul(FNV_PRIME);
        self
    }

    #[inline]
    pub const fn write_bytes(mut self, bytes: &[u8]) -> Self {
        let mut i = 0;
        while i < bytes.len() {
            self = self.write_byte(bytes[i]);
            i += 1;
        }
        // length delimiter so adjacent slices cannot alias
        self.write_u64(bytes.len() as u64)
    }

    #[inline]
    pub const fn write_u32(self, v: u32) -> Self {
        let b = v.to_le_bytes();
        self.write_byte(b[0])
            .write_byte(b[1])
            .write_byte(b[2])
            .write_byte(b[3])
    }

    #[inline]
    pub const fn write_u64(self, v: u64) -> Self {
        let b = v.to_le_bytes();
        self.write_byte(b[0])
            .write_byte(b[1])
            .write_byte(b[2])
            .write_byte(b[3])
            .write_byte(b[4])
            .write_byte(b[5])
            .write_byte(b[6])
            .write_byte(b[7])
    }

    #[inline]
    pub const fn finish(self) -> u64 {
        self.state
    }
}

impl Default for ConstHasher {
    fn default() -> Self {
        Self::new()
    }
}

const fn hash_widths(mut h: ConstHasher, widths: &[usize]) -> ConstHasher {
    let mut i = 0;
    while i < widths.len() {
        h = h.write_u64(widths[i] as u64);
        i += 1;
    }
    h.write_u64(widths.len() as u64)
}

/// Compile-time fingerprint covering every ABI constant, bitmask, sentinel, wire tag, and
/// version in `warpspec-abi`. Any change to any wire constant or tag automatically moves this
/// hash.
pub const ABI_SCHEMA_HASH: u64 = hash_widths(
    ConstHasher::new()
        .write_bytes(b"warpspec-abi")
        .write_u32(ABI_VERSION)
        .write_u32(MIN_ABI_VERSION)
        .write_bytes(ENTRY_SYMBOL.as_bytes())
        .write_u64(MAX_WORDS as u64),
    WIDTHS,
)
.write_u32(OUTCOME_MASK)
.write_u32(COUNT_SHIFT)
.write_u32(BUILT)
.write_u32(CONSTRAINED)
.write_u32(DISABLED)
.write_u32(OVERFLOW)
.write_u32(MULT_MAX)
.write_u64(NO_SITE)
.write_u64(TRUNCATED_SITE)
.write_u64(FORK_SITE)
.write_u64(INCOMPLETE_SITE)
.write_u64(COMPOSED_SITE)
.write_u64(GENERATED_SITE)
.write_u32(NO_SLOT)
.write_u32(SATURATED)
.write_u32(SUCC_KEPT)
.write_u32(SUCC_CONSTRAINED)
.write_u32(SUCC_OVERFLOW)
.write_u32(SUCC_PRUNED)
.write_u32(INV_EVAL_ERROR)
.write_u32(INV_OVERFLOW)
.write_u32(PRUNED_PROPERTY)
.write_u32(PRUNED_TRUNCATED)
.write_u32(KIND_SET)
.write_u32(KIND_SEQ)
.write_u32(KIND_REC)
.write_u32(KIND_FUN)
.write_u64(ERR_INVARIANT)
.write_u64(ERR_FRONTIER_FULL)
.write_u64(ERR_ENCODING)
.write_u64(ERR_TABLE_FULL)
.write_u64(ERR_DEADLOCK)
.write_u64(ERR_SET_FULL)
.write_u64(ERR_STATES_FULL)
.write_u64(ERR_EDGES_FULL)
.write_u64(ERR_INIT)
.write_u64(ERR_ACTION)
.write_u64(NEED_DISABLED)
.write_u32(FAULT_KIND_MASK)
.write_u32(FAULT_OVERFLOW)
.write_u32(FAULT_EVAL)
.write_u32(FAULT_ASSERT)
.write_u32(FAULT_CONSTRAINT)
.write_u32(FAULT_ACTION_CONSTRAINT)
.write_u32(FAULT_PRUNING)
.write_u32(FAULT_MODULE)
.write_u32(FAULT_UNDEFINED)
.write_u32(FAULT_UNKNOWN)
// Wire string tags for typed stop, fault, invariant, and generator protocols
.write_bytes(StopKind::Usage.as_wire().as_bytes())
.write_bytes(StopKind::Spec.as_wire().as_bytes())
.write_bytes(StopKind::Config.as_wire().as_bytes())
.write_bytes(StopKind::Generation.as_wire().as_bytes())
.write_bytes(StopKind::Build.as_wire().as_bytes())
.write_bytes(StopKind::GpuUnavailable.as_wire().as_bytes())
.write_bytes(StopKind::Capacity.as_wire().as_bytes())
.write_bytes(StopKind::RecountLimit.as_wire().as_bytes())
.write_bytes(StopKind::Runner.as_wire().as_bytes())
.write_bytes(StopReason::CheckerStop.as_wire().as_bytes())
.write_bytes(StopReason::CheckerBits.as_wire().as_bytes())
.write_bytes(StopReason::InitViewError.as_wire().as_bytes())
.write_bytes(StopReason::InitEvalError.as_wire().as_bytes())
.write_bytes(StopReason::LivenessAtomError.as_wire().as_bytes())
.write_bytes(StopReason::LivenessAtomOverflow.as_wire().as_bytes())
.write_bytes(StopReason::RecountLimit.as_wire().as_bytes())
.write_bytes(
    StopReason::Capacity(CapacityKind::TableFull)
        .as_wire()
        .as_bytes(),
)
.write_bytes(
    StopReason::Capacity(CapacityKind::FrontierFull)
        .as_wire()
        .as_bytes(),
)
.write_bytes(
    StopReason::Capacity(CapacityKind::CompactSetFull)
        .as_wire()
        .as_bytes(),
)
.write_bytes(
    StopReason::Capacity(CapacityKind::FrontierOverflow)
        .as_wire()
        .as_bytes(),
)
.write_bytes(
    StopReason::Capacity(CapacityKind::CandidateOverflow)
        .as_wire()
        .as_bytes(),
)
.write_bytes(StopReason::Usage.as_wire().as_bytes())
.write_bytes(StopReason::NeedSkipLiveness.as_wire().as_bytes())
.write_bytes(StopReason::RunnerError.as_wire().as_bytes())
.write_bytes(CheckerCauseKind::Deadlock.as_wire().as_bytes())
.write_bytes(CheckerCauseKind::EncodingOverflow.as_wire().as_bytes())
.write_bytes(CheckerCauseKind::Invariant.as_wire().as_bytes())
.write_bytes(RaisedOn::Unknown.as_wire().as_bytes())
.write_bytes(RaisedOn::Kept.as_wire().as_bytes())
.write_bytes(RaisedOn::Initial.as_wire().as_bytes())
.write_bytes(RaisedOn::Pruned.as_wire().as_bytes())
.write_bytes(InvFailureKind::Violated.as_wire().as_bytes())
.write_bytes(InvFailureKind::EvalError.as_wire().as_bytes())
.write_bytes(InvFailureKind::Overflow.as_wire().as_bytes())
.write_bytes(FaultStage::Next.as_wire().as_bytes())
.write_bytes(FaultStage::Constraint.as_wire().as_bytes())
.write_bytes(FaultStage::ActionConstraint.as_wire().as_bytes())
.write_bytes(FaultCause::EncodingLimit.violation_kind().as_bytes())
.write_bytes(FaultCause::EvalError.violation_kind().as_bytes())
.write_bytes(FaultCause::AssertFalse.violation_kind().as_bytes())
.write_bytes(FaultCause::ModuleError.violation_kind().as_bytes())
.write_bytes(FaultCause::UndefinedIdent.violation_kind().as_bytes())
.write_bytes(FaultCause::UnknownError.violation_kind().as_bytes())
.write_bytes(RaisedKind::Assert.as_wire().as_bytes())
.write_bytes(RaisedKind::Core.as_wire().as_bytes())
.write_bytes(RaisedKind::Module.as_wire().as_bytes())
.write_bytes(RaisedKind::Undefined.as_wire().as_bytes())
.write_bytes(RaisedKind::Unknown.as_wire().as_bytes())
.write_bytes(GenHintKind::MissingModule.as_wire().as_bytes())
.write_bytes(GenHintKind::SkipLiveness.as_wire().as_bytes())
.write_bytes(TemporalFailureKind::NotBoolean.as_wire().as_bytes())
.write_bytes(TemporalFailureKind::ActionForm.as_wire().as_bytes())
.write_bytes(TemporalFailureKind::DivisionByZero.as_wire().as_bytes())
.write_bytes(TemporalFailureKind::Eval.as_wire().as_bytes())
.finish();

/// Derives a downstream contract or cache-format hash that automatically mixes in
/// [`ABI_SCHEMA_HASH`] along with a subsystem tag and base version.
#[inline]
pub const fn derive_contract_hash(base_version: u32, tag: &[u8]) -> u64 {
    ConstHasher::new()
        .write_u64(ABI_SCHEMA_HASH)
        .write_bytes(tag)
        .write_u32(base_version)
        .finish()
}
