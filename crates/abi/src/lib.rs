//! Dependency-free `no_std` ABI source of truth shared across `warpspec` host drivers,
//! generator, Cranelift JIT, LIR lowering, PTX emitter, counterexample tracer, and CLI.
//!
//! Every packed bit-layout (`(count << 2) | outcome`), fault code, invariant code, search
//! error bit, overflow site sentinel, stop reason, and MSL/CUDA/PTX constant definition lives
//! here once so no two subsystems can silently drift, as does TLC's check order for each search
//! mode ([`check_order`]), which every engine's checks follow.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod check_order;
pub mod codegen;
pub mod fault;
pub mod hash;
pub mod packed;
pub mod stop;

pub use check_order::{InitPropCheck, check_init_props};
pub use fault::{
    FAULT_ACTION_CONSTRAINT, FAULT_ASSERT, FAULT_CONSTRAINT, FAULT_EVAL, FAULT_KIND_MASK,
    FAULT_MODULE, FAULT_OVERFLOW, FAULT_PRUNING, FAULT_UNDEFINED, FAULT_UNKNOWN, FAULT_VALID_MASK,
    FaultCause, FaultKind, FaultStage, RaisedKind,
};
pub use hash::{ABI_SCHEMA_HASH, ConstHasher, derive_contract_hash};
pub use packed::{
    BUILT, BuildOutcome, COMPOSED_SITE, CONSTRAINED, COUNT_SHIFT, DISABLED, DecodedBuild,
    DecodedInvCode, DecodedPrunedCode, ERR_ACTION, ERR_DEADLOCK, ERR_EDGES_FULL, ERR_ENCODING,
    ERR_FRONTIER_FULL, ERR_INIT, ERR_INVARIANT, ERR_SET_FULL, ERR_STATES_FULL, ERR_TABLE_FULL,
    FORK_SITE, GENERATED_SITE, INCOMPLETE_SITE, INV_CODE_MASK, INV_EVAL_ERROR, INV_OVERFLOW,
    InvFailure, InvFailureKind, KIND_FUN, KIND_REC, KIND_SEQ, KIND_SET, MULT_CAP_I64, MULT_MAX,
    MULT_MAX_I64, NEED_DISABLED, NO_SITE, NO_SLOT, OUTCOME_MASK, OVERFLOW, PRUNED_PROPERTY,
    PRUNED_PROPERTY_INDEX_MASK, PRUNED_TRUNCATED, PrunedCodes, SATURATED, SPEC_ERRORS,
    SUCC_CONSTRAINED, SUCC_KEPT, SUCC_OVERFLOW, SUCC_PRUNED, SiteRef, StepEvent, TRUNCATED_SITE,
    build_is_fork_overflow, build_outcome, build_overflow_site, build_raw_count,
    build_stops_search, classify_site, decode_build, decode_inv_code, decode_pruned_code,
    pack_build, saturating_copies_add,
};
pub use stop::{
    CapacityKind, CheckerCauseKind, GENERATION_STOP_HINT, GenHintKind, RaisedOn, StopKind,
    StopReason, TemporalFailureKind, UNSETTLED_DFID_ORDER, UNSETTLED_REPLAY,
};

/// Current C model ABI table version (`ModelVTable::abi_version` and `host/include/model_abi.h`).
pub const ABI_VERSION: u32 = 17;

/// Oldest C model ABI table version the host runner still loads.
pub const MIN_ABI_VERSION: u32 = 1;

/// Symbol a dynamic model library exports.
pub const ENTRY_SYMBOL: &str = "warpspec_model_vtable";

/// Fixed state widths, in 64-bit words, that the dynamic CPU drivers are instantiated for.
pub const WIDTHS: &[usize] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 48, 64, 80, 96, 128, 192,
    256, 384, 512,
];

/// Maximum supported state width in 64-bit words (4 KiB per state).
pub const MAX_WORDS: usize = 512;

#[cfg(test)]
mod tests {
    use std::string::String;

    use super::*;

    #[test]
    fn packed_build_round_trip_and_overflow_semantics() {
        for outcome in [
            BuildOutcome::Built,
            BuildOutcome::Constrained,
            BuildOutcome::Overflow,
        ] {
            for count in [1u32, 2, 7, 1024, MULT_MAX] {
                let raw = pack_build(outcome, count);
                let dec = decode_build(raw);
                assert_eq!(dec.outcome, outcome);
                assert_eq!(dec.copies, count);
                assert!(!dec.fork_overflow);
                assert_eq!(dec.stops_search(), outcome == BuildOutcome::Overflow);
                assert_eq!(build_stops_search(raw), dec.stops_search());
                assert_eq!(build_outcome(raw), outcome);
                assert_eq!(build_raw_count(raw), count);
            }

            // counts 0 or > MULT_MAX encode as fork overflow (raw count = 0 -> 1 copy, stops search)
            for wide in [0u32, MULT_MAX + 1, u32::MAX] {
                let raw = pack_build(outcome, wide);
                let dec = decode_build(raw);
                assert_eq!(dec.outcome, outcome);
                assert_eq!(dec.copies, 1);
                assert!(dec.fork_overflow);
                assert!(dec.stops_search());
                assert!(build_is_fork_overflow(raw));
                assert!(build_stops_search(raw));
                let expected_site = if outcome == BuildOutcome::Overflow {
                    42
                } else {
                    FORK_SITE
                };
                assert_eq!(dec.overflow_site(42), expected_site);
                assert_eq!(build_overflow_site(raw, 42), expected_site);
            }
        }

        // Disabled ignores count, never triggers fork overflow, yields 0 copies
        for count in [0u32, 1, MULT_MAX, u32::MAX] {
            let raw = pack_build(BuildOutcome::Disabled, count);
            assert_eq!(raw, DISABLED);
            let dec = decode_build(raw);
            assert_eq!(dec.outcome, BuildOutcome::Disabled);
            assert_eq!(dec.copies, 0);
            assert!(!dec.fork_overflow);
            assert!(!dec.stops_search());
        }

        // Saturating counter addition never wraps to deadlock's 0
        assert_eq!(saturating_copies_add(u32::MAX - 2, 5), u32::MAX);
        assert_eq!(saturating_copies_add(10, 20), 30);
    }

    #[test]
    fn fault_kind_round_trip_exhaustive() {
        let all_causes = [
            FaultCause::EncodingLimit,
            FaultCause::EvalError,
            FaultCause::AssertFalse,
            FaultCause::ModuleError,
            FaultCause::UndefinedIdent,
            FaultCause::UnknownError,
        ];
        let all_stages = [
            FaultStage::Next,
            FaultStage::Constraint,
            FaultStage::ActionConstraint,
        ];
        let mut valid_codes = std::collections::BTreeSet::new();
        for stage in all_stages {
            for cause in all_causes {
                let fk = FaultKind::new(cause, stage);
                let code = fk.to_code();
                assert_eq!(FaultKind::from_code(code), Some(fk), "code={code}");
                assert_eq!(fk.cause(), cause);
                assert_eq!(fk.stage(), stage);
                assert_eq!(fk.is_pruning(), stage != FaultStage::Next);
                assert_eq!(fk.is_encoding_limit(), cause == FaultCause::EncodingLimit);
                valid_codes.insert(code);
            }
        }
        assert_eq!(valid_codes.len(), 18);
        for code in 0u32..256 {
            if valid_codes.contains(&code) {
                assert!(
                    FaultKind::from_code(code).is_some(),
                    "expected valid {code}"
                );
            } else {
                assert!(
                    FaultKind::from_code(code).is_none(),
                    "expected invalid {code}"
                );
            }
        }
    }

    #[test]
    fn step_events_and_inv_codes_decode_cleanly() {
        for (raw, ev) in [
            (SUCC_KEPT, StepEvent::Kept),
            (SUCC_CONSTRAINED, StepEvent::Constrained),
            (SUCC_OVERFLOW, StepEvent::Overflow),
            (SUCC_PRUNED, StepEvent::Pruned),
        ] {
            assert_eq!(StepEvent::from_u32(raw), Some(ev));
            assert_eq!(ev.to_u32(), raw);
        }
        assert_eq!(StepEvent::from_u32(4), None);

        assert_eq!(decode_inv_code(0), None);
        assert_eq!(decode_inv_code(INV_EVAL_ERROR), None);
        assert_eq!(
            decode_inv_code(1),
            Some(DecodedInvCode {
                index: 0,
                kind: InvFailureKind::Violated
            })
        );
        assert_eq!(
            decode_inv_code(INV_EVAL_ERROR | 2),
            Some(DecodedInvCode {
                index: 1,
                kind: InvFailureKind::EvalError
            })
        );
        assert_eq!(
            decode_inv_code(INV_OVERFLOW | 3),
            Some(DecodedInvCode {
                index: 2,
                kind: InvFailureKind::Overflow
            })
        );
        // Overflow takes precedence when both flags are set, matching host and LIR readers
        assert_eq!(
            decode_inv_code(INV_OVERFLOW | INV_EVAL_ERROR | 5),
            Some(DecodedInvCode {
                index: 4,
                kind: InvFailureKind::Overflow
            })
        );
        // Pruned-state flags are rejected by ordinary invariant decoding
        assert_eq!(decode_inv_code(PRUNED_PROPERTY | 1), None);
        assert_eq!(decode_inv_code(PRUNED_TRUNCATED), None);
        assert_eq!(decode_inv_code(PRUNED_TRUNCATED | 1), None);
        // Contradictory PRUNED_PROPERTY | PRUNED_TRUNCATED is rejected rather than remapped
        assert_eq!(
            decode_pruned_code(PRUNED_PROPERTY | PRUNED_TRUNCATED | 1),
            None
        );
        assert_eq!(decode_pruned_code(0), None);
        assert_eq!(
            decode_pruned_code(PRUNED_TRUNCATED),
            Some(DecodedPrunedCode::Truncated)
        );
        assert_eq!(
            decode_pruned_code(PRUNED_PROPERTY | INV_EVAL_ERROR | 4),
            Some(DecodedPrunedCode::Property {
                index: 3,
                eval_error: true,
                overflow: false
            })
        );
        assert_eq!(
            decode_pruned_code(INV_OVERFLOW | 2),
            Some(DecodedPrunedCode::Invariant(DecodedInvCode {
                index: 1,
                kind: InvFailureKind::Overflow
            }))
        );
    }

    #[test]
    fn site_sentinels_and_stop_wire_tags_round_trip() {
        assert_eq!(classify_site(0), SiteRef::EvalError);
        assert_eq!(classify_site(1), SiteRef::Table(1));
        assert_eq!(classify_site(GENERATED_SITE), SiteRef::Generated);
        assert_eq!(classify_site(COMPOSED_SITE), SiteRef::Composed);
        assert_eq!(classify_site(INCOMPLETE_SITE), SiteRef::Incomplete);
        assert_eq!(classify_site(FORK_SITE), SiteRef::Fork);
        assert_eq!(classify_site(TRUNCATED_SITE), SiteRef::Truncated);
        assert_eq!(classify_site(NO_SITE), SiteRef::None);

        for kind in [
            StopKind::Usage,
            StopKind::Spec,
            StopKind::Config,
            StopKind::Generation,
            StopKind::Build,
            StopKind::GpuUnavailable,
            StopKind::Capacity,
            StopKind::RecountLimit,
            StopKind::Runner,
        ] {
            assert_eq!(StopKind::from_wire(kind.as_wire()), Some(kind));
        }

        for reason in [
            StopReason::CheckerStop,
            StopReason::CheckerBits,
            StopReason::InitViewError,
            StopReason::InitEvalError,
            StopReason::LivenessAtomError,
            StopReason::LivenessAtomOverflow,
            StopReason::RecountLimit,
            StopReason::Capacity(CapacityKind::TableFull),
            StopReason::Capacity(CapacityKind::FrontierFull),
            StopReason::Capacity(CapacityKind::CompactSetFull),
            StopReason::Capacity(CapacityKind::FrontierOverflow),
            StopReason::Capacity(CapacityKind::CandidateOverflow),
            StopReason::Usage,
            StopReason::NeedSkipLiveness,
            StopReason::RunnerError,
        ] {
            assert_eq!(StopReason::from_wire(reason.as_wire()), Some(reason));
        }

        for r in [
            RaisedOn::Unknown,
            RaisedOn::Kept,
            RaisedOn::Initial,
            RaisedOn::Pruned,
        ] {
            assert_eq!(RaisedOn::from_wire(r.as_wire()), Some(r));
        }
        for h in [GenHintKind::MissingModule, GenHintKind::SkipLiveness] {
            assert_eq!(GenHintKind::from_wire(h.as_wire()), Some(h));
        }
        for t in [
            TemporalFailureKind::NotBoolean,
            TemporalFailureKind::ActionForm,
            TemporalFailureKind::DivisionByZero,
            TemporalFailureKind::Eval,
        ] {
            assert_eq!(TemporalFailureKind::from_wire(t.as_wire()), Some(t));
        }
        for c in [
            CheckerCauseKind::Deadlock,
            CheckerCauseKind::EncodingOverflow,
            CheckerCauseKind::Invariant,
        ] {
            assert_eq!(CheckerCauseKind::from_wire(c.as_wire()), Some(c));
        }
    }

    #[test]
    fn codegen_emitters_and_schema_hash_are_consistent() {
        let mut rust_model = String::new();
        codegen::emit_rust_model_consts(&mut rust_model).unwrap();
        assert!(rust_model.contains("const BUILT: u32 = 0;"));
        assert!(rust_model.contains("const OVERFLOW: u32 = 3;"));
        assert!(rust_model.contains("pub const FAULT_CONSTRAINT: u32 = 4;"));
        assert!(rust_model.contains("pub const FAULT_ACTION_CONSTRAINT: u32 = 8;"));
        assert!(rust_model.contains(
            "pub const FAULT_PRUNING: u32 = FAULT_CONSTRAINT | FAULT_ACTION_CONSTRAINT;"
        ));
        assert!(rust_model.contains("#[allow(dead_code)] pub const FAULT_MODULE: u32 = 16;"));
        assert!(rust_model.contains("#[allow(dead_code)] pub const FAULT_UNDEFINED: u32 = 32;"));
        assert!(rust_model.contains("#[allow(dead_code)] pub const FAULT_UNKNOWN: u32 = 64;"));

        let mut rust_inv = String::new();
        codegen::emit_rust_inv_consts(&mut rust_inv).unwrap();
        assert!(rust_inv.contains("pub const INV_EVAL_ERROR: u32 = 1 << 30;"));
        assert!(rust_inv.contains("pub const PRUNED_TRUNCATED: u32 = 1 << 27;"));

        let mut msl = String::new();
        codegen::emit_msl_consts(&mut msl).unwrap();
        assert!(msl.contains("constant uint ERR_TABLE_FULL = 8u;"));
        assert!(msl.contains("constant ulong WS_FORK_SITE = 0xfffffffffffffffdul;"));

        let mut cuda = String::new();
        codegen::emit_cuda_consts(&mut cuda).unwrap();
        assert!(cuda.contains("#define WS_ERR_TABLE_FULL 8ull"));
        assert!(cuda.contains("#define WS_FORK_SITE 0xfffffffffffffffdull"));

        let mut ptx = String::new();
        codegen::emit_ptx_consts(&mut ptx).unwrap();
        assert!(ptx.contains("TABLE_FULL=8"));
        assert!(ptx.contains("FORK_SITE=0xfffffffffffffffd"));

        assert_ne!(ABI_SCHEMA_HASH, 0);
        assert_ne!(
            derive_contract_hash(10, b"gen"),
            derive_contract_hash(10, b"wscode")
        );
        assert_ne!(
            derive_contract_hash(10, b"gen"),
            derive_contract_hash(11, b"gen")
        );
    }

    #[test]
    fn unified_pruned_codes_inv_failure_check_init_props_and_liveness_bits() {
        assert_eq!(ERR_STATES_FULL, 64);
        assert_eq!(ERR_EDGES_FULL, 128);
        assert_eq!(ERR_INIT, 256);
        assert_eq!(ERR_ACTION, 512);

        let names = ["TypeOK", "Safe"];
        assert_eq!(
            InvFailure::decode(1, |i| names.get(i).copied()),
            Some(InvFailure::Violated("TypeOK"))
        );
        assert_eq!(
            InvFailure::decode(INV_EVAL_ERROR | 2, |i| names.get(i).copied()),
            Some(InvFailure::EvalError("Safe"))
        );
        assert_eq!(
            InvFailure::decode(INV_OVERFLOW | INV_EVAL_ERROR | 2, |i| names.get(i).copied()),
            Some(InvFailure::Overflow("Safe"))
        );
        assert_eq!(
            InvFailure::decode(PRUNED_PROPERTY | 1, |i| names.get(i).copied()),
            None
        );

        let custom = PrunedCodes {
            property: 1 << 20,
            truncated: 0,
            eval_error: 1 << 21,
            overflow: 1 << 22,
        };
        assert_eq!(
            custom.decode_pruned((1 << 20) | (1 << 21) | 3),
            Some(DecodedPrunedCode::Property {
                index: 2,
                eval_error: true,
                overflow: false,
            })
        );
        assert_eq!(
            custom.decode_inv((1 << 22) | 1),
            Some(DecodedInvCode {
                index: 0,
                kind: InvFailureKind::Overflow,
            })
        );

        let init = [("P", 0u32), ("Q", 2u32)];
        // atom 0 holds, atom 1 errored before atom 2 was evaluated -> Error(2)
        assert_eq!(
            check_init_props(&init, &[0b001], 2),
            InitPropCheck::Error(2)
        );
        // atom 0 false before atom 1 errored -> Violated(0)
        assert_eq!(
            check_init_props(&init, &[0b000], 2),
            InitPropCheck::Violated(0)
        );
        // atom 0 and atom 2 hold, later atom 3 errored -> Holds
        assert_eq!(check_init_props(&init, &[0b101], 4), InitPropCheck::Holds);
    }
}
