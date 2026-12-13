//! The Metal backend of warpspec: breadth-first model checking on Apple silicon GPUs
//!
//! A model is MSL source (the generator's `--emit-msl` output, or a hand-written one) plus
//! [`ModelMeta`], the facts the host needs: words per state, Init's states, the invariants'
//! names and whether deadlock is checked. The host compiles the model together with
//! msl/prelude.metal and msl/bfs.metal in-process with `newLibraryWithSource`, so a check
//! needs neither rustc nor the Metal toolchain. When a search stops on a failure,
//! `trace::Tracer` runs msl/trace.metal over the same model to reconstruct the shortest
//! counterexample (`warpspec_trace::reconstruct`). A model whose PROPERTIES need the liveness
//! pass also gets msl/live.metal, which records the state graph and searches it for a fair
//! accepting cycle (`live::run`). `--simulate` compiles the model with msl/sim.metal instead,
//! whose threads each walk one random behavior (`sim::Simulator`). The searches and the
//! tracer exist only on macOS; elsewhere this crate is just the platform-independent metadata

pub use warpspec_cachefile::CacheDir;
pub use warpspec_lir::meta::{Check, Fair, InvFailure, LiveMeta, Liveness, ModelMeta, Node, Stop};

#[cfg(target_os = "macos")]
pub mod bfs;
#[cfg(target_os = "macos")]
pub mod compact;
#[cfg(target_os = "macos")]
pub mod live;
#[cfg(target_os = "macos")]
pub mod runtime;
#[cfg(target_os = "macos")]
pub mod sim;
#[cfg(target_os = "macos")]
pub mod trace;

/// The compact set's geometry, shared with the CPU and CUDA drivers; the host decodes a
/// flushed bucket with it, and msl/compact.metal hashes and packs as it does
#[cfg(target_os = "macos")]
pub use warpspec_store::cset;

// the physical memory available, shared with the CPU runner, which sizes `--spill-ram` by
// default
#[cfg(target_os = "macos")]
use warpspec_store::memory;

/// Types and helpers every model sees, after `#define WS_W <words>`
pub const PRELUDE: &str = include_str!("../msl/prelude.metal");
/// The BFS kernels, compiled after the model
pub const KERNELS: &str = include_str!("../msl/bfs.metal");
/// The counterexample kernels, compiled after a lowered model when a search stops on a failure
pub const TRACE_KERNELS: &str = include_str!("../msl/trace.metal");
/// The compact visited set's kernels, compiled after `KERNELS` for a `--compact` search only
pub const COMPACT_KERNELS: &str = include_str!("../msl/compact.metal");
/// The liveness pass's kernels, compiled after `KERNELS` for the liveness pass only
pub const LIVE_KERNELS: &str = include_str!("../msl/live.metal");
/// The random-walk kernels of `--simulate`, compiled after a lowered model alone
pub const SIM_KERNELS: &str = include_str!("../msl/sim.metal");
/// The hand-ported EWD998 the runtime is checked against, with `EWD_N` defined
pub const GOLDEN_EWD998: &str = include_str!("../msl/golden_ewd998.metal");

/// A model ready to compile: its metadata, its MSL, and `#define`s placed before the prelude
#[derive(Clone, Debug)]
pub struct Model {
    pub meta: ModelMeta,
    pub msl: String,
    pub defines: Vec<(String, String)>,
    /// Where the compiled pipelines of its programs are kept between runs, as binary archives
    /// (`runtime::Gpu::compile_cached`); None compiles them each run, leaving reuse to the OS's
    /// shader cache
    pub pipeline_cache: Option<CacheDir>,
}

impl Model {
    pub fn init_states(&self) -> usize {
        self.meta.init.len() / self.meta.words.max(1)
    }

    /// The liveness tables, when the model's PROPERTIES need the pass and its atoms lowered
    pub fn live_meta(&self) -> Option<&LiveMeta> {
        match &self.meta.liveness {
            Some(Liveness::Lowered(m)) => Some(m),
            _ => None,
        }
    }

    /// The whole MSL program: defines, prelude, model, kernels
    pub fn source(&self) -> String {
        self.program(KERNELS)
    }

    /// The program of the counterexample kernels, which need the generator's
    /// `traced_successors`
    pub fn trace_source(&self) -> String {
        self.program(TRACE_KERNELS)
    }

    /// The program of the random-walk kernels, which need no visited set
    pub fn sim_source(&self) -> String {
        self.program(SIM_KERNELS)
    }

    fn program(&self, kernels: &str) -> String {
        let mut s = format!("#define WS_W {}\n", self.meta.words);
        if self.meta.view_actions().is_some() {
            s.push_str("#define WS_VIEW_ACTIONS 1\n");
        }
        for (k, v) in &self.defines {
            s.push_str(&format!("#define {k} {v}\n"));
        }
        s.push_str(PRELUDE);
        s.push('\n');
        s.push_str(&self.msl);
        s.push('\n');
        s.push_str(kernels);
        s
    }

    /// `source`, with invariants deferred to `ws_ccheck` and the compact set's kernels after
    /// the BFS kernels
    pub fn compact_source(&self) -> String {
        let mut s = String::from("#define WS_DEFER_INV 1\n");
        s.push_str(&self.source());
        s.push('\n');
        s.push_str(COMPACT_KERNELS);
        s
    }

    /// `source`, with the liveness pass's kernels after the BFS kernels
    pub fn live_source(&self) -> String {
        let mut s = self.source();
        s.push('\n');
        s.push_str(LIVE_KERNELS);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_kernels_match_warpspec_abi_constants() {
        for (name, v) in [
            ("ERR_INVARIANT", warpspec_abi::ERR_INVARIANT),
            ("ERR_FRONTIER_FULL", warpspec_abi::ERR_FRONTIER_FULL),
            ("ERR_ENCODING", warpspec_abi::ERR_ENCODING),
            ("ERR_TABLE_FULL", warpspec_abi::ERR_TABLE_FULL),
            ("ERR_DEADLOCK", warpspec_abi::ERR_DEADLOCK),
            ("ERR_ACTION", warpspec_abi::ERR_ACTION),
        ] {
            assert!(
                KERNELS.contains(&format!("constant uint {name} = {v};")),
                "bfs.metal missing {name} = {v}"
            );
        }
        for (name, v) in [
            ("SIM_ERR_INVARIANT", warpspec_abi::ERR_INVARIANT),
            ("SIM_ERR_ENCODING", warpspec_abi::ERR_ENCODING),
            ("SIM_ERR_DEADLOCK", warpspec_abi::ERR_DEADLOCK),
        ] {
            assert!(
                SIM_KERNELS.contains(&format!("constant uint {name} = {v};")),
                "sim.metal missing {name} = {v}"
            );
        }
        for (name, v) in [
            ("LV_ERR_STATES_FULL", warpspec_abi::ERR_STATES_FULL),
            ("LV_ERR_EDGES_FULL", warpspec_abi::ERR_EDGES_FULL),
            ("LV_ERR_INIT", warpspec_abi::ERR_INIT),
            ("NEED_DISABLED", warpspec_abi::NEED_DISABLED),
        ] {
            assert!(
                LIVE_KERNELS.contains(&format!("constant uint {name} = {v};")),
                "live.metal missing {name} = {v}"
            );
        }
    }

    /// `DevSink::ws_flush` and `LiveSink::lv_flush` preserve 64-bit counter totals on both the
    /// fast `simd_sum` path and the `>= (1ul << 26)` `ws_add64_u64` fallback path without
    /// silently wrapping at 32 bits
    #[cfg(target_os = "macos")]
    #[test]
    fn flush_counters_do_not_wrap_past_32_bits() {
        use crate::runtime::{Arg, Gpu};

        let gpu = Gpu::new().expect("Metal device");
        let dummy_model = r#"
constant uint PRUNED_TRUNCATED = 0u;
constant uint PRUNED_PROPERTY = 0u;
constant uint LIVE_SW = 1u;
constant uint LIVE_EW = 1u;
inline ulong fingerprint(thread const State& s) { return s[0]; }
inline uint invariants_hold(thread const State&) { return 0u; }
template <typename S> inline uint successors(thread const State&, thread S&) { return 0u; }
inline uint live_state(thread const State&, bool, thread array<ulong, LIVE_SW>&) { return 0u; }
inline uint live_step(thread const State&, thread const State&, bool, thread array<ulong, LIVE_EW>&) { return 0u; }
"#;
        let test_kernels = r#"
struct FlushCase {
    ulong gen_all;
    ulong gen_in;
    ulong added;
    uint threads;
    uint pad;
};

kernel void test_dev_flush(
    device atomic_uint* stats [[buffer(0)]],
    constant FlushCase& c [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    DevSink s;
    s.gen_all = tid < c.threads ? c.gen_all + ulong(tid) : 0ul;
    s.gen_in = tid < c.threads ? c.gen_in + ulong(tid) : 0ul;
    s.added = tid < c.threads ? c.added + ulong(tid) : 0ul;
    s.err = 0u;
    s.inv = 0u;
    ws_flush(stats, s);
}

kernel void test_live_flush(
    device atomic_uint* ctl [[buffer(0)]],
    constant FlushCase& c [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    LiveSink s;
    s.gen_all = tid < c.threads ? c.gen_all + ulong(tid) : 0ul;
    s.gen_in = tid < c.threads ? c.gen_in + ulong(tid) : 0ul;
    s.err = 0u;
    s.inv = 0u;
    s.act_min = 0xffffffffu;
    s.act_max = 0u;
    s.step_min = 0xffffffffu;
    s.step_max = 0u;
    s.state_min = 0xffffffffu;
    s.state_max = 0u;
    lv_flush(ctl, s);
}
"#;
        let source = format!(
            "#define WS_W 1\n{PRELUDE}\n{dummy_model}\n{KERNELS}\n{LIVE_KERNELS}\n{test_kernels}"
        );
        let lib = gpu.compile(&source).expect("compile MSL flush test");
        let dev_k = gpu.kernel(&lib, "test_dev_flush").expect("test_dev_flush");
        let live_k = gpu
            .kernel(&lib, "test_live_flush")
            .expect("test_live_flush");

        let encode_case = |gen_all: u64, gen_in: u64, added: u64, threads: u32| -> [u8; 32] {
            let mut bytes = [0u8; 32];
            bytes[0..8].copy_from_slice(&gen_all.to_le_bytes());
            bytes[8..16].copy_from_slice(&gen_in.to_le_bytes());
            bytes[16..24].copy_from_slice(&added.to_le_bytes());
            bytes[24..28].copy_from_slice(&threads.to_le_bytes());
            bytes
        };

        let read_u64 = |words: &[u32], lo: usize| -> u64 {
            u64::from(words[lo]) | (u64::from(words[lo + 1]) << 32)
        };
        let threads = 64u32;
        let tri = u64::from(threads) * u64::from(threads - 1) / 2;

        for (label, gen_all, gen_in, added) in [
            ("fast_simd_sum", 1000u64, 500u64, 250u64),
            (
                "fallback_above_2_pow_26",
                (1u64 << 26) + 17,
                (1u64 << 26) + 9,
                1u64 << 26,
            ),
            (
                "fallback_above_u32_max",
                (1u64 << 32) + 123,
                (1u64 << 31) + 456,
                (1u64 << 27) + 789,
            ),
        ] {
            let case = encode_case(gen_all, gen_in, added, threads);
            let stats = gpu.buffer(8 * 4, "stats").expect("stats buffer");
            let ctl = gpu.buffer(16 * 4, "ctl").expect("ctl buffer");
            let mut batch = gpu.batch().expect("batch");
            batch.dispatch(
                &dev_k,
                &[Arg::Buf(&stats), Arg::Bytes(&case)],
                u64::from(threads),
                32,
            );
            batch.dispatch(
                &live_k,
                &[Arg::Buf(&ctl), Arg::Bytes(&case)],
                u64::from(threads),
                32,
            );
            batch.finish().expect("finish batch");

            // SAFETY: `batch.finish()` completed all queued GPU work touching `stats` and `ctl`,
            // and both buffers were allocated with at least 8 and 16 `u32` words respectively
            let sw = unsafe { stats.slice::<u32>(8) };
            assert_eq!(
                read_u64(sw, 0),
                gen_all * u64::from(threads) + tri,
                "{label} DevSink gen_all"
            );
            assert_eq!(
                read_u64(sw, 2),
                gen_in * u64::from(threads) + tri,
                "{label} DevSink gen_in"
            );
            assert_eq!(
                read_u64(sw, 4),
                added * u64::from(threads) + tri,
                "{label} DevSink added"
            );

            // SAFETY: see above
            let cw = unsafe { ctl.slice::<u32>(16) };
            assert_eq!(
                read_u64(cw, 2),
                gen_all * u64::from(threads) + tri,
                "{label} LiveSink gen_all"
            );
            assert_eq!(
                read_u64(cw, 4),
                gen_in * u64::from(threads) + tri,
                "{label} LiveSink gen_in"
            );
        }
    }
}
