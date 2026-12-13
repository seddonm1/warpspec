//! The breadth-first search on Apple silicon GPUs: thin Metal `BfsDevice` adapter delegating
//! the pipelined level loop, table growth, refill, and stop resolution to `warpspec-gpu::bfs`.

use std::time::{Duration, Instant};

use eyre::{Result, bail, eyre};
use serde_json::Value;
use warpspec_gpu::abi::inv_key;
use warpspec_gpu::bfs::{
    BfsControl, BfsDevice, BfsStats, MIN_SYM_CANDS, PlainConfig, SymCommitResult, SymExpandResult,
    run_plain,
};
use warpspec_gpu::init_pruned_stop;
use warpspec_lir::meta::ModelMeta;

pub use warpspec_gpu::abi::{
    ERR_DEADLOCK, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INVARIANT, ERR_SET_FULL, ERR_TABLE_FULL,
};
pub use warpspec_gpu::bfs::BATCH;
pub use warpspec_gpu::{Progress, Totals};

use crate::runtime::{AllocError, Arg, Batch, Buffer, Gpu, InFlight, Kernel, Library};
use crate::{Model, Stop};

/// How to size and run a search
#[derive(Clone, Debug)]
pub struct Options {
    /// The visited set holds 2^slots_log2 fingerprints of 8 bytes
    pub slots_log2: u32,
    /// States each of the two frontier buffers holds
    pub frontier: u64,
    /// Threads per threadgroup
    pub group: usize,
    /// Print each level's size and time on stderr, which takes one command buffer a level
    pub levels: bool,
    /// Levels encoded in one command buffer; the GPU stops the search itself, so levels past
    /// the last cost an empty dispatch each
    pub batch: u32,
    /// The table may grow, fourfold or twofold at a time, up to 2^max_slots_log2 slots:
    /// before a level once it holds `grow_load` of its slots, and after a level it filled,
    /// which then runs again. Equal to `slots_log2`, the table never grows and a full one
    /// stops the search
    pub max_slots_log2: u32,
    /// The fraction of its slots a table fills before it grows
    pub grow_load: f64,
    /// Called after each batch of levels with the depth, the states generated and distinct so
    /// far, and the states the next level expands, for the live progress a long run shows
    pub progress: Option<Progress>,
    /// Whether the search may keep a dense bitmap for a model whose one word is its own key
    /// ([`warpspec_gpu::dense::plain_key`]); `--no-dense-bitmap` keeps the table
    pub dense: bool,
}

impl Options {
    /// A fixed fingerprint table of 2^slots_log2 slots and frontiers of `frontier` states,
    /// which fills as its capacity says: a dense bitmap is the auto-sized search's choice
    pub fn fixed(slots_log2: u32, frontier: u64) -> Self {
        Self {
            slots_log2,
            frontier,
            group: 256,
            levels: false,
            batch: BATCH,
            max_slots_log2: slots_log2,
            grow_load: 0.5,
            progress: None,
            dense: false,
        }
    }
}

/// Fewest table slots: the slot-relative key encoding needs the probe window of 2^16 slots to
/// cover at most 2^30 values of a key's top half
pub const MIN_SLOTS_LOG2: u32 = 18;
pub const MAX_SLOTS_LOG2: u32 = 32;
/// Most states a frontier holds: the kernels count them in uints
pub const MAX_FRONTIER: u64 = u32::MAX as u64;

/// A finished search: its counts and timings, and why it stopped early, if it did
#[derive(Debug)]
pub struct Outcome {
    pub totals: Totals,
    pub device: String,
    /// Search time, from the seed dispatch to the last level's result
    pub seconds: f64,
    /// MSL compile and pipeline creation
    pub compile_s: f64,
    /// Buffer allocation and clearing
    pub setup_s: f64,
    /// GPU time summed over every command buffer
    pub gpu_s: f64,
    /// `[depth, states, ms]` per level when `levels` was asked for
    pub per_level: Vec<Value>,
    /// Each time the table grew: `[from log2, to log2, ms, after a full level]`
    pub grows: Vec<Value>,
    /// The table's final size, log2 of its slots
    pub slots_log2: u32,
    /// The dense key the table was a bitmap of, if it was one
    pub dense: Option<warpspec_gpu::dense::DenseKey>,
    pub stop: Option<Stop>,
    pub opts: Options,
}

/// Scalar arguments, laid out as msl/bfs.metal's `Args`
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Args {
    pub n: u64,
    pub next_cap: u64,
    pub k: u32,
    /// Nonzero when a state with no successor is a deadlock: the model's `check_deadlock`
    pub deadlock: u32,
    /// Nonzero when the table is a dense bitmap keyed by the state's one word
    /// ([`warpspec_gpu::dense::DenseKey`])
    pub dense: u32,
    pub pad: u32,
}

impl Args {
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: Args is repr(C) plain data with no padding bytes
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }
}

/// Words of the stats buffer: three 64-bit counters as uint pairs, error bits, invariant key
pub(crate) const STATS_WORDS: usize = 8;
/// Words of the level control buffer (msl/bfs.metal `CTL_*`)
pub(crate) const CTL_WORDS: usize = 8;
/// How often a search with a progress hook drains its pipeline to read one batch's counters
const PROGRESS_EVERY: Duration = Duration::from_millis(250);
pub(crate) const CTL_N: usize = 0;
const CTL_STOPPED: usize = 1;
const CTL_DEPTH: usize = 2;
const CTL_WIDEST: usize = 3;
const CTL_SNAP: usize = 4;

/// msl/bfs.metal's `StepArgs`
#[repr(C)]
#[derive(Clone, Copy)]
struct StepArgs {
    grow_at: u64,
    group: u32,
    pad: u32,
}

/// msl/bfs.metal's `SymExpandArgs`
#[repr(C)]
#[derive(Clone, Copy)]
struct SymExpandArgs {
    base_in: u64,
    n: u64,
    cand_cap: u64,
    k: u32,
    deadlock: u32,
}

/// msl/bfs.metal's `SymCommitArgs`
#[repr(C)]
#[derive(Clone, Copy)]
struct SymCommitArgs {
    n_win: u64,
    base_out: u64,
    next_cap: u64,
    k: u32,
    pad: u32,
}

/// The bytes of a plain value, for `setBytes`
pub(crate) fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: T is plain data the caller passes by value to a kernel
    unsafe { std::slice::from_raw_parts((v as *const T).cast(), size_of::<T>()) }
}

/// The counters a run's stats buffer holds
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub gen_all: u64,
    pub gen_in: u64,
    pub added: u64,
    pub err: u64,
    pub inv: u32,
}

pub(crate) fn read_stats(b: &Buffer) -> Stats {
    // SAFETY: called only between command buffers
    let w = unsafe { b.slice::<u32>(STATS_WORDS) };
    let pair = |i: usize| u64::from(w[i]) | (u64::from(w[i + 1]) << 32);
    Stats {
        gen_all: pair(0),
        gen_in: pair(2),
        added: pair(4),
        err: u64::from(w[6]),
        inv: warpspec_gpu::abi::inv_code(u64::from(w[7])),
    }
}

/// Evaluates `fingerprint` and `invariants_hold` on Init's states via `ws_init_eval`.
pub(crate) fn eval_init_states(
    gpu: &Gpu,
    lib: &Library,
    words: usize,
    init: &[u64],
) -> Result<(Vec<u64>, Vec<u32>)> {
    let n = init.len() / words.max(1);
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let eval = gpu.kernel(lib, "ws_init_eval")?;
    let cur = gpu.buffer(state_bytes(n as u64, words)?, "Init's states")?;
    // SAFETY: nothing is queued on `cur`
    unsafe { cur.slice_mut::<u64>(init.len()).copy_from_slice(init) };
    let fp = gpu.buffer(n * 8, "Init fingerprints")?;
    let code = gpu.buffer(n * 4, "Init invariant codes")?;
    let count = n as u64;
    let mut b = gpu.batch()?;
    b.dispatch(
        &eval,
        &[
            Arg::Buf(&cur),
            Arg::Buf(&fp),
            Arg::Buf(&code),
            Arg::Bytes(bytes_of(&count)),
        ],
        count,
        eval.max_threads().min(256),
    );
    b.finish()?;
    // SAFETY: the dispatch finished
    Ok(unsafe { (fp.slice::<u64>(n).to_vec(), code.slice::<u32>(n).to_vec()) })
}

/// The models whose kernels check what TLC checks
pub(crate) fn checks_pruned(m: &ModelMeta) -> Result<()> {
    warpspec_gpu::checks_pruned(m).map_err(|e| eyre!("{e}"))
}

/// Checked byte size of `n` states of `words` words
pub(crate) fn state_bytes(n: u64, words: usize) -> Result<usize> {
    usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(words))
        .and_then(|w| w.checked_mul(8))
        .ok_or_else(|| eyre!("a buffer of {n} states of {words} words doesn't fit in memory"))
}

struct MetalBfs<'g> {
    gpu: &'g Gpu,
    lib: &'g Library,
    seed: Kernel,
    seed_ordered: Kernel,
    expand: Kernel,
    expand_sym: Kernel,
    sym_commit: Kernel,
    step: Kernel,
    zero: Kernel,
    rehash: Kernel,
    words: usize,
    group: usize,
    group_u32: u32,
    deadlock: bool,
    /// Whether the table is a dense bitmap keyed by the state's one word
    dense: bool,
}

struct MetalSymBufs {
    cand: Buffer,
    cand_fp: Buffer,
    cand_key: Buffer,
    cand_len: Buffer,
    winners: Buffer,
    span_stats: Buffer,
    cap: u64,
}

struct MetalBfsState {
    front: [Buffer; 2],
    table: Buffer,
    next_len: Buffer,
    stats: Buffer,
    ctl: Buffer,
    grid: Buffer,
    k: u32,
    frontier: u64,
    sym: Option<MetalSymBufs>,
}

impl MetalBfs<'_> {
    fn new_table(&self, b: &mut Batch, k: u32) -> Result<Buffer> {
        let t = self
            .gpu
            .buffer(usize::try_from(8u64 << k)?, "visited set")?;
        let blocks = (t.bytes / 16) as u64;
        b.dispatch(
            &self.zero,
            &[Arg::Buf(&t), Arg::Bytes(bytes_of(&blocks))],
            blocks,
            self.zero.max_threads().min(1024),
        );
        Ok(t)
    }
}

impl BfsDevice for MetalBfs<'_> {
    type State = MetalBfsState;
    type InFlight = InFlight;
    type Error = eyre::Report;

    fn device_name(&self) -> String {
        self.gpu.name()
    }

    fn is_capacity_error(err: &eyre::Report) -> bool {
        err.downcast_ref::<AllocError>().is_some()
    }

    fn stopped_error(msg: String) -> eyre::Report {
        eyre!("{msg}")
    }

    fn capacity_limit_error(kind: warpspec_gpu::CapacityKind, msg: String) -> eyre::Report {
        eyre::Report::new(warpspec_gpu::CapacityLimit::new(kind, msg))
    }

    fn init_state(&self, slots: u64, frontier: u64, meta: &ModelMeta) -> Result<MetalBfsState> {
        let k = slots.trailing_zeros();
        let mut b = self.gpu.batch()?;
        let table = self.new_table(&mut b, k)?;
        b.finish()?;
        let front = [
            self.gpu
                .buffer(state_bytes(frontier, self.words)?, "frontier")?,
            self.gpu
                .buffer(state_bytes(frontier, self.words)?, "frontier")?,
        ];
        let next_len = self.gpu.buffer(4, "frontier length")?;
        let stats = self.gpu.buffer(STATS_WORDS * 4, "stats")?;
        let ctl = self.gpu.buffer(CTL_WORDS * 4, "level control")?;
        let grid = self.gpu.buffer(12, "dispatch grid")?;
        // SAFETY: nothing is queued
        unsafe {
            front[0]
                .slice_mut::<u64>(meta.init.len())
                .copy_from_slice(&meta.init);
            ctl.slice_mut::<u32>(CTL_WORDS).fill(0);
            let st = stats.slice_mut::<u32>(STATS_WORDS);
            st.fill(0);
            let init = init_pruned_stop(meta);
            st[6] = init.err as u32;
            st[7] = inv_key(init.inv);
        }
        let sym = if meta.ordered_gpu_frontier() {
            let cap = frontier.max(MIN_SYM_CANDS).min(u64::from(u32::MAX));
            let cap_usize = usize::try_from(cap)?;
            Some(MetalSymBufs {
                cand: self
                    .gpu
                    .buffer(state_bytes(cap, self.words)?, "symmetry candidates")?,
                cand_fp: self
                    .gpu
                    .buffer(cap_usize * 8, "symmetry candidate fingerprints")?,
                cand_key: self.gpu.buffer(cap_usize * 8, "symmetry candidate keys")?,
                cand_len: self.gpu.buffer(4, "symmetry candidate count")?,
                winners: self.gpu.buffer(cap_usize.max(1) * 4, "symmetry winners")?,
                span_stats: self.gpu.buffer(STATS_WORDS * 4, "symmetry span stats")?,
                cap,
            })
        } else {
            None
        };
        Ok(MetalBfsState {
            front,
            table,
            next_len,
            stats,
            ctl,
            grid,
            k,
            frontier,
            sym,
        })
    }

    fn submit_batch(
        &self,
        state: &MetalBfsState,
        first_level: u64,
        count: u64,
        n_init: u64,
        symmetry: bool,
        grow_at: u64,
        _front_at: u64,
    ) -> Result<InFlight> {
        let args = Args {
            n: n_init,
            next_cap: state.frontier,
            k: state.k,
            deadlock: u32::from(self.deadlock),
            dense: u32::from(self.dense),
            pad: 0,
        };
        let step_args = StepArgs {
            grow_at,
            group: self.group_u32,
            pad: 0,
        };
        let step_list = [
            Arg::Buf(&state.next_len),
            Arg::Buf(&state.stats),
            Arg::Buf(&state.ctl),
            Arg::Buf(&state.grid),
            Arg::Bytes(bytes_of(&step_args)),
        ];
        let mut b = self.gpu.batch()?;
        for level in first_level..first_level + count {
            let (cur, next) = (
                &state.front[(level % 2) as usize],
                &state.front[((level + 1) % 2) as usize],
            );
            let level_args = [
                Arg::Buf(cur),
                Arg::Buf(next),
                Arg::Buf(&state.next_len),
                Arg::Buf(&state.table),
                Arg::Buf(&state.stats),
                Arg::Bytes(args.bytes()),
                Arg::Buf(&state.ctl),
            ];
            if level == 0 && symmetry {
                b.dispatch(&self.seed_ordered, &level_args[..6], 1, 1);
            } else if level == 0 {
                b.dispatch(&self.seed, &level_args[..6], n_init, self.group);
            } else {
                b.dispatch_indirect(&self.expand, &level_args, &state.grid, 0, self.group);
            }
            b.dispatch(&self.step, &step_list, 1, 1);
        }
        Ok(b.commit())
    }

    fn wait_batch(&self, inflight: InFlight) -> Result<f64> {
        Ok(inflight.wait()?.gpu_s)
    }

    fn poll_stopped(&self, state: &MetalBfsState) -> Result<bool> {
        // SAFETY: aligned u32 that the GPU only transitions from 0 to nonzero during a segment
        Ok(unsafe { std::ptr::read_volatile(state.ctl.ptr::<u32>().add(CTL_STOPPED)) != 0 })
    }

    fn read_control(&self, state: &MetalBfsState) -> Result<BfsControl> {
        // SAFETY: called only after wait_batch when no other command writes ctl
        let c = unsafe { state.ctl.slice::<u32>(CTL_WORDS) };
        let pair = |i: usize| u64::from(c[i]) | (u64::from(c[i + 1]) << 32);
        Ok(BfsControl {
            n: u64::from(c[CTL_N]),
            stopped: u64::from(c[CTL_STOPPED]),
            depth: u64::from(c[CTL_DEPTH]),
            widest: u64::from(c[CTL_WIDEST]),
            snap_gen_all: pair(CTL_SNAP),
            snap_gen_in: pair(CTL_SNAP + 2),
        })
    }

    fn read_stats(&self, state: &MetalBfsState) -> Result<BfsStats> {
        let st = read_stats(&state.stats);
        Ok(BfsStats {
            gen_all: st.gen_all,
            gen_in: st.gen_in,
            added: st.added,
            err: st.err,
            inv: st.inv,
        })
    }

    fn grow_table(
        &self,
        state: &mut MetalBfsState,
        to: u64,
        added: u64,
    ) -> Result<Option<(u64, f64)>> {
        let nk = to.trailing_zeros();
        let moved = self.gpu.buffer(4, "rehash count")?;
        let bad = self.gpu.buffer(4, "rehash error")?;
        let mut b = self.gpu.batch()?;
        let grown = self.new_table(&mut b, nk)?;
        let ks = [state.k, nk];
        b.dispatch(
            &self.rehash,
            &[
                Arg::Buf(&state.table),
                Arg::Buf(&grown),
                Arg::Buf(&moved),
                Arg::Buf(&bad),
                Arg::Bytes(bytes_of(&ks)),
            ],
            1u64 << state.k,
            self.group,
        );
        let gpu_s = b.finish()?.gpu_s;
        // SAFETY: the rehash finished and nothing is queued
        let (m, e) = unsafe { (moved.slice::<u32>(1)[0], bad.slice::<u32>(1)[0]) };
        if e != 0 || u64::from(m) != added {
            bail!("growing the visited set moved {m} of {added} fingerprints (error {e})");
        }
        state.table = grown;
        state.k = nk;
        Ok(Some((1u64 << nk, gpu_s)))
    }

    fn grow_frontier(
        &self,
        _state: &mut MetalBfsState,
        _to: u64,
        _cur: usize,
        _n: u64,
    ) -> Result<Option<u64>> {
        Ok(None)
    }

    fn resume(&self, state: &mut MetalBfsState, ctl: &BfsControl, refill: bool) -> Result<()> {
        // SAFETY: nothing is queued
        unsafe {
            if refill {
                let w = state.stats.slice_mut::<u32>(STATS_WORDS);
                w[0] = ctl.snap_gen_all as u32;
                w[1] = (ctl.snap_gen_all >> 32) as u32;
                w[2] = ctl.snap_gen_in as u32;
                w[3] = (ctl.snap_gen_in >> 32) as u32;
                w[6] &= !(ERR_TABLE_FULL as u32);
            }
            state.ctl.slice_mut::<u32>(CTL_WORDS)[CTL_STOPPED] = 0;
            state.grid.slice_mut::<u32>(3).copy_from_slice(&[
                (ctl.n as u32).div_ceil(self.group_u32),
                1,
                1,
            ]);
        }
        Ok(())
    }

    fn eval_init(&self, init: &[u64]) -> Result<(Vec<u64>, Vec<u32>)> {
        eval_init_states(self.gpu, self.lib, self.words, init)
    }

    fn sym_cand_cap(&self, state: &MetalBfsState) -> u64 {
        state.sym.as_ref().map_or(0, |s| s.cap)
    }

    fn sym_expand_span(
        &self,
        state: &mut MetalBfsState,
        cur: usize,
        offset: u64,
        n: u64,
    ) -> Result<SymExpandResult> {
        let sym = state
            .sym
            .as_mut()
            .ok_or_else(|| eyre!("SYMMETRY staging buffers were not allocated"))?;
        // SAFETY: no command buffer is queued on these buffers
        unsafe {
            sym.cand_len.slice_mut::<u32>(1)[0] = 0;
            sym.span_stats.slice_mut::<u32>(STATS_WORDS).fill(0);
        }
        let args = SymExpandArgs {
            base_in: offset,
            n,
            cand_cap: sym.cap,
            k: state.k,
            deadlock: u32::from(self.deadlock),
        };
        let mut b = self.gpu.batch()?;
        b.dispatch(
            &self.expand_sym,
            &[
                Arg::Buf(&state.front[cur]),
                Arg::Buf(&sym.cand),
                Arg::Buf(&sym.cand_fp),
                Arg::Buf(&sym.cand_key),
                Arg::Buf(&sym.cand_len),
                Arg::Buf(&state.table),
                Arg::Buf(&sym.span_stats),
                Arg::Bytes(bytes_of(&args)),
            ],
            n,
            self.group.min(self.expand_sym.max_threads()),
        );
        let gpu_s = b.finish()?.gpu_s;
        let st = read_stats(&sym.span_stats);
        // SAFETY: the command buffer finished
        let n_cand = u64::from(unsafe { sym.cand_len.slice::<u32>(1)[0] });
        Ok(SymExpandResult {
            n_cand,
            gen_all: st.gen_all,
            gen_in: st.gen_in,
            err: st.err,
            inv: st.inv,
            gpu_s_nanos: (gpu_s * 1e9) as u64,
        })
    }

    fn sym_read_candidates(
        &self,
        state: &MetalBfsState,
        n_cand: u64,
    ) -> Result<(Vec<u64>, Vec<u64>)> {
        let sym = state
            .sym
            .as_ref()
            .ok_or_else(|| eyre!("SYMMETRY staging buffers were not allocated"))?;
        let n = usize::try_from(n_cand)?;
        // SAFETY: the expand command buffer finished and wrote `n` entries
        Ok(unsafe {
            (
                sym.cand_fp.slice::<u64>(n).to_vec(),
                sym.cand_key.slice::<u64>(n).to_vec(),
            )
        })
    }

    fn sym_commit_winners(
        &self,
        state: &mut MetalBfsState,
        next: usize,
        base_out: u64,
        winners: &[u32],
    ) -> Result<SymCommitResult> {
        let sym = state
            .sym
            .as_mut()
            .ok_or_else(|| eyre!("SYMMETRY staging buffers were not allocated"))?;
        if winners.is_empty() {
            return Ok(SymCommitResult::default());
        }
        let need_bytes = winners.len() * 4;
        if need_bytes > sym.winners.bytes {
            sym.winners = self.gpu.buffer(need_bytes, "symmetry winners")?;
        }
        // SAFETY: no command buffer is queued on these buffers
        unsafe {
            sym.winners
                .slice_mut::<u32>(winners.len())
                .copy_from_slice(winners);
            sym.span_stats.slice_mut::<u32>(STATS_WORDS).fill(0);
        }
        let args = SymCommitArgs {
            n_win: winners.len() as u64,
            base_out,
            next_cap: state.frontier,
            k: state.k,
            pad: 0,
        };
        let mut b = self.gpu.batch()?;
        b.dispatch(
            &self.sym_commit,
            &[
                Arg::Buf(&sym.cand),
                Arg::Buf(&sym.cand_fp),
                Arg::Buf(&sym.winners),
                Arg::Buf(&state.front[next]),
                Arg::Buf(&state.table),
                Arg::Buf(&sym.span_stats),
                Arg::Bytes(bytes_of(&args)),
            ],
            winners.len() as u64,
            self.group.min(self.sym_commit.max_threads()),
        );
        let gpu_s = b.finish()?.gpu_s;
        let st = read_stats(&sym.span_stats);
        Ok(SymCommitResult {
            added: st.added,
            err: st.err,
            inv: st.inv,
            gpu_s_nanos: (gpu_s * 1e9) as u64,
        })
    }
}

/// Compiles `model` and searches its state space
pub fn run(model: &Model, opts: &Options) -> Result<Outcome> {
    checks_pruned(&model.meta)?;
    let range = MIN_SLOTS_LOG2..=MAX_SLOTS_LOG2;
    if !range.contains(&opts.slots_log2) || !range.contains(&opts.max_slots_log2) {
        bail!(
            "the Metal visited set needs 2^{MIN_SLOTS_LOG2} to 2^{MAX_SLOTS_LOG2} slots, not 2^{} to 2^{}",
            opts.slots_log2,
            opts.max_slots_log2
        );
    }
    let n_init = model.init_states() as u64;
    if n_init > opts.frontier {
        return Err(eyre::Report::new(warpspec_gpu::CapacityLimit::new(
            warpspec_gpu::CapacityKind::FrontierOverflow,
            "frontier smaller than Init",
        )));
    }
    if opts.frontier > MAX_FRONTIER {
        bail!(
            "the Metal frontier holds at most 2^32 - 1 states, not {}",
            opts.frontier
        );
    }

    let gpu = Gpu::new()?;
    let t_compile = Instant::now();
    let lib = gpu.compile_cached(&model.source(), model.pipeline_cache.as_ref())?;
    let seed = gpu.kernel(&lib, "ws_seed")?;
    let seed_ordered = gpu.kernel(&lib, "ws_seed_ordered")?;
    let expand = gpu.kernel(&lib, "ws_expand")?;
    let expand_sym = gpu.kernel(&lib, "ws_expand_sym")?;
    let sym_commit = gpu.kernel(&lib, "ws_sym_commit")?;
    let step = gpu.kernel(&lib, "ws_step")?;
    let zero = gpu.kernel(&lib, "ws_zero")?;
    let rehash = gpu.kernel(&lib, "ws_rehash")?;
    let compile_s = t_compile.elapsed().as_secs_f64();
    let group = opts.group.min(expand.max_threads()).min(seed.max_threads());
    let group_u32 = u32::try_from(group)?;

    // a dense bitmap is a fixed table of 2^k slots, 2^(k+6) bits, which no state the model
    // reaches fills; the table's smallest size may hold more bits than the model's keys
    let dense =
        warpspec_gpu::dense::plain_key(&model.meta, opts.dense, 8u64 << opts.max_slots_log2);
    let (slots_log2, max_slots_log2) = match dense {
        Some(key) => {
            let k = key.bits().saturating_sub(6).max(MIN_SLOTS_LOG2);
            (k, k)
        }
        None => (opts.slots_log2, opts.max_slots_log2),
    };
    let t_setup = Instant::now();
    let dev = MetalBfs {
        gpu: &gpu,
        lib: &lib,
        seed,
        seed_ordered,
        expand,
        expand_sym,
        sym_commit,
        step,
        zero,
        rehash,
        words: model.meta.words,
        group,
        group_u32,
        deadlock: model.meta.check_deadlock,
        dense: dense.is_some(),
    };
    let cfg = PlainConfig {
        slots: 1u64 << slots_log2,
        max_slots: 1u64 << max_slots_log2,
        frontier: opts.frontier,
        max_frontier: opts.frontier,
        batch: opts.batch,
        grow_load: opts.grow_load,
        // k + 2 <= 26 <=> k <= 24 <=> slots < 1 << 25
        fourfold_below: 1 << 25,
        max_in_flight: 2,
        progress_every: PROGRESS_EVERY,
        levels: opts.levels,
        progress: opts.progress,
        log2_grows: true,
        log_post_level: true,
    };
    let out = run_plain(&dev, &model.meta, &cfg, t_setup)?;

    Ok(Outcome {
        totals: out.totals,
        device: out.device,
        seconds: out.seconds,
        compile_s,
        setup_s: out.setup_s,
        gpu_s: out.gpu_s,
        per_level: out.per_level,
        grows: out.table_grows,
        slots_log2: out.slots.trailing_zeros(),
        dense,
        stop: out.stop,
        opts: Options {
            group,
            ..opts.clone()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelMeta;

    /// State 0 has no successor and every other state steps to the next; no invariant fails
    const STEPPER: &str = "
constant uint PRUNED_PROPERTY = 0u;
constant uint PRUNED_TRUNCATED = 0u;

template <typename S>
uint successors(thread const State& st, thread S& sink) {
    if (st[0] == 0) {
        return 0;
    }
    sink.generated();
    State t;
    t[0] = st[0] + 1;
    sink.emit(t);
    return 1;
}

uint invariants_hold(thread const State& st) { return 0; }

ulong fingerprint(thread const State& st) { return (st[0] + 1) * 0x9e3779b97f4a7c15ul; }
";

    fn stepper() -> Model {
        Model {
            meta: ModelMeta {
                name: "stepper".into(),
                words: 1,
                init: vec![1],
                init_generated: 1,
                check_deadlock: true,
                invariant_names: Vec::new(),
                inv_eval_error: 1 << 30,
                inv_overflow: 1 << 29,
                liveness: None,
                runtime: None,
                pruned: Default::default(),
                init_at: Vec::new(),
                symmetry: false,
                view: false,
                view_init_error: false,
                inv_one_code: false,
                dense_key_bits: 0,
                int_bits: 64,
            },
            msl: STEPPER.to_string(),
            defines: Vec::new(),
            pipeline_cache: None,
        }
    }

    fn expand_after(gpu: &Gpu, lib: &crate::runtime::Library, err: u32) -> (Stats, u32, usize) {
        let k = MIN_SLOTS_LOG2;
        let kernel = gpu.kernel(lib, "ws_expand").expect("ws_expand");
        let cur = gpu.buffer(16, "cur").expect("cur");
        let next = gpu.buffer(16, "next").expect("next");
        let next_len = gpu.buffer(4, "next length").expect("next length");
        let table = gpu.buffer(8 << k, "table").expect("table");
        let stats = gpu.buffer(STATS_WORDS * 4, "stats").expect("stats");
        let ctl = gpu.buffer(CTL_WORDS * 4, "ctl").expect("ctl");
        // SAFETY: nothing is queued, and each slice fits its buffer
        unsafe {
            cur.slice_mut::<u64>(2).copy_from_slice(&[5, 0]);
            stats.slice_mut::<u32>(STATS_WORDS)[6] = err;
            ctl.slice_mut::<u32>(CTL_WORDS)[CTL_N] = 2;
        }
        let args = Args {
            n: 2,
            next_cap: 2,
            k,
            deadlock: 1,
            dense: 0,
            pad: 0,
        };
        let mut b = gpu.batch().expect("batch");
        b.dispatch(
            &kernel,
            &[
                Arg::Buf(&cur),
                Arg::Buf(&next),
                Arg::Buf(&next_len),
                Arg::Buf(&table),
                Arg::Buf(&stats),
                Arg::Bytes(args.bytes()),
                Arg::Buf(&ctl),
            ],
            2,
            32,
        );
        b.finish().expect("expand");
        // SAFETY: the command buffer finished
        let (len, used) = unsafe {
            (
                next_len.slice::<u32>(1)[0],
                table
                    .slice::<u32>(2 << k)
                    .iter()
                    .filter(|&&w| w != 0)
                    .count(),
            )
        };
        (read_stats(&stats), len, used)
    }

    #[test]
    fn a_full_metal_table_still_reports_a_deadlock() {
        let gpu = Gpu::new().expect("a Metal device");
        let lib = gpu.compile(&stepper().source()).expect("compile");

        let (st, len, used) = expand_after(&gpu, &lib, 0);
        assert_eq!(st.err, ERR_DEADLOCK);
        assert_eq!((st.gen_all, st.gen_in, st.added), (1, 1, 1));
        assert_eq!((len, used), (1, 2));

        let (st, len, used) = expand_after(&gpu, &lib, ERR_TABLE_FULL as u32);
        assert_eq!(st.err, ERR_TABLE_FULL | ERR_DEADLOCK);
        assert_eq!((st.gen_all, st.gen_in, st.added), (1, 1, 0));
        assert_eq!((len, used), (0, 0));
    }
}
