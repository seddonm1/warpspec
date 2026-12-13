//! The breadth-first search on NVIDIA GPUs: thin CUDA driver adapter over `warpspec-gpu`'s
//! shared plain BFS, device-resident `--compact`, and `--spill` orchestration.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use warpspec_gpu::abi::inv_code;
use warpspec_gpu::bfs::{
    BfsControl, BfsDevice, BfsStats, MIN_SYM_CANDS, PlainConfig, SymCommitResult, SymExpandResult,
    run_plain,
};
use warpspec_gpu::compact::{CompactDevice, DeviceCompactConfig, run_device_compact};
use warpspec_gpu::{checks_pruned, init_pruned_stats};
use warpspec_lir::meta::ViewMode;
use warpspec_ptx::abi::{
    CTL_DEPTH, CTL_N, CTL_SNAP, CTL_STOPPED, CTL_WIDEST, CTL_WORDS, FLAG_CSET, FLAG_DEADLOCK,
    FLAG_DEFER_INV, FLAG_DENSE,
};

pub use warpspec_gpu::abi::{
    ERR_DEADLOCK, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INVARIANT, ERR_SET_FULL, ERR_TABLE_FULL,
};
pub use warpspec_gpu::bfs::{
    BATCH, MAX_SLOTS, Next, first_fit, front_at, grow_at, grown_frontier, grown_slots, growth_sizes,
};
pub use warpspec_gpu::{Progress, SearchError, Totals};

use crate::compile::Kernels;
use crate::cset;
use crate::driver::{Arg, Buffer, Device, Driver, DriverError, Function, Image};
use crate::{Model, ModelMeta, Stop};

/// Threads a block
const BLOCK: u32 = 256;
/// Blocks a multiprocessor gets in a grid-stride launch whose size the host does not know
const BLOCKS_PER_SM: u32 = 16;

/// How to search, from the check's flags
#[derive(Clone, Debug)]
pub struct Options {
    /// The CUDA device to search on, numbered as the driver numbers them after
    /// CUDA_VISIBLE_DEVICES
    pub device: usize,
    /// Fingerprint table slots: the visited set, or with `compact` the level's table. The
    /// plain search's first table when `max_slots` is larger
    pub slots: u64,
    /// The most slots the plain search's table grows to; equal to `slots`, a fixed table
    pub max_slots: u64,
    /// States a frontier buffer holds, the plain search's first when `max_frontier` is
    /// larger
    pub frontier: u64,
    /// The most states the plain search's frontiers grow to; equal to `frontier`, fixed
    pub max_frontier: u64,
    /// Levels the plain search queues between reads of its control words
    pub batch: u32,
    /// Report a state with no successor as a deadlock: the cfg's CHECK_DEADLOCK, unless
    /// `--no-deadlock` turns it off
    pub deadlock: bool,
    /// Whether `--frontier` left the frontier free, so the search starts it no larger than
    /// two frontiers of the model's states fit in the device's memory beside the table
    /// (`ModelMeta::default_frontier`)
    pub fit_frontier: bool,
    /// Buckets of the compact visited set
    pub compact: Option<u64>,
    /// The spill tier behind the compact set
    pub spill: Option<SpillConfig>,
    /// Host threads the spill tier sorts and decodes with
    pub threads: usize,
    /// Per-level timings on stderr and in the report
    pub levels: bool,
    /// Called as each level starts with the depth, the states generated and distinct so far,
    /// and the states the level expands, for the live progress a long run shows; the plain
    /// search calls it once a batch, for the level the next batch starts with
    pub progress: Option<Progress>,
    /// Whether the plain search may keep a dense bitmap for a model whose one word is its own
    /// key ([`warpspec_gpu::dense::plain_key`]); `--no-dense-bitmap` keeps the table
    pub dense: bool,
}

/// `--spill` and the host memory it may fill before it writes files
#[derive(Clone, Debug)]
pub struct SpillConfig {
    pub dir: PathBuf,
    pub ram: u64,
}

/// A search that ran: its counts, or the error bits it stopped on
#[derive(Clone, Debug)]
pub struct Searched {
    pub totals: Totals,
    /// Why the search stopped early, if it did
    pub stop: Option<Stop>,
    /// The GPU's name
    pub device: String,
    /// Seconds loading the kernels and allocating
    pub setup_s: f64,
    /// Seconds searching
    pub seconds: f64,
    /// The search's own report: levels, compact set and spill tier
    pub extra: Value,
}

pub(crate) type R<T> = Result<T, SearchError>;

pub(crate) fn drv_err(e: DriverError) -> SearchError {
    if e.is_out_of_memory() {
        SearchError::Capacity(format!("the GPU has too little memory for the search: {e}"))
    } else {
        SearchError::Stopped(format!("CUDA: {e}"))
    }
}

/// The kernels of one loaded model
struct Fns {
    seed: Function,
    expand: Function,
    expand_sym: Option<Function>,
    sym_commit: Option<Function>,
    step: Function,
    rehash: Function,
    check: Function,
    filter: Function,
    vinsert: Function,
    fingerprints: Function,
    tr_eval: Function,
}

/// One CUDA device and the model's loaded kernels on it
pub(crate) struct Gpu {
    pub(crate) dev: Device,
    fns: Fns,
    /// Words a state
    pub(crate) w: usize,
    /// The level kernels' flags (`FLAG_DEADLOCK`)
    flags: u64,
    /// Blocks of a grid-stride launch that fill the device
    wide: u32,
}

/// Refuses a launch through a buffer smaller than the kernel reads or writes
fn fits(kernel: &str, bufs: &[(&Buffer, u64, usize)]) -> R<()> {
    for &(b, n, words) in bufs {
        let need = usize::try_from(n).ok().and_then(|n| n.checked_mul(words));
        if need.is_none_or(|need| b.len() < need) {
            return Err(SearchError::Stopped(format!(
                "{kernel}: a buffer of {} words is too small for {n} entries of {words} words",
                b.len()
            )));
        }
    }
    Ok(())
}

/// Where a level kernel checks its new states' invariants
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Defer {
    /// As it inserts them: the plain search, whose table is the visited set
    No,
    /// Later, through `Gpu::check`, once the visited set has dropped the states it holds
    Invariants,
}

impl Defer {
    fn flag(self) -> u64 {
        match self {
            Defer::No => 0,
            Defer::Invariants => FLAG_DEFER_INV,
        }
    }
}

/// What a level kernel's table is
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Visited {
    /// Open addressing over fingerprints, as every search but the dense plain one keeps
    Hashed,
    /// A bitmap of one bit per word of a one-word model whose word is its own key, `slots`
    /// words long ([`warpspec_gpu::dense`])
    Dense,
}

impl Visited {
    fn flag(self) -> u64 {
        match self {
            Visited::Hashed => 0,
            Visited::Dense => FLAG_DENSE,
        }
    }
}

fn grid(n: u64) -> u32 {
    n.div_ceil(u64::from(BLOCK)).clamp(1, u64::from(u32::MAX)) as u32
}

impl Gpu {
    fn open(kernels: &Kernels, opts: &Options) -> R<Self> {
        let drv = Driver::load().map_err(|e| SearchError::Device(e.to_string()))?;
        let dev = drv
            .device(opts.device)
            .map_err(|e| SearchError::Device(e.to_string()))?;
        let image = match (kernels.cubin(), kernels.ptx()) {
            (Some(c), _) => Image::cubin(c),
            (None, Some(p)) => Image::ptx(p),
            (None, None) => return Err(SearchError::Load("no kernels to load".into())),
        }
        .map_err(|e| SearchError::Load(e.to_string()))?;
        let module = dev
            .load_module(image)
            .map_err(|e| SearchError::Load(e.to_string()))?;
        let f = |name: &str| {
            module
                .function(name)
                .map_err(|e| SearchError::Load(e.to_string()))
        };
        let symmetry = kernels.model().meta.ordered_gpu_frontier();
        let fns = Fns {
            seed: f("ws_seed")?,
            expand: f("ws_expand")?,
            expand_sym: if symmetry {
                Some(f("ws_expand_sym")?)
            } else {
                None
            },
            sym_commit: if symmetry {
                Some(f("ws_sym_commit")?)
            } else {
                None
            },
            step: f("ws_step")?,
            rehash: f("ws_rehash")?,
            check: f("ws_check")?,
            filter: f("ws_filter")?,
            vinsert: f("ws_vinsert")?,
            fingerprints: f("ws_fingerprints")?,
            tr_eval: f("ws_tr_eval")?,
        };
        let sms = u32::try_from(dev.multiprocessors()).unwrap_or(1).max(1);
        Ok(Self {
            dev,
            fns,
            w: kernels.model().meta.words,
            flags: if opts.deadlock { FLAG_DEADLOCK } else { 0 },
            wide: sms.saturating_mul(BLOCKS_PER_SM),
        })
    }

    /// Evaluates `fingerprint` and `invariants_hold` on each state of `init` via `ws_tr_eval`
    pub(crate) fn eval_init(&self, init: &[u64]) -> R<(Vec<u64>, Vec<u32>)> {
        let n = init.len() / self.w.max(1);
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut cur = self.alloc(n as u64, self.w)?;
        cur.upload(init).map_err(drv_err)?;
        let fp = self.alloc(n as u64, 1)?;
        let code = self.alloc(n.div_ceil(2) as u64, 1)?;
        // SAFETY: ws_tr_eval(cur, n, fp, code), all 8 bytes; buffers match `n`
        unsafe {
            self.dev.launch(
                &self.fns.tr_eval,
                grid(n as u64),
                BLOCK,
                &[
                    Arg::Buf(&cur),
                    Arg::U64(n as u64),
                    Arg::Buf(&fp),
                    Arg::Buf(&code),
                ],
            )
        }
        .map_err(drv_err)?;
        self.dev.synchronize().map_err(drv_err)?;
        let fps = fp.download_prefix(n).map_err(drv_err)?;
        let raw = code.download_prefix(n.div_ceil(2)).map_err(drv_err)?;
        let codes = raw
            .iter()
            .flat_map(|&w| [w as u32, (w >> 32) as u32])
            .take(n)
            .collect();
        Ok((fps, codes))
    }

    pub(crate) fn alloc(&self, n: u64, words: usize) -> R<Buffer> {
        let len = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(words))
            .filter(|len| len.checked_mul(8).is_some())
            .ok_or_else(|| {
                SearchError::Capacity(format!(
                    "buffer of {n} entries of {words} words doesn't fit in memory"
                ))
            })?;
        self.dev.alloc(len).map_err(drv_err)
    }

    fn try_alloc(&self, n: u64, words: usize) -> R<Option<Buffer>> {
        match self.alloc(n, words) {
            Ok(b) => Ok(Some(b)),
            Err(SearchError::Capacity(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand(
        &self,
        seed: bool,
        cur: &Buffer,
        n: u64,
        next: &Buffer,
        next_len: &Buffer,
        next_cap: u64,
        table: &Buffer,
        slots: u64,
        stats: &Buffer,
        ctl: Option<&Buffer>,
        defer: Defer,
        visited: Visited,
    ) -> R<()> {
        let f = if seed {
            &self.fns.seed
        } else {
            &self.fns.expand
        };
        let w = self.w;
        fits(
            f.name(),
            &[
                (cur, n, w),
                (next, next_cap, w),
                (next_len, 1, 1),
                (table, slots, 1),
                (stats, 5, 1),
            ],
        )?;
        if let Some(c) = ctl {
            fits(f.name(), &[(c, CTL_WORDS as u64, 1)])?;
        }
        let blocks = match ctl {
            Some(_) => grid(n).min(self.wide),
            None => grid(n),
        };
        // SAFETY: arguments match cu/bfs.cuh parameters and every buffer passed `fits`
        unsafe {
            self.dev.launch(
                f,
                blocks,
                BLOCK,
                &[
                    Arg::Buf(cur),
                    Arg::U64(n),
                    Arg::Buf(next),
                    Arg::Buf(next_len),
                    Arg::U64(next_cap),
                    Arg::Buf(table),
                    Arg::U64(slots),
                    Arg::Buf(stats),
                    ctl.map_or(Arg::U64(0), Arg::Buf),
                    Arg::U64(self.flags | defer.flag() | visited.flag()),
                ],
            )
        }
        .map_err(drv_err)
    }

    fn step(
        &self,
        next_len: &Buffer,
        stats: &Buffer,
        ctl: &Buffer,
        grow_at: u64,
        front_at: u64,
    ) -> R<()> {
        fits(
            "ws_step",
            &[(next_len, 1, 1), (stats, 5, 1), (ctl, CTL_WORDS as u64, 1)],
        )?;
        // SAFETY: arguments match ws_step and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.step,
                1,
                1,
                &[
                    Arg::Buf(next_len),
                    Arg::Buf(stats),
                    Arg::Buf(ctl),
                    Arg::U64(grow_at),
                    Arg::U64(front_at),
                ],
            )
        }
        .map_err(drv_err)
    }

    pub(crate) fn check(&self, states: &Buffer, n: u64, stats: &Buffer) -> R<()> {
        if n == 0 {
            return Ok(());
        }
        fits("ws_check", &[(states, n, self.w), (stats, 5, 1)])?;
        // SAFETY: arguments match ws_check and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.check,
                grid(n).min(self.wide),
                BLOCK,
                &[Arg::Buf(states), Arg::U64(n), Arg::Buf(stats)],
            )
        }
        .map_err(drv_err)
    }

    fn rehash(
        &self,
        old: &Buffer,
        old_cap: u64,
        table: &Buffer,
        cap: u64,
        stats: &Buffer,
    ) -> R<()> {
        fits(
            "ws_rehash",
            &[(old, old_cap, 1), (table, cap, 1), (stats, 4, 1)],
        )?;
        // SAFETY: arguments match ws_rehash and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.rehash,
                grid(old_cap).min(self.wide),
                BLOCK,
                &[
                    Arg::Buf(old),
                    Arg::U64(old_cap),
                    Arg::Buf(table),
                    Arg::U64(cap),
                    Arg::Buf(stats),
                ],
            )
        }
        .map_err(drv_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn filter(
        &self,
        cand: &Buffer,
        n: u64,
        next: &Buffer,
        next_len: &Buffer,
        next_cap: u64,
        set: &Buffer,
        nb: u64,
        fstats: &Buffer,
    ) -> R<()> {
        let w = self.w;
        fits(
            "ws_filter",
            &[
                (cand, n, w),
                (next, next_cap, w),
                (next_len, 1, 1),
                (set, nb, cset::WORDS),
                (fstats, 4, 1),
            ],
        )?;
        // SAFETY: arguments match ws_filter and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.filter,
                grid(n),
                BLOCK,
                &[
                    Arg::Buf(cand),
                    Arg::U64(n),
                    Arg::Buf(next),
                    Arg::Buf(next_len),
                    Arg::U64(next_cap),
                    Arg::Buf(set),
                    Arg::U64(nb),
                    Arg::Buf(fstats),
                ],
            )
        }
        .map_err(drv_err)
    }

    pub(crate) fn vinsert(
        &self,
        cur: &Buffer,
        n: u64,
        set: &Buffer,
        nb: u64,
        fstats: &Buffer,
    ) -> R<()> {
        fits(
            "ws_vinsert",
            &[(cur, n, self.w), (set, nb, cset::WORDS), (fstats, 4, 1)],
        )?;
        // SAFETY: arguments match ws_vinsert and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.vinsert,
                grid(n),
                BLOCK,
                &[
                    Arg::Buf(cur),
                    Arg::U64(n),
                    Arg::Buf(set),
                    Arg::U64(nb),
                    Arg::Buf(fstats),
                ],
            )
        }
        .map_err(drv_err)
    }

    pub(crate) fn fingerprints(&self, states: &Buffer, n: u64, out: &Buffer) -> R<()> {
        fits("ws_fingerprints", &[(states, n, self.w), (out, n, 1)])?;
        // SAFETY: arguments match ws_fingerprints and passed `fits`
        unsafe {
            self.dev.launch(
                &self.fns.fingerprints,
                grid(n),
                BLOCK,
                &[Arg::Buf(states), Arg::U64(n), Arg::Buf(out)],
            )
        }
        .map_err(drv_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_sym(
        &self,
        cur: &Buffer,
        base_in: u64,
        n: u64,
        cand: &Buffer,
        cand_fp: &Buffer,
        cand_key: &Buffer,
        cand_len: &Buffer,
        cand_cap: u64,
        visited: Option<(&Buffer, u64)>,
        use_cset: bool,
        stats: &Buffer,
    ) -> R<()> {
        let f = self.fns.expand_sym.as_ref().ok_or_else(|| {
            SearchError::Load("ws_expand_sym kernel missing for SYMMETRY model".into())
        })?;
        let w = self.w;
        fits(
            f.name(),
            &[
                (cur, base_in.saturating_add(n), w),
                (cand, cand_cap, w),
                (cand_fp, cand_cap, 1),
                (cand_key, cand_cap, 1),
                (cand_len, 1, 1),
                (stats, 5, 1),
            ],
        )?;
        let (vis_arg, cap_or_nb) = match visited {
            Some((buf, cap)) => {
                let words = if use_cset { cset::WORDS } else { 1 };
                fits(f.name(), &[(buf, cap, words)])?;
                (Arg::Buf(buf), cap)
            }
            None => (Arg::U64(0), 0),
        };
        let flags = self.flags | if use_cset { FLAG_CSET } else { 0 };
        // SAFETY: arguments match ws_expand_sym in bfs.cuh / warpspec-ptx and passed `fits`
        unsafe {
            self.dev.launch(
                f,
                grid(n).min(self.wide),
                BLOCK,
                &[
                    Arg::Buf(cur),
                    Arg::U64(base_in),
                    Arg::U64(n),
                    Arg::Buf(cand),
                    Arg::Buf(cand_fp),
                    Arg::Buf(cand_key),
                    Arg::Buf(cand_len),
                    Arg::U64(cand_cap),
                    vis_arg,
                    Arg::U64(cap_or_nb),
                    Arg::Buf(stats),
                    Arg::U64(flags),
                ],
            )
        }
        .map_err(drv_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sym_commit(
        &self,
        cand: &Buffer,
        cand_fp: &Buffer,
        winners: &Buffer,
        n_win: u64,
        next: &Buffer,
        base_out: u64,
        next_cap: u64,
        table: Option<(&Buffer, u64)>,
        stats: &Buffer,
        defer: Defer,
    ) -> R<()> {
        if n_win == 0 {
            return Ok(());
        }
        let f = self.fns.sym_commit.as_ref().ok_or_else(|| {
            SearchError::Load("ws_sym_commit kernel missing for SYMMETRY model".into())
        })?;
        let w = self.w;
        fits(
            f.name(),
            &[
                (winners, n_win.div_ceil(2), 1),
                (next, next_cap, w),
                (stats, 5, 1),
            ],
        )?;
        let (tab_arg, cap) = match table {
            Some((buf, slots)) => {
                fits(f.name(), &[(buf, slots, 1)])?;
                (Arg::Buf(buf), slots)
            }
            None => (Arg::U64(0), 0),
        };
        // SAFETY: arguments match ws_sym_commit in bfs.cuh / warpspec-ptx and passed `fits`
        unsafe {
            self.dev.launch(
                f,
                grid(n_win).min(self.wide),
                BLOCK,
                &[
                    Arg::Buf(cand),
                    Arg::Buf(cand_fp),
                    Arg::Buf(winners),
                    Arg::U64(n_win),
                    Arg::Buf(next),
                    Arg::U64(base_out),
                    Arg::U64(next_cap),
                    tab_arg,
                    Arg::U64(cap),
                    Arg::Buf(stats),
                    Arg::U64(defer.flag()),
                ],
            )
        }
        .map_err(drv_err)
    }
}

/// Packs `u32` candidate indices into little-endian `u64` words for upload into a CUDA `Buffer`.
pub(crate) fn pack_u32s(vals: &[u32]) -> Vec<u64> {
    vals.chunks(2)
        .map(|c| {
            let lo = u64::from(c[0]);
            let hi = c.get(1).map_or(0, |&x| u64::from(x));
            lo | (hi << 32)
        })
        .collect()
}

/// What the plain search does after stopping with control words `ctl` and stats `st`, its
/// table of `slots` and frontiers of `frontier` able to grow to `max_slots` and `max_frontier`.
pub fn next(
    ctl: &[u64],
    st: &[u64],
    (slots, max_slots): (u64, u64),
    (frontier, max_frontier): (u64, u64),
) -> Next {
    let c = BfsControl {
        n: ctl[CTL_N],
        stopped: ctl[CTL_STOPPED],
        depth: ctl[CTL_DEPTH],
        widest: ctl[CTL_WIDEST],
        snap_gen_all: ctl[CTL_SNAP],
        snap_gen_in: ctl[CTL_SNAP + 1],
    };
    let s = BfsStats {
        gen_all: st[0],
        gen_in: st[1],
        added: st[2],
        err: st[3],
        inv: inv_code(st[4]),
    };
    warpspec_gpu::bfs::next(
        &c,
        &s,
        (slots, max_slots),
        (frontier, max_frontier),
        grow_at(slots, max_slots),
    )
}

/// Staging buffers allocated only when `meta.symmetry` is true for deterministic parent-order
/// orbit tie-breaking in plain BFS.
struct SymBufs {
    cand: Buffer,
    cand_fp: Buffer,
    cand_key: Buffer,
    cand_len: Buffer,
    winners: Buffer,
    span_stats: Buffer,
    cap: u64,
}

/// Buffers held by one CUDA plain BFS session.
struct PlainState {
    front: [Buffer; 2],
    table: Buffer,
    next_len: Buffer,
    stats: Buffer,
    ctl: Buffer,
    slots: u64,
    frontier: u64,
    sym: Option<SymBufs>,
}

/// Private adapter so `BfsDevice` associated types stay internal to `warpspec-cuda`, with what
/// the plain search's table is
struct CudaBfs<'g>(&'g Gpu, Visited);

impl BfsDevice for CudaBfs<'_> {
    type State = PlainState;
    type InFlight = ();
    type Error = SearchError;

    fn device_name(&self) -> String {
        self.0.dev.name().to_string()
    }

    fn is_capacity_error(err: &SearchError) -> bool {
        matches!(err, SearchError::Capacity(_))
    }

    fn stopped_error(msg: String) -> SearchError {
        SearchError::Stopped(msg)
    }

    fn capacity_limit_error(kind: warpspec_gpu::CapacityKind, message: String) -> SearchError {
        SearchError::CapacityLimit { kind, message }
    }

    fn init_state(&self, slots: u64, frontier: u64, meta: &ModelMeta) -> R<PlainState> {
        let sym = if meta.ordered_gpu_frontier() {
            let cap = frontier.max(MIN_SYM_CANDS).min(u64::from(u32::MAX));
            let mut sb = SymBufs {
                cand: self.0.alloc(cap, self.0.w)?,
                cand_fp: self.0.alloc(cap, 1)?,
                cand_key: self.0.alloc(cap, 1)?,
                cand_len: self.0.alloc(1, 1)?,
                winners: self.0.alloc(cap.div_ceil(2), 1)?,
                span_stats: self.0.alloc(5, 1)?,
                cap,
            };
            sb.cand_len.zero().map_err(drv_err)?;
            sb.span_stats.zero().map_err(drv_err)?;
            Some(sb)
        } else {
            None
        };
        let mut p = PlainState {
            front: [
                self.0.alloc(frontier, self.0.w)?,
                self.0.alloc(frontier, self.0.w)?,
            ],
            table: self.0.alloc(slots, 1)?,
            next_len: self.0.alloc(1, 1)?,
            stats: self.0.alloc(5, 1)?,
            ctl: self.0.alloc(CTL_WORDS as u64, 1)?,
            slots,
            frontier,
            sym,
        };
        for b in [&mut p.table, &mut p.next_len, &mut p.stats, &mut p.ctl] {
            b.zero().map_err(drv_err)?;
        }
        p.front[0].upload(&meta.init).map_err(drv_err)?;
        p.stats
            .upload_at(3, &init_pruned_stats(meta))
            .map_err(drv_err)?;
        self.0.dev.synchronize().map_err(drv_err)?;
        Ok(p)
    }

    fn submit_batch(
        &self,
        state: &PlainState,
        first_level: u64,
        count: u64,
        n_init: u64,
        _symmetry: bool,
        grow_at: u64,
        front_at: u64,
    ) -> R<()> {
        for level in first_level..first_level + count {
            let cur = &state.front[(level % 2) as usize];
            let next = &state.front[((level + 1) % 2) as usize];
            let (seed, n, ctl) = if level == 0 {
                (true, n_init, None)
            } else {
                (false, state.frontier, Some(&state.ctl))
            };
            self.0.expand(
                seed,
                cur,
                n,
                next,
                &state.next_len,
                state.frontier,
                &state.table,
                state.slots,
                &state.stats,
                ctl,
                Defer::No,
                self.1,
            )?;
            self.0
                .step(&state.next_len, &state.stats, &state.ctl, grow_at, front_at)?;
        }
        Ok(())
    }

    fn wait_batch(&self, _inflight: ()) -> R<f64> {
        Ok(0.0)
    }

    fn poll_stopped(&self, state: &PlainState) -> R<bool> {
        Ok(self.read_control(state)?.stopped != 0)
    }

    fn read_control(&self, state: &PlainState) -> R<BfsControl> {
        let c = state.ctl.download_prefix(CTL_WORDS).map_err(drv_err)?;
        Ok(BfsControl {
            n: c[CTL_N],
            stopped: c[CTL_STOPPED],
            depth: c[CTL_DEPTH],
            widest: c[CTL_WIDEST],
            snap_gen_all: c[CTL_SNAP],
            snap_gen_in: c[CTL_SNAP + 1],
        })
    }

    fn read_stats(&self, state: &PlainState) -> R<BfsStats> {
        let st = state.stats.download_prefix(5).map_err(drv_err)?;
        Ok(BfsStats {
            gen_all: st[0],
            gen_in: st[1],
            added: st[2],
            err: st[3],
            inv: inv_code(st[4]),
        })
    }

    fn read_progress_counts(&self, state: &PlainState, ctl: &BfsControl) -> R<(u64, u64)> {
        let distinct = state.stats.download_prefix(3).map_err(drv_err)?[2];
        Ok((ctl.snap_gen_all, distinct))
    }

    fn grow_table(&self, state: &mut PlainState, to: u64, added: u64) -> R<Option<(u64, f64)>> {
        let fit = first_fit(growth_sizes(state.slots, to), |s| self.0.try_alloc(s, 1))?;
        let Some((to, mut grown)) = fit else {
            return Ok(None);
        };
        grown.zero().map_err(drv_err)?;
        let mut moved = self.0.alloc(4, 1)?;
        moved.zero().map_err(drv_err)?;
        self.0
            .rehash(&state.table, state.slots, &grown, to, &moved)?;
        let m = moved.download_prefix(4).map_err(drv_err)?;
        if m != [added, 0, 0, 0] {
            return Err(SearchError::Stopped(format!(
                "checker error: growing the visited set from {} to {to} slots moved {} of {added} fingerprints ({} already there, error bits {})",
                state.slots, m[0], m[1], m[3]
            )));
        }
        state.table = grown;
        state.slots = to;
        Ok(Some((to, 0.0)))
    }

    fn grow_frontier(&self, state: &mut PlainState, to: u64, cur: usize, n: u64) -> R<Option<u64>> {
        let w = self.0.w;
        // Free the inactive frontier first so the new pair can reuse its memory.
        state.front[1 - cur] = self.0.alloc(1, w)?;
        let pair = |s| -> R<Option<[Buffer; 2]>> {
            Ok(match (self.0.try_alloc(s, w)?, self.0.try_alloc(s, w)?) {
                (Some(a), Some(b)) => Some([a, b]),
                _ => None,
            })
        };
        let Some((to, mut front)) = first_fit(growth_sizes(state.frontier, to), pair)? else {
            state.front[1 - cur] = self.0.alloc(state.frontier, w)?;
            return Ok(None);
        };
        let words = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(w))
            .ok_or_else(|| SearchError::Stopped(format!("a level of {n} states")))?;
        front[cur]
            .copy_from(&state.front[cur], words)
            .map_err(drv_err)?;
        state.front = front;
        state.frontier = to;
        Ok(Some(to))
    }

    fn resume(&self, state: &mut PlainState, ctl: &BfsControl, refill: bool) -> R<()> {
        if refill {
            state
                .stats
                .upload_at(0, &[ctl.snap_gen_all, ctl.snap_gen_in])
                .map_err(drv_err)?;
            let err = state.stats.download_prefix(4).map_err(drv_err)?[3];
            state
                .stats
                .upload_at(3, &[err & !ERR_TABLE_FULL])
                .map_err(drv_err)?;
        }
        state.ctl.upload_at(CTL_STOPPED, &[0]).map_err(drv_err)
    }

    fn eval_init(&self, init: &[u64]) -> R<(Vec<u64>, Vec<u32>)> {
        self.0.eval_init(init)
    }

    fn sym_cand_cap(&self, state: &PlainState) -> u64 {
        state.sym.as_ref().map_or(0, |s| s.cap)
    }

    fn sym_expand_span(
        &self,
        state: &mut PlainState,
        cur: usize,
        offset: u64,
        n: u64,
    ) -> R<SymExpandResult> {
        let sym = state.sym.as_mut().ok_or_else(|| {
            SearchError::Stopped("SYMMETRY staging buffers were not allocated".into())
        })?;
        sym.cand_len.zero().map_err(drv_err)?;
        sym.span_stats.zero().map_err(drv_err)?;
        self.0.expand_sym(
            &state.front[cur],
            offset,
            n,
            &sym.cand,
            &sym.cand_fp,
            &sym.cand_key,
            &sym.cand_len,
            sym.cap,
            Some((&state.table, state.slots)),
            false,
            &sym.span_stats,
        )?;
        let n_cand = sym.cand_len.download_prefix(1).map_err(drv_err)?[0];
        let st = sym.span_stats.download_prefix(5).map_err(drv_err)?;
        Ok(SymExpandResult {
            n_cand,
            gen_all: st[0],
            gen_in: st[1],
            err: st[3],
            inv: inv_code(st[4]),
            gpu_s_nanos: 0,
        })
    }

    fn sym_read_candidates(&self, state: &PlainState, n_cand: u64) -> R<(Vec<u64>, Vec<u64>)> {
        let sym = state.sym.as_ref().ok_or_else(|| {
            SearchError::Stopped("SYMMETRY staging buffers were not allocated".into())
        })?;
        let n = usize::try_from(n_cand)
            .map_err(|_| SearchError::Stopped(format!("candidate count overflow: {n_cand}")))?;
        let fps = sym.cand_fp.download_prefix(n).map_err(drv_err)?;
        let keys = sym.cand_key.download_prefix(n).map_err(drv_err)?;
        Ok((fps, keys))
    }

    fn sym_commit_winners(
        &self,
        state: &mut PlainState,
        next: usize,
        base_out: u64,
        winners: &[u32],
    ) -> R<SymCommitResult> {
        let sym = state.sym.as_mut().ok_or_else(|| {
            SearchError::Stopped("SYMMETRY staging buffers were not allocated".into())
        })?;
        let packed = pack_u32s(winners);
        if packed.len() > sym.winners.len() {
            sym.winners = self.0.alloc(packed.len() as u64, 1)?;
        }
        sym.winners.upload(&packed).map_err(drv_err)?;
        sym.span_stats.zero().map_err(drv_err)?;
        self.0.sym_commit(
            &sym.cand,
            &sym.cand_fp,
            &sym.winners,
            winners.len() as u64,
            &state.front[next],
            base_out,
            state.frontier,
            Some((&state.table, state.slots)),
            &sym.span_stats,
            Defer::No,
        )?;
        let st = sym.span_stats.download_prefix(5).map_err(drv_err)?;
        Ok(SymCommitResult {
            added: st[2],
            err: st[3],
            inv: inv_code(st[4]),
            gpu_s_nanos: 0,
        })
    }
}

/// Device-resident compact-set symmetry staging buffers.
struct CompactSymBufs {
    cand_fp: Buffer,
    cand_key: Buffer,
    winners: Buffer,
}

/// Device-resident compact-set adapter for `warpspec_gpu::compact::run_device_compact`.
struct CudaCompact<'g> {
    gpu: &'g Gpu,
    set: Buffer,
    table: Buffer,
    cur: Buffer,
    cand: Buffer,
    next: Buffer,
    cand_len: Buffer,
    next_len: Buffer,
    stats: Buffer,
    fstats: Buffer,
    slots: u64,
    frontier: u64,
    cands: u64,
    nb: u64,
    sym: Option<CompactSymBufs>,
}

impl<'g> CudaCompact<'g> {
    fn new(
        gpu: &'g Gpu,
        slots: u64,
        frontier: u64,
        cands: u64,
        nb: u64,
        symmetry: bool,
    ) -> R<Self> {
        let w = gpu.w;
        let sym = if symmetry {
            Some(CompactSymBufs {
                cand_fp: gpu.alloc(cands, 1)?,
                cand_key: gpu.alloc(cands, 1)?,
                winners: gpu.alloc(cands.div_ceil(2), 1)?,
            })
        } else {
            None
        };
        let mut c = Self {
            gpu,
            set: gpu.alloc(nb, cset::WORDS)?,
            table: gpu.alloc(slots, 1)?,
            cur: gpu.alloc(frontier, w)?,
            cand: gpu.alloc(cands, w)?,
            next: gpu.alloc(frontier, w)?,
            cand_len: gpu.alloc(1, 1)?,
            next_len: gpu.alloc(1, 1)?,
            stats: gpu.alloc(5, 1)?,
            fstats: gpu.alloc(4, 1)?,
            slots,
            frontier,
            cands,
            nb,
            sym,
        };
        for b in [
            &mut c.set,
            &mut c.table,
            &mut c.cur,
            &mut c.cand,
            &mut c.next,
            &mut c.cand_len,
            &mut c.next_len,
            &mut c.stats,
            &mut c.fstats,
        ] {
            b.zero().map_err(drv_err)?;
        }
        gpu.dev.synchronize().map_err(drv_err)?;
        Ok(c)
    }
}

impl CompactDevice for CudaCompact<'_> {
    type Error = SearchError;

    fn device_name(&self) -> String {
        self.gpu.dev.name().to_string()
    }

    fn stopped_error(msg: String) -> SearchError {
        SearchError::Stopped(msg)
    }

    fn capacity_limit_error(kind: warpspec_gpu::CapacityKind, message: String) -> SearchError {
        SearchError::CapacityLimit { kind, message }
    }

    fn seed_init(&mut self, meta: &ModelMeta) -> R<()> {
        self.cur.upload(&meta.init).map_err(drv_err)?;
        self.stats
            .upload_at(3, &init_pruned_stats(meta))
            .map_err(drv_err)
    }

    fn expand(&mut self, seed: bool, n: u64) -> R<()> {
        self.gpu.expand(
            seed,
            &self.cur,
            n,
            &self.cand,
            &self.cand_len,
            self.cands,
            &self.table,
            self.slots,
            &self.stats,
            None,
            Defer::Invariants,
            Visited::Hashed,
        )
    }

    fn read_expand_header(&self) -> R<(u64, u64)> {
        let n_cand = self.cand_len.download_prefix(1).map_err(drv_err)?[0];
        let err = self.stats.download_prefix(5).map_err(drv_err)?[3];
        Ok((n_cand, err))
    }

    fn zero_next_len(&mut self) -> R<()> {
        self.next_len.zero().map_err(drv_err)
    }

    fn filter(&mut self, n_cand: u64) -> R<u64> {
        self.gpu.filter(
            &self.cand,
            n_cand,
            &self.next,
            &self.next_len,
            self.frontier,
            &self.set,
            self.nb,
            &self.fstats,
        )?;
        Ok(self.next_len.download_prefix(1).map_err(drv_err)?[0])
    }

    fn check(&mut self, n_next: u64) -> R<()> {
        self.gpu.check(&self.next, n_next, &self.stats)
    }

    fn read_stats_pair(&self) -> R<([u64; 5], [u64; 4])> {
        let st = self.stats.download_prefix(5).map_err(drv_err)?;
        let f = self.fstats.download_prefix(4).map_err(drv_err)?;
        Ok((
            [st[0], st[1], st[2], st[3], st[4]],
            [f[0], f[1], f[2], f[3]],
        ))
    }

    fn vinsert(&mut self, n_next: u64) -> R<[u64; 4]> {
        self.gpu
            .vinsert(&self.next, n_next, &self.set, self.nb, &self.fstats)?;
        let f = self.fstats.download_prefix(4).map_err(drv_err)?;
        Ok([f[0], f[1], f[2], f[3]])
    }

    fn zero_table(&mut self) -> R<()> {
        self.table.zero().map_err(drv_err)
    }

    fn synchronize(&self) -> R<()> {
        self.gpu.dev.synchronize().map_err(drv_err)
    }

    fn swap_frontiers(&mut self) -> R<()> {
        std::mem::swap(&mut self.cur, &mut self.next);
        self.cand_len.zero().map_err(drv_err)
    }

    fn eval_init(&self, init: &[u64]) -> R<(Vec<u64>, Vec<u32>)> {
        self.gpu.eval_init(init)
    }

    fn sym_seed_to_next(&mut self, n_cand: u64) -> R<()> {
        if n_cand == 0 {
            return Ok(());
        }
        let words = usize::try_from(n_cand)
            .ok()
            .and_then(|n| n.checked_mul(self.gpu.w))
            .ok_or_else(|| SearchError::Stopped(format!("seed state count overflow: {n_cand}")))?;
        self.next.copy_from(&self.cand, words).map_err(drv_err)
    }

    fn sym_expand(&mut self, n: u64) -> R<()> {
        let sym = self.sym.as_ref().ok_or_else(|| {
            SearchError::Stopped("compact SYMMETRY buffers were not allocated".into())
        })?;
        self.gpu.expand_sym(
            &self.cur,
            0,
            n,
            &self.cand,
            &sym.cand_fp,
            &sym.cand_key,
            &self.cand_len,
            self.cands,
            Some((&self.set, self.nb)),
            true,
            &self.stats,
        )
    }

    fn sym_read_candidates(&self, n_cand: u64) -> R<(Vec<u64>, Vec<u64>)> {
        let sym = self.sym.as_ref().ok_or_else(|| {
            SearchError::Stopped("compact SYMMETRY buffers were not allocated".into())
        })?;
        let n = usize::try_from(n_cand)
            .map_err(|_| SearchError::Stopped(format!("candidate count overflow: {n_cand}")))?;
        let fps = sym.cand_fp.download_prefix(n).map_err(drv_err)?;
        let keys = sym.cand_key.download_prefix(n).map_err(drv_err)?;
        Ok((fps, keys))
    }

    fn sym_gather_and_check(&mut self, winners: &[u32]) -> R<()> {
        let sym = self.sym.as_mut().ok_or_else(|| {
            SearchError::Stopped("compact SYMMETRY buffers were not allocated".into())
        })?;
        let packed = pack_u32s(winners);
        if packed.len() > sym.winners.len() {
            sym.winners = self.gpu.alloc(packed.len() as u64, 1)?;
        }
        sym.winners.upload(&packed).map_err(drv_err)?;
        self.gpu.sym_commit(
            &self.cand,
            &sym.cand_fp,
            &sym.winners,
            winners.len() as u64,
            &self.next,
            0,
            self.frontier,
            None,
            &self.stats,
            Defer::No,
        )
    }
}

/// Searches the model `kernels` were compiled from with them, on CUDA device `opts.device`.
pub fn run(kernels: &Kernels, opts: &Options) -> R<Searched> {
    let model = kernels.model();
    if opts.compact.is_some() || opts.spill.is_some() {
        model
            .meta
            .refuse_under_view(ViewMode::Compact)
            .map_err(|why| SearchError::Stopped(why.into()))?;
    }
    if let Some(nb) = opts.compact {
        warpspec_gpu::compact::validate_buckets(nb)?;
    }
    if opts.slots == 0 || opts.max_slots < opts.slots || opts.max_slots > MAX_SLOTS {
        return Err(SearchError::Stopped(
            "--slots takes 1..=2^32 slots".to_string(),
        ));
    }
    if opts.frontier == 0 || opts.max_frontier < opts.frontier {
        return Err(SearchError::Stopped(
            "the frontier holds at least one state".to_string(),
        ));
    }
    if kernels.program() != crate::Program::Search {
        return Err(SearchError::Load(
            "the search needs the search kernels, not the simulation's".into(),
        ));
    }
    checks_pruned(&model.meta)?;
    let t_setup = Instant::now();
    let gpu = Gpu::open(kernels, opts)?;
    let device = gpu.dev.name().to_string();
    let budget = (gpu.dev.total_mem() as u64).saturating_sub(opts.slots.saturating_mul(8)) / 2;
    let frontier = if opts.fit_frontier {
        opts.frontier.min(model.meta.default_frontier(budget))
    } else {
        opts.frontier
    };
    let mut searched = match (opts.compact, &opts.spill) {
        (None, None) => plain(model, &gpu, opts, frontier, t_setup),
        (Some(nb), None) => compact(model, &gpu, opts, frontier, nb, t_setup),
        (Some(nb), Some(cfg)) => {
            crate::spill::run(model, gpu, opts, frontier, (nb, cfg), t_setup, device)
        }
        (None, Some(_)) => Err(SearchError::Stopped(
            "--spill keeps the hot tier of the visited set in the compact set; it needs --compact"
                .into(),
        )),
    }?;
    if searched.extra.get("frontier").is_none() {
        searched.extra["frontier"] = json!(frontier);
    }
    Ok(searched)
}

fn plain(model: &Model, gpu: &Gpu, opts: &Options, frontier: u64, t_setup: Instant) -> R<Searched> {
    // a dense bitmap is a fixed table of its words, which no state the model reaches fills
    let dense =
        warpspec_gpu::dense::plain_key(&model.meta, opts.dense, opts.max_slots.saturating_mul(8));
    let (slots, max_slots, visited) = match dense {
        Some(key) => (key.words(), key.words(), Visited::Dense),
        None => (opts.slots, opts.max_slots, Visited::Hashed),
    };
    let cfg = PlainConfig {
        slots,
        max_slots,
        frontier,
        max_frontier: opts.max_frontier,
        batch: opts.batch,
        grow_load: 0.5,
        fourfold_below: 1 << 26,
        max_in_flight: 1,
        progress_every: Duration::ZERO,
        levels: opts.levels,
        progress: opts.progress,
        log2_grows: false,
        log_post_level: false,
    };
    let out = run_plain(&CudaBfs(gpu, visited), &model.meta, &cfg, t_setup)?;
    let mut extra = json!({
        "slots": out.slots,
        "dense": dense.map(|k| json!({"bits": k.bits(), "bytes": k.bytes()})),
        "frontier": out.frontier,
        "table_grows": out.table_grows,
        "frontier_grows": out.frontier_grows,
        "frontier_restarts": out.frontier_restarts,
    });
    extra["levels"] = json!(out.per_level);
    Ok(Searched {
        totals: out.totals,
        stop: out.stop,
        device: out.device,
        setup_s: out.setup_s,
        seconds: out.seconds,
        extra,
    })
}

fn compact(
    model: &Model,
    gpu: &Gpu,
    opts: &Options,
    frontier: u64,
    nb: u64,
    t_setup: Instant,
) -> R<Searched> {
    let cands = frontier;
    if (model.meta.init_states() as u64) > frontier.min(cands) {
        return Err(SearchError::CapacityLimit {
            kind: warpspec_gpu::CapacityKind::FrontierOverflow,
            message: "frontier or candidate buffer smaller than Init".into(),
        });
    }
    let mut dev = CudaCompact::new(gpu, opts.slots, frontier, cands, nb, model.meta.symmetry)?;
    let cfg = DeviceCompactConfig {
        slots: opts.slots,
        frontier,
        cands,
        buckets: nb,
        levels: opts.levels,
        progress: opts.progress,
    };
    let out = run_device_compact(&mut dev, &model.meta, &cfg, t_setup)?;
    let mut extra = out.extra;
    extra["levels"] = json!(out.per_level);
    Ok(Searched {
        totals: out.totals,
        stop: out.stop,
        device: out.device,
        setup_s: out.setup_s,
        seconds: out.seconds,
        extra,
    })
}

/// The search's result, with `extra` and the per-level timings
pub(crate) fn finish(
    totals: Totals,
    stop: Option<Stop>,
    device: String,
    setup_s: f64,
    start: Instant,
    per_level: Vec<Value>,
    mut extra: Value,
) -> Searched {
    let seconds = start.elapsed().as_secs_f64();
    extra["levels"] = json!(per_level);
    Searched {
        totals,
        stop,
        device,
        setup_s,
        seconds,
        extra,
    }
}

#[cfg(test)]
mod tests {
    use warpspec_ptx::abi::{CTL_WORDS, STOP_DONE, STOP_PAUSE};

    use super::*;

    const ERR: usize = 3;

    fn ctl(stopped: u64, n: u64) -> [u64; CTL_WORDS] {
        let mut c = [0; CTL_WORDS];
        c[CTL_STOPPED] = stopped;
        c[CTL_N] = n;
        c
    }

    fn stats(added: u64, err: u64) -> [u64; 5] {
        let mut st = [0; 5];
        st[2] = added;
        st[ERR] = err;
        st
    }

    #[test]
    fn tables_grow_fourfold_then_twofold_up_to_their_limit() {
        assert_eq!(grown_slots(1 << 22, MAX_SLOTS), 1 << 24);
        assert_eq!(grown_slots(1 << 25, MAX_SLOTS), 1 << 27);
        assert_eq!(grown_slots(1 << 26, MAX_SLOTS), 1 << 27);
        assert_eq!(grown_slots(1 << 31, MAX_SLOTS), MAX_SLOTS);
        assert_eq!(grown_slots(MAX_SLOTS, MAX_SLOTS), MAX_SLOTS);
        assert_eq!(grown_slots(1 << 22, 3 << 22), 3 << 22);
        assert_eq!(grown_slots(1000, MAX_SLOTS), 4000);

        assert_eq!(grow_at(1 << 22, MAX_SLOTS), 1 << 21);
        assert_eq!(
            grow_at(1 << 22, 1 << 22),
            u64::MAX,
            "a fixed table never pauses"
        );
        assert_eq!(grow_at(1, 4), 0);
    }

    #[test]
    fn frontiers_grow_fourfold_once_a_level_reaches_a_quarter() {
        assert_eq!(front_at(1 << 20, 1 << 30), 1 << 18);
        assert_eq!(
            front_at(1 << 20, 1 << 20),
            u64::MAX,
            "a fixed frontier never pauses"
        );
        assert_eq!(front_at(2, 8), 1);
        assert_eq!(grown_frontier(1 << 20, 1 << 30), 1 << 22);
        assert_eq!(grown_frontier(1 << 29, 1 << 30), 1 << 30);
    }

    #[test]
    fn a_stopped_search_grows_refills_restarts_or_ends() {
        let free = |slots, frontier| ((slots, MAX_SLOTS), (frontier, 1u64 << 30));
        let (t, f) = free(1 << 22, 1 << 20);
        assert_eq!(
            next(&ctl(STOP_PAUSE, 10), &stats(1 << 21, 0), t, f),
            Next::Grow {
                table: true,
                frontier: false
            }
        );
        assert_eq!(
            next(&ctl(STOP_PAUSE, 1 << 18), &stats(5, 0), t, f),
            Next::Grow {
                table: false,
                frontier: true
            }
        );
        assert_eq!(
            next(&ctl(STOP_PAUSE, 1 << 19), &stats(1 << 22, 0), t, f),
            Next::Grow {
                table: true,
                frontier: true
            }
        );
        let full = stats(100, ERR_TABLE_FULL);
        assert_eq!(next(&ctl(STOP_DONE, 0), &full, t, f), Next::Refill);
        let fixed = ((1 << 22, 1 << 22), f);
        assert_eq!(
            next(&ctl(STOP_DONE, 0), &full, fixed.0, fixed.1),
            Next::Done
        );
        // A full table skipped invariant checks on dropped successors, so any spec error
        // recorded in the same level still needs a refill (or restart if the frontier also
        // overflowed) whenever capacity can grow.
        for err in [
            ERR_TABLE_FULL | ERR_INVARIANT,
            ERR_TABLE_FULL | ERR_DEADLOCK,
            ERR_TABLE_FULL | ERR_ENCODING,
        ] {
            assert_eq!(
                next(&ctl(STOP_DONE, 0), &stats(100, err), t, f),
                Next::Refill
            );
            assert_eq!(
                next(&ctl(STOP_DONE, 0), &stats(100, err), fixed.0, fixed.1),
                Next::Done
            );
        }
        for err in [
            ERR_FRONTIER_FULL,
            ERR_FRONTIER_FULL | ERR_TABLE_FULL,
            ERR_FRONTIER_FULL | ERR_TABLE_FULL | ERR_DEADLOCK,
            ERR_FRONTIER_FULL | ERR_TABLE_FULL | ERR_ENCODING,
            ERR_FRONTIER_FULL | ERR_TABLE_FULL | ERR_INVARIANT,
        ] {
            assert_eq!(
                next(&ctl(STOP_DONE, 0), &stats(9, err), t, f),
                Next::Restart
            );
            let at_max = (t, (1u64 << 30, 1u64 << 30));
            assert_eq!(
                next(&ctl(STOP_DONE, 0), &stats(9, err), at_max.0, at_max.1),
                Next::Done
            );
        }
        for err in [
            0,
            ERR_INVARIANT,
            ERR_DEADLOCK,
            ERR_FRONTIER_FULL | ERR_INVARIANT,
            ERR_FRONTIER_FULL | ERR_DEADLOCK,
        ] {
            assert_eq!(next(&ctl(STOP_DONE, 0), &stats(9, err), t, f), Next::Done);
        }
    }

    /// bfs.cuh and warpspec-ptx's kernels share the control words' layout and flags
    #[test]
    fn the_nvrtc_kernels_share_the_control_words() {
        for (name, v) in [
            ("WS_CTL_N", CTL_N as u64),
            ("WS_CTL_STOPPED", CTL_STOPPED as u64),
            ("WS_CTL_DEPTH", CTL_DEPTH as u64),
            ("WS_CTL_WIDEST", CTL_WIDEST as u64),
            ("WS_CTL_SNAP", CTL_SNAP as u64),
        ] {
            assert!(
                crate::KERNELS.contains(&format!("#define {name} {v}\n")),
                "{name}"
            );
        }
        for (name, v) in [
            ("WS_STOP_DONE", STOP_DONE),
            ("WS_STOP_PAUSE", STOP_PAUSE),
            ("WS_FLAG_DEADLOCK", FLAG_DEADLOCK),
            ("WS_FLAG_DEFER_INV", FLAG_DEFER_INV),
            ("WS_FLAG_CSET", FLAG_CSET),
            ("WS_ERR_INVARIANT", ERR_INVARIANT),
            ("WS_ERR_FRONTIER_FULL", ERR_FRONTIER_FULL),
            ("WS_ERR_ENCODING", ERR_ENCODING),
            ("WS_ERR_TABLE_FULL", ERR_TABLE_FULL),
            ("WS_ERR_DEADLOCK", ERR_DEADLOCK),
            ("WS_ERR_SET_FULL", ERR_SET_FULL),
            ("WS_ERR_ACTION", warpspec_gpu::abi::ERR_ACTION),
        ] {
            assert!(
                crate::KERNELS.contains(&format!("#define {name} {v}ull\n")),
                "{name}"
            );
        }
        assert!(!crate::KERNELS.contains("&& CHECK_DEADLOCK"));
        assert_eq!(CTL_WORDS, CTL_SNAP + 2);
    }
}
