// The BFS kernels, compiled after the prelude and the model. The model provides
//
//   template <typename S> uint successors(thread const State& s, thread S& sink);
//   uint invariants_hold(thread const State& s);   // 0, or the code of the first that fails
//   ulong fingerprint(thread const State& s);
//
// and `successors` calls sink.generated(), sink.emit(t) and sink.overflow(), the Sink of the
// Rust models, and sink.pruned(code) for a successor CONSTRAINT or ACTION_CONSTRAINT pruned
// that fails a check TLC still makes on it (the model's PRUNED_PROPERTY and PRUNED_TRUNCATED
// read the code). One thread expands one frontier state. Whether a state with no successor is a
// deadlock is the dispatch's `Args::deadlock`, not the model's CHECK_DEADLOCK, so
// --no-deadlock needs no other kernels
//
// Visited set: a power-of-two table of 2^k slots, each two write-once uints (hi, lo) that
// start at 0. Apple GPUs have no 64-bit compare-and-swap, so a 64-bit fingerprint is split
// over two 32-bit CAS targets, neither of which may be 0. The slot index fixes the top k bits
// of the key up to the probe window, so `hi` stores the top half relative to the slot, which
// is never 0 and leaves bit 31 free for the low half's bit 0; `lo` stores the other 31 bits
// with bit 31 set. Inserting CASes hi from 0, then lo from 0, and decides only from each
// word's permanent value, so every thread holding a key stops at the same slot and exactly
// one of them wins its lo: no spinning, no fences

constant uint MAX_PROBE = 1u << 16;

constant uint ERR_INVARIANT = 1;
constant uint ERR_FRONTIER_FULL = 2;
constant uint ERR_ENCODING = 4;
constant uint ERR_TABLE_FULL = 8;
constant uint ERR_DEADLOCK = 16;
constant uint ERR_ACTION = 512;

// stats words: generated (lo, hi), generated in model (lo, hi), added (lo, hi), error bits,
// max of (0xffffffff - failed invariant code)
constant uint ST_GEN_ALL = 0;
constant uint ST_GEN_IN = 2;
constant uint ST_ADDED = 4;
constant uint ST_ERR = 6;
constant uint ST_INV = 7;

/// A dispatch's scalar arguments
struct Args {
    ulong n;         // states in `cur`
    ulong next_cap;  // states `next` holds
    uint k;          // log2 of the table's slots
    uint deadlock;   // nonzero when a state with no successor is a deadlock
    // nonzero when the table is a dense bitmap keyed by a one-word state itself: the host sets
    // it only for a model whose fingerprint is a bijection of that word, so a bit stands for
    // exactly the state a fingerprint would
    uint dense;
    uint pad;
};

/// 0 = the key was present, 1 = this call added it, 2 = the probe window is full; `at` is
/// the key's slot unless the window is full. With an `err_word`, a dispatch's shared error
/// bits, it also gives 2 once another thread found the table full
inline uint ws_insert_at(device atomic_uint* t, uint k, ulong fp, thread ulong& at,
                         device atomic_uint* err_word = nullptr) {
    ulong mask = (1ul << k) - 1ul;
    ulong i = fp >> (64u - k);
    uint sh = 32u - k;
    uint hi32 = uint(fp >> 32);
    uint lo32 = uint(fp);
    uint lw = (lo32 >> 1) | 0x80000000u;
    uint low = (lo32 & 1u) << 31;
    // hi32 relative to slot i at distance d from home: ((P - 1 - d) << sh) + (hi32's low sh
    // bits) + 1, in 1 ..= P << sh <= 2^30 for k >= 18
    uint enc = ((MAX_PROBE - 1u) << sh) + (hi32 & ((1u << sh) - 1u)) + 1u;
    uint step = 1u << sh;
    for (uint d = 0; d < MAX_PROBE; d++) {
        // near full every probe walks most of the window, so a thread polls the shared bits
        // every 256 probes to stop with the rest; short probes never reach the load
        if (err_word != nullptr && (d & 255u) == 255u
            && (atomic_load_explicit(err_word, memory_order_relaxed) & ERR_TABLE_FULL) != 0) {
            return 2;
        }
        uint hw = enc | low;
        device atomic_uint* ph = t + 2 * i;
        uint cur = atomic_load_explicit(ph, memory_order_relaxed);
        while (cur == 0) {
            uint e = 0;
            if (atomic_compare_exchange_weak_explicit(ph, &e, hw, memory_order_relaxed, memory_order_relaxed)) {
                cur = hw;
            } else {
                cur = e;
            }
        }
        if (cur == hw) {
            device atomic_uint* pl = ph + 1;
            uint cl = atomic_load_explicit(pl, memory_order_relaxed);
            while (cl == 0) {
                uint e = 0;
                if (atomic_compare_exchange_weak_explicit(pl, &e, lw, memory_order_relaxed, memory_order_relaxed)) {
                    at = i;
                    return 1;
                }
                cl = e;
            }
            if (cl == lw) {
                at = i;
                return 0;
            }
        }
        i = (i + 1) & mask;
        enc -= step;
    }
    return 2;
}

/// ws_insert_at for a caller that needs no slot
inline uint ws_insert(device atomic_uint* t, uint k, ulong fp,
                      device atomic_uint* err_word = nullptr) {
    ulong at;
    return ws_insert_at(t, k, fp, at, err_word);
}

/// Read-only probe of the visited table; must only run while no thread inserts into `t`.
/// Returns true if `fp` is already present within the probe window.
inline bool ws_contains(device atomic_uint* t, uint k, ulong fp) {
    ulong mask = (1ul << k) - 1ul;
    ulong i = fp >> (64u - k);
    uint sh = 32u - k;
    uint hi32 = uint(fp >> 32);
    uint lo32 = uint(fp);
    uint lw = (lo32 >> 1) | 0x80000000u;
    uint low = (lo32 & 1u) << 31;
    uint enc = ((MAX_PROBE - 1u) << sh) + (hi32 & ((1u << sh) - 1u)) + 1u;
    uint step = 1u << sh;
    for (uint d = 0; d < MAX_PROBE; d++) {
        uint hw = enc | low;
        uint cur = atomic_load_explicit(t + 2 * i, memory_order_relaxed);
        if (cur == 0) {
            return false;
        }
        if (cur == hw && atomic_load_explicit(t + 2 * i + 1, memory_order_relaxed) == lw) {
            return true;
        }
        i = (i + 1) & mask;
        enc -= step;
    }
    return false;
}

/// Sets the bit of the one-word state `key` in the dense bitmap `t`, the 2^(k+1) uints of a
/// table of 2^k slots: 0 = it was set already, 1 = this call set it, 2 = the key lies past the
/// bitmap, which only a bitmap sized below the model's packed width meets and which stops the
/// search as a full table does. Every key, 0 included, is a state: no word value is reserved
inline uint ws_dense_insert(device atomic_uint* t, uint k, ulong key) {
    ulong w = key >> 5;
    if (w >= (2ul << k)) {
        return 2;
    }
    uint mask = 1u << uint(key & 31ul);
    uint old = atomic_fetch_or_explicit(t + w, mask, memory_order_relaxed);
    return (old & mask) == 0u ? 1u : 0u;
}

/// A 64-bit counter kept as two uints: an add that wraps the low word carries into the high
inline void ws_add64(device atomic_uint* p, uint v) {
    if (v != 0) {
        uint old = atomic_fetch_add_explicit(p, v, memory_order_relaxed);
        if (old + v < old) {
            atomic_fetch_add_explicit(p + 1, 1u, memory_order_relaxed);
        }
    }
}

/// Adds a full 64-bit `ulong` value into a two-uint counter with carry (no silent u32 wrap)
inline void ws_add64_u64(device atomic_uint* p, ulong v) {
    uint lo = uint(v);
    uint hi = uint(v >> 32);
    if (lo != 0) {
        uint old = atomic_fetch_add_explicit(p, lo, memory_order_relaxed);
        if (old + lo < old) {
            hi += 1u;
        }
    }
    if (hi != 0) {
        atomic_fetch_add_explicit(p + 1, hi, memory_order_relaxed);
    }
}

/// The single emit site: insert the fingerprint, and on a new state check the invariants and
/// append it to the next frontier
struct DevSink {
    device atomic_uint* table;
    device ulong* next;
    device atomic_uint* next_len;
    device atomic_uint* stats;
    ulong next_cap;
    uint k;
    // `table` is a dense bitmap keyed by the state's one word
    uint dense;
    ulong gen_all;
    ulong gen_in;
    ulong added;
    uint err;
    // the lowest nonzero invariant code this thread saw
    uint inv;

    void generated() {
        gen_all += 1;
    }

    void overflow() {
        err |= ERR_ENCODING;
    }

    // a pruned successor is never inserted, but its failed checks stop the search as a kept
    // state's do; a PROPERTY conjunct is the liveness pass's
    void pruned(uint code) {
        if (PRUNED_TRUNCATED != 0u && code == PRUNED_TRUNCATED) {
            err |= ERR_ENCODING;
        } else if ((code & PRUNED_PROPERTY) == 0u) {
            err |= ERR_INVARIANT;
            inv = inv == 0 ? code : min(inv, code);
        }
    }

    void emit(thread const State& s) {
        gen_in += 1;
        // a full table already stopped the level, and near full each probe walks the whole
        // window. A full frontier does not stop the probes: a new state past it still has its
        // invariants checked, and a failed one outranks the full frontier
        if ((err & ERR_TABLE_FULL) != 0) {
            return;
        }
#if WS_W == 1
        uint r = dense != 0 ? ws_dense_insert(table, k, s[0])
                            : ws_insert(table, k, fingerprint(s), stats + ST_ERR);
#else
        uint r = ws_insert(table, k, fingerprint(s), stats + ST_ERR);
#endif
        if (r == 2) {
            err |= ERR_TABLE_FULL;
            // published now rather than at the flush, so every other SIMD group stops probing
            atomic_fetch_or_explicit(stats + ST_ERR, ERR_TABLE_FULL, memory_order_relaxed);
            return;
        }
        if (r == 0) {
            return;
        }
        added += 1;
        // the compact search defines WS_DEFER_INV and checks new states with ws_ccheck once
        // the visited set has dropped the ones it holds: under a SYMMETRY a state whose orbit
        // was visited may break an invariant the visited member holds, and TLC never checks it
#ifndef WS_DEFER_INV
        uint c = invariants_hold(s);
        if (c != 0) {
            err |= ERR_INVARIANT;
            inv = inv == 0 ? c : min(inv, c);
        }
#endif
        uint at = atomic_fetch_add_explicit(next_len, 1u, memory_order_relaxed);
        if (ulong(at) < next_cap) {
            ws_store(next + ulong(at) * WS_W, s);
        } else {
            err |= ERR_FRONTIER_FULL;
        }
    }
};

/// SIMD-reduces a thread's counters and adds them into `stats` from one lane; every thread of
/// the SIMD group must reach this
inline void ws_flush(device atomic_uint* stats, thread const DevSink& s) {
    if (simd_any((s.gen_all | s.gen_in | s.added) >= (1ul << 26))) {
        ws_add64_u64(stats + ST_GEN_ALL, s.gen_all);
        ws_add64_u64(stats + ST_GEN_IN, s.gen_in);
        ws_add64_u64(stats + ST_ADDED, s.added);
    } else {
        uint a = simd_sum(uint(s.gen_all));
        uint b = simd_sum(uint(s.gen_in));
        uint c = simd_sum(uint(s.added));
        if (simd_is_first()) {
            ws_add64(stats + ST_GEN_ALL, a);
            ws_add64(stats + ST_GEN_IN, b);
            ws_add64(stats + ST_ADDED, c);
        }
    }
    uint e = simd_or(s.err);
    uint m = simd_max(s.inv == 0 ? 0u : 0xffffffffu - s.inv);
    if (simd_is_first()) {
        if (e != 0) {
            atomic_fetch_or_explicit(stats + ST_ERR, e, memory_order_relaxed);
        }
        if (m != 0) {
            atomic_fetch_max_explicit(stats + ST_INV, m, memory_order_relaxed);
        }
    }
}

inline DevSink ws_sink(device atomic_uint* table, device ulong* next, device atomic_uint* next_len,
                       device atomic_uint* stats, constant Args& a) {
    DevSink s;
    s.table = table;
    s.next = next;
    s.next_len = next_len;
    s.stats = stats;
    s.next_cap = a.next_cap;
    s.k = a.k;
    s.dense = a.dense;
    s.gen_all = 0;
    s.gen_in = 0;
    s.added = 0;
    s.err = 0;
    s.inv = 0;
    return s;
}

/// Inserts the initial states in `cur` and appends the new ones to `next`
kernel void ws_seed(
    device const ulong* cur [[buffer(0)]],
    device ulong* next [[buffer(1)]],
    device atomic_uint* next_len [[buffer(2)]],
    device atomic_uint* table [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant Args& a [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    DevSink sink = ws_sink(table, next, next_len, stats, a);
    if (ulong(tid) < a.n) {
        State s = ws_load(cur + ulong(tid) * WS_W);
        sink.emit(s);
    }
    ws_flush(stats, sink);
}

/// ws_seed on one thread, in Init's order. Under SYMMETRY the state a search keeps for an
/// orbit is the one it expands, and its successors, and so the generated count, can differ
/// from another member's; TLC keeps the first Init lists, which parallel threads would race for
kernel void ws_seed_ordered(
    device const ulong* cur [[buffer(0)]],
    device ulong* next [[buffer(1)]],
    device atomic_uint* next_len [[buffer(2)]],
    device atomic_uint* table [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant Args& a [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    DevSink sink = ws_sink(table, next, next_len, stats, a);
    if (tid == 0) {
        for (ulong i = 0; i < a.n; i++) {
            State s = ws_load(cur + i * WS_W);
            sink.emit(s);
        }
    }
    ws_flush(stats, sink);
}

// the control words ws_step keeps between levels: the states in `cur`, whether the search
// has stopped (1) or paused for the host to grow the table (2), the depth and widest level
// so far, and the generated counters as they stood before the level `cur` holds
constant uint CTL_N = 0;
constant uint CTL_STOPPED = 1;
constant uint CTL_DEPTH = 2;
constant uint CTL_WIDEST = 3;
constant uint CTL_SNAP = 4;
constant uint STOP_DONE = 1;
constant uint STOP_PAUSE = 2;

/// ws_step's scalar arguments
struct StepArgs {
    ulong grow_at;  // pause once the table holds this many states
    uint group;     // threads per threadgroup of ws_expand
    uint pad;
};

/// Expands every state of `cur` (one BFS level, `ctl[CTL_N]` states) into `next`
kernel void ws_expand(
    device const ulong* cur [[buffer(0)]],
    device ulong* next [[buffer(1)]],
    device atomic_uint* next_len [[buffer(2)]],
    device atomic_uint* table [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant Args& a [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    DevSink sink = ws_sink(table, next, next_len, stats, a);
    // once the table filled, the level's counts are dropped and it runs again or the search
    // stops, so the sink skips the rest of its probes; the successors still run, since a
    // deadlock or a pruned check found here outranks the full table
    sink.err = atomic_load_explicit(stats + ST_ERR, memory_order_relaxed) & ERR_TABLE_FULL;
    if (tid < ctl[CTL_N]) {
        State s = ws_load(cur + ulong(tid) * WS_W);
        if (successors(s, sink) == 0 && a.deadlock != 0) {
            sink.err |= ERR_DEADLOCK;
        }
    }
    ws_flush(stats, sink);
}

/// Between two levels, on one thread: takes the level `next_len` counted as the next one's
/// `cur`, unless an error or an empty level stopped the search, and writes the threadgroups
/// the next ws_expand dispatches, 0 once stopped. The host's level loop, moved to the GPU so
/// that one command buffer can hold many levels
///
/// A stop leaves `ctl[CTL_N]` and `next_len` as the last level left them, so that after a
/// table that filled mid-level the host can grow it and run that level again. Past
/// `grow_at` states the step still takes the next level but pauses before it, for the host
/// to grow the table first
kernel void ws_step(
    device atomic_uint* next_len [[buffer(0)]],
    device atomic_uint* stats [[buffer(1)]],
    device uint* ctl [[buffer(2)]],
    device uint* grid [[buffer(3)]],
    constant StepArgs& a [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) {
        return;
    }
    grid[1] = 1;
    grid[2] = 1;
    uint n = atomic_load_explicit(next_len, memory_order_relaxed);
    uint err = atomic_load_explicit(stats + ST_ERR, memory_order_relaxed);
    if (ctl[CTL_STOPPED] != 0 || err != 0 || n == 0) {
        if (ctl[CTL_STOPPED] == 0) {
            ctl[CTL_STOPPED] = STOP_DONE;
        }
        grid[0] = 0;
        return;
    }
    ctl[CTL_N] = n;
    ctl[CTL_DEPTH] += 1;
    ctl[CTL_WIDEST] = max(ctl[CTL_WIDEST], n);
    for (uint i = 0; i < 4; i++) {
        ctl[CTL_SNAP + i] = atomic_load_explicit(stats + i, memory_order_relaxed);
    }
    atomic_store_explicit(next_len, 0u, memory_order_relaxed);
    ulong added = ulong(atomic_load_explicit(stats + ST_ADDED, memory_order_relaxed))
        | (ulong(atomic_load_explicit(stats + ST_ADDED + 1, memory_order_relaxed)) << 32);
    if (added >= a.grow_at) {
        ctl[CTL_STOPPED] = STOP_PAUSE;
        grid[0] = 0;
    } else {
        // in 64 bits, so a count near 2^32 cannot wrap to no threadgroups
        grid[0] = uint((ulong(n) + ulong(a.group) - 1ul) / ulong(a.group));
    }
}

/// Moves every fingerprint of the `old_k` table `old` into the `k` table `t`. A slot's
/// words and index give back its whole fingerprint: `hi` encodes the distance from the
/// key's home slot, whose index is the key's top `old_k` bits. Counts the keys moved in
/// `moved` and sets bit 0 of `bad` when one cannot be placed or was already there
kernel void ws_rehash(
    device const uint* old [[buffer(0)]],
    device atomic_uint* t [[buffer(1)]],
    device atomic_uint* moved [[buffer(2)]],
    device atomic_uint* bad [[buffer(3)]],
    constant uint2& ks [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint old_k = ks.x;
    uint k = ks.y;
    ulong i = ulong(gid);
    uint add = 0;
    if (i < (1ul << old_k)) {
        uint hi = old[2 * i];
        uint lo = old[2 * i + 1];
        if (hi != 0) {
            uint sh = 32u - old_k;
            uint enc = (hi & 0x7fffffffu) - 1u;
            uint d = (MAX_PROBE - 1u) - (enc >> sh);
            ulong home = (i - ulong(d)) & ((1ul << old_k) - 1ul);
            uint hi32 = uint(home << sh) | (enc & ((1u << sh) - 1u));
            uint lo32 = ((lo & 0x7fffffffu) << 1) | (hi >> 31);
            ulong fp = (ulong(hi32) << 32) | ulong(lo32);
            if (ws_insert(t, k, fp) == 1) {
                add = 1;
            } else {
                atomic_fetch_or_explicit(bad, 1u, memory_order_relaxed);
            }
        }
    }
    uint c = simd_sum(add);
    if (simd_is_first() && c != 0) {
        atomic_fetch_add_explicit(moved, c, memory_order_relaxed);
    }
}

/// Clears `n` 16-byte blocks: the table is cleared on the GPU, which is faster than the host
/// and leaves its pages mapped for the GPU before the search starts
kernel void ws_zero(
    device uint4* p [[buffer(0)]],
    constant ulong& n [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (ulong(tid) < n) {
        p[tid] = uint4(0u);
    }
}

/// Evaluates `fingerprint` and `invariants_hold` on each state of `cur`, so the host can
/// resolve a depth-0 failure to the first failing initial state in Init's order
kernel void ws_init_eval(
    device const ulong* cur [[buffer(0)]],
    device ulong* fp [[buffer(1)]],
    device uint* code [[buffer(2)]],
    constant ulong& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (ulong(tid) < n) {
        State s = ws_load(cur + ulong(tid) * WS_W);
        fp[tid] = fingerprint(s);
        code[tid] = invariants_hold(s);
    }
}

/// Scalar arguments for `ws_expand_sym`
struct SymExpandArgs {
    ulong base_in;
    ulong n;
    ulong cand_cap;
    uint k;
    uint deadlock;
};

/// Sink for deterministic SYMMETRY span expansion against the read-only visited table
struct SymSink {
#if WS_VIEW_ACTIONS
    thread const State* source;
#endif
    device atomic_uint* table;
    device ulong* cand;
    device ulong* cand_fp;
    device ulong* cand_key;
    device atomic_uint* cand_len;
    ulong cand_cap;
    uint k;
    uint parent;
    uint ord;
    ulong gen_all;
    ulong gen_in;
    uint err;
    uint inv;

    void generated() {
        gen_all += 1;
    }

    void overflow() {
        err |= ERR_ENCODING;
    }

    void pruned(uint code) {
        if (PRUNED_TRUNCATED != 0u && code == PRUNED_TRUNCATED) {
            err |= ERR_ENCODING;
        } else if ((code & PRUNED_PROPERTY) == 0u) {
            err |= ERR_INVARIANT;
            inv = inv == 0 ? code : min(inv, code);
        }
    }

    void emit(thread const State& s) {
        gen_in += 1;
#if WS_VIEW_ACTIONS
        // Every real edge, including a hit in the read-only visited table.
        if (!ws_actions_ok(*source, s)) {
            err |= ERR_ACTION;
        }
#endif
        ulong fp = fingerprint(s);
        if (ws_contains(table, k, fp)) {
            return;
        }
        uint my_ord = ord;
        if (ord < 0xffffffffu) {
            ord += 1;
        }
        if ((err & ERR_FRONTIER_FULL) != 0
            || ulong(atomic_load_explicit(cand_len, memory_order_relaxed)) >= cand_cap) {
            err |= ERR_FRONTIER_FULL;
            return;
        }
        uint at = atomic_fetch_add_explicit(cand_len, 1u, memory_order_relaxed);
        if (ulong(at) < cand_cap) {
            ws_store(cand + ulong(at) * WS_W, s);
            cand_fp[at] = fp;
            cand_key[at] = (ulong(parent) << 32) | ulong(my_ord);
        } else {
            err |= ERR_FRONTIER_FULL;
        }
    }
};

/// Expands `cur[base_in..base_in + n]` under SYMMETRY against the read-only visited table,
/// tagging non-visited candidates with `(local_parent << 32) | ord`
kernel void ws_expand_sym(
    device const ulong* cur [[buffer(0)]],
    device ulong* cand [[buffer(1)]],
    device ulong* cand_fp [[buffer(2)]],
    device ulong* cand_key [[buffer(3)]],
    device atomic_uint* cand_len [[buffer(4)]],
    device atomic_uint* table [[buffer(5)]],
    device atomic_uint* stats [[buffer(6)]],
    constant SymExpandArgs& a [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    SymSink sink;
    sink.table = table;
    sink.cand = cand;
    sink.cand_fp = cand_fp;
    sink.cand_key = cand_key;
    sink.cand_len = cand_len;
    sink.cand_cap = a.cand_cap;
    sink.k = a.k;
    sink.parent = tid;
    sink.ord = 0;
    sink.gen_all = 0;
    sink.gen_in = 0;
    sink.err = 0;
    sink.inv = 0;
    if (ulong(tid) < a.n) {
        State s = ws_load(cur + (a.base_in + ulong(tid)) * WS_W);
#if WS_VIEW_ACTIONS
        sink.source = &s;
#endif
        if (successors(s, sink) == 0 && a.deadlock != 0) {
            sink.err |= ERR_DEADLOCK;
        }
    }
    if (simd_any((sink.gen_all | sink.gen_in) >= (1ul << 26))) {
        ws_add64_u64(stats + ST_GEN_ALL, sink.gen_all);
        ws_add64_u64(stats + ST_GEN_IN, sink.gen_in);
    } else {
        uint ga = simd_sum(uint(sink.gen_all));
        uint gi = simd_sum(uint(sink.gen_in));
        if (simd_is_first()) {
            ws_add64(stats + ST_GEN_ALL, ga);
            ws_add64(stats + ST_GEN_IN, gi);
        }
    }
    uint e = simd_or(sink.err);
    uint m = simd_max(sink.inv == 0 ? 0u : 0xffffffffu - sink.inv);
    if (simd_is_first()) {
        if (e != 0) {
            atomic_fetch_or_explicit(stats + ST_ERR, e, memory_order_relaxed);
        }
        if (m != 0) {
            atomic_fetch_max_explicit(stats + ST_INV, m, memory_order_relaxed);
        }
    }
}

/// Scalar arguments for `ws_sym_commit`
struct SymCommitArgs {
    ulong n_win;
    ulong base_out;
    ulong next_cap;
    uint k;
    uint pad;
};

/// Commits deduplicated, parent-ordered SYMMETRY winners `winners[0..n_win]` into `table`,
/// checks invariants (unless `WS_DEFER_INV`), and stores them directly at `next[base_out + tid]`
kernel void ws_sym_commit(
    device const ulong* cand [[buffer(0)]],
    device const ulong* cand_fp [[buffer(1)]],
    device const uint* winners [[buffer(2)]],
    device ulong* next [[buffer(3)]],
    device atomic_uint* table [[buffer(4)]],
    device atomic_uint* stats [[buffer(5)]],
    constant SymCommitArgs& a [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    uint added = 0;
    uint err = 0;
    uint inv = 0;
    if (ulong(tid) < a.n_win) {
        uint src = winners[tid];
        State s = ws_load(cand + ulong(src) * WS_W);
        uint r = ws_insert(table, a.k, cand_fp[src], stats + ST_ERR);
        if (r == 2) {
            err |= ERR_TABLE_FULL;
            atomic_fetch_or_explicit(stats + ST_ERR, ERR_TABLE_FULL, memory_order_relaxed);
        } else if (r == 1) {
            added = 1;
#ifndef WS_DEFER_INV
            uint c = invariants_hold(s);
            if (c != 0) {
                err |= ERR_INVARIANT;
                inv = c;
            }
#endif
            ulong dst = a.base_out + ulong(tid);
            if (dst < a.next_cap) {
                ws_store(next + dst * WS_W, s);
            } else {
                err |= ERR_FRONTIER_FULL;
            }
        }
    }
    uint c = simd_sum(added);
    uint e = simd_or(err);
    uint m = simd_max(inv == 0 ? 0u : 0xffffffffu - inv);
    if (simd_is_first()) {
        ws_add64(stats + ST_ADDED, c);
        if (e != 0) {
            atomic_fetch_or_explicit(stats + ST_ERR, e, memory_order_relaxed);
        }
        if (m != 0) {
            atomic_fetch_max_explicit(stats + ST_INV, m, memory_order_relaxed);
        }
    }
}
