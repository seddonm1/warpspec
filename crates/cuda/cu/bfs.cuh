// The BFS kernels, compiled after the prelude and the model. The model provides
//
//   template <typename S> ws_u32 successors(const State& s, S& sink);
//   ws_u32 invariants_hold(const State& s);   // 0, or the code of the first that fails
//   ws_u64 fingerprint(const State& s);       // never 0
//
// and `successors` calls sink.generated(), sink.emit(t) and sink.overflow(), the Sink of the
// Rust models, and sink.pruned(code) for a successor CONSTRAINT or ACTION_CONSTRAINT pruned
// that fails a check TLC still makes on it (the model's PRUNED_PROPERTY and PRUNED_TRUNCATED
// read the code). One thread expands one frontier state. These are the kernels of
// kernels/src/lib.rs (`gen_kernels!`) in CUDA C++, with the same parameters, counters and
// error bits, so the host drives either the same way
//
// stats words: [generated, generated in model, added, error bits, u32::MAX - lowest failed
// invariant code], all only ever touched atomically
//
// The level kernels loop over their states grid-stride, so a launch of any grid covers the
// level, and read the level's size from the control words `ctl` when the host passes them
// (ws_step writes them between levels), which lets it queue many levels with no round trip.
// Deadlock is a runtime flag, so the model's CHECK_DEADLOCK goes unused and --no-deadlock
// keeps the compiled kernels

#define WS_KERNEL extern "C" __global__ void

// a probe sequence this long means the table is effectively full
#define WS_MAX_PROBE (1u << 16)

#define WS_ERR_INVARIANT 1ull
#define WS_ERR_FRONTIER_FULL 2ull
#define WS_ERR_ENCODING 4ull
#define WS_ERR_TABLE_FULL 8ull
#define WS_ERR_DEADLOCK 16ull
#define WS_ERR_SET_FULL 32ull
#define WS_ERR_ACTION 512ull

// the control words, warpspec_ptx::abi: the states in the level, whether the search stopped
// (1) or paused for the host to grow a buffer (2), the depth and widest level so far, and the
// generated counters as they stood before the level
#define WS_CTL_N 0
#define WS_CTL_STOPPED 1
#define WS_CTL_DEPTH 2
#define WS_CTL_WIDEST 3
#define WS_CTL_SNAP 4
#define WS_STOP_DONE 1ull
#define WS_STOP_PAUSE 2ull
// the level kernels' flags: a state with no successor is a deadlock; a new state's invariants
// are left to ws_check, which the compact and spill searches run once the visited set has
// dropped the states it holds
#define WS_FLAG_DEADLOCK 1ull
#define WS_FLAG_DEFER_INV 2ull
// visited pointer in ws_expand_sym is a compact set (nb buckets) rather than an FpTable
#define WS_FLAG_CSET 4ull
// the plain search's table is a dense bitmap of `cap` words indexed by a one-word state itself
// (warpspec_ptx::abi::FLAG_DENSE): the host sets it only for a model whose fingerprint is a
// bijection of that word, so a bit stands for exactly the state a fingerprint would
#define WS_FLAG_DENSE 8ull

// a relaxed atomic read of a word other threads change with atomicCAS while this runs: a
// plain or volatile read of it would race under CUDA C++'s memory model. Before Volta, PTX has
// no relaxed loads, so the read is an atomicCAS that never changes the word
WS_FN ws_u64 ws_load_relaxed(const ws_u64* p) {
#if __CUDA_ARCH__ >= 700
    ws_u64 v;
    asm volatile("ld.relaxed.gpu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    return atomicCAS(const_cast<ws_u64*>(p), 0ull, 0ull);
#endif
}

// the start slot of `fp` in a table of `cap` slots, cap <= 2^32, as the generated slot_of
WS_FN ws_u64 ws_slot_of(ws_u64 fp, ws_u64 cap) { return ((fp >> 32) * cap) >> 32; }

/// 0 = the key was present, 1 = this call added it, 2 = the probe window is full. With an
/// `err_word`, a launch's shared error bits, it also gives 2 once another thread found the
/// table full
WS_FN ws_u32 ws_insert(ws_u64* table, ws_u64 cap, ws_u64 fp, const ws_u64* err_word) {
    ws_u64 i = ws_slot_of(fp, cap);
    // past every slot of a small table the window holds nothing more
    ws_u64 window = cap < WS_MAX_PROBE ? cap : WS_MAX_PROBE;
    for (ws_u64 probes = 0; probes < window; probes++) {
        // near full every probe walks most of the window, so a thread polls the shared bits
        // every 256 probes to stop with the rest; short probes never reach the load
        if ((probes & 255u) == 255u && err_word != 0
            && (ws_load_relaxed(err_word) & WS_ERR_TABLE_FULL) != 0) {
            return 2;
        }
        ws_u64 cur = ws_load_relaxed(table + i);
        if (cur == fp) {
            return 0;
        }
        if (cur == 0) {
            ws_u64 seen = atomicCAS(table + i, 0ull, fp);
            if (seen == 0) {
                return 1;
            }
            if (seen == fp) {
                return 0;
            }
        }
        i += 1;
        if (i == cap) {
            i = 0;
        }
    }
    return 2;
}

/// Sets the bit of the one-word state `key` in the dense bitmap `bits` of `words` words: 0 = it
/// was set already, 1 = this call set it, 2 = the key lies past the bitmap, which only a
/// bitmap sized below the model's packed width meets and which stops the search as a full
/// table does. Every key, 0 included, is a state: no word value is reserved
WS_FN ws_u32 ws_dense_insert(ws_u64* bits, ws_u64 words, ws_u64 key) {
    ws_u64 w = key >> 6;
    if (w >= words) {
        return 2;
    }
    ws_u64 mask = 1ull << (key & 63u);
    ws_u64 old = atomicOr(bits + w, mask);
    return (old & mask) == 0 ? 1u : 0u;
}

/// Warp-reduces the four counters and adds them into stats[0..4] from lane 0; every lane of
/// the warp must reach this, so callers guard work with `if`, not `return`
WS_FN void ws_flush(ws_u64* stats, ws_u64 a, ws_u64 b, ws_u64 c, ws_u64 e) {
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
        c += __shfl_xor_sync(0xffffffffu, c, o);
        e |= __shfl_xor_sync(0xffffffffu, e, o);
    }
    if ((threadIdx.x & 31u) == 0) {
        atomicAdd(stats, a);
        atomicAdd(stats + 1, b);
        atomicAdd(stats + 2, c);
        atomicOr(stats + 3, e);
    }
}

/// Adds a thread's lowest failed-invariant code to stats[4] as `u32::MAX - inv`, so the most
/// of them is the lowest code and zero means none
WS_FN void ws_flush_inv(ws_u64* stats, ws_u32 inv) {
    if (inv != 0) {
        atomicMax(stats + 4, (ws_u64)(0xffffffffu - inv));
    }
}

/// The single emit site: insert the fingerprint, and on a new state check the invariants
/// (unless WS_FLAG_DEFER_INV leaves them to ws_check) and append it to the next frontier
struct DevSink {
    ws_u64* table;
    ws_u64 cap;
    ws_u64* next;
    ws_u64* next_len;
    ws_u64 next_cap;
    // the launch's error bits, stats[3], where a full table is published at once
    ws_u64* err_word;
    bool check_inv;
    // `table` is a dense bitmap of `cap` words keyed by the state's one word
    bool dense;
    ws_u64 gen_all;
    ws_u64 gen_in;
    ws_u64 added;
    ws_u64 err;
    // the lowest nonzero invariant code this thread saw
    ws_u32 inv;

    WS_FN void generated() { gen_all += 1; }

    WS_FN void overflow() { err |= WS_ERR_ENCODING; }

    // a pruned successor is never inserted, but its failed checks stop the search as a kept
    // state's do; a PROPERTY conjunct is the liveness pass's
    WS_FN void pruned(ws_u32 code) {
        if (PRUNED_TRUNCATED != 0u && code == PRUNED_TRUNCATED) {
            err |= WS_ERR_ENCODING;
        } else if ((code & PRUNED_PROPERTY) == 0u) {
            err |= WS_ERR_INVARIANT;
            inv = inv == 0 ? code : ws_min(inv, code);
        }
    }

    // a thread takes a full table another found, so its later successors skip their probes
    WS_FN void adopt_full() {
        if ((err & WS_ERR_TABLE_FULL) == 0) {
            err |= ws_load_relaxed(err_word) & WS_ERR_TABLE_FULL;
        }
    }

    WS_FN void emit(const State& s) {
        gen_in += 1;
        // a full table stops the level, which runs again or ends the search, and near full
        // each probe walks the whole window
        if ((err & WS_ERR_TABLE_FULL) != 0) {
            return;
        }
#if WS_W == 1
        ws_u32 r = dense ? ws_dense_insert(table, cap, s[0]) : ws_insert(table, cap, fingerprint(s), err_word);
#else
        ws_u32 r = ws_insert(table, cap, fingerprint(s), err_word);
#endif
        if (r == 2) {
            err |= WS_ERR_TABLE_FULL;
            // published now rather than at the flush, so every other warp stops probing
            atomicOr(err_word, WS_ERR_TABLE_FULL);
            return;
        }
        if (r == 0) {
            return;
        }
        added += 1;
        if (check_inv) {
            ws_u32 c = invariants_hold(s);
            if (c != 0) {
                err |= WS_ERR_INVARIANT;
                inv = inv == 0 ? c : ws_min(inv, c);
            }
        }
        ws_u64 k = atomicAdd(next_len, 1ull);
        if (k < next_cap) {
            ws_store(next + k * WS_W, s);
        } else {
            err |= WS_ERR_FRONTIER_FULL;
        }
    }
};

WS_FN DevSink ws_sink(ws_u64* table, ws_u64 cap, ws_u64* next, ws_u64* next_len, ws_u64 next_cap,
                      ws_u64* stats, ws_u64 flags) {
    DevSink s;
    s.table = table;
    s.cap = cap;
    s.next = next;
    s.next_len = next_len;
    s.next_cap = next_cap;
    s.err_word = stats + 3;
    s.check_inv = (flags & WS_FLAG_DEFER_INV) == 0;
    s.dense = (flags & WS_FLAG_DENSE) != 0;
    s.gen_all = 0;
    s.gen_in = 0;
    s.added = 0;
    s.err = 0;
    s.inv = 0;
    return s;
}

WS_FN ws_u64 ws_tid() { return (ws_u64)blockIdx.x * blockDim.x + threadIdx.x; }
WS_FN ws_u64 ws_nthreads() { return (ws_u64)gridDim.x * blockDim.x; }

/// Whether no lane of this thread's warp has an index below `n`: such a warp leaves before
/// ws_flush's warp reduction and atomics rather than add zeros, and as every lane shares the
/// warp's base, all of them leave together
WS_FN bool ws_warp_idle(ws_u64 n) { return ws_tid() - (threadIdx.x & 31u) >= n; }

/// The states in a level: `n`, or with control words theirs, 0 once the search stopped
WS_FN ws_u64 ws_level_n(ws_u64 n, const ws_u64* ctl) {
    if (ctl == 0) {
        return n;
    }
    return ctl[WS_CTL_STOPPED] != 0 ? 0 : ctl[WS_CTL_N];
}

// a model compiles one seed kernel, named ws_seed either way: each inlines the whole emit
// path, invariants included, so a second one would double the seed's compile time for nothing
#if WS_ORDERED_SEED
/// Inserts the initial states in `cur` on one thread, in Init's order, and appends the new
/// ones to `next`. Under SYMMETRY the state a search keeps for an orbit is the one it
/// expands, and its successors, and so the generated count, can differ from another
/// member's; TLC keeps the first Init lists, which parallel threads would race for
WS_KERNEL ws_seed(const ws_u64* cur, ws_u64 n_cur, ws_u64* next, ws_u64* next_len, ws_u64 next_cap,
                  ws_u64* table, ws_u64 cap, ws_u64* stats, const ws_u64* ctl, ws_u64 flags) {
    DevSink sink = ws_sink(table, cap, next, next_len, next_cap, stats, flags);
    ws_u64 n = ws_level_n(n_cur, ctl);
    // only thread 0 works, so only its warp, and only for a level that has states
    if (ws_warp_idle(n < 1 ? n : 1)) {
        return;
    }
    if (ws_tid() == 0) {
        for (ws_u64 i = 0; i < n; i++) {
            State s = ws_load(cur + i * WS_W);
            sink.emit(s);
        }
    }
    ws_flush(stats, sink.gen_all, sink.gen_in, sink.added, sink.err);
    ws_flush_inv(stats, sink.inv);
}
#else
/// Inserts the initial states in `cur`, grid-stride, and appends the new ones to `next`
WS_KERNEL ws_seed(const ws_u64* cur, ws_u64 n_cur, ws_u64* next, ws_u64* next_len, ws_u64 next_cap,
                  ws_u64* table, ws_u64 cap, ws_u64* stats, const ws_u64* ctl, ws_u64 flags) {
    DevSink sink = ws_sink(table, cap, next, next_len, next_cap, stats, flags);
    ws_u64 n = ws_level_n(n_cur, ctl);
    if (ws_warp_idle(n)) {
        return;
    }
    for (ws_u64 i = ws_tid(); i < n; i += ws_nthreads()) {
        sink.adopt_full();
        State s = ws_load(cur + i * WS_W);
        sink.emit(s);
    }
    ws_flush(stats, sink.gen_all, sink.gen_in, sink.added, sink.err);
    ws_flush_inv(stats, sink.inv);
}
#endif

/// Expands every state of `cur` (one BFS level) into `next`, grid-stride; a state with no
/// successor is a deadlock under WS_FLAG_DEADLOCK
WS_KERNEL ws_expand(const ws_u64* cur, ws_u64 n_cur, ws_u64* next, ws_u64* next_len, ws_u64 next_cap,
                    ws_u64* table, ws_u64 cap, ws_u64* stats, const ws_u64* ctl, ws_u64 flags) {
    DevSink sink = ws_sink(table, cap, next, next_len, next_cap, stats, flags);
    ws_u64 n = ws_level_n(n_cur, ctl);
    if (ws_warp_idle(n)) {
        return;
    }
    bool deadlock = (flags & WS_FLAG_DEADLOCK) != 0;
    for (ws_u64 i = ws_tid(); i < n; i += ws_nthreads()) {
        // successors still run on a full table, so a deadlock is never masked, but emit
        // probes no more
        sink.adopt_full();
        State s = ws_load(cur + i * WS_W);
        if (successors(s, sink) == 0 && deadlock) {
            sink.err |= WS_ERR_DEADLOCK;
        }
    }
    ws_flush(stats, sink.gen_all, sink.gen_in, sink.added, sink.err);
    ws_flush_inv(stats, sink.inv);
}

/// Between two levels, on one thread: takes the level `next_len` counted as the next one's,
/// unless an error or an empty level stops the search, and pauses before it once the table
/// holds `grow_at` states or the level `front_at`, for the host to grow them. A stop leaves
/// the control words as the last level left them, so that the host can grow a table that
/// filled and run the level again
WS_KERNEL ws_step(ws_u64* next_len, const ws_u64* stats, ws_u64* ctl, ws_u64 grow_at, ws_u64 front_at) {
    if (ws_tid() != 0 || ctl[WS_CTL_STOPPED] != 0) {
        return;
    }
    ws_u64 n = *next_len;
    if (stats[3] != 0 || n == 0) {
        ctl[WS_CTL_STOPPED] = WS_STOP_DONE;
        return;
    }
    ctl[WS_CTL_N] = n;
    ctl[WS_CTL_DEPTH] += 1;
    ctl[WS_CTL_WIDEST] = ctl[WS_CTL_WIDEST] > n ? ctl[WS_CTL_WIDEST] : n;
    ctl[WS_CTL_SNAP] = stats[0];
    ctl[WS_CTL_SNAP + 1] = stats[1];
    *next_len = 0;
    if (stats[2] >= grow_at || n >= front_at) {
        ctl[WS_CTL_STOPPED] = WS_STOP_PAUSE;
    }
}

/// Inserts every fingerprint of the table `old` into `table`, grid-stride, counting in stats
/// [moved, already there, 0, error bits]; a key `table` has no room for sets WS_ERR_TABLE_FULL
WS_KERNEL ws_rehash(const ws_u64* old, ws_u64 old_cap, ws_u64* table, ws_u64 cap, ws_u64* stats) {
    if (ws_warp_idle(old_cap)) {
        return;
    }
    ws_u64 moved = 0, dup = 0, err = 0;
    for (ws_u64 i = ws_tid(); i < old_cap; i += ws_nthreads()) {
        ws_u64 fp = old[i];
        if (fp != 0) {
            ws_u32 r = ws_insert(table, cap, fp, 0);
            if (r == 1) {
                moved += 1;
            } else if (r == 0) {
                dup += 1;
            } else {
                err |= WS_ERR_TABLE_FULL;
            }
        }
    }
    ws_flush(stats, moved, dup, 0, err);
}

/// Checks the invariants of `n` new states, grid-stride, into stats' error bits and first
/// failed invariant: the compact and spill searches' check, under WS_FLAG_DEFER_INV, once the
/// visited set has dropped the states it holds. Under a SYMMETRY a state whose orbit was
/// visited may break an invariant the visited member holds, and TLC never checks it
WS_KERNEL ws_check(const ws_u64* states, ws_u64 n, ws_u64* stats) {
    if (ws_warp_idle(n)) {
        return;
    }
    ws_u64 err = 0;
    ws_u32 inv = 0;
    for (ws_u64 i = ws_tid(); i < n; i += ws_nthreads()) {
        ws_u32 c = invariants_hold(ws_load(states + i * WS_W));
        if (c != 0) {
            err = WS_ERR_INVARIANT;
            inv = inv == 0 ? c : ws_min(inv, c);
        }
    }
    ws_flush(stats, 0, 0, 0, err);
    ws_flush_inv(stats, inv);
}

/// Each state's fingerprint, for a host that keeps the visited set itself (--spill)
WS_KERNEL ws_fingerprints(const ws_u64* states, ws_u64 n, ws_u64* out) {
    ws_u64 tid = ws_tid();
    if (tid < n) {
        out[tid] = fingerprint(ws_load(states + tid * WS_W));
    }
}

// ---- the compact visited set (--compact), store/src/cset.rs on the device ----

#define WS_CSET_WORDS 8u
#define WS_CSET_MAX_D 7ull
#define WS_CSET_COUNT_SHIFT 56u
#define WS_CSET_WIDE_BITS 40u
#define WS_CSET_WIDE_NB (1ull << 28)
#define WS_CSET_ENTRY_BITS (7u * 64u + WS_CSET_COUNT_SHIFT)
// most entries that start in one word: every layout's entries are at least WIDE_BITS wide
#define WS_CSET_PER_WORD 2u

struct WsGeo {
    ws_u64 nb;
    ws_u32 rbits;
    ws_u32 wbits;
    ws_u32 per;
};

WS_FN ws_u64 ws_mask(ws_u32 bits) { return bits >= 64 ? ~0ull : (1ull << bits) - 1ull; }

WS_FN ws_u64 ws_cset_mix(ws_u64 x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

/// The geometry for `nb` buckets, MIN_NB <= nb <= 2^32, as cset::Geo::new
WS_FN WsGeo ws_geo(ws_u64 nb) {
    ws_u32 k = 63u - ws_clz64(nb);
    WsGeo g;
    g.nb = nb;
    g.rbits = nb >= WS_CSET_WIDE_NB ? WS_CSET_WIDE_BITS - 4u : 64u - k;
    g.wbits = g.rbits + 4u;
    g.per = WS_CSET_ENTRY_BITS / g.wbits;
    return g;
}

WS_FN ws_u32 ws_cset_count(ws_u64 w7) { return (ws_u32)(w7 >> WS_CSET_COUNT_SHIFT); }
WS_FN ws_u64 ws_cset_home(const WsGeo& g, ws_u64 fp) { return ((fp >> 32) * g.nb) >> 32; }
WS_FN ws_u64 ws_cset_step(const WsGeo& g, ws_u64 h, ws_u64 d) {
    ws_u64 j = h + d;
    return j >= g.nb ? j - g.nb : j;
}
WS_FN ws_u64 ws_cset_alt(const WsGeo& g, ws_u64 h1, ws_u64 rem) {
    return ws_cset_step(g, h1, 1ull + (((ws_cset_mix(rem) >> 32) * (g.nb - 1ull)) >> 32));
}
WS_FN ws_u64 ws_cset_entry(ws_u64 rem, ws_u64 c, ws_u64 d) { return (rem << 4) | (c << 3) | d; }

/// Whether `want` is among the first `n` entries of `wbits` bits in bucket `w`; walking the
/// words in a fixed order keeps every index constant once unrolled, so `w` stays in registers
template <ws_u32 FIXED> WS_FN bool ws_cset_scan(const ws_u64 (&w)[WS_CSET_WORDS], ws_u32 wbits_rt, ws_u32 n, ws_u64 want) {
    const ws_u32 wbits = FIXED != 0 ? FIXED : wbits_rt;
    ws_u64 m = ws_mask(wbits);
    ws_u32 i = 0, p = 0;
#pragma unroll
    for (ws_u32 k = 0; k < WS_CSET_WORDS; k++) {
        ws_u64 lo = w[k];
        ws_u64 hi = k + 1 < WS_CSET_WORDS ? w[k + 1] : 0ull;
        ws_u32 end = (k + 1) * 64u;
#pragma unroll
        for (ws_u32 t = 0; t < WS_CSET_PER_WORD; t++) {
            if (i < n && p < end) {
                ws_u32 sh = p - k * 64u;
                ws_u64 v = lo >> sh;
                // sh > 0 here, since an entry is at most 64 bits
                if (sh + wbits > 64u) {
                    v |= hi << (64u - sh);
                }
                if ((v & m) == want) {
                    return true;
                }
                i += 1;
                p += wbits;
            }
        }
    }
    return false;
}

/// Whether the compact set at `v` holds `fp`; no insert may run concurrently
WS_FN bool ws_cset_has(const ws_u64* v, const WsGeo& g, ws_u64 fp) {
    ws_u64 rem = fp & ws_mask(g.rbits);
    ws_u64 h1 = ws_cset_home(g, fp);
    ws_u64 h2 = ws_cset_alt(g, h1, rem);
    for (ws_u64 c = 0; c < 2; c++) {
        ws_u64 h = c == 0 ? h1 : h2;
        for (ws_u64 d = 0; d <= WS_CSET_MAX_D; d++) {
            const ws_u64* b = v + ws_cset_step(g, h, d) * WS_CSET_WORDS;
            ws_u64 w[WS_CSET_WORDS];
#pragma unroll
            for (ws_u32 k = 0; k < WS_CSET_WORDS; k++) {
                w[k] = b[k];
            }
            ws_u32 n = ws_cset_count(w[7]);
            ws_u32 upto = n < g.per ? n : g.per;
            ws_u64 want = ws_cset_entry(rem, c, d);
            bool hit = g.wbits == WS_CSET_WIDE_BITS ? ws_cset_scan<WS_CSET_WIDE_BITS>(w, 0, upto, want)
                                                    : ws_cset_scan<0>(w, g.wbits, upto, want);
            if (hit) {
                return true;
            }
            // nothing of this chain lies past a bucket that is not full
            if (n < g.per) {
                break;
            }
        }
    }
    return false;
}

/// Takes bucket `j`'s next free entry, or returns -1 when it is full
WS_FN int ws_cset_claim(ws_u64* v, const WsGeo& g, ws_u64 j) {
    ws_u64* a = v + j * WS_CSET_WORDS + 7;
    ws_u64 cur = ws_load_relaxed(a);
    while (true) {
        ws_u32 n = ws_cset_count(cur);
        if (n >= g.per) {
            return -1;
        }
        ws_u64 seen = atomicCAS(a, cur, cur + (1ull << WS_CSET_COUNT_SHIFT));
        if (seen == cur) {
            return (int)n;
        }
        cur = seen;
    }
}

/// Adds `fp`, absent from the set at `v` and distinct from every concurrent insert; false
/// when the set is full along its chains
WS_FN bool ws_cset_add(ws_u64* v, const WsGeo& g, ws_u64 fp) {
    ws_u64 rem = fp & ws_mask(g.rbits);
    ws_u64 h1 = ws_cset_home(g, fp);
    ws_u64 h2 = ws_cset_alt(g, h1, rem);
    ws_u32 c1 = ws_cset_count(ws_load_relaxed(v + h1 * WS_CSET_WORDS + 7));
    ws_u32 c2 = ws_cset_count(ws_load_relaxed(v + h2 * WS_CSET_WORDS + 7));
    // the lighter of the two buckets first, which keeps chains short at high load
    ws_u64 first = c2 < c1 ? 1 : 0;
    for (ws_u64 d = 0; d <= WS_CSET_MAX_D; d++) {
        for (ws_u64 k = 0; k < 2; k++) {
            ws_u64 c = first ^ k;
            ws_u64 j = ws_cset_step(g, c == 0 ? h1 : h2, d);
            int i = ws_cset_claim(v, g, j);
            if (i >= 0) {
                ws_u64 e = ws_cset_entry(rem, c, d);
                ws_u32 p = (ws_u32)i * g.wbits;
                ws_u32 lo = p / 64u, sh = p % 64u;
                atomicOr(v + j * WS_CSET_WORDS + lo, e << sh);
                if (sh + g.wbits > 64u) {
                    ws_u64 hi = e >> (64u - sh);
                    if (hi != 0) {
                        atomicOr(v + j * WS_CSET_WORDS + lo + 1, hi);
                    }
                }
                return true;
            }
        }
    }
    return false;
}

/// Appends each candidate the compact set lacks to `next`
WS_KERNEL ws_filter(const ws_u64* cand, ws_u64 n_cand, ws_u64* next, ws_u64* next_len, ws_u64 next_cap,
                    const ws_u64* v, ws_u64 nb, ws_u64* stats) {
    ws_u64 tid = ws_tid();
    ws_u64 added = 0, err = 0;
    if (tid < n_cand) {
        WsGeo g = ws_geo(nb);
        State s = ws_load(cand + tid * WS_W);
        if (!ws_cset_has(v, g, fingerprint(s))) {
            added = 1;
            ws_u64 k = atomicAdd(next_len, 1ull);
            if (k < next_cap) {
                ws_store(next + k * WS_W, s);
            } else {
                err = WS_ERR_FRONTIER_FULL;
            }
        }
    }
    ws_flush(stats, 0, 0, added, err);
}

/// Adds every state of `cur`, each new and distinct, to the compact set
WS_KERNEL ws_vinsert(const ws_u64* cur, ws_u64 n, ws_u64* v, ws_u64 nb, ws_u64* stats) {
    ws_u64 tid = ws_tid();
    ws_u64 lost = 0, err = 0;
    if (tid < n) {
        WsGeo g = ws_geo(nb);
        if (!ws_cset_add(v, g, fingerprint(ws_load(cur + tid * WS_W)))) {
            lost = 1;
            err = WS_ERR_SET_FULL;
        }
    }
    ws_flush(stats, lost, 0, 0, err);
}

#if WS_ORDERED_SEED
/// Read-only probe of the open-addressed visited table; must only run while no thread writes
/// to `table`. Returns true if `fp` is already present within the probe window.
WS_FN bool ws_contains(const ws_u64* table, ws_u64 cap, ws_u64 fp) {
    ws_u64 i = ws_slot_of(fp, cap);
    ws_u64 window = cap < WS_MAX_PROBE ? cap : WS_MAX_PROBE;
    for (ws_u64 probes = 0; probes < window; probes++) {
        ws_u64 cur = table[i];
        if (cur == fp) {
            return true;
        }
        if (cur == 0) {
            return false;
        }
        i += 1;
        if (i == cap) {
            i = 0;
        }
    }
    return false;
}

/// Sink for deterministic SYMMETRY span expansion: skips states already in the read-only
/// visited set (FpTable or CSet) and tags every remaining candidate with `(parent << 32) | ord`.
struct SymSink {
#if WS_VIEW_ACTIONS
    const State* source;
#endif
    const ws_u64* visited;
    ws_u64 cap_or_nb;
    bool use_cset;
    WsGeo geo;
    ws_u64* cand;
    ws_u64* cand_fp;
    ws_u64* cand_key;
    ws_u64* cand_len;
    ws_u64 cand_cap;
    ws_u64 parent;
    ws_u32 ord;
    ws_u64 gen_all;
    ws_u64 gen_in;
    ws_u64 err;
    ws_u32 inv;

    WS_FN void generated() { gen_all += 1; }

    WS_FN void overflow() { err |= WS_ERR_ENCODING; }

    WS_FN void pruned(ws_u32 code) {
        if (PRUNED_TRUNCATED != 0u && code == PRUNED_TRUNCATED) {
            err |= WS_ERR_ENCODING;
        } else if ((code & PRUNED_PROPERTY) == 0u) {
            err |= WS_ERR_INVARIANT;
            inv = inv == 0 ? code : ws_min(inv, code);
        }
    }

    WS_FN void emit(const State& s) {
        gen_in += 1;
#if WS_VIEW_ACTIONS
        // Every real edge, including a hit in the read-only visited table.
        if (!ws_actions_ok(*source, s)) {
            err |= WS_ERR_ACTION;
        }
#endif
        ws_u64 fp = fingerprint(s);
        if (cap_or_nb != 0) {
            bool hit = use_cset ? ws_cset_has(visited, geo, fp) : ws_contains(visited, cap_or_nb, fp);
            if (hit) {
                return;
            }
        }
        ws_u32 my_ord = ord;
        if (ord < 0xffffffffu) {
            ord += 1;
        }
        ws_u64 k = atomicAdd(cand_len, 1ull);
        if (k < cand_cap) {
            ws_store(cand + k * WS_W, s);
            cand_fp[k] = fp;
            cand_key[k] = (parent << 32) | (ws_u64)my_ord;
        } else {
            err |= WS_ERR_FRONTIER_FULL;
        }
    }
};

/// Expands `cur[base_in..base_in + n]` in parallel under SYMMETRY against the read-only
/// visited set, emitting non-visited candidates with `(local_parent << 32) | ord` keys.
WS_KERNEL ws_expand_sym(const ws_u64* cur, ws_u64 base_in, ws_u64 n, ws_u64* cand, ws_u64* cand_fp,
                        ws_u64* cand_key, ws_u64* cand_len, ws_u64 cand_cap, const ws_u64* visited,
                        ws_u64 cap_or_nb, ws_u64* stats, ws_u64 flags) {
    if (ws_warp_idle(n)) {
        return;
    }
    SymSink sink;
    sink.visited = visited;
    sink.cap_or_nb = cap_or_nb;
    sink.use_cset = (flags & WS_FLAG_CSET) != 0;
    sink.geo = sink.use_cset && cap_or_nb != 0 ? ws_geo(cap_or_nb) : WsGeo{0, 0, 0, 0};
    sink.cand = cand;
    sink.cand_fp = cand_fp;
    sink.cand_key = cand_key;
    sink.cand_len = cand_len;
    sink.cand_cap = cand_cap;
    sink.parent = 0;
    sink.ord = 0;
    sink.gen_all = 0;
    sink.gen_in = 0;
    sink.err = 0;
    sink.inv = 0;
    bool deadlock = (flags & WS_FLAG_DEADLOCK) != 0;
    for (ws_u64 i = ws_tid(); i < n; i += ws_nthreads()) {
        sink.parent = i;
        sink.ord = 0;
        State s = ws_load(cur + (base_in + i) * WS_W);
#if WS_VIEW_ACTIONS
        sink.source = &s;
#endif
        if (successors(s, sink) == 0 && deadlock) {
            sink.err |= WS_ERR_DEADLOCK;
        }
    }
    ws_flush(stats, sink.gen_all, sink.gen_in, 0ull, sink.err);
    ws_flush_inv(stats, sink.inv);
}

/// Commits winning SYMMETRY candidates `winners[0..n_win]` (already deduplicated and ordered
/// in exact 1-worker BFS order): inserts into `table` when `cap != 0`, checks invariants
/// unless `WS_FLAG_DEFER_INV`, and writes states directly to `next[base_out + tid]`.
WS_KERNEL ws_sym_commit(const ws_u64* cand, const ws_u64* cand_fp, const ws_u32* winners, ws_u64 n_win,
                        ws_u64* next, ws_u64 base_out, ws_u64 next_cap, ws_u64* table, ws_u64 cap,
                        ws_u64* stats, ws_u64 flags) {
    if (ws_warp_idle(n_win)) {
        return;
    }
    bool check_inv = (flags & WS_FLAG_DEFER_INV) == 0;
    ws_u64 added = 0, err = 0;
    ws_u32 inv = 0;
    for (ws_u64 tid = ws_tid(); tid < n_win; tid += ws_nthreads()) {
        ws_u64 src = (ws_u64)winners[tid];
        State s = ws_load(cand + src * WS_W);
        if (cap != 0) {
            ws_u32 r = ws_insert(table, cap, cand_fp[src], stats + 3);
            if (r == 2) {
                err |= WS_ERR_TABLE_FULL;
                atomicOr(stats + 3, WS_ERR_TABLE_FULL);
                continue;
            }
            if (r == 0) {
                continue;
            }
            added += 1;
        }
        if (check_inv) {
            ws_u32 c = invariants_hold(s);
            if (c != 0) {
                err |= WS_ERR_INVARIANT;
                inv = inv == 0 ? c : ws_min(inv, c);
            }
        }
        ws_u64 dst = base_out + tid;
        if (dst < next_cap) {
            ws_store(next + dst * WS_W, s);
        } else {
            err |= WS_ERR_FRONTIER_FULL;
        }
    }
    ws_flush(stats, 0ull, 0ull, added, err);
    ws_flush_inv(stats, inv);
}
#endif

// ---- counterexample traces: the successor function warpspec_trace::reconstruct searches
// with, as metal/msl/trace.metal. The model provides
//
//   template <typename F> ws_u32 traced_successors(const State& s, F& f);
//
// which calls f.emit(k, t) for each successor t slot k builds that the CONSTRAINT keeps, in
// the order `successors` emits them, f.overflow(k, site) for each build of slot k that left
// the encoding with the overflow site its failed check left, and f.pruned(k, code, from) for each build of a pruned successor that fails a
// check with `code`, the slot's cursor at `from`. A run of states expands in two launches:
// ws_tr_count counts each state's successors, the host turns the counts into offsets, and
// ws_tr_emit writes them there, so they come back grouped by parent in the run's order and
// in Next's order within a parent, whatever order threads run in

#define WS_TR_NO_SLOT 0xffffffffu

/// Where ws_tr_count's counts stop: the host refuses a state that reaches it rather than lay
/// out a wrapped count that ws_tr_emit would write past
#define WS_TR_SATURATED 0xffffffffu

/// Whether a pruned successor's failed check is a sequence cut short, which the trace reads
/// as a successor that overflowed
WS_FN bool ws_tr_truncated(ws_u32 code) { return PRUNED_TRUNCATED != 0u && code == PRUNED_TRUNCATED; }

/// Whether a pruned successor's failed check is an invariant, which a trace may end at
WS_FN bool ws_tr_pruned_inv(ws_u32 code) { return !ws_tr_truncated(code) && (code & PRUNED_PROPERTY) == 0u; }

/// Counts a state's kept successors and failed pruned ones, and finds its first overflow
struct WsTrCount {
    ws_u32 kids;
    ws_u32 over;
    // the overflow site the build at `over` left
    ws_u64 site;
    // the first pruned sequence cut short; of it and `over`, only the build the walk meets
    // first is set, as the CPU runner names it
    ws_u32 trunc;
    ws_u32 pruned_n;

    WS_FN void emit(ws_u32 k, const State& t) {
        if (kids != WS_TR_SATURATED) {
            kids += 1;
        }
    }

    WS_FN void overflow(ws_u32 k, ws_u64 at) {
        if (over == WS_TR_NO_SLOT && trunc == WS_TR_NO_SLOT) {
            over = k;
            site = at;
        }
    }

    template <unsigned long long N> WS_FN void pruned(ws_u32 k, ws_u32 code, const ws_array<ws_u64, N>& from) {
        if (ws_tr_truncated(code)) {
            if (over == WS_TR_NO_SLOT && trunc == WS_TR_NO_SLOT) {
                trunc = k;
            }
        } else if (ws_tr_pruned_inv(code) && pruned_n != WS_TR_SATURATED) {
            pruned_n += 1;
        }
    }
};

/// Writes a state's kept successors from `at` on, each with its fingerprint, invariant code
/// and slot, and its failed pruned ones from `pat` on, each with its code, slot, kept-before
/// count and cursor
struct WsTrEmit {
    ws_u64* out;
    ws_u64* fp;
    ws_u32* code;
    ws_u32* slot;
    ws_u64 at0;
    ws_u64 at;
    ws_u32* pcode;
    ws_u32* pslot;
    ws_u32* pafter;
    ws_u64* pit;
    ws_u64 pat;

    WS_FN void emit(ws_u32 k, const State& t) {
        ws_store(out + at * WS_W, t);
        fp[at] = fingerprint(t);
        code[at] = invariants_hold(t);
        slot[at] = k;
        at += 1;
    }

    WS_FN void overflow(ws_u32 k, ws_u64 site) {}

    // the cursor's N words per record: FAM for a model with families, else 1
    template <unsigned long long N> WS_FN void pruned(ws_u32 k, ws_u32 c, const ws_array<ws_u64, N>& from) {
        if (ws_tr_pruned_inv(c)) {
            pcode[pat] = c;
            pslot[pat] = k;
            pafter[pat] = (ws_u32)(at - at0);
            for (unsigned long long j = 0; j < N; j++) {
                pit[pat * N + j] = from[j];
            }
            pat += 1;
        }
    }
};

/// The fingerprint and invariant code of each state of `cur`, for Init's states
WS_KERNEL ws_tr_eval(const ws_u64* cur, ws_u64 n, ws_u64* fp, ws_u32* code) {
    ws_u64 tid = ws_tid();
    if (tid < n) {
        State s = ws_load(cur + tid * WS_W);
        fp[tid] = fingerprint(s);
        code[tid] = invariants_hold(s);
    }
}

/// Per state of `cur`: its kept successors, what `successors` returns, the slot of its first
/// build that overflows (WS_TR_NO_SLOT for none) and its overflow site, as the CPU runner's
/// `overflow_action` names them, a sequence a pruned successor cuts short included, and its
/// failed pruned successors
WS_KERNEL ws_tr_count(const ws_u64* cur, ws_u64 n, ws_u32* kids, ws_u32* generated, ws_u32* over,
                      ws_u64* over_site, ws_u32* npruned) {
    ws_u64 tid = ws_tid();
    if (tid < n) {
        State s = ws_load(cur + tid * WS_W);
        WsTrCount c;
        c.kids = 0;
        c.over = WS_TR_NO_SLOT;
        c.site = 0xffffffffffffffffull;
        c.trunc = WS_TR_NO_SLOT;
        c.pruned_n = 0;
        generated[tid] = traced_successors(s, c);
        kids[tid] = c.kids;
        over[tid] = c.over != WS_TR_NO_SLOT ? c.over : c.trunc;
        // host/src/generated.rs's TRUNCATED_SITE for a cut, and its NO_SITE for no overflow
        over_site[tid] = c.over != WS_TR_NO_SLOT ? c.site
            : (c.trunc != WS_TR_NO_SLOT ? 0xfffffffffffffffeull : 0xffffffffffffffffull);
        npruned[tid] = c.pruned_n;
    }
}

/// Writes the successors of each state of `cur` from `first[tid]` on and its failed pruned
/// ones from `pfirst[tid]` on, the offsets the counts of ws_tr_count give
WS_KERNEL ws_tr_emit(const ws_u64* cur, ws_u64 n, const ws_u64* first, ws_u64* out, ws_u64* fp, ws_u32* code,
                     ws_u32* slot, const ws_u64* pfirst, ws_u32* pcode, ws_u32* pslot, ws_u32* pafter, ws_u64* pit) {
    ws_u64 tid = ws_tid();
    if (tid < n) {
        State s = ws_load(cur + tid * WS_W);
        WsTrEmit e;
        e.out = out;
        e.fp = fp;
        e.code = code;
        e.slot = slot;
        e.at0 = first[tid];
        e.at = e.at0;
        e.pcode = pcode;
        e.pslot = pslot;
        e.pafter = pafter;
        e.pit = pit;
        e.pat = pfirst[tid];
        traced_successors(s, e);
    }
}
