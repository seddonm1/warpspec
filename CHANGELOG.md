# Changelog

## Unreleased

### Backends and performance

- NVIDIA GPUs check liveness `PROPERTIES` and initial-state and `[][A]_v` properties with the default direct PTX kernels. Some models, such as one with a `SYMMETRY` or kernels NVRTC builds, still go to the CPU, with a note.
- Metal and CUDA check the states a `CONSTRAINT` or `ACTION_CONSTRAINT` prunes, as TLC does, instead of falling back to the CPU, and CUDA traces violations on the GPU, as Metal does.
- `--simulate` on NVIDIA GPUs no longer needs NVRTC, and `--no-deadlock` runs on the GPU instead of the CPU.
- The CUDA search grows its fingerprint table and frontiers as levels widen, so a large model no longer needs `--slots` or `--frontier`.
- `--gpu-device N` picks the NVIDIA GPU. warpspec finds GPUs through the CUDA driver, honoring `CUDA_VISIBLE_DEVICES`, instead of running `nvidia-smi`.
- Metal checks models with 128-bit integers, and keeps compiled kernels in the cache. On an M4 Pro with the OS shader cache cold, a later check of the 75,000-line `WideSeq` model compiles in 3.5 s instead of 134 s.
- Models whose values no packed layout fits (sets of sets under `SYMMETRY`, sequences of unbounded sequences), which the generator used to refuse, check on the CPU with the Cranelift JIT and no Rust toolchain.
- CPU checks cache the code Cranelift compiled in the cache's `code/` directory and run in-process, so a repeat check starts faster.
- Large CPU models generate and warm-check faster: `model.lir` now holds pre-optimized IR for liveness and `CONSTRAINT`-pruned models, initial-state and `[][A]_v` `PROPERTIES` (without fairness, `SYMMETRY`, or `VIEW`) check on the plain BFS, `successors_inline` is emitted only with `--inline`, and independent `SYMMETRY` permutation groups canonicalize factor by factor (`|A|! + |B|!` instead of `|A|! * |B|!`).
- `VIEW` checks safety on the Cranelift JIT, Metal, direct PTX and NVRTC, matching TLC, so it no longer needs a Rust toolchain; liveness `PROPERTIES` under a `VIEW` still run on the rustc runner. The JIT and Metal take states of up to 512 words (from 64), the GPU sizes its default frontier from the state's width, and `--checkpoint`, `--recover` and `--continue` grow their fingerprint table and spill past `--auto-ram` as other CPU runs do. Under a `VIEW`, `--threads 1`, and `warpspec tlc` unless `-workers` asks for more, check in one TLC worker's order on the CPU, since the GPU's threads race for each view.
- The CPU liveness pass spills to disk past its memory budget instead of stopping, and runs its checks on up to `--threads` workers. `--spill DIR` no longer needs `--compact` for it.
- The Cranelift JIT checks liveness up to 25% faster (`cf1s_folklore`: 2.0 s instead of 2.7 s), small CPU checks finish about 20 ms sooner, a one-worker check that prints keeps TLC's print order when its table grows (stopping with a capacity error at its memory budget instead of spilling out of order), and `--continue` reports every invariant an initial state the `CONSTRAINT` prunes fails while stopping inside Init on an initial state's invariant evaluation error, as TLC does.
- Removed the C99 CPU backend (`--cpu-backend c`, `WARPSPEC_CPU_BACKEND=c`, `tla-gpu-gen --emit-c`). Use `jit` or `rustc`; a checkpoint saved under `c` resumes under either.
- Model libraries loaded with the runner's `gen-cpu-bfs --lib PATH` (not `warpspec check --lib DIR`, which adds a module search directory) use model ABI version 12. Versions 1 to 11 still load, but `--dump-dot` and `--coverage` need version 3 or later, liveness `PROPERTIES` under a `VIEW` need version 11 or later (which lists tableau atoms and provides `live_tableau`) and are refused on pre-11 libraries, and version 12 adds `init_at` so initial states and Init effects run in Init's order; a version 1 to 11 library still has every Init effect done before its first initial state is checked.

### CLI and tools

- `warpspec conform` checks that a JSON Lines log of a real system is a behavior of the spec. See [docs/conform.md](docs/conform.md).
- `warpspec pcal` translates PlusCal as pcal.trans 1.12 does, byte for byte, with no Java. See [docs/pcal.md](docs/pcal.md).
- `warpspec sany` checks specs as SANY does, and `warpspec java` stands in for `java` when scripts run `tlc2.TLC`, `tla2sany.SANY` or `pcal.trans`.
- `warpspec doctor` reports whether this machine can check specs, and `warpspec cache status|clean|prune` manages the cache.
- Managed cache areas (models, compiled code, inputs, GPU kernels, build directories, digests and stale runtimes) now stay within 128 MiB by default (`WARPSPEC_CACHE_MAX` or `--cache-max`, including `unlimited`): a check that wrote to the cache trims it when it finishes and no other warpspec is using it. Downloaded `nvrtc/` is never trimmed, warm hits and `--no-cache` never evict, and `warpspec cache status` and `prune` cover all managed areas. The cargo build directory a rustc check compiled in, usually larger than the cap by itself, does not count toward the cap in that check's trim, so checking two specs in turn reuses both compiled runners; a later trim removes it first, before any runner that fits. Checks never replace a file at a cache name that is not in the format warpspec writes there, and `warpspec doctor` fails a cache whose bundled modules every check would refuse.
- The cache keeps everything but `nvrtc/` in a new layout, `v1/` in the cache directory, so the first check after upgrading builds its cache again. What 0.2 and earlier wrote directly in the cache directory is never trimmed or pruned, since those releases read it under no lock; `warpspec cache status` reports it as legacy, and `warpspec cache clean --legacy` removes it once no older warpspec is running. NVRTC that 0.2 and earlier downloaded still loads, but `cache clean --nvrtc` removes only an install whose manifest, written by this release, lists exactly what it holds, so delete an older one by hand.
- `warpspec upgrade` installs the latest release (or `--version TAG`) after checking its SHA-256, and `--check` only reports whether one is newer. Releases include a `SHA256SUMS.txt`. See [docs/cli.md](docs/cli.md#warpspec-upgrade).
- `warpspec check` shows a long search's progress on stderr (`--quiet` turns it off), and `warpspec tlc` prints TLC's progress reports. `--json` reports carry a `schema_version`, with a JSON Schema in [docs/schema/check-v1.json](docs/schema/check-v1.json).
- `--tlc-ints` uses TLC's 32-bit integers and reports overflow as TLC does; `warpspec tlc` always uses it.
- `--unsafe-symmetry-liveness` checks liveness over the symmetry-reduced graph, as TLC does. `warpspec tlc` does this by default, and `--sound-symmetry-liveness` checks every state.
- `--simulate` checks the cfg's `PROPERTIES` on each behavior, and `--replay N` walks behavior `N` of a seeded run alone.
- `warpspec check --dump-states`, `--dump-trace-json`, `--dump-trace-tla` and `--diff-trace`, and `warpspec tlc -dump`, `-dumpTrace`, `-coverage` and `-difftrace`, write TLC's formats.
- A GitHub Action installs warpspec and can run it. See [docs/github-action.md](docs/github-action.md).
- `cargo xtask verify tlc-suite` runs TLC's own test models against warpspec, and `tla-gpu-gen --version` prints the generator's version.
- `warpspec check` widens the state layout and checks again when a value outgrows its encoding, instead of stopping with exit 75: integers up to 32 bits (`--int-bits`), sequences past 128 bits (the new `--seq-words`, [#26](https://github.com/praveenperera/warpspec/issues/26)) and one element past a CONSTRAINT's length cap (the new `--seq-cap-room`). `--no-auto-widen` turns it off. A failed invariant whose level also overflowed now stops the check (exit 75) unless a wider layout settles it, as TLC may meet the other failure first.

### Language and TLC parity

- `POSTCONDITION` is evaluated once the check is done, as in TLC, and TLCExt's `CounterExample`, `ToTrace` and `Trace` work.
- Recursive operators and functions that recurse on a state's values run as loops instead of being unrolled, so `MCbtree` and `TLCSailfish1` now generate.
- Subexpression selectors (`Q!(2)`, `Q!@`, labels, `!<<`, `!:`) evaluate as in TLC. Operator symbols a spec defines, binds or substitutes with `WITH` are the ones called, and named instances of standard modules (`Q == INSTANCE Sequences`) work.
- More CommunityModules and TLC Java operators are computed as TLC computes them (IOUtils, CSV, CBOR, SVG, Randomization, Statistics), and values print in TLC's order.
- The generator handles more specs: variables that start as a model value and later hold records, per-key `TypeOK` bounds, Init values of differing shapes, and more.
- A false `Assert` in an action exits 14, as in TLC, and `--coverage` lists each action where the spec defines it.
- A malformed cfg gets TLC's own `-tool` message code, and `warpspec tlc -continue` exits 0 after invariant violations, as TLC does.
- Liveness `PROPERTIES` are checked under a cfg's `VIEW`, as TLC checks them, `[A]_v` and `<<A>>_v` inside an action (MCRealTimeHourClock's `RTnow`) work, and specs with huge Init or constant sets (`CoffeeCan3000Beans`, `MCQuicksort`) or recursion over a state's data (`MCNano`) generate instead of running out of memory.

### Fixes

- GPU `--compact` and `--spill` checks under `SYMMETRY` no longer report a false invariant violation (thanks to Pablo Opazo).
- A CUDA check whose fingerprint table fills stops promptly instead of spinning, and Metal still reports a deadlock on a level whose table filled (thanks to Pablo Opazo).
- An action that forks one successor `2^30` times or more no longer drops the transition and misses its invariant violation.
- A spec's own `Range`, `FoldSet`, `Len` and similar definitions are evaluated instead of warpspec's, and a modified local copy of a standard module is refused.
- An `INVARIANT` or `PROPERTY` that SANY finds constant only because an operator ignores its argument is checked on states, as TLC does.
- Comparing sets of functions or records, and the keys of `@@`, raises TLC's error where TLC does.
- Prints and file writes in constant definitions and `ASSUME`s happen exactly once under the default backend, and an `ASSUME` that calls a Java operator warpspec cannot compute stops as unsupported (exit 1) instead of failing as false.
- Spec text that spells a generated helper's name no longer breaks the build, and deeply nested expressions no longer overflow the JIT's stack.
- Initial states are checked in the order Init generates them, kept and pruned alike, so a run stops at TLC's first failure, prints nothing after it, and `--continue` counts and reports Init as TLC `-continue` does. Init's prints interleave with the initial states' invariant prints as in TLC.
- An initial state whose PROPERTY's initial predicate fails to evaluate, kept or pruned, is an evaluation error inside Init (exit 75), not a property violation, on the CPU, Metal and CUDA alike. A stop inside Init on an evaluation error reports TLC's totals (`warpspec tlc`, and `runner.stopped_bfs` in `--json`): the states Init generated up to the failing one, and the distinct ones kept, still on the queue.
- `--simulate` checks every initial state, each state of a `SYMMETRY` or `VIEW` class included, as TLC's simulator does; the search still checks one per class. Metal prints the initial state that violates a PROPERTY's initial predicate. `warpspec conform` names a false initial-state property before an error in a temporal property's atom, as TLC does, and `--continue` lists an error a later branch of Init raises only when Init reaches that branch.
- `--simulate` keeps every state Init emits, duplicates included, and checks every initial state's invariants before any initial-state property, as TLC's simulator does.
- An error in a temporal property's state predicate on an initial state no longer stops Init: as TLC does, warpspec reports it, checks Init again with every check, and reports the first failure the second pass finds (exit 255, or 75 for an evaluation error the second pass raises) on the CPU, `warpspec tlc`, and CUDA and Metal, which hand these to the CPU. An error the second pass raises is the run's only error, as in TLC, and one in a PROPERTY's predicate is named as that predicate, not as an invariant (`property_evaluation` in `--json`). Under `SYMMETRY`, the default liveness check traces an initial state that violates a property.
- A fixed table (`--slots`) that fills stops at once a model that runs `TLCSet`, `PrintT` or other effects, or has a `SYMMETRY` or `VIEW`, and otherwise still checks the invariants of the state that did not fit before stopping with a capacity error, so an invariant violation on it is reported (exit 12). A failure after the table fills counts only where the level found none before it, so `--slots`, `--compact` and `--spill` on one worker report TLC's first failure. Under `--continue`, a table that fills during Init stops the run before any later initial state.
- warpspec refuses a `tla-gpu-gen` that writes an older generator contract (now 3), whose models list initial states out of Init's order. A checkpoint saved by an earlier release still resumes, and a model under a `VIEW` without temporal PROPERTIES keeps one initial state per view, as before.
- On one worker, explicit `--compact` and `--spill` refuse a model that prints as it searches, as the memory budget already did, and run a model whose only prints are Init's, in Init's order; a pruned successor's failure stops later actions' prints; and a search that spills mid-level prints each state's invariants once.
- Multi-bound action `\E` varies its first bound fastest, and an action's `\A` over a set known only while checking walks its members in TLC's order (first, then the rest last first) when its body forks, raises, or runs effects (`TLCSet`, `Print`/`PrintT`), so the first trace, register values, and the state a `VIEW` keeps match TLC's. That holds for a set of interned values too, which used to stop generation.
- An action's `\E` over `SUBSET S` tries the subsets in TLC's order, smallest first, and a set of strings is taken in TLC's order, by when TLC interned each string, not alphabetically. Under a `VIEW` the wrong order could keep a different state for a view and pass a property TLC finds violated.
- Under a `VIEW`, a liveness check stops with an error when any fair accepting component, not only the one it reports, has a step whose concrete replay TLC can fail on, or when multiple incomparable fair accepting components make TLC's counterexample depend on its fingerprint order.
- `Init`, and an action's `x' \in S` over a set of records, functions, tuples or subsets, take strings in TLC's order too. `Init == x \in {"zz", "aa"}` under a `VIEW` every state shares kept `"aa"` and could pass a property TLC finds violated on `"zz"`; without a `VIEW` the first trace could differ from TLC's.
- Under a `VIEW`, a liveness check also stops with an error when some shortest stem into the reported component, which TLC may replay in place of the reported one depending on its fingerprint order, reaches a concrete state with no step to the stem's next view, where TLC fails with "Failed to recover the next state from its fingerprint".
- `--compact` and `--spill` no longer check an initial state that `SYMMETRY` folds into an earlier one, which TLC never checks and which could fail where TLC passes.
- Under a `VIEW`, a check in one TLC worker's order stops on the first failure in TLC's order instead of a later one met in the same level, and prints TLC's totals at that failure instead of the counts as its level started.
- `warpspec tlc -continue` prints TLC's totals where it stops (generated, distinct, left on queue and depth) instead of the whole search's, and stops with an error where it cannot tell them, as after spilling to disk. Within one state's successors it follows the order Next generates them in, so an error stops it before a later successor's false or failing invariant, which it no longer reports, and the depth counts a successor queued before the stop.
- A `VIEW` that fails on an initial state on Metal or CUDA prints TLC's totals inside Init, without the line saying Init finished.
- The Cranelift JIT counts a successor the `CONSTRAINT` prunes as generated where Next builds it, so a check stopped on a failed check of a pruned successor prints TLC's count.
- Metal's `--compact` and `--spill` size their default candidate buffer from the state's width and the GPU's limits, as the plain search sizes its frontier, so a wide state no longer asks for a 64 GiB buffer.
- A set literal whose member is a record with a sequence field checks when unioned with a conditional set, as in `{m} \cup (IF c THEN S ELSE {})`. It used to stop with an encoding overflow that no wider layout fixed, as did a conditional set of such records unioned with a set built over other records.

## [0.2.1] - 2026-12-03

- The five platform binary npm packages moved to the `@warpspec` scope: `@warpspec/linux-x64-gnu`, `@warpspec/linux-arm64-gnu`, `@warpspec/darwin-arm64`, `@warpspec/darwin-x64` and `@warpspec/win32-x64-msvc`. npm's spam check refused the unscoped Windows package name, so scoped names let Windows npm installs work. `npx warpspec` and `npm install -g warpspec` are unchanged.

## [0.2.0] - 2026-12-03

Most checks no longer need a Rust toolchain. CPU checks compile the model in-process with Cranelift, NVIDIA GPU checks need only the driver, and Apple silicon Macs check on the GPU through Metal. This release also adds TLC's command line (`warpspec tlc`) and exit codes, a pure-Rust front end that matches SANY, and most of TLC's other search modes: simulation, depth-first iterative deepening, `-continue`, checkpoints, state-graph dumps and coverage. New prebuilt binaries cover Intel Macs and Windows x64.

### Breaking changes

- Exit codes now follow TLC wherever TLC defines one. A PROPERTY that fails in an initial state or on a step (`[][A]_v`) exits 13, as TLC files it with liveness; 0.1.0 exited 12. A spec SANY rejects, or a missing spec file, exits 150, and a cfg TLC rejects exits 151; both used to exit 1. The full table is under TLC compatibility below.
- The default CPU backend is now the Cranelift JIT, not a runner compiled with rustc. Pass `--cpu-backend rustc` (or set `WARPSPEC_CPU_BACKEND=rustc`) for the old path.
- NVIDIA GPU checks no longer compile Rust kernels. warpspec writes the kernels as PTX itself and uses NVRTC only when needed (see below).
- Without `--slots`, CPU runs size the fingerprint table themselves. The table starts at 2^20 slots (8 MiB), grows as it fills and spills to disk past a memory budget; 0.1.0 always reserved 2^27 slots (1 GiB). `--slots N` still fixes the size.
- `--int-bits` accepts only 1 to 32, matching TLC's 32-bit integers, and `--slots` accepts at most 2^32.
- Counterexample steps are named by the bare operator, as TLC prints them (`RMPrepare`, not `RMPrepare(r1)`). `--json` keeps the full call in each step's new `call` field.
- Inputs TLC rejects are now rejected too: cfg substitutions of a variable or of an undefined name, substitution chains and cycles, and INSTANCEs that leave a constant or variable unsubstituted or substitute one twice.
- Model libraries loaded with the runner's `gen-cpu-bfs --lib PATH` (not `warpspec check --lib DIR`, which adds a module search directory) use model ABI version 6. Versions 1 to 5 still load, but `--dump-dot` and `--coverage` need version 3 or later.
- `--json` reports no longer carry `unchecked_assumptions`. An ASSUME the generator cannot evaluate now stops the check (exit 1) instead of passing with a warning.

### Zero-toolchain execution and backends

- `warpspec check` compiles a CPU check's model in-process with Cranelift, with no cargo, rustc or C compiler involved. A small spec's first check into an empty cache takes about 0.1 s (it took about 7 s with rustc), and a warm check of a small spec starts in about 10 ms. Search speed is within about 10% of a rustc build.
- The JIT runs every CPU search mode and counterexample traces. It also runs the liveness pass (`PROPERTY`, `WF`, `SF`, `~>`, initial-state and `[][A]_v` conjuncts), including under SYMMETRY, with the same verdicts, counts and lasso counterexamples as the rustc runner.
- `--cpu-backend auto|jit|c|rustc` (or `WARPSPEC_CPU_BACKEND`) picks the compiler. `auto`, the default, tries the JIT first. A model the JIT cannot compile goes to a C compiler if one is on the machine (optional; `WARPSPEC_CC`, then `clang`, `gcc`, `cc` or `zig cc`), and otherwise to the rustc runner, with a note saying why. An explicit `jit` or `c` stops with the reason instead.
- A few models still need the rustc runner. These are models with a VIEW, a state wider than 64 words, or liveness atoms the lowering cannot translate. With no cargo on `PATH`, such a check stops and explains why it needs Rust.
- A checkpoint saved under one CPU backend resumes under any other.
- When a check cannot use the GPU, stderr lists every reason with how to fix it, naming the variable, PROPERTY or flag and its location, and `--json` reports them in `gpu_ineligible`.
- If the spec, cfg, modules and flags are unchanged, a cached check skips the generator (`generate cached` in the summary, `cache.inputs_hit` in `--json`).
- Killing `warpspec` now kills the runner, compiler and generator it started. On Linux this holds under `kill -9` too.

### NVIDIA direct PTX and Apple silicon Metal

- **NVIDIA:** warpspec writes the model's CUDA kernels as PTX in pure Rust, and the NVIDIA driver compiles them, so a GPU check needs only the driver. This covers `sm_70` and newer, including states wider than 64 bits and Windows. Against NVRTC-compiled kernels, the search ran 1.6 to 1.8 times faster on PaxosCommit and LamportMutex, and within 6% on EWD998. The LamportMutex and EWD998 runs predate the GPU's refusal of CONSTRAINT checks on pruned states, so `--gpu` now refuses those configs and the default backend checks them on the CPU. `--compact` and `--spill` run on the GPU, and the PTX is cached per model.
- NVRTC is needed only for `--simulate`, GPUs older than `sm_70`, and models the PTX emitter refuses. If no toolkit, Python wheel or cached copy is found, `warpspec install-nvrtc`, `--install-nvrtc`, `WARPSPEC_INSTALL_NVRTC=1` or a yes at an interactive prompt downloads NVIDIA's redistributable NVRTC (13.5.37 or 12.9.86, whichever compiles for the GPU), checked against pinned SHA-256s. warpspec itself ships nothing of NVIDIA's. `WARPSPEC_CUDA_BACKEND=ptx` or `nvrtc` forces one compiler. See [Direct PTX](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#direct-ptx) and [Finding and installing NVRTC](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#finding-and-installing-nvrtc).
- **Apple silicon:** on macOS 15 or later, `--gpu` and the default backend lower the model to Metal and search it in-process, with no Rust toolchain or Xcode. Metal checks safety and liveness (`PROPERTY`, `WF`/`SF`) and prints invariant, deadlock and lasso counterexamples from the GPU. It also runs `--compact`, `--spill` and `--simulate`, and the fingerprint table grows in place. See [Metal](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#metal) and [Metal liveness](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#metal-liveness).
- `--frontier N` sizes the GPU frontier buffers. A full buffer stops with a hint to raise it.
- The default backend falls back to the CPU, and `--gpu` refuses, for anything the GPU does not run. That includes liveness PROPERTIES on NVIDIA, a VIEW, CONSTRAINT checks on pruned states, TLC's runtime operators, `--no-deadlock`, `--continue`, `--dfid`, `--checkpoint`, `--dump-dot` and `--coverage`. On NVIDIA, counterexample traces are rebuilt on the CPU. See [When a check cannot use the GPU](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#when-a-check-cannot-use-the-gpu).

### TLC compatibility and `warpspec tlc`

- `warpspec tlc [-option] Spec[.tla]` takes TLC's command line, so scripts written for `java tlc2.TLC` can run warpspec instead. It reads TLC's search, checkpoint and output options and prints TLC's messages in TLC's order, framed with TLC's message codes under `-tool`. Options that only tune TLC are accepted with a warning, and options whose output warpspec cannot produce are refused by name.
- `warpspec check` and `warpspec tlc` exit with TLC's codes:

  | Outcome | Exit |
  |---|---:|
  | No error | 0 |
  | Paused by Ctrl-C or SIGTERM under `--checkpoint` | 3 |
  | An ASSUME that is false, not a Boolean, or raises an error | 10 |
  | Deadlock | 11 |
  | An invariant, or a `[]P` PROPERTY, violated | 12 |
  | A temporal PROPERTY, or one that fails in an initial state or on a step (`[][A]_v`), violated | 13 |
  | An error evaluating an action or computing a successor | 75 |
  | An error evaluating an invariant | 76 |
  | A spec SANY rejects, or a missing spec file | 150 |
  | A cfg TLC rejects | 151 |
  | Anything else that stops the check (usage, unsupported construct, capacity) | 1 |

  Four differences from TLC remain. A failed `Assert` in an action exits 75 where TLC exits 14. An error evaluating Init exits 1 where TLC exits 75. An error evaluating a `[][A]_v` property exits 76 where TLC exits 14. `--continue` exits with its highest-ranked failure's code where TLC exits 0. See [Exit codes and TLC's command line](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#exit-codes-and-tlcs-command-line).
- TLC's `TLCGet("level")`, `TLCGet(i)`, `TLCSet(i, v)`, `Print` and `PrintT` run during the CPU search, where TLC runs them. Printed lines appear before the result and in `--json`'s `prints`. A model that calls `TLCSet` searches on one worker. Combinations whose effects TLC orders around a CONSTRAINT or ACTION_CONSTRAINT in a way warpspec cannot match are refused, naming the operator. See [Runtime builtins](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#runtime-builtins).
- The Java-implemented operators of TLC and the CommunityModules are evaluated in ASSUMEs and constant definitions instead of being refused. This covers `ToString`, `SortSeq`, `IOEnv`, the JSON and CSV operators and a seeded `RandomElement`, among others. A call that depends on the state is refused, with its location.
- Counterexamples print through the cfg's `ALIAS`, as in TLC, in text and `--json`. See [ALIAS](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#alias).
- False ASSUMEs are reported in TLC's words. ASSUMEs that fail an `Assert`, raise an error or are not Boolean exit 10 instead of being left unchecked.
- Values are ordered as TLC orders them, so `CHOOSE` and iteration order match TLC. Evaluation errors such as a `CHOOSE` with no match, comparisons across incompatible kinds, an error computing a quantifier's domain, and errors inside `ENABLED` are raised where TLC raises them.

### Language coverage and builtins

- `warpspec-syntax` is a pure-Rust TLA+ parser and semantic checker ported from SANY. It accepts and rejects what SANY does, including user-defined operators, indentation-sensitive `/\` and `\/` lists, proofs, unicode and modules declared after the root in the same file. Its verdicts agree with SANY on 873 modules. The generator now uses it, so a spec SANY rejects is reported with SANY's message and location, and the TLAPS proof modules are built in. See [docs/syntax.md](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/syntax.md).
- The cfg reader matches TLC's and goes further. It reads operator tables (`F(1, 2) = 7`), negative integers, tuples and module-scoped values (`X = [M]v`). POSTCONDITION is refused.
- `VIEW` is supported for safety checking, with fingerprints taken over the view as in TLC.
- SYMMETRY covers sequences of records, nested values and variant records. Canonicalization is much faster, for example 12x on `SimplifiedFastPaxos/Paxos.cfg` and 61x on `FastPaxos.cfg`. Temporal PROPERTIES under SYMMETRY are checked over every state, which avoids verdicts TLC can get wrong over orbits; `--skip-liveness` keeps the reduction for safety.
- Wider instance support, including parameterized instances of modules with variables and `LAMBDA` substitutions.
- New data support:
  - Sparse sets over universes larger than 4,096 values, sized by a `Cardinality(v) <= k` bound.
  - Set filters, maps and `UNION` over runtime sets.
  - Functions whose domain changes at run time, such as bags and zero-based sequences.
  - Records whose fields differ by kind.
  - Sequences up to 128 bits wide.
  - Constant sets larger than 4,096 values.
  - `SelectSeq` with a test that reads state.
  - `RECURSIVE` operators evaluated up to 4,096 calls deep.
- `[][]P` is checked as `[]P`.
- Of the 191 exhaustive tlaplus/Examples models, 153 now generate. 149 of those match TLC's counts or violation (136 exact counts and 13 violations), and none differs; the other 4 have no comparable TLC result. See [docs/benchmarks.md](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/benchmarks.md#tlaplusexamples-coverage).

### Search modes, spilling and checkpointing

- `--simulate` walks random behaviors, as TLC's `-simulate` does, with `--num-traces` (default 10,000), `--depth` (default 100) and `--seed`. A seed gives the same behaviors on the CPU, Metal and NVIDIA. See [Simulation](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#simulation).
- `--dfid MAX_DEPTH` searches by depth-first iterative deepening, as TLC's `-dfid` does, with matching distinct counts at every depth. See [Depth-first iterative deepening](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#depth-first-iterative-deepening).
- `--continue` keeps searching past invariant violations, deadlocks and overflows. It then reports each failure with its count and a shortest trace, and `--json` lists them under `violations`. See [Continuing past violations](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#continuing-past-violations).
- `--checkpoint DIR` saves the CPU search at level boundaries, every `--checkpoint-interval` seconds (300 by default), and on Ctrl-C or SIGTERM, which exits 3. `--recover DIR` resumes it to the exact counts and verdict of an uninterrupted run. See [Pausing and resuming](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#pausing-and-resuming).
- `--compact BUCKETS --spill DIR` moves the visited set and frontier into host memory and then files once they outgrow the compact table or GPU memory, with exact counts, on the CPU, Metal and NVIDIA. `--spill-ram` bounds host memory; it defaults to half of available memory, within a container's cgroup limit on Linux. See [Spilling to host memory and disk](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#spilling-to-host-memory-and-disk).
- `--dump-dot PATH` writes the state graph as Graphviz DOT in the form TLC's `-dump dot,actionlabels` writes. `--coverage` prints TLC-style per-action `distinct:generated` counts. See [State graph and coverage](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/architecture.md#state-graph-and-coverage).
- `--no-deadlock` turns deadlock checking off at run time and reuses the cached model.
- Counterexamples now cover more cases:
  - A liveness violation prints its lasso states as TLC does (`lasso_trace` in `--json`), using the shortest stem and cycle.
  - A violated `[][A]_v` PROPERTY prints a shortest behavior through the failing step.
  - Errors evaluating an invariant (76) or computing a successor (75) print the trace that leads to them.
- `--json` adds `mode`, `cpu_backend`, `prints`, `alias`, `simulation`, `coverage` and `stats.dfid`.

### Correctness and verification

- Fixed:
  - `\div` by a negative divisor now floors, as TLC does.
  - A negative constant before an operation such as `(-1) + (IF ...)` is no longer evaluated as the negation of the whole sum.
  - A state past an invariant's integer bound now reports the invariant violated (12), not an encoding overflow (75).
  - CONSTRAINT and ACTION_CONSTRAINT now behave as in TLC: invariants and properties are also checked on the states and steps they prune, and several constraints are evaluated in cfg order.
  - `[x \in S |-> e][k]` evaluates `e` at `k` alone, so an error at another key no longer stops the run.
- Every counterexample can be checked against TLC with `cargo xtask verify validate-traces`, which replays each trace step by step with TLC as an independent oracle.
- Differential fuzzing against TLC runs nightly (`cargo xtask fuzz diff`), and `cargo xtask fuzz` plugs warpspec into [FuzzTLA](https://github.com/tlaplus/model-checker-hardening). See [docs/fuzzing.md](https://github.com/praveenperera/warpspec/blob/v0.2.0/docs/fuzzing.md).
- A cross-backend differential test holds the Cranelift, C, Metal and CUDA lowerings to rustc's results bit for bit, under UBSan and ASan.
- Chaos, metamorphic, stress and sanitizer suites cover table sizing, spilling and thread counts, and CI runs on every pull request.

### Packaging and platforms

- Prebuilt binaries ship for Linux x64 and arm64 (glibc 2.28 or newer), macOS on Apple silicon and Intel (new), and Windows x64 (new).
- Install with `install.sh` on Linux and macOS:

  ```sh
  curl -LSfs https://github.com/praveenperera/warpspec/releases/latest/download/install.sh | sh
  ```

  On Windows, use `install.ps1` in PowerShell:

  ```powershell
  & ([scriptblock]::Create((irm https://github.com/praveenperera/warpspec/releases/latest/download/install.ps1)))
  ```

  You can also use `npx warpspec` or `npm install -g warpspec` (new `warpspec-darwin-x64` and `warpspec-win32-x64-msvc` packages).
- On Windows the cache defaults to `%LOCALAPPDATA%\warpspec`, and bundled modules checked out with CRLF line endings are still recognized.

## [0.1.0] - 2026-12-01

- Add the `warpspec` command: `warpspec check Spec.tla [Spec.cfg]` generates the model, compiles it into a cached runner (`~/.cache/warpspec`) and checks it on an NVIDIA GPU or every CPU core, printing a TLC-style summary (and shortest counterexample trace on safety/deadlock violations) or, with `--json`, one JSON object. Its exit codes are TLC's: 0 for no error, 12 for a violated invariant or safety/action property, 13 for a violated liveness property, 11 for deadlock, 10 for a false assumption, 76 for an error evaluating an invariant and 75 for one computing a successor, and 1 when the check couldn't run. `warpspec gen` writes only the generated Rust.
- Add shortest counterexample traces with decoded TLA+ states for invariant and deadlock violations (`--no-trace`, `--trace-limit N`), in both TLC text output and `--json`
- Add CPU liveness, `WF`/`SF` fairness, and initial/action `PROPERTY` checking via generalized Büchi automata over the explored state graph (pass `--skip-liveness` for safety only)
- Bundle `CommunityModules`, `TLCExt` and `Randomization` into `tla-gpu-gen`, removing the need for `--lib` on specs that extend them
- Each GitHub release ships `warpspec` and `tla-gpu-gen` for Linux x86_64 and arm64 (glibc 2.28 or newer) and Apple silicon, with SHA-256 checksums, an `install.sh` that installs them into `~/.local/bin` (`curl -LSfs https://github.com/praveenperera/warpspec/releases/latest/download/install.sh | sh`), and `cargo binstall` metadata
- Publish `warpspec` to npm: `npx warpspec check Spec.tla` or `npm install -g warpspec`. The `warpspec` package runs the binaries from `warpspec-linux-x64-gnu`, `warpspec-linux-arm64-gnu` or `warpspec-darwin-arm64`, which each hold the release's `warpspec` and `tla-gpu-gen`, and needs no install script
- Add the `skills/warpspec` agent skill for modelling a design in TLA+ and reading `warpspec check --json`
- Replace the 26 Python and shell maintenance scripts in `scripts/` with `cargo xtask` (including sharded parallel PTX compilation for GPU corpus verification)
