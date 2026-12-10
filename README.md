# moor_nlp

Torchship's NPC speech matcher as a [mooR](https://github.com/timbran-project/moor) native verb library.

* **`nlp-core`** is an exact port of the MOO `$intent_matcher` (v2.0, rev 16): tokens, typo correction, menu items and quantities, IDF-weighted phrase scoring, the polarity, negation, price, menu and repeat rules, slots, and scoped entities. On every golden case it gives the result map the MOO gives, field for field.
* **`nlp-embed`** is the semantic rescue. When the lexical matcher answers NONE or AMBIGUOUS, the line is embedded with e5-small-v2 (ONNX Runtime, CPU or CUDA) and compared to the NPC's phrases. A NONE sink competes as an intent. The nearest intent is accepted only above a calibrated threshold and margin, and stricter ones apply to side-effect intents (buy, sell, work...). A lexical MATCH is never changed.
* **`moor-nlp`** is the `cdylib` the daemon loads: `match`, `tokens`, `embed`, `similarity`, `status`, `reload`.
* **`harness`** runs the library inside a real mooR kernel and world for the tests.

## Build

```sh
cargo build --release -p moor-nlp                                   # CPU (default feature "cpu")
cargo build --release -p moor-nlp --no-default-features --features gpu   # CUDA 12 + cuDNN 9
scripts/fetch-model.sh                                              # model.onnx etc., sha256-checked
```

The library is `target/release/libmoor_nlp.so`. The `gpu` build also writes `libonnxruntime_providers_cuda.so` and `libonnxruntime_providers_shared.so` beside it. Ship them in the same directory, and put CUDA 12 (cudart, cublas, cublasLt, cufft) and cuDNN 9 on `LD_LIBRARY_PATH`. If the host driver is older than the CUDA the provider was built with (driver 535 = CUDA 12.2, provider built with 12.4+), the kernels fail with `cudaErrorInvalidKernelImage`; add NVIDIA's `cuda-compat` libraries (e.g. `cuda-compat-12-8`) ahead of them on `LD_LIBRARY_PATH`. If the GPU cannot be used, the library falls back to CPU (`MOOR_NLP_DEVICE=auto`).

mooR revision: built against `moor-native-verb` at 28e34c5 (v2.0-release). The native ABI is checked when the daemon loads the library.

## Install in the game

For Torchship's stack (image, compose change, checks, rollback) see [`deploy/README.md`](deploy/README.md).

```sh
moor-daemon ... --native-library /opt/moor-nlp/lib/libmoor_nlp.so
```

| env | meaning | default |
|---|---|---|
| `MOOR_NLP_MODEL` | model directory (`models/e5-small-v2`); unset = lexical only | unset |
| `MOOR_NLP_DEVICE` | `auto`, `cpu` or `cuda` | `auto` |
| `MOOR_NLP_THREADS` | ONNX intra-op threads on CPU | 4 |
| `MOOR_NLP_DEADLINE_MS` | longest a line waits for the encoder before staying lexical | 150 |
| `MOOR_NLP_INT8` | `1` = int8 model on CPU | 0 |

Then, as a wizard:

```moo
add_verb($intent_matcher, {#36, "rxd", "native_match"}, {"this", "none", "this"});
set_verb_native($intent_matcher, "native_match", "moor_nlp", "match");
add_verb($intent_matcher, {#36, "rxd", "native_status"}, {"this", "none", "this"});
set_verb_native($intent_matcher, "native_status", "moor_nlp", "status");
```

Rename the MOO `:match` to `:match_moo` and give `:match` this body, so that the MOO port answers whenever the native call raises (library not loaded, verb unbound...). Argument errors still raise in the caller, as before:

```moo
try
  return this:native_match(@args);
except e (ANY)
  e[1] in {E_ARGS, E_TYPE} && raise(e[1], e[2]);
  return this:match_moo(@args);
endtry
```

To build the phrase tables at startup instead of on each set's first line, bind `warm` too and call it from an `on_server_started` hook (`#0:register_server_started_hook($intent_matcher)`):

```moo
add_verb($intent_matcher, {#36, "rxd", "native_warm"}, {"this", "none", "this"});
set_verb_native($intent_matcher, "native_warm", "moor_nlp", "warm");
```

```moo
":on_server_started() => queue every speaking NPC's profile set for the native phrase tables.";
sets = [];
for o in ($ou:descendants(#383))
  ticks_left() < 50000 && suspend(0);
  if (is_player(o) || !`o:speaks_to_players() ! ANY => 0')
    continue;
  endif
  p = `o:intent_profiles_for() ! ANY => 0';
  if (typeof(p) != TYPE_MAP)
    continue;
  endif
  shop = `o.shop ! ANY => $nothing';
  m = 0;
  if (typeof(shop) == TYPE_OBJ && $recycler:valid(shop) && $ou:has_callable_verb(shop, "menu_match_pool"))
    m = `shop:menu_match_pool() ! ANY => {}' ? 1 | 0;
  endif
  sets[tostr(m, value_hash(p))] = {p, m};
endfor
`this:native_warm(mapvalues(sets)) ! ANY => 0';
```

It returns at once; the tables are built on a background thread once the model is loaded (18 sets for 148 NPCs in 2026-12). A table is cached under a hash of its content (the merged phrases and `.drop_phrases`), so a set edited after warm-up is a new table built on its first line, never the old one. Warming is an optimisation only: a set that was not warmed works as before.

Labels of the objects in scope, when a slot needs them, are fetched with one call to `this:entity_labels_all(objs)` (one `:entity_labels` list per object, in order) if the matcher has that verb, else with one `this:entity_labels(o)` per object. Torchship's `$intent_matcher` has `:entity_labels_all`.

The library reads the matcher's tables and dials from `this` (`Config::PROPERTIES`). It rebuilds them whenever one of those properties is replaced, so bumping `.rev` or editing a word list takes effect on the next call. `this:native_status()` shows the versions (`library`, and `commit`: the `git describe` the `.so` was built from, `-dirty` for uncommitted changes; `gpu_build`), the model state (`off`, `loading`, `ready`, `failed` plus the error), the provider and the rescue counters.

## Near misses and staff review

Lines the matcher nearly understood are kept for staff, in MOO (the library needs nothing for this). `$intent_matcher:record` calls `:note_near_miss` for every heard line. That keeps AMBIGUOUS lines, NONE "below threshold" lines scoring at least `.clarify_floor`, and lines where the native model guessed an intent but did not accept it (`result["semantic"]`). They go in `.near_misses`, one entry per lower-cased line with a count and the speakers' `character_id`s, at most `.near_miss_max` (200).

Staff review them with `@nearmiss` (on the builder class, staff only):

| command | effect |
|---|---|
| `@nearmiss` / `@nearmiss <n>` | list (most heard first) / one in full: the best guess, the runner-up, the model's guess |
| `@nearmiss/confirm <n> [= <intent>[: <phrase>]]` | add the line (or `<phrase>`) to `.extra_phrases[<intent>]`, so every NPC whose set has that intent hears it |
| `@nearmiss/none <n>` | add it to `.extra_phrases["NONE"]`: the junk class every set has, which is also the semantic NONE sink |
| `@nearmiss/drop <n>` | discard it; that line is not kept again |
| `@nearmiss/undo <review>` / `@nearmiss/reviews` | take a confirm/none back out / the last reviews |

`:review_near_miss` does the work. Confirm and none bump `.rev` and run `:run_probe()` before and after; a change that makes the probe set worse is reverted and the lines it broke are shown. Both copies of the matcher pick the new phrase up on the next line: the MOO index is keyed by `.rev`, and the library rebuilds its config when `extra_phrases` changes and keys its phrase tables by content. `tests/reviewed_phrases.rs` checks that the port hears reviewed phrases (including NONE ones) as the MOO does.

## Tests

```sh
cargo test --release -p nlp-core          # golden parity with the MOO matcher, unit tables, fuzz
cargo build --release -p moor-nlp && cargo test --release -p harness   # inside a mooR kernel
cargo build --release -p moor-nlp --features test-hooks --target-dir target/hooks   # for tests/panic.rs; never install this one
cargo test --release -p nlp-embed         # needs the model (scripts/fetch-model.sh); skips without it
```

* `nlp-core/tests/golden_match.rs` covers 14,245 recorded MOO results: the speech log, every profile phrase, the probe set, scoped-entity cases and generated variants. `golden_units.rs` covers each stage (tokens, lev, correct, find_items, negated, slots_for, resolve_entity...). `fuzz.rs` checks properties on random input (no panics, determinism, a lexical MATCH is kept) and that lines up to 100,000 characters answer in milliseconds. `repeat_rule.rs`: "another one of those" and the other pronoun repeats (rev 17). `context_rules.rs`: conversation context (rev 18): "no problem" just after the NPC answered is an acknowledgement, and "how much was that?" asks the price of the last order.
* `harness/tests/native.rs` puts every golden case through `moor_kernel` with the library bound as a native verb, including the `entity_labels` callbacks, raised errors, opaque values and many threads. `batch_labels.rs`: with `entity_labels_all` defined, one label callback per line (1,694 instead of 60,045 over the corpus) and the same answers; a bad batch answer raises. `rebuild.rs`: a changed table is read again. `semantic.rs`: the model is loaded inside the kernel and rescues lines. `panic.rs`: a panic in the library is an E_INVARG in the calling verb, the `:match_moo` fallback answers, and the library keeps working; the release library has no hook.
* `nlp-embed/tests/semantic.rs` checks token ids and vectors against the Python reference (cos > 0.9999), the calibrated rescue metrics on the held-out split, the decision rule, the busy and cold-table paths, that long lines are cut to the model's 128 tokens, and that a tampered model is refused.

Regenerate the golden fixtures from a live game with `fixtures/golden/runner.moo` and `fixtures/golden/build.py` (see `fixtures/golden/README.md`). The calibration of the semantic stage is in `eval/REPORT.md`.
