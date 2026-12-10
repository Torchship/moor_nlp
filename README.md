# moor_nlp

Torchship's NPC speech matcher as a [mooR](https://github.com/timbran-project/moor) native verb library.

* **`nlp-core`** is an exact port of the MOO `$intent_matcher` (v2.0): tokens, typo correction, menu items and quantities, IDF-weighted phrase scoring, the polarity, negation, price, menu and repeat rules, slots, and scoped entities. On every golden case it gives the result map the MOO gives, field for field.
* **`nlp-embed`** is the semantic rescue. When the lexical matcher answers NONE or AMBIGUOUS, the line is embedded with e5-small-v2 (ONNX Runtime, CPU or CUDA) and compared to the NPC's phrases. A NONE sink competes as an intent. The nearest intent is accepted only above a calibrated threshold and margin, and stricter ones apply to side-effect intents (buy, sell, work...). A lexical MATCH is never changed.
* **`moor-nlp`** is the `cdylib` the daemon loads: `match`, `tokens`, `embed`, `similarity`, `status`, `reload`.
* **`harness`** runs the library inside a real mooR kernel and world for the tests.

## How it works

A player says something to an NPC ("Phlox, gimme two cold ones"). `#383:handle_spoken_intent` calls `$intent_matcher:match(text, profiles, scoped, options)`, which returns one *intent* (`buy`, `menu_query`, `greeting`, `NONE`…) or says it is unsure. The NPC then acts on that intent.

The matcher has two stages:

1. A **lexical classifier**. It is deterministic and every score can be explained. Staff tune it live from MOO properties, with no retraining. It answers every line, and its MATCH is final.
2. A **semantic rescue** (only when the library is loaded with a model). It gets a second look only at the lines the first stage left NONE or AMBIGUOUS.

Inputs:

| argument | what it is |
|---|---|
| `profiles` | the NPC's intents (`:intent_profiles_for`): per intent, the authored `phrases` (with `<slot>` placeholders such as `give me a <item>`), plus `speech_act`, `topic` and an optional `prior` |
| `scoped` | objects the line may refer to (people and things in the room), for slots |
| `options` | from `#383:intent_options`: `menu` (the shop's items), `drop` (the names the speaker knows this NPC by), `last_order`, and `context` (what this NPC last answered, if within `.context_window` = 180 s) |

The word lists and dials below are properties of `$intent_matcher`. The values are the live ones at rev 26.

### 1. Normalising text

Player lines and authored phrases go through the same `tokens()`, so they meet in the same vocabulary:

* The text is lower-cased. Apostrophes and curly quotes are removed, so "don't" becomes "dont". The text is split on anything that is not a–z or 0–9. A `<slot>` in a phrase becomes the token `xslotx`.
* **`.slang`** (74 entries) expands contractions and slang: `dont` → `do not`, `im` → `i am`, `gimme` → `give me`, `wanna` → `want to`.
* A **light plural stemmer** handles `-ies` → `-y`, `-ches`/`-shes`/`-sses`/`-xes` → drop `es`, and otherwise drops a final `s`. It never touches `-ss`, `-us` or `-is` endings, or the words in `.stem_exceptions` (`bus`, `chess`, `cheers`, …).
* **`.canon`** (33 entries) folds synonyms onto one word: `apologise`/`apology` → `sorry`, `cheers`/`appreciate` → `thank`, `bring` → `give`.
* The NPC's own names (`drop`) are removed from the line, so "Phlox" or "bartender" counts neither for nor against an intent.

### 2. Menu items and quantities (NPCs with a menu)

The shop's menu becomes a **lexicon** of item surfaces, longest first.

* **`.item_slang`** maps phrases onto items first: "cold one" → beer, "cuppa" → coffee.
* The line is scanned left to right. At each position the longest surface whose every word matches is taken. If none matches, a single *significant* word that names only one item is taken; significant means not a stopword and not a measure word.
* Words match fuzzily: an edit distance (Damerau–Levenshtein, so a transposition costs 1) of at most 1, or 2 for words of 8 letters or more. Words shorter than 4 letters must match exactly, and a word the matcher already knows is never bent into an item.
* The **quantity** is the digit or cardinal ("two", "a couple"…) just before the item. Measure words (`pint`, `glass`, `of`, `cold`…) between the number and the item are skipped. The quantity is clamped to 1–20, and repeats of one item add up.
* The item's span is replaced by `xslotx`, so "give me two cold ones" now looks like the phrase "give me a `<item>`".

### 3. Typo correction

* A token is a candidate for correction when it is 4 letters or longer, has no digit, and is not *known*. Known words are the index vocabulary, `.common_words`, filler, cardinals, sentiment words and menu words.
* It is replaced by the closest vocabulary word with the same first letter, within edit distance 1 (2 for 7 letters or more).
* Short same-length words must be anagrams of each other, so "mneu" can become "menu" but "beat" cannot become "best".
* At most `.max_fixes` = 4 words per line are tried. The fixes are returned in `fixes`.

### 4. Scoring phrases: IDF-weighted F-score

The NPC's **merged profile set** is built from its own profiles, plus `.extra_phrases` for the intents it already has (phrases confirmed by staff, see below), plus `.move_profiles` (`menu_query`, `price_query`) when it has a menu and `buy`. This set is indexed once and cached:

* Each phrase becomes the **set** of its tokens, less filler (`please`, `mate`, `pal`, `actually`…).
* Each token is weighted by intent-level **IDF**: `ln(1 + N / df)`, where N is the number of intents and df is how many intents use the token. A word only one intent uses ("menu", "haircut") weighs a lot. A word every intent uses ("you", "the") weighs little. `xslotx` weighs `.slot_weight` = 1.5.

For a line, take its distinct non-filler tokens. A token the index has never seen still counts, with `.unknown_weight` = 1.0, so unexplained words lower the score. For each phrase that shares at least one token (found through posting lists):

```
m         = weight of the tokens the line and the phrase share
recall    = m / weight of the phrase
precision = m / weight of the line
F         = (1 + β²) · P · R / (β² · P + R),   β = .beta = 1.5 (recall counts more)
```

An intent's score is its best phrase's F, plus its `prior` (clamped to ±0.1). Order of words does not matter. What matters is how much of a phrase the line covers, and how much of the line the phrase explains, weighted by how telling each word is.

### 5. Guards

The scores are then adjusted by factors that catch what a bag of words misses:

| guard | rule | factor |
|---|---|---|
| transaction verb | the line's verb and the phrase's verb are different transactions (`.transaction_verbs`: "borrow" vs "buy", "sell" vs "rent") | ×0.4 |
| content coverage | the line's content words (not function words, filler or numbers) that the phrase explains. A `<slot>` phrase also absorbs menu words and the names of objects in scope | ×(0.5 + 0.5 · explained share). At least 0.8 when the phrase is fully covered; at least 0.75 for a social intent that explains any word |
| question word | the line opens with one wh-word and the phrase with another ("where…" vs "what…") | ×0.6 |
| statement | "I'm not / I don't / I haven't…" weakens query and request intents (not `buy` or `job_quit`) | ×0.6 |
| offer | "…for you" weakens phrases that ask "…me…for…" | ×0.5 |
| polarity | a `compliment`/`insult` phrase that leans on sentiment words, when the line has none (`.pos_words`, `.neg_words`) | ×0.5 |

**Greetings** are peeled off. "Hello there, a beer please" is scored again without the greeting, and the second score is kept when the rest is a non-social intent at threshold.

**Negation** is detected separately: "never mind", "cancel", or `not`/`no`/`never` before an action verb (`.act_verbs`: want, need, take, buy, quit…). Up to a few soft words may come between ("don't really want"). Questions like "don't you sell…" do not count as negation, nor do hedged lines with `.polite_words` ("would you mind…").

### 6. Rules

Some lines are better decided by a rule than by a score. The rules run in this order; the first that applies decides, and puts its intent at the top with a score of at least threshold + 0.2:

| rule | when | result |
|---|---|---|
| set phrase | the whole line is in `.exact_lines` ("who are you", "name", "…and you are") | `identity_query` |
| repeat | only repeat words and numbers ("another", "same again", "two more"), no item, not negated | `repeat`, with `last_order` re-quantified ("another" = 1; "same again" keeps the old quantities). With no last order: NONE, but the NPC may ask whether you want to buy |
| price of the last order | "how much was that", "what do I owe": only `.back_ref_words`, with a price cue or "owe", and a last order | `price_query` for the last order |
| price of an item | an item plus "price"/"cost"/"charge"/"how much" | `price_query` |
| bare item | an item, not negated, and nothing else strongly scored (not price, menu, sell or gift questions, and the top score is under threshold + 0.15) | `buy` |
| acknowledgement | within `context_window` of the NPC's last answer, a line made only of `.ack_words` ("cool", "no problem", "got it"), without "you" | NONE, reason `acknowledgement`: the NPC nods |
| sentiment | more `.neg_words` than `.pos_words` and nothing better ("you're a creep"), or the reverse | `insult` / `compliment` |

### 7. The decision

The intents are ranked by score. Then, in order:

* **NONE** when the best intent is `NONE`. Every profile set has a NONE class of junk phrases ("random chatter", "just kidding", "*waves*"), which competes like any intent.
* **NONE, "below threshold"** when the best score is under `.threshold` = 0.45. The NPC may ask a clarifying question about its best guess (`clarify` = 1) only when that guess scored at least `.clarify_floor` = 0.3. Otherwise it gives a puzzled look.
* **AMBIGUOUS** when the runner-up scores at least `.ambiguity_ratio` = 0.88 of the best and is a different intent. Siblings in `.intent_families`, such as `identity_query`/`identity_request`, are not counted as ambiguous.
* **MATCH** otherwise.
* A negated line ("I don't want a beer") can never MATCH a **side-effect intent** (`.side_effect_intents`: buy, sell, work, job_*, gig_*, vouch, haircut, repeat…). It becomes NONE "request turned down", and the NPC answers from `.declined_msgs`.

On a MATCH, **slots** are filled. The slot text is what follows the phrase's anchor word (the word before `<slot>`), or the last trade verb, with articles skipped. A leading number becomes `quantity`. When a slot names something in scope, it is resolved to an **entity**: each object's labels are scored by word overlap (hits ÷ shorter length). A prefix match scores at least 0.8, and a shared word of 4 letters or more at least 0.75. The entity is a MATCH at 0.5 or more, unless the runner-up is within 0.92, or two objects have the same exact label (then AMBIGUOUS). Labels are fetched from the MOO only when a slot needs them, in one `:entity_labels_all` call.

Two lines, as the live matcher reads them for Phlox:

| line | tokens | result |
|---|---|---|
| "gimme two cold ones, mate" | `give me two xslotx mate` (gimme expanded, "cold one" → beer, "mate" is filler) | MATCH `buy`, "menu item with a request", 2 × bottle of beer |
| "whats on the mneu" | fix `mneu` → `menu` | MATCH `menu_query` via "what is on the menu", score 1.0 |

### 8. Semantic rescue (`nlp-embed`)

It runs only when the lexical stage answered NONE or AMBIGUOUS, no rule decided the line, the line was not turned down, and it has content words.

* **Encoder.** intfloat/e5-small-v2 (33M parameters, 384 dimensions) as ONNX, on CUDA or CPU. The text is prefixed with `query: ` and cut to 128 word pieces. Vectors are mean-pooled over the tokens and L2-normalised, so cosine similarity is a dot product.
* **Phrase table.** Every phrase of the merged profile set is embedded once, with `<item>` written as the bare word `item`. This happens on a background thread the first time a set is seen (that line stays lexical), or at startup through `warm`.
* **Nearest intent.** The line is embedded, and each intent scores its best cosine over its phrases.
* **NONE sink.** The set's own NONE phrases, plus 186 out-of-scope lines in `none_exemplars.txt`, compete as one more intent. If the sink is nearest, the line stays NONE. This halved the false accepts in calibration at no cost in recall.
* **Acceptance.** The top intent must reach **tau 0.91** and lead the runner-up by **0.015**. Side-effect intents (plus `borrow` and `steal`) need **0.92** and **0.04**, and must not be negated, because a wrong accept there costs the player money or a job.
* **Result.** An accepted rescue becomes a normal MATCH (`matcher` = `v2+semantic`), and slots are filled as above. A rejected guess is still returned in `result["semantic"]`, which is how it reaches the near-miss log.

On the held-out test split, the rescue answers 65 of 268 in-scope lines the lexical stage missed. It gets 4 wrong, all sibling intents, and accepts 3 of 363 out-of-scope lines. Calibration, the model comparison and the rejected alternatives are in [`eval/REPORT.md`](eval/REPORT.md):

* blending lexical and semantic scores (§7);
* cross-encoder rerankers (§8);
* fine-tuning, which is not done yet.

### 9. Speed and safety

* **Caches.**
  * Profile indexes and menu lexicons are cached by a hash of their content (LRU, `.cache_max` = 40).
  * The library rebuilds its copy of the config whenever a `$intent_matcher` property it reads is replaced.
  * Phrase tables are keyed by their content and `.drop_phrases`, so an edited phrase can never be served from a stale table.
  * Line vectors are cached (4,096).
* **Bounded waits.** A line waits at most `MOOR_NLP_DEADLINE_MS` (150 ms) for the encoder. When the encoder is busy, or a set's table is not built yet, the line stays lexical. A lexical match takes milliseconds.
* **Failures.**
  * If the model fails to load, the library stays lexical.
  * A panic inside the library reaches MOO as an `E_INVARG`, and the library keeps working.
  * If the library is not loaded at all, `:match` raises, and the NPC treats the line as not understood. There is no MOO fallback on Torchship any more; `ref/verbs.moo` has the old MOO matcher.

### 10. What the NPC does with the result

`#383:handle_spoken_intent` sends a MATCH to `:handle_intent`, and stores the intent as `context` for the next line. Anything else goes to `:answer_unmatched`:

* a turned-down request gets a `.declined_msgs` line;
* an acknowledgement gets a nod;
* a near miss gets a clarifying question in the NPC's own words, rate-limited per speaker;
* everything else gets a wordless puzzled look, so a speaker never meets dead air.

Every line is logged with `:record`, and near misses are kept for staff (next sections).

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
set_verb_native($intent_matcher, "match", "moor_nlp", "match");
set_verb_native($intent_matcher, "tokens", "moor_nlp", "tokens");
add_verb($intent_matcher, {#36, "rxd", "native_status"}, {"this", "none", "this"});
set_verb_native($intent_matcher, "native_status", "moor_nlp", "status");
```

Torchship runs it this way since 2026-12-10, with no MOO fallback. The library parses every line. The MOO pipeline verbs (`build_index`, `index_for`, `lexicon`, `lexicon_for`, `find_items`, `score_tokens`, `negated`, `correct`, `content_guard`, `same_family`, `slots_for`, `resolve_entity`, `entity_words`, `strip_greeting`, `polarity_guard`, `words_only`) and the `.index_cache`/`.cache_order` properties were deleted.

What stays in MOO on `$intent_matcher`:

* the word tables and dials the library reads;
* `:record`, `:note_failure`, `:note_near_miss`, `:review_near_miss` and `:run_probe`;
* `:entity_labels` and `:entity_labels_all`, which the library calls back;
* `:word_like` and `:lev`, which `#383:clarify_shares_word` uses.

`ref/verbs.moo` is the MOO matcher as it was at rev 26, verb for verb. To go back to it, program those verbs again from that file and set `:match` and `:tokens` from it, which makes them MOO verbs again.

If the daemon starts without the library, `:match` raises. Callers treat that as "not understood": `#383:handle_spoken_intent` logs it to `.failures` and the NPC gives a puzzled look. No NPC understands speech until the library is back.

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

`:review_near_miss` does the work. Confirm and none bump `.rev` and run `:run_probe()` before and after; a change that makes the probe set worse is reverted and the lines it broke are shown. The library picks the new phrase up on the next line: it rebuilds its config when `extra_phrases` changes, and keys its phrase tables by content. `tests/reviewed_phrases.rs` checks that the port hears reviewed phrases (including NONE ones) as the MOO does.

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
