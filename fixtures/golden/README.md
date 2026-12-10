# Golden corpus for `$intent_matcher` (#2145DA-A256B75E07)

Recorded from the live Torchship mooR world on 2026-12-09, from matcher `.rev` 16, `.version` "v2.0", 88 `.probe_set` lines.
`../config.json` is identical to the live tables at that time (checked key by key against `raw/config_live.json`).
Every expected value was produced by the real verbs, run as the `zero` wizard in forked background tasks. The speaker is always
Vesper (`#0000FC-A18ADDBF18`). Nothing in the game was changed except the matcher's own `.index_cache` / `.cache_order`. No NPC handler,
`say` or notify ran, and no character was connected.

## Layout

| path | what |
|---|---|
| `cases.jsonl` | 14245 full `match()` calls, one JSON object per line |
| `profiles/<key>.json` | 35 profile sets: 17 distinct `n:intent_profiles_for()` (base) + 18 merged `full` sets (see below). key = first 12 hex chars of MOO `value_hash()` |
| `menus/<key>.json` | 6 distinct `opts["menu"]` pools (`:menu_match_pool()`): LIST of `[match_text, generic, price, display_name]` |
| `units/*.jsonl` | direct calls of the helper verbs, `{"args": [...], "expect": ...}` plus `ref`/`ctx` where noted |
| `npcs.json` | census of the 148 speaking NPCs (descendants of #383, not players, `:speaks_to_players()` true): npc, name, parent, location, profiles key, full key, menu key, drop, nscope |
| `build.py` | converts `raw/` into the files above and validates them (`python3 build.py`) |
| `runner.moo` | the MOO batch runner used for every case group (`@OUT@ @SPECS@ @A@ @B@` substituted, then `eval()`ed) |
| `raw/` | the files exactly as pulled from the file worker (`raw/cases/specs_*.json` are the input specs for each group) |
| `NOTES.md` | progress log |

## cases.jsonl

```
{"id": "variant-17", "group": "probe|log|phrase|variant|scope",
 "npc": "#obj", "npc_name": "...", "line": "...",
 "profiles": "<key>",          # n:intent_profiles_for(), the map passed as arg 2
 "full_profiles": "<key>",     # the merged set match() builds internally (for the index-level units)
 "scoped": [{"obj","valid","name","labels"}...],   # exactly the LIST passed as arg 3, in order
 "options": {"menu": "<menukey>"|null, "drop": [...], "last_order": [...]|null, "slot_terms": null, "debug": 1},
 "meta": {...},                # how the line was made (kind, base line, phrase, want for probes, log status...)
 "expect": {...}}              # the full match() result
```

Rebuild the real call as `match(line, profiles[profiles], [s.obj for s in scoped], options')`. In `options'`, `menu` is replaced
by the menu file's contents, and keys whose value is null are left out (`last_order` and `slot_terms` are absent from the real
options map then). `valid`/`labels` are what `$recycler:valid(o)` and `:entity_labels(o)` returned. resolve_entity skips objects
with valid = 0.

Groups:
- **probe** (88): every `.probe_set` line with run_probe's setup: its 5 NPCs, `scoped = {}` (recorded as `[]`), and run_probe's
  `last` map as `last_order` (Phlox `{{#-1,182,"bottle of beer",1}}`, Artem `{{#-1,103,"coffee",1}}`). All 88 give the expected
  answer (`meta.want`).
- **log** (349): every distinct (npc, text) in `.log` at run time (399 entries) against that entry's NPC, with real scope and
  options. 1 NPC (#243E94-A2599A2C3B) is no longer valid and was skipped. `meta` keeps the status/intent the log recorded. These
  can differ from `expect` because the matcher has changed since some of the lines were logged.
- **phrase** (6282): one representative NPC per distinct (profile set, menu) combination (21 NPCs), and every phrase of every intent
  of the **merged full set** (extra_phrases and move_profiles included). A phrase with a `<slot>` appears twice: raw
  (`kind: raw_slot`) and filled (`kind: filled`, `meta.fill`), with a menu display/match name when the NPC has a menu, else
  pistol/medkit/rusty bolts/... (whiskey/beer/... for `<drink>`).
- **variant** (5986): all 17 variant kinds on each probe line (typo_drop/double/swap/subst on a word of 4 or more letters,
  greet_hey "hey, ", greet_name "hi Roy, ", greet_morning, neg_dont_want, neg_never_mind, polite_please, polite_mate, upper,
  curly (’ or ‘…’ / “…”), punct, name_tail, name_head, compliment_prefix), and 3 rotating kinds on every 7th phrase line. Then
  73 `special` lines × 25 NPCs (yes/no/thanks/beer, "", " ", "     ", a 600-character line, café ñ 日本, quantities "2 beers",
  "three coffees", "a pint of pyrosec", "1.5 beers", "0 beers", "100 coffees", insults and compliments, `<item>`, the NPC's own
  name...), and 10 repeat lines ("another", "same again", "two more", "another round", "one more", "3 more"...) with
  (`repeat_last`) and without (`repeat_nolast`, last_order removed) a hand-set last_order.
- **scope** (1540): 740 with real room scope: each `<slot>` phrase filled with every label of the objects in the NPC's room
  (`label`) or a partial or plural form of it (`label_partial`). 800 with a hand-built scoped LIST (`kind: hand_scope`,
  `meta.list_no`): three different "cash register" objects, one register listed twice, people with the same first names
  (Charlotte ×3, Amelia ×2, Arthur ×3, Ava ×3), `#-1` (recorded as `null`, valid 0), and an empty list. 1694 cases across the corpus
  have non-empty `entities` (MATCH, AMBIGUOUS and NONE all occur).

Status totals: MATCH 11070, NONE 3035, AMBIGUOUS 140. Reasons: matched 10025, below threshold 1772, junk class 985, menu item with
a request 418, request turned down 184, set phrase 155, repeat of the last order 150, top candidates too close 140, bare menu item
128, nothing to repeat 94, price of a named item 71, positive words 65, negative words 58. 564 results have `fixes`, 685 have
`negated` 1.
**No input raised a MOO error**, so there are no `expect_error` cases, and none of the 14245 setups failed.

## Merged ("full") profile sets

`match()` first copies the profiles, appends `.extra_phrases[id]` to every intent the set already has, and then, when the options
have a non-empty menu AND the set has `buy`, adds `.move_profiles` (menu_query, price_query) where missing. `full_profiles` is that
set, exactly as `index_for` hashed it. Sets with no menu still differ from their base because of extra_phrases.

## units/

| file | n | line shape |
|---|---|---|
| tokens.jsonl | 1495 | `args [text]` (also a non-string: `5`, `["a"]` → `[]`) |
| negated.jsonl | 1493 | `args [tokens]` |
| entity_words.jsonl | 1362 | `args [text]` |
| lev.jsonl | 1020 | `args [a, b, maxd]`, maxd 1..3: near pairs (drop/double/swap/subst/rotate) and random pairs, plus edge cases ("" / unicode) |
| word_like.jsonl | 17015 | `args [typed, word]`, `ref {full, menu}`: `known` = `index_for(full)["known"]` + `lexicon(menu)["words"]` keys (as match builds it); `known_has_typed` given for convenience |
| same_family.jsonl | 256 | `args [a, b]` |
| lexicon.jsonl | 14 | `ref {menu}` (pool = menus/<key>.json) or `args [pool]` for string lists / mixed junk entries |
| find_items.jsonl | 566 | `args [tokens]` (after name drop), `ref {full, menu}`: lex = `lexicon(menu)`, known as above; `ctx` = npc/line |
| correct.jsonl | 1837 | `args [tokens]` (after find_items), `ref {full, menu}`: idx = index of full, known as above |
| score_tokens.jsonl | 1837 | `args [tokens]` (after correct), `ref {full}` |
| content_guard.jsonl | 2204 | `args [tokens, scores, absorb, open_slot]`, `ref {full}`: absorb = menu words + tokens of scoped names; 367 with open_slot = 1 |
| strip_greeting.jsonl | 1837 | `args [tokens, absorb]`, `ref {full, menu}` (idx, known as above); expect `[]` or `[rest, scores]` |
| polarity_guard.jsonl | 1837 | `args [tokens, scores]` |
| slots_for.jsonl | 1192 | `args [text, profile, phrase?]`, `ref {full, intent}`: profile = full[intent] (also given inline in args) |
| resolve_entity.jsonl | 640 | `args [query, scoped]`, scoped = `[{obj, valid, name, labels}]`; 14 lists (hand-built and real rooms) × up to 61 queries |
| build_index.jsonl | 18 | one per full set: `full, base, menu, n, idf, prior, act, by_letter, vocab, post, ph{id: [{text, tokens, wsum, wh}]}, known_keys` |

The pipeline units (find_items … polarity_guard, slots_for) are one chained trace per line: each stage's input is the previous
stage's real output, for 1837 lines (probe, every 2nd log line, every 10th phrase, 8th variant and 6th scope spec).

## Parity notes (things noticed while recording)

- **MOO string comparison is case-insensitive**: `==`, `in`, `<`, `index()`, `setadd`, `maphaskey` and map keys
  (`["b"->1]["B"]=2` gives one key). Map iteration is in sorted key order, case-insensitive. This matters for ranked tie-breaks
  (`rows[i]["intent"] < id`), for `idf`/`vocab`/`post` key order, and for `heads` iteration order in find_items (the first
  single-key head that matches wins). Tokens are all lower case anyway.
- `generate_json` quirks in the expected values: `#-1`/`$nothing` → `null` (e.g. `entity` on NONE/AMBIGUOUS, the probe last_order
  generic). Other objects → `"#..."`. A float always has a decimal point (`1.0`, `1e+20`), an int has none. An empty MOO list → `[]`,
  an empty map → `{}`. So `runner_up` with no runner-up is `{}`, and strip_greeting's "keep" is `[]`.
- `expect.ms` is wall-clock time, so ignore it when comparing. Re-running 400 variant specs gave identical results apart from `ms`,
  but the `scoped` lists had changed for 351 of them because NPCs and exits move between rooms. Always replay with the recorded
  scoped list, not a fresh one.
- `:tokens` keeps only a-z0-9 after lower-casing: "café ñ 日本" → `["caf"]`, "naïve" → `["na","ve"]`. `$su:lowercase` leaves
  non-ASCII alone (it does not fold É→é).
- `.log` keeps growing (409 entries an hour after the run). The log group is a snapshot.

## Regenerating

1. In MOO: `worker_request("file", {"mkdir", "zero-tmp/golden/{cases,profiles,menus,units}"})`. Build the spec files
   (`cases/specs_*.json`, LIST of `{group, npc, line, meta[, scoped LIST or 0[, option overrides MAP]]}`), then eval
   `runner.moo` with `@OUT@`, `@SPECS@`, `@A@`, `@B@` substituted (one fork per ≤3200 specs; it writes `cases/@OUT@.jsonl`
   and `.done`). The unit files came from three one-off forks (part1: tokens/negated/entity_words/lev; part2: the chained
   pipeline trace; part3: same_family/lexicon/build_index/resolve_entity). Their source is in this conversation's transcript only.
2. `svc 'docker exec torchship-file-worker tar -C /sandbox/zero-tmp/golden -cf - .' | tar -xf - -C raw`
3. `python3 build.py`

## Rev 17 (repeat with a pronoun)

`../config.json` was updated to live rev 17: `repeat_vocab` gained `those these them as before`, so "another one of those,
please", "more of them" and "same as before" repeat the last order. Three lines were added to `probe_set` (91). The cases
here were not re-recorded: all 14245 give the same result at rev 17. The new behaviour is covered by `../repeat17.json`
(80 lines recorded from the live matcher, run by `crates/nlp-core/tests/repeat_rule.rs`).

## Rev 18 (conversation context)

`../config.json` was updated to live rev 18: new `ack_words`, `back_ref_words` (word -> 0/1; 1 marks a word that
carries the meaning) and `context_window` (180 s), and eleven `probe_set` rows (102), some with a 4th element, the
context intent run_probe sets. Two rules were added to `:match`:

* acknowledgement: with `options.context` (`#383:intent_options` gives it while the speaker's dialogue state is under
  `context_window` old), a line made only of `ack_words` and filler, with at least one marked word and no "you", is
  status NONE, reason `acknowledgement`, clarify 0, unless the word scores already found a non-social request.
  `#383:answer_unmatched` answers it with a wordless nod (`#383:acknowledge_nod`).
* price of the last order: with a menu and `last_order`, a price question made only of `back_ref_words` ("how much
  was that", "what do i owe you") is `price_query` with the last order as its items.

The cases here were not re-recorded. None has `options.context`, and the second rule needs a last order. The new
behaviour is covered by `../context18.json`: 644 results recorded from the live matcher (Harry, Phlox and Artem with
their live profile sets and options; 48 short replies, plus 17 price questions for Artem; each with and without context
and a last order), run by `crates/nlp-core/tests/context_rules.rs`.
