# Semantic rescue model for the NPC speech matcher: evaluation report

Recommendation: **intfloat/e5-small-v2, fp32 ONNX** (`models/e5-small-v2/`). Prefix `"query: "` on both player lines and phrases, mean pooling over the attention mask, L2 normalization, max_len 128.
Thresholds: **tau 0.91, margin 0.015**. Side-effect intents need **tau_side_effect 0.92, margin_side_effect 0.04**, and the lexical `negated` flag must be false.
There is also a NONE sink: the profile's NONE phrases plus `none_exemplars.txt` compete as a pseudo-intent, and when the sink wins the line stays NONE.
The int8 file (`onnx/model_qint8_avx512_vnni.onnx`, 34 MB, 2.6× faster on one thread) is a drop-in alternative that works with the same thresholds.

## 1. Data

* Profiles were read live with `moo_eval` (read only) for Phlox, Artem, Ava, Charlotte, Harry and Dr. Imre Sato. They were merged with `$intent_matcher.extra_phrases`, and with `move_profiles` for the NPCs that have both buy and a menu (Phlox, Artem).
  * Output: `fixtures/semantic/profiles/<npc>.json`. Each intent lists its phrases and where each came from (npc / extra_phrases / move_profiles), plus menu items and aliases.
  * Raw dumps are in `fixtures/semantic/raw/`.
  * Size: 23–29 intents and 271–367 phrases per NPC.
* `fixtures/semantic/paraphrases.jsonl`: 2664 rows from 662 unique strings.
  * In-scope: 1176 rows, 8 per NPC×intent, worded differently from the authored phrases.
  * Out-of-scope: 248 NONE lines × 6 NPCs = 1488 rows.
  * Split: a row goes to test when `sha1(normalized line) % 100 < 30` (29.4% test). The split is by line, so the same string is in the same split for every NPC.
* Every row carries the live **lexical baseline** in `"lexical"`: the result of `$intent_matcher:match` run in the MOO.

| lexical baseline | rows |
|---|---|
| in-scope MATCH, correct | 297 / 1176 (25.3%) |
| in-scope MATCH, wrong intent | 114 |
| in-scope NONE / AMBIGUOUS (the rescue pool) | 732 + 33 = **765** |
| NONE lines: correctly NONE | 1302 / 1488 |
| NONE lines: false MATCH (insult 27, greeting 24, farewell 18, compliment 18, …) | 176 |
| NONE lines: AMBIGUOUS (rescue pool) | 10 |

Rescue only ever runs on lexical NONE/AMBIGUOUS rows. That leaves 765 in-scope rows (268 of them test) and 1312 NONE rows (363 test).

The paraphrases were written by one author (me), so they are cleaner than real player speech. `fixtures/log.json` holds 392 real lines from the live matcher log, used as a sanity check in §5.

## 2. Candidates and pooling

| key | HF repo @ revision | pooling | prefix | ONNX files tested |
|---|---|---|---|---|
| minilm-l6 | sentence-transformers/all-MiniLM-L6-v2 @ 1110a243 | mean | – | onnx/model.onnx, qint8_avx512_vnni, quint8_avx2 |
| bge-small | BAAI/bge-small-en-v1.5 @ 5c38ec7c (int8: Xenova/bge-small-en-v1.5 @ ea104dac) | CLS | – | onnx/model.onnx, Xenova model_quantized.onnx |
| e5-small | intfloat/e5-small-v2 @ ffb93f3b | mean | `query: ` | model.onnx, onnx/model_qint8_avx512_vnni.onnx |
| gte-small | thenlper/gte-small @ 17e1f347 | mean | – | onnx/model.onnx, qint8_avx512_vnni |
| para-l3 | sentence-transformers/paraphrase-MiniLM-L3-v2 @ 4ca70771 | mean | – | onnx/model.onnx, qint8_vnni, quint8_avx2 |
| potion-8m | minishlab/potion-base-8M @ bf8b0566 | static mean (256-d) | – | onnx/model.onnx (input_ids + offsets). Checked equal to model2vec, cos 1.0 |

All vectors were L2-normalized. The transformer models take `input_ids`, `attention_mask` and `token_type_ids` (int64) and return `last_hidden_state [b,s,384]`.

**Pitfall:** the `tokenizer.json` files of all-MiniLM-L6-v2 and gte-small turn on **padding Fixed(128)**.
* If padding is left on and the mask is ignored, mean pooling collapses: cos("i", "thanks") = 0.995.
* The fix: disable padding and mean-pool over real tokens only.
* e5's `tokenizer.json` has no padding and no truncation set, so truncate to 128 yourself.

## 3. Results

Calibration:
* Tau and margin were grid-searched on the dev split. The objective was the most correct rescues subject to NONE false-accepts ≤ 2% and wrong intents ≤ 4%.
* tau_se is the lowest value ≥ tau that keeps side-effect false-accepts ≤ 0.5%.
* Scores are reported on the **test** split (268 in-scope rescue rows, 363 NONE rescue rows) and over all rows.
* Slot mode is "word" (`<item>` → `item`) and the NONE sink holds the profile NONE phrases only.
* Latency: one line per call through Python onnxruntime 1.2x CPU on a Xeon with AVX-512 VNNI. "367 phrases" is the time to embed Phlox's whole phrase set on one thread.

| variant | MB | ms/line 1T p50/p95 | 4T p50 | 367 phrases 1T ms | tau/m/tse (dev) | test rescued | test wrong | test FA | all rescued | all FA |
|---|---|---|---|---|---|---|---|---|---|---|
| minilm-l6/fp32 | 90 | 3.68/4.09 | 1.71 | 482 | 0.53/0.06/0.58 | 80/268 (30%) | 16 | 16/363 | 203/765 | 28/1312 |
| minilm-l6/qint8-vnni | 23 | 1.35/1.59 | 1.08 | 283 | 0.56/0.03/0.60 | 61/268 (23%) | 13 | 16/363 | 188/765 | 30/1312 |
| minilm-l6/quint8-avx2 | 23 | 1.71/2.43 | 1.23 | 559 | 0.56/0.05/0.62 | 58/268 (22%) | 10 | 16/363 | 155/765 | 30/1312 |
| bge-small/fp32 | 133 | 7.97/8.54 | 3.28 | 971 | 0.78/0.06/0.78 | 60/268 (22%) | 4 | 7/363 | 190/765 | 23/1312 |
| bge-small/int8-xenova | 34 | 2.35/2.93 | 1.82 | 482 | 0.80/0.04/0.80 | 87/268 (32%) | 16 | 13/363 | 235/765 | 29/1312 |
| **e5-small/fp32** | 133 | 8.24/9.06 | 3.54 | 1206 | 0.91/0.00/0.92 | 72/268 (27%) | 7 | 6/363 | 193/765 | 23/1312 |
| e5-small/qint8-vnni | 34 | 3.06/3.90 | 2.39 | 679 | 0.91/0.01/0.91 | 73/268 (27%) | 4 | 6/363 | 202/765 | 23/1312 |
| gte-small/fp32 | 133 | 8.65/9.51 | 3.65 | 989 | 0.89/0.02/0.90 | 83/268 (31%) | 11 | 13/363 | 224/765 | 31/1312 |
| gte-small/qint8-vnni | 34 | 2.86/3.45 | 2.31 | 576 | 0.89/0.02/0.90 | 80/268 (30%) | 7 | 9/363 | 200/765 | 27/1312 |
| para-l3/fp32 | 69 | 1.63/1.80 | 0.84 | 253 | 0.61/0.11/0.63 | 35/268 (13%) | 12 | 17/363 | 102/765 | 29/1312 |
| para-l3/qint8-vnni | 17 | 0.75/0.89 | 0.64 | 148 | 0.62/0.10/0.64 | 31/268 (12%) | 12 | 16/363 | 99/765 | 28/1312 |
| para-l3/quint8-avx2 | 17 | 0.93/1.21 | 0.69 | 283 | 0.63/0.09/0.64 | 33/268 (12%) | 9 | 10/363 | 106/765 | 16/1312 |
| potion-8m/onnx | 30 | 0.09/0.11 | 0.08 | 10 | 0.66/0.07/0.70 | 12/268 (4%) | 17 | 7/363 | 47/765 | 25/1312 |

Accuracy of the nearest intent with no threshold, on lexical misses:

| model | top-1 | AUC (score of a correct top vs score of a NONE line) |
|---|---|---|
| bge-int8 | .655 | .888 |
| bge-fp32 | .637 | .894 |
| e5-int8 | .637 | .877 |
| gte | .601 | .874 |
| MiniLM | .557 | .878 |

So the small BERT models are close to each other. What sets them apart is how **stable the threshold is**:
* e5's calibrated tau is 0.90–0.92 in every slot mode, quantization and FA cap.
* bge and MiniLM move by 0.05–0.10 between settings. Their curves are steep, so a phrase set that drifts in future will shift their FA rate more.

Operating curves at FA caps of 0.5/1/2/5% are in `results/curves.json` (`analyze.py`).

### Slot placeholder modes

Test split, sink on. Each cell is rescued / wrong / FA, with the dev tau.

| variant | word (`<item>`→`item`) | something | drop |
|---|---|---|---|
| bge-small/fp32 | 60 / 4 / 7 (.78) | 54 / 4 / 3 (.83) | 52 / 4 / 3 (.83) |
| bge-small/int8 | 87 / 16 / 13 (.80) | 70 / 5 / 3 (.82) | 82 / 4 / 9 (.82) |
| e5-small/fp32 | 72 / 7 / 6 (.91) | 72 / 7 / 6 (.91) | 72 / 7 / 6 (.91) |
| e5-small/int8 | 73 / 4 / 6 (.91) | 79 / 4 / 6 (.91) | 83 / 4 / 12 (.90) |
| gte-small/fp32 | 83 / 11 / 13 (.89) | 81 / 8 / 9 (.90) | 78 / 8 / 15 (.90) |
| minilm-l6/fp32 | 80 / 16 / 16 (.53) | 48 / 10 / 9 (.60) | 71 / 15 / 16 (.57) |

e5 does not care which slot mode is used. bge and MiniLM do better with "something". The package uses **word**.

### Final operating point and NONE-exemplar sink (`sink_exp.py`, `final.py`)

The sink was extended with 181 out-of-scope exemplars, `none_exemplars.txt`. These are **dev-split** NONE lines only; a line never matches itself, and test lines are never exemplars. Side-effect intents got their own margin.

e5-small fp32, tau .91 / m .015 / tse .92 / mse .04:

| | rescued correct | wrong intent | NONE false-accept | of which side-effect |
|---|---|---|---|---|
| test, no exemplar sink | 65/268 (24.3%) | 4 | 6/363 (1.7%) | 3 |
| **test, with exemplar sink** | **65/268 (24.3%)** | **4** | **3/363 (0.8%)** | 3 |
| all rows, with sink | 161/765 (21.0%) | 7 | 9/1312 (0.7%) | 3 |
| e5 int8, test, with sink | 60/268 (22.4%) | 0 | 3/363 (0.8%) | 3 |

Whole pipeline on test (lexical, then rescue on NONE/AMBIGUOUS):
* Correct in-scope answers go from **89 to 154 of 381**.
* False accepts on NONE lines go from **39 to 42 of 402**. The 39 already there are the lexical matcher's own, mostly insult/greeting/farewell.
* Over all rows: **297 → 458 of 1176** correct, FA 176 → 185 of 1488.

The errors that remain on test:
* FA: "i got a job for you actually" → `work` (cos 0.953, margin 0.052) for Ava, Charlotte and Harry. This is a true near-paraphrase of a work phrase; only context could tell it apart.
* Wrong: "say who you are" → `identity_query` instead of `identity_request`. These are sibling intents.

Without the exemplar sink, "quit" → `farewell` also gets through.

The exemplar sink drops FA by half at no cost in recall. The exemplars and the test lines were written by the same author, though, so the real-world gain will be smaller. Grow `none_exemplars.txt` from real NONE lines in the live log.

Side-effect intents (buy, sell, work, job_*, gig_*, vouch, …) are where a wrong accept costs the player something:
* Over all rows, tse .92 / mse .04 accepts 28 correct side-effect rescues against 3 wrong (all the "i got a job for you" line).
* At tse .91 / mse .015 that becomes 52 correct against 5 wrong.
* Typical bad accepts below 0.92 are "i need a mortgage" → work (.907), "give me a ride" → buy (.902), "can i get a credit line" → job_pay (.901) and "i just got off a long shift" → job_quit (.900).

## 4. Why e5-small-v2

* It has the lowest FA of the accurate models (6/363 with no exemplar sink, 3/363 with it). It has few wrong intents, and its tau stays within ±0.01 across quantization and slot modes, so the same constants hold for fp32 and int8.
* gte-small rescues a little more (83 against 72) but roughly doubles FA (13/363) and wrong intents.
* bge-int8 rescues the most (87) but has 16 wrong and 13 FA, and its tau depends on the slot mode.
* fp32 vs int8: they agree closely (reference fixtures: cos(int8, fp32) min 0.9962, mean 0.9978) and the numbers are the same within noise.
  * fp32 is the default because it is exact across CPU and GPU.
  * The VNNI int8 file is CPU-only and is tuned for AVX512-VNNI. On other CPUs it still runs, but slower.
  * Use int8 if 8 ms per line on one thread is too slow. It took 3 ms, and 2.4 ms on 4 threads.
* Cost: one player line is one model call, about 8 ms on 1 CPU thread or 3.5 ms on 4. Phrase embeddings are computed once per profile and cached: about 1.2 s for 367 phrases on one thread, which can be batched or done at startup.
* Not chosen:
  * para-L3 and potion-8M are too weak (12–13% and 4% rescued with more wrong than right).
  * all-MiniLM-L6 is fast but has 16 wrong and 16 FA, and its tau around 0.53 sits on a steep part of the curve.

## 5. Check against real log lines (`fixtures/log.json`)

10 lines in the log went to these NPCs with a lexical NONE or AMBIGUOUS result. Rescue left **all 10 as NONE**, and none of them was wrongly accepted. Examples:

| line | top intent and score | why it stayed NONE |
|---|---|---|
| "i dont want a pancake" | menu_query .857 | below tau |
| "I'm here for the gig. I'll get started." (Phlox, AMBIGUOUS) | job_report .929 | side-effect margin .019 < .04 |
| "Lemme know if you have other work, yeah?" | work .893 | below tau |
| "two more" | buy .909 | below tse |
| "Wanna be my spacebook friend?" | identity_query .851 | below tau |

The rescue is conservative on real speech. Lowering tau toward 0.89–0.90 would pick up lines like "Lemme know if you have other work" (which is `work`), at the FA cost shown in §3.

## 6. Package

`models/e5-small-v2/`:
* `model.onnx`: fp32, sha256 4b8205be…dcba, 133,093,468 bytes.
* `tokenizer.json`: sha256 d241a60d…5c66.
* `config.json`.
* `onnx/model_qint8_avx512_vnni.onnx`: optional, sha256 ac5f6663…2997.
* `none_exemplars.txt`: local file, not on HF.
* `manifest.json`: name, hf_repo, revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`, files with sha256 and bytes, dim 384, pooling mean, normalize true, prefix `"query: "`, max_len 128, tau 0.91, margin 0.015, tau_side_effect 0.92, margin_side_effect 0.04, slot_mode word, ONNX input and output names, and tokenizer notes.

`scripts/fetch-model.sh [dir]` reads the manifest and downloads `https://huggingface.co/<repo>/resolve/<revision>/<file>`. It checks each sha256, skips files already present and correct, and exits non-zero on a mismatch. `WITH_INT8=1` adds the int8 file; `HF_ENDPOINT` and `HF_TOKEN` are honoured.
* Tested into an empty temp directory: 4/4 files fetched and verified.
* A rerun reported everything cached.
* A corrupted config.json was detected and fetched again.

`fixtures/semantic/reference_embeddings.jsonl` has 200 rows: 80 in-scope lines, 40 NONE lines, 70 Phlox phrases in slot-word form, and 10 edge cases. The edge cases are the empty string, unicode, extra spaces, a 200-word string that truncates to 128 tokens, and raw `<item>`. Each row holds:
* `text`
* `input` (prefix + text)
* `ids` (token ids with [CLS]/[SEP])
* `n_tokens`
* `first8`
* `embedding` (all 384 dims, normalized, fp32)
* `int8_first8`
* `int8_cos_to_fp32`

They were made one text at a time with no padding. Batched and padded encoding with a mask agrees to cos ≥ 0.9999998. A Rust test should reach cos ≥ 0.99999 against `embedding` and match `ids` exactly.

### Notes for the Rust implementation

* `tokenizers::Tokenizer::from_file`, then `with_padding(None)` and `with_truncation(max_len 128)`. Encode `"query: " + text` with special tokens.
* Make token_type_ids all zero. Batch with a real attention mask, then mean-pool only where mask == 1, then L2-normalize.
* Phrases get the same `"query: "` prefix. Replace slot placeholders `<x>` → `x` before embedding.
* Intent score = max over its phrases. NONE (profile NONE phrases plus exemplars) is an intent; when it wins, return NONE.
* Accept the top intent if score ≥ tau and (top − second) ≥ margin.
* For side-effect intents (config.json side_effect_intents plus borrow and steal), require ≥ tau_side_effect, margin ≥ margin_side_effect, and no lexical negation. The negation guard matters: "i don't need a job" scores .899 for job_quit.
* Never let rescue override a lexical MATCH.

## 7. GPU (NVIDIA A2, driver 535 / CUDA 12.2)

Untested; there is no GPU on the dev box. Sources are ORT docs, NVIDIA compatibility docs, PyPI metadata, and the wheel binaries inspected here.

* **onnxruntime-gpu 1.20.x** (latest 1.20.2) is built for CUDA 12.x + cuDNN 9.
  * Its `libonnxruntime_providers_cuda.so` needs `libcudart.so.12`, `libcublas(Lt).so.12`, `libcurand.so.10`, `libcufft.so.11`, `libnvrtc.so.12`, `libcudnn*.so.9`.
  * It carries SASS for sm_86 (A2 is Ampere sm_86), so no PTX JIT is needed.
  * The 1.20.2 wheel declares no pip extras for the CUDA libs; install them yourself (list below).
* **onnxruntime-gpu 1.22.0**: `build_and_package_info.cuda_version = '12.2'` in the wheel. It has the same set of NEEDED libraries (cudnn now loaded through `libcudnn.so.9` alone) and sm_86 SASS.
  * It declares extras: `[cuda]` gives nvidia-cuda-nvrtc-cu12~=12.0, nvidia-cuda-runtime-cu12~=12.0, nvidia-cufft-cu12~=11.0, nvidia-curand-cu12~=10.0; `[cudnn]` gives nvidia-cudnn-cu12~=9.0. cuBLAS comes with them as nvidia-cublas-cu12.
  * `onnxruntime.preload_dlls()` exists since 1.21 and loads these wheels' libraries.
  * The ORT docs page lists 1.21+ as "CUDA 12.x", while newer releases are built against CUDA 12.8. On a 535 driver a CUDA 12.8-built runtime works through **CUDA minor-version compatibility**: any 12.x runtime on driver ≥ 525. Caveats: no PTX JIT (fine, sm_86 SASS is present), and newer-API calls can fail with `cudaErrorCallRequiresNewerDriver`.
* For pip wheels on driver 535, pin to the 12.2 line to stay safe:
  * `nvidia-cuda-runtime-cu12==12.2.*`, `nvidia-cuda-nvrtc-cu12==12.2.*`, `nvidia-cublas-cu12==12.2.*`
  * `nvidia-cufft-cu12==11.0.*`, `nvidia-curand-cu12==10.3.3.*`
  * `nvidia-cudnn-cu12==9.x` (9.0 or later works on driver ≥ 525.60.13)
* If a newer runtime is ever needed, `cuda-compat-12-x` forward compatibility works for data-center GPUs (A2 qualifies) on 535.
* **Rust `ort` crate**:
  * rc.9 is ORT 1.20; rc.10 is 1.22; rc.11 is 1.23.2; rc.12 is 1.24 (CUDA 12 or 13 builds, `ORT_CUDA_VERSION=12`).
  * rc.13 and later (ORT 1.28+) ship CUDA 13 binaries only, which need driver ≥ 580 and **do not work on 535**.
  * On 535 use `ort` ≤ rc.12 with CUDA 12 binaries, or `load-dynamic` with Microsoft's CUDA 12 `libonnxruntime.so`.
* Whether the GPU is worth it: one line costs 3.5–8 ms on CPU and the phrase cache is built once. CPU is enough for this load; a GPU only pays off for bulk re-embedding of phrase sets. Nothing was installed on any server.

## 8. Files

* Profiles: `fixtures/semantic/profiles/*.json`, raw dumps in `fixtures/semantic/raw/`
* Data with lexical baseline: `fixtures/semantic/paraphrases.jsonl`
* Package: `models/e5-small-v2/`, `scripts/fetch-model.sh`, `fixtures/semantic/reference_embeddings.jsonl`, `fixtures/semantic/none_exemplars.txt`
* Code: `eval/embed.py`, `evaluate.py` (grid), `bench.py`, `analyze.py`, `sink_exp.py`, `final.py`, `make_paraphrases.py`, `make_reference.py`
* Results: `eval/results/` (`sum_*.json`, per-row files, `bench.json`, `curves.json`, `tables.md`, `final_*.json`)
* Running log: `eval/NOTES.md`

What the MOO touched: read-only `moo_eval` calls. The matcher's index cache was warmed by `:match`. Scratch files were written under the worker `zero-tmp/sem/` (profiles, lines.json, lex_*.json, fork_test*.txt, err.txt). No objects or verbs were changed and Vesper was not used: no player-facing path was involved.

### Addendum: employer offers in the sink

In the torchship-dev game copy, the one remaining false accept, "i got a job for you actually" → `work`, was the line a player says when *offering* work. Five employer offers ("i got a job for you", "i have a job for you", "i got work for you", "i have a gig for you", "want to work for me?") were added to `none_exemplars.txt` (186 lines). The test split now reads rescued 65/268, wrong 4, FA 0/363. These exemplars paraphrase a test line, so the FA figure is optimistic; recall is unchanged.

## 7. Combining the lexical and semantic scores (`combine.py`, 2026-12-10)

Question: does the word matcher's score help the rescue decide? Same rows, cached e5 fp32 scores (word slots, exemplar
sink), dev-calibrated, test reported. `lex(i)` is the lexical score of intent i when it is the lexical top or runner-up,
else 0.

| rule (cap = NONE false-accept limit on dev) | test rescued | wrong | FA /363 |
|---|---|---|---|
| shipped (tau .91, m .015, tse .92, mse .04) | 65/268 | 4 | 3 |
| re-tuned, no lexical term (w 0, tau .91, m .005), cap 1% | 78 | 7 | 3 |
| linear `sem + w·lex`, best w (.08) at cap 1% | 71 | 8 | 3 |
| linear, w .05 / .10 / .15 at cap 1% | 69 / 69 / 63 | 7 / 8 / 4 | 3 |
| "agree": also accept when sem top = lexical top/runner-up, sem ≥ .90, cap 1% | 84 | 9 | **15** |

Adding the lexical score makes no setting better than the semantic score alone at the same false-accept rate. The
lexical matcher's near misses lean the same way as the model on both right and wrong lines ("i need a mortgage" →
work, "give me a ride" → buy both have lexical support), so agreement adds false accepts as fast as rescues.
**Not integrated.** The only gain in the table comes from re-tuning the shipped margin, which is a separate decision.

## 8. Reranking the top candidates with a cross-encoder (`rerank.py`, 2026-12-10)

e5's top 3 intents per lexical-miss row, each shown to the cross-encoder by its 3 nearest phrases (intent score = the
best pair). Same splits; rules calibrated on dev at FA caps of 1% and 2%. CPU timings: 16 threads, batch 64.

| reranker | ms/pair | top-1 on test misses (e5: 179/268) | best rule on test (rescued / wrong / FA of 363) |
|---|---|---|---|
| cross-encoder/quora-distilroberta-base | 7.9 | 137 | gate: 68 / 4 / 6 (FA doubles) |
| BAAI/bge-reranker-base | 15.8 | 149 | gate: 85 / 4 / 12 (side-effect FA ×4) |
| mixedbread-ai/mxbai-rerank-xsmall-v1 | 26.6 | 154 | nothing better than the shipped rule |
| mixedbread-ai/mxbai-rerank-base-v1 | 72.7 | 172 | see below |
| (shipped e5 rule, no reranker) | – | – | 65 / 4 / 3 |

None of them ranks intents better than e5 does: on these short lines, the best phrase's cosine is a stronger signal
than a cross-encoder trained on search queries or Quora questions. Using the reranker to pick the intent, or to rescue
lines e5 rejected ("gate"), gains a few rescues only by adding false accepts.

The only useful effect is a veto on **side-effect** accepts. With mxbai-rerank-base, an e5 accept of a side-effect
intent stands only when the reranker also puts that intent first. Over all rows this keeps all 161 correct rescues and
removes all 3 side-effect false accepts (FA 9 → 6 of 1312). All 3 are one string, "i got a job for you actually"
(→ work), said to three NPCs. A veto on every accept costs 15 rescues.

**Not integrated.** The gain is one distinct line. The context rule (rev 18) is the cheaper fix for that kind of line.
mxbai-rerank-base is a 184M-parameter DeBERTa-v3 (about 740 MB fp32), and 29 of the 765 rescue rows would need the
check, at 9 pairs each. Revisit with real side-effect false accepts from `@nearmiss`, or with a reranker fine-tuned on
the game's own phrases (fine-tuning is on hold).
