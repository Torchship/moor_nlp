# NOTES (running log)
- 2026-12-09 14:40 start. dirs created; venv installing.
- Profiles pulled via worker_request file write (raw in fixtures/semantic/raw/: profiles + intent_options for Vesper, + live $intent_matcher extra_phrases/move_profiles, identical to config.json).
  Merged -> fixtures/semantic/profiles/<npc>.json (each phrase tagged with source npc/extra_phrases/move_profiles). move_profiles only for phlox & artem (have menu + buy) — mirrors :match (menu && buy).
  Ava/Charlotte/Harry/Sato have "buy"/"sell" intents but no menu.
- Profile sets: charlotte==harry; most intents identical across all 6 (shared generic). NPC-specific: buy has menu only for phlox/artem; menu_query/price_query (move_profiles) phlox+artem; job_* phlox/artem/sato; gig_accept phlox; gig_pickup all but phlox; need charlotte/harry; sell ava/charlotte/harry/sato.
- Plan for paraphrases: per-intent pools of ~12-20 lines, each NPC gets a rotating window of 7-8; split dev/test by hash(line) so a line is in one split everywhere.
- Lexical baseline call verified: $intent_matcher:match ~10 ms/line (5 lines 0.048 s). Result keys: status,intent,score,reason,runner_up,ranked,negated,...
- 14:55 writing eval/make_paraphrases.py (pools per intent; buy/menu/price per-NPC menus; NONE pool for all NPCs).
- 15:05 paraphrases.jsonl built: 2664 rows (1176 in-scope, 1488 NONE = 248 NONE lines x 6 NPCs), 662 unique strings, split by sha1(line)%100<30 -> test (29.4%). eval/unique_lines.json = index order used for the MOO baseline run.
- Baseline plan: one forked MOO task matching all 662 lines x 6 NPCs, suspend(0) every 10 lines, write zero-tmp/sem/lex_<npc>.json as {i: [status,intent,score,reason,negated,runner_up intent, runner_up score]}.
- mooR quirk: inside fork(0), after suspend(0) the for-loop var `l` raised E_VARNF ("Variable `l` not found") -> the 662x6 forked run died silently. Switching to synchronous evals per NPC (no suspend).
- 15:20 LEXICAL BASELINE done (sync evals, 662 lines/NPC in ~1-1.7 s; lines pushed to worker as zero-tmp/sem/lines.json, read with parse_json). Results merged into paraphrases.jsonl "lexical".
  in-scope 1176: MATCH-correct 297 (25.3%), MATCH-wrong 114, NONE 732, AMBIGUOUS 33  -> 765 rows go to semantic rescue.
  NONE rows 1488: lexical NONE 1302, MATCH 176 (lexical false accepts: insult 27, greeting 24, farewell 18, compliment 18, ...), AMBIGUOUS 10.
- Models downloaded to eval/hf_cache (downloads.json). Pooling (1_Pooling/config.json): MiniLM-L6 mean, bge CLS, e5 mean (+"query: "), gte mean, para-L3 mean; potion static (onnx: input_ids flat + offsets -> 256-d).
  CPU here has avx512_vnni.
- eval/embed.py: Encoder(variant) (ONNX; mean/cls/static pooling, prefix, L2 norm). potion ONNX (input_ids flat w/o specials + offsets) == model2vec StaticModel output (cos 1.0) and same ids.
- Next: eval/evaluate.py — rescue sim, dev calibration grid, slot modes {word,something,drop,menu}, NONE-sink on/off, negation guard.
- BUG FIXED 15:35: all-MiniLM-L6-v2 and gte-small tokenizer.json embed padding {Fixed:128}; encode() then returns 128 ids with pads and a naive mask=1 mean-pool collapses everything (cos("i","thanks")=0.995). Fix: tok.no_padding() and build mask from real length. RUST NOTE: call tokenizer.with_padding(None) / use encoding.get_attention_mask(); never mask=1 on all ids.
- 15:40 full grid launched: 13 variants x {word,something,drop} x sink{0,1}, one process each, logs eval/logs/
- GPU findings (web, not tested — no GPU here): ORT docs: 1.20.x built for CUDA 12.x + cuDNN 9; 1.21-1.26 built with CUDA 12.8 + cuDNN 9 ("require CUDA 12.8 or newer" = runtime libs, driver via minor-version compat: CUDA 12.x apps run on driver >=525, caveat no PTX JIT). A2 = Ampere sm_86; ORT cuda12 builds ship sm_86 SASS (ollaya measured 1.28.2 cuda12: sm_60,70,75,80,86,90a,120a) so no JIT needed. cuDNN 9.x for CUDA 12 needs driver >=525.60.13. pip extras onnxruntime-gpu[cuda,cudnn]: nvidia-cuda-nvrtc-cu12, nvidia-cuda-runtime-cu12, nvidia-cufft-cu12, nvidia-curand-cu12, nvidia-cudnn-cu12 (pulls nvidia-cublas-cu12). Rust ort: rc.9=ORT1.20, rc.10=1.22 (static), rc.11=1.23.2, rc.12=1.24 (CUDA12+13, ORT_CUDA_VERSION=12), rc.13+=CUDA 13 only -> needs driver >=580, NOT usable on 535.
- 16:05 full grid done (results/sum_*.json, per-row results/<variant>__<slot>__<sink>.json). Calibration: max dev rescued-correct s.t. NONE-FA<=2% & wrong<=4%; tau_se = lowest >= tau with side-effect FA <= 0.5%. Bench running (logs/bench.log).
- bench done (results/bench.json). analyze.py arg-order bug fixed (was passing tse as margin).
- 16:20 analysis: nearest-intent top-1 on lexical misses (no threshold): bge-int8 .655, bge-fp32 .637, e5-q8 .637, gte .601, minilm .557. AUC(correct-top score vs NONE-line score) ~.87-.89 for all small BERTs => rescue recovers ~25-30% of misses at ~2% FA. para-L3 & potion clearly worse.
  e5-small (fp32 & qint8) most stable: tau .91 / margin 0-.02 regardless of slot mode or quant; test FA 6/363.
- fixtures/log.json = 392 real live matcher log lines (52 NONE, 20 AMBIGUOUS) — use as qualitative check of chosen model.
- Next: try NONE exemplar sink using DEV NONE lines only (honest on test), finer tau grid (0.005).
- 16:35 sink_exp (NONE exemplars = DEV NONE lines, no self-match): e5-small fp32 sink, dev-cal cap .02 -> tau .900 tse .910 m .015: test ok 86/268 (32%) wrong 8 FA 3/363 (only 'i got a job for you actually'). Without sink e5 fp32: tau .91 m 0 tse .915 -> 77/268 wrong 7 FA 6/363. CAVEAT: sink exemplars written by same author as test NONE lines -> optimistic.
  Leaning: e5-small-v2 fp32, prefix "query: ", mean pool, L2.
- 17:00 DECISION: e5-small-v2 fp32, tau .91 m .015 tse .92 mse .04 + NONE exemplar sink (none_exemplars.txt = 181 dev NONE lines). final.py test: 65/268 rescued, 4 wrong, FA 3/363. Real log (10 rescue-eligible lines for these NPCs): all stay NONE.
- packaged models/e5-small-v2 (manifest.json), scripts/fetch-model.sh tested (fresh fetch 4/4 ok, cached rerun, corrupt file re-fetched), reference_embeddings.jsonl 200 rows (int8 vs fp32 cos min .9962; batched vs single cos >= .9999998).
- GPU: inspected wheels 1.20.2 / 1.22.0: provider NEEDED libcudart.so.12, cublas(Lt).so.12, curand.so.10, cufft.so.11, nvrtc.so.12, cudnn*.so.9; sm_86 SASS present; 1.22.0 build_and_package_info cuda_version='12.2'; 1.20.2 declares no [cuda] extras.
- REPORT.md written.
