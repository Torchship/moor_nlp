#!/usr/bin/env python3
"""CPU latency per line (batch of 1, as the rescue path runs) at 1 and 4 intra-op threads,
plus the cost of embedding an NPC's whole phrase set (done once per profile set and cached)."""
import json, os, sys, time, statistics
import numpy as np
from embed import Encoder, VARIANTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
rows = [json.loads(l) for l in open(os.path.join(ROOT, "fixtures/semantic/paraphrases.jsonl"))]
lines = sorted({r["line"] for r in rows})[:300]
prof = json.load(open(os.path.join(ROOT, "fixtures/semantic/profiles/phlox.json")))["profiles"]
phrases = [p.replace("<item>", "item").replace("<drink>", "drink") for v in prof.values() for p in v["phrases"]]
out = {}
for v in (sys.argv[1].split(",") if len(sys.argv) > 1 else VARIANTS):
    out[v] = {}
    for th in (1, 4):
        e = Encoder(v, threads=th)
        for l in lines[:20]:
            e.encode([l])
        ts = []
        for l in lines:
            t0 = time.perf_counter()
            e.encode([l])
            ts.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        e.encode(phrases, batch=32)
        pt = (time.perf_counter() - t0) * 1000
        out[v][th] = dict(p50=statistics.median(ts), p95=float(np.percentile(ts, 95)), mean=statistics.mean(ts),
                          phrases_ms=pt, n_phrases=len(phrases), size_mb=e.size / 1e6)
        print(v, th, {k: round(x, 2) if isinstance(x, float) else x for k, x in out[v][th].items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "results", "bench.json"), "w"), indent=1)
