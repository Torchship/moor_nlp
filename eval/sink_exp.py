#!/usr/bin/env python3
"""Experiment: add out-of-scope exemplars (DEV-split NONE lines only) as phrases of a
NONE pseudo-intent; when NONE wins (or is within margin) the line stays NONE.
Calibrate on dev (exemplars are dev lines, so a dev line matches itself; we exclude
self-matches), report on test. Finer tau grid."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed import Encoder
from evaluate import ROWS, NPCS, phrase_table, SIDE, decide
TAUS = np.round(np.arange(0.30, 0.97, 0.005), 3)
MARG = np.round(np.arange(0.0, 0.101, 0.005), 3)
noneset = sorted({r["line"] for r in ROWS if r["expect"] == "NONE" and r["split"] == "dev"})
def run(variant, mode="word"):
    enc = Encoder(variant, threads=8)
    lines = sorted({r["line"] for r in ROWS}); li = {s: i for i, s in enumerate(lines)}
    L = enc.encode(lines); N = enc.encode(noneset); nidx = {s: i for i, s in enumerate(noneset)}
    tabs = {n: phrase_table(n, mode, True) for n in NPCS}
    phrases = sorted({p for t in tabs.values() for _, p in t}); pi = {s: i for i, s in enumerate(phrases)}
    P = enc.encode(phrases)
    out = {}
    for use_sink in (False, True):
        sc = []
        for r in ROWS:
            tab = tabs[r["npc"]]
            intents = sorted({i for i, _ in tab})
            s = P[[pi[p] for _, p in tab]] @ L[li[r["line"]]]
            best = {k: -1.0 for k in intents}
            for (i, _), v in zip(tab, s):
                best[i] = max(best[i], float(v))
            if use_sink:
                ns = N @ L[li[r["line"]]]
                if r["line"] in nidx: ns[nidx[r["line"]]] = -1  # no self match
                best["NONE"] = max(best.get("NONE", -1), float(ns.max()))
            else:
                best.pop("NONE", None)
            o = sorted(best.items(), key=lambda kv: -kv[1])
            sc.append((o[0][0], o[0][1], o[1][1]))
        out[use_sink] = sc
    return out
def counts(idx, sc, tau, tse, mg):
    ins=ok=wr=none=fa=fs=0; fau=set()
    for i in idx:
        r = ROWS[i]
        if r["lexical"]["status"] == "MATCH": continue
        g = decide(sc[i][0], sc[i][1], sc[i][2], tau, tse, mg, r["lexical"]["negated"])
        if r["expect"] == "NONE":
            none += 1; fa += g != "NONE"; fs += g in SIDE
            if g != "NONE": fau.add(r["line"])
        else:
            ins += 1; ok += g == r["expect"]; wr += g not in ("NONE", r["expect"]); fs += (g in SIDE and g != r["expect"])
    return dict(ins=ins, ok=ok, wrong=wr, none=none, fa=fa, side_bad=fs, fa_lines=sorted(fau))
def calib(dev, sc, cap):
    best=None
    for t in TAUS:
        for m in MARG:
            c = counts(dev, sc, t, t, m)
            if c["fa"]/c["none"] <= cap and c["wrong"]/c["ins"] <= 2*cap:
                k=(c["ok"], -c["fa"], -c["wrong"], -t)
                if best is None or k > best[0]: best=(k, float(t), float(m))
    if not best: return None
    _, t, m = best
    for tse in TAUS[TAUS >= t]:
        c = counts(dev, sc, t, tse, m)
        if c["side_bad"]/c["none"] <= cap/4: return t, float(tse), m
    return t, 1.0, m
if __name__ == "__main__":
    dev=[i for i,r in enumerate(ROWS) if r["split"]=="dev"]; test=[i for i,r in enumerate(ROWS) if r["split"]=="test"]
    res={}
    for v in sys.argv[1].split(","):
        o = run(v)
        for sink, sc in o.items():
            for cap in (0.005, 0.01, 0.02):
                c = calib(dev, sc, cap)
                if not c: print(v, sink, cap, "none"); continue
                t = counts(test, sc, *c); a = counts(list(range(len(ROWS))), sc, *c)
                res[f"{v}|{sink}|{cap}"] = dict(cal=c, test=t, all={k: a[k] for k in a if k != "fa_lines"})
                print(f"{v:22s} sink={int(sink)} cap={cap:.3f} tau={c[0]:.3f} tse={c[1]:.3f} m={c[2]:.3f} | test ok {t['ok']}/{t['ins']} ({100*t['ok']/t['ins']:.0f}%) wrong {t['wrong']} FA {t['fa']}/{t['none']} lines {t['fa_lines']}", flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sink_exp_%s.json" % sys.argv[1].replace("/", "_").replace(",", "+")), "w"), indent=1)
