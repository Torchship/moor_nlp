#!/usr/bin/env python3
"""Offline analysis of the per-row result files: operating curves (calibrate on dev
at several false-accept caps, report on test), per-intent breakdown, error lists."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import SIDE, TAUS, MARGINS, decide

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = {json.dumps([r["npc"], r["line"]]): r for r in map(json.loads, open(os.path.join(HERE, "../fixtures/semantic/paraphrases.jsonl")))}


def load(tag):
    d = json.load(open(os.path.join(HERE, "results", tag + ".json")))
    rows = []
    for x in d["rows"]:
        r = ROWS[json.dumps([x["npc"], x["line"]])]
        rows.append((x, r["lexical"]["negated"]))
    return d["meta"], rows


def counts(rows, tau, tse, mg, rescue=True):
    ins = ok = wrong = none = fa = fa_side = 0
    for x, neg in rows:
        if rescue and x["lex"] == "MATCH":
            continue
        got = decide(x["top"], x["top_s"], x["second_s"], tau, tse, mg, neg)
        if x["expect"] == "NONE":
            none += 1; fa += got != "NONE"; fa_side += got in SIDE
        else:
            ins += 1; ok += got == x["expect"]; wrong += got not in ("NONE", x["expect"])
    return ins, ok, wrong, none, fa, fa_side


def calib(rows, cap):
    best = None
    for tau in TAUS:
        for mg in MARGINS:
            ins, ok, wrong, none, fa, _ = counts(rows, tau, tau, mg)
            if fa / none <= cap and wrong / ins <= 2 * cap:
                k = (ok, -fa, -wrong, -tau)
                if best is None or k > best[0]:
                    best = (k, float(tau), float(mg))
    if not best:
        return None
    _, tau, mg = best
    tse = 1.0
    for t in TAUS[TAUS >= tau]:
        ins, ok, wrong, none, fa, fs = counts(rows, tau, t, mg)
        # side-effect wrong accepts too
        side_wrong = sum(1 for x, n in rows if x["lex"] != "MATCH" and x["expect"] != "NONE"
                         and decide(x["top"], x["top_s"], x["second_s"], tau, t, mg, n) in SIDE
                         and decide(x["top"], x["top_s"], x["second_s"], tau, t, mg, n) != x["expect"])
        if (fs + side_wrong) / none <= cap / 4:
            tse = float(t); break
    return tau, tse, mg


def curve(tag, caps=(0.005, 0.01, 0.02, 0.05)):
    meta, rows = load(tag)
    dev = [r for r in rows if r[0]["split"] == "dev"]
    test = [r for r in rows if r[0]["split"] == "test"]
    out = []
    for cap in caps:
        c = calib(dev, cap)
        if not c:
            out.append((cap, None)); continue
        t = counts(test, *c)
        a = counts(rows, *c)
        out.append((cap, dict(tau=c[0], tau_se=c[1], margin=c[2], test=t, all=a)))
    return meta, out


if __name__ == "__main__":
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(HERE, "results", "*__*.json")))
    if len(sys.argv) > 1:
        tags = [t for t in tags if any(s in t for s in sys.argv[1].split(","))]
    res = {}
    for tag in tags:
        meta, cv = curve(tag)
        res[tag] = cv
        s = []
        for cap, c in cv:
            if c is None:
                s.append(f"FA<={cap:.3f}: --"); continue
            ins, ok, wrong, none, fa, _ = c["test"]
            s.append(f"FA<={cap:.3f}: t{c['tau']:.2f}/m{c['margin']:.2f}/se{c['tau_se']:.2f} ok {ok}/{ins} ({100*ok/ins:.0f}%) wr {wrong} fa {fa}/{none}")
        print(f"{tag:45s} " + " | ".join(s), flush=True)
    json.dump(res, open(os.path.join(HERE, "results", "curves.json"), "w"), indent=1)
