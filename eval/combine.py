#!/usr/bin/env python3
"""t-18: does weighing the lexical score in help the semantic rescue?

Uses the cached e5-small fp32 scores (word slots, NONE exemplar sink: results/e5_fp32_word_sinkexp_scores.json,
one [top intent, top score, second score] per paraphrase row) and the live lexical result stored on each row
(top intent + score, runner-up intent + score, negated).

Rules (all only on lexical NONE/AMBIGUOUS rows; NONE winning the semantic vote always stays NONE):
  base     the shipped rule: tau/margin, tau_se/margin_se for side-effect intents, negation guard
  agree    base, OR: semantic top == lexical top (or runner-up) and sem >= tau_a, margin >= m_a
  linear   comb = sem + w * lex(sem top) (lex = the lexical score of that intent when it is the lexical top
           or runner-up, else 0); accept when comb >= tau_c (tau_c_se for side effects) and margin >= m
Calibrated on dev: most correct rescues with NONE false-accepts <= cap and wrong <= 2*cap, side-effect
false accepts <= cap/4. Reported on test and all rows. Writes results/combine.json.
"""
import json, os, itertools
import numpy as np
from evaluate import ROWS, SIDE

HERE = os.path.dirname(os.path.abspath(__file__))
SC = json.load(open(os.path.join(HERE, "results/e5_fp32_word_sinkexp_scores.json")))["True"]
BASE = dict(tau=0.91, m=0.015, tse=0.92, mse=0.04)


def lexs(r, intent):
    lx = r["lexical"]
    if intent == lx.get("top"):
        return lx["score"]
    if intent == lx.get("runner_up"):
        return lx.get("runner_up_score", 0.0)
    return 0.0


def base(r, s, p=BASE):
    ti, ts, ss = s
    if ti == "NONE":
        return "NONE"
    if ti in SIDE:
        if ts < p["tse"] or ts - ss < p["mse"] or r["lexical"]["negated"]:
            return "NONE"
    elif ts < p["tau"] or ts - ss < p["m"]:
        return "NONE"
    return ti


def agree(r, s, tau_a, m_a, tse_a):
    g = base(r, s)
    if g != "NONE":
        return g
    ti, ts, ss = s
    if ti == "NONE" or lexs(r, ti) <= 0:
        return "NONE"
    if ti in SIDE and (r["lexical"]["negated"] or ts < tse_a):
        return "NONE"
    if ts >= tau_a and ts - ss >= m_a:
        return ti
    return "NONE"


def linear(r, s, w, tau_c, tse_c, m):
    ti, ts, ss = s
    if ti == "NONE":
        return "NONE"
    c = ts + w * lexs(r, ti)
    if ti in SIDE:
        if r["lexical"]["negated"] or c < tse_c or ts - ss < max(m, BASE["mse"]):
            return "NONE"
    elif c < tau_c or ts - ss < m:
        return "NONE"
    return ti


def counts(idx, fn):
    c = dict(ins=0, ok=0, wrong=0, none=0, fa=0, side_fa=0, pipe_ok=0, pipe_ins=0, pipe_fa=0, pipe_none=0)
    fa_lines, wrong_lines = set(), set()
    for i in idx:
        r = ROWS[i]
        lx = r["lexical"]
        lexg = lx["intent"] if lx["status"] == "MATCH" else "NONE"
        g = lexg if lx["status"] == "MATCH" else fn(r, SC[i])
        if r["expect"] == "NONE":
            c["pipe_none"] += 1
            c["pipe_fa"] += g != "NONE"
        else:
            c["pipe_ins"] += 1
            c["pipe_ok"] += g == r["expect"]
        if lx["status"] == "MATCH":
            continue
        if r["expect"] == "NONE":
            c["none"] += 1
            c["fa"] += g != "NONE"
            c["side_fa"] += g in SIDE
            g != "NONE" and fa_lines.add((r["line"], g))
        else:
            c["ins"] += 1
            c["ok"] += g == r["expect"]
            if g not in ("NONE", r["expect"]):
                c["wrong"] += 1
                c["side_fa"] += g in SIDE
                wrong_lines.add((r["line"], r["expect"], g))
    c["fa_lines"] = sorted(fa_lines)
    c["wrong_lines"] = sorted(wrong_lines)
    return c


def ok_under(c, cap):
    return c["fa"] / c["none"] <= cap and c["wrong"] / c["ins"] <= 2 * cap and c["side_fa"] / c["none"] <= cap / 4


def calibrate(dev, grid, make, cap):
    best = None
    for params in grid:
        c = counts(dev, make(*params))
        if ok_under(c, cap):
            k = (c["ok"], -c["fa"], -c["wrong"])
            if best is None or k > best[0]:
                best = (k, params)
    return best and best[1]


def show(name, params, c):
    return (f"{name:7s} {str(params):38s} rescued {c['ok']:3d}/{c['ins']} wrong {c['wrong']:2d} "
            f"FA {c['fa']:2d}/{c['none']} side {c['side_fa']} | pipeline {c['pipe_ok']}/{c['pipe_ins']} FA {c['pipe_fa']}/{c['pipe_none']}")


if __name__ == "__main__":
    dev = [i for i, r in enumerate(ROWS) if r["split"] == "dev"]
    test = [i for i, r in enumerate(ROWS) if r["split"] == "test"]
    alln = list(range(len(ROWS)))
    T = [round(x, 3) for x in np.arange(0.85, 0.951, 0.005)]
    M = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
    W = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
    out = {}
    print(show("base", tuple(BASE.values()), counts(test, base)), "(test)")
    out["base"] = dict(params=BASE, test=counts(test, base), all=counts(alln, base))
    for cap in (0.01, 0.02):
        ga = [(t, m, tse) for t in T for m in M for tse in T if tse >= t]
        pa = calibrate(dev, ga, lambda t, m, tse: (lambda r, s: agree(r, s, t, m, tse)), cap)
        gl = [(w, t, tse, m) for w in W for t in T for tse in T if tse >= t for m in M]
        pl = calibrate(dev, gl, lambda w, t, tse, m: (lambda r, s: linear(r, s, w, t + w * 0.5, tse + w * 0.5, m)), cap)
        for name, p, fn in (("agree", pa, pa and (lambda r, s: agree(r, s, *pa))),
                            ("linear", pl, pl and (lambda r, s: linear(r, s, pl[0], pl[1] + pl[0] * 0.5, pl[2] + pl[0] * 0.5, pl[3])))):
            if not p:
                print(name, cap, "no setting meets the cap")
                continue
            ct, ca = counts(test, fn), counts(alln, fn)
            out[f"{name}|{cap}"] = dict(params=p, test=ct, all=ca)
            print(f"cap {cap}: " + show(name, p, ct), "(test)")
            print(f"          " + show(name, p, ca), "(all)")
            print("   FA:", ct["fa_lines"][:8])
            print("   wrong:", ct["wrong_lines"][:8])
    json.dump(out, open(os.path.join(HERE, "results/combine.json"), "w"), indent=1)
