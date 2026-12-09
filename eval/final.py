#!/usr/bin/env python3
"""Final check of the recommended operating point (separate margin for side-effect intents).
usage: final.py variant tau margin tau_se margin_se"""
import json, os, sys
sys.argv += [] 
from sink_exp import run, ROWS
from evaluate import SIDE
V, tau, m, tse, mse = sys.argv[1], *map(float, sys.argv[2:6])
def dec(r, s):
    ti, ts, ss = s
    if ti == "NONE": return "NONE"
    if ti in SIDE:
        if ts < tse or ts - ss < mse or r["lexical"]["negated"]: return "NONE"
    elif ts < tau or ts - ss < m: return "NONE"
    return ti
o = run(V); res = {}
for sink, sc in o.items():
    for split in ("dev", "test", "all"):
        c = dict(resc_ins=0, ok=0, wrong=0, resc_none=0, fa=0, fa_side=0, comb_ins=0, comb_ok_lex=0, comb_ok=0, comb_none=0, comb_fa_lex=0, comb_fa=0)
        fal = set(); wl = set()
        for i, r in enumerate(ROWS):
            if split != "all" and r["split"] != split: continue
            lx = r["lexical"]; lexg = lx["intent"] if lx["status"] == "MATCH" else "NONE"
            g = lexg if lx["status"] == "MATCH" else dec(r, sc[i])
            if r["expect"] == "NONE":
                c["comb_none"] += 1; c["comb_fa_lex"] += lexg != "NONE"; c["comb_fa"] += g != "NONE"
            else:
                c["comb_ins"] += 1; c["comb_ok_lex"] += lexg == r["expect"]; c["comb_ok"] += g == r["expect"]
            if lx["status"] == "MATCH": continue
            if r["expect"] == "NONE":
                c["resc_none"] += 1; c["fa"] += g != "NONE"; c["fa_side"] += g in SIDE
                if g != "NONE": fal.add((r["line"], g))
            else:
                c["resc_ins"] += 1; c["ok"] += g == r["expect"]
                if g not in ("NONE", r["expect"]): c["wrong"] += 1; wl.add((r["line"], r["expect"], g))
        c["fa_lines"] = sorted(fal); c["wrong_lines"] = sorted(wl)
        res[f"sink{int(sink)}|{split}"] = c
        print(f"{V} sink={int(sink)} {split:4s} rescue ok {c['ok']}/{c['resc_ins']} ({100*c['ok']/c['resc_ins']:.1f}%) wrong {c['wrong']} FA {c['fa']}/{c['resc_none']} ({100*c['fa']/c['resc_none']:.1f}%, side {c['fa_side']}) | pipeline correct {c['comb_ok_lex']}->{c['comb_ok']}/{c['comb_ins']} FA {c['comb_fa_lex']}->{c['comb_fa']}/{c['comb_none']}")
        if split == "test": print("   FA:", c["fa_lines"]); print("   wrong:", c["wrong_lines"])
json.dump(res, open(f"results/final_{V.replace('/','_')}.json", "w"), indent=1)
