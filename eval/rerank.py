#!/usr/bin/env python3
"""t-17: rerank the semantic top candidates with a cross-encoder.

For every lexical NONE/AMBIGUOUS row: e5-small (as shipped: word slots, exemplar sink) ranks intents by their best
phrase. The top K intents (NONE included, its best exemplar or NONE phrase as its text) go to a cross-encoder that
scores (line, phrase) pairs; each intent is represented by its e5-best phrase AND its next P-1 nearest phrases
(the intent's score is the max). Decision rules, calibrated on dev, reported on test:

  ce        accept the cross-encoder's top intent when its probability >= t (t_se for side effects) and it leads the
            runner-up by >= m; NONE winning stays NONE; negation guard as shipped
  gate      the shipped e5 rule decides first; a line e5 rejected is accepted only when e5's top is >= floor AND the
            cross-encoder agrees with e5's top at >= t (t_se) with margin m. Never overrides an e5 accept.
  veto      the shipped e5 rule, but an e5 accept is dropped when the cross-encoder puts another intent first

usage: rerank.py <hf repo> [K] [P]
"""
import json, os, sys, time, hashlib
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
from evaluate import ROWS, NPCS, SIDE, phrase_table
from embed import Encoder
from combine import base, BASE

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
P = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SC = json.load(open(os.path.join(HERE, "results/e5_fp32_word_sinkexp_scores.json")))["True"]
tag = REPO.split("/")[-1] + f"_k{K}_p{P}"


class Cross:
    def __init__(self, repo):
        f = lambda n: hf_hub_download(repo, n, cache_dir=os.path.join(HERE, "hf_cache"))
        self.tok = Tokenizer.from_file(f("tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(256)
        self.cfg = json.load(open(f("config.json")))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 16
        self.s = ort.InferenceSession(f("onnx/model.onnx"), so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.s.get_inputs()]
        self.n_labels = self.cfg.get("num_labels", len(self.cfg.get("id2label", {0: 0})))

    def score(self, pairs, bs=64):
        out = []
        for i in range(0, len(pairs), bs):
            enc = self.tok.encode_batch(pairs[i:i + bs])
            L = max(len(e.ids) for e in enc)
            pad = self.tok.token_to_id("<pad>") or 0
            ids = np.full((len(enc), L), pad, dtype=np.int64)
            mask = np.zeros((len(enc), L), dtype=np.int64)
            tt = np.zeros((len(enc), L), dtype=np.int64)
            for j, e in enumerate(enc):
                ids[j, :len(e.ids)] = e.ids
                mask[j, :len(e.ids)] = 1
                tt[j, :len(e.ids)] = e.type_ids
            feed = {"input_ids": ids, "attention_mask": mask}
            "token_type_ids" in self.inputs and feed.update(token_type_ids=tt)
            lo = self.s.run(None, feed)[0]
            if lo.shape[-1] == 1:
                p = 1 / (1 + np.exp(-lo[:, 0]))
            else:
                p = np.exp(lo) / np.exp(lo).sum(-1, keepdims=True)
                p = p[:, -1]
            out.extend(p.tolist())
        return out


def candidates():
    """Per rescue row: [(intent, [phrases nearest first])] for e5's top K intents."""
    enc = Encoder("e5-small/fp32", threads=16)
    noneset = sorted({r["line"] for r in ROWS if r["expect"] == "NONE" and r["split"] == "dev"})
    tabs = {n: phrase_table(n, "word", True) for n in NPCS}
    lines = sorted({r["line"] for r in ROWS})
    li = {s: i for i, s in enumerate(lines)}
    Lv = enc.encode(lines)
    phrases = sorted({p for t in tabs.values() for _, p in t} | set(noneset))
    pi = {s: i for i, s in enumerate(phrases)}
    Pv = enc.encode(phrases)
    out = {}
    for idx, r in enumerate(ROWS):
        if r["lexical"]["status"] == "MATCH":
            continue
        tab = [(i, p) for i, p in tabs[r["npc"]]] + [("NONE", p) for p in noneset if p != r["line"]]
        s = Pv[[pi[p] for _, p in tab]] @ Lv[li[r["line"]]]
        by = {}
        for (i, p), v in zip(tab, s):
            by.setdefault(i, []).append((float(v), p))
        ranked = sorted(by.items(), key=lambda kv: -max(x[0] for x in kv[1]))[:K]
        out[idx] = [(i, [p for _, p in sorted(v, reverse=True)[:P]]) for i, v in ranked]
    return out


def main():
    cache = os.path.join(HERE, f"results/rerank_{tag}.json")
    if os.path.exists(cache):
        CE = {int(k): v for k, v in json.load(open(cache)).items()}
    else:
        cand = candidates()
        ce = Cross(REPO)
        pairs, keys = [], []
        for idx, cs in cand.items():
            for i, ps in cs:
                for p in ps:
                    pairs.append((ROWS[idx]["line"], p))
                    keys.append((idx, i))
        t0 = time.time()
        sc = ce.score(pairs)
        dt = time.time() - t0
        print(f"{len(pairs)} pairs in {dt:.1f}s ({1000 * dt / len(pairs):.2f} ms/pair, 16 threads CPU)")
        CE = {}
        for (idx, i), v in zip(keys, sc):
            d = CE.setdefault(idx, {})
            d[i] = max(d.get(i, 0.0), v)
        CE = {idx: sorted(d.items(), key=lambda kv: -kv[1]) for idx, d in CE.items()}
        json.dump(CE, open(cache, "w"))
    evaluate(CE)


def rule_ce(t, tse, m):
    def f(idx, r, s):
        ce = CEG[idx]
        (ti, tv), sv = ce[0], (ce[1][1] if len(ce) > 1 else 0.0)
        if ti == "NONE":
            return "NONE"
        if ti in SIDE and (r["lexical"]["negated"] or tv < tse or tv - sv < m):
            return "NONE"
        if tv < t or tv - sv < m:
            return "NONE"
        return ti
    return f


def rule_gate(floor, t, tse, m):
    def f(idx, r, s):
        g = base(r, s)
        if g != "NONE":
            return g
        ti, ts, ss = s
        if ti == "NONE" or ts < floor:
            return "NONE"
        ce = CEG[idx]
        (ci, cv), sv = ce[0], (ce[1][1] if len(ce) > 1 else 0.0)
        if ci != ti or cv - sv < m:
            return "NONE"
        if ti in SIDE and (r["lexical"]["negated"] or cv < tse):
            return "NONE"
        return ti if cv >= t else "NONE"
    return f


def rule_veto():
    def f(idx, r, s):
        g = base(r, s)
        return g if g == "NONE" or CEG[idx][0][0] == g else "NONE"
    return f


def counts(ids, fn):
    c = dict(ins=0, ok=0, wrong=0, none=0, fa=0, side_fa=0)
    fl, wl = set(), set()
    for i in ids:
        r = ROWS[i]
        if r["lexical"]["status"] == "MATCH":
            continue
        g = fn(i, r, SC[i])
        if r["expect"] == "NONE":
            c["none"] += 1
            c["fa"] += g != "NONE"
            c["side_fa"] += g in SIDE
            g != "NONE" and fl.add((r["line"], g))
        else:
            c["ins"] += 1
            c["ok"] += g == r["expect"]
            if g not in ("NONE", r["expect"]):
                c["wrong"] += 1
                c["side_fa"] += g in SIDE
                wl.add((r["line"], r["expect"], g))
    c["fa_lines"], c["wrong_lines"] = sorted(fl), sorted(wl)
    return c


def evaluate(CE):
    global CEG
    CEG = CE
    dev = [i for i, r in enumerate(ROWS) if r["split"] == "dev"]
    test = [i for i, r in enumerate(ROWS) if r["split"] == "test"]
    top1 = {"e5": 0, "ce": 0, "n": 0}
    for i in test:
        r = ROWS[i]
        if r["lexical"]["status"] == "MATCH" or r["expect"] == "NONE":
            continue
        top1["n"] += 1
        top1["e5"] += SC[i][0] == r["expect"]
        top1["ce"] += CE[i][0][0] == r["expect"]
    print(f"{tag}: test in-scope rescue rows, top-1 intent: e5 {top1['e5']}/{top1['n']}, reranked {top1['ce']}/{top1['n']}")
    res = {"top1": top1}
    show = lambda n, p, c: print(f"  {n:6s} {str(p):34s} rescued {c['ok']:3d}/{c['ins']} wrong {c['wrong']:2d} FA {c['fa']:2d}/{c['none']} side {c['side_fa']}")
    show("base", tuple(BASE.values()), counts(test, lambda i, r, s: base(r, s)))
    show("veto", "", counts(test, rule_veto()))
    res["veto"] = counts(test, rule_veto())
    T = [round(x, 3) for x in np.arange(0.3, 0.991, 0.02)]
    M = [0.0, 0.05, 0.1, 0.2, 0.3]
    F = [0.80, 0.83, 0.85, 0.87, 0.89]
    for cap in (0.01, 0.02):
        for name, grid, mk in (("ce", [(t, tse, m) for t in T for tse in T if tse >= t for m in M], rule_ce),
                               ("gate", [(f, t, tse, m) for f in F for t in T for tse in T if tse >= t for m in M], rule_gate)):
            best = None
            for p in grid:
                c = counts(dev, mk(*p))
                if c["fa"] / c["none"] <= cap and c["wrong"] / c["ins"] <= 2 * cap and c["side_fa"] / c["none"] <= cap / 4:
                    k = (c["ok"], -c["fa"], -c["wrong"])
                    if best is None or k > best[0]:
                        best = (k, p)
            if not best:
                print(f"  {name} cap {cap}: nothing meets the cap")
                continue
            ct = counts(test, mk(*best[1]))
            show(f"{name}@{cap}", best[1], ct)
            print("     FA:", ct["fa_lines"][:6], "\n     wrong:", ct["wrong_lines"][:6])
            res[f"{name}|{cap}"] = dict(params=best[1], test=ct)
    json.dump(res, open(os.path.join(HERE, f"results/rerank_eval_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
