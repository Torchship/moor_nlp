#!/usr/bin/env python3
"""Semantic-rescue evaluation.

For every variant and slot mode: embed every unique line and every unique
authored phrase, then for each row of paraphrases.jsonl whose lexical status is
NONE or AMBIGUOUS compute per-intent score = max cosine over the intent's
phrases, top/second, and decide accept iff top >= tau(intent) and
top - second >= margin.

Calibration on split=dev, report on split=test and on all rows.
Outputs eval/results/<variant>__<slot>.json and eval/results/summary.json.
"""
import argparse, json, os, re, sys, time
import numpy as np
from embed import Encoder, VARIANTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG = json.load(open(os.path.join(ROOT, "fixtures/config.json")))
SIDE = set(CFG["side_effect_intents"]) | {"borrow", "steal"}
DROP_PHRASES = set(CFG.get("drop_phrases", []))
NPCS = ["phlox", "artem", "ava", "charlotte", "harry", "sato"]
PROFILES = {n: json.load(open(os.path.join(ROOT, f"fixtures/semantic/profiles/{n}.json"))) for n in NPCS}
ROWS = [json.loads(l) for l in open(os.path.join(ROOT, "fixtures/semantic/paraphrases.jsonl"))]
SLOT_RE = re.compile(r"<([a-z_]+)>")
TAUS = np.round(np.arange(0.30, 0.96, 0.01), 2)
MARGINS = np.round(np.arange(0.0, 0.151, 0.01), 2)


def slot_fill(p, mode):
    if mode == "word":
        q = SLOT_RE.sub(lambda m: m.group(1), p)
    elif mode == "something":
        q = SLOT_RE.sub("something", p)
    elif mode == "drop":
        q = SLOT_RE.sub("", p)
        q = re.sub(r"\b(a|an|the|my|this)\s*$", "", q.strip())
    else:
        raise ValueError(mode)
    return " ".join(q.split())


def phrase_table(npc, mode, sink):
    """[(intent, phrase_text)] for the NPC. sink: keep the NONE pseudo-intent."""
    out = []
    for intent, prof in PROFILES[npc]["profiles"].items():
        if intent == "NONE" and not sink:
            continue
        for p in prof["phrases"]:
            if p in DROP_PHRASES:
                continue
            out.append((intent, slot_fill(p, mode)))
    return out


def in_rescue(r):
    return r["lexical"]["status"] in ("NONE", "AMBIGUOUS")


def decide(top_i, top, second, tau, tau_se, margin, negated):
    if top_i is None or top_i == "NONE":
        return "NONE"
    t = tau_se if top_i in SIDE else tau
    if top < t or top - second < margin:
        return "NONE"
    if negated and top_i in SIDE:
        return "NONE"
    return top_i


def score_rows(enc, mode, sink):
    lines = sorted({r["line"] for r in ROWS})
    tabs = {n: phrase_table(n, mode, sink) for n in NPCS}
    phrases = sorted({p for t in tabs.values() for _, p in t})
    t0 = time.time()
    L = enc.encode(lines)
    P = enc.encode(phrases)
    enc_time = time.time() - t0
    li = {s: i for i, s in enumerate(lines)}
    pi = {s: i for i, s in enumerate(phrases)}
    per_npc = {}
    for n, tab in tabs.items():
        intents = sorted({i for i, _ in tab})
        idx = np.array([pi[p] for _, p in tab])
        owner = np.array([intents.index(i) for i, _ in tab])
        per_npc[n] = (intents, idx, owner)
    scored = []
    for r in ROWS:
        intents, idx, owner = per_npc[r["npc"]]
        s = P[idx] @ L[li[r["line"]]]
        best = np.full(len(intents), -1.0)
        np.maximum.at(best, owner, s)
        order = np.argsort(-best)
        top_i, sec_i = intents[order[0]], intents[order[1]]
        # second-best among *other* intents; when the NONE sink is on, NONE counts as a competitor
        scored.append((top_i, float(best[order[0]]), sec_i, float(best[order[1]]),
                       {intents[k]: round(float(best[k]), 4) for k in order[:3]}))
    return scored, enc_time, len(lines) + len(phrases)


def metrics(rows, scored, tau, tau_se, margin, rescue_only=True):
    """Returns counts over the selected rows."""
    m = dict(ins=0, ins_ok=0, ins_wrong=0, none=0, none_fa=0, none_fa_side=0, ins_wrong_side=0)
    for r, (ti, ts, si, ss, _) in zip(rows, scored):
        if rescue_only and not in_rescue(r):
            continue
        got = decide(ti, ts, ss, tau, tau_se, margin, r["lexical"]["negated"])
        if r["expect"] == "NONE":
            m["none"] += 1
            if got != "NONE":
                m["none_fa"] += 1
                m["none_fa_side"] += got in SIDE
        else:
            m["ins"] += 1
            if got == r["expect"]:
                m["ins_ok"] += 1
            elif got != "NONE":
                m["ins_wrong"] += 1
                m["ins_wrong_side"] += got in SIDE
    return m


def combined(rows, scored, tau, tau_se, margin):
    """Whole pipeline: lexical MATCH stands; NONE/AMBIGUOUS go to rescue."""
    m = dict(ins=0, ins_ok=0, ins_wrong=0, none=0, none_fa=0, lex_ins_ok=0, lex_none_fa=0)
    for r, (ti, ts, si, ss, _) in zip(rows, scored):
        lx = r["lexical"]
        lex_got = lx["intent"] if lx["status"] == "MATCH" else "NONE"
        got = decide(ti, ts, ss, tau, tau_se, margin, lx["negated"]) if in_rescue(r) else lex_got
        if r["expect"] == "NONE":
            m["none"] += 1
            m["none_fa"] += got != "NONE"
            m["lex_none_fa"] += lex_got != "NONE"
        else:
            m["ins"] += 1
            m["ins_ok"] += got == r["expect"]
            m["ins_wrong"] += got not in ("NONE", r["expect"])
            m["lex_ins_ok"] += lex_got == r["expect"]
    return m


def calibrate(rows, scored, far_cap=0.02, side_cap=0.005):
    """Pick (tau, margin) maximising rescued-correct on dev subject to
    false-accept rate (NONE rows + wrong-intent accepts) <= far_cap; then pick
    the lowest tau_se >= tau keeping side-effect false accepts <= side_cap."""
    best = None
    for tau in TAUS:
        for mg in MARGINS:
            m = metrics(rows, scored, tau, tau, mg)
            far = m["none_fa"] / max(1, m["none"])
            wr = m["ins_wrong"] / max(1, m["ins"])
            if far <= far_cap and wr <= far_cap * 2:
                key = (m["ins_ok"], -m["none_fa"], -m["ins_wrong"], -tau)
                if best is None or key > best[0]:
                    best = (key, float(tau), float(mg))
    if best is None:
        return None
    _, tau, mg = best
    tau_se = tau
    for t in TAUS[TAUS >= tau]:
        m = metrics(rows, scored, tau, t, mg)
        side_bad = (m["none_fa_side"] + m["ins_wrong_side"]) / max(1, m["none"])
        if side_bad <= side_cap:
            tau_se = float(t)
            break
    else:
        tau_se = 1.0
    return dict(tau=tau, margin=mg, tau_side_effect=tau_se)


def run(variant, modes, sinks, far_cap):
    enc = Encoder(variant, threads=4)
    res = []
    dev = [i for i, r in enumerate(ROWS) if r["split"] == "dev"]
    test = [i for i, r in enumerate(ROWS) if r["split"] == "test"]
    for mode in modes:
        for sink in sinks:
            scored, et, n = score_rows(enc, mode, sink)
            sub = lambda ids: ([ROWS[i] for i in ids], [scored[i] for i in ids])
            cal = calibrate(*sub(dev), far_cap=far_cap)
            out = dict(variant=variant, slot=mode, sink=sink, size=enc.size, enc_time=et, n_texts=n, cal=cal)
            if cal:
                a = (cal["tau"], cal["tau_side_effect"], cal["margin"])
                out["dev"] = metrics(*sub(dev), *a)
                out["test"] = metrics(*sub(test), *a)
                out["all"] = metrics(ROWS, scored, *a)
                out["combined_test"] = combined(*sub(test), *a)
                out["combined_all"] = combined(ROWS, scored, *a)
            res.append(out)
            os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
            tag = f"{variant.replace('/', '_')}__{mode}__{'sink' if sink else 'nosink'}"
            np.save(os.path.join(HERE, "results", tag + ".npy"),
                    np.array([(s[1], s[3]) for s in scored], np.float32))
            json.dump({"meta": out, "rows": [dict(npc=r["npc"], line=r["line"], expect=r["expect"], split=r["split"],
                       lex=r["lexical"]["status"], top=s[0], top_s=round(s[1], 4), second=s[2], second_s=round(s[3], 4))
                       for r, s in zip(ROWS, scored)]},
                      open(os.path.join(HERE, "results", tag + ".json"), "w"))
            t = out.get("test", {})
            print(f"{variant:24s} {mode:9s} sink={int(sink)} cal={cal} test ok {t.get('ins_ok')}/{t.get('ins')} "
                  f"wrong {t.get('ins_wrong')} noneFA {t.get('none_fa')}/{t.get('none')}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--modes", default="word,something,drop")
    ap.add_argument("--sinks", default="0,1")
    ap.add_argument("--far", type=float, default=0.02)
    ap.add_argument("--out", default="summary.json")
    a = ap.parse_args()
    allres = []
    for v in a.variants.split(","):
        allres += run(v, a.modes.split(","), [bool(int(s)) for s in a.sinks.split(",")], a.far)
        json.dump(allres, open(os.path.join(HERE, "results", a.out), "w"), indent=1)
