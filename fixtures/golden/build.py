#!/usr/bin/env python3
"""Convert the raw MOO dumps in raw/ into the golden corpus layout and validate it.

raw/cases/*.jsonl   -> cases.jsonl          (ids assigned, option sentinels 0 -> null)
raw/profiles/*.json -> profiles/<key>.json  (copied)
raw/menus/*.json    -> menus/<key>.json     (copied)
raw/units/*.jsonl   -> units/*.jsonl        (copied, each line checked)
raw/npcs.json       -> npcs.json            (speaking-NPC census)
Prints counts; exits 1 on any validation problem.
"""
import json, os, shutil, sys, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
CASE_FILES = ["probe_log", "phrase_a", "phrase_b", "variant_a", "variant_b", "scope_a"]
problems = []


def dump(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def nul(v):
    return None if v == 0 else v


def main():
    for sub in ("profiles", "menus", "units"):
        os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    for sub in ("profiles", "menus"):
        for f in glob.glob(os.path.join(RAW, sub, "*.json")):
            json.load(open(f, encoding="utf-8"))
            shutil.copy(f, os.path.join(HERE, sub, os.path.basename(f)))
    shutil.copy(os.path.join(RAW, "npcs.json"), os.path.join(HERE, "npcs.json"))
    profiles = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(HERE, "profiles", "*.json"))}
    menus = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(HERE, "menus", "*.json"))}

    counters = collections.Counter()
    status = collections.Counter()
    errors = []
    out = []
    for name in CASE_FILES:
        for ln, raw in enumerate(open(os.path.join(RAW, "cases", name + ".jsonl"), encoding="utf-8"), 1):
            if not raw.strip():
                continue
            r = json.loads(raw)
            g = r["group"]
            counters[g] += 1
            o = r.get("options", {})
            rec = {
                "id": "%s-%d" % (g, counters[g]),
                "group": g,
                "npc": r["npc"],
                "npc_name": r["npc_name"],
                "line": r["line"],
                "profiles": r.get("profiles"),
                "full_profiles": r.get("full_profiles"),
                "scoped": r.get("scoped", []),
                "options": {
                    "menu": nul(o.get("menu", 0)),
                    "drop": o.get("drop", []),
                    "last_order": nul(o.get("last_order", 0)),
                    "slot_terms": nul(o.get("slot_terms", 0)),
                    "debug": 1,
                },
                "meta": r.get("meta", {}),
            }
            if "expect" in r:
                rec["expect"] = r["expect"]
                status[r["expect"]["status"]] += 1
            elif "expect_error" in r:
                rec["expect_error"] = r["expect_error"]
                rec["error_msg"] = r.get("error_msg", "")
                errors.append((rec["id"], rec["expect_error"], rec["line"][:60]))
            else:
                problems.append("%s:%d setup error %s %s" % (name, ln, r.get("setup_error"), r.get("error_msg")))
                continue
            if rec["profiles"] not in profiles:
                problems.append("%s missing profile %s" % (rec["id"], rec["profiles"]))
            if rec["full_profiles"] not in profiles:
                problems.append("%s missing full profile %s" % (rec["id"], rec["full_profiles"]))
            if rec["options"]["menu"] is not None and rec["options"]["menu"] not in menus:
                problems.append("%s missing menu %s" % (rec["id"], rec["options"]["menu"]))
            if rec["group"] == "probe" and rec["scoped"] != []:
                problems.append("%s probe with scope" % rec["id"])
            out.append(rec)
    with open(os.path.join(HERE, "cases.jsonl"), "w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(dump(rec) + "\n")
    # re-read to prove every line parses
    n = 0
    for raw in open(os.path.join(HERE, "cases.jsonl"), encoding="utf-8"):
        json.loads(raw)
        n += 1

    units = {}
    for f in sorted(glob.glob(os.path.join(RAW, "units", "*.jsonl"))):
        base = os.path.basename(f)
        lines = [l for l in open(f, encoding="utf-8") if l.strip()]
        for i, l in enumerate(lines, 1):
            u = json.loads(l)
            ref = u.get("ref") or {}
            if base == "build_index.jsonl":
                ref = {"full": u["full"]}
            if ref.get("full") and ref["full"] not in profiles:
                problems.append("%s:%d missing profile %s" % (base, i, ref["full"]))
            if ref.get("menu") and ref["menu"] not in menus:
                problems.append("%s:%d missing menu %s" % (base, i, ref["menu"]))
        with open(os.path.join(HERE, "units", base), "w", encoding="utf-8") as fh:
            fh.writelines(l if l.endswith("\n") else l + "\n" for l in lines)
        units[base] = len(lines)

    print("cases.jsonl lines:", n)
    for g, c in counters.items():
        print("  group %-8s %5d" % (g, c))
    print("  status", dict(status))
    print("  expect_error cases:", len(errors), errors[:10])
    print("profiles:", len(profiles), "menus:", len(menus))
    for k, v in units.items():
        print("  units/%-22s %6d" % (k, v))
    if problems:
        print("PROBLEMS (%d):" % len(problems))
        for p in problems[:50]:
            print("  ", p)
        sys.exit(1)
    print("OK: all lines parse, all referenced keys exist")


if __name__ == "__main__":
    main()
