#!/usr/bin/env python3
"""fixtures/semantic/reference_embeddings.jsonl from the packaged model in models/e5-small-v2.
Each row: text (as typed), input (prefix + text, what is tokenized), kind, token ids,
attention length, first8, full L2-normalised fp32 vector, first8 of the int8 model."""
import json, os, random, re, sys
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "models/e5-small-v2"); man = json.load(open(os.path.join(M, "manifest.json")))
tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json")); tok.no_padding(); tok.enable_truncation(man["max_len"])
def sess(p):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.log_severity_level = 3
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
S32 = sess(os.path.join(M, "model.onnx")); S8 = sess(os.path.join(M, "onnx/model_qint8_avx512_vnni.onnx"))
def emb(s, text):  # one text at a time: no padding at all, the simplest Rust path
    e = tok.encode(man["prefix"] + text); ids = np.array([e.ids], np.int64); am = np.ones_like(ids)
    h = s.run(None, {"input_ids": ids, "attention_mask": am, "token_type_ids": np.zeros_like(ids)})[0][0]
    v = h.mean(0); return e.ids, (v / np.linalg.norm(v)).astype(np.float32)
rows = [json.loads(l) for l in open(os.path.join(ROOT, "fixtures/semantic/paraphrases.jsonl"))]
rnd = random.Random(7)
ins = sorted({r["line"] for r in rows if r["expect"] != "NONE"}); none = sorted({r["line"] for r in rows if r["expect"] == "NONE"})
prof = json.load(open(os.path.join(ROOT, "fixtures/semantic/profiles/phlox.json")))["profiles"]
phr = sorted({re.sub(r"<([a-z_]+)>", r"\1", p) for i, v in prof.items() for p in v["phrases"]})
edge = ["", "hi", "I'm good", "  What's   UP?? ", "café ☕ naïve", "a " * 200, "<item>", "give me a <item>", "how much for the beer", "ÿøü 漢字"]
pick = [("player_line", t) for t in rnd.sample(ins, 80)] + [("none_line", t) for t in rnd.sample(none, 40)] + \
       [("phrase", t) for t in rnd.sample(phr, 70)] + [("edge", t) for t in edge]
out = open(os.path.join(ROOT, "fixtures/semantic/reference_embeddings.jsonl"), "w")
for kind, t in pick:
    ids, v = emb(S32, t); _, v8 = emb(S8, t)
    out.write(json.dumps(dict(kind=kind, text=t, input=man["prefix"] + t, ids=ids, n_tokens=len(ids),
        first8=[round(float(x), 6) for x in v[:8]], embedding=[round(float(x), 7) for x in v],
        int8_first8=[round(float(x), 6) for x in v8[:8]], int8_cos_to_fp32=round(float(v @ v8), 5))) + "\n")
out.close(); print(len(pick), "rows")
