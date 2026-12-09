"""Embedding backends used by the evaluation: ONNX transformer encoders and the
Model2Vec static model. Everything returns L2-normalised float32 rows."""
import json, os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DL = json.load(open(os.path.join(HERE, "downloads.json")))

# key -> (download key, onnx file, pooling, prefix)
VARIANTS = {
    "minilm-l6/fp32":        ("minilm-l6", "onnx/model.onnx", "mean", ""),
    "minilm-l6/qint8-vnni":  ("minilm-l6", "onnx/model_qint8_avx512_vnni.onnx", "mean", ""),
    "minilm-l6/quint8-avx2": ("minilm-l6", "onnx/model_quint8_avx2.onnx", "mean", ""),
    "bge-small/fp32":        ("bge-small", "onnx/model.onnx", "cls", ""),
    "bge-small/int8-xenova": ("bge-small-x", "onnx/model_quantized.onnx", "cls", ""),
    "e5-small/fp32":         ("e5-small", "model.onnx", "mean", "query: "),
    "e5-small/qint8-vnni":   ("e5-small", "onnx/model_qint8_avx512_vnni.onnx", "mean", "query: "),
    "gte-small/fp32":        ("gte-small", "onnx/model.onnx", "mean", ""),
    "gte-small/qint8-vnni":  ("gte-small", "onnx/model_qint8_avx512_vnni.onnx", "mean", ""),
    "para-l3/fp32":          ("para-l3", "onnx/model.onnx", "mean", ""),
    "para-l3/qint8-vnni":    ("para-l3", "onnx/model_qint8_avx512_vnni.onnx", "mean", ""),
    "para-l3/quint8-avx2":   ("para-l3", "onnx/model_quint8_avx2.onnx", "mean", ""),
    "potion-8m/onnx":        ("potion-8m", "onnx/model.onnx", "static", ""),
}


def l2n(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


class Encoder:
    def __init__(self, variant, threads=1, max_len=128):
        dk, f, self.pooling, self.prefix = VARIANTS[variant]
        files = DL[dk]["files"]
        self.path = files[f]
        self.tok = Tokenizer.from_file(files["tokenizer.json"])
        self.max_len = max_len
        # Some tokenizer.json files (all-MiniLM-L6-v2, gte-small) ship with
        # padding Fixed(128): turn it off and pad per batch ourselves.
        self.tok.no_padding()
        self.tok.no_truncation()
        if self.pooling != "static":
            self.tok.enable_truncation(max_len)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.size = os.path.getsize(self.path)

    def ids(self, text):
        if self.pooling == "static":
            return self.tok.encode(self.prefix + text, add_special_tokens=False).ids
        return self.tok.encode(self.prefix + text).ids

    def encode(self, texts, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            out.append(self._encode_batch(texts[i:i + batch]))
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def _encode_batch(self, texts):
        if self.pooling == "static":
            ids, offs = [], []
            for t in texts:
                offs.append(len(ids))
                ids.extend(self.ids(t))
            e = self.sess.run(None, {"input_ids": np.array(ids, np.int64), "offsets": np.array(offs, np.int64)})[0]
            return l2n(e)
        encs = self.tok.encode_batch([self.prefix + t for t in texts])
        L = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), L), np.int64)
        am = np.zeros((len(encs), L), np.int64)
        for j, e in enumerate(encs):
            ids[j, :len(e.ids)] = e.ids
            am[j, :len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": am}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        h = self.sess.run(None, feed)[0]
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = am[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        return l2n(v)
