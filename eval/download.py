import json
from huggingface_hub import hf_hub_download
C = {
 "minilm-l6":   ("sentence-transformers/all-MiniLM-L6-v2",       ["onnx/model.onnx","onnx/model_qint8_avx512_vnni.onnx","onnx/model_quint8_avx2.onnx"]),
 "bge-small":   ("BAAI/bge-small-en-v1.5",                       ["onnx/model.onnx"]),
 "bge-small-x": ("Xenova/bge-small-en-v1.5",                     ["onnx/model_quantized.onnx","onnx/model_int8.onnx"]),
 "e5-small":    ("intfloat/e5-small-v2",                          ["model.onnx","onnx/model_qint8_avx512_vnni.onnx"]),
 "gte-small":   ("thenlper/gte-small",                            ["onnx/model.onnx","onnx/model_qint8_avx512_vnni.onnx"]),
 "para-l3":     ("sentence-transformers/paraphrase-MiniLM-L3-v2", ["onnx/model.onnx","onnx/model_qint8_avx512_vnni.onnx","onnx/model_quint8_avx2.onnx"]),
 "potion-8m":   ("minishlab/potion-base-8M",                      ["onnx/model.onnx","model.safetensors","config.json"]),
}
common = ["tokenizer.json","config.json","1_Pooling/config.json","tokenizer_config.json","special_tokens_map.json"]
out = {}
for k,(repo,files) in C.items():
    out[k] = {"repo": repo, "files": {}}
    for f in files + common:
        try:
            p = hf_hub_download(repo, f, cache_dir="hf_cache")
            out[k]["files"][f] = p
        except Exception as e:
            pass
    print(k, list(out[k]["files"]))
json.dump(out, open("downloads.json","w"), indent=1)
