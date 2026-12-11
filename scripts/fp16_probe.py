"""Find where Qwen3-14B overflows under fp16 autocast: max |activation| per decoder layer and per Linear output."""
import json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser("~/ntl/lib"))
from lora_infer import build, load_weights
from textnorm import normalize
tag = sys.argv[1]
meta = json.load(open(os.path.expanduser(f"~/ntl/runs/{tag}/{tag}_run.json"))); cfg, L = meta["cfg"], meta["labels"]
tr = pd.read_csv(os.path.expanduser("~/ntl/data/comp/train.csv")); texts = [normalize(t) for t in tr["text"].fillna("").astype(str)[:256]]
net, tok = build(cfg["model_dir"], cfg, len(L), quant="int8", devices=["cuda:0"])
load_weights(net, os.path.expanduser(f"~/ntl/runs/{tag}/{tag}_full.pt"))
stats = {}
def hook(name):
    def f(m, a, out):
        o = out[0] if isinstance(out, tuple) else out
        stats[name] = max(stats.get(name, 0), float(o.detach().abs().float().nan_to_num(posinf=7e4).max()))
    return f
inner = net.base.base_model.model
for i, layer in enumerate(inner.layers):
    layer.register_forward_hook(hook(f"L{i:02d}.out"))
    for nm, m in layer.named_modules():
        if nm.endswith(("down_proj", "o_proj", "up_proj", "gate_proj")) and hasattr(m, "base_layer"):
            m.register_forward_hook(hook(f"L{i:02d}.{nm}"))
enc = tok(texts, padding=True, truncation=True, max_length=320, return_tensors="pt")
with torch.no_grad():
    for i in range(0, len(texts), 32):
        with torch.autocast("cuda", dtype=torch.float16):
            net(enc["input_ids"][i:i+32].cuda(), enc["attention_mask"][i:i+32].cuda())
big = sorted(stats.items(), key=lambda kv: -kv[1])[:14]
for k, v in big: print(f"{k:28s} max|x| {v:,.0f}")
print("layers whose output exceeds 30k:", [k for k, v in stats.items() if k.endswith(".out") and v > 3e4])
