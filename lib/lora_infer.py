"""Inference for LoRA runs trained with ntl_lora.py, sized for Kaggle T4 x2 (2 x 15 GB, fp16 only).

- quant="int8": base Linear weights stored as int8 with one fp16 scale per output row, dequantised to fp16 per matmul
  (pure PyTorch, no extra packages). LoRA, head, embeddings and norms stay fp16/fp32.
- devices: decoder layers are split evenly over the given devices; hidden states move between them by pre-hooks.
- texts are normalised with lib/textnorm when the run was trained with NTL_NORM=1.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textnorm import normalize  # noqa: E402


class Int8Linear(nn.Module):
    """int8 weight with one fp16 scale per output row; filled by build() straight from the checkpoint."""
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, dtype=torch.float16))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float16), requires_grad=False) if bias else None

    @property
    def weight(self):  # peft reads base_layer.weight for dtype/shape
        return self.qweight

    @torch.no_grad()
    def fill(self, w):
        w = w.to(self.qweight.device).float()
        scale = (w.abs().amax(1) / 127.0).clamp(min=1e-8)
        self.qweight.copy_(torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8))
        self.scale.copy_(scale.to(torch.float16))

    def forward(self, x):
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)[:, None]
        return F.linear(x, w, None if self.bias is None else self.bias.to(x.dtype))


class LoraLinear(nn.Module):
    """Same math and parameter names as peft's LoRA Linear (inference, dropout 0): base(x) + B(A(x)) * alpha/r."""
    def __init__(self, base_layer, r, alpha):
        super().__init__()
        self.base_layer = base_layer
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base_layer.in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, base_layer.out_features, bias=False)})
        self.scaling = alpha / r

    def forward(self, x):
        out = self.base_layer(x)
        a = self.lora_A["default"]
        return out + (self.lora_B["default"](a(x.to(a.weight.dtype))) * self.scaling).to(out.dtype)


class PeftLike(nn.Module):
    """Holds the base model at .base_model.model so parameter names match the saved peft checkpoints."""
    def __init__(self, model):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = model
        self.config = model.config

    def forward(self, **kw):
        return self.base_model.model(**kw)


def _fp32_forward(m):
    """Runs module m in fp32 outside autocast (for projections whose output overflows fp16); keeps parameter names."""
    bl = getattr(m, "base_layer", m)
    if isinstance(bl, nn.Linear):                           # plain fp16 Linear: hold this one matrix in fp32
        bl.float()
    orig = m.forward

    def forward(x, *a, **kw):
        with torch.autocast("cuda", enabled=False):
            return orig(x.float(), *a, **kw)
    m.forward = forward


def _to(obj, dev):
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to(o, dev) for o in obj)
    if isinstance(obj, list):
        return [_to(o, dev) for o in obj]
    if isinstance(obj, dict):
        return {k: _to(v, dev) for k, v in obj.items()}
    return obj


class Net(nn.Module):
    def __init__(self, base, k, out_dev):
        super().__init__()
        self.base, self.out_dev = base, out_dev
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(2 * base.config.hidden_size, k)

    def forward(self, input_ids, attention_mask):
        h = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h, attention_mask = h.to(self.out_dev).float(), attention_mask.to(self.out_dev)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        last = h[torch.arange(h.size(0), device=h.device), (attention_mask.sum(1) - 1).clamp(min=0)]
        return self.head(self.drop(torch.cat([mean, last], -1)))


def build(model_dir, cfg, k, quant="none", devices=("cuda:0",), fp32_mlp_layers=(-1,)):
    """Builds the model on the meta device and streams each checkpoint tensor straight to its GPU (safetensors mmap),
    quantising base Linear weights on the GPU when quant="int8". Peak CPU RAM stays at one tensor."""
    import json
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    conf = AutoConfig.from_pretrained(model_dir)
    with torch.device("meta"):
        try:
            base = AutoModel.from_config(conf, dtype=torch.float16)
        except TypeError:
            base = AutoModel.from_config(conf, torch_dtype=torch.float16)
        for name, mod in list(base.named_modules()):          # LoRA on every target Linear (no peft needed)
            for cname, child in list(mod.named_children()):
                if cname in cfg["targets"] and isinstance(child, nn.Linear):
                    bl = Int8Linear(child.in_features, child.out_features, child.bias is not None) if quant == "int8" else child
                    setattr(mod, cname, LoraLinear(bl, cfg["r"], cfg["alpha"]))
        base = PeftLike(base)
    inner = base.base_model.model  # Qwen3Model
    layers = inner.layers
    n, nd = len(layers), len(devices)
    layer_dev = [devices[min(nd - 1, i * nd // n)] for i in range(n)]
    inner.embed_tokens.to_empty(device=devices[0])
    for layer, dev in zip(layers, layer_dev):
        layer.to_empty(device=dev)
    inner.norm.to_empty(device=devices[-1])
    with torch.device(devices[0]):                         # meta init left inv_freq empty: rebuild it for real
        try:
            inner.rotary_emb = type(inner.rotary_emb)(config=conf, device=devices[0])
        except TypeError:
            inner.rotary_emb = type(inner.rotary_emb)(config=conf)
    for i in fp32_mlp_layers:                               # Qwen3-14B: last down_proj reaches >65k (fp16 inf)
        _fp32_forward(layers[i].mlp.down_proj)
    for layer, dev in zip(layers, layer_dev):
        layer.register_forward_pre_hook(lambda m, a, kw, dev=dev: (_to(a, dev), _to(kw, dev)), with_kwargs=True)
    inner.norm.register_forward_pre_hook(lambda m, a, dev=devices[-1]: _to(a, dev))

    params = dict(inner.named_parameters())
    mods = dict(inner.named_modules())
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    done = set()
    with torch.no_grad():
        for sh in shards:
            with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as f:
                for key in f.keys():
                    name = key[len("model."):] if key.startswith("model.") else key
                    if name.startswith("lm_head"):
                        continue
                    mname, leaf = name.rsplit(".", 1)
                    bl = mods.get(mname + ".base_layer")
                    if bl is not None:
                        if isinstance(bl, Int8Linear) and leaf == "weight":
                            bl.fill(f.get_tensor(key))
                        else:
                            getattr(bl, leaf).copy_(f.get_tensor(key).to(torch.float16))
                    elif name in params:
                        params[name].copy_(f.get_tensor(key).to(params[name].dtype))
                    else:
                        raise KeyError(f"checkpoint tensor {key} has no place in the model")
                    done.add(name)
    lora = {nm for nm, _ in inner.named_parameters() if "lora_" in nm}
    base_names = {nm.replace(".base_layer", "") for nm, _ in inner.named_parameters() if "lora_" not in nm}
    base_names |= {nm.replace(".base_layer", "").replace(".qweight", ".weight") for nm, _ in inner.named_buffers()
                   if nm.endswith("qweight")}
    missing = sorted(base_names - done)
    assert not missing, f"not loaded from checkpoint: {missing[:5]}"
    net = Net(base, k, devices[-1])
    net.head.to(devices[-1]).float()
    net.eval()
    net._expect = {"base.base_model.model." + nm for nm in lora} | {"head.weight", "head.bias"}
    return net, tok


def load_weights(net, path):
    sd = torch.load(path, map_location="cpu")
    own = net.state_dict()
    unknown = [n for n in sd if n not in own]
    assert not unknown, unknown[:3]
    absent = sorted(getattr(net, "_expect", set()) - set(sd))
    assert not absent, f"LoRA/head weights missing from {path}: {absent[:3]}"
    with torch.no_grad():
        for n, v in sd.items():
            own[n].copy_(v.to(own[n].dtype))


@torch.no_grad()
def predict(net, tok, texts, cfg, bs=32, dev0="cuda:0"):
    if cfg.get("norm"):
        texts = [normalize(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), net.head.out_features), dtype=np.float32)
    redo = 0
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        ids, mask = enc["input_ids"].to(dev0), enc["attention_mask"].to(dev0)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = net(ids, mask).float()
        if not torch.isfinite(lg).all():
            redo += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(ids, mask).float()
        out[idx] = torch.softmax(torch.nan_to_num(lg), -1).cpu().numpy()
    return out, redo
