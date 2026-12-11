"""Simulate Kaggle T4 inference on the 16 GB RX 9070 XT: fp16 base + LoRA fold weights, ~4,000 passages, time + fp16 health."""
import json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
run = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
meta = json.load(open(run)); cfg = meta["cfg"]; d = os.path.dirname(run); tag = cfg["tag"]
tr = pd.read_csv(os.path.expanduser("~/ntl/data/comp/train.csv"))
texts = list((tr.text.tolist() * 2)[:n])
t0 = time.time()
tok = AutoTokenizer.from_pretrained(cfg["model_dir"]); tok.padding_side = "right"
base = AutoModel.from_pretrained(cfg["model_dir"], dtype=torch.float16)
base = get_peft_model(base, LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=0.0, target_modules=cfg["targets"], bias="none"))
class Net(nn.Module):
    def __init__(s, b): super().__init__(); s.base = b; s.drop = nn.Dropout(0.1); s.head = nn.Linear(2 * b.config.hidden_size, 18)
    def forward(s, i, m):
        h = s.base(input_ids=i, attention_mask=m).last_hidden_state.float(); mm = m.unsqueeze(-1).float()
        mean = (h * mm).sum(1) / mm.sum(1).clamp(min=1); last = h[torch.arange(h.size(0), device=h.device), (m.sum(1) - 1).clamp(min=0)]
        return s.head(s.drop(torch.cat([mean, last], -1)))
net = Net(base).cuda().eval(); net.head.float()
print(f"load {time.time()-t0:.0f}s, mem {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
sd = torch.load(os.path.join(d, f"{tag}_fold0.pt"), map_location="cpu"); own = net.state_dict()
net.load_state_dict({k: v.to(own[k].dtype) for k, v in sd.items()}, strict=False)
order = np.argsort([len(t) for t in texts]); bad = 0; t1 = time.time()
with torch.no_grad():
    for i in range(0, n, 32):
        idx = order[i:i + 32]
        e = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.float16):
            lg = net(e["input_ids"].cuda(), e["attention_mask"].cuda()).float()
        bad += int(not torch.isfinite(lg).all())
dt = time.time() - t1
print(f"{tag}: one fold model on {n} passages in {dt:.0f}s ({n/dt:.1f}/s), non-finite fp16 batches {bad}, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
