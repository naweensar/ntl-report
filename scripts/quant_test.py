"""Check lib/lora_infer on the MI210: fold-0 model on its held-out rows vs the training-time OOF (fp16 autocast)."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser("~/ntl/lib"))
from lora_infer import build, load_weights, predict
tag, quant, ndev = sys.argv[1], sys.argv[2], int(sys.argv[3])
meta = json.load(open(os.path.expanduser(f"~/ntl/runs/{tag}/{tag}_run.json"))); cfg, L = meta["cfg"], meta["labels"]
tr = pd.read_csv(os.path.expanduser("~/ntl/data/comp/train.csv")); tr["text"] = tr["text"].fillna("").astype(str)
y = tr["model"].map({l: i for i, l in enumerate(L)}).values
rows = np.where(np.array(meta["fold_of"]) == 0)[0]
ref = np.load(os.path.expanduser(f"~/ntl/runs/{tag}/{tag}_oofpart0.npy"))
t0 = time.time()
net, tok = build(cfg["model_dir"], cfg, len(L), quant=quant, devices=["cuda:0"] * ndev)
load_weights(net, os.path.expanduser(f"~/ntl/runs/{tag}/{tag}_fold0.pt"))
torch.cuda.synchronize(); tl = time.time() - t0; wmem = torch.cuda.memory_allocated() / 2**30
torch.cuda.reset_peak_memory_stats(); t1 = time.time()
P, redo = predict(net, tok, list(tr["text"].values[rows]), cfg)
tp = time.time() - t1
ba = lambda p, yy: np.mean([(p[yy == k] == k).mean() for k in np.unique(yy)])
print(f"{tag} quant={quant}: load {tl:.0f}s, weights {wmem:.1f} GiB, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, "
      f"{len(rows)} passages in {tp:.0f}s, redo {redo} | BA {ba(P.argmax(1), y[rows]):.4f} vs training OOF {ba(ref.argmax(1), y[rows]):.4f} | "
      f"argmax agreement {(P.argmax(1) == ref.argmax(1)).mean():.3f}, max |dp| {np.abs(P - ref).max():.3f}")
