"""Combine the extra public passage sets with the same pins as the 0.701 notebook; report counts and train-prompt overlap."""
import glob, os, sys
import pandas as pd
R = os.path.expanduser("~/ntl/data/extra")
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
sources = [("ntl_extra_passages_claude.csv", "model", None), ("gen_passages.csv", "model", None),
           ("ntl_generations.csv", "label", "finish_reason"), ("ntl_proxy_generations.csv", "label", None),
           ("passages_clean.csv", "model", None)]
pins = {"ntl_generations.csv": lambda d: d["batch"].astype(str).isin({"b001", "b001g", "b003", "b003a", "d1028", "d1029", "d1030", "pilot", "pilot2", "pilot3", "pilotpro"}),
        "gen_passages.csv": lambda d: d["batch"].astype(str).isin({f"b{i}" for i in (1, 2, *range(5, 16))} | {f"v2b{i:02d}" for i in range(1, 21)}),
        "passages_clean.csv": lambda d: pd.to_numeric(d["dataset_version_added"], errors="coerce").isin([1, 2, 4, 5])}
parts = []
for name, lab, fin in sources:
    for f in glob.glob(f"{R}/**/{name}", recursive=True):
        d = pd.read_csv(f)
        n0 = len(d)
        if name in pins:
            d = d[pins[name](d)]
        if fin and fin in d:
            d = d[d[fin].eq("stop")]
        d = d.rename(columns={lab: "model"})
        d["src"] = name
        keep = ["prompt_id", "model", "text", "src"] + [c for c in ["prompt", "prompt_text"] if c in d]
        parts.append(d[keep])
        print(f"{name}: {n0} rows -> {len(d)} after pins/finish; columns {list(d.columns)[:12]}")
x = pd.concat(parts, ignore_index=True)
x = x[x.model.isin(LABELS) & x.text.notna()].copy()
x["text"] = x.text.astype(str)
tr = pd.read_csv(os.path.expanduser("~/ntl/data/comp/train.csv"))
key = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
pool = pd.read_parquet(os.path.expanduser("~/ntl/data/pool/ntl_open_pool.parquet"), columns=["text"])
kx = key(x.text)
print("rows", len(x), "| dup within extra", int(kx.duplicated().sum()), "| already in pool", int(kx.isin(set(key(pool.text))).sum()),
      "| identical to train", int(kx.isin(set(key(tr.text))).sum()), "| prompt_id shared with train", int(x.prompt_id.astype(str).isin(set(tr.prompt_id.astype(str))).sum()))
x = x[~kx.duplicated() & ~kx.isin(set(key(pool.text))) & ~kx.isin(set(key(tr.text)))]
x = x[~x.prompt_id.astype(str).isin(set(tr.prompt_id.astype(str)))]
print("kept", len(x)); print(pd.crosstab(x.model, x.src).to_string())
x[["text", "model", "src", "prompt_id"]].to_parquet(os.path.expanduser("~/ntl/data/extra_combined.parquet"), index=False)
