"""Name That LLM: two-stage LoRA fine-tuning of Qwen3-Embedding-{4B,8B} on the MI210.
Stage 1: Open Pool (class-balanced, match_weight sampling). Stage 2: 5 prompt-grouped folds on train.csv.
Outputs in OUT: {tag}_run.json, {tag}_oof.npy, {tag}_fold{k}.pt (LoRA + head, fp16), {tag}_stage1.pt,
{tag}_pool_only_probs.npy. Resumable: finished stage 1 / folds are skipped on restart.
"""
import gc, json, math, os, time
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

T0 = time.time()
E = os.environ.get
CFG = dict(
    tag=E("NTL_TAG", "lora4b"), model_dir=E("NTL_MODEL", os.path.expanduser("~/ntl/models/Qwen3-Embedding-4B")),
    model_hint=E("NTL_HINT", "4b"), seed=int(E("NTL_SEED", 0)),
    r=int(E("NTL_R", 16)), alpha=int(E("NTL_ALPHA", 32)), lora_dropout=0.05,
    targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    max_len=int(E("NTL_MAXLEN", 320)), bs=int(E("NTL_BS", 32)), tok_budget=int(E("NTL_TOKBUDGET", 8192)),
    grad_ckpt=int(E("NTL_CKPT", 1)),
    s1_samples=int(E("NTL_S1_MAX", 120000)), s1_minutes=float(E("NTL_S1_MIN", 300)),
    lr_lora=float(E("NTL_LR", 1e-4)), lr_head=1e-3,
    ft_epochs=float(E("NTL_FT_EP", 3)), ft_bs=16, ft_lr_lora=float(E("NTL_FT_LR", 3e-5)), ft_lr_head=2e-4,
    label_smoothing=0.05, folds=E("NTL_FOLDS", "0,1,2,3,4"),
    norm=int(E("NTL_NORM", 0)), mix=float(E("NTL_MIX", 0)), extra=E("NTL_EXTRA", ""),
)
LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
DEV = "cuda"
OUT = E("NTL_OUT", os.path.expanduser(f"~/ntl/runs/{CFG['tag']}"))
os.makedirs(OUT, exist_ok=True)
P = lambda name: os.path.join(OUT, f"{CFG['tag']}_{name}")
torch.manual_seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.backends.cuda.matmul.allow_tf32 = True


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def balanced_accuracy(yt, yp):
    return float(np.mean([(yp[yt == k] == k).mean() for k in np.unique(yt)]))


DATA = os.path.expanduser(E("NTL_DATA", "~/ntl/data/comp"))
train = pd.read_csv(os.path.join(DATA, "train.csv"))
train["text"] = train["text"].fillna("").astype(str)
y = train["model"].map(L2I).values
g = pd.factorize(train["prompt_id"])[0]
pool = pd.read_parquet(os.path.expanduser(E("NTL_POOL", "~/ntl/data/pool/ntl_open_pool.parquet")))
pool = pool[pool["model"].isin(LABELS) & pool["text"].notna()].reset_index(drop=True)
pool["text"] = pool["text"].astype(str)
for xp in [x for x in CFG["extra"].split(",") if x]:      # extra public passage sets: parquet with text, model[, match_weight]
    ex = pd.read_parquet(os.path.expanduser(xp))
    ex = ex[ex["model"].isin(LABELS) & ex["text"].notna()].copy()
    ex["match_weight"] = ex["match_weight"] if "match_weight" in ex else float(E("NTL_EXTRA_W", 1.0))
    ex["gen_reasoning"] = ex["gen_reasoning"] if "gen_reasoning" in ex else "unknown"
    pool = pd.concat([pool, ex[["text", "model", "match_weight", "gen_reasoning"]]], ignore_index=True)
    log(f"extra {xp}: +{len(ex)} rows")
if CFG["norm"]:
    import sys; sys.path.insert(0, os.path.expanduser("~/ntl/lib")); from textnorm import normalize
    pool["text"] = pool["text"].map(normalize)
    train["text"] = train["text"].map(normalize)
_key = pool["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
n0 = len(pool)
pool = pool[~_key.duplicated() & ~_key.isin(set(train["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()))].reset_index(drop=True)
log(f"dedup: pool {n0} -> {len(pool)} (dropped exact duplicates and copies of train.csv passages)")
w = pool["match_weight"].astype(float).clip(lower=1e-3).values
w = np.where((pool["model"] == "kimi-k3") & (pool["gen_reasoning"] == "high"), w * 3.0, w)
pool_y = pool["model"].map(L2I).values
log(f"train {train.shape} | pool {pool.shape} | out {OUT} | cfg {CFG}")

from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model

tok = AutoTokenizer.from_pretrained(CFG["model_dir"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"


class Net(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(2 * base.config.hidden_size, K)

    def forward(self, input_ids, attention_mask):
        h = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        last = h[torch.arange(h.size(0), device=h.device), (attention_mask.sum(1) - 1).clamp(min=0)]
        return self.head(self.drop(torch.cat([mean, last], -1)))


base = AutoModel.from_pretrained(CFG["model_dir"], dtype=torch.bfloat16)
if CFG["grad_ckpt"]:
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
base = get_peft_model(base, LoraConfig(r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=CFG["lora_dropout"],
                                       target_modules=CFG["targets"], bias="none"))
net = Net(base).to(DEV)
net.head.float()
TRAINABLE = [n for n, p in net.named_parameters() if p.requires_grad]
log(f"trainable {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.1f}M of "
    f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f}M; lora dtype "
    f"{next(p.dtype for n, p in net.named_parameters() if 'lora_A' in n)}")


def get_state(half=False):
    sd = net.state_dict()
    return {n: (sd[n].detach().cpu().half() if half else sd[n].detach().cpu().clone()) for n in TRAINABLE}


def set_state(sd):
    res = net.load_state_dict({n: v.float() for n, v in sd.items()}, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:3]


def encode(texts):
    enc = tok(list(texts), padding=True, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
    return enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)


@torch.no_grad()
def predict_proba(texts, bs=64):
    """fp16 autocast, as on Kaggle T4; non-finite batches are redone in bf16 and counted."""
    net.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), K), dtype=np.float32)
    redo = 0
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        ids, mask = encode([texts[j] for j in idx])
        with torch.autocast("cuda", dtype=torch.float16):
            lg = net(ids, mask).float()
        if not torch.isfinite(lg).all():
            redo += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(ids, mask).float()
        out[idx] = torch.softmax(torch.nan_to_num(lg), -1).cpu().numpy()
    if redo:
        log(f"predict: {redo} batches non-finite in fp16, redone in bf16")
    return out


SAVE_EVERY = int(E("NTL_SAVE_EVERY", 1800))
OOMS = 0


def fit(sample_fn, n_samples, bs, lr_lora, lr_head, minutes=None, desc="", ckpt=None):
    net.train()
    head = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("head")]
    body = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr_lora}, {"params": head, "lr": lr_head}], weight_decay=0.01)
    base_lrs = [lr_lora, lr_head]
    t_start, seen, step, skipped, retried, run_loss = time.time(), 0, 0, 0, 0, None
    t_save = time.time()
    if ckpt and os.path.exists(ckpt):                         # resume a long stage after a crash
        c = torch.load(ckpt, weights_only=False)
        set_state(c["state"])
        opt.load_state_dict(c["opt"])
        seen, step, skipped, retried, run_loss = c["seen"], c["step"], c["skipped"], c["retried"], c["run_loss"]
        t_start -= c["elapsed"]
        if "rng" in c:
            rng.bit_generator.state = c["rng"]
            np.random.set_state(c["np_rng"])
            torch.set_rng_state(c["torch_rng"])
            torch.cuda.set_rng_state(c["cuda_rng"])
        else:                                                 # old checkpoint: at least do not replay the stream
            rng.bit_generator.advance(10**9 + seen) if hasattr(rng.bit_generator, "advance") else None
            np.random.seed(CFG["seed"] + seen)
            log(f"{desc}: old checkpoint without RNG state; reseeded")
        log(f"{desc}: resumed from checkpoint at {seen} samples, step {step}")
    while True:
        texts, labels = sample_fn(bs * 64)
        est = np.array([len(x) for x in tok(list(texts), truncation=True, max_length=CFG["max_len"])["input_ids"]])
        order = np.argsort(est)
        chunks, cur = [], []
        for j in order:
            if cur and (len(cur) >= bs or (len(cur) + 1) * est[j] > CFG["tok_budget"]):
                chunks.append(np.array(cur))
                cur = []
            cur.append(j)
        chunks.append(np.array(cur))
        np.random.shuffle(chunks)
        for idx in chunks:
            prog = seen / n_samples
            if minutes:
                prog = max(prog, (time.time() - t_start) / (minutes * 60))
            if prog >= 1:
                log(f"{desc} done: {seen} samples, {step} steps, {skipped} skipped, {retried} fp32 retries, "
                    f"loss {(run_loss or 0):.4f}, {(time.time() - t_start) / 60:.1f} min")
                return
            scale = min(1.0, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * prog))
            for gp, lr in zip(opt.param_groups, base_lrs):
                gp["lr"] = lr * scale
            ids, mask = encode([texts[j] for j in idx])
            yb = torch.as_tensor(np.asarray(labels)[idx], device=DEV)
            opt.zero_grad(set_to_none=True)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(ids, mask)
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=CFG["label_smoothing"])
                if not torch.isfinite(loss):                  # retry this batch in fp32 once, log it
                    retried += 1
                    logits = net(ids, mask)
                    loss = F.cross_entropy(logits.float(), yb, label_smoothing=CFG["label_smoothing"])
                if torch.isfinite(loss):
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(body + head, 1.0)
                    if torch.isfinite(gn):
                        opt.step()
                    else:
                        skipped += 1
                    run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
                else:
                    skipped += 1
            except torch.OutOfMemoryError:
                oom = True
            else:
                oom = False
            if oom:                                           # outside the except so the traceback's tensors are freed
                global OOMS
                OOMS += 1
                logits = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += 1
                log(f"{desc}: OOM on a batch of {len(idx)} x {ids.shape[1]} tokens, skipped ({OOMS} so far)")
            if step % 500 == 499:                             # return fragmented cache blocks
                torch.cuda.empty_cache()
            seen += len(idx)
            step += 1
            if ckpt and time.time() - t_save > SAVE_EVERY:
                torch.save(dict(state=get_state(), opt=opt.state_dict(), seen=seen, step=step, skipped=skipped,
                                retried=retried, run_loss=run_loss, elapsed=time.time() - t_start,
                                rng=rng.bit_generator.state, np_rng=np.random.get_state(),
                                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)
                t_save = time.time()
            if step % int(E("NTL_LOGEVERY", 200)) == 0:
                log(f"{desc} step {step}: {seen} samples, {skipped} skipped, {retried} retried, loss {(run_loss or float('nan')):.4f}, "
                    f"{seen / (time.time() - t_start):.1f} samples/s, progress {prog:.3f}, "
                    f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G, reserved {torch.cuda.memory_reserved() / 2**30:.1f}G")


# ## Stage 1: Open Pool
rng = np.random.default_rng(CFG["seed"])
by_label = [np.where(pool_y == k)[0] for k in range(K)]
probs = [w[ix] / w[ix].sum() for ix in by_label]
pool_texts = pool["text"].values


def pool_sampler(n):
    per = max(1, n // K)
    idx = np.concatenate([rng.choice(by_label[k], size=per, p=probs[k]) for k in range(K)])
    return list(pool_texts[idx]), pool_y[idx]


def mixed(train_sampler):
    """stage 2 batches: train.csv passages plus CFG['mix'] pool passages per train passage."""
    if not CFG["mix"]:
        return train_sampler
    def f(n):
        nt = max(1, int(round(n / (1 + CFG["mix"]))))
        t1, y1 = train_sampler(nt)
        t2, y2 = pool_sampler(n - nt)
        return list(t1) + list(t2), np.concatenate([np.asarray(y1), np.asarray(y2)])
    return f


if os.path.exists(P("stage1.pt")):
    stage1_state = torch.load(P("stage1.pt"))
    set_state(stage1_state)
    if os.path.exists(P("pool_only_probs.npy")):
        P_pool = np.load(P("pool_only_probs.npy"))
    else:                                                     # killed between saving stage 1 and its predictions
        P_pool = predict_proba(list(train["text"]))
        np.save(P("pool_only_probs.npy"), P_pool)
    log("stage 1 loaded from disk")
else:
    fit(pool_sampler, CFG["s1_samples"], CFG["bs"], CFG["lr_lora"], CFG["lr_head"], minutes=CFG["s1_minutes"],
        desc="stage1", ckpt=P("stage1_ckpt.pt"))
    stage1_state = get_state()
    torch.save(stage1_state, P("stage1.pt"))
    P_pool = predict_proba(list(train["text"]))
    np.save(P("pool_only_probs.npy"), P_pool)
ba_pool = balanced_accuracy(y, P_pool.argmax(1))
log(f"STAGE1 pool-only model on train.csv: balanced accuracy {ba_pool:.4f}")

# ## Stage 2: 5 prompt-grouped folds (same GroupKFold split as runs A-H)
folds = list(GroupKFold(5).split(train, y, g))
if CFG["folds"] == "full":                                   # one all-data model for test-time inference
    if not os.path.exists(P("full.pt")):
        set_state(stage1_state)
        frng = np.random.default_rng(999)
        allix = np.arange(len(train))
        def full_sampler(n):
            idx = frng.choice(allix, size=min(n, len(allix)), replace=False)
            return list(train["text"].values[idx]), y[idx]
        fit(mixed(full_sampler), int(CFG["ft_epochs"] * len(train) * (1 + CFG["mix"])), CFG["ft_bs"],
            CFG["ft_lr_lora"], CFG["ft_lr_head"], desc="full")
        torch.save(get_state(half=True), P("full.pt"))
        log("saved all-data model", P("full.pt"))
    raise SystemExit(0)
fold_of = np.zeros(len(train), dtype=int)
tr_texts = train["text"].values
for k, (tr, va) in enumerate(folds):
    fold_of[va] = k
    if str(k) not in CFG["folds"].split(",") or os.path.exists(P(f"oofpart{k}.npy")):
        continue
    set_state(stage1_state)
    frng = np.random.default_rng(100 + k)

    def train_sampler(n, tr=tr, frng=frng):
        idx = frng.choice(tr, size=min(n, len(tr)), replace=False)
        return list(tr_texts[idx]), y[idx]

    fit(mixed(train_sampler), int(CFG["ft_epochs"] * len(tr) * (1 + CFG["mix"])), CFG["ft_bs"], CFG["ft_lr_lora"], CFG["ft_lr_head"],
        desc=f"fold{k}")
    pv = predict_proba(list(tr_texts[va]))
    log(f"fold {k}: balanced accuracy {balanced_accuracy(y[va], pv.argmax(1)):.4f} "
        f"(pool-only on same rows: {balanced_accuracy(y[va], P_pool[va].argmax(1)):.4f})")
    torch.save(get_state(half=True), P(f"fold{k}.pt"))
    np.save(P(f"oofpart{k}.npy"), pv)
    gc.collect()
    torch.cuda.empty_cache()

done = [k for k in range(5) if os.path.exists(P(f"oofpart{k}.npy"))]
if len(done) < 5:
    log(f"folds done: {done}; not writing run.json yet")
    raise SystemExit(0)
oof = np.zeros((len(train), K), dtype=np.float32)
for k, (tr, va) in enumerate(folds):
    oof[va] = np.load(P(f"oofpart{k}.npy"))
ba_oof = balanced_accuracy(y, oof.argmax(1))
log(f"OOF balanced accuracy after fine-tuning: {ba_oof:.4f} (pool-only: {ba_pool:.4f})")
np.save(P("oof.npy"), oof)
cm = np.zeros((K, K), dtype=int)
np.add.at(cm, (y, oof.argmax(1)), 1)
print("OOF per-model recall:", json.dumps({LABELS[k]: round(float(cm[k, k] / cm[k].sum()), 3) for k in range(K)}))
meta = dict(cfg=CFG, model_dir=CFG["model_dir"], labels=LABELS, kind="lora", trainable=TRAINABLE,
            ba_pool_only=ba_pool, ba_oof=ba_oof, fold_of=fold_of.tolist(), train_ids=train["id"].tolist(),
            minutes=(time.time() - T0) / 60)
json.dump(meta, open(P("run.json"), "w"))
log("saved", sorted(f for f in os.listdir(OUT) if f.startswith(CFG["tag"])))
