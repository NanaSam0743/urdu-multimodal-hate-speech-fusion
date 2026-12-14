"""Kaggle GPU kernel: MFAI improvement run - END-TO-END training (run 2).

Same MMHS11K data, same split, same two fusion models as run 1
(baseline_concat vs proposed_attngate), with two changes that follow the
base paper's own recipe (Saddozai et al. 2025, PeerJ CS e2801, Tables 7-8):
  1. EfficientNetB1 is trained END-TO-END (run 1 used frozen features).
  2. Batch size 32 (the paper's best Urdu setting: 81.5% accuracy).

Everything else matches run 1 (Adam lr 1e-3, wd 1e-4, up to 30 epochs,
early stop on validation macro F1 patience 6, seed 42), so between the two
fusion models the ONLY difference is still the fusion mathematics.
Question: with the paper's training recipe, does attention + gated fusion
beat the paper's reported 81.5% Urdu accuracy?
Outputs: results/results_e2e.json (written incrementally), histories,
predictions, figures, model checkpoints.
"""
import os, sys, glob, time, subprocess
os.environ["MFAI_BASE"] = "/kaggle/working/mfai_e2e"
BASE = os.environ["MFAI_BASE"]
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

def sh(cmd):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    assert r.returncode == 0, cmd

# ---- download dataset (Figshare, CC BY 4.0, doi 10.6084/m9.figshare.27310764.v3)
FILES = {"train.xlsx": 50016855, "test.xlsx": 50016858,
         "test_images.rar": 50016873, "train_images.rar": 50016867}
for name, fid in FILES.items():
    dst = os.path.join(DATA, name)
    if not os.path.exists(dst):
        sh(f"curl -sL -o {dst} https://ndownloader.figshare.com/files/{fid}")
    print(name, os.path.getsize(dst), flush=True)

# ---- 7zip standalone (the archives are RAR5)
os.makedirs("/kaggle/working/tools", exist_ok=True)
if not os.path.exists("/kaggle/working/tools/7zz"):
    sh("cd /kaggle/working/tools && curl -sL -o 7z.tar.xz https://www.7-zip.org/a/7z2501-linux-x64.tar.xz && tar xf 7z.tar.xz")
for rar, out in [("test_images.rar", "test_images"), ("train_images.rar", "train_images")]:
    if not os.path.exists(os.path.join(DATA, out)):
        sh(f"/kaggle/working/tools/7zz x -y {os.path.join(DATA, rar)} -o{os.path.join(DATA, out)} > /dev/null")
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(DATA, out)))
    print(out, "files:", n, flush=True)
print("DATA READY", flush=True)

# ================= end-to-end training + evaluation =================
import os, re, json, math, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from PIL import Image
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("MFAI_BASE", "/kaggle/working/mfai_ms")
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("cuda available:", torch.cuda.is_available(), flush=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
D = 256            # common modality space
MAXLEN_T, MAXLEN_O = 48, 24
BATCH = 32         # paper's best Urdu batch size (Table 8)
IMG_WEIGHTS = EfficientNet_B1_Weights.IMAGENET1K_V2
IMG_TRANSFORM = IMG_WEIGHTS.transforms()

# ---------------------------------------------------------------- tokenising
TOKEN_RE = re.compile(r"[^\s]+")

def tokens(s):
    if not isinstance(s, str):
        return []
    return TOKEN_RE.findall(s)

def build_vocab(series_list, max_vocab=15000, min_freq=2):
    from collections import Counter
    c = Counter()
    for s in series_list:
        c.update(tokens(s))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, f in c.most_common(max_vocab):
        if f >= min_freq:
            vocab[w] = len(vocab)
    return vocab

def encode(s, vocab, maxlen):
    ids = [vocab.get(w, 1) for w in tokens(s)][:maxlen]
    return ids + [0] * (maxlen - len(ids)), max(len(ids), 0)

# ---------------------------------------------------------------- data
def build_image_index(folder):
    idx = {}
    for path in glob.glob(os.path.join(folder, "**", "*.*"), recursive=True):
        idx[os.path.splitext(os.path.basename(path))[0]] = path
    return idx

def load_all():
    tr = pd.read_excel(os.path.join(DATA, "train.xlsx"))
    te = pd.read_excel(os.path.join(DATA, "test.xlsx"))
    idx_img_tr = build_image_index(os.path.join(DATA, "train_images"))
    idx_img_te = build_image_index(os.path.join(DATA, "test_images"))
    ytr_full = (tr["Label"] == "Hate").astype(int).to_numpy()
    idx_tr, idx_val = train_test_split(np.arange(len(tr)), test_size=880,
                                       stratify=ytr_full, random_state=SEED)
    vocab_t = build_vocab(list(tr["Text"]))
    vocab_o = build_vocab([s for s in tr["Image_Text"] if isinstance(s, str) and s != "NIL"])
    print(f"vocab text {len(vocab_t)}, vocab ocr {len(vocab_o)}", flush=True)
    def pack(df, img_index, labels, idx=None):
        if idx is None: idx = np.arange(len(df))
        rows = []
        for i in idx:
            t_ids, _ = encode(df["Text"].iloc[i], vocab_t, MAXLEN_T)
            o_raw = df["Image_Text"].iloc[i]
            has_ocr = int(isinstance(o_raw, str) and o_raw != "NIL" and len(o_raw.strip()) > 0)
            o_ids, _ = encode(o_raw if has_ocr else "", vocab_o, MAXLEN_O)
            path = img_index.get(str(df["Tweet_Id"].iloc[i]))
            rows.append(dict(t=t_ids, o=o_ids, has_ocr=has_ocr,
                             img_path=path, has_img=int(path is not None),
                             y=int(labels[i])))
        return rows
    d_train = pack(tr, idx_img_tr, ytr_full, idx_tr)
    d_val   = pack(tr, idx_img_tr, ytr_full, idx_val)
    d_test  = pack(te, idx_img_te, (te["Label"] == "Hate").astype(int).to_numpy())
    print(f"train {len(d_train)} val {len(d_val)} test {len(d_test)}", flush=True)
    print(f"image present: train {np.mean([r['has_img'] for r in d_train]):.3f} "
          f"test {np.mean([r['has_img'] for r in d_test]):.3f}", flush=True)
    print(f"OCR present: train {np.mean([r['has_ocr'] for r in d_train]):.3f} "
          f"test {np.mean([r['has_ocr'] for r in d_test]):.3f}", flush=True)
    return d_train, d_val, d_test, len(vocab_t), len(vocab_o)

class DS(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        p = r["img_path"]
        img = None
        if p is not None:
            try:
                img = IMG_TRANSFORM(Image.open(p).convert("RGB"))
            except Exception:
                img = None
        if img is None:
            img = torch.zeros(3, 240, 240)
        return (torch.tensor(r["t"]), torch.tensor(r["o"]), img,
                torch.tensor(r["has_ocr"]), torch.tensor(r["has_img"]),
                torch.tensor(r["y"]))

def loader(rows, shuffle=False, bs=BATCH):
    return DataLoader(DS(rows), batch_size=bs, shuffle=shuffle,
                      num_workers=4, pin_memory=True)

# ---------------------------------------------------------------- encoders
class TextEncoder(nn.Module):
    def __init__(self, vocab, emb, hidden, out=D):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Linear(2 * hidden, out), nn.ReLU())
    def forward(self, x):
        e = self.emb(x)
        _, (h, _) = self.lstm(e)
        return self.proj(torch.cat([h[0], h[1]], dim=1))  # (B, D)

class ImgEncoder(nn.Module):
    """EfficientNetB1 trained end-to-end (change vs run 1: not frozen).
    Gradient checkpointing per feature block keeps batch-32 training at
    240x240 inside a 16 GB GPU."""
    def __init__(self):
        super().__init__()
        bb = efficientnet_b1(weights=IMG_WEIGHTS)
        self.blocks = bb.features              # Sequential of 9 stages
        self.pool = nn.Sequential(bb.avgpool, nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(1280, D), nn.ReLU())
    def forward(self, x):
        if self.training and x.is_cuda:
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False)
        else:
            x = self.blocks(x)
        return self.proj(self.pool(x))

class Encoders(nn.Module):
    def __init__(self, vt, vo):
        super().__init__()
        self.text = TextEncoder(vt, 128, 128)
        self.ocr = TextEncoder(vo, 96, 64)
        self.img = ImgEncoder()
    def forward(self, t, o, img):
        return self.text(t), self.ocr(o), self.img(img)

# ---------------------------------------------------------------- models
class BaselineConcat(nn.Module):
    """Paper's fusion: concatenate the three branches, dense + dropout."""
    def __init__(self, vt, vo):
        super().__init__()
        self.enc = Encoders(vt, vo)
        self.head = nn.Sequential(
            nn.Linear(3 * D, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2))
    def forward(self, t, o, img, has_ocr, has_img):
        a, b, c = self.enc(t, o, img)
        return self.head(torch.cat([a, b, c], dim=1)), None, None

class ProposedAttentionGate(nn.Module):
    """Cross-modal attention + sigmoid gated fusion (proposed)."""
    def __init__(self, vt, vo):
        super().__init__()
        self.enc = Encoders(vt, vo)
        self.attn = nn.MultiheadAttention(D, num_heads=4, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(D)
        self.gate = nn.Linear(3 * D, 3 * D)
        self.norm2 = nn.LayerNorm(D)
        self.head = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, 2))
    def forward(self, t, o, img, has_ocr, has_img):
        a, b, c = self.enc(t, o, img)
        X = torch.stack([a, b, c], dim=1)                    # (B, 3, D) modality tokens
        missing = torch.stack([torch.zeros_like(has_ocr), 1 - has_ocr, 1 - has_img], dim=1).bool()
        A, W = self.attn(X, X, X, key_padding_mask=missing, need_weights=True,
                         average_attn_weights=True)
        X = self.norm1(X + A)                                # residual attention block
        G = torch.sigmoid(self.gate(torch.cat([a, b, c], dim=1))).view(-1, 3, D)
        G = G * (~missing).unsqueeze(-1).float()             # a missing modality gets gate 0
        z = self.norm2((G * X).sum(dim=1))
        return self.head(z), G.mean(dim=2), W                # logits, scalar gates (B,3), attn (B,3,3)

# ---------------------------------------------------------------- training
def run_epoch(model, dl, opt=None, crit=None, scaler=None):
    train = opt is not None
    model.train(train)
    tot, loss_sum, ys, ps = 0, 0.0, [], []
    for t, o, img, ho, hi, y in dl:
        t, o, img, ho, hi, y = (t.to(DEVICE), o.to(DEVICE), img.to(DEVICE),
                                ho.to(DEVICE), hi.to(DEVICE), y.to(DEVICE))
        with torch.set_grad_enabled(train):
            with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits, _, _ = model(t, o, img, ho, hi)
                loss = crit(logits, y)
            if train:
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        loss_sum += loss.item() * len(y); tot += len(y)
        ys += y.tolist(); ps += logits.argmax(1).tolist()
    return loss_sum / tot, accuracy_score(ys, ps)

def train_model(name, model, d_train, d_val, epochs=30, patience=6):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_f1, best_state, bad = -1, None, 0
    dl_tr, dl_val = loader(d_train, shuffle=True), loader(d_val)
    for ep in range(epochs):
        t_ep = time.time()
        tl, ta = run_epoch(model, dl_tr, opt, crit, scaler)
        vl, va = run_epoch(model, dl_val, None, crit)
        model.eval(); ys, ps = [], []
        with torch.no_grad():
            for t, o, img, ho, hi, y in dl_val:
                t, o, img, ho, hi = (t.to(DEVICE), o.to(DEVICE), img.to(DEVICE),
                                     ho.to(DEVICE), hi.to(DEVICE))
                with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits, _, _ = model(t, o, img, ho, hi)
                ys += y.tolist(); ps += logits.argmax(1).tolist()
        _, _, f1, _ = precision_recall_fscore_support(ys, ps, average="macro", zero_division=0)
        sched.step(vl)
        hist["train_loss"].append(tl); hist["train_acc"].append(ta)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        print(f"[{name}] epoch {ep+1}/{epochs} train_loss {tl:.4f} train_acc {ta:.4f} "
              f"val_loss {vl:.4f} val_acc {va:.4f} val_macroF1 {f1:.4f} "
              f"({time.time()-t_ep:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop at epoch {ep+1}, best val macroF1 {best_f1:.4f}", flush=True)
                break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(RES, f"model_{name}.pt"))
    return hist, best_f1

@torch.no_grad()
def predict(model, rows):
    model.eval()
    ys, probs, gates, attns = [], [], [], []
    for t, o, img, ho, hi, y in loader(rows, bs=64):
        t, o, img, ho, hi = (t.to(DEVICE), o.to(DEVICE), img.to(DEVICE),
                             ho.to(DEVICE), hi.to(DEVICE))
        with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits, g, w = model(t, o, img, ho, hi)
        probs += torch.softmax(logits.float(), dim=1)[:, 1].tolist()
        ys += y.tolist()
        if g is not None: gates.append(g.cpu().numpy())
        if w is not None: attns.append(w.cpu().numpy())
    return (np.array(ys), np.array(probs),
            np.concatenate(gates) if gates else None,
            np.concatenate(attns) if attns else None)

def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    acc = accuracy_score(y, pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    prm, rcm, f1m, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=float(acc), precision_hate=float(pr), recall_hate=float(rc),
                f1_hate=float(f1), macro_f1=float(f1m), roc_auc=float(roc_auc_score(y, p)),
                confusion=confusion_matrix(y, pred).tolist())

def mcnemar(y, pa, pb):
    a = (pa >= 0.5).astype(int); b = (pb >= 0.5).astype(int)
    ca, cb = a == y, b == y
    b01 = int(((~ca) & cb).sum())   # baseline wrong, proposed right
    b10 = int(((ca) & (~cb)).sum()) # baseline right, proposed wrong
    n = b01 + b10
    if n == 0: return dict(b01=b01, b10=b10, chi2=0.0, p=1.0)
    chi2 = (abs(b01 - b10) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2))  # chi2 with 1 dof survival
    return dict(b01=b01, b10=b10, chi2=float(chi2), p=float(p))

# ---------------------------------------------------------------- main
def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def set_train_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def main():
    t0 = time.time()
    d_train, d_val, d_test, vt, vo = load_all()
    results = {"settings": dict(run="run3_multiseed_end_to_end", batch_size=BATCH,
                                image_encoder="EfficientNetB1 end-to-end (ImageNet init)",
                                optimizer="Adam lr 1e-3, weight_decay 1e-4",
                                epochs_max=30, early_stop="val macro F1, patience 6",
                                seed="split fixed at 42; training seeds 42, 1, 7", split="7920 train / 880 val / 2200 test"),
               "paper_reported_urdu": dict(accuracy=0.815, f1_score_table8=0.802,
                   note="Saddozai et al. 2025, Table 8, batch size 32 (best Urdu row)")}
    models = [("baseline_concat", BaselineConcat), ("proposed_attngate", ProposedAttentionGate)]
    for seed in [42, 1, 7]:
        set_train_seed(seed)
        print(f"\n########## SEED {seed} ##########", flush=True)
        sres, histories, preds = {}, {}, {}
        for name, cls in models:
            print(f"\n===== seed {seed} {name} =====", flush=True)
            m = cls(vt, vo).to(DEVICE)
            n_params = sum(p.numel() for p in m.parameters())
            hist, best_val_f1 = train_model(f"s{seed}_{name}", m, d_train, d_val)
            y, p, g, w = predict(m, d_test)
            sres[name] = dict(params=int(n_params), best_val_macro_f1=float(best_val_f1),
                              test=metrics(y, p))
            histories[name] = hist
            preds[name] = (y, p)
            print(f"SEEDRESULT seed={seed} model={name} acc={sres[name]['test']['accuracy']:.4f} macroF1={sres[name]['test']['macro_f1']:.4f} auc={sres[name]['test']['roc_auc']:.4f}", flush=True)
            np.savez_compressed(os.path.join(RES, f"pred_s{seed}_{name}.npz"), y=y, p=p)
            del m
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        sres["mcnemar_baseline_vs_proposed"] = mcnemar(
            preds["baseline_concat"][0], preds["baseline_concat"][1], preds["proposed_attngate"][1])
        results[f"seed_{seed}"] = sres
        save_json(results, os.path.join(RES, "results_multiseed.json"))
        if seed == 42:
            make_figures(histories, preds)
    summary = {}
    for name, _ in models:
        accs = [results[f"seed_{s}"][name]["test"]["accuracy"] for s in [42, 1, 7]]
        f1s = [results[f"seed_{s}"][name]["test"]["macro_f1"] for s in [42, 1, 7]]
        aucs = [results[f"seed_{s}"][name]["test"]["roc_auc"] for s in [42, 1, 7]]
        summary[name] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                             macro_f1_mean=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)),
                             auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
                             per_seed_acc=accs, per_seed_macro_f1=f1s)
    results["summary_3seed"] = summary
    print("SUMMARY3SEED", json.dumps(summary, indent=2), flush=True)
    results["runtime_seconds"] = time.time() - t0
    save_json(results, os.path.join(RES, "results_multiseed.json"))
    print(json.dumps(results, indent=2), flush=True)
    print("MULTISEED ALL DONE", time.time() - t0, flush=True)

def make_figures(histories, preds):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, style in [("baseline_concat", "--"), ("proposed_attngate", "-")]:
        h = histories[name]; ep = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(ep, h["train_loss"], style, label=f"{name} train")
        ax[0].plot(ep, h["val_loss"], style, alpha=0.55, label=f"{name} val")
        ax[1].plot(ep, h["train_acc"], style, label=f"{name} train")
        ax[1].plot(ep, h["val_acc"], style, alpha=0.55, label=f"{name} val")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy loss"); ax[0].legend(fontsize=7); ax[0].set_title("Loss")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy"); ax[1].legend(fontsize=7); ax[1].set_title("Accuracy")
    fig.suptitle("End-to-end run: baseline concatenation vs proposed attention + gate")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png"), dpi=160); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for axx, name in zip(ax, ["baseline_concat", "proposed_attngate"]):
        y, p = preds[name]; cm = confusion_matrix(y, (p >= 0.5).astype(int))
        axx.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axx.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        axx.set_xticks([0, 1], ["No-Hate", "Hate"]); axx.set_yticks([0, 1], ["No-Hate", "Hate"])
        axx.set_xlabel("Predicted"); axx.set_ylabel("True"); axx.set_title(name)
    fig.suptitle("Confusion matrices on MMHS11K test (2,200), end-to-end run")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion_matrices.png"), dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} AUC {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate"); ax.legend(fontsize=8); ax.set_title("ROC curves, MMHS11K test (end-to-end)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "roc_curves.png"), dpi=160); plt.close(fig)
    extra_path = os.path.join(RES, "proposed_extra.npz")
    if os.path.exists(extra_path):
        extra = np.load(extra_path, allow_pickle=True)
        G, W, has_ocr = extra["gates"], extra["attn"], extra["has_ocr"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        labels = ["Tweet text", "Image text (OCR)", "Image"]
        ax[0].bar(labels, G.mean(0), color=["#4c72b0", "#dd8452", "#55a868"])
        ax[0].set_ylabel("Mean gate value"); ax[0].set_title("Average learned gates (all test samples)")
        grp = [G[has_ocr == 1][:, 1].mean(), G[has_ocr == 0][:, 1].mean(),
               G[has_ocr == 1][:, 0].mean(), G[has_ocr == 0][:, 0].mean()]
        ax[1].bar(["OCR gate\nOCR present", "OCR gate\nOCR absent", "Text gate\nOCR present", "Text gate\nOCR absent"],
                  grp, color=["#dd8452", "#c4c4c4", "#4c72b0", "#9db6d8"])
        ax[1].set_ylabel("Mean gate value"); ax[1].set_title("Gate behaviour when image text is missing")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "gate_analysis.png"), dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(W.mean(0), cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{W.mean(0)[i, j]:.2f}", ha="center", va="center", color="white")
        ax.set_xlabel("Attended modality (key)"); ax.set_ylabel("Query modality")
        ax.set_title("Mean cross-modal attention weights"); fig.colorbar(im)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "attention_weights.png"), dpi=160); plt.close(fig)

if __name__ == "__main__":
    main()
