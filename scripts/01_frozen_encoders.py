"""Kaggle GPU kernel: MFAI project, MMHS11K baseline vs proposed fusion.
Downloads the public MMHS11K dataset from Figshare, extracts it, precomputes
frozen EfficientNetB1 image features on GPU, then trains and evaluates all
models (code in the second half of this file, identical to train_models.py
except tensors are moved to the GPU).
"""
import os, sys, glob, time, subprocess
os.environ["MFAI_BASE"] = "/kaggle/working/mfai"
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

# ---- frozen EfficientNetB1 features on GPU
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("feature device:", DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

def build_image_index(folder):
    idx = {}
    for path in glob.glob(os.path.join(folder, "**", "*.*"), recursive=True):
        idx[os.path.splitext(os.path.basename(path))[0]] = path
    return idx

class ImageDS(Dataset):
    def __init__(self, paths, transform): self.paths, self.transform = paths, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        if p is None: return torch.zeros(3, 240, 240), 0
        try:
            return self.transform(Image.open(p).convert("RGB")), 1
        except Exception:
            return torch.zeros(3, 240, 240), 0

weights = EfficientNet_B1_Weights.IMAGENET1K_V2
backbone = efficientnet_b1(weights=weights)
model_img = torch.nn.Sequential(backbone.features, backbone.avgpool, torch.nn.Flatten()).to(DEV).eval()
transform = weights.transforms()
for split, xlsx, folder in [("train", "train.xlsx", "train_images"), ("test", "test.xlsx", "test_images")]:
    out = os.path.join(BASE, f"imgfeat_{split}.npz")
    if os.path.exists(out): print("exists", out); continue
    df = pd.read_excel(os.path.join(DATA, xlsx))
    idx = build_image_index(os.path.join(DATA, folder))
    paths = [idx.get(t) for t in df["Tweet_Id"].astype(str)]
    dl = DataLoader(ImageDS(paths, transform), batch_size=256, shuffle=False, num_workers=2)
    feats, present = [], []
    with torch.inference_mode():
        for x, ok in dl:
            feats.append(model_img(x.to(DEV)).cpu().numpy()); present.append(ok.numpy())
    F = np.concatenate(feats).astype(np.float32); P = np.concatenate(present).astype(np.int8)
    print(split, "features", F.shape, "unreadable", int((P == 0).sum()), flush=True)
    np.savez_compressed(out, feats=F, present=P,
                        labels=(df["Label"] == "Hate").astype(int).to_numpy(),
                        tweet_ids=df["Tweet_Id"].astype(str).to_numpy().astype("U32"))
print("FEATURES DONE", flush=True)

# ================= training + evaluation (train_core) =================
"""Baseline vs Proposed fusion on MMHS11K (Urdu setting of Saddozai et al. 2025).

Baseline (paper): BiLSTM(tweet text) + BiLSTM(image text) + EfficientNetB1(image),
each projected, CONCATENATED, then dense layers with dropout.

Proposed (our mathematical novelty): the three modality vectors become tokens
in a common 256-d space, then
  1) multi-head cross-modal attention  A = softmax(QK^T / sqrt(d_k)) V
     (with a padding mask so a missing OCR token is never attended to), and
  2) element-wise gated fusion  g = sigmoid(W_g [t;o;v]),  z = sum_i g_i * A_i
so every sample learns how much each modality may contribute. 72.7% of the
tweets have no image text ('NIL'), which plain concatenation cannot express.

Everything else is identical for both models: same encoders, same frozen
EfficientNetB1 image features, same split, optimiser, loss and seed, so the
only difference measured is the fusion mathematics.
Outputs: results/results.json, histories, predictions, figures.
"""
import os, re, json, math, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("MFAI_BASE", "/kaggle/working/mfai")
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("cuda available:", torch.cuda.is_available())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D = 256            # common modality space
MAXLEN_T, MAXLEN_O = 48, 24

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
def load_all():
    tr = pd.read_excel(os.path.join(DATA, "train.xlsx"))
    te = pd.read_excel(os.path.join(DATA, "test.xlsx"))
    ftr = np.load(os.path.join(BASE, "imgfeat_train.npz"), allow_pickle=True)
    fte = np.load(os.path.join(BASE, "imgfeat_test.npz"), allow_pickle=True)
    assert (ftr["tweet_ids"] == tr["Tweet_Id"].astype(str).to_numpy()).all()
    assert (fte["tweet_ids"] == te["Tweet_Id"].astype(str).to_numpy()).all()
    ytr_full = (tr["Label"] == "Hate").astype(int).to_numpy()
    idx_tr, idx_val = train_test_split(np.arange(len(tr)), test_size=880,
                                       stratify=ytr_full, random_state=SEED)
    vocab_t = build_vocab(list(tr["Text"]))
    vocab_o = build_vocab([s for s in tr["Image_Text"] if isinstance(s, str) and s != "NIL"])
    print(f"vocab text {len(vocab_t)}, vocab ocr {len(vocab_o)}")
    def pack(df, feats, present, labels, idx=None):
        if idx is None: idx = np.arange(len(df))
        rows = []
        for i in idx:
            t_ids, _ = encode(df["Text"].iloc[i], vocab_t, MAXLEN_T)
            o_raw = df["Image_Text"].iloc[i]
            has_ocr = int(isinstance(o_raw, str) and o_raw != "NIL" and len(o_raw.strip()) > 0)
            o_ids, _ = encode(o_raw if has_ocr else "", vocab_o, MAXLEN_O)
            rows.append(dict(t=t_ids, o=o_ids, has_ocr=has_ocr,
                             img=feats[i], has_img=int(present[i]),
                             y=int(labels[i])))
        return rows
    d_train = pack(tr, ftr["feats"], ftr["present"], ytr_full, idx_tr)
    d_val   = pack(tr, ftr["feats"], ftr["present"], ytr_full, idx_val)
    d_test  = pack(te, fte["feats"], fte["present"], (te["Label"] == "Hate").astype(int).to_numpy())
    print(f"train {len(d_train)} val {len(d_val)} test {len(d_test)}")
    print(f"OCR present: train {np.mean([r['has_ocr'] for r in d_train]):.3f} "
          f"test {np.mean([r['has_ocr'] for r in d_test]):.3f}")
    return d_train, d_val, d_test, len(vocab_t), len(vocab_o)

class DS(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return (torch.tensor(r["t"]), torch.tensor(r["o"]),
                torch.tensor(r["img"]), torch.tensor(r["has_ocr"]),
                torch.tensor(r["has_img"]), torch.tensor(r["y"]))

def loader(rows, shuffle=False, bs=64):
    return DataLoader(DS(rows), batch_size=bs, shuffle=shuffle)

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

class Encoders(nn.Module):
    def __init__(self, vt, vo):
        super().__init__()
        self.text = TextEncoder(vt, 128, 128)
        self.ocr = TextEncoder(vo, 96, 64)
        self.img = nn.Sequential(nn.Linear(1280, D), nn.ReLU())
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

class TextOnly(nn.Module):
    def __init__(self, vt, vo):
        super().__init__()
        self.text = TextEncoder(vt, 128, 128)
        self.head = nn.Linear(D, 2)
    def forward(self, t, o, img, has_ocr, has_img):
        return self.head(self.text(t)), None, None

class ImageOnly(nn.Module):
    def __init__(self, vt, vo):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 2))
    def forward(self, t, o, img, has_ocr, has_img):
        return self.net(img), None, None

# ---------------------------------------------------------------- training
def run_epoch(model, dl, opt=None, crit=None):
    train = opt is not None
    model.train(train)
    tot, loss_sum, ys, ps = 0, 0.0, [], []
    for t, o, img, ho, hi, y in dl:
        t, o, img, ho, hi, y = t.to(DEVICE), o.to(DEVICE), img.to(DEVICE), ho.to(DEVICE), hi.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(train):
            logits, _, _ = model(t, o, img, ho, hi)
            loss = crit(logits, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += loss.item() * len(y); tot += len(y)
        ys += y.tolist(); ps += logits.argmax(1).tolist()
    return loss_sum / tot, accuracy_score(ys, ps)

def train_model(name, model, d_train, d_val, epochs=30, patience=6):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_f1, best_state, bad = -1, None, 0
    dl_tr, dl_val = loader(d_train, shuffle=True), loader(d_val)
    for ep in range(epochs):
        tl, ta = run_epoch(model, dl_tr, opt, crit)
        vl, va = run_epoch(model, dl_val, None, crit)
        # val macro F1 for early stopping
        model.eval(); ys, ps = [], []
        with torch.no_grad():
            for t, o, img, ho, hi, y in dl_val:
                t, o, img, ho, hi, y = t.to(DEVICE), o.to(DEVICE), img.to(DEVICE), ho.to(DEVICE), hi.to(DEVICE), y.to(DEVICE)
                logits, _, _ = model(t, o, img, ho, hi)
                ys += y.tolist(); ps += logits.argmax(1).tolist()
        _, _, f1, _ = precision_recall_fscore_support(ys, ps, average="macro", zero_division=0)
        sched.step(vl)
        hist["train_loss"].append(tl); hist["train_acc"].append(ta)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        print(f"[{name}] epoch {ep+1}/{epochs} train_loss {tl:.4f} train_acc {ta:.4f} "
              f"val_loss {vl:.4f} val_acc {va:.4f} val_macroF1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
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
    for t, o, img, ho, hi, y in loader(rows):
        t, o, img, ho, hi = t.to(DEVICE), o.to(DEVICE), img.to(DEVICE), ho.to(DEVICE), hi.to(DEVICE)
        logits, g, w = model(t, o, img, ho, hi)
        probs += torch.softmax(logits, dim=1)[:, 1].tolist()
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
def main():
    t0 = time.time()
    d_train, d_val, d_test, vt, vo = load_all()
    results, histories, preds = {}, {}, {}
    models = [("text_only", TextOnly), ("image_only", ImageOnly),
              ("baseline_concat", BaselineConcat), ("proposed_attngate", ProposedAttentionGate)]
    trained = {}
    for name, cls in models:
        print(f"\n===== {name} =====", flush=True)
        m = cls(vt, vo).to(DEVICE)
        n_params = sum(p.numel() for p in m.parameters())
        hist, best_val_f1 = train_model(name, m, d_train, d_val)
        y, p, g, w = predict(m, d_test)
        results[name] = dict(params=int(n_params), best_val_macro_f1=float(best_val_f1),
                             test=metrics(y, p))
        histories[name] = hist
        preds[name] = (y, p)
        trained[name] = m
        print(name, json.dumps(results[name]["test"], indent=1), flush=True)
        if name == "proposed_attngate":
            np.savez_compressed(os.path.join(RES, "proposed_extra.npz"),
                                gates=g, attn=w, y=y, p=p,
                                has_ocr=np.array([r["has_ocr"] for r in d_test]))
        np.savez_compressed(os.path.join(RES, f"pred_{name}.npz"), y=y, p=p)
    results["mcnemar_baseline_vs_proposed"] = mcnemar(
        preds["baseline_concat"][0], preds["baseline_concat"][1], preds["proposed_attngate"][1])
    results["paper_reported_urdu"] = dict(accuracy=0.815, f1=0.812,
        note="Saddozai et al. 2025, end-to-end trained model; our runs use frozen EfficientNetB1 features")
    results["runtime_seconds"] = time.time() - t0
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(RES, "histories.json"), "w") as f:
        json.dump(histories, f, indent=2)
    make_figures(histories, preds)
    print(json.dumps(results, indent=2))
    print("ALL DONE", time.time() - t0)

def make_figures(histories, preds):
    # training curves: baseline vs proposed
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, style in [("baseline_concat", "--"), ("proposed_attngate", "-")]:
        h = histories[name]; ep = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(ep, h["train_loss"], style, label=f"{name} train")
        ax[0].plot(ep, h["val_loss"], style, alpha=0.55, label=f"{name} val")
        ax[1].plot(ep, h["train_acc"], style, label=f"{name} train")
        ax[1].plot(ep, h["val_acc"], style, alpha=0.55, label=f"{name} val")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy loss"); ax[0].legend(fontsize=7); ax[0].set_title("Loss")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy"); ax[1].legend(fontsize=7); ax[1].set_title("Accuracy")
    fig.suptitle("Training curves: baseline concatenation vs proposed attention + gate")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png"), dpi=160); plt.close(fig)
    # all models curves (loss)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, h in histories.items():
        ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", ms=3, label=name)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss"); ax.legend(fontsize=8)
    ax.set_title("Validation loss, all models"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "val_loss_all.png"), dpi=160); plt.close(fig)
    # confusion matrices
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for axx, name in zip(ax, ["baseline_concat", "proposed_attngate"]):
        y, p = preds[name]; cm = confusion_matrix(y, (p >= 0.5).astype(int))
        im = axx.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axx.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        axx.set_xticks([0, 1], ["No-Hate", "Hate"]); axx.set_yticks([0, 1], ["No-Hate", "Hate"])
        axx.set_xlabel("Predicted"); axx.set_ylabel("True"); axx.set_title(name)
    fig.suptitle("Confusion matrices on MMHS11K test (2,200)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion_matrices.png"), dpi=160); plt.close(fig)
    # ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} AUC {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate"); ax.legend(fontsize=8); ax.set_title("ROC curves, MMHS11K test")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "roc_curves.png"), dpi=160); plt.close(fig)
    # gates + attention from proposed
    extra = np.load(os.path.join(RES, "proposed_extra.npz"), allow_pickle=True)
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
