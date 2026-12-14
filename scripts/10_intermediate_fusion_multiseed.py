"""Kaggle GPU kernel: MFAI run 5 - INTERMEDIATE fusion (mid-encoder exchange).

The baseline paper (Saddozai et al. 2025, PeerJ CS e2801) names as future
work: replace the encoders with Transformer-based models such as BERT and
ViT. This run does exactly that, instantiated for Urdu:
  - tweet text and image (OCR) text: XLM-RoBERTa base (multilingual
    BERT-family encoder, covers Urdu), one shared encoder, [CLS] outputs.
  - image: ViT base patch16-224 (google/vit-base-patch16-224), [CLS] output.
Both fusion methods from runs 1-3 are retrained on these encoders:
  baseline_concat   : plain concatenation of the three [CLS] vectors.
  proposed_attngate : cross-modal attention + gated fusion (our method),
                      missing OCR handled by attention mask + zero gate.
Same split as runs 1-3 (seed 42 split: 7,920 train / 880 val / 2,200 test),
same evaluation (test accuracy, macro F1, ROC-AUC, McNemar). Training seed
42. Fine-tuning: AdamW, encoder lr 2e-5, head/fusion lr 5e-4, batch 16,
max 10 epochs, early stop on validation macro F1 (patience 3), AMP.
Question: following the paper's own future-work direction, do transformer
encoders lift accuracy above the paper's 81.5% and runs 1-3 (~80.3%)?
Outputs: results/results_mid.json (incremental), predictions.
"""
import os, sys, glob, time, subprocess
os.environ["MFAI_BASE"] = "/kaggle/working/mfai_mid"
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

# ---- HF libraries (preinstalled on Kaggle; install only if missing)
try:
    import transformers  # noqa
    import sentencepiece  # noqa
except Exception:
    sh("pip install -q transformers sentencepiece")

# ================= transformer training + evaluation =================
import os, re, json, math, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)
from transformers import (AutoTokenizer, AutoImageProcessor, XLMRobertaModel,
                          ViTModel, get_linear_schedule_with_warmup)

RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("cuda available:", torch.cuda.is_available(), flush=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
D = 256
MAXLEN_T, MAXLEN_O = 64, 32
BATCH = 16
TEXT_MODEL = "xlm-roberta-base"
IMG_MODEL = "google/vit-base-patch16-224"

TOK = AutoTokenizer.from_pretrained(TEXT_MODEL)
PROC = AutoImageProcessor.from_pretrained(IMG_MODEL)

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
    y_full = (tr["Label"] == "Hate").astype(int).to_numpy()
    idx_tr, idx_val = train_test_split(np.arange(len(tr)), test_size=880,
                                       stratify=y_full, random_state=SEED)
    def pack(df, img_index, labels, idx=None):
        if idx is None: idx = np.arange(len(df))
        rows = []
        for i in idx:
            o_raw = df["Image_Text"].iloc[i]
            has_ocr = int(isinstance(o_raw, str) and o_raw != "NIL" and len(o_raw.strip()) > 0)
            stem = os.path.splitext(os.path.basename(str(df["Tweet_Id"].iloc[i])))[0]
            rows.append(dict(text=str(df["Text"].iloc[i]),
                             ocr=o_raw if has_ocr else "",
                             has_ocr=has_ocr,
                             img=img_index.get(stem), y=int(labels[i])))
        return rows
    d_train = pack(tr, idx_img_tr, y_full, idx_tr)
    d_val = pack(tr, idx_img_tr, y_full, idx_val)
    y_te = (te["Label"] == "Hate").astype(int).to_numpy()
    d_test = pack(te, idx_img_te, y_te)
    print(f"train {len(d_train)} val {len(d_val)} test {len(d_test)}", flush=True)
    print("OCR present: train %.3f test %.3f" % (
        np.mean([r['has_ocr'] for r in d_train]), np.mean([r['has_ocr'] for r in d_test])), flush=True)
    missing = sum(1 for r in d_train + d_test if r["img"] is None)
    print("missing images:", missing, flush=True)
    return d_train, d_val, d_test

class MM(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        t = TOK(r["text"], max_length=MAXLEN_T, truncation=True)
        o = TOK(r["ocr"], max_length=MAXLEN_O, truncation=True)
        try:
            im = Image.open(r["img"]).convert("RGB") if r["img"] else Image.new("RGB", (224, 224))
        except Exception:
            im = Image.new("RGB", (224, 224))
        px = PROC(images=im, return_tensors="pt")["pixel_values"][0]
        return (t["input_ids"], t["attention_mask"], o["input_ids"], o["attention_mask"],
                px, r["has_ocr"], r["y"])

def collate(batch):
    def pad(seqs, pad_id):
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_id] * (m - len(s)) for s in seqs], dtype=torch.long)
    t_ids = pad([b[0] for b in batch], TOK.pad_token_id)
    t_msk = pad([b[1] for b in batch], 0)
    o_ids = pad([b[2] for b in batch], TOK.pad_token_id)
    o_msk = pad([b[3] for b in batch], 0)
    px = torch.stack([b[4] for b in batch])
    ho = torch.tensor([b[5] for b in batch], dtype=torch.float32)
    y = torch.tensor([b[6] for b in batch], dtype=torch.long)
    return t_ids, t_msk, o_ids, o_msk, px, ho, y

def loader(rows, bs, shuffle=False):
    return DataLoader(MM(rows), batch_size=bs, shuffle=shuffle, collate_fn=collate,
                      num_workers=2, pin_memory=True)

# ---------------------------------------------------------------- models
class EncodersMid(nn.Module):
    """Intermediate fusion by multi-depth feature fusion. Both encoders run
    in full with hidden states exposed; the representations are taken at
    THREE depths (layers 4, 8 and 12 of 12) for every stream, projected to
    the shared 256-d space, and fused from 9 tokens (3 depths x 3 streams).
    A learned depth embedding tells the fusion which depth each token
    came from. OCR tokens at every depth are masked when OCR is missing."""
    DEPTHS = (4, 8, 12)
    def __init__(self):
        super().__init__()
        self.text = XLMRobertaModel.from_pretrained(TEXT_MODEL)
        self.img = ViTModel.from_pretrained(IMG_MODEL)
        self.proj = nn.Linear(768, D)
        self.depth_emb = nn.Parameter(torch.zeros(len(self.DEPTHS), D))
    def forward(self, t_ids, t_msk, o_ids, o_msk, px, ho):
        ht = self.text(input_ids=t_ids, attention_mask=t_msk,
                       output_hidden_states=True).hidden_states
        ho_s = self.text(input_ids=o_ids, attention_mask=o_msk,
                         output_hidden_states=True).hidden_states
        hv = self.img(pixel_values=px, output_hidden_states=True).hidden_states
        toks, pres = [], []
        for di, d in enumerate(self.DEPTHS):
            for stream, h in enumerate((ht, ho_s, hv)):
                tok = self.proj(h[d][:, 0]) + self.depth_emb[di]
                toks.append(tok)
                p = ho if stream == 1 else torch.ones_like(ho)
                pres.append(p)
        return torch.stack(toks, dim=1), torch.stack(pres, dim=1)  # (B, 9, D), (B, 9)

class BaselineConcatMid(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = EncodersMid()
        self.head = nn.Sequential(nn.Linear(D * 9, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, 2))
    def forward(self, t_ids, t_msk, o_ids, o_msk, px, ho):
        toks, pres = self.enc(t_ids, t_msk, o_ids, o_msk, px, ho)
        return self.head(toks.flatten(1)), None, None
    def param_groups(self):
        enc = list(self.enc.text.parameters()) + list(self.enc.img.parameters())
        head = list(self.head.parameters()) + list(self.enc.proj.parameters()) + [self.enc.depth_emb]
        return enc, head

class ProposedAttnGateMid(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = EncodersMid()
        self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.gate = nn.Linear(D, D)
        self.head = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, 2))
    def forward(self, t_ids, t_msk, o_ids, o_msk, px, ho):
        toks, present = self.enc(t_ids, t_msk, o_ids, o_msk, px, ho)
        a, w = self.attn(toks, toks, toks, key_padding_mask=(present < 0.5))
        g = torch.sigmoid(self.gate(toks)) * present.unsqueeze(-1)
        fused = (g * a).sum(1) / g.sum(1).clamp(min=1e-6)
        return self.head(fused), g.mean(-1), w
    def param_groups(self):
        enc = list(self.enc.text.parameters()) + list(self.enc.img.parameters())
        rest = (list(self.attn.parameters()) + list(self.gate.parameters()) +
                list(self.head.parameters()) + list(self.enc.proj.parameters()) +
                [self.enc.depth_emb])
        return enc, rest

# ---------------------------------------------------------------- train/eval
def run_epoch(model, rows, crit, opt=None, sched=None, scaler=None):
    train = opt is not None
    model.train(train)
    tot_loss, ys, ps = 0.0, [], []
    for t_ids, t_msk, o_ids, o_msk, px, ho, y in loader(rows, BATCH, shuffle=train):
        t_ids, t_msk, o_ids, o_msk, px, ho, y = (t_ids.to(DEVICE), t_msk.to(DEVICE),
            o_ids.to(DEVICE), o_msk.to(DEVICE), px.to(DEVICE), ho.to(DEVICE), y.to(DEVICE))
        with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits, _, _ = model(t_ids, t_msk, o_ids, o_msk, px, ho)
            loss = crit(logits, y)
        if train:
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        tot_loss += loss.item() * len(y)
        ps += torch.softmax(logits.float(), 1)[:, 1].detach().cpu().tolist()
        ys += y.cpu().tolist()
    m = metrics(np.array(ys), np.array(ps))
    return tot_loss / len(rows), m

def train_model(name, model, d_train, d_val, epochs=10, patience=3):
    enc_p, head_p = model.param_groups()
    opt = torch.optim.AdamW([dict(params=enc_p, lr=2e-5), dict(params=head_p, lr=5e-4)],
                            weight_decay=0.01)
    steps = epochs * math.ceil(len(d_train) / BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    crit = nn.CrossEntropyLoss()
    hist = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], val_f1=[])
    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        t_ep = time.time()
        tl, tm = run_epoch(model, d_train, crit, opt, sched, scaler)
        vl, vm = run_epoch(model, d_val, crit)
        hist["train_loss"].append(tl); hist["val_loss"].append(vl)
        hist["train_acc"].append(tm["accuracy"]); hist["val_acc"].append(vm["accuracy"])
        hist["val_f1"].append(vm["macro_f1"])
        print(f"[{name}] epoch {ep+1}/{epochs} train_loss {tl:.4f} train_acc {tm['accuracy']:.4f} "
              f"val_loss {vl:.4f} val_acc {vm['accuracy']:.4f} val_macroF1 {vm['macro_f1']:.4f} "
              f"({time.time()-t_ep:.0f}s)", flush=True)
        if vm["macro_f1"] > best_f1:
            best_f1 = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop at epoch {ep+1}, best val macroF1 {best_f1:.4f}", flush=True)
                break
    model.load_state_dict(best_state)
    return hist, best_f1

@torch.no_grad()
def predict(model, rows):
    model.eval()
    ys, probs, gates = [], [], []
    for t_ids, t_msk, o_ids, o_msk, px, ho, y in loader(rows, 32):
        t_ids, t_msk, o_ids, o_msk, px, ho = (t_ids.to(DEVICE), t_msk.to(DEVICE),
            o_ids.to(DEVICE), o_msk.to(DEVICE), px.to(DEVICE), ho.to(DEVICE))
        with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits, g, w = model(t_ids, t_msk, o_ids, o_msk, px, ho)
        probs += torch.softmax(logits.float(), dim=1)[:, 1].tolist()
        ys += y.tolist()
        if g is not None: gates.append(g.cpu().numpy())
    return np.array(ys), np.array(probs), (np.concatenate(gates) if gates else None)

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
    b01 = int(((~ca) & cb).sum())
    b10 = int(((ca) & (~cb)).sum())
    n = b01 + b10
    if n == 0: return dict(b01=b01, b10=b10, chi2=0.0, p=1.0)
    chi2 = (abs(b01 - b10) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2))
    return dict(b01=b01, b10=b10, chi2=float(chi2), p=float(p))

# ---------------------------------------------------------------- main
def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def set_train_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def main():
    t0 = time.time()
    d_train, d_val, d_test = load_all()
    # Seed-42 values below are copied verbatim from run 5 (intermediate fusion):
    # baseline_concat_mid 83.95% acc / 83.94 macro F1 / 0.9152 AUC;
    # proposed_attngate_mid 85.64% / 85.60 / 0.9200. Same split and settings.
    SEED42 = {"baseline_concat_mid": dict(accuracy=0.8395, macro_f1=0.8394, roc_auc=0.9152),
              "proposed_attngate_mid": dict(accuracy=0.8564, macro_f1=0.8560, roc_auc=0.9200)}
    results = {"settings": dict(run="run5_intermediate_multiseed", batch_size=BATCH,
                                text_encoder=TEXT_MODEL, image_encoder=IMG_MODEL,
                                optimizer="AdamW encoder lr 2e-5, head/fusion lr 5e-4, wd 0.01",
                                epochs_max=10, early_stop="val macro F1, patience 3",
                                seed="split fixed at 42; training seeds 1, 7 (seed 42 from run 5)",
                                split="7920 train / 880 val / 2200 test"),
               "paper_reported_urdu": dict(accuracy=0.815, f1_score_table8=0.802,
                   note="Saddozai et al. 2025, Table 8, batch size 32 (best Urdu row)"),
               "seed_42_from_run5": SEED42}
    for seed in [1, 7]:
        set_train_seed(seed)
        print(f"\n########## SEED {seed} ##########", flush=True)
        sres = {}
        preds = {}
        for name, cls in [("baseline_concat_mid", BaselineConcatMid),
                          ("proposed_attngate_mid", ProposedAttnGateMid)]:
            print(f"\n===== seed {seed} {name} =====", flush=True)
            m = cls().to(DEVICE)
            n_params = sum(p.numel() for p in m.parameters())
            hist, best_val_f1 = train_model(f"s{seed}_{name}", m, d_train, d_val)
            y, p, g = predict(m, d_test)
            sres[name] = dict(params=int(n_params), best_val_macro_f1=float(best_val_f1),
                              test=metrics(y, p), history=hist)
            preds[name] = (y, p)
            print(f"SEEDRESULT seed={seed} model={name} acc={sres[name]['test']['accuracy']:.4f} "
                  f"macroF1={sres[name]['test']['macro_f1']:.4f} auc={sres[name]['test']['roc_auc']:.4f}", flush=True)
            np.savez_compressed(os.path.join(RES, f"pred_s{seed}_{name}.npz"), y=y, p=p)
            del m
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        sres["mcnemar_baseline_vs_proposed"] = mcnemar(
            preds["baseline_concat_mid"][0], preds["baseline_concat_mid"][1],
            preds["proposed_attngate_mid"][1])
        results[f"seed_{seed}"] = sres
        save_json(results, os.path.join(RES, "results_mid_multiseed.json"))
    summary = {}
    for name in ["baseline_concat_mid", "proposed_attngate_mid"]:
        accs = [SEED42[name]["accuracy"]] + [results[f"seed_{s}"][name]["test"]["accuracy"] for s in [1, 7]]
        f1s = [SEED42[name]["macro_f1"]] + [results[f"seed_{s}"][name]["test"]["macro_f1"] for s in [1, 7]]
        aucs = [SEED42[name]["roc_auc"]] + [results[f"seed_{s}"][name]["test"]["roc_auc"] for s in [1, 7]]
        summary[name] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                             macro_f1_mean=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)),
                             auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
                             per_seed_acc=accs, per_seed_macro_f1=f1s)
    results["summary_3seed"] = summary
    print("SUMMARY3SEED", json.dumps(summary, indent=2), flush=True)
    results["runtime_seconds"] = time.time() - t0
    save_json(results, os.path.join(RES, "results_mid_multiseed.json"))
    print("MULTISEED MID ALL DONE", time.time() - t0, flush=True)

if __name__ == "__main__":
    main()
