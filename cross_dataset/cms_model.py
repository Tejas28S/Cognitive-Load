"""
cms_model.py: preprocessing, network and training loop for the Common Montage Space model.

Preprocessing is the served recipe (backend/upload_service.py), so the exported bundle is served by the existing
UploadService with no change: nan_to_num -> per-subject z-score (label-free) -> EEG log1p(clip >= 0) and fNIRS
signed log1p -> EEG RobustScaler / fNIRS StandardScaler fitted on training rows only.

The network is the served dual-stream architecture (backend/model_service.HybridCNNLSTM) with the CMS input sizes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))

from ingestion import common_space as cms                    # noqa: E402
from model_service import HybridCNNLSTM                      # noqa: E402

EEG_COLS = cms.cms_eeg_columns()
FNIRS_COLS = cms.cms_fnirs_columns()
N_EEG, N_FNIRS = len(EEG_COLS), len(FNIRS_COLS)
EPS = 1e-8

MODEL_CFG = {
    "model_type": "hybrid_cnn_lstm", "n_eeg_features": N_EEG, "n_fnirs_features": N_FNIRS,
    "proj_dim": 96, "enc_dim": 48, "n_blocks": 2, "encoder_dropout": 0.5, "fusion_type": "attention",
    "fc_units": [48, 24], "fc_dropout": 0.6, "num_classes": 2, "class_names": ["Low", "High"],
}
TRAIN_CFG = {"lr": 3e-4, "weight_decay": 0.01, "batch_size": 16, "max_epochs": 35, "plateau_patience": 4,
             "plateau_factor": 0.5, "early_stop": 7, "input_noise": 0.05, "val_fraction": 0.2}


# ── Preprocessing (identical maths to UploadService.preprocess) ─────────────

def per_subject_zscore(arr, subjects):
    out = arr.copy()
    for s in np.unique(subjects):
        m = subjects == s
        block = out[m]
        mean = np.nanmean(block, axis=0)
        std = np.nanstd(block, axis=0, ddof=1)
        std = np.nan_to_num(std, nan=EPS, posinf=EPS, neginf=EPS)
        std[std < EPS] = EPS
        out[m] = (block - mean) / std
    return out


def transform_unscaled(df):
    """Rows -> (eeg, fnirs) after nan_to_num, per-subject z-score and the log transforms (no scaler yet)."""
    subj = df["subject_id"].astype(str).to_numpy()
    eeg = np.nan_to_num(df[EEG_COLS].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fn = np.nan_to_num(df[FNIRS_COLS].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    eeg = np.log1p(np.clip(per_subject_zscore(eeg, subj), 0.0, None))
    fn = per_subject_zscore(fn, subj)
    fn = np.sign(fn) * np.log1p(np.abs(fn))
    return eeg.astype(np.float32), fn.astype(np.float32)


class Scalers:
    def __init__(self):
        self.eeg, self.fnirs = RobustScaler(), StandardScaler()

    def fit(self, eeg, fn):
        self.eeg.fit(eeg); self.fnirs.fit(fn); return self

    def transform(self, eeg, fn):
        return np.hstack([self.eeg.transform(eeg), self.fnirs.transform(fn)]).astype(np.float32)

    def to_bundle(self):
        return {"eeg_scaler": self.eeg, "fnirs_scaler": self.fnirs, "n_eeg": N_EEG, "n_fnirs": N_FNIRS}


# ── Network training ────────────────────────────────────────────────────────

def _device():
    want = os.environ.get("CMS_DEVICE", "").lower()
    if want in ("cpu", "cuda"):
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split(x, dev):
    t = torch.as_tensor(x, dtype=torch.float32, device=dev)
    return t[:, :N_EEG], t[:, N_EEG:]


@torch.no_grad()
def predict_proba(model, x, dev=None):
    dev = dev or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(x), 1024):
        e, f = _split(x[i:i + 1024], dev)
        out.append(torch.softmax(model(e, f), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_network(x_tr, y_tr, x_va, y_va, seed):
    """Served recipe: AdamW, class-weighted CE, plateau halving, early stop on validation loss, input noise."""
    set_seed(seed)
    dev = _device()
    c = TRAIN_CFG
    model = HybridCNNLSTM(MODEL_CFG).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=c["plateau_factor"],
                                                       patience=c["plateau_patience"])
    counts = np.bincount(y_tr, minlength=2).astype(np.float64)
    w = torch.tensor(len(y_tr) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    xv = torch.as_tensor(x_va, dtype=torch.float32, device=dev)
    yv = torch.as_tensor(y_va, dtype=torch.long, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for ep in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(xt), generator=g).to(dev)
        for i in range(0, len(perm), c["batch_size"]):
            idx = perm[i:i + c["batch_size"]]
            if len(idx) < 2:                      # BatchNorm needs >1 row
                continue
            xb = xt[idx] + c["input_noise"] * torch.randn_like(xt[idx])
            opt.zero_grad()
            loss = loss_fn(model(xb[:, :N_EEG], xb[:, N_EEG:]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(xv[:, :N_EEG], xv[:, N_EEG:]), yv))
        sched.step(vl)
        epochs = ep + 1
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["early_stop"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"epochs_run": epochs, "best_val_loss": round(best, 4)}


def fit_lda(x, y):
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y)


def grouped_val_split(subjects, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=TRAIN_CFG["val_fraction"], random_state=seed)
    tr, va = next(gss.split(np.zeros(len(subjects)), groups=subjects))
    return tr, va


def fit_all(df_train, seed):
    """Fit scalers on df_train, split 20% of its subjects for early stopping, train the network and the LDA."""
    eeg, fn = transform_unscaled(df_train)
    y = df_train["Cognitive_Load"].to_numpy(int)
    subj = df_train["subject_id"].astype(str).to_numpy()
    tr, va = grouped_val_split(subj, seed)
    assert not set(subj[tr]) & set(subj[va])
    sc = Scalers().fit(eeg[tr], fn[tr])                       # training rows only
    x = sc.transform(eeg, fn)
    net, info = train_network(x[tr], y[tr], x[va], y[va], seed)
    lda = fit_lda(x[tr], y[tr])
    info.update({"n_train_rows": int(len(tr)), "n_val_rows": int(len(va)),
                 "val_subjects": sorted(set(subj[va]))})
    return sc, net, lda, info


def score(y, p):
    """Accuracy, macro F1 and ROC-AUC for probability-of-High p."""
    pred = (p >= 0.5).astype(int)
    out = {"accuracy": float(np.mean(pred == y)), "f1_macro": float(f1_score(y, pred, average="macro"))}
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return out
