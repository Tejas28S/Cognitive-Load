"""
protocol_leakage_study.py
=========================
Controlled study: how much does the *evaluation protocol alone* change the
reported accuracy of the same model on the same data?

Data   : data/tuberlin_sliding_augmented.csv, binary Low (0-back) vs High (3-back)
         10 s windows at 1 s stride -> adjacent windows share 9 s (90 % overlap)
         26 subjects x 16 trials (8 per class) x 51 windows = 21,216 windows
Models : (1) Linear ensemble  - RobustScaler -> SelectKBest(k=50) -> soft vote of
             shrinkage-LDA + L2 logistic regression + calibrated linear SVM
         (2) Hybrid network   - dual MLP encoders (EEG 540 / fNIRS 936 features),
             attention fusion, MLP head (same architecture as the served model)
Preprocessing (identical in every protocol): per-subject z-score computed from
that subject's own unlabeled feature rows (label-free, as in the served
pipeline), then a RobustScaler fitted on the training rows of each fold only.
Feature selection (SelectKBest) is fitted inside each training fold only.

Protocols
  P1 pooled_window_shuffled : StratifiedKFold(5, shuffle) over all windows
  P2 pooled_trial_grouped   : StratifiedGroupKFold(5) grouped by (subject, trial)
  P3 within_window_shuffled : per subject, StratifiedKFold(5, shuffle) over windows
  P4 within_trial_grouped   : per subject, StratifiedGroupKFold(4) grouped by trial
  P5 loso                   : LeaveOneGroupOut over subjects (26 folds)

Every grouped protocol asserts that no trial (or subject, for LOSO) appears on
both sides of a split.  Outputs go to facts/protocol_study/.

Run:  python scripts/protocol_leakage_study.py --data ../data/tuberlin_sliding_augmented.csv
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import wilcoxon
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- models
def make_linear():
    return Pipeline([
        ("scaler", RobustScaler()),
        ("sel", SelectKBest(score_func=f_classif, k=50)),
        ("clf", VotingClassifier(estimators=[
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ("lr", LogisticRegression(C=0.1, max_iter=500, random_state=42)),
            ("svc", CalibratedClassifierCV(LinearSVC(C=0.01, random_state=42, max_iter=2000), cv=3)),
        ], voting="soft")),
    ])


class ResBlock(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.b = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(p),
                               nn.Linear(d, d), nn.BatchNorm1d(d))
        self.a = nn.ReLU()

    def forward(self, x):
        return self.a(x + self.b(x))


class Encoder(nn.Module):
    def __init__(self, n_in, proj=96, out=48, blocks=2, p=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, proj), nn.BatchNorm1d(proj), nn.ReLU(), nn.Dropout(p),
                                 *[ResBlock(proj, p) for _ in range(blocks)],
                                 nn.Linear(proj, out), nn.BatchNorm1d(out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class Hybrid(nn.Module):
    """Dual-stream MLP encoders + attention fusion (served architecture: proj 96, enc 48, head 48-24)."""
    def __init__(self, n_eeg, n_fnirs, enc=48, p=0.5, p_fc=0.6):
        super().__init__()
        self.ee, self.fe = Encoder(n_eeg, out=enc, p=p), Encoder(n_fnirs, out=enc, p=p)
        self.ge = nn.Sequential(nn.Linear(2 * enc, enc), nn.Sigmoid())
        self.gf = nn.Sequential(nn.Linear(2 * enc, enc), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(2 * enc, enc), nn.BatchNorm1d(enc), nn.ReLU(), nn.Dropout(p))
        self.head = nn.Sequential(nn.Linear(enc, 48), nn.BatchNorm1d(48), nn.ReLU(), nn.Dropout(p_fc),
                                  nn.Linear(48, 24), nn.BatchNorm1d(24), nn.ReLU(), nn.Dropout(p_fc),
                                  nn.Linear(24, 2))

    def forward(self, e, f):
        e, f = self.ee(e), self.fe(f)
        c = torch.cat([e, f], -1)
        return self.head(self.fuse(torch.cat([e * self.ge(c), f * self.gf(c)], -1)))


def fit_predict_hybrid(Xtr, ytr, Xte, n_eeg, seed, epochs=20, bs=128, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = RobustScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    Xtr_s, Xte_s = np.clip(Xtr_s, -20, 20), np.clip(Xte_s, -20, 20)
    m = Hybrid(n_eeg, Xtr.shape[1] - n_eeg).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss()
    t = lambda a: torch.tensor(a)
    dl = DataLoader(TensorDataset(t(Xtr_s), t(ytr.astype(np.int64))), batch_size=bs, shuffle=True, drop_last=len(ytr) % bs == 1)
    m.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(); lossf(m(xb[:, :n_eeg], xb[:, n_eeg:]), yb).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        def pred(A):
            A = t(A).to(DEV)
            return torch.cat([m(A[i:i + 4096, :n_eeg], A[i:i + 4096, n_eeg:]).argmax(-1).cpu() for i in range(0, len(A), 4096)]).numpy()
        return pred(Xtr_s), pred(Xte_s)


# ----------------------------------------------------------------------------- protocol helpers
def run_split(X, y, splits, model, n_eeg, seed, bs):
    """Returns pooled y_true / y_pred over test folds and per-fold train/test accuracy."""
    yt, yp, tr_acc, te_acc = [], [], [], []
    for tr, te in splits:
        if model == "linear":
            p = make_linear().fit(X[tr], y[tr])
            ptr, pte = p.predict(X[tr]), p.predict(X[te])
        else:
            ptr, pte = fit_predict_hybrid(X[tr], y[tr], X[te], n_eeg, seed, bs=bs)
        yt.append(y[te]); yp.append(pte)
        tr_acc.append(accuracy_score(y[tr], ptr)); te_acc.append(accuracy_score(y[te], pte))
    return np.concatenate(yt), np.concatenate(yp), tr_acc, te_acc


def assert_disjoint(groups, splits, what):
    for tr, te in splits:
        assert not (set(groups[tr]) & set(groups[te])), f"{what} leaked across split"
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "facts", "protocol_study"))
    ap.add_argument("--seeds", default="42,7,123", help="seeds for the hybrid network")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]

    df = pd.read_csv(a.data)
    df = df[df.Cognitive_Load != 1].reset_index(drop=True)
    eeg = [c for c in df.columns if c.startswith("eeg_")]
    fn = [c for c in df.columns if c.startswith(("hbo_", "hbr_"))]
    X = np.nan_to_num(df[eeg + fn].to_numpy(np.float64))
    y = (df.Cognitive_Load.to_numpy() == 2).astype(int)
    subj = df.subject_id.to_numpy()
    trial = (df.subject_id.astype(str) + "_" + df.trial_id.astype(str)).to_numpy()
    # per-subject z-score from the subject's own unlabeled rows (label-free, transductive)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    X = X.astype(np.float32)
    n_eeg = len(eeg)
    info = dict(n_windows=int(len(y)), n_subjects=int(len(np.unique(subj))), n_trials=int(len(np.unique(trial))),
                n_features=int(X.shape[1]), n_eeg=n_eeg, n_fnirs=len(fn),
                windows_per_trial=int(df.groupby(["subject_id", "trial_id"]).size().iloc[0]),
                window_sec=float(df.window_sec.iloc[0]),
                stride_sec=float(np.diff(df[df.trial_id == df.trial_id.iloc[0]].window_start_sec.to_numpy()[:2])[0]),
                device=str(DEV), seeds_hybrid=seeds)
    print(json.dumps(info), flush=True)

    results, per_subject_rows = {}, []
    models = [("linear", [0])] + [("hybrid", seeds)]
    for model, mseeds in models:
        for seed in mseeds:
            tag = f"{model}" if model == "linear" else f"{model}_s{seed}"
            t0 = time.time()
            R = {}
            # P1 pooled window-shuffled
            sp = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
            yt, yp, tra, tea = run_split(X, y, sp, model, n_eeg, seed, 128)
            R["P1_pooled_window_shuffled"] = dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average="macro"),
                                                  train_acc=float(np.mean(tra)), fold_acc=tea)
            print(tag, "P1", round(R["P1_pooled_window_shuffled"]["acc"], 4), f"{time.time()-t0:.0f}s", flush=True)
            # P2 pooled trial-grouped
            sp = assert_disjoint(trial, list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, trial)), "trial")
            yt, yp, tra, tea = run_split(X, y, sp, model, n_eeg, seed, 128)
            R["P2_pooled_trial_grouped"] = dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average="macro"),
                                                train_acc=float(np.mean(tra)), fold_acc=tea)
            print(tag, "P2", round(R["P2_pooled_trial_grouped"]["acc"], 4), f"{time.time()-t0:.0f}s", flush=True)
            # P3 / P4 per-subject
            ps = {"P3_within_window_shuffled": {}, "P4_within_trial_grouped": {}}
            pstrain = {"P3_within_window_shuffled": [], "P4_within_trial_grouped": []}
            for s in np.unique(subj):
                m = np.where(subj == s)[0]
                Xs, ys, gs = X[m], y[m], trial[m]
                for name, sp in [
                    ("P3_within_window_shuffled", list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs, ys))),
                    ("P4_within_trial_grouped", assert_disjoint(gs, list(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(Xs, ys, gs)), "trial")),
                ]:
                    yt, yp, tra, tea = run_split(Xs, ys, sp, model, n_eeg, seed, 64)
                    ps[name][int(s)] = accuracy_score(yt, yp)
                    pstrain[name].append(np.mean(tra))
            for name in ps:
                v = np.array(list(ps[name].values()))
                R[name] = dict(acc=float(v.mean()), acc_std=float(v.std(ddof=1)), train_acc=float(np.mean(pstrain[name])),
                               per_subject=ps[name])
            print(tag, "P3", round(R["P3_within_window_shuffled"]["acc"], 4), "P4", round(R["P4_within_trial_grouped"]["acc"], 4), f"{time.time()-t0:.0f}s", flush=True)
            # P5 LOSO
            sp = assert_disjoint(subj, list(LeaveOneGroupOut().split(X, y, subj)), "subject")
            yt, yp, tra, tea = run_split(X, y, sp, model, n_eeg, seed, 128)
            loso_ps = {int(subj[te][0]): a for (_, te), a in zip(sp, tea)}
            R["P5_loso"] = dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average="macro"),
                                acc_subject_mean=float(np.mean(tea)), acc_std=float(np.std(tea, ddof=1)),
                                train_acc=float(np.mean(tra)), per_subject=loso_ps)
            print(tag, "P5", round(R["P5_loso"]["acc"], 4), f"{time.time()-t0:.0f}s", flush=True)
            # paired tests over the 26 subjects
            sub = sorted(loso_ps)
            p3 = np.array([R["P3_within_window_shuffled"]["per_subject"][s] for s in sub])
            p4 = np.array([R["P4_within_trial_grouped"]["per_subject"][s] for s in sub])
            p5 = np.array([loso_ps[s] for s in sub])
            R["tests"] = {
                "P3_vs_P4_wilcoxon_p": float(wilcoxon(p3, p4).pvalue), "P3_minus_P4": float((p3 - p4).mean()),
                "P4_vs_P5_wilcoxon_p": float(wilcoxon(p4, p5).pvalue), "P4_minus_P5": float((p4 - p5).mean()),
            }
            R["seconds"] = round(time.time() - t0, 1)
            results[tag] = R
            for s in sub:
                per_subject_rows.append(dict(model=tag, subject=s, P3=R["P3_within_window_shuffled"]["per_subject"][s],
                                             P4=R["P4_within_trial_grouped"]["per_subject"][s], P5=loso_ps[s]))
            json.dump(dict(info=info, results=results), open(os.path.join(a.out, "protocol_study.json"), "w"), indent=2, default=float)
            pd.DataFrame(per_subject_rows).to_csv(os.path.join(a.out, "protocol_study_per_subject.csv"), index=False)

    # seed-averaged hybrid summary
    hs = [k for k in results if k.startswith("hybrid")]
    summ = {}
    for p in ["P1_pooled_window_shuffled", "P2_pooled_trial_grouped", "P3_within_window_shuffled", "P4_within_trial_grouped", "P5_loso"]:
        summ[p] = dict(linear=results["linear"][p]["acc"],
                       hybrid_mean=float(np.mean([results[k][p]["acc"] for k in hs])),
                       hybrid_seed_std=float(np.std([results[k][p]["acc"] for k in hs], ddof=1)) if len(hs) > 1 else 0.0)
    json.dump(dict(info=info, summary=summ, results=results), open(os.path.join(a.out, "protocol_study.json"), "w"), indent=2, default=float)
    print("SUMMARY", json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
