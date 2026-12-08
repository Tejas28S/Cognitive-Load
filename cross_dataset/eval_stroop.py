"""
eval_stroop.py: zero-shot test of the frozen TU Berlin CMS models on the Stroop dataset (run once).

    python cross_dataset/eval_stroop.py

Nothing is fitted on Stroop for the zero-shot result: each subject's features are z-scored with that subject's own
label-free statistics (the served recipe), then the TU Berlin-fitted scalers and frozen models are applied.

Also reported, and never used for any choice:
- sensitivity: the same predictions scored against the block order in the dataset description (N, N, I, I);
- reference ceiling: within-Stroop leave-one-subject-out with the same network and with LDA.

Outputs: outputs/cross_dataset/stroop_zero_shot.json, stroop_per_subject.csv, stroop_zero_shot.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cms_model as M                                                    # noqa: E402
from model_service import HybridCNNLSTM                                  # noqa: E402

OUT = os.path.join(M.ROOT, "outputs", "cross_dataset")
MODELS = os.path.join(OUT, "models")
SEEDS = [42, 7, 123]


def load_stroop():
    df = pd.read_csv(os.path.join(OUT, "stroop_cms.csv"))
    df["subject_id"] = df["subject_id"].astype(str)
    return df


def load_frozen(seed):
    net = HybridCNNLSTM(M.MODEL_CFG)
    net.load_state_dict(torch.load(os.path.join(MODELS, f"net_seed{seed}.pt"), map_location="cpu"))
    net.eval()
    s = joblib.load(os.path.join(MODELS, f"scaler_seed{seed}.pkl"))
    sc = M.Scalers(); sc.eeg, sc.fnirs = s["eeg_scaler"], s["fnirs_scaler"]
    lda = joblib.load(os.path.join(MODELS, f"lda_seed{seed}.pkl"))
    return net, sc, lda


def evaluate(df, p, label_col):
    y = df[label_col].to_numpy(int)
    subj = df["subject_id"].to_numpy()
    pooled = M.score(y, p)
    pred = (p >= 0.5).astype(int)
    k = int(np.sum(pred == y))
    pooled["binomial_p_vs_chance"] = float(binomtest(k, len(y), 0.5, alternative="greater").pvalue)
    per = []
    for s in sorted(np.unique(subj), key=lambda v: int(v[1:])):
        m = subj == s
        per.append({"subject": s, **M.score(y[m], p[m]), "n_windows": int(m.sum()),
                    "predicted_high_rate": float(pred[m].mean())})
    acc = np.array([r["accuracy"] for r in per])
    nz = acc - 0.5
    summary = {"mean_accuracy": float(acc.mean()), "std_accuracy": float(acc.std(ddof=1)),
               "median_accuracy": float(np.median(acc)),
               "mean_f1_macro": float(np.mean([r["f1_macro"] for r in per])),
               "mean_auc": float(np.nanmean([r["auc"] for r in per])),
               "n_subjects_above_chance": int(np.sum(acc > 0.5)), "n_subjects": len(per),
               "wilcoxon_p_vs_chance": float(wilcoxon(nz, alternative="greater").pvalue) if np.any(nz) else 1.0,
               "predicted_high_rate": float(pred.mean())}
    return {"pooled": pooled, "per_subject_summary": summary, "per_subject": per}


def within_stroop_reference(df, label_col="Cognitive_Load"):
    """Within-Stroop LOSO: the same recipe trained on the other Stroop subjects (reference only)."""
    subjects = sorted(df.subject_id.unique(), key=lambda v: int(v[1:]))
    out = {"network": {}, "lda": {}}
    for test in subjects:
        tr, te = df[df.subject_id != test], df[df.subject_id == test]
        sc, net, lda, _ = M.fit_all(tr, 42)
        e, f = M.transform_unscaled(te)
        x = sc.transform(e, f)
        y = te[label_col].to_numpy(int)
        out["network"][test] = M.score(y, M.predict_proba(net, x))
        out["lda"][test] = M.score(y, lda.predict_proba(x)[:, 1])
    res = {}
    for k, d in out.items():
        acc = np.array([v["accuracy"] for v in d.values()])
        res[k] = {"mean_accuracy": float(acc.mean()), "std_accuracy": float(acc.std(ddof=1)),
                  "mean_auc": float(np.nanmean([v["auc"] for v in d.values()])),
                  "n_subjects_above_chance": int(np.sum(acc > 0.5)),
                  "wilcoxon_p_vs_chance": float(wilcoxon(acc - 0.5, alternative="greater").pvalue)
                  if np.any(acc != 0.5) else 1.0,
                  "per_subject": d}
    return res


def figure(per_subject_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subs = [r["subject"] for r in per_subject_rows]
    acc = [r["accuracy"] * 100 for r in per_subject_rows]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
    ax.bar(range(len(subs)), acc, color="#2a6fb0", width=0.7)
    ax.axhline(50, color="#555", lw=1, ls="--")
    ax.text(len(subs) - 0.5, 51.5, "chance", ha="right", fontsize=8, color="#555")
    ax.set_xticks(range(len(subs))); ax.set_xticklabels(subs, fontsize=8)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("Zero-shot accuracy per Stroop subject (trained on TU Berlin only)", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    t0 = time.time()
    df = load_stroop()
    e, f = M.transform_unscaled(df)
    res = {"dataset": {"n_rows": int(len(df)), "n_subjects": int(df.subject_id.nunique()),
                       "subjects": sorted(df.subject_id.unique(), key=lambda v: int(v[1:])),
                       "class_counts": df.Cognitive_Load.value_counts().sort_index().to_dict()},
           "zero_shot": {}, "sensitivity_doc_order": {}}
    probs = {}
    for seed in SEEDS:
        net, sc, lda = load_frozen(seed)
        x = sc.transform(e, f)
        probs[f"network_seed{seed}"] = M.predict_proba(net, x, torch.device("cpu"))
        if seed == 42:
            probs["lda"] = lda.predict_proba(x)[:, 1]
    probs["network_seed_ensemble"] = np.mean([probs[f"network_seed{s}"] for s in SEEDS], axis=0)
    for name, p in probs.items():
        res["zero_shot"][name] = evaluate(df, p, "Cognitive_Load")
        res["sensitivity_doc_order"][name] = evaluate(df, p, "label_doc_order")
        for r in res["sensitivity_doc_order"][name]["per_subject"]:
            r.pop("predicted_high_rate", None)
    res["served_model"] = "network_seed42"
    print("zero-shot done", {k: round(v["pooled"]["accuracy"], 3) for k, v in res["zero_shot"].items()}, flush=True)

    res["within_stroop_reference"] = within_stroop_reference(df)
    res["notes"] = {
        "labels": "primary = event codes (1 = neutral -> Low, 2 = incongruent -> High); sensitivity = documented "
                  "order N, N, I, I. The two agree on blocks 1 and 4 and disagree on blocks 2 and 3.",
        "assumption": "Stroop interference is used as a proxy for cognitive load; the model was trained on n-back.",
        "excluded_subjects": "see build_log.json (S5: EEG file 8 s with no events; S14, S15, S18: sync trace "
                             "could not be decoded into 4 block onsets unambiguously)",
        "within_stroop_reference": "trained on Stroop subjects (LOSO); a ceiling for comparison only, never used "
                                   "to choose or tune the zero-shot model",
    }
    res["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "stroop_zero_shot.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    served = res["zero_shot"]["network_seed42"]["per_subject"]
    pd.DataFrame(served).to_csv(os.path.join(OUT, "stroop_per_subject.csv"), index=False)
    figure(served, os.path.join(OUT, "stroop_zero_shot.png"))
    for k in ("network_seed42", "network_seed_ensemble", "lda"):
        z = res["zero_shot"][k]
        print(k, "pooled", round(z["pooled"]["accuracy"], 3), "auc", round(z["pooled"]["auc"], 3),
              "subj mean", round(z["per_subject_summary"]["mean_accuracy"], 3),
              "p", round(z["per_subject_summary"]["wilcoxon_p_vs_chance"], 4),
              "| doc-order", round(res["sensitivity_doc_order"][k]["pooled"]["accuracy"], 3))
    print("within-Stroop ref:", {k: round(v["mean_accuracy"], 3) for k, v in res["within_stroop_reference"].items()})


if __name__ == "__main__":
    main()
