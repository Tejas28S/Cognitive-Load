"""
train_cms.py: TU Berlin training of the Common Montage Space model. Stroop is never read here.

    python cross_dataset/train_cms.py --loso     # 26-fold LOSO, seeds 42/7/123 + LDA -> outputs/cross_dataset/tub_loso.json
    python cross_dataset/train_cms.py --final    # all 26 subjects -> serving_common/ (seed 42) + outputs/cross_dataset/models/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cms_model as M                                                    # noqa: E402
from ingestion import common_space as cms                               # noqa: E402

OUT = os.path.join(M.ROOT, "outputs", "cross_dataset")
MODELS = os.path.join(OUT, "models")
BUNDLE = os.path.join(M.ROOT, "serving_common")
SEEDS = [42, 7, 123]


def load_tub():
    df = pd.read_csv(os.path.join(OUT, "tub_cms.csv"))
    df["subject_id"] = df["subject_id"].astype(str)
    return df


def _summ(per_subject):
    acc = np.array([r["accuracy"] for r in per_subject])
    f1 = np.array([r["f1_macro"] for r in per_subject])
    auc = np.array([r["auc"] for r in per_subject if r["auc"] is not None])
    p = float(wilcoxon(acc - 0.5, alternative="greater").pvalue) if np.any(acc != 0.5) else 1.0
    return {"mean_accuracy": float(acc.mean()), "std_accuracy": float(acc.std(ddof=1)),
            "mean_f1_macro": float(f1.mean()), "mean_auc": float(auc.mean()),
            "n_subjects_above_chance": int(np.sum(acc > 0.5)), "n_subjects": int(len(acc)),
            "wilcoxon_p_vs_chance": p}


def _fold(seed, test, with_lda):
    """One LOSO fold (runs in a worker process)."""
    import torch as _t
    _t.set_num_threads(2)
    df = load_tub()
    tr_df, te_df = df[df.subject_id != test], df[df.subject_id == test]
    assert test not in set(tr_df.subject_id)                     # subject-disjoint
    sc, net, lda, info = M.fit_all(tr_df, seed)                  # scalers fitted on training rows only
    e, f = M.transform_unscaled(te_df)
    x = sc.transform(e, f)
    y = te_df["Cognitive_Load"].to_numpy(int)
    row = {"subject": test, **M.score(y, M.predict_proba(net, x)), "epochs_run": info["epochs_run"]}
    lda_row = {"subject": test, **M.score(y, lda.predict_proba(x)[:, 1])} if with_lda else None
    return seed, row, lda_row


def run_loso(jobs=4):
    from joblib import Parallel, delayed
    os.environ.setdefault("CMS_DEVICE", "cpu")
    df = load_tub()
    subjects = sorted(df.subject_id.unique())
    t0 = time.time()
    tasks = [(seed, s, seed == SEEDS[0]) for seed in SEEDS for s in subjects]
    out = Parallel(n_jobs=jobs, verbose=10)(delayed(_fold)(*t) for t in tasks)
    res = {"seeds": {}, "lda": None}
    for seed in SEEDS:
        rows = [r for sd, r, _ in out if sd == seed]
        res["seeds"][str(seed)] = {"per_subject": rows, **_summ(rows)}
    lda_rows = [l for _, _, l in out if l is not None]            # LDA uses seed 42's validation split
    res["lda"] = {"per_subject": lda_rows, **_summ(lda_rows)}
    means = [res["seeds"][str(s)]["mean_accuracy"] for s in SEEDS]
    res["network_mean_over_seeds"] = {"mean_accuracy": float(np.mean(means)), "seed_accuracies": means,
                                      "mean_f1_macro": float(np.mean([res["seeds"][str(s)]["mean_f1_macro"]
                                                                      for s in SEEDS])),
                                      "mean_auc": float(np.mean([res["seeds"][str(s)]["mean_auc"] for s in SEEDS]))}
    res["protocol"] = {"evaluation": "leave-one-subject-out, 26 folds; scalers fitted on training rows of each fold; "
                                     "early stopping on 20% of the training subjects",
                       "n_rows": int(len(df)), "n_subjects": len(subjects), "train_cfg": M.TRAIN_CFG,
                       "model_cfg": M.MODEL_CFG, "seconds": round(time.time() - t0, 1),
                       "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(os.path.join(OUT, "tub_loso.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["network_mean_over_seeds"], indent=2), "LDA", res["lda"]["mean_accuracy"])


def run_final():
    df = load_tub()
    os.makedirs(MODELS, exist_ok=True)
    e_all, f_all = M.transform_unscaled(df)
    summary = {}
    for seed in SEEDS:
        sc, net, lda, info = M.fit_all(df, seed)
        x = sc.transform(e_all, f_all)
        p = M.predict_proba(net, x)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(MODELS, f"net_seed{seed}.pt"))
        joblib.dump(sc.to_bundle(), os.path.join(MODELS, f"scaler_seed{seed}.pkl"))
        joblib.dump(lda, os.path.join(MODELS, f"lda_seed{seed}.pkl"))
        np.save(os.path.join(MODELS, f"train_proba_seed{seed}.npy"), p)
        summary[str(seed)] = {**info, "train_fit": M.score(df["Cognitive_Load"].to_numpy(int), p)}
        print(seed, summary[str(seed)]["train_fit"], info["epochs_run"], flush=True)
    with open(os.path.join(MODELS, "final_summary.json"), "w") as fh:
        json.dump({"seeds": summary, "train_cfg": M.TRAIN_CFG, "model_cfg": M.MODEL_CFG,
                   "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}, fh, indent=2)
    export_bundle(df, 42)


def export_bundle(df, seed):
    os.makedirs(BUNDLE, exist_ok=True)
    shutil.copy(os.path.join(MODELS, f"net_seed{seed}.pt"), os.path.join(BUNDLE, "model_weights.pt"))
    shutil.copy(os.path.join(MODELS, f"scaler_seed{seed}.pkl"), os.path.join(BUNDLE, "feature_scaler.pkl"))
    cfg = dict(M.MODEL_CFG, served_model="hybrid_cnn_lstm", feature_space="common_montage_space",
               cms_version=cms.CMS_VERSION, trained_on="TU Berlin n-back, 26 subjects, 0-back vs 3-back",
               seed=seed)
    json.dump(cfg, open(os.path.join(BUNDLE, "model_config.json"), "w"), indent=2)
    json.dump({"0": "Low", "1": "High"}, open(os.path.join(BUNDLE, "label_map.json"), "w"), indent=2)
    schema = {
        "eeg_columns": M.EEG_COLS, "fnirs_columns": M.FNIRS_COLS, "n_eeg": M.N_EEG, "n_fnirs": M.N_FNIRS,
        "label_column": "Cognitive_Load", "subject_column": "subject_id",
        "optional_ignored_prefixes": ["meta_"],
        "optional_ignored_columns": ["trial_id", "window_id", "window_start_sec", "label_doc_order", "event_code"],
        "class_names": ["Low load", "High load"], "class_names_short": ["Low", "High"],
        "preprocessing": {"order": ["nan_to_num", "per_subject_zscore", "log", "saved_scalers"],
                          "per_subject_normalize": True, "per_subject_stage": "before_log",
                          "per_subject_eps": M.EPS, "eeg_log": "log1p_clip_nonneg", "fnirs_log": "signed_log1p"},
        "cms": {"version": cms.CMS_VERSION, "eeg_channels": cms.CMS_EEG_CHANNELS,
                "eeg_reference": "common average of the 14 CMS electrodes",
                "fnirs_regions": cms.CMS_FNIRS_REGIONS, "eeg_fs": cms.EEG_FS, "fnirs_fs": cms.FNIRS_FS,
                "eeg_band_hz": list(cms.EEG_BAND), "fnirs_band_hz": list(cms.FNIRS_BAND),
                "window_sec": cms.WINDOW_SEC, "stride_sec": cms.STRIDE_SEC,
                "fnirs_baseline_sec": cms.FNIRS_BASELINE_SEC, "code": "ingestion/common_space.py"},
    }
    json.dump(schema, open(os.path.join(BUNDLE, "feature_schema.json"), "w"), indent=2)
    tmpl = df[df.subject_id == df.subject_id.iloc[0]].head(14)[["subject_id", "Cognitive_Load"] + cms.cms_columns()]
    tmpl.to_csv(os.path.join(BUNDLE, "upload_template.csv"), index=False)
    print("exported", BUNDLE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.loso:
        run_loso()
    if a.final:
        run_final()
