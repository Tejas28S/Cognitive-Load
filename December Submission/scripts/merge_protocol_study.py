"""Merge protocol-study runs made in parts (the study was interrupted after seed 42 and resumed for seeds 7 and 123).
    python scripts/merge_protocol_study.py
Reads  facts/protocol_study/protocol_study_part1_s42.json  (linear + hybrid_s42)
       facts/protocol_study_part2/protocol_study.json      (linear rerun + hybrid_s7 + hybrid_s123)
Writes facts/protocol_study/protocol_study.json (+ per-subject CSV) with the same layout and summary rule as
protocol_leakage_study.py. The linear baseline is taken from part 1; part 2's rerun of it must agree (it is
deterministic) and the check is recorded under info.merge.
"""
import json, os
import numpy as np
import pandas as pd

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "facts")
P = ["P1_pooled_window_shuffled", "P2_pooled_trial_grouped", "P3_within_window_shuffled", "P4_within_trial_grouped", "P5_loso"]

a = json.load(open(os.path.join(F, "protocol_study", "protocol_study_part1_s42.json")))
b = json.load(open(os.path.join(F, "protocol_study_part2", "protocol_study.json")))
for k in ("n_windows", "n_subjects", "n_trials", "n_features", "n_eeg", "n_fnirs", "windows_per_trial", "window_sec", "stride_sec"):
    assert a["info"][k] == b["info"][k], f"data mismatch between parts: {k}"

results = {"linear": a["results"]["linear"], "hybrid_s42": a["results"]["hybrid_s42"]}
for k, v in b["results"].items():
    if k.startswith("hybrid"): results[k] = v
lin_diff = max(abs(a["results"]["linear"][p]["acc"] - b["results"]["linear"][p]["acc"]) for p in P)

hs = [k for k in results if k.startswith("hybrid")]
summ = {p: dict(linear=results["linear"][p]["acc"],
                hybrid_mean=float(np.mean([results[k][p]["acc"] for k in hs])),
                hybrid_seed_std=float(np.std([results[k][p]["acc"] for k in hs], ddof=1)) if len(hs) > 1 else 0.0) for p in P}
info = dict(a["info"], seeds_hybrid=[int(k.split("_s")[1]) for k in hs],
            merge=dict(parts=["protocol_study_part1_s42.json", "../protocol_study_part2/protocol_study.json"],
                       linear_rerun_max_abs_diff=lin_diff))
json.dump(dict(info=info, summary=summ, results=results), open(os.path.join(F, "protocol_study", "protocol_study.json"), "w"), indent=2, default=float)

csv1 = pd.read_csv(os.path.join(F, "protocol_study", "protocol_study_per_subject_part1_s42.csv"))
csv2 = pd.read_csv(os.path.join(F, "protocol_study_part2", "protocol_study_per_subject.csv"))
pd.concat([csv1, csv2[csv2.model.str.startswith("hybrid")]]).to_csv(os.path.join(F, "protocol_study", "protocol_study_per_subject.csv"), index=False)
print("seeds:", hs, "linear rerun max |diff|:", lin_diff)
print(json.dumps(summ, indent=1))
