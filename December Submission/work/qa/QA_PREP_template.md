# Panel Q&A preparation: ESA, 9 December 2026

**Project:** {{info.title}}
**Mentor:** {{info.guide}}

Numbers in this sheet come from `facts/results.json`, the same source as the report, paper, slides and poster. Paths are relative to the repository root (`cognitive_load/`).

> **About ownership.** Module ownership below comes from `frontend/src/lib/team.ts` and is marked *CONFIRM* in `project_info.yaml`. Git history attributes 27 of 28 commits to one account (Tejas S), and the Phase-3 Review-3 deck lists a single member. **Before the ESA, every member must confirm their module, and be able to open and explain its code live.** See hard question 11.

---

## 1. Per-member sheets

### Tejas S: fusion model and leakage-audited LOSO protocol *(CONFIRM)*

**Owns:** `research/` (framework), `models/architectures.py`, `run_campaign.py`, `target_campaign.py`, `finalize_winner.py`, `research/verify_run.py`.

**Three key design decisions:**
1. **Evaluate by subject, not by window.** LOSO plus a lockbox used once, because deployment means new people. Window splits inflate accuracy (protocol study: {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}} vs {{protocol.P4_within_trial_grouped.hybrid_mean|pct1}}).
2. **Assertions instead of conventions.** `audit_fold` raises `LeakageError`, so a leaked score can never be written.
3. **A pre-registered one-SE acceptance rule** ({{dev.one_se_bar|f4}} macro F1) to avoid picking the luckiest of {{campaign.n_arms|int}} arms.

**Hardest bug and fix:** early within-subject experiments reported 93–98%. The cause was 90%-overlapping windows from the same trial on both sides of the split. The fix was trial-grouped splits and the protocol study that measures the effect.

**Explain this code:**

| Function | Location | What to say |
|---|---|---|
| `audit_fold` | `research/leakage.py:265` | Runs every check (index, subject, trial, window disjointness; duplicate rows; scaler fit rows; held-out exclusion; NaN; labels) and raises on the first failure. |
| `check_window_disjoint` | `research/leakage.py:81` | Builds `(subject, trial, window)` keys per split and asserts the set intersections are empty. |
| `loso_folds` | `research/datamod.py:343` | One fold per subject; validation subjects (20%) drawn by `GroupShuffleSplit(random_state=seed+fold)`. |
| `scale_fold` | `research/datamod.py:393` | Fits RobustScaler (EEG) and StandardScaler (fNIRS) on training rows only, then transforms val/test. |
| `train_fold` | `research/train.py:109` | AdamW, ReduceLROnPlateau, early stopping on validation macro F1, input noise, class weights. |
| `verify` | `research/verify_run.py:28` | Recomputes every metric from `predictions.csv` and compares it with `metrics.json` (tolerance 1e-9). |

### Tejas MS: FastAPI serving layer and live demo *(CONFIRM)*

**Owns:** `backend/main.py`, `backend/model_service.py`, `backend/upload_service.py`, `backend/mat_extractor.py`, `export_for_serving.py`.

**Three key design decisions:**
1. **Serve a frozen bundle** (weights, scaler, schema, demo windows). The API never trains, so it cannot drift from what was evaluated.
2. **Reimplement preprocessing exactly.** The upload path was verified against training preprocessing with maximum absolute difference 0.0.
3. **Strict schema validation** that names every missing column, instead of silently filling zeros.

**Hardest bug and fix:** uploaded CSVs with missing columns used to produce confident nonsense. `validate_columns` now rejects them with HTTP 422 and the exact list. The smoke test checks this.

**Explain this code:**

| Function | Location | What to say |
|---|---|---|
| `ModelService.predict_single` | `backend/model_service.py:190` | nan_to_num, then saved per-subject statistics, log compression and saved scalers; forward pass; softmax; gate values normalised to shares. |
| `AttentionFusion.gate_values` | `backend/model_service.py:83` | Returns the two sigmoid gate vectors; the backend averages them into the EEG/fNIRS bar. |
| `UploadService.validate_columns` | `backend/upload_service.py:55` | Compares uploaded columns with `feature_schema.json`; returns missing and unexpected columns. |
| `process_raw_mats` | `backend/mat_extractor.py:96` | Server-side feature extraction from raw EEG/NIRS `.mat` files (about 4 min on CPU for one subject). |
| `predict` route | `backend/main.py:271` | Accepts either raw features or a demo pointer `(subject_id, window_index)`. |

Median single-prediction latency: {{demo.predict_ms_median|f1}} ms (95th percentile {{demo.predict_ms_p95|f1}} ms) on CPU over {{demo.n_requests|int}} requests.

### Tanisha Mangal: React/TypeScript frontend and design system *(CONFIRM)*

**Owns:** `frontend/src/` (pages, components, `lib/`), `frontend/tests/smoke.spec.ts`.

**Three key design decisions:**
1. **A reading path:** Overview, then Methodology, Assess, Evidence. A non-expert meets the honest result before the demo.
2. **Every chart reads a saved artefact** (`/api/model/metrics`, `/api/runs/...`); there are no hard-coded numbers on the Evaluation page.
3. **Uncertainty is always shown:** confidence, margin, entropy and an abstain threshold beside each prediction.

**Explain this code:**

| Function | Location | What to say |
|---|---|---|
| `runPredict` | `frontend/src/pages/LivePrediction.jsx:135` | Posts `{subject_id, window_index}` to `/api/predict`, renders probabilities, confidence and the attention bar. |
| `play` | `frontend/src/pages/SessionTrend.jsx:24` | Posts `/api/predict/session`; draws truth, prediction, error and confidence lanes. |
| `onUploadCsv` | `frontend/src/pages/UploadData.jsx:65` | Multipart upload; shows the summary or the rejection message with the missing columns. |

**Known issue to own:** the *Comparison* page (`ModelComparison.jsx`) still shows older within-subject numbers (93–98%) that the protocol study shows to be inflated. Do not demo it; see hard question 3.

### Skanda Prabhakar: preprocessing and feature extraction *(CONFIRM)*

**Owns:** `preprocess_tuberlin.py`, `sliding_window_extractor.py`, `data_loader.py`.

**Three key design decisions:**
1. **Cut EEG on the fNIRS marker times.** Known issue, found on 6 Dec: the EEG and NIRS files have separate clocks (marker offset {{xd.clock_first_min|f1}}–{{xd.clock_first_max|f1}} s at the start, up to {{xd.clock_max|int}} s later), so the served model's EEG windows are offset from the task. Say this openly if asked; the cross-dataset pipeline cuts each modality on its own markers. It likely explains part of the small EEG contribution.
2. **Physiologically motivated filters:** EEG 0.5–45 Hz (delta to low gamma, no drift or line noise); fNIRS 0.01–0.1 Hz (removes cardiac ~1 Hz and respiration ~0.3 Hz).
3. **Keep identifiers** (`subject_id`, `trial_id`, `window_id`) in every row; without them, trial-level leakage could not be checked.

**Explain this code:**

| Function | Location | What to say |
|---|---|---|
| `load_nirs` | `preprocess_tuberlin.py:138` | Reads oxy/deoxy signals and markers (MATLAB v5 or HDF5 fallback). |
| `load_eeg` | `preprocess_tuberlin.py:178` | Epochs EEG on the NIRS marker times (offset issue: see point 1). |
| `bandpass` | `preprocess_tuberlin.py:51` | Third-order Butterworth, `filtfilt` (zero phase). |
| `eeg_features` | `preprocess_tuberlin.py:97` | Welch band power on 2 s sub-windows, five bands + engagement index; mean, std and slope give 30 × 6 × 3 = 540 features. |
| `fnirs_features` | `preprocess_tuberlin.py:63` | 13 statistics per channel per chromophore give 36 × 13 × 2 = 936 features. |
| `run` | `sliding_window_extractor.py:63` | Windows of configurable length and stride; one CSV row per window. |

---

## 2. Cross-cutting questions and model answers

**Why this approach rather than alternatives?**
With 26 subjects, a feature-based network has few parameters relative to raw-signal CNNs and can be inspected feature by feature. CNN encoders were tested and were significantly worse ({{ablation.S6_cnn.delta|sf3}} to {{ablation.S6_cnn_res.delta|sf3}} macro F1).

**Why these metrics?**
- Macro F1 treats both classes equally.
- AUC is threshold-free.
- Mean ± SD over subjects shows the spread between people.
- The lockbox is used once, to rule out selection bias.

**How did you avoid data leakage?**
- Splits are made by subject.
- Scalers and feature selection are fitted inside each fold.
- An automated audit runs before every fold, and negative tests prove that the audit catches each leak type.
- Per-subject normalisation is label-free.

**What did the ablations show?**
- HbR is essential: {{ablation.S10_no_hbr.delta|sf3}}, p = {{ablation.S10_no_hbr.p|p}}.
- Per-subject normalisation is essential: {{ablation.S10_no_subject_norm.delta|sf3}}, p = {{ablation.S10_no_subject_norm.p|p}}.
- DANN is harmful at λ ≥ 0.5.
- Attention is not better than concatenation ({{ablation.S6_mlp_concat.delta|sf3}}, p = {{ablation.S6_mlp_concat.p|p}}).

**Is the result statistically significant?**
- Above chance: one-sided Wilcoxon over 26 subjects, p = {{served.vs_chance_wilcoxon_p|p}}.
- No variant was significantly better than the baseline.
- The protocol effect (P3 vs P4) is significant for every model and seed.

**What are the limitations?**
- One dataset and a binary task.
- Normalisation needs an unlabeled calibration recording ({{ablation.S10_calibration_norm.delta|sf3}} F1 with 30 windows, not significant).
- 26 subjects give limited statistical power.
- The original headline run folder is missing; a re-run reproduces it.

**Ethics and privacy?**
- The data are a public, anonymised dataset collected with consent [Shin 2018].
- Uploads are processed in memory and not stored.
- The app states that it is not a medical device.
- Workload monitoring of employees would need consent and governance.

**Scalability?**
- Inference takes ~{{demo.predict_ms_median|f0}} ms on CPU, so it is not the bottleneck.
- Raw-file feature extraction (minutes per subject) would need optimisation or streaming for real time.

**What would you do with 3 more months?**
- Few-shot calibration evaluated under a trial-grouped protocol.
- Self-supervised encoders on raw signals.
- A second dataset.
- Online normalisation.

**How does this differ from cited related work?**
- Most hybrid EEG–fNIRS workload studies report within-subject or pooled results [Aghajani 2017; Liu 2017].
- We report audited cross-subject results and measure the protocol gap directly on the same data.

---

## 3. The 16 most likely hard questions (with honest answers)

1. **"63% is barely above chance. Is this useful?"** For the group it is clearly above chance (p = {{served.vs_chance_wilcoxon_p|p}}), and it is a verified number for unseen people. Per person it ranges from {{served.per_subject_worst|pct1}} to {{served.per_subject_best|pct1}}, so it is not yet a reliable individual alarm. We say that explicitly.
2. **"Your class is called HybridCNNLSTM but there is no CNN or LSTM."** The name is a leftover from an earlier design. The served network is two MLP encoders with residual blocks and attention fusion. CNN encoders were tested and were worse. The title's "hybrid" refers to hybrid EEG + fNIRS fusion.
3. **"Your app's Comparison page shows 93–98%. Why do you now say 63%?"** Those are within-subject numbers from windows shuffled across trials. Our protocol study shows that this inflation comes from window overlap: {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}} with shuffled windows vs {{protocol.P4_within_trial_grouped.hybrid_mean|pct1}} with whole trials held out. That page predates the finding and is scheduled to be corrected.
4. **"Per-subject normalisation uses the test subject's data. Isn't that leakage?"** It uses unlabeled feature statistics only, never labels. That corresponds to a short calibration recording in deployment. We measured the realistic version: 30 calibration windows cost {{ablation.S10_calibration_norm.delta|sf3}} F1 (not significant).
5. **"The headline run directory is missing. How can we trust {{served.loso_acc|pct2}}?"** The number (and the {{served.lockbox_acc|pct2}} lockbox result) comes from the frozen evaluation files in the serving bundle. An independent retraining of the same configuration gave {{rerun.BASELINE_loso26.acc|pct2}} (LOSO) and {{rerun.BASELINE_lockbox.acc|pct2}} (lockbox), verified from its predictions.
6. **"The demo shows 84% on Subject 1."** The app runs one checkpoint trained on a fixed subject-grouped split; single-subject accuracy varies widely between people. The 63% LOSO figure averages 26 people with one model per fold.
7. **"`model_config.json` says the served model is a hybrid + random-forest ensemble."** That field is stale. The served model is the hybrid network alone; the RF ensemble was disabled in serving (the Insights page says so). Fixing the field is listed as a cleanup.
8. **"You ran 42 arms. Isn't the best one just luck?"** Yes. That is why the acceptance rule was fixed in advance (+1 SE) and the lockbox was used once. No arm passed, and the final candidate showed no difference on the lockbox (p = {{rerun.D2_vs_base_lockbox_wilcoxon_p|p}}).
9. **"Why not EEGNet or other raw-signal deep learning?"** With 26 subjects, raw-signal models overfit easily. Our CNN variants were significantly worse. Self-supervised pre-training on raw signals is future work.
10. **"SHAP says EEG contributes about 5%. Why keep EEG at all?"** Across subjects, the discriminative signal is mainly haemodynamic. EEG still carries fast dynamics that matter within a session, and dropping EEG more often during training did not help ({{ablation.S7_md_eeg_only.delta|sf3}}, n.s.). We report this honestly rather than claiming fusion gains.
11. **"Git history shows nearly all commits from one person. What did each of you do?"** *(Team to agree on the answer.)* Each member should state their module (Section 1), show its code, and explain one design decision and one bug. If work was done on a shared machine or account, say so plainly.
12. **"Only one dataset. Does it generalise?"** We tested it. A cross-dataset model trained on TU Berlin with the {{xd.n_features|int}} features both datasets share was applied, untouched, to a second real dataset (Stroop, {{xd.stroop_subjects|int}} subjects): {{xd.zs_acc|pct1}} accuracy, at chance (AUC {{xd.zs_auc|f3}}). A model trained on Stroop itself reaches {{xd.ws_lda|pct1}}, so the signal exists there; what is learnt from n-back load does not transfer to Stroop interference. Load estimation is task-specific, and the website now handles such datasets end to end and says which model answered.
13. **"Why drop 2-back? Is that to make the task easier?"** The binary 0- vs 3-back task gives the clearest contrast. Our earlier three-class model reached only {{legacy3.loso_hybrid_acc|pct1}} LOSO accuracy (chance 33%), which we also report.
14. **"Are 26 subjects enough for your significance tests?"** For large effects (protocol inflation, HbR, normalisation), yes. For differences of one or two points, no [Varoquaux 2018], which is why we call them "no detectable difference".
15. **"Is the attention bar feature importance?"** No. A gate shows how strongly an embedding is scaled. SHAP measures influence on the output (fNIRS {{shap.fnirs_share|pct1}}). The app labels the bar accordingly.
16. **"How did you align EEG and fNIRS in Stroop?"** EEG block onsets come from the stimulus events; fNIRS onsets are decoded from the analog sync trace (an edge at each block start and end). A subject is used only if the block spacing agrees on both clocks within 1 s; {{xd.stroop_subjects|int}} of 21 passed (agreement within 0.2 s), and {{xd.stroop_excluded|int}} were excluded rather than guessed.

---

## 4. Pitches (everyone says the same thing)

**60 seconds.**
We estimate whether a person is under low or high mental workload from two brain signals recorded together: EEG, which is fast, and fNIRS, which measures blood oxygenation. The hard part is generalising to someone the model has never seen.

With a leakage-audited, leave-one-subject-out evaluation and a lockbox used once, our dual-stream network reaches {{served.loso_acc|pct1}} on unseen people ({{served.lockbox_acc|pct1}} on the lockbox). That number is reproducible and traceable to saved predictions.

Our main finding explains why papers report much higher numbers. On the same data and models, shuffling overlapping windows inflates accuracy to {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}}; keeping whole trials apart brings it back to {{protocol.P4_within_trial_grouped.hybrid_mean|pct1}}. We built a web application that runs the model and shows every number with its source.

**3 minutes.** Add the following to the 60-second pitch:
1. **Pipeline.** Filters; EEG epoched on fNIRS markers; 10 s windows; 1,476 features.
2. **Model.** Two encoders with sigmoid gates; {{served.n_params|int}} parameters.
3. **Audit.** Every fold is checked; negative tests prove that the audit works.
4. **Campaign.** {{campaign.n_arms|int}} controlled arms with no significant gain; HbR and normalisation are essential.
5. **Explainability.** fNIRS carries {{shap.fnirs_share|pct1}} of the attribution.
6. **Demo.** Live prediction, session trend, upload validation, and evidence pages.
7. **Future.** Calibration, self-supervised encoders, wearables.

---

## 5. Glossary

| Term | Meaning |
|---|---|
| EEG | Electroencephalography: scalp voltages, millisecond resolution |
| fNIRS | Functional near-infrared spectroscopy: blood oxygenation, seconds resolution |
| HbO / HbR | Oxygenated / deoxygenated haemoglobin |
| n-back | Respond when the current item matches the one n steps back; 0-back = low load, 3-back = high load |
| Window | 10 s segment of a trial from which one feature vector is computed |
| LOSO | Leave-one-subject-out cross-validation: train on 25 people, test on the 26th, repeat |
| Lockbox | 8 subjects held back from all development and evaluated once |
| Leakage | Information from the test set reaching training (shared subjects, trials, windows, scaler statistics) |
| One-SE rule | Accept a change only if it beats the baseline by more than one standard error |
| Macro F1 | Mean of per-class F1 scores |
| AUC | Area under the ROC curve |
| Wilcoxon test | Non-parametric paired test over subjects |
| DANN | Domain-adversarial neural network: tries to make features subject-invariant |
| SHAP | Shapley-value attributions of each feature to a prediction |
| Integrated gradients | Attribution by integrating gradients from a baseline to the input |
| Attention gate | Sigmoid weights scaling each modality's embedding |
| Transductive normalisation | Uses unlabeled statistics of the test subject |
| Protocol study | Same data and models; only the train/test split rule changes (P1–P5) |
