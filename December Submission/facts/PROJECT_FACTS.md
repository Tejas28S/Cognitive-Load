# PROJECT_FACTS — Cognitive Load Estimation from EEG + fNIRS

Phase 0 output (4 Dec 2026). Every number here is in `facts/results.json` with its source file. Paths are relative to the repository root (`cognitive_load/`).

## Problem and motivation
- **Problem.** Estimate a person's momentary mental workload (Low vs High) from two brain signals recorded at the same time: EEG (electrical, fast) and fNIRS (blood oxygenation, slow).
- **Why it matters.** Workload-aware systems (cockpits, control rooms, adaptive tutoring) need an objective, continuous signal. Questionnaires such as NASA-TLX are retrospective and interrupt the task.
- **Research gap.** Most published EEG/fNIRS workload results use within-subject or random-window splits. With overlapping windows, those splits let near-duplicate windows from the same trial sit on both sides of the split, which inflates accuracy. Few papers report a leakage-audited, subject-independent (LOSO) number with a one-shot lockbox. Few also measure how much of the published gap comes from the protocol alone.

## Objectives (as executed)
1. Build an end-to-end pipeline: raw `.mat` → filtered, epoch-aligned windows → 1,476 features → model.
2. Train a dual-stream EEG + fNIRS network with attention fusion and report an honest cross-subject number (26-fold LOSO + an 8-subject lockbox evaluated once).
3. Audit leakage automatically: assertions run before every fold, plus negative tests that prove the audit fires.
4. Measure, in a controlled study, how the evaluation protocol alone changes accuracy (the main research contribution of this submission).
5. Explain the model (SHAP, attention gate) and ship it as a full-stack demo (FastAPI + React).

## Dataset (TU Berlin / Shin et al. 2018, n-back part)
- 26 subjects; simultaneous EEG (30 ch, 200 Hz) and fNIRS (36 ch, 10 Hz, HbO + HbR). Source: `preprocess_tuberlin.py`.
- Labels: 0-back = Low, 3-back = High (2-back dropped for the binary task). Each trial is 60 s with a 5 s pre-stimulus baseline.
- Per subject in the binary set: 16 trials (8 Low, 8 High) → 416 trials in total.
- **Primary windowing:** 10 s windows, 5 s stride → 11 windows/trial → **4,576 windows** (2,288 per class). Used for the served model.
- **Dense windowing:** 10 s windows, 1 s stride → 51 windows/trial → **21,216 windows**. Used for the protocol-leakage study.

## Preprocessing (`preprocess_tuberlin.py`, `sliding_window_extractor.py`)
- EEG: 3rd-order Butterworth band-pass 0.5–45 Hz (zero-phase `filtfilt`). Epochs are cut on the **fNIRS marker timestamps** so both modalities stay aligned.
- fNIRS: band-pass 0.01–0.1 Hz; baseline correction against the first 5 s.
- EEG features (540 = 30 ch × 6 band features × 3 statistics): Welch band power for delta/theta/alpha/beta/gamma plus an engagement index β/(θ+α), computed on 2 s sub-windows. The mean, standard deviation and slope across sub-windows give the 3 statistics.
- fNIRS features (936 = 36 ch × 13 statistics × 2 chromophores): mean, std, max, min, peak-to-peak, skew, kurtosis, slope, early mean, late mean, late−early, power, AUC.
- Model input pipeline (served): `nan_to_num → per-subject z-score (label-free) → log (EEG log1p, fNIRS signed log1p) → train-only scalers` (`serving/feature_schema.json`).

## Model (served): dual-stream MLP with attention fusion
- Name in code: `HybridCNNLSTM` (`models/architectures.py`). It is not a CNN or LSTM in the served configuration; it is two residual-MLP encoders with attention fusion.
- EEG encoder: 540 → 96 → 2 residual blocks → 48. fNIRS encoder: 936 → 96 → 2 residual blocks → 48.
- Attention fusion: sigmoid gates computed from the concatenated embeddings scale each modality.
- Head: 48 → 24 → 2. Dropout 0.5 (encoders) / 0.6 (head). **245,594 parameters.**
- Training: AdamW lr 3e-4, wd 0.01, batch 16, ≤35 epochs, ReduceLROnPlateau, early stop patience 7, Gaussian input noise 0.05, balanced class weights, checkpoint on validation macro F1.

## Evaluation protocol
- Development split: 18 subjects for selection (18-fold LOSO). Lockbox: subjects [6, 8, 16, 18, 19, 21, 22, 26], evaluated once.
- Headline: 26-fold LOSO over all subjects.
- Acceptance rule: a challenger must beat the baseline by more than one standard error (0.0184 macro F1).
- Leakage audit (`research/leakage.py`): row/subject/trial/window disjointness, no byte-identical rows across splits, scalers fit on train only, held-out subject absent from train/val, finite features, valid labels. A failure raises `LeakageError`. Negative tests: `research/test_leakage.py`.

## Headline results (served model)
| Protocol | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| 26-fold LOSO (4,576 windows) | 63.09 % ± 10.1 | 0.6255 ± 0.104 | 0.6775 ± 0.129 |
| Lockbox, 8 unseen subjects | 63.71 % ± 8.5 | 0.6275 ± 0.093 | 0.6888 ± 0.111 |
| Paired re-run of the same baseline (run b133, recomputed here) | 63.66 % (LOSO) / 64.49 % (lockbox) | 0.6317 / 0.6393 | — |

- Confusion matrix (pooled): Low 1,561 correct / 727 → High; High 1,326 correct / 962 → Low. Recall: Low 68.2 %, High 58.0 %.
- Per-subject accuracy ranges from 44.9 % (S12) to 80.7 % (S17); 4 of 26 subjects score below 50 %.
- Generalisation gap (macro F1): train 0.800, validation 0.636, held-out 0.626.

## Campaign (negative result, rigorously recorded)
- 42 arms (baseline + 41 single-axis variants) on dev-LOSO; none cleared the one-SE bar. A further 15 follow-up candidates also failed. D2, which won the dev screen, lost on the full protocol (paired Wilcoxon p = 0.71 LOSO, 0.31 lockbox; recomputed here). A 5-member deep ensemble cleared only the dev screen; its full protocol was **never run**, so it is not claimed.
- Ablations (Δ dev macro F1 vs 0.6451):
  - Drop HbR: −0.067 (p = 0.014).
  - No per-subject normalisation: −0.075 (p = 0.014).
  - Concatenation instead of attention: −0.016 (p = 0.23).
  - DANN λ = 0.1 / 0.5 / 1.0: −0.027 / −0.048 / −0.067 (p = 0.104 / 0.014 / 0.012).
  - 1D-CNN encoders: −0.090 to −0.166.
  - 66k-parameter narrow model: +0.002 (p = 0.93).

## Explainability
- SHAP (GradientExplainer, 160 held-out windows): fNIRS 94.5 % of |SHAP| (HbR 48.8 %, HbO 45.8 %), EEG 5.5 %.
- Attention gate (served model): EEG 41.1 % / fNIRS 58.9 %. This is a different quantity from SHAP: gate scaling is not attribution.
- Subject-identity probe (chance 0.125): raw 0.013, baseline embedding 0.214, DANN embedding 0.217.

## Protocol-leakage study (new in this submission)
- `scripts/protocol_leakage_study.py`: the same data (21,216 dense windows), the same preprocessing and the same two models under five protocols (P1–P5). See `facts/protocol_study/protocol_study.json`.

## System (modules and files)
| Module | Responsibility | Files |
|---|---|---|
| Data preparation | raw `.mat` → aligned trials → windowed features | `preprocess_tuberlin.py`, `sliding_window_extractor.py`, `data_loader.py` |
| Model | dual-stream MLP + attention fusion (+ inert DANN hooks) | `models/architectures.py`, `research/archs.py` |
| Research framework | LOSO folds, leakage audit, campaigns, run archive, verification | `research/{datamod,leakage,train,metrics,campaign,experiment,runctx,verify_run,report}.py`, `run_campaign.py`, `target_campaign.py`, `finalize_winner.py` |
| Explainability | SHAP / integrated gradients, attention, t-SNE + probe | `research/explain.py`, `explain_model.py`, `visualize_attention.py` |
| Export | freeze model + artifacts into `serving/` | `export_for_serving.py`, `export_research_data.py`, `export_binary_*.py` |
| Backend | FastAPI: predict, session, CSV/MAT upload, metrics, run archive (30 routes) | `backend/main.py`, `model_service.py`, `data_service.py`, `upload_service.py`, `mat_extractor.py`, `runs_service.py` |
| Frontend | React 19 + Vite 8 + Tailwind 4 + Recharts SPA | `frontend/src/{pages,components,lib,api}` |

Tech stack: Python 3.12, PyTorch 2.5 (CUDA), scikit-learn, SciPy, SHAP, pandas/NumPy, FastAPI + Uvicorn + Pydantic, React 19, Vite 8, TypeScript/JSX, Tailwind 4, Recharts, Playwright.
