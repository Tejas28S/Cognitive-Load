# Cross-dataset prediction: instructions and plan

**Goal.** Train on TU Berlin (Shin n-back, 26 subjects) and test, without any tuning, on a *different real dataset*
(Stroop EEG + fNIRS, Chen et al. 2023, 21 subjects). Make the website's "Upload Any Dataset" produce real
predictions for such datasets instead of refusing.

**Why a new model is needed.** The served model consumes 1,476 features tied to TU Berlin's exact montage (30 EEG
electrodes, 36 fNIRS optode pairs). Stroop shares only 14 scalp electrodes and has 20 frontal fNIRS channels without
per-channel positions. The ingestion layer correctly refuses to project Stroop onto the served model (fNIRS coverage 0).
The fix is a second model trained on a **Common Montage Space (CMS)**: features any EEG + fNIRS dataset with standard
10-20 electrodes and prefrontal fNIRS can supply.

## 0. Rules

1. **Additive only.** The served binary and 3-class bundles, their endpoints and their behaviour do not change. The
   existing tests must still pass.
2. **One feature definition, used everywhere.** Training (TU Berlin), offline testing (Stroop) and the live website
   path all call the same functions in `ingestion/common_space.py`. No second implementation.
3. **Stroop is never used for training, tuning or model selection** of the cross-dataset model. It is evaluated once,
   with the final frozen models. (Within-Stroop LOSO is a separate, clearly labelled *reference*, not a selection step.)
4. **No fabricated inputs.** A channel the upload does not contain is never filled in. A dataset that cannot supply the
   CMS refuses with a report, exactly like today.
5. **Assumptions are written down** (in the dataset profile, the results JSON and the docs), not buried in code.
6. Every number reported comes from a saved output file in `outputs/cross_dataset/`.

## 1. Verified facts this plan relies on

| Fact | How verified |
|---|---|
| TU Berlin EEG: 30 channels at 200 Hz; names in `schema/canonical_schema.yaml` (`ch00 = Fp1` …) | `clab` of `cnt_nback.mat` |
| TU Berlin NIRS: 36 channels at 10 Hz with names (`AF7`, `AFp3`, `FCC3`, `PO1` …); 16 are prefrontal (`AF*`, `AFp*`, `AFF*`) | `cnt_nback.oxy.clab`, `mnt_nback.clab` |
| ~~TU Berlin n-back trials are 60 s; NIRS marker times index both EEG and NIRS (same clock)~~ **Corrected during Phase B:** the EEG and NIRS files are on *different clocks*. Each has its own `mrk_nback` with the same 27 session markers, but at different times (VP001: 30.0 s vs 46.56 s; the gap is 12–24 s at the start and grows to ~100–120 s later in the recording). The task part of each session is 40 s (20 stimuli × 2 s). | `mrk_nback.mat` in both folders, `build_log.json` |
| Stroop EEG: 34 channels at 1000 Hz (EEGLAB struct), events `type` 1/2, 64 per subject | `S1.mat`, `S2.mat` |
| Stroop design: 4 blocks × 16 trials × 2 s (= 32 s), 25.8 s rest between blocks, about 30 s rest at the start and end | EEG event latencies |
| Stroop event codes per block: 1, 2, 1, 2 | EEG events of S1, S2 |
| Stroop dataset text says the order is neutral, neutral, incongruent, incongruent (conflicts with the codes) | `Dataset Description.txt` (fNIRS) |
| Stroop fNIRS: 20 channels × 2 wavelengths (785 / 850 nm) raw intensity at 100 Hz; column 2 is an analog sync trace | `yy` cell array of S1 |
| The sync trace has rising edges at block start and end: 4 × 32.4 s blocks (S1: 27.3, 83.5, 139.6, 195.7 s), about 5 s before the EEG onsets with slow drift | edge detection on S1 |

## 1a. Amendments made during execution (data-driven, before any model was trained)

1. **TU Berlin alignment.** Each modality is cut at its *own* session markers, and the two condition sequences must
   match (they do for all 26 subjects). Blocks are the 40 s task part, so there are 7 windows per block and
   26 × 18 blocks × 7 = **3,276 rows** (9 blocks of 0-back and 9 of 3-back per subject, not 16).
   *Side finding:* the original preprocessing (`preprocess_tuberlin.py`, used by the served model) indexes EEG with
   NIRS marker times, so its EEG windows are shifted by 12–120 s from the task. Rule 1 means it is reported, not
   changed here.
2. **Stroop exclusions.** 17 of 21 subjects align (block spacing agrees within 0.2 s on both clocks) → **339 rows**.
   Excluded, never guessed: S5 (EEG file holds 8 s and no events), S14 (fNIRS file is 1,989 s with an unrelated
   sync pattern), S15 (the sync trace has one edge per block, so starts cannot be told from ends), S18 (fNIRS
   recording truncated; the edge pairing is ambiguous).
3. **Block alignment code** lives in `common_space.align_event_and_sync_blocks`, so the builder and the website use
   the same function (rule 2). The builder's output was byte-identical before and after this refactor.
4. **LOSO parallelism.** Folds run in 4 CPU worker processes (the same recipe; about 100 s per fold).

## 2. Common Montage Space (CMS) definition

- **EEG: 14 shared scalp electrodes.** Fp1, Fp2, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2 (present in both
  datasets by name; EOG excluded so eye movements cannot carry the label). The signals are re-referenced to the
  common average of these 14, which removes the datasets' different reference schemes. Features are the existing
  `eeg_features` (5 bands + engagement × mean/std/slope over 2 s sub-windows): 14 × 18 = **252**. Columns are named
  `eeg_<Electrode>_<band>_<stat>`.
- **fNIRS: one prefrontal region.** HbO and HbR are averaged over all prefrontal channels (TU Berlin: the 16 `AF*`
  channels; Stroop: all 20, which cover the prefrontal cortex). The existing `fnirs_features` give 13 statistics per
  chromophore: **26** features, `hbo_PFC_<stat>` and `hbr_PFC_<stat>`.
- **Filtering:** EEG 0.5–45 Hz, fNIRS 0.01–0.1 Hz (3rd-order zero-phase Butterworth). Resampling: EEG to 200 Hz,
  fNIRS to 10 Hz.
- **Windows:** 10 s windows, 5 s stride, locked to task-block onsets (TU Berlin: 40 s task block → 7 windows; Stroop: 32 s
  block → 5 windows). **fNIRS baseline:** the mean of the 5 s just before the window start is subtracted. This one
  rule works for block-locked and continuous windows, so training and the website path are identical.
- **Labels:** TU Berlin 0-back → Low (0), 3-back → High (1); 2-back excluded. Stroop neutral → Low, incongruent →
  High (a modelling assumption: interference as a load proxy).
- **Preprocessing at prediction time:** unchanged from the served model (per-subject label-free z-score → log
  transforms → train-fitted scalers), so `backend/upload_service.py` serves the new bundle with no change.

## 3. Phases (execute in order; each ends with its check)

### Phase A: Shared feature code
- `ingestion/common_space.py`: CMS constants; `select_and_reference_eeg`; `prefrontal_mean`; `extract_cms_windows`
  (block-locked or continuous); `stroop_fnirs_block_onsets` (sync-trace edges); column names.
- Check: unit tests on synthetic signals (shapes, names, CAR mean zero, the baseline rule, the onset decoder).

### Phase B: Build the datasets
- `cross_dataset/build_cms_features.py`: TU Berlin raw → `outputs/cross_dataset/tub_cms.csv`; Stroop raw (read
  from the zips, extracted to `data/stroop_raw/eeg_mat` and `fnirs_mat`, the paths the tests expect) →
  `stroop_cms.csv`, with label column `Cognitive_Load` (primary = event codes) and `label_doc_order` (sensitivity).
- Check: TU Berlin has 26 subjects × 18 blocks × 7 windows = 3,276 rows; Stroop has up to 21 × 4 × 5 = 420 rows
  (17 subjects, 339 rows after the logged exclusions; see §1a); no NaN; classes balanced. **Result: passed.**

### Phase C: TU Berlin evaluation of the CMS model
- `cross_dataset/train_cms.py --loso`: 26-fold LOSO on TU Berlin with the served recipe (dual-stream MLP + attention,
  AdamW 3e-4, wd 0.01, batch 16, ≤ 35 epochs, plateau halving 4, early stop 7, input noise 0.05, class weights,
  validation = 20% of the training subjects), seeds 42, 7 and 123. Leakage checks per fold (subject-disjoint, scalers
  fitted on training rows only). A linear baseline (shrinkage LDA) under the same folds.
- Output: `outputs/cross_dataset/tub_loso.json` (per-subject and mean accuracy, F1, AUC). It shows the cost of the
  reduced feature space against the served model's 63.1%.

### Phase D: Final model + serving bundle
- `train_cms.py --final`: train on all 26 subjects (subject-grouped 20% validation for early stopping), seeds 42, 7
  and 123, plus the LDA. Export the seed-42 network as `serving_common/` (`model_config.json`, `model_weights.pt`,
  `feature_scaler.pkl`, `feature_schema.json` with the CMS columns and a `cms` block, `label_map.json`,
  `upload_template.csv`). The other seeds are kept in `outputs/cross_dataset/models/` for the evaluation.
- Check: `ModelService` and `UploadService` load the bundle unchanged; predictions on TU Berlin rows match the
  training-time predictions.

### Phase E: Zero-shot test on Stroop (once)
- `cross_dataset/eval_stroop.py`: apply the frozen final models (3 seeds + LDA) to all Stroop subjects. Metrics:
  pooled and per-subject accuracy, macro F1, ROC-AUC, Wilcoxon one-sided test of per-subject accuracy against 0.5,
  and a binomial test on pooled windows.
- Sensitivity: the same models scored against the documented block order.
- Reference ceiling (not used for any choice): within-Stroop LOSO (21 folds) with the same architecture and with LDA.
- Output: `outputs/cross_dataset/stroop_zero_shot.json` + per-subject CSV + a figure.

### Phase F: Website integration
- `backend/main.py`: register `common` → `serving_common` (only if the folder exists). `/api/predict/universal`
  accepts `version=auto`: try the full-montage model first; if it refuses for coverage, try the CMS model; return
  which model answered (`model_used`, `routing`) and the coverage. Explicit `binary` / `3class` behave as before.
- `ingestion/pipeline.py`: a CMS path for the `common` bundle (raw signals → `common_space` → same preprocessing
  → model), with labels from events when available, fNIRS onsets from the sync trace when the profile says so,
  refusal if any of the 14 electrodes or the prefrontal fNIRS is missing.
- Profiles: `schema/datasets/stroop.yaml` gets `cms` settings (prefrontal = all 20, sync decoding validated, block
  length, label-order note); `tu_berlin.yaml` gets the prefrontal channel list.
- Frontend: Upload Any Dataset sends `version=auto` and shows the model used, the coverage verdict, the number of
  windows and the accuracy against the file's own labels.
- Check: upload Stroop S1 (EEG + fNIRS `.mat`) through the API → predictions from the CMS model; a TU Berlin pair →
  the full-montage model, as before; an incomplete file → a clear refusal.

### Phase G: Tests and docs
- `tests/test_common_space.py` (feature definition, onset decoding, bundle loading, routing, refusal when electrodes
  are missing). Full test suite passes.
- `docs/adding_a_new_dataset.md`: section "Making a dataset predictable via the Common Montage Space".
- `docs/CROSS_DATASET_RESULTS.md`: what was done, results, assumptions, limitations.

### Phase H: Submission documents (if results are complete)
- Add the result to `December Submission` facts, a short subsection in report chapter 8 (v3), one Q&A entry, and STATUS /
  BUILD_LOG lines. Rebuild the report and run the format and consistency checks.

## 3a. Execution status (6 Dec 2026): all phases A–H done

- **A–B:** CMS code plus tables. 3,276 TU Berlin rows and 339 Stroop rows; no NaN; balanced classes.
- **C:** TU Berlin LOSO. Network 66.7% (3 seeds); LDA 68.0%.
- **D:** `serving_common/` exported (seed 42) and loaded by the unchanged services.
- **E:** Stroop zero-shot. 50.4% (chance); within-Stroop LDA reference 63.4%.
- **F:** live API checks passed:
  - Stroop routes to the CMS model;
  - a TU Berlin pair goes to the full-montage model;
  - an EEG-only upload is refused.
- **G:** tests pass. Results are in `docs/CROSS_DATASET_RESULTS.md`.
- **H:** report v3, Q&A, facts, STATUS and BUILD_LOG updated.

## 4. Expected outcome and how to report it

Stroop interference is a weaker, different manipulation than 0- vs 3-back, each subject has only 2 blocks per class,
and the block order is fixed, so accuracy near chance is plausible. Whatever the result, it is reported as measured,
with the per-subject spread, the label-order sensitivity and the within-Stroop reference. The engineering result (a
website that gives real, traceable predictions on a second dataset) stands on its own.
