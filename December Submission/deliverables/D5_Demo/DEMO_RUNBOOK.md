# Demo runbook: ESA, 9 December 2026

This runbook is for the team member driving the demonstration (suggested: Tanisha Mangal on the UI, Tejas MS explaining the backend). Plan about 4 minutes. If anything fails, switch to the video (see [Failure playbook](#failure-playbook)).

## 1. Start the system (one command)

Open PowerShell in the repository folder (`cognitive_load`):

```powershell
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\demo_up.ps1"
```

What it does:

| Step | Detail |
|---|---|
| Backend | `python -m uvicorn main:app --host 127.0.0.1 --port 8000` from `backend\`. It loads `serving\model_weights.pt`, the scaler and the schema once. |
| Frontend | `npm run dev -- --host 127.0.0.1 --port 5173 --strictPort` from `frontend\` |
| Smoke test | `python "December Submission\scripts\demo_check.py"`: 11 checks, must print `ALL PASSED` |
| Logs | `December Submission\work\demo_logs\backend.*.log`, `frontend.*.log` |

Then open **http://127.0.0.1:5173**. API docs are at http://127.0.0.1:8000/docs.

To stop everything:

```powershell
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\demo_down.ps1"
```

No environment variables, Docker or internet connection are needed. The app reads only local files.

Last verified run (this build): all 11 checks passed; median `/api/predict` latency was 8.3 ms on the laptop CPU (50 requests). Source: `facts/demo_check.json`.

## 2. Pre-flight checklist (do this 30 min before the slot)

- [ ] Laptop on charger; power mode set to *Best performance*; notifications off (Focus assist).
- [ ] Close the GPU training jobs and heavy apps (they slowed the raw-`.mat` extraction during testing).
- [ ] `demo_up.ps1` prints `ALL PASSED`.
- [ ] Browser at 100% zoom; screen resolution 1920 × 1080; projector mirrored, not extended.
- [ ] Tabs open in order: Live Prediction, Session Trend, Upload Data, Evaluation Metrics.
- [ ] Sample files ready on the desktop:
  - `December Submission\work\upload_template.csv`: valid CSV (3 rows)
  - `test_data\synthetic\synthetic_09_missing_columns.csv`: invalid CSV, for the rejection demo
  - `data\EEG_01-26_MATLAB\VP001-EEG\cnt_nback.mat` + `data\NIRS_01-26_MATLAB\VP001-NIRS\cnt_nback.mat`: raw-data demo (optional, slow)
- [ ] `deliverables\D5_Demo\demo.mp4` plays offline in the default player.
- [ ] Backup: copy of the repository + `December Submission` folder on a USB drive.

## 3. Demo script (module by module)

| # | Time | Click | Say | Expected output |
|---|---|---|---|---|
| 1 | 0:00 | Home → **Overview** | "The question is whether a model can read workload on a person it has never seen. These are the honest cross-subject numbers." | 62.5% macro F1, 63.1% accuracy, 26 subjects |
| 2 | 0:30 | **Assess → Live Prediction**, choose Subject 1, window W0, **Predict** | "This is a real held-out 10-second window. The backend applies the same preprocessing as training and runs the frozen model." | Probabilities (e.g. High 65%), ground truth, confidence gauge, modality attention bar |
| 3 | 1:10 | Scroll down; **Export** | "Every prediction produces a report. The attention bar shows how the network weighted each modality's embedding. It is not feature importance." | Assessment report, PDF/PNG export |
| 4 | 1:40 | **Assess → Session Trend**, **Play session** (~7 s to load) | "Here is a whole recording. The top lanes are truth and prediction; the black lane marks every error." | Timeline with error lane and confidence trace |
| 5 | 2:20 | **Upload**, choose `upload_template.csv`, **Upload & Predict** | "Batch prediction on extracted features." | Summary + per-row predictions |
| 6 | 2:45 | Upload `synthetic_09_missing_columns.csv` | "A wrong file is rejected with the exact list of missing columns." | *Upload rejected* with the column list |
| 7 | 3:10 | **Evidence → Evaluation Metrics** | "Every number here is recomputed from a run's saved predictions. Nothing is hard-coded." | Metrics of the selected run |
| 8 | 3:40 | *(optional)* **Upload Raw MATLAB**, both `cnt_nback.mat` files | "Dataset creation: raw recordings are filtered, windowed and converted into the 1,476 features on the server." | About 1,970 windows predicted. **Took 4 min 21 s in testing**; start it at the beginning of the demo, or show it in the video. |

**Dataset creation (offline, for questions):** `python preprocess_tuberlin.py` and `python sliding_window_extractor.py` build the feature CSVs from `data\EEG_01-26_MATLAB` and `data\NIRS_01-26_MATLAB` (see Chapter 7 of the report).

### Things to say correctly

- The 63.1% figure evaluates the configuration under 26-fold LOSO, with one model per fold. The app runs one checkpoint trained on a fixed subject-grouped split. The demo subjects were held out from it. The accuracy on one demo subject (for example 84% session accuracy for Subject 1) is **not** a performance estimate.
- The demo uses each demo subject's own feature statistics for normalisation. In deployment this needs a short unlabeled calibration recording.
- Avoid the **Comparison** page in the live demo: it still shows the older inflated within-subject numbers (see QA_PREP.md, hard question 3).

## 4. Failure playbook

| Symptom | Action (in this order) |
|---|---|
| Page shows "Network Error" | Check that the backend window is alive: `curl http://127.0.0.1:8000/api/health`. Run `demo_down.ps1`, then `demo_up.ps1` (about 20 s). |
| Port already in use | `demo_down.ps1` frees ports 8000 and 5173. |
| Frontend blank or white | Hard refresh (Ctrl+Shift+R). Check `work\demo_logs\frontend.err.log`. |
| Model error on predict | Read `work\demo_logs\backend.err.log`. Do not debug live: **switch to the video**. |
| Projector / laptop failure | Play `deliverables\D5_Demo\demo.mp4` from the USB on any machine (2 min 19 s, captions on screen). |
| Raw `.mat` upload too slow | Say it takes several minutes on CPU and move on; the video covers the rest. |
