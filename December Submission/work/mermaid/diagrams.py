"""Write every Mermaid diagram source and render each to PNG (scale 4) + SVG into assets/figures/.
Run: python work/mermaid/diagrams.py   (from the 'December Submission' folder)"""
import os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "figures"))
os.makedirs(OUT, exist_ok=True)
MMDC = os.path.join(HERE, "node_modules", ".bin", "mmdc.cmd")

INIT = ('%%{init: {"theme":"base","themeVariables":{"fontFamily":"Arial","fontSize":"15px",'
        '"primaryColor":"#e8f1fc","primaryBorderColor":"#257de0","primaryTextColor":"#191919",'
        '"lineColor":"#4d4d4d","secondaryColor":"#fdeee5","tertiaryColor":"#f5f5f5",'
        '"clusterBkg":"#fafafa","clusterBorder":"#9c9c9c","actorBkg":"#e8f1fc","actorBorder":"#257de0",'
        '"noteBkgColor":"#fff7e0","noteBorderColor":"#f2a600"}}}%%\n')

D = {}

D["d_system_architecture"] = """flowchart TB
  subgraph OFF["1. Offline research side (not shipped)"]
    direction LR
    RAW["TU Berlin n-back dataset<br/>26 subjects, raw EEG + fNIRS .mat"] --> PRE["Preprocessing + features<br/>filter, epoch, 10 s windows,<br/>1,476 features"] --> RES["research/ framework<br/>LOSO folds, leakage audit,<br/>campaigns"] --> ARC["outputs/runs/<br/>immutable run archive"]
  end
  subgraph MID["2. Export and serving bundle"]
    direction LR
    EX["export_for_serving.py"] --> SB["serving/ (committed)<br/>model_weights.pt, feature_scaler.pkl,<br/>feature_schema.json, frontend_data/*.json"]
  end
  subgraph APP["3. Frontend UI/UX"]
    direction LR
    API["FastAPI backend :8000<br/>ModelService, DataService,<br/>UploadService, RunsService"] <-->|"REST / JSON"| UI["React + Vite frontend :5173<br/>Overview, Methodology, Assess,<br/>Evidence, Research"] --> USER(["Browser user"])
  end
  ARC --> EX
  SB --> API
  ARC -. "read-only evidence" .-> API
"""

D["d_data_pipeline"] = """flowchart TB
  subgraph SP["Signal processing"]
    direction LR
    A["Raw .mat files<br/>EEG 30 ch @ 200 Hz<br/>fNIRS 36 ch @ 10 Hz"] --> B["Band-pass filters<br/>EEG 0.5-45 Hz<br/>fNIRS 0.01-0.1 Hz"] --> C["Epoch on fNIRS markers<br/>60 s trials, 5 s baseline<br/>modalities aligned"] --> D["Sliding windows<br/>10 s length, 5 s stride<br/>(1 s for dense set)"]
  end
  subgraph FN["Features and normalisation"]
    direction LR
    E["Feature extraction<br/>EEG 540 = 30 ch x 6 x 3<br/>fNIRS 936 = 36 ch x 13 x 2"] --> F["Per-subject z-score<br/>label-free"] --> G["Log compression<br/>EEG log1p,<br/>fNIRS signed log1p"] --> H["Fold-local scalers<br/>fit on train rows only"] --> I["Dual-stream network<br/>Low / High"]
  end
  D --> E
"""

D["d_model_architecture"] = """flowchart LR
  E0["EEG features<br/>540"] --> E1["EEG encoder<br/>Linear 540 to 96, BN, ReLU, Drop 0.5<br/>2 x residual MLP block (96)<br/>Linear 96 to 48"]
  F0["fNIRS features<br/>936 (HbO + HbR)"] --> F1["fNIRS encoder<br/>Linear 936 to 96, BN, ReLU, Drop 0.5<br/>2 x residual MLP block (96)<br/>Linear 96 to 48"]
  E1 --> G["Attention fusion<br/>g_e = sigmoid(W_e [e;f])<br/>g_f = sigmoid(W_f [e;f])<br/>z = FC([g_e e ; g_f f])"]
  F1 --> G
  G --> H["Head<br/>48 to 24 to 2<br/>Drop 0.6, softmax"] --> O(["P(Low), P(High)"])
  G -.-> V(["gate values: UI modality bar"])
"""


D["d_evaluation_protocol"] = """flowchart TB
  S["26 subjects"] --> SPLIT{"Fixed, seeded split"}
  SPLIT --> DEV["Development pool<br/>18 subjects"]
  SPLIT --> LB["Lockbox<br/>8 subjects<br/>(6, 8, 16, 18, 19, 21, 22, 26)"]
  DEV --> CAMP["18-fold LOSO per candidate<br/>42 arms, paired vs baseline<br/>accept only if gain > 1 SE (0.0184)"]
  CAMP --> AUD{"Leakage audit<br/>before every fold"}
  AUD -- "fail" --> STOP["LeakageError:<br/>run aborted, no score produced"]
  AUD -- "pass" --> SEL["Selected configuration<br/>(baseline retained)"]
  SEL --> L26["Headline: 26-fold LOSO<br/>all subjects"]
  SEL --> LBX["Lockbox: evaluated once,<br/>never used for selection"]
  LB --> LBX
"""

D["d_use_case"] = """flowchart LR
  R(["Researcher"])
  P(["Presenter / visitor"])
  U(["Analyst with recordings"])
  subgraph SYS["Cognitive-load estimation system"]
    UC1(["Run leakage-audited LOSO experiment"])
    UC2(["Verify a run from saved predictions"])
    UC3(["Export frozen model to serving bundle"])
    UC4(["Run live prediction on a demo window"])
    UC5(["View session workload trend"])
    UC6(["Upload feature CSV or raw .mat files"])
    UC7(["Inspect metrics, SHAP, attention, run archive"])
    UC8(["Export prediction report (PDF/PNG/JSON)"])
  end
  R --> UC1
  R --> UC2
  R --> UC3
  P --> UC4
  P --> UC5
  P --> UC7
  U --> UC6
  U --> UC8
  UC4 -. "includes" .-> UC8
"""

D["d_class_backend"] = """classDiagram
  direction LR
  class FastAPIApp {
    +GET /api/health
    +GET /api/model/metrics
    +POST /api/predict
    +POST /api/predict/session
    +POST /api/predict/upload
    +POST /api/predict/upload_mat
    +GET /api/runs/(run_id)/...
  }
  class ModelService {
    -model : HybridCNNLSTM
    -scaler : feature_scaler.pkl
    +predict_single(features) dict
    +predict_batch(features_list) list
  }
  class DataService {
    +list_subjects() list
    +get_session(subject_id, trial_id) dict
    +get_window(subject_id, window_index) dict
    +metrics() dict
    +shap() dict
    +attention() dict
  }
  class UploadService {
    +validate_columns(columns) list
    +preprocess(df) ndarray
  }
  class RunsService {
    +list_runs() list
    +get_run(run_id) dict
    +experiments(run_id) list
    +predictions(run_id, limit, offset) dict
  }
  class HybridCNNLSTM {
    +eeg_encoder : ModalityMLP
    +fnirs_encoder : ModalityMLP
    +fusion : AttentionFusion
    +head : Sequential
    +forward(eeg, fnirs) logits
    +attention_gates(eeg, fnirs) gates
  }
  class ModalityMLP {
    +input_proj
    +blocks : ResMLPBlock x2
    +output_proj
  }
  class AttentionFusion {
    +gate_eeg
    +gate_fnirs
    +forward(eeg, fnirs)
    +gate_values(eeg, fnirs)
  }
  class ResMLPBlock
  FastAPIApp --> ModelService
  FastAPIApp --> DataService
  FastAPIApp --> UploadService
  FastAPIApp --> RunsService
  ModelService *-- HybridCNNLSTM
  HybridCNNLSTM *-- "2" ModalityMLP
  HybridCNNLSTM *-- AttentionFusion
  ModalityMLP *-- "2" ResMLPBlock
"""

D["d_class_research"] = """classDiagram
  direction LR
  class datamod {
    +split_dev_lockbox(subjects, n_lockbox, seed)
    +loso_folds(ds, pool_subjects, val_fraction, seed)
    +scale_fold(ds, fold)
  }
  class leakage {
    +check_subject_disjoint(ds, fold)
    +check_trial_disjoint(ds, fold)
    +check_window_disjoint(ds, fold)
    +check_duplicate_rows(ds, fold)
    +check_scaler_fit_rows(fold, scaled)
    +check_heldout_excluded(ds, fold)
    +audit_fold(ds, fold, scaled)
    +audit_dataset(ds)
  }
  class LeakageError
  class train {
    +train_fold(spec, schema, n_classes, split, seed)
    +predict(model, eeg, fnirs)
    +modality_gates(model, eeg, fnirs)
  }
  class metrics {
    +compute_metrics(y_true, y_pred, y_prob, n_classes)
    +per_subject_metrics(df, ...)
    +aggregate_folds(per_subject)
  }
  class verify_run {
    +verify(run_dir)
  }
  class DualStreamNet
  datamod --> leakage : folds audited by
  leakage ..> LeakageError : raises
  train --> DualStreamNet : trains
  train --> metrics : scored by
  verify_run --> metrics : recomputes with
"""

D["d_seq_live_prediction"] = """sequenceDiagram
  actor User
  participant UI as React frontend
  participant API as FastAPI backend
  participant DS as DataService
  participant MS as ModelService
  User->>UI: open Live Prediction, choose subject + window
  UI->>API: GET /api/demo/subjects
  API->>DS: list_subjects()
  DS-->>API: subjects from demo_samples.json
  API-->>UI: JSON
  User->>UI: Run prediction
  UI->>API: POST /api/predict?version=binary
  API->>DS: get_window(subject_id, window_index)
  DS-->>API: 1,476 features + true label
  API->>MS: predict_single(features)
  MS->>MS: per-subject norm, log, scaler, forward pass
  MS-->>API: label, probabilities, attention gates, confidence
  API-->>UI: PredictResponse
  UI-->>User: report: verdict, probabilities, modality bar
"""

D["d_seq_upload"] = """sequenceDiagram
  actor Analyst
  participant UI as Upload page
  participant API as FastAPI backend
  participant US as UploadService
  participant MS as ModelService
  Analyst->>UI: choose CSV of extracted features
  UI->>API: POST /api/predict/upload (multipart)
  API->>US: validate_columns(columns)
  alt required columns missing
    US-->>API: list of missing columns
    API-->>UI: 422 with explicit error
  else schema valid
    US->>US: preprocess(df): nan_to_num, per-subject z-score<br/>(global fallback flagged if no subject_id), log, scaler
    US-->>API: feature matrix
    API->>MS: predict_batch(rows)
    MS-->>API: per-row labels + probabilities
    API-->>UI: predictions + normalisation mode
  end
"""

D["d_deployment"] = """flowchart LR
  subgraph LAPTOP["Demo laptop (Windows 11)"]
    direction TB
    subgraph PY["Python 3.12 venv"]
      UV["uvicorn main:app<br/>port 8000"]
      BUNDLE[("serving/ bundle<br/>weights, scaler, JSON")]
      RUNS[("outputs/runs/<br/>optional evidence")]
      UV --> BUNDLE
      UV -.-> RUNS
    end
    subgraph NODE["Node.js"]
      VITE["Vite dev server<br/>port 5173 (proxy /api to 8000)"]
    end
    BROWSER["Chromium / Edge"]
    BROWSER -->|"http://localhost:5173"| VITE
    VITE -->|"/api/*"| UV
  end
"""

for name, body in D.items():
    src = os.path.join(HERE, name + ".mmd")
    open(src, "w", encoding="utf-8").write(INIT + body)
    for ext, extra in [("png", ["-s", "4", "-b", "white"]), ("svg", ["-b", "white"])]:
        subprocess.run([MMDC, "-i", src, "-o", os.path.join(OUT, f"{name}.{ext}"), "-p",
                        os.path.join(HERE, "puppeteer.json"), "-w", "1600"] + extra, check=True, capture_output=True)
    print("rendered", name)
