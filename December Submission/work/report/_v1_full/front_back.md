<!-- ABSTRACT -->
Estimating mental workload from brain signals could let interfaces adapt to their users, but published accuracies vary widely and are hard to compare. This project builds a cognitive load estimator from simultaneous EEG and fNIRS recordings of 26 subjects performing an n-back task. Each 10 s window is described by 1,476 spectral and haemodynamic features and classified as Low or High load by a dual-stream network with attention fusion. Under leakage-audited leave-one-subject-out evaluation, the model reaches {{served.loso_acc|pct2}} accuracy, and {{served.lockbox_acc|pct2}} on eight held-back subjects evaluated once.

None of {{campaign.n_arms|int}} controlled variants improves on this significantly, while HbR features and per-subject normalisation prove essential. A controlled study on identical data shows that shuffling overlapping windows inflates accuracy to {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}}, whereas holding out whole trials returns it to the cross-subject level. A web application serves the model with explanations and full provenance.
<!-- END ABSTRACT -->

# Appendix A: Definitions, Acronyms and Abbreviations

| Term | Meaning |
|---|---|
| AdamW | Adam optimiser with decoupled weight decay |
| ANOVA | Analysis of variance |
| API | Application programming interface |
| AUC | Area under the (ROC) curve |
| BCI | Brain–computer interface |
| BN | Batch normalisation |
| CNN | Convolutional neural network |
| CPU / GPU | Central / graphics processing unit |
| CSV | Comma-separated values |
| DANN | Domain-adversarial neural network |
| EEG | Electroencephalography |
| F1 (macro) | Unweighted mean of the per-class F1 scores |
| fNIRS | Functional near-infrared spectroscopy |
| FR / NFR | Functional / non-functional requirement |
| HbO / HbR | Oxygenated / deoxygenated haemoglobin |
| HLD / LLD | High-level / low-level design |
| IG | Integrated gradients |
| JSON | JavaScript Object Notation |
| LDA | Linear discriminant analysis |
| LOSO | Leave-one-subject-out cross-validation |
| Lockbox | Subjects held back from all development and evaluated once |
| MCC | Matthews correlation coefficient |
| MLP | Multi-layer perceptron |
| n-back | Working-memory task: respond when the current item matches the one n steps back |
| NASA-TLX | NASA Task Load Index questionnaire |
| PRS | Project requirements specification |
| REST | Representational state transfer |
| ROC | Receiver operating characteristic |
| SE | Standard error |
| SHAP | SHapley Additive exPlanations |
| SVM | Support vector machine |
| Window | A 10 s segment of a trial from which one feature vector is computed |

# Appendix B: User Manual

## Requirements and start-up

The application runs on a Windows laptop with Python 3.12 and Node.js installed; no GPU is needed. From the repository folder, run:

```code
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\demo_up.ps1"
```

The script starts the backend on port 8000 and the frontend on port 5173. It then runs the smoke test, which checks every endpoint used in the demonstration and prints PASS or FAIL for each. When all checks pass, open `http://127.0.0.1:5173` in a browser. Interactive API documentation is at `http://127.0.0.1:8000/docs`. To stop both servers, run `scripts\demo_down.ps1`.

## Home and overview

![Home page: the project in one sentence, with links to the research and the live demo](01_home.png){#fig:ui_home width=15}

The home page (Figure [@fig:ui_home]) introduces the project. The navigation bar at the top gives access to every page. The **2-class / 3-class** switch selects the served model; the 2-class model is the one described in this report. The Overview page (Figure [@fig:ui_overview]) shows the headline cross-subject numbers and links to the dashboard and the live demonstration.

![Overview page with the headline LOSO results](02_overview.png){#fig:ui_overview width=15}

## Live prediction

![Live Prediction page before running a prediction](04a_live_before.png){#fig:ui_live1 width=15}

1. Open **Assess → Live Prediction** (Figure [@fig:ui_live1]).
2. Choose a demo subject and a window. Each window is a real held-out 10 s segment, and its true label is shown in the list.
3. Click **Predict**.

![Prediction result: class probabilities, ground truth and confidence](04b_live_result.png){#fig:ui_live2 width=15}

The result (Figure [@fig:ui_live2]) shows the predicted class, the probability of each class and the ground truth. Below it, the confidence gauge, the margin between the two classes, the entropy and the modality attention bar are shown (Figure [@fig:ui_live3]). The attention bar shows how strongly the network weighted each modality's representation; as explained in Chapter 8, it is not a measure of feature importance. The assessment report can be exported as PDF or PNG with the **Export** button.

![Confidence, modality attention and the exportable assessment report](04c_live_report.png){#fig:ui_live3 width=15}

## Session trend

![Session Trend: predicted load across every window of a subject, with errors marked](05_session.png){#fig:ui_session width=15}

On **Assess → Session Trend**, choose a subject and click **Play session**. The timeline (Figure [@fig:ui_session]) shows the true load, the predicted load, a lane that marks every misclassified window, and the model's confidence. Hover over the timeline to inspect a single window.

## Uploading data

![Upload page with the three upload modes](06a_upload.png){#fig:ui_upload1 width=15}

The Upload page (Figure [@fig:ui_upload1]) accepts three kinds of input:

- **Upload Extracted CSV:** one row per window with the 1,476 feature columns of the feature schema, plus optional `subject_id` and label columns. Click **Download CSV Template** for a correctly formatted example.
- **Upload Raw MATLAB (.mat):** an EEG file and a NIRS file of the TU Berlin format; the server extracts the features itself.
- **Upload Any Dataset (Universal):** an experimental mode for other datasets, which reports how the inputs were mapped.

If required columns are missing, the upload is rejected with the exact list of missing columns. Otherwise a summary and a table of per-row predictions are shown (Figure [@fig:ui_upload2]). Each row can be opened as a full report.

![Upload result: summary, class distribution and per-row predictions](06b_upload_result.png){#fig:ui_upload2 width=15}

## Model insights and evaluation

![Model Insights: configuration comparison and per-class recall](07_insights.png){#fig:ui_insights width=15}

**Evidence → Model Insights** (Figure [@fig:ui_insights]) compares configurations and shows per-class recall, feature-family attributions and the modality analysis. **Evidence → Evaluation Metrics** (Figure [@fig:ui_eval]) reads every number from an archived run. Select a run in the **Evaluation run** list at the top. Each value on the page is recomputed from that run's saved predictions. The default selection is the most recent confirmation run; the served model's frozen numbers are on the Overview and Model Insights pages.

![Evaluation Metrics page, computed from an archived run's predictions](08_evaluation.png){#fig:ui_eval width=15}

## Troubleshooting

Table [@tab:troubleshoot] lists common problems and how to resolve them.

Table: Common problems and their solutions {#tab:troubleshoot}

| Symptom | Cause and fix |
|---|---|
| Page shows "Network Error" | The backend is not running. Run `demo_up.ps1`, or check `work\demo_logs\backend.err.log`. |
| Port 8000 or 5173 already in use | Run `demo_down.ps1`, then `demo_up.ps1` again. |
| CSV upload rejected | The file does not have the 1,476 schema columns. Download the template and compare. |
| Smoke test fails | Read the FAIL line; it names the endpoint and the HTTP error. |
