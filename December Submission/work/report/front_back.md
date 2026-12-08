<!-- ABSTRACT -->
Estimating mental workload from brain signals lets interfaces adapt to their users. This project builds a cognitive load estimator from simultaneous EEG and fNIRS recordings of 26 subjects performing an n-back task. Each 10 s window is described by 1,476 spectral and haemodynamic features and classified as Low or High load by a dual-stream network with attention fusion. Under leakage-audited leave-one-subject-out evaluation the model reaches {{served.loso_acc|pct2}} accuracy on unseen people, confirmed at {{served.lockbox_acc|pct2}} on eight held-back subjects evaluated once.

The design proved robust across {{campaign.n_arms|int}} controlled variants, and ablations show that HbR features and per-subject normalisation are essential. A controlled study on identical data explains why reported accuracies differ: shuffling overlapping windows yields {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}}, while holding out whole trials gives the cross-subject level. A web application serves the model with explanations and full provenance.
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

## Start-up

The application runs on a Windows laptop with Python 3.12 and Node.js; no GPU is needed. From the repository folder, run:

```code
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\demo_up.ps1"
```

The script starts the backend (port 8000) and the frontend (port 5173) and runs a smoke test of every endpoint used in the demonstration. Then open `http://127.0.0.1:5173`; API documentation is at `http://127.0.0.1:8000/docs`. `scripts\demo_down.ps1` stops both servers. The navigation bar gives access to every page in reading order: the landing page briefs the project, and the Dashboard shows the headline cross-subject results.

## Live prediction and session trend

On **Predict → Live Prediction**, choose a demo subject and a window (each a real held-out 10 s segment with its true label) and click **Predict**. The result (Figure [@fig:ui_live2]) shows the predicted class, class probabilities, ground truth, confidence and the modality attention bar, and can be exported as PDF or PNG. On **Predict → Session Trend**, choose a subject and click **Play session** to see the true and predicted load across every window, with misclassified windows marked (Figure [@fig:ui_session]).

![Live prediction result: class probabilities, ground truth and confidence](04b_live_result.png){#fig:ui_live2 width=14}

![Session Trend: predicted load across a subject's windows](05_session.png){#fig:ui_session width=14}

## Uploading data

The Upload page accepts an extracted-feature CSV (1,476 schema columns; **Download CSV Template** gives a correct example), raw TU Berlin `.mat` files, or **Any dataset** (for example Stroop recordings), which is routed to the cross-dataset model and reports which model answered. Files with missing columns are rejected with the exact list of missing columns; otherwise a summary and per-row predictions are shown (Figure [@fig:ui_upload2]).

![Upload result: summary, class distribution and per-row predictions](06b_upload_result.png){#fig:ui_upload2 width=14}

## Research pages

**Research → Model Insights** shows per-class recall, feature-family attributions and the modality analysis. **Research → Evaluation** (Figure [@fig:ui_eval]) recomputes every value from the saved predictions of the archived run selected at the top of the page.

![Evaluation Metrics page, computed from an archived run's predictions](08_evaluation.png){#fig:ui_eval width=14}

## Troubleshooting

Table [@tab:troubleshoot] lists common problems and their fixes.

Table: Common problems and their solutions {#tab:troubleshoot}

| Symptom | Cause and fix |
|---|---|
| Page shows "Network Error" | The backend is not running: run `demo_up.ps1` or check `work\demo_logs\backend.err.log`. |
| Port 8000 or 5173 already in use | Run `demo_down.ps1`, then `demo_up.ps1`. |
| CSV upload rejected | The file lacks schema columns: compare it with the downloaded template. |
| Smoke test fails | The FAIL line names the endpoint and the HTTP error. |
