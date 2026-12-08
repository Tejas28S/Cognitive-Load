# Demo video: shot list and captions

- **File:** `demo.mp4` (H.264, 1920 × 1080, 30 fps, no audio; captions burned in on screen).
- **Built by:** `python scripts/record_demo.py`. It drives the running app with Playwright `recordVideo` and transcodes with ffmpeg. Timestamps below come from the last recording (`facts/demo_video.json`).

| Time | Scene | On screen | Caption |
|---|---|---|---|
| 0:00–0:10 | Hook | Title card: project title, team, guide | "Can a model read mental workload from EEG + fNIRS on a person it has never seen?" |
| 0:10–0:26 | Problem | Overview page, then scroll | "Problem: classify Low vs High workload from simultaneous EEG + fNIRS, evaluated on unseen people" / "Headline: honest leave-one-subject-out results, every number traceable" |
| 0:26–0:38 | Method | Methodology page, scroll | "Methodology: subject-held-out evaluation with an automated leakage audit" |
| 0:38–1:00 | Module: live prediction | Predict on a held-out window, scroll through the report | "Module: live prediction on a real held-out 10 s window" / "Class probabilities, ground truth, confidence and modality attention" / "An exportable assessment report for every prediction" |
| 1:00–1:19 | Module: session trend | Play a session | "Module: session trend - the model's load estimate across a whole recording" / "Error lane marks every misclassified window; confidence below" |
| 1:19–1:43 | Module: upload | Valid CSV → predictions; invalid CSV → rejection | "Per-row predictions with a summary" / "A file with missing columns is rejected with the exact list of what is missing" |
| 1:43–2:02 | Evidence | Evaluation Metrics, Model Insights | "Evidence: every metric is recomputed from the run's saved predictions" / "Model insights: per-class recall and modality analysis" |
| 2:02–2:17 | Key result | Result card | Cross-subject accuracy (LOSO and lockbox); protocol-study contrast; "High within-subject scores come from the protocol, not the model" |

Narration is optional. If the team wants a voice-over, read the captions in order: about 330 words fit the 2 min 19 s.
