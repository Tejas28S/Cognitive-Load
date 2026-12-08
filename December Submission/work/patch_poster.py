p='scripts/build_poster.py'; s=open(p,encoding='utf-8').read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]; s=s.replace(a,b)
R(".head {{ display: flex; height: 40mm; gap: 1.5mm; }}", ".head {{ display: flex; height: 47mm; gap: 1.5mm; }}")
R(".band h1 {{ margin: 0 0 2.5mm; font-size: 40pt; line-height: 1.08; letter-spacing: 0.2pt; }}", ".band h1 {{ margin: 0 0 2mm; font-size: 44pt; line-height: 1.04; }}")
R(".band p {{ margin: 0; font-size: 17pt; font-weight: bold; letter-spacing: 1pt; line-height: 1.35; }}", ".band p {{ margin: 0; font-size: 16pt; font-weight: bold; letter-spacing: 1pt; line-height: 1.3; }}")
R(".pill {{ border-radius: 30mm; color: #fff; font-weight: bold; font-size: 22pt; text-align: center; padding: 3.2mm 0; letter-spacing: 0.5pt; }}", ".pill {{ border-radius: 30mm; color: #fff; font-weight: bold; font-size: 24pt; line-height: 1.05; text-align: center; padding: 2.2mm 4mm; }}")
R("ul {{ margin: 0; padding-left: 6mm; font-size: 16pt; line-height: 1.28; }}", "ul {{ margin: 0; padding-left: 5.5mm; font-size: 16pt; line-height: 1.2; }}")
R("li {{ margin-bottom: 1.1mm; }}", "li {{ margin-bottom: 0.6mm; }}")
R(".col {{ padding: 0 4.5mm; display: flex; flex-direction: column; gap: 2.5mm; min-height: 0; }}", ".col {{ padding: 0 3.5mm; display: flex; flex-direction: column; gap: 2mm; min-height: 0; }}")
R(".page {{ width: 420mm; height: 297mm; padding: 7mm 9mm 6mm; display: flex; flex-direction: column; }}", ".page {{ width: 420mm; height: 297mm; padding: 6mm 8mm 5mm; display: flex; flex-direction: column; }}")
R(".cols {{ flex: 1; display: grid; grid-template-columns: 1fr 1fr 1fr; margin-top: 4mm; min-height: 0; }}", ".cols {{ flex: 1; display: grid; grid-template-columns: 1fr 1fr 1fr; margin-top: 3mm; min-height: 0; overflow: hidden; }}")
R(".person img, .ph {{ width: 100%; aspect-ratio: 3/4;", ".person img, .ph {{ width: 100%; aspect-ratio: 1/1;")
R(".person {{ text-align: center; font-size: 11pt; }}", ".person {{ text-align: center; font-size: 10pt; line-height: 1.1; }}")
# trimmed content
R('''   {ul(["Mental workload is measured by questionnaires after the task; brain signals could track it continuously.",
        "Task: classify Low (0-back) vs High (3-back) load from simultaneous EEG + fNIRS, for a person the model has never seen.",
        "Scope: TU Berlin n-back data, 26 subjects; research pipeline + web demo."])}''','''   {ul(["Classify Low (0-back) vs High (3-back) mental workload from simultaneous EEG + fNIRS \u2013 for a person the model has never seen",
        "Scope: TU Berlin n-back data (26 subjects); research pipeline + web demo"])}''')
R('''   {ul(["No 42-arm variant beat the baseline by +1 SE; HbR and per-subject normalisation essential",
        "Within-subject {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}} (shuffled) vs {{protocol.P4_within_trial_grouped.hybrid_mean|pct1}} (trial-grouped)"])}''','''   {ul(["No 42-arm variant beat the baseline by +1 SE; HbR features and per-subject normalisation are essential"])}''')
R('''   {ul(["1,476 features / 10 s window (540 EEG band-power, 936 fNIRS HbO + HbR)",
        "Two MLP encoders + sigmoid gates; AdamW, early stop on held-out-subject F1",
        "Python, PyTorch, scikit-learn, FastAPI, React"])}''','''   {ul(["1,476 features per 10 s window \u2192 two MLP encoders + sigmoid attention gates",
        "Python, PyTorch, scikit-learn, FastAPI, React"])}''')
R('''   {ul(["Offline research framework \u2192 frozen serving bundle \u2192 demo app",
        "FastAPI backend (CPU, ~{{demo.predict_ms_median|f1}} ms per prediction) + React frontend",
        "Modules: data prep, research framework, model, explainability, export, backend, frontend"])}''','''   {ul(["Research framework \u2192 frozen serving bundle \u2192 demo app",
        "FastAPI on CPU (~{{demo.predict_ms_median|f0}} ms per prediction) + React frontend"])}''')
R('''   <div class="key">Honest cross-subject accuracy is <b>{{served.loso_acc|pct1}}</b> (lockbox <b>{{served.lockbox_acc|pct1}}</b>); high within-subject numbers come from the protocol, not the model.</div>''','''   <div class="key">{KEY}</div>''')
R('''   {ul(["Discriminative signal is mainly haemodynamic: fNIRS {{shap.fnirs_share|pct0}} of SHAP attribution",
        "Future: few-shot calibration, self-supervised raw-signal encoders, wearable real-time use",
        "Applications: operator monitoring, adaptive interfaces, any windowed-sensor evaluation"])}''','''   {ul(["Signal is mainly haemodynamic: fNIRS {{shap.fnirs_share|pct0}} of SHAP attribution",
        "Future: few-shot calibration, self-supervised encoders, wearables",
        "Uses: operator monitoring, adaptive interfaces"])}''')
R('''    body = f"""''','''    KEY = T("Honest cross-subject accuracy is <b>{{served.loso_acc|pct1}}</b> (lockbox <b>{{served.lockbox_acc|pct1}}</b>); high within-subject numbers come from the protocol, not the model.")
    body = f"""''')
open(p,'w',encoding='utf-8').write(s); print('ok')
