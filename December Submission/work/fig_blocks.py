def fig_system():
    fig, ax = plt.subplots(figsize=(10, 6.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")
    band(ax, 0.1, 4.3, 9.8, 2.0, "1  Offline research side (not shipped with the app)")
    xs, w, y, h = [0.3, 2.75, 5.2, 7.65], 2.1, 4.45, 1.3
    labels = ["TU Berlin n-back data\n26 subjects\nraw EEG + fNIRS .mat",
              "Preprocessing\nfilter, epoch, 10 s windows\n1,476 features / window",
              "research/ framework\nLOSO folds, leakage audit\n58 configurations",
              "outputs/runs/\nimmutable run archive\nmetrics, predictions"]
    for x, t in zip(xs, labels): box(ax, x, y, w, h, t, fs=8.5)
    for a_, b_ in zip(xs[:-1], xs[1:]): arrow(ax, (a_ + w, y + h / 2), (b_, y + h / 2))
    band(ax, 0.1, 2.2, 9.8, 1.85, "2  Export and serving bundle (committed to git)")
    box(ax, 7.65, 2.35, 2.1, 1.25, "export_for_serving.py\nfreeze checkpoint\n+ scaler + schema", ORANGE_SOFT, ORANGE, fs=8.5)
    box(ax, 0.3, 2.35, 6.4, 1.25, "serving/ bundle\nmodel_weights.pt, feature_scaler.pkl, feature_schema.json,\ndemo_samples.json, frontend_data/*.json", ORANGE_SOFT, ORANGE, fs=8.5)
    arrow(ax, (8.7, 4.45), (8.7, 3.6))
    arrow(ax, (7.65, 2.97), (6.7, 2.97))
    band(ax, 0.1, 0.1, 9.8, 1.85, "3  Frontend UI/UX")
    box(ax, 0.3, 0.25, 3.3, 1.25, "FastAPI backend  :8000\nModelService, DataService,\nUploadService, RunsService (30 routes)", AQUA_SOFT, AQUA, fs=8.5)
    box(ax, 4.6, 0.25, 3.3, 1.25, "React + Vite frontend  :5173\nOverview, Methodology, Assess,\nEvidence, Research pages", AQUA_SOFT, AQUA, fs=8.5)
    box(ax, 8.45, 0.5, 1.3, 0.75, "Browser\nuser", GREY_SOFT, MUTED, fs=8.5)
    arrow(ax, (3.6, 0.87), (4.6, 0.87), style="<|-|>"); ax.text(4.1, 1.0, "REST/JSON", ha="center", fontsize=7.5, color=INK2)
    arrow(ax, (7.9, 0.87), (8.45, 0.87))
    arrow(ax, (1.95, 2.35), (1.95, 1.5))
    ax.text(2.05, 1.85, "loaded once at start-up", fontsize=7.5, color=INK2)
    save(fig, "f_system_architecture")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    top = ["Raw recordings\nEEG 30 ch @ 200 Hz\nfNIRS 36 ch @ 10 Hz",
           "Band-pass filtering\nEEG 0.5-45 Hz\nfNIRS 0.01-0.1 Hz",
           "Epoching\non fNIRS markers, 60 s trials\n5 s baseline correction",
           "Sliding windows\n10 s length\n5 s stride (1 s dense)"]
    bot = ["Fold-local scalers\nfit on training\nrows only",
           "Log compression\nEEG log1p\nfNIRS signed log1p",
           "Per-subject z-score\nsubject's own unlabeled\nrows (label-free)",
           "Feature extraction\nEEG 30x6x3 = 540\nfNIRS 36x13x2 = 936"]
    w, h = 2.15, 1.3
    xs = [0.15, 2.6, 5.05, 7.5]
    for x, t in zip(xs, top): box(ax, x, 2.4, w, h, t, fs=8.5)
    for x, t in zip(xs, bot): box(ax, x, 0.45, w, h, t, ORANGE_SOFT, ORANGE, fs=8.5)
    for a_, b_ in zip(xs[:-1], xs[1:]):
        arrow(ax, (a_ + w, 3.05), (b_, 3.05)); arrow(ax, (b_, 1.1), (a_ + w, 1.1))
    arrow(ax, (xs[-1] + w / 2, 2.4), (xs[-1] + w / 2, 1.75))
    ax.text(0.15, 4.12, "Signal processing", fontsize=9.5, fontweight="bold", color=BLUE, va="top")
    ax.text(0.15, 0.32, "Features and normalisation (statistics computed without labels, or on training folds only)  -  output feeds the dual-stream network", fontsize=8.5, color=ORANGE, va="top")
    save(fig, "f_data_pipeline")


