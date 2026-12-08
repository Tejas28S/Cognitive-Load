"""
make_figures.py - every chart and block diagram used by the report, paper, poster and deck.
Data come ONLY from facts/results.json (built by build_facts.py).  Output: assets/figures/*.png (300 dpi)
and *.pdf (vector) - one consistent style.

Palette: the dataviz skill's validated reference palette (light mode):
  blue #257de0 (slot 1), orange #f47230 (slot 2), aqua #00b894 (slot 3); neutral greys for context.
Static print figures: direct labels instead of hover; one axis per chart; recessive grid.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.normpath(os.path.join(HERE, ".."))
OUT = os.path.join(SUB, "assets", "figures")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(SUB, "facts", "results.json"), encoding="utf-8"))
F = {f["id"]: f["value"] for f in R["facts"]}
T = R["tables"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
BLUE_SOFT, ORANGE_SOFT, AQUA_SOFT, GREY_SOFT = "#e8f1fc", "#fdeee5", "#e0f7f1", "#f3f3f3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ block-diagram helpers
def box(ax, x, y, w, h, text, fc=BLUE_SOFT, ec=BLUE, fs=9, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h / 2 + 0.11 * (len(lines) - 1) * fs / 9, lines[0], ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - 0.11 * fs / 9, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs - 1, color=INK2, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold_first else None)


def arrow(ax, p, q, style="-|>", ls="-", color="#4d4d4d", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.2, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def band(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#fafafa", ec=MUTED, lw=1, ls="--"))
    ax.text(x + 0.08, y + h - 0.08, label, ha="left", va="top", fontsize=9, fontweight="bold", color=INK2)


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
    ax.text(2.05, 2.03, "loaded once at start-up", fontsize=7, color=INK2, va="center")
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


def fig_protocol_schematic():
    """Five protocols drawn as which windows go to test (orange) vs train (blue) for 2 subjects x 4 trials."""
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8))
    rng = np.random.default_rng(3)
    names = ["P1  Pooled,\nshuffled windows", "P2  Pooled,\ntrial-grouped", "P3  Within-subject,\nshuffled windows",
             "P4  Within-subject,\ntrial-grouped", "P5  Leave-one-\nsubject-out"]
    nw = 12
    for k, ax in enumerate(axes):
        ax.set_xlim(-0.5, nw - 0.5); ax.set_ylim(-0.7, 8.2); ax.axis("off"); ax.set_title(names[k], fontsize=9)
        for s in range(2):
            for t in range(4):
                row = s * 4.4 + t
                for wi in range(nw):
                    if k == 0: test = rng.random() < 0.2
                    elif k == 1: test = (s, t) in [(0, 1), (1, 3)]
                    elif k == 2: test = (s == 0) and rng.random() < 0.2
                    elif k == 3: test = (s == 0) and t == 2
                    else: test = s == 0
                    used = not (k in (2, 3) and s == 1)
                    c = (ORANGE if test else BLUE) if used else "#ececec"
                    ax.add_patch(plt.Rectangle((wi - 0.45, row - 0.4), 0.9, 0.8, color=c, lw=0))
            ax.text(-0.9, s * 4.4 + 1.5, f"S{s+1}", ha="right", va="center", fontsize=8, color=INK2)
    fig.text(0.5, -0.02, "Each cell is one 10 s window (adjacent cells overlap by 9 s); each row is one trial.   "
             "Blue = training,  orange = test,  grey = not used in that subject's model.", ha="center", fontsize=8.5, color=INK2)
    save(fig, "f_protocol_schematic")


# ------------------------------------------------------------------ data charts
def fig_confusion():
    cm = np.array(F["served.confusion_matrix"]); pct = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.grid(False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd"])
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]*100:.1f} %", ha="center", va="center", fontsize=11,
                    color="white" if pct[i, j] > 0.6 else INK, fontweight="bold")
    ax.set_xticks([0, 1], ["Low", "High"]); ax.set_yticks([0, 1], ["Low", "High"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Pooled 26-fold LOSO ({cm.sum():,} windows)")
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "f_confusion_matrix")


def fig_per_subject():
    ps = sorted(T["per_subject_served"], key=lambda r: -r["acc"])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(ps)); acc = [r["acc"] * 100 for r in ps]
    cols = [BLUE if a >= 50 else ORANGE for a in acc]
    ax.bar(x, acc, color=cols, width=0.7)
    ax.axhline(50, color=INK2, lw=1, ls="--"); ax.text(len(ps) - 0.4, 51, "chance 50 %", ha="right", fontsize=8, color=INK2)
    m = F["served.loso_acc"] * 100
    ax.axhline(m, color=INK, lw=1); ax.text(len(ps) - 0.4, m + 1, f"mean {m:.2f} %", ha="right", fontsize=8, color=INK)
    ax.set_xticks(x, [f"S{r['subject']}" for r in ps], fontsize=8); ax.set_ylim(30, 90); ax.set_ylabel("Held-out accuracy (%)")
    ax.set_title("Per-subject accuracy, 26-fold LOSO (served model)  -  orange: below chance")
    ax.grid(axis="x", visible=False)
    save(fig, "f_per_subject")


def fig_campaign():
    lb = sorted(T["leaderboard"], key=lambda r: r["f1"])
    base = next(r for r in lb if r["arm"] == "A0_baseline")["f1"]
    fig, ax = plt.subplots(figsize=(7.5, 8.2))
    y = np.arange(len(lb))
    ax.axvspan(base - 0.0184, base + 0.0184, color=GREY_SOFT, zorder=0)
    ax.axvline(base, color=INK, lw=1)
    for i, r in enumerate(lb):
        c = INK if r["arm"] == "A0_baseline" else (BLUE if r["f1"] >= base else ORANGE)
        ax.plot([base, r["f1"]], [i, i], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(r["f1"], i, "o", ms=5, color=c)
    ax.set_yticks(y, [r["arm"].replace("_", " ") for r in lb], fontsize=7.5)
    ax.set_xlabel("Development LOSO macro F1 (18 subjects)")
    ax.text(base + 0.0186, len(lb) - 0.2, "±1 SE band", fontsize=8, color=INK2, va="top")
    ax.text(base - 0.002, -1.6, f"baseline {base:.4f}", fontsize=8, color=INK, ha="right")
    ax.set_title("42-arm campaign: no arm cleared the +1 SE acceptance bar")
    ax.grid(axis="y", visible=False); ax.set_ylim(-2, len(lb))
    save(fig, "f_campaign")


def fig_ablation():
    arms = [("S10_no_subject_norm", "No per-subject normalisation"), ("S10_no_hbr", "Drop HbR (HbO only)"),
            ("S9_dann10", "DANN, lambda = 1.0"), ("S9_dann05", "DANN, lambda = 0.5"), ("S9_dann01", "DANN, lambda = 0.1"),
            ("S6_mlp_concat", "Concat fusion (no attention)"), ("S6_cnn_res_attn", "1D-CNN encoders + attention"),
            ("S5_proj32_enc32", "Narrow model (66k params)"), ("S10_stride1s", "Dense windows (1 s stride)")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (k, lab) in enumerate(arms):
        v = F[f"ablation.{k}"]; d = v["delta"]; p = v["p"]
        c = ORANGE if (p is not None and p < 0.05) else MUTED
        ax.barh(i, d, color=c, height=0.6)
        ax.text(d + (0.002 if d >= 0 else -0.002), i, f"{d:+.3f}  (p = {p:.3f})", va="center", ha="left" if d >= 0 else "right", fontsize=8, color=INK)
    ax.set_yticks(range(len(arms)), [a[1] for a in arms], fontsize=8.5); ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-0.14, 0.05)
    ax.set_xlabel("Change in development macro F1 vs baseline (paired over 18 folds)")
    ax.set_title("Ablations  -  orange: significant at p < 0.05 (paired)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_ablation")


def fig_modality():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.4), sharey=True)
    data = [("SHAP attribution share", F["shap.eeg_share"], F["shap.fnirs_share"]),
            ("Attention-gate share", F["attention.eeg_share"], F["attention.fnirs_share"])]
    for ax, (t, e, f) in zip(axes, data):
        ax.barh([1, 0], [e * 100, f * 100], color=[BLUE, AQUA], height=0.55)
        for yv, v in zip([1, 0], [e, f]): ax.text(v * 100 + 1.5, yv, f"{v*100:.1f} %", va="center", fontsize=9, color=INK)
        ax.set_yticks([1, 0], ["EEG", "fNIRS"]); ax.set_xlim(0, 110); ax.set_title(t); ax.grid(axis="y", visible=False)
        ax.set_xlabel("%")
    save(fig, "f_modality")


def fig_protocol_results():
    if "protocol_study" not in T:
        print("protocol study not available yet - skipped"); return
    S = T["protocol_study"]
    keys = ["P1_pooled_window_shuffled", "P2_pooled_trial_grouped", "P3_within_window_shuffled", "P4_within_trial_grouped", "P5_loso"]
    labs = ["P1 Pooled\nshuffled windows", "P2 Pooled\ntrial-grouped", "P3 Within-subject\nshuffled windows", "P4 Within-subject\ntrial-grouped", "P5 LOSO\n(unseen person)"]
    lin = [S[k]["linear"] * 100 for k in keys]; hyb = [S[k]["hybrid_mean"] * 100 for k in keys]; hsd = [S[k]["hybrid_seed_std"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(9, 3.9)); x = np.arange(5); w = 0.36
    ax.bar(x - w / 2 - 0.01, lin, w, color=BLUE, label="Linear ensemble (k = 50)")
    ax.bar(x + w / 2 + 0.01, hyb, w, color=ORANGE, label="Hybrid network (mean of 3 seeds)", yerr=hsd, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i in range(5):
        ax.text(x[i] - w / 2, lin[i] + 1.2, f"{lin[i]:.1f}", ha="center", fontsize=8.5, color=INK)
        ax.text(x[i] + w / 2, hyb[i] + 1.2 + hsd[i], f"{hyb[i]:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(50, color=INK2, lw=1, ls="--"); ax.text(4.75, 51, "chance", ha="right", fontsize=8, color=INK2)
    ax.axvspan(-0.5, 0.5, color=ORANGE_SOFT, zorder=0); ax.axvspan(1.5, 2.5, color=ORANGE_SOFT, zorder=0)
    ax.text(0, 104, "leaky", ha="center", fontsize=8.5, color=ORANGE, fontweight="bold")
    ax.text(2, 104, "leaky", ha="center", fontsize=8.5, color=ORANGE, fontweight="bold")
    ax.set_xticks(x, labs, fontsize=8.5); ax.set_ylim(40, 108); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Same data, same models - only the evaluation protocol changes (21,216 windows, 90 % overlap)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=8.5); ax.grid(axis="x", visible=False)
    save(fig, "f_protocol_results")


def fig_protocol_paired():
    if "protocol_results" not in T:
        return
    PR = T["protocol_results"]
    hs = [k for k in PR if k.startswith("hybrid")]
    subs = sorted(int(s) for s in PR["linear"]["P5_loso"]["per_subject"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (title, getter) in zip(axes, [
        ("Linear ensemble", lambda p, s: PR["linear"][p]["per_subject"][str(s)]),
        ("Hybrid network (mean of seeds)", lambda p, s: np.mean([PR[h][p]["per_subject"][str(s)] for h in hs]))]):
        for s in subs:
            v = [getter(p, s) * 100 for p in ["P3_within_window_shuffled", "P4_within_trial_grouped", "P5_loso"]]
            ax.plot([0, 1, 2], v, color=MUTED, lw=0.8, alpha=0.8)
            ax.plot([0, 1, 2], v, "o", ms=3, color=MUTED)
        means = [np.mean([getter(p, s) for s in subs]) * 100 for p in ["P3_within_window_shuffled", "P4_within_trial_grouped", "P5_loso"]]
        ax.plot([0, 1, 2], means, "-o", color=ORANGE, lw=2.2, ms=7, label="mean")
        for i, m in enumerate(means): ax.text(i + 0.08, m + 2, f"{m:.1f}", color=INK, fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1, 2], ["P3 within,\nshuffled", "P4 within,\ntrial-grouped", "P5 LOSO"]); ax.set_title(title)
        ax.axhline(50, color=INK2, lw=1, ls="--"); ax.grid(axis="x", visible=False); ax.set_xlim(-0.3, 2.4)
    axes[0].set_ylabel("Per-subject accuracy (%)")
    fig.suptitle("Each grey line is one subject (26): the within-subject advantage disappears once trials are grouped", fontsize=10, y=1.02)
    save(fig, "f_protocol_paired")


if __name__ == "__main__":
    fig_system(); fig_pipeline(); fig_protocol_schematic(); fig_confusion(); fig_per_subject()
    fig_campaign(); fig_ablation(); fig_modality(); fig_protocol_results(); fig_protocol_paired()
