"""D4 - Build the ESA presentation from a copy of ESA_Phase3_PPT-Template.pptx.
Every number comes from facts/results.json via {{tokens}} (same formatter as the report).
    python scripts/build_deck.py [--version v1] [--no-pdf]
Output: deliverables/D4_PPT/ESA_Phase3_<version>.pptx / .pdf
"""
import argparse, copy, json, os, re, sys
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR                       # fill_tokens, INFO, REFS, TODO helpers

SUB = BR.SUB
TPL = os.path.join(SUB, "templates", "ESA_Phase3_PPT-Template.pptx")
FIG = os.path.join(SUB, "assets", "figures")
SHOT = os.path.join(SUB, "assets", "screenshots")
INFO = BR.INFO
ORANGE = RGBColor(0xE9, 0x71, 0x32)
INK = RGBColor(0x26, 0x26, 0x26)
MUTED = RGBColor(0x59, 0x59, 0x59)
BLUE = RGBColor(0x1F, 0x4E, 0x9A)
SOFT = RGBColor(0xF4, 0xF6, 0xFA)
FONT = "Calibri"
T = BR.fill_tokens
MISSING = []

# ---------------------------------------------------------------- deck-local reference numbering
DECK_REFS = []


def cite(*keys):
    out = []
    for k in keys:
        if k not in DECK_REFS: DECK_REFS.append(k)
        out.append(f"[{DECK_REFS.index(k) + 1}]")
    return "".join(out)


# ---------------------------------------------------------------- slide plumbing
def dup_slide(prs, src):
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes): shp._element.getparent().remove(shp._element)
    rid_map = {}
    for rId, rel in src.part.rels.items():
        if "image" in rel.reltype:
            rid_map[rId] = new.part.relate_to(rel._target, rel.reltype)
    for el in src.shapes._spTree.iterchildren():
        if el.tag.split("}")[1] in ("sp", "pic", "graphicFrame", "grpSp", "cxnSp"):
            e = copy.deepcopy(el)
            for node in e.iter():
                for att in list(node.attrib):
                    if att.endswith("}embed") and node.attrib[att] in rid_map: node.attrib[att] = rid_map[node.attrib[att]]
            new.shapes._spTree.append(e)
    return new


def names_footer():
    return "_".join(m["name"].replace(" ", "") for m in INFO.get("team", [])) or BR.todo("team names")


def prep(slide, title=None, keep=(), sub=None):
    """Fill the footer, set the title, remove instruction shapes. keep = shape names to keep."""
    title_shape = None
    for sh in list(slide.shapes):
        nm = sh.name
        if sh.has_text_frame and sh.text_frame.text.strip() == "Title of the Project":
            set_text(sh, INFO["short_title"], size=10, color=MUTED); continue
        if sh.is_placeholder and sh.placeholder_format.idx == 11:
            set_text(sh, names_footer(), size=10, color=MUTED, align=PP_ALIGN.CENTER); continue
        if sh.is_placeholder and sh.placeholder_format.idx == 0:
            title_shape = sh; continue
        if sh.shape_type == 13: continue                               # logo
        if nm in keep: continue
        if title is not None and sh.has_text_frame and title_shape is None and sh.text_frame.text.strip().startswith("Applicability"):
            title_shape = sh; continue
        sh._element.getparent().remove(sh._element)
    if title is not None and title_shape is not None:
        tf = title_shape.text_frame
        keep_p = next((p for p in tf.paragraphs if p.text.strip()), tf.paragraphs[0])
        for p in list(tf.paragraphs):
            if p._p is not keep_p._p: p._p.getparent().remove(p._p)
        text_runs = [r for r in keep_p.runs if r.text.strip()]
        main = text_runs[0] if text_runs else (keep_p.runs[0] if keep_p.runs else keep_p.add_run())
        for r in keep_p.runs:
            if r._r is not main._r: r._r.getparent().remove(r._r)
        from pptx.oxml.ns import qn as _qn
        for br in keep_p._p.findall(_qn("a:br")): keep_p._p.remove(br)
        main.text = title
    if title_shape is not None and title_shape.top < Inches(0.2):      # slides 9/11: template title box sits at y=0
        title_shape.top, title_shape.height = Inches(0.4), Inches(1.0)
    if sub:
        if title_shape is not None:
            title_shape.top, title_shape.height = Inches(0.3), Inches(0.8)
        textbox(slide, 0.95, 1.05, 10.8, 0.45, [sub], size=20, bullet=False, color=MUTED)
        SUBBED[id(slide.part)] = len(slide.shapes)
    return title_shape


SUBBED = {}


def shift_below_subtitle(slide):
    """Content placed for y >= 1.3 in is moved under the subtitle line and shrunk slightly."""
    n0 = SUBBED.get(id(slide.part))
    if n0 is None: return
    k, E = 0.94, 914400
    for sh in list(slide.shapes)[n0:]:
        top = sh.top / E
        if top < 1.3: continue
        new_top = 1.62 + (top - 1.35) * k
        if sh.shape_type == 13:                                  # picture: keep aspect, keep centre
            cx = sh.left + sh.width / 2
            sh.width = int(sh.width * k); sh.height = int(sh.height * k); sh.left = int(cx - sh.width / 2)
        else:
            sh.height = int(sh.height * k)
        sh.top = int(new_top * E)


def set_text(sh, text, size=None, color=None, bold=None, align=None):
    tf = sh.text_frame; p0 = tf.paragraphs[0]
    for p in tf.paragraphs[1:]: p._p.getparent().remove(p._p)
    for r in p0.runs[1:]: r._r.getparent().remove(r._r)
    r = p0.runs[0] if p0.runs else p0.add_run()
    r.text = text
    if size: r.font.size = Pt(size)
    if color is not None: r.font.color.rgb = color
    if bold is not None: r.font.bold = bold
    if align is not None: p0.alignment = align


def add_runs(p, text, size, color=INK, bold=False, font=FONT):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part: continue
        b = part.startswith("**") and part.endswith("**")
        r = p.add_run(); r.text = part[2:-2] if b else part
        r.font.size = Pt(size); r.font.bold = bold or b; r.font.name = font
        r.font.color.rgb = color
        if "⚠" in r.text: r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)


def textbox(slide, x, y, w, h, items, size=18, color=INK, bullet=True, spacing=6, font=FONT, anchor=MSO_ANCHOR.TOP, fill=None, line=None):
    """items: list of str or (str, level) or ('##', heading text)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08); tf.margin_top = tf.margin_bottom = Inches(0.05)
    if fill is not None:
        tb.fill.solid(); tb.fill.fore_color.rgb = fill
    if line is not None:
        tb.line.color.rgb = line; tb.line.width = Pt(1.25)
    first = True
    for it in items:
        lvl = 0
        if isinstance(it, tuple):
            if it[0] == "##":
                p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
                add_runs(p, T(it[1]), size + 1, ORANGE, bold=True, font=font); p.space_after = Pt(4); continue
            it, lvl = it
        p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
        txt = T(it)
        s = size - 2 * lvl
        if bullet:
            add_runs(p, ("• " if lvl == 0 else "– ") + txt, s, color, font=font)
            p.level = lvl
        else:
            add_runs(p, txt, s, color, font=font)
        p.space_after = Pt(spacing)
    return tb


def picture(slide, path, x, y, w=None, h=None, label=None):
    if not os.path.isfile(path):
        MISSING.append(os.path.basename(path))
        textbox(slide, x, y, w or 4, h or 2, [f"{BR.TODO}: figure {os.path.basename(path)} (rebuild after the protocol study)"],
                size=16, bullet=False, fill=SOFT, anchor=MSO_ANCHOR.MIDDLE)
        return None
    from PIL import Image
    iw, ih = Image.open(path).size
    if w and h:                                          # fit inside the box, centred
        s = min(w / iw, h / ih); pw, ph = iw * s, ih * s
        pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    elif w: pic = slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    else: pic = slide.shapes.add_picture(path, Inches(x), Inches(y), height=Inches(h))
    pic.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9); pic.line.width = Pt(0.75)
    if label:
        textbox(slide, x, y + (h or 0) + 0.02, w or 3, 0.35, [label], size=12, bullet=False, color=MUTED)
    return pic


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.36, header_fill=ORANGE):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    for j, cw in enumerate(col_w): gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = gt.cell(i, j); c.text = ""
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
            p = c.text_frame.paragraphs[0]
            add_runs(p, T(str(val)), size, RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK, bold=(i == 0))
            c.fill.solid(); c.fill.fore_color.rgb = header_fill if i == 0 else (SOFT if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
    return gt


def notes(slide, presenter, text):
    slide.notes_slide.notes_text_frame.text = f"Presenter (suggested): {presenter}\n\n{T(text)}"


# ---------------------------------------------------------------- content
M = [m["name"] for m in INFO.get("team", [])] + ["TODO"] * 4
P_MODEL, P_API, P_UI, P_DATA = M[0], M[1], M[2], M[3]


def s_title(s):
    box = [sh for sh in s.shapes if sh.name == "Google Shape;89;p1"][0]
    tf = box.text_frame
    lines = [("Project Title   :  ", T(INFO["project_title"])),
             ("Project ID        :  ", BR.val(INFO.get("project_id"), "Project ID")),
             ("Project Mentor  :  ", BR.val(INFO["guide"].get("name"), "guide name")),
             ("Project Team   :  ", ", ".join(m["name"] for m in INFO.get("team", [])) or BR.todo("team"))]
    p0 = tf.paragraphs[0]
    ref_run = p0.runs[0] if p0.runs else None
    color = ref_run.font.color.rgb if (ref_run is not None and ref_run.font.color and ref_run.font.color.type is not None) else BLUE
    for p in tf.paragraphs[1:]: p._p.getparent().remove(p._p)
    for r in p0.runs: r._r.getparent().remove(r._r)
    for k, (lab, v) in enumerate(lines):
        p = p0 if k == 0 else tf.add_paragraph()
        add_runs(p, lab, 18, color, bold=True); add_runs(p, v, 18, INK)
        p.space_after = Pt(6)
    box.width = Inches(10.5); box.left = Inches(1.4); tf.word_wrap = True
    notes(s, "all (introduce yourselves)", "Good afternoon. We are presenting our capstone project on estimating cognitive load from simultaneous EEG and fNIRS brain signals. Each of us will present the part we built. [Transition] Here is the outline.")


def s_outline(s):
    prep(s, "Outline", keep=("Google Shape;98;p2",))
    notes(s, P_MODEL, "The talk follows the ESA format: abstract with our objectives and the research gap, the modules and how we implemented them, a live demonstration, results, depth of understanding including ablations, other domains, research frontiers, documentation status and references. [Transition] Let us start with the problem.")


def s_abstract(s):
    prep(s, "Abstract")
    textbox(s, 0.7, 1.45, 7.6, 5.3, [
        "**Problem.** Workload is measured with questionnaires after the task. Brain signals could track it continuously – but only if a model works on a person it has never seen.",
        "**Scope.** Low (0-back) vs High (3-back) load from simultaneous EEG + fNIRS; TU Berlin n-back data, 26 subjects " + cite("shin2018") + "; research pipeline + web application.",
        "**Approach.** 1,476 features per 10 s window → dual-stream EEG + fNIRS fusion " + cite("fazli2012", "aghajani2017") + " with attention → leakage-audited leave-one-subject-out (LOSO) + an 8-subject lockbox evaluated once.",
        "**Context.** Our own early within-subject runs reported 93–98 %, while cross-subject accuracy stayed near 63 %. Which number is real?",
    ], size=18, spacing=10)
    textbox(s, 8.6, 1.6, 4.2, 4.9, [("##", "Research gap"),
        "No leakage-audited, lockbox-confirmed cross-subject benchmark for this dataset",
        "The effect of window overlap on reported accuracy never isolated with data and model fixed " + cite("roberts2017", "kapoor2023"),
        "Few EEG/fNIRS models are deployed with every number traceable"], size=16, fill=SOFT, line=ORANGE, spacing=8)
    notes(s, P_MODEL, "Mental workload is usually measured with NASA-TLX after the task. Brain signals can do it continuously. EEG is fast but noisy, fNIRS is slow but robust, so we fuse them. Our scope is the binary 0-back versus 3-back task on the public TU Berlin dataset. The key question became evaluation: our early within-subject numbers looked excellent, but cross-subject numbers did not, and the literature mixes both. The gap we address is on the right: an honest benchmark, a controlled measurement of protocol inflation, and a traceable application. [Transition] Our objectives follow from this.")


def s_objectives(s):
    prep(s, "Abstract (contd.)", sub="Objectives and research questions")
    textbox(s, 0.7, 1.45, 6.6, 5.3, [("##", "Objectives"),
        "Reproducible pipeline: raw EEG + fNIRS → aligned windowed features",
        "Compact dual-stream network with attention fusion",
        "Leakage-free estimate: 26-fold LOSO + lockbox used once",
        "Automated leakage audit with negative tests",
        "Controlled campaign with paired statistics and a one-SE acceptance rule",
        "Controlled protocol study; explainability; deployed application"], size=17, spacing=6)
    textbox(s, 7.6, 1.45, 5.2, 5.3, [("##", "Research questions"),
        "**RQ1** Cross-subject accuracy of an audited EEG + fNIRS model?",
        "**RQ2** Do architecture, capacity, regularisation, data or DANN help?",
        "**RQ3** Which modality and features carry the signal?",
        "**RQ4** How much of the honest-vs-published gap is the protocol alone?"], size=17, fill=SOFT, spacing=8)
    notes(s, P_MODEL, "These are the objectives and the four research questions; the rest of the talk answers them in order. RQ1 and RQ2 are answered in Results, RQ3 in Depth of Understanding, RQ4 is the protocol study. [Transition] Now the modules we built.")


def s_modules(s):
    prep(s, "Modules and Implementation Details")
    textbox(s, 0.6, 1.4, 5.6, 5.4, [
        "**M1 Data preparation** – Python, SciPy, h5py",
        "**M2 Research framework** – LOSO folds, leakage audit, run archive",
        "**M3 Model** – PyTorch dual-stream MLP + attention fusion",
        "**M4 Explainability** – SHAP, integrated gradients, probes",
        "**M5 Export bundle** – frozen weights, scaler, schema",
        "**M6 Backend** – FastAPI, 30 REST routes",
        "**M7 Frontend** – React 19, Vite, Tailwind, Recharts"], size=17, spacing=7)
    picture(s, os.path.join(FIG, "f_system_architecture.png"), 6.3, 1.35, 6.6, 4.9)
    textbox(s, 6.3, 6.3, 6.6, 0.4, ["Three layers: offline research → frozen serving bundle → frontend UI/UX"], size=12, bullet=False, color=MUTED)
    notes(s, f"{P_MODEL} (overview), then each owner briefly", "Seven modules in three layers. The research side never ships with the app; it produces an immutable archive. The export step freezes one model, its scaler and its feature schema into a serving bundle. The application only loads that bundle, so it cannot drift from what we evaluated. [Transition] Module by module, with the code that matters.")


def s_modules_table(s):
    prep(s, "Modules and Implementation Details (contd.)", sub="Module name, technology used and code explanation")
    rows = [["Module", "Technology", "Key code and what it does"],
            ["M1 Data preparation", "NumPy, SciPy, h5py", "preprocess_tuberlin.py: Butterworth filtfilt; EEG cut on fNIRS markers; sliding_window_extractor.py emits 540 + 936 features with subject/trial/window ids"],
            ["M2 Research framework", "scikit-learn, PyTorch", "research/datamod.py: loso_folds, scale_fold (fit on train rows only); leakage.py: audit_fold raises LeakageError"],
            ["M3 Model", "PyTorch", "ModalityMLP encoders + AttentionFusion gates; AdamW, early stop on validation macro F1 ({{served.n_params|int}} parameters)"],
            ["M4 Explainability", "SHAP, Captum-style IG", "research/explain.py: GradientExplainer, modality sums, subject-identity probe"],
            ["M5 Export", "Python, JSON", "export_for_serving.py: weights, scaler, schema, demo windows, evaluation JSON"],
            ["M6 Backend", "FastAPI, Uvicorn, Pydantic", "ModelService.predict_single; UploadService.validate_columns returns exact missing columns"],
            ["M7 Frontend", "React, Vite, Tailwind, Recharts, jsPDF", "Live Prediction, Session Trend, Upload, Insights, Evaluation; PDF report export"]]
    table(s, 0.6, 1.4, 12.1, rows, [2.4, 2.6, 7.1], size=13, row_h=0.6)
    notes(s, "each module owner: 20 s each", "Each owner explains one row. Data preparation: filters and the shared marker timeline. Research framework: folds built by subject, scalers fitted only on training rows, and an audit that stops the run on any leak. Model: two encoders and a learned gate. Backend: the same preprocessing as training, verified to give identical numbers. Frontend: every page reads saved artefacts. [Transition] How the data flows.")


def s_pipeline(s):
    prep(s, "Modules and Implementation Details (contd.)", sub="Proposed methodology: from raw signals to model input")
    picture(s, os.path.join(FIG, "f_data_pipeline.png"), 0.7, 1.35, 11.9, 4.6)
    textbox(s, 0.7, 6.0, 11.9, 0.8, ["Per-subject z-score uses only unlabeled feature statistics; fold scalers are fitted on training rows only, and the audit verifies both before training."], size=16, bullet=False, color=INK)
    notes(s, P_DATA, "Raw EEG at 200 Hz and fNIRS at 10 Hz are band-pass filtered, cut into 60 s trials on the same fNIRS markers, and split into 10 s windows with a 5 s stride. Each window gives 540 EEG features (band powers and the engagement index, summarised by mean, standard deviation and slope) and 936 fNIRS features (13 statistics for HbO and HbR on 36 channels). Then per-subject normalisation without labels, log compression and fold-local scalers. [Transition] The network that consumes these features.")


def s_model(s):
    prep(s, "Modules and Implementation Details (contd.)", sub="Model: dual-stream network with attention fusion")
    picture(s, os.path.join(FIG, "d_model_architecture.png"), 0.6, 1.4, 7.6, 5.2)
    textbox(s, 8.5, 1.5, 4.4, 5.2, [("##", "Dual-stream + attention fusion"),
        "EEG 540 → 96 → 2 residual blocks → 48",
        "fNIRS 936 → 96 → 2 residual blocks → 48",
        "Gates g = σ(W[e; f]) scale each embedding",
        "Head 48 → 24 → 2, dropout 0.6",
        "AdamW 3×10⁻⁴, class-weighted cross-entropy, early stop on validation macro F1",
        "{{served.n_params|int}} parameters; CPU inference"], size=16, spacing=6)
    notes(s, P_MODEL, "Each modality has its own encoder of the same shape, so neither dominates by dimensionality. The fusion block computes a sigmoid gate per modality from both embeddings and scales them; the gate values are what the app shows as modality attention. Training uses AdamW, class weights and early stopping on validation macro F1, where validation is made of held-out subjects. [Transition] The algorithm that makes the evaluation trustworthy.")


def s_algorithms(s):
    prep(s, "Modules and Implementation Details (contd.)", sub="Algorithms and pseudocode")
    code = ["Algorithm: leakage-audited LOSO",
            "for each subject h in pool P:",
            "    test       <- rows of h",
            "    train, val <- GroupShuffleSplit(P \\ {h}, by subject, 20%)",
            "    scalers    <- fit(train rows only)",
            "    AUDIT(train, val, test, scalers)   # raises LeakageError",
            "    model      <- train(train, val)     # best val macro F1",
            "    save predict(model, test)",
            "write metrics; VERIFY_RUN recomputes them from predictions",
            "",
            "Acceptance: candidate wins only if",
            "    mean F1 > baseline F1 + SE  (= +{{dev.one_se_bar|f4}})"]
    textbox(s, 0.6, 1.4, 7.4, 5.3, code, size=15, bullet=False, font="Consolas", fill=SOFT, spacing=2)
    textbox(s, 8.3, 1.45, 4.5, 5.2, [("##", "Audit checks (every fold)"),
        "train / val / test indices disjoint",
        "held-out subject absent from train and val",
        "no shared trial, window or identical row",
        "scaler fitted on exactly the training rows",
        "finite features, valid labels",
        "Negative tests inject each leak and must fail"], size=16, spacing=5)
    notes(s, P_MODEL, "This is the core algorithm. Every fold is audited before training; if any check fails, the run aborts, so a leaked score can never be written. Every archived run can be re-verified from its predictions file. Candidates must beat the baseline by more than one standard error on identical folds. [Transition] Now the live demonstration.")


def s_demo(s):
    prep(s, "Project Demonstration")
    shots = [("04b_live_result.png", "1 Live prediction"), ("05_session.png", "2 Session trend"),
             ("06b_upload_result.png", "3 Upload + validation"), ("08_evaluation.png", "4 Evidence pages")]
    for k, (f, lab) in enumerate(shots):
        x = 0.6 + k * 3.1
        picture(s, os.path.join(SHOT, f), x, 1.45, 2.95, 1.85)
        textbox(s, x, 3.33, 2.95, 0.35, [lab], size=14, bullet=False, color=INK)
    textbox(s, 0.6, 3.85, 6.3, 2.95, [("##", "Demo plan (~4 min)"),
        "Start: demo_up.ps1 → smoke test {{demo.n_checks|int}}/{{demo.n_checks|int}} PASS",
        "Live prediction on a held-out window (~{{demo.predict_ms_median|f1}} ms)",
        "Session trend: errors and confidence over a whole session",
        "CSV upload; bad file rejected with exact missing columns",
        "Evaluation page: metrics recomputed from saved predictions"], size=16, spacing=4)
    textbox(s, 7.2, 3.85, 5.6, 2.95, [("##", "Dataset creation"),
        "Raw .mat (EEG + NIRS) → filters → 10 s windows → 1,476 features per window",
        "Shown in-app: Upload Raw MATLAB extracts features on the server",
        "Fallback: 2–3 min recorded video (Documentation slide)"], size=16, fill=SOFT, spacing=6)
    notes(s, f"{P_UI} (drives the UI), {P_API} (explains backend calls)", "Switch to the browser. One: Live Prediction - choose a subject and window, predict, read the probabilities, confidence and modality attention. Two: Session Trend - play a session; the error lane shows exactly where the model is wrong. Three: upload the template CSV, then a file with missing columns to show validation. Four: the Evaluation page recomputes every number from saved predictions. Raw .mat extraction takes several minutes on CPU, so start it at the beginning or show it in the video. If anything fails, play the video. [Transition] The results.")


def s_results(s):
    prep(s, "Results and Discussion")
    rows = [["Evaluation", "Accuracy", "Macro F1", "ROC-AUC"],
            ["26-fold LOSO", "{{served.loso_acc|pct2}} ± {{served.loso_acc_std|pct1}}", "{{served.loso_f1|f3}}", "{{served.loso_auc|f3}}"],
            ["Lockbox (8 subjects, once)", "{{served.lockbox_acc|pct2}} ± {{served.lockbox_acc_std|pct1}}", "{{served.lockbox_f1|f3}}", "{{served.lockbox_auc|f3}}"],
            ["Independent re-run (LOSO)", "{{rerun.BASELINE_loso26.acc|pct2}}", "{{rerun.BASELINE_loso26.f1|f3}}", "–"]]
    table(s, 0.6, 1.45, 6.7, rows, [2.6, 1.6, 1.2, 1.3], size=14, row_h=0.42)
    textbox(s, 0.6, 3.35, 6.7, 3.4, [
        "Above chance for the group: Wilcoxon p = {{served.vs_chance_wilcoxon_p|p}}",
        "Lockbox agrees with LOSO → no selection overfitting",
        "Large spread: {{served.per_subject_worst|pct1}} – {{served.per_subject_best|pct1}} per subject; {{served.n_subjects_below_chance|int}} below chance",
        "High load is harder: recall {{served.recall_high|pct1}} vs {{served.recall_low|pct1}}"], size=16, spacing=6)
    picture(s, os.path.join(FIG, "f_per_subject.png"), 7.5, 1.4, 5.4, 2.6)
    picture(s, os.path.join(FIG, "f_confusion_matrix.png"), 8.6, 4.1, 3.2, 2.75)
    notes(s, P_MODEL, "RQ1. On people the model has never seen, accuracy is about 63 percent under 26-fold LOSO and 64 percent on the lockbox, which was evaluated once. A completely independent retraining reproduces it. It is clearly above chance for the group, but the spread per subject is large - this is the real difficulty of cross-subject decoding. [Transition] Why do papers report much higher numbers?")


def s_protocol(s):
    prep(s, "Results and Discussion (contd.)", sub="Protocol study: only the evaluation split changes (RQ4)")
    picture(s, os.path.join(FIG, "f_protocol_results.png"), 0.6, 1.4, 7.6, 4.6)
    rows = [["Protocol", "Hybrid", "Linear"],
            ["P1 pooled, shuffled", "{{protocol.P1_pooled_window_shuffled.hybrid_mean|pct1}}", "{{protocol.P1_pooled_window_shuffled.linear|pct1}}"],
            ["P2 pooled, by trial", "{{protocol.P2_pooled_trial_grouped.hybrid_mean|pct1}}", "{{protocol.P2_pooled_trial_grouped.linear|pct1}}"],
            ["P3 within, shuffled", "{{protocol.P3_within_window_shuffled.hybrid_mean|pct1}}", "{{protocol.P3_within_window_shuffled.linear|pct1}}"],
            ["P4 within, by trial", "{{protocol.P4_within_trial_grouped.hybrid_mean|pct1}}", "{{protocol.P4_within_trial_grouped.linear|pct1}}"],
            ["P5 LOSO", "{{protocol.P5_loso.hybrid_mean|pct1}}", "{{protocol.P5_loso.linear|pct1}}"]]
    table(s, 8.4, 1.45, 4.4, rows, [2.2, 1.1, 1.1], size=13, row_h=0.4)
    textbox(s, 8.4, 4.05, 4.4, 2.7, [
        "Same 21,216 windows, same models – only the split changes",
        "Shuffling 90 %-overlapping windows inflates accuracy",
        "Keeping trials together removes it: P4 ≈ P5"], size=15, spacing=5)
    textbox(s, 0.6, 6.1, 7.6, 0.6, ["Wilcoxon over 26 subjects: P3 vs P4 p ≤ {{protocol.maxp.P3_vs_P4|p}}; P4 vs P5 largest p = {{protocol.maxp.P4_vs_P5|p}}"], size=14, bullet=False, color=MUTED)
    notes(s, P_MODEL, "This is our main research finding. We hold the data and both models fixed and change only the evaluation protocol. When windows from the same trial can land in both training and test, accuracy jumps above 90 percent - the model just recognises nearly identical overlapping windows. When we keep whole trials together, even within one person, accuracy falls back to the LOSO level. So the high within-subject numbers come from the protocol, not from the model. [Transition] Did anything improve the honest number?")


def s_campaign(s):
    prep(s, "Results and Discussion (contd.)", sub="Comparative analysis and limitations")
    picture(s, os.path.join(FIG, "f_campaign.png"), 0.6, 1.4, 6.6, 5.3)
    textbox(s, 7.5, 1.45, 5.3, 2.9, [("##", "Comparative analysis (RQ2)"),
        "{{campaign.n_arms|int}} controlled arms vs baseline on identical folds",
        "0 cleared the +1 SE bar ({{dev.one_se_bar|f4}})",
        "Best: wider projection +{{ablation.S5_proj192.delta|f3}} F1, p = {{ablation.S5_proj192.p|p}}, 2.5× parameters",
        "Final candidate on lockbox: p = {{rerun.D2_vs_base_lockbox_wilcoxon_p|p}} → baseline kept"], size=15, spacing=5)
    textbox(s, 7.5, 4.45, 5.3, 2.3, [("##", "Limitations"),
        "One dataset and task; binary only",
        "Per-subject normalisation needs unlabeled calibration data",
        "26 subjects: small differences undetectable " + cite("varoquaux2018")], size=15, fill=SOFT, spacing=4)
    notes(s, P_MODEL, "We ran a controlled campaign of 42 arms - capacity, CNN encoders, regularisation, dense windows, domain-adversarial training. None beat the baseline by more than one standard error, and the final candidate was not different on the lockbox. We report this as a negative result rather than picking the luckiest run. Limitations: one dataset, the need for an unlabeled calibration recording, and limited statistical power with 26 people. [Transition] What we learned from ablations.")


def s_depth(s):
    prep(s, "Depth of Understanding")
    picture(s, os.path.join(FIG, "f_ablation.png"), 0.6, 1.4, 7.0, 4.4)
    textbox(s, 7.8, 1.45, 5.0, 5.3, [("##", "Ablation study"),
        "**HbR essential:** HbO only {{ablation.S10_no_hbr.delta|sf3}} F1 (p = {{ablation.S10_no_hbr.p|p}})",
        "**Subject normalisation essential:** {{ablation.S10_no_subject_norm.delta|sf3}} (p = {{ablation.S10_no_subject_norm.p|p}})",
        "**CNN over channels worse:** channel order has no spatial meaning",
        "**DANN " + cite("ganin2017") + " harmful at λ ≥ 0.5:** {{ablation.S9_dann10.delta|sf3}} at λ = 1",
        "**Attention ≈ concat:** {{ablation.S6_mlp_concat.delta|sf3}}, p = {{ablation.S6_mlp_concat.p|p}}; kept for interpretability"], size=15, spacing=6)
    textbox(s, 0.6, 5.95, 7.0, 0.8, ["Technical justification: feature model fits 26 subjects; separate encoders give equal capacity; gates expose modality weighting"], size=14, bullet=False, color=MUTED)
    notes(s, P_DATA + " / " + P_MODEL, "Removing parts tells us what matters. Dropping HbR, the deoxygenated haemoglobin features, costs about 7 points of F1 - significant. Removing per-subject normalisation costs about 7.5 points. CNNs over the channel axis are clearly worse because channel order in our feature vector is not spatial. Domain-adversarial training does not help and hurts at higher weights. Attention fusion is not better than concatenation; we keep it because it makes each prediction interpretable. [Transition] What does the model actually use?")


def s_depth2(s):
    prep(s, "Depth of Understanding (contd.)", sub="Interpretation of results and critical analysis")
    picture(s, os.path.join(FIG, "f_modality.png"), 0.6, 1.4, 6.6, 3.6)
    textbox(s, 0.6, 5.1, 6.6, 1.7, ["SHAP " + cite("lundberg2017") + ": fNIRS {{shap.fnirs_share|pct1}} of attribution (HbR {{shap.hbr_share|pct1}}, HbO {{shap.hbo_share|pct1}})",
                                    "Gates: EEG {{attention.eeg_share|pct1}} / fNIRS {{attention.fnirs_share|pct1}} – a gate is not importance"], size=15, spacing=4)
    textbox(s, 7.5, 1.45, 5.3, 5.3, [("##", "Critical analysis"),
        "The ceiling is the data, not the model: 42 changes land within ~2 points",
        "Subject-identity probe: {{probe.baseline|pct1}} (baseline) vs {{probe.dann|pct1}} (DANN), chance {{probe.chance|pct1}} – DANN does not remove identity",
        "Per-subject normalisation " + cite("saha2020") + " is transductive; 30-window calibration costs {{ablation.S10_calibration_norm.delta|sf3}} F1 (n.s.)",
        "Original headline run folder missing → verified by an independent re-run"], size=15, fill=SOFT, spacing=6)
    notes(s, P_MODEL, "SHAP says almost all of the decision rests on fNIRS, split evenly between HbO and HbR. The attention gates look much more balanced - that is because a gate measures scaling of an embedding, not influence on the output, and we label it that way in the app. Critically: the probe shows adversarial training does not remove subject identity, which explains why DANN gave nothing. Normalisation needs a short calibration recording, and we measured its cost. [Transition] Where else this applies.")


def s_domains(s):
    title = None
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith("Applicability"): title = sh
    prep(s, None, keep=(title.name,) if title else ())
    rows = [["Domain", "Common problem", "Methodology mapping / modification", "Candidate data"],
            ["Driver / pilot vigilance (EEG)", "Overlapping windows, new users", "Same LOSO + audit; vigilance labels instead of n-back", "SEED-VIG"],
            ["Emotion recognition (EEG, physiology)", "Subject variability, window leakage", "Per-subject normalisation; regression head", "DEAP"],
            ["Wearable activity recognition", "Sliding windows from one recording", "Group splits by subject/session; IMU features", "UCI HAR"],
            ["Machine condition monitoring", "Windows from the same run", "Group by run/machine; vibration spectra", "CWRU bearings"]]
    table(s, 0.5, 1.95, 12.3, rows, [2.7, 2.7, 4.7, 2.2], size=14, row_h=0.62)
    textbox(s, 0.5, 5.2, 12.3, 1.6, [
        "**Benefits:** honest generalisation estimates; one audit library reused across domains",
        "**Feasibility / limits:** needs group ids (subject, trial, run) in the data; calibration data for per-user normalisation",
        "**Vs existing approaches:** most pipelines split windows at random; ours makes the held-out unit explicit and enforced"], size=16, spacing=5)
    notes(s, P_DATA, "Any field that cuts long recordings into overlapping windows has the same problem: random splits leak. The method transfers directly - group the split by subject, trial or run, fit scalers inside the fold, and audit. The table lists domains, the change needed and a public dataset to try. The main requirement is that the data keeps its group identifiers. [Transition] Research frontiers.")


def s_frontiers(s):
    prep(s, "Research Frontiers")
    textbox(s, 0.6, 1.5, 4.0, 5.3, [("##", "Key conclusions"),
        "Audited cross-subject accuracy ≈ 63–64 %, reproducible",
        "No architecture change helped; HbR + normalisation matter",
        "High within-subject scores come from the protocol"], size=16, spacing=8)
    textbox(s, 4.8, 1.5, 4.0, 5.3, [("##", "Open research questions"),
        "Can few-shot calibration lift a new user under a trial-grouped test?",
        "Do self-supervised raw-signal encoders beat hand-crafted features under LOSO?",
        "Can normalisation be estimated online from the first minutes?",
        "Should venues require the held-out unit to be reported?"], size=16, fill=SOFT, spacing=8)
    textbox(s, 9.0, 1.5, 3.9, 5.3, [("##", "Next steps"),
        "Pool more public EEG + fNIRS datasets",
        "Real-time acquisition from wearable devices",
        "Package the audit + protocol study as a reusable checklist"], size=16, spacing=8)
    notes(s, P_MODEL, "To conclude: the honest number is about 63 percent, it is reproducible, and much of the gap to published numbers is the protocol. The field is moving towards calibration, self-supervised pre-training and wearables; our contribution is a measuring stick for any of those. [Transition] Documentation status.")


def s_docs(s):
    prep(s, "Documentation")
    st = lambda f: "Built" if os.path.isfile(os.path.join(SUB, "deliverables", f)) else f"{BR.TODO}: not built"
    import glob
    reps = sorted(glob.glob(os.path.join(SUB, "deliverables", "D1_Report", "Report_v*.pdf")), key=os.path.getmtime)
    rep = "D1_Report/" + os.path.basename(reps[-1]) if reps else "D1_Report/Report_v1.pdf"
    posters = sorted(glob.glob(os.path.join(SUB, "deliverables", "D3_Poster", "Poster_v*.pdf")), key=os.path.getmtime)
    pos = "D3_Poster/" + os.path.basename(posters[-1]) if posters else "D3_Poster/Poster_v1.pdf"
    rows = [["Document", "Status", "Evidence"],
            ["Project report (D1)", st(rep) + "; awaiting mentor approval", "deliverables/" + rep],
            ["IEEE-format paper (D2)", st("D2_Paper/paper.tex") + "; compile on Overleaf", "deliverables/D2_Paper/paper.tex"],
            ["Demo video, 2–3 min (D5)", st("D5_Demo/demo.mp4"), "deliverables/D5_Demo/demo.mp4 (click to play)"],
            ["A3 poster (D3)", st(pos), "deliverables/" + pos],
            ["Plagiarism check (≤ 15 %)",
             "Done: 2% similarity (PESU library, 5 Dec)" if os.path.isfile(os.path.join(SUB, "assets", "plagiarism", "plagiarism_page.png")) else f"{BR.TODO}: PESU library",
             "last page of the report"]]
    table(s, 0.6, 1.5, 12.1, rows, [3.2, 4.3, 4.6], size=14, row_h=0.55)
    vid = os.path.join(SUB, "deliverables", "D5_Demo", "demo.mp4")
    if os.path.isfile(vid):
        poster = os.path.join(SHOT, "04b_live_result.png")
        s.shapes.add_movie(vid, Inches(9.6), Inches(5.55), Inches(2.6), Inches(1.4), poster_frame_image=poster, mime_type="video/mp4")
    notes(s, P_UI, "Here is the status of each document with the file that proves it. The report and paper are ready for the mentor's review; the plagiarism check is done at the library. The video can be played here if the live demo is not possible. [Transition] References.")


def s_refs(s, keys, title):
    prep(s, title)
    items = []
    for k in keys:
        r = BR.REFS.get(k); items.append(f"[{DECK_REFS.index(k) + 1}] " + (r["ieee"] if r else BR.todo(k)))
    textbox(s, 0.6, 1.5, 12.2, 5.3, items, size=15, bullet=False, spacing=6)
    notes(s, P_MODEL, "References in IEEE style; the full list of 38 verified references is in the report.")


def s_thanks(s):
    for sh in s.shapes:
        if sh.has_text_frame and "Thank" in sh.text_frame.text:
            sh.width = Inches(6); sh.left = Inches((13.333 - 6) / 2)
    textbox(s, 3.2, 4.0, 7.0, 0.8, ["Questions?"], size=28, bullet=False, color=MUTED).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    notes(s, "all", "Thank you. We are happy to take questions - each of us can go into detail on the module we built.")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v1"); ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    prs = Presentation(TPL)
    S = list(prs.slides)
    # pre-register deck citations in speaking order so the numbering is by first appearance
    plan = [(0, s_title), (1, s_outline), (2, s_abstract), (2, s_objectives), (3, s_modules), (3, s_modules_table),
            (3, s_pipeline), (3, s_model), (3, s_algorithms), (4, s_demo), (5, s_results), (5, s_protocol),
            (5, s_campaign), (6, s_depth), (6, s_depth2), (7, s_domains), (8, s_frontiers), (9, s_docs),
            (10, "refs1"), (10, "refs2"), (11, s_thanks)]
    used, order = set(), []
    for idx, fn in plan:
        sl = S[idx] if idx not in used else dup_slide(prs, S[idx]); used.add(idx)
        order.append((sl, fn))
    ref_slides = []
    for sl, fn in order:
        if callable(fn): fn(sl); shift_below_subtitle(sl)
        else: ref_slides.append(sl)
    half = (len(DECK_REFS) + 1) // 2
    s_refs(ref_slides[0], DECK_REFS[:half], "References")
    s_refs(ref_slides[1], DECK_REFS[half:], "References (contd.)")
    # reorder slides to plan order
    lst = prs.slides._sldIdLst
    els = {int(el.get("id")): el for el in lst}
    ids = [sl.slide_id for sl, _ in order]
    for el in list(lst): lst.remove(el)
    for i in ids: lst.append(els[i])
    out_dir = os.path.join(SUB, "deliverables", "D4_PPT"); os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"ESA_Phase3_{a.version}.pptx")
    prs.save(out)
    print("slides:", len(order), "missing figures:", MISSING, "unresolved:", sorted(set(BR.LOG["unresolved_tokens"])))
    if not a.no_pdf:
        from office import pptx_to_pdf
        pptx_to_pdf(out, out.replace(".pptx", ".pdf")); print("pdf ok")
    print("wrote", out)


if __name__ == "__main__":
    main()
