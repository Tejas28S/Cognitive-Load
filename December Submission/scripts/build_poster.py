"""D3 - A3 landscape poster (420 x 297 mm) from the template layout, rendered with Playwright/Chromium.
Numbers come from facts/results.json through the report's token formatter; identity from project_info.yaml.
    python scripts/build_poster.py [--version v1]
Output: deliverables/D3_Poster/Poster_<version>.pdf, poster.html (editable source), Poster_<version>.png (preview)
"""
import argparse, base64, glob, html, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR
from playwright.sync_api import sync_playwright

SUB = BR.SUB; INFO = BR.INFO; T = BR.fill_tokens
FIG = os.path.join(SUB, "assets", "figures"); OUT = os.path.join(SUB, "deliverables", "D3_Poster")
PHOTOS = os.path.join(SUB, "assets", "photos")
COL = dict(navy="#1d2863", blue="#5fc1db", green="#7cbb00", purple="#b098d4", rule="#737373")


def img(path):
    if not os.path.isfile(path):
        return f'<div class="todo">{BR.TODO}: {html.escape(os.path.basename(path))}</div>'
    ext = os.path.splitext(path)[1][1:].replace("jpg", "jpeg")
    return f'<img src="data:image/{ext};base64,{base64.b64encode(open(path, "rb").read()).decode()}">'


def logo_png():
    import docx
    d = docx.Document(os.path.join(SUB, "templates", "Report_initial_Pages", "Report initial Pages(Pg 1-10)", "Page 10 onwards.docx"))
    blob = list(d.sections[0].header.part.related_parts.values())[0].blob
    return "data:image/png;base64," + base64.b64encode(blob).decode()


def ul(items):
    def md(t):
        t = html.escape(T(t))
        import re
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        return t.replace("⚠ TODO", '<span class="todo-in">⚠ TODO</span>')
    return "<ul>" + "".join(f"<li>{md(i)}</li>" for i in items) + "</ul>"


def photo_frames():
    # Four students on the first row, the mentor centred on the row below.
    people = [(m["name"], m.get("srn") or "⚠ TODO: SRN", "") for m in INFO.get("team", [])] + [(INFO["guide"]["name"], "Mentor", " guide")]
    out = []
    for name, srn, cls in people:
        key = name.split(" (")[0].replace(" ", "_").replace(".", "")
        cand = [p for p in glob.glob(os.path.join(PHOTOS, "*")) if key.lower() in os.path.basename(p).lower()]
        pic = img(cand[0]) if cand else f'<div class="ph">photo</div>'
        if not cand: BR.LOG["todos"].append(f"photo of {name} in assets/photos/")
        out.append(f'<div class="person{cls}">{pic}<div class="pn">{html.escape(name)}</div><div class="ps">{html.escape(srn) or "&nbsp;"}</div></div>')
    return "".join(out)


def build_html():
    title = html.escape(INFO["project_title"])
    metrics = [["", "Accuracy", "Macro F1", "AUC"],
               ["26-fold LOSO", "{{served.loso_acc|pct1}}", "{{served.loso_f1|f3}}", "{{served.loso_auc|f3}}"],
               ["Lockbox (8 subj.)", "{{served.lockbox_acc|pct1}}", "{{served.lockbox_f1|f3}}", "{{served.lockbox_auc|f3}}"]]
    tbl = "<table>" + "".join("<tr>" + "".join((f"<th>{T(c)}</th>" if i == 0 else f"<td>{T(c)}</td>") for c in r) + "</tr>" for i, r in enumerate(metrics)) + "</table>"
    authors = ", ".join(m["name"] for m in INFO.get("team", []))   # SRNs are shown under the photos
    css = f"""
@page {{ size: 420mm 297mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; width: 420mm; height: 297mm; font-family: Arial, Helvetica, sans-serif; color: #1a1a1a; }}
.page {{ width: 420mm; height: 297mm; padding: 6mm 8mm 5mm; display: flex; flex-direction: column; }}
.head {{ display: flex; height: 47mm; gap: 1.5mm; }}
.logo {{ width: 40mm; border: 0.5mm solid #000; display: flex; align-items: center; justify-content: center; background: #fff; }}
.logo img {{ width: 34mm; }}
.band {{ flex: 1; background: {COL['navy']}; color: #fff; text-align: center; display: flex; flex-direction: column; justify-content: center; padding: 0 8mm; }}
.band h1 {{ margin: 0 0 2mm; font-size: 44pt; line-height: 1.04; }}
.band p {{ margin: 0; font-size: 16pt; font-weight: bold; letter-spacing: 1pt; line-height: 1.3; }}
.cols {{ flex: 1; display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr) minmax(0,1fr); margin-top: 3mm; min-height: 0; overflow: hidden; }}
.col {{ padding: 0 3.5mm; display: flex; flex-direction: column; gap: 2mm; min-height: 0; }}
.col + .col {{ border-left: 0.8mm solid {COL['rule']}; }}
.pill {{ border-radius: 30mm; color: #fff; font-weight: bold; font-size: 24pt; line-height: 1.05; text-align: center; padding: 2.2mm 4mm; }}
.c1 .pill {{ background: {COL['blue']}; }} .c2 .pill {{ background: {COL['green']}; }} .c3 .pill {{ background: {COL['purple']}; }}
ul {{ margin: 0; padding-left: 5.5mm; font-size: 16pt; line-height: 1.2; }}
li {{ margin-bottom: 0.6mm; }}
.fig img {{ width: 100%; display: block; }}
.cap {{ font-size: 12pt; color: #444; margin-top: 0.8mm; }}
table {{ border-collapse: collapse; width: 100%; font-size: 15pt; }}
th, td {{ border: 0.3mm solid #bbb; padding: 1.2mm 2mm; text-align: center; }}
th {{ background: #eef6fa; }} td:first-child {{ text-align: left; }}
.people {{ display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 2.5mm 3mm; width: 94%; margin: auto auto 0; padding-top: 2mm; }}
.person.guide {{ grid-column: 2 / 4; }}
.person.guide img {{ width: calc((100% - 3mm) / 2); margin: 0 auto; }}
.person {{ text-align: center; font-size: 10pt; line-height: 1.1; }}
.person img {{ width: 100%; aspect-ratio: 1/1; object-fit: cover; object-position: top; border: 0.3mm solid #ccc; border-radius: 1mm; display: block; }}
.ph {{ width: 100%; aspect-ratio: 4/5; border: 0.4mm dashed #888; display: flex; align-items: center; justify-content: center; color: #999; font-size: 11pt; }}
.pn {{ font-weight: bold; margin-top: 1mm; white-space: nowrap; }} .ps {{ color: #555; font-size: 8pt; white-space: nowrap; }}
.authors {{ font-size: 15pt; }}
.todo, .todo-in {{ background: #fff3b0; color: #8a5a00; }}
.todo {{ padding: 4mm; font-size: 13pt; }}
.key {{ background: #f3f9e8; border-left: 1.5mm solid {COL['green']}; padding: 2mm 3mm; font-size: 15pt; line-height: 1.3; }}
"""
    KEY = T("Honest cross-subject accuracy is <b>{{served.loso_acc|pct1}}</b> (lockbox <b>{{served.lockbox_acc|pct1}}</b>); high within-subject numbers come from the protocol, not the model.")
    body = f"""
<div class="page">
 <div class="head"><div class="logo"><img src="{logo_png()}"></div>
  <div class="band"><h1>{title}</h1><p>Department of Computer Science and Engineering</p><p>PES University, RR Campus, Bengaluru - 560085.</p></div></div>
 <div class="cols">
  <div class="col c1">
   <div class="pill">PROBLEM STATEMENT</div>
   {ul(["Classify Low (0-back) vs High (3-back) workload from EEG + fNIRS, for a person the model has never seen",
        "Data: TU Berlin n-back, 26 subjects; pipeline + web demo"])}
   <div class="pill">KEY FEATURES</div>
   {ul(["**Leakage audit** before every fold",
        "**Controlled protocol study**: same data, only the split changes",
        "**Explainable**: SHAP, attention gates per prediction"])}
   <div class="pill">RESULTS AND DISCUSSION</div>
   {tbl}
   <div class="fig" style="width:90%;margin:0 auto">{img(os.path.join(FIG, 'f_protocol_results.png'))}<div class="cap">Shuffling overlapping windows inflates accuracy; grouping by trial removes it.</div></div>
   {ul(["No 42-arm variant beat the baseline by +1 SE; HbR features and per-subject normalisation are essential"])}
  </div>
  <div class="col c2">
   <div class="pill">OBJECTIVES</div>
   {ul(["Reproducible EEG + fNIRS feature pipeline",
        "Dual-stream network with attention fusion",
        "Honest cross-subject estimate: 26-fold LOSO + lockbox used once",
        "Measure how much the evaluation protocol alone changes accuracy"])}
   <div class="pill">PROPOSED METHODOLOGY</div>
   <div class="fig">{img(os.path.join(FIG, 'f_data_pipeline.png'))}</div>
   {ul(["1,476 features per 10 s window → two MLP encoders + sigmoid attention gates",
        "Python, PyTorch, scikit-learn, FastAPI, React"])}
   <div class="people">{photo_frames()}</div>
  </div>
  <div class="col c3">
   <div class="pill">SYSTEM ARCHITECTURE</div>
   <div class="fig">{img(os.path.join(FIG, 'f_system_architecture.png'))}</div>
   {ul(["Research framework → frozen serving bundle → frontend UI/UX",
        "FastAPI on CPU (~{{demo.predict_ms_median|f0}} ms per prediction) + React frontend"])}
   <div class="pill">CONCLUSION AND FUTURE WORK</div>
   <div class="key">{KEY}</div>
   {ul(["Signal is mainly haemodynamic: fNIRS {{shap.fnirs_share|pct0}} of SHAP attribution",
        "Future: few-shot calibration, self-supervised encoders, wearables",
        "Uses: operator monitoring, adaptive interfaces"])}
  </div>
 </div>
</div>"""
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Poster</title><style>{css}</style></head><body>{T(body)}</body></html>"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v1"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    h = build_html()
    src = os.path.join(OUT, "poster.html"); open(src, "w", encoding="utf-8").write(h)
    pdf = os.path.join(OUT, f"Poster_{a.version}.pdf"); png = os.path.join(OUT, f"Poster_{a.version}_preview.png")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from capture_app import chromium_path
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=chromium_path())
        pg = br.new_page(viewport={"width": 1587, "height": 1123})
        pg.goto("file:///" + src.replace("\\", "/")); pg.wait_for_timeout(500)
        over = pg.evaluate("""() => [...document.querySelectorAll('.col')].map(c => c.scrollHeight - c.clientHeight)""")
        pg.pdf(path=pdf, width="420mm", height="297mm", print_background=True)
        pg.screenshot(path=png)
        br.close()
    import pymupdf
    d = pymupdf.open(pdf); r = d[0].rect
    print(f"pages={len(d)} size={r.width / 72 * 25.4:.1f}x{r.height / 72 * 25.4:.1f} mm  column overflow px={over}")
    print("unresolved:", sorted(set(BR.LOG["unresolved_tokens"])))


if __name__ == "__main__":
    main()
