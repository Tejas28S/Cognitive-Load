"""Quality gates 2 + 3: identity/metric consistency across D1-D6 and a placeholder sweep.
Checks every deliverable against project_info.yaml and facts/results.json. Exit code 1 if any
identity or metric check fails. Placeholders (TODO, template text) are reported, not failed,
because missing identity data is an expected, listed human action.
    python scripts/consistency_check.py
Output: work/consistency_report.json
"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR

SUB = BR.SUB; INFO = BR.INFO; D = os.path.join(SUB, "deliverables")


def text_docx(p):
    import docx
    d = docx.Document(p); out = [x.text for x in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            for c in r.cells: out.append(c.text)
    for s in d.sections:
        for hf in (s.header, s.footer):
            out += [x.text for x in hf.paragraphs]
    return "\n".join(out)


def text_pptx(p):
    from pptx import Presentation
    out = []
    for s in Presentation(p).slides:
        for sh in s.shapes:
            if sh.has_text_frame: out.append(sh.text_frame.text)
            if sh.has_table:
                for r in sh.table.rows:
                    for c in r.cells: out.append(c.text)
    return "\n".join(out)


def latest(pattern):
    c = sorted(glob.glob(os.path.join(D, pattern)), key=os.path.getmtime)
    return c[-1] if c else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = {
        "D1 report": latest("D1_Report/Report_v*.docx"),
        "D2 paper": os.path.join(D, "D2_Paper", "paper.tex"),
        "D3 poster": os.path.join(D, "D3_Poster", "poster.html"),
        "D4 slides": latest("D4_PPT/ESA_Phase3_v*.pptx"),
        "D5 runbook": os.path.join(D, "D5_Demo", "DEMO_RUNBOOK.md"),
        "D6 Q&A": os.path.join(D, "D6_QA", "QA_PREP.md"),
    }
    texts = {}
    for k, p in files.items():
        if not p or not os.path.isfile(p): texts[k] = None; continue
        if p.endswith(".docx"): t = text_docx(p)
        elif p.endswith(".pptx"): t = text_pptx(p)
        else: t = open(p, encoding="utf-8").read()
        t = t.replace("\\,\\%", "%").replace("\\%", "%").replace(" ", " ")
        t = re.sub(r"<[^>]+>", " ", t) if p.endswith(".html") else t
        texts[k] = re.sub(r"[ \t]+", " ", t.replace("\\&", "&").replace("~", " "))

    def variants(v):
        return {f"{v * 100:.1f}%", f"{v * 100:.2f}%", f"{v * 100:.0f}%", f"{v * 100:.1f} %", f"{v * 100:.2f} %"}

    checks = []
    title = INFO["project_title"]; names = [m["name"] for m in INFO.get("team", [])]
    srns = [m["srn"] for m in INFO.get("team", []) if m.get("srn")]
    metrics = {"LOSO accuracy": BR.lookup("served.loso_acc"), "lockbox accuracy": BR.lookup("served.lockbox_acc")}
    f1 = BR.lookup("served.loso_f1")
    need = {   # which checks apply to which deliverable
        "D1 report": ["title", "names", "srns", "guide", "metrics", "f1"],
        "D2 paper": ["title", "names", "guide", "metrics"],
        "D3 poster": ["title", "names", "srns", "guide", "metrics", "f1"],
        "D4 slides": ["title", "names", "guide", "metrics", "f1"],
        "D5 runbook": [],
        "D6 Q&A": ["title", "guide", "metrics"],
    }
    for k, t in texts.items():
        if t is None: checks.append(dict(doc=k, check="exists", ok=False)); continue
        flat = re.sub(r"\s+", " ", t)
        for c in need[k]:
            if c == "title": checks.append(dict(doc=k, check="title", ok=title in flat))
            if c == "names":
                for n in names: checks.append(dict(doc=k, check=f"name {n}", ok=n in flat))
            if c == "srns":
                for s in srns: checks.append(dict(doc=k, check=f"SRN {s}", ok=s in flat))
            if c == "guide": checks.append(dict(doc=k, check="guide", ok=INFO["guide"]["name"] in flat))
            if c == "metrics":
                for mk, v in metrics.items():
                    checks.append(dict(doc=k, check=mk, ok=any(x in flat for x in variants(v))))
            if c == "f1":
                checks.append(dict(doc=k, check="LOSO macro F1", ok=any(x in flat for x in (f"{f1:.3f}", f"{f1:.4f}", f"{f1 * 100:.1f}%"))))
    sweep_pat = ["<SRN", "Name 1", "Title of the project", "Title of the Project", "name1_name2", "Lorem", "TODO", "⚠", "{{"]
    sweep = {}
    for k, t in texts.items():
        if not t: continue
        t = t.replace(r"\graphicspath{{", "")                 # LaTeX syntax, not a template token
        hits = {p: len(re.findall(re.escape(p), t)) for p in sweep_pat}
        hits[r"\todo{"] = t.count(r"\todo{")                  # paper placeholders (rendered red in the PDF)
        sweep[k] = {p: n for p, n in hits.items() if n}
        todo_lines = sorted(set(m.strip() for m in re.findall(r"(?:⚠ ?TODO|\\todo\{|TODO)[^\n|]{0,90}", t)))
        sweep[k]["todo_items"] = todo_lines[:40]
    fails = [c for c in checks if not c["ok"]]
    rep = dict(files={k: (os.path.relpath(v, SUB) if v else None) for k, v in files.items()}, checks=checks, failures=fails, placeholder_sweep=sweep)
    json.dump(rep, open(os.path.join(SUB, "work", "consistency_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(checks)} identity/metric checks, {len(fails)} failed")
    for f in fails: print("  FAIL", f["doc"], "-", f["check"])
    for k, v in sweep.items():
        print(f"  sweep {k}: " + ", ".join(f"{p}={n}" for p, n in v.items() if p != "todo_items"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
