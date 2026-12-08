"""D2 - IEEE conference paper: fill work/paper/paper_template.tex with facts, authors and verified references.
    python scripts/build_paper.py [--compile]
Output: deliverables/D2_Paper/paper.tex, references.bib, figures/, paper.pdf (if a TeX engine is available)
LaTeX engine: latexmk/pdflatex if on PATH, otherwise a local tectonic.exe in work/tools/ (see BUILD_LOG.md).
"""
import argparse, json, os, re, shutil, subprocess, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR

SUB = BR.SUB; INFO = BR.INFO
OUT = os.path.join(SUB, "deliverables", "D2_Paper")
FIG = os.path.join(SUB, "assets", "figures")
SUP = str.maketrans("\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "-0123456789")


def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}
    return "".join(rep.get(c, c) for c in s)


def token(m):
    path, _, f = m.group(1).partition("|"); f = f.strip()
    try:
        v = BR.lookup(path.strip())
    except Exception:
        BR.LOG["unresolved_tokens"].append(path)
        return r"\todo{" + tex_escape(path) + "}"
    if f == "tp":                                           # p-value inside math mode
        if v == 0: return "<0.001"
        if v < 0.0005:
            e = int(f"{v:e}".split("e")[1]); return f"{v / 10 ** e:.1f}\\times10^{{{e}}}"
        return f"{v:.3f}"
    out = BR.fmt(v, f)
    out = out.replace("%", r"\,\%").replace("\u2212", "$-$").replace("\u00d7", r"$\times$")
    out = re.sub(r"10([\u207b\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)", lambda mm: "$10^{" + mm.group(1).translate(SUP) + "}$", out)
    return out


def authors():
    aff = r"\textit{Dept. of Computer Science and Engineering} \\ \textit{PES University}, Bengaluru, India"
    people = [m["name"] for m in INFO.get("team", [])] + [INFO["guide"]["name"]]
    return "\n\\and\n".join(r"\IEEEauthorblockN{" + tex_escape(n) + "}\n\\IEEEauthorblockA{" + aff + "}" for n in people)


def bibliography(tex):
    order = []
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            k = k.strip()
            if k not in order: order.append(k)
    items = []
    for k in order:
        r = BR.REFS.get(k)
        if not r: BR.LOG["warnings"].append(f"paper cites unknown {k}"); continue
        items.append(f"\\bibitem{{{k}}}\n{tex_escape(r['ieee'])}")
    return "\\begin{thebibliography}{" + str(len(items)) + "}\n" + "\n\n".join(items) + "\n\\end{thebibliography}", order


def fetch_bibtex(keys):
    """BibTeX for each cited DOI, from doi.org content negotiation (only DOIs are sent)."""
    out = []
    for k in keys:
        r = BR.REFS[k]
        try:
            req = urllib.request.Request("https://doi.org/" + r["doi"], headers={"Accept": "application/x-bibtex", "User-Agent": "bib-fetch/1.0"})
            b = urllib.request.urlopen(req, timeout=20).read().decode("utf-8").strip()
            b = re.sub(r"^@(\w+)\{[^,]*,", lambda m: "@" + m.group(1) + "{" + k + ",", b, count=1)
            out.append(b)
        except Exception as e:
            out.append(f"% {k}: BibTeX fetch failed ({e}); IEEE string: {r['ieee']}")
    return "\n\n".join(out) + "\n"


def engine():
    for exe in ("latexmk", "pdflatex"):
        if shutil.which(exe): return exe
    t = os.path.join(SUB, "work", "tools", "tectonic.exe")
    return t if os.path.isfile(t) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--compile", action="store_true"); ap.add_argument("--bib", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    tex = open(os.path.join(SUB, "work", "paper", "paper_template.tex"), encoding="utf-8").read()
    tex = tex.replace("<<AUTHORS>>", authors()).replace("<<TITLE>>", tex_escape(INFO["project_title"]))
    tex = re.sub(r"\{\{([^}]+)\}\}", token, tex)
    bib, order = bibliography(tex)
    tex = tex.replace("<<BIBLIOGRAPHY>>", bib)
    tex = tex.replace(r"\usepackage{graphicx}", "\\usepackage{graphicx}\n\\usepackage[T1]{fontenc}\n\\graphicspath{{figures/}}")
    for f in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex):
        for ext in (".pdf", ".png"):
            src = os.path.join(FIG, f + ext)
            if os.path.isfile(src): shutil.copy(src, os.path.join(OUT, "figures", f + ext)); break
        else:
            BR.LOG["warnings"].append(f"paper figure missing: {f}")
    open(os.path.join(OUT, "paper.tex"), "w", encoding="utf-8").write(tex)
    if a.bib or not os.path.isfile(os.path.join(OUT, "references.bib")):
        open(os.path.join(OUT, "references.bib"), "w", encoding="utf-8").write(fetch_bibtex(order))
    print("citations:", len(order), "unresolved:", sorted(set(BR.LOG["unresolved_tokens"])), "warnings:", BR.LOG["warnings"])
    if a.compile:
        e = engine()
        if not e: print("no TeX engine: compile on Overleaf (upload paper.tex + figures/)"); return
        cmd = [e, "-pdf", "-interaction=nonstopmode", "paper.tex"] if e.endswith("latexmk") else \
              ([e, "-interaction=nonstopmode", "paper.tex"] if e.endswith("pdflatex") else [e, "--keep-logs", "paper.tex"])
        r = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
        if e.endswith("pdflatex"): subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
        log = (r.stdout + r.stderr)
        open(os.path.join(SUB, "work", "paper", "compile.log"), "w", encoding="utf-8").write(log)
        warn = [l for l in log.splitlines() if re.search(r"undefined|Overfull|Error|error:", l)]
        print("compile rc", r.returncode, "issues:", len(warn)); print("\n".join(warn[:25]))
        import pymupdf
        if os.path.isfile(os.path.join(OUT, "paper.pdf")): print("pages:", len(pymupdf.open(os.path.join(OUT, "paper.pdf"))))


if __name__ == "__main__":
    main()
