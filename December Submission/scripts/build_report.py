"""D1 - Build the Capstone Phase-3 report (.docx + .pdf) from the template pages and work/report/*.md.

Sources of truth: project_info.yaml (identity), facts/results.json (numbers), facts/references_verified.json (refs).
The original templates are never modified: copies are filled in memory.
    python scripts/build_report.py [--version v1] [--no-pdf]
Output: deliverables/D1_Report/Report_<version>.docx / .pdf  and work/report_build_log.json
"""
import argparse, copy, io, json, os, re, sys
import yaml
import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

SUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(SUB, "templates", "Report_initial_Pages", "Report initial Pages(Pg 1-10)")
MD_DIR = os.path.join(SUB, "work", "report")
FIG_DIRS = [os.path.join(SUB, "assets", "figures"), os.path.join(SUB, "assets", "screenshots")]
CHAPTER_FILES = ["ch01_03.md", "ch04_05.md", "ch06_07.md", "ch08_09.md"]
BODY_FONT, HEADING_FONT, CODE_FONT = "Times New Roman", "Segoe UI Semibold", "Courier New"
# Headings use a semibold face (a bold weight, lighter than Bookman Old Style). HEADING_BOLD stays False for a
# *Semibold face so Word does not synthesise an extra-heavy weight; set HEADING_FONT = "Bookman Old Style" and
# HEADING_BOLD = True to return to the guideline default.
HEADING_BOLD = "semibold" not in HEADING_FONT.lower()
HEADING_COLOR = (0, 0, 0)                         # black (team request, 8 Dec)
TEXT_W_CM = 17.0                       # A4 21.0 cm - 2 x 2.00 cm margins
MML2OMML = r"C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL"
TODO = "\u26a0 TODO"
LOG = dict(todos=[], warnings=[], unresolved_tokens=[], equations_fallback=[])

# ============================================================== inputs
INFO = yaml.safe_load(open(os.path.join(SUB, "project_info.yaml"), encoding="utf-8"))
FACTS = {f["id"]: f["value"] for f in json.load(open(os.path.join(SUB, "facts", "results.json"), encoding="utf-8"))["facts"]}
REFS = {r["key"]: r for r in json.load(open(os.path.join(SUB, "facts", "references_verified.json"), encoding="utf-8"))}


def todo(what):
    LOG["todos"].append(what)
    return f"{TODO}: {what}"


def val(x, what):
    return x if (x not in (None, "") and x != []) else todo(what)


# ============================================================== fact tokens
def lookup(path):
    parts = path.split(".")
    for k in range(len(parts), 0, -1):
        fid = ".".join(parts[:k])
        if fid in FACTS:
            v = FACTS[fid]
            for p in parts[k:]:
                v = v[p]
            return v
    raise KeyError(path)


MINUS = "\u2212"


def fmt(v, f):
    if f in (None, "", "raw"): return str(v)
    if f == "pct0": return f"{v * 100:.0f}%"
    if f == "pct1": return f"{v * 100:.1f}%"
    if f == "pct2": return f"{v * 100:.2f}%"
    if f == "f0": return f"{v:.0f}"
    if f in ("f1", "f2", "f3", "f4"): return f"{v:.{f[1]}f}".replace("-", MINUS)
    if f == "sf3": return (f"+{v:.3f}" if v >= 0 else f"{MINUS}{abs(v):.3f}")
    if f == "int": return f"{int(v):,}"
    if f == "pp": return f"{abs(v) * 100:.1f}"
    if f == "spp": return (f"+{v * 100:.1f}" if v >= 0 else f"{MINUS}{abs(v) * 100:.1f}")
    if f == "p":
        if v < 0.0005:
            if v == 0: return "< 0.001"
            e = int(f"{v:e}".split("e")[1]); m = v / 10 ** e
            sup = str(e).translate(str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
            return f"{m:.1f} \u00d7 10{sup}"
        return f"{v:.3f}"
    raise ValueError(f)


def fill_tokens(text):
    def rep(m):
        path, _, f = m.group(1).partition("|")
        try:
            return fmt(lookup(path.strip()), f.strip())
        except Exception:
            LOG["unresolved_tokens"].append(path)
            return f"{TODO}({path})"
    out = re.sub(r"\{\{([^}]+)\}\}", rep, text)
    return out.replace("= < ", "< ")


# ============================================================== markdown parsing
def split_row(line):
    prot = re.sub(r"\{\{[^}]*\}\}", lambda m: m.group(0).replace("|", "\x00"), line.strip())
    return [c.strip().replace("\x00", "|") for c in prot.strip("|").split("|")]


def parse_md(text):
    """-> list of blocks (dict kind=...)."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    lines = text.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        ln = lines[i]; s = ln.strip()
        if not s: i += 1; continue
        m = re.match(r"^(#{1,3}) (.+)$", s)
        if m:
            blocks.append(dict(kind="h", level=len(m.group(1)), text=m.group(2).strip())); i += 1; continue
        if s.startswith("```"):
            kind = s[3:].strip(); body = []; i += 1
            while not lines[i].strip().startswith("```"):
                body.append(lines[i]); i += 1
            i += 1
            m = re.match(r"^(algorithm)\s+(.*?)\s*\{#(alg:[\w]+)\}$", kind)
            if m: blocks.append(dict(kind="alg", title=m.group(2), id=m.group(3), lines=body))
            else: blocks.append(dict(kind="code", lines=body))
            continue
        m = re.match(r"^\$\$(.+)\$\$\s*\{#(eq:[\w]+)\}$", s)
        if m: blocks.append(dict(kind="eq", tex=m.group(1).strip(), id=m.group(2))); i += 1; continue
        m = re.match(r"^!\[(.*)\]\(([^)]+)\)\{#(fig:[\w]+)(?:\s+width=([\d.]+))?\}$", s)
        if m:
            blocks.append(dict(kind="fig", caption=m.group(1), file=m.group(2), id=m.group(3), width=float(m.group(4) or 15)))
            i += 1; continue
        m = re.match(r"^Table:\s*(.*?)\s*\{#(tab:[\w]+)\}$", s)
        if m:
            cap, tid = m.group(1), m.group(2); i += 1
            while not lines[i].strip(): i += 1
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            blocks.append(dict(kind="table", caption=cap, id=tid, header=rows[0], rows=rows[2:])); continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            blocks.append(dict(kind="table", caption=None, id=None, header=rows[0], rows=rows[2:])); continue
        m = re.match(r"^- (.+)$", s)
        if m: blocks.append(dict(kind="li", text=m.group(1), num=None)); i += 1; continue
        m = re.match(r"^(\d+)\. (.+)$", s)
        if m: blocks.append(dict(kind="li", text=m.group(2), num=int(m.group(1)))); i += 1; continue
        para = [s]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|```|\$\$|!\[|Table:|\||- |\d+\. )", lines[i].strip()):
            para.append(lines[i].strip()); i += 1
        blocks.append(dict(kind="p", text=" ".join(para)))
    return blocks


# ============================================================== numbering pass
def number_blocks(chapters):
    """chapters: list of (prefix, title, blocks). Assign labels and citation order."""
    labels, cite_order = {}, []
    for prefix, _, blocks in chapters:
        c = dict(fig=0, tab=0, eq=0, alg=0); h2 = h3 = 0
        for b in blocks:
            if b["kind"] == "h" and b["level"] == 2: h2 += 1; h3 = 0; b["num"] = f"{prefix}.{h2}"
            elif b["kind"] == "h" and b["level"] == 3: h3 += 1; b["num"] = f"{prefix}.{h2}.{h3}"
            for k in ("fig", "table", "eq", "alg"):
                if b["kind"] == k:
                    key = "tab" if k == "table" else k
                    if b.get("id") or k != "table":
                        c[key] += 1; b["label"] = f"{prefix}.{c[key]}"
                        if b.get("id"): labels[b["id"]] = b["label"]
    # citation order: scan all text in reading order
    def scan(t):
        for grp in re.findall(r"\[(@[^\]]+)\]", t):
            for key in re.findall(r"@([\w:]+)", grp):
                if ":" not in key and key not in cite_order: cite_order.append(key)
    for _, _, blocks in chapters:
        for b in blocks:
            for fld in ("text", "caption"):
                if b.get(fld): scan(b[fld])
            if b["kind"] == "table":
                for r in [b["header"]] + b["rows"]:
                    for cell in r: scan(cell)
    return labels, cite_order


def resolve_refs(text, labels, cite_order):
    def rep(m):
        keys = re.findall(r"@([\w:]+)", m.group(1)); out = []
        for k in keys:
            if ":" in k:
                lab = labels.get(k)
                if lab is None: LOG["warnings"].append(f"unknown label {k}"); lab = f"{TODO}({k})"
                out.append(f"({lab})" if k.startswith("eq:") else lab)
            else:
                if k not in REFS: LOG["warnings"].append(f"unknown citation {k}")
                out.append(f"[{cite_order.index(k) + 1}]")
        return ", ".join(out)
    return re.sub(r"\[(@[^\]]+)\]", rep, text)


# ============================================================== low-level docx helpers
_xslt = None


def tex_to_omml(tex):
    global _xslt
    import latex2mathml.converter as l2m
    if _xslt is None: _xslt = etree.XSLT(etree.parse(MML2OMML))
    mml = l2m.convert(tex)
    om = _xslt(etree.fromstring(mml)).getroot()
    return om


def set_run_font(run, name=BODY_FONT, size=12, bold=None, italic=None, color=(0, 0, 0)):
    run.font.name = name; run.font.size = Pt(size)
    rpr = run._r.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), name)
    if bold is not None: run.bold = bold
    if italic is not None: run.italic = italic
    if color is not None: run.font.color.rgb = RGBColor(*color)


def para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5, before=0, after=6, keep_next=False, indent=None, hanging=None):
    pf = p.paragraph_format
    p.alignment = align; pf.line_spacing = spacing; pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.keep_with_next = keep_next
    if indent is not None: pf.left_indent = Cm(indent)
    if hanging is not None: pf.first_line_indent = Cm(-hanging)


def add_field(p, instr, placeholder="1", size=12, font=BODY_FONT, bold=None):
    """Complex field (begin / instr / separate / result / end)."""
    def r_(child):
        r = p.add_run(); set_run_font(r, font, size, bold=bold); r._r.append(child); return r
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r_(b)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "; r_(it)
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r_(s)
    t = p.add_run(placeholder); set_run_font(t, font, size, bold=bold)
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r_(e)


def add_inline(p, text, size=12, font=BODY_FONT, base_bold=None):
    """Render inline markdown: **bold**, *italic*, `code`, $math$."""
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`|\$[^$]+\$|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))", text):
        if not part: continue
        if part.startswith("**") and part.endswith("**"):
            add_inline(p, part[2:-2], size, font, base_bold=True)
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); set_run_font(r, CODE_FONT, size - 1.5, bold=base_bold)
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            try:
                om = tex_to_omml(part[1:-1]); p._p.append(om)
            except Exception as ex:
                LOG["equations_fallback"].append(part); r = p.add_run(part[1:-1]); set_run_font(r, size=size, italic=True)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); set_run_font(r, font, size, bold=base_bold, italic=True)
        else:
            if TODO in part:
                for seg in re.split(f"({re.escape(TODO)}[^ ,.;)]*(?:\\([^)]*\\))?)", part):
                    if not seg: continue
                    r = p.add_run(seg); set_run_font(r, font, size, bold=base_bold)
                    if seg.startswith(TODO): r.font.highlight_color = 7     # yellow
            else:
                r = p.add_run(part); set_run_font(r, font, size, bold=base_bold)


def strip_highlights(path):
    """Remove every yellow text highlight, including the ones the university
    template uses to mark its fill-in fields (course code, semester dates)."""
    d = docx.Document(path)
    parts = [d.element.body]
    for sec in d.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer,
                   sec.even_page_header, sec.even_page_footer):
            parts.append(hf._element)
    n = 0
    for el in parts:
        for hl in list(el.iter(qn("w:highlight"))):
            hl.getparent().remove(hl); n += 1
    # Headings and titles in black only (team request, 8 Dec): recolour any blue text,
    # including the template's blue cover title and Team ID. Red/black text is untouched.
    for el in parts:
        for c in el.iter(qn("w:color")):
            v = (c.get(qn("w:val")) or "").lower()
            if len(v) == 6 and v != "auto":
                r, g, b = int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
                if b > r + 40 and b > 90:
                    c.set(qn("w:val"), "000000")
                    for att in ("w:themeColor", "w:themeShade", "w:themeTint"):
                        if c.get(qn(att)) is not None: del c.attrib[qn(att)]
    d.save(path)
    LOG["highlights_removed"] = n


def set_cell_shading(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)


def set_table_borders(table, sz=4):
    tblPr = table._tbl.tblPr
    w = tblPr.find(qn("w:tblW"))
    if w is None: w = OxmlElement("w:tblW"); tblPr.append(w)
    w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000")
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "808080"); b.append(e)
    tblPr.append(b)


def para_border(p, sides=("bottom",), sz=6):
    pPr = p._p.get_or_add_pPr(); bd = OxmlElement("w:pBdr")
    for s in sides:
        e = OxmlElement(f"w:{s}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "1"); e.set(qn("w:color"), "000000"); bd.append(e)
    pPr.append(bd)


def seq_caption(doc, kind, prefix, text, align=WD_ALIGN_PARAGRAPH.CENTER):
    """'Figure 6.1: text' with a SEQ field so Word's List of Figures/Tables can collect it."""
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {prefix}."); set_run_font(r, size=11, bold=True)
    add_field(p, f"SEQ {kind} \\* ARABIC \\s 1", "1", size=11, bold=True)
    r = p.add_run(": "); set_run_font(r, size=11, bold=True)
    add_inline(p, text, size=11)
    para_fmt(p, align=align, spacing=1.0, before=3, after=10)
    return p


def find_image(name):
    for d in FIG_DIRS:
        f = os.path.join(d, name)
        if os.path.isfile(f): return f
    LOG["warnings"].append(f"missing image {name}"); return None


# ============================================================== body rendering
def heading(doc, level, text, num=None):
    style = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}[level]
    p = doc.add_paragraph(style=style)
    size = {1: 18, 2: 16, 3: 14}[level]
    if level == 1:
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.15, before=0, after=24, keep_next=True)
        lines = text.split("\n")
        for k, t in enumerate(lines):
            r = p.add_run(t); set_run_font(r, HEADING_FONT, size, bold=HEADING_BOLD, color=HEADING_COLOR)
            if k < len(lines) - 1: r.add_break()
    else:
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.15, before=12 if level == 2 else 8, after=6, keep_next=True)
        r = p.add_run(f"{num}  {text}" if num else text); set_run_font(r, HEADING_FONT, size, bold=HEADING_BOLD, color=HEADING_COLOR)
    p.paragraph_format.page_break_before = False
    return p


def render_blocks(doc, blocks, prefix, labels, cite_order):
    R = lambda t: resolve_refs(fill_tokens(t), labels, cite_order)
    for b in blocks:
        k = b["kind"]
        if k == "h" and b["level"] > 1:
            heading(doc, b["level"], fill_tokens(b["text"]), b.get("num"))
        elif k == "p":
            p = doc.add_paragraph(); add_inline(p, R(b["text"])); para_fmt(p)
        elif k == "li":
            p = doc.add_paragraph()
            mark = f"{b['num']}." if b["num"] else "\u2022"
            r = p.add_run(mark + "\t"); set_run_font(r)
            add_inline(p, R(b["text"]))
            para_fmt(p, indent=0.9, hanging=0.6, after=3)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
        elif k == "eq":
            p = doc.add_paragraph()
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Cm(TEXT_W_CM / 2), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Cm(TEXT_W_CM), WD_TAB_ALIGNMENT.RIGHT)
            r = p.add_run("\t"); set_run_font(r)
            try:
                p._p.append(tex_to_omml(b["tex"]))
            except Exception:
                LOG["equations_fallback"].append(b["tex"]); r = p.add_run(b["tex"]); set_run_font(r, italic=True)
            r = p.add_run(f"\t({b['label']})"); set_run_font(r)
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.15, before=6, after=6)
        elif k == "fig":
            f = find_image(b["file"])
            p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, before=6, after=2, keep_next=True)
            if f: p.add_run().add_picture(f, width=Cm(min(b["width"], TEXT_W_CM)))
            else: add_inline(p, todo(f"figure {b['file']}"))
            seq_caption(doc, "Figure", prefix, R(b["caption"]))
        elif k == "table":
            if b["caption"]:
                cp = seq_caption(doc, "Table", prefix, R(b["caption"])); cp.paragraph_format.keep_with_next = True
                cp.paragraph_format.space_before = Pt(8); cp.paragraph_format.space_after = Pt(4)
            ncol = len(b["header"])
            t = doc.add_table(rows=1 + len(b["rows"]), cols=ncol); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(t)
            for ri, row in enumerate([b["header"]] + b["rows"]):
                for ci in range(ncol):
                    cell = t.cell(ri, ci); cell.text = ""
                    cp_ = cell.paragraphs[0]
                    add_inline(cp_, R(row[ci] if ci < len(row) else ""), size=10.5, base_bold=True if ri == 0 else None)
                    para_fmt(cp_, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=0)
                    if ri == 0: set_cell_shading(cell, "DCE3EE")
            # column widths in proportion to content (equal widths squeeze long text columns)
            plain = [[re.sub(r"\{\{[^}]*\}\}", "00.0%", (row[ci] if ci < len(row) else "")) for ci in range(ncol)] for row in [b["header"]] + b["rows"]]
            lens = [sorted(len(r[ci]) for r in plain) for ci in range(ncol)]
            wt = [max(6.0, 0.5 * l[-1] + 0.5 * l[len(l) // 2]) for l in lens]
            total_cm = 17.0
            word_min = [max(len(w_) for r in plain for w_ in (re.sub(r"[`*]", "", r[ci]).split() or [""])) * 0.21 + 0.45 for ci in range(ncol)]
            widths = [max(1.6, word_min[ci], total_cm * wt[ci] / sum(wt)) for ci in range(ncol)]
            for _ in range(3):                             # shrink only the columns that have room to spare
                extra = sum(widths) - total_cm
                if extra <= 0.01: break
                flex = [ci for ci in range(ncol) if widths[ci] > max(1.6, word_min[ci]) + 0.05]
                room = sum(widths[ci] - max(1.6, word_min[ci]) for ci in flex) or 1
                for ci in flex: widths[ci] -= extra * (widths[ci] - max(1.6, word_min[ci])) / room
            t.autofit = False
            tblPr = t._tbl.tblPr; lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
            for gc, w_ in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths): gc.set(qn("w:w"), str(int(w_ / 2.54 * 1440)))
            for row in t.rows:
                for ci, cell in enumerate(row.cells): cell.width = Cm(widths[ci])
            # repeat header row
            trPr = t.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
            sp = doc.add_paragraph(); para_fmt(sp, spacing=1.0, after=4)
        elif k in ("alg", "code"):
            if k == "alg":
                cp = doc.add_paragraph(); para_fmt(cp, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, before=8, after=2, keep_next=True)
                r = cp.add_run(f"Algorithm {b['label']}: "); set_run_font(r, size=11, bold=True)
                r = cp.add_run(b["title"]); set_run_font(r, size=11, bold=True)
            t = doc.add_table(rows=1, cols=1); set_table_borders(t, 6); cell = t.cell(0, 0); set_cell_shading(cell, "F5F5F5")
            first = True
            for line in b["lines"]:
                cpp = cell.paragraphs[0] if first else cell.add_paragraph(); first = False
                r = cpp.add_run(line.replace("\t", "    ")); set_run_font(r, CODE_FONT, 8)
                para_fmt(cpp, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=0)
            sp = doc.add_paragraph(); para_fmt(sp, spacing=1.0, after=4)


def new_section(doc, first=False):
    if not first:
        doc.add_section(WD_SECTION.NEW_PAGE)


def build_body(chapters, labels, cite_order):
    doc = docx.Document()
    s = doc.sections[0]
    for k, b in enumerate(chapters):
        prefix, title, blocks = b
        new_section(doc, first=(k == 0))
        heading(doc, 1, title)
        render_blocks(doc, blocks, prefix, labels, cite_order)
    # references
    new_section(doc)
    heading(doc, 1, "REFERENCES")
    for n, key in enumerate(cite_order, 1):
        ref = REFS.get(key)
        txt = ref["ieee"] if ref else todo(f"reference {key}")
        p = doc.add_paragraph(); r = p.add_run(f"[{n}]\t"); set_run_font(r, size=11)
        add_inline(p, txt, size=11)
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.15, after=4, indent=1.0, hanging=1.0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
    return doc


# ============================================================== front matter (template copies)
def replace_in_paragraph(p, old, new):
    if old not in p.text: return False
    for r in p.runs:
        if old in r.text: r.text = r.text.replace(old, new); return True
    full = p.text.replace(old, new)                     # placeholder spans runs: collapse into first run
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    p.runs[0].text = full
    return True


def all_paragraphs(doc):
    for p in doc.paragraphs: yield p
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs: yield p


def fill_front_12(team, guide, desig, team_id, title):
    d = docx.Document(os.path.join(TPL, "Page 1-2.docx"))
    for p in all_paragraphs(d):
        replace_in_paragraph(p, "Title of the project", title)
        replace_in_paragraph(p, "Capstone Team Id", team_id)
        replace_in_paragraph(p, "<Name of the Guide>", guide)
        replace_in_paragraph(p, "Prof. Guide Name", guide)
        for i in range(4):
            mem = team[i] if i < len(team) else dict(name=todo(f"member {i + 1}"), srn="")
            replace_in_paragraph(p, f"<SRN {i + 1}>", val(mem.get("srn"), f"SRN of {mem['name']}"))
            replace_in_paragraph(p, f"Name {i + 1}", mem["name"])
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    if p.text.strip() == "Designation": replace_in_paragraph(p, "Designation", desig)
    # the template relies on page length to push the certificate to page 2; with shorter filled-in text its logo
    # slides onto the cover. Start the certificate block (the logo paragraph before the 2nd address line) on a new page.
    P = d.paragraphs
    addr = [i for i, p in enumerate(P) if "Established under Karnataka Act" in p.text]
    if len(addr) >= 2:
        k = addr[1] - 1
        while k > addr[0] and not P[k]._p.xpath(".//w:drawing|.//w:pict"): k -= 1
        start = k if k > addr[0] else addr[1]
        P[start].paragraph_format.page_break_before = True
        for p in P[addr[0] + 1:start]:                    # drop the template's empty spacer lines between the two
            if not p.text.strip() and not p._p.xpath(".//w:drawing|.//w:pict|.//w:br[@w:type='page']|.//w:sectPr"):
                p._p.getparent().remove(p._p)
    else:
        LOG["warnings"].append("certificate page start not found")
    return d


def fill_front_38(team, guide, desig, title, abstract_paras):
    d = docx.Document(os.path.join(TPL, "Page 3-8.docx"))
    P = d.paragraphs
    for p in all_paragraphs(d):
        replace_in_paragraph(p, "<Prof. Guide Name, Designation>", f"{guide}, {desig}")
        replace_in_paragraph(p, "Title of the project", title)
    # declaration table: SRN | Name | Signature
    t = d.tables[0]
    for i, row in enumerate(t.rows):
        mem = team[i] if i < len(team) else None
        cells = row.cells
        if mem:
            for p in cells[0].paragraphs: replace_in_paragraph(p, f"<SRN {i + 1}>", val(mem.get("srn"), f"SRN of {mem['name']}"))
            for p in cells[1].paragraphs: replace_in_paragraph(p, f"<Name {i + 1}>", mem["name"])
            for p in cells[2].paragraphs: replace_in_paragraph(p, "<Signature>", "")
    # acknowledgement (plural, order fixed by the instructions)
    ack = [
        f"We would like to express our gratitude to {guide}, Department of Computer Science and Engineering, PES University, for continuous guidance, assistance, and encouragement throughout the development of this UE23CS441A - Capstone Project Phase \u2013 3.",
        "We are grateful to the project coordinator, Dr. Chaitra B, for organizing, managing, and helping with the entire process.",
        "We take this opportunity to thank Dr. Shylaja S S, Chairperson, Department of Computer Science and Engineering, PES University, for all the knowledge and support we have received from the department. We would like to thank Dr. Sridhar K S, Registrar, PES University, for his help.",
        "We are deeply grateful to Prof. Jawahar Doreswamy, Chancellor \u2013 PES University, and Dr. Suryaprasad J, Vice-Chancellor, PES University, for providing us various opportunities and enlightenment every step of the way. Finally, this project could not have been completed without the continual support and encouragement we have received from our families and friends.",
    ]
    ack_idx = [i for i, p in enumerate(P) if p.text.startswith(("I would like", "I am grateful", "I take this", "I am deeply"))]
    assert len(ack_idx) == 4, ack_idx
    for i, txt in zip(ack_idx, ack):
        p = P[i]
        for r in p.runs[1:]: r._r.getparent().remove(r._r)
        p.runs[0].text = txt
        p.runs[0].font.name = BODY_FONT; p.runs[0].font.size = Pt(12)   # two template paragraphs inherit Liberation Serif
    # abstract
    ph = [p for p in P if p.text.startswith("[Write the Abstract")][0]
    anchor = ph
    for txt in abstract_paras:
        np_ = copy.deepcopy(ph._p); anchor._p.addnext(np_)
        newp = docx.text.paragraph.Paragraph(np_, ph._parent)
        for r in newp.runs[1:]: r._r.getparent().remove(r._r)
        newp.runs[0].text = ""
        add_inline(newp, txt, size=12)
        newp.runs[0]._r.getparent().remove(newp.runs[0]._r)
        para_fmt(newp, spacing=1.5, after=10)
        anchor = newp
    ph._p.getparent().remove(ph._p)
    # the template spaces pages with runs of empty paragraphs; these overflow once real text is in. Use page breaks.
    for k, p in enumerate(list(d.paragraphs)):
        if k > 6 and not p.text.strip() and not p._p.xpath(".//w:drawing|.//w:fldChar|.//w:pict"):
            p._p.getparent().remove(p._p)
    for p in d.paragraphs:
        if p.text.strip() in ("ACKNOWLEDGEMENT", "ABSTRACT", "TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES"):
            p.paragraph_format.page_break_before = True; p.paragraph_format.space_after = Pt(18)
    # TOC / LOF / LOT: replace the sample tables with live Word fields
    instrs = ['TOC \\o "1-2" \\h \\z \\u', 'TOC \\h \\z \\c "Figure"', 'TOC \\h \\z \\c "Table"']
    for tbl, instr in zip(d.tables[1:4], instrs):
        p_el = OxmlElement("w:p"); tbl._tbl.addprevious(p_el)
        fp = docx.text.paragraph.Paragraph(p_el, tbl._parent)
        add_field(fp, instr, "Right-click and choose Update Field to build this list.")
        para_fmt(fp, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.15)
        tbl._tbl.getparent().remove(tbl._tbl)
    return d


# ============================================================== headers / footers / page setup after merge
def clear_hf(hf):
    hf.is_linked_to_previous = False
    for el in list(hf._element): hf._element.remove(el)


def footer_line(hf, page_fmt_field=True):
    p0 = hf.add_paragraph(); para_border(p0, ("top",), 6); para_fmt(p0, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=0)
    ts = p0.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(TEXT_W_CM / 2), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Cm(TEXT_W_CM), WD_TAB_ALIGNMENT.RIGHT)
    r = p0.add_run("Dept. of CSE\t" + INFO["semester_label"] + "\tPage No. "); set_run_font(r, size=10)
    add_field(p0, "PAGE", "1", size=10)


def header_line(hf, logo_blob):
    p = hf.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=0)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W_CM), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run(INFO["short_title"] + "\t"); set_run_font(r, size=10, italic=True)
    p.add_run().add_picture(io.BytesIO(logo_blob), height=Cm(1.0))
    para_border(p, ("bottom",), 6)


def set_pgnum(section, fmt_=None, start=None):
    sp = section._sectPr
    for old in sp.findall(qn("w:pgNumType")): sp.remove(old)
    e = None
    if e is None:
        e = OxmlElement("w:pgNumType")
        after = [qn(f"w:{t}") for t in ("cols", "formProt", "vAlign", "noEndnote", "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid", "printerSettings")]
        nxt = next((c for c in sp if c.tag in after), None)
        if nxt is not None: nxt.addprevious(e)
        else: sp.append(e)
    if fmt_: e.set(qn("w:fmt"), fmt_)
    if start is not None: e.set(qn("w:start"), str(start))


def finalize(path, n_body_sections, logo_blob):
    d = docx.Document(path)
    S = d.sections
    for s in S:
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.0)
        s.header_distance = s.footer_distance = Cm(1.0)
    # front 1-2: nothing; front 3-8: centred roman page number
    clear_hf(S[0].header); clear_hf(S[0].footer); S[0].different_first_page_header_footer = False
    clear_hf(S[1].header); clear_hf(S[1].footer); S[1].different_first_page_header_footer = False
    p = S[1].footer.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, after=0)
    add_field(p, "PAGE", "iii", size=11)
    set_pgnum(S[1], "lowerRoman", 3)
    # body: header + footer, chapter first page footer only
    body = S[2:]
    assert len(body) == n_body_sections, (len(body), n_body_sections)
    for k, s in enumerate(body):
        s.different_first_page_header_footer = True
        if k == 0:
            clear_hf(s.header); header_line(s.header, logo_blob)
            clear_hf(s.footer); footer_line(s.footer)
            clear_hf(s.first_page_header); s.first_page_header.add_paragraph()
            clear_hf(s.first_page_footer); footer_line(s.first_page_footer)
            set_pgnum(s, "decimal", 1)
        else:
            for hf in (s.header, s.footer, s.first_page_header, s.first_page_footer): hf.is_linked_to_previous = True
    d.save(path)


# ============================================================== main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v1"); ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    out_dir = os.path.join(SUB, "deliverables", "D1_Report"); os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(SUB, "work", "report_build"); os.makedirs(work, exist_ok=True)

    title = val(INFO.get("project_title"), "project title")
    guide = val(INFO["guide"].get("name"), "guide name")
    desig = val(INFO["guide"].get("designation"), "guide designation")
    team_id = val(INFO.get("team_id"), "Capstone Team ID")
    team = INFO.get("team") or []

    # ---- parse chapters
    chapters = []
    for f in CHAPTER_FILES:
        blocks = parse_md(open(os.path.join(MD_DIR, f), encoding="utf-8").read())
        cur = None
        for b in blocks:
            if b["kind"] == "h" and b["level"] == 1:
                n = len(chapters) + 1
                cur = (str(n), f"CHAPTER-{n}\n{b['text'].upper()}", []); chapters.append(cur)
            else:
                cur[2].append(b)
    fb = open(os.path.join(MD_DIR, "front_back.md"), encoding="utf-8").read()
    abstract_md = re.search(r"<!-- ABSTRACT -->(.*?)<!-- END ABSTRACT -->", fb, re.S).group(1)
    abstract_paras = [fill_tokens(" ".join(x.split())) for x in abstract_md.strip().split("\n\n")]
    n_words = sum(len(p.split()) for p in abstract_paras)
    if n_words > 150: LOG["warnings"].append(f"abstract has {n_words} words (> 150)")
    LOG["abstract_words"] = n_words
    appx = []
    for b in parse_md(fb.split("<!-- END ABSTRACT -->")[1]):
        if b["kind"] == "h" and b["level"] == 1:
            m = re.match(r"Appendix ([A-Z]):\s*(.*)", b["text"])
            appx.append((m.group(1), f"APPENDIX {m.group(1)}\n{m.group(2).upper()}", []))
        else:
            appx[-1][2].append(b)

    labels, cite_order = number_blocks(chapters + appx)
    LOG["n_citations"] = len(cite_order)
    LOG["uncited_references"] = sorted(set(REFS) - set(cite_order))

    body = build_body(chapters, labels, cite_order)
    for prefix, t, blocks in appx:
        new_section(body); heading(body, 1, t); render_blocks(body, blocks, prefix, labels, cite_order)
    new_section(body); heading(body, 1, "PLAGIARISM REPORT")
    # The PESU library (Turnitin) originality report: summary page + submission details,
    # composed from assets/plagiarism/similarity_report.pdf. Falls back to a plain
    # placeholder if the image is missing.
    plag = os.path.join(SUB, "assets", "plagiarism", "plagiarism_page.png")
    if os.path.isfile(plag):
        p = body.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(plag, width=Cm(TEXT_W_CM))
    else:
        p = body.add_paragraph(); add_inline(p, "[Insert the first page of the PESU library plagiarism report here (similarity must be at most 15%).]"); para_fmt(p)
        LOG["todos"].append("plagiarism report page (last page of the report)")
    n_body_sections = len(body.sections)
    body_path = os.path.join(work, "body.docx"); body.save(body_path)

    f12 = fill_front_12(team, guide, desig, team_id, title)
    f38 = fill_front_38(team, guide, desig, title, abstract_paras)

    # ---- merge: convert each part's final sectPr into an explicit section break so the parts stay separate sections
    from docxcompose.composer import Composer

    def close_section(doc):
        body_sp = doc.element.body.find(qn("w:sectPr"))
        p = doc.add_paragraph(); pPr = p._p.get_or_add_pPr(); pPr.append(copy.deepcopy(body_sp))

    close_section(f12); close_section(f38)
    comp = Composer(f12); comp.append(f38); comp.append(docx.Document(body_path))
    out_docx = os.path.join(out_dir, f"Report_{a.version}.docx")
    comp.save(out_docx)

    tdoc = docx.Document(os.path.join(TPL, "Page 10 onwards.docx"))
    logo = list(tdoc.sections[0].header.part.related_parts.values())[0].blob
    finalize(out_docx, n_body_sections, logo)
    strip_highlights(out_docx)

    LOG["todos"] = sorted(set(LOG["todos"])); LOG["unresolved_tokens"] = sorted(set(LOG["unresolved_tokens"]))
    if not a.no_pdf:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from office import docx_to_pdf
        LOG["pages"] = docx_to_pdf(out_docx, out_docx.replace(".docx", ".pdf"))
    json.dump(LOG, open(os.path.join(SUB, "work", "report_build_log.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 12 else v[:12] + ["..."]) for k, v in LOG.items()}, indent=1, ensure_ascii=False))
    print("wrote", out_docx)


if __name__ == "__main__":
    main()
