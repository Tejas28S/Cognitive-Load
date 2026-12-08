import re
p='scripts/build_report.py'; s=open(p,encoding='utf-8').read()
R=[]
R.append(('def parse_md(text):', r'''def split_row(line):
    prot = re.sub(r"\{\{[^}]*\}\}", lambda m: m.group(0).replace("|", "\x00"), line.strip())
    return [c.strip().replace("\x00", "|") for c in prot.strip("|").split("|")]


def parse_md(text):'''))
R.append(('rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1', 'rows.append(split_row(lines[i])); i += 1'))
R.append((r'return f"{m:.1f} \u00d7 10^{e}".replace("-", MINUS)', r'''sup = str(e).translate(str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
            return f"{m:.1f} \u00d7 10{sup}"'''))
R.append(('tblPr = table._tbl.tblPr; b = OxmlElement("w:tblBorders")', '''tblPr = table._tbl.tblPr
    w = tblPr.find(qn("w:tblW"))
    if w is None: w = OxmlElement("w:tblW"); tblPr.append(w)
    w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000")
    b = OxmlElement("w:tblBorders")'''))
R.append(('set_run_font(r, CODE_FONT, 9)', 'set_run_font(r, CODE_FONT, 8)'))
R.append(('if e is None: e = OxmlElement("w:pgNumType"); sp.append(e)', '''if e is None:
        e = OxmlElement("w:pgNumType")
        after = [qn(f"w:{t}") for t in ("cols", "formProt", "vAlign", "noEndnote", "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid", "printerSettings")]
        nxt = next((c for c in sp if c.tag in after), None)
        if nxt is not None: nxt.addprevious(e)
        else: sp.append(e)'''))
R.append(('    # TOC / LOF / LOT: replace the sample tables', '''    # the template spaces pages with runs of empty paragraphs; these overflow once real text is in. Use page breaks.
    for k, p in enumerate(list(d.paragraphs)):
        if k > 6 and not p.text.strip() and not p._p.xpath(".//w:drawing|.//w:fldChar|.//w:pict"):
            p._p.getparent().remove(p._p)
    for p in d.paragraphs:
        if p.text.strip() in ("ACKNOWLEDGEMENT", "ABSTRACT", "TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES"):
            p.paragraph_format.page_break_before = True; p.paragraph_format.space_after = Pt(18)
    # TOC / LOF / LOT: replace the sample tables'''))
for a,b in R:
    n=s.count(a); assert n>=1, a
    s=s.replace(a,b)
open(p,'w',encoding='utf-8').write(s); print('patched')
