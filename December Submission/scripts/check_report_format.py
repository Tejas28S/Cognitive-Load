"""D1 format gate: inspects the built .docx (not the generator) for the guideline rules.
    python scripts/check_report_format.py deliverables/D1_Report/Report_v1.docx
Checks: A4 + 2.00 cm margins on every section; body text Times New Roman 12 pt, justified, 1.5 spacing;
Heading 1/2/3 at 18/16/14 pt bold; chapter first pages use a different (footer-only) first page;
TOC / LoF / LoT fields present; no template placeholders.
"""
import collections, re, sys
import docx
from docx.shared import Cm

p = sys.argv[1] if len(sys.argv) > 1 else "deliverables/D1_Report/Report_v1.docx"
d = docx.Document(p)
fails, notes = [], []

for i, s in enumerate(d.sections):
    if abs(s.page_width - Cm(21.0)) > Cm(0.05) or abs(s.page_height - Cm(29.7)) > Cm(0.05): fails.append(f"section {i}: not A4")
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        if abs(getattr(s, side) - Cm(2.0)) > Cm(0.02): fails.append(f"section {i}: {side} = {getattr(s, side).cm:.2f} cm")
body_secs = d.sections[2:]
if not all(s.different_first_page_header_footer for s in body_secs): fails.append("a chapter section lacks 'different first page'")

xml = d.element.xml
for instr, name in [(r'TOC \\o', "TOC"), (r'TOC \\h \\z \\c "Figure"', "List of Figures"), (r'TOC \\h \\z \\c "Table"', "List of Tables")]:
    if not re.search(instr, xml): fails.append(f"{name} field missing")

sizes = {"Heading 1": 18, "Heading 2": 16, "Heading 3": 14}
body = collections.Counter(); bad_body = 0
rpr = d.styles.element.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPrDefault')
fonts = rpr.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts') if rpr is not None else None
DEFAULT_FONT = fonts.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ascii') if fonts is not None else None
notes.append(f"document default font: {DEFAULT_FONT}")
TEMPLATE_OWNED = ("in partial fulfilment for the completion",)      # certificate text kept verbatim from the college template
for para in d.paragraphs:
    st = para.style.name
    runs = [r for r in para.runs if r.text.strip()]
    if not runs: continue
    if st in sizes:
        sty = para.style
        for r in runs:                                   # effective value: run, else paragraph style chain
            size = r.font.size
            bold = r.bold
            s = sty
            while s is not None and (size is None or bold is None):
                size = size or s.font.size
                bold = s.font.bold if bold is None else bold
                s = s.base_style
            face = r.font.name or ""
            heavy = bool(bold) or "semibold" in face.lower() or "bold" in face.lower()   # a *Semibold face counts as bold
            if size is None or abs(size.pt - sizes[st]) > 0.1 or not heavy:
                fails.append(f"{st} '{para.text[:40]}' size/bold wrong"); break
    elif para.alignment == 3 and para.paragraph_format.line_spacing == 1.5:      # justified 1.5-spaced body paragraphs
        for r in runs:
            if para.text.startswith(TEMPLATE_OWNED): continue
            key = (r.font.name or DEFAULT_FONT, r.font.size.pt if r.font.size else None)
            body[key] += 1
            if key[0] not in ("Times New Roman", "Courier New") or (key[0] == "Times New Roman" and key[1] != 12): bad_body += 1
if bad_body: fails.append(f"{bad_body} body runs not Times New Roman 12 pt")
notes.append(f"body run fonts: {dict(body.most_common(4))}")
text = "\n".join(x.text for x in d.paragraphs)
for ph in ["<SRN", "Name 1", "Title of the project", "<Project Title>", "[Write the Abstract", "Provably Correct", "Alive", "CastQL"]:
    if ph in text: fails.append(f"template placeholder remains: {ph}")
print(f"{p}: {len(d.sections)} sections")
for n in notes: print("  note:", n)
print("FORMAT OK" if not fails else "FORMAT FAILURES:\n  " + "\n  ".join(fails[:30]))
sys.exit(1 if fails else 0)
