"""Windows Office automation helpers (Word / PowerPoint via COM) + PDF rasterisation (PyMuPDF).
    python scripts/office.py docx2pdf in.docx out.pdf [--update-fields]
    python scripts/office.py pptx2pdf in.pptx out.pdf
    python scripts/office.py pdf2png in.pdf outdir [dpi] [pages e.g. 1,2,5-7]
"""
import os, sys


def docx_to_pdf(src, dst, update_fields=True):
    import win32com.client as win32, pythoncom
    pythoncom.CoInitialize()
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(os.path.abspath(src), ReadOnly=False, AddToRecentFiles=False)
        if update_fields:
            for _ in range(2):                      # twice: TOC page numbers settle after first pass
                doc.Fields.Update()
                for toc in doc.TablesOfContents: toc.Update()
                for tof in doc.TablesOfFigures: tof.Update()
            doc.Save()
        doc.ExportAsFixedFormat(os.path.abspath(dst), 17, False, 0)   # 17 = wdExportFormatPDF
        n = doc.ComputeStatistics(2)               # wdStatisticPages
        doc.Close(False)
        return n
    finally:
        word.Quit()


def pptx_to_pdf(src, dst):
    import win32com.client as win32, pythoncom
    pythoncom.CoInitialize()
    pp = win32.DispatchEx("PowerPoint.Application")
    try:
        pres = pp.Presentations.Open(os.path.abspath(src), WithWindow=False)
        pres.SaveAs(os.path.abspath(dst), 32)      # 32 = ppSaveAsPDF
        pres.Close()
    finally:
        pp.Quit()


def pdf_to_png(src, outdir, dpi=80, pages=None):
    import fitz
    os.makedirs(outdir, exist_ok=True)
    doc = fitz.open(src)
    sel = range(len(doc))
    if pages:
        sel = []
        for part in pages.split(","):
            a, _, b = part.partition("-")
            sel += list(range(int(a) - 1, int(b or a)))
    out = []
    for i in sel:
        p = os.path.join(outdir, f"page_{i + 1:03d}.png")
        doc[i].get_pixmap(dpi=dpi).save(p)
        out.append(p)
    return len(doc), out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "docx2pdf":
        print("pages:", docx_to_pdf(sys.argv[2], sys.argv[3], "--no-update" not in sys.argv))
    elif cmd == "pptx2pdf":
        pptx_to_pdf(sys.argv[2], sys.argv[3]); print("ok")
    elif cmd == "pdf2png":
        n, out = pdf_to_png(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 80,
                            sys.argv[5] if len(sys.argv) > 5 else None)
        print(n, "pages;", len(out), "rendered")
