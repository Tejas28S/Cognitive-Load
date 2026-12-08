# D2 venue notes

**⚠ TODO: human to pick venue.**

No candidate venues are listed here. The build rules allow a venue on this page only when its name, deadline and format have
been verified, and none was verified during this build. `project_info.yaml` → `target_venues` is empty.

What the paper is today:

- Format: IEEE conference, two-column (`\documentclass[conference]{IEEEtran}`), US-letter default of the class.
- Length: aim for 6–8 pages. Check after compiling on Overleaf: upload `paper.tex`, `references.bib` and `figures/`.
- References: an inline `thebibliography` in IEEE style, in order of first citation. `references.bib` holds BibTeX for the same
  DOIs, in case the venue requires BibTeX.
- Contribution framed: the protocol-induced accuracy inflation on the TU Berlin n-back dataset, measured as P1–P5, with a linear
  baseline and a 3-seed hybrid model.

When a venue is chosen:

1. Add it to `project_info.yaml` → `target_venues`, one string per venue, e.g. `"<Conference name> 2027 (submitted)"`. The Documentation slide of the ESA deck picks it
   up on the next `build_all.ps1` run.
2. Check the venue's page limit, anonymisation rule (double-blind venues need the author block removed) and template variant.
   If the limit differs, edit `work/paper/paper_template.tex`, not `paper.tex`, which is regenerated.
3. The guide must approve the paper before submission.
