# STATUS — ESA Phase 3 deliverables (built 4 Dec 2026; ESA Wed 9 Dec 2026)

All paths are relative to `December Submission/`. Details of commands, checks and decisions: `deliverables/BUILD_LOG.md`.

## ✅ Done

| # | Deliverable | Files | State |
|---|---|---|---|
| D1 | Final report | `deliverables/D1_Report/Report_v3.docx`, `Report_v3.pdf` (current, 52 pages); v2 (50 pages) and v1 kept | **v3 (6 Dec):** v2 plus §8.7, a cross-dataset test on a second real dataset (Stroop), and a corrected note in Ch. 6 on EEG/NIRS clock alignment. **v2:** condensed and written in a positive, achievement-led tone with the same verified numbers. Headings in Segoe UI Semibold (dark navy); body Times New Roman 12 pt. All 9 chapters + appendices (acronyms, short user manual with 4 screenshots). Live TOC/LoF/LoT; A4, 2 cm; per-chapter header and footer. Passes `check_report_format.py`. SRNs, Team ID and guide designation filled in. **8 Dec:** all yellow highlights removed (including the template's own on the course code and dates); the plagiarism page is a plain bracketed placeholder; the architecture layer is named "Frontend UI/UX"; the user manual matches the current website navigation, with re-captured screenshots. **References:** 42 (all DOI-verified; Yerkes–Dodson, Breiman and Lakshminarayanan added 8 Dec). **Plagiarism page added (8 Dec):** Turnitin similarity 2% (limit 15%), from `assets/plagiarism/similarity_report.pdf`. Note: that check was run on the research paper (`paper_updated_2.pdf`, 8 pages), not on this report. Previous full text: `work/report/_v1_full/`. |
| D2 | Research paper (IEEE conference) | `deliverables/D2_Paper/paper.tex`, `references.bib`, `figures/`, `VENUE_NOTES.md` | IEEE two-column `paper.tex`. One contribution (the protocol study), 34 cited references, no unresolved values. **No PDF yet**: compile on Overleaf. |
| D3 | Poster (A3) | `deliverables/D3_Poster/Poster_v2.pdf` (current), `poster.html`, `Poster_v2_preview.png`; v1 kept | One page, exact A3 (420 × 297 mm), no overflow. **v2 (8 Dec):** photographs added (four students on the first row, the mentor centred below, labelled "Mentor"); "Frontend UI/UX" in the architecture. |
| D4 | ESA presentation | `deliverables/D4_PPT/ESA_Phase3_v2.pptx`, `ESA_Phase3_v2.pdf` (current; v1 kept). v2: "Project Mentor" on the title slide, "Frontend UI/UX" wording. | 21 slides built from the ESA template, with speaker notes and a suggested presenter on each, and the demo video embedded. PDF backup exported. Project ID filled (PW26_CBH_03); the target-venues row was removed (8 Dec). |
| D5 | Demo | `deliverables/D5_Demo/DEMO_RUNBOOK.md`, `DEMO_VIDEO_SCRIPT.md`, `demo.mp4`; `scripts/demo_up.ps1`, `demo_down.ps1`, `demo_check.py` | `demo.mp4`: 137 s, 1920×1080, H.264. The smoke test passes 11/11 checks (median predict latency 5.9 ms). `demo_up.ps1` starts the app and checks it. |
| D6 | Panel Q&A prep | `deliverables/D6_QA/QA_PREP.md` | Per-member sheets (code locations, likely questions), 16 hard questions with answers (Q12 updated and Q16 added for the cross-dataset test; Skanda's sheet notes the clock issue), 30-second pitches, glossary. |
| — | Facts and gates | `facts/results.json`, `facts/protocol_study/protocol_study.json`, `scripts/consistency_check.py`, `scripts/check_report_format.py`, `work/consistency_report.json` | Protocol study complete (linear model + hybrid network, 3 seeds, merged from two runs: `scripts/merge_protocol_study.py`; the linear-model rerun matched exactly). `consistency_check.py`: 39/39 identity and metric checks pass. The only remaining placeholders are the identity TODOs below. |

Identity data received 4 Dec 2026: SRNs (all four members), Capstone Team ID PW26_CBH_03, guide designation Associate Professor.

## Cross-dataset test (6 Dec)

Trained on TU Berlin, tested zero-shot on Stroop (Chen et al. 2023). Results: `../docs/CROSS_DATASET_RESULTS.md`; plan: `../docs/CROSS_DATASET_INSTRUCTIONS.md`. The website's "Upload Any Dataset" now routes Stroop-type uploads to the new cross-dataset model (`serving_common/`) and shows which model answered. The report (§8.7), Q&A (Q12, Q16) and facts (`xd.*`) are updated. The poster, deck and paper are unchanged.

## ⚠ Open TODOs (each shows as a visible ⚠ TODO in the documents until filled)

| Item | Where it appears | Input needed (in `project_info.yaml`, then rebuild) |
|---|---|---|
| Confirm the project title and each member's contribution line (marked `# CONFIRM`) | report, slides, Q&A sheet | confirm or edit `project_title`, `team[].contribution` |
| Paper PDF | `D2_Paper/paper.pdf` | compile on Overleaf (no TeX engine on this machine; see BUILD_LOG §5) |
| Guide approval of the report, paper and poster | — | the guide's sign-off before 9 Dec |

## 🧑 Human actions

- [x] Names, SRNs, Team ID and guide designation filled in `project_info.yaml`.
- [x] Project ID PW26_CBH_03 (same as the Team ID, 8 Dec). Target venues dropped from the slides for now (8 Dec).
- [ ] Confirm the project title and each member's contribution line in `project_info.yaml`.
- [x] Team and mentor **photographs** on the poster (8 Dec).
- [ ] **Guide approval** of the report, research paper and poster **before the ESA**.
- [x] Plagiarism check at the PESU library: 2% similarity (5 Dec, on the research paper); summary page attached as the last page of the report (8 Dec).
- [ ] **Email the complete plagiarism report to the mentor** (`assets/plagiarism/similarity_report.pdf`).
- [ ] Print the report **one-sided**; **hard-bound, beige/cream cover, plastic cover**; one **department copy** (plus copies for students/guide/sponsor if needed). Do this by **Mon 7 Dec**.
- [ ] Collect **signatures** (declaration, certificate).
- [ ] Upload documentation, final presentation and user manual to the **project repository server** (compulsory per guidelines).
- [ ] Bring poster **PDF (A3)**, paper, PPT (+ PDF backup), demo video on a USB, and the laptop with the demo preinstalled.
- [ ] Check the **team schedule and venue** (that file was not provided to Claude Code); **report 15 minutes early**; **formal attire**.
- [ ] Rehearse the full run with a timer; every member practises their own part and the Q&A.
- [ ] Compile `D2_Paper/paper.tex` on Overleaf and check it is 6–8 pages with no overfull boxes.
- [ ] In Word, open the report once and press F9 (Select All → Update Field) if any page numbers in the TOC look stale after a manual edit.

## Decisions where templates and guidelines conflicted

| Issue | Decision |
|---|---|
| Templates are US Letter, 2.18 cm margins; guidelines say A4, 2.00 cm | A4, 2.00 cm throughout; the cover layout and its Arial fonts are kept |
| Footer year 2021 (guidelines) vs 2026 (template) | "August – Dec, 2026" |
| "Plan of work for Capstone-2" in the conclusion | Future Work (this is the final phase) |
| Title sizes "12 bold underline" vs 18/16/14 | 18/16/14 |
| Heading font: guidelines say "Bookman style" | **Segoe UI Semibold, black** (team request: Segoe UI on 6 Dec; black instead of navy on 8 Dec, including the cover title). Body stays Times New Roman 12 pt as required. To revert: `HEADING_FONT = "Bookman Old Style"` in `scripts/build_report.py`. |
| Report length: instructions suggest 60–100 pages | **50 pages** (team request, 6 Dec); every required chapter and section kept |
| Abstract ≤150 words vs ≤2 paragraphs | Both (141 words, 2 paragraphs) |
| Template TOC holds sample text | Live TOC, List of Figures and List of Tables fields, updated before PDF export |
| Poster title ≥54 pt | 44 pt, so the full title fits on A3 |
| Paper title | Project title + subtitle naming the single contribution (the protocol study) |
| Within-subject 93–98 % in the repo | Reported as a leakage effect (quantified by the protocol study), never as model performance |

More decisions in `BUILD_LOG.md` §4.

## Rebuild everything

```powershell
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\build_all.ps1"               # v2 (default)
powershell -ExecutionPolicy Bypass -File "December Submission\scripts\build_all.ps1" -Version v3   # new version, earlier ones kept
# add -WithDemo to restart the app, re-capture screenshots and re-record the demo video (~5 min)
```
