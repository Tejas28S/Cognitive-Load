# BUILD_LOG — ESA Phase 3 deliverables

Build date: 4 Dec 2026 (ESA: Wed 9 Dec 2026). Machine: Windows 11, Python 3.12, Office 16 (Word/PowerPoint COM), Node + npm.
All paths are relative to `December Submission/`. The project source code (`../backend`, `../frontend`, `../src`, data) was
read and executed but **not modified**.

## 1. Sources of truth

| What | File | Produced by |
|---|---|---|
| Identity (title, names, SRNs, guide, IDs, venues) | `project_info.yaml` | human (values marked `# CONFIRM` came from the repo) |
| Every number in every deliverable | `facts/results.json` | `scripts/build_facts.py` (reads saved predictions and evaluation files; recomputes the statistics) |
| Protocol study (P1–P5) | `facts/protocol_study/protocol_study.json` | `scripts/protocol_leakage_study.py` (rerun on GPU, ~2.5 h) |
| Demo smoke test | `facts/demo_check.json` | `scripts/demo_check.py` against the running app |
| References | `facts/references_verified.json` | each entry checked against its DOI record (title, authors, year, venue) |

Documents never contain typed numbers; they hold `{{fact.path|format}}` tokens that the builders resolve. A token that cannot
be resolved is rendered as a visible `⚠ TODO(...)` (red `\todo{}` in LaTeX) and logged in `work/report_build_log.json`.

## 2. Commands run (in order)

```powershell
python scripts/build_facts.py                       # facts/results.json
python scripts/protocol_leakage_study.py --data ../data/tuberlin_sliding_augmented.csv   # P1-P5, linear + hybrid x 3 seeds
python scripts/make_figures.py                      # assets/figures/*.png|pdf (300 dpi)
powershell -File scripts/demo_up.ps1                # backend :8000 + frontend :5173, then demo_check.py
python scripts/capture_app.py                       # assets/screenshots/ (Playwright, cached Chromium)
python scripts/record_demo.py                       # deliverables/D5_Demo/demo.mp4 (1920x1080, H.264)
python scripts/build_report.py --version v1         # D1 docx -> Word COM (update fields) -> PDF
python scripts/build_paper.py                       # D2 paper.tex + references.bib + figures/
python scripts/build_poster.py --version v1         # D3 HTML -> Chromium print -> A3 PDF
python scripts/fill_md.py work/qa/QA_PREP_template.md deliverables/D6_QA/QA_PREP.md
python scripts/build_deck.py --version v1           # D4 pptx (from template) -> PowerPoint COM -> PDF
python scripts/check_report_format.py deliverables/D1_Report/Report_v1.docx
python scripts/consistency_check.py                 # work/consistency_report.json
```

One-command rebuild: `powershell -ExecutionPolicy Bypass -File "December Submission\scripts\build_all.ps1" [-Version v2] [-WithDemo]`.

## 3. Verifications

- **Results reproduced, not remembered.** LOSO and lockbox accuracy, macro-F1, per-subject scores, the Wilcoxon tests and the
  ablation deltas are recomputed by `build_facts.py` from the saved prediction files. The headline LOSO number is also matched
  by an independent retraining recorded in `facts/` (`rerun.*`).
- **Served model vs evaluated configuration.** The checkpoint served by the demo is trained on a fixed subject-grouped split
  (`GroupShuffleSplit`, 20 % test subjects, then 20 % of the remainder for validation). The LOSO and lockbox numbers evaluate the
  same configuration retrained per fold. The report (§8.1), the runbook and the Q&A sheet say this explicitly. The demo
  subject's session accuracy (84 %) is therefore not representative, and every document says so.
- **Protocol study.** Run from scratch on this machine. The first run was stopped by the user after seed 42; seeds 7 and 123 were run separately and merged by `scripts/merge_protocol_study.py`, which keeps seed 42 from the first run. The linear baseline, rerun in part 2, matched part 1 exactly (max |diff| = 0.0). Seeds 42, 7 and 123 for the hybrid model, plus a linear baseline. Paired
  tests by subject.
- **Demo.** `demo_check.py` runs 11 checks: health, config, metrics, confusion matrix, SHAP, attention, demo subjects, 50 predict
  calls with latency, a full session, a template round-trip upload, and an invalid upload that must return 422. All pass.
- **References.** 34 cited works. Each is verified against doi.org, formatted in IEEE style and numbered by first citation
  (report and paper separately; the deck numbers its own subset). Three uncited entries were dropped: breiman2001,
  lakshminarayanan2017 and yerkes1908.
- **Report format gate.** `check_report_format.py` inspects the built `.docx` for: A4 and 2.00 cm margins in every section,
  Heading 1/2/3 at 18/16/14 pt bold, body runs in Times New Roman 12 pt, a different first page on chapter sections, the
  TOC/LoF/LoT fields, and no template placeholders.
- **Consistency gate.** `consistency_check.py` checks the title, names, SRNs, guide, LOSO and lockbox accuracy and the macro-F1
  across D1–D6, and sweeps for placeholders. Result: `work/consistency_report.json`.
- **Visual QA.** Rendered and inspected: the report pages named in §4.5 of the instructions, every deck slide (PDF export) and
  the poster (PNG preview).

## 4. Decisions (template/guideline conflicts, §4.3 and others)

| Issue | Decision |
|---|---|
| Templates are US Letter with 2.18 cm margins; guidelines say A4 and 2.00 cm | **A4, 2.00 cm** for the whole report, cover pages included. The cover layout and its Arial fonts are kept. |
| Footer year: guidelines example 2021, template 2026 | **"August – Dec, 2026"** |
| Conclusion "plan of work for Capstone-2" | This is the final phase, so the chapter has **Future Work** instead. |
| Title sizes: "12 bold underline" vs 18/16/14 | **18/16/14 bold** (stated twice in the guidelines). Headings use Bookman Old Style (`HEADING_FONT` constant). |
| Abstract: ≤150 words vs "≤2 paragraphs" | Both: 141 words, 2 paragraphs. |
| Template TOC holds sample text | Replaced with live Word TOC / List of Figures / List of Tables fields, updated through Word COM before PDF export. |
| Template front pages space content with runs of empty paragraphs, which overflowed once real text was in | Empty spacers removed; each front-matter heading starts on a new page (page-break-before). |
| Template acknowledgement is singular ("I would like…") | Rewritten in the plural, keeping the template's order of people. |
| Two acknowledgement paragraphs inherit Liberation Serif from the template defaults | Forced to Times New Roman 12 pt (found by the format gate). |
| Header/footer | Rebuilt per chapter section from the "Page 10 onwards" model: short title left, PES logo right, rule; footer "Dept. of CSE / August – Dec, 2026 / Page No. n"; chapter first page footer-only; Chapter 1 starts at page 1, front matter roman. |
| Poster space | Key Features trimmed to three bullets and the protocol figure set to 90 % width so column 1 fits A3 without clipping. |
| Poster title ≥54 pt rule | **44 pt**: the full project title does not fit across A3 at 54 pt. Deviation recorded here; the human may shorten the title instead. |
| Poster template typos | Fixed in our build; the template file itself is untouched. |
| Paper title | Uses the project title plus a subtitle naming the contribution: "*<project title>*: Quantifying Protocol-Induced Accuracy Inflation in Cross-Subject Evaluation". |
| Paper contribution | One contribution: the controlled protocol study. Model claims are limited to what LOSO and the lockbox support. |
| Target venues | None verified, so `D2_Paper/VENUE_NOTES.md` says "TODO: human to pick venue". |
| Within-subject 93–98 % results in the repo | Not reported as model performance. The protocol study shows they come from overlapping windows split across train and test. |
| `model_config` says `served_model: hybrid_rf_ensemble` | Stale field. The served model is the dual-stream hybrid, checked from the checkpoint. Noted in the Q&A sheet. |
| Comparison page of the app shows the leaky within-subject numbers | Left alone (source code is not modified). The runbook says to avoid that page in the demo; the Q&A sheet prepares an answer. |
| Raw `.mat` upload takes ~4 min (1,970 windows) | Not used live; the demo uses the CSV template upload. |

## 5. Environment notes and things that did not work

- **No TeX engine on this machine.** An attempt to download a portable Tectonic binary from GitHub was **denied by the
  session's safety policy** and was not retried by other means. `paper.tex` is complete; the **PDF must be compiled on
  Overleaf** (upload `paper.tex`, `references.bib`, `figures/`). `build_paper.py --compile` uses latexmk, pdflatex or
  `work/tools/tectonic.exe` if one appears later.
- **Playwright.** The pip package expects Chromium build 1255; the cached build 1234 is used through `executable_path`.
  `python -m playwright install ffmpeg` was run to enable video recording; `imageio-ffmpeg` transcodes WebM to H.264 MP4.
- **Synthetic upload CSVs** in the repo use an older column schema and are rejected (422). The smoke test round-trips the
  server's own template instead, and uses `synthetic_09_missing_columns.csv` as the must-fail case.
- **App console.** The Insights page logs four 404s (optional assets). They don't show in the UI; the runbook mentions them.
- **Git authorship.** 27 of 28 commits are attributed to Tejas S. Member ownership in the Q&A sheet is marked CONFIRM.

## 6. Outputs

| Deliverable | Files |
|---|---|
| D1 report | `D1_Report/Report_v1.docx`, `Report_v1.pdf` |
| D2 paper | `D2_Paper/paper.tex`, `references.bib`, `figures/`, `VENUE_NOTES.md` (PDF: Overleaf) |
| D3 poster | `D3_Poster/Poster_v1.pdf` (A3, 1 page), `poster.html`, `Poster_v1_preview.png` |
| D4 slides | `D4_PPT/ESA_Phase3_v1.pptx`, `ESA_Phase3_v1.pdf` |
| D5 demo | `D5_Demo/DEMO_RUNBOOK.md`, `DEMO_VIDEO_SCRIPT.md`, `demo.mp4`; `scripts/demo_up.ps1`, `demo_down.ps1`, `demo_check.py` |
| D6 Q&A | `D6_QA/QA_PREP.md` |
| Status | `STATUS.md` |

## 7. Revision of 6 Dec 2026 — report v2

Requested by the team: a shorter report, a more positive tone and a lighter, more professional heading font.

- **Length:** 73 → **50 pages**. Chapter text condensed by about 40% (13.8k → about 8k words). Removed the deployment, research-module, upload-sequence and use-case diagrams, the campaign figure, the identity-probe section and the risk table; merged short subsections; cut the user manual from 10 screenshots to 4. Every chapter and section required by the template is kept, and the numbers are unchanged (all still `{{fact}}` tokens).
- **Tone:** led by achievements, e.g. "the baseline proved robust across 42 variants" instead of "no arm beat the baseline"; limitations kept but shortened and pointed at future work. Nothing was claimed that the facts do not support.
- **Fonts:** headings `Segoe UI Semibold` in dark navy (31, 56, 100), at 18/16/14 pt; `HEADING_BOLD` is off for a Semibold face so Word does not synthesise a heavier weight. Body stays Times New Roman 12 pt (a guideline requirement). The format gate counts a Semibold face as bold.
- **Tables:** column widths now follow content, with each column at least as wide as its longest word (equal widths had squeezed long columns); header shading is a pale navy.
- **Versioning:** `Report_v2.*` is current; `Report_v1.*` and the full text in `work/report/_v1_full/` are kept. `build_all.ps1` now defaults to `-Version v2`, and the Documentation slide points to the latest report.
- Checks: `check_report_format.py` FORMAT OK; `consistency_check.py` 47/47; abstract 134 words.

## 8. Revision of 6 Dec 2026: cross-dataset test and report v3

- **Work (repository, additive):**
  - `ingestion/common_space.py`: the Common Montage Space, 14 EEG electrodes plus prefrontal fNIRS, 278 features.
  - `cross_dataset/`: build, train, evaluate and document.
  - `serving_common/`: the new bundle.
  - `version=auto` routing in `/api/predict/universal`, plus the Upload page UI.
  - Tests: `tests/test_common_space.py`.
  - The served binary and 3-class bundles are untouched.
- **Facts:** `build_facts.py` gains the `xd.*` block, read from `outputs/cross_dataset/{build_log,tub_loso,stroop_zero_shot}.json`.
- **Reference:** `chen2023stroop` added and verified on Crossref (42/42 verified).
- **Report v3:** adds §8.7 (Table 8.4) and a success-criteria row. Future-work item 3 is updated.
- **Correction in §6:** the TU Berlin EEG and NIRS files run on separate clocks (marker offset 12–24 s at the start, up to 120 s later). The served pipeline cuts EEG on NIRS times, so its EEG windows are offset from the task. The served model and its reported numbers are unchanged; the text no longer claims "the same interval".
- **Checks:**
  - `check_report_format.py`: FORMAT OK (52 pages).
  - `consistency_check.py`: 47/47.
  - No unresolved tokens; the only TODO left in the report is the plagiarism page.
