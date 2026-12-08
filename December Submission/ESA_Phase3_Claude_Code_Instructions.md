# ESA Phase 3 — Capstone Deliverables: Instructions for Claude Code

> **Course:** UE23CS441A – Capstone Project Phase 3, Semester VII, PES University (CSE, RR Campus)
> **ESA date:** Wednesday **9 December 2026**. Reporting time at venue: **15 min before slot**.
> **Your job:** build every ESA deliverable from the official templates, using only real material from this repository. Work autonomously, but follow the rules in §1 and the order in §3.

Read this entire file before doing anything. Then run Phase 0.

---

## 0. What must exist at the end

| # | Deliverable | Format | Built from | Owner |
|---|---|---|---|---|
| D1 | Final project report (soft copy for printing; hard-bound by human) | `.docx` + `.pdf` | Report template pages (Pg 1–10 docx files) + Report Guidelines PDF | Claude Code |
| D2 | Research paper, publication-ready | IEEE two-column `.tex` (+ `.pdf`) | IEEE conference template | Claude Code |
| D3 | Project poster | **A3 PDF** | `Capstone_Project_Poster_template.png` layout | Claude Code |
| D4 | ESA presentation | `.pptx` (+ `.pdf` export) | `ESA_Phase3_PPT-Template.pptx` | Claude Code |
| D5 | Demo kit: live-demo runbook + **2–3 min demo video** | `.md` + `.mp4` | the running project | Claude Code (scripts, runbook, recording automation) |
| D6 | Panel Q&A prep sheet (per-member contribution, likely questions) | `.md` | repo + D1–D4 | Claude Code |
| D7 | `STATUS.md` handoff: what is done, what is TODO, what the human must do | `.md` | everything | Claude Code |

Things Claude Code **cannot** do (list them in `STATUS.md` under "Human actions", see §11): hard-binding, beige/cream cover + plastic cover, official plagiarism check at the PESU library, guide sign-off, signatures, photographs, printing, uploading to the departmental repository server, venue logistics, submitting to a conference.

---

## 1. Non-negotiable rules

1. **Never fabricate.** Every number, metric, figure, table, citation, dataset size, and claim must trace to a file, notebook, log, or script output in this repo, or to a source you verified. If something is missing, write `⚠ TODO(<what is needed>)` in the output and list it in `STATUS.md`. A visible TODO is acceptable; an invented result is not.
2. **Never invent identity data.** Team member names, SRNs, Team ID, Project ID, guide name/designation, and sponsor details come only from `project_info.yaml` (§2). If the file is incomplete, ask the human once, in a single batched message.
3. **Do not modify the original templates.** Copy them to `work/` and edit the copies. Originals stay in `templates/`.
4. **One source of truth.** Title, team names, SRNs, guide, metrics, and architecture must be identical across D1–D6. Generate them from `project_info.yaml` and `facts/results.json` (§3, Phase 0), not by retyping. Run the consistency check in §10 before finishing.
5. **Results are reproduced, not remembered.** Before quoting any metric, re-run the evaluation script or read the saved results file and record the source path next to the number in `facts/results.json`.
6. **No verbatim copying** from papers or the web (guidelines §16). Short excerpts only in quotation marks with a reference. Maximum plagiarism allowed is **15%**; write original prose.
7. **IEEE-style references**, numbered in order of first appearance, e.g. `[1]`. Verify each reference actually exists (DOI/URL) before including it. Do not cite anything you have not verified.
8. **SI units only** in the report. Number important equations decimally by chapter, e.g. (4.1).
9. **Windows-first environment.** The user works on Windows with PowerShell and Docker Desktop. Write scripts that run in PowerShell, or are cross-platform (Python/Node). If you need a Unix tool, say so and give a PowerShell or Docker alternative. Never assume `bash`, `sed`, or `/tmp`.
10. **Ask before destructive actions** (deleting files, rewriting git history, overwriting existing deliverables). Create new versioned outputs instead (`_v2`).
11. Keep a running log in `deliverables/BUILD_LOG.md`: what you built, which commands you ran, what you verified.

---

## 2. Folder layout and inputs

Create this structure if it is missing:

```
<repo root>/
├─ ESA_Phase3_Claude_Code_Instructions.md     ← this file
├─ project_info.yaml                          ← identity data (create from the form below, ask human to fill)
├─ templates/                                 ← ORIGINALS, read-only
│   ├─ ESA_Phase3_PPT-Template.pptx
│   ├─ Report_initial_Pages(Pg 1-10)/
│   │    ├─ Page 1-2.docx      (outer title page + certificate)
│   │    ├─ Page 3-8.docx      (declaration, acknowledgement, abstract, TOC, list of figures, list of tables)
│   │    ├─ Page 9.docx        (Chapter 1 opener, footer only)
│   │    └─ Page 10 onwards.docx (running header + footer)
│   ├─ Report-__Guidelines.pdf
│   └─ Capstone_Project_Poster_template.png
├─ assets/
│   ├─ logo/        ← PES logo (extract from the PPT/DOCX media if not supplied)
│   ├─ photos/      ← team + guide photographs (human supplies; filenames = member names)
│   └─ figures/     ← architecture diagrams, plots, screenshots (generated or exported from the repo)
├─ facts/
│   ├─ PROJECT_FACTS.md     ← Phase 0 output
│   ├─ results.json         ← every reportable number + its source file
│   └─ OPEN_ITEMS.md        ← unresolved questions that block claims
├─ work/                    ← scratch copies of templates, build scripts
├─ deliverables/
│   ├─ D1_Report/  D2_Paper/  D3_Poster/  D4_PPT/  D5_Demo/  D6_QA/
│   ├─ BUILD_LOG.md
│   └─ STATUS.md
└─ (the project source code, untouched)
```

`project_info.yaml` — create with this shape and ask the human to complete it:

```yaml
project_title: ""
project_id: ""            # shown on PPT title slide
team_id: ""               # "Capstone Team Id" on report cover/certificate
guide:
  name: ""
  designation: ""
team:                      # 4 members max per template; remove unused rows
  - { name: "", srn: "", contribution: "" }
  - { name: "", srn: "", contribution: "" }
  - { name: "", srn: "", contribution: "" }
  - { name: "", srn: "", contribution: "" }
sponsor: ""                # leave empty if none
target_venues: []          # conferences/journals targeted or already submitted to
semester_label: "August – Dec, 2026"
```

Also look for any project-specific guideline documents the department shared for the **PRS (Project Requirements Specification), HLD and LLD** — the report guidelines refer to them but they were not attached to this task. If they are not in `templates/`, use the standard structure in §4.1 and flag it in `STATUS.md`.

---

## 3. Order of work

Today is **Fri 4 Dec 2026**; ESA is **Wed 9 Dec**. Hard-binding and printing take human time, so the report must be final early.

| When | Target |
|---|---|
| Fri 4 Dec | Phase 0 (facts audit) + results reproduced. D1 chapters 1–4 drafted. |
| Sat 5 Dec | D1 complete (all chapters, lists, TOC) → send to guide. Start D2. |
| Sun 6 Dec | D2 draft + D3 poster. |
| Mon 7 Dec | D4 deck + D5 demo recording. **D1 final to printer after guide approval.** |
| Tue 8 Dec | D6 Q&A prep, rehearsal timing, fix review comments, final consistency check, `STATUS.md`. |
| Wed 9 Dec | ESA. |

### Phase 0 — Understand the project (do this first, no deliverables yet)

1. Read the README, source tree, configs, notebooks, saved models, logs, result files, existing docs, any prior-phase reports/PPTs, and git history for the story of what changed and why.
2. Write `facts/PROJECT_FACTS.md` with: problem, motivation, research gap, objectives, dataset(s) with sizes and provenance, preprocessing, models/algorithms, architecture (components + data flow), tech stack with versions, modules with responsibilities and the file paths that implement them, evaluation protocol, and every baseline compared against.
3. Reproduce results. Find or write a single script that regenerates the headline metrics, tables, and plots. Run it. Save outputs to `assets/figures/` and record each number in `facts/results.json` as `{ "metric": ..., "value": ..., "source": "<path/script>", "reproduced_on": "<date>" }`.
4. Write `facts/OPEN_ITEMS.md` for anything unresolved (missing ablation, unverified significance test, undocumented experiment, inconsistent numbers between files). **Do not make claims that depend on an open item.** Either resolve it by running the experiment, or word the claim conservatively and flag it.
5. Draw the architecture diagrams once (Mermaid → PNG/SVG, or matplotlib/graphviz) and reuse them in the report, paper, poster, and deck. Export at ≥300 DPI for print.

#### Project context (pre-filled from the student's notes — **verify against the repo, do not trust blindly**)

If this repo is the EEG/fNIRS capstone, the known context is:
- Multimodal cognitive-load prediction from EEG + fNIRS, TU Berlin (Shin 2018) dataset.
- Best model so far: Hybrid + Random-Forest ensemble. Evaluation: Leave-One-Subject-Out (LOSO) cross-validation (26 folds).
- Intended primary research contribution: the **subject-leakage / grouped-split discovery** (how non-grouped splits inflate reported accuracy). Lead with this in the abstract, paper, poster, and Research Frontiers slide, **if the repo's experiments support it**.
- Deployed full-stack app: FastAPI backend + React/Vite frontend, with SHAP explainability and attention-gate visualisations.
- Known open items: (a) an undocumented **HbO-only vs HbO+HbR ablation**, (b) confirmation of the **full 26-fold significance results**. Resolve both in Phase 0 (re-run or locate logs). The ablation feeds the "Depth of Understanding → Ablation study" slide, so it matters.

If the repo is a different project, ignore this block and rely on Phase 0.

---

## 4. D1 — Final project report

**Inputs:** the four template `.docx` files and the guidelines PDF. **Outputs:** `deliverables/D1_Report/Report.docx` and `Report.pdf`.

### 4.1 Structure (follow the template TOC exactly)

Front matter, in this order:
1. **Outer title page** ("Dissertation on …", Submitted by, Capstone Team Id, Under the guidance of, "August – Dec, 2026") — from `Page 1-2.docx`.
2. **Certificate** (with guide, Chairperson Dr. Shylaja S S, Registrar Dr. Sridhar K S signature blocks, External Viva block) — from `Page 1-2.docx`.
3. **Declaration** (SRN / Name / Signature table) — from `Page 3-8.docx`.
4. **Acknowledgement** — keep the template wording; fill the guide's name. Order of paragraphs: Guide → Project Coordinator (Dr. Chaitra B) → Chairperson (Dr. Shylaja S S) → Registrar (Dr. Sridhar K S) → Chancellor (Prof. Jawahar Doreswamy) → Vice-Chancellor (Dr. Suryaprasad J) → Parents → Family and friends (optional). The guidelines also list a CEO; add a line only if the template does, and ask the human if unsure.
5. **Abstract** — **≤ 150 words** (guidelines §5), one to two paragraphs, stating the problem, method, key result, and contribution. Count words programmatically.
6. **Table of Contents**, **List of Figures**, **List of Tables** — real Word fields (auto-updating), not typed text.

Main body (chapter numbering in Arabic):

| Ch. | Title | Notes |
|---|---|---|
| 1 | Introduction | scope, importance, relation to previous work and present development |
| 2 | Problem Statement | formal problem definition, objectives, scope/limits |
| 3 | Literature Review | numbered subsections per paper/approach: intro, characteristics & implementation, features, evaluation; end with a **research-gap** subsection. **Delete the template's sample entries** ("Provably Correct Peephole Optimizations with Alive", "CastQL") from the TOC. |
| 4 | Project Requirements Specification | purpose, scope, product perspective, user classes, functional requirements, non-functional requirements, external interfaces, constraints, assumptions. Use the department's PRS guideline if provided. |
| 5 | System Design (detailed) | 5.1 HLD (architecture, data flow, components), 5.2 LLD (modules, class/sequence diagrams, APIs, schemas), 5.3 design decisions and trade-offs. Guidelines list HLD and LLD documents; fold them in here. |
| 6 | Proposed Methodology | step-by-step approach, algorithms, equations, justification |
| 7 | Implementation and Pseudocode | module-by-module implementation, tech used, key code explanation, pseudocode for algorithms |
| 8 | Results and Discussion | experimental setup, tables, graphs, baselines, ablation, significance, limitations, implications |
| 9 | Conclusion and Future Work | summary of work and its utility, limitations, concrete next steps |
| — | References / Bibliography | IEEE style |
| — | Appendix A: Definitions, Acronyms and Abbreviations | |
| — | Appendix B: User Manual (optional) | include if the app has a UI; short, with screenshots |
| — | Hardware appendix | **only if** the project has hardware: component layout, full circuit, component list, datasheets |

The **last page** of the PDF/print is the first page of the plagiarism report. Leave a placeholder page `⚠ Attach first page of plagiarism report here` and flag it as a human action.

### 4.2 Formatting rules (from the guidelines)

- **A4** (210 × 297 mm), one-sided, margins **2.00 cm** all round, **1.5 line spacing** for body text.
- Body: **Times New Roman 12 pt, justified.**
- Chapter number + title: **centred, 18 pt**, bold. Section number + title: **left-justified, 16 pt**. Subsection: **left-justified, 14 pt**. Use real Word heading styles (Heading 1/2/3) with auto-numbering (1, 1.1, 1.1.1) so the TOC field works.
- Headings font: guidelines say "Bookman style". Use **Bookman Old Style** for titles/subtitles, defined once as a constant (`HEADING_FONT`) so the human can switch to Times New Roman in seconds.
- **Figures and tables numbered chapter-wise:** `Figure 5.2`, `Table 8.1`. Figure captions below the figure, table captions above the table. Reference every figure/table in the text.
- Important equations numbered decimally by chapter, right-aligned: (6.1).
- References in the text as `[1]`, `[2]` in order of first appearance.
- **Header** (from Chapter 1 onwards): left = project title, right = PES logo, with a rule line. **Footer:** left "Dept. of CSE", centre "August – Dec, 2026", right page number. Use the header/footer from `Page 10 onwards.docx` as the model.
- **Chapter first page: footer only, no header.** Header/footer start at the Introduction chapter. Implement with one section per chapter and "different first page".
- Page numbering: front matter unnumbered or roman; Chapter 1 starts at 1.

### 4.3 Conflicts and decisions (apply these, and record them in `BUILD_LOG.md`)

| Issue | Decision |
|---|---|
| Template `.docx` files use **US Letter** (21.59 × 27.94 cm) and 2.18 cm margins; guidelines require **A4** and **2.00 cm** | Use **A4 / 2.00 cm** for the whole report, including the cover pages. Keep the template's cover layout and fonts (Arial) intact. |
| Guidelines footer example says "Aug – Dec 2021" | Template says "August – Dec, 2026". Use **2026**. |
| Guidelines say the Conclusion should include the "plan of work for Capstone-2" | This is Phase 3 (final). Write **Future Work** instead, not a Capstone-2 plan. |
| Guidelines: "Size of titles/subtitles 12 (Bold and Underline)" vs. 18/16/14 elsewhere | Use **18/16/14** (stated twice, in guideline item 10 and the content-organisation list). |
| Abstract: guidelines ≤150 words; template says "not exceeding two paragraphs" | Satisfy both: **≤150 words, ≤2 paragraphs.** |
| Template TOC has leftover sample text and blank chapter numbers | Replace with the auto-generated TOC; number chapters 1–9. |

### 4.4 How to build it

- Preferred: Python with `python-docx` + `docxcompose` (to merge the four template files into one document while keeping their formatting), or `docx` (docx-js). Verify that sections, headers, footers, and the logo survive the merge.
- Generate TOC/LoF/LoT as Word fields; after building, update fields (LibreOffice headless or Word COM via PowerShell) and export the PDF.
- Write chapter text as Markdown or structured Python first (`work/report/ch01.md` …), then convert, so edits are cheap.
- Aim for a thorough report (typically 60–100 pages with figures). Prefer depth where evaluators look: architecture, algorithms, results.

### 4.5 Definition of done (D1)

- [ ] Opens in Word with no errors; TOC/LoF/LoT populated and page numbers correct.
- [ ] A4, 2 cm margins, 1.5 spacing, correct fonts/sizes verified by a script that inspects the `.docx` styles.
- [ ] Every chapter in the template TOC exists; no template placeholder text (`<SRN 1>`, "Title of the project", "Name 1", "Provably Correct…") remains.
- [ ] Abstract ≤150 words.
- [ ] Every figure/table is numbered chapter-wise and cited in text; every `[n]` resolves to a verified reference.
- [ ] All numbers match `facts/results.json`.
- [ ] Rendered PDF pages visually inspected (title page, certificate, a chapter opener, a page with a figure, a page with a table, the last page).

---

## 5. D2 — Research paper

**Output:** `deliverables/D2_Paper/paper.tex` (+ `references.bib`, figures, `paper.pdf`).

- **Format:** IEEE conference two-column (`\documentclass[conference]{IEEEtran}`). Use a standard IEEE template; if LaTeX is not installed, tell the human to use Overleaf or MiKTeX, or provide the IEEE Word template alternative.
- **Length:** 6–8 pages, unless the target venue says otherwise (ask the human for the target venue; if unknown, use IEEE conference defaults and keep the build parameterised).
- **Sections:** Title, Authors/affiliations (from `project_info.yaml`: PES University, Dept. of CSE, Bengaluru), Abstract (150–250 words), Index Terms, I. Introduction (problem, gap, contributions as a bullet list), II. Related Work, III. Methodology, IV. Experimental Setup (data, splits, baselines, metrics, implementation details), V. Results and Discussion (tables, figures, ablation, statistical significance, limitations), VI. Conclusion and Future Work, References (IEEEtran style, BibTeX).
- **Contribution framing:** the paper must state *one clear novel contribution* supported by the repo's experiments, and be honest about limits. Do not overstate. If the evidence for a claim is an open item, soften or drop the claim.
- **Consistency:** numbers and the architecture figure must match the report and the deck.
- **Originality:** write original prose; the paper is checked for plagiarism too. Do not paste report paragraphs verbatim, rewrite and condense.
- Build with `latexmk` (or `pdflatex` + `bibtex`); fix all warnings about undefined references and overfull boxes.
- Add `deliverables/D2_Paper/VENUE_NOTES.md` with 3–5 candidate venues **only if you can verify them** (name, deadline, format). Otherwise leave "TODO: human to pick venue" — the PPT's Documentation slide asks which conferences are targeted/submitted to.

**Definition of done:** compiles cleanly to PDF; every citation resolves; every figure is legible in two-column width; the guide can review it as-is.

---

## 6. D3 — Project poster (A3 PDF)

**Output:** `deliverables/D3_Poster/Poster.pdf` (**A3**) + the editable source (HTML/CSS or `.pptx`).

### 6.1 Template layout (read `templates/Capstone_Project_Poster_template.png`)

- **Header band** (navy, ≈ `#1F2A60`): PES University logo in a white box on the left; centred white text: **Project Title** (large), "Department of Computer Science and Engineering", "PES University, RR Campus, Bengaluru - 560085."
- **Three columns** separated by thin grey vertical rules, each section title in a rounded pill banner with white bold capitals:
  - **Column 1 (light blue, ≈ `#5FC1DD`):** PROBLEM STATEMENT → KEY FEATURES → RESULTS AND DISCUSSION
  - **Column 2 (green, ≈ `#7FBA00`):** OBJECTIVES → PROPOSED METHODOLOGY → "Authors:" line + "Photographs of team members (students) and Guide with names" at the bottom
  - **Column 3 (purple, ≈ `#B09AD6`):** SYSTEM ARCHITECTURE → CONCLUSION AND FUTURE WORK
- Sample the exact colours from the PNG with a script rather than trusting these approximations.
- The template has **typos** in two banners ("SYSTEM ARCHITECTUREE", "CONCLSUSION AND FUTURE WORK"). Use the correct spellings: **SYSTEM ARCHITECTURE** and **CONCLUSION AND FUTURE WORK**.
- The template image is ~4:3, but the submission must be **A3 (420 × 297 mm landscape, ratio ≈ 1.414)**. Re-flow the same structure onto an A3 canvas; do not stretch the image.

### 6.2 Content per section (replace the template's prompt bullets)

| Section | Content |
|---|---|
| Problem Statement | the problem + 2–3 line introduction and scope |
| Key Features | core features; what makes the project unique |
| Results and Discussion | 1–2 key charts/screenshots, a compact metrics table, comparison vs. baselines/existing systems, final achievements |
| Objectives | main objectives and specific goals |
| Proposed Methodology | step-by-step approach, tools/frameworks, algorithms, how it is implemented (small pipeline diagram) |
| System Architecture | high-level architecture, data flow, modules, block diagram |
| Conclusion and Future Work | key points, future work, real-world applications |
| Authors | names + SRNs; guide name; team/guide photos from `assets/photos/` |

### 6.3 How to build

- Preferred: **HTML + CSS** sized to `420mm × 297mm`, rendered to PDF with Playwright/Chromium (`page.pdf({width:'420mm', height:'297mm', printBackground:true})`). Embed fonts. Alternatively `python-pptx` with a custom A3 slide size.
- Legibility: poster is read from ~1 m. Body text ≥ **16 pt** at A3, section banners ≥ 24 pt, title ≥ 54 pt. Prefer figures and short bullets over paragraphs; no section should overflow its column.
- Rasterised figures ≥ 300 DPI at placed size; vector (SVG) for diagrams.
- If photos are missing, leave labelled empty frames and add a human action.
- Export PDF, then rasterise it and visually inspect for overflow, clipped text, and pill alignment.

**Definition of done:** PDF page size is exactly A3; all 7 template sections + authors present with correct spelling; the guide can approve it.

---

## 7. D4 — ESA presentation (`.pptx`)

**Template:** `ESA_Phase3_PPT-Template.pptx` (16:9, 12 slides). **Output:** `deliverables/D4_PPT/ESA_Phase3.pptx` + `.pdf`.

The presentation **must strictly follow the template's flow and cover every attribute listed on each slide.**

### 7.1 Slide-by-slide spec

| # | Template title | What it must contain |
|---|---|---|
| 1 | Title slide ("UE23CS441A – Capstone Project Phase – 3 / SEMESTER - VII / END SEMESTER ASSESSMENT") | fill **Project Title, Project ID, Project Guide, Project Team** |
| 2 | Outline | keep the outline list as in the template (Abstract; Modules and Implementation Details; Project Demonstration; Results and Discussion; Depth of Understanding; Applicability of Proposed Methodology in Other Domains; Research Frontiers; Documentation; References) |
| 3 | Abstract | problem addressed; basic introduction and scope; objective and adopted approach; context. **Also state the research gap here** — the evaluation criteria explicitly assess "research gaps". |
| 4 | Modules and Implementation Details | list all modules/features; per module: **name, technology used, code explanation**; algorithms & pseudocode (for research projects). Add architecture diagram. Use continuation slides ("… (contd.)") if more than ~4 modules. |
| 5 | Project Demonstration | module-wise functionalities and integration; successful execution under demo conditions; **dataset creation shown wherever applicable**. Add a short screen-flow strip and a "Demo plan" box. |
| 6 | Results and Discussion | comprehensive results, comparative analysis, interpretation; graphs, tables of results, comparison, limitations, implications |
| 7 | Depth of Understanding | **ablation study**; interpretation of code, architecture and results; technical justification; critical analysis |
| 8 | Applicability of Proposed Methodology in Other Domains | potential domains; common problem; mapping of methodology components; modifications required; suitable datasets/data sources; expected benefits; feasibility and limitations; comparison with existing approaches; future scope. Use a table, not nine bullets. |
| 9 | Research Frontiers | key conclusions; glimpse of future work; next steps to take the prototype further. Frame as open research questions and where the field is heading. |
| 10 | Documentation | show **evidence and status** of: project report finalised by guide; IEEE-format paper ready for submission; target conferences / any submissions (list); the 2–3 min video (embed or link so it can be played). |
| 11 | References | IEEE style, same list as the paper/report. |
| 12 | Thank You | keep; add Q&A prompt. |

Also make sure the deck visibly covers the evaluation vocabulary: **objectives, research gaps, research frontiers, proposed methodology, implementation.** Put objectives and methodology on slides 3–4 (or contd. slides) if the template has no dedicated slide.

### 7.2 Mechanics

- Open the template with `python-pptx` (or pptxgenjs). **Reuse the template's layouts, logo, fonts, and colours.** Do not rebuild slides from scratch.
- On every content slide replace the footer text box "Title of the Project" with the real title and the `name1_name2_name3_name4` placeholder with the real names (as in the template's underscore convention, e.g. `Ananya_Rahul_Meera_Karthik`).
- Fill placeholders; delete the template's instruction text; duplicate slides with the same layout for "(contd.)" slides.
- One idea per slide, short bullets, large figures. Minimum body font 18 pt. Charts are exported at high resolution from `assets/figures/`; no screenshots of tables, use real PPT tables or clean images.
- Add **speaker notes to every slide**: the talk track (~60–90 s per slide), who presents it, and the transition. Target total length: confirm the ESA slot with the human (`Team Schedule and Venue` file was not provided); if unknown, plan for ~15 minutes presentation + demo + Q&A.
- Slide 10's video: embed the D5 `.mp4` or place a clearly labelled link; do not rely on internet.
- Export to PDF (LibreOffice headless, or PowerPoint COM on Windows), rasterise each slide, and **inspect every slide image** for overflow, overlap, and clipped text.

**Definition of done:** 12+ slides in template order; zero template placeholder text remaining; every slide image checked; notes present; PDF backup exported.

---

## 8. D5 — Project demonstration

The panel wants the **working model and the complete integrated project, with module-wise functionality.** Live demo is preferred; a 2–3 min video is the allowed fallback for time-consuming demos. Build both so the team is never stuck.

1. **`deliverables/D5_Demo/DEMO_RUNBOOK.md`:** exact steps to start the system on the demo laptop (PowerShell commands, Docker Compose up, ports, environment variables, seed/demo data), a **pre-flight checklist** (models loaded, ports free, offline-safe, sample inputs ready, screen resolution, battery, backup copy on USB), a module-by-module demo script (what to click, what to say, expected output, ~time), and a **failure playbook** (what to do if the backend/model/network fails → switch to the video).
2. **One-command start/stop scripts** (`scripts/demo_up.ps1`, `scripts/demo_down.ps1`) and a **smoke test** (`scripts/demo_check.py` or `.ps1`) that hits each module/endpoint with sample input and prints PASS/FAIL. Run it and fix failures.
3. **Demo data:** curated sample inputs that finish quickly and show each module. If the project creates a dataset, include a short script that shows dataset creation, since the template says to show it wherever applicable.
4. **Video (2–3 minutes = 120–180 s):**
   - `DEMO_VIDEO_SCRIPT.md`: shot list with timestamps and narration text (hook → problem → live walk-through of each module → key result → closing).
   - If the project has a web UI, automate the recording with **Playwright** (`recordVideo`) driving the exact script; stitch/trim and add captions with **ffmpeg** (install via `winget install Gyan.FFmpeg` if absent). Output `demo.mp4` (H.264, 1080p, < 100 MB).
   - If the demo can't be automated (e.g. hardware, notebook-only), write the script and storyboard and give the human a 5-line recording guide (OBS Studio or Xbox Game Bar `Win+G`), and flag as a human action.
   - Narration is optional; if absent, use readable on-screen captions.
5. Verify the final video's duration with `ffprobe` (must be 2–3 min).

**Definition of done:** smoke test passes from a clean start; runbook was followed end-to-end by you at least once; video exists and is 2–3 min, or the human action is recorded in `STATUS.md`.

---

## 9. D6 — Panel Q&A prep (individual preparedness)

Every member must explain their own contribution, show technical understanding, and answer panel questions. Generate `deliverables/D6_QA/QA_PREP.md`:

1. **Per-member sheet** (from `project_info.yaml` contributions and git blame/commit history): modules owned, key files, the three most important design decisions and why, the hardest bug and fix, and "explain this code" walk-throughs of the 3–5 most important functions with file:line references.
2. **Cross-cutting questions** with model answers (concise, honest): why this approach over alternatives; why these metrics; data leakage and how it was avoided; ablation findings; statistical significance; limitations; ethics/privacy; scalability; what you'd do with 3 more months; how it differs from the cited related work.
3. **Hard-question list** — the 15 most likely panel attacks on weak points you actually found in the project (be honest; a prepared answer to a weakness is worth more than silence).
4. **60-second and 3-minute project pitch** the whole team can say consistently.
5. **Glossary** of every acronym/term on the slides.

---

## 10. Quality gates (run before declaring anything done)

1. **Reproducibility:** results script runs on a clean checkout; numbers in D1–D4 match `facts/results.json`.
2. **Consistency check (script):** `scripts/consistency_check.py` extracts the title, names, SRNs, guide, and top-3 metrics from the `.docx`, `.tex`, `.pptx`, and poster source, and fails if any differ from `project_info.yaml` / `facts/results.json`. Run it and fix mismatches.
3. **Placeholder sweep:** grep all outputs for `<SRN`, `Name 1`, `Title of the project`, `Title of the Project`, `name1_name2`, `Lorem`, `TODO`, `⚠`. Every `TODO` must appear in `STATUS.md`.
4. **Visual QA:** render D1 (key pages), D3, D4 to images and look at them. Fix overflow, clipping, blurry figures, wrong header/footer.
5. **Spelling and grammar pass** on all text (the guidelines explicitly require it). Fix the poster-template typos noted in §6.
6. **Reference check:** each reference verified; formatting IEEE; ordering by first citation.
7. **Originality:** no copied passages; paraphrase and cite. (The official ≤15% check is done by the human at the PESU library.)

---

## 11. STATUS.md and final report format

Write `deliverables/STATUS.md` with:

- ✅ Done (per deliverable, with file paths)
- ⚠ Open TODOs that block completeness (with the exact input needed)
- 🧑 **Human actions** (see below)
- Decisions made where the templates/guidelines conflicted (§4.3)
- How to rebuild everything (`scripts/build_all.ps1`, one command)

### Human-action checklist (copy into STATUS.md)

- [ ] Fill `project_info.yaml` (names, SRNs, Team ID, Project ID, guide, contributions, target venues).
- [ ] Provide team + guide **photographs** for the poster.
- [ ] **Guide approval** of the report, research paper and poster **before the ESA**.
- [ ] **Plagiarism check at the PESU library** (max 15%); attach its **first page as the last page** of the report; **email the complete plagiarism report to the guide.**
- [ ] Print the report **one-sided**; **hard-bound, beige/cream cover, plastic cover**; one **department copy** (plus copies for students/guide/sponsor if needed). Do this by **Mon 7 Dec**.
- [ ] Collect **signatures** (declaration, certificate).
- [ ] Upload documentation, final presentation and user manual to the **project repository server** (compulsory per guidelines).
- [ ] Bring poster **PDF (A3)**, paper, PPT (+ PDF backup), demo video on a USB, and the laptop with the demo preinstalled.
- [ ] Check the **team schedule and venue** (that file was not provided to Claude Code); **report 15 minutes early**; **formal attire**.
- [ ] Rehearse the full run with a timer; every member practises their own part and the Q&A.

---

## 12. Evaluation criteria (what the panel scores — optimise for these)

| Criterion | What it means for the build |
|---|---|
| **Project Demonstration** | the system runs under demo conditions; module-wise functionality and overall integration are visible → D5 |
| **Presentation** | clear and complete: objectives, research gaps, research frontiers, proposed methodology, implementation → D4 |
| **Depth of Understanding** | technical justification, architecture and algorithm understanding, code interpretation, individual contribution, critical analysis → D4 slide 7, D6 |
| **Results and Discussion** | experimental results, appropriate graphs/tables, comparative analysis, interpretation, findings, limitations → D1 ch. 8, D2 §V, D3, D4 slide 6 |

---

## 13. How to start

1. Confirm you have read this file. In one short message list what is missing from `templates/` and `project_info.yaml`, and ask the human for it in **one batched request**.
2. Without waiting for answers, begin Phase 0 and keep going; fill identity fields as `⚠ TODO` until they arrive.
3. Work in the order of §3. After each deliverable, run the relevant gate in §10, log it in `BUILD_LOG.md`, and move on.
4. When finished, print the contents of `STATUS.md` as your final message.
