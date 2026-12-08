# Rebuild every ESA deliverable from project_info.yaml + facts/. Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File "December Submission\scripts\build_all.ps1" [-Version v2] [-WithDemo]
# -WithDemo also starts the app, re-captures screenshots and re-records the demo video (~5 min).
# Outputs are versioned (Report_<Version>, ESA_Phase3_<Version>, Poster_<Version>); existing versions are not overwritten
# unless you pass the same -Version again.
param([string]$Version = "v2", [switch]$WithDemo)
$ErrorActionPreference = "Stop"
$sub = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $sub
$env:PYTHONIOENCODING = "utf-8"

function Step($name, $cmd) {
    Write-Host "== $name" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

Step "facts"      @("scripts/build_facts.py")
Step "figures"    @("scripts/make_figures.py")
if ($WithDemo) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "demo_up.ps1")
    Step "facts (with demo check)" @("scripts/build_facts.py")
    Step "screenshots" @("scripts/capture_app.py")
    Step "demo video"  @("scripts/record_demo.py")
}
Step "D1 report"  @("scripts/build_report.py", "--version", $Version)
Step "D2 paper"   @("scripts/build_paper.py")
Step "D3 poster"  @("scripts/build_poster.py", "--version", $Version)
Step "D6 Q&A"     @("scripts/fill_md.py", "work/qa/QA_PREP_template.md", "deliverables/D6_QA/QA_PREP.md")
Step "D4 slides"  @("scripts/build_deck.py", "--version", $Version)
Write-Host "== report format check" -ForegroundColor Cyan
& python scripts/check_report_format.py "deliverables/D1_Report/Report_$Version.docx"
Write-Host "== consistency check" -ForegroundColor Cyan
& python scripts/consistency_check.py
Write-Host "Done. See deliverables/STATUS.md and work/consistency_report.json"
