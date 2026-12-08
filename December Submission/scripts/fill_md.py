"""Fill {{fact}} tokens (and {{info.title}}, {{info.guide}}) in a Markdown template.
    python scripts/fill_md.py work/qa/QA_PREP_template.md deliverables/D6_QA/QA_PREP.md
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR

src, dst = sys.argv[1], sys.argv[2]
t = open(src, encoding="utf-8").read()
t = t.replace("{{info.title}}", BR.INFO["project_title"]).replace("{{info.guide}}", BR.INFO["guide"]["name"])
t = BR.fill_tokens(t)
os.makedirs(os.path.dirname(dst), exist_ok=True)
open(dst, "w", encoding="utf-8").write(t)
print("wrote", dst, "unresolved:", sorted(set(BR.LOG["unresolved_tokens"])))
