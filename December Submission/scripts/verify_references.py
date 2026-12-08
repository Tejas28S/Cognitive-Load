"""Verify every reference DOI (Crossref, falling back to DataCite for arXiv DOIs), and build the
IEEE-formatted citation string *from the registry metadata* so author lists, volumes and pages are
never retyped by hand.  Output: facts/references_verified.json (one record per reference, in the
master order of facts/references.json).  Exit code 1 if anything fails to verify."""
import json, os, sys, time, urllib.parse, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
FACTS = os.path.join(HERE, "..", "facts")
REFS = json.load(open(os.path.join(FACTS, "references.json"), encoding="utf-8"))
UA = {"User-Agent": "reference-checker/1.0 (academic report build)"}
MONTHS = ["Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec."]


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
        return json.loads(r.read().decode())


def norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def initials(given):
    parts = []
    for tok in given.replace(".", ". ").split():
        if "-" in tok:
            parts.append("-".join(t[0] + "." for t in tok.split("-") if t))
        elif tok[0].isalpha():
            parts.append(tok[0] + ".")
    return " ".join(parts)


def authors_ieee(names):
    names = [n for n in names if n]
    if len(names) > 6:
        return names[0] + " et al."
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def from_crossref(m):
    au = [f'{initials(a.get("given", ""))} {a.get("family", "")}'.strip() for a in m.get("author", [])]
    if not au and m.get("editor"):
        au = [f'{initials(a.get("given", ""))} {a.get("family", "")}'.strip() for a in m["editor"]]
    title = (m.get("title") or [""])[0]
    cont = (m.get("container-title") or [""])
    cont = cont[-1] if cont else ""
    dp = (m.get("issued", {}).get("date-parts") or [[None]])[0]
    year, month = dp[0], (dp[1] if len(dp) > 1 else None)
    date = (MONTHS[month - 1] + " " if month else "") + str(year)
    t = m.get("type")
    s = authors_ieee(au) + ", "
    if t in ("journal-article",):
        s += f'“{title},” {cont}'
        if m.get("volume"): s += f', vol. {m["volume"]}'
        if m.get("issue"): s += f', no. {m["issue"]}'
        if m.get("page"): s += (f', pp. {m["page"].replace("-", "–")}' if "-" in m["page"] else f', Art. no. {m["page"]}')
        elif m.get("article-number"): s += f', Art. no. {m["article-number"]}'
        s += f", {date}"
    elif t in ("proceedings-article",):
        s += f'“{title},” in {cont}'
        if m.get("page"): s += f', pp. {m["page"].replace("-", "–")}'
        s += f", {date}"
    elif t in ("book-chapter",):
        s += f'“{title},” in {cont}'
        pub = m.get("publisher")
        if pub: s += f". {pub}"
        if m.get("page"): s += f', pp. {m["page"].replace("-", "–")}'
        s += f", {year}"
    else:
        s += f'“{title},” {cont}, {date}'
    s += f', doi: {m["DOI"]}.'
    return title, year, s


def from_datacite(d):
    a = d["data"]["attributes"]
    au = []
    for c in a.get("creators", []):
        if c.get("familyName"):
            au.append(f'{initials(c.get("givenName", ""))} {c["familyName"]}'.strip())
        else:
            nm = c.get("name", "")
            if "," in nm:
                fam, giv = [x.strip() for x in nm.split(",", 1)]
                au.append(f"{initials(giv)} {fam}")
            else:
                au.append(nm)
    title = a["titles"][0]["title"]
    year = a.get("publicationYear")
    arx = a["doi"].split("arxiv.")[-1] if "arxiv" in a["doi"].lower() else a["doi"]
    s = f'{authors_ieee(au)}, “{title},” arXiv preprint arXiv:{arx}, {year}, doi: {a["doi"]}.'
    return title, year, s


out, bad = [], 0
for r in REFS:
    rec = dict(key=r["key"], claimed_title=r["title"], doi=r["doi"])
    try:
        try:
            m = get("https://api.crossref.org/works/" + urllib.parse.quote(r["doi"]))["message"]
            title, year, ieee = from_crossref(m)
            rec["registry"] = "crossref"
        except urllib.error.HTTPError:
            d = get("https://api.datacite.org/dois/" + urllib.parse.quote(r["doi"].lower(), safe=""))
            title, year, ieee = from_datacite(d)
            rec["registry"] = "datacite"
        ok = norm(r["title"])[:35] == norm(title)[:35]
        rec.update(found_title=title, year=year, ieee=r.get("ieee_override", ieee), status="VERIFIED" if ok else "TITLE_MISMATCH")
    except Exception as e:
        rec.update(status="ERROR", error=str(e))
    bad += not rec["status"] == "VERIFIED"
    print(f'{rec["status"]:15s} {r["key"]:22s} {rec.get("ieee", rec.get("error", ""))[:150]}', flush=True)
    out.append(rec)
    time.sleep(0.25)

json.dump(out, open(os.path.join(FACTS, "references_verified.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\n{len(out) - bad}/{len(out)} verified")
sys.exit(1 if bad else 0)
