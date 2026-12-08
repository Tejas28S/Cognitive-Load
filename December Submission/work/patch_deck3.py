p='scripts/build_deck.py'; s=open(p,encoding='utf-8').read()
a='''        for r in keep_p.runs[1:]: r._r.getparent().remove(r._r)
        if keep_p.runs: keep_p.runs[0].text = title
        else: keep_p.add_run().text = title'''
b='''        text_runs = [r for r in keep_p.runs if r.text.strip()]
        main = text_runs[0] if text_runs else (keep_p.runs[0] if keep_p.runs else keep_p.add_run())
        for r in keep_p.runs:
            if r._r is not main._r: r._r.getparent().remove(r._r)
        from pptx.oxml.ns import qn as _qn
        for br in keep_p._p.findall(_qn("a:br")): keep_p._p.remove(br)
        main.text = title'''
assert s.count(a)==1; s=s.replace(a,b); open(p,'w',encoding='utf-8').write(s); print('ok')
