p='scripts/build_deck.py'; s=open(p,encoding='utf-8').read()
def R(a,b,cnt=1):
    global s
    assert s.count(a)==cnt, (s.count(a), a[:80]); s=s.replace(a,b)
# robust title replacement + subtitle support
R('''def prep(slide, title=None, keep=()):''','''def prep(slide, title=None, keep=(), sub=None):''')
R('''    if title is not None and title_shape is not None:
        tf = title_shape.text_frame
        p0 = tf.paragraphs[0]
        for r in p0.runs[1:]: r._r.getparent().remove(r._r)
        if p0.runs: p0.runs[0].text = title
        else: p0.add_run().text = title
        for p in tf.paragraphs[1:]: p._p.getparent().remove(p._p)
    return title_shape''','''    if title is not None and title_shape is not None:
        tf = title_shape.text_frame
        keep_p = next((p for p in tf.paragraphs if p.text.strip()), tf.paragraphs[0])
        for p in list(tf.paragraphs):
            if p is not keep_p: p._p.getparent().remove(p._p)
        for r in keep_p.runs[1:]: r._r.getparent().remove(r._r)
        if keep_p.runs: keep_p.runs[0].text = title
        else: keep_p.add_run().text = title
    if sub:
        textbox(slide, 0.95, 1.08, 10.8, 0.45, [sub], size=20, bullet=False, color=MUTED)
        SUBBED[id(slide.part)] = len(slide.shapes)
    return title_shape


SUBBED = {}


def shift_below_subtitle(slide):
    """Content placed for y >= 1.3 in is moved under the subtitle line and shrunk slightly."""
    n0 = SUBBED.get(id(slide.part))
    if n0 is None: return
    k, E = 0.94, 914400
    for sh in list(slide.shapes)[n0:]:
        top = sh.top / E
        if top < 1.3: continue
        new_top = 1.62 + (top - 1.35) * k
        if sh.shape_type == 13:                                  # picture: keep aspect, keep centre
            cx = sh.left + sh.width / 2
            sh.width = int(sh.width * k); sh.height = int(sh.height * k); sh.left = int(cx - sh.width / 2)
        else:
            sh.height = int(sh.height * k)
        sh.top = int(new_top * E)''')
subs = [
 ('prep(s, "Abstract (contd.) \u2013 Objectives and Research Questions")', 'prep(s, "Abstract (contd.)", sub="Objectives and research questions")'),
 ('prep(s, "Modules and Implementation Details (contd.) \u2013 Proposed Methodology")', 'prep(s, "Modules and Implementation Details (contd.)", sub="Proposed methodology: from raw signals to model input")'),
 ('prep(s, "Modules and Implementation Details (contd.) \u2013 Model")', 'prep(s, "Modules and Implementation Details (contd.)", sub="Model: dual-stream network with attention fusion")'),
 ('prep(s, "Modules and Implementation Details (contd.) \u2013 Algorithms and Pseudocode")', 'prep(s, "Modules and Implementation Details (contd.)", sub="Algorithms and pseudocode")'),
 ('prep(s, "Modules and Implementation Details (contd.)")', 'prep(s, "Modules and Implementation Details (contd.)", sub="Module name, technology used and code explanation")'),
 ('prep(s, "Results and Discussion (contd.) \u2013 Protocol Study (RQ4)")', 'prep(s, "Results and Discussion (contd.)", sub="Protocol study: only the evaluation split changes (RQ4)")'),
 ('prep(s, "Results and Discussion (contd.) \u2013 Comparison and Limitations")', 'prep(s, "Results and Discussion (contd.)", sub="Comparative analysis and limitations")'),
 ('prep(s, "Depth of Understanding (contd.) \u2013 Interpretation and Critical Analysis")', 'prep(s, "Depth of Understanding (contd.)", sub="Interpretation of results and critical analysis")'),
]
for a,b in subs: R(a,b)
R('''        if callable(fn): fn(sl)''','''        if callable(fn): fn(sl); shift_below_subtitle(sl)''')
open(p,'w',encoding='utf-8').write(s); print('ok')
