p='scripts/build_deck.py'; s=open(p,encoding='utf-8').read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]; s=s.replace(a,b)
R('''    if sub:
        textbox(slide, 0.95, 1.08, 10.8, 0.45, [sub], size=20, bullet=False, color=MUTED)''','''    if title_shape is not None and title_shape.top < Inches(0.2):      # slides 9/11: template title box sits at y=0
        title_shape.top, title_shape.height = Inches(0.4), Inches(1.0)
    if sub:
        if title_shape is not None:
            title_shape.top, title_shape.height = Inches(0.3), Inches(0.8)
        textbox(slide, 0.95, 1.05, 10.8, 0.45, [sub], size=20, bullet=False, color=MUTED)''')
R('''    textbox(s, 0.6, 1.0, 4.0, 5.8, [("##", "Key conclusions"),''','''    textbox(s, 0.6, 1.5, 4.0, 5.3, [("##", "Key conclusions"),''')
R('''    textbox(s, 4.8, 1.0, 4.0, 5.8, [("##", "Open research questions"),''','''    textbox(s, 4.8, 1.5, 4.0, 5.3, [("##", "Open research questions"),''')
R('''    textbox(s, 9.0, 1.0, 3.9, 5.8, [("##", "Next steps"),''','''    textbox(s, 9.0, 1.5, 3.9, 5.3, [("##", "Next steps"),''')
R('''    textbox(s, 0.6, 1.0, 12.2, 5.8, items, size=13, bullet=False, spacing=5)''','''    textbox(s, 0.6, 1.5, 12.2, 5.3, items, size=13, bullet=False, spacing=5)''')
open(p,'w',encoding='utf-8').write(s); print('ok')
