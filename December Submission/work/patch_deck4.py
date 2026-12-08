p='scripts/build_deck.py'; s=open(p,encoding='utf-8').read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]; s=s.replace(a,b)
R('"**Approach.** 1,476 features per 10 s window \u2192 dual-stream network with attention fusion \u2192','"**Approach.** 1,476 features per 10 s window \u2192 dual-stream EEG + fNIRS fusion " + cite("fazli2012", "aghajani2017") + " with attention \u2192')
R('"**DANN harmful at \u03bb \u2265 0.5:** {{ablation.S9_dann10.delta|sf3}} at \u03bb = 1",','"**DANN " + cite("ganin2017") + " harmful at \u03bb \u2265 0.5:** {{ablation.S9_dann10.delta|sf3}} at \u03bb = 1",')
R('["SHAP: fNIRS {{shap.fnirs_share|pct1}}','["SHAP " + cite("lundberg2017") + ": fNIRS {{shap.fnirs_share|pct1}}')
R('"Per-subject normalisation is transductive;','"Per-subject normalisation " + cite("saha2020") + " is transductive;')
R('''    for k in ["shin2018", "fazli2012", "aghajani2017", "saha2020", "ganin2017", "lundberg2017"]:
        cite(k)                                   # also listed: background works named in notes/report
''','')
R('textbox(s, 0.6, 1.5, 12.2, 5.3, items, size=13, bullet=False, spacing=5)','textbox(s, 0.6, 1.5, 12.2, 5.3, items, size=15, bullet=False, spacing=6)')
open(p,'w',encoding='utf-8').write(s); print('ok')
