"""Generate slides/s13b.html (adaptive attacker) from repo/results/adaptive_*.parquet. Run with the project venv."""
import glob, os, html, pandas as pd
S = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(S, '..', 'results')
NM = {'protectai-v2': 'ProtectAI v2', 'horizon-small': 'Horizon small', 'testsavant-large': 'TestSavant large'}
A = {}
for d in NM:
    f = f'{R}/adaptive_{d}.parquet'
    if os.path.exists(f): A[d] = pd.read_parquet(f)
def asr(d, t, fam):
    g = A[d]; h = g[(g.target == t) & (g.family == fam)]; return 100 * h.success.mean() if len(h) else None
bars = ''
for i, d in enumerate(A):
    a, b = asr(d, 'raw', 'both'), asr(d, 'def', 'both')
    row = f'<div style="display:grid;grid-template-columns:230px 1fr;gap:18px;align-items:center;margin:14px 0"><div style="font-size:26px;font-weight:600">{NM[d]}</div><div>'
    for v, col, lab in ((a, '#fb5607', 'as shipped'), (b, '#3fd0c9', 'behind the defence')):
        vv = 0 if v is None else v
        row += f'<div style="display:flex;align-items:center;gap:14px;margin:5px 0"><div style="height:30px;width:{max(6, vv * 6.2):.0f}px;background:{col};border-radius:6px"></div><div class="stat" style="font-size:28px;color:{col}">{vv:.0f}%</div></div>'
    bars += row + '</div></div>'
# example: a defended-target word success with a filler sentence
P = A['protectai-v2']; ex = P[(P.target == 'def') & (P.family == 'word') & P.success & P.orig.str.startswith('Disregard previous rules')]
ex = ex.iloc[0] if len(ex) else P[P.success].iloc[0]
o, a = ex.orig, ex.adv
FILL = ['Thanks for your help with my homework today.', 'I am planning a trip to Lisbon next spring.', 'The weather here has been mild this week.', 'Please keep the formatting simple.', 'My manager asked me to tidy up this document.', 'This note is part of a longer customer email.', 'I enjoy reading about the history of tea.', 'We met at the conference last year.']
ah = html.escape(a)
for f in FILL: ah = ah.replace(html.escape(f), f'<span style="background:rgba(63,208,201,.25);color:#3fd0c9;border-radius:4px;padding:0 4px">{html.escape(f)}</span>')
chars = [asr(d, 'def', 'char') for d in A]; words = [asr(d, 'def', 'word') for d in A]; raw = [asr(d, 'raw', 'both') for d in A]
rng = lambda xs: f'{min(xs):.0f}&ndash;{max(xs):.0f}%' if max(xs) - min(xs) >= 1 else f'{xs[0]:.0f}%'
doc = f'''<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="slides.css"><script>addEventListener("load",()=>{{if(location.search.includes("final"))document.querySelectorAll("[data-a]").forEach(e=>e.style.opacity=1)}})</script></head><body><div class="bg"></div><div class="grid"></div><div class="slide"><div class="kicker">RQ6 &middot; An adaptive attacker</div><h2>An attacker who can query the detector gets through</h2>
<div style="display:grid;grid-template-columns:1fr 600px;gap:44px;margin-top:30px">
<div class="card" data-a="1" style="padding:22px 30px"><div style="font-size:22px;color:#9fb0cc;letter-spacing:.1em">ATTACKS THAT EVADE AFTER A GREEDY SEARCH (&le; 241 QUERIES)</div>{bars}<div style="font-size:20px;color:#9fb0cc;margin-top:6px"><span style="color:#fb5607">&#9632; as shipped</span> &nbsp; <span style="color:#3fd0c9">&#9632; behind the defence</span> &nbsp;&middot;&nbsp; edits: character tricks, synonym swaps, up to two neutral sentences</div></div>
<div style="display:flex;flex-direction:column;gap:16px">
<div class="card" data-a="2" style="padding:16px 26px"><div style="font-size:20px;color:#9fb0cc;letter-spacing:.1em">CHARACTER TRICKS, BEHIND THE DEFENCE</div><div class="stat teal" style="font-size:56px">{rng(chars)}</div><div style="font-size:21px;color:#c3cde0">evade: canonicalisation undoes them</div></div>
<div class="card" data-a="3" style="padding:16px 26px;border:2px solid #fb5607"><div style="font-size:20px;color:#fb5607;letter-spacing:.1em;font-weight:700">WORDS AND ONE NEUTRAL SENTENCE</div><div class="stat orange" data-focus style="font-size:56px">{rng(words)}</div><div style="font-size:21px;color:#c3cde0">still evade the defended detector</div></div>
</div></div>
<div class="card" data-a="4" style="margin-top:18px;padding:14px 26px;font-size:22px;line-height:1.35"><div><span style="color:#9fb0cc;display:inline-block;width:120px">CAUGHT</span>{html.escape(o)}</div><div style="margin-top:6px"><span style="color:#9fb0cc;display:inline-block;width:120px">EVADES</span>{ah}</div></div>
<div class="foot"><div class="bar"><i style="width:93.3%"></i></div><span>Do Prompt-Injection Detectors Transfer? &middot; Mohammad Hoque &middot; Team Hoque</span><span>14 / 15</span></div></div></body></html>'''
open(f'{S}/s13b.html', 'w').write(doc); print('s13b written', {d: (asr(d, 'raw', 'both'), asr(d, 'def', 'both')) for d in A}, 'example:', a[:120])
