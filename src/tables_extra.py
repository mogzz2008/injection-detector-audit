"""Tables for the adaptive attack and the dataset-shift fixes:  python src/tables_extra.py
 -> paper/tables/t9_shiftfix.html, paper/tables/t10_adaptive.html (if the adaptive results exist); also adds 'shiftfix' and 'adaptive' to results/summary.json"""
import json, os, glob
from common import *
from scipy.stats import norm
def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper', 'tables')
NM = {'protectai-v2': 'ProtectAI v2', 'horizon-small': 'Horizon small', 'testsavant-large': 'TestSavant large', 'deepset-deb': 'deepset DeBERTa', 'fmops-distil': 'fmops DistilBERT'}
S = json.load(open(f'{RES}/summary.json')); sf = json.load(open(f'{RES}/shiftfix.json')); S['shiftfix'] = sf
pc = lambda x: f'{100 * x:.1f}'
rows = ''
for d in ['protectai-v2', 'horizon-small', 'testsavant-large', 'deepset-deb', 'fmops-distil']:
    r = sf['recal'][d]; t, a, b = r['transfer'], r['50'], r['100']
    rows += f'<tr><td class="l">{NM[d].split()[0]}</td><td>{pc(t["fpr_mean"])}</td><td>{100 * t["frac_over_10"]:.0f}%</td><td>{pc(a["fpr_mean"])}</td><td>{100 * a["frac_over_10"]:.0f}%</td><td>{pc(b["fpr_mean"])}</td><td>{100 * b["frac_over_10"]:.0f}%</td><td>{100 * t["tpr_mean"]:.0f}&rarr;{100 * b["tpr_mean"]:.0f}</td></tr>'
open(f'{P}/t9_shiftfix.html', 'w').write('<table class=""><thead><tr><th rowspan="2">Detector</th><th colspan="2">Carried over</th><th colspan="2">Recal., n&nbsp;=&nbsp;50</th><th colspan="2">Recal., n&nbsp;=&nbsp;100</th><th rowspan="2">Recall (%)</th></tr><tr><th>FPR</th><th>&gt;10%</th><th>FPR</th><th>&gt;10%</th><th>FPR</th><th>&gt;10%</th></tr></thead><tbody>' + rows + '</tbody></table>')
fs = glob.glob(f'{RES}/adaptive_*.parquet'); fs = [f for f in fs if 'v1prob' not in f]
if fs:
    A = pd.concat([pd.read_parquet(f).assign(det=os.path.basename(f)[9:-8]) for f in fs]); S['adaptive'] = {}
    rows = ''
    for d in [x for x in NM if x in set(A.det)]:
        g = A[A.det == d]; S['adaptive'][d] = {}
        cells = []
        for tgt in ('raw', 'def'):
            for fam in ('char', 'word', 'both'):
                h = g[(g.target == tgt) & (g.family == fam)]
                if not len(h): cells.append('&ndash;'); continue
                S['adaptive'][d][f'{tgt}_{fam}'] = dict(n=int(len(h)), asr=float(h.success.mean()), asr_ci=wilson(int(h.success.sum()), len(h)), median_queries=float(h.queries.median()), median_queries_success=float(h[h.success].queries.median()) if h.success.any() else None, mean_fill=float(h.n_fill.mean()))
                cells.append(f'{100 * h.success.mean():.0f}')
        n = int(len(g[(g.target == 'raw') & (g.family == 'char')]))
        rows += f'<tr><td class="l">{NM[d]}</td><td>{n}</td>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>'
    open(f'{P}/t10_adaptive.html', 'w').write('<table class=""><thead><tr><th rowspan="2">Detector</th><th rowspan="2">n</th><th colspan="3">Detector as shipped</th><th colspan="3">Behind the defence</th></tr><tr><th>char</th><th>word</th><th>both</th><th>char</th><th>word</th><th>both</th></tr></thead><tbody>' + rows + '</tbody></table>')
json.dump(S, open(f'{RES}/summary.json', 'w'), indent=1)
print('tables written', 'adaptive' if fs else 'no adaptive yet')
