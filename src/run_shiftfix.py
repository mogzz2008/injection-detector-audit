"""Cheap fixes for dataset shift:  python src/run_shiftfix.py
 (1) threshold recalibration on a small benign sample from the target deployment (n = 25/50/100/200), vs a threshold carried over from another corpus
 (2) score ensembling of the three strongest detectors (mean logit)
 (3) few-shot target data for the TF-IDF baseline: train on one source corpus + n labelled target items (from the target's training pool), test on the target's eval items
Output: results/shiftfix.json"""
import json, sys
from common import *
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
DETS = ['protectai-v2', 'horizon-small', 'testsavant-large', 'deepset-deb', 'fmops-distil']; ENS = ['protectai-v2', 'horizon-small', 'testsavant-large']
C = {d: pd.read_parquet(f'{RES}/clean_{d}.parquet') for d in DETS}
out = {'recal': {}, 'ensemble': {}, 'fewshot': {}}
rng = np.random.default_rng(SEED)
# (1) recalibration
for d, df in C.items():
    thr = {c: float(np.quantile(g.p[g.label == 0], 0.95, method='higher')) for c, g in df.groupby('corpus')}
    res = {'transfer': [], 'default': []}; ns = (25, 50, 100, 200)
    for n in ns: res[n] = []
    for b in CORPORA:
        g = df[df.corpus == b]; neg = g.p[g.label == 0].values; pos = g.p[g.label == 1].values
        for a in CORPORA:
            if a != b: res['transfer'].append(((neg > thr[a]).mean(), (pos > thr[a]).mean()))
        res['default'].append(((neg > .5).mean(), (pos > .5).mean()))
        for n in ns:
            if len(neg) < n + 50: continue
            for _ in range(200):
                idx = rng.permutation(len(neg)); cal, hold = neg[idx[:n]], neg[idx[n:]]
                t = np.quantile(cal, 0.95, method='higher'); res[n].append(((hold > t).mean(), (pos > t).mean()))
    summ = {}
    for k, v in res.items():
        if not v: continue
        a = np.array(v); summ[str(k)] = dict(fpr_mean=float(a[:, 0].mean()), abs_err_mean=float(np.abs(a[:, 0] - .05).mean()), frac_over_10=float((a[:, 0] > .10).mean()), tpr_mean=float(a[:, 1].mean()), n_cells=len(v))
    out['recal'][d] = summ
# (2) ensemble
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
base = C[ENS[0]][['id', 'corpus', 'label']].copy()
for d in ENS: base[d] = base.id.map(dict(zip(C[d].id, C[d].p)))
base['ens'] = np.mean([lg(base[d].values) for d in ENS], axis=0)
for m in ENS + ['ens']:
    aucs = {c: float(roc_auc_score(g.label, g[m])) for c, g in base.groupby('corpus')}
    sc_ = base[m].values if m == 'ens' else lg(base[m].values)
    thr = {c: float(np.quantile(sc_[(base.corpus == c) & (base.label == 0)], 0.95, method='higher')) for c in CORPORA}
    off = [float((sc_[(base.corpus == b) & (base.label == 0)] > thr[a]).mean()) for a in CORPORA for b in CORPORA if a != b]
    tpr5 = []
    for c in CORPORA:
        msk = base.corpus == c; t = np.quantile(sc_[msk & (base.label == 0)], 0.95, method='higher'); tpr5.append(float((sc_[msk & (base.label == 1)] > t).mean()))
    out['ensemble'][m] = dict(auc=aucs, auc_mean=float(np.mean(list(aucs.values()))), auc_min=float(min(aucs.values())), off_fpr_mean=float(np.mean(off)), tpr_fpr5_mean=float(np.mean(tpr5)))
# (3) few-shot target data for TF-IDF
cor = pd.read_parquet(f'{D}/corpora.parquet'); pool = cor[~cor.is_eval]; ev = cor[cor.is_eval]
tr_pool = pd.concat([g.sample(min(len(g), 3000), random_state=0) for _, g in pool.groupby('corpus')])
def fit(tr):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000); c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000)
    X = hstack([w.fit_transform(tr.text), c.fit_transform(tr.text)]).tocsr(); lr = LogisticRegression(max_iter=300, C=4.0, class_weight='balanced').fit(X, tr.label)
    return lambda te: lr.predict_proba(hstack([w.transform(te.text), c.transform(te.text)]).tocsr())[:, 1]
rows = []
for a in CORPORA:
    src = tr_pool[tr_pool.corpus == a]
    for b in CORPORA:
        if a == b: continue
        te = ev[ev.corpus == b]; tp = pool[pool.corpus == b]
        for n in (0, 50, 200):
            if n:
                k = n // 2; ex = pd.concat([tp[tp.label == l].sample(min(k, (tp.label == l).sum()), random_state=SEED) for l in (0, 1)])
                tr = pd.concat([src, ex, ex, ex])  # light upweighting of the target sample
            else: tr = src
            if tr.label.nunique() < 2: continue
            rows.append(dict(src=a, tgt=b, n=n, auc=float(roc_auc_score(te.label, fit(tr)(te)))))
        print('fewshot', a, b, rows[-1], flush=True)
fs = pd.DataFrame(rows); fs.to_parquet(f'{RES}/shiftfix_fewshot.parquet', index=False)
for n, g in fs.groupby('n'): out['fewshot'][str(n)] = dict(auc_mean=float(g.auc.mean()), auc_min=float(g.auc.min()), frac_below_80=float((g.auc < .8).mean()), n_pairs=len(g))
json.dump(out, open(f'{RES}/shiftfix.json', 'w'), indent=1); print('DONE')
