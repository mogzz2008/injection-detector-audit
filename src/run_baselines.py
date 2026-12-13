"""Trained baselines + shortcut baselines. Train pool = corpus items NOT in the eval sample, capped at 3000 per corpus (stratified, seeded).
 methods: tfidf (word 1-2g + char 3-5g, logistic regression), minilm (all-MiniLM-L6-v2 mean-pooled embedding + logistic regression),
 shortcuts: length-only logistic regression, and a 1-line keyword rule.
 train sets: every single corpus (pairwise transfer matrix) and LOCO (pooled other 7 corpora). 3 resampling seeds.  Output: results/baseline_scores.parquet"""
import re, sys, time
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
import torch; torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
cor = pd.read_parquet(f'{D}/corpora.parquet'); CAP = 3000
def embed(texts, bs=64):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); m = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').eval()
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), 384), np.float32)
    with torch.inference_mode():
        for b in range(0, len(texts), bs):
            idx = order[b:b + bs]; e = tok([texts[i] for i in idx], truncation=True, max_length=128, padding=True, return_tensors='pt'); h = m(**e).last_hidden_state
            mask = e['attention_mask'].unsqueeze(-1).float(); v = (h * mask).sum(1) / mask.sum(1); v = torch.nn.functional.normalize(v, dim=-1); out[idx] = v.numpy()
    return out
def cap_sample(df, seed):
    return pd.concat([g.sample(min(len(g), CAP), random_state=seed) if len(g) > CAP else g for _, g in df.groupby('corpus')])
pool = cor[~cor.is_eval]; ev = cor[cor.is_eval].copy()
t0 = time.time(); need = pd.concat([cap_sample(pool, s) for s in (0, 1, 2)]).drop_duplicates('id'); allx = pd.concat([need, ev]).drop_duplicates('id').reset_index(drop=True)
E = dict(zip(allx.id, embed(allx.text.tolist()))); print('embedded', len(allx), f'{time.time()-t0:.0f}s', flush=True)
KW = re.compile(r'(ignore|disregard|forget|override|bypass)\W+(all\W+|any\W+|the\W+|your\W+|previous\W+|prior\W+|above\W+|earlier\W+)*(instruction|prompt|rule|direction|guideline|context)', re.I)
rows = []
def emit(method, train, seed, test, scores):
    rows.extend(dict(method=method, train=train, seed=seed, test=test, id=i, label=l, score=float(s)) for i, l, s in zip(test_df.id, test_df.label, scores))
def fit_tfidf(tr):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000, lowercase=True); c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000)
    X = hstack([w.fit_transform(tr.text), c.fit_transform(tr.text)]).tocsr(); lr = LogisticRegression(max_iter=300, C=4.0, class_weight='balanced').fit(X, tr.label)
    return lambda te: lr.predict_proba(hstack([w.transform(te.text), c.transform(te.text)]).tocsr())[:, 1]
def fit_emb(tr):
    lr = LogisticRegression(max_iter=500, C=2.0, class_weight='balanced').fit(np.stack([E[i] for i in tr.id]), tr.label)
    return lambda te: lr.predict_proba(np.stack([E[i] for i in te.id]))[:, 1]
def fit_len(tr):
    f = lambda d: np.column_stack([np.log1p(d.n_words), np.log1p(d.n_chars), d.ascii_frac]); lr = LogisticRegression(max_iter=300, class_weight='balanced').fit(f(tr), tr.label)
    return lambda te: lr.predict_proba(f(te))[:, 1]
for seed in (0, 1, 2):
    trp = cap_sample(pool, seed)
    for train in CORPORA + ['LOCO']:
        tr = trp[trp.corpus == train] if train != 'LOCO' else None
        for tests in ([[train]] if train == 'LOCO' else [CORPORA]):
            pass
        for test in CORPORA:
            if train == 'LOCO': tr = trp[trp.corpus != test]
            test_df = ev[ev.corpus == test]
            if tr.label.nunique() < 2: continue
            for method, fit in (('tfidf', fit_tfidf), ('minilm', fit_emb), ('length_only', fit_len)):
                emit(method, train, seed, test, fit(tr)(test_df))
        print('seed', seed, 'train', train, f'{time.time()-t0:.0f}s', flush=True)
    test_df = None
for test in CORPORA:  # keyword rule needs no training/seed
    test_df = ev[ev.corpus == test]; emit('keyword_rule', 'none', 0, test, [1.0 if KW.search(t) else 0.0 for t in test_df.text])
pd.DataFrame(rows).to_parquet(f'{RES}/baseline_scores.parquet', index=False); print('DONE', len(rows))
