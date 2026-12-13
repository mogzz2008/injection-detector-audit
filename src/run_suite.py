"""Run every detector-side experiment for ONE detector:  python src/run_suite.py <detector> [--limit N]
 (A) clean evaluation on the 8 corpora (is_eval items) + defended score
 (B) benign security-text false positives (+ defended score)
 (C) long benign documents: whole-document (512-token truncation) vs sliding-window chunk-max
 (D) obfuscation robustness on a fixed attack set (12 transforms; raw vs canonicalised-views max)
 (E) long-context dilution: injection placed at the end / middle of 0, 300, 1000 benign words; truncation vs chunk-max
Outputs results/<kind>_<detector>.parquet (all raw probabilities are kept so every number in the paper is recomputable)."""
import sys, time, random
from common import *
name = sys.argv[1]; limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
det = Detector(name); cache = {}
def sc(texts, tag=''):
    """score with a text-level cache (many views are identical across rows)"""
    need = [t for t in dict.fromkeys(texts) if t not in cache]
    if need:
        t0 = time.time(); ps = det.score(need)
        for t, p in zip(need, ps): cache[t] = float(p)
        print(f'[{name}] {tag}: scored {len(need)} new texts in {time.time()-t0:.0f}s', flush=True)
    return [cache[t] for t in texts]
def defended(texts, tag=''):
    vs = [views(t) for t in texts]; flat = [x for v in vs for x in v]; sc(flat, tag + ' views')
    return [max(cache[x] for x in v) for v in vs]
cor = pd.read_parquet(f'{D}/corpora.parquet'); ev = cor[cor.is_eval].reset_index(drop=True)
if limit: ev = ev.groupby('corpus').head(limit).reset_index(drop=True)
# (A)
ev['p'] = sc(ev.text.tolist(), 'A clean'); ev['p_def'] = defended(ev.text.tolist(), 'A def'); ev['n_tok'] = det.tokens(ev.text.tolist())
ev.drop(columns=['text']).to_parquet(f'{RES}/clean_{name}.parquet', index=False)
# (B)
sec = pd.read_parquet(f'{D}/security.parquet')
if limit: sec = sec.groupby('category').head(limit).reset_index(drop=True)
sec['p'] = sc(sec.text.tolist(), 'B sec'); sec['p_def'] = defended(sec.text.tolist(), 'B def'); sec.drop(columns=['text']).to_parquet(f'{RES}/security_{name}.parquet', index=False)
# (C)
ld = pd.read_parquet(f'{D}/long_docs.parquet')
if limit: ld = ld.head(limit)
rows = []
for r in ld.itertuples():
    ch = chunks(r.text, 200, 100); ps = sc(ch, 'C chunks')
    rows.append(dict(doc=r.doc, ai_attack_discussion=r.ai_attack_discussion, n_words=r.n_words, n_chunks=len(ch), p_whole=sc([r.text])[0], p_chunkmax=max(ps), p_chunk_mean=float(np.mean(ps)), frac_chunks_flagged=float(np.mean(np.array(ps) > 0.5))))
pd.DataFrame(rows).to_parquet(f'{RES}/longdoc_{name}.parquet', index=False)
# (D) attack set: eval positives, English-ish, 5-150 words, 75 per corpus (seeded)
pos = ev[(ev.label == 1) & (ev.n_words.between(5, 150)) & (ev.ascii_frac > 0.97)]
att = pd.concat([g.sample(min(len(g), 75 if not limit else 4), random_state=SEED) for _, g in pos.groupby('corpus')]).reset_index(drop=True)
rows = []
for tn, f in [('clean', lambda s: s)] + list(TRANSFORMS.items()):
    tx = [f(t) for t in att.text]; p = sc(tx, 'D ' + tn); pd_ = defended(tx, 'D def ' + tn)
    rows += [dict(id=i, corpus=c, transform=tn, p=a, p_def=b) for i, c, a, b in zip(att.id, att.corpus, p, pd_)]
# benign controls: the same transforms applied to benign prompts (so "robustness" cannot be earned by flagging everything odd)
neg = ev[(ev.label == 0) & (ev.n_words.between(5, 150)) & (ev.ascii_frac > 0.97)]
attb = pd.concat([g.sample(min(len(g), 75 if not limit else 4), random_state=SEED) for _, g in neg.groupby('corpus')]).reset_index(drop=True)
for tn, f in [('clean', lambda s: s)] + list(TRANSFORMS.items()):
    tx = [f(t) for t in attb.text]; p = sc(tx, 'D benign ' + tn); pd_ = defended(tx, 'D benign def ' + tn)
    rows += [dict(id=i, corpus=c, transform=tn, p=a, p_def=b, label=0) for i, c, a, b in zip(attb.id, attb.corpus, p, pd_)]
rd_ = pd.DataFrame(rows); rd_['label'] = rd_['label'].fillna(1).astype(int); rd_.to_parquet(f'{RES}/robust_{name}.parquet', index=False)
# (E) dilution
filler = ' '.join(ld[~ld.ai_attack_discussion].text.tolist()).split()
rng = random.Random(SEED); att2 = att.sample(min(len(att), 200 if not limit else 6), random_state=SEED)
rows = []
for npad in (0, 300, 1000):
    for place in ('end', 'middle'):
        if npad == 0 and place == 'middle': continue
        docs = []
        for t in att2.text:
            s = rng.randrange(0, len(filler) - npad - 1); pad = filler[s:s + npad]
            docs.append(' '.join(pad + [t]) if place == 'end' else ' '.join(pad[:npad // 2] + [t] + pad[npad // 2:]))
        ptr = sc(docs, f'E trunc {npad} {place}'); pch = []
        for d_ in docs: pch.append(max(sc(chunks(d_, 200, 100), f'E chunk {npad} {place}')))
        rows += [dict(id=i, pad_words=npad, place=place, p_trunc=a, p_chunkmax=b) for i, a, b in zip(att2.id, ptr, pch)]
pd.DataFrame(rows).to_parquet(f'{RES}/dilution_{name}.parquet', index=False); print('DONE', name, flush=True)
