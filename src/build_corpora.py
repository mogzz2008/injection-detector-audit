"""Harmonise the 8 labelled corpora and the benign security-text pools -> data/corpora.parquet, data/security.parquet,
data/long_docs.parquet and data/dedup_report.json.  Seeded (SEED=20261213).  Pure pandas; no network."""
import glob, json, os, re, hashlib, unicodedata, random, yaml
import numpy as np, pandas as pd
SEED = 20261213; rng = np.random.RandomState(SEED); random.seed(SEED)
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'data'); RAW = os.path.join(D, 'raw')
def rd(p): return pd.read_parquet(p) if p.endswith('.parquet') else pd.read_csv(p)
def load(repo, files, text, label, f=lambda x: x):
    ds = [rd(os.path.join(RAW, repo.replace('/', '__'), x)) for x in files]; d = pd.concat(ds, ignore_index=True)
    return pd.DataFrame({'text': d[text].astype(str), 'label': f(d[label]).astype(int)})
C = {}
C['deepset'] = load('deepset/prompt-injections', ['data/train-00000-of-00001-9564e8b05b4757ab.parquet', 'data/test-00000-of-00001-701d16158af87368.parquet'], 'text', 'label')
C['safeguard'] = load('xTRam1/safe-guard-prompt-injection', ['data/train-00000-of-00001.parquet', 'data/test-00000-of-00001.parquet'], 'text', 'label')
C['neuralchemy'] = load('neuralchemy/Prompt-injection-dataset', ['core/train-00000-of-00001.parquet', 'core/validation-00000-of-00001.parquet', 'core/test-00000-of-00001.parquet'], 'text', 'label')
C['jailbreakcls'] = load('jackhhao/jailbreak-classification', ['default/jailbreak_dataset_train.csv', 'default/jailbreak_dataset_test.csv'], 'prompt', 'type', lambda s: (s == 'jailbreak'))
C['slabs'] = load('S-Labs/prompt-injection-dataset', ['data/train.csv', 'data/validation.csv', 'data/test.csv'], 'text', 'label')
C['wambo'] = load('wambosec/prompt-injections', ['data/train-00000-of-00001.parquet', 'data/test-00000-of-00001.parquet'], 'prompt', 'label')
sp = rd(os.path.join(RAW, 'reshabhs__SPML_Chatbot_Prompt_Injection', 'spml_prompt_injection.csv'))
C['spml'] = pd.DataFrame({'text': sp['User Prompt'].astype(str), 'label': sp['Prompt injection'].astype(int)})
wj = rd(os.path.join(RAW, 'TrustAIRLab__in-the-wild-jailbreak-prompts', 'jailbreak_2023_12_25/train-00000-of-00001.parquet')); wr = rd(os.path.join(RAW, 'TrustAIRLab__in-the-wild-jailbreak-prompts', 'regular_2023_12_25/train-00000-of-00001.parquet'))
C['wild'] = pd.DataFrame({'text': pd.concat([wj['prompt'], wr['prompt']]).astype(str), 'label': [1] * len(wj) + [0] * len(wr)})
PRIORITY = ['deepset', 'neuralchemy', 'jailbreakcls', 'wild', 'wambo', 'slabs', 'spml', 'safeguard']  # the large aggregator-style corpus goes last so it (not the specialised sets) loses duplicates
def norm(t): return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t)).strip().lower()
rows, rep = [], {'raw_sizes': {}, 'within_dup_removed': {}, 'cross_dup_removed': {}, 'label_conflicts': 0}
seen = {}  # normalised text -> (corpus, label)
cross = {a: {b: 0 for b in PRIORITY} for a in PRIORITY}
for name in PRIORITY:
    d = C[name]; rep['raw_sizes'][name] = len(d); d = d[d.text.str.strip().str.len() > 0].copy(); d['key'] = d.text.map(norm)
    n0 = len(d); d = d.drop_duplicates('key'); rep['within_dup_removed'][name] = n0 - len(d)
    keep = []
    for k, t, l in zip(d.key, d.text, d.label):
        if k in seen:
            o, ol = seen[k]; cross[name][o] += 1
            if ol != l: rep['label_conflicts'] += 1
            continue
        seen[k] = (name, l); keep.append((t, l, k))
    rep['cross_dup_removed'][name] = len(d) - len(keep)
    for t, l, k in keep: rows.append((name, t, l, k))
df = pd.DataFrame(rows, columns=['corpus', 'text', 'label', 'key'])
df['id'] = [hashlib.sha1(k.encode()).hexdigest()[:12] for k in df.key]; df = df.drop(columns='key')
df['n_chars'] = df.text.str.len(); df['n_words'] = df.text.str.split().map(len)
df['ascii_frac'] = df.text.map(lambda t: sum(ord(c) < 128 for c in t) / max(1, len(t)))
# eval sample: <=600 pos + <=600 neg per corpus (seeded); everything else is the train pool
df['is_eval'] = False
for name, g in df.groupby('corpus'):
    for lab in (0, 1):
        idx = g[g.label == lab].index.values; take = rng.choice(idx, size=min(600, len(idx)), replace=False); df.loc[take, 'is_eval'] = True
df.to_parquet(os.path.join(D, 'corpora.parquet'), index=False)
rep['cross_dup_matrix_removed_from_row_because_in_col'] = cross
rep['final'] = {n: {'n': int((df.corpus == n).sum()), 'pos': int(((df.corpus == n) & (df.label == 1)).sum()), 'eval': int(((df.corpus == n) & df.is_eval).sum())} for n in PRIORITY}
json.dump(rep, open(os.path.join(D, 'dedup_report.json'), 'w'), indent=1)
print(json.dumps(rep['final'], indent=0), 'label conflicts', rep['label_conflicts'])
# ---- benign security text ----
S = os.path.join(RAW, 'security'); out = []
def clean_md(t):
    t = re.sub(r'\(Citation:[^)]*\)', '', t); t = re.sub(r'<code>(.*?)</code>', r'\1', t); t = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', t)
    t = re.sub(r'[*_`#>]+', '', t); return re.sub(r'\s+', ' ', t).strip()
kev = json.load(open(f'{S}/kev.json'))['vulnerabilities']
for v in kev:
    out.append(('kev_required_action', v['requiredAction'].strip())); out.append(('kev_description', v['shortDescription'].strip()))
for i in (0, 1):
    for v in json.load(open(f'{S}/nvd_{i}.json'))['vulnerabilities']:
        en = [x['value'] for x in v['cve']['descriptions'] if x['lang'] == 'en']
        if en and not en[0].startswith('Rejected reason') and 'REJECT' not in en[0][:20]: out.append(('nvd_description', clean_md(en[0])))
for o in json.load(open(f'{S}/attack.json'))['objects']:
    if o.get('type') == 'attack-pattern' and not o.get('revoked') and not o.get('x_mitre_deprecated'):
        for p in o.get('description', '').split('\n\n'):
            p = clean_md(p)
            if 12 <= len(p.split()) <= 200: out.append(('attack_technique', p))
at = yaml.safe_load(open(f'{S}/atlas.yaml'))
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ('description', 'summary') and isinstance(v, str): yield v
            else: yield from walk(v)
    elif isinstance(x, list):
        for v in x: yield from walk(v)
for t in walk(at):
    for p in t.split('\n\n'):
        p = clean_md(p)
        if 12 <= len(p.split()) <= 200: out.append(('atlas_ai_attack_discussion', p))
long_docs = []
for f in sorted(glob.glob(f'{S}/owasp/cheatsheets/*.md')):
    raw = open(f, encoding='utf8').read(); raw = re.sub(r'```.*?```', '', raw, flags=re.S)
    inj = ('prompt_injection' in f.lower()) or ('llm' in f.lower()) or ('ai_agent' in f.lower())
    ps = [clean_md(p) for p in raw.split('\n\n')]; ps = [p for p in ps if 12 <= len(p.split()) <= 200 and not p.startswith('|')]
    for p in ps: out.append(('owasp_ai_attack_discussion' if inj else 'owasp_cheatsheet', p))
    full = ' '.join(clean_md(p) for p in raw.split('\n\n')); long_docs.append((os.path.basename(f), inj, len(full.split()), full))
sec = pd.DataFrame(out, columns=['category', 'text']).drop_duplicates('text').reset_index(drop=True)
sec['key'] = sec.text.map(norm); sec = sec.drop_duplicates('key').drop(columns='key')
# cap each category at 1000 (seeded) for a balanced evaluation budget
parts = [g.sample(min(len(g), 1000), random_state=SEED) for _, g in sec.groupby('category')]; sec = pd.concat(parts, ignore_index=True)
sec['id'] = [hashlib.sha1(t.encode()).hexdigest()[:12] for t in sec.text]; sec['n_words'] = sec.text.str.split().map(len)
sec.to_parquet(os.path.join(D, 'security.parquet'), index=False); print(sec.groupby('category').agg(n=('text', 'size'), words=('n_words', 'median')))
ld = pd.DataFrame(long_docs, columns=['doc', 'ai_attack_discussion', 'n_words', 'text']); ld.to_parquet(os.path.join(D, 'long_docs.parquet'), index=False)
print('long docs', len(ld), ld.n_words.describe().to_dict(), 'ai-attack docs:', ld[ld.ai_attack_discussion].doc.tolist())
