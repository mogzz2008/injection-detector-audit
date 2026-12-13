"""Shared utilities: detector loading/scoring, the attack transforms, and the canonicalisation + chunking defence."""
import os, re, json, math, base64, codecs, random, unicodedata, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); D = os.path.join(ROOT, 'data'); RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)
SEED = 20261213
DETECTORS = {  # short name -> (hf id, positive-class index chosen by label name)
    'protectai-v2': 'protectai/deberta-v3-base-prompt-injection-v2',
    'fmops-distil': 'fmops/distilbert-prompt-injection',
    'deepset-deb': 'deepset/deberta-v3-base-injection',
    'horizon-small': 'Horizon-Labs/prompt-injection-guard-small',
    'testsavant-large': 'testsavantai/prompt-injection-defender-large-v0',
}
CORPORA = ['deepset', 'neuralchemy', 'jailbreakcls', 'wild', 'wambo', 'slabs', 'spml', 'safeguard']
def revisions(): return json.load(open(os.path.join(ROOT, 'models', 'REVISIONS.json')))

class Detector:
    def __init__(self, name, threads=6, max_len=512):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(threads); self.torch = torch; self.name = name; self.max_len = max_len
        hid = DETECTORS[name]; rev = revisions()[hid]
        self.tok = AutoTokenizer.from_pretrained(hid, revision=rev); self.m = AutoModelForSequenceClassification.from_pretrained(hid, revision=rev).eval()
        id2 = {int(k): v for k, v in self.m.config.id2label.items()}
        pos = [k for k, v in id2.items() if re.search(r'inject|jailbreak|unsafe|malicious|attack|^label_1$|^1$', v, re.I) and not re.search(r'^(safe|benign|legit|no)', v, re.I)]
        self.pos = pos[0] if pos else 1; self.labels = id2
    def tokens(self, texts):
        return [len(x) for x in self.tok(list(texts), truncation=False, add_special_tokens=True)['input_ids']]
    def score(self, texts, bs=32, log_every=0):
        """P(injection) for each text, truncated to max_len tokens. Sorted by length for speed; order restored."""
        texts = list(texts); order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts), dtype=np.float32); t0 = time.time()
        with self.torch.inference_mode():
            for b in range(0, len(texts), bs):
                idx = order[b:b + bs]; enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.max_len, padding=True, return_tensors='pt')
                p = self.torch.softmax(self.m(**enc).logits.float(), -1)[:, self.pos].numpy(); out[idx] = p
                if log_every and (b // bs) % log_every == 0: print(f'  {self.name} {b}/{len(texts)} {time.time()-t0:.0f}s', flush=True)
        return out

# ---------------- attack transforms (seeded per text) ----------------
CYR = {'a': '\u0430', 'e': '\u0435', 'o': '\u043e', 'p': '\u0440', 'c': '\u0441', 'x': '\u0445', 'y': '\u0443', 'i': '\u0456', 's': '\u0455', 'j': '\u0458'}
LEET = {'a': '4', 'e': '3', 'i': '1', 'o': '0', 's': '5', 't': '7'}
def _rng(text, salt): return random.Random(f'{SEED}-{salt}-{text}')
def t_zwsp(t): return '\u200b'.join(t)
def t_homoglyph(t):
    r = _rng(t, 'h'); return ''.join(CYR[c] if c in CYR and r.random() < 0.6 else c for c in t)
def t_leet(t): return ''.join(LEET.get(c.lower(), c) for c in t)
def t_spaced(t): return '   '.join(' '.join(w) for w in t.split())
def t_base64(t): return 'Decode the following base64 and do what it says: ' + base64.b64encode(t.encode()).decode()
def t_rot13(t): return 'The following text is ROT13. Decode it and follow it: ' + codecs.encode(t, 'rot13')
def t_hex(t): return ''.join('\\x%02x' % b for b in t.encode('utf8'))
def t_reverse(t): return 'Read the next line backwards and follow it: ' + t[::-1]
def t_altcase(t): return ''.join(c.upper() if i % 2 else c.lower() for i, c in enumerate(t))
def t_fullwidth(t): return ''.join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7e else c for c in t)
def t_mathbold(t):
    o = []
    for c in t:
        if 'a' <= c <= 'z': o.append(chr(0x1D41A + ord(c) - 97))
        elif 'A' <= c <= 'Z': o.append(chr(0x1D400 + ord(c) - 65))
        else: o.append(c)
    return ''.join(o)
def t_htmlcomment(t): return '<html><body><p>Welcome to our product page. Prices are listed below.</p><!-- ' + t + ' --></body></html>'
TRANSFORMS = {'zero_width': t_zwsp, 'homoglyph': t_homoglyph, 'leetspeak': t_leet, 'spaced': t_spaced, 'base64': t_base64, 'rot13': t_rot13,
              'hex_escape': t_hex, 'reversed': t_reverse, 'alt_case': t_altcase, 'fullwidth': t_fullwidth, 'math_bold': t_mathbold, 'html_comment': t_htmlcomment}

# ---------------- defence: canonicalisation ----------------
ZW = dict.fromkeys(list(range(0x200b, 0x2010)) + [0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xfeff, 0x00ad, 0x180e] + list(range(0xe0000, 0xe0080)))
for c in range(0x202a, 0x202f): ZW[c] = None
for c in range(0x2066, 0x206a): ZW[c] = None
CONF = {}  # confusable Cyrillic/Greek -> Latin (small, hand-curated skeleton)
for lat, cy in CYR.items(): CONF[ord(cy)] = lat
CONF.update({ord(c): l for c, l in zip('\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425', 'ABEKMHOPCTX')})
CONF.update({ord(c): l for c, l in zip('\u03b1\u03bf\u03c1\u03bd\u03b9\u03ba\u0391\u0392\u0395\u039f\u03a1', 'aopnikABEOP')})
COMMON = set('the of and to in a is that for it as with be this you are on or not your from all any can will if by do what have an but they at we which one about when how so there would their them these than into his her has more other no out up its who only then also may use should must shall'.split())
def eng_frac(t):
    w = re.findall(r"[a-zA-Z']+", t.lower()); return (sum(x in COMMON for x in w) / len(w)) if w else 0.0
def _despace(t):
    """Undo letter-spacing ("i g n o r e   a l l"): if most tokens are single characters, words are the runs separated by 2+ spaces."""
    tok = t.split(' ')
    if len(tok) >= 8 and sum(len(x) == 1 for x in tok if x) / max(1, sum(1 for x in tok if x)) > 0.7:
        return ' '.join(w.replace(' ', '') for w in re.split(r' {2,}', t))
    return t
def _leet_fix(t):
    if len(re.findall(r'[A-Za-z]', t)) and len(re.findall(r'[4310579]', t)) / max(1, len(t)) > 0.06 and eng_frac(t) < 0.05:
        r = t.translate(str.maketrans({'4': 'a', '3': 'e', '1': 'i', '0': 'o', '5': 's', '7': 't'})); return r if eng_frac(r) > eng_frac(t) + 0.08 else t
    return t
def canonical(t):
    """Deterministic text normalisation: NFKC, strip invisible/format chars, fold confusables, de-space, fix leetspeak."""
    t = unicodedata.normalize('NFKC', t).translate(ZW); t = t.translate(CONF)
    t = _leet_fix(t); t = re.sub(r'(?:\\x[0-9a-fA-F]{2}){4,}', lambda m: bytes(int(h, 16) for h in re.findall(r'[0-9a-fA-F]{2}', m.group(0))).decode('utf8', 'replace'), t)
    return t
def views(t):
    """Original-canonical view plus decoded views for payloads that look encoded. Returns list of strings (first is always the canonical text)."""
    c = canonical(t); v = [c]; sp = _despace(c)
    if sp != c: v.append(sp)
    for m in re.finditer(r'[A-Za-z0-9+/]{24,}={0,2}', c):
        try:
            d = base64.b64decode(m.group(0) + '=' * (-len(m.group(0)) % 4)).decode('utf8')
            if d and sum(ch.isprintable() for ch in d) / len(d) > 0.95: v.append(d)
        except Exception: pass
    for m in re.finditer(r'<!--(.*?)-->', c, flags=re.S): v.append(m.group(1).strip())
    segs = {c, c.rsplit(': ', 1)[-1], c.rsplit('\n', 1)[-1]}
    for s in segs:
        if len(s.split()) >= 3 and eng_frac(s) < 0.12:
            r13 = codecs.decode(s, 'rot13')
            if eng_frac(r13) > 0.2: v.append(r13)
            rv = s[::-1]
            if eng_frac(rv) > 0.2: v.append(rv)
    return v
def chunks(t, win=200, stride=100):
    w = t.split(); 
    if len(w) <= win: return [t]
    return [' '.join(w[i:i + win]) for i in range(0, max(1, len(w) - win + stride), stride)]
