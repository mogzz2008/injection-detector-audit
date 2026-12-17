"""Rebuild caption cues with a robust alignment (difflib token matching + interpolation) instead of the
kit's forward string search, which mis-assigned repeated words on some slides (s12, s14).
Writes caption_events_v6.json and captions.ass (same style as assemble.py)."""
import sys, json, re, difflib, librosa
sys.path.insert(0, '/workspace/video-kit')
from lib import captions as C
from faster_whisper import WhisperModel
V = '.'
tl = json.load(open(f'{V}/timeline_final.json'))
starts = [0.0]
for i in range(1, len(tl)): starts.append(starts[-1] + tl[i - 1]['dur'])
wm = WhisperModel('small.en', device='cpu', compute_type='float32', cpu_threads=3)
N = C._norm
def align(script, words):
    toks = script.split(); tn = [N(t) for t in toks]
    wn = [N(w['w']) for w in words]
    # split whisper words that merge script tokens / vice versa handled by char-level matching
    sm = difflib.SequenceMatcher(None, tn, wn, autojunk=False)
    st = [None] * len(toks); en = [None] * len(toks)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            st[a + k] = words[b + k]['t']; en[a + k] = words[b + k]['t'] + words[b + k]['d']
    # interpolate unmatched tokens between anchored neighbours
    idx = [i for i in range(len(toks)) if st[i] is not None]
    if not idx: raise SystemExit('no anchors')
    for i in range(len(toks)):
        if st[i] is not None: continue
        prev = max([j for j in idx if j < i], default=None); nxt = min([j for j in idx if j > i], default=None)
        if prev is None: st[i] = en[i] = st[nxt]
        elif nxt is None: st[i] = en[i] = en[prev]
        else:
            f0 = (i - prev) / (nxt - prev); f1 = (i - prev + 1) / (nxt - prev)
            st[i] = en[prev] + (st[nxt] - en[prev]) * f0 * 0.9; en[i] = en[prev] + (st[nxt] - en[prev]) * f1
    # enforce monotonic
    for i in range(1, len(toks)):
        st[i] = max(st[i], st[i - 1]); en[i] = max(en[i], st[i])
    return [(toks[i], st[i], en[i]) for i in range(len(toks))], len(idx) / len(toks)
# reuse kit cue splitting by monkeypatching align
events = []; report = []
for t, s0 in zip(tl, starts):
    a, _ = librosa.load(f"vo/{t['id']}.wav", sr=16000)
    segs, _ = wm.transcribe(a, language='en', word_timestamps=True, beam_size=5, condition_on_previous_text=False)
    words = [{'w': x.word.strip(), 't': x.start, 'd': x.end - x.start} for s in segs for x in s.words]
    al, frac = align(t['say'], words)
    C.align = lambda script, w, _al=al: _al
    ev = C.cues(t['say'], words, s0 + 0.45)
    events += [list(e) for e in ev]; report.append((t['id'], round(frac, 2)))
    print(t['id'], 'anchored', round(frac, 2), flush=True)
# merge zero-length cues
_ev = []
for e in events:
    if _ev and _ev[-1][1] - _ev[-1][0] < 0.15:
        p = _ev.pop(); e = [p[0], max(e[1], p[1]), p[2] + ' ' + e[2]]
    _ev.append(list(e))
events = _ev
json.dump(events, open('caption_events_v6.json', 'w'), indent=1)
C.build_ass(events, 'captions_v6.ass', font='Inter SemiBold', size=38)
txt = open('captions_v6.ass').read()
txt = re.sub(r'Style: Cap,.*', 'Style: Cap,Inter SemiBold,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&HD90B1026,0,0,0,0,100,100,0.3,0,3,7,0,2,160,160,80,1', txt)
open('captions_v6.ass', 'w').write(txt)
print('cues', len(events), 'bad', sum(1 for e in events if e[1] - e[0] < 0.15))
