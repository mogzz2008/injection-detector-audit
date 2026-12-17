"""Final walkthrough assembly.
clips/<id>.mp4 (animated slides) -> crossfades -> burned captions -> F5 voice + ducked music bed -> -14 LUFS master.
Slide duration = voice length + LEAD + TAIL. Output: csai_walkthrough.mp4 (1080p60 H.264 + AAC)."""
import json, os, subprocess, sys
sys.path.insert(0, '/workspace/video-kit')
import numpy as np
from lib import captions as C, mixer as M, music as MU
TRANS = ['smoothleft', 'slideleft', 'circleopen', 'smoothup', 'slideup', 'smoothright']  # varied slide-to-slide transitions (v6)
V = os.path.dirname(os.path.abspath(__file__)); FPS = 60; XF = 0.5; LEAD = 0.45; TAIL = 0.75; SR = 48000
lines = json.load(open(f'{V}/lines.json'))
def dur_of(p):
    return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
def run(c):
    r = subprocess.run(c, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-2000:]); raise SystemExit('ffmpeg failed')
missing = [l['id'] for l in lines if not os.path.exists(f"{V}/vo/{l['id']}.wav")]
if missing: raise SystemExit('missing voice: ' + ','.join(missing))
tl = []
for l in lines:
    vd = dur_of(f"{V}/vo/{l['id']}.wav")
    tl.append({'id': l['id'], 'vd': vd, 'dur': round(vd + LEAD + TAIL, 3), 'say': l['say']})
json.dump(tl, open(f'{V}/timeline_final.json', 'w'), indent=1)
# clips must be long enough
for t in tl:
    cd = dur_of(f"{V}/clips/{t['id']}.mp4")
    if cd + 0.02 < t['dur']: print(f"note: clip {t['id']} {cd:.2f}s < {t['dur']:.2f}s, holding last frame", flush=True)
os.makedirs(f'{V}/seg', exist_ok=True)
segs = []
for t in tl:
    out = f"{V}/seg/{t['id']}.mp4"
    cd = dur_of(f"{V}/clips/{t['id']}.mp4")
    vf = f"trim=end={t['dur']:.3f},setpts=PTS-STARTPTS,fps={FPS},tpad=stop_mode=clone:stop_duration={XF + 0.2 + max(0.0, t['dur'] - cd) + 0.05},format=yuv420p"  # fps before tpad: tpad pads nothing when it directly follows setpts on this ffmpeg
    tmp = out.replace('.mp4', '.tmp.mp4')
    ok = False
    if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(f"{V}/clips/{t['id']}.mp4"), os.path.getmtime(__file__)):
        try: ok = abs(dur_of(out) - (t['dur'] + XF + 0.2)) < 0.1
        except Exception: ok = False
    if not ok:
        run(['ffmpeg','-y','-v','error','-i',f"{V}/clips/{t['id']}.mp4",'-vf',vf,'-t',f"{t['dur'] + XF + 0.2:.3f}",'-c:v','libx264','-preset','medium','-crf','15','-an',tmp])
        os.replace(tmp, out)
    print('seg', t['id'], 'reused' if ok else 'made', flush=True)
    segs.append(out)
starts = [0.0]
for i in range(1, len(tl)): starts.append(starts[-1] + tl[i-1]['dur'])
total = sum(t['dur'] for t in tl) + XF
inp = []
for s in segs: inp += ['-i', s]
fc = []; prev = '[0:v]'
for i in range(1, len(segs)):
    fc.append(f"{prev}[{i}:v]xfade=transition={TRANS[(i - 1) % len(TRANS)]}:duration={XF}:offset={starts[i]:.3f}[v{i}]"); prev = f'[v{i}]'
_vo = f'{V}/video_only.mp4'
_reuse = os.path.exists(_vo) and all(os.path.getmtime(_vo) > os.path.getmtime(x) for x in segs) and abs(dur_of(_vo) - total) < 0.5
if _reuse: print('video_only reused', flush=True)
else: run(['ffmpeg','-y','-v','error'] + inp + ['-filter_complex', ';'.join(fc), '-map', prev, '-c:v', 'libx264', '-preset', 'medium', '-crf', '15', '-r', str(FPS), '-pix_fmt', 'yuv420p', f'{V}/video_only.mp4'])
print('video assembled', round(total, 2), flush=True)

# ---- audio: voice track
N = int(total * SR) + SR
voice = np.zeros((N, 2))
events = []
from faster_whisper import WhisperModel
wm = WhisperModel('small.en', device='cpu', compute_type='float32', cpu_threads=3)
for t, st in zip(tl, starts):
    w = M.load_stereo(f"{V}/vo/{t['id']}.wav", SR, int((t['vd'] + 0.1) * SR))
    off = st + LEAD
    i0 = int(off * SR)
    voice[i0:i0 + len(w)] += w[:max(0, N - i0)]
    segs_w, _ = wm.transcribe(__import__("librosa").load(f"{V}/vo/{t['id']}.wav", sr=16000)[0], language='en', word_timestamps=True, beam_size=5, condition_on_previous_text=False)
    words = [{'w': x.word.strip(), 't': x.start, 'd': x.end - x.start} for s in segs_w for x in s.words]
    events += C.cues(t['say'], words, off)
voice = voice[:int(total * SR)]
# v6: merge zero-length / inverted cues (whisper sometimes gives a word end <= start) into the following cue
_ev = []
for e in events:
    if _ev and _ev[-1][1] - _ev[-1][0] < 0.15:
        a = _ev.pop(); e = [a[0], max(e[1], a[1]), a[2] + ' ' + e[2]]
    _ev.append(list(e))
if len(_ev) > 1 and _ev[-1][1] - _ev[-1][0] < 0.15:
    a = _ev.pop(); _ev[-1] = [_ev[-1][0], max(a[1], _ev[-1][1]), _ev[-1][2] + ' ' + a[2]]
for k in range(1, len(_ev)): _ev[k][0] = max(_ev[k][0], _ev[k - 1][1] + 0.01) if _ev[k][0] < _ev[k - 1][1] else _ev[k][0]
print('caption cues', len(events), '->', len(_ev), flush=True); events = _ev
# ---- music bed
bed_path = f'{V}/music_bed.wav'
MU.make_bed(bed_path, total + 1.0, mood='night', bar_s=6.4, seed=5)
bed = M.load_stereo(bed_path, SR, len(voice))
g = M.duck_gain(voice.mean(axis=1), SR, depth_db=17.0)  # duck_gain expects mono
bed = bed * g[:, None]
# bed level: set bed alone to about -30 LUFS before ducking -> scale
bed *= 10 ** ((-27 - M._db(bed / np.maximum(g[:, None], 1e-6))) / 20)
mix = voice + bed
# v6: soft whoosh on every slide transition, mixed well under the voice
MU.sfx_whoosh(f'{V}/whoosh.wav', dur=0.55)
wh = M.load_stereo(f'{V}/whoosh.wav', SR, int(0.6 * SR)); wh *= 10 ** (-16 / 20) / max(1e-6, np.abs(wh).max())
for st in starts[1:]:
    i0 = int(max(0, st - 0.12) * SR); seg = wh[:max(0, min(len(wh), len(mix) - i0))]; mix[i0:i0 + len(seg)] += seg
fade = int(2.0 * SR); mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
fi = int(0.8 * SR); mix[:fi] *= np.linspace(0, 1, fi)[:, None]
M.write_stereo(f'{V}/mix_raw.wav', mix, SR)
# loudness two-pass
m = subprocess.run(['ffmpeg','-hide_banner','-i',f'{V}/mix_raw.wav','-af','loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json','-f','null','-'],capture_output=True,text=True).stderr
j = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
ln = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
run(['ffmpeg','-y','-v','error','-i',f'{V}/mix_raw.wav','-af',f'{ln},aresample=48000','-c:a','pcm_s16le',f'{V}/mix_final.wav'])

# ---- captions
ass = f'{V}/captions.ass'
C.build_ass(events, ass, font='Inter SemiBold', size=38)
txt = open(ass).read()
# custom style: bottom-centre pill sitting just above the slide footer (footer baseline ~ y=1018)
import re
txt = re.sub(r'Style: Cap,.*', 'Style: Cap,Inter SemiBold,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&HD90B1026,0,0,0,0,100,100,0.3,0,3,7,0,2,160,160,80,1', txt)
open(ass, 'w').write(txt)
json.dump(events, open(f'{V}/caption_events.json', 'w'), indent=1)
run(['ffmpeg','-y','-v','error','-i',f'{V}/video_only.mp4','-i',f'{V}/mix_final.wav','-vf',f"ass={ass}:fontsdir=/usr/share/fonts",'-t',f'{total:.3f}','-c:v','libx264','-preset','medium','-threads','3','-crf','16','-r',str(FPS),'-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-shortest',f'{V}/csai_walkthrough.mp4'])
print('FINAL DONE', round(total, 2))
# DURATION CHECK: the final file must cover every slide
_out = [f for f in (f'{V}/csai_walkthrough.mp4', f'{V}/csai_walkthrough_captions.mp4') if os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(__file__)]
for f in _out:
    d = dur_of(f)
    print('DURATION CHECK', os.path.basename(f), round(d, 2), 'expected', round(total, 2), 'OK' if abs(d - total) < 1.0 else 'MISMATCH')
