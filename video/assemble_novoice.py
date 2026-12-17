"""Fallback assembly when F5 narration is unavailable: animated slides + burned captions (script text, timed proportionally) + music bed, -14 LUFS.
Slide durations come from timeline.json (estimated from word counts). Output: csai_walkthrough_captions.mp4"""
import json, os, subprocess, sys, re
sys.path.insert(0, '/workspace/video-kit')
import numpy as np
from lib import captions as C, mixer as M, music as MU
V = os.path.dirname(os.path.abspath(__file__)); FPS = 60; XF = 0.5; SR = 48000
tl = json.load(open(f'{V}/timeline.json')); lines = {l['id']: l['say'] for l in json.load(open(f'{V}/lines.json'))}
def dur_of(p):
    return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
def run(c):
    r = subprocess.run(c, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-2000:]); raise SystemExit('ffmpeg failed')
os.makedirs(f'{V}/seg', exist_ok=True)
segs = []
for t in tl:
    out = f"{V}/seg/nv_{t['id']}.mp4"
    run(['ffmpeg','-y','-v','error','-i',f"{V}/clips/{t['id']}.mp4",'-t',f"{t['dur']:.3f}",'-vf',f"tpad=stop_mode=clone:stop_duration={XF + 0.2},fps={FPS},format=yuv420p",'-c:v','libx264','-preset','medium','-crf','15','-an',out])
    segs.append(out)
starts = [0.0]
for i in range(1, len(tl)): starts.append(starts[-1] + tl[i-1]['dur'])
total = sum(t['dur'] for t in tl) + XF
inp = []
for s in segs: inp += ['-i', s]
fc = []; prev = '[0:v]'
for i in range(1, len(segs)):
    fc.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={starts[i]:.3f}[v{i}]"); prev = f'[v{i}]'
run(['ffmpeg','-y','-v','error'] + inp + ['-filter_complex', ';'.join(fc), '-map', prev, '-c:v', 'libx264', '-preset', 'medium', '-crf', '15', '-r', str(FPS), '-pix_fmt', 'yuv420p', f'{V}/video_only_nv.mp4'])
print('video assembled', round(total, 2), flush=True)
events = []
for t, st in zip(tl, starts):
    events += C.plain_cues(lines[t['id']], st + 0.4, st + t['dur'] - 0.3)
bed_path = f'{V}/music_bed_nv.wav'
MU.make_bed(bed_path, total + 1.0, mood='night', bar_s=6.4, seed=5)
bed = M.load_stereo(bed_path, SR, int(total * SR))
bed *= 10 ** ((-20 - M._db(bed)) / 20)
fi = int(1.2 * SR); bed[:fi] *= np.linspace(0, 1, fi)[:, None]
fo = int(3.0 * SR); bed[-fo:] *= np.linspace(1, 0, fo)[:, None]
M.write_stereo(f'{V}/mix_nv_raw.wav', bed, SR)
m = subprocess.run(['ffmpeg','-hide_banner','-i',f'{V}/mix_nv_raw.wav','-af','loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json','-f','null','-'],capture_output=True,text=True).stderr
j = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
ln = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
run(['ffmpeg','-y','-v','error','-i',f'{V}/mix_nv_raw.wav','-af',f'{ln},aresample=48000','-c:a','pcm_s16le',f'{V}/mix_nv.wav'])
ass = f'{V}/captions_nv.ass'
C.build_ass(events, ass, font='Inter SemiBold', size=32)
txt = open(ass).read()
txt = re.sub(r'Style: Cap,.*', 'Style: Cap,Inter SemiBold,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&HD90B1026,0,0,0,0,100,100,0.3,0,3,7,0,2,160,160,80,1', txt)
open(ass, 'w').write(txt)
json.dump(events, open(f'{V}/caption_events_nv.json', 'w'), indent=1)
run(['ffmpeg','-y','-v','error','-i',f'{V}/video_only_nv.mp4','-i',f'{V}/mix_nv.wav','-vf',f"ass={ass}:fontsdir=/usr/share/fonts",'-t',f'{total:.3f}','-c:v','libx264','-preset','slow','-crf','16','-r',str(FPS),'-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-shortest',f'{V}/csai_walkthrough_captions.mp4'])
print('FALLBACK DONE', round(total, 2))
