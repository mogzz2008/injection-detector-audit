"""Low-memory replacement for assemble.py's single 15-input xfade: join segments pairwise/sequentially
(2 inputs at a time) with the same varied transitions and offsets. Output video_only.mp4."""
import json, os, subprocess
V = os.path.dirname(os.path.abspath(__file__)); FPS = 60; XF = 0.5
TRANS = ['smoothleft', 'slideleft', 'circleopen', 'smoothup', 'slideup', 'smoothright']
tl = json.load(open(f'{V}/timeline_final.json'))
ids = [t['id'] for t in tl]
starts = [0.0]
for i in range(1, len(tl)): starts.append(starts[-1] + tl[i - 1]['dur'])
total = sum(t['dur'] for t in tl) + XF
def dur(p): return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
os.makedirs(f'{V}/join', exist_ok=True)
cur = f"{V}/seg/{ids[0]}.mp4"; cur_len = dur(cur)
for i in range(1, len(ids)):
    nxt = f"{V}/seg/{ids[i]}.mp4"; out = f"{V}/join/j{i:02d}.mp4"
    off = starts[i]
    # keep the accumulated length consistent: trim accumulator to its expected end (start of this segment + XF + 0.2 pad)
    fc = f"[0:v]setpts=PTS-STARTPTS,fps={FPS}[a];[1:v]setpts=PTS-STARTPTS,fps={FPS}[b];[a][b]xfade=transition={TRANS[(i-1) % len(TRANS)]}:duration={XF}:offset={off:.3f},format=yuv420p[v]"
    tmp = out.replace('.mp4', '.tmp.mp4')
    for attempt in range(4):
        r = subprocess.run(['ffmpeg','-y','-v','error','-i',cur,'-i',nxt,'-filter_complex',fc,'-map','[v]','-c:v','libx264','-preset','medium','-threads','3','-crf','15','-r',str(FPS),'-pix_fmt','yuv420p',tmp])
        if r.returncode == 0: break
    else: raise SystemExit(f'join failed at {ids[i]}')
    os.replace(tmp, out); cur = out
    print('joined', ids[i], f'{dur(out):.2f}s', 'expected', round(starts[i] + tl[i]['dur'] + XF + 0.2, 2), flush=True)
subprocess.run(['cp', cur, f'{V}/video_only.mp4'], check=True)
print('JOIN DONE', round(total, 3), 'video_only', dur(f'{V}/video_only.mp4'))
