"""Build per-slide animated clips from reveal-state PNGs (states/<id>_k*.png).
Reveals: state k-1 -> k crossfaded (0.5 s) at scheduled times spread over the first part of the narration.
Motion: slow continuous push-in (1.00 -> 1.035) over the slide. Output clips/<id>.mp4 1920x1080 60 fps."""
import json, os, glob, subprocess, sys
V = os.path.dirname(os.path.abspath(__file__)); FPS = 60; XF = 0.5
tl = {t['id']: t for t in json.load(open(f'{V}/timeline.json'))}
os.makedirs(f'{V}/clips', exist_ok=True)
def dur_of(p):
    return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
only = sys.argv[1:]
for sid, t in tl.items():
    if only and sid not in only: continue
    out = f'{V}/clips/{sid}.mp4'
    tmp = f'{V}/clips/{sid}.tmp.mp4'
    wav = f'{V}/vo/{sid}.wav'
    D = (dur_of(wav) + 1.3) if os.path.exists(wav) else t['dur']
    sts = sorted(glob.glob(f'{V}/states/{sid}_k*.png'))
    n = len(sts) - 1  # number of reveals
    # reveal start times
    if n > 0:
        span = min(max(D * 0.45, 0.6), 1.3 * max(1, n - 1) + 0.4)
        starts = [0.2 + (span * k / max(1, n - 1) if n > 1 else 0) for k in range(n)]
    else:
        starts = []
    # boundaries between segments: segment j (state j) runs until starts[j] ...
    inp = []
    for s in sts: inp += ['-loop', '1', '-framerate', str(FPS), '-t', f'{D + 1.0:.3f}', '-i', s]
    fc = []
    for j in range(len(sts)):
        fc.append(f'[{j}:v]scale=1920:1080,setsar=1,fps={FPS},format=yuv420p[s{j}]')
    prev = '[s0]'
    for j in range(1, len(sts)):
        fc.append(f'{prev}[s{j}]xfade=transition=fade:duration={XF}:offset={starts[j-1]:.3f}[x{j}]'); prev = f'[x{j}]'
    # push-in
    N = int(round(D * FPS))
    fc.append(f"{prev}scale=3840:2160:flags=lanczos,zoompan=z='1+0.035*on/{N}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1920x1080:fps={FPS},trim=end_frame={N},setpts=PTS-STARTPTS,format=yuv420p[v]")
    cmd = ['ffmpeg','-y','-v','error'] + inp + ['-filter_complex', ';'.join(fc), '-map', '[v]', '-r', str(FPS), '-c:v', 'libx264', '-preset', 'medium', '-threads', '3', '-crf', '15', '-pix_fmt', 'yuv420p', tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    print('clip', sid, f'{D:.2f}s', 'reveals', n, flush=True)
print('CLIPS DONE')
