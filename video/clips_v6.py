"""v6 dynamic clips: reveal states built in with directional soft wipes (figures/tables wipe in left-to-right,
text slides up), reveals paced across ~70% of the narration, and an eased zoom onto each slide's key number
(focus.json) once it appears, then back out. Base motion: slow push-in. Output clips/<id>.mp4 1920x1080 60 fps."""
import json, os, glob, subprocess, sys, re
from html.parser import HTMLParser
V = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(V, '..', 'slides'); FPS = 60
order = [t['id'] for t in json.load(open(f'{V}/lines.json'))]
focus = json.load(open(f'{V}/focus.json'))
def dur_of(p): return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
class G(HTMLParser):
    """for each data-a group: is it a figure/table/chart (wipe) or text (slide up)?"""
    def __init__(s): super().__init__(); s.stack = []; s.kind = {}
    def handle_starttag(s, tag, a):
        a = dict(a); g = a.get('data-a'); cls = a.get('class') or ''
        if tag in ('img', 'table', 'svg') or re.search(r'\b(fig|bar|chart|grid|tbl)\b', cls):
            for gg in [x for x in s.stack if x] + ([g] if g else []): s.kind[gg] = 'fig'
        if g and g not in s.kind: s.kind[g] = 'text'
        if tag not in ('img', 'br', 'meta', 'link', 'input', 'hr', 'source'): s.stack.append(g)
    def handle_endtag(s, tag):
        if s.stack: s.stack.pop()
def ease_w(F1, F4, R): return f"min(clip((on-{F1})/{R},0,1),clip(({F4}-on)/{R},0,1))"
only = sys.argv[1:]
os.makedirs(f'{V}/clips', exist_ok=True)
for sid in order:
    if only and sid not in only: continue
    out, tmp, wav = f'{V}/clips/{sid}.mp4', f'{V}/clips/{sid}.tmp.mp4', f'{V}/vo/{sid}.wav'
    D = dur_of(wav) + 1.3
    sts = sorted(glob.glob(f'{V}/states/{sid}_k*.png'), key=lambda p: int(re.search(r'_k(\d+)', p).group(1)))
    src = open(f'{S}/{sid}.html').read(); groups = sorted(set(int(x) for x in re.findall(r'data-a="(\d+)"', src)))
    gp = G(); gp.feed(src); n = len(sts) - 1
    kinds = [gp.kind.get(str(g), 'text') for g in groups][:n]
    span = min(D * 0.68, 2.6 * max(1, n - 1)); starts = [0.25 + (span * k / max(1, n - 1) if n > 1 else 0) for k in range(n)]
    inp = []
    for p in sts: inp += ['-loop', '1', '-framerate', str(FPS), '-t', f'{D + 1.5:.3f}', '-i', p]
    fc = [f'[{j}:v]scale=1920:1080,setsar=1,fps={FPS},format=yuv420p[s{j}]' for j in range(len(sts))]
    prev = '[s0]'
    for j in range(1, len(sts)):
        tr, xd = ('smoothright', 0.85) if kinds[j - 1] == 'fig' else ('smoothup', 0.6)
        fc.append(f'{prev}[s{j}]xfade=transition={tr}:duration={xd}:offset={starts[j-1]:.3f}[x{j}]'); prev = f'[x{j}]'
    N = int(round(D * FPS)); f = focus.get(sid)
    base = f"(1+0.03*on/{N})"
    if f:
        gi = groups.index(f['group']) if f.get('group') in groups else -1
        t_in = (starts[gi] + 0.9) if gi >= 0 and gi < len(starts) else 0.6
        t_in = min(t_in, D - 5.0); R = int(0.9 * FPS); F1 = int(t_in * FPS); F4 = F1 + R + int(min(3.2, max(2.0, D * 0.15)) * FPS) + R
        zf = max(1.12, min(1.2, 0.55 * 1920 / max(f['w'], 1), 0.55 * 1080 / max(f['h'], 1)))
        fx, fy = f['x'] + f['w'] / 2, f['y'] + f['h'] / 2
        W = ease_w(F1, F4, R); Sx = f"(({W})*({W})*(3-2*({W})))"
        z = f"{base}*(1+{zf-1:.4f}*{Sx})"
        cx = f"(960+({fx:.1f}-960)*{Sx})*2"; cy = f"(540+({fy:.1f}-540)*{Sx})*2"
        xe = f"clip({cx}-iw/zoom/2,0,iw-iw/zoom)"; ye = f"clip({cy}-ih/zoom/2,0,ih-ih/zoom)"
        info = f"zoom {zf:.2f} on '{f['text']}' at {t_in:.1f}s"
    else:
        z = base; xe = "iw/2-(iw/zoom/2)"; ye = "ih/2-(ih/zoom/2)"; info = 'push-in only'
    fc.append(f"{prev}scale=3840:2160:flags=lanczos,zoompan=z='{z}':x='{xe}':y='{ye}':d=1:s=1920x1080:fps={FPS},trim=end_frame={N},setpts=PTS-STARTPTS,format=yuv420p[v]")
    cmd = ['ffmpeg','-y','-v','error'] + inp + ['-filter_complex', ';'.join(fc), '-map', '[v]', '-r', str(FPS), '-c:v', 'libx264', '-preset', 'medium', '-threads', '3', '-crf', '15', '-pix_fmt', 'yuv420p', tmp]
    for attempt in range(3):
        if subprocess.run(cmd).returncode == 0: break
    else: raise SystemExit('clip failed ' + sid)
    os.replace(tmp, out)
    print('clip', sid, f'{D:.2f}s', 'reveals', n, kinds, info, flush=True)
print('CLIPS DONE')
