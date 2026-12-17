"""Low-memory slide animation: render a few reveal states per slide with headless Chrome (one process at a time),
then crossfade between states with ffmpeg and add a slow push-in. Output frames/<id>/f%05d.jpg at 60 fps.
Reveal groups are the distinct data-a values. State k shows groups <= k."""
import json, os, re, subprocess, sys, shutil, glob
V = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(V, '..', 'slides'); ST = os.path.join(V, 'states'); FR = os.path.join(V, 'frames')
FPS = 60
tl = json.load(open(os.path.join(V, 'timeline.json')))
os.makedirs(ST, exist_ok=True)
def render(html_path, png):
    if os.path.exists(png) and os.path.getsize(png) > 3000: return
    for attempt in range(4):
        subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--hide-scrollbars', '--window-size=1920,1080', '--virtual-time-budget=2500', f'--screenshot={png}', 'file://' + html_path], capture_output=True)
        if os.path.exists(png) and os.path.getsize(png) > 3000: return
    raise SystemExit('render failed ' + png)
only = sys.argv[1:]
for item in tl:
    sid = item['id']
    if only and sid not in only: continue
    src = open(os.path.join(S, sid + '.html')).read()
    groups = sorted(set(int(x) for x in re.findall(r'data-a="(\d+)"', src)))
    nstates = len(groups)
    for k in range(0, nstates + 1):
        # k = 0: nothing revealed; k>=1: groups[:k] visible
        vis = groups[:k]
        css = "<style>[data-a]{opacity:0 !important}" + ''.join(f'[data-a="{g}"]{{opacity:1 !important}}' for g in vis) + "</style>"
        h = src.replace('</head>', css + '</head>')
        hp = os.path.join(S, f'_state_{sid}_k{k}.html'); open(hp, 'w').write(h)
        render(hp, os.path.join(ST, f'{sid}_k{k}.png'))
    print('states', sid, nstates, flush=True)
print('STATES DONE')
