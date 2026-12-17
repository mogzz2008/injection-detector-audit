"""Find a 'key number' on each slide for the video zoom: the element marked data-focus, else the leaf with the
largest font size whose text contains a digit. Records its box (1920x1080 px) and its reveal group. -> focus.json"""
import json, os, re, subprocess
V = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(V, '..', 'slides')
JS = r'''<script>window.addEventListener('load',()=>{setTimeout(()=>{let best=null,bs=0;
const OV=__OVR__; const f=document.querySelector('[data-focus]')||(OV?[...document.querySelectorAll('body *')].find(e=>(e.innerText||'').trim()===OV):null);
const leaves=f?[f]:[...document.querySelectorAll('body *')].filter(e=>e.children.length==0||e.tagName=='TD');
for(const e of leaves){const t=(e.innerText||'').trim(); if(!f&&(!/\d/.test(t)||t.length>24))continue; const r=e.getBoundingClientRect(); if(r.width<4||r.top>900)continue;
 const fs=parseFloat(getComputedStyle(e).fontSize); if(f||fs>bs){bs=fs;let g=e.closest('[data-a]');best={x:r.left,y:r.top,w:r.width,h:r.height,fs:fs,text:t,group:g?+g.dataset.a:null};}}
document.body.setAttribute('data-focusout',JSON.stringify(best));},300)});</script>'''
OVR = {'s08': '10–32%', 's11': '11–26%', 's03': None, 's04': None, 's14': None}
NOZOOM = {'s03', 's04', 's14'}
out = {}
for sid in [x['id'] for x in json.load(open(f'{V}/lines.json'))]:
    src = open(f'{S}/{sid}.html').read()
    h = src.replace('</head>', '<style>[data-a]{opacity:1 !important}</style></head>')
    js = JS.replace('__OVR__', json.dumps(OVR.get(sid))); i2 = h.rfind('</body>'); h = (h[:i2] + js + h[i2:]) if i2 >= 0 else h + JS
    p = f'{S}/_focus_{sid}.html'; open(p, 'w').write(h)
    dom = subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--window-size=1920,1080', '--virtual-time-budget=3000', '--dump-dom', 'file://' + p], capture_output=True, text=True).stdout
    m = re.search(r'data-focusout="([^"]*)"', dom)
    out[sid] = None if sid in NOZOOM else (json.loads(m.group(1).replace('&quot;', '"')) if m else None)
    print(sid, out[sid], flush=True)
json.dump(out, open(f'{V}/focus.json', 'w'), indent=1)
