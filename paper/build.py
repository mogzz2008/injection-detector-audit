"""Assemble paper.html from body.html + tables, then print to PDF with headless Chrome."""
import os, re, subprocess
P = os.path.dirname(os.path.abspath(__file__)); b = open(f'{P}/body.html').read()
for k, f in {'T1': 't1_corpora', 'T2': 't2_detectors', 'T3': 't3_auc', 'T4': 't4_transfer', 'T5': 't5_security', 'T7': 't7_dilution', 'T8': 't8_threshold', 'T9': 't9_shiftfix', 'T10': 't10_adaptive'}.items():
    b = b.replace(f'@@{k}@@', open(f'{P}/tables/{f}.html').read())
assert '@@' not in b
html = f'<!doctype html><html><head><meta charset="utf-8"><title>Do Prompt-Injection Detectors Transfer?</title><style>{open(f"{P}/paper.css").read()}</style></head><body>{b}</body></html>'
open(f'{P}/paper.html', 'w').write(html)
subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={P}/csai_paper.pdf', f'file://{P}/paper.html'], check=True, capture_output=True)
print('built', os.path.getsize(f'{P}/csai_paper.pdf'))
