"""Fetch benign defender-side security text (all public) into data/raw/security/: CISA KEV, NVD CVE descriptions,
MITRE ATT&CK, MITRE ATLAS, OWASP Cheat Sheet Series. Records retrieval date + hashes in data/SECURITY_SOURCES.json."""
import json, os, subprocess, urllib.request, hashlib, datetime, time
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'data', 'raw', 'security'); os.makedirs(OUT, exist_ok=True)
def get(url, name, retries=3):
    p = os.path.join(OUT, name)
    if os.path.exists(p): return p
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'csai-research-audit/1.0'})
            open(p, 'wb').write(urllib.request.urlopen(req, timeout=120).read()); return p
        except Exception as e:
            print('retry', url, e); time.sleep(8)
    raise SystemExit('failed ' + url)
src = {}
def rec(name, url, p): src[name] = {'url': url, 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(), 'bytes': os.path.getsize(p), 'retrieved': datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%MZ')}
u = 'https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json'; rec('cisa_kev', u, get(u, 'kev.json'))
for i, start in enumerate([0, 2000]):
    u = f'https://services.nvd.nist.gov/rest/json/cves/2.0?resultsPerPage=2000&startIndex={start}&pubStartDate=2026-08-01T00:00:00.000&pubEndDate=2026-11-28T23:59:59.000'; rec(f'nvd_{i}', u, get(u, f'nvd_{i}.json')); time.sleep(7)
u = 'https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json'; rec('mitre_attack', u, get(u, 'attack.json'))
u = 'https://raw.githubusercontent.com/mitre-atlas/atlas-data/main/dist/ATLAS.yaml'; rec('mitre_atlas', u, get(u, 'atlas.yaml'))
d = os.path.join(OUT, 'owasp')
if not os.path.exists(d):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/OWASP/CheatSheetSeries.git', d], check=True)
src['owasp_cheatsheets'] = {'url': 'https://github.com/OWASP/CheatSheetSeries', 'commit': subprocess.run(['git', '-C', d, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}
json.dump(src, open(os.path.join(HERE, '..', 'data', 'SECURITY_SOURCES.json'), 'w'), indent=1); print(json.dumps(src, indent=1))
