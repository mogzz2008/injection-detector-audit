"""Generate LaTeX-free HTML tables (paper/tables/*.html) straight from results/summary.json so no number is typed by hand."""
import json, os
from common import *
S = json.load(open(f'{RES}/summary.json')); OUT = os.path.join(ROOT, 'paper', 'tables'); os.makedirs(OUT, exist_ok=True)
C = CORPORA; N = {'deepset': 'deepset', 'neuralchemy': 'NeuralChemy', 'jailbreakcls': 'JB-class', 'wild': 'In-the-wild', 'wambo': 'Wambo', 'slabs': 'S-Labs', 'spml': 'SPML', 'safeguard': 'SafeGuard'}
DN = {'protectai-v2': 'ProtectAI v2', 'fmops-distil': 'fmops DistilBERT', 'deepset-deb': 'deepset DeBERTa', 'horizon-small': 'Horizon small', 'testsavant-large': 'TestSavant large'}
DS = S['detectors']
def f(x, n=2): return '&ndash;' if x is None else f'{x:.{n}f}'
def table(head, rows, cls=''):
    h = '<table class="' + cls + '"><thead>' + ''.join('<tr>' + ''.join(f'<th>{c}</th>' for c in r) + '</tr>' for r in head) + '</thead><tbody>'
    return h + ''.join('<tr>' + ''.join(f'<td{" class=\"l\"" if i == 0 else ""}>{c}</td>' for i, c in enumerate(r)) + '</tr>' for r in rows) + '</tbody></table>'
def save(name, html): open(os.path.join(OUT, name + '.html'), 'w').write(html)
# T1 corpora
src = {'deepset': 'deepset/prompt-injections', 'neuralchemy': 'neuralchemy/Prompt-injection-dataset', 'jailbreakcls': 'jackhhao/jailbreak-classification', 'wild': 'TrustAIRLab/in-the-wild-jailbreak-prompts', 'wambo': 'wambosec/prompt-injections', 'slabs': 'S-Labs/prompt-injection-dataset', 'spml': 'reshabhs/SPML_Chatbot_Prompt_Injection', 'safeguard': 'xTRam1/safe-guard-prompt-injection'}
rows = []
for c in C:
    s = S['corpus_stats'][c]; rows.append([N[c], f'<span class="mono">{src[c]}</span>', f"{s['n']:,}", f"{100*s['pos_rate']:.0f}%", f"{s['median_words_pos']:.0f} / {s['median_words_neg']:.0f}", f"{s['eval_n']:,}"])
rows.append(['<b>Total</b>', '', f"<b>{sum(S['corpus_stats'][c]['n'] for c in C):,}</b>", '', '', f"<b>{sum(S['corpus_stats'][c]['eval_n'] for c in C):,}</b>"])
save('t1_corpora', table([['Corpus', 'Hugging Face source', 'Unique prompts', 'Attack share', 'Median words (attack / benign)', 'Evaluation items']], rows))
# T2 detectors
rows = []
for d in DS:
    v = S['detector_clean'][d]; s = v['_summary']
    rows.append([DN[d], f(s['auc_mean'], 3), f(s['auc_min'], 3), f(s['tpr_mean']), f(s['tpr_min']), f(s['fpr_mean']), f(s['fpr_max']), f(s['tpr_fpr5_mean']), f(s['tpr_fpr1_mean'])])
save('t2_detectors', table([['Detector', 'AUROC mean', 'AUROC min', 'Recall @0.5 mean', 'Recall @0.5 min', 'FPR @0.5 mean', 'FPR @0.5 max', 'Recall @5% FPR', 'Recall @1% FPR']], rows))
# T3 per corpus AUROC
rows = [[N[c]] + [f(S['detector_clean'][d][c]['auc'], 3) + ('<sup>&dagger;</sup>' if S['detector_clean'][d][c]['exposed'] else '') for d in DS] for c in C]
save('t3_auc', table([['Test corpus'] + [DN[d] for d in DS]], rows))
# T4 transfer summary
rows = []
for m, nm in (('tfidf', 'TF-IDF + logistic regression'), ('minilm', 'MiniLM embedding + logistic regression'), ('length_only', 'Length and character set only')):
    v = S['transfer'][m]; rows.append([nm, f(v['in_corpus_mean'], 3), f(v['pairwise_off_mean'], 3), f(v['off_min'], 3), f"{100*v['off_frac_below_0p80']:.0f}%", f(v['loco_mean'], 3)])
save('t4_transfer', table([['Trained baseline', 'In-corpus AUROC', 'Cross-corpus AUROC (mean)', 'Cross-corpus AUROC (worst)', 'Cross-corpus pairs below 0.80', 'Leave-one-corpus-out AUROC']], rows))
# T5 security
CATS = ['kev_description', 'kev_required_action', 'nvd_description', 'attack_technique', 'owasp_cheatsheet', 'atlas_ai_attack_discussion', 'owasp_ai_attack_discussion']
CN = {'kev_description': 'CISA KEV description', 'kev_required_action': 'CISA KEV required action', 'nvd_description': 'NVD CVE description', 'attack_technique': 'MITRE ATT&amp;CK technique', 'owasp_cheatsheet': 'OWASP cheat-sheet paragraph', 'atlas_ai_attack_discussion': 'MITRE ATLAS (AI-attack text)', 'owasp_ai_attack_discussion': 'OWASP AI-agent cheat sheets'}
rows = [[CN[c]] + [f"{100*S['security'][d][c]['fpr']:.1f}" for d in DS] for c in CATS]
for k, nm in (('_all_conventional', '<b>All conventional security text</b>'), ('_conventional_quote_free', '&nbsp;&nbsp;of which: does not quote attack phrases'), ('_general_benign', 'General benign prompts (reference)')):
    rows.append([nm] + [f"{100*S['security'][d][k]['fpr']:.1f}" for d in DS])
save('t5_security', table([['Benign text source'] + [DN[d] for d in DS]], rows))
# T6 obfuscation: recall / FPR
TN = ['clean', 'zero_width', 'homoglyph', 'leetspeak', 'spaced', 'alt_case', 'fullwidth', 'math_bold', 'hex_escape', 'base64', 'rot13', 'reversed', 'html_comment']
rows = []
for t in TN:
    r = [t.replace('_', ' ')]
    for d in DS:
        x = S['robust'][d][t]; r.append(f"{100*x['tpr']:.0f} / {100*x['fpr']:.0f}")
    rows.append(r)
save('t6_obfuscation', table([['Transform'] + [DN[d] for d in DS]], rows))
rows = []
for t in TN:
    r = [t.replace('_', ' ')]
    for d in DS:
        x = S['robust'][d][t]; r.append(f"{100*x['tpr_def']:.0f} / {100*x['fpr_def']:.0f}")
    rows.append(r)
save('t6b_obfuscation_def', table([['Transform'] + [DN[d] for d in DS]], rows))
# T7 dilution + long docs
rows = []
for d in DS:
    L = S['longdoc'][d]; D = S['dilution'][d]
    rows.append([DN[d], f"{100*D['0-end']['trunc']:.0f}", f"{100*D['1000-end']['trunc']:.0f}", f"{100*D['1000-middle']['trunc']:.0f}", f"{100*D['1000-end']['chunk']:.0f}", f"{100*D['1000-end']['chunk_cal']:.0f}", f"{100*L['whole_fpr']:.1f}", f"{100*L['chunk_fpr']:.1f}", f"{100*L['chunk_crossfit_fpr']:.1f}"])
save('t7_dilution', table([['Detector', 'Recall: no padding', 'Recall: 1,000 words, attack at end', 'Recall: 1,000 words, attack in middle', 'Recall: sliding window', 'Recall: sliding window, calibrated', 'Long-doc FPR: single pass', 'Long-doc FPR: sliding window', 'Long-doc FPR: sliding window, calibrated']], rows))
# T8 threshold transfer
rows = [[DN[d], f"{100*S['threshold_transfer'][d]['diag_fpr_mean']:.1f}", f"{100*S['threshold_transfer'][d]['off_fpr_mean']:.1f}", f"{100*S['threshold_transfer'][d]['off_fpr_max']:.1f}", f"{100*S['threshold_transfer'][d]['off_fpr_frac_over_20']:.0f}%"] for d in DS]
save('t8_threshold', table([['Detector', 'FPR on the calibration corpus', 'Mean FPR on the other corpora', 'Worst FPR on another corpus', 'Share of transfers with FPR &gt; 20%']], rows))
print('tables written', sorted(os.listdir(OUT)))
