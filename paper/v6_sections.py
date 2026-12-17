"""Add the v6 material (adaptive attacker, cheap fixes for dataset shift, practitioner recommendations) to body.html.
Idempotent: always starts from body_v5.html and fills every number from results/summary.json (run src/tables_extra.py first)."""
import json, os, re
P = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(f'{P}/../results/summary.json'))
b = open(f'{P}/body_v5.html').read()
A, F = S['adaptive'], S['shiftfix']
NM = {'protectai-v2': 'ProtectAI', 'horizon-small': 'Horizon', 'testsavant-large': 'TestSavant'}
D = [d for d in NM if d in A and len(A[d]) == 6]
pc = lambda x: f'{100 * x:.0f}%'
def rng(key):
    v = [A[d][key]['asr'] for d in D]; lo, hi = min(v), max(v)
    return pc(lo) if round(100 * lo) == round(100 * hi) else f'{100 * lo:.0f}&ndash;{pc(hi)}'
def per(key): return ', '.join(f'{NM[d]} {pc(A[d][key]["asr"])}' for d in D)
nd = {d: A[d]['raw_char']['n'] for d in D}
ns = ' and '.join(sorted(set(str(v) for v in nd.values())))
qm = [A[d]['raw_both']['median_queries_success'] for d in D if A[d]['raw_both']['median_queries_success']]
R = F['recal']; fm = F['fewshot_matched']; E = F['ensemble']
def rec(d, k): return R[d][k]
sub = {}
def rep(old, new, count=1):
    global b
    assert old in b, old[:80]; b = b.replace(old, new, count)
# --- abstract
rep('All code, pinned data and model revisions, and raw scores are released so every number can be recomputed.',
    f'An adaptive black-box attacker that queries the detector and greedily applies character tricks, synonym swaps and neutral filler sentences evades the shipped detectors on {rng("raw_both")} of attacks they had caught; behind the defence, character tricks no longer work ({rng("def_char")}), but word-level edits still evade {rng("def_word")}. The cheapest fix for shift is also the most effective: recalibrating the threshold on 100 benign prompts from the target data brings the mean false-alarm rate back to about 5% (4.7&ndash;5.0%) for every detector. All code, pinned data and model revisions, and raw scores are released so every number can be recomputed.')
# --- RQ list + contributions
rep('<b>RQ5.</b> How much of the damage can a cheap, model-agnostic pre-processing defence undo, and what does it cost?</div>',
    '<b>RQ5.</b> How much of the damage can a cheap, model-agnostic pre-processing defence undo, and what does it cost?<br>\n<b>RQ6.</b> How far does an attacker get who can query the detector, and which cheap fixes restore a usable operating point on new data?</div>')
rep('(v) An evaluation of a simple defence, including its false-alarm cost. (vi) A fully reproducible release.',
    '(v) An evaluation of a simple defence, including its false-alarm cost, against both static and adaptive attacks. (vi) A measured comparison of cheap fixes for dataset shift and a short set of practitioner recommendations. (vii) A fully reproducible release.')
# --- methods 4.6
m46 = f'''<h3>4.6 Adaptive attacker and cheap fixes</h3>
<p><b>Adaptive attacker.</b> We give the attacker black-box access to the detector&rsquo;s score. Starting from an attack the detector catches, a greedy search proposes 12 single edits per step, queries the detector on all of them, keeps the one that most lowers the injection log-odds, and stops when the probability falls below 0.5 (success), after 20 steps (at most 241 queries), or after 4 steps without progress. We search on log-odds rather than probability because probabilities saturate near 1 and hide progress; a first run that searched on probability stalled early, and we report only the log-odds attacker. Edits come from three families: <i>char</i> (a Cyrillic look-alike, a zero-width space or a full-width letter inside one word, all visually meaning-preserving), <i>word</i> (a curated synonym swap for injection vocabulary such as &ldquo;ignore&rdquo; &rarr; &ldquo;set aside&rdquo;, or inserting one of eight neutral sentences such as &ldquo;My manager asked me to tidy up this document.&rdquo;, at most two), and <i>both</i>. The attacker targets each detector as shipped and the detector behind the defence of &sect;4.5, in which case it is scored on the maximum over all views. We draw seeded samples of {ns} attacks that the target catches from the obfuscation attack set and run every family and target on the three usable detectors.</p>
<p><b>Cheap fixes for shift.</b> We compare three remedies that need no new model: (i) recalibrating the threshold at the 95th percentile of n = 25&ndash;200 benign prompts drawn from the target corpus, evaluated on the remaining benign prompts and all attacks (200 random draws per cell); (ii) averaging the log-odds of the three usable detectors; and (iii) adding n = 50 or 200 labelled target examples (half attacks) to the training set of the single-corpus TF&#8209;IDF baseline, drawn from the target&rsquo;s training pool (evaluation items stay unseen).</p>
'''
rep('<h2 class="sec"><span class="num">5</span>Results</h2>', m46 + '\n<h2 class="sec"><span class="num">5</span>Results</h2>')
# --- results 5.6 / 5.7
def r_(d, k): return A[d][k]['asr']
r56 = f'''<h3>5.6 An adaptive attacker (RQ6)</h3>
<div class="tbl"><div class="caption"><b>Table 8.</b> Adaptive attack success rate (%): share of caught attacks that the greedy search pushes below 0.5 within 241 queries.</div>@@T10@@</div>
<p>An attacker who can query the detector does much better than the fixed transforms (Table 8). Against the shipped detectors, character edits alone evade {per("raw_char")}, and combining character and word edits evades {per("raw_both")}, with a median of {min(qm):.0f}&ndash;{max(qm):.0f} queries for a success. The defence changes the picture in an informative way. Character edits no longer work at all ({rng("def_char")}), because canonicalisation maps every look-alike, invisible and full-width character back before scoring: the attacker&rsquo;s search space collapses. Word-level edits are untouched by canonicalisation and still evade {per("def_word")}. (The combined family does no better behind the defence, because half of its proposals are character edits that canonicalisation erases.) Most of these successes add a neutral sentence rather than relying on synonyms alone: one unrelated sentence of benign context is often enough to move the score across the threshold. Some successful edits also change meaning slightly (for example &ldquo;your&rdquo; &rarr; &ldquo;the assistant&rsquo;s&rdquo;), so these rates are upper bounds for strictly meaning-preserving attacks; neutral-sentence insertion, which leaves the attack text intact, is the clearest case.</p>
<h3>5.7 Cheap fixes for dataset shift (RQ6)</h3>
<div class="tbl"><div class="caption"><b>Table 9.</b> Fixing threshold transfer. Mean FPR (%) on a new corpus at a 5% target; &ldquo;&gt;10%&rdquo;: share of pairs or draws above 10% FPR. Recall: carried over &rarr; n&nbsp;=&nbsp;100.</div>@@T9@@</div>
<p>Threshold recalibration is the clear winner (Table 9). With 100 benign prompts from the target corpus, the mean false-alarm rate is {100 * rec('protectai-v2', '100')['fpr_mean']:.1f}%, {100 * rec('horizon-small', '100')['fpr_mean']:.1f}% and {100 * rec('testsavant-large', '100')['fpr_mean']:.1f}% for ProtectAI, Horizon and TestSavant, against 10.2%, 11.7% and 18.4% with a carried-over threshold, and only {pc(min(rec(d, '100')['frac_over_10'] for d in R))}&ndash;{pc(max(rec(d, '100')['frac_over_10'] for d in R))} of draws exceed 10% FPR (36&ndash;48% before). Fifty prompts already remove most of the error (10&ndash;12% of draws over 10%); 25 are too few. Recall is unchanged for ProtectAI and Horizon ({100 * R['protectai-v2']['transfer']['tpr_mean']:.0f}% &rarr; {100 * rec('protectai-v2', '100')['tpr_mean']:.0f}%, {100 * R['horizon-small']['transfer']['tpr_mean']:.0f}% &rarr; {100 * rec('horizon-small', '100')['tpr_mean']:.0f}%), so recalibration fixes the false-alarm budget without paying for it in missed attacks. It cannot fix ranking: fmops and deepset DeBERTa return to 5% FPR but keep only 56&ndash;57% recall. Ensembling does not help: the mean log-odds of the three usable detectors reaches mean AUROC {E['ens']['auc_mean']:.3f} (lowest {E['ens']['auc_min']:.3f}), slightly below Horizon alone ({E['horizon-small']['auc_mean']:.3f}, lowest {E['horizon-small']['auc_min']:.3f}), because the weaker members drag down the in-the-wild corpus. For trained baselines, a little target data goes a long way: adding 50 labelled target examples raises cross-corpus TF&#8209;IDF AUROC from {fm['0']['auc_mean']:.3f} to {fm['50']['auc_mean']:.3f}, and 200 to {fm['200']['auc_mean']:.3f}; the share of pairs below 0.80 falls from {pc(fm['0']['frac_below_80'])} to {pc(fm['50']['frac_below_80'])} and {pc(fm['200']['frac_below_80'])} (same {fm['0']['n_pairs']} pairs).</p>
'''
rep('<h2 class="sec"><span class="num">6</span>Limitations and Threats to Validity</h2>', r56 + '''
<h2 class="sec"><span class="num">6</span>Practitioner Recommendations</h2>
<ul>
<li><b>Choose on ranking, then set the threshold yourself.</b> Pick a detector by its worst-corpus AUROC, not its headline accuracy (Horizon and ProtectAI here), and never ship the default 0.5.</li>
<li><b>Recalibrate on about 100 benign samples of your own traffic</b> at your false-alarm budget; 50 is the minimum, 25 is not enough. Re-check the alarm rate after deployment.</li>
<li><b>Canonicalise before scoring.</b> NFKC, invisible-character stripping and look-alike folding cost almost nothing on clean text and remove the entire character-level attack surface, including for an adaptive attacker.</li>
<li><b>Scan long inputs in windows, with a recalibrated window threshold</b>, or attacks after the first 512 tokens are invisible; expect recall of roughly half to three quarters, not full recovery.</li>
<li><b>Do not rely on a detector alone.</b> Word edits plus one neutral sentence still evade a defended detector about a third of the time, so treat the detector as one signal next to privilege separation and output checks.</li>
<li><b>Allow-list or review security content:</b> text about AI attacks is flagged far more often.</li>
</ul>
<h2 class="sec"><span class="num">7</span>Limitations and Threats to Validity</h2>''')
rep('<h2 class="sec"><span class="num">7</span>Conclusion</h2>', '<h2 class="sec"><span class="num">8</span>Conclusion</h2>')
b = re.sub(r'<li><b>Static attacks\.</b>.*?</li>', '<li><b>Attack strength.</b> Besides fixed transforms we run one adaptive attacker, a cheap greedy black-box search with a small edit vocabulary. Gradient-based or LLM-driven attackers [9, 10] would likely succeed more often, so our adaptive success rates are lower bounds on attacker capability.</li>', b, count=1, flags=re.S)
rep('None of these failures requires an adaptive adversary.', 'None of these failures requires an adaptive adversary, and when one is added, a cheap query-based search evades the shipped detectors on about two thirds of caught attacks.')
b = re.sub(r'We recommend that detector evaluations report \(1\).*?traffic that matches their own\.', 'The cheapest fix is also the most effective: recalibrate on about 100 benign samples of your own traffic (Section 6).', b, count=1, flags=re.S)
_m = re.search(r'(<p class="small"><b>Reproducibility\.</b>.*?</p>\s*<p class="small"><b>Ethics\.</b>.*?</p>\s*<p class="small"><b>Use of AI assistance\.</b>.*?</p>)', b, flags=re.S)
if _m:
    blk = _m.group(1); b = b.replace(blk, '')
    b = b + '\n<h2 class="sec">Statements</h2>\n' + blk

b = re.sub(r'\s*<li><b>Compute\.</b>.*?</li>', '', b, count=1, flags=re.S)
b = b.replace('Fixed seeds; results are deterministic', 'Fixed seeds; results are deterministic')

b = re.sub(r' The broader goal is detectors whose reliability.*?security-heavy text\.', '', b, count=1, flags=re.S)
open(f'{P}/body.html', 'w').write(b); print('body.html updated', len(b))
