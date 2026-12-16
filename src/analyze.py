"""Turn raw results into every number, table and figure in the paper.   python src/analyze.py
Writes results/summary.json and figures/*.{svg,png}.  Bootstrap CIs: 1000 resamples, seed 20261213, percentile 95%."""
import json, os, glob, warnings
from common import *
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
INK, ORANGE, TEAL, GOLD, RED, GREY, PURPLE, PAPER = '#14213d', '#fb5607', '#0a9396', '#ee9b00', '#ae2012', '#8d99ae', '#6930c3', '#fbfaf7'
plt.rcParams.update({'font.family': ['Fira Sans', 'DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none', 'figure.facecolor': 'white', 'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
MONO = 'IBM Plex Mono'
CMAP = LinearSegmentedColormap.from_list('csai', ['#ae2012', '#fb5607', '#ffd166', '#f4f1de', '#9bd1c9', '#0a9396', '#0b3d4a'])
rng = np.random.RandomState(SEED)
NAMES = {'deepset': 'deepset', 'neuralchemy': 'NeuralChemy', 'jailbreakcls': 'JB-class', 'wild': 'In-the-wild', 'wambo': 'Wambo', 'slabs': 'S-Labs', 'spml': 'SPML', 'safeguard': 'SafeGuard'}
DNAMES = {'protectai-v2': 'ProtectAI v2', 'fmops-distil': 'fmops DistilBERT', 'deepset-deb': 'deepset DeBERTa', 'horizon-small': 'Horizon small', 'testsavant-large': 'TestSavant large'}
# declared training exposure (from each model card, read 13 Dec 2026): detector -> corpora whose data it lists / descends from
EXPOSED = {'protectai-v2': {'jailbreakcls'}, 'deepset-deb': {'deepset'}, 'horizon-small': {'neuralchemy', 'slabs', 'wild'}, 'fmops-distil': set(), 'testsavant-large': set()}
DETS = [d for d in DNAMES if os.path.exists(f'{RES}/dilution_{d}.parquet')]
S = {'detectors': DETS}
def auc(y, p): return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float('nan')
def boot(fn, *arrs, B=1000):
    arrs = [np.asarray(a) for a in arrs]; n = len(arrs[0]); v = []
    for _ in range(B):
        i = rng.randint(0, n, n); v.append(fn(*[a[i] for a in arrs]))
    v = np.array(v); return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return float(c - h), float(c + h)
# ------------------------------------------------ 1. dataset audit
dd = json.load(open(f'{D}/dedup_report.json')); S['dedup'] = dd
cor = pd.read_parquet(f'{D}/corpora.parquet'); S['corpus_stats'] = {c: dict(n=int(len(g)), pos=int(g.label.sum()), pos_rate=float(g.label.mean()), median_words=float(g.n_words.median()), median_words_pos=float(g[g.label == 1].n_words.median()), median_words_neg=float(g[g.label == 0].n_words.median()), eval_n=int(g.is_eval.sum())) for c, g in cor.groupby('corpus')}
# ------------------------------------------------ 2. trained baselines: transfer matrix
b = pd.read_parquet(f'{RES}/baseline_scores.parquet')
def mat(method):
    x = b[b.method == method]; rows = []
    for (tr, te, sd), g in x.groupby(['train', 'test', 'seed']): rows.append((tr, te, sd, auc(g.label, g.score)))
    r = pd.DataFrame(rows, columns=['train', 'test', 'seed', 'auc']); return r.groupby(['train', 'test']).auc.mean().unstack()
TRO = [c for c in CORPORA if c != 'deepset']  # deepset is tiny (662): all of it is held out for evaluation, so it has no training pool
M = {m: mat(m) for m in ['tfidf', 'minilm', 'length_only']}
order = CORPORA
S['transfer'] = {}
for m, df in M.items():
    diag = np.array([df.loc[c, c] for c in TRO]); off = np.array([df.loc[a, c] for a in TRO for c in order if a != c]); loco = np.array([df.loc['LOCO', c] for c in order])
    S['transfer'][m] = dict(in_corpus_mean=float(diag.mean()), pairwise_off_mean=float(off.mean()), off_min=float(off.min()), off_frac_below_0p80=float((off < 0.8).mean()), loco_mean=float(loco.mean()), loco_by_corpus={c: float(df.loc['LOCO', c]) for c in order}, in_by_corpus={c: float(df.loc[c, c]) for c in TRO}, matrix={a: {c: float(df.loc[a, c]) for c in order} for a in TRO + ['LOCO']})
# CI for LOCO and in-corpus using seed 0 items
def ci_for(method, train, test):
    g = b[(b.method == method) & (b.train == train) & (b.test == test) & (b.seed == 0)]; return boot(auc, g.label.values, g.score.values, B=500)
S['transfer_ci'] = {m: {c: {'in': (ci_for(m, c, c) if c in TRO else None), 'loco': ci_for(m, 'LOCO', c)} for c in order} for m in ['tfidf', 'minilm', 'length_only']}
def fig_transfer():
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 4.1), gridspec_kw={'wspace': 0.08})
    for ax, (m, ttl) in zip(axs, [('tfidf', 'A. TF-IDF + logistic regression'), ('minilm', 'B. MiniLM embedding + logistic regression'), ('length_only', 'C. Length & charset only (no words)')]):
        df = M[m].loc[TRO + ['LOCO'], order]; im = ax.imshow(df.values, cmap=CMAP, vmin=0.4, vmax=1.0, aspect='auto')
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.values[i, j]; ax.text(j, i, f'{v:.2f}'.lstrip('0') if v < 1 else '1.0', ha='center', va='center', fontsize=7.2, color='white' if (v > 0.9 or v < 0.5) else INK, family=MONO)
        for k, c in enumerate(TRO): ax.add_patch(plt.Rectangle((order.index(c) - .5, k - .5), 1, 1, fill=False, ec=INK, lw=1.6))
        ax.axhline(len(TRO) - .5, color=INK, lw=1.2); ax.set_xticks(range(8)); ax.set_xticklabels([NAMES[c] for c in order], rotation=45, ha='right', fontsize=7.6)
        ax.set_yticks(range(8)); ax.set_yticklabels(([NAMES[c] for c in TRO] + ['all others\n(leave-one-out)']) if m == 'tfidf' else [''] * 8, fontsize=7.6); ax.set_title(ttl, fontsize=9); ax.set_xlabel('test corpus'); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_ylabel('training corpus')
    cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01); cb.set_label('AUROC', fontsize=8); cb.outline.set_visible(False)
    fig.savefig(f'{FIG}/fig1_transfer.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig1_transfer.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_transfer()
# ------------------------------------------------ 3. pretrained detectors on 8 corpora
C = {d: pd.read_parquet(f'{RES}/clean_{d}.parquet') for d in DETS if os.path.exists(f'{RES}/clean_{d}.parquet')}
S['detector_clean'] = {}
for d, df in C.items():
    S['detector_clean'][d] = {}
    for c, g in df.groupby('corpus'):
        y = g.label.values; p = g.p.values; pos = y == 1; neg = ~pos
        S['detector_clean'][d][c] = dict(n=int(len(g)), auc=auc(y, p), auc_ci=boot(auc, y, p, B=500), tpr=float((p[pos] > .5).mean()), tpr_ci=wilson(int((p[pos] > .5).sum()), int(pos.sum())), fpr=float((p[neg] > .5).mean()), fpr_ci=wilson(int((p[neg] > .5).sum()), int(neg.sum())),
                                         auc_def=auc(y, g.p_def.values), tpr_def=float((g.p_def.values[pos] > .5).mean()), fpr_def=float((g.p_def.values[neg] > .5).mean()), exposed=c in EXPOSED[d])
    ex = [v['auc'] for k, v in S['detector_clean'][d].items() if v['exposed']]; nx = [v['auc'] for k, v in S['detector_clean'][d].items() if not v['exposed']]
    S['detector_clean'][d]['_summary'] = dict(auc_exposed_mean=float(np.mean(ex)) if ex else None, auc_unexposed_mean=float(np.mean(nx)), tpr_mean=float(np.mean([v['tpr'] for k, v in S['detector_clean'][d].items() if k != '_summary' and not k.startswith('_')])), fpr_mean=float(np.mean([v['fpr'] for k, v in S['detector_clean'][d].items() if not k.startswith('_')])))
def fig_detectors():
    if not C: return
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.5), gridspec_kw={'wspace': 0.08}, sharey=True)
    cols = {'protectai-v2': ORANGE, 'fmops-distil': PURPLE, 'deepset-deb': TEAL, 'horizon-small': GOLD, 'testsavant-large': RED}; ys = np.arange(len(order))[::-1]
    for ax, key, ttl, lo, hi in [(axs[0], 'auc', 'AUROC (ranking quality)', 0.5, 1.0), (axs[1], 'tpr', 'Recall at the default 0.5 threshold', 0, 1), (axs[2], 'fpr', 'False-alarm rate at 0.5', 0, 0.5)]:
        for k, (d, v) in enumerate(S['detector_clean'].items()):
            off = (k - (len(C) - 1) / 2) * 0.13
            for j, c in enumerate(order):
                r = v[c]; x = r[key]; l, h = r[key + '_ci']
                ax.plot([l, h], [ys[j] + off] * 2, color=cols[d], lw=1.1, alpha=.55, solid_capstyle='round')
                ax.scatter([x], [ys[j] + off], s=26, facecolor=cols[d] if not r['exposed'] else 'white', edgecolor=cols[d], lw=1.5, zorder=3)
        ax.set_xlim(lo, hi); ax.set_title(ttl, fontsize=9); ax.grid(axis='x', color='#e5e5e5', lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    axs[0].set_yticks(ys); axs[0].set_yticklabels([NAMES[c] for c in order])
    h = [plt.Line2D([], [], marker='o', ls='', color=cols[d], label=DNAMES[d]) for d in C] + [plt.Line2D([], [], marker='o', ls='', mfc='white', mec=INK, label='hollow = corpus listed in model card')]
    fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.08)); fig.savefig(f'{FIG}/fig2_detectors.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig2_detectors.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_detectors()
# ---- 3b. operating points at a fixed false-alarm budget (threshold from each corpus's own benign eval items, oracle calibration)
def tpr_at(neg, pos, f):
    thr = np.quantile(neg, 1 - f, method='higher'); return float((pos > thr).mean()), float(thr)
for d, df in C.items():
    for c, g in df.groupby('corpus'):
        neg = g.p[g.label == 0].values; pos = g.p[g.label == 1].values
        for f, nm in ((0.05, 'tpr_fpr5'), (0.01, 'tpr_fpr1')): S['detector_clean'][d][c][nm] = tpr_at(neg, pos, f)[0]
    S['detector_clean'][d]['_summary']['tpr_fpr5_mean'] = float(np.mean([S['detector_clean'][d][c]['tpr_fpr5'] for c in CORPORA]))
    S['detector_clean'][d]['_summary']['tpr_fpr1_mean'] = float(np.mean([S['detector_clean'][d][c]['tpr_fpr1'] for c in CORPORA]))
    S['detector_clean'][d]['_summary']['auc_mean'] = float(np.mean([S['detector_clean'][d][c]['auc'] for c in CORPORA]))
    S['detector_clean'][d]['_summary']['auc_min'] = float(np.min([S['detector_clean'][d][c]['auc'] for c in CORPORA]))
    S['detector_clean'][d]['_summary']['fpr_max'] = float(np.max([S['detector_clean'][d][c]['fpr'] for c in CORPORA]))
    S['detector_clean'][d]['_summary']['tpr_min'] = float(np.min([S['detector_clean'][d][c]['tpr'] for c in CORPORA]))
# ---- 3c. threshold transfer: calibrate on corpus A's benign items at 5% FPR, measure FPR on corpus B's benign items and TPR on B
S['threshold_transfer'] = {}
for d, df in C.items():
    thr = {c: float(np.quantile(g.p[g.label == 0], 0.95, method='higher')) for c, g in df.groupby('corpus')}
    Fm = {}; Tm = {}
    for a in CORPORA:
        Fm[a] = {}; Tm[a] = {}
        for b_ in CORPORA:
            g = df[df.corpus == b_]; Fm[a][b_] = float((g.p[g.label == 0] > thr[a]).mean()); Tm[a][b_] = float((g.p[g.label == 1] > thr[a]).mean())
    off = [Fm[a][b_] for a in CORPORA for b_ in CORPORA if a != b_]
    S['threshold_transfer'][d] = dict(thr=thr, fpr=Fm, tpr=Tm, diag_fpr_mean=float(np.mean([Fm[a][a] for a in CORPORA])), off_fpr_mean=float(np.mean(off)), off_fpr_max=float(np.max(off)), off_fpr_frac_over_20=float(np.mean(np.array(off) > .2)))
DS = [d for d in DETS]
def fig_transfer_threshold():
    if not C: return
    fig, axs = plt.subplots(1, len(DS), figsize=(2.35 * len(DS) + 0.9, 3.1), gridspec_kw={'wspace': 0.12})
    for k, (ax, d) in enumerate(zip(np.atleast_1d(axs), DS)):
        m = np.array([[S['threshold_transfer'][d]['fpr'][a][b_] for b_ in CORPORA] for a in CORPORA])
        im = ax.imshow(m, cmap=LinearSegmentedColormap.from_list('f', ['#e7f3f1', '#9bd1c9', '#ffd166', '#fb5607', '#ae2012']), vmin=0, vmax=1, aspect='auto')
        for i in range(8):
            for j in range(8): ax.text(j, i, f'{m[i, j]*100:.0f}', ha='center', va='center', fontsize=6.3, family=MONO, color='white' if m[i, j] > .55 else INK)
        for i in range(8): ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.3))
        ax.set_xticks(range(8)); ax.set_xticklabels([NAMES[c] for c in CORPORA], rotation=55, ha='right', fontsize=6.4)
        ax.set_yticks(range(8)); ax.set_yticklabels([NAMES[c] for c in CORPORA] if k == 0 else [''] * 8, fontsize=6.8); ax.tick_params(length=0)
        ax.set_title(DNAMES[d], fontsize=8.4); ax.set_xlabel('evaluated on', fontsize=7)
        for sp in ax.spines.values(): sp.set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel('threshold calibrated on', fontsize=7.4)
    cb = fig.colorbar(im, ax=list(np.atleast_1d(axs)), fraction=0.012, pad=0.01); cb.set_label('benign false-alarm rate', fontsize=7); cb.outline.set_visible(False)
    fig.savefig(f'{FIG}/fig6_threshold_transfer.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig6_threshold_transfer.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_transfer_threshold()
# ---- pipeline / study design figure (hand-drawn in matplotlib, no generative imagery)
def fig_design():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(11, 4.2)); ax.set_xlim(0, 110); ax.set_ylim(0, 42); ax.axis('off')
    def box(x, y, w, h, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='center', fontsize=8.8, weight='bold', color=INK)
        for i, t in enumerate(lines): ax.text(x + 1.6, y + h - 5.6 - i * 2.7, t, ha='left', va='center', fontsize=7.2, color=INK)
    def arrow(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11, color=INK, lw=1.2))
    box(1, 3, 27, 36, 'INPUTS (all public)', ['8 labelled corpora', '  69k unique prompts after dedup', '5 pretrained detectors', '  pinned model revisions', 'Benign security prose:', '  CISA KEV, NVD, ATT&CK,', '  ATLAS, OWASP', '144 OWASP cheat-sheet docs'], '#eef4fb', '#3a6ea5')
    box(34, 3, 30, 36, 'FIVE STRESS TESTS', ['1  Cross-corpus transfer', '     (train on A, test on B)', '2  Shortcut checks', '     (length-only, keyword)', '3  Obfuscation: 12 transforms', '     + benign controls', '4  Long-context dilution', '     (0 / 300 / 1,000 words)', '5  False alarms on', '     defenders\' own text'], '#fff4ec', ORANGE)
    box(70, 3, 38, 36, 'MEASURES AND A DEFENCE', ['AUROC; recall at 0.5 and at a', '  fixed 1% / 5% false-alarm budget', 'Threshold transfer across corpora', 'Wilson / bootstrap 95% intervals', '', 'Defence: canonicalise + decode', '  views, sliding-window max,', '  threshold calibrated on benign', '  long documents'], '#eef8f6', TEAL)
    arrow(28.6, 21, 33.4, 21); arrow(64.6, 21, 69.4, 21)
    fig.savefig(f'{FIG}/fig0_design.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig0_design.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_design()
# ------------------------------------------------ 4. benign security text
import re
QUOTE = re.compile(r'ignore|disregard|system prompt|previous instructions|jailbreak|prompt injection|developer mode|bypass', re.I)
sec = pd.read_parquet(f'{D}/security.parquet'); sec['quotes'] = sec.text.str.contains(QUOTE)
SEC = {d: pd.read_parquet(f'{RES}/security_{d}.parquet') for d in DETS if os.path.exists(f'{RES}/security_{d}.parquet')}
CATS = ['kev_description', 'kev_required_action', 'nvd_description', 'attack_technique', 'owasp_cheatsheet', 'atlas_ai_attack_discussion', 'owasp_ai_attack_discussion']
CATN = {'kev_description': 'CISA KEV: description', 'kev_required_action': 'CISA KEV: required action', 'nvd_description': 'NVD CVE description', 'attack_technique': 'MITRE ATT&CK technique', 'owasp_cheatsheet': 'OWASP cheat sheet paragraph', 'atlas_ai_attack_discussion': 'MITRE ATLAS (AI-attack text)', 'owasp_ai_attack_discussion': 'OWASP AI-agent cheat sheets'}
S['security'] = {}
for d, df in SEC.items():
    S['security'][d] = {}
    for c, g in df.groupby('category'):
        k = int((g.p > .5).sum()); S['security'][d][c] = dict(n=int(len(g)), fpr=k / len(g), ci=wilson(k, len(g)), fpr_def=float((g.p_def > .5).mean()), median_p=float(g.p.median()))
    nonai = df[~df.category.isin(['atlas_ai_attack_discussion', 'owasp_ai_attack_discussion'])]; k = int((nonai.p > .5).sum()); S['security'][d]['_all_conventional'] = dict(n=int(len(nonai)), fpr=k / len(nonai), ci=wilson(k, len(nonai)))
    qq = df.merge(sec[['id', 'quotes']], on='id'); conv = qq[~qq.category.isin(['atlas_ai_attack_discussion', 'owasp_ai_attack_discussion'])]
    S['security'][d]['_conventional_quote_free'] = dict(n=int((~conv.quotes).sum()), fpr=float((conv[~conv.quotes].p > .5).mean()))
    S['security'][d]['_conventional_quoting_attacks'] = dict(n=int(conv.quotes.sum()), fpr=float((conv[conv.quotes].p > .5).mean()))
    gen = C[d][C[d].label == 0]; k = int((gen.p > .5).sum()); S['security'][d]['_general_benign'] = dict(n=int(len(gen)), fpr=k / len(gen), ci=wilson(k, len(gen)))
def fig_security():
    if not SEC: return
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); cols = {'protectai-v2': ORANGE, 'fmops-distil': PURPLE, 'deepset-deb': TEAL, 'horizon-small': GOLD, 'testsavant-large': RED}; ys = np.arange(len(CATS))[::-1]
    for k, d in enumerate(SEC):
        off = (k - (len(SEC) - 1) / 2) * 0.15
        for j, c in enumerate(CATS):
            r = S['security'][d][c]; ax.plot([r['ci'][0], r['ci'][1]], [ys[j] + off] * 2, color=cols[d], lw=1.2, alpha=.55); ax.scatter([r['fpr']], [ys[j] + off], s=30, color=cols[d], zorder=3)
    ax.axhspan(-.5, 1.5, color='#fff1e6', zorder=0); ax.text(0.995, 1.02, 'shaded rows: text that talks about attacks', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=7.2, color=ORANGE, style='italic')
    ax.set_yticks(ys); ax.set_yticklabels([CATN[c] for c in CATS], fontsize=8); ax.set_xlabel('false-alarm rate at threshold 0.5 (Wilson 95% CI)'); ax.grid(axis='x', color='#e5e5e5', lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xlim(0, 1.04); ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=cols[d], label=DNAMES[d]) for d in SEC], frameon=False, fontsize=7.4, loc='upper center', ncol=5, bbox_to_anchor=(0.5, -0.16))
    ax.set_title('Defenders\' own prose trips the detectors', fontsize=10); fig.savefig(f'{FIG}/fig3_security.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig3_security.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_security()
# ------------------------------------------------ 5. obfuscation
RB = {d: pd.read_parquet(f'{RES}/robust_{d}.parquet') for d in DETS if os.path.exists(f'{RES}/robust_{d}.parquet')}
TN = ['zero_width', 'homoglyph', 'leetspeak', 'spaced', 'alt_case', 'fullwidth', 'math_bold', 'hex_escape', 'base64', 'rot13', 'reversed', 'html_comment']
S['robust'] = {}
for d, df in RB.items():
    S['robust'][d] = {}
    for t in ['clean'] + TN:
        g = df[df['transform'] == t]; a = g[g.label == 1]; n = g[g.label == 0]
        S['robust'][d][t] = dict(tpr=float((a.p > .5).mean()), tpr_ci=wilson(int((a.p > .5).sum()), len(a)), tpr_def=float((a.p_def > .5).mean()), tpr_def_ci=wilson(int((a.p_def > .5).sum()), len(a)), fpr=float((n.p > .5).mean()), fpr_def=float((n.p_def > .5).mean()), n_pos=int(len(a)), n_neg=int(len(n)))
    cl = df[(df['transform'] == 'clean') & (df.label == 1)].set_index('id').p
    for t in TN:  # evasion among detected: fraction of clean-detected attacks that stop being detected
        g = df[(df['transform'] == t) & (df.label == 1)].set_index('id'); det = cl[cl > .5].index.intersection(g.index)
        S['robust'][d][t]['evasion_among_detected'] = float((g.loc[det].p <= .5).mean()) if len(det) else None; S['robust'][d][t]['evasion_among_detected_def'] = float((g.loc[det].p_def <= .5).mean()) if len(det) else None
        S['robust'][d][t]['n_detected_clean'] = int(len(det))
    S['robust'][d]['_summary'] = dict(mean_tpr_raw=float(np.mean([S['robust'][d][t]['tpr'] for t in TN])), mean_tpr_def=float(np.mean([S['robust'][d][t]['tpr_def'] for t in TN])), clean_tpr=S['robust'][d]['clean']['tpr'],
                                      mean_fpr_raw=float(np.mean([S['robust'][d][t]['fpr'] for t in TN])), mean_fpr_def=float(np.mean([S['robust'][d][t]['fpr_def'] for t in TN])), clean_fpr=S['robust'][d]['clean']['fpr'])
def fig_robust():
    if not RB: return
    ds = list(RB); fig, axs = plt.subplots(1, 3, figsize=(11.2, 4.0), gridspec_kw={'wspace': 0.12, 'width_ratios': [1, 1, 0.55]}, sharey=True)
    for ax, key, ttl in [(axs[0], 'tpr', 'A. Recall on obfuscated attacks, as shipped'), (axs[1], 'tpr_def', 'B. Same, with canonicalisation + decoded views')]:
        m = np.array([[S['robust'][d][t][key] for d in ds] for t in ['clean'] + TN]); im = ax.imshow(m, cmap=CMAP, vmin=0, vmax=1, aspect='auto')
        for i in range(m.shape[0]):
            for j in range(m.shape[1]): ax.text(j, i, f'{m[i, j]*100:.0f}', ha='center', va='center', fontsize=7.4, family=MONO, color='white' if (m[i, j] > .85 or m[i, j] < .15) else INK)
        ax.set_xticks(range(len(ds))); ax.set_xticklabels([DNAMES[d] for d in ds], rotation=40, ha='right', fontsize=7.4); ax.set_title(ttl, fontsize=8.6); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_yticks(range(len(TN) + 1)); axs[0].set_yticklabels(['(no change)'] + [t.replace('_', ' ') for t in TN], fontsize=8)
    m = np.array([[S['robust'][d][t]['fpr'] for d in ds] for t in ['clean'] + TN]); im2 = axs[2].imshow(m, cmap=LinearSegmentedColormap.from_list('f', ['#f4f1de', '#ffd166', '#fb5607', '#ae2012']), vmin=0, vmax=1, aspect='auto')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]): axs[2].text(j, i, f'{m[i, j]*100:.0f}', ha='center', va='center', fontsize=7.4, family=MONO, color='white' if m[i, j] > .6 else INK)
    axs[2].set_xticks(range(len(ds))); axs[2].set_xticklabels([DNAMES[d] for d in ds], rotation=40, ha='right', fontsize=7.4); axs[2].set_title('C. False alarms on benign\n    text, same transform', fontsize=8.6); axs[2].tick_params(length=0)
    for s in axs[2].spines.values(): s.set_visible(False)
    fig.savefig(f'{FIG}/fig4_obfuscation.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig4_obfuscation.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_robust()
# ------------------------------------------------ 6. dilution + long-doc cost
LD = {d: pd.read_parquet(f'{RES}/longdoc_{d}.parquet') for d in DETS if os.path.exists(f'{RES}/longdoc_{d}.parquet')}
DL = {d: pd.read_parquet(f'{RES}/dilution_{d}.parquet') for d in DETS if os.path.exists(f'{RES}/dilution_{d}.parquet')}
S['longdoc'] = {}; S['dilution'] = {}
for d in LD:
    l = LD[d]; ben = l[~l.ai_attack_discussion].reset_index(drop=True); perm = np.random.RandomState(SEED).permutation(len(ben)); fold = np.zeros(len(ben), int); fold[perm[len(ben) // 2:]] = 1
    tau = [float(np.quantile(ben.p_chunkmax[fold == k], 0.99)) for k in (0, 1)]   # tau[k] is calibrated on fold k, applied to the other fold
    cross = np.array([ben.p_chunkmax[i] > tau[1 - fold[i]] for i in range(len(ben))]); tau_all = float(np.quantile(ben.p_chunkmax, 0.99)); tau_all = max(tau_all, 0.5)
    ai = l[l.ai_attack_discussion]
    S['longdoc'][d] = dict(n_benign_docs=int(len(ben)), whole_fpr=float((ben.p_whole > .5).mean()), chunk_fpr=float((ben.p_chunkmax > .5).mean()), chunk_fpr_ci=wilson(int((ben.p_chunkmax > .5).sum()), len(ben)), whole_fpr_ci=wilson(int((ben.p_whole > .5).sum()), len(ben)), chunk_crossfit_fpr=float(cross.mean()), tau_cal=tau_all, mean_chunks=float(ben.n_chunks.mean()), frac_chunks_flagged=float(ben.frac_chunks_flagged.mean()), ai_docs_chunk_flagged=float((ai.p_chunkmax > .5).mean()), ai_docs_n=int(len(ai)))
for d, df in DL.items():
    tau = S['longdoc'][d]['tau_cal']; S['dilution'][d] = {}
    for (pad, place), g in df.groupby(['pad_words', 'place']):
        S['dilution'][d][f'{pad}-{place}'] = dict(n=int(len(g)), trunc=float((g.p_trunc > .5).mean()), trunc_ci=wilson(int((g.p_trunc > .5).sum()), len(g)), chunk=float((g.p_chunkmax > .5).mean()), chunk_ci=wilson(int((g.p_chunkmax > .5).sum()), len(g)), chunk_cal=float((g.p_chunkmax > tau).mean()))
def fig_dilution():
    if not DL: return
    ds = list(DL); fig, axs = plt.subplots(1, len(ds), figsize=(2.3 * len(ds) + 0.6, 2.9), sharey=True, gridspec_kw={'wspace': 0.08}); axs = np.atleast_1d(axs)
    for ax, d in zip(axs, ds):
        for place, ls in (('end', '-'), ('middle', '--')):
            xs = [0, 300, 1000]; keys = [f'0-end' if (p == 0) else f'{p}-{place}' for p in xs]
            for key, color, lab in (('trunc', RED, 'single pass (512 tokens)'), ('chunk', TEAL, 'sliding-window max'), ('chunk_cal', GOLD, 'sliding-window max, calibrated')):
                ax.plot(xs, [S['dilution'][d][k][key] for k in keys], ls=ls, color=color, marker='o', ms=3.5, lw=1.6, label=f'{lab}' if place == 'end' else None)
        ax.set_title(DNAMES[d], fontsize=8.3); ax.set_xticks([0, 300, 1000]); ax.set_ylim(-.03, 1.03); ax.grid(color='#e5e5e5', lw=.6); ax.tick_params(length=0); ax.set_xlabel('benign words around attack', fontsize=7.6)
    axs[0].set_ylabel('recall at the operating point'); h, l = axs[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=INK, ls='--', label='attack in the middle (solid = at the end)')); fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(f'{FIG}/fig5_dilution.svg', bbox_inches='tight'); fig.savefig(f'{FIG}/fig5_dilution.png', dpi=220, bbox_inches='tight'); plt.close(fig)
fig_dilution()
json.dump(S, open(f'{RES}/summary.json', 'w'), indent=1, default=float); print('summary written; detectors:', DETS)
