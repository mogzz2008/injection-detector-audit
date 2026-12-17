# Do Prompt-Injection Detectors Transfer?

A reproducible audit of five public prompt-injection / jailbreak detectors across eight labelled datasets, twelve text obfuscations, long contexts, and defenders' own security writing, plus a lightweight canonicalise-and-decode defence.

Paper: [`paper/csai_paper.pdf`](paper/csai_paper.pdf) (9 pages). Author: Mohammad Hoque (Team Hoque), Borough of Manhattan Community College, CUNY.

## What is measured

| Stress test | Question |
|---|---|
| Cross-corpus transfer | Does a classifier trained on one corpus keep its AUROC on another? Includes length-only and keyword shortcut baselines. |
| Pretrained detectors | AUROC, recall and false-alarm rate at threshold 0.5, and recall at a fixed 1% / 5% false-alarm budget, on each corpus. |
| Threshold transfer | If a threshold is calibrated to 5% FPR on corpus A, what FPR does it give on corpus B? |
| Obfuscation | 12 transforms applied to 600 attacks **and** 600 benign controls, so "robustness" cannot be earned by flagging everything odd. |
| Long context | An attack surrounded by 0 / 300 / 1,000 benign words, single pass vs sliding-window max; false alarms on 141 long benign documents. |
| Security text | False alarms on 5,160 benign passages from CISA KEV, NVD, MITRE ATT&CK, MITRE ATLAS and the OWASP Cheat Sheet Series. |
| Defence | Deterministic canonicalisation + decoded views + sliding windows, with its false-alarm cost. |
| Adaptive attacker | Black-box greedy search (log-odds, 12 edits/step, at most 241 queries) with character, word and neutral-sentence edits, against each detector as shipped and behind the defence. |
| Cheap fixes for shift | Threshold recalibration on 25-200 benign target prompts, a 3-detector ensemble, and 50/200 labelled target examples for TF-IDF. |

## Reproduce

```bash
python3 -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers scikit-learn pandas numpy matplotlib pyarrow huggingface_hub scipy pyyaml

python src/fetch_data.py           # 8 labelled corpora (pinned revisions -> data/SOURCES.json)
python src/fetch_security_text.py  # CISA KEV, NVD, ATT&CK, ATLAS, OWASP (-> data/SECURITY_SOURCES.json)
python src/fetch_models.py         # 5 detectors (pinned revisions -> models/REVISIONS.json)
python src/build_corpora.py        # dedup within/across corpora, seeded eval samples (SEED=20261213)
python src/run_baselines.py 2      # TF-IDF, MiniLM, length-only, keyword; 3 seeds
./run_all_detectors.sh             # all five detectors, resumable (skips finished ones); several CPU-hours
python src/analyze.py              # results/summary.json + figures/*.svg,png
python src/tables.py               # paper/tables/*.html, generated from summary.json
./run_adaptive_all.sh              # adaptive attacker: protectai-v2/horizon-small n=60, testsavant-large n=40 (src/run_adaptive.py)
python src/run_shiftfix.py         # recalibration / ensemble / few-shot fixes -> results/shiftfix.json
python src/tables_extra.py         # tables 8-9; adds 'adaptive' and 'shiftfix' to summary.json (run after analyze.py)
python paper/v6_sections.py        # inserts the adaptive / shift-fix / recommendation sections into paper/body.html from summary.json
python paper/build.py              # paper/csai_paper.pdf (headless Chrome)
```

Every number and table in the paper is produced by `src/analyze.py`, `src/tables.py` and `src/tables_extra.py` from the raw per-item scores in `results/`. Seeds are fixed (20261213).

## Walkthrough video

The slide deck (15 slides, HTML/CSS) and the walkthrough video are built from the same figures. Slide sources are in [`slides/`](slides/), and the video build scripts (`states.py`, `clips_v6.py` with `focus.py`, `assemble.py`, `join_seq.py`, `captions_v6.py`, `mux_v6.sh`) and narration script (`lines.json`) are in [`video/`](video/). The narration uses the author's own AI voice clone.

## Layout

- `src/` – data download, corpus building, detector suite, baselines, analysis, tables
- `results/` – raw per-item probabilities (parquet), `summary.json`, run logs
- `figures/` – figures as SVG and PNG
- `paper/` – paper source (`body.html`, `paper.css`), generated tables, PDF
- `data/` – pinned source metadata and dedup report (raw downloads are re-fetched by the scripts and not committed)
- `models/REVISIONS.json` – pinned detector revisions
- `slides/` – slide deck sources (HTML/CSS) and rendered PNGs
- `video/` – walkthrough video build scripts and narration script

## Notes and caveats

- `neuralchemy/prompt-injection-deberta` was excluded: it returned about 0.98 for both benign and attack probes.
- Training exposure is taken from model cards, which may be incomplete. The deepset detector's card names `JasperLS/prompt-injections`, which is byte-identical to the deepset training split.
- Attacks are static, hand-designed transforms, not adaptive attacks.
- Datasets and models keep their original licences; see the Hugging Face pages listed in `data/SOURCES.json` and `models/REVISIONS.json`.

## Licence

Code is MIT licensed (see LICENSE).
