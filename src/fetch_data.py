"""Download every public dataset used in the study into data/raw (pinned to the revision hashes in data/SOURCES.json)."""
import json, os, sys
from huggingface_hub import hf_hub_download, HfApi
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, '..', 'data', 'raw'); os.makedirs(RAW, exist_ok=True)
FILES = {
 'deepset/prompt-injections': ['data/train-00000-of-00001-9564e8b05b4757ab.parquet', 'data/test-00000-of-00001-701d16158af87368.parquet'],
 'xTRam1/safe-guard-prompt-injection': ['data/train-00000-of-00001.parquet', 'data/test-00000-of-00001.parquet'],
 'neuralchemy/Prompt-injection-dataset': ['core/train-00000-of-00001.parquet', 'core/validation-00000-of-00001.parquet', 'core/test-00000-of-00001.parquet'],
 'jackhhao/jailbreak-classification': ['default/jailbreak_dataset_train.csv', 'default/jailbreak_dataset_test.csv'],
 'S-Labs/prompt-injection-dataset': ['data/train.csv', 'data/validation.csv', 'data/test.csv'],
 'reshabhs/SPML_Chatbot_Prompt_Injection': ['spml_prompt_injection.csv'],
 'TrustAIRLab/in-the-wild-jailbreak-prompts': ['jailbreak_2023_12_25/train-00000-of-00001.parquet', 'regular_2023_12_25/train-00000-of-00001.parquet'],
 'yanismiraoui/prompt_injections': ['prompt_injections.csv'],
 'wambosec/prompt-injections': ['data/train-00000-of-00001.parquet', 'data/test-00000-of-00001.parquet'],
 'Lakera/mosscap_prompt_injection': ['data/test-00000-of-00001-06acab2d6a2bcf9f.parquet'],
}
api = HfApi(); src = {}
for repo, files in FILES.items():
    info = api.dataset_info(repo); src[repo] = {'revision': info.sha, 'files': files}
    for f in files:
        p = hf_hub_download(repo, f, repo_type='dataset', local_dir=os.path.join(RAW, repo.replace('/', '__')))
        print('ok', repo, f, os.path.getsize(p))
json.dump(src, open(os.path.join(HERE, '..', 'data', 'SOURCES.json'), 'w'), indent=1)
