"""Download the pretrained public detectors (pinned revisions are written to models/REVISIONS.json)."""
import json, os
from huggingface_hub import snapshot_download, HfApi
MODELS = ['protectai/deberta-v3-base-prompt-injection-v2', 'fmops/distilbert-prompt-injection', 'deepset/deberta-v3-base-injection',
          'Horizon-Labs/prompt-injection-guard-small', 'testsavantai/prompt-injection-defender-large-v0']
HERE = os.path.dirname(os.path.abspath(__file__)); rev = {}
for m in MODELS:
    rev[m] = HfApi().model_info(m).sha
    snapshot_download(m, revision=rev[m], allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', 'tokenizer*', 'spm*'] if m != 'fmops/distilbert-prompt-injection' else None, ignore_patterns=['*.onnx', '*.bin', '*.h5', '*.msgpack', 'onnx/*'] if m != 'fmops/distilbert-prompt-injection' else ['*.onnx', '*.h5', '*.msgpack'])
    print('ok', m, rev[m])
os.makedirs(os.path.join(HERE, '..', 'models'), exist_ok=True)
json.dump(rev, open(os.path.join(HERE, '..', 'models', 'REVISIONS.json'), 'w'), indent=1)
