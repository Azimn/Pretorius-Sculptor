# Upstream execution evidence: 2026-12-09

**Status: PARTIAL PASS; Llama 3.2 3B reproduction is BLOCKED.**

Upstream: jsu-kim/Persona-Pruner at commit 7a5d4512a4f63aa329008f7a36c410b95fbcc6d2.
No upstream code modifications, no replacement language model, no character specialization.

## Runtime preflight (observed)

- Python 3.13.5, PyTorch 2.10.0+cpu; torch.cuda.is_available() = False.
- Transformers and vLLM not installed; Hugging Face Hub installed.
- HF_TOKEN and HUGGING_FACE_HUB_TOKEN not present.
- Git network check returned exit 128: fatal: unable to access 'https://github.com/jsu-kim/Persona-Pruner.git/': Could not resolve host: github.com.
- Retrieved individual upstream source files via GitHub instead. Verified Git blob SHA-1 before running them. No model weights were accessed, no Llama generation was performed.

## Actual execution results

| Stage | Result | Evidence |
| --- | --- | --- |
| Original prompt builder | PASS | 2 records; original two questions preserved; system/user roles; no original reference answer when CONDITION_ANSWER=0. |
| ChatML conversion | PASS, fixture only | 2 conversations; exact system/user/assistant roles; input questions and fixture answer text preserved. |
| Data selector | PASS, fixture only | 1 record selected at limit 1; higher-ranked fixture score retained; exclusion of that question selects the other; score provenance preserved. |
| Structural pruning | NOT RUN | A local transcription of pruning.py failed its blob hash check; execution was intentionally stopped. This is a transfer issue, not a demonstrated upstream bug. |
| Rewrite generation | BLOCKED | CUDA, dependencies, and accessible Llama checkpoint unavailable. |
| Divergence scoring | BLOCKED | Requires Llama model and dependencies. |
| Mask learning | BLOCKED | Trainer absent from audited public release. |
| HF export/reload and evaluation | NOT RUN | No real learned indices or model weights. |

## Verified source blobs (9 files)

```
39d1b04d1221a8bf384ea4b44b5ab9759c993abb persona_pruner/__init__.py
f5c0844695350f94f5aa14fcd3fdcfa81036f3c6 persona_pruner/data_pipeline/__init__.py
804d7da0f9ee26623466704733fa26af050ca3cb persona_pruner/data_pipeline/common.py
6ded41bed68dedd0214eb6b0982f19ee17830f12 persona_pruner/data_pipeline/rewrite.py
a38ca970b1f0515ef15ebba4e6951fb6dcdd35fd data/generic_instruction_data.example.json
072748f6d505cf3f3d11dbd1e2f0a41f10f9d2ec scripts/build_rewrite_prompts.py
10000fc45d12fec23ddddbd3c19b209177bc3ae2 scripts/convert_rewrites_to_chatml.py
53bc7fcb0acdaaa4be8bc84e78a219a6b899db61 persona_pruner/data_pipeline/select.py
fcdf305952772e54a322bf2980ec66a1512f56ee scripts/select_persona_training_data.py
```

## Commands and observed stdout

Run from a verified upstream checkout; the financial analyst persona is the exact description in the upstream README.

```bash
PERSONA_TEXT='Age: 44, sex: Male, location: North America, occupation: financial analyst, lifestyle: disciplined and community-oriented, values long-term planning, practical risk management, financial literacy, health-conscious routines, and meaningful travel, communication style: concise, analytical, warm, and advice-oriented.'
python scripts/build_rewrite_prompts.py --alpaca-data data/generic_instruction_data.example.json --persona-text "$PERSONA_TEXT" --output results/prompts.jsonl --max-examples 2 --no-condition-answer
```

Observed: Wrote 2 rewrite prompts to results/prompts.jsonl.

For independent conversion and selector tests, generate fixtures using the original example answers (not persona rewrites) and synthetic scores. These cannot validate model quality or hidden-state divergence.

```python
import json
from pathlib import Path
rows = [json.loads(line) for line in Path("results/prompts.jsonl").read_text().splitlines()]
source = json.loads(Path("data/generic_instruction_data.example.json").read_text())
assert len(rows) == 2
for i, r in enumerate(rows):
    assert [x["role"] for x in r] == ["system", "user"]
    assert source[i]["instruction"] in r[1]["content"]
    assert "### Original Reference Answer:" not in r[1]["content"]
Path("results/fixture_rewrites.json").write_text(json.dumps([
    {"instruction": r[1]["content"], "output": source[i]["output"]}
    for i, r in enumerate(rows)
]))
```

```bash
python scripts/convert_rewrites_to_chatml.py --rewrites results/fixture_rewrites.json --output results/fixture_chatml.json
```

Observed: Wrote 2 ChatML conversations to results/fixture_chatml.json.

```python
r = json.loads(Path("results/fixture_chatml.json").read_text())["train"]
assert len(r) == 2
for i, t in enumerate(r):
    assert [x["role"] for x in t] == ["system", "user", "assistant"]
    assert t[1]["content"] == source[i]["instruction"]
    assert t[2]["content"] == source[i]["output"]
q = [t[1]["content"] for t in r]
Path("results/fixture_scores.json").write_text(json.dumps([
    {"question": q[1], "divergence_score": 0.9},
    {"question": q[0], "divergence_score": 0.1}
]))
Path("results/fixture_exclude.json").write_text(json.dumps({"questions": [q[1]]}))
```

```bash
python scripts/select_persona_training_data.py --rewritten-data results/fixture_chatml.json --train-scores results/fixture_scores.json --output results/fixture_selected.json --train-limit 1
python scripts/select_persona_training_data.py --rewritten-data results/fixture_chatml.json --train-scores results/fixture_scores.json --output results/fixture_selected_excluded.json --train-limit 1 --exclude-eval-file results/fixture_exclude.json
```

Observed: Wrote 1 train conversations to results/fixture_selected.json.
Observed: Wrote 1 train conversations to results/fixture_selected_excluded.json.

```python
s = json.loads(Path("results/fixture_scores.json").read_text())
for name, i in [("fixture_selected", 0), ("fixture_selected_excluded", 1)]:
    x = json.loads(Path("results/" + name + ".json").read_text())
    assert len(x["train"]) == 1
    assert x["train"][0][1]["content"] == s[i]["question"]
    assert x["selection_scores"]["train"] == [s[i]]
```

All assertions above passed in this run.

## Next gate

Execute the unchanged original README custom-persona smoke test with meta-llama/Llama-3.2-3B-Instruct as both rewriter and scorer on a CUDA-capable machine with the documented environment and authorized checkpoint access. See REPRODUCTION.md. Retain generation logs, real rewritten outputs, divergence scores and selection results. Do not promote this partial pass to full reproduction or begin character specialization. The mask trainer is a distinct remaining blocker.
