#!/usr/bin/env bash
# Orchestrate the upstream README smoke test without editing upstream source.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN=7a5d4512a4f63aa329008f7a36c410b95fbcc6d2
UPSTREAM="$ROOT/vendor/Persona-Pruner"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/runs/upstream-smoke-$STAMP"
mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "UTC $STAMP"
python - <<'PY'
import sys
import torch
import transformers
import vllm
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("vLLM:", vllm.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("BLOCKED: CUDA required for original README smoke test")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print("GPU:", i, p.name, p.total_memory)
PY
if [[ ! -d "$UPSTREAM/.git" ]]; then
    mkdir -p "$ROOT/vendor"
    git clone https://github.com/jsu-kim/Persona-Pruner.git "$UPSTREAM"
fi
cd "$UPSTREAM"
if [[ -n "$(git status --porcelain)" ]]; then
    echo "BLOCKED: upstream checkout has local changes"; exit 1
fi
git checkout --detach "$PIN"
test "$(git rev-parse HEAD)" = "$PIN"
python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("meta-llama/Llama-3.2-3B-Instruct", "config.json")
print("Hugging Face model config accessible; weight access is verified by the actual run.")
PY
PERSONA_TEXT="Age: 44, sex: Male, location: North America, occupation: financial analyst, lifestyle: disciplined and community-oriented, values long-term planning, practical risk management, financial literacy, health-conscious routines, and meaningful travel, communication style: concise, analytical, warm, and advice-oriented." \
GENERIC_DATA=data/generic_instruction_data.example.json \
REWRITE_MODEL=meta-llama/Llama-3.2-3B-Instruct \
SCORER_MODEL=meta-llama/Llama-3.2-3B-Instruct \
REWRITE_GPU_IDS=0 GPU_ID=0 CONDITION_ANSWER=0 MAX_EXAMPLES=2 TRAIN_LIMIT=2 \
WORK_DIR="$OUT/artifacts" bash scripts/run_custom_persona_pipeline.sh
python - "$OUT/artifacts" <<'PY'
import json, math, hashlib, sys
from pathlib import Path
p=Path(sys.argv[1])
chat=json.loads((p/"chatml/custom.json").read_text())["train"]
scores=json.loads((p/"scores/custom_divergence.json").read_text())
selected=json.loads((p/"selected/custom_top_2.json").read_text())["train"]
assert len(chat)==len(scores)==len(selected)==2
assert all([m["role"] for m in row]==["system","user","assistant"] and row[2]["content"].strip() for row in chat)
assert all(math.isfinite(s["divergence_score"]) for s in scores)
assert {r[1]["content"] for r in chat}=={s["question"] for s in scores}=={r[1]["content"] for r in selected}
for f in sorted(p.rglob("*")):
    if f.is_file():
        print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(p))
print("PASS: upstream data-preparation artifact checks; not mask training or roleplay qualification.")
PY
echo "Review logs and rewrites in $OUT before publishing sanitized evidence."
