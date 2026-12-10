#!/usr/bin/env bash
# Orchestrate the upstream README smoke test without editing upstream source.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN=7a5d4512a4f63aa329008f7a36c410b95fbcc6d2
UPSTREAM="$ROOT/vendor/Persona-Pruner"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ROOT/runs"
OUT="$(mktemp -d "$ROOT/runs/upstream-smoke-$STAMP-XXXXXX")"
SECONDS=0
exec > >(tee "$OUT/stdout.log") 2> >(tee "$OUT/stderr.log" >&2)
gpu_sampler=
finish() {
    local status=$?
    if [[ -n "$gpu_sampler" ]]; then
        kill "$gpu_sampler" 2>/dev/null || true
        wait "$gpu_sampler" 2>/dev/null || true
    fi
    printf 'exit_status=%s\nduration_seconds=%s\n' "$status" "$SECONDS" > "$OUT/result.txt"
}
trap finish EXIT
echo "Run directory: $OUT"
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
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("BLOCKED: CUDA required for original README smoke test")
if (torch.ones(1, device="cuda") + 1).item() != 2:
    raise SystemExit("BLOCKED: CUDA tensor check failed")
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
git -c advice.detachedHead=false checkout --detach "$PIN"
test "$(git rev-parse HEAD)" = "$PIN"
echo "Upstream revision: $PIN"
python - <<'PY'
from huggingface_hub import hf_hub_download
from pathlib import Path
config = Path(hf_hub_download("meta-llama/Llama-3.2-3B-Instruct", "config.json"))
print("Hugging Face config revision:", config.parent.name)
print("Hugging Face model config accessible; weight access is verified by the actual run.")
PY
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,memory.total,memory.used,memory.free \
        --format=csv --loop=1 > "$OUT/gpu-memory.csv" &
    gpu_sampler=$!
fi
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
selection=json.loads((p/"selected/custom_top_2.json").read_text())
selected=selection["train"]
assert len(chat)==len(scores)==len(selected)==2
assert all([m["role"] for m in row]==["system","user","assistant"] and row[2]["content"].strip() for row in chat)
assert all(math.isfinite(s["divergence_score"]) for s in scores)
assert {r[1]["content"] for r in chat}=={s["question"] for s in scores}=={r[1]["content"] for r in selected}
chats_by_question = {row[1]["content"]: row for row in chat}
scores_by_question = {row["question"]: row for row in scores}
assert len(chats_by_question) == 2
assert selected == [chats_by_question[row[1]["content"]] for row in selected]
assert selection["selection_scores"]["train"] == [scores_by_question[row[1]["content"]] for row in selected]
for f in sorted(p.rglob("*")):
    if f.is_file():
        print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(p))
print("PASS: upstream data-preparation artifact checks; not mask training or roleplay qualification.")
PY
echo "Review logs and rewrites in $OUT before publishing sanitized evidence."
