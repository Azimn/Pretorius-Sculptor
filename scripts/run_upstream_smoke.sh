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
umask 077
gpu_sampler=
cleanup_gpu() {
    if [[ -n "$gpu_sampler" ]]; then
        kill "$gpu_sampler" 2>/dev/null || true
        wait "$gpu_sampler" 2>/dev/null || true
    fi
}
run_smoke() {
trap cleanup_gpu EXIT
# Remove inherited overrides to reproduce the README defaults.
unset PERSONA_FILE REFERENCE_PERSONAS GENERATOR_BACKEND GENERATOR_BATCH_SIZE \
    SCORER_BATCH_SIZE TOPK_INDICES BASE_MODEL REWRITE_TENSOR_PARALLEL_SIZE \
    REWRITE_MAX_TOKENS REWRITE_MAX_INPUT_LEN REWRITE_TEMPERATURE \
    VLLM_GPU_MEMORY_UTILIZATION VLLM_MAX_MODEL_LEN
cat > "$OUT/settings.txt" <<'SETTINGS'
upstream_revision=7a5d4512a4f63aa329008f7a36c410b95fbcc6d2
model=meta-llama/Llama-3.2-3B-Instruct
scorer=meta-llama/Llama-3.2-3B-Instruct
backend=vllm
rewrite_gpu_ids=0
scorer_gpu_id=0
max_examples=2
train_limit=2
condition_answer=0
generator_batch_size=1
scorer_batch_size=128
rewrite_max_tokens=2048
rewrite_max_input_len=2048
rewrite_temperature=1.0
vllm_gpu_memory_utilization=0.9
vllm_max_model_len=2048
generator_seed=42
scorer_seed=42
mask_export=disabled
SETTINGS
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
python -m pip list --format=json > "$OUT/packages.json"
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
python "$ROOT/scripts/validate_smoke.py" "$OUT/artifacts"
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain)"
echo "Review raw logs and both answers before accepting Gate A."
}

# Use synchronous file redirection so the manifest hashes complete logs.
# The child exits on its first error; the parent always records its status.
set +e
( set -e; run_smoke ) > "$OUT/stdout.log" 2> "$OUT/stderr.log"
status=$?
set -e
printf 'exit_status=%s\nduration_seconds=%s\n' "$status" "$SECONDS" > "$OUT/result.txt"
(
    cd "$OUT"
    find . -type f ! -path './manifest.sha256' -print0 | sort -z | xargs -0 sha256sum > manifest.sha256
)
printf 'Run directory: %s\nExit status: %s\n' "$OUT" "$status"
cat "$OUT/stdout.log"
cat "$OUT/stderr.log" >&2
exit "$status"
