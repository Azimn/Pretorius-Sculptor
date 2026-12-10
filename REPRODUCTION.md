# Upstream reproduction protocol

## 0. Requirements
Use a Linux CUDA environment or WSL2 with a compatible NVIDIA GPU, Python and Conda. Verify model license and gated access. The default upstream environment targets CUDA 12.8 and PyTorch 2.8+. The research-scale rewrite model is much larger than the smoke-test model; do not assume laptop compatibility. Never commit HF_TOKEN or API keys.

## 1. Checkout
```bash
git clone https://github.com/jsu-kim/Persona-Pruner.git vendor/Persona-Pruner
cd vendor/Persona-Pruner
git checkout --detach 7a5d4512a4f63aa329008f7a36c410b95fbcc6d2
git status --short
conda env create -f environment.yml
conda activate persona-pruner
```

## 2. Original custom-persona smoke test
From the Sculptor root in the activated environment, first verify the dense checkpoint, then run the wrapper:

```bash
mkdir -p runs
python scripts/verify_dense_reference.py > runs/dense-reference.json 2> runs/dense-reference.stderr.log
bash scripts/run_upstream_smoke.sh
```

The wrapper records separate stdout and stderr, exit status and duration. Once model access succeeds, it also samples device-wide GPU memory once per second. Preserve the run directory to review the upstream stage logs and artifacts. On Windows, clone the vendor checkout from WSL so upstream shell scripts retain LF line endings.

The wrapper uses the example from the upstream README:
```bash
PERSONA_TEXT="Age: 44, sex: Male, location: North America, occupation: financial analyst, lifestyle: disciplined and community-oriented, values long-term planning, practical risk management, financial literacy, health-conscious routines, and meaningful travel, communication style: concise, analytical, warm, and advice-oriented." \
GENERIC_DATA=data/generic_instruction_data.example.json \
REWRITE_MODEL=meta-llama/Llama-3.2-3B-Instruct \
SCORER_MODEL=meta-llama/Llama-3.2-3B-Instruct \
REWRITE_GPU_IDS=0 GPU_ID=0 CONDITION_ANSWER=0 MAX_EXAMPLES=2 TRAIN_LIMIT=2 \
bash scripts/run_custom_persona_pipeline.sh
```
Inspect prompts, rewrites, ChatML, scores, selected records and logs under runs/custom_persona. Record exact GPU, environment, seed where available, exit code and artifacts. This checks data preparation only.

## 3. Mask training blocker
The audited source exports structurally pruned weights from supplied keep indices, but does not expose the mask optimizer or include pretrained keep indices. Seek the authors' implementation first. For Llama 3.2 3B at 25% FFN pruning, expected keep-index shape is [28, 6144]. Validate integer bounds and uniqueness per layer. Do not use random indices as a substitute for learned indices, except as an explicitly labeled control.

Once real indices exist:
```bash
python scripts/export_pruned_model.py --base-model meta-llama/Llama-3.2-3B-Instruct --topk-indices /path/to/learned_indices.pt --output-dir exports/reference --dtype bf16
```
Reload and verify model shapes and generation before using upstream evaluation. Upstream judge requires an API key; offline evaluation is a separate option. Preserve original benchmark and note any deviations.

## 4. Evidence
A smoke test, export test and mask-learning reproduction are separate milestones. Record failed attempts and exact upstream revision. See the [local reproduction report](evidence/2026-12-10-local-wsl.md) for executed checks and current blockers.
