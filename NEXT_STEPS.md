# Next steps | 2026-12-10

Gate A remains open. The pinned upstream source is available and the local RTX 5080 Laptop GPU is visible inside WSL2. Prompt construction, fixture conversion and selection, and synthetic projection slicing have been executed successfully. For the precise installation and Hugging Face access state, see [local evidence](evidence/2026-12-10-local-wsl.md). The [mask release audit](evidence/2026-12-10-mask-release-audit.md) records the independent Gate B findings.

## Gate A: execute original upstream (active)
Run on the local NVIDIA workstation (Linux or WSL2), or a permitted CUDA host. First check driver, VRAM, available disk, Python/PyTorch, CUDA and authorized access to meta-llama/Llama-3.2-3B-Instruct. Request Meta access through Hugging Face if required; never commit tokens. Use the original environment from REPRODUCTION.md and the pinned revision. The wrapper scripts/run_upstream_smoke.sh orchestrates the exact two-example README run and collects output; it does not change upstream files. Run with the original financial analyst persona. Do not substitute another model, fallback fixtures, a reduced-precision variant or changed backend and call it the original reproduction. If adapting for hardware, record a separate variant.

Acceptance: pinned clean checkout, process exit zero, two actual nonempty model-generated rewrites, two ChatML conversations, two finite divergence scores for the same questions and two selected records. Retain stdout, stderr, upstream logs, environment versions, GPU and artifact hashes. Review generated answers for coherence and character alignment. A successful run qualifies data preparation only.

## Gate B: obtain learned-mask implementation (parallel)
Inspect upstream branches, tags, releases and cited companion code for an optimizer/checkpoints; request the authors' implementation if absent. Confirm license and exact method. No claim of learned-mask reproduction until real trained indices exist. If author code cannot be obtained, propose a separately labeled paper reconstruction for approval, with citations, frozen backbone and controls. Do not use arbitrary keep indices as learned masks.

Acceptance: actual reference-persona mask training or author-supplied provenance, per-layer integer keep indices, uniqueness and valid bounds, shape [28, 6144] at 25% FFN pruning on Llama 3.2 3B. Record hyperparameters, seed, model revision and mask hash.

## Gate C: demonstrate structural pruning and export
Run original prune/export code with real learned indices. Compare dense, random-mask control and learned-mask conditions at identical widths. Verify up/gate/down tensor dimensions, exact retained weight mapping, changed config, reload, finite logits, generation and actual parameter count. A small synthetic torch test may qualify the mechanics independently but cannot establish roleplay. Keep training and evaluation data separate.

Acceptance: reloadable full checkpoint with verified dimensions and generation; original-model and pruned-model outputs on the same held-out reference persona prompts. No model weights need be committed.

## Gate D: reference persona conversational qualification
Evaluate the dense model and pruned model using upstream single-turn benchmark plus a fixed multi-turn suite, with complete transcripts and measured resource use. Use blind human ratings or a documented evaluator; API-free evaluation is acceptable as a separately labeled method. Define noninferiority threshold before testing (proposed: no greater than 5 points out of 100 average loss on comprehension and naturalness, no repeated fallback loops, report confidence/limitations). This is a proposed engineering threshold, not a paper result.

Acceptance: real multi-turn conversation and measured quality, memory and latency comparison. Record failures; no promotion based only on persona score.

## Gate E: Pretorius specialization
Only after A-D, curate rights-cleared Pretorius calibration data, hold out conversation scenarios, establish dense character baseline, learn masks and compare at identical compute/width. Start with 500 examples, scale only when measured benefit warrants it. Evaluate recovery training and quantization separately. No cognitive architecture changes until the standalone conversational model qualifies.

## Immediate priority
Obtain authorized access to the original Hugging Face repository from the WSL session. Verify the environment imports and a CUDA operation, then run the dense reference check followed by the original two-example pipeline as described in REPRODUCTION.md.
