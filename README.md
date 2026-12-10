# Pretorius Sculptor

Persona-specific structural specialization of lightweight language models for believable conversational characters.

**Status: 0.1.1 partial upstream validation. Local component and synthetic pruning checks passed. The Llama 3.2 3B smoke test remains blocked.**

The objective is to produce the smallest practical local conversational model capable of portraying Doctor Septimus Pretorius convincingly. Conversation quality is the primary criterion; cognitive simulation is a separate concern. Existing Pretorius repositories remain unchanged.

## Foundation

Based on [Persona-Pruner](https://github.com/jsu-kim/Persona-Pruner), Kim, Tack, Lee and Jeong, *Persona-Pruner: Sculpting Lightweight Models for Role-Playing*, ICML 2026 ([paper](https://arxiv.org/abs/2606.14695)). Upstream is MIT licensed; its notices must be preserved. Pinned revision: `7a5d4512a4f63aa329008f7a36c410b95fbcc6d2`.

Use upstream unchanged first. The public source includes rewriting, divergence scoring, selection and structural export, but the audit did not locate the mask-learning trainer or masks. Export requires actual keep indices. Do not describe a synthetic or magnitude-based mask as a reproduction of Persona-Pruner.

## Start here

Read [NEXT_STEPS.md](NEXT_STEPS.md), [DESIGN_SPEC.md](DESIGN_SPEC.md) and [REPRODUCTION.md](REPRODUCTION.md). The [initial execution report](evidence/2026-12-09-upstream-preflight.md) records the prior component-level tests and limitations. On an authorized CUDA workstation, follow the reproduction setup and run `bash scripts/run_upstream_smoke.sh` from this repository. The [local reproduction report](evidence/2026-12-10-local-wsl.md) records the executed checks and current blocker. The [mask release audit](evidence/2026-12-10-mask-release-audit.md) documents the independent search for the trainer and keep indices. Track the active gate in [issue #1](https://github.com/Azimn/Pretorius-Sculptor/issues/1). Run the upstream smoke test before modifying its code. Record outputs and failures. A successful smoke test does not demonstrate mask training or conversational competence.

The project targets offline inference; training and evaluation may use separate compute. No paid API should be necessary for deployed conversation.

