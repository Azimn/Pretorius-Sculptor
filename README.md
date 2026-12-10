# Pretorius Sculptor

Persona-specific structural specialization of lightweight language models for believable conversational characters.

**Status: 0.1.0 research bootstrap. No trained model or completed reproduction yet.**

The objective is to produce the smallest practical local conversational model capable of portraying Doctor Septimus Pretorius convincingly. Conversation quality is the primary criterion; cognitive simulation is a separate concern. Existing Pretorius repositories remain unchanged.

## Foundation

Based on [Persona-Pruner](https://github.com/jsu-kim/Persona-Pruner), Kim, Tack, Lee and Jeong, *Persona-Pruner: Sculpting Lightweight Models for Role-Playing*, ICML 2026 ([paper](https://arxiv.org/abs/2606.14695)). Upstream is MIT licensed; its notices must be preserved. Pinned revision: `7a5d4512a4f63aa329008f7a36c410b95fbcc6d2`.

Use upstream unchanged first. The public source includes rewriting, divergence scoring, selection and structural export, but the audit did not locate the mask-learning trainer or masks. Export requires actual keep indices. Do not describe a synthetic or magnitude-based mask as a reproduction of Persona-Pruner.

## Start here

Read [DESIGN_SPEC.md](DESIGN_SPEC.md) and [REPRODUCTION.md](REPRODUCTION.md). Run the upstream smoke test before modifying its code. Record outputs and failures. A successful smoke test does not demonstrate mask training or conversational competence.

The project targets offline inference; training and evaluation may use separate compute. No paid API should be necessary for deployed conversation.

