# Design specification

## Purpose
Build a specialized, locally deployable model for natural conversation as Doctor Septimus Pretorius. Reuse working upstream components rather than replacing them. This is not a consciousness experiment. Keep standalone language quality distinct from later integration with MINIMUS and Conversational Commons.

## Experimental sequence
1. Run original Persona-Pruner at the pinned revision without modifications. Save logs, environment and outputs.
2. Obtain the mask optimizer from upstream or an existing compatible implementation. If unavailable, document a faithful paper-based implementation separately and label it a reconstruction.
3. Use Llama-3.2-3B-Instruct as the reproduction backbone. Compare unpruned, random-mask, conventional-pruning and learned-mask conditions at equal FFN widths. Match data, prompts and decoding. Evaluate before and after recovery training; include dense recovery-trained control.
4. Start with 500 character examples, grow to 5,000 and then 20,000 if justified. Use upstream rewriting and selection. Keep held-out dialogue scenarios out of calibration and training. Record sources and permissions. Do not publish private material.
5. Sweep 10%, 25%, 40% and 50% FFN removal, using widths supported by target architecture. Measure actual parameter counts, model bytes, RAM/VRAM, prefill and decode speed. Only progress toward smaller backbones (Llama 1B, SmolLM2 360M, 135M) if dense baselines demonstrate usable conversation; these are experimental extensions.
6. Verify structural export, tokenizer/config consistency, reload and generation. Test GGUF conversion and CPU/GPU inference separately; quantization follows full-precision evaluation.

## Character data
Provisional balance: everyday conversation 25%, science 15%, values 15%, multi-turn context 15%, relationships 10%, identity/history 10%, repair 5%, uncertainty 5%. Prioritize actual contextual responses over theatrical speeches. Use appropriate rights-cleared data. Do not confuse rewriting with mask optimization.

## Evaluation
Use identical held-out conversations, including 30-50-turn sessions, interruptions, everyday requests, referent resolution, misunderstandings and topic changes. Retain unedited transcripts. Proposed rubric: comprehension 25%, natural flow 25%, fidelity 20%, consistency 15%, variety 10%, repair 5%. Human blind ratings and repeatable automated metrics should be reported separately. PARRY is a historical conversational reference, not a direct compression baseline.

Before promotion, require a real local checkpoint, successful reload, nonempty coherent turns, demonstrated context tracking, no persistent fallback loops, measured memory and latency, and comparable results against the dense baseline. Set quantitative noninferiority margins before evaluating the held-out set. Report failures, not just averages.

## Integration
Only after qualification connect the language component to existing cognition and conversation systems. MINIMUS owns beliefs, memory, goals and commitments; authoritative world state owns facts; Sculptor realizes dialogue. Do not introduce a parallel cognitive system or fabricate world facts.

## Current limitations
No training, benchmark, export or inference run verified yet. The public upstream mask-learning trainer and masks were not found in the audited revision. A 25% FFN width reduction is not a 25% whole-model reduction. Persona fidelity is not evidence of a persistent self. The project is public; private character datasets are excluded until rights and disclosure are reviewed.
