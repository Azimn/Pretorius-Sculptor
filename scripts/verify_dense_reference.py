"""Load the original dense checkpoint and retain a reproducible CUDA sanity result."""

import json
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
PROMPT = "What is one practical way to start building an emergency fund?"


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the dense reference check")
    start = time.perf_counter()
    config_path = Path(hf_hub_download(MODEL, "config.json"))
    revision = config_path.parent.name
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, torch_dtype="auto", device_map={"": "cuda:0"}
    ).eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to("cuda:0")

    with torch.inference_mode():
        next_token_logits = model(**inputs).logits[:, -1, :]
        if not torch.isfinite(next_token_logits).all().item():
            raise RuntimeError("Dense reference model returned non-finite logits")
        generated = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    torch.cuda.synchronize()

    answer = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    if not answer.strip():
        raise RuntimeError("Dense reference model returned an empty answer")
    shard_bytes = sum(path.stat().st_size for path in config_path.parent.glob("model*.safetensors"))
    print(json.dumps({
        "model": MODEL,
        "revision": revision,
        "configuration": json.loads(config_path.read_text(encoding="utf-8")),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "safetensors_bytes": shard_bytes,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
        "duration_seconds": time.perf_counter() - start,
        "prompt": PROMPT,
        "answer": answer,
    }, indent=2))


if __name__ == "__main__":
    main()
