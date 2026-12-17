"""Separate real-model CPU experiment. Never qualifies original Gate A."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from scripts.validate_smoke import PERSONA, QUESTIONS

PIN = "7a5d4512a4f63aa329008f7a36c410b95fbcc6d2"
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(out, stage, command, cwd=ROOT):
    with (out / (stage + ".log")).open("w", encoding="utf-8") as log:
        print(json.dumps(command), file=log, flush=True)
        subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed", stage, flush=True)


def validate(out):
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    rewrites = read(out / "rewrites.json")
    chat = read(out / "chatml.json")["train"]
    scores = read(out / "divergence.json")
    selection = read(out / "selected.json")
    require(all(len(x) == 2 for x in (prompts, rewrites, chat, scores, selection["train"])), "two records required per stage")
    for question, prompt, rewrite, row in zip(QUESTIONS, prompts, rewrites, chat):
        require([m["role"] for m in prompt] == ["system", "user"], "prompt roles")
        require("### Persona Description:\n" + PERSONA + "\n\n### User Question:\n" + question + "\n**Task**:" in prompt[1]["content"], "wrong persona or question")
        require("### Original Reference Answer:" not in prompt[1]["content"], "reference answer present")
        require(rewrite["instruction"] == "\n".join(m["content"] for m in prompt), "prompt/rewrite mismatch")
        answer = rewrite["output"].strip()
        require(bool(answer) and answer.casefold() != "[empty output]", "empty model answer")
        require(row == [{"role":"system","content":f"You are roleplaying as a user with this persona: {PERSONA}\nAnswer the question, roleplay as the given persona."},{"role":"user","content":question},{"role":"assistant","content":answer}], "ChatML provenance")
    require({s["question"] for s in scores} == set(QUESTIONS), "wrong scored questions")
    for s in scores:
        d, sim = s["divergence_score"], s["similarity_score"]
        require(math.isfinite(d) and math.isfinite(sim) and math.isclose(sim, 1-d, abs_tol=1e-7), "invalid score")
        require(s["index"] == QUESTIONS.index(s["question"]) and s["target_persona"] == PERSONA, "wrong score provenance")
    require(scores[0]["divergence_score"] >= scores[1]["divergence_score"], "score order")
    by_question = {row[1]["content"]: row for row in chat}
    require(selection["train"] == [by_question[s["question"]] for s in scores], "incorrect selection")
    require(selection["selection_scores"]["train"] == scores and selection["selection_scores"]["unmatched_train_count"] == 0, "incorrect selection provenance")
    dump(out / "validation.json", {"status":"artifact-consistency-pass","original_gate_a":False,"manual_coherence_review":"required","rows":2})


def main(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    status = "failed"
    try:
        import torch
        import transformers
        from huggingface_hub import HfApi, snapshot_download
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        upstream = ROOT / "vendor" / "Persona-Pruner"
        require(subprocess.check_output(["git","rev-parse","HEAD"], cwd=upstream, text=True).strip() == PIN, "wrong upstream pin")
        require(not subprocess.check_output(["git","status","--porcelain"], cwd=upstream, text=True).strip(), "dirty upstream")
        revision = HfApi().model_info(MODEL, token=False).sha
        require(bool(revision), "model revision unavailable")
        dump(out / "settings.json", {"experiment":"ungated CPU variant, not original Gate A","upstream":PIN,"model":MODEL,"model_revision":revision,"backend":"upstream Hugging Face generator","device":"cpu","dtype":"float32","max_new_tokens":128,"temperature":0,"layer_start":5,"layer_end":25,"comparison_personas":10,"scorer_seed":42,"batch_size":1,"python":sys.version,"torch":torch.__version__,"transformers":transformers.__version__,"host":platform.platform()})
        run(out,"packages",[sys.executable,"-m","pip","list","--format=json"])
        model = snapshot_download(MODEL, revision=revision, token=False, allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        config = read(Path(model)/"config.json")
        require(config["num_hidden_layers"] >= 25, "not enough layers for original scoring range")
        dump(out/"model-config.json", config)
        def stage(name, filename, *args):
            run(out,name,[sys.executable,str(upstream/"scripts"/filename),*map(str,args)],cwd=upstream)
        stage("build","build_rewrite_prompts.py","--alpaca-data",upstream/"data/generic_instruction_data.example.json","--persona-text",PERSONA,"--output",out/"prompts.jsonl","--max-examples",2,"--no-condition-answer")
        stage("generate","generate_rewrites_hf.py","--model",model,"--prompts",out/"prompts.jsonl","--output",out/"rewrites.json","--batch-size",1,"--max-new-tokens",128,"--temperature",0,"--dtype","float32","--device","cpu")
        stage("convert","convert_rewrites_to_chatml.py","--rewrites",out/"rewrites.json","--output",out/"chatml.json")
        references = (upstream/"data/personas/alpaca_reference_personas_10.jsonl").read_text(encoding="utf-8")
        (out/"personas.jsonl").write_text(json.dumps(PERSONA)+"\n"+references,encoding="utf-8")
        stage("score","score_persona_divergence.py","--model",model,"--data",out/"chatml.json","--personas",out/"personas.jsonl","--target-persona-idx",0,"--n-compare-personas",10,"--total-personas",11,"--layer-start",5,"--layer-end",25,"--batch-size",1,"--seed",42,"--dtype","float32","--device","cpu","--output",out/"divergence.json")
        stage("select","select_persona_training_data.py","--rewritten-data",out/"chatml.json","--train-scores",out/"divergence.json","--train-limit",2,"--output",out/"selected.json")
        validate(out)
        require(not subprocess.check_output(["git","status","--porcelain"], cwd=upstream, text=True).strip(), "upstream changed")
        status = "artifact-consistency-pass"
    finally:
        dump(out/"result.json", {"status":status,"duration_seconds":round(time.monotonic()-start,3),"original_gate_a":False})
        with (out/"manifest.sha256").open("w") as manifest:
            for p in sorted(out.iterdir()):
                if p.is_file() and p.name != "manifest.sha256":
                    print(hashlib.sha256(p.read_bytes()).hexdigest(), " ", p.name, sep="", file=manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
