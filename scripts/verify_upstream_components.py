"""Exercise unchanged upstream entry points with the two public example records."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor" / "Persona-Pruner"
PERSONA = (
    "Age: 44, sex: Male, location: North America, occupation: financial analyst, "
    "lifestyle: disciplined and community-oriented, values long-term planning, practical "
    "risk management, financial literacy, health-conscious routines, and meaningful travel, "
    "communication style: concise, analytical, warm, and advice-oriented."
)


def run(script, *args):
    env = dict(os.environ, PYTHONPATH=str(UPSTREAM))
    print(script, *args, flush=True)
    subprocess.run([sys.executable, f"scripts/{script}", *map(str, args)],
                   check=True, cwd=UPSTREAM, env=env)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = Path("data/generic_instruction_data.example.json")
    examples = read(UPSTREAM / source)[:2]
    prompts = out / "prompts.jsonl"
    run("build_rewrite_prompts.py", "--alpaca-data", source, "--persona-text", PERSONA,
        "--output", prompts, "--max-examples", 2, "--no-condition-answer")
    messages = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines()]
    assert len(messages) == len(examples) == 2
    for row, example in zip(messages, examples):
        assert [m["role"] for m in row] == ["system", "user"]
        assert example["instruction"] in row[1]["content"]
        assert "### Original Reference Answer:" not in row[1]["content"]

    rewrites = out / "fixture_rewrites.json"
    write(rewrites, [{"instruction": row[1]["content"], "output": example["output"]}
                     for row, example in zip(messages, examples)])
    chatml = out / "fixture_chatml.json"
    run("convert_rewrites_to_chatml.py", "--rewrites", rewrites, "--output", chatml)
    conversations = read(chatml)["train"]
    assert len(conversations) == 2
    for row, example in zip(conversations, examples):
        assert [m["role"] for m in row] == ["system", "user", "assistant"]
        assert row[1]["content"] == example["instruction"]
        assert row[2]["content"] == example["output"]

    scores = out / "fixture_scores.json"
    score_rows = [{"question": conversations[i][1]["content"], "divergence_score": score}
                  for i, score in [(1, 0.9), (0, 0.1)]]
    write(scores, score_rows)
    exclusion = out / "fixture_exclusion.json"
    write(exclusion, {"questions": [score_rows[0]["question"]]})
    for index, args in enumerate([[], ["--exclude-eval-file", exclusion]]):
        selected = out / f"fixture_selected_{index}.json"
        run("select_persona_training_data.py", "--rewritten-data", chatml, "--train-scores",
            scores, "--output", selected, "--train-limit", 1, *args)
        result = read(selected)
        assert result["train"] == [conversations[1 - index]]
        assert result["selection_scores"]["train"] == [score_rows[index]]

    for artifact in sorted(out.iterdir()):
        print(hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact.name)
    print("VERIFIED: prompt construction, fixture ChatML conversion, and fixture selection.")


if __name__ == "__main__":
    main()
