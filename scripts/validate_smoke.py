"""Validate artifact consistency, not proof of model execution or answer quality."""
import argparse
import json
import math
from pathlib import Path

MODEL = 'meta-llama/Llama-3.2-3B-Instruct'
PERSONA = ('Age: 44, sex: Male, location: North America, occupation: financial analyst, '
           'lifestyle: disciplined and community-oriented, values long-term planning, '
           'practical risk management, financial literacy, health-conscious routines, '
           'and meaningful travel, communication style: concise, analytical, warm, and advice-oriented.')
QUESTIONS = ['Explain why stocks are a good form of investment.',
             'Give three tips for staying healthy.']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(root):
    prompts = [json.loads(line) for line in (root / 'prompts/custom.jsonl').read_text(encoding='utf-8').splitlines()]
    rewrites = read(root / 'rewrites/custom.json')
    chat = read(root / 'chatml/custom.json')['train']
    scores = read(root / 'scores/custom_divergence.json')
    selection = read(root / 'selected/custom_top_2.json')
    selected = selection['train']
    require(all(len(rows) == 2 for rows in (prompts, rewrites, chat, scores, selected)), 'expected two records at each stage')
    by_question = {}
    for question, prompt, rewrite, row in zip(QUESTIONS, prompts, rewrites, chat):
        require([m['role'] for m in prompt] == ['system', 'user'], 'invalid prompt roles')
        require(f'### Persona Description:\n{PERSONA}\n\n### User Question:\n{question}\n**Task**:' in prompt[1]['content'], 'wrong persona or input question')
        require('### Original Reference Answer:' not in prompt[1]['content'], 'reference answer leaked')
        require(rewrite['instruction'] == '\n'.join(m['content'] for m in prompt) + '\n', 'rewrite/prompt mismatch')
        require(rewrite['generator'] == MODEL, 'unexpected generator label')
        answer = rewrite['output']
        require(isinstance(answer, str) and bool(answer.strip()) and answer.strip().casefold() != '[empty output]', 'empty or placeholder rewrite')
        expected = [{'role': 'system', 'content': f'You are roleplaying as a user with this persona: {PERSONA}\nAnswer the question, roleplay as the given persona.'},
                    {'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer.strip()}]
        require(row == expected, 'ChatML does not exactly preserve rewrite')
        by_question[question] = row
    require({s['question'] for s in scores} == set(QUESTIONS), 'wrong or duplicate scored questions')
    for s in scores:
        require(type(s['index']) is int and s['index'] == QUESTIONS.index(s['question']), 'incorrect score index')
        require(s['target_persona'] == PERSONA, 'incorrect scorer persona')
        d, sim = s['divergence_score'], s['similarity_score']
        require(finite(d) and finite(sim) and math.isclose(sim, 1-d, abs_tol=1e-7), 'invalid divergence/similarity')
    require(scores[0]['divergence_score'] >= scores[1]['divergence_score'], 'scores not sorted descending')
    require(selected == [by_question[s['question']] for s in scores], 'incorrect selection or order')
    require(selection['selection_scores']['train'] == scores, 'selection score provenance mismatch')
    require(selection['selection_scores']['unmatched_train_count'] == 0, 'unmatched training records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path)
    args = parser.parse_args()
    validate(args.artifacts)
    print('PASS: artifact consistency only; real execution provenance and manual answer review still required.')
