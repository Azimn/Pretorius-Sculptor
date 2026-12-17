"""Synthetic controls for the validator only. Never Gate A evidence."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from scripts.validate_smoke import MODEL, PERSONA, QUESTIONS, validate


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        prompts, rewrites, chat, scores = [], [], [], []
        for i, q in enumerate(QUESTIONS):
            p = [{'role': 'system', 'content': 'Synthetic test only'}, {'role': 'user', 'content': f'### Persona Description:\n{PERSONA}\n\n### User Question:\n{q}\n**Task**: Answer.'}]
            answer = f'Synthetic answer {i}'
            prompts.append(p)
            rewrites.append({'instruction': '\n'.join(m['content'] for m in p)+'\n', 'output': answer, 'generator': MODEL})
            chat.append([{'role': 'system', 'content': f'You are roleplaying as a user with this persona: {PERSONA}\nAnswer the question, roleplay as the given persona.'}, {'role': 'user', 'content': q}, {'role': 'assistant', 'content': answer}])
            scores.append({'index': i, 'question': q, 'target_persona': PERSONA, 'divergence_score': .5-i*.25, 'similarity_score': .5+i*.25})
        self.files = {'prompts/custom.jsonl': prompts, 'rewrites/custom.json': rewrites, 'chatml/custom.json': {'train': chat}, 'scores/custom_divergence.json': scores, 'selected/custom_top_2.json': {'train': copy.deepcopy(chat), 'selection_scores': {'train': copy.deepcopy(scores), 'unmatched_train_count': 0}}}

    def write(self):
        for name, obj in self.files.items():
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('\n'.join(map(json.dumps, obj)) if name.endswith('jsonl') else json.dumps(obj), encoding='utf-8')

    def test_positive(self):
        self.write()
        validate(self.root)

    def test_negative_controls(self):
        original = copy.deepcopy(self.files)
        cases = [
            ('placeholder', lambda f: f['rewrites/custom.json'][0].update(output='[Empty Output]')),
            ('whitespace', lambda f: f['rewrites/custom.json'][0].update(output='   ')),
            ('wrong generator', lambda f: f['rewrites/custom.json'][0].update(generator='another-model')),
            ('wrong prompt', lambda f: f['prompts/custom.jsonl'][0][1].update(content='wrong question')),
            ('mismatched answer', lambda f: f['chatml/custom.json']['train'][0][2].update(content='different')),
            ('nan', lambda f: f['scores/custom_divergence.json'][0].update(divergence_score=float('nan'))),
            ('wrong score index', lambda f: f['scores/custom_divergence.json'][0].update(index=1)),
            ('wrong persona', lambda f: f['scores/custom_divergence.json'][0].update(target_persona='wrong')),
            ('wrong similarity', lambda f: f['scores/custom_divergence.json'][0].update(similarity_score=.1)),
            ('reversed score order', lambda f: f['scores/custom_divergence.json'].reverse()),
            ('reversed selection', lambda f: f['selected/custom_top_2.json']['train'].reverse()),
            ('duplicate selection', lambda f: f['selected/custom_top_2.json']['train'].__setitem__(1, f['selected/custom_top_2.json']['train'][0])),
            ('wrong selection score', lambda f: f['selected/custom_top_2.json']['selection_scores']['train'][0].update(divergence_score=.2)),
            ('missing rewrite', lambda f: f['rewrites/custom.json'].pop()),
        ]
        for name, mutate in cases:
            with self.subTest(name=name):
                self.files = copy.deepcopy(original)
                mutate(self.files)
                self.write()
                with self.assertRaises(ValueError):
                    validate(self.root)


if __name__ == '__main__':
    unittest.main()
