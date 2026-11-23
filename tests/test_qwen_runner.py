import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')
pytest.importorskip('xopen')

spec = importlib.util.spec_from_file_location('qwen_runner', Path(__file__).parents[1] / 'scripts/get_qa_responses_from_qwen.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_qwen_runner_output_matches_qa_scorer(tmp_path, monkeypatch):
    from lost_in_the_middle.metrics import best_subspan_em

    class Tokenizer:
        eos_token = '<eos>'
        def __call__(self, prompt, **kwargs):
            return {'input_ids': [1, 2, 3]}
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['enable_thinking'] is False
            return messages[0]['content']

    tokenizer = Tokenizer()
    monkeypatch.setattr(runner.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    monkeypatch.setattr(runner, 'load_qwen_model', lambda name: (object(), tokenizer))
    monkeypatch.setattr(runner.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(runner, 'generate_qwen_response', lambda *a: 'Wilhelm Conrad Röntgen')
    example = {'question': 'who got the first nobel prize in physics', 'answers': ['Wilhelm Conrad Röntgen'],
               'ctxs': [{'title': 'Nobel', 'text': 'Wilhelm Conrad Röntgen won.', 'isgold': True}]}
    source = tmp_path / 'input.jsonl.gz'
    with gzip.open(source, 'wt', encoding='utf-8') as f:
        f.write(json.dumps(example) + '\n')
    for closedbook in (False, True):
        output = tmp_path / ('closed.jsonl.gz' if closedbook else 'oracle.jsonl.gz')
        runner.main(str(source), 'Qwen/Qwen3.5-0.8B', 0.0, 1.0, closedbook, False, False, False, 1, 100, 4096, None, str(output), 1)
        with gzip.open(output, 'rt', encoding='utf-8') as f:
            result = json.loads(f.readline())
            assert f.readline() == ''
        assert best_subspan_em(result['model_answer'], result['answers']) == 1.0
        assert len(result['model_documents']) == (0 if closedbook else 1)


def test_resume_existing_predictions(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token = '<eos>'
        def __call__(self, prompt, **kwargs):
            return {'input_ids': [1]}
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]['content']
    tokenizer = Tokenizer()
    monkeypatch.setattr(runner.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    monkeypatch.setattr(runner, 'load_qwen_model', lambda name: (object(), tokenizer))
    monkeypatch.setattr(runner.torch.cuda, 'is_available', lambda: True)
    calls = []
    monkeypatch.setattr(runner, 'generate_qwen_response', lambda *a: calls.append(1) or 'answer')
    examples = [{'question': f'question {i}', 'answers': ['answer'], 'ctxs': [{'title': 'title', 'text': 'answer', 'isgold': True}]} for i in range(2)]
    source, output = tmp_path / 'input.jsonl.gz', tmp_path / 'predictions.jsonl'
    with gzip.open(source, 'wt', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')
    args = (str(source), 'Qwen/Qwen3.5-2B', 0.0, 1.0, False, False, False, False, 1, 100, 4096, None, str(output))
    runner.main(*args, 1)
    runner.main(*args, 2, True)
    assert len(calls) == 2
    assert len(output.read_text(encoding='utf-8').splitlines()) == 2
    runner.main(*args, 2, True)
    assert len(calls) == 2
    with pytest.raises(ValueError, match='does not match'):
        runner.main(str(source), 'Qwen/Qwen3.5-4B', *args[2:], 2, True)
