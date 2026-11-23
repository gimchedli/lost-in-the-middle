#!/usr/bin/env python3
"""Run and summarize the supplied Qwen QA position experiments."""
import argparse
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B']
POSITIONS = {10: [0, 4, 9], 20: [0, 4, 9, 14, 19], 30: [0, 4, 9, 14, 19, 24, 29]}


def read_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='qa_predictions/qwen35-experiment')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--documents', nargs='+', type=int, choices=POSITIONS, default=list(POSITIONS))
    parser.add_argument('--limit', type=int, help='Use only the first N examples per condition')
    parser.add_argument('--max-prompt-length', type=int, default=32768)
    parser.add_argument('--resume', action='store_true', help='Reuse complete prediction and score files')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in args.models:
        for count in args.documents:
            for gold in POSITIONS[count]:
                source = ROOT / f'qa_data/{count}_total_documents/nq-open-{count}_total_documents_gold_at_{gold}.jsonl.gz'
                with gzip.open(source, 'rt', encoding='utf-8') as stream:
                    expected = sum(1 for _ in stream)
                if args.limit:
                    expected = min(expected, args.limit)
                name = f'{model.split("/")[-1]}-{count}docs-position{gold + 1}'
                prediction = output / (name + '.jsonl')
                scored = output / (name + '-scored.jsonl')
                print(f'\nRunning {model}: {count} documents, answer at position {gold + 1}; {expected} questions', flush=True)
                if (prediction.exists() or scored.exists()) and not args.resume:
                    raise FileExistsError(f'Output already exists: {prediction} or {scored}. Use --resume or a new --output-dir.')
                if not prediction.exists():
                    command = [sys.executable, str(ROOT / 'scripts/get_qa_responses_from_qwen.py'),
                               '--input-path', str(source), '--model', model, '--output-path', str(prediction),
                               '--max-prompt-length', str(args.max_prompt_length), '--max-new-tokens', '100']
                    if args.limit:
                        command += ['--limit', str(args.limit)]
                    subprocess.run(command, cwd=ROOT, check=True)
                rows = read_jsonl(prediction)
                if len(rows) != expected or any(row.get('model') != model for row in rows):
                    raise RuntimeError(f'{prediction} is incomplete or mismatched (expected {expected} predictions, found {len(rows)}). Move it elsewhere before resuming.')
                if not scored.exists():
                    subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate_qa_responses.py'),
                                    '--input-path', str(prediction), '--output-path', str(scored)], cwd=ROOT, check=True)
                scored_rows = read_jsonl(scored)
                if len(scored_rows) != expected:
                    raise RuntimeError(f'{scored}: unexpected number of scores')
                accuracy = sum(row['metric_best_subspan_em'] for row in scored_rows) / expected
                summary.append({'model': model, 'documents': count, 'position': gold + 1,
                                'gold_index': gold, 'examples': expected, 'accuracy': accuracy})
                with open(output / 'summary.csv', 'w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
                    writer.writeheader()
                    writer.writerows(summary)
                print(f'Accuracy: {accuracy:.4f}; summary updated in {output / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
