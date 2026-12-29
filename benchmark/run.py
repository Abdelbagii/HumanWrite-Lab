"""Generate outputs, then prepare a blind comparison with manually supplied outputs."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import ChatProvider, rewrite

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def read_csv(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(file, rows, fields):
    with file.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['generate', 'blind', 'score'])
    p.add_argument('--model', default=os.getenv('HUMANWRITE_MODEL', ''))
    p.add_argument('--base-url', default=os.getenv('HUMANWRITE_BASE_URL', 'http://localhost:11434/v1'))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    samples = json.loads((HERE / 'samples.json').read_text(encoding='utf-8'))
    if args.action == 'generate':
        provider = ChatProvider(args.base_url, args.model, os.getenv('HUMANWRITE_API_KEY', '')) if args.model else None
        rows = []
        for sample in samples:
            result = rewrite(sample['text'], provider=provider)
            rows.append({'id': sample['id'], 'source': sample['text'], 'output': result.text,
                         'engine': result.provider, 'status': result.status, 'warnings': '; '.join(result.warnings),
                         'edit_rate': result.metrics['word_edit_ratio']})
        write_csv(OUT / 'our_outputs.csv', rows, list(rows[0]))
        external = OUT / 'external_outputs.csv'
        if not external.exists():
            write_csv(external, [{'id': s['id'], 'source': s['text'], 'output': ''} for s in samples], ['id', 'source', 'output'])
        print(f'Generated {len(rows)} outputs using {rows[0]["engine"]}. Fill external_outputs.csv manually.')
    elif args.action == 'blind':
        ours = {r['id']: r for r in read_csv(OUT / 'our_outputs.csv')}
        other = {r['id']: r['output'] for r in read_csv(OUT / 'external_outputs.csv') if r['output'].strip()}
        rng = random.Random(42)
        blind, key = [], []
        for s in samples:
            i = s['id']
            if i not in ours or i not in other:
                continue
            a, b = [(ours[i]['output'], 'ours'), (other[i], 'external')]
            if rng.random() < .5:
                a, b = b, a
            row = {'id': i, 'source': s['text'], 'A': a[0], 'B': b[0]}
            for variant in ('A', 'B'):
                for dimension in ('naturalness', 'meaning', 'grammar', 'readability'):
                    row[f'{variant}_{dimension}'] = ''
            blind.append(row)
            key.append({'id': i, 'A': a[1], 'B': b[1]})
        if not blind:
            raise SystemExit('No external outputs supplied; fill the output column first.')
        write_csv(OUT / 'blind_ratings.csv', blind, list(blind[0]))
        write_csv(OUT / 'private_key.csv', key, ['id', 'A', 'B'])
        print(f'Prepared {len(blind)} blind comparisons. Rate each dimension from 1 to 5; do not open private_key.csv.')
    else:
        key = {r['id']: r for r in read_csv(OUT / 'private_key.csv')}
        dimensions = ('naturalness', 'meaning', 'grammar', 'readability')
        totals = {name: {d: [] for d in dimensions} for name in ('ours', 'external')}
        count = 0
        for row in read_csv(OUT / 'blind_ratings.csv'):
            try:
                scores = {(v, d): int(row[f'{v}_{d}']) for v in ('A', 'B') for d in dimensions}
                if not all(1 <= n <= 5 for n in scores.values()):
                    raise ValueError()
            except (ValueError, KeyError):
                continue
            for (v, d), n in scores.items():
                totals[key[row['id']][v]][d].append(n)
            count += 1
        if not count:
            raise SystemExit('No fully rated pairs. Rate each dimension 1–5.')
        summary = {name: {d: round(sum(v)/len(v), 2) for d, v in scores.items()} for name, scores in totals.items()}
        print(json.dumps({'rated_pairs': count, 'mean_scores_out_of_5': summary}, indent=2))


if __name__ == '__main__':
    main()
