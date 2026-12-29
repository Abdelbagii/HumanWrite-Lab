"""Local model/style comparison with blinded human writing-quality ratings."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from engine import ChatProvider, ModelError, OLLAMA_BASE_URL, OLLAMA_DEFAULT_MODEL, list_ollama_models, rewrite
from benchmark.run import read_csv, write_csv

MODELS = [OLLAMA_DEFAULT_MODEL, 'llama3.1:8b', 'mistral:7b', 'gemma3:4b']
DIMENSIONS = ('meaning', 'grammar', 'readability', 'academic_tone')


def conditions(models):
    return [(OLLAMA_DEFAULT_MODEL, 'Academic')] + [(model, 'Undergraduate Academic') for model in models]


def load_samples(path, limit=0):
    samples = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(samples, list) or not samples:
        raise ValueError('Expected a nonempty list of passages.')
    if any(not isinstance(s, dict) or not isinstance(s.get('id'), str) or not isinstance(s.get('text'), str)
           or not s['text'].strip() for s in samples):
        raise ValueError('Each passage needs a unique string id and nonempty text.')
    if len({s['id'] for s in samples}) != len(samples):
        raise ValueError('Passage IDs must be unique.')
    if path == HERE / 'samples.json':
        samples = [s for s in samples if s.get('category') in ('academic', 'technical')]
    return samples[:limit] if limit else samples


def generate(samples, models, out):
    if not samples:
        raise ValueError('No passages to evaluate.')
    installed = set(list_ollama_models())
    configs = conditions(models)
    missing = sorted({m for m, _ in configs} - installed)
    if missing:
        raise ValueError('Missing local model(s): ' + ', '.join(missing) + '. Install them in Ollama before running.')
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(42)
    ratings, key = [], []
    for sample in samples:
        candidates = [('Source', 'Unedited', sample['text'], '', '')]
        for model, style in configs:
            provider = ChatProvider(OLLAMA_BASE_URL, model, timeout=300)
            print(f'{sample["id"]}: {model} / {style}', flush=True)
            try:
                result = rewrite(sample['text'], style, provider, 'Balanced', True)
                candidates.append((model, style, result.text, result.status, '; '.join(result.warnings)))
            except ModelError as exc:
                candidates.append((model, style, '', 'Unavailable', str(exc)))
        rng.shuffle(candidates)
        for i, (model, style, output, status, warning) in enumerate(candidates):
            trial = f'{sample["id"]}-{i+1}'
            key.append({'trial': trial, 'id': sample['id'], 'model': model, 'style': style,
                        'status': status, 'warnings': warning})
            if output:
                ratings.append({'trial': trial, 'id': sample['id'], 'source': sample['text'], 'candidate': output,
                                **{d: '' for d in DIMENSIONS}})
        write_csv(out / 'ratings.csv', ratings, ['trial', 'id', 'source', 'candidate', *DIMENSIONS])
        write_csv(out / 'private_key.csv', key, ['trial', 'id', 'model', 'style', 'status', 'warnings'])
    print('Rate each candidate 1–5 for each dimension in ratings.csv before opening private_key.csv.')


def score(out):
    key = {row['trial']: row for row in read_csv(out / 'private_key.csv')}
    expected = defaultdict(set)
    for trial, row in key.items():
        expected[row['id']].add(trial)
    rated = defaultdict(dict)
    for row in read_csv(out / 'ratings.csv'):
        if row['trial'] not in key:
            continue
        try:
            values = {d: int(row[d]) for d in DIMENSIONS}
        except (ValueError, KeyError):
            continue
        if all(1 <= v <= 5 for v in values.values()):
            rated[key[row['trial']]['id']][row['trial']] = values
    complete = [i for i, trials in expected.items() if set(rated[i]) == trials]
    if not complete:
        raise ValueError('No fully rated, matched passages. Rate every available candidate; rerun if an endpoint failed.')
    groups = defaultdict(list)
    for i in complete:
        for trial, values in rated[i].items():
            groups[(key[trial]['model'], key[trial]['style'])].append(values)
    return {'matched_passages': len(complete), 'total_passages': len(expected), 'mean_scores_out_of_5': [
        {'model': model, 'style': style, **{d: round(sum(v[d] for v in rows)/len(rows), 2) for d in DIMENSIONS}}
        for (model, style), rows in sorted(groups.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['generate', 'score'])
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--samples', type=Path, default=HERE / 'samples.json')
    parser.add_argument('--models', nargs='+', default=MODELS)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    try:
        if args.action == 'generate':
            if args.limit < 0:
                raise ValueError('Limit must be zero or positive.')
            models = list(dict.fromkeys([OLLAMA_DEFAULT_MODEL, *args.models]))
            generate(load_samples(args.samples.resolve(), args.limit), models, args.run_dir)
        else:
            print(json.dumps(score(args.run_dir), indent=2))
    except (ModelError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
