import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from engine import rewrite
from benchmark.model_compare import generate, score, DIMENSIONS, MODELS
from benchmark.run import read_csv, write_csv


class ComparisonTests(unittest.TestCase):
    def test_undergraduate_prompt(self):
        model = Mock(model='test')
        model.chat.return_value = 'The method was tested.'
        rewrite('The method was evaluated.', 'Undergraduate Academic', model, review=False)
        self.assertIn('undergraduate university report', model.chat.call_args.args[0])
        self.assertIn('correct grammar', model.chat.call_args.args[0])

    def test_generate_and_score(self):
        samples = [{'id': '1', 'text': 'A test passage.'}]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            with patch('benchmark.model_compare.list_ollama_models', return_value=MODELS), patch('benchmark.model_compare.rewrite', return_value=rewrite('A test passage.')):
                generate(samples, MODELS, out)
            rows = read_csv(out / 'ratings.csv')
            self.assertEqual(len(rows), 6)
            self.assertNotIn('model', rows[0])
            for row in rows:
                for d in DIMENSIONS:
                    row[d] = '4'
            write_csv(out / 'ratings.csv', rows, list(rows[0]))
            result = score(out)
            self.assertEqual(result['matched_passages'], 1)
            self.assertEqual(len(result['mean_scores_out_of_5']), 6)
            self.assertEqual(result['mean_scores_out_of_5'][0]['meaning'], 4)

    def test_missing_models(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            with patch('benchmark.model_compare.list_ollama_models', return_value=[]):
                with self.assertRaisesRegex(ValueError, 'Missing local model'):
                    generate([{'id': '1', 'text': 'A passage.'}], MODELS, out)
            self.assertFalse(out.exists())
