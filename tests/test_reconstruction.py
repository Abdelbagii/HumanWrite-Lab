import json
import unittest
from unittest.mock import Mock, patch
from streamlit.testing.v1 import AppTest
from reconstruction_engine import reconstruct

SOURCE = 'The documents table stores 25 records.\n\nThe review_jobs table tracks failures.'
OUTPUT = 'There are 25 records in the documents table.\n\nFailures are tracked in the review_jobs table.'
LEDGER = json.dumps({'claims': [{'excerpt': 'The documents table stores 25 records.', 'meaning': '25 stored records'},
                                {'excerpt': 'The review_jobs table tracks failures.', 'meaning': 'Failure tracking'}],
                     'terms': ['documents table', 'review_jobs table']})


class ReconstructionTests(unittest.TestCase):
    def model(self, *answers):
        return Mock(model='mock-model', chat=Mock(side_effect=answers))

    def test_three_stages(self):
        model = self.model(LEDGER, OUTPUT, 'PASS')
        report = reconstruct(SOURCE, model)
        self.assertEqual(report.result.text, OUTPUT)
        self.assertEqual(model.chat.call_count, 3)
        self.assertEqual(len(report.claims), 2)
        self.assertTrue(report.changes)

    def test_invalid_ledger(self):
        for bad in ('not JSON', json.dumps({'claims': [{'excerpt':'invented','meaning':'claim'}], 'terms': []}),
                    json.dumps({'claims': [{'excerpt': 'The documents table stores 25 records.', 'meaning': 'claim'}], 'terms': []})):
            model = self.model(bad, OUTPUT, 'PASS')
            report = reconstruct(SOURCE, model)
            self.assertEqual(report.result.text, OUTPUT)
            self.assertTrue(report.result.warnings)
            self.assertTrue(report.ledger_fallback)
            self.assertEqual(model.chat.call_count, 3)
            self.assertEqual([claim['excerpt'] for claim in report.claims], SOURCE.split('\n\n'))

    def test_fallback_does_not_disable_guards(self):
        model = self.model('bad JSON', OUTPUT.replace('documents table', 'documents database'))
        report = reconstruct(SOURCE, model)
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.ledger_fallback)
        self.assertEqual(model.chat.call_count, 2)

    def test_guards(self):
        for output in (OUTPUT.replace('25', '50'), OUTPUT.replace('documents table', 'documents database'), OUTPUT.replace('review_jobs', 'jobs')):
            model = self.model(LEDGER, output)
            report = reconstruct(SOURCE, model)
            self.assertEqual(report.result.text, SOURCE)
            self.assertTrue(report.result.warnings)

    def test_review_rejects(self):
        model = self.model(LEDGER, OUTPUT, 'FAIL: missing meaning')
        report = reconstruct(SOURCE, model)
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.result.warnings)

    def test_pass_with_explanation(self):
        verdict = 'PASS\n\nThe revision accurately preserves the original facts and relationships.'
        report = reconstruct(SOURCE, self.model(LEDGER, OUTPUT, verdict))
        self.assertEqual(report.result.text, OUTPUT)
        self.assertEqual(report.result.review, verdict)

    def test_ambiguous_verdicts_retain_source(self):
        for verdict in ('The text might pass.', 'PASS\nFAIL: omitted facts', 'FAIL\nPASS was expected.'):
            report = reconstruct(SOURCE, self.model(LEDGER, OUTPUT, verdict))
            self.assertEqual(report.result.text, SOURCE)
            self.assertTrue(report.result.warnings)

    def test_comparison_ui(self):
        with patch('engine.list_ollama_models', return_value=['qwen2.5:7b']), patch('engine.ChatProvider.chat', side_effect=[LEDGER, OUTPUT, 'PASS', SOURCE, 'PASS']):
            app = AppTest.from_file('app.py').run()
            next(s for s in app.selectbox if s.label == 'Editing engine').select('Paragraph reconstruction').run()
            next(c for c in app.checkbox if c.label == 'Compare with original editor').check().run()
            app.text_area[0].set_value(SOURCE).run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            self.assertEqual([t.label for t in app.tabs], ['Paragraph reconstruction', 'Original editor'])
            self.assertEqual(app.get('code')[0].proto.code_text, OUTPUT)
            self.assertTrue(app.get('download_button'))
