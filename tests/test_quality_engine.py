import json
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from engine import ModelError
from quality_engine import contextual_rewrite, parse_findings


SOURCE = 'We looked at the results of 25 trials stored in review_jobs.'
EDITED = 'We examined the results of 25 trials stored in review_jobs.'
AUDIT = json.dumps({'findings': [{'category': 'precision', 'excerpt': 'looked at',
                                 'reason': 'Use a more precise research verb.'}]})


class ContextualTests(unittest.TestCase):
    def model(self, *answers):
        return Mock(model='mock-model', chat=Mock(side_effect=answers))

    def test_success_and_record(self):
        model = self.model(AUDIT, EDITED, 'PASS')
        report = contextual_rewrite(SOURCE, provider=model)
        self.assertEqual(report.result.text, EDITED)
        self.assertEqual(report.result.status, 'Checks passed')
        self.assertIn('-' + SOURCE, report.changes)
        self.assertIn('+' + EDITED, report.changes)
        self.assertEqual(model.chat.call_count, 3)

    def test_no_findings(self):
        model = self.model('{"findings":[]}')
        result = contextual_rewrite(SOURCE, provider=model)
        self.assertEqual(result.result.text, SOURCE)
        self.assertEqual(model.chat.call_count, 1)

    def test_unusable_review(self):
        for answer in ('not JSON', '{"findings":[{"category":"clarity","excerpt":"invented","reason":"vague"}]}'):
            with self.subTest(answer=answer):
                report = contextual_rewrite(SOURCE, provider=self.model(answer))
                self.assertEqual(report.result.text, SOURCE)
                self.assertTrue(report.result.warnings)

    def test_fenced_audit(self):
        self.assertEqual(parse_findings('```json\n'+AUDIT+'\n```', SOURCE)[0].excerpt, 'looked at')

    def test_technical_guards(self):
        for candidate in (EDITED.replace('25', '50'), EDITED.replace('review_jobs', 'job_reviews')):
            model = self.model(AUDIT, candidate)
            report = contextual_rewrite(SOURCE, provider=model)
            self.assertEqual(report.result.text, SOURCE)
            self.assertTrue(report.result.warnings)
            self.assertEqual(model.chat.call_count, 2)

    def test_review_failure(self):
        for answer in ('FAIL: changed meaning', ModelError('Unavailable')):
            report = contextual_rewrite(SOURCE, provider=self.model(AUDIT, EDITED, answer))
            self.assertEqual(report.result.text, SOURCE)
            self.assertTrue(report.result.warnings)

    def test_evidence_only_not_rewritten(self):
        audit = json.dumps({'findings': [{'category': 'evidence', 'excerpt': '25 trials', 'reason': 'Verify the trial count.'}]})
        model = self.model(audit)
        report = contextual_rewrite(SOURCE, provider=model)
        self.assertEqual(report.result.text, SOURCE)
        self.assertEqual(model.chat.call_count, 1)

    def test_comparison_ui(self):
        with patch('engine.list_ollama_models', return_value=['qwen2.5:7b']), patch('engine.ChatProvider.chat', side_effect=[AUDIT, EDITED, 'PASS', SOURCE, 'PASS']):
            app = AppTest.from_file('app.py').run()
            next(s for s in app.selectbox if s.label == 'Editing engine').select('Contextual academic editor').run()
            next(c for c in app.checkbox if c.label == 'Compare with original editor').check().run()
            app.text_area[0].set_value(SOURCE).run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            self.assertEqual([t.label for t in app.tabs], ['Contextual editor', 'Original editor'])
            self.assertEqual(app.get('code')[0].proto.code_text, EDITED)
            self.assertTrue(app.get('download_button'))

