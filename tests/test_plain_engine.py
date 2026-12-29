import unittest
from unittest.mock import Mock, patch
from streamlit.testing.v1 import AppTest
from engine import ModelError
from plain_engine import plain_rewrite

SOURCE = 'The application utilizes MySQL to store 25 entries in review_jobs.'
EDITED = 'The application uses MySQL to store 25 entries in review_jobs.'


class PlainTests(unittest.TestCase):
    def model(self, *answers):
        return Mock(model='mock-model', chat=Mock(side_effect=answers))

    def test_plain_edit(self):
        provider = self.model(EDITED, 'PASS')
        report = plain_rewrite(SOURCE, provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertEqual(report.result.status, 'Checks passed')
        self.assertIn('+' + EDITED, report.changes)
        self.assertIn('grammatically correct', provider.chat.call_args_list[0].args[0])

    def test_no_change(self):
        provider = self.model(SOURCE)
        self.assertEqual(plain_rewrite(SOURCE, provider, strength='Light').result.text, SOURCE)
        self.assertEqual(provider.chat.call_count, 1)

    def test_balanced_retry(self):
        provider = self.model(SOURCE, EDITED, 'PASS')
        report = plain_rewrite(SOURCE, provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertEqual(provider.chat.call_count, 3)

    def test_bounded_retry(self):
        provider = self.model(SOURCE, SOURCE)
        report = plain_rewrite(SOURCE, provider, strength='Substantial')
        self.assertEqual(report.result.status, 'No alternative wording returned')
        self.assertEqual(provider.chat.call_count, 2)

    def test_preservation(self):
        for revised in (EDITED.replace('25', '50'), EDITED.replace('review_jobs', 'jobs')):
            provider = self.model(revised)
            result = plain_rewrite(SOURCE, provider).result
            self.assertEqual(result.text, SOURCE)
            self.assertTrue(result.warnings)
            self.assertEqual(provider.chat.call_count, 1)

    def test_meaning_failure(self):
        for verdict in ('FAIL: omitted claim', ModelError('Unavailable')):
            result = plain_rewrite(SOURCE, self.model(EDITED, verdict)).result
            self.assertEqual(result.text, SOURCE)
            self.assertTrue(result.warnings)

    def test_plain_comparison_ui(self):
        with patch('engine.list_ollama_models', return_value=['qwen2.5:7b']), patch('engine.ChatProvider.chat', side_effect=[EDITED, 'PASS', SOURCE, 'PASS', '{"findings":[]}']):
            app = AppTest.from_file('app.py').run()
            next(s for s in app.selectbox if s.label == 'Editing engine').select('Plain academic editor').run()
            next(c for c in app.checkbox if c.label == 'Compare all three editors').check().run()
            app.text_area[0].set_value(SOURCE).run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            self.assertEqual([t.label for t in app.tabs], ['Plain academic editor', 'Original editor', 'Contextual editor'])
            self.assertEqual(app.get('code')[0].proto.code_text, EDITED)
            self.assertEqual(len(app.get('download_button')), 2)
