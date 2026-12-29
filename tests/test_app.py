import json
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_offline_ui(self):
        with patch('engine.list_ollama_models', return_value=[]):
            app = AppTest.from_file('app.py').run()
            app.selectbox[0].select('Offline baseline').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[1].value, 'Academic')
            app.text_area[0].set_value("We looked at the results. It didn't change accuracy.").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get('code')[0].proto.code_text, 'We examined the results. It did not change accuracy.')

    def test_local_ollama_selected_and_rewrite(self):
        with patch('engine.list_ollama_models', return_value=['qwen2.5:3b', 'qwen2.5:7b']), patch('engine.ChatProvider.chat', side_effect=['The study examined the outcome.', 'PASS']):
            app = AppTest.from_file('app.py').run()
            self.assertEqual(app.selectbox[0].value, 'Local Ollama')
            self.assertEqual(app.selectbox[1].value, 'qwen2.5:7b')
            app.text_area[0].set_value('The study looked at the outcome.').run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get('code')[0].proto.code_text, 'The study examined the outcome.')

    def test_missing_models_blocks_rewrite(self):
        with patch('engine.list_ollama_models', return_value=[]):
            app = AppTest.from_file('app.py').run()
            app.text_area[0].set_value('Text to rewrite.').run()
            self.assertTrue(next(b for b in app.button if b.label == 'Rewrite text').disabled)

    def test_clear_resets_text_and_result(self):
        with patch('engine.list_ollama_models', return_value=[]):
            app = AppTest.from_file('app.py').run()
            app.selectbox[0].select('Offline baseline').run()
            next(a for a in app.text_area if a.label == 'Text to rewrite').set_value('We looked at the results.').run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertEqual(app.get('code')[0].proto.code_text, 'We examined the results.')
            next(b for b in app.button if b.label == 'Clear').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(next(a for a in app.text_area if a.label == 'Text to rewrite').value, '')
            self.assertTrue(any(a.label == 'Result placeholder' for a in app.text_area))
            self.assertTrue(next(b for b in app.button if b.label == 'Rewrite text').disabled)

    def test_v2_writing_sample_ui(self):
        with patch('engine.list_ollama_models', return_value=['mistral:7b']), patch('engine.ChatProvider.chat', side_effect=['The study examined the outcome.', 'PASS']) as chat:
            app = AppTest.from_file('app.py').run()
            next(s for s in app.selectbox if s.label == 'Writing style').select('Undergraduate Academic V2').run()
            sample = 'This section explains how the system works.'
            next(a for a in app.text_area if a.label == 'Personal writing sample (optional)').set_value(sample).run()
            next(a for a in app.text_area if a.label == 'Text to rewrite').set_value('The study looked at the outcome.').run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            payload = json.loads(chat.call_args_list[0].args[1])
            self.assertIn('editorial_preferences', payload)
            self.assertNotIn(sample, chat.call_args_list[0].args[1])
            self.assertEqual(app.get('code')[0].proto.code_text, 'The study examined the outcome.')
            next(s for s in app.selectbox if s.label == 'Writing style').select('Undergraduate Academic').run()
            self.assertFalse(any(a.label == 'Personal writing sample (optional)' for a in app.text_area))

    def test_basic_undergraduate_editor(self):
        with patch('engine.list_ollama_models', return_value=['mistral:7b']), patch('engine.ChatProvider.chat', side_effect=['The review_jobs table stores 25 records.', '{"decision":"PASS","issues":[]}']) as chat:
            app = AppTest.from_file('app.py', default_timeout=30).run()
            next(s for s in app.selectbox if s.label == 'Writing style').select('Basic Undergraduate').run()
            self.assertEqual(next(s for s in app.selectbox if s.label == 'Editing engine').value, 'Basic undergraduate editor')
            self.assertFalse(any(c.label == 'Second model meaning review' for c in app.checkbox))
            next(a for a in app.text_area if a.label == 'Text to rewrite').set_value('The review_jobs table facilitates the storage of 25 records.').run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get('code')[0].proto.code_text, 'The review_jobs table stores 25 records.')
            self.assertEqual(chat.call_count, 2)
