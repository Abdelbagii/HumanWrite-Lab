import json
import unittest
from unittest.mock import Mock, patch
from streamlit.testing.v1 import AppTest
from linguistic_engine import analyze_text, linguistic_rewrite, parse_evidence_review

SOURCE = 'The the review_jobs table contains 25 records.'
EDITED = 'The review_jobs table contains 25 records.'
PASS = '{"decision":"PASS","issues":[]}'
FAIL = json.dumps({'decision': 'FAIL', 'issues': [{'category': 'grammar', 'source_excerpt': '', 'candidate_excerpt': EDITED, 'reason': 'Check the sentence grammar.'}]})


class LinguisticTests(unittest.TestCase):
    def model(self, *answers):
        return Mock(model='mock-model', chat=Mock(side_effect=answers))

    def test_concrete_analysis(self):
        with patch('linguistic_engine.local_spacy', return_value=None):
            result = analyze_text('The the records are available. The records are stored in MySQL. The records are stored in MySQL.')
        self.assertTrue(any(f.category == 'grammar' for f in result.findings))
        self.assertTrue(any(f.category == 'redundancy' for f in result.findings))

    def test_edit_and_review(self):
        provider = self.model(EDITED, PASS)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertEqual(report.result.status, 'Checks passed')
        self.assertTrue(report.before.findings)
        self.assertFalse(report.after.findings)
        request = json.loads(provider.chat.call_args_list[0].args[1])
        self.assertEqual(request['editorial_notes'][0]['category'], 'grammar')
        self.assertIn('+' + EDITED, report.changes)

    def test_v2_reference_with_nlp_editor(self):
        provider = self.model(EDITED, PASS)
        sample = 'This section describes how the system processes records.'
        report = linguistic_rewrite(SOURCE, 'Undergraduate Academic V2', provider, writing_sample=sample)
        self.assertEqual(report.result.text, EDITED)
        request = json.loads(provider.chat.call_args_list[0].args[1])
        self.assertIn('editorial_preferences', request)
        self.assertNotIn(sample, provider.chat.call_args_list[0].args[1])
        self.assertIn('editorial_notes', request)
        self.assertNotIn(sample, provider.chat.call_args_list[1].args[1])

    def test_basic_undergraduate_paraphrases_and_verifies(self):
        source = 'The review_jobs table facilitates the storage of 25 records.'
        edited = 'The review_jobs table stores 25 records.'
        provider = self.model(edited, PASS)
        report = linguistic_rewrite(source, 'Basic Undergraduate', provider, 'Substantial')
        self.assertEqual(report.result.text, edited)
        self.assertEqual(report.result.status, 'Checks passed')
        self.assertIn('accessible plain academic English', provider.chat.call_args_list[0].args[0])
        self.assertEqual(provider.chat.call_count, 2)

    def test_basic_undergraduate_does_not_accept_changed_numbers(self):
        provider = self.model(EDITED.replace('25', '50'))
        report = linguistic_rewrite(SOURCE, 'Basic Undergraduate', provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertIn('Changed or missing numeric values.', report.result.warnings)

    def test_preservation_and_review_failure(self):
        provider = self.model(EDITED.replace('25', '50'))
        result = linguistic_rewrite(SOURCE, provider=provider).result
        self.assertEqual(result.text, SOURCE)
        self.assertTrue(result.warnings)
        self.assertEqual(provider.chat.call_count, 1)
        result = linguistic_rewrite(SOURCE, provider=self.model(EDITED, FAIL, EDITED, FAIL)).result
        self.assertEqual(result.text, SOURCE)
        self.assertTrue(result.warnings)

    def test_formatted_verdict(self):
        provider = self.model(EDITED, '```json\n' + PASS + '\n```')
        self.assertEqual(linguistic_rewrite(SOURCE, provider=provider).result.text, EDITED)
        self.assertEqual(provider.chat.call_count, 2)

    def test_clarify_then_accept(self):
        provider = self.model(EDITED, 'The revised passage looks equivalent.', PASS)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertIn('Clarified review', report.result.review)
        self.assertEqual(provider.chat.call_count, 3)

    def test_correct_then_verify(self):
        provider = self.model(EDITED, FAIL, EDITED, PASS)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertIn('Review of corrected draft', report.result.review)
        self.assertEqual(provider.chat.call_count, 4)

    def test_unclear_review_remains_rejected(self):
        provider = self.model(EDITED, 'PASS\nFAIL: omitted details', 'Maybe equivalent.')
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.result.warnings)
        self.assertEqual(provider.chat.call_count, 3)

    def test_unsupported_issue_cannot_trigger_correction(self):
        bad = json.dumps({'decision':'FAIL','issues':[{'category':'added','source_excerpt':'','candidate_excerpt':'25 records','reason':'New count'}]})
        self.assertEqual(parse_evidence_review(bad, SOURCE, EDITED)[0], 'UNKNOWN')
        provider = self.model(EDITED, bad, PASS)
        self.assertEqual(linguistic_rewrite(SOURCE, provider=provider).result.text, EDITED)
        self.assertEqual(provider.chat.call_count, 3)

    def test_pass_cannot_have_issues(self):
        bad = json.loads(FAIL)
        bad['decision'] = 'PASS'
        self.assertEqual(parse_evidence_review(json.dumps(bad), SOURCE, EDITED)[0], 'UNKNOWN')

    def test_protected_terms(self):
        provider = self.model(EDITED.replace('records', 'entries'), EDITED.replace('records', 'entries'))
        report = linguistic_rewrite(SOURCE, provider=provider, protected_terms=['records'])
        self.assertEqual(report.result.text, SOURCE)
        self.assertIn('records', report.protected_terms)
        self.assertTrue(report.result.warnings)
        self.assertEqual(provider.chat.call_count, 2)

    def test_equivalent_table_name_order(self):
        for output in ('The table review_jobs contains 25 records.', 'The table named review_jobs contains 25 records.', "The 'review_jobs' table contains 25 records.", 'The **review_jobs** table contains 25 records.'):
            provider = self.model(output, PASS)
            self.assertEqual(linguistic_rewrite(SOURCE, provider=provider).result.text, output)
            self.assertEqual(provider.chat.call_count, 2)

    def test_table_role_still_protected(self):
        provider = self.model('The review_jobs database contains 25 records.', 'The review_jobs database contains 25 records.')
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.result.warnings)

    def test_explicit_protected_phrase_remains_literal(self):
        provider = self.model('The table named review_jobs contains 25 records.', 'The table named review_jobs contains 25 records.')
        report = linguistic_rewrite(SOURCE, provider=provider, protected_terms=['review_jobs table'])
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.result.warnings)

    def test_terminology_repair(self):
        provider = self.model('The review_jobs database contains 25 records.', EDITED, PASS)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, EDITED)
        self.assertIn('nearby candidate wording', report.result.review)
        self.assertEqual(provider.chat.call_count, 3)

    def test_guard_repair_requires_review(self):
        provider = self.model('The review_jobs database contains 25 records.', EDITED, FAIL)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertTrue(report.result.warnings)
        self.assertEqual(provider.chat.call_count, 3)

    def test_combined_term_and_negation_repair(self):
        source = 'The documents table stores cleaned text and validation notes.'
        rejected = 'The documents table stores processed text without validation annotations.'
        edited = 'The documents table keeps cleaned text alongside validation notes.'
        provider = self.model(rejected, edited, PASS)
        report = linguistic_rewrite(source, provider=provider, protected_terms=['cleaned text', 'validation notes'])
        self.assertEqual(report.result.text, edited)
        self.assertIn('Source negations (0)', report.result.review)
        self.assertIn('Candidate negations (1)', report.result.review)
        self.assertIn('without', report.result.review)
        self.assertEqual(provider.chat.call_count, 3)

    def test_negation_repair_cannot_skip_checks(self):
        source = 'The documents table does not store passwords.'
        rejected = 'The documents table stores passwords.'
        provider = self.model(rejected, rejected)
        report = linguistic_rewrite(source, provider=provider)
        self.assertEqual(report.result.text, source)
        self.assertIn('Negation count changed; verify the meaning.', report.result.warnings)
        self.assertEqual(provider.chat.call_count, 2)

    def test_negation_and_number_failure_stays_blocked(self):
        source = 'The records table does not contain 25 records.'
        provider = self.model('The records table contains 50 records.')
        report = linguistic_rewrite(source, provider=provider)
        self.assertEqual(report.result.text, source)
        self.assertEqual(provider.chat.call_count, 1)

    def test_combined_identifier_and_term_repair(self):
        source = 'The review_jobs table stores cleaned text and validation notes.'
        rejected = 'The review_tasks table holds processed text and validation comments.'
        edited = 'The review_jobs table keeps cleaned text alongside validation notes.'
        provider = self.model(rejected, edited, PASS)
        report = linguistic_rewrite(source, provider=provider, protected_terms=['cleaned text', 'validation notes'])
        self.assertEqual(report.result.text, edited)
        self.assertIn('Missing identifier occurrences: review_jobs (1)', report.result.review)
        self.assertIn('Additional identifier occurrences: review_tasks (1)', report.result.review)
        self.assertEqual(provider.chat.call_count, 3)

    def test_identifier_repair_cannot_skip_checks(self):
        rejected = EDITED.replace('review_jobs', 'jobs')
        provider = self.model(rejected, rejected)
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertIn('Technical identifiers changed.', report.result.warnings)
        self.assertEqual(provider.chat.call_count, 2)

    def test_identifier_repair_with_numeric_change_stays_blocked(self):
        provider = self.model(EDITED.replace('review_jobs', 'jobs').replace('25', '50'))
        report = linguistic_rewrite(SOURCE, provider=provider)
        self.assertEqual(report.result.text, SOURCE)
        self.assertEqual(provider.chat.call_count, 1)

    def test_ui(self):
        with patch('engine.list_ollama_models', return_value=['qwen2.5:7b']), patch('engine.ChatProvider.chat', side_effect=[EDITED, PASS, SOURCE, 'PASS']):
            app = AppTest.from_file('app.py').run()
            next(s for s in app.selectbox if s.label == 'Editing engine').select('NLP quality editor').run()
            next(c for c in app.checkbox if c.label == 'Compare with original editor').check().run()
            app.text_area[0].set_value(SOURCE).run()
            next(b for b in app.button if b.label == 'Rewrite text').click().run()
            self.assertFalse(app.exception)
            self.assertEqual([t.label for t in app.tabs], ['NLP quality editor', 'Original editor'])
            self.assertEqual(app.get('code')[0].proto.code_text, EDITED)
            self.assertTrue(app.get('download_button'))
