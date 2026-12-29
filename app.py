import os
import streamlit as st
from engine import (ChatProvider, ModelError, STYLES, MAX_CHARS, MAX_SAMPLE_CHARS, rewrite,
                    list_ollama_models, OLLAMA_BASE_URL, OLLAMA_DEFAULT_MODEL)
from quality_engine import contextual_rewrite
from plain_engine import plain_rewrite
from reconstruction_engine import reconstruct, ReconstructionReport
from linguistic_engine import linguistic_rewrite, LinguisticReport

st.set_page_config(page_title='HumanWrite Lab', page_icon=':material/edit_note:', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
[data-testid="stAppViewContainer"] {background: #f4f6f8; color: #1d2939;}
[data-testid="stHeader"] {background: #f4f6f8e8;}
[data-testid="stSidebar"] {background: #e9edf2; border-right: 1px solid #d8dfe7;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: .5rem;}
[data-testid="stMainBlockContainer"] {max-width: 1550px; padding: 3.8rem 2.25rem 2rem;}
[data-testid="stHeadingWithActionElements"] h1 {font-size: clamp(2rem, 3vw, 2.65rem); letter-spacing: -0.045em; line-height: 1.12; padding-bottom: .25rem;}
[data-testid="stHeadingWithActionElements"] h3 {font-size: 1.2rem; letter-spacing: -.02em; padding-top: 0;}
.st-key-source-panel, .st-key-result-panel {min-width: 0; background: white; border-radius: 16px;}
[data-testid="stTextArea"] textarea {font-family: inherit; font-size: 1rem; line-height: 1.68; padding: 1rem; color: #1d2939;}
[data-testid="stTextArea"] [data-baseweb="textarea"] {border: 1px solid #dce2e9; background: #f9fafb; border-radius: 10px;}
[data-testid="stTextArea"] textarea:disabled {color: #667085; -webkit-text-fill-color: #667085; opacity: 1;}
[data-testid="stCodeBlock"] {border: 1px solid #dce2e9; border-radius: 10px; overflow: hidden;}
.st-key-result-panel [data-testid="stCodeBlock"] pre, .st-key-result-panel [data-testid="stCodeBlock"] code {font-family: inherit !important; font-size: 1rem; line-height: 1.68 !important;}
.st-key-result-panel [data-testid="stCodeBlock"] pre {background: #f9fafb !important; color: #1d2939 !important; padding: 1rem;}
[data-testid="stMetric"] {padding: 12px 14px; border: 1px solid #dce2e9; border-radius: 10px; background: #f9fafb;}
[data-testid="stMetricValue"] {font-size: 1.65rem; font-weight: 600; letter-spacing: -.035em;}
[data-testid="stMetricLabel"] {color: #475467;}
[data-testid="stBaseButton-primary"] {font-weight: 650; min-height: 2.9rem; border-radius: 9px;}
[data-testid="stBaseButton-secondary"] {min-height: 2.9rem; border-radius: 9px;}
[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h2 {font-size: 1.25rem; letter-spacing: -.025em;}
[data-testid="stAlert"] {border-radius: 10px;}
[data-testid="stExpander"] details {border-radius: 10px; border-color: #dce2e9;}
@media (max-width: 900px) {[data-testid="stMainBlockContainer"] {padding: 3rem 1rem 1.5rem;}}
</style>''', unsafe_allow_html=True)
st.title('HumanWrite Lab')
st.caption('Rewrite, compare and review academic text while preserving its meaning.')

with st.sidebar:
    st.header('Engine settings')
    mode = st.selectbox('Provider', ['Local Ollama', 'Offline baseline', 'OpenAI-compatible API'])
    provider = None
    ready = True
    if mode == 'Local Ollama':
        endpoint, key = OLLAMA_BASE_URL, ''
        try:
            models = list_ollama_models()
        except ModelError as exc:
            models = []
            st.warning(str(exc))
        ready = bool(models)
        if ready:
            preferred = models.index(OLLAMA_DEFAULT_MODEL) if OLLAMA_DEFAULT_MODEL in models else 0
            model = st.selectbox('Installed model', models, index=preferred)
            st.success('Connected to local Ollama.')
        else:
            model = OLLAMA_DEFAULT_MODEL
            st.info('Install and open Ollama, then download the recommended model in PowerShell:')
            st.code('ollama pull ' + OLLAMA_DEFAULT_MODEL, language='powershell')
            st.button('Refresh Ollama connection')
        st.caption('Local model inference requires no API key. Download the model before rewriting.')
    elif mode == 'OpenAI-compatible API':
        endpoint = st.text_input('API base URL', os.getenv('HUMANWRITE_BASE_URL', 'https://api.openai.com/v1'))
        model = st.text_input('Model name', os.getenv('HUMANWRITE_MODEL', ''), placeholder='Enter installed or supported model ID')
        key = st.text_input('API key', os.getenv('HUMANWRITE_API_KEY', ''), type='password')
        st.caption('Your text is sent to the configured endpoint. Only use text you are permitted to share.')
    else:
        st.info('Offline mode uses conservative English editing rules, not an AI model. Academic and Natural editing are available; full rewriting requires an LLM.')
    st.divider()
    style = st.selectbox('Writing style', ['Academic', 'Natural'] if mode == 'Offline baseline' else list(STYLES))
    writing_sample = ''
    engine = st.selectbox('Editing engine', ['Original editor'] if mode == 'Offline baseline' else
                          ['Basic undergraduate editor'] if style == 'Basic Undergraduate' else
                          ['Original editor', 'NLP quality editor'] if style == 'Undergraduate Academic V2' else
                          ['Original editor', 'Contextual academic editor', 'Plain academic editor', 'Paragraph reconstruction', 'NLP quality editor'])
    if style == 'Undergraduate Academic V2':
        writing_sample = st.text_area('Personal writing sample (optional)', max_chars=MAX_SAMPLE_CHARS, height=140,
                                      placeholder='Paste a short example of your own writing.', key='v2_writing_sample')
        st.caption('Analyzed locally for broad tone preferences. Only those preferences are sent to the model; the sample text is not sent or saved persistently by this app.')
    contextual = engine == 'Contextual academic editor'
    plain = engine == 'Plain academic editor'
    reconstruction = engine == 'Paragraph reconstruction'
    basic = engine == 'Basic undergraduate editor'
    linguistic = engine in ('NLP quality editor', 'Basic undergraduate editor')
    compare = False
    protected_terms = []
    if contextual:
        st.caption('Reviews the passage first, then makes justified edits while retaining your voice.')
        compare = st.checkbox('Compare with original editor', value=False)
    elif plain:
        style = 'Academic'
        st.caption('Uses straightforward academic English for undergraduate reports, preserving technical precision.')
        compare = st.checkbox('Compare all three editors', value=False)
    elif reconstruction:
        style = 'Undergraduate Academic'
        st.caption('Extracts claims, reconstructs paragraphs for clarity, then checks the full source for omissions.')
        compare = st.checkbox('Compare with original editor', value=False)
    elif linguistic:
        st.caption('Paraphrases into accessible, straightforward academic English with mandatory meaning and terminology checks.' if basic else
                   'Checks concrete writing issues before and after academic editing, with a mandatory meaning review.')
        if not basic:
            compare = st.checkbox('Compare with original editor', value=False)
        protected_terms = st.text_input('Protected terms (comma-separated)', placeholder='e.g. MySQL, foreign key, validation notes').split(',')
    strength = st.select_slider('Rewrite intensity', ['Light', 'Balanced', 'Substantial'], value='Balanced', disabled=mode == 'Offline baseline')
    review = True if reconstruction or linguistic else st.checkbox('Second model meaning review', value=True, disabled=mode == 'Offline baseline')
    st.caption('Local writing analysis, mandatory review and a bounded correction when necessary (up to five requests).' if basic else
               'Local writing analysis, mandatory review and a bounded correction when necessary (up to five requests). Comparison adds up to two.' if linguistic else
               'Content review is mandatory for reconstruction. Up to three requests.' if reconstruction else
               'Light proofreads; Balanced and Substantial rewrite. Up to three requests; comparison adds up to five.' if plain else
               'The contextual editor uses up to three model requests. Comparison adds up to two more.' if contextual else
               'A model review uses a second request and may cost more.')

def clear_editor():
    st.session_state['source_text'] = ''
    for key in ('result', 'quality_report', 'comparison', 'context_comparison', 'last_source', 'last_style', 'last_engine'):
        st.session_state.pop(key, None)


left, right = st.columns(2, gap='medium')
with left, st.container(border=True, key='source-panel'):
    st.subheader('Original text')
    source = st.text_area('Text to rewrite', height=380, max_chars=MAX_CHARS, label_visibility='collapsed', key='source_text', placeholder='Paste a paragraph from your report, thesis, or literature review…')
    st.caption(f'{len(source.split())} words · {len(source):,} characters')
    rewrite_col, clear_col = st.columns([3, 1], gap='small')
    with rewrite_col:
        submitted = st.button('Rewrite text', type='primary', icon=':material/edit:', width='stretch', disabled=not source.strip() or not ready)
    with clear_col:
        st.button('Clear', width='stretch', disabled=not source, on_click=clear_editor)
    if submitted:
        try:
            if mode != 'Offline baseline':
                provider = ChatProvider(endpoint, model, key, timeout=300 if mode == 'Local Ollama' else 120)
            with st.spinner('Rewriting and checking the text…'):
                report = (linguistic_rewrite(source, style, provider, strength, protected_terms, writing_sample=writing_sample) if linguistic else
                          reconstruct(source, provider, strength) if reconstruction else
                          plain_rewrite(source, provider, strength, review) if plain else
                          contextual_rewrite(source, style, provider, strength, review) if contextual else None)
                st.session_state['quality_report'] = report
                st.session_state['result'] = report.result if report else rewrite(source, style, provider, strength, review, writing_sample=writing_sample)
                st.session_state['comparison'] = None
                st.session_state['context_comparison'] = None
                if compare:
                    try:
                        st.session_state['comparison'] = rewrite(source, 'Academic' if reconstruction else style, provider, strength, True if reconstruction else review, writing_sample=writing_sample)
                    except ModelError as exc:
                        st.warning(f'Comparison unavailable: {exc}')
                    if plain:
                        try:
                            st.session_state['context_comparison'] = contextual_rewrite(source, style, provider, strength, review)
                        except ModelError as exc:
                            st.warning(f'Contextual comparison unavailable: {exc}')
                st.session_state['last_source'] = source
                st.session_state['last_style'] = style
                st.session_state['last_engine'] = engine
        except (ValueError, ModelError) as exc:
            st.session_state.pop('result', None)
            st.error(str(exc))

def show_result(result, report=None, *, plain_result=False, record_key='main', display_style=None):
    reconstructed = isinstance(report, ReconstructionReport)
    nlp_report = isinstance(report, LinguisticReport)
    st.code(result.text, language=None, wrap_lines=True)
    st.caption('Use the copy icon in the result box to copy the text.')
    st.caption(f"Style: {display_style or st.session_state.get('last_style', 'Academic')} · Engine: {result.provider} · {result.status}")
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)
    elif report and result.status not in ('Checks passed', 'Heuristics passed'):
        st.info(result.status + ('.' if plain_result or reconstructed else '. Review the suggestions below.'))
    else:
        st.success('No issues found by the enabled checks. Human verification is still recommended.')
    if result.metrics['word_edit_ratio'] == 0:
        st.info('No wording changed. The original text was retained; see the result status and warnings.' if reconstructed or nlp_report else
                'No wording changed. The model returned the original text; no revised wording was available.' if plain_result else
                'No wording changed. This editor retains suitable original wording.' if report else
                'No wording changed. Try a different model or a stronger rewrite intensity.')
    st.divider()
    a, b, c = st.columns(3)
    a.metric('Original words', result.metrics['original_words'])
    b.metric('Output words', result.metrics['rewritten_words'])
    c.metric('Word edit rate', f"{result.metrics['word_edit_ratio']:.0%}")
    with st.expander('Review details'):
        st.write(result.review)
        st.caption('Edit rate is a difference metric, not a human-likeness or quality score. Automated checks cannot guarantee semantic equivalence.')
    if report:
        with st.expander('Writing analysis and changes' if nlp_report else 'Content ledger and changes' if reconstructed else 'Editing record and changes' if plain_result else 'Contextual review and changes', expanded=True):
            if reconstructed:
                st.caption('Verbatim source checklist (fallback); check the preserved details yourself.' if report.ledger_fallback else
                           'Source-grounded model ledger; check each claim and technical term yourself.')
                for claim in report.claims:
                    st.text(claim['meaning'])
                    st.caption(claim['excerpt'])
                st.text('Protected terms: ' + ', '.join(report.terms))
            elif nlp_report:
                st.caption('Analysis: ' + report.before.backend + '. Suggestions are editorial checks, not an authorship assessment.')
                if report.protected_terms:
                    st.text('Protected terms: ' + ', '.join(report.protected_terms))
                if report.before.readability is not None and report.after.readability is not None:
                    st.text(f'Flesch reading ease: {report.before.readability} before; {report.after.readability} after.')
                    st.caption('Descriptive readability only. Technical vocabulary can affect this measure.')
                st.markdown('**Original text suggestions**')
            elif not plain_result:
                st.caption('Suggestions are model judgments, not verified facts. Evidence concerns require author review.')
            for finding in report.findings:
                st.text(f'{finding.category.capitalize()}: {finding.excerpt}')
                st.text(finding.reason)
            if not report.findings and not plain_result and not reconstructed:
                st.info('No validated, source-specific suggestions were returned.')
            if nlp_report:
                st.markdown('**Revised text suggestions**')
                for finding in report.after.findings:
                    st.text(f'{finding.category.capitalize()}: {finding.excerpt}')
                    st.text(finding.reason)
                if not report.after.findings:
                    st.caption('No issues flagged by the available local checks.')
            if report.changes:
                st.code(report.changes, language='diff', wrap_lines=True)
            else:
                st.caption('No changes were applied.')
            ledger = '\n\nContent ledger\n' + '\n'.join(f"{c['excerpt']}: {c['meaning']}" for c in report.claims) + '\nProtected terms: ' + ', '.join(report.terms) if reconstructed else ''
            if nlp_report:
                ledger = '\n\nLocal analysis: ' + report.before.backend + '\nProtected terms: ' + ', '.join(report.protected_terms) + '\nRevised text suggestions\n' + '\n'.join(f'{f.category}: {f.excerpt}\n{f.reason}' for f in report.after.findings)
            st.download_button('Save editing record', data='Original text\n\n' + source + '\n\nEdited text\n\n' + result.text + ledger +
                               '\n\nReview suggestions\n' + '\n'.join(f'{f.category}: {f.excerpt}\n{f.reason}' for f in report.findings) +
                               '\n\nChanges\n' + report.changes + '\n\nMeaning review: ' + result.review,
                               file_name='humanwrite-editing-record.txt', mime='text/plain', key='record-' + record_key)

with right, st.container(border=True, key='result-panel'):
    st.subheader('Rewritten text')
    result = st.session_state.get('result')
    if result and source == st.session_state.get('last_source'):
        report = st.session_state.get('quality_report')
        comparison = st.session_state.get('comparison')
        is_plain = st.session_state.get('last_engine') == 'Plain academic editor'
        is_reconstructed = st.session_state.get('last_engine') == 'Paragraph reconstruction'
        is_linguistic = st.session_state.get('last_engine') == 'NLP quality editor'
        context_comparison = st.session_state.get('context_comparison')
        if is_plain and (comparison or context_comparison):
            labels = ['Plain academic editor']
            if comparison:
                labels.append('Original editor')
            if context_comparison:
                labels.append('Contextual editor')
            tabs = st.tabs(labels)
            with tabs[0]:
                show_result(result, report, plain_result=True)
            if comparison:
                with tabs[1]:
                    show_result(comparison)
            if context_comparison:
                with tabs[-1]:
                    show_result(context_comparison.result, context_comparison, record_key='context')
        elif comparison:
            first, second = st.tabs(['NLP quality editor' if is_linguistic else 'Paragraph reconstruction' if is_reconstructed else 'Contextual editor', 'Original editor'])
            with first:
                show_result(result, report)
            with second:
                show_result(comparison, display_style='Academic' if is_reconstructed else None)
        else:
            st.caption(st.session_state.get('last_engine', 'Original editor'))
            show_result(result, report, plain_result=is_plain)
    else:
        st.text_area('Result placeholder', '', height=380, label_visibility='collapsed', disabled=True, placeholder='Your rewritten text will appear here.')

st.divider()
st.caption('No persistent text storage by the app. Review generated text before using it.')
