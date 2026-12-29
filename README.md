# HumanWrite Lab

HumanWrite Lab is a local-first academic rewriting and NLP evaluation prototype. It provides a two-panel editing workspace, configurable writing styles, optional local writing analysis, protected terminology, and reviewable model output. The project explores practical LLM editing pipelines and factual preservation rather than claiming to determine or conceal authorship.

## Features

- Local Ollama inference or an OpenAI-compatible endpoint; offline rules for basic editing.
- Original, contextual, plain academic, paragraph reconstruction, NLP quality, and basic undergraduate editing modes.
- Side-by-side text editing, copyable results, reset controls, word-difference metrics, and exportable review records in the analysis modes.
- Guarded review pipelines for preserving facts, technical identifiers, citations and user-selected terminology.
- Optional spaCy/textstat analysis and a benchmark workflow for evaluating editing quality.

Automated checks and model reviews are fallible. Review every result for accuracy, preserve citations, and follow the applicable academic AI-use policy.

## Run locally (Windows)

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run these commands from the project directory. The included `.streamlit/config.toml` configures the light theme. No API key is required in local Ollama mode.

Local Ollama is the default provider. Install [Ollama for Windows](https://ollama.com/download/windows), open it, and run the following one-time model download in PowerShell:

```powershell
ollama pull qwen2.5:7b
ollama list
```

The 7B model is a starting candidate, not a demonstrated best model. If memory or inference speed is limited, use `ollama pull qwen2.5:3b` instead. Refresh the application; it detects installed local models and prefers `qwen2.5:7b`. If Ollama is not responding, open Ollama or run `ollama serve` in a separate terminal (only if the server is not already running). The model review runs a second request; disable it for faster testing. The output is selectable and includes a built-in copy control; hover over the top-right of the result and click the copy icon.

Offline mode is available immediately as a fallback. It is a small deterministic English editing baseline, **not an AI humanizer**. Academic mode makes limited formal phrasing and contraction edits; Natural mode performs basic simplification. It does not support model-specific strength options. For real AI rewriting, select a provider in the sidebar:

- **Local Ollama:** start Ollama and select an installed model from the detected list. The fixed local endpoint is `http://127.0.0.1:11434/v1`. Local inference requires sufficient memory and compute; no usage API bill.
- **OpenAI-compatible API:** enter the provider's compatible base URL, supported model name and API key. API charges may apply; the second model review sends an additional request. Never commit API keys. Set `HUMANWRITE_API_KEY`, `HUMANWRITE_MODEL` and `HUMANWRITE_BASE_URL` in your environment if desired. The app sends the text to that endpoint; use non-sensitive text or an authorized private model.

## Engine design

### Basic Undergraduate editor

Select **Basic Undergraduate** as the writing style to use the dedicated editor. It reuses the NLP quality editor's guarded pipeline with a plain academic language instruction, prioritizing accessibility and clear explanations without changing grammar, technical identifiers, citations, or claims. The rewrite intensity remains selectable. Meaning review and preservation checks are mandatory; if they cannot confirm a revision, the original is retained. This is a plain-language editing option, not an authorship or detector optimization feature. Other editor styles remain available unchanged.

### Undergraduate Academic V2

Choose this optional style with the Original editor or NLP quality editor. It supports Light, Balanced and Substantial paraphrasing for clear undergraduate reports, with an emphasis on precise, familiar vocabulary and coherent explanations. The existing Undergraduate Academic style is unchanged. Optionally enter up to 4,000 characters of your own writing as a reference for broad formality, register and vocabulary preferences; the reference is not a source of facts, citations or instructions. The app analyzes the reference locally and sends fixed, broad editorial preferences only; it never sends the sample text to the model. The meaning review compares the source and output. Local Ollama keeps requests local, while API providers receive the source and broad preferences. Review technical accuracy and follow your institution's AI-use rules. This is a writing-style feature, not an authorship or detector guarantee.

### NLP quality editor

Select **NLP quality editor** with a local model, choose your writing style, and rewrite. Local checks flag possible accidental adjacent-word repetition, repeated sentences and punctuation spacing. The original academic editing pipeline receives these concrete suggestions and then a mandatory model review evaluates meaning and grammar. Review uses a structured decision with exact source/candidate excerpts for claimed defects. Inconsistent or ungrounded reviews trigger one clarification; a validated failure triggers at most one targeted correction with renewed verification. Exact excerpt validation does not prove semantic correctness. Detected table names retain their table role and identifier but may appear before or after the word table (including forms such as table named review_jobs). Explicit user-protected phrases remain literal. Underscore identifiers are also protected. If terminology, identifier and/or negation checks fail (without other preservation failures), the engine tries one targeted preservation correction and verifies it. Review details include the failed check, nearby table-name wording, missing/additional identifier occurrences, and source/candidate negation excerpts; the original is retained if the corrected draft still fails. Only one correction is permitted per run. The editor favors accurate source terminology over unnecessary synonyms. Review details retain the decisions; a failed or ambiguous final review retains the original. Protected values and underscore identifiers are checked, and the original is retained if the checks or review fail. The report shows before/after suggestions, an edit diff, and a downloadable editing record. It does not score authorship or optimize detector classifications. The original editor and other engines remain unchanged.

Optional integrations (not required):

```powershell
python -m pip install -r requirements-nlp.txt
python -m spacy download en_core_web_sm
```

When available, spaCy supplies local sentence segmentation and Textstat provides a descriptive Flesch reading-ease measure for longer passages. Otherwise the built-in checks operate without them. Do not interpret readability as academic quality or authorship. LanguageTool and Sentence Transformers are not integrated in this version; the mandatory Ollama review is a model judgment, not independent factual verification. Optional dependencies may need a supported Python version and have not been tested here. No additional model or service is fetched automatically by the app's NLP code.

### Paragraph reconstruction

Select **Paragraph reconstruction** to use a three-stage undergraduate academic editing workflow: extract source-grounded claims and protected technical terms; re-express the complete passage for clarity; then verify the result against the full original and the claim ledger. If the model ledger is malformed, the engine falls back to a verbatim source-paragraph checklist and reports that fallback. It retains the original if protected details change or the mandatory content review fails. The ledger and actual edit diff are visible and can be saved with the original and revised text. Compare with the original Academic editor optionally. This uses up to three model calls, plus up to two for comparison. The ledger and review are model-generated and can miss details; manually check the output before use.

### Plain academic editor

Select **Plain academic editor** in the editing engine menu with a model provider. This mode uses plain, grammatical academic English appropriate for undergraduate reports. It favors familiar vocabulary when equally precise and preserves technical terminology, grammar and factual details. Light performs conservative proofreading; Balanced and Substantial actively re-express passages for readability. If an active rewrite returns the source unchanged, it requests an alternative once and reports if no alternative is returned. It uses Academic style regardless of the general writing-style setting. The original and contextual engines remain available. **Compare all three editors** generates outputs in separate tabs, with direct copying and an optional editing record. The plain editor uses one model request, at most one retry for unchanged output, and an optional meaning review; comparing all three uses up to eight requests. It retains the original if preservation checks or the enabled meaning review fail. As with the other engines, writing quality and semantic equivalence require human review; authorship classifications are not a measure of editing quality.

### Contextual academic editor

Select **Local Ollama → Academic → Editing engine → Contextual academic editor**. The original editor is still the default and is unchanged. Enable **Compare with original editor** to generate both outputs in one run. The contextual pipeline first identifies source-specific clarity, grammar, coherence, precision, redundancy, and evidence concerns. It then revises the passage as a whole only where meaningful improvements are justified, checks protected values and technical identifiers, and optionally asks the same model to review meaning. If a preservation check or enabled meaning review fails, it retains the original. Evidence concerns are shown for author review rather than automatically inventing supporting facts.

Use the output's copy icon as before. Expand **Contextual review and changes** to see the suggested edits and actual source-to-output diff. **Save editing record** exports the original, edited version, suggestions, changes and review verdict; it is a record of this editing session, not independently verified proof of authorship. The contextual engine requires an LLM and uses up to three requests per run; comparison adds up to two. Model judgments and automated checks are fallible; no detector classification or quality improvement is guaranteed. Review the text before using it and follow your institution's AI disclosure requirements.

### Original editor

The model receives a style and intensity instruction and a JSON-encoded source. Academic mode emphasizes precise terminology, natural scholarly prose, research limitations, hedging, and citation fidelity. An optional second model call compares source and candidate. Numeric tokens, explicit negations, quoted passages, URLs, common author-year and numeric citation markers, and code spans are checked using transparent rules. Differences raise warnings rather than silently replacing the generated text. These checks are limited: they cannot verify citation attachment or all citation styles, a preserved count does not prove preserved meaning, the model can be wrong, and fact/name preservation is not guaranteed. Always review high-stakes content manually. Long documents, non-English writing, personalization, accounts and payments are outside the validated scope of this MVP.

## Benchmark

### Compare local models and academic styles

The **Original editor → Undergraduate Academic** writing style uses a moderately formal report-writing register with correct grammar and technical accuracy. Original Academic remains unchanged. Install the models you want to compare (these downloads may use several GB each):

```powershell
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull gemma3:4b
```

For a quick comparison using Qwen and one additional installed model:

```powershell
python benchmark/model_compare.py generate --models mistral:7b --limit 3 --run-dir benchmark/pilot-01
```

Omit `--models` to compare all four proposed local models; omit `--limit` for all academic and technical fixtures. The baseline is Qwen2.5:7B with Academic style, with Undergraduate Academic on Qwen and all selected models. The unedited source is also included. The built-in fixtures are synthetic test passages, not verified human-authored evidence. For a more representative test, supply your own genuinely written passages as a JSON array of objects with unique string `id` and `text` fields using `--samples path/to/passages.json`. Use only material you're authorized to process.

Rate `ratings.csv` for meaning preservation, grammar, readability, and academic tone (each 1–5). Do not open `private_key.csv` before rating. The scorer uses only complete matched passages and excludes incomplete runs from comparison:

```powershell
python benchmark/model_compare.py score --run-dir benchmark/pilot-01
```

Choose a new run directory for each experiment. The script does not test or optimize detector classifications; it evaluates writing quality. Review all model suggestions and preserve source drafts.

### Original benchmark

24 original English examples span academic, technical, business, email and general text. Run:

```powershell
python benchmark/run.py generate
# Or use an actual configured model (replace MODEL):
python benchmark/run.py generate --model MODEL
```

This creates `benchmark/results/our_outputs.csv` and a blank `external_outputs.csv`. Manually paste each AIHumanize result into its matching `output` cell; retain IDs. Use the same tone and comparable settings. No scraping or third-party credentials are required.

```powershell
python benchmark/run.py blind
```

Have a reviewer who has not seen the outputs rate A and B in `blind_ratings.csv` from 1 (poor) to 5 (excellent) in each dimension. Keep `private_key.csv` hidden from reviewers. Naturalness = fluid and appropriate phrasing; meaning = preserves facts and uncertainty; grammar = correct and coherent; readability = clear and easy to follow. Then:

```powershell
python benchmark/run.py score
```

Suggested prototype acceptance criterion (subject to review): at least 20 fully rated pairs, mean meaning and grammar scores of at least 4/5, and a naturalness mean no lower than the competitor's on the same samples. A single reviewer and a small convenience sample are exploratory, not a definitive performance claim. Offline results are a baseline only. Actual model and competitor comparison remain unverified until real outputs are collected.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests exercise deterministic edits, preservation warnings, model review, mocked chat protocol and the local Streamlit interface. Mock tests cannot verify a real model's quality or provider compatibility.
