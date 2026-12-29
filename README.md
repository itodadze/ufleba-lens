# Ufleba Lens

Georgian NLP for consumer rights and e-commerce: morphology, spelling and grammar,
sentence meaning, retrieval, summaries, question answering, logic and translation.
Python 3.11+ · Streamlit · pytest

## Run

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
export PYTHONPATH=src
python -m pip install -e '.[dev,semantic,translation]'
python -m pytest
streamlit run app.py
```

Prepare the optional local models separately; the app then loads them offline:

```sh
python -m ufleba_lens.retrieval.embeddings . --download
python -m ufleba_lens.translation.backends.local . --download
```

Models load on demand. The first morphology request may take about a minute to
compile the FSTs. Translation weights require about 3.3 GB in the ignored `.cache/`.

## Project map

All Python modules below live in `src/ufleba_lens/`.

| Location | Responsibility |
| --- | --- |
| `corpus.py`, `paths.py` | Corpus validation and shared project paths |
| `prototypes/` | The nine [Georgian language difficulties](docs/georgian_difficulties.md) |
| `lexicon/` | Import and combine dictionary resources |
| `morphology/` | Noun, verb and lexical FSTs; lexical building and analysis are separate |
| `spelling/` | Typo suggestions, context statistics and named checks in `grammar_rules/` |
| `semantics/`, `fol/` | Meaning graphs and syntax-directed predicate logic |
| `retrieval/`, `summarization/`, `qa/` | Passage search, extractive summaries and evidence-based answers |
| `translation/` | Translation service, diagnostics and reference loaders |
| `translation/transfer/`, `translation/backends/` | Controlled semantic transfer and local pretrained models |
| `ui/` | Streamlit views; `resources.py` owns lazy loading and caches |
| `evaluation/` | Evaluation commands; root-level `tests/` mirrors the source packages |

`data/corpus/annotated.json` contains the 140 annotated sentences;
`data/corpus/sentences.csv` retains their collection metadata. `data/raw/` holds
source dictionaries, while `data/lexicon/` and `data/fst/` hold built resources.
The other domain folders contain reference cases, settings and evaluation reports.

The checker lists its named rules and examples in **Supported grammar rules**.
Runtime lexical properties live in [grammar.json](data/lexicon/grammar.json); catalog sentences are display examples.
The checker explains abstentions and requires compatible prerequisite edits in correction previews.
Search uses 42 passages from 52 corpus sentences, including scoped research findings.
The [Georgian difficulties](docs/georgian_difficulties.md) distinguish implemented behavior from remaining limits.

## Check and evaluate

```sh
ruff check src tests
ruff format --check src tests
python -m pytest
python -m ufleba_lens.evaluation.<module> . --output <report.json>
python -m ufleba_lens.evaluation.suite . --with-vectors --with-translation --output .cache/evaluation/current_suite.json
python -m ufleba_lens.evaluation.qa_paraphrases . --with-vectors --output .cache/evaluation/current_qa.json
python -m ufleba_lens.evaluation.summary_coverage . --with-morphology --output .cache/evaluation/current_summary.json
python -m ufleba_lens.evaluation.reliability . --output .cache/evaluation/current_reliability.json
python -m ufleba_lens.evaluation.qa_broadening . --with-vectors --output .cache/evaluation/current_broad_qa.json
```

Evaluation modules: `morphology`, `spelling`, `semantics`, `retrieval`,
`retrieval_quality`, `summarization`, `qa`, `fol`, `translation_rules`, `translation_models`.
Use `--verify` for retrieval quality, `--with-vectors` for retrieval/QA with E5,
and `--benchmark final_checks.json` for the final translation check.
The Phase 5 suite shares one morphology engine and loads models offline. The QA
round separates development paraphrases from frozen validation questions and
preserves the original baseline. See [evaluation results](docs/evaluation.md).

Grammars and meaning checks have bounded coverage. Neural translations still make
meaning errors; see the [translation error analysis](data/translation/error_analysis.json).
References and reviews need independent bilingual review; outputs are not official
legal translations. Saved reports retain their original run's paths and hashes;
refactors do not rewrite historical results. Regenerate reports when evaluating new code.
