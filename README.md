# Ufleba Lens

A Georgian NLP university project focused on consumer rights and e-commerce.

Python 3.11+ · Streamlit · pytest

Start with [morphology/analyzer.py](src/ufleba_lens/morphology/analyzer.py), which
connects the morphology modules. Phase 1 language examples live in `prototypes/`.

```sh
python -m pip install -e '.[dev,semantic]'
PYTHONPATH=src python -m ufleba_lens.retrieval.embeddings . --download
python -m pytest
PYTHONPATH=src streamlit run app.py
```

The morphology demo analyzes Georgian text and generates word forms using the
noun, verb and lexical FSTs. The first analysis compiles the local resources
(about a minute); subsequent requests reuse them. Ambiguous readings remain visible.
Analyses include rule-supported stem/affix breakdowns; unsupported lexical interiors
stay explicitly marked as unavailable or partial.
The checker tab ranks typo suggestions with edit distance and word n-grams, and
checks supported agreement patterns. Short, clear purchase/delivery clauses have
automatic goods-object case checks; other clause/modifier checks accept explicit
syntax links. Edits are applied only to a user-selected preview.
Cardinal–noun checks preserve case and allow up to two intervening adjectives;
suggestions that depend on an adjective spelling repair are labelled conditional.
Syntax coverage is partial. Checker metrics use authored development examples,
so they should not be interpreted as general Georgian-language accuracy.

To reproduce development coverage and source-held-out verb checks:
`PYTHONPATH=src python -m ufleba_lens.evaluation.morphology . --output data/fst/evaluation.json`.
Add `--check-sources` for an exhaustive FST path check (several minutes).

Checker diagnostics:
`PYTHONPATH=src python -m ufleba_lens.evaluation.spelling . --output data/spelling/evaluation.json`.

The **Sentence meaning** tab accepts raw text through the FST → contextual selection
→ meaning graph pipeline. Seven construction patterns cover dependencies, roles,
references and scoped conditions; other sentences may remain unsupported. The
reviewed-annotation mode allows comparison.
`PYTHONPATH=src python -m ufleba_lens.evaluation.semantics . --output data/semantics/evaluation.json`.
Add `--input-mode automatic` and use `data/semantics/evaluation_raw.json` to evaluate
the raw path separately. These five examples are development checks, not held-out accuracy.
The automatic report also checks 24 authored cases for simple permissions and
obligations, including role changes, action negation and cases requiring abstention.

Search data starts with 20 source-linked passages in `data/retrieval/passages.json`.
Their quoted text, citations and contextual qualifications are checked against the
annotated corpus: `PYTHONPATH=src python -m ufleba_lens.retrieval.passages .`.
The **Search passages** tab compares BM25, local E5 cosine similarity and hybrid
reciprocal-rank fusion. BM25 supports exact forms or unambiguous FST lemmas;
embeddings use original text. Citations and context accompany every result.
Model preparation downloads a pinned revision into the ignored `.cache/` directory;
subsequent app loading is offline. Nearest vectors do not establish that an answer exists.
Retrieval diagnostics: `PYTHONPATH=src python -m ufleba_lens.evaluation.retrieval . --output data/retrieval/evaluation.json`.
Add `--with-vectors --output data/retrieval/evaluation_hybrid.json` to compare all
methods on the keyword queries and eight additional development paraphrases.

Search now filters weak evidence and can return no matches. A stronger BM25 fusion
weight regressed on fresh queries, so the original balance is retained.
Reproduce the frozen-settings check with
`PYTHONPATH=src python -m ufleba_lens.evaluation.retrieval_quality . --verify --output data/retrieval/quality_evaluation.json`.

Search results include an extractive summary: select passages with the best query
coverage, with TF-IDF cosine TextRank ranking ties. Quoted sentences retain source
offsets and context; passage groups stay together, so the sentence target is soft.
Only exact normalized repetitions are removed. This is a summary of retrieved
evidence; retrieval mistakes can still affect it.

The **Questions & verification** tab retrieves each requested fact separately,
extracts quoted rules and composes supported answers. Its bounded Georgian
patterns preserve missing parts and use three-valued AND/OR/NOT for statements.
[Development checks](data/qa/checks.json) include 20 questions (six requiring
multiple passages) and 15 statements; these are not general accuracy estimates.
`PYTHONPATH=src python -m ufleba_lens.evaluation.qa . --output data/qa/evaluation.json`.
Add `--with-vectors --output data/qa/evaluation_hybrid.json` for the deployed pipeline.

The **Logic formulas** tab uses a controlled syntax-directed grammar for universal,
existential, negative, conditional and obligation constructions. Five references
include two corpus quotations and three labelled exercises. Obligations use a
first-order relation over action types; execution and unresolved negation scope
are not inferred. `PYTHONPATH=src python -m ufleba_lens.evaluation.fol . --output data/fol/evaluation.json`.

The **Text translation** tab combines checked semantic transfer with local
[Tbilisi AI Lab models](https://huggingface.co/tbilisi-ai-lab/english-georgian-translation)
for both directions, selected through development comparisons. Install `.[translation]`,
then prepare the pinned models:
`PYTHONPATH=src python -m ufleba_lens.translation.pretrained . --download` (about 3.3 GB).
The app then runs offline. Digit, currency and time-unit changes are flagged; full meaning checks require
both sentences to fit the controlled grammar. The selected models use Apache-2.0.
Outputs are not official legal translations.
Broad evaluation: `PYTHONPATH=src python -m ufleba_lens.evaluation.translation_neural . --output data/translation/evaluation_neural.json`.
The original 40 pairs are now diagnostic/development evidence. A fresh 20-pair check
was frozen before final-model inference: add `--benchmark final_checks.json --output data/translation/final_evaluation.json`.
References and manual error notes are assistant-authored
and need independent bilingual review. BLEU/chrF do not establish legal accuracy.
[Error analysis](data/translation/error_analysis.json) records the remaining role,
legal-term and numerical failures; diagnostic checks do not catch all of them.
Controlled-grammar diagnostics:
`PYTHONPATH=src python -m ufleba_lens.evaluation.translation . --output data/translation/evaluation.json`
records directional BLEU/chrF, meaning checks, rejection cases and corpus coverage.
