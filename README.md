# Ufleba Lens

A Georgian NLP university project focused on consumer rights and e-commerce.

Python 3.11+ · Streamlit · pytest

Start with [morphology/analyzer.py](src/ufleba_lens/morphology/analyzer.py), which
connects the morphology modules. Phase 1 language examples live in `prototypes/`.

```sh
python -m pip install -e '.[dev]'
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
reviewed-annotation mode allows comparison. Search and QA remain.
`PYTHONPATH=src python -m ufleba_lens.evaluation.semantics . --output data/semantics/evaluation.json`.
Add `--input-mode automatic` and use `data/semantics/evaluation_raw.json` to evaluate
the raw path separately. These five examples are development checks, not held-out accuracy.
The automatic report also checks 24 authored cases for simple permissions and
obligations, including role changes, action negation and cases requiring abstention.
