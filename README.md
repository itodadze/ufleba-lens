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

To reproduce development coverage and source-held-out verb checks:
`PYTHONPATH=src python -m ufleba_lens.evaluation.morphology . --output data/fst/evaluation.json`.
Add `--check-sources` for an exhaustive FST path check (several minutes).
