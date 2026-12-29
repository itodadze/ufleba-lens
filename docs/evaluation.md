# Phase 5: evaluation and error analysis

Ufleba Lens evaluates the **Scenario A text pipeline** over Georgian consumer-rights, e-commerce and scoped research passages. This first prospective Phase 5 run is preserved as a historical baseline. The [QA improvement round](#qa-paraphrase-improvement-round) below records subsequent changes; neither run establishes general Georgian accuracy. The complete outputs, model revisions, package versions and 179 input/code hashes are in [results.json](../data/evaluation/results.json). Run timestamp: `2026-12-28T14:06:37.305200+00:00`.

## Reproduce

```sh
export PYTHONPATH=src
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  python -m ufleba_lens.evaluation.suite . --with-vectors --with-translation \
  --output .cache/evaluation/current_suite.json
python -m pytest
ruff check .
ruff format --check .
```

The suite compiles morphology once and uses the existing local model weights. Omitting model flags runs the deterministic components and explicitly lists skipped model evaluations. The first full run can take several minutes. No model download or threshold selection occurs. Results are written atomically, and changes to evaluated source/data during a run cause failure. Pretrained prediction caches are keyed by references, model/decoding identity and inference code.

## Reference protocol

- **Development:** 140 annotated corpus sentences, 142 correction cases, five reference meaning graphs plus 24 modal coverage checks, retrieval/QA fixtures, five FOL examples, and controlled translation checks. These influenced implementation and are not held out.
- **Prospective project checks:** [checks.json](../data/evaluation/checks.json) contains 32 correction cases (16 errors + 16 paired clean controls), 12 retrieval queries (9 relevant + 3 unrelated), 8 questions, 6 statement checks, 8 meaning checks, and 8 FOL checks. Inputs were checked against corpus/development references and literal test examples: **zero exact normalized input overlaps**. Known vocabulary and construction patterns still overlap.
- **Summaries:** [checks.json](../data/summarization/checks.json) has 12 assistant-authored Georgian references, split 6 development / 6 evaluation. Each supplies a fixed candidate passage pack, a query, relevant passage IDs and a two-sentence target. This isolates summarization from retrieval. Packs reuse the same collection and are not source-held-out.
- **Translation:** the existing 20-pair final reference set is rerun in both directions. It was already inspected before Phase 5, so this is a regression/reference check, not a new blind test.
- Fresh reference hashes were recorded in [protocol.json](../data/evaluation/protocol.json) before predictions. The runtime rules, thresholds and reference labels were unchanged after inspecting outputs. These cases are now regression material; future tuning needs new evaluation inputs. References are assistant-authored and await independent Georgian/bilingual review; paired controls and related topics are not independent samples.

## First-run baseline results

Precision/recall/F1 and ROUGE below use **0–1**; BLEU/chrF use **0–100**. Percentages are avoided where small counts would conceal coverage. Correction detection and replacement quality are separate measures.

| Component | Reference scope | Result |
| --- | --- | --- |
| Morphology candidates | Development corpus | Lemma + POS found: 2260/2336; all annotated features found: 1998/2336 |
| Verb paradigm prediction | 300 source paradigms; withheld 3PL cells and citation-disjoint pattern training | 215 exact; 51 include gold plus extras; 2 wrong; 32 abstain |
| Citation-to-masdar mapping | 300 withheld source citations | 184 correct; 1 wrong; 115 abstain; zero held-out citation overlap |
| Correction | 142 development cases | Detection P/R/F1 = 1.0000/0.8537/0.9211; exact corrected sentences 129/142 |
| Correction | 32 prospective cases, 17 edits | 16 detected, 0 false alarms, 1 missed; F1 0.9697; exact corrected sentences 31/32 |
| Meaning graphs | Five development graphs | Role P/R/F1 = 1/1/1; 39 matched role edges; 24/24 existing modal coverage checks |
| Meaning + abstention | Eight prospective cases | 8/8: four supported graphs and four expected abstentions |
| FOL | Eight prospective cases | 7/8 exact status/formula matches; all five supported formulas correct; all three negative controls produce no formula |
| Surface BM25 | Nine relevant prospective queries | Top-1 8/9; recall@5 1.0000 |
| FST BM25 / vector / unfiltered hybrid | Same nine queries | Each top-1 9/9 and recall@5 1.0000; each rejects 0/3 unrelated queries |
| Deployed filtered hybrid | Same nine queries + three negatives | Top-1 8/9; recall@5 0.8889; rejects 2/3 unrelated queries |
| QA | Development, deployed hybrid | 31/31 strict questions; 15/15 statement/evidence matches |
| QA | Prospective, deployed hybrid | 4/8 strict questions; 6/6 statement/evidence matches; fact-slot P/R/F1 = 1.0000/0.6250/0.7692 |
| Summary: surface TextRank | Six evaluation packs | ROUGE-1 F1 0.2850; ROUGE-L F1 0.2093 |
| Summary: FST TextRank | Same six packs | ROUGE-1 F1 0.4961; ROUGE-L F1 0.3756; relevant-source recall 8/14 |
| Summary: lead baseline | Same six packs | ROUGE-1 F1 0.5249; ROUGE-L F1 0.3599 |
| Translation: neural, Georgian → English | Existing 20-pair check | BLEU 40.7447; chrF 63.0151; 20/20 nonempty |
| Translation: hybrid, Georgian → English | Same check | BLEU 38.5248; chrF 59.2438; 19/20 nonempty; one guarded abstention |
| Translation: neural/hybrid, English → Georgian | Same check | BLEU 24.9728; chrF 63.4709; 20/20 nonempty |

Morphology scores measure whether gold is **among candidate analyses**, not contextual disambiguation. Source holdouts measure agreement with dictionary paradigms rather than expert sentence annotations. Correction F1 concerns detected spans; top-1 replacement rate and dependency-valid whole-sentence previews are retained separately in JSON. Fresh corrections had zero incompatible top-1 selections. QA exact matches require status, fact values **and evidence IDs**; fact-slot scoring keeps types (`false` differs from `0`). Meaning graph F1 uses the authored surface-token graph scheme, not a general dependency treebank.

ROUGE uses NFC/casefold Unicode word/number tokens, clipped unigram overlap and whole-summary longest common subsequence; there is no English stemming, ASCII-only tokenization or ROUGE-Lsum. Scores are macro means over cases, including empty outputs. See [Lin (2004)](https://aclanthology.org/W04-1013/). The lead baseline takes the first two complete source sentences. TextRank preserves passage groups and can exceed its target; overruns and lengths are reported, so this is not an equal-length comparison. FST TextRank improves on the surface variant here, but **does not beat lead on ROUGE-1**. It reproduces 10/10 selected source sentences exactly in the six evaluation packs; exact quoting does not establish completeness or correct legal interpretation.

BLEU/chrF include empty translations in denominators and retain SacreBLEU signatures. Zero meaning mismatches is not a success when the controlled meaning comparator has **zero available comparisons** on these broad translations. ASR/TTS and WER/CER are not evaluated in this agreed text-only project scope.

## Error analysis and next development targets

| Level / example | Observed behavior | Implication and next development work |
| --- | --- | --- |
| Morphology: withheld `წერს` family | One recorded `დაწერა/დაწერს` paradigm proposes both `წერან` and source `წერენ` | Candidate inclusion overstates exact prediction. Improve pattern selection on development paradigms and keep source citation holdouts separate. |
| Correction G10: `კარგი წერილმა.` | Misses reference correction `კარგმა წერილმა.` | Review FST alternatives and conservative modifier-link eligibility. Preserve the miss rather than adding a sentence-specific answer. |
| QA Q02: `ინტერნეტით შეძენილი საქონლის დაბრუნებისთვის რამდენი დღე მაქვს?` | Returns `unsupported` despite a 14-day answer in P006 | Intent recognition is narrower than retrieval. Expand question construction/paraphrase handling using a separate development set. |
| QA Q08: refund-period start | Correctly returns no answer, but labels it `unsupported` instead of expected `insufficient_evidence` | Strict status mismatch is kept; distinguish unrecognized questions from missing evidence. All other missed new questions are also retained. |
| Retrieval R07 / R10 | Rejects the relevant advertising-photo query; accepts unrelated annual-leave query with P029 | Current relevance filtering trades coverage for fewer false accepts. Improve context-sensitive relevance on development negatives, then evaluate on new queries. |
| Summary S04 / S08 | S04 selects only P019, omitting consent requirements/options; S08 selects P011/P012 and omits P027/P029 | Best-query-coverage passage selection can miss complementary information. Develop diversity/coverage-aware selection with explicit budgets and references that preserve conditions. |
| FOL F06 | Returns no formula, but `unsupported` instead of expected `ambiguous` | Safe rejection and reason classification are separate. Result stays 7/8 under the frozen strict labels; it is not counted as 8/8. |
| Translation F02, Georgian → English | Translates consent withdrawal as “issue the consent” | Lexical overlap can conceal reversed action meaning. Independent bilingual review and broader semantic comparison remain necessary. |

These are observed error categories, not independently validated causal diagnoses. At this first measurement, no runtime repairs had been fitted to the prospective set. These examples became regression material after inspection. The quality priorities identified were **QA paraphrase coverage, retrieval rejection errors, and complementary-source summarization**; subsequent QA work is measured separately below. Independent reference review and new, preferably source-grouped evaluation inputs should precede stronger claims. An end-to-end question → retrieval → answer evaluation is included; summarization itself is measured on supplied packs, not retrieval outputs.

Historical report audit: 12 reports have changed/missing declared inputs, 1 match their declared hashes, and 1 lack declared fingerprints. Older files are preserved as history; current suite results should be used for the project presentation. Matching declared hashes does not prove that an old report declared every dependency.

## QA paraphrase improvement round

The question planner now recognizes scoped word families for internet/web purchases, confirmation, replacement and period starts ([phrasing.py](../src/ufleba_lens/qa/phrasing.py), [language.py](../src/ufleba_lens/qa/language.py)). These are lexical/construction features, not full-question answer mappings. Question-specific aliases are kept separate from declarative claim interpretation. Facts, quantities and citations still come from the retrieved passages.

Additional guards distinguish charges from periods, acknowledgment from cancellation/change, generic rules from individual occurrences, and explicit contractual periods (including Georgian number words) from the default delivery period. An introductory purchase statement is attached to the next request, preserving qualifiers. Unknown coordinated requests stay visible as unresolved parts.

The separate [development set](../data/qa/paraphrases.json) contains 32 questions and four statement controls. A [new validation set](../data/qa/paraphrase_validation.json) contains 24 questions and four statements; its references were frozen before implementation in [the round protocol](../data/qa/paraphrase_protocol.json). Baseline validation outputs were saved without inspecting them during development. The candidate source snapshot was fixed before validation; no post-validation tuning was performed. Exact validation inputs were checked against existing QA sets and literal tests. These are authored recombinations over known domains, not independent/source-held-out gold.

| Set / metric | Before | After |
| --- | --- | --- |
| Separate development questions | 13/32 | 32/32 |
| New validation questions, strict status + facts + sources | 11/24 | 22/24 |
| Validation fact-slot F1 | 0.3333 | 0.8800 |
| Validation unsupported / missing-evidence controls | 9/12 | 12/12 |
| Validation statements | 4/4 | 4/4 |
| Original Phase 5 questions (regression) | 4/8 | 8/8 |
| Original development questions / statements | 31/31 · 15/15 | 31/31 · 15/15 |

Both surface BM25 and the deployed FST/E5/filtered-hybrid answerer produced the same new QA results. All 12 validation evidence quotations reproduce their source spans exactly. The deployed answerer was also checked in Streamlit for a supported paraphrase, unsupported cancellation question and recognized question lacking evidence.

Two validation failures remain under the frozen labels:

- **P09:** `შეცვალოს` is not covered by the replacement word-family pattern; the question is rejected. Georgian stem alternation is a reason to investigate FST-backed normalization on a new development set.
- **P11:** a question about money returning with `ბრუნდება` is assigned the purchase-return period rather than the refund-payment period. Both source periods happen to be 14 days, but the relation and citation are wrong, so this counts as a failure. Recognition of the quantity alone would conceal the error.

The [before report](../data/evaluation/qa_paraphrase_baseline_evaluation.json) and [candidate report](../data/evaluation/qa_paraphrase_evaluation.json) preserve every prediction and their source/reference identities; the original Phase 5 report is unchanged. Validation is now regression data. Remaining development targets are inflected verb normalization, precise separation of related legal clocks, and the previously observed retrieval/summary coverage gaps.

Re-run the current QA candidate (existing local model required):

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  python -m ufleba_lens.evaluation.qa_paraphrases . --with-vectors \
  --output .cache/evaluation/current_qa.json
```

The evaluator rejects changed frozen references and protects baseline outputs. The full-suite command above writes a separate current report because the first-run baseline has a different QA implementation.

## Summary coverage improvement round

The selector now considers complementary passage groups instead of keeping only those tied for the largest query overlap ([selection.py](../src/ufleba_lens/summarization/selection.py)). It keeps the original strongest-match first choice, then favors additional query coverage per sentence, TF-IDF marginal relevance and TextRank centrality. Low-overlap candidates are filtered. A narrow query already covered by the first passage is not padded. These are fixed statistical heuristics, not semantic completeness proofs; no passage IDs, topic allowlists or evaluation labels select output.

Complete passage groups preserve internal conditions, exceptions and sentence order. Only the first group can exceed the target; subsequent groups must fit the remaining capacity. Exact repetitions are removed without merging rules that differ by negation or quantity. The app reports source-group overruns and eligible omitted passages, and retains all selected source contexts. An empty omission list does not establish that every requested fact is covered.

The [new checks](../data/summarization/coverage_checks.json) contain eight development and eight validation cases, with source-anchored information units and alternative supporting passages. Query/budget pairs deliberately repeat a request at different targets; these are dependent examples, not 16 independent observations. One fact supported by alternative sources earns credit once. The [protocol](../data/summarization/coverage_protocol.json) froze annotations before implementation. Validation predictions were withheld while developing, and the candidate was not tuned after validation inspection. Existing report files remain unchanged.

| FST-normalized measure | Before | After |
| --- | --- | --- |
| Development information units | 11/23 | 18/23 |
| Validation information units | 14/23 | 18/23 |
| Validation coverage relative to budget-policy upper bound | 14/19 | 18/19 |
| Validation cases covering all requested units | 3/8 | 4/8 |
| Validation selected source sentences | 14 | 18 |
| Validation Unicode output tokens | 225 | 284 |
| Validation exact source quotations | 14/14 | 18/18 |
| Validation first-group overruns | 2 | 2 |
| Validation ROUGE-1 F1 | 0.2580 | 0.3207 |
| Validation ROUGE-L F1 | 0.2075 | 0.2285 |

Target settings are identical before/after. Outputs grow because the old selector often stopped early; increased coverage is not an equal-output-length comparison. The tiny-pack exhaustive upper bound selects any complete groups under the same capacity policy, including the allowed first-group overrun. It evaluates capacity only and is never used by the runtime selector. Three validation cases cannot cover every requested unit at their chosen targets. Surface-token selection also improves (12/23 → 16/23 units), but remains weaker here than FST-normalized selection.

Examples and remaining limits:

- With four sentences, the consent development case now covers requirement, time, form and fee. With two, it covers only two units. The deployed Streamlit search/summary path was checked with full FST normalization and produced four source-linked sentences for the four-part consent topic.
- The three-sentence validation return/refund request includes both the purchase-return window and its start, plus the distinct refund-payment rule with delivery cost. Risk comparisons likewise retain both the carrier condition and the general agreement exception when two sentences are available.
- **V_PROTECTION_4** still omits first contacting the trader, despite spare capacity. Its lexical overlap is below the relevance cutoff; the omission metadata does not detect this semantic gap. A future improvement needs separate development examples and new validation, rather than retuning this case.
- In development, the guarantee case misses the duration after choosing the short additional-protection passage; the fuller three-sentence group no longer fits. This illustrates greedy selection's limitations. Development ROUGE-L slightly decreases (0.2857 → 0.2769) even though information coverage increases; neither metric is hidden.
- Required-unit annotations test the requested facts and quoted conditions, not independent legal correctness or complete answerability. All references reuse known corpus topics and require independent Georgian review. Summary quality still depends on the retrieved candidate pack; evidence excluded by retrieval cannot be recovered by this selector.

The [before report](../data/evaluation/summary_coverage_baseline_evaluation.json) and [candidate report](../data/evaluation/summary_coverage_evaluation.json) retain all outputs, lengths, omissions and source/reference hashes. The older six-case summary check is now a regression: relevant-source recall rises from 8/14 to 9/14; ROUGE-1 changes from 0.4961 to 0.4965 and ROUGE-L from 0.3756 to 0.3784. It is not new validation evidence. After this inspection the new set is also regression material.

Reproduce the current summary measurement without replacing historical files:

```sh
python -m ufleba_lens.evaluation.summary_coverage . --with-morphology \
  --output .cache/evaluation/current_summary.json
```

## QA safety, retrieval relevance and summary diagnostics

This round adds FST-backed return/replacement concepts, distinguishes goods-return and refund-payment clocks, and explains ambiguous requests. Facts and exact quotations still come from retrieved evidence. Search now uses IDF-weighted query support, a semantic compatibility floor, and nearest-negative comparisons against 24 stored development examples. Accepted hits can be ordered by informative-term support; displayed fusion scores retain their original values. This is a fitted rejection heuristic, not an unsupported-topic oracle or an exact-question answer table.

Summary outputs now distinguish **budget omissions** from **uncertain lexical relevance despite spare capacity**. Weak, unselected candidates are listed for review. These warnings expose possible gaps; they neither identify every missing fact nor establish semantic completeness. Source selection and quotations remain unchanged from the preceding summary round.

The [frozen protocol](../data/evaluation/reliability_protocol.json) preserves reference hashes, earlier report hashes and the earlier retrieval configuration. The [checks](../data/evaluation/reliability_checks.json) separate 16 QA / 22 retrieval / 3 summary development cases from 12 QA / 12 retrieval / 3 summary validation cases. Policy selection also uses previously inspected retrieval development/regression queries. The validation split was excluded from policy fitting and its baseline predictions were withheld until the candidate was frozen. All references are authored recombinations over known topics, with reused statement controls; they need independent Georgian review.

| New validation measure | Before | Frozen candidate |
| --- | --- | --- |
| QA strict status + relation/value + source matches | 9/12 | 12/12 |
| QA fact-slot F1 | 0.7143 | 1.0000 |
| Retrieval positive queries: top-1 | 5/6 | 5/6 |
| Retrieval positive queries: recall@5 | 1.0000 | 1.0000 |
| Retrieval unrelated queries correctly rejected | 3/6 | 3/6 |
| Summary diagnostic expectations | 2/3 | 3/3 |

**Retrieval generalization remains limited.** The new development set improves from 10/12 to 11/12 top-1 and 5/10 to 10/10 negative rejection, but the new validation metrics do not improve. Tax declaration, rental-deposit return and police-fine queries still return consumer-rights passages. The free-consent-withdrawal source is fourth rather than first. The older advertising-photo false rejection and annual-leave false acceptance are repaired (9/9 positive top-1 and 3/3 negative rejection on that now-reused set). Those historical fixes are regression results, not fresh accuracy claims.

The original 31 QA questions and earlier 24 paraphrases pass. The frozen candidate exposed one older Phase 5 guarantee-question regression (7/8): the FST supplied several dictionary change/exchange lemmas for the same surface form, while the question-concept lexicon recognized only some of them. A subsequent lexical repair maps compatible change/exchange lemmas to the same bounded concept while still abstaining on conflicting concepts. The [fresh-validation snapshot](../data/evaluation/reliability_evaluation.json) is preserved unchanged; the [subsequent regression audit](../data/evaluation/reliability_regression_evaluation.json) explicitly records that its reused splits are no longer blind validation. The audit restores the older Phase 5 QA set to 8/8, preserves 31/31 original and 24/24 paraphrase questions, and retains the same 12/12 reused validation QA and retrieval/summary results. No thresholds were retuned after validation inspection.

The [baseline](../data/evaluation/reliability_baseline_evaluation.json) and both candidate reports retain per-case outputs, exact-quote checks, source/data fingerprints, policy settings and environments. Streamlit was exercised with the full local FST/E5 resources for a refund question and photo search; the spare-capacity summary warning has an automated UI check. No new dependencies or external inference calls were added.

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  python -m ufleba_lens.evaluation.reliability . \
  --output .cache/evaluation/current_reliability.json
```

Reruns reproduce known checks and are regression measurements. Add `--development-only` to inspect development diagnostics and a policy proposal without applying it. The command protects stored project data/reports from overwrites.

## Broader source-based question answering

QA now has two response paths. Precise quantities and known propositions retain checked fact extraction and named multi-hop inference. Definitions, procedures, comparisons and research explanations can instead retrieve and quote relevant source passages without first mapping the whole question to a predefined fact. The interface labels these as **source-based responses**, displays research scope, and exposes the requested answer field and matching concepts. Missing evidence for a supported comparison remains visible as a partial response.

The implementation separates [word-family normalization](../src/ufleba_lens/qa/concepts.py), [question fields and scope constraints](../src/ufleba_lens/qa/question.py), and [retrieved-evidence selection](../src/ufleba_lens/qa/evidence.py). The [task vocabulary](../data/qa/vocabulary.json) contains word families and a few phrase features; it contains no complete questions, passage IDs, answer values or reference lookups. FST readings supplement surface forms. Source-derived aliases expand retrieval; IDF-weighted concept coverage, quoted-text coverage, title relevance and retrieval rank select complementary passages. Only returned hits can supply quotations. Existing BM25/E5 resources are reused, with no new models, dependencies or external inference calls.

The [protocol](../data/qa/broad_protocol.json) freezes 44 development and 32 validation questions and protects five earlier reports. Baseline predictions for validation were withheld until the candidate was frozen. Development also included informal defect descriptions, missing-source checks, changed source wording, renamed passage IDs and misleading nearby questions. References are assistant-authored recombinations over the same collection, not independent human or source-held-out gold.

| Measure | Before | Frozen candidate |
| --- | --- | --- |
| Development: deployed QA, required/allowed sources and fact values | 11/44 | 44/44 |
| Validation: deployed QA, same strict reference criteria | 7/32 | 29/32 |
| Validation: precise fact questions | 0/6 | 6/6 |
| Validation: explanatory/comparison source responses | 1/20 | 17/20 |
| Validation: expected abstentions | 6/6 | 6/6 |
| Validation: plain BM25 QA, all cases | 7/32 | 30/32 |

The live Streamlit app was restarted and checked with a conversational broken-telephone question. It returned the repair/replacement quotation from P003, labelled it as a source-based response, and displayed the original source link and the feasibility/proportional-cost qualification in its evidence context.

All 25 quotations emitted by deployed QA on validation reproduce their source spans exactly. Source matching and quote fidelity do not establish complete semantic answers or independent legal correctness. Extractive responses preserve full passages and their conditions; they are not newly generated explanations or additional logical deductions. Hybrid search does not outperform plain BM25 on this small set.

Remaining deployed validation mismatches, retained without post-validation tuning:

- **V08:** the commercial-guarantee explanation cites P042, which is an allowed relevant source, but omits the additionally required P001. This is a strict source-coverage mismatch; the reference is not relaxed after inspection.
- **V10:** the receipt/accessibility question is incorrectly classified as a period-start request and rejected. The appropriate source is P014.
- **V18:** an additional-delivery-time situation retrieves P042 (additional guarantee protection) instead of P024. Shared wording is insufficient to establish the correct topic. This is an irrelevant-source error.

All earlier question suites pass: original 31/31, development paraphrases 32/32, earlier paraphrase validation 24/24, original Phase 5 8/8, and the two reliability sets 16/16 and 12/12. They are regression checks, not fresh generalization evidence. The [baseline](../data/evaluation/qa_broadening_baseline_evaluation.json) and [candidate](../data/evaluation/qa_broadening_evaluation.json) preserve complete per-case responses, retrieval traces, source/data fingerprints and model environments. No runtime changes were fitted to the new validation failures; this set is now regression material.

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  python -m ufleba_lens.evaluation.qa_broadening . --with-vectors \
  --output .cache/evaluation/current_broad_qa.json
```

Omit `--with-vectors` for the plain BM25 path; add `--development-only` to restrict predictions to development questions. Reruns protect stored project data/reports and are measurements on known inputs.

## Cultural and research significance

[META-NET’s *Europe’s Languages in the Digital Age*](https://european-language-equality.eu/meta-net-white-paper-series/) connects language resources and text/translation technologies with multilingual digital participation. Ufleba Lens applies that motivation to a small Georgian task: reading consumer-rights information, finding evidence and examining answers in Georgian. This is a domain prototype, not evidence of comprehensive language support; the original series does not itself provide a Georgian-language assessment.

The Georgian *Technological Alphabet* project describes a broader goal of Georgian-language computational support and multilingual translation ([Pkhakadze et al., AMIM 25(2), 2020, pp. 152–153](https://geoanbani.com/TbiLLAI/files/AMIM%20Vol.25%20No.2,%202020.pdf#page=152)). Our modular corpus → morphology → meaning → retrieval/QA/translation pipeline is a small educational step in that direction. Reusable annotations, explicit uncertainty and reproducible failures are more useful contributions than treating a tiny corpus or pretrained model as complete understanding.

This note supplies the Phase 5 methods, results and error-analysis material. The final submission still needs the professor’s complete eight-section technical report, student/project details, an architecture diagram, and a prepared demonstration/defence. Independent Georgian and bilingual reference review remains open.
