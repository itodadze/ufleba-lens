"""Retrieve each requested relation, extract evidence, then compose or abstain.

Canonical subqueries are relation templates, not question or passage-ID lookups.
Only facts extracted from the returned hits can support an answer. The proof
trace records deterministic lookups and logical operations, not model thoughts.
"""

from ufleba_lens.qa.claims import parse_claim
from ufleba_lens.qa.composition import compose
from ufleba_lens.qa.concepts import ConceptNormalizer
from ufleba_lens.qa.evidence import EvidenceResponder
from ufleba_lens.qa.facts import RELATIONS, extract_facts, render_fact
from ufleba_lens.qa.language import Plan, Request, plan_question, validate_text
from ufleba_lens.qa.lexical import QuestionLexicon
from ufleba_lens.qa.logic import combine, parse_expression
from ufleba_lens.qa.question import BROAD_FIELDS, infer_relation, interpret


def canonical_query(rule):
    """Expand the relation template with its description, never an answer lookup."""
    return rule.query + " " + rule.label


class Answerer:
    def __init__(self, retriever, *, limit=5, morphology=None):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.retriever, self.limit = retriever, limit
        tokenizer = getattr(getattr(retriever, "bm25", retriever), "tokenizer", None)
        self.lexical = QuestionLexicon(
            morphology or getattr(tokenizer, "morphology", None)
        )
        self.concepts = ConceptNormalizer(self.lexical.morphology)
        self.evidence = EvidenceResponder(retriever, self.concepts)

    def _resolve(self, relation):
        rule = RELATIONS[relation]
        query = canonical_query(rule)
        hits = self.retriever.search(query, limit=self.limit)
        facts = extract_facts((h.passage for h in hits), relation)
        values = {(type(f.value).__name__, f.value, f.unit) for f in facts}
        status = (
            "resolved"
            if len(values) == 1
            else "conflicting_evidence"
            if values
            else "missing_evidence"
        )
        return {
            "relation": relation,
            "label": rule.label,
            "query": query,
            "retrieved_ids": [h.passage.id for h in hits],
            "status": status,
            "facts": facts,
        }

    @staticmethod
    def _public_hop(hop):
        return {**hop, "facts": [f.to_dict() for f in hop["facts"]]}

    def answer(self, text):
        text = validate_text(text)
        whole = interpret(text, self.concepts)
        if whole.field in BROAD_FIELDS:
            plan = Plan((Request(text, None, whole.blocked_reason),))
        else:
            plan = plan_question(text, lexical=self.lexical)
        hops, parts, extracted_hops = {}, [], []
        for request in plan.requests:
            frame = interpret(request.text, self.concepts, context=text)
            inferred = infer_relation(frame)
            relation = request.relation or inferred
            if relation == "marketing_consent" and inferred in {
                "marketing_fee",
                "consent_anytime",
            }:
                relation = inferred
            if frame.blocked_reason or frame.field in BROAD_FIELDS | {
                "amount",
                "sanction",
            }:
                relation = None
            if relation is None:
                extracted = self.evidence.respond(frame)
                if extracted is not None:
                    parts.append(extracted)
                    extracted_hops.append(
                        {
                            "relation": None,
                            "label": "Source-based extractive response",
                            "query": request.text,
                            "status": extracted["status"],
                            "method": "concept_weighted_extractive",
                            "retrieved_ids": sorted(
                                {
                                    i
                                    for trace in extracted["retrieval_trace"]
                                    for i in trace["retrieved_ids"]
                                }
                            ),
                            "retrieval_trace": extracted["retrieval_trace"],
                            "facts": extracted["evidence"],
                        }
                    )
                    continue
                parts.append(
                    {
                        "request": request.text,
                        "relation": None,
                        "status": "unsupported",
                        "answer": None,
                        "value": None,
                        "evidence": [],
                        "reason": frame.blocked_reason
                        or request.reason
                        or "მოთხოვნილი პასუხი ამ წყაროებითა და მხარდაჭერილი ინტერპრეტაციით ვერ დგინდება.",
                    }
                )
                continue
            if relation not in hops:
                hops[relation] = self._resolve(relation)
            hop = hops[relation]
            resolved = hop["status"] == "resolved"
            parts.append(
                {
                    "request": request.text,
                    "relation": relation,
                    "status": hop["status"],
                    "answer_kind": "fact",
                    "answer": render_fact(hop["facts"][0]) if resolved else None,
                    "value": hop["facts"][0].value if resolved else None,
                    "unit": RELATIONS[relation].unit,
                    "evidence": [f.to_dict() for f in hop["facts"]] if resolved else [],
                }
            )
        count = sum(p["status"] == "resolved" for p in parts)
        status = (
            "answered"
            if count == len(parts)
            else "partial"
            if count or any(p["status"] == "partial_evidence" for p in parts)
            else "insufficient_evidence"
            if hops
            else "unsupported"
        )
        composition = compose(plan.composition, parts) if status == "answered" else None
        return {
            "text": validate_text(text),
            "question_analysis": {
                "field": whole.field,
                "concepts": sorted(whole.concepts),
            },
            "status": status,
            "parts": parts,
            "hops": [*[self._public_hop(h) for h in hops.values()], *extracted_hops],
            "answer_kind": "mixed"
            if hops and extracted_hops
            else "extractive"
            if extracted_hops
            else "facts",
            "composition": composition,
            "evidence_passage_ids": sorted(
                {e["passage"]["id"] for p in parts for e in p["evidence"]}
            ),
        }

    def verify(self, text):
        text = validate_text(text)
        try:
            expression = parse_expression(text)
        except ValueError as error:
            return {
                "text": text,
                "truth": "unknown",
                "reason": str(error),
                "tree": None,
                "hops": [],
                "evidence_passage_ids": [],
            }
        hops = {}

        def visit(node):
            if node.op != "atom":
                children = [visit(c) for c in node.children]
                return {
                    "operator": node.op,
                    "truth": combine(node.op, [c["truth"] for c in children]),
                    "children": children,
                }
            claim = parse_claim(node.text, context=text)
            result = {
                "operator": "atom",
                "text": node.text,
                "truth": "unknown",
                "reason": "unsupported_claim",
                "evidence": [],
            }
            if claim is None:
                return result
            if claim.relation not in hops:
                hops[claim.relation] = self._resolve(claim.relation)
            hop = hops[claim.relation]
            result.update(
                relation=claim.relation,
                expected=claim.expected,
                negated=claim.negated,
                reason=hop["status"],
            )
            if hop["status"] != "resolved":
                return result
            actual = hop["facts"][0].value
            equal = type(actual) is type(claim.expected) and actual == claim.expected
            truth = "supported" if equal != claim.negated else "contradicted"
            return {
                **result,
                "actual": actual,
                "truth": truth,
                "evidence": [f.to_dict() for f in hop["facts"]],
            }

        tree = visit(expression)
        return {
            "text": text,
            "truth": tree["truth"],
            "tree": tree,
            "hops": [self._public_hop(h) for h in hops.values()],
            "evidence_passage_ids": sorted(
                {
                    f.passage.id
                    for h in hops.values()
                    if h["status"] == "resolved"
                    for f in h["facts"]
                }
            ),
        }
