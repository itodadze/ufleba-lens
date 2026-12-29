"""Extractive responses from retrieved quotations, with an explicit audit trail.

Question/source concepts share a lexicon. IDF weights informative concepts;
source-derived aliases expand retrieval vocabulary. Only returned hits can be
quoted. Whole passages preserve conditions, and multi-source selection covers
complementary requested concepts. No question/reference book is loaded here.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict

from ufleba_lens.qa.concepts import GENERIC
from ufleba_lens.qa.facts import extract_facts
from ufleba_lens.text import normalize, tokenize

# These concepts distinguish a requested subject/operation from incidental
# wording in a preamble. All other concepts still contribute to relevance.
_ANCHORS = frozenset(
    {
        "guarantee",
        "defect",
        "repair",
        "error",
        "correct",
        "confirmation",
        "store",
        "signature",
        "unfair",
        "fraud",
        "image",
        "name",
        "payment",
        "unit",
        "research",
        "material",
        "legal_defect",
        "risk",
        "quantity",
        "shipping",
        "marketing",
        "consent",
        "complaint",
        "violation",
        "protect",
        "data",
    }
)


class EvidenceResponder:
    def __init__(self, retriever, normalizer):
        self.retriever, self.normalizer = retriever, normalizer
        self.profiles = {}
        self.text_profiles = {}
        counts, aliases = Counter(), defaultdict(Counter)
        tokenizer = getattr(getattr(retriever, "bm25", retriever), "tokenizer", None)
        for passage in retriever.passages:
            profile = normalizer(passage.title + "\n" + passage.text)
            self.profiles[passage.id] = profile
            self.text_profiles[passage.id] = normalizer(passage.text)
            counts.update(profile)
            for token in tokenize(passage.title + "\n" + passage.text):
                form = normalize(token.form)
                terms = tokenizer(form) if tokenizer else (form,)
                for concept in normalizer(form):
                    for term in terms:
                        aliases[concept][term] += 1
        n = len(self.profiles)
        self.idf = {
            c: math.log1p((n + 0.5) / (count + 0.5)) for c, count in counts.items()
        }
        self.aliases = {
            c: tuple(w for w, _ in words.most_common(3)) for c, words in aliases.items()
        }

    def _weight(self, concepts):
        return sum(self.idf.get(c, 1) for c in concepts)

    @staticmethod
    def _eligible(question, profile, passage):
        c = question.concepts
        if "research" in c and passage.source.kind != "research":
            return False
        if (
            "research" not in c
            and passage.source.kind == "research"
            and question.field not in {"reason", "comparison"}
            and not c & {"clothes", "physical_shop"}
        ):
            return False
        anchors = c & _ANCHORS
        if anchors and not anchors & profile:
            return False
        # Preserve the actual operation: correction is not confirmation;
        # revoking consent is not withdrawing from a purchase contract.
        for required in (
            "fraud",
            "signature",
            "unfair",
            "image",
            "unit",
            "store",
            "quantity",
            "legal_defect",
            "material",
            "shipping",
        ):
            if required in c and required not in profile:
                return False
        if "payment" in c and "payment" not in profile:
            return False
        if "correct" in c and "correct" not in profile:
            return False
        if "risk" in c and "risk" not in profile:
            return False
        if "duty" in c and "duty" not in profile:
            return False
        if "defect" in c and "guarantee" not in c and "defect" not in profile:
            return False
        if "revoke" in c and "revoke" not in profile:
            return False
        if (
            "additional_time" in c
            and "deliver" in c
            and "additional_time" not in profile
        ):
            return False
        if question.field == "remedy" and not profile & {"repair", "replace"}:
            return False
        if (
            question.field == "procedure"
            and "violation" in c
            and "first" not in profile
        ):
            return False
        if question.field == "reason" and not re.search(
            r"განაპირობ|მნიშვნელობა|მიზეზ|მოტივ|რადგან|(?<![ა-ჰ])გამო(?![ა-ჰ])",
            passage.text,
        ):
            return False
        return question.field != "condition" or bool(
            re.search(r"მიიჩნევ|ითვლებ|ჩაითვლ", passage.text)
        )

    def _retrieve(self, question, focus):
        expanded = " ".join(
            dict.fromkeys(
                w for concept in sorted(focus) for w in self.aliases.get(concept, ())
            )
        )
        queries = tuple(dict.fromkeys(q for q in (question.text, expanded) if q))
        hits, trace = {}, []
        for query in queries:
            ranked = self.retriever.search(query, limit=10)
            trace.append(
                {"query": query, "retrieved_ids": [h.passage.id for h in ranked]}
            )
            for rank, hit in enumerate(ranked, 1):
                previous = hits.get(hit.passage.id)
                if previous is None or rank < previous[1]:
                    hits[hit.passage.id] = (hit, rank)
        return hits, trace

    def _rank(self, question, focus, hits):
        c = question.concepts
        total = self._weight(focus)
        paired_return = (
            question.field in {"overview", "comparison"} and {"money", "withdraw"} <= c
        )
        if paired_return:
            focus |= {"fact:withdrawal_days", "fact:refund_days"}
            total = self._weight(focus)
        candidates = []
        for hit, rank in hits.values():
            profile = self.profiles[hit.passage.id]
            if paired_return:
                profile |= frozenset(
                    "fact:" + relation
                    for relation in ("withdrawal_days", "refund_days")
                    if extract_facts((hit.passage,), relation)
                )
            if not self._eligible(question, profile, hit.passage):
                continue
            matched = focus & profile
            coverage = self._weight(matched) / total
            if coverage < 0.45:
                continue
            title = self.normalizer(hit.passage.title)
            text_coverage = (
                self._weight(focus & self.text_profiles[hit.passage.id]) / total
            )
            score = (
                0.5 * coverage
                + 0.5 * text_coverage
                + 0.2 * self._weight(focus & title) / total
                + 0.02 / rank
            )
            candidates.append((score, rank, hit, matched))
        candidates.sort(key=lambda row: (-row[0], row[1], row[2].passage.id))
        return candidates, focus

    @staticmethod
    def _select(candidates, limit):
        chosen, covered = [], set()
        for score, _rank, hit, matched in candidates:
            novel = matched - covered
            if chosen and (not novel or score < 0.65 * candidates[0][0]):
                continue
            chosen.append(hit.passage)
            covered.update(matched)
            if len(chosen) == limit:
                break
        return chosen, covered

    def respond(self, question, *, limit=3):
        if question.blocked_reason or question.field in {
            "duration",
            "start",
            "amount",
            "sanction",
        }:
            return None
        c = question.concepts
        focus = (
            c
            - GENERIC
            - {
                "outside_domain",
                "contact_detail",
                "fee",
                "price",
                "money",
                "less",
                "request",
            }
        )
        if not focus:
            return None
        if not (
            question.explanatory
            or question.field
            in {"person", "permission", "overview", "condition", "remedy", "procedure"}
            or c & _ANCHORS
        ):
            return None
        # Amount, address, case status and date questions cannot be answered by
        # merely returning a nearby general rule. Known fact slots handle time.
        if re.search(
            r"რამდენი (?:ლარი|თანხა)|რომელ (?:წელს|დღეს)|სად |რომელ .*ნომ",
            question.text,
        ):
            return None
        hits, trace = self._retrieve(question, focus)
        candidates, focus = self._rank(question, focus, hits)
        chosen, covered = self._select(candidates, limit)
        if not chosen:
            return None
        required = {c for c in focus if c.startswith("fact:")}
        if (
            question.field == "comparison"
            and {"risk", "carrier", "consumer_handover"} <= question.concepts
        ):
            required |= {"carrier", "consumer_handover"}
        missing = sorted(required - covered)
        evidence = [
            {
                "relation": None,
                "value": None,
                "unit": None,
                "passage": asdict(p),
                "start": 0,
                "end": len(p.text),
                "quote": p.text,
                "scope_origin": "retrieved_quotation",
            }
            for p in chosen
        ]
        return {
            "request": question.text,
            "relation": None,
            "status": "partial_evidence" if missing else "resolved",
            "answer_kind": "extractive",
            "answer": "\n\n".join(p.text for p in chosen),
            "value": None,
            "evidence": evidence,
            "retrieval_trace": trace,
            "matched_concepts": sorted(covered),
            "uncovered_concepts": sorted(focus - covered),
            "missing_required_concepts": missing,
            "reason": "მოთხოვნილი შედარების ყველა ნაწილის მტკიცებულება ვერ მოიძებნა; ქვემოთ მხოლოდ ხელმისაწვდომი ამონარიდებია."
            if missing
            else "პასუხი შერჩეული წყაროს უცვლელი ამონარიდია. პირობები და კვლევის ფარგლები იხილეთ ციტატასთან ერთად.",
        }
