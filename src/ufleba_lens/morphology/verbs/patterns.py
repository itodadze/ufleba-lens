"""Source-supported ending preferences for incomplete regular verb paradigms.

Five subject cells can leave the 3PL ending undecidable. Learn screeve/stem-tail
preferences from other complete source paradigms, using >=8 examples and 95%
agreement. Without that support, keep alternative FST paths instead of guessing.
This chooses among compatible patterns; it never overrides an observed cell.
"""

from collections import Counter, defaultdict

from ufleba_lens.morphology.verbs.fst import fit_rules


def _group(rule):
    return (
        rule.lemma,
        rule.source_citation,
        rule.lemma_convention,
        rule.screeve,
        rule.object_person,
        rule.object_number,
        rule.object_role,
    )


class VerbPatternModel:
    def __init__(self, rules=(), *, minimum_support=8, confidence=0.95):
        if minimum_support < 1 or not 0 < confidence <= 1:
            raise ValueError("Invalid support/confidence")
        self.minimum_support, self.confidence = minimum_support, confidence
        self.counts = defaultdict(Counter)
        # Multiple POS/masdar mappings of one citation must not multiply support.
        seen = set()
        for rule in rules:
            key = (
                rule.source_citation,
                rule.screeve,
                rule.object_person,
                rule.object_number,
                rule.object_role,
                rule.pattern,
                rule.stem,
            )
            if key in seen:
                continue
            seen.add(key)
            for length in range(4):
                tail = rule.stem[-length:] if length else ""
                self.counts[(rule.screeve, tail)][rule.pattern] += 1

    @classmethod
    def from_forms(cls, forms):
        groups = defaultdict(list)
        for item in forms:
            a, f = item.analysis, item.analysis.features
            if (
                a.evidence not in {"source_supported", "source_warning"}
                or f.mood
                or f.inverted
            ):
                continue
            key = (
                a.lemma,
                a.source_citation,
                a.lemma_convention,
                f.screeve,
                f.object_person,
                f.object_number,
                f.object_role,
            )
            groups[key].append(item)
        trusted = []
        for values in groups.values():
            cells = defaultdict(set)
            for item in values:
                cells[
                    (item.analysis.features.person, item.analysis.features.number)
                ].add(item.form)
            if len(cells) != 6 or any(len(words) != 1 for words in cells.values()):
                continue
            fitted = fit_rules(values)
            if len(fitted) == 1:
                trusted.extend(fitted)
        return cls(trusted)

    def predict(self, screeve, stem):
        for length in range(min(3, len(stem)), -1, -1):
            counts = self.counts.get((screeve, stem[-length:] if length else ""))
            if not counts or sum(counts.values()) < self.minimum_support:
                continue
            best = counts.most_common()
            if (len(best) == 1 or best[0][1] > best[1][1]) and best[0][1] / sum(
                counts.values()
            ) >= self.confidence:
                return best[0][0]
        return None

    def select(self, rules):
        groups = defaultdict(list)
        for rule in rules:
            groups[_group(rule)].append(rule)
        selected = []
        for candidates in groups.values():
            preferred = [
                rule
                for rule in candidates
                if self.predict(rule.screeve, rule.stem) == rule.pattern
            ]
            selected.extend(preferred or candidates)
        return tuple(selected)
