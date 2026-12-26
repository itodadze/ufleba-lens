"""Conservative affix-template backoff for finite-citation to masdar mappings.

Templates are learned from unambiguous source/review links. A proposed target
must already occur in the noun resources, keep a >=3-character shared stem and
have >=3 training pairs behind its rewrite. Multiple candidate masdars cause
abstention. This is labelled inference, not a verified lemma equivalence.
"""

from collections import Counter
from difflib import SequenceMatcher


class MasdarMapper:
    def __init__(self, pairs, noun_inventory, *, minimum_support=3):
        if minimum_support < 1:
            raise ValueError("minimum_support must be positive")
        self.nouns = set(noun_inventory)
        self.templates = Counter()
        self.minimum_support = minimum_support
        for citation, target in set(pairs):
            if citation == target or target not in self.nouns:
                continue
            match = SequenceMatcher(
                None, citation, target, autojunk=False
            ).find_longest_match()
            if match.size < 3:
                continue
            template = (
                citation[: match.a],
                citation[match.a + match.size :],
                target[: match.b],
                target[match.b + match.size :],
            )
            self.templates[template] += 1

    def predict(self, citation):
        candidates = Counter()
        for (ip, ending, op, output_ending), support in sorted(self.templates.items()):
            if (
                support < self.minimum_support
                or not citation.startswith(ip)
                or ending
                and not citation.endswith(ending)
            ):
                continue
            middle = citation[len(ip) : len(citation) - len(ending) if ending else None]
            if len(middle) < 3:
                continue
            target = op + middle + output_ending
            if target in self.nouns and target.endswith(("ა", "ილი")):
                candidates[target] += support
        if len(candidates) == 1:
            target, support = next(iter(candidates.items()))
            return target, support
        return None, 0
