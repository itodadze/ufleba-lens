"""Interpolated, add-alpha-smoothed unigram/bigram/trigram word model."""

import math
from collections import Counter

from ufleba_lens.text import normalize

START, END, UNKNOWN = "<start>", "<end>", "<unknown>"


class NgramModel:
    def __init__(self, sentences=(), *, alpha=0.1):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.counts = [Counter() for _ in range(3)]
        self.contexts = [Counter() for _ in range(3)]
        self.sentences = 0
        for sentence in sentences:
            words = [normalize(word) for word in sentence]
            if not words:
                continue
            self.sentences += 1
            padded = [START, START, *words, END]
            for i in range(2, len(padded)):
                for order in (1, 2, 3):
                    gram = tuple(padded[i - order + 1 : i + 1])
                    self.counts[order - 1][gram] += 1
                    self.contexts[order - 1][gram[:-1]] += 1
        self.vocabulary = {word[0] for word in self.counts[0]} | {UNKNOWN, END}

    def probability(self, word, history=()):
        word = normalize(word)
        word = word if word in self.vocabulary else UNKNOWN
        history = tuple(
            w
            if w == START
            else normalize(w)
            if normalize(w) in self.vocabulary
            else UNKNOWN
            for w in history[-2:]
        )
        values, weights = [], []
        for order, weight in ((1, 0.1), (2, 0.3), (3, 0.6)):
            if len(history) < order - 1:
                continue
            context = history[-(order - 1) :] if order > 1 else ()
            denominator = self.contexts[order - 1][context]
            if order > 1 and not denominator:
                continue
            values.append(
                (self.counts[order - 1][(*context, word)] + self.alpha)
                / (denominator + self.alpha * len(self.vocabulary))
            )
            weights.append(weight)
        return sum(v * w for v, w in zip(values, weights, strict=True)) / sum(weights)

    def score(self, words):
        words = [START, START, *(normalize(w) for w in words), END]
        return sum(
            math.log(self.probability(words[i], words[i - 2 : i]))
            for i in range(2, len(words))
        )

    def replacement_gain(self, words, index, replacement):
        if type(index) is not int or not 0 <= index < len(words):
            raise ValueError("replacement index must identify an existing word")
        original = [START, START, *(normalize(w) for w in words), END]
        proposed = list(original)
        position = index + 2
        proposed[position] = normalize(replacement)
        # A trigram substitution affects only this word and its two successors.
        return sum(
            math.log(self.probability(proposed[i], proposed[i - 2 : i]))
            - math.log(self.probability(original[i], original[i - 2 : i]))
            for i in range(position, min(position + 3, len(original)))
        )
