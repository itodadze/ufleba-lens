"""Lexical morphology: source-resource building and runtime finite-state analysis."""

from ufleba_lens.morphology.lexical.builder import build_lexical
from ufleba_lens.morphology.lexical.fst import LexicalFST

__all__ = ["LexicalFST", "build_lexical"]
