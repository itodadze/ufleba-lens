"""Compose proven word analyses without guessing an opaque word's interior."""

from dataclasses import replace

from ufleba_lens.morphology.models import Decomposition, Morpheme


def attach(analysis, host_surface, ending, rule):
    """Append an ending, projecting licensed case-marker loss onto the surface.

    For example, ნივთს + ში is written ნივთში. The dative suffix keeps its
    underlying ს but has an empty surface. This never alters the user's text.
    """
    bases = analysis.decompositions or (
        Decomposition(
            (Morpheme(host_surface, "lexical_form", "opaque_lexical_host"),),
            "lexical_lookup",
            analysis.evidence,
        ),
    )
    results = []
    for base in bases:
        if not base.surface.startswith(host_surface):
            continue
        parts, remaining = [], len(host_surface)
        for part in base.morphemes:
            visible = part.form[:remaining]
            remaining -= len(visible)
            parts.append(
                replace(
                    part,
                    form=visible,
                    underlying=(part.underlying or part.form)
                    if visible != part.form
                    else part.underlying,
                )
            )
        results.append(
            Decomposition(
                tuple(parts) + (ending,), base.rule + "+" + rule, base.evidence
            )
        )
    return tuple(sorted(set(results), key=repr))


def merge(*groups):
    return tuple(sorted({d for group in groups for d in group}, key=repr))
