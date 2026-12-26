"""Pattern preference requires independent support and retains uncertainty."""

from ufleba_lens.morphology.verbs.fst import VerbRule, fit_rules, rule_forms
from ufleba_lens.morphology.verbs.patterns import VerbPatternModel


def rule(stem, pattern="v_s_en", citation=None):
    return VerbRule(
        "კეთება",
        citation or stem + "ს",
        "future",
        "",
        stem,
        pattern,
        evidence="source_supported",
    )


def test_strong_stem_tail_preference_resolves_a_withheld_ending():
    training = [
        rule(stem)
        for stem in (
            "აკეთებ",
            "აშენებ",
            "ამზადებ",
            "ასრულებ",
            "ადასტურებ",
            "აბარებ",
            "ამატებ",
            "არიგებ",
        )
    ]
    model = VerbPatternModel.from_forms(
        [form for item in training for form in rule_forms(item)]
    )
    held_out = rule("ანაცვლებ")
    incomplete = rule_forms(held_out)[:5]
    candidates = fit_rules(incomplete)
    assert {r.pattern for r in candidates} == {"v_s_en", "v_s_an"}
    assert {r.pattern for r in model.select(candidates)} == {"v_s_en"}
    assert model.predict("aorist", "ანაცვლებ") is None


def test_small_or_conflicting_samples_do_not_force_a_choice():
    candidate = rule("წერ")
    assert VerbPatternModel([candidate] * 20).predict("future", "წერ") is None
    examples = [rule("აბარებ", citation=str(i)) for i in range(7)]
    examples += [rule("აბარებ", "v_s_an", citation="სხვა")]
    model = VerbPatternModel(examples)
    assert model.predict("future", "აბარებ") is None
    candidates = fit_rules(rule_forms(candidate)[:5])
    assert model.select(candidates) == candidates
