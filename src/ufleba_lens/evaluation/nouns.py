"""Report noun coverage and resource-held-out inference without training on gold.

The corpus is development data: its words informed explicit lexical reviews.
The separate held-out check removes sampled noun lemmas from suffix training and
withholds their inflected forms from prediction. Its references are dictionary
forms, not an independent expert gold standard or sentence-level POS accuracy.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from ufleba_lens.morphology.nouns.fst import NounFST, realizations
from ufleba_lens.morphology.nouns.lexicon import Evidence, assess
from ufleba_lens.morphology.nouns.suffixes import SuffixModel


def evaluate_nouns(
    lexicon: str | Path,
    corpus: str | Path,
    proposals: str | Path,
    *,
    sample_size: int = 300,
) -> dict:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    lexicon, corpus, proposals = map(Path, (lexicon, corpus, proposals))
    nouns = NounFST.from_csv(lexicon)
    known = {entry.lemma for entry in nouns.entries}
    data = json.loads(corpus.read_text(encoding="utf-8"))
    corpus_lemmas = set()
    checked = correct = 0
    misses = []
    for sentence in data["sentences"]:
        for token in sentence["tokens"]:
            for component in token["components"]:
                if component["part_of_speech"] != "noun":
                    continue
                corpus_lemmas.add(component["lemma"])
                features = component["features"]
                if (
                    len(token["components"]) != 1
                    or component["form"] != token["form"]
                    or not features.get("case")
                    or not features.get("number")
                ):
                    continue
                checked += 1
                readings = nouns.analyze(token["form"])
                found = any(
                    (r.lemma, r.case, r.number)
                    == (component["lemma"], features["case"], features["number"])
                    for r in readings
                )
                correct += found
                if not found:
                    misses.append(
                        {
                            "sentence_id": sentence["id"],
                            "token_id": token["id"],
                            "form": token["form"],
                            "lemma": component["lemma"],
                            "case": features["case"],
                            "number": features["number"],
                        }
                    )
    eligible = {}
    with gzip.open(proposals, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if (
                record["decision"] != "source_supported"
                or len(record["accepted_entries"]) != 1
            ):
                continue
            word = record["lemma"]
            gold = {
                o["form"]
                for o in record["observations"]
                if (o["case"], o["number"]) == ("genitive", "singular")
            }
            if gold:
                eligible[word] = gold
    held_out = sorted(
        eligible, key=lambda word: hashlib.sha256(word.encode()).digest()
    )[:sample_size]
    training = [
        entry
        for entry in nouns.entries
        if entry.lemma not in held_out
        and entry.evidence in {"source_supported", "manual_review", "seed_review"}
    ]
    model = SuffixModel(training)
    results = Counter()
    errors = []
    for lemma in held_out:
        item = Evidence(
            lemma,
            observations=[{"form": lemma, "case": "nominative", "number": "singular"}],
        )
        result = assess(item)
        prediction = (
            result["entries"][0] if result["status"] == "rule_inferred" else None
        )
        if prediction is None and result["reason"] == "multiple_supported_patterns":
            prediction, _ = model.predict(lemma, result["entries"])
        if prediction is None:
            results["abstained"] += 1
            continue
        results["predicted"] += 1
        forms = realizations(prediction, case="genitive", number="singular")
        if set(forms) & eligible[lemma]:
            results["correct_genitives"] += 1
        else:
            results["incorrect_genitives"] += 1
            errors.append(
                {
                    "lemma": lemma,
                    "predicted": forms,
                    "source_forms": sorted(eligible[lemma]),
                }
            )
    with lexicon.open(encoding="utf-8", newline="") as stream:
        origins = Counter(row["decision"] for row in csv.DictReader(stream))
    return {
        "lexicon_entries": len(nouns.entries),
        "lexicon_lemmas": len(known),
        "entries_by_origin": dict(origins),
        "corpus_development_check": {
            "noun_lemmas": len(corpus_lemmas),
            "covered_lemmas": len(corpus_lemmas & known),
            "missing_lemmas": sorted(corpus_lemmas - known),
            "standalone_tokens_checked": checked,
            "gold_reading_found": correct,
            "misses": misses,
            "note": "Development coverage and gold-reading recall among all candidates; not held-out accuracy. Bound noun components are excluded from token scoring.",
        },
        "resource_held_out_check": {
            "held_out_lemmas": len(held_out),
            "training_entries": len(training),
            "training_held_out_overlap": len(
                {entry.lemma for entry in training} & set(held_out)
            ),
            **{
                key: results[key]
                for key in (
                    "predicted",
                    "correct_genitives",
                    "incorrect_genitives",
                    "abstained",
                )
            },
            "errors": errors,
            "note": "Deterministic lemma holdout; prediction receives citation forms only. Reference inflections are source data, not independently reviewed test annotations.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lexicon", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_nouns(args.lexicon, args.corpus, args.proposals)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "lexicon_lemmas": report["lexicon_lemmas"],
                "corpus_noun_lemmas_covered": report["corpus_development_check"][
                    "covered_lemmas"
                ],
                "held_out": {
                    k: v
                    for k, v in report["resource_held_out_check"].items()
                    if k != "errors"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
