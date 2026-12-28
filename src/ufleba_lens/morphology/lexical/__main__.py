"""Build lexical resources: python -m ufleba_lens.morphology.lexical RAW OUTPUT."""

import argparse
import json
from pathlib import Path

from ufleba_lens.morphology.lexical.builder import build_lexical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = build_lexical(args.raw, args.output)
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in (
                    "readings",
                    "written_forms",
                    "adjective_lemmas",
                    "readings_by_pos",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
