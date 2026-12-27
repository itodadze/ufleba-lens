"""Direction-specific local models selected on the development examples."""

import argparse
import json
from pathlib import Path
from threading import Lock

from ufleba_lens.translation.georgian_model import MODEL_REVISION as GEORGIAN_REVISION
from ufleba_lens.translation.georgian_model import EnglishTranslator, GeorgianTranslator
from ufleba_lens.translation.neural import validate_input

MODEL_REVISIONS = (EnglishTranslator.revision, GEORGIAN_REVISION)


class PretrainedTranslator:
    def __init__(self, root, *, allow_download=False):
        self.root = Path(root)
        self.allow_download = allow_download
        self._models = {}
        self._load_lock = Lock()

    @classmethod
    def from_project(cls, root, *, allow_download=False):
        return cls(root, allow_download=allow_download)

    def _model(self, source):
        with self._load_lock:
            if source not in self._models:
                factory = EnglishTranslator if source == "ka" else GeorgianTranslator
                self._models[source] = factory.from_project(
                    self.root, allow_download=self.allow_download
                )
            return self._models[source]

    @property
    def metadata(self):
        return {
            "selection": "Direction-specific Tbilisi AI Lab encoder-decoders selected using the original 8 development pairs; a fresh 20-pair final check follows the earlier inspected diagnostic evaluation.",
            "directions": {
                "ka_to_en": EnglishTranslator.specification(),
                "en_to_ka": GeorgianTranslator.specification(),
            },
        }

    def translate(self, text, source="ka", target="en"):
        text = validate_input(text, source, target)
        return self._model(source).translate(text, source, target)

    def prepare(self):
        for source in ("ka", "en"):
            self._model(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    model = PretrainedTranslator.from_project(args.root, allow_download=args.download)
    model.prepare()
    print(json.dumps(model.metadata, indent=2))


if __name__ == "__main__":
    main()
