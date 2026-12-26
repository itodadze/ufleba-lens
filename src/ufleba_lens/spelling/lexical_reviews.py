"""Small, sourced spelling reviews; raw imported dictionaries stay unchanged."""

import json
from pathlib import Path

from ufleba_lens.text import normalize


def load_reviews(path):
    book = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(book, dict) or set(book) != {"accepted_forms", "rejected_forms"}:
        raise ValueError("Lexical reviews require accepted_forms and rejected_forms")
    groups = []
    seen = set()
    for name in ("accepted_forms", "rejected_forms"):
        rows = book[name]
        if not isinstance(rows, list):
            raise TypeError("Lexical review groups must be lists")
        forms = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"form", "reference", "note"}:
                raise ValueError("A lexical review needs form, reference and note")
            if any(not isinstance(v, str) or not v.strip() for v in row.values()):
                raise ValueError("Lexical review fields must be nonempty text")
            form = normalize(row["form"])
            if any(c < "ა" or c > "ჰ" for c in form) or form in seen:
                raise ValueError("Reviewed forms must be unique Georgian words")
            if not row["reference"].startswith("https://"):
                raise ValueError("A lexical review needs a source URL")
            forms.add(form)
            seen.add(form)
        groups.append(frozenset(forms))
    return tuple(groups)
