"""Prefer checked semantic transfer; use local pretrained MT for broader wording."""

from ufleba_lens.translation.diagnostics import check_translation
from ufleba_lens.translation.transfer.translator import (
    translate as controlled_translate,
)
from ufleba_lens.translation.validation import TranslationInputError, validate_input


class Translator:
    def __init__(self, model_loader):
        # Model weights load only when the selected method needs them.
        self._model_loader = model_loader

    def translate(self, text, source="ka", target="en", *, method="hybrid"):
        if method not in {"hybrid", "neural", "controlled"}:
            raise ValueError("Unknown translation method")
        try:
            normalized = validate_input(text, source, target)
        except TranslationInputError as error:
            return {
                "source": text,
                "source_language": source,
                "target_language": target,
                "status": "unsupported",
                "translation": None,
                "reason": str(error),
                "method": method,
            }
        controlled = controlled_translate(normalized, source, target)
        if method == "controlled" or (
            method == "hybrid" and controlled.status in {"supported", "ambiguous"}
        ):
            result = controlled.to_dict()
        else:
            model = self._model_loader()
            try:
                output = model.translate(normalized, source, target)
            except TranslationInputError as error:
                return {
                    "source": text,
                    "source_language": source,
                    "target_language": target,
                    "status": "unsupported",
                    "translation": None,
                    "reason": str(error),
                    "method": "pretrained",
                }
            result = {
                "source": text,
                "source_language": source,
                "target_language": target,
                "status": "supported",
                "translation": output,
                "method": "pretrained",
                "meaning": None,
                "model": model.metadata.get("directions", {}).get(
                    f"{source}_to_{target}", model.metadata
                ),
                "target_meaning_checked": False,
                "note": "Local pretrained research MT; no fine-tuning or reference lookup. Generated text is not an official legal translation.",
            }
        if result["translation"]:
            checks = check_translation(
                normalized, result["translation"], source, target
            )
            result["checks"] = checks
            if controlled.status == "ambiguous":
                checks["warnings"].insert(
                    0, "Source scope is unresolved: " + controlled.reason
                )
                result["status"] = "needs_review"
            result["target_meaning_checked"] = checks["meaning"]["status"] == "matched"
            if any(
                checks[k]["status"] == "mismatch"
                for k in ("numbers", "quantities", "meaning")
            ):
                result["status"] = "needs_review"
        return result
