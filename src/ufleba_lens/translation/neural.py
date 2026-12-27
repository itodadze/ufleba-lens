"""Pinned, local NLLB sentence translation. No remote inference or training.

Model: https://huggingface.co/facebook/nllb-200-distilled-600M
Language/tokenization: https://huggingface.co/docs/transformers/model_doc/nllb
The research model is CC-BY-NC-4.0 and is not a certified legal translator.
"""

import argparse
import json
import unicodedata
from importlib.metadata import version
from pathlib import Path
from threading import Lock

MODEL_ID = "facebook/nllb-200-distilled-600M"
MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
LANGUAGES = {"ka": "kat_Geor", "en": "eng_Latn"}
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 512
_FILES = [
    "config.json",
    "generation_config.json",
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "README.md",
]


class ModelUnavailable(RuntimeError):
    """Optional dependencies or the prepared local checkpoint are missing."""


class TranslationInputError(ValueError):
    """Input cannot be translated without truncation or an invalid direction."""


def validate_input(text, source, target):
    if not isinstance(text, str):
        raise TypeError("Translation input must be a string")
    if {source, target} != {"ka", "en"}:
        raise ValueError("Choose Georgian → English or English → Georgian")
    text = unicodedata.normalize("NFC", text).strip()
    if not text or not any(c.isalpha() for c in text):
        raise TranslationInputError("Enter a sentence containing words")
    if len(text) > 1500:
        raise TranslationInputError("Use at most 1500 characters")
    return text


class NLLBTranslator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        # src_lang mutates tokenizer state; serialize both directions together.
        self._lock = Lock()

    @classmethod
    def from_project(cls, root, *, allow_download=False):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as error:
            raise ModelUnavailable(
                "Install: python -m pip install -e '.[translation]'"
            ) from error
        try:
            path = snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                cache_dir=str(Path(root) / ".cache/huggingface"),
                allow_patterns=_FILES,
                local_files_only=not allow_download,
                token=False,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                src_lang=LANGUAGES["ka"],
            )
            # Official checkpoint has PyTorch weights, no safetensors. Modern
            # PyTorch's restricted weights-only loader is required explicitly.
            model = (
                AutoModelForSeq2SeqLM.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=False,
                    weights_only=True,
                    dtype=torch.float32,
                )
                .to("cpu")
                .eval()
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise ModelUnavailable(
                "Prepare the local model: PYTHONPATH=src python -m ufleba_lens.translation.neural . --download"
            ) from error
        return cls(model, tokenizer)

    @property
    def metadata(self):
        return self.specification()

    @classmethod
    def specification(cls):
        return {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "license": "CC-BY-NC-4.0",
            "device": "cpu",
            "dtype": "float32",
            "language_codes": LANGUAGES,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_beams": 4,
            "do_sample": False,
            "local_inference": True,
            "packages": {
                p: version(p) for p in ("torch", "transformers", "tokenizers")
            },
        }

    def translate(self, text, source="ka", target="en"):
        text = validate_input(text, source, target)
        import torch

        with self._lock, torch.inference_mode():
            self.tokenizer.src_lang = LANGUAGES[source]
            encoded = self.tokenizer(text, return_tensors="pt", truncation=False)
            if encoded["input_ids"].shape[-1] > MAX_INPUT_TOKENS:
                raise TranslationInputError(
                    "Input exceeds 512 model tokens; split it into shorter sentences"
                )
            tokens = self.model.generate(
                **encoded,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(
                    LANGUAGES[target]
                ),
                max_new_tokens=MAX_NEW_TOKENS,
                max_length=None,
                num_beams=4,
                do_sample=False,
            )
            ids = tokens[0].tolist()
            # Never silently serve an output cut off at the generation limit.
            if not ids or ids[-1] != self.tokenizer.eos_token_id:
                raise TranslationInputError(
                    "Generation did not finish; shorten the source sentence"
                )
            result = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            if not result:
                raise TranslationInputError("The model generated no text")
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    translator = NLLBTranslator.from_project(args.root, allow_download=args.download)
    print(json.dumps(translator.metadata, indent=2))


if __name__ == "__main__":
    main()
