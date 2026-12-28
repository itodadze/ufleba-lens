"""Tbilisi AI Lab encoder-decoders with their direction-specific input frames.

Adapter follows Tbilisi AI Lab's Apache-2.0 preprocessing/decoding instructions:
https://huggingface.co/tbilisi-ai-lab/english-georgian-translation
https://huggingface.co/tbilisi-ai-lab/english-georgian-translation/blob/37f5c6925d3ab6144c2f0909074750059c024bec/translate.py
No downloaded Python code is executed. Long inputs are rejected, never truncated.
"""

import re
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from ufleba_lens.translation.validation import (
    ModelUnavailable,
    TranslationInputError,
    validate_input,
)

MODEL_ID = "tbilisi-ai-lab/english-georgian-translation"
MODEL_REVISION = "37f5c6925d3ab6144c2f0909074750059c024bec"
_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "source.spm",
    "target.spm",
    "vocab.json",
    "target_vocab.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "README.md",
    "THIRD_PARTY_NOTICES.txt",
]
_END = r"[.!?…]+(?:\s*[\"'”’“»)\]])*"
_ENDS = re.compile(r"\w[^.!?…]*?" + _END + r"(?=\s|$)")
_ENDS_HERE = re.compile(r"\w[^.!?…]*?" + _END + r"$")


def prepare(text):
    for plain, variants in {"-": "–—", "'": "`´‘’", '"': "“”„"}.items():
        for variant in variants:
            text = text.replace(variant, plain)
    text = text.lower().replace("\n", " ").replace("\t", " ")
    return " ".join(re.sub(r"(?<=[^\w\sა-ჰ])|(?=[^\w\sა-ჰ])", " ", text).split())


def sentence_count(text):
    # This source-sentence budget limits repetition; it does not verify meaning.
    return max(1, len(_ENDS.findall(text)) + (0 if _ENDS_HERE.search(text) else 1))


def remove_exact_repetition(text, source):
    parts = _ENDS.findall(text)
    # Correct the observed decoder repetition only for exact, complete copies
    # of a whole sentence. Preserve multi-sentence sources and partial repeats.
    if (
        sentence_count(source) == 1
        and len(parts) > 1
        and len(set(parts)) == 1
        and " ".join(parts) == " ".join(text.split())
    ):
        return parts[0]
    return text


class SentenceBudget:
    """Checkpoint author's stop rule, per beam, with minimum EOS probability."""

    def __init__(self, tokenizer, budget):
        self.tokenizer, self.budget = tokenizer, budget

    def __call__(self, input_ids, scores):
        log_probabilities = scores.log_softmax(-1)
        eos = self.tokenizer.eos_token_id
        for row, ids in enumerate(input_ids.tolist()):
            text = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            if (
                _ENDS_HERE.search(text)
                and len(_ENDS.findall(text)) >= self.budget
                and log_probabilities[row, eos] >= -6.907755278982137
            ):
                scores[row] = float("-inf")
                scores[row, eos] = 0.0
        return scores


class _TbilisiTranslator:
    def __init__(self, model, tokenizer, detokenizer, source_tokenizer=None):
        self.model, self.tokenizer, self.detokenizer = model, tokenizer, detokenizer
        self.source_tokenizer = source_tokenizer or tokenizer
        self._lock = Lock()

    @classmethod
    def from_project(cls, root, *, allow_download=False):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from sacremoses import MosesDetokenizer
            from transformers import AutoTokenizer, EncoderDecoderModel, MarianTokenizer
        except ImportError as error:
            raise ModelUnavailable(
                "Install: python -m pip install -e '.[translation]'"
            ) from error
        try:
            path = snapshot_download(
                cls.model_id,
                revision=cls.revision,
                cache_dir=str(Path(root) / ".cache/huggingface"),
                allow_patterns=list(cls.files),
                local_files_only=not allow_download,
                token=False,
            )
            if cls.source_language == "en":
                tokenizer = MarianTokenizer.from_pretrained(
                    path, local_files_only=True, trust_remote_code=False
                )
                source_tokenizer = tokenizer
            else:
                source_tokenizer = AutoTokenizer.from_pretrained(
                    str(Path(path) / "tokenizer/encoder"),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    str(Path(path) / "tokenizer/decoder"),
                    local_files_only=True,
                    trust_remote_code=False,
                )
            model = (
                EncoderDecoderModel.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=torch.float32,
                )
                .to("cpu")
                .eval()
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise ModelUnavailable(
                "Prepare the local models: PYTHONPATH=src python -m ufleba_lens.translation.backends.local . --download"
            ) from error
        return cls(
            model,
            tokenizer,
            MosesDetokenizer(lang=cls.target_language),
            source_tokenizer,
        )

    @property
    def metadata(self):
        return self.specification()

    @classmethod
    def specification(cls):
        return {
            "model_id": cls.model_id,
            "revision": cls.revision,
            "license": "Apache-2.0",
            "device": "cpu",
            "dtype": "float32",
            "max_input_tokens": 128,
            "max_new_tokens": 256,
            "num_beams": 5,
            "do_sample": False,
            "input_frame": "[0] + ids"
            if cls.source_language == "en"
            else "[0, source_bos] + ids + [source_eos]",
            "minimum_stop_probability": 0.001,
            "collapse_exact_sentence_repetition": True,
            "local_inference": True,
            "packages": {
                p: version(p)
                for p in ("torch", "transformers", "sentencepiece", "sacremoses")
            },
        }

    def translate(self, text, source="en", target="ka"):
        text = validate_input(text, source, target)
        if (source, target) != (self.source_language, self.target_language):
            raise ValueError(
                f"This checkpoint supports {self.source_language} → {self.target_language} only"
            )
        import torch
        from transformers import LogitsProcessorList

        with self._lock, torch.inference_mode():
            close = source == "ka" and not _ENDS_HERE.search(text)
            model_text = text + "." if close else text
            prepared = (
                prepare(model_text) if source == "en" else " ".join(model_text.split())
            )
            raw_ids = self.source_tokenizer(prepared, add_special_tokens=False)[
                "input_ids"
            ]
            ids = (
                [0] + raw_ids
                if source == "en"
                else [0, self.source_tokenizer.bos_token_id]
                + raw_ids
                + [self.source_tokenizer.eos_token_id]
            )
            if len(ids) > 128:
                raise TranslationInputError(
                    "Input exceeds this model's 128-token sentence limit; split it into shorter sentences"
                )
            encoded = torch.tensor([ids])
            output = self.model.generate(
                input_ids=encoded,
                attention_mask=torch.ones_like(encoded),
                num_beams=5,
                max_new_tokens=256,
                max_length=None,
                do_sample=False,
                logits_processor=LogitsProcessorList(
                    [SentenceBudget(self.tokenizer, sentence_count(model_text))]
                ),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            generated = output[0].tolist()
            if (
                not generated
                or generated[-1] != self.tokenizer.eos_token_id
                or len(generated) >= 257
            ):
                raise TranslationInputError(
                    "Generation reached its length limit; shorten the source sentence"
                )
            decoded = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            result = self.detokenizer.detokenize(decoded.split(), unescape=False)
            result = remove_exact_repetition(result, model_text)
            if not result:
                raise TranslationInputError("The model generated no text")
            return result.removesuffix(".") if close else result


class EnglishToGeorgianTranslator(_TbilisiTranslator):
    source_language, target_language = "en", "ka"
    model_id, revision, files = MODEL_ID, MODEL_REVISION, tuple(_FILES)


class GeorgianToEnglishTranslator(_TbilisiTranslator):
    source_language, target_language = "ka", "en"
    model_id = "tbilisi-ai-lab/georgian-english-translation"
    revision = "cf482de60bc927b209c8117a5b5e9e647c37642f"
    files = (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer/*",
        "README.md",
        "THIRD_PARTY_NOTICES.txt",
    )

    def translate(self, text, source="ka", target="en"):
        return super().translate(text, source, target)
