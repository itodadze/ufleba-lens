"""Local E5 embeddings with a pinned model and explicit retrieval prefixes.

Model instructions: https://huggingface.co/intfloat/multilingual-e5-small
Weights are prepared once; application loading is offline by default. This module
embeds text, never generates answers or calls an external inference service.
"""

import argparse
import json
import unicodedata
from importlib.metadata import version
from pathlib import Path
from threading import Lock

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class EmbeddingError(ValueError):
    """Embedding dependencies or local model files are unavailable."""


class E5Embedder:
    def __init__(self, model):
        self.model = model
        self._lock = Lock()

    @classmethod
    def from_project(cls, root, *, allow_download=False):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise EmbeddingError(
                "Install local vector dependencies: python -m pip install -e '.[semantic]'"
            ) from error
        try:
            model = SentenceTransformer(
                MODEL_ID,
                revision=MODEL_REVISION,
                cache_folder=str(Path(root) / ".cache/huggingface"),
                local_files_only=not allow_download,
                token=False,
                trust_remote_code=False,
                device="cpu",
                model_kwargs={"use_safetensors": True},
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise EmbeddingError(
                "Prepare the local embedding model: PYTHONPATH=src python -m ufleba_lens.retrieval.embeddings . --download"
            ) from error
        return cls(model)

    @property
    def metadata(self):
        return {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "dimension": (
                self.model.get_embedding_dimension()
                if hasattr(self.model, "get_embedding_dimension")
                else self.model.get_sentence_embedding_dimension()
            ),
            "max_tokens": self.model.max_seq_length,
            "device": "cpu",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "packages": {
                p: version(p)
                for p in ("sentence-transformers", "transformers", "torch", "numpy")
            },
        }

    def _encode(self, texts, prefix):
        texts = [prefix + unicodedata.normalize("NFC", text) for text in texts]
        if not texts:
            raise ValueError("Embedding input must not be empty")
        with self._lock:
            tokens = self.model.tokenizer(
                texts, truncation=False, add_special_tokens=True
            )["input_ids"]
            if any(len(t) > self.model.max_seq_length for t in tokens):
                raise ValueError(
                    f"Text exceeds the embedding model's {self.model.max_seq_length}-token limit; shorten the query or split the passage"
                )
            return self.model.encode(
                texts,
                batch_size=8,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def encode_passages(self, texts):
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts):
        return self._encode(texts, "query: ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    encoder = E5Embedder.from_project(args.root, allow_download=args.download)
    print(json.dumps(encoder.metadata, indent=2))


if __name__ == "__main__":
    main()
