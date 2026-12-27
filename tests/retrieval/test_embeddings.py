from types import SimpleNamespace

import pytest

from ufleba_lens.retrieval.embeddings import MODEL_REVISION, E5Embedder, EmbeddingError


def test_e5_prefixes_are_correct_and_encoding_uses_original_sentences():
    calls = []
    model = SimpleNamespace(
        max_seq_length=10,
        tokenizer=lambda texts, **kwargs: {"input_ids": [[1, 2] for _ in texts]},
        encode=lambda texts, **kwargs: calls.append((texts, kwargs)) or [[1, 0]],
    )
    encoder = E5Embedder(model)
    encoder.encode_queries(["კომერციული გარანტია"])
    encoder.encode_passages(["საქონლის მიწოდება."])
    assert calls[0][0] == ["query: კომერციული გარანტია"]
    assert calls[1][0] == ["passage: საქონლის მიწოდება."]
    assert calls[0][1]["normalize_embeddings"] is True


def test_oversized_inputs_are_rejected_instead_of_silently_truncating_evidence():
    model = SimpleNamespace(
        max_seq_length=2,
        tokenizer=lambda *args, **kwargs: {"input_ids": [[1, 2, 3]]},
        encode=lambda *args, **kwargs: pytest.fail("Too long"),
    )
    with pytest.raises(ValueError, match="token limit"):
        E5Embedder(model).encode_passages(["გრძელი ტექსტი"])
    with pytest.raises(ValueError, match="empty"):
        E5Embedder(model).encode_queries([])


def test_model_loading_is_pinned_offline_and_does_not_use_remote_code(
    monkeypatch, tmp_path
):
    calls = []

    def constructor(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor),
    )
    E5Embedder.from_project(tmp_path)
    assert calls[0]["revision"] == MODEL_REVISION
    assert calls[0]["local_files_only"] is True
    assert calls[0]["token"] is False and calls[0]["trust_remote_code"] is False
    assert calls[0]["model_kwargs"] == {"use_safetensors": True}
    E5Embedder.from_project(tmp_path, allow_download=True)
    assert calls[1]["local_files_only"] is False


def test_missing_model_has_an_actionable_error_without_falling_back_silently(
    monkeypatch, tmp_path
):
    def missing(*args, **kwargs):
        raise OSError("No local files")

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=missing),
    )
    with pytest.raises(EmbeddingError, match="--download"):
        E5Embedder.from_project(tmp_path)
