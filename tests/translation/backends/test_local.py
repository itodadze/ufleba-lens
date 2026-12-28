from types import SimpleNamespace

import pytest

from ufleba_lens.translation.backends.local import LocalTranslator


def test_only_requested_direction_loads_and_is_reused(monkeypatch, tmp_path):
    loads = []

    def factory(direction):
        def load(root, **kwargs):
            loads.append((direction, root, kwargs))
            return SimpleNamespace(
                translate=lambda text, source, target: f"{direction}:{text}"
            )

        return load

    monkeypatch.setattr(
        "ufleba_lens.translation.backends.local.GeorgianToEnglishTranslator.from_project",
        factory("ka_to_en"),
    )
    monkeypatch.setattr(
        "ufleba_lens.translation.backends.local.EnglishToGeorgianTranslator.from_project",
        factory("en_to_ka"),
    )
    model = LocalTranslator.from_project(tmp_path)
    assert not loads
    assert model.translate("გამარჯობა") == "ka_to_en:გამარჯობა"
    model.translate("ნახვამდის")
    assert len(loads) == 1
    assert model.translate("Hello", "en", "ka") == "en_to_ka:Hello"
    assert len(loads) == 2 and all(not row[2]["allow_download"] for row in loads)


def test_invalid_input_never_initializes_native_models(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("No model should load")

    model = LocalTranslator.from_project(tmp_path)
    monkeypatch.setattr(model, "_model", forbidden)
    with pytest.raises(ValueError):
        model.translate("", "ka", "en")
    with pytest.raises(ValueError):
        model.translate("text", "ka", "ka")
