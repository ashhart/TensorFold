import json

import huggingface_hub
import pytest

from tensorfold_web import catalog, pull


@pytest.mark.parametrize("extension", ["safetensors", "bin"])
@pytest.mark.parametrize("known_size", [False, True])
def test_missing_indexed_shards_are_not_an_installed_model(tmp_path, monkeypatch, extension, known_size):
    repo = tmp_path / "models--org--model"
    snapshot = repo / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    first = f"model-00001-of-00002.{extension}"
    second = f"model-00002-of-00002.{extension}"
    (snapshot / first).write_bytes(b"w" * 100_000)
    index = snapshot / f"model.{extension}.index.json"
    index.write_text(json.dumps({"weight_map": {"layer.0": first, "layer.1": second}}))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_args, **_kwargs: str(snapshot))
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    expected = 100_100 + index.stat().st_size if known_size else None
    assert not catalog.installed("org/model", expected), "the absent shard is below the size tolerance"
    (snapshot / second).write_bytes(b"w" * 100)
    assert catalog.installed("org/model", expected)


@pytest.mark.parametrize("extension", ["safetensors", "bin"])
def test_empty_or_invalid_shard_indexes_are_not_installed(tmp_path, monkeypatch, extension):
    repo = tmp_path / "models--org--model"
    snapshot = repo / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    (snapshot / "weights").write_bytes(b"w" * 1000)
    index = snapshot / f"model.{extension}.index.json"
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_args, **_kwargs: str(snapshot))
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    for doc in ({"weight_map": {}}, {"weight_map": None}, {"weight_map": {"layer": "missing"}}, []):
        index.write_text(json.dumps(doc))
        assert not catalog.installed("org/model")
