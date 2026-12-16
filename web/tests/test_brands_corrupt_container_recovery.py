import json

import pytest

from tensorfold_web import brands

ENTRY = {"id": "sample", "label": "Sample", "kind": "model", "words": ["sample"], "logo": None}


@pytest.mark.parametrize("doc", [None, [], "text", 7, True, {"brands": None}, {"brands": 9}, {"brands": "bad"},
                                {"brands": {"sample": ENTRY}}])
def test_corrupt_containers_read_as_empty_and_can_be_replaced(doc, tmp_path):
    path = tmp_path / "brands.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    store = brands.Brands(path)
    assert store.all() == []
    assert not store.remove("missing")
    assert store.save("sample", ENTRY) == ENTRY
    assert brands.Brands(path).all() == [ENTRY]


@pytest.mark.parametrize("bad", [None, [], "bad", 7, {"id": 5}, {"id": "bad id"}])
def test_invalid_rows_do_not_hide_valid_rows(bad, tmp_path):
    path = tmp_path / "brands.json"
    path.write_text(json.dumps({"brands": [bad, ENTRY]}), encoding="utf-8")
    store = brands.Brands(path)
    assert store.all() == [ENTRY]
    assert store.all() == [ENTRY]
    assert store.remove("sample")


def test_malformed_json_and_missing_storage_remain_empty(tmp_path):
    path = tmp_path / "brands.json"
    assert brands.Brands(path).all() == []
    path.write_text("{", encoding="utf-8")
    assert brands.Brands(path).all() == []


@pytest.mark.parametrize("depth", [128, 129, 2000])
@pytest.mark.parametrize("shape", ["array", "object"])
@pytest.mark.parametrize("location", ["root", "extra", "discarded-row"])
def test_saved_brand_depth_is_checked_before_decode(depth, shape, location, tmp_path, monkeypatch):
    prefix, suffix, outer = {
        "root": ("", "", 0),
        "extra": ('{"brands":[' + json.dumps(ENTRY) + '],"extra":', '}', 1),
        "discarded-row": ('{"brands":[' + json.dumps(ENTRY) + ',{"extra":', '}]}', 3),
    }[location]
    count = depth - outer
    nested = '[' * count + '0' + ']' * count if shape == "array" else '{"x":' * count + '0' + '}' * count
    raw = prefix + nested + suffix
    path = tmp_path / "brands.json"
    path.write_text(raw, encoding="utf-8")
    original = json.loads
    decoded = []

    def decode(text, *args, **kwargs):
        decoded.append(text)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(brands.json, "loads", decode)
    store = brands.Brands(path)
    expected = [ENTRY] if depth == 128 and location != "root" else []
    assert store.all() == expected
    assert decoded == ([raw] if depth == 128 else [])
    assert path.read_text(encoding="utf-8") == raw
    if depth > 128:
        assert not store.remove("missing")
        assert store.save("sample", ENTRY) == ENTRY
        assert brands.Brands(path).all() == [ENTRY]


def test_brand_boundary_ignores_escaped_quotes_backslashes_and_brackets(tmp_path):
    text = '[{\\"' * 300
    raw = '{"brands":[' + json.dumps(ENTRY) + '],"extra":' + '[' * 127 + json.dumps(text) + ']' * 127 + '}'
    path = tmp_path / "brands.json"
    path.write_text(raw, encoding="utf-8")
    assert brands.Brands(path).all() == [ENTRY]
