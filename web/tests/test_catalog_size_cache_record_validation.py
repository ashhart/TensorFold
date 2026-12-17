import json

import pytest

from tensorfold_web import catalog


def _catalog(tmp_path, monkeypatch, doc):
    path = tmp_path / "sizes.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(catalog, "_sizes_cache_path", lambda: path)
    result = catalog.Catalog()
    result.entries = [next(e for e in result.entries if e.drafter is None)]
    return result, path


@pytest.mark.parametrize("root", [None, [], [1], "bad", 7, True])
def test_invalid_cache_roots_do_not_break_model_sizes(root, tmp_path, monkeypatch):
    cat, _ = _catalog(tmp_path, monkeypatch, root)
    assert cat.size_of(cat.entries[0].id) is None
    assert cat.weights_of(cat.entries[0]) >= 0


@pytest.mark.parametrize("record", [None, [], [1], "bad", 7, True, {}, {"bytes": "bad", "at": 1},
                                   {"bytes": -1, "at": 1}, {"bytes": True, "at": 1}, {"bytes": 1.5, "at": 1},
                                   {"bytes": 10**400, "at": 1}, {"bytes": 1, "at": "bad"},
                                   {"bytes": 1, "at": float("inf")}, {"bytes": 1, "at": float("nan")},
                                   {"bytes": 1, "at": 10**400}, {"bytes": 1, "at": True}])
def test_invalid_records_are_refetched_without_losing_good_records(record, tmp_path, monkeypatch):
    cat, path = _catalog(tmp_path, monkeypatch, {})
    repo = cat.entries[0].id
    now = 1000
    path.write_text(json.dumps({repo: record, "sample/good": {"bytes": 42, "at": now}}), encoding="utf-8")
    cat = catalog.Catalog()
    cat.entries = [next(e for e in cat.entries if e.id == repo)]
    assert cat.size_of(repo) is None
    assert cat.size_of("sample/good") == 42
    monkeypatch.setattr(catalog.time, "time", lambda: now)
    calls = []
    monkeypatch.setattr(catalog, "repo_size", lambda name: calls.append(name) or 84)
    cat.refresh_sizes()
    assert calls == [repo] and cat.size_of(repo) == 84
    assert cat.size_of("sample/good") == 42
    assert not cat.refreshing


def test_valid_cache_records_keep_the_ttl_and_expire_normally(tmp_path, monkeypatch):
    cat, path = _catalog(tmp_path, monkeypatch, {})
    repo = cat.entries[0].id
    path.write_text(json.dumps({repo: {"bytes": 123, "at": 1000}}), encoding="utf-8")
    cat = catalog.Catalog()
    cat.entries = [next(e for e in cat.entries if e.id == repo)]
    calls = []
    monkeypatch.setattr(catalog, "repo_size", lambda name: calls.append(name) or 456)
    monkeypatch.setattr(catalog.time, "time", lambda: 1001)
    cat.refresh_sizes()
    assert calls == [] and cat.size_of(repo) == 123
    monkeypatch.setattr(catalog.time, "time", lambda: 1001 + catalog.CACHE_TTL)
    cat.refresh_sizes()
    assert calls == [repo] and cat.size_of(repo) == 456


@pytest.mark.parametrize("depth", [128, 129, 2000])
@pytest.mark.parametrize("shape", ["array", "object"])
@pytest.mark.parametrize("location", ["root", "ignored-record", "extra-field"])
def test_size_cache_depth_is_checked_before_decode(depth, shape, location, tmp_path, monkeypatch):
    good = '"sample/good":{"bytes":42,"at":1000}'
    prefix, suffix, outer = {
        "root": ("", "", 0),
        "ignored-record": ('{' + good + ',"sample/bad":', '}', 1),
        "extra-field": ('{"sample/good":{"bytes":42,"at":1000,"extra":', '}}', 2),
    }[location]
    count = depth - outer
    nested = '[' * count + '0' + ']' * count if shape == "array" else '{"x":' * count + '0' + '}' * count
    raw = prefix + nested + suffix
    path = tmp_path / "sizes.json"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(catalog, "_sizes_cache_path", lambda: path)
    original = json.loads
    decoded = []

    def decode(text, *args, **kwargs):
        if text == raw:
            decoded.append(text)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(catalog.json, "loads", decode)
    cat = catalog.Catalog()
    assert cat.size_of("sample/good") == (42 if depth == 128 and location != "root" else None)
    assert decoded == ([raw] if depth == 128 else [])
    assert path.read_text(encoding="utf-8") == raw
    if depth > 128:
        cat.entries = [next(e for e in cat.entries if e.drafter is None)]
        calls = []
        monkeypatch.setattr(catalog, "repo_size", lambda repo: calls.append(repo) or 84)
        cat.refresh_sizes()
        assert calls == [cat.entries[0].id]
        assert cat.size_of(cat.entries[0].id) == 84 and not cat.refreshing


def test_cache_boundary_ignores_escaped_quotes_backslashes_and_brackets(tmp_path, monkeypatch):
    text = '[{\\"' * 300
    raw = '{"sample/good":{"bytes":42,"at":1000,"extra":' + '[' * 126 + json.dumps(text) + ']' * 126 + '}}'
    path = tmp_path / "sizes.json"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(catalog, "_sizes_cache_path", lambda: path)
    assert catalog.Catalog().size_of("sample/good") == 42
