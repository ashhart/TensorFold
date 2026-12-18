"""GET /api/bench/runs keeps its limit in range: a number SQLite cannot hold is a 400, not a 500."""

import pytest
from server_fixtures import _client


@pytest.mark.parametrize("limit", ["9223372036854775808", "99999999999999999999", "0", "-1", "10001"])
def test_a_limit_out_of_range_is_refused(tmp_path, monkeypatch, limit):
    client, _ = _client(tmp_path, monkeypatch, 9)
    r = client.get(f"/api/bench/runs?limit={limit}")
    assert r.status_code == 400 and r.json()["detail"] == "limit must be 1 to 10000"


@pytest.mark.parametrize("limit", ["1", "50", "10000"])
def test_a_limit_in_range_lists_the_runs(tmp_path, monkeypatch, limit):
    client, _ = _client(tmp_path, monkeypatch, 9)
    r = client.get(f"/api/bench/runs?limit={limit}")
    assert r.status_code == 200 and r.json()["runs"] == []
