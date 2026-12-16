import pytest

from tensorfold_web import access


@pytest.mark.parametrize("value", [None, True, 7, 1.5, [], {}, b"test-code", "\u00e9", ""])
def test_invalid_code_keeps_live_link_available(value):
    links = access.Links()
    code = links.make()["code"]
    assert links.spend(value) is False
    assert links.spend(code) is True
    assert links.spend(code) is False


def test_expired_code_does_not_disrupt_another_link(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(access.time, "time", lambda: clock[0])
    links = access.Links()
    first = links.make()["code"]
    clock[0] += 100
    second = links.make()["code"]
    clock[0] = 400.0
    assert links.spend(first) is False
    assert links.spend(second) is True


@pytest.mark.parametrize("failure", [PermissionError("test read refused"), UnicodeError("test invalid text")])
def test_token_read_error_is_a_cli_error(tmp_path, monkeypatch, capsys, failure):
    path = tmp_path / "web-token"
    path.write_text("test-token-value")

    def unreadable(_self, *args, **kwargs):
        raise failure

    monkeypatch.setattr(type(path), "read_text", unreadable)
    with pytest.raises(SystemExit) as exc:
        access.main(["--file", str(path)])
    assert exc.value.code == 2
    assert "cannot read token file" in capsys.readouterr().err
