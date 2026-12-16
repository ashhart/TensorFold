import pytest

from tensorfold_web import cli, instance


@pytest.mark.parametrize("option,value", [("--port", "-1"), ("--port", "0"), ("--port", "65536"),
                                        ("--port", "999999999999999999999"), ("--mock-port", "-1"),
                                        ("--mock-port", "65536")])
def test_invalid_port_is_refused_before_startup(monkeypatch, capsys, option, value):
    calls = []

    def startup():
        calls.append(True)
        raise AssertionError("invalid arguments reached startup")

    monkeypatch.setattr(instance, "hold", startup)
    with pytest.raises(SystemExit) as exc:
        cli.main([option, value, "--no-browser"])
    assert exc.value.code == 2
    assert option + " must be from" in capsys.readouterr().err
    assert not calls


@pytest.mark.parametrize("option,value", [("--port", "1"), ("--port", "65535"),
                                        ("--mock-port", "0"), ("--mock-port", "65535")])
def test_valid_port_boundaries_reach_startup(monkeypatch, capsys, option, value):
    monkeypatch.setattr(instance, "hold", lambda: None)
    monkeypatch.setattr(instance, "holder", lambda: None)
    monkeypatch.delenv("XPC_SERVICE_NAME", raising=False)
    assert cli.main([option, value, "--no-browser"]) == 4
    assert "another TensorFold Web" in capsys.readouterr().err


def test_invalid_token_text_is_reported_before_startup(tmp_path, monkeypatch, capsys):
    path = tmp_path / "web-token"
    path.write_bytes(b"\xff\xfe\xff")

    def startup():
        raise AssertionError("unreadable token reached startup")

    monkeypatch.setattr(instance, "hold", startup)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--token-file", str(path), "--no-browser"])
    assert exc.value.code == 2
    assert "cannot read --token-file" in capsys.readouterr().err
