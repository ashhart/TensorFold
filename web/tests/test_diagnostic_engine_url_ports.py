import pytest

from tensorfold_web import diagnostic


@pytest.mark.parametrize("url", ["http://example.test:broken", "http://example.test:65536", "http://example.test:-1",
                                "http://example.test:0", "http://[::1", "http://", "ftp://example.test:21", "",
                                "http://exa\nmple.test:8080", "http://example.test:"])
@pytest.mark.parametrize("status", ["stopped", "running"])
def test_bad_addresses_produce_a_failed_check_without_a_probe(url, status, monkeypatch):
    def probe(*args):
        pytest.fail("invalid addresses must not reach the port probe")
    monkeypatch.setattr(diagnostic, "_port_answers", probe)
    check = diagnostic.port_check(url, status, remote=False)
    assert check.id == "port" and check.status == "fail"
    assert check.fix and "address" in check.fix.lower()


@pytest.mark.parametrize("url, host, port", [("http://example.test", "example.test", 80),
                                            ("https://example.test", "example.test", 443),
                                            ("http://[::1]:8080", "::1", 8080),
                                            ("http://example.test:65535", "example.test", 65535)])
def test_valid_addresses_probe_the_port_the_http_client_uses(url, host, port, monkeypatch):
    calls = []
    monkeypatch.setattr(diagnostic, "_port_answers", lambda h, p: calls.append((h, p)) or False)
    assert diagnostic.port_check(url, "stopped", remote=False).status == "pass"
    assert calls == [(host, port)]


def test_running_and_remote_engines_need_no_local_probe(monkeypatch):
    monkeypatch.setattr(diagnostic, "_port_answers", lambda *args: pytest.fail("unexpected local probe"))
    assert diagnostic.port_check("http://example.test:8080", "running", remote=False).status == "pass"
    assert diagnostic.port_check("https://example.test", "stopped", remote=True).status == "fail"


@pytest.mark.parametrize("host", ["a" * 64 + ".test", "\ud800.test", "\u200d.test"])
@pytest.mark.parametrize("status, remote", [("stopped", False), ("running", False), ("stopped", True)])
def test_unencodable_hostnames_fail_before_a_local_probe(host, status, remote, monkeypatch):
    monkeypatch.setattr(diagnostic, "_port_answers", lambda *args: pytest.fail("unexpected local probe"))
    check = diagnostic.port_check("http://" + host + ":8080", status, remote)
    assert check.status == "fail"
    assert check.label == "Engine port"
    assert "address" in check.fix.lower()


def test_resolver_encoding_failure_is_an_invalid_address_not_a_free_port(monkeypatch):
    calls = []

    def connect(address, **kwargs):
        calls.append(address)
        raise UnicodeError("hostname encoding failed")

    monkeypatch.setattr(diagnostic.socket, "create_connection", connect)
    check = diagnostic.port_check("http://example.test:8080", "stopped", remote=False)
    assert calls == [("example.test", 8080)]
    assert check.status == "fail" and check.label == "Engine port"
    assert "valid HTTP or HTTPS URL" in check.detail


@pytest.mark.parametrize("host, encoded", [("b\u00fccher.test", "xn--bcher-kva.test"),
                                          ("[2001:db8::1]", "2001:db8::1")])
def test_encodable_international_and_ipv6_hosts_keep_working(host, encoded, monkeypatch):
    calls = []
    monkeypatch.setattr(diagnostic, "_port_answers", lambda h, p: calls.append((h, p)) or False)
    assert diagnostic.port_check("https://" + host, "stopped", remote=False).status == "pass"
    assert calls == [(encoded, 443)]
