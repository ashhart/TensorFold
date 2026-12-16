import socket

import pytest

from tensorfold_web import bench_sampling


@pytest.mark.parametrize("address", [("2001:db8::1", 0, 0, 7), ("2001:db8::2", 0, 3, 9)])
def test_local_ipv6_engine_keeps_its_scope_and_flow_info(monkeypatch, address):
    calls = []

    class LocalSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def bind(self, got):
            calls.append(got)
            if got != address:
                raise OSError("the scoped address needs its interface")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw:
                        [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", address)])
    monkeypatch.setattr(socket, "socket", lambda *_a: LocalSocket())
    assert bench_sampling.on_this_machine("scoped.example") is True
    assert calls == [address]


def test_local_ipv4_detection_still_binds_an_ephemeral_port(monkeypatch):
    calls = []

    class LocalSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def bind(self, address):
            calls.append(address)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw:
                        [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.1", 8080))])
    monkeypatch.setattr(socket, "socket", lambda *_a: LocalSocket())
    assert bench_sampling.on_this_machine("local.example") is True
    assert calls == [("192.0.2.1", 0)]


def test_an_address_that_cannot_be_bound_remains_remote(monkeypatch):
    class RemoteSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def bind(self, _address):
            raise OSError("not a local address")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw:
                        [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2001:db8::1", 0, 0, 7))])
    monkeypatch.setattr(socket, "socket", lambda *_a: RemoteSocket())
    assert bench_sampling.on_this_machine("remote.example") is False
