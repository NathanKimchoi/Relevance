import pytest
import requests

from checker.retrieval.cache import with_retries


class Resp:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def sequence(*items):
    it = iter(items)

    def send():
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    return send


def test_retries_server_errors_then_succeeds():
    waits = []
    resp = with_retries(sequence(Resp(503), Resp(500), Resp(200)), sleep=waits.append)
    assert resp.status_code == 200 and waits == [1.0, 2.0]


def test_respects_retry_after():
    waits = []
    with_retries(sequence(Resp(429, {"Retry-After": "5"}), Resp(200)), sleep=waits.append)
    assert waits == [5.0]


def test_connection_errors_are_retried():
    resp = with_retries(sequence(requests.ConnectionError(), Resp(200)), sleep=lambda s: None)
    assert resp.status_code == 200


def test_gives_up_after_attempts():
    with pytest.raises(requests.HTTPError, match="503"):
        with_retries(sequence(Resp(503), Resp(503), Resp(503)), sleep=lambda s: None)


def test_client_errors_not_retried():
    calls = []

    def send():
        calls.append(1)
        return Resp(404)

    with pytest.raises(requests.HTTPError):
        with_retries(send, sleep=lambda s: None)
    assert len(calls) == 1
