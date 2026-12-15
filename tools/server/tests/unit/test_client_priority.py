"""Acceptance smoke test for --client-priority.

The server does not expose the effective per-request priority through /slots,
/metrics or any debug field, so this only checks that a priority in the request
body or the X-AF-Priority header is accepted (HTTP 200) with and without the
--client-priority flag. It does not check ordering: that is covered by the
server_queue and server_request_priority unit tests in tests/test-server-component.cpp.
"""

import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def _completion(**kwargs):
    global server
    return server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "n_predict": 4,
        "temperature": 0.0,
        **kwargs,
    })


def _assert_ok(res):
    assert res.status_code == 200
    assert res.body["content"] != ""


def test_client_priority_acceptance_without_flag():
    global server
    server.start()

    _assert_ok(_completion(priority=0))

    res = server.make_request("POST", "/completion",
        data={"prompt": "The quick brown fox", "n_predict": 4, "temperature": 0.0},
        headers={"X-AF-Priority": "0"})
    _assert_ok(res)


def test_client_priority_acceptance_with_flag():
    global server
    server.client_priority = True
    server.start()

    _assert_ok(_completion(priority=0))

    res = server.make_request("POST", "/completion",
        data={"prompt": "The quick brown fox", "n_predict": 4, "temperature": 0.0},
        headers={"X-AF-Priority": "9"})
    _assert_ok(res)
