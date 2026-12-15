import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


SESSION_ID = "client-session-deadbeef"


def _chat(data=None, headers=None):
    return server.make_request("POST", "/v1/chat/completions", data={
        "model": "tinyllama-2",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "Hello"}],
        **(data or {}),
    }, headers=headers)


def _completion(data=None, headers=None):
    return server.make_request("POST", "/v1/completions", data={
        "model": "tinyllama-2",
        "prompt": "I believe the meaning of life is",
        "n_predict": 4,
        "temperature": 0.0,
        **(data or {}),
    }, headers=headers)


def _assert_distinct_ids(ids):
    assert len(ids) == 2
    assert ids[0] != ids[1]
    for cmpl_id in ids:
        assert cmpl_id != SESSION_ID
        assert cmpl_id.startswith("chatcmpl-")


def test_session_id_body_does_not_replace_completion_id():
    global server
    server.start()

    chat_ids = [_chat({"session_id": SESSION_ID}).body["id"] for _ in range(2)]
    _assert_distinct_ids(chat_ids)

    completion_ids = [_completion({"session_id": SESSION_ID}).body["id"] for _ in range(2)]
    _assert_distinct_ids(completion_ids)


def test_session_id_header_does_not_replace_completion_id():
    global server
    server.start()

    headers = {"X-Session-ID": SESSION_ID}
    chat_ids = [_chat(headers=headers).body["id"] for _ in range(2)]
    _assert_distinct_ids(chat_ids)

    completion_ids = [_completion(headers=headers).body["id"] for _ in range(2)]
    _assert_distinct_ids(completion_ids)


def test_no_session_id_still_gets_chatcmpl_prefix():
    global server
    server.start()

    assert _chat().body["id"].startswith("chatcmpl-")
    assert _completion().body["id"].startswith("chatcmpl-")


def test_control_by_session_id_does_not_match_live_slot():
    global server
    server.start()

    # the session id is never a completion id, so the control lookup must not resolve it
    res = server.make_request("POST", "/v1/chat/completions/control", data={
        "id": SESSION_ID,
        "action": "reasoning_end",
    })
    assert res.status_code == 200
    assert res.body["success"] is False