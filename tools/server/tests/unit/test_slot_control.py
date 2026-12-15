import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def _assert_501_slot_control(res):
    assert res.status_code == 501
    assert "--slot-control" in res.body["error"]["message"]


def test_slot_pin_unpin_truncate_disabled_by_default():
    global server
    server.start()

    _assert_501_slot_control(server.make_request("POST", "/slots/0?action=pin"))
    _assert_501_slot_control(server.make_request("POST", "/slots/0?action=unpin"))
    _assert_501_slot_control(server.make_request("POST", "/slots/0?action=truncate", data={"start_pos": 0, "end_pos": 1}))
    _assert_501_slot_control(server.make_request("POST", "/slots/0/pin"))
    _assert_501_slot_control(server.make_request("POST", "/slots/0/unpin"))
    _assert_501_slot_control(server.make_request("POST", "/slots/0/truncate", data={"start_pos": 0, "end_pos": 1}))


def test_slot_pin_unpin_truncate_enabled_by_flag():
    global server
    server.slot_control = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 0,
        "n_predict": 4,
        "temperature": 0.0,
    })
    assert res.status_code == 200

    assert server.make_request("POST", "/slots/0?action=pin").status_code == 200
    assert server.make_request("POST", "/slots/0?action=unpin").status_code == 200
    assert server.make_request("POST", "/slots/0?action=truncate", data={"start_pos": 0, "end_pos": 1}).status_code == 200
    assert server.make_request("POST", "/slots/0/pin").status_code == 200
    assert server.make_request("POST", "/slots/0/unpin").status_code == 200
    assert server.make_request("POST", "/slots/0/truncate", data={"start_pos": 0, "end_pos": 1}).status_code == 200


def test_slot_save_still_gated_without_slot_save_path():
    global server
    server.start()

    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "slot0.bin"})
    assert res.status_code == 501
    assert "--slot-save-path" in res.body["error"]["message"]
