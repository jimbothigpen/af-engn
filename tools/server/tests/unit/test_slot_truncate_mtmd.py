import pytest
from utils import *
import base64
import requests

server: ServerProcess

IMG_URL = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"


def img_data_uri() -> str:
    response = requests.get(IMG_URL, timeout=30)
    response.raise_for_status()
    return "data:image/png;base64," + base64.b64encode(response.content).decode("utf-8")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.slot_control = True


def test_slot_truncate_rejects_multimodal_prompt():
    global server
    server.start()

    # fill slot 0 with a prompt that holds an image
    res = server.make_request("POST", "/chat/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this:\n"},
                {"type": "image_url", "image_url": {"url": img_data_uri()}},
            ]},
        ],
    })
    assert res.status_code == 200

    # truncation of an mtmd prompt must be rejected, not abort the server
    res = server.make_request("POST", "/slots/0?action=truncate", data={"start_pos": 0, "end_pos": 1})
    assert res.status_code == 400
    assert "multimodal" in res.body["error"]["message"]

    # the server is still alive
    res = server.make_request("GET", "/health")
    assert res.status_code == 200

    # normal text generation still works
    res = server.make_request("POST", "/chat/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "messages": [{"role": "user", "content": "Say hello"}],
    })
    assert res.status_code == 200


def test_slot_truncate_text_prompt_ok():
    global server
    server = ServerPreset.tinyllama2()
    server.slot_control = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 0,
        "n_predict": 4,
        "temperature": 0.0,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=truncate", data={"start_pos": 0, "end_pos": 1})
    assert res.status_code == 200

    res = server.make_request("GET", "/health")
    assert res.status_code == 200
