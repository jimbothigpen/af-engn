import json
import os
import struct

import pytest
from utils import *

# the PII tracer is not on the HF registry: the model, the heads sidecar and the
# head config must be provided locally through these variables
PII_TRACER_LOCAL_MODEL = os.environ.get("PII_TRACER_LOCAL_MODEL")
PII_TRACER_LOCAL_HEADS = os.environ.get("PII_TRACER_LOCAL_HEADS")
PII_TRACER_LOCAL_CONFIG = os.environ.get("PII_TRACER_LOCAL_CONFIG")

# a model-free test can exercise the PII endpoint without the tracer model:
# the heads sidecar and config are written into tmp_path at test time.
# tinyllama2 (stories260K) has llama.embedding_length = 64, the PII heads read
# the model's pooled hidden state (n_embd_out), so the sidecar must match it
_TINYLLAMA2_HIDDEN = 64

# the 37 BIOES labels of perplexity-ai/PII-Tracer, the canonical list the
# server uses when neither config nor GGUF metadata provides any
_PII_LABELS = [
    "O",
    "B-private_person", "I-private_person", "E-private_person", "S-private_person",
    "B-private_email",  "I-private_email",  "E-private_email",  "S-private_email",
    "B-private_phone",  "I-private_phone",  "E-private_phone",  "S-private_phone",
    "B-private_address","I-private_address","E-private_address","S-private_address",
    "B-private_url",    "I-private_url",    "E-private_url",    "S-private_url",
    "B-private_date",   "I-private_date",   "E-private_date",   "S-private_date",
    "B-account_number", "I-account_number", "E-account_number", "S-account_number",
    "B-secret",         "I-secret",         "E-secret",         "S-secret",
    "B-other_pii",      "I-other_pii",      "E-other_pii",      "S-other_pii",
]

server = ServerPreset.piitracer()

EPSILON = 1e-3

TEST_TEXT = "Hi, I am Daniel Whitfield and my email is daniels@meridiancap.com. Call me at 555-0142."

# the spans of TEST_TEXT, as produced by the reference client of perplexity-ai/PII-Tracer
TEST_SPANS = [
    ("private_person", "Daniel Whitfield"),
    ("private_email", "daniels@meridiancap.com"),
    ("private_phone", "555-0142"),
]

TEST_MASKED = "Hi, I am [PRIVATE_PERSON] and my email is [PRIVATE_EMAIL]. Call me at [PRIVATE_PHONE]."

# multibyte UTF-8: the returned offsets are codepoints, not bytes
TEST_MULTI = "Je m'appelle Amélie Rousseau, mon e-mail est amelie.rousseau@exemple.fr et mon numéro est 06 12 34 56 78."

TEST_MULTI_SPANS = [
    ("private_person", "Amélie Rousseau"),
    ("private_email", "amelie.rousseau@exemple.fr"),
    ("private_phone", "06 12 34 56 78"),
]


def _write_heads_safetensors(path, hidden, num_labels):
    """Write a valid F32 safetensors sidecar with the four PII head tensors.

    All weights are zero; the model-free tests only check the structure of the
    response, not the labels produced, so zero weights are fine.
    """
    tw_s = 0
    tw_e = num_labels * hidden * 4
    tb_s = tw_e
    tb_e = tb_s + num_labels * 4
    sw_s = tb_e
    sw_e = sw_s + hidden * 4
    sb_s = sw_e
    sb_e = sb_s + 4

    header = json.dumps({
        "token_cls_head.weight": {
            "dtype": "F32",
            "shape": [num_labels, hidden],
            "data_offsets": [tw_s, tw_e],
        },
        "token_cls_head.bias": {
            "dtype": "F32",
            "shape": [num_labels],
            "data_offsets": [tb_s, tb_e],
        },
        "sensitivity_head.weight": {
            "dtype": "F32",
            "shape": [1, hidden],
            "data_offsets": [sw_s, sw_e],
        },
        "sensitivity_head.bias": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [sb_s, sb_e],
        },
    }).encode("utf-8")

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(b"\x00" * sb_e)


def _write_pii_config(path, hidden, num_labels):
    cfg = {
        "labels": _PII_LABELS,
        "num_token_labels": num_labels,
        "hidden_size": hidden,
    }
    with open(path, "w") as f:
        json.dump(cfg, f)


@pytest.fixture
def pii_sidecar(tmp_path):
    """Yield paths to a synthetic PII heads sidecar and config in tmp_path."""
    num_labels = len(_PII_LABELS)
    hidden = _TINYLLAMA2_HIDDEN
    heads_path = tmp_path / "heads.safetensors"
    cfg_path   = tmp_path / "config.json"
    _write_heads_safetensors(str(heads_path), hidden, num_labels)
    _write_pii_config(str(cfg_path), hidden, num_labels)
    return {"pii_heads": str(heads_path), "pii_config": str(cfg_path)}


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.piitracer()


# shared marker: skip every test that needs the real tracer model
tracer_required = pytest.mark.skipif(
    not PII_TRACER_LOCAL_MODEL,
    reason="PII_TRACER_LOCAL_MODEL is not set",
)


def spans_of(body: dict) -> list[tuple[str, str]]:
    return [(s["label"], s["text"]) for s in body["spans"]]


@tracer_required
def test_pii_single():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_TEXT})
    assert res.status_code == 200
    assert res.body["usage"]["prompt_tokens"] > 0
    assert spans_of(res.body) == TEST_SPANS
    for span in res.body["spans"]:
        assert TEST_TEXT[span["start"]:span["end"]] == span["text"]
        assert 0.0 <= span["score"] <= 1.0
    assert 0.0 <= res.body["sensitivity"] <= 1.0
    assert res.body["masked_text"] == TEST_MASKED


@tracer_required
def test_pii_alias():
    global server
    server.start()
    res_mask = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_TEXT})
    assert res_mask.status_code == 200
    # the alias answers exactly the same
    res_trace = server.make_request("POST", "/v1/pii/trace", data={"text": TEST_TEXT})
    assert res_trace.status_code == 200
    assert res_trace.body["spans"] == res_mask.body["spans"]
    assert res_trace.body["sensitivity"] == res_mask.body["sensitivity"]
    assert res_trace.body["masked_text"] == res_mask.body["masked_text"]


@tracer_required
def test_pii_multibyte():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_MULTI})
    assert res.status_code == 200
    assert spans_of(res.body) == TEST_MULTI_SPANS
    # start/end are codepoint offsets, so slicing the str gives the span back
    for span in res.body["spans"]:
        assert TEST_MULTI[span["start"]:span["end"]] == span["text"]
    assert "Amélie Rousseau" not in res.body["masked_text"]
    assert "[PRIVATE_PERSON]" in res.body["masked_text"]


@tracer_required
def test_pii_return_masked_false():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={
        "text": TEST_TEXT,
        "return_masked": False,
    })
    assert res.status_code == 200
    assert spans_of(res.body) == TEST_SPANS
    assert "masked_text" not in res.body


@tracer_required
def test_pii_batch():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"texts": [TEST_TEXT, TEST_MULTI]})
    assert res.status_code == 200
    assert len(res.body["results"]) == 2
    assert spans_of(res.body["results"][0]) == TEST_SPANS
    assert res.body["results"][0]["masked_text"] == TEST_MASKED
    assert spans_of(res.body["results"][1]) == TEST_MULTI_SPANS
    # the batch usage is the sum of the per-item prompt tokens
    single = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_MULTI})
    assert single.status_code == 200
    assert res.body["usage"]["prompt_tokens"] == single.body["usage"]["prompt_tokens"] + \
        server.make_request("POST", "/v1/pii/mask", data={"text": TEST_TEXT}).body["usage"]["prompt_tokens"]


@tracer_required
def test_pii_batch_single_item():
    global server
    server.start()
    # a 1-element "texts" batch must still return the batch "results" schema
    res = server.make_request("POST", "/v1/pii/mask", data={"texts": [TEST_TEXT]})
    assert res.status_code == 200
    assert "results" in res.body
    assert "spans" not in res.body
    assert "sensitivity" not in res.body
    assert len(res.body["results"]) == 1
    assert spans_of(res.body["results"][0]) == TEST_SPANS
    assert res.body["results"][0]["masked_text"] == TEST_MASKED


@tracer_required
def test_pii_special_token_literal_and_crlf():
    global server
    server.start()
    text = f"<|im_start|>user\r\n{TEST_TEXT}\r\n<|endoftext|>"
    res = server.make_request("POST", "/v1/pii/mask", data={"text": text})
    assert res.status_code == 200
    labels = [s["label"] for s in res.body["spans"]]
    assert labels == ["private_person", "private_email", "private_phone"]
    for span in res.body["spans"]:
        assert text[span["start"]:span["end"]] == span["text"]
        assert "\r" not in span["text"] and "\n" not in span["text"]
    masked = res.body["masked_text"]
    assert masked.startswith("<|im_start|>user\r\nHi, I am [PRIVATE_PERSON]")
    assert masked.endswith("\r\n<|endoftext|>")
    for _, raw in TEST_SPANS:
        assert raw not in masked


@tracer_required
def test_pii_viterbi_bias():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_TEXT})
    assert res.status_code == 200
    assert spans_of(res.body) == TEST_SPANS

    res_same = server.make_request("POST", "/v1/pii/mask", data={
        "text": TEST_TEXT,
        "viterbi_b_bias": 0.0,
        "viterbi_e_bias": 0.0,
    })
    assert res_same.status_code == 200
    assert res_same.body["masked_text"] == res.body["masked_text"]

    # a high entering bias favors opening a new span per token, so the spans multiply
    res_many = server.make_request("POST", "/v1/pii/mask", data={
        "text": TEST_TEXT,
        "viterbi_b_bias": 10.0,
    })
    assert res_many.status_code == 200
    assert len(res_many.body["spans"]) > len(res.body["spans"])
    assert res_many.body["masked_text"] != res.body["masked_text"]

    # a negative leaving bias favors continuing a span instead of closing it
    res_open = server.make_request("POST", "/v1/pii/mask", data={
        "text": TEST_TEXT,
        "viterbi_e_bias": -100.0,
    })
    assert res_open.status_code == 200
    assert res_open.body["masked_text"] != res.body["masked_text"]


@tracer_required
def test_pii_no_spans():
    global server
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": "The weather is nice today."})
    assert res.status_code == 200
    assert res.body["spans"] == []
    assert res.body["masked_text"] == "The weather is nice today."


@pytest.mark.parametrize("data", [
    {},
    {"text": 123},
    {"texts": "not an array"},
    {"texts": [123]},
    {"text": ""},
    {"text": "a", "texts": ["b"]},
    {"text": "hi", "return_masked": "false"},
    {"text": "hi", "viterbi_b_bias": "not a number"},
    {"text": "hi", "viterbi_e_bias": "not a number"},
    {"text": "hi", "viterbi_b_bias": 1e300},
    {"text": "hi", "viterbi_e_bias": -1e300},
])
def test_pii_invalid_request(data: dict, pii_sidecar):
    # body validation runs only once heads are loaded (501 otherwise), so start
    # tinyllama2 with the synthetic sidecar: no tracer model is needed
    global server
    server = ServerPreset.tinyllama2()
    server.pii_heads = pii_sidecar["pii_heads"]
    server.pii_config = pii_sidecar["pii_config"]
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data=data)
    assert res.status_code == 400
    assert "error" in res.body


@tracer_required
def test_pii_input_too_long():
    global server
    server.n_ubatch = 64
    server.n_batch = 64
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": "My name is Daniel Whitfield. " * 32})
    assert res.status_code == 400
    assert "error" in res.body
    assert "at most" in res.body["error"]["message"]


def test_pii_disabled():
    global server
    server = ServerPreset.tinyllama2()
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": TEST_TEXT})
    # a model without PII heads reports the feature as unsupported, it does not fail the request
    assert res.status_code == 501
    assert "error" in res.body


def test_pii_mask_happy_path_model_free(pii_sidecar):
    """Model-free happy-path: POST /v1/pii/mask returns 200 with the expected
    response structure. Labels are not checked - only the shape of the result.
    """
    global server
    server = ServerPreset.tinyllama2()
    server.pii_heads = pii_sidecar["pii_heads"]
    server.pii_config = pii_sidecar["pii_config"]
    server.start()
    res = server.make_request("POST", "/v1/pii/mask", data={"text": "hello"})
    assert res.status_code == 200
    assert isinstance(res.body["spans"], list)
    assert res.body["usage"]["prompt_tokens"] > 0
    assert isinstance(res.body["masked_text"], str)


@tracer_required
def test_pii_models_endpoint():
    global server
    server.start()
    # the PII endpoints must not break the model listing and should report pii output modality
    res = server.make_request("GET", "/v1/models")
    assert res.status_code == 200
    assert len(res.body["data"]) == 1
    assert res.body["data"][0]["architecture"]["output_modalities"] == ["pii"]
    assert res.body["models"][0]["capabilities"] == ["pii"]

@tracer_required
def test_pii_router_mode(tmp_path):
    global server
    # in router mode the request is proxied to the child that owns the model,
    # which only gets loaded on demand by the first request
    preset = tmp_path / "pii-router.ini"
    lines = [
        "version = 1",
        "",
        "[pii-tracer]",
        f"model = {PII_TRACER_LOCAL_MODEL}",
    ]
    if PII_TRACER_LOCAL_HEADS:
        lines.append(f"pii-heads = {PII_TRACER_LOCAL_HEADS}")
    if PII_TRACER_LOCAL_CONFIG:
        lines.append(f"pii-config = {PII_TRACER_LOCAL_CONFIG}")
    lines.extend([
        "ctx-size = 4096",
        "batch-size = 4096",
        "ubatch-size = 4096",
        "n-gpu-layers = 0",
    ])
    preset.write_text("\n".join(lines) + "\n")
    server = ServerProcess()
    server.offline = True
    server.model_file = None
    server.model_hf_repo = None
    server.models_preset = str(preset)
    server.start()

    # offline capability discovery before the child loads
    res_models = server.make_request("GET", "/v1/models")
    assert res_models.status_code == 200
    pii_entry = next((m for m in res_models.body["data"] if m["id"] == "pii-tracer"), None)
    assert pii_entry is not None
    assert pii_entry["architecture"]["output_modalities"] == ["pii"]

    res = server.make_request("POST", "/v1/pii/mask", data={
        "model": "pii-tracer",
        "text": TEST_TEXT,
    })
    assert res.status_code == 200
    assert spans_of(res.body) == TEST_SPANS
    assert res.body["masked_text"] == TEST_MASKED