import os
import tempfile
import pytest
from utils import *

LORA_FILE_URL = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf"

LONG_PROMPT = (
    "Look in thy glass and tell the face thou viewest, now is the time that face "
    "should form another, whose fresh repair if now thou not renewest, thou dost "
    "beguile the world, unbless some mother. For where is she so fair whose unear'd "
    "womb disdains the tillage of thy husbandry?"
)


def _make_server(n_slots: int = 2, init_without_apply: bool = True, cache_ram: int = 512):
    srv = ServerPreset.stories15m_moe()
    lora_path = download_file(LORA_FILE_URL)
    srv.n_slots = n_slots
    srv.cache_ram = cache_ram
    srv.lora_files = [f"shakespeare={lora_path},alt={lora_path}"]
    srv.lora_init_without_apply = init_without_apply
    return srv, lora_path


def test_named_preload_get_adapters_and_explicit_empty():
    srv, _ = _make_server(n_slots=1, init_without_apply=True)
    srv.start()
    try:
        res = srv.make_request("GET", "/lora-adapters")
        assert res.status_code == 200
        adapters = res.body
        assert len(adapters) == 2
        assert adapters[0]["id"] == 0
        assert adapters[0]["name"] == "shakespeare"
        assert adapters[0]["scale"] == 0.0
        assert adapters[1]["id"] == 1
        assert adapters[1]["name"] == "alt"
        assert adapters[1]["scale"] == 0.0

        # Omitted "lora" under --lora-init-without-apply must run Base model
        base_omitted = srv.make_request("POST", "/completion", data={
            "prompt": "Look in thy glass",
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 24,
            "cache_prompt": False,
        })
        assert base_omitted.status_code == 200

        # Per-request by name via /completion and /v1/chat/completions
        lora_by_name = srv.make_request("POST", "/completion", data={
            "prompt": "Look in thy glass",
            "lora": [{"name": "shakespeare", "scale": 1.0}],
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 24,
            "cache_prompt": False,
        })
        assert lora_by_name.status_code == 200
        assert lora_by_name.body["content"] != base_omitted.body["content"]

        # Alias field "lora_adapters" with default scale=1.0
        lora_alias_field = srv.make_request("POST", "/completion", data={
            "prompt": "Look in thy glass",
            "lora_adapters": [{"name": "shakespeare"}],
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 24,
            "cache_prompt": False,
        })
        assert lora_alias_field.status_code == 200
        assert lora_alias_field.body["content"] == lora_by_name.body["content"]

        # Set global default to shakespeare=1.0, then verify explicit "lora": [] forces Base!
        res_set = srv.make_request("POST", "/lora-adapters", data=[{"name": "shakespeare", "scale": 1.0}])
        assert res_set.status_code == 200

        omitted_now_lora = srv.make_request("POST", "/completion", data={
            "prompt": "Look in thy glass",
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 24,
            "cache_prompt": False,
        })
        assert omitted_now_lora.status_code == 200
        assert omitted_now_lora.body["content"] == lora_by_name.body["content"]

        forced_base = srv.make_request("POST", "/completion", data={
            "prompt": "Look in thy glass",
            "lora": [],
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 24,
            "cache_prompt": False,
        })
        assert forced_base.status_code == 200
        assert forced_base.body["content"] == base_omitted.body["content"]

        # Verify /v1/chat/completions accepts "lora" by name and []
        chat_lora = srv.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": "Look in thy glass"}],
            "lora": [{"name": "shakespeare", "scale": 1.0}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 20,
        })
        chat_base = srv.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": "Look in thy glass"}],
            "lora": [],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 20,
        })
        assert chat_lora.status_code == 200
        assert chat_base.status_code == 200
        assert chat_lora.body["choices"][0]["message"]["content"] != chat_base.body["choices"][0]["message"]["content"]
    finally:
        srv.stop()


def test_unknown_lora_returns_400():
    srv, _ = _make_server(n_slots=1, init_without_apply=True)
    srv.start()
    try:
        bad_payloads = [
            {"prompt": "hi", "lora": [{"name": "nonexistent", "scale": 1.0}]},
            {"prompt": "hi", "lora": [{"id": 99, "scale": 1.0}]},
            {"prompt": "hi", "lora": [{"id": -1, "scale": 1.0}]},
            {"prompt": "hi", "lora": [{"name": "shakespeare", "scale": "bad"}]},
            {"prompt": "hi", "lora": [{"name": "shakespeare"}], "lora_adapters": []},
        ]
        for payload in bad_payloads:
            res = srv.make_request("POST", "/completion", data=payload)
            assert res.status_code == 400, f"Expected 400 for {payload}, got {res.status_code}: {res.body}"

        res_chat = srv.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": "hi"}],
            "lora": [{"name": "does_not_exist", "scale": 1.0}],
        })
        assert res_chat.status_code == 400

        res_post = srv.make_request("POST", "/lora-adapters", data=[{"name": "does_not_exist", "scale": 1.0}])
        assert res_post.status_code == 400
    finally:
        srv.stop()


def test_concurrent_parallel_2_microbatch_isolation():
    srv, _ = _make_server(n_slots=2, init_without_apply=True, cache_ram=0)
    srv.start()
    try:
        def req_body(lora_spec):
            return {
                "prompt": LONG_PROMPT,
                "lora": lora_spec,
                "temperature": 0.0,
                "seed": 42,
                "n_predict": 32,
                "cache_prompt": False,
            }

        spec_base = []
        spec_a    = [{"name": "shakespeare", "scale": 1.0}]
        spec_b    = [{"name": "alt", "scale": 0.5}]

        # Isolated single-request ground truth
        ref_base = srv.make_request("POST", "/completion", data=req_body(spec_base))
        ref_a    = srv.make_request("POST", "/completion", data=req_body(spec_a))
        ref_b    = srv.make_request("POST", "/completion", data=req_body(spec_b))
        assert ref_base.status_code == 200
        assert ref_a.status_code == 200
        assert ref_b.status_code == 200
        assert len({ref_base.body["content"], ref_a.body["content"], ref_b.body["content"]}) == 3

        # Concurrent pair 1: LoRA A vs Base
        r1 = parallel_function_calls([
            (srv.make_request, ("POST", "/completion", req_body(spec_a))),
            (srv.make_request, ("POST", "/completion", req_body(spec_base))),
        ])
        assert [r.status_code for r in r1] == [200, 200]
        assert r1[0].body["content"] == ref_a.body["content"]
        assert r1[1].body["content"] == ref_base.body["content"]

        # Concurrent pair 2: LoRA A vs LoRA B (different scales/adapters)
        r2 = parallel_function_calls([
            (srv.make_request, ("POST", "/completion", req_body(spec_a))),
            (srv.make_request, ("POST", "/completion", req_body(spec_b))),
        ])
        assert [r.status_code for r in r2] == [200, 200]
        assert r2[0].body["content"] == ref_a.body["content"]
        assert r2[1].body["content"] == ref_b.body["content"]

        # Concurrent pair 3: same LoRA batched together
        r3 = parallel_function_calls([
            (srv.make_request, ("POST", "/completion", req_body(spec_a))),
            (srv.make_request, ("POST", "/completion", req_body(spec_a))),
        ])
        assert [r.status_code for r in r3] == [200, 200]
        assert r3[0].body["content"] == ref_a.body["content"]
        assert r3[1].body["content"] == ref_a.body["content"]
    finally:
        srv.stop()


def test_prefix_cache_ram_isolation_base_lora_base():
    srv, _ = _make_server(n_slots=1, init_without_apply=True, cache_ram=512)
    srv.start()
    try:
        def complete(lora_spec, cache_prompt=True):
            res = srv.make_request("POST", "/completion", data={
                "prompt": LONG_PROMPT,
                "lora": lora_spec,
                "temperature": 0.0,
                "seed": 42,
                "n_predict": 24,
                "cache_prompt": cache_prompt,
            })
            assert res.status_code == 200
            return res.body

        expected_base = complete([], cache_prompt=False)["content"]
        expected_lora = complete([{"name": "shakespeare", "scale": 1.0}], cache_prompt=False)["content"]
        assert expected_base != expected_lora

        # Fresh server to start with clean RAM cache
        srv.stop()
        srv.start()

        # 1) Base -> populates slot & RAM cache under Base signature
        r_base1 = complete([])
        assert r_base1["content"] == expected_base

        # 2) LoRA A -> must NOT reuse Base KV (cache_n <= 1) and must match LoRA ground truth
        r_lora = complete([{"name": "shakespeare", "scale": 1.0}])
        assert r_lora["timings"]["cache_n"] <= 1
        assert r_lora["content"] == expected_lora

        # 3) Base again -> must get a RAM cache hit (cache_n > 1) and match Base ground truth
        r_base2 = complete([])
        assert r_base2["timings"]["cache_n"] > 1
        assert r_base2["content"] == expected_base
    finally:
        srv.stop()


def test_router_mode_lora_forwarding_and_alias_adapter():
    lora_path = download_file(LORA_FILE_URL)
    preset_srv = ServerPreset.stories15m_moe()
    # resolve local gguf path from preset
    model_path = download_file(
        f"https://huggingface.co/{preset_srv.model_hf_repo}/resolve/main/{preset_srv.model_hf_file}"
    )

    with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as tf:
        tf.write(
            "[stories]\n"
            f"model = {model_path}\n"
            f"lora = shakespeare={lora_path}\n"
            "lora-init-without-apply = true\n"
            "ctx-size = 1024\n"
            "parallel = 2\n"
        )
        preset_path = tf.name

    router = ServerProcess()
    router.model_hf_repo = None
    router.model_hf_file = None
    router.model_file = None
    router.models_preset = preset_path

    try:
        router.start()
        res_base = router.make_request("POST", "/completion", data={
            "model": "stories",
            "prompt": "Look in thy glass",
            "lora": [],
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 20,
            "cache_prompt": False,
        })
        assert res_base.status_code == 200

        res_explicit = router.make_request("POST", "/completion", data={
            "model": "stories",
            "prompt": "Look in thy glass",
            "lora": [{"name": "shakespeare", "scale": 1.0}],
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 20,
            "cache_prompt": False,
        })
        assert res_explicit.status_code == 200
        assert res_explicit.body["content"] != res_base.body["content"]

        # alias:adapter model-name shorthand
        res_colon = router.make_request("POST", "/completion", data={
            "model": "stories:shakespeare",
            "prompt": "Look in thy glass",
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 20,
            "cache_prompt": False,
        })
        assert res_colon.status_code == 200
        assert res_colon.body["content"] == res_explicit.body["content"]

        # alias:unknown must return HTTP 400 (child rejects unknown adapter, no silent base fallback)
        res_bad = router.make_request("POST", "/completion", data={
            "model": "stories:unknown_cartridge",
            "prompt": "Look in thy glass",
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 10,
        })
        assert res_bad.status_code == 400
    finally:
        router.stop()
        if os.path.exists(preset_path):
            os.unlink(preset_path)
