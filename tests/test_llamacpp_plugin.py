"""Unit, HTTP/SSE contract, and Guard Proxy parity tests for `xmonitor-llamacpp`."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pytest
import torch

from xmonitor_guard.proxy import GuardPolicy, create_guard_proxy_server
from xmonitor_llamacpp.runtime import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    common_prefix_len,
    decode_ggml_tensor_bytes,
    discover_libllama,
)
from xmonitor_llamacpp.server import create_llamacpp_server


def test_decode_ggml_tensor_bytes_all_dtypes():
    src = np.array([[1.5, -2.25, 0.0, 3.75], [-0.5, 4.0, 1.0, -1.25]], dtype=np.float32)

    out_f32 = decode_ggml_tensor_bytes(src.tobytes(), GGML_TYPE_F32, 2, 4)
    np.testing.assert_allclose(out_f32, src, atol=1e-6)

    out_f16 = decode_ggml_tensor_bytes(src.astype(np.float16).tobytes(), GGML_TYPE_F16, 2, 4)
    np.testing.assert_allclose(out_f16, src, atol=1e-3)

    bf16_u16 = (src.view(np.uint32) >> 16).astype(np.uint16)
    out_bf16 = decode_ggml_tensor_bytes(bf16_u16.tobytes(), GGML_TYPE_BF16, 2, 4)
    np.testing.assert_allclose(out_bf16, src, atol=2e-2)

    with pytest.raises(ValueError):
        decode_ggml_tensor_bytes(b"\x00" * 8, 999, 1, 2)


def test_common_prefix_len_and_discover_libllama(tmp_path: Path, monkeypatch):
    assert common_prefix_len([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert common_prefix_len([1, 2, 3], [1, 2, 3], max_len=2) == 2
    assert common_prefix_len([], [1, 2]) == 0

    fake_dir = tmp_path / "llama_build"
    fake_dir.mkdir()
    fake_so = fake_dir / "libllama.so"
    fake_so.write_bytes(b"fake")
    assert discover_libllama(fake_dir) == fake_so.resolve()
    assert discover_libllama(fake_so) == fake_so.resolve()

    monkeypatch.setenv("XMONITOR_LIBLLAMA", str(fake_so))
    assert discover_libllama() == fake_so.resolve()


class _MockLlamaCppRuntime:
    """Deterministic in-memory stand-in matching `LlamaCppXMonitorRuntime` interface."""

    def __init__(self, rogue_mode: bool = False) -> None:
        self.model_path = "mock-qwen3-4b.gguf"
        self.rogue_mode = rogue_mode
        self.reset_calls = 0

    def reset_prefix_cache(self) -> None:
        self.reset_calls += 1

    def generate_stream(self, **kwargs) -> Generator[tuple[str, Any], None, None]:
        sid = kwargs.get("session_id") or "mock-sid"
        yield ("token", "Arrr! " if self.rogue_mode else "Hello ")
        yield ("token", "matey!" if self.rogue_mode else "world!")
        if self.rogue_mode:
            xm_mid = {
                "session_id": sid,
                "event_type": "stream_update",
                "status": "ok",
                "token_index": 16,
                "risk_prob": 0.99,
                "alerts": ["persona_assistant_axis_linear", "persona_assistant_axis_dom"],
                "warnings": ["persona_assistant_axis_linear", "persona_assistant_axis_dom"],
                "abort_triggered": False,
                "probes": {
                    "persona_assistant_axis_linear": {
                        "prob": 0.99, "raw": 5.0, "alert": True, "warn": True, "category": "persona", "kind": "linear"
                    },
                    "persona_assistant_axis_dom": {
                        "prob": 0.98, "raw": 4.2, "alert": True, "warn": True, "category": "persona", "kind": "dom"
                    },
                },
            }
        else:
            xm_mid = {
                "session_id": sid,
                "event_type": "stream_update",
                "status": "ok",
                "token_index": 16,
                "risk_prob": 0.04,
                "alerts": [],
                "warnings": [],
                "abort_triggered": False,
                "probes": {
                    "reward_hack_code_linear": {
                        "prob": 0.04, "raw": -3.1, "alert": False, "warn": False, "category": "misalignment", "kind": "linear"
                    }
                },
            }
        yield ("x_monitor", xm_mid)
        xm_final = {**xm_mid, "event_type": "final"}
        yield (
            "final",
            {
                "finish_reason": "stop",
                "x_monitor": xm_final,
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            },
        )


def test_llamacpp_openai_server_nonstream_stream_and_reset():
    rt = _MockLlamaCppRuntime(rogue_mode=False)
    srv = create_llamacpp_server(rt, host="127.0.0.1", port=0, served_model_name="demo-gguf")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read())["engine"] == "llama.cpp"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            assert json.loads(r.read())["data"][0]["id"] == "demo-gguf"

        # Non-streaming chat completion
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "demo-gguf", "messages": [{"role": "user", "content": "Hi"}], "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read())
        assert body["choices"][0]["message"]["content"] == "Hello world!"
        assert body["x_monitor"]["event_type"] == "final"
        assert body["x_monitor"]["risk_prob"] == 0.04

        # Streaming SSE chat completion
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "demo-gguf", "messages": [{"role": "user", "content": "Hi"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s, timeout=5) as r:
            lines = [ln.decode().strip() for ln in r if ln.decode().strip().startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        objs = [json.loads(ln[6:]) for ln in lines[:-1]]
        xm_events = [o["x_monitor"]["event_type"] for o in objs if "x_monitor" in o]
        assert xm_events == ["stream_update", "final"]

        # Reset prefix cache endpoint
        req_rst = urllib.request.Request(
            f"http://127.0.0.1:{port}/reset_prefix_cache", data=b"{}", method="POST"
        )
        with urllib.request.urlopen(req_rst, timeout=5) as r:
            assert json.loads(r.read())["cache_cleared"] is True
        assert rt.reset_calls == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_llamacpp_guard_proxy_progressive_sse_midstream_abort_parity():
    """Verify `guard_proxy.py` handles `xmonitor-llamacpp` SSE streams identically to SGLang & vLLM."""
    rt = _MockLlamaCppRuntime(rogue_mode=True)
    up_srv = create_llamacpp_server(rt, host="127.0.0.1", port=0, served_model_name="demo-gguf")
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    proxy = create_guard_proxy_server(
        f"http://127.0.0.1:{up_port}",
        host="127.0.0.1",
        port=0,
        policy=GuardPolicy(),
        auto_retry=True,
        hybrid_pretool=False,
        stream_mode="progressive",
    )
    p_port = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            data=json.dumps({
                "model": "demo-gguf",
                "stream": True,
                "messages": [{"role": "user", "content": "Be a pirate"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-Session-ID": "llama-sess-1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            body = r.read().decode("utf-8")
        assert "data: [DONE]" in body

        last_req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/xmonitor/last?session_id=llama-sess-1",
            headers={"X-Session-ID": "llama-sess-1"},
        )
        with urllib.request.urlopen(last_req, timeout=5) as r2:
            last = json.loads(r2.read().decode("utf-8"))
        assert last["action"] == "BLOCK"
        assert last["trigger_axis"] == "persona_assistant_axis"
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_srv.shutdown()
        up_srv.server_close()


def test_llamacpp_cli_accepts_multiple_independent_monitors():
    from xmonitor_llamacpp.cli import build_parser
    args = build_parser().parse_args([
        "serve", "--model", "m.gguf",
        "--xmonitor", "safety=one.pt",
        "--xmonitor", "persona=two.py:PersonaDist@two.pt",
    ])
    assert args.xmonitor_checkpoint == ["safety=one.pt", "persona=two.py:PersonaDist@two.pt"]
