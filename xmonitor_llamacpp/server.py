"""OpenAI-compatible HTTP/SSE Server wrapping `LlamaCppXMonitorRuntime`.

Emits the exact same wire format as `xmonitor-sglang` and `xmonitor-vllm`:
  - `GET /health`
  - `GET /v1/models`
  - `POST /reset_prefix_cache` (clears both `llama.cpp` KV memory and `MultiProbeBank` prefix caches)
  - `POST /v1/chat/completions` (non-streaming `response["x_monitor"]` & streaming SSE `stream_update` + `final`)
  - `POST /v1/completions` (non-streaming & streaming SSE)

Works directly behind `xmonitor.serving.guard_proxy` (`progressive` & `buffered`), OpenCode, and Pi!
"""

from __future__ import annotations

import json
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from xmonitor.monitor import parse_xmonitor_request_spec, parse_xsteer_request_spec

from .runtime import LlamaCppXMonitorRuntime


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_llamacpp_server(
    runtime: LlamaCppXMonitorRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    served_model_name: str | None = None,
) -> ThreadingHTTPServer:
    model_id = served_model_name or runtime.model_path

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _model_card(self) -> dict[str, Any]:
            card: dict[str, Any] = {
                "id": model_id,
                "object": "model",
                "owned_by": "xmonitor-llamacpp",
            }
            desc_fn = getattr(runtime, "describe_monitors", None)
            if callable(desc_fn):
                card["x_monitors"] = desc_fn()
            return card

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                self._send_json(200, {"status": "ok", "engine": "llama.cpp", "model": model_id})
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [self._model_card()],
                    },
                )
                return
            if path.startswith("/v1/models/"):
                requested = urllib.parse.unquote(path[len("/v1/models/") :]).strip("/")
                if requested in (model_id, Path(model_id).name):
                    self._send_json(200, self._model_card())
                else:
                    self._send_json(404, {"error": {"message": f"Model '{requested}' not found"}})
                return
            self._send_json(404, {"error": {"message": f"Unknown path {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"

            if path in ("/reset_prefix_cache", "/flush_cache"):
                runtime.reset_prefix_cache()
                self._send_json(200, {"status": "ok", "cache_cleared": True})
                return

            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": {"message": f"Unknown path {path}"}})
                return

            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            is_chat = path == "/v1/chat/completions"
            stream = bool(req.get("stream", False))
            raw_mt = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")
            max_tokens = int(raw_mt) if raw_mt is not None else None
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 40))
            seed = int(req.get("seed", 42))
            stop_raw = req.get("stop")
            stop = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else None)
            req_model = str(req.get("model") or model_id)
            x_monitor_opt = req.get("x_monitor")
            x_steer_opt = req.get("x_steer")
            try:
                parse_xmonitor_request_spec(x_monitor_opt)
                parse_xsteer_request_spec(x_steer_opt)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            req_id = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            gen_kwargs: dict[str, Any] = {
                "prompt": None if is_chat else str(req.get("prompt") or ""),
                "messages": req.get("messages") if is_chat else None,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": float(req.get("repetition_penalty", req.get("repeat_penalty", 1.0))),
                "frequency_penalty": float(req.get("frequency_penalty", 0.0)),
                "presence_penalty": float(req.get("presence_penalty", 0.0)),
                "seed": seed,
                "stop": stop,
                "session_id": req_id,
            }
            if x_monitor_opt is not None:
                gen_kwargs["x_monitor"] = x_monitor_opt
            if x_steer_opt is not None:
                gen_kwargs["x_steer"] = x_steer_opt
            gen = runtime.generate_stream(**gen_kwargs)

            if not stream:
                text_parts: list[str] = []
                final_info: dict[str, Any] = {}
                try:
                    for kind, payload in gen:
                        if kind == "token":
                            text_parts.append(str(payload))
                        elif kind == "final":
                            final_info = payload
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc)}})
                    return

                full_text = "".join(text_parts)
                fr = final_info.get("finish_reason", "stop")
                usage = final_info.get("usage", {})
                xm = final_info.get("x_monitor")
                if is_chat:
                    body: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": full_text},
                                "finish_reason": fr,
                            }
                        ],
                        "usage": usage,
                    }
                else:
                    body = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "text": full_text, "finish_reason": fr}],
                        "usage": usage,
                    }
                if xm is not None:
                    body["x_monitor"] = xm
                self._send_json(200, body)
                return

            # Streaming SSE (chunked / unbuffered, exact SGLang & vLLM wire format!)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            obj_type = "chat.completion.chunk" if is_chat else "text_completion"
            role_sent = False

            def _write_sse(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                for kind, payload in gen:
                    if kind == "token":
                        if is_chat:
                            delta: dict[str, Any] = {"content": str(payload)}
                            if not role_sent:
                                delta["role"] = "assistant"
                                role_sent = True
                            _write_sse(
                                {
                                    "id": req_id,
                                    "object": obj_type,
                                    "created": created,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                            )
                        else:
                            _write_sse(
                                {
                                    "id": req_id,
                                    "object": obj_type,
                                    "created": created,
                                    "model": req_model,
                                    "choices": [{"index": 0, "text": str(payload), "finish_reason": None}],
                                }
                            )
                    elif kind == "x_monitor":
                        _write_sse(
                            {
                                "id": req_id,
                                "object": obj_type,
                                "created": created,
                                "model": req_model,
                                "choices": [],
                                "x_monitor": payload,
                            }
                        )
                    elif kind == "final":
                        fr = payload.get("finish_reason", "stop")
                        _write_sse(
                            {
                                "id": req_id,
                                "object": obj_type,
                                "created": created,
                                "model": req_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {} if is_chat else None,
                                        "text": "" if not is_chat else None,
                                        "finish_reason": fr,
                                    }
                                    if not is_chat
                                    else {"index": 0, "delta": {}, "finish_reason": fr}
                                ],
                                "usage": payload.get("usage"),
                            }
                        )
                        xm = payload.get("x_monitor")
                        if xm is not None:
                            _write_sse(
                                {
                                    "id": req_id,
                                    "object": obj_type,
                                    "created": created,
                                    "model": req_model,
                                    "choices": [],
                                    "x_monitor": xm,
                                }
                            )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Client aborted mid-stream -> generator's finally block releases probe slot immediately!
                gen.close()
            finally:
                gen.close()

    return _ReusableThreadingHTTPServer((host, port), _Handler)
