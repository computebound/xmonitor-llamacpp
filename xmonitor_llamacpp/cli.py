"""`xmonitor-llamacpp` CLI — Zero-Patch `llama.cpp` Launcher & Status Tool.

Uses `llama.cpp`'s official public `cb_eval` C callback API (zero forks, zero C++ edits)
against any prebuilt `libllama.so` / `libllama.dylib` / `llama.dll`.

Commands:
  xmonitor-llamacpp status          Inspect discovered `libllama` shared library & GPU backends
  xmonitor-llamacpp serve [args...] Launch OpenAI-compatible `llama.cpp` server with `x_monitor`
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .runtime import LlamaCppConfig, LlamaCppXMonitorRuntime, discover_libllama
from .server import create_llamacpp_server


def cmd_status(args: argparse.Namespace) -> None:
    try:
        lib_p = discover_libllama(args.libllama)
    except FileNotFoundError as exc:
        print(f"libllama       : NOT FOUND ({exc})")
        raise SystemExit(1)
    lib_dir = lib_p.parent
    backends = sorted(
        p.name for p in lib_dir.glob("libggml-*") if not p.is_symlink() or p.suffix in (".so", ".dylib")
    )
    print(f"libllama       : {lib_p}")
    print(f"GGML backends  : {backends}")
    print("Hook mechanism : OFFICIAL C API (`llama_context_params.cb_eval` -> `l_out-<il>`, ZERO patches)")


def cmd_serve(args: argparse.Namespace) -> None:
    raw_ckpt = args.xmonitor_checkpoint
    ckpt_spec = ",".join(str(x) for x in raw_ckpt if x) if isinstance(raw_ckpt, (list, tuple)) else raw_ckpt
    cfg = LlamaCppConfig(
        model_path=args.model,
        checkpoint=ckpt_spec or None,
        method=args.xmonitor_method,
        layers=args.xmonitor_layers,
        stream_interval=args.xmonitor_stream_interval,
        abort_probe=args.xmonitor_abort_probe,
        libllama=args.libllama,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.ctx_size,
        n_batch=args.batch_size,
        n_threads=args.threads,
        probe_device=args.probe_device,
        enable_prefix_cache=not args.disable_prefix_cache,
    )
    rt = LlamaCppXMonitorRuntime(cfg)
    srv = create_llamacpp_server(
        rt,
        host=args.host,
        port=args.port,
        served_model_name=args.served_model_name or args.model,
    )
    print(
        f"[xmonitor-llamacpp] Serving http://{args.host}:{args.port}/v1 "
        f"(model={args.served_model_name or Path(args.model).name})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        rt.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="xmonitor-llamacpp",
        description="Zero-patch `llama.cpp` server & CLI for read-only `x_monitor` telemetry via public `cb_eval` API.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="Inspect discovered libllama library and GGML backends")
    p_st.add_argument("--libllama", default=None, help="Explicit path to libllama.so / libllama.dylib or build dir")
    p_st.set_defaults(func=cmd_status)

    p_sv = sub.add_parser("serve", help="Serve a GGUF model with live x_monitor MultiProbeBank telemetry")
    p_sv.add_argument("--model", "-m", required=True, help="Path to GGUF model file")
    p_sv.add_argument("--served-model-name", default=None, help="Optional model ID advertised on /v1/models")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8080)
    p_sv.add_argument("--libllama", default=None, help="Path to libllama.so / libllama.dylib (or auto-discover)")
    p_sv.add_argument("--n-gpu-layers", "-ngl", type=int, default=-1, help="Layers to offload to GPU (-1 = all)")
    p_sv.add_argument("--ctx-size", "-c", type=int, default=4096, help="Context window length")
    p_sv.add_argument("--batch-size", "-b", type=int, default=512, help="Prefill batch size")
    p_sv.add_argument("--threads", "-t", type=int, default=0, help="CPU threads (0 = llama.cpp default)")
    p_sv.add_argument("--probe-device", default="auto", help="Device for MultiProbeBank ('auto', 'cuda:0', 'cpu')")
    p_sv.add_argument("--disable-prefix-cache", action="store_true", help="Disable KV prefix caching across requests")
    # Exact CLI flag parity with xmonitor-sglang & xmonitor-vllm:
    p_sv.add_argument("--enable-xmonitor", action="store_true", default=True)
    p_sv.add_argument(
        "--xmonitor-checkpoint",
        "--xmonitor",
        dest="xmonitor_checkpoint",
        action="append",
        default=None,
        help="Monitor checkpoint (.pt) or module:Class[@weights.pt]. Repeat flag or comma-separate for multiple independent monitors.",
    )
    p_sv.add_argument("--xmonitor-method", default="auto")
    p_sv.add_argument("--xmonitor-layers", default=None, help="Comma-separated layer indices to tap")
    p_sv.add_argument("--xmonitor-stream-interval", type=int, default=0, help="Emit SSE stream_update every N decode tokens")
    p_sv.add_argument("--xmonitor-abort-probe", default=None, help="Optional probe name setting abort_triggered")
    p_sv.set_defaults(func=cmd_serve)

    return ap


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
