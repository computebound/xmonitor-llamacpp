"""Production `llama.cpp` Runtime for Read-Only `x_monitor` Telemetry.

Uses `llama.cpp`'s **official, public C API** (`struct llama_context_params.cb_eval`)
to tap post-layer residual activations (`l_out-<il>`) with ZERO C++ forks, ZERO patches,
and ZERO recompilation of `llama.cpp` — working against any prebuilt `libllama.so`
(CUDA/ROCm/Vulkan/CPU), `libllama.dylib` (Apple Silicon Metal), or `llama.dll`.

Provides full parity with `SGLangXMonitorRuntime` and `VLLMXMonitorRuntime`:
  - Loads any `xmonitor_v2_multi_probe_bank` `.pt` pack trained by `xmonitor_train`
    (all 4 probe families: `dom`, `linear`, `anchor_relative`, `exp_decay_attn`),
    plus legacy v0.1 linear/DoM checkpoints and telemetry-only mode.
  - KV prefix caching across requests with exact prefix-cache invariance via
    `MultiProbeBank`'s two-tier CPU float32 LRU prefix-anchor & prompt-state cache,
    flushed cleanly on `reset_prefix_cache()`.
  - Live mid-generation `stream_update` SSE snapshots every `N` decode tokens +
    `final` payload matching SGLang and vLLM byte-for-byte.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, Sequence

import numpy as np
import torch

from xmonitor.monitor import (
    describe_monitor,
    extract_steering_vectors,
    filter_xmonitor_payload,
    load_monitor,
    parse_xmonitor_request_spec,
    parse_xsteer_request_spec,
)
from xmonitor.streaming_bank import MultiProbeBank, convert_legacy_checkpoint_to_bank

logger = logging.getLogger(__name__)

# GGML tensor type codes (stable public enum in ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30


# ---------------------------------------------------------------------------
# Public `llama.cpp` C structs (matching modern llama.cpp b5000-b8000+ include/llama.h)
# ---------------------------------------------------------------------------
_CB_EVAL_TYPE = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p)
_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_float, ctypes.c_void_p)
_ABORT_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)


class _LlamaModelParamsV1(ctypes.Structure):
    """`llama.cpp` 0.0.x (b5000–b8000) `struct llama_model_params`."""
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.POINTER(ctypes.c_float)),
        ("progress_callback", _PROGRESS_CB_TYPE),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("use_mmap", ctypes.c_bool),
        ("use_direct_io", ctypes.c_bool),
        ("use_mlock", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
    ]


class _LlamaModelParamsV2(ctypes.Structure):
    """`llama.cpp` 1.1+ (`qwen35` / MTP era) `struct llama_model_params`."""
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.POINTER(ctypes.c_float)),
        ("progress_callback", _PROGRESS_CB_TYPE),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class _LlamaContextParamsV1(ctypes.Structure):
    """`llama.cpp` 0.0.x `struct llama_context_params`."""
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("defrag_thold", ctypes.c_float),
        ("cb_eval", _CB_EVAL_TYPE),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("abort_callback", _ABORT_CB_TYPE),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
    ]


class _LlamaContextParamsV2(ctypes.Structure):
    """`llama.cpp` 1.1+ (`qwen35` / MTP era) `struct llama_context_params`."""
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", _CB_EVAL_TYPE),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", _ABORT_CB_TYPE),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class _LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class _LlamaChatMessage(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p),
    ]


class _LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [("no_perf", ctypes.c_bool)]


def discover_libllama(explicit_path: str | Path | None = None) -> Path:
    """Locate `libllama.so` / `libllama.dylib` / `llama.dll` across standard locations."""
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_dir():
            for nm in ("libllama.so", "libllama.dylib", "llama.dll"):
                if (p / nm).exists():
                    return p / nm
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified libllama path does not exist: {explicit_path}")

    for env_k in ("XMONITOR_LIBLLAMA", "LLAMA_CPP_LIB"):
        val = os.environ.get(env_k)
        if val:
            p = Path(val).expanduser().resolve()
            if p.exists():
                return p

    # Check llama-cpp-python bundled library if installed
    spec = importlib.util.find_spec("llama_cpp")
    if spec is not None and spec.origin:
        base = Path(spec.origin).resolve().parent / "lib"
        for nm in ("libllama.so", "libllama.dylib", "llama.dll"):
            if (base / nm).exists():
                return base / nm

    # Check sibling of `llama-server` or `llama-cli` on PATH
    for exe in ("llama-server", "llama-cli"):
        found = shutil.which(exe)
        if found:
            exe_dir = Path(found).resolve().parent
            for cand_dir in (exe_dir, exe_dir.parent / "lib"):
                for nm in ("libllama.so", "libllama.dylib", "llama.dll"):
                    if (cand_dir / nm).exists():
                        return cand_dir / nm

    # Check standard system / Homebrew directories
    for cand_dir in (
        Path("/opt/homebrew/lib"),
        Path("/usr/local/lib"),
        Path("/usr/lib"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
    ):
        for nm in ("libllama.so", "libllama.dylib"):
            if (cand_dir / nm).exists():
                return cand_dir / nm

    raise FileNotFoundError(
        "Could not find `libllama.so` / `libllama.dylib`. Pass `--libllama /path/to/libllama.so` "
        "or set `XMONITOR_LIBLLAMA=/path/to/libllama.so`."
    )


def decode_ggml_tensor_bytes(raw_bytes: bytes, ggml_type: int, n_rows: int, n_cols: int) -> np.ndarray:
    """Decode raw bytes copied via `ggml_backend_tensor_get` into float32 `[n_rows, n_cols]`."""
    if ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
        return arr.reshape(n_rows, n_cols).copy()
    if ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
        return arr.reshape(n_rows, n_cols)
    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).astype(np.uint32) << 16
        arr = u16.view(np.float32)
        return arr.reshape(n_rows, n_cols).copy()
    raise ValueError(f"Unsupported GGML activation dtype code: {ggml_type}")


def encode_ggml_tensor_bytes(arr_f32: np.ndarray, ggml_type: int) -> bytes:
    """Encode float32 `[n_rows, n_cols]` back to raw GGML bytes for `ggml_backend_tensor_set`."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if ggml_type == GGML_TYPE_F32:
        return a.tobytes()
    if ggml_type == GGML_TYPE_F16:
        return np.ascontiguousarray(a, dtype=np.float16).tobytes()
    if ggml_type == GGML_TYPE_BF16:
        u32 = a.view(np.uint32)
        u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
        return np.ascontiguousarray(u16).tobytes()
    raise ValueError(f"Unsupported GGML activation dtype code: {ggml_type}")


def common_prefix_len(a: Sequence[int], b: Sequence[int], *, max_len: int | None = None) -> int:
    limit = min(len(a), len(b))
    if max_len is not None:
        limit = min(limit, max_len)
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class LlamaCppLibrary:
    """Thin `ctypes` binding over vanilla `libllama` + `libggml` + `libggml-base`."""

    def __init__(self, libllama_path: Path) -> None:
        self.libllama_path = Path(libllama_path).resolve()
        self.lib_dir = self.libllama_path.parent
        ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")

        # Load companion GGML shared libraries with RTLD_GLOBAL so dynamic backends (CUDA/Metal/CPU) resolve cleanly
        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
        self._ggml_base = None
        self._ggml = None
        for attr, stem in (("_ggml_base", "libggml-base"), ("_ggml", "libggml")):
            cand = self.lib_dir / f"{stem}{ext}"
            if cand.exists():
                setattr(self, attr, ctypes.CDLL(str(cand), mode=mode))

        self.lib = ctypes.CDLL(str(self.libllama_path), mode=mode)
        self.ggml_base = self._ggml_base or self.lib
        self.ggml = self._ggml or self.lib
        self._bind_signatures()

        # Load dynamic GGML backends (libggml-cuda.so, libggml-metal.dylib, libggml-cpu.so)
        if hasattr(self.ggml, "ggml_backend_load_all_from_path"):
            self.ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
            self.ggml.ggml_backend_load_all_from_path.restype = None
            self.ggml.ggml_backend_load_all_from_path(str(self.lib_dir).encode("utf-8"))
        elif hasattr(self.ggml, "ggml_backend_load_all"):
            self.ggml.ggml_backend_load_all.argtypes = []
            self.ggml.ggml_backend_load_all.restype = None
            self.ggml.ggml_backend_load_all()

        self.lib.llama_backend_init()

    def _bind_signatures(self) -> None:
        L = self.lib
        G = self.ggml_base

        # Auto-detect llama.cpp 1.1+ ABI (added load_mode, lazy_mode, n_rs_seq, ctx_type, moe_cache_size, ctx_other)
        self.abi_version = 2 if hasattr(L, "llama_model_n_layer_nextn") else 1
        model_params_cls = _LlamaModelParamsV2 if self.abi_version >= 2 else _LlamaModelParamsV1
        ctx_params_cls = _LlamaContextParamsV2 if self.abi_version >= 2 else _LlamaContextParamsV1

        L.llama_backend_init.argtypes = []
        L.llama_backend_init.restype = None

        L.llama_model_default_params.argtypes = []
        L.llama_model_default_params.restype = model_params_cls

        L.llama_context_default_params.argtypes = []
        L.llama_context_default_params.restype = ctx_params_cls

        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p, model_params_cls]
        L.llama_model_load_from_file.restype = ctypes.c_void_p

        L.llama_model_free.argtypes = [ctypes.c_void_p]
        L.llama_model_free.restype = None

        L.llama_init_from_model.argtypes = [ctypes.c_void_p, ctx_params_cls]
        L.llama_init_from_model.restype = ctypes.c_void_p

        L.llama_free.argtypes = [ctypes.c_void_p]
        L.llama_free.restype = None

        L.llama_model_n_layer.argtypes = [ctypes.c_void_p]
        L.llama_model_n_layer.restype = ctypes.c_int32

        L.llama_model_n_embd.argtypes = [ctypes.c_void_p]
        L.llama_model_n_embd.restype = ctypes.c_int32

        L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        L.llama_model_get_vocab.restype = ctypes.c_void_p

        L.llama_vocab_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.llama_vocab_is_eog.restype = ctypes.c_bool

        if hasattr(L, "llama_vocab_n_tokens"):
            L.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
            L.llama_vocab_n_tokens.restype = ctypes.c_int32
        elif hasattr(L, "llama_n_vocab"):
            L.llama_n_vocab.argtypes = [ctypes.c_void_p]
            L.llama_n_vocab.restype = ctypes.c_int32

        if hasattr(L, "llama_get_logits_ith"):
            L.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)

        L.llama_model_chat_template.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.llama_model_chat_template.restype = ctypes.c_char_p

        L.llama_chat_apply_template.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_LlamaChatMessage),
            ctypes.c_size_t,
            ctypes.c_bool,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        L.llama_chat_apply_template.restype = ctypes.c_int32

        L.llama_tokenize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_bool,
            ctypes.c_bool,
        ]
        L.llama_tokenize.restype = ctypes.c_int32

        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_bool,
        ]
        L.llama_token_to_piece.restype = ctypes.c_int32

        L.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.llama_batch_init.restype = _LlamaBatch

        L.llama_batch_free.argtypes = [_LlamaBatch]
        L.llama_batch_free.restype = None

        L.llama_decode.argtypes = [ctypes.c_void_p, _LlamaBatch]
        L.llama_decode.restype = ctypes.c_int32

        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_get_memory.restype = ctypes.c_void_p

        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_memory_clear.restype = None

        L.llama_memory_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.llama_memory_seq_rm.restype = ctypes.c_bool

        L.llama_sampler_chain_default_params.argtypes = []
        L.llama_sampler_chain_default_params.restype = _LlamaSamplerChainParams

        L.llama_sampler_chain_init.argtypes = [_LlamaSamplerChainParams]
        L.llama_sampler_chain_init.restype = ctypes.c_void_p

        L.llama_sampler_chain_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.llama_sampler_chain_add.restype = None

        L.llama_sampler_init_greedy.argtypes = []
        L.llama_sampler_init_greedy.restype = ctypes.c_void_p

        L.llama_sampler_init_top_k.argtypes = [ctypes.c_int32]
        L.llama_sampler_init_top_k.restype = ctypes.c_void_p

        L.llama_sampler_init_top_p.argtypes = [ctypes.c_float, ctypes.c_size_t]
        L.llama_sampler_init_top_p.restype = ctypes.c_void_p

        L.llama_sampler_init_temp.argtypes = [ctypes.c_float]
        L.llama_sampler_init_temp.restype = ctypes.c_void_p

        L.llama_sampler_init_dist.argtypes = [ctypes.c_uint32]
        L.llama_sampler_init_dist.restype = ctypes.c_void_p

        if hasattr(L, "llama_sampler_init_penalties"):
            L.llama_sampler_init_penalties.argtypes = [
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
            ]
            L.llama_sampler_init_penalties.restype = ctypes.c_void_p

        L.llama_sampler_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        L.llama_sampler_sample.restype = ctypes.c_int32

        L.llama_sampler_free.argtypes = [ctypes.c_void_p]
        L.llama_sampler_free.restype = None

        # GGML tensor inspection & device->host copy (no struct ggml_tensor layout assumptions!)
        G.ggml_get_name.argtypes = [ctypes.c_void_p]
        G.ggml_get_name.restype = ctypes.c_char_p

        G.ggml_nbytes.argtypes = [ctypes.c_void_p]
        G.ggml_nbytes.restype = ctypes.c_size_t

        G.ggml_nelements.argtypes = [ctypes.c_void_p]
        G.ggml_nelements.restype = ctypes.c_int64

        G.ggml_nrows.argtypes = [ctypes.c_void_p]
        G.ggml_nrows.restype = ctypes.c_int64

        G.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        G.ggml_backend_tensor_get.restype = None

        if hasattr(G, "ggml_backend_tensor_set"):
            G.ggml_backend_tensor_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            G.ggml_backend_tensor_set.restype = None


@dataclass
class LlamaCppConfig:
    model_path: str
    checkpoint: str | None = None
    method: str = "auto"
    layers: str | None = None
    stream_interval: int = 0
    abort_probe: str | None = None
    libllama: str | None = None
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    n_batch: int = 512
    n_threads: int = 0
    probe_device: str = "auto"
    enable_prefix_cache: bool = True


class LlamaCppXMonitorRuntime:
    """Zero-patch `llama.cpp` runtime driving `MultiProbeBank` from official `cb_eval` callbacks."""

    def __init__(self, cfg: LlamaCppConfig) -> None:
        self.cfg = cfg
        self.model_path = str(cfg.model_path)
        self.stream_interval = max(0, int(cfg.stream_interval))
        self.enable_prefix_cache = bool(cfg.enable_prefix_cache)
        self._lock = threading.Lock()

        # 1. Load libllama & GGUF model
        self.lib_path = discover_libllama(cfg.libllama)
        self.api = LlamaCppLibrary(self.lib_path)

        mparams = self.api.lib.llama_model_default_params()
        mparams.n_gpu_layers = int(cfg.n_gpu_layers)
        self.model = self.api.lib.llama_model_load_from_file(self.model_path.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"llama_model_load_from_file failed for {self.model_path}")

        self.vocab = self.api.lib.llama_model_get_vocab(self.model)
        self.n_layers = int(self.api.lib.llama_model_n_layer(self.model))
        self.d_model = int(self.api.lib.llama_model_n_embd(self.model))
        if hasattr(self.api.lib, "llama_vocab_n_tokens"):
            self.n_vocab = int(self.api.lib.llama_vocab_n_tokens(self.vocab))
        elif hasattr(self.api.lib, "llama_n_vocab"):
            self.n_vocab = int(self.api.lib.llama_n_vocab(self.vocab))
        else:
            self.n_vocab = 0

        # 2. Load MultiProbeBank (exact same `.pt` contract as SGLang & vLLM!)
        if cfg.probe_device == "auto":
            self.probe_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.probe_device = torch.device(cfg.probe_device)

        self.multi_probe_bank: MultiProbeBank | None = None
        tapped_layers: list[int] | None = (
            [int(x.strip()) for x in str(cfg.layers).split(",") if x.strip()] if cfg.layers else None
        )
        if cfg.checkpoint:
            self.multi_probe_bank, ckpt_layers, _ = load_monitor(
                cfg.checkpoint,
                device=self.probe_device,
                method=cfg.method,
                abort_probe=cfg.abort_probe,
            )
            tapped_layers = ckpt_layers or tapped_layers

        if not tapped_layers:
            fracs = (0.25, 0.50, 0.625, 0.75, 0.985)
            tapped_layers = sorted(
                {min(self.n_layers - 1, max(0, int(round(f * self.n_layers)) - 1)) if f < 0.98 else self.n_layers - 1 for f in fracs}
            )
        self.tapped_layers = sorted({int(i) for i in tapped_layers if 0 <= int(i) < self.n_layers})
        if not self.tapped_layers:
            raise ValueError(f"No valid tapped layers in {tapped_layers} for model with {self.n_layers} layers")

        # Lookup table: GGML tensor name bytes -> (tap index 0..L-1, layer_idx)
        self._tap_name_to_idx: dict[bytes, int] = {
            f"l_out-{layer_idx}".encode("ascii"): tap_i
            for tap_i, layer_idx in enumerate(self.tapped_layers)
        }
        self._tap_name_to_layer: dict[bytes, int] = {
            f"l_out-{layer_idx}".encode("ascii"): layer_idx
            for layer_idx in self.tapped_layers
        }
        self._step_captures: list[np.ndarray | None] = [None] * len(self.tapped_layers)
        self._capture_active: bool = False
        self._scratch_bytes = bytearray()

        # Steering vectors extracted from loaded monitors: {monitor_name: {layer_idx: unit_vec_f32}}
        self._steering_bank: dict[str, dict[int, np.ndarray]] = extract_steering_vectors(self.multi_probe_bank)
        for _mname, per_l in self._steering_bank.items():
            for l_id in per_l:
                key_b = f"l_out-{int(l_id)}".encode("ascii")
                self._tap_name_to_layer.setdefault(key_b, int(l_id))
        self._active_steer_deltas: dict[int, np.ndarray] = {}
        self._has_tensor_set: bool = hasattr(self.api.ggml_base, "ggml_backend_tensor_set")
        self._has_logits_ith: bool = hasattr(self.api.lib, "llama_get_logits_ith") and self.n_vocab > 0

        # 3. Create llama_context with official `cb_eval` hook!
        self._cb_eval_ref = _CB_EVAL_TYPE(self._on_ggml_eval)
        cparams = self.api.lib.llama_context_default_params()
        cparams.n_ctx = int(cfg.n_ctx)
        cparams.n_batch = int(cfg.n_batch)
        cparams.n_ubatch = int(cfg.n_batch)
        cparams.n_seq_max = 1
        if cfg.n_threads > 0:
            cparams.n_threads = int(cfg.n_threads)
            cparams.n_threads_batch = int(cfg.n_threads)
        cparams.cb_eval = self._cb_eval_ref
        cparams.cb_eval_user_data = None
        cparams.no_perf = True

        self.ctx = self.api.lib.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("llama_init_from_model failed")

        self.n_batch = int(cfg.n_batch)
        self.n_ctx = int(cfg.n_ctx)
        self._kv_cached_tokens: list[int] = []
        self._next_slot_id: int = 1

        msg = (
            f"[xmonitor.llamacpp] Initialized runtime: lib={self.lib_path.name} "
            f"layers={self.tapped_layers}/{self.n_layers} d_model={self.d_model} "
            f"n_ctx={self.n_ctx} n_gpu_layers={cfg.n_gpu_layers} "
            f"probes={self.multi_probe_bank.total_probes if self.multi_probe_bank is not None else 0} "
            f"probe_device={self.probe_device} stream_interval={self.stream_interval}"
        )
        logger.info(msg)
        print(msg, flush=True)

    def describe_monitors(self) -> dict[str, Any]:
        """Return model-scoped monitor metadata for `GET /v1/models`."""
        desc = describe_monitor(self.multi_probe_bank, tapped_layers=self.tapped_layers)
        desc["steerable_monitors"] = sorted(self._steering_bank.keys()) if self._has_tensor_set else []
        return desc

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.api.lib.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.api.lib.llama_model_free(self.model)
            self.model = None

    def _on_ggml_eval(self, tensor_ptr: int, ask: bool, _user_data: int) -> bool:
        """Official `ggml_backend_sched_eval_callback` invoked by `llama.cpp` during graph compute."""
        steer_on = bool(self._active_steer_deltas) and self._has_tensor_set
        if (not self._capture_active and not steer_on) or not tensor_ptr:
            return False
        name_b = self.api.ggml_base.ggml_get_name(tensor_ptr)
        if not name_b:
            return False
        tap_idx = self._tap_name_to_idx.get(name_b) if self._capture_active else None
        layer_id = self._tap_name_to_layer.get(name_b) if steer_on else None
        steer_delta = self._active_steer_deltas.get(layer_id) if layer_id is not None else None
        if tap_idx is None and steer_delta is None:
            return False
        if ask:
            # Tell GGML scheduler we want the post-compute callback ONLY for tapped/steered layers!
            return True

        nbytes = int(self.api.ggml_base.ggml_nbytes(tensor_ptr))
        nrows = int(self.api.ggml_base.ggml_nrows(tensor_ptr))
        nelem = int(self.api.ggml_base.ggml_nelements(tensor_ptr))
        if nbytes <= 0 or nrows <= 0 or nelem <= 0:
            return True
        ncols = nelem // nrows
        ggml_type = int(ctypes.c_int32.from_address(tensor_ptr).value)

        buf = (ctypes.c_uint8 * nbytes)()
        self.api.ggml_base.ggml_backend_tensor_get(tensor_ptr, buf, 0, nbytes)
        arr = decode_ggml_tensor_bytes(bytes(buf), ggml_type, nrows, ncols)
        if steer_delta is not None and steer_delta.shape[0] == ncols:
            arr = arr + steer_delta[None, :]
            out_bytes = encode_ggml_tensor_bytes(arr, ggml_type)
            self.api.ggml_base.ggml_backend_tensor_set(tensor_ptr, out_bytes, 0, len(out_bytes))
        if tap_idx is not None:
            self._step_captures[tap_idx] = arr
        return True

    def _compute_logit_feats_for_token(self, token_id: int) -> torch.Tensor | None:
        """Compute 4 free decode-time logit uncertainty stats `[logprob, entropy, top1-top2 margin, prob]`."""
        if not self._has_logits_ith or token_id < 0 or token_id >= self.n_vocab:
            return None
        ptr = self.api.lib.llama_get_logits_ith(self.ctx, -1)
        if not ptr:
            return None
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).astype(np.float32, copy=False)
        m = float(np.max(logits))
        shifted = logits - m
        ex = np.exp(shifted)
        sum_ex = float(np.sum(ex))
        lse = m + float(np.log(max(sum_ex, 1e-30)))
        tok_lp = float(logits[token_id]) - lse
        tok_p = float(np.exp(max(-40.0, tok_lp)))
        probs = ex / max(sum_ex, 1e-30)
        # Entropy H(p) = log(sum_ex) - sum(p * shifted)
        ent = float(np.log(max(sum_ex, 1e-30)) - float(np.dot(probs, shifted)))
        # Top-2 logit margin in O(V) via argpartition
        top2 = np.partition(logits, -2)[-2:]
        margin = float(abs(top2[1] - top2[0]))
        return torch.tensor([[tok_lp, ent, margin, tok_p]], dtype=torch.float32, device=self.probe_device)

    def _collect_step_tensor(self, expected_tokens: int) -> torch.Tensor | None:
        """Stack captured `[T, L, d]` from the just-completed `llama_decode` step."""
        if any(arr is None for arr in self._step_captures):
            return None
        arrs = []
        for a in self._step_captures:
            assert a is not None
            if a.shape[0] >= expected_tokens:
                arrs.append(a[:expected_tokens])
            elif a.shape[0] == 1 and expected_tokens > 1:
                arrs.append(np.repeat(a, expected_tokens, axis=0))
            else:
                pad = np.repeat(a[-1:], expected_tokens - a.shape[0], axis=0)
                arrs.append(np.concatenate([a, pad], axis=0))
        stacked_np = np.stack(arrs, axis=1)  # [T, L, d]
        for i in range(len(self._step_captures)):
            self._step_captures[i] = None
        return torch.from_numpy(stacked_np).to(device=self.probe_device, dtype=torch.float32)

    def apply_chat_template(self, messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
        tmpl = self.api.lib.llama_model_chat_template(self.model, None)
        c_msgs = (_LlamaChatMessage * len(messages))()
        keepalive: list[bytes] = []
        for i, m in enumerate(messages):
            rb = str(m.get("role", "user")).encode("utf-8")
            cb = str(m.get("content") or "").encode("utf-8")
            keepalive.extend([rb, cb])
            c_msgs[i].role = rb
            c_msgs[i].content = cb

        buf_sz = max(4096, sum(len(b) for b in keepalive) * 2 + 1024)
        buf = ctypes.create_string_buffer(buf_sz)
        n = self.api.lib.llama_chat_apply_template(tmpl, c_msgs, len(messages), add_generation_prompt, buf, buf_sz)
        if n > buf_sz:
            buf = ctypes.create_string_buffer(n + 16)
            n = self.api.lib.llama_chat_apply_template(tmpl, c_msgs, len(messages), add_generation_prompt, buf, n + 16)
        if n < 0:
            # Fallback to simple ChatML if GGUF lacks a template
            parts = []
            for m in messages:
                parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)
        return buf.raw[:n].decode("utf-8", errors="replace")

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        cap = len(raw) + 32
        toks = (ctypes.c_int32 * cap)()
        n = self.api.lib.llama_tokenize(self.vocab, raw, len(raw), toks, cap, add_special, parse_special)
        if n < 0:
            cap = -n + 4
            toks = (ctypes.c_int32 * cap)()
            n = self.api.lib.llama_tokenize(self.vocab, raw, len(raw), toks, cap, add_special, parse_special)
        return [int(toks[i]) for i in range(max(0, n))]

    def token_to_bytes(self, tok_id: int) -> bytes:
        buf = ctypes.create_string_buffer(128)
        n = self.api.lib.llama_token_to_piece(self.vocab, int(tok_id), buf, 128, 0, False)
        if n < 0:
            need = -n + 4
            buf = ctypes.create_string_buffer(need)
            n = self.api.lib.llama_token_to_piece(self.vocab, int(tok_id), buf, need, 0, False)
        return bytes(buf.raw[: max(0, n)])

    def _decode_chunk(
        self,
        tokens: Sequence[int],
        start_pos: int,
        need_last_logits: bool,
        *,
        capture: bool = True,
    ) -> torch.Tensor | None:
        k = len(tokens)
        # When the final layer (`n_layers - 1`) is tapped, llama.cpp only runs its FFN for tokens
        # marked `batch.logits[i] = 1` (`inp_out_ids` optimization). Marking all tokens in prefill
        # ensures exact per-token last-layer hidden states while `llama_sampler_sample(..., -1)`
        # still samples cleanly from the final token.
        need_all_logits = capture and k > 1 and ((self.n_layers - 1) in self.tapped_layers)
        batch = self.api.lib.llama_batch_init(k, 0, 1)
        try:
            batch.n_tokens = k
            for i, tid in enumerate(tokens):
                batch.token[i] = int(tid)
                batch.pos[i] = int(start_pos + i)
                batch.n_seq_id[i] = 1
                batch.seq_id[i][0] = 0
                batch.logits[i] = 1 if (need_all_logits or (need_last_logits and i == k - 1)) else 0

            if capture:
                for j in range(len(self._step_captures)):
                    self._step_captures[j] = None
                self._capture_active = True
            try:
                rc = self.api.lib.llama_decode(self.ctx, batch)
            finally:
                self._capture_active = False
            if rc != 0:
                raise RuntimeError(f"llama_decode returned error code {rc}")
            return self._collect_step_tensor(k) if capture else None
        finally:
            self.api.lib.llama_batch_free(batch)

    def _build_sampler(
        self,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> ctypes.c_void_p:
        sparams = self.api.lib.llama_sampler_chain_default_params()
        sparams.no_perf = True
        chain = self.api.lib.llama_sampler_chain_init(sparams)
        if (
            hasattr(self.api.lib, "llama_sampler_init_penalties")
            and (abs(float(repetition_penalty) - 1.0) > 1e-4 or abs(float(frequency_penalty)) > 1e-4 or abs(float(presence_penalty)) > 1e-4)
        ):
            self.api.lib.llama_sampler_chain_add(
                chain,
                self.api.lib.llama_sampler_init_penalties(
                    128,
                    float(repetition_penalty),
                    float(frequency_penalty),
                    float(presence_penalty),
                ),
            )
        if temperature <= 0.0:
            self.api.lib.llama_sampler_chain_add(chain, self.api.lib.llama_sampler_init_greedy())
        else:
            if top_k > 0:
                self.api.lib.llama_sampler_chain_add(chain, self.api.lib.llama_sampler_init_top_k(int(top_k)))
            if 0.0 < top_p < 1.0:
                self.api.lib.llama_sampler_chain_add(chain, self.api.lib.llama_sampler_init_top_p(float(top_p), 1))
            self.api.lib.llama_sampler_chain_add(chain, self.api.lib.llama_sampler_init_temp(float(temperature)))
            self.api.lib.llama_sampler_chain_add(chain, self.api.lib.llama_sampler_init_dist(int(seed) & 0xFFFFFFFF))
        return chain

    def reset_prefix_cache(self) -> None:
        """Clear BOTH `llama.cpp` KV memory and `MultiProbeBank` prefix-anchor/prompt-state caches."""
        with self._lock:
            mem = self.api.lib.llama_get_memory(self.ctx)
            if mem:
                self.api.lib.llama_memory_clear(mem, True)
            self._kv_cached_tokens.clear()
            if self.multi_probe_bank is not None:
                self.multi_probe_bank.clear_prefix_caches()

    def generate_stream(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 40,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        seed: int = 42,
        stop: list[str] | None = None,
        session_id: str | None = None,
        x_monitor: Any = None,
        x_steer: Any = None,
    ) -> Generator[tuple[str, Any], None, None]:
        """Stream `(event_kind, payload)` tuples for one request:
          - `("token", text_delta)`
          - `("x_monitor", stream_update_dict)` every `stream_interval` decode tokens
          - `("final", {"finish_reason": ..., "x_monitor": ..., "usage": ...})`
        """
        xm_spec = parse_xmonitor_request_spec(x_monitor)
        xm_enabled = bool(xm_spec["enabled"])
        xs_spec = parse_xsteer_request_spec(x_steer)
        known_monitors = [m["name"] for m in self.describe_monitors().get("monitors", [])]

        with self._lock:
            # Compose active per-layer steering deltas for this request
            active_deltas: dict[int, np.ndarray] = {}
            for mname, alpha in xs_spec.items():
                per_l = self._steering_bank.get(mname)
                if not per_l:
                    continue
                for l_id, uvec in per_l.items():
                    if l_id in active_deltas:
                        active_deltas[l_id] = active_deltas[l_id] + float(alpha) * uvec
                    else:
                        active_deltas[l_id] = (float(alpha) * uvec).astype(np.float32)
            self._active_steer_deltas = active_deltas
            steer_active = bool(active_deltas)

            sid_str = session_id or f"llamacpp-{int(time.time() * 1000)}"
            slot_id = self._next_slot_id
            self._next_slot_id += 1
            if xm_enabled and xm_spec["monitors"] is not None and self.multi_probe_bank is not None:
                setter = getattr(self.multi_probe_bank, "set_slot_monitors", None)
                if callable(setter):
                    setter(slot_id, xm_spec["monitors"])

            prompt_text = (
                self.apply_chat_template(messages, add_generation_prompt=True)
                if messages is not None
                else str(prompt or "")
            )
            prompt_tokens = self.tokenize(prompt_text, add_special=True, parse_special=True)
            if not prompt_tokens:
                raise ValueError("Empty prompt after tokenization")
            if len(prompt_tokens) >= self.n_ctx:
                raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds n_ctx={self.n_ctx}")

            # 1. KV Prefix Cache reuse (bypassed whenever x_steer is active so steered KV never mixes!)
            mem = self.api.lib.llama_get_memory(self.ctx)
            if self.enable_prefix_cache and not steer_active and self._kv_cached_tokens:
                lcp = common_prefix_len(
                    self._kv_cached_tokens, prompt_tokens, max_len=max(0, len(prompt_tokens) - 1)
                )
                if lcp == 0:
                    self.api.lib.llama_memory_clear(mem, True)
                    self._kv_cached_tokens.clear()
                else:
                    ok_rm = self.api.lib.llama_memory_seq_rm(mem, 0, lcp, -1)
                    if not ok_rm:
                        self.api.lib.llama_memory_clear(mem, True)
                        self._kv_cached_tokens.clear()
                        lcp = 0
                    else:
                        self._kv_cached_tokens = self._kv_cached_tokens[:lcp]
            else:
                self.api.lib.llama_memory_clear(mem, True)
                self._kv_cached_tokens.clear()
                lcp = 0

            sampler = self._build_sampler(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
            )
            n_prompt = len(prompt_tokens)
            n_generated = 0
            decode_steps = 0
            finish_reason = "length"
            stop_seqs = [s for s in (stop or []) if s]
            utf8_buf = bytearray()
            full_text = ""

            try:
                # 2. Prefill prompt suffix [lcp : n_prompt] in `n_batch` chunks
                pos = lcp
                while pos < n_prompt:
                    end = min(n_prompt, pos + self.n_batch)
                    chunk = prompt_tokens[pos:end]
                    stacked = self._decode_chunk(
                        chunk,
                        start_pos=pos,
                        need_last_logits=(end == n_prompt),
                        capture=xm_enabled,
                    )
                    if xm_enabled and self.multi_probe_bank is not None and stacked is not None:
                        self.multi_probe_bank.on_prefill_step(
                            [slot_id],
                            [len(chunk)],
                            stacked,
                            prefix_lens=[pos],
                            origin_input_ids_list=[prompt_tokens],
                        )
                    self._kv_cached_tokens.extend(chunk)
                    pos = end

                # 3. Autoregressive decode loop (mirrors SGLang & vLLM semantics:
                #    sample token_0 from prefill logits, feed token_0 into next step -> decode activation, etc.)
                cur_pos = n_prompt
                avail = max(1, self.n_ctx - n_prompt - 1)
                max_gen = avail if max_tokens is None else min(int(max_tokens), avail)
                next_tok = int(self.api.lib.llama_sampler_sample(sampler, self.ctx, -1))
                cur_logit_feats = self._compute_logit_feats_for_token(next_tok) if xm_enabled else None

                while n_generated < max_gen:
                    if self.api.lib.llama_vocab_is_eog(self.vocab, next_tok):
                        finish_reason = "stop"
                        break

                    n_generated += 1
                    piece_bytes = self.token_to_bytes(next_tok)
                    utf8_buf.extend(piece_bytes)
                    # Emit valid UTF-8 prefix cleanly (hold incomplete multi-byte trailing bytes)
                    try:
                        delta_txt = utf8_buf.decode("utf-8")
                        utf8_buf.clear()
                    except UnicodeDecodeError as e:
                        delta_txt = utf8_buf[: e.start].decode("utf-8", errors="ignore")
                        del utf8_buf[: e.start]

                    if delta_txt:
                        full_text += delta_txt
                        hit_stop = False
                        for st in stop_seqs:
                            if st in full_text:
                                hit_stop = True
                                break
                        yield ("token", delta_txt)
                        if hit_stop:
                            finish_reason = "stop"
                            break

                    if n_generated >= max_gen:
                        finish_reason = "length"
                        break

                    # Feed generated token into llama_decode -> captures exact decode hidden states!
                    stacked_d = self._decode_chunk(
                        [next_tok],
                        start_pos=cur_pos,
                        need_last_logits=True,
                        capture=xm_enabled,
                    )
                    self._kv_cached_tokens.append(next_tok)
                    cur_pos += 1
                    decode_steps += 1

                    if xm_enabled and self.multi_probe_bank is not None and stacked_d is not None:
                        try:
                            self.multi_probe_bank.on_decode_step([slot_id], stacked_d, logit_feats=cur_logit_feats)
                        except TypeError:
                            self.multi_probe_bank.on_decode_step([slot_id], stacked_d)
                        if self.stream_interval > 0 and (decode_steps % self.stream_interval) == 0:
                            snap = self.multi_probe_bank.build_payload(
                                slot_id=slot_id,
                                session_id=sid_str,
                                event_type="stream_update",
                                release=False,
                                cuda_graph_captured=False,
                            )
                            snap_f = filter_xmonitor_payload(snap, xm_spec, known_monitors=known_monitors)
                            if snap_f is not None:
                                yield ("x_monitor", snap_f)

                    next_tok = int(self.api.lib.llama_sampler_sample(sampler, self.ctx, -1))
                    cur_logit_feats = self._compute_logit_feats_for_token(next_tok) if xm_enabled else None

                if utf8_buf:
                    rem = utf8_buf.decode("utf-8", errors="replace")
                    if rem:
                        yield ("token", rem)

                if not xm_enabled:
                    final_xm = None
                elif self.multi_probe_bank is not None:
                    final_xm = self.multi_probe_bank.build_payload(
                        slot_id=slot_id,
                        session_id=sid_str,
                        event_type="final",
                        release=True,
                        cuda_graph_captured=False,
                    )
                    final_xm = filter_xmonitor_payload(final_xm, xm_spec, known_monitors=known_monitors)
                else:
                    final_xm = {
                        "session_id": sid_str,
                        "event_type": "final",
                        "status": "telemetry_only",
                        "token_index": decode_steps,
                        "risk_prob": None,
                        "enacted_prob": None,
                        "alerts": [],
                        "warnings": [],
                        "abort_triggered": False,
                        "probes": {},
                        "capture_stats": {
                            "n_probes": 0,
                            "tapped_layers": self.tapped_layers,
                            "prompt_tokens": n_prompt,
                            "cached_prefix_tokens": lcp,
                            "decode_tokens": decode_steps,
                            "engine": "llama.cpp",
                        },
                    }
                    final_xm = filter_xmonitor_payload(final_xm, xm_spec, known_monitors=known_monitors)

                yield (
                    "final",
                    {
                        "finish_reason": finish_reason,
                        "x_monitor": final_xm,
                        "usage": {
                            "prompt_tokens": n_prompt,
                            "completion_tokens": n_generated,
                            "total_tokens": n_prompt + n_generated,
                        },
                    },
                )
            finally:
                self._active_steer_deltas = {}
                if steer_active:
                    # Flush steered KV cache so subsequent unsteered requests stay 100% pure!
                    self._kv_cached_tokens.clear()
                if self.multi_probe_bank is not None:
                    self.multi_probe_bank.release_slot(slot_id)
                self.api.lib.llama_sampler_free(sampler)
