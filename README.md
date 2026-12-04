# `xmonitor-llamacpp` — Zero-Fork Residual-Stream Observation for `llama.cpp` via `cb_eval`

Runs **any** portable [`xmonitor`](https://github.com/kedarkolluri/xmonitor) classifier, router, or monitor `.pt` pack against any prebuilt vanilla `libllama.so` / `libllama.dylib` / `llama.dll` using `llama.cpp`'s **official public `cb_eval` C API** (`l_out-<il>`) — **zero C++ forks, zero source patches, zero recompilation, zero monkey-patching** across CUDA, Apple Silicon Metal, Vulkan, ROCm, and CPU.

## Reference Stress Tests (NVIDIA GB10)

- **`Qwen3.8-27B` (`llama.cpp 1.1.0-dev` `qwen35.cpp` BF16 GGUF, 34-classifier reference pack, `c=1`)**: **`4.51` vs `4.55 tok/s` stock `llama-bench` (`+0.88%` overhead, `0.461 ms` readout)**.
- **Cross-engine numerical parity vs vLLM V1 (`Qwen3-4B` BF16, exact same 7-classifier pack)**: **`0.0008`** (`linear`), **`0.0010`** (`stream_attn`), **`0.0025`** (`dom`), **`0.0125–0.0177`** (`persona_drift`).
- **KV prefix-cache invariance (`360/361` tokens cached)**: **`0.0009` max abs diff**.

## Quickstart

```bash
pip install --no-deps -e ../xmonitor
pip install --no-deps -e .

xmonitor-llamacpp status

xmonitor-llamacpp serve \
  --model ./qwen3_8_27b-bf16.gguf \
  --libllama /path/to/libllama.so \
  --xmonitor-checkpoint ./open_probe_pack_qwen3_8_27b.pt \
  --xmonitor-layers 15,31,39,47,63 \
  --xmonitor-stream-interval 16 \
  --port 30000
```

```bash
pytest tests -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
