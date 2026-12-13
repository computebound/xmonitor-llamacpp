# xmonitor-llamacpp

Run [xmonitor](https://github.com/computebound/xmonitor) `.pt` classifier packs on top of any prebuilt `llama.cpp` shared library (`libllama.so`, `libllama.dylib`, or `llama.dll`) using its public `cb_eval` C callback.

No C++ fork or recompilation needed. Works on CUDA, Apple Silicon Metal, Vulkan, ROCm, and CPU, and serves an OpenAI-compatible `/v1/chat/completions` endpoint with live `x_monitor` SSE frames.

## Install

```bash
pip install --no-deps \
  git+https://github.com/computebound/xmonitor.git \
  git+https://github.com/computebound/xmonitor-llamacpp.git
```

## Usage

```bash
xmonitor-llamacpp status

# Run one or more monitors across arbitrary layer subsets:
xmonitor-llamacpp serve \
  --model ./model.gguf \
  --libllama /path/to/libllama.so \
  --xmonitor bank=./bank.pt \
  --xmonitor gru=./my_gru.py:MyGRUMonitor@./gru_weights.pt \
  --xmonitor-stream-interval 16 \
  --port 30000
```

## Implementation

- Registers `cb_eval` on `llama_context_params` and observes only the tapped `l_out-<il>` tensors via `ggml_backend_tensor_get` (returning `false` in the `ask` phase for all other graph nodes).
- Auto-detects `llama.cpp` `0.0.x` vs `1.1+` (`qwen35`) struct ABIs at load time.
- Marks `batch.logits[i] = 1` on prefill chunks when the last layer (`n_layers - 1`) is tapped so `inp_out_ids` does not slice out prefill tokens.
- Reuses KV prefixes via `llama_memory_seq_rm` synced with `MultiProbeBank`'s prefix-anchor LRU cache (`0.0009` cold-vs-warm diff on 4B).

In 3-block sustained Apple M6 Metal benchmarks (`Qwen3-4B-Instruct-2507` Q8_0, [xmonitor-bench](https://github.com/computebound/xmonitor-bench)): `21.91` (32 probes) and `21.88` (128 probes) vs. `23.58 tok/s` stock `llama-server` (`0.12–0.21 ms` readout, `0.0001` prefix-cache drift). On `Qwen3.8-27B` BF16 GGUF (`llama.cpp 1.1`, `c=1`, NVIDIA GB10): `4.51` vs. `4.55 tok/s` `llama-bench` (`+0.88%`, `0.46 ms` readout). On `Qwen3-4B` BF16, raw scores match `xmonitor-vllm` within `0.0008–0.0462`.

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
