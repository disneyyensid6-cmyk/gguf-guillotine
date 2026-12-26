# Building the Universal MoE MRI Scanner (`llama-server` + `LLAMA_MOE_MRI=1`)

This lightweight patch adds opt-in MoE router telemetry (`/mri/stats`, `/mri/reset`, `/mri/mask`) directly inside `llama.cpp`'s shared `build_moe_ffn()` graph hook.

When `LLAMA_MOE_MRI` is **not** set, overhead is **0%**. When `LLAMA_MOE_MRI=1` is set, `llama-server` records exact per-layer, per-expert activations (`hits`, `decode_hits`, `prefill_hits`, `weight_sum`) and auto-detects:
- All MoE weight variants: `ffn_moe_weights_norm-` (Qwen 3/4, DeepSeek V3/R1, GLM-4.5), `ffn_moe_weights_softmax-` (Mixtral), and raw `ffn_moe_weights-` (Llama 4, unnormalized MoE)
- Dense leading layers (e.g. DeepSeek-V3 `blk.0..2`) and alternating dense/MoE layers (e.g. Llama 4 Maverick)
- Up to **256 layers × 1024 experts × 32 top-k** (dynamically allocated)

## 1. Clone `llama.cpp` and apply the patch

```bash
git clone https://github.com/ggml-org/llama.cpp
python scanner/llama_cpp_mri_patch/apply_mri_patch.py --llama-dir llama.cpp
```

*(Alternatively, you can inspect or apply the raw unified diff in `llama-moe-mri.patch` + copy `llama-moe-mri.h` and `llama-moe-mri.cpp` into `llama.cpp/src/`.)*

## 2. Build `llama-server`

### NVIDIA CUDA (Linux / Windows)
```bash
cmake -B llama.cpp/build -S llama.cpp -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-server -j
```

### Vulkan (AMD / Intel / NVIDIA)
```bash
cmake -B llama.cpp/build -S llama.cpp -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-server -j
```

### Apple Silicon (Metal)
```bash
cmake -B llama.cpp/build -S llama.cpp -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-server -j
```

### CPU-only (works even on 128 GB RAM servers without a GPU)
```bash
cmake -B llama.cpp/build -S llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-server -j
```

## 3. Run the scanner

Either launch `llama-server` manually with `LLAMA_MOE_MRI=1` and point `calibrate_moe.py` at it:

```bash
# Linux / macOS
LLAMA_MOE_MRI=1 ./llama.cpp/build/bin/llama-server -m your_moe_model.gguf -ngl 99 -c 8192 --port 8091

# Windows PowerShell
$env:LLAMA_MOE_MRI = "1"
.\llama.cpp\build\bin\Release\llama-server.exe -m your_moe_model.gguf -ngl 99 -c 8192 --port 8091
```

Then run calibration:
```bash
python scanner/calibrate_moe.py --url http://127.0.0.1:8091 --out calib_my_model.json
```

Or let `calibrate_moe.py` spawn and cleanly stop `llama-server` for you:
```bash
python scanner/calibrate_moe.py \
  --server-exe ./llama.cpp/build/bin/llama-server \
  --model your_moe_model.gguf \
  --out calib_my_model.json
```
