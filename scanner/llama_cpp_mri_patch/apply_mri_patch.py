#!/usr/bin/env python3
"""
apply_mri_patch.py — Idempotent Universal MoE Brain MRI patcher for upstream llama.cpp.

Works across recent & future llama.cpp revisions (no brittle line-number conflicts!).
Adds the opt-in LLAMA_MOE_MRI=1 telemetry & live masking hook for ANY MoE model
supported by llama.cpp (Qwen 3/4 MoE, DeepSeek V2/V3/R1/4.1, Mixtral, GLM-4.5, Llama 4,
Kimi K2, GPT-OSS, OLMoE, etc.).

Usage:
    python scanner/llama_cpp_mri_patch/apply_mri_patch.py --llama-dir /path/to/llama.cpp
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parent

LLAMA_H_SNIPPET = """
    // MoE Brain MRI & live surgical expert masking (opt-in via LLAMA_MOE_MRI=1)
    enum llama_moe_mri_mask_mode {
        LLAMA_MOE_MRI_MASK_NONE    = 0,
        LLAMA_MOE_MRI_MASK_REROUTE = 1,
        LLAMA_MOE_MRI_MASK_ZERO    = 2,
        LLAMA_MOE_MRI_MASK_BOOST   = 3,
        LLAMA_MOE_MRI_MASK_CUSTOM  = 4,
    };

    LLAMA_API bool   llama_moe_mri_enabled(void);
    LLAMA_API void   llama_moe_mri_reset(void);
    LLAMA_API void   llama_moe_mri_mask_clear(void);
    LLAMA_API void   llama_moe_mri_mask_begin(int32_t mode, const char * label);
    LLAMA_API void   llama_moe_mri_mask_set_bias(int32_t layer, int32_t expert, float bias);
    LLAMA_API void   llama_moe_mri_mask_set_zero(int32_t layer, int32_t expert, bool zeroed);
    LLAMA_API void   llama_moe_mri_mask_commit(void);
    LLAMA_API char * llama_moe_mri_get_stats_json(int32_t max_frames, uint64_t since_seq, bool include_matrix);
    LLAMA_API void   llama_moe_mri_free_str(char * s);
"""

SERVER_ROUTES_SNIPPET = """
    // MoE Brain MRI & live surgical expert masking endpoints (active when LLAMA_MOE_MRI=1)
    ctx_http.get ("/mri/stats", ex_wrapper([](const server_http_req & req) -> server_http_res_ptr {
        int32_t max_frames = 32;
        uint64_t since_seq = 0;
        bool include_matrix = true;
        const std::string p_frames = req.get_param("frames");
        if (!p_frames.empty()) {
            max_frames = std::max<int32_t>(0, std::min<int32_t>(512, std::atoi(p_frames.c_str())));
        }
        const std::string p_since = req.get_param("since_seq");
        if (!p_since.empty()) {
            since_seq = std::strtoull(p_since.c_str(), nullptr, 10);
        }
        const std::string p_matrix = req.get_param("matrix");
        if (p_matrix == "0" || p_matrix == "false") {
            include_matrix = false;
        }
        char * raw = llama_moe_mri_get_stats_json(max_frames, since_seq, include_matrix);
        auto res = std::make_unique<server_http_res>();
        res->data = raw ? std::string(raw) : std::string("{\\"enabled\\":false}");
        llama_moe_mri_free_str(raw);
        return res;
    }));

    ctx_http.post("/mri/reset", ex_wrapper([](const server_http_req &) -> server_http_res_ptr {
        llama_moe_mri_reset();
        auto res = std::make_unique<server_http_res>();
        res->data = "{\\"ok\\":true}";
        return res;
    }));

    ctx_http.post("/mri/mask", ex_wrapper([](const server_http_req & req) -> server_http_res_ptr {
        const json body = req.body.empty() ? json::object() : json::parse(req.body);
        const std::string mode_str = body.value("mode", std::string("none"));
        const std::string label    = body.value("label", std::string(""));
        const float default_bias   = body.value("bias", mode_str == "boost" ? 3.0f : -10000.0f);

        if (mode_str == "none" || mode_str == "clear" || mode_str == "off") {
            llama_moe_mri_mask_clear();
        } else {
            int32_t mode = LLAMA_MOE_MRI_MASK_REROUTE;
            if (mode_str == "zero")        mode = LLAMA_MOE_MRI_MASK_ZERO;
            else if (mode_str == "boost")  mode = LLAMA_MOE_MRI_MASK_BOOST;
            else if (mode_str == "custom") mode = LLAMA_MOE_MRI_MASK_CUSTOM;

            llama_moe_mri_mask_begin(mode, label.c_str());

            if (body.contains("experts") && body["experts"].is_array()) {
                for (const auto & item : body["experts"]) {
                    if (item.is_array() && item.size() >= 2) {
                        const int32_t l = item[0].get<int32_t>();
                        const int32_t e = item[1].get<int32_t>();
                        if (mode == LLAMA_MOE_MRI_MASK_ZERO) {
                            llama_moe_mri_mask_set_zero(l, e, true);
                        } else {
                            const float b = item.size() >= 3 ? item[2].get<float>() : default_bias;
                            llama_moe_mri_mask_set_bias(l, e, b);
                        }
                    } else if (item.is_object()) {
                        const int32_t l = item.value("layer", -1);
                        const int32_t e = item.value("expert", -1);
                        if (l >= 0 && e >= 0) {
                            if (item.contains("bias")) {
                                llama_moe_mri_mask_set_bias(l, e, item["bias"].get<float>());
                            } else if (mode == LLAMA_MOE_MRI_MASK_REROUTE || mode == LLAMA_MOE_MRI_MASK_BOOST) {
                                llama_moe_mri_mask_set_bias(l, e, default_bias);
                            }
                            if (item.value("zero", mode == LLAMA_MOE_MRI_MASK_ZERO)) {
                                llama_moe_mri_mask_set_zero(l, e, true);
                            }
                        }
                    }
                }
            }
            llama_moe_mri_mask_commit();
        }

        char * raw = llama_moe_mri_get_stats_json(0, 0, false);
        auto res = std::make_unique<server_http_res>();
        res->data = raw ? std::string(raw) : std::string("{\\"ok\\":true}");
        llama_moe_mri_free_str(raw);
        return res;
    }));
"""


def patch_file(path: Path, marker: str, transform):
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        print(f"  [skip] {path.name} already patched")
        return False
    new_txt = transform(txt)
    if new_txt == txt:
        raise RuntimeError(f"Could not locate anchor in {path}")
    path.write_text(new_txt, encoding="utf-8", newline="\n")
    print(f"  [ok]   Patched {path}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Apply Universal MoE Brain MRI patch to llama.cpp")
    ap.add_argument("--llama-dir", required=True, type=Path, help="Path to llama.cpp checkout")
    args = ap.parse_args()

    root = args.llama_dir.resolve()
    if not (root / "include" / "llama.h").exists() or not (root / "src" / "llama-context.cpp").exists():
        sys.exit(f"ERROR: {root} does not look like a llama.cpp repository")

    # 1. Copy standalone MRI probe files
    for fn in ("llama-moe-mri.h", "llama-moe-mri.cpp"):
        shutil.copy2(PATCH_DIR / fn, root / "src" / fn)
        print(f"  [copy] src/{fn}")

    # 2. Patch include/llama.h
    def patch_llama_h(txt: str) -> str:
        idx = txt.rfind("#ifdef __cplusplus")
        if idx < 0:
            raise RuntimeError("Could not find closing extern C block in include/llama.h")
        return txt[:idx] + LLAMA_H_SNIPPET.lstrip("\n") + "\n" + txt[idx:]

    patch_file(root / "include" / "llama.h", "llama_moe_mri_get_stats_json", patch_llama_h)

    # 3. Patch src/CMakeLists.txt
    def patch_cmake(txt: str) -> str:
        for anchor in ("llama-memory.cpp", "llama-context.cpp"):
            m = re.search(rf"(^[ \t]*{re.escape(anchor)}[ \t]*\r?\n)", txt, flags=re.MULTILINE)
            if m:
                indent = re.match(r"^[ \t]*", m.group(1)).group(0)
                return txt[: m.end()] + f"{indent}llama-moe-mri.cpp\n" + txt[m.end() :]
        return txt

    patch_file(root / "src" / "CMakeLists.txt", "llama-moe-mri.cpp", patch_cmake)

    # 4. Patch src/llama-context.cpp (auto-detects n_layer() vs n_layer and n_expert_used_max() vs n_expert_used)
    hparams_txt = (root / "src" / "llama-hparams.h").read_text(encoding="utf-8", errors="ignore")
    n_layer_expr = "hparams.n_layer()" if "n_layer()" in hparams_txt else "hparams.n_layer"
    if "n_expert_used_max()" in hparams_txt:
        topk_expr = "hparams.n_expert_used_max()"
    elif "uint32_t n_expert_used(" in hparams_txt:
        topk_expr = "hparams.n_expert_used(0)"
    else:
        topk_expr = "hparams.n_expert_used"

    def patch_context(txt: str) -> str:
        if '#include "llama-moe-mri.h"' not in txt:
            txt = txt.replace('#include "llama-model.h"\n', '#include "llama-model.h"\n#include "llama-moe-mri.h"\n', 1)
        hook = (
            "\n    if (cparams.cb_eval == nullptr && llama_moe_mri_enabled() && hparams.n_expert > 0) {\n"
            f"        llama_moe_mri_init_model({n_layer_expr}, hparams.n_expert, {topk_expr});\n"
            "        cparams.cb_eval           = llama_moe_mri_get_eval_cb();\n"
            "        cparams.cb_eval_user_data = nullptr;\n"
            "    }\n"
        )
        m = re.search(r"cparams\.cb_eval_user_data\s*=\s*params\.cb_eval_user_data\s*;\s*\r?\n", txt)
        if not m:
            return txt
        return txt[: m.end()] + hook + txt[m.end() :]

    patch_file(root / "src" / "llama-context.cpp", "llama_moe_mri_init_model", patch_context)

    # 5. Patch tools/server/server.cpp
    server_cpp = root / "tools" / "server" / "server.cpp"
    if not server_cpp.exists():
        server_cpp = root / "examples" / "server" / "server.cpp"

    def patch_server(txt: str) -> str:
        m = re.search(r'(ctx_http\.post\("/slots/:id_slot"[^\n]*\n)', txt)
        if not m:
            m = re.search(r'(ctx_http\.get\s*\("/slots"[^\n]*\n)', txt)
        if not m:
            return txt
        return txt[: m.end()] + SERVER_ROUTES_SNIPPET + txt[m.end() :]

    patch_file(server_cpp, '"/mri/stats"', patch_server)
    print("\nDone! Now build llama-server (CUDA / Vulkan / Metal / CPU) and launch with LLAMA_MOE_MRI=1.")


if __name__ == "__main__":
    main()
