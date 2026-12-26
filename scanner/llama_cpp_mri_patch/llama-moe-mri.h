#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>

void llama_moe_mri_init_model(uint32_t n_layers, uint32_t n_experts, uint32_t top_k);
ggml_backend_sched_eval_callback llama_moe_mri_get_eval_cb(void);
