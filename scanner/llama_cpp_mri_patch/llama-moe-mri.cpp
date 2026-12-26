#include "llama-moe-mri.h"

#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint32_t MRI_MAX_LAYERS  = 256;
constexpr uint32_t MRI_MAX_EXPERTS = 1024;
constexpr uint32_t MRI_MAX_TOPK    = 32;
constexpr uint32_t MRI_RING_SIZE   = 512;

enum mri_weight_hook : int32_t {
    MRI_WHOOK_AUTO    = 0,
    MRI_WHOOK_RAW     = 1, // ffn_moe_weights-
    MRI_WHOOK_SOFTMAX = 2, // ffn_moe_weights_softmax-
    MRI_WHOOK_NORM    = 3, // ffn_moe_weights_norm-
};

struct mri_decode_frame {
    uint64_t              seq = 0;
    std::vector<uint16_t> experts;   // [n_layers * top_k]
    std::vector<uint8_t>  weights_q; // [n_layers * top_k]
};

struct mri_state {
    std::mutex mtx;

    // Model geometry (set from hparams when context initializes)
    bool     initialized = false;
    uint32_t n_layers    = 40;
    uint32_t n_experts   = 256;
    uint32_t top_k       = 8;

    // Telemetry counters
    uint64_t total_tokens         = 0;
    uint64_t prefill_tokens       = 0;
    uint64_t decode_tokens        = 0;
    uint64_t masked_interventions = 0;

    // Flat [n_layers * n_experts] telemetry buffers
    std::vector<uint64_t> hits;
    std::vector<double>   weight_sum;
    std::vector<uint64_t> decode_hits;
    std::vector<uint64_t> prefill_hits;
    std::vector<uint8_t>  layer_seen; // [n_layers] 1 if MoE layer observed

    // Forward-pass tracking (works for dense leading layers like DeepSeek-V3 and alternating MoE like Llama 4)
    int32_t  last_committed_layer = -1;
    int32_t  max_moe_layer_seen   = -1;
    uint64_t completed_passes     = 0;

    // Ring buffer of live decode token frames (each frame = [n_layers * top_k])
    std::vector<mri_decode_frame> ring;
    mri_decode_frame              cur_frame;
    bool                          cur_frame_active = false;
    uint64_t                      frame_seq        = 0;
    uint32_t                      ring_count       = 0;
    uint32_t                      ring_head        = 0;

    // Live surgical mask state (flat [n_layers * n_experts])
    int32_t              mask_mode = LLAMA_MOE_MRI_MASK_NONE;
    std::string          mask_label;
    std::vector<float>   logit_bias;
    std::vector<uint8_t> zero_mask;
    std::vector<uint8_t> layer_has_bias;
    std::vector<uint8_t> layer_has_zero;
    uint32_t             masked_count  = 0;
    uint32_t             boosted_count = 0;
    uint32_t             zeroed_count  = 0;

    // Staging buffers during mask_begin .. mask_commit
    int32_t              stage_mode = LLAMA_MOE_MRI_MASK_NONE;
    std::string          stage_label;
    std::vector<float>   stage_bias;
    std::vector<uint8_t> stage_zero;

    // Fast lock-free flags checked in ask=true callback
    std::atomic<bool>     has_logit_bias{false};
    std::atomic<bool>     has_zero_mask{false};
    std::atomic<uint32_t> atomic_n_layers{40};
    std::atomic<int32_t>  weight_hook_kind{MRI_WHOOK_AUTO};

    // Pending probe layer (used only during first-layer auto-detection of weight tensor variant)
    int32_t              probe_layer      = -1;
    int64_t              probe_tokens     = 0;
    int64_t              probe_k          = 0;
    int32_t              probe_best_kind  = MRI_WHOOK_AUTO;
    bool                 probe_has_data   = false;
    std::vector<int32_t> probe_ids;
    std::vector<float>   probe_weights;

    // Scratch buffers owned by the compute thread inside eval callback
    std::vector<uint8_t> raw_buf;
    std::vector<float>   row_copy;
    std::vector<float>   local_bias;
    std::vector<uint8_t> local_zero;
    std::vector<int32_t> last_topk_ids;
    int32_t              last_topk_layer  = -1;
    int64_t              last_topk_tokens = 0;
    int64_t              last_topk_k      = 0;

    void resize_geometry_locked(uint32_t nl, uint32_t ne, uint32_t tk) {
        n_layers  = nl;
        n_experts = ne;
        top_k     = tk;
        const size_t total = (size_t) nl * (size_t) ne;
        const size_t frame_sz = (size_t) nl * (size_t) tk;

        hits.assign(total, 0);
        weight_sum.assign(total, 0.0);
        decode_hits.assign(total, 0);
        prefill_hits.assign(total, 0);
        layer_seen.assign(nl, 0);

        logit_bias.assign(total, 0.0f);
        zero_mask.assign(total, 0);
        layer_has_bias.assign(nl, 0);
        layer_has_zero.assign(nl, 0);
        stage_bias.assign(total, 0.0f);
        stage_zero.assign(total, 0);

        mask_mode     = LLAMA_MOE_MRI_MASK_NONE;
        mask_label.clear();
        stage_mode    = LLAMA_MOE_MRI_MASK_NONE;
        stage_label.clear();
        masked_count  = 0;
        boosted_count = 0;
        zeroed_count  = 0;
        has_logit_bias.store(false, std::memory_order_release);
        has_zero_mask.store(false, std::memory_order_release);

        ring.resize(MRI_RING_SIZE);
        for (auto & fr : ring) {
            fr.seq = 0;
            fr.experts.assign(frame_sz, 0);
            fr.weights_q.assign(frame_sz, 0);
        }
        cur_frame.seq = 0;
        cur_frame.experts.assign(frame_sz, 0);
        cur_frame.weights_q.assign(frame_sz, 0);
        cur_frame_active = false;
        frame_seq        = 0;
        ring_count       = 0;
        ring_head        = 0;

        total_tokens         = 0;
        prefill_tokens       = 0;
        decode_tokens        = 0;
        masked_interventions = 0;
        last_committed_layer = -1;
        max_moe_layer_seen   = -1;
        completed_passes     = 0;

        probe_layer     = -1;
        probe_tokens    = 0;
        probe_k         = 0;
        probe_best_kind = MRI_WHOOK_AUTO;
        probe_has_data  = false;
        probe_ids.clear();
        probe_weights.clear();

        weight_hook_kind.store(MRI_WHOOK_AUTO, std::memory_order_release);
        atomic_n_layers.store(nl, std::memory_order_release);
        initialized = true;
    }

    mri_state() {
        resize_geometry_locked(40, 256, 8);
        initialized = false;
    }
};

mri_state & get_mri() {
    static mri_state s;
    return s;
}

bool parse_layer_name(const char * name, const char * prefix, size_t prefix_len, int32_t & out_layer) {
    if (name == nullptr || std::strncmp(name, prefix, prefix_len) != 0) {
        return false;
    }
    const char * p = name + prefix_len;
    if (*p < '0' || *p > '9') {
        return false;
    }
    int32_t val = 0;
    while (*p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    out_layer = val;
    return true;
}

const char * mask_mode_name(int32_t mode) {
    switch (mode) {
        case LLAMA_MOE_MRI_MASK_NONE:    return "none";
        case LLAMA_MOE_MRI_MASK_REROUTE: return "reroute";
        case LLAMA_MOE_MRI_MASK_ZERO:    return "zero";
        case LLAMA_MOE_MRI_MASK_BOOST:   return "boost";
        case LLAMA_MOE_MRI_MASK_CUSTOM:  return "custom";
        default:                         return "none";
    }
}

const char * weight_hook_name(int32_t kind) {
    switch (kind) {
        case MRI_WHOOK_RAW:     return "raw";
        case MRI_WHOOK_SOFTMAX: return "softmax";
        case MRI_WHOOK_NORM:    return "norm";
        default:                return "auto";
    }
}

void append_json_escaped(std::string & out, const std::string & s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    out.push_back('"');
}

// Handles both 2D [K, T] (ffn_moe_weights_norm-) and 3D [1, K, T] (ffn_moe_weights-, ffn_moe_weights_softmax-)
bool match_weight_layout(const struct ggml_tensor * t, int64_t n_k, int64_t n_tok,
                         size_t & stride_k, size_t & stride_tok) {
    if (t->ne[0] == n_k && t->ne[1] == n_tok) {
        stride_k   = t->nb[0];
        stride_tok = t->nb[1];
        return true;
    }
    if (t->ne[0] == 1 && t->ne[1] == n_k && t->ne[2] == n_tok) {
        stride_k   = t->nb[1];
        stride_tok = t->nb[2];
        return true;
    }
    return false;
}

void push_cur_frame_locked(mri_state & st) {
    if (!st.cur_frame_active) {
        return;
    }
    st.frame_seq += 1;
    st.cur_frame.seq = st.frame_seq;
    st.ring[st.ring_head] = st.cur_frame;
    st.ring_head = (st.ring_head + 1) % MRI_RING_SIZE;
    if (st.ring_count < MRI_RING_SIZE) {
        st.ring_count += 1;
    }
    st.cur_frame_active = false;
}

void commit_layer_locked(mri_state & st,
                         int32_t il,
                         int64_t n_tok,
                         int64_t n_k,
                         const int32_t * ids,
                         const float * weights,
                         uint64_t zeroed_now) {
    if (il < 0 || (uint32_t) il >= st.n_layers || n_tok <= 0 || n_k <= 0) {
        return;
    }

    const bool is_decode = (n_tok == 1);
    const uint32_t n_exp = st.n_experts;
    const uint32_t tk    = st.top_k;

    // Detect start of a new forward pass regardless of dense leading/alternating layers
    const bool is_new_pass = (st.last_committed_layer < 0 || il <= st.last_committed_layer);
    if (is_new_pass) {
        if (st.last_committed_layer >= 0) {
            if (st.cur_frame_active) {
                push_cur_frame_locked(st);
            }
            st.completed_passes += 1;
        }
        st.total_tokens += (uint64_t) n_tok;
        if (is_decode) {
            st.decode_tokens += 1;
            std::fill(st.cur_frame.experts.begin(), st.cur_frame.experts.end(), 0);
            std::fill(st.cur_frame.weights_q.begin(), st.cur_frame.weights_q.end(), 0);
            st.cur_frame_active = true;
        } else {
            st.prefill_tokens += (uint64_t) n_tok;
            st.cur_frame_active = false;
        }
    }

    st.layer_seen[(size_t) il] = 1;
    if (il > st.max_moe_layer_seen) {
        st.max_moe_layer_seen = il;
    }
    st.last_committed_layer = il;
    st.masked_interventions += zeroed_now;

    const size_t layer_off = (size_t) il * (size_t) n_exp;
    const size_t frame_off = (size_t) il * (size_t) tk;

    for (int64_t tok = 0; tok < n_tok; ++tok) {
        const size_t base = (size_t) (tok * n_k);
        for (int64_t k = 0; k < n_k; ++k) {
            const int32_t eid = ids[base + (size_t) k];
            const float   w   = weights[base + (size_t) k];

            if (eid >= 0 && (uint32_t) eid < n_exp) {
                if (w > 0.0f) {
                    const size_t idx = layer_off + (size_t) eid;
                    st.hits[idx]       += 1;
                    st.weight_sum[idx] += (double) w;
                    if (is_decode) {
                        st.decode_hits[idx] += 1;
                    } else {
                        st.prefill_hits[idx] += 1;
                    }
                }
                if (is_decode && st.cur_frame_active && k < (int64_t) tk) {
                    st.cur_frame.experts[frame_off + (size_t) k] = (uint16_t) eid;
                    const int q = (int) std::lround(std::clamp(w, 0.0f, 1.0f) * 255.0f);
                    st.cur_frame.weights_q[frame_off + (size_t) k] = (uint8_t) std::clamp(q, 0, 255);
                }
            }
        }
    }

    // Flush completed decode frame immediately once max_moe_layer_seen is established
    if (is_decode && st.cur_frame_active && st.completed_passes > 0 && il == st.max_moe_layer_seen) {
        push_cur_frame_locked(st);
    }
}

void flush_probe_locked(mri_state & st, bool lock_hook) {
    if (!st.probe_has_data) {
        return;
    }
    commit_layer_locked(st, st.probe_layer, st.probe_tokens, st.probe_k,
                        st.probe_ids.data(), st.probe_weights.data(), 0);
    if (lock_hook && st.probe_best_kind != MRI_WHOOK_AUTO &&
        st.weight_hook_kind.load(std::memory_order_relaxed) == MRI_WHOOK_AUTO) {
        st.weight_hook_kind.store(st.probe_best_kind, std::memory_order_release);
        LLAMA_LOG_INFO("llama_moe_mri: auto-detected weight hook '%s' (first MoE layer=%d)\n",
                       weight_hook_name(st.probe_best_kind), st.probe_layer);
    }
    st.probe_has_data = false;
    st.probe_layer    = -1;
}

bool mri_eval_callback(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (t == nullptr) {
        return ask ? false : true;
    }

    auto & st = get_mri();
    const uint32_t n_layers_limit = st.atomic_n_layers.load(std::memory_order_relaxed);
    const int32_t  whook          = st.weight_hook_kind.load(std::memory_order_acquire);
    int32_t il = -1;

    static constexpr const char P_LOGITS[]   = "ffn_moe_logits-";
    static constexpr const char P_TOPK[]     = "ffn_moe_topk-";
    static constexpr const char P_W_RAW[]    = "ffn_moe_weights-";
    static constexpr const char P_W_SM[]     = "ffn_moe_weights_softmax-";
    static constexpr const char P_W_NORM[]   = "ffn_moe_weights_norm-";

    if (ask) {
        if (st.has_logit_bias.load(std::memory_order_relaxed) &&
            parse_layer_name(t->name, P_LOGITS, sizeof(P_LOGITS) - 1, il)) {
            return il >= 0 && (uint32_t) il < n_layers_limit;
        }
        if (parse_layer_name(t->name, P_TOPK, sizeof(P_TOPK) - 1, il)) {
            return il >= 0 && (uint32_t) il < n_layers_limit;
        }
        if (whook == MRI_WHOOK_AUTO) {
            if (parse_layer_name(t->name, P_W_RAW, sizeof(P_W_RAW) - 1, il) ||
                parse_layer_name(t->name, P_W_SM, sizeof(P_W_SM) - 1, il) ||
                parse_layer_name(t->name, P_W_NORM, sizeof(P_W_NORM) - 1, il)) {
                return il >= 0 && (uint32_t) il < n_layers_limit;
            }
        } else if (whook == MRI_WHOOK_NORM) {
            if (parse_layer_name(t->name, P_W_NORM, sizeof(P_W_NORM) - 1, il)) {
                return il >= 0 && (uint32_t) il < n_layers_limit;
            }
        } else if (whook == MRI_WHOOK_SOFTMAX) {
            if (parse_layer_name(t->name, P_W_SM, sizeof(P_W_SM) - 1, il)) {
                return il >= 0 && (uint32_t) il < n_layers_limit;
            }
        } else if (whook == MRI_WHOOK_RAW) {
            if (parse_layer_name(t->name, P_W_RAW, sizeof(P_W_RAW) - 1, il)) {
                return il >= 0 && (uint32_t) il < n_layers_limit;
            }
        }
        return false;
    }

    // 1) Pre-routing logits surgery (reroute / boost / custom logit bias)
    if (parse_layer_name(t->name, P_LOGITS, sizeof(P_LOGITS) - 1, il)) {
        if (il < 0 || (uint32_t) il >= n_layers_limit || t->type != GGML_TYPE_F32) {
            return true;
        }
        const int64_t n_exp = t->ne[0];
        const int64_t n_tok = t->ne[1];
        if (n_exp <= 0 || n_exp > (int64_t) MRI_MAX_EXPERTS || n_tok <= 0) {
            return true;
        }

        bool any_bias = false;
        uint32_t top_k_cfg = 8;
        {
            std::lock_guard<std::mutex> lk(st.mtx);
            if ((uint32_t) il < st.n_layers && (uint32_t) n_exp <= st.n_experts) {
                any_bias  = (st.layer_has_bias[(size_t) il] != 0);
                top_k_cfg = st.top_k;
                if (any_bias) {
                    st.local_bias.resize((size_t) n_exp);
                    const float * src = st.logit_bias.data() + (size_t) il * (size_t) st.n_experts;
                    std::memcpy(st.local_bias.data(), src, (size_t) n_exp * sizeof(float));
                }
            }
        }
        if (!any_bias) {
            return true;
        }

        const size_t nbytes = ggml_nbytes(t);
        st.raw_buf.resize(nbytes);
        ggml_backend_tensor_get(t, st.raw_buf.data(), 0, nbytes);

        uint64_t deflections = 0;
        st.row_copy.resize((size_t) n_exp);

        for (int64_t tok = 0; tok < n_tok; ++tok) {
            float * row = reinterpret_cast<float *>(st.raw_buf.data() + (size_t) tok * t->nb[1]);

            const uint32_t k_chk = std::min<uint32_t>(top_k_cfg, (uint32_t) n_exp);
            std::memcpy(st.row_copy.data(), row, (size_t) n_exp * sizeof(float));
            std::nth_element(st.row_copy.data(), st.row_copy.data() + (k_chk - 1),
                             st.row_copy.data() + n_exp, std::greater<float>());
            const float kth_before = st.row_copy[k_chk - 1];

            for (int64_t e = 0; e < n_exp; ++e) {
                const float b = st.local_bias[(size_t) e];
                if (b != 0.0f) {
                    if (b < -100.0f && row[e] >= kth_before) {
                        ++deflections;
                    } else if (b > 0.0f && row[e] < kth_before && row[e] + b >= kth_before) {
                        ++deflections;
                    }
                    row[e] += b;
                }
            }
        }

        ggml_backend_tensor_set(t, st.raw_buf.data(), 0, nbytes);

        if (deflections > 0) {
            std::lock_guard<std::mutex> lk(st.mtx);
            st.masked_interventions += deflections;
        }
        return true;
    }

    // 2) Capture selected top-k expert IDs (handles both strided view and contiguous tensors)
    if (parse_layer_name(t->name, P_TOPK, sizeof(P_TOPK) - 1, il)) {
        if (il < 0 || (uint32_t) il >= n_layers_limit || t->type != GGML_TYPE_I32) {
            return true;
        }
        // If we were probing the first MoE layer, lock in the highest-priority weight tensor seen!
        if (whook == MRI_WHOOK_AUTO) {
            std::lock_guard<std::mutex> lk(st.mtx);
            if (st.probe_has_data) {
                flush_probe_locked(st, true);
            }
        }

        const int64_t n_k   = t->ne[0];
        const int64_t n_tok = t->ne[1];
        if (n_k <= 0 || n_k > (int64_t) MRI_MAX_TOPK || n_tok <= 0) {
            return true;
        }

        const size_t nbytes = ggml_nbytes(t);
        st.raw_buf.resize(nbytes);
        ggml_backend_tensor_get(t, st.raw_buf.data(), 0, nbytes);

        st.last_topk_ids.resize((size_t) (n_tok * n_k));
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const uint8_t * row_ptr = st.raw_buf.data() + (size_t) tok * t->nb[1];
            for (int64_t k = 0; k < n_k; ++k) {
                int32_t eid = 0;
                std::memcpy(&eid, row_ptr + (size_t) k * t->nb[0], sizeof(int32_t));
                st.last_topk_ids[(size_t) (tok * n_k + k)] = eid;
            }
        }
        st.last_topk_layer  = il;
        st.last_topk_tokens = n_tok;
        st.last_topk_k      = n_k;
        return true;
    }

    // 3) Capture routing weights (auto-supports norm / softmax / raw across all MoE architectures)
    int32_t matched_kind = MRI_WHOOK_AUTO;
    if (parse_layer_name(t->name, P_W_NORM, sizeof(P_W_NORM) - 1, il)) {
        matched_kind = MRI_WHOOK_NORM;
    } else if (parse_layer_name(t->name, P_W_SM, sizeof(P_W_SM) - 1, il)) {
        matched_kind = MRI_WHOOK_SOFTMAX;
    } else if (parse_layer_name(t->name, P_W_RAW, sizeof(P_W_RAW) - 1, il)) {
        matched_kind = MRI_WHOOK_RAW;
    }

    if (matched_kind != MRI_WHOOK_AUTO) {
        if (il < 0 || (uint32_t) il >= n_layers_limit || t->type != GGML_TYPE_F32) {
            return true;
        }
        const int32_t cur_hook = st.weight_hook_kind.load(std::memory_order_acquire);
        if (cur_hook != MRI_WHOOK_AUTO && matched_kind != cur_hook) {
            return true;
        }
        if (il != st.last_topk_layer || st.last_topk_tokens <= 0 || st.last_topk_k <= 0) {
            return true;
        }

        const int64_t n_k   = st.last_topk_k;
        const int64_t n_tok = st.last_topk_tokens;
        size_t stride_k = 0;
        size_t stride_tok = 0;
        if (!match_weight_layout(t, n_k, n_tok, stride_k, stride_tok)) {
            return true;
        }

        const size_t nbytes = ggml_nbytes(t);
        st.raw_buf.resize(nbytes);
        ggml_backend_tensor_get(t, st.raw_buf.data(), 0, nbytes);

        // Apply optional zero-mask ablation (only when weight hook is already locked, or on norm/softmax)
        bool do_zero = false;
        uint32_t n_exp_snap = 0;
        if (st.has_zero_mask.load(std::memory_order_relaxed) &&
            (whook != MRI_WHOOK_AUTO || matched_kind >= MRI_WHOOK_SOFTMAX)) {
            std::lock_guard<std::mutex> lk(st.mtx);
            if ((uint32_t) il < st.n_layers && st.layer_has_zero[(size_t) il] != 0) {
                do_zero    = true;
                n_exp_snap = st.n_experts;
                st.local_zero.resize(n_exp_snap);
                const uint8_t * src = st.zero_mask.data() + (size_t) il * (size_t) n_exp_snap;
                std::memcpy(st.local_zero.data(), src, n_exp_snap);
            }
        }

        uint64_t zeroed_now = 0;
        if (do_zero) {
            bool modified = false;
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                uint8_t * row_ptr = st.raw_buf.data() + (size_t) tok * stride_tok;
                for (int64_t k = 0; k < n_k; ++k) {
                    const int32_t eid = st.last_topk_ids[(size_t) (tok * n_k + k)];
                    if (eid >= 0 && (uint32_t) eid < n_exp_snap && st.local_zero[(size_t) eid]) {
                        float z = 0.0f;
                        std::memcpy(row_ptr + (size_t) k * stride_k, &z, sizeof(float));
                        modified = true;
                        ++zeroed_now;
                    }
                }
            }
            if (modified) {
                ggml_backend_tensor_set(t, st.raw_buf.data(), 0, nbytes);
            }
        }

        // Unpack flat [n_tok * n_k] weights
        std::vector<float> flat_w((size_t) (n_tok * n_k));
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const uint8_t * row_ptr = st.raw_buf.data() + (size_t) tok * stride_tok;
            for (int64_t k = 0; k < n_k; ++k) {
                float w = 0.0f;
                std::memcpy(&w, row_ptr + (size_t) k * stride_k, sizeof(float));
                flat_w[(size_t) (tok * n_k + k)] = w;
            }
        }

        std::lock_guard<std::mutex> lk(st.mtx);
        if (st.weight_hook_kind.load(std::memory_order_relaxed) == MRI_WHOOK_AUTO) {
            // Stage first layer until next MoE layer starts so norm/softmax overwrites raw cleanly
            if (!st.probe_has_data || il != st.probe_layer || matched_kind >= st.probe_best_kind) {
                st.probe_layer     = il;
                st.probe_tokens    = n_tok;
                st.probe_k         = n_k;
                st.probe_best_kind = matched_kind;
                st.probe_ids       = st.last_topk_ids;
                st.probe_weights   = std::move(flat_w);
                st.probe_has_data  = true;
            }
        } else {
            commit_layer_locked(st, il, n_tok, n_k,
                                st.last_topk_ids.data(), flat_w.data(), zeroed_now);
        }
        return true;
    }

    return true;
}

} // namespace

void llama_moe_mri_init_model(uint32_t n_layers, uint32_t n_experts, uint32_t top_k) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    const uint32_t nl = std::min<uint32_t>(std::max<uint32_t>(n_layers, 1), MRI_MAX_LAYERS);
    const uint32_t ne = std::min<uint32_t>(std::max<uint32_t>(n_experts, 1), MRI_MAX_EXPERTS);
    const uint32_t tk = std::min<uint32_t>(std::max<uint32_t>(top_k, 1), MRI_MAX_TOPK);
    if (!st.initialized || st.n_layers != nl || st.n_experts != ne || st.top_k != tk) {
        st.resize_geometry_locked(nl, ne, tk);
    }
    LLAMA_LOG_INFO("%s: Universal MoE Brain MRI probe armed for %u layers x %u experts (top_k=%u)\n",
                   __func__, st.n_layers, st.n_experts, st.top_k);
}

ggml_backend_sched_eval_callback llama_moe_mri_get_eval_cb(void) {
    return mri_eval_callback;
}

extern "C" {

bool llama_moe_mri_enabled(void) {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_MOE_MRI");
        if (!v || !*v) {
            return false;
        }
        return std::strcmp(v, "1") == 0 ||
               std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "TRUE") == 0 ||
               std::strcmp(v, "on") == 0 ||
               std::strcmp(v, "ON") == 0;
    }();
    return enabled;
}

void llama_moe_mri_reset(void) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.total_tokens         = 0;
    st.prefill_tokens       = 0;
    st.decode_tokens        = 0;
    st.masked_interventions = 0;
    std::fill(st.hits.begin(), st.hits.end(), 0);
    std::fill(st.weight_sum.begin(), st.weight_sum.end(), 0.0);
    std::fill(st.decode_hits.begin(), st.decode_hits.end(), 0);
    std::fill(st.prefill_hits.begin(), st.prefill_hits.end(), 0);
    st.last_committed_layer = -1;
    st.probe_has_data       = false;
    st.probe_layer          = -1;
    st.frame_seq            = 0;
    st.ring_count           = 0;
    st.ring_head            = 0;
    st.cur_frame_active     = false;
}

void llama_moe_mri_mask_clear(void) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.mask_mode = LLAMA_MOE_MRI_MASK_NONE;
    st.mask_label.clear();
    std::fill(st.logit_bias.begin(), st.logit_bias.end(), 0.0f);
    std::fill(st.zero_mask.begin(), st.zero_mask.end(), 0);
    std::fill(st.layer_has_bias.begin(), st.layer_has_bias.end(), 0);
    std::fill(st.layer_has_zero.begin(), st.layer_has_zero.end(), 0);
    st.masked_count  = 0;
    st.boosted_count = 0;
    st.zeroed_count  = 0;
    st.has_logit_bias.store(false, std::memory_order_release);
    st.has_zero_mask.store(false, std::memory_order_release);
}

void llama_moe_mri_mask_begin(int32_t mode, const char * label) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.stage_mode  = mode;
    st.stage_label = label ? std::string(label) : std::string();
    std::fill(st.stage_bias.begin(), st.stage_bias.end(), 0.0f);
    std::fill(st.stage_zero.begin(), st.stage_zero.end(), 0);
}

void llama_moe_mri_mask_set_bias(int32_t layer, int32_t expert, float bias) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    if (layer < 0 || (uint32_t) layer >= st.n_layers ||
        expert < 0 || (uint32_t) expert >= st.n_experts) {
        return;
    }
    st.stage_bias[(size_t) layer * (size_t) st.n_experts + (size_t) expert] = bias;
}

void llama_moe_mri_mask_set_zero(int32_t layer, int32_t expert, bool zeroed) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);
    if (layer < 0 || (uint32_t) layer >= st.n_layers ||
        expert < 0 || (uint32_t) expert >= st.n_experts) {
        return;
    }
    st.stage_zero[(size_t) layer * (size_t) st.n_experts + (size_t) expert] = zeroed ? 1 : 0;
}

void llama_moe_mri_mask_commit(void) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);

    st.mask_mode  = st.stage_mode;
    st.mask_label = st.stage_label;
    st.logit_bias = st.stage_bias;
    st.zero_mask  = st.stage_zero;
    std::fill(st.layer_has_bias.begin(), st.layer_has_bias.end(), 0);
    std::fill(st.layer_has_zero.begin(), st.layer_has_zero.end(), 0);

    uint32_t n_masked  = 0;
    uint32_t n_boosted = 0;
    uint32_t n_zeroed  = 0;
    bool any_bias = false;
    bool any_zero = false;

    for (uint32_t l = 0; l < st.n_layers; ++l) {
        const size_t base = (size_t) l * (size_t) st.n_experts;
        for (uint32_t e = 0; e < st.n_experts; ++e) {
            const float b = st.logit_bias[base + e];
            if (b != 0.0f) {
                st.layer_has_bias[l] = 1;
                any_bias = true;
                if (b < 0.0f) {
                    ++n_masked;
                } else {
                    ++n_boosted;
                }
            }
            if (st.zero_mask[base + e] != 0) {
                st.layer_has_zero[l] = 1;
                any_zero = true;
                ++n_zeroed;
            }
        }
    }

    st.masked_count  = n_masked;
    st.boosted_count = n_boosted;
    st.zeroed_count  = n_zeroed;
    st.has_logit_bias.store(any_bias, std::memory_order_release);
    st.has_zero_mask.store(any_zero, std::memory_order_release);

    LLAMA_LOG_INFO("%s: surgical mask active mode=%s label=\"%s\" masked=%u boosted=%u zeroed=%u\n",
                   __func__, mask_mode_name(st.mask_mode), st.mask_label.c_str(),
                   n_masked, n_boosted, n_zeroed);
}

char * llama_moe_mri_get_stats_json(int32_t max_frames, uint64_t since_seq, bool include_matrix) {
    auto & st = get_mri();
    std::lock_guard<std::mutex> lk(st.mtx);

    // Flush any single-layer pending probe before snapshot
    if (st.probe_has_data) {
        flush_probe_locked(st, false);
    }

    const uint32_t nl = st.n_layers;
    const uint32_t ne = st.n_experts;
    const uint32_t tk = st.top_k;

    std::string out;
    out.reserve(include_matrix ? (size_t) nl * (size_t) ne * 28 + 16384 : 32768);

    char num[512];
    out += "{\"enabled\":";
    out += llama_moe_mri_enabled() ? "true" : "false";
    std::snprintf(num, sizeof(num),
        ",\"n_layers\":%u,\"n_experts\":%u,\"top_k\":%u"
        ",\"weight_hook\":\"%s\""
        ",\"total_tokens\":%llu,\"prefill_tokens\":%llu,\"decode_tokens\":%llu"
        ",\"masked_interventions\":%llu,\"frame_seq\":%llu",
        nl, ne, tk,
        weight_hook_name(st.weight_hook_kind.load(std::memory_order_relaxed)),
        (unsigned long long) st.total_tokens,
        (unsigned long long) st.prefill_tokens,
        (unsigned long long) st.decode_tokens,
        (unsigned long long) st.masked_interventions,
        (unsigned long long) st.frame_seq);
    out += num;

    out += ",\"moe_layers\":[";
    bool first_ml = true;
    for (uint32_t l = 0; l < nl; ++l) {
        if (st.layer_seen[l]) {
            if (!first_ml) out.push_back(',');
            first_ml = false;
            std::snprintf(num, sizeof(num), "%u", l);
            out += num;
        }
    }
    out += "]";

    out += ",\"mask\":{\"mode\":\"";
    out += mask_mode_name(st.mask_mode);
    out += "\",\"label\":";
    append_json_escaped(out, st.mask_label);
    std::snprintf(num, sizeof(num),
        ",\"masked_count\":%u,\"boosted_count\":%u,\"zeroed_count\":%u}",
        st.masked_count, st.boosted_count, st.zeroed_count);
    out += num;

    if (include_matrix) {
        auto dump_u64_mat = [&](const char * key, const std::vector<uint64_t> & mat) {
            out += ",\"";
            out += key;
            out += "\":[";
            for (uint32_t l = 0; l < nl; ++l) {
                if (l > 0) out.push_back(',');
                out.push_back('[');
                const size_t base = (size_t) l * (size_t) ne;
                for (uint32_t e = 0; e < ne; ++e) {
                    if (e > 0) out.push_back(',');
                    std::snprintf(num, sizeof(num), "%llu", (unsigned long long) mat[base + e]);
                    out += num;
                }
                out.push_back(']');
            }
            out.push_back(']');
        };

        dump_u64_mat("hits", st.hits);
        dump_u64_mat("decode_hits", st.decode_hits);
        dump_u64_mat("prefill_hits", st.prefill_hits);

        out += ",\"weight_sum\":[";
        for (uint32_t l = 0; l < nl; ++l) {
            if (l > 0) out.push_back(',');
            out.push_back('[');
            const size_t base = (size_t) l * (size_t) ne;
            for (uint32_t e = 0; e < ne; ++e) {
                if (e > 0) out.push_back(',');
                const double v = st.weight_sum[base + e];
                if (v <= 0.0) {
                    out.push_back('0');
                } else {
                    const unsigned long long scaled = (unsigned long long) std::llround(v * 1000.0);
                    std::snprintf(num, sizeof(num), "%llu.%03llu", scaled / 1000ULL, scaled % 1000ULL);
                    out += num;
                }
            }
            out.push_back(']');
        }
        out.push_back(']');
    }

    // Export recent decode frames (chronological order)
    out += ",\"frames\":[";
    if (max_frames > 0 && st.ring_count > 0) {
        const uint32_t cap = std::min<uint32_t>((uint32_t) max_frames, st.ring_count);
        const uint32_t oldest = (st.ring_head + MRI_RING_SIZE - st.ring_count) % MRI_RING_SIZE;
        const uint32_t start_offset = st.ring_count - cap;
        bool first_frame = true;
        for (uint32_t i = start_offset; i < st.ring_count; ++i) {
            const auto & fr = st.ring[(oldest + i) % MRI_RING_SIZE];
            if (fr.seq <= since_seq) {
                continue;
            }
            if (!first_frame) out.push_back(',');
            first_frame = false;
            std::snprintf(num, sizeof(num), "{\"seq\":%llu,\"e\":[", (unsigned long long) fr.seq);
            out += num;
            for (uint32_t l = 0; l < nl; ++l) {
                if (l > 0) out.push_back(',');
                out.push_back('[');
                const size_t fbase = (size_t) l * (size_t) tk;
                for (uint32_t k = 0; k < tk; ++k) {
                    if (k > 0) out.push_back(',');
                    std::snprintf(num, sizeof(num), "%u", (unsigned) fr.experts[fbase + k]);
                    out += num;
                }
                out.push_back(']');
            }
            out += "],\"w\":[";
            for (uint32_t l = 0; l < nl; ++l) {
                if (l > 0) out.push_back(',');
                out.push_back('[');
                const size_t fbase = (size_t) l * (size_t) tk;
                for (uint32_t k = 0; k < tk; ++k) {
                    if (k > 0) out.push_back(',');
                    std::snprintf(num, sizeof(num), "%u", (unsigned) fr.weights_q[fbase + k]);
                    out += num;
                }
                out.push_back(']');
            }
            out += "]}";
        }
    }
    out += "]}";

    char * res = (char *) std::malloc(out.size() + 1);
    if (res) {
        std::memcpy(res, out.data(), out.size() + 1);
    }
    return res;
}

void llama_moe_mri_free_str(char * s) {
    std::free(s);
}

} // extern "C"
