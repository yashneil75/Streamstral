#include "model-adapter.h"

#include "llama-hparams.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace llama_ssd {

namespace {

bool has_nonuniform_ff_exp(const llama_hparams & hparams, uint32_t first_layer, uint32_t step = 1,
        uint32_t max_layers = std::numeric_limits<uint32_t>::max()) noexcept {
    const uint32_t total = std::min<uint32_t>(hparams.n_layer_all(), max_layers);
    const uint32_t limit = std::min<uint32_t>(total, uint32_t(hparams.n_ff_exp_arr.size()));
    if (step == 0) {
        return first_layer < limit;
    }
    uint32_t expected = 0;
    for (uint32_t il = first_layer; il < limit; ++il) {
        if (step > 1 && (il + 1) % step != 0) { continue; }
        const uint32_t ff = hparams.n_ff_exp_arr[il] ? hparams.n_ff_exp_arr[il] : hparams.n_ff_exp;
        if (ff == 0) { continue; }
        if (expected == 0) {
            expected = ff;
        } else if (ff != expected) {
            return true;
        }
    }
    return false;
}

bool has_nonuniform_ff(const llama_hparams & hparams) noexcept {
    const uint32_t limit = std::min<uint32_t>(hparams.n_layer_all(), uint32_t(hparams.n_ff_arr.size()));
    uint32_t expected = 0;
    for (uint32_t il = 0; il < limit; ++il) {
        const uint32_t ff = hparams.n_ff_arr[il];
        if (ff == 0) { continue; }
        if (expected == 0) {
            expected = ff;
        } else if (ff != expected) {
            return true;
        }
    }
    return false;
}

bool valid_expert_bias(const ggml_tensor * bias, int64_t rows, int64_t experts) noexcept {
    if (!bias) { return false; }
    const bool float_type = bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16 || bias->type == GGML_TYPE_BF16;
    return float_type && ggml_is_contiguous(bias) && ggml_is_matrix(bias) &&
        bias->ne[0] == rows && bias->ne[1] == experts;
}

bool valid_expert_scale(const ggml_tensor * scale, int64_t experts) noexcept {
    if (!scale) { return true; }
    const bool float_type = scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_F16 || scale->type == GGML_TYPE_BF16;
    return float_type && ggml_is_contiguous(scale) && ggml_n_dims(scale) == 1 && scale->ne[0] == experts;
}

} // namespace

expert_requirements describe_experts(
        llm_arch architecture, const llama_hparams & hparams, int layer) noexcept {
    switch (architecture) {
        case LLM_ARCH_ERGO:
            return {expert_quantization::executor_checked, expert_activation::relu_sqr, 0.0f, false, true};
        case LLM_ARCH_NEMOTRON_H_MOE:
            return {expert_quantization::executor_checked, expert_activation::relu_sqr, 0.0f, false, false};
        case LLM_ARCH_NEMOCHONK:
            // the squared ReLU of a soft clamp: relu(L*tanh(x/L))^2
            return {expert_quantization::executor_checked, expert_activation::relu_sqr, hparams.relu_clamp, true, false};
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            if (has_nonuniform_ff_exp(hparams, 0)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::situ};
        case LLM_ARCH_RAON1_MINI:
            if (has_nonuniform_ff_exp(hparams, hparams.n_layer_dense_lead) ||
                    !std::isfinite(hparams.situ_beta) || hparams.situ_beta <= 0.0f ||
                    !std::isfinite(hparams.situ_linear_beta) || hparams.situ_linear_beta < 0.0f ||
                    ((hparams.n_layer_all() > 0 || layer >= 0) && hparams.situ_linear_beta <= 0.0f) ||
                    (layer >= 0 && uint32_t(layer) < hparams.n_layer_dense_lead)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::situ, 0.0f, false, false, false, false};
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
            return {expert_quantization::executor_checked, expert_activation::situ};
        case LLM_ARCH_DEEPSEEK41:
            return {expert_quantization::executor_checked, expert_activation::swiglu_clamp,
                layer >= 0 ? hparams.swiglu_clamp_exp[layer] : 0.0f, true, false};
        case LLM_ARCH_DEEPSEEK4:
            if (hparams.dsv4_hash_layer_count > 0) {
                return {};
            }
            [[fallthrough]];
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_MAPLE:
            if (layer >= 0) {
                const float limit = hparams.swiglu_clamp_exp[layer];
                if (!std::isfinite(limit) || limit > 1e-6f) {
                    return {expert_quantization::executor_checked, expert_activation::swiglu_clamp, limit, true, false};
                }
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_STEP35:
            if (layer >= 0) {
                const float limit = hparams.swiglu_clamp_exp[layer];
                if (!std::isfinite(limit) || limit > 1e-6f) {
                    return {expert_quantization::executor_checked, expert_activation::swiglu_post_clamp, limit, true, false};
                }
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_MINIMAX_M3:
            if (has_nonuniform_ff_exp(hparams, hparams.n_layer_dense_lead)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu_oai_moe, 7.0f, true, false};
        case LLM_ARCH_OPENAI_MOE:
            return {expert_quantization::executor_checked, expert_activation::swiglu_oai_moe, 7.0f, true, false, true, false};
        case LLM_ARCH_LLAMA4:
            if (hparams.n_moe_layer_step == 0) {
                if (layer >= 0 || hparams.n_layer_all() > 0) {
                    return {};
                }
            } else if (layer >= 0 && (uint32_t(layer) + 1) % hparams.n_moe_layer_step != 0) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false, false, true, true};
        case LLM_ARCH_GRANITE_SWA:
            if (has_nonuniform_ff(hparams)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_MINIMAX_01:
            if (has_nonuniform_ff(hparams)) {
                return {};
            }
            // MiniMax-01 marks ffn_gate_exps optional and has no merged gate_up layout; ungated layers stay refused.
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false, false, false};
        case LLM_ARCH_CLOVER_MOE:
            if (has_nonuniform_ff_exp(hparams, 0)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_METIS16:
            if (hparams.n_layer_all() > 0 || hparams.metis_n_pass > 0 || layer >= 0) {
                if (hparams.metis_n_pass == 0 || hparams.n_layer == 0 ||
                        hparams.n_layer % hparams.metis_n_pass != 0 ||
                        (hparams.n_layer_all() > 0 && hparams.moe_latent_size == 0)) {
                    return {};
                }
                const uint32_t n_phys = hparams.n_layer / hparams.metis_n_pass;
                if ((layer >= 0 && uint32_t(layer) >= n_phys) ||
                        has_nonuniform_ff_exp(hparams, 0, 1, n_phys)) {
                    return {};
                }
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_XING4_0:
            if (has_nonuniform_ff_exp(hparams, hparams.n_layer_dense_lead) ||
                    (layer >= 0 && uint32_t(layer) < hparams.n_layer_dense_lead)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_GROVEMOE:
            if (hparams.n_layer_all() > 0 || hparams.n_expert > 0 ||
                    hparams.n_expert_used > 0 || hparams.n_group_experts > 0) {
                if (hparams.n_expert == 0 || hparams.n_expert_used == 0 ||
                        hparams.n_group_experts == 0 || hparams.n_expert % hparams.n_group_experts != 0) {
                    return {};
                }
                if (hparams.n_ff_exp == 0) {
                    const uint32_t ff = hparams.n_ff_arr[0];
                    if (has_nonuniform_ff(hparams) || ff == 0 || ff % hparams.n_expert_used != 0) {
                        return {};
                    }
                }
            }
            // Stream primary separate ffn_{up,gate,down}_exps; secondary ffn_*_chexps remain resident on the graph path.
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false, false, false};
        case LLM_ARCH_MELLUM:
            if (hparams.n_layer_all() > 0) {
                if (hparams.n_expert == 0 || hparams.n_expert_used == 0) {
                    return {};
                }
                if (hparams.n_ff_exp == 0) {
                    const uint32_t ff = hparams.n_ff_arr[0];
                    if (ff == 0 || ff % hparams.n_expert_used != 0) {
                        return {};
                    }
                }
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_MAION_CODER:
            if (has_nonuniform_ff_exp(hparams, 0, hparams.n_moe_layer_step)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_BEAM:
        case LLM_ARCH_K2_HORIZON:
            if (has_nonuniform_ff_exp(hparams, hparams.n_layer_dense_lead)) {
                return {};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GROK:
            return {expert_quantization::executor_checked, expert_activation::geglu, 0.0f, false, false};
        case LLM_ARCH_SMALLTHINKER:
            return {expert_quantization::executor_checked, expert_activation::reglu, 0.0f, false, false};
        case LLM_ARCH_MUSE_SPARK:
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, true};
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_RND1:
        case LLM_ARCH_ZAYA1:
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        default:
            return {};
    }
}

namespace {

bool contiguous_experts(const expert_inputs & in, bool ungated, bool require_post_norm,
        bool allow_merged_gate_up, bool require_expert_bias) noexcept {
    if (!in.down || !ggml_is_contiguous(in.down) || in.down->ne[3] != 1 || in.down->ne[1] != in.n_embd) {
        return false;
    }
    if (in.gate_up) {
        if (ungated || !allow_merged_gate_up || require_expert_bias || in.up || in.gate || in.gate_scale) { return false; }
        if (!valid_expert_scale(in.up_scale, in.down->ne[2]) || !valid_expert_scale(in.down_scale, in.down->ne[2])) {
            return false;
        }
        return ggml_is_contiguous(in.gate_up) && in.gate_up->ne[3] == 1 &&
            in.gate_up->ne[0] > 0 && in.gate_up->ne[1] > 0 && in.gate_up->ne[2] > 0 &&
            in.gate_up->ne[0] == in.n_embd && (in.gate_up->ne[1] % 2) == 0 &&
            in.gate_up->ne[1] / 2 == in.down->ne[0] && in.gate_up->ne[2] == in.down->ne[2];
    }
    if (!in.up) { return false; }
    if (ungated) {
        if (in.gate || in.gate_scale || require_expert_bias || (require_post_norm && !in.post_norm)) { return false; }
        if (in.post_norm && (in.post_norm->ne[0] != in.n_embd ||
                in.post_norm->ne[1] != in.up->ne[2] || !ggml_is_matrix(in.post_norm))) { return false; }
    } else if (!in.gate || !ggml_is_contiguous(in.gate) || !ggml_are_same_shape(in.up, in.gate)) {
        return false;
    }
    if (!ggml_is_contiguous(in.up) || in.up->ne[3] != 1 ||
            in.down->ne[0] != in.up->ne[1] || in.up->ne[0] != in.n_embd ||
            in.down->ne[2] != in.up->ne[2]) {
        return false;
    }
    if (!valid_expert_scale(in.up_scale, in.up->ne[2]) ||
            (!ungated && !valid_expert_scale(in.gate_scale, in.gate->ne[2])) ||
            !valid_expert_scale(in.down_scale, in.down->ne[2])) {
        return false;
    }
    if (require_expert_bias && (
            !valid_expert_bias(in.up_bias, in.up->ne[1], in.up->ne[2]) ||
            !valid_expert_bias(in.gate_bias, in.gate->ne[1], in.gate->ne[2]) ||
            !valid_expert_bias(in.down_bias, in.down->ne[1], in.down->ne[2]))) {
        return false;
    }
    return true;
}

bool has_extra_parameters(const expert_inputs & in, bool allow_expert_bias, bool allow_weight_before_ffn) noexcept {
    const bool has_expert_bias = in.up_bias || in.gate_bias || in.down_bias;
    return in.gate_up_bias ||
        (!allow_expert_bias && (in.gate_input_bias || has_expert_bias)) ||
        (in.weight_before_ffn && (!allow_weight_before_ffn || has_expert_bias || in.post_norm != nullptr));
}

expert_refusal first_refusal(const expert_requirements & requirements, const expert_inputs & in) noexcept {
    if (requirements.quantization == expert_quantization::unsupported ||
            requirements.activation == expert_activation::unsupported) {
        return expert_refusal::unsupported_model;
    }
    if (!in.backend_available || !in.runtime_available) { return expert_refusal::no_executor; }
    if (!contiguous_experts(in, requirements.activation == expert_activation::relu_sqr,
            requirements.require_post_norm, requirements.allow_merged_gate_up,
            requirements.require_expert_bias)) { return expert_refusal::layout; }
    if (has_extra_parameters(in, requirements.require_expert_bias, requirements.allow_weight_before_ffn)) {
        return expert_refusal::extra_parameters;
    }
    if (in.has_lora) { return expert_refusal::lora; }
    if (!in.gate_matches_model) { return expert_refusal::incompatible_gate; }
    if (requirements.finite_clamp && !(std::isfinite(requirements.clamp) && requirements.clamp > 1e-6f)) {
        return expert_refusal::invalid_clamp;
    }
    if (requirements.require_post_norm && !in.post_norm) { return expert_refusal::missing_post_norm; }
    return expert_refusal::none;
}

} // namespace

expert_validation validate_experts(const expert_requirements & requirements, const expert_inputs & in) noexcept {
    const expert_refusal refusal = first_refusal(requirements, in);
    if (refusal != expert_refusal::none) { return {refusal, {}}; }
    return {expert_refusal::none, {requirements.activation, requirements.clamp, in.post_norm != nullptr,
        in.post_norm_eps, in.routed_scale == 0.0f ? 1.0f : in.routed_scale,
        in.up_bias != nullptr || in.gate_bias != nullptr || in.down_bias != nullptr,
        in.weight_before_ffn}};
}

std::string describe_refusal(expert_refusal refusal) {
    switch (refusal) {
        case expert_refusal::none: return {};
        case expert_refusal::unsupported_model: return "this model architecture has no SSD expert support";
        case expert_refusal::no_executor: return "the CPU backend or the SSD runtime is unavailable";
        case expert_refusal::layout:
            return "routed experts must be contiguous separate up/gate/down tensors or merged gate_up/down tensors with matching shapes";
        case expert_refusal::extra_parameters:
            return "routed experts with unsupported biases, invalid scales, or weights applied before the layer are not supported";
        case expert_refusal::lora: return "LoRA adapters are not supported with SSD experts";
        case expert_refusal::incompatible_gate: return "routed expert activation does not match the model";
        case expert_refusal::invalid_clamp: return "the model's SwiGLU clamp must be finite and positive";
        case expert_refusal::missing_post_norm: return "this model requires a normalization tensor after its experts";
    }
    return "unknown expert refusal";
}

} // namespace llama_ssd
