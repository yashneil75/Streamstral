#pragma once

#include "llama.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-vocab.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_model_loader;
class llama_dense_homes;
class llama_expert_homes;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_0_8B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_10B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_456B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A3B,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_816B_A42B,
    LLM_TYPE_17B_16E, // llama4 Scout
    LLM_TYPE_17B_128E, // llama4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_12B_A2_5B,
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_24B_A2B, // lfm2moe
    LLM_TYPE_26B_A4B, // Gemma4
    LLM_TYPE_29B_A4B, // Raon-1 mini
    LLM_TYPE_30B_A3B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_118B_A8B,  // Laguna-S.2
    LLM_TYPE_120B_A12B, // Nemotron 3 Super
    LLM_TYPE_122B_A10B, // Qwen3.5
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_235B_A22B,
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_397B_A17B, // Qwen3.5
    LLM_TYPE_428B_A23B, // MiniMax M3
    LLM_TYPE_744B_A40B, // GLM-5
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
    LLM_TYPE_7_9B_A1_3B,
    LLM_TYPE_124B_A5_1B,
    LLM_TYPE_2_8T_A50B,
    LLM_TYPE_685B_A37B,
    LLM_TYPE_320B_A18B,
    LLM_TYPE_288B_A19B, // dots3note
    LLM_TYPE_78B_A3_5B, // Kolibri1
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type);

struct llama_layer_posnet {
    // resnet
    struct ggml_tensor * norm1   = nullptr;
    struct ggml_tensor * norm1_b = nullptr;

    struct ggml_tensor * conv1   = nullptr;
    struct ggml_tensor * conv1_b = nullptr;

    struct ggml_tensor * norm2   = nullptr;
    struct ggml_tensor * norm2_b = nullptr;

    struct ggml_tensor * conv2   = nullptr;
    struct ggml_tensor * conv2_b = nullptr;

    // attention
    struct ggml_tensor * attn_norm   = nullptr;
    struct ggml_tensor * attn_norm_b = nullptr;

    struct ggml_tensor * attn_q   = nullptr;
    struct ggml_tensor * attn_q_b = nullptr;

    struct ggml_tensor * attn_k   = nullptr;
    struct ggml_tensor * attn_k_b = nullptr;

    struct ggml_tensor * attn_v   = nullptr;
    struct ggml_tensor * attn_v_b = nullptr;

    struct ggml_tensor * attn_o   = nullptr;
    struct ggml_tensor * attn_o_b = nullptr;

    // normalize
    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;
};

struct llama_layer_convnext {
    struct ggml_tensor * dw   = nullptr;
    struct ggml_tensor * dw_b = nullptr;

    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;

    struct ggml_tensor * pw1   = nullptr;
    struct ggml_tensor * pw1_b = nullptr;

    struct ggml_tensor * pw2   = nullptr;
    struct ggml_tensor * pw2_b = nullptr;

    struct ggml_tensor * gamma = nullptr;
};

struct llama_layer_shortconv {
    struct ggml_tensor * in_proj  = nullptr;
    struct ggml_tensor * conv     = nullptr;
    struct ggml_tensor * out_proj = nullptr;
};

struct llama_layer_zaya1 {
    struct ggml_tensor * cca_conv_grp   = nullptr;
    struct ggml_tensor * cca_conv_grp_b = nullptr;
    struct ggml_tensor * cca_temp       = nullptr;

    struct ggml_tensor * attn_res_hs = nullptr;
    struct ggml_tensor * ffn_res_hs  = nullptr;

    struct ggml_tensor * router_eda   = nullptr;
    struct ggml_tensor * router_norm  = nullptr;
    struct ggml_tensor * router_fc1   = nullptr;
    struct ggml_tensor * router_fc1_b = nullptr;
    struct ggml_tensor * router_fc2   = nullptr;
    struct ggml_tensor * router_fc2_b = nullptr;
    struct ggml_tensor * router_out   = nullptr;
};

struct llama_layer_nextn {
    struct ggml_tensor * eh_proj          = nullptr;
    struct ggml_tensor * embed_tokens     = nullptr;
    struct ggml_tensor * enorm            = nullptr;
    struct ggml_tensor * hnorm            = nullptr;
    struct ggml_tensor * shared_head_head = nullptr;
    struct ggml_tensor * shared_head_norm = nullptr;

    // qwen4exp: the head's own final hyper-connection mixer
    struct ggml_tensor * hc_head_norm     = nullptr;
    struct ggml_tensor * hc_head_down     = nullptr;
    struct ggml_tensor * hc_head_up       = nullptr;
};

struct llama_layer {
    ggml_tensor * index_q_proj = nullptr;
    ggml_tensor * index_k_proj = nullptr;
    ggml_tensor * index_q_norm = nullptr;
    ggml_tensor * index_k_norm = nullptr;

    ggml_tensor * hc_attn_down_inject = nullptr;
    ggml_tensor * hc_ffn_down_inject = nullptr;
    ggml_tensor * wqkv_z = nullptr;
    ggml_tensor * ssm_beta_alpha_cat = nullptr;
    ggml_tensor * hc_attn_down = nullptr;
    ggml_tensor * hc_attn_inject = nullptr;
    ggml_tensor * hc_attn_norm = nullptr;
    ggml_tensor * hc_attn_up = nullptr;
    ggml_tensor * hc_ffn_down = nullptr;
    ggml_tensor * hc_ffn_inject = nullptr;
    ggml_tensor * hc_ffn_norm = nullptr;
    ggml_tensor * hc_ffn_up = nullptr;
    ggml_tensor * ple_conv1d = nullptr;
    ggml_tensor * ple_key = nullptr;
    ggml_tensor * ple_norm_conv = nullptr;
    ggml_tensor * ple_norm_key = nullptr;
    ggml_tensor * ple_norm_query = nullptr;
    ggml_tensor * ple_value = nullptr;

    // normalization
    struct ggml_tensor * attn_norm       = nullptr;
    struct ggml_tensor * attn_norm_b     = nullptr;
    struct ggml_tensor * attn_norm_2     = nullptr;
    struct ggml_tensor * attn_norm_2_b   = nullptr;
    struct ggml_tensor * attn_q_norm     = nullptr;
    struct ggml_tensor * attn_q_norm_b   = nullptr;
    struct ggml_tensor * attn_k_norm     = nullptr;
    struct ggml_tensor * attn_k_norm_b   = nullptr;
    struct ggml_tensor * attn_out_norm   = nullptr;
    struct ggml_tensor * attn_out_norm_b = nullptr;
    struct ggml_tensor * attn_q_a_norm   = nullptr;
    struct ggml_tensor * attn_kv_a_norm  = nullptr;
    struct ggml_tensor * attn_sub_norm   = nullptr;
    struct ggml_tensor * attn_post_norm  = nullptr;
    struct ggml_tensor * ffn_sub_norm    = nullptr;
    struct ggml_tensor * attn_norm_cross = nullptr;
    struct ggml_tensor * attn_norm_enc   = nullptr;
    struct ggml_tensor * ssm_norm        = nullptr;
    struct ggml_tensor * ssm_dt_norm     = nullptr;
    struct ggml_tensor * ssm_b_norm      = nullptr;
    struct ggml_tensor * ssm_c_norm      = nullptr;

    // attention
    struct ggml_tensor * wq        = nullptr;
    struct ggml_tensor * wk        = nullptr;
    struct ggml_tensor * wv        = nullptr;
    struct ggml_tensor * wo        = nullptr;
    struct ggml_tensor * wqkv      = nullptr;
    struct ggml_tensor * wq_a      = nullptr;
    struct ggml_tensor * wq_b      = nullptr;
    struct ggml_tensor * wkv_a_mqa = nullptr;
    struct ggml_tensor * wkv_b     = nullptr;
    struct ggml_tensor * wk_b      = nullptr;
    struct ggml_tensor * wv_b      = nullptr;
    struct ggml_tensor * wqkv_b    = nullptr;
    struct ggml_tensor * wo_b      = nullptr;
    struct ggml_tensor * wq_cross  = nullptr;
    struct ggml_tensor * wk_cross  = nullptr;
    struct ggml_tensor * wv_cross  = nullptr;
    struct ggml_tensor * wo_cross  = nullptr;
    struct ggml_tensor * wq_enc    = nullptr;
    struct ggml_tensor * wk_enc    = nullptr;
    struct ggml_tensor * wv_enc    = nullptr;
    struct ggml_tensor * wo_enc    = nullptr;
    struct ggml_tensor * wqkv_gate   = nullptr;
    struct ggml_tensor * wqkv_gate_b = nullptr;
    struct ggml_tensor * attn_v_gate   = nullptr;
    struct ggml_tensor * attn_v_gate_b = nullptr;
    struct ggml_tensor * attn_v_exps   = nullptr;

    // relative position bias
    struct ggml_tensor * attn_rel_b       = nullptr;
    struct ggml_tensor * attn_rel_b_enc   = nullptr;
    struct ggml_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct ggml_tensor * ffn_norm         = nullptr;
    struct ggml_tensor * ffn_norm_b       = nullptr;
    struct ggml_tensor * ffn_post_norm    = nullptr;
    struct ggml_tensor * ffn_post_norm_1  = nullptr; // gemma4
    struct ggml_tensor * ffn_post_norm_2  = nullptr; // gemma4
    struct ggml_tensor * ffn_pre_norm_2   = nullptr; // gemma4
    struct ggml_tensor * layer_out_norm   = nullptr;
    struct ggml_tensor * layer_out_norm_b = nullptr;
    struct ggml_tensor * ffn_norm_exps    = nullptr;
    struct ggml_tensor * ffn_norm_enc     = nullptr;

    // ff
    struct ggml_tensor * ffn_gate     = nullptr; // w1
    struct ggml_tensor * ffn_down     = nullptr; // w2
    struct ggml_tensor * ffn_up       = nullptr; // w3
    struct ggml_tensor * ffn_gate_enc = nullptr;
    struct ggml_tensor * ffn_down_enc = nullptr;
    struct ggml_tensor * ffn_up_enc   = nullptr;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp      = nullptr;
    struct ggml_tensor * ffn_gate_inp_s    = nullptr; // gemma4
    struct ggml_tensor * ffn_gate_exps     = nullptr;
    struct ggml_tensor * ffn_down_exps     = nullptr;
    struct ggml_tensor * ffn_up_exps       = nullptr;
    struct ggml_tensor * ffn_gate_up_exps  = nullptr;
    struct ggml_tensor * ffn_gate_inp_b    = nullptr;
    struct ggml_tensor * ffn_gate_exps_b   = nullptr;
    struct ggml_tensor * ffn_down_exps_b   = nullptr;
    struct ggml_tensor * ffn_up_exps_b     = nullptr;
    struct ggml_tensor * ffn_gate_up_exps_b = nullptr;

    // ff MoE per-expert scales (NVFP4 per-tensor scale2)
    struct ggml_tensor * ffn_gate_exps_s   = nullptr;
    struct ggml_tensor * ffn_down_exps_s   = nullptr;
    struct ggml_tensor * ffn_up_exps_s     = nullptr;

    // ff MoE latent proj
    struct ggml_tensor * ffn_latent_down = nullptr;
    struct ggml_tensor * ffn_latent_up   = nullptr;
    struct ggml_tensor * ffn_pre_exp_norm  = nullptr;
    struct ggml_tensor * ffn_post_exp_norm = nullptr;
    struct ggml_tensor * attn_resid_scale   = nullptr;
    struct ggml_tensor * attn_resid_scale_b = nullptr;
    struct ggml_tensor * ffn_resid_scale    = nullptr;
    struct ggml_tensor * ffn_resid_scale_b  = nullptr;
    struct ggml_tensor * ffn_post_shexp_norm = nullptr;
    struct ggml_tensor * attn_resid_alpha = nullptr;
    struct ggml_tensor * attn_resid_beta  = nullptr;
    struct ggml_tensor * ffn_resid_alpha  = nullptr;
    struct ggml_tensor * ffn_resid_beta   = nullptr;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp     = nullptr;
    struct ggml_tensor * ffn_down_shexp     = nullptr;
    struct ggml_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)
    struct ggml_tensor * ffn_gate_chexps     = nullptr;
    struct ggml_tensor * ffn_down_chexps     = nullptr;
    struct ggml_tensor * ffn_up_chexps       = nullptr;

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act    = nullptr;
    struct ggml_tensor * ffn_exp_probs_b = nullptr;

    // mamba proj
    struct ggml_tensor * ssm_in  = nullptr;
    struct ggml_tensor * ssm_x   = nullptr;
    struct ggml_tensor * ssm_dt  = nullptr;
    struct ggml_tensor * ssm_out = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_a      = nullptr;
    struct ggml_tensor * ssm_d      = nullptr;

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b = nullptr;
    struct ggml_tensor * ssm_dt_b     = nullptr;

    // qwen3next
    struct ggml_tensor * ssm_beta_alpha = nullptr;

    // qwen3.5
    struct ggml_tensor * ssm_alpha = nullptr;

    // rwkv
    struct ggml_tensor * time_mix_w1         = nullptr;
    struct ggml_tensor * time_mix_w2         = nullptr;
    struct ggml_tensor * time_mix_lerp_x     = nullptr;
    struct ggml_tensor * time_mix_lerp_w     = nullptr;
    struct ggml_tensor * time_mix_lerp_k     = nullptr;
    struct ggml_tensor * time_mix_lerp_v     = nullptr;
    struct ggml_tensor * time_mix_lerp_r     = nullptr;
    struct ggml_tensor * time_mix_lerp_g     = nullptr;
    struct ggml_tensor * time_mix_lerp_fused = nullptr;

    struct ggml_tensor * time_mix_first        = nullptr;
    struct ggml_tensor * time_mix_decay        = nullptr;
    struct ggml_tensor * time_mix_decay_w1     = nullptr;
    struct ggml_tensor * time_mix_decay_w2     = nullptr;
    struct ggml_tensor * time_mix_key          = nullptr;
    struct ggml_tensor * time_mix_key_b        = nullptr;
    struct ggml_tensor * time_mix_value        = nullptr;
    struct ggml_tensor * time_mix_value_b      = nullptr;
    struct ggml_tensor * time_mix_receptance   = nullptr;
    struct ggml_tensor * time_mix_receptance_b = nullptr;
    struct ggml_tensor * time_mix_gate         = nullptr;

    // rwkv7
    struct ggml_tensor * time_mix_w0         = nullptr;
    struct ggml_tensor * time_mix_a0         = nullptr;
    struct ggml_tensor * time_mix_a1         = nullptr;
    struct ggml_tensor * time_mix_a2         = nullptr;
    struct ggml_tensor * time_mix_v0         = nullptr;
    struct ggml_tensor * time_mix_v1         = nullptr;
    struct ggml_tensor * time_mix_v2         = nullptr;
    struct ggml_tensor * time_mix_g1         = nullptr;
    struct ggml_tensor * time_mix_g2         = nullptr;
    struct ggml_tensor * time_mix_k_k        = nullptr;
    struct ggml_tensor * time_mix_k_a        = nullptr;
    struct ggml_tensor * time_mix_r_k        = nullptr;

    struct ggml_tensor * time_mix_ln     = nullptr;
    struct ggml_tensor * time_mix_ln_b   = nullptr;
    struct ggml_tensor * time_mix_output = nullptr;

    struct ggml_tensor * channel_mix_lerp_k = nullptr;
    struct ggml_tensor * channel_mix_lerp_r = nullptr;

    struct ggml_tensor * channel_mix_key        = nullptr;
    struct ggml_tensor * channel_mix_receptance = nullptr;
    struct ggml_tensor * channel_mix_value      = nullptr;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    // bitnet scale
    struct ggml_tensor * wq_s       = nullptr;
    struct ggml_tensor * wk_s       = nullptr;
    struct ggml_tensor * wv_s       = nullptr;
    struct ggml_tensor * wo_s       = nullptr;
    struct ggml_tensor * wqkv_s     = nullptr;
    struct ggml_tensor * wqkv_gate_s = nullptr;
    struct ggml_tensor * ffn_gate_s = nullptr;
    struct ggml_tensor * ffn_up_s   = nullptr;
    struct ggml_tensor * ffn_down_s = nullptr;
    struct ggml_tensor * ffn_gate_shexp_s = nullptr;
    struct ggml_tensor * ffn_up_shexp_s   = nullptr;
    struct ggml_tensor * ffn_down_shexp_s = nullptr;
    struct ggml_tensor * ssm_in_s    = nullptr;
    struct ggml_tensor * ssm_out_s   = nullptr;
    struct ggml_tensor * ssm_alpha_s = nullptr;
    struct ggml_tensor * ssm_beta_s  = nullptr;

    // input scales
    struct ggml_tensor * wq_in_s            = nullptr;
    struct ggml_tensor * wk_in_s            = nullptr;
    struct ggml_tensor * wv_in_s            = nullptr;
    struct ggml_tensor * wo_in_s            = nullptr;
    struct ggml_tensor * wqkv_in_s          = nullptr;
    struct ggml_tensor * wqkv_gate_in_s     = nullptr;
    struct ggml_tensor * ffn_gate_in_s      = nullptr;
    struct ggml_tensor * ffn_up_in_s        = nullptr;
    struct ggml_tensor * ffn_down_in_s      = nullptr;
    struct ggml_tensor * ffn_gate_exps_in_s = nullptr;
    struct ggml_tensor * ffn_down_exps_in_s = nullptr;
    struct ggml_tensor * ffn_up_exps_in_s   = nullptr;
    struct ggml_tensor * ffn_gate_shexp_in_s= nullptr;
    struct ggml_tensor * ffn_up_shexp_in_s  = nullptr;
    struct ggml_tensor * ffn_down_shexp_in_s= nullptr;
    struct ggml_tensor * ssm_in_in_s        = nullptr;
    struct ggml_tensor * ssm_out_in_s       = nullptr;
    struct ggml_tensor * ssm_alpha_in_s     = nullptr;
    struct ggml_tensor * ssm_beta_in_s      = nullptr;

    // altup & laurel
    struct ggml_tensor * per_layer_inp_gate   = nullptr;
    struct ggml_tensor * per_layer_proj       = nullptr;
    struct ggml_tensor * per_layer_post_norm  = nullptr;
    struct ggml_tensor * altup_correct_coef   = nullptr;
    struct ggml_tensor * altup_correct_scale  = nullptr;
    struct ggml_tensor * altup_predict_coef   = nullptr;
    struct ggml_tensor * altup_router         = nullptr;
    struct ggml_tensor * altup_router_norm    = nullptr;
    struct ggml_tensor * laurel_l             = nullptr;
    struct ggml_tensor * laurel_r             = nullptr;
    struct ggml_tensor * laurel_post_norm     = nullptr;

    // openai-moe
    struct ggml_tensor * attn_sinks = nullptr;

    // cogvlm
    struct ggml_tensor * visexp_attn_wqkv = nullptr;
    struct ggml_tensor * visexp_attn_wo   = nullptr;
    struct ggml_tensor * visexp_ffn_gate  = nullptr;
    struct ggml_tensor * visexp_ffn_down  = nullptr;
    struct ggml_tensor * visexp_ffn_up    = nullptr;

    // xIELU activation parameters for Apertus
    struct ggml_tensor * ffn_act_alpha_n = nullptr;
    struct ggml_tensor * ffn_act_alpha_p = nullptr;
    struct ggml_tensor * ffn_act_beta    = nullptr;
    struct ggml_tensor * ffn_act_eps     = nullptr;

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct ggml_tensor * ssm_q_conv = nullptr;
    struct ggml_tensor * ssm_k_conv = nullptr;
    struct ggml_tensor * ssm_v_conv = nullptr;
    struct ggml_tensor * ssm_f_a    = nullptr;
    struct ggml_tensor * ssm_f_b    = nullptr;
    struct ggml_tensor * ssm_beta   = nullptr;
    struct ggml_tensor * ssm_rda    = nullptr; // raon1: write gate offset
    struct ggml_tensor * ssm_g_a    = nullptr;
    struct ggml_tensor * ssm_g_b    = nullptr;
    struct ggml_tensor * ssm_g           = nullptr; // full-rank KDA gate (replaces ssm_g_a/ssm_g_b)
    struct ggml_tensor * attn_res_score  = nullptr; // fused res_norm*res_proj, pre-attention
    struct ggml_tensor * ffn_res_score   = nullptr; // fused res_norm*res_proj, pre-FFN
    struct ggml_tensor * ffn_routed_down = nullptr; // latent MoE: n_embd -> n_expert_latent
    struct ggml_tensor * ffn_routed_up   = nullptr; // latent MoE: n_expert_latent -> n_embd
    struct ggml_tensor * ffn_routed_norm = nullptr;
    struct ggml_tensor * ssm_o_norm = nullptr;

    // DSA (deepseek sparse attention)
    struct ggml_tensor * indexer_q_norm   = nullptr;
    struct ggml_tensor * indexer_q_norm_b = nullptr;
    struct ggml_tensor * indexer_k_norm   = nullptr;
    struct ggml_tensor * indexer_k_norm_b = nullptr;
    struct ggml_tensor * indexer_proj     = nullptr;
    struct ggml_tensor * indexer_attn_k   = nullptr;
    struct ggml_tensor * indexer_attn_q_b = nullptr; // note: for lora a/b, not bias
    struct ggml_tensor * attn_ssmax_s     = nullptr;
    struct ggml_tensor * attn_ssmax_b     = nullptr;
    struct ggml_tensor * indexer_ssmax_s  = nullptr;
    struct ggml_tensor * indexer_ssmax_b  = nullptr;
    struct ggml_tensor * indexer_kpool_gate  = nullptr;
    struct ggml_tensor * indexer_kpool_ape   = nullptr;
    struct ggml_tensor * indexer_kpool_value = nullptr;

    // DeepSeek V4
    struct ggml_tensor * attn_kv_latent        = nullptr;
    struct ggml_tensor * attn_out_a            = nullptr;
    struct ggml_tensor * attn_out_b            = nullptr;
    struct ggml_tensor * attn_compress_ape     = nullptr;
    struct ggml_tensor * attn_compress_norm    = nullptr;
    struct ggml_tensor * attn_compress_kv      = nullptr;
    struct ggml_tensor * attn_compress_gate    = nullptr;
    struct ggml_tensor * indexer_compress_ape  = nullptr;
    struct ggml_tensor * indexer_compress_norm = nullptr;
    struct ggml_tensor * indexer_compress_kv   = nullptr;
    struct ggml_tensor * indexer_compress_gate = nullptr;
    struct ggml_tensor * hc_attn_base          = nullptr;
    struct ggml_tensor * hc_attn_fn            = nullptr;
    struct ggml_tensor * hc_attn_scale         = nullptr;
    struct ggml_tensor * hc_ffn_base           = nullptr;
    struct ggml_tensor * hc_ffn_fn             = nullptr;
    struct ggml_tensor * hc_ffn_scale          = nullptr;
    struct ggml_tensor * ffn_gate_tid2eid      = nullptr;

    // DeepSeek-V4.1 (upstream field names; attn_q_a_norm, wq_a/wq_b, wo_b, attn_sinks, hc_* and
    // indexer_* above are shared)
    struct ggml_tensor * wkv                = nullptr;
    struct ggml_tensor * wo_a               = nullptr;
    struct ggml_tensor * attn_kv_norm       = nullptr;
    struct ggml_tensor * attn_comp_wkv      = nullptr;
    struct ggml_tensor * attn_comp_wgate    = nullptr;
    struct ggml_tensor * attn_comp_norm     = nullptr;
    struct ggml_tensor * ffn_exp_probs_b_vl = nullptr;
    struct ggml_tensor * engram_embd        = nullptr;
    struct ggml_tensor * engram_wkv         = nullptr;
    struct ggml_tensor * engram_q           = nullptr;
    struct ggml_tensor * engram_k           = nullptr;
    struct ggml_tensor * engram_gate        = nullptr; // engram_q * engram_k, where a file stores their product
    struct ggml_tensor * engram_kv_b        = nullptr;
    struct ggml_tensor * engram_lookup_norm = nullptr;
    struct ggml_tensor * engram_pre_gamma   = nullptr;
    struct ggml_tensor * engram_hc_scale    = nullptr;

    // gemma4 layer output scale
    struct ggml_tensor * out_scale = nullptr;

    // DFlash2 local block convolutions and per-layer context mixing
    struct ggml_tensor * dflash_attn_conv_base  = nullptr;
    struct ggml_tensor * dflash_attn_conv_proj  = nullptr;
    struct ggml_tensor * dflash_ffn_conv_base   = nullptr;
    struct ggml_tensor * dflash_ffn_conv_proj   = nullptr;
    struct ggml_tensor * dflash_ctx_mix         = nullptr;
    struct ggml_tensor * dflash_ctx_norm        = nullptr;
    struct ggml_tensor * dflash_wk_ctx          = nullptr;
    struct ggml_tensor * dflash_wv_ctx          = nullptr;
    struct ggml_tensor * dflash_attn_k_ctx_norm = nullptr;

    // inkling2
    struct ggml_tensor * attn_rel         = nullptr;
    struct ggml_tensor * attn_rel_bias    = nullptr;
    struct ggml_tensor * attn_q_clip      = nullptr;
    struct ggml_tensor * attn_rel_clip    = nullptr;
    struct ggml_tensor * attn_sink_proj   = nullptr;
    struct ggml_tensor * attn_q_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_inp_norm  = nullptr;
    struct ggml_tensor * attn_v_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_conv      = nullptr;
    struct ggml_tensor * attn_v_conv      = nullptr;
    struct ggml_tensor * attn_k_conv_proj = nullptr;
    struct ggml_tensor * attn_v_conv_proj = nullptr;
    struct ggml_tensor * attn_post_conv   = nullptr;
    struct ggml_tensor * attn_res_query   = nullptr;
    struct ggml_tensor * ffn_post_conv    = nullptr;
    struct ggml_tensor * ffn_res_query    = nullptr;

    // metis16 per-pass hyper-connection mixes, attention pass LoRA, expert route embeddings
    struct ggml_tensor * hc_attn_mix         = nullptr;
    struct ggml_tensor * hc_moe_read         = nullptr; // nemochonk: the router input, read before the mixer
    struct ggml_tensor * hc_attn_read        = nullptr;
    struct ggml_tensor * hc_attn_write       = nullptr;
    struct ggml_tensor * hc_ffn_mix          = nullptr;
    struct ggml_tensor * hc_ffn_read         = nullptr;
    struct ggml_tensor * hc_ffn_write        = nullptr;
    struct ggml_tensor * attn_pass_lora_down = nullptr;
    struct ggml_tensor * attn_pass_lora_up   = nullptr;
    struct ggml_tensor * attn_pass_gate      = nullptr;
    struct ggml_tensor * ffn_exp_embd        = nullptr;

    struct llama_layer_posnet posnet;

    struct llama_layer_convnext convnext;

    struct llama_layer_shortconv shortconv;

    struct llama_layer_zaya1 zaya1;

    struct llama_layer_nextn nextn;
};

struct llama_device {
    bool is_meta;

    ggml_backend_dev_t dev;
};

struct llama_meta_device_get_split_state_userdata {
    size_t                     n_devices;
    const struct llama_model * model;
};

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata);

struct llama_ple_region {
    std::string path;
    size_t file_idx = 0;
    size_t offs     = 0;
    size_t bytes    = 0;
    const void * data = nullptr;
};

// Hash one token `tok` and its oldest-first predecessors into `hp.ple_n_heads` PLE table row indices.
// An EOS or negative entry in the predecessor window resets all earlier positions to EOS; `tok` itself does not.
void llama_hash_ple_ngram_rows(
        const llama_hparams & hp,
        llama_token           tok,
        const llama_token   * prev_oldest_first,
        size_t                n_prev_avail,
        int32_t             * out_rows);

struct llama_model {
    ggml_tensor * hc_head_norm = nullptr;
    ggml_tensor * hc_head_down = nullptr;
    ggml_tensor * hc_head_up = nullptr;
    void prefetch_ple_rows(const int32_t * rows, size_t count) const;

    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";
    std::string mtp_override; // validated replacement for the embedded draft block, also used by SSD reads

    llama_hparams hparams = {};
    llama_vocab   vocab;

    // for classifier models
    std::vector<std::string> classifier_labels;

    struct ggml_tensor * tok_embd   = nullptr;
    struct ggml_tensor * type_embd  = nullptr;
    struct ggml_tensor * pos_embd   = nullptr;
    struct ggml_tensor * tok_norm   = nullptr;
    struct ggml_tensor * tok_norm_b = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_res_score = nullptr; // kimi-k3: final cross-layer residual mix
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    struct ggml_tensor * output_b        = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // External MTP assistant projections (e.g. gemma4-assistant).
    struct ggml_tensor * nextn_proj_pre  = nullptr;
    struct ggml_tensor * nextn_proj_post = nullptr;

    // DFlash/DFlash2/DSpark feature fusion, selector, and semi-autoregressive heads.
    struct ggml_tensor * fc                      = nullptr;
    struct ggml_tensor * d2t                     = nullptr;
    struct ggml_tensor * dflash_selector_prev    = nullptr;
    struct ggml_tensor * dflash_selector_next    = nullptr;
    struct ggml_tensor * dflash_selector_hidden  = nullptr;
    struct ggml_tensor * dspark_markov_w1        = nullptr;
    struct ggml_tensor * dspark_markov_w2        = nullptr;
    struct ggml_tensor * dspark_markov_w2_b      = nullptr;
    struct ggml_tensor * dspark_conf_proj        = nullptr;
    struct ggml_tensor * dspark_conf_proj_b      = nullptr;
    struct ggml_tensor * dspark_mask_embd        = nullptr;
    struct ggml_tensor * dspark_joint_proj       = nullptr;
    struct ggml_tensor * dspark_joint_proj_b     = nullptr;
    struct ggml_tensor * dspark_markov_ctx_mix   = nullptr;
    struct ggml_tensor * dspark_markov_ctx_norm  = nullptr;

    // Target-model hidden-state indices consumed by a paired draft model.
    std::vector<int32_t> target_layer_ids;

    // classifier
    struct ggml_tensor * cls       = nullptr;
    struct ggml_tensor * cls_b     = nullptr;
    struct ggml_tensor * cls_out   = nullptr;
    struct ggml_tensor * cls_out_b = nullptr;
    struct ggml_tensor * cls_norm  = nullptr;

    struct ggml_tensor * conv1d   = nullptr;
    struct ggml_tensor * conv1d_b = nullptr;

    // gemma3n altup
    struct ggml_tensor * altup_proj           = nullptr;
    struct ggml_tensor * altup_unembd_proj    = nullptr;
    struct ggml_tensor * per_layer_tok_embd   = nullptr;
    struct ggml_tensor * per_layer_model_proj = nullptr;
    struct ggml_tensor * per_layer_proj_norm  = nullptr;

    // DeepSeek V4 hyper-connection head
    struct ggml_tensor * hc_head_base  = nullptr;
    struct ggml_tensor * hc_head_fn    = nullptr;
    struct ggml_tensor * hc_head_read  = nullptr; // nemochonk: the output read of the streams
    struct ggml_tensor * hc_head_scale = nullptr;

    // zaya1
    struct ggml_tensor * res_scale_in   = nullptr;
    struct ggml_tensor * res_scale_in_b = nullptr;

    // metis16 hyper-connection stream embeddings, depth memory and continuation head
    struct ggml_tensor * stream_embd             = nullptr;
    struct ggml_tensor * depth_mem_state_write   = nullptr;
    struct ggml_tensor * depth_mem_meta_write    = nullptr;
    struct ggml_tensor * depth_mem_entry_bias    = nullptr;
    struct ggml_tensor * depth_mem_query         = nullptr;
    struct ggml_tensor * depth_mem_query_b       = nullptr;
    struct ggml_tensor * depth_mem_key           = nullptr;
    struct ggml_tensor * depth_mem_key_b         = nullptr;
    struct ggml_tensor * depth_mem_value         = nullptr;
    struct ggml_tensor * depth_mem_value_b       = nullptr;
    struct ggml_tensor * depth_mem_out           = nullptr;
    struct ggml_tensor * depth_mem_out_b         = nullptr;
    struct ggml_tensor * depth_mem_route_state   = nullptr;
    struct ggml_tensor * depth_mem_route_retr    = nullptr;
    struct ggml_tensor * depth_mem_route_diff    = nullptr;
    struct ggml_tensor * depth_mem_route_hist    = nullptr;
    struct ggml_tensor * depth_mem_route_b       = nullptr;
    struct ggml_tensor * depth_mem_stream_gate   = nullptr;
    struct ggml_tensor * depth_mem_stream_gate_b = nullptr;
    struct ggml_tensor * cont_hidden_state       = nullptr;
    struct ggml_tensor * cont_hidden_retr        = nullptr;
    struct ggml_tensor * cont_hidden_diff        = nullptr;
    struct ggml_tensor * cont_hidden_route       = nullptr;
    struct ggml_tensor * cont_hidden_b           = nullptr;
    struct ggml_tensor * cont_output             = nullptr;
    struct ggml_tensor * cont_output_b           = nullptr;
    uint32_t             metis_n_layer_phys      = 0;

    // inkling2 / inkling2_loop
    struct ggml_tensor * output_res_query = nullptr;

    enum {
        INKLING2_LOOP_CTRL_Q,
        INKLING2_LOOP_CTRL_K,
        INKLING2_LOOP_CTRL_V,
        INKLING2_LOOP_CTRL_FFN,
        INKLING2_LOOP_CTRL_COUNT,
    };

    struct inkling2_loop_layer {
        struct ggml_tensor * msg_query = nullptr;
        struct ggml_tensor * ctrl_down[INKLING2_LOOP_CTRL_COUNT]   = {};
        struct ggml_tensor * ctrl_gain[INKLING2_LOOP_CTRL_COUNT]   = {};
        struct ggml_tensor * ctrl_forget[INKLING2_LOOP_CTRL_COUNT] = {};
    };

    int      inkling2_n_phys     = 0;
    uint32_t inkling2_core_start = 0;
    uint32_t inkling2_core_end   = 0;
    uint32_t inkling2_n_passes   = 0;
    uint32_t inkling2_gate_rank  = 0;
    bool     inkling2_varying    = false;

    std::vector<inkling2_loop_layer> inkling2_loop_layers;

    int inkling2_layer_phys(int il) const {
        return il < inkling2_n_phys ? il : (int) inkling2_core_start + (il - inkling2_n_phys) % (int) (inkling2_core_end - inkling2_core_start);
    }

    // DeepSeek-V4.1 engram hash constants (upstream keeps these on its per-model class)
    uint32_t              engram_n_layer = 0;
    bool                  engram_ple_layout = false; // ple.* keys, one per_layer_token_embd, engram_gate
    uint32_t              engram_pad_id  = 0;
    uint32_t              engram_compressed_vocab_size = 0;
    std::vector<uint64_t> engram_multipliers; // [n_engram_layer * max_ngram_size]
    std::vector<uint64_t> engram_primes;      // [n_engram_layer * (max_ngram_size - 1) * n_head]
    std::vector<uint64_t> engram_offsets;     // same layout as engram_primes
    std::vector<uint64_t> engram_rows;        // encoded table rows per engram layer
    std::vector<int32_t>  engram_token_map;   // token id -> compressed id

    // index of layer il among the engram layers, or -1
    int engram_index(int il) const {
        for (uint32_t e = 0; e < engram_n_layer; ++e) {
            if (hparams.engram_layer_ids[e] == (uint32_t) il) {
                return (int) e;
            }
        }
        return -1;
    }

    std::vector<llama_layer> layers;

    //Dense linear projections for SentenceTransformers models like embeddinggemma
    // For Sentence Transformers models structure see
    // https://sbert.net/docs/sentence_transformer/usage/custom_models.html#structure-of-sentence-transformer-models
    struct ggml_tensor * dense_2_out_layers   = nullptr;
    struct ggml_tensor * dense_2_out_layers_b = nullptr;
    struct ggml_tensor * dense_3_out_layers   = nullptr;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // list of devices used in this model
    std::vector<llama_device> devices;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    // for keeping track of associated LoRA adapters
    std::unordered_set<llama_adapter_lora *> loras;

    // statically allocated context for assigning
    struct llama_meta_device_get_split_state_userdata get_split_state_ud;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit llama_model(const struct llama_model_params & params);
    ~llama_model();

    void load_stats  (llama_model_loader & ml);
    void load_arch   (llama_model_loader & ml);
    void load_hparams(llama_model_loader & ml);
    void drop_nextn_blocks(llama_model_loader & ml); // after load_hparams, to run the model, not to rewrite its file
    void keep_nextn_blocks(llama_model_loader & ml); // in its place, for a model that drafts with its MTP head
    void load_vocab  (llama_model_loader & ml);
    bool load_tensors(llama_model_loader & ml); // returns false if cancelled by progress_callback

    void drop_expert_mmap_pages_after_prompt() const;

    // whether a weight's bytes are the model's file mapping (mmap): reading them brings file pages into the page cache
    bool file_mapped(const ggml_tensor * t) const;

    // the layers' matrices an SSD context homes (llama_model_params::ssd_homes), nullptr when there are none
    llama_dense_homes * dense_homes() const;
    // deferred routed-expert layers an SSD context can elastically home on the GPU, nullptr when there are none
    llama_expert_homes * expert_homes() const;

    // lazily mapped per-layer embedding tables eligible for elastic background warming
    const std::vector<llama_ple_region> & ple_regions() const;
    bool drop_ple_pages(size_t region_idx, size_t rel_offs, size_t len) const;
    uint64_t ple_warmed_bytes(size_t region_idx) const;
    void set_ple_warmed_bytes(size_t region_idx, uint64_t bytes) const;
    size_t ple_rows_per_token() const noexcept;
    size_t compute_ple_rows_for_tokens(
            const llama_token * prev_tokens,
            size_t              n_prev,
            const llama_token * next_tokens,
            size_t              n_next,
            int32_t           * out_rows,
            size_t              out_cap) const;

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    size_t size() const; // file size
    size_t n_tensors() const;
    size_t n_devices() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const;
    llama_split_mode split_mode() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    float get_rope_freq_base (const llama_cparams & cparams, int il) const;
    float get_rope_freq_scale(const llama_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const llama_cparams & cparams, int il) const;

    // TODO: move this to new llm_arch_model_i interface
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const;

    // TODO: move this to new llm_arch_model_i interface
    ggml_cgraph * build_graph(const llm_graph_params & params) const;

private:
    llama_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

const char * llm_type_name(llm_type type);

// For internal test use
// TODO: remove
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
