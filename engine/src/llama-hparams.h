#pragma once

#include "llama.h"

#include <array>
#include <bitset>
#include <cassert>
#include <cmath>

// bump if necessary
#define LLAMA_MAX_LAYERS  512
#define LLAMA_MAX_EXPERTS 1024 // Kimi K3 uses 896 experts

enum llama_expert_gating_func_type {
    LLAMA_EXPERT_GATING_FUNC_TYPE_NONE           = 0,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX        = 1,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID        = 2,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3, // applied to the router weights instead of the logits
    LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS  = 4, // DeepSeek-V4.1: sqrt(softplus(logits))
};

enum llama_swa_type {
    LLAMA_SWA_TYPE_NONE      = 0,
    LLAMA_SWA_TYPE_STANDARD  = 1,
    LLAMA_SWA_TYPE_CHUNKED   = 2,
    LLAMA_SWA_TYPE_SYMMETRIC = 3,
};

struct llama_hparams_posnet {
    uint32_t n_embd;
    uint32_t n_layer;
};

struct llama_hparams_convnext {
    uint32_t n_embd;
    uint32_t n_layer;
};

#define LLAMA_MAX_PLE_NGRAM 8  // qwen4exp
#define LLAMA_MAX_PLE_HEADS 64 // qwen4exp

struct llama_hparams {
    bool vocab_only;
    bool no_alloc;
    bool rope_finetuned;
    bool use_par_res;
    bool swin_norm;

    uint32_t n_ctx_train; // context size the model was trained on
    uint32_t n_embd;
    uint32_t n_embd_inp_impl = 0;
    uint32_t n_embd_inp_enc_impl = 0;
    uint32_t target_hidden_size = 0;
    uint32_t n_layer; // the blocks of the model; the file's block_count is n_block()
    int32_t n_layer_kv_from_start = -1; // if non-negative, the first n_layer_kv_from_start layers have KV cache
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_value_expert = 0;      // MoVA value experts (K2 Horizon)
    uint32_t n_value_expert_used = 0;
    uint32_t n_rel_attn_bkts = 0;

    // different head size for full_attention and SWA layers
    uint32_t n_embd_head_k_full; // dimension of keys (d_k). d_q is assumed to be the same, but there are n_head q heads, and only n_head_kv k-v heads
    uint32_t n_embd_head_v_full; // dimension of values (d_v) aka n_embd_head
    uint32_t n_embd_head_k_swa;
    uint32_t n_embd_head_v_swa;

    // different RoPE dimensions for full_attention and SWA layers
    uint32_t n_rot_full;
    uint32_t n_rot_swa;

    // note: deepseek2 using MLA converts into MQA with larger heads, then decompresses to MHA
    uint32_t n_embd_head_k_mla_impl = 0;
    uint32_t n_embd_head_v_mla_impl = 0;

    // MLA + SWA geometry (e.g. dots3note)
    uint32_t n_lora_kv_swa         = 0;
    uint32_t n_embd_head_k_mla_swa = 0;
    uint32_t n_embd_head_v_mla_swa = 0;

    // for WavTokenizer
    struct llama_hparams_posnet   posnet;
    struct llama_hparams_convnext convnext;

    uint32_t n_shortconv_l_cache  = 0;
    uint32_t n_sconv_channels     = 0;

    // for ZAYA1 CCA layers: q + k channels in the conv state, and router MLP width
    uint32_t n_cca_qk             = 0;
    uint32_t n_router_hidden      = 0;

    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_kv_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_arr;
    static constexpr std::array<uint32_t, LLAMA_MAX_LAYERS> default_kv_source() {
        std::array<uint32_t, LLAMA_MAX_LAYERS> out{};
        for (uint32_t il = 0; il < LLAMA_MAX_LAYERS; ++il) {
            out[il] = il;
        }
        return out;
    }

    static constexpr std::array<uint32_t, LLAMA_MAX_LAYERS> default_rope_pattern() {
        std::array<uint32_t, LLAMA_MAX_LAYERS> out{};
        for (uint32_t il = 0; il < LLAMA_MAX_LAYERS; ++il) {
            out[il] = 1;
        }
        return out;
    }

    // layer il reads the KV cache of layer kv_source_impl[il] (own cache if equal to il)
    std::array<uint32_t, LLAMA_MAX_LAYERS> kv_source_impl = default_kv_source();
    std::array<uint32_t, LLAMA_MAX_LAYERS> rope_pattern   = default_rope_pattern();

    uint32_t n_layer_dense_lead = 0;
    uint32_t n_lora_q           = 0;
    uint32_t n_lora_kv          = 0;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_exp_ergo{};
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_exp_arr = {};
    uint32_t n_ff_exp           = 0;
    uint32_t n_ff_shexp         = 0;
    uint32_t n_ff_chexp         = 0;
    uint32_t n_expert_shared    = 0;
    uint32_t n_norm_groups      = 0;
    uint32_t n_expert_groups    = 0;
    uint32_t n_group_used       = 0;
    uint32_t n_group_experts    = 0;

    float    expert_group_scale      = 0.05f;
    float    expert_weights_scale    = 0.0f;
    float    expert_weights_norm_eps = 0.0f; // > 0: weights / (sum + eps), else the sum is clamped
    bool     expert_weights_norm     = false;
    bool     router_bias_on_logits   = false; // the selection bias is added to the router logits, not the probabilities
    float    relu_clamp              = 0.0f;  // > 0: squared ReLU of L*tanh(x/L) with L = relu_clamp
    bool     expert_router_f32       = false; // compute the router logits in F32
    uint32_t expert_gating_func   = LLAMA_EXPERT_GATING_FUNC_TYPE_NONE;
    uint32_t moe_every_n_layers   = 0;
    uint32_t moe_latent_size      = 0;
    uint32_t nextn_predict_layers = 0; // NextN blocks after the model's in the file
    uint32_t n_mtp = 0; // the NextN blocks loaded (layers n_layer .. n_layer + n_mtp - 1), the MTP draft head; 0 without

    float f_norm_eps;
    float f_norm_rms_eps;
    float f_norm_rms_eps_latent = 0.0f; // RMS norm of the MLA q/kv latents (Raon-1 mini)
    float f_norm_group_eps;
    float f_post_norm_eps = 0.0f;

    float f_attn_logit_softcapping   = 50.0f;
    float f_router_logit_softcapping = 30.0f;
    float f_final_logit_softcapping  = 30.0f;

    // for RWKV
    uint32_t rescale_every_n_layers = 0;
    uint32_t time_mix_extra_dim     = 0;
    uint32_t time_decay_extra_dim   = 0;
    uint32_t wkv_head_size          = 0;
    uint32_t token_shift_count      = 2;
    uint32_t n_lora_decay           = 0;
    uint32_t n_lora_iclr            = 0;
    uint32_t n_lora_value_res_mix   = 0;
    uint32_t n_lora_gate            = 0;

    float    rope_attn_factor = 1.0f;
    float    rope_freq_base_train;
    float    rope_freq_base_train_swa  = 10000.0f;
    float    rope_freq_scale_train;
    float    rope_freq_scale_train_swa = 1.0f;
    float    rope_scaling_alpha        = 0.0f;  // NTK-aware alpha for XDRoPE

    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul = 0.0f;

    float    yarn_ext_factor  = -1.0f;
    float    yarn_attn_factor =  1.0f;
    float    yarn_beta_fast   = 32.0f;
    float    yarn_beta_slow   =  1.0f;

    std::array<int, 4> rope_sections;

    // Sliding Window Attention (SWA)
    llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;
    // the size of the sliding window (0 - no SWA)
    uint32_t n_swa = 0;
    // if swa_layers[il] == 1, then layer il is SWA
    // if swa_layers[il] == 0, then layer il is dense (i.e. non-SWA)
    // by default, all layers are dense
    // note: using uint32_t type for compatibility reason
    std::array<uint32_t, LLAMA_MAX_LAYERS> swa_layers = {};

    // for State Space Models
    uint32_t ssm_d_conv  = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_n_group = 0;
    uint32_t ssm_householder_count = 0; // > 0: gated delta-product, this many delta updates per token
    float    ssm_decay_min         = 0.0f; // < 0: the log decay is clamped to [ssm_decay_min, 0]

    // for Kimi Linear KDA
    uint32_t n_embd_head_kda = 0;

    // Kimi K3
    uint32_t n_expert_latent      = 0;
    uint32_t attn_res_block_size  = 0;
    bool     kda_safe_gate        = false;
    float    kda_gate_lower_bound = -INFINITY;
    float    situ_beta            = 1.0f;
    float    situ_linear_beta     = 0.0f;

    // for hybrid state space models
    std::array<bool, LLAMA_MAX_LAYERS> recurrent_layer_arr;

    bool     ssm_dt_b_c_rms = false;
    float    ssm_norm_eps   = 0.0f; // 0 = use f_norm_rms_eps
    uint32_t n_embd_head_la = 0;

    // metis16 (passes over shared layers, depth memory)
    uint32_t metis_n_pass         = 0;
    uint32_t metis_n_mem          = 0;
    uint32_t metis_n_route        = 0;
    uint32_t metis_pass_lora_rank = 0;
    float    metis_cont_limit     = 0.0f;

    // eagle3
    bool norm_before_residual = false;
    bool norm_before_fc       = false;

    float f_clamp_kqv      = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_logit_scale    = 0.0f;

    // Additional scale factors (Granite/Granite MoE)
    float f_residual_scale  = 0.0f;
    float f_embedding_scale = 0.0f;
    float f_attention_scale = 0.0f;

    // grok-2
    float    f_attn_out_scale = 0.0f;
    uint32_t attn_temp_length = 0;

    bool causal_attn   = true;
    bool use_alibi     = false;
    bool attn_soft_cap = false;
    bool use_kq_norm   = false;

    // for Classifiers
    uint32_t n_cls_out = 1;

    // output embedding dimension (0 = use n_embd)
    uint32_t n_embd_out_impl = 0;

    // llama4 smallthinker
    uint32_t n_moe_layer_step        = 0;
    uint32_t n_no_rope_layer_step    = 4;
    uint32_t n_attn_temp_floor_scale = 0;
    float    f_attn_temp_scale       = 0.0f;
    float    f_attn_temp_offset      = 0.0f; // offset position index
    bool     attn_temp_pow           = false;

    // gemma3n altup
    uint32_t n_altup      = 4; // altup_num_inputs
    uint32_t i_altup_act  = 0; // altup_active_idx
    uint32_t laurel_rank  = 64;
    uint32_t n_embd_altup = 256;

    // needed for sentence-transformers dense layers
    uint32_t dense_2_feat_in  = 0;  // in_features of the 2_Dense
    uint32_t dense_2_feat_out = 0;  // out_features of the 2_Dense
    uint32_t dense_3_feat_in  = 0;  // in_features of the 3_Dense
    uint32_t dense_3_feat_out = 0;  // out_features of the 3_Dense

    // xIELU
    std::array<float, LLAMA_MAX_LAYERS> xielu_alpha_n;
    std::array<float, LLAMA_MAX_LAYERS> xielu_alpha_p;
    std::array<float, LLAMA_MAX_LAYERS> xielu_beta;
    std::array<float, LLAMA_MAX_LAYERS> xielu_eps;

    // DSA (deepseek sparse attention)
    uint32_t indexer_n_head       = 0;
    uint32_t indexer_head_size    = 0;
    uint32_t indexer_top_k        = 0;
    uint32_t indexer_block_size   = 0;
    uint32_t indexer_local_blocks = 0;
    uint32_t indexer_kpool     = 0; // k-pool size: the indexer keys are pooled per block of this many cells
    bool     indexer_kpool_select_tail = true;
    // head-size slots per cached indexer row, the last one holds the pooled key (qwen4exp: 2, glm5-next: 3)
    uint32_t indexer_kpool_row         = 2;
    // pools are consecutive cells in sequence order (qwen4exp), not runs of consecutive positions (glm5-next)
    bool     indexer_kpool_by_order    = true;
    std::array<uint32_t, LLAMA_MAX_LAYERS> is_indexer_full_impl = {};

    // DeepSeek-V4.1 (LLM_ARCH_DEEPSEEK41). Field names follow upstream so the model code ports as is;
    // this fork's own DEEPSEEK4 port does not read them.
    uint32_t dsv4_o_group_count        = 0;
    uint32_t dsv4_o_lora_rank          = 0;
    uint32_t dsv4_hc_mult              = 0;
    uint32_t dsv4_hc_sinkhorn_iters    = 0;
    uint32_t dsv4_hash_layer_count     = 0;
    float    dsv4_compress_rope_base   = 0.0f;
    float    dsv4_hc_eps               = 0.0f;
    float    hc_magnitude              = 0.0f;
    std::array<uint32_t, LLAMA_MAX_LAYERS> dsv4_compress_ratios;

    // Qwen4Exp low-rank hyper-connections and n-gram PLE.
    uint32_t hc_low_rank = 0;

    uint32_t ple_ngram_size      = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv_kernel     = 0;
    uint32_t ple_n_heads         = 0;   // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim        = 0;
    uint32_t ple_eos_token_id    = 0;
    // the id the PLE hash stands in at image positions; 0 makes the loader fall back to EOS
    uint32_t ple_image_token_id  = 0;
    // the file lists PLE layer indices, so this is never a per-layer gguf array and can hold one bit per layer
    std::bitset<LLAMA_MAX_LAYERS> is_ple_impl;
    // the hash multipliers reach ~2e13 and have to stay 64-bit
    std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>  ple_layer_multipliers = {};
    // head offsets and vocab sizes are token-space indices; the gather truncates them to int32 anyway
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_offsets = {};
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_vocab_sizes = {};

    // Engram n-gram lookup tables
    uint32_t engram_n_head          = 0;
    uint32_t engram_key_length      = 0;
    uint32_t engram_max_ngram_size  = 0;
    bool     engram_e4m3_e8m0_32_row264 = false;
    std::array<uint32_t, LLAMA_MAX_LAYERS> engram_layer_ids = {};

    // V4.1 compresses KV on a few source layers and shares each stream with the layers that
    // follow. For every layer these hold the layer that published what it reads, or -1 when it
    // reads nothing; an entry equal to the layer itself marks a source. The KV cache aliases a
    // reader's storage onto its source's, so the roles live here rather than on the model.
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_kv_source;
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_index_key_source;
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_topk_source;

    bool dsv41_is_kv_source   (uint32_t il) const { return dsv41_kv_source[il]        == (int32_t) il; }
    bool dsv41_owns_index_k   (uint32_t il) const { return dsv41_index_key_source[il] == (int32_t) il; }
    bool dsv41_is_index_source(uint32_t il) const { return dsv41_topk_source[il]      == (int32_t) il; }

    // qwen3vl deepstack
    uint32_t n_deepstack_layers = 0;

    static constexpr std::array<int32_t, LLAMA_MAX_LAYERS> default_deepstack_mapping() {
        std::array<int32_t, LLAMA_MAX_LAYERS> out{};
        for (uint32_t il = 0; il < LLAMA_MAX_LAYERS; ++il) {
            out[il] = -1;
        }
        return out;
    }

    // deepstack layer array (Granite Vision): -1 => none, >=0 => input embedding index
    std::array<int32_t, LLAMA_MAX_LAYERS> deepstack_mapping_arr = default_deepstack_mapping();

    // gemma4 per-layer embedding
    uint32_t n_embd_per_layer = 0;

    // inkling2 / inkling2_loop
    uint32_t n_relative        = 0;
    uint32_t n_relative_extent = 0;
    uint32_t n_vocab_unpadded  = 0;
    uint32_t n_vocab_padded    = 0;
    uint32_t n_log_scale_floor = 0;
    float    f_log_scale_alpha = 0.0f;
    float    f_qk_clip         = 0.0f;
    float    f_relative_clip   = 0.0f;

    // DFlash / DFlash2 / DSpark block-diffusion draft models
    uint32_t dflash_block_size       = 16;
    uint32_t dflash_conv_kernel_size = 0;
    uint32_t dflash_conv_group_size  = 0;
    uint32_t dflash_selector_rank    = 0;
    uint32_t dflash_selector_top_k   = 0;
    uint32_t dflash_ffn_op           = 0; // llm_ffn_op_type (default LLM_FFN_SILU)
    bool     dflash_softcap_post     = false;
    bool     dflash_context_mix      = false;
    bool     dspark_sample_from_anchor = true;
    bool     dspark_has_confidence   = false;
    bool     dspark_f_rnn            = false;
    std::array<bool, LLAMA_MAX_LAYERS> rope_disabled_layers = {};

    // needed by encoder-decoder models (e.g. T5, FLAN-T5)
    // ref: https://github.com/ggml-org/llama.cpp/pull/8141
    llama_token dec_start_token_id = LLAMA_TOKEN_NULL;
    uint32_t    dec_n_layer        = 0;

    enum llama_pooling_type      pooling_type            = LLAMA_POOLING_TYPE_NONE;
    enum llama_rope_type         rope_type               = LLAMA_ROPE_TYPE_NONE;
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;


    // Step35: optional per-layer clamps for (Swi)GLU
    std::array<float, LLAMA_MAX_LAYERS> swiglu_clamp_exp; // clamping for expert FFN
    std::array<float, LLAMA_MAX_LAYERS> swiglu_clamp_shexp; // shared expert

    // this value n_pattern means that every nth layer is dense (i.e. non-SWA)
    // dense_first means whether the pattern is start with a dense layer
    // note that if n_pattern == 0, all layers are SWA
    //           if n_pattern == 1, all layers are dense
    // example 1: n_pattern = 3, dense_first = false
    //   il == 0: swa
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   il == 4: swa
    //   il == 5: dense
    //   il == 6: swa
    //   etc ...
    // example 2: n_pattern = 2, dense_first = true
    //   il == 0: dense
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   etc ...
    void set_swa_pattern(uint32_t n_pattern, bool dense_first = false);

    // return true if one of the layers is SWA
    bool is_swa_any() const;

    uint32_t n_head(uint32_t il = 0) const;

    uint32_t n_head_kv(uint32_t il = 0) const;

    uint32_t n_ff(uint32_t il = 0) const;

    uint32_t n_gqa(uint32_t il = 0) const;

    uint32_t n_rot(uint32_t il = 0) const;

    // dimension of main + auxiliary input embeddings
    uint32_t n_embd_inp() const;

    // Encoder input width can differ from the decoder/token embedding width.
    uint32_t n_embd_inp_enc() const;

    // dimension of output embeddings
    uint32_t n_embd_out() const;

    // dimension of key/value embeddings for each head (per layer)
    uint32_t n_embd_head_k(uint32_t il = 0) const;
    uint32_t n_embd_head_v(uint32_t il = 0) const;

    // dimension of key embeddings across all k-v heads
    uint32_t n_embd_k_gqa(uint32_t il = 0) const;

    // dimension of value embeddings across all k-v heads
    uint32_t n_embd_v_gqa(uint32_t il = 0) const;

    // true if any layer has a different n_embd_k_gqa/n_embd_v_gqa
    bool is_n_embd_k_gqa_variable() const;
    bool is_n_embd_v_gqa_variable() const;

    // return the maximum n_embd_k_gqa/n_embd_v_gqa across all layers
    uint32_t n_embd_k_gqa_max() const;
    uint32_t n_embd_v_gqa_max() const;

    // dimension of the rolling state embeddings
    // corresponds to Mamba's conv_states size or RWKV's token_shift states size
    uint32_t n_embd_r() const;

    // dimension of the recurrent state embeddings
    uint32_t n_embd_s() const;

    // the blocks of the file, which per-block metadata covers: the model's and its NextN blocks
    uint32_t n_block() const;

    // the layers loaded: the model's and the MTP head's
    uint32_t n_layer_all() const { return n_layer + n_mtp; }

    // the hidden state of a token an MTP head reads: the residual before the final norm, all hc streams of qwen4exp
    uint32_t n_embd_h() const { return n_embd_inp_impl > 0 ? n_embd_inp_impl : n_embd * (dsv4_hc_mult > 1 ? dsv4_hc_mult : 1); }

    // whether or not the given layer is recurrent (for hybrid models)
    bool is_recurrent(uint32_t il) const;

    // PLE conv history rows: (kernel - 1) * ngram_size; 0 without a PLE module
    uint32_t ple_conv_state() const;
    bool is_ple(uint32_t il) const;

    uint32_t n_pos_per_embd() const;

    bool is_swa(uint32_t il) const;

    // note: currently only support if either all or none of the layers are MLA
    bool is_mla() const;

    bool is_indexer_full(uint32_t il) const;

    uint32_t n_embd_head_k_mla() const;
    uint32_t n_embd_head_v_mla() const;

    bool has_kv(uint32_t il) const;
    uint32_t kv_source(uint32_t il) const;
    bool has_rope(uint32_t il) const;

    // number of layers for which has_kv() returns true
    uint32_t n_layer_kv() const;

    // note that this function uses different SWA parameters from those in the hparams
    // note: inlined on purpose for performance reasons
    // TODO: think of a better place for this function
    // TODO: pack the SWA params in a struct?
    static bool is_masked_swa(uint32_t n_swa, llama_swa_type swa_type, llama_pos p0, llama_pos p1) {
        assert(p0 >= 0 && p1 >= 0);

        switch (swa_type) {
            case LLAMA_SWA_TYPE_NONE:
                {
                } break;
            case LLAMA_SWA_TYPE_STANDARD:
                {
                    if (p1 - p0 >= (int32_t) n_swa) {
                        return true;
                    }
                } break;
            case LLAMA_SWA_TYPE_CHUNKED:
                {
                    const llama_pos pos_chunk_start = (p1 / n_swa) * n_swa;

                    if (p0 < pos_chunk_start) {
                        return true;
                    }
                } break;
            case LLAMA_SWA_TYPE_SYMMETRIC:
                {
                    const int32_t half_n_swa = (int32_t) n_swa / 2;
                    const int32_t pos_diff = p1 - p0;

                    // Mask if outside the symmetric window
                    if (pos_diff < -half_n_swa || pos_diff > half_n_swa) {
                        return true;
                    }
                } break;
        }

        return false;
    }


    bool use_mrope() const;
};

static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");
