#pragma once

#include "llama-model.h"
#include "llama-graph.h"
#include "llama-kimi-compat.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>

// gated delta net q/k normalization: x*rsqrt(sum(x*x) + eps), with eps inside the root
// rms_norm already carries eps inside the root, so rms_norm(x, eps/n)*(1/sqrt(n)) is exactly that
// ref: https://github.com/ggml-org/llama.cpp/pull/28068
static inline ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = x->ne[0];

    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

//
// base classes
//

struct llm_build_mamba_base : public llm_graph_context {
    llm_build_mamba_base(const llm_graph_params & params);

    virtual ~llm_build_mamba_base() = default;

    ggml_tensor * build_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il);
    ggml_tensor * build_mamba2_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il) const;

};

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s,
                int           il);

    // use the ggml_gated_delta_net fused operator
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_fused(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s,
                        int   il);

    // choose one of two implementations above based on the number of tokens
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s,
                        int   il);

    // Whether the ubatch leaves the rollback planes of its states behind: a decode step of 2 .. 1 + n_rs_seq tokens of
    // a sequence (a draft's verification), as llama_memory_recurrent::keeps_planes counts them.
    bool keeps_planes() const;

    // The conv states after the ubatch's earlier tokens, into planes 1 .. n - 1 of `states_all` (plane j: j tokens
    // back from its end); the caller writes plane 0. A row of `states_all` is state_cols x channels of conv_input.
    void build_conv_planes(
        llm_graph_input_rs * inp,
               ggml_tensor * states_all,
               ggml_tensor * conv_input,
                   int64_t   state_cols,
                   int64_t   channels) const;

    // The states after the ubatch's tokens into planes n - 1 .. 0 of `states_all` (plane j: j tokens back from its
    // end), written in place by one ggml_gated_delta_net_planes call, which runs each token as a one-token call of the
    // op does: the output, and no new state (nullptr), as the planes hold it. Where the op cannot write the cache in
    // place, build_delta_net one token at a time with the states after the earlier tokens copied into planes
    // 1 .. n - 1, the new state returned for the caller to write into plane 0.
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_planes(
        llm_graph_input_rs * inp,
               ggml_tensor * states_all,
               ggml_tensor * q,
               ggml_tensor * k,
               ggml_tensor * v,
               ggml_tensor * g,
               ggml_tensor * b,
               ggml_tensor * s,
                       int   il);

    // For a ubatch that keeps a requested state (llm_graph_input_rs::keep, the number k of its tokens before the
    // requested place, see llama_state_seq_keep_at): the delta net on tokens [0, k) from the state the ubatch starts
    // with, the state after them copied into the memory's kept row, and the delta net on [k, n) from that state, the
    // outputs joined. The layers around it take the whole ubatch, so its experts are read once. Otherwise
    // build_delta_net. The ubatch holds one sequence.
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_keep(
        llm_graph_input_rs * inp,
               ggml_tensor * q,
               ggml_tensor * k,
               ggml_tensor * v,
               ggml_tensor * g,
               ggml_tensor * b,
               ggml_tensor * s,
                       int   il);

    // For such a ubatch, the conv history after its first k tokens, the last state_cols inputs before token k (columns
    // k .. k + state_cols - 1 of conv_input), copied into dst_keep (or the memory's kept r_keep row).
    void build_conv_keep_at(
        llm_graph_input_rs * inp,
               ggml_tensor * dst_keep,
               ggml_tensor * conv_input,
                   int64_t   state_cols,
                   int64_t   channels) const;

    void build_conv_keep(
        llm_graph_input_rs * inp,
               ggml_tensor * conv_input,
                   int64_t   state_cols,
                   int64_t   channels,
                       int   il) const;
};

struct llm_build_rwkv6_base : public llm_graph_context {
    const llama_model & model;

    llm_build_rwkv6_base(const llama_model & model, const llm_graph_params & params);

    virtual ~llm_build_rwkv6_base() = default;

    ggml_tensor * build_rwkv6_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;

    ggml_tensor * build_rwkv6_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

// Base class for RWKV7-related models
struct llm_build_rwkv7_base : public llm_graph_context {
    const llama_model & model;

    llm_build_rwkv7_base(const llama_model & model, const llm_graph_params & params);

    virtual ~llm_build_rwkv7_base() = default;

    // RWKV7-specific graph building methods
    ggml_tensor * build_rwkv7_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;
    ggml_tensor * build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       ggml_tensor *&       first_layer_value,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

//
// models
//

struct llm_build_afmoe : public llm_graph_context {
    llm_build_afmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_apertus : public llm_graph_context {
    llm_build_apertus(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arcee : public llm_graph_context {
    llm_build_arcee(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arctic : public llm_graph_context {
    llm_build_arctic(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arwkv7 : public llm_build_rwkv7_base {
    llm_build_arwkv7(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_baichuan : public llm_graph_context {
    llm_build_baichuan(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bailingmoe2 : public llm_graph_context {
    llm_build_bailingmoe2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bailingmoe : public llm_graph_context {
    llm_build_bailingmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bert : public llm_graph_context {
    llm_build_bert(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bitnet : public llm_graph_context {
    llm_build_bitnet(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bloom : public llm_graph_context {
    llm_build_bloom(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_chameleon : public llm_graph_context {
    llm_build_chameleon(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_chatglm : public llm_graph_context {
    llm_build_chatglm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_codeshell : public llm_graph_context {
    llm_build_codeshell(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_cogvlm : public llm_graph_context {
    llm_build_cogvlm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_cohere2_iswa : public llm_graph_context {
    llm_build_cohere2_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_command_r : public llm_graph_context {
    llm_build_command_r(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dbrx : public llm_graph_context {
    llm_build_dbrx(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deci : public llm_graph_context {
    llm_build_deci(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deepseek2 : public llm_graph_context {
    llm_build_deepseek2(const llama_model & model, const llm_graph_params & params);
};

// DeepSeek-V4.1, ported from upstream; see src/models/deepseek41.cpp
struct llm_build_deepseek41 : public llm_graph_context {
    llm_build_deepseek41(const llama_model & model, const llm_graph_params & params);
private:
    struct rope_cfg {
        float   base;
        float   scale;
        float   ext_factor;
        float   attn_factor;
        float   beta_fast;
        float   beta_slow;
        int32_t n_ctx_orig;
    };

    rope_cfg layer_rope_cfg(int il) const;

    // hyper-connection stream
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * weights, int il) const;
    ggml_tensor * build_hc_sinkhorn(ggml_tensor * comb, int il) const;
    void          build_hc_mixes(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale, ggml_tensor * hc_base,
                                 ggml_tensor ** pre, ggml_tensor ** post, ggml_tensor ** comb, int il) const;
    ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * residual, ggml_tensor * post, ggml_tensor * comb, int il) const;

    // engram
    ggml_tensor * build_inp_engram(int il);
    ggml_tensor * build_engram(ggml_tensor * x, ggml_tensor * emb, int il) const;

    // attention
    ggml_tensor * build_compressed_kv_from_state(
            ggml_tensor * kv_state, ggml_tensor * score_state, ggml_tensor * state_read_idxs, ggml_tensor * comp_pos,
            ggml_tensor * norm, int64_t ratio, int64_t n_embd_head, const char * name, int il,
            ggml_tensor ** pre_rope) const;
    ggml_tensor * build_top_k_mask(ggml_tensor * kq_mask, ggml_tensor * top_k, const char * name, int il) const;
    ggml_tensor * build_raw_attention(llm_graph_input_dsv4_raw * inp_attn, ggml_tensor * q, ggml_tensor * kv,
                                      ggml_tensor * sinks, float kq_scale, int il) const;
    ggml_tensor * build_attention_tail(ggml_tensor * out, ggml_tensor * inp_pos, int64_t nt, int il) const;
    ggml_tensor * build_indexer_mask(llm_graph_input_dsv4 * inp_dsv4, const llm_graph_input_dsv4::comp_input & inp_comp,
                                     ggml_tensor * qr, ggml_tensor * cur, ggml_tensor * inp_pos, int64_t * n_top_k,
                                     bool use_sparse_idx, int il) const;
    ggml_tensor * build_attention_v41(llm_graph_input_dsv4 * inp_dsv4, ggml_tensor * cur, ggml_tensor * inp_pos, int il) const;

    // top-k masks (dense F16 or compact I32 sparse indices) published by index sources for reader layers
    mutable std::array<ggml_tensor *, LLAMA_MAX_LAYERS> top_k_masks = {};
    mutable std::array<int64_t, LLAMA_MAX_LAYERS>       top_k_counts = {};
    // true for index source layers whose entire source+reader group supports direct I32 sparse indices
    std::array<bool, LLAMA_MAX_LAYERS>                  sparse_idx_sources = {};
    // the candidate source's block scores for all queries of the ubatch, and the candidate blocks picked from them
    mutable ggml_tensor * candidate_scores = nullptr;
    mutable ggml_tensor * candidate_blocks = nullptr;

    const llama_model & model;
};

struct llm_build_deepseek : public llm_graph_context {
    llm_build_deepseek(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dflash : public llm_graph_context {
    llm_build_dflash(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * draft_output_rows(ggml_tensor * hidden);
    ggml_tensor * build_dspark_input(const llama_model & model, ggml_tensor * tokens, ggml_tensor * embeddings);
    void          build_dspark_output(
            const llama_model & model,
            ggml_tensor * tokens,
            ggml_tensor * hidden,
            ggml_tensor * base,
            ggml_tensor * confidence_hidden = nullptr,
            ggml_tensor * recurrent_input = nullptr);
};

struct llm_build_dots1 : public llm_graph_context {
    llm_build_dots1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dream : public llm_graph_context {
    llm_build_dream(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_ernie4_5 : public llm_graph_context {
    llm_build_ernie4_5(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_ernie4_5_moe : public llm_graph_context {
    llm_build_ernie4_5_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_paddleocr : public llm_graph_context {
    llm_build_paddleocr(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_exaone4 : public llm_graph_context {
    llm_build_exaone4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_exaone : public llm_graph_context {
    llm_build_exaone(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_exaone_moe : public llm_graph_context {
    llm_build_exaone_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_falcon : public llm_graph_context {
    llm_build_falcon(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_falcon_h1 : public llm_build_mamba_base {
    llm_build_falcon_h1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma2_iswa : public llm_graph_context {
    llm_build_gemma2_iswa(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_gemma3 : public llm_graph_context {
    llm_build_gemma3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma3n_iswa : public llm_graph_context {
    const llama_model & model;

    const int64_t n_embd_head;
    const int64_t n_embd_altup;
    const int64_t n_altup;
    const int     i_altup_act;
    const int     n_layer_sparsity = 10; // number of layers using activation sparsity
    const float   f_sparsity_std_mul = 1.6448533535003662f; // std_multiplier = normal_dist.icdf(0.95)

    llm_build_gemma3n_iswa(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * calc_magnitude(ggml_tensor * x);

    // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
    ggml_tensor * build_inp_per_layer();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer);

    ggml_tensor * gaussian_topk(ggml_tensor * x);
    ggml_tensor * altup_compute_router_modalities(ggml_tensor * x, int il);
    ggml_tensor * altup_predict(ggml_tensor * cur, int il);
    ggml_tensor * laurel(ggml_tensor * cur, int il);
    ggml_tensor * altup_correct(ggml_tensor * predictions, ggml_tensor * activated, int il);
};

struct llm_build_gemma4_iswa : public llm_graph_context {
    const llama_model & model;

    const int64_t n_embd_per_layer;

    llm_build_gemma4_iswa(const llama_model & model, const llm_graph_params & params);

    // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
    ggml_tensor * build_inp_per_layer();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer);
};

struct llm_build_gemma_embedding : public llm_graph_context {
    llm_build_gemma_embedding(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma : public llm_graph_context {
    llm_build_gemma(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_glm4 : public llm_graph_context {
    llm_build_glm4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_glm4_moe : public llm_graph_context {
    llm_build_glm4_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gpt2 : public llm_graph_context {
    llm_build_gpt2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gptneox : public llm_graph_context {
    llm_build_gptneox(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_granite : public llm_graph_context {
    llm_build_granite(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_attention_layer(
              ggml_tensor             * cur,
              ggml_tensor             * inp_pos,
              llm_graph_input_attn_kv * inp_attn,
        const llama_model             & model,
        const int64_t                 n_embd_head,
        const int                     il);

    ggml_tensor * build_layer_ffn(
              ggml_tensor       * cur,
              ggml_tensor       * inpSA,
        const llama_model       & model,
        const int                 il);
};

struct llm_build_granite_hybrid : public llm_build_mamba_base {
    llm_build_granite_hybrid(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * build_layer_ffn(ggml_tensor * cur, ggml_tensor * inpSA, const llama_model & model, const int il);
    ggml_tensor * build_attention_layer(ggml_tensor * cur, ggml_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
        const llama_model & model,const int64_t n_embd_head, const int il);
};

struct llm_build_grok : public llm_graph_context {
    llm_build_grok(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_grovemoe : public llm_graph_context {
    llm_build_grovemoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_hunyuan_dense : public llm_graph_context {
    llm_build_hunyuan_dense(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_hunyuan_moe : public llm_graph_context {
    llm_build_hunyuan_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_internlm2 : public llm_graph_context {
    llm_build_internlm2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_jais : public llm_graph_context {
    llm_build_jais(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_jais2 : public llm_graph_context {
    llm_build_jais2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_jamba : public llm_build_mamba_base {
    llm_build_jamba(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_kimi_k3 : public llm_build_delta_net_base {
    llm_build_kimi_k3(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    ggml_tensor * resi_stack = nullptr;

    void res_push(ggml_tensor * cur, int64_t n_embd, int64_t n_tokens);
    ggml_tensor * res_mix(ggml_tensor * cur, ggml_tensor * score_w, int64_t n_tokens, int il);

    ggml_tensor * build_kda_layer(
            ggml_tensor * cur,
      const llama_layer & layer,
    llm_graph_input_rs * inp_rs,
                int64_t   d_conv,
                int64_t   head_dim,
                int64_t   n_head_kda,
                int64_t   d_inner,
                int64_t   n_seq_tokens,
                int64_t   n_seqs,
                    int   il);

    ggml_tensor * build_mla_layer(
            ggml_tensor * cur,
      const llama_layer & layer,
    llm_graph_input_attn_k * inp_attn_k,
    llm_graph_input_attn_kv * inp_attn_kv,
                int64_t   n_embd_head_k_mla,
                int64_t   n_embd_head_v_mla,
                int64_t   kv_lora_rank,
                int64_t   n_embd_head_qk_rope,
                int64_t   n_embd_head_qk_nope,
                  float   kq_scale,
                    int   il);

    ggml_tensor * build_latent_moe(
            ggml_tensor * cur,
      const llama_layer & layer,
                    int   il);
};

struct llm_build_kimi_linear : public llm_build_delta_net_base {
    llm_build_kimi_linear(const llama_model & model, const llm_graph_params & params);

    std::pair<ggml_tensor *, ggml_tensor *> build_kda_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * gk,
                ggml_tensor * beta,
                ggml_tensor * state,
                        int   il);

    std::pair<ggml_tensor *, ggml_tensor *> build_kda_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * gk,
                ggml_tensor * beta,
                ggml_tensor * state,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    const llama_model & model;
};

template <bool iswa>
struct llm_build_lfm2 : public llm_graph_context {
    llm_build_lfm2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_llada : public llm_graph_context {
    llm_build_llada(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_llada_moe : public llm_graph_context {
    llm_build_llada_moe(const llama_model & model, const llm_graph_params & params);
};

template <bool embed>
struct llm_build_llama : public llm_graph_context {
    llm_build_llama(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_llama4 : public llm_graph_context {
    llm_build_llama4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_maincoder : public llm_graph_context {
    llm_build_maincoder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mamba : public llm_build_mamba_base {
    llm_build_mamba(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mimo2_iswa : public llm_graph_context {
    llm_build_mimo2_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_minicpm3 : public llm_graph_context {
    llm_build_minicpm3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_minimax_m2 : public llm_graph_context {
    llm_build_minimax_m2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mistral3 : public llm_graph_context {
    llm_build_mistral3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_modern_bert : public llm_graph_context {
    llm_build_modern_bert(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mpt : public llm_graph_context {
    llm_build_mpt(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_nemotron : public llm_graph_context {
    llm_build_nemotron(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_nemotron_h : public llm_build_mamba_base {
    llm_build_nemotron_h(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * build_ffn_layer(ggml_tensor * cur, const llama_model & model, int il);
    ggml_tensor * build_attention_layer(ggml_tensor * cur, llm_graph_input_attn_kv * inp_attn,
        const llama_model & model, int64_t n_embd_head, int il);
};

struct llm_build_neo_bert : public llm_graph_context {
    llm_build_neo_bert(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_eurobert : public llm_graph_context {
    llm_build_eurobert(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_olmo2 : public llm_graph_context {
    llm_build_olmo2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_muse_spark : public llm_graph_context {
    llm_build_muse_spark(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_olmoe : public llm_graph_context {
    llm_build_olmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_olmo : public llm_graph_context {
    llm_build_olmo(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_openai_moe_iswa : public llm_graph_context {
    llm_build_openai_moe_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_openelm : public llm_graph_context {
    llm_build_openelm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_orion : public llm_graph_context {
    llm_build_orion(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_pangu_embedded : public llm_graph_context {
    llm_build_pangu_embedded(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_phi2 : public llm_graph_context {
    llm_build_phi2(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_phi3 : public llm_graph_context {
    llm_build_phi3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_plamo2 : public llm_build_mamba_base {
    llm_build_plamo2(const llama_model & model, const llm_graph_params & params);
    private:
        ggml_tensor * build_plamo2_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il);
        ggml_tensor * build_plamo2_attn_layer(llm_graph_input_attn_kv * inp, ggml_tensor * inp_pos, ggml_tensor * cur,
                                                const llama_model & model, int il);
};

struct llm_build_plamo : public llm_graph_context {
    llm_build_plamo(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_plamo3 : public llm_graph_context {
    llm_build_plamo3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_plm : public llm_graph_context {
    llm_build_plm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2 : public llm_graph_context {
    llm_build_qwen2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2moe : public llm_graph_context {
    llm_build_qwen2moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2vl : public llm_graph_context {
    llm_build_qwen2vl(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3 : public llm_graph_context {
    llm_build_qwen3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3moe : public llm_graph_context {
    llm_build_qwen3moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3vl : public llm_graph_context {
    llm_build_qwen3vl(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3vlmoe : public llm_graph_context {
    llm_build_qwen3vlmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3next : public llm_build_delta_net_base {
    llm_build_qwen3next(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

struct llm_build_qwen35 : public llm_build_delta_net_base {
    llm_build_qwen35(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int * sections,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

// TODO: derive llm_build_delta_net_base instead
struct llm_build_qwen35moe : public llm_build_delta_net_base {
    llm_build_qwen35moe(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int * sections,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

struct llm_build_qwen : public llm_graph_context {
    llm_build_qwen(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_refact : public llm_graph_context {
    llm_build_refact(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rnd1 : public llm_graph_context {
    llm_build_rnd1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv6 : public llm_build_rwkv6_base {
    llm_build_rwkv6(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv6qwen2 : public llm_build_rwkv6_base {
    llm_build_rwkv6qwen2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv7 : public llm_build_rwkv7_base {
    llm_build_rwkv7(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_seed_oss : public llm_graph_context {
    llm_build_seed_oss(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_smallthinker : public llm_graph_context {
    llm_build_smallthinker(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_smollm3 : public llm_graph_context {
    llm_build_smollm3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_stablelm : public llm_graph_context {
    llm_build_stablelm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_starcoder2 : public llm_graph_context {
    llm_build_starcoder2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_starcoder : public llm_graph_context {
    llm_build_starcoder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_step35_iswa : public llm_graph_context {
    llm_build_step35_iswa(const llama_model & model, const llm_graph_params & params);
};

template <bool is_enc>
struct llm_build_t5 : public llm_graph_context {
    llm_build_t5(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_t5encoder : public llm_build_t5<true> {
    llm_build_t5encoder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_wavtokenizer_dec : public llm_graph_context {
    llm_build_wavtokenizer_dec(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_xverse : public llm_graph_context {
    llm_build_xverse(const llama_model & model, const llm_graph_params & params);
};

class llama_memory_hybrid_idx_context;

struct llm_build_qwen4exp : public llm_build_delta_net_base {
    class llm_graph_input_kpool;

        llm_build_qwen4exp(const llama_model & model, const llm_graph_params & params);
    private:
        // whether the device of layer il implements the fused op
        bool fused_supported(const ggml_tensor * op, int il) const;

        // HC replaces every layer norm: residual is [n_embd, hc, n_tokens]
        ggml_tensor * build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor * w_down_inject,
                    ggml_tensor ** inject,
                            int   il);

        ggml_tensor * build_hc_combine(
                    ggml_tensor * residual,
                    ggml_tensor * block_out,
                    ggml_tensor * inject,
                            int   il);

        ggml_tensor * build_layer_attn(
              llm_graph_input_attn_kv * inp_attn,
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int * sections,
                            int   il);

        // dense self-attention over the cells the QSA mask keeps
        ggml_tensor * build_attn_qsa(
        llm_graph_input_attn_kv * inp,
                    ggml_tensor * q_cur,
                    ggml_tensor * k_cur,
                    ggml_tensor * v_cur,
                    ggml_tensor * sel,
                        int64_t   n_sel,
                          float   kq_scale,
                            int   il);

        // the QSA layers share one set of k-pool inputs, see llama_memory_hybrid_idx
        llm_graph_input_kpool * build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb);

        // QSA: the additive mask [n_kv, n_tokens] of the top blocks and the tail
        ggml_tensor * build_qsa_sel(
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int * sections,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // build_rs writes the state tensor in place, so one gather per cache tensor is reused
        std::map<ggml_tensor *, ggml_tensor *> rs_rows;

        // one conv history per cache tensor: delta-net and PLE each have their own
        ggml_tensor * build_conv_state_at(
             llm_graph_input_rs * inp,
                    ggml_tensor * conv_states_all,
                    ggml_tensor * conv_keep,
                    ggml_tensor * x,
                        int64_t   state_cols,
                        int64_t   channels,
                            int   il);

        ggml_tensor * build_ple(
             llm_graph_input_rs * inp,
  const llama_memory_hybrid_idx_context * mctx_hyb,
                    ggml_tensor * hidden,
                            int   il);

        // the MTP head's block input from the tokens' embeddings and the hidden states before them, [n_embd, hc, T]
        ggml_tensor * build_mtp_input(
                    ggml_tensor * embd,
                    ggml_tensor * h,
                            int   il);

        // the hidden state of each token's previous position, [n_embd_h, T], from the model's rows of the ubatch
        ggml_tensor * build_mtp_h_prev(
             llm_graph_input_rs * inp,
                    ggml_tensor * h_all,
                            int   il);

        // the MTP head's attention cache rows of the ubatch's tokens
        void build_mtp_cache(
     llm_graph_input_mem_hybrid * inp,
                    ggml_tensor * embd,
                    ggml_tensor * h_all,
                    ggml_tensor * inp_pos,
                            int * sections);

        // an MTP draft step (LLM_GRAPH_TYPE_DECODER_MTP)
        void build_mtp_draft(
                    ggml_tensor * embd,
                            int * sections);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);

        const llama_model & model;

};

struct llm_build_ergo : public llm_graph_context {
    llm_build_ergo(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_kimi_k31 : public llm_build_delta_net_base {
    llm_build_kimi_k31(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    ggml_tensor * resi_stack = nullptr;

    void res_push(ggml_tensor * cur, int64_t n_embd, int64_t n_tokens);
    ggml_tensor * res_mix(ggml_tensor * cur, ggml_tensor * score_w, int64_t n_tokens, int il);

    ggml_tensor * build_kda_conv1d(
        llm_graph_input_rs * inp_rs,
              ggml_tensor * conv_states_all,
              ggml_tensor * conv_state_all,
                  int64_t   qkv,
              ggml_tensor * projected,
              ggml_tensor * conv_w,
                  int64_t   d_conv,
                  int64_t   head_dim,
                  int64_t   n_head_kda,
                  int64_t   n_seq_tokens,
                  int64_t   n_seqs);

    ggml_tensor * build_kda_layer(
              ggml_tensor * cur,
        const llama_layer & layer,
        llm_graph_input_rs * inp_rs,
                  int64_t   d_conv,
                  int64_t   head_dim,
                  int64_t   n_head_kda,
                  int64_t   d_inner,
                  int64_t   n_seq_tokens,
                  int64_t   n_seqs,
                      int   il);

    struct dsa_out {
        ggml_tensor * out;
        ggml_tensor * sel;
    };

    ggml_tensor * build_top_k_mask(
              ggml_tensor * kq_mask,
              ggml_tensor * top_k,
                      int   il) const;

    dsa_out build_dsa_layer(
              ggml_tensor * cur,
        const llama_layer & layer,
        const llama_kv_cache_context * mctx_idx,
        llm_graph_input_attn_k * inp_attn,
              ggml_tensor * prev_sel,
                  int64_t   n_embd_head_k_mla,
                  int64_t   kv_lora_rank,
                  int64_t   n_embd_head_qk_rope,
                  int64_t   n_embd_head_qk_nope,
                    float   kq_scale,
                      int   il);

    ggml_tensor * build_latent_moe(
              ggml_tensor * cur,
        const llama_layer & layer,
                  int64_t   n_embd_latent,
                      int   il);
};

struct llm_build_bailingmoe3 : public llm_build_delta_net_base {
    llm_build_bailingmoe3(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    ggml_tensor * build_causal_conv1d(
        llm_graph_input_rs * inp_rs,
              ggml_tensor * conv_states_all,
              ggml_tensor * conv_state_all,
                  int64_t   qkv,
              ggml_tensor * projected,
              ggml_tensor * conv_w,
                  int64_t   d_conv,
                  int64_t   head_dim,
                  int64_t   n_head,
                  int64_t   n_seq_tokens,
                  int64_t   n_seqs);
};

struct llm_build_cohere2moe : public llm_graph_context {
    llm_build_cohere2moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_minicpm5_moe : public llm_graph_context {
    llm_build_minicpm5_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_hy_v3 : public llm_graph_context {
    llm_build_hy_v3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deepseek32 : public llm_graph_context {
    llm_build_deepseek32(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dots3note : public llm_graph_context {
    llm_build_dots3note(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mistral_large4 : public llm_graph_context {
    llm_build_mistral_large4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_nemochonk : public llm_build_delta_net_base {
    llm_build_nemochonk(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    // gated delta-product layer: ssm_householder_count delta-rule updates a token
    ggml_tensor * build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il);

    // MQA over the cells the lightning indexer selects
    ggml_tensor * build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il);

    // shortcut latent MoE: routed from `routed`, which the layer reads before its mixer
    ggml_tensor * build_moe(ggml_tensor * x, ggml_tensor * routed, int il);
};

struct llm_build_hy_v4_flash : public llm_graph_context {
    llm_build_hy_v4_flash(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    class llm_graph_input_pool;

    struct hc_pre {
        ggml_tensor * cur;
        ggml_tensor * post;
    };

    ggml_tensor * build_hc_reduce(
            ggml_tensor * x,
            ggml_tensor * weights,
            int il) const;

    hc_pre build_hc_pre(
            ggml_tensor * x,
            ggml_tensor * hc_fn,
            ggml_tensor * hc_scale,
            ggml_tensor * hc_base,
            int il) const;

    ggml_tensor * build_hc_post(
            ggml_tensor * x,
            ggml_tensor * residual,
            ggml_tensor * post,
            int il) const;

    ggml_tensor * build_hc_head(
            ggml_tensor * x,
            ggml_tensor * hc_fn,
            ggml_tensor * hc_scale,
            ggml_tensor * hc_base) const;

    llm_graph_input_pool * build_inp_pool(llm_graph_input_attn_k_dsa_iswa * inp_attn);

    ggml_tensor * build_indexer_rope(
            ggml_tensor * x,
            ggml_tensor * pos,
            int64_t n_idx,
            float freq_base_l,
            int il) const;

    ggml_tensor * build_pool_select(
            ggml_tensor * cur,
            ggml_tensor * qr,
            ggml_tensor * inp_pos,
            float freq_base_l,
            const llama_layer & layer,
            llm_graph_input_attn_k_dsa_iswa * inp_attn,
            llm_graph_input_pool * inp_pool,
            ggml_tensor * kq_mask,
            int il);

    ggml_tensor * build_attention(
            llm_graph_input_attn_k_dsa_iswa * inp_attn,
            llm_graph_input_pool * inp_pool,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            int il);

    ggml_tensor * build_latent_moe(
            ggml_tensor * cur,
            int il) const;

    ggml_tensor * build_engram(
            ggml_tensor * x,
            ggml_tensor * rows,
            ggml_tensor * valid,
            int il) const;
};

struct llm_build_hy_v4 : public llm_graph_context {
    llm_build_hy_v4(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    struct hc_pre {
        ggml_tensor * cur;
        ggml_tensor * post;
    };

    hc_pre build_hc_pre(
            ggml_tensor * x,
            ggml_tensor * hc_fn,
            ggml_tensor * hc_scale,
            ggml_tensor * hc_base,
            int il) const;

    ggml_tensor * build_hc_post(
            ggml_tensor * x,
            ggml_tensor * residual,
            ggml_tensor * post,
            int il) const;

    ggml_tensor * build_hc_head(
            ggml_tensor * x,
            ggml_tensor * hc_fn,
            ggml_tensor * hc_scale,
            ggml_tensor * hc_base) const;

    ggml_tensor * build_attention(
            llm_graph_input_attn_k * inp_attn,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            float kq_scale,
            int il) const;

    ggml_tensor * build_indexer_top_k(
            llm_graph_input_attn_k_dsa * inp_attn_dsa,
            ggml_tensor * cur,
            ggml_tensor * qr,
            ggml_tensor * inp_pos,
            int il) const;

    struct attn_dsa {
        ggml_tensor * cur;
        ggml_tensor * top_k;
    };

    attn_dsa build_attention_dsa(
            llm_graph_input_attn_k_dsa * inp_attn_dsa,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            ggml_tensor * last_top_k,
            float kq_scale,
            int il) const;
};

struct llm_build_deepseek4 : public llm_graph_context {
    llm_build_deepseek4(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

private:
    struct hc_pre {
        ggml_tensor * cur;
        ggml_tensor * post;
        ggml_tensor * comb;
    };

    struct hc_mixes {
        ggml_tensor * pre;
        ggml_tensor * post;
        ggml_tensor * comb;
    };

    ggml_tensor * build_hc_mean(ggml_tensor * x) const;
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * weights, int il) const;
    ggml_tensor * build_hc_sinkhorn(ggml_tensor * comb, int il) const;
    hc_pre        build_hc_pre(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale, ggml_tensor * hc_base, int il) const;
    hc_mixes      build_hc_mixes(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale, ggml_tensor * hc_base, int il) const;
    ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * residual, ggml_tensor * post, ggml_tensor * comb, int il) const;
    ggml_tensor * build_hc_head(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale, ggml_tensor * hc_base) const;

    ggml_tensor * build_hca_compressed_kv_from_state(
            ggml_tensor * kv_state,
            ggml_tensor * score_state,
            ggml_tensor * state_read_idxs,
            ggml_tensor * comp_pos,
            ggml_tensor * norm,
            int64_t n_embd_head,
            const char * name,
            int il) const;

    ggml_tensor * build_overlap_compressed_kv_from_state(
            ggml_tensor * kv_state,
            ggml_tensor * score_state,
            ggml_tensor * state_read_idxs,
            ggml_tensor * comp_pos,
            ggml_tensor * norm,
            int64_t ratio,
            int64_t n_embd_head,
            const char * name,
            int il) const;

    struct lid_inputs {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * weights;
    };

    lid_inputs build_lid_inputs(
            llm_graph_input_dsv4 * inp_dsv4,
            ggml_tensor * qr,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            int il) const;

    ggml_tensor * build_lid_top_k(
            llm_graph_input_dsv4 * inp_dsv4,
            ggml_tensor * qr,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            int il) const;

    ggml_tensor * build_top_k_mask(
            ggml_tensor * kq_mask,
            ggml_tensor * top_k,
            const char * name,
            int il) const;

    ggml_tensor * build_csa_lid_attention(
            llm_graph_input_dsv4 * inp_dsv4,
            llm_graph_input_dsv4_raw * inp_attn,
            ggml_tensor * q,
            ggml_tensor * kv,
            ggml_tensor * qr,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            ggml_tensor * sinks,
            float kq_scale,
            int il) const;

    ggml_tensor * build_hca_attention(
            llm_graph_input_dsv4 * inp_dsv4,
            llm_graph_input_dsv4_raw * inp_attn,
            ggml_tensor * q,
            ggml_tensor * kv,
            ggml_tensor * sinks,
            float kq_scale,
            int il) const;

    ggml_tensor * build_raw_attention(
            llm_graph_input_dsv4_raw * inp_attn,
            ggml_tensor * q,
            ggml_tensor * kv,
            ggml_tensor * sinks,
            float kq_scale,
            int il) const;

    ggml_tensor * build_attention(
            llm_graph_input_dsv4 * inp_dsv4,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            int il) const;

    ggml_tensor * build_hash_moe_ffn(
            ggml_tensor * cur,
            const llama_layer & layer,
            ggml_tensor * selected_experts,
            int il) const;
};

class llama_memory_hybrid_idx_context;

struct llm_build_glm5_next : public llm_build_delta_net_base {
    llm_build_glm5_next(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;

    class llm_graph_input_kpool;

private:
    struct hc_pre {
        ggml_tensor * cur;
        ggml_tensor * post;
        ggml_tensor * comb;
    };

    struct dsa_out {
        ggml_tensor * cur;
        ggml_tensor * sel;
    };

    bool can_use_fused_top_k_mask(int64_t n_kv, int64_t n_pool, int64_t n_top_pool) const;
    bool can_use_tiled_select(
            const llama_memory_hybrid_idx_context * mctx_hyb,
            int64_t n_kv, int64_t n_pool, int64_t n_top_pool, int64_t n_sel,
            int64_t n_tile, bool use_visible) const;

    ggml_tensor * build_hc_mean(ggml_tensor * x) const;
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * weights, int il) const;
    ggml_tensor * build_hc_sinkhorn(ggml_tensor * comb, int il) const;
    hc_pre        build_hc_pre(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale, ggml_tensor * hc_base, int il) const;
    ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * residual, ggml_tensor * post, ggml_tensor * comb, int il) const;

    llm_graph_input_kpool * build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb);

    ggml_tensor * build_kda_conv1d(
            llm_graph_input_rs * inp_rs,
            ggml_tensor * conv_states_all,
            ggml_tensor * conv_state_all,
            int64_t qkv,
            ggml_tensor * projected,
            ggml_tensor * conv_w,
            int64_t d_conv,
            int64_t head_dim,
            int64_t n_head_kda,
            int64_t n_seq_tokens,
            int64_t n_seqs);

    ggml_tensor * build_kda_layer(
            ggml_tensor * cur,
            const llama_layer & layer,
            llm_graph_input_rs * inp_rs,
            int64_t d_conv,
            int64_t head_dim,
            int64_t n_head_kda,
            int64_t d_inner,
            int64_t n_seq_tokens,
            int64_t n_seqs,
            int il);

    ggml_tensor * build_kpool_select(
            ggml_tensor * cur,
            ggml_tensor * qr,
            const llama_layer & layer,
            const llama_memory_hybrid_idx_context * mctx_hyb,
            llm_graph_input_kpool * inp_kpool,
            int il);

    dsa_out build_dsa_layer(
            ggml_tensor * cur,
            const llama_layer & layer,
            const llama_memory_hybrid_idx_context * mctx_hyb,
            llm_graph_input_attn_k * inp_attn,
            llm_graph_input_kpool * inp_kpool,
            ggml_tensor * prev_sel,
            int il);
};

struct llm_build_minimax_m3 : public llm_graph_context {
    llm_build_minimax_m3(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_attn_msa_fa(
            ggml_tensor * q_cur,
            ggml_tensor * k,
            ggml_tensor * v,
            ggml_tensor * mask,
            int64_t Gp, float kq_scale, int il) const;
};

struct llm_build_inkling2 : public llm_graph_context {
    llm_build_inkling2(const llama_model & model, const llm_graph_params & params);

protected:
    struct no_build {};
    llm_build_inkling2(const llama_model & model, const llm_graph_params & params, no_build) :
        llm_graph_context(params), model(model) {}

    const llama_model & model;

    ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query);
    ggml_tensor * clip(ggml_tensor * cur, ggml_tensor * scale, float threshold);
    ggml_tensor * convolve(
            ggml_tensor * cur,
            ggml_tensor * weight,
            ggml_tensor * dynamic,
            ggml_tensor * state,
            ggml_tensor * history,
            llm_graph_input_rs * inp_rs,
            int64_t offset);
    ggml_tensor * control(ggml_tensor * cur, ggml_tensor * message, const llama_model::inkling2_loop_layer & loop, int ctrl);

    ggml_tensor * build_inputs();
    ggml_tensor * build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
            ggml_tensor * messages = nullptr, const llama_model::inkling2_loop_layer * loop = nullptr);
    void build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks);

    llm_graph_input_mem_hybrid_iswa_rel * inp  = nullptr;
    llm_graph_input_rs                  * recr = nullptr;

    ggml_tensor * inp_out_ids = nullptr;
    ggml_tensor * tau         = nullptr;

    ggml_tensor * mix_stack(const std::vector<ggml_tensor *> & list);
    std::map<std::vector<ggml_tensor *>, ggml_tensor *> mix_stacks;
    std::map<int64_t, ggml_tensor *> zero_sinks;
};

struct llm_build_inkling2_loop : public llm_build_inkling2 {
    llm_build_inkling2_loop(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_flint : public llm_graph_context {
    llm_build_flint(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_maple : public llm_graph_context {
    llm_build_maple(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_maion_coder : public llm_graph_context {
    llm_build_maion_coder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_kolibri1 : public llm_graph_context {
    llm_build_kolibri1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_beam : public llm_graph_context {
    llm_build_beam(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_granite_swa : public llm_graph_context {
    llm_build_granite_swa(const llama_model & model, const llm_graph_params & params);

private:
    const llama_model & model;

    ggml_tensor * build_attention_layer(
              ggml_tensor                  * cur,
              ggml_tensor                  * inp_pos,
              llm_graph_input_attn_kv_iswa * inp_attn,
        const int64_t                        n_embd_head,
        const int                            il);

    ggml_tensor * build_layer_ffn(
              ggml_tensor * cur,
              ggml_tensor * inpSA,
        const int           il);
};

struct llm_build_laguna : public llm_graph_context {
    llm_build_laguna(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_zaya1 : public llm_graph_context {
    llm_build_zaya1(const llama_model & model, const llm_graph_params & params);

private:
    llm_graph_qkv build_qkv_2d(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_q,
                  int64_t   n_k,
                  int64_t   n_v,
                      int   il) const;

    ggml_tensor * build_cca_block(
        const llama_model                & model_ref,
              ggml_tensor                * cur,
              ggml_tensor                * inp_pos,
              llm_graph_input_mem_hybrid * inp,
              int                          il);

    ggml_tensor * build_router_moe(
        const llama_model  & model_ref,
              ggml_tensor  * cur,
              ggml_tensor *& router_state,
              int            il);
};

struct llm_build_k2_horizon : public llm_graph_context {
    llm_build_k2_horizon(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_routed_value(const llama_layer & layer, ggml_tensor * cur, int il) const;
};

template <bool iswa>
struct llm_build_mellum : public llm_graph_context {
    llm_build_mellum(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_metis16 : public llm_build_mamba_base {
    llm_build_metis16(const llama_model & model, const llm_graph_params & params);

private:
    // memory bank of the current forward: keys [n_mem, n_entry, n_tokens], values [n_entry, n_mem, n_tokens]
    ggml_tensor * bank_k  = nullptr;
    ggml_tensor * bank_vt = nullptr;

    ggml_tensor * stream_mean(ggml_tensor * x) const;
    ggml_tensor * hc_read(ggml_tensor * x, ggml_tensor * mix, ggml_tensor * read, ggml_tensor * norm, int p, ggml_tensor ** mixed, int il) const;
    ggml_tensor * hc_write(ggml_tensor * mixed, ggml_tensor * write, ggml_tensor * update, int p) const;
    ggml_tensor * mem_read(const llama_model & model, ggml_tensor ** x) const;
    void          mem_write(const llama_model & model, ggml_tensor * x, ggml_tensor * summary,
                            ggml_tensor * entropy, ggml_tensor * confidence, ggml_tensor * cont, int entry);
    ggml_tensor * route_features(const llama_model & model, ggml_tensor * state, ggml_tensor * summary,
                                 ggml_tensor * diff, ggml_tensor * history) const;
};

struct llm_build_clover_moe : public llm_build_delta_net_base {
    const llama_model & model;

    llm_build_clover_moe(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_layer_attn(llm_graph_input_attn_kv * inp_attn, ggml_tensor * cur, ggml_tensor * inp_pos, int il);
    ggml_tensor * build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * cur, int il);
    ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il);
    ggml_tensor * build_norm_gated(ggml_tensor * input, ggml_tensor * weights, ggml_tensor * gate, int il);
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(ggml_tensor * input, int il);
};

struct llm_build_minimax_01 : public llm_graph_context {
    llm_build_minimax_01(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_raon1_mini : public llm_build_delta_net_base {
    llm_build_raon1_mini(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * helmert    = nullptr;
    ggml_tensor * identity   = nullptr;
    ggml_tensor * chart_base = nullptr;

    ggml_tensor * build_kda_conv1d(llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all,
                                   ggml_tensor * conv_state_all, int64_t qkv, ggml_tensor * projected,
                                   ggml_tensor * conv_w, int64_t d_conv, int64_t head_dim,
                                   int64_t n_heads, int64_t n_seq_tokens, int64_t n_seqs);
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * fn, ggml_tensor * scale,
                               ggml_tensor * base, ggml_tensor ** post, ggml_tensor ** comb, int il);
    ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * branch,
                                ggml_tensor * post, ggml_tensor * comb, int il);
    ggml_tensor * build_rda_gate(ggml_tensor * x, ggml_tensor * ssm_a);
    ggml_tensor * build_rda_layer(ggml_tensor * cur, const llama_layer & layer,
                                  llm_graph_input_rs * inp_rs, int il);
    ggml_tensor * build_mla_layer(ggml_tensor * cur, const llama_layer & layer,
                                  llm_graph_input_attn_k * inp_attn_k, int il);
    ggml_tensor * build_situ_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * gate,
                                 ggml_tensor * down, int il);
};

struct llm_build_xing4_0 : public llm_graph_context {
    llm_build_xing4_0(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * hc_fn, ggml_tensor * hc_scale,
                               ggml_tensor * hc_base, ggml_tensor ** post, ggml_tensor ** comb, int il) const;
    ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * weights, int il) const;
    ggml_tensor * build_hc_sinkhorn(ggml_tensor * comb, int il) const;
    ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * residual,
                                ggml_tensor * post, ggml_tensor * comb, int il) const;
};

template <bool is_enc>
struct llm_build_eagle3 : public llm_graph_context {
    llm_build_eagle3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma4_assistant : public llm_graph_context {
    llm_build_gemma4_assistant(const llama_model & model, const llm_graph_params & params);
};
