#include "models.h"

#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <cmath>

//
// Mistral NemoChonk text model: hyper-connection streams carry the residual. A layer reads its input from the
// streams and writes its output back: a gated delta-product (GDP) layer or an MQA layer over the cells its lightning
// indexer selects, then a squared-ReLU FFN or a shortcut latent MoE that routes from the streams as the layer found
// them.
//
// ref: https://github.com/ggml-org/llama.cpp/pull/35028
//

llm_build_nemochonk::llm_build_nemochonk(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params),
    model(model) {
    ggml_tensor * inp_embd = build_inp_embd(model.tok_embd);
    cb(inp_embd, "inp_embd", -1);

    // no positional encoding: the GDP layers carry the order
    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_stream = hparams.dsv4_hc_mult;

    // the streams [n_stream, n_embd*n_tokens] start as copies of the embeddings
    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, inp_embd, 1, n_embd*n_tokens),
            n_stream, n_embd*n_tokens, 1, 1);

    // a read sums the streams weighted by w and normalizes the sum
    const auto read = [&](ggml_tensor * w, ggml_tensor * norm, int il) {
        ggml_tensor * sum = build_lora_mm(w, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    // a write mixes the streams and adds the update to each, weighted by w
    const auto write = [&](ggml_tensor * mix, ggml_tensor * w, ggml_tensor * update) {
        ggml_tensor * w_col = ggml_reshape_2d(ctx0, w, 1, n_stream);
        ggml_tensor * u_row = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w_col, u_row));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur    = read(layer.hc_attn_read, layer.attn_norm, il);
        ggml_tensor * routed = layer.hc_moe_read ? read(layer.hc_moe_read, layer.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        cb(cur, "attn_out", il);
        write(layer.hc_attn_mix, layer.hc_attn_write, cur);

        if (layer.ffn_norm) {
            cur = read(layer.hc_ffn_read, layer.ffn_norm, il);
            cb(cur, "ffn_norm", il);
            if (routed) {
                cur = build_moe(cur, routed, il);
            } else {
                cur = build_ffn(cur,
                        layer.ffn_up,   nullptr, nullptr,
                        nullptr,        nullptr, nullptr,
                        layer.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            cb(cur, "ffn_out", il);
            write(layer.hc_ffn_mix, layer.hc_ffn_write, cur);
        }

        cb(streams, "l_out", il);
    }

    ggml_tensor * cur = read(model.hc_head_read, model.output_norm, -1);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llm_build_nemochonk::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & layer    = model.layers[il];
    const auto * mctx_cur = inp->mctx;

    const int64_t h        = hparams.ssm_n_group;           // heads
    const int64_t d        = hparams.ssm_d_state;           // key head size, the side of the square state
    const int64_t v        = hparams.ssm_d_inner / h;       // value head size
    const int64_t r        = hparams.ssm_householder_count; // updates a token
    const int64_t t        = ubatch.n_seq_tokens;
    const int64_t s        = ubatch.n_seqs;
    const int64_t n_conv   = hparams.ssm_d_conv - 1;
    const int64_t channels = h*(d + r*(d + v));

    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    const auto kv_head = mctx_cur->get_head();

    // a token's channels: q [h, d], then k [r, h, d] and v [r, h, v]
    ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(layer.wq, x), build_lora_mm(layer.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(layer.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    cb(qkv, "qkv_mixed", il);

    // the convolution reads the cached last n_conv inputs of each sequence before the ubatch's
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_states     = build_rs(inp, conv_states_all, hparams.n_embd_r(), s);
    conv_states = ggml_reshape_3d(ctx0, conv_states, n_conv, channels, s);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, ggml_transpose(ctx0, qkv), 0);
    cb(conv_input, "conv_input", il);

    ggml_tensor * last_conv_states = ggml_view_3d(ctx0, conv_input, n_conv, channels, s,
            conv_input->nb[1], conv_input->nb[2], (conv_input->ne[0] - n_conv)*ggml_element_size(conv_input));
    ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, last_conv_states,
                ggml_view_2d(ctx0, conv_states_all, n_conv*channels, s, conv_states_all->nb[1],
                    kv_head*n_conv*channels*ggml_element_size(conv_states_all))));

    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, layer.ssm_conv1d));
    cb(mixed, "conv_output_silu", il);

    const auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    ggml_tensor * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    ggml_tensor * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    ggml_tensor * value = part(h*d*(1 + r), v, r);

    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, x));
    ggml_tensor * g    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(layer.ssm_alpha, x), layer.ssm_dt_b));
    g = ggml_mul(ctx0, g, layer.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // a token decays the state on its first update and reads it after its last
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta net keeps a square state: v pads to d
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);

    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), s);
    state = ggml_reshape_4d(ctx0, state, d, d, h, s);

    auto [out, new_state] = build_delta_net(
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    cb(out, "attn_output", il);
    cb(new_state, "new_state", il);

    ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, new_state,
                ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), s, ssm_states_all->nb[1],
                    kv_head*hparams.n_embd_s()*ggml_element_size(ssm_states_all))));

    // a token's output is the read after its last update, the first v of each head; the chunked delta net returns
    // a permuted view, so the sequences keep their own stride
    out = ggml_view_4d(ctx0, out, v, h, t, s, out->nb[1], r*out->nb[2], out->nb[3], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);

    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(layer.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), layer.ssm_norm);
    cb(out, "gdp_out", il);

    return build_lora_mm(layer.wo, out);
}

ggml_tensor * llm_build_nemochonk::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & layer    = model.layers[il];
    auto       * inp_attn = inp->get_attn();

    // NemoChonk always builds llama_memory_hybrid_idx, so this downcast is safe
    const auto * mctx_idx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    GGML_ASSERT(mctx_idx != nullptr && mctx_idx->get_n_kv() == inp_attn->mctx->get_n_kv() &&
            "the indexer cache must track the attention cache cell for cell");

    const int64_t n_head_kv_l = hparams.n_head_kv(il);
    const int64_t n_idx_dim   = hparams.indexer_head_size;
    const int64_t n_idx_head  = hparams.indexer_n_head;
    const float   kq_scale    = 1.0f/sqrtf(float(n_embd_head_k));

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, x), n_embd_head_k, n_head,      n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, x), n_embd_head_k, n_head_kv_l, n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, x), n_embd_head_v, n_head_kv_l, n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);

    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, x);
    ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
    ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1, n_tokens);
    cb(ik, "indexer_k", il);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs(), il));

    // while the cache holds no more cells than the indexer selects, a token attends to all it sees
    const int64_t n_kv  = mctx_idx->get_n_kv();
    const int64_t n_top = hparams.indexer_top_k;
    if (n_kv <= n_top) {
        return build_attn(inp_attn, layer.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
    }

    ik = mctx_idx->get_k(ctx0, il);
    const int64_t n_stream = ik->ne[3];

    ggml_tensor * iq = build_norm(x, layer.indexer_q_norm, layer.indexer_q_norm_b, LLM_NORM, il);
    iq = ggml_reshape_4d(ctx0, build_lora_mm(layer.indexer_attn_q_b, iq), n_idx_dim, n_idx_head, n_tokens/n_stream, n_stream);
    ggml_tensor * iw = ggml_scale(ctx0, build_lora_mm(layer.indexer_proj, x), 1.0f/sqrtf(float(n_idx_dim*n_idx_head)));
    iw = ggml_reshape_4d(ctx0, iw, n_idx_head, n_tokens/n_stream, 1, n_stream);

    ggml_tensor * kq_mask = inp_attn->get_kq_mask();

    // the tiled select hands the selected cells of each token to sparse flash attention without a dense mask
    const ggml_tensor * k_attn = inp_attn->mctx->get_k(ctx0, il);
    const ggml_tensor * v_attn = inp_attn->mctx->get_v(ctx0, il);
    const int64_t       n_tile = indexer_tile_tokens(n_kv, n_tokens);
    if (n_stream == 1 && kq_mask->type == GGML_TYPE_F16 && k_attn->ne[3] == 1 &&
            can_use_fa_sparse_idx(model.dev_layer(il), n_embd_head_k, n_embd_head_v, n_tokens, n_kv,
                n_head, n_head_kv_l, 1, n_top, k_attn->type, v_attn->type, false) &&
            can_use_lightning_indexer_select(model.dev_layer(il), n_idx_dim, n_idx_head, n_tokens, n_kv, ik->type,
                0, n_top, 0, n_kv, 0, 0, n_tile, /*use_visible=*/false, /*per_token_weights=*/true)) {
        ggml_tensor * sel = ggml_lightning_indexer_select(ctx0, iq, ik, iw, kq_mask, nullptr, nullptr,
                (int32_t) n_top, (int32_t) n_kv, 0, 0, (int32_t) n_tile);
        cb(sel, "kq_mask_dsa", il);
        ggml_build_forward_expand(gf, sel);
        return build_attn(inp_attn, layer.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il,
                sel, n_top);
    }

    ggml_tensor * idx_mask = kq_mask->type == GGML_TYPE_F16 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, idx_mask);
    cb(score, "indexer_score", il);

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top));
    cb(top_k, "indexer_top_k", il);

    ggml_tensor * sel = build_top_k_mask(kq_mask, top_k, model.dev_layer(il), il);
    cb(sel, "kq_mask_dsa", il);

    return build_attn(inp_attn, layer.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il,
            sel, n_top);
}

ggml_tensor * llm_build_nemochonk::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & layer = model.layers[il];

    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, routed);
    cb(logits, "ffn_moe_logits", il);

    // the routed experts run in the latent space
    ggml_tensor * latent = build_lora_mm(layer.ffn_latent_down, routed);
    cb(latent, "ffn_latent_down", il);

    latent = build_moe_ffn(latent,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    cb(latent, "ffn_moe_out", il);

    ggml_tensor * shared = build_ffn(x,
            layer.ffn_up_shexp,   nullptr, nullptr,
            nullptr,              nullptr, nullptr,
            layer.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    cb(shared, "ffn_shexp", il);

    return ggml_add(ctx0, shared, build_lora_mm(layer.ffn_latent_up, latent));
}
