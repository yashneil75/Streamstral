#include "llama-graph.h"
#include "llama-attn-spill.h"

#include "llama-impl.h"
#include "llama-kimi-compat.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "ssd/cpu-runtime.h"
#include "ssd/expert-homes.h"
#include "ssd/model-adapter.h"
#include "ssd/ple-reader.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-mmap.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <cassert>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

// dedup helpers

static bool sched_supports_range_kq_mask(ggml_backend_sched_t sched) {
    const char * env = std::getenv("GGML_FA_RANGE_MASK");
    if (env != nullptr && std::strcmp(env, "0") == 0) {
        return false;
    }
    if (sched == nullptr) {
        return true;
    }

    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    if (n_backends <= 0) {
        return true;
    }

    alignas(GGML_MEM_ALIGN) uint8_t buf[16384];
    GGML_ASSERT(sizeof(buf) >= 10 * ggml_tensor_overhead());
    const ggml_init_params ip = {
        /*.mem_size   =*/ sizeof(buf),
        /*.mem_buffer =*/ buf,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 64, 4, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 64, 4, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 64, 4, 1);
    ggml_tensor * md = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 64, 1, 1);
    ggml_tensor * mr = ggml_new_tensor_4d(ctx, GGML_TYPE_I32,  2, 64, 1, 1);
    ggml_tensor * op_dense = ggml_flash_attn_ext(ctx, q, k, v, md, 1.0f, 0.0f, 0.0f);
    ggml_tensor * op_range = ggml_flash_attn_ext(ctx, q, k, v, mr, 1.0f, 0.0f, 0.0f);

    bool ok = true;
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_supports_op(backend, op_dense) && !ggml_backend_supports_op(backend, op_range)) {
            ok = false;
            break;
        }
    }

    ggml_free(ctx);
    return ok;
}

static bool want_range_kq_mask(
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        llm_arch arch,
        ggml_backend_sched_t sched) {
    if (!cparams.flash_attn) {
        return false;
    }
    // T5 passes kq_b != nullptr to build_attn_mha (disabling flash attention);
    // Kimi-K3.1 and NemoChonk still need a dense attention mask for their indexer fallback.
    if (arch == LLM_ARCH_T5 || arch == LLM_ARCH_T5ENCODER || arch == LLM_ARCH_KIMI_K31 || arch == LLM_ARCH_NEMOCHONK ||
        arch == LLM_ARCH_MINIMAX_M3 ||
        arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }
    if (!sched_supports_range_kq_mask(sched)) {
        return false;
    }
    return mctx->can_use_range_kq_mask(ubatch, cparams);
}

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        llm_arch arch,
        ggml_backend_sched_t sched,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    ggml_tensor * res = nullptr;
    if (!force_f16 && want_range_kq_mask(mctx, ubatch, cparams, arch, sched)) {
        res = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, n_tokens/n_stream, 1, n_stream);
    } else {
        // flash attention and the lightning indexer require an f16 mask
        const auto type = (force_f16 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    }
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        int64_t prev_n_kv,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        llm_arch arch,
        ggml_backend_sched_t sched,
        bool force_f16 = false) {
    const auto n_kv       = mctx->get_n_kv();
    const auto n_tokens   = ubatch.n_tokens;
    const auto n_stream   = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    const bool want_range = !force_f16 && want_range_kq_mask(mctx, ubatch, cparams, arch, sched);
    const bool is_range   = kq_mask->type == GGML_TYPE_I32;

    bool res = true;

    res &= (is_range == want_range);
    res &= (prev_n_kv == n_kv);
    res &= (kq_mask->ne[0] == (is_range ? 2 : n_kv));
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

// impl

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat   (ctx, rot, res);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

void llm_graph_input_embd::prefetch(const llama_ubatch * ubatch) {
    if (ple_reader && ple_region_idx != SIZE_MAX && ubatch->token) {
        if (ple_reader->submit_async(ple_region_idx, ubatch->token, size_t(ubatch->n_tokens))) {
            return;
        }
    }
    // the batch's rows of a mapped table come in as one read each, before the lookup faults them in
    if (table && ubatch->token) {
        (void) llama_prefetch_rows(table->data, ggml_row_size(table->type, table->ne[0]), table->ne[1],
            ubatch->token, size_t(ubatch->n_tokens));
    }
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_mtp_h::set_input(const llama_ubatch * ubatch) {
    const size_t bytes = size_t(ubatch->n_tokens) * h->ne[0] * sizeof(float);
    GGML_ASSERT(src != nullptr && src->size() * sizeof(float) >= bytes && "an MTP draft step needs its hidden states");
    ggml_backend_tensor_set(h, src->data(), 0, bytes);
}

bool llm_graph_input_mtp_h::can_reuse(const llm_graph_params & params) {
    return h && h->ne[1] == params.ubatch.n_tokens && src == params.mtp_h;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL)) // qwen3 reranking & embedding models use last token
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= s_copy_extra->ne[0] == mctx->get_n_rs() - params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= keep == mctx->get_keep();

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swq_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = ubatch->n_tokens;
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (cparams.causal_attn && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    GGML_ASSERT(self_kq_mask);
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(self_kq_mask->buffer));
    if (self_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    } else {
        fill_mask((float       *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_kq_mask_swa);
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(self_kq_mask_swa->buffer));
        if (self_kq_mask_swa->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        } else {
            fill_mask((float       *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);
    mctx->set_input_v_idxs(self_v_idxs, ubatch);

    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->set_input_v_rot(self_v_rot);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    res &= self_generation == mctx->get_generation();

    res &= can_reuse_kq_mask(self_kq_mask, self_n_kv, mctx, params.ubatch, params.cparams, params.arch, params.sched);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    res &= self_generation == this->mctx->get_generation();
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
        res &= self_generation_idx == mctx_msa->get_idx()->get_generation();
    }

    res &= can_reuse_kq_mask(self_kq_mask, self_n_kv, this->mctx, params.ubatch, params.cparams, params.arch, params.sched);

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    this->mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    res &= self_generation == mctx->get_generation();

    res &= can_reuse_kq_mask(self_kq_mask, self_n_kv, mctx, params.ubatch, params.cparams, params.arch, params.sched);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers reuse the indexer mask
    if (self_kq_mask_mla && self_kq_mask_mla->buffer) {
        mctx->get_mla()->set_input_kq_mask(self_kq_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);
    // A pooled mask or compact prefix counts can leave the dense indexer mask unallocated.
    if (self_kq_mask_lid && self_kq_mask_lid->buffer) {
        mctx->get_lid()->set_input_kq_mask(self_kq_mask_lid, ubatch, cparams.causal_attn);
    }
    if (self_kq_visible_lid && self_kq_visible_lid->buffer) {
        mctx->get_lid()->set_input_kq_visible(self_kq_visible_lid, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;
    res &= self_generation_mla == mctx->get_mla()->get_generation();
    res &= self_generation_lid == mctx->get_lid()->get_generation();

    res &= can_reuse_kq_mask(self_kq_mask_mla, self_n_kv_mla, mctx->get_mla(), params.ubatch, params.cparams, params.arch, params.sched);
    res &= can_reuse_kq_mask(self_kq_mask_lid, self_n_kv_lid, mctx->get_lid(), params.ubatch, params.cparams, params.arch, params.sched, true);
    const bool want_vis_lid = mctx->get_lid()->can_use_prefix_visible_kq_mask(params.ubatch, params.cparams);
    res &= (want_vis_lid == (self_kq_visible_lid != nullptr));
    if (self_kq_visible_lid != nullptr) {
        res &= self_kq_visible_lid->ne[0] == params.ubatch.n_tokens;
    }

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }
    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->get_base()->set_input_v_rot(self_v_rot);
    }

    if (self_k_rot_swa && self_k_rot_swa->buffer) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }

    if (self_v_rot_swa && self_v_rot_swa->buffer) {
        mctx->get_swa()->set_input_v_rot(self_v_rot_swa);
    }
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    res &= self_generation     == mctx->get_base()->get_generation();
    res &= self_generation_swa == mctx->get_swa()->get_generation();

    res &= can_reuse_kq_mask(self_kq_mask,     self_n_kv,     mctx->get_base(), params.ubatch, params.cparams, params.arch, params.sched);
    res &= can_reuse_kq_mask(self_kq_mask_swa, self_n_kv_swa, mctx->get_swa(),  params.ubatch, params.cparams, params.arch, params.sched);

    return res;
}

//
// DSV4 graph inputs (port of upstream llm_graph_input_dsv4_raw / llm_graph_input_dsv4)
//

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool llama_fa_sparse_idx_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_FA_SPARSE_IDX");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_i32(inp.kq_visible, plan.n_visible);

    if (debug) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    if (inp.kq_visible) {
        res &= dsv4_can_reuse_tensor_1d(inp.kq_visible, plan.n_visible.size());
    }
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        // fork: no fused lightning indexer (upstream cparams.fused_lid), so the indexer mask is always F32
        const bool use_f16 = strcmp(name, "lid") != 0 && cparams.flash_attn;

        inp.kq_visible = dsv4_build_input_1d(ctx, GGML_TYPE_I32, n_tokens,
                std::string("dsv4_") + name + "_kq_visible");
        inp.kq_mask = ggml_row_mask(ctx, inp.kq_visible,
                use_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_stream);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_kq_raw_idxs && self_kq_raw_idxs->buffer) {
        mctx->set_input_kq_raw_idxs(self_kq_raw_idxs, ubatch, cparams.causal_attn);
    }

    // fork: also guard on the buffer (an unused rotation input is not allocated)
    if (self_k_rot && self_k_rot->buffer) {
        mctx->set_input_k_rot(self_k_rot);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);

    if (inp_csa.k_rot && inp_csa.k_rot->buffer) {
        mctx->get_csa()->set_input_k_rot(inp_csa.k_rot);
    }

    if (inp_hca.k_rot && inp_hca.k_rot->buffer) {
        mctx->get_hca()->set_input_k_rot(inp_hca.k_rot);
    }

    if (inp_lid.k_rot && inp_lid.k_rot->buffer) {
        mctx->get_lid()->set_input_k_rot(inp_lid.k_rot);
    }
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_kq_mask && inp_raw->self_kq_mask->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_kq_mask, raw_ctx, params.ubatch, n_stream);
    }
    if (inp_raw->self_kq_raw_idxs && inp_raw->self_kq_raw_idxs->buffer) {
        const int64_t n_raw     = raw_ctx->get_n_kv();
        const int64_t n_raw_max = std::min<int64_t>(n_raw, params.hparams.n_swa);
        res &= (inp_raw->self_kq_raw_n_kv == n_raw);
        res &= (inp_raw->self_kq_raw_idxs->ne[0] == n_raw_max);
        res &= (inp_raw->self_kq_raw_idxs->ne[1] == params.ubatch.n_tokens / n_stream);
        res &= (inp_raw->self_kq_raw_idxs->ne[2] == 1);
        res &= (inp_raw->self_kq_raw_idxs->ne[3] == n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_kq_mask);

    const int64_t n_enc    = cross_kq_mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(cross_kq_mask->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_kq_mask->data);
    } else {
        fill_mask((float *) cross_kq_mask->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    if (inp_attn->self_kq_mask->buffer) {
        mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (inp_attn->self_k_rot) {
        mctx->get_attn()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        mctx->get_attn()->set_input_v_rot(inp_attn->self_v_rot);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    res &= inp_attn->self_generation == mctx->get_attn()->get_generation();

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, inp_attn->self_n_kv, mctx->get_attn(), params.ubatch, params.cparams, params.arch, params.sched);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->keep == mctx->get_recr()->get_keep();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers supply their own (e.g. glm5-next DSA)
    if (inp_attn->self_kq_mask && inp_attn->self_kq_mask->buffer) {
        mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }
    if (inp_attn->self_kq_visible && inp_attn->self_kq_visible->buffer) {
        mctx->get_attn()->set_input_kq_visible(inp_attn->self_kq_visible, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    res &= inp_attn->self_generation == mctx->get_attn()->get_generation();

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, inp_attn->self_n_kv, mctx->get_attn(), params.ubatch, params.cparams, params.arch, params.sched);
    if (params.arch == LLM_ARCH_KIMI_K31) {
        const bool want_vis = mctx->get_attn()->can_use_prefix_visible_kq_mask(params.ubatch, params.cparams);
        res &= (want_vis == (inp_attn->self_kq_visible != nullptr));
        if (inp_attn->self_kq_visible != nullptr) {
            res &= inp_attn->self_kq_visible->ne[0] == params.ubatch.n_tokens;
        }
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->keep == mctx->get_recr()->get_keep();

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);

        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (inp_attn->self_k_rot) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (inp_attn->self_k_rot_swa) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (inp_attn->self_v_rot_swa) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
        res &= inp_attn->self_generation == attn_ctx->get_base()->get_generation();

        res &= can_reuse_kq_mask(inp_attn->self_kq_mask, inp_attn->self_n_kv, attn_ctx->get_base(), params.ubatch, params.cparams, params.arch, params.sched);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
        res &= inp_attn->self_generation_swa == attn_ctx->get_swa()->get_generation();

        res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, inp_attn->self_n_kv_swa, attn_ctx->get_swa(), params.ubatch, params.cparams, params.arch, params.sched);
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->keep == mctx->get_recr()->get_keep();

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos && self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }

    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);

        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos_swa && self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }

    if (inp_attn->self_k_rot && inp_attn->self_k_rot->buffer) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot && inp_attn->self_v_rot->buffer) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (inp_attn->self_k_rot_swa && inp_attn->self_k_rot_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (inp_attn->self_v_rot_swa && inp_attn->self_v_rot_swa->buffer) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
        res &= inp_attn->self_generation == attn_ctx->get_base()->get_generation();
        res &= can_reuse_kq_mask(inp_attn->self_kq_mask, inp_attn->self_n_kv, attn_ctx->get_base(), params.ubatch, params.cparams, params.arch, params.sched);
    }

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
        res &= inp_attn->self_generation_swa == attn_ctx->get_swa()->get_generation();
        res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, inp_attn->self_n_kv_swa, attn_ctx->get_swa(), params.ubatch, params.cparams, params.arch, params.sched);
    }

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0]       == mctx->get_recr()->get_n_rs();
    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;
    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->keep == mctx->get_recr()->get_keep();

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

namespace {
struct spilled_fa_counts {
    int host       = 0;
    int ssd_stream = 0;
};

struct spilled_fa_registry {
    std::mutex mtx;
    std::unordered_map<const ggml_cgraph *, spilled_fa_counts> counts;
};

spilled_fa_registry & get_spilled_fa_registry() {
    static spilled_fa_registry reg;
    return reg;
}

void set_spilled_fa_counts(const ggml_cgraph * gf, int host, int ssd_stream) {
    if (!gf) {
        return;
    }
    auto & reg = get_spilled_fa_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    reg.counts[gf] = { host, ssd_stream };
}

void erase_spilled_fa_count(const ggml_cgraph * gf) {
    if (!gf) {
        return;
    }
    auto & reg = get_spilled_fa_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    reg.counts.erase(gf);
}
} // namespace

int llm_graph_result::spilled_fa_count(const ggml_cgraph * gf) {
    if (!gf) {
        return 0;
    }
    auto & reg = get_spilled_fa_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    const auto it = reg.counts.find(gf);
    return it != reg.counts.end() ? it->second.host : 0;
}

int llm_graph_result::ssd_stream_fa_count(const ggml_cgraph * gf) {
    if (!gf) {
        return 0;
    }
    auto & reg = get_spilled_fa_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    const auto it = reg.counts.find(gf);
    return it != reg.counts.end() ? it->second.ssd_stream : 0;
}

llm_graph_result::~llm_graph_result() {
    if (n_spilled_fa > 0 || n_ssd_stream_fa > 0) {
        erase_spilled_fa_count(gf);
    }
}

void llm_graph_result::reset() {
    if (n_spilled_fa > 0 || n_ssd_stream_fa > 0) {
        erase_spilled_fa_count(gf);
        n_spilled_fa    = 0;
        n_ssd_stream_fa = 0;
    }
    n_pinned_fa     = 0;
    n_pinned_cpu_fa = 0;
    pinned_fa_bytes = 0;
    cpu_sink_nodes.clear();
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_argmax      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);
    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();

    params = {};

    inputs.clear();

    if (!ctx_compute) {
        // Let ggml_init own the metadata buffer via ggml_aligned_malloc/ggml_aligned_free
        // (vm_allocate/vm_deallocate on macOS) so large graph metadata never zero-fills unused
        // slots or lingers in the heap allocator's free cache after scheduler teardown.
        const size_t mem_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_init_params init_params = {
            /*.mem_size   =*/ mem_size,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute.reset(ggml_init(init_params));
    } else {
        ggml_reset(ctx_compute.get());
    }

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::prefetch_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->prefetch(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_argmax != nullptr) {
        ggml_set_output(t_argmax);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    for (size_t il = 0; il < params.cparams.embeddings_layer_inp.size(); ++il) {
        if (params.cparams.embeddings_layer_inp[il]) {
            GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
            ggml_set_output(t_layer_inp[il]);
        }
    }
    for (auto & [seq_id, t] : t_sampled) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_probs) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_logits) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_candidates) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    arch             (params.arch),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_ctx_reserve    (params.n_ctx_reserve),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (cparams.warmup ? hparams.n_expert : hparams.n_expert_used),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    cpu_sink_decode  (params.cpu_sink_decode),
    cpu_sink_prefill (params.cpu_sink_prefill),
    cpu_sink_prefill_hint (params.cpu_sink_prefill_hint),
    cpu_sink_runtime (params.cpu_sink_runtime),
    expert_homes     (params.expert_homes),
    mtp_h            (params.mtp_h),
    mtp_argmax       (params.mtp_argmax),
    kv_cpu_decode_costs (params.kv_cpu_decode_costs),
    ple_reader       (params.ple_reader),
    inkling2_rel_bias_budget_bytes (params.inkling2_rel_bias_budget_bytes),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    model_ref        (params.model),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}

ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s,
            ggml_prec   prec) const {
    const auto mul_mat = [&](ggml_tensor * weight, ggml_tensor * input) {
        ggml_tensor * product = ggml_mul_mat(ctx0, weight, input);
        ggml_mul_mat_set_prec(product, prec);
        return product;
    };
    ggml_tensor * res = mul_mat(w, cur);

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = mul_mat(lw->b, mul_mat(lw->a, cur));

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    if (w_s) {
        res = ggml_mul(ctx0, res, w_s);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids) const {
    ggml_tensor * res = ggml_mul_mat_id(ctx0, w, cur, ids);
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    const int64_t n_embd_q  = n_embd_head * n_head;
    const int64_t n_embd_kv = n_embd_head * n_head_kv;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        Qcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head,    n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1], 0);
        Kcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q));
        Vcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q + n_embd_kv));
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur, layer.wq_s);
        cb(Qcur, "Qcur", il);
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            cb(Qcur, "Qcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        cb(Kcur, "Kcur", il);
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            cb(Kcur, "Kcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        cb(Vcur, "Vcur", il);
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            cb(Vcur, "Vcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    }

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    return { Qcur, Kcur, Vcur };
}


// relu(x), or relu(L*tanh(x/L)) with L = limit > 0, the soft clamp of NemoChonk's squared ReLU
static ggml_tensor * build_relu_clamp(ggml_context * ctx, ggml_tensor * x, float limit) {
    if (limit > 0) {
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
    }
    return ggml_relu(ctx, x);
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                // Step35: HF clamps gate (after SiLU) and up before multiplication
                // DeepSeek-V4.1: same limit on the shared expert, computed by the fused swiglu_clamp op (as upstream)
                if ((arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
                     arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_GLM5_NEXT) && il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);

                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);

                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_prefetch_hint(
         ggml_tensor * ffn_inp,
         ggml_tensor * next_norm,
         ggml_tensor * next_gate_inp,
         ggml_tensor * next_exp_probs_b,
llama_expert_gating_func_type gating_op,
             int64_t   n_expert,
                 int   il) {
    // a decode step's prediction is a row each (the sink's decode node gives the rows' to the next layer's prefetch)
    const int phys = cpu_sink_runtime ? cpu_sink_runtime->physical_layer(il) : il;
    const int next_phys = cpu_sink_runtime ? cpu_sink_runtime->physical_layer(il + 1) : il + 1;
    if (!cpu_sink_runtime || !next_gate_inp || next_phys != phys + 1 || !cpu_sink_runtime->can_prefetch_after(phys) || !(cpu_sink_prefill ? cpu_sink_prefill_hint : cpu_sink_decode)) {
        return nullptr;
    }
    if (expert_homes && (expert_homes->is_held(phys) || expert_homes->is_held(next_phys))) {
        return nullptr;
    }
    // a router that reads the stream as it is has no norm of its own
    ggml_tensor * x = next_norm ? build_norm(ffn_inp, next_norm, nullptr, LLM_NORM_RMS, il) : ffn_inp;
    ggml_tensor * logits = build_lora_mm(next_gate_inp, x, nullptr, GGML_PREC_F32);
    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:       probs = ggml_soft_max(ctx0, logits); break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:       probs = ggml_sigmoid(ctx0, logits); break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); break;
        default: return nullptr; // the selection does not follow the logits alone
    }
    if (next_exp_probs_b) {
        probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, next_exp_probs_b);
    }
    // every rank the next router selects: the sink reads the first prefetch.depth of them and keeps
    // statistics of all (a full sort, so the first k are the same at any width)
    ggml_tensor * hint = ggml_argsort_top_k(ctx0, probs, int(std::min<int64_t>(hparams.n_expert_used, n_expert)));
    cb(hint, "ffn_moe_prefetch_hint", il);
    return hint;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
             int64_t   expert_hard_top_k,
               float   expert_mass_threshold,
             int64_t   expert_mass_min,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * selected_experts_in) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s,
        expert_hard_top_k,
        expert_mass_threshold,
        expert_mass_min,
        post_exp_norm,
        post_exp_norm_eps,
        selected_experts_in
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
             int64_t   expert_hard_top_k,
               float   expert_mass_threshold,
             int64_t   expert_mass_min,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * selected_experts_in) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    // A prefill microbatch can request no logits. Last-layer output pruning
    // then leaves an empty FFN; it must not enter an I/O/compute executor.
    if (n_tokens == 0) {
        return ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 0);
    }
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        const bool fp32_logits = arch == LLM_ARCH_ERGO || gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32;
        logits = build_lora_mm(gate_inp, cur, nullptr, fp32_logits ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts =
            llama_moe_should_use_plain_top_k(arch, hparams)
            ? ggml_top_k(ctx0, selection_probs, n_expert_used)
            : ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    const bool expert_hard_reduction =
        expert_hard_top_k > 0 && expert_hard_top_k < n_expert_used;
    const bool expert_mass_reduction = expert_mass_threshold > 0.0f;
    const bool expert_mass_within_top_k = expert_hard_reduction && expert_mass_reduction;
    GGML_ASSERT(expert_hard_top_k >= 0 && expert_hard_top_k <= n_expert_used);

    ggml_tensor * route_scores = nullptr;
    if (expert_hard_reduction) {
        ggml_tensor * trace_selection_probs = ggml_reshape_3d(ctx0, selection_probs, 1, n_expert, n_tokens);
        route_scores = ggml_get_rows(ctx0, trace_selection_probs, selected_experts);
        cb(route_scores, "ffn_moe_route_scores", il);
    }

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        weights_sum = llm_moe_weights_denominator(ctx0, weights_sum, arch, hparams.expert_weights_norm_eps);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }

    if (expert_hard_reduction || expert_mass_reduction) {
        GGML_ASSERT(expert_mass_threshold <= 1.0f);
        GGML_ASSERT(!expert_mass_reduction ||
            (expert_mass_min >= 1 && expert_mass_min <= n_expert_used));
        GGML_ASSERT(!expert_mass_within_top_k || expert_mass_min <= expert_hard_top_k);

        // ggml_top_k does not promise rank order. Sort the selected slots by
        // the same biased selection score for hard top-k reduction, or by their
        // normalized, unbiased routing weights for cumulative-mass reduction.
        ggml_tensor * weights_2d = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        ggml_tensor * cap_keep = nullptr;
        if (expert_mass_within_top_k) {
            // First select the cap by the model's biased routing score.  The
            // cumulative-mass threshold is then measured after renormalizing
            // the unbiased weights inside that capped candidate set.
            ggml_tensor * cap_ranking = ggml_reshape_2d(ctx0, route_scores, n_expert_used, n_tokens);
            ggml_tensor * cap_order = ggml_argsort(ctx0, cap_ranking, GGML_SORT_ORDER_DESC);
            cb(cap_order, "ffn_moe_mass_cap_order", il);

            ggml_tensor * selected_rows = ggml_reshape_3d(ctx0, selected_experts, 1, n_expert_used, n_tokens);
            selected_experts = ggml_get_rows(ctx0, selected_rows, cap_order);
            selected_experts = ggml_reshape_2d(ctx0, selected_experts, n_expert_used, n_tokens);
            cb(selected_experts, "ffn_moe_mass_cap_topk", il);

            ggml_tensor * weight_rows = ggml_reshape_3d(ctx0, weights_2d, 1, n_expert_used, n_tokens);
            weights = ggml_get_rows(ctx0, weight_rows, cap_order);
            weights_2d = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

            route_scores = ggml_get_rows(ctx0, route_scores, cap_order);

            ggml_tensor * cap_prefix = ggml_view_2d(
                ctx0, weights_2d, expert_hard_top_k, n_tokens, weights_2d->nb[1], 0);
            cap_prefix = ggml_cont(ctx0, cap_prefix);
            cap_prefix = ggml_scale_bias(ctx0, cap_prefix, 0.0f, 1.0f);
            ggml_tensor * cap_tail = ggml_view_2d(
                ctx0, weights_2d, n_expert_used - expert_hard_top_k, n_tokens,
                weights_2d->nb[1], expert_hard_top_k * weights_2d->nb[0]);
            cap_tail = ggml_cont(ctx0, cap_tail);
            cap_tail = ggml_scale(ctx0, cap_tail, 0.0f);
            cap_keep = ggml_concat(ctx0, cap_prefix, cap_tail, 0);
            cb(cap_keep, "ffn_moe_mass_cap_keep", il);

            weights_2d = ggml_mul(ctx0, weights_2d, cap_keep);
            ggml_tensor * cap_sum = ggml_sum_rows(ctx0, weights_2d);
            cap_sum = ggml_clamp(ctx0, cap_sum, 6.103515625e-5, INFINITY);
            weights_2d = ggml_div(ctx0, weights_2d, cap_sum);
            cb(weights_2d, "ffn_moe_mass_cap_weights_norm", il);
        }

        ggml_tensor * ranking = expert_hard_reduction && !expert_mass_reduction
            ? ggml_reshape_2d(ctx0, route_scores, n_expert_used, n_tokens)
            : weights_2d;
        ggml_tensor * slot_order = ggml_argsort(ctx0, ranking, GGML_SORT_ORDER_DESC);
        cb(slot_order, "ffn_moe_mass_order", il);

        ggml_tensor * selected_rows = ggml_reshape_3d(ctx0, selected_experts, 1, n_expert_used, n_tokens);
        selected_experts = ggml_get_rows(ctx0, selected_rows, slot_order);
        selected_experts = ggml_reshape_2d(ctx0, selected_experts, n_expert_used, n_tokens);
        cb(selected_experts, "ffn_moe_mass_topk", il);

        ggml_tensor * weight_rows = ggml_reshape_3d(ctx0, weights_2d, 1, n_expert_used, n_tokens);
        weights = ggml_get_rows(ctx0, weight_rows, slot_order);
        weights_2d = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        cb(weights_2d, "ffn_moe_mass_weights_sorted", il);

        if (route_scores != nullptr) {
            route_scores = ggml_get_rows(ctx0, route_scores, slot_order);
            cb(route_scores, "ffn_moe_route_scores_sorted", il);
        }
        if (cap_keep != nullptr) {
            ggml_tensor * cap_rows = ggml_reshape_3d(ctx0, cap_keep, 1, n_expert_used, n_tokens);
            cap_keep = ggml_get_rows(ctx0, cap_rows, slot_order);
            cap_keep = ggml_reshape_2d(ctx0, cap_keep, n_expert_used, n_tokens);
        }

        ggml_tensor * keep = nullptr;
        if (expert_hard_reduction && !expert_mass_reduction) {
            ggml_tensor * prefix = ggml_view_2d(
                ctx0, weights_2d, expert_hard_top_k, n_tokens, weights_2d->nb[1], 0);
            prefix = ggml_cont(ctx0, prefix);
            prefix = ggml_scale_bias(ctx0, prefix, 0.0f, 1.0f);
            ggml_tensor * tail = ggml_view_2d(
                ctx0, weights_2d, n_expert_used - expert_hard_top_k, n_tokens,
                weights_2d->nb[1], expert_hard_top_k * weights_2d->nb[0]);
            tail = ggml_cont(ctx0, tail);
            tail = ggml_scale(ctx0, tail, 0.0f);
            keep = ggml_concat(ctx0, prefix, tail, 0);
        } else {
            ggml_tensor * cumulative = ggml_cumsum(ctx0, weights_2d);
            cb(cumulative, "ffn_moe_mass_cumulative", il);

            // below[i] is one while cumulative[i] < P. Shifting it right and
            // prepending one retains the first route whose cumulative mass reaches
            // P, matching the minimal inclusive prefix definition.
            ggml_tensor * below = ggml_step(ctx0, ggml_scale_bias(ctx0, cumulative, -1.0f, expert_mass_threshold));
            ggml_tensor * first = ggml_view_2d(ctx0, weights_2d, 1, n_tokens, weights_2d->nb[1], 0);
            first = ggml_cont(ctx0, first);
            ggml_tensor * first_one = ggml_scale_bias(ctx0, first, 0.0f, 1.0f);
            keep = first_one;
            if (n_expert_used > 1) {
                ggml_tensor * previous = ggml_view_2d(
                    ctx0, below, n_expert_used - 1, n_tokens, below->nb[1], 0);
                keep = ggml_concat(ctx0, first_one, previous, 0);
            }

            if (expert_mass_min > 1) {
                ggml_tensor * min_prefix = ggml_view_2d(
                    ctx0, weights_2d, expert_mass_min, n_tokens, weights_2d->nb[1], 0);
                min_prefix = ggml_cont(ctx0, min_prefix);
                min_prefix = ggml_scale_bias(ctx0, min_prefix, 0.0f, 1.0f);
                if (expert_mass_min < n_expert_used) {
                    ggml_tensor * keep_tail = ggml_view_2d(
                        ctx0, keep, n_expert_used - expert_mass_min, n_tokens, keep->nb[1],
                        expert_mass_min * keep->nb[0]);
                    keep = ggml_concat(ctx0, min_prefix, keep_tail, 0);
                } else {
                    keep = min_prefix;
                }
            }
            if (cap_keep != nullptr) {
                keep = ggml_mul(ctx0, keep, cap_keep);
            }
        }
        cb(keep, "ffn_moe_mass_keep", il);

        weights_2d = ggml_mul(ctx0, weights_2d, keep);
        ggml_tensor * kept_sum = ggml_sum_rows(ctx0, weights_2d);
        kept_sum = ggml_clamp(ctx0, kept_sum, 6.103515625e-5, INFINITY);
        weights_2d = ggml_div(ctx0, weights_2d, kept_sum);
        weights = ggml_reshape_3d(ctx0, weights_2d, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_mass_weights_norm", il);

        // Dropped routes retain the existing -1 sentinel so routed matmul
        // skips their I/O while preserving the same zero weights.
        ggml_tensor * selected_f32 = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_f32 = ggml_add(ctx0,
            ggml_mul(ctx0, selected_f32, keep),
            ggml_scale_bias(ctx0, keep, 1.0f, -1.0f));
        selected_experts = ggml_cast(ctx0, selected_f32, GGML_TYPE_I32);
        cb(selected_experts, "ffn_moe_mass_ids", il);
    }

    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // The context's typed runtime selects CPU decode and grouped prefill, unless this layer's
    // routed experts are currently homed natively on the GPU (llama_expert_homes).
    const int physical_layer = cpu_sink_runtime ? cpu_sink_runtime->physical_layer(il) : il;
    // Resolve loaded per-expert scales from the matching physical layer whenever a model caller
    // omits the optional scale arguments. Pointer identity guards secondary tables (e.g. GroveMoE chexps).
    if (model_ref) {
        int scale_layer = physical_layer;
        if (!cpu_sink_runtime && arch == LLM_ARCH_INKLING2_LOOP && il >= model_ref->inkling2_n_phys) {
            const int core_len = (int) (model_ref->inkling2_core_end - model_ref->inkling2_core_start);
            if (core_len > 0) {
                scale_layer = (int) model_ref->inkling2_core_start + ((il - model_ref->inkling2_n_phys) % core_len);
            }
        }
        if (scale_layer >= 0 && scale_layer < (int) model_ref->layers.size()) {
            const auto & pl = model_ref->layers[scale_layer];
            if (!up_exps_s && ((gate_up_exps && gate_up_exps == pl.ffn_gate_up_exps) ||
                               (up_exps && up_exps == pl.ffn_up_exps))) {
                up_exps_s = pl.ffn_up_exps_s;
            }
            if (!gate_exps_s && gate_exps && gate_exps == pl.ffn_gate_exps) {
                gate_exps_s = pl.ffn_gate_exps_s;
            }
            if (!down_exps_s && down_exps && down_exps == pl.ffn_down_exps) {
                down_exps_s = pl.ffn_down_exps_s;
            }
        }
    }
    const bool layer_held_on_gpu = expert_homes && expert_homes->is_held(physical_layer);
    const ggml_tensor * physical_exps = gate_up_exps ? gate_up_exps : up_exps;
    // GroveMoE runs a second, resident chunked expert table (ffn_*_chexps) at the same layer index.
    // Match exact registered primary tensor identity so chexps never routes to exps even when n_group_experts == 1.
    const bool grovemoe_secondary_chexps = arch == LLM_ARCH_GROVEMOE && cpu_sink_runtime &&
        physical_exps != nullptr &&
        physical_layer >= 0 && size_t(physical_layer) < cpu_sink_runtime->by_layer_primary.size() &&
        cpu_sink_runtime->by_layer_primary[size_t(physical_layer)] != nullptr &&
        !cpu_sink_runtime->matches_layer_tensor(physical_layer, physical_exps);
    if ((cpu_sink_decode || cpu_sink_prefill) && !layer_held_on_gpu && !grovemoe_secondary_chexps) {
        GGML_ASSERT(n_tokens >= 1);

        const auto requirements = llama_ssd::describe_experts(arch, hparams, physical_layer);
        auto expected_gate = LLM_FFN_SILU;
        if (requirements.activation == llama_ssd::expert_activation::swiglu_oai_moe) { expected_gate = LLM_FFN_SWIGLU_OAI_MOE; }
        if (requirements.activation == llama_ssd::expert_activation::situ) { expected_gate = LLM_FFN_SITU; }
        if (requirements.activation == llama_ssd::expert_activation::geglu) { expected_gate = LLM_FFN_GELU; }
        if (requirements.activation == llama_ssd::expert_activation::reglu) { expected_gate = LLM_FFN_RELU; }
        if (requirements.activation == llama_ssd::expert_activation::relu_sqr) { expected_gate = LLM_FFN_RELU_SQR; }
        const llama_ssd::expert_inputs inputs = {
            backend_cpu != nullptr, cpu_sink_runtime != nullptr, up_exps, gate_exps, down_exps,
            gate_up_exps, gate_up_exps_b, gate_inp_b, up_exps_b, gate_exps_b, down_exps_b,
            up_exps_s, gate_exps_s, down_exps_s, n_embd, n_tokens, type_op == expected_gate,
            cpu_sink_prefill, weight_before_ffn, loras && !loras->empty(),
            post_exp_norm, post_exp_norm_eps, w_scale};
        const auto adapted = llama_ssd::validate_experts(requirements, inputs);
        if (!adapted.accepted()) {
            throw std::runtime_error("layer " + std::to_string(il) + ": " +
                llama_ssd::describe_refusal(adapted.refusal));
        }
        const auto & execution = adapted.execution;

        auto descriptor = std::make_unique<llama_ssd_cpu_sink_node>();
        descriptor->cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        descriptor->runtime = cpu_sink_runtime->by_layer.at(physical_layer);
        // Validate against physical tensor expert count (ne[2]), not logical n_expert,
        // so callers with virtual router columns (e.g. zaya1's skip-expert class) match cleanly.
        GGML_ASSERT(physical_exps && physical_exps->ne[2] == descriptor->runtime->layout.abi()->experts);
        if (arch == LLM_ARCH_GROVEMOE) {
            GGML_ASSERT(cpu_sink_runtime->matches_layer_tensor(physical_layer, physical_exps));
        }
        descriptor->situ_beta = hparams.situ_beta;
        descriptor->situ_linear_beta = hparams.situ_linear_beta;
        descriptor->activation = {};
        switch (execution.activation) {
            case llama_ssd::expert_activation::swiglu_clamp:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP;
                descriptor->activation.swiglu_limit = execution.clamp;
                break;
            case llama_ssd::expert_activation::swiglu_post_clamp:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP;
                descriptor->activation.swiglu_limit = execution.clamp;
                break;
            case llama_ssd::expert_activation::swiglu_oai_moe:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_MOE;
                descriptor->activation.swiglu_limit = execution.clamp;
                break;
            case llama_ssd::expert_activation::swiglu:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_SWIGLU;
                break;
            case llama_ssd::expert_activation::geglu:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_GEGLU;
                break;
            case llama_ssd::expert_activation::reglu:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_REGLU;
                break;
            case llama_ssd::expert_activation::relu_sqr:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_RELU_SQR;
                descriptor->activation.swiglu_limit = execution.clamp; // 0: unclamped
                break;
            case llama_ssd::expert_activation::situ:
                descriptor->activation.kind = SSD_CPU_SINK_ACTIVATION_SITU;
                descriptor->activation.situ_beta = hparams.situ_beta;
                descriptor->activation.situ_linear_beta = hparams.situ_linear_beta;
                break;
            case llama_ssd::expert_activation::unsupported:
                GGML_ABORT("invalid accepted SSD expert activation");
        }
        descriptor->activation.weight_before_ffn = execution.weight_before_ffn;
        descriptor->post_exp_norm = execution.post_norm;
        descriptor->post_exp_norm_eps = execution.post_norm_eps;
        descriptor->up_bias = up_exps_b != nullptr;
        descriptor->gate_bias = gate_exps_b != nullptr;
        descriptor->down_bias = down_exps_b != nullptr;
        descriptor->up_scale = up_exps_s != nullptr;
        descriptor->gate_scale = (gate_up_exps ? up_exps_s : gate_exps_s) != nullptr;
        descriptor->down_scale = down_exps_s != nullptr;
        descriptor->merged_gate_up_scale = gate_up_exps != nullptr && up_exps_s != nullptr;
        descriptor->layer = physical_layer;
        descriptor->slots = int(ggml_nelements(selected_experts) / n_tokens);
        descriptor->prefill = cpu_sink_prefill;
        if (post_exp_norm && post_exp_norm->type != GGML_TYPE_F32) {
            post_exp_norm = ggml_cast(ctx0, post_exp_norm, GGML_TYPE_F32);
        }
        if (up_exps_b && up_exps_b->type != GGML_TYPE_F32) {
            up_exps_b = ggml_cast(ctx0, up_exps_b, GGML_TYPE_F32);
        }
        if (gate_exps_b && gate_exps_b->type != GGML_TYPE_F32) {
            gate_exps_b = ggml_cast(ctx0, gate_exps_b, GGML_TYPE_F32);
        }
        if (down_exps_b && down_exps_b->type != GGML_TYPE_F32) {
            down_exps_b = ggml_cast(ctx0, down_exps_b, GGML_TYPE_F32);
        }
        ggml_tensor * scales_arg = nullptr;
        auto append_scale = [&](ggml_tensor * t) {
            if (!t) {
                return;
            }
            if (t->type != GGML_TYPE_F32) {
                t = ggml_cast(ctx0, t, GGML_TYPE_F32);
            }
            t = ggml_reshape_2d(ctx0, t, t->ne[0], 1);
            scales_arg = scales_arg ? ggml_concat(ctx0, scales_arg, t, 1) : t;
        };
        append_scale(up_exps_s);
        if (!gate_up_exps) {
            append_scale(gate_exps_s);
        }
        append_scale(down_exps_s);
        ggml_tensor * hint = cpu_sink_prefetch_hint;
        auto sink_arg = [&](ggml_tensor * t, const char * cont_name) -> ggml_tensor * {
            if (!t) {
                return nullptr;
            }
            if (ggml_is_contiguous(t) && (t->view_src == nullptr || (t->op != GGML_OP_NONE && t->view_offs == 0))) {
                return t;
            }
            ggml_tensor * cont = ggml_cont(ctx0, t);
            if (cont_name) {
                cb(cont, cont_name, il);
            }
            return cont;
        };
        // slots: input, ids, weights, post-expert norm, hint, optional per-expert up/gate/down biases,
        // and optional packed per-expert scales [experts, count]
        ggml_tensor * args[] = {
            sink_arg(cur,              "ffn_moe_cpu_sink_in"),
            sink_arg(selected_experts, "ffn_moe_cpu_sink_ids"),
            sink_arg(weights,          "ffn_moe_cpu_sink_weights"),
            sink_arg(post_exp_norm,    nullptr),
            sink_arg(hint,             nullptr),
            sink_arg(up_exps_b,        nullptr),
            sink_arg(gate_exps_b,      nullptr),
            sink_arg(down_exps_b,      nullptr),
            sink_arg(scales_arg,       nullptr),
        };
        const int n_args = scales_arg ? 9 : down_exps_b ? 8 : gate_exps_b ? 7 : up_exps_b ? 6 : hint ? 5 : post_exp_norm ? 4 : 3;
        // every CPU thread of the graph is a compute participant of the node's call
        ggml_tensor * result = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
            args, n_args, llama_ssd_cpu_sink_compute,
            GGML_N_TASKS_MAX, descriptor.get());
        res->cpu_sink_nodes.emplace_back(std::move(descriptor));
        cb(result, "ffn_moe_cpu_sink", il);
        ggml_backend_sched_set_tensor_backend(sched, result, backend_cpu);
        ggml_build_forward_expand(gf, result);
        return result;
    }

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    ggml_tensor * ffn_inp = cur;

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
        ffn_inp = cur;
    }

    ggml_tensor * up = nullptr;
    ggml_tensor * experts = nullptr;
    const bool build_gate_first_for_cuda_fusion =
        gate_up_exps == nullptr &&
        gate_exps != nullptr &&
        up_exps_b == nullptr &&
        gate_exps_b == nullptr &&
        up_exps_s == nullptr &&
        gate_exps_s == nullptr &&
        (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU);

    if (gate_up_exps) {
        // merged gate_up path: one mul_mat_id, then split into gate and up views
        ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, selected_experts); // [n_ff*2, n_expert_used, n_tokens]
        cb(gate_up, "ffn_moe_gate_up", il);

        if (gate_up_exps_b) {
            gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, selected_experts);
            cb(gate_up, "ffn_moe_gate_up_biased", il);
        }

        // apply per-expert scale2 to merged gate_up (use up_exps_s since gate and up are fused)
        if (up_exps_s) {
            const int64_t n_exp_s = up_exps_s->ne[0];
            ggml_tensor * s = ggml_reshape_3d(ctx0, up_exps_s, 1, n_exp_s, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_exp_s, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            gate_up = ggml_mul(ctx0, gate_up, s);
            cb(gate_up, "ffn_moe_gate_up_scaled", il);
        }

        const int64_t n_ff = gate_up->ne[0] / 2;
        cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
        cb(cur, "ffn_moe_gate", il);
        up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        cb(up, "ffn_moe_up", il);
    } else if (build_gate_first_for_cuda_fusion) {
        cur = build_lora_mm_id(gate_exps, cur, selected_experts); // [n_ff, n_expert_used, n_tokens]
        cb(cur, "ffn_moe_gate", il);

        up = build_lora_mm_id(up_exps, ffn_inp, selected_experts); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);
    } else {
        // separate gate and up path
        up = build_lora_mm_id(up_exps, cur, selected_experts); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);

        if (up_exps_b) {
            up = ggml_add_id(ctx0, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        // apply per-expert scale2 to up
        if (up_exps_s) {
            const int64_t n_exp_s = up_exps_s->ne[0];
            ggml_tensor * s = ggml_reshape_3d(ctx0, up_exps_s, 1, n_exp_s, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_exp_s, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            up = ggml_mul(ctx0, up, s);
            cb(up, "ffn_moe_up_scaled", il);
        }

        if (gate_exps) {
            cur = build_lora_mm_id(gate_exps, cur, selected_experts); // [n_ff, n_expert_used, n_tokens]
            cb(cur, "ffn_moe_gate", il);
        } else {
            cur = up;
        }

        if (gate_exps_b) {
            cur = ggml_add_id(ctx0, cur, gate_exps_b, selected_experts);
            cb(cur, "ffn_moe_gate_biased", il);
        }

        // apply per-expert scale2 to gate
        if (gate_exps_s) {
            const int64_t n_exp_s = gate_exps_s->ne[0];
            ggml_tensor * s = ggml_reshape_3d(ctx0, gate_exps_s, 1, n_exp_s, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_exp_s, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            cur = ggml_mul(ctx0, cur, s);
            cb(cur, "ffn_moe_gate_scaled", il);
        }
    }

    const bool has_gate = gate_exps || gate_up_exps;

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate_exps) {
                // Step35: per-layer clamp for routed experts
                // DeepSeek-V4.1: same limit, computed by the fused swiglu_clamp op (as upstream)
                if ((arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 ||
                     arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_HY_V4 ||
                     arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_GLM5_NEXT) && il >= 0) {
                    const float limit = hparams.swiglu_clamp_exp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
                            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_GLM5_NEXT) {
                            cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                        } else {
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_moe_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_moe_silu_clamped", il);

                            up = ggml_clamp(ctx0, up, -limit, limit);
                            cb(up, "ffn_moe_up_clamped", il);

                            cur = ggml_mul(ctx0, gate_act, up);
                        }
                        cb(cur, "ffn_moe_swiglu_limited", il);
                        break;
                    }
                }
            }

            if (has_gate) {
                cur = ggml_swiglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_moe_silu", il);
            } break;
        case LLM_FFN_SITU:
            {
                // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                GGML_ASSERT(has_gate);
                const float beta = hparams.situ_beta;
                const float lb   = hparams.situ_linear_beta;

                if (!ggml_is_contiguous(cur)) {
                    cur = ggml_cont(ctx0, cur);
                }
                ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                if (lb > 0.0f) {
                    if (!ggml_is_contiguous(up)) {
                        up = ggml_cont(ctx0, up);
                    }
                    up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                }
                cur = ggml_mul(ctx0, act, up);
                cb(cur, "ffn_moe_situ", il);
            } break;
        case LLM_FFN_GELU:
            if (has_gate) {
                cur = ggml_geglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_moe_gelu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            {
                // TODO: move to hparams?
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                cb(cur, "ffn_moe_swiglu_oai", il);
            } break;
        case LLM_FFN_RELU:
            if (has_gate) {
                cur = ggml_reglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_reglu", il);
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_moe_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            if (has_gate) {
                // TODO: add support for gated squared relu
                GGML_ABORT("fatal error: gated squared relu not implemented");
            } else {
                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_moe_relu_sqr", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    experts = build_lora_mm_id(down_exps, cur, selected_experts); // [n_embd, n_expert_used, n_tokens]
    cb(experts, "ffn_moe_down", il);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // apply per-expert scale2 to down
    if (down_exps_s) {
        const int64_t n_exp_s = down_exps_s->ne[0];
        ggml_tensor * s = ggml_reshape_3d(ctx0, down_exps_s, 1, n_exp_s, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_exp_s, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
        experts = ggml_mul(ctx0, experts, s);
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (post_exp_norm) {
        if (arch == LLM_ARCH_ERGO) {
            GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
            ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
            ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
            ggml_tensor * weights = ggml_get_rows(ctx0, post_exp_norm, ids);
            weights = ggml_reshape_3d(ctx0, weights, experts->ne[0], n_expert_used, n_tokens);
            experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
            experts = ggml_mul(ctx0, experts, weights);
        } else {
            experts = ggml_mul(ctx0, experts, post_exp_norm);
            experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        }
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    for (uint32_t i = 0; i < hparams.n_expert_used; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    // note: here we explicitly use hparams.n_expert_used instead of n_expert_used
    //       to avoid potentially a large number of add nodes during warmup
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14753
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < hparams.n_expert_used; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (hparams.n_expert_used == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
    if (tok_embd && tok_embd->data && tok_embd->buffer && ggml_backend_buffer_is_host(tok_embd->buffer)) {
        inp->table = tok_embd;
    }

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp->tokens, "inp_tokens", -1);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

    // select one of the 2 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 2> inps;

    // token embeddings path (ubatch.token != nullptr)
    {
        auto & cur = inps[0];

        cur = ggml_get_rows(ctx0, tok_embd, inp->tokens);

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, inp->tokens)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }
    }

    // vector embeddings path (ubatch.embd != nullptr)
    {
        auto & cur = inps[1];

        cur = inp->embd;
    }

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.token ? 0 : 1);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd());

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mtp_h() const {
    auto inp = std::make_unique<llm_graph_input_mtp_h>(mtp_h);

    auto & cur = inp->h;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_h(), n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_mtp_h", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "attn_scale");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

bool llm_graph_context::can_use_fa_sparse_idx(
        ggml_backend_dev_t dev,
        int64_t   dk,
        int64_t   dv,
        int64_t   n_q,
        int64_t   n_kv,
        int64_t   n_h,
        int64_t   n_h_kv,
        int64_t   n_stream,
        int64_t   n_idx,
        ggml_type type_k,
        ggml_type type_v,
        bool      has_sinks,
        int64_t   prefix_offset,
        int64_t   prefix_max) const {
    return can_use_fa_sparse_idx(
            hparams, cparams, dev, backend_cpu,
            dk, dv, n_q, n_kv, n_h, n_h_kv, n_stream, n_idx, type_k, type_v, has_sinks,
            prefix_offset, prefix_max);
}

bool llm_graph_context::can_use_fa_sparse_idx(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        ggml_backend_dev_t    dev,
        ggml_backend_t        backend_cpu,
        int64_t   dk,
        int64_t   dv,
        int64_t   n_q,
        int64_t   n_kv,
        int64_t   n_h,
        int64_t   n_h_kv,
        int64_t   n_stream,
        int64_t   n_idx,
        ggml_type type_k,
        ggml_type type_v,
        bool      has_sinks,
        int64_t   prefix_offset,
        int64_t   prefix_max) {
    if (!llama_fa_sparse_idx_enabled() || !cparams.flash_attn || hparams.f_max_alibi_bias != 0.0f) {
        return false;
    }
    if (dk <= 0 || dv <= 0 || n_q <= 0 || n_kv <= 0 || n_h <= 0 || n_h_kv <= 0 || n_stream <= 0 || n_idx <= 0) {
        return false;
    }
    if (prefix_offset < 0 || prefix_max < 0 || prefix_offset > INT32_MAX || prefix_max > INT32_MAX ||
            prefix_offset + prefix_max > n_kv || n_idx + prefix_max > INT32_MAX) {
        return false;
    }

    ggml_backend_dev_t target_dev = dev;
    if (!cparams.offload_kqv && backend_cpu != nullptr) {
        target_dev = ggml_backend_get_device(backend_cpu);
    }
    if (target_dev == nullptr) {
        return false;
    }

    // match build_attn_mha's F32 -> F16 cast for FlashAttention K/V
    const ggml_type eff_k = type_k == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_k;
    const ggml_type eff_v = type_v == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_v;

    alignas(GGML_MEM_ALIGN) char buf[16 * 1024];
    ggml_init_params p = { sizeof(buf), buf, true };
    ggml_context * probe_ctx = ggml_init(p);

    ggml_tensor * q    = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_F32, dk, n_q, n_h, n_stream);
    ggml_tensor * k    = ggml_new_tensor_4d(probe_ctx, eff_k,         dk, n_kv, n_h_kv, n_stream);
    ggml_tensor * v    = ggml_new_tensor_4d(probe_ctx, eff_v,         dv, n_kv, n_h_kv, n_stream);
    ggml_tensor * mask = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_I32, n_idx, n_q, 1, n_stream);
    ggml_tensor * sinks = has_sinks ? ggml_new_tensor_1d(probe_ctx, GGML_TYPE_F32, n_h) : nullptr;
    ggml_tensor * prefix_vis = prefix_max > 0 ? ggml_new_tensor_4d(probe_ctx, GGML_TYPE_I32, 1, n_q, 1, n_stream) : nullptr;

    ggml_tensor * fa = ggml_flash_attn_ext(probe_ctx, q, k, v, mask, 1.0f, 0.0f,
            hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
    ggml_flash_attn_ext_add_sinks(fa, sinks);
    ggml_flash_attn_ext_set_mask_mode(fa, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
    if (prefix_vis != nullptr) {
        ggml_flash_attn_ext_set_sparse_prefix(fa, prefix_vis, static_cast<int32_t>(prefix_offset), static_cast<int32_t>(prefix_max));
    }
    ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(n_idx + prefix_max));
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);

    const bool supported = ggml_backend_dev_supports_op(target_dev, fa);
    ggml_free(probe_ctx);
    return supported;
}

int64_t llm_graph_context::indexer_tile_tokens(
        int64_t n_pool,
        int64_t n_tokens) {
    // Match qwen4exp / deepseek41's 64 MiB fused tile budget and 64-token alignment
    // (64 * sizeof(int32_t) == 256 B satisfies Vulkan minStorageBufferOffsetAlignment).
    const int64_t budget    = int64_t(64) << 20;
    const int64_t per_token = n_pool * int64_t(sizeof(float));
    const int64_t fit       = budget / std::max<int64_t>(per_token, 1);
    if (fit >= n_tokens) {
        return n_tokens;
    }
    return std::min<int64_t>(n_tokens, std::max<int64_t>(64, fit / 64 * 64));
}

bool llm_graph_context::can_use_lightning_indexer_select(
        ggml_backend_dev_t dev,
        int64_t   idx_dim,
        int64_t   n_idx_h,
        int64_t   n_tokens,
        int64_t   n_pool,
        ggml_type type_k_idx,
        int64_t   n_blk,
        int64_t   n_top,
        int64_t   n_extra,
        int64_t   n_kv,
        int64_t   idx_offset,
        int32_t   flags,
        int64_t   n_tile,
        bool      use_visible,
        bool      per_token_weights) {
    if (!dev || idx_dim <= 0 || n_idx_h <= 0 || n_tokens <= 0 || n_pool <= 0 ||
            n_top <= 0 || n_top > n_pool || n_blk < 0 || n_extra < 0 ||
            n_kv < 0 || idx_offset < 0 || n_tile <= 0 ||
            n_tokens > INT32_MAX || n_pool > INT32_MAX || n_top > INT32_MAX ||
            n_kv > INT32_MAX || idx_offset > INT32_MAX || n_tile > INT32_MAX) {
        return false;
    }
    if ((flags & GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE) == 0 && n_kv != n_pool) {
        return false;
    }
    const int64_t w_rows = per_token_weights ? n_tokens : std::min<int64_t>(n_tile, n_tokens);
    alignas(GGML_MEM_ALIGN) char buf[16 * 1024];
    ggml_init_params p = { sizeof(buf), buf, true };
    ggml_context * pctx = ggml_init(p);
    ggml_tensor * pq  = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
    ggml_tensor * pk  = ggml_new_tensor_3d(pctx, type_k_idx, idx_dim, 1, n_pool);
    ggml_tensor * pw  = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, w_rows);
    ggml_tensor * pm  = use_visible
            ? ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_tokens)
            : ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_pool, n_tokens);
    ggml_tensor * pb  = n_blk > 0 ? ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_blk, n_pool) : nullptr;
    ggml_tensor * pe  = n_extra > 0 ? ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_extra, n_tokens) : nullptr;
    ggml_tensor * pop = ggml_lightning_indexer_select(
            pctx, pq, pk, pw, pm, pb, pe,
            (int32_t) n_top, (int32_t) n_kv, (int32_t) idx_offset,
            flags, (int32_t) n_tile);
    const bool ok = ggml_backend_dev_supports_op(dev, pop);
    ggml_free(pctx);
    return ok;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
               float   kq_scale,
                 int   il) const {
    return build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, /*n_kv_max =*/ 0, kq_scale, il);
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * sparse_prefix_vis,
             int64_t   sparse_prefix_offset,
             int64_t   sparse_prefix_max) const {
    const bool v_trans = v->nb[1] > v->nb[2];
    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    const bool is_spilled_fa = use_flash_attn &&
        ggml_backend_tensor_is_ssd_kv(k) && ggml_backend_tensor_is_ssd_kv(v);
    bool is_ssd_stream_fa = is_spilled_fa && cparams.offload_kqv &&
        (ggml_backend_sched_kv_has_direct_stream(sched, k) ||
         ggml_backend_sched_kv_has_direct_stream(sched, v));
    GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
    bool has_unified_gpu = false;
    const bool prefer_pageable = is_spilled_fa && mctx != nullptr &&
        !(mctx->is_kv_tensor_host_pinned(k) && mctx->is_kv_tensor_host_pinned(v));
    bool pinned_eligible = false;
    const bool cpu_spilled_decode = use_flash_attn && cparams.offload_kqv &&
        llm_spilled_kv_should_use_cpu_decode(
            sched, backend_cpu, q, k, v, kq_mask, v_mla, n_kv_max, v_trans, &has_unified_gpu,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &kv_cpu_decode_costs,
            prefer_pageable, &pinned_eligible);
    const size_t pinned_active_bytes = pinned_eligible
        ? llm_spilled_kv_active_bytes_pre_permute(k, v, n_kv_max)
        : 0;
    if (!cpu_spilled_decode && !sparse_prefix_vis && use_flash_attn && cparams.offload_kqv && n_kv_max > 0 && q->ne[2] == 1 && q->ne[3] == 1 && !v_trans &&
            sched != nullptr && backend_cpu != nullptr && ggml_backend_sched_get_n_backends(sched) > 1) {
        if (auto * packed = llm_build_spilled_kv_rows(ctx0, static_cast<int32_t>(n_kv_max), k, v, kq_mask)) {
            ggml_backend_sched_set_tensor_backend(sched, packed, backend_cpu);
            // Rows are compacted to [0..count) within capacity (<= n_kv_max + KQ_STRIDE - 1);
            // dispatch dense FlashAttention directly without redundant GPU sparse compaction.
            n_kv_max = 0;
            is_ssd_stream_fa = false;
        }
    }

    // split the batch into streams if needed
    const auto n_stream = k->ne[3];

    // step dim-3 by one stream's worth of dim-2 tokens; permuted q (e.g. glm5-next nope MLA) has nb[3] != ne[2]*nb[2]
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    if (use_flash_attn) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // CPU FlashAttention reads F32 K/V natively; skip F32->F16 cast when running
        // 1-token spilled-KV decode directly on CPU (unless a unified GPU in a mixed
        // scheduler could still reclaim this layer in graph_get_cb).
        const bool skip_f32_kv_cast = cpu_spilled_decode && !has_unified_gpu;

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (!skip_f32_kv_cast && k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
            if (ggml_backend_tensor_is_ssd_kv(k->src[0])) {
                if (cpu_spilled_decode) {
                    ggml_backend_sched_set_tensor_backend(sched, k, backend_cpu);
                }
                cb(k, "ssd_kv_cast_k", il);
            }
        }

        if (!skip_f32_kv_cast && v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
            if (ggml_backend_tensor_is_ssd_kv(v->src[0])) {
                if (cpu_spilled_decode) {
                    ggml_backend_sched_set_tensor_backend(sched, v, backend_cpu);
                }
                cb(v, "ssd_kv_cast_v", il);
            }
        }

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        if (n_kv_max > 0) {
            if (kq_mask && kq_mask->type == GGML_TYPE_I32) {
                ggml_flash_attn_ext_set_mask_mode(cur, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
                if (sparse_prefix_vis != nullptr && sparse_prefix_max > 0) {
                    GGML_ASSERT(sparse_prefix_offset >= 0 && sparse_prefix_offset <= INT32_MAX);
                    GGML_ASSERT(sparse_prefix_max <= INT32_MAX);
                    ggml_flash_attn_ext_set_sparse_prefix(cur, sparse_prefix_vis,
                            static_cast<int32_t>(sparse_prefix_offset),
                            static_cast<int32_t>(sparse_prefix_max));
                }
            }
            // the mask keeps at most n_kv_max finite entries per query (sparse K/V set)
            ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        }
        ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);

        const bool placed_on_cpu = cpu_spilled_decode && ggml_backend_supports_op(backend_cpu, cur);
        if (placed_on_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
        if (pinned_eligible && res != nullptr && gf != nullptr) {
            ++res->n_pinned_fa;
            res->pinned_fa_bytes += pinned_active_bytes;
            if (placed_on_cpu) {
                ++res->n_pinned_cpu_fa;
            }
        }
        if (is_spilled_fa && res != nullptr && gf != nullptr) {
            if (is_ssd_stream_fa) {
                ++res->n_ssd_stream_fa;
            } else {
                ++res->n_spilled_fa;
            }
            set_spilled_fa_counts(gf, res->n_spilled_fa, res->n_ssd_stream_fa);
        }
        cb(cur, LLAMA_TENSOR_NAME_FATTN, il);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        GGML_ASSERT(!kq_mask || kq_mask->type != GGML_TYPE_I32);

        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        // note: this op tends to require high floating point range
        //       while for some models F16 is enough, for others it is not, so we default to F32 here
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        if (arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the number of KV values is equal to the number of tokens in the batch
    inp->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
    ggml_set_input(inp->self_kq_mask);

    inp->self_kq_mask_cnv = inp->self_kq_mask;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp->self_kq_mask_swa);

        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    } else {
        inp->self_kq_mask_swa     = nullptr;
        inp->self_kq_mask_swa_cnv = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
               llm_arch   arch,
   ggml_backend_sched_t   sched,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams, arch, sched);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
        inp->self_n_kv = mctx_cur->get_n_kv();
        inp->self_generation = mctx_cur->get_generation();
    }

    inp->self_k_rot = mctx_cur->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->build_input_v_rot(ctx0);

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur  = static_cast<const llama_kv_cache_msa_context *>(mctx);
    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask     = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams, arch, sched, msa_enabled);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
        inp->self_n_kv        = mctx_base->get_n_kv();
        inp->self_generation  = mctx_base->get_generation();
    }

    inp->self_k_rot = mctx_base->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_base->build_input_v_rot(ctx0);

    if (msa_enabled) {
        inp->self_k_idxs_idx     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        inp->self_generation_idx = mctx_idx->get_generation();
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * mask,
            int64_t   n_kv_max) const {
    GGML_ASSERT(v_mla == nullptr);
    GGML_ASSERT(mask != nullptr || n_kv_max == 0);

    const auto * mctx_cur = inp->mctx;

    ggml_tensor * k_rot = mctx_cur->get_k_rot(il);
    ggml_tensor * v_rot = mctx_cur->get_v_rot(il);

    if (k_rot) {
        q_cur = ggml_mul_mat_aux(ctx0, q_cur, k_rot);
        k_cur = ggml_mul_mat_aux(ctx0, k_cur, k_rot);
    }

    if (v_rot) {
        v_cur = ggml_mul_mat_aux(ctx0, v_cur, v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask = mask ? mask : inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, n_kv_max, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = ggml_mul_mat_aux(ctx0, cur, v_rot);
    }

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
               llm_arch   arch,
   ggml_backend_sched_t   sched,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams, arch, sched);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
        inp->self_n_kv = mctx_cur->get_n_kv();
        inp->self_generation = mctx_cur->get_generation();
        if (arch == LLM_ARCH_KIMI_K31 && mctx_cur->can_use_prefix_visible_kq_mask(ubatch, cparams)) {
            inp->self_kq_visible = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
            ggml_set_name(inp->self_kq_visible, "attn_inp_kq_visible");
            ggml_set_input(inp->self_kq_visible);
        }
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
               llm_arch   arch,
   ggml_backend_sched_t   sched,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla     = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);
        inp->self_kq_mask_mla    = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams, arch, sched);
        inp->self_n_kv_mla       = mctx_cur->get_mla()->get_n_kv();
        inp->self_generation_mla = mctx_cur->get_mla()->get_generation();
    }

    {
        inp->self_k_idxs_lid     = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);
        inp->self_kq_mask_lid    = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, arch, sched, true);
        inp->self_n_kv_lid       = mctx_cur->get_lid()->get_n_kv();
        inp->self_generation_lid = mctx_cur->get_lid()->get_generation();
        if (mctx_cur->get_lid()->can_use_prefix_visible_kq_mask(ubatch, cparams)) {
            inp->self_kq_visible_lid = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
            ggml_set_name(inp->self_kq_visible_lid, "attn_inp_kq_visible_lid");
            ggml_set_input(inp->self_kq_visible_lid);
        }
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs      = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
    inp_swa->self_kq_mask     = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams, arch, sched);
    inp_swa->self_kq_mask_cnv = inp_swa->self_kq_mask;
    inp_swa->self_n_kv        = mctx_cur->get_swa()->get_n_kv();
    inp_swa->self_generation  = mctx_cur->get_swa()->get_generation();

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
        ggml_backend_dev_t dev,
                int   il) const {
    GGML_UNUSED(il);
    GGML_ASSERT(kq_mask);
    GGML_ASSERT(top_k);

    ggml_tensor * top_k_4d = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);
    ggml_tensor * fused = ggml_top_k_mask(ctx0, kq_mask, top_k_4d, nullptr, nullptr, nullptr);
    if (dev != nullptr && ggml_backend_dev_supports_op(dev, fused)) {
        return fused;
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_dsa_select(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * indexer_q,
        ggml_tensor * indexer_k,
        ggml_tensor * indexer_weights,
        int64_t       n_top_k_max,
        ggml_backend_dev_t dev,
        bool          sparse_fa_ok,
                int   il) const {
    const int64_t n_kv     = indexer_k->ne[2];
    const int64_t n_stream = indexer_k->ne[3];
    const int64_t n_top_k  = std::min<int64_t>(n_kv, n_top_k_max);

    if (sparse_fa_ok && n_stream == 1 && n_kv == inp->mctx->get_mla()->get_n_kv() &&
            indexer_q->type == GGML_TYPE_F32 && indexer_weights->type == GGML_TYPE_F32 &&
            indexer_q->ne[2] == n_tokens && indexer_q->ne[3] == 1 &&
            indexer_k->ne[1] == 1 && indexer_k->ne[3] == 1 &&
            indexer_weights->ne[1] == n_tokens && indexer_weights->ne[2] == 1 && indexer_weights->ne[3] == 1) {
        const int64_t n_tile = indexer_tile_tokens(n_kv, n_tokens);
        ggml_tensor * mask_or_vis = inp->self_kq_visible_lid ? inp->self_kq_visible_lid : inp->self_kq_mask_lid;
        if (mask_or_vis &&
                (mask_or_vis->type == GGML_TYPE_I32 || mask_or_vis->type == GGML_TYPE_F16) &&
                can_use_lightning_indexer_select(dev,
                    indexer_q->ne[0], indexer_q->ne[1], n_tokens, n_kv, indexer_k->type,
                    /*n_blk=*/0, n_top_k, /*n_extra=*/0, n_kv, /*idx_offset=*/0,
                    /*flags=*/0, n_tile, mask_or_vis->type == GGML_TYPE_I32,
                    /*per_token_weights=*/true)) {
            ggml_tensor * sel = ggml_lightning_indexer_select(
                    ctx0, indexer_q, indexer_k, indexer_weights, mask_or_vis,
                    nullptr, nullptr, (int32_t) n_top_k, (int32_t) n_kv, 0, 0, (int32_t) n_tile);
            cb(sel, "top_k", il);
            ggml_build_forward_expand(gf, sel);
            return sel;
        }
    }

    ggml_tensor * lid_mask = inp->self_kq_mask_lid;
    if (lid_mask->type != GGML_TYPE_F16) {
        lid_mask = ggml_cast(ctx0, lid_mask, GGML_TYPE_F16);
    }
    ggml_tensor * indexer_score = ggml_lightning_indexer(ctx0, indexer_q, indexer_k, indexer_weights, lid_mask);
    cb(indexer_score, "indexer_score", il);

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, indexer_score, n_top_k));
    cb(top_k, "top_k", il);
    return top_k;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
        ggml_backend_dev_t dev,
            float     kq_scale,
            int       il) const {
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    ggml_tensor * kq_mask_top_k = nullptr;
    if (top_k->op == GGML_OP_LIGHTNING_INDEXER_SELECT) {
        // Already filtered sparse I32 cell indices [n_top, n_tokens, 1, 1] from build_dsa_select.
        kq_mask_top_k = top_k;
    } else {
        // top_k indexes the cells, and the indexer mask of the same type is built the same way;
        // reuse it so self_kq_mask_mla stays unallocated when flash attention also uses F16
        ggml_tensor * kq_mask = inp->self_kq_mask_mla;
        if (inp->self_kq_mask_lid->type == kq_mask->type || kq_mask->type == GGML_TYPE_I32) {
            kq_mask = inp->self_kq_mask_lid;
        }
        kq_mask_top_k = build_top_k_mask(kq_mask, top_k, dev, il);
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask_top_k, sinks, v_mla, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto * mctx_iswa = inp->mctx;

    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    auto * k_rot = mctx_cur->get_k_rot(il);
    auto * v_rot = mctx_cur->get_v_rot(il);

    if (k_rot) {
        q_cur = ggml_mul_mat_aux(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = ggml_mul_mat_aux(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = ggml_mul_mat_aux(ctx0, v_cur, v_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = ggml_mul_mat_aux(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_kq_mask);

    inp->cross_kq_mask_cnv = inp->cross_kq_mask;

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->get_kq_mask_cross();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams, arch, sched);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
        inp->self_n_kv = mctx_cur->get_base()->get_n_kv();
        inp->self_generation = mctx_cur->get_base()->get_generation();
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams, arch, sched);
        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
        inp->self_n_kv_swa = mctx_cur->get_swa()->get_n_kv();
        inp->self_generation_swa = mctx_cur->get_swa()->get_generation();
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->get_base()->build_input_v_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);
    inp->self_v_rot_swa = mctx_cur->get_swa()->build_input_v_rot(ctx0);

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_kq_mask = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);
    inp_raw->self_kq_mask_cnv = inp_raw->self_kq_mask;
    inp_raw->self_kq_raw_n_kv = raw_ctx->get_n_kv();

    if (llama_fa_sparse_idx_enabled() &&
            cparams.flash_attn && cparams.causal_attn &&
            hparams.swa_type == LLAMA_SWA_TYPE_STANDARD && hparams.n_swa > 0 &&
            !hparams.use_alibi && hparams.f_max_alibi_bias == 0.0f &&
            !ubatch.is_pos_2d()) {
        const int64_t n_raw_max = std::min<int64_t>(raw_ctx->get_n_kv(), hparams.n_swa);
        if (n_raw_max > 0) {
            inp_raw->self_kq_raw_idxs = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_raw_max, ubatch.n_tokens / n_stream, 1, n_stream);
            ggml_set_input(inp_raw->self_kq_raw_idxs);
            ggml_set_name(inp_raw->self_kq_raw_idxs, "attn_inp_kq_raw_idxs");
        }
    }

    inp_raw->self_k_rot = raw_ctx->build_input_k_rot(ctx0);
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->build_input_k_rot(ctx0);
    inp->inp_hca.k_rot = mctx_cur->get_hca()->build_input_k_rot(ctx0);
    inp->inp_lid.k_rot = mctx_cur->get_lid()->build_input_k_rot(ctx0);

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy_main,
        ggml_tensor * state_copy_extra,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    // every plane of the cache (a rolled back sequence's state is in a later one): a copy source indexes them all
    const int64_t n_rows = ggml_nelements(s) / state_size;
    GGML_ASSERT(n_rows % rs_size == 0);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, n_rows);

    // Clear a single state which will then be copied to the other cleared states.
    // Do not add a zero-sized SCALE root: although it computes nothing, the
    // scheduler still treats its backend as a graph boundary.
    if (rs_zero >= 0) {
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size, rs_zero*states->nb[1]);
        ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));
    }

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // {state_size, rs_size} -> {state_size, n_seqs}
    ggml_tensor * output_states = get_state_rows(ctx0, states, state_copy_main);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    if (n_rs > (uint32_t) n_seqs) {
        ggml_tensor * states_extra = ggml_get_rows(ctx0, states, state_copy_extra);
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0,
                states_extra,
                ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));
    }

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);

    inp->s_copy_main  = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_extra = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs * inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->keep = mctx_cur->get_keep();

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows);
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, arch, sched, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams, arch, sched);
        inp_attn->self_kq_mask_cnv = inp_attn->self_kq_mask;
        inp_attn->self_n_kv = attn_ctx->get_base()->get_n_kv();
        inp_attn->self_generation = attn_ctx->get_base()->get_generation();
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams, arch, sched);
        inp_attn->self_kq_mask_swa_cnv = inp_attn->self_kq_mask_swa;
        inp_attn->self_n_kv_swa = attn_ctx->get_swa()->get_n_kv();
        inp_attn->self_generation_swa = attn_ctx->get_swa()->get_generation();
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot = attn_ctx->get_base()->build_input_v_rot(ctx0);

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->build_input_v_rot(ctx0);

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    // llama_memory_hybrid_iswa allocates a single recurrent plane (n_rs_seq == 0)
    if (cparams.n_rs_seq == 0 || s->ne[1] == (int64_t) mctx_cur->get_size()) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask     = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams, arch, sched);
        inp_attn->self_kq_mask_cnv = inp_attn->self_kq_mask;
        inp_attn->self_n_kv        = attn_ctx->get_base()->get_n_kv();
        inp_attn->self_generation  = attn_ctx->get_base()->get_generation();
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask_swa     = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams, arch, sched);
        inp_attn->self_kq_mask_swa_cnv = inp_attn->self_kq_mask_swa;
        inp_attn->self_n_kv_swa        = attn_ctx->get_swa()->get_n_kv();
        inp_attn->self_generation_swa  = attn_ctx->get_swa()->get_generation();
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot = attn_ctx->get_base()->build_input_v_rot(ctx0);

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->build_input_v_rot(ctx0);

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos);
    ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

    inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos_swa);
    ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto * mctx_cur = is_swa ? inp_attn->mctx->get_swa() : inp_attn->mctx->get_base();

    auto * k_rot = mctx_cur->get_k_rot(il);
    auto * v_rot = mctx_cur->get_v_rot(il);

    if (k_rot) {
        q_cur = ggml_mul_mat_aux(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = ggml_mul_mat_aux(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot && v_cur) {
        v_cur = ggml_mul_mat_aux(ctx0, v_cur, v_rot);
    }

    ggml_build_forward_expand(gf, q_cur);
    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }
    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        const auto & k_idxs = is_swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }
    if (v_cur) {
        const auto & v_idxs = is_swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask   = is_swa ? inp_attn->get_kq_mask_swa() : inp_attn->get_kq_mask();
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;
    ggml_tensor * k         = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v         = mctx_cur->get_v(ctx0, il);

    GGML_ASSERT(kq_mask->type != GGML_TYPE_I32);

    // fork: materialize indexed relative-position bias into the additive post-scale mask
    // (this tree keeps ggml_flash_attn_ext unchanged without fused indexed-bias arguments)
    if (bias) {
        const int64_t n_head_q = q_cur->ne[1];
        const int64_t n_stream = k->ne[3];
        const int64_t n_tps    = q_cur->ne[2] / n_stream;
        const int64_t n_kv     = bias_idxs ? bias_idxs->ne[0] : k->ne[2];
        const int64_t q_tile   = (bias_idxs && n_stream == 1)
            ? llama_inkling2_rel_bias_q_tile(n_kv, n_head_q, n_tps, inkling2_rel_bias_budget_bytes)
            : n_tps;

        if (bias_idxs && n_stream == 1 && q_tile < n_tps) {
            // Tile query tokens while keeping all n_head_q heads together so ggml_get_rows uses full
            // n_head_q-wide rows and FlashAttention preserves full GQA K/V sharing.
            auto concat_tree = [&](std::vector<ggml_tensor *> items, int dim) -> ggml_tensor * {
                GGML_ASSERT(!items.empty());
                while (items.size() > 1) {
                    std::vector<ggml_tensor *> next;
                    next.reserve((items.size() + 1) / 2);
                    for (size_t i = 0; i < items.size(); i += 2) {
                        if (i + 1 < items.size()) {
                            next.push_back(ggml_concat(ctx0, items[i], items[i + 1], dim));
                        } else {
                            next.push_back(items[i]);
                        }
                    }
                    items = std::move(next);
                }
                return items.front();
            };

            // Permute the compact relative-position table once: [n_rel, n_head_q, n_tps] -> [n_head_q, n_rel, n_tps].
            ggml_tensor * bias_table_all = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));

            // Vulkan requires storage-buffer view offsets for GET_ROWS (and other non-misalign ops) to
            // satisfy minStorageBufferOffsetAlignment (worst-case 256 bytes); materialize a contiguous
            // slice via GGML_OP_CPY (which supports misaligned source views) whenever a tile offset
            // falls off a 256-byte boundary (for example q_tile < 16 on arbitrary n_rel / n_kv).
            constexpr size_t k_storage_align = 256;

            std::vector<ggml_tensor *> tile_outs;
            tile_outs.reserve(size_t((n_tps + q_tile - 1) / q_tile));
            for (int64_t t0 = 0; t0 < n_tps; t0 += q_tile) {
                const int64_t nt = std::min<int64_t>(q_tile, n_tps - t0);

                const size_t q_offs          = size_t(t0) * q_cur->nb[2];
                const size_t bias_table_offs = size_t(t0) * bias_table_all->nb[2];
                const size_t idxs_offs       = size_t(t0) * bias_idxs->nb[1];
                const size_t mask_offs       = size_t(t0) * kq_mask->nb[1];

                ggml_tensor * q_t = ggml_view_3d(ctx0, q_cur,
                        q_cur->ne[0], q_cur->ne[1], nt,
                        q_cur->nb[1], q_cur->nb[2], q_offs);
                if (q_offs % k_storage_align != 0) {
                    q_t = ggml_cont(ctx0, q_t);
                }
                ggml_tensor * bias_table_t = ggml_view_3d(ctx0, bias_table_all,
                        bias_table_all->ne[0], bias_table_all->ne[1], nt,
                        bias_table_all->nb[1], bias_table_all->nb[2], bias_table_offs);
                if (bias_table_offs % k_storage_align != 0) {
                    bias_table_t = ggml_cont(ctx0, bias_table_t);
                }
                ggml_tensor * idxs_t = ggml_view_2d(ctx0, bias_idxs,
                        bias_idxs->ne[0], nt,
                        bias_idxs->nb[1], idxs_offs);
                if (idxs_offs % k_storage_align != 0) {
                    idxs_t = ggml_cont(ctx0, idxs_t);
                }
                ggml_tensor * mask_t = ggml_view_4d(ctx0, kq_mask,
                        kq_mask->ne[0], nt, 1, 1,
                        kq_mask->nb[1], nt * kq_mask->nb[1], nt * kq_mask->nb[1],
                        mask_offs);
                if (mask_offs % k_storage_align != 0) {
                    mask_t = ggml_cont(ctx0, mask_t);
                }

                ggml_tensor * bias_dense_t = ggml_get_rows(ctx0, bias_table_t, idxs_t);
                bias_dense_t = ggml_reshape_4d(ctx0, bias_dense_t, n_head_q, n_kv, nt, 1);
                bias_dense_t = ggml_cont(ctx0, ggml_permute(ctx0, bias_dense_t, 2, 0, 1, 3));

                ggml_tensor * mask_f32_t = mask_t->type == GGML_TYPE_F32 ? mask_t : ggml_cast(ctx0, mask_t, GGML_TYPE_F32);
                ggml_tensor * kq_mask_t  = ggml_add_inplace(ctx0, bias_dense_t, mask_f32_t);
                if (cparams.flash_attn) {
                    kq_mask_t = ggml_cast(ctx0, kq_mask_t, GGML_TYPE_F16);
                }

                ggml_tensor * tile_cur = build_attn_mha(q_t, k, v, nullptr, kq_mask_t, sinks, nullptr, kq_scale, il);
                ggml_build_forward_expand(gf, tile_cur);
                tile_outs.push_back(tile_cur);
            }

            ggml_tensor * cur = concat_tree(std::move(tile_outs), 1);
            cb(cur, "kqv_out", il);

            if (v_rot) {
                cur = ggml_mul_mat_aux(ctx0, cur, v_rot);
            }

            if (wo) {
                cur = build_lora_mm(wo, cur);
            }
            if (wo_b) {
                cur = ggml_add(ctx0, cur, wo_b);
            }

            return cur;
        }

        ggml_tensor * bias_dense = bias;
        if (bias_idxs) {
            ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
            bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
            bias_dense = ggml_reshape_4d(ctx0, bias_dense, n_head_q, bias_idxs->ne[0], n_tps, n_stream);
            bias_dense = ggml_cont(ctx0, ggml_permute(ctx0, bias_dense, 2, 0, 1, 3));
        }
        ggml_tensor * mask_f32 = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        cb(bias_dense, "kq_bias", il);
        kq_mask = bias_idxs ? ggml_add_inplace(ctx0, bias_dense, mask_f32) : ggml_add(ctx0, bias_dense, mask_f32);
        if (cparams.flash_attn) {
            kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
        }
        cb(kq_mask, "kq_mask_bias", il);
    }

    ggml_tensor * cur = build_attn_mha(q_cur, k, v, nullptr, kq_mask, sinks, nullptr, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = ggml_mul_mat_aux(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }
    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    if (!cparams.embeddings) {
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (arch == LLM_ARCH_MODERN_BERT) {
                    // modern bert gte reranker builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    if (arch == LLM_ARCH_MODERN_BERT) {
                        cur = ggml_gelu(ctx0, cur);
                    } else {
                        cur = ggml_tanh(ctx0, cur);
                    }
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits || res->t_logits->ne[1] == 0) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, int32_t> seq_to_logit_row;
    int32_t logit_row_idx = 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (ubatch.output[i]) {
            llama_seq_id seq_id = ubatch.seq_id[i][0];
            seq_to_logit_row[seq_id] = logit_row_idx;
            logit_row_idx++;
        }
    }

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // res->t_logits already has ne[1] >= 1 here, so inactive samplers can safely view row 0
    // without allocating and copying an extra padded logits row on every step.
    ggml_tensor * logits_t = res->t_logits;

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = seq_to_logit_row.find(seq_id);

        // inactive samplers always work on the first row
        const auto row_idx = it != seq_to_logit_row.end() ? it->second : 0;
        const int i_out    = it != seq_to_logit_row.end() ? 1          : 0;

        ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row_idx * logits_t->nb[1]);
        ggml_format_name(logits_seq, "logits_seq_%d", seq_id);

        struct llama_sampler_data data = {
            /*.logits      =*/ logits_seq,
            /*.probs       =*/ nullptr,
            /*.sampled     =*/ nullptr,
            /*.candidates  =*/ nullptr,
        };

        assert(sampler->iface->backend_apply);
        sampler->iface->backend_apply(sampler, ctx0, gf, &data);

        if (data.sampled != nullptr) {
            res->t_sampled[seq_id] = data.sampled;
            outs[1] = data.sampled;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.probs != nullptr) {
            res->t_sampled_probs[seq_id] = data.probs;
            outs[1] = data.probs;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.logits != nullptr) {
            res->t_sampled_logits[seq_id] = data.logits;
            outs[1] = data.logits;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.candidates != nullptr) {
            res->t_candidates[seq_id] = data.candidates;
            outs[1] = data.candidates;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }
    }

    // TODO: Call llama_sampler_accept_ggml after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        if (auto it = res->t_sampled.find(seq_id); it != res->t_sampled.end()) {
            ggml_tensor * selected_token = it->second;
            if (selected_token != nullptr) {
                llama_sampler_accept_ggml(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
