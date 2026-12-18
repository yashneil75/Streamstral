#include "llama-context.h"
#include "llama-attn-spill.h"
#include "llama-node-name.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "ssd/cpu-runtime.h"
#include "ssd/model-adapter.h"
#include "ssd/host-gather.h"
#include "ssd/dense-homes.h"
#include "ssd/expert-homes.h"
#include "ssd/ple-reader.h"
#include "ssd/ple-warmer.h"
#include "ggml-ssd/gpu/shared-memory.h"
#include "ggml-ssd/place/runtime-policy.h"
#include "ggml-ssd/platform/file.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

//
// llama_context
//

namespace {

static std::atomic<uint64_t> ssd_cpu_sink_context_epoch { 1 };

}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    ssd_runtime(params.ssd_options ? std::make_unique<llama_ssd_context>(
            *params.ssd_options, model.mtp_override, model.hparams.n_layer) : nullptr),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    // the rollback planes of the recurrent state exist where the model's graph writes them
    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && model.arch != LLM_ARCH_QWEN35MOE && model.arch != LLM_ARCH_QWEN4EXP) {
        LLAMA_LOG_INFO("%s: the recurrent state of %s does not roll back; n_rs_seq %u -> 0\n", __func__,
            llm_arch_name(model.arch), cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings       = params.embeddings;
    cparams.embeddings_nextn = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;
    if (ssd_runtime) {
        const auto * engram = ssd_runtime->settings.integer("model.engram_prefetch");
        const auto * hc = ssd_runtime->settings.integer("model.hc_fused");
        if (engram) { cparams.ssd_engram_prefetch = *engram != 0; }
        if (hc) { cparams.ssd_hc_fused = *hc != 0; }
    }
    cparams.pooling_type     = params.pooling_type;
    cparams.warmup           = false;

    cparams.embeddings_layer_inp.resize(hparams.n_layer + 1, false);
    embd_layer_inp.resize(hparams.n_layer + 1);
    const bool paired_draft = model.arch == LLM_ARCH_DFLASH;
    const bool is_eagle3 = model.arch == LLM_ARCH_EAGLE3;
    const bool is_gemma4_assistant = model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
    const bool needs_target_ctx = paired_draft || is_gemma4_assistant ||
            (is_eagle3 && (model.tok_embd == nullptr || model.output == nullptr));
    cparams.ctx_other = needs_target_ctx ? params.ctx_other : nullptr;
    if (is_gemma4_assistant) {
        if (cparams.ctx_other == nullptr) {
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }
        const auto * target = llama_get_model(cparams.ctx_other);
        if (!target || !target->tok_embd || target->tok_embd->ne[0] != hparams.n_embd_inp() ||
                target->tok_embd->ne[1] < model.vocab.n_tokens()) {
            throw std::runtime_error("Gemma 4 assistant requires the matching target model's token embeddings");
        }
    }
    if (paired_draft || is_eagle3) {
        const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
        auto validate_shared = [&](const ggml_tensor * own, const ggml_tensor * other) {
            if (!own && (!other || other->ne[0] != hparams.n_embd || other->ne[1] < model.vocab.n_tokens())) {
                throw std::runtime_error("the draft requires the matching target model's embedding or output weights");
            }
        };
        validate_shared(model.tok_embd, target ? target->tok_embd : nullptr);
        validate_shared(model.output, target ? target->output : nullptr);

        if (model.d2t && !hparams.no_alloc) {
            std::vector<int64_t> ids(model.d2t->ne[0]);
            ggml_backend_tensor_get(model.d2t, ids.data(), 0, ids.size() * sizeof(ids[0]));
            std::sort(ids.begin(), ids.end());
            if (ids.empty() || ids.front() < 0 || ids.back() >= model.vocab.n_tokens() ||
                    std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
                throw std::runtime_error(is_eagle3
                        ? "invalid EAGLE3 d2t vocabulary scatter indices"
                        : "invalid DSpark vocabulary scatter indices");
            }
        }
    }

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    // A sequence's context past the trained one holds positions the model has not seen, and its cache memory is
    // wasted, unless the RoPE is scaled to stretch the trained context. Sequences with caches of their own hold one
    // each; sequences that share a cache (kv_unified) may hold it between them, and theirs is left as asked.
    const uint32_t n_seq_ctx = std::max<uint32_t>(1, params.n_seq_max);
    const uint64_t n_ctx_max = uint64_t(hparams.n_ctx_train)*n_seq_ctx;
    if (hparams.n_ctx_train > 0 && cparams.n_ctx > n_ctx_max && (n_seq_ctx == 1 || !params.kv_unified) &&
            params.rope_freq_scale == 0.0f && params.yarn_orig_ctx == 0) {
        LLAMA_LOG_INFO("%s: n_ctx = %u is past the model's trained context, using n_ctx_train = %u a sequence\n",
                __func__, cparams.n_ctx, hparams.n_ctx_train);
        cparams.n_ctx = (uint32_t) n_ctx_max;
    }
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // Follow ctx_other's flash attention setting when sharing its KV cache layout (v_trans = !flash_attn).
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cpu_sink_enabled = ssd_runtime && !ssd_runtime->settings.sources()->empty();
    dense_gpu_phase_gate_enabled = cpu_sink_enabled;
    if (cpu_sink_enabled) {
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
                (model.split_mode() == LLAMA_SPLIT_MODE_ROW && model.n_devices() > 1)) {
            throw std::runtime_error("SSD experts support single-device and layer split modes");
        }
        if (llama_ssd::describe_experts(model.arch, model.hparams, -1).activation ==
                llama_ssd::expert_activation::unsupported) {
            throw std::runtime_error("SSD CPU experts do not support this model architecture");
        }
        if (cparams.n_seq_max != 1) {
            throw std::runtime_error("SSD CPU experts require --parallel 1 (-np 1)");
        }
        if (cparams.n_ubatch > uint32_t(std::numeric_limits<int>::max() / 16)) {
            throw std::runtime_error("grouped CPU prefill ubatch exceeds route index range");
        }
        cpu_prefill_hint = *ssd_runtime->settings.integer("prefill.lookahead") != 0;
    }
    // The retained resource profile sizes each request's prompt graph, then
    // keeps a one-token decode graph. The configured ubatch remains available
    // to the recurrent backend and to the next prompt.
    reserve_horizon_enabled = true;
    // A prompt in one pass, the SSD experts' (each pass reads the experts it routes to once), its ubatch as large as
    // the context: each prompt reserves its own graph, a smaller ubatch where that does not fit (prefill_refit).
    cpu_prefill_actual_shape_enabled = cpu_sink_enabled;
    if (cpu_prefill_actual_shape_enabled) {
        cpu_prefill_configured_ubatch = cparams.n_ubatch;
        if (cparams.n_rs_seq > 0) {
            cpu_sink_decode_rows = std::min<uint32_t>(
                std::min<uint32_t>(1u + cparams.n_rs_seq, 32u),
                std::max<uint32_t>(1u, cpu_prefill_configured_ubatch));
        }
    }
    // An SSD context's prompt graph holds the outputs the request asks for, not one a token: with routed experts or
    // without.
    cpu_prefill_output_sizing_enabled = ssd_runtime != nullptr;
    if (cpu_prefill_output_sizing_enabled) { sched_reserve_n_outputs = cparams.n_seq_max; }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        if ((model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) && cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const auto & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        if ((model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) &&
                cparams.ctx_other) {
            const auto * target = llama_get_model(cparams.ctx_other);
            auto check_borrowed_buffer = [&](const ggml_tensor * t, const char * role) {
                if (!t || !t->buffer) {
                    return;
                }
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
                const bool supported = std::any_of(backends.begin(), backends.end(),
                        [buft](const ggml_backend_ptr & b) {
                            return ggml_backend_supports_buft(b.get(), buft);
                        });
                if (!supported) {
                    throw std::runtime_error(format(
                            "paired draft backends cannot access target %s buffer (%s); "
                            "select a compatible draft device or keep the weight on a shared device",
                            role, ggml_backend_buft_name(buft)));
                }
            };
            if ((!model.tok_embd || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) && target) {
                check_borrowed_buffer(target->tok_embd, "embedding");
            }
            if (!model.output && model.arch != LLM_ARCH_GEMMA4_ASSISTANT && target) {
                check_borrowed_buffer(target->output, "output");
            }
        }

        if (ssd_runtime) {
            for (const auto & backend : backends) { ssd_runtime->attach_backend(backend.get(), model.split_mode()); }
            // A model without routed experts streams the layers it keeps in host memory to the GPU; one with them
            // keeps the scheduler's own rule for any weight there, as before.
            ssd_runtime->stream.set_streaming(model.hparams.n_expert == 0);
            // the model files its homed layers are mapped from: a streamed layer without a pinned copy is read from
            // the drive, around the page cache
            const llama_dense_homes * homes = model.dense_homes();
            if (homes && ssd_runtime->services.gpu_transport && !homes->files().empty()) {
                std::vector<ssd::gpu::stream_file> files;
                for (const auto & file : homes->files()) {
                    std::string error;
                    const int fd = ssd::platform::open_direct(file.path.c_str(), &error);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("%s: %s reads through its mapping: %s\n", __func__, file.path.c_str(), error.c_str());
                        continue;
                    }
                    files.push_back({file.base, uint64_t(file.bytes), fd});
                }
                (void) ssd_runtime->stream.stream_files(files.data(), files.size());
            }
            // After the backends: the sink has a GPU tier only when one of them injected its provider.
            if (cpu_sink_enabled) {
                // the routed layers (up, gate and down experts each) and their expert layout, described once here
                using layers = std::vector<ssd::store::expert_layout::routed_layer>;
                std::vector<std::pair<const ssd::runtime_services *, layers>> groups;
                const auto epoch = ssd_cpu_sink_context_epoch.fetch_add(1, std::memory_order_relaxed);
                const bool arch_ungated =
                    llama_ssd::describe_experts(model.arch, model.hparams, -1).activation == llama_ssd::expert_activation::relu_sqr;
                const auto model_routed_n_phys = [](const llama_model & m) noexcept -> uint32_t {
                    if (m.arch == LLM_ARCH_INKLING2_LOOP && m.inkling2_n_phys > 0) {
                        return std::min(uint32_t(m.inkling2_n_phys), m.hparams.n_layer_all());
                    }
                    if (m.arch == LLM_ARCH_METIS16 && m.metis_n_layer_phys > 0) {
                        return std::min(m.metis_n_layer_phys, m.hparams.n_layer_all());
                    }
                    return m.hparams.n_layer_all();
                };
                const auto model_routed_layer_phys = [](const llama_model & m, int il) noexcept -> int {
                    if (m.arch == LLM_ARCH_INKLING2_LOOP && m.inkling2_n_phys > 0 &&
                            m.inkling2_core_start < m.inkling2_core_end &&
                            il >= m.inkling2_n_phys && il < int(m.hparams.n_layer)) {
                        return m.inkling2_layer_phys(il);
                    }
                    if (m.arch == LLM_ARCH_METIS16 && m.metis_n_layer_phys > 0 &&
                            il >= int(m.metis_n_layer_phys) && il < int(m.hparams.n_layer)) {
                        return il % int(m.metis_n_layer_phys);
                    }
                    return il;
                };
                const uint32_t n_routed_phys = model_routed_n_phys(model);
                for (uint32_t il = 0; il < n_routed_phys; ++il) {
                    const auto & layer = model.layers[il];
                    const bool merged_gate_up = !arch_ungated && layer.ffn_gate_up_exps &&
                        !layer.ffn_up_exps && !layer.ffn_gate_exps && layer.ffn_down_exps;
                    const bool ungated = arch_ungated && !layer.ffn_gate_exps && !layer.ffn_gate_up_exps;
                    const bool separate = !layer.ffn_gate_up_exps && layer.ffn_up_exps &&
                        (layer.ffn_gate_exps || ungated) && layer.ffn_down_exps;
                    if (merged_gate_up || separate) {
                        const auto * target = &ssd_runtime->services_for(model.dev_layer(il));
                        auto group = std::find_if(groups.begin(), groups.end(),
                            [target](const auto & item) { return item.first == target; });
                        if (group == groups.end()) {
                            groups.emplace_back(target, layers{});
                            group = std::prev(groups.end());
                        }
                        if (merged_gate_up) {
                            group->second.push_back({ int32_t(il), { nullptr, nullptr, layer.ffn_down_exps }, false, layer.ffn_gate_up_exps });
                        } else {
                            group->second.push_back({ int32_t(il), { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps }, ungated, nullptr });
                        }
                    }
                }
                if (groups.empty()) { throw std::runtime_error("the model has no routed expert layers"); }
                cpu_sink_runtime = std::make_unique<llama_ssd_executor_group>();
                if (n_routed_phys < model.hparams.n_layer_all()) {
                    const uint32_t n_all = model.hparams.n_layer_all();
                    cpu_sink_runtime->layer_map.resize(n_all);
                    for (uint32_t il = 0; il < n_all; ++il) {
                        cpu_sink_runtime->layer_map[il] = model_routed_layer_phys(model, int(il));
                    }
                }
                for (const auto & group : groups) {
                    cpu_sink_runtime->add(epoch, group.second, ssd_runtime->settings, *group.first, ssd_runtime->sources,
                        ssd_runtime->probe_mode);
                }
            }
            auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            const auto get_api = reinterpret_cast<ssd::cpu::get_api_v2>(
                ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
            const auto * api = get_api ? get_api() : nullptr;
            if (!ssd::cpu::valid(api)) {
                throw std::runtime_error("CPU backend has no compatible SSD executor table");
            }
            // The host budget the settings give (host.headroom_mib, host.budget_mib), with routed experts or without:
            // the CPU backend's work memory takes its room from it as the expert caches do.
            if (!api->cache_make_room(nullptr, &ssd_runtime->settings, &ssd_runtime->services, 0, 0)) {
                throw std::runtime_error("cannot configure the context host budget");
            }
            for (auto & entry : ssd_runtime->additional_devices) {
                if (!api->cache_make_room(nullptr, &ssd_runtime->settings, &entry.second.services, 0, 0)) {
                    throw std::runtime_error("cannot configure host budget for the additional GPU");
                }
            }
            if (!api->attach_services(backend_cpu, &ssd_runtime->services)) {
                throw std::runtime_error("cannot attach context-owned CPU runtime services");
            }
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max, params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    std::string spill_directory;
    std::shared_ptr<llama_kv_spill_budget> spill_budget;
    if (ssd_runtime) {
        if (const auto * paths = ssd_runtime->settings.paths("kv.spill_directory"); paths && !paths->empty()) {
            if (paths->size() != 1 || cparams.n_seq_max != 1) {
                throw std::invalid_argument("kv.spill_directory requires one directory and one sequence");
            }
            spill_directory = paths->front();
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k   =*/ params.type_k,
            /*.type_v   =*/ params.type_v,
            /*.swa_full =*/ params.swa_full,
        };

        auto apply_n_ctx_seq = [&](uint32_t new_n_ctx_seq) {
            cparams.n_ctx_seq = new_n_ctx_seq;
            cparams.n_ctx     = cparams.kv_unified ? new_n_ctx_seq : new_n_ctx_seq * cparams.n_seq_max;
            cparams.n_batch   = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;
            cparams.n_ubatch  = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
            if (cpu_prefill_actual_shape_enabled) {
                cpu_prefill_configured_ubatch = cparams.n_ubatch;
                if (cpu_sink_decode_rows > cpu_prefill_configured_ubatch) {
                    cpu_sink_decode_rows = std::max<uint32_t>(1u, cpu_prefill_configured_ubatch);
                }
            }
        };

        // n_ctx 0 in an SSD context: the largest context whose KV cache fits memory when full, with routed experts or
        // without (the expert caches and the layers a GPU holds give it room as it grows). On a discrete GPU with
        // growable host buffers, overflow layers can spill to host RAM automatically; with kv.spill_directory, overflow
        // past memory spills layer-by-layer to the SSD directory.
        const bool fit_requested = params.n_ctx == 0 && ssd_runtime && cparams.n_seq_max == 1;
        const bool has_discrete_gpu = std::any_of(model.devices.begin(), model.devices.end(),
                [](const auto & dev) { return dev.dev && !ssd::gpu::shares_host_memory(dev.dev); });
        const bool host_spill_candidate = ssd_runtime && cparams.n_seq_max == 1 &&
            has_discrete_gpu && cparams.n_ctx > llama_kv_cache::n_grow_default;
        const bool dynamic_q8_candidate = ssd_runtime && cparams.n_seq_max == 1 &&
            cparams.flash_attn &&
            params_mem.type_k == GGML_TYPE_F16 && params_mem.type_v == GGML_TYPE_F16 &&
            cparams.n_ctx > llama_kv_cache::n_grow_default;
        bool backend_limit_checked = false;
        if (fit_requested || !spill_directory.empty() || host_spill_candidate || dynamic_q8_candidate) {
            const uint32_t fitted = fit_context(params_mem, spill_directory, spill_budget, fit_requested, &backend_limit_checked);
            const bool clamp_explicit_ssd = !spill_directory.empty() && spill_budget != nullptr && spill_budget->resident_cells > 0;
            if (fitted && fitted < cparams.n_ctx && (fit_requested || clamp_explicit_ssd)) {
                apply_n_ctx_seq(fitted);
            }
            if (fit_requested || !spill_directory.empty() || spill_budget) {
                LLAMA_LOG_INFO("%s: n_ctx = %u, what memory holds of the trained %u (n_batch = %u, n_ubatch = %u)\n",
                        __func__, cparams.n_ctx, hparams.n_ctx_train, cparams.n_batch, cparams.n_ubatch);
            }
        }
        if (!backend_limit_checked) {
            uint32_t backend_limit = UINT32_MAX;
            try {
                auto & no_alloc = const_cast<llama_hparams &>(model.hparams).no_alloc;
                const bool saved = no_alloc;
                no_alloc = true;
                try {
                    std::unique_ptr<llama_memory_i> probe(model.create_memory(params_mem, cparams));
                    if (probe) {
                        backend_limit = probe->max_context_cells();
                    }
                } catch (...) {
                    no_alloc = saved;
                    throw;
                }
                no_alloc = saved;
            } catch (const std::exception & error) {
                LLAMA_LOG_WARN("%s: cannot query backend KV tensor limit: %s\n", __func__, error.what());
            }
            if (backend_limit < UINT32_MAX && cparams.n_ctx_seq > backend_limit) {
                const uint32_t aligned_limit = backend_limit - backend_limit % 256;
                if (params.n_ctx == 0 && aligned_limit >= 256) {
                    const uint32_t prev_seq = cparams.n_ctx_seq;
                    apply_n_ctx_seq(aligned_limit);
                    LLAMA_LOG_INFO("%s: backend KV tensor limit caps n_ctx_seq from %u to %u (n_ctx = %u, n_batch = %u, n_ubatch = %u)\n",
                            __func__, prev_seq, cparams.n_ctx_seq, cparams.n_ctx, cparams.n_batch, cparams.n_ubatch);
                } else {
                    throw std::runtime_error(format(
                            "the backend's KV tensor limit allows at most %u context cells per sequence; requested %u",
                            aligned_limit, cparams.n_ctx_seq));
                }
            }
        }

        memory.reset(model.create_memory(params_mem, cparams));
        const auto sync_memory_rebind = [this]() {
            if (sched) {
                ggml_backend_sched_synchronize(sched.get());
                kv_pass_in_flight.store(false, std::memory_order_release);
                finish_ssd_kv_pass(/*allow_defer=*/false);
                ggml_backend_sched_reset(sched.get());
            }
            kv_pinned_probe_armed = false;
            if (!kv_pinned_tuner_reserving_alt) {
                if (kv_pinned_tuner.invalidate_if_probing()) {
                    kv_pinned_tuner_flip_pending = false;
                }
            }
            if (gf_res_prev) { gf_res_prev->reset(); }
            clear_gf_cache();
            sched_need_reserve = true;
            // Where decode runs each node was recorded for the cache's old storage: a spilled layer is written on
            // the CPU and read through staging, a restored one on its device again. A prompt graph is compared with
            // the decode graph of the same storage, recorded again when the decode graph is next reserved.
            clear_decode_gpu_nodes();
        };
        if (memory) {
            memory->set_sync(sync_memory_rebind);
        }
        if (spill_budget) {
            spill_budget->synchronize = [this, sync_memory_rebind](int32_t spilled_delta) {
                sync_memory_rebind();
                GGML_ASSERT(spilled_delta >= 0 || kv_spilled_layers >= uint32_t(-spilled_delta));
                kv_spilled_layers = uint32_t(int64_t(kv_spilled_layers) + spilled_delta);
                cparams.pipeline_parallel = kv_spilled_layers == 0 && kv_default_pipeline;
            };
#if defined(_WIN32)
            spill_budget->driver_host_headroom = [this](uint64_t & avail, uint64_t & reserve) -> bool {
                if (!ssd_runtime || !ssd_runtime->host) {
                    avail   = UINT64_MAX;
                    reserve = 0;
                    return true;
                }
                const auto nl = ssd_runtime->host->non_local_available();
                const auto st = ssd_runtime->host->state();
                if (!nl || !st) {
                    return false;
                }
                avail   = nl.value;
                reserve = st.value.reserve;
                return true;
            };
#endif
            spill_budget->should_enable_ssd_page_cache = [this](uint64_t ssd_active_bytes) -> bool {
                llama_ssd_kv_page_cache_input in{};
                return eval_ssd_kv_page_cache(ssd_active_bytes, ggml_time_us(), in).allow;
            };
            if (!memory || !memory->set_kv_spill(spill_budget)) {
                if (!spill_directory.empty()) {
                    throw std::runtime_error("the chosen context does not support SSD-backed cache growth");
                }
                LLAMA_LOG_WARN("%s: the chosen context does not support host-RAM KV spill; keeping resident cache\n", __func__);
            } else {
                kv_spill_budget = spill_budget;
            }
        }

        // The KV cache allocates its cells as they are used. Before it allocates more, the expert caches give the room
        // (on unified memory the device's bytes are the host's DRAM; a discrete GPU's tier gives its own in the
        // allocation); where they have none left, the layers the GPU holds give theirs; a refusal fails the batch that
        // needed them.
        if (memory) {
            memory->set_commit([this](size_t host_bytes, size_t device_bytes, bool restoring, const std::function<bool()> & allocate) {
                const auto admit = [&](bool ok) {
                    if (restoring && !ok) { ++n_state_resource_refusals; }
                    return ok;
                };
                const auto grow = [&] {
                    if (allocate()) { return true; }
                    if (shrink_idle_compute_buffers() && allocate()) { return true; }
                    // Prefer in-place F16 -> Q8_0 KV compression (driven by grow_cells's reactive
                    // spill loop) before evicting GPU-homed expert or dense layer weights.
                    if (device_bytes && kv_spill_budget && kv_spill_budget->defer_homes_evict) {
                        return false;
                    }
                    if (device_bytes) {
                        while (give_expert_layers(nullptr, device_bytes)) {
                            if (allocate()) { return true; }
                        }
                    }
                    if (device_bytes && give_dense_layers(device_bytes) && allocate()) { return true; }
                    return false;
                };
                if (!cpu_sink_runtime) {
                    return admit(grow());
                }
                auto granted = cpu_sink_runtime->primary().take_room(host_bytes, device_bytes);
                if (!granted) {
                    if (kv_spill_budget && kv_spill_budget->defer_homes_evict) {
                        LLAMA_LOG_DEBUG("%s: deferring expert-home eviction during KV growth to try Q8_0 compression: %s\n",
                                __func__, granted.error.c_str());
                    } else {
                        LLAMA_LOG_ERROR("%s: no room for more KV cache: %s\n", __func__, granted.error.c_str());
                    }
                    return admit(false);
                }
                // A saved sequence is read before the request opens its prefill phase. Give its KV rows
                // the same access to reclaimable VRAM that a cold prefill gets, without closing an open phase.
                const bool reserve_restore = restoring && device_bytes &&
                                             cpu_sink_runtime->uses_gpu_residency_tier() &&
                                             !cpu_prefill_reserve_pending;
                if (reserve_restore) {
                    if (sched) { synchronize(); }
                    cpu_sink_runtime->begin_request();
                }
                bool allocated = false;
                try {
                    allocated = grow();
                } catch (...) {
                    if (reserve_restore) { cpu_sink_runtime->phase_complete(false); }
                    throw;
                }
                const bool phase_ok = !reserve_restore || cpu_sink_runtime->phase_complete(false);
                if (!allocated) {
                    granted.value.cancel();
                    return admit(false);
                }
                granted.value.commit();
                return admit(phase_ok);
            });
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;
        kv_default_pipeline = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // Nothing is cached yet: the first reserve covers one ubatch of positions and
        // grows with the context (decode) or is sized per request (actual-shape prefill).
        reserve_horizon_min = std::max<uint32_t>(1, std::min(cparams.n_ubatch, cparams.n_ctx));
        sched_reserve_n_ctx = reserve_horizon_bucket(1);
        // Where each prompt reserves its own graph (actual-shape prefill), the context starts as a request leaves
        // it (moe_prefill_phase_workspace): the graph for one token, the configured ubatch kept as the prompt graphs'
        // bound. The expert caches then size themselves at load beside the decode graph, and every graph that runs
        // takes its room when it is reserved (reserve_compute_graph), the load's passes and each prompt's alike.
        // Reserved at the configured ubatch (8192 tokens with one pass a prompt), the graph left a Mac's RAM cache
        // 15.5 GB at load instead of 23 GB.
        if (cpu_prefill_actual_shape_enabled) { cparams.n_ubatch = 1; }

        // Initialize lazy parallel direct-I/O reader before the initial sched_reserve() so graph
        // topology already matches runtime (zero descriptors opened or threads spawned until first cold row).
        // Skip in --ssd-decode-probe (where ple_warmer is also disabled) so repeated probe steps hit OS page cache.
        if (!model.ple_regions().empty() && !(ssd_runtime && ssd_runtime->probe_mode)) {
            const uint64_t page = llama_host_page_size();
            std::vector<ssd::ple_reader_region> r_regions;
            r_regions.reserve(model.ple_regions().size());
            for (const auto & reg : model.ple_regions()) {
                ssd::ple_reader_region desc;
                desc.path           = reg.path;
                desc.file_offset    = uint64_t(reg.offs);
                desc.bytes          = uint64_t(reg.bytes);
                desc.data           = reg.data;
                desc.warm_rel_start = (page > 0 && (reg.offs % page) != 0) ? (page - (reg.offs % page)) : 0;
                r_regions.push_back(std::move(desc));
            }
            ple_reader = std::make_unique<ssd::ple_reader>(std::move(r_regions));
            if (ssd::ple_reader::supports_tensor(model.per_layer_tok_embd)) {
                ple_tok_region_idx = ple_reader->find_region(model.per_layer_tok_embd);
                if (ple_tok_region_idx != SIZE_MAX) {
                    ple_reader->set_region_table_hint(ple_tok_region_idx, model.per_layer_tok_embd);
                }
            }
        }

        sched_reserve();

        // Calibrate per-device and host KV spill budgets against the baseline compute buffers and dense-stream ring
        // now that the initial graph has been reserved, so resident KV layers never starve future graph reserves.
        if (kv_spill_budget) {
            if (!cparams.flash_attn) {
                kv_spill_budget->dynamic_q8 = false;
            }
            llama_dense_homes * homes = model.dense_homes();
            const size_t dense_ring = homes && !homes->empty() && ssd_runtime && ssd_runtime->services.gpu_transport
                ? ssd::stream::runtime::ring_bytes_for(homes->largest()) + homes->largest_f16()
                : 0;
            size_t host_comp_overhead = 0;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                const size_t comp = backend_buf_exp_size[i];
                const bool is_host = ggml_backend_buft_is_host(backend_buft[i]);
                const bool is_shared = !is_host && dev && ssd::gpu::shares_host_memory(dev);
                if (is_host || is_shared) {
                    host_comp_overhead += comp;
                }
                if (is_host) {
                    continue;
                }
                if (comp > 0) {
                    kv_base_compute_bytes[dev] = std::max(kv_base_compute_bytes[dev], comp);
                }
                auto it = kv_spill_budget->device_limit.find(dev);
                if (it != kv_spill_budget->device_limit.end() && it->second != SIZE_MAX) {
                    size_t overhead = comp;
                    if (homes && homes->device() == dev) {
                        overhead += dense_ring;
                    }
                    it->second = it->second > overhead ? it->second - overhead : 0;
                }
            }
            if (kv_spill_budget->host_limit != SIZE_MAX && host_comp_overhead > 0) {
                kv_spill_budget->host_limit = kv_spill_budget->host_limit > host_comp_overhead
                    ? kv_spill_budget->host_limit - host_comp_overhead
                    : 0;
            }
            kv_host_limit_initial  = kv_spill_budget->host_limit;
            kv_host_limit_init_set = true;
        }

        // the layers the GPU holds, once the graph is reserved and before the expert caches take their storage
        hold_dense_layers();

        // Register the unified-memory reclaimer before holding expert layers so host-arbiter
        // admissions (KV growth, prompt compute graphs) can reclaim idle retained compute buffers
        // first, then tail homed expert layers on demand.
        if (cpu_sink_runtime && ssd_runtime && ssd_runtime->host) {
            const auto reg = ssd_runtime->host->set_homes_reclaimer([this](uint64_t bytes) {
                if (shrink_idle_compute_buffers()) {
                    return true;
                }
                if (in_refittable_prefill_reserve) {
                    return false;
                }
                if (kv_spill_budget && kv_spill_budget->defer_homes_evict) {
                    return false;
                }
                return give_expert_layers(nullptr, size_t(std::min<uint64_t>(bytes, SIZE_MAX)), /*unified_only=*/true);
            });
            if (!reg) {
                LLAMA_LOG_WARN("%s: could not register elastic reclaimer: %s\n", __func__, reg.error.c_str());
            }
        }
        hold_expert_layers(/*reserve_after=*/true);
        update_kv_q8_limits(/*log_quota=*/true);

        // Register the lowest-priority PLE page-cache warmer after hold_expert_layers() so discrete
        // full-fit hosts know whether routed experts are homed (warmed_bytes is 0 during homing).
        // Classify host memory domain once for lowest-priority page-cache consumers (PLE warmer & Tier-3 KV).
        if (ssd_runtime && ssd_runtime->host) {
            const auto host_state = ssd_runtime->host->state();
            bool has_shared_gpu   = false;
            bool has_discrete_gpu = false;
            for (ggml_backend_t b : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(b);
                if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                }
                if (ssd::gpu::shares_host_memory(dev)) {
                    has_shared_gpu = true;
                } else {
                    has_discrete_gpu = true;
                }
            }
            kv_page_cache_is_discrete = host_state && !has_shared_gpu &&
                (host_state.value.configured ? !host_state.value.unified : has_discrete_gpu);
        }

        // Skip in --ssd-decode-probe so background NVMe preads never contend with early 1-row probes.
        if (!model.ple_regions().empty() && ssd_runtime && ssd_runtime->host && !ssd_runtime->probe_mode) {
            std::vector<ssd::ple_warmer_region> regions;
            regions.reserve(model.ple_regions().size());
            for (const auto & reg : model.ple_regions()) {
                regions.push_back({ reg.path, reg.offs, reg.bytes });
            }
            ssd::ple_warmer_options warmer_opts;
            const bool is_discrete_host = kv_page_cache_is_discrete;
            const llama_expert_homes * homes = model.expert_homes();
            const int n_target = int(model.hparams.n_layer);
            const size_t target_total = homes ? homes->total_layers_before(n_target) : 0;
            const size_t target_held  = homes ? homes->held_layers_before(n_target) : 0;
            const bool target_experts_homed = homes &&
                (homes->all_held() || (target_total > 0 && target_held >= target_total));
            // On discrete hosts where no host expert cache competes (all target routed layers homed
            // or dense PLE model), surplus() already subtracts the 512 MiB floor: keep 256 MiB margin
            // (768 MiB total reserve instead of 1.5 GiB). Preserve UMA/macOS defaults verbatim.
            if (is_discrete_host && (target_experts_homed || !cpu_sink_runtime || !cpu_sink_runtime->has_cache())) {
                warmer_opts.min_safety_margin_bytes = 256ull << 20;
                warmer_opts.clamp_margin_to_floor   = false;
            }
            warmer_opts.on_held_changed = [this](uint64_t bytes) {
                this->publish_page_cache_held(/*is_ple=*/true, bytes);
            };
            ple_warmer = std::make_unique<ssd::ple_warmer>(
                std::move(regions),
                ssd_runtime->host.get(),
                [this](size_t region_idx, size_t rel_offs, size_t len) {
                    return this->model.drop_ple_pages(region_idx, rel_offs, len);
                },
                [this](size_t region_idx, uint64_t bytes) {
                    this->model.set_ple_warmed_bytes(region_idx, bytes);
                },
                [this]() noexcept {
                    return ssd_sink_pass_active.load(std::memory_order_acquire);
                },
                warmer_opts);
        }

        // Register a single composite lowest-priority page-cache reclaimer covering both PLE warming
        // and adaptive Tier-3 SSD KV page-cache residency (context_client keeps one slot).
        const bool need_kv_pc_reclaimer = kv_spill_budget && !kv_spill_budget->spill_directory.empty();
        if (ssd_runtime && ssd_runtime->host && (ple_warmer || need_kv_pc_reclaimer)) {
            const auto reg = ssd_runtime->host->set_page_cache_reclaimer([this](uint64_t bytes) {
                bool any = false;
                uint64_t ple_before = 0;
                {
                    std::lock_guard<std::mutex> lk(page_cache_pub_mtx);
                    ple_before = ple_page_cache_held;
                }
                if (ple_warmer && ple_before > 0) {
                    any = ple_warmer->reclaim(bytes) || any;
                }
                if (bytes > ple_before || ple_before == 0) {
                    const uint64_t rem = bytes > ple_before ? (bytes - ple_before) : bytes;
                    any = reclaim_ssd_kv_page_cache(rem) || any;
                }
                return any;
            });
            if (!reg) {
                LLAMA_LOG_WARN("%s: could not register page-cache reclaimer: %s\n", __func__, reg.error.c_str());
                ple_warmer.reset();
            } else if (ple_warmer && ple_reader) {
                for (size_t i = 0; i < model.ple_regions().size(); ++i) {
                    ple_reader->set_region_warm_rel_start(i, ple_warmer->region_rel_start(i));
                }
                ple_reader->set_warmed_query(
                    [](void * ud, size_t region_idx) noexcept -> uint64_t {
                        return static_cast<const ssd::ple_warmer *>(ud)->warmed_bytes(region_idx);
                    },
                    ple_warmer.get());
                ple_reader->set_warming_query(
                    [](void * ud) noexcept -> bool {
                        return static_cast<const ssd::ple_warmer *>(ud)->is_warming();
                    },
                    ple_warmer.get());
            }
        }

        // The expert caches' storage once the worst-case graph is reserved (the GPU tier's on unified memory, the RAM
        // cache's elsewhere when it can give room back; the sink decides): its page population then leaves every
        // request's path. Skip when every routed layer is already homed natively on the GPU.
        const bool all_experts_homed = model.expert_homes() && model.expert_homes()->all_held();
        if (cpu_sink_runtime && cpu_sink_runtime->has_cache() && backend_cpu && !all_experts_homed) {
            sync_cpu_sink_layer_priority();
            cpu_sink_runtime->reserve_tier(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)),
                int(model.hparams.n_expert_used));
            vram_tier_reserved = true;
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // Start background PLE warming immediately when no SSD expert cache preload will run;
    // otherwise ssd_preload() starts it once expert caches have claimed their NVMe & RAM share.
    if (ple_warmer) {
        const bool all_experts_homed = model.expert_homes() && model.expert_homes()->all_held();
        if (all_experts_homed || !cpu_sink_runtime || !cpu_sink_runtime->has_cache()) {
            ple_warmer->start();
        }
    }
}

llama_context::~llama_context() {
    {
        ggml_backend_sched_ssd_copy_stats now = {};
        ggml_backend_sched_ssd_copy_stats_get(sched.get(), &now);
        const std::string line = dense_stream.end(now);
        if (!line.empty()) {
            LLAMA_LOG_INFO("%s\n", line.c_str());
        }
    }
    // Graph nodes borrow this context's runtime. Complete their work before
    // releasing expert homes, cache pages, worker threads, and backend API pointers.
    if (ssd_runtime && ssd_runtime->host) {
        ssd_runtime->host->clear_page_cache_reclaimer();
    }
    if (ple_warmer) {
        ple_warmer->stop();
    }
    if (ssd_runtime && ssd_runtime->host) {
        (void) ssd_runtime->host->set_page_cache_held(0);
    }
    if (ssd_runtime && ssd_runtime->host) {
        ssd_runtime->host->clear_homes_reclaimer();
    }
    if (sched) {
        synchronize();
        ggml_backend_sched_set_kv_stage_cache(sched.get(), nullptr);
        ggml_backend_sched_set_kv_direct_reader(sched.get(), nullptr);
    }
    kv_stage_cache.reset();
    clear_gf_cache();
    ple_reader.reset();
    if (expert_homes_bound && model.expert_homes()) {
        if (sched) { synchronize(); }
        (void) model.expert_homes()->give_back(nullptr, SIZE_MAX);
        if (ssd_runtime && ssd_runtime->host) {
            (void) ssd_runtime->host->set_homes_device_held(0);
        }
        expert_homes_bound = false;
    }
    if (cpu_sink_runtime) {
        if (sched) { synchronize(); }
        cpu_sink_runtime.reset();
    }
    if (!model.hparams.no_alloc) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// A prompt's graphs hold the backends' memory pools at what the largest of them needs, the decode's reserve after it
// gives back what decode does not need: the expert caches take device memory back only at that boundary
// (ggml_backend_pool_hold, ggml_cuda_pool::reserve). A backend without a pool of its own has nothing to hold.
void llama_context::dense_pool_hold(bool hold) {
    if (!dense_gpu_phase_gate_enabled) {
        return;
    }
    using pool_hold_fn = void (*)(ggml_backend_t, bool);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto pool_hold = reinterpret_cast<pool_hold_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_pool_hold"));
        if (pool_hold != nullptr) {
            pool_hold(backend.get(), hold);
        }
    }
}

void llama_context::dense_graph_cache_begin_phase(int phase) {
    if (!dense_gpu_phase_gate_enabled) {
        return;
    }

    using graph_cache_begin_phase_fn = void (*)(ggml_backend_t, int);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto begin_phase = reinterpret_cast<graph_cache_begin_phase_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_begin_phase"));
        if (begin_phase != nullptr) {
            begin_phase(backend.get(), phase);
        }
    }
    dense_gpu_scheduler_graph_phase = phase;
}

void llama_context::dense_graph_cache_end_phase() {
    if ((!dense_gpu_phase_gate_enabled) ||
            dense_gpu_scheduler_graph_phase == 0) {
        return;
    }

    const int phase = dense_gpu_scheduler_graph_phase;
    const bool retain = phase == 2;
    using graph_cache_end_phase_fn = void (*)(ggml_backend_t, int, bool);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto end_phase = reinterpret_cast<graph_cache_end_phase_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_end_phase"));
        if (end_phase != nullptr) {
            end_phase(backend.get(), phase, retain);
        }
    }
    dense_gpu_scheduler_graph_phase = 0;
}

uint64_t llama_context::backend_graph_captures() const {
    if (!backend_graph_capture_procs_init) {
        backend_graph_capture_procs.clear();
        for (const auto & backend : backends) {
            ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend.get()) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg == nullptr) {
                continue;
            }
            auto fn = reinterpret_cast<ggml_backend_graph_captures_t>(
                ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_GRAPH_CAPTURES_PROC_NAME));
            if (fn != nullptr) {
                backend_graph_capture_procs.emplace_back(backend.get(), fn);
            }
        }
        backend_graph_capture_procs_init = true;
    }
    uint64_t total = 0;
    for (const auto & entry : backend_graph_capture_procs) {
        total += entry.second(entry.first);
    }
    return total;
}

size_t llama_context::trim_backend_graph_caches() {
    size_t evicted = 0;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend.get()) : nullptr;
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto trim_fn = reinterpret_cast<ggml_backend_graph_cache_trim_t>(
            ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_GRAPH_CACHE_TRIM_PROC_NAME));
        if (trim_fn != nullptr) {
            evicted += trim_fn(backend.get());
        }
    }
    return evicted;
}

static uint32_t ssd_cpu_sink_reserve_tokens(const llama_cparams & params, bool decode, uint32_t decode_rows) {
    // A decode graph holds the rows of one decode step: a token, or the most rows a draft verification has had
    // (decode_rows). Reserving the ubatch-sized graph during decode needlessly allocates GPU expert workspace.
    // Keep the configured ubatch intact so the next prefill is unchanged.
    if (decode && params.n_seq_max == 1) {
        return std::min(params.n_ctx, std::max(1u, decode_rows));
    }
    return std::min(params.n_ctx, params.n_ubatch);
}

llama_memory_context_ptr llama_context::memory_init_reserve() {
    if (sched_reserve_n_ctx == 0 || sched_reserve_n_ctx >= cparams.n_ctx) {
        return memory->init_full();
    }
    return memory->init_reserve(sched_reserve_n_ctx);
}

// The KV cache memory of a context of n cells, by buffer type: the memory module built as a model loaded with no_alloc
// builds it, its tensors sized and no memory taken.
static std::map<ggml_backend_buffer_type_t, size_t> llama_memory_size(const llama_model & model,
        const llama_memory_params & params_mem, llama_cparams cparams, uint32_t n, bool * can_grow = nullptr,
        std::map<ggml_backend_dev_t, size_t> * staging = nullptr, bool * can_spill = nullptr,
        uint32_t * max_cells = nullptr,
        std::map<ggml_backend_buffer_type_t, size_t> * sizes_q8 = nullptr) {
    cparams.n_ctx = cparams.n_ctx_seq = n;
    cparams.n_batch = std::min(cparams.n_batch, n);
    cparams.n_ubatch = std::min(cparams.n_ubatch, n);
    auto & hparams = const_cast<llama_hparams &>(model.hparams);
    const bool no_alloc = hparams.no_alloc;
    hparams.no_alloc = true;
    std::map<ggml_backend_buffer_type_t, size_t> sizes;
    try {
        std::unique_ptr<llama_memory_i> memory(model.create_memory(params_mem, cparams));
        // read while no_alloc holds: the sizes come from the tensors, not the placeholder buffers
        if (memory) {
            sizes = memory->memory_breakdown();
        }
        if (sizes_q8 && memory) {
            *sizes_q8 = memory->memory_breakdown_dynamic_q8();
        }
        if (can_grow) {
            *can_grow = memory && memory->get_can_grow();
        }
        if (staging && memory) {
            *staging = memory->kv_stage_bytes();
        }
        if (can_spill) {
            *can_spill = memory && memory->can_spill();
        }
        if (max_cells && memory) {
            *max_cells = memory->max_context_cells();
        }
    } catch (...) {
        hparams.no_alloc = no_alloc;
        throw;
    }
    hparams.no_alloc = no_alloc;
    return sizes;
}

uint32_t llama_context::fit_context(const llama_memory_params & params_mem, const std::string & spill_directory,
                                    std::shared_ptr<llama_kv_spill_budget> & spill_budget,
                                    bool fit_requested, bool * backend_limit_checked) const {
    constexpr uint32_t step = 8192;
    const uint32_t n_train = model.hparams.n_ctx_train;
    if (n_train <= step || !ssd_runtime || !ssd_runtime->host) {
        return 0;
    }
    std::map<ggml_backend_buffer_type_t, size_t> small, large, small_q8, large_q8;
    std::map<ggml_backend_dev_t, size_t> staging;
    bool can_grow = false, can_spill = false;
    uint32_t backend_limit = UINT32_MAX;
    try {
        small = llama_memory_size(model, params_mem, cparams, step, nullptr, nullptr, nullptr, nullptr, &small_q8);
        large = llama_memory_size(model, params_mem, cparams, n_train, &can_grow, &staging, &can_spill, &backend_limit, &large_q8);
    } catch (const std::exception & error) {
        LLAMA_LOG_WARN("%s: cannot size the KV cache: %s\n", __func__, error.what());
        return 0;
    }
    if (backend_limit_checked && (fit_requested || cparams.n_ctx_seq <= n_train)) {
        *backend_limit_checked = true;
    }
    const uint32_t aligned_limit = backend_limit < UINT32_MAX ? (backend_limit - backend_limit % 256) : UINT32_MAX;
    const uint32_t max_train = std::min(n_train, backend_limit);
    const uint32_t fit_limit = max_train >= step ? (max_train - max_train % step) : (max_train - max_train % 256);
    if (backend_limit < UINT32_MAX) {
        if ((!fit_requested && cparams.n_ctx_seq > backend_limit) || (fit_requested && fit_limit < 256)) {
            throw std::runtime_error(format(
                    "the backend's KV tensor limit allows at most %u context cells per sequence; requested %u",
                    aligned_limit, cparams.n_ctx_seq));
        }
        if (fit_requested && backend_limit < cparams.n_ctx_seq) {
            LLAMA_LOG_INFO("%s: backend KV tensor limit caps the fitted context at %u of %u trained cells\n",
                           __func__, fit_limit, n_train);
        }
    }
    // The room the expert caches would otherwise take: host memory (with a device's that is the host's) as the host
    // arbiter measures it, and each device's free memory less vram.reserve_mib. A device that shares the host's memory
    // has that limit of its own as well (Metal: the working set it keeps resident).
    const auto measured = ssd_runtime->host->measure(0);
    if (!measured) {
        LLAMA_LOG_WARN("%s: cannot measure host memory: %s\n", __func__, measured.error.c_str());
        return fit_requested && backend_limit < cparams.n_ctx_seq ? fit_limit : 0;
    }
    const auto * reserve_mib = ssd_runtime->settings.integer("vram.reserve_mib");
    const uint64_t reserve = reserve_mib ? uint64_t(*reserve_mib) << 20 : 0;
    const auto device_room = [reserve](ggml_backend_dev_t dev) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        return ssd::gpu::shares_host_memory(dev) && total == 0 ? HUGE_VAL :
            free > reserve ? double(free - reserve) : 0.0;
    };
    // what each memory holds of a context: fixed bytes and bytes a cell, between the two sizes
    struct term { double fixed = 0, cell = 0, room = 0; };
    term host;
    host.room = double(measured.value.surplus());
    // For SSD-backed KV spill, staging one layer and decode's mask row is working scratch the context needs,
    // not an optional cache: bound it by this process's own envelope rather than transient system-wide
    // available memory above the floor, which other processes or page cache can push to 0 at model load.
    const double host_ssd_room = double(measured.value.envelope_surplus());
    std::map<ggml_backend_dev_t, term> devices;
    for (const auto & [buft, bytes] : large) {
        const double at_small = small.count(buft) ? double(small.at(buft)) : 0.0;
        const double cell = (double(bytes) - at_small) / double(n_train - step);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const bool device = dev && !ggml_backend_buft_is_host(buft);
        const bool shared = device && ssd::gpu::shares_host_memory(dev);
        std::vector<term *> terms;
        if (!device || shared) {
            terms.push_back(&host);
        }
        if (device) {
            auto inserted = devices.emplace(dev, term{});
            if (inserted.second) {
                inserted.first->second.room = device_room(dev);
            }
            terms.push_back(&inserted.first->second);
        }
        for (term * t : terms) {
            t->fixed += at_small - cell*step;
            t->cell  += cell;
        }
    }
    const auto fits = [&](uint32_t n) {
        const auto holds = [n](const term & t) { return t.fixed + t.cell*n <= t.room; };
        if (!holds(host)) {
            return false;
        }
        for (const auto & device : devices) {
            if (!holds(device.second)) {
                return false;
            }
        }
        return true;
    };
    // A cache that cannot allocate its cells as they are used (e.g. a transposed V or composite meta device)
    // holds all of them from the start, taking memory the expert caches would use before any conversation needs it:
    // it holds no more than most conversations reach.
    constexpr uint32_t n_allocated_at_once = 32768;
    uint32_t n = can_grow ? fit_limit : std::min(fit_limit, n_allocated_at_once);
    if (n >= step) {
        while (n > step && !fits(n)) {
            n -= step;
        }
    } else {
        while (n > 256 && !fits(n)) {
            n -= 256;
        }
    }
    if (!can_grow) {
        LLAMA_LOG_INFO("%s: the KV cache allocates every cell at once: at most %u cells\n", __func__, n_allocated_at_once);
    }
    LLAMA_LOG_INFO("%s: %u cells of the trained %u fit: host %.0f + %.4f MiB a cell in %.0f MiB",
            __func__, n, n_train, host.fixed/1048576.0, host.cell/1048576.0, host.room/1048576.0);
    if (!spill_directory.empty() && host_ssd_room > host.room) {
        LLAMA_LOG_CONT(" (envelope %.0f MiB)", host_ssd_room/1048576.0);
    }
    for (const auto & device : devices) {
        LLAMA_LOG_CONT(", %s %.0f + %.4f MiB a cell in %.0f MiB", ggml_backend_dev_name(device.first),
                device.second.fixed/1048576.0, device.second.cell/1048576.0, device.second.room/1048576.0);
    }
    LLAMA_LOG_CONT("\n");
    if (!spill_directory.empty() && !can_spill) {
        // a memory whose cells cannot move to the SSD keeps the context that fits
        LLAMA_LOG_INFO("%s: this model's KV cache cannot spill to kv.spill_directory; the context fits memory\n", __func__);
    }
    ggml_backend_buffer_type_t host_buft = llama_kv_growable_buft(
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    bool has_discrete_gpu = false;
    for (const auto & [dev, t] : devices) {
        if (!ssd::gpu::shares_host_memory(dev)) {
            has_discrete_gpu = true;
            break;
        }
    }
    const bool can_host_spill = has_discrete_gpu && host_buft != nullptr;
    const bool has_dynamic_q8 = cparams.flash_attn && !large_q8.empty();

    term host_q8;
    host_q8.room = host.room;
    std::map<ggml_backend_dev_t, term> devices_q8;
    if (has_dynamic_q8) {
        for (const auto & [buft, bytes] : large_q8) {
            const double at_small = small_q8.count(buft) ? double(small_q8.at(buft)) : 0.0;
            const double cell = (double(bytes) - at_small) / double(n_train - step);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            const bool device = dev && !ggml_backend_buft_is_host(buft);
            const bool shared = device && ssd::gpu::shares_host_memory(dev);
            std::vector<term *> terms;
            if (!device || shared) {
                terms.push_back(&host_q8);
            }
            if (device) {
                auto inserted = devices_q8.emplace(dev, term{});
                if (inserted.second) {
                    inserted.first->second.room = device_room(dev);
                }
                terms.push_back(&inserted.first->second);
            }
            for (term * t : terms) {
                t->fixed += at_small - cell*step;
                t->cell  += cell;
            }
        }
    }

    if ((can_host_spill || !spill_directory.empty() || has_dynamic_q8) && can_grow && can_spill) {
        std::filesystem::space_info disk{};
        double small_bytes = 0;
        double large_bytes = 0;
        if (!spill_directory.empty()) {
            const auto path = std::filesystem::u8path(spill_directory);
            std::error_code error;
            disk = std::filesystem::space(path, error);
            if (error || !std::filesystem::is_directory(path, error)) {
                throw std::invalid_argument("kv.spill_directory must be an existing local SSD directory");
            }
            for (const auto & [buft, bytes] : large) {
                large_bytes += bytes;
                if (small.count(buft)) { small_bytes += small.at(buft); }
            }
        }

        // Dynamic layer-wise VRAM F16 -> VRAM Q8_0 (+Hadamard): keeps every layer resident on its home
        // device with zero staging reserve while nearly doubling resident context capacity.
        const auto q8_resident_fits = [&](uint32_t logical) {
            if (!has_dynamic_q8) {
                return false;
            }
            const auto holds = [logical](const term & t) { return t.fixed + t.cell*logical <= t.room; };
            if (!holds(host_q8)) {
                return false;
            }
            for (const auto & device : devices_q8) {
                if (!holds(device.second)) {
                    return false;
                }
            }
            return true;
        };

        // Layer-wise spill to Host RAM on discrete GPUs: keep as many layers as fit in VRAM (minus one
        // staging layer and decode's mask row) and hold the overflow layers in growable host RAM.
        const auto & eff_devices = has_dynamic_q8 ? devices_q8 : devices;
        const term & eff_host    = has_dynamic_q8 ? host_q8 : host;
        const auto host_spill_fits = [&](uint32_t logical) {
            if (!can_host_spill) {
                return false;
            }
            const double mask = double(logical)*sizeof(float);
            double host_overflow = 0.0;
            bool any_spilled = false;
            for (const auto & [dev, t] : eff_devices) {
                if (ssd::gpu::shares_host_memory(dev)) {
                    if (t.fixed + t.cell*logical > t.room) { return false; }
                    continue;
                }
                const double dev_growing = t.cell*logical;
                if (t.fixed + dev_growing <= t.room) {
                    continue;
                }
                const double single_layer = staging.count(dev) ? double(staging.at(dev))*logical/n_train : 0.0;
                const double dev_fixed = std::max(0.0, t.fixed);
                if (dev_fixed + single_layer + mask > t.room) {
                    return false;
                }
                const double vram_kv_cap = std::max(0.0, t.room - dev_fixed - single_layer - mask);
                // Layers move in whole-layer units, so reserve up to one layer for rounding remainder.
                const double kept_in_vram = vram_kv_cap > single_layer ? vram_kv_cap - single_layer : 0.0;
                host_overflow += std::max(0.0, dev_growing - kept_in_vram);
                any_spilled = true;
            }
            const double host_fixed = std::max(0.0, eff_host.fixed);
            const double host_needed = host_fixed + eff_host.cell*logical + host_overflow + (any_spilled ? mask : 0.0);
            return host_needed <= eff_host.room;
        };

        // Layer-wise spill to SSD: keep as many layers as fit in VRAM and host RAM, backing only the
        // remaining overflow layers with kv.spill_directory while leaving room for single-layer staging
        // and decode's mask row on every device that spills.
        const auto ssd_spill_fits = [&](uint32_t logical) {
            if (spill_directory.empty()) {
                return false;
            }
            const double mask = double(logical)*sizeof(float);
            double host_scratch = std::max(0.0, host.fixed) + mask;
            for (const auto & [dev, bytes] : staging) {
                const double layer = double(bytes)*logical/n_train;
                const double dev_fixed = devices.count(dev) ? std::max(0.0, devices.at(dev).fixed) : 0.0;
                if (dev_fixed + layer + mask > device_room(dev)) { return false; }
                if (ssd::gpu::shares_host_memory(dev)) { host_scratch += layer + mask; }
            }
            const double backing = std::max(0.0,
                    small_bytes + (large_bytes - small_bytes)*(double(logical) - double(step))/double(n_train - step));
            return host_scratch <= host_ssd_room && backing <= double(disk.available);
        };

        const uint32_t target = std::min(cparams.n_ctx, fit_requested && backend_limit < cparams.n_ctx_seq ? fit_limit : n_train);
        uint32_t logical = target > step ? target : n;
        while (logical > n && !q8_resident_fits(logical) && !host_spill_fits(logical) && !ssd_spill_fits(logical)) {
            logical = logical > step ? logical - step : 0;
        }
        // Always arm a spill budget on discrete GPUs (or when kv.spill_directory is set, or dynamic Q8_0 is
        // eligible) even when pre-reserve `fit_context` believes `n` fits in VRAM: post-reserve compute/dense-ring
        // overhead or concurrent GPU allocations can narrow the live margin, and reactive/budgeted compression/spill
        // prevents OOM with zero overhead when all layers stay resident in F16.
        if (logical > n || can_host_spill || !spill_directory.empty() || has_dynamic_q8) {
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->spill_directory = spill_directory;
            budget->host_spill      = can_host_spill;
            budget->host_buft       = can_host_spill ? host_buft : nullptr;
            budget->dynamic_q8      = has_dynamic_q8;
            budget->resident_cells  = logical > n ? n : 0;
            const double host_fixed = std::max(0.0, host.fixed);
            budget->host_limit      = host.room > host_fixed ? size_t(host.room - host_fixed) : 0;
            for (const auto & [dev, t] : devices) {
                const double dev_fixed = std::max(0.0, t.fixed);
                budget->device_limit[dev] = std::isfinite(t.room)
                    ? (t.room > dev_fixed ? size_t(t.room - dev_fixed) : 0)
                    : SIZE_MAX;
                budget->device_shared[dev] = ssd::gpu::shares_host_memory(dev);
            }
            for (const auto & [dev, bytes] : staging) {
                budget->stage_row_bytes[dev] = (bytes + n_train - 1) / n_train;
            }
            spill_budget = std::move(budget);
            if (logical > n) {
                const char * kind = q8_resident_fits(logical)
                    ? "dynamic Q8_0"
                    : (spill_directory.empty()
                        ? (has_dynamic_q8 ? "dynamic Q8_0 + host-RAM" : "host-RAM")
                        : (can_host_spill
                            ? (has_dynamic_q8 ? "dynamic Q8_0 + host-RAM + SSD" : "host-RAM + SSD")
                            : (has_dynamic_q8 ? "dynamic Q8_0 + SSD" : "SSD")));
                LLAMA_LOG_INFO("%s: %u logical cells, %u resident cells before layer-wise %s KV tiering\n",
                        __func__, logical, n, kind);
                return logical;
            }
        }
    }
    return n;
}

void llama_context::update_kv_q8_limits(bool log_quota) {
    if (!kv_spill_budget) {
        return;
    }
    kv_spill_budget->device_q8_limit.clear();
    kv_spill_budget->host_q8_limit = SIZE_MAX;
    if (!kv_spill_budget->dynamic_q8) {
        return;
    }

    std::map<ggml_backend_dev_t, size_t> routed_dev_bytes;
    size_t routed_total_bytes = 0;
    if (cpu_sink_enabled && cpu_sink_runtime) {
        const bool arch_ungated =
            llama_ssd::describe_experts(model.arch, model.hparams, -1).activation == llama_ssd::expert_activation::relu_sqr;
        const auto model_routed_n_phys = [](const llama_model & m) noexcept -> uint32_t {
            if (m.arch == LLM_ARCH_INKLING2_LOOP && m.inkling2_n_phys > 0) {
                return std::min(uint32_t(m.inkling2_n_phys), m.hparams.n_layer_all());
            }
            if (m.arch == LLM_ARCH_METIS16 && m.metis_n_layer_phys > 0) {
                return std::min(m.metis_n_layer_phys, m.hparams.n_layer_all());
            }
            return m.hparams.n_layer_all();
        };
        const uint32_t n_routed_phys = model_routed_n_phys(model);
        for (uint32_t il = 0; il < n_routed_phys; ++il) {
            const auto & layer = model.layers[il];
            const bool merged_gate_up = !arch_ungated && layer.ffn_gate_up_exps &&
                !layer.ffn_up_exps && !layer.ffn_gate_exps && layer.ffn_down_exps;
            const bool separate = !layer.ffn_gate_up_exps && layer.ffn_up_exps &&
                (layer.ffn_gate_exps || arch_ungated) && layer.ffn_down_exps;
            if (merged_gate_up || separate) {
                const size_t bytes =
                    (merged_gate_up ? ggml_nbytes(layer.ffn_gate_up_exps)
                        : ggml_nbytes(layer.ffn_up_exps) + (layer.ffn_gate_exps ? ggml_nbytes(layer.ffn_gate_exps) : 0)) +
                    ggml_nbytes(layer.ffn_down_exps);
                routed_total_bytes += bytes;
                if (ggml_backend_dev_t dev = model.dev_layer(il)) {
                    routed_dev_bytes[dev] += bytes;
                }
            }
        }
    }

    const auto * vb = ssd_runtime ? ssd_runtime->settings.vram_budget() : nullptr;
    const uint64_t vram_cap = !vb ? 0 : (vb->automatic ? UINT64_MAX : vb->bytes);
    const bool has_vram_tier = cpu_sink_runtime && cpu_sink_runtime->uses_gpu_residency_tier();
    const llama_expert_homes * ehomes = model.expert_homes();
    const llama_dense_homes  * dhomes = model.dense_homes();

    for (const auto & [dev, hard] : kv_spill_budget->device_limit) {
        if (hard == SIZE_MAX) {
            continue;
        }
        const bool shared = kv_spill_budget->device_shared.count(dev) && kv_spill_budget->device_shared.at(dev);
        size_t demand = 0;
        size_t held   = 0;
        if (dhomes && !dhomes->empty() && dhomes->device() == dev) {
            demand += dhomes->held_bytes() + dhomes->streamed_bytes();
            held   += dhomes->held_bytes();
        }
        if (cpu_sink_enabled && cpu_sink_runtime) {
            held += ehomes ? ehomes->held_bytes_on(dev) : 0;
            if (shared) {
                // On unified memory, both homed expert layers and the CPU-sink RAM cache share this pool.
                demand += routed_total_bytes;
            } else if (vram_cap > 0 && (has_vram_tier || (ehomes && ehomes->has_eligible()))) {
                const size_t e_raw = routed_dev_bytes.count(dev) ? routed_dev_bytes.at(dev) : 0;
                const size_t e_cap = size_t(std::min<uint64_t>(vram_cap, SIZE_MAX));
                demand += std::min(e_raw, e_cap);
            }
        }
        const size_t soft = llama_kv_soft_q8_limit(hard, demand, held);
        if (soft < hard) {
            kv_spill_budget->device_q8_limit[dev] = soft;
            if (log_quota) {
                LLAMA_LOG_INFO("[ssd_kv_quota] dev=%s soft_q8_mib=%.1f hard_mib=%.1f elastic_demand_mib=%.1f elastic_held_mib=%.1f\n",
                        ggml_backend_dev_name(dev), soft / 1048576.0, hard / 1048576.0,
                        demand / 1048576.0, held / 1048576.0);
            }
        }
    }

    if (kv_spill_budget->host_limit != SIZE_MAX) {
        size_t host_demand = 0;
        size_t host_held   = 0;
        if (dhomes && !dhomes->empty()) {
            host_demand += dhomes->streamed_bytes();
            host_held   += dhomes->pinned_bytes();
        }
        if (cpu_sink_enabled && cpu_sink_runtime) {
            const size_t e_held_all     = ehomes ? ehomes->held_bytes() : 0;
            const size_t e_held_unified = ehomes ? ehomes->held_unified_bytes() : 0;
            const size_t e_held_disc    = e_held_all > e_held_unified ? e_held_all - e_held_unified : 0;
            host_demand += routed_total_bytes > e_held_disc ? routed_total_bytes - e_held_disc : 0;
            host_held   += e_held_unified;
        }
        const size_t soft = llama_kv_soft_q8_limit(kv_spill_budget->host_limit, host_demand, host_held);
        if (soft < kv_spill_budget->host_limit) {
            kv_spill_budget->host_q8_limit = soft;
            if (log_quota) {
                LLAMA_LOG_INFO("[ssd_kv_quota] host soft_q8_mib=%.1f hard_mib=%.1f elastic_demand_mib=%.1f elastic_held_mib=%.1f\n",
                        soft / 1048576.0, kv_spill_budget->host_limit / 1048576.0,
                        host_demand / 1048576.0, host_held / 1048576.0);
            }
        }
    }
}

void llama_context::hold_dense_layers() {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || homes->empty() || !homes->next_bytes() || !ssd_runtime || !ssd_runtime->services.gpu_transport) {
        return;
    }
    // what the GPU keeps free beside them: the settings' reserve, the ring the streamed matrices land in, the
    // backend's work memory for a product of the largest matrix (a copy of it at 16 bits where it runs through BLAS),
    // and any pending compute/KV-staging headroom when spilled KV layers will be staged on this GPU;
    // the ring now is part of what is free for them
    size_t kv_keep = 0;
    if (kv_spilled_layers > 0 && kv_spill_budget) {
        const auto it = kv_spill_budget->stage_row_bytes.find(homes->device());
        if (it != kv_spill_budget->stage_row_bytes.end() && kv_spill_budget->active_cells > 0) {
            kv_keep += it->second * kv_spill_budget->active_cells + sizeof(float) * kv_spill_budget->active_cells;
        }
    }
    if (sched_need_reserve) {
        const auto it = kv_base_compute_bytes.find(homes->device());
        if (it != kv_base_compute_bytes.end()) {
            kv_keep += it->second;
        }
    }
    const size_t keep = ssd_runtime->services.gpu_reserve_bytes +
        ssd::stream::runtime::ring_bytes_for(homes->largest()) + homes->largest_f16() + kv_keep;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(homes->device(), &free, &total);
    free += ssd_runtime->stream.ring_bytes();
    if (free < keep || free - keep < homes->next_bytes()) {
        return;
    }
    if (sched) { ggml_backend_sched_synchronize(sched.get()); }
    // the ring was cut for every matrix streamed: a new one for those that still stream
    ssd_runtime->stream.release_ring();
    ggml_backend_dev_memory(homes->device(), &free, &total);
    const size_t pinned_before = homes->pinned_bytes();
    const size_t held = homes->hold(free > keep ? free - keep : 0);
    if (homes->pinned_bytes() != pinned_before && ssd_runtime->host) {
        (void) ssd_runtime->host->note_known_memory_change(); // the held layers' pinned copies went
    }
    pin_dense_layers();
    if (held > 0) {
        update_kv_q8_limits(false);
    }
    LLAMA_LOG_INFO("%s: %s holds %.2f GiB of the layers' matrices, %.2f GiB stream (%.2f GiB of them pinned; "
            "%.2f GiB free, %.2f GiB kept)\n", __func__, ggml_backend_dev_name(homes->device()),
            homes->held_bytes() / 1073741824.0, homes->streamed_bytes() / 1073741824.0,
            homes->pinned_bytes() / 1073741824.0, free / 1073741824.0, keep / 1073741824.0);
    // the graph reserved before read the matrices in host memory and placed their copies in the ring just freed
    if (gf_res_prev) { gf_res_prev->reset(); }
    clear_gf_cache();
    clear_decode_gpu_nodes();
    sched_need_reserve = true;
    sched_reserve();
}

bool llama_context::give_dense_layers(size_t bytes) {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || homes->held_bytes() == 0 || !ssd_runtime) {
        return false;
    }
    // the work queued reads the layers given back; the ring takes its full size once a layer streams
    if (sched) { ggml_backend_sched_synchronize(sched.get()); }
    const uint64_t ring = ssd::stream::runtime::ring_bytes_for(homes->largest());
    const uint64_t ring_now = ssd_runtime->stream.ring_bytes();
    const size_t ring_delta = size_t(ring > ring_now ? ring - ring_now : 0);
    const size_t want = bytes > SIZE_MAX - ring_delta ? SIZE_MAX : bytes + ring_delta;
    const size_t given = homes->give_back(want);
    if (!given) {
        return false;
    }
    pin_dense_layers();
    update_kv_q8_limits(false);
    LLAMA_LOG_INFO("%s: %s gave back %.2f GiB of the layers' matrices for %.2f MiB: %.2f GiB held, %.2f GiB stream "
            "(%.2f GiB of them pinned)\n", __func__, ggml_backend_dev_name(homes->device()), given / 1073741824.0,
            bytes / 1048576.0, homes->held_bytes() / 1073741824.0, homes->streamed_bytes() / 1073741824.0,
            homes->pinned_bytes() / 1073741824.0);
    // the graphs split before read the given-back matrices in the device
    if (gf_res_prev) { gf_res_prev->reset(); }
    clear_gf_cache();
    clear_decode_gpu_nodes();
    sched_need_reserve = true;
    return true;
}

void llama_context::pin_dense_layers() {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || !ssd_runtime || !ssd_runtime->host || !ssd_runtime->services.gpu_transport) {
        return;
    }
    size_t pinned = 0;
    // a pinned copy grows as a cache does (a layer without one streams from the drive): within the host budget less
    // its headroom, the expert caches giving room for it
    for (size_t bytes = homes->next_pin_bytes(); bytes; bytes = homes->next_pin_bytes()) {
        auto ticket = ssd_runtime->host->take(bytes, 0, ssd::host::requester::ram_cache);
        if (!ticket) {
            break;
        }
        if (!homes->pin_next()) {
            ticket.value.cancel();
            break;
        }
        ticket.value.commit();
        pinned += bytes;
    }
    // the graphs split before stream the matrices from where they were
    if (pinned) {
        if (gf_res_prev) {
            gf_res_prev->reset();
        }
        clear_gf_cache();
    }
}

uint64_t llama_context::expert_homes_generation() const {
    const llama_expert_homes * homes = model.expert_homes();
    return homes ? homes->generation() : 0;
}

void llama_context::sync_cpu_sink_layer_priority() {
    const llama_expert_homes * homes = model.expert_homes();
    if (!homes || !cpu_sink_runtime) {
        return;
    }
    std::vector<int32_t> homed;
    std::vector<int32_t> preferred;
    preferred.reserve(model.hparams.n_layer_all());
    homed.reserve(homes->held_layers());
    for (uint32_t il = 0; il < model.hparams.n_layer_all(); ++il) {
        if (!homes->is_held(int(il))) {
            preferred.push_back(int32_t(il));
        } else {
            homed.push_back(int32_t(il));
        }
    }
    for (int32_t il : homed) {
        preferred.push_back(il);
    }
    cpu_sink_runtime->set_layer_priority(preferred);
    cpu_sink_runtime->set_homed_layers(homed);
}

void llama_context::hold_expert_layers(bool reserve_after) {
    // Preserve the pre-reserve_tier plain-target fit snapshot so subsequent hold_expert_layers()
    // calls (e.g. after vram-tier allocates discrete VRAM) do not overwrite it with post-tier free VRAM.
    const bool refresh_plain_fit = !vram_tier_reserved;
    if (refresh_plain_fit) {
        expert_homes_plain_target_fits = false;
    }
    llama_expert_homes * homes = model.expert_homes();
    if (!homes || !homes->has_eligible() || !cpu_sink_enabled || !cpu_sink_runtime || !ssd_runtime) {
        return;
    }
    const auto * vb = ssd_runtime->settings.vram_budget();
    const uint64_t budget_cap = !vb ? 0 : (vb->automatic ? UINT64_MAX : vb->bytes);
    if (budget_cap == 0) {
        expert_homes_plain_target_fits = false;
        if (homes->held_layers() > 0 && give_expert_layers(nullptr, SIZE_MAX)) {
            sync_cpu_sink_layer_priority();
        }
        return;
    }
    if (!homes->next_bytes()) {
        const int n_target = int(model.hparams.n_layer);
        if (homes->held_layers_before(n_target) >= homes->total_layers_before(n_target)) {
            expert_homes_plain_target_fits = false;
        }
        return;
    }

    const bool has_residency_tier = cpu_sink_runtime->uses_gpu_residency_tier();
    const bool tier_capable = has_residency_tier ||
        (ssd_runtime->probe_mode && vb && vb->tier_bytes(true) > 0 && cpu_sink_runtime->has_gpu_residency_provider());

    std::map<ggml_backend_dev_t, size_t> dev_avail;
    std::map<ggml_backend_dev_t, size_t> dev_avail_full_fit;
    std::map<ggml_backend_dev_t, size_t> dev_tier_budget;
    std::map<ggml_backend_dev_t, size_t> dev_free;
    std::map<ggml_backend_dev_t, size_t> dev_keep_full_fit;
    std::map<const ssd::runtime_services *, size_t> discrete_svc_refs;
    bool any_unified = false;
    for (ggml_backend_dev_t dev : homes->devices()) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && free > total) {
            free = 0;
        }
        const bool shared = ssd::gpu::shares_host_memory(dev);
        any_unified = any_unified || shared;
        if (!shared) {
            ++discrete_svc_refs[&ssd_runtime->services_for(dev)];
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name_c = reg ? ggml_backend_reg_name(reg) : nullptr;
        const std::string_view reg_name = reg_name_c ? std::string_view(reg_name_c) : std::string_view{};
        const size_t driver_margin_bytes = size_t(ssd::place::discrete_driver_margin_bytes(reg_name));

        size_t kv_keep = 0;
        if (kv_spilled_layers > 0 && kv_spill_budget) {
            const auto it = kv_spill_budget->stage_row_bytes.find(dev);
            if (it != kv_spill_budget->stage_row_bytes.end() && kv_spill_budget->active_cells > 0) {
                kv_keep += it->second * kv_spill_budget->active_cells + sizeof(float) * kv_spill_budget->active_cells;
            }
        }
        if (sched_need_reserve) {
            const auto it = kv_base_compute_bytes.find(dev);
            if (it != kv_base_compute_bytes.end()) {
                kv_keep += it->second;
            }
        }
        // On unified-memory GPUs, the host ledger already enforces a 512 MiB floor; keep only a
        // modest 128 MiB GPU working-set guard here instead of double-deducting 512 MiB.
        // On tiny tier-capable discrete GPUs, keep at least the backend's driver margin so vram-tier
        // never lacks headroom to initialize after partial homing. Partial-fit retains the 512 MiB
        // safety cap, while full-fit admission uses backend-aware elastic_full_fit_safety_bytes().
        const size_t safety_cap = shared ? (128ULL << 20) : (512ULL << 20);
        size_t safety = total > 0 ? std::min<size_t>(safety_cap, total / 16) : safety_cap;
        if (!shared && tier_capable && total > 0) {
            safety = std::max<size_t>(safety, std::min<size_t>(driver_margin_bytes, total));
        }
        const size_t keep = ssd_runtime->services.gpu_reserve_bytes + safety + kv_keep;
        const size_t full_fit_safety = size_t(
            ssd::place::elastic_full_fit_safety_bytes(shared, tier_capable, reg_name, uint64_t(total)));
        const size_t keep_full_fit = ssd_runtime->services.gpu_reserve_bytes + full_fit_safety + kv_keep;
        dev_free[dev] = free;
        dev_keep_full_fit[dev] = keep_full_fit;
        dev_avail[dev] = (shared && total == 0)
            ? SIZE_MAX
            : (free > keep ? free - keep : 0);
        dev_avail_full_fit[dev] = (shared && total == 0)
            ? SIZE_MAX
            : (free > keep_full_fit ? free - keep_full_fit : 0);
        const size_t tier_keep = ssd_runtime->services.gpu_reserve_bytes +
            std::min<size_t>(safety, driver_margin_bytes) + kv_keep;
        dev_tier_budget[dev] = (shared && total == 0)
            ? SIZE_MAX
            : (free > tier_keep ? free - tier_keep : 0);
    }

    uint64_t host_avail = UINT64_MAX;
    uint64_t reclaimable_cache = 0;
    uint64_t reclaimable_tier = 0;
    if (any_unified && ssd_runtime->host) {
        const auto measured = ssd_runtime->host->measure(0, /*full_boost=*/true);
        host_avail = measured ? measured.value.surplus() : 0;
        reclaimable_cache = cpu_sink_runtime->cache_committed_bytes();
        const auto state = ssd_runtime->host->state();
        if (state) {
            const uint64_t homes_held = homes->held_unified_bytes();
            reclaimable_tier = state.value.device_held > homes_held ? state.value.device_held - homes_held : 0;
        }
    }
    const auto sat_add = [](uint64_t a, uint64_t b) {
        return a > UINT64_MAX - b ? UINT64_MAX : a + b;
    };
    const uint64_t host_avail_full_fit = sat_add(host_avail, sat_add(reclaimable_cache, reclaimable_tier));

    const size_t already_held = homes->held_bytes();
    const size_t budget_remaining = budget_cap > already_held
        ? size_t(std::min<uint64_t>(budget_cap - already_held, SIZE_MAX))
        : 0;
    if (budget_remaining < homes->next_bytes()) {
        return;
    }

    // Unified admission policy:
    // 1. Full-fit (all GPU backends): if every routed layer is GPU-eligible and all remaining
    //    layers fit within GPU and host budgets (including reclaimable CPU-sink caches that
    //    become unused once all layers are homed), hold every layer on the GPU (0 CPU-sink splits).
    // 2. Partial-fit:
    //    - Discrete without a per-expert VRAM tier: fill free VRAM greedily with prefix layers
    //      outside decode-probe (in decode-probe, hold only when every trunk layer fits and only
    //      draft/MTP layers remain unheld so probe timing never double-counts split trunk layers).
    //    - Discrete with a per-expert VRAM tier (CUDA/ROCm/Vulkan): apply continuous residual
    //      coverage-preserving prefix homing (>= 70% VRAM coverage of the unheld tail per active
    //      device against tier VRAM budget), plus the MTP-only tail rule (admit full trunk when
    //      every remaining unheld layer is a draft/NextN layer covered >= 70% by host RAM or tier
    //      VRAM). In decode-probe, allow only full-trunk holds (only draft tail unheld).
    //    - Unified memory (outside decode-probe): apply uma_homing_prefix (>= 70% host coverage),
    //      including reclaimable VRAM tier bytes in b_host when uses_gpu_residency_tier() is true.
    // 3. Otherwise (deeply SSD-spilled regimes below 70% coverage): hold 0 new layers and leave
    //    VRAM/RAM to the heat-ranked per-expert caches.
    const size_t unheld_total = homes->total_bytes() - already_held;
    const size_t unheld_unified = homes->unheld_unified_bytes();
    std::vector<const ssd::runtime_services *> discrete_release_targets;
    bool all_fit_on_devs = homes->eligible_layers() == homes->total_layers() &&
        unheld_total <= budget_remaining &&
        unheld_unified <= host_avail_full_fit;
    if (all_fit_on_devs) {
        for (ggml_backend_dev_t dev : homes->devices()) {
            const bool shared = ssd::gpu::shares_host_memory(dev);
            uint64_t bonus64 = 0;
            const ssd::runtime_services * svc = nullptr;
            if (shared) {
                bonus64 = reclaimable_tier;
            } else {
                svc = &ssd_runtime->services_for(dev);
                const auto it_ref = discrete_svc_refs.find(svc);
                if (it_ref != discrete_svc_refs.end() && it_ref->second == 1) {
                    bonus64 = cpu_sink_runtime->tier_device_bytes_for(svc);
                }
            }
            const size_t tier_bonus = size_t(std::min<uint64_t>(bonus64, SIZE_MAX));
            const size_t base_avail = dev_avail_full_fit[dev];
            const size_t effective_dev = base_avail > SIZE_MAX - tier_bonus
                ? SIZE_MAX
                : base_avail + tier_bonus;
            const size_t unheld_dev = homes->unheld_bytes_on(dev);
            if (unheld_dev > effective_dev) {
                all_fit_on_devs = false;
                discrete_release_targets.clear();
                break;
            }
            if (!shared && tier_bonus > 0 && unheld_dev > base_avail) {
                discrete_release_targets.push_back(svc);
            }
        }
    }

    size_t target_held = homes->held_layers();
    size_t planned_unified = 0;
    bool uma_reclaim_cache = false;
    if (all_fit_on_devs) {
        target_held = homes->eligible_layers();
        planned_unified = unheld_unified;
        uma_reclaim_cache = any_unified && planned_unified > host_avail;
    } else if (!any_unified) {
        const size_t held = homes->held_layers();
        const size_t eligible = homes->eligible_layers();
        if (!tier_capable) {
            const size_t max_fit = homes->plan_hold(dev_avail, budget_remaining, eligible, nullptr);
            if (max_fit > held) {
                bool allow = !ssd_runtime->probe_mode;
                if (!allow && eligible == homes->total_layers()) {
                    allow = true;
                    for (size_t i = max_fit; i < eligible; ++i) {
                        if (homes->order_layer_id(i) < int(model.hparams.n_layer)) {
                            allow = false;
                            break;
                        }
                    }
                }
                if (allow) {
                    target_held = homes->plan_hold(dev_avail, budget_remaining, max_fit, &planned_unified);
                }
            }
        } else {
            const size_t max_fit = homes->plan_hold(dev_avail, budget_remaining, eligible, nullptr);
            if (max_fit > held) {
                const auto devs = homes->devices();
                std::map<ggml_backend_dev_t, size_t> dev_index;
                std::vector<uint64_t> avail_vec;
                std::vector<uint64_t> tier_vec;
                avail_vec.reserve(devs.size());
                tier_vec.reserve(devs.size());
                for (size_t d = 0; d < devs.size(); ++d) {
                    dev_index[devs[d]] = d;
                    avail_vec.push_back(uint64_t(dev_avail[devs[d]]));
                    tier_vec.push_back(uint64_t(dev_tier_budget[devs[d]]));
                }
                std::vector<ssd::place::discrete_homing_layer> unheld_layers;
                unheld_layers.reserve(eligible - held);
                for (size_t i = held; i < eligible; ++i) {
                    const int il = homes->order_layer_id(i);
                    const ggml_backend_dev_t d = homes->order_layer_dev(i);
                    const auto it = dev_index.find(d);
                    if (it == dev_index.end()) {
                        unheld_layers.clear();
                        break;
                    }
                    unheld_layers.push_back({
                        uint64_t(homes->order_layer_bytes(i)),
                        it->second,
                        il >= int(model.hparams.n_layer),
                    });
                }
                if (!unheld_layers.empty()) {
                    uint64_t draft_host_budget = 0;
                    if (ssd_runtime->host) {
                        const auto measured = ssd_runtime->host->measure(0, /*full_boost=*/true);
                        const uint64_t surplus = measured ? measured.value.surplus() : 0;
                        draft_host_budget = sat_add(surplus, cpu_sink_runtime->cache_committed_bytes());
                    }
                    const uint64_t ineligible_unheld = homes->total_layers() > eligible
                        ? uint64_t(homes->total_layers() - eligible) * uint64_t(homes->largest_layer_bytes())
                        : 0;
                    const uint64_t n_exp = std::max<uint64_t>(1, uint64_t(model.hparams.n_expert));
                    const uint64_t est_expert_bytes = homes->largest_layer_bytes() > 0
                        ? ((uint64_t(homes->largest_layer_bytes()) + n_exp - 1) / n_exp) + (3ULL * 4096ULL)
                        : 0;
                    const auto plan = ssd::place::discrete_tier_homing_prefix(
                        unheld_layers,
                        avail_vec,
                        tier_vec,
                        uint64_t(budget_remaining),
                        draft_host_budget,
                        0.70,
                        ineligible_unheld,
                        est_expert_bytes,
                        /*full_trunk_only=*/ssd_runtime->probe_mode);
                    if (plan.add > 0) {
                        target_held = homes->plan_hold(dev_avail, budget_remaining, held + plan.add, &planned_unified);
                        if (target_held > held) {
                            LLAMA_LOG_INFO(
                                "[ssd_expert_homes] discrete_elastic_prefix held=%zu->%zu/%zu rule=%s "
                                "planned_mib=%.1f tail_mib=%.1f tier_residual_mib=%.1f tail_coverage=%.1f%% "
                                "host_mib=%.1f probe=%d\n",
                                held, target_held, homes->total_layers(),
                                plan.mtp_tail_rule ? "mtp_tail" : "coverage",
                                plan.planned_bytes / 1048576.0, plan.tail_bytes / 1048576.0,
                                plan.tier_residual_bytes / 1048576.0,
                                plan.tail_bytes ? (100.0 * double(plan.tier_residual_bytes) / double(plan.tail_bytes)) : 100.0,
                                draft_host_budget / 1048576.0,
                                ssd_runtime->probe_mode ? 1 : 0);
                        }
                    }
                }
            }
        }
    } else if (!ssd_runtime->probe_mode) {
        const uint64_t b_host = has_residency_tier
            ? sat_add(host_avail, sat_add(reclaimable_cache, reclaimable_tier))
            : sat_add(host_avail, reclaimable_cache);
        std::map<ggml_backend_dev_t, size_t> effective_avail = dev_avail;
        for (auto & [dev, avail] : effective_avail) {
            if (ssd::gpu::shares_host_memory(dev)) {
                const size_t tier_bonus = has_residency_tier
                    ? size_t(std::min<uint64_t>(reclaimable_tier, SIZE_MAX))
                    : 0;
                const size_t dev_with_tier = avail > SIZE_MAX - tier_bonus
                    ? SIZE_MAX
                    : avail + tier_bonus;
                avail = std::min<size_t>(dev_with_tier, size_t(std::min<uint64_t>(b_host, SIZE_MAX)));
            }
        }
        const size_t held = homes->held_layers();
        const size_t eligible = homes->eligible_layers();
        const size_t max_fit = homes->plan_hold(effective_avail, budget_remaining, eligible, nullptr);
        if (max_fit > held) {
            std::vector<uint64_t> unheld_layer_bytes;
            unheld_layer_bytes.reserve(eligible - held);
            for (size_t i = held; i < eligible; ++i) {
                const bool shared_dev = ssd::gpu::shares_host_memory(homes->order_layer_dev(i));
                unheld_layer_bytes.push_back(shared_dev ? uint64_t(homes->order_layer_bytes(i)) : 0);
            }
            const uint64_t ineligible_unheld = homes->total_layers() > eligible
                ? uint64_t(homes->total_layers() - eligible) * uint64_t(homes->largest_layer_bytes())
                : 0;
            const size_t add = ssd::place::uma_homing_prefix(
                unheld_layer_bytes, b_host, max_fit - held, 0.70, ineligible_unheld);
            if (add > 0) {
                target_held = homes->plan_hold(effective_avail, budget_remaining, held + add, &planned_unified);
                uma_reclaim_cache = planned_unified > host_avail;
                const uint64_t tail_unified = unheld_unified >= planned_unified ? unheld_unified - planned_unified : 0;
                const uint64_t residual = b_host >= planned_unified ? b_host - planned_unified : 0;
                LLAMA_LOG_INFO(
                    "[ssd_expert_homes] uma_elastic_prefix held=%zu->%zu/%zu planned_mib=%.1f "
                    "tail_mib=%.1f residual_mib=%.1f tail_coverage=%.1f%% reclaim_cache=%d\n",
                    held, target_held, homes->total_layers(),
                    planned_unified / 1048576.0, tail_unified / 1048576.0, residual / 1048576.0,
                    tail_unified ? (100.0 * double(residual) / double(tail_unified)) : 100.0,
                    uma_reclaim_cache ? 1 : 0);
            }
        }
    }

    if (all_fit_on_devs) {
        expert_homes_plain_target_fits = false;
    } else if (refresh_plain_fit && !any_unified) {
        // In --ssd-decode-probe, cpu_sink_runtime zeroes vram_budget to suppress dynamic tiering,
        // so uses_gpu_residency_tier() returns false; inspect the configured launch vram.budget
        // and each device's GPU residency provider directly when probing.
        bool has_gpu_residency_tier = cpu_sink_runtime->uses_gpu_residency_tier();
        if (!has_gpu_residency_tier && ssd_runtime->probe_mode && vb->tier_bytes(true) > 0) {
            for (ggml_backend_dev_t dev : homes->devices()) {
                const auto & svc = ssd_runtime->services_for(dev);
                if (svc.gpu && svc.gpu->residency) {
                    has_gpu_residency_tier = true;
                    break;
                }
            }
        }
        const int n_target = int(model.hparams.n_layer);
        const size_t target_total = homes->total_layers_before(n_target);
        if (has_gpu_residency_tier &&
                target_total > 0 &&
                homes->held_layers_before(n_target) < target_total &&
                homes->eligible_layers_before(n_target) == target_total &&
                homes->unheld_bytes_before_on(n_target, nullptr) <= budget_remaining) {
            // Credit discrete GPU allocations owned by loaded draft layers (il >= n_layer) that
            // would be absent in a plain launch without the draft head.
            std::map<ggml_backend_dev_t, uint64_t> draft_non_routed;
            if (model.hparams.n_mtp > 0) {
                for (const auto & [name, t] : model.tensors_by_name) {
                    if (!t || t->view_src != nullptr || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    if (name.rfind("blk.", 0) != 0) {
                        continue;
                    }
                    const size_t dot = name.find('.', 4);
                    if (dot == std::string::npos || dot == 4 || dot - 4 > 6) {
                        continue;
                    }
                    uint32_t il = 0;
                    bool digits = true;
                    for (size_t k = 4; k < dot; ++k) {
                        const char c = name[k];
                        if (c < '0' || c > '9') {
                            digits = false;
                            break;
                        }
                        il = il * 10u + uint32_t(c - '0');
                    }
                    if (!digits || il < model.hparams.n_layer || homes->is_held(int(il))) {
                        continue;
                    }
                    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
                    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
                    if (dev) {
                        const uint64_t sz = uint64_t(ggml_backend_buft_get_alloc_size(buft, t));
                        draft_non_routed[dev] = sat_add(draft_non_routed[dev], sz);
                    }
                }
            }
            bool plain_fits = true;
            for (ggml_backend_dev_t dev : homes->devices()) {
                const uint64_t unheld_dev = uint64_t(homes->unheld_bytes_before_on(n_target, dev));
                if (unheld_dev == 0) {
                    continue;
                }
                const auto it_draft = draft_non_routed.find(dev);
                const uint64_t draft_dev = it_draft != draft_non_routed.end() ? it_draft->second : 0;
                const uint64_t free_plain = sat_add(uint64_t(dev_free[dev]), draft_dev);
                const uint64_t keep_dev = uint64_t(dev_keep_full_fit[dev]);
                const uint64_t avail_plain = free_plain > keep_dev ? free_plain - keep_dev : 0;
                if (unheld_dev > avail_plain) {
                    plain_fits = false;
                    break;
                }
            }
            expert_homes_plain_target_fits = plain_fits;
        }
    }

    if (target_held <= homes->held_layers()) {
        return;
    }

    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }

    if (!discrete_release_targets.empty()) {
        for (const ssd::runtime_services * target : discrete_release_targets) {
            if (!cpu_sink_runtime->release_tier(target)) {
                return;
            }
        }
        LLAMA_LOG_INFO("[ssd_expert_homes] event=discrete_full_fit_reclaim target_held=%zu/%zu\n",
            target_held, homes->total_layers());
    }

    ssd::host::allocation_ticket host_ticket;
    if (planned_unified > 0 && ssd_runtime->host) {
        const auto who = (all_fit_on_devs || uma_reclaim_cache)
            ? ssd::host::requester::homes
            : ssd::host::requester::gpu_tier;
        auto granted = ssd_runtime->host->take(0, planned_unified, who,
            false, ssd::host::allocation_class::tracked);
        if (!granted) {
            return;
        }
        host_ticket = std::move(granted.value);
    }

    size_t newly_held = 0;
    try {
        newly_held = homes->hold_to(target_held);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to hold routed expert layers on GPU: %s\n", __func__, e.what());
        host_ticket.cancel();
        if (ssd_runtime->host) {
            (void) ssd_runtime->host->set_homes_device_held(homes->held_unified_bytes());
        }
        sync_cpu_sink_layer_priority();
        return;
    }

    if (ssd_runtime->host) {
        (void) ssd_runtime->host->set_homes_device_held(homes->held_unified_bytes());
    }
    if (newly_held > 0) {
        const int n_target = int(model.hparams.n_layer);
        if (homes->held_layers_before(n_target) >= homes->total_layers_before(n_target)) {
            expert_homes_plain_target_fits = false;
        }
        host_ticket.commit();
        expert_homes_bound = true;
        host_note_memory_change();
        sync_cpu_sink_layer_priority();
        update_kv_q8_limits(false);
        if (gf_res_prev) {
            gf_res_prev->reset();
        }
        clear_gf_cache();
        clear_decode_gpu_nodes();
        sched_need_reserve = true;
        if (reserve_after) {
            sched_reserve();
        }
    } else {
        host_ticket.cancel();
    }
}

bool llama_context::give_expert_layers(ggml_backend_dev_t dev, size_t bytes, bool unified_only) {
    llama_expert_homes * homes = model.expert_homes();
    if (!homes || homes->held_bytes() == 0 || !ssd_runtime) {
        return false;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const size_t given = homes->give_back(dev, bytes, unified_only);
    if (!given) {
        return false;
    }
    if (ssd_runtime->host) {
        (void) ssd_runtime->host->set_homes_device_held(homes->held_unified_bytes());
        host_note_memory_change();
    }
    update_kv_q8_limits(false);
    // Do not call sync_cpu_sink_layer_priority() here: give_expert_layers() may be invoked from
    // the host arbiter's homes_reclaimer while cpu_sink_runtime->mutex is already held by take_room().
    // Layer priority is synchronized outside that lock right before sink initialization.
    clear_gf_cache();
    clear_decode_gpu_nodes();
    sched_need_reserve = true;
    return true;
}

bool llama_context::reclaim_device_homes(size_t bytes) {
    const size_t want = bytes > 0 ? bytes : 1;
    if (shrink_idle_compute_buffers()) {
        return true;
    }
    if (cpu_sink_runtime) {
        const uint64_t before = cpu_sink_runtime->tier_device_bytes_for(nullptr);
        if (before > 0) {
            if (sched) {
                ggml_backend_sched_synchronize(sched.get());
            }
            (void) cpu_sink_runtime->release_tier();
            const uint64_t after = cpu_sink_runtime->tier_device_bytes_for(nullptr);
            if (after < before) {
                host_note_memory_change();
                update_kv_q8_limits(false);
                LLAMA_LOG_INFO("[ssd_vram_tier] event=external_oom_reclaim freed_mib=%.1f\n",
                    (before - after) / 1048576.0);
                return true;
            }
        }
    }
    if (give_expert_layers(nullptr, want)) {
        sync_cpu_sink_layer_priority();
        return true;
    }
    if (give_dense_layers(want)) {
        return true;
    }
    return false;
}

bool llama_context::prefill_refit_protects_homes(bool prefill, uint32_t pass_tokens) const {
    const llama_expert_homes * homes = model.expert_homes();
    const size_t held_bytes = homes ? homes->held_bytes() : 0;
    const uint32_t tokens = pass_tokens > 0 ? std::min(cparams.n_ubatch, pass_tokens) : cparams.n_ubatch;
    return llama_prefill_refit_protects_homes(
        prefill,
        cpu_prefill_actual_shape_active,
        cpu_prefill_reserve_pending,
        cparams.causal_attn,
        tokens,
        held_bytes);
}

uint32_t llama_context::memory_n_pos() const {
    if (!memory) {
        return 0;
    }
    llama_pos pos_max = -1;
    for (llama_seq_id s = 0; s < (llama_seq_id) cparams.n_seq_max; ++s) {
        pos_max = std::max(pos_max, memory->seq_pos_max(s));
    }
    return (uint32_t) (pos_max + 1);
}

uint32_t llama_context::reserve_horizon_bucket(uint32_t n_pos) const {
    if (!reserve_horizon_enabled) {
        return 0;
    }
    uint64_t horizon = std::max<uint32_t>(1, reserve_horizon_min);
    while (horizon < n_pos && horizon < cparams.n_ctx) {
        horizon *= 2;
    }
    return horizon >= cparams.n_ctx ? 0 : (uint32_t) horizon;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve       = false;
    sampler_reserve_deferred = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = ssd_cpu_sink_reserve_tokens(cparams,
        cpu_sink_enabled && cpu_sink_decode_active,
        std::max(cpu_sink_decode_rows, cpu_sink_warm_reserve_ubatch));
    if (n_tokens < std::min(cparams.n_ctx, cparams.n_ubatch)) {
        LLAMA_LOG_INFO("[ssd_cpu_sink_decode_reserve] tokens=%u configured_ubatch=%u\n",
            n_tokens, cparams.n_ubatch);
    }

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    make_scheduler(max_nodes);

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory_init_reserve();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
        memory_generation_reserved = memory->get_generation();
        if (reserve_horizon_enabled) {
            LLAMA_LOG_INFO("[reserve_horizon] n_ctx_reserve=%u n_ctx=%u n_tokens=%u\n",
                sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx, cparams.n_ctx, n_tokens);
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // resolve automatic Flash Attention use
    if (cparams.auto_fa) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for Flash Attention check");
        }

        const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FATTN) + 1;
        bool fa_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            ggml_backend_dev_t device_fa = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

            // TODO: instead of the tensor names, use a map to keep track of which (FA) tensors belong to which layer
            GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FATTN "-", prefix_len) == 0);
            const int il = std::stoi(n->name + prefix_len);
            ggml_backend_dev_t device_kv = model.dev_layer(il);
            if (device_fa != device_kv) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the Flash Attention tensor "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_fa));
                // FIXME: fa_device_mismatch logic is wrong for --no-kv-offload, but this is broken anyways
                fa_device_mismatch = true;
                break;
            }
        }

        if (fa_device_mismatch) {
            cparams.flash_attn = false;
            LLAMA_LOG_WARN("%s: Flash Attention was auto, set to disabled\n", __func__);
        } else {
            cparams.flash_attn = true;
            LLAMA_LOG_INFO("%s: Flash Attention was auto, set to enabled\n", __func__);
        }

        cparams.auto_fa = false;
        if (kv_spill_budget && !cparams.flash_attn) {
            kv_spill_budget->dynamic_q8 = false;
        }
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", __func__);

        if (model.arch == LLM_ARCH_DEEPSEEK41) {
            cparams.fused_gdn_ar = false;
            cparams.fused_gdn_ch = false;
        }

        if (cparams.fused_gdn_ar) {
            auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (autoregressive)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_AR) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                // a model that runs several delta-rule updates a token (NemoChonk) runs the chunked op in a one-token
                // ubatch too: the chunked check below covers those nodes
                if (n->op != GGML_OP_GATED_DELTA_NET ||
                        strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_CH "-", strlen(LLAMA_TENSOR_NAME_FGDN_CH) + 1) == 0) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_AR "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ar = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (autoregressive) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (autoregressive) enabled\n", __func__);
            }
        }

        if (cparams.fused_gdn_ch) {
            // more than one token in the batch per sequence in order to take the chunked path
            // note: n_outputs must match n_tokens for embedding models with mean/rank pooling,
            // because build_pooling creates inp_mean with shape [n_tokens, n_seqs] and multiplies
            // it with t_embd which is reduced to [n_outputs, ...] via out_ids. if n_outputs != n_tokens,
            // the ggml_mul_mat assertion fails. this matches the pp reservation below (line ~553).
            const uint32_t n_tokens_ch = 16*n_seqs;
            auto * gf = graph_reserve(n_tokens_ch, n_seqs, n_tokens_ch, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (chunked)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_CH) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_CH "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ch = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (chunked) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (chunked) enabled\n", __func__);
            }
        }

        cparams.auto_fgdn = false;
    }

    // A sampled prompt normally needs one output per sequence. Requests that
    // emit more outputs grow this reserve before building their next ubatch.
    // Pooled embeddings need all token outputs for their reduction graph.
    const uint32_t n_outputs_pp = cpu_prefill_output_sizing_enabled && !cparams.embeddings ?
        std::min(n_tokens, std::max({n_seqs, sched_reserve_n_outputs,
            cpu_sink_enabled && cpu_sink_decode_active ? cpu_sink_decode_rows : 0u})) : n_tokens;
    if (cpu_prefill_output_sizing_enabled) {
        LLAMA_LOG_INFO("[prefill_reserve_outputs] n_tokens=%u n_outputs=%u\n", n_tokens, n_outputs_pp);
    }

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    auto rebuild_sched = [&]() {
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes,
                cparams.pipeline_parallel, cparams.op_offload));
        if (ssd_runtime) { ssd_runtime->stream.attach(sched.get()); }
        if (cpu_sink_runtime && cpu_sink_runtime->uses_gpu_residency_tier()) {
            ggml_backend_sched_set_cpu_gpu_overlap(sched.get(), false);
        }
        if (kv_spill_budget && !kv_spill_budget->spill_directory.empty()) {
            if (!kv_stage_cache) {
                kv_stage_cache.reset(ggml_backend_kv_stage_cache_new());
            }
            ggml_backend_sched_set_kv_stage_cache(sched.get(), kv_stage_cache.get());
            const auto reader = llama_kv_cache::make_kv_direct_reader(kv_spill_budget.get());
            ggml_backend_sched_set_kv_direct_reader(sched.get(), &reader);
        }
        ggml_backend_sched_set_uma_input_zero_copy(sched.get(), !cparams.pipeline_parallel);
        ggml_backend_sched_set_abort_callback(sched.get(), abort_callback, abort_callback_data);
    };

    auto reserve_with_recovery = [&](uint32_t nt, uint32_t ns, uint32_t no, bool split_only, size_t * sizes) -> ggml_cgraph * {
        const bool refit_before_evict = nt > ns && !cpu_sink_decode_active &&
            prefill_refit_protects_homes(true, nt);
        auto * gf = graph_reserve(nt, ns, no, mctx.get(), split_only, sizes);
        bool trimmed_graph_caches = false;
        while (!gf && !model.hparams.no_alloc) {
            if (last_reserve_refused_cpu_fallback) {
                // Placement fallback (decode-GPU op pushed to CPU at this ubatch) cannot be cured by
                // quantizing/spilling KV or evicting weights, and recovery clears decode_gpu_nodes.
                // Let prefill_refit() shrink the ubatch instead.
                break;
            }
            if (kv_stage_cache) {
                ggml_backend_kv_stage_cache_clear(kv_stage_cache.get());
            }
            if (refit_before_evict) {
                // Prefer shrinking an oversized prompt ubatch via prefill_refit() over evicting
                // GPU-homed expert layers or spilling resident KV layers.
                break;
            }
            if (!trimmed_graph_caches) {
                trimmed_graph_caches = true;
                if (trim_backend_graph_caches() > 0) {
                    ggml_backend_sched_reset(sched.get());
                    gf = graph_reserve(nt, ns, no, mctx.get());
                    continue;
                }
            }
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                rebuild_sched();
                gf = graph_reserve(nt, ns, no, mctx.get());
                continue;
            }
            // Prefer compressing resident F16 KV layers in-place to Q8_0 (nearly halving VRAM with zero
            // PCIe spill) before evicting GPU-homed expert/dense layers or spilling KV layers off-device.
            if (memory && memory->compress_one_device_f16_layer()) {
                ggml_backend_sched_reset(sched.get());
                gf = graph_reserve(nt, ns, no, mctx.get());
                continue;
            }
            llama_expert_homes * ehomes = model.expert_homes();
            if (ehomes && ehomes->held_bytes() > 0 &&
                    give_expert_layers(nullptr, std::max<size_t>(256ULL << 20, ehomes->largest_layer_bytes()))) {
                sync_cpu_sink_layer_priority();
                ggml_backend_sched_reset(sched.get());
                gf = graph_reserve(nt, ns, no, mctx.get());
                continue;
            }
            llama_dense_homes * homes = model.dense_homes();
            if (homes && homes->held_bytes() > 0 && give_dense_layers(std::max<size_t>(256ULL << 20, homes->largest()))) {
                ggml_backend_sched_reset(sched.get());
                gf = graph_reserve(nt, ns, no, mctx.get());
                continue;
            }
            const bool prev_pp = cparams.pipeline_parallel;
            if (memory && memory->spill_one_device_layer()) {
                if (cparams.pipeline_parallel != prev_pp) {
                    rebuild_sched();
                } else {
                    ggml_backend_sched_reset(sched.get());
                }
                gf = graph_reserve(nt, ns, no, mctx.get());
                continue;
            }
            break;
        }
        return gf;
    };

    // [TAG_RESERVE_DIAG_DECAY]: inp_diag_decay scales with n_seq_tokens^2, so n_seqs == 1 is the worst-case pp reserve
    const uint32_t n_seqs_pp = model.arch == LLM_ARCH_MINIMAX_01 ? 1u : n_seqs;

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = reserve_with_recovery(n_tokens, n_seqs_pp, n_outputs_pp,
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // During prefill_refit candidate probing we only size a prompt-phase ubatch graph
    // (decode's tg graph is restored on prefill release, and decode_gpu_nodes is already known).
    // Skipping the redundant tg + second pp graph build/reserve cuts probe cost by 3x.
    const bool skip_tg_and_re_pp =
        in_prefill_refit_probe && n_tokens > n_seqs && !model.hparams.no_alloc &&
        (!cpu_sink_runtime || decode_gpu_nodes_valid);
    if (skip_tg_and_re_pp) {
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        // reserve with tg (token generation) graph to get the number of splits and nodes
        {
            auto * gf = reserve_with_recovery(n_seqs, n_seqs, n_seqs, model.hparams.no_alloc, nullptr);
            if (!gf) {
                throw std::runtime_error("failed to allocate compute tg buffers");
            }

            n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
            n_nodes_tg  = ggml_graph_n_nodes(gf);
        }

        // reserve again with pp graph to avoid ggml-alloc reallocations during inference
        {
            // TODO: not sure if the following graph would be worst case for multi-stream KV caches:
            //
            // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
            //
            auto * gf = reserve_with_recovery(n_tokens, n_seqs_pp, n_outputs_pp, model.hparams.no_alloc, nullptr);
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }
    }

    // Recovery above (compressing/spilling KV or evicting held layers) may have bumped memory's
    // generation and re-armed sched_need_reserve via synchronize; this reserve already incorporates it.
    if (memory) {
        memory_generation_reserved = memory->get_generation();
    }
    sched_need_reserve       = false;
    sampler_reserve_deferred = false;

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }
    if (cpu_prefill_output_sizing_enabled) {
        sched_reserve_n_outputs = n_outputs_pp;
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    dense_graph_cache_begin_phase(dense_gpu_prefill_phase_active ? 1 : 2);
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    const bool graph_profile = ssd_runtime && ssd_runtime->diagnostics.profile_enabled();
    const int  queued_tokens = n_queued_tokens;
    const int64_t t_sync_start_us = graph_profile ? ggml_time_us() : 0;
    ggml_backend_sched_synchronize(sched.get());
    kv_pass_in_flight.store(false, std::memory_order_release);
    // Inside an explicit multi-batch prefill phase, defer multi-token flush/evict (~1 ubatch)
    // to the next pass's off-thread kv_stream worker instead of blocking periodic synchronize()
    // calls on main-thread FlushFileBuffers/fdatasync; drained on prefill phase exit/re-entry,
    // drop_scheduler(), tier-move synchronize(), set_embeddings(), and ~llama_context().
    if (queued_tokens >= 1 && !(prefill_phase_active && queued_tokens > 1)) {
        finish_ssd_kv_pass(/*allow_defer=*/queued_tokens == 1);
    }
    if (kv_pinned_probe_armed) {
        kv_pinned_probe_armed = false;
        if (queued_tokens == 1) {
            const int64_t now_us  = ggml_time_us();
            const int64_t step_us = now_us - kv_pinned_probe_start_us;
            const auto ev = kv_pinned_tuner.record_sample(step_us, now_us);
            if (ev.override_changed) {
                kv_pinned_tuner_flip_pending = true;
            }
            if (ev.reprobe_started) {
                LLAMA_LOG_INFO("[ssd_kv_tune] event=reprobe pinned_layers=%d active_mib=%.1f cur=%s cur_med_ms=%.2f loser_med_ms=%.2f u=%.1f\n",
                    ev.pinned_layers,
                    ev.active_bytes / 1048576.0,
                    ev.base_is_cpu ? "cpu" : "gpu",
                    ev.base_med_us / 1000.0,
                    ev.alt_med_us / 1000.0,
                    ev.mw_u2 >= 0 ? ev.mw_u2 * 0.5 : -1.0);
            }
            if (ev.decided) {
                char u_buf[24] = "";
                if (ev.mw_u2 >= 0) {
                    std::snprintf(u_buf, sizeof(u_buf), " u=%.1f", ev.mw_u2 * 0.5);
                }
                LLAMA_LOG_INFO("[ssd_kv_tune] pinned_layers=%d active_mib=%.1f base=%s base_med_ms=%.2f alt=%s alt_med_ms=%.2f%s winner=%s%s%s\n",
                    ev.pinned_layers,
                    ev.active_bytes / 1048576.0,
                    ev.base_is_cpu ? "cpu" : "gpu",
                    ev.base_med_us / 1000.0,
                    ev.base_is_cpu ? "gpu" : "cpu",
                    ev.alt_med_us / 1000.0,
                    u_buf,
                    ev.winner_is_cpu ? "cpu" : "gpu",
                    ev.reprobe ? " reprobe=1" : "",
                    ev.early_abort ? " early_abort=1" : "");
            }
        }
    }
    if (graph_profile) {
        const auto published = ssd_runtime->diagnostics.graph(false,
            uint64_t(ggml_time_us() - t_sync_start_us), uint32_t(std::max(0, queued_tokens)), GGML_STATUS_SUCCESS);
        if (!published) { LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str()); }
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

bool llama_context::host_reserve(size_t bytes) {
    return !cpu_sink_runtime || cpu_sink_runtime->primary().make_room(bytes);
}

ssd::result<ssd::host::allocation_ticket> llama_context::host_take(size_t bytes) {
    if (!cpu_sink_runtime) { return {}; }
    return cpu_sink_runtime->primary().take_room(bytes);
}

void llama_context::host_note_memory_change() noexcept {
    if (ssd_runtime && ssd_runtime->host) {
        (void) ssd_runtime->host->note_known_memory_change();
    }
}

void llama_context::publish_page_cache_held(bool is_ple, uint64_t bytes) noexcept {
    if (!ssd_runtime || !ssd_runtime->host) {
        return;
    }
    std::lock_guard<std::mutex> lk(page_cache_pub_mtx);
    if (is_ple) {
        ple_page_cache_held = bytes;
    } else {
        kv_page_cache_held = bytes;
    }
    const uint64_t total = ssd::host::add(ple_page_cache_held, kv_page_cache_held);
    (void) ssd_runtime->host->set_page_cache_held(total);
}

bool llama_context::reclaim_ssd_kv_page_cache(uint64_t bytes) noexcept {
    (void) bytes;
    if (!kv_spill_budget || !kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire)) {
        return false;
    }
    constexpr int64_t k_cooldown_us = 10LL * 1000 * 1000;
    kv_page_cache_cooldown_until_us.store(ggml_time_us() + k_cooldown_us, std::memory_order_release);
    kv_page_cache_reclaim_requested.store(true, std::memory_order_release);
    // Drop clean cached pages immediately without touching kv->layers or racing active SET_ROWS;
    // any remaining dirty pages are flushed and evicted on the context thread in finish_ssd_kv_pass()
    // or before the next decode pass transitions back to strict Direct I/O.
    llama_kv_cache::evict_ssd_clean_pages_threadsafe_for_budget(kv_spill_budget.get());
    if (!kv_pass_in_flight.load(std::memory_order_acquire)) {
        publish_page_cache_held(/*is_ple=*/false, 0);
    }
    return true;
}

bool llama_context::ssd_weights_streaming_active() const noexcept {
    const llama_dense_homes * dhomes = model.dense_homes();
    if (dhomes && dhomes->streamed_bytes() > 0) {
        return true;
    }
    const llama_expert_homes * ehomes = model.expert_homes();
    const int n_target = int(model.hparams.n_layer);
    const size_t target_total = ehomes ? ehomes->total_layers_before(n_target) : 0;
    const size_t target_held  = ehomes ? ehomes->held_layers_before(n_target) : 0;
    const bool target_experts_homed = ehomes &&
        (ehomes->all_held() || (target_total > 0 && target_held >= target_total));
    if (ehomes && !ehomes->empty() && !target_experts_homed) {
        return true;
    }
    if (cpu_sink_runtime && (cpu_sink_runtime->has_active_sink() || cpu_sink_runtime->has_cache()) &&
            !target_experts_homed) {
        return true;
    }
    return false;
}

llama_ssd_kv_page_cache_decision llama_context::eval_ssd_kv_page_cache(
        uint64_t ssd_bytes, int64_t now_us, llama_ssd_kv_page_cache_input & out_in) const {
    out_in = {};
    if (!kv_spill_budget || !ssd_runtime || !ssd_runtime->host || ssd_bytes == 0) {
        return { false, ssd_bytes == 0 ? "empty" : "headroom" };
    }
    if (kv_page_cache_reclaim_requested.load(std::memory_order_acquire)) {
        return { false, "reclaim" };
    }
    const auto measured = ssd_runtime->host->measure(0, /*full_boost=*/true);
    uint64_t other_pc = 0;
    {
        std::lock_guard<std::mutex> lk(page_cache_pub_mtx);
        other_pc = ple_page_cache_held;
    }
    out_in.currently_cached  = kv_page_cache_active ||
                               kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire);
    out_in.is_discrete_host  = kv_page_cache_is_discrete;
    out_in.weights_streaming = ssd_weights_streaming_active();
    out_in.in_cooldown       = now_us < kv_page_cache_cooldown_until_us.load(std::memory_order_acquire);
    out_in.ssd_active_bytes  = ssd_bytes;
    out_in.other_page_cache  = other_pc;
    if (measured) {
        out_in.room_fits        = measured.value.fits();
        out_in.surplus_bytes    = measured.value.surplus();
        out_in.available_bytes  = measured.value.available;
        out_in.floor_bytes      = measured.value.floor;
        out_in.reclaimable_file = measured.value.reclaimable_file;
    }
    return llama_ssd_kv_eval_page_cache_policy(out_in);
}

void llama_context::apply_ssd_kv_page_cache_mode(
        bool allow, const char * reason,
        uint64_t ssd_bytes, uint64_t surplus, uint64_t avail, uint64_t floor) {
    if (!kv_spill_budget) {
        return;
    }
    const bool prev_active = kv_page_cache_active;
    const bool prev_budget = kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire);
    const bool prev_any    = prev_active || prev_budget;
    if (sched && (!allow || prev_budget != allow)) {
        ggml_backend_sched_synchronize(sched.get());
        kv_pass_in_flight.store(false, std::memory_order_release);
    }
    bool backing_changed = false;
    if (allow) {
        backing_changed = llama_kv_cache::set_ssd_page_cache_allowed_for_budget(
            kv_spill_budget.get(), /*allow=*/true, /*evict_on_disable=*/false);
        if (sched && (prev_budget != allow || backing_changed)) {
            // Drain pending/deferred tracking vectors without disk flush (mmap holds latest writes).
            (void) ggml_backend_sched_kv_finish_ssd_pass(sched.get());
        }
        kv_page_cache_active = true;
        kv_page_cache_reclaim_requested.store(false, std::memory_order_release);
        publish_page_cache_held(/*is_ple=*/false, ssd_bytes);
    } else {
        backing_changed = llama_kv_cache::set_ssd_page_cache_allowed_for_budget(
            kv_spill_budget.get(), /*allow=*/false, /*evict_on_disable=*/true);
        if (sched && (prev_budget != allow || backing_changed)) {
            (void) ggml_backend_sched_kv_finish_ssd_pass(sched.get());
        }
        kv_page_cache_active = false;
        kv_page_cache_reclaim_requested.store(false, std::memory_order_release);
        if (prev_any && ssd_bytes > 0) {
            constexpr int64_t k_cooldown_us = 10LL * 1000 * 1000;
            kv_page_cache_cooldown_until_us.store(ggml_time_us() + k_cooldown_us, std::memory_order_release);
        }
        publish_page_cache_held(/*is_ple=*/false, 0);
    }
    if (prev_budget != allow || backing_changed) {
        kv_pinned_probe_armed = false;
        (void) kv_pinned_tuner.invalidate();
        kv_pinned_tuner_flip_pending = false;
        if (gf_res_prev) { gf_res_prev->reset(); }
        clear_gf_cache();
        clear_decode_gpu_nodes();
        sched_need_reserve = true;
    }
    if (prev_active != allow || prev_budget != allow || backing_changed) {
        LLAMA_LOG_INFO("[ssd_kv_io] mode=%s reason=%s ssd_mib=%.1f surplus_mib=%.1f avail_mib=%.1f floor_mib=%.1f\n",
                allow ? "cached" : "direct",
                reason ? reason : "unknown",
                double(ssd_bytes) / (1024.0 * 1024.0),
                double(surplus)   / (1024.0 * 1024.0),
                double(avail)     / (1024.0 * 1024.0),
                double(floor)     / (1024.0 * 1024.0));
    }
}

void llama_context::update_ssd_kv_page_cache_policy(bool force) {
    if (!kv_spill_budget || kv_spill_budget->spill_directory.empty()) {
        return;
    }
    const bool reclaim_req = kv_page_cache_reclaim_requested.exchange(false, std::memory_order_acq_rel);
    const uint64_t ssd_bytes = (kv_spilled_layers > 0 && llama_kv_cache::has_ssd_backing_for_budget(kv_spill_budget.get()))
        ? uint64_t(llama_kv_cache::ssd_active_bytes_for_budget(kv_spill_budget.get()))
        : 0u;
    if (ssd_bytes == 0) {
        kv_page_cache_last_ssd_bytes = 0;
        kv_page_cache_policy_init    = false;
        if (kv_page_cache_active || kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire)) {
            apply_ssd_kv_page_cache_mode(false, "empty", 0, 0, 0, 0);
        } else {
            publish_page_cache_held(/*is_ple=*/false, 0);
        }
        return;
    }
    if (reclaim_req) {
        kv_page_cache_last_ssd_bytes = ssd_bytes;
        kv_page_cache_policy_init    = true;
        kv_page_cache_last_probe_us  = ggml_time_us();
        apply_ssd_kv_page_cache_mode(false, "reclaim", ssd_bytes, 0, 0, 0);
        return;
    }
    if (!ssd_runtime || !ssd_runtime->host) {
        return;
    }
    const int64_t now_us = ggml_time_us();
    constexpr int64_t k_probe_interval_us = 250LL * 1000;
    const bool size_changed = (ssd_bytes != kv_page_cache_last_ssd_bytes);
    if (!force && kv_page_cache_policy_init && !size_changed &&
            (now_us - kv_page_cache_last_probe_us) < k_probe_interval_us) {
        return;
    }
    kv_page_cache_last_probe_us  = now_us;
    kv_page_cache_last_ssd_bytes = ssd_bytes;
    kv_page_cache_policy_init    = true;

    llama_ssd_kv_page_cache_input in{};
    const auto dec = eval_ssd_kv_page_cache(ssd_bytes, now_us, in);
    const bool cur_budget = kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire);
    if (dec.allow != kv_page_cache_active || dec.allow != cur_budget) {
        apply_ssd_kv_page_cache_mode(
            dec.allow, dec.reason, ssd_bytes, in.surplus_bytes, in.available_bytes, in.floor_bytes);
    } else if (kv_page_cache_active && size_changed) {
        publish_page_cache_held(/*is_ple=*/false, ssd_bytes);
    }
}

void llama_context::refresh_kv_host_limit() {
    if (!kv_spill_budget || !kv_spill_budget->host_spill ||
            kv_spill_budget->host_limit == SIZE_MAX ||
            !ssd_runtime || !ssd_runtime->host) {
        return;
    }
#if defined(_WIN32)
    // On Windows WDDM, refresh host_limit across requests when every discrete GPU in the spill
    // budget resolves a driver-owned pinned host buffer type (CUDA_Host, ROCm_Host, or Vulkan_Host),
    // avoiding ExistingSysMem (VirtualAlloc + host-pointer registration) churn.
    bool has_discrete = false;
    for (const auto & [dev, shared] : kv_spill_budget->device_shared) {
        if (!dev || shared || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        has_discrete = true;
        if (llama_kv_driver_pinned_host_buft(dev) == nullptr) {
            return;
        }
    }
    if (!has_discrete) {
        return;
    }
#endif
    if (!kv_host_limit_init_set) {
        kv_host_limit_initial  = kv_spill_budget->host_limit;
        kv_host_limit_init_set = true;
    }
    const auto measured = ssd_runtime->host->measure(0, /*full_boost=*/true);
    if (!measured) {
        return;
    }
    uint64_t pc_held = 0;
    {
        std::lock_guard<std::mutex> lk(page_cache_pub_mtx);
        pc_held = ple_page_cache_held + kv_page_cache_held;
    }
    const int64_t now_us = ggml_time_us();
    llama_ssd_kv_host_limit_input in{};
    in.current_limit     = kv_spill_budget->host_limit;
    in.initial_limit     = kv_host_limit_initial;
    in.host_used         = kv_spill_budget->host_used;
    in.room_fits         = measured.value.fits();
    in.surplus_bytes     = measured.value.surplus();
    in.available_bytes   = measured.value.available;
    in.floor_bytes       = measured.value.floor;
    in.page_cache_held   = pc_held;
    in.reclaimable_file  = measured.value.reclaimable_file;
    in.is_discrete_host  = kv_page_cache_is_discrete;
    in.weights_streaming = ssd_weights_streaming_active();
    in.in_cooldown       = now_us < kv_page_cache_cooldown_until_us.load(std::memory_order_acquire);

    const size_t next_limit = llama_ssd_kv_eval_host_limit(in);
    if (next_limit != kv_spill_budget->host_limit) {
        const size_t prev_limit = kv_spill_budget->host_limit;
        kv_spill_budget->host_limit = next_limit;
        update_kv_q8_limits(/*log_quota=*/false);
#if defined(_WIN32)
        const auto nl = ssd_runtime->host->non_local_available();
        const double nl_mib = (nl && nl.value != UINT64_MAX) ? (nl.value / 1048576.0) : -1.0;
        LLAMA_LOG_INFO("[ssd_kv_host] host_limit_mib=%.1f->%.1f used_mib=%.1f surplus_mib=%.1f avail_mib=%.1f non_local_mib=%.1f\n",
                prev_limit / 1048576.0,
                next_limit / 1048576.0,
                in.host_used / 1048576.0,
                in.surplus_bytes / 1048576.0,
                in.available_bytes / 1048576.0,
                nl_mib);
#else
        LLAMA_LOG_INFO("[ssd_kv_host] host_limit_mib=%.1f->%.1f used_mib=%.1f surplus_mib=%.1f avail_mib=%.1f\n",
                prev_limit / 1048576.0,
                next_limit / 1048576.0,
                in.host_used / 1048576.0,
                in.surplus_bytes / 1048576.0,
                in.available_bytes / 1048576.0);
#endif
    }
}

void llama_context::finish_ssd_kv_pass(bool allow_defer) {
    if (kv_spilled_layers == 0 || !kv_spill_budget ||
            !llama_kv_cache::has_ssd_backing_for_budget(kv_spill_budget.get())) {
        return;
    }
    if (kv_page_cache_reclaim_requested.exchange(false, std::memory_order_acq_rel)) {
        const uint64_t ssd_bytes = uint64_t(llama_kv_cache::ssd_active_bytes_for_budget(kv_spill_budget.get()));
        apply_ssd_kv_page_cache_mode(false, "reclaim", ssd_bytes, 0, 0, 0);
        return;
    }
    if (kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire)) {
        if (sched) {
            (void) ggml_backend_sched_kv_finish_ssd_pass(sched.get());
        }
        return;
    }
    // Coalesce tiny per-token SET_ROWS dirty tail pages during 1-token decode up to a strict
    // 2 MiB host bound so Windows/Linux avoid a full FlushFileBuffers/fdatasync barrier on
    // every single generated token; prefill, sync/tier-move, and teardown flush immediately.
    constexpr size_t k_max_decode_defer_bytes = size_t(2) << 20;
    const bool fin_ok = sched && (allow_defer
        ? ggml_backend_sched_kv_finish_ssd_pass_deferred(sched.get(), k_max_decode_defer_bytes)
        : ggml_backend_sched_kv_finish_ssd_pass(sched.get()));
    if (!fin_ok) {
        llama_kv_cache::evict_ssd_pages_for_budget(kv_spill_budget.get(), /*flush_dirty=*/true);
    }
}

bool llama_context::fit_prefill_cells(uint32_t count) {
    if (sched) { synchronize(); }
    refresh_kv_host_limit();
    const uint32_t generation = memory->get_generation();
    const bool fitted = memory->fit_cells(count);
    if (memory->get_generation() != generation) {
        host_note_memory_change();
        update_ssd_kv_page_cache_policy(/*force=*/true);
        if (gf_res_prev) { gf_res_prev->reset(); }
        clear_gf_cache();
    }
    if (!fitted) {
        LLAMA_LOG_ERROR("%s: no memory for the KV cache of %u more tokens\n", __func__, count);
        return false;
    }
    // the cells past the prompt gave their memory back: the GPU holds again the layers it has room for
    hold_dense_layers();
    if (memory->get_generation() != generation || expert_homes_bound) {
        hold_expert_layers(/*reserve_after=*/!cpu_prefill_actual_shape_enabled);
    }
    if (memory->get_generation() != generation && ple_warmer) {
        ple_warmer->resume();
    }
    return true;
}

uint32_t llama_context::prefill_horizon_for(uint32_t end) const {
    if (!reserve_horizon_enabled) { return 0u; }
    if (!end) { return reserve_horizon_bucket(memory_n_pos() + reserve_horizon_min); }
    const uint64_t rounded = GGML_PAD(uint64_t(end), 256u);
    return rounded < cparams.n_ctx ? uint32_t(rounded) : 0u;
}

bool llama_context::fit_prefill_pass(uint32_t rows) {
    cpu_prefill_horizon = sched_reserve_n_ctx = prefill_horizon_for(*prefill_batch_prefix + rows);
    if (memory->cells_short(rows)) {
        drop_scheduler(/*keep_kv_stage=*/true);
    }
    if (!fit_prefill_cells(rows)) { return false; }
    memory_generation_reserved = memory->get_generation();
    return true;
}

bool llama_context::moe_prefill_phase_workspace(bool active, uint32_t requested_tokens, uint32_t prefill_tokens,
        uint32_t * batch_limit) {
    const int64_t transition_start_us = ggml_time_us();
    if (drop_expert_mmap_pages_pending) {
        drop_expert_mmap_pages_pending = false;
        model.drop_expert_mmap_pages_after_prompt();
    }
    if (prefill_phase_active && sched && kv_spilled_layers > 0 && kv_spill_budget &&
            llama_kv_cache::has_ssd_backing_for_budget(kv_spill_budget.get())) {
        ggml_backend_sched_synchronize(sched.get());
        kv_pass_in_flight.store(false, std::memory_order_release);
        finish_ssd_kv_pass(/*allow_defer=*/false);
    }
    if (!active) {
        prefill_phase_active = false;
    }
    kv_page_cache_last_probe_us = 0; // re-evaluate Tier-3 KV page-cache gate cleanly at phase transitions
    auto complete_vram_phase = [&](bool decode) {
        return !cpu_sink_runtime || !cpu_sink_runtime->primary().vram_budget || cpu_sink_runtime->phase_complete(decode);
    };
    // One line per request phase with the copies of the streamed weights: a request's start ends the
    // previous phase and begins its prefill, the prefill's end begins its decode, the request's end ends that
    {
        ggml_backend_sched_ssd_copy_stats now = {};
        ggml_backend_sched_ssd_copy_stats_get(sched.get(), &now);
        const bool decode_begins = !active && dense_stream.phase != nullptr &&
            std::strcmp(dense_stream.phase, "prefill") == 0;
        if (active || dense_stream.phase != nullptr) {
            const std::string line = dense_stream.end(now);
            if (!line.empty()) {
                LLAMA_LOG_INFO("%s\n", line.c_str());
            }
            dense_stream.phase = nullptr;
        }
        if (active || decode_begins) {
            dense_stream.begin(active ? "prefill" : "decode", now);
        }
    }
    // A prompt's graphs, its later batches' too, hold the memory pools; the decode reserve below gives back the rest.
    // From that reserve on the pools hold again: decode's steps differ in rows (a token, a draft's verification), and
    // a pool given back to a one-row step is memory the VRAM tier grows into before the next longer step needs it.
    dense_pool_hold(active);
    const auto decode_reserved = [&](bool ok) {
        if (!active) {
            dense_pool_hold(true);
            if (ssd_runtime && ssd_runtime->host) {
                (void) ssd_runtime->host->clear_prefill_pages();
            }
            if (ple_warmer) {
                ple_warmer->resume();
            }
        }
        return ok;
    };
    // This is the explicit request prefill boundary, including single-token
    // prompts. Release before every early return or prefill workspace reserve.
    if (active && cpu_sink_runtime) {
        if (sched) { synchronize(); }
        sync_cpu_sink_layer_priority();
        cpu_sink_runtime->begin_request();
        cpu_sink_cache_batch_decode = false;
    }
    // The prompt's cells come before its graph is reserved, while the expert caches can give room for both (a discrete
    // GPU's tier gives blocks back only until that reserve completes); the cells past them, which hold nothing (the
    // request starts a shorter conversation), go back to the expert caches.
    const bool fit_pass = batch_limit && cpu_prefill_actual_shape_enabled && memory && memory->get_can_grow();
    prefill_batch_prefix.reset();
    if (fit_pass) { prefill_batch_prefix = requested_tokens - prefill_tokens; }
    if (active && memory && !fit_pass && !fit_prefill_cells(prefill_tokens)) {
        return false;
    }
    if (active) {
        prefill_phase_active = true;
    }
    // Graphs reserved before were sized for the cache's old cells. A prompt's own graph is reserved from the cache as it
    // is now (actual-shape prefill), and the decode graph again as the prompt ends; otherwise decode() reserves them.
    if (active && memory && cpu_prefill_actual_shape_enabled) {
        memory_generation_reserved = memory->get_generation();
    }
    const bool graph_phase_gate_enabled = dense_gpu_phase_gate_enabled;
    const bool cpu_sink_phase_changed = cpu_sink_enabled &&
        cpu_sink_decode_active != !active;
    const bool phase_changed = cpu_sink_phase_changed || (graph_phase_gate_enabled &&
        dense_gpu_prefill_phase_active != active);
    if (graph_phase_gate_enabled) {
        dense_gpu_prefill_phase_active = active;
    }
    if (cpu_sink_enabled) {
        cpu_sink_decode_active = !active;
        if (cpu_sink_phase_changed) {
            LLAMA_LOG_INFO("[ssd_cpu_sink_phase] decode_active=%d\n", cpu_sink_decode_active ? 1 : 0);
        }
    }

    const uint32_t prefill_horizon = prefill_horizon_for(requested_tokens);
    auto admit_batch = [&](bool first) {
        if (fit_pass) {
            // Keep the request's selected ceiling for the next batch. This graph and its
            // KV only cover the rows the caller can submit before its next boundary.
            cparams.n_ubatch = std::min(cpu_prefill_selected_ubatch, *batch_limit);
            if (!fit_prefill_pass(cparams.n_ubatch)) {
                if (!prefill_refit()) { return false; }
                *batch_limit = cparams.n_ubatch;
                return true;
            }
            *batch_limit = cparams.n_ubatch;
        } else if (first) {
            cparams.n_ubatch = cpu_prefill_selected_ubatch;
            cpu_prefill_horizon = sched_reserve_n_ctx = prefill_horizon;
        } else {
            return true;
        }

        const size_t prompt_nodes = graph_max_nodes(cparams.n_ubatch);
        if (!sched || sched_max_nodes < prompt_nodes) {
            drop_scheduler(/*keep_kv_stage=*/true);
            if (cpu_sink_runtime) {
                cpu_sink_runtime->release_workspace();
                cpu_sink_runtime->release_pass();
            }
            make_scheduler(prompt_nodes);
            sched_need_reserve = false; // process_ubatch reserves the actual graph
        } else if (first) {
            synchronize();
            dense_graph_cache_end_phase();
        } else {
            return true;
        }
        dense_graph_cache_begin_phase(1);
        return true;
    };
    auto reserve_ubatch = [&](uint32_t ubatch) {
        return reserve_graph_ubatch(ubatch, active && ubatch > 1 ? prefill_horizon :
            reserve_horizon_bucket(memory_n_pos() + 1));
    };

    if (cpu_prefill_actual_shape_enabled) {
        if (active) {
            if (cpu_prefill_actual_shape_active) {
                // A later batch of the prompt (the server reports the start of each): its first ubatch may need a
                // graph of another shape, reserved as the prompt's first was, so the tier's prefill phase completes
                // once that graph has its memory (process_ubatch), its reclaimer armed for the reserve.
                if (fit_pass) { cpu_prefill_requested_tokens = prefill_tokens; }
                cpu_prefill_reserve_pending = true;
                return admit_batch(false);
            }
            const llama_expert_homes * homes = model.expert_homes();
            const int n_trunk = int(model.hparams.n_layer);
            const size_t trunk_total = homes ? homes->total_layers_before(n_trunk) : 0;
            const size_t trunk_held = homes ? homes->held_layers_before(n_trunk) : 0;
            // Appended draft/MTP layers (il >= n_layer) never run routed MoE FFN during prefill.
            const size_t unheld_routed_layers = homes && homes->total_layers() > 0
                ? (trunk_total > trunk_held ? trunk_total - trunk_held : 0)
                : size_t(1);
            uint32_t target = llama_prefill_target_ubatch(
                prefill_tokens,
                cpu_prefill_configured_ubatch,
                cpu_prefill_graph_granularity,
                cparams.causal_attn,
                unheld_routed_layers);
            last_prefill_refit_failure = {};
            cpu_prefill_refit = {};
            cpu_prefill_used_memo = false;
            const uint32_t cur_mem_gen = memory ? memory->get_generation() : 0;
            const uint64_t cur_homes_gen = expert_homes_generation();
            if (prefill_memo.valid &&
                    (prefill_memo.mem_gen != cur_mem_gen || prefill_memo.homes_gen != cur_homes_gen)) {
                prefill_memo.valid = false;
            }
            if (prefill_memo.valid && !cpu_prefill_compute_retained && cparams.causal_attn &&
                    target > 1 && prefill_memo.dev != nullptr && prefill_memo.bytes_per_tok > 0.0) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(prefill_memo.dev, &free, &total);
                if (total > 0) {
                    if (free > total) { free = 0; }
                    const uint64_t avail = free > prefill_memo.keep_bytes ? free - prefill_memo.keep_bytes : 0;
                    const double needed_d = prefill_memo.bytes_per_tok * double(target);
                    const uint64_t needed = needed_d >= double(UINT64_MAX) ? UINT64_MAX : uint64_t(std::ceil(needed_d));
                    if (needed > avail) {
                        const uint32_t req = prefill_tokens ? prefill_tokens : target;
                        const uint32_t memo_u = llama_prefill_estimate_ubatch(
                            target, req, cpu_prefill_graph_granularity, avail, needed, 128);
                        if (memo_u > 0 && memo_u < target) {
                            // Still let the reserve -> prefill_refit path trim retained decode CUDA graphs
                            // when reclaiming up to 64 MiB of idle graph memory could achieve fewer chunks.
                            constexpr uint64_t kRetainedGraphTrimHeadroom = 64ULL << 20;
                            const uint64_t avail_with_trim = avail <= UINT64_MAX - kRetainedGraphTrimHeadroom
                                ? avail + kRetainedGraphTrimHeadroom
                                : UINT64_MAX;
                            const uint32_t trim_u = avail_with_trim >= needed
                                ? target
                                : llama_prefill_estimate_ubatch(
                                      target, req, cpu_prefill_graph_granularity, avail_with_trim, needed, 128);
                            const uint32_t chunks_memo = (req + memo_u - 1) / memo_u;
                            const uint32_t chunks_trim = trim_u > 0 ? (req + trim_u - 1) / trim_u : chunks_memo;
                            if (chunks_trim >= chunks_memo) {
                                LLAMA_LOG_INFO(
                                    "[ssd_cpu_prefill_graph] event=memo_target requested_tokens=%u raw_target=%u "
                                    "memo_ubatch=%u avail_mib=%.1f needed_mib=%.1f bytes_per_tok=%.0f\n",
                                    prefill_tokens, target, memo_u,
                                    avail / 1048576.0, needed / 1048576.0, prefill_memo.bytes_per_tok);
                                target = memo_u;
                                cpu_prefill_used_memo = true;
                            }
                        }
                    }
                }
            }
            // The prompt's own graph is reserved once, by its first ubatch (process_ubatch): the graph built from the
            // prompt, after its input rows' reads are issued (llm_graph_input_i::prefetch). Until then the context
            // keeps the decode graph's scheduler. A graph that does not fit takes a smaller ubatch there, the batch
            // split again (prefill_refit).
            cpu_prefill_requested_tokens = prefill_tokens;
            cpu_prefill_compute_retained = false;
            cpu_prefill_used_sink = false;
            cpu_prefill_actual_shape_active = true;
            cpu_prefill_selected_ubatch = target;
            cpu_prefill_reserve_pending = true;
            if (ssd_runtime && !ssd_runtime->diagnostics.prefill_graph(
                    prefill_tokens, cpu_prefill_configured_ubatch, target)) { return false; }
            LLAMA_LOG_INFO(
                "[ssd_cpu_prefill_graph] event=activate requested_tokens=%u selected_ubatch=%u "
                "configured_max=%u granularity=%u transition_ms=%.3f\n",
                prefill_tokens, target, cpu_prefill_configured_ubatch,
                cpu_prefill_graph_granularity,
                (ggml_time_us() - transition_start_us) / 1000.0);
            // the VRAM tier's prefill phase completes once the graph is reserved: completing it disarms the
            // reclaimer that gives the graph its device memory
            return admit_batch(true);
        }

        if (!cpu_prefill_actual_shape_active) {
            if (cpu_sink_runtime) {
                cpu_sink_runtime->release_workspace();
            }
            const bool reserved = !phase_changed || reserve_ubatch(1);
            const bool vram_complete = complete_vram_phase(reserved);
            return decode_reserved(reserved && vram_complete);
        }
        if (cpu_sink_runtime) {
            cpu_sink_runtime->release_workspace();
        }
        const uint32_t released = cpu_prefill_selected_ubatch;
        const uint64_t compute_bytes = sched_compute_bytes();
        auto measure_headroom = [&]() -> uint64_t {
            uint64_t h = UINT64_MAX;
            if (ssd_runtime && ssd_runtime->host) {
                const auto measured = ssd_runtime->host->measure(0, /*full_boost=*/true);
                h = measured ? measured.value.surplus() : 0;
            }
            for (ggml_backend_t backend : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                if (total > 0) {
                    if (free > total) { free = 0; }
                    h = std::min<uint64_t>(h, free);
                }
            }
            return h;
        };
        const uint64_t headroom = measure_headroom();
        const llama_expert_homes * homes = model.expert_homes();
        const int n_trunk = int(model.hparams.n_layer);
        // Appended draft/MTP layers (il >= n_layer) never run routed MoE FFN during prefill.
        const bool has_unheld_experts = homes &&
            homes->total_layers_before(n_trunk) > homes->held_layers_before(n_trunk);
        // Keep the warm prompt compute buffers across decode when nothing competed for that memory
        // (no CPU-sink / expert-cache demand, no unheld GPU-eligible trunk expert layers) and free host/device
        // headroom is at least 3x the compute buffer size. If memory later tightens (e.g. KV growth),
        // shrink_idle_compute_buffers() reclaims these buffers before evicting any weights.
        const bool retain_compute = sched && compute_bytes > 0 && !cpu_prefill_used_sink &&
            !has_unheld_experts &&
            compute_bytes <= UINT64_MAX / 3 && headroom >= compute_bytes * 3;
        if (retain_compute) {
            cparams.n_ubatch = 1;
            sched_reserve_n_ctx = reserve_horizon_bucket(memory_n_pos() + 1);
            cpu_prefill_actual_shape_active = false;
            cpu_prefill_reserve_pending = false;
            cpu_prefill_selected_ubatch = 0;
            cpu_prefill_compute_retained = true;
            sched_need_reserve       = false;
            sampler_reserve_deferred = false;
            dense_graph_cache_end_phase();
            dense_graph_cache_begin_phase(2);
            const bool vram_complete = complete_vram_phase(true);
            LLAMA_LOG_INFO(
                "[ssd_cpu_prefill_graph] event=release selected_ubatch=%u decode_graph_restored=1 "
                "retained=1 compute_mib=%.1f headroom_mib=%.1f transition_ms=%.3f\n",
                released, compute_bytes / 1048576.0, headroom / 1048576.0,
                (ggml_time_us() - transition_start_us) / 1000.0);
            return decode_reserved(vram_complete);
        }
        // When an oversized prompt compute buffer (e.g. after a 2048-token prefill ubatch) misses the 3x
        // headroom rule on a fully-homed trunk, step down to a modest 512-token warm baseline if it satisfies
        // the 3x rule both pre-free (estimated) and post-reserve (measured), preserving zero swapout and tight
        // discrete VRAM budgets while avoiding full teardown/re-reserve on subsequent <=512-token prompts.
        const uint32_t warm_ubatch = std::min<uint32_t>(512u,
            std::min<uint32_t>(cpu_prefill_configured_ubatch, cparams.n_ctx));
        const uint32_t min_decode_rows = std::max<uint32_t>(1u, cpu_sink_decode_rows);
        if (sched && compute_bytes > 0 && !cpu_prefill_used_sink && !has_unheld_experts &&
                warm_ubatch > min_decode_rows && released > warm_ubatch) {
            const uint64_t est_warm_bytes = (compute_bytes / released) * warm_ubatch +
                ((compute_bytes % released) * warm_ubatch) / released;
            if (est_warm_bytes > 0 && est_warm_bytes <= UINT64_MAX / 3 && headroom >= est_warm_bytes * 3) {
                const uint32_t decode_horizon = reserve_horizon_bucket(memory_n_pos() + 1);
                const uint32_t min_warm_horizon = GGML_PAD(warm_ubatch, 256u);
                const uint32_t warm_horizon = !reserve_horizon_enabled || decode_horizon == 0 ? 0 :
                    (std::max(decode_horizon, min_warm_horizon) < cparams.n_ctx ?
                        std::max(decode_horizon, min_warm_horizon) : 0);
                const uint64_t homes_gen_before = expert_homes_generation();
                struct warm_ubatch_guard {
                    uint32_t & tokens;
                    uint32_t saved;
                    ~warm_ubatch_guard() { tokens = saved; }
                } warm_guard{ cpu_sink_warm_reserve_ubatch, cpu_sink_warm_reserve_ubatch };
                cpu_sink_warm_reserve_ubatch = warm_ubatch;
                const bool warm_ok = reserve_graph_ubatch(warm_ubatch, warm_horizon);
                cpu_sink_warm_reserve_ubatch = warm_guard.saved;
                const uint64_t warm_bytes = warm_ok ? sched_compute_bytes() : 0;
                const uint64_t warm_headroom = warm_ok ? measure_headroom() : 0;
                if (warm_ok && expert_homes_generation() == homes_gen_before &&
                        warm_bytes > 0 && warm_bytes <= UINT64_MAX / 3 && warm_headroom >= warm_bytes * 3) {
                    cparams.n_ubatch = 1;
                    sched_reserve_n_ctx = decode_horizon;
                    cpu_prefill_buffer_ubatch = warm_ubatch;
                    cpu_prefill_actual_shape_active = false;
                    cpu_prefill_reserve_pending = false;
                    cpu_prefill_selected_ubatch = 0;
                    cpu_prefill_compute_retained = true;
                    sched_need_reserve       = false;
                    sampler_reserve_deferred = false;
                    const bool vram_complete = complete_vram_phase(true);
                    LLAMA_LOG_INFO(
                        "[ssd_cpu_prefill_graph] event=release selected_ubatch=%u decode_graph_restored=1 "
                        "retained=1 warm_ubatch=%u compute_mib=%.1f headroom_mib=%.1f transition_ms=%.3f\n",
                        released, warm_ubatch, warm_bytes / 1048576.0, warm_headroom / 1048576.0,
                        (ggml_time_us() - transition_start_us) / 1000.0);
                    return decode_reserved(vram_complete);
                }
            }
        }
        const bool graph_restored = reserve_ubatch(1);
        cpu_prefill_actual_shape_active = false;
        cpu_prefill_reserve_pending = false;
        cpu_prefill_selected_ubatch = 0;
        if (graph_restored) {
            // Prefill compute buffers shrank back to 1-token decode; re-promote any evicted expert layers that fit.
            hold_expert_layers(/*reserve_after=*/true);
        }
        const bool vram_complete = complete_vram_phase(graph_restored);
        LLAMA_LOG_INFO(
            "[ssd_cpu_prefill_graph] event=release selected_ubatch=%u decode_graph_restored=%d "
            "retained=0 transition_ms=%.3f\n",
            released, graph_restored ? 1 : 0,
            (ggml_time_us() - transition_start_us) / 1000.0);
        return decode_reserved(graph_restored && vram_complete);
    }

    if (!active && cpu_sink_runtime) {
        cpu_sink_runtime->release_workspace();
    }
    const bool reserved = !phase_changed || reserve_ubatch(cparams.n_ubatch);
    const bool vram_complete = complete_vram_phase(reserved && !active);
    return decode_reserved(reserved && vram_complete);
}

void llama_context::make_scheduler(size_t max_nodes) {
    clear_gf_cache();
    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    if (ssd_runtime) { ssd_runtime->stream.attach(sched.get()); }
    if (cpu_sink_runtime && cpu_sink_runtime->uses_gpu_residency_tier()) {
        ggml_backend_sched_set_cpu_gpu_overlap(sched.get(), false);
    }
    if (kv_spill_budget && !kv_spill_budget->spill_directory.empty()) {
        if (!kv_stage_cache) {
            kv_stage_cache.reset(ggml_backend_kv_stage_cache_new());
        }
        ggml_backend_sched_set_kv_stage_cache(sched.get(), kv_stage_cache.get());
        const auto reader = llama_kv_cache::make_kv_direct_reader(kv_spill_budget.get());
        ggml_backend_sched_set_kv_direct_reader(sched.get(), &reader);
    }
    ggml_backend_sched_set_uma_input_zero_copy(sched.get(), !cparams.pipeline_parallel);
    ggml_backend_sched_set_abort_callback(sched.get(), abort_callback, abort_callback_data);
    sched_max_nodes = max_nodes;
}

void llama_context::drop_scheduler(bool keep_kv_stage) {
    kv_pinned_probe_armed    = false;
    sampler_reserve_deferred = false;
    const bool had_sched = sched != nullptr;
    if (sched) {
        synchronize();
        if (!keep_kv_stage) {
            ggml_backend_sched_set_kv_stage_cache(sched.get(), nullptr);
        }
        ggml_backend_sched_set_kv_direct_reader(sched.get(), nullptr);
        dense_graph_cache_end_phase();
    }
    if (!keep_kv_stage && kv_stage_cache) {
        ggml_backend_kv_stage_cache_clear(kv_stage_cache.get());
    }
    clear_gf_cache();
    gf_res_prev.reset();
    gf_res_reserve.reset();
    sched.reset();
    sched_need_reserve = true;
    cpu_prefill_compute_retained = false;
    cpu_prefill_buffer_ubatch = 0;
    if (had_sched) {
        host_note_memory_change();
    }
}

uint64_t llama_context::sched_compute_bytes() const {
    if (!sched) {
        return 0;
    }
    uint64_t total = 0;
    for (ggml_backend_t backend : backend_ptrs) {
        total += ggml_backend_sched_get_buffer_size(sched.get(), backend);
    }
    return total;
}

bool llama_context::shrink_idle_compute_buffers() {
    if (!cpu_prefill_compute_retained || in_reserve_compute_graph || !sched) {
        return false;
    }
    const uint64_t bytes = sched_compute_bytes();
    drop_scheduler();
    if (bytes > 0) {
        LLAMA_LOG_INFO("[ssd_cpu_prefill_graph] event=reclaim_compute freed_mib=%.1f\n", bytes / 1048576.0);
    }
    return bytes > 0;
}

bool llama_context::reserve_graph_ubatch(uint32_t ubatch, uint32_t horizon) {
    cparams.n_ubatch = ubatch;
    drop_scheduler();
    if (cpu_sink_runtime) {
        cpu_sink_runtime->release_workspace();
        cpu_sink_runtime->release_pass();
    }
    if (cpu_prefill_output_sizing_enabled) {
        sched_reserve_n_outputs = cparams.n_seq_max;
    }
    sched_reserve_n_ctx = horizon;
    try {
        sched_reserve();
        return true;
    } catch (const std::exception &err) {
        LLAMA_LOG_ERROR("%s: graph reserve failed for ubatch=%u: %s\n", __func__, ubatch, err.what());
    } catch (...) {
        LLAMA_LOG_ERROR("%s: graph reserve failed for ubatch=%u with unknown error\n", __func__, ubatch);
    }
    drop_scheduler();
    if (cpu_sink_runtime) {
        cpu_sink_runtime->release_workspace();
        cpu_sink_runtime->release_pass();
    }
    return false;
}

// The prompt's first ubatch could not reserve its graph: the largest smaller ubatch whose stand-in graph fits
// (llama_prefill_ubatch_search below the size that failed), the batch to be split again with it. Every pass of a smaller
// ubatch reads its layers' experts again. Each failure lowers the bound, so a prompt ends in a graph that fits or none.
bool llama_context::prefill_refit() {
    if (!cpu_prefill_actual_shape_active || !cpu_prefill_reserve_pending || cparams.n_ubatch <= 1) { return false; }
    const int64_t start_us = ggml_time_us();
    if (cpu_prefill_used_memo) {
        prefill_memo.valid = false;
        cpu_prefill_used_memo = false;
    }
    const prefill_refit_failure initial_fail = last_prefill_refit_failure;
    const uint32_t failed = cparams.n_ubatch;
    // Release the prior/unreserved scheduler before trimming idle decode graphs and sampling live VRAM.
    drop_scheduler();
    // Explicitly release idle RAM-cache host imports before retrying smaller prompt ubatches so
    // their GPU working-set footprint is returned without evicting RAM cache slots.
    if (cpu_sink_runtime && cpu_sink_runtime->has_active_sink()) {
        cpu_sink_runtime->release_host_imports();
    }
    const bool can_retry_failed_after_trim = !cpu_prefill_refit.trimmed;
    size_t free_before_trim = 0, free_after_trim = 0, total_lim = 0;
    if (initial_fail.valid && initial_fail.limiting_dev) {
        ggml_backend_dev_memory(initial_fail.limiting_dev, &free_before_trim, &total_lim);
        if (total_lim > 0 && free_before_trim > total_lim) { free_before_trim = 0; }
    }
    // Evict and trim idle retained decode graphs ONLY after a prefill reserve has actually failed.
    const size_t trimmed_instances = trim_backend_graph_caches();
    cpu_prefill_refit.trimmed = true;

    struct refit_probe_guard {
        bool & flag;
        bool   prev;
        explicit refit_probe_guard(bool & f) : flag(f), prev(f) { flag = true; }
        ~refit_probe_guard() { flag = prev; }
    } probe_guard{in_prefill_refit_probe};

    uint64_t refreshed_avail = initial_fail.avail_bytes;
    bool have_refreshed_mem = false;
    if (initial_fail.valid && initial_fail.limiting_dev) {
        ggml_backend_dev_memory(initial_fail.limiting_dev, &free_after_trim, &total_lim);
        if (total_lim > 0) {
            if (free_after_trim > total_lim) { free_after_trim = 0; }
            refreshed_avail = free_after_trim > initial_fail.limiting_keep
                ? free_after_trim - initial_fail.limiting_keep
                : 0;
            have_refreshed_mem = true;
        }
    }
    const bool freed_graph_mem = trimmed_instances > 0 || (have_refreshed_mem && free_after_trim > free_before_trim);

    auto try_reserve = [&](uint32_t ubatch) {
        if (prefill_batch_prefix) {
            drop_scheduler(/*keep_kv_stage=*/true);
            if (!fit_prefill_pass(ubatch)) { return false; }
        }
        return reserve_graph_ubatch(ubatch, ubatch > 1 || prefill_batch_prefix ? cpu_prefill_horizon :
            reserve_horizon_bucket(memory_n_pos() + 1));
    };

    uint32_t fallback = 0;
    if (can_retry_failed_after_trim && freed_graph_mem &&
            initial_fail.valid && initial_fail.failed_ubatch == failed &&
            initial_fail.needed_bytes > 0 &&
            double(refreshed_avail) * 0.95 >= double(initial_fail.needed_bytes)) {
        if (try_reserve(failed)) {
            fallback = failed;
        }
    }

    if (!fallback) {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = cpu_prefill_requested_tokens;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        hint.repeated_refit        = cpu_prefill_refit.repeated(failed);
        const prefill_refit_failure & tel =
            (last_prefill_refit_failure.valid && last_prefill_refit_failure.failed_ubatch == failed)
                ? last_prefill_refit_failure
                : initial_fail;
        if (tel.valid && tel.failed_ubatch == failed && tel.needed_bytes > 0) {
            uint64_t avail_for_est = tel.avail_bytes;
            if (tel.limiting_dev) {
                size_t f = 0, t = 0;
                ggml_backend_dev_memory(tel.limiting_dev, &f, &t);
                if (t > 0) {
                    if (f > t) { f = 0; }
                    avail_for_est = f > tel.limiting_keep ? f - tel.limiting_keep : 0;
                }
            }
            if (avail_for_est < tel.needed_bytes) {
                hint.initial_probe = llama_prefill_estimate_ubatch(
                    failed, cpu_prefill_requested_tokens, cpu_prefill_graph_granularity,
                    avail_for_est, tel.needed_bytes, hint.min_step);
            }
        }
        fallback = llama_prefill_ubatch_search(failed, cpu_prefill_graph_granularity, [&](uint32_t ubatch) {
            return ubatch < failed && try_reserve(ubatch);
        }, hint);
    }
    if (!fallback) {
        LLAMA_LOG_ERROR("[ssd_cpu_prefill_graph] event=activate_failed requested_tokens=%u target_ubatch=%u "
            "transition_ms=%.3f trimmed_graphs=%zu\n", cpu_prefill_requested_tokens, failed,
            (ggml_time_us() - start_us) / 1000.0, trimmed_instances);
        return false;
    }
    cparams.n_ubatch = fallback;
    cpu_prefill_selected_ubatch = fallback;
    cpu_prefill_refit.probed_ubatch = fallback;
    if (ssd_runtime && !ssd_runtime->diagnostics.prefill_graph(cpu_prefill_requested_tokens, 0, fallback)) { return false; }
    LLAMA_LOG_WARN("[ssd_cpu_prefill_graph] event=fallback requested_tokens=%u target_ubatch=%u selected_ubatch=%u "
        "transition_ms=%.3f trimmed_graphs=%zu\n", cpu_prefill_requested_tokens, failed, fallback,
        (ggml_time_us() - start_us) / 1000.0, trimmed_instances);
    return true;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        if (!sched) {
            sched_reserve();
        }
        gf_res_prev->reset();
        clear_gf_cache();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory_init_reserve();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = ssd_cpu_sink_reserve_tokens(cparams,
            cpu_sink_enabled && cpu_sink_decode_active, cpu_sink_decode_rows);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    if (ssd_runtime && !ssd_runtime->diagnostics.good()) {
        LLAMA_LOG_ERROR("%s: context telemetry previously failed\n", __func__);
        return nullptr;
    }

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        float * result = logits.data + j*model.vocab.n_tokens();
        if (ssd_runtime) {
            const auto published = ssd_runtime->diagnostics.logits(result, model.vocab.n_tokens(), i);
            if (!published) {
                LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str());
                return nullptr;
            }
        }
        return result;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();
    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (!embd_nextn.has_data()) {
            throw std::runtime_error("no nextn embeddings");
        }
        const int64_t row = cparams.embeddings_nextn_masked ? output_resolve_row(i) :
            (i < 0 ? (int64_t) n_outputs + i : i);
        if (row < 0 || (size_t) row * model.hparams.n_embd_h() >= embd_nextn.size) {
            throw std::runtime_error("nextn embedding index out of range");
        }
        return embd_nextn.data + row * model.hparams.n_embd_h();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
        return nullptr;
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());
    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    if (sched) {
        ggml_backend_sched_set_abort_callback(sched.get(), this->abort_callback, this->abort_callback_data);
    }

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = cb_eval_user_data;
    if (sched) {
        ggml_backend_sched_set_eval_callback(sched.get(), cb_eval, cb_eval_user_data);
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cpu_prefill_output_sizing_enabled && cparams.embeddings != value) {
        if (sched) {
            synchronize();
            ggml_backend_sched_set_kv_stage_cache(sched.get(), nullptr);
            ggml_backend_sched_set_kv_direct_reader(sched.get(), nullptr);
            dense_graph_cache_end_phase();
        }
        if (kv_stage_cache) {
            ggml_backend_kv_stage_cache_clear(kv_stage_cache.get());
        }
        clear_gf_cache();
        gf_res_prev.reset();
        gf_res_reserve.reset();
        sched.reset();
        sched_need_reserve = true;
        if (!value) {
            sched_reserve_n_outputs = cparams.n_seq_max;
        }
    }
    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
    sched_need_reserve = true;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %u, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid < cparams.embeddings_layer_inp.size());
    cparams.embeddings_layer_inp[lid] = enable;
    sched_need_reserve = true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // A warmup routes every token to every expert, to page the weights in. The SSD sink reads the experts a pass
    // routes to from the drive and keeps them in its own caches: there a warmup is an ordinary pass.
    value = value && !cpu_sink_enabled;
    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // Warmup graphs route every token to every MoE expert; never retain or reuse them
    // across warmup mode transitions.
    if (gf_res_prev) {
        gf_res_prev->reset();
    }
    clear_gf_cache();

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

static bool samplers_are_token_only(const std::map<llama_seq_id, llama_sampler *> & samplers) {
    if (samplers.empty()) {
        return false;
    }
    for (const auto & entry : samplers) {
        llama_sampler * smpl = entry.second;
        if (!smpl || llama_sampler_chain_n(smpl) != 1) {
            return false;
        }
        const llama_sampler * elem = llama_sampler_chain_get(smpl, 0);
        const char * name = elem ? llama_sampler_name(elem) : nullptr;
        if (!name || std::strcmp(name, "+greedy") != 0) {
            return false;
        }
    }
    return true;
}

static bool samplers_are_empty_or_token_only(const std::map<llama_seq_id, llama_sampler *> & samplers) {
    return samplers.empty() || samplers_are_token_only(samplers);
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    const auto existing = sampling.samplers.find(seq_id);
    if (!sampler && existing == sampling.samplers.end()) {
        return true;
    }
    if (sampler && existing != sampling.samplers.end() && existing->second == sampler) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool was_light = samplers_are_empty_or_token_only(sampling.samplers);
    auto mark_sampler_changed = [&]() {
        const bool now_light = samplers_are_empty_or_token_only(sampling.samplers);
        const size_t extra_nodes = 4 * sampling.samplers.size();
        const size_t base_nodes = gf_res_prev && gf_res_prev->get_gf()
            ? static_cast<size_t>(std::max(0, ggml_graph_n_nodes(gf_res_prev->get_gf())))
            : 0;
        const bool fits_nodes = extra_nodes <= sched_max_nodes && base_nodes <= sched_max_nodes - extra_nodes;
        if (cpu_sink_runtime && sched && !sched_need_reserve && !cparams.auto_fa && !cparams.auto_fgdn &&
                was_light && now_light && fits_nodes) {
            // Empty <-> token-only (+greedy) transitions add or remove only a view and an I32 argmax
            // per sequence (4 B output and negligible backend scratch). The managed scheduler already
            // runs reserve_compute_graph() on the real graph in process_ubatch(), so avoid paying an
            // extra upfront sched_reserve() pass; drop cached graphs so no stale sampler pointers stay
            // referenced, and let decode() fall back to reserve_with_tier() on ALLOC_FAILED.
            synchronize();
            if (gf_res_prev) {
                gf_res_prev->reset();
            }
            clear_gf_cache();
            gf_res_prev_n_tokens = 0;
            if (sched && !sched_need_reserve) {
                sampler_reserve_deferred = true;
                return;
            }
        }
        sampler_reserve_deferred = false;
        sched_need_reserve = true;
    };

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        mark_sampler_changed();

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        const bool had_entry = sampling.samplers.erase(seq_id) > 0;
        if (had_entry) {
            mark_sampler_changed();
        }

        return false;
    }

    sampling.samplers.erase(seq_id);

    mark_sampler_changed();

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    struct precompute_guard {
        ggml_backend_sched_t sched;
        llama_memory_context_i * memory;
        ~precompute_guard() {
            if (memory && !memory->precompute_submitted()) {
                // Input uploads and the preceding pipelined ubatch may still
                // borrow this metadata. Only failure paths add this fence.
                ggml_backend_sched_synchronize(sched);
                (void) memory->cancel_precompute();
            }
        }
    } memory_guard{sched.get(), mctx};
    if (mctx && !mctx->apply_precompute()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    ggml_backend_sched_ssd_set_dense_decode(
        sched.get(),
        !dense_gpu_phase_gate_enabled ||
            (!dense_gpu_prefill_phase_active && ubatch.n_seq_tokens == 1));

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();
    // a sequence that advances by more than one token: a prompt pass (a simple split counts each token a sequence
    // set, n_seqs, so the distinct sequences decide)
    const bool prompt_pass = ubatch.n_tokens > ubatch.n_seqs_unq && !cpu_sink_decode_active;

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams_check = graph_params(res, ubatch, mctx, gtype);
    if (dense_stream.phase != nullptr) {
        dense_stream.add(ubatch.n_tokens);
    }
    if (!graph_reuse_disable && res->can_reuse(gparams_check)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);
        res->prefetch_inputs(&ubatch);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        bool cache_hit = false;
        // Multi-shape graph plan cache: allow uniformly on bare/draft small graphs, on
        // deferred-expert decode graphs, and on small GPU-homed prefill tail batches (all experts
        // natively homed -> 0 CPU-sink nodes, no prefill workspace / host-page admission needed).
        const bool all_experts_homed = model.expert_homes() && model.expert_homes()->all_held();
        const bool can_use_gf_cache =
            !graph_reuse_disable && !cparams.pipeline_parallel && !cparams.warmup &&
            !(cpu_sink_runtime && prompt_pass && !all_experts_homed) && ubatch.n_tokens <= GF_CACHE_MAX_TOKENS;
        if (can_use_gf_cache && !gf_cache.empty()) {
            for (size_t ci = gf_cache.size(); ci-- > 0;) {
                if (gf_cache[ci].res->can_reuse(gparams_check)) {
                    // Synchronize before switching to another plan that shares sched->galloc buffers.
                    ggml_backend_sched_synchronize(sched.get());
                    if (ggml_backend_sched_plan_swap(sched.get(), gf_cache[ci].plan)) {
                        std::swap(gf_res_prev, gf_cache[ci].res);
                        std::swap(gf_res_prev_n_tokens, gf_cache[ci].n_tokens);
                        if (gf_cache[ci].n_tokens == 0 || gf_cache[ci].n_tokens > GF_CACHE_MAX_TOKENS) {
                            gf_cache.erase(gf_cache.begin() + (ptrdiff_t) ci);
                        } else if (ci + 1 < gf_cache.size()) {
                            cached_graph_entry tmp = std::move(gf_cache[ci]);
                            gf_cache.erase(gf_cache.begin() + (ptrdiff_t) ci);
                            gf_cache.push_back(std::move(tmp));
                        }
                        res = gf_res_prev.get();
                        gf  = res->get_gf();
                        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
                        res->prefetch_inputs(&ubatch);
                        n_reused++;
                        cache_hit = true;
                    } else {
                        clear_gf_cache();
                    }
                    break;
                }
            }
        }

        if (!cache_hit) {
            const bool can_detach_prev =
                !graph_reuse_disable && !cparams.pipeline_parallel && !cparams.warmup &&
                gf_res_prev_n_tokens > 0 && gf_res_prev_n_tokens <= GF_CACHE_MAX_TOKENS;
            if (can_detach_prev) {
                ggml_backend_sched_synchronize(sched.get());
                if (ggml_backend_sched_plan_t detached = ggml_backend_sched_plan_detach(sched.get())) {
                    size_t max_entries = GF_CACHE_MAX_ENTRIES;
                    for (ggml_backend_buffer_type_t buft : backend_buft) {
                        if (!ggml_backend_buft_is_host(buft) && !ggml_backend_buft_is_host_accessible(buft)) {
                            max_entries = GF_CACHE_MAX_ENTRIES_DISCRETE;
                            break;
                        }
                    }
                    while (gf_cache.size() >= max_entries) {
                        gf_cache.erase(gf_cache.begin());
                    }
                    gf_cache.emplace_back(std::move(gf_res_prev), detached, gf_res_prev_n_tokens);
                    gf_res_prev.reset(new llm_graph_result(sched_max_nodes));
                    gf_res_prev_n_tokens = 0;
                    res = gf_res_prev.get();
                }
            }

            bool allocated = false;
            bool inputs_prefetched = false;
            for (;;) {
                const uint64_t homes_gen = expert_homes_generation();
                if (prompt_pass && cpu_sink_runtime && !decode_gpu_nodes_valid && !mtp_draft && memory) {
                    if (auto reserve_mctx = memory_init_reserve()) {
                        refresh_decode_gpu_nodes(cparams.n_seq_max, reserve_mctx.get());
                        ggml_backend_sched_ssd_set_dense_decode(
                            sched.get(),
                            !dense_gpu_phase_gate_enabled ||
                                (!dense_gpu_prefill_phase_active && ubatch.n_seq_tokens == 1));
                    }
                }
                const auto gparams = graph_params(res, ubatch, mctx, gtype);

                res->reset();
                gf_res_prev_n_tokens = 0;

                ggml_backend_sched_reset(sched.get());
                ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

                //const auto t_start_us = ggml_time_us();

                gf = model.build_graph(gparams);

                //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

                if (!gf) {
                    LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }

                // The managed scheduler cannot grow implicitly. Reserve the real graph
                // under the same admission path used for worst-case load-time graphs.
                // The input rows' reads go out once the graph has its room and before its buffers are allocated: the rows
                // land in room the caches gave back, and the reads overlap the allocation.
                // When the prompt trunk is fully homed (no CPU-sink nodes competing for cache room), fire the
                // advisory input-row prefetch right before reserve_compute_graph() so I/O overlaps graph prep too.
                const auto prefetch = [&]() {
                    if (!inputs_prefetched) {
                        res->prefetch_inputs(&ubatch);
                        inputs_prefetched = true;
                    }
                };
                if (cpu_sink_runtime) {
                    if (prompt_pass && res->cpu_sink_nodes.empty()) {
                        prefetch();
                    }
                    allocated = reserve_compute_graph(gf, prompt_pass, prefetch,
                            prompt_pass && cpu_prefill_reserve_pending ? ubatch.n_tokens : 0, res) &&
                        ggml_backend_sched_alloc_prepared(sched.get(), gf);
                } else {
                    prefetch();
                    allocated = ggml_backend_sched_alloc_graph(sched.get(), gf);
                }
                if (allocated) {
                    break;
                }
                if (expert_homes_generation() != homes_gen) {
                    // Evicted held expert layers during reservation; rebuild so evicted layers route via cpu_sink.
                    continue;
                }
                break;
            }
            if (!allocated) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                // A refused graph is still parameterized but has no valid storage.
                // Drain before dropping metadata and prevent same-shape reuse on a
                // later request after resource pressure has been relieved.
                ggml_backend_sched_synchronize(sched.get());
                ggml_backend_sched_reset(sched.get());
                res->reset();
                clear_gf_cache();
                if (prompt_pass && cpu_prefill_reserve_pending && cpu_sink_runtime) {
                    cpu_sink_runtime->release_workspace();
                    cpu_sink_runtime->release_pass();
                }
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
            gf_res_prev_n_tokens = can_use_gf_cache ? ubatch.n_tokens : 0;
        }
    }
    if (!cpu_sink_decode_active && !res->cpu_sink_nodes.empty()) {
        cpu_prefill_used_sink = true;
    }
    if (prompt_pass && ubatch.n_tokens > cpu_prefill_buffer_ubatch) {
        cpu_prefill_buffer_ubatch = ubatch.n_tokens;
    }
    if (prompt_pass && cpu_prefill_reserve_pending) {
        // the prompt pass's graph has its memory (reserved above, or the previous graph's): the VRAM tier's prefill
        // phase completes, and its reclaimer is disarmed
        cpu_prefill_reserve_pending = false;
        cpu_prefill_refit.admitted();
        if (cpu_sink_runtime && !cpu_sink_runtime->phase_complete(false)) {
            LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after the prefill graph's reserve\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    // set the input data for the input tensors
    {
        // When graph inputs are allocated directly in a unified-memory GPU compute buffer (n_copies == 1),
        // synchronize any in-flight async graph before overwriting the shared input memory.
        if (!cparams.pipeline_parallel) {
            for (ggml_backend_buffer_type_t buft : backend_buft) {
                if (!ggml_backend_buft_is_host(buft) && ggml_backend_buft_is_host_accessible(buft)) {
                    ggml_backend_sched_synchronize(sched.get());
                    break;
                }
            }
        }

        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // Phase/token tracking is also required by a VRAM-only tier and by
    // zero-cache profiling. Skip when the graph has no CPU-sink nodes and no sink is active.
    if (cpu_sink_cache_batch_decode && cpu_sink_runtime &&
            (!res->cpu_sink_nodes.empty() || cpu_sink_runtime->has_active_sink())) {
        // One begin per decode ubatch, on new and reused graphs: a token, or the rows a draft verification adds to
        // one sequence, named by its first position. Rows of several sequences decode without the caches' sequence.
        ggml_backend_sched_synchronize(sched.get());
        const bool cache_decode = cpu_sink_cache_batch_decode &&
            (gtype == LLM_GRAPH_TYPE_DECODER || gtype == LLM_GRAPH_TYPE_DECODER_MTP) && !res->cpu_sink_nodes.empty() &&
            ubatch.n_seqs_unq == 1 && ubatch.n_seq_id[0] == 1 && ubatch.pos[0] >= 0;
        auto * registry = backend_cpu ? ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)) : nullptr;
        sync_cpu_sink_layer_priority();
        cpu_sink_runtime->begin(registry, cache_decode ? static_cast<uint64_t>(ubatch.pos[0]) : 0,
            cache_decode, cache_decode ? ubatch.seq_id[0][0] : 0);
    }
    // a decode ubatch of several rows runs on the decode pool, the threads the sink's decode is sized for
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1 && !cpu_sink_decode_active, mctx);
    if (status != GGML_STATUS_SUCCESS) {
        if (status == GGML_STATUS_ABORTED) {
            LLAMA_LOG_DEBUG("%s: graph compute aborted\n", __func__);
        } else {
            LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        }
        ret = status;
        discard_failed_graph();
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    cpu_sink_cache_batch_decode = false;
    if (cpu_sink_runtime) {
        if (sched) { synchronize(); }
        cpu_sink_runtime->begin(nullptr, 0, false);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    const int64_t n_embd  = hparams.n_embd_inp_enc();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens, n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const llm_graph_result * res = nullptr;
    try {
        res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);
    } catch (...) {
        cparams.causal_attn = causal_attn_org;
        throw;
    }

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits = res->get_logits();
    auto * t_embd = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    if (embd_nextn.data && t_h_nextn) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);
        GGML_ASSERT((size_t) n_tokens * hparams.n_embd <= embd_nextn.size);
        ggml_backend_tensor_get_async(
            backend_h, t_h_nextn, embd_nextn.data, 0,
            (size_t) n_tokens * hparams.n_embd * sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch & batch_inp) {
    if (prefill_batch_prefix && batch_inp.n_tokens > int32_t(cparams.n_ubatch)) { return 1; }
    for (;;) {
        bool refit_pass = false;
        const int result = decode_batch(batch_inp, refit_pass);
        if (!refit_pass) { return result; }
        // The attempt submitted no rows. Its memory context is gone, so each probe
        // can resize KV and the graph together without invalidating prepared slots.
        cparams.n_ubatch = std::min(cparams.n_ubatch, uint32_t(batch_inp.n_tokens));
        if (!prefill_refit()) { return -2; }
        if (cparams.n_ubatch < uint32_t(batch_inp.n_tokens)) {
            return 1; // the caller retries with the new physical pass size
        }
    }
}

int llama_context::decode_batch(const llama_batch & batch_inp, bool & refit_pass) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const int64_t n_embd  = model.arch == LLM_ARCH_DFLASH && batch_inp.embd && !batch_inp.token
            ? hparams.n_embd_inp_enc() : hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;
                if (sampling.samplers.find(seq_id) == sampling.samplers.end()) {
                    continue;
                }

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("%s: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            __func__, seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    // an embedded MTP draft step's rows enter the MTP head's cache alone; standalone drafters use their own memory
    const bool external_mtp = model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
    llama_memory_i * mem_batch = (mtp_draft && !external_mtp) ? memory->get_mem_mtp() : memory.get();
    if (!mem_batch) {
        LLAMA_LOG_ERROR("%s: the model has no MTP head memory\n", __func__);
        return -1;
    }

    if (!balloc->init(batch_inp, vocab, mem_batch, n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // Every batch between a prompt and the next request decodes: one token, or a token and the draft it verifies.
    cpu_sink_cache_batch_decode = cpu_sink_enabled && cpu_sink_decode_active;
    // A decode step of more rows than the decode graph's reserve holds (a longer draft than before) grows that reserve
    // the way a decode step that outgrows it does, the VRAM tier giving blocks back for it: from then on steps of one
    // row and of these rows alike fit what the reserve holds, and no step's graph needs device memory mid-decode.
    if (cpu_sink_cache_batch_decode && cpu_prefill_actual_shape_enabled && cparams.n_seq_max == 1 &&
            n_tokens_all > cpu_sink_decode_rows) {
        LLAMA_LOG_INFO("[ssd_cpu_sink_decode_reserve] event=grow rows_from=%u rows_to=%u\n", cpu_sink_decode_rows,
            n_tokens_all);
        cpu_sink_decode_rows = n_tokens_all;
        if (!cpu_prefill_compute_retained || n_tokens_all > cpu_prefill_buffer_ubatch) {
            drop_scheduler(/*keep_kv_stage=*/true);
        }
    }
    const bool cpu_sink_non_decode_phase = !cpu_sink_cache_batch_decode && cpu_sink_runtime &&
        cpu_sink_runtime->has_cache();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (prefill_batch_prefix) {
        // A refit can split an already assembled server batch into several submissions.
        *prefill_batch_prefix = uint32_t(balloc->get_batch().pos[0]);
        cpu_prefill_horizon = sched_reserve_n_ctx = prefill_horizon_for(*prefill_batch_prefix + n_tokens_all);
        cpu_prefill_reserve_pending = true;
    }

    // A splittable pass can be refused before submission. Reservation synchronizes
    // the scheduler, so queue these rows only once their actual graph succeeds.
    const int64_t pass_start_us = prefill_batch_prefix ? ggml_time_us() : 0;
    if (!prefill_batch_prefix) {
        if (t_compute_start_us == 0) {
            t_compute_start_us = ggml_time_us();
        }
        n_queued_tokens += n_tokens_all;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    // the KV cache's cells for n_cells more tokens, when given, come first: the graphs reserved next read them
    bool cells_refused = false;
    auto reserve_with_tier = [&](bool tier_phase, bool decode_phase, uint32_t n_cells = 0) {
        if (tier_phase) {
            if (sched) { synchronize(); }
            cpu_sink_runtime->begin(nullptr, 0, false);
        }
        if (n_cells && !memory->reserve_cells(n_cells)) {
            cells_refused = true;
        }
        // A prompt's own graph is reserved here when something asked for a reserve before its first ubatch (the
        // request's sampler, the draft head's next-token embeddings): one that does not fit takes a smaller ubatch,
        // as in process_ubatch (prefill_refit), and the batch is split again for it below.
        try {
            sched_reserve();
        } catch (const std::exception & error) {
            if (!cpu_prefill_actual_shape_active || !cpu_prefill_reserve_pending) {
                throw;
            }
            LLAMA_LOG_WARN("%s: the prompt graph for ubatch=%u was refused: %s\n", __func__, cparams.n_ubatch,
                error.what());
            if (prefill_batch_prefix) {
                refit_pass = true;
                return false;
            }
            if (!prefill_refit()) {
                throw;
            }
        }
        // a prefill whose graph is not reserved yet completes the tier's phase with that reserve (process_ubatch)
        return !tier_phase || cpu_prefill_reserve_pending || cpu_sink_runtime->phase_complete(decode_phase);
    };

    bool reserve_grown = false;
    if (sched_reserve_n_ctx != 0) {
        // the reserved graph covers sched_reserve_n_ctx positions; past that, reserve the next bucket
        uint32_t n_pos = memory_n_pos();
        const llama_batch & batch_all = balloc->get_batch();
        for (int32_t i = 0; i < batch_all.n_tokens; ++i) {
            n_pos = std::max<uint32_t>(n_pos, (uint32_t) batch_all.pos[i] + 1);
        }
        if (n_pos > sched_reserve_n_ctx) {
            const uint32_t prev = sched_reserve_n_ctx;
            drop_scheduler(/*keep_kv_stage=*/true);
            sched_reserve_n_ctx = reserve_horizon_bucket(n_pos);
            reserve_grown = true;
            LLAMA_LOG_INFO("[reserve_horizon] grow n_pos=%u from=%u to=%u\n",
                n_pos, prev, sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx);
        }
    }
    // The KV cache allocates its cells as they are used: the ones this batch needs come before it, with the graphs,
    // sized for the cells, reserved again for the larger cache. A cache whose cells changed since the last reserve (a
    // state restore grew it) has its graphs reserved again too.
    const bool cells_grow = memory->cells_short(n_tokens_all);
    if (cells_grow || memory->get_generation() != memory_generation_reserved) {
        drop_scheduler(/*keep_kv_stage=*/true);
        reserve_grown = true;
    }
    // Evaluate adaptive Tier-3 SSD KV OS page-cache vs Direct I/O gating before reserve_with_tier
    // so any DIRECT <-> CACHED transition updates sched_need_reserve prior to graph reservation.
    if (cells_grow && !prefill_phase_active && batch_inp.n_tokens > 1) {
        refresh_kv_host_limit();
    }
    update_ssd_kv_page_cache_policy(/*force=*/cells_grow || (!prefill_phase_active && batch_inp.n_tokens > 1));
    const bool had_tuner_flip = kv_pinned_tuner_flip_pending;
    const bool had_deferred_sampler_reserve = sampler_reserve_deferred && n_outputs_all > 0 && !sched_need_reserve;
    if (had_deferred_sampler_reserve) {
        sampler_reserve_deferred = false;
    }
    bool sampler_reserve_retried = false;
    const uint32_t pre_tuner_spilled = kv_spilled_layers;
    if (kv_pinned_tuner_flip_pending) {
        kv_pinned_tuner_flip_pending = false;
        if (sched && kv_pass_in_flight.load(std::memory_order_acquire)) {
            ggml_backend_sched_synchronize(sched.get());
            kv_pass_in_flight.store(false, std::memory_order_release);
            finish_ssd_kv_pass(/*allow_defer=*/false);
        }
        if (gf_res_prev) { gf_res_prev->reset(); }
        clear_gf_cache();
        clear_decode_gpu_nodes();
        // Rebuild the 1-token graph in place inside process_ubatch() without tearing down
        // sched/kv_stream/tier phases; fall back to reserve_with_tier() only on ALLOC_FAILED.
    }
    const bool tuner_alt_reserve = had_tuner_flip && sched_need_reserve && kv_pinned_tuner.in_alt_arm();
    bool tuner_flip_active  = had_tuner_flip && !sched_need_reserve && sched != nullptr &&
        !cells_grow && !prefill_phase_active && batch_inp.n_tokens == 1;
    bool tuner_alt_flip     = tuner_flip_active && kv_pinned_tuner.in_alt_arm();
    bool tuner_flip_retried = false;
    // A decode step that outgrows the reserve takes the larger buffers the way a prefill does:
    // the VRAM tier yields blocks on demand while they are allocated and grows back afterwards.
    const bool reserve_grow_phase = (reserve_grown || sched_need_reserve) && cpu_sink_cache_batch_decode && cpu_sink_runtime &&
        cpu_sink_runtime->has_cache();
    struct scoped_tuner_alt_flag {
        bool & flag;
        scoped_tuner_alt_flag(bool & f, bool v) noexcept : flag(f) { flag = v; }
        ~scoped_tuner_alt_flag() { flag = false; }
    } tuner_alt_guard(kv_pinned_tuner_reserving_alt, tuner_alt_reserve && !cells_grow);
    if (!reserve_with_tier(cpu_sink_non_decode_phase || reserve_grow_phase, reserve_grow_phase,
            cells_grow ? n_tokens_all : 0)) {
        LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after scheduler reserve\n", __func__);
        return -1;
    }
    kv_pinned_tuner_reserving_alt = false;
    if (tuner_alt_reserve && !cells_grow && kv_spilled_layers > pre_tuner_spilled) {
        if (kv_pinned_tuner.abort_alt_to_base()) {
            LLAMA_LOG_INFO("[ssd_kv_tune] pinned_layers=%d rollback=vram_spill winner=%s\n",
                kv_pinned_tuner.key_layers, kv_pinned_tuner.base_is_cpu ? "cpu" : "gpu");
            if (gf_res_prev) { gf_res_prev->reset(); }
            clear_gf_cache();
            clear_decode_gpu_nodes();
            sched_need_reserve = true;
            if (!reserve_with_tier(cpu_sink_non_decode_phase, false, 0)) {
                LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after KV tuner rollback\n", __func__);
                return -1;
            }
        }
    }
    if (cells_refused) {
        LLAMA_LOG_WARN("%s: no memory for the KV cache of a batch of size %d\n", __func__, n_tokens_all);
        return 1;
    }
    if (cells_grow && kv_spilled_layers > 0 && kv_spill_budget &&
            (!kv_page_cache_policy_init ||
             kv_spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire) != kv_page_cache_active) &&
            llama_kv_cache::has_ssd_backing_for_budget(kv_spill_budget.get())) {
        update_ssd_kv_page_cache_policy(/*force=*/true);
        if (sched_need_reserve &&
                !reserve_with_tier(cpu_sink_non_decode_phase, false, 0)) {
            LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after KV I/O mode update\n", __func__);
            return -1;
        }
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // a prompt whose graph does not fit goes round again with a smaller ubatch (prefill_refit)
    for (;;) {
        bool refit = false;

        while (true) {
            // The decode graph is reserved for one token (n_ubatch), but a decode batch stays one ubatch: its rows
            // share each layer's dense weights and expert reads, and its graph takes its memory when it is built.
            const uint32_t n_ubatch_split = cpu_sink_decode_active && cpu_prefill_actual_shape_enabled ?
                std::max(cparams.n_ubatch, cpu_prefill_configured_ubatch) : cparams.n_ubatch;
            mctx = mem_batch->init_batch(*balloc, n_ubatch_split, output_all);
            if (!mctx) {
                return -2;
            }

            switch (mctx->get_status()) {
                case LLAMA_MEMORY_STATUS_SUCCESS:
                    {
                    } break;
                case LLAMA_MEMORY_STATUS_NO_UPDATE:
                    {
                        LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                        return -2;
                    }
                case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                    {
                        if (!did_optimize) {
                            did_optimize = true;

                            if (memory_update(true)) {
                                LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                                continue;
                            }
                        }

                        LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                        return 1;
                    }
                case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                    {
                        LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                        return -2;
                    }
            }

            break;
        }

        // reserve output buffer
        if (!output_reserve(n_outputs_all, n_tokens_all)) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            return -2;
        };

        int64_t n_outputs_prev = 0;
        int64_t n_tokens_prev  = 0;

        do {
            const auto & ubatch = mctx->get_ubatch();

            // count the outputs in this ubatch
            {
                int32_t n_outputs_new = 0;

                if (n_outputs_all == n_tokens_all) {
                    n_outputs_new = ubatch.n_tokens;
                } else {
                    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                        n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                    }
                }

                // needs to happen before the graph is built
                n_outputs = n_outputs_new;
            }

            if (cpu_prefill_output_sizing_enabled && n_outputs > 0 &&
                    static_cast<uint32_t>(n_outputs) > sched_reserve_n_outputs) {
                const uint32_t previous = sched_reserve_n_outputs;
                drop_scheduler(/*keep_kv_stage=*/true);
                sched_reserve_n_outputs = static_cast<uint32_t>(n_outputs);
                LLAMA_LOG_INFO("[prefill_reserve_outputs] event=grow from=%u to=%u ubatch_tokens=%u\n",
                    previous, sched_reserve_n_outputs, ubatch.n_tokens);

                const bool tier_phase = cpu_sink_runtime &&
                    cpu_sink_runtime->has_cache();
                if (!reserve_with_tier(tier_phase, cpu_sink_cache_batch_decode)) {
                    LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after output reserve grew\n", __func__);
                    return -1;
                }
            }

            if (!sched) {
                const bool tier_phase = cpu_sink_runtime && cpu_sink_runtime->has_cache();
                if (!reserve_with_tier(tier_phase, cpu_sink_cache_batch_decode)) {
                    LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after scheduler rebuild\n", __func__);
                    return -1;
                }
            }

            ggml_status status = GGML_STATUS_FAILED;
            const llm_graph_result * res = nullptr;
            struct scoped_active_ubatch {
                uint32_t & target;
                scoped_active_ubatch(uint32_t & t, uint32_t n) : target(t) { target = n; }
                ~scoped_active_ubatch() { target = 0; }
            } active_ubatch_guard(cur_ubatch_tokens, ubatch.n_tokens);
            const bool step_tuner_flip = tuner_flip_active && !prefill_phase_active && ubatch.n_tokens == 1;
            const bool step_tuner_alt  = step_tuner_flip && tuner_alt_flip;
            const uint32_t step_pre_spilled   = kv_spilled_layers;
            const uint64_t step_pre_homes_gen = expert_homes_generation();
            try {
                if (abort_callback && abort_callback(abort_callback_data)) {
                    status = GGML_STATUS_ABORTED;
                } else {
                    scoped_tuner_alt_flag ubatch_alt_guard(kv_pinned_tuner_reserving_alt, step_tuner_alt);
                    res = process_ubatch(ubatch, mtp_draft ? LLM_GRAPH_TYPE_DECODER_MTP : LLM_GRAPH_TYPE_DECODER, mctx.get(), status);
                }
            } catch (const std::exception & error) {
                LLAMA_LOG_ERROR("%s: ubatch graph/runtime error: %s\n", __func__, error.what());
                status = GGML_STATUS_FAILED;
                discard_failed_graph();
            } catch (...) {
                LLAMA_LOG_ERROR("%s: unknown ubatch graph/runtime error\n", __func__);
                status = GGML_STATUS_FAILED;
                discard_failed_graph();
            }

            if (!res) {
                // Pre-submit cancellation already restores exact metadata, even
                // when capture failed before apply. A legacy suffix removal here
                // would delete valid restored positions for an overwriting batch.
                const bool restored = mctx->cancel_precompute();
                if (!restored) {
                    if (mctx->precompute_rollback_failed()) {
                        // An invariant failure may leave partial metadata indexes.
                        // Do not traverse them through seq_rm's stronger assertions.
                        LLAMA_LOG_ERROR("%s: metadata undo failed; clearing all memory, checkpoint/replay required\n", __func__);
                        memory->clear(true);
                    } else {
                        llama_pos pos_min[LLAMA_MAX_SEQ];
                        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                            pos_min[s] = std::numeric_limits<llama_pos>::max();
                        }

                        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                            for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                                const auto seq_id = ubatch.seq_id[i][j];
                                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
                            }
                        }

                        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                            if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                                continue;
                            }

                            LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                            if (!memory->seq_rm(s, pos_min[s], -1)) {
                                // A recurrent/compressed implementation may have no
                                // payload rollback after submit. Invalidate this sequence
                                // instead of exposing failed-token metadata as usable KV.
                                LLAMA_LOG_ERROR("%s: cannot roll back failed ubatch for seq_id=%d; clearing sequence, checkpoint/replay required\n", __func__, s);
                                if (!memory->seq_rm(s, -1, -1)) {
                                    LLAMA_LOG_ERROR("%s: sequence clear failed; clearing all memory\n", __func__);
                                    memory->clear(true);
                                }
                            }
                        }
                    }
                }

                if (status == GGML_STATUS_ALLOC_FAILED && restored && n_tokens_prev == 0 &&
                        had_deferred_sampler_reserve && !sampler_reserve_retried) {
                    sampler_reserve_retried = true;
                    mctx.reset();
                    if (gf_res_prev) { gf_res_prev->reset(); }
                    clear_gf_cache();
                    clear_decode_gpu_nodes();
                    sched_need_reserve = true;
                    const bool grow_phase = cpu_sink_cache_batch_decode && cpu_sink_runtime &&
                        cpu_sink_runtime->has_cache();
                    const int     saved_queued = n_queued_tokens;
                    const int64_t saved_start  = t_compute_start_us;
                    n_queued_tokens = 0;
                    const bool ok_res = reserve_with_tier(cpu_sink_non_decode_phase || grow_phase, grow_phase, 0);
                    n_queued_tokens    = saved_queued;
                    t_compute_start_us = saved_start;
                    if (!ok_res) {
                        LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after deferred sampler reserve\n", __func__);
                        return -1;
                    }
                    refit = true;
                    break;
                }

                if (status == GGML_STATUS_ALLOC_FAILED && restored && n_tokens_prev == 0 &&
                        step_tuner_flip && !tuner_flip_retried) {
                    tuner_flip_retried = true;
                    tuner_flip_active  = false;
                    tuner_alt_flip     = false;
                    if (step_tuner_alt && kv_pinned_tuner.abort_alt_to_base()) {
                        LLAMA_LOG_INFO("[ssd_kv_tune] pinned_layers=%d rollback=alloc_failed winner=%s\n",
                            kv_pinned_tuner.key_layers, kv_pinned_tuner.base_is_cpu ? "cpu" : "gpu");
                    }
                    mctx.reset();
                    if (gf_res_prev) { gf_res_prev->reset(); }
                    clear_gf_cache();
                    clear_decode_gpu_nodes();
                    sched_need_reserve = true;
                    const bool grow_phase = cpu_sink_cache_batch_decode && cpu_sink_runtime &&
                        cpu_sink_runtime->has_cache();
                    const int     saved_queued = n_queued_tokens;
                    const int64_t saved_start  = t_compute_start_us;
                    n_queued_tokens = 0;
                    const bool ok_res = reserve_with_tier(cpu_sink_non_decode_phase || grow_phase, grow_phase, 0);
                    n_queued_tokens    = saved_queued;
                    t_compute_start_us = saved_start;
                    if (!ok_res) {
                        LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after KV tuner fallback reserve\n", __func__);
                        return -1;
                    }
                    refit = true;
                    break;
                }

                // a prompt whose own graph does not fit: the batch split again with a smaller ubatch. Before submit
                // every memory type restores its metadata exactly, so this holds on every model; the removal above
                // runs only after a submit (or a failed restore), when the states may already be written.
                if (status == GGML_STATUS_ALLOC_FAILED && restored && n_tokens_prev == 0) {
                    if (prefill_batch_prefix) {
                        refit_pass = true;
                        return 1;
                    }
                    if (prefill_refit()) {
                        refit = true;
                        break;
                    }
                }

                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            if (prefill_batch_prefix) {
                if (t_compute_start_us == 0) { t_compute_start_us = pass_start_us; }
                n_queued_tokens += ubatch.n_tokens;
            }

            if (step_tuner_flip) {
                tuner_flip_active = false;
                tuner_alt_flip    = false;
                if (step_tuner_alt &&
                        (kv_spilled_layers > step_pre_spilled || expert_homes_generation() != step_pre_homes_gen)) {
                    kv_pinned_probe_armed = false;
                    if (kv_pinned_tuner.abort_alt_to_base()) {
                        kv_pinned_tuner_flip_pending = true;
                        LLAMA_LOG_INFO("[ssd_kv_tune] pinned_layers=%d rollback=vram_spill winner=%s\n",
                            kv_pinned_tuner.key_layers, kv_pinned_tuner.base_is_cpu ? "cpu" : "gpu");
                    }
                }
            }

            // plot the computation graph in dot format (for debugging purposes)
            //if (n_past%100 == 0) {
            //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
            //}

            auto * t_logits = res->get_logits();
            auto * t_argmax = res->get_argmax();
            auto * t_embd   = cparams.embeddings ? res->get_embd() : nullptr;
            auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

            extract_layer_inputs(res, ubatch, n_tokens_prev);

            if (t_embd && res->get_embd_pooled()) {
                t_embd = res->get_embd_pooled();
            }

            // extract logits
            if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                GGML_ASSERT(backend_res != nullptr);
                GGML_ASSERT(logits.data != nullptr);

                float * logits_out = logits.data + n_outputs_prev*n_vocab;

                if (n_outputs) {
                    GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                    GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
            }

            // extract backend MTP greedy argmax tokens (4 bytes per output row)
            if (t_argmax && n_outputs > 0) {
                if (mtp_tokens.size() < n_outputs_all) {
                    mtp_tokens.resize(n_outputs_all);
                }
                ggml_backend_t backend_arg = ggml_backend_sched_get_tensor_backend(sched.get(), t_argmax);
                GGML_ASSERT(backend_arg != nullptr);
                GGML_ASSERT(n_outputs_prev + n_outputs <= n_outputs_all);
                static_assert(sizeof(llama_token) == sizeof(int32_t), "llama_token must match ggml_argmax I32 output");
                ggml_backend_tensor_get_async(
                    backend_arg, t_argmax, mtp_tokens.data() + n_outputs_prev,
                    0, n_outputs * sizeof(llama_token));
            }

            // extract embeddings
            if (embd.data && t_embd && n_outputs > 0) {
                ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
                GGML_ASSERT(backend_embd != nullptr);

                switch (cparams.pooling_type) {
                    case LLAMA_POOLING_TYPE_NONE:
                        {
                            // extract token embeddings
                            GGML_ASSERT(embd.data != nullptr);
                            const uint32_t n_embd_out = hparams.n_embd_out();
                            float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                            if (n_outputs) {
                                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                                GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_MEAN:
                    case LLAMA_POOLING_TYPE_CLS:
                    case LLAMA_POOLING_TYPE_LAST:
                        {
                            // extract sequence embeddings (cleared before processing each batch)
                            auto & embd_seq_out = embd_seq;

                            // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                            // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                            const uint32_t n_embd_out = hparams.n_embd_out();

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_embd_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_RANK:
                        {
                            // extract the rerank score - n_cls_out floats per sequence
                            auto & embd_seq_out = embd_seq;

                            const uint32_t n_cls_out = hparams.n_cls_out;

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_cls_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_UNSPECIFIED:
                        {
                            GGML_ABORT("unknown pooling type");
                        }
                }
            }

            if (embd_nextn.data && t_h_nextn) {
                const size_t n_rows = cparams.embeddings_nextn_masked ? n_outputs : ubatch.n_tokens;
                const size_t row_offset = cparams.embeddings_nextn_masked ? n_outputs_prev : n_tokens_prev;
                if (n_rows > 0) {
                    const size_t n_embd_h = hparams.n_embd_h();
                    GGML_ASSERT((row_offset + n_rows) * n_embd_h <= embd_nextn.size);
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);
                    ggml_backend_tensor_get_async(
                        backend_h, t_h_nextn, embd_nextn.data + row_offset * n_embd_h,
                        0, n_rows * n_embd_h * sizeof(float));
                }
            }

            // Copy backend sampling output if this ubatch produced any sampling tensors.
            if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
                const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
                const auto stride = n_vocab;

                // async copy the sampling data from the backend to the host
                copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

                copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
                copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
                copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
            }

            n_outputs_prev += n_outputs;
            n_tokens_prev  += ubatch.n_tokens;
        } while (mctx->next());

        if (!refit) {
            break;
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    if (batch_inp.n_tokens > 1 && !cpu_sink_decode_active &&
            !(model.expert_homes() && model.expert_homes()->all_held())) {
        if (prefill_phase_active && n_outputs > 0) {
            // Defer page-cache advice past token-0 sampling/flush when the caller manages explicit
            // prefill_done / request_end phase transitions (server-context, decode-probe).
            drop_expert_mmap_pages_pending = true;
        } else {
            model.drop_expert_mmap_pages_after_prompt();
        }
    }
    // Outside an explicit multi-batch prefill phase, flush & evict immediately when n_outputs == 0
    // so standalone callers leave zero dirty SSD KV pages behind. Inside prefill_phase_active,
    // leave the final ubatch's dirty spans (~1 ubatch) for the next decode() pass's kv_stream
    // worker to flush off-thread overlapped with early GPU splits (drained on final synchronize(),
    // scheduler drop, tier move, or prefill_phase exit).
    if (n_outputs == 0 && !prefill_phase_active && batch_inp.n_tokens >= 1 &&
            kv_spilled_layers > 0 && kv_spill_budget &&
            llama_kv_cache::has_ssd_backing_for_budget(kv_spill_budget.get())) {
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
            kv_pass_in_flight.store(false, std::memory_order_release);
        }
        finish_ssd_kv_pass(/*allow_defer=*/false);
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs, uint32_t n_tokens) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits = true;
    bool has_embd   = cparams.embeddings;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }


    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size = has_logits ? n_vocab*n_outputs_max : 0;
    embd.size   = has_embd ? n_embd_out*n_outputs_max : 0;
    // the masked rows are the outputs', else every row of a batch
    embd_nextn.size = cparams.embeddings_nextn ? (size_t) hparams.n_embd_h() *
        (cparams.embeddings_nextn_masked ? (size_t) n_outputs_max : (size_t) n_batch) : 0;

    // Layer captures include all rows of this batch, including rows without logits.
    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_tokens;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    // Token-only backend samplers (e.g. a single +greedy argmax chain) never transfer per-vocab
    // logits, probs, or candidates, so reserve only the 4-byte sampled token per output row.
    const bool has_sampling            = !sampling.samplers.empty();
    const bool has_sampling_candidates = has_sampling && !samplers_are_token_only(sampling.samplers);
    if (has_sampling) {
        if (has_sampling_candidates) {
            backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
            backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
        } else {
            backend_token_count = n_outputs_max;                    // sampled token only
        }
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                        backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();
            host_note_memory_change();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        auto admitted = host_take(new_size);
        if (!admitted) {
            LLAMA_LOG_ERROR("%s: output buffer host budget refused: %s\n", __func__, admitted.error.c_str());
            return 0;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
        admitted.value.commit();
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = cparams.embeddings_nextn ?
        buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{
                (float *) (base + offset), (size_t) n_embd * n_tokens};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = {nullptr, 0};
        }
    }

    if (has_sampling) {
        if (has_sampling_candidates) {
            sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
            offset += sampling.logits.size * sizeof(float);

            sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
            offset += sampling.probs.size * sizeof(float);

            sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
            offset += sampling.candidates.size * sizeof(llama_token);

            // The count vectors keep track of the actual number of logits/probs/candidates
            // copied from the backend for each output row.
            sampling.logits_count.assign(n_outputs_max, 0);
            sampling.probs_count.assign(n_outputs_max, 0);
            sampling.candidates_count.assign(n_outputs_max, 0);
        } else {
            sampling.logits     = {nullptr, 0};
            sampling.probs      = {nullptr, 0};
            sampling.candidates = {nullptr, 0};

            sampling.logits_count.clear();
            sampling.probs_count.clear();
            sampling.candidates_count.clear();
        }

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    return n_outputs_max;
}

void llama_context::extract_layer_inputs(
        const llm_graph_result * res, const llama_ubatch & ubatch, size_t token_offset) {
    const size_t n_tokens = ubatch.n_tokens;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        GGML_ASSERT(embd_layer_inp[il].has_data());
        ggml_tensor * tensor = res->get_layer_inp((int) il);
        GGML_ASSERT(tensor != nullptr);
        GGML_ASSERT(n_tokens > 0 && ggml_nbytes(tensor) % n_tokens == 0);

        const size_t row_bytes = ggml_nbytes(tensor) / n_tokens;
        const size_t dst_cap_bytes = embd_layer_inp[il].size * sizeof(float);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), tensor);
        GGML_ASSERT(backend != nullptr);

        if (ubatch.batch_idx == nullptr) {
            const size_t dst_offset = token_offset * row_bytes;
            GGML_ASSERT(dst_offset + ggml_nbytes(tensor) <= dst_cap_bytes);
            ggml_backend_tensor_get_async(
                backend, tensor, (uint8_t *) embd_layer_inp[il].data + dst_offset, 0, ggml_nbytes(tensor));
            continue;
        }

        // Write each ubatch row directly to its original batch index, coalescing contiguous runs
        // so single-sequence and already-ordered batches issue one async transfer while reordered
        // multi-sequence ubatches preserve row order for all tokens (including rows without logits).
        size_t src_row = 0;
        while (src_row < n_tokens) {
            const int32_t dst_start = ubatch.batch_idx[src_row];
            GGML_ASSERT(dst_start >= 0);
            size_t run = 1;
            while (src_row + run < n_tokens &&
                   ubatch.batch_idx[src_row + run] == dst_start + (int32_t) run) {
                ++run;
            }
            const size_t dst_offset = (size_t) dst_start * row_bytes;
            const size_t src_offset = src_row * row_bytes;
            const size_t copy_bytes = run * row_bytes;
            GGML_ASSERT(dst_offset + copy_bytes <= dst_cap_bytes);
            ggml_backend_tensor_get_async(
                backend, tensor, (uint8_t *) embd_layer_inp[il].data + dst_offset, src_offset, copy_bytes);
            src_row += run;
        }
    }
}

void llama_context::output_reorder() {
    const uint64_t n_vocab = model.vocab.n_tokens();
    const uint64_t n_embd  = model.hparams.n_embd;

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd; k++) {
                std::swap(embd.data[i0*n_embd + k], embd.data[i1*n_embd + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            const uint64_t n_embd_h = model.hparams.n_embd_h();
            for (uint64_t k = 0; k < n_embd_h; ++k) {
                std::swap(embd_nextn.data[i0*n_embd_h + k], embd_nextn.data[i1*n_embd_h + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.sampled.size > 0);

            if (sampling.logits.size > 0) {
                assert(sampling.logits_count.size() > 0);
                for (uint64_t k = 0; k < n_vocab; ++k) {
                    std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
                }
                std::swap(sampling.logits_count[i0], sampling.logits_count[i1]);
            }

            if (sampling.probs.size > 0) {
                assert(sampling.probs_count.size() > 0);
                for (uint64_t k = 0; k < n_vocab; ++k) {
                    std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
                }
                std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
            }

            if (sampling.candidates.size > 0) {
                assert(sampling.candidates_count.size() > 0);
                for (uint64_t k = 0; k < n_vocab; ++k) {
                    std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
                }
                std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
            }

            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint64_t llama_context::inkling2_rel_bias_budget_bytes() const {
    if (inkling2_rel_bias_budget_override > 0) {
        return inkling2_rel_bias_budget_override;
    }
    if (inkling2_rel_bias_budget_cached > 0) {
        return inkling2_rel_bias_budget_cached;
    }
    bool     has_host_room = false;
    uint64_t host_room     = 0;
    if (ssd_runtime && ssd_runtime->host) {
        const auto measured = ssd_runtime->host->measure(0);
        if (measured) {
            has_host_room = true;
            host_room     = measured.value.envelope_surplus();
        }
    }
    if (!has_host_room && backend_cpu) {
        if (ggml_backend_dev_t cpu_dev = ggml_backend_get_device(backend_cpu)) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(cpu_dev, &free_b, &total_b);
            if (total_b > 0) {
                has_host_room = true;
                host_room     = uint64_t(total_b);
            }
        }
    }
    bool     has_dev_total   = false;
    uint64_t min_dev_total   = 0;
    uint64_t min_max_buf     = 0;
    bool     has_non_host    = false;
    bool     any_shared_host = false;
    const auto update_max_buf = [&](size_t limit) {
        if (limit > 0 && limit < SIZE_MAX) {
            min_max_buf = min_max_buf == 0 ? uint64_t(limit) : std::min(min_max_buf, uint64_t(limit));
        }
    };
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (i < backend_buft.size() && ggml_backend_buft_is_host(backend_buft[i])) {
            continue;
        }
        has_non_host = true;
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        if (dev) {
            if (ssd::gpu::shares_host_memory(dev)) {
                any_shared_host = true;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            if (total_b > 0) {
                min_dev_total = has_dev_total ? std::min(min_dev_total, uint64_t(total_b)) : uint64_t(total_b);
                has_dev_total = true;
            }
            update_max_buf(ggml_backend_dev_shader_tensor_limit(dev));
        }
        if (i < backend_buft.size() && backend_buft[i]) {
            update_max_buf(ggml_backend_buft_get_max_size(backend_buft[i]));
        }
    }
    bool     has_binding_mem = false;
    uint64_t binding_mem     = 0;
    if (!has_non_host) {
        has_binding_mem = has_host_room;
        binding_mem     = host_room;
        for (size_t i = 0; i < backend_buft.size(); ++i) {
            if (backend_buft[i]) {
                update_max_buf(ggml_backend_buft_get_max_size(backend_buft[i]));
            }
        }
    } else {
        has_binding_mem = has_dev_total;
        binding_mem     = min_dev_total;
        if (any_shared_host && has_host_room) {
            binding_mem     = has_binding_mem ? std::min(binding_mem, host_room) : host_room;
            has_binding_mem = true;
        }
    }
    inkling2_rel_bias_budget_cached = llama_inkling2_rel_bias_budget_for_memory(has_binding_mem, binding_mem, min_max_buf);
    return inkling2_rel_bias_budget_cached;
}

void llama_context::set_inkling2_rel_bias_budget_for_test(uint64_t bytes) {
    inkling2_rel_bias_budget_override = bytes;
    inkling2_rel_bias_budget_cached   = 0;
    clear_gf_cache();
    sched_need_reserve = true;
    sched_reserve();
}

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    if (model.arch == LLM_ARCH_NEMOCHONK) {
        // the delta net runs ssm_householder_count steps a token: the unfused chunk loop scales with the steps
        if (cparams.fused_gdn_ch && !cparams.auto_fgdn) {
            return std::max<uint32_t>(1024u, 64u * model.n_tensors());
        }
        return std::max<uint32_t>(n_tokens * model.hparams.ssm_householder_count * 40, 64u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT || model.arch == LLM_ARCH_RAON1_MINI) {
        if (cparams.fused_gdn_ch && !cparams.auto_fgdn) {
            return std::max<uint32_t>(1024u, 64u * model.n_tensors());
        }
        return std::max<uint32_t>(n_tokens * 40, 64u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_KIMI_K3 ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_CLOVER_MOE ||
        model.arch == LLM_ARCH_QWEN4EXP) {
        // Fused chunked Gated Delta Net builds O(1) graph nodes per layer regardless of n_tokens; only the
        // unfused chunk loop scales linearly with n_tokens.
        const uint64_t min_nodes = std::max<uint64_t>(1024u, 32ull * model.n_tensors());
        const uint64_t base = (cparams.fused_gdn_ch && !cparams.auto_fgdn)
                ? min_nodes
                : std::max<uint64_t>(uint64_t(n_tokens) * 40ull, min_nodes);
        uint64_t total = base;
        if (model.arch == LLM_ARCH_QWEN4EXP) {
            // QSA indexer query tiling unrolls O(n_tokens / n_tile) tensors per QSA layer even when GDN is fused.
            uint64_t  n_kv        = sched_reserve_n_ctx ? uint64_t(sched_reserve_n_ctx) : uint64_t(cparams.n_ctx);
            ggml_type type_k_idx  = GGML_TYPE_F16;
            ggml_type type_k_attn = GGML_TYPE_F16;
            ggml_type type_v_attn = GGML_TYPE_F16;
            if (const auto * mem_idx = dynamic_cast<const llama_memory_hybrid_idx *>(memory.get())) {
                const auto * kv_idx  = mem_idx->get_mem_idx();
                const auto * kv_attn = mem_idx->get_mem_attn();
                if (kv_idx) {
                    n_kv = std::max<uint64_t>(n_kv, kv_idx->get_size());
                }
                for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
                    if (!model.hparams.is_recurrent(il) && model.hparams.dsv4_compress_ratios[il] > 0) {
                        if (kv_idx) {
                            if (const ggml_tensor * ks = kv_idx->get_k_storage(il)) {
                                type_k_idx = ks->type;
                            }
                        }
                        if (kv_attn) {
                            if (const ggml_tensor * ka = kv_attn->get_k_storage(il)) {
                                type_k_attn = ka->type;
                            }
                            if (const ggml_tensor * va = kv_attn->get_v_storage(il)) {
                                type_v_attn = va->type;
                            }
                        }
                        break;
                    }
                }
            }
            if (sched_reserve_n_ctx > 0 && n_kv < cparams.n_ctx) {
                n_kv = std::min<uint64_t>(cparams.n_ctx, GGML_PAD(n_kv, uint64_t(llama_kv_cache::n_grow_default)));
            }
            total += llama_qwen4exp_qsa_extra_nodes(
                    model, cparams, n_tokens, n_kv, type_k_idx, type_k_attn, type_v_attn, backend_cpu);
        }
        return uint32_t(std::min<uint64_t>(total, UINT32_MAX));
    }
    if (model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_HY_V4_FLASH) {
        // same bound upstream uses for DeepSeek-V4 / DeepSeek-V4.1
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_METIS16) {
        const uint32_t n_pass = std::max<uint32_t>(1u, model.hparams.metis_n_pass);
        return std::max<uint32_t>(1024u, 32u * model.n_tensors() * n_pass);
    }
    if (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) {
        // matches upstream graph_nodes_per_tensor() == 32, plus tiled relative-bias attention nodes
        uint64_t total = std::max<uint64_t>(1024u, 32ull * model.n_tensors());
        uint64_t n_kv_full = sched_reserve_n_ctx ? uint64_t(sched_reserve_n_ctx) : uint64_t(cparams.n_ctx);
        uint64_t n_kv_swa  = n_kv_full;
        if (const auto * mem_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get())) {
            if (const auto * attn = mem_iswa->get_mem_attn()) {
                if (const auto * base = attn->get_base()) {
                    n_kv_full = std::max<uint64_t>(n_kv_full, base->get_size());
                }
                if (const auto * swa = attn->get_swa()) {
                    n_kv_swa = std::min<uint64_t>(std::max<uint64_t>(n_kv_full, swa->get_size()), swa->get_size_max());
                }
            }
        }
        if (sched_reserve_n_ctx > 0 && n_kv_full < cparams.n_ctx) {
            n_kv_full = std::min<uint64_t>(cparams.n_ctx, GGML_PAD(n_kv_full, uint64_t(llama_kv_cache::n_grow_default)));
            n_kv_swa  = std::min<uint64_t>(n_kv_swa, n_kv_full);
        }
        const uint64_t budget_bytes = inkling2_rel_bias_budget_bytes();
        for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
            const int64_t n_head_q = int64_t(model.hparams.n_head(il));
            const int64_t n_kv = int64_t(model.hparams.is_swa(il) ? n_kv_swa : n_kv_full);
            const int64_t q_tile = llama_inkling2_rel_bias_q_tile(n_kv, n_head_q, int64_t(n_tokens), budget_bytes);
            if (q_tile > 0 && q_tile < int64_t(n_tokens)) {
                // Upper bound on extra tensors per tiled layer in llm_graph_context::build_attn():
                //   per layer outside loop: permute + cont of bias table (2 tensors)
                //   per tile: 4 views (q_t, bias_table_t, idxs_t, mask_t)
                //           + up to 4 alignment conts when a view offset is not 256-byte aligned
                //           + 4 bias expansion ops (get_rows, reshape_4d, permute, cont)
                //           + up to 3 mask ops (f32 cast, add_inplace, f16 FA cast)
                //           + up to 15 build_attn_mha ops (view_4d + 3 permute + up to 11 non-FA/softcap/v_trans ops)
                //           + 1 concat_tree reduction node (n_tiles - 1 concats total)
                //   = 31 <= 32 per tile, plus 2 <= 16 layer-level headroom.
                const uint64_t n_tiles = (uint64_t(n_tokens) + uint64_t(q_tile) - 1ull) / uint64_t(q_tile);
                total += n_tiles * 32ull + 16ull;
            }
        }
        return uint32_t(std::min<uint64_t>(total, UINT32_MAX));
    }
    if (model.arch == LLM_ARCH_HY_V4 ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_XING4_0) {
        // matches upstream graph_nodes_per_tensor() == 32
        return std::max<uint32_t>(1024u, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_DFLASH) {
        // DFlash2 convolutions/selector and DSpark unrolled Markov steps add shape/loop nodes per block position.
        const uint32_t scale = std::max<uint32_t>(1u, model.hparams.dflash_block_size / 8u);
        return std::max<uint32_t>(4096u, 16u * model.n_tensors() * scale);
    }
    uint32_t res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

// Whether the scheduler runs node on the CPU or a CPU accelerator (BLAS).
static bool llama_sched_runs_on_host(ggml_backend_sched_t sched, ggml_tensor * node) {
    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, node);
    if (!backend) {
        return false;
    }
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(ggml_backend_get_device(backend));
    return type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

// Whether node (or its view source) is a shrinking row gather over a host-mapped SSD KV cache,
// which ggml_backend_sched_backend_id_from_cur intentionally places on the host.
static bool llama_is_spilled_kv_gather(const ggml_tensor * node) {
    const ggml_tensor * base = node && node->view_src ? node->view_src : node;
    return base && base->op == GGML_OP_GET_ROWS && base->src[0] != nullptr &&
        ggml_backend_tensor_is_ssd_kv(base->src[0]) &&
        ggml_nbytes(base) < ggml_nbytes(base->src[0]);
}

void llama_context::clear_decode_gpu_nodes() {
    decode_gpu_nodes.clear();
    decode_gpu_nodes_valid = false;
}

void llama_context::record_decode_gpu_nodes(ggml_cgraph * graph) {
    if (decode_gpu_nodes_valid || mtp_draft || !graph || !sched) {
        return;
    }
    std::unordered_set<std::string> gpu, host;
    const int n_nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (llama_node_name_is_given(node->name)) {
            (llama_sched_runs_on_host(sched.get(), node) ? host : gpu).insert(node->name);
        }
    }
    for (const auto & name : host) {
        gpu.erase(name);
    }
    decode_gpu_nodes = std::move(gpu);
    decode_gpu_nodes_valid = true;
}

void llama_context::refresh_decode_gpu_nodes(uint32_t n_seqs, const llama_memory_context_i * mctx) {
    if (!cpu_sink_runtime || decode_gpu_nodes_valid || mtp_draft || !sched || n_seqs == 0) {
        return;
    }
    struct restore_outputs {
        uint32_t & target;
        const uint32_t previous;
        ~restore_outputs() { target = previous; }
    } restore { this->n_outputs, this->n_outputs };
    this->n_outputs = n_seqs;

    ggml_backend_sched_ssd_set_dense_decode(
        sched.get(),
        !dense_gpu_phase_gate_enabled || !dense_gpu_prefill_phase_active);
    ggml_backend_sched_reset(sched.get());

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch_tg = balloc.ubatch_reserve(1, n_seqs);
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch_tg.n_seq_id[i] = 1;
        ubatch_tg.seq_id[i] = &seq_ids[i];
        ubatch_tg.output[i] = true;
    }

    auto * res = gf_res_reserve.get();
    const auto gparams = graph_params(res, ubatch_tg, mctx, LLM_GRAPH_TYPE_DEFAULT);
    res->reset();
    ggml_cgraph * gf_tg = model.build_graph(gparams);
    if (gf_tg) {
        std::vector<size_t> required(backend_ptrs.size(), 0);
        if (ggml_backend_sched_prepare_graph(sched.get(), gf_tg, required.data())) {
            record_decode_gpu_nodes(gf_tg);
        }
        ggml_backend_sched_reset(sched.get());
    }
    res->reset();
}

bool llama_context::reserve_compute_graph(ggml_cgraph * graph, bool prefill, const std::function<void()> & admitted,
        uint32_t pass_tokens, const llm_graph_result * pass_graph) {
    last_reserve_refused_cpu_fallback = false;
    if (!cpu_sink_runtime) {
        if (admitted) { admitted(); }
        return ggml_backend_sched_reserve(sched.get(), graph);
    }
    const bool refit_before_evict = prefill_refit_protects_homes(prefill, pass_tokens) ||
        kv_pinned_tuner_reserving_alt;
    struct reserve_guard {
        bool & active;
        bool & refit_protect;
        bool prev_refit_protect;
        reserve_guard(bool & a, bool & rp, bool protect) : active(a), refit_protect(rp), prev_refit_protect(rp) {
            active = true;
            refit_protect = protect;
        }
        ~reserve_guard() {
            active = false;
            refit_protect = prev_refit_protect;
        }
    } reserve_active{in_reserve_compute_graph, in_refittable_prefill_reserve, refit_before_evict};
    const uint64_t homes_gen_before = expert_homes_generation();
    ggml_backend_sched_set_auto_reserve(sched.get(), false);
    ggml_backend_sched_set_host_prefault(sched.get(), llama_host_page_size());
    std::vector<size_t> required(backend_ptrs.size(), 0);
    // A GPU backend refuses an op whose tensors outgrow what its kernels address. Where the op writes into that GPU's
    // own buffer (a state cache), it cannot move: the scheduler cannot place the graph, and the graph is refused here.
    if (!ggml_backend_sched_prepare_graph(sched.get(), graph, required.data())) { return false; }
    // Elsewhere the scheduler runs such an op on the CPU: for a long prompt in one ubatch, minutes a layer. So a
    // prompt's graph runs on the GPU what the decode graph runs there; one that would not is refused as well. A graph
    // refused either way is one that gets no memory: the batch is split again (prefill_refit) into ubatches whose ops
    // stay where decode runs them. A node is the same op in both graphs by the name the model gave it; ggml's names
    // for unnamed nodes are their positions, which in the other graph are other ops.
    if (!prefill) {
        record_decode_gpu_nodes(graph);
    } else if (!decode_gpu_nodes.empty()) {
        int moved = 0;
        const char * first = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * node = ggml_graph_node(graph, i);
            if (llama_node_name_is_given(node->name) && decode_gpu_nodes.count(node->name) &&
                    llama_sched_runs_on_host(sched.get(), node) && !llama_is_spilled_kv_gather(node)) {
                first = first ? first : node->name;
                ++moved;
            }
        }
        if (moved) {
            LLAMA_LOG_WARN("%s: the prompt graph would run %d nodes on the CPU that decode runs on the GPU, the first %s\n",
                __func__, moved, first);
            last_reserve_refused_cpu_fallback = true;
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    // A prompt pass's executors take memory of their own besides the graph's (the CUDA tier's batched engine: input and
    // accumulator rows for each token). It is held now, with the tier still able to give blocks back, so the ubatch is
    // sized for both; taken at the pass's first layer, after the graph took what was free, it could find nothing left.
    // A pass that cannot have it refuses the graph, and the prompt takes a smaller ubatch (prefill_refit).
    // Skip when every routed layer in this pass runs natively on the GPU (no CPU-sink nodes).
    const bool has_sink_nodes = !pass_graph || !pass_graph->cpu_sink_nodes.empty();
    const bool want_pass = prefill && pass_tokens > 1 && has_sink_nodes;
    const bool want_workspace = prefill && pass_tokens > 1 && pass_graph && !pass_graph->cpu_sink_nodes.empty();
    bool pass_reserved = false;
    bool workspace_reserved = false;
    ggml_backend_dev_t failed_pass_dev = nullptr;
    auto rollback_pass = [&]() {
        if (workspace_reserved) {
            cpu_sink_runtime->release_workspace();
            workspace_reserved = false;
        }
        if (pass_reserved) {
            llama_prefill_rollback_pass(failed_pass_dev, last_prefill_refit_failure.limiting_keep,
                    [&]() { cpu_sink_runtime->release_pass(); });
            pass_reserved = false;
        }
    };
    uint64_t host_bytes = 0, device_bytes = 0;
    bool any_existing_realloc = false;
    std::map<ggml_backend_dev_t, uint64_t> shared_bytes; // the growth on each device that shares the host's memory
    std::map<ggml_backend_dev_t, uint64_t> device_growth;
    std::map<ggml_backend_dev_t, uint64_t> device_required;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        const bool host = ggml_backend_buft_is_host(backend_buft[i]);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        if (!host && dev && required[i] > 0) {
            device_required[dev] += required[i];
        }
        const size_t cur_size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        const bool needs_realloc = required[i] > cur_size ||
            ggml_backend_sched_prepared_needs_realloc(sched.get(), backend_ptrs[i]);
        if (needs_realloc) {
            if (cur_size > 0) {
                any_existing_realloc = true;
            }
            auto & bytes = host ? host_bytes : device_bytes;
            if (required[i] > UINT64_MAX - bytes) {
                rollback_pass();
                ggml_backend_sched_reset(sched.get());
                return false;
            }
            bytes += required[i];
            if (!host && dev) {
                device_growth[dev] += required[i];
                if (ssd::gpu::shares_host_memory(dev)) {
                    shared_bytes[dev] += required[i];
                }
            }
        }
    }
    if (any_existing_realloc) {
        // Reserve below will release an undersized buffer. Invalidate learning before that known free.
        host_note_memory_change();
    }
    const uint64_t pages = prefill ? llama_host_gather_bytes(graph, llama_host_page_size(),
        [&](const ggml_tensor * tensor) { return model.file_mapped(tensor); }) : UINT64_MAX;
    ssd::host::allocation_ticket room_ticket;
    // A Vulkan iGPU without a resident tier has no tier blocks to reclaim. Account for
    // its pass buffers and check the heap before evicting RAM experts for a graph that
    // may need a smaller batch. Other tiers need the host reclaim before reserve_pass.
    bool check_heap_first = false;
    if (want_workspace && refit_before_evict && shared_bytes.size() == 1 && device_growth.size() == 1) {
        const auto dev = shared_bytes.begin()->first;
        const char * name = ggml_backend_dev_name(dev);
        check_heap_first = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU &&
            name && std::strncmp(name, "Vulkan", 6) == 0 && cpu_sink_runtime->has_active_sink() &&
            cpu_sink_runtime->tier_device_bytes_for(nullptr) == 0;
    }
    const auto take_graph_room = [&](const char * caller) {
        if (host_bytes > 0 || device_bytes > 0 || pages != UINT64_MAX) {
            auto room = cpu_sink_runtime->primary().take_room(host_bytes, device_bytes, pages);
            if (!room) {
                const auto & observed = room.value.observation();
                LLAMA_LOG_ERROR("%s: host budget refused the graph's %.1f MiB on the host and %.1f MiB on devices (%.1f MiB short "
                        "of the limits, %.1f MiB left in the envelope): %s\n", caller, host_bytes/1048576.0,
                        device_bytes/1048576.0, observed.limits_shortage/1048576.0, observed.cgroup_surplus/1048576.0,
                        room.error.c_str());
                rollback_pass();
                ggml_backend_sched_reset(sched.get());
                return false;
            }
            room_ticket = std::move(room.value);
        }
        if (expert_homes_generation() != homes_gen_before) {
            // Rebuild so evicted layers route via cpu_sink.
            room_ticket.cancel();
            rollback_pass();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
        return true;
    };
    if (!check_heap_first && !take_graph_room(__func__)) {
        return false;
    }
    if (want_pass) {
        if (backend_cpu) {
            sync_cpu_sink_layer_priority();
            cpu_sink_runtime->prepare_graph(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)));
        }
        if (!cpu_sink_runtime->reserve_pass(pass_tokens)) {
            room_ticket.cancel();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
        pass_reserved = true;
        if (expert_homes_generation() != homes_gen_before) {
            room_ticket.cancel();
            rollback_pass();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    // A device that shares the host's memory has a limit of its own beside the host's: Metal keeps at most its
    // recommended working set resident, and past it a command buffer fails when it runs, though the allocation went
    // through. Check what the device reports free after the GPU tier has given back any reclaimable blocks.
    // If homed layers occupy the working set, give back tail layers and rebuild. Discrete allocations can fail below.
    const uint64_t gpu_reserve = ssd_runtime ? ssd_runtime->services.gpu_reserve_bytes : 0;
    auto record_device_failure = [&](const std::map<ggml_backend_dev_t, uint64_t> & demands) {
        if (!prefill || pass_tokens <= 1 || demands.empty()) {
            return;
        }
        prefill_refit_failure fail;
        fail.failed_ubatch = pass_tokens;
        for (const auto & [d, need] : demands) {
            if (need == 0) {
                continue;
            }
            const double bpt = double(need) / double(pass_tokens);
            if (bpt > fail.max_bytes_per_tok) {
                fail.max_bytes_per_tok = bpt;
            }
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            if (t == 0) {
                continue;
            }
            if (f > t) { f = 0; }
            const uint64_t rt_headroom = ssd::gpu::shares_host_memory(d)
                ? std::min<uint64_t>(512ULL << 20, t / 16)
                : 0;
            const uint64_t k = gpu_reserve > UINT64_MAX - rt_headroom
                ? UINT64_MAX
                : gpu_reserve + rt_headroom;
            const uint64_t av = f > k ? f - k : 0;
            const double ratio = double(av) / double(need);
            if (!fail.valid || ratio < fail.min_avail_ratio) {
                fail.valid           = true;
                fail.avail_bytes     = av;
                fail.needed_bytes    = need;
                fail.min_avail_ratio = ratio;
                fail.limiting_dev    = d;
                fail.limiting_keep   = k;
            }
        }
        if (fail.valid) {
            last_prefill_refit_failure = fail;
            failed_pass_dev = fail.limiting_dev;
            if (pass_tokens >= 256 && fail.limiting_dev != nullptr && fail.needed_bytes > 0) {
                prefill_memo.valid         = true;
                prefill_memo.bytes_per_tok = double(fail.needed_bytes) / double(pass_tokens);
                prefill_memo.sample_ubatch = pass_tokens;
                prefill_memo.mem_gen       = memory ? memory->get_generation() : 0;
                prefill_memo.homes_gen     = expert_homes_generation();
                prefill_memo.dev           = fail.limiting_dev;
                prefill_memo.keep_bytes    = fail.limiting_keep;
            }
        }
    };
    for (const auto & [dev, bytes] : shared_bytes) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && free > total) { free = 0; }
        // Keep runtime headroom inside a unified-memory GPU's working set (such as Metal's
        // recommendedMaxWorkingSetSize) for command buffers, residency sets, and in-flight
        // host-memory imports so execution cannot hit command-buffer OOM.
        const uint64_t runtime_headroom = (prefill && total > 0)
            ? std::min<uint64_t>(512ULL << 20, total / 16)
            : 0;
        const uint64_t keep = gpu_reserve > UINT64_MAX - runtime_headroom
            ? UINT64_MAX
            : gpu_reserve + runtime_headroom;
        uint64_t avail = free > keep ? free - keep : 0;
        if (total > 0 && bytes > avail) {
            if (cpu_sink_runtime->has_active_sink()) {
                cpu_sink_runtime->release_host_imports();
                ggml_backend_dev_memory(dev, &free, &total);
                if (total > 0 && free > total) { free = 0; }
                avail = free > keep ? free - keep : 0;
                if (bytes <= avail) {
                    continue;
                }
            }
            if (!refit_before_evict &&
                    give_expert_layers(dev, size_t(std::min<uint64_t>(bytes - avail, SIZE_MAX)))) {
                sync_cpu_sink_layer_priority();
                room_ticket.cancel();
                rollback_pass();
                ggml_backend_sched_reset(sched.get());
                return false;
            }
            record_device_failure(shared_bytes);
            LLAMA_LOG_ERROR("%s: %s refused: the graph needs %.1f MiB more of it, %.1f of %.1f MiB are free (keeping %.1f MiB headroom)\n",
                __func__, ggml_backend_dev_name(dev), bytes / 1048576.0, free / 1048576.0, total / 1048576.0, keep / 1048576.0);
            room_ticket.cancel();
            rollback_pass();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    if (check_heap_first && !take_graph_room(__func__)) {
        return false;
    }
    // Reserve the pass's CPU workspace while room_ticket is still pending and before ggml_backend_sched_reserve_prepared
    // allocates/faults compute buffers: the host arbiter then prices the graph compute buffers and CPU workspace
    // together without double-counting, avoids overcommitting unified memory against lazily-faulted GPU compute buffers,
    // and refuses an oversized pass before touching compute allocations or starting input prefetches.
    GGML_ASSERT(!prefill || pass_tokens <= 1 || pass_graph);
    if (want_workspace) {
        if (!cpu_sink_runtime->reserve_workspace(pass_tokens, pass_graph->cpu_sink_nodes)) {
            room_ticket.cancel();
            rollback_pass();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
        workspace_reserved = true;
        if (expert_homes_generation() != homes_gen_before) {
            room_ticket.cancel();
            rollback_pass();
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    // the room is taken, the pages the graph gathers among it: what reads them may start
    if (admitted) { admitted(); }
    if (!ggml_backend_sched_reserve_prepared(sched.get(), graph)) {
        record_device_failure(device_growth);
        if (!refit_before_evict) {
            bool evicted = false;
            // First evict only the actual free-memory deficit on devices short of their compute
            // buffer growth so needing e.g. 600 MiB with 376 MiB free evicts 1 layer instead of 2.
            for (const auto & [dev, need] : device_growth) {
                if (need == 0) {
                    continue;
                }
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                if (total > 0) {
                    if (free > total) { free = 0; }
                    if (need > free) {
                        const size_t deficit = size_t(std::min<uint64_t>(need - free, SIZE_MAX));
                        if (give_expert_layers(dev, deficit)) {
                            evicted = true;
                        }
                    }
                }
            }
            // Fall back to `need` when free >= need (e.g. fragmentation or total == 0).
            if (!evicted) {
                for (const auto & [dev, need] : device_growth) {
                    if (need > 0 && give_expert_layers(dev, size_t(std::min<uint64_t>(need, SIZE_MAX)))) {
                        evicted = true;
                    }
                }
            }
            if (!evicted && device_bytes > 0) {
                evicted = give_expert_layers(nullptr, size_t(std::min<uint64_t>(device_bytes, SIZE_MAX)));
            }
            // Handle zero-device_growth reserve failures (e.g. CUDA memory pool or cuBLAS/hipBLAS
            // handle creation failing while compute buffers themselves did not grow).
            if (!evicted) {
                llama_expert_homes * ehomes = model.expert_homes();
                if (ehomes && ehomes->held_bytes() > 0) {
                    evicted = give_expert_layers(
                        nullptr, std::max<size_t>(256ULL << 20, ehomes->largest_layer_bytes()));
                }
            }
            if (evicted) {
                sync_cpu_sink_layer_priority();
            }
        }
        room_ticket.cancel();
        rollback_pass();
        ggml_backend_sched_reset(sched.get());
        return false;
    }
    // New host COMPUTE chunks have already been touched by the allocator.
    room_ticket.commit();
    if (prefill && pass_tokens >= 256 && !device_required.empty()) {
        prefill_cost_memo memo;
        double worst_ratio = 0.0;
        for (const auto & [d, req] : device_required) {
            if (req == 0) {
                continue;
            }
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            if (t == 0) {
                continue;
            }
            if (f > t) { f = 0; }
            const uint64_t rt_headroom = ssd::gpu::shares_host_memory(d)
                ? std::min<uint64_t>(512ULL << 20, t / 16)
                : 0;
            const uint64_t k = gpu_reserve > UINT64_MAX - rt_headroom
                ? UINT64_MAX
                : gpu_reserve + rt_headroom;
            // After allocation succeeds, approximate pre-allocation headroom as free + req - keep.
            const uint64_t pre_free = f <= UINT64_MAX - req ? f + req : UINT64_MAX;
            const uint64_t av = pre_free > k ? pre_free - k : 0;
            const double ratio = av > 0 ? double(req) / double(av) : double(req);
            if (!memo.valid || ratio > worst_ratio) {
                worst_ratio        = ratio;
                memo.valid         = true;
                memo.bytes_per_tok = double(req) / double(pass_tokens);
                memo.sample_ubatch = pass_tokens;
                memo.mem_gen       = memory ? memory->get_generation() : 0;
                memo.homes_gen     = expert_homes_generation();
                memo.dev           = d;
                memo.keep_bytes    = k;
            }
        }
        if (memo.valid) {
            prefill_memo = memo;
        }
    }
    return true;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    last_reserve_refused_cpu_fallback = false;
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        n_outputs = std::max(n_outputs, n_tokens);

        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    const bool reserve_tg = n_tokens == n_seqs;
    ggml_backend_sched_ssd_set_dense_decode(
        sched.get(),
        !dense_gpu_phase_gate_enabled ||
            (!dense_gpu_prefill_phase_active && reserve_tg));
    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    gf_res_prev->reset();
    clear_gf_cache();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    struct restore_outputs {
        uint32_t & target;
        const uint32_t previous;
        ~restore_outputs() { target = previous; }
    } restore { this->n_outputs, this->n_outputs };

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = gf_res_reserve.get();
    ggml_cgraph * gf = nullptr;
    for (;;) {
        const uint64_t homes_gen = expert_homes_generation();
        if (!split_only && n_tokens > n_seqs && !cpu_sink_decode_active &&
                cpu_sink_runtime && !decode_gpu_nodes_valid && !mtp_draft) {
            refresh_decode_gpu_nodes(n_seqs, mctx);
            ggml_backend_sched_ssd_set_dense_decode(
                sched.get(),
                !dense_gpu_phase_gate_enabled ||
                    (!dense_gpu_prefill_phase_active && reserve_tg));
            ggml_backend_sched_reset(sched.get());
        }
        const auto gparams = graph_params(res, ubatch, mctx, LLM_GRAPH_TYPE_DEFAULT);

        res->reset();

        gf = model.build_graph(gparams);
        if (!gf) {
            return nullptr;
        }

        // initialize scheduler with the specified graph
        if (split_only) {
            if (sizes) {
                if (cpu_sink_runtime) { host_note_memory_change(); }
                ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
            } else {
                ggml_backend_sched_split_graph(sched.get(), gf);
            }
            break;
        }
        if (reserve_compute_graph(gf, n_tokens > n_seqs && !cpu_sink_decode_active, {},
                cpu_prefill_reserve_pending && !cpu_sink_decode_active ? n_tokens : 0, res)) {
            break;
        }
        if (expert_homes_generation() != homes_gen) {
            // Evicted held expert layers during reservation; rebuild so evicted layers route via cpu_sink.
            ggml_backend_sched_reset(sched.get());
            continue;
        }
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }
    // This independent measure graph is not executed. Keep its reservation,
    // then retire its prepared metadata before a real graph is built.
    if (!split_only && cpu_sink_runtime) { ggml_backend_sched_reset(sched.get()); }

    return gf;
}

std::string llama_dense_stream_meter::end(const ggml_backend_sched_ssd_copy_stats & now) {
    const uint64_t tensors = now.dense_tensors - start.dense_tensors;
    if (phase == nullptr || tensors == 0) {
        return {};
    }
    char line[256];
    snprintf(line, sizeof(line), "[dense_stream] phase=%s tokens=%" PRIu64 " tensors=%" PRIu64 " bytes=%" PRIu64
        " issue_us=%" PRIu64 " ahead=%" PRIu64,
        phase, tokens, tensors, now.dense_bytes - start.dense_bytes, now.dense_read_us - start.dense_read_us,
        now.dense_readahead - start.dense_readahead);
    return line;
}

bool llama_context::ssd_preload() {
    struct start_ple_warmer_guard {
        ssd::ple_warmer * warmer;
        ~start_ple_warmer_guard() {
            if (warmer) {
                warmer->start();
            }
        }
    } start_warmer { ple_warmer.get() };

    if (!cpu_sink_runtime || !cpu_sink_runtime->has_cache()) {
        return true;
    }
    // The load ends as a request's prefill does: in the decode phase, the graph reserved for one token. The caches
    // then fill the memory a request leaves them between its prefills, and each prefill takes back what its own
    // graph needs (it reserves the graph for its prompt; the GPU tier gives blocks back on demand). Left with the
    // graph the context was made with (the configured ubatch, 8192 tokens: 4.5 GB on an RTX 5090), the tier grew
    // into what was left of the card and kept the 2.3 GB a 4,104-token prompt's graph does not use free all
    // through the first prefill.
    if (!moe_prefill_phase_workspace(false, 0, 0)) {
        LLAMA_LOG_WARN("%s: the decode graph could not be reserved before the preload\n", __func__);
    }
    synchronize();
    if (model.expert_homes() && model.expert_homes()->all_held()) {
        return true;
    }
    sync_cpu_sink_layer_priority();
    std::string error;
    bool ok = false;
    {
        struct scoped_busy {
            std::atomic<bool> & flag;
            explicit scoped_busy(std::atomic<bool> & f) noexcept : flag(f) { flag.store(true, std::memory_order_release); }
            ~scoped_busy() { flag.store(false, std::memory_order_release); }
        } busy_guard { ssd_sink_pass_active };
        ok = cpu_sink_runtime->preload(error);
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: SSD expert preload failed: %s\n", __func__, error.c_str());
        return false;
    }
    return true;
}

double llama_context::ssd_sink_time_us() const {
    return cpu_sink_runtime ? cpu_sink_runtime->total_us() : 0.0;
}

bool llama_context::ssd_homes_status(llama_ssd_homes_status & out) const {
    const llama_expert_homes * homes = model.expert_homes();
    if (!homes || homes->empty()) {
        return false;
    }
    const int n_target = int(model.hparams.n_layer);
    const size_t target = homes->total_layers_before(n_target);
    const size_t held_target = homes->held_layers_before(n_target);
    out.held              = uint32_t(homes->held_layers());
    out.target            = uint32_t(target);
    out.total             = uint32_t(homes->total_layers());
    out.plain_target_fits = expert_homes_plain_target_fits && held_target < target;
    return true;
}

void llama_prefill_rollback_pass(ggml_backend_dev_t dev, uint64_t & keep, const std::function<void()> & release) {
    // The failed graph was priced with the pass held. Measure just its release so
    // the next probe still benefits from scheduler and cache reclamation.
    size_t before = 0, after = 0, total = 0;
    if (dev) { ggml_backend_dev_memory(dev, &before, &total); }
    release();
    if (total == 0 || before > total) { return; }
    ggml_backend_dev_memory(dev, &after, &total);
    if (after > before && after <= total) {
        keep += std::min<uint64_t>(after - before, UINT64_MAX - keep);
    }
}

uint32_t llama_prefill_estimate_ubatch(
        uint32_t failed_ubatch,
        uint32_t requested_tokens,
        uint32_t granularity,
        uint64_t avail_bytes,
        uint64_t needed_bytes,
        uint32_t align_step) {
    if (failed_ubatch <= 1 || needed_bytes == 0 || avail_bytes == 0) {
        return 0;
    }
    const uint64_t gran = std::max<uint32_t>(1u, granularity);
    const uint64_t step = align_step > 0
        ? ((std::max<uint64_t>(align_step, gran) + gran - 1) / gran) * gran
        : gran;
    const double ratio  = std::min<double>(1.0, double(avail_bytes) / double(needed_bytes));
    const double scaled = std::floor(0.95 * double(failed_ubatch) * ratio);
    if (!(scaled >= 1.0)) {
        return 0;
    }
    const uint32_t raw = std::min<uint32_t>(failed_ubatch - 1, uint32_t(scaled));
    if (raw < gran) {
        return 0;
    }
    uint32_t snapped = uint32_t((uint64_t(raw) / step) * step);
    if (snapped == 0) {
        snapped = uint32_t((uint64_t(raw) / gran) * gran);
    }
    if (requested_tokens > 0) {
        const uint64_t chunk_align = ((std::max<uint64_t>(64u, gran) + gran - 1) / gran) * gran;
        const uint32_t k_min = (requested_tokens + raw - 1) / raw;
        for (uint32_t k = k_min; k <= k_min + 1; ++k) {
            if (k == 0) {
                continue;
            }
            const uint32_t per_chunk = (requested_tokens + k - 1) / k;
            const uint64_t aligned64 = ((uint64_t(per_chunk) + chunk_align - 1) / chunk_align) * chunk_align;
            if (aligned64 >= gran && aligned64 <= raw && aligned64 < failed_ubatch) {
                const uint32_t boundary = uint32_t(aligned64);
                const uint32_t chunks_b = (requested_tokens + boundary - 1) / boundary;
                const uint32_t chunks_s = snapped > 0
                    ? (requested_tokens + snapped - 1) / snapped
                    : UINT32_MAX;
                const bool crosses_floor =
                    snapped > LLAMA_PREFILL_REFIT_HOMES_FLOOR &&
                    boundary <= LLAMA_PREFILL_REFIT_HOMES_FLOOR;
                if (chunks_b < chunks_s || (chunks_b == chunks_s && !crosses_floor)) {
                    return boundary;
                }
                break;
            }
        }
    }
    return snapped;
}

uint32_t llama_prefill_ubatch_search(
        uint32_t target,
        uint32_t granularity,
        const std::function<bool(uint32_t)> & reserve,
        const llama_prefill_ubatch_hint & hint) {
    if (!hint.target_already_failed && reserve(target)) {
        return target;
    }
    const uint32_t min_step = hint.min_step > 0 ? hint.min_step : 256u;
    const uint32_t step = std::min<uint32_t>(std::max<uint32_t>(min_step, granularity), std::max<uint32_t>(1, target / 2));
    // the largest size in (0, target) that reserve accepts, and the smallest it refused
    uint32_t lo = 0, found = 0, failed = target;
    // whether the last reserve was the one of found: a refused probe after it left no graph
    bool holds_found = false;
    // If the real graph keeps refusing successful stand-ins, free bytes measured
    // before or after releasing one can be wildly misleading. Halve and recheck.
    if (hint.repeated_refit && target / 2 >= step && step % std::max(1u, granularity) == 0) {
        const uint32_t half = (target / 2 / step) * step;
        if (reserve(half)) {
            return half;
        }
        failed = half;
    }
    // A smaller measured estimate can still fit, even below the binary search step.
    if (hint.initial_probe > 0 && hint.initial_probe < failed) {
        const uint32_t p = hint.initial_probe;
        if (reserve(p)) {
            return p;
        }
        failed = p;
        // One gentle step-down before binary search halves from 0, preferring a balanced chunk boundary
        // of equal or lower chunk count (without crossing the homes-protection floor).
        const uint64_t gran = std::max<uint32_t>(1u, granularity);
        uint32_t p2 = p > step ? uint32_t((uint64_t(p - step) / gran) * gran) : 0;
        if (hint.requested_tokens > 0 && p > 0) {
            const uint64_t chunk_align = ((std::max<uint64_t>(64u, gran) + gran - 1) / gran) * gran;
            const uint32_t k_next = (hint.requested_tokens + p - 1) / p + 1;
            const uint32_t per = (hint.requested_tokens + k_next - 1) / k_next;
            const uint64_t aligned64 = ((uint64_t(per) + chunk_align - 1) / chunk_align) * chunk_align;
            if (aligned64 >= gran && aligned64 < failed) {
                const uint32_t b = uint32_t(aligned64);
                const uint32_t chunks_b  = (hint.requested_tokens + b - 1) / b;
                const uint32_t chunks_p2 = p2 > 0 ? (hint.requested_tokens + p2 - 1) / p2 : UINT32_MAX;
                const bool crosses_floor =
                    p2 > LLAMA_PREFILL_REFIT_HOMES_FLOOR &&
                    b <= LLAMA_PREFILL_REFIT_HOMES_FLOOR;
                if (chunks_b < chunks_p2 || (chunks_b == chunks_p2 && !crosses_floor)) {
                    p2 = b;
                }
            }
        }
        if (p2 > 0 && p2 < failed) {
            if (reserve(p2)) {
                return p2;
            }
            failed = p2;
        }
    }
    uint32_t recheck_failures = 0;
    for (;;) {
        while (failed > lo + step) {
            uint32_t probe = lo + (failed - lo) / 2;
            probe = std::max(lo + step, probe - probe % step);
            if (probe >= failed) { break; }
            holds_found = reserve(probe);
            if (holds_found) {
                lo = found = probe;
                if (recheck_failures >= 2) {
                    // Under continuous external memory pressure, stop climbing after repeated re-check
                    // failures and keep the first lower probe that holds a valid reservation.
                    return found;
                }
            } else {
                failed = probe;
            }
        }
        if (!found) {
            break;
        }
        if (holds_found || reserve(found)) {
            return found;
        }
        // Live OS/device memory is non-monotonic: if re-reserving `found` fails, treat it as a new
        // upper bound and search downward rather than aborting immediately.
        ++recheck_failures;
        failed = found;
        lo = 0;
        found = 0;
        holds_found = false;
    }
    if (failed > 1 && reserve(1)) {
        return 1;
    }
    return 0;
}

uint32_t llama_prefill_ubatch_search(uint32_t target, uint32_t granularity, const std::function<bool(uint32_t)> & reserve) {
    return llama_prefill_ubatch_search(target, granularity, reserve, llama_prefill_ubatch_hint{});
}

uint32_t llama_prefill_target_ubatch(
        uint32_t prefill_tokens,
        uint32_t configured_ubatch,
        uint32_t granularity,
        bool causal_attn,
        size_t unheld_routed_layers) {
    const uint64_t step = std::max<uint32_t>(1u, granularity);
    const uint64_t requested = prefill_tokens ? prefill_tokens : configured_ubatch;
    const uint64_t rounded = ((requested + step - 1) / step) * step;
    uint64_t bound = configured_ubatch;
    if (causal_attn && unheld_routed_layers == 0 && bound > LLAMA_PREFILL_RESIDENT_UBATCH_CAP) {
        const uint64_t cap = std::max<uint64_t>(
            step, (uint64_t(LLAMA_PREFILL_RESIDENT_UBATCH_CAP) / step) * step);
        bound = std::min<uint64_t>(bound, cap);
    }
    return std::max<uint32_t>(1u, uint32_t(std::min<uint64_t>(bound, rounded)));
}

bool llama_prefill_refit_protects_homes(
        bool prefill,
        bool actual_shape_active,
        bool reserve_pending,
        bool causal_attn,
        uint32_t ubatch_tokens,
        size_t held_expert_bytes) {
    return prefill && actual_shape_active && reserve_pending && causal_attn &&
        held_expert_bytes > 0 && ubatch_tokens > LLAMA_PREFILL_REFIT_HOMES_FLOOR;
}

static void llama_set_spilled_kv_cpu_decode_log_costs(
        const void * ctx_key,
        const llm_spilled_kv_cpu_decode_costs & costs);

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    llm_graph_params params = {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cpu_sink_decode =*/ cpu_sink_enabled && cpu_sink_decode_active,
        /*.cpu_sink_prefill =*/ cpu_sink_enabled && !cpu_sink_decode_active,
        /*.cpu_sink_prefill_hint =*/ cpu_prefill_hint,
        /*.cpu_sink_runtime =*/ cpu_sink_runtime.get(),
        /*.expert_homes =*/ cpu_sink_enabled ? model.expert_homes() : nullptr,
        /*.expert_homes_gen =*/ cpu_sink_enabled ? expert_homes_generation() : 0,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.n_ctx_reserve =*/ sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx,
    };
    params.mtp_h = (gtype == LLM_GRAPH_TYPE_DECODER_MTP ||
            model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) ? &mtp_h : nullptr;
    params.mtp_argmax = (gtype == LLM_GRAPH_TYPE_DECODER_MTP && mtp_argmax);
    params.ple_reader = ple_reader.get();
    params.model = &model;
    params.inkling2_rel_bias_budget_bytes =
        (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP)
            ? inkling2_rel_bias_budget_bytes()
            : 0;
    if (ssd_runtime) {
        if (const auto * costs = ssd_runtime->settings.costs()) {
            const auto lookup = [&](const char * key) -> double {
                const auto it = costs->find(key);
                return it != costs->end() ? it->second : 0.0;
            };
            params.kv_cpu_decode_costs.link_gbps     = lookup("link_gbps");
            params.kv_cpu_decode_costs.pageable_gbps = lookup("pageable_gbps");
            params.kv_cpu_decode_costs.dram_gbps     = lookup("dram_gbps");
            params.kv_cpu_decode_costs.cpu_fixed_us  = lookup("cpu_fixed_us");
        }
    }
    params.kv_cpu_decode_costs.pinned_override = kv_pinned_tuner.active_override();
    llama_set_spilled_kv_cpu_decode_log_costs(this, params.kv_cpu_decode_costs);
    return params;
}

namespace {
struct llama_spilled_kv_log_shape {
    int    cpu_fa        = -1;
    int    total_fa      = -1;
    int    ssd_stream_fa = -1;
    size_t last_bytes    = 0;
};

struct llama_spilled_kv_log_state {
    uint64_t last_uid = 0;
    std::vector<llama_spilled_kv_log_shape> shapes;
    bool     has_costs = false;
    llm_spilled_kv_cpu_decode_costs costs = {};
};

struct llama_spilled_kv_log_registry {
    std::mutex mtx;
    std::unordered_map<const void *, llama_spilled_kv_log_state> states;
};

llama_spilled_kv_log_registry & spilled_kv_log_registry() {
    static llama_spilled_kv_log_registry reg;
    return reg;
}
} // namespace

static void llama_set_spilled_kv_cpu_decode_log_costs(
        const void * ctx_key,
        const llm_spilled_kv_cpu_decode_costs & costs) {
    auto & reg = spilled_kv_log_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    if (reg.states.size() > 64 && reg.states.find(ctx_key) == reg.states.end()) {
        reg.states.clear();
    }
    auto & st = reg.states[ctx_key];
    if (!st.has_costs || st.costs != costs) {
        st.costs     = costs;
        st.has_costs = true;
        st.last_uid  = 0;
        st.shapes.clear();
    }
}

static void llama_log_spilled_kv_cpu_decode_attn(
        const void * ctx_key,
        ggml_backend_sched_t sched,
        ggml_backend_t backend_cpu,
        ggml_cgraph * gf,
        const llm_spilled_kv_cpu_decode_costs * explicit_costs = nullptr) {
    if (!gf || !sched || !backend_cpu) {
        return;
    }
    auto & reg = spilled_kv_log_registry();
    {
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.states.find(ctx_key);
        if (it != reg.states.end() && gf->uid != 0 && it->second.last_uid == gf->uid) {
            return;
        }
    }

    int n_spilled_fa = 0;
    int n_cpu_fa     = 0;
    size_t avoided_bytes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (!node || node->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        const bool is_spilled =
            (node->src[1] && ggml_backend_tensor_is_ssd_kv(node->src[1])) &&
            (node->src[2] && ggml_backend_tensor_is_ssd_kv(node->src[2]));
        if (!is_spilled) {
            continue;
        }
        if (ggml_backend_sched_kv_has_direct_stream(sched, node->src[1]) ||
            ggml_backend_sched_kv_has_direct_stream(sched, node->src[2])) {
            continue;
        }
        ++n_spilled_fa;
        if (ggml_backend_sched_get_tensor_backend(sched, node) == backend_cpu) {
            ++n_cpu_fa;
            avoided_bytes += llm_spilled_kv_active_bytes_fa(node);
        }
    }
    // ggml_backend_sched_split_graph rewrites GPU-placed FA nodes' K/V srcs to device copy tensors,
    // clearing SSD_KV buffer usage on src[1]/[2]; include the pre-split spilled FA counts.
    n_spilled_fa = std::max(n_spilled_fa, llm_graph_result::spilled_fa_count(gf));
    const int n_ssd_stream_fa = llm_graph_result::ssd_stream_fa_count(gf);

    bool should_log = false;
    bool adaptive = false;
    llm_spilled_kv_cpu_decode_costs active_costs = {};
    {
        std::lock_guard<std::mutex> lock(reg.mtx);
        if (reg.states.size() > 64 && reg.states.find(ctx_key) == reg.states.end()) {
            reg.states.clear();
        }
        auto & st = reg.states[ctx_key];
        if (explicit_costs != nullptr) {
            active_costs = *explicit_costs;
        } else if (st.has_costs) {
            active_costs = st.costs;
        }
        adaptive = llm_spilled_kv_cpu_decode_is_adaptive(active_costs);
        st.last_uid = gf->uid;
        // Track distinct (cpu_fa, total_fa, ssd_stream_fa) tuples so alternating target and
        // embedded MTP draft graphs on the same context do not re-log on every decode token.
        llama_spilled_kv_log_shape * found = nullptr;
        for (auto & sh : st.shapes) {
            if (sh.cpu_fa == n_cpu_fa && sh.total_fa == n_spilled_fa && sh.ssd_stream_fa == n_ssd_stream_fa) {
                found = &sh;
                break;
            }
        }
        const bool has_pinned_override = active_costs.pinned_override != LLM_SPILLED_KV_ROUTE_AUTO;
        const bool want_log_shape =
            (n_cpu_fa > 0) ||
            (n_ssd_stream_fa > 0) ||
            ((adaptive || has_pinned_override) && n_spilled_fa > 0);
        if (want_log_shape) {
            if (!found) {
                if (st.shapes.size() >= 16) {
                    st.shapes.clear();
                }
                st.shapes.push_back({ n_cpu_fa, n_spilled_fa, n_ssd_stream_fa, avoided_bytes });
                should_log = true;
            } else if (n_cpu_fa > 0) {
                const size_t prev = found->last_bytes;
                const size_t delta = avoided_bytes > prev ? avoided_bytes - prev : prev - avoided_bytes;
                if (prev == 0 || avoided_bytes >= prev * 2 || delta >= (64ULL << 20)) {
                    found->last_bytes = avoided_bytes;
                    should_log = true;
                }
            }
        } else if (!st.shapes.empty() && n_spilled_fa == 0 && n_ssd_stream_fa == 0) {
            st.shapes.clear();
        }
    }
    if (should_log) {
        const char * route_suffix =
            active_costs.pinned_override == LLM_SPILLED_KV_ROUTE_FORCE_GPU ? " pinned_route=gpu" :
            active_costs.pinned_override == LLM_SPILLED_KV_ROUTE_FORCE_CPU ? " pinned_route=cpu" : "";
        if (adaptive) {
            const bool has_link = llm_spilled_kv_pos_finite(active_costs.link_gbps);
            const bool has_page = llm_spilled_kv_pos_finite(active_costs.pageable_gbps);
            char page_buf[40] = {};
            if (has_link && has_page) {
                std::snprintf(page_buf, sizeof(page_buf), " pageable_gbps=%.1f", active_costs.pageable_gbps);
            }
            if (n_ssd_stream_fa > 0) {
                LLAMA_LOG_INFO("[ssd_kv_attn] cpu_decode_layers=%d/%d ssd_stream_layers=%d avoided_pcie_h2d=%.1f MiB/tok mode=adaptive %s=%.1f%s dram_gbps=%.1f%s\n",
                    n_cpu_fa, n_spilled_fa, n_ssd_stream_fa, avoided_bytes / 1048576.0,
                    has_link ? "link_gbps" : "pageable_gbps",
                    has_link ? active_costs.link_gbps : active_costs.pageable_gbps,
                    page_buf,
                    active_costs.dram_gbps,
                    route_suffix);
            } else {
                LLAMA_LOG_INFO("[ssd_kv_attn] cpu_decode_layers=%d/%d avoided_pcie_h2d=%.1f MiB/tok mode=adaptive %s=%.1f%s dram_gbps=%.1f%s\n",
                    n_cpu_fa, n_spilled_fa, avoided_bytes / 1048576.0,
                    has_link ? "link_gbps" : "pageable_gbps",
                    has_link ? active_costs.link_gbps : active_costs.pageable_gbps,
                    page_buf,
                    active_costs.dram_gbps,
                    route_suffix);
            }
        } else if (n_ssd_stream_fa > 0) {
            LLAMA_LOG_INFO("[ssd_kv_attn] cpu_decode_layers=%d/%d ssd_stream_layers=%d avoided_pcie_h2d=%.1f MiB/tok%s\n",
                n_cpu_fa, n_spilled_fa, n_ssd_stream_fa, avoided_bytes / 1048576.0, route_suffix);
        } else {
            LLAMA_LOG_INFO("[ssd_kv_attn] cpu_decode_layers=%d/%d avoided_pcie_h2d=%.1f MiB/tok%s\n",
                n_cpu_fa, n_spilled_fa, avoided_bytes / 1048576.0, route_suffix);
        }
    }
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
            llama_memory_context_i * mctx) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // The CPU threads of a graph with sink nodes are the compute participants
    // of their calls; the executor they join exists before the graph runs.
    struct scoped_sink_pass {
        std::atomic<bool> * flag = nullptr;
        scoped_sink_pass(std::atomic<bool> * f, bool active) noexcept : flag(active ? f : nullptr) {
            if (flag) { flag->store(true, std::memory_order_release); }
        }
        ~scoped_sink_pass() {
            if (flag) { flag->store(false, std::memory_order_release); }
        }
    };
    const bool has_sink_nodes = gf_res_prev && gf_res_prev->get_gf() == gf && !gf_res_prev->cpu_sink_nodes.empty();
    const scoped_sink_pass sink_pass_guard(&ssd_sink_pass_active, has_sink_nodes && cpu_sink_runtime != nullptr);
    if (has_sink_nodes) {
        GGML_ASSERT(cpu_sink_runtime && backend_cpu);
        try {
            sync_cpu_sink_layer_priority();
            cpu_sink_runtime->prepare_graph(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)));
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: %s; no fallback\n", __func__, e.what());
            return GGML_STATUS_FAILED;
        }
        // Decode runs on the pool's threads that the machine's other work leaves a CPU each; the others wait.
        if (!batched) { n_threads = cpu_sink_runtime->primary().decode_threads(n_threads); }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    if (ssd_runtime && !ssd_runtime->diagnostics.good()) {
        LLAMA_LOG_ERROR("%s: context telemetry previously failed\n", __func__);
        return GGML_STATUS_FAILED;
    }
    if (kv_spilled_layers && !batched && backend_cpu != nullptr && sched != nullptr) {
        llama_log_spilled_kv_cpu_decode_attn(this, sched.get(), backend_cpu, gf);
    }
    const bool graph_profile = ssd_runtime && ssd_runtime->diagnostics.profile_enabled();
    const int64_t t_submit_start_us = graph_profile ? ggml_time_us() : 0;
    kv_pinned_probe_armed = false;
    if (batched || prefill_phase_active || cur_ubatch_tokens > 1) {
        kv_pinned_tuner.reset_monitor_window();
    } else if (kv_spilled_layers > 0 && !mtp_draft &&
            cur_ubatch_tokens == 1 && gf_res_prev && gf_res_prev->get_gf() == gf) {
        if (gf_res_prev->n_ssd_stream_fa > 0) {
            // Keep pinned layers off kv_stream while NVMe Direct I/O saturates the stream worker.
            if (kv_pinned_tuner.invalidate()) {
                kv_pinned_tuner_flip_pending = true;
            }
        } else if (gf_res_prev->n_pinned_fa > 0) {
            const bool step_pinned_on_cpu = (gf_res_prev->n_pinned_cpu_fa * 2 >= gf_res_prev->n_pinned_fa);
            const int64_t now_us = kv_pinned_tuner.needs_timestamp() ? ggml_time_us() : 0;
            bool reset_override = false;
            if (kv_pinned_tuner.prepare_step(
                    gf_res_prev->n_pinned_fa, gf_res_prev->pinned_fa_bytes, step_pinned_on_cpu,
                    &reset_override, now_us)) {
                kv_pinned_probe_armed    = true;
                kv_pinned_probe_start_us = (now_us > 0) ? now_us : ggml_time_us();
            }
            if (reset_override) {
                kv_pinned_tuner_flip_pending = true;
            }
        }
    }
    ggml_backend_sched_ssd_set_profile_phase(sched.get(), batched ? 1 : 2);
    if (mctx) { mctx->submit_precompute(); }
    kv_pass_in_flight.store(true, std::memory_order_release);
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    ggml_backend_sched_ssd_set_profile_phase(sched.get(), 0);
    if (status != GGML_STATUS_SUCCESS) {
        kv_pinned_probe_armed = false;
    }
    if (graph_profile) {
        const auto published = ssd_runtime->diagnostics.graph(true,
            uint64_t(ggml_time_us() - t_submit_start_us), 0, status);
        if (!published) {
            ggml_backend_sched_synchronize(sched.get());
            kv_pass_in_flight.store(false, std::memory_order_release);
            LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str());
            return GGML_STATUS_FAILED;
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        if (status == GGML_STATUS_ABORTED) {
            LLAMA_LOG_DEBUG("%s: ggml_backend_sched_graph_compute_async aborted\n", __func__);
        } else {
            LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
        }
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // Spilled tensors live in host mappings. Stage their readers back to the
        // model layer's original device instead of moving attention to the CPU, while
        // leaving shrinking SSD_KV row gathers and CPU-native 1-token decode FlashAttention
        // on the host.
        if (kv_spilled_layers && cparams.offload_kqv && il >= 0 && !cur->view_src &&
                !llama_is_spilled_kv_gather(cur)) {
            const bool keep_cpu_spilled_attn =
                (cur->op == GGML_OP_FLASH_ATTN_EXT || cur->op == GGML_OP_CPY) &&
                backend_cpu != nullptr &&
                ggml_backend_sched_get_tensor_backend(sched.get(), cur) == backend_cpu &&
                model.dev_layer(il) != nullptr &&
                !ssd::gpu::shares_host_memory(model.dev_layer(il));
            if (!keep_cpu_spilled_attn) {
                const auto reads_spilled_src = [](const ggml_tensor * src) {
                    if (ggml_backend_tensor_is_ssd_kv(src)) {
                        return true;
                    }
                    const ggml_tensor * base = src && src->view_src ? src->view_src : src;
                    return base && base->op == GGML_OP_CUSTOM &&
                        std::any_of(std::begin(base->src), std::end(base->src), ggml_backend_tensor_is_ssd_kv);
                };
                const bool reads_spill = std::any_of(std::begin(cur->src), std::end(cur->src), reads_spilled_src);
                if (reads_spill) {
                    for (const auto & backend : backends) {
                        if (ggml_backend_get_device(backend.get()) == model.dev_layer(il) &&
                                ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                            break;
                        }
                    }
                }
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy() = default;

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(const ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    size_t size_written = 0;
};

class llama_io_write_buffer : public llama_io_write_i {
public:
    llama_io_write_buffer(
            uint8_t * p, size_t len, const std::vector<ggml_backend_ptr> * backends = nullptr)
        : ptr(p), buf_size(len), backends(backends) {}

    ~llama_io_write_buffer() {
        flush();
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        // Batch non-host D2H transfers asynchronously into the pre-sized contiguous output buffer
        // and synchronize each touched backend once in flush(), eliminating per-tensor sync stalls.
        ggml_backend_t async_backend = find_async_backend(tensor, size);
        if (async_backend != nullptr) {
            ggml_backend_tensor_get_async(async_backend, tensor, ptr, offset, size);
            if (std::find(touched_backends.begin(), touched_backends.end(), async_backend) == touched_backends.end()) {
                touched_backends.push_back(async_backend);
            }
        } else {
            ggml_backend_tensor_get(tensor, ptr, offset, size);
        }
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void flush() {
        for (ggml_backend_t backend : touched_backends) {
            ggml_backend_synchronize(backend);
        }
        touched_backends.clear();
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    ggml_backend_t find_async_backend(const ggml_tensor * tensor, size_t size) const {
        if (size == 0 || backends == nullptr || tensor == nullptr || tensor->view_src != nullptr) {
            return nullptr;
        }
        ggml_backend_buffer_t buf = tensor->buffer;
        if (buf == nullptr || ggml_backend_buffer_is_host(buf)) {
            return nullptr;
        }
        const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        for (const auto & b : *backends) {
            ggml_backend_t backend = b.get();
            if (backend != nullptr && ggml_backend_get_default_buffer_type(backend) == buft) {
                return backend;
            }
        }
        return nullptr;
    }

    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    const std::vector<ggml_backend_ptr> * backends = nullptr;
    std::vector<ggml_backend_t> touched_backends;
};

class llama_io_read_buffer : public llama_io_read_i {
public:
    llama_io_read_buffer(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    const uint8_t * read(size_t size) override {
        const uint8_t * base_ptr = ptr;
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
        return base_ptr;
    }

    void read_to(void * dst, size_t size) override {
        memcpy(dst, read(size), size);
    }

    void skip(size_t size) override {
        if (size > 0) {
            (void) read(size);
        }
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read_to(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    void skip(size_t size) override {
        if (size == 0) {
            return;
        }
        const size_t pos = file->tell();
        const size_t total = file->size();
        if (pos > total || size > total - pos) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        file->seek(size, SEEK_CUR);
        size_read += size;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

// streams to and from a FILE * the caller positioned, e.g. inside a container file of its own
class llama_io_write_stdio : public llama_io_write_i {
public:
    llama_io_write_stdio(FILE * fp) : fp(fp) {}

    void write(const void * src, size_t size) override {
        if (size > 0 && std::fwrite(src, 1, size, fp) != size) {
            throw std::runtime_error("failed to write state");
        }
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    FILE * fp;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_stdio : public llama_io_read_i {
public:
    llama_io_read_stdio(FILE * fp) : fp(fp) {}

    void read_to(void * dst, size_t size) override {
        if (size > 0 && std::fread(dst, 1, size, fp) != size) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    void skip(size_t size) override {
        if (size == 0) {
            return;
        }
        if (size > 1) {
            const size_t step = size - 1;
            if (step > size_t(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("cannot seek in state");
            }
#if defined(_WIN32)
            const int rc = _fseeki64(fp, static_cast<int64_t>(step), SEEK_CUR);
#else
            const int rc = fseeko(fp, static_cast<off_t>(step), SEEK_CUR);
#endif
            if (rc != 0) {
                throw std::runtime_error("cannot seek in state");
            }
        }
        uint8_t tail = 0;
        if (std::fread(&tail, 1, 1, fp) != 1) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        size_read += size;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    FILE * fp;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io;
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_buffer io(dst, size, &backends);
    try {
        const size_t n = state_write_data(io);
        io.flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_buffer io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    llama_io_write_buffer io(dst, size, &backends);
    try {
        const size_t n = state_seq_write_data(io, seq_id, flags);
        io.flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    llama_io_read_buffer io(src, size);
    try {
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

uint32_t llama_context::state_seq_at_align() {
    return memory ? memory->state_write_at_align() : 0;
}

bool llama_context::state_seq_can_keep_at() const {
    return memory && memory->state_can_keep_at();
}

bool llama_context::state_seq_keep_at(llama_seq_id seq_id, int32_t n_tokens) {
    return memory && n_tokens > 0 && memory->state_keep_at(seq_id, n_tokens);
}

bool llama_context::state_seq_can_save_at(llama_seq_id seq_id, int32_t n_tokens) {
    return n_tokens < 0 || (memory && memory->state_can_write_at(seq_id, n_tokens));
}

llama_pos llama_context::state_seq_pos_min_at(llama_seq_id seq_id, int32_t n_tokens) {
    return memory ? memory->state_pos_min_at(seq_id, n_tokens) : n_tokens - 1;
}

size_t llama_context::state_seq_get_size_at(llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags, n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_at(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_buffer io(dst, size, &backends);
    try {
        const size_t n = state_seq_write_data(io, seq_id, flags, n_tokens);
        io.flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_fwrite_at(llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_stdio io(fp);
    try {
        return state_seq_write_data(io, seq_id, flags, n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error writing state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_fread(llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags) {
    llama_io_read_stdio io(fp);
    try {
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error reading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    GGML_UNUSED(seq_id);

    if (memory) {
        if (n_tokens < 0) {
            memory->state_write(io, seq_id, flags);
        } else {
            memory->state_write_at(io, seq_id, flags, n_tokens);
        }
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        const auto refusals = n_state_resource_refusals;
        try {
            memory->state_read(io, seq_id, flags);
            // Transient commit refusals rescued by reactive layer spill are not final restore refusals.
            n_state_resource_refusals = refusals;
        } catch (const llama_state_capacity_error &) {
            // Device budget refusals are already counted by the commit callback.
            if (n_state_resource_refusals == refusals) {
                ++n_state_resource_refusals;
            }
            throw;
        }
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all, n_tokens_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = gf_res_prev.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

            res->reset();
            clear_gf_cache();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.ssd_options                 =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    char ssd_environment_error[1024] = {};
    if (!llama_ssd_check_environment(ssd_environment_error, sizeof(ssd_environment_error))) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, ssd_environment_error);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
            LLAMA_LOG_ERROR("%s: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

bool llama_ssd_prefill_phase(llama_context * ctx, bool active,
        uint32_t prompt_tokens, uint32_t prefill_tokens) {
    try { return ctx && ctx->moe_prefill_phase_workspace(active, prompt_tokens, prefill_tokens); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD phase transition failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD phase transition failed\n"); }
    return false;
}

uint32_t llama_ssd_prefill_begin_batch(llama_context * ctx, uint32_t prompt_tokens, uint32_t prefill_tokens,
        uint32_t max_batch_tokens) {
    if (!ctx || !max_batch_tokens || !prefill_tokens || prefill_tokens > prompt_tokens) { return 0; }
    uint32_t limit = std::min({ctx->n_batch(), prefill_tokens, max_batch_tokens});
    try { return ctx->moe_prefill_phase_workspace(true, prompt_tokens, prefill_tokens, &limit) ? limit : 0; }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD prefill admission failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD prefill admission failed\n"); }
    return 0;
}

uint32_t llama_ssd_active_ubatch_tokens(const llama_context * ctx) {
    return ctx ? ctx->active_ubatch_tokens() : 0;
}

bool llama_ssd_preload(llama_context * ctx) {
    try { return ctx && ctx->ssd_preload(); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD expert preload failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD expert preload failed\n"); }
    return false;
}

double llama_ssd_sink_time_us(const llama_context * ctx) {
    try { return ctx ? ctx->ssd_sink_time_us() : 0.0; }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD sink time failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD sink time failed\n"); }
    return 0.0;
}

bool llama_ssd_homes_status_get(const llama_context * ctx, llama_ssd_homes_status * out) {
    if (!ctx || !out) {
        return false;
    }
    try { return ctx->ssd_homes_status(*out); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD homes status failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD homes status failed\n"); }
    return false;
}

bool llama_ssd_reclaim_device_homes(llama_context * ctx, size_t bytes) {
    if (!ctx) {
        return false;
    }
    try { return ctx->reclaim_device_homes(bytes); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD device home reclaim failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD device home reclaim failed\n"); }
    return false;
}

uint64_t llama_ssd_backend_graph_captures(const llama_context * ctx) {
    if (!ctx) {
        return 0;
    }
    try { return ctx->backend_graph_captures(); }
    catch (...) { return 0; }
}

uint64_t llama_ssd_state_resource_refusals(const llama_context * ctx) {
    return ctx ? ctx->state_resource_refusals() : 0;
}

llama_ssd_state_admission llama_ssd_state_admit(llama_context * ctx, llama_seq_id dest, FILE * file,
                                              const uint8_t * bytes, size_t size, llama_state_seq_flags flags) {
    if (!ctx || !ctx->get_memory() || dest < 0 || uint32_t(dest) >= ctx->n_seq_max() ||
        ((file == nullptr) == (bytes == nullptr)) || !size) {
        return LLAMA_SSD_STATE_INVALID;
    }
    try {
        llama_state_rows rows;
        llama_state_format_reader io(file, size, bytes, &rows);
        ctx->get_memory()->state_check(io, flags);
        if (io.n_bytes() != size) {
            return LLAMA_SSD_STATE_INVALID;
        }
        const auto refusals = ctx->state_resource_refusals();
        try {
            ctx->get_memory()->state_admit(rows, dest);
            ctx->set_state_resource_refusals(refusals);
        } catch (const llama_state_capacity_error &) {
            if (ctx->state_resource_refusals() == refusals) {
                ctx->set_state_resource_refusals(refusals + 1);
            }
            throw;
        }
        return LLAMA_SSD_STATE_ADMITTED;
    } catch (const llama_state_capacity_error &) {
        return LLAMA_SSD_STATE_REFUSED;
    } catch (const std::exception &) {
        return LLAMA_SSD_STATE_INVALID;
    }
}

bool llama_ssd_state_admits_before_replace(const llama_context * ctx) {
    return ctx && dynamic_cast<llama_kv_cache *>(ctx->get_memory()) != nullptr;
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_eval_callback(llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    if (ctx) {
        ctx->set_eval_callback(cb_eval, cb_eval_user_data);
    }
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_cparams().causal_attn;
}

int32_t llama_rope_factors_long(const llama_context * ctx) {
    // Matches llama_model::get_rope_factors selection.
    const llama_model & model = ctx->get_model();
    for (const auto & layer : model.layers) {
        if (!layer.rope_freqs && (layer.rope_long || layer.rope_short)) {
            return ctx->get_cparams().n_ctx_seq > model.hparams.n_ctx_orig_yarn ? 1 : 0;
        }
    }
    return -1;
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();
    return ctx->get_embeddings_layer_inp(lid);
}

llama_context * llama_get_ctx_other(llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto * memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx->get_memory();
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

uint32_t llama_state_seq_at_align(llama_context * ctx) {
    return ctx->state_seq_at_align();
}

bool llama_state_seq_can_save_at(llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    return ctx->state_seq_can_save_at(seq_id, n_tokens);
}

bool llama_state_seq_can_keep_at(const llama_context * ctx) {
    return ctx && ctx->state_seq_can_keep_at();
}

bool llama_state_seq_prepare_keep(llama_context * ctx, llama_seq_id seq_id) {
    try { return ctx && ctx->get_memory() && ctx->get_memory()->state_prepare_keep(seq_id); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("Checkpoint allocation failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("Checkpoint allocation failed\n"); }
    return false;
}

bool llama_state_seq_keep_at(llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    return ctx->state_seq_keep_at(seq_id, n_tokens);
}

llama_pos llama_state_seq_pos_min_at(llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    return ctx->state_seq_pos_min_at(seq_id, n_tokens);
}

bool llama_host_reserve(llama_context * ctx, size_t bytes) {
    return ctx->host_reserve(bytes);
}

llama_ssd_host_reservation * llama_ssd_host_reserve(
        llama_context * ctx, size_t bytes, char * error, size_t size) {
    if (error && size) { error[0] = '\0'; }
    try {
        if (!ctx) { throw std::invalid_argument("host reservation requires a context"); }
        auto reservation = std::make_unique<llama_ssd_host_reservation>();
        auto granted = ctx->host_take(bytes);
        if (!granted) {
            if (error && size) { std::snprintf(error, size, "%s", granted.error.c_str()); }
            return nullptr;
        }
        reservation->ticket = std::move(granted.value);
        return reservation.release();
    } catch (const std::exception & exception) {
        if (error && size) { std::snprintf(error, size, "%s", exception.what()); }
    } catch (...) {
        if (error && size) { std::snprintf(error, size, "host reservation failed"); }
    }
    return nullptr;
}

void llama_ssd_host_reservation_finish(llama_ssd_host_reservation * reservation, bool materialized) {
    if (!reservation) { return; }
    if (materialized) { reservation->ticket.commit(); }
    else { reservation->ticket.cancel(); }
    delete reservation;
}

void llama_context::prefetch_next_tokens(
        const llama_token * prev_tokens, size_t n_prev,
        const llama_token * next_tokens, size_t n_next) {
    if (!ple_reader || ple_tok_region_idx == SIZE_MAX || !next_tokens || n_next == 0) {
        return;
    }
    const size_t rows_per_tok = model.ple_rows_per_token();
    if (rows_per_tok == 0 || n_next > SIZE_MAX / rows_per_tok) {
        return;
    }
    const size_t total_rows = n_next * rows_per_tok;
    constexpr size_t k_stack_rows = 64;
    int32_t stack_rows[k_stack_rows];
    std::vector<int32_t> heap_rows;
    int32_t * rows_ptr = stack_rows;
    if (total_rows > k_stack_rows) {
        heap_rows.resize(total_rows);
        rows_ptr = heap_rows.data();
    }
    const size_t written = model.compute_ple_rows_for_tokens(
        prev_tokens, n_prev, next_tokens, n_next, rows_ptr, total_rows);
    if (written == 0) {
        return;
    }
    if (!ple_reader->submit_async(ple_tok_region_idx, rows_ptr, written)) {
        model.prefetch_ple_rows(rows_ptr, written);
    }
}

void llama_ssd_host_note_memory_change(llama_context * ctx) {
    if (ctx) { ctx->host_note_memory_change(); }
}

void llama_ssd_prefetch_next_tokens(
        llama_context * ctx,
        const llama_token * prev_tokens, size_t n_prev,
        const llama_token * next_tokens, size_t n_next) {
    if (!ctx) { return; }
    try {
        ctx->prefetch_next_tokens(prev_tokens, n_prev, next_tokens, n_next);
    } catch (...) {
    }
}

size_t llama_state_seq_get_size_at(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    return ctx->state_seq_get_size_at(seq_id, flags, n_tokens);
}

size_t llama_state_seq_get_data_at(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    ctx->synchronize();

    return ctx->state_seq_get_data_at(seq_id, dst, size, flags, n_tokens);
}

size_t llama_state_seq_fwrite_at(llama_context * ctx, FILE * fp, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    ctx->synchronize();

    return ctx->state_seq_fwrite_at(seq_id, fp, flags, n_tokens);
}

bool llama_state_seq_file_compatible(const llama_context * ctx, FILE * fp, size_t size, llama_state_seq_flags flags) {
    if (!ctx || !ctx->get_memory() || !fp || !size) {
        return false;
    }
    try {
        llama_state_format_reader io(fp, size);
        ctx->get_memory()->state_check(io, flags);
        return io.n_bytes() == size;
    } catch (const std::exception &) {
        return false;
    }
}

size_t llama_state_seq_fread_ext(llama_context * ctx, FILE * fp, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_fread(seq_id, fp, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

void llama_context::discard_failed_graph() noexcept {
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_reset(sched.get());
    }
    if (gf_res_prev) { gf_res_prev->reset(); }
    clear_gf_cache();
    if (gf_res_reserve) { gf_res_reserve->reset(); }
    sched_need_reserve = true;
}

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    int ret = -3;
    try {
        ret = ctx->encode(batch);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int llama_context::decode_mtp(const llama_batch & batch_inp, const float * h) {
    const bool external_mtp = model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
    const bool has_inp = batch_inp.token != nullptr || (model.arch == LLM_ARCH_GEMMA4_ASSISTANT && batch_inp.embd != nullptr);
    if ((model.hparams.n_mtp == 0 && !external_mtp) || h == nullptr || !has_inp) {
        LLAMA_LOG_ERROR("%s: an MTP draft step needs a model with an MTP head, tokens and their hidden states\n", __func__);
        return -1;
    }
    if (external_mtp && batch_inp.n_tokens > (int32_t) cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: external MTP/EAGLE3 batch (%d) exceeds n_ubatch (%u)\n",
                __func__, batch_inp.n_tokens, cparams.n_ubatch);
        return -1;
    }
    mtp_h.assign(h, h + size_t(batch_inp.n_tokens) * model.hparams.n_embd_h());
    struct reset { bool & flag; ~reset() { flag = false; } } guard{mtp_draft};
    mtp_draft = true;
    return decode(batch_inp);
}

int llama_context::decode_mtp_argmax(const llama_batch & batch_inp, const float * h, llama_token * tokens_out) {
    const bool external_mtp = model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
    if ((model.hparams.n_mtp == 0 && !external_mtp) || h == nullptr || batch_inp.token == nullptr || tokens_out == nullptr) {
        LLAMA_LOG_ERROR("%s: an MTP argmax draft step needs a model with an MTP head, tokens, hidden states and output buffer\n", __func__);
        return -1;
    }
    if (external_mtp && batch_inp.n_tokens > (int32_t) cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: external MTP argmax batch (%d) exceeds n_ubatch (%u)\n",
                __func__, batch_inp.n_tokens, cparams.n_ubatch);
        return -1;
    }
    mtp_h.assign(h, h + size_t(batch_inp.n_tokens) * model.hparams.n_embd_h());
    struct reset {
        bool & draft;
        bool & argmax;
        ~reset() {
            draft  = false;
            argmax = false;
        }
    } guard{mtp_draft, mtp_argmax};
    mtp_draft  = true;
    mtp_argmax = true;
    const int ret = decode(batch_inp);
    if (ret != 0) {
        return ret;
    }
    synchronize();
    if (n_outputs > 0) {
        GGML_ASSERT(mtp_tokens.size() >= n_outputs);
        if (n_outputs > 1 && !output_swaps.empty()) {
            for (const auto & swap : output_swaps) {
                std::swap(mtp_tokens[swap.i0], mtp_tokens[swap.i1]);
            }
        }
        std::memcpy(tokens_out, mtp_tokens.data(), size_t(n_outputs) * sizeof(llama_token));
    }
    return 0;
}

bool llama_model_has_mtp(const llama_model * model) {
    return model->hparams.n_mtp > 0;
}

int32_t llama_model_n_embd_h(const llama_model * model) {
    return (int32_t) model->hparams.n_embd_h();
}

int32_t llama_decode_mtp(llama_context * ctx, llama_batch batch, const float * h) {
    int ret = -3;
    try {
        ret = ctx->decode_mtp(batch, h);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    return ret;
}

int32_t llama_decode_mtp_argmax(
        llama_context * ctx,
        llama_batch     batch,
        const float   * h,
        llama_token   * tokens_out) {
    int ret = -3;
    try {
        ret = ctx->decode_mtp_argmax(batch, h, tokens_out);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    int ret = -3;
    try {
        ret = ctx->decode(batch);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    if (ret != 0 && ret != 1 && ret != 2) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}
