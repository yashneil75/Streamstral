#include "ssd/cpu-prefill.h"
#include "ssd/cpu-sink-internal.h"
#include "ggml-ssd/platform/memory.h"
#include "../quants.h"
#include "../vec.h"
#include "../../ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using prefill_clock = std::chrono::steady_clock;
static double elapsed_us(prefill_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(prefill_clock::now() - start).count();
}

static void prefill_error(char * dst, size_t size, const char * message) {
    if (dst && size) { std::snprintf(dst, size, "%s", message); }
}

static bool prefill_activation_valid(const ssd_cpu_sink_activation * activation) {
    if (!activation || (activation->post_exp_norm &&
            (!std::isfinite(activation->post_exp_norm_eps) || activation->post_exp_norm_eps <= 0.0f))) { return false; }
    if (activation->kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR &&
            (activation->gate_bias != nullptr || activation->gate_scale != nullptr)) { return false; }
    if (activation->weight_before_ffn && (activation->post_exp_norm != nullptr ||
            activation->up_bias != nullptr || activation->gate_bias != nullptr ||
            activation->down_bias != nullptr)) { return false; }
    switch (activation->kind) {
        case SSD_CPU_SINK_ACTIVATION_SITU:
            return std::isfinite(activation->situ_beta) && activation->situ_beta > 0.0f &&
                std::isfinite(activation->situ_linear_beta);
        case SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP:
        case SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP:
            return !std::isnan(activation->swiglu_limit) && activation->swiglu_limit > 1e-6f;
        case SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_MOE:
            return std::isfinite(activation->swiglu_limit) && activation->swiglu_limit > 1e-6f;
        case SSD_CPU_SINK_ACTIVATION_RELU_SQR:
            return ssd_cpu_sink_relu_sqr_limit_valid(activation->swiglu_limit);
        case SSD_CPU_SINK_ACTIVATION_SWIGLU:
        case SSD_CPU_SINK_ACTIVATION_GEGLU:
        case SSD_CPU_SINK_ACTIVATION_REGLU:
            return true;
        default:
            return false;
    }
}

static void prefill_mxfp4_dot_pair(ggml_vec_dot_t dot, int n, float * out,
        const void * weights, const void * input0, const void * input1) {
#if defined(__x86_64__) || defined(_M_X64)
    (void) dot;
    ggml_vec_dot_mxfp4_q8_0_2x(n, out, weights, input0, input1);
#else
    dot(n, out + 0, 0, weights, 0, input0, 0, 1);
    dot(n, out + 1, 0, weights, 0, input1, 0, 1);
#endif
}

static void prefill_mxfp4_dot_quad(ggml_vec_dot_t dot, int n, float * out,
        const void * weights, const void * input0, const void * input1,
        const void * input2, const void * input3) {
#if defined(__x86_64__) || defined(_M_X64)
    (void) dot;
    ggml_vec_dot_mxfp4_q8_0_4x(n, out, weights, input0, input1, input2, input3);
#else
    dot(n, out + 0, 0, weights, 0, input0, 0, 1);
    dot(n, out + 1, 0, weights, 0, input1, 0, 1);
    dot(n, out + 2, 0, weights, 0, input2, 0, 1);
    dot(n, out + 3, 0, weights, 0, input3, 0, 1);
#endif
}

static void prefill_dot_pair(ggml_vec_dot_t dot, bool mxfp4, bool bf16, int n, float * out,
        const void * weights, const void * input0, const void * input1) {
    if (bf16) {
        ggml_vec_dot_bf16_2x(n, out, static_cast<const ggml_bf16_t *>(weights),
                static_cast<const ggml_bf16_t *>(input0),
                static_cast<const ggml_bf16_t *>(input1));
    } else if (mxfp4) {
        prefill_mxfp4_dot_pair(dot, n, out, weights, input0, input1);
    } else {
        dot(n, out + 0, 0, weights, 0, input0, 0, 1);
        dot(n, out + 1, 0, weights, 0, input1, 0, 1);
    }
}

static void prefill_dot_quad(ggml_vec_dot_t dot, bool mxfp4, bool bf16, int n, float * out,
        const void * weights, const void * input0, const void * input1,
        const void * input2, const void * input3) {
    if (bf16) {
        ggml_vec_dot_bf16_4x(n, out, static_cast<const ggml_bf16_t *>(weights),
                static_cast<const ggml_bf16_t *>(input0),
                static_cast<const ggml_bf16_t *>(input1),
                static_cast<const ggml_bf16_t *>(input2),
                static_cast<const ggml_bf16_t *>(input3));
    } else if (mxfp4) {
        prefill_mxfp4_dot_quad(dot, n, out, weights, input0, input1, input2, input3);
    } else {
        dot(n, out + 0, 0, weights, 0, input0, 0, 1);
        dot(n, out + 1, 0, weights, 0, input1, 0, 1);
        dot(n, out + 2, 0, weights, 0, input2, 0, 1);
        dot(n, out + 3, 0, weights, 0, input3, 0, 1);
    }
}

struct prefill_column {
    int token;
    std::vector<int> slots; // original flattened token/slot positions
};

struct prefill_group {
    int32_t expert;
    std::vector<prefill_column> columns;
};

// OS VM-backed workspace buffer: releasing returns physical pages directly to the OS
// (munmap / VirtualFree) so process memory accounting (notably macOS phys_footprint, where
// libmalloc retains freed large allocations) reflects the drop immediately.
template<class T>
struct prefill_vm_buffer {
    T * ptr = nullptr;
    size_t count = 0;
    size_t mapped_bytes = 0;

    prefill_vm_buffer() = default;
    ~prefill_vm_buffer() { (void) release(); }
    prefill_vm_buffer(const prefill_vm_buffer &) = delete;
    prefill_vm_buffer & operator=(const prefill_vm_buffer &) = delete;

    T * data() noexcept { return ptr; }
    const T * data() const noexcept { return ptr; }
    T & operator[](size_t i) noexcept { return ptr[i]; }
    const T & operator[](size_t i) const noexcept { return ptr[i]; }
    size_t capacity() const noexcept { return count; }

    bool release() noexcept {
        if (!ptr) { return false; }
        ssd::platform::arena_release(ptr, mapped_bytes);
        ptr = nullptr;
        count = 0;
        mapped_bytes = 0;
        return true;
    }

    static size_t aligned_bytes(size_t elements) {
        if (!elements) { return 0; }
        if (elements > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const size_t raw = elements * sizeof(T);
        const size_t page = ssd::platform::page_size();
        if (raw > std::numeric_limits<size_t>::max() - (page - 1)) {
            throw std::bad_alloc();
        }
        return (raw + page - 1) & ~(page - 1);
    }

    void allocate(size_t elements) {
        (void) release();
        if (!elements) { return; }
        const size_t bytes = aligned_bytes(elements);
        std::string why;
        void * mem = ssd::platform::arena_reserve(bytes, nullptr, 0, &why);
        if (!mem) { throw std::runtime_error(why.empty() ? "CPU prefill workspace reserve failed" : why); }
        if (!ssd::platform::arena_commit(mem, bytes)) {
            ssd::platform::arena_release(mem, bytes);
            throw std::bad_alloc();
        }
        ssd::platform::arena_populate(mem, bytes);
        ptr = static_cast<T *>(mem);
        count = elements;
        mapped_bytes = bytes;
    }
};

} // namespace

struct ssd_cpu_prefill {
    ssd_cpu_sink * sink;
    std::mutex mutex;
    std::vector<prefill_group> groups;
    std::vector<int32_t> expert_ids;
    std::vector<int32_t> group_of_expert; // expert ID -> group, -1 while untouched
    std::vector<int32_t> route_request_index;
    std::vector<uint8_t> consumed; // groups the CPU computed; the GPU tier added the others into output
    // activation_up: SWIGLU's u beside g in activation until the chunk is gated
    prefill_vm_buffer<float> activation, activation_up, routed_output, post_exp_output;
    prefill_vm_buffer<uint8_t> quant_input, quant_hidden;
    // up and gate may be of different types, each with its own vec_dot, against one quantized input
    ggml_vec_dot_t dot_up = nullptr, dot_gate = nullptr, dot_down = nullptr;
    ggml_from_float_t quantize_input = nullptr, quantize_hidden = nullptr;
    int latent = 0, hidden = 0;
    int ntokens = 0, nslots = 0;
    size_t row_bytes_up = 0, row_bytes_gate = 0, row_bytes_down = 0;
    size_t quant_bytes_input = 0, quant_bytes_hidden = 0;
    const char * up_data = nullptr, * gate_data = nullptr, * down_data = nullptr;
    const float * up_bias_row = nullptr, * gate_bias_row = nullptr, * down_bias_row = nullptr;
    float up_scale_val = 1.0f, gate_scale_val = 1.0f, down_scale_val = 1.0f;
    bool has_up_scale = false, has_gate_scale = false, has_down_scale = false;
    const float * weights = nullptr;
    float * output = nullptr;
    const prefill_group * active_group = nullptr;
    ssd_cpu_sink_activation activation_config = {};

    // Threads claim row chunks from a shared counter instead of a static
    // rows*ith/nth split, so a slow core (e.g. an LP-E core) no longer gates
    // every expert. Rows stay independent, so the arithmetic and the per-row
    // accumulation order are unchanged. A chunk starts at a multiple of 16 rows,
    // a multiple of every fixed ggml_vec_swiglu_f32 vector width (the predicated
    // ones have no scalar tail), and ends 16 rows later or at the row's end: gated
    // alone, it splits into vector body and scalar tail as the whole row would.
    // The final slot-order sums claim whole tokens from the same counter.
    static constexpr int row_chunk = 16;
    int column_block = 16; // 0 keeps the row-major order
    std::atomic<int> dynamic_next{0};
    bool down_phase = false;
    int mxfp4_gemm = 2; // 0: scalar, 1: two columns, 2: four columns
    int active_mxfp4_gemm = 0;
    bool bf16_up = false, bf16_gate = false, bf16_down = false;
    bool group_trace = false;
    ssd_cpu_prefill_stats current = {};

    explicit ssd_cpu_prefill(ssd_cpu_sink * shared_sink) : sink(shared_sink) {
        group_trace = ssd_cpu_sink_debug(sink).trace;
        if (!sink) { throw std::runtime_error("CPU prefill needs a sink"); }
    }

    // The workspace of a pass of `ntokens` tokens through a layer of kernels `k`, with `nslots` routes a token and
    // `columns` tokens for the expert that takes the most: activation, activation_up (SWIGLU's u beside g),
    // post_exp_output and routed_output in floats, then quant_hidden and quant_input in bytes. Each CPU route's
    // weighted output (routed_output) is kept for the graph's slot-order sum per token; a route the GPU tier serves
    // is never written or read there.
    struct workspace_sizes { size_t floats[4], bytes[2]; };
    workspace_sizes sizes_of(size_t columns, size_t ntokens, size_t nslots, const ssd_cpu_expert_kernels & k,
            bool swiglu, bool post_exp_norm) const {
        return {
            { columns * size_t(hidden), swiglu ? columns * size_t(hidden) : 0,
              post_exp_norm ? columns * size_t(latent) : 0, ntokens * nslots * size_t(latent) },
            { columns * k.hidden_row_bytes, ntokens * k.input_row_bytes },
        };
    }

    // Release every VM-backed workspace buffer back to the OS immediately.
    void release_workspace(bool clear_routing) noexcept {
        bool freed = false;
        freed |= activation.release();
        freed |= activation_up.release();
        freed |= post_exp_output.release();
        freed |= routed_output.release();
        freed |= quant_hidden.release();
        freed |= quant_input.release();
        if (clear_routing) {
            std::vector<prefill_group>().swap(groups);
            std::vector<int32_t>().swap(expert_ids);
            std::vector<int32_t>().swap(group_of_expert);
            std::vector<int32_t>().swap(route_request_index);
            std::vector<uint8_t>().swap(consumed);
        }
        if (freed) { ssd_cpu_sink_host_note_change(sink); }
    }

    // The workspace at `sizes`, as host memory outside the caches: the sink's host-memory ledger makes room for what
    // it adds before any read and refuses only what the envelope cannot hold. Any buffer that changes size is unmapped
    // first so old and new mappings never coexist and the ledger sees the returned OS memory immediately. `exact`
    // matches each buffer's size exactly (shrinking oversized ones too), for a pass reserved with its graph
    // (ssd::host::requester::pass).
    void hold(const workspace_sizes & sizes, bool exact) {
        prefill_vm_buffer<float> * floats[] = { &activation, &activation_up, &post_exp_output, &routed_output };
        prefill_vm_buffer<uint8_t> * bytes[] = { &quant_hidden, &quant_input };
        bool replace_f[4] = {};
        bool replace_b[2] = {};
        bool freed = false;
        uint64_t growth = 0;
        const auto add_growth = [&](size_t add_bytes) {
            if (add_bytes > std::numeric_limits<uint64_t>::max() - growth) { throw std::bad_alloc(); }
            growth += uint64_t(add_bytes);
        };
        for (size_t i = 0; i < 4; ++i) {
            const bool change = exact ? floats[i]->capacity() != sizes.floats[i] : sizes.floats[i] > floats[i]->capacity();
            if (change) {
                freed |= floats[i]->release();
                replace_f[i] = sizes.floats[i] > 0;
                if (replace_f[i]) { add_growth(prefill_vm_buffer<float>::aligned_bytes(sizes.floats[i])); }
            }
        }
        for (size_t i = 0; i < 2; ++i) {
            const bool change = exact ? bytes[i]->capacity() != sizes.bytes[i] : sizes.bytes[i] > bytes[i]->capacity();
            if (change) {
                freed |= bytes[i]->release();
                replace_b[i] = sizes.bytes[i] > 0;
                if (replace_b[i]) { add_growth(prefill_vm_buffer<uint8_t>::aligned_bytes(sizes.bytes[i])); }
            }
        }
        if (freed) { ssd_cpu_sink_host_note_change(sink); }
        try {
            ssd_cpu_sink_host_grow(sink, growth, [&] {
                for (size_t i = 0; i < 4; ++i) { if (replace_f[i]) { floats[i]->allocate(sizes.floats[i]); } }
                for (size_t i = 0; i < 2; ++i) { if (replace_b[i]) { bytes[i]->allocate(sizes.bytes[i]); } }
            }, exact);
        } catch (...) {
            if (exact) {
                release_workspace(false);
            } else {
                bool rolled_back = false;
                for (size_t i = 0; i < 4; ++i) { if (replace_f[i]) { rolled_back |= floats[i]->release(); } }
                for (size_t i = 0; i < 2; ++i) { if (replace_b[i]) { rolled_back |= bytes[i]->release(); } }
                if (rolled_back) { ssd_cpu_sink_host_note_change(sink); }
            }
            throw;
        }
    }

    // Before a prompt pass of `ntokens` tokens: the workspace the pass can need on any of the sink's routed layers,
    // one expert taking every token, held at exactly that size. A run of the pass then grows nothing.
    void reserve(int ntokens, int nslots, bool swiglu, bool post_exp_norm) {
        const ssd_expert_layout & layout = ssd_cpu_sink_layout(sink);
        latent = layout.latent; hidden = layout.hidden;
        workspace_sizes most = {};
        for (int i = 0; i < layout.n_layers; ++i) {
            const ssd_cpu_expert_kernels * k = ssd_cpu_sink_kernels(sink, layout.layers[i].id);
            if (!k) { continue; }
            const auto sizes = sizes_of(size_t(ntokens), size_t(ntokens), size_t(nslots), *k, swiglu, post_exp_norm);
            for (size_t j = 0; j < 4; ++j) { most.floats[j] = std::max(most.floats[j], sizes.floats[j]); }
            for (size_t j = 0; j < 2; ++j) { most.bytes[j] = std::max(most.bytes[j], sizes.bytes[j]); }
        }
        hold(most, true);
    }

    // A pass of routed layer `layer`: its format's kernels, which the sink chose when it was created.
    void prepare(int32_t layer, const int32_t * ids, const float * route_weights, int nslots, int ntokens) {
        const ssd_cpu_expert_kernels * k = ssd_cpu_sink_kernels(sink, layer);
        if (!k) { throw std::runtime_error("CPU prefill of a layer that is not a routed layer"); }
        const bool ungated = k->dot[SSD_EXPERT_GATE] == nullptr;
        if (ungated != (activation_config.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR)) {
            throw std::runtime_error("CPU prefill activation does not match the expert gate layout");
        }
        const ssd_expert_layout & layout = ssd_cpu_sink_layout(sink);
        latent = layout.latent; hidden = layout.hidden;
#if defined(__x86_64__) || defined(_M_X64)
        active_mxfp4_gemm = k->mxfp4 ? mxfp4_gemm : 0;
#else
        active_mxfp4_gemm = 0;
#endif
        bf16_up = k->bf16[SSD_EXPERT_UP];
        bf16_gate = k->bf16[SSD_EXPERT_GATE];
        bf16_down = k->bf16[SSD_EXPERT_DOWN];
        dot_up = k->dot[SSD_EXPERT_UP];
        dot_gate = k->dot[SSD_EXPERT_GATE];
        dot_down = k->dot[SSD_EXPERT_DOWN];
        quantize_input = k->quantize_input;
        quantize_hidden = k->quantize_hidden;
        row_bytes_up = k->row_bytes[SSD_EXPERT_UP];
        row_bytes_gate = k->row_bytes[SSD_EXPERT_GATE];
        row_bytes_down = k->row_bytes[SSD_EXPERT_DOWN];
        quant_bytes_input = k->input_row_bytes;
        quant_bytes_hidden = k->hidden_row_bytes;
        weights = route_weights;
        groups.clear(); expert_ids.clear();
        group_of_expert.assign(static_cast<size_t>(layout.experts), -1);
        route_request_index.assign(static_cast<size_t>(ntokens) * nslots, -1);
        // Groups in deterministic first-touch order, the order of disk streaming.
        for (int token = 0; token < ntokens; ++token) {
            for (int slot = 0; slot < nslots; ++slot) {
                const int route = token * nslots + slot;
                const int32_t expert = ids[route];
                if (expert < 0) { continue; }
                if (expert >= layout.experts || !std::isfinite(weights[route]) || weights[route] < 0.0f) {
                    throw std::runtime_error("invalid CPU prefill expert ID or weight");
                }
                ++current.routed_slots;
                int32_t & index = group_of_expert[size_t(expert)];
                if (index < 0) {
                    index = int32_t(groups.size());
                    groups.push_back({ expert, {} });
                    expert_ids.push_back(expert);
                }
                auto group = groups.begin() + index;
                route_request_index[size_t(route)] = index;
                // Tokens are visited in order, so repeated slots for the same
                // expert/token are adjacent in this expert's column list.
                if (group->columns.empty() || group->columns.back().token != token ||
                        (activation_config.weight_before_ffn &&
                         weights[group->columns.back().slots.front()] != weights[route])) {
                    group->columns.push_back({ token, {} });
                    ++current.expert_token_pairs;
                }
                group->columns.back().slots.push_back(route);
                current.max_group_tokens = std::max(current.max_group_tokens,
                        static_cast<uint64_t>(group->columns.size()));
            }
        }
        hold(sizes_of(size_t(current.max_group_tokens), size_t(ntokens), size_t(nslots), *k,
                ssd_cpu_sink_is_vec_glu(activation_config.kind), activation_config.post_exp_norm != nullptr),
            false);
        consumed.assign(groups.size(), 0);
        size_t workspace = (activation.capacity() + activation_up.capacity()) * sizeof(float) +
                quant_hidden.capacity() + quant_input.capacity() + routed_output.capacity() * sizeof(float) +
                post_exp_output.capacity() * sizeof(float) +
                groups.capacity() * sizeof(prefill_group) + expert_ids.capacity() * sizeof(int32_t);
        workspace += (route_request_index.capacity() + group_of_expert.capacity()) * sizeof(int32_t) +
                consumed.capacity();
        for (const auto & group : groups) {
            workspace += group.columns.capacity() * sizeof(prefill_column);
            for (const auto & column : group.columns) { workspace += column.slots.capacity() * sizeof(int); }
        }
        current.workspace_bytes = workspace;
    }

    static void parallel_rows(void * userdata, int, int) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        const auto & columns = self.active_group->columns;
        const int rows = self.down_phase ? self.latent : self.hidden;
        auto compute_range = [&](int begin, int end) {
        // Keep a weight row hot across token columns while preserving each dot's reductions.
        const bool mxfp4 = self.active_mxfp4_gemm > 0;
        const bool bf16_phase = self.down_phase ? self.bf16_down : (self.bf16_up || self.bf16_gate);
        const size_t tile = self.active_mxfp4_gemm == 2 ? 4 : self.active_mxfp4_gemm == 1 ? 2 : bf16_phase ? 4 : 1;
        const bool use_column_block = (self.active_mxfp4_gemm == 2 || bf16_phase) && self.column_block > 0;
        auto compute_row_columns = [&](int row, size_t first, size_t last) {
            if (!self.down_phase && self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR) {
                const void * up = self.up_data + row * self.row_bytes_up;
                for (size_t column = first; column < last; ++column) {
                    const void * input = self.quant_input.data() + columns[column].token * self.quant_bytes_input;
                    float value;
                    self.dot_up(self.latent, &value, 0, up, 0, input, 0, 1);
                    if (self.activation_config.weight_before_ffn) { value *= self.weights[columns[column].slots.front()]; }
                    else if (self.up_bias_row) { value += self.up_bias_row[row]; }
                    if (self.has_up_scale) { value *= self.up_scale_val; }
                    self.activation[column * self.hidden + row] =
                        ssd_cpu_sink_relu_sqr(value, self.activation_config.swiglu_limit);
                }
                return;
            }
            for (size_t column = first; column < last; column += tile) {
                const size_t count = std::min(tile, last - column);
                if (!self.down_phase) {
                    float u[4], g[4];
                    const void * up = self.up_data + row * self.row_bytes_up;
                    const void * gate = self.gate_data + row * self.row_bytes_gate;
                    if (count == 4) {
                        const void * input[4];
                        for (size_t offset = 0; offset < 4; ++offset) {
                            input[offset] = self.quant_input.data() + columns[column + offset].token * self.quant_bytes_input;
                        }
                        prefill_dot_quad(self.dot_up, mxfp4, self.bf16_up, self.latent, u, up,
                                input[0], input[1], input[2], input[3]);
                        prefill_dot_quad(self.dot_gate, mxfp4, self.bf16_gate, self.latent, g, gate,
                                input[0], input[1], input[2], input[3]);
                    } else {
                        const void * input = self.quant_input.data() + columns[column].token * self.quant_bytes_input;
                        if (count >= 2) {
                            const void * next = self.quant_input.data() + columns[column + 1].token * self.quant_bytes_input;
                            prefill_dot_pair(self.dot_up, mxfp4, self.bf16_up, self.latent, u, up, input, next);
                            prefill_dot_pair(self.dot_gate, mxfp4, self.bf16_gate, self.latent, g, gate, input, next);
                        }
                        if (count == 1 || count == 3) {
                            const size_t offset = count == 1 ? 0 : 2;
                            const void * last = self.quant_input.data() + columns[column + offset].token * self.quant_bytes_input;
                            self.dot_up(self.latent, u + offset, 0, up, 0, last, 0, 1);
                            self.dot_gate(self.latent, g + offset, 0, gate, 0, last, 0, 1);
                        }
                    }
                    if (self.activation_config.weight_before_ffn) {
                        for (size_t offset = 0; offset < count; ++offset) {
                            const float w = self.weights[columns[column + offset].slots.front()];
                            u[offset] *= w;
                            g[offset] *= w;
                        }
                    } else {
                        if (self.up_bias_row) {
                            const float ub = self.up_bias_row[row];
                            for (size_t offset = 0; offset < count; ++offset) { u[offset] += ub; }
                        }
                        if (self.gate_bias_row) {
                            const float gb = self.gate_bias_row[row];
                            for (size_t offset = 0; offset < count; ++offset) { g[offset] += gb; }
                        }
                    }
                    if (self.has_up_scale) {
                        const float us = self.up_scale_val;
                        for (size_t offset = 0; offset < count; ++offset) { u[offset] *= us; }
                    }
                    if (self.has_gate_scale) {
                        const float gs = self.gate_scale_val;
                        for (size_t offset = 0; offset < count; ++offset) { g[offset] *= gs; }
                    }
                    for (size_t offset = 0; offset < count; ++offset) {
                        float value;
                        if (ssd_cpu_sink_is_vec_glu(self.activation_config.kind)) {
                            // g and u as they are: the chunk is gated once complete
                            self.activation_up[(column + offset) * self.hidden + row] = u[offset];
                            value = g[offset];
                        } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP) {
                            const float limit = self.activation_config.swiglu_limit;
                            const float gate_value = std::min(g[offset], limit);
                            const float up_value = std::clamp(u[offset], -limit, limit);
                            value = gate_value / (1.0f + std::exp(-gate_value)) * up_value;
                        } else {
                            const float beta = self.activation_config.situ_beta;
                            const float linear_beta = self.activation_config.situ_linear_beta;
                            const float a = (beta * std::tanh(g[offset] * (1.0f / beta))) *
                                    (1.0f / (1.0f + std::exp(-g[offset])));
                            if (linear_beta > 0.0f) {
                                u[offset] = linear_beta * std::tanh(u[offset] * (1.0f / linear_beta));
                            }
                            value = a * u[offset];
                        }
                        self.activation[(column + offset) * self.hidden + row] = value;
                    }
                } else {
                    float values[4];
                    const auto * input = self.quant_hidden.data() + column * self.quant_bytes_hidden;
                    if (count == 4) {
                        prefill_dot_quad(self.dot_down, mxfp4, self.bf16_down, self.hidden, values,
                                self.down_data + row * self.row_bytes_down, input,
                                input + self.quant_bytes_hidden, input + 2 * self.quant_bytes_hidden,
                                input + 3 * self.quant_bytes_hidden);
                    } else if (count >= 2) {
                        prefill_dot_pair(self.dot_down, mxfp4, self.bf16_down, self.hidden, values,
                                self.down_data + row * self.row_bytes_down,
                                input, input + self.quant_bytes_hidden);
                    }
                    if (count == 1 || count == 3) {
                        const size_t offset = count == 1 ? 0 : 2;
                        self.dot_down(self.hidden, values + offset, 0, self.down_data + row * self.row_bytes_down, 0,
                                input + offset * self.quant_bytes_hidden, 0, 1);
                    }
                    if (self.down_bias_row) {
                        const float db = self.down_bias_row[row];
                        for (size_t offset = 0; offset < count; ++offset) { values[offset] += db; }
                    }
                    if (self.has_down_scale) {
                        const float ds = self.down_scale_val;
                        for (size_t offset = 0; offset < count; ++offset) { values[offset] *= ds; }
                    }
                    for (size_t offset = 0; offset < count; ++offset) {
                        const auto & current = columns[column + offset];
                        if (self.activation_config.post_exp_norm) {
                            self.post_exp_output[(column + offset) * self.latent + row] = values[offset];
                        } else {
                            for (int route : current.slots) {
                                // Store each slot's separate multiplication before
                                // the final ordered additions. Never fuse scale/sum.
                                volatile float scaled = self.activation_config.weight_before_ffn
                                    ? values[offset]
                                    : values[offset] * self.weights[route];
                                self.routed_output[static_cast<size_t>(route) * self.latent + row] = scaled;
                            }
                        }
                    }
                }
            }
        };
        if (use_column_block) {
            const size_t block = static_cast<size_t>(self.column_block);
            for (size_t first = 0; first < columns.size(); first += block) {
                const size_t last = std::min(columns.size(), first + block);
                for (int row = begin; row < end; ++row) {
                    compute_row_columns(row, first, last);
                }
            }
        } else {
            for (int row = begin; row < end; ++row) {
                compute_row_columns(row, 0, columns.size());
            }
        }
        if (!self.down_phase && ssd_cpu_sink_is_vec_glu(self.activation_config.kind)) {
            // Matching split-GLU kernel on this chunk of every column (row_chunk)
            for (size_t column = 0; column < columns.size(); ++column) {
                float * gate = self.activation.data() + column * self.hidden + begin;
                const float * up = self.activation_up.data() + column * self.hidden + begin;
                if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU) {
                    ggml_vec_swiglu_f32(end - begin, gate, gate, up);
                } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_GEGLU) {
                    ggml_vec_geglu_f32(end - begin, gate, gate, up);
                } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_REGLU) {
                    ggml_vec_reglu_f32(end - begin, gate, gate, up);
                } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP) {
                    const float limit = self.activation_config.swiglu_limit;
                    const int count = end - begin;
                    ggml_vec_silu_f32(count, gate, gate);
                    for (int i = 0; i < count; ++i) {
                        gate[i] = std::min(gate[i], limit) * std::clamp(up[i], -limit, limit);
                    }
                } else {
                    constexpr float alpha = 1.702f;
                    const float limit = self.activation_config.swiglu_limit;
                    const int count = end - begin;
                    for (int i = 0; i < count; ++i) {
                        const float x = std::min(gate[i], limit);
                        const float y = std::clamp(up[i], -limit, limit);
                        const float out_glu = x / (1.0f + std::exp(alpha * (-x)));
                        gate[i] = out_glu * (y + 1.0f);
                    }
                }
            }
        }
        };
        for (;;) {
            const int begin = self.dynamic_next.fetch_add(row_chunk, std::memory_order_relaxed);
            if (begin >= rows) { break; }
            compute_range(begin, std::min(rows, begin + row_chunk));
        }
    }

    static void consume(void * userdata, size_t expert, const void * up, const void * gate, const void * down) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        self.active_group = &self.groups[expert];
        self.up_data = static_cast<const char *>(up);
        self.gate_data = static_cast<const char *>(gate);
        self.down_data = static_cast<const char *>(down);
        const size_t expert_id = size_t(self.active_group->expert);
        self.up_bias_row = self.activation_config.up_bias ?
            self.activation_config.up_bias + expert_id * size_t(self.hidden) : nullptr;
        self.gate_bias_row = self.activation_config.gate_bias ?
            self.activation_config.gate_bias + expert_id * size_t(self.hidden) : nullptr;
        self.down_bias_row = self.activation_config.down_bias ?
            self.activation_config.down_bias + expert_id * size_t(self.latent) : nullptr;
        self.has_up_scale = self.activation_config.up_scale != nullptr;
        self.has_gate_scale = self.activation_config.gate_scale != nullptr;
        self.has_down_scale = self.activation_config.down_scale != nullptr;
        self.up_scale_val = self.has_up_scale ? self.activation_config.up_scale[expert_id] : 1.0f;
        self.gate_scale_val = self.has_gate_scale ? self.activation_config.gate_scale[expert_id] : 1.0f;
        self.down_scale_val = self.has_down_scale ? self.activation_config.down_scale[expert_id] : 1.0f;
        self.consumed[expert] = 1;
        auto start = prefill_clock::now();
        self.down_phase = false;
        self.dynamic_next.store(0, std::memory_order_relaxed);
        ssd_cpu_sink_parallel(self.sink, parallel_rows, &self);
        self.current.stream.up_gate_us += elapsed_us(start);
        start = prefill_clock::now();
        for (size_t column = 0; column < self.active_group->columns.size(); ++column) {
            self.quantize_hidden(self.activation.data() + column * self.hidden,
                    self.quant_hidden.data() + column * self.quant_bytes_hidden, self.hidden);
        }
        self.current.stream.hidden_quantize_us += elapsed_us(start);
        start = prefill_clock::now();
        self.down_phase = true;
        self.dynamic_next.store(0, std::memory_order_relaxed);
        ssd_cpu_sink_parallel(self.sink, parallel_rows, &self);
        if (self.activation_config.post_exp_norm) {
            for (size_t column = 0; column < self.active_group->columns.size(); ++column) {
                float * values = self.post_exp_output.data() + column * self.latent;
                ssd_cpu_sink_normalize_expert(values, self.latent, self.activation_config, self.active_group->expert);
                const auto & current = self.active_group->columns[column];
                for (int route : current.slots) {
                    float * destination = self.routed_output.data() + size_t(route) * self.latent;
                    for (int row = 0; row < self.latent; ++row) {
                        volatile float scaled = values[row] * self.weights[route];
                        destination[row] = scaled;
                    }
                }
            }
        }
        self.current.stream.down_reduce_us += elapsed_us(start);
    }

    // Each token's CPU routes in slot order. The sum starts at the first one's
    // product, as the graph's does (an addition to +0 would turn a -0 product
    // into +0), unless GPU-served routes of the token already added theirs into
    // output. A participant claims a whole token and sums it alone, so no
    // element's order depends on the split.
    static void reduce_tokens(void * userdata, int, int) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        const int latent = self.latent, nslots = self.nslots, ntokens = self.ntokens;
        const int32_t * group = self.route_request_index.data();
        const uint8_t * consumed = self.consumed.data();
        const float * routed = self.routed_output.data();
        for (;;) {
            const int token = self.dynamic_next.fetch_add(1, std::memory_order_relaxed);
            if (token >= ntokens) { break; }
            float * destination = self.output + static_cast<size_t>(token) * latent;
            const int first = token * nslots, last = first + nslots;
            bool started = false;
            for (int route = first; route < last; ++route) { started |= group[route] >= 0 && !consumed[group[route]]; }
            for (int route = first; route < last; ++route) {
                if (group[route] < 0 || !consumed[group[route]]) { continue; }
                const float * value = routed + static_cast<size_t>(route) * latent;
                if (started) {
                    for (int row = 0; row < latent; ++row) { destination[row] += value[row]; }
                } else {
                    std::copy(value, value + latent, destination);
                    started = true;
                }
            }
        }
    }
};

extern "C" struct ssd_cpu_prefill * ssd_cpu_prefill_create(
        struct ssd_cpu_sink * sink, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    try {
        return new ssd_cpu_prefill(sink);
    } catch (const std::exception & e) {
        prefill_error(error, error_size, e.what());
        return nullptr;
    }
}

extern "C" void ssd_cpu_prefill_destroy(struct ssd_cpu_prefill * prefill) { delete prefill; }

extern "C" bool ssd_cpu_prefill_reserve(struct ssd_cpu_prefill * prefill, int ntokens, int nslots, bool swiglu,
        bool post_exp_norm, uint64_t * held_bytes, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    if (held_bytes) { *held_bytes = 0; }
    if (!prefill) { prefill_error(error, error_size, "null CPU prefill"); return false; }
    if (ntokens < 1 || nslots < 0 || nslots > 16) {
        prefill_error(error, error_size, "CPU prefill reserve requires a positive token count and 0..16 slots");
        return false;
    }
    std::lock_guard<std::mutex> serial(prefill->mutex);
    try {
        prefill->reserve(ntokens, nslots, swiglu, post_exp_norm);
        if (held_bytes) {
            *held_bytes = (prefill->activation.capacity() + prefill->activation_up.capacity() +
                prefill->post_exp_output.capacity() + prefill->routed_output.capacity()) * sizeof(float) +
                prefill->quant_hidden.capacity() + prefill->quant_input.capacity();
        }
        return true;
    } catch (const std::exception & e) {
        prefill_error(error, error_size, e.what());
        return false;
    }
}

extern "C" void ssd_cpu_prefill_release(struct ssd_cpu_prefill * prefill) {
    if (!prefill) { return; }
    std::lock_guard<std::mutex> serial(prefill->mutex);
    prefill->release_workspace(true);
}

extern "C" bool ssd_cpu_prefill_run_activation(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input, const int32_t * ids, const float * weights, int nslots, int ntokens,
        const struct ssd_cpu_sink_activation * activation, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    if (stats) { *stats = {}; }
    if (!prefill) { prefill_error(error, error_size, "null CPU prefill"); return false; }
    std::lock_guard<std::mutex> serial(prefill->mutex);
    const auto start = prefill_clock::now();
    prefill->current = {};
    try {
        // Disable decode cache use and check optional retention headroom before
        // allocating workspace, including direct calls outside graph hooks.
        if (!ssd_cpu_sink_cache_begin(prefill->sink, 0, 0, false, error, error_size)) { return false; }
        if (!input || !output || nslots < 0 || nslots > 16 || (nslots && (!ids || !weights)) ||
                ntokens < 1 || (nslots && ntokens > std::numeric_limits<int>::max() / nslots) ||
                !prefill_activation_valid(activation)) {
            throw std::runtime_error("CPU prefill requires a positive token count, 0..16 slots and a valid activation");
        }
        // The elastic tier must make room for the actual GPU accumulator before
        // the SSD ring is started. A worker allocation failure cannot strand
        // streamed GPU reads holding ring credits.
        if (!ssd_cpu_sink_vram_reserve_accumulator(prefill->sink, ntokens, error, error_size)) { return false; }
        // A lazily-created sink may have missed the context's post-reserve hook;
        // repeated layer calls are harmless. Disarm after the accumulator is ready.
        if (!ssd_cpu_sink_vram_phase_complete(prefill->sink, false, error, error_size)) { return false; }
        prefill->activation_config = *activation;
        prefill->prepare(layer, ids, weights, nslots, ntokens);
        if (prefill->active_mxfp4_gemm == 2 && prefill->group_trace) {
            std::string group_list;
            group_list.reserve(prefill->groups.size() * 8);
            for (const auto & group : prefill->groups) {
                if (!group_list.empty()) { group_list += ','; }
                group_list += std::to_string(group.expert) + ':' + std::to_string(group.columns.size());
            }
            GGML_LOG_INFO("[ssd_cpu_prefill_groups] layer=%d ntokens=%d groups=%s\n",
                    layer, ntokens, group_list.c_str());
        }
        // Default-off policy audit for cold-prefill admission.  Route
        // multiplicity alone is not evidence that a prompt-hot expert will be
        // useful to the following decode, so expose the exact candidates for
        // an offline prompt->decode overlap analysis without changing cache
        // heat, residency, execution order or payload lifetime.
        if (prefill->group_trace) {
                GGML_LOG_INFO("[ssd_cpu_prefill_admission_audit] layer=%d ntokens=%d candidates=",
                    layer, ntokens);
                bool first = true;
                for (const auto & group : prefill->groups) {
                    if (group.columns.size() < 16) { continue; }
                    GGML_LOG_CONT("%s%d:%zu", first ? "" : ",", group.expert, group.columns.size());
                    first = false;
                }
                GGML_LOG_CONT("\n");
        }
        prefill->activation_config = *activation;
        prefill->output = output;
        prefill->ntokens = ntokens;
        prefill->nslots = nslots;
        std::fill(output, output + static_cast<size_t>(ntokens) * prefill->latent, 0.0f);
        auto phase_start = prefill_clock::now();
        for (int token = 0; token < ntokens; ++token) {
            const float * column = input + static_cast<size_t>(token) * prefill->latent;
            for (int row = 0; row < prefill->latent; ++row) {
                if (!std::isfinite(column[row])) { throw std::runtime_error("nonfinite CPU prefill input"); }
            }
            prefill->quantize_input(column,
                    prefill->quant_input.data() + token * prefill->quant_bytes_input, prefill->latent);
        }
        const double input_us = elapsed_us(phase_start);
        ssd_cpu_sink_stats stream = {};
        const int32_t empty_id = 0; // keep the empty-union call's pointer valid
        ssd_cpu_sink_prefill_batch batch = {};
        batch.f32_input = input;
        batch.f32_stride = size_t(prefill->latent) * sizeof(float);
        batch.route_request_index = prefill->route_request_index.data();
        batch.weights = weights;
        batch.nslots = nslots;
        batch.ntokens = ntokens;
        batch.activation = *activation;
        batch.output = output;
        const bool ok = ssd_cpu_sink_stream_hybrid(prefill->sink, layer,
                prefill->expert_ids.empty() ? &empty_id : prefill->expert_ids.data(),
                static_cast<int>(prefill->expert_ids.size()), &batch, ssd_cpu_prefill::consume, prefill,
                &stream, error, error_size);
        prefill->current.gpu_experts = batch.gpu_experts;
        prefill->current.gpu_routes = batch.gpu_routes;
        prefill->current.gpu_transient_experts = batch.gpu_transient_experts;
        prefill->current.gpu_transient_routes = batch.gpu_transient_routes;
        prefill->current.gpu_transient_upload_bytes = batch.gpu_transient_upload_bytes;
        prefill->current.gpu_transient_upload_us = batch.gpu_transient_upload_us;
        prefill->current.gpu_ssd_transient_candidates = batch.gpu_ssd_transient_candidates;
        prefill->current.gpu_ssd_transient_experts = batch.gpu_ssd_transient_experts;
        prefill->current.gpu_ssd_transient_routes = batch.gpu_ssd_transient_routes;
        prefill->current.gpu_ssd_transient_upload_bytes = batch.gpu_ssd_transient_upload_bytes;
        prefill->current.gpu_ssd_transient_upload_us = batch.gpu_ssd_transient_upload_us;
        prefill->current.gpu_worker_us = batch.gpu_worker_us;
        prefill->current.ram_experts = batch.ram_experts;
        prefill->current.ram_routes = batch.ram_routes;
        prefill->current.ram_bytes = batch.ram_bytes;
        prefill->current.ssd_experts = batch.ssd_experts;
        prefill->current.ssd_routes = batch.ssd_routes;
        prefill->current.ssd_bytes = batch.ssd_bytes;
        stream.up_gate_us = prefill->current.stream.up_gate_us;
        stream.hidden_quantize_us = prefill->current.stream.hidden_quantize_us;
        stream.down_reduce_us = prefill->current.stream.down_reduce_us;
        stream.input_quantize_us = input_us;
        stream.compute_us += input_us;
        prefill->current.stream = stream;
        if (ok) {
            // The slot-order sums, on every participant of the call, after the
            // stream returned with the GPU tier's routes in output.
            phase_start = prefill_clock::now();
            prefill->dynamic_next.store(0, std::memory_order_relaxed);
            ssd_cpu_sink_parallel_last(prefill->sink, ssd_cpu_prefill::reduce_tokens, prefill);
            const double reduce_us = elapsed_us(phase_start);
            prefill->current.stream.down_reduce_us += reduce_us;
            prefill->current.stream.compute_us += reduce_us;
        }
        prefill->current.stream.total_us = elapsed_us(start);
        if (stats) { *stats = prefill->current; }
        return ok;
    } catch (const std::exception & e) {
        ssd_cpu_sink_cache_reset(prefill->sink);
        prefill->current.stream.total_us = elapsed_us(start);
        if (stats) { *stats = prefill->current; }
        prefill_error(error, error_size, e.what());
        return false;
    }
}

extern "C" bool ssd_cpu_prefill_run(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input, const int32_t * ids, const float * weights, int nslots, int ntokens,
        float situ_beta, float situ_linear_beta, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size) {
    ssd_cpu_sink_activation activation = {};
    activation.kind = SSD_CPU_SINK_ACTIVATION_SITU;
    activation.situ_beta = situ_beta;
    activation.situ_linear_beta = situ_linear_beta;
    return ssd_cpu_prefill_run_activation(prefill, layer, input, ids, weights, nslots, ntokens,
            &activation, output, stats, error, error_size);
}
