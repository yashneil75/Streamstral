#include "vram-compute-api.h"
#include "vram-activation.cuh"
#include "ggml.h"
#if defined(GGML_USE_HIP)
#define GGML_COMMON_DECL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#endif
#include "../../ggml-common.h"

#include "gpu-runtime.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "backend-functions.h"
#include <stdexcept>
#include <string>

namespace {
using clock_type = std::chrono::steady_clock;

void cuda_check(cudaError_t rc, const char * operation) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
    }
}

bool is_float(int type) { return type == GGML_TYPE_BF16 || type == GGML_TYPE_F16; }

size_t q8_1_bytes(int columns) {
    constexpr int row_padding = 512; // MATRIX_ROW_PADDING, as ggml_cuda_moe_stream_mmvq_quantize_dev pads rows
    const size_t padded = (size_t(columns) + row_padding - 1) / row_padding * row_padding;
    return padded / QK8_1 * sizeof(block_q8_1);
}

__global__ void generic_activate(const float * up_gate, const float * up_bias, const float * gate_bias,
        const float * pre_weights, const float * up_scales, const float * gate_scales,
        float * hidden, int hits, int rows,
        int kind, float situ_beta, float situ_linear_beta, float swiglu_limit) {
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= hits * rows) {
        return;
    }
    const int hit = index / rows;
    const float scale = pre_weights ? pre_weights[hit] : 1.0f;
    if (kind == SSD_VRAM_ACTIVATION_RELU_SQR) {
        float u = pre_weights ? up_gate[index] * scale : (up_gate[index] + (up_bias ? up_bias[index] : 0.f));
        if (up_scales) { u *= up_scales[hit]; }
        if (swiglu_limit > 0.f) { u = tanhf(u * (1.0f / swiglu_limit)) * swiglu_limit; }
        const float positive = u > 0.f ? u : 0.f;
        hidden[index] = positive * positive;
        return;
    }
    const int row = index - hit * rows;
    float u = pre_weights ? up_gate[(2 * hit) * rows + row] * scale :
        (up_gate[(2 * hit) * rows + row] + (up_bias ? up_bias[index] : 0.f));
    float g = pre_weights ? up_gate[(2 * hit + 1) * rows + row] * scale :
        (up_gate[(2 * hit + 1) * rows + row] + (gate_bias ? gate_bias[index] : 0.f));
    if (up_scales) { u *= up_scales[hit]; }
    if (gate_scales) { g *= gate_scales[hit]; }
    hidden[index] = ssd_vram_activate(u, g, kind, situ_beta, situ_linear_beta, swiglu_limit);
}

__global__ void generic_post_down(float * values, const float * bias, const float * down_scales, int count, int latent) {
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        float v = values[index];
        if (bias) { v += bias[index]; }
        if (down_scales) { v *= down_scales[index / latent]; }
        values[index] = v;
    }
}

struct generic_engine {
    int device = -1;
    int latent = 0;
    int hidden = 0;
    int max_hits = 0;
    int up_type = GGML_TYPE_COUNT;
    int gate_type = GGML_TYPE_COUNT;
    int down_type_ = GGML_TYPE_COUNT;
    int up_roles = 2;
    size_t up_stride = 0;
    // A gate of another type than up's is quantized for on its own (the Q8_1 input depends on the weight type), into
    // device_q8 after up's operand.
    bool gate_operand = false;
    size_t q8_bytes = 0;
    cudaStream_t stream = nullptr;
    // A call's input row is staged at its first row: calls in flight at once do not share it.
    float * device_input = nullptr;
    float * device_up_gate = nullptr;
    float * device_hidden = nullptr;
    float * device_down = nullptr;
    float * device_up_bias = nullptr;
    float * device_gate_bias = nullptr;
    float * device_down_bias = nullptr;
    float * device_pre_weight = nullptr;
    float * device_up_scale = nullptr;
    float * device_gate_scale = nullptr;
    float * device_down_scale = nullptr;
    void * device_q8 = nullptr; // the operands of the products being queued: the stream runs one call after another
    float * host_input = nullptr;
    float * host_down = nullptr;
    float * host_up_bias = nullptr;
    float * host_gate_bias = nullptr;
    float * host_down_bias = nullptr;
    float * host_pre_weight = nullptr;
    float * host_up_scale = nullptr;
    float * host_gate_scale = nullptr;
    float * host_down_scale = nullptr;
    uint64_t calls = 0;
    uint64_t hits = 0;
    double total_us = 0.0;
    bool poisoned = false;
    bool closed = false;

    generic_engine(int device_, int latent_, int hidden_, int max_hits_, int up_type_, int gate_type_, int down_type) :
        device(device_), latent(latent_), hidden(hidden_), max_hits(max_hits_) {
        if (up_type_ == GGML_TYPE_IQ2_XXS && down_type == GGML_TYPE_Q2_K) {
            throw std::runtime_error("IQ2_XXS/Q2_K expert format is retired");
        }
        const bool gated = gate_type_ != GGML_TYPE_COUNT;
        const bool floating = is_float(up_type_) && (!gated || is_float(gate_type_)) && is_float(down_type);
        // A row is whole blocks of its format (up and gate rows span the latent, down rows the hidden), as in a
        // GGUF tensor and ggml's mul_mat_vec_q; the Q8_1 input is padded to MATRIX_ROW_PADDING (q8_1_bytes).
        auto whole_blocks = [](int columns, int type) {
            return type >= 0 && type < GGML_TYPE_COUNT && columns % ggml_blck_size(ggml_type(type)) == 0;
        };
        // max_hits: a one-row decode layer's experts (16), or a decode step's routes to residents (16 rows of 16)
        if (latent <= 0 || hidden <= 0 || latent > 16384 || hidden > 16384 || max_hits < 1 || max_hits > 256 ||
                !whole_blocks(latent, up_type_) || (gated && !whole_blocks(latent, gate_type_)) || !whole_blocks(hidden, down_type)) {
            throw std::runtime_error("unsupported generic VRAM expert geometry");
        }
        const auto supports = ggml_cuda_moe_stream_mmvq_supports;
        const std::string gate_name = !gated ? "/ungated" : gate_type_ == up_type_ ? "" :
            std::string("/") + ggml_type_name(ggml_type(gate_type_));
        if (!supports(up_type_) || (gated && !supports(gate_type_)) || !supports(down_type)) {
            throw std::runtime_error(std::string("GPU expert layer: no CUDA matrix-vector kernel for ") +
                ggml_type_name(ggml_type(up_type_)) + gate_name + "/" +
                ggml_type_name(ggml_type(down_type)) + " experts");
        }
        up_type = up_type_; gate_type = gate_type_; down_type_ = down_type;
        up_roles = gated ? 2 : 1;
        up_stride = ggml_row_size(ggml_type(up_type), latent);
        gate_operand = gated && gate_type != up_type && !is_float(gate_type);
        q8_bytes = std::max((is_float(up_type) ? 0 : q8_1_bytes(latent)) + (gate_operand ? q8_1_bytes(latent) : 0),
            is_float(down_type_) ? 0 : size_t(max_hits) * q8_1_bytes(hidden));
        try {
            cuda_check(cudaSetDevice(device), "cudaSetDevice");
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_input), size_t(max_hits) * latent * sizeof(float)), "cudaMalloc input");
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_up_gate), size_t(up_roles * max_hits) * hidden * sizeof(float)), "cudaMalloc up/gate");
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_hidden), size_t(max_hits) * hidden * sizeof(float)), "cudaMalloc hidden");
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_down), size_t(max_hits) * latent * sizeof(float)), "cudaMalloc down");
            if (q8_bytes) { cuda_check(cudaMalloc(&device_q8, q8_bytes), "cudaMalloc Q8_1"); }
            cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_input), size_t(max_hits) * latent * sizeof(float)), "cudaMallocHost input");
            cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_down), size_t(max_hits) * latent * sizeof(float)), "cudaMallocHost down");
        } catch (...) {
            close();
            throw;
        }
        std::fprintf(stderr,
            "[ssd_vram_bridge] format=%s%s/%s latent=%d hidden=%d input=f32 hidden_quantizer=%s bitwise=0\n",
            ggml_type_name(ggml_type(up_type)), gate_name.c_str(), ggml_type_name(ggml_type(down_type_)), latent, hidden,
            floating ? "none_f32" : "cuda_q8_1");
    }

    void close() noexcept {
        if (closed) { return; }
        closed = true;
        const auto checked = [](cudaError_t rc, const char * operation) noexcept {
            if (rc != cudaSuccess) {
                std::fprintf(stderr, "fatal: generic VRAM engine cannot release ownership: %s: %s\n",
                    operation, cudaGetErrorString(rc));
                std::abort();
            }
        };
        if (stream || device_input || device_up_gate || device_hidden || device_down || device_q8 || host_input || host_down ||
                device_up_bias || device_gate_bias || device_down_bias || device_pre_weight ||
                device_up_scale || device_gate_scale || device_down_scale ||
                host_up_bias || host_gate_bias || host_down_bias || host_pre_weight ||
                host_up_scale || host_gate_scale || host_down_scale) {
            checked(cudaSetDevice(device), "cudaSetDevice during close");
        }
        if (stream) { checked(cudaStreamSynchronize(stream), "compute drain during close"); }
        if (host_down_scale)   { checked(cudaFreeHost(host_down_scale), "free host down scale"); host_down_scale = nullptr; }
        if (host_gate_scale)   { checked(cudaFreeHost(host_gate_scale), "free host gate scale"); host_gate_scale = nullptr; }
        if (host_up_scale)     { checked(cudaFreeHost(host_up_scale), "free host up scale"); host_up_scale = nullptr; }
        if (host_pre_weight)   { checked(cudaFreeHost(host_pre_weight), "free host pre weight"); host_pre_weight = nullptr; }
        if (host_down_bias)    { checked(cudaFreeHost(host_down_bias), "free host down bias"); host_down_bias = nullptr; }
        if (host_gate_bias)    { checked(cudaFreeHost(host_gate_bias), "free host gate bias"); host_gate_bias = nullptr; }
        if (host_up_bias)      { checked(cudaFreeHost(host_up_bias), "free host up bias"); host_up_bias = nullptr; }
        if (host_down)         { checked(cudaFreeHost(host_down), "free host down"); host_down = nullptr; }
        if (host_input)        { checked(cudaFreeHost(host_input), "free host input"); host_input = nullptr; }
        if (device_q8)         { checked(cudaFree(device_q8), "free Q8 scratch"); device_q8 = nullptr; }
        if (device_down_scale) { checked(cudaFree(device_down_scale), "free device down scale"); device_down_scale = nullptr; }
        if (device_gate_scale) { checked(cudaFree(device_gate_scale), "free device gate scale"); device_gate_scale = nullptr; }
        if (device_up_scale)   { checked(cudaFree(device_up_scale), "free device up scale"); device_up_scale = nullptr; }
        if (device_pre_weight) { checked(cudaFree(device_pre_weight), "free device pre weight"); device_pre_weight = nullptr; }
        if (device_down_bias) { checked(cudaFree(device_down_bias), "free device down bias"); device_down_bias = nullptr; }
        if (device_gate_bias) { checked(cudaFree(device_gate_bias), "free device gate bias"); device_gate_bias = nullptr; }
        if (device_up_bias)   { checked(cudaFree(device_up_bias), "free device up bias"); device_up_bias = nullptr; }
        if (device_down)      { checked(cudaFree(device_down), "free device down"); device_down = nullptr; }
        if (device_hidden)  { checked(cudaFree(device_hidden), "free device hidden"); device_hidden = nullptr; }
        if (device_up_gate) { checked(cudaFree(device_up_gate), "free device up/gate"); device_up_gate = nullptr; }
        if (device_input)   { checked(cudaFree(device_input), "free device input"); device_input = nullptr; }
        if (stream) { checked(cudaStreamDestroy(stream), "destroy compute stream"); stream = nullptr; }

    }

    ~generic_engine() {
        std::fprintf(stderr, "[ssd_vram_generic_timing] calls=%llu hits=%llu total_us=%.0f\n",
            (unsigned long long) calls, (unsigned long long) hits, total_us);
        close();
    }

    size_t device_bytes() const {
        return (device_input ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (device_up_gate ? size_t(up_roles * max_hits) * hidden * sizeof(float) : 0) +
            (device_hidden ? size_t(max_hits) * hidden * sizeof(float) : 0) +
            (device_down ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (device_up_bias ? size_t(max_hits) * hidden * sizeof(float) : 0) +
            (device_gate_bias ? size_t(max_hits) * hidden * sizeof(float) : 0) +
            (device_down_bias ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (device_pre_weight ? size_t(max_hits) * sizeof(float) : 0) +
            (device_up_scale ? size_t(max_hits) * sizeof(float) : 0) +
            (device_gate_scale ? size_t(max_hits) * sizeof(float) : 0) +
            (device_down_scale ? size_t(max_hits) * sizeof(float) : 0) +
            (device_q8 ? q8_bytes : 0);
    }

    size_t host_bytes() const {
        return (host_input ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (host_down ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (host_up_bias ? size_t(max_hits) * hidden * sizeof(float) : 0) +
            (host_gate_bias ? size_t(max_hits) * hidden * sizeof(float) : 0) +
            (host_down_bias ? size_t(max_hits) * latent * sizeof(float) : 0) +
            (host_pre_weight ? size_t(max_hits) * sizeof(float) : 0) +
            (host_up_scale ? size_t(max_hits) * sizeof(float) : 0) +
            (host_gate_scale ? size_t(max_hits) * sizeof(float) : 0) +
            (host_down_scale ? size_t(max_hits) * sizeof(float) : 0);
    }

    void check(const vram_compute_expert * experts, int count, int first, const void * input, size_t input_bytes,
            const ssd_vram_activation & activation) const {
        if (closed || poisoned) { throw std::runtime_error("generic VRAM engine is closed"); }
        if (!experts || !input || count < 1 || first < 0 || count > max_hits - first ||
                input_bytes != size_t(latent) * sizeof(float)) {
            throw std::runtime_error("generic VRAM engine input shape");
        }
        const bool gated = gate_type != GGML_TYPE_COUNT;
        if (gated == (activation.kind == SSD_VRAM_ACTIVATION_RELU_SQR)) {
            throw std::runtime_error("generic VRAM activation does not match the expert format");
        }
        if (activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_CLAMP ||
                activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_POST_CLAMP) {
            if (std::isnan(activation.swiglu_limit) || activation.swiglu_limit <= 1e-6f) {
                throw std::runtime_error("generic VRAM engine invalid SwiGLU clamp");
            }
        } else if (activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_MOE) {
            if (!std::isfinite(activation.swiglu_limit) || activation.swiglu_limit <= 1e-6f) {
                throw std::runtime_error("generic VRAM engine invalid SwiGLU-OAI clamp");
            }
        } else if (activation.kind == SSD_VRAM_ACTIVATION_SITU) {
            if (!std::isfinite(activation.situ_beta) || activation.situ_beta <= 0.0f ||
                    !std::isfinite(activation.situ_linear_beta)) {
                throw std::runtime_error("generic VRAM engine invalid SiTU parameters");
            }
        } else if (activation.kind == SSD_VRAM_ACTIVATION_RELU_SQR) {
            if (activation.swiglu_limit != 0.0f &&
                    (!std::isfinite(activation.swiglu_limit) || activation.swiglu_limit <= 1e-6f)) {
                throw std::runtime_error("generic VRAM engine invalid squared-ReLU clamp");
            }
        } else if (activation.kind != SSD_VRAM_ACTIVATION_SWIGLU &&
                activation.kind != SSD_VRAM_ACTIVATION_GEGLU &&
                activation.kind != SSD_VRAM_ACTIVATION_REGLU && gated) {
            throw std::runtime_error("generic VRAM engine activation kind");
        }
        const bool weight_before = activation.weight_before_ffn != 0;
        if (weight_before && (activation.up_bias || activation.gate_bias || activation.down_bias)) {
            throw std::runtime_error("generic VRAM engine cannot combine weight_before_ffn with expert bias");
        }
        for (int i = 0; i < count; ++i) {
            if (!experts[i].up || !experts[i].down || bool(experts[i].gate) != gated) {
                throw std::runtime_error("generic VRAM engine weight roles");
            }
            if (!gated && (experts[i].gate_bias || experts[i].gate_scale)) {
                throw std::runtime_error("generic VRAM engine unexpected gate bias or scale");
            }
            if (weight_before && (experts[i].up_bias || experts[i].gate_bias || experts[i].down_bias)) {
                throw std::runtime_error("generic VRAM engine cannot combine weight_before_ffn with expert bias");
            }
            if (weight_before && !std::isfinite(experts[i].pre_weight)) {
                throw std::runtime_error("generic VRAM engine invalid pre-FFN routing weight");
            }
        }
    }

    // The operand of products of `type` weights against n rows of `columns` floats, one after another: the rows
    // themselves for floating weights, else the rows quantized to Q8_1 into device_q8 (at byte `offset`).
    const void * operand(int type, const float * rows, int columns, int n, size_t offset = 0) {
        if (is_float(type)) { return rows; }
        void * q8 = static_cast<char *>(device_q8) + offset;
        if (!ggml_cuda_moe_stream_mmvq_quantize_dev(type, rows, columns, n, q8, stream)) {
            throw std::runtime_error("VRAM expert operand quantize launch failed");
        }
        return q8;
    }

    // dst (rows floats) = weights (rows of `columns` values of `type`) times row k of an operand.
    void product(int type, const void * weights, int rows, int columns, const void * x, int k, float * dst) {
        const size_t row_bytes = ggml_row_size(ggml_type(type), columns);
        const bool ok = is_float(type) ?
            ggml_cuda_moe_stream_mmvf_dev(type, weights, rows, columns, row_bytes,
                static_cast<const float *>(x) + size_t(k) * columns, dst, 1, stream) :
            ggml_cuda_moe_stream_mmvq_q8_dev(type, weights, rows, columns, row_bytes,
                static_cast<const char *>(x) + size_t(k) * q8_1_bytes(columns), dst, stream);
        if (!ok) { throw std::runtime_error("VRAM expert product launch failed"); }
    }

    const float * stage_bias(const vram_compute_expert * experts, int count, int first, int cols,
            const float * vram_compute_expert::* field, float *& dev_ptr, float *& host_ptr, const char * label) {
        bool any = false;
        for (int i = 0; i < count; ++i) {
            if (experts[i].*field) { any = true; break; }
        }
        if (!any) { return nullptr; }
        const size_t total_bytes = size_t(max_hits) * size_t(cols) * sizeof(float);
        if (!dev_ptr) { cuda_check(cudaMalloc(reinterpret_cast<void **>(&dev_ptr), total_bytes), label); }
        if (!host_ptr) { cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_ptr), total_bytes), label); }
        const size_t row_bytes = size_t(cols) * sizeof(float);
        float * host_dst = host_ptr + size_t(first) * size_t(cols);
        float * dev_dst = dev_ptr + size_t(first) * size_t(cols);
        for (int i = 0; i < count; ++i) {
            const float * src = experts[i].*field;
            if (src) { std::memcpy(host_dst + size_t(i) * size_t(cols), src, row_bytes); }
            else { std::memset(host_dst + size_t(i) * size_t(cols), 0, row_bytes); }
        }
        cuda_check(cudaMemcpyAsync(dev_dst, host_dst, size_t(count) * row_bytes, cudaMemcpyHostToDevice, stream), label);
        return dev_dst;
    }

    const float * stage_pre_weights(const vram_compute_expert * experts, int count, int first, bool enabled) {
        if (!enabled) { return nullptr; }
        const size_t total_bytes = size_t(max_hits) * sizeof(float);
        if (!device_pre_weight) {
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_pre_weight), total_bytes), "generic pre weight");
        }
        if (!host_pre_weight) {
            cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_pre_weight), total_bytes), "generic pre weight");
        }
        float * host_dst = host_pre_weight + size_t(first);
        float * dev_dst = device_pre_weight + size_t(first);
        for (int i = 0; i < count; ++i) {
            host_dst[i] = experts[i].pre_weight;
        }
        cuda_check(cudaMemcpyAsync(dev_dst, host_dst, size_t(count) * sizeof(float), cudaMemcpyHostToDevice, stream),
            "generic pre weight");
        return dev_dst;
    }

    const float * stage_scale(const vram_compute_expert * experts, int count, int first,
            const float * vram_compute_expert::* field, float *& dev_ptr, float *& host_ptr, const char * label) {
        bool any = false;
        for (int i = 0; i < count; ++i) {
            if (experts[i].*field) { any = true; break; }
        }
        if (!any) { return nullptr; }
        const size_t total_bytes = size_t(max_hits) * sizeof(float);
        if (!dev_ptr) { cuda_check(cudaMalloc(reinterpret_cast<void **>(&dev_ptr), total_bytes), label); }
        if (!host_ptr) { cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_ptr), total_bytes), label); }
        float * host_dst = host_ptr + size_t(first);
        float * dev_dst = dev_ptr + size_t(first);
        for (int i = 0; i < count; ++i) {
            const float * src = experts[i].*field;
            host_dst[i] = src ? *src : 1.0f;
        }
        cuda_check(cudaMemcpyAsync(dev_dst, host_dst, size_t(count) * sizeof(float), cudaMemcpyHostToDevice, stream), label);
        return dev_dst;
    }

    // Queues a call on the stream over rows [first, first + count): its input; each expert's up and gate against the
    // input, quantized once for up and once more for a gate of another type, in one product where gate follows up (as
    // in a tier slot) and is of up's type; the activation; each expert's down against its row, the rows quantized at
    // once; and its down rows' copy into host_down. Every output row is what the matrix-vector kernel gives that row
    // alone: one product over more rows, or one quantization for more products, changes no bit.
    void enqueue(const vram_compute_expert * experts, int count, int first, const void * input, size_t input_bytes,
            const ssd_vram_activation & activation) {
        float * staged = host_input + size_t(first) * latent;
        float * row_input = device_input + size_t(first) * latent;
        std::memcpy(staged, input, input_bytes);
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        cuda_check(cudaMemcpyAsync(row_input, staged, input_bytes, cudaMemcpyHostToDevice, stream), "generic input H2D");
        const void * x = operand(up_type, row_input, latent, 1);
        const bool gated = gate_type != GGML_TYPE_COUNT;
        const void * xg = !gated ? nullptr : !gate_operand ? (is_float(gate_type) == is_float(up_type) ? x : row_input) :
            operand(gate_type, row_input, latent, 1, is_float(up_type) ? 0 : q8_1_bytes(latent));
        for (int i = 0; i < count; ++i) {
            const auto & e = experts[i];
            float * up_gate = device_up_gate + size_t(up_roles * (first + i)) * hidden;
            if (gate_type == up_type && e.gate == static_cast<const char *>(e.up) + size_t(hidden) * up_stride) {
                product(up_type, e.up, 2 * hidden, latent, x, 0, up_gate);
            } else {
                product(up_type, e.up, hidden, latent, x, 0, up_gate);
                if (gated) { product(gate_type, e.gate, hidden, latent, xg, 0, up_gate + hidden); }
            }
        }
        const float * up_bias = stage_bias(experts, count, first, hidden, &vram_compute_expert::up_bias,
            device_up_bias, host_up_bias, "generic up bias");
        const float * gate_bias = gated ? stage_bias(experts, count, first, hidden, &vram_compute_expert::gate_bias,
            device_gate_bias, host_gate_bias, "generic gate bias") : nullptr;
        const float * pre_weights = stage_pre_weights(experts, count, first, activation.weight_before_ffn != 0);
        const float * up_scales = stage_scale(experts, count, first, &vram_compute_expert::up_scale,
            device_up_scale, host_up_scale, "generic up scale");
        const float * gate_scales = gated ? stage_scale(experts, count, first, &vram_compute_expert::gate_scale,
            device_gate_scale, host_gate_scale, "generic gate scale") : nullptr;
        const int rows = count * hidden;
        generic_activate<<<(rows + 255) / 256, 256, 0, stream>>>(device_up_gate + size_t(up_roles * first) * hidden,
            up_bias, gate_bias, pre_weights, up_scales, gate_scales,
            device_hidden + size_t(first) * hidden, count, hidden, activation.kind,
            activation.situ_beta, activation.situ_linear_beta, activation.swiglu_limit);
        cuda_check(cudaGetLastError(), "generic activation launch");
        const void * h = operand(down_type_, device_hidden + size_t(first) * hidden, hidden, count);
        for (int i = 0; i < count; ++i) {
            product(down_type_, experts[i].down, latent, hidden, h, i, device_down + size_t(first + i) * latent);
        }
        const float * down_bias = stage_bias(experts, count, first, latent, &vram_compute_expert::down_bias,
            device_down_bias, host_down_bias, "generic down bias");
        const float * down_scales = stage_scale(experts, count, first, &vram_compute_expert::down_scale,
            device_down_scale, host_down_scale, "generic down scale");
        if (down_bias || down_scales) {
            const int down_rows = count * latent;
            generic_post_down<<<(down_rows + 255) / 256, 256, 0, stream>>>(
                device_down + size_t(first) * latent, down_bias, down_scales, down_rows, latent);
            cuda_check(cudaGetLastError(), "generic down post launch");
        }
        cuda_check(cudaMemcpyAsync(host_down + size_t(first) * latent, device_down + size_t(first) * latent,
            size_t(count) * latent * sizeof(float), cudaMemcpyDeviceToHost, stream), "generic output D2H");
        ++calls;
        hits += uint64_t(count);
    }

    void run(const vram_compute_expert * experts, int count, const void * input, size_t input_bytes,
            const ssd_vram_activation & activation, float * output) {
        check(experts, count, 0, input, input_bytes, activation);
        if (!output) { throw std::runtime_error("generic VRAM engine input shape"); }
        const auto start = clock_type::now();
        enqueue(experts, count, 0, input, input_bytes, activation);
        cuda_check(cudaStreamSynchronize(stream), "generic compute synchronize");
        std::memcpy(output, host_down, size_t(count) * latent * sizeof(float));
        total_us += std::chrono::duration<double, std::micro>(clock_type::now() - start).count();
    }

    void launch(const vram_compute_expert * experts, int count, int first, const void * input, size_t input_bytes,
            const ssd_vram_activation & activation, cudaEvent_t ready, cudaEvent_t start, cudaEvent_t end) {
        check(experts, count, first, input, input_bytes, activation);
        if (!start || !end) { throw std::runtime_error("generic VRAM engine launch without its events"); }
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        if (ready) { cuda_check(cudaStreamWaitEvent(stream, ready, 0), "generic launch wait"); }
        cuda_check(cudaEventRecord(start, stream), "generic launch start");
        enqueue(experts, count, first, input, input_bytes, activation);
        cuda_check(cudaEventRecord(end, stream), "generic launch end");
    }
};

void * create(int device, int latent, int hidden, int max_hits, int up_type, int gate_type, int down_type,
        char * error, size_t error_size) {
    try {
        return new generic_engine(device, latent, hidden, max_hits, up_type, gate_type, down_type);
    } catch (const std::exception & e) {
        if (error && error_size) { std::snprintf(error, error_size, "%s", e.what()); }
        return nullptr;
    } catch (...) {
        if (error && error_size) { std::snprintf(error, error_size, "unexpected generic VRAM create failure"); }
        return nullptr;
    }
}

void destroy(void * context) {
    delete static_cast<generic_engine *>(context);
}

// A failed call leaves its stream and scratch unknown: the engine closes and refuses every later call.
template <class F> int guarded(void * context, char * error, size_t error_size, F && call) {
    try {
        if (!context) { throw std::runtime_error("null generic VRAM engine"); }
        call(*static_cast<generic_engine *>(context));
        return 0;
    } catch (const std::exception & e) {
        if (context) {
            auto * engine = static_cast<generic_engine *>(context);
            engine->poisoned = true;
            engine->close();
        }
        if (error && error_size) { std::snprintf(error, error_size, "%s", e.what()); }
        return 1;
    } catch (...) {
        if (context) {
            auto * engine = static_cast<generic_engine *>(context);
            engine->poisoned = true;
            engine->close();
        }
        if (error && error_size) { std::snprintf(error, error_size, "unexpected generic VRAM compute failure"); }
        return 1;
    }
}

int compute(void * context, const vram_compute_expert * experts, int hits,
        const void * input, size_t input_bytes, const ssd_vram_activation * activation,
        float * output, char * error, size_t error_size) {
    return guarded(context, error, error_size, [&](generic_engine & engine) {
        if (!activation) { throw std::runtime_error("null generic VRAM compute argument"); }
        engine.run(experts, hits, input, input_bytes, *activation, output);
    });
}

int launch(void * context, const vram_compute_expert * experts, int hits, int first,
        const void * input, size_t input_bytes, const ssd_vram_activation * activation,
        cudaEvent_t ready, cudaEvent_t start, cudaEvent_t end, char * error, size_t error_size) {
    return guarded(context, error, error_size, [&](generic_engine & engine) {
        if (!activation) { throw std::runtime_error("null generic VRAM launch argument"); }
        engine.launch(experts, hits, first, input, input_bytes, *activation, ready, start, end);
    });
}

const float * host_rows(void * context) {
    return context ? static_cast<generic_engine *>(context)->host_down : nullptr;
}

size_t device_bytes(void * context) {
    return context ? static_cast<generic_engine *>(context)->device_bytes() : 0;
}

size_t host_bytes(void * context) {
    return context ? static_cast<generic_engine *>(context)->host_bytes() : 0;
}
} // namespace

extern "C" const vram_format_compute_api * ssd_vram_generic_format_compute_get_api() {
    static const vram_format_compute_api api = {
        5, sizeof(vram_format_compute_api), create, destroy, compute, device_bytes, host_bytes, launch, host_rows
    };
    return &api;
}
