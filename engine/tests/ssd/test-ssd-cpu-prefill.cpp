#include "explicit-fixture-inputs.h"
// CPU-only grouped prefill correctness and real-pack transport benchmark.
// The reference is an independent one-token ggml CPU graph, never the executor.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ssd/cpu-sink.h"
#include "ssd/cpu-prefill.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/host/arbiter.h"
#include <set>
#include <limits>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <fstream>
#include <map>
#include <iomanip>
#include <sstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "test-resources.h"

using test_resources::anonymous_bytes;

static void require(bool ok, const std::string & what) { if (!ok) { throw std::runtime_error(what); } }
static size_t aligned(size_t n) { return (n + 4095) & ~size_t(4095); }
static std::string tensor_name(int layer, int role) {
    static const char * roles[] = { "up", "gate", "down" };
    return "blk." + std::to_string(layer) + ".ffn_" + roles[role] + "_exps.weight";
}

struct entry {
    uint64_t offset = 0;
    size_t raw_bytes = 0, read_bytes = 0;
    std::vector<uint8_t> data;
};
using key = std::pair<std::string, int32_t>;
struct fixture {
    int latent = 256, hidden = 256, experts = 20, fd = -1;
    std::string path;
    bool remove_on_destroy = false;
    bool ungated = false;
    std::map<key, entry> entries;
    enum fault_kind { none, missing, wrong_size, past_eof, short_tail } fault = none;
    int32_t fault_expert = -1;
    int fault_role = -1;
    int resolve_calls = 0;
    // Roles the layout places in files of their own, which a test shrinks while a sink runs (test_layout::swappable_role).
    std::map<key, std::unique_ptr<test_layout::swappable_role>> swaps;
    ~fixture() { swaps.clear(); ssd::platform::close_fd(fd); if (remove_on_destroy) { test_resources::remove_file(path); } }
    // Role `role` of expert `expert`, in both layers, in a file of its own (before the layouts that place it so).
    const test_layout::swappable_role & swappable(int32_t expert, int role, int layer = 1) {
        for (int l : { 1, 2 }) {
            const key k{ tensor_name(l, role), expert };
            if (!swaps.count(k)) {
                const auto & e = entries.at(k);
                swaps[k] = std::make_unique<test_layout::swappable_role>(e.data.data(), e.raw_bytes, e.read_bytes);
            }
        }
        return *swaps.at({ tensor_name(layer, role), expert });
    }
    static bool resolve(void * user, const char * name, int32_t id, ssd_cpu_sink_source * out) {
        auto & f = *static_cast<fixture *>(user);
        ++f.resolve_calls;
        auto it = f.entries.find({ name, id });
        if (const auto swap = f.swaps.find({ name, id }); swap != f.swaps.end() && it != f.entries.end()) {
            *out = {};
            out->fd_direct = swap->second->fd(); out->offset = 0; out->nbytes = it->second.read_bytes;
            return true;
        }
        const int role = std::strstr(name, ".ffn_up_exps.weight") ? 0 : std::strstr(name, ".ffn_gate_exps.weight") ? 1 : 2;
        const auto fault = (f.fault_expert < 0 || f.fault_expert == id) &&
                           (f.fault_role < 0 || f.fault_role == role) ? f.fault : none;
        if (fault == missing || it == f.entries.end()) { return false; }
        out->fd_direct = f.fd;
        out->offset = it->second.offset;
        out->nbytes = it->second.read_bytes;
        if (fault == wrong_size) { out->nbytes += 4096; }
        if (fault == past_eof) { out->offset = uint64_t(1) << 50; }
        if (fault == short_tail) {
            uint64_t size = 0;
            if (!ssd::platform::file_size(f.fd, size) || size < 4096) { return false; }
            out->offset = size - 4096;
        }
        return true;
    }
};

static void put_bytes(std::ofstream & f, const void * data, size_t n) {
    f.write(static_cast<const char *>(data), n); require(bool(f), "fixture write failed");
}

static void make_synthetic(fixture & f, size_t data_offset_shift = 0) {
    f.path = test_resources::temp_file("ssd-cpu-prefill-test"); f.remove_on_destroy = true;
    std::mt19937 rng(20260908);
    std::normal_distribution<float> sample(0.0f, 0.06f);
    // Keep the full on-disk GGMLMOEPACKv1 layout, including index and padding.
    for (int layer : { 1, 2 }) {
        for (int role = 0; role < 3; ++role) {
            if (f.ungated && role == SSD_EXPERT_GATE) { continue; }
            const int cols = role == 2 ? f.hidden : f.latent;
            const int rows = role == 2 ? f.latent : f.hidden;
            const size_t bytes = ggml_row_size(GGML_TYPE_Q3_K, cols) * rows;
            for (int e = 0; e < f.experts; ++e) {
                std::vector<float> values(size_t(cols) * rows);
                for (auto & v : values) { v = sample(rng); }
                entry item; item.raw_bytes = bytes; item.read_bytes = aligned(bytes); item.data.resize(bytes);
                require(ggml_quantize_chunk(GGML_TYPE_Q3_K, values.data(), item.data.data(), 0, rows, cols, nullptr) == bytes,
                        "Q3_K quantization bytes mismatch");
                f.entries[{ tensor_name(layer, role), e }] = std::move(item);
            }
        }
    }
    const uint64_t n = f.entries.size();
    const uint64_t data_start = aligned(40 + n * 152);
    uint64_t off = data_start + data_offset_shift;
    for (auto & kv : f.entries) { kv.second.offset = off; off += aligned(data_offset_shift + kv.second.raw_bytes); }
    std::ofstream file(f.path, std::ios::binary | std::ios::trunc);
    char magic[16] = {}; std::memcpy(magic, "GGMLMOEPACKv1", 12); uint32_t version = 1, header_bytes = 40;
    put_bytes(file, magic, sizeof(magic)); put_bytes(file, &version, 4); put_bytes(file, &header_bytes, 4);
    put_bytes(file, &n, 8); put_bytes(file, &data_start, 8);
    for (const auto & kv : f.entries) {
        char label[128] = {}; std::snprintf(label, sizeof(label), "%s", kv.first.first.c_str());
        int32_t expert = kv.first.second; uint32_t reserved = 0; uint64_t raw_bytes = kv.second.raw_bytes;
        put_bytes(file, label, 128); put_bytes(file, &expert, 4); put_bytes(file, &reserved, 4);
        put_bytes(file, &kv.second.offset, 8); put_bytes(file, &raw_bytes, 8);
    }
    std::vector<char> zero(4096, 0);
    auto pad_to = [&](uint64_t target) {
        uint64_t here = static_cast<uint64_t>(file.tellp());
        while (here < target) { size_t count = std::min<uint64_t>(zero.size(), target - here); put_bytes(file, zero.data(), count); here += count; }
    };
    pad_to(data_start);
    for (const auto & kv : f.entries) { pad_to(kv.second.offset); put_bytes(file, kv.second.data.data(), kv.second.raw_bytes); pad_to(kv.second.offset + kv.second.read_bytes); }
    if (data_offset_shift > 0) { pad_to(aligned(off)); }
    file.close(); require(bool(file), "fixture close failed");
    f.fd = test_resources::open_direct(f.path);
}

struct tensors {
    ggml_context * ctx = nullptr;
    ggml_tensor * role[3] = {};
    int layer = -1;
    tensors(const fixture & f, int layer_id) : layer(layer_id) {
        ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }); require(ctx, "metadata context failed");
        for (int r = 0; r < 3; ++r) {
            if (f.ungated && r == SSD_EXPERT_GATE) { continue; }
            role[r] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q3_K, r == 2 ? f.hidden : f.latent,
                                       r == 2 ? f.latent : f.hidden, f.experts);
            ggml_set_name(role[r], tensor_name(layer, r).c_str());
            require(role[r]->data == nullptr, "sink metadata unexpectedly has payload");
        }
    }
    ~tensors() { ggml_free(ctx); }
};

// This reference is a regular ggml CPU graph. It does not share the sink's
// conversion, dot dispatch, SiTU implementation, I/O, or reduction functions.
static std::vector<float> reference(const fixture & f, int layer, const std::vector<float> & input,
        const std::vector<int32_t> & ids, const std::vector<float> & weights, float beta, float linear_beta,
        const float * expert_norm = nullptr, float relu_clamp = 0.0f) {
    std::vector<float> output(f.latent, 0);
    if (std::none_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 0; })) { return output; }
    const size_t max_nodes = 2048;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true });
    require(ctx, "reference context failed");
    ggml_backend_t backend = ggml_backend_cpu_init(); require(backend, "reference CPU backend failed");
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f.latent);
    std::vector<std::pair<ggml_tensor *, const entry *>> parameters;
    std::vector<std::pair<ggml_tensor *, const float *>> norms;
    ggml_tensor * result = nullptr;
    for (size_t slot = 0; slot < ids.size(); ++slot) {
        if (ids[slot] < 0) { continue; }
        ggml_tensor * matrices[3] = {};
        for (int role = 0; role < 3; ++role) {
            if (f.ungated && role == SSD_EXPERT_GATE) { continue; }
            matrices[role] = ggml_new_tensor_2d(ctx, GGML_TYPE_Q3_K, role == 2 ? f.hidden : f.latent, role == 2 ? f.latent : f.hidden);
            parameters.push_back({ matrices[role], &f.entries.at({ tensor_name(layer, role), ids[slot] }) });
        }
        ggml_tensor * u = ggml_mul_mat(ctx, matrices[0], x);
        ggml_tensor * z;
        if (f.ungated) {
            // the graph's soft clamp of a squared ReLU (NemoChonk): relu(L*tanh(u/L))^2
            if (relu_clamp > 0) { u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f / relu_clamp)), relu_clamp); }
            z = ggml_sqr(ctx, ggml_relu(ctx, u));
        } else {
            ggml_tensor * g = ggml_mul_mat(ctx, matrices[1], x);
            ggml_tensor * a = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 1.0f / beta)), beta);
            a = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));
            if (linear_beta > 0) { u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f / linear_beta)), linear_beta); }
            z = ggml_mul(ctx, a, u);
        }
        ggml_tensor * y = ggml_mul_mat(ctx, matrices[2], z);
        if (expert_norm) {
            ggml_tensor * norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f.latent);
            norms.emplace_back(norm, expert_norm + size_t(ids[slot]) * f.latent);
            y = ggml_mul(ctx, ggml_rms_norm(ctx, y, 1e-6f), norm);
        }
        y = ggml_scale(ctx, y, weights[slot]);
        result = result ? ggml_add(ctx, result, y) : y;
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, max_nodes, false); ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend); require(buffer, "reference allocation failed");
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    for (auto & p : parameters) { ggml_backend_tensor_set(p.first, p.second->data.data(), 0, p.second->raw_bytes); }
    for (const auto & norm : norms) { ggml_backend_tensor_set(norm.first, norm.second, 0, f.latent * sizeof(float)); }
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "reference CPU graph failed");
    ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
    ggml_backend_buffer_free(buffer); ggml_backend_free(backend); ggml_free(ctx);
    return output;
}

using prefill_ptr = std::unique_ptr<ssd_cpu_prefill, decltype(&ssd_cpu_prefill_destroy)>;

// The layout of the fixture's routed layers (1 and 2), each role resolved once; null with `error` when the fixture
// cannot be described.
static std::shared_ptr<const ssd::store::expert_layout> layout_of(fixture & f, char * error, size_t size,
        int corrupt = 0) {
    tensors one(f, 1), two(f, 2);
    // a corrupt layer 1: 1 an up stride that is not its rows, 2 a gate of another type than the index's bytes,
    // 3 a down of another shape
    if (corrupt == 1) { ++one.role[0]->nb[1]; }
    if (corrupt == 2) { one.role[1]->type = GGML_TYPE_F32; }
    if (corrupt == 3) { one.role[2]->ne[0] += 256; }
    try {
        return test_layout::build({ { 1, { one.role[0], one.role[1], one.role[2] }, f.ungated },
                                    { 2, { two.role[0], two.role[1], two.role[2] }, f.ungated } }, fixture::resolve, &f);
    } catch (const std::exception & e) { if (error && size) { std::snprintf(error, size, "%s", e.what()); } return nullptr; }
}

struct executor {
    sink_ptr sink;
    prefill_ptr prefill;
    executor(fixture_inputs & inputs, fixture & f, int threads, int depth) : prefill(nullptr, ssd_cpu_prefill_destroy) {
        test_resources::cpu_participants(threads - 1, 1);
        char error[512] = {};
        sink = inputs.create(threads, depth, layout_of(f, error, sizeof(error)), error, sizeof(error));
        require(bool(sink), std::string("sink create: ") + error);
        prefill.reset(ssd_cpu_prefill_create(sink.get(), error, sizeof(error)));
        require(bool(prefill), std::string("prefill create: ") + error);
    }
};

struct batch {
    int tokens = 0, slots = 0;
    std::vector<float> x, weights;
    std::vector<int32_t> ids;
};

static batch synthetic_batch(const fixture & f, int tokens, int slots = 8) {
    batch b; b.tokens = tokens; b.slots = slots;
    b.x.resize(size_t(tokens) * f.latent); b.weights.resize(size_t(tokens) * slots); b.ids.resize(b.weights.size());
    for (size_t i = 0; i < b.x.size(); ++i) { b.x[i] = std::sin(float(i + 7) * 0.071f) * 0.3f; }
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < slots; ++s) {
            const size_t i = size_t(t) * slots + s;
            b.ids[i] = (t * 7 + s * 11 + 3) % f.experts;
            b.weights[i] = float((t + 3 * s) % 19 + 1) / 73.0f; // deliberately not renormalized
        }
        if (slots >= 8) {
            const size_t i = size_t(t) * slots;
            b.ids[i + 2] = b.ids[i]; // repeated token/expert pair must compute and read only once
            b.ids[i + 1] = -7; b.weights[i + 1] = 0;
            b.ids[i + 4] = -1; b.weights[i + 4] = 0;
            b.weights[i + 6] = 0; // valid zero-weight IDs still count and read
        }
    }
    return b;
}

// A gate-free source serves grouped prompt and decode against the independent CPU graph.
static void ungated_expert_test(int threads, int ring) {
    fixture f;
    f.ungated = true;
    f.experts = 4;
    make_synthetic(f);
    fixture_inputs inputs;
    inputs.set("ready_first", "1");
    inputs.set("nonblocking_down_sched", "1");
    inputs.set("early_up_gate", "1");
    inputs.set("role_major", "1");
    inputs.set("read_fixed", "1");
    executor exec(inputs, f, threads, ring);
    require(f.resolve_calls == 2 * 2 * f.experts, "ungated layout resolved a gate");
    const int ntokens = 3, nslots = 4;
    auto b = synthetic_batch(f, ntokens, nslots);
    // Repeated, skipped and zero-weight slots, with a different normalization row for each expert.
    b.ids = { 2, 0, 2, 3, 1, 2, 0, -1, 3, 1, 2, 1 };
    b.weights[7] = b.weights[9] = 0.0f;
    std::vector<float> norm(size_t(f.latent) * f.experts);
    for (size_t i = 0; i < norm.size(); ++i) {
        const float expert_scale = float(i / f.latent + 1) * 0.21f;
        norm[i] = std::cos(float(i % f.latent) * 0.153f + expert_scale) * expert_scale;
    }
    std::vector<float> expected;
    for (int t = 0; t < ntokens; ++t) {
        const auto x = b.x.begin() + size_t(t) * f.latent;
        const auto ids = b.ids.begin() + size_t(t) * nslots;
        const auto weights = b.weights.begin() + size_t(t) * nslots;
        const auto row = reference(f, 1, {x, x + f.latent}, {ids, ids + nslots}, {weights, weights + nslots},
            0.0f, 0.0f, norm.data());
        expected.insert(expected.end(), row.begin(), row.end());
    }
    const ssd_cpu_sink_activation activation{ SSD_CPU_SINK_ACTIVATION_RELU_SQR, 0, 0, 0, norm.data(), 1e-6f };
    std::vector<float> actual(expected.size());
    const auto compare = [&] {
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::abs(actual[i] - expected[i]) < 2e-6f, "ungated expert differs from direct GGML oracle");
        }
    };
    const uint64_t expected_bytes = uint64_t(f.experts) * (f.entries.at({tensor_name(1, SSD_EXPERT_UP), 0}).read_bytes +
        f.entries.at({tensor_name(1, SSD_EXPERT_DOWN), 0}).read_bytes);
    char error[512] = {};
    ssd_cpu_prefill_stats prefill{};
    require(ssd_cpu_prefill_run_activation(exec.prefill.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &activation, actual.data(), &prefill, error, sizeof(error)), std::string("ungated prefill: ") + error);
    compare();
    require(prefill.ssd_experts == uint64_t(f.experts) && prefill.ssd_bytes == expected_bytes,
        "ungated prefill must read only up and down");
    ssd_cpu_sink_stats decode{};
    require(ssd_cpu_sink_run_rows(exec.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &activation, actual.data(), &decode, error, sizeof(error)), std::string("ungated decode: ") + error);
    compare();
    require(decode.read_requests == uint64_t(f.experts) * 2 && decode.read_bytes == expected_bytes,
        "ungated decode must read each selected expert's two projections once");
    auto invalid = activation;
    invalid.kind = SSD_CPU_SINK_ACTIVATION_SWIGLU;
    require(!ssd_cpu_sink_run_rows(exec.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &invalid, actual.data(), &decode, error, sizeof(error)) && decode.read_requests == 0,
        "an ungated SSD source must reject a gated activation without issuing I/O");

    // Ungated ReLU² without per-expert post-norm (as nemotron_h_moe uses), covering grouped prefill,
    // ready-first multi-row decode, and non-ready-first single-token decode.
    expected.clear();
    for (int t = 0; t < ntokens; ++t) {
        const auto x = b.x.begin() + size_t(t) * f.latent;
        const auto ids = b.ids.begin() + size_t(t) * nslots;
        const auto weights = b.weights.begin() + size_t(t) * nslots;
        const auto row = reference(f, 1, {x, x + f.latent}, {ids, ids + nslots}, {weights, weights + nslots},
            0.0f, 0.0f, nullptr);
        expected.insert(expected.end(), row.begin(), row.end());
    }
    const ssd_cpu_sink_activation unnorm{ SSD_CPU_SINK_ACTIVATION_RELU_SQR, 0, 0, 0, nullptr, 0.0f };
    require(ssd_cpu_prefill_run_activation(exec.prefill.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &unnorm, actual.data(), &prefill, error, sizeof(error)), std::string("ungated unnorm prefill: ") + error);
    compare();
    require(ssd_cpu_sink_run_rows(exec.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &unnorm, actual.data(), &decode, error, sizeof(error)), std::string("ungated unnorm decode: ") + error);
    compare();
    fixture_inputs ordered_inputs = inputs;
    ordered_inputs.set("ready_first", "0");
    ordered_inputs.set("nonblocking_down_sched", "0");
    executor ordered_exec(ordered_inputs, f, threads, ring);
    for (int t = 0; t < ntokens; ++t) {
        require(ssd_cpu_sink_run_rows(ordered_exec.sink.get(), 1, b.x.data() + size_t(t) * f.latent,
            b.ids.data() + size_t(t) * nslots, b.weights.data() + size_t(t) * nslots, nslots,
            1, &unnorm, actual.data() + size_t(t) * f.latent, &decode, error, sizeof(error)),
            std::string("ungated unnorm ordered decode: ") + error);
    }
    compare();

    // Ungated ReLU² of a soft clamp (as nemochonk uses), with a limit near the fixture's activations so that the clamp
    // bends them: grouped prefill and multi-row decode match the graph, which the unclamped output does not.
    const float limit = 0.05f;
    const std::vector<float> unclamped = expected;
    expected.clear();
    for (int t = 0; t < ntokens; ++t) {
        const auto x = b.x.begin() + size_t(t) * f.latent;
        const auto ids = b.ids.begin() + size_t(t) * nslots;
        const auto weights = b.weights.begin() + size_t(t) * nslots;
        const auto row = reference(f, 1, {x, x + f.latent}, {ids, ids + nslots}, {weights, weights + nslots},
            0.0f, 0.0f, nullptr, limit);
        expected.insert(expected.end(), row.begin(), row.end());
    }
    float bent = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) { bent = std::max(bent, std::abs(expected[i] - unclamped[i])); }
    require(bent > 1e-4f, "the soft clamp fixture does not bend the activations");
    const ssd_cpu_sink_activation clamped{ SSD_CPU_SINK_ACTIVATION_RELU_SQR, 0, 0, limit, nullptr, 0.0f };
    require(ssd_cpu_prefill_run_activation(exec.prefill.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &clamped, actual.data(), &prefill, error, sizeof(error)), std::string("clamped prefill: ") + error);
    compare();
    require(ssd_cpu_sink_run_rows(exec.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
        ntokens, &clamped, actual.data(), &decode, error, sizeof(error)), std::string("clamped decode: ") + error);
    compare();
    for (const float bad : { -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() }) {
        auto rejected = clamped;
        rejected.swiglu_limit = bad;
        require(!ssd_cpu_prefill_run_activation(exec.prefill.get(), 1, b.x.data(), b.ids.data(), b.weights.data(),
            nslots, ntokens, &rejected, actual.data(), &prefill, error, sizeof(error)) &&
            !ssd_cpu_sink_run_rows(exec.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(), nslots,
            ntokens, &rejected, actual.data(), &decode, error, sizeof(error)),
            "a squared ReLU took a negative or non-finite soft clamp");
    }
}

static std::vector<float> reference_batch(fixture & f, int layer, const batch & b, float linear_beta = 25) {
    std::vector<float> expected;
    expected.reserve(size_t(b.tokens) * f.latent);
    for (int t = 0; t < b.tokens; ++t) {
        std::vector<int32_t> ids(b.ids.begin() + size_t(t) * b.slots, b.ids.begin() + size_t(t + 1) * b.slots);
        std::vector<float> weights(b.weights.begin() + size_t(t) * b.slots, b.weights.begin() + size_t(t + 1) * b.slots);
        std::vector<float> x(b.x.begin() + size_t(t) * f.latent, b.x.begin() + size_t(t + 1) * f.latent);
        // Real fixture reference weights are loaded for only one token at a time.
        // This bounds anonymous memory even when the ub64 union spans many GiB.
        std::vector<entry *> loaded;
        std::ifstream file;
        for (int32_t id : ids) {
            if (id < 0) { continue; }
            for (int role = 0; role < 3; ++role) {
                auto & e = f.entries.at({ tensor_name(layer, role), id });
                if (!e.data.empty()) { continue; }
                if (!file.is_open()) { file.open(f.path, std::ios::binary); require(bool(file), "reference pack open failed"); }
                e.data.resize(e.raw_bytes); file.seekg(e.offset);
                file.read(reinterpret_cast<char *>(e.data.data()), e.raw_bytes);
                require(bool(file), "short reference pack read"); loaded.push_back(&e);
            }
        }
        const auto y = reference(f, layer, x, ids, weights, 4, linear_beta);
        expected.insert(expected.end(), y.begin(), y.end());
        for (entry * e : loaded) { std::vector<uint8_t>().swap(e->data); }
    }
    return expected;
}

struct expected_counts {
    uint64_t experts = 0, pairs = 0, slots = 0, bytes = 0, max_group = 0;
};

static expected_counts count_routes(const fixture & f, int layer, const batch & b, bool grouped) {
    expected_counts result;
    std::map<int32_t, int> groups;
    for (int t = 0; t < b.tokens; ++t) {
        std::set<int32_t> seen;
        for (int s = 0; s < b.slots; ++s) {
            const int32_t id = b.ids[size_t(t) * b.slots + s];
            if (id < 0) { continue; }
            ++result.slots;
            if (seen.insert(id).second) { ++result.pairs; ++groups[id]; }
            if (!grouped) {
                ++result.experts;
                for (int role = 0; role < 3; ++role) { result.bytes += f.entries.at({ tensor_name(layer, role), id }).read_bytes; }
            }
        }
    }
    for (const auto & item : groups) {
        result.max_group = std::max(result.max_group, uint64_t(item.second));
        if (grouped) {
            ++result.experts;
            for (int role = 0; role < 3; ++role) { result.bytes += f.entries.at({ tensor_name(layer, role), item.first }).read_bytes; }
        }
    }
    return result;
}

struct sample_result {
    ssd_cpu_prefill_stats stats = {};
    double wall_us = 0, max_abs = 0, rel_l2 = 0;
    uint64_t hash = 1469598103934665603ULL;
};

static void add_stats(ssd_cpu_sink_stats & sum, const ssd_cpu_sink_stats & s) {
    sum.experts += s.experts; sum.read_requests += s.read_requests; sum.read_bytes += s.read_bytes;
    sum.read_errors += s.read_errors; sum.fallback_count += s.fallback_count;
    sum.ring_bytes = std::max(sum.ring_bytes, s.ring_bytes);
    sum.total_us += s.total_us; sum.io_us += s.io_us; sum.compute_us += s.compute_us; sum.wait_io_us += s.wait_io_us;
    sum.input_quantize_us += s.input_quantize_us; sum.hidden_quantize_us += s.hidden_quantize_us;
    sum.up_gate_us += s.up_gate_us; sum.down_reduce_us += s.down_reduce_us;
    sum.demand_bytes += s.demand_bytes; sum.cache_hits += s.cache_hits; sum.cache_hit_bytes += s.cache_hit_bytes;
    sum.cache_misses += s.cache_misses;
    sum.cache_admitted += s.cache_admitted; sum.cache_admitted_bytes += s.cache_admitted_bytes;
    sum.cache_copy_us += s.cache_copy_us; sum.cache_fill_read_requests += s.cache_fill_read_requests;
    sum.cache_fill_read_bytes += s.cache_fill_read_bytes; sum.ring_read_requests += s.ring_read_requests;
    sum.ring_read_bytes += s.ring_read_bytes; sum.fixed_read_requests += s.fixed_read_requests;
    sum.read_completions += s.read_completions; sum.pending_reads += s.pending_reads;
    sum.cache_new_slot_bytes += s.cache_new_slot_bytes;
}

static void check_transport(fixture_inputs & inputs, const ssd_cpu_sink_stats & s, bool succeeded, bool grouped,
        bool allow_grouped_hits = false) {
    const char * mode = inputs.get("read_fixed");
    const bool fixed = mode && !std::strcmp(mode, "1");
    require(s.cache_fill_read_requests + s.ring_read_requests == s.read_requests &&
            s.cache_fill_read_bytes + s.ring_read_bytes == s.read_bytes,
            "shared stream destination counters do not sum");
    require(s.read_completions == s.read_requests && s.pending_reads == 0,
            "shared stream returned with unconsumed CQEs");
    require(s.fixed_read_requests == (fixed ? s.ring_read_requests : 0) && s.cache_copy_us == 0,
            "shared stream READ_FIXED target or zero-copy contract failed");
    if (succeeded) {
        require(s.cache_fill_read_requests == 3 * s.cache_admitted &&
                s.cache_fill_read_bytes == s.cache_admitted_bytes && s.cache_new_slot_bytes <= s.cache_admitted_bytes,
                "shared stream direct admission counters differ");
    }
    if (grouped && !allow_grouped_hits) {
        require(s.cache_hits == 0 && s.cache_admitted == 0 && s.cache_admitted_bytes == 0 &&
                s.cache_fill_read_requests == 0 && s.cache_fill_read_bytes == 0 && s.cache_new_slot_bytes == 0,
                "prefill reused/admitted decode cache payload");
    }
}

static ssd_cpu_sink_cache_stats cache_snapshot(ssd_cpu_sink * sink, bool released = false) {
    ssd_cpu_sink_cache_stats s = {};
    ssd_cpu_sink_cache_get_stats(sink, &s);
    require(s.capacity_bytes <= s.budget_bytes && s.mapped_bytes <= s.capacity_bytes &&
            s.committed_bytes <= s.mapped_bytes && s.valid_bytes <= s.committed_bytes && s.copy_us == 0,
            "fused cache budget or zero-copy invariant failed");
    if (released) {
        require(s.mapped_bytes == 0 && s.committed_bytes == 0 && s.valid_bytes == 0,
                "prefill retained decode cache pages");
    }
    return s;
}

static sample_result run_checked(fixture_inputs & inputs, const std::string & name, fixture & f, executor & e, int layer, const batch & b,
        const std::vector<float> & expected, bool grouped = true, float linear_beta = 25,
        uint64_t expected_hits = 0, uint64_t expected_admitted = 0) {
    tensors meta(f, layer);
    sample_result r;
    require(expected.size() == size_t(b.tokens) * f.latent, "bad reference shape");
    std::vector<float> guarded(expected.size() + 2, -12345.25f);
    char error[512] = {};
    const int calls_before = f.resolve_calls;
    const auto begin = std::chrono::steady_clock::now();
    bool ok = true;
    if (grouped) {
        ok = ssd_cpu_prefill_run(e.prefill.get(), meta.layer, b.x.data(),
            b.ids.data(), b.weights.data(), b.slots, b.tokens, 4, linear_beta, guarded.data() + 1,
            &r.stats, error, sizeof(error));
    } else {
        for (int t = 0; t < b.tokens && ok; ++t) {
            ssd_cpu_sink_stats s = {};
            ok = ssd_cpu_sink_run(e.sink.get(), meta.layer, b.x.data() + size_t(t) * f.latent,
                b.ids.data() + size_t(t) * b.slots, b.weights.data() + size_t(t) * b.slots, b.slots,
                4, linear_beta, guarded.data() + 1 + size_t(t) * f.latent, &s, error, sizeof(error));
            add_stats(r.stats.stream, s);
        }
    }
    r.wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    require(ok, name + ": " + error);
    require(guarded.front() == -12345.25f && guarded.back() == -12345.25f, name + ": output canary overwritten");
    const auto counts = count_routes(f, layer, b, grouped);
    const auto & s = r.stats.stream;
    check_transport(inputs, s, true, grouped, expected_hits != 0);
    cache_snapshot(e.sink.get(), grouped && expected_hits == 0);
    require(expected_hits <= counts.experts, "invalid expected decode hit count");
    const uint64_t triplet = counts.experts ? counts.bytes / counts.experts : 0;
    require(s.experts == counts.experts && s.read_requests == 3 * (counts.experts - expected_hits) &&
            s.read_bytes == counts.bytes - expected_hits * triplet &&
            s.read_errors == 0 && s.fallback_count == 0, name + ": unique expert/read counters mismatch");
    require(s.demand_bytes == counts.bytes && s.cache_hits == expected_hits && s.cache_misses == counts.experts - expected_hits &&
            s.cache_admitted == expected_admitted && s.cache_admitted_bytes == expected_admitted * triplet,
            name + ": decode/prefill cache accounting differs");
    require(f.resolve_calls == calls_before, name + ": a run resolved a role the layout had placed");
    if (grouped) {
        require(r.stats.routed_slots == counts.slots && r.stats.expert_token_pairs == counts.pairs &&
                r.stats.max_group_tokens == counts.max_group, name + ": group shape counters mismatch");
    }
    double square = 0, norm = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double v = guarded[i + 1], diff = v - expected[i];
        require(std::isfinite(v) && std::isfinite(expected[i]), name + ": nonfinite numerical result");
        r.max_abs = std::max(r.max_abs, std::abs(diff)); square += diff * diff; norm += double(expected[i]) * expected[i];
    }
    r.rel_l2 = std::sqrt(square / std::max(norm, 1e-30));
    const auto * bytes = reinterpret_cast<const uint8_t *>(guarded.data() + 1);
    for (size_t i = 0; i < expected.size() * sizeof(float); ++i) { r.hash ^= bytes[i]; r.hash *= 1099511628211ULL; }
    require(r.max_abs == 0, name + ": strict CPU reference equality failed: " + std::to_string(r.max_abs));
    return r;
}

static void print_sample(const std::string & name, const batch & b, const sample_result & r) {
    const auto & s = r.stats.stream;
    std::printf("case=%s tokens=%d slots=%d experts=%llu pairs=%llu max_group=%llu bytes=%llu reads=%llu "
        "wall_us=%.3f compute_us=%.3f wait_io_us=%.3f workspace_bytes=%llu max_abs=%.9g rel_l2=%.9g"
        " cache_hits=%llu cache_misses=%llu cache_admitted=%llu cache_copy_us=%.3f"
        " cache_fill_read_requests=%llu cache_fill_read_bytes=%llu ring_read_requests=%llu ring_read_bytes=%llu"
        " fixed_read_requests=%llu read_completions=%llu pending_reads=%llu cache_new_slot_bytes=%llu"
        " read_errors=%llu fallback_count=%llu status=PASS\n",
        name.c_str(), b.tokens, b.slots, (unsigned long long) s.experts, (unsigned long long) r.stats.expert_token_pairs,
        (unsigned long long) r.stats.max_group_tokens, (unsigned long long) s.read_bytes, (unsigned long long) s.read_requests,
        r.wall_us, s.compute_us, s.wait_io_us, (unsigned long long) r.stats.workspace_bytes, r.max_abs, r.rel_l2,
        (unsigned long long) s.cache_hits, (unsigned long long) s.cache_misses, (unsigned long long) s.cache_admitted, s.cache_copy_us,
        (unsigned long long) s.cache_fill_read_requests, (unsigned long long) s.cache_fill_read_bytes,
        (unsigned long long) s.ring_read_requests, (unsigned long long) s.ring_read_bytes,
        (unsigned long long) s.fixed_read_requests, (unsigned long long) s.read_completions,
        (unsigned long long) s.pending_reads, (unsigned long long) s.cache_new_slot_bytes,
        (unsigned long long) s.read_errors, (unsigned long long) s.fallback_count);
    std::fflush(stdout);
}

static void compare_case(fixture_inputs & inputs, const std::string & name, fixture & f, executor & e, int layer, const batch & b, float linear_beta = 25) {
    const auto expected = reference_batch(f, layer, b, linear_beta);
    print_sample(name, b, run_checked(inputs, name, f, e, layer, b, expected, true, linear_beta));
}

// Experts the layout cannot describe, or a source it cannot stream from, refuse the sink at its creation.
static void refused_case(fixture_inputs & inputs, const std::string & name, fixture & f, int corrupt) {
    char error[512] = {};
    const auto sink = inputs.create(2, 1, layout_of(f, error, sizeof(error), corrupt), error, sizeof(error));
    require(!sink && error[0], name + ": was not refused at creation");
    std::printf("case=%s status=PASS error=%s\n", name.c_str(), error);
}

static ssd_cpu_prefill_stats fail_case(fixture_inputs & inputs, const std::string & name, fixture & f, executor & e, batch b,
        int tokens_override = -1, int slots_override = -1, bool short_read = false, bool allow_prefill_hits = false) {
    tensors meta(f, 1);
    std::vector<float> output(size_t(std::max(b.tokens, 1)) * f.latent + 2, -77);
    char error[512] = {}; ssd_cpu_prefill_stats stats = {};
    const bool ok = ssd_cpu_prefill_run(e.prefill.get(), meta.layer, b.x.data(),
        b.ids.data(), b.weights.data(), slots_override < 0 ? b.slots : slots_override,
        tokens_override < 0 ? b.tokens : tokens_override, 4, 25, output.data() + 1, &stats, error, sizeof(error));
    require(!ok && error[0] && stats.stream.fallback_count == 0, name + ": did not fail closed");
    check_transport(inputs, stats.stream, false, true, allow_prefill_hits);
    cache_snapshot(e.sink.get(), true);
    require(output.front() == -77 && output.back() == -77, name + ": failed run overwrote output guard");
    if (short_read) { require(stats.stream.read_errors > 0, "short read not counted"); }
    std::printf("case=%s reads=%llu completions=%llu pending=%llu status=PASS error=%s\n", name.c_str(),
        (unsigned long long) stats.stream.read_requests, (unsigned long long) stats.stream.read_completions,
        (unsigned long long) stats.stream.pending_reads, error);
    return stats;
}

static void bounded_decode_hot_import_tests(fixture_inputs & inputs, fixture & f, int threads, int depth);

static void synthetic_tests(fixture_inputs & inputs, int threads, int depth) {
    fixture small; make_synthetic(small);
    // the union's last expert of `late` reads its down from a file the test shrinks while the sink runs
    auto late = synthetic_batch(small, 25);
    std::vector<int32_t> first_touch;
    for (int32_t id : late.ids) {
        if (id >= 0 && std::find(first_touch.begin(), first_touch.end(), id) == first_touch.end()) { first_touch.push_back(id); }
    }
    require(first_touch.size() > 2, "late fault fixture lacks valid preceding experts");
    const auto & last_down = small.swappable(first_touch.back(), 2);
    executor e(inputs, small, threads, depth);
    for (int nt : { 1, 2, 25, 64 }) {
        auto b = synthetic_batch(small, nt, nt == 64 ? 16 : 8);
        if (nt == 64) {
            for (int t = 0; t < nt; ++t) { b.ids[size_t(t) * b.slots] = b.ids[size_t(t) * b.slots + 2] = 3; }
        }
        compare_case(inputs, "ub" + std::to_string(nt) + "_holes_duplicate_zero", small, e, 1, b);
    }
    compare_case(inputs, "ub65_slot_order", small, e, 1, synthetic_batch(small, 65, 16));
    auto full = synthetic_batch(small, 2, 16);
    compare_case(inputs, "full16_slots", small, e, 2, full);
    auto empty = synthetic_batch(small, 64);
    std::fill(empty.ids.begin(), empty.ids.end(), -7); std::fill(empty.weights.begin(), empty.weights.end(), 0);
    compare_case(inputs, "all_empty_ub64", small, e, 2, empty);
    compare_case(inputs, "no_slots_ub25", small, e, 1, synthetic_batch(small, 25, 0));
    auto mixed = synthetic_batch(small, 25);
    std::fill(mixed.ids.begin() + 8, mixed.ids.begin() + 16, -7);
    std::fill(mixed.weights.begin() + 8, mixed.weights.begin() + 16, 0);
    compare_case(inputs, "empty_token_inside_batch", small, e, 2, mixed);
    compare_case(inputs, "linear_beta_disabled", small, e, 1, synthetic_batch(small, 2), 0);
    for (int i = 0; i < 4; ++i) {
        compare_case(inputs, "layer_and_batch_reuse", small, e, i % 2 + 1, synthetic_batch(small, i % 2 ? 25 : 2));
    }
    {
        fixture large; large.latent = 512; large.hidden = 256; make_synthetic(large);
        executor wide(inputs, large, threads, depth);
        compare_case(inputs, "non_square_shape", large, wide, 2, synthetic_batch(large, 25));
    }
    // Exercise decode/grouped reuse of the borrowed ring and pool in both directions.
    auto one = synthetic_batch(small, 1);
    auto expected = reference_batch(small, 1, one);
    print_sample("decode_after_prefill", one, run_checked(inputs, "decode_after_prefill", small, e, 1, one, expected, false));
    compare_case(inputs, "prefill_after_decode", small, e, 2, synthetic_batch(small, 25));
    {
        // A prompt pass's workspace, reserved with its graph: the size a pass of that many tokens can need on any
        // routed layer (one expert taking every token), held exactly. A smaller pass's reserve gives the rest back,
        // and the pass's own runs then grow nothing.
        executor r(inputs, small, threads, depth);
        const ggml_type quantized = ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot_type;
        const auto workspace = [&](uint64_t tokens, uint64_t slots) {
            return tokens * (uint64_t(small.hidden) + slots * small.latent) * sizeof(float) +
                tokens * (ggml_row_size(quantized, small.hidden) + ggml_row_size(quantized, small.latent));
        };
        char error[512] = {};
        uint64_t held = 0;
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 64, 16, false, false, &held, error, sizeof(error)), error);
        require(held == workspace(64, 16), "reserve_64x16: workspace " + std::to_string(held) + ", expected " +
            std::to_string(workspace(64, 16)));
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 25, 8, false, false, &held, error, sizeof(error)), error);
        require(held == workspace(25, 8), "reserve_25x8: a smaller pass kept a larger workspace");
        compare_case(inputs, "reserved_pass_ub25", small, r, 1, synthetic_batch(small, 25));
        compare_case(inputs, "reserved_pass_ub25_layer2", small, r, 2, synthetic_batch(small, 25));
        uint64_t after = 0;
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 25, 8, false, false, &after, error, sizeof(error)), error);
        require(after == held, "reserved_pass: a run of the reserved pass grew its workspace");
        // Explicit release returns VM-backed workspace buffers immediately, and subsequent reserve + run recovers cleanly.
        ssd_cpu_prefill_release(nullptr);
        ssd_cpu_prefill_release(r.prefill.get());
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 48, 8, true, true, &after, error, sizeof(error)), error);
        const uint64_t expected_48 =
            48ull * (uint64_t(small.hidden) * 2 + uint64_t(small.latent) + 8ull * small.latent) * sizeof(float) +
            48ull * (ggml_row_size(quantized, small.hidden) + ggml_row_size(quantized, small.latent));
        require(after == expected_48, "reserve_48x8 after release: workspace size mismatch");
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 25, 8, false, false, &after, error, sizeof(error)), error);
        require(after == held, "reserve_25x8 after grow: shrink mismatch");
        compare_case(inputs, "reserved_pass_ub25_after_release", small, r, 1, synthetic_batch(small, 25));
        ssd_cpu_prefill_release(r.prefill.get());
        require(!ssd_cpu_prefill_reserve(r.prefill.get(), 0, 8, false, false, &after, error, sizeof(error)) &&
            !ssd_cpu_prefill_reserve(r.prefill.get(), 25, 17, false, false, &after, error, sizeof(error)) &&
            !ssd_cpu_prefill_reserve(nullptr, 25, 8, false, false, &after, error, sizeof(error)),
            "reserve accepted an empty pass, too many slots or no prefill");
        std::printf("RESERVE case=pass_workspace held_64x16=%llu held_25x8=%llu status=PASS\n",
            (unsigned long long) workspace(64, 16), (unsigned long long) held);
    }
#if defined(__linux__)
    {
        // Tight host envelope + pending compute ticket:
        //  - ssd_cpu_prefill_reserve prices the workspace alongside an open pending ticket (matching reserve_compute_graph);
        //  - a refused reserve releases any previous oversized workspace rather than retaining it;
        //  - ssd_cpu_prefill_release notifies note_known_memory_change (invalidating an open margin interval).
        constexpr uint64_t MiB = 1ull << 20;
        uint64_t cgroup_limit = 600 * MiB;
        uint64_t cgroup_current = 0;
        auto owner = std::make_shared<ssd::host::process_arbiter>([&](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(cgroup_limit) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.current") { out = std::to_string(cgroup_current) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
            if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
            if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
            if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
            if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
            return false;
        });
        auto made = owner->make_client();
        require(bool(made), "budget test client failed: " + made.error);
        auto client = std::move(made.value);
        fixture_inputs tight = inputs;
        tight.runtime.host = client.get();
        executor r(tight, small, threads, depth);
        char error[512] = {};
        uint64_t held = 0;
        // 600 MiB limit - 512 MiB reserve = 88 MiB envelope surplus: 64x16 workspace (~2.5 MiB) fits.
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 64, 16, false, false, &held, error, sizeof(error)), error);
        require(held > 0, "tight_budget: expected non-zero held workspace");
        // Hold an 86 MiB pending ticket (simulating compute graph room_ticket): only 2 MiB remains below reserve,
        // so a 256x16 (~10 MiB) workspace reserve must be refused AND release the previous 64x16 workspace.
        auto pending_graph = client->take(86 * MiB, 0, ssd::host::requester::outside);
        require(bool(pending_graph), "tight_budget: pending graph ticket failed: " + pending_graph.error);
        uint64_t refused_held = 12345;
        require(!ssd_cpu_prefill_reserve(r.prefill.get(), 256, 16, false, false, &refused_held, error, sizeof(error)),
            "tight_budget: oversized workspace was admitted alongside pending graph ticket");
        require(refused_held == 0, "tight_budget: refused reserve did not zero held_bytes");
        // Cancel pending ticket: smaller pass now fits and runs cleanly.
        pending_graph.value.cancel();
        require(ssd_cpu_prefill_reserve(r.prefill.get(), 25, 8, false, false, &held, error, sizeof(error)), error);
        require(held > 0, "tight_budget: smaller reserve failed after pending ticket cancel");
        compare_case(tight, "tight_budget_after_refusal", small, r, 1, synthetic_batch(small, 25));
        ssd_cpu_prefill_release(r.prefill.get());
        std::printf("RESERVE case=tight_budget_pending_ticket status=PASS\n");
    }
#endif

    auto bad = synthetic_batch(small, 2);
    bad.ids[0] = small.experts; fail_case(inputs, "out_of_range_id", small, e, bad);
    bad = synthetic_batch(small, 2); bad.weights[0] = -1; fail_case(inputs, "negative_live_weight", small, e, bad);
    bad.weights[0] = std::numeric_limits<float>::infinity(); fail_case(inputs, "infinite_live_weight", small, e, bad);
    bad.weights[0] = std::numeric_limits<float>::quiet_NaN(); fail_case(inputs, "nan_live_weight", small, e, bad);
    bad = synthetic_batch(small, 2); bad.x[0] = std::numeric_limits<float>::infinity(); fail_case(inputs, "nonfinite_input", small, e, bad);
    bad = synthetic_batch(small, 2);
    fail_case(inputs, "zero_tokens", small, e, bad, 0);
    fail_case(inputs, "too_many_tokens", small, e, bad, 2049);
    fail_case(inputs, "too_many_slots", small, e, bad, -1, 17);
    compare_case(inputs, "recovery_after_invalid_inputs", small, e, 2, synthetic_batch(small, 2));
    // what the layout cannot describe refuses the sink at its creation
    refused_case(inputs, "noncontiguous_up_stride", small, 1);
    refused_case(inputs, "wrong_gate_type", small, 2);
    refused_case(inputs, "wrong_down_shape", small, 3);
    for (auto fault : { fixture::missing, fixture::wrong_size }) {
        small.fault = fault;
        refused_case(inputs, "resolver_fault_" + std::to_string(fault), small, 0);
        small.fault = fixture::none;
    }
    {
        const int direct_fd = small.fd;
        small.fd = ssd::platform::open_buffered(small.path.c_str());
        require(small.fd >= 0, "buffered test open failed");
        refused_case(inputs, "buffered_fd_rejected", small, 0);
        ssd::platform::close_fd(small.fd); small.fd = direct_fd;
    }
    {
        const test_layout::shrunk_role shrunk(last_down);
        fail_case(inputs, "last_expert_short_read", small, e, late, -1, -1, true);
    }
    compare_case(inputs, "recovery_after_last_expert_short_read", small, e, 2, synthetic_batch(small, 25));
    executor serial(inputs, small, 2, 1);
    compare_case(inputs, "one_compute_ring1", small, serial, 1, synthetic_batch(small, 25));
    bounded_decode_hot_import_tests(inputs, small, threads, depth);
    std::printf("SYNTHETIC_CPU_PREFILL_OK\n");
}

static void configure_cache(executor & e, uint64_t bytes, const std::vector<int32_t> & layers, int quota) {
    char error[512] = {};
    require(ssd_cpu_sink_cache_configure(e.sink.get(), bytes, layers.data(), int(layers.size()), quota,
            error, sizeof(error)), std::string("fused cache configure: ") + error);
    require(cache_snapshot(e.sink.get(), true).budget_bytes == bytes, "fused cache budget was not retained");
}

static void begin_decode(executor & e, uint64_t epoch, uint64_t token) {
    char error[512] = {};
    require(ssd_cpu_sink_cache_begin(e.sink.get(), epoch, token, true, error, sizeof(error)),
            std::string("fused decode begin: ") + error);
}

static batch one_token(const fixture & f, const std::vector<int32_t> & ids, const std::vector<float> & weights) {
    require(ids.size() == weights.size(), "bad fused decode fixture");
    auto result = synthetic_batch(f, 1, int(ids.size()));
    result.ids = ids; result.weights = weights;
    return result;
}

static sample_result decode_cache_case(fixture_inputs & inputs, const std::string & name, fixture & f, executor & e, int layer,
        const batch & b, uint64_t hits, uint64_t admitted) {
    require(b.tokens == 1, "cache phase must represent one logical token");
    const auto expected = reference_batch(f, layer, b);
    auto result = run_checked(inputs, name, f, e, layer, b, expected, false, 25, hits, admitted);
    print_sample(name, b, result);
    return result;
}

static void bounded_decode_hot_import_tests(fixture_inputs & inputs, fixture & f, int threads, int depth) {
    struct mock_decode_state {
        struct range { const char * base; size_t bytes; };
        std::vector<range> active;
        uint64_t cache_regs = 0, cache_unregs = 0, reg_attempts = 0;
        uint64_t active_cache_bytes = 0, peak_cache_bytes = 0;
        size_t pass_bytes = 0;
        size_t last_cache_reg_bytes = 0;
        size_t min_cache_bytes = 0;
        uint64_t host_launches = 0, prefill_launches = 0;
        size_t last_batch_size = 0, last_batch_covered = 0;
        double host_call_us = 0.0, host_expert_us = 1e6;
        bool accept_host_launch = false;
        bool fail_regs = false;
        int reg_delay_us = 0;
        bool overlap_error = false;
        std::vector<int32_t> accepted_rows;
        std::vector<int32_t> prepared_experts;
        const fixture * verify_fixture = nullptr;
        int verify_layer = 1;
        uint64_t host_role_checks = 0, prefill_ram_role_checks = 0, prefill_ssd_role_checks = 0;
        uint64_t align_errors = 0, payload_errors = 0;
        int latent = 0;
    };
    static mock_decode_state * active_mock = nullptr;
    struct mock_scope {
        mock_decode_state *& slot;
        mock_scope(mock_decode_state *& s, mock_decode_state * v) : slot(s) { slot = v; }
        ~mock_scope() { slot = nullptr; }
    };
    static int mock_ctx = 0;

    static const ssd_vram_tier_api api = { 3, sizeof(ssd_vram_tier_api),
        [](uint64_t, char *, size_t) -> void * { return &mock_ctx; }, [](void *) {},
        [](void *, const ssd_expert_layout * lay, char *, size_t) {
            if (active_mock && lay) { active_mock->latent = lay->latent; }
            return 0;
        },
        [](void *, uint64_t, uint64_t, int, char *, size_t) { return 0; },
        [](void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; },
        [](void *, float * contrib, size_t stride, char *, size_t) {
            if (active_mock && contrib && active_mock->latent > 0) {
                for (int32_t row : active_mock->accepted_rows) {
                    if (row >= 0) {
                        std::fill_n(contrib + size_t(row) * stride, size_t(active_mock->latent), 0.0f);
                    }
                }
                active_mock->accepted_rows.clear();
            }
            return 0;
        },
        [](void *, char *, size_t) {
            if (active_mock) { active_mock->accepted_rows.clear(); }
            return 0;
        } };
    static const ssd_vram_format_api format_api = { 5, sizeof(ssd_vram_format_api),
        [](void *, const ssd_vram_request * reqs, int count, int * slots, char *, size_t) {
            std::fill(slots, slots + count, -1);
            if (active_mock) {
                active_mock->accepted_rows.clear();
                active_mock->prepared_experts.resize(size_t(count));
                for (int i = 0; i < count; ++i) { active_mock->prepared_experts[size_t(i)] = reqs[i].expert; }
            }
            return 0;
        },
        [](void *, const void *, size_t, const ssd_vram_activation *, char *, size_t) { return 0; },
        [](void *, const ssd_vram_request * reqs, int count, int, int * slots, char *, size_t) {
            std::fill(slots, slots + count, -1);
            if (active_mock) {
                active_mock->accepted_rows.clear();
                active_mock->prepared_experts.resize(size_t(count));
                for (int i = 0; i < count; ++i) { active_mock->prepared_experts[size_t(i)] = reqs[i].expert; }
            }
            return 0;
        },
        [](void *, const void *, size_t, const int32_t *, const int32_t *, const float *, int,
           const ssd_vram_activation *, char *, size_t) { return 0; } };
    static const ssd_vram_prefill_api prefill_api = { 12, sizeof(ssd_vram_prefill_api),
        [](void *, const ssd_vram_request * reqs, int count, int * slots, char *, size_t) {
            std::fill(slots, slots + count, -1);
            if (active_mock) {
                active_mock->prepared_experts.resize(size_t(count));
                for (int i = 0; i < count; ++i) { active_mock->prepared_experts[size_t(i)] = reqs[i].expert; }
            }
            return 0;
        },
        [](void *) { return 1; },
        [](void *, const void *, size_t, const int32_t *, const float *, int, int,
           const ssd_vram_prefill_transient * transient, int count, const ssd_vram_prefill_launch *,
           char *, size_t) {
            ++active_mock->prefill_launches;
            for (int i = 0; i < count; ++i) {
                const auto & t = transient[i];
                if (t.source == SSD_VRAM_PREFILL_TRANSIENT_RAM) {
                    for (int r = 0; r < 3; ++r) {
                        const char * p = static_cast<const char *>(t.role[r]);
                        bool covered = false;
                        for (const auto & rg : active_mock->active) {
                            if (p >= rg.base && p < rg.base + rg.bytes) { covered = true; break; }
                        }
                        if (!covered) { return 1; }
                        if (active_mock->verify_fixture) {
                            ++active_mock->prefill_ram_role_checks;
                            if ((uintptr_t(p) & 255u) != 0) { ++active_mock->align_errors; }
                            if (t.request_index >= 0 && size_t(t.request_index) < active_mock->prepared_experts.size()) {
                                const int32_t eid = active_mock->prepared_experts[size_t(t.request_index)];
                                const auto it = active_mock->verify_fixture->entries.find(
                                    { tensor_name(active_mock->verify_layer, r), eid });
                                if (it == active_mock->verify_fixture->entries.end() ||
                                        std::memcmp(p, it->second.data.data(), it->second.raw_bytes) != 0) {
                                    ++active_mock->payload_errors;
                                }
                            } else {
                                ++active_mock->payload_errors;
                            }
                        }
                    }
                }
                if (t.stage) {
                    if (t.stage(t.stage_context, t.request_index, 0)) {
                        if (t.source == SSD_VRAM_PREFILL_TRANSIENT_SSD && active_mock->verify_fixture) {
                            for (int r = 0; r < 3; ++r) {
                                const void * p = t.role[r];
                                ++active_mock->prefill_ssd_role_checks;
                                if ((uintptr_t(p) & 255u) != 0) { ++active_mock->align_errors; }
                                if (t.request_index >= 0 && size_t(t.request_index) < active_mock->prepared_experts.size()) {
                                    const int32_t eid = active_mock->prepared_experts[size_t(t.request_index)];
                                    const auto it = active_mock->verify_fixture->entries.find(
                                        { tensor_name(active_mock->verify_layer, r), eid });
                                    if (it == active_mock->verify_fixture->entries.end() ||
                                            std::memcmp(p, it->second.data.data(), it->second.raw_bytes) != 0) {
                                        ++active_mock->payload_errors;
                                    }
                                } else {
                                    ++active_mock->payload_errors;
                                }
                            }
                        }
                        t.stage(t.stage_context, t.request_index, 1);
                    }
                }
            }
            return 0;
        },
        [](void *, float *, size_t, ssd_vram_prefill_stats * st, char *, size_t) {
            if (st) { *st = {}; }
            return 0;
        },
        [](void *, char *, size_t) { return 0; },
        [](void *) { return 0; },
        [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * a, char *, size_t) {
            if (a) { *a = 0; } return 0; },
        [](void *, ssd_vram_prefill_lane * out) {
            *out = {};
            out->engine = SSD_VRAM_PREFILL_ENGINE_BATCHED;
            out->vector_tokens = 1;
            out->in_place = 1;
            out->post_norm = 1;
        },
        [](void *, const int32_t *, int, char *, size_t) { return 0; },
        [](void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; },
        [](void *, int32_t, char *, size_t) { return 0; } };
    static const ssd_vram_elastic_api elastic_api = { 8, sizeof(ssd_vram_elastic_api),
        [](void *, int, char *, size_t) { return 0; }, [](void *, int, char *, size_t) { return 0; },
        [](void *, char *, size_t) { return 0; },
        [](void *, int * s, char *, size_t) { *s = 0; return 0; },
        [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * c, char *, size_t) {
            *c = 0; return 0; },
        [](void *, int tokens, char *, size_t) {
            active_mock->pass_bytes = size_t(tokens) * active_mock->latent * sizeof(float);
            return 0;
        } };
    static const ssd_vram_host_api host_api = { 3, sizeof(ssd_vram_host_api),
        [](void *) { return 1; },
        [](void *, const ssd_vram_host_job * jobs, int count, int * accepted, char *, size_t) {
            ++active_mock->host_launches;
            active_mock->last_batch_size = size_t(count);
            active_mock->last_batch_covered = 0;
            for (int i = 0; i < count; ++i) {
                bool covered = true;
                for (int r = 0; r < 3; ++r) {
                    const char * p = static_cast<const char *>(jobs[i].role[r]);
                    if (active_mock->verify_fixture) {
                        ++active_mock->host_role_checks;
                        if ((uintptr_t(p) & 255u) != 0) { ++active_mock->align_errors; }
                        if (jobs[i].row >= 0 && size_t(jobs[i].row) < active_mock->prepared_experts.size()) {
                            const int32_t eid = active_mock->prepared_experts[size_t(jobs[i].row)];
                            const auto it = active_mock->verify_fixture->entries.find(
                                { tensor_name(active_mock->verify_layer, r), eid });
                            if (it == active_mock->verify_fixture->entries.end() ||
                                    std::memcmp(p, it->second.data.data(), it->second.raw_bytes) != 0) {
                                ++active_mock->payload_errors;
                            }
                        } else {
                            ++active_mock->payload_errors;
                        }
                    }
                    bool role_ok = false;
                    for (const auto & rg : active_mock->active) {
                        if (p >= rg.base && p < rg.base + rg.bytes) { role_ok = true; break; }
                    }
                    if (!role_ok) { covered = false; }
                }
                if (covered) { ++active_mock->last_batch_covered; }
            }
            if (active_mock->accept_host_launch) {
                for (int i = 0; i < count; ++i) { active_mock->accepted_rows.push_back(jobs[i].row); }
                if (accepted) { *accepted = 1; }
            } else {
                if (accepted) { *accepted = 0; }
            }
            return 0;
        },
        [](void *, double * r, double * h) {
            *r = 0.0;
            *h = active_mock ? active_mock->host_expert_us : 1e6;
        },
        [](void *, const void * p, size_t bytes, char *, size_t) {
            const bool is_cache = bytes >= active_mock->min_cache_bytes;
            if (is_cache) { ++active_mock->reg_attempts; }
            if (active_mock->reg_delay_us > 0 && is_cache) {
                const auto until = std::chrono::steady_clock::now() +
                    std::chrono::microseconds(active_mock->reg_delay_us);
                while (std::chrono::steady_clock::now() < until) {}
            }
            if (active_mock->fail_regs && is_cache) { return 1; }
            const char * b = static_cast<const char *>(p);
            for (const auto & rg : active_mock->active) {
                if (b < rg.base + rg.bytes && rg.base < b + bytes) {
                    active_mock->overlap_error = true;
                    return 1;
                }
            }
            active_mock->active.push_back({ b, bytes });
            if (is_cache) {
                ++active_mock->cache_regs;
                active_mock->last_cache_reg_bytes = bytes;
                active_mock->active_cache_bytes += bytes;
                active_mock->peak_cache_bytes = std::max(active_mock->peak_cache_bytes, active_mock->active_cache_bytes);
            }
            return 0;
        },
        [](void *, const void * p, char *, size_t) {
            const char * b = static_cast<const char *>(p);
            for (size_t i = 0; i < active_mock->active.size(); ++i) {
                if (active_mock->active[i].base == b) {
                    const size_t bytes = active_mock->active[i].bytes;
                    active_mock->active.erase(active_mock->active.begin() + std::ptrdiff_t(i));
                    if (bytes >= active_mock->min_cache_bytes) {
                        ++active_mock->cache_unregs;
                        active_mock->active_cache_bytes = active_mock->active_cache_bytes >= bytes
                            ? active_mock->active_cache_bytes - bytes : 0;
                    }
                    return 0;
                }
            }
            return 1;
        },
        [](void *, ssd_vram_host_costs * c) {
            *c = {};
            c->vector_tokens = 1;
            c->in_place = 1;
            c->in_place_only = SSD_VRAM_IN_PLACE_BOUNDED;
            c->host_call_us = active_mock ? active_mock->host_call_us : 0.0;
            c->host_expert_us = active_mock ? active_mock->host_expert_us : 1e6;
        } };
    static const ssd::gpu::settings_api settings_api = {};
    static const ssd::gpu::testing::api testing_api = { 3, sizeof(ssd::gpu::testing::api),
        [](uint64_t, const ssd::gpu::testing::tier_options *, char *, size_t) noexcept -> void * {
            return &mock_ctx; } };
    static const ssd::gpu::provider_v1 provider = { 2, sizeof(ssd::gpu::provider_v1), &api, nullptr, &format_api,
        &prefill_api, &elastic_api, nullptr, &host_api, nullptr, &settings_api, &testing_api, nullptr,
        [](int) { return true; }, [](ggml_backend_t) { return 0; },
        [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept { return true; },
        [](ggml_backend_t) -> void * { return nullptr; } };

    // On Linux without a finite cgroup envelope (default ctest), supply an isolated 4 GiB mock host arbiter
    // so bounded decode hot-window tests run unconditionally on Linux, macOS, and Windows.
    ssd::host::context_client * host_client = inputs.runtime.host;
#if defined(__linux__)
    std::shared_ptr<ssd::host::process_arbiter> mock_arbiter;
    std::unique_ptr<ssd::host::context_client> mock_client;
    if (!host_client) {
        constexpr uint64_t MiB = 1ull << 20;
        mock_arbiter = std::make_shared<ssd::host::process_arbiter>([](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(4096ull * MiB) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.current") { out = "0\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
            if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
            if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
            if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
            if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
            return false;
        });
        auto made = mock_arbiter->make_client();
        require(bool(made), "bounded decode test host arbiter client failed: " + made.error);
        mock_client = std::move(made.value);
        host_client = mock_client.get();
    }
#endif

    const uint64_t unit = count_routes(f, 1, one_token(f, { 0 }, { 1 }), false).bytes;
    const uint64_t page = uint64_t(ssd::platform::page_size());
    const uint64_t slot_unit = ((unit + page - 1) / page) * page;

    auto make_local = [&](uint64_t probe_min_bytes) {
        fixture_inputs local = inputs;
        local.set("ready_first", "1");
        local.set("early_up_gate", "1");
        local.set("role_major", "1");
        local.set("nonblocking_down_sched", "1");
        local.set("cache_policy", "count_decay2");
        local.set("cache_allocation", "uniform");
        local.set("cache_keep", "1");
        local.set("cache_prefill_read", "1");
        local.set("cache_partial_reclaim", "1");
        local.set("vram_budget", "1");
        local.set("vram_prefill", "1");
        local.set("decode_import_window_bytes", std::to_string(2 * slot_unit).c_str());
        local.set("decode_import_cap_bytes", std::to_string(4 * slot_unit).c_str());
        local.set("decode_import_probe_min_bytes", std::to_string(probe_min_bytes).c_str());
        ssd::runtime_services services;
        services.host = host_client;
        services.gpu = &provider;
        services.gpu_device = 0;
        local.set_runtime_services(services);
        return local;
    };

    // The heap recheck may still admit the graph. Only a subsequent host refusal rolls back the pass.
    {
        mock_decode_state mock;
        mock_scope guard(active_mock, &mock);
        fixture_inputs local = make_local(0);
        auto host = std::make_shared<ssd::host::process_arbiter>()->make_client();
        require(bool(host), "pass rollback host client: " + host.error);
        if (!local.runtime.host) { local.runtime.host = host.value.get(); }
        executor ex(local, f, threads, depth);
        char error[512] = {};
        const auto initial = mock.pass_bytes;
        require(ssd_cpu_sink_vram_reserve_pass(ex.sink.get(), 1024, error, sizeof(error)), error);
        const auto reserved = mock.pass_bytes;
        require(reserved > initial, "pass did not reserve GPU working memory");
        require(ssd_cpu_sink_vram_reserve_pass(ex.sink.get(), 0, error, sizeof(error)), error);
        require(mock.pass_bytes == reserved, "an import-only heap recheck released the live pass");
        // Ask for an impossible graph ticket without allocating any physical pages.
        const auto room = local.runtime.host->take(1ull << 60, 0);
        require(!room && room.code == ssd::status::resource, "expected a late host budget refusal");
        require(ssd_cpu_sink_vram_release_pass(ex.sink.get(), error, sizeof(error)), error);
        require(mock.pass_bytes == initial, "host refusal leaked the GPU pass");
    }

    double est_cpu_exp_us = 0.0;
    auto run_decode_step = [&](executor & ex, uint64_t epoch, uint64_t token, int layer,
            const std::vector<int32_t> & ids, uint64_t expected_hits, uint64_t expected_admit) {
        begin_decode(ex, epoch, token);
        std::vector<float> weights(ids.size(), 1.0f / float(ids.size()));
        const auto b = one_token(f, ids, weights);
        std::vector<float> out(size_t(f.latent), 0.0f);
        ssd_cpu_sink_stats st = {};
        char err[512] = {};
        require(ssd_cpu_sink_run(ex.sink.get(), layer, b.x.data(), b.ids.data(), b.weights.data(),
                b.slots, 4.0f, 25.0f, out.data(), &st, err, sizeof(err)),
                std::string("bounded decode step failed: ") + err);
        require(st.cache_hits == expected_hits && st.cache_admitted == expected_admit,
                "bounded decode step cache hit/admit mismatch");
        if (expected_admit == 0 && st.experts > 0) {
            const double per = (st.up_gate_us + st.hidden_quantize_us + st.down_reduce_us) / double(st.experts);
            if (per > 0.0) {
                for (uint64_t k = 0; k < st.experts; ++k) {
                    est_cpu_exp_us = est_cpu_exp_us > 0.0 ? 0.9 * est_cpu_exp_us + 0.1 * per : per;
                }
            }
        }
    };

    // Sub-tests A-D: ALL-hit tracking with 0 gpu_batch, committed-only partial-window upgrade,
    // prioritized zero-copy GPU placement, strict cap + thrash protection + cold LRU eviction,
    // prefill transition cleanup, before_discard/host_unlock unregistration, and teardown cleanup.
    {
        mock_decode_state mock;
        mock.min_cache_bytes = size_t(slot_unit);
        mock_scope guard(active_mock, &mock);
        fixture_inputs local = make_local(0);
        uint64_t tok = 1;
        {
            executor ge(local, f, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(ge.sink.get(), 12 * slot_unit, layers.data(),
                    int(layers.size()), 6, error, sizeof(error)),
                    std::string("bounded decode cache configure: ") + error);

            // A1: Admit only slot 0 (expert 1); slot 1 in window 0 is NOT committed yet.
            // With host_expert_us=1e6, gpu_batch takes 0 experts, yet ALL-hit tracking must promote [0, 1)
            // on hit 2 without including uncommitted slot 1.
            run_decode_step(ge, 21, tok++, 1, { 1 }, 0, 1);
            run_decode_step(ge, 21, tok++, 1, { 1 }, 1, 0);
            require(mock.cache_regs == 0 && mock.host_launches == 0,
                    "bounded decode registered before reaching initial hit threshold 2");
            run_decode_step(ge, 21, tok++, 1, { 1 }, 1, 0);
            require(mock.host_launches == 0 && mock.cache_regs == 1 &&
                    mock.last_cache_reg_bytes == size_t(slot_unit) &&
                    mock.active_cache_bytes == slot_unit && !mock.overlap_error,
                    "ALL-hit tracking failed to promote committed-only span [0,1) while gpu_batch=0");

            // A2: Admit slot 1 (expert 2); once uncovered hits in window 0 reach adaptive threshold,
            // window 0 must upgrade cleanly from [0, 1) to coalesced [0, 2) with zero overlap.
            run_decode_step(ge, 21, tok++, 1, { 2 }, 0, 1);
            const uint64_t regs_before_upgrade = mock.cache_regs;
            for (int rep = 0; rep < 16 && mock.cache_regs == regs_before_upgrade; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 2 }, 1, 0);
            }
            require(!mock.overlap_error && mock.cache_regs == regs_before_upgrade + 1 &&
                    mock.cache_unregs == 1 && mock.last_cache_reg_bytes == size_t(2 * slot_unit) &&
                    mock.active_cache_bytes == 2 * slot_unit,
                    "window 0 did not upgrade cleanly from [0,1) to coalesced [0,2)");

            // B: Seed windows 1 ([2,4)={3,4}) and 2 ([4,6)={5,6}), promote window 1 to reach cap (4*slot_unit),
            // and verify plan_decode_layer prioritizes covered RAM hits ({1,2}) ahead of uncovered ({5,6}).
            run_decode_step(ge, 21, tok++, 1, { 3, 4, 5, 6 }, 0, 4);
            const uint64_t regs_before_w1 = mock.cache_regs;
            for (int rep = 0; rep < 16 && mock.cache_regs == regs_before_w1; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 3, 4 }, 2, 0);
            }
            require(mock.cache_regs == regs_before_w1 + 1 &&
                    mock.last_cache_reg_bytes == size_t(2 * slot_unit) &&
                    mock.active_cache_bytes == 4 * slot_unit,
                    "window 1 did not coalesce [2,4) into 2-slot decode window");

            run_decode_step(ge, 21, tok++, 1, { 1, 2 }, 2, 0);
            run_decode_step(ge, 21, tok++, 1, { 3, 4 }, 2, 0);
            mock.host_call_us = 0.0;
            mock.host_expert_us = std::max(0.1, est_cpu_exp_us > 0.0 ? est_cpu_exp_us : 10.0);
            mock.accept_host_launch = true;
            mock.last_batch_size = mock.last_batch_covered = 0;
            run_decode_step(ge, 21, tok++, 1, { 5, 6, 1, 2 }, 4, 0);
            require(mock.host_launches >= 1 && mock.last_batch_size >= 1 &&
                    mock.last_batch_covered == std::min<size_t>(mock.last_batch_size, 2),
                    "plan_decode_layer did not prioritize zero-copy covered RAM hits ahead of uncovered hits");
            mock.host_expert_us = 1e6;
            mock.accept_host_launch = false;

            // C: Strict cap enforcement + LRU thrash protection + cold LRU eviction.
            // Refresh windows 0 and 1, then hit window 2 for 12 layers (24 hits >= max threshold 16):
            // both windows 0 and 1 are < 32 layers old, so neither may be evicted.
            run_decode_step(ge, 21, tok++, 1, { 1, 2 }, 2, 0);
            run_decode_step(ge, 21, tok++, 1, { 3, 4 }, 2, 0);
            const uint64_t regs_at_cap = mock.cache_regs;
            const uint64_t unregs_at_cap = mock.cache_unregs;
            for (int rep = 0; rep < 12; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 5, 6 }, 2, 0);
            }
            require(mock.cache_regs == regs_at_cap && mock.cache_unregs == unregs_at_cap &&
                    mock.active_cache_bytes == 4 * slot_unit && mock.peak_cache_bytes <= 4 * slot_unit,
                    "bounded decode thrashed hot working-set windows or exceeded cap");

            // Keep window 1 hot for 22 more layers while window 0 ages past 32 idle layers (12 + 22 + 1 = 35 >= 32).
            for (int rep = 0; rep < 22; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 3, 4 }, 2, 0);
            }
            require(mock.cache_regs == regs_at_cap && mock.cache_unregs == unregs_at_cap,
                    "keeping window 1 hot unexpectedly modified decode registrations");

            // Next hit to window 2 must evict cold LRU victim window 0 and promote window 2 while keeping window 1.
            run_decode_step(ge, 21, tok++, 1, { 5, 6 }, 2, 0);
            require(!mock.overlap_error && mock.cache_unregs == unregs_at_cap + 1 &&
                    mock.cache_regs == regs_at_cap + 1 &&
                    mock.last_cache_reg_bytes == size_t(2 * slot_unit) &&
                    mock.active_cache_bytes == 4 * slot_unit && mock.peak_cache_bytes <= 4 * slot_unit,
                    "cold LRU eviction did not replace window 0 with window 2 within cap");

            // Verify exact LRU residency: windows 1 ({3,4}) and 2 ({5,6}) are covered; evicted window 0 ({1,2}) is not.
            mock.host_call_us = 0.0;
            mock.host_expert_us = 0.01;
            mock.accept_host_launch = true;
            mock.last_batch_size = mock.last_batch_covered = 0;
            run_decode_step(ge, 21, tok++, 1, { 3, 4 }, 2, 0);
            require(mock.last_batch_size >= 1 && mock.last_batch_covered == mock.last_batch_size,
                    "hot window 1 was unexpectedly evicted instead of cold window 0");
            mock.last_batch_size = mock.last_batch_covered = 0;
            run_decode_step(ge, 21, tok++, 1, { 5, 6 }, 2, 0);
            require(mock.last_batch_size >= 1 && mock.last_batch_covered == mock.last_batch_size,
                    "newly promoted window 2 was not covered zero-copy");
            mock.last_batch_size = mock.last_batch_covered = 0;
            run_decode_step(ge, 21, tok++, 1, { 1, 2 }, 2, 0);
            require(mock.last_batch_size == 0 && mock.last_batch_covered == 0,
                    "evicted cold window 0 was unexpectedly launched copy-backed to GPU");
            mock.host_expert_us = 1e6;
            mock.accept_host_launch = false;

            // C2: Hotter-victim protection: window 1 accumulated >= 50 active hits, so after 35 idle layers
            // (>= min_idle_layers=32, < 2*min_idle_layers=64), a cooler challenger window 0 (<= 18 hits) must NOT evict it.
            const uint64_t regs_before_c2 = mock.cache_regs;
            const uint64_t unregs_before_c2 = mock.cache_unregs;
            for (int rep = 0; rep < 35; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 5, 6 }, 2, 0);
            }
            for (int rep = 0; rep < 8; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 1, 2 }, 2, 0);
            }
            require(mock.cache_regs == regs_before_c2 && mock.cache_unregs == unregs_before_c2,
                    "cooler challenger window evicted a hotter active window before 2*min_idle_layers");

            // D1: Prefill transition releases all decode windows cleanly before registering prefill regions (zero overlap).
            auto grp = synthetic_batch(f, 32, 4);
            for (int t = 0; t < 32; ++t) {
                for (int s = 0; s < 4; ++s) {
                    grp.ids[size_t(t) * 4 + size_t(s)] = s + 1;
                    grp.weights[size_t(t) * 4 + size_t(s)] = 0.25f;
                }
            }
            tensors meta(f, 1);
            std::vector<float> prefill_out(size_t(grp.tokens) * f.latent, 0.0f);
            ssd_cpu_prefill_stats pst = {};
            require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, grp.x.data(), grp.ids.data(), grp.weights.data(),
                    grp.slots, grp.tokens, 4, 25, prefill_out.data(), &pst, error, sizeof(error)),
                    std::string("prefill after bounded decode windows failed: ") + error);
            require(!mock.overlap_error && mock.prefill_launches == 1,
                    "prefill transition overlapped decode windows or skipped GPU prefill");

            // D2: Returning to decode releases prefill regions; re-promoting window 0 then cache_reset exercises
            // before_discard -> host_unlock overlap unregistration directly.
            begin_decode(ge, 21, tok++);
            require(mock.active_cache_bytes == 0, "decode transition did not release prefill regions");
            for (int rep = 0; rep < 16 && mock.active_cache_bytes == 0; ++rep) {
                run_decode_step(ge, 21, tok++, 1, { 1, 2 }, 2, 0);
            }
            require(mock.active_cache_bytes == 2 * slot_unit,
                    "failed to re-promote decode window before before_discard check");
            ssd_cpu_sink_cache_reset(ge.sink.get());
            require(mock.active_cache_bytes == 0 && mock.cache_regs == mock.cache_unregs,
                    "before_discard / host_unlock did not unregister active decode windows");

            // D3: Re-seed and promote a decode window, then destroy sink to verify teardown releases all windows.
            run_decode_step(ge, 22, 1, 1, { 1, 2 }, 0, 2);
            for (int rep = 0; rep < 16 && mock.active_cache_bytes == 0; ++rep) {
                run_decode_step(ge, 22, uint64_t(2 + rep), 1, { 1, 2 }, 2, 0);
            }
            require(mock.active_cache_bytes == 2 * slot_unit,
                    "failed to re-promote decode window before teardown check");
        }
        require(!mock.overlap_error && mock.cache_regs == mock.cache_unregs && mock.active.empty(),
                "bounded decode teardown leaked an imported host window or ring buffer");
        std::printf("BOUNDED_DECODE_WINDOW_IMPORT_OK regs=%llu unregs=%llu peak_bytes=%llu\n",
            (unsigned long long) mock.cache_regs, (unsigned long long) mock.cache_unregs,
            (unsigned long long) mock.peak_cache_bytes);
    }

    // Sub-test E: Slow-driver (> 2500 us/MB) graceful disable after bulk probe registration.
    {
        mock_decode_state mock;
        mock.min_cache_bytes = size_t(slot_unit);
        mock.reg_delay_us = 2000; // >= 2000 us for <= 0.20 MB -> >= 10000 us/MB > 2500 us/MB
        mock_scope guard(active_mock, &mock);
        fixture_inputs local = make_local(2 * slot_unit);
        {
            executor ge(local, f, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(ge.sink.get(), 8 * slot_unit, layers.data(),
                    int(layers.size()), 4, error, sizeof(error)),
                    std::string("slow decode cache configure: ") + error);
            uint64_t tok = 1;
            run_decode_step(ge, 23, tok++, 1, { 1, 2, 3, 4 }, 0, 4);
            // First window probe (2 hits in one layer == threshold 2) registers window 0 and trips > 2500 us/MB.
            run_decode_step(ge, 23, tok++, 1, { 1, 2 }, 2, 0);
            require(mock.cache_regs == 1 && mock.reg_attempts == 1,
                    "slow decode driver probe did not register initial window");
            // Subsequent hot hits on window 1 must not register once decode_disabled is tripped.
            for (int rep = 0; rep < 20; ++rep) {
                run_decode_step(ge, 23, tok++, 1, { 3, 4 }, 2, 0);
            }
            require(mock.cache_regs == 1 && mock.reg_attempts == 1,
                    "slow decode driver (> 2500 us/MB) did not disable further decode window imports");
        }
        require(mock.cache_regs == 1 && mock.cache_unregs == 1 && mock.active.empty(),
                "slow decode driver teardown leaked imported window");
    }

    // Sub-test F: Initial registration failure streak (decode_registered == 0 && decode_failures >= 2) disables cleanly.
    {
        mock_decode_state mock;
        mock.min_cache_bytes = size_t(slot_unit);
        mock.fail_regs = true;
        mock_scope guard(active_mock, &mock);
        fixture_inputs local = make_local(0);
        {
            executor ge(local, f, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(ge.sink.get(), 8 * slot_unit, layers.data(),
                    int(layers.size()), 4, error, sizeof(error)),
                    std::string("failing decode cache configure: ") + error);
            uint64_t tok = 1;
            run_decode_step(ge, 24, tok++, 1, { 1, 2 }, 0, 2);
            for (int rep = 0; rep < 10; ++rep) {
                run_decode_step(ge, 24, tok++, 1, { 1, 2 }, 2, 0);
            }
            require(mock.reg_attempts == 2 && mock.cache_regs == 0,
                    "decode window imports did not disable after 2 initial registration failures");
        }
        require(mock.active.empty(), "failing decode import test left active ranges");
    }

    // Sub-test G: payload_align_zero for GGUF-like 32B-shifted file offsets on SSD_VRAM_IN_PLACE_BOUNDED.
    // Verifies 256B alignment and byte-exact payloads for GPU decode (RAM hit & ring SSD read), GPU prefill
    // (RAM & SSD transients), and exact numerical parity for CPU decode (cold admit & hot hit) and CPU prefill.
    {
        fixture shifted;
        make_synthetic(shifted, 32);
        require((shifted.entries.at({ tensor_name(1, 0), 0 }).offset & 255u) == 32u,
                "shifted fixture did not produce non-256B-aligned extent offsets");
        mock_decode_state mock;
        mock.min_cache_bytes = size_t(slot_unit);
        mock.verify_fixture = &shifted;
        mock.verify_layer = 1;
        mock_scope guard(active_mock, &mock);
        fixture_inputs local = make_local(0);
        {
            executor ge(local, shifted, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(ge.sink.get(), 8 * slot_unit, layers.data(),
                    int(layers.size()), 4, error, sizeof(error)),
                    std::string("shifted decode cache configure: ") + error);
            uint64_t tok = 1;

            auto check_cpu_decode = [&](const std::vector<int32_t> & ids, uint64_t exp_hits, uint64_t exp_admit) {
                begin_decode(ge, 25, tok++);
                std::vector<float> w(ids.size(), 1.0f / float(ids.size()));
                const auto b = one_token(shifted, ids, w);
                const auto expected = reference_batch(shifted, 1, b);
                std::vector<float> out(size_t(shifted.latent), 0.0f);
                ssd_cpu_sink_stats st = {};
                require(ssd_cpu_sink_run(ge.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(),
                        b.slots, 4.0f, 25.0f, out.data(), &st, error, sizeof(error)),
                        std::string("shifted CPU decode failed: ") + error);
                require(st.cache_hits == exp_hits && st.cache_admitted == exp_admit,
                        "shifted CPU decode cache accounting mismatch");
                for (size_t i = 0; i < out.size(); ++i) {
                    require(std::fabs(out[i] - expected[i]) < 1e-4f,
                            "shifted CPU decode output mismatch under payload_align_zero");
                }
            };

            // Cold admit + hot RAM hit on CPU (window 0 reaches threshold 2 on the hot hit and promotes).
            check_cpu_decode({ 1, 2 }, 0, 2);
            check_cpu_decode({ 1, 2 }, 2, 0);
            require(mock.cache_regs == 1 && mock.active_cache_bytes == 2 * slot_unit,
                    "shifted fixture did not promote decode window 0");
            // Fill the remaining 2 slots in layer 1's 4-slot quota with {3, 4} (uncovered window 1) so
            // subsequent {5, 6} misses go through the Direct I/O read ring.
            check_cpu_decode({ 3, 4 }, 0, 2);

            // GPU decode host_launch: covered zero-copy RAM hit ({1,2}) must launch together 256B-aligned
            // with byte-exact payloads; uncovered RAM hit ({3}, 1 hit < threshold 2) and uncovered cache
            // admission ({5,6}) must stay on CPU instead of launching copy-backed. (Direct I/O ring
            // alignment under payload_align_zero is verified right below via GPU prefill SSD transients.)
            mock.host_call_us = 0.0;
            mock.host_expert_us = 0.01;
            mock.accept_host_launch = true;
            {
                const uint64_t launches_before = mock.host_launches;
                begin_decode(ge, 25, tok++);
                const auto b = one_token(shifted, { 3 }, { 1.0f });
                std::vector<float> out(size_t(shifted.latent), 0.0f);
                ssd_cpu_sink_stats st = {};
                require(ssd_cpu_sink_run(ge.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(),
                        b.slots, 4.0f, 25.0f, out.data(), &st, error, sizeof(error)),
                        std::string("shifted uncovered decode failed: ") + error);
                require(mock.host_launches == launches_before,
                        "bounded UMA launched uncovered copy-backed RAM hit {3} to GPU");
            }
            {
                begin_decode(ge, 25, tok++);
                const auto b = one_token(shifted, { 1, 2 }, { 0.5f, 0.5f });
                std::vector<float> out(size_t(shifted.latent), 0.0f);
                ssd_cpu_sink_stats st = {};
                mock.last_batch_size = mock.last_batch_covered = 0;
                const uint64_t checks_before = mock.host_role_checks;
                require(ssd_cpu_sink_run(ge.sink.get(), 1, b.x.data(), b.ids.data(), b.weights.data(),
                        b.slots, 4.0f, 25.0f, out.data(), &st, error, sizeof(error)),
                        std::string("shifted GPU decode failed: ") + error);
                require(mock.host_role_checks == checks_before + 6,
                        "shifted GPU decode did not launch all 6 expert role pointers");
                require(mock.last_batch_size == 2 && mock.last_batch_covered == 2,
                        "shifted RAM hit window 0 was not launched together zero-copy");
            }
            require(mock.host_role_checks >= 6 && mock.align_errors == 0 && mock.payload_errors == 0,
                    "shifted GPU decode passed unaligned or corrupted role pointers");
            mock.host_expert_us = 1e6;
            mock.accept_host_launch = false;

            // 1-token CPU prefill math check (mix of RAM hit {1,2} and SSD miss {7,8}).
            {
                const auto b = one_token(shifted, { 1, 2, 7, 8 }, { 0.25f, 0.25f, 0.25f, 0.25f });
                const auto expected = reference_batch(shifted, 1, b);
                tensors meta(shifted, 1);
                std::vector<float> out(size_t(shifted.latent), 0.0f);
                ssd_cpu_prefill_stats pst = {};
                require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, b.x.data(), b.ids.data(), b.weights.data(),
                        b.slots, 1, 4, 25, out.data(), &pst, error, sizeof(error)),
                        std::string("shifted 1-token CPU prefill failed: ") + error);
                require(mock.prefill_launches == 0,
                        "1-token shifted prefill unexpectedly launched on GPU instead of CPU");
                for (size_t i = 0; i < out.size(); ++i) {
                    require(std::fabs(out[i] - expected[i]) < 1e-4f,
                            "shifted CPU prefill output mismatch under payload_align_zero");
                }
            }

            // 32-token GPU prefill check (RAM transients {1,2} + SSD misses {7,8}): all GPU pointers 256B-aligned & exact.
            {
                auto grp = synthetic_batch(shifted, 32, 4);
                for (int t = 0; t < 32; ++t) {
                    grp.ids[size_t(t) * 4 + 0] = 1; grp.weights[size_t(t) * 4 + 0] = 0.25f;
                    grp.ids[size_t(t) * 4 + 1] = 2; grp.weights[size_t(t) * 4 + 1] = 0.25f;
                    grp.ids[size_t(t) * 4 + 2] = 7; grp.weights[size_t(t) * 4 + 2] = 0.25f;
                    grp.ids[size_t(t) * 4 + 3] = 8; grp.weights[size_t(t) * 4 + 3] = 0.25f;
                }
                tensors meta(shifted, 1);
                std::vector<float> out(size_t(grp.tokens) * shifted.latent, 0.0f);
                ssd_cpu_prefill_stats pst = {};
                require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, grp.x.data(), grp.ids.data(), grp.weights.data(),
                        grp.slots, grp.tokens, 4, 25, out.data(), &pst, error, sizeof(error)),
                        std::string("shifted 32-token GPU prefill failed: ") + error);
                require(mock.prefill_launches >= 1 && mock.prefill_ram_role_checks >= 6 &&
                        mock.align_errors == 0 && mock.payload_errors == 0,
                        "shifted GPU prefill passed unaligned or corrupted role pointers");
            }
        }
        require(!mock.overlap_error && mock.cache_regs == mock.cache_unregs && mock.active.empty(),
                "shifted payload_align_zero teardown leaked an imported host region");
        std::printf("BOUNDED_PAYLOAD_ALIGN_ZERO_OK decode_roles=%llu prefill_ram_roles=%llu prefill_ssd_roles=%llu\n",
            (unsigned long long) mock.host_role_checks,
            (unsigned long long) mock.prefill_ram_role_checks,
            (unsigned long long) mock.prefill_ssd_role_checks);
    }
    std::printf("BOUNDED_DECODE_HOT_IMPORT_SUITE_OK\n");
}

static void require_cache_counters_unchanged(const ssd_cpu_sink_cache_stats & before, executor & e) {
    const auto after = cache_snapshot(e.sink.get(), true);
    require(after.budget_bytes == before.budget_bytes && after.capacity_bytes == before.capacity_bytes &&
            after.hits == before.hits && after.misses == before.misses && after.admitted_bytes == before.admitted_bytes,
            "grouped prefill altered decode cache policy statistics or configuration");
}

static bool address_sanitizer_build() {
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
    return true;
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    return false;
#endif
}

static void cache_retention_tests(fixture_inputs & inputs, int threads, int depth) {
    inputs.set("cache_policy", "count_decay2");
    inputs.set("cache_keep", "1");
    fixture f; make_synthetic(f);
    const auto & expert1_up = f.swappable(1, 0); // shrunk for the retained short read below
    executor retained(inputs, f, threads, depth), baseline(inputs, f, threads, depth);
    const uint64_t unit = count_routes(f, 1, one_token(f, { 0 }, { 1 }), false).bytes;
    configure_cache(retained, 2 * unit, { 1 }, 2);
    auto selected = one_token(f, { 1, 2 }, { .4f, .6f });
    begin_decode(retained, 1, 1);
    decode_cache_case(inputs, "retain_seed", f, retained, 1, selected, 0, 2);
    const auto before = cache_snapshot(retained.sink.get());
    require(before.valid_bytes == 2 * unit, "retention seed did not fill");
    tensors meta(f, 1);
    for (int tokens : { 1, 25, 64 }) {
        auto b = synthetic_batch(f, tokens);
        std::vector<float> original(size_t(tokens) * f.latent), kept(original.size());
        ssd_cpu_prefill_stats a = {}, c = {}; char error[512] = {};
        require(ssd_cpu_prefill_run(baseline.prefill.get(), meta.layer,
            b.x.data(), b.ids.data(), b.weights.data(), b.slots, b.tokens, 4, 25, original.data(), &a, error, sizeof(error)), error);
        require(ssd_cpu_prefill_run(retained.prefill.get(), meta.layer,
            b.x.data(), b.ids.data(), b.weights.data(), b.slots, b.tokens, 4, 25, kept.data(), &c, error, sizeof(error)), error);
        require(!std::memcmp(original.data(), kept.data(), kept.size() * sizeof(float)), "retention changed prefill output bits");
        check_transport(inputs, c.stream, true, true);
        const auto after = cache_snapshot(retained.sink.get());
        require(after.valid_bytes == before.valid_bytes && after.hits == before.hits && after.misses == before.misses &&
            c.stream.read_bytes == a.stream.read_bytes, "prefill borrowed, admitted or released retained weights");
    }
    begin_decode(retained, 1, 1);
    selected.x[0] += .13f;
    decode_cache_case(inputs, "retain_changed_input_hits", f, retained, 1, selected, 2, 0);
    auto bad = synthetic_batch(f, 2);
    fail_case(inputs, "retain_invalid_prefill_releases", f, retained, bad, 0);
    begin_decode(retained, 1, 2);
    decode_cache_case(inputs, "retain_error_recovery_cold", f, retained, 1, selected, 0, 2);
    {
        const test_layout::shrunk_role shrunk(expert1_up);
        fail_case(inputs, "retain_short_read_releases", f, retained, one_token(f, { 1 }, { 1 }), -1, -1, true);
    }
    {
        // C-API homed-layer exclusion: marking layer 1 homed concentrates all 4 slots on unheld layer 2;
        // clearing homed layers restores uniform 2+2 slots across both layers.
        char error[512] = {};
        configure_cache(retained, 4 * unit, { 1, 2 }, 4);
        const int32_t homed[] = { 1 };
        require(ssd_cpu_sink_cache_configure(retained.sink.get(), 0, homed, 1, INT_MIN, error, sizeof(error)), error);
        const auto four = one_token(f, { 1, 2, 3, 4 }, { .25f, .25f, .25f, .25f });
        begin_decode(retained, 2, 1);
        decode_cache_case(inputs, "homed_excl_layer2_fill4", f, retained, 2, four, 0, 4);
        begin_decode(retained, 2, 2);
        decode_cache_case(inputs, "homed_excl_layer2_hit4", f, retained, 2, four, 4, 0);
        // Clearing homed layers resets non-room-sized geometry so uniform 2+2 resumes across {1, 2}.
        require(ssd_cpu_sink_cache_configure(retained.sink.get(), 0, nullptr, 0, INT_MIN, error, sizeof(error)), error);
        begin_decode(retained, 3, 1);
        decode_cache_case(inputs, "homed_excl_cleared_layer1_fill2", f, retained, 1,
            one_token(f, { 1, 2 }, { .5f, .5f }), 0, 2);
        decode_cache_case(inputs, "homed_excl_cleared_layer2_fill2", f, retained, 2,
            one_token(f, { 3, 4 }, { .5f, .5f }), 0, 2);
    }
    std::printf("CACHE_RETAIN_PREFILL_BIT_EXACT_OK tokens=1,25,64 ring=%d\n", depth);
}

static void cache_prefill_read_tests(fixture_inputs & inputs, int threads, int depth) {
    inputs.set("cache_policy", "count_decay2");
    inputs.set("cache_keep", "1");
    inputs.set("cache_prefill_read", "1");
    fixture f; make_synthetic(f);
    const auto & expert5_up = f.swappable(5, 0); // shrunk for the read error below
    executor e(inputs, f, threads, depth);
    const uint64_t unit = count_routes(f, 1, one_token(f, { 0 }, { 1 }), false).bytes;
    configure_cache(e, 4 * unit, { 1 }, 4);
    const auto seed = one_token(f, { 1, 2, 3, 4 }, { .1f, .2f, .3f, .4f });
    begin_decode(e, 7, 1);
    decode_cache_case(inputs, "prefill_read_seed", f, e, 1, seed, 0, 4);
    const auto before = cache_snapshot(e.sink.get());

    const auto mixed = one_token(f, { 1, 2, 5, 6 }, { .1f, .2f, .3f, .4f });
    const auto expected = reference_batch(f, 1, mixed);
    const auto read = run_checked(inputs, "prefill_read_mixed", f, e, 1, mixed, expected, true, 25, 2, 0);
    print_sample("prefill_read_mixed", mixed, read);
    require(read.stats.ram_experts == 2 && read.stats.ram_routes == 2 && read.stats.ram_bytes == 2 * unit &&
            read.stats.ssd_experts == 2 && read.stats.ssd_routes == 2 && read.stats.ssd_bytes == 2 * unit &&
            read.stats.gpu_experts == 0 && read.stats.gpu_routes == 0,
            "read-only prefill source counters differ");
    const auto after = cache_snapshot(e.sink.get());
    require(after.valid_bytes == before.valid_bytes && after.hits == before.hits &&
            after.misses == before.misses && after.admitted_bytes == before.admitted_bytes &&
            after.evictions == before.evictions && after.prefill_hits == before.prefill_hits + 2 &&
            after.prefill_misses == before.prefill_misses + 2 &&
            after.prefill_hit_bytes == before.prefill_hit_bytes + 2 * unit &&
            after.prefill_leases == before.prefill_leases + 2,
            "read-only prefill changed decode policy state or source accounting");

    begin_decode(e, 7, 2);
    decode_cache_case(inputs, "prefill_read_decode_still_hot", f, e, 1,
        one_token(f, { 1, 2 }, { .4f, .6f }), 2, 0);

    {
        const test_layout::shrunk_role shrunk(expert5_up);
        fail_case(inputs, "prefill_read_error_releases_leases", f, e,
            one_token(f, { 1, 5 }, { .5f, .5f }), -1, -1, true, true);
    }
    configure_cache(e, 2 * unit, { 1 }, 2);
    begin_decode(e, 8, 1);
    decode_cache_case(inputs, "prefill_read_error_recovery", f, e, 1,
        one_token(f, { 1, 5 }, { .5f, .5f }), 0, 2);

    // Coalesced bounded-LRU prefill host import & 1-token tail placement contract (non-persistent in_place_only GPU).
    {
        struct mock_import_state {
            struct range { const char * base; size_t bytes; };
            std::vector<range> active;
            uint64_t cache_regs = 0, cache_unregs = 0, prefill_launches = 0, ram_covered = 0;
            size_t last_cache_reg_bytes = 0;
            size_t min_cache_bytes = 0;
        };
        static mock_import_state * active_mock = nullptr;
        mock_import_state mock;
        active_mock = &mock;
        static int mock_ctx = 0;

        static const ssd_vram_tier_api api = { 3, sizeof(ssd_vram_tier_api),
            [](uint64_t, char *, size_t) -> void * { return &mock_ctx; }, [](void *) {},
            [](void *, const ssd_expert_layout *, char *, size_t) { return 0; },
            [](void *, uint64_t, uint64_t, int, char *, size_t) { return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; },
            [](void *, float *, size_t, char *, size_t) { return 0; },
            [](void *, char *, size_t) { return 0; } };
        static const ssd_vram_prefill_api prefill_api = { 12, sizeof(ssd_vram_prefill_api),
            [](void *, const ssd_vram_request *, int count, int * slots, char *, size_t) {
                std::fill(slots, slots + count, -1); return 0; },
            [](void *) { return 1; },
            [](void *, const void *, size_t, const int32_t *, const float *, int, int,
               const ssd_vram_prefill_transient * transient, int count, const ssd_vram_prefill_launch *,
               char *, size_t) {
                ++active_mock->prefill_launches;
                for (int i = 0; i < count; ++i) {
                    const auto & t = transient[i];
                    if (t.source == SSD_VRAM_PREFILL_TRANSIENT_RAM) {
                        for (int r = 0; r < 3; ++r) {
                            const char * p = static_cast<const char *>(t.role[r]);
                            bool covered = false;
                            for (const auto & rg : active_mock->active) {
                                if (p >= rg.base && p < rg.base + rg.bytes) { covered = true; break; }
                            }
                            if (!covered) { return 1; }
                        }
                        ++active_mock->ram_covered;
                    }
                    if (t.stage) {
                        if (t.stage(t.stage_context, t.request_index, 0)) {
                            t.stage(t.stage_context, t.request_index, 1);
                        }
                    }
                }
                return 0;
            },
            [](void *, float *, size_t, ssd_vram_prefill_stats * st, char *, size_t) {
                if (st) { *st = {}; }
                return 0;
            },
            [](void *, char *, size_t) { return 0; },
            [](void *) { return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * a, char *, size_t) {
                if (a) { *a = 0; } return 0; },
            [](void *, ssd_vram_prefill_lane * out) {
                *out = {};
                out->engine = SSD_VRAM_PREFILL_ENGINE_BATCHED;
                out->vector_tokens = 1;
                out->in_place = 1;
                out->post_norm = 1;
            },
            [](void *, const int32_t *, int, char *, size_t) { return 0; },
            [](void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; },
            [](void *, int32_t, char *, size_t) { return 0; } };
        static const ssd_vram_elastic_api elastic_api = { 8, sizeof(ssd_vram_elastic_api),
            [](void *, int, char *, size_t) { return 0; }, [](void *, int, char *, size_t) { return 0; },
            [](void *, char *, size_t) { return 0; },
            [](void *, int * s, char *, size_t) { *s = 0; return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * c, char *, size_t) {
                *c = 0; return 0; },
            [](void *, int, char *, size_t) { return 0; } };
        static const ssd_vram_host_api host_api = { 3, sizeof(ssd_vram_host_api),
            [](void *) { return 0; },
            [](void *, const ssd_vram_host_job *, int, int * a, char *, size_t) { if (a) { *a = 0; } return 0; },
            [](void *, double * r, double * h) { *r = *h = 0.0; },
            [](void *, const void * p, size_t bytes, char *, size_t) {
                const char * b = static_cast<const char *>(p);
                for (const auto & rg : active_mock->active) {
                    if (b < rg.base + rg.bytes && rg.base < b + bytes) { return 1; }
                }
                active_mock->active.push_back({ b, bytes });
                if (bytes >= active_mock->min_cache_bytes) {
                    ++active_mock->cache_regs;
                    active_mock->last_cache_reg_bytes = bytes;
                }
                return 0;
            },
            [](void *, const void * p, char *, size_t) {
                const char * b = static_cast<const char *>(p);
                for (size_t i = 0; i < active_mock->active.size(); ++i) {
                    if (active_mock->active[i].base == b) {
                        const size_t bytes = active_mock->active[i].bytes;
                        active_mock->active.erase(active_mock->active.begin() + std::ptrdiff_t(i));
                        if (bytes >= active_mock->min_cache_bytes) { ++active_mock->cache_unregs; }
                        return 0;
                    }
                }
                return 1;
            },
            [](void *, ssd_vram_host_costs * c) {
                *c = {};
                c->vector_tokens = 1;
                c->in_place = 1;
                c->in_place_only = 1;
                c->host_expert_us = 1e6;
            } };
        static const ssd::gpu::settings_api settings_api = {};
        static const ssd::gpu::testing::api testing_api = { 3, sizeof(ssd::gpu::testing::api),
            [](uint64_t, const ssd::gpu::testing::tier_options *, char *, size_t) noexcept -> void * {
                return &mock_ctx; } };
        static const ssd::gpu::provider_v1 provider = { 2, sizeof(ssd::gpu::provider_v1), &api, nullptr, nullptr,
            &prefill_api, &elastic_api, nullptr, &host_api, nullptr, &settings_api, &testing_api, nullptr,
            [](int) { return true; }, [](ggml_backend_t) { return 0; },
            [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept { return true; },
            [](ggml_backend_t) -> void * { return nullptr; } };

        fixture_inputs local = inputs;
        local.set("ready_first", "1");
        local.set("vram_budget", "1");
        local.set("vram_prefill", "1");
        ssd::runtime_services services;
        services.gpu = &provider;
        services.gpu_device = 0;
        local.set_runtime_services(services);

        mock.min_cache_bytes = size_t(2 * unit);
        {
            executor ge(local, f, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(ge.sink.get(), 8 * unit, layers.data(), int(layers.size()), 4,
                    error, sizeof(error)), std::string("coalesced cache configure: ") + error);
            begin_decode(ge, 9, 1);
            decode_cache_case(local, "coalesced_seed_layer1", f, ge, 1, seed, 0, 4);

            auto grp = synthetic_batch(f, 32, 4);
            for (int t = 0; t < 32; ++t) {
                for (int s = 0; s < 4; ++s) {
                    grp.ids[size_t(t) * 4 + size_t(s)] = s + 1;
                    grp.weights[size_t(t) * 4 + size_t(s)] = 0.25f;
                }
            }
            tensors meta(f, 1);
            std::vector<float> out(size_t(grp.tokens) * f.latent, 0.0f);
            ssd_cpu_prefill_stats pst = {};
            require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, grp.x.data(), grp.ids.data(), grp.weights.data(),
                    grp.slots, grp.tokens, 4, 25, out.data(), &pst, error, sizeof(error)),
                    std::string("coalesced prefill pass 1: ") + error);
            require(mock.prefill_launches == 1 && mock.ram_covered == 4,
                    "coalesced prefill pass 1 did not cover all 4 RAM experts in place");
            require(mock.cache_regs == 1 && mock.last_cache_reg_bytes == size_t(4 * unit) && mock.cache_unregs == 0,
                    "coalesced prefill pass 1 did not coalesce 4 RAM slots into 1 cached region");

            require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, grp.x.data(), grp.ids.data(), grp.weights.data(),
                    grp.slots, grp.tokens, 4, 25, out.data(), &pst, error, sizeof(error)),
                    std::string("coalesced prefill pass 2: ") + error);
            require(mock.prefill_launches == 2 && mock.ram_covered == 8 && mock.cache_regs == 1 && mock.cache_unregs == 0,
                    "coalesced prefill pass 2 did not hit cached region without re-registering");

            std::vector<float> tail_out(size_t(f.latent), 0.0f);
            require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, seed.x.data(), seed.ids.data(), seed.weights.data(),
                    seed.slots, 1, 4, 25, tail_out.data(), &pst, error, sizeof(error)),
                    std::string("1-token tail pass: ") + error);
            require(mock.prefill_launches == 2, "1-token tail pass on non-decode-host UMA must not launch on GPU");

            begin_decode(ge, 9, 2);
            require(mock.cache_unregs == mock.cache_regs, "decode transition did not release all prefill regions");

            // Gap test: request only experts {1, 2, 4} (leaving expert 3 unused in between). Exact-run coalescing
            // must register 2 disjoint runs ({1,2} of 2*unit and {4} of 1*unit) rather than importing the unused gap.
            const size_t active_before_gap = mock.active.size();
            auto gap = synthetic_batch(f, 32, 3);
            for (int t = 0; t < 32; ++t) {
                gap.ids[size_t(t) * 3 + 0] = 1; gap.weights[size_t(t) * 3 + 0] = 0.4f;
                gap.ids[size_t(t) * 3 + 1] = 2; gap.weights[size_t(t) * 3 + 1] = 0.3f;
                gap.ids[size_t(t) * 3 + 2] = 4; gap.weights[size_t(t) * 3 + 2] = 0.3f;
            }
            require(ssd_cpu_prefill_run(ge.prefill.get(), meta.layer, gap.x.data(), gap.ids.data(), gap.weights.data(),
                    gap.slots, gap.tokens, 4, 25, out.data(), &pst, error, sizeof(error)),
                    std::string("coalesced prefill pass 3 (gap): ") + error);
            require(mock.active.size() == active_before_gap + 2 && mock.cache_regs == 2 &&
                    mock.last_cache_reg_bytes == size_t(2 * unit),
                    "exact-run coalescing must split across unused slot gaps without importing gap slots");
        }
        require(mock.cache_regs == mock.cache_unregs && mock.active.empty(),
                "sink teardown leaked an imported host region or ring buffer");
        active_mock = nullptr;
        std::printf("COALESCED_HOST_IMPORT_OK regs=%llu unregs=%llu ram_covered=%llu\n",
            (unsigned long long) mock.cache_regs, (unsigned long long) mock.cache_unregs,
            (unsigned long long) mock.ram_covered);

        // Persistent host imports (Metal-style, including NNLS-clamped host_call_us == 0 with real
        // host_expert_us = 25 us): normal prompt tail reserve_pass(4) after reserve_pass(32) must NOT
        // wipe persistent slot registrations, while explicit release_host_imports (reserve_pass(0))
        // must release them without evicting RAM cache slots.
        mock_import_state pmock;
        pmock.min_cache_bytes = size_t(unit);
        active_mock = &pmock;
        static const ssd_vram_host_api persistent_host_api = { 3, sizeof(ssd_vram_host_api),
            [](void *) { return 0; },
            [](void *, const ssd_vram_host_job *, int, int * a, char *, size_t) { if (a) { *a = 0; } return 0; },
            [](void *, double * r, double * h) { *r = 0.0; *h = 25.0; },
            host_api.register_host,
            host_api.unregister_host,
            [](void *, ssd_vram_host_costs * c) {
                *c = {};
                c->vector_tokens = 1;
                c->in_place = 1;
                c->in_place_only = SSD_VRAM_IN_PLACE_PERSISTENT;
                c->host_call_us = 0.0; // NNLS-clamped 0 must still be recognized as persistent
                c->host_expert_us = 25.0;
            } };
        static const ssd::gpu::provider_v1 pprovider = { 2, sizeof(ssd::gpu::provider_v1), &api, nullptr, nullptr,
            &prefill_api, &elastic_api, nullptr, &persistent_host_api, nullptr, &settings_api, &testing_api, nullptr,
            [](int) { return true; }, [](ggml_backend_t) { return 0; },
            [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept { return true; },
            [](ggml_backend_t) -> void * { return nullptr; } };
        fixture_inputs plocal = inputs;
        plocal.set("ready_first", "1");
        plocal.set("vram_budget", "1");
        plocal.set("vram_prefill", "1");
        ssd::runtime_services pservices;
        pservices.gpu = &pprovider;
        pservices.gpu_device = 0;
        plocal.set_runtime_services(pservices);
        {
            executor pe(plocal, f, threads, depth);
            char error[512] = {};
            const std::vector<int32_t> layers = { 1, 2 };
            require(ssd_cpu_sink_cache_configure(pe.sink.get(), 8 * unit, layers.data(), int(layers.size()), 4,
                    error, sizeof(error)), std::string("persistent cache configure: ") + error);
            begin_decode(pe, 10, 1);
            decode_cache_case(plocal, "persistent_seed_layer1", f, pe, 1, seed, 0, 4);

            auto grp = synthetic_batch(f, 32, 4);
            for (int t = 0; t < 32; ++t) {
                for (int s = 0; s < 4; ++s) {
                    grp.ids[size_t(t) * 4 + size_t(s)] = s + 1;
                    grp.weights[size_t(t) * 4 + size_t(s)] = 0.25f;
                }
            }
            tensors meta(f, 1);
            std::vector<float> out(size_t(grp.tokens) * f.latent, 0.0f);
            ssd_cpu_prefill_stats pst = {};
            require(ssd_cpu_sink_vram_reserve_pass(pe.sink.get(), 32, error, sizeof(error)), error);
            require(ssd_cpu_prefill_run(pe.prefill.get(), meta.layer, grp.x.data(), grp.ids.data(), grp.weights.data(),
                    grp.slots, grp.tokens, 4, 25, out.data(), &pst, error, sizeof(error)),
                    std::string("persistent prefill pass 1: ") + error);
            require(pmock.cache_regs == 4 && pmock.cache_unregs == 0,
                    "persistent backend did not register 4 individual cache slots");

            // Normal smaller prompt tail batch (4 tokens after 32): MUST keep persistent imports intact!
            require(ssd_cpu_sink_vram_reserve_pass(pe.sink.get(), 4, error, sizeof(error)), error);
            require(pmock.cache_unregs == 0,
                    "normal smaller tail reserve_pass spuriously wiped persistent host imports");

            // Explicit shrinking-refit release (tokens == 0): releases host imports without evicting RAM cache!
            const auto snap_before = cache_snapshot(pe.sink.get());
            require(ssd_cpu_sink_vram_reserve_pass(pe.sink.get(), 0, error, sizeof(error)), error);
            const auto snap_after = cache_snapshot(pe.sink.get());
            require(pmock.cache_unregs == 4 && snap_after.valid_bytes == snap_before.valid_bytes &&
                    snap_after.committed_bytes == snap_before.committed_bytes,
                    "explicit release_host_imports must unregister slots without evicting RAM cache");
        }
        require(pmock.cache_regs == pmock.cache_unregs && pmock.active.empty(),
                "persistent teardown leaked an imported host slot");
        active_mock = nullptr;
        std::printf("PERSISTENT_HOST_IMPORT_OK regs=%llu unregs=%llu\n",
            (unsigned long long) pmock.cache_regs, (unsigned long long) pmock.cache_unregs);
    }
    bounded_decode_hot_import_tests(inputs, f, threads, depth);
    std::printf("CACHE_PREFILL_READ_ONLY_OK hits=2 misses=2 lease_error_recovery=1\n");
}

static void cache_lifecycle_tests(fixture_inputs & inputs, int threads, int depth) {
    fixture f; f.experts = 32; make_synthetic(f);
    // the roles the short reads below shrink: each role of the first expert of a 25-token batch, and the down of
    // the last expert its union reads
    const int32_t first_expert = synthetic_batch(f, 25).ids[0];
    auto late = synthetic_batch(f, 25);
    std::vector<int32_t> first_touch;
    for (int32_t id : late.ids) {
        if (id >= 0 && std::find(first_touch.begin(), first_touch.end(), id) == first_touch.end()) { first_touch.push_back(id); }
    }
    const test_layout::swappable_role * first_roles[3] = { &f.swappable(first_expert, 0), &f.swappable(first_expert, 1),
        &f.swappable(first_expert, 2) };
    const auto & last_down = f.swappable(first_touch.back(), 2);
    executor e(inputs, f, threads, depth);
    const uint64_t unit = count_routes(f, 1, one_token(f, { 0 }, { 1 }), false).bytes;
    require(unit == 86016, "fused fixture must include 4096-aligned Q3_K role padding");
    const auto grouped = synthetic_batch(f, 64, 16);
    // Allocate the shared ring, grouped workspace and independent reference
    // first. Later Anonymous deltas must measure release, not workspace growth.
    compare_case(inputs, "fused_prefill_workspace_warm", f, e, 1, grouped);
    const auto grouped_expected = reference_batch(f, 1, grouped);
    configure_cache(e, 64 * unit, { 1, 2 }, 32);
    std::vector<int32_t> all_ids(32);
    for (int id = 0; id < 32; ++id) { all_ids[id] = id; }
    const auto full = one_token(f, all_ids, std::vector<float>(32, 1.0f / 32));
    begin_decode(e, 1, 1);
    const auto first = decode_cache_case(inputs, "fused_decode_fill_layer1", f, e, 1, full, 0, 32);
    decode_cache_case(inputs, "fused_decode_fill_layer2", f, e, 2, full, 0, 32);
    begin_decode(e, 1, 2);
    decode_cache_case(inputs, "fused_decode_hot_layer1", f, e, 1, full, 32, 0);
    decode_cache_case(inputs, "fused_decode_hot_layer2", f, e, 2, full, 32, 0);
    const auto resident = cache_snapshot(e.sink.get());
    require(resident.valid_bytes == 64 * unit && resident.committed_bytes == 64 * unit,
            "fused physical release fixture did not fill cache");
    const uint64_t before = anonymous_bytes();
    // Deliberately do not call cache_begin(false): the public prefill API must
    // release before validating/allocating its own workspace and before stream.
    const auto prefill = run_checked(inputs, "fused_grouped_releases_hot_cache", f, e, 1, grouped, grouped_expected);
    const uint64_t after = anonymous_bytes();
    print_sample("fused_grouped_releases_hot_cache", grouped, prefill);
    require_cache_counters_unchanged(resident, e);
    std::printf("measurement=fused_prefill_physical_release payload=%llu anonymous_before=%llu anonymous_after=%llu anonymous_drop=%lld\n",
        (unsigned long long) resident.committed_bytes, (unsigned long long) before, (unsigned long long) after,
        static_cast<long long>(before) - static_cast<long long>(after));
    std::fflush(stdout);
    require(prefill.stats.stream.ring_bytes == first.stats.stream.ring_bytes,
            "decode/prefill did not retain the same bounded ring capacity");
    if (address_sanitizer_build()) {
        // ASan owns additional anonymous allocator/shadow pages, so a process
        // RSS delta is not a payload-only oracle. The normal build enforces the
        // physical gate; ASan still checks cache release, math, CQEs and UAF.
        std::printf("case=fused_prefill_physical_release payload=%llu anonymous_before=%llu anonymous_after=%llu"
            " status=SKIP reason=asan_process_rss\n",
            (unsigned long long) resident.committed_bytes, (unsigned long long) before, (unsigned long long) after);
    } else {
        require(before >= after && before - after >= resident.committed_bytes - test_resources::anonymous_noise_bytes,
                "grouped prefill zeroed cache accounting without releasing Anonymous pages");
        std::printf("case=fused_prefill_physical_release payload=%llu anonymous_before=%llu anonymous_after=%llu status=PASS\n",
            (unsigned long long) resident.committed_bytes, (unsigned long long) before, (unsigned long long) after);
    }
    begin_decode(e, 1, 3);
    decode_cache_case(inputs, "fused_decode_after_prefill_cold", f, e, 1, full, 0, 32);
    begin_decode(e, 1, 4);
    decode_cache_case(inputs, "fused_decode_after_prefill_hot", f, e, 1, full, 32, 0);

    configure_cache(e, 3 * unit, { 1 }, 3);
    begin_decode(e, 2, 1);
    decode_cache_case(inputs, "fused_mixed_seed", f, e, 1, one_token(f, { 1 }, { 1 }), 0, 1);
    begin_decode(e, 2, 2);
    const auto mixed = decode_cache_case(inputs, "fused_hit_admit_duplicate_bypass", f, e, 1,
        one_token(f, { 1, 2, 2, 3, 4, 1, 3, 5 }, { .1f, .15f, .05f, .25f, .1f, .2f, .05f, .1f }), 2, 2);
    require(mixed.stats.stream.cache_fill_read_requests == 6 && mixed.stats.stream.ring_read_requests == 12,
            "fused mixed decode did not cover direct cache and ring targets");
    compare_case(inputs, "fused_grouped_after_mixed_targets", f, e, 2, synthetic_batch(f, 25));

    const auto four = one_token(f, { 1, 2, 3, 4 }, { .1f, .2f, .3f, .4f });
    configure_cache(e, 4 * unit, { 1 }, 4);
    for (int phase = 0; phase < 3; ++phase) {
        const std::string suffix = std::to_string(phase);
        begin_decode(e, 3 + phase, 1);
        decode_cache_case(inputs, "fused_edge_cold_" + suffix, f, e, 1, four, 0, 4);
        begin_decode(e, 3 + phase, 2);
        decode_cache_case(inputs, "fused_edge_hot_" + suffix, f, e, 1, four, 4, 0);
        auto edge = synthetic_batch(f, phase == 0 ? 64 : phase == 1 ? 25 : 1, phase == 1 ? 0 : 8);
        if (phase == 0) {
            std::fill(edge.ids.begin(), edge.ids.end(), -7);
            std::fill(edge.weights.begin(), edge.weights.end(), 0);
        }
        const auto snapshot = cache_snapshot(e.sink.get());
        compare_case(inputs, phase == 0 ? "fused_empty_union_clears_cache" : phase == 1 ?
            "fused_zero_slots_clears_cache" : "fused_one_token_prefill_clears_cache", f, e, 1, edge);
        require_cache_counters_unchanged(snapshot, e);
        begin_decode(e, 3 + phase, 3);
        decode_cache_case(inputs, "fused_edge_decode_cold_" + suffix, f, e, 1, four, 0, 4);
        begin_decode(e, 3 + phase, 4);
        decode_cache_case(inputs, "fused_edge_decode_hot_" + suffix, f, e, 1, four, 4, 0);
    }

    for (int role = 0; role < 3; ++role) {
        const std::string suffix = std::to_string(role);
        begin_decode(e, 10 + role, 1);
        decode_cache_case(inputs, "fused_short_seed_" + suffix, f, e, 1, four, 0, 4);
        auto bad = synthetic_batch(f, 25);
        ssd_cpu_prefill_stats failed = {};
        {
            const test_layout::shrunk_role shrunk(*first_roles[role]);
            failed = fail_case(inputs, "fused_prefill_short_role_" + suffix, f, e, bad, -1, -1, true);
        }
        require(failed.stream.ring_read_bytes >= 4096 && failed.stream.ring_read_requests >= uint64_t(depth > 1 ? 6 : 3),
                "fused short read did not include a positive CQE and other in-flight roles");
        if (role == 2) {
            // The prefill context only borrows the sink. Destroying it after a
            // drained error must leave decode usable and allow a new borrower.
            e.prefill.reset();
            begin_decode(e, 20, 1);
            decode_cache_case(inputs, "fused_decode_after_prefill_destroy", f, e, 1, four, 0, 4);
            char error[512] = {};
            e.prefill.reset(ssd_cpu_prefill_create(e.sink.get(), error, sizeof(error)));
            require(bool(e.prefill), std::string("fused prefill recreate: ") + error);
        }
        auto empty = synthetic_batch(f, 2);
        std::fill(empty.ids.begin(), empty.ids.end(), -1);
        compare_case(inputs, "fused_short_then_empty_union_" + suffix, f, e, 1, empty);
        begin_decode(e, 30 + role, 1);
        decode_cache_case(inputs, "fused_short_decode_cold_" + suffix, f, e, 1, four, 0, 4);
        begin_decode(e, 30 + role, 2);
        decode_cache_case(inputs, "fused_short_decode_hot_" + suffix, f, e, 1, four, 4, 0);
        compare_case(inputs, "fused_short_grouped_recovery_" + suffix, f, e, 2, synthetic_batch(f, 25));
    }

    begin_decode(e, 40, 1);
    decode_cache_case(inputs, "fused_late_short_seed", f, e, 1, four, 0, 4);
    ssd_cpu_prefill_stats failed = {};
    {
        const test_layout::shrunk_role shrunk(last_down);
        failed = fail_case(inputs, "fused_last_expert_short_read", f, e, late, -1, -1, true);
    }
    require(failed.stream.read_requests == 3 * first_touch.size(), "last-expert failure did not submit the full union");
    compare_case(inputs, "fused_last_expert_short_recovery", f, e, 2, synthetic_batch(f, 2));

    for (int invalid = 0; invalid < 3; ++invalid) {
        begin_decode(e, 50 + invalid, 1);
        decode_cache_case(inputs, "fused_invalid_seed_" + std::to_string(invalid), f, e, 1, four, 0, 4);
        auto bad = synthetic_batch(f, 2);
        if (invalid == 2) { bad.x[0] = std::numeric_limits<float>::infinity(); }
        // 0: no tokens, 1: more route slots than a pass takes, 2: a nonfinite input
        const auto result = fail_case(inputs, "fused_early_invalid_clears_cache_" + std::to_string(invalid), f, e, bad,
            invalid == 0 ? 0 : -1, invalid == 1 ? 17 : -1);
        require(result.stream.read_requests == 0, "early prefill validation failure unexpectedly submitted IO");
        begin_decode(e, 50 + invalid, 2);
        decode_cache_case(inputs, "fused_early_invalid_decode_recovery_" + std::to_string(invalid), f, e, 1, four, 0, 4);
    }
    std::printf("FUSED_CPU_PREFILL_CACHE_OK threads=%d ring_experts=%d\n", threads, depth);
}

struct options {
    int threads = 16, ring = 8, start = 0, tokens = 64, repeats = 3, warmup = 1;
    std::string pack, prefix, jsonl, mode = "both";
};

static batch load_real(fixture & f, int & layer, const options & o) {
    batch b;
    int available = 0;
    std::ifstream route(o.prefix + ".txt");
    require(bool(route >> layer >> f.latent >> f.hidden >> available >> b.slots), "invalid batch fixture header");
    require(layer >= 1 && layer <= 92 && f.latent == 3584 && f.hidden == 3072 &&
            available >= 1 && available <= 4096 && b.slots >= 1 && b.slots <= 16,
            "invalid real batch dimensions");
    require(o.start >= 0 && o.tokens >= 1 && o.tokens <= 64 && o.start + o.tokens <= available, "fixture selection out of bounds");
    b.tokens = o.tokens; b.ids.resize(size_t(b.tokens) * b.slots); b.weights.resize(b.ids.size());
    for (int t = 0; t < available; ++t) {
        for (int s = 0; s < b.slots; ++s) {
            int32_t id; float weight;
            require(bool(route >> id >> weight) && id < 896 && std::isfinite(weight) && weight >= 0, "invalid/truncated route fixture");
            if (t >= o.start && t < o.start + o.tokens) {
                const size_t i = size_t(t - o.start) * b.slots + s;
                b.ids[i] = id; b.weights[i] = weight;
            }
        }
    }
    std::string extra; require(!(route >> extra), "unexpected trailing fixture data");
    std::ifstream input(o.prefix + ".f32", std::ios::binary | std::ios::ate);
    require(bool(input) && input.tellg() == std::streamoff(size_t(available) * f.latent * sizeof(float)), "input fixture length mismatch");
    input.seekg(size_t(o.start) * f.latent * sizeof(float)); b.x.resize(size_t(b.tokens) * f.latent);
    input.read(reinterpret_cast<char *>(b.x.data()), b.x.size() * sizeof(float)); require(bool(input), "short input fixture read");
    require(std::all_of(b.x.begin(), b.x.end(), [](float x) { return std::isfinite(x); }), "nonfinite real input");
    f.experts = 896;
    std::set<int32_t> live;
    for (int32_t id : b.ids) { if (id >= 0) { live.insert(id); } }
    require(!live.empty(), "real fixture has no experts");
    std::ifstream pack(o.pack, std::ios::binary | std::ios::ate); require(bool(pack), "real pack open failed");
    const uint64_t pack_size = uint64_t(pack.tellg()); pack.seekg(0);
    char magic[16]; uint32_t version, header; uint64_t count, data_start;
    pack.read(magic, 16); pack.read(reinterpret_cast<char *>(&version), 4); pack.read(reinterpret_cast<char *>(&header), 4);
    pack.read(reinterpret_cast<char *>(&count), 8); pack.read(reinterpret_cast<char *>(&data_start), 8);
    require(bool(pack) && !std::memcmp(magic, "GGMLMOEPACKv1", 12) && version == 1 && header == 40 &&
            count < 1000000 && data_start >= 40 + 152 * count && data_start <= pack_size, "bad pack header");
    for (uint64_t i = 0; i < count; ++i) {
        char label[129] = {}; int32_t id; uint32_t reserved; uint64_t offset, bytes;
        pack.read(label, 128); pack.read(reinterpret_cast<char *>(&id), 4); pack.read(reinterpret_cast<char *>(&reserved), 4);
        pack.read(reinterpret_cast<char *>(&offset), 8); pack.read(reinterpret_cast<char *>(&bytes), 8);
        require(bool(pack), "truncated pack index");
        if (!live.count(id)) { continue; }
        for (int role = 0; role < 3; ++role) {
            if (label != tensor_name(layer, role)) { continue; }
            require(bytes == 4730880 && offset % 4096 == 0 && offset >= data_start &&
                    offset <= pack_size && bytes <= pack_size - offset, "unexpected real role range");
            entry e; e.offset = offset; e.raw_bytes = e.read_bytes = bytes;
            require(f.entries.emplace(key { label, id }, std::move(e)).second, "duplicate pack entry");
        }
    }
    require(f.entries.size() == 3 * live.size(), "missing real expert roles");
    f.path = o.pack; f.fd = test_resources::open_direct(f.path);
    return b;
}

static void write_json(std::ostream & out, const sample_result & r, const batch & b, const options & o,
        int layer, const std::string & mode, const std::string & phase, int iteration, double reference_us) {
    const auto & s = r.stats.stream;
    out << std::setprecision(12) << "{\"schema\":1,\"mode\":\"" << mode << "\",\"phase\":\"" << phase
        << "\",\"iteration\":" << iteration << ",\"layer\":" << layer << ",\"start_token\":" << o.start
        << ",\"tokens\":" << b.tokens << ",\"slots\":" << b.slots << ",\"threads\":" << o.threads << ",\"ring_experts\":" << o.ring
        << ",\"experts\":" << s.experts << ",\"routed_slots\":" << r.stats.routed_slots
        << ",\"expert_token_pairs\":" << r.stats.expert_token_pairs << ",\"max_group_tokens\":" << r.stats.max_group_tokens
        << ",\"read_bytes\":" << s.read_bytes << ",\"read_requests\":" << s.read_requests << ",\"ring_bytes\":" << s.ring_bytes
        << ",\"workspace_bytes\":" << r.stats.workspace_bytes << ",\"wall_us\":" << r.wall_us << ",\"total_us\":" << s.total_us
        << ",\"io_us\":" << s.io_us << ",\"compute_us\":" << s.compute_us << ",\"wait_io_us\":" << s.wait_io_us
        << ",\"input_quantize_us\":" << s.input_quantize_us << ",\"hidden_quantize_us\":" << s.hidden_quantize_us
        << ",\"up_gate_us\":" << s.up_gate_us << ",\"down_reduce_us\":" << s.down_reduce_us
        << ",\"read_errors\":" << s.read_errors << ",\"fallback_count\":" << s.fallback_count
        << ",\"max_abs\":" << r.max_abs << ",\"rel_l2\":" << r.rel_l2 << ",\"output_hash\":\"" << std::hex << r.hash << std::dec
        << "\",\"reference_once_us\":" << reference_us << ",\"status\":\"PASS\"}\n";
    out.flush(); require(bool(out), "JSONL write failed");
}

static void real_test(fixture_inputs & inputs, const options & o) {
    fixture f; int layer = 0;
    auto b = load_real(f, layer, o);
    const auto begin = std::chrono::steady_clock::now();
    const auto expected = reference_batch(f, layer, b);
    const double reference_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    std::printf("reference=independent_scalar_cpu tokens=%d wall_us=%.3f excluded_from_benchmark=1\n", b.tokens, reference_us);
    std::fflush(stdout);
    executor e(inputs, f, o.threads, o.ring);
    std::ofstream json;
    if (!o.jsonl.empty()) { json.open(o.jsonl, std::ios::out | std::ios::trunc); require(bool(json), "JSONL open failed"); }
    // Reference is computed exactly once. Alternating grouped/per-token order
    // balances drift, but these are single-layer transport measurements, not TTFT.
    for (int i = 0; i < 1 + o.warmup + o.repeats; ++i) {
        const std::string phase = i == 0 ? "first_after_reference" : i <= o.warmup ? "warmup" : "steady";
        const bool first_grouped = (i % 2 == 0);
        for (bool grouped : { first_grouped, !first_grouped }) {
            const std::string mode = grouped ? "grouped" : "per-token";
            if (o.mode != "both" && o.mode != mode) { continue; }
            const auto r = run_checked(inputs, mode + "_" + phase, f, e, layer, b, expected, grouped);
            print_sample(mode + "_" + phase, b, r);
            if (json.is_open()) { write_json(json, r, b, o, layer, mode, phase, i, reference_us); }
        }
    }
    std::printf("REAL_CPU_PREFILL_OK single_layer_only=1 gpu_validation=not_run\n");
}

int main(int argc, char ** argv) {
    // As llama_backend_init does: on Windows ggml_time_us divides by the timer frequency this records.
    ggml_time_init();
    fixture_inputs inputs;
    try {
        options o; bool ring_set = false, cache_lifecycle = false, cache_retention = false,
            cache_prefill_read = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() { require(i + 1 < argc, "missing option argument"); return std::string(argv[++i]); };
            auto number = [&]() { const std::string s = next(); size_t end = 0; const int n = std::stoi(s, &end); require(end == s.size(), "invalid integer option"); return n; };
            if (arg == "--fixture") { inputs.argument(next()); }
            else if (arg == "--threads") { o.threads = number(); }
            else if (arg == "--ring-experts") { o.ring = number(); ring_set = true; }
            else if (arg == "--real-pack") { o.pack = next(); }
            else if (arg == "--fixture-prefix") { o.prefix = next(); }
            else if (arg == "--start-token") { o.start = number(); }
            else if (arg == "--tokens") { o.tokens = number(); }
            else if (arg == "--repeats") { o.repeats = number(); }
            else if (arg == "--warmup") { o.warmup = number(); }
            else if (arg == "--mode") { o.mode = next(); }
            else if (arg == "--jsonl") { o.jsonl = next(); }
            else if (arg == "--cache-lifecycle") { cache_lifecycle = true; }
            else if (arg == "--cache-retention") { cache_retention = true; }
            else if (arg == "--cache-prefill-read") { cache_prefill_read = true; }
            else { throw std::runtime_error("usage: test-ssd-cpu-prefill [--cache-lifecycle] [--threads N --ring-experts N] [--fixture KEY=VALUE] [--real-pack FILE --fixture-prefix PREFIX --start-token N --tokens 1..64 --mode grouped|per-token|both --warmup N --repeats N --jsonl FILE]"); }
        }
        require(o.threads >= 2 && o.threads <= 128 && o.ring >= 1 && o.ring <= 32 &&
                o.repeats >= 1 && o.repeats <= 1000 && o.warmup >= 0 && o.warmup <= 1000, "invalid thread/ring/repeat count");
        require(o.mode == "both" || o.mode == "grouped" || o.mode == "per-token", "invalid benchmark mode");
        test_resources::cpu_participants(o.threads - 1, 1);
        test_resources::io_ring();
        if (cache_lifecycle || cache_retention || cache_prefill_read) { test_resources::finite_envelope(); }
        if (cache_prefill_read) {
            cache_prefill_read_tests(inputs, o.threads, ring_set ? o.ring : 2);
        } else if (cache_retention) {
            cache_retention_tests(inputs, o.threads, ring_set ? o.ring : 2);
        } else if (cache_lifecycle) {
            require(o.pack.empty() && o.prefix.empty() && o.jsonl.empty(), "cache lifecycle cannot run a real-pack benchmark");
            cache_lifecycle_tests(inputs, o.threads, ring_set ? o.ring : 2);
        } else if (o.pack.empty()) {
            require(o.prefix.empty() && o.jsonl.empty(), "real fixture/JSONL requires --real-pack");
            synthetic_tests(inputs, o.threads, ring_set ? o.ring : 2);
            ungated_expert_test(o.threads, ring_set ? o.ring : 2);
        } else { require(!o.prefix.empty(), "real pack requires fixture prefix"); real_test(inputs, o); }
        if (cache_lifecycle && address_sanitizer_build()) {
            throw test_resources::unavailable("physical-release RSS oracle unavailable under ASan; other cache assertions executed");
        }
        std::printf("CPU_PREFILL_TEST_OK\n"); return 0;
    } catch (const std::exception & e) { return test_resources::report("CPU_PREFILL_TEST", e); }
}
