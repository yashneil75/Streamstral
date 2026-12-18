#pragma once

#include "ggml-cpu.h"
#include "ggml-ssd/gpu/source.h"
#include "ggml-ssd/host/cache-stats.h"
#include "ggml-ssd/store/expert-layout.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ssd_cpu_sink;

// The routed experts are the layout's (store/expert-layout.h), borrowed with its
// direct-read descriptors (platform::open_direct) until the sink is destroyed;
// they are read through the OS read ring (io/read-ring.h). Creation fails for a
// format the CPU cannot compute, naming it and its layers. The sink owns an I/O
// thread (and, with prefetch, its readers); it computes on the threads of its
// calls (below). A context serializes run calls. This unconfigured factory is
// for explicit CPU-only callers. Production uses ssd::cpu::create_configured
// with an owned typed snapshot and borrowed context services. Test policies are
// explicit constructor inputs; no environment configuration is read here.
GGML_BACKEND_API struct ssd_cpu_sink * ssd_cpu_sink_create(
        int ring_experts, const struct ssd_expert_layout * layout, char * error, size_t error_size);
// No call may be open.
GGML_BACKEND_API void ssd_cpu_sink_destroy(struct ssd_cpu_sink * sink);

// A call: nth compute participants for the runs in between, as a ggml graph's
// CPU threads enter a node. The coordinator (ith 0) opens it with nth, runs,
// and closes it; every other thread joins with its (ith, nth). Each compute
// phase of a run splits its rows over the participants, a decode phase over
// the first ones the decode thread choice takes. Without an open call the
// coordinator computes alone. Joining blocks until the call closes; closing
// waits until all nth - 1 have joined, so close on every path, errors
// included. A call may span several runs; one is open at a time. Open fails
// only for nth outside 1..512 or a call already open.
GGML_BACKEND_API bool ssd_cpu_sink_call_open(struct ssd_cpu_sink * sink, int nth, char * error, size_t error_size);
GGML_BACKEND_API void ssd_cpu_sink_call_close(struct ssd_cpu_sink * sink);
GGML_BACKEND_API void ssd_cpu_sink_call_join(struct ssd_cpu_sink * sink, int ith, int nth);
// The threads of a decode pool of `pool` that a decode graph runs on: all of them, less the CPUs the machine's other
// work took over the decode tokens so far, so that no thread of the graph waits behind that work at a barrier;
// `pool` where cpu.decode_participants fixes the count or the CPUs' busy time cannot be read. Call before the graph,
// with no run in progress.
GGML_BACKEND_API int ssd_cpu_sink_decode_threads(struct ssd_cpu_sink * sink, int pool);
// Next-layer expert prefetch: the experts that `layer` is predicted to select,
// best first, given before the decode run of the layer before it. Ignored when prefetch is off.
GGML_BACKEND_API void ssd_cpu_sink_prefetch_hint(struct ssd_cpu_sink * sink, int32_t layer, const int32_t * experts, int n);
// A grouped prefill's prediction of the next routed layer: the experts of `layer` that each of `ntokens` tokens is
// predicted to select, `k` a token best first (token-major), given before the prefill call of the layer before it.
// The read-ahead (prefill.lookahead) reads the experts it makes likely; ignored when that is off.
GGML_BACKEND_API void ssd_cpu_sink_prefill_hint(struct ssd_cpu_sink * sink, int32_t layer, const int32_t * experts,
    int ntokens, int k);

// Configure while no run is in progress. Layer quotas are assigned in priority
// order, up to max_experts_per_layer each; a final layer may receive a partial
// quota. Layer IDs are routed layers of the layout; a slot holds each role's
// largest read (ssd_expert_layout::read_bytes).
// Payload is an ordinary anonymous arena (platform/memory.h), never
// pinned/registered. Configuration does not touch payload pages. budget=0
// disables the cache. Reconfiguration releases the old arena first.
// max_experts_per_layer must be 1..896.
// Admission requires a readable host-ledger envelope (Linux: finite cgroup v2
// limits) and the context's host budget client. Only newly resident slots and
// conservative metadata/page-table costs are charged; the virtual payload
// budget is not prefaulted wholesale.
// Production fixes count_decay2/uniform retention with partial reclaim and
// reclaimable-file accounting. Explicit test policies exercise other supported
// algorithms through the testing factory. Unreadable resource guards reject
// admission; known shortages may discard low-score pages while retaining the
// mapping and policy heat. On Linux the caller must use swap0 and keep cgroup
// membership fixed until workers stop and resident mappings are released.
GGML_BACKEND_API bool ssd_cpu_sink_cache_configure(
        struct ssd_cpu_sink * sink, uint64_t budget_bytes,
        const int32_t * layer_priority, int n_layers, int max_experts_per_layer,
        char * error, size_t error_size);

// Call once before each logical token, and with decode=false before prefill or
// an unsupported batch. False disables cache use and by default unmaps pages;
// optional retention keeps weights only while headroom permits. A changed epoch
// (model/context identity), or nonconsecutive token without an intervening false,
// clears the mapping. Callers
// must serialize begin/configure/run as one sequence. Packs must be immutable
// during an epoch; replacing weights requires a new epoch even at the same fd.
GGML_BACKEND_API bool ssd_cpu_sink_cache_begin(
        struct ssd_cpu_sink * sink, uint64_t epoch, uint64_t token, bool decode,
        char * error, size_t error_size);
// A request's prefill boundary: cache_begin with decode=false, which also opens a
// new prefill phase when one is open. Repeated cache_begin(false) calls stay in an
// open phase, and a prompt evaluated outside any request leaves its phase open.
GGML_BACKEND_API bool ssd_cpu_sink_request_begin(
        struct ssd_cpu_sink * sink, uint64_t epoch, char * error, size_t error_size);
// Completes the phase transition after the scheduler reserve. decode=false
// only disarms the prefill OOM reclaimer; decode=true also grows the optional
// global VRAM tier. No-op when the elastic extension is unavailable or off.
GGML_BACKEND_API bool ssd_cpu_sink_vram_phase_complete(
        struct ssd_cpu_sink * sink, bool decode, char * error, size_t error_size);
// Reserve the GPU batch accumulator for this actual ubatch before streamed I/O begins.
GGML_BACKEND_API bool ssd_cpu_sink_vram_reserve_accumulator(
        struct ssd_cpu_sink * sink, int tokens, char * error, size_t error_size);
// As a prompt graph of `tokens` tokens is reserved, before it takes its room: the GPU tier's working memory a pass of
// that many tokens cannot run without, held at that size. False refuses the graph (a smaller ubatch is tried).
// Zero releases idle host imports for a heap recheck while keeping the current pass reserved.
GGML_BACKEND_API bool ssd_cpu_sink_vram_reserve_pass(
        struct ssd_cpu_sink * sink, int tokens, char * error, size_t error_size);
// Roll back a refused graph's pass, including its GPU working memory and idle imports.
GGML_BACKEND_API bool ssd_cpu_sink_vram_release_pass(
        struct ssd_cpu_sink * sink, char * error, size_t error_size);
// At load, after the context reserved its worst-case graph: on unified memory the GPU tier takes its storage for the
// routed experts (slots of the largest format) and grows into what the host-memory ledger leaves, after the RAM
// cache's demand; elsewhere (with a GPU tier or without) a RAM cache kept across requests that can give room back
// (CACHE_PARTIAL_RECLAIM or CACHE_ELASTIC) takes its arena and the pages of the slots the ledger admits now. A cache
// that cannot give room back takes nothing here: it is sized at the first decode token, after the first prefill's
// ledger requests, which an arena made now would refuse. experts_used: the model's routed experts a token.
GGML_BACKEND_API bool ssd_cpu_sink_vram_reserve(struct ssd_cpu_sink * sink, int experts_used, char * error, size_t error_size);
// Reclaimable discrete-GPU VRAM tier slot storage bytes currently allocated (0 on unified memory or without a tier).
GGML_BACKEND_API uint64_t ssd_cpu_sink_vram_device_bytes(struct ssd_cpu_sink * sink);
// Release quiescent GPU VRAM tier slot storage while preserving per-layer heat counters (true if empty or released).
GGML_BACKEND_API bool ssd_cpu_sink_vram_release(struct ssd_cpu_sink * sink, char * error, size_t error_size);
// At load, after the load's passes, before any request: the expert caches filled from the drive. No request has named
// an expert, so each layer's experts are taken in their order: the GPU tier's empty slots, shared alike among the
// layers, take each layer's first experts, then the RAM cache's empty slots the next ones. What no request uses is as
// good as an empty slot to whatever allocates later. A tier made at load on a discrete GPU first grows into the card
// if its memory has settled in the load's passes.
GGML_BACKEND_API bool ssd_cpu_sink_preload(struct ssd_cpu_sink * sink, char * error, size_t error_size);
GGML_BACKEND_API void ssd_cpu_sink_cache_get_stats(
        struct ssd_cpu_sink * sink, struct ssd_cpu_sink_cache_stats * stats);
// Room in host memory for other memory about to be allocated, decided by the host-memory ledger
// (ggml-ssd/host/ledger.h): `host_bytes` of host memory (host compute buffers, checkpoints, prompt-cache blobs) and
// `device_bytes` of GPU memory (device compute buffers), which count only where the GPU allocates out of the same
// DRAM. Both ledger terms, the envelope and the available memory less the floor, must still hold. On a unified-memory
// GPU the GPU tier gives blocks back first, then RAM cache slots go. Returns false when either would still be
// exceeded. With a null sink (before the first graph creates one) the ledger alone decides.
GGML_BACKEND_API bool ssd_cpu_sink_cache_make_room(struct ssd_cpu_sink * sink, uint64_t host_bytes, uint64_t device_bytes);
// Room for a prefill before it allocates anything: the ledger holds `pages` for the file pages of the weight rows its
// graph gathers by index (they come into the page cache while it runs) from now until the first decode token, beside
// the reserve and the floor, and makes room for its compute buffers (`host_bytes`, `device_bytes`, as
// ssd_cpu_sink_cache_make_room) beside them: the RAM cache gives back what both need at once, and the first decode
// token takes it back as far as the room allows then. A later call replaces the pages. Returns false when the room
// would still be short. With a null sink the ledger alone decides; the load step (ssd_cpu_sink_vram_reserve) leaves
// the pages held then uncommitted.
GGML_BACKEND_API bool ssd_cpu_sink_cache_prefill_room(struct ssd_cpu_sink * sink, uint64_t pages, uint64_t host_bytes,
        uint64_t device_bytes);
// Explicit reset/errors always release, even when cross-request retention is on.
GGML_BACKEND_API void ssd_cpu_sink_cache_reset(struct ssd_cpu_sink * sink);

// Single token of routed layer `layer`: input is its latent row, output gets
// one. Kernels are those of the layer's format in the layout: each role's CPU
// vec_dot against its input quantized to its vec_dot_type, up's and gate's one
// (e.g. Q3_K with a Q8_K input, MXFP4 with a Q8_0 input); gate may have
// another type than up's with the same input, down another again. ids<0 are
// skipped; each live weight must be finite and nonnegative. Caller supplies the final normalized weights. Each expert's down
// output is multiplied by its weight, then added in slot order, starting from
// the first live slot's product as the graph's sum does. On failure output
// must be discarded. This is ssd_cpu_sink_run_activation with SITU.
GGML_BACKEND_API bool ssd_cpu_sink_run(
        struct ssd_cpu_sink * sink, int32_t layer, const float * input,
        const int32_t * ids, const float * weights, int nslots,
        float situ_beta, float situ_linear_beta, float * output,
        struct ssd_cpu_sink_stats * stats, char * error, size_t error_size);

// Routed-expert activation between the up/gate and down projections.
// SITU (Kimi-K3): beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb), where lb <= 0
// keeps u linear; beta must be finite and positive and lb finite.
// SWIGLU_CLAMP (DeepSeek-V4.1): silu(min(g, L)) * clamp(u, -L, L), computed as
// the scalar GGML_GLU_OP_SWIGLU_CLAMP CPU kernel; L must be > 1e-6. An infinite
// L is SwiGLU in value but not in bits: the graph's SwiGLU kernel is vectorized.
// SWIGLU: silu(g) * u as GGML_GLU_OP_SWIGLU (ggml_swiglu_split) computes it, the
// vectorized CPU kernel over each whole hidden row; no parameter.
// GEGLU: gelu(g) * u (tanh approximation) as GGML_GLU_OP_GEGLU (ggml_geglu_split) computes it.
// REGLU: relu(g) * u as GGML_GLU_OP_REGLU (ggml_reglu_split) computes it.
// RELU_SQR (ungated): relu(u)^2; a limit L > 0 (NemoChonk) first bounds u to L*tanh(u/L), as the graph's scale,
// tanh and scale ops compute it; L must be 0 or finite and > 1e-6.
// SWIGLU_POST_CLAMP (Step35 / BailingMoE3): min(silu(g), L) * clamp(u, -L, L), using
// ggml_vec_silu_f32 to match the unfused graph op bit-for-bit; L must be > 1e-6.
// SWIGLU_OAI_MOE (MiniMax-M3): x = min(g, L), y = clamp(u, -L, L),
// (x / (1 + exp(alpha * (-x)))) * (y + 1) with alpha = 1.702; L must be finite and > 1e-6.
enum ssd_cpu_sink_activation_kind {
    SSD_CPU_SINK_ACTIVATION_SITU              = 0,
    SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP      = 1,
    SSD_CPU_SINK_ACTIVATION_SWIGLU            = 2,
    SSD_CPU_SINK_ACTIVATION_GEGLU             = 3,
    SSD_CPU_SINK_ACTIVATION_RELU_SQR          = 4,
    SSD_CPU_SINK_ACTIVATION_REGLU             = 5,
    SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP = 6,
    SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_MOE    = 7,
};

struct ssd_cpu_sink_activation {
    int32_t kind; // enum ssd_cpu_sink_activation_kind
    float   situ_beta;
    float   situ_linear_beta;
    float   swiglu_limit; // the clamped SwiGLU kinds' L, and RELU_SQR's soft clamp (0: none)
    // Optional borrowed normalization weights. RELU_SQR selects the expert's latent-length row
    // after RMS normalization, while gated activations multiply one shared row before RMS.
    const float * post_exp_norm;
    float post_exp_norm_eps;
    // Optional borrowed per-expert F32 biases indexed by expert ID:
    // up_bias and gate_bias are [experts][hidden], down_bias is [experts][latent].
    // Null leaves the corresponding projection unbiased.
    const float * up_bias;
    const float * gate_bias;
    const float * down_bias;
    // When true, multiply up (and gate) projections by the route's weight before
    // activation and skip multiplying the down projection afterward (e.g. llama4).
    // Must not be combined with post_exp_norm or per-expert biases.
    bool weight_before_ffn;
    // Optional borrowed per-expert F32 scales indexed by expert ID ([experts]).
    // Applied after optional bias and before activation (up/gate) or post_exp_norm/routing weight (down).
    // Null leaves the corresponding projection unscaled.
    const float * up_scale;
    const float * gate_scale;
    const float * down_scale;
};

// ssd_cpu_sink_run with an explicit activation. A configured GPU tier serves
// the experts it holds through its explicit-format ABI (ssd_vram_format_get_api).
GGML_BACKEND_API bool ssd_cpu_sink_run_activation(
        struct ssd_cpu_sink * sink, int32_t layer, const float * input,
        const int32_t * ids, const float * weights, int nslots,
        const struct ssd_cpu_sink_activation * activation, float * output,
        struct ssd_cpu_sink_stats * stats, char * error, size_t error_size);

// A decode ubatch of `ntokens` rows (a token and the draft rows it verifies) as one run of routed layer `layer`:
// input and output are ntokens latent rows, ids and weights ntokens rows of nslots (nslots * ntokens <= 256). Each
// expert the rows select is found in the GPU tier or the RAM cache, or read, once, and computed for every row that
// routes to it; each row's output is bit for bit its own ssd_cpu_sink_run_activation's. The RAM cache and the GPU
// tier take the rows' lookups and admissions as the rows' own runs would one after another, the token's heat
// counting the first row, except that an earlier row's experts stay held through the later rows' admissions. A
// prefetch of an expert any row selects is the run's, as for one row. Requires the ordered nonblocking scheduler
// (READY_FIRST and NONBLOCKING_DOWN_SCHED, as production runs), and computes on the CPU every expert the tier does
// not hold.
GGML_BACKEND_API bool ssd_cpu_sink_run_rows(
        struct ssd_cpu_sink * sink, int32_t layer, const float * input,
        const int32_t * ids, const float * weights, int nslots, int ntokens,
        const struct ssd_cpu_sink_activation * activation, float * output,
        struct ssd_cpu_sink_stats * stats, char * error, size_t error_size);

#ifdef __cplusplus
}
#endif
