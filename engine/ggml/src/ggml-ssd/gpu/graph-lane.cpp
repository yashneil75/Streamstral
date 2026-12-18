// Grouped prefill over a ggml backend, for a GPU that shares host memory: see graph-lane.h.
#include "graph-lane.h"
#include "shared-memory.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "host/arbiter.h"
#include "io/ring-types.h"
#include "place/layer-plan.h"
#include "platform/memory.h"
#include "platform/threads.h"
#include "../../ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace gpu {
namespace {

// Microseconds on the steady clock: what a lane reads unless its creator supplied a clock.
double steady_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void report(char * error, size_t size, const char * message) {
    if (error && size) { std::snprintf(error, size, "%s", message); }
}

// The most streamed SSD experts one graph takes: no more land at once than the sink's read ring holds.
constexpr size_t batch_experts = size_t(ssd::io::expert_ring_depth);
// The most experts one prefill graph batches when RAM/in-place experts are already ready in memory.
constexpr size_t max_prefill_experts = 16;
// Per-slot activation row target upper bound for relaxed row_limit: doubles short/medium passes so hot experts
// pack together instead of forcing 1-2 expert syncs, while capping long-context working memory growth.
constexpr size_t prefill_row_cap_max = 4096;
// A bound on one expert's tensors in a graph: 3 weights, optional 3 bias vectors + 3 inplace adds, optional index +
// get_rows input, 3 products, up to 9 activation ops (SiTU from plain operations), and optional 2 post-norm ops.
constexpr size_t tensors_per_expert = 40;
// Vulkan refuses host memory whose pointer or size is off the device's minImportedHostPointerAlignment, which ggml does
// not report (4 KiB on the GPUs we have seen); Metal maps the pages around any pointer. The lane's own working memory
// takes a bound above that.
constexpr size_t work_alignment = size_t(1) << 16;

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

// Fits decode batch wall time y = call_us + expert_us * count + route_us * extra_rows (all >= 0), where
// extra_rows = sub_rows - count >= 0 captures multi-row speculative decode compute per additional unique row.
// When every sample has extra_rows == 0 (pure 1-row decode), reduces identically to ssd_prefill_fit_line.
struct decode_sample {
    double count = 0.0;
    double extra_rows = 0.0;
    double us = 0.0;
    bool in_place = true;
};

void fit_decode_costs(const std::deque<decode_sample> & samples, double prior_call, double prior_expert,
        double & out_call, double & out_expert, double & out_extra) {
    if (samples.empty()) {
        out_call = prior_call;
        out_expert = prior_expert;
        out_extra = 0.0;
        return;
    }
    bool has_extra = false;
    ssd_prefill_fit s2;
    for (const auto & sm : samples) {
        s2.add(sm.count, sm.us);
        if (sm.extra_rows > 0.0) { has_extra = true; }
    }
    double call2 = prior_call, expert2 = prior_expert;
    ssd_prefill_fit_line(s2, prior_call, prior_expert, call2, expert2);
    if (!has_extra || samples.size() < 4) {
        out_call = call2;
        out_expert = expert2;
        out_extra = 0.0;
        return;
    }
    // 3x3 ridge-regularized normal equations for [call, expert, extra] toward [prior_call, prior_expert, 0].
    double a[3][3] = {};
    double b[3] = {};
    for (const auto & sm : samples) {
        const double x[3] = { 1.0, sm.count, sm.extra_rows };
        for (int r = 0; r < 3; ++r) {
            b[r] += x[r] * sm.us;
            for (int c = 0; c < 3; ++c) { a[r][c] += x[r] * x[c]; }
        }
    }
    const double lam[3] = { 1.0, 1.0, 4.0 };
    const double pr[3] = { prior_call, prior_expert, 0.0 };
    for (int i = 0; i < 3; ++i) {
        a[i][i] += lam[i];
        b[i] += lam[i] * pr[i];
    }
    // Solve 3x3 symmetric positive-definite linear system via Cramer's rule / Gaussian elimination.
    double m[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) { m[r][c] = a[r][c]; }
        m[r][3] = b[r];
    }
    bool ok = true;
    for (int p = 0; p < 3; ++p) {
        int piv = p;
        for (int r = p + 1; r < 3; ++r) {
            if (std::fabs(m[r][p]) > std::fabs(m[piv][p])) { piv = r; }
        }
        if (std::fabs(m[piv][p]) < 1e-12) { ok = false; break; }
        if (piv != p) { for (int c = p; c < 4; ++c) { std::swap(m[p][c], m[piv][c]); } }
        const double inv = 1.0 / m[p][p];
        for (int c = p; c < 4; ++c) { m[p][c] *= inv; }
        for (int r = 0; r < 3; ++r) {
            if (r == p) { continue; }
            const double f = m[r][p];
            for (int c = p; c < 4; ++c) { m[r][c] -= f * m[p][c]; }
        }
    }
    if (!ok || !std::isfinite(m[0][3]) || !std::isfinite(m[1][3]) || !std::isfinite(m[2][3]) ||
            m[0][3] < 0.0 || m[1][3] < 0.0 || m[2][3] <= 0.0) {
        // If extra_rows slope is non-positive or degenerate, fall back cleanly to the 2-parameter line.
        out_call = call2;
        out_expert = expert2;
        out_extra = 0.0;
        return;
    }
    out_call = m[0][3];
    out_expert = m[1][3];
    out_extra = m[2][3];
}

// Selects the relevant subset of decode samples for non-persistent UMA backends (Vulkan UMA) where
// early batches are copy-backed (copy_bytes > 0) before hot RAM windows are imported zero-copy.
// Once in-place execution is established, fits strictly from in-place samples so stale memcpy overhead
// does not inflate host_costs2(); if all recent batches revert to copy-backed execution, fits from
// copy-backed samples so fallback planning stays accurate. Persistent zero-residency backends (Metal)
// pass prefer_in_place=false and fit identically over all samples.
void fit_decode_costs_window(const std::deque<decode_sample> & samples, bool prefer_in_place,
        double prior_call, double prior_expert,
        double & out_call, double & out_expert, double & out_extra) {
    if (!prefer_in_place || samples.empty()) {
        fit_decode_costs(samples, prior_call, prior_expert, out_call, out_expert, out_extra);
        return;
    }
    size_t total_in_place = 0;
    for (const auto & sm : samples) {
        if (sm.in_place) { ++total_in_place; }
    }
    if (total_in_place == 0 || total_in_place == samples.size()) {
        fit_decode_costs(samples, prior_call, prior_expert, out_call, out_expert, out_extra);
        return;
    }
    constexpr size_t recent_span = 8;
    const size_t recent_begin = samples.size() > recent_span ? samples.size() - recent_span : 0;
    size_t recent_in_place = 0;
    for (size_t i = recent_begin; i < samples.size(); ++i) {
        if (samples[i].in_place) { ++recent_in_place; }
    }
    size_t tail_in_place = 0;
    for (size_t i = samples.size(); i > 0 && samples[i - 1].in_place; --i) {
        ++tail_in_place;
    }
    if ((total_in_place >= 4 && recent_in_place > 0) || tail_in_place >= 2) {
        std::deque<decode_sample> filtered;
        for (const auto & sm : samples) {
            if (sm.in_place) { filtered.push_back(sm); }
        }
        fit_decode_costs(filtered, prior_call, prior_expert, out_call, out_expert, out_extra);
        return;
    }
    if (recent_in_place == 0 && samples.size() >= recent_span) {
        std::deque<decode_sample> filtered;
        for (const auto & sm : samples) {
            if (!sm.in_place) { filtered.push_back(sm); }
        }
        fit_decode_costs(filtered, prior_call, prior_expert, out_call, out_expert, out_extra);
        return;
    }
    fit_decode_costs(samples, prior_call, prior_expert, out_call, out_expert, out_extra);
}

#if defined(_MSC_VER)
#define SSD_LANE_RESTRICT __restrict
#else
#define SSD_LANE_RESTRICT __restrict__
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Token chunk granularity for parallel accumulation: 128 tokens = 128 bytes of touched[],
// matching 64-byte and 128-byte (Apple Silicon) cache lines so workers never false-share touched[].
constexpr int accum_token_chunk = 128;
// Minimum float volume (routes * latent or tokens * latent) to wake helper threads:
// exposed steps (final/stalled batch, input copy, output finish) parallelize above 512 Ki floats (2 MiB);
// batches overlapped with an in-flight GPU graph use a higher 2 Mi floats (8 MiB) threshold so small
// GPU-bound batches stay single-threaded without contending with CPU-sink worker threads.
constexpr size_t parallel_min_floats = size_t(1) << 19;     // 512 Ki floats (2 MiB)
constexpr size_t parallel_ovl_min_floats = size_t(1) << 21; // 2 Mi floats (8 MiB)

static inline void scale_row(float * SSD_LANE_RESTRICT dst, const float * SSD_LANE_RESTRICT src, int n, float w) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    for (; c + 16 <= n; c += 16) {
        const float32x4_t s0 = vld1q_f32(src + c + 0);
        const float32x4_t s1 = vld1q_f32(src + c + 4);
        const float32x4_t s2 = vld1q_f32(src + c + 8);
        const float32x4_t s3 = vld1q_f32(src + c + 12);
        vst1q_f32(dst + c + 0,  vmulq_f32(s0, vw));
        vst1q_f32(dst + c + 4,  vmulq_f32(s1, vw));
        vst1q_f32(dst + c + 8,  vmulq_f32(s2, vw));
        vst1q_f32(dst + c + 12, vmulq_f32(s3, vw));
    }
#endif
    for (; c < n; ++c) { dst[c] = src[c] * w; }
}

static inline void fmadd_row(float * SSD_LANE_RESTRICT dst, const float * SSD_LANE_RESTRICT src, int n, float w) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    for (; c + 16 <= n; c += 16) {
        const float32x4_t s0 = vld1q_f32(src + c + 0);
        const float32x4_t s1 = vld1q_f32(src + c + 4);
        const float32x4_t s2 = vld1q_f32(src + c + 8);
        const float32x4_t s3 = vld1q_f32(src + c + 12);
        const float32x4_t d0 = vld1q_f32(dst + c + 0);
        const float32x4_t d1 = vld1q_f32(dst + c + 4);
        const float32x4_t d2 = vld1q_f32(dst + c + 8);
        const float32x4_t d3 = vld1q_f32(dst + c + 12);
        vst1q_f32(dst + c + 0,  vfmaq_f32(d0, s0, vw));
        vst1q_f32(dst + c + 4,  vfmaq_f32(d1, s1, vw));
        vst1q_f32(dst + c + 8,  vfmaq_f32(d2, s2, vw));
        vst1q_f32(dst + c + 12, vfmaq_f32(d3, s3, vw));
    }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; c < n; ++c) { dst[c] = std::fmaf(src[c], w, dst[c]); }
#else
    for (; c < n; ++c) { dst[c] += src[c] * w; }
#endif
}

template <bool Init>
static inline void fmadd_row_2(float * SSD_LANE_RESTRICT dst,
        const float * SSD_LANE_RESTRICT a0, float w0,
        const float * SSD_LANE_RESTRICT a1, float w1, int n) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    for (; c + 16 <= n; c += 16) {
        float32x4_t d0, d1, d2, d3;
        if constexpr (Init) {
            d0 = vmulq_f32(vld1q_f32(a0 + c + 0),  vw0);
            d1 = vmulq_f32(vld1q_f32(a0 + c + 4),  vw0);
            d2 = vmulq_f32(vld1q_f32(a0 + c + 8),  vw0);
            d3 = vmulq_f32(vld1q_f32(a0 + c + 12), vw0);
        } else {
            d0 = vfmaq_f32(vld1q_f32(dst + c + 0),  vld1q_f32(a0 + c + 0),  vw0);
            d1 = vfmaq_f32(vld1q_f32(dst + c + 4),  vld1q_f32(a0 + c + 4),  vw0);
            d2 = vfmaq_f32(vld1q_f32(dst + c + 8),  vld1q_f32(a0 + c + 8),  vw0);
            d3 = vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(a0 + c + 12), vw0);
        }
        d0 = vfmaq_f32(d0, vld1q_f32(a1 + c + 0),  vw1);
        d1 = vfmaq_f32(d1, vld1q_f32(a1 + c + 4),  vw1);
        d2 = vfmaq_f32(d2, vld1q_f32(a1 + c + 8),  vw1);
        d3 = vfmaq_f32(d3, vld1q_f32(a1 + c + 12), vw1);
        vst1q_f32(dst + c + 0,  d0);
        vst1q_f32(dst + c + 4,  d1);
        vst1q_f32(dst + c + 8,  d2);
        vst1q_f32(dst + c + 12, d3);
    }
#endif
    if constexpr (Init) {
        for (; c < n; ++c) {
            float d = a0[c] * w0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            d = std::fmaf(a1[c], w1, d);
#else
            d += a1[c] * w1;
#endif
            dst[c] = d;
        }
    } else {
        for (; c < n; ++c) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            float d = std::fmaf(a0[c], w0, dst[c]);
            d = std::fmaf(a1[c], w1, d);
#else
            float d = dst[c] + a0[c] * w0;
            d += a1[c] * w1;
#endif
            dst[c] = d;
        }
    }
}

template <bool Init>
static inline void fmadd_row_3(float * SSD_LANE_RESTRICT dst,
        const float * SSD_LANE_RESTRICT a0, float w0,
        const float * SSD_LANE_RESTRICT a1, float w1,
        const float * SSD_LANE_RESTRICT a2, float w2, int n) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2);
    for (; c + 16 <= n; c += 16) {
        float32x4_t d0, d1, d2, d3;
        if constexpr (Init) {
            d0 = vmulq_f32(vld1q_f32(a0 + c + 0),  vw0);
            d1 = vmulq_f32(vld1q_f32(a0 + c + 4),  vw0);
            d2 = vmulq_f32(vld1q_f32(a0 + c + 8),  vw0);
            d3 = vmulq_f32(vld1q_f32(a0 + c + 12), vw0);
        } else {
            d0 = vfmaq_f32(vld1q_f32(dst + c + 0),  vld1q_f32(a0 + c + 0),  vw0);
            d1 = vfmaq_f32(vld1q_f32(dst + c + 4),  vld1q_f32(a0 + c + 4),  vw0);
            d2 = vfmaq_f32(vld1q_f32(dst + c + 8),  vld1q_f32(a0 + c + 8),  vw0);
            d3 = vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(a0 + c + 12), vw0);
        }
        d0 = vfmaq_f32(d0, vld1q_f32(a1 + c + 0),  vw1);
        d1 = vfmaq_f32(d1, vld1q_f32(a1 + c + 4),  vw1);
        d2 = vfmaq_f32(d2, vld1q_f32(a1 + c + 8),  vw1);
        d3 = vfmaq_f32(d3, vld1q_f32(a1 + c + 12), vw1);
        d0 = vfmaq_f32(d0, vld1q_f32(a2 + c + 0),  vw2);
        d1 = vfmaq_f32(d1, vld1q_f32(a2 + c + 4),  vw2);
        d2 = vfmaq_f32(d2, vld1q_f32(a2 + c + 8),  vw2);
        d3 = vfmaq_f32(d3, vld1q_f32(a2 + c + 12), vw2);
        vst1q_f32(dst + c + 0,  d0);
        vst1q_f32(dst + c + 4,  d1);
        vst1q_f32(dst + c + 8,  d2);
        vst1q_f32(dst + c + 12, d3);
    }
#endif
    if constexpr (Init) {
        for (; c < n; ++c) {
            float d = a0[c] * w0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            d = std::fmaf(a1[c], w1, d);
            d = std::fmaf(a2[c], w2, d);
#else
            d += a1[c] * w1;
            d += a2[c] * w2;
#endif
            dst[c] = d;
        }
    } else {
        for (; c < n; ++c) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            float d = std::fmaf(a0[c], w0, dst[c]);
            d = std::fmaf(a1[c], w1, d);
            d = std::fmaf(a2[c], w2, d);
#else
            float d = dst[c] + a0[c] * w0;
            d += a1[c] * w1;
            d += a2[c] * w2;
#endif
            dst[c] = d;
        }
    }
}

template <bool Init>
static inline void fmadd_row_4(float * SSD_LANE_RESTRICT dst,
        const float * SSD_LANE_RESTRICT a0, float w0,
        const float * SSD_LANE_RESTRICT a1, float w1,
        const float * SSD_LANE_RESTRICT a2, float w2,
        const float * SSD_LANE_RESTRICT a3, float w3, int n) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2);
    const float32x4_t vw3 = vdupq_n_f32(w3);
    for (; c + 16 <= n; c += 16) {
        float32x4_t d0, d1, d2, d3;
        if constexpr (Init) {
            d0 = vmulq_f32(vld1q_f32(a0 + c + 0),  vw0);
            d1 = vmulq_f32(vld1q_f32(a0 + c + 4),  vw0);
            d2 = vmulq_f32(vld1q_f32(a0 + c + 8),  vw0);
            d3 = vmulq_f32(vld1q_f32(a0 + c + 12), vw0);
        } else {
            d0 = vfmaq_f32(vld1q_f32(dst + c + 0),  vld1q_f32(a0 + c + 0),  vw0);
            d1 = vfmaq_f32(vld1q_f32(dst + c + 4),  vld1q_f32(a0 + c + 4),  vw0);
            d2 = vfmaq_f32(vld1q_f32(dst + c + 8),  vld1q_f32(a0 + c + 8),  vw0);
            d3 = vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(a0 + c + 12), vw0);
        }
        d0 = vfmaq_f32(d0, vld1q_f32(a1 + c + 0),  vw1);
        d1 = vfmaq_f32(d1, vld1q_f32(a1 + c + 4),  vw1);
        d2 = vfmaq_f32(d2, vld1q_f32(a1 + c + 8),  vw1);
        d3 = vfmaq_f32(d3, vld1q_f32(a1 + c + 12), vw1);
        d0 = vfmaq_f32(d0, vld1q_f32(a2 + c + 0),  vw2);
        d1 = vfmaq_f32(d1, vld1q_f32(a2 + c + 4),  vw2);
        d2 = vfmaq_f32(d2, vld1q_f32(a2 + c + 8),  vw2);
        d3 = vfmaq_f32(d3, vld1q_f32(a2 + c + 12), vw2);
        d0 = vfmaq_f32(d0, vld1q_f32(a3 + c + 0),  vw3);
        d1 = vfmaq_f32(d1, vld1q_f32(a3 + c + 4),  vw3);
        d2 = vfmaq_f32(d2, vld1q_f32(a3 + c + 8),  vw3);
        d3 = vfmaq_f32(d3, vld1q_f32(a3 + c + 12), vw3);
        vst1q_f32(dst + c + 0,  d0);
        vst1q_f32(dst + c + 4,  d1);
        vst1q_f32(dst + c + 8,  d2);
        vst1q_f32(dst + c + 12, d3);
    }
#endif
    if constexpr (Init) {
        for (; c < n; ++c) {
            float d = a0[c] * w0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            d = std::fmaf(a1[c], w1, d);
            d = std::fmaf(a2[c], w2, d);
            d = std::fmaf(a3[c], w3, d);
#else
            d += a1[c] * w1;
            d += a2[c] * w2;
            d += a3[c] * w3;
#endif
            dst[c] = d;
        }
    } else {
        for (; c < n; ++c) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            float d = std::fmaf(a0[c], w0, dst[c]);
            d = std::fmaf(a1[c], w1, d);
            d = std::fmaf(a2[c], w2, d);
            d = std::fmaf(a3[c], w3, d);
#else
            float d = dst[c] + a0[c] * w0;
            d += a1[c] * w1;
            d += a2[c] * w2;
            d += a3[c] * w3;
#endif
            dst[c] = d;
        }
    }
}

static inline void add_row(float * SSD_LANE_RESTRICT dst, const float * SSD_LANE_RESTRICT src, int n) {
    int c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; c + 16 <= n; c += 16) {
        const float32x4_t s0 = vld1q_f32(src + c + 0);
        const float32x4_t s1 = vld1q_f32(src + c + 4);
        const float32x4_t s2 = vld1q_f32(src + c + 8);
        const float32x4_t s3 = vld1q_f32(src + c + 12);
        const float32x4_t d0 = vld1q_f32(dst + c + 0);
        const float32x4_t d1 = vld1q_f32(dst + c + 4);
        const float32x4_t d2 = vld1q_f32(dst + c + 8);
        const float32x4_t d3 = vld1q_f32(dst + c + 12);
        vst1q_f32(dst + c + 0,  vaddq_f32(d0, s0));
        vst1q_f32(dst + c + 4,  vaddq_f32(d1, s1));
        vst1q_f32(dst + c + 8,  vaddq_f32(d2, s2));
        vst1q_f32(dst + c + 12, vaddq_f32(d3, s3));
    }
#endif
    for (; c < n; ++c) { dst[c] += src[c]; }
}

// Persistent lightweight helper pool for large prefill output accumulation and copy steps.
// Lazily spawns helper threads so small passes and decode pay zero thread overhead, and parks
// idle helpers on OS wait-on-address with zero CPU spin.
struct lane_pool {
    struct event {
        alignas(64) std::atomic<uint32_t> count{0};
        std::atomic<uint32_t> sleepers{0};

        template <typename Ready>
        void wait(Ready ready) {
            while (!ready()) {
                const uint32_t seen = count.load();
                sleepers.fetch_add(1);
                if (!ready()) { ssd::platform::wait_on(count, seen); }
                sleepers.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        void notify() {
            count.fetch_add(1);
            if (sleepers.load() > 0) { ssd::platform::wake_all(count); }
        }
    };

    int target_threads = 1;
    bool started = false;
    std::vector<std::thread> helpers;
    void (*job_fn)(void *, int, int) = nullptr;
    void * job_ctx = nullptr;
    int job_total = 1;
    alignas(64) std::atomic<uint32_t> job_gen{0};
    alignas(64) std::atomic<uint32_t> pending{0};
    std::atomic<bool> stopping{false};
    event start_ev;
    event done_ev;

    lane_pool() {
        ssd::platform::cpu_list cpus;
        const int hw = ssd::platform::process_cpus(cpus) && !cpus.empty()
            ? int(cpus.size())
            : int(std::thread::hardware_concurrency());
        target_threads = hw >= 2 ? std::min(4, std::max(2, hw / 4)) : 1;
    }
    ~lane_pool() { shutdown(); }
    lane_pool(const lane_pool &) = delete;
    lane_pool & operator=(const lane_pool &) = delete;

    int max_threads() const { return target_threads; }

    void ensure_started() {
        if (started || target_threads <= 1) { return; }
        started = true;
        const int n_helpers = target_threads - 1;
        helpers.reserve(size_t(n_helpers));
        for (int h = 0; h < n_helpers; ++h) {
            try {
                helpers.emplace_back([this, tid = h + 1] { helper_loop(tid); });
            } catch (...) {
                break;
            }
        }
    }
    void shutdown() {
        if (helpers.empty()) { return; }
        stopping.store(true);
        start_ev.notify();
        for (auto & t : helpers) {
            if (t.joinable()) { t.join(); }
        }
        helpers.clear();
        started = false;
        stopping.store(false, std::memory_order_relaxed);
    }
    void helper_loop(int tid) {
        (void) ssd::platform::set_thread_role(ssd::platform::thread_role::io);
        uint32_t seen_gen = 0;
        for (;;) {
            start_ev.wait([&] { return stopping.load() || job_gen.load() != seen_gen; });
            if (stopping.load()) { return; }
            seen_gen = job_gen.load();
            job_fn(job_ctx, tid, job_total);
            if (pending.fetch_sub(1) == 1) { done_ev.notify(); }
        }
    }
    template <typename Fn>
    void run(Fn && fn) {
        ensure_started();
        const int n_helpers = int(helpers.size());
        if (n_helpers == 0) {
            fn(0, 1);
            return;
        }
        job_fn = [](void * ctx, int tid, int total) { (*static_cast<Fn *>(ctx))(tid, total); };
        job_ctx = &fn;
        job_total = n_helpers + 1;
        pending.store(uint32_t(n_helpers));
        job_gen.fetch_add(1);
        start_ev.notify();
        fn(0, job_total);
        for (int spin = 0; spin < 256; ++spin) {
            if (pending.load() == 0) { return; }
            ssd::platform::cpu_relax();
        }
        done_ev.wait([&] { return pending.load() == 0; });
    }
};

// A range of host memory the device reads in place.
struct imported_range {
    const char * base;
    size_t bytes;
    ggml_backend_buffer_t buffer;
};

struct lane_expert {
    int32_t request;
    const void * role[3];
    int (*stage)(void *, int32_t, int);
    void * stage_context;
    std::vector<int32_t> rows;  // its distinct tokens, ascending
    std::vector<float> weights;
    std::vector<std::pair<size_t, float>> extra_weights;
    std::vector<float> norm;
    std::vector<float> up_bias;
    std::vector<float> gate_bias;
    std::vector<float> down_bias;
    float up_scale = 1.0f;
    float gate_scale = 1.0f;
    float down_scale = 1.0f;
    bool has_up_scale = false;
    bool has_gate_scale = false;
    bool has_down_scale = false;
};

// The chain's line from whole graphs: a graph of c experts and r rows takes c * fixed + r * route. Least squares over
// the pass, both terms kept at or above zero; a pass's per-expert sums for the cost table are then built from the line.
struct batch_fit {
    double cc = 0, cr = 0, rr = 0, ct = 0, rt = 0;
    void add(double count, double rows, double us) {
        cc += count * count; cr += count * rows; rr += rows * rows; ct += count * us; rt += rows * us;
    }
    void line(double & fixed, double & route) const {
        const double det = cc * rr - cr * cr;
        fixed = det > 0 ? (ct * rr - rt * cr) / det : -1.0;
        route = det > 0 ? (rt * cc - ct * cr) / det : -1.0;
        if (fixed < 0) { fixed = 0; route = rr > 0 ? rt / rr : 0; }
        else if (route < 0) { route = 0; fixed = cc > 0 ? ct / cc : 0; }
    }
};

struct lane {
    using import_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
    using weight_align_fn = size_t (*)(ggml_backend_dev_t, enum ggml_type);
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend = nullptr;
    ssd::host::context_client * host = nullptr;
    // Every duration the lane measures, and so every cost it fits, is read from this clock
    // (runtime_services::clock_us); null is the steady clock.
    double (*clock_us)() = nullptr;
    double now_us() const { return clock_us ? clock_us() : steady_us(); }
    double elapsed_us(double start) const { return now_us() - start; }
    import_fn import_no_res = nullptr;
    weight_align_fn weight_align = nullptr;
    bool decode_host_enabled = false;
    size_t tensor_alignment = 1;
    std::mutex imports_mutex;
    std::vector<imported_range> imports;
    // Unified-memory GPU backends (notably Metal's recommendedMaxWorkingSetSize) allow allocating buffers past their
    // working-set limit and only fail later when a command buffer runs (kIOGPUCommandBufferCallbackErrorOutOfMemory).
    // Check the device's own reported free memory before binding new working slots or host-memory imports.
    static bool device_has_memory(ggml_backend_dev_t dev, size_t needed) {
        if (!dev || !needed) { return true; }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total == 0) { return true; }
        if (free > total) { free = 0; }
        return needed <= free;
    }
    // One working-memory buffer: prefers zero-residency host import (Metal), then buffer_from_host_ptr (Vulkan with
    // VK_EXT_external_memory_host), and finally falls back to a directly allocated host-accessible unified buffer
    // (Vulkan UMA devices without external_memory_host). Backed by direct OS VM mappings (arena_reserve/arena_release)
    // rather than malloc so releasing returns touched pages immediately to the OS (and macOS phys_footprint).
    struct work_slot {
        void * raw_alloc = nullptr;
        size_t raw_bytes = 0;
        void * host_alloc = nullptr;
        size_t bytes = 0;
        ggml_backend_buffer_t buffer = nullptr;
        char * base = nullptr;
        char * host = nullptr;

        void release(ssd::host::context_client * host_client = nullptr) {
            const bool had = buffer != nullptr || raw_alloc != nullptr;
            if (buffer) { ggml_backend_buffer_free(buffer); buffer = nullptr; }
            if (raw_alloc) { ssd::platform::arena_release(raw_alloc, raw_bytes); raw_alloc = nullptr; raw_bytes = 0; }
            host_alloc = nullptr;
            bytes = 0; base = nullptr; host = nullptr;
            if (had && host_client) { (void) host_client->note_known_memory_change(); }
        }
        void alloc(ggml_backend_dev_t dev, import_fn no_res, ssd::host::context_client * host_client, size_t needed,
                ssd::host::requester who = ssd::host::requester::outside) {
            if (bytes >= needed && buffer) { return; }
            release(host_client);
            auto ticket = host_client ? host_client->take(needed, 0, who, false,
                ssd::host::allocation_class::tracked) : ssd::result<ssd::host::allocation_ticket>{};
            if (host_client && !ticket) { throw std::runtime_error(ticket.error); }
            if (!device_has_memory(dev, needed)) {
                throw std::runtime_error("device working set refused the GPU lane's working memory");
            }
            const size_t page = ssd::platform::page_size();
            const size_t pad = work_alignment > page ? work_alignment : 0;
            void * raw = nullptr;
            size_t map_bytes = 0;
            void * mem = nullptr;
            if (needed <= std::numeric_limits<size_t>::max() - pad) {
                map_bytes = needed + pad;
                raw = ssd::platform::arena_reserve(map_bytes, nullptr, 0);
                if (raw) {
                    const uintptr_t aligned = (uintptr_t(raw) + work_alignment - 1) & ~(uintptr_t(work_alignment) - 1);
                    mem = reinterpret_cast<void *>(aligned);
                    if (!ssd::platform::arena_commit(mem, needed)) {
                        ssd::platform::arena_release(raw, map_bytes);
                        raw = nullptr;
                        map_bytes = 0;
                        mem = nullptr;
                    }
                }
            }
            const bool mem_ok = mem != nullptr;
            ggml_backend_buffer_t buf = nullptr;
            if (mem) {
                buf = no_res ? no_res(dev, mem, needed, needed)
                             : ggml_backend_dev_buffer_from_host_ptr(dev, mem, needed, needed);
                if (!buf) {
                    ssd::platform::arena_release(raw, map_bytes);
                    raw = nullptr;
                    map_bytes = 0;
                    mem = nullptr;
                }
            }
            if (!buf) {
                ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
                if (buft && ggml_backend_buft_is_host_accessible(buft)) {
                    buf = ggml_backend_buft_alloc_buffer(buft, needed);
                    if (buf && !ggml_backend_buffer_get_base(buf)) {
                        ggml_backend_buffer_free(buf);
                        buf = nullptr;
                    }
                }
            }
            if (!buf) {
                throw std::runtime_error(mem_ok ? "the GPU cannot read the lane's working memory in place"
                                                : "the GPU lane cannot allocate its working memory");
            }
            // Touch every page before committing the host ticket so OS memory accounting (such as
            // macOS phys_footprint and Linux RSS) reflects the lane's working slots immediately and
            // subsequent graph/workspace admission cannot overcommit unified memory.
            if (mem && host_client) {
                (void) ssd::platform::arena_populate(mem, needed);
            }
            if (host_client) { ticket.value.commit(); }
            raw_alloc = raw;
            raw_bytes = raw ? map_bytes : 0;
            host_alloc = mem;
            buffer = buf;
            bytes = needed;
            base = static_cast<char *>(ggml_backend_buffer_get_base(buf));
            host = host_alloc ? static_cast<char *>(host_alloc) : base;
        }
        char * host_of(const ggml_tensor * tensor) const {
            return host + (static_cast<const char *>(tensor->data) - base);
        }
    };
    // Ping-pong working memory slots for async prefill overlap (slot 0 also serves decode), plus a read-only shared
    // per-pass buffer holding the pass's input rows and optional post-norm weights.
    work_slot work_slots[2];
    work_slot pass_shared;
    int latent = 0, hidden = 0;
    int experts_per_layer = 0;
    ggml_type up_type = GGML_TYPE_COUNT, gate_type = GGML_TYPE_COUNT, down_type = GGML_TYPE_COUNT;  // the prepared layer's
    bool format_known = false, usable = false;
    bool current_can_get_rows = false, current_can_post_norm = false;
    int current_format = -1;
    // Every format of the declared layout, with the device's answer, and each layer's (layer_format, by layer ID). A
    // pass's working memory holds copies of the largest expert of those it runs, whichever layer comes next.
    struct known_format {
        ggml_type up, gate, down;
        bool usable = false;
        bool can_get_rows = false;
        bool can_post_norm = false;
        std::set<std::pair<int, size_t>> warmed = {};
        std::set<std::pair<int, size_t>> decode_warmed = {};
    };
    std::vector<known_format> formats;
    std::vector<int> layer_format;
    std::vector<int32_t> request_experts;
    size_t largest_expert = 0;
    bool any_can_get_rows = false, any_can_post_norm = false;
    bool pass_ready = false;  // this pass's working memory is there (reserve_pass): else every expert stays on the CPU
    int pass_tokens = 0;      // the tokens it was reserved for
    // Persistent worker serving both grouped prefill passes and decode host batches.
    struct decode_route {
        int32_t out_route;
        int32_t input_row;
        float weight;
    };
    struct decode_batch {
        std::vector<ssd_vram_host_job> jobs;
    };
    struct prepared_decode_job {
        ssd_vram_host_job job;
        std::vector<int32_t> urows;
        std::vector<float> urow_weights;
        std::vector<decode_route> routes;
        std::vector<size_t> route_urow;
        size_t n_urows = 1;
        size_t copy_bytes = 0;
        imported_range role_range[3] = {};
        bool role_in_place[3] = { false, false, false };
        bool single_row = false;
    };
    struct inflight_decode {
        std::vector<prepared_decode_job> items;
        size_t pos = 0, end = 0;
        uint64_t sub_rows = 0;
        ggml_context * ctx = nullptr;
        std::vector<ggml_tensor *> outputs;
        double compute_start = 0.0;
        double build_us = 0.0;
        double submit_us = 0.0;
        bool in_place = true;
        bool active = false;
    };
    std::mutex work_mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::thread worker;
    lane_pool pool;
    bool worker_started = false;
    bool worker_stop = false;
    bool prefill_pending = false;
    bool worker_busy = false;
    inflight_decode decode_inflight;
    std::deque<decode_batch> decode_queue;
    // One grouped-prefill pass, from launch to finish.
    std::vector<lane_expert> experts;
    const char * input = nullptr;
    size_t input_stride = 0;
    ssd_vram_activation activation = {};
    std::vector<float> post_norm;  // latent weights of a per-expert post norm, or empty
    float post_norm_eps = 0.0f;
    int ntokens = 0;
    std::vector<float> accumulator;
    std::vector<uint8_t> touched;
    std::string failure;
    ssd_vram_prefill_stats stats = {};
    batch_fit fit, fallback_fit;
    double last_fixed_us = 0, last_route_us = 0;
    uint64_t total_experts = 0, total_routes = 0, copied_bytes = 0;
    uint64_t prefill_batches = 0, prefill_get_rows_batches = 0, prefill_post_norm_batches = 0, prefill_async_overlaps = 0;
    double prefill_prep_us = 0.0, prefill_compute_us = 0.0, prefill_sync_us = 0.0, prefill_add_us = 0.0, prefill_out_us = 0.0;
    // One decode layer (1-row or multi-row speculative), from format prepare/launch to finish.
    bool decode_live = false;
    bool decode_multi_row = false;
    bool decode_work_ready = false;
    bool decode_layer_used = false;
    int decode_nrequests = 0;
    int decode_routes = 0;
    double decode_layer_mean_extra_rows = 0.0;
    ssd_vram_activation decode_activation = {};
    std::vector<int32_t> decode_request_experts;
    std::vector<float> decode_up_bias;
    std::vector<float> decode_gate_bias;
    std::vector<float> decode_down_bias;
    std::vector<float> decode_up_scale;
    std::vector<float> decode_gate_scale;
    std::vector<float> decode_down_scale;
    std::vector<float> decode_input_copy;
    std::vector<std::vector<decode_route>> decode_req_routes;
    std::vector<float> decode_out;
    std::vector<uint8_t> decode_done;
    std::string decode_failure;
    std::mutex costs_mutex;
    std::deque<decode_sample> decode_samples;
    bool decode_costs_measured = false;
    double decode_call_us = 0.0, decode_expert_us = 0.0, decode_route_us = 0.0;
    double decode_build_us = 0.0, decode_submit_us = 0.0, decode_compute_us = 0.0, decode_out_us = 0.0, decode_wait_us = 0.0;
    uint64_t decode_batches = 0, decode_in_place_batches = 0, decode_experts = 0, decode_total_routes = 0;

    ~lane() {
        drain();
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            worker_stop = true;
        }
        work_cv.notify_one();
        if (worker.joinable()) { worker.join(); }
        pool.shutdown();
        GGML_LOG_INFO("[graph_lane] experts=%llu routes=%llu copied_bytes=%llu prefill_batches=%llu "
            "prefill_overlaps=%llu prefill_get_rows=%llu prefill_post_norm=%llu prefill_prep_ms=%.1f "
            "prefill_compute_ms=%.1f prefill_sync_ms=%.1f prefill_add_ms=%.1f prefill_out_ms=%.1f "
            "decode_batches=%llu decode_in_place_batches=%llu decode_experts=%llu decode_routes=%llu "
            "decode_call_us=%.1f decode_expert_us=%.1f decode_route_us=%.1f decode_build_ms=%.1f "
            "decode_submit_ms=%.1f decode_compute_ms=%.1f decode_out_ms=%.1f decode_wait_ms=%.1f\n",
            (unsigned long long) total_experts, (unsigned long long) total_routes, (unsigned long long) copied_bytes,
            (unsigned long long) prefill_batches, (unsigned long long) prefill_async_overlaps,
            (unsigned long long) prefill_get_rows_batches, (unsigned long long) prefill_post_norm_batches,
            prefill_prep_us / 1e3, prefill_compute_us / 1e3, prefill_sync_us / 1e3, prefill_add_us / 1e3, prefill_out_us / 1e3,
            (unsigned long long) decode_batches, (unsigned long long) decode_in_place_batches,
            (unsigned long long) decode_experts, (unsigned long long) decode_total_routes,
            decode_call_us, decode_expert_us, decode_route_us,
            decode_build_us / 1e3, decode_submit_us / 1e3, decode_compute_us / 1e3, decode_out_us / 1e3,
            decode_wait_us / 1e3);
        release_work();
        for (const auto & range : imports) { ggml_backend_buffer_free(range.buffer); }
        if (backend) { ggml_backend_free(backend); }
    }
    void ensure_worker() {
        std::lock_guard<std::mutex> lock(work_mutex);
        if (worker_started) { return; }
        worker = std::thread([this] { worker_loop(); });
        worker_started = true;
    }
    void drain() {
        std::unique_lock<std::mutex> lock(work_mutex);
        done_cv.wait(lock, [this] {
            return !prefill_pending && !decode_inflight.active && decode_queue.empty() && !worker_busy;
        });
    }
    void worker_loop() {
        (void) ssd::platform::set_thread_role(ssd::platform::thread_role::io);
        for (;;) {
            bool do_prefill = false;
            inflight_decode inflight;
            bool do_inflight = false;
            decode_batch batch;
            bool do_decode = false;
            {
                std::unique_lock<std::mutex> lock(work_mutex);
                work_cv.wait(lock, [this] {
                    return worker_stop || prefill_pending || decode_inflight.active || !decode_queue.empty();
                });
                if (prefill_pending) {
                    prefill_pending = false;
                    worker_busy = true;
                    do_prefill = true;
                } else if (decode_inflight.active) {
                    inflight = std::move(decode_inflight);
                    decode_inflight = {};
                    worker_busy = true;
                    do_inflight = true;
                } else if (!decode_queue.empty()) {
                    batch = std::move(decode_queue.front());
                    decode_queue.pop_front();
                    // Coalesce any decode batches already queued so the backend executes them in one graph.
                    while (!decode_queue.empty()) {
                        auto & more = decode_queue.front().jobs;
                        batch.jobs.insert(batch.jobs.end(), more.begin(), more.end());
                        decode_queue.pop_front();
                    }
                    worker_busy = true;
                    do_decode = true;
                } else if (worker_stop) {
                    return;
                }
            }
            if (do_prefill) {
                run_pass();
            } else if (do_inflight) {
                try {
                    complete_decode_subbatch(inflight);
                    if (decode_failure.empty() && inflight.end < inflight.items.size()) {
                        run_decode_items(inflight.items, inflight.end);
                    }
                } catch (const std::exception & e) {
                    if (decode_failure.empty()) { decode_failure = e.what(); }
                }
            } else if (do_decode) {
                try {
                    if (decode_failure.empty()) {
                        auto items = prepare_decode_items(batch.jobs.data(), batch.jobs.size());
                        run_decode_items(items, 0);
                    }
                } catch (const std::exception & e) {
                    if (decode_failure.empty()) { decode_failure = e.what(); }
                }
            }
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                worker_busy = false;
                if (!prefill_pending && !decode_inflight.active && decode_queue.empty()) { done_cv.notify_all(); }
            }
        }
    }
    void release_work() {
        work_slots[0].release(host);
        work_slots[1].release(host);
        pass_shared.release(host);
        pass_ready = false;
        pass_tokens = 0;
        decode_work_ready = false;
    }
    size_t expert_bytes(ggml_type up, ggml_type gate, ggml_type down) const {
        const size_t gate_bytes = gate == GGML_TYPE_COUNT ? 0 : ggml_row_size(gate, latent) * hidden;
        return ggml_row_size(up, latent) * hidden + gate_bytes + ggml_row_size(down, hidden) * latent;
    }
    size_t expert_bias_bytes() const { return (size_t(2) * size_t(hidden) + size_t(latent)) * sizeof(float); }
    size_t row_bytes() const { return (size_t(2) * latent + size_t(4) * hidden) * sizeof(float) + sizeof(int32_t); }
    size_t prefill_slot_rows(int rows) const {
        const size_t r = size_t(std::max(1, rows));
        return std::max(r, std::min(r * 2, prefill_row_cap_max));
    }
    size_t min_prefill_slot_bytes(int rows) const {
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t bytes = size_t(std::max(1, rows)) * row_bytes() + largest_expert + expert_bias_bytes() +
            tensors_per_expert * pad;
        return align_up(bytes, work_alignment);
    }
    size_t prefill_slot_bytes(int rows, size_t copy_experts) const {
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t experts_cap = std::max(max_prefill_experts, copy_experts);
        const size_t bytes = prefill_slot_rows(rows) * row_bytes() + copy_experts * largest_expert +
            experts_cap * (expert_bias_bytes() + tensors_per_expert * pad);
        return align_up(bytes, work_alignment);
    }
    size_t pass_shared_bytes(int rows) const {
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t bytes = (size_t(std::max(1, rows)) + 1) * size_t(latent) * sizeof(float) + 4 * pad;
        return align_up(bytes, work_alignment);
    }
    double decode_prior_expert_us() const {
        // Conservative unified-memory read prior (Metal ~200 GB/s = 5 us/MB; Vulkan UMA iGPU ~83 GB/s = 12 us/MB);
        // do not reuse prefill's last_fixed_us because short tail prefill passes have no call_us intercept and
        // absorb command-buffer overhead into last_fixed_us.
        const double us_per_mb = import_no_res != nullptr ? 5.0 : 12.0;
        return std::max(10.0, double(largest_expert) / 1e6 * us_per_mb);
    }
    size_t decode_work_needed(int rows, size_t max_experts, size_t copy_experts) const {
        const size_t rows_cap = size_t(std::max(64, rows));
        const size_t experts_cap = std::max<size_t>(32, max_experts);
        const size_t padding = experts_cap * (expert_bias_bytes() + tensors_per_expert * std::max<size_t>(tensor_alignment, 64));
        const size_t bytes = rows_cap * row_bytes() + copy_experts * largest_expert + padding;
        return align_up(bytes, work_alignment);
    }
    void ensure_decode_work(int rows, size_t max_experts) {
        decode_work_ready = false;
        if (!decode_host_enabled || !format_known || !usable || !largest_expert || rows <= 0) { return; }
        // Persistent zero-residency backends (Metal) almost never copy weights into work_slots[0], so 2 experts
        // of copy headroom suffices. Non-persistent UMA backends (Vulkan) may copy several unimported RAM experts
        // in one decode batch; size work_slots[0] to pack up to 8 experts (capped at ~96 MiB of weight copies)
        // so a whole layer's GPU batch launches in a single graph, falling back to 2 experts if memory is tight.
        const size_t target_copy = import_no_res != nullptr
            ? size_t(2)
            : std::min<size_t>(std::max<size_t>(2, max_experts),
                  std::min<size_t>(8, std::max<size_t>(2, (size_t(96) << 20) / std::max<size_t>(1, largest_expert))));
        const size_t target_bytes = decode_work_needed(rows, max_experts, target_copy);
        const size_t min_bytes = decode_work_needed(rows, max_experts, 2);
        try {
            try {
                work_slots[0].alloc(device, import_no_res, host, target_bytes);
            } catch (const std::exception &) {
                if (min_bytes < target_bytes) {
                    work_slots[0].alloc(device, import_no_res, host, min_bytes);
                } else {
                    throw;
                }
            }
            decode_work_ready = true;
        } catch (const std::exception & e) {
            GGML_LOG_INFO("[graph_lane] decode stays on the CPU: %s\n", e.what());
        }
    }
    // Before a pass's reads, the one point where the host budget can make room: no layer holds a lease. Sized for every
    // format the device runs (the layer about to be prepared may be any of them). The lane is optional, so a refusal
    // leaves this pass to the CPU and fails nothing; if the host budget or device working set can afford only one slot,
    // prefill degrades cleanly to single-buffered execution rather than falling back to the CPU.
    void reserve_pass(int tokens, bool shrink = false) {
        drain();
        if (!format_known || !largest_expert || tokens <= 0) {
            if (shrink) { release_work(); }
            else { pass_ready = false; }
            return;
        }
        // Zero-residency in-place backends (Metal) almost never copy weights into working slots, so 2 experts of
        // fallback copy headroom suffices; backends that copy unaligned weights size copy space to pack 4-8 experts.
        const size_t copy_cap = import_no_res != nullptr
            ? size_t(2)
            : (tokens <= 256 ? batch_experts : std::max<size_t>(4, batch_experts / 2));
        const size_t target_slot = prefill_slot_bytes(tokens, copy_cap);
        const size_t min_slot = min_prefill_slot_bytes(tokens);
        const size_t shared_needed = pass_shared_bytes(tokens);

        // Already reserved for at least `tokens` (for example, by elastic_reserve_pass during graph reservation, or by
        // an earlier larger ubatch in the same prompt): keep the working memory in place without re-allocating after
        // the main compute graph has already taken its share of the device working set.
        if (!shrink && pass_ready && pass_tokens >= tokens && work_slots[0].buffer && work_slots[0].bytes >= min_slot) {
            return;
        }

        // During graph reservation / prefill_refit, a smaller trial must give back oversized working slots so the
        // device working-set and host-budget checks see only the memory this trial actually needs.
        if (shrink) {
            if (work_slots[0].bytes > target_slot) {
                work_slots[0].release(host);
                work_slots[1].release(host);
                pass_shared.release(host);
            } else {
                if (work_slots[1].bytes > target_slot) { work_slots[1].release(host); }
                if (pass_shared.bytes > shared_needed) { pass_shared.release(host); }
            }
        }

        pass_ready = false;
        pass_tokens = 0;
        try {
            if (work_slots[0].bytes < target_slot) {
                // Free optional secondary buffers first so slot 0 gets first claim on the host budget and working set.
                work_slots[1].release(host);
                pass_shared.release(host);
                try {
                    work_slots[0].alloc(device, import_no_res, host, target_slot, ssd::host::requester::pass);
                } catch (const std::exception &) {
                    if (min_slot < target_slot) {
                        work_slots[0].alloc(device, import_no_res, host, min_slot, ssd::host::requester::pass);
                    } else {
                        throw;
                    }
                }
            }
            pass_ready = true;
            pass_tokens = tokens;
        } catch (const std::exception & e) {
            GGML_LOG_INFO("[graph_lane] this pass stays on the CPU: %s\n", e.what());
            return;
        }
        // Optional shared input/post-norm buffer for GPU-side get_rows and post_norm.
        if (any_can_get_rows || any_can_post_norm) {
            try {
                pass_shared.alloc(device, import_no_res, host, shared_needed, ssd::host::requester::pass);
            } catch (const std::exception &) {
                pass_shared.release(host);
            }
        }
        // Optional second ping-pong slot for overlapping GPU compute of batch k with CPU prep/add of batch k+1/k-1.
        if (work_slots[0].bytes >= target_slot) {
            try {
                work_slots[1].alloc(device, import_no_res, host, target_slot, ssd::host::requester::pass);
            } catch (const std::exception &) {
                work_slots[1].release(host);
            }
        }
    }
    char * host_of(const ggml_tensor * tensor) const {
        return work_slots[0].host_of(tensor);
    }
    // The declared layout: its formats, each with the device's answer, and which layer has which.
    void declare(const ssd_expert_layout & layout) {
        if (format_known) { throw std::runtime_error("the GPU lane's expert layout is declared twice"); }
        latent = layout.latent; hidden = layout.hidden;
        experts_per_layer = layout.experts;
        for (int k = 0; k < layout.n_formats; ++k) {
            const auto & f = layout.formats[k].role;
            const auto & gate = f[SSD_EXPERT_GATE];
            learn(ggml_type(f[SSD_EXPERT_UP].type), gate.bytes ? ggml_type(gate.type) : GGML_TYPE_COUNT,
                ggml_type(f[SSD_EXPERT_DOWN].type));
        }
        for (int i = 0; i < layout.n_layers; ++i) {
            const int32_t id = layout.layers[i].id;
            if (id < 0 || id >= SSD_VRAM_MAX_LAYERS) { throw std::runtime_error("invalid GPU lane expert layer"); }
            if (size_t(id) >= layer_format.size()) { layer_format.resize(size_t(id) + 1, -1); }
            layer_format[size_t(id)] = layout.layers[i].format;
        }
        format_known = true;
    }
    // The prepared layer's format: whether the device runs it.
    void select(int32_t layer) {
        const int k = layer >= 0 && size_t(layer) < layer_format.size() ? layer_format[size_t(layer)] : -1;
        if (k < 0) { throw std::runtime_error("the GPU lane has no expert format for layer " + std::to_string(layer)); }
        const known_format & now = formats[size_t(k)];
        up_type = now.up; gate_type = now.gate; down_type = now.down; usable = now.usable;
        current_can_get_rows = now.can_get_rows;
        current_can_post_norm = now.can_post_norm;
        current_format = k;
    }
    void prepare(const ssd_vram_request * requests, int count) {
        request_experts.clear();
        if (!count) { return; }
        select(requests[0].layer);
        if (!usable) { return; }
        const bool ungated = gate_type == GGML_TYPE_COUNT;
        request_experts.reserve(size_t(count));
        for (int i = 0; i < count; ++i) {
            if (ungated && (requests[i].layer != requests[0].layer || requests[i].expert < 0 ||
                    requests[i].expert >= experts_per_layer)) {
                throw std::runtime_error("the GPU lane received an invalid ungated expert request");
            }
            request_experts.push_back(requests[i].expert);
        }
    }
    // Whether the device can run a format at all, from its own answer about the chain's operations: the layout's
    // formats in their order.
    void learn(ggml_type up_type_, ggml_type gate_type_, ggml_type down_type_) {
        known_format known = { up_type_, gate_type_, down_type_, false, false, false };
        const auto whole = [&](ggml_type type, int columns) {
            return int(type) >= 0 && int(type) < int(GGML_TYPE_COUNT) && ggml_blck_size(type) > 0 && columns % ggml_blck_size(type) == 0;
        };
        const bool gated = gate_type_ != GGML_TYPE_COUNT;
        ggml_init_params params{ggml_tensor_overhead() * tensors_per_expert, nullptr, true};
        ggml_context * ctx = whole(up_type_, latent) && (!gated || whole(gate_type_, latent)) && whole(down_type_, hidden) ?
            ggml_init(params) : nullptr;
        if (ctx) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 2);
            ggml_tensor * up = ggml_new_tensor_2d(ctx, up_type_, latent, hidden);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, down_type_, hidden, latent);
            ggml_tensor * u = ggml_mul_mat(ctx, up, x);
            const auto supports = [&](std::initializer_list<ggml_tensor *> ops) {
                return std::all_of(ops.begin(), ops.end(), [&](auto * op) { return ggml_backend_dev_supports_op(device, op); });
            };
            ggml_tensor * d = nullptr;
            if (gated) {
                ggml_tensor * gate = ggml_new_tensor_2d(ctx, gate_type_, latent, hidden);
                ggml_tensor * g = ggml_mul_mat(ctx, gate, x);
                d = ggml_mul_mat(ctx, down, u);
                // The products and the operations used by the gated activations in activate().
                known.usable = supports({ u, g, d, ggml_mul(ctx, u, u), ggml_silu(ctx, u),
                    ggml_clamp(ctx, u, -1.0f, 1.0f), ggml_scale(ctx, u, 2.0f), ggml_tanh(ctx, u), ggml_sigmoid(ctx, u) });
            } else {
                ggml_tensor * relu = ggml_relu_inplace(ctx, u);
                ggml_tensor * squared = ggml_sqr_inplace(ctx, relu);
                d = ggml_mul_mat(ctx, down, squared);
                known.usable = supports({ u, relu, squared, d });
            }
            if (known.usable) {
                ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
                ggml_tensor * gr = ggml_get_rows(ctx, x, idx);
                known.can_get_rows = ggml_backend_dev_supports_op(device, gr);
                if (gated) {
                    ggml_tensor * nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, latent);
                    ggml_tensor * pm = ggml_mul_inplace(ctx, d, nw);
                    ggml_tensor * pn = ggml_rms_norm_inplace(ctx, pm, 1e-5f);
                    known.can_post_norm = ggml_backend_dev_supports_op(device, pm) &&
                        ggml_backend_dev_supports_op(device, pn);
                }
            }
            ggml_free(ctx);
        }
        formats.push_back(known);
        if (known.usable) {
            largest_expert = std::max(largest_expert, expert_bytes(up_type_, gate_type_, down_type_));
            any_can_get_rows = any_can_get_rows || known.can_get_rows;
            any_can_post_norm = any_can_post_norm || known.can_post_norm;
        }
    }
    // The fused operation where the device has it, else the same math from plain operations.
    ggml_tensor * activate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, const ssd_vram_activation & act) const {
        switch (act.kind) {
            case SSD_VRAM_ACTIVATION_RELU_SQR:
                if (act.swiglu_limit > 0.0f) {
                    // the soft clamp L*tanh(u/L)
                    up = ggml_scale_inplace(ctx, up, 1.0f / act.swiglu_limit);
                    up = ggml_tanh_inplace(ctx, up);
                    up = ggml_scale_inplace(ctx, up, act.swiglu_limit);
                }
                return ggml_sqr_inplace(ctx, ggml_relu_inplace(ctx, up));
            case SSD_VRAM_ACTIVATION_SWIGLU: {
                ggml_tensor * fused = ggml_swiglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(device, fused) ? fused : ggml_mul(ctx, ggml_silu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_GEGLU: {
                ggml_tensor * fused = ggml_geglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(device, fused) ? fused : ggml_mul(ctx, ggml_gelu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_REGLU: {
                ggml_tensor * fused = ggml_reglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(device, fused) ? fused : ggml_mul(ctx, ggml_relu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_CLAMP: {
                const float limit = act.swiglu_limit;
                ggml_tensor * fused = ggml_swiglu_clamp(ctx, gate, up, limit);
                if (ggml_backend_dev_supports_op(device, fused)) { return fused; }
                ggml_tensor * bounded = ggml_clamp(ctx, gate, -std::numeric_limits<float>::max(), limit);
                return ggml_mul(ctx, ggml_silu(ctx, bounded), ggml_clamp(ctx, up, -limit, limit));
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_POST_CLAMP: {
                const float limit = act.swiglu_limit;
                ggml_tensor * gate_act = ggml_clamp(ctx, ggml_silu(ctx, gate), -std::numeric_limits<float>::max(), limit);
                return ggml_mul(ctx, gate_act, ggml_clamp(ctx, up, -limit, limit));
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_OAI_MOE: {
                constexpr float alpha = 1.702f;
                const float limit = act.swiglu_limit;
                if (!std::isfinite(limit) || limit <= 1e-6f) {
                    throw std::runtime_error("the GPU lane received an invalid SwiGLU-OAI clamp");
                }
                ggml_tensor * fused = ggml_swiglu_oai(ctx, gate, up, alpha, limit);
                if (ggml_backend_dev_supports_op(device, fused)) { return fused; }
                ggml_tensor * bounded = ggml_clamp(ctx, gate, -std::numeric_limits<float>::max(), limit);
                ggml_tensor * sig = ggml_sigmoid_inplace(ctx, ggml_scale(ctx, bounded, alpha));
                ggml_tensor * gate_act = ggml_mul_inplace(ctx, sig, bounded);
                ggml_tensor * up_act = ggml_scale_bias_inplace(ctx, ggml_clamp(ctx, up, -limit, limit), 1.0f, 1.0f);
                return ggml_mul_inplace(ctx, gate_act, up_act);
            }
            case SSD_VRAM_ACTIVATION_SITU: {
                const float beta = act.situ_beta, linear = act.situ_linear_beta;
                // row_bytes() allows four hidden rows: up, gate, its bounded copy and its sigmoid.
                ggml_tensor * bounded = ggml_scale(ctx, gate, 1.0f / beta);
                bounded = ggml_tanh_inplace(ctx, bounded);
                bounded = ggml_scale_inplace(ctx, bounded, beta);
                bounded = ggml_mul_inplace(ctx, bounded, ggml_sigmoid(ctx, gate));
                if (linear > 0.0f) {
                    up = ggml_scale_inplace(ctx, up, 1.0f / linear);
                    up = ggml_tanh_inplace(ctx, up);
                    up = ggml_scale_inplace(ctx, up, linear);
                }
                return ggml_mul_inplace(ctx, bounded, up);
            }
            default:
                throw std::runtime_error("the GPU lane has no such activation");
        }
    }
    // Minimum byte alignment required by the backend for an in-place weight matrix (src0 of MUL_MAT) of `type`.
    size_t weight_alignment(ggml_type type) const {
        if (weight_align) {
            const size_t align = weight_align(device, type);
            if (align > 0) { return align; }
        }
        return tensor_alignment;
    }
    // The range the device can read these bytes in, at an offset it allows (a copy of it); false: they need a copy.
    // The ranges are sorted by base and do not overlap: the read ring's buffers and the RAM cache's slots.
    // Caller must hold imports_mutex.
    bool readable_locked(const void * data, size_t bytes, size_t align, imported_range & out) const {
        const char * pointer = static_cast<const char *>(data);
        auto after = std::upper_bound(imports.begin(), imports.end(), pointer,
            [](const char * p, const imported_range & r) { return p < r.base; });
        if (after == imports.begin()) { return false; }
        const imported_range & range = *(after - 1);
        if (pointer + bytes > range.base + range.bytes || size_t(pointer - range.base) % align) {
            return false;
        }
        out = range;
        return true;
    }
    bool readable(const void * data, size_t bytes, ggml_type type, imported_range & out) {
        const size_t align = weight_alignment(type);
        std::lock_guard<std::mutex> lock(imports_mutex);
        return readable_locked(data, bytes, align, out);
    }
    // Bind a weight matrix in place using a pre-resolved import range, or copy into working memory.
    void place_weights_resolved(ggml_tensor * tensor, const void * data, bool in_place,
            const imported_range & range, ggml_tallocr & scratch, const work_slot & slot) {
        if (in_place) {
            const size_t offset = size_t(static_cast<const char *>(data) - range.base);
            if (ggml_backend_tensor_alloc(range.buffer, tensor,
                    static_cast<char *>(ggml_backend_buffer_get_base(range.buffer)) + offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane cannot place a weight matrix in host memory");
            }
            return;
        }
        const size_t bytes = ggml_nbytes(tensor);
        if (ggml_tallocr_alloc(&scratch, tensor) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the GPU lane's working memory is too small");
        }
        std::memcpy(slot.host_of(tensor), data, bytes);
        copied_bytes += bytes;
    }
    // A weight matrix where it is, when the device can read it there; else a copy in working memory.
    void place_weights(ggml_tensor * tensor, const void * data, ggml_tallocr & scratch, const work_slot & slot) {
        imported_range range = {};
        const bool in_place = readable(data, ggml_nbytes(tensor), tensor->type, range);
        place_weights_resolved(tensor, data, in_place, range, scratch, slot);
    }
    struct prefill_batch {
        std::vector<size_t> indices;
        uint64_t rows = 0;
        int slot_idx = 0;
        bool has_ssd = false;
        bool ready = false;
        bool used_get_rows = false;
        bool used_post_norm = false;
        ggml_context * ctx = nullptr;
        ggml_cgraph * graph = nullptr;
        std::vector<ggml_tensor *> outputs;
        double submit_time = 0.0;
        double prep_us = 0.0;
        double overlapped_cpu_us = 0.0;
    };
    void release_prefill_credits(const std::vector<size_t> & indices) const {
        for (size_t idx : indices) {
            const lane_expert & done = experts[idx];
            if (done.stage) { done.stage(done.stage_context, done.request, 1); }
        }
    }
    void free_prefill_ctx(prefill_batch & b) const {
        if (b.ctx) { ggml_free(b.ctx); b.ctx = nullptr; }
        b.graph = nullptr;
        b.outputs.clear();
        b.ready = false;
    }
    size_t expert_copy_bytes(const lane_expert & expert, const size_t role_nbytes[3]) {
        const ggml_type role_types[3] = { up_type, gate_type, down_type };
        size_t copy = 0;
        for (int role = 0; role < 3; ++role) {
            imported_range tmp = {};
            if (!readable(expert.role[role], role_nbytes[role], role_types[role], tmp)) { copy += role_nbytes[role]; }
        }
        return copy;
    }
    void build_prefill_batch(prefill_batch & out, bool use_gpu_gather, bool use_gpu_post_norm, size_t norm_offset) {
        const auto start = now_us();
        const work_slot & slot = work_slots[out.slot_idx];
        const size_t count = out.indices.size();
        const size_t nodes = count * tensors_per_expert + 4;
        ggml_init_params params{ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("the GPU lane cannot build a graph"); }
        struct context_guard { ggml_context * c; ~context_guard() { if (c) { ggml_free(c); } } } guard{ctx};
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tallocr scratch = ggml_tallocr_new(slot.buffer);

        ggml_tensor * layer_input = nullptr;
        if (use_gpu_gather) {
            layer_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, ntokens);
            if (ggml_backend_tensor_alloc(pass_shared.buffer, layer_input, pass_shared.base) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane cannot bind its shared input buffer");
            }
        }
        ggml_tensor * layer_norm = nullptr;
        if (use_gpu_post_norm) {
            layer_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, latent);
            if (ggml_backend_tensor_alloc(pass_shared.buffer, layer_norm, pass_shared.base + norm_offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane cannot bind its shared post-norm buffer");
            }
        }

        std::vector<ggml_tensor *> idxs(count, nullptr), inputs(count, nullptr), ups(count), gates(count),
            acts(count), mm_downs(count), downs(count), post_muls(count, nullptr), outputs(count);
        auto place_bias = [&](const float * data, int dim) -> ggml_tensor * {
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
            if (ggml_tallocr_alloc(&scratch, b) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's working memory is too small");
            }
            std::memcpy(slot.host_of(b), data, size_t(dim) * sizeof(float));
            return b;
        };
        uint64_t rows = 0;
        const bool ungated = activation.kind == SSD_VRAM_ACTIVATION_RELU_SQR;
        const bool weight_before = activation.weight_before_ffn != 0;
        bool has_down_post = false;
        for (size_t i = 0; i < count; ++i) {
            const lane_expert & expert = experts[out.indices[i]];
            const size_t nrows = expert.rows.size();
            rows += nrows;
            ggml_tensor * up = ggml_new_tensor_2d(ctx, up_type, latent, hidden);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, down_type, hidden, latent);
            place_weights(up, expert.role[0], scratch, slot);
            place_weights(down, expert.role[2], scratch, slot);
            if (use_gpu_gather) {
                const bool all_tokens = nrows == size_t(ntokens) && (!weight_before || (nrows > 0 &&
                    expert.rows.front() == 0 && expert.rows.back() == ntokens - 1 &&
                    std::adjacent_find(expert.rows.begin(), expert.rows.end()) == expert.rows.end()));
                if (all_tokens) {
                    inputs[i] = layer_input;
                } else {
                    idxs[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(nrows));
                    if (ggml_tallocr_alloc(&scratch, idxs[i]) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("the GPU lane's working memory is too small");
                    }
                    inputs[i] = ggml_get_rows(ctx, layer_input, idxs[i]);
                }
            } else {
                inputs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, int64_t(nrows));
                if (ggml_tallocr_alloc(&scratch, inputs[i]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("the GPU lane's working memory is too small");
                }
            }
            ggml_tensor * pre_w = nullptr;
            if (weight_before) {
                pre_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, int64_t(nrows));
                if (ggml_tallocr_alloc(&scratch, pre_w) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("the GPU lane's working memory is too small");
                }
                std::memcpy(slot.host_of(pre_w), expert.weights.data(), nrows * sizeof(float));
            }
            ups[i] = ggml_mul_mat(ctx, up, inputs[i]);
            ggml_tensor * u_act = pre_w ? ggml_mul_inplace(ctx, ups[i], pre_w) :
                (expert.up_bias.empty() ? ups[i] :
                ggml_add_inplace(ctx, ups[i], place_bias(expert.up_bias.data(), hidden)));
            if (expert.has_up_scale) {
                u_act = ggml_scale_inplace(ctx, u_act, expert.up_scale);
            }
            ggml_tensor * g_act = nullptr;
            if (!ungated) {
                ggml_tensor * gate = ggml_new_tensor_2d(ctx, gate_type, latent, hidden);
                place_weights(gate, expert.role[1], scratch, slot);
                gates[i] = ggml_mul_mat(ctx, gate, inputs[i]);
                g_act = pre_w ? ggml_mul_inplace(ctx, gates[i], pre_w) :
                    (expert.gate_bias.empty() ? gates[i] :
                    ggml_add_inplace(ctx, gates[i], place_bias(expert.gate_bias.data(), hidden)));
                if (expert.has_gate_scale) {
                    g_act = ggml_scale_inplace(ctx, g_act, expert.gate_scale);
                }
            }
            acts[i] = activate(ctx, g_act, u_act, activation);
            mm_downs[i] = ggml_mul_mat(ctx, down, acts[i]);
            ggml_tensor * d = mm_downs[i];
            if (!expert.down_bias.empty()) {
                d = ggml_add_inplace(ctx, d, place_bias(expert.down_bias.data(), latent));
            }
            if (expert.has_down_scale) {
                d = ggml_scale_inplace(ctx, d, expert.down_scale);
            }
            downs[i] = d;
            if (d != mm_downs[i]) {
                has_down_post = true;
            }
            if (use_gpu_post_norm) {
                post_muls[i] = ggml_mul_inplace(ctx, downs[i], layer_norm);
                outputs[i] = ggml_rms_norm_inplace(ctx, post_muls[i], post_norm_eps);
            } else {
                outputs[i] = downs[i];
            }
        }
        // Breadth-first expansion: all gathers, then up/gate matmuls, then activations, then down matmuls, then post-norm.
        // Grouping independent stages minimizes GPU synchronization barriers across experts.
        if (use_gpu_gather) {
            for (size_t i = 0; i < count; ++i) {
                if (idxs[i]) { ggml_build_forward_expand(graph, inputs[i]); }
            }
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, ups[i]);
            if (gates[i]) { ggml_build_forward_expand(graph, gates[i]); }
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, acts[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, mm_downs[i]);
        }
        if (has_down_post) {
            for (size_t i = 0; i < count; ++i) {
                if (downs[i] != mm_downs[i]) { ggml_build_forward_expand(graph, downs[i]); }
            }
        }
        if (use_gpu_post_norm) {
            for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, post_muls[i]); }
            for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, outputs[i]); }
        }
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            // In-place activation and post-norm nodes share the storage of their input.
            const ggml_status placed = node->view_src ? ggml_backend_view_init(node) : ggml_tallocr_alloc(&scratch, node);
            if (placed != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's working memory is too small"); }
        }
        if (use_gpu_gather) {
            for (size_t i = 0; i < count; ++i) {
                if (!idxs[i]) { continue; }
                const auto & r = experts[out.indices[i]].rows;
                std::memcpy(slot.host_of(idxs[i]), r.data(), r.size() * sizeof(int32_t));
            }
        } else {
            const size_t row_size = size_t(latent) * sizeof(float);
            for (size_t i = 0; i < count; ++i) {
                char * to = slot.host_of(inputs[i]);
                for (int32_t token : experts[out.indices[i]].rows) {
                    std::memcpy(to, input + size_t(token) * input_stride, row_size);
                    to += row_size;
                }
            }
        }
        out.rows = rows;
        out.ctx = ctx;
        out.graph = graph;
        out.outputs = std::move(outputs);
        out.used_get_rows = use_gpu_gather;
        out.used_post_norm = use_gpu_post_norm;
        out.prep_us = elapsed_us(start);
        out.ready = true;
        guard.c = nullptr;
    }
    void apply_cpu_post_norm(float * SSD_LANE_RESTRICT from) const {
        const int n = latent;
        double sum = 0.0;
        const float * SSD_LANE_RESTRICT nw = post_norm.data();
        for (int c = 0; c < n; ++c) {
            from[c] *= nw[c];
            sum += double(from[c]) * double(from[c]);
        }
        const float scale = 1.0f / std::sqrt(float(sum / n) + post_norm_eps);
        for (int c = 0; c < n; ++c) { from[c] *= scale; }
    }
    void accumulate_row(float * SSD_LANE_RESTRICT from, int32_t token, float weight, bool do_cpu_post_norm) {
        const int n = latent;
        if (do_cpu_post_norm && !post_norm.empty()) { apply_cpu_post_norm(from); }
        float * SSD_LANE_RESTRICT to = accumulator.data() + size_t(token) * size_t(n);
        if (!touched[size_t(token)]) {
            touched[size_t(token)] = 1;
            scale_row(to, from, n, weight);
        } else {
            fmadd_row(to, from, n, weight);
        }
    }
    // Accumulates k > 0 expert contributions for one token in exact ascending order, fusing up to
    // 4 experts per pass in registers so accumulator[token] is loaded and stored once per 4 experts.
    void accumulate_token_fused(int32_t token, float * const * srcs, const float * ws, int k, bool do_cpu_post_norm) {
        if (do_cpu_post_norm && !post_norm.empty()) {
            for (int j = 0; j < k; ++j) { apply_cpu_post_norm(srcs[j]); }
        }
        const int n = latent;
        float * SSD_LANE_RESTRICT to = accumulator.data() + size_t(token) * size_t(n);
        bool init = !touched[size_t(token)];
        if (init) { touched[size_t(token)] = 1; }
        int j = 0;
        while (j + 4 <= k) {
            if (init) {
                fmadd_row_4<true>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], srcs[j + 2], ws[j + 2], srcs[j + 3], ws[j + 3], n);
                init = false;
            } else {
                fmadd_row_4<false>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], srcs[j + 2], ws[j + 2], srcs[j + 3], ws[j + 3], n);
            }
            j += 4;
        }
        const int rem = k - j;
        if (rem == 3) {
            if (init) { fmadd_row_3<true>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], srcs[j + 2], ws[j + 2], n); }
            else      { fmadd_row_3<false>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], srcs[j + 2], ws[j + 2], n); }
        } else if (rem == 2) {
            if (init) { fmadd_row_2<true>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], n); }
            else      { fmadd_row_2<false>(to, srcs[j], ws[j], srcs[j + 1], ws[j + 1], n); }
        } else if (rem == 1) {
            if (init) { scale_row(to, srcs[j], n, ws[j]); }
            else      { fmadd_row(to, srcs[j], n, ws[j]); }
        }
    }
    void accumulate_batch(const prefill_batch & b, bool do_cpu_post_norm, bool overlapped) {
        const work_slot & slot = work_slots[b.slot_idx];
        const size_t count = b.indices.size();
        if (count == 0) { return; }
        const bool weight_before = activation.weight_before_ffn != 0;
        if (activation.kind == SSD_VRAM_ACTIVATION_RELU_SQR) {
            for (size_t i = 0; i < count; ++i) {
                const lane_expert & expert = experts[b.indices[i]];
                float * from = reinterpret_cast<float *>(slot.host_of(b.outputs[i]));
                size_t extra = 0;
                for (size_t row = 0; row < expert.rows.size(); ++row, from += latent) {
                    if (!expert.norm.empty()) {
                        double sum = 0;
                        for (int c = 0; c < latent; ++c) { sum += double(from[c] * from[c]); }
                        const float scale = 1.0f / std::sqrt(float(sum / latent) + post_norm_eps);
                        for (int c = 0; c < latent; ++c) { from[c] = (from[c] * scale) * expert.norm[size_t(c)]; }
                    }
                    const size_t token = size_t(expert.rows[row]);
                    float * to = accumulator.data() + token * size_t(latent);
                    const float weight = weight_before ? 1.0f : expert.weights[row];
                    bool first = touched[token] == 0;
                    touched[token] = 1;
                    const auto add = [&](float route_weight) {
                        for (int c = 0; c < latent; ++c) {
                            volatile float contribution = from[c] * route_weight;
                            to[c] = first ? contribution : to[c] + contribution;
                        }
                        first = false;
                    };
                    add(weight);
                    while (extra < expert.extra_weights.size() && expert.extra_weights[extra].first == row) {
                        add(expert.extra_weights[extra++].second);
                    }
                }
            }
            return;
        }
        float * bases[max_prefill_experts] = {};
        int min_tok = ntokens, max_tok = -1;
        bool has_dup_rows = false;
        for (size_t i = 0; i < count; ++i) {
            bases[i] = reinterpret_cast<float *>(slot.host_of(b.outputs[i]));
            const auto & r = experts[b.indices[i]].rows;
            if (!r.empty()) {
                min_tok = std::min(min_tok, int(r.front()));
                max_tok = std::max(max_tok, int(r.back()));
                if (weight_before && !has_dup_rows && std::adjacent_find(r.begin(), r.end()) != r.end()) {
                    has_dup_rows = true;
                }
            }
        }
        if (max_tok < min_tok) { return; }
        if (has_dup_rows) {
            for (size_t i = 0; i < count; ++i) {
                const lane_expert & expert = experts[b.indices[i]];
                float * from = bases[i];
                for (size_t row = 0; row < expert.rows.size(); ++row, from += latent) {
                    accumulate_row(from, expert.rows[row], 1.0f, false);
                }
            }
            return;
        }

        const int first_chunk = min_tok / accum_token_chunk;
        const int last_chunk = max_tok / accum_token_chunk;
        const int n_chunks = last_chunk - first_chunk + 1;
        const size_t total_floats = size_t(b.rows) * size_t(latent);
        const size_t min_floats = overlapped ? parallel_ovl_min_floats : parallel_min_floats;

        if (pool.max_threads() <= 1 || n_chunks < 2 || total_floats < min_floats) {
            if (count == 1) {
                const lane_expert & expert = experts[b.indices[0]];
                float * from = bases[0];
                for (size_t row = 0; row < expert.rows.size(); ++row, from += latent) {
                    accumulate_row(from, expert.rows[row], weight_before ? 1.0f : expert.weights[row], do_cpu_post_norm);
                }
                return;
            }
            size_t cursor[max_prefill_experts] = {};
            uint8_t hit_cnt[accum_token_chunk] = {};
            float * hit_src[accum_token_chunk][max_prefill_experts];
            float hit_w[accum_token_chunk][max_prefill_experts];
            for (int chunk = first_chunk; chunk <= last_chunk; ++chunk) {
                const int c_lo = chunk * accum_token_chunk;
                const int c_hi = std::min(ntokens, c_lo + accum_token_chunk);
                int dt_lo = accum_token_chunk, dt_hi = -1;
                for (size_t i = 0; i < count; ++i) {
                    const lane_expert & expert = experts[b.indices[i]];
                    size_t & row = cursor[i];
                    const size_t n = expert.rows.size();
                    while (row < n && expert.rows[row] < c_hi) {
                        const int dt = expert.rows[row] - c_lo;
                        const uint8_t k = hit_cnt[dt];
                        if (dt < dt_lo) { dt_lo = dt; }
                        if (dt > dt_hi) { dt_hi = dt; }
                        hit_src[dt][k] = bases[i] + row * size_t(latent);
                        hit_w[dt][k] = weight_before ? 1.0f : expert.weights[row];
                        hit_cnt[dt] = uint8_t(k + 1);
                        ++row;
                    }
                }
                for (int dt = dt_lo; dt <= dt_hi; ++dt) {
                    const int k = int(hit_cnt[dt]);
                    if (k == 0) { continue; }
                    hit_cnt[dt] = 0;
                    accumulate_token_fused(c_lo + dt, hit_src[dt], hit_w[dt], k, do_cpu_post_norm);
                }
            }
            return;
        }

        // Parallelize across disjoint 128-token chunks: different chunks write to completely disjoint
        // ranges of accumulator and touched[], preserving exact per-token expert summation order (0..count-1).
        std::atomic<int> next_chunk{first_chunk};
        pool.run([&](int, int) {
            uint8_t hit_cnt[accum_token_chunk] = {};
            float * hit_src[accum_token_chunk][max_prefill_experts];
            float hit_w[accum_token_chunk][max_prefill_experts];
            for (;;) {
                const int chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (chunk > last_chunk) { break; }
                const int c_lo = chunk * accum_token_chunk;
                const int c_hi = std::min(ntokens, c_lo + accum_token_chunk);
                if (count == 1) {
                    const lane_expert & expert = experts[b.indices[0]];
                    const auto & rows = expert.rows;
                    if (rows.empty() || rows.back() < c_lo || rows.front() >= c_hi) { continue; }
                    size_t row = size_t(std::lower_bound(rows.begin(), rows.end(), c_lo) - rows.begin());
                    const size_t n = rows.size();
                    while (row < n && rows[row] < c_hi) {
                        accumulate_row(bases[0] + row * size_t(latent), rows[row], weight_before ? 1.0f : expert.weights[row], do_cpu_post_norm);
                        ++row;
                    }
                    continue;
                }
                int dt_lo = accum_token_chunk, dt_hi = -1;
                for (size_t i = 0; i < count; ++i) {
                    const lane_expert & expert = experts[b.indices[i]];
                    const auto & rows = expert.rows;
                    if (rows.empty() || rows.back() < c_lo || rows.front() >= c_hi) { continue; }
                    size_t row = size_t(std::lower_bound(rows.begin(), rows.end(), c_lo) - rows.begin());
                    const size_t n = rows.size();
                    while (row < n && rows[row] < c_hi) {
                        const int dt = rows[row] - c_lo;
                        const uint8_t k = hit_cnt[dt];
                        if (dt < dt_lo) { dt_lo = dt; }
                        if (dt > dt_hi) { dt_hi = dt; }
                        hit_src[dt][k] = bases[i] + row * size_t(latent);
                        hit_w[dt][k] = weight_before ? 1.0f : expert.weights[row];
                        hit_cnt[dt] = uint8_t(k + 1);
                        ++row;
                    }
                }
                for (int dt = dt_lo; dt <= dt_hi; ++dt) {
                    const int k = int(hit_cnt[dt]);
                    if (k == 0) { continue; }
                    hit_cnt[dt] = 0;
                    accumulate_token_fused(c_lo + dt, hit_src[dt], hit_w[dt], k, do_cpu_post_norm);
                }
            }
        });
    }
    // Group large matmul row counts into shader-dispatch buckets so varied token counts across long-context
    // experts (e.g. 237 vs 238 rows) do not repeatedly trigger cold-shape calibration skips while preserving
    // exact small-row (mul_mat_vec, <= 16) pipeline compilation filtering.
    static size_t prefill_shape_bucket(size_t rows) {
        if (rows <= 16) { return rows; }
        if (rows <= 32) { return 32; }
        if (rows <= 64) { return 64; }
        if (rows <= 128) { return 128; }
        return 256;
    }
    void record_prefill_batch_stats(const prefill_batch & b, double compute_us, double sync_wait_us,
            bool clean_gpu_sample, double & cold_compute_us) {
        // Pipeline compilation belongs to request time, not the steady per-route fit. The cached format's
        // dimensions, activation and row-dispatch bucket each omit their first successful graph only.
        auto & known = formats[size_t(current_format)];
        const size_t count = b.indices.size();
        size_t new_shapes = 0;
        for (size_t i = 0; i < count; ++i) {
            // The graph succeeded; failed reads/graphs never mark a shape warm.
            new_shapes += known.warmed.emplace(
                activation.kind, prefill_shape_bucket(experts[b.indices[i]].rows.size())).second;
        }
        if (!new_shapes) {
            fallback_fit.add(double(count), double(b.rows), compute_us);
            if (clean_gpu_sample) { fit.add(double(count), double(b.rows), compute_us); }
            for (size_t i = 0; i < count; ++i) {
                const double r = double(experts[b.indices[i]].rows.size());
                stats.host_fit_experts += 1; stats.host_fit_routes += r; stats.host_fit_routes_sq += r * r;
            }
        } else {
            cold_compute_us += compute_us;
            GGML_LOG_INFO("[graph_lane] event=calibration_cold up=%s gate=%s down=%s latent=%d hidden=%d "
                "activation=%d new_shapes=%zu experts=%zu routes=%llu compute_us=%.3f\n", ggml_type_name(up_type),
                gate_type == GGML_TYPE_COUNT ? "absent" : ggml_type_name(gate_type),
                ggml_type_name(down_type), latent, hidden, activation.kind, new_shapes, count,
                (unsigned long long) b.rows, compute_us);
        }
        stats.ssd_transient_experts += count;
        stats.ssd_transient_routes += b.rows;
        total_experts += count;
        total_routes += b.rows;
        ++prefill_batches;
        if (b.used_get_rows) { ++prefill_get_rows_batches; }
        if (b.used_post_norm) { ++prefill_post_norm_batches; }
        prefill_compute_us += compute_us;
        prefill_sync_us += sync_wait_us;
    }
    std::vector<prepared_decode_job> prepare_decode_items(const ssd_vram_host_job * jobs, size_t count) {
        const size_t role_nbytes[3] = {
            ggml_row_size(up_type, latent) * size_t(hidden),
            ggml_row_size(gate_type, latent) * size_t(hidden),
            ggml_row_size(down_type, hidden) * size_t(latent),
        };
        const size_t role_align[3] = {
            weight_alignment(up_type),
            weight_alignment(gate_type),
            weight_alignment(down_type),
        };
        std::vector<prepared_decode_job> items;
        items.reserve(count);
        // Lock imports_mutex once for the entire decode batch and cache each role's resolved
        // imported_range inside prepared_decode_job so submit_decode_subbatch() never re-locks or
        // binary-searches imports per role. (host_unregister() calls drain(), so cached buffers
        // stay valid until the decode subbatch completes.)
        std::lock_guard<std::mutex> lock(imports_mutex);
        for (size_t idx = 0; idx < count; ++idx) {
            const auto & job = jobs[idx];
            prepared_decode_job item = {};
            item.job = job;
            if (!decode_multi_row) {
                item.single_row = true;
                item.n_urows = 1;
            } else {
                const auto & rr = decode_req_routes[size_t(job.row)];
                if (rr.empty()) { continue; }
                item.routes = rr;
                item.route_urow.reserve(rr.size());
                const bool weight_before = decode_activation.weight_before_ffn != 0;
                for (const auto & r : rr) {
                    if (item.urows.empty() || item.urows.back() != r.input_row ||
                            (weight_before && item.urow_weights.back() != r.weight)) {
                        item.urows.push_back(r.input_row);
                        if (weight_before) { item.urow_weights.push_back(r.weight); }
                    }
                    item.route_urow.push_back(item.urows.size() - 1);
                }
                item.n_urows = item.urows.size();
            }
            for (int role = 0; role < 3; ++role) {
                if (readable_locked(job.role[role], role_nbytes[role], role_align[role], item.role_range[role])) {
                    item.role_in_place[role] = true;
                } else {
                    item.copy_bytes += role_nbytes[role];
                }
            }
            items.push_back(std::move(item));
        }
        return items;
    }
    void submit_decode_subbatch(const std::vector<prepared_decode_job> & items, size_t pos, inflight_decode & out) {
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t row_size = size_t(latent) * sizeof(float);
        size_t end = pos;
        size_t used_bytes = 0;
        size_t sub_copy_bytes = 0;
        uint64_t sub_rows = 0;
        const size_t decode_bias_per_expert =
            (decode_up_bias.empty() ? 0 : size_t(hidden) * sizeof(float)) +
            (decode_gate_bias.empty() ? 0 : size_t(hidden) * sizeof(float)) +
            (decode_down_bias.empty() ? 0 : size_t(latent) * sizeof(float));
        const bool weight_before = decode_activation.weight_before_ffn != 0;
        while (end < items.size()) {
            const size_t decode_pre_w = (weight_before && !items[end].single_row) ?
                items[end].n_urows * sizeof(float) : 0;
            const size_t need = items[end].n_urows * row_bytes() + items[end].copy_bytes +
                decode_bias_per_expert + decode_pre_w + tensors_per_expert * pad;
            if (end > pos && used_bytes + need > work_slots[0].bytes) { break; }
            used_bytes += need;
            sub_copy_bytes += items[end].copy_bytes;
            sub_rows += items[end].n_urows;
            ++end;
        }
        const size_t count = end - pos;
        const bool share_single_input = count > 0 && items[pos].single_row;
        const auto batch_start = now_us();
        const size_t nodes = count * tensors_per_expert + (share_single_input ? 1 : 0);
        ggml_init_params params{ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("the GPU lane cannot build a decode graph"); }
        struct context_guard { ggml_context * c; ~context_guard() { if (c) { ggml_free(c); } } } guard{ctx};
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tallocr scratch = ggml_tallocr_new(work_slots[0].buffer);
        // For 1-row decode, all experts share one input row tensor (1 alloc + 1 memcpy instead of count copies).
        ggml_tensor * shared_input = nullptr;
        if (share_single_input) {
            shared_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 1);
            if (ggml_tallocr_alloc(&scratch, shared_input) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's decode working memory is too small");
            }
        }
        std::vector<ggml_tensor *> inputs(share_single_input ? 0 : count), ups(count), gates(count), acts(count),
            mm_downs(count), outputs(count);
        auto place_decode_bias = [&](const std::vector<float> & buf, int32_t req, int dim) -> ggml_tensor * {
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
            if (ggml_tallocr_alloc(&scratch, b) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's decode working memory is too small");
            }
            std::memcpy(host_of(b), buf.data() + size_t(req) * size_t(dim), size_t(dim) * sizeof(float));
            return b;
        };
        const bool has_down_bias = !decode_down_bias.empty();
        const bool has_up_scale = !decode_up_scale.empty();
        const bool has_gate_scale = !decode_gate_scale.empty();
        const bool has_down_scale = !decode_down_scale.empty();
        for (size_t i = 0; i < count; ++i) {
            const auto & item = items[pos + i];
            ggml_tensor * up = ggml_new_tensor_2d(ctx, up_type, latent, hidden);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, gate_type, latent, hidden);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, down_type, hidden, latent);
            place_weights_resolved(up, item.job.role[0], item.role_in_place[0], item.role_range[0], scratch, work_slots[0]);
            place_weights_resolved(gate, item.job.role[1], item.role_in_place[1], item.role_range[1], scratch, work_slots[0]);
            place_weights_resolved(down, item.job.role[2], item.role_in_place[2], item.role_range[2], scratch, work_slots[0]);
            ggml_tensor * inp = shared_input;
            if (!share_single_input) {
                inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, int64_t(item.n_urows));
                if (ggml_tallocr_alloc(&scratch, inp) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("the GPU lane's decode working memory is too small");
                }
                inputs[i] = inp;
            }
            ups[i] = ggml_mul_mat(ctx, up, inp);
            gates[i] = ggml_mul_mat(ctx, gate, inp);
            ggml_tensor * u_act = nullptr;
            ggml_tensor * g_act = nullptr;
            if (weight_before) {
                if (item.single_row) {
                    u_act = ggml_scale_inplace(ctx, ups[i], item.job.weight);
                    g_act = ggml_scale_inplace(ctx, gates[i], item.job.weight);
                } else {
                    ggml_tensor * pw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, int64_t(item.n_urows));
                    if (ggml_tallocr_alloc(&scratch, pw) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("the GPU lane's decode working memory is too small");
                    }
                    std::memcpy(host_of(pw), item.urow_weights.data(), item.n_urows * sizeof(float));
                    u_act = ggml_mul_inplace(ctx, ups[i], pw);
                    g_act = ggml_mul_inplace(ctx, gates[i], pw);
                }
            } else {
                u_act = decode_up_bias.empty() ? ups[i] :
                    ggml_add_inplace(ctx, ups[i], place_decode_bias(decode_up_bias, item.job.row, hidden));
                g_act = decode_gate_bias.empty() ? gates[i] :
                    ggml_add_inplace(ctx, gates[i], place_decode_bias(decode_gate_bias, item.job.row, hidden));
            }
            if (has_up_scale) {
                u_act = ggml_scale_inplace(ctx, u_act, decode_up_scale[size_t(item.job.row)]);
            }
            if (has_gate_scale) {
                g_act = ggml_scale_inplace(ctx, g_act, decode_gate_scale[size_t(item.job.row)]);
            }
            acts[i] = activate(ctx, g_act, u_act, decode_activation);
            mm_downs[i] = ggml_mul_mat(ctx, down, acts[i]);
            ggml_tensor * d_out = mm_downs[i];
            if (has_down_bias) {
                d_out = ggml_add_inplace(ctx, d_out, place_decode_bias(decode_down_bias, item.job.row, latent));
            }
            if (has_down_scale) {
                d_out = ggml_scale_inplace(ctx, d_out, decode_down_scale[size_t(item.job.row)]);
            }
            outputs[i] = d_out;
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, ups[i]);
            ggml_build_forward_expand(graph, gates[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, acts[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, mm_downs[i]);
        }
        if (has_down_bias || has_down_scale) {
            for (size_t i = 0; i < count; ++i) {
                ggml_build_forward_expand(graph, outputs[i]);
            }
        }
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            const ggml_status placed = node->view_src ? ggml_backend_view_init(node) : ggml_tallocr_alloc(&scratch, node);
            if (placed != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's decode working memory is too small"); }
        }
        if (share_single_input) {
            std::memcpy(host_of(shared_input), decode_input_copy.data(), row_size);
        } else {
            for (size_t i = 0; i < count; ++i) {
                const auto & item = items[pos + i];
                char * to = host_of(inputs[i]);
                for (int32_t row : item.urows) {
                    std::memcpy(to, decode_input_copy.data() + size_t(row) * size_t(latent), row_size);
                    to += row_size;
                }
            }
        }
        const double build_us = elapsed_us(batch_start);
        const auto compute_start = now_us();
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the GPU lane's decode graph failed");
        }
        const double submit_us = elapsed_us(compute_start);
        out.pos = pos;
        out.end = end;
        out.sub_rows = sub_rows;
        out.ctx = ctx;
        out.outputs = std::move(outputs);
        out.compute_start = compute_start;
        out.build_us = build_us;
        out.submit_us = submit_us;
        out.in_place = (sub_copy_bytes == 0);
        out.active = true;
        guard.c = nullptr;
    }
    void complete_decode_subbatch(inflight_decode & in) {
        struct context_free { ggml_context *& c; ~context_free() { if (c) { ggml_free(c); c = nullptr; } } } owner{in.ctx};
        ggml_backend_synchronize(backend);
        const double compute_us = elapsed_us(in.compute_start);
        const auto out_start = now_us();
        const size_t row_size = size_t(latent) * sizeof(float);
        const size_t count = in.end - in.pos;
        const bool weight_before = decode_activation.weight_before_ffn != 0;
        for (size_t i = 0; i < count; ++i) {
            const auto & item = in.items[in.pos + i];
            const float * out_base = reinterpret_cast<const float *>(host_of(in.outputs[i]));
            if (item.single_row) {
                float * to = decode_out.data() + size_t(item.job.row) * size_t(latent);
                if (weight_before || item.job.weight == 1.0f) {
                    std::memcpy(to, out_base, row_size);
                } else {
                    scale_row(to, out_base, latent, item.job.weight);
                }
                decode_done[size_t(item.job.row)] = 1;
                continue;
            }
            for (size_t k = 0; k < item.routes.size(); ++k) {
                const auto & r = item.routes[k];
                const float * from = out_base + item.route_urow[k] * size_t(latent);
                float * to = decode_out.data() + size_t(r.out_route) * size_t(latent);
                if (weight_before || r.weight == 1.0f) {
                    std::memcpy(to, from, row_size);
                } else {
                    scale_row(to, from, latent, r.weight);
                }
                decode_done[size_t(r.out_route)] = 1;
            }
        }
        const double out_us = elapsed_us(out_start);
        const double batch_us = in.build_us + compute_us + out_us;
        decode_build_us += in.build_us;
        decode_submit_us += in.submit_us;
        decode_compute_us += compute_us;
        decode_out_us += out_us;
        auto & known = formats[size_t(current_format)];
        size_t new_shapes = 0;
        for (size_t i = 0; i < count; ++i) {
            new_shapes += known.decode_warmed.emplace(decode_activation.kind, in.items[in.pos + i].n_urows).second;
        }
        if (!new_shapes) {
            const double extra_rows = in.sub_rows > count ? double(in.sub_rows - count) : 0.0;
            decode_samples.push_back({ double(count), extra_rows, batch_us, in.in_place });
            if (decode_samples.size() > 64) { decode_samples.pop_front(); }
            const double prior_call = 200.0;
            const double prior_expert = decode_prior_expert_us();
            double call = prior_call, expert = prior_expert, extra = 0.0;
            fit_decode_costs_window(decode_samples, import_no_res == nullptr, prior_call, prior_expert,
                call, expert, extra);
            std::lock_guard<std::mutex> lock(costs_mutex);
            decode_call_us = call;
            decode_expert_us = expert;
            decode_route_us = extra;
            decode_costs_measured = true;
        }
        ++decode_batches;
        if (in.in_place) { ++decode_in_place_batches; }
        decode_experts += count;
        decode_total_routes += in.sub_rows;
        in.active = false;
    }
    void run_decode_items(std::vector<prepared_decode_job> & items, size_t start_pos) {
        size_t pos = start_pos;
        while (pos < items.size()) {
            inflight_decode sub;
            submit_decode_subbatch(items, pos, sub);
            sub.items = std::move(items);
            complete_decode_subbatch(sub);
            items = std::move(sub.items);
            pos = sub.end;
        }
    }
    void run_pass() {
        const auto start = now_us();
        const size_t role_nbytes[3] = {
            ggml_row_size(up_type, latent) * size_t(hidden),
            ggml_row_size(gate_type, latent) * size_t(hidden),
            ggml_row_size(down_type, hidden) * size_t(latent),
        };
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t row_size = size_t(latent) * sizeof(float);
        const size_t norm_offset = align_up(size_t(ntokens) * row_size, pad);
        size_t total_pass_routes = 0;
        for (const auto & e : experts) { total_pass_routes += e.rows.size(); }

        const bool shared_ok = pass_shared.buffer != nullptr && pass_shared.bytes >= pass_shared_bytes(ntokens);
        // Use GPU-side get_rows only when input rows are reused across experts and the pass is large enough to
        // amortize the gather dispatch overhead.
        const bool use_gpu_gather = current_can_get_rows && shared_ok &&
            total_pass_routes > size_t(ntokens) && total_pass_routes >= 128;
        const bool use_gpu_post_norm = current_can_post_norm && shared_ok && !post_norm.empty();
        if (use_gpu_gather || use_gpu_post_norm) {
            const auto copy_start = now_us();
            if (use_gpu_gather) {
                const size_t copy_floats = size_t(ntokens) * size_t(latent);
                if (pool.max_threads() > 1 && ntokens >= accum_token_chunk * 2 && copy_floats >= parallel_min_floats) {
                    pool.run([&](int tid, int total) {
                        const int t0 = int((int64_t(ntokens) * tid) / total);
                        const int t1 = int((int64_t(ntokens) * (tid + 1)) / total);
                        if (t0 >= t1) { return; }
                        if (input_stride == row_size) {
                            std::memcpy(pass_shared.host + size_t(t0) * row_size,
                                input + size_t(t0) * row_size, size_t(t1 - t0) * row_size);
                        } else {
                            char * to = pass_shared.host + size_t(t0) * row_size;
                            for (int t = t0; t < t1; ++t, to += row_size) {
                                std::memcpy(to, input + size_t(t) * input_stride, row_size);
                            }
                        }
                    });
                } else if (input_stride == row_size) {
                    std::memcpy(pass_shared.host, input, size_t(ntokens) * row_size);
                } else {
                    char * to = pass_shared.host;
                    for (int t = 0; t < ntokens; ++t, to += row_size) {
                        std::memcpy(to, input + size_t(t) * input_stride, row_size);
                    }
                }
            }
            if (use_gpu_post_norm) {
                std::memcpy(pass_shared.host + norm_offset, post_norm.data(), row_size);
            }
            prefill_prep_us += elapsed_us(copy_start);
        }

        // Partition experts into two FIFO queues:
        // - ssd_order preserves exact read-ring order for every stage != nullptr expert (including any empty-row
        //   expert so ring credits are always waited/released in strict FIFO order without deadlocking).
        // - ram_order holds non-empty already-resident RAM experts that have zero ring dependency and can saturate
        //   the GPU while SSD reads are still in flight, eliminating tiny 1-2 expert batches from RAM/SSD interleaving.
        std::vector<size_t> ssd_order;
        std::vector<size_t> ram_order;
        ssd_order.reserve(experts.size());
        ram_order.reserve(experts.size());
        for (size_t i = 0; i < experts.size(); ++i) {
            if (experts[i].stage) { ssd_order.push_back(i); }
            else if (!experts[i].rows.empty()) { ram_order.push_back(i); }
        }

        const bool double_buf = work_slots[1].buffer != nullptr && work_slots[1].bytes >= min_prefill_slot_bytes(ntokens);
        size_t ssd_pos = 0, ram_pos = 0;

        auto expert_need = [&](const lane_expert & ex) {
            const size_t r = ex.rows.size();
            const size_t in_b = (use_gpu_gather && r == size_t(ntokens)) ? 0 : r * row_size;
            const size_t idx_b = (use_gpu_gather && r < size_t(ntokens)) ? r * sizeof(int32_t) : 0;
            const size_t act_out_b = r * (size_t(latent) + size_t(4) * size_t(hidden)) * sizeof(float);
            const size_t copy_b = failure.empty() ? expert_copy_bytes(ex, role_nbytes) : 0;
            const size_t bias_b = (ex.up_bias.size() + ex.gate_bias.size() + ex.down_bias.size()) * sizeof(float);
            const size_t pre_w_b = activation.weight_before_ffn ? r * sizeof(float) : 0;
            return in_b + idx_b + act_out_b + copy_b + bias_b + pre_w_b + tensors_per_expert * pad;
        };

        auto drain_remaining_ssd = [&]() {
            while (ssd_pos < ssd_order.size()) {
                const lane_expert & ex = experts[ssd_order[ssd_pos++]];
                const auto wait_start = now_us();
                const bool ready = ex.stage(ex.stage_context, ex.request, 0) != 0;
                stats.read_wait_us += elapsed_us(wait_start);
                if (ready) { ex.stage(ex.stage_context, ex.request, 1); }
            }
            ram_pos = ram_order.size();
        };

        auto prepare_next = [&](int slot_idx, bool allow_blocking) -> prefill_batch {
            prefill_batch b;
            b.slot_idx = slot_idx;
            const size_t slot_cap = work_slots[slot_idx].bytes;
            while (ssd_pos < ssd_order.size() || ram_pos < ram_order.size()) {
                if (!failure.empty()) {
                    drain_remaining_ssd();
                    return b;
                }
                b.indices.clear();
                b.has_ssd = false;
                size_t used_bytes = 0;
                size_t batch_rows = 0;

                // Priority 1: drain all currently-ready SSD experts immediately so ring credits return fast.
                while (ssd_pos < ssd_order.size() && b.indices.size() < batch_experts &&
                        b.indices.size() < max_prefill_experts) {
                    const size_t idx = ssd_order[ssd_pos];
                    const lane_expert & ex = experts[idx];
                    if (!ex.stage(ex.stage_context, ex.request, 2)) { break; }
                    if (ex.rows.empty()) {
                        ex.stage(ex.stage_context, ex.request, 1);
                        ++ssd_pos;
                        continue;
                    }
                    const size_t need = expert_need(ex);
                    if (!b.indices.empty() && used_bytes + need > slot_cap) { break; }
                    b.indices.push_back(idx);
                    used_bytes += need;
                    batch_rows += ex.rows.size();
                    b.has_ssd = true;
                    ++ssd_pos;
                }

                // Priority 2: if no SSD expert is ready yet, run ready RAM experts rather than stalling the GPU.
                // Keep SSD batches pure-SSD so their ring credits return as quickly as possible, while RAM batches
                // overlap into the alternate ping-pong slot. While SSD reads remain pending, bound filler RAM batches
                // to 8 experts / ntokens rows so newly-landed SSD slots are drained promptly.
                if (b.indices.empty() && ram_pos < ram_order.size()) {
                    const bool ssd_pending = ssd_pos < ssd_order.size();
                    const size_t ram_max_count = ssd_pending ? std::min<size_t>(max_prefill_experts, 8) : max_prefill_experts;
                    const size_t ram_max_rows = ssd_pending ? size_t(ntokens) : std::numeric_limits<size_t>::max();
                    while (ram_pos < ram_order.size() && b.indices.size() < ram_max_count) {
                        const size_t idx = ram_order[ram_pos];
                        const lane_expert & ex = experts[idx];
                        const size_t need = expert_need(ex);
                        if (!b.indices.empty() && (used_bytes + need > slot_cap || batch_rows + ex.rows.size() > ram_max_rows)) {
                            break;
                        }
                        b.indices.push_back(idx);
                        used_bytes += need;
                        batch_rows += ex.rows.size();
                        ++ram_pos;
                    }
                }

                // Priority 3: only pending SSD experts remain. Never block while an inflight GPU batch is running.
                if (b.indices.empty() && ssd_pos < ssd_order.size()) {
                    if (!allow_blocking) { return b; }
                    const size_t idx = ssd_order[ssd_pos++];
                    const lane_expert & head = experts[idx];
                    const auto wait_start = now_us();
                    const bool ready = head.stage(head.stage_context, head.request, 0) != 0;
                    stats.read_wait_us += elapsed_us(wait_start);
                    if (!ready) {
                        if (failure.empty()) { failure = "a read of the GPU lane failed"; }
                        continue;
                    }
                    if (head.rows.empty()) {
                        head.stage(head.stage_context, head.request, 1);
                        continue;
                    }
                    b.indices.push_back(idx);
                    used_bytes = expert_need(head);
                    b.has_ssd = true;
                    while (ssd_pos < ssd_order.size() && b.indices.size() < batch_experts &&
                            b.indices.size() < max_prefill_experts) {
                        const size_t more_idx = ssd_order[ssd_pos];
                        const lane_expert & more = experts[more_idx];
                        if (!more.stage(more.stage_context, more.request, 2)) { break; }
                        if (more.rows.empty()) {
                            more.stage(more.stage_context, more.request, 1);
                            ++ssd_pos;
                            continue;
                        }
                        const size_t need = expert_need(more);
                        if (used_bytes + need > slot_cap) { break; }
                        b.indices.push_back(more_idx);
                        used_bytes += need;
                        ++ssd_pos;
                    }
                }

                if (b.indices.empty()) { return b; }
                try {
                    build_prefill_batch(b, use_gpu_gather, use_gpu_post_norm, norm_offset);
                    prefill_prep_us += b.prep_us;
                    return b;
                } catch (const std::exception & e) {
                    failure = e.what();
                    free_prefill_ctx(b);
                    release_prefill_credits(b.indices);
                    b.indices.clear();
                    b.has_ssd = false;
                }
            }
            return b;
        };

        prefill_batch inflight, staged;
        int next_slot = 0;
        double cold_compute_us = 0.0;
        while (ssd_pos < ssd_order.size() || ram_pos < ram_order.size() || staged.ready || inflight.ready) {
            if (!inflight.ready && !staged.ready) {
                staged = prepare_next(next_slot, /*allow_blocking=*/true);
                if (!staged.ready) { continue; }
            }
            if (!inflight.ready && staged.ready) {
                if (failure.empty()) {
                    staged.submit_time = now_us();
                    staged.overlapped_cpu_us = 0.0;
                    if (ggml_backend_graph_compute_async(backend, staged.graph) != GGML_STATUS_SUCCESS) {
                        failure = "the GPU lane's graph failed";
                        release_prefill_credits(staged.indices);
                        free_prefill_ctx(staged);
                        continue;
                    }
                    inflight = std::move(staged);
                    staged = {};
                    next_slot = double_buf ? (1 - inflight.slot_idx) : 0;
                } else {
                    release_prefill_credits(staged.indices);
                    free_prefill_ctx(staged);
                    continue;
                }
            }
            // Overlap non-blocking CPU preparation of the next batch into the alternate slot while the GPU runs inflight.
            // Never block on SSD reads before synchronizing inflight: blocking here would both delay inflight credit
            // release/accumulation and pollute inflight's GPU execution timer with read wait time.
            if (double_buf && !staged.ready && (ssd_pos < ssd_order.size() || ram_pos < ram_order.size()) && failure.empty()) {
                const auto prep_wall = now_us();
                staged = prepare_next(next_slot, /*allow_blocking=*/false);
                if (staged.ready) {
                    inflight.overlapped_cpu_us += elapsed_us(prep_wall);
                    ++prefill_async_overlaps;
                }
            }
            const auto sync_start = now_us();
            ggml_backend_synchronize(backend);
            const double sync_wait_us = elapsed_us(sync_start);
            const double compute_us = elapsed_us(inflight.submit_time);
            // If CPU overlap took longer than GPU execution (sync returned immediately), compute_us is an upper bound
            // reflecting CPU work rather than pure GPU time; exclude it from the GPU speed regression.
            const bool clean_gpu_sample = inflight.overlapped_cpu_us == 0.0 || sync_wait_us > 15.0;
            // GPU is done reading inflight's weights: return SSD ring credits immediately before accumulating outputs.
            release_prefill_credits(inflight.indices);

            prefill_batch completed = std::move(inflight);
            inflight = {};
            // Launch the already-staged next batch immediately so CPU output accumulation of completed overlaps it.
            if (staged.ready && failure.empty()) {
                staged.submit_time = now_us();
                staged.overlapped_cpu_us = 0.0;
                if (ggml_backend_graph_compute_async(backend, staged.graph) != GGML_STATUS_SUCCESS) {
                    failure = "the GPU lane's graph failed";
                    release_prefill_credits(staged.indices);
                    free_prefill_ctx(staged);
                } else {
                    inflight = std::move(staged);
                    staged = {};
                    next_slot = double_buf ? (1 - inflight.slot_idx) : 0;
                }
            } else if (staged.ready) {
                release_prefill_credits(staged.indices);
                free_prefill_ctx(staged);
            }

            const auto add_start = now_us();
            if (failure.empty()) {
                accumulate_batch(completed, !completed.used_post_norm, inflight.ready);
            }
            const double add_us = elapsed_us(add_start);
            prefill_add_us += add_us;
            if (inflight.ready) {
                inflight.overlapped_cpu_us += add_us;
            }
            if (failure.empty()) {
                record_prefill_batch_stats(completed, compute_us, sync_wait_us, clean_gpu_sample, cold_compute_us);
            }
            free_prefill_ctx(completed);
        }

        double fixed = 0, route = 0;
        const batch_fit & active_fit = fit.cc > 0.0 ? fit : fallback_fit;
        active_fit.line(fixed, route);
        if (stats.host_fit_experts > 0) {
            last_fixed_us = fixed; last_route_us = route;
            stats.host_fit_us = fixed * stats.host_fit_experts + route * stats.host_fit_routes;
            stats.host_fit_route_us = fixed * stats.host_fit_routes + route * stats.host_fit_routes_sq;
        }
        stats.total_worker_us = elapsed_us(start);
        if (stats.host_fit_experts > 0 && cold_compute_us > 0.0) {
            // Report exposed non-compute worker overhead explicitly when cold batches were excluded from
            // host_fit_us so cold batch compute and pipeline compilation never inflate gpu_overhead_fixed_us.
            const double exposed_us = stats.total_worker_us - stats.read_wait_us - stats.host_fit_us - cold_compute_us;
            stats.engine_overhead_us = std::max(1e-6, exposed_us);
        }
    }
    int launch(const void * rows, size_t stride, const int32_t * route_request, const float * weights, int nslots, int tokens,
            const ssd_vram_prefill_transient * transient, int transient_count, const ssd_vram_prefill_launch * options,
            char * error, size_t error_size) {
        try {
            drain();
            input = static_cast<const char *>(rows);
            input_stride = stride; ntokens = tokens; activation = options->activation;
            const float * opt_up_bias = options->activation.up_bias;
            const float * opt_gate_bias = options->activation.gate_bias;
            const float * opt_down_bias = options->activation.down_bias;
            const float * opt_up_scale = options->activation.up_scale;
            const float * opt_gate_scale = options->activation.gate_scale;
            const float * opt_down_scale = options->activation.down_scale;
            activation.up_bias = activation.gate_bias = activation.down_bias = nullptr;
            activation.up_scale = activation.gate_scale = activation.down_scale = nullptr;
            const bool ungated = activation.kind == SSD_VRAM_ACTIVATION_RELU_SQR;
            if (ungated != (gate_type == GGML_TYPE_COUNT)) {
                throw std::runtime_error("the GPU lane activation does not match its gated expert layout");
            }
            if (ungated && (opt_gate_bias || opt_gate_scale)) {
                throw std::runtime_error("the GPU lane cannot apply a gate bias or scale to ungated experts");
            }
            if (activation.weight_before_ffn && (options->post_norm || opt_up_bias || opt_gate_bias || opt_down_bias)) {
                throw std::runtime_error("the GPU lane cannot combine weight_before_ffn with bias or post-norm");
            }
            if (ungated && options->post_norm && (!std::isfinite(options->post_norm_eps) || options->post_norm_eps <= 0)) {
                throw std::runtime_error("the GPU lane was given an invalid expert RMS epsilon");
            }
            post_norm.clear();
            if (!ungated && options->post_norm) { post_norm.assign(options->post_norm, options->post_norm + latent); }
            post_norm_eps = options->post_norm_eps;
            failure.clear(); stats = {}; fit = {}; fallback_fit = {};
            if (!pass_ready || work_slots[0].bytes < min_prefill_slot_bytes(tokens)) {
                throw std::runtime_error("the GPU lane was given a pass it did not reserve");
            }
            experts.clear();
            experts.reserve(size_t(transient_count));
            std::vector<int32_t> expert_of_request;
            const bool any_bias = opt_up_bias || opt_gate_bias || opt_down_bias;
            const bool any_scale = opt_up_scale || opt_gate_scale || opt_down_scale;
            for (int i = 0; i < transient_count; ++i) {
                const auto & t = transient[i];
                experts.push_back({ t.request_index, { t.role[0], t.role[1], t.role[2] }, t.stage, t.stage_context, {}, {}, {}, {}, {}, {}, {} });
                if (ungated) {
                    if (t.request_index < 0 || size_t(t.request_index) >= request_experts.size() || t.role[SSD_EXPERT_GATE]) {
                        throw std::runtime_error("the GPU lane was given an invalid ungated transient");
                    }
                    if (options->post_norm) {
                        const float * norm = options->post_norm + size_t(request_experts[size_t(t.request_index)]) * latent;
                        experts.back().norm.assign(norm, norm + latent);
                    }
                }
                if (any_bias || any_scale) {
                    if (t.request_index < 0 || size_t(t.request_index) >= request_experts.size()) {
                        throw std::runtime_error("the GPU lane bias or scale lookup is missing an expert ID");
                    }
                    const int32_t expert_id = request_experts[size_t(t.request_index)];
                    if (expert_id < 0 || expert_id >= experts_per_layer) {
                        throw std::runtime_error("the GPU lane bias or scale expert ID is out of range");
                    }
                    if (opt_up_bias) {
                        const float * b = opt_up_bias + size_t(expert_id) * size_t(hidden);
                        experts.back().up_bias.assign(b, b + hidden);
                    }
                    if (opt_gate_bias) {
                        const float * b = opt_gate_bias + size_t(expert_id) * size_t(hidden);
                        experts.back().gate_bias.assign(b, b + hidden);
                    }
                    if (opt_down_bias) {
                        const float * b = opt_down_bias + size_t(expert_id) * size_t(latent);
                        experts.back().down_bias.assign(b, b + latent);
                    }
                    if (opt_up_scale) {
                        experts.back().up_scale = opt_up_scale[size_t(expert_id)];
                        experts.back().has_up_scale = true;
                    }
                    if (opt_gate_scale) {
                        experts.back().gate_scale = opt_gate_scale[size_t(expert_id)];
                        experts.back().has_gate_scale = true;
                    }
                    if (opt_down_scale) {
                        experts.back().down_scale = opt_down_scale[size_t(expert_id)];
                        experts.back().has_down_scale = true;
                    }
                }
                if (size_t(t.request_index) >= expert_of_request.size()) { expert_of_request.resize(size_t(t.request_index) + 1, -1); }
                expert_of_request[size_t(t.request_index)] = i;
            }
            for (int token = 0; token < tokens; ++token) {
                for (int slot = 0; slot < nslots; ++slot) {
                    const size_t route = size_t(token) * size_t(nslots) + size_t(slot);
                    const int32_t request = route_request[route];
                    if (request < 0 || size_t(request) >= expert_of_request.size() || expert_of_request[size_t(request)] < 0) { continue; }
                    auto & expert = experts[size_t(expert_of_request[size_t(request)])];
                    if (!expert.rows.empty() && expert.rows.back() == token) {
                        if (activation.weight_before_ffn) {
                            expert.rows.push_back(token);
                            expert.weights.push_back(weights[route]);
                        } else if (ungated) {
                            expert.extra_weights.emplace_back(expert.rows.size() - 1, weights[route]);
                        } else {
                            expert.weights.back() += weights[route];
                        }
                        continue;
                    }
                    expert.rows.push_back(token);
                    expert.weights.push_back(weights[route]);
                }
            }
            // Resize without zero-filling: touched[token] tracks first write so accumulate_row initializes on first hit.
            accumulator.resize(size_t(tokens) * size_t(latent));
            touched.assign(size_t(tokens), 0);
            ensure_worker();
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                prefill_pending = true;
            }
            work_cv.notify_one();
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int finish(float * output, size_t stride, ssd_vram_prefill_stats * out, char * error, size_t error_size) {
        drain();
        const auto start = now_us();
        if (failure.empty()) {
            const size_t out_floats = size_t(ntokens) * size_t(latent);
            if (pool.max_threads() > 1 && ntokens >= accum_token_chunk * 2 && out_floats >= parallel_min_floats) {
                const int n_chunks = (ntokens + accum_token_chunk - 1) / accum_token_chunk;
                std::atomic<int> next_chunk{0};
                pool.run([&](int, int) {
                    for (;;) {
                        const int chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (chunk >= n_chunks) { break; }
                        const int c_lo = chunk * accum_token_chunk;
                        const int c_hi = std::min(ntokens, c_lo + accum_token_chunk);
                        for (int token = c_lo; token < c_hi; ++token) {
                            if (!touched[size_t(token)]) { continue; }
                            add_row(output + size_t(token) * stride,
                                accumulator.data() + size_t(token) * size_t(latent), latent);
                        }
                    }
                });
            } else {
                for (int token = 0; token < ntokens; ++token) {
                    if (!touched[size_t(token)]) { continue; }
                    add_row(output + size_t(token) * stride,
                        accumulator.data() + size_t(token) * size_t(latent), latent);
                }
            }
        }
        const double out_us = elapsed_us(start);
        stats.output_add_us += out_us;
        prefill_out_us += out_us;
        if (out) { *out = stats; }
        experts.clear();
        if (!failure.empty()) { report(error, error_size, failure.c_str()); return 1; }
        return 0;
    }
    int decode_prepare(const ssd_vram_request * requests, int count, int * slots, bool multi_row,
            char * error, size_t error_size) {
        std::fill(slots, slots + count, -1);
        decode_live = false;
        decode_work_ready = false;
        decode_layer_used = false;
        decode_multi_row = multi_row;
        decode_nrequests = count;
        decode_routes = multi_row ? 0 : count;
        decode_request_experts.clear();
        decode_failure.clear();
        if (!count) { return 0; }
        decode_request_experts.reserve(size_t(count));
        for (int i = 0; i < count; ++i) { decode_request_experts.push_back(requests[i].expert); }
        try {
            select(requests[0].layer);
            if (gate_type == GGML_TYPE_COUNT) {
                // Ungated graph-lane support is announced for grouped prefill. Decode keeps the CPU executor.
                decode_nrequests = 0;
                decode_routes = 0;
            }
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_launch_one(const void * rows, size_t input_bytes, const ssd_vram_activation * act,
            char * error, size_t error_size) {
        if (!decode_host_enabled || !decode_nrequests) { decode_live = false; return 0; }
        try {
            drain();
            const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
            if (!rows || input_bytes < row_bytes_f32 || !act) {
                throw std::runtime_error("invalid GPU lane decode launch input");
            }
            if (act->weight_before_ffn && (act->up_bias || act->gate_bias || act->down_bias)) {
                throw std::runtime_error("the GPU lane cannot combine weight_before_ffn with expert bias");
            }
            decode_input_copy.resize(size_t(latent));
            std::memcpy(decode_input_copy.data(), rows, row_bytes_f32);
            stage_decode_biases(*act);
            decode_activation = *act;
            decode_activation.up_bias = decode_activation.gate_bias = decode_activation.down_bias = nullptr;
            decode_activation.up_scale = decode_activation.gate_scale = decode_activation.down_scale = nullptr;
            decode_routes = decode_nrequests;
            decode_layer_mean_extra_rows = 0.0;
            decode_out.resize(size_t(decode_routes) * size_t(latent));
            decode_done.assign(size_t(decode_routes), 0);
            decode_failure.clear();
            ensure_decode_work(decode_routes, size_t(decode_nrequests));
            decode_live = decode_work_ready;
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_launch_rows(const void * rows, size_t stride, const int32_t * route_request,
            const int32_t * route_row, const float * route_weight, int routes, const ssd_vram_activation * act,
            char * error, size_t error_size) {
        if (!decode_host_enabled || !decode_nrequests || routes <= 0) { decode_live = false; return 0; }
        try {
            drain();
            const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
            if (!rows || stride < row_bytes_f32 || !route_request || !route_row || !route_weight || !act) {
                throw std::runtime_error("invalid GPU lane multi-row decode launch input");
            }
            if (act->weight_before_ffn && (act->up_bias || act->gate_bias || act->down_bias)) {
                throw std::runtime_error("the GPU lane cannot combine weight_before_ffn with expert bias");
            }
            decode_req_routes.assign(size_t(decode_nrequests), {});
            int32_t max_row = -1;
            for (int k = 0; k < routes; ++k) {
                if (route_request[k] < 0 || route_request[k] >= decode_nrequests || route_row[k] < 0) {
                    throw std::runtime_error("GPU lane decode route index out of range");
                }
                if (k > 0 && route_row[k] < route_row[k - 1]) {
                    throw std::runtime_error("GPU lane decode routes out of row order");
                }
                max_row = std::max(max_row, route_row[k]);
                decode_req_routes[size_t(route_request[k])].push_back({ k, route_row[k], route_weight[k] });
            }
            decode_input_copy.resize(size_t(max_row + 1) * size_t(latent));
            const char * src = static_cast<const char *>(rows);
            for (int32_t r = 0; r <= max_row; ++r) {
                std::memcpy(decode_input_copy.data() + size_t(r) * size_t(latent), src + size_t(r) * stride, row_bytes_f32);
            }
            stage_decode_biases(*act);
            decode_activation = *act;
            decode_activation.up_bias = decode_activation.gate_bias = decode_activation.down_bias = nullptr;
            decode_activation.up_scale = decode_activation.gate_scale = decode_activation.down_scale = nullptr;
            decode_routes = routes;
            size_t active_reqs = 0, total_extra_urows = 0;
            for (const auto & rr : decode_req_routes) {
                if (rr.empty()) { continue; }
                ++active_reqs;
                size_t urows = 1;
                for (size_t i = 1; i < rr.size(); ++i) {
                    if (rr[i].input_row != rr[i - 1].input_row) { ++urows; }
                }
                total_extra_urows += urows - 1;
            }
            decode_layer_mean_extra_rows = active_reqs ? double(total_extra_urows) / double(active_reqs) : 0.0;
            decode_out.resize(size_t(routes) * size_t(latent));
            decode_done.assign(size_t(routes), 0);
            decode_failure.clear();
            ensure_decode_work(routes, size_t(decode_nrequests));
            decode_live = decode_work_ready;
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    void stage_decode_biases(const ssd_vram_activation & act) {
        auto pack = [&](const float * src, int dim, std::vector<float> & dst) {
            dst.clear();
            if (!src) { return; }
            dst.resize(decode_request_experts.size() * size_t(dim));
            for (size_t i = 0; i < decode_request_experts.size(); ++i) {
                const int32_t expert_id = decode_request_experts[i];
                if (expert_id < 0 || expert_id >= experts_per_layer) {
                    throw std::runtime_error("the GPU lane decode bias expert ID is out of range");
                }
                std::memcpy(dst.data() + i * size_t(dim), src + size_t(expert_id) * size_t(dim),
                    size_t(dim) * sizeof(float));
            }
        };
        pack(act.up_bias, hidden, decode_up_bias);
        pack(act.gate_bias, hidden, decode_gate_bias);
        pack(act.down_bias, latent, decode_down_bias);
        pack(act.up_scale, 1, decode_up_scale);
        pack(act.gate_scale, 1, decode_gate_scale);
        pack(act.down_scale, 1, decode_down_scale);
    }
    int decode_host_launch(const ssd_vram_host_job * jobs, int count, int * accepted, char * error, size_t error_size) {
        if (accepted) { *accepted = 0; }
        if (!decode_host_enabled || !decode_live || !usable || !decode_work_ready || count <= 0) { return 0; }
        if (!jobs) { report(error, error_size, "null GPU lane host jobs"); return 1; }
        for (int i = 0; i < count; ++i) {
            if (jobs[i].row < 0 || jobs[i].row >= decode_nrequests) {
                report(error, error_size, "GPU lane host job row out of range");
                return 1;
            }
        }
        try {
            ensure_worker();
            decode_layer_used = true;
            bool submit_now = false;
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                if (!worker_busy && !prefill_pending && !decode_inflight.active && decode_queue.empty() && decode_failure.empty()) {
                    worker_busy = true;
                    submit_now = true;
                } else {
                    decode_queue.push_back({ std::vector<ssd_vram_host_job>(jobs, jobs + count) });
                }
            }
            if (submit_now) {
                // Encode and commit the command buffer on the calling thread before the CPU sink wakes its worker
                // threads, guaranteeing true hardware overlap on Apple Silicon where 17+ CPU/IO threads can otherwise
                // starve an idle helper thread until the CPU phase finishes.
                bool handed_off = false;
                struct busy_guard {
                    lane * self;
                    bool & handed;
                    ~busy_guard() {
                        if (!handed) {
                            std::lock_guard<std::mutex> lock(self->work_mutex);
                            self->worker_busy = false;
                            if (!self->prefill_pending && !self->decode_inflight.active && self->decode_queue.empty()) {
                                self->done_cv.notify_all();
                            }
                        }
                    }
                } guard{this, handed_off};
                auto items = prepare_decode_items(jobs, size_t(count));
                if (!items.empty()) {
                    bool needs_copy = false;
                    for (const auto & item : items) {
                        if (item.copy_bytes > 0) { needs_copy = true; break; }
                    }
                    if (needs_copy) {
                        // Weight copies into work_slots[0] take ~50-100 us per expert on non-persistent UMA backends
                        // (Vulkan); run them and the graph submit on the worker thread so the CPU sink starts its
                        // experts immediately in parallel.
                        {
                            std::lock_guard<std::mutex> lock(work_mutex);
                            decode_queue.push_front({ std::vector<ssd_vram_host_job>(jobs, jobs + count) });
                            worker_busy = false;
                            handed_off = true;
                        }
                        work_cv.notify_one();
                    } else {
                        inflight_decode local;
                        submit_decode_subbatch(items, 0, local);
                        local.items = std::move(items);
                        {
                            std::lock_guard<std::mutex> lock(work_mutex);
                            decode_inflight = std::move(local);
                            handed_off = true;
                        }
                        work_cv.notify_one();
                    }
                }
            } else {
                work_cv.notify_one();
            }
            if (accepted) { *accepted = 1; }
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_finish(float * contributions, size_t stride, char * error, size_t error_size) {
        if (!decode_live) { return 0; }
        decode_live = false;
        if (!decode_layer_used) { return 0; }
        const auto wait_start = now_us();
        drain();
        decode_wait_us += elapsed_us(wait_start);
        decode_layer_used = false;
        if (!decode_failure.empty()) {
            report(error, error_size, decode_failure.c_str());
            decode_failure.clear();
            return 1;
        }
        if (!contributions) { return 0; }
        const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
        for (size_t r = 0; r < decode_done.size(); ++r) {
            if (!decode_done[r]) { continue; }
            std::memcpy(contributions + r * stride, decode_out.data() + r * size_t(latent), row_bytes_f32);
        }
        return 0;
    }
};

lane * self(void * context) { return static_cast<lane *>(context); }

// The device of each ordinal the provider handed out.
std::mutex devices_mutex;
std::vector<ggml_backend_dev_t> devices;

// A device the lane can serve: integrated, or one that takes host memory or exposes a host-accessible unified buffer.
int device_ordinal(ggml_backend_t backend) {
    const ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(device, &props);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
    const bool host_accessible = buft && ggml_backend_buft_is_host_accessible(buft);
    if (props.type != GGML_BACKEND_DEVICE_TYPE_IGPU && !props.caps.buffer_from_host_ptr && !host_accessible) { return -1; }
    std::lock_guard<std::mutex> lock(devices_mutex);
    const auto found = std::find(devices.begin(), devices.end(), device);
    if (found != devices.end()) { return int(found - devices.begin()); }
    devices.push_back(device);
    return int(devices.size()) - 1;
}

// Whether a device can run decode host-GPU jobs via work_slots[0] without resident VRAM caching:
// - Metal (import_no_res != nullptr): zero-residency persistent host imports;
// - Vulkan / UMA integrated GPUs (shares_host_memory): either host-accessible unified buffers or
//   device buffer_from_host_ptr (VK_EXT_external_memory_host).
bool can_decode_host(ggml_backend_dev_t device, lane::import_fn import_no_res) {
    if (import_no_res != nullptr) { return true; }
    if (!shares_host_memory(device)) { return false; }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
    if (buft && ggml_backend_buft_is_host_accessible(buft)) { return true; }
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(device, &props);
    if (props.caps.buffer_from_host_ptr) { return true; }
    // Backends such as Vulkan may implement buffer_from_host_ptr (VK_EXT_external_memory_host) while leaving
    // props.caps.buffer_from_host_ptr false to avoid generic mmap weight imports; probe one aligned block.
    const size_t page = ssd::platform::page_size();
    const size_t probe_bytes = std::max<size_t>(page, work_alignment);
    const size_t pad = work_alignment > page ? work_alignment : 0;
    const size_t map_bytes = probe_bytes + pad;
    void * raw = ssd::platform::arena_reserve(map_bytes, nullptr, 0);
    if (!raw) { return false; }
    const uintptr_t aligned = (uintptr_t(raw) + work_alignment - 1) & ~(uintptr_t(work_alignment) - 1);
    void * mem = reinterpret_cast<void *>(aligned);
    bool ok = false;
    if (ssd::platform::arena_commit(mem, probe_bytes)) {
        ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(device, mem, probe_bytes, probe_bytes);
        if (buf) {
            ggml_backend_buffer_free(buf);
            ok = true;
        }
    }
    ssd::platform::arena_release(raw, map_bytes);
    return ok;
}

void * create_lane(const settings::snapshot *, const runtime_services * services, char * error, size_t error_size) noexcept {
    try {
        ggml_backend_dev_t device;
        {
            std::lock_guard<std::mutex> lock(devices_mutex);
            if (!services || services->gpu_device < 0 || size_t(services->gpu_device) >= devices.size()) {
                throw std::runtime_error("the GPU lane has no such device");
            }
            device = devices[size_t(services->gpu_device)];
        }
        auto created = std::make_unique<lane>();
        created->device = device;
        created->host = services->host;
        created->clock_us = services->clock_us;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        created->import_no_res = reg ? reinterpret_cast<lane::import_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_buffer_from_host_ptr")) : nullptr;
        created->weight_align = reg ? reinterpret_cast<lane::weight_align_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_weight_alignment")) : nullptr;
        created->decode_host_enabled = can_decode_host(device, created->import_no_res);
        // Its own backend: the lane's worker runs while the context's graph waits for the sink.
        created->backend = ggml_backend_dev_init(device, nullptr);
        if (!created->backend) { throw std::runtime_error("the GPU lane cannot open its device"); }
        created->tensor_alignment = ggml_backend_get_alignment(created->backend);
        return created.release();
    } catch (const std::exception & e) {
        report(error, error_size, e.what());
        return nullptr;
    }
}

// ---- The tier's tables: no residency across layers; decode host jobs run in place where supported.
void * tier_create(uint64_t, char * error, size_t error_size) { report(error, error_size, "the GPU lane starts from settings"); return nullptr; }
void tier_destroy(void * context) { delete self(context); }
int tier_begin(void *, uint64_t, uint64_t, int, char *, size_t) { return 0; }
int tier_declare(void * context, const ssd_expert_layout * layout, char * error, size_t error_size) {
    try { self(context)->declare(ssd::store::checked_layout(layout)); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
int tier_admit(void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; }
int tier_finish(void * context, float * contributions, size_t stride, char * error, size_t error_size) {
    return self(context)->decode_finish(contributions, stride, error, error_size);
}
int tier_cancel(void * context, char *, size_t) {
    auto & l = *self(context);
    l.drain();
    l.experts.clear();
    l.decode_live = false;
    l.decode_failure.clear();
    return 0;
}
const ssd_vram_tier_api tier_table = { 3, sizeof(ssd_vram_tier_api), tier_create, tier_destroy, tier_declare, tier_begin, tier_admit, tier_finish, tier_cancel };

int format_prepare(void * context, const ssd_vram_request * requests, int count, int * slots, char * error, size_t error_size) {
    return self(context)->decode_prepare(requests, count, slots, false, error, error_size);
}
int format_launch(void * context, const void * input, size_t input_bytes, const ssd_vram_activation * activation,
        char * error, size_t error_size) {
    return self(context)->decode_launch_one(input, input_bytes, activation, error, error_size);
}
int format_prepare_rows(void * context, const ssd_vram_request * requests, int count, int, int * slots,
        char * error, size_t error_size) {
    return self(context)->decode_prepare(requests, count, slots, true, error, error_size);
}
int format_launch_rows(void * context, const void * input, size_t input_stride, const int32_t * route_request,
        const int32_t * route_row, const float * route_weight, int routes, const ssd_vram_activation * activation,
        char * error, size_t error_size) {
    return self(context)->decode_launch_rows(input, input_stride, route_request, route_row, route_weight, routes,
        activation, error, error_size);
}
const ssd_vram_format_api format_table = { 5, sizeof(ssd_vram_format_api), format_prepare, format_launch,
    format_prepare_rows, format_launch_rows };

int prefill_prepare(void * context, const ssd_vram_request * requests, int count, int * slots, char * error, size_t error_size) {
    std::fill(slots, slots + count, -1);
    try { self(context)->prepare(requests, count); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
// The prepared layer's format runs here and its experts fit the pass's working memory; else the layer stays on the CPU.
int prefill_transient_available(void * context) {
    const auto & l = *self(context);
    return l.usable && l.pass_ready && l.work_slots[0].bytes >= l.min_prefill_slot_bytes(l.pass_tokens);
}
int prefill_launch(void * context, const void * input, size_t stride, const int32_t * route_request, const float * weights, int nslots, int ntokens,
        const ssd_vram_prefill_transient * transient, int count, const ssd_vram_prefill_launch * options, char * error, size_t error_size) {
    return self(context)->launch(input, stride, route_request, weights, nslots, ntokens, transient, count, options, error, error_size);
}
int prefill_finish(void * context, float * output, size_t stride, ssd_vram_prefill_stats * stats, char * error, size_t error_size) {
    return self(context)->finish(output, stride, stats, error, error_size);
}
int prefill_cold_active(void *) { return 0; }
int prefill_admit_cold(void *, const ssd_vram_request *, const void *, const void *, const void *, int * admitted, char * error, size_t error_size) {
    if (admitted) { *admitted = 0; }
    report(error, error_size, "retired");
    return 1;
}
void prefill_lane_info(void * context, ssd_vram_prefill_lane * out) {
    *out = {};
    out->engine = self(context)->usable ? SSD_VRAM_PREFILL_ENGINE_BATCHED : SSD_VRAM_PREFILL_ENGINE_NONE;
    out->vector_tokens = 1;
    out->in_place = 1;
    out->post_norm = 1;
}
// No slot table: nothing to seed.
int prefill_seed_routes(void *, const int32_t *, int, char *, size_t) { return 0; }
int prefill_seed_host(void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; }
int prefill_seed_wait(void *, int32_t, char *, size_t) { return 0; }
const ssd_vram_prefill_api prefill_table = { 12, sizeof(ssd_vram_prefill_api), prefill_prepare, prefill_transient_available, prefill_launch,
    prefill_finish, tier_cancel, prefill_cold_active, prefill_admit_cold, prefill_lane_info,
    prefill_seed_routes, prefill_seed_host, prefill_seed_wait };

int elastic_phase_complete(void * context, int decode, char *, size_t) {
    if (decode) { self(context)->drain(); self(context)->release_work(); }
    return 0;
}
int elastic_reserve_accumulate(void * context, int tokens, char *, size_t) {
    self(context)->reserve_pass(tokens, /*shrink=*/false);
    return 0;
}
// The formats are the declared layout's: nothing to take at load.
int elastic_reserve(void *, char *, size_t) { return 0; }
// The graph lane keeps no expert of its own: nothing to preload.
int elastic_preload_slots(void *, int * slots, char *, size_t) { *slots = 0; return 0; }
int elastic_preload(void *, const ssd_vram_request *, const void *, const void *, const void *, int * copied, char *, size_t) {
    *copied = 0;
    return 0;
}
// Reserve the lane's working memory during prompt graph reservation so unified-memory device working-set and host
// budget checks account for it alongside the main compute graph, and shrink oversized slots on smaller prefill_refit
// retries. The lane remains optional (a refusal leaves pass_ready = false and returns 0 so the CPU handles the pass).
int elastic_reserve_pass(void * context, int tokens, char *, size_t) {
    self(context)->reserve_pass(tokens, /*shrink=*/true);
    return 0;
}
const ssd_vram_elastic_api elastic_table = { 8, sizeof(ssd_vram_elastic_api), elastic_phase_complete, elastic_reserve_accumulate,
    elastic_reserve, elastic_preload_slots, elastic_preload, elastic_reserve_pass };

int host_available(void * context) {
    const auto & l = *self(context);
    return l.decode_host_enabled && l.decode_live && l.usable && l.decode_work_ready ? 1 : 0;
}
int host_launch(void * context, const ssd_vram_host_job * jobs, int count, int * accepted, char * error, size_t error_size) {
    return self(context)->decode_host_launch(jobs, count, accepted, error, error_size);
}
void host_costs(void * context, double * resident_us, double * host_us) {
    *resident_us = 0.0;
    auto & l = *self(context);
    if (!l.decode_host_enabled) { *host_us = 0.0; return; }
    std::lock_guard<std::mutex> lock(l.costs_mutex);
    const double base_expert = (l.decode_costs_measured && l.decode_expert_us > 0.0) ? l.decode_expert_us : l.decode_prior_expert_us();
    const double extra = (l.decode_live && l.decode_multi_row) ? l.decode_route_us * l.decode_layer_mean_extra_rows : 0.0;
    *host_us = base_expert + extra;
}
// Host memory the lane reads in place (the read ring, a RAM cache slot) for as long as it is registered: the backend's
// import for such memory where it has one (ggml_backend_ssd_dev_buffer_from_host_ptr: Metal maps it without a residency
// set), else buffer_from_host_ptr.
int host_register(void * context, const void * pointer, size_t bytes, char * error, size_t error_size) {
    auto & l = *self(context);
    if (!lane::device_has_memory(l.device, bytes)) {
        report(error, error_size, "device working set has no room for host import");
        return 1;
    }
    void * memory = const_cast<void *>(pointer);
    ggml_backend_buffer_t buffer = l.import_no_res ? l.import_no_res(l.device, memory, bytes, bytes)
                                                   : ggml_backend_dev_buffer_from_host_ptr(l.device, memory, bytes, bytes);
    if (!buffer) { report(error, error_size, "the device cannot read this memory in place"); return 1; }
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::upper_bound(l.imports.begin(), l.imports.end(), base,
        [](const char * p, const imported_range & r) { return p < r.base; });
    l.imports.insert(at, { base, bytes, buffer });
    return 0;
}
int host_unregister(void * context, const void * pointer, char *, size_t) {
    auto & l = *self(context);
    l.drain();
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::lower_bound(l.imports.begin(), l.imports.end(), base,
        [](const imported_range & r, const char * p) { return r.base < p; });
    if (at != l.imports.end() && at->base == base) {
        ggml_backend_buffer_free(at->buffer);
        l.imports.erase(at);
    }
    return 0;
}
void host_costs2(void * context, ssd_vram_host_costs * costs) {
    *costs = {};
    costs->vector_tokens = 1;
    costs->in_place = 1;
    auto & l = *self(context);
    costs->in_place_only = l.import_no_res != nullptr ? SSD_VRAM_IN_PLACE_PERSISTENT : SSD_VRAM_IN_PLACE_BOUNDED;
    if (l.decode_host_enabled) {
        std::lock_guard<std::mutex> lock(l.costs_mutex);
        costs->host_call_us = l.decode_costs_measured ? l.decode_call_us : 200.0;
        const double base_expert = (l.decode_costs_measured && l.decode_expert_us > 0.0) ? l.decode_expert_us : l.decode_prior_expert_us();
        const double extra = (l.decode_live && l.decode_multi_row) ? l.decode_route_us * l.decode_layer_mean_extra_rows : 0.0;
        costs->host_expert_us = base_expert + extra;
        return;
    }
    // Without a dedicated 1-token decode/vector host path, 1-token passes incur full batched prefill launch/sync
    // overhead and should remain on the CPU rather than reusing batched marginal per-expert time.
    costs->host_expert_us = 1e6;
}
const ssd_vram_host_api host_table = { 3, sizeof(ssd_vram_host_api), host_available, host_launch, host_costs, host_register, host_unregister, host_costs2 };

const settings_api settings_table = { 2, sizeof(settings_api), sizeof(runtime_services), create_lane };

// Whether the device's memory is the host's DRAM, which the host ledger then prices its buffers out of
// (shared-memory.h). The lane is no GPU tier either way: it holds no expert across layers.
bool device_is_unified(int ordinal) {
    ggml_backend_dev_t device;
    {
        std::lock_guard<std::mutex> lock(devices_mutex);
        if (ordinal < 0 || size_t(ordinal) >= devices.size()) { return false; }
        device = devices[size_t(ordinal)];
    }
    return shares_host_memory(device);
}
bool attach_services(ggml_backend_t, const runtime_services *, char *, size_t) noexcept { return true; }
void * no_stream(ggml_backend_t) { return nullptr; }

} // namespace

const provider_v1 * graph_lane_provider() {
    static const provider_v1 provider = {
        2, sizeof(provider_v1),
        &tier_table, nullptr, &format_table, &prefill_table, &elastic_table, nullptr,
        &host_table, nullptr, &settings_table, nullptr, nullptr,
        device_is_unified, device_ordinal, attach_services, no_stream,
    };
    return &provider;
}

}} // namespace ssd::gpu
