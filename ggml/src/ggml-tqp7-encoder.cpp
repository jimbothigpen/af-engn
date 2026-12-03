#include "ggml-tqp7-encoder.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-tqk6-lut.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <mutex>

#define TQP7_BEAM   16
#define TQP7_NSEP   256
#define TQP7_STEPS  64
#define TQP7_INF    1e30f

static float   lut_x[2048];
static float   lut_y[2048];
static float   lut_x2[2048];
static float   lut_y2[2048];
static uint16_t state_idx[32768];
static uint16_t idx_to_state[2048];
static std::once_flag tqp7_cb_once;

static void tqp7_cb_init() {
    for (uint32_t idx = 0; idx < 2048; ++idx) {
        lut_x[idx]  = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 0]);
        lut_y[idx]  = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 1]);
        lut_x2[idx] = lut_x[idx] * lut_x[idx];
        lut_y2[idx] = lut_y[idx] * lut_y[idx];
    }
    for (uint32_t s = 0; s < 32768; ++s) {
        const uint32_t idx = (s * 0x9e3779b1u) >> 21;
        state_idx[s] = (uint16_t) idx;
        idx_to_state[idx] = (uint16_t) s;
    }
}

struct tqp7_node {
    float cost;
    uint16_t state;
};

static void tqp7_encode_block(const float * x, const float * imatrix, block_tqp7 * y) {
    std::call_once(tqp7_cb_once, tqp7_cb_init);

    float  xs[QK_TQP];
    double w[QK_TQP];
    double sw = 0.0;
    for (int j = 0; j < QK_TQP; ++j) {
        xs[j] = isfinite(x[j]) ? x[j] : 0.0f;
        double wj = 1.0;
        if (imatrix) {
            const double v = (double)imatrix[j];
            if (isfinite(v) && v > 0.0) {
                wj = v;
            }
        }
        w[j] = wj;
        sw  += wj;
    }
    const double wnorm = (double)QK_TQP / sw;
    float wf[QK_TQP];
    for (int j = 0; j < QK_TQP; ++j) {
        wf[j] = (float)(w[j] * wnorm);
    }

    double e2 = 0.0;
    for (int j = 0; j < QK_TQP; ++j) {
        e2 += (double)wf[j] * (double)xs[j] * (double)xs[j];
    }
    memset(y, 0, sizeof(*y));
    if (!(e2 > 0.0) || !isfinite(e2)) {
        return;
    }

    double d0 = sqrt(e2 / (double)QK_TQP) / 1.0722;
    if (d0 > 65504.0) {
        d0 = 65504.0;
    }
    if (d0 < 6.103515625e-5) {
        d0 = 6.103515625e-5;
    }
    const float d_init = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16((float)d0));
    const float invd   = 1.0f / d_init;

    float tx[QK_TQP];
    for (int j = 0; j < QK_TQP; ++j) {
        float v = xs[j] * invd;
        if (v >  1.0e4f) v =  1.0e4f;
        if (v < -1.0e4f) v = -1.0e4f;
        tx[j] = v;
    }

    // Pick sep0: minimize weighted quadratic error wf[0]*lut_x2[idx] + wf[1]*lut_y2[idx] - 2*wf[0]*tx[0]*lut_x[idx] - 2*wf[1]*tx[1]*lut_y[idx] over idx in 0..2047 (strict less tie-break), set sep0 = idx_to_state[best_idx] >> 5.
    int best_idx = 0;
    float best_err = wf[0]*lut_x2[0] + wf[1]*lut_y2[0] - 2.0f*wf[0]*tx[0]*lut_x[0] - 2.0f*wf[1]*tx[1]*lut_y[0];
    for (int idx = 1; idx < 2048; ++idx) {
        float err = wf[0]*lut_x2[idx] + wf[1]*lut_y2[idx] - 2.0f*wf[0]*tx[0]*lut_x[idx] - 2.0f*wf[1]*tx[1]*lut_y[idx];
        if (err < best_err) {
            best_err = err;
            best_idx = idx;
        }
    }
    uint16_t sep0 = idx_to_state[best_idx] >> 7;

    static thread_local tqp7_node cur[TQP7_NSEP];
    static thread_local tqp7_node nxt[TQP7_NSEP];
    static thread_local float best_cost[TQP7_NSEP];
    static thread_local uint16_t prev_sep_tbl[TQP7_STEPS][TQP7_NSEP];
    static thread_local uint8_t  prev_hi5_tbl[TQP7_STEPS][TQP7_NSEP];

    for (int i = 0; i < TQP7_NSEP; ++i) {
        best_cost[i] = TQP7_INF;
    }

    cur[0] = {0.0f, sep0};
    int ncur = 1;

    for (int k = 0; k < TQP7_STEPS; ++k) {
        const int t = 63 - k;
        const float w0 = wf[2*t];
        const float w1 = wf[2*t + 1];
        const float a0 = -2.0f * w0 * tx[2*t];
        const float a1 = -2.0f * w1 * tx[2*t + 1];

        // Track touched ns indices to reset best_cost efficiently
        static thread_local int touched_ns[TQP7_NSEP];
        int ntouched = 0;

        for (int i = 0; i < ncur; ++i) {
            const float cp = cur[i].cost;
            const uint16_t psep = cur[i].state;

            int hi_start = 0;
            int hi_end = 127;
            if (k == 62) {
hi_start = (sep0 & 1) << 6;
hi_end = hi_start + 63;
} else if (k == 63) {
hi_start = sep0 >> 1;
hi_end = hi_start;
}
for (int hi5 = hi_start; hi5 <= hi_end; ++hi5) {
                uint32_t s = ((uint32_t)hi5 << 8) | psep;
                uint16_t ns = (uint16_t)(((uint32_t)hi5 << 1) | (psep >> 7));
                uint32_t idx = state_idx[s];
                float tot = cp + w0*lut_x2[idx] + w1*lut_y2[idx] + a0*lut_x[idx] + a1*lut_y[idx];

                if (tot < best_cost[ns]) {
                    if (best_cost[ns] >= TQP7_INF * 0.5f) {
                        touched_ns[ntouched++] = ns;
                    }
                    best_cost[ns] = tot;
                    prev_sep_tbl[k][ns] = psep;
                    prev_hi5_tbl[k][ns] = (uint8_t)hi5;
                }
            }
        }

        int nnxt = 0;
        for (int i = 0; i < ntouched; ++i) {
            int ns = touched_ns[i];
            nxt[nnxt++] = {best_cost[ns], (uint16_t)ns};
        }

        if (nnxt > TQP7_BEAM) {
            std::nth_element(nxt, nxt + TQP7_BEAM, nxt + nnxt, [](const tqp7_node & a, const tqp7_node & b) {
                return (a.cost < b.cost) || (a.cost == b.cost && a.state < b.state);
            });
            nnxt = TQP7_BEAM;
        }

        for (int i = 0; i < ntouched; ++i) {
            best_cost[touched_ns[i]] = TQP7_INF;
        }

        for (int i = 0; i < nnxt; ++i) {
            cur[i] = nxt[i];
        }
        ncur = nnxt;
    }

    uint16_t states[TQP7_STEPS];
    uint16_t ns = sep0;
    for (int k = TQP7_STEPS - 1; k >= 0; --k) {
        uint16_t psep = prev_sep_tbl[k][ns];
        uint8_t hi5 = prev_hi5_tbl[k][ns];
        states[k] = (uint16_t)(((uint32_t)hi5 << 8) | psep);
        ns = psep;
    }
    assert(ns == sep0);

    double num = 0.0;
    double den = 0.0;
    for (int k = 0; k < TQP7_STEPS; ++k) {
        const int t = 63 - k;
        const uint32_t s = states[k];
        const uint32_t idx = state_idx[s];
        const double w0 = (double)wf[2*t];
        const double w1 = (double)wf[2*t + 1];
        num += w0 * (double)xs[2*t] * (double)lut_x[idx] + w1 * (double)xs[2*t + 1] * (double)lut_y[idx];
        den += w0 * (double)lut_x2[idx] + w1 * (double)lut_y2[idx];
    }
    double d_ref = den > 0.0 ? num / den : 0.0;
    if (d_ref >  65504.0) d_ref =  65504.0;
    if (d_ref < -65504.0) d_ref = -65504.0;
    y->d = GGML_FP32_TO_FP16((float)d_ref);

    memset(y->qs, 0, sizeof(y->qs));
    for (int k = 0; k < TQP7_STEPS; ++k) {
        uint32_t sym = states[k] & 127u;
        int bit = 7 * k;
        int bi = bit >> 3;
        int sh = bit & 7;
        y->qs[bi] |= (uint8_t)(sym << sh);
        if (sh > 1) {
            y->qs[bi + 1] |= (uint8_t)(sym >> (8 - sh));
        }
    }
}

void quantize_row_tqp7_ref(const float * x, void * vy, int64_t k) {
    assert(k % QK_TQP == 0);
    const int64_t nb = k / QK_TQP;
    block_tqp7 * y = (block_tqp7 *)vy;
    for (int64_t i = 0; i < nb; ++i) {
        tqp7_encode_block(x + i*QK_TQP, nullptr, y + i);
    }
}

size_t ggml_quantize_tqp7_scalar(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    const int64_t nb = n_per_row / QK_TQP;
    const size_t row_size = (size_t)nb * sizeof(block_tqp7);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrows; ++row) {
        block_tqp7 * y = (block_tqp7 *)qrow;
        for (int64_t i = 0; i < nb; ++i) {
            tqp7_encode_block(src + i*QK_TQP, imatrix ? imatrix + i*QK_TQP : nullptr, y + i);
        }
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrows * row_size;
}
