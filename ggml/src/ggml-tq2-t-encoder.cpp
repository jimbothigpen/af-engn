#include "ggml-tq2-t-encoder.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-tqk6-lut.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <mutex>

#define TQ2_T_NSEP   128
#define TQ2_T_NSTATE 32768
#define TQ2_T_STEPS  32
#define TQ2_T_INF    1e30f

static float tq2_t_cb[TQ2_T_NSTATE][4];
static float tq2_t_cb_sq[TQ2_T_NSTATE][4];
static std::once_flag tq2_t_cb_once;

static void tq2_t_cb_init() {
for (uint32_t s = 0; s < TQ2_T_NSTATE; ++s) {
const uint32_t z    = s * 0x9e3779b1u;
const uint32_t idx0 = z >> 21;
const uint32_t idx1 = (z >> 10) & 2047u;
tq2_t_cb[s][0] = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx0 + 0]);
tq2_t_cb[s][1] = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx0 + 1]);
tq2_t_cb[s][2] = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx1 + 0]);
tq2_t_cb[s][3] = GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx1 + 1]);
for (int m = 0; m < 4; ++m) {
tq2_t_cb_sq[s][m] = tq2_t_cb[s][m] * tq2_t_cb[s][m];
}
}
}

static void tq2_t_encode_block(const float * x, const float * imatrix, block_tq2_t * y) {
std::call_once(tq2_t_cb_once, tq2_t_cb_init);

float  xs[QK_TQ2_T];
double w[QK_TQ2_T];
double sw = 0.0;
for (int j = 0; j < QK_TQ2_T; ++j) {
xs[j] = isfinite(x[j]) ? x[j] : 0.0f;
double wj = 1.0;
if (imatrix) {
const double v = (double) imatrix[j];
if (isfinite(v) && v > 0.0) {
wj = v;
}
}
w[j] = wj;
sw  += wj;
}
const double wnorm = (double) QK_TQ2_T / sw;
float wf[QK_TQ2_T];
for (int j = 0; j < QK_TQ2_T; ++j) {
wf[j] = (float) (w[j] * wnorm);
}

double e2 = 0.0;
for (int j = 0; j < QK_TQ2_T; ++j) {
e2 += (double) wf[j] * (double) xs[j] * (double) xs[j];
}
memset(y, 0, sizeof(*y));
if (!(e2 > 0.0) || !isfinite(e2)) {
return;
}

double d0 = sqrt(e2 / (double) QK_TQ2_T) / 1.0722;
if (d0 > 65504.0) {
d0 = 65504.0;
}
if (d0 < 6.103515625e-5) {
d0 = 6.103515625e-5;
}
const float d_init = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16((float) d0));
const float invd   = 1.0f / d_init;

float tx[QK_TQ2_T];
for (int j = 0; j < QK_TQ2_T; ++j) {
float v = xs[j] * invd;
if (v >  1.0e4f) v =  1.0e4f;
if (v < -1.0e4f) v = -1.0e4f;
tx[j] = v;
}

static thread_local float   cost[TQ2_T_NSEP];
static thread_local float   ncost[TQ2_T_NSEP];
static thread_local uint8_t prev_p[TQ2_T_STEPS][TQ2_T_NSEP];
static thread_local uint8_t prev_b[TQ2_T_STEPS][TQ2_T_NSEP];

float a[TQ2_T_STEPS][4];
float wk[TQ2_T_STEPS][4];
for (int t = 0; t < TQ2_T_STEPS; ++t) {
for (int m = 0; m < 4; ++m) {
wk[t][m] = wf[4*t + m];
a[t][m]  = -2.0f * wf[4*t + m] * tx[4*t + m];
}
}

for (int i = 0; i < TQ2_T_NSEP; ++i) {
cost[i] = 0.0f;
}
for (int t = 0; t < TQ2_T_STEPS; ++t) {
const float * at = a[t];
const float * wq = wk[t];
for (int ns = 0; ns < TQ2_T_NSEP; ++ns) {
float best = TQ2_T_INF;
for (int h = 0; h < 2; ++h) {
const int b = ns | (h << 7);
for (int p = 0; p < TQ2_T_NSEP; ++p) {
const int s = (p << 8) | b;
const float e = wq[0]*tq2_t_cb_sq[s][0] + wq[1]*tq2_t_cb_sq[s][1] + wq[2]*tq2_t_cb_sq[s][2] + wq[3]*tq2_t_cb_sq[s][3]
+ at[0]*tq2_t_cb[s][0] + at[1]*tq2_t_cb[s][1] + at[2]*tq2_t_cb[s][2] + at[3]*tq2_t_cb[s][3];
const float tot = cost[p] + e;
if (tot < best) {
best = tot;
}
}
}
ncost[ns] = best;
}
memcpy(cost, ncost, sizeof(cost));
}
int sep0 = 0;
for (int i = 1; i < TQ2_T_NSEP; ++i) {
if (cost[i] < cost[sep0]) {
sep0 = i;
}
}

for (int i = 0; i < TQ2_T_NSEP; ++i) {
cost[i] = TQ2_T_INF;
}
cost[sep0] = 0.0f;
for (int t = 0; t < TQ2_T_STEPS; ++t) {
const float * at = a[t];
const float * wq = wk[t];
for (int ns = 0; ns < TQ2_T_NSEP; ++ns) {
float best = TQ2_T_INF;
for (int h = 0; h < 2; ++h) {
const int b = ns | (h << 7);
for (int p = 0; p < TQ2_T_NSEP; ++p) {
const float cp = cost[p];
if (cp >= TQ2_T_INF * 0.5f) {
continue;
}
const int s = (p << 8) | b;
const float e = wq[0]*tq2_t_cb_sq[s][0] + wq[1]*tq2_t_cb_sq[s][1] + wq[2]*tq2_t_cb_sq[s][2] + wq[3]*tq2_t_cb_sq[s][3]
+ at[0]*tq2_t_cb[s][0] + at[1]*tq2_t_cb[s][1] + at[2]*tq2_t_cb[s][2] + at[3]*tq2_t_cb[s][3];
const float tot = cp + e;
if (tot < best) {
best = tot;
prev_p[t][ns] = (uint8_t) p;
prev_b[t][ns] = (uint8_t) b;
}
}
}
ncost[ns] = best;
}
memcpy(cost, ncost, sizeof(cost));
}

uint16_t states[TQ2_T_STEPS];
int ns = sep0;
for (int t = TQ2_T_STEPS - 1; t >= 0; --t) {
const uint8_t b = prev_b[t][ns];
const uint8_t p = prev_p[t][ns];
y->qs[t] = b;
states[t] = (uint16_t) ((p << 8) | b);
ns = p;
}
assert(ns == sep0);

double num = 0.0;
double den = 0.0;
for (int t = 0; t < TQ2_T_STEPS; ++t) {
const int s = states[t];
for (int m = 0; m < 4; ++m) {
const double wm = (double) wk[t][m];
num += wm * (double) xs[4*t + m] * (double) tq2_t_cb[s][m];
den += wm * (double) tq2_t_cb_sq[s][m];
}
}
double d_ref = den > 0.0 ? num / den : 0.0;
if (d_ref >  65504.0) d_ref =  65504.0;
if (d_ref < -65504.0) d_ref = -65504.0;
y->d = GGML_FP32_TO_FP16((float) d_ref);
}

void quantize_row_tq2_t_ref(const float * x, void * vy, int64_t k) {
assert(k % QK_TQ2_T == 0);
const int64_t nb = k / QK_TQ2_T;
block_tq2_t * y = (block_tq2_t *) vy;
for (int64_t i = 0; i < nb; ++i) {
tq2_t_encode_block(x + i*QK_TQ2_T, nullptr, y + i);
}
}

size_t ggml_quantize_tq2_t_scalar(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
const int64_t nb = n_per_row / QK_TQ2_T;
const size_t row_size = (size_t) nb * sizeof(block_tq2_t);
char * qrow = (char *) dst;
for (int64_t row = 0; row < nrows; ++row) {
block_tq2_t * y = (block_tq2_t *) qrow;
for (int64_t i = 0; i < nb; ++i) {
tq2_t_encode_block(src + i*QK_TQ2_T, imatrix ? imatrix + i*QK_TQ2_T : nullptr, y + i);
}
src  += n_per_row;
qrow += row_size;
}
return (size_t) nrows * row_size;
}
