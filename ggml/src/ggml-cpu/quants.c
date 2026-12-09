#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "ggml-tqk6-lut.h"
#include "quants.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void ggml_vec_dot_iq4_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    static const int8_t values[32] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        -123, -100, -79, -61, -45, -31, -18, -6, 5, 17, 29, 42, 57, 73, 93, 117,
    };
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(nrc);
    const block_iq4_k * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;
    float sum = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        int32_t isum = 0;
        for (int group = 0; group < 8; ++group) {
            const int high = (x[i].scales_h[group / 2] >> (4 * (group % 2))) & 15;
            for (int half = 0; half < 2; ++half) {
                const int low = (x[i].scales_l[group] >> (4 * half)) & 15;
                const int scale = (low | (((high >> (2 * half)) & 3) << 4)) - 32;
                const int table = ((x[i].extra >> (2 * group + half)) & 1) * 16;
                for (int lane = 0; lane < 16; ++lane) {
                    const int code = (x[i].qs[16 * group + lane] >> (4 * half)) & 15;
                    isum += scale * values[table + code] * y[i].qs[32 * group + 16 * half + lane];
                }
            }
        }
        sum += (GGML_FP16_TO_FP32(x[i].d) * y[i].d) * isum;
    }
    *s = sum;
}

void ggml_vec_dot_iq2_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq2nl_values[8] = { -31, -13, 1, 17, -26, -8, 6, 22 };
assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);
const block_iq2_k * GGML_RESTRICT x = vx;
const block_q8_K * GGML_RESTRICT y = vy;
float sum = 0.0f;
for (int i = 0; i < n / QK_K; ++i) {
float d   = GGML_FP16_TO_FP32(x[i].d);
float dy  = y[i].d;
float isum = 0.0f;
const uint8_t * qs = x[i].qs;
uint16_t extra = x[i].extra;
int shift = 0;
for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
const int s1 = (x[i].scales[ib32] & 0xf) - 8;
const int s2 = (x[i].scales[ib32] >> 4) - 8;
const int8_t * values1 = extra & 1 ? iq2nl_values + 4 : iq2nl_values;
const int8_t * values2 = extra & 2 ? iq2nl_values + 4 : iq2nl_values;
extra >>= 2;
for (int j = 0; j < 16; ++j) {
int c1 = (qs[j + 0]  >> shift) & 3;
int c2 = (qs[j + 16] >> shift) & 3;
isum += d*dy * ( (float)s1*values1[c1]*y[i].qs[32*ib32 + j] +
                 (float)s2*values2[c2]*y[i].qs[32*ib32 + 16 + j] );
}
shift += 2;
if (shift == 8) { qs += 32; shift = 0; }
}
sum += isum;
}
*s = sum;
}

void ggml_vec_dot_iq5_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    static const int8_t iq5nl_values[64] = {
        -126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6, -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121,
        -124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28, -22, -16, -10, -4,  1, 7, 13, 19, 25, 31, 38, 45, 53, 61, 70, 79, 89, 99, 111, 123,
    };
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(nrc);
    const block_iq5_k * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;
    float sum = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        float d   = GGML_FP16_TO_FP32(x[i].d);
        float dy  = y[i].d;
        float isum = 0.0f;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * sl = x[i].scales_l;
        const uint8_t * sh = x[i].scales_h;
        uint16_t extra = x[i].extra;
        int shift = 0;
        for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
            float dl1 = d * (((sl[2*ib64+0] & 0xf) | ((sh[ib64] << 4) & 0x30)) - 32);
            float dl2 = d * (((sl[2*ib64+0] >>  4) | ((sh[ib64] << 2) & 0x30)) - 32);
            float dl3 = d * (((sl[2*ib64+1] & 0xf) | ((sh[ib64] >> 0) & 0x30)) - 32);
            float dl4 = d * (((sl[2*ib64+1] >>  4) | ((sh[ib64] >> 2) & 0x30)) - 32);
            const int8_t * values1 = iq5nl_values + ((extra & 1) << 5);
            const int8_t * values2 = iq5nl_values + ((extra & 2) << 4);
            const int8_t * values3 = iq5nl_values + ((extra & 4) << 3);
            const int8_t * values4 = iq5nl_values + ((extra & 8) << 2);
            const int8_t * yq = y[i].qs + 64*ib64;
            for (int j = 0; j < 16; ++j) {
                int c1 = (qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 1) << 4);
                int c2 = (qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 1) << 4);
                int c3 = (qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 2) << 3);
                int c4 = (qs[j+16] >>  4) | (((qh[j+16] >> shift) & 2) << 3);
                isum += dy * ( dl1 * values1[c1] * yq[j+ 0] +
                               dl2 * values2[c2] * yq[j+16] +
                               dl3 * values3[c3] * yq[j+32] +
                               dl4 * values4[c4] * yq[j+48] );
            }
            qs += 32;
            extra >>= 4;
            shift += 2;
            if (shift == 8) { qh += 32; shift = 0; }
        }
        sum += isum;
    }
    *s = sum;
}

void ggml_vec_dot_iq6_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    static const int8_t iq6nl_values[128] = {
        -127, -121, -115, -109, -104,  -98,  -93,  -88,  -84,  -79,  -74,  -70,  -66,  -62,  -58,  -54,
         -51,  -47,  -44,  -40,  -37,  -34,  -31,  -28,  -25,  -22,  -19,  -16,  -13,  -11,   -8,   -5,
          -2,    0,    3,    6,    9,   12,   14,   17,   20,   23,   27,   30,   33,   36,   40,   44,
          47,   51,   55,   59,   63,   68,   72,   77,   82,   87,   92,   98,  103,  109,  115,  121,
        -126, -120, -114, -108, -103,  -97,  -92,  -87,  -83,  -78,  -73,  -69,  -65,  -61,  -57,  -53,
         -50,  -46,  -43,  -39,  -36,  -33,  -30,  -27,  -24,  -21,  -18,  -15,  -12,  -10,   -7,   -4,
          -1,    1,    4,    7,   10,   13,   15,   18,   21,   24,   28,   31,   34,   37,   41,   45,
          48,   52,   56,   60,   64,   69,   73,   78,   83,   88,   93,   99,  104,  110,  116,  122,
    };
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(nrc);
    const block_iq6_k * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;
    float sum = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        float d   = GGML_FP16_TO_FP32(x[i].d);
        float dy  = y[i].d;
        float isum = 0.0f;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sl = x[i].scales;
        uint16_t extra = x[i].extra;
        int shift = 0;
        for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
            float dl1 = d * sl[4*ib64 + 0];
            float dl2 = d * sl[4*ib64 + 1];
            float dl3 = d * sl[4*ib64 + 2];
            float dl4 = d * sl[4*ib64 + 3];
            const int8_t * values1 = iq6nl_values + ((extra & 1) ? 64 : 0);
            const int8_t * values2 = iq6nl_values + ((extra & 2) ? 64 : 0);
            const int8_t * values3 = iq6nl_values + ((extra & 4) ? 64 : 0);
            const int8_t * values4 = iq6nl_values + ((extra & 8) ? 64 : 0);
            const int8_t * yq = y[i].qs + 64*ib64;
            for (int j = 0; j < 16; ++j) {
                int c1 = (qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 0x03) << 4);
                int c2 = (qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 0x03) << 4);
                int c3 = (qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 0x0c) << 2);
                int c4 = (qs[j+16] >>  4) | (((qh[j+16] >> shift) & 0x0c) << 2);
                isum += dy * ( dl1 * values1[c1] * yq[j+ 0] +
                               dl2 * values2[c2] * yq[j+16] +
                               dl3 * values3[c3] * yq[j+32] +
                               dl4 * values4[c4] * yq[j+48] );
            }
            qs += 32;
            extra >>= 4;
            shift += 4;
            if (shift == 8) { qh += 32; shift = 0; }
        }
        sum += isum;
    }
    *s = sum;
}

void ggml_vec_dot_iq2_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq2nl_values[8] = { -31, -13, 1, 17, -26, -8, 6, 22 };
assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);
// IQ2_KS rows are prefixed with a 2-byte ggml_half d (row_meta_size = 2).
// vx points at the row start: [ggml_half d][block_iq2_ks x nb]
const ggml_half * dptr = (const ggml_half *)vx;
const float d = GGML_FP16_TO_FP32(*dptr);
const block_iq2_ks * x = (const block_iq2_ks *)(dptr + 1);
const block_q8_K   * y = (const block_q8_K *)vy;
const int nb = n / QK_K;
float sumf = 0.0f;
for (int i = 0; i < nb; i++) {
    const uint8_t * qs = x[i].qs;
    const int8_t  * q8 = y[i].qs;
    uint16_t extra = x[i].extra;
    int sumi = 0;
    for (int ib128 = 0; ib128 < QK_K/128; ++ib128) {
        int d1 = (((x[i].scales[2*ib128+0] & 0xf) | ((extra >> 4) & 0x10)) - 16);
        int d2 = (((x[i].scales[2*ib128+0] >>  4) | ((extra >> 5) & 0x10)) - 16);
        int d3 = (((x[i].scales[2*ib128+1] & 0xf) | ((extra >> 6) & 0x10)) - 16);
        int d4 = (((x[i].scales[2*ib128+1] >>  4) | ((extra >> 7) & 0x10)) - 16);
        const int8_t * values1 = extra & 1 ? iq2nl_values + 4 : iq2nl_values;
        const int8_t * values2 = extra & 2 ? iq2nl_values + 4 : iq2nl_values;
        const int8_t * values3 = extra & 4 ? iq2nl_values + 4 : iq2nl_values;
        const int8_t * values4 = extra & 8 ? iq2nl_values + 4 : iq2nl_values;
        extra >>= 4;
        int sumi1 = 0, sumi2 = 0, sumi3 = 0, sumi4 = 0;
        for (int j = 0; j < 32; ++j) {
            sumi1 += q8[j +  0] * values1[(qs[j] >> 0) & 3];
            sumi2 += q8[j + 32] * values2[(qs[j] >> 2) & 3];
            sumi3 += q8[j + 64] * values3[(qs[j] >> 4) & 3];
            sumi4 += q8[j + 96] * values4[(qs[j] >> 6) & 3];
        }
        sumi += d1*sumi1 + d2*sumi2 + d3*sumi3 + d4*sumi4;
        q8 += 128;
        qs +=  32;
    }
    sumf += y[i].d * sumi;
}
*s = d * sumf;
}

void ggml_vec_dot_iq3_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq3nl_values[16] = {
-63, -40, -23, -10,  1, 13, 28, 47,
-59, -36, -19,  -6,  5, 17, 32, 51
};
assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);
// IQ3_KS rows are prefixed with a 2-byte ggml_half d (row_meta_size = 2).
// vx points at the row start: [ggml_half d][block_iq3_ks x nb]
const ggml_half * dptr = (const ggml_half *)vx;
const float d = GGML_FP16_TO_FP32(*dptr);
const block_iq3_ks * x = (const block_iq3_ks *)(dptr + 1);
const block_q8_K   * y = (const block_q8_K *)vy;
const int nb = n / QK_K;
float sumf = 0.0f;
for (int i = 0; i < nb; i++) {
const uint8_t * qs = x[i].qs;
const uint8_t * qh = x[i].qh;
const int8_t  * q8 = y[i].qs;
uint16_t extra = x[i].extra;
int sumi = 0;
for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
int sg = ib32 / 4;
int sn = ib32 % 4;
int ls = ((x[i].scales[sn] >> 4*sg) & 0xf) | (((extra >> ib32) & 1) << 4);
const int8_t * values = ((extra >> (8 + ib32)) & 1) ? iq3nl_values + 8 : iq3nl_values;
int sumi32 = 0;
for (int j = 0; j < 32; ++j) {
int c = ((qs[j] >> 2*sn) & 3) | (((qh[j] >> ib32) & 1) << 2);
sumi32 += q8[j] * values[c];
}
sumi += (ls - 16) * sumi32;
q8 += 32;
if (sn == 3) qs += 32;
}
sumf += y[i].d * sumi;
}
*s = d * sumf;
}

void ggml_vec_dot_iq4_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq4k_values[32] = {
-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
-123, -100, -79, -61, -45, -31, -18,  -6, 5, 17, 29, 42, 57, 73, 93, 117,
};
assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);
// IQ4_KS rows are prefixed with a 4-byte float d (row_meta_size = 4).
// vx points at the row start: [float d][block_iq4_ks x nb]
float d;
memcpy(&d, vx, sizeof(d));
const block_iq4_ks * x = (const block_iq4_ks *)((const char *)vx + sizeof(d));
const block_q8_K   * y = (const block_q8_K *)vy;
const int nb = n / QK_K;
float sumf = 0.0f;
for (int i = 0; i < nb; i++) {
const uint8_t * qs = x[i].qs;
const int8_t  * q8 = y[i].qs;
for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
const uint8_t scale = x[i].scales[ib32];
const float dl = d * y[i].d * ((int)(scale & 254) - 127);
const int8_t * values = iq4k_values + ((scale & 1) << 4);
int32_t sumi = 0;
for (int j = 0; j < 16; ++j) {
sumi += q8[j]      * values[qs[j] & 0xf];
sumi += q8[j + 16] * values[qs[j] >> 4];
}
sumf += dl * sumi;
q8 += 32;
qs += 16;
}
}
*s = sumf;
}

void ggml_vec_dot_iq4_kss_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    static const int8_t iq4k_values[32] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        -123, -100, -79, -61, -45, -31, -18,  -6, 5, 17, 29, 42, 57, 73, 93, 117,
    };

    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(nrc);

    float d;
    memcpy(&d, vx, sizeof(d));
    const block_iq4_kss * x = (const block_iq4_kss *) ((const char *) vx + sizeof(d));
    const block_q8_K * y = (const block_q8_K *) vy;

    float sumf = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        for (int g = 0; g < QK_K / 32; ++g) {
            uint16_t words[8];
            uint8_t aux[16];
            uint8_t ls = 0;
            const uint8_t * group = (const uint8_t *) x[i].qs + 16*g;

            for (int lane = 0; lane < 8; ++lane) {
                memcpy(&words[lane], group + 2*lane, sizeof(words[lane]));
                ls |= (words[lane] & 1) << lane;
                words[lane] &= 0xfffe;
                words[lane] ^= words[lane] >> 1;
                memcpy(aux + 2*lane, &words[lane], sizeof(words[lane]));
            }

            const float dl = d * y[i].d * ((int) (ls & 254) - 127);
            const int8_t * values = iq4k_values + ((ls & 1) << 4);
            const int8_t * q8 = y[i].qs + 32*g;
            int32_t sumi = 0;

            for (int j = 0; j < 16; ++j) {
                sumi += q8[j]      * values[aux[j] & 0xf];
                sumi += q8[j + 16] * values[aux[j] >> 4];
            }
            sumf += dl * sumi;
        }
    }

    *s = sumf;
}

void ggml_vec_dot_iq5_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq5nl_values[64] = {
-126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
-1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121,
-124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28, -22, -16, -10, -4,
1, 7, 13, 19, 25, 31, 38, 45, 53, 61, 70, 79, 89, 99, 111, 123,
};

assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);

// IQ5_KS rows are prefixed with a 4-byte float d (row_meta_size = 4).
// vx points at the row start: [float d][block_iq5_ks x nb]
float d;
memcpy(&d, vx, sizeof(d));
const block_iq5_ks * x = (const block_iq5_ks *)((const char *)vx + sizeof(d));
const block_q8_K   * y = (const block_q8_K *)vy;
const int nb = n / QK_K;

float sumf = 0.0f;
for (int i = 0; i < nb; i++) {
const uint8_t * qs = x[i].qs;
const uint8_t * qh = x[i].qh;
for (int g = 0; g < QK_K/64; ++g) {
for (int h = 0; h < 2; ++h) {
const uint8_t scale = x[i].scales[2*g + h];
const float dl = d * y[i].d * ((int)(scale & 254) - 127);
const int8_t * values = iq5nl_values + ((scale & 1) << 5);
const int8_t * q8 = y[i].qs + 64*g + 32*h;
int32_t sumi = 0;
for (int j = 0; j < 32; ++j) {
const int code = ((qs[32*g + j] >> (4*h)) & 15) |
(((qh[j] >> (2*g + h)) & 1) << 4);
sumi += q8[j] * values[code];
}
sumf += dl * sumi;
}
}
}

*s = sumf;
}

void ggml_vec_dot_iq1_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    static const int8_t scales[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    assert(n % QK_K == 0 && nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    float d;
    memcpy(&d, vx, sizeof(d));
    const block_iq1_kt * x = (const block_iq1_kt *)((const char *)vx + sizeof(d));
    const block_q8_K * y = (const block_q8_K *)vy;
    float sum = 0;
    for (int b = 0; b < n / QK_K; ++b) {
        for (int ib = 0; ib < 8; ++ib) {
            int32_t dot = 0;
            for (int ig = 0; ig < 4; ++ig) {
                const int j = 4*ib + ig;
                uint32_t index = x[b].ql[j] | (((x[b].qh[j%16] >> (4*(j/16))) & 15) << 8) |
                                 (((x[b].sh[ib] >> (4+ig)) & 1) << 12);
                uint32_t state = index + 4096;
                for (int k = 0; k < 8; ++k) {
                    state *= 0xCBAC1FEDu;
                    const uint32_t bits = state & 0x3f3f3f3fu;
                    const int q = (int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126;
                    dot += q*y[b].qs[32*ib+8*ig+k];
                }
            }
            sum += (d*scales[x[b].sh[ib]&15])*y[b].d*dot;
        }
    }
    *s = sum;
}

void ggml_vec_dot_iq2_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t scales[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
assert(n % QK_K == 0 && nrc == 1);
UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
float d;
memcpy(&d, vx, sizeof(d));
const block_iq2_kt * x = (const block_iq2_kt *)((const char *)vx + sizeof(d));
const block_q8_K * y = (const block_q8_K *)vy;
float sum = 0;
for (int b = 0; b < n / QK_K; ++b) {
const uint16_t * ql = (const uint16_t *)x[b].ql;
const uint16_t * qh = ql + 4*4;
for (int ib = 0; ib < 4; ++ib) {
const float sl = d * scales[x[b].scales[ib] & 0xf] * 1.05f * y[b].d;
const float sh = d * scales[x[b].scales[ib] >> 4] * 1.05f * y[b].d;
for (int ig = 0; ig < 4; ++ig) {
uint32_t state = ql[ig] + 4096;
for (int k = 0; k < 8; ++k) {
state *= 0xCBAC1FEDu;
const uint32_t bits = state & 0x3f3f3f3fu;
const int q = (int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126;
sum += sl * q * y[b].qs[32*ib + 8*ig + k];
}
state = qh[ig] + 4096;
for (int k = 0; k < 8; ++k) {
state *= 0xCBAC1FEDu;
const uint32_t bits = state & 0x3f3f3f3fu;
const int q = (int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126;
sum += sh * q * y[b].qs[32*ib + 128 + 8*ig + k];
}
}
ql += 4;
qh += 4;
}
}
*s = sum;
}

void ggml_vec_dot_iq4_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0 && nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    float d;
    memcpy(&d, vx, sizeof(d));
    d *= 1.0f;
    const block_iq4_kt * x = (const block_iq4_kt *)((const char *)vx + sizeof(d));
    const block_q8_K * y = (const block_q8_K *)vy;
    float sum = 0;
    for (int b = 0; b < n / QK_K; ++b) {
        const uint32_t * shb = x[b].qs;
        const uint8_t  * ql  = (const uint8_t *)(shb + 8);
        const uint8_t  * qh  = ql + 64;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t sh = shb[ib];
            const uint32_t offset = (sh & 1) ? 4096u + 32768u : 4096u;
            const int ls = (int)((sh & 0xff) >> 1) - 64;
            const float sl = d * ls * y[b].d;
            for (int ig = 0; ig < 8; ++ig) {
                const int jj = ib*8 + ig;
                uint32_t idx = ql[jj];
                idx |= ((uint32_t)qh[jj % 32] << (8 - 4*(jj / 32))) & 0xf00u;
                idx |= ((sh >> (8 + 3*ig)) & 7) << 12;
                uint32_t state = idx + offset;
                for (int k = 0; k < 4; ++k) {
                    state *= 0xCBAC1FEDu;
                    const uint32_t bits = state & 0x3f3f3f3fu;
                    const int q = (int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126;
                    sum += sl * q * y[b].qs[32*ib + 4*ig + k];
                }
            }
        }
    }
    *s = sum;
}

void ggml_vec_dot_iq2_kl_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const ggml_half * dptr = (const ggml_half *)vx;
    const float d = GGML_FP16_TO_FP32(*dptr);
    const block_iq2_kl * x = (const block_iq2_kl *)(dptr + 1);
    const block_q8_K   * y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const int8_t  * q8 = y[i].qs;
        const uint16_t scales_h = x[i].scales_h;
        int sumi = 0;
        for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
            const int ls1 = ((x[i].scales_l[(2*ib64+0)%4] >> (4*(ib64/2))) & 0xf) | (((scales_h >> (4*ib64+0)) & 3) << 4);
            const int ls2 = ((x[i].scales_l[(2*ib64+1)%4] >> (4*(ib64/2))) & 0xf) | (((scales_h >> (4*ib64+2)) & 3) << 4);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                const int8_t * val1 = (const int8_t *)(iq2kl_values + ((qs[j] & 0xf) | (((qh[j] >> (2*ib64+0)) & 1) << 4)));
                const int8_t * val2 = (const int8_t *)(iq2kl_values + ((qs[j] >> 4) | (((qh[j] >> (2*ib64+1)) & 1) << 4)));
                sumi1 += q8[2*j+ 0] * val1[0] + q8[2*j+ 1] * val1[1];
                sumi2 += q8[2*j+32] * val2[0] + q8[2*j+33] * val2[1];
            }
            sumi += (ls1 - 32) * sumi1 + (ls2 - 32) * sumi2;
            q8 += 64;
            qs += 16;
        }
        sumf += y[i].d * sumi;
    }
    *s = d * sumf;
}

void ggml_vec_dot_iq1_bn_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_IQ1BN == 0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const ggml_half * dptr = (const ggml_half *)vx;
    const float d = GGML_FP16_TO_FP32(*dptr);
    const block_iq1_bn * x = (const block_iq1_bn *)(dptr + 1);
    const block_q8_1   * y = (const block_q8_1 *)vy;

    static const uint8_t k_mult[5] = {81, 27, 9, 3, 1};

    const int nb = n / QK_IQ1BN;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * ql = x[i].ql;
        const uint8_t extra = x[i].extra;
        // two Q8_1 blocks (32 weights each) per 64-weight IQ1_BN block
        for (int h = 0; h < 2; ++h) {
            const int8_t * q8 = y[2*i + h].qs;
            int sumi = 0;
            for (int g = 0; g < 2; ++g) {
                const int i16 = 2*h + g;
                for (int ik = 0; ik < 3; ++ik) {
                    const uint8_t q = ql[3*i16 + ik];
                    for (int j = 0; j < 5; ++j) {
                        const uint8_t v = (uint8_t)(q * k_mult[j]);
                        const int8_t vs = (int8_t)((v + (v >> 1)) >> 7);
                        sumi += q8[16*g + 5*ik + j] * (vs - 1);
                    }
                }
                const uint8_t v = (uint8_t)(extra * k_mult[i16]);
                const int8_t vs = (int8_t)((v + (v >> 1)) >> 7);
                sumi += q8[16*g + 15] * (vs - 1);
            }
            sumf += GGML_FP16_TO_FP32(y[2*i + h].d) * sumi;
        }
    }
    *s = d * sumf;
}

void ggml_vec_dot_iq2_bn_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_IQ2BN == 0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    float d;
    memcpy(&d, vx, sizeof(d));
    const block_iq2_bn * x = (const block_iq2_bn *)((const char *)vx + sizeof(d));
    const block_q8_1   * y = (const block_q8_1 *)vy;

    const int nb = n / QK_IQ2BN;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * qs = x[i].qs;
        const int8_t * q8_0 = y[2*i + 0].qs;
        const int8_t * q8_1 = y[2*i + 1].qs;
        int sumi0 = 0;
        int sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            sumi0 += q8_0[j +  0] * ((int)((q >> 0) & 3u) - 1);
            sumi0 += q8_0[j + 16] * ((int)((q >> 2) & 3u) - 1);
            sumi1 += q8_1[j +  0] * ((int)((q >> 4) & 3u) - 1);
            sumi1 += q8_1[j + 16] * ((int)((q >> 6) & 3u) - 1);
        }
        sumf += GGML_FP16_TO_FP32(y[2*i + 0].d) * sumi0;
        sumf += GGML_FP16_TO_FP32(y[2*i + 1].d) * sumi1;
    }
    *s = d * sumf;
}

static inline float nvfp4_ks_raw_ue4m3(uint8_t x) {
    const int exp = (x >> 3) & 0xF;
    const int man = x & 7;
    if (exp == 0) {
        return man*(1.0f/512.0f);
    }
    return ldexpf(1.0f + man/8.0f, exp - 7);
}

void ggml_vec_dot_nvfp4_ks_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_NVFP4 == 0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    float row_scale;
    memcpy(&row_scale, vx, sizeof(row_scale));
    const block_nvfp4 * x = (const block_nvfp4 *)((const char *)vx + sizeof(row_scale));
    const block_q8_0  * y = (const block_q8_0  *)vy;
    float sumf = 0;
    for (int ib = 0; ib < n/QK_NVFP4; ++ib) {
        for (int is = 0; is < QK_NVFP4/16; ++is) {
            const block_q8_0 * yb = y + 2*ib + is/2;
            const int8_t  * q8 = yb->qs + 16*(is%2);
            const uint8_t * qs = x[ib].qs + 8*is;
            int sumi = 0;
            for (int j = 0; j < 8; ++j) {
                sumi += q8[j]*kvalues_fp4[qs[j] & 0xf] + q8[j + 8]*kvalues_fp4[qs[j] >> 4];
            }
            sumf += GGML_FP16_TO_FP32(yb->d)*(row_scale*0.5f*nvfp4_ks_raw_ue4m3(x[ib].d[is]))*sumi;
        }
    }
    *s = sumf;
}

void ggml_vec_dot_q6_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK6_0;
    assert(n % qk == 0);
    assert(qk == QK8_0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);

    const block_q6_0 * GGML_RESTRICT x = (const block_q6_0 *)vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *)vy;

    const int nb = n / qk;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t h = x[i].qh[j % (qk / 4)] >> (4 * (j / (qk / 4)));

            const int32_t x0 = ((x[i].qs[j] & 0x0F) | ((h << 4) & 0x30)) - 32;
            const int32_t x1 = ((x[i].qs[j] >>   4) | ((h << 2) & 0x30)) - 32;

            sumi0 += x0 * y[i].qs[j];
            sumi1 += x1 * y[i].qs[j + qk / 2];
        }

        const int sumi = sumi0 + sumi1;
        sumf += (GGML_FP16_TO_FP32(x[i].d) * GGML_FP16_TO_FP32(y[i].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_pq2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PQ2_0;
    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);

    const block_pq2_0 * GGML_RESTRICT x = (const block_pq2_0 *)vx;
    const block_q8_0  * GGML_RESTRICT y = (const block_q8_0 *)vy;

    const int nb = n / qk;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float sumi = 0.0f;
        for (int k = 0; k < qk / QK8_0; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * (qk / QK8_0) + k];
            int sumi_block = 0;
            for (int j = 0; j < QK8_0; j++) {
                const int jj = k * QK8_0 + j;
                const int q = (x[i].qs[jj / 4] >> ((jj % 4) * 2)) & 3;
                sumi_block += (q - 1) * yb->qs[j];
            }
            sumi += GGML_FP16_TO_FP32(yb->d) * sumi_block;
        }
        sumf += GGML_FP16_TO_FP32(x[i].d) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = (const block_ptq1_0 *)vx;
    const block_q8_0   * GGML_RESTRICT y = (const block_q8_0 *)vy;

    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[2] = {16, 8};

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        int8_t q[QK_PTQ1_0];
        int o = 0;

        size_t j = 0;
        for (size_t st = 0; st < 2; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = (uint8_t)(x[i].qs[j + m] * pow3[nn]);
                        const int16_t xi = ((uint16_t)v * 3) >> 8;
                        q[o++] = (int8_t)(xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t v  = (uint8_t)(x[i].qh[h] * pow3[nn]);
                const int16_t xi = ((uint16_t)v * 3) >> 8;
                q[o++] = (int8_t)(xi - 1);
            }
        }
        assert(o == QK_PTQ1_0);

        const float d0 = GGML_FP16_TO_FP32(x[i].d);
        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_FP16_TO_FP32(yb->d);
            int sumi_block = 0;
            for (int b = 0; b < 32; ++b) {
                sumi_block += (int)q[k * 32 + b] * (int)yb->qs[b];
            }
            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tqk6_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_TQK;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_tqk6 * GGML_RESTRICT x = (const block_tqk6 *)vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *)vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        float sumb = 0.0f;
        for (int k = 0; k < QK_TQK / QK8_0; ++k) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * (QK_TQK / QK8_0) + k];
            float dot = 0.0f;
            for (int t = 8 * k; t < 8 * k + 8; ++t) {
                const uint32_t off = (uint32_t)(31 - t) * 6u;
                const uint32_t i0  = off >> 3;
                const uint32_t i1  = (i0 + 1) % 24;
                const uint32_t i2  = (i0 + 2) % 24;
                const uint32_t w   = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
                const uint32_t st  = (w >> (off & 7)) & 0x7fffu;
                const uint32_t z   = st * 0x9e3779b1u;
                const uint32_t idx0 = z >> 21;
                const uint32_t idx1 = (z >> 10) & 2047u;
                const int8_t * GGML_RESTRICT q = yb->qs + 4 * (t - 8 * k);
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx0 + 0]) * q[0];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx0 + 1]) * q[1];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx1 + 0]) * q[2];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx1 + 1]) * q[3];
            }
            sumb += GGML_FP16_TO_FP32(yb->d) * dot;
        }
        sumf += d * sumb;
    }

    *s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tqk7_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_TQK;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_tqk7 * GGML_RESTRICT x = (const block_tqk7 *)vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *)vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        float sumb = 0.0f;
        for (int k = 0; k < QK_TQK / QK8_0; ++k) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * (QK_TQK / QK8_0) + k];
            float dot = 0.0f;
            for (int t = 8 * k; t < 8 * k + 8; ++t) {
                const uint32_t off = (uint32_t)(31 - t) * 7u;
                const uint32_t i0  = off >> 3;
                const uint32_t i1  = (i0 + 1) % 28;
                const uint32_t i2  = (i0 + 2) % 28;
                const uint32_t w   = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
                const uint32_t st  = (w >> (off & 7)) & 0x7fffu;
                const uint32_t z   = st * 0x9e3779b1u;
                const uint32_t idx0 = z >> 21;
                const uint32_t idx1 = (z >> 10) & 2047u;
                const int8_t * GGML_RESTRICT q = yb->qs + 4 * (t - 8 * k);
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx0 + 0]) * q[0];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx0 + 1]) * q[1];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx1 + 0]) * q[2];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2 * idx1 + 1]) * q[3];
            }
            sumb += GGML_FP16_TO_FP32(yb->d) * dot;
        }
        sumf += d * sumb;
    }

    *s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tq2_t_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
assert(n % QK_TQ2_T == 0);
assert(nrc == 1);
UNUSED(nrc); UNUSED(bs); UNUSED(bx); UNUSED(by);
const block_tq2_t * GGML_RESTRICT x = (const block_tq2_t *) vx;
const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *) vy;
float sumf = 0.0f;
for (int i = 0; i < n/QK_TQ2_T; ++i) {
const float d = GGML_FP16_TO_FP32(x[i].d);
float sumb = 0.0f;
for (int k = 0; k < QK_TQ2_T/QK8_0; ++k) {
const block_q8_0 * GGML_RESTRICT yb = &y[i*(QK_TQ2_T/QK8_0) + k];
float dot = 0.0f;
for (int t = 8*k; t < 8*k + 8; ++t) {
const uint32_t st = ((uint32_t) x[i].qs[(t + 31) & 31] << 8) | x[i].qs[t];
const uint32_t z = (st & 0x7fffu) * 0x9e3779b1u;
const uint32_t idx0 = z >> 21;
const uint32_t idx1 = (z >> 10) & 2047u;
const int8_t * GGML_RESTRICT q = yb->qs + 4*(t - 8*k);
dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx0 + 0]) * q[0];
dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx0 + 1]) * q[1];
dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx1 + 0]) * q[2];
dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx1 + 1]) * q[3];
}
sumb += GGML_FP16_TO_FP32(yb->d) * dot;
}
sumf += d * sumb;
}
*s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tqp5_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQP == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    const block_tqp5 * GGML_RESTRICT x = (const block_tqp5 *) vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *) vy;
    float sumf = 0.0f;
    const int nb = n / QK_TQP;
    const size_t bsize = sizeof(block_tqp5);

    for (int i = 0; i < nb; ++i, x = (const block_tqp5 *)((const uint8_t *)x + bsize)) {
        const float d = GGML_FP16_TO_FP32(x->d);
        const uint8_t * GGML_RESTRICT qs = x->qs;
        float sumb = 0.0f;
        for (int k = 0; k < QK_TQP/QK8_0; ++k) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i*(QK_TQP/QK8_0) + k];
            float dot = 0.0f;
            for (int t = 16*k; t < 16*k + 16; ++t) {
                const uint32_t off = (uint32_t)(63 - t) * 5u;
                const uint32_t i0 = off >> 3;
                const uint32_t i1 = (i0 + 1u) % 40u;
                const uint32_t i2 = (i0 + 2u) % 40u;
                const uint32_t w = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
                const uint32_t sval = (w >> (off & 7u)) & 0xffffu;
                const uint32_t idx = ((sval & 0x7fffu) * 0x9e3779b1u) >> 21;
                const int8_t * GGML_RESTRICT q = yb->qs + 2*(t - 16*k);
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 0]) * q[0];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 1]) * q[1];
            }
            sumb += GGML_FP16_TO_FP32(yb->d) * dot;
        }
        sumf += d * sumb;
    }
    *s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tqp6_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQP == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    const block_tqp6 * GGML_RESTRICT x = (const block_tqp6 *) vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *) vy;
    float sumf = 0.0f;
    const int nb = n / QK_TQP;
    const size_t bsize = sizeof(block_tqp6);

    for (int i = 0; i < nb; ++i, x = (const block_tqp6 *)((const uint8_t *)x + bsize)) {
        const float d = GGML_FP16_TO_FP32(x->d);
        const uint8_t * GGML_RESTRICT qs = x->qs;
        float sumb = 0.0f;
        for (int k = 0; k < QK_TQP/QK8_0; ++k) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i*(QK_TQP/QK8_0) + k];
            float dot = 0.0f;
            for (int t = 16*k; t < 16*k + 16; ++t) {
                const uint32_t off = (uint32_t)(63 - t) * 6u;
                const uint32_t i0 = off >> 3;
                const uint32_t i1 = (i0 + 1u) % 48u;
                const uint32_t i2 = (i0 + 2u) % 48u;
                const uint32_t w = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
                const uint32_t sval = (w >> (off & 7u)) & 0xffffu;
                const uint32_t idx = ((sval & 0x7fffu) * 0x9e3779b1u) >> 21;
                const int8_t * GGML_RESTRICT q = yb->qs + 2*(t - 16*k);
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 0]) * q[0];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 1]) * q[1];
            }
            sumb += GGML_FP16_TO_FP32(yb->d) * dot;
        }
        sumf += d * sumb;
    }
    *s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_vec_dot_tqp7_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQP == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);
    const block_tqp7 * GGML_RESTRICT x = (const block_tqp7 *) vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *) vy;
    float sumf = 0.0f;
    const int nb = n / QK_TQP;
    const size_t bsize = sizeof(block_tqp7);

    for (int i = 0; i < nb; ++i, x = (const block_tqp7 *)((const uint8_t *)x + bsize)) {
        const float d = GGML_FP16_TO_FP32(x->d);
        const uint8_t * GGML_RESTRICT qs = x->qs;
        float sumb = 0.0f;
        for (int k = 0; k < QK_TQP/QK8_0; ++k) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i*(QK_TQP/QK8_0) + k];
            float dot = 0.0f;
            for (int t = 16*k; t < 16*k + 16; ++t) {
                const uint32_t off = (uint32_t)(63 - t) * 7u;
                const uint32_t i0 = off >> 3;
                const uint32_t i1 = (i0 + 1u) % 56u;
                const uint32_t i2 = (i0 + 2u) % 56u;
                const uint32_t w = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
                const uint32_t sval = (w >> (off & 7u)) & 0xffffu;
                const uint32_t idx = ((sval & 0x7fffu) * 0x9e3779b1u) >> 21;
                const int8_t * GGML_RESTRICT q = yb->qs + 2*(t - 16*k);
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 0]) * q[0];
                dot += GGML_FP16_TO_FP32(tqk6_lut_f16[2*idx + 1]) * q[1];
            }
            sumb += GGML_FP16_TO_FP32(yb->d) * dot;
        }
        sumf += d * sumb;
    }
    *s = sumf;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

void ggml_vec_dot_iq3_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0 && nrc == 1);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    float d;
    memcpy(&d, vx, sizeof(d));
    d *= 1.01f;
    const block_iq3_kt * x = (const block_iq3_kt *)((const char *)vx + sizeof(d));
    const block_q8_K * y = (const block_q8_K *)vy;
    float sum = 0;
    for (int b = 0; b < n / QK_K; ++b) {
        const uint16_t * ql = (const uint16_t *)x[b].ql;
        const uint16_t * qh = ql + 4*4;
        for (int ib = 0; ib < 4; ++ib) {
            const float sl = d * (x[b].scales[ib] & 0xf) * y[b].d;
            const float sh = d * (x[b].scales[ib] >>  4) * y[b].d;
            const uint8_t l_mask = 1 << ib;
            const uint8_t h_mask = l_mask << 4;
            for (int ig = 0; ig < 4; ++ig) {
                uint32_t state = ql[ig] + 4096;
                for (int k = 0; k < 8; ++k) {
                    state *= 0xCBAC1FEDu;
                    const uint32_t bits = state & 0x3f3f3f3fu;
                    const int q = abs((int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126);
                    const float v = (x[b].qh[8*ig + k] & l_mask) ? -(float)q : (float)q;
                    sum += sl * v * y[b].qs[32*ib + 8*ig + k];
                }
                state = qh[ig] + 4096;
                for (int k = 0; k < 8; ++k) {
                    state *= 0xCBAC1FEDu;
                    const uint32_t bits = state & 0x3f3f3f3fu;
                    const int q = abs((int)((bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24)) - 126);
                    const float v = (x[b].qh[8*ig + k] & h_mask) ? -(float)q : (float)q;
                    sum += sh * v * y[b].qs[32*ib + 128 + 8*ig + k];
                }
            }
            ql += 4;
            qh += 4;
        }
    }
    *s = sum;
}

void ggml_vec_dot_iq3_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
static const int8_t iq3nl_values[16] = {
    -63, -40, -23, -10,  1, 13, 28, 47,
    -59, -36, -19,  -6,  5, 17, 32, 51
};
assert(n % QK_K == 0);
assert(nrc == 1);
UNUSED(bs);
UNUSED(bx);
UNUSED(by);
UNUSED(nrc);
const block_iq3_k * GGML_RESTRICT x = vx;
const block_q8_K * GGML_RESTRICT y = vy;
float sum = 0.0f;
for (int i = 0; i < n / QK_K; ++i) {
    float d   = GGML_FP16_TO_FP32(x[i].d);
    float dy  = y[i].d;
    float isum = 0.0f;
    const uint8_t * qs = x[i].qs;
    const uint8_t * qh = x[i].qh;
    uint16_t sh = x[i].scales_h;
    uint16_t extra = x[i].extra;
    for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
        float dl1 = d * ((2*(x[i].scales_l[ib32] & 0xf) + 1) * ((sh & 1) ? -1 : 1));
        float dl2 = d * ((2*(x[i].scales_l[ib32] >>  4) + 1) * ((sh & 2) ? -1 : 1));
        sh >>= 2;
        const int8_t * values1 = extra & 1 ? iq3nl_values + 8 : iq3nl_values;
        const int8_t * values2 = extra & 2 ? iq3nl_values + 8 : iq3nl_values;
        extra >>= 2;
        int shift_l = 2*(ib32%4);
        int shift_h = ib32%8;
        for (int j = 0; j < 16; ++j) {
            int c1 = ((qs[j +  0] >> shift_l) & 3) | (((qh[j +  0] >> shift_h) & 1) << 2);
            int c2 = ((qs[j + 16] >> shift_l) & 3) | (((qh[j + 16] >> shift_h) & 1) << 2);
            isum += dy * ( dl1 * values1[c1] * y[i].qs[32*ib32 + j] +
                           dl2 * values2[c2] * y[i].qs[32*ib32 + 16 + j] );
        }
        if (shift_l == 6) qs += 32;
    }
    sum += isum;
}
*s = sum;
}

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            GGML_F32_VEC ax;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            const __m128i codes = _mm_loadu_si128((const __m128i *) (x + offset));
            ax = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(codes), ggml_table_f32_f8_e4m3, sizeof(float));
#elif defined(__AVX2__) && !defined(__AVX512F__)
            const __m128i codes = _mm_loadl_epi64((const __m128i *) (x + offset));
            ax = _mm256_i32gather_ps(ggml_table_f32_f8_e4m3, _mm256_cvtepu8_epi32(codes), sizeof(float));
#else
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            ax = GGML_F32_VEC_LOAD(values);
#endif
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_ks_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    float scale;
    memcpy(&scale, vx, sizeof(scale));
    ggml_vec_dot_f8_e4m3_f32(n, s, bs, (const char *)vx + 16, bx, vy, by, nrc);
    *s *= scale;
}

void ggml_vec_dot_f8_e4m3_b128_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_F8_E4M3_B128 == 0);
    const int nb = n / QK_F8_E4M3_B128;
    const char * x = (const char *) vx;
    const float * y = (const float *) vy;
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        float scale;
        memcpy(&scale, x, sizeof(scale));
        float partial;
        ggml_vec_dot_f8_e4m3_f32(QK_F8_E4M3_B128, &partial, bs, x + sizeof(scale), bx, y + ib*QK_F8_E4M3_B128, by, nrc);
        sum += partial * scale;
        x += sizeof(block_f8_e4m3_b128);
    }
    *s = sum;
}

void ggml_vec_dot_q8_kv_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % 32 == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bs);
    UNUSED(bx);
    UNUSED(by);

    float d;
    memcpy(&d, vx, sizeof(d));
    const int8_t * x = (const int8_t *) vx + 8;
    const float * y = vy;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    *s = d * sum;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}
