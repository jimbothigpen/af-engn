#include "ggml-nvfp4-ks-encoder.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline float nvfp4_ks_ue4m3_to_fp32(uint8_t x) {
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    if (exp == 0) {
        return x*(1.0f/512);
    }
    return ldexpf(1.0f + (float) man / 8.0f, exp - 7);
}

inline uint8_t nvfp4_ks_fp32_to_ue4m3(float x) {
    if (x >= 448.0f) {
        return 0x7e;
    }
    if (x < 0.015625f) {
        return (uint8_t)nearbyintf(x*512.0f);
    }
    union { float f; uint32_t u; } helper;
    helper.f = x;
    return (uint8_t)(((helper.u + 0x7ffff + ((helper.u >> 20) & 1)) >> 20) - 960);
}

inline float nvfp4_ks_scale(float row_scale, uint8_t byte) {
    return row_scale * 0.5f * nvfp4_ks_ue4m3_to_fp32(byte);
}

inline int best_index_mxfp4(float d, const int8_t * values, float x) {
    float best = std::abs(x - d*values[0]);
    int index = 0;
    for (int j = 1; j < 16; ++j) {
        float diff = std::abs(x - d*values[j]);
        if (diff < best) { best = diff; index = j; }
    }
    return index;
}

struct QHelper {
    QHelper(const float * imatrix, int n_per_row, int block_size) :
        m_imatrix(imatrix), m_n_per_row(n_per_row), m_block_size(block_size) {
        if (m_imatrix) {
            m_weight.resize(m_n_per_row);
        }
    }
    const float * row_weights(const float * x) {
        constexpr float kEps  = 1e-9f;
        constexpr float kEps2 = kEps*kEps;
        if (!m_imatrix) return m_imatrix;
        int nblock = m_n_per_row / m_block_size;
        for (int ib = 0; ib < nblock; ++ib) {
            auto wb_in = m_imatrix + ib*m_block_size;
            auto xb = x + ib*m_block_size;
            auto wb = m_weight.data() + ib*m_block_size;
            float sumw2 = 0, sumx2 = 0, sumwx = 0;
            for (int j = 0; j < m_block_size; ++j) {
                wb[j] = wb_in[j];
                sumw2 += wb[j]*wb[j];
                sumx2 += xb[j]*xb[j];
                sumwx += wb[j]*std::abs(xb[j]);
            }
            if (sumw2 > m_block_size*kEps2 && sumx2 > m_block_size*kEps2 && sumwx > m_block_size*kEps2) continue;
            for (int j = 0; j < m_block_size; ++j) {
                wb[j] = kEps;
            }
        }
        return m_weight.data();
    }
    template <typename Func>
    void quantize(int nrows, const float * src, void * dst, int row_size, const Func& qfunc) {
        auto cdst = (char *)dst;
        for (int row = 0; row < nrows; ++row) {
            auto weights = row_weights(src);
            qfunc(src, cdst, m_n_per_row, weights);
            src  += m_n_per_row;
            cdst += row_size;
        }
    }
private:
    const float * m_imatrix;
    const int     m_n_per_row;
    const int     m_block_size;
    std::vector<float> m_weight;
};

void quantize_row_nvfp4_ks_impl(int n_per_row, const float * x, char * cy, const float * quant_weights) {
    float * dptr = (float *)cy;
    block_nvfp4 * y = (block_nvfp4 *)(dptr + 1);
    const int nblock = n_per_row/QK_NVFP4;
    float amax_row = 0;
    for (int j = 0; j < n_per_row; ++j) amax_row = std::max(amax_row, std::abs(x[j]));
    if (!amax_row) {
        *dptr = 0;
        memset(y, 0, nblock*sizeof(block_nvfp4));
        return;
    }
    const float row_scale = amax_row/(6*448.f);
    *dptr = row_scale;
    float weight[16];
    for (int ib = 0; ib < nblock; ++ib) {
        const float * xb = x + ib*QK_NVFP4;
        float sigma2 = 0;
        if (quant_weights) {
            for (int j = 0; j < QK_NVFP4; ++j) sigma2 += xb[j]*xb[j];
            sigma2 *= 2.f/QK_NVFP4;
        }
        for (int is = 0; is < QK_NVFP4/16; ++is) {
            const float * xs = xb + 16*is;
            float amax = 0;
            for (int j = 0; j < 16; ++j) amax = std::max(amax, std::abs(xs[j]));
            uint8_t byte = nvfp4_ks_fp32_to_ue4m3(amax/6/row_scale);
            if (quant_weights) {
                const float * qw = quant_weights + ib*QK_NVFP4 + 16*is;
                for (int j = 0; j < 16; ++j) weight[j] = qw[j]*sqrtf(sigma2 + xs[j]*xs[j]);
                auto block_error = [&] (int b) {
                    const float d = nvfp4_ks_scale(row_scale, b);
                    float err = 0;
                    for (int j = 0; j < 16; ++j) {
                        const float diff = xs[j] - d*kvalues_mxfp4[best_index_mxfp4(d, kvalues_mxfp4, xs[j])];
                        err += weight[j]*diff*diff;
                    }
                    return err;
                };
                const int rtn = byte;
                float best = block_error(rtn);
                for (int b = std::max(0, rtn - 2); b <= std::min(0x7e, rtn + 2); ++b) {
                    if (b == rtn) continue;
                    const float err = block_error(b);
                    if (err < best) {
                        best = err;
                        byte = b;
                    }
                }
            }
            y[ib].d[is] = byte;
            const float d = nvfp4_ks_scale(row_scale, byte);
            for (int j = 0; j < 8; ++j) {
                y[ib].qs[8*is + j] = best_index_mxfp4(d, kvalues_mxfp4, xs[j]) | (best_index_mxfp4(d, kvalues_mxfp4, xs[j + 8]) << 4);
            }
        }
    }
}

}

GGML_API void quantize_row_nvfp4_ks_ref(const float * src, void * dst, int64_t n) {
    ggml_quantize_nvfp4_ks_scalar(src, dst, 1, n, nullptr);
}

GGML_API size_t ggml_quantize_nvfp4_ks_scalar(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_ASSERT(n_per_row % QK_NVFP4 == 0);
    const size_t row_size = ggml_row_size(GGML_TYPE_NVFP4_KS, n_per_row);
    QHelper helper(imatrix, n_per_row, 16);
    auto q_func = [] (const float * x, void * vy, int n_per_row, const float * quant_weights) {
        quantize_row_nvfp4_ks_impl(n_per_row, x, (char *)vy, quant_weights);
    };
    helper.quantize(nrows, src, dst, row_size, q_func);
    return (size_t)nrows * row_size;
}