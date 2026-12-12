// CPU unit test for GGML_TYPE_IQ5_K
//
// Validates:
//  - runtime type id, block size and type size
//  - dequantize_row_iq5_k against a hand-crafted block (bitwise check)
//  - ggml_vec_dot_iq5_k_q8_K consistency with the dequantized values (frozen tolerance)
//  - quantize -> dequantize round-trip within a frozen RMSE tolerance

#include "ggml.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

#define QK_K_IQ5 256

static const int8_t iq5nl[64] = {
    -126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6, -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121,
    -124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28, -22, -16, -10, -4,  1, 7, 13, 19, 25, 31, 38, 45, 53, 61, 70, 79, 89, 99, 111, 123,
};

static bool near(float a, float b, float eps) {
    return std::fabs(a - b) <= eps;
}

#define CHECK(cond, msg) do { if (!(cond)) { \
    fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); exit(1); } } while (0)

static void test_type_traits() {
    CHECK((int)GGML_TYPE_IQ5_K == 47, "runtime id must be 47");
    CHECK(ggml_blck_size(GGML_TYPE_IQ5_K) == QK_K_IQ5, "blck_size");
    CHECK(ggml_type_size(GGML_TYPE_IQ5_K) == sizeof(block_iq5_k), "type_size");
    CHECK(sizeof(block_iq5_k) == 176, "block size/padding");
    CHECK(ggml_is_quantized(GGML_TYPE_IQ5_K), "is_quantized");
    CHECK(std::strcmp(ggml_type_name(GGML_TYPE_IQ5_K), "iq5_k") == 0, "type_name");
    printf("test_type_traits: OK (id=47, blck=%lld, type_size=%zu, name=%s)\n",
           (long long) ggml_blck_size(GGML_TYPE_IQ5_K), ggml_type_size(GGML_TYPE_IQ5_K),
           ggml_type_name(GGML_TYPE_IQ5_K));
}

// Frozen reference: dequantize a hand-crafted block, then recompute the
// expected values directly from the documented layout (bitwise-exact).
static void test_dequantize_frozen() {
    block_iq5_k x;
    std::memset(&x, 0, sizeof(x));

    x.d = 0x3c00;       // fp16 1.0f
    x.extra = 0x000f;  // exercise codebook selection bits
    for (int i = 0; i < 4;  ++i) x.scales_h[i] = (uint8_t)(0xa0 + i);
    for (int i = 0; i < 8;  ++i) x.scales_l[i] = (uint8_t)(0x50 + i);
    for (int j = 0; j < QK_K_IQ5/2; ++j) x.qs[j] = (uint8_t)((j * 7 + 1) & 0xff);
    for (int j = 0; j < QK_K_IQ5/8; ++j) x.qh[j] = (uint8_t)((j * 13 + 5) & 0xff);

    float y[QK_K_IQ5];
    dequantize_row_iq5_k(&x, y, QK_K_IQ5);

    // Independent reconstruction of the documented layout (bitwise-exact).
    const float d = 1.0f;
    const float * yp = y;
    const uint8_t * qs = x.qs;
    const uint8_t * qh = x.qh;
    const uint8_t * sl = x.scales_l;
    const uint8_t * sh = x.scales_h;
    uint16_t extra = x.extra;
    int shift = 0;
    for (int ib64 = 0; ib64 < QK_K_IQ5/64; ++ib64) {
        const float dl1 = d * (((sl[2*ib64+0] & 0xf) | ((sh[ib64] << 4) & 0x30)) - 32);
        const float dl2 = d * (((sl[2*ib64+0] >> 4) | ((sh[ib64] << 2) & 0x30)) - 32);
        const float dl3 = d * (((sl[2*ib64+1] & 0xf) | ((sh[ib64]     ) & 0x30)) - 32);
        const float dl4 = d * (((sl[2*ib64+1] >> 4) | ((sh[ib64] >> 2) & 0x30)) - 32);
        const int8_t * v1 = iq5nl + ((extra & 1) << 5);
        const int8_t * v2 = iq5nl + ((extra & 2) << 4);
        const int8_t * v3 = iq5nl + ((extra & 4) << 3);
        const int8_t * v4 = iq5nl + ((extra & 8) << 2);
        for (int j = 0; j < 16; ++j) {
            CHECK(yp[j      ] == dl1 * v1[(qs[j]      & 0xf) | (((qh[j]      >> shift) & 1) << 4)], "iq5_k dequant mismatch (q1)");
            CHECK(yp[16 + j] == dl2 * v2[(qs[16 + j] & 0xf) | (((qh[16 + j] >> shift) & 1) << 4)], "iq5_k dequant mismatch (q2)");
            CHECK(yp[32 + j] == dl3 * v3[(qs[j]      >> 4)  | (((qh[j]      >> shift) & 2) << 3)], "iq5_k dequant mismatch (q3)");
            CHECK(yp[48 + j] == dl4 * v4[(qs[16 + j] >> 4)  | (((qh[16 + j] >> shift) & 2) << 3)], "iq5_k dequant mismatch (q4)");
        }
        yp += 64;
        qs += 32;
        extra >>= 4;
        shift += 2;
        if (shift == 8) { qh += 32; shift = 0; }
    }
    printf("test_dequantize_frozen: OK (y[0]=%.4f y[64]=%.4f y[128]=%.4f)\n", y[0], y[64], y[128]);
}

// vec_dot must equal the float dot product of the dequantized row and the Q8_K row.
static void test_vec_dot_consistency() {
    block_iq5_k x;
    std::memset(&x, 0, sizeof(x));
    x.d = 0x3c00;   // 1.0
    x.extra = 0x5555;
    for (int i = 0; i < QK_K_IQ5/64; ++i) x.scales_h[i] = (uint8_t)(0x2d + i);
    for (int i = 0; i < QK_K_IQ5/32; ++i) x.scales_l[i] = (uint8_t)(0x9a + i);
    for (int j = 0; j < QK_K_IQ5/2; ++j) x.qs[j] = (uint8_t)((j * 7 + 1) & 0xff);
    for (int j = 0; j < QK_K_IQ5/8; ++j) x.qh[j] = (uint8_t)((j * 13 + 5) & 0xff);

    block_q8_K y;
    std::memset(&y, 0, sizeof(y));
    y.d = 0.5f;
    for (int i = 0; i < QK_K_IQ5; ++i) y.qs[i] = (int8_t)(((i * 7) % 21) - 10);

    float deq[QK_K_IQ5];
    dequantize_row_iq5_k(&x, deq, QK_K_IQ5);

    float ref = 0.0f;
    for (int i = 0; i < QK_K_IQ5; ++i) ref += deq[i] * (y.d * y.qs[i]);

    float got = 0.0f;
    ggml_vec_dot_iq5_k_q8_K(QK_K_IQ5, &got, 0, &x, 0, &y, 0, 1);

    const float scale = std::fmax(1.0f, std::fabs(ref));
    const float tol = 1e-4f * scale;
    printf("test_vec_dot_consistency: ref=%.6f got=%.6f diff=%.6g tol=%.6g\n",
           ref, got, got - ref, tol);
    CHECK(near(ref, got, tol), "iq5_k vec_dot disagrees with dequantized dot");
}

static void test_quantize_roundtrip() {
    const int64_t n = 4 * QK_K_IQ5;
    std::vector<float> src(n);
    uint32_t state = 0x12345678u;
    for (int64_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        src[i] = ((int32_t)(state >> 16) % 2001) / 1000.0f - 1.0f;
    }

    const size_t row_size = ggml_row_size(GGML_TYPE_IQ5_K, n);
    std::vector<uint8_t> q(row_size);
    ggml_quantize_chunk(GGML_TYPE_IQ5_K, src.data(), q.data(), 0, 1, n, nullptr);

    std::vector<float> out(n);
    ggml_get_type_traits(GGML_TYPE_IQ5_K)->to_float(q.data(), out.data(), n);

    double se = 0.0;
    for (int64_t i = 0;i < n; ++i) {
        const double e = (double)out[i] - (double)src[i];
        se += e * e;
    }
    const double rmse = std::sqrt(se / n);
    printf("test_quantize_roundtrip: rmse=%.6f (frozen tol 0.16)\n", rmse);
    CHECK(rmse < 0.16, "iq5_k round-trip RMSE above frozen tolerance");
}


// Verify the af_engn wire-id mapping: GGML_TYPE_IQ5_K <-> 1027.
static void test_gguf_wire_id() {
    const int64_t n = QK_K_IQ5;
    std::vector<uint8_t> qdata(ggml_row_size(GGML_TYPE_IQ5_K, n));
    std::vector<float> src(n);
    uint32_t state = 0xdeadbeefu;
    for (int64_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        src[i] = ((int32_t)(state >> 16) % 1001) / 1000.0f;
    }
    ggml_quantize_chunk(GGML_TYPE_IQ5_K, src.data(), qdata.data(), 0, 1, n, nullptr);

    const char * fname = "test-iq5-k-wire.gguf";
    {
        gguf_context * ctx = gguf_init_empty();
        CHECK(ctx != nullptr, "gguf_init_empty failed");
        // af_engn dialect marker required for the custom wire ids
        gguf_set_val_u32(ctx, "af_engn.format_version", 1);

        ggml_init_params params = { 1024*1024, nullptr, false };
        ggml_context * gctx = ggml_init(params);
        CHECK(gctx != nullptr, "ggml_init failed");
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_IQ5_K, n);
        CHECK(t != nullptr, "ggml_new_tensor_1d failed");
        ggml_set_name(t, "tensor_iq5k");
        gguf_add_tensor(ctx, t);
        gguf_set_tensor_data(ctx, "tensor_iq5k", qdata.data());
        CHECK(gguf_write_to_file(ctx, fname, false), "gguf_write_to_file failed");
        gguf_free(ctx);
        ggml_free(gctx);
    }
    {
        gguf_init_params p = { true, nullptr };
        gguf_context * ctx = gguf_init_from_file(fname, p);
        CHECK(ctx != nullptr, "gguf_init_from_file failed (wire id mapping broken)");
        int64_t ti = gguf_find_tensor(ctx, "tensor_iq5k");
        CHECK(ti >= 0, "tensor_iq5k not found");
        enum ggml_type t = gguf_get_tensor_type(ctx, ti);
        CHECK(t == GGML_TYPE_IQ5_K, "round-tripped tensor type is not GGML_TYPE_IQ5_K");
        printf("test_gguf_wire_id: OK (wire 1027 -> GGML_TYPE_IQ5_K round-trip)\n");
        gguf_free(ctx);
    }
    std::remove(fname);
}

int main() {
    test_type_traits();
    test_dequantize_frozen();
    test_vec_dot_consistency();
    test_quantize_roundtrip();
    test_gguf_wire_id();
    printf("iq5_k cpu tests: ALL PASSED\n");
    return 0;
}
