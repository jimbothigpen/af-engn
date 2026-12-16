#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);       \
            printf(__VA_ARGS__);                              \
            printf("\n");                                     \
            n_fail++;                                         \
        }                                                     \
    } while (0)

static std::vector<float> to_f32(const ggml_tensor * t) {
    std::vector<float> out(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, ggml_nbytes(t));
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        const int64_t ne0 = t->ne[0];
        const size_t row_size = ggml_row_size(t->type, ne0);
        for (int64_t r = 0; r < ggml_nrows(t); ++r) {
            traits->to_float((const char *) t->data + r * row_size, out.data() + r * ne0, ne0);
        }
    }
    return out;
}

static void test_ftype(const std::string & src_path, const std::string & dst_path, llama_ftype ftype, const char * name, ggml_type target_type, double max_nmse, double fallback_max_nmse) {
    llama_model_quantize_params qp = llama_model_quantize_default_params();
    qp.ftype            = ftype;
    qp.allow_requantize = true;
    qp.nthread          = 2;

    CHECK(llama_model_quantize(src_path.c_str(), dst_path.c_str(), &qp) == 0, "%s: llama_model_quantize failed", name);
    if (!std::filesystem::exists(dst_path)) {
        return;
    }
    const size_t file_size = std::filesystem::file_size(dst_path);

    ggml_context * src_ctx = nullptr;
    gguf_context * src = gguf_init_from_file(src_path.c_str(), { false, &src_ctx });
    ggml_context * dst_ctx = nullptr;
    gguf_context * dst = gguf_init_from_file(dst_path.c_str(), { false, &dst_ctx });
    CHECK(src && dst, "%s: gguf_init_from_file failed", name);
    if (!src || !dst) {
        return;
    }

    CHECK(gguf_find_key(dst, "af_engn.format_version") >= 0, "%s: af_engn.format_version missing", name);

    const size_t align    = gguf_get_alignment(dst);
    const size_t data_off = gguf_get_data_offset(dst);
    const size_t meta     = gguf_get_meta_size(dst);
    const size_t padded   = (meta + align - 1) / align * align;
    CHECK(padded == data_off, "%s: data_off %zu != padded meta size %zu (header was resized after tensor data was placed)", name, data_off, padded);

    const int64_t n = gguf_get_n_tensors(dst);
    CHECK(n == gguf_get_n_tensors(src), "%s: tensor count mismatch", name);
    CHECK(gguf_get_tensor_offset(dst, 0) == 0, "%s: first tensor offset != 0", name);

    size_t expect_end = data_off;
    bool any_custom      = false;
    int  n_target        = 0;
    double worst_nmse   = 0.0;
    double worst_fbmse  = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const char * tname = gguf_get_tensor_name(dst, i);
        const size_t off   = data_off + gguf_get_tensor_offset(dst, i);
        const size_t sz    = gguf_get_tensor_size(dst, i);
        CHECK(off % align == 0, "%s: tensor %s offset %zu unaligned", name, tname, off);
        CHECK(off + sz <= file_size, "%s: tensor %s [%zu, %zu) beyond EOF %zu", name, tname, off, off + sz, file_size);
        expect_end = off + (sz + align - 1) / align * align;

        ggml_tensor * dt = ggml_get_tensor(dst_ctx, tname);
        ggml_tensor * st = ggml_get_tensor(src_ctx, tname);
        CHECK(dt && st, "%s: tensor %s missing from ggml ctx", name, tname);
        if (!dt || !st) {
            continue;
        }
        if (dt->type != st->type) {
            any_custom = true;
        }
        if (dt->type == target_type) {
            ++n_target;
        }
        CHECK(ggml_validate_row_data_ne(dt->type, dt->data, ggml_nbytes(dt), dt->ne[0]), "%s: tensor %s failed row validation", name, tname);

        const std::vector<float> a = to_f32(st);
        const std::vector<float> b = to_f32(dt);
        double e = 0.0, r = 0.0;
        for (size_t k = 0; k < a.size(); ++k) {
            const double d = (double) a[k] - (double) b[k];
            e += d * d;
            r += (double) a[k] * (double) a[k];
        }
        const double nmse = r > 0 ? e / r : e;
        if (dt->type == target_type) {
            worst_nmse = std::max(worst_nmse, nmse);
        } else {
            worst_fbmse = std::max(worst_fbmse, nmse);
        }
        CHECK(std::isfinite(nmse) && nmse < (dt->type == target_type ? max_nmse : fallback_max_nmse),
              "%s: tensor %s (%s) nmse %g >= limit %g", name, tname, ggml_type_name(dt->type), nmse,
              dt->type == target_type ? max_nmse : fallback_max_nmse);
        if (i == 0) {
            printf("%s: tensor 0 '%s' type %s nmse %g\n", name, tname, ggml_type_name(dt->type), nmse);
        }
    }
    CHECK(n_target > 0, "%s: no tensor uses the target type %s", name, ggml_type_name(target_type));
    CHECK(worst_nmse < max_nmse, "%s: worst target-type nmse %g >= %g (n_target %d)", name, worst_nmse, max_nmse, n_target);
    CHECK(worst_fbmse < fallback_max_nmse, "%s: worst fallback nmse %g >= %g", name, worst_fbmse, fallback_max_nmse);
    CHECK(any_custom, "%s: no tensor was requantized", name);
    CHECK(expect_end == file_size, "%s: file size %zu != expected end %zu", name, file_size, expect_end);

    gguf_free(src);
    gguf_free(dst);
    ggml_free(src_ctx);
    ggml_free(dst_ctx);

    llama_model_params mp = llama_model_default_params();
    mp.check_tensors = true;
    mp.n_gpu_layers  = 0;
    llama_model * model = llama_model_load_from_file(dst_path.c_str(), mp);
    CHECK(model != nullptr, "%s: llama_model_load_from_file failed", name);
    if (model) {
        llama_model_free(model);
    }
    printf("%s: target-type nmse %g (n_target %d), fallback nmse %g (file %zu bytes, data_off %zu)\n",
           name, worst_nmse, n_target, worst_fbmse, file_size, data_off);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <source.gguf> <workdir>\n", argv[0]);
        return 2;
    }
    const std::string src = argv[1];
    const std::string dir = argv[2];
    std::filesystem::create_directories(dir);

    llama_backend_init();

    // max_nmse is the per-type limit for tensors in the target type: 2x the measured worst
    // target-type nmse (nthread 2 and 8, zero variance), rounded up to 2 significant digits,
    // capped at 0.5 so a broken dequantizer that returns zeros (nmse ~ 1.0) always fails, and
    // never above the previous flat per-case limit.
    // iq1_bn, iq2_bn, pq2_0 and ptq1_0 have an honest nmse above 0.5, so the 0.5 cap would fail a
    // correct kernel: keep them tight but passable (still far below the all-zero 1.0).
    // fallback_nmse keeps the previous per-case limit as a generous sanity check for tensors
    // that stay in a fallback type (usually q6_K for output/embd).
    struct { llama_ftype ftype; const char * name; ggml_type target; double max_nmse; double fallback_nmse; double measured; } cases[] = {
        { LLAMA_FTYPE_MOSTLY_IQ5_K,   "IQ5_K",   GGML_TYPE_IQ5_K   , 0.0021 , 0.2  , 0.00105378 },
        { LLAMA_FTYPE_MOSTLY_IQ6_K,   "IQ6_K",   GGML_TYPE_IQ6_K   , 0.00046, 0.2  , 0.000229027 },
        { LLAMA_FTYPE_MOSTLY_IQ4_K,   "IQ4_K",   GGML_TYPE_IQ4_K   , 0.0085 , 0.2  , 0.00423684 },
        { LLAMA_FTYPE_MOSTLY_IQ3_K,   "IQ3_K",   GGML_TYPE_IQ3_K   , 0.036  , 0.2  , 0.0180572 },
        { LLAMA_FTYPE_MOSTLY_IQ2_K,   "IQ2_K",   GGML_TYPE_IQ2_K   , 0.17   , 0.2  , 0.0845081 },
        { LLAMA_FTYPE_MOSTLY_IQ5_KS,  "IQ5_KS",  GGML_TYPE_IQ5_KS  , 0.0027 , 0.2  , 0.00131987 },
        { LLAMA_FTYPE_MOSTLY_IQ4_KS,  "IQ4_KS",  GGML_TYPE_IQ4_KS  , 0.011  , 0.2  , 0.00553071 },
        { LLAMA_FTYPE_MOSTLY_IQ4_KSS, "IQ4_KSS", GGML_TYPE_IQ4_KSS , 0.023  , 0.2  , 0.0113133 },
        { LLAMA_FTYPE_MOSTLY_IQ3_KS,  "IQ3_KS",  GGML_TYPE_IQ3_KS  , 0.048  , 0.2  , 0.0240274 },
        { LLAMA_FTYPE_MOSTLY_IQ2_KS,  "IQ2_KS",  GGML_TYPE_IQ2_KS  , 0.20   , 0.2  , 0.113637 },
        { LLAMA_FTYPE_MOSTLY_IQ4_KT,  "IQ4_KT",  GGML_TYPE_IQ4_KT  , 0.022  , 0.2  , 0.0108662 },
        { LLAMA_FTYPE_MOSTLY_IQ3_KT,  "IQ3_KT",  GGML_TYPE_IQ3_KT  , 0.061  , 0.2  , 0.0302987 },
        { LLAMA_FTYPE_MOSTLY_IQ2_KT,  "IQ2_KT",  GGML_TYPE_IQ2_KT  , 0.20   , 0.2  , 0.124788 },
        { LLAMA_FTYPE_MOSTLY_IQ1_KT,  "IQ1_KT",  GGML_TYPE_IQ1_KT  , 0.40   , 0.4  , 0.201418 },
        { LLAMA_FTYPE_MOSTLY_IQ2_KL,  "IQ2_KL",  GGML_TYPE_IQ2_KL  , 0.11   , 0.2  , 0.0571938 },
        { LLAMA_FTYPE_MOSTLY_IQ1_BN,  "IQ1_BN",  GGML_TYPE_IQ1_BN  , 0.75   , 0.9  , 0.686089 },
        { LLAMA_FTYPE_MOSTLY_IQ2_BN,  "IQ2_BN",  GGML_TYPE_IQ2_BN  , 0.75   , 0.9  , 0.686099 },
        { LLAMA_FTYPE_MOSTLY_Q6_0,  "Q6_0",  GGML_TYPE_Q6_0  , 0.00083 , 0.05 , 0.000415781 },
        { LLAMA_FTYPE_MOSTLY_PQ2_0,   "PQ2_0",   GGML_TYPE_PQ2_0   , 0.65   , 0.9  , 0.593343 },
        { LLAMA_FTYPE_MOSTLY_PTQ1_0,  "PTQ1_0",  GGML_TYPE_PTQ1_0  , 0.65   , 0.9  , 0.593343 },
        { LLAMA_FTYPE_MOSTLY_TQK6,    "TQK6",    GGML_TYPE_TQK6    , 0.29   , 0.35 , 0.147566 },
        { LLAMA_FTYPE_MOSTLY_TQK7,    "TQK7",    GGML_TYPE_TQK7    , 0.21   , 0.30 , 0.106166 },
        { LLAMA_FTYPE_MOSTLY_TQ2_T,   "TQ2_T",   GGML_TYPE_TQ2_T   , 0.15   , 0.30 , 0.076842 },
        { LLAMA_FTYPE_MOSTLY_TQP5,   "TQP5",   GGML_TYPE_TQP5   , 0.12   , 0.25 , 0.0611784 },
        { LLAMA_FTYPE_MOSTLY_TQP6,   "TQP6",   GGML_TYPE_TQP6   , 0.06   , 0.25 , 0.0299851 },
        { LLAMA_FTYPE_MOSTLY_TQP7,   "TQP7",   GGML_TYPE_TQP7   , 0.032  , 0.25 , 0.0160768 },
        { LLAMA_FTYPE_MOSTLY_NVFP4_KS, "NVFP4_KS", GGML_TYPE_NVFP4_KS, 0.018 , 0.1 , 0.00911704 },
        { LLAMA_FTYPE_MOSTLY_F8_E4M3_KS, "F8_E4M3_KS", GGML_TYPE_F8_E4M3_KS, 0.0014 , 0.01 , 0.000690956 },
        { LLAMA_FTYPE_MOSTLY_F8_E4M3_B128, "F8_E4M3_B128", GGML_TYPE_F8_E4M3_B128, 0.0013 , 0.01 , 0.000668313 },
        { LLAMA_FTYPE_MOSTLY_Q8_KV, "Q8_KV", GGML_TYPE_Q8_KV, 0.00011 , 0.02 , 5.25459e-05 },
    };
    for (const auto & c : cases) {
        test_ftype(src, dir + "/out-" + c.name + ".gguf", c.ftype, c.name, c.target, c.max_nmse, c.fallback_nmse);
    }

    llama_backend_free();
    if (n_fail) {
        printf("test-quantize-reload: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-quantize-reload: OK\n");
    return 0;
}
