#include "build-info.h"
#include "common.h"
#include "imatrix-loader.h"

#include <atomic>
#include <cmath>
#include <clocale>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <signal.h>
#include <unordered_map>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

// changes to this struct must also be reflected in src/llama-quant.cpp
struct tensor_type_option {
    std::string name;
    ggml_type type = GGML_TYPE_COUNT;
};

struct quant_option {
    std::string name;
    llama_ftype ftype;
    std::string desc;
};

static const std::vector<quant_option> QUANT_OPTIONS = {
    { "Q1_0",     LLAMA_FTYPE_MOSTLY_Q1_0,     " 1.125 bpw quantization",           },
    { "Q2_0",     LLAMA_FTYPE_MOSTLY_Q2_0,     " 2.25 bpw quantization (group 64)",  },
    { "Q4_0",     LLAMA_FTYPE_MOSTLY_Q4_0,     " 4.34G, +0.4685 ppl @ Llama-3-8B",  },
    { "Q4_1",     LLAMA_FTYPE_MOSTLY_Q4_1,     " 4.78G, +0.4511 ppl @ Llama-3-8B",  },
    { "MXFP4_MOE",LLAMA_FTYPE_MOSTLY_MXFP4_MOE," MXFP4 MoE",  },
    { "Q5_0",     LLAMA_FTYPE_MOSTLY_Q5_0,     " 5.21G, +0.1316 ppl @ Llama-3-8B",  },
    { "Q5_1",     LLAMA_FTYPE_MOSTLY_Q5_1,     " 5.65G, +0.1062 ppl @ Llama-3-8B",  },
    { "IQ2_XXS",  LLAMA_FTYPE_MOSTLY_IQ2_XXS,  " 2.06 bpw quantization",            },
    { "IQ2_XS",   LLAMA_FTYPE_MOSTLY_IQ2_XS,   " 2.31 bpw quantization",            },
    { "IQ2_S",    LLAMA_FTYPE_MOSTLY_IQ2_S,    " 2.5  bpw quantization",            },
    { "IQ2_M",    LLAMA_FTYPE_MOSTLY_IQ2_M,    " 2.7  bpw quantization",            },
    { "IQ1_S",    LLAMA_FTYPE_MOSTLY_IQ1_S,    " 1.56 bpw quantization",            },
    { "IQ1_M",    LLAMA_FTYPE_MOSTLY_IQ1_M,    " 1.75 bpw quantization",            },
    { "TQ1_0",    LLAMA_FTYPE_MOSTLY_TQ1_0,    " 1.69 bpw ternarization",           },
    { "TQ2_0",    LLAMA_FTYPE_MOSTLY_TQ2_0,    " 2.06 bpw ternarization",           },
    { "Q2_K",     LLAMA_FTYPE_MOSTLY_Q2_K,     " 2.96G, +3.5199 ppl @ Llama-3-8B",  },
    { "Q2_K_S",   LLAMA_FTYPE_MOSTLY_Q2_K_S,   " 2.96G, +3.1836 ppl @ Llama-3-8B",  },
    { "IQ3_XXS",  LLAMA_FTYPE_MOSTLY_IQ3_XXS,  " 3.06 bpw quantization",            },
    { "IQ3_S",    LLAMA_FTYPE_MOSTLY_IQ3_S,    " 3.44 bpw quantization",            },
    { "IQ3_M",    LLAMA_FTYPE_MOSTLY_IQ3_M,    " 3.66 bpw quantization mix",        },
    { "Q3_K",     LLAMA_FTYPE_MOSTLY_Q3_K_M,   "alias for Q3_K_M"                   },
    { "IQ3_XS",   LLAMA_FTYPE_MOSTLY_IQ3_XS,   " 3.3 bpw quantization",             },
    { "Q3_K_S",   LLAMA_FTYPE_MOSTLY_Q3_K_S,   " 3.41G, +1.6321 ppl @ Llama-3-8B",  },
    { "Q3_K_M",   LLAMA_FTYPE_MOSTLY_Q3_K_M,   " 3.74G, +0.6569 ppl @ Llama-3-8B",  },
    { "Q3_K_L",   LLAMA_FTYPE_MOSTLY_Q3_K_L,   " 4.03G, +0.5562 ppl @ Llama-3-8B",  },
    { "IQ4_NL",   LLAMA_FTYPE_MOSTLY_IQ4_NL,   " 4.50 bpw non-linear quantization", },
    { "IQ4_XS",   LLAMA_FTYPE_MOSTLY_IQ4_XS,   " 4.25 bpw non-linear quantization", },
    { "Q4_K",     LLAMA_FTYPE_MOSTLY_Q4_K_M,   "alias for Q4_K_M",                  },
    { "Q4_K_S",   LLAMA_FTYPE_MOSTLY_Q4_K_S,   " 4.37G, +0.2689 ppl @ Llama-3-8B",  },
    { "Q4_K_M",   LLAMA_FTYPE_MOSTLY_Q4_K_M,   " 4.58G, +0.1754 ppl @ Llama-3-8B",  },
    { "Q5_K",     LLAMA_FTYPE_MOSTLY_Q5_K_M,   "alias for Q5_K_M",                  },
    { "Q5_K_S",   LLAMA_FTYPE_MOSTLY_Q5_K_S,   " 5.21G, +0.1049 ppl @ Llama-3-8B",  },
    { "Q5_K_M",   LLAMA_FTYPE_MOSTLY_Q5_K_M,   " 5.33G, +0.0569 ppl @ Llama-3-8B",  },
    { "IQ2_KS", LLAMA_FTYPE_MOSTLY_IQ2_KS, " 2.19 bpw non-linear quantization plus row scale", },
    { "IQ4_KS", LLAMA_FTYPE_MOSTLY_IQ4_KS, " 4.25 bpw plus row scale", },
    { "IQ4_KSS", LLAMA_FTYPE_MOSTLY_IQ4_KSS, " 4.125 bpw plus row scale", },
    { "IQ5_KS", LLAMA_FTYPE_MOSTLY_IQ5_KS, " 5.25 bpw plus row scale", },
    { "IQ1_KT", LLAMA_FTYPE_MOSTLY_IQ1_KT, " 1.75 bpw plus row scale", },
    { "IQ2_KT", LLAMA_FTYPE_MOSTLY_IQ2_KT, " 2.375 bpw plus row scale", },
{ "IQ3_KT", LLAMA_FTYPE_MOSTLY_IQ3_KT, " 3.125 bpw plus row scale", },
{ "IQ4_KT", LLAMA_FTYPE_MOSTLY_IQ4_KT, " 4.0 bpw plus row scale", },
    { "IQ2_KL", LLAMA_FTYPE_MOSTLY_IQ2_KL, " 2.69 bpw non-linear quantization plus row scale", },
    { "IQ1_BN", LLAMA_FTYPE_MOSTLY_IQ1_BN, " 1.69 bpw ternary base-3 quantization plus row scale", },
    { "IQ2_BN", LLAMA_FTYPE_MOSTLY_IQ2_BN, " 2.00 bpw packed 2-bit ternary quantization plus row scale", },
    { "NVFP4_KS", LLAMA_FTYPE_MOSTLY_NVFP4_KS, " 4.5+32/N BPW NVFP4 with per-group UE4M3 scales and row scale", },
    { "F8_E4M3_KS", LLAMA_FTYPE_MOSTLY_F8_E4M3_KS, " FP8 E4M3 with per-row fp32 scale", },
    { "F8_E4M3_B128", LLAMA_FTYPE_MOSTLY_F8_E4M3_B128, " FP8 E4M3 with per-128-block fp32 scale", },
    { "Q8_KV", LLAMA_FTYPE_MOSTLY_Q8_KV, " 8-bit KV cache, per-row fp32 scale, 8+64/N BPW", },
    { "Q6_0", LLAMA_FTYPE_MOSTLY_Q6_0, " 6.50 bpw quantization", },
    { "PQ2_0", LLAMA_FTYPE_MOSTLY_PQ2_0, " 2.125 bpw ternary quantization (group 128, Prism)", },
    { "PTQ1_0", LLAMA_FTYPE_MOSTLY_PTQ1_0, " 1.75 bpw ternary base-3 quantization (Prism)", },
    { "TQK6", LLAMA_FTYPE_MOSTLY_TQK6, " 1.625 bpw trellis quantization (group 128)", },
    { "TQK7", LLAMA_FTYPE_MOSTLY_TQK7, " 1.875 bpw trellis quantization (group 128)", },
    { "TQ2_T", LLAMA_FTYPE_MOSTLY_TQ2_T, " 2.125 bpw trellis quantization (group 128)", },
    { "TQP5", LLAMA_FTYPE_MOSTLY_TQP5, " 2.625 bpw pair trellis quantization (group 128)", },
    { "TQP6", LLAMA_FTYPE_MOSTLY_TQP6, " 3.125 bpw pair trellis quantization (group 128)", },
    { "TQP7", LLAMA_FTYPE_MOSTLY_TQP7, " 3.625 bpw pair trellis quantization (group 128)", },
    { "IQ3_KS", LLAMA_FTYPE_MOSTLY_IQ3_KS, " 3.19 bpw non-linear quantization plus row scale", },
    { "IQ2_K",    LLAMA_FTYPE_MOSTLY_IQ2_K,    " 2.38 bpw non-linear quantization", },
    { "IQ3_K",    LLAMA_FTYPE_MOSTLY_IQ3_K,    " 3.43 bpw non-linear quantization", },
    { "IQ4_K",    LLAMA_FTYPE_MOSTLY_IQ4_K,    " 4.50 bpw non-linear quantization", },
    { "IQ5_K",    LLAMA_FTYPE_MOSTLY_IQ5_K,    " 5.50 bpw non-linear quantization", },
    { "IQ6_K",    LLAMA_FTYPE_MOSTLY_IQ6_K,    " 6.50 bpw non-linear quantization", },
    { "Q6_K",     LLAMA_FTYPE_MOSTLY_Q6_K,     " 6.14G, +0.0217 ppl @ Llama-3-8B",  },
    { "Q8_0",     LLAMA_FTYPE_MOSTLY_Q8_0,     " 7.96G, +0.0026 ppl @ Llama-3-8B",  },
    { "F16",      LLAMA_FTYPE_MOSTLY_F16,      "14.00G, +0.0020 ppl @ Mistral-7B",  },
    { "BF16",     LLAMA_FTYPE_MOSTLY_BF16,     "14.00G, -0.0050 ppl @ Mistral-7B",  },
    { "F32",      LLAMA_FTYPE_ALL_F32,         "26.00G              @ 7B",          },
    // Note: Ensure COPY comes after F32 to avoid ftype 0 from matching.
    { "COPY",     LLAMA_FTYPE_ALL_F32,         "only copy tensors, no quantizing",  },
};

static const char * const LLM_KV_QUANTIZE_IMATRIX_FILE       = "quantize.imatrix.file";
static const char * const LLM_KV_QUANTIZE_IMATRIX_DATASET    = "quantize.imatrix.dataset";
static const char * const LLM_KV_QUANTIZE_IMATRIX_N_ENTRIES  = "quantize.imatrix.entries_count";
static const char * const LLM_KV_QUANTIZE_IMATRIX_N_CHUNKS   = "quantize.imatrix.chunks_count";

static bool striequals(const char * a, const char * b) {
    while (*a && *b) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
        a++; b++;
    }
    return *a == *b;
}

static bool try_parse_ftype(const std::string & ftype_str_in, llama_ftype & ftype, std::string & ftype_str_out) {
    std::string ftype_str;

    for (auto ch : ftype_str_in) {
        ftype_str.push_back(std::toupper(ch));
    }
    for (const auto & it : QUANT_OPTIONS) {
        if (striequals(it.name.c_str(), ftype_str.c_str())) {
            ftype = it.ftype;
            ftype_str_out = it.name;
            return true;
        }
    }
    try {
        int ftype_int = std::stoi(ftype_str);
        for (const auto & it : QUANT_OPTIONS) {
            if (it.ftype == ftype_int) {
                ftype = it.ftype;
                ftype_str_out = it.name;
                return true;
            }
        }
    }
    catch (...) {
        // stoi failed
    }
    return false;
}

[[noreturn]]
static void usage(const char * executable) {
    printf("usage: %s [--help] [--allow-requantize] [--leave-output-tensor] [--pure] [--imatrix] [--include-weights]\n", executable);
    printf("       [--exclude-weights] [--output-tensor-type] [--token-embedding-type] [--tensor-type] [--tensor-type-file] [--prune-layers]\n");
    printf("       [--rco-allocation] [--rco-remap] [--dump-allocation]\n");
    printf("       [--keep-split] [--override-kv] [--dry-run] [--max-buffer-size] [--target-bpw] [--target-size] [--target-exclude] [--state-file]\n");
    printf("       model-f32.gguf [model-quant.gguf] type [nthreads]\n\n");
    printf("  --allow-requantize\n");
    printf("                                      allow requantizing tensors that have already been quantized\n");
    printf("                                      WARNING: this can severely reduce quality compared to quantizing\n");
    printf("                                               from 16bit or 32bit!\n");
    printf("  --leave-output-tensor\n");
    printf("                                      leave output.weight un(re)quantized\n");
    printf("                                      increases model size but may also increase quality, especially when requantizing\n");
    printf("  --pure\n");
    printf("                                      disable k-quant mixtures and quantize all tensors to the same type\n");
    printf("  --imatrix file_name\n");
    printf("                                      use data in file_name as importance matrix for quant optimizations\n");
    printf("  --include-weights tensor_name\n");
    printf("                                      use importance matrix for this/these tensor(s)\n");
    printf("  --exclude-weights tensor_name\n");
    printf("                                      do not use importance matrix for this/these tensor(s)\n");
    printf("  --output-tensor-type ggml_type\n");
    printf("                                      use this ggml_type for the output.weight tensor\n");
    printf("  --token-embedding-type ggml_type\n");
    printf("                                      use this ggml_type for the token embeddings tensor\n");
    printf("  --tensor-type tensor_name=ggml_type\n");
    printf("                                      quantize this tensor to this ggml_type\n");
    printf("                                      this is an advanced option to selectively quantize tensors; may be specified multiple times.\n");
    printf("                                      example: --tensor-type attn_q=q8_0\n");
    printf("  --tensor-type-file tensor_types.txt\n");
    printf("                                      list of tensors to quantize to a specific ggml_type\n");
    printf("                                      this is an advanced option to selectively quantize a long list of tensors.\n");
    printf("                                      the file should use the same format as above, separated by spaces or newlines.\n");
    printf("  --rco-allocation file_name\n");
    printf("                                      exact per-tensor allocation file (ISTA-DASLab format: '<tensor_name>: <ggml_type>' or '<tensor_name>=<ggml_type>');\n");
    printf("                                      ignores blank lines and '#' comments; exact O(1) tensor-name match (CLI --tensor-type takes higher priority).\n");
    printf("  --rco-remap SRC_TYPE=DST_TYPE\n");
    printf("                                      remap quant types loaded from --rco-allocation (repeatable, case-insensitive; requires --rco-allocation).\n");
    printf("                                      example: --rco-remap IQ3_S=IQ3_KS --rco-remap IQ4_XS=IQ4_KSS\n");
    printf("  --dump-allocation file_name\n");
    printf("                                      write resolved per-tensor allocation in canonical ISTA-DASLab format (works with --dry-run).\n");
    printf("  --prune-layers L0,L1,L2...\n");
    printf("                                      comma-separated list of layer numbers to prune from the model\n");
    printf("                                      WARNING: this is an advanced option, use with care.\n");
    printf("  --keep-split\n");
    printf("                                      generate quantized model in the same shards as input\n");
    printf("  --override-kv KEY=TYPE:VALUE\n");
    printf("                                      override model metadata by key in the quantized model; may be specified multiple times.\n");
    printf("                                      WARNING: this is an advanced option, use with care.\n");
    printf("  --dry-run\n");
    printf("                                      calculate and show the final quantization size without performing quantization\n");
    printf("                                      example: llama-quantize --dry-run model-f32.gguf Q4_K\n");
    printf("  --max-buffer-size MiB\n");
    printf("                                      max amount of tensor rows kept in memory while quantizing one tensor (default: 8192)\n");
    printf("                                      lower it to quantize models with very large tensors on a machine with little RAM\n\n");
    printf("  --target-bpw n\n");
    printf("                                      target a bits per weight (bpw); must be a number between 0.0 and 16.0, 0 means the smallest possible model\n");
    printf("                                      advanced option to automatically select quantization types to achieve a total bits per weight (bpw) target\n\n");
    printf("  --target-size n\n");
    printf("                                      target a file size; must be 0 or more, 0 means the smallest possible model\n");
    printf("                                      advanced option to automatically select quantization types to achieve a total file size\n");
    printf("                                      allowed units: b, k|kib, m|mib, g|gib, t|tib; defaults to b (bytes) if none is provided\n\n");
    printf("  --state-file [filename]\n");
    printf("                                      file name to use/save; if none is provided, the default name will be used\n\n");
    printf("  --target-exclude type[,type...]\n");
    printf("                                      comma-separated ggml_type (names or ordinals) that automatic quant type selection must ignore\n");
    printf("                                      advanced option for --target-bpw/--target-size; may be specified multiple times\n\n");
    printf("note: --include-weights and --exclude-weights cannot be used together\n");
    printf("      --target-bpw and --target-size cannot be used together\n");
    printf("      --exclude-weights excludes tensor NAMES, while --target-exclude excludes quant TYPES\n\n");
    printf("-----------------------------------------------------------------------------\n");
    printf(" allowed quantization types\n");
    printf("-----------------------------------------------------------------------------\n\n");
    for (const auto & it : QUANT_OPTIONS) {
        if (it.name != "COPY") {
            printf("  %2d  or  ", it.ftype);
        } else {
            printf("          ");
        }
        printf("%-7s : %s\n", it.name.c_str(), it.desc.c_str());
    }
    exit(1);
}

static int load_imatrix(const std::string & imatrix_file,
    std::vector<std::string> & imatrix_datasets,
    std::unordered_map<std::string, std::vector<float>> & values_data,
    std::unordered_map<std::string, std::vector<float>> & activations_data,
    std::unordered_map<std::string, std::vector<float>> & statistics_data,
    std::vector<std::string> & statistics_schema)
{
    common_imatrix loaded;
    if (!common_imatrix_load(imatrix_file, loaded)) {
        fprintf(stderr, "%s: failed to load imatrix from '%s'\n", __func__, imatrix_file.c_str());
        exit(1);
    }

    if (!loaded.is_legacy && !loaded.has_metadata) {
        fprintf(stderr, "%s: missing imatrix metadata in file %s\n", __func__, imatrix_file.c_str());
        exit(1);
    }

    for (const auto & [name, entry] : loaded.entries) {
        const int64_t ncounts = (int64_t) entry.counts.size();
        if (ncounts == 0) {
            fprintf(stderr, "%s: no counts for entry '%s', skipping\n", __func__, name.c_str());
            continue;
        }

        const int64_t nsums = (int64_t) entry.sums.size();
        if (nsums == 0) {
            continue;
        }
        const int64_t ne0 = nsums / ncounts;

        auto & values = values_data[name];
        values.resize(nsums);

        if (!loaded.is_legacy) {
            for (int64_t j = 0; j < ncounts; ++j) {
                const float count = (float) entry.counts[j];
                if (count > 0.0f) {
                    for (int64_t i = 0; i < ne0; ++i) {
                        values[j*ne0 + i] = entry.sums[j*ne0 + i] / count;
                    }
                } else {
                    for (int64_t i = 0; i < ne0; ++i) {
                        values[j*ne0 + i] = 1;
                    }
                }
            }
        } else {
            const int64_t ncall = entry.counts[0];
            if (ncall > 0) {
                for (int64_t i = 0; i < nsums; ++i) {
                    values[i] = entry.sums[i] / ncall;
                }
            } else {
                for (int64_t i = 0; i < nsums; ++i) {
                    values[i] = entry.sums[i];
                }
            }
        }

        if (!entry.activations.empty()) {
            auto & activations = activations_data[name];
            activations.resize(entry.activations.size());
            if (!loaded.is_legacy) {
                for (int64_t j = 0; j < ncounts; ++j) {
                    const float count = (float) entry.counts[j];
                    if (count > 0.0f) {
                        for (int64_t i = 0; i < ne0; ++i) {
                            activations[j*ne0 + i] = entry.activations[j*ne0 + i] / count;
                        }
                    } else {
                        for (int64_t i = 0; i < ne0; ++i) {
                            activations[j*ne0 + i] = 0;
                        }
                    }
                }
            } else {
                const int64_t ncall = entry.counts[0];
                if (ncall > 0) {
                    for (size_t i = 0; i < entry.activations.size(); ++i) {
                        activations[i] = entry.activations[i] / ncall;
                    }
                } else {
                    for (size_t i = 0; i < entry.activations.size(); ++i) {
                        activations[i] = entry.activations[i];
                    }
                }
            }
        }

        if (!entry.stats.empty()) {
            statistics_data[name] = entry.stats;
        }
    }

    imatrix_datasets = std::move(loaded.datasets);
    statistics_schema = std::move(loaded.stats_schema);

    if (!imatrix_datasets.empty()) {
        printf("%s: imatrix datasets=['%s'", __func__, imatrix_datasets[0].c_str());
        for (size_t i = 1; i < imatrix_datasets.size(); ++i) {
            printf(", '%s'", imatrix_datasets[i].c_str());
        }
        printf("]\n");
    }

    printf("%s: loaded %d importance matrix entries from %s computed on %d chunks\n", __func__, int(values_data.size()), imatrix_file.c_str(), loaded.chunk_count);

    return loaded.chunk_count;
}

static int prepare_imatrix(const std::string & imatrix_file,
        std::vector<std::string> & imatrix_dataset,
        const std::vector<std::string> & included_weights,
        const std::vector<std::string> & excluded_weights,
        std::unordered_map<std::string, std::vector<float>> & values_data,
        std::unordered_map<std::string, std::vector<float>> & activations_data,
        std::unordered_map<std::string, std::vector<float>> & statistics_data,
        std::vector<std::string> & stats_schema) {
    int m_last_call = -1;
    if (!imatrix_file.empty()) {
        m_last_call = load_imatrix(imatrix_file, imatrix_dataset, values_data, activations_data, statistics_data, stats_schema);
    }
    if (values_data.empty()) {
        return m_last_call;
    }
    if (!excluded_weights.empty()) {
        for (const auto & name : excluded_weights) {
            for (auto vt = values_data.begin(); vt != values_data.end();) {
                auto pos = vt->first.find(name);
                if (pos != std::string::npos) {
                    vt = values_data.erase(vt);
                } else {
                    ++vt;
                }
            }
            for (auto at = activations_data.begin(); at != activations_data.end();) {
                auto pos = at->first.find(name);
                if (pos != std::string::npos) {
                    at = activations_data.erase(at);
                } else {
                    ++at;
                }
            }
            for (auto st = statistics_data.begin(); st != statistics_data.end();) {
                auto pos = st->first.find(name);
                if (pos != std::string::npos) {
                    st = statistics_data.erase(st);
                } else {
                    ++st;
                }
            }
        }
    }
    if (!included_weights.empty()) {
        std::unordered_map<std::string, std::vector<float>> tmp_values;
        std::unordered_map<std::string, std::vector<float>> tmp_activations;
        std::unordered_map<std::string, std::vector<float>> tmp_statistics;
        for (const auto & name : included_weights) {
            for (auto & e : values_data) {
                auto pos = e.first.find(name);
                if (pos != std::string::npos) {
                    tmp_values.emplace(std::move(e));
                }
            }
            for (auto & a : activations_data) {
                auto pos = a.first.find(name);
                if (pos != std::string::npos) {
                    tmp_activations.emplace(std::move(a));
                }
            }
            for (auto & s : statistics_data) {
                auto pos = s.first.find(name);
                if (pos != std::string::npos) {
                    tmp_statistics.emplace(std::move(s));
                }
            }
        }
        values_data = std::move(tmp_values);
        activations_data = std::move(tmp_activations);
        statistics_data = std::move(tmp_statistics);
    }

    return m_last_call;
}

static ggml_type parse_ggml_type(const char * arg) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        auto type = (ggml_type)i;
        const auto * name = ggml_type_name(type);
        if (name && striequals(name, arg)) {
            return type;
        }
    }
    fprintf(stderr, "\n%s: invalid ggml_type '%s'\n\n", __func__, arg);
    return GGML_TYPE_COUNT;
}

static bool parse_tensor_type(const char * data, std::vector<tensor_type_option> & tensor_type) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr) {
        printf("\n%s: malformed tensor type '%s'\n\n", __func__, data);
        return false;
    }

    const size_t tn_len = sep - data;
    if (tn_len == 0) {
        printf("\n%s: missing tensor name\n\n", __func__);
        return false;
    }
    if (const size_t qt_len = strlen(sep); qt_len == 1) {
        printf("\n%s: missing quantization type\n\n", __func__);
        return false;
    }

    std::string tn(data, tn_len);
    std::transform(tn.begin(), tn.end(), tn.begin(), tolower);
    sep++;
    tensor_type_option tensor_type_opt;
    tensor_type_opt.name = tn;
    tensor_type_opt.type = parse_ggml_type(sep);
    tensor_type.emplace_back(std::move(tensor_type_opt));
    if (tensor_type_opt.type == GGML_TYPE_COUNT) {
        printf("\n%s: invalid quantization type '%s'\n\n", __func__, sep);
        return false;
    }

    return true;
}

static bool parse_tensor_type_file(const char * filename, std::vector<tensor_type_option> & tensor_type) {
    std::ifstream file(filename);
    if (!file) {
        printf("\n%s: failed to open file '%s': %s\n\n", __func__, filename, std::strerror(errno));
        return false;
    }

    std::string arg;
    while (file >> arg) {
        if (!parse_tensor_type(arg.c_str(), tensor_type)) {
            return false;
        }
    }

    return true;
}

static std::string trim_ascii(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && std::isspace((unsigned char) s[start])) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace((unsigned char) s[end - 1])) {
        --end;
    }
    return s.substr(start, end - start);
}

static bool parse_rco_allocation_file(const char * filename, std::vector<tensor_type_option> & exact_opts) {
    std::ifstream file(filename);
    if (!file) {
        fprintf(stderr, "\n%s: failed to open file '%s': %s\n\n", __func__, filename, std::strerror(errno));
        return false;
    }

    std::unordered_map<std::string, size_t> seen_idx;
    for (size_t i = 0; i < exact_opts.size(); ++i) {
        seen_idx[exact_opts[i].name] = i;
    }

    std::string raw_line;
    size_t line_no = 0;
    while (std::getline(file, raw_line)) {
        ++line_no;
        const size_t hash = raw_line.find('#');
        std::string line = trim_ascii(hash == std::string::npos ? raw_line : raw_line.substr(0, hash));
        if (line.empty()) {
            continue;
        }

        const size_t sep = line.find_first_of(":=");
        if (sep == std::string::npos) {
            fprintf(stderr, "\n%s: %s:%zu: malformed entry '%s' (expected '<tensor_name>: <ggml_type>' or '<tensor_name>=<ggml_type>')\n\n",
                __func__, filename, line_no, line.c_str());
            return false;
        }

        const std::string tn = trim_ascii(line.substr(0, sep));
        const std::string qt = trim_ascii(line.substr(sep + 1));
        if (tn.empty()) {
            fprintf(stderr, "\n%s: %s:%zu: missing tensor name\n\n", __func__, filename, line_no);
            return false;
        }
        if (qt.empty()) {
            fprintf(stderr, "\n%s: %s:%zu: missing quantization type for tensor '%s'\n\n", __func__, filename, line_no, tn.c_str());
            return false;
        }

        const ggml_type type = parse_ggml_type(qt.c_str());
        if (type == GGML_TYPE_COUNT) {
            fprintf(stderr, "\n%s: %s:%zu: invalid quantization type '%s' for tensor '%s'\n\n",
                __func__, filename, line_no, qt.c_str(), tn.c_str());
            return false;
        }

        auto it = seen_idx.find(tn);
        if (it != seen_idx.end()) {
            exact_opts[it->second].type = type;
        } else {
            seen_idx[tn] = exact_opts.size();
            exact_opts.push_back({tn, type});
        }
    }

    return true;
}

static bool parse_rco_remap(const char * data, std::unordered_map<ggml_type, ggml_type> & remap) {
    if (!data) {
        fprintf(stderr, "\n%s: missing remap specification\n\n", __func__);
        return false;
    }
    const std::string s(data);
    const size_t eq = s.find('=');
    if (eq == std::string::npos) {
        fprintf(stderr, "\n%s: malformed --rco-remap '%s' (expected SRC_TYPE=DST_TYPE)\n\n", __func__, data);
        return false;
    }
    const std::string src_s = trim_ascii(s.substr(0, eq));
    const std::string dst_s = trim_ascii(s.substr(eq + 1));
    if (src_s.empty() || dst_s.empty()) {
        fprintf(stderr, "\n%s: malformed --rco-remap '%s' (expected SRC_TYPE=DST_TYPE)\n\n", __func__, data);
        return false;
    }
    const ggml_type src_t = parse_ggml_type(src_s.c_str());
    if (src_t == GGML_TYPE_COUNT) {
        fprintf(stderr, "\n%s: invalid source type '%s' in --rco-remap '%s'\n\n", __func__, src_s.c_str(), data);
        return false;
    }
    const ggml_type dst_t = parse_ggml_type(dst_s.c_str());
    if (dst_t == GGML_TYPE_COUNT) {
        fprintf(stderr, "\n%s: invalid destination type '%s' in --rco-remap '%s'\n\n", __func__, dst_s.c_str(), data);
        return false;
    }
    remap[src_t] = dst_t;
    return true;
}

static bool parse_layer_prune(const char * data, std::vector<int> & prune_layers) {
    if (!data) {
        printf("\n%s: no layer pruning ids provided\n\n", __func__);
        return false;
    }

    const auto block_ids = string_split<std::string>(data, ',');
    for (const auto & block_id : block_ids) {
        int id;
        try {
            id = std::stoi(block_id);
        } catch (...) {
            id = -1;
        }
        if (id < 0) {
            printf("\n%s: invalid layer id '%s'\n\n", __func__, block_id.c_str());
            return false;
        }
        prune_layers.emplace_back(id);
    }

    sort(prune_layers.begin(), prune_layers.end());
    prune_layers.erase(std::unique(prune_layers.begin(), prune_layers.end()), prune_layers.end());
    return true;
}

static bool parse_target_bpw(const char * data, float & target_bpw) {
    if (!data) {
        printf("\n%s: no target bits per weight (bpw) provided\n\n", __func__);
        return false;
    }

    try {
        target_bpw = std::stof(data);
        if (!std::isfinite(target_bpw) || target_bpw < 0.0f || target_bpw > 16.0f) {
            printf("\n%s: target bits per weight (bpw) must be a number between 0.0 and 16.0\n\n", __func__);
            return false;
        }
    }
    catch (const std::exception & e) {
        printf("\n%s: '%s' is not valid. Target bits per weight (bpw) must be a number between 0.0 and 16.0\n\n", __func__, data);
        return false;
    }

    return true;
}

static bool parse_target_size(const char * data, int64_t & target_size) {
    if (!data) {
        printf("\n%s: no target file size provided\n\n", __func__);
        return false;
    }

    char * end = nullptr;
    const double val = std::strtod(data, &end);
    if (end == data || !std::isfinite(val) || val < 0) {
        printf("\n%s: invalid target file size '%s'\n\n", __func__, data);
        return false;
    }

    std::string suffix(end);
    for (auto & c : suffix) { c = std::tolower(c); }

    int64_t mul = 0;
    if (suffix.empty() || suffix == "b") {
        mul = 1;
    } else if (suffix == "k" || suffix == "kib") {
        mul = 1024;
    } else if (suffix == "m" || suffix == "mib") {
        mul = 1024 * 1024;
    } else if (suffix == "g" || suffix == "gib") {
        mul = 1024 * 1024 * 1024;
    } else if (suffix == "t" || suffix == "tib") {
        mul = 1024LL * 1024 * 1024 * 1024;
    } else {
        printf("\n%s: invalid unit '%s' in '%s'. Allowed: b, k or kib, m or mib, g or gib, t or tib\n\n", __func__, suffix.c_str(), data);
        return false;
    }

    if (val * mul >= (double)INT64_MAX) {
        printf("\n%s: invalid target file size '%s'\n\n", __func__, data);
        return false;
    }

    target_size = (int64_t)(val * mul);
    return true;
}

static bool parse_target_exclude(const char * data, std::vector<ggml_type> & target_exclude) {
    if (!data) {
        printf("\n%s: no quant types provided\n\n", __func__);
        return false;
    }

    const auto tokens = string_split<std::string>(data, ',');
    for (const auto & token : tokens) {
        ggml_type type = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * name = ggml_type_name((ggml_type)i);
            if (name && striequals(name, token.c_str())) {
                type = (ggml_type)i;
                break;
            }
        }

        if (type == GGML_TYPE_COUNT) {
            const bool numeric = !token.empty() && std::all_of(token.begin(), token.end(), [](unsigned char c) { return std::isdigit(c); });
            const long ordinal = numeric ? std::strtol(token.c_str(), nullptr, 10) : -1;
            if (ordinal >= 0 && ordinal < GGML_TYPE_COUNT) {
                type = (ggml_type)ordinal;
            }
        }

        if (type == GGML_TYPE_COUNT) {
            printf("\n%s: invalid quant type '%s' for --target-exclude\n\n", __func__, token.c_str());
            return false;
        }

        if (std::find(target_exclude.begin(), target_exclude.end(), type) == target_exclude.end()) {
            target_exclude.emplace_back(type);
        }
    }

    return true;
}

static const char * get_ftype(const float bpw) {
    const std::map<float, const char *> quant_bpw = {
        {1.5625, "IQ1_S"},
        {1.7500, "IQ1_M"},
        {2.0625, "IQ2_XXS"},
        {2.3125, "IQ2_XS"},
        {2.5625, "IQ2_S"},
        {2.6250, "Q2_K"},
        {3.0625, "IQ3_XXS"},
        {3.4375, "Q3_K"},
        {4.2500, "IQ4_XS"},
        {4.5000, "Q4_K"},
        {5.5000, "Q5_K"},
        {6.5625, "Q6_K"},
        {8.5000, "Q8_0"},
        {16.0000, "F16"}
    };

    return quant_bpw.lower_bound(bpw)->second;
}

static std::atomic<int> interrupt_signal{ 0 };

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
// try to save the state checkpoint if interrupted while scoring
static void signal_handler(int signo) {
    int expected = 0;
    interrupt_signal.compare_exchange_strong(expected, signo);
}
#endif

static bool is_interrupted(void * /*data*/) { return interrupt_signal.load() != 0; }

// satisfies -Wmissing-declarations
int llama_quantize(int argc, char ** argv);

int llama_quantize(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 3) {
        usage(argv[0]);
    }

    llama_model_quantize_params params = llama_model_quantize_default_params();

    int arg_idx = 1;
    std::string imatrix_file;
    std::vector<std::string> included_weights;
    std::vector<std::string> excluded_weights;
    std::vector<llama_model_kv_override> kv_overrides;
    std::vector<tensor_type_option> tensor_type_opts;
    std::vector<int> prune_layers;
    std::vector<ggml_type> target_exclude;
    std::vector<tensor_type_option> exact_tensor_type_opts;
    std::unordered_map<ggml_type, ggml_type> rco_remaps;
    std::string rco_allocation_file;
    std::string dump_allocation_file;
    float target_bpw = -1.0f;
    int64_t target_size = -1;

    for (; arg_idx < argc && strncmp(argv[arg_idx], "--", 2) == 0; arg_idx++) {
        if (strcmp(argv[arg_idx], "--leave-output-tensor") == 0) {
            params.quantize_output_tensor = false;
        } else if (strcmp(argv[arg_idx], "--output-tensor-type") == 0) {
            if (arg_idx < argc-1) {
                params.output_tensor_type = parse_ggml_type(argv[++arg_idx]);
                if (params.output_tensor_type == GGML_TYPE_COUNT) {
                    usage(argv[0]);
                }
            } else {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--token-embedding-type") == 0) {
            if (arg_idx < argc-1) {
                params.token_embedding_type = parse_ggml_type(argv[++arg_idx]);
                if (params.token_embedding_type == GGML_TYPE_COUNT) {
                    usage(argv[0]);
                }
            } else {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--tensor-type") == 0) {
            if (arg_idx == argc-1 || !parse_tensor_type(argv[++arg_idx], tensor_type_opts)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--tensor-type-file") == 0) {
            if (arg_idx == argc-1 || !parse_tensor_type_file(argv[++arg_idx], tensor_type_opts)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--rco-allocation") == 0) {
            if (arg_idx == argc-1) {
                usage(argv[0]);
            }
            rco_allocation_file = argv[++arg_idx];
            if (!parse_rco_allocation_file(rco_allocation_file.c_str(), exact_tensor_type_opts)) {
                return 1;
            }
        } else if (strcmp(argv[arg_idx], "--rco-remap") == 0) {
            if (arg_idx == argc-1 || !parse_rco_remap(argv[++arg_idx], rco_remaps)) {
                return 1;
            }
        } else if (strcmp(argv[arg_idx], "--dump-allocation") == 0) {
            if (arg_idx == argc-1) {
                usage(argv[0]);
            }
            dump_allocation_file = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "--target-bpw") == 0) {
            if (arg_idx == argc-1 || !parse_target_bpw(argv[++arg_idx], target_bpw)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--target-size") == 0) {
            if (arg_idx == argc-1 || !parse_target_size(argv[++arg_idx], target_size)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--target-exclude") == 0) {
            if (arg_idx == argc-1 || !parse_target_exclude(argv[++arg_idx], target_exclude)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--state-file") == 0) {
            if (arg_idx + 1 < argc && argv[arg_idx + 1][0] != '-') {
                params.state_file = argv[++arg_idx];
            } else {
                static char empty[] = "";
                params.state_file = empty;
            }
        } else if (strcmp(argv[arg_idx], "--prune-layers") == 0) {
            if (arg_idx == argc-1 || !parse_layer_prune(argv[++arg_idx], prune_layers)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--override-kv") == 0) {
            if (arg_idx == argc-1 || !string_parse_kv_override(argv[++arg_idx], kv_overrides)) {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--dry-run") == 0) {
            params.dry_run = true;
        } else if (strcmp(argv[arg_idx], "--allow-requantize") == 0) {
            params.allow_requantize = true;
        } else if (strcmp(argv[arg_idx], "--pure") == 0) {
            params.pure = true;
        } else if (strcmp(argv[arg_idx], "--imatrix") == 0) {
            if (arg_idx < argc-1) {
                imatrix_file = argv[++arg_idx];
            } else {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--include-weights") == 0) {
            if (arg_idx < argc-1) {
                included_weights.emplace_back(argv[++arg_idx]);
            } else {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--exclude-weights") == 0) {
            if (arg_idx < argc-1) {
                excluded_weights.emplace_back(argv[++arg_idx]);
            } else {
                usage(argv[0]);
            }
        } else if (strcmp(argv[arg_idx], "--keep-split") == 0) {
            params.keep_split = true;
        } else if (strcmp(argv[arg_idx], "--max-buffer-size") == 0) {
            if (arg_idx == argc-1) {
                usage(argv[0]);
            }
            const int mib = atoi(argv[++arg_idx]);
            if (mib <= 0) {
                fprintf(stderr, "%s: invalid --max-buffer-size '%s'\n", __func__, argv[arg_idx]);
                return 1;
            }
            params.max_buf_size = (size_t) mib * 1024 * 1024;
        } else {
            usage(argv[0]);
        }
    }

    if (argc - arg_idx < 2) {
        printf("%s: bad arguments\n", argv[0]);
        usage(argv[0]);
    }
    if (!included_weights.empty() && !excluded_weights.empty()) {
        usage(argv[0]);
    }
    if (target_bpw != -1.0f && target_size != -1) {
        usage(argv[0]);
    }
    if (!rco_remaps.empty() && rco_allocation_file.empty()) {
        fprintf(stderr, "%s: error: --rco-remap requires --rco-allocation\n", __func__);
        return 1;
    }

    size_t n_rco_remapped = 0;
    if (!exact_tensor_type_opts.empty() && !rco_remaps.empty()) {
        for (auto & opt : exact_tensor_type_opts) {
            auto it = rco_remaps.find(opt.type);
            if (it != rco_remaps.end() && it->second != opt.type) {
                opt.type = it->second;
                ++n_rco_remapped;
            }
        }
    }
    if (!rco_allocation_file.empty()) {
        fprintf(stderr, "%s: rco-allocation: loaded %zu entries from '%s', %zu remapped\n",
            __func__, exact_tensor_type_opts.size(), rco_allocation_file.c_str(), n_rco_remapped);
    }

    std::vector<std::string> imatrix_datasets;
    std::unordered_map<std::string, std::vector<float>> values_data;
    std::unordered_map<std::string, std::vector<float>> activations_data;
    std::unordered_map<std::string, std::vector<float>> statistics_data;
    std::vector<std::string> stats_schema;
    int m_last_call = prepare_imatrix(imatrix_file, imatrix_datasets, included_weights, excluded_weights, values_data, activations_data, statistics_data, stats_schema);

    std::vector<llama_model_imatrix_data> vdata;
    std::vector<llama_model_imatrix_data> adata;
    std::vector<llama_model_imatrix_data> sdata;
    std::vector<const char *> sschema;
    std::vector<llama_model_tensor_override> tto;
    std::vector<llama_model_tensor_override> exact_tto;

    if (!values_data.empty()) {
        vdata.reserve(values_data.size() + 1);
        for (const auto & kv : values_data) { vdata.push_back({kv.first.c_str(), kv.second.data(), kv.second.size()}); }
        vdata.push_back({nullptr, nullptr, 0});  // array terminator
        params.imatrix = vdata.data();
        {
            llama_model_kv_override kvo;
            std::strcpy(kvo.key, LLM_KV_QUANTIZE_IMATRIX_FILE);
            kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            const std::string fname_imatrix = std::filesystem::path(imatrix_file).filename().string();
            strncpy(kvo.val_str, fname_imatrix.c_str(), 127);
            kvo.val_str[127] = '\0';
            kv_overrides.emplace_back(std::move(kvo));
        }
        if (!imatrix_datasets.empty()) {
            llama_model_kv_override kvo;
            // TODO: list multiple datasets when there are more than one
            std::strcpy(kvo.key, LLM_KV_QUANTIZE_IMATRIX_DATASET);
            kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            const std::string fname_dataset = std::filesystem::path(imatrix_datasets[0]).filename().string();
            strncpy(kvo.val_str, fname_dataset.c_str(), 127);
            kvo.val_str[127] = '\0';
            kv_overrides.emplace_back(std::move(kvo));
        }
        {
            llama_model_kv_override kvo;
            std::strcpy(kvo.key, LLM_KV_QUANTIZE_IMATRIX_N_ENTRIES);
            kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo.val_i64 = values_data.size();
            kv_overrides.emplace_back(std::move(kvo));
        }
        if (m_last_call > 0) {
            llama_model_kv_override kvo;
            std::strcpy(kvo.key, LLM_KV_QUANTIZE_IMATRIX_N_CHUNKS);
            kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo.val_i64 = m_last_call;
            kv_overrides.emplace_back(std::move(kvo));
        }
    }
    if (!activations_data.empty()) {
        adata.reserve(activations_data.size() + 1);
        for (const auto & kv : activations_data) { adata.push_back({kv.first.c_str(), kv.second.data(), kv.second.size()}); }
        adata.push_back({nullptr, nullptr, 0});  // array terminator
        params.activations = adata.data();
    }
    if (!statistics_data.empty()) {
        sdata.reserve(statistics_data.size() + 1);
        for (const auto & kv : statistics_data) { sdata.push_back({kv.first.c_str(), kv.second.data(), kv.second.size()}); }
        sdata.push_back({nullptr, nullptr, 0});  // array terminator
        params.statistics = sdata.data();
        sschema.reserve(stats_schema.size() + 1);
        for (const auto & name : stats_schema) { sschema.push_back(name.c_str()); }
        sschema.push_back(nullptr);  // array terminator
        params.stats_schema = sschema.data();
    }
    if (!kv_overrides.empty()) {
        kv_overrides.emplace_back();
        kv_overrides.back().key[0] = 0;
        params.kv_overrides = kv_overrides.data();
    }
    if (!tensor_type_opts.empty()) {
        tto.reserve(tensor_type_opts.size() + 1);
        for (const auto & tt : tensor_type_opts) { tto.push_back({tt.name.c_str(), tt.type}); }
        tto.push_back({nullptr, GGML_TYPE_COUNT});  // array terminator
        params.tt_overrides = tto.data();
    }
    if (!exact_tensor_type_opts.empty()) {
        exact_tto.reserve(exact_tensor_type_opts.size() + 1);
        for (const auto & tt : exact_tensor_type_opts) { exact_tto.push_back({tt.name.c_str(), tt.type}); }
        exact_tto.push_back({nullptr, GGML_TYPE_COUNT});  // array terminator
        params.exact_tt_overrides = exact_tto.data();
    }
    if (!dump_allocation_file.empty()) {
        params.dump_allocation_file = dump_allocation_file.c_str();
    }
    if (!target_exclude.empty()) {
        target_exclude.push_back(GGML_TYPE_COUNT);  // array terminator
        params.target_exclude = target_exclude.data();
    }
    if (!prune_layers.empty()) {
        prune_layers.push_back(-1);  // array terminator
        params.prune_layers = prune_layers.data();
    }
    if (target_bpw != -1.0f) {
        params.target_bpw = target_bpw;
    }
    if (target_size != -1) {
        params.target_size = target_size;
    }

    llama_backend_init();

    // parse command line arguments
    const std::string fname_inp = argv[arg_idx];
    arg_idx++;
    std::string fname_out;

    std::string ftype_str;
    std::string suffix = ".gguf";
    std::vector<const char *> tmp_argv(argv, argv + argc);
    if (try_parse_ftype(argv[arg_idx], params.ftype, ftype_str)) {
        // argv[arg_idx] is the ftype directly: <input> <ftype>
        if (!params.dry_run) {
            std::string fpath;
            const size_t pos = fname_inp.find_last_of("/\\");
            if (pos != std::string::npos) {
                fpath = fname_inp.substr(0, pos + 1);
            }

            // export as [inp path]/ggml-model-[ftype]. Only add extension if there is no splitting
            fname_out = fpath + "ggml-model-" + ftype_str;
            if (!params.keep_split) {
                fname_out += suffix;
            }
        }
        arg_idx++;
        if (ftype_str == "COPY") {
            params.only_copy = true;
        }
    } else {
        // argv[arg_idx] is not a valid ftype, so treat it as output path: <input> <output> <ftype>
        fname_out = argv[arg_idx];
        if (params.keep_split && fname_out.find(suffix) != std::string::npos) {
            fname_out = fname_out.substr(0, fname_out.length() - suffix.length());
        }
        arg_idx++;

        // If --target-bpw or --target-size are set, select a quantization type and ignore any user specified type
        if (params.target_bpw != -1.0f || params.target_size != -1) {
            auto * ftype = params.target_bpw != -1.0f ? const_cast<char *>(get_ftype(params.target_bpw)) : const_cast<char *>("F16");
            bool added_type = false;
            if (argc == arg_idx) {
                tmp_argv.push_back(ftype);
                added_type = true;
            } else {
                tmp_argv[arg_idx] = ftype;
            }
            tmp_argv.push_back(nullptr);
            argv = const_cast<char **>(tmp_argv.data());
            if (added_type) {
                argc++;
            }
        } else if (argc <= arg_idx) {
            fprintf(stderr, "%s: missing ftype\n", __func__);
            return 1;
        }
        if (!try_parse_ftype(argv[arg_idx], params.ftype, ftype_str)) {
            fprintf(stderr, "%s: invalid ftype '%s'\n", __func__, argv[arg_idx]);
            return 1;
        }
        if (ftype_str == "COPY") {
           params.only_copy = true;
        }
        arg_idx++;
    }

    // parse nthreads
    if (argc > arg_idx) {
        try {
            params.nthread = std::stoi(argv[arg_idx]);
        }
        catch (const std::exception & e) {
            fprintf(stderr, "%s: invalid nthread '%s' (%s)\n", __func__, argv[arg_idx], e.what());
            return 1;
        }
    }

    if (!params.dry_run) {
        if (std::error_code ec; std::filesystem::equivalent(fname_inp, fname_out, ec)) {
            fprintf(stderr, "%s: error: input and output files are the same: '%s'\n", __func__, fname_inp.c_str());
            return 1;
        }
    }

    llama_print_build_info(llama_version());

    if (params.dry_run) {
        fprintf(stderr, "%s: calculating quantization size for '%s' as %s", __func__, fname_inp.c_str(), ftype_str.c_str());
    } else {
        fprintf(stderr, "%s: quantizing '%s' to '%s' as %s", __func__, fname_inp.c_str(), fname_out.c_str(), ftype_str.c_str());
    }

    if (params.nthread > 0) {
        fprintf(stderr, " using %d threads", params.nthread);
    }
    fprintf(stderr, "\n");

    // handle SIGINT and SIGTERM
    {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset(&sigint_action.sa_mask);
        sigint_action.sa_flags = SA_RESTART;
        sigaction(SIGINT, &sigint_action, nullptr);
        sigaction(SIGTERM, &sigint_action, nullptr);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
        params.abort_callback = is_interrupted;
    }

    const int64_t t_main_start_us = llama_time_us();

    int64_t t_quantize_us = 0;

    // load the model
    {
        const int64_t t_start_us = llama_time_us();

        if (llama_model_quantize(fname_inp.c_str(), fname_out.c_str(), &params)) {
            fprintf(stderr, "%s: failed to quantize model from '%s'\n", __func__, fname_inp.c_str());
            const int signo = interrupt_signal.load();
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
            // ensure that a calling shell or script stops too...
            if (signo) {
                signal(signo, SIG_DFL);
                raise(signo);
            }
#endif
            // ...as a shell reports a process that the signal killed
            return signo ? 128 + signo : 1;
        }

        t_quantize_us = llama_time_us() - t_start_us;
    }

    // report timing
    {
        const int64_t t_main_end_us = llama_time_us();

        printf("\n");
        printf("%s: quantize time = %8.2f ms\n", __func__, t_quantize_us/1000.0);
        printf("%s:    total time = %8.2f ms\n", __func__, (t_main_end_us - t_main_start_us)/1000.0);
    }

    llama_backend_free();

    return 0;
}
