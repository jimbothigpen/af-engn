#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// native PII tracer (perplexity-ai/PII-Tracer, PiiMaskingModel checkpoints)
//
// The token-classification and sensitivity heads, and the constrained BIOES
// Viterbi decoder, run on the CPU over the per-token hidden states of a
// non-causal backbone. This module owns the head weights and the decoder; it
// never calls into llama_* except during init().

// per-request knobs, copied by value into the task (no pointers)
struct server_pii_params {
    std::string text; // the request text, needed for span offsets and masking
    bool return_masked = true;
    // override the transition biases of this request; absent = the model's values
    std::optional<float> viterbi_b_bias;
    std::optional<float> viterbi_e_bias;
};

// one predicted span, offsets in UTF-8 codepoints of the input text
struct server_pii_span {
    std::string label;   // e.g. "private_person", without the BIOES prefix
    int32_t     start = 0;
    int32_t     end   = 0;
    std::string text;
    float       score = 0.0f;
};

// tracer output: spans + document sensitivity + optionally the masked text
struct server_pii_result {
    std::vector<server_pii_span> spans;
    float       sensitivity     = 0.0f;
    bool        has_sensitivity = false;
    bool        has_masked      = false;
    std::string masked_text;
    int32_t     n_tokens = 0;
};

// immutable after init(); one instance per loaded model, used only by the processing thread
class server_pii_context {
public:
    server_pii_context();
    ~server_pii_context();

    server_pii_context(const server_pii_context &) = delete;
    server_pii_context & operator=(const server_pii_context &) = delete;

    // read the heads from an external heads.safetensors sidecar (heads_path) or,
    // when heads_path is empty, from the F32 tensors embedded in the model
    //
    // the labels come from config_path, then from the "pii.labels" metadata of
    // the model, then from the canonical PII-Tracer list
    //
    // throws std::runtime_error on malformed metadata or bad head geometry;
    // a model without PII heads yields a disabled context, not an error
    void init(const llama_model * model, const std::string & heads_path = "", const std::string & config_path = "");

    // standalone initialization from external heads/config files (without a GGUF model),
    // primarily for unit testing the CPU heads, Viterbi decoder, and span mapper
    void init_from_files(int32_t hidden_size, const std::string & heads_path, const std::string & config_path = "", const llama_vocab * vocab = nullptr);

    bool enabled() const;

    // number of hidden elements per token the heads consume (0 when disabled)
    int32_t n_embd_pooled() const;

    // project and decode. runs on the processing thread.
    // embeddings: n_tokens * n_embd_pooled() row-major per-token hidden states
    // returns false and fills err on bad input; the raw embeddings are never stored
    bool process(
            const std::string & text,
            const std::vector<llama_token> & tokens,
            const std::vector<float> & embeddings,
            const server_pii_params & params,
            server_pii_result & out,
            std::string & err) const;

    // same as process(), accepting pre-decoded token byte pieces directly (for unit tests)
    bool process_pieces(
            const std::string & text,
            const std::vector<std::string> & pieces,
            const std::vector<float> & embeddings,
            const server_pii_params & params,
            server_pii_result & out,
            std::string & err) const;

private:
    struct impl;
    std::shared_ptr<const impl> state;
};
