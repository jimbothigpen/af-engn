#include "server-pii.h"

#include "../../src/llama-ext.h"
#include "../../src/llama-model.h"

#include "json.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

// the 37 BIOES labels of perplexity-ai/PII-Tracer, used when the model and the
// optional config carry none
const std::vector<std::string> & canonical_labels() {
    static const std::vector<std::string> labels = {
        "O",
        "B-private_person", "I-private_person", "E-private_person", "S-private_person",
        "B-private_email",  "I-private_email",  "E-private_email",  "S-private_email",
        "B-private_phone",  "I-private_phone",  "E-private_phone",  "S-private_phone",
        "B-private_address","I-private_address","E-private_address","S-private_address",
        "B-private_url",    "I-private_url",    "E-private_url",    "S-private_url",
        "B-private_date",   "I-private_date",   "E-private_date",   "S-private_date",
        "B-account_number", "I-account_number", "E-account_number", "S-account_number",
        "B-secret",         "I-secret",         "E-secret",         "S-secret",
        "B-other_pii",      "I-other_pii",      "E-other_pii",      "S-other_pii",
    };
    return labels;
}

bool is_span_whitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool all_finite(const std::vector<float> & v) {
    for (const float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// RFC 3629 UTF-8 sequence length at text[b]; returns 1 for any invalid/truncated byte
size_t utf8_seq_len(const std::string & text, size_t b) {
    const size_t n = text.size();
    const unsigned char c0 = (unsigned char) text[b];
    if (c0 < 0x80) {
        return 1;
    }
    if (c0 >= 0xC2 && c0 <= 0xDF) {
        if (b + 1 < n && ((unsigned char) text[b + 1] & 0xC0) == 0x80) {
            return 2;
        }
        return 1;
    }
    if (c0 >= 0xE0 && c0 <= 0xEF) {
        if (b + 2 < n) {
            const unsigned char c1 = (unsigned char) text[b + 1];
            const unsigned char c2 = (unsigned char) text[b + 2];
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 &&
                !(c0 == 0xE0 && c1 < 0xA0) &&
                !(c0 == 0xED && c1 > 0x9F)) {
                return 3;
            }
        }
        return 1;
    }
    if (c0 >= 0xF0 && c0 <= 0xF4) {
        if (b + 3 < n) {
            const unsigned char c1 = (unsigned char) text[b + 1];
            const unsigned char c2 = (unsigned char) text[b + 2];
            const unsigned char c3 = (unsigned char) text[b + 3];
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80 &&
                !(c0 == 0xF0 && c1 < 0x90) &&
                !(c0 == 0xF4 && c1 > 0x8F)) {
                return 4;
            }
        }
        return 1;
    }
    return 1;
}

float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

//
// file helpers, for the external sidecar heads and config
//

uint32_t read_u32_le(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t read_u64_le(const uint8_t * p) {
    return (uint64_t) read_u32_le(p) | ((uint64_t) read_u32_le(p + 4) << 32);
}

std::vector<uint8_t> read_file_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("PII: cannot open " + path);
    }
    const std::streamsize size = f.tellg();
    if (size < 0) {
        throw std::runtime_error("PII: cannot stat " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes((size_t) size);
    if (size > 0 && !f.read((char *) bytes.data(), size)) {
        throw std::runtime_error("PII: cannot read " + path);
    }
    return bytes;
}

//
// byte offset <-> UTF-8 codepoint offset
//

struct byte_char_map {
    std::vector<int32_t> boundary; // codepoint index of the character containing each byte (boundary[n] = total codepoints)
    std::vector<size_t>  offset;   // byte offset of the first byte of each codepoint (offset[total] = n)

    void build(const std::string & text) {
        const size_t n = text.size();
        boundary.assign(n + 1, 0);
        offset.clear();
        int32_t k = 0;
        size_t b = 0;
        while (b < n) {
            offset.push_back(b);
            const size_t len = utf8_seq_len(text, b);
            // continuation bytes map to the character that contains them
            for (size_t j = 0; j < len && b + j < n; ++j) {
                boundary[b + j] = k;
            }
            b += len;
            ++k;
        }
        boundary[n] = k;
        offset.push_back(n);
    }

    int32_t start_of(size_t byte_start) const {
        return boundary[byte_start];
    }

    int32_t end_of(size_t byte_end) const {
        // byte_end is one past the last byte of the span; if it lands inside a
        // multi-byte codepoint (split BPE token), snap outward to include the full codepoint
        const size_t n = boundary.size() - 1;
        if (byte_end >= n) {
            return boundary[n];
        }
        const int32_t cp = boundary[byte_end];
        if (offset[(size_t) cp] < byte_end) {
            return cp + 1;
        }
        return cp;
    }

    // byte offset of the first byte of codepoint c (the end of the text when c == size)
    size_t byte_of(int32_t c) const {
        if (c <= 0) {
            return 0;
        }
        if ((size_t) c >= offset.size()) {
            return boundary.size() - 1;
        }
        return offset[(size_t) c];
    }
};

struct byte_span {
    size_t start = 0;
    size_t end   = 0;
};

struct decoded_piece {
    std::string bytes;
    bool        from_special = false;
};

std::vector<decoded_piece> tokens_to_pieces(
        const std::vector<llama_token> & tokens,
        const llama_vocab * vocab) {
    std::vector<decoded_piece> out(tokens.size());
    if (vocab == nullptr) {
        return out;
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::string piece;
        piece.resize(64);
        int got = llama_token_to_piece(vocab, tokens[i], &piece[0], (int32_t) piece.size(), 0, false);
        if (got < 0) {
            piece.resize((size_t) -got);
            got = llama_token_to_piece(vocab, tokens[i], &piece[0], (int32_t) piece.size(), 0, false);
        }
        bool from_special = false;
        if (got == 0) {
            piece.resize(64);
            got = llama_token_to_piece(vocab, tokens[i], &piece[0], (int32_t) piece.size(), 0, true);
            if (got < 0) {
                piece.resize((size_t) -got);
                got = llama_token_to_piece(vocab, tokens[i], &piece[0], (int32_t) piece.size(), 0, true);
            }
            from_special = got > 0;
        }
        piece.resize(got > 0 ? (size_t) got : 0);
        out[i] = {std::move(piece), from_special};
    }
    return out;
}

// map each token piece to the bytes it occupies in the original text
//
// llama_token_to_piece() of a byte-level BPE vocab returns the raw bytes of the
// token, so the pieces of the prompt concatenate to the prompt itself. Walk the
// pieces contiguously and fall back to a forward search when a non-special piece
// does not line up (merged normalized forms). Special tokens only advance pos if
// they match literally at pos (so synthetic BOS/EOS do not jump forward).
std::vector<byte_span> pieces_byte_offsets(
        const std::string & text,
        const std::vector<decoded_piece> & pieces) {
    std::vector<byte_span> out(pieces.size());
    size_t pos = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const std::string & piece = pieces[i].bytes;
        if (piece.empty()) {
            out[i] = {pos, pos};
            continue;
        }
        if (pos + piece.size() <= text.size() && text.compare(pos, piece.size(), piece) == 0) {
            out[i] = {pos, pos + piece.size()};
            pos += piece.size();
            continue;
        }
        if (pieces[i].from_special) {
            out[i] = {pos, pos};
            continue;
        }
        const size_t found = text.find(piece, pos);
        if (found == std::string::npos) {
            out[i] = {pos, pos};
            continue;
        }
        out[i] = {found, found + piece.size()};
        pos = found + piece.size();
    }
    return out;
}

void strip_span_whitespace(const std::string & text, byte_span & span) {
    while (span.start < span.end && is_span_whitespace(text[span.start])) {
        ++span.start;
    }
    while (span.end > span.start && is_span_whitespace(text[span.end - 1])) {
        --span.end;
    }
}

//
// head weights
//

struct pii_heads {
    bool ok = false;
    int64_t hidden     = 0;
    int64_t num_labels = 0;
    std::vector<float> token_weight; // [num_labels, hidden], row-major
    std::vector<float> token_bias;   // [num_labels]
    std::vector<float> sens_weight;  // [hidden]
    float              sens_bias = 0.0f;
};

bool host_f32_tensor(const ggml_tensor * t, int64_t expect_ne0, int64_t expect_ne1, std::vector<float> & out) {
    if (t == nullptr || t->type != GGML_TYPE_F32) {
        return false;
    }
    if (t->ne[0] != expect_ne0 || t->ne[1] != expect_ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
        return false;
    }
    const size_t n = (size_t) (expect_ne0 * expect_ne1);
    out.resize(n);
    ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    if (!all_finite(out)) {
        throw std::runtime_error("PII: non-finite values in embedded tensor '" + std::string(t->name) + "'");
    }
    return true;
}

bool lookup_embedded_heads(const llama_model * model, int64_t hidden, int64_t num_labels, pii_heads & heads) {
    const auto & tmap = llama_internal_get_tensor_map(model);
    const ggml_tensor * tw = nullptr;
    const ggml_tensor * tb = nullptr;
    const ggml_tensor * sw = nullptr;
    const ggml_tensor * sb = nullptr;
    for (const auto & kv : tmap) {
        if        (kv.first == "pii.token_cls_head.weight") {
            tw = kv.second;
        } else if (kv.first == "pii.token_cls_head.bias") {
            tb = kv.second;
        } else if (kv.first == "pii.sensitivity_head.weight") {
            sw = kv.second;
        } else if (kv.first == "pii.sensitivity_head.bias") {
            sb = kv.second;
        }
    }
    if (tw == nullptr || tb == nullptr || sw == nullptr || sb == nullptr) {
        return false;
    }
    if (!host_f32_tensor(tw, hidden, num_labels, heads.token_weight) ||
        !host_f32_tensor(tb, num_labels, 1, heads.token_bias) ||
        !host_f32_tensor(sw, hidden, 1, heads.sens_weight)) {
        return false;
    }
    std::vector<float> sbuf;
    if (!host_f32_tensor(sb, 1, 1, sbuf)) {
        return false;
    }
    heads.sens_bias = sbuf[0];
    return true;
}

// heads.safetensors sidecar, F32 only
pii_heads load_heads_safetensors(const std::string & path, int64_t hidden, int64_t num_labels) {
    const std::vector<uint8_t> bytes = read_file_bytes(path);
    if (bytes.size() < 8) {
        throw std::runtime_error("PII: truncated safetensors: " + path);
    }
    const uint64_t header_len = read_u64_le(bytes.data());
    if (header_len < 2 || header_len > bytes.size() - 8) {
        throw std::runtime_error("PII: invalid safetensors header length: " + path);
    }
    const std::string header((const char *) bytes.data() + 8, (size_t) header_len);
    const size_t data_off = 8 + (size_t) header_len;
    const size_t data_len = bytes.size() - data_off;

    common_json j;
    try {
        j = common_json::parse(header);
    } catch (const std::exception & e) {
        throw std::runtime_error("PII: invalid safetensors header JSON (" + std::string(e.what()) + "): " + path);
    }
    if (!j.is_object()) {
        throw std::runtime_error("PII: safetensors header is not an object: " + path);
    }

    pii_heads heads;
    heads.hidden     = hidden;
    heads.num_labels = num_labels;

    std::vector<float> tmp_w, tmp_b, tmp_sw, tmp_sb;
    struct req {
        const char * key;
        std::vector<int64_t> shape;
        std::vector<float> * dst;
    };
    const req reqs[] = {
        {"token_cls_head.weight",   {num_labels, hidden}, &tmp_w},
        {"token_cls_head.bias",     {num_labels},         &tmp_b},
        {"sensitivity_head.weight", {1, hidden},          &tmp_sw},
        {"sensitivity_head.bias",   {1},                  &tmp_sb},
    };

    for (const req & r : reqs) {
        if (!j.contains(r.key)) {
            throw std::runtime_error("PII: missing safetensors tensor '" + std::string(r.key) + "': " + path);
        }
        const common_json & e = j.at(r.key);
        if (!e.is_object() || !e.contains("dtype") || !e.contains("shape") || !e.contains("data_offsets")) {
            throw std::runtime_error("PII: malformed safetensors entry '" + std::string(r.key) + "': " + path);
        }
        if (!e.at("dtype").is_string() || e.at("dtype").get<std::string>() != "F32") {
            throw std::runtime_error("PII: non-F32 safetensors tensor '" + std::string(r.key) + "': " + path);
        }
        const common_json & shape = e.at("shape");
        if (!shape.is_array() || shape.size() != r.shape.size()) {
            throw std::runtime_error("PII: bad shape rank for '" + std::string(r.key) + "': " + path);
        }
        int64_t numel = 1;
        for (size_t k = 0; k < shape.size(); ++k) {
            if (!shape[k].is_number_integer() || shape[k].get<long long>() != r.shape[k]) {
                throw std::runtime_error("PII: shape mismatch for '" + std::string(r.key) + "': " + path);
            }
            numel *= r.shape[k];
        }
        const common_json & offs = e.at("data_offsets");
        if (!offs.is_array() || offs.size() != 2 || !offs[0].is_number_integer() || !offs[1].is_number_integer()) {
            throw std::runtime_error("PII: bad data_offsets for '" + std::string(r.key) + "': " + path);
        }
        const long long s_raw = offs[0].get<long long>();
        const long long t_raw = offs[1].get<long long>();
        if (s_raw < 0 || t_raw < 0) {
            throw std::runtime_error("PII: negative data_offsets for '" + std::string(r.key) + "': " + path);
        }
        const uint64_t s = (uint64_t) s_raw;
        const uint64_t t = (uint64_t) t_raw;
        if (s > t || t > data_len || t - s != (uint64_t) numel * 4) {
            throw std::runtime_error("PII: out-of-range data_offsets for '" + std::string(r.key) + "': " + path);
        }
        std::vector<float> tmp((size_t) numel);
        std::memcpy(tmp.data(), bytes.data() + data_off + s, (size_t) numel * 4);
        if (!all_finite(tmp)) {
            throw std::runtime_error("PII: non-finite values in safetensors tensor '" + std::string(r.key) + "': " + path);
        }
        *r.dst = std::move(tmp);
    }

    heads.token_weight = std::move(tmp_w);
    heads.token_bias   = std::move(tmp_b);
    heads.sens_weight  = std::move(tmp_sw);
    heads.sens_bias    = tmp_sb[0];
    heads.ok           = true;
    return heads;
}

//
// labels + decoder
//

void validate_labels(const std::vector<std::string> & labels) {
    if (labels.empty()) {
        throw std::runtime_error("PII: labels array is empty");
    }
    std::unordered_set<std::string> seen;
    std::unordered_map<std::string, int> masks;
    bool has_o = false;
    for (const std::string & l : labels) {
        if (l.empty()) {
            throw std::runtime_error("PII: empty label");
        }
        if (!seen.insert(l).second) {
            throw std::runtime_error("PII: duplicate label '" + l + "'");
        }
        if (l == "O") {
            has_o = true;
            continue;
        }
        if (l.size() < 3 || l[1] != '-') {
            throw std::runtime_error("PII: malformed label '" + l + "'");
        }
        const char p = l[0];
        if (p != 'B' && p != 'I' && p != 'E' && p != 'S') {
            throw std::runtime_error("PII: malformed label prefix in '" + l + "'");
        }
        masks[l.substr(2)] |= 1 << (p == 'B' ? 0 : p == 'I' ? 1 : p == 'E' ? 2 : 3);
    }
    if (!has_o) {
        throw std::runtime_error("PII: labels must contain 'O'");
    }
    for (const auto & kv : masks) {
        if (kv.second != 0xF) {
            throw std::runtime_error("PII: label type '" + kv.first + "' lacks full B/I/E/S coverage");
        }
    }
}

struct pii_labels {
    std::vector<std::string> labels;
};

struct viterbi_decoder {
    int C = 0;
    std::vector<std::string> labels;
    std::vector<int> begin_states; // O, B-*, S-*
    std::vector<int> end_states;   // O, E-*, S-*
    // trans[to * C + from]: 0 when legal, +inf when forbidden
    std::vector<float> trans;

    void init(const std::vector<std::string> & lab, float b_bias, float e_bias) {
        labels = lab;
        C      = (int) labels.size();
        begin_states.clear();
        end_states.clear();
        for (int i = 0; i < C; ++i) {
            if (labels[i] == "O" || labels[i][0] == 'B' || labels[i][0] == 'S') {
                begin_states.push_back(i);
            }
            if (labels[i] == "O" || labels[i][0] == 'E' || labels[i][0] == 'S') {
                end_states.push_back(i);
            }
        }

        auto type_of = [&](int s) -> std::string {
            return labels[s] == "O" ? std::string("O") : labels[s].substr(2);
        };

        const float inf = std::numeric_limits<float>::infinity();
        trans.assign((size_t) C * (size_t) C, inf);
        for (int from = 0; from < C; ++from) {
            for (int to = 0; to < C; ++to) {
                const char pf = labels[from] == "O" ? 'O' : labels[from][0];
                const char pt = labels[to] == "O" ? 'O' : labels[to][0];
                bool ok = false;
                if (pf == 'O' || pf == 'E' || pf == 'S') {
                    // an end state only starts a new span or continues with O
                    ok = pt == 'O' || pt == 'B' || pt == 'S';
                } else if ((pf == 'B' || pf == 'I') && (pt == 'I' || pt == 'E')) {
                    ok = type_of(from) == type_of(to);
                }
                if (!ok) {
                    continue;
                }
                float v = 0.0f;
                if (pt == 'B') {
                    v += b_bias; // entering a B state
                }
                if (pf == 'E') {
                    v += e_bias; // leaving an E state
                }
                trans[(size_t) to * C + from] = v;
            }
        }
    }
};

std::vector<int> viterbi_decode(const viterbi_decoder & d, const std::vector<float> & logits, size_t T) {
    const int C = d.C;
    const float neg = -std::numeric_limits<float>::infinity();

    std::vector<float> v_prev(C, neg);
    std::vector<float> v_cur(C, neg);
    std::vector<int>   bp(T * (size_t) C, 0);

    for (int s : d.begin_states) {
        v_prev[s] = logits[s];
    }

    for (size_t t = 1; t < T; ++t) {
        const float * row = logits.data() + t * (size_t) C;
        for (int to = 0; to < C; ++to) {
            float best = neg;
            int   arg  = 0;
            for (int from = 0; from < C; ++from) {
                const float w = d.trans[(size_t) to * C + from];
                if (!std::isfinite(w) || !std::isfinite(v_prev[from])) {
                    continue;
                }
                const float sc = v_prev[from] + w;
                if (sc > best) {
                    best = sc;
                    arg  = from;
                }
            }
            v_cur[to] = best + row[to];
            bp[t * (size_t) C + to] = arg;
        }
        std::swap(v_prev, v_cur);
    }

    float best = neg;
    int   arg  = d.end_states.empty() ? 0 : d.end_states[0];
    for (int s : d.end_states) {
        if (v_prev[s] > best) {
            best = v_prev[s];
            arg  = s;
        }
    }

    std::vector<int> path(T, 0);
    int s = arg;
    for (size_t t = T; t-- > 0;) {
        path[t] = s;
        if (t > 0) {
            s = bp[t * (size_t) C + s];
        }
    }
    return path;
}

struct raw_span {
    std::string label;
    byte_span   bytes;
    float       score = 0.0f;
};

std::vector<raw_span> path_to_spans(
        const viterbi_decoder & dec,
        const std::vector<int> & path,
        const std::vector<float> & logits,
        const std::vector<byte_span> & toff) {
    std::vector<raw_span> out;
    const int    C = dec.C;
    const size_t T = path.size();

    size_t t = 0;
    while (t < T) {
        const std::string & lab = dec.labels[path[t]];
        const char pf = lab == "O" ? 'O' : lab[0];

        if (pf == 'S') {
            raw_span sp;
            sp.label = lab.substr(2);
            sp.bytes = toff[t];
            sp.score = sigmoid(logits[t * (size_t) C + path[t]]);
            if (sp.bytes.start < sp.bytes.end) {
                out.push_back(std::move(sp));
            }
            ++t;
        } else if (pf == 'B') {
            const std::string pii_type = lab.substr(2);
            byte_span span_bytes = toff[t];
            std::vector<float> tok_scores = {logits[t * (size_t) C + path[t]]};
            ++t;
            while (t < T) {
                const std::string & inner = dec.labels[path[t]];
                if (inner == "I-" + pii_type) {
                    span_bytes.end = toff[t].end;
                    tok_scores.push_back(logits[t * (size_t) C + path[t]]);
                    ++t;
                } else if (inner == "E-" + pii_type) {
                    span_bytes.end = toff[t].end;
                    tok_scores.push_back(logits[t * (size_t) C + path[t]]);
                    ++t;
                    break;
                } else {
                    break;
                }
            }
            if (span_bytes.start < span_bytes.end) {
                float sum = 0.0f;
                for (const float v : tok_scores) {
                    sum += v;
                }
                raw_span sp;
                sp.label = pii_type;
                sp.bytes = span_bytes;
                sp.score = sigmoid(sum / (float) tok_scores.size());
                out.push_back(std::move(sp));
            }
        } else {
            ++t; // O, and I/E outside a B run
        }
    }
    return out;
}

//
// optional external config (pii_head_config.json)
//

struct pii_config {
    bool has_labels      = false;
    bool has_b_bias      = false;
    bool has_e_bias      = false;
    std::vector<std::string> labels;
    int64_t hidden_size  = 0;
    float   b_bias       = 0.0f;
    float   e_bias       = 0.0f;
};

pii_config parse_config(const std::string & path) {
    const std::vector<uint8_t> bytes = read_file_bytes(path);
    common_json j;
    try {
        j = common_json::parse(std::string(bytes.begin(), bytes.end()));
    } catch (const std::exception & e) {
        throw std::runtime_error("PII: invalid config '" + path + "': " + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error("PII: config is not an object: " + path);
    }

    pii_config cfg;
    if (j.contains("labels")) {
        if (!j.at("labels").is_array()) {
            throw std::runtime_error("PII: config labels must be an array: " + path);
        }
        for (const auto & v : j.at("labels")) {
            if (!v.is_string()) {
                throw std::runtime_error("PII: config labels must be strings: " + path);
            }
            cfg.labels.push_back(v.get<std::string>());
        }
        validate_labels(cfg.labels);
        cfg.has_labels = true;
    }
    if (j.contains("num_token_labels")) {
        if (!j.at("num_token_labels").is_number_integer()) {
            throw std::runtime_error("PII: num_token_labels must be an integer: " + path);
        }
        const long long n_tok_labels = j.at("num_token_labels").get<long long>();
        if (n_tok_labels <= 0) {
            throw std::runtime_error("PII: num_token_labels must be positive: " + path);
        }
        if (cfg.has_labels && n_tok_labels != (long long) cfg.labels.size()) {
            throw std::runtime_error("PII: num_token_labels does not match labels: " + path);
        }
    }
    if (j.contains("hidden_size")) {
        if (!j.at("hidden_size").is_number_integer()) {
            throw std::runtime_error("PII: hidden_size must be an integer: " + path);
        }
        const long long hs = j.at("hidden_size").get<long long>();
        if (hs <= 0) {
            throw std::runtime_error("PII: hidden_size must be positive: " + path);
        }
        cfg.hidden_size = (int64_t) hs;
    }
    for (const char * key : {"viterbi_b_bias", "viterbi_e_bias"}) {
        if (!j.contains(key)) {
            continue;
        }
        if (!j.at(key).is_number()) {
            throw std::runtime_error("PII: " + std::string(key) + " must be a number: " + path);
        }
        const double v = j.at(key).get<double>();
        const float  f = (float) v;
        if (!std::isfinite(v) || !std::isfinite(f)) {
            throw std::runtime_error("PII: " + std::string(key) + " is not a finite float: " + path);
        }
        if (std::string(key) == "viterbi_b_bias") {
            cfg.b_bias     = f;
            cfg.has_b_bias = true;
        } else {
            cfg.e_bias     = f;
            cfg.has_e_bias = true;
        }
    }
    return cfg;
}

} // namespace

//
// server_pii_context
//

struct server_pii_context::impl {
    bool    on     = false;
    int64_t hidden = 0;
    int64_t num_labels = 0;

    const llama_vocab * vocab = nullptr;

    pii_labels      lab;
    viterbi_decoder dec;

    pii_heads heads;

    float b_bias = 0.0f;
    float e_bias = 0.0f;

    void init_common(const llama_model * model, int64_t n_embd_out, const std::string & heads_path, const std::string & config_path) {
        on = false;
        if (n_embd_out <= 0) {
            return;
        }

        pii_config cfg;
        if (!config_path.empty()) {
            cfg = parse_config(config_path);
        }
        if (cfg.hidden_size > 0 && cfg.hidden_size != n_embd_out) {
            throw std::runtime_error("PII: config hidden_size does not match the model");
        }

        // labels: config, then the GGUF metadata, then the canonical list
        std::vector<std::string> labels;
        if (cfg.has_labels) {
            labels = cfg.labels;
        } else {
            if (model != nullptr) {
                for (uint32_t i = 0; llama_model_pii_label(model, i) != nullptr; ++i) {
                    labels.push_back(llama_model_pii_label(model, i));
                }
            }
            if (labels.empty()) {
                labels = canonical_labels();
            }
        }
        validate_labels(labels);
        lab.labels = std::move(labels);
        num_labels = (int64_t) lab.labels.size();

        hidden = n_embd_out;

        b_bias = cfg.has_b_bias ? cfg.b_bias : (model != nullptr ? llama_model_pii_bias(model, true)  : 0.0f);
        e_bias = cfg.has_e_bias ? cfg.e_bias : (model != nullptr ? llama_model_pii_bias(model, false) : 0.0f);

        dec.init(lab.labels, b_bias, e_bias);

        // heads: external sidecar, or the F32 tensors embedded in the GGUF
        if (!heads_path.empty()) {
            heads = load_heads_safetensors(heads_path, hidden, num_labels);
        } else if (model != nullptr) {
            heads.ok         = false;
            heads.hidden     = hidden;
            heads.num_labels = num_labels;
            heads.ok         = lookup_embedded_heads(model, hidden, num_labels, heads);
        }
        if (!heads.ok) {
            if (!config_path.empty()) {
                throw std::runtime_error("PII: --pii-config was provided but no PII head weights were found (pass --pii-heads or use a GGUF with embedded PII heads)");
            }
            // no heads at all: a model without PII metadata, not an error
            on = false;
            return;
        }

        on = true;
    }

    void init(const llama_model * model, const std::string & heads_path, const std::string & config_path) {
        on = false;
        if (model == nullptr) {
            return;
        }
        init_common(model, llama_model_n_embd_out(model), heads_path, config_path);
    }

    void init_from_files(int32_t hidden_size, const std::string & heads_path, const std::string & config_path) {
        if (hidden_size <= 0) {
            throw std::runtime_error("PII: hidden_size must be positive");
        }
        if (heads_path.empty()) {
            throw std::runtime_error("PII: heads_path is required for standalone init");
        }
        init_common(nullptr, (int64_t) hidden_size, heads_path, config_path);
    }

    bool process_decoded(
            const std::string & text,
            const std::vector<decoded_piece> & pieces,
            const std::vector<float> & embeddings,
            const server_pii_params & params,
            server_pii_result & out,
            std::string & err) const {
        const size_t T = pieces.size();
        if (T > 0 && embeddings.size() != T * (size_t) hidden) {
            err = "PII: embedding size mismatch: expected " +
                  std::to_string(T * (size_t) hidden) + " got " + std::to_string(embeddings.size());
            return false;
        }
        out.spans.clear();
        out.masked_text.clear();
        out.has_masked = false;
        out.n_tokens   = (int32_t) T;
        if (T == 0) {
            out.has_sensitivity = true;
            out.sensitivity     = sigmoid(heads.sens_bias);
            if (params.return_masked) {
                out.masked_text = text;
                out.has_masked  = true;
            }
            return true;
        }

        const int C = (int) num_labels;

        // per-request transition biases (avoid copying decoder when not overridden)
        const viterbi_decoder * active_dec = &this->dec;
        std::optional<viterbi_decoder> custom_dec;
        if (params.viterbi_b_bias.has_value() || params.viterbi_e_bias.has_value()) {
            const float req_b = params.viterbi_b_bias.value_or(b_bias);
            const float req_e = params.viterbi_e_bias.value_or(e_bias);
            if (!std::isfinite(req_b) || !std::isfinite(req_e)) {
                err = "PII: viterbi bias override must be finite";
                return false;
            }
            custom_dec.emplace();
            custom_dec->init(lab.labels, req_b, req_e);
            active_dec = &(*custom_dec);
        }

        // logits[T, C] = emb[T, hidden] @ token_weight^T + token_bias
        std::vector<float> logits(T * (size_t) C);
        for (size_t t = 0; t < T; ++t) {
            const float * emb = embeddings.data() + t * (size_t) hidden;
            float * dst = logits.data() + t * (size_t) C;
            for (int c = 0; c < C; ++c) {
                const float * w = heads.token_weight.data() + (size_t) c * (size_t) hidden;
                float acc = heads.token_bias[(size_t) c];
                for (int64_t h = 0; h < hidden; ++h) {
                    acc += emb[h] * w[h];
                }
                dst[c] = acc;
            }
        }

        byte_char_map cmap;
        cmap.build(text);
        const std::vector<byte_span> toff = pieces_byte_offsets(text, pieces);

        const std::vector<int> path = viterbi_decode(*active_dec, logits, T);

        std::vector<raw_span> spans = path_to_spans(*active_dec, path, logits, toff);
        for (raw_span & sp : spans) {
            strip_span_whitespace(text, sp.bytes);
        }
        spans.erase(std::remove_if(spans.begin(), spans.end(), [](const raw_span & sp) {
            return sp.bytes.start >= sp.bytes.end;
        }), spans.end());
        std::stable_sort(spans.begin(), spans.end(), [](const raw_span & a, const raw_span & b) {
            return a.bytes.start < b.bytes.start;
        });

        out.spans.reserve(spans.size());
        int32_t last_end_cp = 0;
        for (const raw_span & sp : spans) {
            int32_t start_cp = cmap.start_of(sp.bytes.start);
            int32_t end_cp   = cmap.end_of(sp.bytes.end);
            if (start_cp < last_end_cp) {
                start_cp = last_end_cp;
            }
            if (start_cp >= end_cp) {
                continue;
            }
            const size_t byte_start = cmap.byte_of(start_cp);
            const size_t byte_end   = cmap.byte_of(end_cp);
            if (byte_start >= byte_end) {
                continue;
            }
            server_pii_span e;
            e.label = sp.label;
            e.start = start_cp;
            e.end   = end_cp;
            e.text  = text.substr(byte_start, byte_end - byte_start);
            e.score = sp.score;
            out.spans.push_back(std::move(e));
            last_end_cp = end_cp;
        }

        // sensitivity = sigmoid(mean(emb, dim=0) @ sens_weight + sens_bias)
        float sens = heads.sens_bias;
        for (int64_t h = 0; h < hidden; ++h) {
            float acc = 0.0f;
            for (size_t t = 0; t < T; ++t) {
                acc += embeddings[t * (size_t) hidden + (size_t) h];
            }
            sens += (acc / (float) T) * heads.sens_weight[(size_t) h];
        }
        out.sensitivity     = sigmoid(sens);
        out.has_sensitivity = true;

        if (params.return_masked) {
            std::string masked = text;
            for (auto it = out.spans.rbegin(); it != out.spans.rend(); ++it) {
                std::string upper = it->label;
                for (char & c : upper) {
                    c = (char) std::toupper((unsigned char) c);
                }
                const size_t b0 = cmap.byte_of(it->start);
                const size_t b1 = cmap.byte_of(it->end);
                masked.replace(b0, b1 - b0, "[" + upper + "]");
            }
            out.masked_text = std::move(masked);
            out.has_masked  = true;
        }
        return true;
    }

    bool process(
            const std::string & text,
            const std::vector<llama_token> & tokens,
            const std::vector<float> & embeddings,
            const server_pii_params & params,
            server_pii_result & out,
            std::string & err) const {
        const std::vector<decoded_piece> pieces = tokens_to_pieces(tokens, vocab);
        return process_decoded(text, pieces, embeddings, params, out, err);
    }

    bool process_pieces(
            const std::string & text,
            const std::vector<std::string> & raw_pieces,
            const std::vector<float> & embeddings,
            const server_pii_params & params,
            server_pii_result & out,
            std::string & err) const {
        std::vector<decoded_piece> pieces;
        pieces.reserve(raw_pieces.size());
        for (const std::string & s : raw_pieces) {
            pieces.push_back({s, false});
        }
        return process_decoded(text, pieces, embeddings, params, out, err);
    }
};

server_pii_context::server_pii_context() = default;
server_pii_context::~server_pii_context() = default;

void server_pii_context::init(const llama_model * model, const std::string & heads_path, const std::string & config_path) {
    auto p = std::make_shared<impl>();
    p->vocab = model == nullptr ? nullptr : llama_model_get_vocab(model);
    p->init(model, heads_path, config_path);
    state = p;
}

void server_pii_context::init_from_files(int32_t hidden_size, const std::string & heads_path, const std::string & config_path, const llama_vocab * vocab) {
    auto p = std::make_shared<impl>();
    p->vocab = vocab;
    p->init_from_files(hidden_size, heads_path, config_path);
    state = p;
}

bool server_pii_context::enabled() const {
    return state != nullptr && state->on;
}

int32_t server_pii_context::n_embd_pooled() const {
    return state == nullptr ? 0 : (int32_t) state->hidden;
}

bool server_pii_context::process(
        const std::string & text,
        const std::vector<llama_token> & tokens,
        const std::vector<float> & embeddings,
        const server_pii_params & params,
        server_pii_result & out,
        std::string & err) const {
    if (!enabled()) {
        err = "PII: tracer is not enabled for this model";
        return false;
    }
    return state->process(text, tokens, embeddings, params, out, err);
}

bool server_pii_context::process_pieces(
        const std::string & text,
        const std::vector<std::string> & pieces,
        const std::vector<float> & embeddings,
        const server_pii_params & params,
        server_pii_result & out,
        std::string & err) const {
    if (!enabled()) {
        err = "PII: tracer is not enabled for this model";
        return false;
    }
    return state->process_pieces(text, pieces, embeddings, params, out, err);
}