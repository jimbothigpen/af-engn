#include "server-pii.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

namespace {

struct temp_dir {
    std::filesystem::path path;

    explicit temp_dir(const std::string & name) {
        path = std::filesystem::temp_directory_path() / ("llama-test-pii-" + name);
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }

    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_u64_le(std::vector<uint8_t> & buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back((uint8_t) ((v >> (8 * i)) & 0xFF));
    }
}

void append_f32(std::vector<uint8_t> & buf, const std::vector<float> & vals) {
    const size_t off = buf.size();
    buf.resize(off + vals.size() * sizeof(float));
    if (!vals.empty()) {
        std::memcpy(buf.data() + off, vals.data(), vals.size() * sizeof(float));
    }
}

void write_file_all(const std::filesystem::path & p, const std::vector<uint8_t> & data) {
    std::ofstream f(p, std::ios::binary);
    assert(f.is_open());
    f.write((const char *) data.data(), (std::streamsize) data.size());
    assert(f.good());
}

void write_text_file(const std::filesystem::path & p, const std::string & text) {
    std::ofstream f(p, std::ios::binary);
    assert(f.is_open());
    f.write(text.data(), (std::streamsize) text.size());
    assert(f.good());
}

// Build a valid F32 safetensors file containing the four PII head tensors.
std::filesystem::path write_heads_safetensors(
        const std::filesystem::path & p,
        int64_t num_labels,
        int64_t hidden,
        const std::vector<float> & token_w,
        const std::vector<float> & token_b,
        const std::vector<float> & sens_w,
        float sens_b) {
    assert((int64_t) token_w.size() == num_labels * hidden);
    assert((int64_t) token_b.size() == num_labels);
    assert((int64_t) sens_w.size() == hidden);

    std::vector<uint8_t> payload;
    const size_t tw_s = payload.size();
    append_f32(payload, token_w);
    const size_t tw_e = payload.size();

    const size_t tb_s = payload.size();
    append_f32(payload, token_b);
    const size_t tb_e = payload.size();

    const size_t sw_s = payload.size();
    append_f32(payload, sens_w);
    const size_t sw_e = payload.size();

    const size_t sb_s = payload.size();
    append_f32(payload, {sens_b});
    const size_t sb_e = payload.size();

    std::string header = "{"
        "\"token_cls_head.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(num_labels) + "," + std::to_string(hidden) + "],\"data_offsets\":[" + std::to_string(tw_s) + "," + std::to_string(tw_e) + "]},"
        "\"token_cls_head.bias\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(num_labels) + "],\"data_offsets\":[" + std::to_string(tb_s) + "," + std::to_string(tb_e) + "]},"
        "\"sensitivity_head.weight\":{\"dtype\":\"F32\",\"shape\":[1," + std::to_string(hidden) + "],\"data_offsets\":[" + std::to_string(sw_s) + "," + std::to_string(sw_e) + "]},"
        "\"sensitivity_head.bias\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" + std::to_string(sb_s) + "," + std::to_string(sb_e) + "]}"
        "}";

    std::vector<uint8_t> bytes;
    write_u64_le(bytes, (uint64_t) header.size());
    bytes.insert(bytes.end(), header.begin(), header.end());
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    write_file_all(p, bytes);
    return p;
}

// Identity classifier over 9 labels:
// 0: O
// 1..4: B/I/E/S-private_person
// 5..8: B/I/E/S-private_email
// With hidden = 9, embedding vector e_t directly becomes the logit vector for token t!
void init_identity_context(server_pii_context & ctx, const temp_dir & td, float b_bias = 0.0f, float e_bias = 0.0f) {
    const int64_t C = 9;
    const int64_t H = 9;
    std::vector<float> tw((size_t) (C * H), 0.0f);
    for (int64_t i = 0; i < C; ++i) {
        tw[(size_t) (i * H + i)] = 1.0f;
    }
    std::vector<float> tb((size_t) C, 0.0f);
    std::vector<float> sw((size_t) H, 0.0f);
    sw[1] = 2.0f; // sensitivity responds to B-private_person channel
    const float sb = -1.0f;

    const auto heads_path = write_heads_safetensors(td.path / "heads.safetensors", C, H, tw, tb, sw, sb);
    const auto cfg_path   = td.path / "config.json";
    write_text_file(cfg_path,
        "{"
        "\"labels\":[\"O\",\"B-private_person\",\"I-private_person\",\"E-private_person\",\"S-private_person\","
        "\"B-private_email\",\"I-private_email\",\"E-private_email\",\"S-private_email\"],"
        "\"num_token_labels\":9,"
        "\"hidden_size\":9,"
        "\"viterbi_b_bias\":" + std::to_string(b_bias) + ","
        "\"viterbi_e_bias\":" + std::to_string(e_bias) +
        "}");

    ctx.init_from_files((int32_t) H, heads_path.string(), cfg_path.string());
    assert(ctx.enabled());
    assert(ctx.n_embd_pooled() == H);
}

std::vector<float> one_hot_rows(const std::vector<int> & classes, int H = 9, float val = 10.0f) {
    std::vector<float> emb(classes.size() * (size_t) H, 0.0f);
    for (size_t t = 0; t < classes.size(); ++t) {
        emb[t * (size_t) H + (size_t) classes[t]] = val;
    }
    return emb;
}

bool expect_throws(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

void test_disabled_and_null_api() {
    assert(llama_model_pii_label(nullptr, 0) == nullptr);
    assert(llama_model_pii_bias(nullptr, true) == 0.0f);
    assert(llama_model_pii_bias(nullptr, false) == 0.0f);

    server_pii_context ctx;
    assert(!ctx.enabled());
    assert(ctx.n_embd_pooled() == 0);
    ctx.init(nullptr);
    assert(!ctx.enabled());

    server_pii_result out;
    std::string err;
    assert(!ctx.process_pieces("hi", {"hi"}, {}, {}, out, err));
    assert(!err.empty());
}

void test_viterbi_spans_sensitivity_and_masking() {
    temp_dir td("viterbi");
    server_pii_context ctx;
    init_identity_context(ctx, td);

    // Tokens: "Hi " (O), "Alice" (B-person), " " (I-person), "Smith" (E-person), ", " (O), "a@b.co" (S-email)
    const std::string text = "Hi Alice Smith, a@b.co";
    const std::vector<std::string> pieces = {"Hi ", "Alice", " ", "Smith", ", ", "a@b.co"};
    const std::vector<float> emb = one_hot_rows({0, 1, 2, 3, 0, 8}, 9, 6.0f);

    server_pii_params params;
    params.return_masked = true;

    server_pii_result out;
    std::string err;
    assert(ctx.process_pieces(text, pieces, emb, params, out, err));
    assert(out.n_tokens == 6);
    assert(out.has_sensitivity);
    assert(out.has_masked);
    assert(out.spans.size() == 2);

    assert(out.spans[0].label == "private_person");
    assert(out.spans[0].start == 3);
    assert(out.spans[0].end == 14);
    assert(out.spans[0].text == "Alice Smith");
    assert(std::fabs(out.spans[0].score - (1.0f / (1.0f + std::exp(-6.0f)))) < 1e-5f);

    assert(out.spans[1].label == "private_email");
    assert(out.spans[1].start == 16);
    assert(out.spans[1].end == 22);
    assert(out.spans[1].text == "a@b.co");

    assert(out.masked_text == "Hi [PRIVATE_PERSON], [PRIVATE_EMAIL]");

    // mean(emb[:, 1]) = 6.0 / 6 = 1.0 -> sens = sigmoid(1.0 * 2.0 + (-1.0)) = sigmoid(1.0)
    const float expected_sens = 1.0f / (1.0f + std::exp(-1.0f));
    assert(std::fabs(out.sensitivity - expected_sens) < 1e-5f);

    // return_masked = false omits masked_text cleanly
    params.return_masked = false;
    assert(ctx.process_pieces(text, pieces, emb, params, out, err));
    assert(!out.has_masked);
    assert(out.masked_text.empty());
    assert(out.spans.size() == 2);

    // T == 0 empty token list with return_masked = true sets has_masked = true even for empty text
    params.return_masked = true;
    assert(ctx.process_pieces("", {}, {}, params, out, err));
    assert(out.has_masked);
    assert(out.masked_text.empty());
    assert(out.spans.empty());
    assert(std::fabs(out.sensitivity - (1.0f / (1.0f + std::exp(1.0f)))) < 1e-5f);

    // Non-finite per-request Viterbi bias must be rejected cleanly
    params.viterbi_b_bias = std::numeric_limits<float>::infinity();
    assert(!ctx.process_pieces(text, pieces, emb, params, out, err));
    assert(!err.empty());

    params.viterbi_b_bias = std::nullopt;
    params.viterbi_e_bias = std::numeric_limits<float>::quiet_NaN();
    assert(!ctx.process_pieces(text, pieces, emb, params, out, err));

    // Constrained BIOES check: illegal transition B-person -> E-email must NOT form a mixed span
    params.viterbi_e_bias = std::nullopt;
    // Token 0 wants B-person (1), Token 1 wants E-email (7), both strong; only O->O or valid BIOES allowed
    std::vector<float> bad_emb(2 * 9, 0.0f);
    bad_emb[0 * 9 + 1] = 10.0f; // B-person
    bad_emb[0 * 9 + 0] = 2.0f;  // O
    bad_emb[1 * 9 + 7] = 10.0f; // E-email (illegal after O or B-person)
    bad_emb[1 * 9 + 3] = 5.0f;  // E-person (legal after B-person: 10+5=15 > 2+0=2)
    assert(ctx.process_pieces("AB", {"A", "B"}, bad_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].label == "private_person");
    assert(out.spans[0].text == "AB");
}

void test_utf8_multibyte_and_split_bpe() {
    temp_dir td("utf8");
    server_pii_context ctx;
    init_identity_context(ctx, td);

    // 1. Multi-byte accented, CJK (3-byte), and emoji (4-byte) codepoint offsets
    // "é" = 2 bytes (1 cp), "中" = 3 bytes (1 cp), "🔒" = 4 bytes (1 cp)
    const std::string text = "é🔒 中 Bob";
    // codepoints: 0='é', 1='🔒', 2=' ', 3='中', 4=' ', 5='B', 6='o', 7='b'
    const std::vector<std::string> pieces = {"\xC3\xA9", "\xF0\x9F\x94\x92", " ", "\xE4\xB8\xAD", " ", "Bob"};
    const std::vector<float> emb = one_hot_rows({0, 0, 0, 4, 0, 4}, 9, 8.0f);

    server_pii_params params;
    params.return_masked = true;
    server_pii_result out;
    std::string err;
    assert(ctx.process_pieces(text, pieces, emb, params, out, err));
    assert(out.spans.size() == 2);
    assert(out.spans[0].start == 3 && out.spans[0].end == 4);
    assert(out.spans[0].text == "\xE4\xB8\xAD");
    assert(out.spans[1].start == 5 && out.spans[1].end == 8);
    assert(out.spans[1].text == "Bob");
    assert(out.masked_text == "é🔒 [PRIVATE_PERSON] [PRIVATE_PERSON]");

    // 2. Byte-level BPE splits 3-byte '中' (\xE4\xB8 + \xAD) across two tokens,
    //    and Viterbi tags ONLY the first byte chunk as S-private_person!
    //    The span must snap outward to the full valid UTF-8 codepoint '中' so e.text is valid UTF-8
    //    and masked_text does not leak trailing bytes of '中'.
    const std::string split_text = "A\xE4\xB8\xAD" "B";
    const std::vector<std::string> split_pieces = {"A", "\xE4\xB8", "\xAD", "B"};
    const std::vector<float> split_emb = one_hot_rows({0, 4, 0, 0}, 9, 8.0f);
    assert(ctx.process_pieces(split_text, split_pieces, split_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].start == 1 && out.spans[0].end == 2);
    assert(out.spans[0].text == "\xE4\xB8\xAD");
    assert(out.masked_text == "A[PRIVATE_PERSON]B");

    // 3. Adjacent spans that split the SAME 3-byte character:
    //    Span 1 tags "\xE4\xB8" (S-person), Span 2 tags "\xAD" + "X" (B-email, E-email).
    //    Overlap clamping must prevent reverse masked.replace corruption!
    const std::string adj_text = "\xE4\xB8\xAD" "X";
    const std::vector<std::string> adj_pieces = {"\xE4\xB8", "\xAD", "X"};
    const std::vector<float> adj_emb = one_hot_rows({4, 5, 7}, 9, 8.0f);
    assert(ctx.process_pieces(adj_text, adj_pieces, adj_emb, params, out, err));
    assert(out.spans.size() == 2);
    assert(out.spans[0].start == 0 && out.spans[0].end == 1 && out.spans[0].text == "\xE4\xB8\xAD");
    assert(out.spans[1].start == 1 && out.spans[1].end == 2 && out.spans[1].text == "X");
    assert(out.masked_text == "[PRIVATE_PERSON][PRIVATE_EMAIL]");

    // 4. Invalid UTF-8 bytes (overlong 0xC0 0xAF, lone continuation 0x80, surrogate 0xED 0xA0 0x80)
    //    Each invalid byte counts as 1 codepoint without OOB or crash.
    const std::string bad_utf8 = std::string("\xC0\xAF\x80\xED\xA0\x80", 6) + "Bob";
    const std::vector<std::string> bad_pieces = {std::string("\xC0\xAF\x80\xED\xA0\x80", 6), "Bob"};
    const std::vector<float> bad_emb = one_hot_rows({0, 4}, 9, 8.0f);
    assert(ctx.process_pieces(bad_utf8, bad_pieces, bad_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].start == 6 && out.spans[0].end == 9);
    assert(out.spans[0].text == "Bob");
}

void test_crlf_nul_and_special_tokens() {
    temp_dir td("ws_special");
    server_pii_context ctx;
    init_identity_context(ctx, td);

    // CRLF trailing \r must be stripped from spans
    const std::string crlf_text = "Name: Bob\r\n";
    const std::vector<std::string> crlf_pieces = {"Name:", " Bob\r\n"};
    const std::vector<float> crlf_emb = one_hot_rows({0, 4}, 9, 8.0f);

    server_pii_params params;
    params.return_masked = true;
    server_pii_result out;
    std::string err;
    assert(ctx.process_pieces(crlf_text, crlf_pieces, crlf_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].text == "Bob");
    assert(out.spans[0].start == 6 && out.spans[0].end == 9);
    assert(out.masked_text == "Name: [PRIVATE_PERSON]\r\n");

    // Embedded NUL byte must NOT be stripped as whitespace
    const std::string nul_text = std::string("a\0b", 3);
    const std::vector<std::string> nul_pieces = {nul_text};
    const std::vector<float> nul_emb = one_hot_rows({4}, 9, 8.0f);
    assert(ctx.process_pieces(nul_text, nul_pieces, nul_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].text.size() == 3);
    assert(out.spans[0].start == 0 && out.spans[0].end == 3);

    // Literal special token text must not misalign following spans
    const std::string sp_text = "<|endoftext|> end Bob";
    const std::vector<std::string> sp_pieces = {"<|endoftext|>", " ", "end", " ", "Bob"};
    const std::vector<float> sp_emb = one_hot_rows({0, 0, 0, 0, 4}, 9, 8.0f);
    assert(ctx.process_pieces(sp_text, sp_pieces, sp_emb, params, out, err));
    assert(out.spans.size() == 1);
    assert(out.spans[0].text == "Bob");
    assert(out.spans[0].start == 18 && out.spans[0].end == 21);
    assert(out.masked_text == "<|endoftext|> end [PRIVATE_PERSON]");
}

void test_validation_errors() {
    temp_dir td("val");
    const int64_t C = 5;
    const int64_t H = 4;
    std::vector<float> ok_tw((size_t) (C * H), 0.1f);
    std::vector<float> ok_tb((size_t) C, 0.0f);
    std::vector<float> ok_sw((size_t) H, 0.1f);

    const auto ok_heads = write_heads_safetensors(td.path / "ok.safetensors", C, H, ok_tw, ok_tb, ok_sw, 0.0f);
    const auto ok_cfg   = td.path / "ok.json";
    write_text_file(ok_cfg,
        "{\"labels\":[\"O\",\"B-x\",\"I-x\",\"E-x\",\"S-x\"],\"num_token_labels\":5,\"hidden_size\":4}");

    // Sanity check valid load
    {
        server_pii_context ctx;
        ctx.init_from_files((int32_t) H, ok_heads.string(), ok_cfg.string());
        assert(ctx.enabled());
    }

    // 1. Non-finite weight in safetensors
    {
        std::vector<float> nan_tw = ok_tw;
        nan_tw[0] = std::numeric_limits<float>::quiet_NaN();
        const auto bad_heads = write_heads_safetensors(td.path / "nan.safetensors", C, H, nan_tw, ok_tb, ok_sw, 0.0f);
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, bad_heads.string(), ok_cfg.string());
        }));
    }

    // 2. Float overflow in config viterbi_b_bias (1e300 is finite double, +inf float)
    {
        const auto bad_cfg = td.path / "overflow.json";
        write_text_file(bad_cfg,
            "{\"labels\":[\"O\",\"B-x\",\"I-x\",\"E-x\",\"S-x\"],\"viterbi_b_bias\":1e300}");
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, ok_heads.string(), bad_cfg.string());
        }));
    }

    // 3. Config hidden_size mismatch even when labels are omitted
    {
        const auto bad_cfg = td.path / "bad_hidden.json";
        write_text_file(bad_cfg, "{\"hidden_size\":8}");
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, ok_heads.string(), bad_cfg.string());
        }));
    }

    // 4. Non-positive hidden_size in config
    {
        const auto bad_cfg = td.path / "zero_hidden.json";
        write_text_file(bad_cfg, "{\"hidden_size\":0}");
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, ok_heads.string(), bad_cfg.string());
        }));
    }

    // 5. Non-integer num_token_labels in config
    {
        const auto bad_cfg = td.path / "bad_ntl.json";
        write_text_file(bad_cfg,
            "{\"labels\":[\"O\",\"B-x\",\"I-x\",\"E-x\",\"S-x\"],\"num_token_labels\":\"5\"}");
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, ok_heads.string(), bad_cfg.string());
        }));
    }

    // 6. Incomplete B/I/E/S label coverage
    {
        const auto bad_cfg = td.path / "bad_labels.json";
        write_text_file(bad_cfg, "{\"labels\":[\"O\",\"B-x\",\"E-x\"]}");
        assert(expect_throws([&]() {
            server_pii_context ctx;
            ctx.init_from_files((int32_t) H, ok_heads.string(), bad_cfg.string());
        }));
    }
}

} // namespace

int main() {
    test_disabled_and_null_api();
    test_viterbi_spans_sensitivity_and_masking();
    test_utf8_multibyte_and_split_bpe();
    test_crlf_nul_and_special_tokens();
    test_validation_errors();
    std::cout << "test-pii: all tests passed" << std::endl;
    return 0;
}
