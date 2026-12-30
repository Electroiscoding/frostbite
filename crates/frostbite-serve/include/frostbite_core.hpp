#pragma once
// Frostbite Core Math, ARMv8.0-A NEON Kernels, SipHash-2-4, SimHash-64, FBMV0001 + Ed25519
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <openssl/evp.h>
#include <openssl/sha.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FROSTBITE_HAS_NEON 1
#else
#define FROSTBITE_HAS_NEON 0
#endif

namespace frostbite {

constexpr int kEmbedDim = 64;
constexpr size_t kMaxBundleBytes = 5242880; // 5.0 MiB

struct alignas(64) Vec64i8 {
    int8_t data[kEmbedDim]{};
};

// ARMv8.0-A NEON INT8 dot product (NO sdot/udot/fmlal — uses vmlal_s8 + pairwise add).
inline int32_t dot_i8(const Vec64i8& a, const Vec64i8& b) noexcept {
#if FROSTBITE_HAS_NEON
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int i = 0; i < kEmbedDim; i += 16) {
        int8x16_t va = vld1q_s8(a.data + i);
        int8x16_t vb = vld1q_s8(b.data + i);
        int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc0 = vpadalq_s16(acc0, p0);
        acc1 = vpadalq_s16(acc1, p1);
    }
    int32x4_t sum = vaddq_s32(acc0, acc1);
    int32x2_t pair = vadd_s32(vget_low_s32(sum), vget_high_s32(sum));
    return vget_lane_s32(vpadd_s32(pair, pair), 0);
#else
    int32_t acc = 0;
    for (int i = 0; i < kEmbedDim; ++i) {
        acc += static_cast<int32_t>(a.data[i]) * static_cast<int32_t>(b.data[i]);
    }
    return acc;
#endif
}

inline int32_t l2_sq_i8(const Vec64i8& a, const Vec64i8& b) noexcept {
    int32_t acc = 0;
    for (int i = 0; i < kEmbedDim; ++i) {
        int32_t d = static_cast<int32_t>(a.data[i]) - static_cast<int32_t>(b.data[i]);
        acc += d * d;
    }
    return acc;
}

inline Vec64i8 quantize_unit_f32_to_i8(const float* v) noexcept {
    Vec64i8 out{};
    float norm_sq = 0.0f;
    for (int i = 0; i < kEmbedDim; ++i) norm_sq += v[i] * v[i];
    float inv_norm = (norm_sq > 1e-12f) ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
    for (int i = 0; i < kEmbedDim; ++i) {
        float scaled = std::max(-1.0f, std::min(1.0f, v[i] * inv_norm)) * 127.0f;
        out.data[i] = static_cast<int8_t>(std::lrintf(scaled));
    }
    return out;
}

// SipHash-2-4
inline uint64_t rotl64(uint64_t x, int b) noexcept {
    return (x << b) | (x >> (64 - b));
}

inline void sipround(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
}

inline uint64_t siphash24(const uint8_t* data, size_t len, uint64_t k0, uint64_t k1) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    const uint8_t* end = data + (len & ~size_t(7));
    for (; data != end; data += 8) {
        uint64_t m = 0;
        std::memcpy(&m, data, 8);
        v3 ^= m;
        sipround(v0, v1, v2, v3);
        sipround(v0, v1, v2, v3);
        v0 ^= m;
    }
    uint64_t b = static_cast<uint64_t>(len) << 56;
    size_t rem = len & 7;
    for (size_t i = 0; i < rem; ++i) {
        b |= static_cast<uint64_t>(data[i]) << (8 * i);
    }
    v3 ^= b;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xff;
    for (int i = 0; i < 4; ++i) sipround(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

// Deterministic Stage B0 text -> 64-d INT8 unit vector via SipHash-2-4 bag projection
inline Vec64i8 frost_text_b0_embed(const std::string& text, uint64_t k0 = 0x0706050403020100ULL, uint64_t k1 = 0x0f0e0d0c0b0a0908ULL) noexcept {
    float acc[kEmbedDim]{};
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && static_cast<unsigned char>(text[i]) <= ' ') ++i;
        size_t start = i;
        while (i < text.size() && static_cast<unsigned char>(text[i]) > ' ') ++i;
        if (i > start) {
            uint64_t h = siphash24(reinterpret_cast<const uint8_t*>(text.data() + start), i - start, k0, k1);
            for (int d = 0; d < kEmbedDim; ++d) {
                uint64_t bit = (h >> (d & 63)) ^ (h * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(d));
                acc[d] += (bit & 1ULL) ? 1.0f : -1.0f;
            }
        }
    }
    return quantize_unit_f32_to_i8(acc);
}

inline uint64_t simhash64(const std::string& text) noexcept {
    int weights[64]{};
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && static_cast<unsigned char>(text[i]) <= ' ') ++i;
        size_t start = i;
        while (i < text.size() && static_cast<unsigned char>(text[i]) > ' ') ++i;
        if (i > start) {
            size_t ts = start, te = i;
            auto is_punct = [](unsigned char c) { return c == '!' || c == '.' || c == ',' || c == '?' || c == ';' || c == ':' || c == '\'' || c == '"'; };
            while (ts < te && is_punct(static_cast<unsigned char>(text[ts]))) ++ts;
            while (te > ts && is_punct(static_cast<unsigned char>(text[te - 1]))) --te;
            if (te > ts) {
                uint64_t h = siphash24(reinterpret_cast<const uint8_t*>(text.data() + ts), te - ts, 0x123456789abcdef0ULL, 0x0fedcba987654321ULL);
                for (int b = 0; b < 64; ++b) weights[b] += ((h >> b) & 1ULL) ? 1 : -1;
            }
        }
    }
    uint64_t out = 0;
    for (int b = 0; b < 64; ++b) {
        if (weights[b] > 0) out |= (1ULL << b);
    }
    return out;
}

inline int hamming64(uint64_t a, uint64_t b) noexcept {
    return __builtin_popcountll(a ^ b);
}

inline std::string sha256_hex(const std::string& s) {
    uint8_t digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const uint8_t*>(s.data()), s.size(), digest);
    static const char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[2 * i] = hex[(digest[i] >> 4) & 0xF];
        out[2 * i + 1] = hex[digest[i] & 0xF];
    }
    return out;
}

// Strict UTF-8 validation (rejects overlong, surrogates, invalid sequences, embedded NUL)
inline bool is_valid_utf8(const std::string& s) noexcept {
    const auto* bytes = reinterpret_cast<const uint8_t*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = bytes[i];
        if (c == 0) return false;
        if (c <= 0x7F) { ++i; continue; }
        size_t len = 0;
        uint32_t cp = 0, min_cp = 0;
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; min_cp = 0x80; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; min_cp = 0x800; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; min_cp = 0x10000; }
        else return false;
        if (i + len > n) return false;
        for (size_t j = 1; j < len; ++j) {
            if ((bytes[i + j] & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (bytes[i + j] & 0x3F);
        }
        if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

// Castagnoli CRC32C
inline uint32_t crc32c(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1U) ? ((crc >> 1) ^ 0x82F63B78U) : (crc >> 1);
        }
    }
    return ~crc;
}

struct FbmTensor {
    std::string name;
    uint8_t dtype = 0;
    std::vector<uint32_t> shape;
    std::vector<float> scales;
    std::vector<uint8_t> raw;
};

struct ModelBundle {
    uint32_t model_kind = 0;
    uint64_t space_version_id = 1;
    uint64_t created_unix_ms = 0;
    uint32_t flags = 0;
    std::string version_tag = "B0-coldstart";
    std::string model_origin = "stage_b0_formula";
    std::string model_stage = "B0";
    std::string bundle_sha12 = "000000000000";
    bool has_frost_rank_mlp = false;
    bool has_frost_embed_qr = false;
    bool has_frost_retrieve = false;
    std::unordered_map<std::string, FbmTensor> tensors;

    bool run_linear_i8(const char* wname, const char* bname, const float* in, uint32_t expected_in, float* out, uint32_t expected_out, bool silu_act) const noexcept {
        auto wit = tensors.find(wname);
        auto bit = tensors.find(bname);
        if (wit == tensors.end() || bit == tensors.end()) return false;
        const auto& w = wit->second;
        const auto& b = bit->second;
        if (w.shape.size() != 2 || w.dtype != 1 || b.dtype != 2) return false;
        uint32_t rows = w.shape[0], cols = w.shape[1];
        if (rows > expected_out || cols > expected_in) return false;
        if (w.scales.size() < rows || b.raw.size() < static_cast<size_t>(rows) * 4) return false;
        const int8_t* wi = reinterpret_cast<const int8_t*>(w.raw.data());
        const float* bf = reinterpret_cast<const float*>(b.raw.data());
        for (uint32_t r = 0; r < rows; ++r) {
            float acc = bf[r], sc = w.scales[r];
            const int8_t* row_w = wi + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) acc += (static_cast<float>(row_w[c]) * sc) * in[c];
            out[r] = silu_act ? (acc / (1.0f + std::exp(-acc))) : acc;
        }
        return true;
    }

    // Live quantized INT8 Frost-Rank MLP (32 -> 64 -> 32 -> 1)
    bool score_frost_rank_int8(const float x32[32], float& out_score) const noexcept {
        if (!has_frost_rank_mlp) return false;
        float h1[64]{}, h2[32]{}, y[1]{};
        bool ok = run_linear_i8("fc1.weight", "fc1.bias", x32, 32, h1, 64, true) &&
                  run_linear_i8("fc2.weight", "fc2.bias", h1, 64, h2, 32, true) &&
                  run_linear_i8("fc3.weight", "fc3.bias", h2, 32, y, 1, false);
        if (!ok) {
            ok = run_linear_i8("net.0.weight", "net.0.bias", x32, 32, h1, 64, true) &&
                 run_linear_i8("net.2.weight", "net.2.bias", h1, 64, h2, 32, true) &&
                 run_linear_i8("net.4.weight", "net.4.bias", h2, 32, y, 1, false);
        }
        if (!ok || !std::isfinite(y[0])) return false;
        out_score = y[0];
        return true;
    }

    // Live QR Compositional ID Embedding (Frost-Embed)
    bool compose_qr_id_embed(const std::string& id_str, float out64[kEmbedDim]) const noexcept {
        if (!has_frost_embed_qr) return false;
        auto qit = tensors.find("qr_q_table");
        auto rit = tensors.find("qr_r_table");
        if (qit == tensors.end() || rit == tensors.end()) return false;
        const auto& Q = qit->second;
        const auto& R = rit->second;
        if (Q.shape.size() != 2 || R.shape.size() != 2 || Q.dtype != 1 || R.dtype != 1) return false;
        uint32_t nq = Q.shape[0], nr = R.shape[0], dim = Q.shape[1];
        if (nq == 0 || nr == 0 || dim == 0 || R.shape[1] != dim || dim > kEmbedDim) return false;
        if (Q.scales.size() < nq || R.scales.size() < nr) return false;
        uint64_t h = siphash24(reinterpret_cast<const uint8_t*>(id_str.data()), id_str.size(), 0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL);
        uint32_t q_idx = static_cast<uint32_t>((h / nr) % nq);
        uint32_t r_idx = static_cast<uint32_t>(h % nr);
        const int8_t* qrow = reinterpret_cast<const int8_t*>(Q.raw.data()) + static_cast<size_t>(q_idx) * dim;
        const int8_t* rrow = reinterpret_cast<const int8_t*>(R.raw.data()) + static_cast<size_t>(r_idx) * dim;
        float qsc = Q.scales[q_idx], rsc = R.scales[r_idx], norm2 = 0.0f;
        for (int d = 0; d < kEmbedDim; ++d) {
            uint32_t sd = static_cast<uint32_t>(d) % dim;
            float v = (static_cast<float>(qrow[sd]) * qsc) * (static_cast<float>(rrow[sd]) * rsc);
            out64[d] = v;
            norm2 += v * v;
        }
        float inv = 1.0f / std::max(std::sqrt(norm2), 1e-6f);
        for (int d = 0; d < kEmbedDim; ++d) out64[d] *= inv;
        return true;
    }

    // Live Asymmetric Two-Tower INT8 Query Tower (Frost-Retrieve: <=144 -> 96 -> 64)
    bool score_query_tower_int8(const float x_in[144], Vec64i8& out_q) const noexcept {
        if (!has_frost_retrieve) return false;
        float h1[96]{}, q64[kEmbedDim]{};
        if (!run_linear_i8("qt_fc1.weight", "qt_fc1.bias", x_in, 144, h1, 96, true)) return false;
        if (!run_linear_i8("qt_fc2.weight", "qt_fc2.bias", h1, 96, q64, kEmbedDim, false)) return false;
        out_q = quantize_unit_f32_to_i8(q64);
        return true;
    }

    static bool verify_ed25519(const uint8_t* msg, size_t msg_len, const uint8_t* sig64, const uint8_t* pubkey32) {
        EVP_PKEY* pkey = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, pubkey32, 32);
        if (!pkey) return false;
        EVP_MD_CTX* ctx = EVP_MD_CTX_new();
        bool ok = false;
        if (ctx && EVP_DigestVerifyInit(ctx, nullptr, nullptr, nullptr, pkey) == 1) {
            ok = (EVP_DigestVerify(ctx, sig64, 64, msg, msg_len) == 1);
        }
        if (ctx) EVP_MD_CTX_free(ctx);
        EVP_PKEY_free(pkey);
        return ok;
    }

    static std::shared_ptr<const ModelBundle> load_from_bytes(
        const std::vector<uint8_t>& buf,
        const uint8_t* pubkey32_or_null,
        std::string& err_out,
        const std::string& origin = "real_export",
        const std::string& stage = "B1") {
        if (buf.size() < 128 || buf.size() > kMaxBundleBytes) {
            err_out = "invalid bundle size";
            return nullptr;
        }
        if (std::memcmp(buf.data(), "FBMV0001", 8) != 0) {
            err_out = "bad magic";
            return nullptr;
        }
        uint32_t fmt = 0, kind = 0, tcount = 0, flags = 0, hcrc = 0, pcrc = 0;
        uint64_t svid = 0, ts = 0, plen = 0;
        std::memcpy(&fmt, buf.data() + 8, 4);
        std::memcpy(&kind, buf.data() + 12, 4);
        std::memcpy(&svid, buf.data() + 16, 8);
        std::memcpy(&ts, buf.data() + 24, 8);
        std::memcpy(&tcount, buf.data() + 32, 4);
        std::memcpy(&flags, buf.data() + 36, 4);
        std::memcpy(&plen, buf.data() + 40, 8);
        std::memcpy(&hcrc, buf.data() + 48, 4);
        std::memcpy(&pcrc, buf.data() + 52, 4);
        if (fmt != 1 || 128ULL + plen != static_cast<uint64_t>(buf.size())) {
            err_out = "header length mismatch";
            return nullptr;
        }
        if (crc32c(buf.data(), 48) != hcrc || crc32c(buf.data() + 128, static_cast<size_t>(plen)) != pcrc) {
            err_out = "crc32c mismatch";
            return nullptr;
        }
        if (pubkey32_or_null) {
            std::vector<uint8_t> signed_msg;
            signed_msg.reserve(56 + 8 + static_cast<size_t>(plen));
            signed_msg.insert(signed_msg.end(), buf.begin(), buf.begin() + 56);
            signed_msg.insert(signed_msg.end(), buf.begin() + 120, buf.end());
            if (!verify_ed25519(signed_msg.data(), signed_msg.size(), buf.data() + 56, pubkey32_or_null)) {
                err_out = "ed25519 signature invalid";
                return nullptr;
            }
        }
        auto bundle = std::make_shared<ModelBundle>();
        bundle->model_kind = kind;
        bundle->space_version_id = svid;
        bundle->created_unix_ms = ts;
        bundle->flags = flags;
        bundle->version_tag = "fbm-v" + std::to_string(svid);
        bundle->model_origin = origin;
        bundle->model_stage = stage;
        bundle->bundle_sha12 = sha256_hex(std::string(reinterpret_cast<const char*>(buf.data()), buf.size())).substr(0, 12);

        uint64_t pos = 128;
        auto align64 = [](uint64_t p) -> uint64_t { return (p + 63ULL) & ~uint64_t(63); };
        for (uint32_t t = 0; t < tcount; ++t) {
            if (pos + 2 > buf.size()) { err_out = "truncated tensor name len"; return nullptr; }
            uint16_t nlen = 0;
            std::memcpy(&nlen, buf.data() + pos, 2); pos += 2;
            if (pos + nlen + 2 > buf.size()) { err_out = "truncated tensor header"; return nullptr; }
            std::string tname(reinterpret_cast<const char*>(buf.data() + pos), nlen);
            pos += nlen;
            uint8_t dtype = buf[pos++];
            uint8_t ndim = buf[pos++];
            if (pos + static_cast<uint64_t>(ndim) * 4 + 4 > buf.size()) { err_out = "truncated dims"; return nullptr; }
            FbmTensor tensor;
            tensor.name = tname;
            tensor.dtype = dtype;
            uint64_t elem_count = 1;
            for (uint8_t d = 0; d < ndim; ++d) {
                uint32_t dim = 0;
                std::memcpy(&dim, buf.data() + pos, 4); pos += 4;
                tensor.shape.push_back(dim);
                elem_count *= dim;
            }
            uint32_t nscales = 0;
            std::memcpy(&nscales, buf.data() + pos, 4); pos += 4;
            if (pos + static_cast<uint64_t>(nscales) * 4 > buf.size()) { err_out = "truncated scales"; return nullptr; }
            tensor.scales.resize(nscales);
            if (nscales > 0) {
                std::memcpy(tensor.scales.data(), buf.data() + pos, static_cast<size_t>(nscales) * 4);
                pos += static_cast<uint64_t>(nscales) * 4;
            }
            pos = 128 + align64(pos - 128);
            uint64_t elem_bytes = (dtype == 2) ? 4 : 1;
            uint64_t raw_bytes = elem_count * elem_bytes;
            if (pos + raw_bytes > buf.size()) { err_out = "truncated tensor payload"; return nullptr; }
            tensor.raw.assign(buf.begin() + static_cast<ptrdiff_t>(pos), buf.begin() + static_cast<ptrdiff_t>(pos + raw_bytes));
            pos = 128 + align64((pos - 128) + raw_bytes);
            bundle->tensors.emplace(std::move(tname), std::move(tensor));
        }
        bundle->has_frost_rank_mlp =
            (bundle->tensors.count("fc1.weight") && bundle->tensors.count("fc1.bias") &&
             bundle->tensors.count("fc2.weight") && bundle->tensors.count("fc2.bias") &&
             bundle->tensors.count("fc3.weight") && bundle->tensors.count("fc3.bias")) ||
            (bundle->tensors.count("net.0.weight") && bundle->tensors.count("net.0.bias") &&
             bundle->tensors.count("net.2.weight") && bundle->tensors.count("net.2.bias") &&
             bundle->tensors.count("net.4.weight") && bundle->tensors.count("net.4.bias"));
        bundle->has_frost_embed_qr =
            bundle->tensors.count("qr_q_table") && bundle->tensors.count("qr_r_table");
        bundle->has_frost_retrieve =
            bundle->tensors.count("qt_fc1.weight") && bundle->tensors.count("qt_fc1.bias") &&
            bundle->tensors.count("qt_fc2.weight") && bundle->tensors.count("qt_fc2.bias");
        return bundle;
    }
};

// 256-stripe fine-grained lock table + Dual-Memory User State
struct alignas(64) UserMemoryState {
    float u_slow[kEmbedDim]{};
    float u_fast[kEmbedDim]{};
    float e_pivot = 0.0f;
    int64_t last_ts_ms = 0;
    bool dirty = false;
    std::unordered_map<uint32_t, float> cluster_exposure;
    std::unordered_map<uint32_t, int64_t> cluster_last_ms;
};

struct UserMemSnapshot {
    std::string user_id;
    float u_slow[kEmbedDim]{};
    float u_fast[kEmbedDim]{};
    float e_pivot = 0.0f;
    int64_t last_ts_ms = 0;
};

class StripedUserMemory {
public:
    static constexpr size_t kStripes = 256;

    Vec64i8 update_and_get_query(const std::string& user_id, const Vec64i8* obs_vec, float weight, int64_t ts_ms) {
        size_t stripe = std::hash<std::string>{}(user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        auto& st = stripes_[stripe].users[user_id];
        if (obs_vec && weight > 0.0f) {
            double dt_sec = 0.0;
            if (st.last_ts_ms > 0 && ts_ms > st.last_ts_ms) {
                dt_sec = static_cast<double>(ts_ms - st.last_ts_ms) / 1000.0;
            }
            // Clamp dt_sec to [0, 86400] against NTP/wall-clock jumps
            dt_sec = std::max(0.0, std::min(86400.0, dt_sec));
            double decay_fast = std::exp(-dt_sec / 1800.0);
            double decay_slow = std::exp(-dt_sec / 604800.0);
            for (int d = 0; d < kEmbedDim; ++d) {
                float x = static_cast<float>(obs_vec->data[d]) / 127.0f;
                st.u_fast[d] = static_cast<float>(st.u_fast[d] * decay_fast + weight * x);
                st.u_slow[d] = static_cast<float>(st.u_slow[d] * decay_slow + 0.15f * weight * x);
            }
            if (ts_ms > st.last_ts_ms) st.last_ts_ms = ts_ms;
            st.dirty = true;
        }
        float combined[kEmbedDim]{};
        for (int d = 0; d < kEmbedDim; ++d) {
            combined[d] = 0.65f * st.u_fast[d] + 0.35f * st.u_slow[d];
        }
        return quantize_unit_f32_to_i8(combined);
    }

    std::vector<UserMemSnapshot> take_dirty_snapshots() {
        std::vector<UserMemSnapshot> out;
        for (size_t s = 0; s < kStripes; ++s) {
            std::lock_guard<std::mutex> lk(stripes_[s].mu);
            for (auto& [uid, st] : stripes_[s].users) {
                if (!st.dirty) continue;
                UserMemSnapshot snap;
                snap.user_id = uid;
                std::memcpy(snap.u_slow, st.u_slow, sizeof(st.u_slow));
                std::memcpy(snap.u_fast, st.u_fast, sizeof(st.u_fast));
                snap.e_pivot = st.e_pivot;
                snap.last_ts_ms = st.last_ts_ms;
                st.dirty = false;
                out.push_back(std::move(snap));
            }
        }
        return out;
    }

    void restore_user(const UserMemSnapshot& snap) {
        size_t stripe = std::hash<std::string>{}(snap.user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        auto& st = stripes_[stripe].users[snap.user_id];
        std::memcpy(st.u_slow, snap.u_slow, sizeof(st.u_slow));
        std::memcpy(st.u_fast, snap.u_fast, sizeof(st.u_fast));
        st.e_pivot = snap.e_pivot;
        st.last_ts_ms = snap.last_ts_ms;
        st.dirty = false;
    }

    float hill_satiation_penalty(const std::string& user_id, uint32_t cluster_id, int64_t ts_ms) {
        size_t stripe = std::hash<std::string>{}(user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        auto it = stripes_[stripe].users.find(user_id);
        if (it == stripes_[stripe].users.end()) return 0.0f;
        auto& st = it->second;
        float exp_val = st.cluster_exposure[cluster_id];
        int64_t prev_ms = st.cluster_last_ms[cluster_id];
        if (prev_ms > 0 && ts_ms > prev_ms) {
            double dt_sec = std::min(86400.0, static_cast<double>(ts_ms - prev_ms) / 1000.0);
            exp_val *= static_cast<float>(std::exp(-dt_sec / 3600.0));
        }
        float km2 = 9.0f; // K_m = 3.0, n = 2
        float e2 = exp_val * exp_val;
        return 0.55f * (e2 / (e2 + km2));
    }

    void record_exposures(const std::string& user_id, const std::vector<uint32_t>& clusters, int64_t ts_ms) {
        size_t stripe = std::hash<std::string>{}(user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        auto& st = stripes_[stripe].users[user_id];
        for (uint32_t c : clusters) {
            int64_t prev_ms = st.cluster_last_ms[c];
            if (prev_ms > 0 && ts_ms > prev_ms) {
                double dt_sec = std::min(86400.0, static_cast<double>(ts_ms - prev_ms) / 1000.0);
                st.cluster_exposure[c] *= static_cast<float>(std::exp(-dt_sec / 3600.0));
            }
            st.cluster_exposure[c] += 1.0f;
            st.cluster_last_ms[c] = ts_ms;
        }
    }

    void erase_user(const std::string& user_id) {
        size_t stripe = std::hash<std::string>{}(user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        stripes_[stripe].users.erase(user_id);
    }

    bool has_user(const std::string& user_id) {
        size_t stripe = std::hash<std::string>{}(user_id) & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes_[stripe].mu);
        return stripes_[stripe].users.find(user_id) != stripes_[stripe].users.end();
    }

private:
    struct alignas(64) Stripe {
        std::mutex mu;
        std::unordered_map<std::string, UserMemoryState> users;
    };
    std::array<Stripe, kStripes> stripes_;
};

} // namespace frostbite
