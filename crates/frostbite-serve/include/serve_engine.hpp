#pragma once
// FrostbiteEngine: atomic ModelBundle+HNSW pairing, LIVE Frost-Rank INT8 MLP, atomic counters, proof_tag.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <openssl/hmac.h>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "cache_ring.hpp"
#include "frostbite_core.hpp"
#include "hnsw_sq8.hpp"
#include "json_min.hpp"
#include "sqlite_wal.hpp"

namespace frostbite {

inline std::string engine_hmac_sha256_hex(const std::string& key, const std::string& data) {
    unsigned int len = 0;
    uint8_t out[EVP_MAX_MD_SIZE];
    HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()),
         reinterpret_cast<const unsigned char*>(data.data()), data.size(), out, &len);
    static const char hex[] = "0123456789abcdef";
    std::string res(len * 2, '0');
    for (unsigned int i = 0; i < len; ++i) {
        res[2 * i] = hex[(out[i] >> 4) & 0xF];
        res[2 * i + 1] = hex[out[i] & 0xF];
    }
    return res;
}

inline std::vector<int> detect_fast_cpus(int& slow_start_out) {
    std::vector<std::pair<int, long>> freqs;
    for (int cpu = 0; cpu < 16; ++cpu) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        if (!f.is_open()) continue;
        long khz = 0;
        f >> khz;
        if (khz > 0) freqs.emplace_back(cpu, khz);
    }
    if (freqs.empty()) {
        slow_start_out = -1;
        return {};
    }
    long max_khz = 0;
    for (auto& [cpu, khz] : freqs) max_khz = std::max(max_khz, khz);
    std::vector<int> fast;
    slow_start_out = -1;
    for (auto& [cpu, khz] : freqs) {
        if (khz >= max_khz) fast.push_back(cpu);
        else if (slow_start_out < 0) slow_start_out = cpu;
    }
    return fast;
}

inline std::string cpu_list_str(const std::vector<int>& cpus) {
    if (cpus.empty()) return "auto";
    std::ostringstream os;
    for (size_t i = 0; i < cpus.size(); ++i) {
        if (i) os << ",";
        os << cpus[i];
    }
    return os.str();
}

struct ActiveModelPair {
    std::shared_ptr<const ModelBundle> bundle;
    std::shared_ptr<HnswSq8Index> index;
};

struct Top100Result {
    std::vector<RankedSlot> slots;
    bool frost_rank_ran = false;
};

class FrostbiteEngine {
public:
    explicit FrostbiteEngine(const std::string& db_path = "", std::string proof_secret = "frostbite-uds-local")
        : ring_(65536), cache_(2048, 1.0), snapshots_(1024, 180.0), proof_secret_(std::move(proof_secret)) {
        auto bundle = std::make_shared<ModelBundle>();
        bundle->space_version_id = 1;
        bundle->version_tag = "B0-coldstart";
        bundle->model_origin = "stage_b0_formula";
        bundle->model_stage = "B0";
        auto idx = std::make_shared<HnswSq8Index>(1);
        auto pair = std::make_shared<ActiveModelPair>(ActiveModelPair{bundle, idx});
        std::atomic_store(&active_pair_, pair);

        int slow_start = -1;
        fast_cpus_ = detect_fast_cpus(slow_start);

        if (!db_path.empty()) {
            std::string err;
            db_enabled_ = db_.open(db_path, err);
            sqlite_wal_integrity_ = db_enabled_ ? "wal_ok" : ("err:" + err);
            if (db_enabled_) {
                for (const auto& row : db_.load_active_items()) {
                    ItemRecord rec;
                    rec.post_id = row.post_id;
                    rec.author_id = row.author_id;
                    rec.cluster_id = row.cluster_id;
                    rec.simhash64_val = row.simhash64_val;
                    rec.created_ts_ms = row.created_ts_ms;
                    rec.bridge_score = row.bridge_score;
                    rec.rage_penalty = row.rage_penalty;
                    rec.text_sha256 = row.text_sha256;
                    std::memcpy(rec.vec.data, row.vec, 64);
                    idx->upsert_item(std::move(rec));
                }
                for (const auto& urow : db_.load_users_memory()) {
                    user_mem_.restore_user(urow);
                }
                int64_t min_seen_ts = realtime_now_ms() - PerUserSeenCache::kSeenWindowMs;
                for (const auto& srow : db_.load_recent_seen_posts(min_seen_ts)) {
                    seen_cache_.restore_seen(srow.user_id, srow.post_id, srow.seen_ts_ms);
                }
            }
            flusher_running_.store(true);
            flusher_thread_ = std::thread([this]() { flusher_loop(); });
        }
    }

    ~FrostbiteEngine() {
        flusher_running_.store(false);
        if (flusher_thread_.joinable()) flusher_thread_.join();
        flush_now();
    }

    std::shared_ptr<ActiveModelPair> get_active() const {
        return std::atomic_load(&active_pair_);
    }

    bool reload_bundle_bytes(
        const std::vector<uint8_t>& bytes,
        const uint8_t* pubkey32_or_null,
        std::string& err,
        const std::string& origin = "real_export",
        const std::string& stage = "B1") {
        auto new_bundle = ModelBundle::load_from_bytes(bytes, pubkey32_or_null, err, origin, stage);
        if (!new_bundle) return false;
        auto cur = get_active();
        auto new_idx = std::make_shared<HnswSq8Index>(new_bundle->space_version_id);
        for (auto item : cur->index->get_all_active()) {
            new_idx->upsert_item(std::move(item));
        }
        auto next_pair = std::make_shared<ActiveModelPair>(ActiveModelPair{new_bundle, new_idx});
        std::atomic_store(&active_pair_, next_pair);
        cache_.invalidate_all();
        return true;
    }

    bool load_bundle_file(const std::string& path, const std::string& origin, const std::string& stage, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) { err = "cannot open bundle file: " + path; return false; }
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return reload_bundle_bytes(bytes, nullptr, err, origin, stage);
    }

    void set_proof_secret(std::string s) { proof_secret_ = std::move(s); }
    void set_ef_search(size_t ef) { get_active()->index->set_ef_search(ef); }
    const std::vector<int>& fast_cpus() const { return fast_cpus_; }

    bool upsert_item(const JsonValue& body, std::string& post_id_out, std::string& err) {
        if (!body.is_obj()) { err = "body must be object"; return false; }
        auto batch_it = body.obj_val.find("items");
        if (batch_it != body.obj_val.end() && batch_it->second.is_arr()) {
            size_t ok_cnt = 0;
            for (const auto& item_j : batch_it->second.arr_val) {
                std::string pid_i, err_i;
                if (upsert_single_item(item_j, pid_i, err_i)) {
                    post_id_out = pid_i;
                    ++ok_cnt;
                }
            }
            if (ok_cnt == 0 && !batch_it->second.arr_val.empty()) {
                err = "all batch items failed validation";
                return false;
            }
            post_id_out = std::to_string(ok_cnt);
            return true;
        }
        return upsert_single_item(body, post_id_out, err);
    }

    static int64_t realtime_now_ms() {
        struct timespec ts{};
        ::clock_gettime(CLOCK_REALTIME, &ts);
        return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
    }

    static std::string truncate_utf8(const std::string& s, size_t max_bytes) {
        if (s.size() <= max_bytes) return s;
        size_t len = max_bytes;
        while (len > 0 && (static_cast<unsigned char>(s[len]) & 0xC0) == 0x80) --len;
        return s.substr(0, len);
    }

    static Vec64i8 fuse_topic_vec(const Vec64i8& base_vec, const std::string& anchor_text) {
        if (anchor_text.empty()) return base_vec;
        Vec64i8 anchor = frost_text_b0_embed(anchor_text);
        float blended[kEmbedDim]{};
        for (int i = 0; i < kEmbedDim; ++i) {
            blended[i] = 0.78f * (static_cast<float>(base_vec.data[i]) / 127.0f) +
                         0.22f * (static_cast<float>(anchor.data[i]) / 127.0f);
        }
        return quantize_unit_f32_to_i8(blended);
    }

    bool upsert_single_item(const JsonValue& body, std::string& post_id_out, std::string& err) {
        if (!body.is_obj()) { err = "body must be object"; return false; }
        std::string post_id = body.get_str("post_id");
        std::string author_id = body.get_str("author_id", "anon");
        std::string text = truncate_utf8(body.get_str("raw_text", body.get_str("text")), 2048);
        if (post_id.empty()) { err = "missing post_id"; return false; }
        if (!is_valid_utf8(post_id) || !is_valid_utf8(author_id) || !is_valid_utf8(text)) {
            err = "invalid UTF-8";
            return false;
        }
        double bridge = body.get_f64("bridge_score", 0.5);
        double rage = body.get_f64("rage_penalty", 0.0);
        if (!std::isfinite(bridge) || !std::isfinite(rage)) {
            err = "non-finite score";
            return false;
        }

        auto pair = get_active();
        SqliteWalStore::ExistingItemMeta prev;
        if (db_enabled_) prev = db_.get_item_meta(post_id);

        std::string eff_raw_text = !text.empty() ? text : prev.raw_text;
        std::string media_url = body.get_str("media_url");
        if (media_url.empty() && prev.exists) media_url = prev.media_url;
        std::string media_type = body.get_str("media_type");
        if (media_type.empty() && prev.exists) media_type = prev.media_type;
        std::string media_thumb_urls = "[]";
        auto th_it = body.obj_val.find("media_thumb_urls");
        if (th_it != body.obj_val.end() && th_it->second.is_arr() && !th_it->second.arr_val.empty()) {
            std::string arr_json = "[";
            size_t cnt = 0;
            for (const auto& el : th_it->second.arr_val) {
                if (!el.is_str() || el.str_val.empty()) continue;
                if (cnt >= 3) break;
                if (cnt > 0) arr_json += ",";
                arr_json += json_escape(el.str_val);
                ++cnt;
            }
            arr_json += "]";
            if (cnt > 0) media_thumb_urls = arr_json;
        } else if (th_it != body.obj_val.end() && th_it->second.is_str() && !th_it->second.str_val.empty() && th_it->second.str_val != "[]") {
            media_thumb_urls = th_it->second.str_val;
        }
        if ((media_thumb_urls == "[]" || media_thumb_urls.empty()) && prev.exists && !prev.media_thumb_urls.empty() && prev.media_thumb_urls != "[]") {
            media_thumb_urls = prev.media_thumb_urls;
        }

        bool has_cluster_in = (body.obj_val.find("cluster_id") != body.obj_val.end());
        uint32_t eff_cluster = has_cluster_in ? static_cast<uint32_t>(body.get_i64("cluster_id", 0))
                                              : (prev.exists ? prev.cluster_id : 0U);
        bool has_created_in = (body.obj_val.find("created_ts_ms") != body.obj_val.end());
        int64_t eff_created = has_created_in ? body.get_i64("created_ts_ms", realtime_now_ms())
                                             : (prev.exists && prev.created_ts_ms > 0 ? prev.created_ts_ms : realtime_now_ms());

        ItemRecord rec;
        rec.post_id = post_id;
        rec.author_id = author_id;
        rec.cluster_id = eff_cluster;
        rec.created_ts_ms = eff_created;
        rec.bridge_score = static_cast<float>(std::max(0.0, std::min(1.0, bridge)));
        rec.rage_penalty = static_cast<float>(std::max(0.0, rage));
        rec.text_sha256 = !eff_raw_text.empty() ? sha256_hex(eff_raw_text) : (prev.exists ? prev.text_sha256 : sha256_hex(""));
        rec.simhash64_val = !eff_raw_text.empty() ? simhash64(eff_raw_text) : (prev.exists ? prev.simhash64_val : simhash64(""));

        Vec64i8 base_vec{};
        auto vec_it = body.obj_val.find("vec");
        if (vec_it != body.obj_val.end() && vec_it->second.is_arr() && vec_it->second.arr_val.size() == kEmbedDim) {
            float tmp[kEmbedDim]{};
            for (size_t i = 0; i < kEmbedDim; ++i) {
                double v = vec_it->second.arr_val[i].num_val;
                if (!std::isfinite(v)) { err = "NaN/Inf in vec"; return false; }
                tmp[i] = static_cast<float>(v);
            }
            base_vec = quantize_unit_f32_to_i8(tmp);
        } else if (!eff_raw_text.empty()) {
            base_vec = frost_text_b0_embed(eff_raw_text);
        } else if (prev.exists && prev.has_base_vec) {
            std::memcpy(base_vec.data, prev.base_vec, 64);
        } else {
            base_vec = frost_text_b0_embed(eff_raw_text);
        }

        rec.vec = base_vec;
        auto vvit = body.obj_val.find("vision_vec");
        if (vvit != body.obj_val.end() && vvit->second.is_arr() && vvit->second.arr_val.size() == kEmbedDim) {
            float blended[kEmbedDim]{};
            float wt = eff_raw_text.empty() ? 0.0f : 0.65f;
            float wv = eff_raw_text.empty() ? 1.0f : 0.35f;
            for (size_t i = 0; i < kEmbedDim; ++i) {
                double vv = vvit->second.arr_val[i].num_val;
                if (!std::isfinite(vv)) { err = "NaN/Inf in vision_vec"; return false; }
                blended[i] = wt * (static_cast<float>(base_vec.data[i]) / 127.0f) + wv * static_cast<float>(vv);
            }
            base_vec = quantize_unit_f32_to_i8(blended);
            rec.vec = base_vec;
        }

        int topic_bucket = prev.exists ? prev.topic_bucket : -1;
        std::string subtopic_slug = prev.exists ? prev.subtopic_slug : "";
        std::string canonical_tags = prev.exists ? prev.canonical_tags : "";
        double topic_conf = prev.exists ? prev.topic_conf : 0.0;
        std::string topic_source = prev.exists ? prev.topic_source : "";
        int64_t topic_ts_ms = prev.exists ? prev.topic_ts_ms : 0;
        int topic_vec_fused = prev.exists ? prev.topic_vec_fused : 0;
        bool had_empty_payload = prev.exists && (prev.raw_text.empty() || prev.media_thumb_urls.empty() || prev.media_thumb_urls == "[]");
        bool got_new_payload = !text.empty() || (!media_thumb_urls.empty() && media_thumb_urls != "[]");
        if (had_empty_payload && got_new_payload && prev.topic_bucket == 0 && prev.topic_source == "lexicon" && prev.topic_conf <= 0.20) {
            topic_bucket = -1;
            subtopic_slug.clear();
            canonical_tags.clear();
            topic_conf = 0.0;
            topic_source.clear();
            topic_ts_ms = 0;
            topic_vec_fused = 0;
        }
        if (topic_bucket >= 0 && topic_bucket <= 15) {
            rec.cluster_id = static_cast<uint32_t>(topic_bucket);
            if (prev.exists && text.empty() && prev.topic_vec_fused == 1 && prev.has_vec) {
                std::memcpy(rec.vec.data, prev.vec, 64);
            } else {
                std::string anchor = "__topic_bucket_" + subtopic_slug + "__ " + subtopic_slug + " " + canonical_tags;
                rec.vec = fuse_topic_vec(base_vec, anchor);
            }
            topic_vec_fused = 1;
        }

        if (db_enabled_) {
            db_.upsert_item_row(
                rec.post_id, rec.author_id, rec.cluster_id, rec.simhash64_val,
                pair->bundle->space_version_id, rec.vec.data, base_vec.data, rec.created_ts_ms,
                rec.bridge_score, rec.rage_penalty, rec.text_sha256, eff_raw_text, media_url, media_type,
                topic_bucket, subtopic_slug, canonical_tags, topic_conf, topic_source, topic_ts_ms, topic_vec_fused, media_thumb_urls);
        }
        pair->index->upsert_item(std::move(rec));
        cache_.invalidate_all();
        post_id_out = post_id;
        return true;
    }

    bool update_item_topic(const JsonValue& body, std::string& err) {
        if (!body.is_obj()) { err = "body must be object"; return false; }
        std::string post_id = body.get_str("post_id");
        int topic_bucket = static_cast<int>(body.get_i64("topic_bucket", -1));
        if (post_id.empty()) { err = "missing post_id"; return false; }
        if (topic_bucket < 0 || topic_bucket > 15) { err = "topic_bucket must be 0..15"; return false; }
        std::string subtopic_slug = body.get_str("subtopic_slug");
        std::string canonical_tags = body.get_str("canonical_tags");
        double topic_conf = std::max(0.0, std::min(1.0, body.get_f64("topic_conf", 0.5)));
        std::string topic_source = body.get_str("topic_source", "lexicon");
        std::string anchor_text = body.get_str("anchor_text");
        if (!is_valid_utf8(post_id) || !is_valid_utf8(subtopic_slug) || !is_valid_utf8(canonical_tags) || !is_valid_utf8(anchor_text)) {
            err = "invalid UTF-8";
            return false;
        }
        auto pair = get_active();
        ItemRecord rec;
        if (!pair->index->find_by_post_id(post_id, rec)) {
            err = "post_id not found";
            return false;
        }
        Vec64i8 base_vec = rec.vec;
        if (db_enabled_) {
            auto meta = db_.get_item_meta(post_id);
            if (meta.exists && meta.has_base_vec) {
                std::memcpy(base_vec.data, meta.base_vec, 64);
            }
        }
        std::string eff_anchor = !anchor_text.empty() ? anchor_text : ("__topic_bucket_" + subtopic_slug + "__ " + subtopic_slug + " " + canonical_tags);
        Vec64i8 fused = fuse_topic_vec(base_vec, eff_anchor);
        rec.cluster_id = static_cast<uint32_t>(topic_bucket);
        rec.vec = fused;

        double rage_hint = body.get_f64("rage_hint", -1.0);
        if (std::isfinite(rage_hint) && rage_hint > 0.0) {
            float capped = static_cast<float>(std::min(0.4, rage_hint));
            if (capped > rec.rage_penalty) rec.rage_penalty = capped;
        }
        double bridge_hint = body.get_f64("bridge_hint", -1.0);
        if (std::isfinite(bridge_hint) && bridge_hint >= 0.0 && bridge_hint <= 1.0) {
            rec.bridge_score = static_cast<float>(0.5 * rec.bridge_score + 0.5 * bridge_hint);
        }

        int64_t now_ts = realtime_now_ms();
        if (db_enabled_) {
            db_.update_item_topic_row(
                post_id, topic_bucket, subtopic_slug, canonical_tags,
                topic_conf, topic_source, now_ts, fused.data, rec.rage_penalty, rec.bridge_score);
        }
        pair->index->upsert_item(std::move(rec));
        cache_.invalidate_all();
        return true;
    }

    bool delete_item(const std::string& post_id) {
        return get_active()->index->mark_deleted(post_id);
    }

    bool delete_user(const std::string& user_id, std::string& err) {
        user_mem_.erase_user(user_id);
        ring_.erase_user(user_id);
        cache_.invalidate_all();
        if (db_enabled_) return db_.purge_user_rtbf(user_id, err);
        return true;
    }

    bool has_user_in_ram(const std::string& user_id) {
        return user_mem_.has_user(user_id);
    }

    int push_events_batch(const JsonValue& body, size_t& accepted, std::string& err) {
        accepted = 0;
        if (db_enabled_ && db_.free_disk_bytes() < kMinFreeDiskBytes) {
            err = "disk free < 64 MiB (ENOSPC floor)";
            uds_last_error_ = err;
            return 507;
        }
        if (!body.is_obj()) { err = "body must be object"; return 400; }
        auto it = body.obj_val.find("events");
        if (it == body.obj_val.end() || !it->second.is_arr()) {
            err = "missing events array";
            return 400;
        }
        auto pair = get_active();
        for (const auto& ev_j : it->second.arr_val) {
            if (!ev_j.is_obj()) continue;
            TelemetryEvent ev;
            ev.event_id = ev_j.get_str("event_id");
            ev.user_id = ev_j.get_str("user_id");
            ev.post_id = ev_j.get_str("post_id");
            ev.author_id = ev_j.get_str("author_id");
            ev.event_type = ev_j.get_str("event_type", "impression");
            ev.dwell_ms = ev_j.get_i64("dwell_ms", 0);
            ev.position = static_cast<int32_t>(ev_j.get_i64("position", 0));
            ev.propensity = ev_j.get_f64("propensity", 1.0);
            ev.client_ts_ms = ev_j.get_i64("client_ts_ms", 0);
            ev.server_ts_ms = ev_j.get_i64("server_ts_ms", static_cast<int64_t>(std::time(nullptr)) * 1000LL);
            ev.watch_ms = ev_j.get_i64("watch_ms", 0);
            ev.duration_ms = ev_j.get_i64("duration_ms", 0);
            ev.replay_count = static_cast<int32_t>(ev_j.get_i64("replay_count", 0));
            ev.audio_muted = static_cast<int32_t>(ev_j.get_i64("audio_muted", 0));
            if (!std::isfinite(ev.propensity)) continue;
            if (ring_.push(ev)) {
                ++accepted;
                events_ingested_total_.fetch_add(1, std::memory_order_relaxed);
            } else {
                events_ring_dropped_total_.fetch_add(1, std::memory_order_relaxed);
            }

            float w = 0.0f;
            if (ev.event_type == "save" || ev.event_type == "reply" || ev.event_type == "share") w = 1.0f;
            else if (ev.event_type == "like" || ev.dwell_ms >= 5000) w = 0.35f;
            if (w > 0.0f && !ev.user_id.empty() && !ev.post_id.empty()) {
                ItemRecord rec;
                if (pair->index->find_by_post_id(ev.post_id, rec)) {
                    user_mem_.update_and_get_query(ev.user_id, &rec.vec, w, ev.server_ts_ms);
                }
            }
        }
        return 202;
    }

    std::string rank_json(const JsonValue& req, int& http_status) {
        double t0 = monotonic_now_sec();
        rank_requests_total_.fetch_add(1, std::memory_order_relaxed);
        if (!req.is_obj()) { http_status = 400; return "{\"error\":\"invalid request\"}"; }
        std::string req_id = req.get_str("request_id", "req-0");
        std::string user_id = req.get_str("user_id", "guest");
        std::string cursor = req.get_str("cursor_token", "");
        size_t limit = static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(200, req.get_i64("limit", 20))));

        auto pair = get_active();
        bool frost_rank_ran = pair->bundle->has_frost_rank_mlp;

        if (!cursor.empty()) {
            auto colon = cursor.find(':');
            if (colon != std::string::npos) {
                std::string snap_id = cursor.substr(0, colon);
                size_t offset = static_cast<size_t>(std::strtoul(cursor.substr(colon + 1).c_str(), nullptr, 10));
                std::vector<RankedSlot> slice;
                bool has_more = false;
                if (snapshots_.get_slice(
                        snap_id, offset, limit,
                        [&](const std::string& pid) { return pair->index->is_deleted_id(pid); },
                        slice, has_more)) {
                    std::string next_cur = has_more ? (snap_id + ":" + std::to_string(offset + slice.size())) : "";
                    double ms = (monotonic_now_sec() - t0) * 1000.0;
                    http_status = 200;
                    return serialize_rank_response(req_id, pair->bundle, snap_id, next_cur, slice, frost_rank_ran, false, ms);
                }
            }
        }

        bool bypass_cache = false;
        auto ctx_it = req.obj_val.find("context");
        if (ctx_it != req.obj_val.end() && ctx_it->second.is_obj()) {
            bypass_cache = (ctx_it->second.get_i64("bypass_cache", 0) != 0);
        }

        std::vector<std::string> hint_ids;
        auto hint_it = req.obj_val.find("candidate_hint_ids");
        if (hint_it != req.obj_val.end() && hint_it->second.is_arr()) {
            for (const auto& hv : hint_it->second.arr_val) {
                if (hv.is_str() && !hv.str_val.empty()) hint_ids.push_back(hv.str_val);
            }
        }
        bool has_hints = !hint_ids.empty();

        std::string cache_key = user_id + ":" + std::to_string(pair->bundle->space_version_id) + ":" + std::to_string(limit);
        std::vector<RankedSlot> cached_top100;
        bool should_refresh = false;
        if (!has_hints && !bypass_cache && user_id.empty() && cache_.get(cache_key, cached_top100, should_refresh) && !should_refresh) {
            std::vector<RankedSlot> live;
            for (const auto& s : cached_top100) {
                if (!pair->index->is_deleted_id(s.post_id)) live.push_back(s);
                if (live.size() >= limit) break;
            }
            double ms = (monotonic_now_sec() - t0) * 1000.0;
            http_status = 200;
            return serialize_rank_response(req_id, pair->bundle, "cached", "", live, frost_rank_ran, false, ms);
        }

        if (has_hints) {
            auto top = compute_top100(user_id, pair, &hint_ids);
            std::string snap_id = "snap-" + std::to_string(snapshot_seq_.fetch_add(1)) + "-" + std::to_string(pair->bundle->space_version_id);
            snapshots_.put(snap_id, top.slots);
            std::vector<RankedSlot> page1;
            std::vector<uint32_t> shown_clusters;
            for (const auto& s : top.slots) {
                if (pair->index->is_deleted_id(s.post_id)) continue;
                page1.push_back(s);
                shown_clusters.push_back(s.cluster_id);
                if (s.slot_type == "novelty") novelty_slot_hits_total_.fetch_add(1, std::memory_order_relaxed);
                novelty_slot_denominator_total_.fetch_add(1, std::memory_order_relaxed);
                if (page1.size() >= limit) break;
            }
            user_mem_.record_exposures(user_id, shown_clusters, monotonic_now_ms());
            std::string next_cur = (top.slots.size() > page1.size()) ? (snap_id + ":" + std::to_string(page1.size())) : "";
            double ms = (monotonic_now_sec() - t0) * 1000.0;
            http_status = 200;
            return serialize_rank_response(req_id, pair->bundle, snap_id, next_cur, page1, top.frost_rank_ran, false, ms);
        }

        auto sf_res = singleflight_.execute(cache_key, [&]() -> Singleflight<Top100Result>::Result {
            double c0 = monotonic_now_sec();
            auto top = compute_top100(user_id, pair, nullptr);
            double delta = monotonic_now_sec() - c0;
            cache_.put(cache_key, top.slots, 30.0, delta);
            return Singleflight<Top100Result>::Result{true, std::move(top), ""};
        });

        if (!sf_res.ok) {
            fallback_safe_mode_total_.fetch_add(1, std::memory_order_relaxed);
            uds_last_error_ = sf_res.error;
            http_status = 503;
            return "{\"error\":" + json_escape(sf_res.error) + "}";
        }

        std::string snap_id = "snap-" + std::to_string(snapshot_seq_.fetch_add(1)) + "-" + std::to_string(pair->bundle->space_version_id);
        snapshots_.put(snap_id, sf_res.value.slots);

        std::vector<RankedSlot> page1;
        std::vector<uint32_t> shown_clusters;
        for (const auto& s : sf_res.value.slots) {
            if (pair->index->is_deleted_id(s.post_id)) continue;
            page1.push_back(s);
            shown_clusters.push_back(s.cluster_id);
            if (s.slot_type == "novelty") novelty_slot_hits_total_.fetch_add(1, std::memory_order_relaxed);
            novelty_slot_denominator_total_.fetch_add(1, std::memory_order_relaxed);
            if (page1.size() >= limit) break;
        }
        user_mem_.record_exposures(user_id, shown_clusters, monotonic_now_ms());
        std::string next_cur = (sf_res.value.slots.size() > page1.size()) ? (snap_id + ":" + std::to_string(page1.size())) : "";
        double ms = (monotonic_now_sec() - t0) * 1000.0;
        http_status = 200;
        return serialize_rank_response(req_id, pair->bundle, snap_id, next_cur, page1, sf_res.value.frost_rank_ran, false, ms);
    }

    double novelty_ratio_window() const {
        uint64_t den = novelty_slot_denominator_total_.load(std::memory_order_relaxed);
        uint64_t hit = novelty_slot_hits_total_.load(std::memory_order_relaxed);
        return den > 0 ? (static_cast<double>(hit) / static_cast<double>(den)) : 0.25;
    }

    std::string health_json() const {
        auto pair = get_active();
        double free_mb = db_enabled_ ? (static_cast<double>(db_.free_disk_bytes()) / (1024.0 * 1024.0)) : 1024.0;
        double ram_mb = read_vmrss_mb();
        double soc_c = read_soc_temp_c();
#if defined(__aarch64__)
        const char* arch = "aarch64";
#elif defined(__arm__)
        const char* arch = "armv8l";
#else
        const char* arch = "x86_64";
#endif
        std::ostringstream os;
        os << "{"
           << "\"status\":\"ok\","
           << "\"engine\":\"cpp-uds-v1\","
           << "\"active_model_version\":" << json_escape(pair->bundle->version_tag) << ","
           << "\"model_origin\":" << json_escape(pair->bundle->model_origin) << ","
           << "\"model_stage\":" << json_escape(pair->bundle->model_stage) << ","
           << "\"space_version_id\":" << pair->bundle->space_version_id << ","
           << "\"bundle_sha256\":" << json_escape(pair->bundle->bundle_sha12) << ","
           << "\"frost_rank_loaded\":" << (pair->bundle->has_frost_rank_mlp ? "true" : "false") << ","
           << "\"frost_embed_loaded\":" << (pair->bundle->has_frost_embed_qr ? "true" : "false") << ","
           << "\"frost_retrieve_loaded\":" << (pair->bundle->has_frost_retrieve ? "true" : "false") << ","
           << "\"fax_pdpp_active\":true,"
           << "\"arch\":" << json_escape(arch) << ","
           << "\"neon_enabled\":" << (FROSTBITE_HAS_NEON ? "true" : "false") << ","
           << "\"serving_cpu_mask\":" << json_escape(cpu_list_str(fast_cpus_)) << ","
           << "\"ram_mb\":" << ram_mb << ","
           << "\"rss_mb\":" << ram_mb << ","
           << "\"soc_temp_c\":" << soc_c << ","
           << "\"cpu_temp_c\":" << soc_c << ","
           << "\"ring_fill_pct\":" << ring_.fill_pct() << ","
           << "\"sqlite_free_mb\":" << free_mb << ","
           << "\"sqlite_wal_integrity\":" << json_escape(sqlite_wal_integrity_) << ","
           << "\"active_items\":" << pair->index->active_count() << ","
           << "\"active_post_count\":" << pair->index->active_count() << ","
           << "\"classified_items\":" << (db_enabled_ ? db_.count_classified_items() : 0) << ","
           << "\"seen_cache_users\":" << seen_cache_.user_count() << ","
           << "\"ef_search\":" << pair->index->ef_search() << ","
           << "\"groq_media_status\":\"local_only\","
           << "\"vision_router_state\":\"GROQ_ACTIVE_COLLECTING\","
           << "\"rank_requests_total\":" << rank_requests_total_.load(std::memory_order_relaxed) << ","
           << "\"frost_rank_invocations_total\":" << frost_rank_invocations_total_.load(std::memory_order_relaxed) << ","
           << "\"events_ingested_total\":" << events_ingested_total_.load(std::memory_order_relaxed) << ","
           << "\"events_ring_dropped_total\":" << events_ring_dropped_total_.load(std::memory_order_relaxed) << ","
           << "\"events_sqlite_flushed_total\":" << events_sqlite_flushed_total_.load(std::memory_order_relaxed) << ","
           << "\"novelty_slot_hits_total\":" << novelty_slot_hits_total_.load(std::memory_order_relaxed) << ","
           << "\"novelty_slot_denominator_total\":" << novelty_slot_denominator_total_.load(std::memory_order_relaxed) << ","
           << "\"novelty_ratio_window\":" << novelty_ratio_window() << ","
           << "\"fallback_safe_mode_total\":" << fallback_safe_mode_total_.load(std::memory_order_relaxed) << ","
           << "\"uds_last_error\":" << json_escape(uds_last_error_)
           << "}";
        return os.str();
    }

    uint64_t frost_rank_invocations() const { return frost_rank_invocations_total_.load(std::memory_order_relaxed); }
    PriorityRingBuffer& ring() { return ring_; }
    XFetchCache<std::vector<RankedSlot>>& cache() { return cache_; }

    void flush_now() {
        if (!db_enabled_) return;
        std::string err;
        auto batch = ring_.drain(512);
        if (!batch.empty()) {
            bool enospc = false;
            if (db_.flush_events(batch, enospc, err)) {
                events_sqlite_flushed_total_.fetch_add(batch.size(), std::memory_order_relaxed);
            } else {
                uds_last_error_ = err;
            }
        }
        auto um_rows = user_mem_.take_dirty_snapshots();
        if (!um_rows.empty()) {
            if (!db_.upsert_users_memory(um_rows, err)) {
                uds_last_error_ = err;
            }
        }
        auto seen_rows = seen_cache_.take_dirty_rows();
        if (!seen_rows.empty()) {
            int64_t min_keep = realtime_now_ms() - PerUserSeenCache::kSeenWindowMs;
            if (!db_.flush_seen_posts(seen_rows, min_keep, err)) {
                uds_last_error_ = err;
            }
        }
    }

private:
    std::shared_ptr<ActiveModelPair> active_pair_;
    StripedUserMemory user_mem_;
    PriorityRingBuffer ring_;
    XFetchCache<std::vector<RankedSlot>> cache_;
    Singleflight<Top100Result> singleflight_;
    class PerUserSeenCache {
    public:
        static constexpr size_t kMaxUsers = 4096;
        static constexpr size_t kMaxPerUser = 512;
        static constexpr int64_t kSeenWindowMs = 21600000LL; // 6 hours

        std::unordered_map<std::string, int64_t> get_recent_seen(const std::string& user_id, int64_t now_ms) {
            std::unordered_map<std::string, int64_t> out;
            if (user_id.empty()) return out;
            std::lock_guard<std::mutex> lk(mu_);
            auto it = users_.find(user_id);
            if (it == users_.end()) return out;
            for (const auto& kv : it->second.ts_by_post) {
                if (now_ms >= kv.second && (now_ms - kv.second) < kSeenWindowMs) {
                    out.emplace(kv.first, kv.second);
                }
            }
            return out;
        }

        size_t user_count() const {
            std::lock_guard<std::mutex> lk(mu_);
            return users_.size();
        }

        void restore_seen(const std::string& user_id, const std::string& post_id, int64_t seen_ts_ms) {
            if (user_id.empty() || post_id.empty()) return;
            std::lock_guard<std::mutex> lk(mu_);
            auto& entry = users_[user_id];
            if (!entry.lru_it_valid) {
                lru_.push_front(user_id);
                entry.lru_it = lru_.begin();
                entry.lru_it_valid = true;
            }
            if (entry.ts_by_post.find(post_id) == entry.ts_by_post.end()) {
                entry.order.push_back(post_id);
            }
            entry.ts_by_post[post_id] = seen_ts_ms;
            while (entry.ts_by_post.size() > kMaxPerUser && !entry.order.empty()) {
                std::string old_pid = std::move(entry.order.front());
                entry.order.pop_front();
                entry.ts_by_post.erase(old_pid);
            }
            while (users_.size() > kMaxUsers && !lru_.empty()) {
                std::string evict_uid = std::move(lru_.back());
                lru_.pop_back();
                users_.erase(evict_uid);
            }
        }

        std::vector<SqliteWalStore::SeenPostRow> take_dirty_rows() {
            std::lock_guard<std::mutex> lk(mu_);
            std::vector<SqliteWalStore::SeenPostRow> out;
            out.swap(dirty_);
            return out;
        }

        void record_seen(const std::string& user_id, const std::vector<RankedSlot>& slots, int64_t now_ms) {
            if (user_id.empty() || slots.empty()) return;
            std::lock_guard<std::mutex> lk(mu_);
            auto& entry = users_[user_id];
            if (entry.lru_it_valid) {
                lru_.erase(entry.lru_it);
            }
            lru_.push_front(user_id);
            entry.lru_it = lru_.begin();
            entry.lru_it_valid = true;

            size_t cap = std::min<size_t>(slots.size(), 20);
            for (size_t i = 0; i < cap; ++i) {
                const auto& pid = slots[i].post_id;
                if (pid.empty()) continue;
                if (entry.ts_by_post.find(pid) == entry.ts_by_post.end()) {
                    entry.order.push_back(pid);
                }
                entry.ts_by_post[pid] = now_ms;
                dirty_.push_back(SqliteWalStore::SeenPostRow{user_id, pid, now_ms});
            }
            while (entry.ts_by_post.size() > kMaxPerUser && !entry.order.empty()) {
                std::string old_pid = std::move(entry.order.front());
                entry.order.pop_front();
                entry.ts_by_post.erase(old_pid);
            }
            while (users_.size() > kMaxUsers && !lru_.empty()) {
                std::string evict_uid = std::move(lru_.back());
                lru_.pop_back();
                users_.erase(evict_uid);
            }
        }

    private:
        struct UserEntry {
            std::deque<std::string> order;
            std::unordered_map<std::string, int64_t> ts_by_post;
            std::list<std::string>::iterator lru_it;
            bool lru_it_valid = false;
        };
        mutable std::mutex mu_;
        std::list<std::string> lru_;
        std::unordered_map<std::string, UserEntry> users_;
        std::vector<SqliteWalStore::SeenPostRow> dirty_;
    };

    PaginationSnapshotLRU snapshots_;
    PerUserSeenCache seen_cache_;
    SqliteWalStore db_;
    bool db_enabled_ = false;
    std::string sqlite_wal_integrity_ = "in_memory_only";
    std::string proof_secret_;
    std::string uds_last_error_;
    std::vector<int> fast_cpus_;
    std::atomic<uint64_t> snapshot_seq_{1};
    std::atomic<uint64_t> rank_requests_total_{0};
    std::atomic<uint64_t> frost_rank_invocations_total_{0};
    std::atomic<uint64_t> events_ingested_total_{0};
    std::atomic<uint64_t> events_ring_dropped_total_{0};
    std::atomic<uint64_t> events_sqlite_flushed_total_{0};
    std::atomic<uint64_t> novelty_slot_hits_total_{0};
    std::atomic<uint64_t> novelty_slot_denominator_total_{0};
    std::atomic<uint64_t> fallback_safe_mode_total_{0};
    std::atomic<bool> flusher_running_{false};
    std::thread flusher_thread_;

    static void pin_flusher_slow_cluster() {
#ifdef __linux__
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        int count = 0;
        for (int cpu = 0; cpu < 8; ++cpu) {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
            long freq = 0;
            if ((f >> freq) && freq > 0 && freq < 1800000) {
                CPU_SET(cpu, &cpuset);
                ++count;
            }
        }
        if (count == 0) {
            for (int cpu = 4; cpu < 8; ++cpu) CPU_SET(cpu, &cpuset);
        }
#if defined(__ANDROID__)
        sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
#endif
    }

    void flusher_loop() {
        pin_flusher_slow_cluster();
        int ticks = 0;
        while (flusher_running_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            ++ticks;
            if (ring_.size() >= 512 || ticks >= 50) {
                flush_now();
                ticks = 0;
            }
        }
    }

    static double read_vmrss_mb() {
        std::ifstream ifs("/proc/self/status");
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                long kb = std::strtol(line.c_str() + 6, nullptr, 10);
                return static_cast<double>(kb) / 1024.0;
            }
        }
        return 0.0;
    }

    static double read_soc_temp_c() {
        for (int i = 0; i < 16; ++i) {
            std::ifstream ifs("/sys/class/thermal/thermal_zone" + std::to_string(i) + "/temp");
            if (!ifs.is_open()) continue;
            long raw = 0;
            ifs >> raw;
            if (raw >= 10000 && raw <= 120000) return static_cast<double>(raw) / 1000.0;
        }
        // Fallback for unrooted Termux where thermal_zone is EACCES: battery temp in tenths of deg C
        std::ifstream bifs("/sys/class/power_supply/battery/temp");
        if (bifs.is_open()) {
            long braw = 0;
            bifs >> braw;
            if (braw >= 50 && braw <= 1000) return static_cast<double>(braw) / 10.0;
        }
        return 0.0;
    }

    Top100Result compute_top100(const std::string& user_id, const std::shared_ptr<ActiveModelPair>& pair, const std::vector<std::string>* hint_ids = nullptr) {
        Top100Result result;
        size_t total = pair->index->active_count();
        if (total == 0) return result;

        int64_t now_ms = monotonic_now_ms();
        Vec64i8 query = user_mem_.update_and_get_query(user_id, nullptr, 0.0f, now_ms);
        float qr_u[kEmbedDim]{};
        bool has_qr_u = pair->bundle->compose_qr_id_embed(user_id, qr_u);
        if (pair->bundle->has_frost_retrieve && total > 250) {
            float qt_in[144]{};
            for (int d = 0; d < kEmbedDim; ++d) {
                qt_in[d] = static_cast<float>(query.data[d]) / 127.0f;
                qt_in[64 + d] = has_qr_u ? qr_u[d] : 0.0f;
            }
            qt_in[128] = static_cast<float>(std::min<size_t>(total, 10000)) / 10000.0f;
            pair->bundle->score_query_tower_int8(qt_in, query);
        } else if (has_qr_u) {
            float fused[kEmbedDim]{};
            for (int d = 0; d < kEmbedDim; ++d) {
                fused[d] = 0.80f * (static_cast<float>(query.data[d]) / 127.0f) + 0.20f * qr_u[d];
            }
            query = quantize_unit_f32_to_i8(fused);
        }

        std::vector<ItemRecord> pool;
        if (hint_ids && !hint_ids->empty()) {
            for (const auto& pid : *hint_ids) {
                ItemRecord rec;
                if (pair->index->find_by_post_id(pid, rec)) pool.push_back(std::move(rec));
            }
        }
        if (pool.empty()) {
            if (total < 50) {
                pool = pair->index->get_all_active();
            } else {
                auto hits = pair->index->search(query, 200);
                for (auto& h : hits) pool.push_back(std::move(h.second));
            }
        }

        struct ScoredCand {
            ItemRecord item;
            double score;
            bool seen_demoted;
        };
        std::vector<ScoredCand> scored;
        scored.reserve(pool.size());
        auto recent_seen = seen_cache_.get_recent_seen(user_id, realtime_now_ms());
        bool use_mlp = pair->bundle->has_frost_rank_mlp;
        for (const auto& item : pool) {
            double age_hr = std::max(0.0, static_cast<double>(now_ms - item.created_ts_ms) / 3600000.0);
            double recency = std::exp(-age_hr / 24.0);
            double sim = static_cast<double>(dot_i8(query, item.vec)) / (127.0 * 127.0);
            double sat_pen = static_cast<double>(user_mem_.hill_satiation_penalty(user_id, item.cluster_id, now_ms));
            double s = 0.0;
            if (use_mlp) {
                float feat[32]{};
                feat[0] = static_cast<float>(sim);
                feat[1] = static_cast<float>(recency);
                feat[2] = item.bridge_score;
                feat[3] = item.rage_penalty;
                feat[4] = static_cast<float>(sat_pen);
                feat[5] = static_cast<float>(item.cluster_id % 16) / 16.0f;
                for (int k = 6; k < 32; ++k) {
                    feat[k] = static_cast<float>(item.vec.data[k - 6]) / 127.0f;
                }
                float mlp_out = 0.0f;
                if (pair->bundle->score_frost_rank_int8(feat, mlp_out)) {
                    frost_rank_invocations_total_.fetch_add(1, std::memory_order_relaxed);
                    result.frost_rank_ran = true;
                    s = static_cast<double>(mlp_out) + 0.35 * recency + 0.85 * sim + 0.15 * item.bridge_score - item.rage_penalty - sat_pen;
                } else {
                    s = 0.45 * sim + 0.25 * recency + 0.20 * item.bridge_score + 0.10 - item.rage_penalty - sat_pen;
                }
            } else {
                s = (total < 50)
                        ? (0.45 * recency + 0.30 * sim + 0.15 * item.bridge_score + 0.10 - item.rage_penalty - sat_pen)
                        : (0.45 * sim + 0.25 * recency + 0.20 * item.bridge_score + 0.10 - item.rage_penalty - sat_pen);
            }
            bool is_seen_demoted = false;
            int64_t rt_now_ms = realtime_now_ms();
            auto seen_it = recent_seen.find(item.post_id);
            if (seen_it != recent_seen.end()) {
                double age_seen_hr = std::max(0.0, static_cast<double>(rt_now_ms - seen_it->second) / 3600000.0);
                double seen_pen = 1.65 * std::exp(-age_seen_hr / 3.0);
                s -= seen_pen;
                is_seen_demoted = true;
            }
            scored.push_back(ScoredCand{item, s, is_seen_demoted});
        }
        std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
            return a.score > b.score;
        });

        // Incremental Cholesky Greedy MAP DPP (FaX-pDPP, Chen et al.) over top K <= 120
        size_t K = std::min<size_t>(scored.size(), 120);
        if (K >= 2) {
            size_t M = std::min<size_t>(K, 30);
            std::vector<double> qual(K), d2(K);
            std::vector<bool> picked(K, false);
            for (size_t i = 0; i < K; ++i) {
                double q = std::exp(std::max(-4.0, std::min(4.0, 0.5 * scored[i].score)));
                qual[i] = q;
                d2[i] = q * q;
            }
            std::vector<std::vector<double>> C(M, std::vector<double>(K, 0.0));
            std::vector<ScoredCand> dpp_ordered;
            dpp_ordered.reserve(scored.size());
            for (size_t step = 0; step < M; ++step) {
                size_t best_j = K;
                double best_d2 = -1.0;
                for (size_t i = 0; i < K; ++i) {
                    if (!picked[i] && d2[i] > best_d2) { best_d2 = d2[i]; best_j = i; }
                }
                if (best_j == K || best_d2 < 1e-9) break;
                picked[best_j] = true;
                dpp_ordered.push_back(scored[best_j]);
                double norm_d = std::sqrt(best_d2);
                for (size_t i = 0; i < K; ++i) {
                    if (picked[i]) continue;
                    double cos_ij = std::max(0.0, static_cast<double>(dot_i8(scored[best_j].item.vec, scored[i].item.vec)) / (127.0 * 127.0));
                    double L_ji = qual[best_j] * qual[i] * (0.1 + 0.9 * cos_ij);
                    double dot_c = 0.0;
                    for (size_t s = 0; s < step; ++s) dot_c += C[s][best_j] * C[s][i];
                    double e_i = (L_ji - dot_c) / norm_d;
                    C[step][i] = e_i;
                    d2[i] = std::max(0.0, d2[i] - e_i * e_i);
                }
            }
            for (size_t i = 0; i < scored.size(); ++i) {
                if (i >= K || !picked[i]) dpp_ordered.push_back(std::move(scored[i]));
            }
            scored = std::move(dpp_ordered);
        }

        std::unordered_set<std::string> seen_sha;
        std::vector<uint64_t> seen_simhash;
        std::vector<Vec64i8> seen_vecs;
        std::unordered_map<std::string, int> author_counts;
        std::unordered_map<uint32_t, int> cluster_counts_10;
        bool multi_cluster = false;
        {
            uint32_t first_c = scored.empty() ? 0 : scored[0].item.cluster_id;
            for (const auto& c : scored) {
                if (c.item.cluster_id != first_c) { multi_cluster = true; break; }
            }
        }

        bool has_hints = (hint_ids && !hint_ids->empty());
        std::vector<std::pair<const ScoredCand*, bool>> deferred;
        for (const auto& c : scored) {
            if (result.slots.size() >= 200) break;
            bool is_dup = (!c.item.text_sha256.empty() && seen_sha.count(c.item.text_sha256));
            if (!is_dup) {
                for (size_t di = 0; di < seen_simhash.size(); ++di) {
                    if (hamming64(seen_simhash[di], c.item.simhash64_val) <= 6 ||
                        dot_i8(seen_vecs[di], c.item.vec) >= 14516) {
                        is_dup = true;
                        break;
                    }
                }
            }
            bool cap_hit = (result.slots.size() < 20 && author_counts[c.item.author_id] >= 2) ||
                           (multi_cluster && result.slots.size() < 10 && cluster_counts_10[c.item.cluster_id] >= 3);
            if (is_dup || cap_hit) {
                if (has_hints) deferred.emplace_back(&c, is_dup);
                continue;
            }

            if (!c.item.text_sha256.empty()) seen_sha.insert(c.item.text_sha256);
            seen_simhash.push_back(c.item.simhash64_val);
            seen_vecs.push_back(c.item.vec);
            if (result.slots.size() < 20) author_counts[c.item.author_id]++;
            if (result.slots.size() < 10) cluster_counts_10[c.item.cluster_id]++;

            size_t slot_idx = result.slots.size() + 1;
            std::string stype = (slot_idx % 4 == 0) ? "novelty" : "exploit";
            double prop = (stype == "novelty") ? 0.25 : 0.75;
            const char* reason = c.seen_demoted ? "seen_demoted" : (result.frost_rank_ran ? "frost_rank_mlp_int8" : ((total < 50) ? "b0_coldstart" : "s2_hnsw_pdpp"));
            result.slots.push_back(RankedSlot{c.item.post_id, c.item.author_id, c.item.cluster_id, c.score, stype, prop, reason});
        }
        // Pass 2 (hinted feeds only): backfill deferred items at the bottom so MATCH stays 100% transparent
        for (const auto& [cp, is_dup] : deferred) {
            if (result.slots.size() >= 200) break;
            size_t slot_idx = result.slots.size() + 1;
            std::string stype = (slot_idx % 4 == 0) ? "novelty" : "exploit";
            double prop = (stype == "novelty") ? 0.25 : 0.75;
            double demoted_score = is_dup ? (cp->score - 1.0) : cp->score;
            const char* reason = is_dup ? "simhash_dedup_demoted" : (cp->seen_demoted ? "seen_demoted" : "author_cap_backfill");
            result.slots.push_back(RankedSlot{cp->item.post_id, cp->item.author_id, cp->item.cluster_id, demoted_score, stype, prop, reason});
        }
        seen_cache_.record_seen(user_id, result.slots, realtime_now_ms());
        return result;
    }

    std::string serialize_rank_response(
        const std::string& req_id,
        const std::shared_ptr<const ModelBundle>& bundle,
        const std::string& snap_id,
        const std::string& next_cur,
        const std::vector<RankedSlot>& items,
        bool frost_rank_ran,
        bool degraded,
        double latency_ms) const {
        int64_t epoch_min = static_cast<int64_t>(std::time(nullptr)) / 60;
        std::string proof_msg = req_id + "|" + std::to_string(bundle->space_version_id) + "|" +
                                bundle->bundle_sha12 + "|" + (frost_rank_ran ? "1" : "0") + "|" +
                                std::to_string(epoch_min);
        std::string proof_tag = engine_hmac_sha256_hex(proof_secret_, proof_msg).substr(0, 8);
#if defined(__aarch64__)
        const char* arch = "aarch64";
#elif defined(__arm__)
        const char* arch = "armv8l";
#else
        const char* arch = "x86_64";
#endif
        std::ostringstream os;
        os << "{"
           << "\"request_id\":" << json_escape(req_id) << ","
           << "\"engine\":\"cpp-uds-v1\","
           << "\"frost_rank_ran\":" << (frost_rank_ran ? "true" : "false") << ","
           << "\"model_version\":" << json_escape(bundle->version_tag) << ","
           << "\"model_origin\":" << json_escape(bundle->model_origin) << ","
           << "\"model_stage\":" << json_escape(bundle->model_stage) << ","
           << "\"space_version_id\":" << bundle->space_version_id << ","
           << "\"bundle_sha256\":" << json_escape(bundle->bundle_sha12) << ","
           << "\"arch\":" << json_escape(arch) << ","
           << "\"proof_tag\":" << json_escape(proof_tag) << ","
           << "\"novelty_ratio_window\":" << novelty_ratio_window() << ","
           << "\"snapshot_id\":" << json_escape(snap_id) << ","
           << "\"next_cursor\":" << (next_cur.empty() ? "null" : json_escape(next_cur)) << ","
           << "\"degraded\":" << (degraded ? "true" : "false") << ","
           << "\"latency_ms\":" << latency_ms << ","
           << "\"items\":[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) os << ",";
            os << "{"
               << "\"id\":" << json_escape(items[i].post_id) << ","
               << "\"post_id\":" << json_escape(items[i].post_id) << ","
               << "\"author_id\":" << json_escape(items[i].author_id) << ","
               << "\"cluster_id\":" << items[i].cluster_id << ","
               << "\"score\":" << items[i].score << ","
               << "\"slot_type\":" << json_escape(items[i].slot_type) << ","
               << "\"propensity\":" << items[i].propensity << ","
               << "\"reason_code\":" << json_escape(items[i].reason_code)
               << "}";
        }
        os << "]}";
        return os.str();
    }
};

} // namespace frostbite
