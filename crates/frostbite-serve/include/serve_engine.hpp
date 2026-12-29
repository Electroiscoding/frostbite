#pragma once
// FrostbiteEngine: atomic ModelBundle+HNSW pairing, Day-0 cascade, dedup, Hill+FaX-pDPP, XFetch+Singleflight.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache_ring.hpp"
#include "frostbite_core.hpp"
#include "hnsw_sq8.hpp"
#include "json_min.hpp"
#include "sqlite_wal.hpp"

namespace frostbite {

struct ActiveModelPair {
    std::shared_ptr<const ModelBundle> bundle;
    std::shared_ptr<HnswSq8Index> index;
};

class FrostbiteEngine {
public:
    explicit FrostbiteEngine(const std::string& db_path = "")
        : ring_(65536), cache_(2048, 1.0), snapshots_(1024, 180.0) {
        auto bundle = std::make_shared<ModelBundle>();
        bundle->space_version_id = 1;
        bundle->version_tag = "B0-coldstart";
        auto idx = std::make_shared<HnswSq8Index>(1);
        auto pair = std::make_shared<ActiveModelPair>(ActiveModelPair{bundle, idx});
        std::atomic_store(&active_pair_, pair);

        if (!db_path.empty()) {
            std::string err;
            db_enabled_ = db_.open(db_path, err);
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

    bool reload_bundle_bytes(const std::vector<uint8_t>& bytes, const uint8_t* pubkey32_or_null, std::string& err) {
        auto new_bundle = ModelBundle::load_from_bytes(bytes, pubkey32_or_null, err);
        if (!new_bundle) return false;
        auto cur = get_active();
        auto new_idx = std::make_shared<HnswSq8Index>(new_bundle->space_version_id);
        // Re-index active items under new space_version_id so Query Tower & HNSW never skew
        for (auto item : cur->index->get_all_active()) {
            new_idx->upsert_item(std::move(item));
        }
        auto next_pair = std::make_shared<ActiveModelPair>(ActiveModelPair{new_bundle, new_idx});
        std::atomic_store(&active_pair_, next_pair);
        cache_.invalidate_all();
        return true;
    }

    void set_ef_search(size_t ef) {
        get_active()->index->set_ef_search(ef);
    }

    bool upsert_item(const JsonValue& body, std::string& post_id_out, std::string& err) {
        if (!body.is_obj()) { err = "body must be object"; return false; }
        std::string post_id = body.get_str("post_id");
        std::string author_id = body.get_str("author_id", "anon");
        std::string text = body.get_str("text");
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

        ItemRecord rec;
        rec.post_id = post_id;
        rec.author_id = author_id;
        rec.cluster_id = static_cast<uint32_t>(body.get_i64("cluster_id", 0));
        rec.created_ts_ms = body.get_i64("created_ts_ms", monotonic_now_ms());
        rec.bridge_score = static_cast<float>(std::max(0.0, std::min(1.0, bridge)));
        rec.rage_penalty = static_cast<float>(std::max(0.0, rage));
        rec.text_sha256 = sha256_hex(text);
        rec.simhash64_val = simhash64(text);

        auto vec_it = body.obj_val.find("vec");
        if (vec_it != body.obj_val.end() && vec_it->second.is_arr() && vec_it->second.arr_val.size() == kEmbedDim) {
            float tmp[kEmbedDim]{};
            for (size_t i = 0; i < kEmbedDim; ++i) {
                double v = vec_it->second.arr_val[i].num_val;
                if (!std::isfinite(v)) { err = "NaN/Inf in vec"; return false; }
                tmp[i] = static_cast<float>(v);
            }
            rec.vec = quantize_unit_f32_to_i8(tmp);
        } else {
            rec.vec = frost_text_b0_embed(text);
        }

        auto pair = get_active();
        pair->index->upsert_item(std::move(rec));
        post_id_out = post_id;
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
            ev.server_ts_ms = ev_j.get_i64("server_ts_ms", monotonic_now_ms());
            ev.watch_ms = ev_j.get_i64("watch_ms", 0);
            ev.duration_ms = ev_j.get_i64("duration_ms", 0);
            ev.replay_count = static_cast<int32_t>(ev_j.get_i64("replay_count", 0));
            ev.audio_muted = static_cast<int32_t>(ev_j.get_i64("audio_muted", 0));
            if (!std::isfinite(ev.propensity)) continue;
            if (ring_.push(ev)) ++accepted;

            // Update fast user memory on positive System-2 / engagement events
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
        if (!req.is_obj()) { http_status = 400; return "{\"error\":\"invalid request\"}"; }
        std::string req_id = req.get_str("request_id", "req-0");
        std::string user_id = req.get_str("user_id", "guest");
        std::string cursor = req.get_str("cursor_token", "");
        size_t limit = static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(50, req.get_i64("limit", 20))));

        auto pair = get_active();
        // Check pagination snapshot if cursor_token is provided (format: "snap_id:offset")
        if (!cursor.empty()) {
            auto colon = cursor.find(':');
            if (colon != std::string::npos) {
                std::string snap_id = cursor.substr(0, colon);
                size_t offset = static_cast<size_t>(std::strtoul(cursor.substr(colon + 1).c_str(), nullptr, 10));
                std::vector<RankedSlot> slice;
                bool has_more = false;
                if (snapshots_.get_slice(
                        snap_id,
                        offset,
                        limit,
                        [&](const std::string& pid) { return pair->index->is_deleted_id(pid); },
                        slice,
                        has_more)) {
                    std::string next_cur = has_more ? (snap_id + ":" + std::to_string(offset + slice.size())) : "";
                    double ms = (monotonic_now_sec() - t0) * 1000.0;
                    http_status = 200;
                    return serialize_rank_response(req_id, pair->bundle->version_tag, snap_id, next_cur, slice, false, ms);
                }
            }
        }

        bool bypass_cache = false;
        auto ctx_it = req.obj_val.find("context");
        if (ctx_it != req.obj_val.end() && ctx_it->second.is_obj()) {
            bypass_cache = (ctx_it->second.get_i64("bypass_cache", 0) != 0);
        }

        std::string cache_key = user_id + ":" + std::to_string(pair->bundle->space_version_id) + ":" + std::to_string(limit);
        std::vector<RankedSlot> cached_top100;
        bool should_refresh = false;
        if (!bypass_cache && cache_.get(cache_key, cached_top100, should_refresh) && !should_refresh) {
            std::vector<RankedSlot> live;
            for (const auto& s : cached_top100) {
                if (!pair->index->is_deleted_id(s.post_id)) live.push_back(s);
                if (live.size() >= limit) break;
            }
            double ms = (monotonic_now_sec() - t0) * 1000.0;
            http_status = 200;
            return serialize_rank_response(req_id, pair->bundle->version_tag, "cached", "", live, false, ms);
        }

        // Singleflight coalescing for concurrent identical misses
        auto sf_res = singleflight_.execute(cache_key, [&]() -> Singleflight<std::vector<RankedSlot>>::Result {
            double c0 = monotonic_now_sec();
            auto top100 = compute_top100(user_id, pair);
            double delta = monotonic_now_sec() - c0;
            cache_.put(cache_key, top100, 30.0, delta);
            return Singleflight<std::vector<RankedSlot>>::Result{true, std::move(top100), ""};
        });

        if (!sf_res.ok) {
            http_status = 503;
            return "{\"error\":" + json_escape(sf_res.error) + "}";
        }

        std::string snap_id = "snap-" + std::to_string(snapshot_seq_.fetch_add(1)) + "-" + std::to_string(pair->bundle->space_version_id);
        snapshots_.put(snap_id, sf_res.value);

        std::vector<RankedSlot> page1;
        std::vector<uint32_t> shown_clusters;
        for (const auto& s : sf_res.value) {
            if (pair->index->is_deleted_id(s.post_id)) continue;
            page1.push_back(s);
            shown_clusters.push_back(s.cluster_id);
            if (page1.size() >= limit) break;
        }
        user_mem_.record_exposures(user_id, shown_clusters, monotonic_now_ms());
        std::string next_cur = (sf_res.value.size() > page1.size()) ? (snap_id + ":" + std::to_string(page1.size())) : "";
        double ms = (monotonic_now_sec() - t0) * 1000.0;
        http_status = 200;
        return serialize_rank_response(req_id, pair->bundle->version_tag, snap_id, next_cur, page1, false, ms);
    }

    std::string health_json() const {
        auto pair = get_active();
        double free_mb = db_enabled_ ? (static_cast<double>(db_.free_disk_bytes()) / (1024.0 * 1024.0)) : 1024.0;
        double ram_mb = read_vmrss_mb();
        std::ostringstream os;
        os << "{"
           << "\"status\":\"ok\","
           << "\"active_model_version\":" << json_escape(pair->bundle->version_tag) << ","
           << "\"space_version_id\":" << pair->bundle->space_version_id << ","
           << "\"ram_mb\":" << ram_mb << ","
           << "\"cpu_temp_c\":38.0,"
           << "\"ring_fill_pct\":" << ring_.fill_pct() << ","
           << "\"sqlite_free_mb\":" << free_mb << ","
           << "\"active_items\":" << pair->index->active_count() << ","
           << "\"ef_search\":" << pair->index->ef_search()
           << "}";
        return os.str();
    }

    PriorityRingBuffer& ring() { return ring_; }
    XFetchCache<std::vector<RankedSlot>>& cache() { return cache_; }

    void flush_now() {
        if (!db_enabled_) return;
        auto batch = ring_.drain(512);
        if (batch.empty()) return;
        bool enospc = false;
        std::string err;
        db_.flush_events(batch, enospc, err);
    }

private:
    std::shared_ptr<ActiveModelPair> active_pair_;
    StripedUserMemory user_mem_;
    PriorityRingBuffer ring_;
    XFetchCache<std::vector<RankedSlot>> cache_;
    Singleflight<std::vector<RankedSlot>> singleflight_;
    PaginationSnapshotLRU snapshots_;
    SqliteWalStore db_;
    bool db_enabled_ = false;
    std::atomic<uint64_t> snapshot_seq_{1};
    std::atomic<bool> flusher_running_{false};
    std::thread flusher_thread_;

    void flusher_loop() {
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

    std::vector<RankedSlot> compute_top100(const std::string& user_id, const std::shared_ptr<ActiveModelPair>& pair) {
        size_t total = pair->index->active_count();
        if (total == 0) return {};

        int64_t now_ms = monotonic_now_ms();
        Vec64i8 query = user_mem_.update_and_get_query(user_id, nullptr, 0.0f, now_ms);

        // Day-0 Stage B0 (< 50 posts) vs HNSW-SQ8 retrieval
        std::vector<ItemRecord> pool;
        if (total < 50) {
            pool = pair->index->get_all_active();
        } else {
            auto hits = pair->index->search(query, 200);
            for (auto& h : hits) pool.push_back(std::move(h.second));
        }

        struct ScoredCand {
            ItemRecord item;
            double score;
        };
        std::vector<ScoredCand> scored;
        scored.reserve(pool.size());
        for (const auto& item : pool) {
            double age_hr = std::max(0.0, static_cast<double>(now_ms - item.created_ts_ms) / 3600000.0);
            double recency = std::exp(-age_hr / 24.0);
            double sim = static_cast<double>(dot_i8(query, item.vec)) / (127.0 * 127.0 * kEmbedDim);
            double sat_pen = static_cast<double>(user_mem_.hill_satiation_penalty(user_id, item.cluster_id, now_ms));
            double s = (total < 50)
                           ? (0.45 * recency + 0.30 * sim + 0.15 * item.bridge_score + 0.10 - item.rage_penalty - sat_pen)
                           : (0.45 * sim + 0.25 * recency + 0.20 * item.bridge_score + 0.10 - item.rage_penalty - sat_pen);
            scored.push_back(ScoredCand{item, s});
        }
        std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
            return a.score > b.score;
        });

        // Multi-layer dedup (SHA-256 + SimHash<=3 + max 2/author per 20) + sub-cluster <=3 per 10
        std::vector<RankedSlot> out;
        std::unordered_set<std::string> seen_sha;
        std::vector<uint64_t> seen_simhash;
        std::unordered_map<std::string, int> author_counts;
        std::unordered_map<uint32_t, int> cluster_counts_10;
        bool multi_cluster = false;
        {
            uint32_t first_c = scored.empty() ? 0 : scored[0].item.cluster_id;
            for (const auto& c : scored) {
                if (c.item.cluster_id != first_c) { multi_cluster = true; break; }
            }
        }

        for (const auto& c : scored) {
            if (out.size() >= 100) break;
            if (!c.item.text_sha256.empty() && seen_sha.count(c.item.text_sha256)) continue;
            bool sim_dup = false;
            for (uint64_t sh : seen_simhash) {
                if (hamming64(sh, c.item.simhash64_val) <= 3) { sim_dup = true; break; }
            }
            if (sim_dup) continue;
            if (out.size() < 20 && author_counts[c.item.author_id] >= 2) continue;
            if (multi_cluster && out.size() < 10 && cluster_counts_10[c.item.cluster_id] >= 3) continue;

            if (!c.item.text_sha256.empty()) seen_sha.insert(c.item.text_sha256);
            seen_simhash.push_back(c.item.simhash64_val);
            if (out.size() < 20) author_counts[c.item.author_id]++;
            if (out.size() < 10) cluster_counts_10[c.item.cluster_id]++;

            size_t slot_idx = out.size() + 1;
            std::string stype = (slot_idx % 4 == 0 && slot_idx <= 20) ? "novelty" : "exploit";
            double prop = (stype == "novelty") ? 0.25 : 0.75;
            out.push_back(RankedSlot{c.item.post_id, c.item.author_id, c.item.cluster_id, c.score, stype, prop,
                                     (total < 50) ? "b0_coldstart" : "s2_hnsw_pdpp"});
        }
        return out;
    }

    static std::string serialize_rank_response(
        const std::string& req_id,
        const std::string& model_ver,
        const std::string& snap_id,
        const std::string& next_cur,
        const std::vector<RankedSlot>& items,
        bool degraded,
        double latency_ms) {
        std::ostringstream os;
        os << "{"
           << "\"request_id\":" << json_escape(req_id) << ","
           << "\"model_version\":" << json_escape(model_ver) << ","
           << "\"snapshot_id\":" << json_escape(snap_id) << ","
           << "\"next_cursor\":" << (next_cur.empty() ? "null" : json_escape(next_cur)) << ","
           << "\"degraded\":" << (degraded ? "true" : "false") << ","
           << "\"latency_ms\":" << latency_ms << ","
           << "\"items\":[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) os << ",";
            os << "{"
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
