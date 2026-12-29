#pragma once
// XFetch probabilistic early expiration + Singleflight coalescing + Pagination Snapshot LRU + Priority Ring Buffer.
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace frostbite {

inline double monotonic_now_sec() noexcept {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

inline int64_t monotonic_now_ms() noexcept {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
}

template <typename V>
class XFetchCache {
public:
    explicit XFetchCache(size_t max_entries = 4096, double beta = 1.0)
        : max_entries_(max_entries), beta_(beta) {}

    bool get(const std::string& key, V& out, bool& should_refresh_early) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        double now = monotonic_now_sec();
        auto& entry = it->second;
        if (now >= entry.expiry_sec) {
            map_.erase(it);
            return false;
        }
        // XFetch probabilistic early expiration: now - delta * beta * ln(U) >= expiry
        thread_local std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
        std::uniform_real_distribution<double> dist(1e-9, 1.0);
        double u = dist(rng);
        should_refresh_early = (now - entry.compute_delta_sec * beta_ * std::log(u)) >= entry.expiry_sec;
        out = entry.value;
        return true;
    }

    void put(const std::string& key, V val, double ttl_sec, double compute_delta_sec) {
        std::lock_guard<std::mutex> lk(mu_);
        if (map_.size() >= max_entries_ && map_.find(key) == map_.end()) {
            map_.erase(map_.begin());
        }
        double now = monotonic_now_sec();
        map_[key] = Entry{std::move(val), now + ttl_sec, std::max(0.0001, compute_delta_sec)};
    }

    void invalidate_all() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
    }

private:
    struct Entry {
        V value;
        double expiry_sec;
        double compute_delta_sec;
    };
    size_t max_entries_;
    double beta_;
    std::mutex mu_;
    std::unordered_map<std::string, Entry> map_;
};

// Singleflight coalescing with bounded leader error fan-out
template <typename V>
class Singleflight {
public:
    struct Result {
        bool ok = false;
        V value{};
        std::string error;
    };

    Result execute(const std::string& key, const std::function<Result()>& fn) {
        std::shared_ptr<Call> call;
        bool is_leader = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = inflight_.find(key);
            if (it != inflight_.end()) {
                call = it->second;
            } else {
                call = std::make_shared<Call>();
                inflight_[key] = call;
                is_leader = true;
            }
        }
        if (is_leader) {
            Result res;
            try {
                res = fn();
            } catch (const std::exception& e) {
                res.ok = false;
                res.error = e.what();
            } catch (...) {
                res.ok = false;
                res.error = "unknown leader error";
            }
            {
                std::lock_guard<std::mutex> clk(call->mu);
                call->res = res;
                call->done = true;
            }
            call->cv.notify_all();
            {
                std::lock_guard<std::mutex> lk(mu_);
                inflight_.erase(key);
            }
            return res;
        }
        std::unique_lock<std::mutex> clk(call->mu);
        call->cv.wait_for(clk, std::chrono::milliseconds(25), [&] { return call->done; });
        if (!call->done) {
            return Result{false, V{}, "singleflight follower timeout"};
        }
        return call->res;
    }

private:
    struct Call {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        Result res;
    };
    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Call>> inflight_;
};

struct RankedSlot {
    std::string post_id;
    std::string author_id;
    uint32_t cluster_id = 0;
    double score = 0.0;
    std::string slot_type = "exploit"; // exploit | novelty | bridge
    double propensity = 1.0;
    std::string reason_code = "s2_rank";
};

class PaginationSnapshotLRU {
public:
    explicit PaginationSnapshotLRU(size_t max_snapshots = 1024, double ttl_sec = 180.0)
        : max_snapshots_(max_snapshots), ttl_sec_(ttl_sec) {}

    void put(const std::string& snapshot_id, std::vector<RankedSlot> top100) {
        std::lock_guard<std::mutex> lk(mu_);
        if (top100.size() > 100) top100.resize(100);
        auto it = map_.find(snapshot_id);
        if (it != map_.end()) {
            lru_.erase(it->second.lru_it);
            map_.erase(it);
        } else if (map_.size() >= max_snapshots_) {
            std::string oldest = lru_.back();
            lru_.pop_back();
            map_.erase(oldest);
        }
        lru_.push_front(snapshot_id);
        map_[snapshot_id] = Entry{std::move(top100), monotonic_now_sec() + ttl_sec_, lru_.begin()};
    }

    bool get_slice(
        const std::string& snapshot_id,
        size_t offset,
        size_t limit,
        const std::function<bool(const std::string&)>& is_tombstoned,
        std::vector<RankedSlot>& out,
        bool& has_more) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(snapshot_id);
        if (it == map_.end()) return false;
        if (monotonic_now_sec() >= it->second.expiry_sec) {
            lru_.erase(it->second.lru_it);
            map_.erase(it);
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        out.clear();
        size_t live_seen = 0;
        for (const auto& s : it->second.items) {
            if (is_tombstoned(s.post_id)) continue;
            if (live_seen >= offset && out.size() < limit) {
                out.push_back(s);
            }
            ++live_seen;
        }
        has_more = (offset + out.size()) < live_seen;
        return true;
    }

private:
    struct Entry {
        std::vector<RankedSlot> items;
        double expiry_sec;
        std::list<std::string>::iterator lru_it;
    };
    size_t max_snapshots_;
    double ttl_sec_;
    std::mutex mu_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, Entry> map_;
};

struct TelemetryEvent {
    std::string event_id;
    std::string user_id;
    std::string post_id;
    std::string author_id;
    std::string event_type;
    int64_t dwell_ms = 0;
    int32_t position = 0;
    double propensity = 1.0;
    int64_t client_ts_ms = 0;
    int64_t server_ts_ms = 0;
    int64_t watch_ms = 0;
    int64_t duration_ms = 0;
    int32_t replay_count = 0;
    int32_t audio_muted = 0;
};

class PriorityRingBuffer {
public:
    explicit PriorityRingBuffer(size_t capacity = 65536) : capacity_(capacity) {}

    static bool is_high_priority(const std::string& t) {
        return t == "save" || t == "reply" || t == "share" || t == "hide" || t == "report";
    }

    bool push(TelemetryEvent ev) {
        std::lock_guard<std::mutex> lk(mu_);
        if (buf_.size() < capacity_) {
            buf_.push_back(std::move(ev));
            return true;
        }
        if (!is_high_priority(ev.event_type)) {
            ++dropped_low_;
            return false;
        }
        // Shed oldest low-priority event to preserve 100% high-priority events
        for (auto it = buf_.begin(); it != buf_.end(); ++it) {
            if (!is_high_priority(it->event_type)) {
                buf_.erase(it);
                ++dropped_low_;
                buf_.push_back(std::move(ev));
                return true;
            }
        }
        ++dropped_high_;
        return false;
    }

    std::vector<TelemetryEvent> drain(size_t max_n) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<TelemetryEvent> out;
        size_t n = std::min(max_n, buf_.size());
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(std::move(buf_.front()));
            buf_.pop_front();
        }
        return out;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return buf_.size();
    }

    double fill_pct() const {
        std::lock_guard<std::mutex> lk(mu_);
        return capacity_ ? (100.0 * static_cast<double>(buf_.size()) / static_cast<double>(capacity_)) : 0.0;
    }

    uint64_t dropped_low() const { return dropped_low_.load(); }
    uint64_t dropped_high() const { return dropped_high_.load(); }

    void erase_user(const std::string& user_id) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = buf_.begin(); it != buf_.end();) {
            if (it->user_id == user_id) it = buf_.erase(it);
            else ++it;
        }
    }

private:
    size_t capacity_;
    mutable std::mutex mu_;
    std::deque<TelemetryEvent> buf_;
    std::atomic<uint64_t> dropped_low_{0};
    std::atomic<uint64_t> dropped_high_{0};
};

} // namespace frostbite
