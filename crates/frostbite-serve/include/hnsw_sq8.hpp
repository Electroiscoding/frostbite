#pragma once
// HNSW-SQ8 64-byte aligned INT8 index with EdgeVDB diversity-preserving neighbor trimming + O(1) TombstoneBitset.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "frostbite_core.hpp"

namespace frostbite {

class TombstoneBitset {
public:
    void mark_deleted(uint32_t idx) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        size_t word = idx >> 6;
        if (word >= words_.size()) words_.resize(word + 1, 0ULL);
        words_[word] |= (1ULL << (idx & 63));
    }

    bool is_deleted(uint32_t idx) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        size_t word = idx >> 6;
        if (word >= words_.size()) return false;
        return (words_[word] & (1ULL << (idx & 63))) != 0;
    }

    void clear_all() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        words_.clear();
    }

private:
    mutable std::shared_mutex mu_;
    std::vector<uint64_t> words_;
};

struct ItemRecord {
    uint32_t internal_id = 0;
    std::string post_id;
    std::string author_id;
    uint32_t cluster_id = 0;
    uint64_t simhash64_val = 0;
    std::string text_sha256;
    int64_t created_ts_ms = 0;
    float bridge_score = 0.5f;
    float rage_penalty = 0.0f;
    Vec64i8 vec{};
};

class HnswSq8Index {
public:
    explicit HnswSq8Index(uint64_t space_version_id = 1, size_t max_m = 16, size_t ef_construction = 64)
        : space_version_id_(space_version_id), max_m_(max_m), ef_construction_(ef_construction) {}

    uint64_t space_version_id() const { return space_version_id_; }
    void set_ef_search(size_t ef) { ef_search_.store(ef, std::memory_order_relaxed); }
    size_t ef_search() const { return ef_search_.load(std::memory_order_relaxed); }

    uint32_t upsert_item(ItemRecord rec) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto it = id_map_.find(rec.post_id);
        if (it != id_map_.end()) {
            uint32_t idx = it->second;
            rec.internal_id = idx;
            items_[idx] = std::move(rec);
            return idx;
        }
        uint32_t idx = static_cast<uint32_t>(items_.size());
        rec.internal_id = idx;
        items_.push_back(std::move(rec));
        neighbors_.emplace_back();
        id_map_[items_[idx].post_id] = idx;
        if (idx == 0) {
            entry_point_ = 0;
            return idx;
        }
        // Greedy search for ef_construction candidates
        auto cands = search_internal(items_[idx].vec, std::max(ef_construction_, max_m_), nullptr);
        std::vector<uint32_t> cand_ids;
        cand_ids.reserve(cands.size());
        for (auto& c : cands) {
            if (c.second != idx) cand_ids.push_back(c.second);
        }
        auto selected = select_neighbors_diversity(items_[idx].vec, cand_ids, max_m_);
        neighbors_[idx] = selected;
        for (uint32_t nb : selected) {
            neighbors_[nb].push_back(idx);
            if (neighbors_[nb].size() > max_m_) {
                neighbors_[nb] = select_neighbors_diversity(items_[nb].vec, neighbors_[nb], max_m_);
            }
        }
        return idx;
    }

    bool mark_deleted(const std::string& post_id) {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = id_map_.find(post_id);
        if (it == id_map_.end()) return false;
        tombstones_.mark_deleted(it->second);
        return true;
    }

    bool is_deleted_id(const std::string& post_id) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = id_map_.find(post_id);
        if (it == id_map_.end()) return false;
        return tombstones_.is_deleted(it->second);
    }

    size_t active_count() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        size_t cnt = 0;
        for (size_t i = 0; i < items_.size(); ++i) {
            if (!tombstones_.is_deleted(static_cast<uint32_t>(i))) ++cnt;
        }
        return cnt;
    }

    std::vector<ItemRecord> get_all_active() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        std::vector<ItemRecord> out;
        out.reserve(items_.size());
        for (size_t i = 0; i < items_.size(); ++i) {
            if (!tombstones_.is_deleted(static_cast<uint32_t>(i))) out.push_back(items_[i]);
        }
        return out;
    }

    std::vector<std::pair<int32_t, ItemRecord>> search(const Vec64i8& query, size_t top_k) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        if (items_.empty()) return {};
        size_t ef = std::max(top_k, ef_search_.load(std::memory_order_relaxed));
        auto cands = search_internal(query, ef, &tombstones_);
        std::vector<std::pair<int32_t, ItemRecord>> out;
        for (auto& p : cands) {
            out.emplace_back(p.first, items_[p.second]);
            if (out.size() >= top_k) break;
        }
        return out;
    }

    std::vector<uint32_t> neighbors_of(uint32_t idx) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        if (idx >= neighbors_.size()) return {};
        return neighbors_[idx];
    }

    const ItemRecord* find_by_post_id(const std::string& post_id, ItemRecord& out) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = id_map_.find(post_id);
        if (it == id_map_.end() || tombstones_.is_deleted(it->second)) return nullptr;
        out = items_[it->second];
        return &out;
    }

private:
    uint64_t space_version_id_;
    size_t max_m_;
    size_t ef_construction_;
    std::atomic<size_t> ef_search_{64};
    mutable std::shared_mutex mu_;
    std::vector<ItemRecord> items_;
    std::vector<std::vector<uint32_t>> neighbors_;
    std::unordered_map<std::string, uint32_t> id_map_;
    TombstoneBitset tombstones_;
    uint32_t entry_point_ = 0;

    // EdgeVDB diversity-preserving neighbor selection (heuristic angular pruning).
    std::vector<uint32_t> select_neighbors_diversity(const Vec64i8& base, const std::vector<uint32_t>& cands, size_t m) const {
        std::vector<std::pair<int32_t, uint32_t>> scored;
        scored.reserve(cands.size());
        for (uint32_t id : cands) {
            scored.emplace_back(l2_sq_i8(base, items_[id].vec), id);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<uint32_t> chosen;
        std::vector<uint32_t> pruned;
        chosen.reserve(m);
        for (auto& [dist_qe, e] : scored) {
            if (chosen.size() >= m) break;
            bool diverse = true;
            for (uint32_t c : chosen) {
                if (l2_sq_i8(items_[e].vec, items_[c].vec) < dist_qe) {
                    diverse = false;
                    break;
                }
            }
            if (diverse) chosen.push_back(e);
            else pruned.push_back(e);
        }
        for (uint32_t e : pruned) {
            if (chosen.size() >= m) break;
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
        }
        return chosen;
    }

    std::vector<std::pair<int32_t, uint32_t>> search_internal(const Vec64i8& q, size_t ef, const TombstoneBitset* tombs) const {
        std::vector<bool> visited(items_.size(), false);
        using Pair = std::pair<int32_t, uint32_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        std::priority_queue<Pair> results;

        int32_t d0 = l2_sq_i8(q, items_[entry_point_].vec);
        visited[entry_point_] = true;
        candidates.emplace(d0, entry_point_);
        if (!tombs || !tombs->is_deleted(entry_point_)) results.emplace(d0, entry_point_);

        while (!candidates.empty()) {
            auto [d_cur, cur] = candidates.top();
            candidates.pop();
            if (results.size() >= ef && d_cur > results.top().first) break;
            for (uint32_t nb : neighbors_[cur]) {
                if (visited[nb]) continue;
                visited[nb] = true;
                int32_t d_nb = l2_sq_i8(q, items_[nb].vec);
                if (results.size() < ef || d_nb < results.top().first) {
                    candidates.emplace(d_nb, nb);
                    if (!tombs || !tombs->is_deleted(nb)) {
                        results.emplace(d_nb, nb);
                        if (results.size() > ef) results.pop();
                    }
                }
            }
        }
        std::vector<Pair> out;
        out.reserve(results.size());
        while (!results.empty()) { out.push_back(results.top()); results.pop(); }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

} // namespace frostbite
