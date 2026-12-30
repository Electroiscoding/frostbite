#pragma once
// SQLite WAL wrapper via dlopen (no libsqlite3-dev header required) + ENOSPC 64 MiB floor + RTBF purge.
#include <dlfcn.h>
#include <sys/statvfs.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "cache_ring.hpp"

namespace frostbite {

constexpr uint64_t kMinFreeDiskBytes = 67108864ULL; // 64 MiB

struct sqlite3;
struct sqlite3_stmt;

class SqliteWalStore {
public:
    SqliteWalStore() = default;
    ~SqliteWalStore() { close(); }

    bool open(const std::string& db_path, std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!load_symbols(err)) return false;
        db_path_ = db_path;
        if (fn_open_v2_(db_path.c_str(), &db_, 6 /* READWRITE | CREATE */, nullptr) != 0) {
            err = db_ ? fn_errmsg_(db_) : "sqlite3_open_v2 failed";
            return false;
        }
        const char* pragmas[] = {
            "PRAGMA page_size = 4096;",
            "PRAGMA journal_mode = WAL;",
            "PRAGMA synchronous = NORMAL;",
            "PRAGMA wal_autocheckpoint = 256;",
            "PRAGMA busy_timeout = 5000;",
            "PRAGMA mmap_size = 33554432;",
            "PRAGMA cache_size = -8000;",
            "PRAGMA foreign_keys = ON;"
        };
        for (const char* p : pragmas) {
            if (!exec_unlocked(p, err)) return false;
        }
        const char* schema =
            "CREATE TABLE IF NOT EXISTS events ("
            "event_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, post_id TEXT NOT NULL,"
            "author_id TEXT NOT NULL, event_type TEXT NOT NULL, dwell_ms INTEGER DEFAULT 0,"
            "position INTEGER DEFAULT 0, propensity REAL DEFAULT 1.0,"
            "client_ts_ms INTEGER NOT NULL, server_ts_ms INTEGER NOT NULL,"
            "watch_ms INTEGER DEFAULT 0, duration_ms INTEGER DEFAULT 0,"
            "replay_count INTEGER DEFAULT 0, audio_muted INTEGER DEFAULT 0);"
            "CREATE TABLE IF NOT EXISTS users_memory ("
            "user_id TEXT PRIMARY KEY, u_slow BLOB NOT NULL, u_fast BLOB NOT NULL,"
            "e_pivot REAL NOT NULL DEFAULT 0.0, last_ts_ms INTEGER NOT NULL DEFAULT 0);"
            "CREATE TABLE IF NOT EXISTS item_tombstones ("
            "post_id TEXT PRIMARY KEY, deleted_ts INTEGER NOT NULL);"
            "CREATE TABLE IF NOT EXISTS items ("
            "post_id TEXT PRIMARY KEY, author_id TEXT NOT NULL, cluster_id INTEGER DEFAULT 0,"
            "simhash64 INTEGER DEFAULT 0, space_version_id INTEGER NOT NULL DEFAULT 1,"
            "vec_int8 BLOB, created_ts INTEGER NOT NULL, bridge_score REAL DEFAULT 0.5,"
            "rage_penalty REAL DEFAULT 0.0, text_sha256 TEXT DEFAULT '',"
            "media_url TEXT DEFAULT '', media_type TEXT DEFAULT '');";
        if (!exec_unlocked(schema, err)) return false;
        const char* alters[] = {
            "ALTER TABLE items ADD COLUMN media_url TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN media_type TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN raw_text TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN base_vec_int8 BLOB;",
            "ALTER TABLE items ADD COLUMN topic_bucket INTEGER DEFAULT -1;",
            "ALTER TABLE items ADD COLUMN subtopic_slug TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN canonical_tags TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN topic_conf REAL DEFAULT 0.0;",
            "ALTER TABLE items ADD COLUMN topic_source TEXT DEFAULT '';",
            "ALTER TABLE items ADD COLUMN topic_ts_ms INTEGER DEFAULT 0;",
            "ALTER TABLE items ADD COLUMN topic_vec_fused INTEGER DEFAULT 0;",
            "ALTER TABLE items ADD COLUMN media_thumb_urls TEXT DEFAULT '[]';"
        };
        std::string ig;
        for (const char* a : alters) exec_unlocked(a, ig);

        const char* aux_tables =
            "CREATE TABLE IF NOT EXISTS seen_posts ("
            "user_id TEXT NOT NULL, post_id TEXT NOT NULL, seen_ts_ms INTEGER NOT NULL,"
            "PRIMARY KEY (user_id, post_id));"
            "CREATE INDEX IF NOT EXISTS idx_seen_posts_ts ON seen_posts(seen_ts_ms);"
            "CREATE TABLE IF NOT EXISTS topic_state ("
            "id INTEGER PRIMARY KEY CHECK (id=1), stage TEXT NOT NULL DEFAULT 'GROQ_ACTIVE',"
            "api_retired INTEGER NOT NULL DEFAULT 0, pool_rows INTEGER NOT NULL DEFAULT 0,"
            "fail_days INTEGER NOT NULL DEFAULT 0, last_fail_day TEXT DEFAULT '',"
            "last_ok_ts_ms INTEGER NOT NULL DEFAULT 0, psi REAL NOT NULL DEFAULT 0.0,"
            "local_macro_f1 REAL NOT NULL DEFAULT 0.0, disambig_acc REAL NOT NULL DEFAULT 0.0,"
            "canary_checks INTEGER NOT NULL DEFAULT 0, canary_agreements INTEGER NOT NULL DEFAULT 0,"
            "shadow_checks INTEGER NOT NULL DEFAULT 0, reopen_count_90d INTEGER NOT NULL DEFAULT 0,"
            "last_reopen_ts_ms INTEGER NOT NULL DEFAULT 0, updated_ts_ms INTEGER NOT NULL DEFAULT 0);"
            "INSERT OR IGNORE INTO topic_state(id, stage, api_retired) VALUES(1, 'GROQ_ACTIVE', 0);"
            "CREATE TABLE IF NOT EXISTS topic_distill_pool ("
            "text_sha256 TEXT PRIMARY KEY, raw_text TEXT NOT NULL, topic_bucket INTEGER NOT NULL,"
            "subtopic_slug TEXT DEFAULT '', canonical_tags TEXT DEFAULT '',"
            "teacher_conf REAL NOT NULL, source TEXT NOT NULL, created_ts_ms INTEGER NOT NULL);"
            "CREATE TABLE IF NOT EXISTS groq_usage_ledger ("
            "day_utc TEXT NOT NULL, purpose TEXT NOT NULL, calls INTEGER NOT NULL DEFAULT 0,"
            "errors INTEGER NOT NULL DEFAULT 0, consecutive_errors INTEGER NOT NULL DEFAULT 0,"
            "cooldown_until_ms INTEGER NOT NULL DEFAULT 0, active_model TEXT DEFAULT '',"
            "PRIMARY KEY (day_utc, purpose));";
        if (!exec_unlocked(aux_tables, err)) return false;
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (db_ && fn_close_) {
            fn_close_(db_);
            db_ = nullptr;
        }
    }

    uint64_t free_disk_bytes() const {
        if (db_path_.empty()) return 1ULL << 30;
        struct statvfs st{};
        std::string dir = db_path_;
        auto pos = dir.find_last_of('/');
        dir = (pos == std::string::npos) ? "." : dir.substr(0, pos);
        if (dir.empty()) dir = "/";
        if (statvfs(dir.c_str(), &st) != 0) return 1ULL << 30;
        return static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
    }

    bool flush_events(const std::vector<TelemetryEvent>& batch, bool& enospc_triggered, std::string& err) {
        enospc_triggered = false;
        if (batch.empty()) return true;
        if (free_disk_bytes() < kMinFreeDiskBytes) {
            enospc_triggered = true;
            err = "disk free < 64 MiB";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        if (!exec_unlocked("BEGIN IMMEDIATE;", err)) return false;
        sqlite3_stmt* stmt = nullptr;
        const char* sql =
            "INSERT OR IGNORE INTO events "
            "(event_id, user_id, post_id, author_id, event_type, dwell_ms, position, propensity,"
            " client_ts_ms, server_ts_ms, watch_ms, duration_ms, replay_count, audio_muted) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?);";
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) {
            err = fn_errmsg_(db_);
            exec_unlocked("ROLLBACK;", err);
            return false;
        }
        for (const auto& ev : batch) {
            fn_reset_(stmt);
            fn_bind_text_(stmt, 1, ev.event_id.c_str(), static_cast<int>(ev.event_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_text_(stmt, 2, ev.user_id.c_str(), static_cast<int>(ev.user_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_text_(stmt, 3, ev.post_id.c_str(), static_cast<int>(ev.post_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_text_(stmt, 4, ev.author_id.c_str(), static_cast<int>(ev.author_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_text_(stmt, 5, ev.event_type.c_str(), static_cast<int>(ev.event_type.size()), reinterpret_cast<void*>(-1));
            fn_bind_int64_(stmt, 6, ev.dwell_ms);
            fn_bind_int_(stmt, 7, ev.position);
            fn_bind_double_(stmt, 8, ev.propensity);
            fn_bind_int64_(stmt, 9, ev.client_ts_ms);
            fn_bind_int64_(stmt, 10, ev.server_ts_ms);
            fn_bind_int64_(stmt, 11, ev.watch_ms);
            fn_bind_int64_(stmt, 12, ev.duration_ms);
            fn_bind_int_(stmt, 13, ev.replay_count);
            fn_bind_int_(stmt, 14, ev.audio_muted);
            fn_step_(stmt);
        }
        fn_finalize_(stmt);
        return exec_unlocked("COMMIT;", err);
    }

    struct ExistingItemMeta {
        bool exists = false;
        uint32_t cluster_id = 0;
        uint64_t simhash64_val = 0;
        int64_t created_ts_ms = 0;
        std::string text_sha256;
        std::string raw_text;
        std::string media_url;
        std::string media_type;
        std::string media_thumb_urls = "[]";
        int topic_bucket = -1;
        std::string subtopic_slug;
        std::string canonical_tags;
        double topic_conf = 0.0;
        std::string topic_source;
        int64_t topic_ts_ms = 0;
        int topic_vec_fused = 0;
        bool has_base_vec = false;
        int8_t base_vec[64]{};
        bool has_vec = false;
        int8_t vec[64]{};
    };

    ExistingItemMeta get_item_meta(const std::string& post_id) {
        std::lock_guard<std::mutex> lk(mu_);
        ExistingItemMeta m;
        if (!db_ || !fn_column_text_) return m;
        const char* sql =
            "SELECT cluster_id, simhash64, created_ts, text_sha256, COALESCE(raw_text,''), "
            "COALESCE(media_url,''), COALESCE(media_type,''), COALESCE(topic_bucket,-1), "
            "COALESCE(subtopic_slug,''), COALESCE(canonical_tags,''), COALESCE(topic_conf,0.0), "
            "COALESCE(topic_source,''), COALESCE(topic_ts_ms,0), COALESCE(topic_vec_fused,0), "
            "COALESCE(media_thumb_urls,'[]'), base_vec_int8, vec_int8 "
            "FROM items WHERE post_id = ? LIMIT 1;";
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return m;
        fn_bind_text_(stmt, 1, post_id.c_str(), static_cast<int>(post_id.size()), reinterpret_cast<void*>(-1));
        if (fn_step_(stmt) == 100) {
            m.exists = true;
            m.cluster_id = static_cast<uint32_t>(fn_column_int_(stmt, 0));
            m.simhash64_val = static_cast<uint64_t>(fn_column_int64_(stmt, 1));
            m.created_ts_ms = fn_column_int64_(stmt, 2);
            auto col_str = [&](int c) -> std::string {
                const unsigned char* p = fn_column_text_(stmt, c);
                return p ? reinterpret_cast<const char*>(p) : "";
            };
            m.text_sha256 = col_str(3);
            m.raw_text = col_str(4);
            m.media_url = col_str(5);
            m.media_type = col_str(6);
            m.topic_bucket = fn_column_int_(stmt, 7);
            m.subtopic_slug = col_str(8);
            m.canonical_tags = col_str(9);
            m.topic_conf = fn_column_double_(stmt, 10);
            m.topic_source = col_str(11);
            m.topic_ts_ms = fn_column_int64_(stmt, 12);
            m.topic_vec_fused = fn_column_int_(stmt, 13);
            m.media_thumb_urls = col_str(14);
            if (m.media_thumb_urls.empty()) m.media_thumb_urls = "[]";
            const void* b = fn_column_blob_(stmt, 15);
            int blen = fn_column_bytes_(stmt, 15);
            if (b && blen == 64) {
                std::memcpy(m.base_vec, b, 64);
                m.has_base_vec = true;
            }
            const void* vb = fn_column_blob_(stmt, 16);
            int vlen = fn_column_bytes_(stmt, 16);
            if (vb && vlen == 64) {
                std::memcpy(m.vec, vb, 64);
                m.has_vec = true;
            }
        }
        fn_finalize_(stmt);
        return m;
    }

    bool upsert_item_row(
        const std::string& post_id,
        const std::string& author_id,
        uint32_t cluster_id,
        uint64_t simhash64_val,
        uint64_t space_version_id,
        const int8_t* vec64,
        const int8_t* base_vec64,
        int64_t created_ts_ms,
        float bridge_score,
        float rage_penalty,
        const std::string& text_sha256,
        const std::string& raw_text,
        const std::string& media_url = "",
        const std::string& media_type = "",
        int topic_bucket = -1,
        const std::string& subtopic_slug = "",
        const std::string& canonical_tags = "",
        double topic_conf = 0.0,
        const std::string& topic_source = "",
        int64_t topic_ts_ms = 0,
        int topic_vec_fused = 0,
        const std::string& media_thumb_urls = "[]") {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        sqlite3_stmt* stmt = nullptr;
        const char* sql =
            "INSERT INTO items "
            "(post_id, author_id, cluster_id, simhash64, space_version_id, vec_int8, base_vec_int8, "
            " created_ts, bridge_score, rage_penalty, text_sha256, raw_text, media_url, media_type, "
            " topic_bucket, subtopic_slug, canonical_tags, topic_conf, topic_source, topic_ts_ms, topic_vec_fused, media_thumb_urls) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(post_id) DO UPDATE SET "
            " author_id=excluded.author_id, cluster_id=excluded.cluster_id, simhash64=excluded.simhash64, "
            " space_version_id=excluded.space_version_id, vec_int8=excluded.vec_int8, base_vec_int8=excluded.base_vec_int8, "
            " created_ts=excluded.created_ts, bridge_score=excluded.bridge_score, rage_penalty=excluded.rage_penalty, "
            " text_sha256=excluded.text_sha256, raw_text=excluded.raw_text, media_url=excluded.media_url, media_type=excluded.media_type, "
            " topic_bucket=excluded.topic_bucket, subtopic_slug=excluded.subtopic_slug, canonical_tags=excluded.canonical_tags, "
            " topic_conf=excluded.topic_conf, topic_source=excluded.topic_source, topic_ts_ms=excluded.topic_ts_ms, "
            " topic_vec_fused=excluded.topic_vec_fused, media_thumb_urls=excluded.media_thumb_urls;";
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return false;
        fn_bind_text_(stmt, 1, post_id.c_str(), static_cast<int>(post_id.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 2, author_id.c_str(), static_cast<int>(author_id.size()), reinterpret_cast<void*>(-1));
        fn_bind_int_(stmt, 3, static_cast<int>(cluster_id));
        fn_bind_int64_(stmt, 4, static_cast<int64_t>(simhash64_val));
        fn_bind_int64_(stmt, 5, static_cast<int64_t>(space_version_id));
        fn_bind_blob_(stmt, 6, vec64, 64, reinterpret_cast<void*>(-1));
        fn_bind_blob_(stmt, 7, base_vec64 ? base_vec64 : vec64, 64, reinterpret_cast<void*>(-1));
        fn_bind_int64_(stmt, 8, created_ts_ms);
        fn_bind_double_(stmt, 9, bridge_score);
        fn_bind_double_(stmt, 10, rage_penalty);
        fn_bind_text_(stmt, 11, text_sha256.c_str(), static_cast<int>(text_sha256.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 12, raw_text.c_str(), static_cast<int>(raw_text.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 13, media_url.c_str(), static_cast<int>(media_url.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 14, media_type.c_str(), static_cast<int>(media_type.size()), reinterpret_cast<void*>(-1));
        fn_bind_int_(stmt, 15, topic_bucket);
        fn_bind_text_(stmt, 16, subtopic_slug.c_str(), static_cast<int>(subtopic_slug.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 17, canonical_tags.c_str(), static_cast<int>(canonical_tags.size()), reinterpret_cast<void*>(-1));
        fn_bind_double_(stmt, 18, topic_conf);
        fn_bind_text_(stmt, 19, topic_source.c_str(), static_cast<int>(topic_source.size()), reinterpret_cast<void*>(-1));
        fn_bind_int64_(stmt, 20, topic_ts_ms);
        fn_bind_int_(stmt, 21, topic_vec_fused);
        const std::string& eff_thumbs = media_thumb_urls.empty() ? std::string("[]") : media_thumb_urls;
        fn_bind_text_(stmt, 22, eff_thumbs.c_str(), static_cast<int>(eff_thumbs.size()), reinterpret_cast<void*>(-1));
        fn_step_(stmt);
        fn_finalize_(stmt);
        return true;
    }

    bool update_item_topic_row(
        const std::string& post_id,
        int topic_bucket,
        const std::string& subtopic_slug,
        const std::string& canonical_tags,
        double topic_conf,
        const std::string& topic_source,
        int64_t topic_ts_ms,
        const int8_t* fused_vec64,
        float rage_penalty,
        float bridge_score) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        const char* sql =
            "UPDATE items SET cluster_id=?, vec_int8=?, topic_bucket=?, subtopic_slug=?, "
            "canonical_tags=?, topic_conf=?, topic_source=?, topic_ts_ms=?, topic_vec_fused=1, "
            "rage_penalty=?, bridge_score=? WHERE post_id=?;";
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return false;
        fn_bind_int_(stmt, 1, topic_bucket);
        fn_bind_blob_(stmt, 2, fused_vec64, 64, reinterpret_cast<void*>(-1));
        fn_bind_int_(stmt, 3, topic_bucket);
        fn_bind_text_(stmt, 4, subtopic_slug.c_str(), static_cast<int>(subtopic_slug.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 5, canonical_tags.c_str(), static_cast<int>(canonical_tags.size()), reinterpret_cast<void*>(-1));
        fn_bind_double_(stmt, 6, topic_conf);
        fn_bind_text_(stmt, 7, topic_source.c_str(), static_cast<int>(topic_source.size()), reinterpret_cast<void*>(-1));
        fn_bind_int64_(stmt, 8, topic_ts_ms);
        fn_bind_double_(stmt, 9, rage_penalty);
        fn_bind_double_(stmt, 10, bridge_score);
        fn_bind_text_(stmt, 11, post_id.c_str(), static_cast<int>(post_id.size()), reinterpret_cast<void*>(-1));
        fn_step_(stmt);
        fn_finalize_(stmt);
        return true;
    }

    struct SeenPostRow {
        std::string user_id;
        std::string post_id;
        int64_t seen_ts_ms = 0;
    };

    bool flush_seen_posts(const std::vector<SeenPostRow>& rows, int64_t min_keep_ts_ms, std::string& err) {
        if (rows.empty()) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        if (!exec_unlocked("BEGIN IMMEDIATE;", err)) return false;
        const char* sql = "INSERT OR REPLACE INTO seen_posts(user_id, post_id, seen_ts_ms) VALUES(?,?,?);";
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) {
            err = fn_errmsg_(db_);
            exec_unlocked("ROLLBACK;", err);
            return false;
        }
        for (const auto& r : rows) {
            fn_reset_(stmt);
            fn_bind_text_(stmt, 1, r.user_id.c_str(), static_cast<int>(r.user_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_text_(stmt, 2, r.post_id.c_str(), static_cast<int>(r.post_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_int64_(stmt, 3, r.seen_ts_ms);
            fn_step_(stmt);
        }
        fn_finalize_(stmt);
        sqlite3_stmt* prune_stmt = nullptr;
        if (fn_prepare_v2_(db_, "DELETE FROM seen_posts WHERE seen_ts_ms < ?;", -1, &prune_stmt, nullptr) == 0) {
            fn_bind_int64_(prune_stmt, 1, min_keep_ts_ms);
            fn_step_(prune_stmt);
            fn_finalize_(prune_stmt);
        }
        exec_unlocked("DELETE FROM seen_posts WHERE rowid IN (SELECT rowid FROM seen_posts ORDER BY seen_ts_ms DESC LIMIT -1 OFFSET 20000);", err);
        return exec_unlocked("COMMIT;", err);
    }

    std::vector<SeenPostRow> load_recent_seen_posts(int64_t min_ts_ms) {
        std::vector<SeenPostRow> out;
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_ || !fn_column_text_) return out;
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, "SELECT user_id, post_id, seen_ts_ms FROM seen_posts WHERE seen_ts_ms >= ? ORDER BY seen_ts_ms ASC LIMIT 20000;", -1, &stmt, nullptr) != 0) return out;
        fn_bind_int64_(stmt, 1, min_ts_ms);
        while (fn_step_(stmt) == 100) {
            SeenPostRow r;
            const unsigned char* p0 = fn_column_text_(stmt, 0);
            const unsigned char* p1 = fn_column_text_(stmt, 1);
            r.user_id = p0 ? reinterpret_cast<const char*>(p0) : "";
            r.post_id = p1 ? reinterpret_cast<const char*>(p1) : "";
            r.seen_ts_ms = fn_column_int64_(stmt, 2);
            if (!r.user_id.empty() && !r.post_id.empty()) out.push_back(std::move(r));
        }
        fn_finalize_(stmt);
        return out;
    }

    size_t count_classified_items() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return 0;
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, "SELECT COUNT(*) FROM items WHERE topic_bucket >= 0 AND post_id NOT IN (SELECT post_id FROM item_tombstones);", -1, &stmt, nullptr) != 0) return 0;
        size_t cnt = 0;
        if (fn_step_(stmt) == 100) cnt = static_cast<size_t>(fn_column_int64_(stmt, 0));
        fn_finalize_(stmt);
        return cnt;
    }

    struct PersistedItemRow {
        std::string post_id;
        std::string author_id;
        uint32_t cluster_id = 0;
        uint64_t simhash64_val = 0;
        int64_t created_ts_ms = 0;
        float bridge_score = 0.5f;
        float rage_penalty = 0.0f;
        std::string text_sha256;
        int8_t vec[64]{};
    };

    std::vector<PersistedItemRow> load_active_items() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<PersistedItemRow> out;
        if (!db_ || !fn_column_text_) return out;
        const char* sql =
            "SELECT post_id, author_id, cluster_id, simhash64, vec_int8, created_ts, bridge_score, rage_penalty, text_sha256 "
            "FROM items WHERE post_id NOT IN (SELECT post_id FROM item_tombstones);";
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return out;
        while (fn_step_(stmt) == 100 /* SQLITE_ROW */) {
            PersistedItemRow r;
            const unsigned char* p0 = fn_column_text_(stmt, 0);
            const unsigned char* p1 = fn_column_text_(stmt, 1);
            r.post_id = p0 ? reinterpret_cast<const char*>(p0) : "";
            r.author_id = p1 ? reinterpret_cast<const char*>(p1) : "anon";
            r.cluster_id = static_cast<uint32_t>(fn_column_int_(stmt, 2));
            r.simhash64_val = static_cast<uint64_t>(fn_column_int64_(stmt, 3));
            const void* blob = fn_column_blob_(stmt, 4);
            int blen = fn_column_bytes_(stmt, 4);
            if (blob && blen == 64) std::memcpy(r.vec, blob, 64);
            r.created_ts_ms = fn_column_int64_(stmt, 5);
            r.bridge_score = static_cast<float>(fn_column_double_(stmt, 6));
            r.rage_penalty = static_cast<float>(fn_column_double_(stmt, 7));
            const unsigned char* p8 = fn_column_text_(stmt, 8);
            r.text_sha256 = p8 ? reinterpret_cast<const char*>(p8) : "";
            if (!r.post_id.empty()) out.push_back(std::move(r));
        }
        fn_finalize_(stmt);
        return out;
    }

    bool purge_user_rtbf(const std::string& user_id, std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        if (!exec_unlocked("BEGIN IMMEDIATE;", err)) return false;
        const char* tables[] = {"events", "users_memory", "seen_posts"};
        for (const char* tbl : tables) {
            std::string sql = std::string("DELETE FROM ") + tbl + " WHERE user_id = ?;";
            sqlite3_stmt* stmt = nullptr;
            if (fn_prepare_v2_(db_, sql.c_str(), -1, &stmt, nullptr) == 0) {
                fn_bind_text_(stmt, 1, user_id.c_str(), static_cast<int>(user_id.size()), reinterpret_cast<void*>(-1));
                fn_step_(stmt);
                fn_finalize_(stmt);
            }
        }
        return exec_unlocked("COMMIT;", err);
    }

    bool upsert_users_memory(const std::vector<UserMemSnapshot>& rows, std::string& err) {
        if (rows.empty()) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) { err = "db not open"; return false; }
        if (!exec_unlocked("BEGIN IMMEDIATE;", err)) return false;
        const char* sql = "INSERT OR REPLACE INTO users_memory(user_id,u_slow,u_fast,e_pivot,last_ts_ms) VALUES(?,?,?,?,?);";
        sqlite3_stmt* stmt = nullptr;
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) {
            err = fn_errmsg_(db_); exec_unlocked("ROLLBACK;", err); return false;
        }
        bool ok = true;
        for (const auto& r : rows) {
            fn_reset_(stmt);
            fn_bind_text_(stmt, 1, r.user_id.c_str(), static_cast<int>(r.user_id.size()), reinterpret_cast<void*>(-1));
            fn_bind_blob_(stmt, 2, r.u_slow, static_cast<int>(sizeof(r.u_slow)), reinterpret_cast<void*>(-1));
            fn_bind_blob_(stmt, 3, r.u_fast, static_cast<int>(sizeof(r.u_fast)), reinterpret_cast<void*>(-1));
            fn_bind_double_(stmt, 4, static_cast<double>(r.e_pivot));
            fn_bind_int64_(stmt, 5, r.last_ts_ms);
            if (fn_step_(stmt) != 101) { err = fn_errmsg_(db_); ok = false; break; }
        }
        fn_finalize_(stmt);
        if (!ok) { std::string e2; exec_unlocked("ROLLBACK;", e2); return false; }
        return exec_unlocked("COMMIT;", err);
    }

    std::vector<UserMemSnapshot> load_users_memory() {
        std::vector<UserMemSnapshot> out;
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_ || !fn_column_text_ || !fn_column_blob_) return out;
        sqlite3_stmt* stmt = nullptr;
        const char* sql = "SELECT user_id, u_slow, u_fast, e_pivot, last_ts_ms FROM users_memory;";
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return out;
        while (fn_step_(stmt) == 100) {
            UserMemSnapshot r;
            const unsigned char* u = fn_column_text_(stmt, 0);
            if (u) r.user_id = reinterpret_cast<const char*>(u);
            const void* bs = fn_column_blob_(stmt, 1);
            int ns = fn_column_bytes_(stmt, 1);
            if (bs && ns == static_cast<int>(sizeof(r.u_slow))) std::memcpy(r.u_slow, bs, sizeof(r.u_slow));
            const void* bf = fn_column_blob_(stmt, 2);
            int nf = fn_column_bytes_(stmt, 2);
            if (bf && nf == static_cast<int>(sizeof(r.u_fast))) std::memcpy(r.u_fast, bf, sizeof(r.u_fast));
            r.e_pivot = static_cast<float>(fn_column_double_(stmt, 3));
            r.last_ts_ms = fn_column_int64_(stmt, 4);
            out.push_back(std::move(r));
        }
        fn_finalize_(stmt);
        return out;
    }

private:
    mutable std::mutex mu_;
    std::string db_path_;
    void* lib_ = nullptr;
    sqlite3* db_ = nullptr;

    int (*fn_open_v2_)(const char*, sqlite3**, int, const char*) = nullptr;
    int (*fn_close_)(sqlite3*) = nullptr;
    int (*fn_exec_)(sqlite3*, const char*, int (*)(void*, int, char**, char**), void*, char**) = nullptr;
    int (*fn_prepare_v2_)(sqlite3*, const char*, int, sqlite3_stmt**, const char**) = nullptr;
    int (*fn_step_)(sqlite3_stmt*) = nullptr;
    int (*fn_reset_)(sqlite3_stmt*) = nullptr;
    int (*fn_finalize_)(sqlite3_stmt*) = nullptr;
    int (*fn_bind_text_)(sqlite3_stmt*, int, const char*, int, void*) = nullptr;
    int (*fn_bind_blob_)(sqlite3_stmt*, int, const void*, int, void*) = nullptr;
    int (*fn_bind_int64_)(sqlite3_stmt*, int, int64_t) = nullptr;
    int (*fn_bind_int_)(sqlite3_stmt*, int, int) = nullptr;
    int (*fn_bind_double_)(sqlite3_stmt*, int, double) = nullptr;
    const unsigned char* (*fn_column_text_)(sqlite3_stmt*, int) = nullptr;
    const void* (*fn_column_blob_)(sqlite3_stmt*, int) = nullptr;
    int (*fn_column_bytes_)(sqlite3_stmt*, int) = nullptr;
    int (*fn_column_int_)(sqlite3_stmt*, int) = nullptr;
    int64_t (*fn_column_int64_)(sqlite3_stmt*, int) = nullptr;
    double (*fn_column_double_)(sqlite3_stmt*, int) = nullptr;
    const char* (*fn_errmsg_)(sqlite3*) = nullptr;

    bool load_symbols(std::string& err) {
        if (lib_) return true;
        lib_ = dlopen("libsqlite3.so.0", RTLD_LAZY);
        if (!lib_) lib_ = dlopen("libsqlite3.so", RTLD_LAZY);
        if (!lib_) { err = "cannot dlopen libsqlite3"; return false; }
        auto sym = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(lib_, name));
            return fn != nullptr;
        };
        if (!sym(fn_open_v2_, "sqlite3_open_v2") || !sym(fn_close_, "sqlite3_close") ||
            !sym(fn_exec_, "sqlite3_exec") || !sym(fn_prepare_v2_, "sqlite3_prepare_v2") ||
            !sym(fn_step_, "sqlite3_step") || !sym(fn_reset_, "sqlite3_reset") ||
            !sym(fn_finalize_, "sqlite3_finalize") || !sym(fn_bind_text_, "sqlite3_bind_text") ||
            !sym(fn_bind_blob_, "sqlite3_bind_blob") || !sym(fn_bind_int64_, "sqlite3_bind_int64") ||
            !sym(fn_bind_int_, "sqlite3_bind_int") || !sym(fn_bind_double_, "sqlite3_bind_double") ||
            !sym(fn_errmsg_, "sqlite3_errmsg")) {
            err = "missing sqlite3 symbols";
            return false;
        }
        sym(fn_column_text_, "sqlite3_column_text");
        sym(fn_column_blob_, "sqlite3_column_blob");
        sym(fn_column_bytes_, "sqlite3_column_bytes");
        sym(fn_column_int_, "sqlite3_column_int");
        sym(fn_column_int64_, "sqlite3_column_int64");
        sym(fn_column_double_, "sqlite3_column_double");
        return true;
    }

    bool exec_unlocked(const char* sql, std::string& err) {
        char* msg = nullptr;
        int rc = fn_exec_(db_, sql, nullptr, nullptr, &msg);
        if (rc != 0) {
            err = msg ? msg : "sqlite3_exec failed";
            return false;
        }
        return true;
    }
};

} // namespace frostbite
