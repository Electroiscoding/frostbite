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
        std::string ig;
        exec_unlocked("ALTER TABLE items ADD COLUMN media_url TEXT DEFAULT '';", ig);
        exec_unlocked("ALTER TABLE items ADD COLUMN media_type TEXT DEFAULT '';", ig);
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

    bool upsert_item_row(
        const std::string& post_id,
        const std::string& author_id,
        uint32_t cluster_id,
        uint64_t simhash64_val,
        uint64_t space_version_id,
        const int8_t* vec64,
        int64_t created_ts_ms,
        float bridge_score,
        float rage_penalty,
        const std::string& text_sha256,
        const std::string& media_url = "",
        const std::string& media_type = "") {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return true;
        sqlite3_stmt* stmt = nullptr;
        const char* sql =
            "INSERT OR REPLACE INTO items "
            "(post_id, author_id, cluster_id, simhash64, space_version_id, vec_int8, created_ts, bridge_score, rage_penalty, text_sha256, media_url, media_type) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?);";
        if (fn_prepare_v2_(db_, sql, -1, &stmt, nullptr) != 0) return false;
        fn_bind_text_(stmt, 1, post_id.c_str(), static_cast<int>(post_id.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 2, author_id.c_str(), static_cast<int>(author_id.size()), reinterpret_cast<void*>(-1));
        fn_bind_int_(stmt, 3, static_cast<int>(cluster_id));
        fn_bind_int64_(stmt, 4, static_cast<int64_t>(simhash64_val));
        fn_bind_int64_(stmt, 5, static_cast<int64_t>(space_version_id));
        fn_bind_blob_(stmt, 6, vec64, 64, reinterpret_cast<void*>(-1));
        fn_bind_int64_(stmt, 7, created_ts_ms);
        fn_bind_double_(stmt, 8, bridge_score);
        fn_bind_double_(stmt, 9, rage_penalty);
        fn_bind_text_(stmt, 10, text_sha256.c_str(), static_cast<int>(text_sha256.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 11, media_url.c_str(), static_cast<int>(media_url.size()), reinterpret_cast<void*>(-1));
        fn_bind_text_(stmt, 12, media_type.c_str(), static_cast<int>(media_type.size()), reinterpret_cast<void*>(-1));
        fn_step_(stmt);
        fn_finalize_(stmt);
        return true;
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
        const char* tables[] = {"events", "users_memory"};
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
    std::mutex mu_;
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
