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
            "post_id TEXT PRIMARY KEY, deleted_ts INTEGER NOT NULL);";
        return exec_unlocked(schema, err);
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
    int (*fn_bind_int64_)(sqlite3_stmt*, int, int64_t) = nullptr;
    int (*fn_bind_int_)(sqlite3_stmt*, int, int) = nullptr;
    int (*fn_bind_double_)(sqlite3_stmt*, int, double) = nullptr;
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
            !sym(fn_bind_int64_, "sqlite3_bind_int64") || !sym(fn_bind_int_, "sqlite3_bind_int") ||
            !sym(fn_bind_double_, "sqlite3_bind_double") || !sym(fn_errmsg_, "sqlite3_errmsg")) {
            err = "missing sqlite3 symbols";
            return false;
        }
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
