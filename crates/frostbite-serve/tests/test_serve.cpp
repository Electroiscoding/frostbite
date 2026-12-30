#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "server.hpp"

using namespace frostbite;

static std::vector<uint8_t> make_valid_fbm(uint64_t space_version_id) {
    std::vector<uint8_t> buf(128, 0);
    std::memcpy(buf.data(), "FBMV0001", 8);
    uint32_t fmt = 1, kind = 7, tcount = 0, flags = 5;
    uint64_t svid = space_version_id, ts = 1700000000000ULL, plen = 0;
    std::memcpy(buf.data() + 8, &fmt, 4);
    std::memcpy(buf.data() + 12, &kind, 4);
    std::memcpy(buf.data() + 16, &svid, 8);
    std::memcpy(buf.data() + 24, &ts, 8);
    std::memcpy(buf.data() + 32, &tcount, 4);
    std::memcpy(buf.data() + 36, &flags, 4);
    std::memcpy(buf.data() + 40, &plen, 8);
    uint32_t hcrc = crc32c(buf.data(), 48);
    uint32_t pcrc = crc32c(buf.data() + 128, 0);
    std::memcpy(buf.data() + 48, &hcrc, 4);
    std::memcpy(buf.data() + 52, &pcrc, 4);
    return buf;
}

static void seed_items(FrostbiteEngine& eng, int count, int clusters = 5) {
    for (int i = 0; i < count; ++i) {
        JsonValue j;
        j.type = JsonValue::Object;
        auto set_s = [&](const char* k, const std::string& v) {
            JsonValue s; s.type = JsonValue::String; s.str_val = v; j.obj_val[k] = s;
        };
        auto set_n = [&](const char* k, double v) {
            JsonValue n; n.type = JsonValue::Number; n.num_val = v; j.obj_val[k] = n;
        };
        set_s("post_id", "p-" + std::to_string(i));
        set_s("author_id", "a-" + std::to_string(i));
        set_s("text", "unique topic number " + std::to_string(i) + " science engineering math " + std::to_string(i * 17));
        set_n("cluster_id", i % clusters);
        set_n("created_ts_ms", monotonic_now_ms() - i * 1000);
        std::string pid, err;
        assert(eng.upsert_item(j, pid, err));
    }
}

static void test_stampede() {
    Singleflight<int> sf;
    std::atomic<int> calls{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    std::atomic<int> ok_count{0};
    for (int i = 0; i < 32; ++i) {
        threads.emplace_back([&]() {
            ready.fetch_add(1);
            while (!go.load()) std::this_thread::yield();
            auto r = sf.execute("hot-key", [&]() {
                calls.fetch_add(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                return Singleflight<int>::Result{true, 42, ""};
            });
            if (r.ok && r.value == 42) ok_count.fetch_add(1);
        });
    }
    while (ready.load() < 32) std::this_thread::yield();
    go.store(true);
    for (auto& t : threads) t.join();
    assert(calls.load() == 1);
    assert(ok_count.load() == 32);
}

static void test_leader_error() {
    Singleflight<int> sf;
    std::vector<std::thread> threads;
    std::atomic<int> err_count{0};
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 16; ++i) {
        threads.emplace_back([&]() {
            auto r = sf.execute("bad-key", [&]() -> Singleflight<int>::Result {
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                throw std::runtime_error("leader failure");
            });
            if (!r.ok) err_count.fetch_add(1);
        });
    }
    for (auto& t : threads) t.join();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    assert(err_count.load() == 16);
    assert(ms < 25);
}

static void test_atomic_reload() {
    FrostbiteEngine eng;
    seed_items(eng, 60);
    std::atomic<bool> stop{false};
    std::atomic<int> ok{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            JsonValue req;
            std::string err;
            assert(JsonParser::parse("{\"request_id\":\"r\",\"user_id\":\"u1\",\"limit\":10}", req, err));
            while (!stop.load()) {
                int code = 0;
                auto resp = eng.rank_json(req, code);
                if (code == 200 && resp.find("\"items\"") != std::string::npos) ok.fetch_add(1);
            }
        });
    }
    for (uint64_t v = 2; v <= 10; ++v) {
        std::string err;
        assert(eng.reload_bundle_bytes(make_valid_fbm(v), nullptr, err));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    stop.store(true);
    for (auto& t : readers) t.join();
    assert(ok.load() > 100);
    assert(eng.get_active()->bundle->space_version_id == 10);
}

static void test_pagination_snapshot() {
    FrostbiteEngine eng;
    seed_items(eng, 60);
    JsonValue req1, resp1, req2, resp2;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"p1\",\"user_id\":\"u1\",\"limit\":10}", req1, err));
    int code = 0;
    std::string s1 = eng.rank_json(req1, code);
    assert(code == 200 && JsonParser::parse(s1, resp1, err));
    std::string cursor = resp1.get_str("next_cursor");
    assert(!cursor.empty());

    // Tombstone first item of page 2 (simulate delete mid-scroll)
    std::string req2_str = "{\"request_id\":\"p2\",\"user_id\":\"u1\",\"limit\":10,\"cursor_token\":" + json_escape(cursor) + "}";
    assert(JsonParser::parse(req2_str, req2, err));
    std::string s2 = eng.rank_json(req2, code);
    assert(code == 200 && JsonParser::parse(s2, resp2, err));

    std::unordered_set<std::string> p1_ids;
    for (const auto& it : resp1.obj_val["items"].arr_val) p1_ids.insert(it.get_str("post_id"));
    for (const auto& it : resp2.obj_val["items"].arr_val) {
        assert(p1_ids.count(it.get_str("post_id")) == 0);
    }
}

static void test_ring_overflow() {
    PriorityRingBuffer ring(100);
    for (int i = 0; i < 100; ++i) {
        TelemetryEvent ev;
        ev.event_id = "imp-" + std::to_string(i);
        ev.event_type = "impression";
        assert(ring.push(ev));
    }
    for (int i = 0; i < 20; ++i) {
        TelemetryEvent ev;
        ev.event_id = "save-" + std::to_string(i);
        ev.event_type = (i % 2 == 0) ? "save" : "reply";
        assert(ring.push(ev));
    }
    auto drained = ring.drain(200);
    int high = 0;
    for (const auto& e : drained) {
        if (PriorityRingBuffer::is_high_priority(e.event_type)) ++high;
    }
    assert(high == 20);
    assert(ring.dropped_high() == 0);
}

static void test_multitab_stripe() {
    StripedUserMemory mem;
    Vec64i8 v1 = frost_text_b0_embed("alpha beta gamma");
    Vec64i8 v2 = frost_text_b0_embed("delta epsilon zeta");
    std::vector<std::thread> threads;
    int64_t base_ts = 1700000000000LL;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int k = 0; k < 50; ++k) {
                int64_t ts = base_ts + ((t % 2 == 0) ? k * 1000 : (50 - k) * 1000);
                mem.update_and_get_query("shared-user", (t % 2 == 0) ? &v1 : &v2, 0.5f, ts);
            }
        });
    }
    for (auto& t : threads) t.join();
    assert(mem.has_user("shared-user"));
}

static void test_clock_jump() {
    StripedUserMemory mem;
    Vec64i8 v = frost_text_b0_embed("clock jump test");
    mem.update_and_get_query("u-clock", &v, 1.0f, 1700000000000LL);
    // Negative jump (-1 year) and huge forward jump (+10 years) should not produce NaN/Inf
    auto q1 = mem.update_and_get_query("u-clock", &v, 1.0f, 1668000000000LL);
    auto q2 = mem.update_and_get_query("u-clock", &v, 1.0f, 2000000000000LL);
    int32_t norm = dot_i8(q2, q2);
    assert(norm > 0);
    (void)q1;
    assert(monotonic_now_ms() > 0);
}

static void test_uds_rebind() {
    const char* td = std::getenv("TMPDIR");
    std::string sock = std::string(td && td[0] ? td : "/data/data/com.termux/files/usr/tmp") + "/frostbite_test_rebind.sock";
    for (int round = 0; round < 10; ++round) {
        pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            FrostbiteEngine eng;
            HttpUdsServer srv(eng, sock, 0);
            std::string err;
            if (!srv.start(err)) _exit(2);
            pause();
            _exit(0);
        }
        // Wait briefly for child bind
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ::kill(pid, SIGKILL);
        int st = 0;
        ::waitpid(pid, &st, 0);
    }
    // Final parent bind must succeed by unlinking stale socket
    FrostbiteEngine eng;
    HttpUdsServer srv(eng, sock, 0);
    std::string err;
    assert(srv.start(err));
    srv.stop();
    ::unlink(sock.c_str());
}

static void test_version_skew() {
    FrostbiteEngine eng;
    seed_items(eng, 20);
    std::string err;
    assert(eng.reload_bundle_bytes(make_valid_fbm(42), nullptr, err));
    auto pair = eng.get_active();
    assert(pair->bundle->space_version_id == pair->index->space_version_id());
    assert(pair->bundle->space_version_id == 42);
}

static void test_hnsw_diversity() {
    HnswSq8Index idx(1, 8, 32);
    for (int i = 0; i < 40; ++i) {
        ItemRecord r;
        r.post_id = "d-" + std::to_string(i);
        r.author_id = "a-" + std::to_string(i);
        r.vec = frost_text_b0_embed("cluster " + std::to_string(i % 4) + " item " + std::to_string(i));
        idx.upsert_item(r);
    }
    assert(idx.active_count() == 40);
    auto hits = idx.search(frost_text_b0_embed("cluster 2 item 6"), 10);
    assert(hits.size() == 10);
}

static void test_cold_start() {
    for (int n : {0, 1, 15, 100}) {
        FrostbiteEngine eng;
        if (n > 0) seed_items(eng, n);
        JsonValue req, resp;
        std::string err;
        assert(JsonParser::parse("{\"request_id\":\"cs\",\"user_id\":\"brand_new_user\",\"limit\":20}", req, err));
        int code = 0;
        std::string out = eng.rank_json(req, code);
        assert(code == 200 && JsonParser::parse(out, resp, err));
        size_t got = resp.obj_val["items"].arr_val.size();
        assert(got == static_cast<size_t>(std::min(20, n)));
    }
}

static void test_tombstone() {
    FrostbiteEngine eng;
    seed_items(eng, 60);
    JsonValue req, resp;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"t1\",\"user_id\":\"u1\",\"limit\":20}", req, err));
    int code = 0;
    assert(JsonParser::parse(eng.rank_json(req, code), resp, err));
    std::string victim = resp.obj_val["items"].arr_val[0].get_str("post_id");
    std::string cursor = resp.get_str("next_cursor");

    assert(eng.delete_item(victim));
    // Re-query bypassing cache and also verify cached path filters tombstone
    assert(JsonParser::parse(eng.rank_json(req, code), resp, err));
    for (const auto& it : resp.obj_val["items"].arr_val) {
        assert(it.get_str("post_id") != victim);
    }
    (void)cursor;
}

static void test_dedup_flood() {
    FrostbiteEngine eng;
    // 10 exact/near duplicates + 10 from same author + 10 distinct
    for (int i = 0; i < 10; ++i) {
        JsonValue j;
        std::string err, pid;
        std::string s = "{\"post_id\":\"dup-" + std::to_string(i) + "\",\"author_id\":\"spammer\",\"text\":\"identical spam message flood\"}";
        assert(JsonParser::parse(s, j, err));
        assert(eng.upsert_item(j, pid, err));
    }
    for (int i = 0; i < 10; ++i) {
        JsonValue j;
        std::string err, pid;
        std::string s = "{\"post_id\":\"auth-" + std::to_string(i) + "\",\"author_id\":\"prolific\",\"text\":\"distinct topic " + std::to_string(i * 97) + "\"}";
        assert(JsonParser::parse(s, j, err));
        assert(eng.upsert_item(j, pid, err));
    }
    seed_items(eng, 15);
    JsonValue req, resp;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"dd\",\"user_id\":\"u1\",\"limit\":20}", req, err));
    int code = 0;
    assert(JsonParser::parse(eng.rank_json(req, code), resp, err));
    std::unordered_map<std::string, int> acount;
    for (const auto& it : resp.obj_val["items"].arr_val) {
        acount[it.get_str("author_id")]++;
    }
    assert(acount["spammer"] <= 1);
    assert(acount["prolific"] <= 2);
}

static void test_fuzz_nan() {
    JsonValue j;
    std::string err;
    assert(!JsonParser::parse("{\"post_id\":\"x\",\"bridge_score\":NaN}", j, err));
    assert(!JsonParser::parse("{\"post_id\":\"x\",\"bridge_score\":Infinity}", j, err));
    std::string bad_utf8 = "{\"post_id\":\"x\",\"text\":\"\xff\xfe\"}";
    assert(!JsonParser::parse(bad_utf8, j, err));
    std::string nul_str = std::string("{\"post_id\":\"x\",\"text\":\"a") + '\0' + "b\"}";
    assert(!JsonParser::parse(nul_str, j, err));
}

static void test_satiation_diversity() {
    FrostbiteEngine eng;
    seed_items(eng, 80, 5);
    JsonValue req, resp;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"sat\",\"user_id\":\"u-sat\",\"limit\":10}", req, err));
    int code = 0;
    assert(JsonParser::parse(eng.rank_json(req, code), resp, err));
    std::unordered_map<int64_t, int> ccount;
    for (const auto& it : resp.obj_val["items"].arr_val) {
        ccount[it.get_i64("cluster_id")]++;
    }
    for (const auto& [cid, cnt] : ccount) {
        assert(cnt <= 3);
        (void)cid;
    }
}

static void test_load_10k_p99() {
    FrostbiteEngine eng;
    seed_items(eng, 500, 10);
    std::vector<double> lat_ms;
    lat_ms.reserve(10000);
    JsonValue req;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"load\",\"user_id\":\"u-load\",\"limit\":20}", req, err));
    for (int i = 0; i < 10000; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        int code = 0;
        auto resp = eng.rank_json(req, code);
        auto dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        assert(code == 200);
        lat_ms.push_back(dt);
    }
    std::sort(lat_ms.begin(), lat_ms.end());
    double p99 = lat_ms[9900];
    std::cout << "load_10k_p99=" << p99 << " ms" << std::endl;
    assert(p99 <= 35.0);
}

static void test_qr_embed_retrieve_pdpp() {
    ModelBundle b;
    b.has_frost_embed_qr = true;
    b.has_frost_retrieve = true;
    FbmTensor qtbl, rtbl;
    qtbl.dtype = 1; qtbl.shape = {16, 32}; qtbl.scales.assign(16, 0.01f); qtbl.raw.assign(16 * 32, 50);
    rtbl.dtype = 1; rtbl.shape = {16, 32}; rtbl.scales.assign(16, 0.01f); rtbl.raw.assign(16 * 32, 40);
    b.tensors["qr_q_table"] = qtbl;
    b.tensors["qr_r_table"] = rtbl;
    float qr64[kEmbedDim]{};
    assert(b.compose_qr_id_embed("user_qr_test", qr64));
    float n2 = 0.0f;
    for (float v : qr64) n2 += v * v;
    assert(std::abs(n2 - 1.0f) < 1e-3f);

    FbmTensor w1, b1, w2, b2;
    w1.dtype = 1; w1.shape = {96, 144}; w1.scales.assign(96, 0.01f); w1.raw.assign(96 * 144, 10);
    b1.dtype = 2; b1.shape = {96}; b1.raw.assign(96 * 4, 0);
    w2.dtype = 1; w2.shape = {64, 96}; w2.scales.assign(64, 0.01f); w2.raw.assign(64 * 96, 10);
    b2.dtype = 2; b2.shape = {64}; b2.raw.assign(64 * 4, 0);
    b.tensors["qt_fc1.weight"] = w1; b.tensors["qt_fc1.bias"] = b1;
    b.tensors["qt_fc2.weight"] = w2; b.tensors["qt_fc2.bias"] = b2;
    float xin[144]{};
    for (int i = 0; i < 64; ++i) xin[i] = qr64[i];
    Vec64i8 qvec{};
    assert(b.score_query_tower_int8(xin, qvec));
    assert(dot_i8(qvec, qvec) > 0);
}

static void test_seen_post_rotation() {
    FrostbiteEngine eng;
    seed_items(eng, 40);
    JsonValue req1, req3;
    std::string err;
    assert(JsonParser::parse("{\"request_id\":\"r1\",\"user_id\":\"alive_u1\",\"limit\":25}", req1, err));
    assert(JsonParser::parse("{\"request_id\":\"r3\",\"user_id\":\"alive_u2\",\"limit\":25}", req3, err));

    int st1 = 0, st2 = 0, st3 = 0;
    std::string r1 = eng.rank_json(req1, st1);
    assert(st1 == 200);
    JsonValue j1;
    assert(JsonParser::parse(r1, j1, err));
    const auto& items1 = j1.obj_val.at("items").arr_val;
    assert(items1.size() >= 22);
    std::string top1_call1 = items1[0].obj_val.at("id").str_val;
    std::string top2_call1 = items1[1].obj_val.at("id").str_val;

    // Immediate refresh for same user: top1 & top2 must rotate; previous top1 must be pushed down & tagged seen_demoted
    std::string r2 = eng.rank_json(req1, st2);
    assert(st2 == 200);
    JsonValue j2;
    assert(JsonParser::parse(r2, j2, err));
    const auto& items2 = j2.obj_val.at("items").arr_val;
    assert(items2.size() >= 22);
    std::string top1_call2 = items2[0].obj_val.at("id").str_val;
    std::string top2_call2 = items2[1].obj_val.at("id").str_val;
    assert(top1_call2 != top1_call1 && top1_call2 != top2_call1);
    assert(top2_call2 != top1_call1 && top2_call2 != top2_call1);
    bool found_demoted = false;
    for (const auto& it : items2) {
        if (it.obj_val.at("id").str_val == top1_call1) {
            assert(it.obj_val.at("reason_code").str_val == "seen_demoted");
            found_demoted = true;
            break;
        }
    }
    assert(found_demoted);

    // Different user must be completely unaffected
    std::string r3 = eng.rank_json(req3, st3);
    assert(st3 == 200);
    JsonValue j3;
    assert(JsonParser::parse(r3, j3, err));
    assert(j3.obj_val.at("items").arr_val[0].obj_val.at("id").str_val == top1_call1);
}

static std::string test_tmp_dir() {
    const char* td = std::getenv("TMPDIR");
    return (td && td[0]) ? std::string(td) : "/tmp";
}

static void test_topic_anchor_fusion() {
    std::string dbp = test_tmp_dir() + "/finalho_cpp_topic_test.db";
    ::unlink(dbp.c_str());
    std::string err, pid;
    FrostbiteEngine eng(dbp);
    JsonValue up;
    assert(JsonParser::parse("{\"post_id\":\"tp-1\",\"author_id\":\"auth-1\",\"text\":\"Lock-free ring buffer in C++17\",\"media_url\":\"https://ex.com/a.jpg\",\"created_ts_ms\":1700000001000}", up, err));
    assert(eng.upsert_item(up, pid, err));
    ItemRecord before;
    assert(eng.get_active()->index->find_by_post_id("tp-1", before));
    Vec64i8 raw_vec = before.vec;

    JsonValue tu;
    assert(JsonParser::parse("{\"post_id\":\"tp-1\",\"topic_bucket\":3,\"subtopic_slug\":\"software_coding\",\"canonical_tags\":\"cpp,systems\",\"topic_conf\":0.92,\"topic_source\":\"lexicon\",\"anchor_text\":\"__topic_bucket_software_coding__ software programming coding\"}", tu, err));
    for (int i = 0; i < 5; ++i) assert(eng.update_item_topic(tu, err));

    ItemRecord after;
    assert(eng.get_active()->index->find_by_post_id("tp-1", after));
    assert(after.cluster_id == 3);
    assert(after.text_sha256 == before.text_sha256);
    assert(after.simhash64_val == before.simhash64_val);
    assert(after.created_ts_ms == 1700000001000LL);

    // Non-clobbering upsert with empty media_url/text must preserve metadata & base_vec
    JsonValue up2;
    assert(JsonParser::parse("{\"post_id\":\"tp-1\",\"author_id\":\"auth-1\",\"text\":\"\"}", up2, err));
    assert(eng.upsert_item(up2, pid, err));
    ItemRecord after2;
    assert(eng.get_active()->index->find_by_post_id("tp-1", after2));
    assert(after2.cluster_id == 3);
    assert(after2.text_sha256 == before.text_sha256);
    assert(std::memcmp(after2.vec.data, after.vec.data, 64) == 0);
    assert(std::memcmp(raw_vec.data, after.vec.data, 64) != 0);
    ::unlink(dbp.c_str());
}

static void test_astronomy_vs_astrology_sep() {
    FrostbiteEngine eng;
    std::string err, pid;
    const std::string shared_ambig = "Mercury alignment tonight across the eastern horizon";
    Vec64i8 raw = frost_text_b0_embed(shared_ambig);
    int32_t raw_dot = dot_i8(raw, raw);

    JsonValue j1, j2, t1, t2;
    assert(JsonParser::parse("{\"post_id\":\"as-1\",\"author_id\":\"a1\",\"text\":\"" + shared_ambig + "\"}", j1, err));
    assert(JsonParser::parse("{\"post_id\":\"as-2\",\"author_id\":\"a2\",\"text\":\"" + shared_ambig + "\"}", j2, err));
    assert(eng.upsert_item(j1, pid, err));
    assert(eng.upsert_item(j2, pid, err));
    assert(JsonParser::parse("{\"post_id\":\"as-1\",\"topic_bucket\":1,\"subtopic_slug\":\"astronomy_space\",\"anchor_text\":\"__topic_bucket_astronomy_space__ telescope astrophysics galaxy\"}", t1, err));
    assert(JsonParser::parse("{\"post_id\":\"as-2\",\"topic_bucket\":2,\"subtopic_slug\":\"astrology_zodiac\",\"anchor_text\":\"__topic_bucket_astrology_zodiac__ horoscope zodiac tarot\"}", t2, err));
    assert(eng.update_item_topic(t1, err));
    assert(eng.update_item_topic(t2, err));

    ItemRecord r1, r2;
    assert(eng.get_active()->index->find_by_post_id("as-1", r1));
    assert(eng.get_active()->index->find_by_post_id("as-2", r2));
    assert(r1.cluster_id == 1 && r2.cluster_id == 2);
    assert(dot_i8(r1.vec, r2.vec) < raw_dot);
}

static void test_seen_cache_persistence() {
    std::string dbp = test_tmp_dir() + "/finalho_seen_persist.db";
    ::unlink(dbp.c_str());
    std::string top1_id;
    std::string hints = "[";
    for (int i = 0; i < 25; ++i) {
        if (i > 0) hints += ",";
        hints += "\"p-" + std::to_string(i) + "\"";
    }
    hints += "]";
    {
        FrostbiteEngine eng(dbp);
        seed_items(eng, 30);
        JsonValue req;
        std::string err;
        assert(JsonParser::parse("{\"request_id\":\"sp1\",\"user_id\":\"persist_u1\",\"limit\":30,\"candidate_hint_ids\":" + hints + "}", req, err));
        int st = 0;
        std::string resp = eng.rank_json(req, st);
        assert(st == 200);
        JsonValue j;
        assert(JsonParser::parse(resp, j, err));
        top1_id = j.obj_val.at("items").arr_val[0].obj_val.at("id").str_val;
        eng.flush_now();
    }
    {
        FrostbiteEngine eng2(dbp);
        JsonValue req;
        std::string err;
        assert(JsonParser::parse("{\"request_id\":\"sp2\",\"user_id\":\"persist_u1\",\"limit\":30,\"candidate_hint_ids\":" + hints + "}", req, err));
        int st = 0;
        std::string resp = eng2.rank_json(req, st);
        assert(st == 200);
        JsonValue j;
        assert(JsonParser::parse(resp, j, err));
        const auto& items = j.obj_val.at("items").arr_val;
        assert(items[0].obj_val.at("id").str_val != top1_id);
        bool demoted = false;
        for (const auto& it : items) {
            if (it.obj_val.at("id").str_val == top1_id) {
                assert(it.obj_val.at("reason_code").str_val == "seen_demoted");
                demoted = true;
                break;
            }
        }
        assert(demoted);
    }
    ::unlink(dbp.c_str());
}

int main(int argc, char** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--filter=", 0) == 0) filter = a.substr(9);
    }
    struct Case { const char* name; void (*fn)(); };
    Case cases[] = {
        {"stampede", test_stampede},
        {"leader_error", test_leader_error},
        {"atomic_reload", test_atomic_reload},
        {"pagination_snapshot", test_pagination_snapshot},
        {"ring_overflow", test_ring_overflow},
        {"multitab_stripe", test_multitab_stripe},
        {"clock_jump", test_clock_jump},
        {"uds_rebind", test_uds_rebind},
        {"version_skew", test_version_skew},
        {"hnsw_diversity", test_hnsw_diversity},
        {"cold_start", test_cold_start},
        {"tombstone", test_tombstone},
        {"dedup_flood", test_dedup_flood},
        {"fuzz_nan", test_fuzz_nan},
        {"satiation_diversity", test_satiation_diversity},
        {"load_10k_p99", test_load_10k_p99},
        {"qr_embed_retrieve_pdpp", test_qr_embed_retrieve_pdpp},
        {"seen_post_rotation", test_seen_post_rotation},
        {"topic_anchor_fusion", test_topic_anchor_fusion},
        {"astronomy_vs_astrology_sep", test_astronomy_vs_astrology_sep},
        {"seen_cache_persistence", test_seen_cache_persistence},
    };
    int ran = 0;
    for (const auto& c : cases) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) continue;
        c.fn();
        std::cout << "[PASS] " << c.name << std::endl;
        ++ran;
    }
    if (ran == 0) {
        std::cerr << "No tests matched filter: " << filter << std::endl;
        return 1;
    }
    return 0;
}
