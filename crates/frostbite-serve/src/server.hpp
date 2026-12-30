#pragma once
// HTTP/1.1 UDS (SOCK_STREAM) + Loopback (127.0.0.1:18443 + X-Frostbite-HMAC) server.
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <netinet/in.h>
#include <openssl/hmac.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "json_min.hpp"
#include "serve_engine.hpp"

namespace frostbite {

inline void pin_thread_fast_cluster(const std::vector<int>& fast_cpus) {
#ifdef __linux__
    if (fast_cpus.empty()) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : fast_cpus) CPU_SET(cpu, &cpuset);
#if defined(__ANDROID__)
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
#else
    (void)fast_cpus;
#endif
}

inline std::string hmac_sha256_hex(const std::string& key, const std::string& data) {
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

class HttpUdsServer {
public:
    HttpUdsServer(FrostbiteEngine& engine, std::string uds_path, uint16_t tcp_port = 0, std::string hmac_secret = "")
        : engine_(engine), uds_path_(std::move(uds_path)), tcp_port_(tcp_port), hmac_secret_(std::move(hmac_secret)) {}

    ~HttpUdsServer() { stop(); }

    bool start(std::string& err) {
        std::signal(SIGPIPE, SIG_IGN);
        if (!uds_path_.empty()) {
            if (!bind_uds(err)) return false;
        }
        if (tcp_port_ > 0) {
            if (!bind_tcp(err)) return false;
        }
        running_.store(true);
        if (uds_fd_ >= 0) {
            uds_thread_ = std::thread([this]() { accept_loop(uds_fd_, false); });
        }
        if (tcp_fd_ >= 0) {
            tcp_thread_ = std::thread([this]() { accept_loop(tcp_fd_, true); });
        }
        return true;
    }

    void stop() {
        running_.store(false);
        if (uds_fd_ >= 0) { ::shutdown(uds_fd_, SHUT_RDWR); ::close(uds_fd_); uds_fd_ = -1; }
        if (tcp_fd_ >= 0) { ::shutdown(tcp_fd_, SHUT_RDWR); ::close(tcp_fd_); tcp_fd_ = -1; }
        if (uds_thread_.joinable()) uds_thread_.join();
        if (tcp_thread_.joinable()) tcp_thread_.join();
    }

private:
    FrostbiteEngine& engine_;
    std::string uds_path_;
    uint16_t tcp_port_;
    std::string hmac_secret_;
    int uds_fd_ = -1;
    int tcp_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread uds_thread_;
    std::thread tcp_thread_;

    bool bind_uds(std::string& err) {
        struct stat st{};
        if (::stat(uds_path_.c_str(), &st) == 0) {
            // Probe existing socket; unlink only if stale (ECONNREFUSED)
            int probe = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (probe >= 0) {
                struct sockaddr_un addr{};
                addr.sun_family = AF_UNIX;
                std::strncpy(addr.sun_path, uds_path_.c_str(), sizeof(addr.sun_path) - 1);
                if (::connect(probe, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                    ::close(probe);
                    err = "active frostbite instance already listening on " + uds_path_;
                    return false;
                }
                ::close(probe);
                ::unlink(uds_path_.c_str());
            }
        }
        uds_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (uds_fd_ < 0) { err = "uds socket() failed"; return false; }
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (uds_path_.size() >= sizeof(addr.sun_path)) { err = "uds path too long"; return false; }
        std::strncpy(addr.sun_path, uds_path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(uds_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            err = std::string("uds bind() failed: ") + std::strerror(errno);
            ::close(uds_fd_); uds_fd_ = -1;
            return false;
        }
        ::chmod(uds_path_.c_str(), 0600);
        if (::listen(uds_fd_, 128) != 0) {
            err = "uds listen() failed";
            ::close(uds_fd_); uds_fd_ = -1;
            return false;
        }
        return true;
    }

    bool bind_tcp(std::string& err) {
        tcp_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (tcp_fd_ < 0) { err = "tcp socket() failed"; return false; }
        int opt = 1;
        ::setsockopt(tcp_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
        addr.sin_port = ::htons(tcp_port_);
        if (::bind(tcp_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            err = std::string("tcp bind() failed: ") + std::strerror(errno);
            ::close(tcp_fd_); tcp_fd_ = -1;
            return false;
        }
        if (::listen(tcp_fd_, 128) != 0) {
            err = "tcp listen() failed";
            ::close(tcp_fd_); tcp_fd_ = -1;
            return false;
        }
        return true;
    }

    void accept_loop(int listen_fd, bool check_hmac) {
        pin_thread_fast_cluster(engine_.fast_cpus());
        while (running_.load()) {
            int client = ::accept(listen_fd, nullptr, nullptr);
            if (client < 0) {
                if (errno == EINTR && running_.load()) continue;
                break;
            }
            std::thread([this, client, check_hmac]() {
                pin_thread_fast_cluster(engine_.fast_cpus());
                handle_client(client, check_hmac);
                ::close(client);
            }).detach();
        }
    }

    void handle_client(int fd, bool check_hmac) {
        std::string raw;
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, header_end);
                    auto cl_pos = hdrs.find("Content-Length:");
                    if (cl_pos == std::string::npos) cl_pos = hdrs.find("content-length:");
                    if (cl_pos != std::string::npos) {
                        content_len = static_cast<size_t>(std::strtoul(hdrs.c_str() + cl_pos + 15, nullptr, 10));
                    }
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) break;
            if (raw.size() > 1048576) break;
        }
        if (header_end == std::string::npos) return;
        std::string hdrs = raw.substr(0, header_end);
        std::string body = raw.substr(header_end + 4, content_len);
        auto sp1 = hdrs.find(' ');
        auto sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return;
        std::string method = hdrs.substr(0, sp1);
        std::string path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);

        if (check_hmac && !hmac_secret_.empty()) {
            auto hpos = hdrs.find("X-Frostbite-HMAC:");
            if (hpos == std::string::npos) hpos = hdrs.find("x-frostbite-hmac:");
            if (hpos == std::string::npos) {
                send_http(fd, 401, "{\"error\":\"missing X-Frostbite-HMAC\"}");
                return;
            }
            auto line_end = hdrs.find("\r\n", hpos);
            std::string sig = hdrs.substr(hpos + 17, (line_end == std::string::npos ? hdrs.size() : line_end) - (hpos + 17));
            while (!sig.empty() && sig.front() == ' ') sig.erase(sig.begin());
            if (sig != hmac_sha256_hex(hmac_secret_, body)) {
                send_http(fd, 401, "{\"error\":\"invalid X-Frostbite-HMAC\"}");
                return;
            }
        }

        route(fd, method, path, body);
    }

    void route(int fd, const std::string& method, const std::string& path, const std::string& body) {
        if (method == "GET" && path == "/v1/health") {
            send_http(fd, 200, engine_.health_json());
            return;
        }
        if (method == "POST" && path == "/v1/rank") {
            JsonValue j;
            std::string err;
            if (!JsonParser::parse(body, j, err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            int code = 200;
            std::string resp = engine_.rank_json(j, code);
            send_http(fd, code, resp);
            return;
        }
        if (method == "POST" && path == "/v1/events/batch") {
            JsonValue j;
            std::string err;
            if (!JsonParser::parse(body, j, err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            size_t accepted = 0;
            int code = engine_.push_events_batch(j, accepted, err);
            if (code != 202) {
                send_http(fd, code, "{\"error\":" + json_escape(err) + "}");
            } else {
                send_http(fd, 202, "{\"status\":\"accepted\",\"accepted\":" + std::to_string(accepted) + "}");
            }
            return;
        }
        if (method == "POST" && path == "/v1/items/upsert") {
            JsonValue j;
            std::string err, pid;
            if (!JsonParser::parse(body, j, err) || !engine_.upsert_item(j, pid, err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            send_http(fd, 200, "{\"status\":\"ok\",\"post_id\":" + json_escape(pid) + "}");
            return;
        }
        if (method == "POST" && path == "/v1/items/update_topic") {
            JsonValue j;
            std::string err;
            if (!JsonParser::parse(body, j, err) || !engine_.update_item_topic(j, err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            send_http(fd, 200, "{\"status\":\"ok\"}");
            return;
        }
        if (method == "POST" && path == "/v1/models/reload") {
            JsonValue j;
            std::string err;
            if (!JsonParser::parse(body, j, err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            std::string bpath = j.get_str("bundle_path");
            if (bpath.empty() || !engine_.load_bundle_file(bpath, "real_export", "B2", err)) {
                send_http(fd, 400, "{\"error\":" + json_escape(err.empty() ? "missing bundle_path" : err) + "}");
                return;
            }
            send_http(fd, 200, "{\"status\":\"reloaded\"}");
            return;
        }
        if (method == "DELETE" && path.rfind("/v1/items/", 0) == 0) {
            std::string pid = path.substr(10);
            engine_.delete_item(pid);
            send_http(fd, 200, "{\"status\":\"deleted\",\"post_id\":" + json_escape(pid) + "}");
            return;
        }
        if (method == "DELETE" && path.rfind("/v1/users/", 0) == 0) {
            std::string uid = path.substr(10);
            std::string err;
            if (!engine_.delete_user(uid, err)) {
                send_http(fd, 500, "{\"error\":" + json_escape(err) + "}");
                return;
            }
            send_http(fd, 200, "{\"status\":\"purged\",\"user_id\":" + json_escape(uid) + "}");
            return;
        }
        send_http(fd, 404, "{\"error\":\"not found\"}");
    }

    static void send_http(int fd, int status, const std::string& body) {
        const char* msg = (status == 200) ? "OK" : (status == 202) ? "Accepted" : (status == 400) ? "Bad Request"
                        : (status == 401) ? "Unauthorized" : (status == 404) ? "Not Found"
                        : (status == 507) ? "Insufficient Storage" : "Service Unavailable";
        std::ostringstream os;
        os << "HTTP/1.1 " << status << " " << msg << "\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
        std::string resp = os.str();
        size_t sent = 0;
        while (sent < resp.size()) {
            ssize_t n = ::send(fd, resp.data() + sent, resp.size() - sent, 0);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }
};

} // namespace frostbite
