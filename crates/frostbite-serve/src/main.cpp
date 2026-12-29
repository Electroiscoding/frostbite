#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include "server.hpp"

namespace {
std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true); }
}

int main(int argc, char** argv) {
    std::string uds_path = "/data/data/com.termux/files/usr/tmp/frostbite.sock";
    std::string db_path = "";
    uint16_t tcp_port = 18443;
    std::string hmac_secret = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--uds" && i + 1 < argc) uds_path = argv[++i];
        else if (arg == "--db" && i + 1 < argc) db_path = argv[++i];
        else if (arg == "--tcp-port" && i + 1 < argc) tcp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
        else if (arg == "--hmac-secret" && i + 1 < argc) hmac_secret = argv[++i];
    }

    frostbite::FrostbiteEngine engine(db_path);
    frostbite::HttpUdsServer server(engine, uds_path, tcp_port, hmac_secret);
    std::string err;
    if (!server.start(err)) {
        std::cerr << "frostbite-serve failed to start: " << err << std::endl;
        return 1;
    }

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::cout << "frostbite-serve listening on uds=" << uds_path << " tcp=127.0.0.1:" << tcp_port << std::endl;
    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.stop();
    return 0;
}
