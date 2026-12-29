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
    std::string bundle_path = "";
    std::string model_origin = "real_export";
    std::string model_stage = "B1";
    uint16_t tcp_port = 18443;
    std::string hmac_secret = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--uds" && i + 1 < argc) uds_path = argv[++i];
        else if (arg == "--db" && i + 1 < argc) db_path = argv[++i];
        else if (arg == "--bundle" && i + 1 < argc) bundle_path = argv[++i];
        else if (arg == "--model-origin" && i + 1 < argc) model_origin = argv[++i];
        else if (arg == "--model-stage" && i + 1 < argc) model_stage = argv[++i];
        else if (arg == "--tcp-port" && i + 1 < argc) tcp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
        else if (arg == "--hmac-secret" && i + 1 < argc) hmac_secret = argv[++i];
    }

    frostbite::FrostbiteEngine engine(db_path, hmac_secret.empty() ? "frostbite-uds-local" : hmac_secret);
    if (!bundle_path.empty()) {
        std::string berr;
        if (engine.load_bundle_file(bundle_path, model_origin, model_stage, berr)) {
            std::cout << "Loaded bundle: " << bundle_path << " (" << model_stage << "/" << model_origin << ")" << std::endl;
        } else {
            std::cerr << "WARNING: bundle load failed (" << berr << "), falling back to Stage B0" << std::endl;
        }
    }

    frostbite::HttpUdsServer server(engine, uds_path, tcp_port, hmac_secret);
    std::string err;
    if (!server.start(err)) {
        std::cerr << "frostbite-serve failed to start: " << err << std::endl;
        return 1;
    }

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::cout << "frostbite-serve listening on uds=" << uds_path
              << " tcp=127.0.0.1:" << tcp_port
              << " fast_cpus=" << frostbite::cpu_list_str(engine.fast_cpus()) << std::endl;
    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.stop();
    return 0;
}
