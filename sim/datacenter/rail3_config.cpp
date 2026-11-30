// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#include "rail3_config.h"
#include "config_line.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>

bool load_rail3_config(const char* filename, Rail3Config& out_cfg) {
    std::ifstream f(filename);
    if (!f.is_open()) return false;
    return load_rail3_config(f, out_cfg);
}

bool load_rail3_config(std::istream& in, Rail3Config& out_cfg) {
    Rail3Config cfg;
    std::string line;
    try {
        while (std::getline(in, line)) {
            const ConfigLine entry(line);
            if (!entry.states_a_setting()) continue;

            if (entry.key_is("Type")) {
                const std::string type = entry.value();
                if (type == "Rail3") {
                    cfg.mode = Rail3Config::RAIL3;
                } else if (type == "Rail3FT") {
                    cfg.mode = Rail3Config::RAIL3_FTLIKE;
                } else {
                    std::cerr << "Rail3 config: unsupported Type (expected Rail3 or Rail3FT)\n";
                    return false;
                }
            } else if (entry.key_is("Pods")) {
                cfg.pods = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("Podsize")) {
                cfg.podsize = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("GpusPerServer")) {
                cfg.gpus_per_server = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("ServersPerTor")) {
                cfg.servers_per_tor = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("TorUp")) {
                cfg.tor_up = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("AggCount")) {
                cfg.agg_count = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("AggUp")) {
                cfg.agg_up = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("UseSwitchNodes")) {
                cfg.use_switch_nodes = (std::stoul(entry.value()) != 0);
            } else if (entry.key_is("LinkSpeedGbps")) {
                cfg.link_speed_gbps = std::stod(entry.value());
            } else if (entry.key_is("LinkLatencyNs")) {
                cfg.link_latency_ns = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("SwitchLatencyNs")) {
                cfg.switch_latency_ns = (uint32_t)std::stoul(entry.value());
            } else {
                // Unknown keys are ignored to keep the format extensible.
                continue;
            }
        }
    } catch (const std::exception& e) {
        // A key without a value, a value the conversion rejects, or memory running out.
        std::cerr << "Rail3 config: " << e.what() << "\n";
        return false;
    }
    if (!in.eof()) {
        std::cerr << "Rail3 config: reading stopped before the end of the input\n";
        return false;
    }

    if (cfg.pods == 0) {
        std::cerr << "Rail3 config: missing Pods\n";
        return false;
    }
    if (cfg.podsize == 0) {
        std::cerr << "Rail3 config: missing Podsize\n";
        return false;
    }
    if (cfg.gpus_per_server == 0) {
        std::cerr << "Rail3 config: missing/invalid GpusPerServer\n";
        return false;
    }
    if (cfg.podsize % cfg.gpus_per_server != 0) {
        std::cerr << "Rail3 config: Podsize must be multiple of GpusPerServer\n";
        return false;
    }
    if (cfg.tor_up == 0) {
        std::cerr << "Rail3 config: missing TorUp\n";
        return false;
    }

    // servers_per_tor defaults to servers_per_pod (no split).
    if (cfg.servers_per_tor == 0) {
        cfg.servers_per_tor = cfg.servers_per_pod();
    }
    if (cfg.servers_per_tor == 0 || cfg.servers_per_tor > cfg.servers_per_pod()) {
        std::cerr << "Rail3 config: invalid ServersPerTor (per pod)\n";
        return false;
    }

    // If not specified:
    // - AggCount defaults to TorUp (each ToR connects to all Aggs with 1 link).
    // - AggUp defaults to tors_per_pod (so each Agg has same up/down radix => NB within a pod).
    if (cfg.agg_count == 0) cfg.agg_count = cfg.tor_up;
    // Current Rail3Topology implementation models ToR->Agg as a full mesh over AggCount.
    // To avoid silently ignoring TorUp, require AggCount == TorUp.
    if (cfg.agg_count != cfg.tor_up) {
        std::cerr << "Rail3 config: AggCount must equal TorUp in current implementation (got AggCount="
                  << cfg.agg_count << " TorUp=" << cfg.tor_up << ")\n";
        return false;
    }
    uint32_t tors_per_pod = cfg.gpus_per_server * ((cfg.servers_per_pod() + cfg.servers_per_tor - 1) / cfg.servers_per_tor);
    if (tors_per_pod == 0) tors_per_pod = cfg.gpus_per_server;
    if (cfg.agg_up == 0) cfg.agg_up = tors_per_pod;

    out_cfg = cfg;
    return true;
}


