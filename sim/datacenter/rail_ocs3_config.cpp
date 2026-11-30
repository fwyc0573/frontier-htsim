// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#include "rail_ocs3_config.h"
#include "config_line.h"

#include <fstream>
#include <iostream>
#include <algorithm>

static std::string to_lower_local(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

bool load_rail_ocs3_config(const char* filename, RailOcs3Config& out_cfg) {
    std::ifstream f(filename);
    if (!f.is_open()) return false;
    return load_rail_ocs3_config(f, out_cfg);
}

bool load_rail_ocs3_config(std::istream& in, RailOcs3Config& out_cfg) {
    RailOcs3Config cfg;
    std::string line;
    try {
        while (std::getline(in, line)) {
            const ConfigLine entry(line);
            if (!entry.states_a_setting()) continue;

            if (entry.key_is("Type")) {
                if (entry.value() != "RailOCS3") {
                    std::cerr << "RailOCS3 config: unsupported Type\n";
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
            } else if (entry.key_is("TrunkPortsPerPod")) {
                cfg.trunk_ports_per_pod = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("AggOcsPlanes")) {
                cfg.agg_ocs_planes = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("CoreOcsPlanes")) {
                cfg.core_ocs_planes = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("AggOcsScheduleFile")) {
                cfg.agg_ocs_schedule_file = entry.value();
            } else if (entry.key_is("CoreOcsScheduleFile")) {
                cfg.core_ocs_schedule_file = entry.value();
            } else if (entry.key_is("LinkSpeedGbps")) {
                cfg.link_speed_gbps = std::stod(entry.value());
            } else if (entry.key_is("OcsQueuePkts")) {
                cfg.ocs_queue_pkts = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("OcsNoDrop")) {
                cfg.ocs_no_drop = (std::stoul(entry.value()) != 0);
            } else if (entry.key_is("OcsQueueType")) {
                cfg.ocs_queue_type = to_lower_local(entry.value());
            } else if (entry.key_is("OcsCutThrough")) {
                cfg.ocs_cut_through = (std::stoul(entry.value()) != 0);
            } else if (entry.key_is("HostFeederBuffer")) {
                cfg.host_feeder_buffer = (std::stoul(entry.value()) != 0);
            } else if (entry.key_is("LinkLatencyNs")) {
                cfg.link_latency_ns = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("SwitchLatencyNs")) {
                cfg.switch_latency_ns = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("OcsLinkLatencyNs")) {
                cfg.ocs_link_latency_ns = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("OcsSwitchLatencyNs")) {
                cfg.ocs_switch_latency_ns = (uint32_t)std::stoul(entry.value());
            } else if (entry.key_is("SlotUs")) {
                cfg.slot_us = std::stod(entry.value());
            } else if (entry.key_is("ReconfigUs")) {
                cfg.reconfig_us = std::stod(entry.value());
            } else {
                // Unknown keys are ignored to keep the format extensible.
                continue;
            }
        }
    } catch (const std::exception& e) {
        // A key without a value, a value the conversion rejects, or memory running out.
        std::cerr << "RailOCS3 config: " << e.what() << "\n";
        return false;
    }
    if (!in.eof()) {
        std::cerr << "RailOCS3 config: reading stopped before the end of the input\n";
        return false;
    }

    if (cfg.pods == 0) {
        std::cerr << "RailOCS3 config: missing Pods\n";
        return false;
    }
    if (cfg.podsize == 0) {
        std::cerr << "RailOCS3 config: missing Podsize\n";
        return false;
    }
    if (cfg.gpus_per_server == 0) {
        std::cerr << "RailOCS3 config: missing/invalid GpusPerServer\n";
        return false;
    }
    if (cfg.podsize % cfg.gpus_per_server != 0) {
        std::cerr << "RailOCS3 config: Podsize must be multiple of GpusPerServer\n";
        return false;
    }
    if (cfg.tor_up == 0) {
        std::cerr << "RailOCS3 config: missing TorUp\n";
        return false;
    }
    if (cfg.trunk_ports_per_pod == 0) {
        std::cerr << "RailOCS3 config: missing TrunkPortsPerPod\n";
        return false;
    }
    if (cfg.agg_ocs_planes == 0) {
        std::cerr << "RailOCS3 config: missing AggOcsPlanes\n";
        return false;
    }
    if (cfg.core_ocs_planes == 0) {
        std::cerr << "RailOCS3 config: missing CoreOcsPlanes\n";
        return false;
    }
    if (cfg.agg_ocs_schedule_file.empty()) {
        std::cerr << "RailOCS3 config: missing AggOcsScheduleFile\n";
        return false;
    }
    if (cfg.core_ocs_schedule_file.empty()) {
        std::cerr << "RailOCS3 config: missing CoreOcsScheduleFile\n";
        return false;
    }
    if (cfg.link_speed_gbps <= 0.0) {
        std::cerr << "RailOCS3 config: missing LinkSpeedGbps\n";
        return false;
    }
    if (!cfg.ocs_queue_type.empty()) {
        std::string qt = to_lower_local(cfg.ocs_queue_type);
        if (!(qt == "fifo" || qt == "composite" || qt == "random")) {
            std::cerr << "RailOCS3 config: invalid OcsQueueType (supported: fifo|composite|random)\n";
            return false;
        }
        cfg.ocs_queue_type = qt;
    }
    if (cfg.slot_us <= 0.0) {
        std::cerr << "RailOCS3 config: missing SlotUs\n";
        return false;
    }
    if (cfg.reconfig_us < 0.0) {
        std::cerr << "RailOCS3 config: invalid ReconfigUs\n";
        return false;
    }

    // servers_per_tor defaults to servers_per_pod (no split).
    if (cfg.servers_per_tor == 0) {
        cfg.servers_per_tor = cfg.servers_per_pod();
    }
    if (cfg.servers_per_tor == 0 || cfg.servers_per_tor > cfg.servers_per_pod()) {
        std::cerr << "RailOCS3 config: invalid ServersPerTor (per pod)\n";
        return false;
    }

    out_cfg = cfg;
    return true;
}


