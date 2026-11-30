#ifndef PACKETIZED_FLOW_SIZE_H
#define PACKETIZED_FLOW_SIZE_H

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

inline uint64_t checked_packetized_flow_size(uint64_t bytes, uint16_t mss) {
    if (mss == 0) {
        std::cerr << "Packetized flow requires a nonzero MSS" << std::endl;
        std::exit(1);
    }
    const uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
    const uint64_t last_packet_end = max_bytes - max_bytes % mss;
    if (bytes > last_packet_end) {
        std::cerr << "Flow size " << bytes << " exceeds the packet-rounded limit "
                  << last_packet_end << " bytes for MSS " << mss << std::endl;
        std::exit(1);
    }
    return bytes;
}

#endif
