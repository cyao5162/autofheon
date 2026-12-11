#include "network_routes.generated.h"

#include <charconv>
#include <iostream>
#include <string_view>

using chapter3_routes::Route;

void printRoute(const Route& route) {
    const auto& network = *route.network;
    std::cout << "{\"model\":\"" << network.model << "\",\"bits\":" << route.bits
              << ",\"route_id\":\"" << route.route_id << "\",\"images\":" << route.images << ",\"config_fingerprint\":\""
              << network.config_fingerprint << "\",\"route_fingerprint\":\""
              << route.route_fingerprint << "\",\"phase_layouts\":[";
    for (std::size_t i = 0; i < route.phase_count; ++i) {
        if (i) std::cout << ',';
        const auto& phase = route.phase_layouts[i];
        std::cout << "{\"stage_index\":" << phase.stage_index << ",\"count\":" << phase.count
                  << ",\"stride\":" << phase.stride << '}';
    }
    std::cout << "],\"merges\":[";
    for (std::size_t i = 0; i < route.merge_count; ++i) {
        if (i) std::cout << ',';
        const auto& merge = route.merges[i];
        std::cout << "{\"after\":\"" << merge.after << "\",\"operation\":\"" << merge.operation << "\",\"fanin\":" << merge.fanin
                  << ",\"stage_index\":" << merge.stage_index
                  << ",\"old_count\":" << merge.old_count << ",\"old_stride\":" << merge.old_stride
                  << ",\"count\":" << merge.count << ",\"stride\":" << merge.stride
                  << ",\"peak\":" << merge.peak << ",\"output_slots\":" << merge.output_slots << '}';
    }
    std::cout << "]}\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--catalog-fingerprint") {
        std::cout << chapter3_routes::config_catalog_fingerprint << '\n';
        return 0;
    }
    if (argc != 3) {
        std::cerr << "usage: route_probe MODEL BITS | --catalog-fingerprint\n";
        return 2;
    }
    std::string_view model(argv[1]);
    std::string_view value(argv[2]);
    int bits = 0;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, bits);
    if (parsed.ec != std::errc{} || parsed.ptr != end || bits < 0) {
        std::cerr << "invalid route bits\n";
        return 2;
    }
    if (const auto* route = chapter3_routes::findRoute(model, bits)) {
        printRoute(*route);
        return 0;
    }
    std::cerr << "unknown model or infeasible route bits\n";
    return 2;
}
