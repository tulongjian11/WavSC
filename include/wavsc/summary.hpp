#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "wavsc/pattern_code.hpp"

namespace wavsc {

using VertexId = int;
using GroupId = std::size_t;

enum class GroupingMethod {
    QuasiStable,
    Degree,
    NeighborNodeLabels,
    NodeLabels,
    // QuasiStable with scores weighted by the label-pair frequency in the workload.
    WorkloadQuasiStable
};

struct GroupingStep {
    GroupingMethod method{GroupingMethod::QuasiStable};
    int added_groups{0};
};

struct BuildParams {
    // Total budget divided by the base index size B0.
    double budget_multiplier{1.1};
    // Extra budget B - B0, in bytes.
    std::size_t extra_budget_bytes{0};
    std::vector<GroupingStep> grouping_scheme;
    int seed{42};
    int max_cycle_size{6};
    int closure_sample_paths{50000};
    double workload_closure_share{0.5};
    int threads{1};
    bool skip_closure_sampling{false};
};

struct GroupPairCounts {

    std::unordered_map<std::string, std::vector<std::vector<std::uint64_t>>> counts;

    std::size_t num_groups{0};

    [[nodiscard]] std::uint64_t get(const std::string& pattern_code,
                                     GroupId source_group,
                                     GroupId target_group) const {
        auto it = counts.find(pattern_code);
        if (it == counts.end()) {
            return 0;
        }
        if (source_group >= it->second.size()) {
            return 0;
        }
        if (target_group >= it->second[source_group].size()) {
            return 0;
        }
        return it->second[source_group][target_group];
    }

    [[nodiscard]] std::uint64_t get_source_total(const std::string& pattern_code,
                                                  GroupId source_group) const {
        auto it = counts.find(pattern_code);
        if (it == counts.end() || source_group >= it->second.size()) {
            return 0;
        }
        std::uint64_t total = 0;
        for (std::uint64_t count : it->second[source_group]) {
            total += count;
        }
        return total;
    }

    void set(const std::string& pattern_code,
             GroupId source_group,
             GroupId target_group,
             std::uint64_t value) {
        auto& matrix = counts[pattern_code];
        if (source_group >= matrix.size()) {
            matrix.resize(source_group + 1);
        }
        if (target_group >= matrix[source_group].size()) {
            matrix[source_group].resize(target_group + 1, 0);
        }
        matrix[source_group][target_group] = value;
    }
};

// Each source record stores its match count and endpoint occurrences.

struct SourceRecords {

    std::unordered_map<std::string,
        std::unordered_map<GroupId,
            std::unordered_map<GroupId,
                std::unordered_map<VertexId, std::uint64_t>>>> counts;

    std::unordered_map<std::string,
        std::unordered_map<GroupId,
            std::unordered_map<GroupId,
                std::unordered_map<VertexId, std::vector<VertexId>>>>> endpoints;

    void set(const std::string& pattern_code,
             GroupId source_group, GroupId target_group,
             VertexId vertex_id, std::uint64_t value) {
        counts[pattern_code][source_group][target_group][vertex_id] = value;
    }

    [[nodiscard]] const std::unordered_map<VertexId, std::vector<VertexId>>*
    endpoint_lists(const std::string& pattern_code,
                   GroupId source_group,
                   GroupId target_group) const {
        auto pit = endpoints.find(pattern_code);
        if (pit == endpoints.end()) return nullptr;
        auto sit = pit->second.find(source_group);
        if (sit == pit->second.end()) return nullptr;
        auto tit = sit->second.find(target_group);
        if (tit == sit->second.end()) return nullptr;
        return &(tit->second);
    }

    [[nodiscard]] const std::unordered_map<VertexId, std::uint64_t>*
    source_counts(const std::string& pattern_code,
                  GroupId source_group,
                  GroupId target_group) const {
        auto pit = counts.find(pattern_code);
        if (pit == counts.end()) return nullptr;

        auto sit = pit->second.find(source_group);
        if (sit == pit->second.end()) return nullptr;

        auto tit = sit->second.find(target_group);
        if (tit == sit->second.end()) return nullptr;

        return &(tit->second);
    }
};

// A 2D bucket keyed by (-1, -1) stores the direction-only closure rate.

struct Bucket2D {
    std::vector<int8_t> directions;
    std::pair<int, int> groups;

    bool operator==(const Bucket2D& other) const noexcept;
};

struct Bucket2DHash {
    std::size_t operator()(const Bucket2D& value) const noexcept;
};

struct Bucket3D {
    std::vector<int8_t> directions;
    GroupId src_group, dst_group, via_group;
    bool operator==(const Bucket3D& o) const noexcept {
        return directions == o.directions &&
               src_group == o.src_group && dst_group == o.dst_group &&
               via_group == o.via_group;
    }
};

struct Bucket3DHash {
    std::size_t operator()(const Bucket3D& v) const noexcept {
        std::size_t h = 0;
        for (auto d : v.directions)
            h ^= std::hash<int8_t>()(d) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<std::size_t>()(v.src_group) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<std::size_t>()(v.dst_group) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<std::size_t>()(v.via_group) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Summary {

    std::vector<GroupId> vertex_group;
    std::vector<std::vector<VertexId>> group_vertices;
    std::size_t num_groups{0};
    std::vector<int> vertex_labels;
    std::unordered_map<int, std::vector<GroupId>> label_groups;
    std::unordered_map<uint64_t, std::size_t> group_label_counts;

    [[nodiscard]] std::size_t group_label_count(GroupId group, int label) const {
        uint64_t key = (static_cast<uint64_t>(group) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(label));
        auto it = group_label_counts.find(key);
        return it != group_label_counts.end() ? it->second : 0;
    }

    void set_group_label_count(GroupId group, int label, std::size_t count) {
        uint64_t key = (static_cast<uint64_t>(group) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(label));
        group_label_counts[key] = count;
    }

    GroupPairCounts path_counts;
    GroupPairCounts closed_path_counts;
    SourceRecords source_records;

    std::unordered_map<Bucket3D, double, Bucket3DHash> closure_rates_3d;
    std::unordered_map<Bucket2D, double, Bucket2DHash> closure_rates_2d;
    std::unordered_map<int, double> closure_rates_by_length;

    std::unordered_map<uint64_t, uint64_t> label_pair_edge_counts;

    [[nodiscard]] uint64_t get_label_pair_edges(int src_label, int tgt_label) const {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(src_label)) << 32)
                     | static_cast<uint64_t>(static_cast<uint32_t>(tgt_label));
        auto it = label_pair_edge_counts.find(key);
        return it != label_pair_edge_counts.end() ? it->second : 0;
    }

    BuildParams params;
    bool has_edge_labels{false};
    bool undirected{false};
    std::size_t num_vertices{0};
    // Base index size B0, in bytes.
    std::size_t base_index_bytes{0};
};

}
