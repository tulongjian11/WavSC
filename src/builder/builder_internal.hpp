#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "wavsc/graph.hpp"
#include "wavsc/summary.hpp"

namespace wavsc {

using Color = int;

// Reverse edges among the first 20 edges identify undirected input.

inline bool has_reverse_edges(const DataGraph& graph) {
    int checked = 0;
    for (int from = 0; from < static_cast<int>(graph.vertex_count()) && checked < 20; ++from) {
        for (const auto& edge : graph.adjacency()[from]) {
            bool reverse = false;
            for (const auto& back : graph.adjacency()[edge.to]) {
                if (back.to == from) { reverse = true; break; }
            }
            if (!reverse) return false;
            if (++checked >= 20) break;
        }
    }
    return true;
}

struct PathPattern {
    std::vector<int> vertex_labels;
    std::vector<int> edge_labels;
    std::vector<bool> edge_directions;

    [[nodiscard]] std::size_t length() const {
        return vertex_labels.empty() ? 0 : vertex_labels.size() - 1;
    }

    bool operator==(const PathPattern& other) const {
        return vertex_labels == other.vertex_labels &&
               edge_labels == other.edge_labels &&
               edge_directions == other.edge_directions;
    }
};

struct ReachWeights {

    std::unordered_map<VertexId, double> weights;

    [[nodiscard]] double get(VertexId u) const {
        auto it = weights.find(u);
        return it != weights.end() ? it->second : 0.0;
    }

    void set(VertexId u, double weight) {
        weights[u] = weight;
    }

    [[nodiscard]] bool empty() const {
        return weights.empty();
    }

    [[nodiscard]] std::size_t size() const {
        return weights.size();
    }
};

struct PathSequenceHash {
    std::size_t operator()(const std::vector<int>& seq) const {
        std::size_t h = 0;
        for (int label : seq) {
            h ^= std::hash<int>{}(label) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

using PathFrequencyMap = std::unordered_map<std::vector<int>, double, PathSequenceHash>;

// Keys <code>-out-<i>-<j> index per-source counts for a group pair.

using SourceCountMap = std::unordered_map<std::string, std::unordered_map<int, std::uint64_t>>;

struct PathStatistics {
    GroupPairCounts path_counts;
    SourceCountMap source_counts;
    GroupPairCounts closed_counts;
};

// Longest path pattern kept in the summary, in edges.

constexpr std::size_t kMaxPathLength = 2;

PathFrequencyMap workload_path_frequencies(const Workload& workload);

std::vector<PathPattern> select_path_patterns(const DataGraph& graph,
                                              const Workload& workload,
                                              bool track_edge_labels);

PathStatistics compute_path_statistics(const DataGraph& graph,
                                       const std::vector<PathPattern>& patterns,
                                       const std::vector<std::vector<int>>& group_vertices,
                                       const std::vector<GroupId>& vertex_group,
                                       std::size_t num_groups,
                                       int threads);

ReachWeights compute_reach_weights(const DataGraph& graph,
                                   const std::vector<std::vector<int>>& group_vertices,
                                   const SourceCountMap& source_counts);

decltype(SourceRecords::endpoints) collect_endpoint_lists(const DataGraph& graph,
                                                         const std::vector<PathPattern>& patterns,
                                                         const std::vector<GroupId>& vertex_group,
                                                         std::size_t num_groups,
                                                         const SourceRecords& source_records,
                                                         int threads);

Summary select_statistics(const BuildParams& params,
                          const DataGraph& graph,
                          const Workload& workload,
                          const std::vector<std::vector<int>>& group_vertices,
                          const std::vector<GroupId>& vertex_group,
                          std::size_t num_groups,
                          const std::vector<PathPattern>& patterns,
                          const PathStatistics& statistics,
                          const ReachWeights& reach_weights);

using LabelPairFrequencies = std::map<std::pair<int, int>, double>;

LabelPairFrequencies workload_label_pair_frequencies(const Workload& workload, bool undirected);

struct GroupingParams {
    std::vector<GroupingStep> scheme;
    LabelPairFrequencies label_pair_frequencies;
};

std::vector<Color> assign_vertex_groups(const DataGraph& graph, const GroupingParams& params);

struct ClosureSamplingParams {
    int max_cycle_size{4};

    int sample_paths{1000};
    unsigned int seed{42};
};

struct ClosureSamples {
    std::unordered_map<Bucket2D, double, Bucket2DHash> paths;
    std::unordered_map<Bucket2D, double, Bucket2DHash> closed;
};

ClosureSamples sample_endpoint_closures(const DataGraph& graph,
                                        const std::vector<Color>& coloring,
                                        const ClosureSamplingParams& params);

// Groups (-1, -1) identify direction-only closure buckets.

struct ClosureRates {
    std::unordered_map<Bucket3D, double, Bucket3DHash> rates_3d;
    std::unordered_map<Bucket2D, double, Bucket2DHash> rates_2d;
    std::unordered_map<int, double> rates_by_length;
};

ClosureRates build_closure_rates(const DataGraph& graph,
                                 const Workload& workload,
                                 const std::vector<GroupId>& vertex_group,
                                 const BuildParams& params);

}
