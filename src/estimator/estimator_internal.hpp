#pragma once

#include "wavsc/estimator.hpp"
#include "wavsc/graph.hpp"
#include "wavsc/summary.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace wavsc {

constexpr GroupId kNoGroup = static_cast<GroupId>(-1);

// Exact vertex weights and one shared weight for residual_count other vertices.

struct CompactDistribution {
    double total_weight{0.0};
    std::unordered_map<VertexId, double> exact_weights;
    double average{0.0};
    std::size_t residual_count{0};

    bool is_uniform{false};
    GroupId group{kNoGroup};
    int label{-1};

    [[nodiscard]] double get(VertexId v) const {
        auto it = exact_weights.find(v);
        return it != exact_weights.end() ? it->second : average;
    }

    void init_uniform(std::size_t size, GroupId g, int l = -1) {
        total_weight = static_cast<double>(size);
        average = 1.0;
        residual_count = size;
        exact_weights.clear();
        is_uniform = true;
        group = g;
        label = l;
    }

    [[nodiscard]] bool empty() const {
        return total_weight <= 0.0 && exact_weights.empty();
    }

    [[nodiscard]] double prob_of(VertexId v) const {
        if (total_weight <= 0) return 0.0;
        return get(v) / total_weight;
    }

    [[nodiscard]] double default_probability() const {
        if (total_weight <= 0) return 0.0;
        return average / total_weight;
    }
};

struct AtomicTransition {
    GroupId source_group{0};
    GroupId target_group{0};
    std::string pattern_code;
};

// Distributions are updated only in the first steps of a plan.

constexpr int kMaterializationDepth = 16;

class PlanExecution;

class EstimatorImpl {
public:
    explicit EstimatorImpl(const Summary& summary);

    double estimate(const QueryGraph& query);

private:
    friend class PlanExecution;

    double execute(const QueryGraph& query);
    void index_query_edge_labels(const QueryGraph& query);

    [[nodiscard]] int query_edge_label(int from, int to) const {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(from)) << 32)
                     | static_cast<uint64_t>(static_cast<uint32_t>(to));
        auto it = query_edge_labels_.find(key);
        return it != query_edge_labels_.end() ? it->second : -1;
    }

    [[nodiscard]] std::vector<int> path_edge_labels(
        const std::vector<int>& vertices,
        const std::vector<bool>& forward) const {
        if (!summary_.has_edge_labels) return {};
        std::vector<int> result;
        result.reserve(forward.size());
        for (std::size_t i = 0; i + 1 < vertices.size() && i < forward.size(); ++i) {
            int from = vertices[i], to = vertices[i + 1];
            if (!forward[i]) std::swap(from, to);
            int label = query_edge_label(from, to);
            result.push_back(label >= 0 ? label : 0);
        }
        return result;
    }

    [[nodiscard]] std::vector<int> single_edge_label(int from, int to, bool forward) const {
        if (!summary_.has_edge_labels) return {};
        int label = forward ? query_edge_label(from, to) : query_edge_label(to, from);
        return {label >= 0 ? label : 0};
    }

    // Transitions from stored counts, used when a group pair has no endpoint lists.

    double atomic_flow_from_counts(const AtomicTransition& edge,
                                   const CompactDistribution& source_dist,
                                   int depth) const;
    CompactDistribution source_distribution_from_counts(const AtomicTransition& edge,
                                                        const CompactDistribution& source_dist) const;
    CompactDistribution target_distribution_from_counts(const AtomicTransition& edge) const;
    bool has_path_counts(const std::string& pattern_code) const;
    std::uint64_t residual_edge_count(const AtomicTransition& edge) const;
    bool describes_group(const CompactDistribution& dist, GroupId group, int label) const;

    const Summary& summary_;
    std::mt19937 sampling_rng_;
    std::unordered_map<uint64_t, int> query_edge_labels_;
    // 3D tables are indexed [source][conditioning][target]; -1 marks a missing bucket.

    std::unordered_map<std::uint64_t, std::vector<double>> closure_rates_3d_index_;
};

using StitchedEndpoints = std::unordered_map<VertexId, std::vector<std::pair<VertexId, double>>>;
using EndpointLists = std::unordered_map<VertexId, std::vector<VertexId>>;

double atomic_flow_bayesian(
    const Summary& summary,
    const EndpointLists& endpoints,
    GroupId source_group,
    int source_label,
    const CompactDistribution* source_dist,
    double edge_count,
    double* out_average_residual = nullptr);

CompactDistribution source_distribution_bayesian(
    const Summary& summary,
    const EndpointLists& endpoints,
    GroupId source_group,
    int source_label,
    const CompactDistribution* source_dist,
    double average_residual);

CompactDistribution target_distribution_bayesian(
    const Summary& summary,
    const EndpointLists& endpoints,
    GroupId source_group, GroupId target_group,
    int source_label, int target_label,
    const CompactDistribution* source_dist,
    double average_residual);

StitchedEndpoints stitch_endpoint_lists(
    const Summary& summary,
    GroupId source_group,
    const std::vector<GroupId>& mid_groups,
    GroupId target_group,
    int source_label,
    int mid_label,
    const std::string& first_code, const std::string& first_flipped,
    const std::string& second_code, const std::string& second_flipped,
    std::unordered_map<VertexId, double>* out_residual_boost = nullptr);

double shortcut_flow_bayesian(
    const Summary& summary,
    const StitchedEndpoints& stitched,
    GroupId source_group,
    int source_label,
    const CompactDistribution* source_dist,
    double average_flow, std::uint64_t path_count,
    const std::unordered_map<VertexId, double>* residual_boost = nullptr,
    double* out_average_residual = nullptr);

CompactDistribution source_distribution_shortcut(
    const Summary& summary,
    const StitchedEndpoints& stitched,
    GroupId source_group, int source_label,
    const CompactDistribution* source_dist,
    double average_residual,
    const std::unordered_map<VertexId, double>* residual_boost = nullptr);

CompactDistribution target_distribution_shortcut(
    const Summary& summary,
    const StitchedEndpoints& stitched,
    GroupId source_group, GroupId target_group,
    int source_label, int target_label,
    const CompactDistribution* source_dist,
    double average_residual,
    const std::unordered_map<VertexId, double>* residual_boost = nullptr);

std::vector<int> plan_elimination_order(const QueryGraph& query, const Summary& summary);

// dirs[i] is 0 along the query edge direction and 1 against it.

struct WitnessPath {
    std::vector<int8_t> dirs;
    std::vector<int> vertices;
};

std::vector<WitnessPath> witness_paths(
    int start, int finish, int max_length,
    const QueryGraph& query,
    const std::unordered_set<long long>& processed_edges);

bool has_directed_edge(const QueryGraph& query, int from, int to);

CompactDistribution merge_distributions(
    const CompactDistribution& d1, double w1,
    const CompactDistribution& d2, double w2);

inline long long edge_key(int from, int to) {
    return (static_cast<long long>(from) << 32) | static_cast<unsigned int>(to);
}

inline std::vector<int> query_neighbors(const QueryGraph& query, int var) {
    std::set<int> neighbors;
    for (const auto& e : query.adjacency()[var]) neighbors.insert(e.to);
    for (const auto& e : query.reverse_adjacency()[var]) neighbors.insert(e.to);
    return {neighbors.begin(), neighbors.end()};
}

inline std::size_t group_size_or_one(const Summary& summary, GroupId group) {
    return (group < summary.group_vertices.size()) ? summary.group_vertices[group].size() : 1;
}

struct DirectionsHash {
    std::size_t operator()(const std::vector<int8_t>& path) const noexcept {
        std::size_t seed = path.size();
        for (int8_t value : path) {
            seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ULL
                     + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

inline std::uint64_t encode_directions(const std::vector<std::int8_t>& v) noexcept {
    std::uint64_t out = (static_cast<std::uint64_t>(v.size()) + 1ULL) & 0xFFULL;
    const std::size_t limit = (v.size() < 7) ? v.size() : 7;
    for (std::size_t i = 0; i < limit; ++i) {
        out |= (static_cast<std::uint64_t>(static_cast<std::uint8_t>(v[i])) << ((i + 1) * 8));
    }
    return out;
}

}
