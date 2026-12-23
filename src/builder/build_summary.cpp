#include "wavsc/builder.hpp"
#include "builder_internal.hpp"

#include <algorithm>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace wavsc {

namespace {

std::size_t global_statistics_bytes(const DataGraph& graph, const std::vector<PathPattern>& patterns) {
    std::set<int> labels(graph.vertex_labels().begin(), graph.vertex_labels().end());
    std::set<std::string> codes;
    for (const auto& pattern : patterns) {
        std::string code = build_directed_pattern_code(
            pattern.vertex_labels, pattern.edge_directions, pattern.edge_labels);
        codes.insert(reverse_directed_pattern_code(code));
        codes.insert(std::move(code));
    }
    std::size_t bytes = labels.size() * (sizeof(int) + sizeof(std::size_t));
    for (const auto& code : codes) {
        bytes += code.size() + sizeof(std::uint64_t);
        bytes += code.size() + 2 * sizeof(int) + sizeof(double);
    }
    return bytes;
}

void index_group_labels(Summary& summary, const DataGraph& graph) {
    const auto& labels = graph.vertex_labels();
    std::unordered_map<int, std::set<GroupId>> groups_by_label;
    for (GroupId group = 0; group < summary.group_vertices.size(); ++group) {
        const auto& vertices = summary.group_vertices[group];

        std::unordered_map<int, std::size_t> label_counts;
        for (VertexId vertex : vertices) label_counts[labels[vertex]]++;

        for (const auto& [label, count] : label_counts) {
            summary.set_group_label_count(group, label, count);
            groups_by_label[label].insert(group);
        }
    }
    for (const auto& [label, groups] : groups_by_label) {
        summary.label_groups[label] = std::vector<GroupId>(groups.begin(), groups.end());
    }
}

void add_wildcard_path_counts(Summary& summary, const DataGraph& graph, std::size_t num_groups) {
    const auto& adjacency = graph.adjacency();
    const auto& labels = graph.vertex_labels();

    std::unordered_map<int, std::vector<std::vector<std::uint64_t>>> by_source_label;
    std::unordered_map<int, std::vector<std::vector<std::uint64_t>>> by_target_label;
    std::vector<std::vector<std::uint64_t>> any_label(
        num_groups, std::vector<std::uint64_t>(num_groups, 0));

    for (std::size_t u = 0; u < adjacency.size(); ++u) {
        GroupId source_group = summary.vertex_group[u];
        for (const auto& e : adjacency[u]) {
            int v = e.to;
            GroupId target_group = summary.vertex_group[v];
            {
                auto& matrix = by_source_label[labels[u]];
                if (matrix.empty()) matrix.resize(num_groups, std::vector<std::uint64_t>(num_groups, 0));
                matrix[source_group][target_group]++;
            }
            {
                auto& matrix = by_target_label[labels[v]];
                if (matrix.empty()) matrix.resize(num_groups, std::vector<std::uint64_t>(num_groups, 0));
                matrix[source_group][target_group]++;
            }
            any_label[source_group][target_group]++;
        }
    }
    for (auto& [label, matrix] : by_source_label) {
        std::string code = "wav:" + std::to_string(label) + "->W";
        std::string reversed = "wav:W<-" + std::to_string(label);
        for (GroupId s = 0; s < num_groups; ++s)
            for (GroupId t = 0; t < num_groups; ++t)
                if (matrix[s][t] > 0) {
                    summary.path_counts.set(code, s, t, matrix[s][t]);
                    summary.path_counts.set(reversed, t, s, matrix[s][t]);
                }
    }
    for (auto& [label, matrix] : by_target_label) {
        std::string code = "wav:W->" + std::to_string(label);
        std::string reversed = "wav:" + std::to_string(label) + "<-W";
        for (GroupId s = 0; s < num_groups; ++s)
            for (GroupId t = 0; t < num_groups; ++t)
                if (matrix[s][t] > 0) {
                    summary.path_counts.set(code, s, t, matrix[s][t]);
                    summary.path_counts.set(reversed, t, s, matrix[s][t]);
                }
    }
    {
        std::string code = "wav:W->W";
        std::string reversed = "wav:W<-W";
        for (GroupId s = 0; s < num_groups; ++s)
            for (GroupId t = 0; t < num_groups; ++t)
                if (any_label[s][t] > 0) {
                    summary.path_counts.set(code, s, t, any_label[s][t]);
                    summary.path_counts.set(reversed, t, s, any_label[s][t]);
                }
    }
}

void count_label_pair_edges(Summary& summary, const DataGraph& graph) {
    const auto& adjacency = graph.adjacency();
    const auto& labels = graph.vertex_labels();
    for (std::size_t u = 0; u < adjacency.size(); ++u) {
        for (const auto& e : adjacency[u]) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(labels[u])) << 32)
                         | static_cast<uint64_t>(static_cast<uint32_t>(labels[e.to]));
            summary.label_pair_edge_counts[key]++;
        }
    }
}

}

Summary build_summary(const DataGraph& graph, const Workload& workload, BuildParams params) {

    GroupingParams grouping;
    grouping.scheme = params.grouping_scheme;
    bool workload_aware = std::any_of(grouping.scheme.begin(), grouping.scheme.end(),
        [](const GroupingStep& step) { return step.method == GroupingMethod::WorkloadQuasiStable; });
    if (workload_aware) {
        grouping.label_pair_frequencies =
            workload_label_pair_frequencies(workload, has_reverse_edges(graph));
    }

    const std::vector<Color> colors = assign_vertex_groups(graph, grouping);

    int max_color = 0;
    for (Color color : colors) max_color = std::max(max_color, static_cast<int>(color));

    std::vector<std::vector<int>> group_vertices(static_cast<std::size_t>(max_color + 1));
    std::vector<GroupId> vertex_group(graph.vertex_count());

    for (std::size_t v = 0; v < colors.size(); ++v) {
        GroupId group = static_cast<GroupId>(colors[v]);
        group_vertices[group].push_back(static_cast<int>(v));
        vertex_group[v] = group;
    }

    std::size_t num_groups = group_vertices.size();

    const bool track_edge_labels = std::any_of(
        graph.adjacency().begin(), graph.adjacency().end(), [](const auto& edges) {
            return std::any_of(edges.begin(), edges.end(),
                               [](const auto& edge) { return edge.label != 0; });
        });

    std::vector<PathPattern> patterns = select_path_patterns(graph, workload, track_edge_labels);

    PathStatistics statistics = compute_path_statistics(
        graph, patterns, group_vertices, vertex_group, num_groups,
        params.threads);

    auto reach_weights = compute_reach_weights(
        graph, group_vertices, statistics.source_counts);

    ClosureRates closure_rates = build_closure_rates(graph, workload, vertex_group, params);

    // B0 includes edge-pattern statistics and excludes temporary length-2 candidate tables.

    std::size_t base_index_bytes = 0;
    for (const auto& [code, matrix] : statistics.path_counts.counts) {
        if (std::get<0>(parse_directed_pattern_code(code)).size() >= 3) continue;
        for (const auto& row : matrix) base_index_bytes += row.size() * sizeof(uint64_t);
    }
    base_index_bytes += reach_weights.size() * sizeof(double);
    base_index_bytes += vertex_group.size() * sizeof(GroupId);
    for (const auto& vertices : group_vertices)
        base_index_bytes += vertices.size() * sizeof(VertexId);
    base_index_bytes += closure_rates.rates_2d.size() * (sizeof(uint64_t) + sizeof(double));
    base_index_bytes += global_statistics_bytes(graph, patterns);
    base_index_bytes += patterns.size() * 64;

    params.extra_budget_bytes = static_cast<std::size_t>(
        (params.budget_multiplier - 1.0) * static_cast<double>(base_index_bytes));
    std::cout << "  [stored base] base_index=" << base_index_bytes << " bytes"
              << ", multiplier=" << params.budget_multiplier
              << ", extra_budget=" << params.extra_budget_bytes << " bytes"
              << " (" << params.extra_budget_bytes / 1024 << " KB)" << std::endl;

    Summary summary = select_statistics(
        params, graph, workload, group_vertices, vertex_group, num_groups,
        patterns, statistics, reach_weights);

    summary.closed_path_counts = std::move(statistics.closed_counts);
    summary.closed_path_counts.num_groups = num_groups;

    summary.source_records.endpoints = collect_endpoint_lists(
        graph, patterns, vertex_group, num_groups, summary.source_records, params.threads);

    summary.closure_rates_2d = std::move(closure_rates.rates_2d);
    summary.closure_rates_by_length = std::move(closure_rates.rates_by_length);
    summary.closure_rates_3d = std::move(closure_rates.rates_3d);
    summary.params = params;
    summary.base_index_bytes = base_index_bytes;
    summary.num_vertices = graph.vertex_count();
    summary.undirected = has_reverse_edges(graph);

    index_group_labels(summary, graph);
    summary.vertex_labels = graph.vertex_labels();
    add_wildcard_path_counts(summary, graph, num_groups);
    count_label_pair_edges(summary, graph);

    summary.has_edge_labels = track_edge_labels;

    return summary;
}

}
