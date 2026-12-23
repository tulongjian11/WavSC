#include "builder_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <queue>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavsc {

namespace {

constexpr std::size_t MAX_FRONTIER = 50000;
constexpr std::size_t CLOSURE_MAX_V = 10000000;
constexpr long long CLOSURE_OP_BUDGET = 2000000000LL;

PathFrequencyMap normalize_path_frequencies(const PathFrequencyMap& frequencies) {
    if (frequencies.empty()) {
        return {};
    }

    std::map<std::size_t, double> raw_sum_by_length;
    std::map<std::size_t, double> smoothed_sum_by_length;
    double raw_total = 0.0;

    for (const auto& [path, frequency] : frequencies) {
        std::size_t length = path.size();
        raw_sum_by_length[length] += frequency;
        smoothed_sum_by_length[length] += frequency + 1.0;
        raw_total += frequency;
    }

    if (raw_total <= 0.0) raw_total = 1.0;

    std::map<std::size_t, double> weight_by_length;
    for (const auto& [length, raw_sum] : raw_sum_by_length) {
        weight_by_length[length] = raw_sum / raw_total;
    }

    PathFrequencyMap normalized;
    for (const auto& [path, frequency] : frequencies) {
        std::size_t length = path.size();
        double smoothed = frequency + 1.0;
        double share_within_length = smoothed / smoothed_sum_by_length[length];
        normalized[path] = share_within_length * weight_by_length[length];
    }

    return normalized;
}

std::vector<PathPattern> enumerate_atomic_patterns(
    const DataGraph& graph,
    bool track_edge_labels) {

    const auto& labels = graph.vertex_labels();

    struct PatternKey {
        std::vector<int> vertex_labels;
        std::vector<bool> edge_directions;
        std::vector<int> edge_labels;

        bool operator<(const PatternKey& other) const {
            if (vertex_labels != other.vertex_labels)
                return vertex_labels < other.vertex_labels;
            if (edge_directions != other.edge_directions)
                return edge_directions < other.edge_directions;
            return edge_labels < other.edge_labels;
        }
    };
    std::set<PatternKey> unique_patterns;

    // Parallel edges count once per direction; the first edge supplies the label.

    for (std::size_t u = 0; u < graph.vertex_count(); ++u) {
        for (bool forward : {true, false}) {
            const auto& edges = forward ? graph.adjacency()[u] : graph.reverse_adjacency()[u];
            std::set<int> seen;
            for (const auto& edge : edges) {
                if (!seen.insert(edge.to).second) continue;
                std::vector<int> edge_labels;
                if (track_edge_labels) edge_labels.push_back(edge.label);
                unique_patterns.insert({{labels[u], labels[edge.to]}, {forward}, edge_labels});
            }
        }
    }

    std::vector<PathPattern> patterns;
    patterns.reserve(unique_patterns.size());

    for (const auto& key : unique_patterns) {
        PathPattern pattern;
        pattern.vertex_labels = key.vertex_labels;
        pattern.edge_directions = key.edge_directions;
        pattern.edge_labels = key.edge_labels;
        patterns.push_back(pattern);
    }

    return patterns;
}

struct ClosureEndpoint {
    int back_label;
    bool back_dir;
    GroupId target_group;
};

std::vector<std::uint64_t> count_matches_by_target_group(
    const DataGraph& graph,
    int vertex,
    const PathPattern& pattern,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    std::vector<ClosureEndpoint>* closure_endpoints,
    std::unordered_map<GroupId, std::vector<VertexId>>* target_neighbors = nullptr) {

    std::vector<std::uint64_t> target_counts(num_groups, 0);

    if (pattern.vertex_labels.empty()) return target_counts;

    const auto& labels = graph.vertex_labels();
    const auto& adjacency = graph.adjacency();
    const auto& reverse_adjacency = graph.reverse_adjacency();

    if (labels[vertex] != pattern.vertex_labels[0]) return target_counts;

    if (pattern.vertex_labels.size() == 1) {
        GroupId target_group = vertex_group[vertex];
        target_counts[target_group] = 1;
        return target_counts;
    }

    std::vector<int> frontier = {vertex};

    double frontier_scale = 1.0;

    for (std::size_t i = 1; i < pattern.vertex_labels.size(); ++i) {
        int target_label = pattern.vertex_labels[i];
        std::vector<int> next_frontier;

        bool is_forward = true;
        if (!pattern.edge_directions.empty() && (i - 1) < pattern.edge_directions.size()) {
            is_forward = pattern.edge_directions[i - 1];
        }

        int required_edge_label = -1;
        if (!pattern.edge_labels.empty() && (i - 1) < pattern.edge_labels.size()) {
            required_edge_label = pattern.edge_labels[i - 1];
        }

        for (int u : frontier) {
            const auto& edge_list = is_forward ? adjacency[u] : reverse_adjacency[u];
            for (const auto& edge : edge_list) {
                if (required_edge_label >= 0 && edge.label != required_edge_label)
                    continue;
                if (labels[edge.to] == target_label) next_frontier.push_back(edge.to);
            }
        }

        if (next_frontier.size() > MAX_FRONTIER) {
            frontier_scale *= static_cast<double>(next_frontier.size()) /
                              static_cast<double>(MAX_FRONTIER);

            std::mt19937 rng(static_cast<unsigned>(vertex * 131 + i));
            std::shuffle(next_frontier.begin(), next_frontier.end(), rng);
            next_frontier.resize(MAX_FRONTIER);
        }

        frontier = std::move(next_frontier);
        if (frontier.empty()) return target_counts;
    }

    for (int end_vertex : frontier) {
        GroupId target_group = vertex_group[end_vertex];
        ++target_counts[target_group];

        if (target_neighbors) {
            (*target_neighbors)[target_group].push_back(end_vertex);
        }

        if (closure_endpoints) {
            for (const auto& closing : adjacency[end_vertex]) {
                if (closing.to == vertex)
                    closure_endpoints->push_back({closing.label, true, target_group});
            }
            for (const auto& closing : adjacency[vertex]) {
                if (closing.to == end_vertex)
                    closure_endpoints->push_back({closing.label, false, target_group});
            }
        }
    }

    if (frontier_scale > 1.0) {
        for (auto& count : target_counts)
            count = static_cast<std::uint64_t>(
                std::round(static_cast<double>(count) * frontier_scale));
    }

    return target_counts;
}

std::vector<std::vector<std::uint64_t>> count_length2_matches(
    const DataGraph& graph,
    const PathPattern& pattern,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups) {

    std::vector<std::vector<std::uint64_t>> counts(
        num_groups, std::vector<std::uint64_t>(num_groups, 0));
    if (pattern.vertex_labels.size() != 3) return counts;

    const int first_label = pattern.vertex_labels[0];
    const int middle_label = pattern.vertex_labels[1];
    const int last_label = pattern.vertex_labels[2];
    const bool first_forward = pattern.edge_directions.empty() ? true : pattern.edge_directions[0];
    const bool second_forward = (pattern.edge_directions.size() < 2) ? true : pattern.edge_directions[1];
    const int first_edge_label = (pattern.edge_labels.size() >= 1) ? pattern.edge_labels[0] : -1;
    const int second_edge_label = (pattern.edge_labels.size() >= 2) ? pattern.edge_labels[1] : -1;

    const auto& labels = graph.vertex_labels();
    const auto& adjacency = graph.adjacency();
    const auto& reverse_adjacency = graph.reverse_adjacency();
    const std::size_t vertex_count = graph.vertex_count();

    auto has_label = [&](int v, int label) { return labels[v] == label; };

    std::vector<int> middles;
    for (std::size_t a = 0; a < vertex_count; ++a) {
        if (!has_label(static_cast<int>(a), first_label)) continue;
        std::vector<std::uint64_t>& row = counts[vertex_group[a]];

        middles.clear();
        const auto& first_edges = first_forward ? adjacency[a] : reverse_adjacency[a];
        for (const auto& e : first_edges) {
            if (first_edge_label >= 0 && e.label != first_edge_label) continue;
            if (has_label(e.to, middle_label)) middles.push_back(e.to);
        }
        if (middles.empty()) continue;

        for (int b : middles) {
            const auto& second_edges = second_forward ? adjacency[b] : reverse_adjacency[b];
            for (const auto& e : second_edges) {
                if (second_edge_label >= 0 && e.label != second_edge_label) continue;
                if (has_label(e.to, last_label)) row[vertex_group[e.to]] += 1;
            }
        }
    }
    return counts;
}

void count_length2_closures(
    const DataGraph& graph,
    const PathPattern& pattern,
    const std::string& pattern_code,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    std::unordered_map<std::string,
        std::vector<std::vector<std::uint64_t>>>& closed_counts) {

    if (pattern.vertex_labels.size() != 3) return;

    if (graph.vertex_count() > CLOSURE_MAX_V) return;

    const int a_label = pattern.vertex_labels[0];
    const int b_label = pattern.vertex_labels[1];
    const int c_label = pattern.vertex_labels[2];
    const bool first_forward = pattern.edge_directions.empty() ? true : pattern.edge_directions[0];
    const bool second_forward = (pattern.edge_directions.size() < 2) ? true : pattern.edge_directions[1];
    const int first_edge_label = (pattern.edge_labels.size() >= 1) ? pattern.edge_labels[0] : -1;
    const int second_edge_label = (pattern.edge_labels.size() >= 2) ? pattern.edge_labels[1] : -1;

    const auto& labels = graph.vertex_labels();
    const auto& adjacency = graph.adjacency();
    const auto& reverse_adjacency = graph.reverse_adjacency();
    const std::size_t vertex_count = graph.vertex_count();

    auto has_label = [&](int v, int label) { return labels[v] == label; };

    std::unordered_map<std::string,
        std::vector<std::vector<std::uint64_t>>> pattern_closed_counts;
    std::unordered_map<long, std::vector<std::vector<std::uint64_t>>*> matrix_cache;
    auto closed_matrix = [&](int back_label, bool back_dir)
        -> std::vector<std::vector<std::uint64_t>>& {
        long key = (static_cast<long>(back_label) << 1) | (back_dir ? 1 : 0);
        auto cached = matrix_cache.find(key);
        if (cached != matrix_cache.end()) return *cached->second;
        std::string closed_code = closed_pattern_code(pattern_code, back_label, back_dir);
        auto& matrix = pattern_closed_counts[closed_code];
        if (matrix.empty())
            matrix.assign(num_groups, std::vector<std::uint64_t>(num_groups, 0));
        matrix_cache[key] = &matrix;
        return matrix;
    };

    std::unordered_map<int, std::uint64_t> first_multiplicity;
    std::unordered_map<int, std::uint64_t> last_multiplicity;
    long long operations = 0;
    bool aborted = false;

    for (std::size_t b = 0; b < vertex_count && !aborted; ++b) {
        if (!has_label(static_cast<int>(b), b_label)) continue;

        first_multiplicity.clear();

        const auto& first_edges = first_forward ? reverse_adjacency[b] : adjacency[b];
        for (const auto& e : first_edges) {
            if (first_edge_label >= 0 && e.label != first_edge_label) continue;
            if (!has_label(e.to, a_label)) continue;
            first_multiplicity[e.to] += 1;
        }
        if (first_multiplicity.empty()) continue;

        last_multiplicity.clear();

        const auto& last_edges = second_forward ? adjacency[b] : reverse_adjacency[b];
        for (const auto& e : last_edges) {
            if (second_edge_label >= 0 && e.label != second_edge_label) continue;
            if (!has_label(e.to, c_label)) continue;
            last_multiplicity[e.to] += 1;
        }
        if (last_multiplicity.empty()) continue;

        for (const auto& [a, first_count] : first_multiplicity) {
            const GroupId source_group = vertex_group[a];
            operations += static_cast<long long>(adjacency[a].size()) + reverse_adjacency[a].size();

            for (const auto& e : adjacency[a]) {
                auto it = last_multiplicity.find(e.to);
                if (it == last_multiplicity.end()) continue;
                closed_matrix(e.label, false)[source_group][vertex_group[e.to]] += first_count * it->second;
            }

            for (const auto& e : reverse_adjacency[a]) {
                auto it = last_multiplicity.find(e.to);
                if (it == last_multiplicity.end()) continue;
                closed_matrix(e.label, true)[source_group][vertex_group[e.to]] += first_count * it->second;
            }
        }
        if (operations > CLOSURE_OP_BUDGET) aborted = true;
    }

    if (aborted) return;

    for (auto& [closed_code, matrix] : pattern_closed_counts) {
        auto& shared = closed_counts[closed_code];
        if (shared.empty()) { shared = std::move(matrix); continue; }
        for (std::size_t s = 0; s < num_groups; ++s)
            for (std::size_t t = 0; t < num_groups; ++t)
                shared[s][t] += matrix[s][t];
    }
}

}

PathFrequencyMap workload_path_frequencies(const Workload& workload) {
    PathFrequencyMap counts;

    for (const auto& entry : workload.queries) {
        const auto& query = entry.query;
        const double weight = entry.frequency;

        std::size_t vertex_count = query.vertex_count();

        for (std::size_t start = 0; start < vertex_count; ++start) {
            std::queue<std::pair<int, std::vector<int>>> pending;
            pending.push({static_cast<int>(start), {query.vertex_labels()[start]}});

            while (!pending.empty()) {
                auto [current, path] = pending.front();
                pending.pop();

                counts[path] += weight;
                if (path.size() > kMaxPathLength) continue;

                for (const auto& edge : query.adjacency()[current]) {
                    int next = edge.to;
                    std::vector<int> new_path = path;
                    new_path.push_back(query.vertex_labels()[next]);
                    pending.push({next, new_path});
                }
            }
        }
    }

    return normalize_path_frequencies(counts);
}

std::vector<PathPattern> select_path_patterns(
    const DataGraph& graph,
    const Workload& workload,
    bool track_edge_labels) {

    auto len1_patterns = enumerate_atomic_patterns(graph, track_edge_labels);

    std::vector<PathPattern> patterns;

    const bool data_graph_undirected = has_reverse_edges(graph);

    auto path_frequencies = workload_path_frequencies(workload);

    std::set<std::pair<int,int>> data_label_pairs;
    for (const auto& pattern : len1_patterns) {
        if (pattern.vertex_labels.size() == 2)
            data_label_pairs.insert({pattern.vertex_labels[0], pattern.vertex_labels[1]});
    }

    struct PatternKey {
        std::vector<int> vertex_labels;
        std::vector<bool> edge_directions;
        std::vector<int> edge_labels;
        bool operator<(const PatternKey& other) const {
            if (vertex_labels != other.vertex_labels) return vertex_labels < other.vertex_labels;
            if (edge_directions != other.edge_directions) return edge_directions < other.edge_directions;
            return edge_labels < other.edge_labels;
        }
    };
    std::set<PatternKey> length2_keys;

    std::map<std::vector<int>, std::set<std::pair<int,int>>> workload_edge_labels;
    if (track_edge_labels) {
        for (const auto& entry : workload.queries) {
            const auto& query = entry.query;
            for (std::size_t start = 0; start < query.vertex_count(); ++start) {
                int first_label = query.vertex_labels()[start];
                for (const auto& first_edge : query.adjacency()[start]) {
                    int middle_label = query.vertex_labels()[first_edge.to];
                    for (const auto& second_edge : query.adjacency()[first_edge.to]) {
                        int last_label = query.vertex_labels()[second_edge.to];
                        workload_edge_labels[{first_label, middle_label, last_label}].insert({first_edge.label, second_edge.label});
                    }
                }
            }
        }
    }

    const std::size_t directions_per_triple = data_graph_undirected ? 1 : 4;

    const std::size_t LEN2_TOTAL_CAP = 1024;
    const std::size_t MAX_LEN2_PATTERNS = LEN2_TOTAL_CAP / directions_per_triple;

    struct TripleCandidate {
        std::vector<int> labels;
        double frequency;
    };
    std::vector<TripleCandidate> triples;

    for (const auto& [labels, frequency] : path_frequencies) {
        if (labels.size() != 3) continue;

        bool has_wildcard = false;
        for (int label : labels) {
            if (label == -1) { has_wildcard = true; break; }
        }
        if (has_wildcard) { continue; }

        int first = labels[0], middle = labels[1], last = labels[2];
        bool first_edge_exists = data_label_pairs.count({first, middle}) || data_label_pairs.count({middle, first});
        bool second_edge_exists = data_label_pairs.count({middle, last}) || data_label_pairs.count({last, middle});
        if (!first_edge_exists || !second_edge_exists) { continue; }

        triples.push_back({labels, frequency});
    }

    std::sort(triples.begin(), triples.end(),
              [](const TripleCandidate& a, const TripleCandidate& b) {
                  return a.frequency > b.frequency;
              });

    std::size_t kept = std::min(triples.size(), MAX_LEN2_PATTERNS);
    for (std::size_t i = 0; i < kept; ++i) {
        const auto& labels = triples[i].labels;

        std::vector<std::vector<int>> edge_label_variants;
        if (track_edge_labels) {
            auto it = workload_edge_labels.find(labels);
            if (it != workload_edge_labels.end()) {
                for (auto& [first, second] : it->second)
                    edge_label_variants.push_back({first, second});
            }
        }
        if (edge_label_variants.empty())
            edge_label_variants.push_back({});

        for (const auto& variant : edge_label_variants) {
            if (data_graph_undirected) {
                length2_keys.insert({{labels[0], labels[1], labels[2]},
                                 {true, true}, variant});
            } else {
                for (int d1 = 0; d1 < 2; ++d1)
                    for (int d2 = 0; d2 < 2; ++d2)
                        length2_keys.insert({{labels[0], labels[1], labels[2]},
                                         {d1 == 1, d2 == 1}, variant});
            }
        }
    }

    patterns.reserve(len1_patterns.size() + length2_keys.size());
    patterns = std::move(len1_patterns);
    for (auto& key : length2_keys) {
        PathPattern pattern;
        pattern.vertex_labels = key.vertex_labels;
        pattern.edge_directions = key.edge_directions;
        pattern.edge_labels = key.edge_labels;
        patterns.push_back(std::move(pattern));
    }
    return patterns;
}

PathStatistics compute_path_statistics(
    const DataGraph& graph,
    const std::vector<PathPattern>& patterns,
    const std::vector<std::vector<int>>& group_vertices,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    int threads) {

    GroupPairCounts path_counts;
    path_counts.num_groups = num_groups;
    GroupPairCounts closed_counts;
    closed_counts.num_groups = num_groups;
    SourceCountMap source_counts;

    std::mutex path_mutex;
    std::mutex source_mutex;
    std::mutex closed_mutex;

    const bool has_length2 = std::any_of(patterns.begin(), patterns.end(),
        [](const PathPattern& p) { return p.length() > 1; });
    const bool collect_edge_closures = has_length2 && graph.vertex_count() <= CLOSURE_MAX_V;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
    for (std::size_t pattern_index = 0; pattern_index < patterns.size(); ++pattern_index) {
        const auto& pattern = patterns[pattern_index];

        std::vector<bool> edge_directions = pattern.edge_directions;
        if (edge_directions.empty()) edge_directions.resize(pattern.length(), true);
        std::string pattern_code = build_directed_pattern_code(
            pattern.vertex_labels, edge_directions, pattern.edge_labels);
        std::string reverse_code = reverse_directed_pattern_code(pattern_code);

        std::vector<std::vector<std::uint64_t>> group_pair_counts(
            num_groups, std::vector<std::uint64_t>(num_groups, 0));
        std::unordered_map<std::string,
            std::vector<std::vector<std::uint64_t>>> local_closed_counts;
        // Only edge patterns keep per-source counts.

        std::unordered_map<int, std::uint64_t> source_totals;
        std::vector<std::unordered_map<int, std::uint64_t>> local_source_counts(
            num_groups * num_groups);

        if (pattern.length() == 2) {
            group_pair_counts = count_length2_matches(graph, pattern, vertex_group, num_groups);
            count_length2_closures(graph, pattern, pattern_code, vertex_group,
                                   num_groups, local_closed_counts);
        } else {
            for (GroupId source_group = 0; source_group < num_groups; ++source_group) {
                for (int vertex : group_vertices[source_group]) {
                    if (graph.vertex_labels()[vertex] != pattern.vertex_labels[0]) continue;

                    std::vector<ClosureEndpoint> closure_endpoints;
                    auto target_counts = count_matches_by_target_group(
                        graph, vertex, pattern, vertex_group, num_groups,
                        collect_edge_closures ? &closure_endpoints : nullptr);

                    for (const auto& endpoint : closure_endpoints) {
                        std::string closed_code = closed_pattern_code(
                            pattern_code, endpoint.back_label, endpoint.back_dir);
                        auto& matrix = local_closed_counts[closed_code];
                        if (matrix.empty())
                            matrix.assign(num_groups, std::vector<std::uint64_t>(num_groups, 0));
                        matrix[source_group][endpoint.target_group] += 1;
                    }

                    std::uint64_t vertex_total = 0;
                    for (GroupId target_group = 0; target_group < num_groups; ++target_group) {
                        std::uint64_t count = target_counts[target_group];
                        if (count == 0) continue;
                        group_pair_counts[source_group][target_group] += count;
                        local_source_counts[source_group * num_groups + target_group][vertex] = count;
                        vertex_total += count;
                    }
                    source_totals[vertex] = vertex_total;
                }
            }
        }

        std::vector<std::vector<std::uint64_t>> reverse_group_pair_counts(
            num_groups, std::vector<std::uint64_t>(num_groups, 0));
        for (GroupId source_group = 0; source_group < num_groups; ++source_group) {
            for (GroupId target_group = 0; target_group < num_groups; ++target_group) {
                reverse_group_pair_counts[target_group][source_group] =
                    group_pair_counts[source_group][target_group];
            }
        }

        {
            std::lock_guard<std::mutex> lock(path_mutex);
            path_counts.counts[pattern_code] = std::move(group_pair_counts);
            path_counts.counts[reverse_code] = std::move(reverse_group_pair_counts);
        }
        {
            std::lock_guard<std::mutex> lock(source_mutex);
            if (!source_totals.empty()) source_counts[pattern_code] = std::move(source_totals);
            for (GroupId source_group = 0; source_group < num_groups; ++source_group) {
                for (GroupId target_group = 0; target_group < num_groups; ++target_group) {
                    auto& counts = local_source_counts[source_group * num_groups + target_group];
                    if (counts.empty()) continue;
                    std::string key = pattern_code + "-out-" +
                                      std::to_string(source_group) + "-" +
                                      std::to_string(target_group);
                    source_counts[key] = std::move(counts);
                }
            }
        }
        if (!local_closed_counts.empty()) {
            std::lock_guard<std::mutex> lock(closed_mutex);
            for (auto& [closed_code, matrix] : local_closed_counts) {
                auto [it, inserted] = closed_counts.counts.try_emplace(closed_code);
                if (inserted) {
                    it->second = std::move(matrix);
                    continue;
                }
                for (GroupId s = 0; s < num_groups; ++s)
                    for (GroupId t = 0; t < num_groups; ++t)
                        it->second[s][t] += matrix[s][t];
            }
        }
    }

    PathStatistics statistics;
    statistics.path_counts = std::move(path_counts);
    statistics.source_counts = std::move(source_counts);
    statistics.closed_counts = std::move(closed_counts);
    return statistics;
}

ReachWeights compute_reach_weights(
    const DataGraph& graph,
    const std::vector<std::vector<int>>& group_vertices,
    const SourceCountMap& source_counts) {

    std::size_t vertex_count = graph.vertex_count();

    std::vector<double> match_totals(vertex_count, 0.0);
    for (const auto& [pattern_code, counts] : source_counts) {
        if (pattern_code.find("-out-") != std::string::npos) continue;
        for (const auto& [v, count] : counts) {
            if (v >= 0 && static_cast<std::size_t>(v) < vertex_count) {
                match_totals[v] += static_cast<double>(count);
            }
        }
    }

    std::vector<double> group_totals(group_vertices.size(), 0.0);
    for (GroupId group = 0; group < group_vertices.size(); ++group) {
        for (int v : group_vertices[group]) {
            group_totals[group] += match_totals[v];
        }
    }

    ReachWeights result;
    for (GroupId group = 0; group < group_vertices.size(); ++group) {
        double total = group_totals[group];
        if (total <= 0.0) continue;
        for (int v : group_vertices[group]) {
            double weight = match_totals[v] / total;
            if (weight > 0.0) {
                result.set(v, weight);
            }
        }
    }

    return result;
}

decltype(SourceRecords::endpoints) collect_endpoint_lists(
    const DataGraph& graph,
    const std::vector<PathPattern>& patterns,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    const SourceRecords& source_records,
    int threads) {

    std::unordered_map<std::string, const PathPattern*> pattern_by_code;
    pattern_by_code.reserve(patterns.size());
    for (const auto& pattern : patterns) {
        std::vector<bool> directions = pattern.edge_directions;
        if (directions.empty()) directions.resize(pattern.length(), true);
        std::string code = wavsc::build_directed_pattern_code(
            pattern.vertex_labels, directions, pattern.edge_labels);
        pattern_by_code.emplace(code, &pattern);
    }

    struct RecordTask {
        std::string pattern_code;
        GroupId source_group;
        GroupId target_group;
        VertexId vertex;
    };
    std::vector<RecordTask> tasks;
    for (const auto& [code, by_source] : source_records.counts) {
        if (pattern_by_code.find(code) == pattern_by_code.end()) continue;
        for (const auto& [source_group, by_target] : by_source) {
            for (const auto& [target_group, by_vertex] : by_target) {
                for (const auto& [vertex, count] : by_vertex) {
                    if (count > 0)
                        tasks.push_back({code, source_group, target_group, vertex});
                }
            }
        }
    }

    std::sort(tasks.begin(), tasks.end(),
        [](const RecordTask& a, const RecordTask& b) {
            if (a.pattern_code != b.pattern_code) return a.pattern_code < b.pattern_code;
            if (a.source_group != b.source_group) return a.source_group < b.source_group;
            if (a.target_group != b.target_group) return a.target_group < b.target_group;
            return a.vertex < b.vertex;
        });

    decltype(SourceRecords::endpoints) endpoints;

    std::vector<std::vector<VertexId>> task_results(tasks.size());

    std::vector<std::thread> workers;
    std::atomic<std::size_t> next_task{0};

    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                std::size_t i = next_task.fetch_add(1);
                if (i >= tasks.size()) break;
                const auto& task = tasks[i];
                auto pattern_it = pattern_by_code.find(task.pattern_code);
                if (pattern_it == pattern_by_code.end()) continue;

                std::unordered_map<GroupId, std::vector<VertexId>> endpoints_by_group;
                count_matches_by_target_group(
                    graph, task.vertex, *pattern_it->second,
                    vertex_group, num_groups,
                    nullptr, &endpoints_by_group);

                auto found = endpoints_by_group.find(task.target_group);
                if (found != endpoints_by_group.end() && !found->second.empty()) {
                    task_results[i] = std::move(found->second);
                }
            }
        });
    }
    for (auto& worker : workers) worker.join();

    for (std::size_t i = 0; i < tasks.size(); ++i) {
        if (task_results[i].empty()) continue;
        const auto& task = tasks[i];
        endpoints[task.pattern_code][task.source_group]
                           [task.target_group][task.vertex] = std::move(task_results[i]);
    }

    return endpoints;
}

}
