#include "builder_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace wavsc {

namespace {

using Groups = std::vector<std::vector<int>>;
using Matrix = std::vector<std::vector<double>>;

struct NeighborCountStats {
    int vertex_count{0};
    int capacity{0};

    double max_spread{0.0};
    Matrix neighbor_counts;
    Matrix upper;
    Matrix lower;

    Matrix scores;
};

struct SplitCandidate {
    int source_group{-1};
    int target_group{-1};

    double threshold{0.0};
    double max_spread{0.0};
    bool valid{false};
};

Groups groups_from_colors(const std::vector<Color>& colors) {
    std::map<Color, std::vector<int>> buckets;
    for (int vertex = 0; vertex < static_cast<int>(colors.size()); ++vertex) {
        buckets[colors[vertex]].push_back(vertex);
    }
    Groups groups;
    groups.reserve(buckets.size());
    for (auto& entry : buckets) {
        if (!entry.second.empty()) {
            groups.push_back(std::move(entry.second));
        }
    }
    return groups;
}

std::vector<int> group_of_vertices(std::size_t vertex_count, const Groups& groups) {
    std::vector<int> group_of(vertex_count, -1);
    for (std::size_t group = 0; group < groups.size(); ++group) {
        for (int vertex : groups[group]) {
            if (vertex >= 0 && static_cast<std::size_t>(vertex) < vertex_count) {
                group_of[vertex] = static_cast<int>(group);
            }
        }
    }
    return group_of;
}

constexpr int kInitialStatsCapacity = 128;

NeighborCountStats make_stats(int vertex_count, int suggested_capacity) {
    NeighborCountStats stats;
    stats.vertex_count = vertex_count;
    stats.capacity = std::max(1, suggested_capacity);
    stats.neighbor_counts.assign(vertex_count, std::vector<double>(stats.capacity, 0.0));
    stats.upper.assign(stats.capacity, std::vector<double>(stats.capacity, 0.0));
    stats.lower.assign(
        stats.capacity,
        std::vector<double>(stats.capacity, std::numeric_limits<double>::infinity()));
    stats.scores.assign(stats.capacity, std::vector<double>(stats.capacity, 0.0));
    stats.max_spread = 0.0;
    return stats;
}

void ensure_capacity(NeighborCountStats& stats, int required_columns) {
    if (required_columns <= stats.capacity) {
        return;
    }
    int new_capacity = stats.capacity;
    if (new_capacity == 0) {
        new_capacity = 1;
    }
    while (new_capacity < required_columns) {
        new_capacity *= 2;
    }
    for (auto& row : stats.neighbor_counts) {
        row.resize(new_capacity, 0.0);
    }
    auto resize_square_matrix = [&](Matrix& matrix, double fill_value) {
        matrix.resize(new_capacity);
        for (auto& row : matrix) {
            row.resize(new_capacity, fill_value);
        }
    };
    resize_square_matrix(stats.upper, 0.0);
    resize_square_matrix(stats.lower, std::numeric_limits<double>::infinity());
    resize_square_matrix(stats.scores, 0.0);
    stats.capacity = new_capacity;
}

void count_neighbors(
    NeighborCountStats& stats,
    const std::vector<std::vector<LabeledEdge>>& adjacency,
    const std::vector<int>& group_of,
    int group_count) {

    for (int vertex = 0; vertex < stats.vertex_count; ++vertex) {
        auto& row = stats.neighbor_counts[vertex];
        std::fill(row.begin(), row.begin() + group_count, 0.0);
        std::unordered_set<int> seen_neighbors;
        seen_neighbors.reserve(adjacency[vertex].size());
        for (const auto& edge : adjacency[vertex]) {
            int neighbor = edge.to;
            if (neighbor < 0 || neighbor >= static_cast<int>(group_of.size())) {
                continue;
            }
            if (!seen_neighbors.insert(neighbor).second) {
                continue;
            }
            int group = group_of[neighbor];
            if (group >= 0 && group < group_count) {
                row[group] += 1.0;
            }
        }
    }
}

void update_row(
    NeighborCountStats& stats,
    const Groups& groups,
    int row,
    int group_count,
    const Matrix& pair_weights) {

    if (row < 0 || row >= group_count) {
        return;
    }
    for (int j = 0; j < group_count; ++j) {
        double upper = 0.0;
        double lower = std::numeric_limits<double>::infinity();
        for (int vertex : groups[row]) {
            if (vertex < 0 || vertex >= stats.vertex_count) {
                continue;
            }
            double value = stats.neighbor_counts[vertex][j];
            if (value > upper) {
                upper = value;
            }
            if (value < lower) {
                lower = value;
            }
        }
        if (!std::isfinite(lower)) {
            lower = 0.0;
        }
        stats.upper[row][j] = upper;
        stats.lower[row][j] = lower;
        stats.scores[row][j] = (upper - lower) * pair_weights[row][j];
    }
}

double max_spread(const NeighborCountStats& stats, int group_count) {
    double result = 0.0;
    for (int i = 0; i < group_count; ++i) {
        for (int j = 0; j < group_count; ++j) {
            double spread = stats.upper[i][j] - stats.lower[i][j];
            if (spread > result) {
                result = spread;
            }
        }
    }
    return result;
}

void update_stats(
    NeighborCountStats& stats,
    const std::vector<std::vector<LabeledEdge>>& adjacency,
    const Groups& groups,
    const std::vector<int>& group_of,
    const Matrix& pair_weights) {

    const int group_count = static_cast<int>(groups.size());
    ensure_capacity(stats, group_count);
    count_neighbors(stats, adjacency, group_of, group_count);
    for (int i = 0; i < group_count; ++i) {
        update_row(stats, groups, i, group_count, pair_weights);
    }
    stats.max_spread = max_spread(stats, group_count);
}

SplitCandidate pick_split(const NeighborCountStats& stats, const Groups& groups, int group_count) {
    SplitCandidate split;
    if (group_count == 0) {
        return split;
    }
    split.valid = true;
    split.max_spread = stats.max_spread;

    double best_score = -std::numeric_limits<double>::infinity();
    int best_i = -1;
    int best_j = -1;

    for (int j = 0; j < group_count; ++j) {
        for (int i = 0; i < group_count; ++i) {
            double score = stats.scores[i][j];
            if (score > best_score ||
                (score == best_score && (best_j < 0 || j < best_j || (j == best_j && i < best_i)))) {
                best_score = score;
                best_i = i;
                best_j = j;
            }
        }
    }
    split.source_group = best_i;
    split.target_group = best_j;

    if (split.source_group >= 0) {
        const auto& vertices = groups[split.source_group];
        if (!vertices.empty()) {
            double sum = 0.0;
            for (int vertex : vertices) {
                if (vertex < 0 || vertex >= stats.vertex_count) {
                    continue;
                }
                if (split.target_group >= 0 && split.target_group < stats.capacity) {
                    sum += stats.neighbor_counts[vertex][split.target_group];
                }
            }
            split.threshold = sum / static_cast<double>(vertices.size());
        }
    }

    return split;
}

bool split_group(
    Groups& groups,
    int source_group,
    int target_group,
    double threshold,
    const NeighborCountStats& stats) {

    if (source_group < 0 ||
        source_group >= static_cast<int>(groups.size()) ||
        target_group < 0 ||
        target_group >= stats.capacity) {
        return false;
    }

    auto& vertices = groups[source_group];
    if (vertices.size() <= 1) {
        return false;
    }

    std::vector<int> retained;
    std::vector<int> ejected;
    retained.reserve(vertices.size());
    ejected.reserve(vertices.size());

    for (int vertex : vertices) {
        if (vertex < 0 || vertex >= stats.vertex_count) {
            continue;
        }
        if (stats.neighbor_counts[vertex][target_group] > threshold) {
            ejected.push_back(vertex);
        } else {
            retained.push_back(vertex);
        }
    }

    if (retained.empty() || ejected.empty()) {
        return false;
    }

    vertices.swap(retained);
    groups.push_back(std::move(ejected));
    return true;
}

Matrix size_weights(const Groups& groups) {
    std::vector<double> sizes;
    sizes.reserve(groups.size());
    for (const auto& group : groups) sizes.push_back(static_cast<double>(group.size()));
    return Matrix(groups.size(), sizes);
}

class LabelPairWeights {
public:
    LabelPairWeights(const DataGraph& graph, const LabelPairFrequencies& frequencies)
        : vertex_labels_(graph.vertex_labels()) {
        for (int label : vertex_labels_) {
            index_.emplace(label, static_cast<int>(index_.size()));
        }
        frequency_.assign(index_.size(), std::vector<double>(index_.size(), 0.0));
        for (const auto& [pair, frequency] : frequencies) {
            auto from = index_.find(pair.first);
            auto to = index_.find(pair.second);
            if (from != index_.end() && to != index_.end()) {
                frequency_[from->second][to->second] = frequency;
            }
        }
    }

    [[nodiscard]] Matrix weights(const Groups& groups, bool reverse) const {
        const std::size_t label_count = index_.size();
        Matrix shares(groups.size(), std::vector<double>(label_count, 0.0));
        for (std::size_t group = 0; group < groups.size(); ++group) {
            if (groups[group].empty()) continue;
            const double share = 1.0 / static_cast<double>(groups[group].size());
            for (int vertex : groups[group]) {
                shares[group][index_.at(vertex_labels_[vertex])] += share;
            }
        }

        Matrix weights(groups.size(), std::vector<double>(groups.size(), 0.0));
        std::vector<double> toward(label_count);
        for (std::size_t i = 0; i < groups.size(); ++i) {

            std::fill(toward.begin(), toward.end(), 0.0);
            for (std::size_t a = 0; a < label_count; ++a) {
                if (shares[i][a] == 0.0) continue;
                for (std::size_t b = 0; b < label_count; ++b) {
                    toward[b] += shares[i][a] * (reverse ? frequency_[b][a] : frequency_[a][b]);
                }
            }
            for (std::size_t j = 0; j < groups.size(); ++j) {
                double weight = 0.0;
                for (std::size_t b = 0; b < label_count; ++b) {
                    weight += toward[b] * shares[j][b];
                }
                weights[i][j] = weight;
            }
        }
        return weights;
    }

private:
    const std::vector<int>& vertex_labels_;

    std::unordered_map<int, int> index_;
    Matrix frequency_;
};

std::vector<Color> split_quasi_stable(
    const DataGraph& graph,
    std::vector<Color> colors,
    int added_groups,
    const LabelPairFrequencies* label_pair_frequencies = nullptr) {

    const int vertex_count = static_cast<int>(graph.vertex_count());
    if (vertex_count == 0) {
        return colors;
    }

    if (static_cast<int>(colors.size()) != vertex_count) {
        colors.assign(vertex_count, 0);
    }

    auto groups = groups_from_colors(colors);
    if (groups.empty()) {
        groups.emplace_back();
        groups.back().reserve(vertex_count);
        for (int vertex = 0; vertex < vertex_count; ++vertex) {
            groups.back().push_back(vertex);
        }
    }

    int target_groups = static_cast<int>(groups.size()) + std::max(0, added_groups);
    target_groups = std::max(target_groups, 1);

    std::optional<LabelPairWeights> label_pair_weights;
    if (label_pair_frequencies) label_pair_weights.emplace(graph, *label_pair_frequencies);

    auto pair_weights = [&](bool reverse) {
        return label_pair_weights ? label_pair_weights->weights(groups, reverse)
                                  : size_weights(groups);
    };

    auto group_of = group_of_vertices(graph.vertex_count(), groups);

    const int initial_capacity = std::min(std::max(target_groups, 1), kInitialStatsCapacity);
    NeighborCountStats out_stats = make_stats(vertex_count, initial_capacity);
    NeighborCountStats in_stats = make_stats(vertex_count, initial_capacity);

    update_stats(out_stats, graph.adjacency(), groups, group_of, pair_weights(false));
    update_stats(in_stats, graph.reverse_adjacency(), groups, group_of, pair_weights(true));

    while (static_cast<int>(groups.size()) < target_groups) {
        if (static_cast<int>(groups.size()) >= out_stats.capacity) {
            ensure_capacity(out_stats, out_stats.capacity * 2);
        }
        if (static_cast<int>(groups.size()) >= in_stats.capacity) {
            ensure_capacity(in_stats, in_stats.capacity * 2);
        }
        const int group_count = static_cast<int>(groups.size());
        auto out_split = pick_split(out_stats, groups, group_count);
        auto in_split = pick_split(in_stats, groups, group_count);

        const bool out_stable = !out_split.valid || out_split.max_spread <= 0.0;
        const bool in_stable = !in_split.valid || in_split.max_spread <= 0.0;
        if (out_stable && in_stable) {
            break;
        }

        const bool use_out = !out_stable && (in_stable || out_split.max_spread >= in_split.max_spread);
        const SplitCandidate& split = use_out ? out_split : in_split;
        if (!split_group(groups, split.source_group, split.target_group, split.threshold,
                         use_out ? out_stats : in_stats)) {
            break;
        }

        group_of = group_of_vertices(graph.vertex_count(), groups);
        update_stats(out_stats, graph.adjacency(), groups, group_of, pair_weights(false));
        update_stats(in_stats, graph.reverse_adjacency(), groups, group_of, pair_weights(true));
    }

    std::vector<Color> result(vertex_count, 0);
    for (std::size_t group = 0; group < groups.size(); ++group) {
        for (int vertex : groups[group]) {
            if (vertex >= 0 && vertex < vertex_count) {
                result[vertex] = static_cast<Color>(group);
            }
        }
    }
    return result;
}

std::vector<Color> colors_from_one(std::vector<Color> colors) {
    if (std::find(colors.begin(), colors.end(), 0) != colors.end()) {
        for (auto& color : colors) {
            ++color;
        }
    }
    return colors;
}

std::vector<std::vector<int>> vertices_by_color(const std::vector<Color>& colors) {
    int max_color = -1;
    for (Color color : colors) {
        max_color = std::max(max_color, static_cast<int>(color));
    }
    if (max_color < 0) {
        return {};
    }
    std::vector<std::vector<int>> groups(static_cast<std::size_t>(max_color + 1));
    for (int vertex = 0; vertex < static_cast<int>(colors.size()); ++vertex) {
        int color = static_cast<int>(colors[vertex]);
        if (color < 0) {
            continue;
        }
        groups[static_cast<std::size_t>(color)].push_back(vertex);
    }
    return groups;
}

std::vector<Color> colors_of_groups(std::size_t vertex_count, const Groups& groups) {
    std::vector<Color> result(vertex_count, 0);
    for (std::size_t color = 0; color < groups.size(); ++color) {
        for (int vertex : groups[color]) {
            result[vertex] = static_cast<Color>(color);
        }
    }
    return result;
}

std::vector<Color> split_by_degree(
    const DataGraph& graph,
    const std::vector<Color>& colors,
    int added_groups) {

    if (graph.vertex_count() == 0 || added_groups <= 0) {
        return colors;
    }
    std::vector<Color> current = colors_from_one(colors);
    auto groups = vertices_by_color(current);
    if (groups.empty()) {
        return current;
    }

    std::vector<int> degrees(graph.vertex_count(), 0);
    for (int vertex = 0; vertex < static_cast<int>(graph.vertex_count()); ++vertex) {
        degrees[vertex] = static_cast<int>(graph.adjacency()[vertex].size() +
                                           graph.reverse_adjacency()[vertex].size());
    }

    auto degree_deviation = [&](int group) {
        const auto& vertices = groups[group];
        if (vertices.empty()) {
            return std::pair<double, double>(-1.0, 0.0);
        }
        std::vector<double> values;
        values.reserve(vertices.size());
        for (int vertex : vertices) {
            values.push_back(static_cast<double>(degrees[vertex]));
        }
        double mean = std::accumulate(values.begin(), values.end(), 0.0) /
                      static_cast<double>(values.size());
        double deviation = 0.0;
        for (double value : values) {
            double diff = value - mean;
            deviation += diff * diff;
        }
        return std::pair<double, double>(deviation, mean);
    };

    std::vector<std::pair<double, double>> deviations(groups.size());
    for (std::size_t group = 0; group < groups.size(); ++group) {
        deviations[group] = degree_deviation(static_cast<int>(group));
    }

    int existing = static_cast<int>(groups.size()) - 1;
    int next = existing + 1;
    while (next < existing + added_groups) {
        int split = 1;
        double max_deviation = -1.0;
        double split_mean = 0.0;
        for (int group = 1; group < next; ++group) {
            if (group >= static_cast<int>(deviations.size())) {
                continue;
            }
            if (deviations[group].first > max_deviation) {
                max_deviation = deviations[group].first;
                split = group;
                split_mean = deviations[group].second;
            }
        }

        std::vector<int> members = groups[split];
        groups[split].clear();
        groups.push_back({});
        for (int vertex : members) {
            if (static_cast<double>(degrees[vertex]) <= split_mean) {
                groups[next].push_back(vertex);
            } else {
                groups[split].push_back(vertex);
            }
        }
        if (groups[next].empty()) {
            break;
        }
        if (split >= static_cast<int>(deviations.size())) {
            deviations.resize(groups.size(), {0.0, 0.0});
        }
        deviations[split] = degree_deviation(split);
        deviations.push_back(degree_deviation(next));
        ++next;
    }

    return colors_of_groups(graph.vertex_count(), groups);
}

std::vector<Color> split_by_label(
    const DataGraph& graph,
    const std::vector<Color>& colors,
    int added_groups) {

    if (graph.vertex_count() == 0 || added_groups <= 0) {
        return colors;
    }

    std::vector<Color> current = colors_from_one(colors);
    auto groups = vertices_by_color(current);
    if (groups.empty()) {
        return current;
    }

    auto most_even_label = [&](int group) {
        const auto& vertices = groups[group];
        if (vertices.empty()) {
            return std::pair<double, int>(1.0, -1);
        }
        std::unordered_map<int, int> label_counts;
        std::vector<int> label_order;
        for (int vertex : vertices) {
            int label = graph.vertex_labels()[vertex];
            auto it = label_counts.find(label);
            if (it == label_counts.end()) {
                label_counts[label] = 1;
                label_order.push_back(label);
            } else {
                ++it->second;
            }
        }
        double best_imbalance = 1.0;
        int best_label = -1;
        const double size = static_cast<double>(vertices.size());
        for (int label : label_order) {
            double share = static_cast<double>(label_counts[label]) / size;
            double imbalance = std::abs(share - 0.5);
            if (imbalance < best_imbalance) {
                best_imbalance = imbalance;
                best_label = label;
            }
        }
        return std::pair<double, int>(best_imbalance, best_label);
    };

    std::vector<std::pair<double, int>> candidates(groups.size());
    for (std::size_t group = 0; group < groups.size(); ++group) {
        candidates[group] = most_even_label(static_cast<int>(group));
    }

    int existing = static_cast<int>(groups.size()) - 1;
    int next = existing + 1;
    while (next < existing + added_groups) {
        int split = 1;
        int split_label = -1;
        double best_score = std::numeric_limits<double>::infinity();
        for (int group = 1; group < next; ++group) {
            if (group >= static_cast<int>(candidates.size())) {
                continue;
            }
            double imbalance = candidates[group].first;
            int label = candidates[group].second;
            double score = (0.5 - imbalance) * static_cast<double>(groups[group].size());
            if (score < best_score) {
                best_score = score;
                split = group;
                split_label = label;
            }
        }

        std::vector<int> members = groups[split];
        groups[split].clear();
        groups.push_back({});
        for (int vertex : members) {
            if (graph.vertex_labels()[vertex] == split_label) {
                groups[next].push_back(vertex);
            } else {
                groups[split].push_back(vertex);
            }
        }
        if (groups[next].empty()) {
            groups.pop_back();
            break;
        }

        if (split >= static_cast<int>(candidates.size())) {
            candidates.resize(groups.size(), {1.0, -1});
        }
        candidates[split] = most_even_label(split);
        candidates.push_back(most_even_label(next));
        ++next;
    }

    return colors_of_groups(graph.vertex_count(), groups);
}

std::vector<Color> split_by_neighbor_labels(
    const DataGraph& graph,
    const std::vector<Color>& colors,
    int added_groups) {

    if (graph.vertex_count() == 0 || added_groups <= 0) {
        return colors;
    }

    std::vector<Color> current = colors_from_one(colors);
    auto groups = vertices_by_color(current);
    if (groups.empty()) {
        return current;
    }

    std::vector<std::unordered_map<int, int>> neighbor_label_counts(graph.vertex_count());
    std::vector<std::vector<int>> neighbor_label_order(graph.vertex_count());
    for (int vertex = 0; vertex < static_cast<int>(graph.vertex_count()); ++vertex) {
        std::unordered_set<int> neighbors_seen;
        std::vector<int> neighbors;
        for (const auto& edge : graph.adjacency()[vertex]) {
            if (neighbors_seen.insert(edge.to).second) {
                neighbors.push_back(edge.to);
            }
        }
        for (const auto& edge : graph.reverse_adjacency()[vertex]) {
            if (neighbors_seen.insert(edge.to).second) {
                neighbors.push_back(edge.to);
            }
        }
        for (int neighbor : neighbors) {
            int label = graph.vertex_labels()[neighbor];
            auto& counts = neighbor_label_counts[vertex];
            auto it = counts.find(label);
            if (it == counts.end()) {
                counts[label] = 1;
                neighbor_label_order[vertex].push_back(label);
            } else {
                ++it->second;
            }
        }
    }

    auto most_deviating_label = [&](int group) {
        const auto& vertices = groups[group];
        if (vertices.empty()) {
            return std::tuple<double, int, double>(-1.0, -1, 0.0);
        }
        std::unordered_map<int, std::unordered_set<int>> distinct_counts;
        std::unordered_map<int, int> vertices_with_label;
        std::vector<int> label_order;
        for (int vertex : vertices) {
            for (int label : neighbor_label_order[vertex]) {
                int count = neighbor_label_counts[vertex][label];
                auto it = distinct_counts.find(label);
                if (it == distinct_counts.end()) {
                    distinct_counts[label] = {};
                    vertices_with_label[label] = 0;
                    label_order.push_back(label);
                }
                distinct_counts[label].insert(count);
                ++vertices_with_label[label];
            }
        }
        double max_deviation = -1.0;
        int split_label = -1;
        double split_mean = 0.0;
        for (int label : label_order) {
            auto& counts = distinct_counts[label];
            if (vertices_with_label[label] < static_cast<int>(vertices.size())) {
                counts.insert(0);
            }
            if (counts.empty()) {
                continue;
            }
            double mean = 0.0;
            for (int count : counts) {
                mean += static_cast<double>(count);
            }
            mean /= static_cast<double>(counts.size());
            double deviation = 0.0;
            for (int count : counts) {
                double diff = static_cast<double>(count) - mean;
                deviation += diff * diff;
            }
            if (deviation > max_deviation) {
                max_deviation = deviation;
                split_label = label;
                split_mean = mean;
            }
        }
        return std::tuple<double, int, double>(max_deviation, split_label, split_mean);
    };

    std::vector<std::tuple<double, int, double>> candidates(groups.size());
    for (std::size_t group = 0; group < groups.size(); ++group) {
        candidates[group] = most_deviating_label(static_cast<int>(group));
    }

    int existing = static_cast<int>(groups.size()) - 1;
    int next = existing + 1;
    while (next < existing + added_groups) {
        int split = 1;
        int split_label = -1;
        double split_mean = 0.0;
        double max_deviation = -1.0;
        for (int group = 1; group < next; ++group) {
            if (group >= static_cast<int>(candidates.size())) {
                continue;
            }
            auto [deviation, label, mean] = candidates[group];
            if (deviation > max_deviation) {
                max_deviation = deviation;
                split = group;
                split_label = label;
                split_mean = mean;
            }
        }

        std::vector<int> members = groups[split];
        groups[split].clear();
        groups.push_back({});
        for (int vertex : members) {
            int count = 0;
            auto it = neighbor_label_counts[vertex].find(split_label);
            if (it != neighbor_label_counts[vertex].end()) {
                count = it->second;
            }
            if (static_cast<double>(count) <= split_mean) {
                groups[next].push_back(vertex);
            } else {
                groups[split].push_back(vertex);
            }
        }
        if (groups[next].empty()) {
            groups.pop_back();
            break;
        }

        if (split >= static_cast<int>(candidates.size())) {
            candidates.resize(groups.size(), {0.0, -1, 0.0});
        }
        candidates[split] = most_deviating_label(split);
        candidates.push_back(most_deviating_label(next));
        ++next;
    }

    return colors_of_groups(graph.vertex_count(), groups);
}

}

LabelPairFrequencies workload_label_pair_frequencies(const Workload& workload, bool undirected) {
    LabelPairFrequencies frequencies;
    for (const auto& entry : workload.queries) {
        const QueryGraph& query = entry.query;
        for (std::size_t u = 0; u < query.vertex_count(); ++u) {
            for (const auto& edge : query.adjacency()[u]) {
                int from = query.vertex_labels()[u];
                int to = query.vertex_labels()[edge.to];
                if (from < 0 || to < 0) continue;
                frequencies[{from, to}] += entry.frequency;
                if (undirected) frequencies[{to, from}] += entry.frequency;
            }
        }
    }
    double total = 0.0;
    for (const auto& [pair, frequency] : frequencies) total += frequency;
    if (total > 0.0) {
        for (auto& [pair, frequency] : frequencies) frequency /= total;
    }
    return frequencies;
}

std::vector<Color> assign_vertex_groups(const DataGraph& graph, const GroupingParams& params) {
    std::vector<Color> colors(graph.vertex_count(), 1);
    for (const auto& step : params.scheme) {
        switch (step.method) {
            case GroupingMethod::QuasiStable:
                colors = split_quasi_stable(graph, colors, step.added_groups);
                break;
            case GroupingMethod::WorkloadQuasiStable:
                colors = split_quasi_stable(graph, colors, step.added_groups,
                                            &params.label_pair_frequencies);
                break;
            case GroupingMethod::Degree:
                colors = split_by_degree(graph, colors, step.added_groups);
                break;
            case GroupingMethod::NeighborNodeLabels:
                colors = split_by_neighbor_labels(graph, colors, step.added_groups);
                break;
            case GroupingMethod::NodeLabels:
                colors = split_by_label(graph, colors, step.added_groups);
                break;
        }
    }
    return colors_from_one(colors);
}

}
