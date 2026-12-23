#include "estimator_internal.hpp"

#include <cmath>

namespace wavsc {

namespace {

std::uint64_t label_pair_count(const Summary& summary, int a, int b) {
    return summary.get_label_pair_edges(a, b) + summary.get_label_pair_edges(b, a);
}

}

bool EstimatorImpl::has_path_counts(const std::string& pattern_code) const {
    const auto& counts = summary_.path_counts.counts;
    if (counts.count(pattern_code)) return true;
    std::string flipped = flip_arrow_direction(pattern_code);
    if (counts.count(flipped)) return true;
    if (counts.count(reverse_directed_pattern_code(pattern_code))) return true;
    return counts.count(reverse_directed_pattern_code(flipped)) > 0;
}

bool EstimatorImpl::describes_group(const CompactDistribution& dist, GroupId group, int label) const {
    if (dist.group != kNoGroup)
        return dist.group == group && (dist.label < 0 || label < 0 || dist.label == label);
    if (dist.exact_weights.empty()) return false;
    VertexId v = dist.exact_weights.begin()->first;
    return v >= 0 && static_cast<std::size_t>(v) < summary_.vertex_group.size()
        && summary_.vertex_group[v] == group;
}

double EstimatorImpl::atomic_flow_from_counts(const AtomicTransition& edge,
                                              const CompactDistribution& source_dist,
                                              int depth) const {
    const GroupId source_group = edge.source_group;
    if (source_group >= summary_.group_vertices.size()) return 0.0;
    const std::size_t group_size = summary_.group_vertices[source_group].size();
    if (group_size == 0) return 0.0;

    auto [labels, directions, edge_labels] = parse_directed_pattern_code(edge.pattern_code);
    const int source_label = labels.empty() ? -1 : labels.front();
    const int target_label = labels.empty() ? -1 : labels.back();

    std::uint64_t total = summary_.path_counts.get(edge.pattern_code, source_group, edge.target_group);
    if (total == 0)
        total = summary_.path_counts.get(flip_arrow_direction(edge.pattern_code), source_group, edge.target_group);
    if (total == 0)
        total = summary_.path_counts.get(reverse_directed_pattern_code(edge.pattern_code),
                                         edge.target_group, source_group);
    if (total == 0) {
        if (has_path_counts(edge.pattern_code)) {
            total = 1;
        } else if (!summary_.label_pair_edge_counts.empty() && source_label >= 0 && target_label >= 0) {

            std::uint64_t label_total = label_pair_count(summary_, source_label, target_label);
            if (label_total > 0) {
                std::size_t num_groups = summary_.group_vertices.size();
                double per_pair = static_cast<double>(label_total)
                                / static_cast<double>(num_groups * num_groups);
                total = std::max(static_cast<std::uint64_t>(1),
                                 static_cast<std::uint64_t>(std::ceil(per_pair)));
            }
        }
    }

    const bool matches = describes_group(source_dist, source_group, source_label);

    std::size_t effective_size = group_size;
    if (source_label >= 0) {
        std::size_t count = summary_.group_label_count(source_group, source_label);
        if (count > 0) effective_size = count;
    }
    const double uniform = 1.0 / static_cast<double>(std::max(effective_size, std::size_t{1}));
    const bool use_distribution = matches && source_dist.total_weight > 0
        && !source_dist.is_uniform && depth < kMaterializationDepth;
    const double distribution_residual = use_distribution ? source_dist.default_probability() : 0.0;
    const double residual_probability = use_distribution ? distribution_residual : uniform;

    std::unordered_map<VertexId, std::uint64_t> exact_counts;
    double exact_total = 0.0;
    if (const auto* records = summary_.source_records.source_counts(
            edge.pattern_code, source_group, edge.target_group)) {
        for (const auto& [v, count] : *records) {
            if (static_cast<std::size_t>(v) < summary_.vertex_group.size()
                && summary_.vertex_group[v] == source_group) {
                exact_counts[v] = count;
                exact_total += static_cast<double>(count);
            }
        }
    }

    double remaining = static_cast<double>(total) - exact_total;
    if (remaining < 0) remaining = 0;
    std::size_t residual_sources = effective_size > exact_counts.size()
        ? effective_size - exact_counts.size() : 0;
    double residual_average = residual_sources > 0
        ? remaining / static_cast<double>(residual_sources) : 0.0;
    if (exact_counts.empty())
        residual_average = static_cast<double>(total) / static_cast<double>(effective_size);

    double flow = 0.0;
    std::unordered_set<VertexId> covered;
    if (matches) {
        for (const auto& [v, weight] : source_dist.exact_weights) {
            if (v < 0) continue;
            if (static_cast<std::size_t>(v) < summary_.vertex_group.size()
                && summary_.vertex_group[v] != source_group) continue;
            if (source_label >= 0 && static_cast<std::size_t>(v) < summary_.vertex_labels.size()
                && summary_.vertex_labels[v] != source_label) continue;
            covered.insert(v);
            double p = use_distribution ? source_dist.prob_of(v) : residual_probability;
            auto it = exact_counts.find(v);
            if (it != exact_counts.end()) flow += p * static_cast<double>(it->second);
            else flow += p * residual_average;
        }
    }
    for (const auto& [v, count] : exact_counts) {
        if (covered.count(v) > 0) continue;
        flow += residual_probability * static_cast<double>(count);
        covered.insert(v);
    }
    std::size_t uncovered = effective_size > covered.size() ? effective_size - covered.size() : 0;
    if (uncovered > 0 && residual_probability > 0)
        flow += static_cast<double>(uncovered) * residual_probability * residual_average;

    if (use_distribution && effective_size > 0) {
        std::size_t covered_by_distribution = source_dist.exact_weights.size() + source_dist.residual_count;
        if (covered_by_distribution != effective_size && distribution_residual > 1e-15) {
            double probability_sum = 1.0 + static_cast<double>(
                static_cast<std::ptrdiff_t>(effective_size)
                - static_cast<std::ptrdiff_t>(covered_by_distribution)) * distribution_residual;
            if (probability_sum > 1e-6 && std::abs(probability_sum - 1.0) > 1e-9)
                flow /= probability_sum;
        }
    }
    return flow;
}

std::uint64_t EstimatorImpl::residual_edge_count(const AtomicTransition& edge) const {
    const GroupId s = edge.source_group;
    const GroupId t = edge.target_group;
    const std::string flipped = flip_arrow_direction(edge.pattern_code);
    const std::string reversed = reverse_directed_pattern_code(edge.pattern_code);

    std::uint64_t total = summary_.path_counts.get(edge.pattern_code, s, t);
    if (total == 0) total = summary_.path_counts.get(flipped, s, t);
    if (total == 0) total = summary_.path_counts.get(reversed, t, s);
    if (total == 0) total = summary_.path_counts.get(reverse_directed_pattern_code(flipped), t, s);
    if (total > 0) return total;

    if (has_path_counts(edge.pattern_code) && summary_.num_vertices > 0) {
        std::uint64_t source_total = summary_.path_counts.get_source_total(edge.pattern_code, s);
        if (source_total == 0) source_total = summary_.path_counts.get_source_total(flipped, s);
        if (source_total == 0) source_total = summary_.path_counts.get_source_total(reversed, t);
        if (source_total > 0) {
            double smoothed = static_cast<double>(source_total)
                            * static_cast<double>(group_size_or_one(summary_, t))
                            / static_cast<double>(summary_.num_vertices);
            total = std::max(static_cast<std::uint64_t>(1),
                             static_cast<std::uint64_t>(std::ceil(smoothed)));
        }
    }
    if (total == 0 && !summary_.label_pair_edge_counts.empty()) {
        auto [labels, directions, edge_labels] = parse_directed_pattern_code(edge.pattern_code);
        int source_label = labels.empty() ? -1 : labels.front();
        int target_label = labels.empty() ? -1 : labels.back();
        if (source_label >= 0 && target_label >= 0)
            total = label_pair_count(summary_, source_label, target_label);
    }
    return total;
}

CompactDistribution EstimatorImpl::target_distribution_from_counts(const AtomicTransition& edge) const {
    CompactDistribution result;
    const GroupId target_group = edge.target_group;
    const std::size_t group_size = group_size_or_one(summary_, target_group);
    if (group_size == 0) return result;

    auto [labels, directions, edge_labels] = parse_directed_pattern_code(edge.pattern_code);
    const int target_label = labels.empty() ? -1 : labels.back();
    std::size_t target_size = group_size;
    if (target_label >= 0) {
        std::size_t count = summary_.group_label_count(target_group, target_label);
        if (count > 0) target_size = count;
    }

    const std::uint64_t total = residual_edge_count(edge);

    std::unordered_map<VertexId, std::uint64_t> exact_counts;
    if (const auto* records = summary_.source_records.source_counts(
            reverse_directed_pattern_code(edge.pattern_code), target_group, edge.source_group)) {
        for (const auto& [v, count] : *records) {
            bool keep = (v >= 0 && static_cast<std::size_t>(v) < summary_.vertex_group.size()
                         && summary_.vertex_group[v] == target_group && target_label < 0)
                     || (static_cast<std::size_t>(v) < summary_.vertex_labels.size()
                         && summary_.vertex_labels[v] == target_label);
            if (keep) exact_counts[v] = count;
        }
    }

    const double uniform = 1.0 / static_cast<double>(target_size);
    double total_weight = 0.0;
    double exact_total = 0.0;
    for (const auto& [v, count] : exact_counts) {
        exact_total += static_cast<double>(count);
        double weight = uniform * static_cast<double>(count);
        result.exact_weights[v] = weight;
        total_weight += weight;
    }

    double remaining = static_cast<double>(total) - exact_total;
    if (remaining < 0) remaining = 0;
    std::size_t residual_targets = target_size > exact_counts.size() ? target_size - exact_counts.size() : 0;
    double residual_average = residual_targets > 0 ? remaining / static_cast<double>(residual_targets) : 0.0;

    result.residual_count = residual_targets;
    if (residual_targets > 0) {
        result.average = uniform * residual_average;
        total_weight += result.average * static_cast<double>(residual_targets);
    }
    result.total_weight = total_weight;
    result.is_uniform = false;
    result.group = target_group;
    result.label = target_label;
    return result;
}

CompactDistribution EstimatorImpl::source_distribution_from_counts(const AtomicTransition& edge,
                                                                   const CompactDistribution& source_dist) const {
    const GroupId source_group = edge.source_group;
    const std::size_t group_size = group_size_or_one(summary_, source_group);
    if (group_size == 0) return source_dist;

    auto [labels, directions, edge_labels] = parse_directed_pattern_code(edge.pattern_code);
    const int source_label = labels.empty() ? -1 : labels.front();
    std::size_t source_size = group_size;
    if (source_label >= 0) {
        std::size_t count = summary_.group_label_count(source_group, source_label);
        if (count > 0) source_size = count;
    }

    const std::uint64_t total = residual_edge_count(edge);

    std::unordered_map<VertexId, std::uint64_t> exact_counts;
    if (const auto* records = summary_.source_records.source_counts(
            edge.pattern_code, source_group, edge.target_group)) {
        for (const auto& [v, count] : *records) {
            bool keep = (v >= 0 && static_cast<std::size_t>(v) < summary_.vertex_group.size()
                         && summary_.vertex_group[v] == source_group && source_label < 0)
                     || (static_cast<std::size_t>(v) < summary_.vertex_labels.size()
                         && summary_.vertex_labels[v] == source_label);
            if (keep) exact_counts[v] = count;
        }
    }

    const bool matches = describes_group(source_dist, source_group, source_label);
    const double residual_probability = matches ? source_dist.default_probability()
                                                : 1.0 / static_cast<double>(source_size);

    CompactDistribution result;
    double total_weight = 0.0;
    double exact_total = 0.0;
    std::unordered_set<VertexId> covered;
    for (const auto& [v, count] : exact_counts) {
        exact_total += static_cast<double>(count);
        double p = residual_probability;
        if (matches && source_dist.exact_weights.count(v) > 0) p = source_dist.prob_of(v);
        double weight = p * static_cast<double>(count);
        result.exact_weights[v] = weight;
        total_weight += weight;
        covered.insert(v);
    }

    double remaining = static_cast<double>(total) - exact_total;
    if (remaining < 0) remaining = 0;
    std::size_t residual_sources = source_size > exact_counts.size() ? source_size - exact_counts.size() : 0;
    double residual_average = residual_sources > 0 ? remaining / static_cast<double>(residual_sources) : 0.0;

    for (const auto& [v, weight] : source_dist.exact_weights) {
        if (covered.count(v) > 0) continue;
        if (v < 0 || static_cast<std::size_t>(v) >= summary_.vertex_group.size()
            || summary_.vertex_group[v] != source_group) continue;
        if (source_label >= 0 && static_cast<std::size_t>(v) < summary_.vertex_labels.size()
            && summary_.vertex_labels[v] != source_label) continue;
        double w = source_dist.prob_of(v) * residual_average;
        result.exact_weights[v] = w;
        total_weight += w;
        covered.insert(v);
    }

    result.residual_count = source_size > covered.size() ? source_size - covered.size() : 0;
    if (result.residual_count > 0) {
        result.average = residual_probability * residual_average;
        total_weight += result.average * static_cast<double>(result.residual_count);
    }
    result.total_weight = total_weight;
    result.is_uniform = false;
    result.group = source_group;
    result.label = source_label;
    return result;
}

}
