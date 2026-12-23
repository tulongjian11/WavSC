#include "estimator_internal.hpp"

namespace wavsc {

namespace {

std::size_t effective_group_size(const Summary& summary, GroupId group, int label) {
    std::size_t size = (label >= 0) ? summary.group_label_count(group, label) : 0;
    if (size == 0) size = (group < summary.group_vertices.size()) ? summary.group_vertices[group].size() : 1;
    return size;
}

struct ResidualSources {
    std::size_t sources;
    double uniform_probability;
    double average;
};

ResidualSources residual_sources(const Summary& summary, const EndpointLists& endpoints,
                                 GroupId source_group, int source_label, double edge_count) {
    ResidualSources r{};
    r.sources = effective_group_size(summary, source_group, source_label);
    r.uniform_probability = 1.0 / static_cast<double>(r.sources);

    double listed = 0;
    for (const auto& [u, targets] : endpoints) listed += static_cast<double>(targets.size());
    double remaining = edge_count - listed;
    if (remaining < 0) remaining = 0;
    std::size_t unlisted = (r.sources > endpoints.size()) ? r.sources - endpoints.size() : 0;
    r.average = (unlisted > 0) ? remaining / static_cast<double>(unlisted) : 0.0;
    return r;
}

double probability_of(const CompactDistribution* dist, VertexId u, double uniform) {
    return dist ? dist->prob_of(u) : uniform;
}

}

double atomic_flow_bayesian(const Summary& summary, const EndpointLists& endpoints,
                            GroupId source_group, int source_label,
                            const CompactDistribution* source_dist, double edge_count,
                            double* out_average_residual) {
    auto r = residual_sources(summary, endpoints, source_group, source_label, edge_count);

    double listed_flow = 0.0, listed_probability = 0.0;
    for (const auto& [u, targets] : endpoints) {
        double p = probability_of(source_dist, u, r.uniform_probability);
        listed_probability += p;
        listed_flow += p * static_cast<double>(targets.size());
    }
    double residual_probability = std::max(0.0, 1.0 - listed_probability);
    double flow = listed_flow + residual_probability * r.average;

    if (out_average_residual) *out_average_residual = r.average;
    return flow;
}

CompactDistribution source_distribution_bayesian(const Summary& summary, const EndpointLists& endpoints,
                                                 GroupId source_group, int source_label,
                                                 const CompactDistribution* source_dist,
                                                 double average_residual) {
    auto r = residual_sources(summary, endpoints, source_group, source_label, 0);
    double average = (average_residual > 0) ? average_residual : r.average;

    CompactDistribution result;
    result.group = source_group;
    result.is_uniform = false;

    std::unordered_set<VertexId> exact;
    double listed_probability = 0.0;
    for (const auto& [u, targets] : endpoints) {
        double p = probability_of(source_dist, u, r.uniform_probability);
        if (p <= 0.0) continue;
        listed_probability += p;
        exact.insert(u);
        result.exact_weights[u] = p * static_cast<double>(targets.size());
    }

    double other_probability = 0.0;
    if (source_dist) {
        for (const auto& [v, w] : source_dist->exact_weights) {
            if (exact.count(v) || w <= 0) continue;
            double p = source_dist->prob_of(v);
            if (p <= 0) continue;
            other_probability += p;
            result.exact_weights[v] = p * average;
            exact.insert(v);
        }
    }

    double remaining_probability = std::max(0.0, 1.0 - listed_probability - other_probability);
    std::size_t residual = (r.sources > exact.size()) ? r.sources - exact.size() : 0;
    double per_source = (residual > 0)
        ? (remaining_probability / static_cast<double>(residual)) * average : 0;

    result.total_weight = 0;
    for (auto& [u, w] : result.exact_weights) result.total_weight += w;
    result.residual_count = residual;
    result.average = per_source;
    result.total_weight += result.residual_count * result.average;
    return result;
}

CompactDistribution target_distribution_bayesian(const Summary& summary, const EndpointLists& endpoints,
                                                 GroupId source_group, GroupId target_group,
                                                 int source_label, int target_label,
                                                 const CompactDistribution* source_dist,
                                                 double average_residual) {
    auto r = residual_sources(summary, endpoints, source_group, source_label, 0);
    double average = (average_residual > 0) ? average_residual : r.average;

    std::size_t target_size = (target_group < summary.group_vertices.size())
        ? summary.group_vertices[target_group].size() : 1;
    if (target_label >= 0) {
        std::size_t count = summary.group_label_count(target_group, target_label);
        if (count > 0) target_size = count;
    }

    CompactDistribution result;
    result.group = target_group;
    result.is_uniform = false;

    std::unordered_set<VertexId> listed;
    double listed_probability = 0.0;
    for (const auto& [u, targets] : endpoints) {
        double p = probability_of(source_dist, u, r.uniform_probability);
        if (p <= 0.0) continue;
        listed_probability += p;
        listed.insert(u);
        for (VertexId v : targets) result.exact_weights[v] += p;
    }

    double other_probability = 0.0;
    if (source_dist) {
        for (const auto& [v, w] : source_dist->exact_weights) {
            if (listed.count(v) || w <= 0) continue;
            double p = source_dist->prob_of(v);
            if (p <= 0) continue;
            other_probability += p;
        }
    }

    double remaining_probability = std::max(0.0, 1.0 - listed_probability - other_probability);
    double unlisted_mass = (remaining_probability + other_probability) * average;
    double per_target = (target_size > 0) ? unlisted_mass / static_cast<double>(target_size) : 0;
    if (per_target > 0) {
        for (auto& [v, w] : result.exact_weights) w += per_target;
    }
    result.total_weight = 0;
    for (auto& [v, w] : result.exact_weights) result.total_weight += w;
    std::size_t exact_targets = result.exact_weights.size();
    result.residual_count = (target_size > exact_targets) ? target_size - exact_targets : 0;
    result.average = per_target;
    result.total_weight += result.residual_count * result.average;
    return result;
}

StitchedEndpoints stitch_endpoint_lists(
    const Summary& summary,
    GroupId source_group,
    const std::vector<GroupId>& mid_groups,
    GroupId target_group,
    int source_label,
    int mid_label,
    const std::string& first_code, const std::string& first_flipped,
    const std::string& second_code, const std::string& second_flipped,
    std::unordered_map<VertexId, double>* out_residual_boost) {

    StitchedEndpoints stitched;
    std::unordered_map<VertexId, std::size_t> covered_mid_groups;
    std::unordered_map<VertexId, double> covered_boost;
    std::unordered_set<VertexId> boosted;
    std::size_t mid_group_count = 0;
    std::size_t empty_mid_groups = 0;
    double total_boost = 0.0;
    auto group_size = [&](GroupId g, int label) -> std::size_t {
        std::size_t size = (label >= 0) ? summary.group_label_count(g, label) : 0;
        if (size == 0) size = (g < summary.group_vertices.size()) ? summary.group_vertices[g].size() : 1;
        return size > 0 ? size : 1;
    };

    for (GroupId mg : mid_groups) {
        ++mid_group_count;
        const auto* first_lists = summary.source_records.endpoint_lists(first_code, source_group, mg);
        if (!first_lists || first_lists->empty())
            first_lists = summary.source_records.endpoint_lists(first_flipped, source_group, mg);

        std::uint64_t first_count = summary.path_counts.get(first_code, source_group, mg);
        if (first_count == 0) first_count = summary.path_counts.get(first_flipped, source_group, mg);
        std::size_t source_size = group_size(source_group, source_label);
        double first_listed = 0.0;
        std::size_t first_listed_sources = 0;
        if (first_lists && !first_lists->empty()) {
            first_listed_sources = first_lists->size();
            for (const auto& [u, mids] : *first_lists)
                first_listed += static_cast<double>(mids.size());
        }
        double first_remaining = static_cast<double>(first_count) - first_listed;
        if (first_remaining < 0) first_remaining = 0;
        std::size_t first_unlisted = (source_size > first_listed_sources) ? source_size - first_listed_sources : 0;
        double first_average = (first_unlisted > 0)
            ? first_remaining / static_cast<double>(first_unlisted) : 0.0;

        const auto* second_lists = summary.source_records.endpoint_lists(second_code, mg, target_group);
        if (!second_lists || second_lists->empty())
            second_lists = summary.source_records.endpoint_lists(second_flipped, mg, target_group);

        std::uint64_t second_count = summary.path_counts.get(second_code, mg, target_group);
        if (second_count == 0) second_count = summary.path_counts.get(second_flipped, mg, target_group);
        std::size_t mid_size = group_size(mg, mid_label);
        double second_average_all = (mid_size > 0)
            ? static_cast<double>(second_count) / static_cast<double>(mid_size) : 0.0;
        double missing_first_boost = first_average * second_average_all;
        if (missing_first_boost <= 1e-12) ++empty_mid_groups;
        total_boost += missing_first_boost;

        double second_average = 0;
        if (!second_lists || second_lists->empty()) {
            second_average = (mid_size > 0)
                ? static_cast<double>(second_count) / static_cast<double>(mid_size) : 0;
        } else {
            double second_listed = 0;
            for (const auto& [m, ends] : *second_lists) second_listed += ends.size();
            std::size_t second_listed_sources = second_lists->size();
            std::size_t second_unlisted = (mid_size > second_listed_sources) ? mid_size - second_listed_sources : 0;
            double remaining = static_cast<double>(second_count) - second_listed;
            if (remaining < 0) remaining = 0;
            second_average = (second_unlisted > 0) ? remaining / static_cast<double>(second_unlisted) : 0;
        }

        if (!first_lists || first_lists->empty()) continue;

        for (const auto& [u, mids] : *first_lists) {
            ++covered_mid_groups[u];
            covered_boost[u] += missing_first_boost;
            if (mids.empty()) continue;
            for (VertexId m : mids) {
                if (second_lists) {
                    auto it = second_lists->find(m);
                    if (it != second_lists->end()) {
                        if (!it->second.empty()) {
                            auto& dst = stitched[u];
                            for (VertexId w : it->second) dst.emplace_back(w, 1.0);
                        }
                        continue;
                    }
                }
                if (second_average > 0) {
                    boosted.insert(u);
                    if (out_residual_boost) (*out_residual_boost)[u] += second_average;
                }
            }
        }
    }

    constexpr double kBoostEpsilon = 1e-12;
    for (const auto& [u, count] : covered_mid_groups) {
        double covered = 0.0;
        auto it = covered_boost.find(u);
        if (it != covered_boost.end()) covered = it->second;
        double residual = total_boost - covered;
        if (residual > kBoostEpsilon) {
            boosted.insert(u);
            if (out_residual_boost) (*out_residual_boost)[u] += residual;
        }
    }

    for (const auto& [u, count] : covered_mid_groups) {
        if (count + empty_mid_groups < mid_group_count) continue;
        if (boosted.count(u)) continue;
        if (stitched.find(u) != stitched.end()) continue;
        stitched.emplace(u, std::vector<std::pair<VertexId, double>>{});
    }
    return stitched;
}

double shortcut_flow_bayesian(const Summary& summary, const StitchedEndpoints& stitched,
                              GroupId source_group, int source_label,
                              const CompactDistribution* source_dist,
                              double average_flow, std::uint64_t path_count,
                              const std::unordered_map<VertexId, double>* residual_boost,
                              double* out_average_residual) {
    std::size_t sources = effective_group_size(summary, source_group, source_label);
    double uniform = 1.0 / static_cast<double>(sources);

    double stitched_total = 0;
    for (const auto& [u, targets] : stitched)
        for (const auto& [w, c] : targets) stitched_total += c;

    std::unordered_set<VertexId> explicit_sources;
    for (const auto& [u, targets] : stitched) explicit_sources.insert(u);
    double boost_total = 0.0;
    if (residual_boost) {
        for (const auto& [u, boost] : *residual_boost) {
            if (boost <= 0.0) continue;
            explicit_sources.insert(u);
            boost_total += boost;
        }
    }

    double remaining = static_cast<double>(path_count) - stitched_total - boost_total;
    if (remaining < 0) remaining = 0;
    std::size_t implicit = (sources > explicit_sources.size()) ? sources - explicit_sources.size() : 0;
    double average_residual = (implicit > 0) ? remaining / static_cast<double>(implicit) : 0;

    double explicit_flow = 0, explicit_probability = 0;
    for (const auto& [u, targets] : stitched) {
        double p = probability_of(source_dist, u, uniform);
        if (p <= 0) continue;
        explicit_probability += p;
        double mass = 0;
        for (const auto& [w, c] : targets) mass += c;
        double boost = 0;
        if (residual_boost) {
            auto it = residual_boost->find(u);
            if (it != residual_boost->end()) boost = it->second;
        }
        explicit_flow += p * (mass + boost);
    }
    if (residual_boost) {
        for (const auto& [u, boost] : *residual_boost) {
            if (stitched.count(u) || boost <= 0) continue;
            double p = probability_of(source_dist, u, uniform);
            if (p <= 0) continue;
            explicit_probability += p;
            explicit_flow += p * boost;
        }
    }
    double implicit_probability = std::max(0.0, 1.0 - explicit_probability);
    double flow = explicit_flow + implicit_probability * average_residual;

    bool has_boost = false;
    if (residual_boost) {
        for (const auto& [u, boost] : *residual_boost) {
            if (boost > 0.0) { has_boost = true; break; }
        }
    }
    if (flow <= 0 && stitched.empty() && !has_boost) flow = average_flow;

    if (out_average_residual) *out_average_residual = average_residual;
    return flow;
}

CompactDistribution source_distribution_shortcut(const Summary& summary, const StitchedEndpoints& stitched,
                                                 GroupId source_group, int source_label,
                                                 const CompactDistribution* source_dist,
                                                 double average_residual,
                                                 const std::unordered_map<VertexId, double>* residual_boost) {
    std::size_t sources = effective_group_size(summary, source_group, source_label);
    double uniform = 1.0 / static_cast<double>(sources);

    CompactDistribution result;
    result.group = source_group;
    result.is_uniform = false;

    double explicit_probability = 0;
    for (const auto& [u, targets] : stitched) {
        double p = probability_of(source_dist, u, uniform);
        if (p <= 0) continue;
        explicit_probability += p;
        double mass = 0;
        for (const auto& [w, c] : targets) mass += c;
        double boost = 0;
        if (residual_boost) {
            auto it = residual_boost->find(u);
            if (it != residual_boost->end()) boost = it->second;
        }
        result.exact_weights[u] = p * (mass + boost);
    }
    if (residual_boost) {
        for (const auto& [u, boost] : *residual_boost) {
            if (stitched.count(u) || boost <= 0) continue;
            double p = probability_of(source_dist, u, uniform);
            if (p <= 0) continue;
            explicit_probability += p;
            result.exact_weights[u] = p * boost;
        }
    }

    double implicit_probability = std::max(0.0, 1.0 - explicit_probability);
    std::size_t exact_sources = result.exact_weights.size();
    std::size_t implicit = (sources > exact_sources) ? sources - exact_sources : 0;
    double per_source = (implicit > 0)
        ? (implicit_probability / static_cast<double>(implicit)) * average_residual : 0;

    result.total_weight = 0;
    for (auto& [u, w] : result.exact_weights) result.total_weight += w;
    result.residual_count = implicit;
    result.average = per_source;
    result.total_weight += result.residual_count * result.average;
    return result;
}

CompactDistribution target_distribution_shortcut(const Summary& summary, const StitchedEndpoints& stitched,
                                                 GroupId source_group, GroupId target_group,
                                                 int source_label, int target_label,
                                                 const CompactDistribution* source_dist,
                                                 double average_residual,
                                                 const std::unordered_map<VertexId, double>* residual_boost) {
    std::size_t sources = effective_group_size(summary, source_group, source_label);
    double uniform = 1.0 / static_cast<double>(sources);
    std::size_t target_size = effective_group_size(summary, target_group, target_label);

    CompactDistribution result;
    result.group = target_group;
    result.is_uniform = false;

    double explicit_probability = 0;
    double boost_mass = 0;
    for (const auto& [u, targets] : stitched) {
        double p = probability_of(source_dist, u, uniform);
        if (p <= 0) continue;
        explicit_probability += p;
        for (const auto& [w, c] : targets) result.exact_weights[w] += p * c;
        if (residual_boost) {
            auto it = residual_boost->find(u);
            if (it != residual_boost->end()) boost_mass += p * it->second;
        }
    }
    if (residual_boost) {
        for (const auto& [u, boost] : *residual_boost) {
            if (stitched.count(u) || boost <= 0) continue;
            double p = probability_of(source_dist, u, uniform);
            if (p <= 0) continue;
            explicit_probability += p;
            boost_mass += p * boost;
        }
    }

    double implicit_probability = std::max(0.0, 1.0 - explicit_probability);
    double unlisted_mass = implicit_probability * average_residual + boost_mass;
    double per_target = (target_size > 0) ? unlisted_mass / static_cast<double>(target_size) : 0;
    if (per_target > 0) {
        for (auto& [v, w] : result.exact_weights) w += per_target;
    }
    result.total_weight = 0;
    for (auto& [v, w] : result.exact_weights) result.total_weight += w;
    std::size_t exact_targets = result.exact_weights.size();
    result.residual_count = (target_size > exact_targets) ? target_size - exact_targets : 0;
    result.average = per_target;
    result.total_weight += result.residual_count * result.average;
    return result;
}

}
