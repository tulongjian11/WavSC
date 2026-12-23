#include "builder_internal.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavsc {

namespace {

using GroupPairKey = std::tuple<std::string, GroupId, GroupId>;

struct GroupPairKeyHash {
    std::size_t operator()(const GroupPairKey& key) const noexcept {
        const auto& [pattern, src, tgt] = key;
        std::size_t h = std::hash<std::string>{}(pattern);
        h ^= std::hash<GroupId>{}(src) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<GroupId>{}(tgt) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

class PathSelection {
public:
    [[nodiscard]] bool is_selected(const std::string& pattern_code,
                                    GroupId source_group,
                                    GroupId target_group) const {
        auto key = std::make_tuple(pattern_code, source_group, target_group);
        return selected_triples.find(key) != selected_triples.end();
    }

    void select(const std::string& pattern_code,
                GroupId source_group,
                GroupId target_group) {
        auto key = std::make_tuple(pattern_code, source_group, target_group);
        selected_triples.insert(key);
    }

    [[nodiscard]] std::size_t count_excluding(
        const std::unordered_set<std::string>& excluded_pattern_codes) const {
        std::size_t count = 0;
        for (const auto& key : selected_triples) {
            if (excluded_pattern_codes.find(std::get<0>(key)) == excluded_pattern_codes.end()) {
                ++count;
            }
        }
        return count;
    }

private:
    std::unordered_set<GroupPairKey, GroupPairKeyHash> selected_triples;
};

class RecordSelection {
public:
    [[nodiscard]] bool is_materialized(const std::string& pattern_code,
                                        GroupId source_group,
                                        GroupId target_group,
                                        VertexId vertex_id) const {
        auto key = std::make_tuple(pattern_code, source_group, target_group);
        auto it = materialized_vertices.find(key);
        if (it == materialized_vertices.end()) {
            return false;
        }
        return it->second.find(vertex_id) != it->second.end();
    }

    void materialize(const std::string& pattern_code,
                     GroupId source_group,
                     GroupId target_group,
                     VertexId vertex_id) {
        auto key = std::make_tuple(pattern_code, source_group, target_group);
        materialized_vertices[key].insert(vertex_id);
    }

    [[nodiscard]] const auto& get_all_entries() const {
        return materialized_vertices;
    }

private:
    std::unordered_map<GroupPairKey, std::unordered_set<VertexId>, GroupPairKeyHash>
        materialized_vertices;
};

struct SourceCountIndex {
    std::size_t num_groups_{0};

    std::unordered_map<std::string,
        std::vector<const std::unordered_map<int, std::uint64_t>*>> by_pattern;

    void build(
        const std::unordered_map<std::string,
            std::unordered_map<int, std::uint64_t>>& source_counts,
        std::size_t num_groups) {
        num_groups_ = num_groups;
        std::size_t pair_count = num_groups * num_groups;
        for (const auto& [key, counts] : source_counts) {
            auto pos = key.find("-out-");
            if (pos == std::string::npos) continue;
            std::string code = key.substr(0, pos);
            std::string suffix = key.substr(pos + 5);
            auto dash = suffix.find('-');
            if (dash == std::string::npos) continue;
            std::size_t source_group = std::stoul(suffix.substr(0, dash));
            std::size_t target_group = std::stoul(suffix.substr(dash + 1));
            auto& table = by_pattern[code];
            if (table.empty()) table.resize(pair_count, nullptr);
            if (source_group < num_groups && target_group < num_groups)
                table[source_group * num_groups + target_group] = &counts;
        }
    }

    const std::unordered_map<int, std::uint64_t>* get(
            const std::string& pattern_code,
            GroupId V_i, GroupId V_j) const {
        auto it = by_pattern.find(pattern_code);
        if (it == by_pattern.end()) return nullptr;
        std::size_t index = V_i * num_groups_ + V_j;
        if (index >= it->second.size()) return nullptr;
        return it->second[index];
    }
};

struct RecordCandidate {
    double benefit;
    std::size_t cost_bytes{sizeof(std::uint64_t)};
    const std::string* pattern_code_ptr;
    GroupId V_i, V_j;
    VertexId u;

    [[nodiscard]] double score() const {
        return cost_bytes > 0 ? benefit / static_cast<double>(cost_bytes) : 0.0;
    }
};

inline bool record_rank_less(const RecordCandidate& a, const RecordCandidate& b) {
    double score_a = a.score(), score_b = b.score();
    if (score_a != score_b) return score_a < score_b;
    const std::string& code_a = *a.pattern_code_ptr;
    const std::string& code_b = *b.pattern_code_ptr;
    if (code_a != code_b) return code_a < code_b;
    if (a.V_i != b.V_i) return a.V_i < b.V_i;
    if (a.V_j != b.V_j) return a.V_j < b.V_j;
    return a.u < b.u;
}

struct RecordMinScore {
    bool operator()(const RecordCandidate& a, const RecordCandidate& b) const {
        return record_rank_less(b, a);
    }
};

struct RecordCandidates {
    std::vector<RecordCandidate> entries;

    RecordSelection select_above(double lambda) const {
        RecordSelection records;
        for (const auto& record : entries) {
            if (record.score() <= lambda) break;
            records.materialize(*record.pattern_code_ptr, record.V_i, record.V_j, record.u);
        }
        return records;
    }

    double max_score() const {
        return entries.empty() ? 0.0 : entries.front().score();
    }

    std::size_t selected_cost(const RecordSelection& records) const {
        std::size_t cost = 0;
        for (const auto& record : entries) {
            if (records.is_materialized(*record.pattern_code_ptr, record.V_i, record.V_j, record.u))
                cost += record.cost_bytes;
        }
        return cost;
    }

    std::vector<RecordCandidate> unselected(
        const RecordSelection& records) const {
        std::vector<RecordCandidate> result;
        for (const auto& record : entries) {
            if (!records.is_materialized(*record.pattern_code_ptr, record.V_i, record.V_j, record.u))
                result.push_back(record);
        }
        return result;
    }
};

double source_skew_mass(
    const std::string& pattern_code,
    GroupId source_group,
    GroupId target_group,
    const SourceCountIndex& source_index,
    const GroupPairCounts& path_counts,
    const std::vector<std::vector<int>>& group_vertices,
    const ReachWeights& reach_weights) {

    if (source_group >= group_vertices.size()) return 0.0;
    const auto& source_vertices = group_vertices[source_group];
    if (source_vertices.empty()) return 0.0;

    std::uint64_t total = path_counts.get(pattern_code, source_group, target_group);
    double E_bar = static_cast<double>(total) / source_vertices.size();

    const auto* counts = source_index.get(pattern_code, source_group, target_group);

    double skew = 0.0;
    for (int u : source_vertices) {
        double pi_u = reach_weights.get(u);
        if (pi_u <= 0.0) continue;

        double E_u = 0.0;
        if (counts) {
            auto it = counts->find(u);
            if (it != counts->end()) {
                E_u = static_cast<double>(it->second);
            }
        }

        double diff = E_u - E_bar;
        skew += pi_u * diff * diff;
    }

    return skew;
}

struct PathCandidate {
    std::string pattern_code;
    std::string reverse_code;
    double frequency;
    double eta{0.0};
    bool is_atomic;
    std::size_t pattern_index;
    std::vector<std::pair<GroupId, GroupId>> supported_pairs;
    std::vector<std::pair<GroupId, GroupId>> atomic_pairs;
};

std::vector<PathCandidate> collect_path_candidates(
    const std::vector<PathPattern>& patterns,
    const GroupPairCounts& path_counts,
    std::size_t num_groups,
    const PathFrequencyMap& normalized_frequencies,
    const PathFrequencyMap& per_pattern_eta) {

    std::vector<PathCandidate> candidates;
    candidates.reserve(patterns.size());

    for (std::size_t index = 0; index < patterns.size(); ++index) {
        const auto& pattern = patterns[index];
        PathCandidate candidate;
        candidate.pattern_index = index;
        candidate.is_atomic = (pattern.length() == 1);

        std::vector<bool> edge_directions = pattern.edge_directions;
        if (edge_directions.empty()) edge_directions.resize(pattern.length(), true);
        candidate.pattern_code = build_directed_pattern_code(
            pattern.vertex_labels, edge_directions, pattern.edge_labels);
        candidate.reverse_code = reverse_directed_pattern_code(candidate.pattern_code);

        candidate.frequency = 0.0;
        bool in_workload = false;
        auto found = normalized_frequencies.find(pattern.vertex_labels);
        if (found != normalized_frequencies.end()) {
            candidate.frequency = found->second;
            in_workload = true;
        } else {
            std::vector<int> reversed(pattern.vertex_labels.rbegin(), pattern.vertex_labels.rend());
            auto found_reversed = normalized_frequencies.find(reversed);
            if (found_reversed != normalized_frequencies.end()) {
                candidate.frequency = found_reversed->second;
                in_workload = true;
            }
        }

        if (!candidate.is_atomic) {
            if (!in_workload) {
                continue;
            }

            auto found_eta = per_pattern_eta.find(pattern.vertex_labels);
            if (found_eta != per_pattern_eta.end()) {
                candidate.eta = found_eta->second;
            } else {
                std::vector<int> reversed(pattern.vertex_labels.rbegin(), pattern.vertex_labels.rend());
                auto found_reversed_eta = per_pattern_eta.find(reversed);
                candidate.eta = (found_reversed_eta != per_pattern_eta.end()) ? found_reversed_eta->second : 0.0;
            }
        }

        if (candidate.frequency <= 0.0 || std::isnan(candidate.frequency)) candidate.frequency = 1.0 / static_cast<double>(patterns.size());

        for (GroupId source_group = 0; source_group < num_groups; ++source_group) {
            for (GroupId target_group = 0; target_group < num_groups; ++target_group) {
                std::uint64_t count = path_counts.get(candidate.pattern_code, source_group, target_group);
                if (count > 0) {
                    candidate.supported_pairs.push_back({source_group, target_group});
                    if (candidate.is_atomic) {
                        candidate.atomic_pairs.push_back({source_group, target_group});
                    }
                }
            }
        }

        candidates.push_back(std::move(candidate));
    }

    return candidates;
}

static std::unordered_set<std::string> atomic_pattern_codes(
    const std::vector<PathPattern>& patterns) {
    std::unordered_set<std::string> codes;
    for (const auto& pattern : patterns) {
        if (pattern.length() <= 1) {
            std::vector<bool> directions(pattern.length(), true);
            std::string code = build_directed_pattern_code(
                pattern.vertex_labels, directions, pattern.edge_labels);
            codes.insert(code);
            codes.insert(reverse_directed_pattern_code(code));
        }
    }
    return codes;
}

static std::size_t selection_cost(
    const std::vector<PathPattern>& patterns,
    const PathSelection& path_selection,
    const RecordSelection& record_selection,
    const RecordCandidates& record_candidates) {

    return path_selection.count_excluding(atomic_pattern_codes(patterns)) * sizeof(std::uint64_t)
        + record_candidates.selected_cost(record_selection);
}

struct N2DKey {
    std::string cycle_code;
    GroupId src, dst;
    bool operator==(const N2DKey& o) const {
        return cycle_code == o.cycle_code && src == o.src && dst == o.dst;
    }
};

struct N2DKeyHash {
    std::size_t operator()(const N2DKey& k) const {
        std::size_t h = std::hash<std::string>{}(k.cycle_code);
        h ^= std::hash<GroupId>{}(k.src) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<GroupId>{}(k.dst) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

using N2DMap = std::unordered_map<N2DKey, double, N2DKeyHash>;

struct PathBenefit {
    struct PairContribution {
        GroupId src;
        GroupId dst;
        double risk;
    };

    std::size_t candidate_index;
    double benefit;
    std::size_t support;
    std::size_t cost;
    std::vector<PairContribution> pair_contributions;
};

static std::string atomic_subpattern_code(const PathPattern& pattern, std::size_t edge_index) {
    if (edge_index + 1 >= pattern.vertex_labels.size()) return "wav:";
    std::vector<bool> directions = pattern.edge_directions;
    if (directions.empty()) directions.resize(pattern.length(), true);
    std::vector<int> edge_labels;
    if (edge_index < pattern.edge_labels.size()) edge_labels.push_back(pattern.edge_labels[edge_index]);
    return build_directed_pattern_code(
        {pattern.vertex_labels[edge_index], pattern.vertex_labels[edge_index + 1]},
        {(edge_index < directions.size()) ? directions[edge_index] : true},
        edge_labels);
}

static double lookup_group_matrix(
    const std::vector<double>& matrix,
    std::size_t num_groups,
    GroupId source_group,
    GroupId target_group) {
    std::size_t index = static_cast<std::size_t>(source_group) * num_groups + static_cast<std::size_t>(target_group);
    return index < matrix.size() ? matrix[index] : 0.0;
}

static std::vector<std::vector<double>> index_closed_counts(
    const std::vector<PathCandidate>& candidates,
    const GroupPairCounts& closed_path_counts,
    std::size_t num_groups) {

    std::vector<std::vector<double>> result(candidates.size());
    const std::size_t pair_count = num_groups * num_groups;

    for (const auto& [closed_code, matrix] : closed_path_counts.counts) {
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            const auto& candidate = candidates[index];
            if (candidate.is_atomic) continue;

            bool matched = (closed_code.find(candidate.pattern_code) != std::string::npos);
            if (!matched) {
                std::string prefix = closed_code.substr(0, std::min(candidate.pattern_code.size(), closed_code.size()));
                matched = (candidate.pattern_code.find(prefix) != std::string::npos);
            }
            if (!matched) continue;

            auto& counts = result[index];
            if (counts.empty()) counts.assign(pair_count, 0.0);
            for (GroupId s = 0; s < num_groups && s < matrix.size(); ++s) {
                for (GroupId t = 0; t < num_groups && t < matrix[s].size(); ++t) {
                    counts[static_cast<std::size_t>(s) * num_groups + static_cast<std::size_t>(t)] +=
                        static_cast<double>(matrix[s][t]);
                }
            }
        }
    }

    return result;
}

static double independent_composition(
    const PathPattern& pattern,
    const GroupPairCounts& path_counts,
    const std::vector<std::vector<int>>& group_vertices,
    std::size_t num_groups,
    GroupId source_group,
    GroupId target_group) {

    if (pattern.length() != 2 || pattern.vertex_labels.size() != 3) return 0.0;

    const std::string left_code = atomic_subpattern_code(pattern, 0);
    const std::string right_code = atomic_subpattern_code(pattern, 1);

    double estimate = 0.0;
    for (GroupId mid = 0; mid < num_groups; ++mid) {
        if (mid >= group_vertices.size() || group_vertices[mid].empty()) continue;
        double left = static_cast<double>(path_counts.get(left_code, source_group, mid));
        if (left <= 0.0) continue;
        double right = static_cast<double>(path_counts.get(right_code, mid, target_group));
        if (right <= 0.0) continue;
        estimate += left * right / static_cast<double>(group_vertices[mid].size());
    }
    return estimate;
}

static double source_skew_mass_indexed(
    const std::string& pattern_code,
    GroupId source_group,
    GroupId target_group,
    const GroupPairCounts& path_counts,
    const std::vector<std::vector<int>>& group_vertices,
    const ReachWeights& reach_weights,
    const SourceCountIndex& source_index,
    const std::vector<double>& group_weight_sum) {

    if (source_group >= group_vertices.size() ||
        source_group >= group_weight_sum.size() ||
        group_vertices[source_group].empty()) {
        return 0.0;
    }

    double E_bar = static_cast<double>(path_counts.get(pattern_code, source_group, target_group)) /
                   static_cast<double>(group_vertices[source_group].size());
    const auto* counts = source_index.get(pattern_code, source_group, target_group);

    double weighted_sum = 0.0;
    double weighted_square_sum = 0.0;
    if (counts) {
        for (const auto& [u, count] : *counts) {
            double pi_u = reach_weights.get(u);
            if (pi_u <= 0.0) continue;
            double E_u = static_cast<double>(count);
            weighted_sum += pi_u * E_u;
            weighted_square_sum += pi_u * E_u * E_u;
        }
    }

    double variance = weighted_square_sum - 2.0 * E_bar * weighted_sum +
                      E_bar * E_bar * group_weight_sum[source_group];
    return std::max(variance, 0.0);
}

static std::vector<PathBenefit> score_path_candidates(
    const std::vector<PathCandidate>& candidates,
    const std::vector<PathPattern>& patterns,
    const GroupPairCounts& path_counts,
    const GroupPairCounts& closed_path_counts,
    const N2DMap& n2d_map,
    const PathFrequencyMap& cyclic_frequencies,
    const std::vector<std::vector<int>>& group_vertices,
    const ReachWeights& reach_weights,
    const SourceCountIndex& source_index,
    std::size_t num_groups,
    std::size_t count_bytes,
    int threads) {

    auto closed_by_candidate = index_closed_counts(candidates, closed_path_counts, num_groups);

    std::vector<double> group_weight_sum(num_groups, 0.0);
    for (GroupId group = 0; group < num_groups && group < group_vertices.size(); ++group) {
        for (int u : group_vertices[group]) {
            double pi_u = reach_weights.get(u);
            if (pi_u > 0.0) group_weight_sum[group] += pi_u;
        }
    }

    std::vector<std::size_t> path_indices;
    path_indices.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (!candidates[i].is_atomic) path_indices.push_back(i);
    }
    std::vector<PathBenefit> result(path_indices.size());

#ifdef _OPENMP
    int worker_count = std::min<int>(threads,
                                      static_cast<int>(std::max<std::size_t>(1, path_indices.size())));
    #pragma omp parallel for schedule(dynamic, 8) num_threads(worker_count)
#endif
    for (std::size_t position = 0; position < path_indices.size(); ++position) {
        std::size_t i = path_indices[position];
        const auto& candidate = candidates[i];

        const auto& pattern = patterns[candidate.pattern_index];
        double cyclic_frequency = 0.0;
        auto found = cyclic_frequencies.find(pattern.vertex_labels);
        if (found != cyclic_frequencies.end()) cyclic_frequency = found->second;
        if (cyclic_frequency <= 0.0) {
            std::vector<int> reversed(pattern.vertex_labels.rbegin(), pattern.vertex_labels.rend());
            auto found_reversed = cyclic_frequencies.find(reversed);
            if (found_reversed != cyclic_frequencies.end()) cyclic_frequency = found_reversed->second;
        }

        double total_benefit = 0.0;
        std::size_t support = 0;
        std::vector<PathBenefit::PairContribution> contributions;
        contributions.reserve(candidate.supported_pairs.size());

        for (const auto& [V_i, V_k] : candidate.supported_pairs) {
            double open_risk = 0.0;
            double M_open = static_cast<double>(path_counts.get(candidate.pattern_code, V_i, V_k));
            if (M_open >= 1.0) {
                double independent_estimate = independent_composition(
                    pattern, path_counts, group_vertices, num_groups, V_i, V_k);
                double bias = M_open - independent_estimate;
                double bias_squared = bias * bias;
                double variance = source_skew_mass_indexed(
                    candidate.pattern_code, V_i, V_k, path_counts, group_vertices,
                    reach_weights, source_index, group_weight_sum);
                double D = std::max(bias_squared + variance, 1e-10);
                double eta = std::clamp(candidate.eta, 0.0, 1.0);
                open_risk = candidate.frequency * eta * bias_squared / D;
            }

            double close_risk = 0.0;
            if (M_open >= 1.0) {
                double M_closed = closed_by_candidate[i].empty()
                    ? 0.0
                    : lookup_group_matrix(closed_by_candidate[i], num_groups, V_i, V_k);

                double gamma_exact = std::min(M_closed / M_open, 1.0);

                N2DKey key{candidate.pattern_code, V_i, V_k};
                double n_2D = 1.0;
                auto found_n2d = n2d_map.find(key);
                if (found_n2d != n2d_map.end() && found_n2d->second >= 25.0)
                    n_2D = found_n2d->second;

                double b2_gamma = gamma_exact * (1.0 - gamma_exact) / n_2D;
                close_risk = cyclic_frequency * b2_gamma;
            }

            double risk = std::max(open_risk, close_risk);
            if (risk < 1e-30 || std::isnan(risk)) continue;

            contributions.push_back({V_i, V_k, risk});
            ++support;
        }

        std::sort(contributions.begin(), contributions.end(),
                  [](const auto& a, const auto& b) { return a.risk > b.risk; });
        if (!contributions.empty()) {
            std::size_t contribution_count = contributions.size();
            std::size_t top_count = static_cast<std::size_t>(
                std::ceil(std::sqrt(static_cast<double>(contribution_count))));
            top_count = std::max<std::size_t>(1, std::min(top_count, contribution_count));
            for (std::size_t j = 0; j < top_count; ++j)
                total_benefit += contributions[j].risk;
            contributions.resize(top_count);
        }

        std::size_t cost = 2 * candidate.supported_pairs.size() * count_bytes;
        result[position] = {i, total_benefit, support, cost, std::move(contributions)};
    }

    return result;
}

struct Selection {
    PathSelection paths;
    RecordSelection records;
    std::size_t cost;
};

static PathSelection select_atomic_patterns(
    const std::vector<PathCandidate>& candidates) {
    PathSelection paths;
    for (const auto& candidate : candidates) {
        if (!candidate.is_atomic) continue;
        for (const auto& [V_i, V_j] : candidate.atomic_pairs) {
            paths.select(candidate.pattern_code, V_i, V_j);
            paths.select(candidate.reverse_code, V_j, V_i);
        }
    }
    return paths;
}

static Selection select_at_threshold(
    double lambda,
    const std::vector<PathCandidate>& candidates,
    const std::vector<PathBenefit>& path_benefits,
    const RecordCandidates& record_candidates,
    const std::vector<PathPattern>& patterns) {

    Selection selection;
    selection.records = record_candidates.select_above(lambda);
    selection.paths = select_atomic_patterns(candidates);

    for (std::size_t i = 0; i < path_benefits.size(); ++i) {
        const auto& path = path_benefits[i];
        const auto& candidate = candidates[path.candidate_index];
        if (path.cost == 0) continue;
        if (path.benefit > lambda * static_cast<double>(path.cost)) {
            for (const auto& [V_i, V_j] : candidate.supported_pairs) {
                selection.paths.select(candidate.pattern_code, V_i, V_j);
                selection.paths.select(candidate.reverse_code, V_j, V_i);
            }
        }
    }

    selection.cost = selection_cost(patterns, selection.paths, selection.records, record_candidates);
    return selection;
}

static Summary assemble_summary(
    const PathSelection& path_selection,
    const RecordSelection& record_selection,
    const std::vector<std::vector<int>>& group_vertices,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    const std::vector<PathPattern>& patterns,
    const GroupPairCounts& path_counts,
    const SourceCountMap& source_counts) {

    Summary summary;

    for (const auto& pattern : patterns) {
        std::vector<bool> edge_directions = pattern.edge_directions;
        if (edge_directions.empty()) edge_directions.resize(pattern.length(), true);
        std::string pattern_code = build_directed_pattern_code(
            pattern.vertex_labels, edge_directions, pattern.edge_labels);
        std::string reverse_code = reverse_directed_pattern_code(pattern_code);

        if (pattern.length() > 1) {
            bool is_selected = false;
            for (GroupId s = 0; s < num_groups && !is_selected; ++s)
                for (GroupId t = 0; t < num_groups && !is_selected; ++t)
                    if (path_selection.is_selected(pattern_code, s, t))
                        is_selected = true;
            if (!is_selected) continue;
        }

        for (GroupId source_group = 0; source_group < num_groups; ++source_group) {
            for (GroupId target_group = 0; target_group < num_groups; ++target_group) {
                {
                    std::uint64_t count = path_counts.get(pattern_code, source_group, target_group);
                    if (count > 0) summary.path_counts.set(pattern_code, source_group, target_group, count);
                }
                {
                    std::uint64_t count = path_counts.get(reverse_code, target_group, source_group);
                    if (count > 0) summary.path_counts.set(reverse_code, target_group, source_group, count);
                }
            }
        }
    }

    {
        auto source_count = [&](const std::string& code, GroupId source_group, GroupId target_group, int vertex) -> std::uint64_t {
            std::string key = code + "-out-" + std::to_string(source_group) + "-" + std::to_string(target_group);
            auto it = source_counts.find(key);
            if (it != source_counts.end()) {
                auto vit = it->second.find(vertex);
                if (vit != it->second.end()) return vit->second;
            }
            return 0;
        };

        for (const auto& [key, vertices] : record_selection.get_all_entries()) {
            const auto& [code, source_group, target_group] = key;
            for (int vertex : vertices) {
                std::uint64_t count = source_count(code, source_group, target_group, vertex);
                summary.source_records.set(code, source_group, target_group, vertex, count);
            }
        }
    }

    summary.vertex_group = vertex_group;
    summary.group_vertices = group_vertices;
    summary.num_groups = num_groups;

    return summary;
}

static PathFrequencyMap cyclic_path_frequencies(
    const Workload& workload) {

    PathFrequencyMap frequencies;
    double total_weight = 0.0;

    for (const auto& entry : workload.queries) {
        const auto& query = entry.query;
        int vertex_count = static_cast<int>(query.vertex_count());
        if (vertex_count < 3) continue;

        std::vector<std::vector<int>> out_neighbors(vertex_count), in_neighbors(vertex_count);
        for (int u = 0; u < vertex_count; ++u) {
            for (const auto& edge : query.adjacency()[u]) { out_neighbors[u].push_back(edge.to); in_neighbors[edge.to].push_back(u); }
        }

        std::vector<bool> visited(vertex_count, false);
        std::vector<std::pair<int,int>> tree_edges;
        std::function<void(int)> dfs = [&](int u) {
            visited[u] = true;
            for (int v : out_neighbors[u]) {
                if (!visited[v]) { tree_edges.push_back({u, v}); dfs(v); }
            }
            for (int v : in_neighbors[u]) {
                if (!visited[v]) { tree_edges.push_back({u, v}); dfs(v); }
            }
        };
        dfs(0);

        std::set<std::pair<int,int>> tree_set;
        for (auto [a, b] : tree_edges) {
            tree_set.insert({std::min(a,b), std::max(a,b)});
        }

        const double query_weight = entry.frequency;

        for (int u = 0; u < vertex_count; ++u) {
            for (int v : out_neighbors[u]) {
                auto key = std::make_pair(std::min(u, v), std::max(u, v));
                if (tree_set.count(key)) continue;

                std::queue<int> pending;
                std::vector<int> parent(vertex_count, -1);
                std::vector<bool> seen(vertex_count, false);
                seen[u] = true;
                pending.push(u);
                bool found = false;
                while (!pending.empty() && !found) {
                    int current = pending.front(); pending.pop();
                    auto process = [&](int neighbor) {
                        if (found || seen[neighbor]) return;
                        if (current == u && neighbor == v) return;
                        if (current == v && neighbor == u) return;
                        seen[neighbor] = true;
                        parent[neighbor] = current;
                        if (neighbor == v) { found = true; return; }
                        pending.push(neighbor);
                    };
                    for (int neighbor : out_neighbors[current]) process(neighbor);
                    for (int neighbor : in_neighbors[current]) process(neighbor);
                }
                if (!found) continue;

                std::vector<int> path_labels;
                for (int vertex = v; vertex != -1; vertex = parent[vertex])
                    path_labels.push_back(query.vertex_labels()[vertex]);
                std::reverse(path_labels.begin(), path_labels.end());

                if (path_labels.size() == kMaxPathLength + 1) {
                    std::vector<int> reversed(path_labels.rbegin(), path_labels.rend());
                    frequencies[path_labels] += query_weight;
                    frequencies[reversed] += query_weight;
                    total_weight += 2.0 * query_weight;
                }
            }
        }
    }

    if (total_weight > 0.0) {
        for (auto& [labels, frequency] : frequencies) frequency /= total_weight;
    }
    return frequencies;
}

// A source record stores its match count and one entry per matched endpoint.

static std::size_t record_cost(double match_count) {
    std::size_t cost = sizeof(std::uint64_t);
    if (match_count > 0.0) {
        cost += static_cast<std::size_t>(std::ceil(match_count)) * sizeof(VertexId);
    }
    return cost;
}

static Summary select_under_budget(
    const BuildParams& params,
    const std::vector<std::vector<int>>& group_vertices,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    const std::vector<PathPattern>& patterns,
    const GroupPairCounts& path_counts,
    const GroupPairCounts& closed_path_counts,
    const N2DMap& n2d_map,
    const SourceCountMap& source_counts,
    const ReachWeights& reach_weights,
    const PathFrequencyMap& normalized_frequencies,
    const std::vector<int>& vertex_labels,
    const PathFrequencyMap& per_pattern_eta,
    const PathFrequencyMap& cyclic_frequencies,
    int threads) {

    const std::size_t count_bytes = sizeof(std::uint64_t);
    const std::size_t budget = params.extra_budget_bytes;

    auto candidates = collect_path_candidates(patterns, path_counts, num_groups,
                                     normalized_frequencies, per_pattern_eta);

    SourceCountIndex source_index;
    source_index.build(source_counts, num_groups);

    auto path_benefits = score_path_candidates(candidates, patterns, path_counts,
                                    closed_path_counts, n2d_map, cyclic_frequencies,
                                    group_vertices, reach_weights,
                                    source_index, num_groups, count_bytes, threads);

    RecordCandidates record_candidates;
    {
        const double record_oversample = 16.0;
        const std::size_t min_record_cost = sizeof(std::uint64_t);
        const std::size_t record_cap = std::max<std::size_t>(
            1,
            static_cast<std::size_t>(
                std::ceil(static_cast<double>(budget) / static_cast<double>(min_record_cost)) *
                record_oversample));

        std::vector<std::size_t> atomic_indices;
        atomic_indices.reserve(candidates.size());
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            const auto& candidate = candidates[index];
            if (candidate.is_atomic) {
                atomic_indices.push_back(index);
            }
        }

#ifdef _OPENMP
        int worker_count = std::min<int>(threads,
                                        static_cast<int>(std::max<std::size_t>(1, atomic_indices.size())));
#else
        int worker_count = 1;
#endif

        const std::size_t local_cap = std::max<std::size_t>(
            1024,
            (record_cap * 2) / static_cast<std::size_t>(std::max<int>(worker_count, 1)));

        using RecordQueue = std::priority_queue<
            RecordCandidate,
            std::vector<RecordCandidate>,
            RecordMinScore>;
        std::vector<RecordQueue> local_queues(worker_count);

#ifdef _OPENMP

        #pragma omp parallel for schedule(static) num_threads(worker_count)
#endif
        for (std::size_t position = 0; position < atomic_indices.size(); ++position) {
            std::size_t index = atomic_indices[position];
            const auto& candidate = candidates[index];
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            RecordQueue& local_queue = local_queues[tid];

            const auto& pattern = patterns[candidate.pattern_index];
            int source_label = pattern.vertex_labels[0];
            for (const auto& [V_i, V_j] : candidate.supported_pairs) {
                const auto& vertices = group_vertices[V_i];
                std::uint64_t total = path_counts.get(candidate.pattern_code, V_i, V_j);
                if (total == 0 || vertices.empty()) { continue; }
                double E_bar = static_cast<double>(total) / vertices.size();

                double D = std::max(source_skew_mass(
                    candidate.pattern_code, V_i, V_j, source_index, path_counts,
                    group_vertices, reach_weights), 1e-10);
                double frequency_over_D = candidate.frequency / D;

                const auto* counts = source_index.get(candidate.pattern_code, V_i, V_j);

                for (int u : vertices) {
                    if (vertex_labels[u] != source_label) continue;
                    double pi_u = reach_weights.get(u);
                    if (pi_u <= 0.0) continue;
                    double E_u = 0.0;
                    if (counts) {
                        auto found = counts->find(u);
                        if (found != counts->end()) E_u = static_cast<double>(found->second);
                    }
                    double diff = E_u - E_bar;
                    double benefit = frequency_over_D * pi_u * diff * diff;
                    std::size_t cost_bytes = record_cost(E_u);
                    if (benefit > 0.0) {
                        RecordCandidate entry{benefit, cost_bytes,
                                                 &candidate.pattern_code, V_i, V_j, u};
                        if (local_queue.size() < local_cap) {
                            local_queue.push(std::move(entry));
                        } else if (record_rank_less(local_queue.top(), entry)) {
                            local_queue.pop();
                            local_queue.push(std::move(entry));
                        }
                    }
                }
            }

        }

        RecordQueue global_queue;
        auto offer = [&](RecordCandidate entry) {
            if (global_queue.size() < record_cap) {
                global_queue.push(std::move(entry));
                return;
            }

            if (record_rank_less(global_queue.top(), entry)) {
                global_queue.pop();
                global_queue.push(std::move(entry));
            }
        };
        for (auto& queue : local_queues) {
            while (!queue.empty()) {
                RecordCandidate top = queue.top();
                queue.pop();
                offer(std::move(top));
            }
        }

        record_candidates.entries.reserve(global_queue.size());
        while (!global_queue.empty()) {
            record_candidates.entries.push_back(std::move(global_queue.top()));
            global_queue.pop();
        }
        std::sort(record_candidates.entries.begin(), record_candidates.entries.end(),
                  [](const auto& a, const auto& b) { return record_rank_less(b, a); });

    }

    double lambda_low = 1e-20;
    auto probe_low = select_at_threshold(
        lambda_low, candidates, path_benefits, record_candidates, patterns);
    if (probe_low.cost <= budget) {
        return assemble_summary(probe_low.paths, probe_low.records,
            group_vertices, vertex_group, num_groups,
            patterns, path_counts, source_counts);
    }

    double max_record_score = record_candidates.max_score();
    double max_path_score = 0.0;
    for (const auto& path : path_benefits) {
        if (path.cost > 0)
            max_path_score = std::max(max_path_score, path.benefit / static_cast<double>(path.cost));
    }
    double lambda_high = std::max(max_record_score, max_path_score) * 2.0;
    if (lambda_high < 1e-15) lambda_high = 1.0;

    double log_low = std::log(lambda_low);
    double log_high = std::log(lambda_high);
    Selection best;
    best.paths = select_atomic_patterns(candidates);
    best.cost = 0;
    std::size_t best_gap = budget;

    const std::size_t max_iter = 50;
    for (std::size_t iter = 0; iter < max_iter; ++iter) {
        double log_lambda = (log_low + log_high) / 2.0;
        double lambda = std::exp(log_lambda);
        auto trial = select_at_threshold(
            lambda, candidates, path_benefits, record_candidates, patterns);

        if (trial.cost <= budget) {
            std::size_t gap = budget - trial.cost;
            if (gap < best_gap) {
                best_gap = gap;
                best = std::move(trial);
            }
            log_high = log_lambda;
        } else {
            log_low = log_lambda;
        }

        if (log_high - log_low < 1e-3) break;
    }

    const std::size_t min_length2 = 10;
    if (!path_benefits.empty()) {
        std::size_t selected_before = 0;
        for (const auto& candidate : candidates) {
            if (candidate.is_atomic) continue;
            for (const auto& [V_i, V_j] : candidate.supported_pairs) {
                if (best.paths.is_selected(candidate.pattern_code, V_i, V_j)) {
                    ++selected_before; break;
                }
            }
        }
        if (selected_before < min_length2) {
            std::vector<std::size_t> path_order(path_benefits.size());
            std::iota(path_order.begin(), path_order.end(), 0);
            std::sort(path_order.begin(), path_order.end(),
                [&](std::size_t a, std::size_t b) {
                    double ratio_a = path_benefits[a].cost > 0 ? path_benefits[a].benefit / double(path_benefits[a].cost) : 0;
                    double ratio_b = path_benefits[b].cost > 0 ? path_benefits[b].benefit / double(path_benefits[b].cost) : 0;
                    return ratio_a > ratio_b;
                });
            std::size_t forced = 0;
            for (std::size_t index : path_order) {
                if (forced >= min_length2) break;
                const auto& path = path_benefits[index];
                const auto& candidate = candidates[path.candidate_index];
                bool already = false;
                for (const auto& [V_i, V_j] : candidate.supported_pairs) {
                    if (best.paths.is_selected(candidate.pattern_code, V_i, V_j)) {
                        already = true; break;
                    }
                }
                if (already) { ++forced; continue; }
                for (const auto& contribution : path.pair_contributions)
                    best.paths.select(candidate.pattern_code, contribution.src, contribution.dst);
                ++forced;
            }
            best.cost = selection_cost(patterns, best.paths, best.records, record_candidates);
        }
    }

    std::size_t remaining = (budget > best.cost) ? (budget - best.cost) : 0;
    if (remaining > 0) {
        auto unselected = record_candidates.unselected(best.records);
        for (const auto& record : unselected) {
            if (record.cost_bytes > remaining) continue;
            best.records.materialize(*record.pattern_code_ptr, record.V_i, record.V_j, record.u);
            remaining -= record.cost_bytes;
        }
        best.cost = selection_cost(patterns, best.paths, best.records, record_candidates);

    }

    return assemble_summary(best.paths, best.records,
        group_vertices, vertex_group, num_groups,
        patterns, path_counts, source_counts);
}

}

Summary select_statistics(
    const BuildParams& params,
    const DataGraph& graph,
    const Workload& workload,
    const std::vector<std::vector<int>>& group_vertices,
    const std::vector<GroupId>& vertex_group,
    std::size_t num_groups,
    const std::vector<PathPattern>& patterns,
    const PathStatistics& statistics,
    const ReachWeights& reach_weights) {

    auto normalized_frequencies = workload_path_frequencies(workload);
    const auto& vertex_labels_ref = graph.vertex_labels();

    PathFrequencyMap per_pattern_eta;
    for (const auto& pattern : patterns) {
        if (pattern.length() <= 1) continue;
        if (per_pattern_eta.count(pattern.vertex_labels)) continue;
        const auto& labels = pattern.vertex_labels;
        int first_label = labels[0], middle_label = labels[1], last_label = labels[2];
        double trigger_weight = 0.0, total_weight = 0.0;
        for (const auto& entry : workload.queries) {
            const auto& query = entry.query;
            int vertex_count = static_cast<int>(query.vertex_count());
            if (vertex_count < 3) continue;
            bool has_pattern_path = false;
            bool has_chain = false;
            for (int middle = 0; middle < vertex_count && !has_chain; ++middle) {
                if (query.vertex_labels()[middle] != middle_label) continue;
                std::set<int> neighbors;
                for (auto& edge : query.adjacency()[middle]) neighbors.insert(edge.to);
                for (auto& edge : query.reverse_adjacency()[middle]) neighbors.insert(edge.to);
                int first_count = 0;
                int last_count = 0;
                for (int neighbor : neighbors) {
                    int label = query.vertex_labels()[neighbor];
                    if (label == first_label) ++first_count;
                    if (label == last_label) ++last_count;
                }
                bool labels_match = (first_label == last_label)
                    ? (first_count >= 2)
                    : (first_count > 0 && last_count > 0);
                if (labels_match) has_pattern_path = true;
                if (neighbors.size() != 2 || !labels_match) continue;
                auto it = neighbors.begin();
                int first_neighbor = *it++, second_neighbor = *it;
                int first_neighbor_label = query.vertex_labels()[first_neighbor], second_neighbor_label = query.vertex_labels()[second_neighbor];
                if ((first_neighbor_label == first_label && second_neighbor_label == last_label) || (first_neighbor_label == last_label && second_neighbor_label == first_label))
                    has_chain = true;
            }
            if (has_pattern_path) total_weight += entry.frequency;
            if (has_chain) trigger_weight += entry.frequency;
        }
        double eta = (total_weight > 0.0) ? (trigger_weight / total_weight) : 0.0;
        per_pattern_eta[labels] = eta;
        std::vector<int> reversed(labels.rbegin(), labels.rend());
        per_pattern_eta[reversed] = eta;
    }

    N2DMap n2d_map;
    for (const auto& [closed_code, matrix] : statistics.closed_counts.counts) {
        for (GroupId s = 0; s < num_groups; ++s) {
            if (s >= matrix.size()) continue;
            for (GroupId t = 0; t < num_groups; ++t) {
                if (t >= matrix[s].size()) continue;
                if (matrix[s][t] > 0) {
                    N2DKey key{closed_code, s, t};
                    n2d_map[key] = static_cast<double>(matrix[s][t]);
                }
            }
        }
    }

    auto cyclic_frequencies = cyclic_path_frequencies(workload);

    return select_under_budget(
        params, group_vertices, vertex_group, num_groups,
        patterns, statistics.path_counts, statistics.closed_counts, n2d_map,
        statistics.source_counts, reach_weights,
        normalized_frequencies, vertex_labels_ref, per_pattern_eta, cyclic_frequencies,
        params.threads);
}

}
