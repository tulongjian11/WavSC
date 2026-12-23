#include "estimator_internal.hpp"

#include <deque>
#include <map>

namespace wavsc {

namespace {

constexpr std::size_t kInferenceBudget = 500;

std::uint64_t group_pair_key(GroupId a, GroupId b) {
    return (static_cast<std::uint64_t>(a) << 32) | b;
}

std::size_t directions_hash(const std::vector<int8_t>& directions) {
    std::size_t h = 0;
    for (auto d : directions) h = h * 3 + static_cast<std::size_t>(d + 1);
    return h;
}

std::string label_token(int label) {
    return (label >= 0) ? std::to_string(label) : "W";
}

}

// State columns share their group, probability mass and compact vertex distribution.

class PlanExecution {
public:
    PlanExecution(EstimatorImpl& estimator, const QueryGraph& query)
        : est_(estimator), summary_(estimator.summary_), query_(query) {}

    double run();

private:

    struct Source {
        int var{-1};
        int column{-1};
        bool forward{false};
    };

    struct ClosingEdge {
        int column{-1};
        struct Witness {
            std::vector<int8_t> directions;
            int mid_column{-1};
            std::string path_code;
            std::string closed_code;
        };
        std::vector<Witness> witnesses;
        std::unordered_map<std::size_t, std::vector<int>> mid_columns;
    };

    struct ClosingTable {
        std::vector<double> no_edge_2d;
        struct Factor3D {
            int mid_column;
            const std::vector<double>* table;
        };
        std::vector<Factor3D> factors_3d;
        std::vector<int> factor_group_sizes;
        std::deque<std::vector<double>> owned_tables;
    };

    struct Shortcut {
        int skipped{-1};
        int target{-1};
        int source_label{-1}, skipped_label{-1}, target_label{-1};
        bool first_forward{true}, second_forward{true};
        std::string path_code, path_reversed, path_flipped;
        std::string first_code, first_reversed, first_flipped;
        std::string second_code, second_reversed, second_flipped;

        std::vector<int> skipped_closing, target_closing;

        bool closes_source{false};
        int closing_label{-1};
        bool closing_from_end{true};
    };

    struct ShortcutFlow {
        double flow{0.0};
        CompactDistribution source_dist;
        CompactDistribution target_dist;
        bool has_dist{false};
        StitchedEndpoints stitched;
        std::unordered_map<VertexId, double> residual_boost;
        double average_residual{0.0};
        double path_count{0.0};
    };

    struct AtomicFlow {
        double flow{0.0};
        CompactDistribution source_dist;
        CompactDistribution target_dist;
        bool has_dist{false};
        const std::unordered_map<VertexId, std::vector<VertexId>>* endpoints{nullptr};
        double average_residual{0.0};
        double edge_count{0.0};
    };

    struct Extension {
        std::size_t state;
        GroupId target_group;
        GroupId source_group;
        double mass;
    };

    struct Selected {
        std::size_t extension;
        double scale;
    };

    struct NextStates {
        std::vector<std::vector<GroupId>> groups;
        std::vector<double> mass;
        std::vector<std::vector<CompactDistribution>> distributions;
    };

    struct WitnessGroup {
        int count{0};
        std::vector<std::vector<int>> vertex_sequences;
        const std::vector<double>* rates_3d{nullptr};
        std::vector<std::int32_t> mid_columns;
    };

    struct ClosingQuery {
        std::size_t a_column{0}, b_column{0};
        int a_label{-1}, b_label{-1};
        std::unordered_map<std::vector<int8_t>, WitnessGroup, DirectionsHash> witnesses;
        std::unordered_map<std::vector<int8_t>, double, DirectionsHash> direction_rates;
        std::string any_to_b;
    };

    bool start();
    bool has_unprocessed_edge(int var) const;
    void marginalize_finished_variables();
    void drop_column(std::size_t column);
    Source find_source(int var) const;

    bool shortcut_transition(int step, const Source& source);
    bool plan_shortcut(int step, const Source& source, Shortcut& s) const;
    std::uint64_t open_count(const Shortcut& s, GroupId sg, GroupId tg) const;
    std::uint64_t closed_count(const Shortcut& s, GroupId sg, GroupId tg) const;
    std::unordered_map<std::uint64_t, ShortcutFlow> shortcut_flows(const Shortcut& s, const Source& source);
    void keep_closed_endpoints(const Shortcut& s, const Source& source, GroupId sg, GroupId tg,
                               std::uint64_t open, std::uint64_t closed,
                               StitchedEndpoints& stitched,
                               std::unordered_map<VertexId, double>& residual_boost) const;
    double skipped_closure(const Shortcut& s, std::size_t state, GroupId sg, GroupId tg,
                           const std::vector<ClosingEdge>& edges,
                           const std::vector<ClosingTable>& tables) const;
    std::vector<ClosingEdge> closing_edges(int endpoint, const std::vector<int>& others,
                                           const std::unordered_set<long long>& processed,
                                           int old_active_size) const;
    std::vector<ClosingTable> closing_tables(const std::vector<ClosingEdge>& edges) const;
    std::vector<double> rates_2d(const std::vector<int8_t>& directions) const;
    std::vector<double> rates_2d(const std::vector<int8_t>& directions,
                                 const std::string& path_code,
                                 const std::string& closed_code) const;
    std::vector<double> rates_3d(const std::vector<int8_t>& directions,
                                 const std::vector<double>& fallback_2d) const;
    double no_edge_probability(const ClosingTable& table, std::size_t state,
                               std::size_t endpoint_group, GroupId other_group) const;

    void atomic_transition(int var, const Source& source);
    std::string atomic_edge_code(int var, const Source& source) const;
    std::unordered_map<std::uint64_t, AtomicFlow> atomic_flows(int var, const Source& source);
    std::vector<Selected> select_extensions(const std::vector<Extension>& extensions);

    void resample(int source_column);
    void apply_closing_edges();
    double closing_probability(const ClosingQuery& edge, std::size_t state) const;

    std::vector<int8_t> normalized(const std::vector<int8_t>& directions) const;
    std::size_t group_size(GroupId group) const;
    CompactDistribution* distribution_at(std::size_t state, int column, bool fall_back_to_first);

    EstimatorImpl& est_;
    const Summary& summary_;
    const QueryGraph& query_;

    std::vector<int> order_;
    std::vector<std::vector<GroupId>> candidates_;
    std::vector<int> active_;
    std::unordered_set<long long> processed_;

    std::vector<std::vector<GroupId>> groups_;
    std::vector<double> mass_;
    std::vector<std::vector<CompactDistribution>> distributions_;

    int depth_{0};
    // Endpoint lists are used until the first edge transition without any.
    bool bayesian_chain_{true};
    bool update_distributions_{false};
};

double EstimatorImpl::execute(const QueryGraph& query) {
    return PlanExecution(*this, query).run();
}

double PlanExecution::run() {
    if (!start()) return 0.0;
    const int n = static_cast<int>(query_.vertex_count());

    for (int step = 1; step < n; ++step) {
        marginalize_finished_variables();
        if (groups_.empty()) return 0.0;

        int var = order_[step];
        Source source = find_source(var);
        if (source.column < 0) return 0.0;

        update_distributions_ = (depth_ <= kMaterializationDepth);

        bool shortcut = step + 1 < n && shortcut_transition(step, source);
        if (shortcut) {
            ++step;
        } else {
            processed_.insert(source.forward ? edge_key(source.var, var) : edge_key(var, source.var));
            active_.push_back(var);
            atomic_transition(var, source);
        }

        if (groups_.empty()) return 0.0;
        ++depth_;

        if (groups_.size() > kInferenceBudget) resample(source.column);
        apply_closing_edges();
    }

    double estimate = 0.0;
    for (double m : mass_) estimate += m;
    return estimate;
}

bool PlanExecution::start() {
    const int n = static_cast<int>(query_.vertex_count());
    if (n == 0) return false;

    order_ = plan_elimination_order(query_, summary_);
    if (order_.empty() || static_cast<int>(order_.size()) != n) return false;

    uint64_t seed = summary_.params.seed;
    for (int i = 0; i < n; ++i)
        seed = seed * 2654435761ULL + static_cast<uint64_t>(order_[i])
             + static_cast<uint64_t>(query_.vertex_labels()[order_[i]]) * 65537ULL;
    est_.sampling_rng_.seed(static_cast<unsigned>(seed & 0xFFFFFFFF));

    candidates_.assign(query_.vertex_count(), {});
    for (std::size_t v = 0; v < query_.vertex_count(); ++v) {
        int label = query_.vertex_labels()[v];
        auto it = (label == -1) ? summary_.label_groups.end() : summary_.label_groups.find(label);
        if (it != summary_.label_groups.end()) {
            candidates_[v] = it->second;
        } else {
            for (GroupId g = 0; g < summary_.group_vertices.size(); ++g)
                candidates_[v].push_back(g);
        }
    }

    int first = order_[0];
    int first_label = query_.vertex_labels()[first];
    for (GroupId g : candidates_[first]) {
        std::size_t size = (first_label >= 0) ? summary_.group_label_count(g, first_label)
                                              : group_size(g);
        if (size == 0) continue;
        groups_.push_back({g});
        mass_.push_back(static_cast<double>(size));
        CompactDistribution d;
        d.init_uniform(size, g, first_label);
        distributions_.push_back({d});
    }
    if (groups_.empty()) return false;

    active_.push_back(first);
    return true;
}

bool PlanExecution::has_unprocessed_edge(int var) const {
    for (const auto& e : query_.adjacency()[var])
        if (!processed_.count(edge_key(var, e.to))) return true;
    for (const auto& e : query_.reverse_adjacency()[var])
        if (!processed_.count(edge_key(e.to, var))) return true;
    return false;
}

void PlanExecution::marginalize_finished_variables() {
    const std::vector<int> snapshot = active_;
    for (int var : snapshot) {
        if (has_unprocessed_edge(var)) continue;
        auto it = std::find(active_.begin(), active_.end(), var);
        if (it == active_.end()) continue;
        std::size_t column = static_cast<std::size_t>(std::distance(active_.begin(), it));
        active_.erase(it);
        drop_column(column);
    }
}

void PlanExecution::drop_column(std::size_t column) {
    struct Merged {
        double mass{0.0};
        std::vector<std::pair<std::size_t, double>> members;
    };
    std::map<std::vector<GroupId>, Merged> merged;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        std::vector<GroupId> key;
        key.reserve(groups_[i].size() - 1);
        for (std::size_t j = 0; j < groups_[i].size(); ++j)
            if (j != column) key.push_back(groups_[i][j]);
        auto& m = merged[key];
        m.mass += mass_[i];
        m.members.emplace_back(i, mass_[i]);
    }

    std::vector<std::vector<GroupId>> groups;
    std::vector<double> mass;
    std::vector<std::vector<CompactDistribution>> distributions;
    groups.reserve(merged.size());
    mass.reserve(merged.size());
    distributions.reserve(merged.size());
    for (auto& [key, m] : merged) {
        groups.push_back(key);
        mass.push_back(m.mass);
        const auto& first = distributions_[m.members[0].first];
        if (m.members.size() == 1) {
            auto dists = first;
            if (column < dists.size()) dists.erase(dists.begin() + static_cast<std::ptrdiff_t>(column));
            distributions.push_back(std::move(dists));
            continue;
        }
        std::vector<CompactDistribution> combined;
        combined.reserve(first.size() > 0 ? first.size() - 1 : 0);
        for (std::size_t j = 0; j < first.size(); ++j) {
            if (j == column) continue;
            CompactDistribution d = first[j];
            double accumulated = m.members[0].second;
            for (std::size_t k = 1; k < m.members.size(); ++k) {
                const auto& other = distributions_[m.members[k].first];
                if (j < other.size()) {
                    d = merge_distributions(d, accumulated, other[j], m.members[k].second);
                    accumulated += m.members[k].second;
                }
            }
            combined.push_back(std::move(d));
        }
        distributions.push_back(std::move(combined));
    }
    groups_ = std::move(groups);
    mass_ = std::move(mass);
    distributions_ = std::move(distributions);
}

PlanExecution::Source PlanExecution::find_source(int var) const {
    Source source;
    for (int neighbor : query_neighbors(query_, var)) {
        auto it = std::find(active_.begin(), active_.end(), neighbor);
        if (it != active_.end()) {
            source.var = neighbor;
            source.column = static_cast<int>(std::distance(active_.begin(), it));
            source.forward = has_directed_edge(query_, neighbor, var);
            break;
        }
    }
    return source;
}

std::vector<int8_t> PlanExecution::normalized(const std::vector<int8_t>& directions) const {
    if (!summary_.undirected) return directions;
    return std::vector<int8_t>(directions.size(), int8_t{1});
}

std::size_t PlanExecution::group_size(GroupId group) const {
    return (group < summary_.group_vertices.size()) ? summary_.group_vertices[group].size() : 0;
}

CompactDistribution* PlanExecution::distribution_at(std::size_t state, int column, bool fall_back_to_first) {
    auto& dists = distributions_[state];
    if (dists.empty()) return nullptr;
    CompactDistribution* d = nullptr;
    if (column < static_cast<int>(dists.size())) d = &dists[column];
    else if (fall_back_to_first) d = &dists[0];
    if (!d || d->empty()) return nullptr;
    return d;
}

bool PlanExecution::shortcut_transition(int step, const Source& source) {
    Shortcut s;
    if (!plan_shortcut(step, source, s)) return false;

    std::unordered_set<long long> processed_to_skipped = processed_;
    processed_to_skipped.insert(s.first_forward ? edge_key(source.var, s.skipped)
                                                : edge_key(s.skipped, source.var));
    std::vector<long long> consumed;
    consumed.push_back(s.first_forward ? edge_key(source.var, s.skipped) : edge_key(s.skipped, source.var));
    consumed.push_back(s.second_forward ? edge_key(s.skipped, s.target) : edge_key(s.target, s.skipped));
    if (s.closes_source) {
        consumed.push_back(edge_key(s.target, source.var));
        consumed.push_back(edge_key(source.var, s.target));
    }
    for (int other : s.skipped_closing) {
        consumed.push_back(edge_key(s.skipped, other));
        consumed.push_back(edge_key(other, s.skipped));
    }
    for (int other : s.target_closing) {
        consumed.push_back(edge_key(s.target, other));
        consumed.push_back(edge_key(other, s.target));
    }
    for (long long key : consumed) processed_.insert(key);

    const int old_active_size = static_cast<int>(active_.size());
    active_.push_back(s.target);

    auto skipped_edges = closing_edges(s.skipped, s.skipped_closing, processed_to_skipped, old_active_size);
    std::unordered_set<long long> processed_to_target = processed_to_skipped;
    processed_to_target.insert(s.second_forward ? edge_key(s.skipped, s.target)
                                                : edge_key(s.target, s.skipped));
    auto target_edges = closing_edges(s.target, s.target_closing, processed_to_target, old_active_size);
    auto skipped_tables = closing_tables(skipped_edges);
    auto target_tables = closing_tables(target_edges);

    auto flows = shortcut_flows(s, source);

    NextStates next;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        GroupId sg = groups_[i][source.column];
        for (GroupId tg : candidates_[s.target]) {
            auto fit = flows.find(group_pair_key(sg, tg));
            if (fit == flows.end() || fit->second.flow <= 0) continue;
            const ShortcutFlow& entry = fit->second;

            double closure = skipped_closure(s, i, sg, tg, skipped_edges, skipped_tables);
            double target_closure = 1.0;
            for (std::size_t k = 0; k < target_tables.size(); ++k) {
                GroupId other = groups_[i][target_edges[k].column];
                target_closure *= (1.0 - no_edge_probability(target_tables[k], i, tg, other));
            }
            closure *= target_closure;

            if (!entry.stitched.empty() || !entry.residual_boost.empty()) {
                bool has_dists = !distributions_[i].empty();
                const CompactDistribution* d = distribution_at(i, source.column, true);
                const auto* boost = entry.residual_boost.empty() ? nullptr : &entry.residual_boost;

                double flow = shortcut_flow_bayesian(
                    summary_, entry.stitched, sg, s.source_label, d, entry.flow,
                    static_cast<std::uint64_t>(entry.path_count), boost);
                if (flow <= 0) continue;
                double scaled = flow * closure;
                if (scaled <= 0.0) continue;

                next.groups.push_back(groups_[i]);
                next.groups.back().push_back(tg);
                next.mass.push_back(mass_[i] * scaled);
                auto dists = has_dists ? distributions_[i]
                                       : std::vector<CompactDistribution>(source.column + 1);
                dists[source.column] = source_distribution_shortcut(
                    summary_, entry.stitched, sg, s.source_label, d, entry.average_residual, boost);
                dists.push_back(target_distribution_shortcut(
                    summary_, entry.stitched, sg, tg, s.source_label, s.target_label, d,
                    entry.average_residual, boost));
                next.distributions.push_back(std::move(dists));
            } else {
                double scaled = entry.flow * closure;
                if (scaled <= 0.0) continue;

                next.groups.push_back(groups_[i]);
                next.groups.back().push_back(tg);
                next.mass.push_back(mass_[i] * scaled);

                if (update_distributions_) {
                    auto dists = distributions_[i];
                    if (entry.has_dist) {
                        if (source.column >= 0 && source.column < static_cast<int>(dists.size()))
                            dists[source.column] = entry.source_dist;
                        dists.push_back(entry.target_dist);
                    } else {
                        std::size_t size = (s.target_label >= 0)
                            ? summary_.group_label_count(tg, s.target_label)
                            : group_size(tg);
                        CompactDistribution uniform;
                        uniform.init_uniform(size, tg, s.target_label);
                        dists.push_back(std::move(uniform));
                    }
                    next.distributions.push_back(std::move(dists));
                }
            }
        }
    }

    const bool has_stitched = std::any_of(flows.begin(), flows.end(),
        [](const auto& item) { return !item.second.stitched.empty(); });
    if (!update_distributions_ && !has_stitched) {
        next.distributions.clear();
        next.distributions.resize(next.groups.size());
    } else if (!update_distributions_ && has_stitched) {
        update_distributions_ = true;
    }

    if (next.groups.empty()) {
        active_.pop_back();
        for (long long key : consumed) processed_.erase(key);
        return false;
    }

    groups_ = std::move(next.groups);
    mass_ = std::move(next.mass);
    distributions_ = std::move(next.distributions);
    ++depth_;
    return true;
}

bool PlanExecution::plan_shortcut(int step, const Source& source, Shortcut& s) const {
    s.skipped = order_[step];
    s.target = order_[step + 1];
    s.skipped_label = query_.vertex_labels()[s.skipped];

    std::unordered_set<int> active_set(active_.begin(), active_.end());
    bool skipped_reaches_source = false;
    bool skipped_reaches_target = false;
    int inactive_neighbors = 0;
    for (int nb : query_neighbors(query_, s.skipped)) {
        if (nb == source.var) { skipped_reaches_source = true; continue; }
        if (!active_set.count(nb)) {
            ++inactive_neighbors;
            if (nb == s.target) skipped_reaches_target = true;
        } else if (!processed_.count(edge_key(s.skipped, nb)) && !processed_.count(edge_key(nb, s.skipped))) {
            s.skipped_closing.push_back(nb);
        }
    }
    if (!skipped_reaches_source || !skipped_reaches_target || inactive_neighbors != 1) return false;

    s.target_label = query_.vertex_labels()[s.target];
    s.source_label = query_.vertex_labels()[source.var];
    s.first_forward = has_directed_edge(query_, source.var, s.skipped);
    s.second_forward = has_directed_edge(query_, s.skipped, s.target);
    if (summary_.undirected) { s.first_forward = true; s.second_forward = true; }

    s.path_code = build_directed_pattern_code(
        {s.source_label, s.skipped_label, s.target_label}, {s.first_forward, s.second_forward},
        est_.path_edge_labels({source.var, s.skipped, s.target}, {s.first_forward, s.second_forward}));
    s.path_reversed = reverse_directed_pattern_code(s.path_code);
    s.path_flipped = flip_arrow_direction(s.path_code);

    s.first_code = build_directed_pattern_code(
        {s.source_label, s.skipped_label}, {s.first_forward},
        est_.single_edge_label(source.var, s.skipped, s.first_forward));
    s.first_reversed = reverse_directed_pattern_code(s.first_code);
    s.first_flipped = flip_arrow_direction(s.first_code);
    s.second_code = build_directed_pattern_code(
        {s.skipped_label, s.target_label}, {s.second_forward},
        est_.single_edge_label(s.skipped, s.target, s.second_forward));
    s.second_reversed = reverse_directed_pattern_code(s.second_code);
    s.second_flipped = flip_arrow_direction(s.second_code);

    bool supported = false;
    for (GroupId sg : candidates_[source.var]) {
        if (supported) break;
        for (GroupId tg : candidates_[s.target]) {
            if (open_count(s, sg, tg) > 0) { supported = true; break; }
        }
    }
    if (!supported) return false;

    bool target_reaches_source = false;
    for (int nb : query_neighbors(query_, s.target)) {
        if (nb == s.skipped) continue;
        if (active_set.count(nb) && !processed_.count(edge_key(s.target, nb))
            && !processed_.count(edge_key(nb, s.target))) {
            if (nb == source.var) target_reaches_source = true;
            else s.target_closing.push_back(nb);
        }
    }
    bool end_to_start = has_directed_edge(query_, s.target, source.var)
        && !processed_.count(edge_key(s.target, source.var));
    bool start_to_end = has_directed_edge(query_, source.var, s.target)
        && !processed_.count(edge_key(source.var, s.target));
    if (end_to_start && start_to_end) return false;
    if (target_reaches_source) {
        s.closes_source = true;
        if (!end_to_start && !start_to_end) return false;
        s.closing_from_end = end_to_start;
        s.closing_label = est_.query_edge_label(end_to_start ? s.target : source.var,
                                                end_to_start ? source.var : s.target);
        if (s.closing_label < 0) return false;
    }
    return true;
}

std::uint64_t PlanExecution::open_count(const Shortcut& s, GroupId sg, GroupId tg) const {
    std::uint64_t c = summary_.path_counts.get(s.path_code, sg, tg);
    if (c == 0) c = summary_.path_counts.get(s.path_reversed, tg, sg);
    if (c == 0) c = summary_.path_counts.get(s.path_flipped, sg, tg);
    return c;
}

std::uint64_t PlanExecution::closed_count(const Shortcut& s, GroupId sg, GroupId tg) const {
    std::uint64_t c = summary_.closed_path_counts.get(
        closed_pattern_code(s.path_code, s.closing_label, s.closing_from_end), sg, tg);
    if (c == 0 && !s.path_reversed.empty())
        c = summary_.closed_path_counts.get(
            closed_pattern_code(s.path_reversed, s.closing_label, !s.closing_from_end), tg, sg);
    if (c == 0 && !s.path_flipped.empty())
        c = summary_.closed_path_counts.get(
            closed_pattern_code(s.path_flipped, s.closing_label, s.closing_from_end), sg, tg);
    return c;
}

std::unordered_map<std::uint64_t, PlanExecution::ShortcutFlow> PlanExecution::shortcut_flows(
    const Shortcut& s, const Source& source) {

    const bool beyond_materialization = (depth_ >= kMaterializationDepth);
    std::unordered_map<std::uint64_t, ShortcutFlow> flows;
    std::unordered_set<GroupId> source_groups;
    for (std::size_t i = 0; i < groups_.size(); ++i)
        source_groups.insert(groups_[i][source.column]);

    for (GroupId sg : source_groups) {
        std::size_t size = group_size(sg);
        if (size == 0) continue;
        std::size_t effective = size;
        if (s.source_label >= 0) {
            std::size_t lc = summary_.group_label_count(sg, s.source_label);
            if (lc > 0) effective = lc;
        }
        for (GroupId tg : candidates_[s.target]) {
            std::uint64_t open = open_count(s, sg, tg);
            std::uint64_t count = s.closes_source ? closed_count(s, sg, tg) : open;
            if (count == 0) continue;

            double average_flow = static_cast<double>(count) / static_cast<double>(effective);

            StitchedEndpoints stitched;
            std::unordered_map<VertexId, double> residual_boost;
            if (bayesian_chain_ && !beyond_materialization) {
                stitched = stitch_endpoint_lists(
                    summary_, sg, candidates_[s.skipped], tg,
                    s.source_label, s.skipped_label,
                    s.first_code, s.first_flipped, s.second_code, s.second_flipped,
                    &residual_boost);
            }

            if (s.closes_source && !stitched.empty()) {
                keep_closed_endpoints(s, source, sg, tg, open, count, stitched, residual_boost);
            } else if (s.closes_source && stitched.empty() && !residual_boost.empty()) {
                double closure_scale = (open > 0)
                    ? static_cast<double>(count) / static_cast<double>(open) : 0.0;
                for (auto& [u, boost] : residual_boost) boost *= closure_scale;
            }

            ShortcutFlow entry;
            if (!stitched.empty() || !residual_boost.empty()) {
                const auto* boost = residual_boost.empty() ? nullptr : &residual_boost;
                double average_residual = 0.0;
                shortcut_flow_bayesian(summary_, stitched, sg, s.source_label,
                    nullptr, average_flow, count, boost, &average_residual);
                double weighted = 0, weight_sum = 0;
                for (std::size_t i = 0; i < groups_.size(); ++i) {
                    if (groups_[i][source.column] != sg) continue;
                    const CompactDistribution* d = distribution_at(i, source.column, true);
                    double f = shortcut_flow_bayesian(summary_, stitched, sg, s.source_label,
                        d, average_flow, count, boost);
                    weighted += mass_[i] * f;
                    weight_sum += mass_[i];
                }
                entry.flow = (weight_sum > 0) ? weighted / weight_sum : average_flow;
                entry.stitched = std::move(stitched);
                entry.residual_boost = std::move(residual_boost);
                entry.average_residual = average_residual;
                entry.path_count = static_cast<double>(count);
            } else if (beyond_materialization || s.closes_source) {
                entry.flow = average_flow;
            } else {
                AtomicTransition transition;
                transition.source_group = sg;
                transition.target_group = tg;
                transition.pattern_code = s.path_code;

                double weighted = 0, weight_sum = 0;
                CompactDistribution* first_dist = nullptr;
                for (std::size_t i = 0; i < groups_.size(); ++i) {
                    if (groups_[i][source.column] != sg) continue;
                    CompactDistribution* d = distribution_at(i, source.column, false);
                    if (!d) continue;
                    double f = est_.atomic_flow_from_counts(transition, *d, depth_);
                    if (f <= 0.0) f = average_flow;
                    weighted += mass_[i] * f;
                    weight_sum += mass_[i];
                    if (!first_dist) first_dist = d;
                }
                double flow = (weight_sum > 0) ? (weighted / weight_sum) : average_flow;
                if (flow <= 0.0) flow = average_flow;
                entry.flow = flow;
                if (update_distributions_ && first_dist) {
                    entry.source_dist = est_.source_distribution_from_counts(transition, *first_dist);
                    entry.target_dist = est_.target_distribution_from_counts(transition);
                    entry.has_dist = true;
                }
            }
            flows[group_pair_key(sg, tg)] = std::move(entry);
        }
    }
    return flows;
}

void PlanExecution::keep_closed_endpoints(const Shortcut& s, const Source& source,
                                          GroupId sg, GroupId tg,
                                          std::uint64_t open, std::uint64_t closed,
                                          StitchedEndpoints& stitched,
                                          std::unordered_map<VertexId, double>& residual_boost) const {
    std::string closing_code = s.closing_from_end
        ? build_directed_pattern_code({s.target_label, s.source_label}, {true},
            est_.single_edge_label(s.target, source.var, true))
        : build_directed_pattern_code({s.source_label, s.target_label}, {true},
            est_.single_edge_label(source.var, s.target, true));
    std::string closing_flipped = flip_arrow_direction(closing_code);
    const auto* closing_lists = summary_.source_records.endpoint_lists(closing_code, tg, sg);
    if (!closing_lists || closing_lists->empty())
        closing_lists = summary_.source_records.endpoint_lists(closing_flipped, tg, sg);

    // 1: edge present, 0: edge absent, -1: source record unavailable.
    auto confirms = [&](VertexId u, VertexId w) -> int {
        if (!closing_lists) return -1;
        auto wit = closing_lists->find(w);
        if (wit == closing_lists->end()) return -1;
        for (VertexId back : wit->second)
            if (back == u) return 1;
        return 0;
    };

    double confirmed = 0;
    std::size_t unknown = 0;
    std::size_t stitched_total = 0;
    for (auto& [u, endpoints] : stitched) {
        stitched_total += endpoints.size();
        for (const auto& [w, weight] : endpoints) {
            int c = confirms(u, w);
            if (c == 1) confirmed += 1.0;
            else if (c < 0) unknown++;
        }
    }

    double remaining_closed = static_cast<double>(closed) - confirmed;
    if (remaining_closed < 0) remaining_closed = 0;
    double residual_open = static_cast<double>(open) - static_cast<double>(stitched_total);
    if (residual_open < 0) residual_open = 0;
    double unaccounted = static_cast<double>(unknown) + residual_open;
    double unknown_weight = (unaccounted > 0) ? remaining_closed / unaccounted : 0.0;

    for (auto& [u, endpoints] : stitched) {
        if (endpoints.empty()) continue;
        std::vector<std::pair<VertexId, double>> kept;
        for (const auto& [w, weight] : endpoints) {
            int c = confirms(u, w);
            if (c == 1) kept.emplace_back(w, 1.0);
            else if (c < 0 && unknown_weight > 0) kept.emplace_back(w, unknown_weight);
        }
        if (kept.empty()) endpoints.clear();
        else endpoints = std::move(kept);
    }
    for (auto& [u, boost] : residual_boost) boost *= unknown_weight;
}

double PlanExecution::skipped_closure(const Shortcut& s, std::size_t state, GroupId sg, GroupId tg,
                                      const std::vector<ClosingEdge>& edges,
                                      const std::vector<ClosingTable>& tables) const {
    if (tables.empty()) return 1.0;
    double numer = 0.0, denom = 0.0;
    for (int mg = 0; mg < static_cast<int>(summary_.num_groups); ++mg) {
        std::uint64_t c1 = summary_.path_counts.get(s.first_code, sg, mg);
        if (c1 == 0) c1 = summary_.path_counts.get(s.first_reversed, mg, sg);
        std::uint64_t c2 = summary_.path_counts.get(s.second_code, mg, tg);
        if (c2 == 0) c2 = summary_.path_counts.get(s.second_reversed, tg, mg);
        double first = static_cast<double>(c1);
        double second = static_cast<double>(c2);
        if (first <= 0.0 || second <= 0.0) continue;
        std::size_t mid_size = (s.skipped_label >= 0)
            ? summary_.group_label_count(static_cast<GroupId>(mg), s.skipped_label)
            : group_size_or_one(summary_, static_cast<GroupId>(mg));
        if (mid_size == 0) mid_size = 1;
        double paths = first * second / static_cast<double>(mid_size);
        double closure = 1.0;
        for (std::size_t k = 0; k < tables.size(); ++k) {
            GroupId other = groups_[state][edges[k].column];
            closure *= (1.0 - no_edge_probability(tables[k], state, mg, other));
        }
        numer += paths * closure;
        denom += paths;
    }
    return (denom > 0.0) ? numer / denom : 0.0;
}

std::vector<PlanExecution::ClosingEdge> PlanExecution::closing_edges(
    int endpoint, const std::vector<int>& others,
    const std::unordered_set<long long>& processed, int old_active_size) const {

    const int max_cycle = summary_.params.max_cycle_size > 0 ? summary_.params.max_cycle_size : 4;
    auto column_of = [&](int var) -> int {
        auto it = std::find(active_.begin(), active_.end(), var);
        if (it == active_.end()) return -1;
        int column = static_cast<int>(std::distance(active_.begin(), it));
        return column < old_active_size ? column : -1;
    };

    std::vector<ClosingEdge> edges;
    for (int other : others) {
        auto it = std::find(active_.begin(), active_.end(), other);
        if (it == active_.end()) continue;
        ClosingEdge edge;
        edge.column = static_cast<int>(std::distance(active_.begin(), it));

        auto paths = witness_paths(endpoint, other, max_cycle, query_, processed);
        if (paths.empty()) {
            bool forward = has_directed_edge(query_, endpoint, other);
            paths.push_back({{static_cast<int8_t>(forward ? 0 : 1)}, {endpoint, other}});
        }

        bool has_long = false;
        for (const auto& p : paths)
            if (p.dirs.size() >= 2) { has_long = true; break; }
        if (has_long) {
            paths.erase(std::remove_if(paths.begin(), paths.end(),
                                       [](const WitnessPath& p) { return p.dirs.size() < 2; }),
                        paths.end());
        }

        if (!summary_.closure_rates_3d.empty()) {
            for (const auto& p : paths) {
                if (p.vertices.size() < 3) continue;
                int column = column_of(p.vertices[1]);
                if (column >= 0) edge.mid_columns[directions_hash(normalized(p.dirs))].push_back(column);
            }
        }

        if (paths.size() > 1) {
            std::sort(paths.begin(), paths.end(), [](const WitnessPath& a, const WitnessPath& b) {
                return a.dirs.size() < b.dirs.size();
            });
            std::vector<WitnessPath> deduped;
            std::unordered_set<std::size_t> seen;
            for (auto& p : paths) {
                if (seen.insert(directions_hash(p.dirs)).second) deduped.push_back(std::move(p));
            }
            paths = std::move(deduped);
        }

        for (auto& p : paths) {
            ClosingEdge::Witness w;
            w.directions = normalized(p.dirs);
            if (p.vertices.size() >= 3) w.mid_column = column_of(p.vertices[1]);
            if (w.directions.size() == 2 && p.vertices.size() == 3) {
                int a = p.vertices[0], b = p.vertices[1], c = p.vertices[2];
                int la = query_.vertex_labels()[a];
                int lb = query_.vertex_labels()[b];
                int lc = query_.vertex_labels()[c];
                if (la >= 0 && lb >= 0 && lc >= 0) {
                    std::vector<bool> forward = {w.directions[0] == 0, w.directions[1] == 0};
                    w.path_code = build_directed_pattern_code(
                        {la, lb, lc}, forward, est_.path_edge_labels({a, b, c}, forward));
                    bool from_end = has_directed_edge(query_, c, a);
                    bool from_start = has_directed_edge(query_, a, c);
                    if (from_end && !from_start) {
                        int label = est_.query_edge_label(c, a);
                        if (label >= 0) w.closed_code = closed_pattern_code(w.path_code, label, true);
                    } else if (from_start && !from_end) {
                        int label = est_.query_edge_label(a, c);
                        if (label >= 0) w.closed_code = closed_pattern_code(w.path_code, label, false);
                    }
                }
            }
            edge.witnesses.push_back(std::move(w));
        }
        edges.push_back(std::move(edge));
    }
    return edges;
}

std::vector<double> PlanExecution::rates_2d(const std::vector<int8_t>& directions) const {
    double direction_rate = -1.0, length_rate = -1.0;
    {
        auto it = summary_.closure_rates_2d.find(Bucket2D{directions, {-1, -1}});
        if (it != summary_.closure_rates_2d.end()) direction_rate = std::clamp(it->second, 0.0, 1.0);
    }
    {
        auto it = summary_.closure_rates_by_length.find(static_cast<int>(directions.size()));
        if (it != summary_.closure_rates_by_length.end()) length_rate = std::clamp(it->second, 0.0, 1.0);
    }
    double fallback = (direction_rate >= 0) ? direction_rate : (length_rate >= 0) ? length_rate : 0.0;

    const int n = static_cast<int>(summary_.num_groups);
    Bucket2D key{directions, {0, 0}};
    std::vector<double> table(static_cast<std::size_t>(n) * n);
    for (int a = 0; a < n; ++a) {
        key.groups.first = a;
        for (int b = 0; b < n; ++b) {
            key.groups.second = b;
            auto it = summary_.closure_rates_2d.find(key);
            table[a * n + b] = (it != summary_.closure_rates_2d.end())
                ? std::clamp(it->second, 0.0, 1.0) : fallback;
        }
    }
    return table;
}

std::vector<double> PlanExecution::rates_2d(const std::vector<int8_t>& directions,
                                            const std::string& path_code,
                                            const std::string& closed_code) const {
    auto table = rates_2d(directions);
    if (path_code.empty() || closed_code.empty()) return table;
    if (summary_.closed_path_counts.counts.count(closed_code) == 0) return table;
    const int n = static_cast<int>(summary_.num_groups);
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            std::uint64_t open = summary_.path_counts.get(path_code, a, b);
            if (open == 0) continue;
            std::uint64_t closed = summary_.closed_path_counts.get(closed_code, a, b);
            if (closed > 0)
                table[a * n + b] = std::clamp(static_cast<double>(closed) / static_cast<double>(open), 0.0, 1.0);
        }
    }
    return table;
}

std::vector<double> PlanExecution::rates_3d(const std::vector<int8_t>& directions,
                                            const std::vector<double>& fallback_2d) const {
    const std::size_t n = summary_.num_groups;
    const std::size_t n2 = n * n;
    std::vector<double> table(n2 * n);
    const std::vector<double>* stored = nullptr;
    if (directions.size() >= 2 && !summary_.closure_rates_3d.empty()) {
        auto it = est_.closure_rates_3d_index_.find(encode_directions(directions));
        if (it != est_.closure_rates_3d_index_.end()) stored = &it->second;
    }
    if (stored) {
        for (std::size_t i = 0; i < n2 * n; ++i) {
            double rate = (*stored)[i];
            table[i] = (rate >= 0.0) ? rate : fallback_2d[(i / n2) * n + (i % n)];
        }
    } else {
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t m = 0; m < n; ++m)
                for (std::size_t b = 0; b < n; ++b)
                    table[a * n2 + m * n + b] = fallback_2d[a * n + b];
    }
    return table;
}

std::vector<PlanExecution::ClosingTable> PlanExecution::closing_tables(
    const std::vector<ClosingEdge>& edges) const {

    const bool has_3d = !summary_.closure_rates_3d.empty();
    const std::size_t n = summary_.num_groups;
    std::vector<ClosingTable> tables;
    if (edges.empty()) return tables;
    tables.resize(edges.size());
    for (std::size_t k = 0; k < edges.size(); ++k) {
        auto& table = tables[k];
        std::vector<std::vector<double>> tables_2d;

        auto witness_rates_2d = [&](const ClosingEdge::Witness& w) {
            return (!w.path_code.empty() && !w.closed_code.empty())
                ? rates_2d(w.directions, w.path_code, w.closed_code)
                : rates_2d(w.directions);
        };
        auto no_edge_3d = [&](const ClosingEdge::Witness& w, const std::vector<double>& rates) {
            auto t = rates_3d(w.directions, rates);
            for (auto& value : t) value = 1.0 - value;
            table.owned_tables.push_back(std::move(t));
            return &table.owned_tables.back();
        };

        for (const auto& w : edges[k].witnesses) {
            auto rates = witness_rates_2d(w);
            if (has_3d && w.mid_column >= 0 && w.directions.size() >= 2) {
                table.factors_3d.push_back({w.mid_column, no_edge_3d(w, rates)});
            } else {
                tables_2d.push_back(std::move(rates));
            }
        }

        if (has_3d && !edges[k].mid_columns.empty()) {
            table.factors_3d.clear();
            table.factor_group_sizes.clear();
            for (const auto& w : edges[k].witnesses) {
                auto mit = edges[k].mid_columns.find(directions_hash(w.directions));
                if (mit == edges[k].mid_columns.end() || mit->second.empty()) continue;
                const auto* shared = no_edge_3d(w, witness_rates_2d(w));
                for (int column : mit->second) table.factors_3d.push_back({column, shared});
                table.factor_group_sizes.push_back(static_cast<int>(mit->second.size()));
            }
        }

        table.no_edge_2d.assign(n * n, 1.0);
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = 0; b < n; ++b) {
                double no_edge = 1.0;
                for (const auto& rates : tables_2d) no_edge *= (1.0 - rates[a * n + b]);
                table.no_edge_2d[a * n + b] = no_edge;
            }
    }
    return tables;
}

double PlanExecution::no_edge_probability(const ClosingTable& table, std::size_t state,
                                          std::size_t endpoint_group, GroupId other_group) const {
    const std::size_t n = summary_.num_groups;
    const std::size_t n2 = n * n;
    double no_edge = table.no_edge_2d[endpoint_group * n + other_group];
    if (!table.factor_group_sizes.empty()) {
        std::size_t offset = 0;
        for (int size : table.factor_group_sizes) {
            double sum = 0;
            for (int j = 0; j < size; ++j) {
                const auto& f = table.factors_3d[offset + j];
                GroupId via = groups_[state][f.mid_column];
                sum += (*f.table)[endpoint_group * n2 + via * n + other_group];
            }
            no_edge *= sum / static_cast<double>(size);
            offset += size;
        }
    } else {
        for (const auto& f : table.factors_3d) {
            GroupId via = groups_[state][f.mid_column];
            no_edge *= (*f.table)[endpoint_group * n2 + via * n + other_group];
        }
    }
    return no_edge;
}

void PlanExecution::atomic_transition(int var, const Source& source) {
    const int var_label = query_.vertex_labels()[var];
    const int source_label = query_.vertex_labels()[source.var];
    const auto& candidates = candidates_[var];

    auto flows = atomic_flows(var, source);

    std::unordered_map<GroupId, CompactDistribution> uniform_targets;
    for (GroupId tg : candidates) {
        std::size_t size = (var_label >= 0) ? summary_.group_label_count(tg, var_label) : group_size(tg);
        CompactDistribution d;
        d.init_uniform(size, tg, var_label);
        uniform_targets[tg] = std::move(d);
    }

    const bool uses_endpoint_lists = std::any_of(flows.begin(), flows.end(),
        [](const auto& item) { return item.second.endpoints != nullptr; });
    if (!uses_endpoint_lists) bayesian_chain_ = false;

    if (uses_endpoint_lists && !update_distributions_) {
        update_distributions_ = true;
        if (distributions_.empty() || distributions_[0].empty()) {
            distributions_.resize(groups_.size());
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                distributions_[i].resize(source.column + 1);
                for (int p = 0; p <= source.column; ++p) {
                    GroupId g = groups_[i][p];
                    std::size_t size = (g < summary_.group_vertices.size())
                                     ? summary_.group_vertices[g].size() : 1;
                    distributions_[i][p].init_uniform(size, g);
                }
            }
        }
    }

    std::vector<Extension> extensions;
    extensions.reserve(std::min(groups_.size() * candidates.size(), kInferenceBudget * 2));
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        GroupId sg = groups_[i][source.column];
        for (GroupId tg : candidates) {
            auto fit = flows.find(group_pair_key(sg, tg));
            if (fit == flows.end() || fit->second.flow <= 0.0) continue;
            extensions.push_back({i, tg, sg, mass_[i] * fit->second.flow});
        }
    }

    NextStates next;
    for (const auto& sel : select_extensions(extensions)) {
        const auto& ext = extensions[sel.extension];
        std::size_t i = ext.state;
        GroupId tg = ext.target_group;
        const auto& entry = flows[group_pair_key(ext.source_group, tg)];

        if (entry.endpoints) {
            GroupId sg = groups_[i][source.column];
            bool has_dists = !distributions_[i].empty();
            const CompactDistribution* d = distribution_at(i, source.column, true);
            double flow = atomic_flow_bayesian(summary_, *entry.endpoints, sg,
                source_label, d, entry.edge_count);
            if (flow <= 0.0) continue;

            next.groups.push_back(groups_[i]);
            next.groups.back().push_back(tg);
            next.mass.push_back(mass_[i] * flow * sel.scale);
            if (update_distributions_) {
                auto dists = has_dists ? distributions_[i]
                                       : std::vector<CompactDistribution>(source.column + 1);
                dists[source.column] = source_distribution_bayesian(
                    summary_, *entry.endpoints, sg, source_label, d, entry.average_residual);
                dists.push_back(target_distribution_bayesian(
                    summary_, *entry.endpoints, sg, tg, source_label, var_label, d,
                    entry.average_residual));
                next.distributions.push_back(std::move(dists));
            }
        } else {
            next.groups.push_back(groups_[i]);
            next.groups.back().push_back(tg);
            next.mass.push_back(mass_[i] * entry.flow * sel.scale);
            if (update_distributions_) {
                auto dists = distributions_[i];
                if (entry.has_dist) {
                    dists[source.column] = entry.source_dist;
                    dists.push_back(entry.target_dist);
                } else {
                    dists.push_back(uniform_targets[tg]);
                }
                next.distributions.push_back(std::move(dists));
            }
        }
    }

    if (!update_distributions_) {
        next.distributions.clear();
        next.distributions.resize(next.groups.size());
    }
    groups_ = std::move(next.groups);
    mass_ = std::move(next.mass);
    distributions_ = std::move(next.distributions);
}

std::string PlanExecution::atomic_edge_code(int var, const Source& source) const {
    const int var_label = query_.vertex_labels()[var];
    const int source_label = query_.vertex_labels()[source.var];
    if (summary_.has_edge_labels) {
        if (source.forward)
            return build_directed_pattern_code({source_label, var_label}, {true},
                                               est_.single_edge_label(source.var, var, true));
        return reverse_directed_pattern_code(build_directed_pattern_code(
            {var_label, source_label}, {true}, est_.single_edge_label(var, source.var, true)));
    }
    if (source.forward) return "wav:" + label_token(source_label) + "->" + label_token(var_label);
    return reverse_directed_pattern_code("wav:" + label_token(var_label) + "->" + label_token(source_label));
}

std::unordered_map<std::uint64_t, PlanExecution::AtomicFlow> PlanExecution::atomic_flows(
    int var, const Source& source) {

    const int var_label = query_.vertex_labels()[var];
    const int source_label = query_.vertex_labels()[source.var];
    const std::string edge_code = atomic_edge_code(var, source);
    const std::string edge_flipped = flip_arrow_direction(edge_code);

    const std::string var_token = label_token(var_label);
    const std::string any_out = "wav:W->" + var_token;
    const std::string any_out_reversed = "wav:" + var_token + "<-W";
    const std::string any_in = "wav:" + var_token + "->W";
    const std::string any_in_reversed = "wav:W<-" + var_token;

    struct GroupPairEdges {
        double average_flow;
        std::uint64_t edges;
    };
    std::unordered_map<std::uint64_t, GroupPairEdges> pair_edges;

    std::unordered_set<GroupId> source_groups;
    for (std::size_t i = 0; i < groups_.size(); ++i)
        source_groups.insert(groups_[i][source.column]);

    for (GroupId sg : source_groups) {
        std::size_t size = group_size(sg);
        if (size == 0) continue;
        if (source_label >= 0 && summary_.group_label_count(sg, source_label) == 0) continue;

        for (GroupId tg : candidates_[var]) {
            std::uint64_t any_edges = 0;
            if (source.forward) {
                any_edges = summary_.path_counts.get(any_out, sg, tg);
                if (any_edges == 0) any_edges = summary_.path_counts.get(any_out_reversed, sg, tg);
            } else {
                any_edges = summary_.path_counts.get(any_in, tg, sg);
                if (any_edges == 0) any_edges = summary_.path_counts.get(any_in_reversed, sg, tg);
            }
            if (any_edges == 0) continue;

            std::uint64_t edges = summary_.path_counts.get(edge_code, sg, tg);
            if (edges == 0) edges = summary_.path_counts.get(edge_flipped, sg, tg);
            if (edges == 0 && source_label >= 0 && var_label >= 0) continue;

            double by_size = static_cast<double>(any_edges) / static_cast<double>(size);
            std::size_t effective = (source_label >= 0)
                ? summary_.group_label_count(sg, source_label) : size;
            double average_flow = (edges > 0 && effective > 0)
                ? static_cast<double>(edges) / static_cast<double>(effective)
                : by_size;
            pair_edges[group_pair_key(sg, tg)] = {average_flow, edges};
        }
    }

    const bool beyond_materialization = (depth_ >= kMaterializationDepth);
    std::unordered_map<std::uint64_t, AtomicFlow> flows;
    for (auto& [key, pair] : pair_edges) {
        GroupId sg = static_cast<GroupId>(key >> 32);
        GroupId tg = static_cast<GroupId>(key & 0xFFFFFFFF);

        AtomicFlow entry;
        AtomicTransition transition;
        transition.source_group = sg;
        transition.target_group = tg;
        transition.pattern_code = edge_code;

        const auto* lists = summary_.source_records.endpoint_lists(edge_code, sg, tg);
        if (!lists || lists->empty()) lists = summary_.source_records.endpoint_lists(edge_flipped, sg, tg);

        if (lists && !lists->empty() && bayesian_chain_ && !beyond_materialization) {
            entry.endpoints = lists;
            double average_residual = 0.0;
            atomic_flow_bayesian(summary_, *lists, sg, source_label,
                nullptr, static_cast<double>(pair.edges), &average_residual);
            double weighted = 0.0, weight_sum = 0.0;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (groups_[i][source.column] != sg) continue;
                const CompactDistribution* d = distribution_at(i, source.column, true);
                double f = atomic_flow_bayesian(summary_, *lists, sg,
                    source_label, d, static_cast<double>(pair.edges));
                if (f <= 0.0) f = pair.average_flow;
                weighted += mass_[i] * f;
                weight_sum += mass_[i];
            }
            entry.flow = (weight_sum > 0) ? weighted / weight_sum : pair.average_flow;
            entry.average_residual = average_residual;
            entry.edge_count = static_cast<double>(pair.edges);
        } else if (pair.edges == 0 || beyond_materialization) {
            entry.flow = pair.average_flow;
        } else {
            CompactDistribution* first_dist = nullptr;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (groups_[i][source.column] != sg) continue;
                first_dist = distribution_at(i, source.column, true);
                if (first_dist) break;
            }
            if (!first_dist) {
                entry.flow = pair.average_flow;
            } else {
                double flow = est_.atomic_flow_from_counts(transition, *first_dist, depth_);
                if (flow <= 0.0) flow = pair.average_flow;
                entry.flow = flow;
                if (depth_ <= kMaterializationDepth) {
                    entry.source_dist = est_.source_distribution_from_counts(transition, *first_dist);
                    entry.target_dist = est_.target_distribution_from_counts(transition);
                    entry.has_dist = true;
                }
            }
        }
        flows[key] = std::move(entry);
    }
    return flows;
}

std::vector<PlanExecution::Selected> PlanExecution::select_extensions(
    const std::vector<Extension>& extensions) {

    std::vector<Selected> selected;
    if (extensions.size() <= kInferenceBudget) {
        selected.reserve(extensions.size());
        for (std::size_t e = 0; e < extensions.size(); ++e) selected.push_back({e, 1.0});
        return selected;
    }

    struct Stratum {
        GroupId target_group, source_group;
        double mass;
        std::vector<std::size_t> members;
        std::size_t quota;
    };
    std::unordered_map<uint64_t, std::size_t> stratum_of;
    std::vector<Stratum> strata;
    for (std::size_t e = 0; e < extensions.size(); ++e) {
        const auto& ext = extensions[e];
        uint64_t key = group_pair_key(ext.target_group, ext.source_group);
        auto it = stratum_of.find(key);
        if (it == stratum_of.end()) {
            stratum_of[key] = strata.size();
            strata.push_back({ext.target_group, ext.source_group, 0.0, {}, 0});
            it = stratum_of.find(key);
        }
        strata[it->second].mass += ext.mass;
        strata[it->second].members.push_back(e);
    }

    constexpr std::size_t kMinPerStratum = 1;
    const std::size_t budget = kInferenceBudget;
    double total_mass = 0.0;
    for (auto& s : strata) total_mass += s.mass;

    if (strata.size() > budget) {
        std::sort(strata.begin(), strata.end(),
                  [](const Stratum& a, const Stratum& b) { return a.mass > b.mass; });
        strata.resize(budget);
        total_mass = 0.0;
        for (auto& s : strata) total_mass += s.mass;
    }

    std::size_t guaranteed = std::min(strata.size() * kMinPerStratum, budget);
    std::size_t proportional = budget - guaranteed;
    for (auto& s : strata) {
        s.quota = kMinPerStratum;
        if (total_mass > 0 && proportional > 0)
            s.quota += static_cast<std::size_t>(proportional * s.mass / total_mass);
        s.quota = std::min(s.quota, s.members.size());
    }

    std::size_t used = 0;
    for (auto& s : strata) used += s.quota;
    if (used > budget) {
        std::sort(strata.begin(), strata.end(),
                  [](const Stratum& a, const Stratum& b) { return a.mass < b.mass; });
        for (auto& s : strata) {
            if (used <= budget) break;
            if (s.quota > kMinPerStratum) {
                std::size_t cut = std::min(s.quota - kMinPerStratum, used - budget);
                s.quota -= cut;
                used -= cut;
            }
        }
    } else if (used < budget) {
        std::sort(strata.begin(), strata.end(),
                  [](const Stratum& a, const Stratum& b) { return a.mass > b.mass; });
        for (auto& s : strata) {
            if (used >= budget) break;
            std::size_t add = std::min(s.members.size() - s.quota, budget - used);
            s.quota += add;
            used += add;
        }
    }

    selected.reserve(budget);
    for (auto& s : strata) {
        if (s.quota == 0) continue;
        if (s.members.size() <= s.quota) {
            for (std::size_t e : s.members) selected.push_back({e, 1.0});
            continue;
        }
        std::vector<std::size_t> remaining = s.members;
        std::vector<double> weights;
        weights.reserve(remaining.size());
        for (std::size_t e : remaining) weights.push_back(extensions[e].mass);

        double picked_mass = 0.0;
        std::vector<std::size_t> picks;
        picks.reserve(s.quota);
        for (std::size_t k = 0; k < s.quota && !remaining.empty(); ++k) {
            double total = 0;
            for (double w : weights) total += w;
            if (total <= 0) break;
            std::discrete_distribution<std::size_t> pick_dist(weights.begin(), weights.end());
            std::size_t pick = pick_dist(est_.sampling_rng_);
            picks.push_back(remaining[pick]);
            picked_mass += weights[pick];
            remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(pick));
            weights.erase(weights.begin() + static_cast<std::ptrdiff_t>(pick));
        }
        double scale = (picked_mass > 0) ? (s.mass / picked_mass) : 1.0;
        for (std::size_t e : picks) selected.push_back({e, scale});
    }
    return selected;
}

void PlanExecution::resample(int source_column) {
    double total_mass = 0.0;
    for (double m : mass_) total_mass += m;
    if (total_mass <= 0.0) {
        groups_.clear();
        mass_.clear();
        distributions_.clear();
        return;
    }

    const std::size_t newest = groups_[0].size() - 1;
    std::unordered_map<uint64_t, std::vector<std::size_t>> strata;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        GroupId newest_group = groups_[i][newest];
        GroupId source_group = (source_column < static_cast<int>(groups_[i].size()))
            ? groups_[i][source_column] : newest_group;
        strata[group_pair_key(newest_group, source_group)].push_back(i);
    }

    constexpr std::size_t kMinPerStratum = 2;
    std::size_t remaining_budget = kInferenceBudget;
    std::size_t strata_left = strata.size();
    std::unordered_map<uint64_t, std::size_t> quota;
    for (auto& [key, members] : strata) {
        if (strata_left == 0 || remaining_budget == 0) { quota[key] = 0; strata_left--; continue; }
        std::size_t fair = remaining_budget / strata_left;
        std::size_t q = std::max(kMinPerStratum, fair);
        q = std::min(q, members.size());
        q = std::min(q, remaining_budget);
        quota[key] = q;
        remaining_budget -= q;
        strata_left--;
    }

    std::vector<std::size_t> kept;
    kept.reserve(kInferenceBudget);
    for (auto& [key, members] : strata) {
        std::size_t q = quota[key];
        if (q == 0) continue;
        if (members.size() <= q) {
            for (std::size_t i : members) kept.push_back(i);
            continue;
        }
        std::vector<std::size_t> remaining = members;
        std::vector<double> weights;
        weights.reserve(remaining.size());
        for (std::size_t i : remaining) weights.push_back(mass_[i]);
        for (std::size_t k = 0; k < q && !remaining.empty(); ++k) {
            double total = 0;
            for (double w : weights) total += w;
            if (total <= 0) break;
            std::discrete_distribution<std::size_t> pick_dist(weights.begin(), weights.end());
            std::size_t pick = pick_dist(est_.sampling_rng_);
            kept.push_back(remaining[pick]);
            remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(pick));
            weights.erase(weights.begin() + static_cast<std::ptrdiff_t>(pick));
        }
    }
    if (kept.size() > kInferenceBudget) kept.resize(kInferenceBudget);

    double kept_mass = 0.0;
    for (std::size_t i : kept) kept_mass += mass_[i];
    double scale = kept_mass > 0.0 ? (total_mass / kept_mass) : 1.0;

    std::vector<std::vector<GroupId>> groups;
    std::vector<double> mass;
    groups.reserve(kept.size());
    mass.reserve(kept.size());
    for (std::size_t i : kept) {
        groups.push_back(std::move(groups_[i]));
        mass.push_back(mass_[i] * scale);
    }
    groups_ = std::move(groups);
    mass_ = std::move(mass);

    if (update_distributions_ && !distributions_.empty()) {
        std::vector<std::vector<CompactDistribution>> distributions;
        distributions.reserve(kept.size());
        for (std::size_t i : kept) distributions.push_back(std::move(distributions_[i]));
        distributions_ = std::move(distributions);
    } else if (!update_distributions_) {
        distributions_.clear();
        distributions_.resize(kept.size());
    }
}

void PlanExecution::apply_closing_edges() {
    std::unordered_set<int> active_set(active_.begin(), active_.end());
    std::vector<std::pair<int, int>> closing;
    for (int from = 0; from < static_cast<int>(query_.vertex_count()); ++from) {
        for (const auto& edge : query_.adjacency()[from]) {
            if (active_set.count(from) && active_set.count(edge.to)
                && !processed_.count(edge_key(from, edge.to)))
                closing.emplace_back(from, edge.to);
        }
    }

    const int max_cycle = summary_.params.max_cycle_size > 0 ? summary_.params.max_cycle_size : 4;
    for (const auto& [a, b] : closing) {
        processed_.insert(edge_key(a, b));

        auto ait = std::find(active_.begin(), active_.end(), a);
        auto bit = std::find(active_.begin(), active_.end(), b);
        if (ait == active_.end() || bit == active_.end()) continue;
        ClosingQuery edge;
        edge.a_column = static_cast<std::size_t>(std::distance(active_.begin(), ait));
        edge.b_column = static_cast<std::size_t>(std::distance(active_.begin(), bit));
        edge.a_label = query_.vertex_labels()[a];
        edge.b_label = query_.vertex_labels()[b];

        for (auto& w : witness_paths(a, b, max_cycle, query_, processed_)) {
            w.dirs = normalized(w.dirs);
            auto& group = edge.witnesses[w.dirs];
            group.count += 1;
            group.vertex_sequences.push_back(std::move(w.vertices));
        }

        if (!summary_.closure_rates_3d.empty()) {
            for (auto& [dirs, group] : edge.witnesses) {
                if (dirs.size() >= 2) {
                    auto it = est_.closure_rates_3d_index_.find(encode_directions(dirs));
                    if (it != est_.closure_rates_3d_index_.end()) group.rates_3d = &it->second;
                }
                group.mid_columns.assign(group.vertex_sequences.size(), -1);
                for (std::size_t s = 0; s < group.vertex_sequences.size(); ++s) {
                    const auto& seq = group.vertex_sequences[s];
                    if (seq.size() < 3) continue;
                    auto mit = std::find(active_.begin(), active_.end(), seq[1]);
                    if (mit != active_.end())
                        group.mid_columns[s] = static_cast<std::int32_t>(std::distance(active_.begin(), mit));
                }
            }
        }

        for (const auto& [dirs, group] : edge.witnesses) {
            double rate = 0.0;
            auto it = summary_.closure_rates_2d.find(Bucket2D{dirs, {-1, -1}});
            if (it != summary_.closure_rates_2d.end()) {
                rate = it->second;
            } else {
                auto lit = summary_.closure_rates_by_length.find(static_cast<int>(dirs.size()));
                if (lit != summary_.closure_rates_by_length.end()) rate = lit->second;
            }
            edge.direction_rates[dirs] = rate;
        }
        edge.any_to_b = "wav:W->" + label_token(edge.b_label);

        for (std::size_t state = 0; state < groups_.size(); ++state)
            mass_[state] *= closing_probability(edge, state);

        std::vector<std::vector<GroupId>> groups;
        std::vector<double> mass;
        std::vector<std::vector<CompactDistribution>> distributions;
        for (std::size_t state = 0; state < groups_.size(); ++state) {
            if (mass_[state] <= 0.0) continue;
            groups.push_back(std::move(groups_[state]));
            mass.push_back(mass_[state]);
            if (state < distributions_.size()) distributions.push_back(std::move(distributions_[state]));
        }
        groups_ = std::move(groups);
        mass_ = std::move(mass);
        if (!distributions.empty()) distributions_ = std::move(distributions);
    }
}

double PlanExecution::closing_probability(const ClosingQuery& edge, std::size_t state) const {
    const std::size_t n = summary_.num_groups;
    const std::size_t n2 = n * n;
    GroupId ga = groups_[state][edge.a_column];
    GroupId gb = groups_[state][edge.b_column];

    double no_edge = 1.0;
    if (summary_.path_counts.get(edge.any_to_b, ga, gb) == 0) return 1.0 - no_edge;

    if (!edge.witnesses.empty()) {
        for (const auto& [dirs, group] : edge.witnesses) {
            double rate_2d;
            auto it = summary_.closure_rates_2d.find(
                Bucket2D{dirs, {static_cast<int>(ga), static_cast<int>(gb)}});
            if (it != summary_.closure_rates_2d.end()) {
                rate_2d = std::clamp(it->second, 0.0, 1.0);
            } else {
                auto dit = edge.direction_rates.find(dirs);
                rate_2d = (dit != edge.direction_rates.end()) ? dit->second : 0.0;
            }

            double sum = 0.0;
            for (std::size_t s = 0; s < group.vertex_sequences.size(); ++s) {
                double rate_3d = -1.0;
                if (group.rates_3d && s < group.mid_columns.size() && group.mid_columns[s] >= 0) {
                    GroupId via = groups_[state][static_cast<std::size_t>(group.mid_columns[s])];
                    std::size_t idx = static_cast<std::size_t>(ga) * n2
                                    + static_cast<std::size_t>(via) * n
                                    + static_cast<std::size_t>(gb);
                    if (idx < n2 * n) {
                        double r = (*group.rates_3d)[idx];
                        if (r >= 0.0) rate_3d = std::clamp(r, 0.0, 1.0);
                    }
                }
                sum += (rate_3d >= 0) ? rate_3d : rate_2d;
            }
            double average = sum / static_cast<double>(group.count);
            no_edge *= (1.0 - std::clamp(average, 0.0, 1.0));
        }
        return 1.0 - no_edge;
    }

    double probability = 0.0;
    std::size_t a_size = (edge.a_label >= 0) ? summary_.group_label_count(ga, edge.a_label) : 0;
    std::size_t b_size = (edge.b_label >= 0) ? summary_.group_label_count(gb, edge.b_label) : 0;
    if (a_size == 0 && ga < summary_.group_vertices.size())
        a_size = summary_.group_vertices[ga].size();
    if (b_size == 0 && gb < summary_.group_vertices.size())
        b_size = summary_.group_vertices[gb].size();
    if (a_size > 0 && b_size > 0) {
        std::string labeled = "wav:" + label_token(edge.a_label) + "->" + label_token(edge.b_label);
        std::uint64_t edges = summary_.path_counts.get(labeled, ga, gb);
        if (edges == 0) {
            std::uint64_t any_edges = summary_.path_counts.get(edge.any_to_b, ga, gb);
            if (any_edges > 0)
                probability = std::min(1.0, static_cast<double>(any_edges)
                    / (static_cast<double>(a_size) * static_cast<double>(b_size)));
        } else {
            probability = std::min(1.0, static_cast<double>(edges)
                / (static_cast<double>(a_size) * static_cast<double>(b_size)));
        }
    }
    no_edge *= (1.0 - probability);
    return 1.0 - no_edge;
}

}
