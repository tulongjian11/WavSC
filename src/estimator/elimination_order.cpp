#include "estimator_internal.hpp"

namespace wavsc {

namespace {

struct Reservation {
    int score = 0;

    int partner = -1;
};

}

std::vector<int> plan_elimination_order(const QueryGraph& query, const Summary& summary) {
    const int n = static_cast<int>(query.vertex_count());
    if (n == 0) return {};

    auto neighbors = [&](int var) {
        std::vector<int> result;
        result.reserve(query.adjacency()[var].size() + query.reverse_adjacency()[var].size());
        for (const auto& e : query.adjacency()[var]) result.push_back(e.to);
        for (const auto& e : query.reverse_adjacency()[var]) result.push_back(e.to);
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    };

    auto label_token = [](int label) -> std::string {
        return (label >= 0) ? std::to_string(label) : "W";
    };

    std::vector<double> edge_average(static_cast<std::size_t>(n) * n, 1e18);
    for (int u = 0; u < n; ++u) {
        int lu = query.vertex_labels()[u];
        for (const auto& e : query.adjacency()[u]) {
            int v = e.to;
            int lv = query.vertex_labels()[v];
            std::string code = summary.has_edge_labels
                ? build_directed_pattern_code({lu, lv}, {true}, {e.label})
                : "wav:" + label_token(lu) + "->" + label_token(lv);
            std::string reversed = reverse_directed_pattern_code(code);
            double total = 0.0, sources = 0.0;
            auto accumulate = [&](const std::string& c) {
                auto it = summary.path_counts.counts.find(c);
                if (it == summary.path_counts.counts.end()) return;
                for (GroupId sg = 0; sg < it->second.size(); ++sg) {
                    double size = (sg < summary.group_vertices.size())
                        ? static_cast<double>(summary.group_vertices[sg].size()) : 1.0;
                    for (GroupId tg = 0; tg < it->second[sg].size(); ++tg)
                        total += static_cast<double>(it->second[sg][tg]);
                    sources += size;
                }
            };
            accumulate(code);
            if (total == 0.0) accumulate(reversed);
            double average = (sources > 0) ? total / sources : 1e18;
            edge_average[u * n + v] = average;
            edge_average[v * n + u] = average;
        }
    }

    auto reservation = [&](int candidate, const std::unordered_set<int>& placed) -> Reservation {
        Reservation r;
        auto candidate_neighbors = neighbors(candidate);
        int inactive = 0;
        for (int nb : candidate_neighbors) {
            if (!placed.count(nb)) { ++inactive; r.partner = nb; }
        }
        if (inactive != 1 || r.partner < 0) { r.partner = -1; return r; }

        bool triangle = false;
        int partner_extra = 0;
        for (int nb : neighbors(r.partner)) {
            if (nb == candidate) continue;
            if (placed.count(nb)) {
                if (std::find(candidate_neighbors.begin(), candidate_neighbors.end(), nb)
                    != candidate_neighbors.end())
                    triangle = true;
                else
                    ++partner_extra;
            }
        }
        int candidate_extra = 0;
        for (int nb : candidate_neighbors) {
            if (nb == r.partner) continue;
            if (placed.count(nb)) ++candidate_extra;
        }
        candidate_extra = std::max(0, candidate_extra - 1);
        r.score = (triangle ? 3 : 1) - candidate_extra - partner_extra;
        return r;
    };

    int best_width = n;
    std::vector<int> best_order;
    int best_score = -100;

    for (int start = 0; start < n; ++start) {
        std::vector<int> order;
        order.reserve(n);
        order.push_back(start);

        std::unordered_map<int, int> open_neighbors;
        open_neighbors[start] = static_cast<int>(neighbors(start).size());
        std::unordered_set<int> frontier;
        for (int nb : neighbors(start)) frontier.insert(nb);
        int width = 1, max_width = 0;
        int score_sum = 0;

        std::unordered_set<int> placed;
        placed.insert(start);

        auto place = [&](int var) {
            open_neighbors[var] = 0;
            for (int nb : neighbors(var)) {
                if (placed.count(nb)) {
                    open_neighbors[nb] -= 1;
                } else {
                    open_neighbors[var] += 1;
                    frontier.insert(nb);
                }
            }
            frontier.erase(var);
            order.push_back(var);
            placed.insert(var);
        };

        while (static_cast<int>(order.size()) < n) {
            int next_width = n, next = -1;
            int next_score = -100;
            double next_average = 1e18;
            int next_partner = -1;
            for (int candidate : frontier) {
                int opens = 0, closes = 0;
                for (int nb : neighbors(candidate)) {
                    if (!placed.count(nb))
                        opens = 1;
                    else if (open_neighbors[nb] == 1)
                        ++closes;
                }
                int candidate_width = width + opens - closes;

                Reservation r = reservation(candidate, placed);

                double average = 0.0;
                int counted = 0;
                for (int var : order) {
                    double a = edge_average[candidate * n + var];
                    if (a < 1e17) { average += a; ++counted; }
                }
                average = (counted > 0) ? average / counted : 1e18;

                bool better = candidate_width < next_width
                    || (candidate_width == next_width
                        && (r.score > next_score || (r.score == next_score && average < next_average)));
                if (better) {
                    next = candidate;
                    next_width = candidate_width;
                    next_score = r.score;
                    next_average = average;
                    next_partner = r.partner;
                }
            }
            if (next == -1) break;

            score_sum += next_score;
            place(next);
            width = next_width;
            max_width = std::max(max_width, next_width);

            if (next_partner >= 0 && !placed.count(next_partner) && static_cast<int>(order.size()) < n) {
                int opens = 0, closes = 0;
                for (int nb : neighbors(next_partner)) {
                    if (!placed.count(nb))
                        opens = 1;
                    else if (open_neighbors.count(nb) && open_neighbors[nb] == 1)
                        ++closes;
                }
                int partner_width = width + opens - closes;
                place(next_partner);
                width = partner_width;
                max_width = std::max(max_width, partner_width);
            }
        }

        if (static_cast<int>(order.size()) != n) continue;
        if (max_width < best_width || (max_width == best_width && score_sum > best_score)) {
            best_width = max_width;
            best_order = std::move(order);
            best_score = score_sum;
        }
    }
    return best_order;
}

namespace {

void collect_simple_paths(
    const std::vector<std::vector<int>>& adjacency,
    int current, int finish, int max_length,
    std::vector<int>& path,
    std::vector<std::vector<int>>& paths,
    std::vector<bool>& on_path) {
    if (static_cast<int>(path.size()) > max_length) return;
    if (on_path[current]) return;
    on_path[current] = true;
    path.push_back(current);
    if (current == finish) {
        paths.push_back(path);
        on_path[current] = false;
        path.pop_back();
        return;
    }
    for (int next : adjacency[current])
        collect_simple_paths(adjacency, next, finish, max_length, path, paths, on_path);
    path.pop_back();
    on_path[current] = false;
}

}

std::vector<WitnessPath> witness_paths(
    int start, int finish, int max_length,
    const QueryGraph& query,
    const std::unordered_set<long long>& processed_edges) {

    std::vector<std::vector<int>> adjacency(query.vertex_count());
    for (long long key : processed_edges) {
        int from = static_cast<int>(key >> 32);
        int to = static_cast<int>(key & 0xffffffffu);
        adjacency[from].push_back(to);
        adjacency[to].push_back(from);
    }
    auto erase_value = [](std::vector<int>& values, int value) {
        values.erase(std::remove(values.begin(), values.end(), value), values.end());
    };
    erase_value(adjacency[start], finish);
    erase_value(adjacency[finish], start);

    std::vector<std::vector<int>> paths;
    std::vector<int> path;
    std::vector<bool> on_path(query.vertex_count(), false);
    collect_simple_paths(adjacency, start, finish, max_length, path, paths, on_path);

    std::vector<WitnessPath> result;
    for (const auto& p : paths) {
        if (p.size() < 2) continue;
        WitnessPath witness;
        witness.vertices = p;
        witness.dirs.resize(p.size() - 1, 0);
        for (std::size_t i = 0; i + 1 < p.size(); ++i)
            witness.dirs[i] = has_directed_edge(query, p[i], p[i + 1]) ? 0 : 1;
        result.push_back(std::move(witness));
    }
    if (has_directed_edge(query, finish, start))
        result.push_back({{0}, {finish, start}});
    return result;
}

}
