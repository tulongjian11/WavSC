#include "builder_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavsc {
namespace {
struct Xoshiro256PlusPlus {
    using result_type = std::uint64_t;
    std::uint64_t s[4]{};

    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    static std::uint64_t splitmix64(std::uint64_t& x) {
        std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    void seed(std::uint64_t seed_value) {
        std::uint64_t x = seed_value;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(x);
        }
    }

    static std::uint64_t rotl(const std::uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    std::uint64_t operator()() {
        const std::uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
};

std::uint32_t rng_next_u32(Xoshiro256PlusPlus& rng) {
    return static_cast<std::uint32_t>(rng());
}

std::uint64_t rng_next_u64(Xoshiro256PlusPlus& rng) {
    return rng();
}

std::uint64_t rng_bounded(Xoshiro256PlusPlus& rng, std::uint64_t bound) {
    if (bound <= 1) {
        return 0;
    }
    const std::uint64_t threshold = static_cast<std::uint64_t>(-bound) % bound;
    while (true) {
        std::uint64_t r = rng_next_u64(rng);
        if (r >= threshold) {
            return r % bound;
        }
    }
}

template <typename T>
void rng_shuffle(std::vector<T>& values, Xoshiro256PlusPlus& rng) {
    if (values.size() <= 1) {
        return;
    }
    for (std::size_t i = values.size() - 1; i > 0; --i) {
        std::size_t j = static_cast<std::size_t>(rng_bounded(rng, i + 1));
        if (i != j) {
            std::swap(values[i], values[j]);
        }
    }
}
template <typename T>
inline void hash_combine(std::size_t& seed, const T& v) noexcept {
    std::hash<T> hasher;
    seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

struct DetailedPath {
    int start{};
    int end{};
    Color start_color{};
    Color end_color{};
    std::vector<int8_t> directions;

    bool operator==(const DetailedPath& rhs) const noexcept {
        return start == rhs.start && end == rhs.end &&
               start_color == rhs.start_color && end_color == rhs.end_color &&
               directions == rhs.directions;
    }
};

struct DetailedPathHash {
    std::size_t operator()(const DetailedPath& value) const noexcept {
        std::size_t seed = 0;
        hash_combine(seed, std::hash<int>{}(value.start));
        hash_combine(seed, std::hash<int>{}(value.end));
        hash_combine(seed, std::hash<int>{}(value.start_color));
        hash_combine(seed, std::hash<int>{}(value.end_color));
        for (int8_t dir : value.directions) {
            hash_combine(seed, std::hash<int>{}(static_cast<int>(dir)));
        }
        return seed;
    }
};

bool has_direct_edge(
    const std::vector<std::vector<DetailedPath>>& detailed_edges,
    const DetailedPath& query) {

    if (query.start < 0 || query.start >= static_cast<int>(detailed_edges.size())) {
        return false;
    }
    const auto& edges = detailed_edges[static_cast<std::size_t>(query.start)];
    for (const auto& entry : edges) {
        if (entry.end == query.end &&
            entry.start_color == query.start_color &&
            entry.end_color == query.end_color &&
            entry.directions == query.directions) {
            return true;
        }
    }
    return false;
}

std::set<std::pair<int,int>> find_bridges(const QueryGraph& query) {
    int vertex_count = static_cast<int>(query.vertex_count());
    std::vector<int> discovery(vertex_count, -1), low(vertex_count, -1);
    std::set<std::pair<int,int>> bridges;
    int timer = 0;
    std::function<void(int, int)> dfs = [&](int u, int parent) {
        discovery[u] = low[u] = timer++;
        for (const auto& e : query.adjacency()[u]) {
            if (discovery[e.to] == -1) {
                dfs(e.to, u);
                low[u] = std::min(low[u], low[e.to]);
                if (low[e.to] > discovery[u])
                    bridges.insert({std::min(u, e.to), std::max(u, e.to)});
            } else if (e.to != parent)
                low[u] = std::min(low[u], discovery[e.to]);
        }
        for (const auto& e : query.reverse_adjacency()[u])
            if (e.to != parent && discovery[e.to] != -1)
                low[u] = std::min(low[u], discovery[e.to]);
    };
    for (int i = 0; i < vertex_count; ++i)
        if (discovery[i] == -1) dfs(i, -1);
    return bridges;
}

struct ConditionedClosureSamples {
    std::unordered_map<Bucket3D, double, Bucket3DHash> paths;
    std::unordered_map<Bucket3D, double, Bucket3DHash> squared_weights;
    std::unordered_map<Bucket3D, double, Bucket3DHash> closed;
};

ConditionedClosureSamples
sample_conditioned_closures(
    const DataGraph& graph,
    const std::vector<Color>& coloring,
    int max_cycle_size,
    int budget,
    const std::unordered_map<int, double>& closure_label_frequencies,
    int threads) {

    ConditionedClosureSamples result;

    if (max_cycle_size < 2 || graph.vertex_count() == 0 || budget <= 0)
        return result;

    const int vertex_count = static_cast<int>(graph.vertex_count());

    struct SampledPath {
        int start, end;
        Color start_group, end_group;
        std::vector<int8_t> directions;
        bool operator==(const SampledPath& other) const {
            return start == other.start && end == other.end &&
                   start_group == other.start_group && end_group == other.end_group && directions == other.directions;
        }
    };
    struct SampledPathHash {
        std::size_t operator()(const SampledPath& path) const {
            std::size_t h = 0;
            h ^= std::hash<int>()(path.start) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(path.end)   + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(path.start_group)    + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(path.end_group)    + 0x9e3779b9 + (h << 6) + (h >> 2);
            for (auto d : path.directions)
                h ^= std::hash<int8_t>()(d) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    const bool undirected = has_reverse_edges(graph);

    std::vector<std::vector<SampledPath>> edge_paths(vertex_count);
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(graph.vertex_count() * 2);
    for (int from = 0; from < vertex_count; ++from) {
        for (const auto& e : graph.adjacency()[from]) {
            std::uint64_t key = (static_cast<std::uint64_t>(static_cast<uint32_t>(from)) << 32)
                              | static_cast<uint32_t>(e.to);
            if (!seen.insert(key).second) continue;
            edge_paths[from].push_back({from, e.to, coloring[from], coloring[e.to], {1}});
            edge_paths[e.to].push_back({e.to, from, coloring[e.to], coloring[from], {0}});
        }
    }

    auto has_edge = [&](int start, int end, Color start_group, Color end_group, [[maybe_unused]] int8_t dir) -> bool {
        if (start < 0 || start >= vertex_count) return false;
        for (const auto& edge : edge_paths[start])
            if (edge.end == end && edge.start_group == start_group && edge.end_group == end_group && edge.directions.size() == 1)
                return true;
        return false;
    };

    auto normalize_directions = [&](const std::vector<int8_t>& directions) -> std::vector<int8_t> {
        if (!undirected) return directions;
        return std::vector<int8_t>(directions.size(), int8_t{1});
    };

    std::mt19937_64 rng(42);

    std::vector<int> vertex_sample;
    std::vector<double> importance_weights;
    vertex_sample.reserve(budget);
    importance_weights.reserve(budget);

    if (!closure_label_frequencies.empty()) {
        std::vector<double> vertex_weights(vertex_count, 1.0);
        for (int vertex = 0; vertex < vertex_count; ++vertex) {
            auto it = closure_label_frequencies.find(graph.vertex_labels()[vertex]);
            if (it != closure_label_frequencies.end()) vertex_weights[vertex] = 1.0 + it->second;
        }
        double weight_sum = 0; for (double weight : vertex_weights) weight_sum += weight;
        std::discrete_distribution<int> vertex_distribution(vertex_weights.begin(), vertex_weights.end());
        for (int i = 0; i < budget; ++i) {
            int vertex = vertex_distribution(rng);
            vertex_sample.push_back(vertex);
            importance_weights.push_back(weight_sum / (vertex_count * vertex_weights[vertex]));
        }
    } else {
        vertex_sample.reserve(vertex_count);
        for (int vertex = 0; vertex < vertex_count; ++vertex) vertex_sample.push_back(vertex);
        std::shuffle(vertex_sample.begin(), vertex_sample.end(), rng);
        if (static_cast<int>(vertex_sample.size()) > budget)
            vertex_sample.resize(budget);
        importance_weights.assign(vertex_sample.size(), 1.0);
    }

    std::vector<SampledPath> paths;
    std::vector<double> weights;
    std::unordered_map<SampledPath, std::size_t, SampledPathHash> index;

    auto add_path = [&](const SampledPath& path, double weight) {
        auto it = index.find(path);
        if (it == index.end()) {
            index.emplace(path, paths.size());
            paths.push_back(path); weights.push_back(weight);
        } else {
            weights[it->second] += weight;
        }
    };

    for (std::size_t sample = 0; sample < vertex_sample.size(); ++sample) {
        int vertex = vertex_sample[sample];
        double start_weight = importance_weights[sample];
        for (const auto& e : edge_paths[vertex]) {
            add_path(e, start_weight);
        }
    }

    constexpr int sample_width = 5;
    for (int length = 2; length <= max_cycle_size; ++length) {
        if (budget > 0 && static_cast<int>(paths.size()) > budget) {
            std::vector<std::size_t> indices(paths.size());
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), rng);
            indices.resize(budget);
            double total_weight = 0, sampled_weight = 0;
            for (double weight : weights) total_weight += weight;
            for (auto i : indices) sampled_weight += weights[i];
            std::vector<SampledPath> kept_paths; std::vector<double> kept_weights;
            std::unordered_map<SampledPath, std::size_t, SampledPathHash> kept_index;
            for (auto i : indices) {
                double scaled = (sampled_weight > 0) ? weights[i] / sampled_weight * total_weight : 0;
                kept_index.emplace(paths[i], kept_paths.size());
                kept_paths.push_back(paths[i]); kept_weights.push_back(scaled);
            }
            paths.swap(kept_paths); weights.swap(kept_weights); index.swap(kept_index);
        }

        std::vector<SampledPath> next_paths; std::vector<double> next_weights;
        std::unordered_map<SampledPath, std::size_t, SampledPathHash> next_index;
        auto next_add = [&](const SampledPath& path, double weight) {
            auto it = next_index.find(path);
            if (it == next_index.end()) {
                next_index.emplace(path, next_paths.size());
                next_paths.push_back(path); next_weights.push_back(weight);
            } else {
                next_weights[it->second] += weight;
            }
        };

#ifdef _OPENMP
        int worker_count = std::min<int>(threads,
                                        static_cast<int>(std::max<std::size_t>(1, paths.size())));
#else
        int worker_count = 1;
#endif

        struct LocalSamples {
            std::vector<SampledPath> next_paths;
            std::vector<double> next_weights;
            std::unordered_map<SampledPath, std::size_t, SampledPathHash> next_index;
            std::unordered_map<Bucket3D, double, Bucket3DHash> paths;
            std::unordered_map<Bucket3D, double, Bucket3DHash> squared_weights;
            std::unordered_map<Bucket3D, double, Bucket3DHash> closed;
        };
        std::vector<LocalSamples> locals(worker_count);

#ifdef _OPENMP

        #pragma omp parallel for schedule(static) num_threads(worker_count)
#endif
        for (std::size_t i = 0; i < paths.size(); ++i) {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            LocalSamples& local = locals[tid];

            const auto& path = paths[i];
            double weight = weights[i];
            if (path.end < 0 || path.end >= vertex_count) continue;
            const auto& extensions = edge_paths[path.end];
            if (extensions.empty()) continue;

            std::mt19937_64 local_rng(static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL
                                      ^ static_cast<std::uint64_t>(length) * 0xbf58476d1ce4e5b9ULL);
            std::uniform_int_distribution<std::size_t> dist(0, extensions.size() - 1);
            double scale = static_cast<double>(extensions.size()) / sample_width;

            auto local_next_add = [&](const SampledPath& extended, double extended_weight) {
                auto it = local.next_index.find(extended);
                if (it == local.next_index.end()) {
                    local.next_index.emplace(extended, local.next_paths.size());
                    local.next_paths.push_back(extended); local.next_weights.push_back(extended_weight);
                } else {
                    local.next_weights[it->second] += extended_weight;
                }
            };

            for (int s = 0; s < sample_width; ++s) {
                const auto& extension = extensions[dist(local_rng)];
                SampledPath joined;
                joined.start = path.start; joined.end = extension.end;
                joined.start_group = path.start_group; joined.end_group = extension.end_group;
                joined.directions = path.directions;
                joined.directions.insert(joined.directions.end(), extension.directions.begin(), extension.directions.end());
                double joined_weight = weight * scale;
                local_next_add(joined, joined_weight);

                auto directions = normalize_directions(joined.directions);
                GroupId via = static_cast<GroupId>(path.end_group);
                Bucket3D key{directions, static_cast<GroupId>(joined.start_group),
                          static_cast<GroupId>(joined.end_group), via};
                local.paths[key] += joined_weight;
                local.squared_weights[key] += joined_weight * joined_weight;

                int8_t back_dir = static_cast<int8_t>(joined.directions[0] == 0 ? 1 : 0);
                if (has_edge(joined.start, joined.end, joined.start_group, joined.end_group, back_dir)) {
                    local.closed[key] += joined_weight;
                }
            }
        }

        for (auto& local : locals) {

            for (std::size_t k = 0; k < local.next_paths.size(); ++k)
                next_add(local.next_paths[k], local.next_weights[k]);

            for (auto& [key, weight] : local.paths) result.paths[key] += weight;
            for (auto& [key, weight] : local.squared_weights) result.squared_weights[key] += weight;
            for (auto& [key, weight] : local.closed) result.closed[key] += weight;
        }

        paths.swap(next_paths); weights.swap(next_weights); index.swap(next_index);
    }

    return result;
}
}

ClosureSamples sample_endpoint_closures(
    const DataGraph& graph,
    const std::vector<Color>& coloring,
    const ClosureSamplingParams& params) {

    ClosureSamples result;
    if (params.max_cycle_size < 2 || graph.vertex_count() == 0) {
        return result;
    }

    const int node_count = static_cast<int>(graph.vertex_count());

    std::vector<std::vector<DetailedPath>> detailed_edges(static_cast<std::size_t>(node_count));
    std::unordered_set<std::uint64_t> seen_edges;
    seen_edges.reserve(graph.vertex_count() * 2);
    for (int from = 0; from < node_count; ++from) {
        for (const auto& edge : graph.adjacency()[from]) {
            std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(from)) << 32) |
                                static_cast<std::uint32_t>(edge.to);
            if (!seen_edges.insert(key).second) {
                continue;
            }
            DetailedPath forward{from, edge.to, coloring[from], coloring[edge.to], std::vector<int8_t>{1}};
            detailed_edges[static_cast<std::size_t>(forward.start)].push_back(forward);
            DetailedPath reverse{edge.to, from, coloring[edge.to], coloring[from], std::vector<int8_t>{0}};
            detailed_edges[static_cast<std::size_t>(reverse.start)].push_back(reverse);
        }
    }

    std::unordered_map<Bucket2D, double, Bucket2DHash> stored_paths;
    std::unordered_map<Bucket2D, double, Bucket2DHash> stored_cycles;

    std::vector<DetailedPath> updated_order;
    std::vector<double> updated_weights;
    std::unordered_map<DetailedPath, std::size_t, DetailedPathHash> updated_index;
    updated_order.reserve(params.sample_paths > 0 ? params.sample_paths : 0);
    updated_weights.reserve(updated_order.capacity());
    updated_index.reserve(updated_order.capacity());

    auto updated_add = [&](const DetailedPath& path, double delta) {
        auto it = updated_index.find(path);
        if (it == updated_index.end()) {
            std::size_t idx = updated_order.size();
            updated_index.emplace(path, idx);
            updated_order.push_back(path);
            updated_weights.push_back(delta);
        } else {
            updated_weights[it->second] += delta;
        }
    };

    std::vector<int> vertex_sample;
    vertex_sample.reserve(static_cast<std::size_t>(node_count));
    for (int node = 0; node < node_count; ++node) {
        vertex_sample.push_back(node);
    }
    Xoshiro256PlusPlus rng;
    rng.seed(static_cast<std::uint64_t>(params.seed));
    if (params.sample_paths > 0 && static_cast<int>(vertex_sample.size()) > params.sample_paths) {
        rng_shuffle(vertex_sample, rng);
        vertex_sample.resize(params.sample_paths);
    }

    for (int node : vertex_sample) {
        for (const auto& edge : detailed_edges[static_cast<std::size_t>(node)]) {
            Bucket2D key{edge.directions, {edge.start_color, edge.end_color}};
            updated_add(edge, 1.0);
            stored_paths[key] += 1.0;
            std::vector<int8_t> flipped{static_cast<int8_t>(edge.directions.front() == 0 ? 1 : 0)};
            DetailedPath closing{edge.start, edge.end, edge.start_color, edge.end_color, flipped};
            if (has_direct_edge(detailed_edges, closing)) {
                stored_cycles[key] += 1.0;
            }
        }
    }

    constexpr int sample_width = 5;
    for (int current_cycle_size = 2; current_cycle_size <= params.max_cycle_size; ++current_cycle_size) {
        if (params.sample_paths > 0 &&
            static_cast<int>(updated_order.size()) > params.sample_paths) {
            std::vector<std::size_t> indices(updated_order.size());
            std::iota(indices.begin(), indices.end(), 0);
            double total_weight = 0.0;
            for (double w : updated_weights) {
                total_weight += w;
            }
            rng_shuffle(indices, rng);
            indices.resize(params.sample_paths);
            double sampled_weight = 0.0;
            for (std::size_t idx : indices) {
                sampled_weight += updated_weights[idx];
            }
            std::vector<DetailedPath> new_order;
            std::vector<double> new_weights;
            std::unordered_map<DetailedPath, std::size_t, DetailedPathHash> new_index;
            new_order.reserve(indices.size());
            new_weights.reserve(indices.size());
            new_index.reserve(indices.size());
            for (std::size_t idx : indices) {
                double scaled = (sampled_weight == 0.0)
                                    ? 0.0
                                    : updated_weights[idx] / sampled_weight * total_weight;
                const auto& path = updated_order[idx];
                new_index.emplace(path, new_order.size());
                new_order.push_back(path);
                new_weights.push_back(scaled);
            }
            updated_order.swap(new_order);
            updated_weights.swap(new_weights);
            updated_index.swap(new_index);
        }

        std::vector<DetailedPath> new_order;
        std::vector<double> new_weights;
        std::unordered_map<DetailedPath, std::size_t, DetailedPathHash> new_index;
        new_order.reserve(updated_order.size());
        new_weights.reserve(updated_order.size());
        new_index.reserve(updated_order.size());
        auto new_add = [&](const DetailedPath& path, double delta) {
            auto it = new_index.find(path);
            if (it == new_index.end()) {
                std::size_t idx = new_order.size();
                new_index.emplace(path, idx);
                new_order.push_back(path);
                new_weights.push_back(delta);
            } else {
                new_weights[it->second] += delta;
            }
        };
        std::array<uint32_t, sample_width> random_numbers{};
        for (int i = 0; i < sample_width; ++i) {
            random_numbers[static_cast<std::size_t>(i)] = rng_next_u32(rng);
        }

        for (std::size_t idx = 0; idx < updated_order.size(); ++idx) {
            const auto& path = updated_order[idx];
            double weight = updated_weights[idx];
            if (path.end < 0 || path.end >= node_count) {
                continue;
            }
            const auto& neighbors = detailed_edges[static_cast<std::size_t>(path.end)];
            if (neighbors.empty()) {
                continue;
            }
            std::vector<const DetailedPath*> sampled_edges;
            if (neighbors.empty()) {
                continue;
            }
            sampled_edges.reserve(sample_width);
            const std::size_t neighbor_count = neighbors.size();
            for (int i = 0; i < sample_width; ++i) {
                std::size_t idx = static_cast<std::size_t>(
                    random_numbers[static_cast<std::size_t>(i)] % neighbor_count);
                sampled_edges.push_back(&neighbors[idx]);
            }
            double scale = static_cast<double>(neighbors.size()) / static_cast<double>(sampled_edges.size());
            for (const auto* edge : sampled_edges) {
                DetailedPath joined;
                joined.start = path.start;
                joined.end = edge->end;
                joined.start_color = path.start_color;
                joined.end_color = edge->end_color;
                joined.directions = path.directions;
                joined.directions.insert(joined.directions.end(), edge->directions.begin(), edge->directions.end());
                new_add(joined, weight * scale);
            }
        }

        for (std::size_t idx = 0; idx < new_order.size(); ++idx) {
            const auto& path = new_order[idx];
            double weight = new_weights[idx];
            Bucket2D key{path.directions, {path.start_color, path.end_color}};
            stored_paths[key] += weight;
            DetailedPath closing{path.start, path.end, path.start_color, path.end_color, std::vector<int8_t>{0}};
            if (has_direct_edge(detailed_edges, closing)) {
                stored_cycles[key] += weight;
            }
        }

        updated_order.swap(new_order);
        updated_weights.swap(new_weights);
        updated_index.swap(new_index);
    }

    result.paths = stored_paths;
    result.closed = stored_cycles;
    return result;
}

ClosureRates build_closure_rates(
    const DataGraph& graph,
    const Workload& workload,
    const std::vector<GroupId>& vertex_group,
    const BuildParams& params) {

    std::unordered_map<int, double> closure_label_frequencies;
    {
        for (const auto& entry : workload.queries) {
            const auto& query = entry.query;
            int edge_count = 0;
            for (const auto& out_edges : query.adjacency()) edge_count += static_cast<int>(out_edges.size());
            if (edge_count <= static_cast<int>(query.vertex_count()) - 1) continue;
            auto bridges = find_bridges(query);
            for (std::size_t u = 0; u < query.vertex_count(); ++u)
                for (const auto& e : query.adjacency()[u]) {
                    auto edge_key = std::make_pair(std::min(static_cast<int>(u), e.to),
                                             std::max(static_cast<int>(u), e.to));
                    if (bridges.count(edge_key)) continue;
                    closure_label_frequencies[query.vertex_labels()[u]] += 1.0;
                    closure_label_frequencies[query.vertex_labels()[e.to]] += 1.0;
                }
        }
    }

    std::vector<Color> coloring(vertex_group.begin(), vertex_group.end());

    const double workload_share = params.workload_closure_share;
    int total_budget = params.closure_sample_paths;
    int random_budget = static_cast<int>(total_budget * (1.0 - workload_share));
    int workload_budget = total_budget - random_budget;

    if (params.skip_closure_sampling) {
        total_budget = 0;
        random_budget = 0;
        workload_budget = 0;
    }

    ClosureSamples samples_2d;
    if (total_budget > 0) {
        ClosureSamplingParams sampling;
        sampling.max_cycle_size = params.max_cycle_size;
        sampling.sample_paths = std::max(random_budget, 1);
        samples_2d = sample_endpoint_closures(graph, coloring, sampling);
    }

    ConditionedClosureSamples samples_3d;
    if (workload_budget > 0) {
        samples_3d = sample_conditioned_closures(graph, coloring,
                                      params.max_cycle_size, workload_budget,
                                      closure_label_frequencies, params.threads);
    }

    constexpr double GROUP_MIN_WEIGHT = 25.0;

    const double gamma_precision = 0.5;
    constexpr double Z_95 = 1.96;
    const double N_EFF_THRESHOLD = Z_95 * Z_95 * 0.25 / (gamma_precision * gamma_precision);

    auto& paths_2d = samples_2d.paths;
    auto& closed_2d = samples_2d.closed;

    std::unordered_map<Bucket2D, double, Bucket2DHash> rates_2d;
    std::unordered_map<int, double> rates_by_length;
    {
        std::unordered_map<Bucket2D, double, Bucket2DHash> closed_by_direction, paths_by_direction;
        std::unordered_map<int, double> closed_by_length, paths_by_length;

        for (const auto& [key, path_weight] : paths_2d) {
            double closed_weight = 0;
            auto found = closed_2d.find(key);
            if (found != closed_2d.end()) closed_weight = found->second;

            if (path_weight >= GROUP_MIN_WEIGHT && path_weight > 0)
                rates_2d[key] = closed_weight / path_weight;

            Bucket2D direction_key{key.directions, {-1, -1}};
            closed_by_direction[direction_key] += closed_weight;
            paths_by_direction[direction_key] += path_weight;
            int length = static_cast<int>(key.directions.size());
            closed_by_length[length] += closed_weight;
            paths_by_length[length] += path_weight;
        }
        for (const auto& [direction_key, weight] : paths_by_direction) {
            double closed = closed_by_direction[direction_key];
            if (weight >= GROUP_MIN_WEIGHT && weight > 0)
                rates_2d[direction_key] = closed / weight;
        }
        for (const auto& [length, weight] : paths_by_length) {
            double closed = closed_by_length[length];
            rates_by_length[length] = (weight == 0) ? 0.0 : (closed / weight);
        }
    }

    std::unordered_map<Bucket3D, double, Bucket3DHash> rates_3d;
    {
        for (const auto& [key, path_weight] : samples_3d.paths) {
            double squared = 0;
            { auto found_squared = samples_3d.squared_weights.find(key);
              if (found_squared != samples_3d.squared_weights.end()) squared = found_squared->second; }
            double effective_count = (squared > 0) ? path_weight * path_weight / squared : 0;
            if (effective_count < N_EFF_THRESHOLD || path_weight <= 0) continue;
            double closed_weight = 0;
            auto found = samples_3d.closed.find(key);
            if (found != samples_3d.closed.end()) closed_weight = found->second;
            rates_3d[key] = closed_weight / path_weight;
        }

    }

    ClosureRates rates;
    rates.rates_3d = std::move(rates_3d);
    rates.rates_2d = std::move(rates_2d);
    rates.rates_by_length = std::move(rates_by_length);
    return rates;
}

}
