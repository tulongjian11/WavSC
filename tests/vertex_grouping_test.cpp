#include "../src/builder/vertex_grouping.cpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace wavsc;

    QueryGraph query;
    for (int label : {1, 2, 1, 3, -1}) query.add_vertex(label);
    query.add_edge(0, 1, 0);
    query.add_edge(1, 2, 0);
    query.add_edge(2, 0, 0);
    query.add_edge(0, 3, 0);
    query.add_edge(4, 0, 0);
    Workload workload;
    workload.add_query(query, 3.0);
    QueryGraph reverse;
    reverse.add_vertex(2);
    reverse.add_vertex(1);
    reverse.add_edge(0, 1, 0);
    workload.add_query(reverse, 1.0);

    const auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    const auto frequencies = workload_label_pair_frequencies(workload, false);
    assert(frequencies.size() == 4);
    assert(close(frequencies.at({1, 2}), 3.0 / 13.0));
    assert(close(frequencies.at({2, 1}), 4.0 / 13.0));
    assert(close(frequencies.at({1, 1}), 3.0 / 13.0));
    const auto undirected = workload_label_pair_frequencies(workload, true);
    assert(close(undirected.at({1, 2}), 7.0 / 26.0));
    assert(close(undirected.at({2, 1}), 7.0 / 26.0));
    assert(close(undirected.at({1, 1}), 6.0 / 26.0));

    DataGraph graph;
    for (int label : {1, 1, 2, 1, 2, 3}) graph.add_vertex(label);
    const LabelPairWeights weights(graph, frequencies);
    Groups groups{{0, 1, 2}, {3, 4}, {5}};
    const auto matrix = weights.weights(groups, false);

    assert(close(matrix[0][1], 8.0 / 39.0));
    assert(close(matrix[1][0], 17.0 / 78.0));
    assert(close(matrix[0][2], 2.0 / 13.0));
    assert(close(weights.weights(groups, true)[0][1], matrix[1][0]));
    groups[0] = {0, 2};
    assert(close(weights.weights(groups, false)[0][2], 3.0 / 26.0));

    auto stats = make_stats(6, 3);
    stats.max_spread = 5.0;
    stats.scores[0][0] = 100.0;
    stats.scores[0][1] = 2.0;
    stats.scores[1][2] = 4.0;
    auto split = pick_split(stats, groups, 3);
    assert(split.valid && split.source_group == 0 && split.target_group == 0);
    stats.scores[0][0] = 0.0;
    assert(pick_split(stats, groups, 3).source_group == 1);
    stats.scores.assign(3, std::vector<double>(3, 0.0));
    assert(pick_split(stats, groups, 3).valid);

    GroupingParams params;
    params.scheme = {{GroupingMethod::WorkloadQuasiStable, 8}};
    const auto colors = assign_vertex_groups(graph, params);
    assert(std::all_of(colors.begin(), colors.end(), [&](Color c) { return c == colors[0]; }));
    std::cout << "Vertex grouping checks passed\n";
}
