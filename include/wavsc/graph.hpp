#pragma once

#include <cstddef>
#include <vector>

namespace wavsc {

struct LabeledEdge {
    int to{};
    int label{};
};

class DataGraph {
public:
    int add_vertex(int label);
    void add_edge(int from, int to, int label);

    [[nodiscard]] std::size_t vertex_count() const;
    [[nodiscard]] const std::vector<std::vector<LabeledEdge>>& adjacency() const;
    [[nodiscard]] const std::vector<std::vector<LabeledEdge>>& reverse_adjacency() const;
    [[nodiscard]] const std::vector<int>& vertex_labels() const;

private:
    std::vector<std::vector<LabeledEdge>> adjacency_;
    std::vector<std::vector<LabeledEdge>> reverse_adjacency_;
    std::vector<int> vertex_labels_;
};

class QueryGraph {
public:
    struct Edge {
        int to{};
        int label{};
    };

    int add_vertex(int label);
    void add_edge(int from, int to, int label);

    [[nodiscard]] std::size_t vertex_count() const;
    [[nodiscard]] const std::vector<std::vector<Edge>>& adjacency() const;
    [[nodiscard]] const std::vector<std::vector<Edge>>& reverse_adjacency() const;
    [[nodiscard]] const std::vector<int>& vertex_labels() const;

private:
    std::vector<std::vector<Edge>> adjacency_;
    std::vector<std::vector<Edge>> reverse_adjacency_;
    std::vector<int> vertex_labels_;
};

struct WorkloadQuery {
    QueryGraph query;
    double frequency;

    WorkloadQuery(const QueryGraph& q, double f) : query(q), frequency(f) {}
};

struct Workload {
    std::vector<WorkloadQuery> queries;

    void add_query(const QueryGraph& query, double frequency);
    [[nodiscard]] size_t size() const;
};

}
