#include "wavsc/graph.hpp"

#include <stdexcept>

namespace wavsc {

int DataGraph::add_vertex(int label) {
    adjacency_.emplace_back();
    reverse_adjacency_.emplace_back();
    vertex_labels_.push_back(label);
    return static_cast<int>(vertex_labels_.size()) - 1;
}

void DataGraph::add_edge(int from, int to, int label) {
    if (from < 0 || to < 0 ||
        from >= static_cast<int>(adjacency_.size()) ||
        to >= static_cast<int>(adjacency_.size())) {
        throw std::runtime_error("DataGraph::add_edge invalid endpoints");
    }
    adjacency_[from].push_back(LabeledEdge{to, label});
    reverse_adjacency_[to].push_back(LabeledEdge{from, label});
}

std::size_t DataGraph::vertex_count() const {
    return vertex_labels_.size();
}

const std::vector<std::vector<LabeledEdge>>& DataGraph::adjacency() const {
    return adjacency_;
}

const std::vector<std::vector<LabeledEdge>>& DataGraph::reverse_adjacency() const {
    return reverse_adjacency_;
}

const std::vector<int>& DataGraph::vertex_labels() const {
    return vertex_labels_;
}

int QueryGraph::add_vertex(int label) {
    adjacency_.emplace_back();
    reverse_adjacency_.emplace_back();
    vertex_labels_.push_back(label);
    return static_cast<int>(vertex_labels_.size()) - 1;
}

void QueryGraph::add_edge(int from, int to, int label) {
    if (from < 0 || to < 0 ||
        from >= static_cast<int>(adjacency_.size()) ||
        to >= static_cast<int>(adjacency_.size())) {
        throw std::runtime_error("QueryGraph::add_edge invalid endpoints");
    }
    adjacency_[from].push_back(Edge{to, label});
    reverse_adjacency_[to].push_back(Edge{from, label});
}

std::size_t QueryGraph::vertex_count() const {
    return vertex_labels_.size();
}

const std::vector<std::vector<QueryGraph::Edge>>& QueryGraph::adjacency() const {
    return adjacency_;
}

const std::vector<std::vector<QueryGraph::Edge>>& QueryGraph::reverse_adjacency() const {
    return reverse_adjacency_;
}

const std::vector<int>& QueryGraph::vertex_labels() const {
    return vertex_labels_;
}

void Workload::add_query(const QueryGraph& query, double frequency) {
    queries.emplace_back(query, frequency);
}

size_t Workload::size() const {
    return queries.size();
}

}
