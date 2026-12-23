#include "estimator_internal.hpp"

namespace wavsc {

CompactDistribution merge_distributions(
    const CompactDistribution& d1, double w1,
    const CompactDistribution& d2, double w2) {

    CompactDistribution result;
    double total = w1 + w2;
    if (total <= 0) return result;

    bool d1_bound = (d1.group != kNoGroup);
    bool d2_bound = (d2.group != kNoGroup);
    if ((d1_bound && d2_bound && d1.group != d2.group) || d1.label != d2.label)
        return (w1 >= w2) ? d1 : d2;

    result.group = d1_bound ? d1.group : d2.group;
    result.label = d1_bound ? d1.label : d2.label;

    double norm1 = d1.total_weight > 0 ? d1.total_weight : 1.0;
    double norm2 = d2.total_weight > 0 ? d2.total_weight : 1.0;

    std::unordered_set<VertexId> exact;
    for (const auto& [v, w] : d1.exact_weights) exact.insert(v);
    for (const auto& [v, w] : d2.exact_weights) exact.insert(v);
    for (VertexId v : exact) {
        double p1 = d1.get(v) / norm1;
        double p2 = d2.get(v) / norm2;
        result.exact_weights[v] = (w1 * p1 + w2 * p2) / total;
    }

    std::size_t size1 = d1.exact_weights.size() + d1.residual_count;
    std::size_t size2 = d2.exact_weights.size() + d2.residual_count;
    std::size_t size = std::max(size1, size2);
    result.residual_count = size > exact.size() ? size - exact.size() : 0;
    if (result.residual_count > 0) {
        double residual1 = d1.average / norm1;
        double residual2 = d2.average / norm2;
        result.average = (w1 * residual1 + w2 * residual2) / total;
    }
    result.total_weight = 1.0;
    result.is_uniform = d1.is_uniform && d2.is_uniform;
    return result;
}

bool has_directed_edge(const QueryGraph& query, int from, int to) {
    if (from < 0 || static_cast<std::size_t>(from) >= query.adjacency().size()) return false;
    for (const auto& edge : query.adjacency()[from])
        if (edge.to == to) return true;
    return false;
}

EstimatorImpl::EstimatorImpl(const Summary& summary)
    : summary_(summary) {
    const std::size_t n = summary_.num_groups;
    for (const auto& [bucket, rate] : summary_.closure_rates_3d) {
        auto& table = closure_rates_3d_index_[encode_directions(bucket.directions)];
        if (table.empty()) table.resize(n * n * n, -1.0);
        std::size_t index = static_cast<std::size_t>(bucket.src_group) * n * n
                          + static_cast<std::size_t>(bucket.via_group) * n
                          + static_cast<std::size_t>(bucket.dst_group);
        if (index < n * n * n) table[index] = std::clamp(rate, 0.0, 1.0);
    }
}

void EstimatorImpl::index_query_edge_labels(const QueryGraph& query) {
    query_edge_labels_.clear();
    for (std::size_t u = 0; u < query.vertex_count(); ++u) {
        for (const auto& edge : query.adjacency()[u]) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32)
                         | static_cast<uint64_t>(static_cast<uint32_t>(edge.to));
            query_edge_labels_[key] = edge.label;
        }
    }
}

double EstimatorImpl::estimate(const QueryGraph& query) {
    index_query_edge_labels(query);
    return execute(query);
}

Estimator::Estimator(const Summary& summary)
    : impl_(std::make_unique<EstimatorImpl>(summary)) {}

Estimator::~Estimator() = default;

double Estimator::estimate(const QueryGraph& query) {
    return impl_->estimate(query);
}

}
