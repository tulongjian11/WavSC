#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

namespace experiment {

inline double q_error(double estimate, double truth) {
    if (estimate <= 0.0) estimate = 1.0;
    if (truth <= 0.0) return std::abs(estimate) + 1.0;
    return std::max(estimate / truth, truth / estimate);
}

struct QueryResult {
    int query_id{-1};
    std::string name;
    std::string category;
    double truth{0.0};
    double estimate{0.0};
    double error{1.0};
    double elapsed_ms{0.0};
};

struct ExperimentResult {
    double build_ms{0.0};
    std::size_t base_index_bytes{0};
    std::size_t extra_budget_bytes{0};
    std::vector<QueryResult> queries;

    double storage_mb() const {
        return static_cast<double>(base_index_bytes + extra_budget_bytes) / 1024.0 / 1024.0;
    }

    double mean() const {
        if (queries.empty()) return 0.0;
        double total = std::accumulate(
            queries.begin(), queries.end(), 0.0,
            [](double sum, const QueryResult& query) {
                return sum + query.error;
            });
        return total / static_cast<double>(queries.size());
    }

    double median() const {
        std::vector<double> values;
        values.reserve(queries.size());
        for (const QueryResult& query : queries) values.push_back(query.error);
        std::sort(values.begin(), values.end());
        if (values.empty()) return 0.0;
        std::size_t middle = values.size() / 2;
        if (values.size() % 2 == 0) return (values[middle - 1] + values[middle]) / 2.0;
        return values[middle];
    }

    double geometric_mean() const {
        if (queries.empty()) return 0.0;
        double total = 0.0;
        for (const QueryResult& query : queries) {
            total += std::log(std::max(query.error, 1.0));
        }
        return std::exp(total / static_cast<double>(queries.size()));
    }

    double percentile(double fraction) const {
        std::vector<double> values;
        values.reserve(queries.size());
        for (const QueryResult& query : queries) values.push_back(query.error);
        std::sort(values.begin(), values.end());
        if (values.empty()) return 0.0;
        std::size_t index = static_cast<std::size_t>(
            std::ceil(fraction * static_cast<double>(values.size())) - 1);
        return values[std::min(index, values.size() - 1)];
    }

    double mean_query_ms() const {
        if (queries.empty()) return 0.0;
        double total = std::accumulate(
            queries.begin(), queries.end(), 0.0,
            [](double sum, const QueryResult& query) {
                return sum + query.elapsed_ms;
            });
        return total / static_cast<double>(queries.size());
    }
};

}
