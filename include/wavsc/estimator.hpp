#pragma once

#include <memory>

#include "wavsc/graph.hpp"
#include "wavsc/summary.hpp"

namespace wavsc {

class EstimatorImpl;

// The summary must outlive the estimator.

class Estimator {
public:
    explicit Estimator(const Summary& summary);
    ~Estimator();

    double estimate(const QueryGraph& query);

private:
    std::unique_ptr<EstimatorImpl> impl_;
};

}
