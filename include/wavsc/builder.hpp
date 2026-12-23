#pragma once

#include "wavsc/graph.hpp"
#include "wavsc/summary.hpp"

namespace wavsc {

Summary build_summary(const DataGraph& graph, const Workload& workload, BuildParams params);

}
