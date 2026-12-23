#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "dataset_loader.hpp"
#include "experiment_utils.hpp"
#include "wavsc/builder.hpp"
#include "wavsc/estimator.hpp"

using namespace wavsc;
using namespace experiment;

namespace {

struct Args {
    int threads{1};
    std::string dataset{"yeast"};
    std::string outdir;
    std::string grouping{"workload"};
    double budget{0.0};
    bool budget_set{false};
    int seed{49};
};

const char* const kUsage =
    "Usage: wav_reproduce [options]\n"
    "  --dataset NAME     dataset name under data/ (default: yeast)\n"
    "  --threads N        construction threads (default: 16 with OpenMP, 1 otherwise)\n"
    "  --out DIR          output directory (default: results/<dataset>_<build>)\n"
    "  --budget M         storage budget multiplier B / B0 = 1 + alpha\n"
    "                     (default: dataset-specific, 1.1 otherwise)\n"
    "  --seed S           seed of the workload/test split (default: 49)\n"
    "  --grouping NAME    workload: quasi-stable step weighted by workload label-pair frequency (default)\n"
    "                     color: COLOR vertex grouping\n";

double paper_budget(const std::string& dataset) {
    static const std::map<std::string, double> budgets = {
        {"yeast", 1.2}, {"dblp", 2.0}, {"youtube", 2.0},
        {"patents", 1.1}, {"imdb", 1.05}, {"imdb_role", 1.05}};
    auto it = budgets.find(dataset);
    return it != budgets.end() ? it->second : 1.1;
}

bool paper_skips_closure_sampling(const std::string& dataset) {
    return dataset == "imdb" || dataset == "imdb_role";
}

double parse_double(const std::string& option, const std::string& value) {
    try {
        std::size_t used = 0;
        double parsed = std::stod(value, &used);
        if (used == value.size()) return parsed;
    } catch (const std::exception&) {
    }
    throw std::runtime_error("Invalid value for " + option + ": " + value);
}

int parse_int(const std::string& option, const std::string& value) {
    try {
        std::size_t used = 0;
        int parsed = std::stoi(value, &used);
        if (used == value.size()) return parsed;
    } catch (const std::exception&) {
    }
    throw std::runtime_error("Invalid value for " + option + ": " + value);
}

Args parse_args(int argc, char** argv) {
    Args args;
#ifdef _OPENMP
    args.threads = 16;
#endif

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << kUsage;
            std::exit(0);
        }
        if (i + 1 >= argc) throw std::runtime_error("Missing value for argument: " + arg);
        std::string value = argv[++i];
        if (arg == "--threads") {
            args.threads = parse_int(arg, value);
        } else if (arg == "--dataset") {
            args.dataset = value;
        } else if (arg == "--out") {
            args.outdir = value;
        } else if (arg == "--budget") {
            args.budget = parse_double(arg, value);
            args.budget_set = true;
        } else if (arg == "--seed") {
            args.seed = parse_int(arg, value);
        } else if (arg == "--grouping") {
            args.grouping = value;
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (args.threads < 1) throw std::runtime_error("Thread count must be positive");
#ifndef _OPENMP
    args.threads = 1;
#endif
    if (args.dataset.empty()) throw std::runtime_error("Dataset name cannot be empty");
    if (!args.budget_set) args.budget = paper_budget(args.dataset);
    if (!std::isfinite(args.budget) || args.budget < 1.0) {
        throw std::runtime_error("--budget must be at least 1");
    }
    if (args.grouping != "color" && args.grouping != "workload") {
        throw std::runtime_error("--grouping must be color or workload");
    }
    if (args.outdir.empty()) {
#ifdef _OPENMP
        args.outdir = "results/" + args.dataset + "_openmp";
#else
        args.outdir = "results/" + args.dataset + "_single";
#endif
    }
    return args;
}

BuildParams make_params(const Args& args) {
    BuildParams params;

    const GroupingMethod quasi_stable = args.grouping == "workload"
        ? GroupingMethod::WorkloadQuasiStable : GroupingMethod::QuasiStable;
    params.grouping_scheme = {
        {GroupingMethod::Degree, 8},
        {quasi_stable, 8},
        {GroupingMethod::NeighborNodeLabels, 8},
        {GroupingMethod::NodeLabels, 8}
    };
    params.budget_multiplier = args.budget;
    params.max_cycle_size = 6;
    params.closure_sample_paths = 50000;
    params.workload_closure_share = 0.5;
    params.seed = 42;
    params.threads = args.threads;
    params.skip_closure_sampling = paper_skips_closure_sampling(args.dataset);
    return params;
}

ExperimentResult run(
    const Args& args,
    const DataGraph& graph,
    const Workload& workload,
    const std::vector<QueryEntry>& test_entries) {
    ExperimentResult result;

    auto build_start = std::chrono::steady_clock::now();
    Summary summary = build_summary(graph, workload, make_params(args));
    result.build_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - build_start).count();

    result.base_index_bytes = summary.base_index_bytes;
    result.extra_budget_bytes = summary.params.extra_budget_bytes;
    Estimator estimator(summary);

    for (std::size_t i = 0; i < test_entries.size(); ++i) {
        const QueryEntry& entry = test_entries[i];
        QueryGraph query = load_query_graph(entry.query_path);
        uint64_t truth = load_true_cardinality(entry.true_card_path);

        auto start = std::chrono::steady_clock::now();
        double estimate = estimator.estimate(query);
        double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        QueryResult query_result;
        query_result.query_id = entry.query_id;
        query_result.name = entry.name;
        query_result.category = entry.category;
        query_result.truth = static_cast<double>(truth);
        query_result.estimate = std::max(1.0, estimate);
        query_result.elapsed_ms = elapsed_ms;
        query_result.error = (std::isfinite(estimate) && estimate >= 0.0)
            ? q_error(query_result.estimate, query_result.truth)
            : 1e9;
        result.queries.push_back(std::move(query_result));
    }

    return result;
}

void write_results(
    const Args& args,
    std::size_t num_workload,
    const ExperimentResult& result) {
    std::filesystem::create_directories(args.outdir);

    std::ofstream summary(args.outdir + "/summary.csv");
    summary << "dataset,budget,num_queries,build_time_ms,median_qe,gmqe,"
               "mean_qe,p90_qe,p95_qe,p99_qe,per_query_ms,storage_mb\n";
    summary << args.dataset << "," << args.budget << "," << result.queries.size() << ","
            << std::fixed << std::setprecision(2) << result.build_ms << ","
            << std::setprecision(4) << result.median() << ","
            << result.geometric_mean() << ","
            << result.mean() << ","
            << result.percentile(0.90) << ","
            << result.percentile(0.95) << ","
            << result.percentile(0.99) << ","
            << result.mean_query_ms() << ","
            << result.storage_mb() << "\n";

    std::ofstream detail(args.outdir + "/detail.csv");
    detail << "query_id,query,category,true_card,est_card,q_error,est_time_ms\n";
    for (const QueryResult& query : result.queries) {
        std::filesystem::path query_name(query.name);
        query_name.replace_extension();
        detail << query.query_id << ","
               << query_name.generic_string() << ","
               << query.category << ","
               << std::fixed << std::setprecision(0) << query.truth << ","
               << std::setprecision(2) << query.estimate << ","
               << std::setprecision(4) << query.error << ","
               << query.elapsed_ms << "\n";
    }

    std::ofstream params(args.outdir + "/params.txt");
    params << "dataset=" << args.dataset << "\n"
           << "grouping=" << args.grouping << "\n"
           << "budget=" << args.budget << "\n"
           << "seed=" << args.seed << "\n"
           << "threads=" << args.threads << "\n"
           << "num_workload=" << num_workload << "\n"
           << "num_queries=" << result.queries.size() << "\n"
           << "base_index_bytes=" << result.base_index_bytes << "\n"
           << "extra_budget_bytes=" << result.extra_budget_bytes << "\n"
           << "storage_bytes=" << result.base_index_bytes + result.extra_budget_bytes << "\n";

    std::cout << std::fixed << std::setprecision(4)
              << "Median Q-error: " << result.median() << "\n"
              << "GMQE: " << result.geometric_mean() << "\n"
              << "P90 Q-error: " << result.percentile(0.90) << "\n"
              << "P95 Q-error: " << result.percentile(0.95) << "\n"
              << "Build time: " << result.build_ms << " ms\n"
              << "Mean query time: " << result.mean_query_ms() << " ms\n"
              << "Storage: " << result.storage_mb() << " MB\n"
              << "Results: " << args.outdir << "\n";
}

}

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);

        std::filesystem::path root = data_root();
        std::vector<QueryEntry> entries = scan_query_entries(root, args.dataset);

        // Half of the queries form the construction workload and the rest are test queries.

        std::mt19937 split_rng(args.seed + 1);
        std::shuffle(entries.begin(), entries.end(), split_rng);
        const std::size_t workload_size = std::max<std::size_t>(1, entries.size() / 2);
        std::vector<QueryEntry> workload_entries(entries.begin(), entries.begin() + workload_size);
        std::vector<QueryEntry> test_entries(entries.begin() + workload_size, entries.end());
        std::sort(test_entries.begin(), test_entries.end(),
                  [](const QueryEntry& left, const QueryEntry& right) {
                      return left.query_path < right.query_path;
                  });

        std::cout << "Loading " << args.dataset << "\n";
        DataGraph graph = load_data_graph(
            data_graph_path(root, args.dataset), args.dataset);
        Workload workload = build_workload(workload_entries);
        std::cout << "Vertices: " << graph.vertex_count()
                  << ", workload: " << workload.size()
                  << ", test: " << test_entries.size()
                  << ", threads: " << args.threads << "\n"
                  << "Budget: " << args.budget << " x B0"
                  << ", grouping: " << args.grouping
                  << ", seed: " << args.seed << "\n";

        write_results(args, workload.size(), run(args, graph, workload, test_entries));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
