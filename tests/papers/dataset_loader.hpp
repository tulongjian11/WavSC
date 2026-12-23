#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "wavsc/graph.hpp"

namespace experiment {

namespace fs = std::filesystem;
using wavsc::DataGraph;
using wavsc::QueryGraph;
using wavsc::Workload;

struct QueryEntry {
    int query_id{-1};
    std::string name;
    std::string query_path;
    std::string true_card_path;
    std::string category;
};

inline fs::path data_root() {
    for (const fs::path& path : {"data", "../data", "../../data"}) {
        if (fs::is_directory(path)) return path;
    }
    throw std::runtime_error("Cannot find the data directory");
}

inline bool is_undirected_dataset(const std::string& dataset) {
    return dataset == "yeast" || dataset == "dblp" || dataset == "patents"
        || dataset == "youtube";
}

inline bool has_edge_labels(const std::string& dataset) {
    return dataset == "imdb" || dataset == "imdb_role";
}

inline fs::path data_graph_path(const fs::path& root, const std::string& dataset) {
    fs::path directory = root / "dataset" / dataset;
    for (const fs::path& path : {
        directory / (dataset + ".graph"),
        directory / (dataset + ".txt")
    }) {
        if (fs::is_regular_file(path)) return path;
    }
    throw std::runtime_error("Cannot find the data graph for dataset: " + dataset);
}

inline DataGraph load_data_graph(const fs::path& path, const std::string& dataset) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open graph: " + path.string());

    std::vector<int> vertex_labels;
    std::vector<std::tuple<int, int, int>> edges;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream input(line);
        char type;
        input >> type;

        if (type == 'v') {
            int id;
            int label;
            input >> id >> label;
            if (static_cast<int>(vertex_labels.size()) <= id) {
                vertex_labels.resize(id + 1, -1);
            }
            vertex_labels[id] = label;
        } else if (type == 'e') {
            int source;
            int target;
            int label = 0;
            input >> source >> target;
            if (has_edge_labels(dataset)) input >> label;
            edges.emplace_back(source, target, label);
        }
    }

    DataGraph graph;
    for (std::size_t id = 0; id < vertex_labels.size(); ++id) {
        if (vertex_labels[id] < 0) {
            throw std::runtime_error("Vertex " + std::to_string(id) + " has no label in " + path.string());
        }
        graph.add_vertex(vertex_labels[id]);
    }
    for (const auto& [source, target, label] : edges) {
        graph.add_edge(source, target, label);
        if (is_undirected_dataset(dataset)) {
            graph.add_edge(target, source, label);
        }
    }
    return graph;
}

inline QueryGraph load_query_graph(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open query: " + path.string());

    std::vector<int> vertex_labels;
    std::vector<std::tuple<int, int, int>> edges;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::istringstream input(line);
        char type;
        input >> type;

        if (type == 'v') {
            int id;
            int label;
            input >> id >> label;
            if (static_cast<int>(vertex_labels.size()) <= id) vertex_labels.resize(id + 1, -1);
            vertex_labels[id] = label;
        } else if (type == 'e') {
            int source;
            int target;
            int label = 0;
            input >> source >> target >> label;
            edges.emplace_back(source, target, label);
        }
    }

    QueryGraph query;
    for (int label : vertex_labels) query.add_vertex(label);
    for (const auto& [source, target, label] : edges) {
        query.add_edge(source, target, label);
    }
    return query;
}

inline uint64_t load_true_cardinality(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open cardinality: " + path.string());
    uint64_t cardinality = 0;
    file >> cardinality;
    return cardinality;
}

inline std::string query_category(const fs::path& relative_path) {
    if (relative_path.has_parent_path()
        && relative_path.parent_path() != fs::path(".")) {
        return relative_path.parent_path().filename().string();
    }
    std::string name = relative_path.filename().string();
    if (name.rfind("query_", 0) != 0) return "unknown";
    std::string stem = relative_path.stem().string().substr(6);
    auto separator = stem.rfind('_');
    return separator == std::string::npos ? "unknown" : stem.substr(0, separator);
}

inline std::vector<QueryEntry> scan_query_entries(
    const fs::path& root,
    const std::string& dataset) {
    fs::path query_root = root / "queryset" / dataset;
    fs::path truth_root = root / "TrueCardinalities" / dataset;
    if (!fs::is_directory(query_root) || !fs::is_directory(truth_root)) {
        throw std::runtime_error("Missing query or cardinality directory for: " + dataset);
    }

    std::vector<QueryEntry> entries;
    for (const auto& item : fs::recursive_directory_iterator(query_root)) {
        if (!item.is_regular_file()) continue;
        fs::path relative = fs::relative(item.path(), query_root);
        std::string filename = relative.filename().string();
        if (filename.empty() || filename[0] == '.' || filename[0] == '_') continue;
        fs::path truth_path = truth_root / relative;
        if (!fs::is_regular_file(truth_path)) continue;
        entries.push_back({
            -1,
            relative.generic_string(),
            item.path().string(),
            truth_path.string(),
            query_category(relative)
        });
    }

    std::sort(entries.begin(), entries.end(),
              [](const QueryEntry& left, const QueryEntry& right) {
                  return left.query_path < right.query_path;
              });
    for (std::size_t i = 0; i < entries.size(); ++i) {
        entries[i].query_id = static_cast<int>(i);
    }
    if (entries.size() < 2) {
        throw std::runtime_error("At least two valid queries are required");
    }
    return entries;
}

inline Workload build_workload(const std::vector<QueryEntry>& entries) {
    Workload workload;
    for (const QueryEntry& entry : entries) {
        workload.add_query(load_query_graph(entry.query_path), 1.0);
    }
    return workload;
}

}
