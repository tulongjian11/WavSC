#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

namespace wavsc {

// Pattern codes encode vertex labels, edge labels and directions; W matches any vertex label.

inline std::string direction_symbol(bool is_forward) {
    return is_forward ? "->" : "<-";
}

inline std::string build_directed_pattern_code(
    const std::vector<int>& labels,
    const std::vector<bool>& directions,
    const std::vector<int>& edge_labels = {}) {

    if (labels.empty()) return "wav:";

    auto label_str = [](int l) -> std::string {
        return (l == -1) ? "W" : std::to_string(l);
    };

    std::string code = "wav:" + label_str(labels[0]);

    for (std::size_t i = 1; i < labels.size(); ++i) {
        if (i - 1 < edge_labels.size()) {
            code += "(" + std::to_string(edge_labels[i - 1]) + ")";
        }
        bool is_forward = (i - 1 < directions.size()) ? directions[i - 1] : true;
        code += direction_symbol(is_forward);
        code += label_str(labels[i]);
    }

    return code;
}

inline std::tuple<std::vector<int>, std::vector<bool>, std::vector<int>>
parse_directed_pattern_code(const std::string& pattern_code) {
    std::vector<int> labels;
    std::vector<bool> directions;
    std::vector<int> edge_labels;

    if (pattern_code.substr(0, 4) != "wav:") {
        return {labels, directions, edge_labels};
    }

    auto parse_label = [](const std::string& s) -> int {
        if (s == "W") return -1;
        return std::stoi(s);
    };

    std::string content = pattern_code.substr(4);
    std::string current_label;
    std::string current_edge_label;
    bool in_edge_label = false;

    for (std::size_t i = 0; i < content.size(); ++i) {
        char c = content[i];

        if (c == '(') {
            if (!current_label.empty()) {
                labels.push_back(parse_label(current_label));
                current_label.clear();
            }
            in_edge_label = true;
        } else if (c == ')') {
            if (!current_edge_label.empty()) {
                edge_labels.push_back(std::stoi(current_edge_label));
                current_edge_label.clear();
            }
            in_edge_label = false;
        } else if (c == '-' && i + 1 < content.size() && content[i + 1] == '>') {
            if (!current_label.empty()) {
                labels.push_back(parse_label(current_label));
                current_label.clear();
            }
            directions.push_back(true);
            ++i;
        } else if (c == '<' && i + 1 < content.size() && content[i + 1] == '-') {
            if (!current_label.empty()) {
                labels.push_back(parse_label(current_label));
                current_label.clear();
            }
            directions.push_back(false);
            ++i;
        } else if (c == '-') {
            if (!current_label.empty()) {
                labels.push_back(parse_label(current_label));
                current_label.clear();
            }
            directions.push_back(true);
        } else if (in_edge_label) {
            current_edge_label += c;
        } else {
            current_label += c;
        }
    }

    if (!current_label.empty()) {
        labels.push_back(parse_label(current_label));
    }

    return {labels, directions, edge_labels};
}

inline std::string reverse_directed_pattern_code(const std::string& pattern_code) {
    auto [labels, directions, edge_labels] = parse_directed_pattern_code(pattern_code);

    if (labels.empty()) return pattern_code;

    std::reverse(labels.begin(), labels.end());
    std::reverse(directions.begin(), directions.end());
    std::reverse(edge_labels.begin(), edge_labels.end());

    for (std::size_t i = 0; i < directions.size(); ++i) {
        directions[i] = !directions[i];
    }

    return build_directed_pattern_code(labels, directions, edge_labels);
}

inline std::string flip_arrow_direction(const std::string& pattern_code) {
    auto [labels, directions, edge_labels] = parse_directed_pattern_code(pattern_code);
    if (labels.empty()) return pattern_code;

    for (std::size_t i = 0; i < directions.size(); ++i) {
        directions[i] = !directions[i];
    }

    return build_directed_pattern_code(labels, directions, edge_labels);
}

// closing_from_end selects the direction of the edge joining the path endpoints.

inline std::string closed_pattern_code(
    const std::string& path_code,
    int closing_label,
    bool closing_from_end) {
    return path_code + "|C" + std::to_string(closing_label) + (closing_from_end ? "F" : "R");
}

}
