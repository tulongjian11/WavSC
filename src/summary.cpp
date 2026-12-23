#include "wavsc/summary.hpp"

#include <functional>

namespace wavsc {

namespace {

inline void hash_combine(std::size_t& seed, std::size_t value) {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

}

bool Bucket2D::operator==(const Bucket2D& other) const noexcept {
    return groups == other.groups && directions == other.directions;
}

std::size_t Bucket2DHash::operator()(const Bucket2D& value) const noexcept {
    std::size_t seed = 0;
    hash_combine(seed, std::hash<int>{}(value.groups.first));
    hash_combine(seed, std::hash<int>{}(value.groups.second));
    for (int8_t direction : value.directions) {
        hash_combine(seed, std::hash<int>{}(static_cast<int>(direction)));
    }
    return seed;
}

}
