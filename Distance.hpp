// Distance.hpp
#ifndef DISTANCE_HPP
#define DISTANCE_HPP

#include <string>
#include <ostream>

struct Distance {
    double distance;
    std::string word;

    Distance() : distance(0.0), word() {}
    Distance(double d, const std::string& w) : distance(d), word(w) {}

    bool operator<(const Distance& other) const {
        return distance < other.distance;
    }

    friend std::ostream& operator<<(std::ostream& os, const Distance& d);
};

#endif // DISTANCE_HPP