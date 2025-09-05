// Distance.cpp
#include "Distance.hpp"
#include <iomanip>

std::ostream& operator<<(std::ostream& os, const Distance& d) {

    std::ios::fmtflags f = os.flags();
    std::streamsize    p = os.precision();

    os.setf(std::ios::fixed, std::ios::floatfield);
    os.precision(5);


    os << d.distance << " [" << d.word << "]";

    os.flags(f);
    os.precision(p);
    return os;
}