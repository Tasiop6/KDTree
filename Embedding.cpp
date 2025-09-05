// Embedding.cpp
#include "Embedding.hpp"
#include "InvalidFileException.hpp" 

#include <sstream>
#include <cctype>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <fstream> 

// === helpers ===
namespace {
    inline void ltrim(std::string& s) {
        s.erase(s.begin(),
                std::find_if(s.begin(), s.end(),
                             [](unsigned char ch){ return !std::isspace(ch); }));
    }
    inline void rtrim(std::string& s) {
        s.erase(std::find_if(s.rbegin(), s.rend(),
                             [](unsigned char ch){ return !std::isspace(ch); }).base(),
                s.end());
    }
    inline void trim(std::string& s) { ltrim(s); rtrim(s); }
}

// === constructors ===
Embedding::Embedding(const char* line) {
    if (!line) throw std::invalid_argument("Embedding: null C-string");
    parseFromLine(std::string(line));
}

Embedding::Embedding(const std::string& line) {
    parseFromLine(line);
}

Embedding::Embedding(const Embedding& e)
    : word(e.word), v(e.v) {}

// === private helpers ===
void Embedding::parseFromLine(const std::string& line) {
    std::stringstream ss(line);
    std::string token;

    bool first = true;
    std::vector<double> values;
    std::string w;

    while (std::getline(ss, token, ',')) {
        trim(token);
        if (first) {
            if (token.empty())
                throw std::invalid_argument("Embedding: empty word in CSV line");
            w = token;
            first = false;
        } else {
            if (token.empty())
                throw std::invalid_argument("Embedding: empty numeric token in CSV line");
            try {
                values.push_back(std::stod(token));
            } catch (const std::exception&) {
                throw std::invalid_argument("Embedding: invalid number '" + token + "'");
            }
        }
    }

    if (first){
        throw std::invalid_argument("Embedding: CSV line has no content");
    }
    if (values.empty()){
        throw std::invalid_argument("Embedding: vector has zero dimensions");
    }

    word = std::move(w);
    v    = std::move(values);
}

void Embedding::assertSameDims(const Embedding& e) const {
    if (v.size() != e.v.size()) {
        throw std::invalid_argument("Embedding: dimension mismatch");
    }
}

// === getters ===
std::string Embedding::getWord() const { return word; }
std::vector<double> Embedding::getVector() const { return v; }
int Embedding::getDimensions() const { return static_cast<int>(v.size()); }

// === assignment ===
Embedding& Embedding::operator=(const Embedding& e) {
    if (this != &e) {
        word = e.word;
        v    = e.v;
    }
    return *this;
}

// === arithmetic ===
Embedding Embedding::operator+(const Embedding& e) const {
    assertSameDims(e);
    Embedding result(*this);
    result.word = this->word + "+" + e.word;
    for (size_t i = 0; i < v.size(); ++i) {
        result.v[i] = v[i] + e.v[i];
    }
    return result;
}

Embedding Embedding::operator-(const Embedding& e) const {
    assertSameDims(e);
    Embedding result(*this);
    result.word = this->word + "-" + e.word;
    for (size_t i = 0; i < v.size(); ++i) {
        result.v[i] = v[i] - e.v[i];
    }
    return result;
}

// === cosine similarity ===
double Embedding::operator*(const Embedding& e) const {
    assertSameDims(e);
    if (v.empty()) throw std::invalid_argument("Embedding: zero-length vectors");

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        dot += v[i] * e.v[i];
        n1  += v[i] * v[i];
        n2  += e.v[i] * e.v[i];
    }
    const double mag1 = std::sqrt(n1);
    const double mag2 = std::sqrt(n2);
    if (mag1 == 0.0 || mag2 == 0.0)
        throw std::invalid_argument("Embedding: cosine similarity undefined for zero vector");

    return dot / (mag1 * mag2);
}

// === L2 norm (magnitude) ===
double Embedding::operator!() const {
    double sum = 0.0;
    for (double x : v) sum += x * x;
    return std::sqrt(sum);
}

// === pretty-print ===
std::ostream& operator<<(std::ostream& os, const Embedding& e) {
    os << '[' << e.word << "] ";
    for (size_t i = 0; i < e.v.size(); ++i) {
        os << e.v[i];
        if (i + 1 < e.v.size()) os << ", ";
    }
    os << '\n';
    return os;
}

// === free function: read CSV into vector<Embedding> ===
std::vector<Embedding> readVectors(const std::string& filename) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        throw InvalidFileException();
    }

    std::vector<Embedding> embeddings;
    std::string line;

    while (std::getline(infile, line)) {
        // skip empty lines
        if (line.empty()) continue;

        embeddings.emplace_back(line); // Embedding(const std::string&)
    }

    return embeddings;
}
