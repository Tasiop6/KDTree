// Embedding.hpp
#ifndef EMBEDDING_HPP
#define EMBEDDING_HPP

#include <string>
#include <vector>
#include <stdexcept>
#include <ostream>

// Forward-declare free function at bottom

class Embedding {
private:
    std::string word;
    std::vector<double> v;

    // Helpers
    void parseFromLine(const std::string& line);
    void assertSameDims(const Embedding& e) const;

public:
    // --- Constructors ---
    Embedding(const char* line);
    Embedding(const std::string& line);
    Embedding(const Embedding& e);

    // --- Getters ---
    std::string getWord() const;
    std::vector<double> getVector() const;
    int getDimensions() const;

    // --- Assignment ---
    Embedding& operator=(const Embedding& e);

    // --- Operators ---
    Embedding operator+(const Embedding& e) const; // element-wise sum
    Embedding operator-(const Embedding& e) const; // element-wise diff
    double    operator*(const Embedding& e) const; // cosine similarity
    double    operator!() const;                   // L2 norm

    // --- Friend for printing ---
    friend std::ostream& operator<<(std::ostream& os, const Embedding& e);
};

// Free function (NOT a member) — implemented in Embedding.cpp
// Reads a CSV file: each line "word,val1,val2,..."
std::vector<Embedding> readVectors(const std::string& filename);

#endif // EMBEDDING_HPP