// KDTree.hpp
#ifndef KDTREE_HPP
#define KDTREE_HPP

#include "KDNode.hpp"
#include "Embedding.hpp"
#include "Distance.hpp"
#include <vector>
#include <ostream>

class KDTree {
private:
    int     size;
    KDNode* root;

public:

    KDTree(const char* filename);
    KDTree(const std::string& filename);
    KDTree(const KDTree& ht);
    ~KDTree();

    std::vector<Distance> KNN_search(const Embedding& e, int k);


    KDTree& operator=(const KDTree& tree);
    KDTree& operator+=(const KDTree& tree);
    KDTree  operator+(const KDTree& tree) const;


    friend std::ostream& operator<<(std::ostream& stream, const KDTree& t);
};

#endif
