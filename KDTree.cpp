// KDTree.cpp
#include "KDTree.hpp"
#include "InvalidFileException.hpp"
#include "InvalidDimensionsException.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <queue>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

// ---------- helpers (internal) ------------------------------------------------

// cosine-based distance using Embedding::operator*
static inline double cosine_distance(const Embedding& a, const Embedding& b) {
    return 1.0 - (a * b);
}

// collect (preorder) all embeddings from a subtree
static void collect_embeddings(const KDNode* n, std::vector<Embedding>& out) {
    if (!n) return;
    out.push_back(n->getEmbedding());
    collect_embeddings(n->getLeft(),  out);
    collect_embeddings(n->getRight(), out);
}

// build KD-tree from [L, R] slice of embeddings, splitting on axis
static KDNode* build_kdtree(std::vector<Embedding>& arr,
                            int L, int R, int axis, int dims, KDNode* parent)
{
    if (L > R) return nullptr;

    const int mid = L + (R - L) / 2;

    std::nth_element(arr.begin() + L, arr.begin() + mid, arr.begin() + R + 1,
        [axis](const Embedding& x, const Embedding& y) {
            const auto xv = x.getVector();
            const auto yv = y.getVector();
            return xv[axis] < yv[axis];
        });

    KDNode* node = new KDNode(arr[mid], axis, nullptr, nullptr, parent);

    const int next_axis = (axis + 1) % dims;
    node->setLeft ( build_kdtree(arr, L,     mid - 1, next_axis, dims, node) );
    node->setRight( build_kdtree(arr, mid+1, R,       next_axis, dims, node) );
    return node;
}

// deep clone of KD-subtree (parent fixed to new tree)
static KDNode* clone_subtree(const KDNode* n, KDNode* parent) {
    if (!n) return nullptr;
    KDNode* copy = new KDNode(*n);
    copy->setParent(parent);
    copy->setLeft ( clone_subtree(n->getLeft(),  copy) );
    copy->setRight( clone_subtree(n->getRight(), copy) );
    return copy;
}

// delete KD-subtree
static void destroy_subtree(KDNode* n) {
    if (!n) return;
    destroy_subtree(n->getLeft());
    destroy_subtree(n->getRight());
    delete n;
}

// KNN recursive search (interface doesn’t expose split-axis, so visit both)
static void knn_recurse(const KDNode* node, const Embedding& query, int k,
                        std::priority_queue<Distance>& pq)
{
    if (!node) return;

    const Embedding& cur = node->getEmbedding();
    const double d = cosine_distance(query, cur);

    pq.emplace(d, cur.getWord());
    std::cout.setf(std::ios::fixed, std::ios::floatfield);
    std::cout.precision(5);
    std::cout << "Adding : " << d << " [" << cur.getWord() << "]\n";

    if ((int)pq.size() > k) {
        const Distance top = pq.top();
        pq.pop();
        std::cout << "Removing: " << top << "\n";
    }

    knn_recurse(node->getLeft(),  query, k, pq);
    knn_recurse(node->getRight(), query, k, pq);
}

// preorder printer
static void preorder_print(std::ostream& os, const KDNode* n) {
    if (!n) return;
    os << n->getEmbedding().getWord() << '\n';
    preorder_print(os, n->getLeft());
    preorder_print(os, n->getRight());
}

// ---------- KDTree methods ----------------------------------------------------

// constructor from filename (CSV)
KDTree::KDTree(const char* filename)
    : size(0), root(nullptr)
{
    std::ifstream in(filename);
    if (!in.is_open()) {
        throw InvalidFileException();
    }

    std::vector<Embedding> items;
    std::string line;

    int dims = -1;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Embedding e(line);
        if (dims < 0) {
            dims = e.getDimensions();
        } else if (e.getDimensions() != dims) {
            throw InvalidDimensionsException();
        }
        items.emplace_back(e);
    }

    size = static_cast<int>(items.size());
    if (size == 0) { root = nullptr; return; }

    root = build_kdtree(items, 0, static_cast<int>(items.size()) - 1, 0, dims, nullptr);
}

// overload that accepts std::string (delegates to const char*)
KDTree::KDTree(const std::string& filename)
    : KDTree(filename.c_str()) {}

KDTree::KDTree(const KDTree& ht)
    : size(ht.size), root(nullptr)
{
    root = clone_subtree(ht.root, nullptr);
}

KDTree::~KDTree() {
    destroy_subtree(root);
    root = nullptr;
    size = 0;
}

// deep assignment
KDTree& KDTree::operator=(const KDTree& tree) {
    if (this == &tree) return *this;
    destroy_subtree(root);
    size = tree.size;
    root = clone_subtree(tree.root, nullptr);
    return *this;
}

// += : merge right tree into *this, dedupe by word, require same dimensions
KDTree& KDTree::operator+=(const KDTree& tree) {
    // collect embeddings from both trees
    std::vector<Embedding> all;
    collect_embeddings(this->root, all);
    collect_embeddings(tree.root, all);

    if (all.empty()) {
        destroy_subtree(root);
        root = nullptr;
        size = 0;
        return *this;
    }

    // check dimensions & dedupe by word
    int dims = all.front().getDimensions();
    std::unordered_map<std::string, Embedding> uniq;
    uniq.reserve(all.size());

    for (const auto& e : all) {
        if (e.getDimensions() != dims) {
            throw InvalidDimensionsException();
        }
        // if duplicate word appears, keep first occurrence (per spec: show once)
        if (uniq.find(e.getWord()) == uniq.end()) {
            uniq.emplace(e.getWord(), e);
        }
    }

    // rebuild tree from unique embeddings
    std::vector<Embedding> items;
    items.reserve(uniq.size());
    for (auto& kv : uniq) items.push_back(kv.second);

    destroy_subtree(root);
    size = static_cast<int>(items.size());
    root = nullptr;
    if (size > 0) {
        root = build_kdtree(items, 0, size - 1, 0, dims, nullptr);
    }
    return *this;
}

// + : return new tree that is the merge of lhs and rhs
KDTree KDTree::operator+(const KDTree& tree) const {
    KDTree out(*this);
    out += tree;
    return out;
}

// KNN search with messages
std::vector<Distance> KDTree::KNN_search(const Embedding& e, int k) {
    if (k <= 0 || !root) return {};

    std::priority_queue<Distance> pq;
    knn_recurse(root, e, k, pq);

    // dump to vector in ascending distance
    std::vector<Distance> out;
    out.reserve(pq.size());
    while (!pq.empty()) {
        out.push_back(pq.top());
        pq.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// stream printer (preorder, one word per line)
std::ostream& operator<<(std::ostream& stream, const KDTree& t) {
    preorder_print(stream, t.root);
    return stream;
}