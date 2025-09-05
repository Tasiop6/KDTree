// KDNode.cpp
#include "KDNode.hpp"

KDNode::KDNode(Embedding& e, int split_axis, KDNode* left, KDNode* right, KDNode* parent)
    : e(e), split_axis(split_axis), left(left), right(right), parent(parent) {}

// Copy constructor
KDNode::KDNode(const KDNode& node)
    : e(node.e), split_axis(node.split_axis),
      left(node.left), right(node.right), parent(node.parent) {}

// Destructor
KDNode::~KDNode() {}

Embedding& KDNode::getEmbedding() const {
    return const_cast<Embedding&>(e);
}

KDNode* KDNode::getLeft() const {
    return left;
}

KDNode* KDNode::getRight() const {
    return right;
}

KDNode* KDNode::getParent() const {
    return parent;
}

void KDNode::setLeft(KDNode* l) {
    left = l;
}

void KDNode::setRight(KDNode* r) {
    right = r;
}

void KDNode::setParent(KDNode* p) {
    parent = p;
}