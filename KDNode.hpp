class KDNode {
private:
  Embedding e;
  int split_axis;
  KDNode* left;
  KDNode* right;
  KDNode* parent;
  
public:  
  KDNode(Embedding& e, int split_axis, Node* left, Node* right, Node* parent);
  KDNode(const KDNode& node);
  ~KDNode();

  Embedding& getEmbedding() const;
  KDNode* getLeft() const;
  KDNode* getRight() const;
  KDNode* getParent() const;
  void setLeft(KDNode*);
  void setRight(KDNode*);
  void setParent(KDNode*);
};
