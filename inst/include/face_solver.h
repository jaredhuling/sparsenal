#ifndef SPARSENAL_FACE_SOLVER_H
#define SPARSENAL_FACE_SOLVER_H

// Active-set solver shared by the lasso and by fusion penalties on a graph:
//   F(x) = 1/2 ||b - A x||^2 + sum_i w_i |c_i'x|,
// where each row c_i is a coordinate (e_j) or a scaled difference
// (c (e_a - e_b)). The lasso has coordinate rows only.
//
// A face is given by the rows held at zero and the signs of the others. The
// zero differences join coordinates into components of equal value, and a zero
// coordinate pins its component at zero, so x = N a with one column of N per
// component that is not pinned. On a face F is a quadratic in a.
//
// 1. Minimize that quadratic. If signs change on the way, hold all of these
//    rows at zero when that lowers F. Otherwise minimize F exactly along the
//    segment (a convex piecewise quadratic) and hold the rows that reach zero
//    there.
// 2. At the minimizer of a face, complete the dual on the zero rows:
//    C_F'z = h with |z_i| <= w_i, where h = -grad - C_S'z_S. If this is
//    possible the point is optimal.
// 3. Otherwise some set V of coordinates violates the balance. With
//    v = 1_V (or -1_V), the derivative of F along v is
//    sum_{i crossing V} w_i |c_i'v| - |h(V)| < 0. The crossing rows are
//    released with the sign of c_i'v.
// Several violated sets can be released together. If the resulting step does
// not lower F, the largest violation is released alone and F is minimized
// along its v, which always lowers F. F therefore decreases between the
// minimizers of successive faces, no face is minimized twice, and the method
// cannot cycle. The limits below bound work only.
//
// For the lasso the columns of a face can become dependent when a coordinate
// enters, for instance once there are as many as rows. The coordinate then
// enters along the direction in which the others adjust, and one of them
// leaves when it reaches zero.
//
// The caller accepts a point by its own certificate in the original
// coordinates. A false return leaves the caller's start unchanged.

#include "sparsenal_types.h"
#include "chol_update.h"
#include "sparse_design.h"
#include "genlasso_graph_newton.h"   // GraphRows, forest_flow
#include "graph_flow.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace sparsenal {

// The rows. coord(j) = 0 means no row for coordinate j (unpenalized), and
// +Inf a coordinate excluded from the model.
struct FaceRows {
  int p = 0;
  VectorXd coord;
  const GraphRows* edges = nullptr;
  double edge = 0.0;
  const std::vector<int>* id = nullptr;   // name of coordinate j in the cache, j by default
  int n_edges() const { return edges ? (int)edges->a.size() : 0; }
  int name(int j) const { return id ? (*id)[j] : j; }
};

// Models of the quadratic. A column of the reduced problem is a sum of
// columns of A over a component.
// Design: DenseDesignMap or SparseAffineDesign.
template <class Design>
struct FaceDesign {
  static constexpr bool kColumns = true;
  using design = Design;
  typename std::conditional<std::is_same<Design, SparseAffineDesign>::value, const Design&, const Design>::type A;
  const VectorXd& b;
  const VectorXd* sw = nullptr;     // row scale and column means of a working design
  const VectorXd* mean = nullptr;   //   sw o (A - 1 mean')
  const MatrixXd* gram = nullptr;   // A'A, when the caller has it (sw null)
  VectorXd atb;
  FaceDesign(const Design& A_, const VectorXd& b_, const VectorXd* sw_ = nullptr,
             const VectorXd* mean_ = nullptr) : A(A_), b(b_), sw(sw_), mean(mean_) {
    atb = transpose(b);
  }
  int rows() const { return (int)A.rows(); }
  // Whether sums of columns are best left as products with the stored entries.
  bool by_entries() const {
    if constexpr (std::is_same<Design, SparseAffineDesign>::value)
      return A.center.isZero(0.0) && (double)A.raw->nonZeros() <= 0.25 * (double)A.raw->rows() * A.raw->cols();
    else return false;
  }
  // Whether FaceCache can form its products from A without storing columns.
  static constexpr bool kDense = !std::is_same<Design, SparseAffineDesign>::value;
  VectorXd transpose(const VectorXd& r) const {
    if (!sw) return A.transpose() * r;
    const VectorXd s = sw->cwiseProduct(r);
    return A.transpose() * s - *mean * s.sum();
  }
  VectorXd times(const VectorXd& x) const {
    VectorXd ax = A * x;
    if (sw) ax = sw->cwiseProduct((ax.array() - mean->dot(x)).matrix());
    return ax;
  }
  VectorXd residual(const VectorXd& x) const { return times(x) - b; }
  // Residual sum of squares at x, and the gradient A'(A x - b) on request.
  double score(const VectorXd& x, VectorXd& grad, bool with_grad = true) const {
    const VectorXd r = residual(x);
    if (with_grad) grad = transpose(r);
    return r.squaredNorm();
  }
  template <class Out> void add_raw(int j, Out&& out) const {
    if constexpr (std::is_same<Design, SparseAffineDesign>::value) A.add_col(j, out);
    else out += A.col(j);
  }
  template <class In, class Out> void weigh(const In& raw, double m, Out&& out) const {
    if (sw) out = sw->cwiseProduct((raw.array() - m).matrix()); else out = raw;
  }
};

template <class Design>
using FaceDesignOf = FaceDesign<typename std::decay<typename DesignView<Design>::type>::type>;

struct FaceGram {
  static constexpr bool kColumns = false, kDense = false;
  const MatrixXd& G;       // A'A
  const VectorXd& atb;
  double btb = 0.0;        // b'b, for score()
  const VectorXd* sw = nullptr;
  FaceGram(const MatrixXd& G_, const VectorXd& atb_, double btb_ = 0.0) : G(G_), atb(atb_), btb(btb_) {}
  int rows() const { return (int)G.rows(); }
  bool by_entries() const { return true; }       // no matrices with n rows
  double score(const VectorXd& x, VectorXd& grad, bool = true) const {
    grad = G * x - atb;
    return std::max(0.0, btb + x.dot(grad - atb));
  }
};

struct FaceComponents {
  std::vector<int> label;                 // component of coordinate j, -1 if pinned
  std::vector<int> start, item;           // members of component c: item[start[c] .. start[c+1]), ascending
  struct Span { const int *b, *e; const int* begin() const { return b; } const int* end() const { return e; }
                std::size_t size() const { return e - b; } int operator[](std::size_t i) const { return b[i]; } };
  int count() const { return (int)start.size() - 1; }
  Span member(int c) const { return {item.data() + start[c], item.data() + start[c + 1]}; }
  std::vector<int> root;                  // component including the pinned ones
  int zero_rows = 0;                      // nonzero rows held at zero

  // s(i): 0 held at zero, +1 or -1 free with that sign, 2 no such row.
  void build(const FaceRows& R, std::vector<signed char>& s);
};
#ifdef SPARSENAL_DEFINE_FACE
void FaceComponents::build(const FaceRows& R, std::vector<signed char>& s) {
  const int p = R.p, m = R.n_edges();
  label.assign(p, -1);
  start.assign(1, 0);
  item.clear();
  zero_rows = 0;
  if (!m) {
    for (int j = 0; j < p; ++j) {
      if (s[j] == 0) { ++zero_rows; continue; }
      label[j] = (int)item.size();
      item.push_back(j);
      start.push_back((int)item.size());
    }
    return;
  }
  root.resize(p);
  std::iota(root.begin(), root.end(), 0);
  auto find = [&](int u) { while (root[u] != u) { root[u] = root[root[u]]; u = root[u]; } return u; };
  for (int e = 0; e < m; ++e) if (s[p + e] == 0) {
    ++zero_rows;
    const int u = find(R.edges->a[e]), v = find(R.edges->b[e]);
    if (u != v) root[std::max(u, v)] = std::min(u, v);
  }
  std::vector<char> pinned(p, 0);
  for (int j = 0; j < p; ++j) root[j] = find(j);
  for (int j = 0; j < p; ++j) if (s[j] == 0) { ++zero_rows; pinned[root[j]] = 1; }
  std::vector<int> index(p, -1);
  for (int j = 0; j < p; ++j) {
    const int r = root[j];
    if (pinned[r]) continue;
    if (index[r] < 0) { index[r] = (int)start.size() - 1; start.push_back(0); }
    label[j] = index[r];
    ++start[index[r] + 1];
  }
  for (std::size_t c = 1; c < start.size(); ++c) start[c] += start[c - 1];
  item.resize(start.back());
  std::vector<int> at(start.begin(), start.end() - 1);
  for (int j = 0; j < p; ++j) if (label[j] >= 0) item[at[label[j]]++] = j;
  // A free difference inside one component is zero as well. Its dual is
  // then only bounded, so hold it.
  for (int e = 0; e < m; ++e) {
    const signed char t = s[p + e];
    if ((t == 1 || t == -1) && root[R.edges->a[e]] == root[R.edges->b[e]]) { s[p + e] = 0; ++zero_rows; }
  }
  for (int j = 0; j < p; ++j) if ((s[j] == 1 || s[j] == -1) && label[j] < 0) { s[j] = 0; ++zero_rows; }
}
#endif

// Component columns, their cross-products and the Cholesky factor, kept
// between calls. The columns are identified by their members. reset() when A
// changes, reweighted() when only the row scale and means change.
//
// On a graph, a step from one face to the next splits and merges components.
// The new columns and cross-products are sums and differences of the old ones
// and of a few new products (Exchange), and the factor belongs to a basis of
// the span of the component columns that changes by one column for each split
// or merge (change_basis).
//
// Memory: two matrices of component columns with n rows, unweighted (raw_) and
// working (work_). When they would take more than 128 MiB and more than the
// memory of a dense A, neither is kept, and the products are formed from A.
// SSNAL_FACE_COLUMNS=0 never keeps them.
class FaceCache {
 public:
  double min_ratio = 1e-10;   // of the factor's diagonal entries
  long built = 0, repaired = 0, sparse_grams = 0;
  VectorXd unit;              // duals of the last completion over their bounds, where the next flow starts

  void reset() { slot_.clear(); by_first_.clear(); use_.clear(); basis_.clear(); factor_.reset(); weights_old_ = false; unstored_ = false; row_start_.clear(); }
  void reweighted() { weights_old_ = true; factor_.reset(); }

  // Slots of the current components, with a factor of their cross-product.
  template <class Model>
  bool prepare(const Model& A, const FaceRows& R, const FaceComponents& C) {
    const int q = C.count();
    n_ = A.rows();
    entries_ = false;
    if constexpr (Model::kColumns) entries_ = R.edges && A.by_entries();
    if constexpr (Model::kDense) if (R.edges) {
      if (!unstored_ && !keeps_columns(A.rows(), q, R.p)) {
        unstored_ = true;
        raw_.resize(0, 0);
        work_.resize(0, 0);
        factor_.reset();
        basis_.clear();
      }
      entries_ = unstored_;
    }
    const std::vector<int> last = use_;
    use_.assign(q, -1);
    std::vector<int> fresh;
    std::vector<char> live(slot_.size(), 0);
    std::vector<int> names;
    for (int c = 0; c < q; ++c) {
      const auto mem = C.member(c);
      const int first = R.name(mem[0]);
      if (first >= (int)by_first_.size()) by_first_.resize(first + 1, -1);
      const int t = by_first_[first];
      if (t >= 0 && slot_[t].size() == mem.size()) {
        bool same = true;
        for (std::size_t i = 0; i < mem.size() && same; ++i) same = slot_[t][i] == R.name(mem[i]);
        if (same) { use_[c] = t; live[t] = 1; continue; }
      }
      fresh.push_back(c);
    }
    // Without weights to refresh, the new columns of a graph problem come from
    // those of the last face, and so does the factor.
    const bool graph = R.edges && !entries_ && !weights_old_;
    Exchange ex;
    if (graph) {
      plan(R, C, last, live, fresh, ex);
      if (!fresh.empty()) products(A, R, C, last, ex);
    }
    // Remove departed columns from the factor before their slots are reused.
    std::vector<int> drop;
    if (factor_.valid() && !graph) for (int t : factor_.sorted_set()) if (!live[t]) drop.push_back(t);
    const int changes = (int)(drop.size() + fresh.size()) + (factor_.valid() ? 0 : q);
    std::vector<char> held(slot_.size() + fresh.size(), 0);     // slots in the factor
    int joined = 0;
    if (factor_.valid() && !graph) {
      for (int t : factor_.sorted_set()) held[t] = live[t];
      for (int c = 0; c < q; ++c) if (use_[c] >= 0 && !held[use_[c]]) ++joined;
    }
    bool keep = factor_.valid() && changes + joined <= std::max(2, q / 4) &&
                factor_.repairs_since_factor() <= 2L * q + 16;
    // A new factorization costs about as much as removing 2 + q / 16 columns,
    // and adding a column 0.4 times as much as removing one (q = 20 to 1000).
    if (graph) keep = factor_.valid() && ex.removed + 0.4 * ex.added <= 2.0 + q / 16.0 &&
                      factor_.repairs_since_factor() <= 2L * q + 16 && change_basis(ex);
    if (keep) for (int t : drop) if (!factor_.drop(t)) { keep = false; break; }
    if (!keep) factor_.reset();
    // Without stored columns nothing is gained by keeping departed slots, and
    // little on a graph, where new columns come from those of the last face.
    // Otherwise keep about as many as are in use.
    std::vector<int> open;
    const bool purge = !Model::kColumns || R.edges || weights_old_ || uses_gram(A) || sparse_columns<Model>() || (int)slot_.size() > 2 * q + 32;
    for (int t = 0; t < (int)slot_.size(); ++t) if (!live[t] && (purge || slot_[t].empty())) {
      if (!slot_[t].empty() && by_first_[slot_[t][0]] == t) by_first_[slot_[t][0]] = -1;
      slot_[t].clear();
      open.push_back(t);
    }
    for (int c : fresh) {
      int t;
      if (!open.empty()) { t = open.back(); open.pop_back(); }
      else { t = (int)slot_.size(); slot_.emplace_back(); }
      names.clear();
      for (int j : C.member(c)) names.push_back(R.name(j));
      // An older slot can have the same first member.
      slot_[t] = names;
      if (t < (int)err_.size()) err_[t] = 0.0;
      by_first_[names[0]] = t;
      use_[c] = t;
    }
    const int top = (int)slot_.size();
    if (M_.rows() < top) {
      const int cap = std::max(top, std::min(std::max(top + top / 2, 16), R.p));
      M_.conservativeResize(cap, cap);
      if (Model::kColumns && !entries_) {
        raw_.conservativeResize(A.rows(), cap);
        work_.conservativeResize(A.rows(), cap);
      }
    }
    if (entries_) {
      if (weights_old_) { fresh.resize(q); std::iota(fresh.begin(), fresh.end(), 0); }
      if (!fresh.empty()) entry_products(A, C, fresh);
      weights_old_ = false;
    } else if (graph) {
      if (!fresh.empty()) enter(A, C, ex);
    } else if constexpr (Model::kColumns) {
      for (int c : fresh) {
        const int t = use_[c];
        auto col = raw_.col(t);
        col.setZero();
        for (int j : C.member(c)) A.add_raw(j, col);
      }
      if (weights_old_ && A.gram) {
        std::vector<int> all(q);
        std::iota(all.begin(), all.end(), 0);
        for (int c : all) weigh(A, C.member(c), use_[c]);
        pairwise(*A.gram, C, all);
        weights_old_ = false;
      } else if (weights_old_) {
        for (int c = 0; c < q; ++c) weigh(A, C.member(c), use_[c]);
        MatrixXd W(A.rows(), q);
        for (int c = 0; c < q; ++c) W.col(c) = work_.col(use_[c]);
        const MatrixXd K = design_gram(W);
        for (int c = 0; c < q; ++c) for (int d = 0; d < q; ++d) M_(use_[d], use_[c]) = K(d, c);
        weights_old_ = false;
      } else if (!fresh.empty() && A.gram) {
        for (int c : fresh) weigh(A, C.member(c), use_[c]);
        pairwise(*A.gram, C, fresh);
      } else if (!fresh.empty() && !R.edges && 2 * (int)fresh.size() > q && sparse_gram(A, C, q)) {
        for (int c : fresh) weigh(A, C.member(c), use_[c]);
      } else if (!fresh.empty()) {
        MatrixXd W(A.rows(), fresh.size());
        for (std::size_t i = 0; i < fresh.size(); ++i) {
          weigh(A, C.member(fresh[i]), use_[fresh[i]]);
          W.col(i) = work_.col(use_[fresh[i]]);
        }
        const MatrixXd K = work_.leftCols(top).transpose() * W;
        for (std::size_t i = 0; i < fresh.size(); ++i) {
          const int t = use_[fresh[i]];
          M_.col(t).head(top) = K.col(i);
          M_.row(t).head(top) = K.col(i).transpose();
        }
      }
    } else {
      pairwise(A.G, C, fresh);
    }
    if (keep && graph) keep = enter_basis(ex);
    else if (keep) {
      for (int t : use_) if (!held[t])
        if (!factor_.append_by(t, [&](int i) { return M_(i, t); }, M_(t, t))) { keep = false; break; }
    }
    std::vector<int> owner(top, -1);
    for (int c = 0; c < q; ++c) owner[use_[c]] = c;
    order_.clear();                       // components by slot
    for (int t = 0; t < top; ++t) if (owner[t] >= 0) order_.push_back(owner[t]);
    owner_.swap(owner);
    auto conditioned = [&]() {
      const VectorXd d = factor_.factor_diagonal();
      return d.minCoeff() > min_ratio * d.maxCoeff();
    };
    // Combinations of columns can be worse conditioned than the columns.
    if (keep && graph && q && !conditioned()) keep = false;
    if (keep) ++repaired;
    else if (q) {
      basis_.clear();
      std::vector<int> set(q);
      MatrixXd K(q, q);
      for (int c = 0; c < q; ++c) {
        set[c] = use_[order_[c]];
        for (int d = c; d < q; ++d) K(d, c) = M_(use_[order_[d]], set[c]);
      }
      if (R.edges && !entries_) for (int c = 0; c < q; ++c) { basis_.push_back({{set[c], 1.0}}); set[c] = c; }
      next_ = q;
      Eigen::LLT<Eigen::Ref<MatrixXd>> llt(K);
      if (llt.info() != Eigen::Success || !factor_.adopt_lower(K, set)) { factor_.reset(); return false; }
      ++built;
    }
    if (!q) return true;
    if (conditioned() && !(unstored_ && cancelled(q))) return true;
    factor_.reset();
    return false;
  }

  // The component columns are dependent up to rounding. The factor then
  // multiplies errors along the null space, and solve() needs refinement in
  // double precision.
  bool dependent() const { return use_.size() && factor_.smallest_pivot() < 1e-11; }

  VectorXd solve(const VectorXd& v) const {
    const int q = (int)use_.size();
    VectorXd s(q), out(q);
    if (!basis_.empty()) {
      for (int k = 0; k < q; ++k) { s(k) = 0.0; for (const auto& u : basis_[k]) s(k) += u.second * v(owner_[u.first]); }
      factor_.solve_in_place(s);
      out.setZero();
      for (int k = 0; k < q; ++k) for (const auto& u : basis_[k]) out(owner_[u.first]) += u.second * s(k);
      return out;
    }
    for (int c = 0; c < q; ++c) s(c) = v(order_[c]);
    s = factor_.solve_sorted(s);
    for (int c = 0; c < q; ++c) out(order_[c]) = s(c);
    return out;
  }
  VectorXd times(const VectorXd& a) const {   // N'A'A N a
    const int q = (int)use_.size();
    // Whole columns first, including slots not in use, then the rows in use.
    const int top = (int)slot_.size();
    VectorXd all = VectorXd::Zero(top), out(q);
    for (int c = 0; c < q; ++c) if (a(c) != 0.0) all.noalias() += a(c) * M_.col(use_[c]).head(top);
    for (int d = 0; d < q; ++d) out(d) = all(use_[d]);
    return out;
  }
  template <class Model> VectorXd fitted(const Model& A, const FaceComponents& C, const VectorXd& a) const {
    if (entries_) {
      VectorXd x(C.label.size());
      for (int j = 0; j < x.size(); ++j) x(j) = C.label[j] < 0 ? 0.0 : a(C.label[j]);
      return A.times(x);
    }
    VectorXd out = VectorXd::Zero(n_);
    for (int c = 0; c < a.size(); ++c) if (a(c) != 0.0) out.noalias() += a(c) * work_.col(use_[c]);
    return out;
  }
  // Products with the component sums N of the unscaled design X: X N a, and
  // N'X'r.
  template <class Model> VectorXd sums_times(const Model& A, const FaceComponents& C, const VectorXd& a) const {
    if (entries_) {
      VectorXd x(C.label.size());
      for (int j = 0; j < x.size(); ++j) x(j) = C.label[j] < 0 ? 0.0 : a(C.label[j]);
      return A.A * x;
    }
    if (use_.empty()) return VectorXd::Zero(n_);
    VectorXd all = VectorXd::Zero(slot_.size());
    for (std::size_t c = 0; c < use_.size(); ++c) all(use_[c]) = a(c);
    return raw_.leftCols(all.size()) * all;
  }
  template <class Model> VectorXd sums_dot(const Model& A, const FaceComponents& C, const VectorXd& r) const {
    VectorXd out = VectorXd::Zero(use_.size());
    if (use_.empty()) return out;
    if (entries_) {
      const VectorXd g = A.A.transpose() * r;
      for (int j = 0; j < g.size(); ++j) if (C.label[j] >= 0) out(C.label[j]) += g(j);
      return out;
    }
    const VectorXd all = raw_.leftCols(slot_.size()).transpose() * r;
    for (std::size_t c = 0; c < use_.size(); ++c) out(c) = all(use_[c]);
    return out;
  }
  // X N in single precision (empty when no columns are stored).
  Eigen::MatrixXf sums_single() const {
    Eigen::MatrixXf out;
    if (entries_ || use_.empty()) return out;
    out.resize(n_, use_.size());
    for (std::size_t c = 0; c < use_.size(); ++c) out.col(c) = raw_.col(use_[c]).cast<float>();
    return out;
  }
  template <class Model> VectorXd columns_dot(const Model& A, const FaceComponents& C, const VectorXd& r) const {
    if (entries_) {
      const VectorXd g = A.transpose(r);
      VectorXd out = VectorXd::Zero(use_.size());
      for (int j = 0; j < g.size(); ++j) if (C.label[j] >= 0) out(C.label[j]) += g(j);
      return out;
    }
    VectorXd out(use_.size());
    for (std::size_t c = 0; c < use_.size(); ++c) out(c) = work_.col(use_[c]).dot(r);
    return out;
  }

 private:
  template <class Model> static bool uses_gram(const Model& A) {
    if constexpr (Model::kColumns) return A.gram != nullptr; else return true;
  }
  template <class Model> static constexpr bool sparse_columns() {
    if constexpr (Model::kColumns) return std::is_same<typename Model::design, SparseAffineDesign>::value;
    else return false;
  }
  // Changes of the partition occur in groups of old and new components with the
  // same union: a component that splits, several that merge, coordinates that
  // move. In each group the columns of the new components sum to those of the
  // old ones, so the largest new one is a difference of known columns, and so
  // are its cross-products. Only the others (`direct`) need products with A.
  struct Exchange {
    struct Sum { int c; std::vector<int> from, less; };   // slots, positions in direct
    std::vector<int> direct;
    std::vector<Sum> sums;
    int top = 0;            // slots before the exchange
    // For the factor. A group is simple when its overlaps between old and new
    // components, as edges between them, form a tree. All but one of its new
    // columns then extend the span of the old ones to that of the overlaps
    // (`extend`, positions in direct), and equal coefficients on the overlaps
    // of each new component restrict it. In other groups the old columns
    // leave and the new ones enter.
    std::vector<int> extend, leave, enter;           // positions in direct, slots, components
    std::vector<std::vector<int>> part, whole;       // overlaps in an old slot, in a new component
    std::vector<int> whole_of, ext_whole;            // the component of whole[k]; whole of extend[i]
    int parts = 0, removed = 0, added = 0;
    MatrixXd raw, col, raw_sum, K, KK;
    std::vector<double> err;
  };
  void plan(const FaceRows& R, const FaceComponents& C, const std::vector<int>& last,
            const std::vector<char>& live, const std::vector<int>& fresh, Exchange& ex) {
    const int top = ex.top = (int)slot_.size();
    std::vector<int> at(R.p, -1), root(top), largest(top, -1), sum(top, -1), group(fresh.size(), -1);
    std::iota(root.begin(), root.end(), 0);
    std::vector<char> open(top, 0);                      // group with members from outside
    auto find = [&](int u) { while (root[u] != u) { root[u] = root[root[u]]; u = root[u]; } return u; };
    for (int t : last) if (!live[t]) for (int j : slot_[t]) if (j < R.p) at[j] = t;
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      int g = -1;
      bool known = true;
      for (int j : C.member(fresh[i])) {
        const int t = at[R.name(j)];
        if (t < 0) { known = false; continue; }
        const int u = find(t);
        if (g < 0) g = u; else if (g != u) { root[std::max(g, u)] = std::min(g, u); g = std::min(g, u); }
      }
      group[i] = g;
      if (g >= 0 && !known) open[g] = 1;
    }
    std::vector<int> balance(top, 0);
    for (int t : last) if (!live[t]) balance[find(t)] += (int)slot_[t].size();
    for (int t = 0; t < top; ++t) if (open[t]) open[find(t)] = 1;
    for (std::size_t i = 0; i < fresh.size(); ++i) if (group[i] >= 0) {
      const int g = group[i] = find(group[i]), c = fresh[i];
      balance[g] -= (int)C.member(c).size();
      if (largest[g] < 0 || C.member(c).size() > C.member(largest[g]).size()) largest[g] = c;
    }
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      const int g = group[i];
      if (g < 0 || open[g] || balance[g] != 0 || largest[g] != fresh[i]) continue;
      sum[g] = (int)ex.sums.size();
      ex.sums.push_back({fresh[i], {}, {}});
    }
    for (int t : last) if (!live[t] && sum[find(t)] >= 0) ex.sums[sum[find(t)]].from.push_back(t);
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      const int g = group[i];
      if (g >= 0 && sum[g] >= 0) {
        if (largest[g] == fresh[i]) continue;
        ex.sums[sum[g]].less.push_back((int)ex.direct.size());
      }
      ex.direct.push_back(fresh[i]);
    }
    std::vector<int> olds(top, 0), news(top, 0), cuts(top, 0), seen(top, -1);
    for (int t : last) if (!live[t]) ++olds[find(t)];
    for (std::size_t i = 0; i < fresh.size(); ++i) if (group[i] >= 0) {
      ++news[group[i]];
      for (int j : C.member(fresh[i])) { const int t = at[j]; if (t >= 0 && seen[t] != (int)i) { seen[t] = (int)i; ++cuts[group[i]]; } }
    }
    auto simple = [&](int g) { return !open[g] && balance[g] == 0 && cuts[g] == olds[g] + news[g] - 1; };
    ex.part.resize(top);
    for (int t : last) if (!live[t] && !simple(find(t))) ex.leave.push_back(t);
    ex.removed = (int)ex.leave.size();
    std::fill(seen.begin(), seen.end(), -1);
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      const int g = group[i], c = fresh[i];
      if (g < 0 || !simple(g)) { ex.enter.push_back(c); ++ex.added; continue; }
      ex.whole.emplace_back();
      ex.whole_of.push_back(c);
      for (int j : C.member(c)) if (seen[at[j]] != (int)i) {
        seen[at[j]] = (int)i;
        ex.whole.back().push_back(top + ex.parts);
        ex.part[at[j]].push_back(top + ex.parts++);
      }
      ex.removed += (int)ex.whole.back().size() - 1;
      if (largest[g] != c) {
        ++ex.added;
        ex.extend.push_back((int)(std::find(ex.direct.begin(), ex.direct.end(), c) - ex.direct.begin()));
        ex.ext_whole.push_back((int)ex.whole.size() - 1);
      }
    }
  }
  // Cross-products K of the direct columns with the columns in all slots, and
  // KK among themselves. A difference keeps the rounding error of the longer
  // columns it comes from. err_ follows this error relative to the squared
  // length of each column, and a new column for which it is no longer small is
  // formed directly.
  template <class Model> void products(const Model& A, const FaceRows& R, const FaceComponents& C,
                                       const std::vector<int>& last, Exchange& ex) {
    const int top = ex.top, room = (int)(ex.direct.size() + ex.sums.size());
    constexpr double eps = std::numeric_limits<double>::epsilon();
    if constexpr (Model::kColumns) { ex.raw.resize(A.rows(), room); ex.col.resize(A.rows(), room); }
    ex.K.resize(top, room);
    ex.KK.resize(room, room);
    err_.resize(top, 0.0);
    direct_products(A, R, C, last, ex, 0);
    const int formed = (int)ex.direct.size();
    ex.err.resize(ex.sums.size());
    std::vector<typename Exchange::Sum> kept;
    for (auto& u : ex.sums) {
      double e = 0.0, size = 0.0, v = 0.0;
      for (int t : u.from) {
        e += err_[t] * M_(t, t); size += M_(t, t);
        for (int l : u.from) v += M_(l, t);
        for (int i : u.less) v -= 2.0 * ex.K(t, i);
      }
      for (int i : u.less) { size += ex.KK(i, i); for (int l : u.less) v += ex.KK(l, i); }
      e += eps * size;
      if (e <= 1e-14 * v) { ex.err[kept.size()] = e / v; kept.push_back(std::move(u)); }
      else ex.direct.push_back(u.c);
    }
    ex.sums.swap(kept);
    direct_products(A, R, C, last, ex, formed);
    if constexpr (Model::kColumns) {
      ex.raw_sum.setZero(A.rows(), ex.sums.size());
      for (std::size_t k = 0; k < ex.sums.size(); ++k) {
        for (int t : ex.sums[k].from) ex.raw_sum.col(k) += raw_.col(t);
        for (int i : ex.sums[k].less) ex.raw_sum.col(k) -= ex.raw.col(i);
      }
    }
  }
  // The same for the direct columns from position `at` on.
  template <class Model> void direct_products(const Model& A, const FaceRows& R, const FaceComponents& C,
                                              const std::vector<int>& last, Exchange& ex, int at) {
    const int nd = (int)ex.direct.size(), top = ex.top, k = nd - at;
    if (!k) return;
    const MatrixXd* G = nullptr;
    if constexpr (Model::kColumns) {
      G = A.gram;
      ex.raw.middleCols(at, k).setZero();
      for (int i = at; i < nd; ++i) {
        for (int j : C.member(ex.direct[i])) A.add_raw(j, ex.raw.col(i));
        weigh(A, C.member(ex.direct[i]), ex.raw.col(i), ex.col.col(i));
      }
      if (!G) {
        ex.K.middleCols(at, k).noalias() = work_.leftCols(top).transpose() * ex.col.middleCols(at, k);
        ex.KK.block(0, at, nd, k).noalias() = ex.col.leftCols(nd).transpose() * ex.col.middleCols(at, k);
      }
    } else G = &A.G;
    if (G) {
      ex.K.middleCols(at, k).setZero();
      ex.KK.block(0, at, nd, k).setZero();
      std::vector<int> slot(R.p, -1), pos(C.count(), -1);
      for (int t : last) for (int j : slot_[t]) slot[j] = t;
      for (int i = 0; i < nd; ++i) pos[ex.direct[i]] = i;
      VectorXd g(R.p);
      for (int i = at; i < nd; ++i) {
        g.setZero();
        for (int j : C.member(ex.direct[i])) g += G->col(j);
        for (int j = 0; j < R.p; ++j) {
          if (slot[j] >= 0) ex.K(slot[j], i) += g(j);
          if (C.label[j] >= 0 && pos[C.label[j]] >= 0) ex.KK(pos[C.label[j]], i) += g(j);
        }
      }
    }
    ex.KK.block(at, 0, k, at) = ex.KK.block(0, at, at, k).transpose();
  }
  // The columns behind the factor are combinations of component columns
  // (basis_, slot and coefficient), so that a component that splits costs one
  // new column and two that merge one removal. This part precedes the reuse of
  // slots. Terms t < top are slots, t >= top overlaps, t < 0 direct columns.
  bool change_basis(const Exchange& ex) {
    using Term = std::pair<int, double>;
    for (int i : ex.extend) {
      VectorXd m = VectorXd::Zero(basis_.size());
      for (std::size_t k = 0; k < basis_.size(); ++k) for (const Term& u : basis_[k])
        m(k) += u.second * (u.first >= 0 ? ex.K(u.first, i) : ex.KK(-1 - u.first, i));
      if (!factor_.append_column(next_++, m, ex.KK(i, i))) return false;
      basis_.push_back({{-1 - i, 1.0}});
    }
    std::vector<int> ext(ex.direct.size(), -1);
    for (std::size_t i = 0; i < ex.extend.size(); ++i) ext[ex.extend[i]] = ex.ext_whole[i];
    std::vector<Term> v;
    if (ex.parts) for (auto& b : basis_) {
      v.clear();
      for (const Term& u : b) {
        const std::vector<int>* to = u.first < 0 ? &ex.whole[ext[-1 - u.first]] : ex.part[u.first].empty() ? nullptr : &ex.part[u.first];
        if (to) for (int t : *to) v.emplace_back(t, u.second); else v.push_back(u);
      }
      // An overlap can come from its old and its new component.
      std::sort(v.begin(), v.end());
      b.clear();
      for (const Term& u : v) if (b.size() && b.back().first == u.first) b.back().second += u.second; else b.push_back(u);
    }
    // Restrict to combinations with sum_t test(t) u_t = 0: the first column
    // that violates it corrects the later ones and leaves.
    VectorXd test = VectorXd::Zero(ex.top + ex.parts), work = VectorXd::Zero(ex.top + ex.parts);
    auto restrict_to = [&]() {
      int pivot = -1;
      double at = 0.0;
      for (int k = 0; k < (int)basis_.size(); ++k) {
        double e = 0.0;
        for (const Term& u : basis_[k]) e += u.second * test(u.first);
        if (std::abs(e) < 1e-9) continue;
        if (pivot < 0) { pivot = k; at = e; for (const Term& u : basis_[k]) work(u.first) = u.second; continue; }
        const double a = -e / at;
        factor_.combine(k, pivot, a);
        v.clear();
        for (const Term& u : basis_[k]) {
          const double c = u.second + a * work(u.first);
          if (std::abs(c) > 1e-9) v.emplace_back(u.first, c);
          work(u.first) = 0.0;
        }
        for (const Term& u : basis_[pivot]) {
          if (work(u.first) != 0.0) v.emplace_back(u.first, a * u.second);
          work(u.first) = u.second;
        }
        basis_[k] = v;
      }
      if (pivot < 0) return false;
      for (const Term& u : basis_[pivot]) work(u.first) = 0.0;
      basis_.erase(basis_.begin() + pivot);
      return factor_.drop(factor_.order()[pivot]);
    };
    for (const auto& w : ex.whole) for (std::size_t i = 1; i < w.size(); ++i) {
      test(w[0]) = -1.0; test(w[i]) = 1.0;
      const bool ok = restrict_to();
      test(w[0]) = test(w[i]) = 0.0;
      if (!ok) return false;
    }
    for (int t : ex.leave) {
      test(t) = 1.0;
      const bool ok = restrict_to();
      test(t) = 0.0;
      if (!ok) return false;
    }
    return true;
  }
  // Name the new slots, and add the columns of ex.enter.
  bool enter_basis(const Exchange& ex) {
    if (ex.parts) {
      std::vector<int> name(ex.parts, -1);
      for (std::size_t k = 0; k < ex.whole.size(); ++k) name[ex.whole[k][0] - ex.top] = use_[ex.whole_of[k]];
      for (auto& b : basis_) {
        std::size_t n = 0;
        for (const auto& u : b) {
          const int t = u.first < ex.top ? u.first : name[u.first - ex.top];
          if (t >= 0) b[n++] = {t, u.second};
        }
        b.resize(n);
      }
    }
    for (int c : ex.enter) {
      const int t = use_[c];
      VectorXd m = VectorXd::Zero(basis_.size());
      for (std::size_t k = 0; k < basis_.size(); ++k) for (const auto& u : basis_[k]) m(k) += u.second * M_(u.first, t);
      if (!factor_.append_column(next_++, m, M_(t, t))) return false;
      basis_.push_back({{t, 1.0}});
    }
    return factor_.size() == (int)use_.size();
  }
  // Write the new columns to their slots.
  template <class Model> void enter(const Model& A, const FaceComponents& C, const Exchange& ex) {
    const int nd = (int)ex.direct.size(), ns = (int)ex.sums.size(), top = ex.top;
    // Products of the sums with all old slots, with the direct columns and among themselves.
    MatrixXd S = MatrixXd::Zero(top, ns), SK = MatrixXd::Zero(nd, ns), SS(ns, ns);
    for (int k = 0; k < ns; ++k) {
      for (int t : ex.sums[k].from) { S.col(k) += M_.col(t).head(top); SK.col(k) += ex.K.row(t).transpose(); }
      for (int i : ex.sums[k].less) { S.col(k) -= ex.K.col(i); SK.col(k) -= ex.KK.col(i); }
    }
    for (int k = 0; k < ns; ++k) for (int l = 0; l < ns; ++l) {
      double v = 0.0;
      for (int t : ex.sums[l].from) v += S(t, k);
      for (int i : ex.sums[l].less) v -= SK(i, k);
      SS(l, k) = v;
    }
    auto put = [&](int c, const auto& old) {
      M_.col(use_[c]).head(top) = old;
      M_.row(use_[c]).head(top) = old.transpose();
    };
    for (int i = 0; i < nd; ++i) put(ex.direct[i], ex.K.col(i));
    for (int k = 0; k < ns; ++k) put(ex.sums[k].c, S.col(k));
    for (int i = 0; i < nd; ++i) {
      for (int l = 0; l < nd; ++l) M_(use_[ex.direct[l]], use_[ex.direct[i]]) = ex.KK(l, i);
      for (int k = 0; k < ns; ++k)
        M_(use_[ex.direct[i]], use_[ex.sums[k].c]) = M_(use_[ex.sums[k].c], use_[ex.direct[i]]) = SK(i, k);
    }
    for (int k = 0; k < ns; ++k) for (int l = 0; l < ns; ++l)
      M_(use_[ex.sums[l].c], use_[ex.sums[k].c]) = 0.5 * (SS(l, k) + SS(k, l));
    err_.resize(slot_.size(), 0.0);
    for (int i = 0; i < nd; ++i) err_[use_[ex.direct[i]]] = std::numeric_limits<double>::epsilon();
    for (int k = 0; k < ns; ++k) err_[use_[ex.sums[k].c]] = ex.err[k];
    if constexpr (Model::kColumns) {
      for (int i = 0; i < nd; ++i) { raw_.col(use_[ex.direct[i]]) = ex.raw.col(i); work_.col(use_[ex.direct[i]]) = ex.col.col(i); }
      for (int k = 0; k < ns; ++k) {
        raw_.col(use_[ex.sums[k].c]) = ex.raw_sum.col(k);
        weigh(A, C.member(ex.sums[k].c), use_[ex.sums[k].c]);
      }
    }
  }
  static bool keeps_columns(double n, double q, double p) {
    const char* e = std::getenv("SSNAL_FACE_COLUMNS");
    return !(e && e[0] == '0') && 2.0 * std::min(1.5 * q, p) * n <= std::max(16.0 * 1024 * 1024, n * p);
  }
  // Without stored columns the means are subtracted within the products. A
  // column (beyond the span of the others) that is constant up to rounding is
  // then lost, and the face is left to the ordinary solver.
  bool cancelled(int q) const {
    const VectorXd d = factor_.factor_diagonal();
    const std::vector<int>& at = factor_.order();
    for (int k = 0; k < q; ++k) if (d(k) * d(k) < 1e-12 * length_(at[k])) return true;
    return false;
  }
  // Cross-products of the columns `cols` with all component columns, from a
  // dense A.
  template <class Model> void dense_products(const Model& A, const FaceComponents& C, const std::vector<int>& cols) {
    const int n = A.rows(), p = (int)A.A.cols(), q = C.count();
    const double total = A.sw ? A.sw->squaredNorm() : 0.0;
    VectorXd m = VectorXd::Zero(q);
    if (A.sw) for (int c = 0; c < q; ++c) for (int j : C.member(c)) m(c) += (*A.mean)(j);
    if (A.gram) pairwise(*A.gram, C, cols);
    else if (2.0 * (double)cols.size() * p > (double)q * q) {   // all of them, by blocks of rows, cost less
      const int size = 1024;
      MatrixXd K = MatrixXd::Zero(q, q), W;
      for (int from = 0; from < n; from += size) {
        const int len = std::min(size, n - from);
        W.resize(len, q);
        for (int c = 0; c < q; ++c) {
          W.col(c).setConstant(-m(c));
          for (int j : C.member(c)) W.col(c) += A.A.col(j).segment(from, len);
          if (A.sw) W.col(c).array() *= A.sw->segment(from, len).array();
        }
        add_gram(K, W.transpose());
      }
      K.triangularView<Eigen::StrictlyUpper>() = K.transpose();
      for (int c = 0; c < q; ++c) for (int d = 0; d < q; ++d) M_(use_[d], use_[c]) = K(d, c);
    } else {
      MatrixXd Y, P;
      for (std::size_t from = 0; from < cols.size(); from += 64) {
        const int k = (int)std::min<std::size_t>(64, cols.size() - from);
        Y.resize(n, k);
        for (int i = 0; i < k; ++i) {
          const int c = cols[from + i];
          Y.col(i).setConstant(-m(c));
          for (int j : C.member(c)) Y.col(i) += A.A.col(j);
          if (A.sw) Y.col(i).array() *= A.sw->array().square();
        }
        P.noalias() = A.A.transpose() * Y;
        for (int i = 0; i < k; ++i) {
          const int t = use_[cols[from + i]];
          const double sum = Y.col(i).sum();
          for (int d = 0; d < q; ++d) {
            double v = -m(d) * sum;
            for (int j : C.member(d)) v += P(j, i);
            M_(use_[d], t) = M_(t, use_[d]) = v;
          }
        }
      }
    }
    length_.resize(slot_.size());
    for (int c = 0; c < q; ++c) length_(use_[c]) = M_(use_[c], use_[c]) + total * m(c) * m(c);
  }
  void pairwise(const MatrixXd& G, const FaceComponents& C, const std::vector<int>& fresh) {
    for (int c : fresh) for (int d = 0; d < C.count(); ++d) {
      double g = 0.0;
      for (int j : C.member(c)) for (int i : C.member(d)) g += G(i, j);
      M_(use_[c], use_[d]) = M_(use_[d], use_[c]) = g;
    }
  }
  // Cross-products of the coordinates in use from the stored entries of a
  // sparse design.
  template <class Model> bool sparse_gram(const Model& A, const FaceComponents& C, int q) {
    if constexpr (std::is_same<typename Model::design, SparseAffineDesign>::value) {
      const MatrixXd K = A.A.subset(std::vector<int>(C.item.begin(), C.item.end())).gram();
      for (int c = 0; c < q; ++c) for (int d = 0; d < q; ++d) M_(use_[d], use_[c]) = K(d, c);
      ++sparse_grams;
      return true;
    } else return false;
  }
  // Cross-products of the columns `cols` with all component columns from the
  // stored entries, row by row. With B the sums of the scaled columns, m the
  // sums of their means and w the row scale, the working columns are
  // w o (B - 1 m'), so their products are B'W2 B - s m' - m s' + (sum w^2) m m'
  // with W2 = diag(w^2) and s = B'w^2.
  template <class Model> void entry_products(const Model& A, const FaceComponents& C, const std::vector<int>& cols) {
    if constexpr (Model::kDense) dense_products(A, C, cols);
    if constexpr (Model::kColumns) if constexpr (std::is_same<typename Model::design, SparseAffineDesign>::value) {
      const auto& S = A.A;
      const int n = S.rows(), p = S.cols(), q = C.count();
      using Entry = typename SparseAffineDesign::Sparse::InnerIterator;
      if ((int)row_start_.size() != n + 1) {        // the design by rows
        row_start_.assign(n + 1, 0);
        for (int j = 0; j < p; ++j) for (Entry it(*S.raw, S.columns[j]); it; ++it) ++row_start_[it.row() + 1];
        for (int i = 0; i < n; ++i) row_start_[i + 1] += row_start_[i];
        row_col_.resize(row_start_[n]);
        row_val_.resize(row_start_[n]);
        std::vector<int> at(row_start_.begin(), row_start_.end() - 1);
        for (int j = 0; j < p; ++j) for (Entry it(*S.raw, S.columns[j]); it; ++it) {
          const int k = at[it.row()]++;
          row_col_[k] = j;
          row_val_[k] = S.row_scale(it.row()) * it.value() * S.invscale(j);
        }
      }
      std::vector<int> pos(q, -1), hit;
      for (std::size_t k = 0; k < cols.size(); ++k) pos[cols[k]] = (int)k;
      const bool all = (int)cols.size() == q;       // cols is then 0, ..., q - 1
      MatrixXd K = MatrixXd::Zero(q, cols.size());
      VectorXd sum = VectorXd::Zero(q), s = VectorXd::Zero(q), m = VectorXd::Zero(q);
      std::vector<char> seen(q, 0);
      for (int i = 0; i < n; ++i) {
        hit.clear();
        for (int k = row_start_[i]; k < row_start_[i + 1]; ++k) {
          const int c = C.label[row_col_[k]];
          if (c < 0) continue;
          if (!seen[c]) { seen[c] = 1; hit.push_back(c); }
          sum(c) += row_val_[k];
        }
        const double w2 = A.sw ? (*A.sw)(i) * (*A.sw)(i) : 1.0;
        for (std::size_t u = 0; u < hit.size(); ++u) {
          const int c = hit[u];
          const double v = w2 * sum(c);
          if (A.sw) s(c) += v;
          if (all) for (std::size_t k = 0; k <= u; ++k) K(std::max(c, hit[k]), std::min(c, hit[k])) += v * sum(hit[k]);
          else if (pos[c] >= 0) for (int d : hit) K(d, pos[c]) += v * sum(d);
        }
        for (int c : hit) { seen[c] = 0; sum(c) = 0.0; }
      }
      if (all) K.triangularView<Eigen::StrictlyUpper>() = K.transpose();
      if (A.sw) {
        for (int c = 0; c < q; ++c) for (int j : C.member(c)) m(c) += (*A.mean)(j);
        const double total = A.sw->squaredNorm();
        for (std::size_t k = 0; k < cols.size(); ++k) {
          const int c = cols[k];
          K.col(k) += (total * m(c) - s(c)) * m - m(c) * s;
        }
      }
      for (std::size_t k = 0; k < cols.size(); ++k) for (int d = 0; d < q; ++d)
        M_(use_[d], use_[cols[k]]) = M_(use_[cols[k]], use_[d]) = K(d, k);
    }
  }
  template <class Model, class In, class Out>
  static void weigh(const Model& A, const FaceComponents::Span& mem, const In& raw, Out&& out) {
    double m = 0.0;
    if (A.mean) for (int j : mem) m += (*A.mean)(j);
    A.weigh(raw, m, out);
  }
  template <class Model> void weigh(const Model& A, const FaceComponents::Span& mem, int t) {
    weigh(A, mem, raw_.col(t), work_.col(t));
  }
  std::vector<std::vector<int>> slot_;    // members by name
  std::vector<int> by_first_, use_, order_;
  MatrixXd raw_, work_, M_;
  int n_ = 0;
  bool entries_ = false;                  // no columns stored, see entry_products
  bool unstored_ = false;                 //   for a dense A, see dense_products
  VectorXd length_;                       // squared lengths before centering, by slot
  std::vector<int> row_start_, row_col_;
  std::vector<double> row_val_;
  std::vector<double> err_;               // relative rounding error in each slot, see products()
  std::vector<int> owner_;                // component in each slot
  // With a graph and stored cross-products: the columns behind the factor, in
  // its order, see change_basis(). next_ is an unused name for one.
  std::vector<std::vector<std::pair<int, double>>> basis_;
  int next_ = 0;
  CholFactor factor_;
  bool weights_old_ = false;
};

struct FaceOptions {
  int max_systems = 100;
  int max_components = std::numeric_limits<int>::max();
  double zero = 0.0;           // |c_i'x0| <= zero |c_i| starts the row at zero
  int refine = 6;              // steps of iterative refinement for each system
  const VectorXd* grad0 = nullptr;   // A'(A x0 - b), when known (lasso with a Gram matrix)
};

struct FaceResult {
  VectorXd x, z, grad;         // z in the order coordinates, differences (empty with start)
  VectorXd resid;              // A x - b behind grad, with stored columns only
  VectorXd start;              // not empty: x has nearly dependent columns, and this
                               // nearby point with independent ones is the next start
  FaceComponents components;   // the face of x: components, signs of the rows, and
  std::vector<signed char> signs;   // the gradient of the penalty on it
  VectorXd slope;
  int systems = 0, searches = 0, singles = 0;
  bool stalled = false;        // no further decrease in x (a lower point than the start)
};

template <class Model>
bool face_solve(const Model& A, const FaceRows& R, FaceCache& cache, const VectorXd& x0,
                const FaceOptions& opt, FaceResult& out) {
  const int p = R.p, m = R.n_edges(), nr = p + m;
  if (!x0.allFinite() || x0.size() != p) return false;
  const GraphRows* E = R.edges;
  auto weight = [&](int i) { return i < p ? R.coord(i) : R.edge; };
  auto contrast = [&](int i, const VectorXd& v) {
    return i < p ? v(i) : E->c[i - p] * (v(E->a[i - p]) - v(E->b[i - p]));
  };
  VectorXd x = x0;
  std::vector<signed char> s(nr);
  for (int j = 0; j < p; ++j) {
    const double w = R.coord(j);
    if (w == 0.0) { s[j] = 2; continue; }
    if (std::isinf(w)) { if (x(j) != 0.0) return false; s[j] = 0; continue; }
    s[j] = std::abs(x(j)) <= opt.zero ? 0 : (x(j) > 0.0 ? 1 : -1);
  }
  for (int e = 0; e < m; ++e) {
    if (E->a[e] < 0 || R.edge == 0.0) { s[p + e] = 2; continue; }
    const double u = contrast(p + e, x);
    s[p + e] = std::abs(u) <= opt.zero * std::abs(E->c[e]) ? 0 : (u > 0.0 ? 1 : -1);
  }
  FaceComponents C;
  auto settle = [&]() {            // components of the current face, x constant on each
    C.build(R, s);
    if (!m && opt.zero == 0.0) { for (int j = 0; j < p; ++j) if (C.label[j] < 0) x(j) = 0.0; return; }
    std::vector<double> sum(C.count(), 0.0);
    for (int j = 0; j < p; ++j) if (C.label[j] >= 0) sum[C.label[j]] += x(j);
    for (int j = 0; j < p; ++j)
      x(j) = C.label[j] < 0 ? 0.0 : sum[C.label[j]] / (double)C.member(C.label[j]).size();
  };
  settle();

  // The largest violation found last, for a step along its own direction.
  std::vector<std::pair<int, int>> single;     // row, sign
  std::vector<char> side;                      // of a minimum cut (empty: one row of a forest)
  bool ground = false;
  std::vector<signed char> before;
  bool pending = false, alone = false;
  bool minimal = false;                        // x minimizes F on the face `before`
  std::vector<char> held;                      // coordinates that wait: nearly dependent on a face

  VectorXd f(p), z, xj;
  FaceComponents C2;
  std::vector<signed char> jump;
  std::vector<std::pair<double, int>> bp;
  const bool gram_lasso = !Model::kColumns && !m;
  VectorXd hx, hf, hj;                         // A'(b - A v) at x, at the end point, at xj
  if (gram_lasso && opt.grad0 && opt.grad0->size() == p) hx = -*opt.grad0;
  for (;;) {
    const int q = C.count();
    if (++out.systems > opt.max_systems) return false;
    if (q > opt.max_components || !cache.prepare(A, R, C)) {
      // The columns are dependent, or nearly so. From the last face, one
      // violated coordinate enters while the others adjust, until F stops
      // decreasing or a coordinate reaches zero and leaves.
      if constexpr (Model::kColumns) return false;
      else {
        if (!gram_lasso || !pending) return false;
        pending = alone = false;
        s = before;
        settle();
        const int in = single[0].first, k = C.count();
        if (k > opt.max_components || !cache.prepare(A, R, C)) return false;
        VectorXd col(k), dir = VectorXd::Zero(p);
        for (int c = 0; c < k; ++c) col(c) = A.G(C.member(c)[0], in);
        const VectorXd u = k ? cache.solve(col) : col;
        if (!u.allFinite()) return false;
        dir(in) = single[0].second;
        for (int c = 0; c < k; ++c) dir(C.member(c)[0]) = -single[0].second * u(c);
        VectorXd Gd = VectorXd::Zero(p);
        for (int j = 0; j < p; ++j) if (dir(j) != 0.0) Gd.noalias() += dir(j) * A.G.col(j);
        double slope = x.dot(Gd) - dir.dot(A.atb) + R.coord(in);
        const double curve = dir.dot(Gd);
        bp.clear();
        for (int j = 0; j < p; ++j) if (j != in && dir(j) != 0.0 && s[j] != 2) {
          slope += R.coord(j) * (x(j) != 0.0 ? (x(j) > 0.0 ? dir(j) : -dir(j)) : std::abs(dir(j)));
          const double t = x(j) != 0.0 ? -x(j) / dir(j) : 0.0;
          if (t > 0.0) bp.emplace_back(t, j);
        }
        if (!(slope < 0.0)) {
          if (minimal) return false;
          continue;                            // minimize on the last face first
        }
        std::sort(bp.begin(), bp.end());
        double t = 0.0; int leaves = -1;
        for (const auto& b : bp) {
          if (curve > 0.0 && -slope / curve < b.first - t) break;
          slope += curve * (b.first - t); t = b.first; leaves = b.second;
          const double w = 2.0 * R.coord(leaves) * std::abs(dir(leaves));
          if (slope + w >= 0.0) { slope = 0.0; break; }
          slope += w; leaves = -1;
        }
        if (leaves < 0) { if (!(curve > 0.0)) return false; t -= slope / curve; }
        if (!(t > 0.0) || !std::isfinite(t)) return false;
        const VectorXd from = x;
        x += t * dir;
        // Several coordinates entered together, and the dependence can be among
        // the others. This one stays when its column is independent of the face.
        const bool apart = curve > 1e4 * cache.min_ratio * cache.min_ratio * A.G.diagonal().maxCoeff();
        if (leaves >= 0) x(leaves) = 0.0;
        else if (!apart) {
          // All of these columns stay, and their cross-product has no accurate
          // factor. The point is the solution when it satisfies the conditions.
          VectorXd grad = -A.atb;
          for (int j = 0; j < p; ++j) if (x(j) != 0.0) grad.noalias() += x(j) * A.G.col(j);
          bool solved = true;
          for (int j = 0; j < p && solved; ++j) {
            const double w = R.coord(j), g = x(j) != 0.0 ? std::abs(grad(j) + (x(j) > 0.0 ? w : -w)) : std::abs(grad(j)) - w;
            solved = g <= 1e-9 * (w + std::abs(A.atb(j)));
          }
          if (solved) { out.x = x; out.grad = std::move(grad); out.start = from; return true; }
          if (held.empty()) held.assign(p, 0);
          if (held[in]) return false;
          held[in] = 1;                        // the others first
          x = from;
          hx.resize(0);
          continue;
        }
        for (int j = 0; j < p; ++j) if (dir(j) != 0.0 && s[j] != 2) s[j] = x(j) > 0.0 ? 1 : (x(j) < 0.0 ? -1 : 0);
        hx.resize(0);
        settle();
        continue;
      }
    }
    f.setZero();
    for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1) {
      const double t = s[i] * weight(i);
      if (i < p) f(i) += t;
      else { f(E->a[i - p]) += E->c[i - p] * t; f(E->b[i - p]) -= E->c[i - p] * t; }
    }
    VectorXd rhs = VectorXd::Zero(q), lin = VectorXd::Zero(q), a0(q), a(q);
    for (int j = 0; j < p; ++j) if (C.label[j] >= 0) { rhs(C.label[j]) += A.atb(j) - f(j); lin(C.label[j]) += f(j); }
    for (int c = 0; c < q; ++c) a0(c) = x(C.member(c)[0]);

    VectorXd d, full;              // step in x and its end point
    bool newton = !alone;
    VectorXd delta;
    if (newton) {
      a = q ? cache.solve(rhs) : rhs;
      if (!a.allFinite()) return false;
      // Refine against the columns (or the cross-product) until the residual
      // no longer halves.
      double last = std::numeric_limits<double>::infinity();
      for (int it = 0; it < opt.refine && q; ++it) {
        VectorXd res;
        if constexpr (Model::kColumns) res = cache.columns_dot(A, C, A.b - cache.fitted(A, C, a)) - lin;
        else res = rhs - cache.times(a);
        const double rn = res.norm();
        if (!(rn < 0.5 * last)) break;
        last = rn;
        a += cache.solve(res);
        if (rn <= 1e-14 * (rhs.norm() + lin.norm())) break;
      }
      if (!a.allFinite()) return false;
      delta = a - a0;
      full.resize(p);
      for (int j = 0; j < p; ++j) full(j) = C.label[j] < 0 ? 0.0 : a(C.label[j]);
      bool agree = true;
      for (int i = 0; i < nr && agree; ++i) if (s[i] == 1 || s[i] == -1) agree = contrast(i, full) * s[i] >= 0.0;
      if (agree) {
        x = full;
        pending = false;
        // --- dual completion on the zero rows ---
        VectorXd grad;
        if constexpr (Model::kColumns) { out.resid = cache.fitted(A, C, a) - A.b; grad = A.transpose(out.resid); }
        else {
          grad = -A.atb;
          for (int j = 0; j < p; ++j) if (x(j) != 0.0) grad.noalias() += x(j) * A.G.col(j);
        }
        if (gram_lasso) hx = -grad;
        const VectorXd h = -grad - f;
        if (!h.allFinite()) return false;
        z = VectorXd::Zero(nr);
        for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1) z(i) = s[i] * weight(i);
        const double slack = 1e-11;
        std::vector<std::pair<double, int>> worst;    // excess over the bound, row
        std::vector<int> zero;
        side.clear();
        VectorXd flow;
        bool forest = true;
        if (m) {
          zero.reserve(C.zero_rows);
          for (int i = 0; i < nr; ++i) if (s[i] == 0) zero.push_back(i);
          forest = (int)zero.size() == p - q;
        }
        if (!m) {
          double top = 0.0; int waits = -1;
          for (int j = 0; j < p; ++j) if (s[j] == 0) {
            z(j) = h(j);
            const double ex = std::abs(h(j)) - R.coord(j);
            if (!(ex > slack * (R.coord(j) + std::abs(h(j))))) continue;
            if (held.empty() || !held[j]) worst.emplace_back(ex, j);
            else if (ex > top) { top = ex; waits = j; }
          }
          if (worst.empty() && waits >= 0) worst.emplace_back(top, waits);
        } else if (forest) {
          if (!forest_flow(*E, zero, h, flow)) return false;
          std::vector<double> top(p, 0.0);
          std::vector<int> at(p, -1);
          for (std::size_t k = 0; k < zero.size(); ++k) {
            const int i = zero[k];
            z(i) = flow(k);
            const double w = weight(i), ex = std::abs(flow(k)) - w;
            if (!(ex > slack * (w + std::abs(flow(k))))) continue;
            const int r = C.root[i < p ? i : E->a[i - p]];
            if (ex > top[r]) { top[r] = ex; at[r] = i; }     // one per component
          }
          for (int r = 0; r < p; ++r) if (at[r] >= 0) worst.emplace_back(top[r], at[r]);
        } else {
          // Dependent rows: look for any dual within the bounds. A zero
          // coordinate is an edge to an extra vertex, the ground.
          std::vector<int> from, to;
          std::vector<double> cap;
          for (int i : zero) {
            if (i < p) { from.push_back(i); to.push_back(p); cap.push_back(R.coord(i)); }
            else { from.push_back(E->a[i - p]); to.push_back(E->b[i - p]); cap.push_back(R.edge * E->c[i - p]); }
            if (!std::isfinite(cap.back())) return false;
          }
          VectorXd demand(p + 1), unit(zero.size());
          demand.head(p) = h;
          demand(p) = -h.sum();
          const bool warm = cache.unit.size() == nr;
          if (warm) for (std::size_t k = 0; k < zero.size(); ++k) unit(k) = cache.unit(zero[k]);
          const VectorXd first = unit;
          const bool feasible = graph_flow_duals(p + 1, from, to, cap, demand, 1.0, unit, &side, 1e-10,
                                                 warm ? &first : nullptr);
          cache.unit.resize(nr);
          for (int i = 0; i < nr; ++i) cache.unit(i) = s[i] == 1 || s[i] == -1 ? s[i] : 0.0;
          for (std::size_t k = 0; k < zero.size(); ++k) cache.unit(zero[k]) = unit(k);
          if (feasible) {
            for (std::size_t k = 0; k < zero.size(); ++k) z(zero[k]) = unit(k) * weight(zero[k]);
            side.clear();
          } else {
            // The source side sends out more than its boundary can take.
            before = s;
            single.clear();
            ground = side[p];
            for (std::size_t k = 0; k < zero.size(); ++k) if (side[from[k]] != side[to[k]])
              single.emplace_back(zero[k], (side[from[k]] ? cap[k] : -cap[k]) > 0.0 ? 1 : -1);
            if (single.empty()) return false;
            for (const auto& r : single) s[r.first] = (signed char)r.second;
            pending = true;
            settle();
            continue;
          }
        }
        if (worst.empty()) {
          for (int i = 0; i < nr; ++i) if (s[i] == 0) { const double w = weight(i); z(i) = std::max(-w, std::min(w, z(i))); }
          out.x = std::move(x); out.z = std::move(z); out.grad = std::move(grad);
          out.components = std::move(C); out.signs = std::move(s); out.slope = std::move(f);
          return true;
        }
        std::size_t take = std::min<std::size_t>(worst.size(), std::max(16, q));
        if (!m) take = std::min<std::size_t>(take, std::max(1, opt.max_components - q));
        std::partial_sort(worst.begin(), worst.begin() + take, worst.end(),
                          [](const std::pair<double, int>& u, const std::pair<double, int>& v) { return u.first > v.first; });
        before = s; minimal = true;
        single.assign(1, {worst[0].second, z(worst[0].second) > 0.0 ? 1 : -1});
        for (std::size_t k = 0; k < take; ++k) s[worst[k].second] = z(worst[k].second) > 0.0 ? 1 : -1;
        pending = true;
        settle();
        continue;
      }
    } else {
      // The direction v of the largest violation on the refined components.
      delta = VectorXd::Zero(q);
      if (side.empty()) {
        const int i = single[0].first, sg = single[0].second;
        if (i < p) delta(C.label[i]) = sg;
        else {
          const int u = C.label[E->a[i - p]], v = C.label[E->b[i - p]];
          const double t = E->c[i - p] > 0.0 ? sg : -sg;
          if (u >= 0) delta(u) = t; else if (v >= 0) delta(v) = -t; else return false;
        }
      } else {
        for (int c = 0; c < q; ++c) {
          const bool in = side[C.member(c)[0]];
          delta(c) = ground ? (in ? 0.0 : -1.0) : (in ? 1.0 : 0.0);
        }
      }
      ++out.singles;
    }

    if (newton) {
      // First try the end point with every row that changed sign held at zero,
      // averaged over the resulting components. When this lowers F it saves
      // the systems of the separate sign changes along the segment.
      jump = s;
      for (int i = 0; i < nr; ++i) if ((s[i] == 1 || s[i] == -1) && contrast(i, full) * s[i] < 0.0) jump[i] = 0;
      C2.build(R, jump);
      xj = VectorXd::Zero(p);
      for (int c = 0; c < C2.count(); ++c) {
        const auto mem = C2.member(c);
        double sum = 0.0;
        for (int j : mem) sum += full(j);
        sum /= (double)mem.size();
        for (int j : mem) xj(j) = sum;
      }
      double change = 0.0, level = 0.0;
      if constexpr (!Model::kColumns) if (gram_lasso) {
        // For a quadratic Q, Q(u) - Q(v) = (u - v)'(grad Q(u) + grad Q(v)) / 2.
        auto minus = [&](VectorXd& h, const VectorXd& v) {
          for (int j = 0; j < p; ++j) if (v(j) != 0.0) h.noalias() -= v(j) * A.G.col(j);
        };
        if (!hx.size()) { hx = A.atb; minus(hx, x); }
        hf = A.atb;
        minus(hf, full);
        hj = hf;
        for (int j = 0; j < p; ++j) if (xj(j) != full(j)) hj.noalias() -= (xj(j) - full(j)) * A.G.col(j);
        change = -0.5 * (xj - x).dot(hj + hx);
        level = x.dot(A.atb - f);
      }
      if (!gram_lasso) {
        VectorXd da(q);
        for (int c = 0; c < q; ++c) da(c) = xj(C.member(c)[0]) - a0(c);
        change = da.dot(cache.times(a0 + 0.5 * da)) - da.dot(rhs + lin);
        level = a0.dot(rhs);
      }
      for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1) {
        change += weight(i) * (std::abs(contrast(i, xj)) - std::abs(contrast(i, x)));
      }
      if (change < -1e-14 * std::abs(level)) {
        for (int i = 0; i < nr; ++i) if (jump[i] == 1 || jump[i] == -1) {
          const double u = contrast(i, xj);
          jump[i] = u > 0.0 ? 1 : (u < 0.0 ? -1 : 0);
        }
        pending = alone = false;
        x = xj; s = jump;
        if (gram_lasso) {
          // The derivative formula in 3 holds at any point. With a Gram matrix
          // the gradient is cheap, so release violated coordinates here too.
          // They are chosen at the solution of the system, where coordinates
          // just set to zero show no violation. The direction kept for a step
          // on its own is a violation at x, where it lowers F.
          hx = hj;
          double top = 0.0;
          int at = -1;
          for (int j = 0; j < p; ++j) if (s[j] == 0) {
            const double ex = std::abs(hj(j)) - R.coord(j);
            if (ex > 1e-11 * (R.coord(j) + std::abs(hj(j))) && ex > top) { top = ex; at = j; }
          }
          if (at >= 0) {
            before = s; minimal = false;
            single.assign(1, {at, hj(at) > 0.0 ? 1 : -1});
            side.clear();
            bool any = false;
            int room = opt.max_components;
            for (int j = 0; j < p; ++j) room -= before[j] != 0;
            for (int j = 0; j < p && room > 0; ++j) if (before[j] == 0 && std::abs(hf(j)) > R.coord(j) * (1.0 + 1e-10)) {
              --room;
              s[j] = hf(j) > 0.0 ? 1 : -1;
              any = true;
            }
            if (!any) s[at] = (signed char)single[0].second;
            pending = true;
          }
        }
        settle();
        continue;
      }
    }

    // --- exact minimization of F along delta ---
    ++out.searches;
    d = VectorXd::Zero(p);
    for (int j = 0; j < p; ++j) if (C.label[j] >= 0) d(j) = delta(C.label[j]);
    const VectorXd Md = cache.times(delta);
    double slope = a0.dot(Md);
    for (int j = 0; j < p; ++j) if (d(j) != 0.0) slope -= d(j) * A.atb(j);
    const double curve = delta.dot(Md);
    const double tmax = newton ? 1.0 : std::numeric_limits<double>::infinity();
    bp.clear();
    for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1) {
      const double u = contrast(i, x), v = contrast(i, d);
      if (v == 0.0) continue;
      const double w = weight(i);
      slope += w * (u != 0.0 ? (u > 0.0 ? v : -v) : std::abs(v));
      if (u != 0.0) { const double t = -u / v; if (t > 0.0 && t < tmax) bp.emplace_back(t, i); }
    }
    double t = 0.0;
    std::size_t passed = 0;
    if (slope < 0.0 && curve >= 0.0) {
      std::sort(bp.begin(), bp.end());
      for (;;) {
        const double root = curve > 0.0 ? -slope / curve : std::numeric_limits<double>::infinity();
        const double hi = passed < bp.size() ? bp[passed].first : tmax;
        if (root <= t) break;                       // minimum at the breakpoint t
        if (root < hi || !(hi < tmax)) { t = std::min(root, tmax); break; }
        t = hi;
        slope += 2.0 * weight(bp[passed].second) * std::abs(contrast(bp[passed].second, d));
        ++passed;
      }
    }
    if (!(t > 0.0) || !std::isfinite(t)) {
      if (!pending || alone) {
        // A free contrast at rounding level can have either sign, so that no
        // decrease is left along the segment. Hold such rows at zero.
        const double tiny = 1e-13 * x.cwiseAbs().maxCoeff();
        bool merged = false;
        for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1)
          if (std::abs(contrast(i, x)) <= tiny * (i < p ? 1.0 : std::abs(E->c[i - p]))) { s[i] = 0; merged = true; }
        if (!merged) { out.x = std::move(x); out.stalled = true; return false; }
        pending = alone = false;
        settle();
        continue;
      }
      s = before;
      for (const auto& r : single) s[r.first] = (signed char)r.second;
      alone = true;
      settle();
      continue;
    }
    pending = alone = false;
    // Rows whose breakpoint is the chosen point are zero there.
    const VectorXd xn = x + t * d;
    for (int i = 0; i < nr; ++i) if (s[i] == 1 || s[i] == -1) {
      const double u = contrast(i, xn);
      if (u != 0.0) s[i] = u > 0.0 ? 1 : -1;
      else if (contrast(i, x) != 0.0 || contrast(i, d) == 0.0) s[i] = 0;
    }
    for (std::size_t k = 0; k < bp.size(); ++k)
      if (std::abs(bp[k].first - t) <= 1e-14 * t) s[bp[k].second] = 0;
    x = xn;
    hx.resize(0);
    settle();
  }
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_FACE.
#define SPARSENAL_FACE_SOLVE(Model) \
  bool face_solve<Model> \
    (const Model& A, const FaceRows& R, FaceCache& cache, const VectorXd& x0, const FaceOptions& opt, \
    FaceResult& out)
#ifdef SPARSENAL_DEFINE_FACE
template SPARSENAL_FACE_SOLVE(FaceGram);
template SPARSENAL_FACE_SOLVE(FaceDesign<DenseDesignMap>);
template SPARSENAL_FACE_SOLVE(FaceDesign<SparseAffineDesign>);
#else
extern template SPARSENAL_FACE_SOLVE(FaceGram);
extern template SPARSENAL_FACE_SOLVE(FaceDesign<DenseDesignMap>);
extern template SPARSENAL_FACE_SOLVE(FaceDesign<SparseAffineDesign>);
#endif
#undef SPARSENAL_FACE_SOLVE

}  // namespace sparsenal
#endif
