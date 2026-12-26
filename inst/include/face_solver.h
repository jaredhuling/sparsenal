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
  static constexpr bool kColumns = false;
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
class FaceCache {
 public:
  double min_ratio = 1e-10;   // of the factor's diagonal entries
  long built = 0, repaired = 0, sparse_grams = 0;

  void reset() { slot_.clear(); by_first_.clear(); factor_.reset(); weights_old_ = false; row_start_.clear(); }
  void reweighted() { weights_old_ = true; factor_.reset(); }

  // Slots of the current components, with a factor of their cross-product.
  template <class Model>
  bool prepare(const Model& A, const FaceRows& R, const FaceComponents& C) {
    const int q = C.count();
    n_ = A.rows();
    entries_ = false;
    if constexpr (Model::kColumns) entries_ = R.edges && A.by_entries();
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
    // Remove departed columns from the factor before their slots are reused.
    std::vector<int> drop;
    if (factor_.valid()) for (int t : factor_.sorted_set()) if (!live[t]) drop.push_back(t);
    const int changes = (int)(drop.size() + fresh.size()) + (factor_.valid() ? 0 : q);
    std::vector<char> held(slot_.size() + fresh.size(), 0);     // slots in the factor
    int joined = 0;
    if (factor_.valid()) {
      for (int t : factor_.sorted_set()) held[t] = live[t];
      for (int c = 0; c < q; ++c) if (use_[c] >= 0 && !held[use_[c]]) ++joined;
    }
    bool keep = factor_.valid() && changes + joined <= std::max(2, q / 4) &&
                factor_.repairs_since_factor() <= 2L * q + 16;
    if (keep) for (int t : drop) if (!factor_.drop(t)) { keep = false; break; }
    if (!keep) factor_.reset();
    // Without stored columns nothing is gained by keeping departed slots.
    // With them keep about as many as are in use.
    std::vector<int> open;
    const bool purge = !Model::kColumns || weights_old_ || uses_gram(A) || sparse_columns<Model>() || (int)slot_.size() > 2 * q + 32;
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
    if (keep) {
      for (int t : use_) if (!held[t])
        if (!factor_.append_by(t, [&](int i) { return M_(i, t); }, M_(t, t))) { keep = false; break; }
    }
    std::vector<int> owner(top, -1);
    for (int c = 0; c < q; ++c) owner[use_[c]] = c;
    order_.clear();                       // components by slot
    for (int t = 0; t < top; ++t) if (owner[t] >= 0) order_.push_back(owner[t]);
    if (keep) ++repaired;
    else if (q) {
      std::vector<int> set(q);
      MatrixXd K(q, q);
      for (int c = 0; c < q; ++c) {
        set[c] = use_[order_[c]];
        for (int d = c; d < q; ++d) K(d, c) = M_(use_[order_[d]], set[c]);
      }
      Eigen::LLT<Eigen::Ref<MatrixXd>> llt(K);
      if (llt.info() != Eigen::Success || !factor_.adopt_lower(K, set)) { factor_.reset(); return false; }
      ++built;
    }
    if (!q) return true;
    const VectorXd d = factor_.factor_diagonal();
    if (d.minCoeff() > min_ratio * d.maxCoeff()) return true;
    factor_.reset();
    return false;
  }

  VectorXd solve(const VectorXd& v) const {
    const int q = (int)use_.size();
    VectorXd s(q), out(q);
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
  template <class Model> void weigh(const Model& A, const FaceComponents::Span& mem, int t) {
    double m = 0.0;
    if (A.mean) for (int j : mem) m += (*A.mean)(j);
    A.weigh(raw_.col(t), m, work_.col(t));
  }
  std::vector<std::vector<int>> slot_;    // members by name
  std::vector<int> by_first_, use_, order_;
  MatrixXd raw_, work_, M_;
  int n_ = 0;
  bool entries_ = false;                  // no columns stored, see entry_products
  std::vector<int> row_start_, row_col_;
  std::vector<double> row_val_;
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
  VectorXd start;              // not empty: x has nearly dependent columns, and this
                               // nearby point with independent ones is the next start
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
        if constexpr (Model::kColumns) grad = A.transpose(cache.fitted(A, C, a) - A.b);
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
          VectorXd demand(p + 1), unit;
          demand.head(p) = h;
          demand(p) = -h.sum();
          if (graph_flow_duals(p + 1, from, to, cap, demand, 1.0, unit, &side)) {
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
