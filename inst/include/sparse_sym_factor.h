#ifndef SPARSENAL_SPARSE_SYM_FACTOR_H
#define SPARSENAL_SPARSE_SYM_FACTOR_H
// Cholesky factorization of the Newton systems H = Q + (penalty curvature) on
// the components of a graph. When each observation involves few coefficients,
// as for the regions of a map, X'X is sparse. Centering the columns subtracts a
// matrix u u' of rank one from it. H + u u' is then factored as a sparse matrix
// and the rank-one term is removed by the Sherman-Morrison formula.
#include <RcppEigen.h>
#include <Eigen/SparseCholesky>
#include <cstdlib>
#include <vector>

namespace sparsenal {

// SSNAL_NO_SPARSE_FACTOR=1 uses dense factors only.
inline bool sparse_factor_enabled() {
  const char* e = std::getenv("SSNAL_NO_SPARSE_FACTOR");
  return !(e && e[0] == '1');
}

// u with X'X + u u' sparse, or an empty vector. A centered sparse column
// repeats the value -mean, which is found among a few rows.
template <class Mat>
Eigen::VectorXd sparse_gram_shift(const Mat& X, const Eigen::MatrixXd& gram) {
  const int n = X.rows(), p = gram.cols();
  if (!sparse_factor_enabled() || p < 100 || X.cols() != p) return Eigen::VectorXd();
  const int take = std::min(n, 25);
  Eigen::VectorXd u(p);
  for (int j = 0; j < p; ++j) {
    double value = 0;
    int most = 0;
    std::vector<double> v(take);
    for (int i = 0; i < take; ++i) v[i] = X(static_cast<int>((double)i * n / take), j);
    for (int i = 0; i < take && most <= take / 2; ++i) {
      int count = 0;
      for (int k = i; k < take; ++k) count += v[k] == v[i];
      if (count > most) { most = count; value = v[i]; }
    }
    if (most < 2) return Eigen::VectorXd();
    u(j) = std::sqrt((double)n) * value;
  }
  const Eigen::VectorXd d = gram.diagonal().cwiseMax(0.0) + u.cwiseAbs2();
  double count = 0;
  for (int j = 0; j < p; ++j) for (int i = 0; i < j; ++i) {
    const double v = gram(i, j) + u(i) * u(j);
    count += v * v > 1e-24 * d(i) * d(j);
  }
  if (count > 0.05 * p * p) return Eigen::VectorXd();
  return u;
}

// X'X as the sparse matrix S less u u', when it has this form.
struct SparseGram {
  Eigen::SparseMatrix<double> S;
  Eigen::VectorXd u;
  bool usable = false;
  void init(const Eigen::MatrixXd& gram, const Eigen::VectorXd& shift) {
    usable = false;
    const int p = gram.cols();
    if (shift.size() != p) return;
    u = shift;
    const Eigen::VectorXd d = gram.diagonal().cwiseMax(0.0) + u.cwiseAbs2();
    std::vector<Eigen::Triplet<double>> t;
    for (int j = 0; j < p; ++j) for (int i = 0; i < p; ++i) {
      const double v = gram(i, j) + u(i) * u(j);
      if (i == j || v * v > 1e-28 * d(i) * d(j)) t.emplace_back(i, j, v);
    }
    S.resize(p, p);
    S.setFromTriplets(t.begin(), t.end());
    usable = true;
  }
  // A further coefficient whose column is minus the sum of the others.
  void add_ground() {
    if (!usable) return;
    const int p = u.size();
    const Eigen::VectorXd sums = S * Eigen::VectorXd::Ones(p);
    std::vector<Eigen::Triplet<double>> t;
    for (int j = 0; j < p; ++j) {
      for (Eigen::SparseMatrix<double>::InnerIterator it(S, j); it; ++it) t.emplace_back(it.row(), j, it.value());
      t.emplace_back(p, j, -sums(j)); t.emplace_back(j, p, -sums(j));
    }
    t.emplace_back(p, p, sums.sum());
    S.resize(p + 1, p + 1);
    S.setFromTriplets(t.begin(), t.end());
    const double total = u.sum();
    u.conservativeResize(p + 1); u(p) = -total;
  }
  void add_ridge(double ridge) { if (usable && ridge > 0) for (int j = 0; j < S.cols(); ++j) S.coeffRef(j, j) += ridge; }
  Eigen::VectorXd times(const Eigen::VectorXd& v) const { return S * v - u * u.dot(v); }
  // B'X'X B and B'u for the sums B over the components `label`; a coefficient
  // with label >= q is left out.
  void reduce(const std::vector<int>& label, int q, Eigen::MatrixXd& Q, Eigen::VectorXd& us) const {
    Q.setZero(q, q); us.setZero(q);
    for (int j = 0; j < S.cols(); ++j) if (label[j] < q) {
      us(label[j]) += u(j);
      for (Eigen::SparseMatrix<double>::InnerIterator it(S, j); it; ++it)
        if (label[it.row()] < q) Q(label[it.row()], label[j]) += it.value();
    }
    if (u.squaredNorm() > 0) Q.noalias() -= us * us.transpose();
  }
};

class SymFactor {
 public:
  // Factors the symmetric matrix H; `u` is the shift above on the same
  // coefficients, or empty. Returns whether H is positive definite. With
  // `convex`, H is known to be positive semidefinite.
  bool compute(const Eigen::MatrixXd& H_, const Eigen::VectorXd& u_, bool convex);
  bool is_sparse() const { return sparse; }
  Eigen::VectorXd solve(const Eigen::VectorXd& b);

 private:
  using Sparse = Eigen::SparseMatrix<double>;
  bool ok = false, sparse = false, analyzed = false;
  Eigen::LLT<Eigen::MatrixXd> dense;
  Eigen::SimplicialLLT<Sparse> chol;
  Sparse S;
  std::vector<int> outer, inner;                 // the pattern that was analyzed
  Eigen::VectorXd u, z;
  double pivot = 1.0;
  bool corrected = false, flat = false;

  Eigen::VectorXd once(const Eigen::VectorXd& b, bool along) const;
  // False when H + u u' is not sparse, or when the outcome is uncertain.
  bool by_sparse(const Eigen::MatrixXd& H_, const Eigen::VectorXd& u_, bool convex);
};
#ifdef SPARSENAL_DEFINE_GRAPH
bool SymFactor::by_sparse(const Eigen::MatrixXd& H_, const Eigen::VectorXd& u_, bool convex) {
  const int q = H_.cols();
  const double most = 0.06 * q * q;
  const Eigen::VectorXd d = (H_.diagonal() + u_.cwiseAbs2()).cwiseAbs().cwiseSqrt() * 1e-13;
  std::vector<int> o(q + 1, 0), in;
  std::vector<double> value;
  in.reserve(8 * q); value.reserve(8 * q);
  for (int j = 0; j < q; ++j) {
    const double uj = u_(j), dj = 1e13 * d(j);
    in.push_back(j); value.push_back(H_(j, j) + uj * uj);
    for (int i = j + 1; i < q; ++i) {
      const double v = H_(i, j) + u_(i) * uj;
      if (std::abs(v) > d(i) * dj) { in.push_back(i); value.push_back(v); }
    }
    if (in.size() > most) return false;
    o[j + 1] = in.size();
  }
  S = Eigen::Map<const Sparse>(q, q, in.size(), o.data(), in.data(), value.data());
  if (!analyzed || o != outer || in != inner) {
    chol.analyzePattern(S);
    outer.swap(o); inner.swap(in);
    analyzed = true;
  }
  chol.factorize(S);
  sparse = true;
  u = u_;
  if (chol.info() != Eigen::Success) { ok = false; return true; }   // H is below H + u u'
  corrected = u.squaredNorm() > 0;
  flat = false;
  if (corrected) {
    z = chol.solve(u);
    pivot = 1.0 - u.dot(z);
    if (!convex && !(std::abs(pivot) > 1e-9)) { sparse = false; return false; }
    if (pivot < -1e-9) { ok = false; return true; }
    // Singular up to rounding, as when the reference level has no observations.
    flat = pivot < 1e-9;
    pivot = std::max(pivot, 1e-12);
  }
  return ok = true;
}
#endif
#ifdef SPARSENAL_DEFINE_GRAPH
Eigen::VectorXd SymFactor::once(const Eigen::VectorXd& b, bool along) const {
  Eigen::VectorXd y = chol.solve(b);
  if (corrected && along) y += (u.dot(y) / pivot) * z;
  return y;
}
#endif
#ifdef SPARSENAL_DEFINE_GRAPH
Eigen::VectorXd SymFactor::solve(const Eigen::VectorXd& b) {
  if (!sparse) return dense.solve(b);
  // In a singular system the loss is flat along z. The solution then has a
  // long step along z, or none when b is orthogonal to z up to rounding.
  if (flat && std::abs(b.dot(z)) > 1e-10 * b.norm() * z.norm()) return once(b, true);
  Eigen::VectorXd x = once(b, !flat), r;
  const double size = b.norm(), top = S.diagonal().maxCoeff();
  for (int k = 0; k < 4; ++k) {
    r = b - S.selfadjointView<Eigen::Lower>() * x + u * u.dot(x);
    if (!(r.norm() > 1e-11 * size)) return x;
    if (k == 3 || !r.allFinite()) break;
    x += once(r, !flat);
  }
  // The residual of a stable factorization is of this order.
  if (r.norm() <= std::max(1e-9 * size, 1e-14 * top * x.norm())) return x;
  sparse = false;                              // too close to singular for the correction
  Eigen::MatrixXd H = Eigen::MatrixXd(S);
  H.noalias() -= u * u.transpose();
  dense.compute(H);                            // reads the lower triangle
  return dense.solve(b);
}
#endif
#ifdef SPARSENAL_DEFINE_GRAPH
bool SymFactor::compute(const Eigen::MatrixXd& H_, const Eigen::VectorXd& u_, bool convex) {
  const int q = H_.cols();
  sparse = false;
  if (u_.size() == q && q >= 80 && by_sparse(H_, u_, convex)) return ok;
  dense.compute(H_);
  return ok = dense.info() == Eigen::Success;
}
#endif

}  // namespace sparsenal
#endif
