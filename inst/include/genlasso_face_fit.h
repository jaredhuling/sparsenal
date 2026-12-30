#ifndef SPARSENAL_GENLASSO_FACE_FIT_H
#define SPARSENAL_GENLASSO_FACE_FIT_H

#include "ssnal_engine_genlasso.h"
#include "face_solver.h"

namespace sparsenal {

// Generalized lasso on a graph, 1/2 ||b - A x||^2 + lam1 ||x||_1 + lam2 ||D x||_1,
// by the active-set solver of face_solver.h from the preceding solution x.
// The point must have a KKT residual below tol; with tol = Inf the caller
// checks it.
// Component sums of the unweighted columns stay in `cache` when the working
// weights change. A false return leaves the point to the ordinary solver.
struct GenlassoFaces {
  FaceCache cache;
  int attempts = 0, accepted = 0, systems = 0;
  double longest = 0.0;   // largest column length of a design without row weights, when known
  FaceResult last;   // the face of the last solution
  FaceRows rows;     // and its rows
  // Working weights, their sum and the weighted column means of the model in
  // `cache`, when glm_face_newton.h keeps them between calls (empty: not kept).
  VectorXd kept_weights, kept_means;
  double kept_sum = 0.0, extra_work = 0.0;
  int base_iterations = -1;
  VectorXd at, at_eta;   // the last point there and its linear predictor, with
  double at_a0 = 0.0;    // offset
  VectorXd nu;   // multipliers of the linear predictors held at zero (genlasso_domain_newton.h)
};

// The rows of D as differences c (x_a - x_b) and single coefficients c x_j,
// as in the sparse fused lasso. single[i] = j for the latter, -1 otherwise.
struct FusedRows {
  bool valid = false, any_single = false;
  GraphRows edges;              // the single rows are empty here, except for c
  std::vector<int> single;
  void init(const Eigen::SparseMatrix<double>& D) {
    const int m = (int)D.rows();
    valid = any_single = false;
    edges.valid = false;
    edges.a.assign(m, -1); edges.b.assign(m, -1); edges.c.assign(m, 0.0);
    single.assign(m, -1);
    std::vector<int> count(m, 0);
    std::vector<double> second(m, 0.0);
    for (int j = 0; j < D.outerSize(); ++j)
      for (Eigen::SparseMatrix<double>::InnerIterator it(D, j); it; ++it) {
        if (it.value() == 0.0) continue;
        const int r = (int)it.row();
        if (count[r] == 0) { edges.a[r] = j; edges.c[r] = it.value(); }
        else { edges.b[r] = j; second[r] = it.value(); }
        ++count[r];
      }
    for (int r = 0; r < m; ++r) {
      if (!std::isfinite(edges.c[r]) || count[r] > 2 || (count[r] == 2 && second[r] != -edges.c[r])) return;
      if (count[r] == 1) { single[r] = edges.a[r]; edges.a[r] = -1; any_single = true; }
    }
    valid = edges.valid = true;
  }
};

// Whether to form A'A for a whole path on a tall dense design. It costs about
// p / 5 to p / 8 passes over the design up to p = 1000 (110 to 130 measured,
// 430 at p = 3000), against 5 to 7 passes per lambda without it.
inline bool genlasso_face_gram_pays(int n, int p, int nlambda) {
  return n >= 2 * p && p <= 2000 && p <= 25.0 * nlambda;
}

// Whether a design has a bound `longest` for the norms of its columns.
template <class Model> constexpr auto genlasso_model_longest(int) -> decltype((void)std::declval<Model>().longest, true) { return true; }
template <class Model> constexpr bool genlasso_model_longest(long) { return false; }
// Whether a model is a dense design times the factor of a loss.
template <class Model> constexpr auto genlasso_loss_design(int) -> decltype(Model::kLossDesign) { return Model::kLossDesign; }
template <class Model> constexpr bool genlasso_loss_design(long) { return false; }

// Component columns of a dense design that FaceCache may keep when it cannot
// do without them (two n by min(3/2 q, p) matrices for q components): all of
// them while the matrices take at most 2 GiB, which is then at most twice the
// memory of the design. The q by q matrices limit q to 4096, as for the other
// designs.
inline double face_column_limit(double n, double p) {
  const double room = 256.0 * 1024 * 1024;
  return std::min(4096.0, 2.0 * n * p <= room ? p : room / (3.0 * n));
}

template <class Model>
bool genlasso_face_fit(GenlassoFaces& faces, const Model& model,
                       const Eigen::SparseMatrix<double>& D, const GraphRows& edges, const VectorXd& x,
                       double lam1, double lam2, double scale, double tol, GenlassoResult& result,
                       const std::vector<int>* single = nullptr, int max_systems = 200) {
  const int p = D.cols(), n = model.rows();
  if (!edges.valid || !(lam2 > 0.0) || !x.allFinite() || !std::isfinite(scale)) return false;
  FaceRows& rows = faces.rows;
  rows = FaceRows();
  rows.p = p;
  rows.coord = VectorXd::Constant(p, lam1);
  if (single)
    for (int i = 0; i < D.rows(); ++i)
      if ((*single)[i] >= 0) rows.coord((*single)[i]) += lam2 * std::abs(edges.c[i]);
  rows.edges = &edges;
  rows.edge = lam2;
  FaceOptions opt;
  // Two n by (3/2) q matrices are kept, bounded by 128 MiB, or as in
  // face_column_limit() with the factor of a loss (LossFaceDesign). For a dense
  // design FaceCache does without them when they are larger, as for products by
  // entries, and only q by q matrices are left.
  opt.max_components = (int)std::min<double>(std::min(p, n - (model.sw ? 1 : 0)),
      Model::kDense || model.by_entries() ? 4096.0 :
      genlasso_loss_design<Model>(0) ? face_column_limit(n, p) : 16.0 * 1024 * 1024 / (3.0 * n));
  opt.max_systems = max_systems;
  opt.zero = 1e-7 * (1.0 + x.cwiseAbs().maxCoeff());
  FaceResult& face = faces.last;
  face = FaceResult();
  ++faces.attempts;
  const bool solved = face_solve(model, rows, faces.cache, x, opt, face);
  faces.systems += face.systems;
  if (!solved) { faces.cache.reset(); return false; }
  if (single) {
    // The dual of a coordinate is shared among its rows by their weights. The
    // ratio comes first: it is exactly 1 or -1 at a nonzero coefficient, so
    // these duals are exactly at their bounds (genlasso_face_signature).
    for (int i = 0; i < D.rows(); ++i) {
      const int j = (*single)[i];
      if (j >= 0) face.z(p + i) = rows.coord(j) > 0.0
          ? std::copysign(lam2, edges.c[i]) * (face.z(j) / rows.coord(j)) : 0.0;
    }
    for (int j = 0; j < p; ++j) face.z(j) = rows.coord(j) > 0.0 ? lam1 * (face.z(j) / rows.coord(j)) : 0.0;
  }
  double kkt = std::numeric_limits<double>::quiet_NaN();
  if (std::isfinite(tol)) {
    // The residual is formed again from the coefficients. The solver's gradient
    // stands when its own residual agrees: by the Cauchy-Schwarz inequality no
    // entry is then off by more than 1e-3 tol of the certificate's scale.
    VectorXd grad;
    double rss = -1.0;
    constexpr bool dense = std::is_same<Model, FaceDesign<DenseDesignMap>>::value;
    double longest = 0.0;
    if constexpr (dense) longest = model.sw ? 0.0 : faces.longest;
    else if constexpr (genlasso_model_longest<Model>(0)) longest = model.longest;
    if constexpr (dense || genlasso_model_longest<Model>(0)) if (longest > 0.0) {
      const VectorXd r = model.residual(face.x);
      rss = r.squaredNorm();
      if (face.resid.size() == r.size() && face.grad.size() == p && (r - face.resid).norm() * longest <= 1e-3 * tol * scale) grad.swap(face.grad);
      else grad = model.transpose(r);
    }
    if (rss < 0.0) rss = model.score(face.x, grad);
    kkt = genlasso_kkt(face.x, grad, D, face.z.head(p), face.z.tail(D.rows()), lam1, lam2, scale, 0.5 * rss);
    if (!(kkt < tol)) return false;
  }
  ++faces.accepted;
  result = GenlassoResult{std::move(face.x), std::move(face.z), kkt, 0};
  diag_algorithm(Algorithm::genlasso_predictor);
  return true;
}

}  // namespace sparsenal
#endif
