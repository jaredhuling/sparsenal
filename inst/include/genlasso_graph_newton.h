#ifndef SPARSENAL_GENLASSO_GRAPH_NEWTON_H
#define SPARSENAL_GENLASSO_GRAPH_NEWTON_H
// Tall z-form free-set Newton step for graph rows, without forming the
// nf x nf matrix Hf = Cf H0^{-1} Cf'.
//
// The step solves Hf dz = gf, where gf = Cf x and x = H0^{-1} r with
// r = d0 - C'z the current right-hand side (so r = H0 x). Let L = Cf'Cf
// (p x p). For any w,
//   Hf (Cf w) = Cf H0^{-1} L w,
// so dz = Cf w solves Hf dz = gf whenever Cf H0^{-1} (L w - r) = 0, which
// holds when L w - r lies in H0 null(Cf). For free rows that are weighted
// incidence rows c (e_a - e_b) or identity rows e_i, null(Cf) is spanned by the
// indicator columns N of the connected components of the free edges that
// contain no free identity row ("unpinned" components). Taking
//   L w = r~,  r~ = r - H0 N (N'H0N)^{-1} N'r,
// works: L w - r = -H0 N (N'H0N)^{-1} N'r is in H0 null(Cf), and r~ is
// consistent because N'r~ = 0 and range(L) is the orthogonal complement of
// null(L) = span(N). dz = Cf w lies in range(Cf) = range(Hf), so it is the
// minimum-norm solution, the limit of the Levenberg-regularized dense step as
// its epsilon goes to 0. L w = r~ is solved by grounding one vertex per
// unpinned component (w there = 0; Cf w ignores per-component constants) and a
// sparse Cholesky of the remaining positive-definite Laplacian block (or CG
// when that factor would fill, genlasso_graph_pcg.h). Each step is checked
// against Hf dz = gf with one H0 solve; a step that fails the check is
// discarded and the caller's factorization route runs.
//
// Denoising (A = I) is the case AtA = 0, H0 = (1/cval) I: then N'H0N is
// diagonal and r~ is r minus its means over the unpinned components.
#include "sparsenal_types.h"
#include "solver_diagnostics.h"
#include "genlasso_graph_pcg.h"
#include "centered_sparse_gram.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <vector>

namespace sparsenal {

// Rows of D as c (e_a - e_b); valid only if every nonzero row has this form.
struct GraphRows {
  bool valid = false;
  std::vector<int> a, b;
  std::vector<double> c;
  void init(const Eigen::SparseMatrix<double>& D) {
    valid = false;
    const int m = D.rows();
    a.assign(m, -1); b.assign(m, -1); c.assign(m, 0.0);
    std::vector<int> cnt(m, 0);
    std::vector<double> va(m, 0.0), vb(m, 0.0);
    for (int k = 0; k < D.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(D, k); it; ++it) {
        if (it.value() == 0.0) continue;
        const int r = (int)it.row();
        if (cnt[r] == 0) { a[r] = (int)it.col(); va[r] = it.value(); }
        else if (cnt[r] == 1) { b[r] = (int)it.col(); vb[r] = it.value(); }
        ++cnt[r];
      }
    for (int r = 0; r < m; ++r) {
      if (cnt[r] == 0) continue;
      if (cnt[r] != 2 || !std::isfinite(va[r]) || va[r] != -vb[r]) return;
      c[r] = va[r];
    }
    valid = true;
  }
};

// If the nonzero rows are forest edges with at most one identity row
// per component, C' d = rhs determines d uniquely on those rows. At a
// leaf the only incident flow equals the remaining demand, up to sign.
// Treat an identity row as an edge to ground. Components without a pin
// have zero total demand by the projection preceding this solve. Zero
// rows take zero flow, the minimum-norm choice.
bool forest_flow(const GraphRows& rows, const std::vector<int>& freeidx,
                        const VectorXd& rhs, VectorXd& d);
#ifdef SPARSENAL_DEFINE_GRAPH
bool forest_flow(const GraphRows& rows, const std::vector<int>& freeidx,
                        const VectorXd& rhs, VectorXd& d) {
  const int p = rhs.size(), nf = freeidx.size();
  std::vector<int> degree(p, 0), incident(p, 0), queue;
  queue.reserve(p);
  int left = 0;
  for (int k = 0; k < nf; ++k) {
    const int i = freeidx[k];
    if (i < p) {
      ++degree[i]; incident[i] ^= k;
    } else {
      const int a = rows.a[i-p], b = rows.b[i-p];
      if (a < 0) continue;
      ++degree[a]; incident[a] ^= k;
      ++degree[b]; incident[b] ^= k;
    }
    ++left;
  }
  // XOR permits constant-time edge removal. At degree one it is the
  // index of the sole remaining edge, irrespective of the input order.
  for (int j = 0; j < p; ++j) if (degree[j] == 1) queue.push_back(j);
  VectorXd demand = rhs;
  d.setZero(nf);
  for (std::size_t t = 0; t < queue.size(); ++t) {
    const int j = queue[t];
    if (degree[j] == 0) continue;
    const int k = incident[j], i = freeidx[k];
    --left; degree[j] = 0;
    if (i < p) {
      d(k) = demand(j);
    } else {
      const int e = i-p;
      const bool first = rows.a[e] == j;
      d(k) = demand(j) / (first ? rows.c[e] : -rows.c[e]);
      const int parent = first ? rows.b[e] : rows.a[e];
      demand(parent) += demand(j);
      incident[parent] ^= k;
      if (--degree[parent] == 1) queue.push_back(parent);
    }
  }
  return left == 0 && d.allFinite();
}
#endif

// Minimum-norm least-squares solution of D_S' z = h for incidence rows S of D
// (rows c (e_a - e_b)), as used by adaptive sieving to recover the duals of
// dropped rows. With L the Laplacian of the edges S (weights c^2), range(D_S')
// = range(L) is the complement of the component indicators, so subtracting
// h's mean on each component projects h onto it, and z = D_S u with L u = that
// projection satisfies D_S' z = L u = P h and lies in range(D_S): it is the
// minimum-norm least-squares solution. For a chain every row subset has full
// row rank and the solution is unique (the sparse QR's). On a 300 x 5000 GLM
// fusion path the sparse QR it replaces took 84% of the time. Returns false
// (zs untouched) when the rows are not incidence rows or the solve fails.
inline bool incidence_ls_dual(const GraphRows& rows, const std::vector<int>& S, int p,
                              const VectorXd& h, VectorXd& zs) {
  if (!rows.valid) return false;
  std::vector<int> ea, eb, eidx; std::vector<double> c2;
  ea.reserve(S.size()); eb.reserve(S.size()); eidx.reserve(S.size()); c2.reserve(S.size());
  std::vector<int> par(p);
  std::iota(par.begin(), par.end(), 0);
  auto find = [&](int u) { while (par[u] != u) { par[u] = par[par[u]]; u = par[u]; } return u; };
  for (int k = 0; k < (int)S.size(); ++k) {
    const int e = S[k];
    if (rows.a[e] < 0) continue;            // an all-zero row: its dual is 0
    ea.push_back(rows.a[e]); eb.push_back(rows.b[e]); eidx.push_back(k);
    c2.push_back(rows.c[e] * rows.c[e]);
    const int u = find(rows.a[e]), v = find(rows.b[e]); if (u != v) par[u] = v;
  }
  std::vector<int> label(p), root(p, -1); int ncomp = 0;
  for (int j = 0; j < p; ++j) { const int r = find(j); if (root[r] < 0) root[r] = ncomp++; label[j] = root[r]; }
  VectorXd mean = VectorXd::Zero(ncomp), cnt = VectorXd::Zero(ncomp);
  for (int j = 0; j < p; ++j) { mean(label[j]) += h(j); cnt(label[j]) += 1.0; }
  VectorXd hp(p);
  for (int j = 0; j < p; ++j) hp(j) = h(j) - mean(label[j]) / cnt(label[j]);
  const std::vector<char> free_comp(ncomp, 1);
  VectorXd u;
  if (!graph_laplacian_solve(p, ea, eb, c2, VectorXd::Zero(p), label, free_comp, ncomp, hp, u) ||
      !u.allFinite()) return false;
  VectorXd z = VectorXd::Zero(S.size());
  for (int t = 0; t < (int)eidx.size(); ++t) {
    const int e = S[eidx[t]];
    z(eidx[t]) = rows.c[e] * (u(rows.a[e]) - u(rows.b[e]));
  }
  if (!z.allFinite()) return false;
  zs = z;
  return true;
}

// The free rows of [I; D] impose equality within each connected component.
// A free identity row pins the entire component at zero. The same partition
// supplies the columns of N and recovers dual updates from vertex demands.
struct GraphComponents {
  std::vector<int> label, size, all_label, ea, eb;
  std::vector<char> free_comp;
  std::vector<double> c2;
  VectorXd dvec;
  bool forest;

  GraphComponents(int p, const GraphRows& rows, const std::vector<int>& freeidx);

  bool flow(const GraphRows& rows, const std::vector<int>& freeidx,
            const VectorXd& demand, VectorXd& dzout) const {
    const int p = label.size(), nf = freeidx.size();
    if (forest && forest_flow(rows, freeidx, demand, dzout)) return true;
    VectorXd w;
    if (!graph_laplacian_solve(p, ea, eb, c2, dvec, all_label, free_comp, free_comp.size(), demand, w)) return false;
    dzout.resize(nf);
    for (int k = 0; k < nf; ++k) {
      const int i = freeidx[k];
      if (i < p) { dzout(k) = w(i); continue; }
      const int e = i - p;
      dzout(k) = rows.a[e] < 0 ? 0.0 : rows.c[e] * (w(rows.a[e]) - w(rows.b[e]));
    }
    return dzout.allFinite();
  }
};
#ifdef SPARSENAL_DEFINE_GRAPH
GraphComponents::GraphComponents(int p, const GraphRows& rows, const std::vector<int>& freeidx) {
  std::vector<int> parent(p);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int u) {
    while (parent[u] != u) { parent[u] = parent[parent[u]]; u = parent[u]; }
    return u;
  };
  int nonzero = 0;
  std::vector<char> pinned(p, 0);
  for (int i : freeidx) {
    if (i < p) { pinned[i] = 1; ++nonzero; continue; }
    const int e = i - p;
    if (rows.a[e] < 0) continue;
    ++nonzero;
    const int u = find(rows.a[e]), v = find(rows.b[e]);
    if (u != v) parent[u] = v;
  }
  std::vector<char> root_pinned(p, 0);
  for (int j = 0; j < p; ++j) if (pinned[j]) root_pinned[find(j)] = 1;
  // Unpinned component labels.
  label.assign(p,-1);
  std::vector<int> comp_of_root(p, -1);
  int cu = 0;
  for (int j = 0; j < p; ++j) {
    const int root = find(j);
    if (root_pinned[root]) continue;
    if (comp_of_root[root] < 0) { comp_of_root[root] = cu++; size.push_back(0); }
    label[j] = comp_of_root[root]; ++size[label[j]];
  }
  // Rank is p minus the number of unpinned components. This test
  // excludes cycles, parallel edges and multiple pins in one component.
  forest = graph_pcg_forced() < 0 && nonzero == p - cu;
  // Free edges and identity rows of L (genlasso_graph_pcg.h).
  all_label.resize(p);
  std::vector<int> all_root(p, -1);
  int ncomp = 0;
  for (int j = 0; j < p; ++j) {
    const int root = find(j);
    if (all_root[root] < 0) { all_root[root] = ncomp++; free_comp.push_back(!root_pinned[root]); }
    all_label[j] = all_root[root];
  }
  dvec = VectorXd::Zero(p);
  const int nf = freeidx.size();
  ea.reserve(nf); eb.reserve(nf); c2.reserve(nf);
  for (int i : freeidx) {
    if (i < p) { dvec(i) += 1.0; continue; }
    const int e = i - p;
    if (rows.a[e] < 0) continue;
    ea.push_back(rows.a[e]); eb.push_back(rows.b[e]); c2.push_back(rows.c[e] * rows.c[e]);
  }
}
#endif

// N has one indicator column per unpinned component. Store G N by
// columns so both the input and the partial sums use contiguous memory.
// The product can be applied again without multiplying by the full Gram.
inline void dense_component_gram(const MatrixXd& G, const std::vector<int>& label,
    const std::vector<int>& size, double shift, MatrixXd& GN, MatrixXd& M) {
  const int p = G.cols(), q = size.size();
  GN.setZero(p,q);
  for (int j=0; j<p; ++j)
    if (label[j]>=0) GN.col(label[j]) += G.col(j);
  M.setZero(q,q);
  for (int j=0; j<p; ++j)
    if (label[j]>=0) M.col(label[j]) += GN.row(j).transpose();
  for (int k=0; k<q; ++k) M(k,k) += shift * size[k];
}

// freeidx indexes the rows of C = [I; D] (identity rows first, p of them).
// H0 = AtA + inv_sigma I. A centered sparse Gram or a wide design can
// supply H0 implicitly. For denoising AtA = nullptr and hdiag (if
// given) replaces inv_sigma I by diag(hdiag): GLM denoising, H0 = W + I/sigma.
// N'H0N is then diag(sum of h over each component), r~ = r - h * (N alpha). Returns false (dzf untouched) when the predicted dense
// cost exceeds `budget` flops or the step fails its check.
bool genlasso_graph_newton(const MatrixXd* AtA, double inv_sigma, int p,
    const GraphRows& rows, const std::vector<int>& freeidx, const VectorXd& r,
    const std::function<VectorXd(const VectorXd&)>* H0solve, const VectorXd& gf, double budget,
    VectorXd& dzf, const VectorXd* hdiag = nullptr, const MatrixXd* Adesign = nullptr,
    const CenteredSparseGram* centered = nullptr, const VectorXd* current = nullptr);
#ifdef SPARSENAL_DEFINE_GRAPH
bool genlasso_graph_newton(const MatrixXd* AtA, double inv_sigma, int p,
    const GraphRows& rows, const std::vector<int>& freeidx, const VectorXd& r,
    const std::function<VectorXd(const VectorXd&)>* H0solve, const VectorXd& gf, double budget,
    VectorXd& dzf, const VectorXd* hdiag, const MatrixXd* Adesign,
    const CenteredSparseGram* centered, const VectorXd* current) {
  // Adesign (with AtA = nullptr): H0 = A'A + inv_sigma I applied through A,
  // for wide designs where A'A is not formed (H0solve is then Woodbury).
  const bool through_A = !AtA && Adesign;
  auto h = [&](int j) { return hdiag ? (*hdiag)(j) : inv_sigma; };
  const int nf = (int)freeidx.size();
  if (!rows.valid || nf == 0) return false;
  const GraphComponents graph(p,rows,freeidx);
  const auto& label = graph.label;
  const auto& size = graph.size;
  const int cu = size.size();
  const double dp = p, dc = cu;
  if (AtA && dc * dc * dc / 3.0 + 6.0 * dp * dp > budget) return false;
  if (through_A && dc * dc * dc / 3.0 > budget) return false;
  // N'H0N, factored once and reused by the refinement passes below.
  Eigen::LLT<MatrixXd> Mllt;
  MatrixXd GN;
  VectorXd hsum;
  CenteredSparseGram reduced;
  if (cu > 0) {
    if (centered) {
      if (!reduced.contract(*centered,label,cu)) return false;
    } else if (through_A) {
      MatrixXd AN = MatrixXd::Zero(Adesign->rows(), cu);
      for (int j = 0; j < p; ++j) if (label[j] >= 0) AN.col(label[j]) += Adesign->col(j);
      MatrixXd M = AN.transpose() * AN;
      for (int k = 0; k < cu; ++k) M(k, k) += inv_sigma * size[k];
      Mllt.compute(M);
      if (Mllt.info() != Eigen::Success) return false;
    } else if (AtA) {
      MatrixXd M;
      dense_component_gram(*AtA,label,size,inv_sigma,GN,M);
      Mllt.compute(M);
      if (Mllt.info() != Eigen::Success) return false;
    } else {
      hsum = VectorXd::Zero(cu);
      for (int j = 0; j < p; ++j) if (label[j] >= 0) hsum(label[j]) += h(j);
    }
  }
  // dz = Cf w with L w = r~, r~ = rr - H0 N (N'H0N)^{-1} N'rr.
  auto solve = [&](const VectorXd& rr, VectorXd& dzout) -> bool {
    VectorXd rt = rr;
    if (cu > 0) {
      VectorXd Nr = VectorXd::Zero(cu);
      for (int j = 0; j < p; ++j) if (label[j] >= 0) Nr(label[j]) += rr(j);
      const VectorXd alpha = centered ? reduced.solve(Nr) :
          (through_A || AtA) ? VectorXd(Mllt.solve(Nr)) : VectorXd(Nr.cwiseQuotient(hsum));
      VectorXd Na = VectorXd::Zero(p);
      for (int j = 0; j < p; ++j) if (label[j] >= 0) Na(j) = alpha(label[j]);
      if (centered) rt -= centered->product(Na);
      else if (AtA) { rt.noalias() -= GN * alpha; rt -= inv_sigma * Na; }
      else if (through_A) { rt.noalias() -= Adesign->transpose() * (*Adesign * Na); rt -= inv_sigma * Na; }
      else for (int j = 0; j < p; ++j) rt(j) -= h(j) * Na(j);
    }
    return graph.flow(rows,freeidx,rt,dzout);
  };
  // v = Cf'dz, and the residual gf - Hf dz = Cf H0^{-1} (r - v).
  auto ctimes = [&](const VectorXd& d) {
    VectorXd v = VectorXd::Zero(p);
    for (int k = 0; k < nf; ++k) {
      const int i = freeidx[k];
      if (i < p) { v(i) += d(k); continue; }
      const int e = i - p;
      if (rows.a[e] < 0) continue;
      v(rows.a[e]) += rows.c[e] * d(k); v(rows.b[e]) -= rows.c[e] * d(k);
    }
    return v;
  };
  auto residual_norm = [&](const VectorXd& v) {
    VectorXd u(p);
    if (AtA || through_A || centered) u = (*H0solve)(v);
    else for (int j = 0; j < p; ++j) u(j) = v(j) / h(j);
    double res2 = 0.0;
    for (int k = 0; k < nf; ++k) {
      const int i = freeidx[k];
      double cu_k;
      if (i < p) cu_k = u(i);
      else { const int e = i - p; cu_k = rows.a[e] < 0 ? 0.0 : rows.c[e] * (u(rows.a[e]) - u(rows.b[e])); }
      const double d = cu_k - gf(k);
      res2 += d * d;
    }
    return std::sqrt(res2);
  };
  // The factorization routes solve (Hf + eps I) dz = gf with
  // eps >= 1e-9 (Levenberg), so their residual in Hf dz = gf is about
  // eps ||dz||; the same allowance applies here. Without it, steps near
  // convergence (||gf|| ~ 1e-7, residual at rounding, ~1e-14) were rejected
  // into the dense route (1258 times on a genMCP path with p = 1000).
  // Through A, H0^{-1} in the check is itself a Woodbury solve, so the check
  // cannot resolve 1e-8. On a 50 x 1001 fused fit its residual stayed at
  // 2e-6 to 8e-6 after refinement on nearly every free-set re-pass; with a
  // 1e-6 limit those steps fell back to short gradient steps (10591 Newton
  // steps, 10 s). The step is a search direction: the box line search and the
  // outer KKT certificate decide acceptance. At 1e-4, 48 single-lambda wide
  // fused and grid fits went from 158 to 7 s with identical objectives and
  // certificates.
  const double rel = through_A ? 1e-4 : 1e-8;
  // Rounding floor: gf = Cf x is itself computed to about eps ||Cf|| ||x||
  // (x = H0^{-1} r), so no step can be checked more finely than that. Near a
  // stage's solution gf falls to 1e-8 while the residual stays at about 3e-12,
  // which rejected one step in five on genMCP denoising stages and sent them
  // to a factorization that fills on Erdos-Renyi graphs.
  double cnorm2 = 0.0;
  {
    VectorXd deg = graph.dvec;
    const auto& ea = graph.ea;
    const auto& eb = graph.eb;
    const auto& c2 = graph.c2;
    for (std::size_t e = 0; e < ea.size(); ++e) { deg(ea[e]) += c2[e]; deg(eb[e]) += c2[e]; }
    cnorm2 = 2.0 * (p ? deg.maxCoeff() : 0.0);   // Gershgorin bound on ||Cf'Cf||
  }
  VectorXd xr;
  if (!current) {
    xr.resize(p);
    if (AtA || through_A || centered) xr = (*H0solve)(r);
    else for (int j = 0; j < p; ++j) xr(j) = r(j) / h(j);
  }
  const double floor_abs = 1e-12 * std::sqrt(cnorm2) * (current ? current->norm() : xr.norm());
  VectorXd dz;
  if (!solve(r, dz)) return false;
  VectorXd v = ctimes(dz);
  double res = residual_norm(v);
  // Iterative refinement in the original structure: the residual is
  // Cf H0^{-1} (r - v), a right-hand side of the same form, so the same
  // solve gives the correction. Needed when gf is small next to r~ (wide
  // fits near the path head, nearly every edge free: residuals of 1e-4 to
  // 1e-3 before refinement).
  for (int pass = 0; pass < 3 && dz.allFinite() &&
       !(res <= rel * gf.norm() + 1e-9 * dz.norm() + floor_abs + 1e-300); ++pass) {
    VectorXd corr;
    if (!solve(VectorXd(r - v), corr)) break;
    dz += corr;
    v = ctimes(dz);
    res = residual_norm(v);
  }
  if (!dz.allFinite() || !(res <= rel * gf.norm() + 1e-9 * dz.norm() + floor_abs + 1e-300)) {
    if (std::getenv("SSNAL_GRAPH_NEWTON_TRACE"))
      REprintf("graph_newton reject: nf=%d cu=%d |res|/|gf|=%.2e |gf|=%.2e |dz|=%.2e min c2=%.2e\n",
               nf, cu, res / gf.norm(), gf.norm(), dz.norm(),
               graph.c2.empty() ? 0.0 : *std::min_element(graph.c2.begin(), graph.c2.end()));
    diag_work(Work::genlasso_graph_newton_rejected);
    return false;
  }
  dzf = dz;
  diag_work(Work::genlasso_graph_newton_accepted);
  return true;
}
#endif

}  // namespace sparsenal
#endif
