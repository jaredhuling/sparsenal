#ifndef SPARSENAL_GENLASSO_GRAPH_PCG_H
#define SPARSENAL_GENLASSO_GRAPH_PCG_H
// Weighted graph Laplacian solve that factorizes only when the factor is cheap.
//
// The vertex Laplacians of genlasso_graph_newton.h and of the graph polish
// (genlasso_polish.h) are sparse. On grids and nearest-neighbor graphs their
// sparse LDLT has little fill, but on expander-like graphs (Erdos-Renyi, and
// the early, nearly complete free sets of preferential-attachment graphs) the
// factor fills to about q^2 entries: a single factorization took about 100 s
// at p = 1e4 (October 2026 profile). The symbolic analysis of the
// factorization gives the column counts c_k of the factor before any numeric
// work, and sum_k c_k^2 is its flop count. Above a threshold the system is
// solved by projected conjugate gradients instead (graph_laplacian_solve),
// whose iterations cost O(nnz) each and, on these well-connected graphs,
// number in the hundreds.
#include "sparsenal_types.h"
#include "solver_diagnostics.h"
#include <Eigen/SparseCholesky>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

namespace sparsenal {

// SSNAL_GRAPH_PCG=0/1 forces the factorization / CG for A/B measurement.
inline int graph_pcg_forced() {
  if (const char* e = std::getenv("SSNAL_GRAPH_PCG")) {
    if (e[0] == '0') return 0;
    if (e[0] == '1') return 1;
  }
  return -1;
}

inline double graph_pcg_flops_threshold() {
  if (const char* e = std::getenv("SSNAL_GRAPH_PCG_FLOPS")) {
    const double v = std::atof(e);
    if (v > 0.0) return v;
  }
  return 1e8;
}

// Exposes the off-diagonal column counts of the LDL' factor from the symbolic
// analysis, as differences of the column pointers of the factor (the storage of
// the counts themselves differs between Eigen 3.4 and 5).
template <typename Solver>
struct FillProbeT : Solver {
  double flops() const {
    double f = 0.0;
    const auto* outer = this->m_matrix.outerIndexPtr();
    for (Eigen::Index k = 0; k < this->m_matrix.outerSize(); ++k) {
      const double c = double(outer[k + 1] - outer[k]);
      f += c * c;
    }
    return f;
  }
};
using LdltFillProbe = FillProbeT<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>;
// LDLT of a matrix already in elimination order, read in place (its upper
// triangle). Eigen 3.4 recognizes the natural ordering only for
// NaturalOrdering<Eigen::Index>, which does not match int storage, and
// otherwise copies the matrix twice per symbolic analysis; the preordered
// steps are called directly instead, with no permutation.
struct LdltFixedOrder : FillProbeT<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>,
    Eigen::Upper, Eigen::NaturalOrdering<int>>> {
  void analyze_inplace(const Eigen::SparseMatrix<double>& a) {
    m_P.resize(0); m_Pinv.resize(0);
    analyzePattern_preordered(a, true);
  }
  void factorize_inplace(const Eigen::SparseMatrix<double>& a) {
#if EIGEN_VERSION_AT_LEAST(3, 5, 0)
    factorize_preordered<true, false>(a);
#else
    factorize_preordered<true>(a);
#endif
  }
};

// Optional path-level context for graph_laplacian_solve (GraphSolveScope).
// Each call factors the Laplacian of the current free edges, and on generalized
// MCP paths the calls number in the tens of thousands (33,000 on the county
// graph, p = 3,108), each with a different free-edge set. Before November 2026
// every call computed its own AMD ordering; the ordering and the permuted
// copies it needs took about 35 percent of a county path. With a scope the
// vertices are eliminated in one fixed order, the AMD order of the Laplacian
// of ALL the graph's edges, computed once. The elimination graph of a subgraph
// in a given order is a subgraph of that of the whole graph, so the fixed
// order never fills more than it does on the whole graph; when the whole
// graph's factor is too expensive (graph_pcg_flops_threshold(), expander-like
// graphs) no fixed order is used, and a call whose fixed-order factor would
// exceed the threshold reverts to its own AMD order and the CG decision as
// before. The scope also keeps the last factored system and reuses its factor
// when the next call has the same matrix (the refinement passes of a graph
// Newton step). A different elimination order changes the solves only by
// rounding.
struct GraphSolveContext {
  int p = 0;
  std::vector<int> order;            // vertices in elimination order (empty: none)
  Eigen::Index q = 0;
  std::vector<int> outer, inner, slots;
  std::vector<double> values;
  std::unique_ptr<LdltFixedOrder> ldlt;
  bool factored = false;
  long fixed_calls = 0, reused = 0, amd_calls = 0;   // SSNAL_GRAPH_SOLVE_TRACE
};
inline thread_local GraphSolveContext* graph_solve_context = nullptr;
// SSNAL_GRAPH_FIXED_ORDER=0 disables the scope (A/B measurement).
inline bool graph_fixed_order_enabled() {
  const char* e = std::getenv("SSNAL_GRAPH_FIXED_ORDER");
  return !(e && e[0] == '0');
}
struct GraphSolveScope {
  GraphSolveContext ctx;
  GraphSolveContext* previous;
  bool active = false;
  // D: rows of the form c (e_a - e_b) define the graph; other rows are ignored.
  explicit GraphSolveScope(const Eigen::SparseMatrix<double>& D);
  ~GraphSolveScope() {
    if (!active) return;
    graph_solve_context = previous;
    if (std::getenv("SSNAL_GRAPH_SOLVE_TRACE"))
      REprintf("graph solve scope: %ld fixed-order solves (%ld reused factors), %ld own-AMD solves\n",
               ctx.fixed_calls, ctx.reused, ctx.amd_calls);
  }
  GraphSolveScope(const GraphSolveScope&) = delete;
  GraphSolveScope& operator=(const GraphSolveScope&) = delete;
};
#ifdef SPARSENAL_DEFINE_GRAPH
GraphSolveScope::GraphSolveScope(const Eigen::SparseMatrix<double>& D) : previous(graph_solve_context) {
  if (!graph_fixed_order_enabled()) return;
  const int p = (int)D.cols(), m = (int)D.rows();
  std::vector<int> cnt(m, 0), ra(m, -1), rb(m, -1);
  for (int k = 0; k < D.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(D, k); it; ++it) {
      if (it.value() == 0.0) continue;
      const int r = (int)it.row();
      if (cnt[r] == 0) ra[r] = (int)it.col(); else if (cnt[r] == 1) rb[r] = (int)it.col();
      ++cnt[r];
    }
  std::vector<Eigen::Triplet<double>> tr;
  tr.reserve(4 * (std::size_t)m + p);
  for (int j = 0; j < p; ++j) tr.emplace_back(j, j, 1.0);
  int edges = 0;
  for (int r = 0; r < m; ++r) {
    if (cnt[r] != 2) continue;
    tr.emplace_back(ra[r], rb[r], -1.0); tr.emplace_back(rb[r], ra[r], -1.0);
    ++edges;
  }
  if (p == 0 || edges == 0) return;
  Eigen::SparseMatrix<double> L(p, p);
  L.setFromTriplets(tr.begin(), tr.end());
  L.makeCompressed();
  Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> perm;
  Eigen::AMDOrdering<int> amd;
  amd(L, perm);           // as in Eigen's Cholesky: perm(k) is the k-th vertex eliminated
  std::vector<int> order(p);
  for (int k = 0; k < p; ++k) order[k] = perm.indices()(k);
  Eigen::SparseMatrix<double> Lp(p, p);
  Lp = L.twistedBy(perm.inverse());
  LdltFixedOrder probe;
  probe.analyze_inplace(Lp);
  if (probe.flops() > graph_pcg_flops_threshold()) return;
  ctx.p = p;
  ctx.order.swap(order);
  graph_solve_context = &ctx;
  active = true;
}
#endif

// Solves L w = h, L = sum_e c2_e (e_a - e_b)(e_a - e_b)' + diag(d) on p
// vertices, d >= 0. label[j] in [0, ncomp) is the connected component of j
// in the edge graph; free_comp[c] = 1 when d vanishes on component c, so that
// its indicator spans null(L) there. h must be consistent (zero sum on every
// free component); w is then determined up to constants on free components.
// Cheap factor: ground the first vertex of each free component (w = 0 there)
// and factorize the remaining positive-definite block. Expensive factor:
// conjugate gradients on L itself, with the iterates and residuals projected
// onto the orthogonal complement of the free-component indicators and a
// projected Jacobi preconditioner. Grounding is avoided there because it
// leaves an eigenvalue of about deg/|component| (the near-constant vector), so
// CG on an expander would crawl, while on the complement the smallest
// eigenvalue is the spectral gap, large for well-connected graphs.
bool graph_laplacian_solve(int p, const std::vector<int>& ea,
    const std::vector<int>& eb, const std::vector<double>& c2, const VectorXd& d,
    const std::vector<int>& label, const std::vector<char>& free_comp, int ncomp,
    const VectorXd& h, VectorXd& w);
#ifdef SPARSENAL_DEFINE_GRAPH
bool graph_laplacian_solve(int p, const std::vector<int>& ea,
    const std::vector<int>& eb, const std::vector<double>& c2, const VectorXd& d,
    const std::vector<int>& label, const std::vector<char>& free_comp, int ncomp,
    const VectorXd& h, VectorXd& w) {
  const int ne = (int)ea.size();
  std::vector<int> csize(ncomp, 0);
  for (int j = 0; j < p; ++j) ++csize[label[j]];
  std::vector<char> grounded(p, 0), seen(ncomp, 0);
  for (int j = 0; j < p; ++j)
    if (free_comp[label[j]] && !seen[label[j]]) { seen[label[j]] = 1; grounded[j] = 1; }
  GraphSolveContext* ctx = graph_solve_context;
  if (ctx && (ctx->p != p || graph_pcg_forced() >= 0)) ctx = nullptr;
  std::vector<int> slot(p, -1);
  int q = 0;
  if (ctx) { for (int j : ctx->order) if (!grounded[j]) slot[j] = q++; }
  else for (int j = 0; j < p; ++j) if (!grounded[j]) slot[j] = q++;
  w = VectorXd::Zero(p);
  if (q == 0) return true;
  std::vector<Eigen::Triplet<double>> tr;
  tr.reserve(4 * ne + p);
  for (int j = 0; j < p; ++j) if (slot[j] >= 0 && d(j) != 0.0) tr.emplace_back(slot[j], slot[j], d(j));
  for (int e = 0; e < ne; ++e) {
    const int u = slot[ea[e]], v = slot[eb[e]];
    if (u >= 0) tr.emplace_back(u, u, c2[e]);
    if (v >= 0) tr.emplace_back(v, v, c2[e]);
    if (u >= 0 && v >= 0) { tr.emplace_back(u, v, -c2[e]); tr.emplace_back(v, u, -c2[e]); }
  }
  Eigen::SparseMatrix<double> Lg(q, q);
  Lg.setFromTriplets(tr.begin(), tr.end());
  Lg.makeCompressed();
  // The factor: fixed order (scope), or this call's own AMD order.
  std::function<VectorXd(const VectorXd&)> fsolve;
  std::function<bool()> fok;
  bool use_cg = false;
  LdltFillProbe own;
  bool fixed = false;
  if (ctx) {
    const Eigen::Index nnz = Lg.nonZeros();
    const bool same = ctx->factored && ctx->q == q && (Eigen::Index)ctx->inner.size() == nnz &&
        std::equal(ctx->outer.begin(), ctx->outer.end(), Lg.outerIndexPtr()) &&
        std::equal(ctx->inner.begin(), ctx->inner.end(), Lg.innerIndexPtr()) &&
        std::equal(ctx->values.begin(), ctx->values.end(), Lg.valuePtr()) &&
        std::equal(ctx->slots.begin(), ctx->slots.end(), slot.begin());
    if (same) {
      fixed = true; ++ctx->reused; ++ctx->fixed_calls;
    } else {
      ctx->factored = false;
      if (!ctx->ldlt) ctx->ldlt.reset(new LdltFixedOrder());
      ctx->ldlt->analyze_inplace(Lg);
      if (ctx->ldlt->flops() <= graph_pcg_flops_threshold()) {
        ctx->ldlt->factorize_inplace(Lg);
        if (ctx->ldlt->info() != Eigen::Success) return false;
        ctx->q = q;
        ctx->outer.assign(Lg.outerIndexPtr(), Lg.outerIndexPtr() + q + 1);
        ctx->inner.assign(Lg.innerIndexPtr(), Lg.innerIndexPtr() + nnz);
        ctx->values.assign(Lg.valuePtr(), Lg.valuePtr() + nnz);
        ctx->slots = slot;
        ctx->factored = true;
        fixed = true; ++ctx->fixed_calls;
      }
    }
    if (fixed) {
      LdltFixedOrder* f = ctx->ldlt.get();
      fsolve = [f](const VectorXd& v) { return VectorXd(f->solve(v)); };
      fok = [f]() { return f->info() == Eigen::Success; };
    } else {
      ++ctx->amd_calls;
    }
  }
  if (!fixed) {
    const int forced = graph_pcg_forced();
    use_cg = forced == 1;
    if (forced < 0) {
      own.analyzePattern(Lg);
      use_cg = own.flops() > graph_pcg_flops_threshold();
    }
    if (!use_cg) {
      if (forced >= 0) own.analyzePattern(Lg);
      own.factorize(Lg);
      if (own.info() != Eigen::Success) return false;
      LdltFillProbe* f = &own;
      fsolve = [f](const VectorXd& v) { return VectorXd(f->solve(v)); };
      fok = [f]() { return f->info() == Eigen::Success; };
    }
  }
  if (!use_cg) {
    VectorXd hq(q);
    for (int j = 0; j < p; ++j) if (slot[j] >= 0) hq(slot[j]) = h(j);
    VectorXd wq = fsolve(hq);
    if (!fok() || !wq.allFinite()) return false;
    // Iterative refinement: weights spanning many orders of magnitude (the
    // genMCP stage weights reach 1e-14) leave the factor's solve well short
    // of the system's attainable accuracy.
    const double hn = hq.norm();
    for (int it = 0; it < 3; ++it) {
      const VectorXd res = hq - Lg * wq;
      if (!(res.norm() > 1e-15 * hn)) break;
      const VectorXd corr = fsolve(res);
      if (!corr.allFinite()) break;
      wq += corr;
    }
    for (int j = 0; j < p; ++j) if (slot[j] >= 0) w(j) = wq(slot[j]);
    return true;
  }
  diag_work(Work::genlasso_graph_pcg_accepted);
  std::vector<double> mean(ncomp);
  auto project = [&](VectorXd& v) {
    std::fill(mean.begin(), mean.end(), 0.0);
    for (int j = 0; j < p; ++j) mean[label[j]] += v(j);
    for (int c = 0; c < ncomp; ++c) mean[c] = free_comp[c] ? mean[c] / csize[c] : 0.0;
    for (int j = 0; j < p; ++j) v(j) -= mean[label[j]];
  };
  VectorXd diagL = d;
  for (int e = 0; e < ne; ++e) { diagL(ea[e]) += c2[e]; diagL(eb[e]) += c2[e]; }
  VectorXd dinv(p);
  for (int j = 0; j < p; ++j) dinv(j) = diagL(j) > 0.0 ? 1.0 / diagL(j) : 0.0;
  auto apply = [&](const VectorXd& v) {
    VectorXd out = d.cwiseProduct(v);
    for (int e = 0; e < ne; ++e) {
      const double t = c2[e] * (v(ea[e]) - v(eb[e]));
      out(ea[e]) += t; out(eb[e]) -= t;
    }
    return out;
  };
  VectorXd r = h;
  project(r); project(r);
  const double bnorm = r.norm();
  if (!(bnorm > 0.0)) return std::isfinite(bnorm);
  const double stop = 1e-10 * bnorm;
  VectorXd z = r.cwiseProduct(dinv); project(z);
  VectorXd dir = z;
  double rz = r.dot(z);
  const int max_it = std::max(1000, 2 * p);
  for (int it = 0; it < max_it; ++it) {
    const VectorXd Ad = apply(dir);
    const double den = dir.dot(Ad);
    if (!std::isfinite(rz) || rz <= 0.0 || !std::isfinite(den) || den <= 0.0) break;
    diag_work(Work::cg_iterations);
    const double alpha = rz / den;
    w += alpha * dir; r -= alpha * Ad;
    project(r);   // rounding leaves null components the operator cannot remove
    if (r.norm() <= stop) return w.allFinite();
    z = r.cwiseProduct(dinv); project(z);
    const double next = r.dot(z);
    dir = z + (next / rz) * dir; rz = next;
  }
  diag_work(Work::genlasso_graph_pcg_failed);
  return false;
}
#endif

}  // namespace sparsenal
#endif
