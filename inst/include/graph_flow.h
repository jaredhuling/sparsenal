#ifndef SPARSENAL_GRAPH_FLOW_H
#define SPARSENAL_GRAPH_FLOW_H
// Maximum flow on undirected weighted graphs, and the feasible generalized-lasso
// duals it gives on graph rows.
//
// For incidence rows c_e (e_a - e_b), D'z = h with |z_e| <= lam asks for a
// flow f_e = c_e z_e (from a to b when positive) with |f_e| <= lam |c_e| and
// net outflow h_i at every vertex i. Such a flow exists iff a maximum flow
// from a source (edges to i with capacity max(h_i, 0)) to a sink (edges from i
// with capacity max(-h_i, 0)) saturates the source, with each graph edge
// given capacity lam |c_e| in both directions (Gale's feasibility theorem).
// The active-set solver (face_solver.h), the path head (utilities.cpp) and the
// graph polish (genlasso_polish.h) use this: the minimum-norm least-squares
// duals can leave the box when feasible duals exist (at the path head, the
// margin is 0.5 percent).
#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace sparsenal {

// Duals z (one per edge) with D'z = h, |z_e| <= lam, for edges
// (ea[k], eb[k]) with coefficient ec[k] (row ec[k] (e_a - e_b)). Returns
// false when no such z exists (up to a relative deficit, 1e-10 by default).
//
// The search starts from the flow f_e = c_e z_e of `start` (duals within the
// bounds; zero without it) and routes the remaining demand r = h - D'z from
// the vertices with r > 0 to those with r < 0 in the residual graph. For a
// vertex set S, r(S) minus the residual capacity leaving S equals h(S) minus
// the capacity leaving S for every start. Feasibility, the minimum cut and
// `source_side` (vertices reachable from unmet supply, the smallest minimum
// cut) therefore do not depend on the start, only the work does.
bool graph_flow_duals(int p, const std::vector<int>& ea, const std::vector<int>& eb,
                             const std::vector<double>& ec, const VectorXd& h, double lam,
                             VectorXd& z, std::vector<char>* source_side = nullptr, double deficit = 1e-10,
                             const VectorXd* start = nullptr);
#ifdef SPARSENAL_DEFINE_GRAPH
bool graph_flow_duals(int p, const std::vector<int>& ea, const std::vector<int>& eb,
                             const std::vector<double>& ec, const VectorXd& h, double lam,
                             VectorXd& z, std::vector<char>* source_side, double deficit,
                             const VectorXd* start) {
  struct Arc { int to, rev; double res; };        // residual capacity
  const int ne = (int)ea.size();
  std::vector<int> first(p + 1, 0), slot(ne), other(ne);
  double cmax = 0.0;
  for (int e = 0; e < ne; ++e) {
    ++first[ea[e] + 1]; ++first[eb[e] + 1];
    cmax = std::max(cmax, std::abs(ec[e]));
  }
  for (int i = 0; i < p; ++i) first[i + 1] += first[i];
  std::vector<int> at(first.begin(), first.end() - 1);
  std::vector<Arc> arc(2 * (std::size_t)ne);
  VectorXd need = h;                              // demand not yet met
  for (int e = 0; e < ne; ++e) {
    const double cap = lam * std::abs(ec[e]);
    double f = 0.0;
    if (start) {
      f = std::min(std::max(ec[e] * (*start)(e), -cap), cap);
      if (std::isnan(f)) f = 0.0;
      need(ea[e]) -= f; need(eb[e]) += f;
    }
    slot[e] = at[ea[e]]++; other[e] = at[eb[e]]++;
    arc[slot[e]] = Arc{eb[e], other[e], cap - f};
    arc[other[e]] = Arc{ea[e], slot[e], cap + f};
  }
  const double scale = h.cwiseAbs().sum(), eps = 1e-15 * (scale + lam * cmax);
  // Phases as in Dinic's algorithm. Every sink reached by the search is served
  // along paths with the fewest edges, not only the nearest ones.
  std::vector<int> level(p), it(p), queue, path;
  queue.reserve(p);
  for (;;) {
    std::fill(level.begin(), level.end(), -1);
    queue.clear();
    for (int i = 0; i < p; ++i) if (need(i) > eps) { level[i] = 0; queue.push_back(i); }
    const std::size_t sources = queue.size();
    bool any = false;
    for (std::size_t k = 0; k < queue.size(); ++k) {
      const int u = queue[k];
      if (need(u) < -eps) any = true;
      for (int a = first[u]; a < first[u + 1]; ++a)
        if (arc[a].res > eps && level[arc[a].to] < 0) { level[arc[a].to] = level[u] + 1; queue.push_back(arc[a].to); }
    }
    if (!any) break;
    std::copy(first.begin(), first.end() - 1, it.begin());
    for (std::size_t k = 0; k < sources; ++k) {
      const int s = queue[k];
      path.clear();
      int u = s;
      while (need(s) > eps) {
        if (need(u) < -eps) {
          double f = std::min(need(s), -need(u));
          for (int a : path) f = std::min(f, arc[a].res);
          need(s) -= f; need(u) += f;
          std::size_t keep = path.size();
          for (std::size_t i = path.size(); i-- > 0;) {
            Arc& a = arc[path[i]];
            a.res -= f; arc[a.rev].res += f;
            if (!(a.res > eps)) keep = i;
          }
          if (keep < path.size()) { u = arc[arc[path[keep]].rev].to; path.resize(keep); }
          continue;
        }
        int& a = it[u];
        while (a < first[u + 1] && !(arc[a].res > eps && level[arc[a].to] == level[u] + 1)) ++a;
        if (a < first[u + 1]) { path.push_back(a); u = arc[a].to; continue; }
        level[u] = -1;                            // dead end
        if (path.empty()) break;
        u = arc[arc[path.back()].rev].to;
        path.pop_back();
        ++it[u];
      }
    }
  }
  if (source_side) {
    source_side->assign(p, 0);
    for (int i = 0; i < p; ++i) (*source_side)[i] = level[i] >= 0;
  }
  double unmet = 0.0;
  for (int i = 0; i < p; ++i) unmet += std::max(need(i), 0.0);
  z.resize(ne);
  for (int e = 0; e < ne; ++e) z(e) = std::min(std::max((lam * std::abs(ec[e]) - arc[slot[e]].res) / ec[e], -lam), lam);
  return unmet <= deficit * (1.0 + scale);
}
#endif

}  // namespace sparsenal
#endif
