#ifndef SPARSENAL_GRAPH_FLOW_H
#define SPARSENAL_GRAPH_FLOW_H
// Maximum flow (Dinic) on undirected weighted graphs, and the feasible
// generalized-lasso duals it gives on graph rows.
//
// For incidence rows c_e (e_a - e_b), D'z = h with |z_e| <= lam asks for a
// flow f_e = c_e z_e (from a to b when positive) with |f_e| <= lam |c_e| and
// net outflow h_i at every vertex i. Such a flow exists iff a maximum flow
// from a source (edges to i with capacity max(h_i, 0)) to a sink (edges from i
// with capacity max(-h_i, 0)) saturates the source, with each graph edge
// given capacity lam |c_e| in both directions (Gale's feasibility theorem).
// The path head (utilities.cpp) and the graph polish (genlasso_polish.h) use
// this: the minimum-norm least-squares duals can leave the box when feasible
// duals exist (at the path head, the margin is 0.5 percent).
#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace sparsenal {

struct Dinic {
  struct Edge { int to; double cap; int rev; };
  std::vector<std::vector<Edge>> adj;
  std::vector<int> level, it;
  double eps = 0.0;
  explicit Dinic(int n) : adj(n), level(n), it(n) {}
  void add(int u, int v, double cuv, double cvu) {
    adj[u].push_back({v, cuv, (int)adj[v].size()});
    adj[v].push_back({u, cvu, (int)adj[u].size() - 1});
  }
  bool bfs(int s, int t);
  // Blocking flow by repeated augmenting paths in the level graph, with an
  // explicit stack (no recursion, so long paths cannot overflow the stack).
  double blocking(int s, int t);
  double maxflow(int s, int t);
};
#ifdef SPARSENAL_DEFINE_GRAPH
double Dinic::maxflow(int s, int t) {
  double flow = 0.0;
  while (bfs(s, t)) { std::fill(it.begin(), it.end(), 0); flow += blocking(s, t); }
  return flow;
}
#endif
#ifdef SPARSENAL_DEFINE_GRAPH
double Dinic::blocking(int s, int t) {
  double total = 0.0;
  std::vector<int> path_nodes, path_edges;
  for (;;) {
    path_nodes.assign(1, s); path_edges.clear();
    int u = s;
    while (u != t) {
      int& k = it[u];
      while (k < (int)adj[u].size() &&
             !(adj[u][k].cap > eps && level[adj[u][k].to] == level[u] + 1)) ++k;
      if (k == (int)adj[u].size()) {
        if (u == s) return total;
        level[u] = -1;                       // dead end: prune
        path_nodes.pop_back(); path_edges.pop_back();
        u = path_nodes.back(); ++it[u];
        continue;
      }
      path_edges.push_back(k);
      u = adj[u][k].to; path_nodes.push_back(u);
    }
    double f = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < path_edges.size(); ++i)
      f = std::min(f, adj[path_nodes[i]][path_edges[i]].cap);
    for (std::size_t i = 0; i < path_edges.size(); ++i) {
      Edge& e = adj[path_nodes[i]][path_edges[i]];
      e.cap -= f; adj[e.to][e.rev].cap += f;
    }
    total += f;
  }
}
#endif
#ifdef SPARSENAL_DEFINE_GRAPH
bool Dinic::bfs(int s, int t) {
  std::fill(level.begin(), level.end(), -1);
  std::queue<int> q; level[s] = 0; q.push(s);
  while (!q.empty()) {
    const int u = q.front(); q.pop();
    for (const Edge& e : adj[u])
      if (e.cap > eps && level[e.to] < 0) { level[e.to] = level[u] + 1; q.push(e.to); }
  }
  return level[t] >= 0;
}
#endif


// Duals z (one per edge) with D'z = h, |z_e| <= lam, for edges
// (ea[k], eb[k]) with coefficient ec[k] (row ec[k] (e_a - e_b)). Returns
// false when no such z exists (up to a relative deficit, 1e-10 by default).
bool graph_flow_duals(int p, const std::vector<int>& ea, const std::vector<int>& eb,
                             const std::vector<double>& ec, const VectorXd& h, double lam,
                             VectorXd& z, std::vector<char>* source_side = nullptr, double deficit = 1e-10);
#ifdef SPARSENAL_DEFINE_GRAPH
bool graph_flow_duals(int p, const std::vector<int>& ea, const std::vector<int>& eb,
                             const std::vector<double>& ec, const VectorXd& h, double lam,
                             VectorXd& z, std::vector<char>* source_side, double deficit) {
  const int ne = (int)ea.size(), s = p, t = p + 1;
  double supply = 0.0, scale = 0.0;
  for (int i = 0; i < p; ++i) { if (h(i) > 0.0) supply += h(i); scale += std::abs(h(i)); }
  Dinic net(p + 2);
  double cmax = 0.0;
  for (int e = 0; e < ne; ++e) cmax = std::max(cmax, std::abs(ec[e]));
  net.eps = 1e-15 * (scale + lam * cmax);
  for (int i = 0; i < p; ++i) {
    if (h(i) > 0.0) net.add(s, i, h(i), 0.0);
    else if (h(i) < 0.0) net.add(i, t, -h(i), 0.0);
  }
  std::vector<int> slot(ne);
  for (int e = 0; e < ne; ++e) {
    const double cap = lam * std::abs(ec[e]);
    slot[e] = (int)net.adj[ea[e]].size();
    net.add(ea[e], eb[e], cap, cap);
  }
  const double flow = net.maxflow(s, t);
  if (source_side) {
    // Vertices reachable from the source in the residual graph: the source
    // side of a minimum cut; when the flow is infeasible, edges leaving this
    // set are saturated and are the rows whose dual bound is binding.
    source_side->assign(p, 0);
    std::vector<char> seen(p + 2, 0);
    std::queue<int> q; seen[s] = 1; q.push(s);
    while (!q.empty()) {
      const int u = q.front(); q.pop();
      for (const auto& e : net.adj[u])
        if (e.cap > net.eps && !seen[e.to]) { seen[e.to] = 1; q.push(e.to); }
    }
    for (int i = 0; i < p; ++i) (*source_side)[i] = seen[i];
  }
  if (!(flow >= supply - deficit * (1.0 + scale))) return false;
  z.resize(ne);
  for (int e = 0; e < ne; ++e) {
    const double cap = lam * std::abs(ec[e]);
    // Residual capacity a->b is cap - f_ab + f_ba, so the net flow a->b is
    // cap - residual.
    const double fab = cap - net.adj[ea[e]][slot[e]].cap;
    const double ze = fab / ec[e];
    z(e) = std::min(std::max(ze, -lam), lam);
  }
  return true;
}
#endif

}  // namespace sparsenal
#endif
