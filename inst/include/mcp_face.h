#ifndef SPARSENAL_MCP_FACE_H
#define SPARSENAL_MCP_FACE_H

// Newton steps for 1/2 x'G x - c'x + sum_j MCP(x_j; l_j, gamma) over the
// coefficients that are nonzero at the start.
//
// Each coefficient is concave (0 < |x_j| < gamma l_j) or flat (beyond). For
// given signs and regions the objective is a quadratic with Hessian
// H = G - diag(1/gamma over the concave ones). The set F holds coefficients
// for which H_FF is positive definite, with its Cholesky factor; the set Q the
// others. Two kinds of step are taken, each up to the first coefficient that
// reaches zero or changes region:
//  1. the Newton step for F, with Q fixed;
//  2. when F is stationary, for q in Q with s = H_qq - H_qF H_FF^{-1} H_Fq <= 0,
//     the direction (-H_FF^{-1} H_Fq, 1) with the sign that does not increase
//     the objective. The objective along it is -|r_q| t + s t^2 / 2, r_q the
//     negative derivative, so it decreases until a coefficient changes region.
// A change of region or a zero changes H by one row or one diagonal entry, and
// the factor is updated. It is kept between calls, for the next values of
// lambda. The objective decreases in every step, and the result is accepted
// only if it is lower than at the start.

#include "chol_update.h"

namespace sparsenal {

inline double mcp_penalty_scalar(double t, double l, double gamma);   // glm_cd_inner.h

// SSNAL_MCP_FACE=0 restores Newton steps with a new factorization for each
// change (mcp_active_newton); read per call.
inline bool mcp_face_enabled() { const char* e = std::getenv("SSNAL_MCP_FACE"); return !(e && std::atoi(e) == 0); }

class McpFace {
 public:
  // c is the score A'b - G x at x; both are updated. Returns true when x moved.
  template <class Lam>
  bool run(const MatrixXd& G, const Lam& lam, double gamma, VectorXd& x, VectorXd& c, int max_steps) {
    const int p = x.size();
    reg.assign(p, 0); sg.assign(p, 0); l.resize(p); r.resize(p); cur = x; g = gamma; pend.clear();
    std::vector<int> A;
    for (int j = 0; j < p; ++j) if (x(j) != 0.0) {
      A.push_back(j); l(j) = lam(j); sg[j] = x(j) > 0 ? 1 : -1;
      reg[j] = l(j) > 0.0 && std::abs(x(j)) < g * l(j) ? 1 : 2;
      r(j) = c(j) - slope(j);
    }
    if (A.empty()) return false;
    if (!start(G, A)) { F.reset(); return false; }
    const double small = 1e-13 * (1.0 + c.cwiseAbs().maxCoeff());
    std::vector<char> idle(p, 0);
    for (int it = 0; it < max_steps; ++it) {
      const std::vector<int> S = F.sorted_set(); const int k = S.size();
      VectorXd rs(k); double rmax = 0;
      for (int a = 0; a < k; ++a) { rs(a) = r(S[a]); rmax = std::max(rmax, std::abs(rs(a))); }
      if (rmax > small) {
        const VectorXd d = F.solve_sorted(rs);
        if (!d.allFinite()) { F.reset(); return false; }
        double t = 1.0; int block = -1, to = 0;
        for (int a = 0; a < k; ++a) limit(S[a], d(a), t, block, to);
        for (int a = 0; a < k; ++a) { cur(S[a]) += t * d(a); r(S[a]) = block < 0 ? 0.0 : (1 - t) * rs(a); }
        for (int q : pend) r(q) -= t * cross(G, q, S, d);
        if (block >= 0 && !change(G, block, to)) { F.reset(); return false; }
        continue;
      }
      int q = -1;
      for (int j : pend) if (!idle[j]) { q = j; break; }
      if (q < 0) break;
      VectorXd h(k); for (int a = 0; a < k; ++a) h(a) = G(S[a], q);
      const VectorXd w = k ? F.solve_sorted(h) : VectorXd();
      const double s = G(q, q) + diag(q) - (k ? h.dot(w) : 0.0);
      if (s > floor_ * G(q, q)) { remove(q); if (!F.append(G, q, diag(q))) { F.reset(); return false; } continue; }
      if (std::abs(r(q)) <= small && s > -floor_ * G(q, q)) { idle[q] = 1; continue; }
      const double dir = r(q) != 0.0 ? (r(q) > 0 ? 1.0 : -1.0) : sg[q];
      double t = std::numeric_limits<double>::infinity(); int block = -1, to = 0;
      const VectorXd d = -dir * w;
      for (int a = 0; a < k; ++a) limit(S[a], d(a), t, block, to);
      limit(q, dir, t, block, to);
      if (block < 0) { idle[q] = 1; continue; }
      for (int a = 0; a < k; ++a) cur(S[a]) += t * d(a);
      cur(q) += t * dir;
      for (int o : pend) if (o != q) r(o) -= t * (cross(G, o, S, d) + dir * G(o, q));
      r(q) -= t * dir * s;
      if (!change(G, block, to)) { F.reset(); return false; }
    }
    // Accept only a decrease.
    VectorXd Gd = VectorXd::Zero(p); double dc = 0, dP = 0;
    for (int j : A) { const double e = cur(j) - x(j); if (e != 0.0) { Gd.noalias() += e * G.col(j); dc += e * c(j); }
      dP += mcp_penalty_scalar(cur(j), l(j), g) - mcp_penalty_scalar(x(j), l(j), g); }
    double quad = 0; for (int j : A) quad += (cur(j) - x(j)) * Gd(j);
    const double change_f = 0.5 * quad - dc + dP;
    if (!(change_f < 0.0) || !std::isfinite(change_f)) return false;
    x = cur; c -= Gd;
    return true;
  }

 private:
  static constexpr double floor_ = 1e-10;       // smallest relative pivot
  CholFactor F; double g = 0;
  std::vector<char> reg; std::vector<signed char> sg; std::vector<int> pend;
  VectorXd l, r, cur;
  double diag(int j) const { return reg[j] == 1 ? -1.0 / g : 0.0; }
  double slope(int j) const { return reg[j] == 1 ? sg[j] * (l(j) - std::abs(cur(j)) / g) : 0.0; }
  double cross(const MatrixXd& G, int q, const std::vector<int>& S, const VectorXd& d) const {
    const double* col = G.data() + (std::size_t)q * G.rows(); double s = 0;
    for (int a = 0; a < (int)S.size(); ++a) s += col[S[a]] * d(a);
    return s;
  }
  // Shortens t to the first change of coefficient j along direction d.
  void limit(int j, double d, double& t, int& block, int& to) const {
    if (!(l(j) > 0.0) || d == 0.0) return;
    const double v = sg[j] * cur(j), m = sg[j] * d, knot = g * l(j);
    double u; int next;
    if (m < 0) { if (reg[j] == 2) { u = (v - knot) / -m; next = 1; } else { u = v / -m; next = 0; } }
    else { if (reg[j] == 2) return; u = (knot - v) / m; next = 2; }
    if (u < 0) u = 0;
    if (u < t) { t = u; block = j; to = next; }
  }
  void remove(int q) { pend.erase(std::find(pend.begin(), pend.end(), q)); }
  bool enter(const MatrixXd& G, int j) {
    const std::vector<int>& S = F.sorted_set(); const int k = S.size();
    double s = G(j, j) + diag(j);
    if (k) { VectorXd h(k); for (int a = 0; a < k; ++a) h(a) = G(S[a], j); s -= h.dot(F.solve_sorted(h)); }
    if (s > floor_ * G(j, j)) return F.append(G, j, diag(j));
    pend.push_back(j); return true;
  }
  bool change(const MatrixXd& G, int j, int to) {
    const bool pending = std::find(pend.begin(), pend.end(), j) != pend.end();
    if (to == 0) { cur(j) = 0.0; reg[j] = 0; r(j) = 0; if (pending) { remove(j); return true; } return F.drop(j); }
    cur(j) = sg[j] * g * l(j); reg[j] = to;
    if (pending) return true;                   // its curvature is computed again
    return F.drop(j) && enter(G, j);
  }
  bool start(const MatrixXd& G, const std::vector<int>& A) {
    const int k = A.size();
    if (F.valid() && F.repairs_since_factor() < 2 * k + 16) {
      std::vector<int> out, in; const std::vector<int> S = F.sorted_set();
      std::vector<char> has(reg.size(), 0); const VectorXd& dd = F.dadd();
      for (int j : S) has[j] = 1;
      for (int j : S) if (!reg[j]) { out.push_back(j); has[j] = 0; }
      const std::vector<int>& pos = F.order();
      for (int a = 0; a < (int)pos.size(); ++a) if (reg[pos[a]] && dd(a) != diag(pos[a])) { out.push_back(pos[a]); has[pos[a]] = 0; }
      for (int j : A) if (!has[j]) in.push_back(j);
      if ((int)(out.size() + in.size()) <= std::max(8, k / 6)) {
        for (int j : out) if (!F.drop(j)) return false;
        for (int j : in) if (!enter(G, j)) return false;
        return true;
      }
    }
    VectorXd dd(k); for (int a = 0; a < k; ++a) dd(a) = diag(A[a]);
    if (F.factorize(G, A, 0.0, dd) && good()) return true;
    std::vector<int> flat, rest; for (int j : A) (reg[j] == 2 ? flat : rest).push_back(j);
    if (flat.empty() || !F.factorize(G, flat, 0.0, VectorXd::Zero(flat.size())) || !good()) {
      F.factorize(G, std::vector<int>(), 0.0, VectorXd());
      if (!F.valid()) return false;
      rest = flat; for (int j : A) if (reg[j] == 1) rest.push_back(j);
    }
    for (int j : rest) if (!enter(G, j)) return false;
    return true;
  }
  bool good() const { const VectorXd d = F.factor_diagonal(); return d.size() && d.minCoeff() * d.minCoeff() > floor_ * d.maxCoeff() * d.maxCoeff(); }
};

}  // namespace sparsenal
#endif
