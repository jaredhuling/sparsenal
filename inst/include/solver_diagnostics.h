#ifndef SPARSENAL_SOLVER_DIAGNOSTICS_H
#define SPARSENAL_SOLVER_DIAGNOSTICS_H

#include <Rcpp.h>
#include "kernel_profile.h"
#include "alloc_release.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sparsenal {

// Observational only: no solver reads these counters to choose an iterate.
// Each exported path owns a session. Nested solves charge all attempted work
// to the active lambda, including work whose candidate is later discarded.
enum class Work {
  ssnal_outer, newton_inner, glm_outer, admm_iterations, cd_sweeps,
  fista_iterations, cg_iterations, sieve_rounds, lla_stages, theta_updates,
  direct_mcp_iterations, theta_inner_iterations,
  cold_restart_attempted, cold_restart_accepted, line_search_exhausted,
  dense_fallback, gram_prefix_rejected, backward_refinement,
  original_problem_polish, majorizer_rejected, sgl_identity_system, cd_path_rejected, genlasso_gram_cache_hit, genlasso_gram_complement, genlasso_gram_guard_fallback, genlasso_component_attempted, genlasso_component_accepted, genlasso_component_cost_skipped, genlasso_component_active_skipped, genlasso_component_factor_failed, genlasso_component_cg_exhausted, genlasso_component_guard_failed, genlasso_coefficient_attempted, genlasso_coefficient_accepted, genlasso_coefficient_rejected, genlasso_operator_attempted, genlasso_operator_accepted, genlasso_operator_exhausted, genlasso_gradient_fallback, genlasso_schur_operator_attempted, genlasso_schur_operator_accepted, genlasso_schur_factor_failed, genlasso_schur_cg_exhausted, genlasso_schur_guard_failed, genlasso_schur_preconditioner, genlasso_schur_preconditioner_failed, genlasso_schur_graph_preconditioner, genlasso_schur_graph_skipped, twin_jump_attempted, twin_jump_accepted, twin_true_cd_polish, genlasso_freeset_repass, genlasso_graph_pcg_accepted, genlasso_graph_pcg_failed, genmcp_jump_attempted, genmcp_jump_accepted, genlasso_graph_newton_accepted, genlasso_graph_newton_rejected, groupfused_tangent_newton_accepted, groupfused_tangent_newton_rejected, mcp_newton_attempted, mcp_newton_accepted, mcp_newton_truncated, groupfused_selection_attempted, groupfused_selection_accepted, groupfused_selection_rejected, groupfused_active_correction, sgl_newton_attempted, sgl_newton_accepted, groupmcp_local_attempted, groupmcp_local_newton, groupmcp_local_proxgrad, cd_sweep_cap, fused1d_polish_skipped, groupfused_woodbury_accepted, groupfused_woodbury_fallback, factor_carried, factor_repaired, factor_refactored, factor_carry_rejected, gf_h0_cache_hit, gf_h0_cache_miss, glm_window_gram_built, glm_window_gram_reused, glm_newton_factor_reused, glm_window_gram_stale_read, glm_window_gram_check_failed, glm_accept_fresh_held, group_newton_cache_hit, group_newton_cache_rebuilt, cd_gradient_reused, work_buffer_grows, glm_newton_factor_repaired, glm_newton_factor_refactored, glm_newton_factor_drift, twin_newton_attempted, twin_newton_accepted, twin_newton_truncated,
  signed_newton_steps, signed_newton_accepted, signed_newton_rejected, signed_factor_reused, signed_factor_built, glm_restricted_gram, sgl_gradient_reused, cd_pair_updates, count
};
enum class Algorithm {
  ssnal_dual, ssnal_gram, genlasso_z, genlasso_y, sparse_z,
  groupfused_z, groupfused_y, sgl_ssnal, irls, direct_glm,
  domain_admm, coordinate_descent, block_cd, fista, adaptive_sieving, lla, direct_mcp, genlasso_coefficient, genlasso_operator, genlasso_schur_operator, genlasso_predictor, groupfused_beta, fused1d_exact, trend_exact, graph_exact, twin_sequence,
  signed_newton, active_newton, count
};
constexpr std::size_t work_count = static_cast<std::size_t>(Work::count);
struct DiagnosticRecord {
  std::array<double,work_count> work{};
  std::uint64_t algorithms = 0;
};
struct DiagnosticSession;
inline thread_local DiagnosticSession* diagnostic_session = nullptr;

struct DiagnosticSession {
  KernelProfileSession kernel_profile;
  std::vector<DiagnosticRecord> points;
  int point = -1;
  DiagnosticSession* previous;
  explicit DiagnosticSession(int n) : points(n), previous(diagnostic_session) {
    diagnostic_session = this;
  }
  // The outermost session's end checks the allocator cache (alloc_release.h).
  ~DiagnosticSession() {
    diagnostic_session = previous;
    if (!previous) release_allocator_cache();
  }
  DiagnosticSession(const DiagnosticSession&) = delete;
  DiagnosticSession& operator=(const DiagnosticSession&) = delete;
  Rcpp::DataFrame to_R(int n) const;
};
#ifdef SPARSENAL_DEFINE_CHOL
Rcpp::DataFrame DiagnosticSession::to_R(int n) const {
  static const char* names[] = {
    "ssnal_outer", "newton_inner", "glm_outer", "admm_iterations", "cd_sweeps",
    "fista_iterations", "cg_iterations", "sieve_rounds", "lla_stages", "theta_updates",
    "direct_mcp_iterations", "theta_inner_iterations",
    "cold_restart_attempted", "cold_restart_accepted", "line_search_exhausted",
    "dense_fallback", "gram_prefix_rejected", "backward_refinement",
    "original_problem_polish", "majorizer_rejected", "sgl_identity_system", "cd_path_rejected", "genlasso_gram_cache_hit", "genlasso_gram_complement", "genlasso_gram_guard_fallback", "genlasso_component_attempted", "genlasso_component_accepted", "genlasso_component_cost_skipped", "genlasso_component_active_skipped", "genlasso_component_factor_failed", "genlasso_component_cg_exhausted", "genlasso_component_guard_failed", "genlasso_coefficient_attempted", "genlasso_coefficient_accepted", "genlasso_coefficient_rejected", "genlasso_operator_attempted", "genlasso_operator_accepted", "genlasso_operator_exhausted", "genlasso_gradient_fallback", "genlasso_schur_operator_attempted", "genlasso_schur_operator_accepted", "genlasso_schur_factor_failed", "genlasso_schur_cg_exhausted", "genlasso_schur_guard_failed", "genlasso_schur_preconditioner", "genlasso_schur_preconditioner_failed", "genlasso_schur_graph_preconditioner", "genlasso_schur_graph_skipped", "twin_jump_attempted", "twin_jump_accepted", "twin_true_cd_polish", "genlasso_freeset_repass", "genlasso_graph_pcg_accepted", "genlasso_graph_pcg_failed", "genmcp_jump_attempted", "genmcp_jump_accepted", "genlasso_graph_newton_accepted", "genlasso_graph_newton_rejected", "groupfused_tangent_newton_accepted", "groupfused_tangent_newton_rejected", "mcp_newton_attempted", "mcp_newton_accepted", "mcp_newton_truncated", "groupfused_selection_attempted", "groupfused_selection_accepted", "groupfused_selection_rejected", "groupfused_active_correction", "sgl_newton_attempted", "sgl_newton_accepted", "groupmcp_local_attempted", "groupmcp_local_newton", "groupmcp_local_proxgrad", "cd_sweep_cap", "fused1d_polish_skipped", "groupfused_woodbury_accepted", "groupfused_woodbury_fallback", "factor_carried", "factor_repaired", "factor_refactored", "factor_carry_rejected", "gf_h0_cache_hit", "gf_h0_cache_miss", "glm_window_gram_built", "glm_window_gram_reused", "glm_newton_factor_reused", "glm_window_gram_stale_read", "glm_window_gram_check_failed", "glm_accept_fresh_held", "group_newton_cache_hit", "group_newton_cache_rebuilt", "cd_gradient_reused", "work_buffer_grows", "glm_newton_factor_repaired", "glm_newton_factor_refactored", "glm_newton_factor_drift", "twin_newton_attempted", "twin_newton_accepted", "twin_newton_truncated",
    "signed_newton_steps", "signed_newton_accepted", "signed_newton_rejected", "signed_factor_reused", "signed_factor_built", "glm_restricted_gram", "sgl_gradient_reused", "cd_pair_updates"
  };
  static const char* algorithms[] = {
    "ssnal-dual", "ssnal-gram", "genlasso-z", "genlasso-y", "sparse-z",
    "groupfused-z", "groupfused-y", "sgl-ssnal", "irls", "direct-glm",
    "domain-admm", "coordinate-descent", "block-cd", "fista", "adaptive-sieving", "lla", "direct-mcp", "genlasso-coefficient", "genlasso-operator", "genlasso-schur-operator", "genlasso-predictor", "groupfused-beta", "fused1d-exact", "trend-exact", "graph-exact", "twin-sequence", "signed-newton", "active-set-newton"
  };
  Rcpp::List out(work_count+2);
  Rcpp::CharacterVector columns(work_count+2), routes(n);
  Rcpp::IntegerVector index(n);
  for (int j=0; j<n; ++j) {
    index[j]=j+1;
    std::string route;
    for (std::size_t k=0; k<static_cast<std::size_t>(Algorithm::count); ++k)
      if (points[j].algorithms & (std::uint64_t(1)<<k)) {
        if (!route.empty()) route += "+";
        route += algorithms[k];
      }
    routes[j]=route;
  }
  out[0]=index; columns[0]="point";
  out[1]=routes; columns[1]="algorithms";
  for (std::size_t k=0; k<work_count; ++k) {
    Rcpp::NumericVector values(n);
    for (int j=0; j<n; ++j) values[j]=points[j].work[k];
    out[k+2]=values; columns[k+2]=names[k];
  }
  out.attr("names")=columns;
  out.attr("class")="data.frame";
  out.attr("row.names")=Rcpp::IntegerVector::create(NA_INTEGER,-n);
  return Rcpp::DataFrame(out);
}
#endif
struct DiagnosticPoint {
  DiagnosticSession* session;
  int previous;
  explicit DiagnosticPoint(int j) : session(diagnostic_session), previous(-1) {
    if (session) {
      previous=session->point;
      // One-lambda subpaths (LLA, sieving) inherit the owning path's index.
      if (previous<0) session->point=j;
    }
  }
  // An outermost point's end checks the allocator cache (alloc_release.h).
  ~DiagnosticPoint() {
    if (session) {
      session->point=previous;
      if (previous<0) release_allocator_cache();
    }
  }
};
inline void diag_work(Work key, long count = 1) {
  auto* s=diagnostic_session;
  if (s && s->point>=0 && s->point<static_cast<int>(s->points.size()))
    s->points[s->point].work[static_cast<std::size_t>(key)] += count;
}
inline void diag_algorithm(Algorithm key) {
  auto* s=diagnostic_session;
  if (s && s->point>=0 && s->point<static_cast<int>(s->points.size()))
    s->points[s->point].algorithms |= std::uint64_t(1)<<static_cast<std::size_t>(key);
}
// A path-level storage decision applies to every retained point. It is not an
// iteration and is recorded once per affected point, even if made before j=0.
inline void diag_dense_fallback() {
  auto* s=diagnostic_session;
  if (!s) return;
  if (s->point>=0) diag_work(Work::dense_fallback);
  else for (auto& p:s->points) ++p.work[static_cast<std::size_t>(Work::dense_fallback)];
}
} // namespace sparsenal
#endif
