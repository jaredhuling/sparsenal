#ifndef SPARSENAL_PENALTY_STATIONARITY_H
#define SPARSENAL_PENALTY_STATIONARITY_H

#include "penalty_ssl.h"
#include "penalty_mcp.h"

namespace sparsenal {

// Preserve each existing policy's arithmetic. SSL needs its first-order map:
// a global unit-step nonconvex prox need not fix even a strict local minimum.
template <typename Penalty>
inline VectorXd original_stationarity_map(const VectorXd& x,
    const VectorXd& grad, double lambda, const Penalty& pen) {
  KernelFrame profile(Kernel::certificate);
  return x-pen.prox(x-grad,lambda,1.0);
}

inline VectorXd original_stationarity_map(const VectorXd& x,
    const VectorXd& grad, double lambda, const SSLPenalty& pen) {
  KernelFrame profile(Kernel::certificate);
  (void)lambda;
  return pen.stationarity_map(x,grad);
}

inline VectorXd original_stationarity_map(const VectorXd& x,
    const VectorXd& grad, double lambda, const MCPPenalty& pen) {
  KernelFrame profile(Kernel::certificate);
  return pen.stationarity_map(x,grad,lambda);
}

template <typename Penalty>
inline double proximal_sigma_limit(const Penalty& pen, double requested) {
  (void)pen;
  return requested;
}

inline double proximal_sigma_limit(const SSLPenalty& pen, double requested) {
  return pen.prox_sigma_limit(requested);
}

template <typename Penalty>
inline double bounded_proximal_sigma(const Penalty& pen, double sigma, double cap) {
  (void)pen; (void)cap;
  return sigma;
}

inline double bounded_proximal_sigma(const SSLPenalty& pen, double sigma, double cap) {
  (void)pen;
  return std::min(sigma,cap);
}

}  // namespace sparsenal
#endif
