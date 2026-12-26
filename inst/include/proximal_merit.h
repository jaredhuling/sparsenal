#ifndef SPARSENAL_PROXIMAL_MERIT_H
#define SPARSENAL_PROXIMAL_MERIT_H
#include "sparsenal_types.h"

namespace sparsenal {
// With v=x-sigma*A^T*y and z a GLOBAL minimizer of
// P(z)+||z-v||^2/(2*sigma), this is
//   (P + ||.||^2/(2*sigma))^*(v/sigma) - ||x||^2/(2*sigma).
// Hence phi(y)=||y||^2/2+b^T*y+this term has gradient y+b-A*z
// wherever that global minimizer is unique. At switching points phi remains
// continuous but need not be differentiable. This identity does not supply a
// nonconvex outer-ALM convergence theorem or multivariate global optimality.
template <typename Penalty>
double proximal_merit_term(const VectorXd& x, const VectorXd& v,
                          const VectorXd& z, double lambda, double sigma,
                          const Penalty& pen) {
  if constexpr (Penalty::is_one_homogeneous()) {
    // Preserve the existing L1 arithmetic exactly. Euler's identity cancels
    // the penalty/conjugate term only for these homogeneous policies.
    return -(1.0/sigma)*x.dot(x-z)+(1.0/(2.0*sigma))*(x-z).squaredNorm();
  } else {
    // Expanded around x to avoid subtracting ||z||^2 and ||x||^2 directly.
    const VectorXd delta=z-x;
    return (x.dot(delta)+0.5*delta.squaredNorm()+(v-z).dot(z))/sigma
           -pen.value(z,lambda);
  }
}
} // namespace sparsenal
#endif
