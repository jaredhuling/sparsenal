#ifndef SPARSENAL_GLM_PATH_RESUME_H
#define SPARSENAL_GLM_PATH_RESUME_H

#include "sparsenal_types.h"
#include <vector>

namespace sparsenal {

// Resume state. The second pass of a path whose engine stop the
// returned points refuted (.refined_path_stop in R/fit.R) repeats the first
// pass exactly up to the point where the first pass stopped: the iterates do
// not depend on the deviance rules, only the stop does. Instead of re-solving
// that prefix, the R side passes the first pass's state after its last point:
// the coefficients x (the previous lambda's beta; its support is the only
// part of the previous working set that init_set reads), the intercept (as
// a0_init), sigma (as sigma_init), the previous lambda, the number of points
// already solved (the mnlam floor of PathStop) and the ever-active columns
// (pmax). The driver then continues with the same state a full re-solve
// would carry into that point, so the continued points equal the re-solved
// ones. Domain-constrained links are excluded by the caller: their gradient
// carried across lambdas is the loss dual of the last round, not the score.
struct GlmPathResume {
  bool on = false;
  VectorXd x;
  double lambda_prev = -1.0;
  int nsolved = 0;
  std::vector<char> seen;
};

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_PATH_RESUME_H
