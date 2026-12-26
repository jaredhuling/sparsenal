# sparsenal 0.0.1

First release.

* `sparsenal()` fits solution paths of penalized regression models for Gaussian, binomial, Poisson, negative binomial, Gamma,
  inverse Gaussian, Tweedie, multi-response Gaussian and censored (Cox) responses.

* The penalties select individual predictors, select groups of predictors, which may overlap, or fuse coefficients that are
  neighbors in time, in space or on a graph. They include the lasso, elastic net, spike-and-slab lasso, group lasso, sparse
  group lasso, fused lasso and trend filtering, and nonconvex versions based on the minimax concave penalty (MCP) and TWIN.

* Several penalties can be combined in one model through a formula, as in `y ~ fuse(age) + group(splines::bs(dose)) + sex`.

* `cv.sparsenal()` chooses the tuning parameter by cross-validation.

* `infer()` computes confidence intervals and p-values that account for the selection of the model.

* `fit_additive()` fits sparse additive models with smooth effects, `fit_robust()` and `cv_robust()` fit models with Huber
  loss for responses with outliers, and `fit_sharing()` fits linear models whose effects are shared across subpopulations.

* The optimality conditions are checked for each solution, and `sparsenal_diagnostics()` reports the results.

* `sparsenal_capabilities()` lists the available combinations of penalty, response and link.
