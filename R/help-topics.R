# Documentation of topics that concern several functions.

#' Penalties
#'
#' The penalties of [sparsenal()] and [cv.sparsenal()], their formulas, and the
#' arguments that each of them uses.
#'
#' The name of the penalty is combined with `groups` or `d.groups`. The names in
#' the last column select the same model and remain available.
#'
#' | Penalty applies to | Call | Other names |
#' |:--|:--|:--|
#' | coefficients | `"lasso"`, `"mcp"`, `"twin"`, `"ssl"` | `"twin.b"` for `"twin"`; `"twin.a"` |
#' | groups of coefficients | `"lasso"`, `"mcp"`, `"twin"` with `groups` | `"group"` or `"sgl"`, `"groupmcp"`, `"grouptwin.b"`; `"grouptwin.a"` |
#' | rows of `D %*% beta` | `"genlasso"`, `"genmcp"`, `"gentwin"` with `D` | `"gentwin.b"` for `"gentwin"`; `"gentwin.a"` |
#' | groups of rows of `D %*% beta` | the same with `D` and `d.groups` | `"groupfused"`, `"groupfusedmcp"`, `"groupfusedtwin.b"`; `"groupfusedtwin.a"` |
#'
#' The names `"twin.a"`, `"grouptwin.a"`, `"gentwin.a"` and `"groupfusedtwin.a"`
#' select a second TWIN shape, which decreases toward zero for large
#' coefficients, and have no shorter form. Penalties for several sets of columns
#' in one model are described in [penalty_terms] and [formula_terms].
#'
#' @section Arguments by penalty:
#' | Argument | Used by |
#' |:--|:--|
#' | `ridge` | `"lasso"` and `"mcp"` on single coefficients |
#' | `penalty.factor` | all penalties on single coefficients |
#' | `alpha` | `"lasso"` with `groups` (`"sgl"`) |
#' | `gamma` | the MCP penalties and `"genlasso"` |
#' | `tau` | the TWIN penalties |
#' | `group.weights` | penalties with `groups` or `d.groups` |
#' | `d.weights` | penalties on the rows of `D` |
#' | `overlap` | `"group"`, `"sgl"` and `"groupmcp"` with a list of `groups` |
#' | `lambda0`, `lambda1`, `theta` | `"ssl"` |
#'
#' @section Scale of the loss and of the predictors:
#' For penalties on coefficients and on groups of coefficients the loss is half
#' the mean deviance, `(1/(2n)) sum_i (y_i - a0 - x_i'beta)^2` for a Gaussian
#' response, and the predictors are standardized. For penalties on `D` the loss is
#' half the sum of the deviance contributions, the coefficients are on the scale of
#' `x`, and a Gaussian model has no intercept. A value of `lambda` therefore has a
#' different meaning in the two cases, and `D` without one of the penalties
#' `"genlasso"`, `"genmcp"` and `"gentwin"` is an error.
#'
#' Observation `weights` multiply the terms of the loss. For the mean they are
#' rescaled to sum to `n`, and the centering and scaling of `x` are weighted, as in
#' \pkg{glmnet}. For the sum they are used as given, so an integer weight `k` is
#' equivalent to `k` copies of the observation. With `x = NULL` the weights must be
#' positive.
#'
#' @section Formulas:
#' Let `b_j` be the coefficients of the standardized predictors, `beta` those on
#' the scale of `x`, `b_g` the vector of coefficients in group `g`, `w_g` the
#' group weights and `c_i` the weights of the rows of `D`. Without
#' `penalty.factor` and `ridge` the penalties are
#'
#' * `"lasso"`: `lambda sum_j |b_j|`, and with `groups`
#'   `lambda {alpha sum_j |b_j| + (1 - alpha) sum_g w_g ||b_g||_2}`;
#' * `"mcp"`: `sum_j MCP(|b_j|; lambda, gamma)`, where `MCP(t; l, gamma)` is
#'   `l t - t^2 / (2 gamma)` for `t <= gamma l` and `gamma l^2 / 2` for larger `t`,
#'   and with `groups` `sum_g MCP(||b_g||_2; lambda w_g, gamma)`;
#' * `"twin"`: `lambda sum_j rho(|b_j|; tau)`, where `rho` increases from 0 at
#'   zero to 1 at `tau` and then decreases to 1/2, and with `groups`
#'   `lambda sum_g w_g rho(||b_g||_2; tau)`;
#' * `"ssl"`: the spike-and-slab lasso, see [sparsenal_nonconvex];
#' * `"genlasso"`: `lambda {gamma sum_j |beta_j| + sum_i c_i |(D beta)_i|}`, and
#'   with `d.groups` `lambda sum_g w_g ||(D beta)_g||_2`;
#' * `"genmcp"`: `sum_i n_X MCP(|(D beta)_i|; lambda c_i / n_X, gamma)`, and
#'   similarly with `d.groups`;
#' * `"gentwin"`: `lambda sum_i c_i rho(|(D beta)_i|; tau)`, and similarly with
#'   `d.groups`.
#'
#' In `"genmcp"`, `n_X` is the mean over the columns of `x` of
#' `sum_i w_i x_ij^2`, with centered columns when the model has an intercept, and 1
#' for `x = NULL`. The penalty of a difference then has slope `lambda c_i` at zero,
#' as in `"genlasso"`, and it is constant beyond `gamma lambda c_i / n_X`.
#'
#' @section Groups of coefficients:
#' `groups` is a vector of length `p` with the group of each column, or a list of
#' vectors of column numbers, whose groups may overlap. For a list, `overlap`
#' determines the penalty:
#'
#' * `"latent"` (default): each group has its own copy of the shared coefficients,
#'   a coefficient is the sum of its copies, and the penalty applies to the copies
#'   (Jacob, Obozinski and Vert, 2009). The selected coefficients form a union of
#'   groups. Columns in no group are left out of the model, with a warning. With
#'   `alpha > 0` the absolute values are also those of the copies.
#' * `"direct"`: the penalty `lambda sum_g w_g ||b_g||_2`, or its MCP form, applies
#'   to the coefficients themselves, and those that are zero form a union of groups
#'   (Jenatton, Audibert and Bach, 2011). Columns in no group are not penalized.
#'   Available for the lasso and the MCP, with a dense `x`, for the Gaussian,
#'   binomial (logit), Poisson (log) and Cox models.
#'
#' Without overlap the two penalties are the same. For weights of single
#' coefficients within a group, or `x = NULL`, see [overlap_group_matrix()].
#'
#' @section Penalties on D:
#' Each row of `D` is a contrast of coefficients, such as the difference of two
#' neighbors. With `d.groups`, the rows of a group are penalized through their
#' norm, so that they are zero together. `d.weights` are nonnegative weights of
#' single rows, and a row with weight 0 is not penalized. With `d.groups` the
#' weights are given by `group.weights` instead.
#'
#' With `x = NULL` the model has one mean for each observation, `D` has
#' `length(y)` columns, and the problem is that of denoising a sequence or the
#' values on a graph. Families other than the Gaussian are available here for
#' `"genlasso"`, with `gamma = 0` and rows of `D` that sum to zero. The linear
#' predictor is then `a0 + beta` with `sum(beta) = 0`. `"gentwin"` is available only
#' for `x = NULL` and a Gaussian response.
#'
#' For the lasso penalties on `D` the contrasts that are zero at the solution are
#' returned as equal coefficients. `fit$df` is the number of contrasts that are not
#' zero, or of nonzero coefficients if each row of `D` has one nonzero entry.
#'
#' @section Weights of single coefficients:
#' `penalty.factor` multiplies `lambda` for each coefficient, for `"lasso"`,
#' `"mcp"`, `"ssl"` and `"twin"`. The finite values are rescaled so that their sum
#' is their number, as in \pkg{glmnet}. For the MCP, coefficient `j` has the penalty
#' `MCP(|b_j|; lambda c_j, gamma)` with `c_j` its rescaled factor, as in
#' \pkg{ncvreg}, and for the spike-and-slab lasso both rates are multiplied by
#' `c_j`.
#'
#' @section Parameters gamma and tau:
#' For the MCP, a larger `gamma` gives estimates closer to those of the lasso, and
#' a smaller `gamma` reduces the bias of large coefficients more, at the cost of a
#' less stable selection. The default is 3. Penalties on `D` require `gamma > 1`.
#' For `"genlasso"`, `gamma` is the weight of `sum_j |beta_j|`
#' relative to the penalty on `D`, with default 0.
#'
#' For the TWIN, `tau` is the size at which the penalty is largest, 0.15 by default
#' on the scale of the standardized predictors. For penalties on `D` it is in the
#' units of `D beta`. With `x = NULL` its default there is six times an estimate of the
#' noise standard deviation, computed from the scaled differences of `y`, and the
#' value is returned as `fit$tau`. [cv.sparsenal()] can select `tau` together with
#' `lambda`.
#'
#' @section Sparse designs:
#' `x` can be a sparse matrix of the \pkg{Matrix} package. Its columns are centered
#' and scaled without forming a dense matrix. A dense `x` is required for Cox models,
#' for `terms`, for the MCP and TWIN penalties on groups, and for `d.groups`, except
#' for the group fused lasso with a Gaussian response. [sparsenal_capabilities()]
#' lists the combinations.
#' @references
#' Yuan, M. and Lin, Y. (2006). Model selection and estimation in regression
#' with grouped variables. \doi{10.1111/j.1467-9868.2005.00532.x}
#'
#' Simon, N., Friedman, J., Hastie, T. and Tibshirani, R. (2013).
#' A sparse-group lasso. \doi{10.1080/10618600.2012.681250}
#'
#' Breheny, P. and Huang, J. Group descent algorithms for nonconvex
#' penalized linear and logistic regression models with grouped predictors.
#' \url{https://arxiv.org/abs/1209.2160v2}
#'
#' Jacob, L., Obozinski, G. and Vert, J.-P. (2009). Group lasso with overlap and
#' graph lasso. *Proceedings of the 26th International Conference on Machine
#' Learning*, 433-440.
#'
#' Jenatton, R., Audibert, J.-Y. and Bach, F. (2011). Structured variable selection
#' with sparsity-inducing norms. *Journal of Machine Learning Research*, 12,
#' 2777-2824.
#' @seealso [sparsenal()], [sparsenal_nonconvex], [penalty_terms],
#'   [overlap_group_matrix()], [fusion_matrix_1d()]
#' @name sparsenal_penalties
NULL

#' Families and links
#'
#' The families of [sparsenal()] and [cv.sparsenal()]. The function
#' [sparsenal_capabilities()] returns the combinations of family, link and
#' penalty that are available.
#'
#' `family` is a name or a family object. The loss is half the deviance, as a mean
#' or a sum (see [sparsenal_penalties]), and the intercept is not penalized.
#'
#' | Family | Links | Notes |
#' |:--|:--|:--|
#' | `"gaussian"` | identity, log, inverse | |
#' | `"binomial"` | logit, probit, cloglog, log | `y` is 0 or 1 |
#' | `"poisson"` | log, identity, square root | `y` is a count |
#' | `Gamma()` | log, inverse, identity | `y` is positive |
#' | `inverse.gaussian()` | `"1/mu^2"`, inverse | `y` is positive |
#' | `MASS::negative.binomial(theta)` | log | `theta` is given |
#' | `"negbin"` | log | `theta` is estimated |
#' | `statmod::tweedie(var.power, link.power)` | log for `1 < var.power <= 2`, inverse for `2 <= var.power <= 3` | |
#' | `"cox"` | | right-censored times, see below |
#' | `"mgaussian"` | identity | several responses, see below |
#'
#' The names `"binomial"` and `"poisson"` have the canonical link. Other links are
#' given by a family object, such as `binomial("probit")`. A family object must be
#' the unchanged result of its constructor.
#'
#' For the binomial log, Poisson identity and Poisson square root links, the fitted
#' means can lie on the boundary of the range allowed by the family, for example a
#' probability of one. The lasso and the penalties on `D` take this constraint into
#' account.
#'
#' @section Cox model:
#' The loss is the negative log partial likelihood minus its smallest possible value,
#' divided by `n` for penalties on coefficients and groups. Tied event times are
#' treated by the method of Efron, as in `survival::coxph()`, or with
#' `ties = "breslow"` by the method of Breslow. This is the objective of
#' \pkg{glmnet} with the same method for ties. There is no intercept. `strata` gives the stratum of each observation, and `x` must be dense.
#' `predict()` returns the linear predictor or, with `type = "response"`, the
#' relative risk `exp(x beta + offset)`.
#'
#' With at least as many selected predictors as events, the partial likelihood can
#' be maximized only by infinite coefficients. For the nonconvex penalties, a
#' default sequence of `lambda` ends where the solution approaches this case.
#'
#' @section Several Gaussian responses:
#' For `family = "mgaussian"`, `y` is a matrix with one column per response. The
#' penalty is the sum over the predictors of the norm of their coefficients for all
#' responses, so a predictor is selected for all responses or for none. The
#' objective is that of \pkg{glmnet}. The names `"lasso"`, `"group"` and `"sgl"`
#' refer to the same penalty. Each observation has one weight shared by all
#' responses. The weights sum to the sample size after normalization.
#' Centering and scaling use these weights. With `standardize.response = TRUE`
#' the fit divides each centered response by its weighted root mean square.
#' This family does not support offsets. `coef()` returns a list with one matrix
#' per response, and `predict()` an array.
#'
#' @section Negative binomial with estimated dispersion:
#' For `family = "negbin"`, the variance is `mu + mu^2 / theta`. At each `lambda`,
#' the coefficients for fixed `theta` and the maximum likelihood estimate of
#' `theta` for fixed coefficients, as in [MASS::glm.nb()], are computed in turn
#' until both are stationary. The joint problem is not convex. The estimates are
#' returned as `fit$nb_theta`, and `Inf` means that the data show no overdispersion
#' and the fit is a Poisson fit. The penalties are the lasso, with or without
#' `groups`, and `"genlasso"` with a design `x`.
#' @seealso [sparsenal()], [sparsenal_capabilities()]
#' @name sparsenal_families
NULL

#' Components of a fit and checks of optimality
#'
#' The result of [sparsenal()] contains the coefficients at each `lambda` and
#' measures of how closely they satisfy the optimality conditions.
#'
#' For a convex penalty, `kkt` is a relative residual of the optimality conditions
#' and `gap` a bound: the objective at the returned coefficients exceeds its
#' minimum by at most the fraction `gap` of its value. For a nonconvex penalty the
#' residual concerns stationarity, and `local_gap` is the same bound for a convex
#' function that lies above the objective and touches it at the returned
#' coefficients (see [sparsenal_nonconvex]). A point is `certified` when these
#' values are at most `tol`. They describe the numerical accuracy of the solution
#' and not its predictive accuracy.
#'
#' With `ridge > 0`, `kkt`, `gap` and `local_gap` refer to the objective with the
#' squared part.
#'
#' @section Components:
#' All fits have the following components, with one entry or column for each
#' `lambda`.
#'
#' | Component | Content |
#' |:--|:--|
#' | `beta`, `a0` | coefficients and intercepts on the scale of `x` |
#' | `lambda` | penalty levels |
#' | `df` | number of nonzero coefficients or contrasts |
#' | `objective`, `loss`, `penalty_value` | the minimized function and its two parts |
#' | `deviance`, `nulldev` | deviance of the fit and of the null model |
#' | `kkt`, `gap`, `local_gap` | checks of optimality |
#' | `certified` | whether the checks are at most `tol` |
#' | `residual_type` | whether `kkt` concerns optimality or stationarity |
#' | `polished` | whether the point was refined after its first check |
#' | `diagnostics` | iterations and algorithms, see [sparsenal_diagnostics()] |
#' | `fit_spec`, `family`, `tol`, `call` | the settings of the fit |
#'
#' Some models add components: `gamma_effective` (MCP, see [sparsenal_nonconvex]),
#' `tau` (TWIN), `theta` (spike-and-slab lasso), `nb_theta` (negative binomial),
#' `groups` and the copies of the coefficients in `gamma` or `latent` (overlapping
#' groups), and `term_penalty` (models with `terms`).
#'
#' @section Availability of the bound:
#' `gap` is available for the lasso, group and sparse group lasso and the lasso
#' penalties on `D`, and `local_gap` for the nonconvex penalties. Both are `NA` for
#' the binomial log and the Poisson identity and square root links, whose fits are
#' certified by the optimality conditions, including those for means on the
#' boundary. They are absent for links whose loss is not convex in the linear
#' predictor (Gaussian log and inverse, Gamma identity).
#'
#' The bound matters because a small residual alone does not imply an objective
#' close to its minimum when predictors are nearly collinear.
#'
#' @section Points that are not certified:
#' [sparsenal()] gives a warning when a point misses its tolerance clearly, and
#' [sparsenal_diagnostics()] lists all such points with the reason. Remedies are a
#' larger limit on the number of iterations in [sparsenal.control()] or a larger
#' smallest `lambda`. [cv.sparsenal()] does not select these points.
#' @seealso [sparsenal()], [sparsenal_diagnostics()]
#' @name sparsenal_fit
NULL

#' Nonconvex penalties
#'
#' The MCP, TWIN and spike-and-slab penalties shrink large coefficients less than
#' the lasso. Their objectives can have several local minima, and the algorithms
#' return a stationary point.
#'
#' The path starts at the largest `lambda`, and each fit starts at the preceding
#' solution. The returned point therefore depends on the sequence of `lambda`, on
#' the algorithm, and for `"genmcp"` on `lla_start`. The settings `solver`,
#' `glm_method`, `max_lla`, `lla_start` and `warm_beta` of [sparsenal.control()] can
#' change it. `fit$kkt` and `fit$local_gap` establish stationarity to the
#' tolerance `tol`. They do not establish a global minimum. Points for which a
#' check fails are returned with `certified = FALSE`, and [cv.sparsenal()] does not
#' select them.
#'
#' For the Gaussian MCP on standardized predictors, the objective is convex when
#' `1 / gamma` is smaller than the smallest eigenvalue of the correlation matrix of
#' the predictors. With `ridge` the condition for equal penalty factors is
#' `1 / gamma < e + lambda * ridge / u`, with `e` this eigenvalue and `u` the
#' standard deviation of the response, so that a squared part can make the
#' objective convex at the larger values of `lambda`.
#'
#' @section Scale of gamma in generalized linear models:
#' `gamma_scale` applies to the MCP on coefficients and on groups, with a family
#' other than the Gaussian (identity link) and Cox. The concavity `1 / gamma` of the
#' MCP competes with the curvature of the loss, which is 1 for a standardized
#' predictor in a Gaussian model but at most 1/4 in a logistic model. With
#' `"curvature"` (the default) the fitted objective uses `gamma / c`, where `c`
#' is the average working weight at the intercept-only fit (`p (1 - p)` for a
#' logistic model with event proportion `p`, the mean count for a Poisson
#' model), so that a value of `gamma` has a similar meaning in each family.
#' The constant `c` is computed once from the data of each fit and is the same
#' along the path. `"none"` uses `gamma` as given. The value used is returned
#' as `gamma_effective`.
#'
#' @section Starting points for generalized MCP:
#' `lla_start` of [sparsenal.control()] applies to `penalty = "genmcp"`. With
#' `"path"` (default) each fit starts at the solution for the previous `lambda` and,
#' if this start does not lead to a certified point, also at zero. With `"convex"`
#' the generalized lasso solution at the same `lambda` is a further start, and the
#' solution with the smaller objective is returned. `fit$convex_selected` records
#' where the solution from this start was used. `"convex"` takes more time, because
#' it adds a generalized lasso path and a second fit for each `lambda`. `max_lla` is the
#' largest number of iterations from each start.
#'
#' @section Spike-and-slab lasso:
#' In `penalty = "ssl"` (Rockova and George, 2018) each coefficient has a prior that
#' is a mixture of two Laplace densities, a spike with the large rate `lambda0` and
#' a slab with the small rate `lambda1`, with weights `1 - theta` and `theta`. The
#' path consists of an increasing sequence `lambda0`, with `lambda1` fixed, and each
#' fit starts at the preceding solution. The arguments are
#'
#' * `lambda0`: the sequence, by default `nlambda` values from `lambda1` to `n`, as in
#'   \pkg{SSLASSO}. Values must be at least `lambda1`;
#' * `lambda1`: the rate of the slab, 1 by default;
#' * `theta`: a number in (0, 1), or `NULL` (default) to estimate it under a
#'   `Beta(2, 2)` prior. The values are returned as `fit$theta`.
#' @references
#' Zhang, C. H. (2010). Nearly unbiased variable selection under minimax
#' concave penalty. \doi{10.1214/09-AOS729}
#'
#' Dai, X. and Huling, J. D. (2018). Selection and estimation optimality in
#' high dimensions with the TWIN penalty. \url{https://arxiv.org/abs/1806.01936}
#' The scalar threshold calculations draw on J. D. Huling's `twin` package.
#' See `system.file("twin-attribution.txt", package = "sparsenal")`.
#'
#' Rockova, V. and George, E. I. (2018). The spike-and-slab LASSO. *Journal of the
#' American Statistical Association*, 113(521), 431-444.
#' \doi{10.1080/01621459.2016.1260469}
#' @seealso [sparsenal()], [sparsenal.control()], [sparsenal_penalties]
#' @name sparsenal_nonconvex
NULL
