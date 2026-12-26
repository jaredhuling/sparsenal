The symbols below have the same meaning in all sparsenal documents.

| Symbol | Meaning |
|:--|:--|
| $n$, $i$ | Number of observations, and the observation index $i = 1, \dots, n$ |
| $p$, $j$ | Number of coefficients (predictors), and the coefficient index $j = 1, \dots, p$ |
| $X$, $x_i$ | The $n \times p$ design matrix of predictors; $x_i^\top$ is its $i$th row |
| $y$, $y_i$ | The response vector $y = (y_1, \dots, y_n)^\top$ (a matrix with one column per response for the multi-response Gaussian model) |
| $t_i$, $\delta_i$ | For the Cox model, the observed time of observation $i$ and its event indicator ($1$ for an event, $0$ for censoring) |
| $R(t)$ | The risk set at time $t$, the observations with $t_i \ge t$ (within a stratum when there are strata) |
| $\beta$, $\beta_j$ | The coefficient vector $\beta = (\beta_1, \dots, \beta_p)^\top$; $\hat\beta$ denotes an estimate |
| $\beta_0$ | The intercept, which is not penalized (the Cox model has none) |
| $w_i$ | A nonnegative observation weight (argument `weights`); distinct from the group weight $w_g$ |
| $o_i$ | A known offset, such as a log exposure in a Poisson model |
| $\eta_i$ | The linear predictor $\eta_i = o_i + \beta_0 + x_i^\top \beta$ |
| $\mu_i$ | The mean of $y_i$, related to $\eta_i$ by the link function of the family (for example $\log \mu_i = \eta_i$ for Poisson regression) |
| $d(y_i, \mu_i)$ | The unit deviance of the family; $d(y_i, \mu_i) = (y_i - \mu_i)^2$ for the Gaussian family |
| $L(\beta_0, \beta)$ | The loss, $L = \tfrac{c}{2} \sum_{i=1}^n d(y_i, \mu_i)$, with $c = 1/n$ for penalties on coefficients and $c = 1$ for penalties on $D\beta$; with observation weights, each term is multiplied by $w_i$ (rescaled to sum to $n$ when $c = 1/n$); the Cox model uses the negative log partial likelihood instead, and the multi-response Gaussian model sums the squared errors over the responses |
| $P_\lambda(\beta)$ | The penalty at tuning parameter $\lambda$; for the lasso, $P_\lambda(\beta) = \lambda \lVert \beta \rVert_1$ |
| $r$, $X_j^\top r$ | The residual vector $r=-\nabla_\eta L$, equal to $y-\eta$ for a Gaussian response with $c=1$ and unit weights, and the score of predictor $j$ |
| $\lambda$, $\lambda_{\max}$ | The tuning parameter $\lambda \ge 0$ that sets the strength of the penalty; $\lambda_{\max}$ is the smallest value at which every penalized quantity is zero |
| $\lVert v \rVert_1$, $\lVert v \rVert_2$ | The sum of absolute values $\sum_j \lvert v_j \rvert$ and the Euclidean length $(\sum_j v_j^2)^{1/2}$ of a vector $v$ |
| $D$, $m$ | An $m \times p$ difference matrix; each row of $D\beta$ is a contrast of coefficients, such as $\beta_{j+1} - \beta_j$ |
| $z$, $u$ | Dual variables: $z$ has one element for each row of $D$, and $u$ one for each observation |
| $n_X$ | The mean squared norm $\lVert X\rVert_F^2/p$ of the columns of the design |
| $g$, $G$ | Group index $g = 1, \dots, G$; $\beta_g$ is the subvector of coefficients in group $g$, and $(D\beta)_g$ the block of rows of $D\beta$ in group $g$ |
| $w_g$ | The weight of group $g$ (by default the square root of the group size) |
| $f_j$ | The penalty factor of predictor $j$ (argument `penalty.factor`), equal to one by default |
| $\alpha$ | Mixing weight $0 \le \alpha \le 1$ between the lasso and group lasso terms of the sparse group lasso (argument `alpha`) |
| $\kappa$ | Ratio $\kappa \ge 0$ of the lasso weight to the fusion weight in the generalized lasso, $\lambda(\kappa\lVert\beta\rVert_1 + \lVert D\beta\rVert_1)$ (argument `gamma`) |
| $\gamma$ | Concavity parameter of the minimax concave penalty (MCP); larger values bring MCP closer to the lasso |
| $\tau$, $\rho$ | Shape parameter and shape function of the TWIN penalties: the penalty is $\lambda\rho(\lvert\beta_j\rvert)$, and $\rho$ is largest at the coefficient size (or size of a difference) $\tau$ |
| $\lambda_0$, $\lambda_1$, $\theta$ | Spike rate, slab rate and prior inclusion weight of the spike-and-slab lasso (SSL) |
| $\delta$ | Threshold of the Huber loss, beyond which residuals contribute linearly rather than quadratically to the loss |
| $\sigma$ | Standard deviation of the noise in a Gaussian model |
| $K$ | Number of cross-validation folds, or of data-thinning parts |
