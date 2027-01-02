
<!-- README.md is generated from README.Rmd. Edit README.Rmd and knit it. -->

# sparsenal <img src="man/figures/logo.png" align="right" width="125" alt="sparsenal hex logo" />

sparsenal fits penalized regression models for continuous, binary,
count, positive and [censored](#survival-data) responses. Its penalties
select individual predictors, select groups of predictors (which may
overlap), or fuse coefficients that are neighbors in time, in space or
on any graph, so that they are equal. Each of these is available with
the lasso and with nonconvex penalties such as MCP, which shrink large
effects less, and several can be combined in one model, as in
`y ~ fuse(age) + group(splines::bs(dose)) + sex`. Sparse additive models
are available for nonparametric fits. Each solution is checked against
the optimality (KKT) conditions, cross-validation is used to choose λ,
and `infer()` computes intervals and p-values that account for
selection.

Each penalty uses a solver suited to its structure, semismooth Newton,
active-set Newton or coordinate descent ([algorithms](#algorithms)). The
package brings together, in one interface with one accuracy check,
penalties that are also implemented in glmnet, grpreg, ncvreg, genlasso
and hqreg, along with many that are not available in these packages,
such as [overlapping groups and fusion for generalized linear and Cox
models](#penalty-formulas), their nonconvex versions and TWIN.

## Speed

We timed each package at the same values of $\lambda$, which controls
the penalty strength. With each package using its usual stopping rule,
the median ratio of glmnet time to sparsenal time was **1.86× for
Gaussian lasso** and **1.61× for logistic lasso**. Each comparison
included eight data sets.

Each point gives the ratio of computing times for one data set. A ratio
of 2× means the named package took twice as long as sparsenal. At 0.5×
it took half as long. The panels use **different logarithmic scales** so
that differences near 1 are visible under the default stopping rules.

<picture>
<source media="(max-width: 680px)" srcset="man/figures/README-speed-small.png" />
<img src="man/figures/README-speed.png" alt="Time for each named package divided by time for sparsenal. The first section compares lasso, group lasso, MCP and Huber lasso. The second shows fusion on trees, grids, maps and a line, as well as image and signal denoising. For ordinary lasso under the packages' default stopping rules, median glmnet times were 1.86 times the sparsenal times for Gaussian regression and 1.61 times for logistic regression. The panels use different log scales." width="100%" />
</picture>

For each row we calculated the **median ratio** across data sets
separately for each stopping rule. **Data sets used** gives the number
included out of the number studied. For example, 3/5 for the grid means
both packages finished on three of five data sets. The median excludes
the two runs that reached the time limit.

For the 50 fits per data set we also applied [common accuracy
criteria](#speed-and-accuracy) at every value of $\lambda$. We required
a small error in the objective value and a small residual in the
optimality conditions (for MCP, only the latter condition applies). The
[fused lasso and denoising
comparisons](#fused-lasso-on-graphs-and-images) used 30 values of
$\lambda$ and the packages’ default stopping rules.

The accuracy needed for prediction can differ from that required for the
entire path. In a [Gaussian lasso
example](https://jaredhuling.org/sparsenal/articles/lasso-accuracy.html),
fivefold cross-validation took 0.249 seconds with glmnet and 0.170
seconds with sparsenal. Both chose the same value of $\lambda$.
Repeating the training fits with a smaller convergence threshold in
glmnet gave the same choice.

## Structures

<img src="man/figures/README-structures.png" alt="Six panels of fits to simulated data: a few predictors, groups of predictors, change points, piecewise linear trends, regions of an image, and a few nonlinear effects." width="100%" />

*Six kinds of structure, fitted to simulated data with λ chosen by
cross-validation. Top row and bottom left: gray shows the true
coefficients or the data, and color the estimate. Bottom middle: a value
at each cell of a grid. Bottom right: smooth effects of eight candidate
predictors, with the true effects in gray; a flat line marks a predictor
that is not selected. Three are selected, with 95% simultaneous
confidence bands; one of them, x8, has no true effect, and its band
covers zero.*

## Installation

``` r
remotes::install_github("jaredhuling/sparsenal")   # not yet on CRAN
```

**Contents:** [Quick start](#quick-start) · [Penalty
formulas](#penalty-formulas) · [Penalties](#penalties) · [Response
types](#response-types) · [Speed and accuracy](#speed-and-accuracy) ·
[Inference after selection](#inference-after-selection) · [Nonlinear
effects](#nonlinear-effects) · [Outlying responses](#outlying-responses)
· [Survival data](#survival-data) · [Algorithms](#algorithms) ·
[Documentation](#documentation)

## Quick start

The data are simulated with 200 observations and 20 predictors, of which
the first four have nonzero coefficients. The lasso is fit with λ chosen
by cross-validation, and `infer()` computes intervals and p-values for
the selected predictors.

``` r
library(sparsenal)
set.seed(20261108)
n <- 200; p <- 20
x <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", 1:p)))
y <- drop(x %*% c(1, -1, 0.75, -0.75, rep(0, p - 4)) + rnorm(n))

cvfit <- cv.sparsenal(x, y)                        # path of λ values and cross-validation
plot(cvfit)
```

<img src="man/figures/README-quick-start-1.png" alt="Cross-validation error of the lasso against the logarithm of lambda, with the values lambda.min and lambda.1se marked." width="100%" />

``` r
b <- coef(cvfit, s = "lambda.1se")
round(b[b[, 1] != 0, ], 3)
#> (Intercept)          x1          x2          x3          x4         x20 
#>       0.123       0.609      -0.811       0.637      -0.477       0.001
infer(cvfit, x, y, s = "lambda.1se")               # intervals valid after selection
#> Post-selection inference by randomized splitting
#> Selection: repeated on a randomized copy of y (noise ratio 1); lambda.1se = 0.2371 on that copy
#> Estimates: unpenalized least-squares refit on the independent inference copy of y
#> Selected (4): x1, x2, x3, x4
#> The fit's own set from all of y (x1, x2, x3, x4, x20) is shown for comparison only and is not tested.
#> Validity: approximate plug-in
#>         term estimate std.error statistic p.value conf.low conf.high
#>  (Intercept)   0.0989    0.1146    0.8633   0.388  -0.1257    0.3236
#>           x1   0.7466    0.1181    6.3216   0.000   0.5151    0.9781
#>           x2  -0.9664    0.1214   -7.9575   0.000  -1.2044   -0.7283
#>           x3   0.7647    0.1135    6.7356   0.000   0.5422    0.9872
#>           x4  -0.5670    0.1118   -5.0708   0.000  -0.7862   -0.3479
```

The calls follow those of glmnet: `sparsenal()` and `cv.sparsenal()`
take `x`, `y`, `family` and `lambda` as `glmnet()` and `cv.glmnet()` do,
and `coef()` and `predict()` accept `s = "lambda.min"` or
`s = "lambda.1se"`.

The selection in `infer()` is repeated on a randomized copy of the
response, so its selected predictors can differ from those of the fit
([inference after selection](#inference-after-selection)).

Other penalties and response types use the same two functions:

``` r
cv.sparsenal(x, y, penalty = "mcp")                                  # less shrinkage of large coefficients
cv.sparsenal(x, y, ridge = 0.1)                                      # elastic net, for correlated predictors
cv.sparsenal(x, y, penalty = "group", groups = rep(1:5, each = 4))   # groups of predictors
cv.sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(p))    # neighboring coefficients equal
cv.sparsenal(x, y > 0, family = "binomial")                          # logistic regression
```

## Penalty formulas

A structured penalty is usually specified by a matrix of differences or
a vector of group labels that has to match the columns of `x`. In
sparsenal, the structure can be written in the model formula instead.
For example, the call

``` r
cv.sparsenal(y ~ fuse(age) + group(splines::bs(dose)) + sex, data = people)
```

fits a model in which neighboring age groups with similar effects share
a coefficient, the smooth effect of dose is included or excluded as a
whole, and sex is selected as in the lasso. The indicator columns,
differences and groups are constructed from the data. A model can have
any number of terms, so different kinds of structure are combined in one
fit with a single λ chosen by cross-validation.

| Term | Structure | Penalty | Examples |
|:---|:---|:---|:---|
| `fuse()` | levels of a factor, or neighbors in a sequence or on a graph, share a coefficient | absolute differences \|β<sub>j</sub> − β<sub>k</sub>\| between neighbors | `fuse(age)` for ordered groups, `fuse(state, neighbors = borders)` for regions |
| `group()` | several columns are selected together | norm ‖β<sub>g</sub>‖ of each group | `group(splines::bs(dose))` for a smooth curve, `group(pathways)` for a list of groups that may overlap |
| `hierarchy()` | an interaction is selected only with its main effects | norms of overlapping groups, each with a main effect and its interactions, and absolute values of the interactions | `hierarchy((x1 + x2 + x3)^2)` |
| `lasso()` | columns are selected one at a time | absolute values \|β<sub>j</sub>\| | `lasso(x1, x2)` |

The penalty of the model is the sum of the penalties of its terms, and
variables outside of these terms, such as sex above, are penalized one
at a time. With `penalty = "mcp"`, the same formula gives the nonconvex
version, which shrinks large effects and large differences less. The
formulas are available for linear, logistic, Poisson and Cox models. A
few more examples:

| Formula | Model |
|:---|:---|
| `y ~ fuse(time, order = 2)` | piecewise linear trend |
| `y ~ fuse(dose, by = state, neighbors = borders)` | a slope for each state, with equal slopes in regions of neighboring states |
| `y ~ fuse(stage, direction = "increasing") + lasso(age, sex)` | effects of ordered levels that never decrease |
| `y ~ group(pathways, overlap = "direct") + lasso(age, sex)` | overlapping sets of genes, given as a named list |
| `y ~ group(dose, by = site, direction = "common") + age` | slopes at several sites that tend to have the same sign |
| `Surv(time, status) ~ fuse(stage) + hierarchy((x1 + x2)^2)` | Cox model, with `family = "cox"` |

The [fusion](https://jaredhuling.org/sparsenal/articles/fusion.html) and
[overlapping
groups](https://jaredhuling.org/sparsenal/articles/overlapping-groups.html)
articles explain these penalties with pictures and show how to choose
among them.

Penalties in formulas are also available in smurf, mainly for the levels
of factors, in linear and generalized linear models. The formulas here
can also have fused slopes, trends, overlapping groups, hierarchical
interactions and effects of a given direction.

### Four kinds of structure in one model

Below, the response depends on the state and age group of each person,
on a dose, and on two of four biomarkers and their interaction. One
formula describes all of it, and `penalty = "mcp"` applies the minimax
concave penalty (MCP) to every term.

Each term defines its own blocks of coefficients, and the penalty
applies to the size of each block: the absolute value of a single
number, or the Euclidean norm of several. Small blocks are set exactly
to zero, and what that means depends on the term. The lasso
(`penalty = "lasso"`, the default) also shrinks the large blocks. The
MCP sets small blocks to zero in the same way, but levels off as a block
grows, so that a block beyond a threshold is not shrunk at all.

| Term | One block | A block set to zero | A large block with the MCP |
|:---|:---|:---|:---|
| `fuse(state, neighbors = borders)` | the difference between two states that share a border | the two states have the same coefficient | a clear difference between regions is not shrunk, so the regions are not pulled toward each other |
| `fuse(age)` | the difference between two adjacent age groups | the two groups have the same coefficient | a large jump between age groups is not shrunk |
| `group(splines::bs(dose, df = 6))` | all six spline coefficients of dose | dose is not selected | the curve is not flattened |
| `hierarchy((x1 + x2 + x3 + x4)^2)` | each interaction, and each main effect together with all of its interactions | the interaction is not selected, or the predictor is not selected in any form | strong main effects and interactions are not shrunk, and an interaction is still selected only with both main effects |

<details>

<summary>

Code for the simulated data
</summary>

``` r
library(ggplot2)
# pairs of states that share a border
borders <- rbind(read.csv("vignettes/articles/data/stratified/state_edges.csv"),
                 data.frame(a = c("DE", "DE", "DE", "CT", "CT", "CT", "RI"), b = c("MD", "NJ", "PA", "NY", "MA", "RI", "MA")))
set.seed(20261224)
n <- 2000
people <- data.frame(state = sample(unique(unlist(borders)), n, replace = TRUE),
                     age = cut(runif(n, 18, 80), c(18, 30, 40, 50, 60, 70, 80), ordered_result = TRUE, include.lowest = TRUE,
                               labels = c("18-29", "30-39", "40-49", "50-59", "60-69", "70-79")),
                     dose = runif(n, 0, 3), matrix(rnorm(4 * n), n, dimnames = list(NULL, paste0("x", 1:4))))
west  <- c("WA", "OR", "CA", "NV", "ID", "AZ", "UT")
south <- c("TX", "OK", "AR", "LA", "MS", "AL", "GA", "FL", "TN", "SC", "NC")
people$y <- with(people, (state %in% west) - (state %in% south) + 0.8 * (age >= "40-49") + 0.8 * (age >= "70-79") +
                   sin(2 * dose) + 0.7 * x1 - 0.7 * x2 + 0.6 * x1 * x2 + rnorm(n))
states <- map_data("state")                       # outlines, with the state abbreviations added
states$state <- state.abb[match(states$region, tolower(state.name))]
states <- states[!is.na(states$state), ]
```

</details>

``` r
cvfit <- cv.sparsenal(y ~ fuse(state, neighbors = borders) + fuse(age) + group(splines::bs(dose, df = 6)) +
                        hierarchy((x1 + x2 + x3 + x4)^2), data = people, penalty = "mcp")
summary(cvfit)
#> Gaussian model, structured terms with the MCP penalty, at lambda = 0.09948 (lambda.1se)
#>   y ~ fuse(state, neighbors = borders) + fuse(age) + group(splines::bs(dose, df = 6)) +
#>       hierarchy((x1 + x2 + x3 + x4)^2)
#>   Mean-Squared Error: 1.00 (standard error 0.0263)
#>   Intercept: -0.805
#> 
#> fuse(state, neighbors = borders): 48 levels in 5 sets; coefficients are differences from AL
#>     coefficient  levels
#>           0.000  AL, AR, FL, GA, LA, MS, NC, SC, TN, TX
#>           0.131  OK
#>           0.612  NM
#>           0.791  CO, CT, DE, IA, IL, IN, KS, KY, MA, MD, ME, MI, MN, MO, MT, ND, NE, NH,
#>                  NJ, NY, OH, PA, RI, SD, VA, VT, WI, WV, WY
#>           1.620  AZ, CA, ID, NV, OR, UT, WA
#> 
#> fuse(age): 6 levels in 3 sets; coefficients are differences from 18-29
#>     coefficient  levels
#>           0.000  18-29, 30-39
#>           0.812  40-49, 50-59, 60-69
#>           1.658  70-79
#> 
#> group(splines::bs(dose, df = 6)): selected (6 columns, norm 0.444)
#> 
#> hierarchy((x1 + x2 + x3 + x4)^2): 2 of 4 main effects and 1 of 6 interactions selected
#>     effect coefficient
#>         x1      0.7038
#>         x2     -0.6400
#>      x1:x2      0.5969
```

`summary()` lists the levels that share a coefficient, and `plot()`
draws the estimate of one term, such as a map for a term with regions as
levels.

``` r
plot(cvfit, term = "state", map = states)
plot(cvfit, term = "age")
plot(cvfit, term = "dose")
plot(cvfit, term = "hierarchy((x1 + x2 + x3 + x4)^2)")
predict(cvfit, newdata, s = "lambda.1se")         # a data frame with the same columns
```

<img src="man/figures/README-structured-plot-1.png" alt="Four panels, one per term of the formula: a map of states with fused coefficients, a step function over age groups, a smooth curve of dose, and a grid of main effects and interactions." width="100%" />

*Estimated effects in the fitted model. State: dark lines enclose the
states that share a coefficient. Age group: a line joins the groups that
share a coefficient. Biomarkers: main effects are on the diagonal and
interactions below it, and white cells are not selected.*

In the simulation, the states form three regions with equal
coefficients, the coefficient of age changes at 40 and at 70, and x3 and
x4 have no effect. The fit recovers the three regions except for
Oklahoma and New Mexico, which lie where the regions meet and are given
values of their own. It also finds the two changes in age, and selects
only x1, x2 and their interaction.

The next table compares the MCP with the lasso for the same formula and
the same cross-validation folds, each at the λ with the smallest
cross-validation error (`s = "lambda.min"`).

| Term          | Quantity                                  | Lasso |   MCP | Truth |
|:--------------|:------------------------------------------|------:|------:|------:|
| `fuse(state)` | sets of states with one coefficient       |    17 |     5 |     3 |
|               | western minus southern states, average    |  1.94 |  1.96 |  2.00 |
| `fuse(age)`   | sets of age groups with one coefficient   |     3 |     3 |     3 |
|               | ages 70-79 minus 18-29                    |  1.59 |  1.66 |  1.60 |
| `group(dose)` | largest minus smallest value of the curve |  1.94 |  2.04 |  2.00 |
| `hierarchy()` | x1                                        |  0.69 |  0.70 |  0.70 |
|               | x2                                        | -0.62 | -0.64 | -0.70 |
|               | interaction of x1 and x2                  |  0.56 |  0.60 |  0.60 |
|               | selected effects that involve x3 or x4    |     7 |     0 |     0 |

Because the lasso shrinks every difference and every effect, accurate
estimates of the large ones require a small λ, at which many small ones
are also nonzero. The MCP does not have to make this tradeoff, so it can
estimate the large effects accurately with a larger λ and a simpler
model. The MCP objective can have several local minima, whereas the
lasso objective is convex.

`infer()` gives intervals for the differences between the merged levels
and tests for whole terms. Noise is added to divide the response into
two independent copies: the structure is selected again on one copy,
which can merge the levels slightly differently, and the coefficients
are estimated from the other, so the intervals account for the
selection.

``` r
infer(cvfit, data = people, s = "lambda.1se", seed = 20261224)
#> Inference after selection for a model with terms
#> Structure selected again on a randomized copy of the response (noise ratio 1), lambda.1se
#> = 0.1302; estimates from the other copy.
#> Intervals have level 95%.
#> 
#> fuse(state, neighbors = borders): joint test p < 0.001 (3 df)
#>    estimate      low     high        p  
#>           0                             AL, AR, FL, GA, LA, MS, NC, SC, TN, TX
#>        0.50     0.17     0.83    0.003  NM, OK
#>        1.14     0.98     1.30   <0.001  CO, CT, DE, IA, IL, IN, KS, KY, MA, MD, ME, MI,
#>                                         MN, MO, MT, ND, NE, NH, NJ, NY, OH, PA, RI, SD,
#>                                         VA, VT, WI, WV, WY
#>        2.05     1.84     2.25   <0.001  AZ, CA, ID, NV, OR, UT, WA
#> 
#> fuse(age): joint test p < 0.001 (2 df)
#>    estimate      low     high        p  
#>           0                             18-29, 30-39
#>        0.81     0.67     0.94   <0.001  40-49, 50-59, 60-69
#>        1.61     1.42     1.79   <0.001  70-79
#> 
#> group(splines::bs(dose, df = 6)): joint test p < 0.001 (6 df)
#> 
#> hierarchy((x1 + x2 + x3 + x4)^2)
#>    estimate      low     high        p  
#>       0.707    0.647    0.767   <0.001  x1
#>      -0.635   -0.697   -0.574   <0.001  x2
#>       0.578    0.519    0.637   <0.001  x1:x2
```

The first set of each term is the reference, here the southern states
and the ages 18 to 39. The true differences from the south are 2 for the
western states and 1 for the other states, those from the ages 18 to 39
are 0.8 up to age 69 and 1.6 above, and the intervals contain these
values.

### Options of the terms

The relative size of the penalties is set by default weights, and can be
changed for a term, as in `fuse(age, multiplier = 2)`, or estimated from
the data with `multipliers = "estimated"`. Variables that should be
adjusted for without selection are not penalized with
`other = "unpenalized"`. All options are listed on the [help page for
formulas](https://jaredhuling.org/sparsenal/reference/formula_terms.html).

## Penalties

A penalty is added to the loss to encode structure in the estimate; the
tuning parameter λ controls its strength and is chosen by
cross-validation. The table is divided by the kind of structure. In each
part, the lasso version comes first, followed by its MCP and TWIN
versions, which shrink large coefficients or jumps less.

<table>
<thead><tr><th align="left">Penalty</th><th align="left"><code>penalty =</code></th><th>Gaussian</th><th><a href="#response-types">Other GLMs</a></th><th><a href="#survival-data">Cox</a></th><th><a href="#outlying-responses">Huber</a></th></tr></thead>
<tbody>
<tr><th colspan="6" align="left"><img src="man/figures/README-icon-single.png" width="120" align="middle" alt="">&nbsp;&nbsp; Single coefficients: a few are nonzero</th></tr>
<tr><td>Lasso</td><td><code>"lasso"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>MCP</td><td><code>"mcp"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>TWIN</td><td><code>"twin.b"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Spike-and-slab lasso<br><sub>shrinkage adapts to the share of nonzero coefficients</sub></td><td><code>"ssl"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center"></td><td align="center"></td></tr>
<tr><th colspan="6" align="left"><img src="man/figures/README-icon-groups.png" width="120" align="middle" alt="">&nbsp;&nbsp; Groups of coefficients: zero or nonzero together</th></tr>
<tr><td>Group lasso</td><td><code>"group"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Group MCP</td><td><code>"groupmcp"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Group TWIN</td><td><code>"grouptwin.b"</code></td><td align="center">✓</td><td align="center"></td><td align="center"></td><td align="center">✓</td></tr>
<tr><td>Sparse group lasso<br><sub>also zeros within the nonzero groups</sub></td><td><code>"sgl"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center"></td></tr>
<tr><td>Overlapping group lasso, latent<br><sub>nonzero coefficients form a union of groups; <code>groups</code> is a list</sub></td><td><code>"group"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center"></td></tr>
<tr><td>Overlapping group lasso, direct<br><sub>zero coefficients form a union of groups; add <code>overlap = "direct"</code></sub></td><td><code>"group"</code></td><td align="center">✓</td><td align="center">logistic, Poisson</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Overlapping group MCP, latent</td><td><code>"groupmcp"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center"></td></tr>
<tr><td>Overlapping group MCP, direct<br><sub>add <code>overlap = "direct"</code></sub></td><td><code>"groupmcp"</code></td><td align="center">✓</td><td align="center">logistic, Poisson</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Overlapping group TWIN<br><sub>latent, then direct; Huber for the direct form</sub></td><td><code>"grouptwin.b"</code><br><code>"groupfusedtwin.b"</code></td><td align="center">✓</td><td align="center"></td><td align="center"></td><td align="center">✓</td></tr>
<tr><th colspan="6" align="left"><img src="man/figures/README-icon-differences.png" width="120" align="middle" alt="">&nbsp;&nbsp; Differences between coefficients: steps, linear trends, regions on a graph</th></tr>
<tr><td>Fused lasso, trend filtering, graph fused lasso</td><td><code>"genlasso"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Generalized MCP</td><td><code>"genmcp"</code></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Generalized TWIN<br><sub>linear models: for a signal, image or graph, without predictors</sub></td><td><code>"gentwin.b"</code></td><td align="center">✓</td><td align="center"></td><td align="center"></td><td align="center">✓</td></tr>
<tr><th colspan="6" align="left"><img src="man/figures/README-icon-groupdiff.png" width="120" align="middle" alt="">&nbsp;&nbsp; Grouped differences: several coefficients jump at the same places</th></tr>
<tr><td>Group fused lasso</td><td><code>"groupfused"</code></td><td align="center">✓</td><td align="center">logistic, Poisson</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Group fused MCP</td><td><code>"groupfusedmcp"</code></td><td align="center">✓</td><td align="center">logistic, Poisson</td><td align="center">✓</td><td align="center">✓</td></tr>
<tr><td>Group fused TWIN<br><sub>linear models: for signals, without predictors</sub></td><td><code>"groupfusedtwin.b"</code></td><td align="center">✓</td><td align="center"></td><td align="center"></td><td align="center">✓</td></tr>
</tbody>
</table>

[`sparsenal_capabilities()`](https://jaredhuling.org/sparsenal/reference/sparsenal_capabilities.html)
lists every available combination of response, link and penalty.

### Penalty structures in other packages

Many R packages fit one or two of these structures, and several of them
do so for a wide range of responses. The table lists, for each
structure, the responses available in sparsenal and in other packages on
CRAN.

<table>
<thead><tr><th align="left">Structure</th><th align="left">sparsenal</th><th align="left">Other packages on CRAN</th></tr></thead>
<tbody>
<tr><th colspan="3" align="left">Single coefficients</th></tr>
<tr><td>Lasso</td><td>linear, GLMs, Cox, Huber</td><td>glmnet, ncvreg, adelie (linear, GLMs, Cox); hqreg (Huber)</td></tr>
<tr><td>MCP</td><td>linear, GLMs, Cox, Huber</td><td>ncvreg (linear, GLMs, Cox); oem (linear, logistic)</td></tr>
<tr><th colspan="3" align="left">Groups of coefficients</th></tr>
<tr><td>Group lasso</td><td>linear, GLMs, Cox, Huber</td><td>grpreg, adelie (linear, GLMs, Cox); sparsegl (linear, GLMs); gglasso (linear, logistic)</td></tr>
<tr><td>Group MCP</td><td>linear, GLMs, Cox, Huber</td><td>grpreg (linear, GLMs, Cox); oem (linear, logistic); grpCox (Cox)</td></tr>
<tr><td>Sparse group lasso</td><td>linear, GLMs, Cox</td><td>sparsegl (linear, GLMs); SGL (linear, logistic, Cox); oem (linear, logistic); quadrupen (linear)</td></tr>
<tr><td>Overlapping group lasso, latent</td><td>linear, GLMs, Cox</td><td>MLGL (linear, logistic); grpCox (Cox)</td></tr>
<tr><td>Overlapping group lasso, direct</td><td>linear, logistic, Poisson, Cox, Huber</td><td>vennLasso (linear, logistic, Cox)</td></tr>
<tr><td>Overlapping group MCP, latent</td><td>linear, GLMs, Cox</td><td>grpCox (Cox)</td></tr>
<tr><td>Overlapping group MCP, direct</td><td>linear, logistic, Poisson, Cox, Huber</td><td><b>none found</b></td></tr>
<tr><th colspan="3" align="left">Differences between coefficients</th></tr>
<tr><td>Fused lasso on a line</td><td>linear, GLMs, Cox, Huber</td><td>fusednet, penalized (linear, GLMs, Cox); genlasso, quadrupen (linear); smurf (levels of a factor, linear and GLMs)</td></tr>
<tr><td>Fused lasso on a grid or graph</td><td>linear, GLMs, Cox, Huber</td><td>genlasso, quadrupen (linear); flsa (no predictors); smurf (levels of a factor, linear and GLMs)</td></tr>
<tr><td>Trend filtering</td><td>linear, GLMs, Cox, Huber</td><td>genlasso (linear)</td></tr>
<tr><td>MCP on differences: line, trend, grid or graph</td><td>linear, GLMs, Cox, Huber</td><td><b>none found</b></td></tr>
<tr><th colspan="3" align="left">Grouped differences</th></tr>
<tr><td>Group fused lasso</td><td>linear, logistic, Poisson, Cox, Huber</td><td>jointseg (several signals, no predictors); PAGFL (panel data)</td></tr>
<tr><td>Group fused MCP</td><td>linear, logistic, Poisson, Cox, Huber</td><td><b>none found</b></td></tr>
<tr><th colspan="3" align="left">Combinations</th></tr>
<tr><td>Lasso, group and fused terms in one model</td><td>linear, logistic, Poisson, Cox</td><td>smurf (levels of factors, linear and GLMs)</td></tr>
</tbody>
</table>

*GLMs: logistic and Poisson regression, and further families in some
packages. The list names the main packages and is not exhaustive;
general convex solvers such as CVXR can also be used for the convex
penalties in small problems.*

The main additions in sparsenal are in the lower parts of the table:
both forms of overlapping groups, penalties on differences over any
graph for generalized linear and Cox models, nonconvex versions of
these, and models that combine several of them. All use `sparsenal()`
and `cv.sparsenal()` and the same accuracy check; `fit_robust()` and
`cv_robust()` are the Huber versions. For a nonconvex penalty the check
is for a local solution, since a global one cannot be guaranteed. Some
models are available only elsewhere, such as multinomial regression in
glmnet and adelie.

## Response types

| Response | Model | `family =` |
|:---|:---|:---|
| Continuous | linear regression | `"gaussian"` |
| Binary | logistic regression; probit, complementary log-log and log links | `"binomial"`, `binomial("probit")` |
| Counts | Poisson regression; log, identity and square root links | `"poisson"`, `poisson("sqrt")` |
| Counts with extra variation | negative binomial regression | `"negbin"` |
| Positive and skewed | Gamma and inverse Gaussian regression | `Gamma("log")`, `inverse.gaussian()` |
| Nonnegative with exact zeros | Tweedie regression | `statmod::tweedie(1.5, 0)` |
| Censored survival times | [Cox proportional hazards](#survival-data) | `"cox"` |
| Several continuous responses | multi-response linear regression, with the lasso | `"mgaussian"` |
| Continuous with outliers | [Huber regression](#outlying-responses) | [`fit_robust()`](https://jaredhuling.org/sparsenal/reference/fit_robust.html), [`cv_robust()`](https://jaredhuling.org/sparsenal/reference/cv_robust.html) |

The binomial, Poisson, negative binomial, Gamma, inverse Gaussian and
Tweedie models are the “other GLMs” in the [table of
penalties](#penalties).

## Speed and accuracy

The [full
benchmark](https://jaredhuling.org/sparsenal/articles/benchmark.html) of
50 fits covers 54 designs, including [fusion along a line and denoising
of a one-dimensional
signal](https://jaredhuling.org/sparsenal/articles/benchmark.html#fusion-line).
For each design we compared sparsenal with the fastest eligible
alternative. With each package using its own default stopping rule,
sparsenal took less time in 38 of 53 comparisons. With common accuracy
criteria it took less time in 38 of 45 comparisons. These totals exclude
the separate study with 30 fits per data set. For one-dimensional signal
denoising, fusednet was faster than sparsenal at four of the five signal
lengths and tied at one with the default stopping rules.

Each package received the same 50 values of $\lambda$ in the units of
its objective function. The times are the medians of three calls on the
same data. They exclude the time spent choosing a stopping tolerance. At
the default settings we compare all complete paths. For the second
comparison we use the first setting in a prespecified sequence that
satisfied the accuracy criteria over the full path.

For a convex problem we compared the objective value with that of a
reference fit computed to high accuracy and evaluated the Karush, Kuhn
and Tucker (KKT) conditions directly from the coefficients. We required
the relative excess in the objective and the relative KKT residual to be
at most $10^{-6}$. MCP is nonconvex. For MCP we used the KKT criterion
alone, since two stationary points can have different objective values.
For prediction the relevant comparison may be at a single penalty. In a
separate simulation with 20 Gaussian and 20 logistic data sets, the
default glmnet fit and a high accuracy reference fit selected the same
penalty by cross validation in all 40 cases. The largest absolute change
in expected prediction loss was 0.0773%. The [lasso
study](https://jaredhuling.org/sparsenal/articles/lasso-accuracy.html)
gives the design and examines the effect of changing the stopping rule
and the assignment to folds on prediction and variable selection.

<img src="man/figures/README-speed-time.png" alt="Median elapsed seconds for 50 solutions against sample size with 1,000 predictors. The columns compare sparsenal with glmnet for Gaussian and logistic lasso and with adelie for group lasso." width="100%" />

The figure follows individual packages as the number of observations
increases with 1,000 predictors. Both axes use logarithmic scales. A
missing point indicates that the package did not return a complete path
or did not meet the criteria for that row. In a separate comparison of
18 Gaussian, logistic and Poisson lasso fits with each package choosing
its own penalty sequence, glmnet took less time in 9 fits, sparsenal in
8, and the recorded times were equal in 1. These calls can differ in
both the number and the range of penalty values.

For the group lasso with 1,000 observations and 3,000 predictors, 50
fits took 0.074 seconds with sparsenal and 0.059 with adelie at the
default settings. With the common accuracy criteria the times were 0.079
seconds with sparsenal and 0.501 with adelie, the fastest other package
that met both criteria.

The table gives seconds at 3,000 observations. Parentheses give the
largest relative KKT residual at the default settings. Each comparison
uses the fastest eligible alternative for that column. A blank entry
indicates that no path qualified.

| Model/Penalty | p | sparsenal, default | Other, default | sparsenal, common criteria | Other, common criteria |
|:---|---:|---:|---:|---:|---:|
| Lasso | 1,000 | 0.067 (5e-15) | glmnet 0.097 (1e-3) | 0.072 | glmnet 97 |
| Logistic lasso | 1,000 | 0.16 (2e-7) | glmnet 0.28 (1e-4) | 0.15 | glmnet 25 |
| Group lasso | 1,000 | 0.40 (2e-8) | adelie 0.12 (1e-3) | 0.31 | gglasso 33 |
| MCP | 1,000 | 0.068 (7e-15) | ncvreg 0.94 (2e-3) | 0.071 | ncvreg 70 |
| Fused lasso on a line | 500 | 0.048 (1e-11) | fusednet 0.17 (3e-4) | 0.048 | fusednet 0.25 |
| Fused lasso for a signal | length 3,000 | 0.007 (5e-12) | fusednet 0.004 (1e-12) | 0.008 | fusednet 0.004 |
| Huber lasso | 1,000 | 0.32 (6e-12) | hqreg 0.92 (2e-1) | 0.33 |  |

For the Gaussian lasso in the table, the time for glmnet increased from
0.097 seconds at the default setting to 0.476 seconds with the objective
criterion alone, and to 96.91 seconds with both criteria. With the
covariance algorithm the corresponding times were 0.255, 0.325 and
19.219 seconds. For the default algorithm 81% of the passes at the
strict setting occurred at the last ten penalties. Five fold cross
validation at the default settings chose penalty 32 of 50. It took 0.565
seconds with glmnet and 0.395 seconds with sparsenal. The corresponding
estimates of expected squared prediction error were 2.12189 and 2.12176.

### Fused lasso on graphs and images

Consider a Gaussian regression with 3,000 observations and one predictor
at each site of a $30 \times 30$ grid. The [fused lasso on a
grid](https://jaredhuling.org/sparsenal/articles/fusion.html#images)
penalizes the sum of the absolute differences between coefficients at
neighboring sites. For the 900 coefficients there are 1,740 such
differences, one for each horizontal or vertical edge. We fitted the
model at 30 values of $\lambda$, which controls how strongly we penalize
these differences. For all 30 fits together, sparsenal took **0.353
seconds** and genlasso took **501.425 seconds**. The sparsenal solver
fits the model at the requested values of $\lambda$. The genlasso solver
computes the full piecewise linear path down to the smallest requested
value and then extracts the 30 solutions.

<picture>
<source media="(max-width: 680px)" srcset="man/figures/README-graph-fusion-small.png" />
<img src="man/figures/README-graph-fusion.png" alt="Time in seconds on a log scale for graph fused lasso regression with 3,000 observations and 100 to 2,500 predictors. sparsenal completed all 15 paths. genlasso took longer on the 11 completed pairs and reached the 600-second limit on both the grid and the map at 1,600 and 2,500 predictors." width="100%" />
</picture>

For each graph and number of predictors we simulated one data set with
3,000 observations. On the tree we penalized differences between each
parent and its children. On the map we joined each site to its five
nearest neighbors. Both packages used their default stopping rules in
this [December 2026
study](https://jaredhuling.org/sparsenal/articles/benchmark.html#fusion-patterns).

<details>

<summary>

Times and objective agreement for all 15 graph regressions
</summary>

The sparsenal solver completed all 15 paths. On the 11 paths that
genlasso also completed, the objective values differed by less than
$10^{-14}$ relative to the smaller value at each $\lambda$. The table
gives median times in seconds. We timed three calls on the same data
unless a call took more than 10 seconds, in which case we stopped
repeating the fit. The time limit was 600 seconds per call.

| Graph                | Predictors | sparsenal |   genlasso |
|:---------------------|-----------:|----------:|-----------:|
| Binary tree          |        100 |     0.009 |      0.562 |
| Binary tree          |        400 |     0.031 |      4.809 |
| Binary tree          |        900 |     0.109 |     34.585 |
| Binary tree          |      1,600 |     0.095 |      4.487 |
| Binary tree          |      2,500 |     0.348 |    225.295 |
| Square grid          |        100 |     0.011 |      1.220 |
| Square grid          |        400 |     0.046 |     48.733 |
| Square grid          |        900 |     0.353 |    501.425 |
| Square grid          |      1,600 |     1.220 | Time limit |
| Square grid          |      2,500 |     3.565 | Time limit |
| Nearest-neighbor map |        100 |     0.014 |      1.612 |
| Nearest-neighbor map |        400 |     0.044 |     56.519 |
| Nearest-neighbor map |        900 |     0.156 |    214.916 |
| Nearest-neighbor map |      1,600 |     0.389 | Time limit |
| Nearest-neighbor map |      2,500 |     0.824 | Time limit |

</details>

For **image denoising**, the same penalty acts on pixel means. It
encourages neighboring pixels to have equal fitted means. For one
simulated $100 \times 100$ image, the 30 fits took 0.507 seconds with
sparsenal and 22.051 seconds with flsa. The genlasso run was incomplete
after 600 seconds.

<details>

<summary>

Time in seconds for all 30 fits at each image size
</summary>

| Pixels     | sparsenal |       flsa |   genlasso |
|:-----------|----------:|-----------:|-----------:|
| 20 by 20   |     0.008 |      0.016 |      2.862 |
| 30 by 30   |     0.020 |      0.069 |     13.629 |
| 50 by 50   |     0.072 |      0.487 |    107.973 |
| 70 by 70   |     0.189 |      3.281 |    398.493 |
| 100 by 100 |     0.507 |     22.051 | Time limit |
| 200 by 200 |     3.967 | Time limit | Time limit |
| 300 by 300 |    14.411 | Time limit | Time limit |

</details>

The last two examples in the opening figure concern **one-dimensional
fusion**. In regression the penalty acts on differences between
consecutive coefficients. In denoising it acts on differences between
consecutive signal means. In this 30-fit study sparsenal was faster than
fusednet at four of five predictor counts in regression. For signal
denoising fusednet was faster at all seven signal lengths.

<details>

<summary>

Time in seconds for 30 fits on a line and for signal denoising
</summary>

| Predictors | sparsenal | fusednet | genlasso |
|-----------:|----------:|---------:|---------:|
|        100 |     0.011 |    0.007 |    0.194 |
|        400 |     0.030 |    0.061 |    2.576 |
|        900 |     0.117 |    0.351 |   70.899 |
|      1,600 |     0.114 |    1.845 |   11.753 |
|      2,500 |     0.255 |    9.821 |  349.777 |

| Signal length | sparsenal |  flsa | fusednet | genlasso |
|--------------:|----------:|------:|---------:|---------:|
|         1,000 |     0.006 | 0.002 |    0.001 |    0.301 |
|         3,000 |     0.009 | 0.004 |    0.002 |    1.500 |
|        10,000 |     0.019 | 0.010 |    0.005 |    2.523 |
|        30,000 |     0.048 | 0.031 |    0.017 |    5.952 |
|       100,000 |     0.201 | 0.180 |    0.051 |    4.040 |
|       300,000 |     0.522 | 0.646 |    0.257 |   13.545 |
|     1,000,000 |     1.661 | 2.679 |    0.574 |   47.473 |

</details>

### Structured penalties and Cox models

We fitted paths of 30 solutions using the packages’ default stopping
tolerances. We used the same values of $\lambda$ in the units of each
loss. The [structured
comparison](https://jaredhuling.org/sparsenal/articles/benchmark.html#structured-comparisons)
gives the design of the study, any changes to iteration limits and the
objective values.

In the first row the predictors form a $20 \times 20$ grid. The call to
quadrupen included a coefficient penalty of $10^{-10}$. For each package
we evaluated the fused lasso objective at every $\lambda$ and compared
it with the smallest of the three values at that $\lambda$. The largest
relative excess was below $10^{-14}$ for sparsenal and genlasso and
12.92 percent for quadrupen.

For overlapping groups the direct penalty acts on the original groups of
coefficients, whereas the latent penalty selects groups of predictors
through a decomposition of the coefficient vector.

<img src="man/figures/README-structured-speed.png" alt="Time of each other package divided by the time of sparsenal in 19 problems with fusion penalties, overlapping groups, groups, and Cox models." width="100%" />

Each point represents one package. A value above 1 favors sparsenal. If
a row has several package names, the order of the names corresponds to
the points from left to right.

<details>

<summary>

Times in seconds
</summary>

| Model/Penalty | Size | sparsenal | Other packages |
|:---|:---|---:|:---|
| Fused lasso on a grid | n = 1,200, p = 400 | 0.035 | genlasso 22, quadrupen 26 |
| Fused lasso for an image | 50 by 50 | 0.075 | flsa 0.93, genlasso 91 |
| Fused lasso on a line | n = 3,000, p = 500 | 0.036 | fusednet 0.093, genlasso 6.2, quadrupen 40 |
| Fused lasso on a line | n = 200, p = 1,000 | 0.013 | fusednet 0.33, genlasso 1.7, quadrupen 2.5 |
| Logistic fused lasso on a line | n = 1,000, p = 300 | 0.049 | fusednet 0.33 |
| Cox fused lasso on a line | n = 1,000, p = 300 | 0.045 | fusednet 0.22 |
| Fused lasso for a signal | length 100,000 | 0.12 | fusednet 0.043, flsa 0.12, genlasso 3.7 |
| Linear trend filtering | length 1,000 | 0.004 | genlasso 0.21 |
| Overlapping group lasso, direct | n = 5,000, p = 200 | 0.044 | vennLasso 0.024 |
| Overlapping group lasso, direct | n = 200, p = 2,000 | 1.6 | vennLasso 3.7 |
| Logistic overlapping group lasso, direct | n = 5,000, p = 200 | 0.36 | vennLasso 13 |
| Cox overlapping group lasso, direct | n = 1,000, p = 200 | 0.13 | vennLasso 3.1 |
| Overlapping group lasso, latent | n = 5,000, p = 200 | 0.035 | adelie 0.037, gglasso 0.22, sparsegl 0.24 |
| Overlapping group lasso, latent | n = 200, p = 2,000 | 0.035 | adelie 0.011, sparsegl 0.060, gglasso 0.064 |
| Logistic overlapping group lasso, latent | n = 5,000, p = 200 | 0.19 | adelie 0.23, gglasso 0.33, sparsegl 0.34 |
| Group MCP | n = 300, p = 2,000 | 0.072 | grpreg 0.13 |
| Sparse group lasso | n = 300, p = 2,000 | 0.017 | sparsegl 0.053 |
| Lasso for a Cox model | n = 2,000, p = 500 | 0.091 | glmnet 0.12, adelie 0.19, ncvreg 0.59 |
| Lasso for a Cox model | n = 300, p = 2,000 | 0.017 | glmnet 0.036, adelie 0.047, ncvreg 0.13 |

</details>

The variation across data sets can be substantial. With 2,000 predictors
and the direct overlapping group penalty, the times ranged from 0.51 to
8.1 seconds for sparsenal and from 3.5 to 4.2 seconds for vennLasso
across 20 data sets. For group MCP with 300 observations and 2,000
predictors, the largest relative excess of the sparsenal objective over
the smaller of the two fitted objectives was 1.04 percent. The
[benchmark
article](https://jaredhuling.org/sparsenal/articles/benchmark.html)
gives the results for both implementations and both dimensions.

## Inference after selection

Ordinary tests are invalid when the predictors were selected from the
same data, because a selected predictor looks associated with the
response partly by chance.
[`infer()`](https://jaredhuling.org/sparsenal/reference/infer.html)
computes intervals and p-values that account for the selection, for
single predictors and also for merged levels and whole terms of a
formula, as in the [example
above](#four-kinds-of-structure-in-one-model).

In the simulation below, the response is pure noise in each of 1,000
data sets (100 observations, 20 predictors). Predictors are selected by
the lasso, and the first selected one is tested at the 5% level. The
rates are for the data sets in which at least one predictor is selected,
and a valid test rejects in about 5% of them.

<img src="man/figures/README-inference.png" alt="Rejection rates of nominal 5% tests of a selected noise predictor: 53% for least squares and 3% for randomized splitting after cross-validation; 22% for least squares and 6% for conditional inference at a fixed value of lambda." width="100%" />

`infer()` uses one of two methods, depending on the fit:

| Method | Used for | How it works | Cost |
|:---|:---|:---|:---|
| Randomized splitting, [`split_infer()`](https://jaredhuling.org/sparsenal/reference/split_infer.html) | cross-validated fits and most other fits | Noise is added to divide the response into two independent copies. The selection, including cross-validation, is repeated on one copy, and the estimates come from the other. | Each step uses a noisier response, so weak effects are missed more often. |
| Conditional inference, [`lasso_infer()`](https://jaredhuling.org/sparsenal/reference/lasso_infer.html) and [`genlasso_infer()`](https://jaredhuling.org/sparsenal/reference/genlasso_infer.html) | the lasso and generalized lasso for a Gaussian response, at a value of λ fixed in advance | All the data are used, and inference is conditioned on the event that this model was selected. | Intervals can be very long. |

Randomized splitting is available for linear, logistic, Poisson and
Gamma regression with all penalties except the generalized TWIN and some
group fused models, but not for Cox models. The results are approximate
when the noise level is estimated from the data. The article on
[inference after
selection](https://jaredhuling.org/sparsenal/articles/post-selection-inference.html)
explains both methods and their assumptions.

## Nonlinear effects

[`fit_additive()`](https://jaredhuling.org/sparsenal/reference/fit_additive.html)
fits a smooth curve for each selected predictor. The predictors and the
flexibility of the curves are chosen by cross-validation on half of the
rows, and the selected curves are refit on the other half, so the
confidence bands and tests on that half are valid after selection. The
Boston housing data give the median home value and neighborhood
characteristics of 506 census tracts.

``` r
data(Boston, package = "MASS")
homes <- transform(Boston, crim = log(crim))   # crime rate is strongly skewed
fit <- fit_additive(medv ~ lstat + rm + dis + crim + nox + ptratio + tax + indus + zn + age + rad,
                    data = homes, penalty = "mcp", seed = 20261108)
```

8 of the 11 predictors are selected. On the held-out half, the curves of
the share of lower-status residents, rooms per dwelling, distance to
employment centers, log crime rate, and property tax rate depart
significantly from straight lines (Holm-adjusted p \< 0.05, from
`infer(fit)`).

``` r
plot(fit, terms = c("lstat", "rm", "dis", "crim"), target = "inference", interval = "simultaneous",
     labels = lab, response_label = "Median home value ($1000s)") +
  ggplot2::labs(title = NULL, subtitle = NULL, caption = NULL)
```

<img src="man/figures/README-boston-plot-1.png" alt="Estimated effects of four predictors on median home value with simultaneous confidence bands." width="100%" />

## Outlying responses

Under squared-error loss, a few extreme responses can distort the whole
fit.
[`cv_robust()`](https://jaredhuling.org/sparsenal/reference/cv_robust.html)
uses Huber loss instead, which is quadratic for small residuals and
linear for large ones, so the influence of any one observation is
bounded. The Huber threshold is set from a robust estimate of the noise
scale. To show the effect, we add \$40,000 to the median home value of
5% of the Boston tracts and refit with each loss.

``` r
vars <- c("lstat", "rm", "dis", "crim", "nox", "ptratio", "tax", "indus", "zn", "age", "rad")
x <- scale(as.matrix(Boston[, vars])); y <- Boston$medv
set.seed(20261108)
bad <- sample(nrow(x), 25)                      # 25 of 506 tracts
y_bad <- y; y_bad[bad] <- y_bad[bad] + 40
fit_sq  <- cv.sparsenal(x, y_bad)               # squared-error loss
fit_hub <- cv_robust(x, y_bad, seed = 20261108)  # Huber loss
```

<img src="man/figures/README-robust-shift-1.png" alt="Distance between coefficients fitted to corrupted and original data as the corruption grows, for squared-error and Huber loss." width="100%" />

As the corruption grows, the squared-error coefficients differ more from
their fit to the clean data (a distance of 4.9 at \$80,000), while the
Huber coefficients differ by 0.63 or less.

## Survival data

For a time to an event that is censored for some observations,
`family = "cox"` fits the Cox proportional hazards model, with nearly
all of the penalties above. The example uses a clinical trial of primary
biliary cholangitis (`pbc` in the survival package). The histologic
stage of the disease is an ordered factor, and `fuse(stage)` estimates
which neighboring stages have the same hazard.

``` r
library(survival)
trial <- na.omit(pbc[1:312, ])
trial$stage <- factor(trial$stage, ordered = TRUE)
set.seed(20261224)
cvcox <- cv.sparsenal(Surv(time, status == 2) ~ fuse(stage) + age + sex + log(bili) + albumin + log(protime) + log(copper) +
                        log(ast) + platelet + edema + trt, data = trial, family = "cox")
summary(cvcox)
#> Cox model, structured terms with the lasso penalty, at lambda = 0.1181 (lambda.1se)
#>   Surv(time, status == 2) ~ fuse(stage) + age + sex + log(bili) + albumin + log(protime)
#>       + log(copper) + log(ast) + platelet + edema + trt
#>   Partial likelihood deviance (Verweij and van Houwelingen): 4.26 (standard error 0.0474)
#> 
#> fuse(stage): 4 levels in 2 sets; coefficients are differences from 1
#>     coefficient  levels
#>          0.0000  1, 2, 3
#>          0.1156  4
#> 
#> Columns in no term: 6 of 10 columns selected
#>           column coefficient
#>     log(protime)      0.7420
#>        log(bili)      0.5880
#>            edema      0.5731
#>          albumin     -0.3290
#>      log(copper)      0.1417
#>              age      0.0080
```

Observation weights, offsets and strata (a separate baseline hazard in
each stratum) are supported, and λ is chosen by the cross-validated
partial likelihood or by the concordance index (`type.measure = "C"`).
The [Cox
regression](https://jaredhuling.org/sparsenal/articles/cox.html) article
demonstrates each penalty on these data.

## Algorithms

The name combines *sparse* with *SSNAL*, the semismooth Newton augmented
Lagrangian method of Li, Sun and Toh (2018), later extended to other
penalties. SSNAL is a second order method, so it uses curvature
information as well as the gradient. It thus converges in a small number
of iterations, reaches high accuracy solutions at little extra cost, and
tends to still converge rapidly with highly correlated predictors unlike
coordinate descent and proximal gradient. Newton steps are generally
expensive, yet for a sparse solution each step involves only the active
coefficients, making its use for sparse regression methods efficient.
sparsenal also rapidly checks each solution on the path against the
optimality conditions, to within `tol`.

Over time, the package has come to use several algorithms, because the
structure of a penalty determines which one is fastest. Most paths are
now computed with active-set Newton methods, which solve the equations
for the coefficients, groups or fused regions that are currently
nonzero, and then check which others need to be added. Because
consecutive values of λ have similar solutions, few changes are needed
at each one, and much of the earlier computation can be reused. The
basic algorithm for the lasso is that of Osborne, Presnell and Turlach
(2000). Coordinate descent is used for the MCP and TWIN penalties on
individual coefficients and in some other cases, and SSNAL for trend
filtering, the spike-and-slab lasso and solutions that the other
algorithms do not compute to the required accuracy.

Every solution is subject to the same check of the optimality
conditions, and the algorithm used at each λ is reported by
`sparsenal_diagnostics(fit)`. The article on [mathematical
details](https://jaredhuling.org/sparsenal/articles/mathematical-details.html)
defines the estimates and derives the algorithms, and the article on
[computational
details](https://jaredhuling.org/sparsenal/articles/computational-details.html)
explains how the paths are computed quickly.

<details>

<summary>

Sources of the methods
</summary>

Li, Sun and Toh (2018a) developed SSNAL for the lasso: an augmented
Lagrangian method on the dual problem, with subproblems solved by a
semismooth Newton method. Because the generalized Jacobian of soft
thresholding is zero off the active set (second-order sparsity), each
Newton step uses only the active columns of the design. Li, Sun and Toh
(2018b) applied the method to the fused lasso problems that arise inside
a level-set method, and Zhang, Zhang, Sun and Toh (2020) to the sparse
group lasso. Adaptive sieving, in which smaller problems are solved on
working sets and coordinates that violate the full optimality conditions
are added, follows Yuan, Lin, Sun and Toh (2025). The extensions of
SSNAL to a general difference matrix, non-Gaussian responses and
nonconvex penalties are ours; to our knowledge their convergence has not
been analyzed.

The active-set algorithm for the lasso is close to the one of Osborne,
Presnell and Turlach (2000), and Roth and Fischer (2008) extended that
algorithm to the group lasso for generalized linear models.

The TWIN penalty is from Dai and Huling (2018). For overlapping groups,
the direct form penalizes the sum of the norms of the groups of
coefficients, so that the zero coefficients form a union of groups
(Jenatton, Audibert and Bach, 2011). The latent form of Jacob, Obozinski
and Vert (2009) writes the coefficients as a sum of vectors, each
supported on one group, so that the nonzero coefficients form a union of
groups; it is fit by duplicating the predictors that belong to several
groups, as in Obozinski, Jacob and Vert (2011).

Li, X., Sun, D. and Toh, K.-C. (2018a). A highly efficient semismooth
Newton augmented Lagrangian method for solving lasso problems. *SIAM
Journal on Optimization*, 28(1), 433 to 458.
<https://doi.org/10.1137/16M1097572>

Li, X., Sun, D. and Toh, K.-C. (2018b). On efficiently solving the
subproblems of a level-set method for fused lasso problems. *SIAM
Journal on Optimization*, 28(2), 1842 to 1866.
<https://doi.org/10.1137/17M1136390>

Zhang, Y., Zhang, N., Sun, D. and Toh, K.-C. (2020). An efficient
Hessian based algorithm for solving large-scale sparse group lasso
problems. *Mathematical Programming*, 179, 223 to 263.
<https://doi.org/10.1007/s10107-018-1329-6>

Osborne, M. R., Presnell, B. and Turlach, B. A. (2000). On the LASSO and
its dual. *Journal of Computational and Graphical Statistics*, 9(2), 319
to 337. <https://doi.org/10.1080/10618600.2000.10474883>

Roth, V. and Fischer, B. (2008). The group-lasso for generalized linear
models: uniqueness of solutions and efficient algorithms. In
*Proceedings of the 25th International Conference on Machine Learning*,
848 to 855. <https://doi.org/10.1145/1390156.1390263>

Yuan, Y., Lin, M., Sun, D. and Toh, K.-C. (2025). Adaptive sieving: a
dimension reduction technique for sparse optimization problems.
*Mathematical Programming Computation*, 17(3), 585 to 616.
<https://doi.org/10.1007/s12532-025-00282-2>

Dai, X. and Huling, J. D. (2018). Selection and estimation optimality in
high dimensions with the TWIN penalty. *arXiv preprint*
arXiv:1806.01936. <https://doi.org/10.48550/arXiv.1806.01936>

Jenatton, R., Audibert, J.-Y. and Bach, F. (2011). Structured variable
selection with sparsity-inducing norms. *Journal of Machine Learning
Research*, 12(84), 2777 to 2824.
<https://jmlr.org/papers/v12/jenatton11b.html>

Jacob, L., Obozinski, G. and Vert, J.-P. (2009). Group lasso with
overlap and graph lasso. In *Proceedings of the 26th Annual
International Conference on Machine Learning*, 433 to 440.
<https://doi.org/10.1145/1553374.1553431>

Obozinski, G., Jacob, L. and Vert, J.-P. (2011). Group lasso with
overlaps: the latent group lasso approach. *arXiv preprint*
arXiv:1110.0413. <https://doi.org/10.48550/arXiv.1110.0413>

</details>

## Documentation

The [gallery](https://jaredhuling.org/sparsenal/articles/gallery.html)
applies the penalties to data from several fields, including [births on
each day of the
year](https://jaredhuling.org/sparsenal/articles/births.html),
[insurance coverage across
counties](https://jaredhuling.org/sparsenal/articles/county.html) and
[across
states](https://jaredhuling.org/sparsenal/articles/stratified.html), [an
X-ray image of a galaxy
cluster](https://jaredhuling.org/sparsenal/articles/bullet-cluster.html)
and [lung
function](https://jaredhuling.org/sparsenal/articles/spirometry.html).

[Getting
started](https://jaredhuling.org/sparsenal/articles/sparsenal.html) ·
[Gallery](https://jaredhuling.org/sparsenal/articles/gallery.html) ·
[Fusion
penalties](https://jaredhuling.org/sparsenal/articles/fusion.html) ·
[Overlapping
groups](https://jaredhuling.org/sparsenal/articles/overlapping-groups.html)
· [Hyperparameter
tuning](https://jaredhuling.org/sparsenal/articles/choosing-lambda.html)
· [Inference after
selection](https://jaredhuling.org/sparsenal/articles/post-selection-inference.html)
· [Cox regression](https://jaredhuling.org/sparsenal/articles/cox.html)
· [Benchmark](https://jaredhuling.org/sparsenal/articles/benchmark.html)
· [Mathematical
details](https://jaredhuling.org/sparsenal/articles/mathematical-details.html)
· [Computational
details](https://jaredhuling.org/sparsenal/articles/computational-details.html)
· [Function reference](https://jaredhuling.org/sparsenal/reference/)

### Main functions

| Task | Functions |
|:---|:---|
| Fit a path of λ values | [`sparsenal()`](https://jaredhuling.org/sparsenal/reference/sparsenal.html) |
| Choose λ by cross-validation | [`cv.sparsenal()`](https://jaredhuling.org/sparsenal/reference/cv.sparsenal.html) |
| Write penalties in a formula | [`fuse()`, `group()`, `hierarchy()`, `lasso()`](https://jaredhuling.org/sparsenal/reference/formula_terms.html) |
| Use the fit | [`coef()`](https://jaredhuling.org/sparsenal/reference/coef.cv.sparsenal.html), [`predict()`](https://jaredhuling.org/sparsenal/reference/predict.cv.sparsenal.html), [`plot()`](https://jaredhuling.org/sparsenal/reference/plot.cv.sparsenal.html) |
| Build a difference penalty | [`fusion_matrix_1d()`](https://jaredhuling.org/sparsenal/reference/fusion_matrix_1d.html), [`trendfilter_matrix()`](https://jaredhuling.org/sparsenal/reference/trendfilter_matrix.html), [`graph_diff_matrix()`](https://jaredhuling.org/sparsenal/reference/graph_diff_matrix.html) |
| Nonlinear effects | [`fit_additive()`](https://jaredhuling.org/sparsenal/reference/fit_additive.html) |
| Effects shared across subpopulations | `fuse(x, by = group)` in a formula; [`sharing_model()`](https://jaredhuling.org/sparsenal/reference/sharing_model.html), [`fit_sharing()`](https://jaredhuling.org/sparsenal/reference/fit_sharing.html) |
| Outlying responses | [`cv_robust()`](https://jaredhuling.org/sparsenal/reference/cv_robust.html), [`fit_robust()`](https://jaredhuling.org/sparsenal/reference/fit_robust.html) |
| Censored survival times | [`sparsenal()`](https://jaredhuling.org/sparsenal/reference/sparsenal.html) and [`cv.sparsenal()`](https://jaredhuling.org/sparsenal/reference/cv.sparsenal.html) with `family = "cox"` |
| Intervals and p-values after selection | [`infer()`](https://jaredhuling.org/sparsenal/reference/infer.html) |
| Check a fit | [`sparsenal_diagnostics()`](https://jaredhuling.org/sparsenal/reference/sparsenal_diagnostics.html) |
| See which penalties are available for each response type | [`sparsenal_capabilities()`](https://jaredhuling.org/sparsenal/reference/sparsenal_capabilities.html) |

## Development

Developed by Jared Huling. Development was assisted by Claude, primarily
Opus 5.5.
