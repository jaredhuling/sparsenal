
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

sparsenal is written to be fast for each of its penalties, including on
large data sets. The figure compares its computing time with that of the
fastest other package on simulated data. sparsenal is faster to the
right of the line marked “same”.

<img src="man/figures/README-speed.png" alt="Time of the fastest other package divided by the time of sparsenal for ten models, at default settings and at the same accuracy." width="100%" />

*Each dot is one data set, with 1,000 to 300,000 observations and 100 to
30,000 predictors, and each vertical bar is a median. Times are for 50
values of λ (30 for overlapping groups, trees, grids and maps) on one
core. At the default settings, several of the other packages stop at a
looser accuracy. genlasso computes exact solutions, so its times are the
same in both panels. For overlapping groups, only the objective is
compared.*

- **Lasso.** With default settings, glmnet takes 1.3 to 11.4 times as
  long. When both are run to the same accuracy, it takes at least 21
  times as long, with a median of about 200.
- **Logistic lasso.** The faster of glmnet and adelie takes 1.04 to 2.0
  times as long with default settings, and 3.8 to 170 times as long at
  the same accuracy.
- **MCP.** ncvreg takes 6.5 to 15 times as long with default settings.
- **Overlapping groups.** For logistic and Cox models, vennLasso takes
  24 to 103 times as long with default settings, and 58 to 572 times as
  long at the same accuracy. With 100,000 observations and 200
  predictors, sparsenal fits the logistic model in 6.2 seconds.
  vennLasso takes 6.8 minutes with default settings and 59 minutes at
  the same accuracy. For linear models, vennLasso is 1.5 to 2.4 times as
  fast as sparsenal with default settings, and it is also faster at the
  same accuracy with 3,000 or more observations.
- **Fused lasso.** genlasso takes 7 to 650 times as long when the
  coefficients are fused on a tree, 110 to more than 1,400 times as long
  on a grid, and 115 to more than 1,500 times as long on a map of
  neighboring locations. sparsenal takes about 2 seconds on each of the
  three with 300,000 observations and 400 predictors.

Over all sizes tested, including signals without predictors, sparsenal
is faster at 80 of 104 with default settings, and at 83 of the 95 at
which another package reaches the same accuracy. Other packages are
faster in some problems: adelie and grpreg for the group lasso with
default settings and up to 30,000 observations, hqreg for the Huber
lasso at four of nine sizes with default settings, fusednet for
coefficients fused along a line when there are many more observations
than predictors and for signals without predictors, vennLasso for
overlapping groups in a linear model, and glmnet with default settings
on 10 of 18 further simulated designs. [Speed and
accuracy](#speed-and-accuracy) has the details.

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
#>   y ~ fuse(state, neighbors = borders) + fuse(age) + group(splines::bs(dose, df
#>       = 6)) + hierarchy((x1 + x2 + x3 + x4)^2)
#>   Mean-Squared Error: 1.00 (standard error 0.0263)
#>   Intercept: -0.805
#> 
#> fuse(state, neighbors = borders): 48 levels in 5 sets; coefficients are differences from AL
#>     coefficient  levels
#>           0.000  AL, AR, FL, GA, LA, MS, NC, SC, TN, TX
#>           0.131  OK
#>           0.612  NM
#>           0.791  CO, CT, DE, IA, IL, IN, KS, KY, MA, MD, ME, MI, MN, MO, MT,
#>                  ND, NE, NH, NJ, NY, OH, PA, RI, SD, VA, VT, WI, WV, WY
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
#> Structure selected again on a randomized copy of the response (noise ratio 1),
#> lambda.1se = 0.1302; estimates from the other copy.
#> Intervals have level 95%.
#> 
#> fuse(state, neighbors = borders): joint test p < 0.001 (3 df)
#>    estimate      low     high        p  
#>           0                             AL, AR, FL, GA, LA, MS, NC, SC, TN, TX
#>        0.50     0.17     0.83    0.003  NM, OK
#>        1.14     0.98     1.30   <0.001  CO, CT, DE, IA, IL, IN, KS, KY, MA, MD,
#>                                         ME, MI, MN, MO, MT, ND, NE, NH, NJ, NY,
#>                                         OH, PA, RI, SD, VA, VT, WI, WV, WY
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

Each fit reports whether its coefficients satisfy the optimality
(Karush-Kuhn-Tucker, KKT) conditions to within `tol` (set to 10⁻⁶ by
default), and
[`sparsenal_diagnostics()`](https://jaredhuling.org/sparsenal/reference/sparsenal_diagnostics.html)
shows the check for every λ. Stopping rules differ across packages, so
the
[benchmark](https://jaredhuling.org/sparsenal/articles/benchmark.html)
compares speed at matched accuracy: each package runs at successively
tighter thresholds, and its time is that of the first run whose
objective and KKT residual are both within 10⁻⁶ of the exact solution at
every λ. The MCP objective has several local solutions, and two packages
can stop at different ones, so only the KKT residual is compared for
MCP.

<img src="man/figures/README-speed-time.png" alt="Seconds against the number of observations for the lasso, the logistic lasso and the fused lasso on a grid." width="100%" />

*Time for a path of 50 values of λ (30 for the grid) on one core of an
Apple M4 Max, with 1,000 predictors for the two lassos and 400 for the
grid. sparsenal is at its default settings, at which it reaches the
accuracy of 10⁻⁶ described above. glmnet is shown at its default
settings and at the first setting at which it reaches this accuracy.
genlasso was stopped after 10 minutes at 100,000 observations.*

The packages in this benchmark are adelie, biglasso, fusednet, genlasso,
gglasso, glmnet, grpreg, hqreg, ncvreg, sparsegl and vennLasso; the
[figure below](#structured-penalties-and-cox-models) has further
packages for the fused lasso and overlapping groups. Over all sizes (n
from 1,000 to 300,000, p from 100 to 30,000, and signals up to length
100,000), sparsenal is faster at this accuracy at 83 of the 95 sizes at
which another package reaches it, and at least ten times as fast at 66
of them. At the other twelve sizes, fusednet is faster for signals and
for the fused lasso on a line with at least 30,000 observations, and
vennLasso is faster for overlapping groups in linear models with at
least 3,000 observations. When only the objective has to match, which is
a weaker requirement, sparsenal is faster at 88 of 101 sizes. For
overlapping groups, only the objective is compared in these counts.

The default settings of the coordinate descent packages stop at a looser
accuracy, which saves them time. sparsenal, at its own default settings,
is nevertheless faster at every size of the lasso and the logistic
lasso: glmnet takes 1.3 to 11.4 times as long for the lasso, and the
faster of glmnet and adelie takes 4 to 104 percent longer for the
logistic lasso. The order depends on the design, however. On 18 other
simulated designs in the benchmark article, with linear, logistic and
Poisson models, glmnet is faster at its default settings on 10. These
include the designs with sparse predictor matrices and most of the
designs with n = 500 and p = 100 or n = 200 and p = 5,000. For the fused
lasso on a line, sparsenal is faster than genlasso at every size, and
faster than fusednet in regressions with up to 10,000 observations.
fusednet is 2.1 to 6.9 times as fast as sparsenal in regressions with
more observations and 1.2 to 3.3 times as fast for signals. Other
patterns, such as grids, are in the [section on structured
penalties](#structured-penalties-and-cox-models), since fusednet does
not have them. sparsenal is faster than ncvreg for MCP at every size
where ncvreg returns the full path. With n = p = 1,000 the path of
ncvreg ends early, after 0.85 seconds, and sparsenal needs 1.4 seconds
for the full path. For the group lasso with n up to 30,000, sparsenal is
slower and takes 1.1 to 4.1 times as long as adelie or grpreg; at the
two larger values of n it is faster. For the Huber lasso hqreg is faster
at 4 of 9 sizes, but its default solutions are far from optimal, with
KKT residuals above 0.05. Solutions at a looser accuracy often predict
about as well, but the selected predictors can differ, which matters for
inference after selection. The
[benchmark](https://jaredhuling.org/sparsenal/articles/benchmark.html)
shows every package and size.

The times of sparsenal in this section do not use Apple’s Accelerate
library, which is only available on Macs. On a Mac with an Apple
processor and macOS 15 or later, sparsenal uses this library for large
matrix products by default. In this benchmark, that made it 1.0 to 1.8
times as fast for the models without fusion, and 2.4 to 3.2 times as
fast for fused lasso regressions with 10,000 or more observations. The
solutions are the same up to rounding. Among the packages compared here,
the versions of fusednet and quadrupen that CRAN provides for Macs also
use the library, so their times include it. The [benchmark
article](https://jaredhuling.org/sparsenal/articles/benchmark.html#apple-library)
has the times with and without the library. It also compares sparsenal
with fusednet on Linux, where neither uses it: at the same accuracy,
sparsenal is faster there at every fused lasso regression size timed, up
to 100,000 observations, and fusednet is faster for signals.

The table gives the times in seconds at n = 3,000, with the largest KKT
residual over the path in parentheses for the default settings.

| Model | p | sparsenal, default | Fastest other, default | sparsenal, same accuracy | Fastest other, same accuracy |
|:---|---:|---:|---:|---:|---:|
| Lasso | 1,000 | 0.070 (5e-15) | glmnet 0.093 (1e-3) | 0.068 | glmnet 97 |
| Logistic lasso | 1,000 | 0.16 (2e-7) | glmnet 0.27 (1e-4) | 0.15 | glmnet 25 |
| Group lasso | 1,000 | 0.44 (2e-8) | adelie 0.11 (1e-3) | 0.41 | gglasso 32 |
| MCP | 1,000 | 0.068 (7e-15) | ncvreg 0.90 (2e-3) | 0.064 | ncvreg 68 |
| Fused lasso on a line | 500 | 0.047 (1e-11) | fusednet 0.17 (3e-4) | 0.044 | fusednet 0.25 |
| Fused lasso for a signal | length 3,000 | 0.008 (5e-12) | fusednet 0.004 (1e-12) | 0.007 | fusednet 0.004 |
| Huber lasso | 1,000 | 0.34 (6e-12) | hqreg 0.90 (2e-1) | 0.31 | not reached |

### Structured penalties and Cox models

The penalties on differences and on overlapping groups are fit by
solvers written for them, so they can be used at sizes at which general
solvers are slow. The figure compares the times with those of other
packages for a path of 30 values of λ, with every package at its default
settings. It also has the lasso for Cox models.

<img src="man/figures/README-structured-speed.png" alt="Time of each other package divided by the time of sparsenal in 19 problems with fusion penalties, overlapping groups, groups, and Cox models." width="100%" />

*Each dot is one other package, and its position is the time of that
package divided by the time of sparsenal. sparsenal is faster to the
right of the line at 1. Where one label has several names, they are in
the order of the dots. For overlapping groups, the direct form sets
groups of coefficients to zero, and the latent form selects groups.*

<details>

<summary>

Times in seconds
</summary>

| Model | Size | sparsenal | Other packages |
|:---|:---|---:|:---|
| Fused lasso on a line | n = 3,000, p = 500 | 0.038 | fusednet 0.091, genlasso 5.7, quadrupen 37 |
| Fused lasso on a line | n = 200, p = 1,000 | 0.012 | fusednet 0.33, genlasso 1.6, quadrupen 2.4 |
| Logistic fused lasso on a line | n = 1,000, p = 300 | 0.048 | fusednet 0.33 |
| Fused lasso on a grid | n = 1,200, p = 400 | 0.031 | genlasso 22, quadrupen 24 |
| Fused lasso for an image | 50 by 50 | 0.073 | flsa 0.94, genlasso 90 |
| Fused lasso for a signal | length 100,000 | 0.12 | fusednet 0.042, flsa 0.11, genlasso 3.3 |
| Linear trend filtering | length 1,000 | 0.004 | genlasso 0.22 |
| Overlapping group lasso, direct | n = 5,000, p = 200 | 0.039 | vennLasso 0.021 |
| Overlapping group lasso, direct | n = 200, p = 2,000 | 1.5 | vennLasso 3.5 |
| Logistic overlapping group lasso, direct | n = 5,000, p = 200 | 0.31 | vennLasso 12 |
| Overlapping group lasso, latent | n = 5,000, p = 200 | 0.033 | adelie 0.035, gglasso 0.21, sparsegl 0.23 |
| Overlapping group lasso, latent | n = 200, p = 2,000 | 0.030 | adelie 0.010, sparsegl 0.057, gglasso 0.059 |
| Logistic overlapping group lasso, latent | n = 5,000, p = 200 | 0.17 | adelie 0.20, gglasso 0.31, sparsegl 0.36 |
| Group MCP | n = 300, p = 2,000 | 0.064 | grpreg 0.13 |
| Sparse group lasso | n = 300, p = 2,000 | 0.027 | sparsegl 0.054 |
| Cox fused lasso on a line | n = 1,000, p = 300 | 0.046 | fusednet 0.23 |
| Cox overlapping group lasso, direct | n = 1,000, p = 200 | 0.094 | vennLasso 2.8 |
| Lasso for a Cox model | n = 2,000, p = 500 | 0.093 | glmnet 0.12, adelie 0.20, ncvreg 0.59 |
| Lasso for a Cox model | n = 300, p = 2,000 | 0.016 | glmnet 0.037, adelie 0.050, ncvreg 0.14 |

</details>

sparsenal is not the fastest in every problem: fusednet and flsa are
faster for a long signal, adelie for the latent overlapping group lasso
with more predictors than observations, and vennLasso for the direct
form in a linear model with n much larger than p. The group MCP
objective has several local solutions, and at one value of λ sparsenal
stopped at one whose objective was 1 percent higher than that of grpreg.
The times for the direct form with p = 2,000 vary between data sets,
from 0.51 to 7.5 seconds for sparsenal and from 3.3 to 3.9 for vennLasso
over 20 data sets. Packages named in the [comparison of penalty
structures](#penalty-structures-in-other-packages) are left out of the
figure when they do not fit these models as stated (smurf fuses only the
levels of factors) or call a package that is already in it (MLGL uses
gglasso).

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
#>   Surv(time, status == 2) ~ fuse(stage) + age + sex + log(bili) + albumin +
#>       log(protime) + log(copper) + log(ast) + platelet + edema + trt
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
