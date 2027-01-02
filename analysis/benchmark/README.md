# benchmark

The article and README report elapsed times for full paths. The main
comparison uses the same 50 penalty values for every implementation at
each design. The supplementary comparison of ordinary lasso fits uses
each package's own sequence.

## Reading the time ratios in the README

For each model and package, divide the other package's time by the time
for sparsenal on the same data. Take the median of these ratios over
the data sets on which both packages returned all requested fits. In
the common accuracy panel both fits must also meet the stated criteria
at every penalty value. The fraction alongside the median gives the
number of data sets used out of the number studied for that row.

The first two panels use 50 penalty values from the main study, with
a separate logarithmic scale for each stopping rule. The counts in the
text for the full study instead select the fastest eligible alternative
at each size, including one-dimensional fusion and denoising.

The fused lasso panel and the separate graph figure use the December
2026 study. Each path has 30 fits with the packages' usual stopping
rules. For regression we used all five predictor counts at 3,000
observations for each tree, grid, map and line. For denoising we used
all seven image sizes (400 to 90,000 pixels) and all seven signal
lengths (1,000 to 1,000,000 observations). The genlasso call computes
the knots down to the smallest penalty and evaluates the path at the
requested values. An arrow in the graph figure marks a run that was
incomplete at 600 seconds. Time limits are excluded from the ratios.

The command `Rscript analysis/readme/speed_fig.R` draws the graph and
relative time figures at both widths from the stored `fused_n.rds`
and `scaling.rds` files. To repeat the graph study, use
`make -f analysis/Makefile benchmark-fused-n` in a fresh copy before
drawing the figures. The graph results do not enter the counts for the
50-value comparison.

## Reproducing the main comparison

Use a fresh copy with an empty `analysis/benchmark/output` directory.
Use one process, limit numerical libraries to one thread and run on an
otherwise idle machine. The largest designs need several GB of memory.
A full run can take hours. Use the `--quick` option with each of the
first three commands to check the code on small designs first.

```sh
export SPARSENAL_ACCELERATE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
Rscript analysis/benchmark/scaling.R --retime=targets --max-n=100000
Rscript analysis/benchmark/defaults.R --max-n=100000
Rscript analysis/benchmark/summarize_scaling.R
Rscript analysis/readme/speed_fig.R
Rscript analysis/readme/time_fig.R
```

The limit on n includes 54 designs. It excludes six larger designs to
keep working memory within the study budget. The first call at each
setting is scored on the original problem. For each reported criterion
the first qualifying setting in the specified order is timed three times
including the first call. The default time is also a median of three.
For the Gaussian group lasso, a separate fit at the default adelie
tolerance disables early termination and sets the iteration limit to
10 million. Its timing is stored in `complete_group_control`.
The public drivers permit separate runs of defaults and accuracy
comparisons. The reported study reused calls with identical arguments,
rotated the package order and reran measurements affected by competing R
processes. It used the same generators, settings and scoring functions.
Each time is for a single path and excludes the search over settings.
A comparator that returns fewer than 50 points cannot enter the comparison
of complete paths. After an unsuccessful call of more than 120 seconds,
the study stops trying tighter settings for that solver at that design.

For denoising on a line, also inspect `signal_reference`. The table
preserves the package certificate at the requested tolerance of 1e-10,
the independently evaluated optimality residual and an upper bound on
the relative objective error based on a feasible dual. The summarizer
requires the bound to be at most 1e-10 and the common residual to be
at most 1e-6 whenever it uses this check.

For a convex problem we require both the largest signed relative objective
excess and the largest relative KKT residual to be at most the specified
threshold. For MCP we use the residual and also report objective excess.
The article gives the definitions and the comparison by package. Results
in other sections of this file may refer to separate studies.

## Selection and prediction in lasso regression

After the main comparison, run the following commands from the package
root. The first three reuse the original penalty sequences for ten
examples and compare each path with the reference. The last command
compares the predictions and selected variables at a common penalty and
with the penalty selected by cross validation. It also simulates 20
additional data sets for each of Gaussian and logistic regression.
A small check using `--quick` with `decisions.R` runs independently of
the main comparison and writes to a separate folder.

```sh
Rscript analysis/benchmark/selection/study.R
Rscript analysis/benchmark/selection/summarize_study.R
Rscript analysis/benchmark/summarize_selection.R
Rscript analysis/benchmark/selection/decisions.R
```

The fixed sequences in `selection/study.R` require full reference
coefficients. The analysis of expected loss in `selection/decisions.R`
requires glmnet with the `control` argument, as in version 5.2. It
saves one record per training sample under `output/selection/cv-study`
and writes `vignettes/articles/results/benchmark/decisions.rds`. To
repeat a study after changing the settings or package versions use an
empty output directory. The five folds use the same penalty grid and
the same observations across implementations. The supplemental test
sample is generated after all choices are fixed. Expected loss is
calculated from the simulation model.

For the additional check of sensitivity to column order, run
`Rscript analysis/benchmark/selection/order.R` from the package root after
`decisions.R`. This uses the 40 simulated data sets and the original folds,
compares each method with itself and writes `order.csv` under
`analysis/benchmark/output/selection`. With `--quick` it uses one
training sample per family and writes `order-pilot.csv`.

The columns `risk_pct` and `refit_pct` give percentage changes in expected
prediction loss after reversing the predictors. Each uses its own fit
in the original order for the denominator. For the second column we
fit an unpenalized model on the selected variables using the same
training observations. The penalty is still selected for the lasso.
The variable sets are restored to the original order before refitting.
The column `near_tie_pct` compares the validation losses at the two
choices on the original validation curve.

Run `Rscript analysis/benchmark/selection/threshold.R` to compare the
two glmnet thresholds at the penalty chosen by the default fit and
at every other penalty. This script uses the decisions and scaling
results in `vignettes/articles/results/benchmark`. The comparison
includes all ten designs, including the path that exceeded the 30
second limit on refits in the separate selection table. The script
uses the first setting that met the two numerical criteria in the
saved scaling study. It reports any failure to meet the criteria
in a new fit. The complete run can take several minutes. It writes
`threshold.csv` in the same output directory as `order.csv`.
With `--quick` it uses two of the ten designs and writes
`threshold-pilot.csv`.

## Files

- `helpers.R`: design generators, objectives, the KKT residuals, timing and the ladder runner (functions only).
- `run.R`: fits every design over the tolerance ladders and caches one block per design and solver in `output/full/` (or `output/quick/` with `--quick`); `--only=<design>,...` restricts the run to some designs.
- `scaling.R`: time to matched accuracy as n and p grow (lasso against glmnet, Gaussian and binomial; group lasso against grpreg; Gaussian MCP against ncvreg; fused lasso against genlasso and fusednet; Huber lasso against hqreg), reusing the designs and ladders of `run.R` with 3 timing runs per point and a 120 s ladder cap; blocks in `output/scaling/` (`make -f analysis/Makefile benchmark-scaling`, several hours); `summarize_scaling.R` writes `vignettes/articles/results/benchmark/scaling.rds` for the README; besides the times to the 1e-6 and 1e-4 targets it records, per package and size, the time to a matched objective alone, to a stationary path (KKT residual alone) and the default-setting time and accuracy (sparsenal's default from the ladder or from `defaults.R`).
- `refresh_scaling.R`: puts new sparsenal ladders and new default fits of every package into `scaling.rds` and keeps the other packages' times to a given accuracy, which take hours; stops if a package version changed. For MCP the same-accuracy measures use the KKT residual alone, because solvers can stop at different local solutions. The default fit of each package also counts toward its same-accuracy times. Last used 2026-12-28, after `summarize_scaling.R`, with every package timed 2026-12-26 to 28 on one machine (glmnet 5.2).
- `accelerate.R`: sparsenal at every scaling point with Apple's Accelerate library off and on, by turns (Mac with an Apple processor; `make -f analysis/Makefile benchmark-accelerate`), and the fused lasso points against fusednet on Linux (`--linux=<BLAS>`), into `vignettes/articles/results/benchmark/accelerate.rds`. Every other benchmark script sets `SPARSENAL_ACCELERATE=0`, so the reported times are without the library. fusednet and quadrupen are the only packages compared whose CRAN versions for Macs call it (checked with `nm -mu`).
- `refresh_fused.R`: puts the fused lasso times of sparsenal and fusednet, timed in one session, into `scaling.rds` and keeps genlasso's (`benchmark-fused`). Last used 2026-12-29.
- `scaling_grid.R`: the points of the scaling benchmark, shared by `scaling.R` and `defaults.R` (functions only).
- `census/`: the lasso census harness: Gaussian, binomial and Poisson lasso on seven simulated designs, one path and 10-fold CV per design, each package at its default and over its ladder to matched accuracy, against glmnet. `census.R --cell=<id>` runs one cell per process (`--list` prints the cells); `par_arm.R --cell=<cv id>` adds the multithreaded comparison (`cv.sparsenal(threads = "auto")` with k threads against `cv.glmnet(parallel = TRUE)` on a PSOCK cluster of k workers). Blocks in `output/census/` (`make -f analysis/Makefile benchmark-census-cell CELL=<id> PAR=1`).
- `import_census.R`: reads the census blocks and the overlapping group lasso timing blocks and writes `vignettes/articles/results/benchmark/census.rds` (`benchmark-census-import`).
- `overlap/`: the overlapping group lasso benchmark. `common.R` defines the designs, the direct and latent objectives and residuals, the solver wrappers and ladders (functions only); `bench.R <design> <family> <forms> <ratio_direct> <ratio_latent> [nlambda] [cap]` runs one design per process, first over each ladder to the first setting at matched accuracy, then 5 interleaved timing samples of the default and matched settings, each after waiting for a quiet machine. Blocks in `output/overlap/` (`make -f analysis/Makefile benchmark-overlap`; smoke run `benchmark-overlap-quick`). Comparators: vennLasso 0.2.0 `oglasso()` (built from source), gglasso, sparsegl and adelie; the diabetes designs need lars.
- `data/tecator/`: the Tecator meat spectra used by the census (`tecator.csv`, built by `prepare.R` from `tecator.txt`, the StatLib source file with Tecator's permission statement).
- `structured.R [--quick] [problem ...]`: fused lasso on a line, a grid, an image and a signal, linear trend filtering, and direct and latent overlapping groups, group MCP, the sparse group lasso and the lasso for Cox models, each against packages that fit the same problem (genlasso, fusednet, penalized, quadrupen, flsa, vennLasso, gglasso, sparsegl, adelie, grpreg, glmnet, ncvreg) at their default settings, with the excess of each objective over the smallest one found. Blocks in `output/structured/`; `--merge` writes `vignettes/articles/results/benchmark/structured.rds` (`make -f analysis/Makefile benchmark-structured`; smoke run `benchmark-structured-quick`). `--overlap-n <family> <n>` times the direct overlapping group lasso against vennLasso with p = 200 for one family and n; `--overlap-n --merge` writes `results/benchmark/overlap_n.rds` for the benchmark article (`benchmark-overlap-n`). `--fused-n <pattern> <n> <p> <package>` times one package on one size of a fused lasso pattern (tree, grid, map, line, image, signal, trend; also logistic and Cox models), `--fused-n --list` lists the runs, and `--fused-n --merge` writes `results/benchmark/fused_n.rds` for the README and the benchmark article (`benchmark-fused-n`).
- `overlap_matched.R <family> <n>`: the first data set of each size of `--overlap-n`, with vennLasso at tolerances from 1e-5 to 1e-10 until its objective is within 1e-6 of the smallest one at every lambda. Blocks in `output/overlap_matched/`; `--merge` writes `results/benchmark/overlap_matched.rds` (`benchmark-overlap-matched`).
- `defaults.R`: accuracy and time at each package's default setting, on every scaling point (scored by `helpers.R`) and on the census lasso cells with each package's own lambda sequence (scored by `census/score.R`); writes `vignettes/articles/results/benchmark/defaults.rds` (`benchmark-defaults`, quiet machine).
- `broad_summary.R`: the comparison against every major package: reads the census cells of `output/census-broad/` and the scaling blocks of `output/scaling-broad/`, prints the README table (one row per penalty and family; for each package the median ratio of its time to sparsenal's at matched accuracy, the number of designs on which it reached 1e-6, and its worst KKT residual at the default), and writes `vignettes/articles/results/benchmark/broad.rds` and `man/figures/README-broad-speed.png` (`benchmark-broad-summary`; the timing stage is `benchmark-broad`).
- `census/summarize_path.R`: the census path cells of `output/census-broad/` for every package, at matched accuracy, at a matched objective alone and at the default, into `vignettes/articles/results/benchmark/census_path.rds` for the benchmark article (`benchmark-census-path-summary`). With `--sparsenal=<cells folder>` it replaces only sparsenal's rows, and with `--defaults=<census folder>` the lasso designs of `defaults.rds` (README and article); last used 2026-12-25.
- `selection/`: the selection comparison for the lasso article. `study.R` refits ten lasso scaling points (glmnet at its default and at the first `thresh` matching the objective, and at the criterion where its time is at most 30 s; sparsenal at `tol` 1e-4 and 1e-6) on the lambda grid of each scaling reference and compares the selected sets with the reference's at every lambda; blocks in `output/selection/`. `summarize_study.R` writes `output/selection/summary.csv`, and `summarize_selection.R` (in this folder) writes `vignettes/articles/results/benchmark/selection.rds` (`benchmark-selection`).
- `speed_plots.R`: the figures with the default-accuracy row, the census speed figure, the default-accuracy figure and the speedup summary (functions only), shared by the README and the article.
- `summarize.R`: merges the blocks and writes `vignettes/articles/results/benchmark/summary.rds` through `write_results()`.
- `output/`: cached blocks (not read by the article).

Run from the package root, one process at a time, under the memory guard:

```
make -f analysis/Makefile benchmark-quick   # smoke run, about 1 minute
make -f analysis/Makefile benchmark         # full run, then summarize.R
```

A killed full run resumes from its cached blocks. Delete (or move aside) the
blocks of a design to rerun it.

## Matched-accuracy rule

1. A reference objective at each lambda of the grid comes from sparsenal at `tol = 1e-10`.
2. Each solver, sparsenal included, is run over a ladder of tightening tolerances.
3. The reported time is that of the first ladder point at which, over the whole
   path, the largest relative objective gap `(F(beta) - F_ref) / |F_ref|` is at
   most 1e-6 and the largest KKT residual is at most 1e-6.
4. If no ladder point qualifies, the solver is reported as not reaching the
   accuracy, with the smallest gap and residual it attained.

The gap is signed, so a solver that reaches a stationary point with a lower
objective than the reference (possible for the nonconvex MCP and SSL) passes
the gap test; the number of such path points is recorded (`n_lower`), as is
the number of points at which a solver is stationary (residual at most 1e-6)
at a higher objective (`n_higher_stationary`), which marks a different local
minimum rather than an inaccurate fit.

A path that a solver returns truncated (fewer lambdas than requested) counts as
not reaching the accuracy at that ladder point.

### Ladders

| solver | settings in order of evaluation |
|---|---|
| sparsenal | `tol` = 1e-4, 1e-5, 1e-6 (default), 1e-7, 1e-8 |
| glmnet | `thresh` = 1e-7 with `maxit` = 1e5 (default), then 1e-8 to 1e-14 with `maxit` = 1e7 |
| grpreg | `eps` = 1e-4 with `max.iter` = 1e4 (default), then 1e-5 to 1e-10 with `max.iter` = 1e6 |
| ncvreg | `eps` = 1e-4 with `max.iter` = 1e4 (default), then 1e-5 to 1e-10 with `max.iter` = 1e6 |
| SSLASSO | `eps` = 1e-3 with `max.iter` = 500 (default), then 1e-4 to 1e-9 with `max.iter` = 1e5 |
| genlasso | `fusedlasso1d(y, minlam = min(lambda))`, an exact path algorithm without a tolerance; coefficients at the grid by `coef(fit, lambda = )` |
| fusednet (scaling.R only) | `thresh` = 1e-7 with `maxit` = 1e5 (default), then 1e-8 to 1e-11 with `maxit` = 1e7; for signals `flsa()`, which is exact |
| hqreg (scaling.R only) | `eps` = 1e-7 with `max.iter` = 1e4 (default), then 1e-8 to 1e-14 with `max.iter` = 1e6 |

For the Huber lasso, sparsenal's `tol` is `fit_robust()`'s `solver_tol`
(`audit_tol` stays at its default 1e-6), and the path is one `fit_robust()`
call with the decreasing `lambda` vector, which warm-starts each point from
the previous one; each point must still pass the original-Huber audit. The
reference uses the default `solver_tol = 1e-9`: each point ends with an
exact-support solve, which gives residuals near 1e-13, while `solver_tol = 1e-10`
made the 1000 x 1000 reference path take 959 s with a worst residual of 2.9e-7
.

For the binomial MCP design, ncvreg is run only at its default and at
`eps = 1e-10`, because it minimizes a different objective (below).

Each ladder point is scored on its first run, then timed five times in total
and the median reported. A ladder ends at its first qualifying point, which is
the reported time. A point whose first run exceeds 300 s without qualifying
also ends the ladder, and its time is that single run (`runs = 1` in the
ladder table). In the reported run this happened for glmnet on the Gaussian
lasso (`thresh = 1e-13`, 559 s), grpreg (`eps = 1e-6`, 301 s) and ncvreg on
the binomial MCP (`eps = 1e-10`, 766 s); tighter settings of those solvers were
not run. The first-qualifying stop was added after the first designs had run,
so the sparsenal and glmnet ladders of `lasso_binomial` continue past their
first qualifying point; the extra points only add to the figure.

Times are elapsed wall times of the fitting call alone (scoring is outside the
timed call), single-threaded, with R's reference BLAS (`meta$blas`). `other_r`
in the ladder table is the largest number of other R processes using more than
half a core during the timing of that point; it is 0 at all 58 ladder points of
the reported results. In the first run another analysis was running R jobs
during the twin and fused lasso designs and the glmnet ladder of the Gaussian
lasso; those blocks were rerun on build 1 (see Reruns below).

### Reruns after solver changes (2026-11-07)

The first full run (about four hours) exposed three slow cases in sparsenal:
the group lasso (59 s), the SSL path at its first spike rate (lambda0 =
lambda1 = 1, uncertified at every tolerance) and the Gaussian lasso at
`tol = 1e-8` (101 s, against 7.6 s at `1e-7`, in the superseded block in
`output/prefix3_2026-11-07/`). Each was traced to the
solver and fixed in the package, with a regression test, before the affected
designs were rerun:

1. Group lasso Newton steps in block coordinate descent, and removal of a fixed
   cap of 1 on the SSNAL penalty parameter in the Gaussian SSL path (build 1).
2. A duality-gap stop for the group lasso, and one extra SSNAL round at the
   convex SSL rung lambda0 = lambda1 when its duality gap fails (build 2).
3. An outer-iteration budget of 30 for the speculative Gram-space SSNAL on
   tall Gaussian lasso designs (build 3).

Each rerun moved the stale blocks aside (not deleted), ran
`run.R --only=<designs>`, then a plain `run.R` pass to rebuild `merged.rds`
from the cache (an `--only` run writes a `merged.rds` with only those designs),
then `summarize.R`. Blocks of the current results, by build:

| blocks | build |
|---|---|
| `lasso_binomial`, `mcp_gaussian`, `mcp_binomial` (all solvers); references of `lasso_gaussian`, `twin_gaussian`, `fused_signal` | original |
| `twin_gaussian` sparsenal, `fused_signal` sparsenal and genlasso, `lasso_gaussian` glmnet | build 1 |
| `group_gaussian`, `ssl_gaussian` (all solvers, references included) | build 2 |
| `lasso_gaussian` sparsenal | build 3 |

None of the changes reaches the code paths of the blocks left from earlier
builds: the group and SSL changes are specific to those penalties, and the Gram
budget applies only when n >= 3p on the Gaussian lasso and MCP paths, while the
Gaussian MCP design is wide. The `lasso_gaussian` reference was kept because it
is certified at `tol = 1e-10` and the cached glmnet gaps were computed against
it. Superseded blocks are in `output/prefix_2026-11-07/` (first run),
`output/prefix2_2026-11-07/` (group and SSL on build 1) and
`output/prefix3_2026-11-07/` (Gaussian lasso sparsenal from the first run);
each folder also holds a copy of the `merged.rds` that preceded its rerun.
Logs are outside the repository.

The SSL change in build 1 (removing the cap of 1) applies to every spike rate
with lambda0 - lambda1 < sqrt(2n), not only to the first. Before it was
adopted it was gated on 16 SSL designs (200 x 1000, 500 x 2000, 1000 x 200 and
300 x 300; correlation 0.5 and 0.8; theta fixed and adaptive; 30 spike rates;
`tol = 1e-6` and `1e-8`) against the previous build, by objective and KKT
residual. Each fit was stationary within its tolerance; on some correlated
designs the paths of the two builds reach different stationary points, with
lower objectives in both directions, which is the expected behavior of a
nonconvex path and was accepted.

## Nonconvex designs

`summary$stationary` gives, for the Gaussian MCP and SSL designs, each solver's
first ladder point whose KKT residual is at most 1e-6 at every lambda and the
number of lambdas at which that stationary path's objective differs from the
reference by more than a relative 1e-6. ncvreg is stationary from `eps = 1e-7`
but reaches a different stationary point at 5 of 50 lambdas (4 lower, 1
higher).

On the SSL design the reference is certified at 47 of 50 values of lambda0.
At values 2, 3 and 47 (lambda0 = 11.2, 21.4 and 469.4) its KKT residual is
below 1e-10 (at most 1.0e-10), but its relative local duality gap is 5.9e-9 to
1.0e-8, above the reference tolerance 1e-10, so the fit does not mark these
points certified. Both quantities are far below the 1e-6 criterion. The set of
such values changed between builds ({1, 2, 3, 10} in the first run, {2} on
build 1, {2, 3, 47} on build 2). At `tol = 1e-4`, sparsenal's path is stationary to its
tolerance but follows a different local minimum from the fifth value onward
(`summary$ssl_first$loose`). SSLASSO's residual at the first value (lambda0 =
lambda1 = 1, where the reference selects 490 of 2,000 predictors with n = 500)
is at least 2.7e-4 at every `eps`. `summary$ssl_rest` applies the rule to
values 2 to 50, a restriction examined after seeing the results and reported
as such: SSLASSO qualifies there from `eps = 1e-7`.

## Accuracy measures

All measures for the coefficient penalties are evaluated on sparsenal's
standardized scale (columns centered with mean square one, `b = beta * scale`,
`A = Xs / sqrt(n)`, `bb = yc / sqrt(n)`), at each solver's returned
coefficients mapped to that scale. The objectives are those in `?sparsenal`;
`helpers.R` reproduces sparsenal's reported `objective` to rounding error and
its reported `kkt` to rounding error (lasso, group lasso, MCP, SSL, binomial
lasso and MCP; checked on every reference fit, printed in the run log and
stored in `designs$ref_max_kkt_recomputed`).

- Gaussian lasso and MCP, SSL: `||b - prox(b - g)||_2 / (1 + ||b||_2 + ||A b - bb||_2)` with `g = A'(A b - bb)` and the unit-step proximal map (soft threshold, MCP firm threshold, sparsenal's SSL stationarity map).
- Group lasso: `max|b - prox(b - g)| / (1 + max|b| + max|A'bb|)`, the certificate of sparsenal's block coordinate descent.
- Binomial lasso and MCP: `max(||b - prox(b - g)||_2, |mean(mu - y)|) / (1 + ||b||_2 + ||g||_2)` with `g = Xs'(mu - y) / n`.
- Fused lasso signal approximator and fused lasso regression: sparsenal's generalized lasso certificate (`inst/include/genlasso_certificate.h`), stationarity, dual feasibility, complementarity and the gap term, at the dual determined by stationarity. With `g` the gradient of the loss (`beta - y` for the signal, `X'(X beta - y)` for regression) and first differences `(D beta)_i = beta_{i+1} - beta_i`, the dual is `z = -cumsum(r - mean(r))[-n]` with `r = -g`, which solves `D'z = -g` exactly up to the constant direction, and the stationarity residual is `|mean(g)|`. This dual can differ from the one sparsenal carries, so the recomputed residual of sparsenal's own fits is larger than its reported `kkt`. Rebuilding the dual from the coefficients multiplies a coefficient error by up to about n in the dual, so the recomputed residual of a fit can exceed its reported `kkt` at large n even when both solvers are accurate.

  Until 2026-11-08 the dual was computed as `z = (D D')^{-1} D (y - beta)`. The condition number of `D D'` grows like n^2, and from n = 10,000 the solve inflated the residual by two to three orders of magnitude (at n = 100,000 both sparsenal and genlasso's exact path were scored 1.7e-5, against 1.2e-7 with the exact dual). The fused lasso blocks of the main run and of the scaling run were rescored, and refitted, with the exact dual; the superseded blocks and `merged.rds` files are in `output/prefix4_2026-11-08/`. The refits used a build of the working tree of 2026-11-08, whose solver code is that of build 3; it differs only in R-level changes (coefficient row names, `infer()` argument passing) that do not affect timing paths.
- TWIN: sparsenal's reported `kkt` and `objective` (no other solver).
- Huber lasso: evaluated on the raw scale (`fit_robust()` does not standardize), objective `F = sum_i rho_delta(r_i) + lambda ||beta||_1` with `r = y - a0 - x beta` and `rho_delta(t) = t^2/2` for `|t| <= delta`, `delta |t| - delta^2/2` otherwise; `helpers.R` reproduces `fit$audit$objective` to 1e-15 relative. The residual is the KKT of `fit_robust()`'s original-Huber audit (`.robust_group_audit` in `R/robust-group.R`, singleton groups): with `s = psi_delta(r)` (clipped residuals), `g = [1, x]' s` (intercept first) and `cs` the root-mean-squares of the columns of `[1, x]`, it is `max( max_j |g_j - (0, z)_j| / cs_j / (1 + max_j |g_j| / cs_j), max|z - clip(z + beta, +-lambda)| / (1 + max|beta| + lambda), max(0, lambda ||beta||_1 - z'beta) / (1 + |F|) )`. The intercept row is the condition `sum_i psi_delta(r_i) = 0`. The audit uses the solver's own penalty dual `z`, which is not available for hqreg; `helpers.R` uses `z = clip(g_beta, -lambda, lambda)`, the dual that minimizes the stationarity term. On sparsenal's own fits the recomputed residual is within a factor of about 0.3 to 1.5 of the reported `kkt` (both at most 2e-9 on the smoke-test references), not equal to rounding, because the two duals differ by up to about 1e-9.

## Designs

One simulated data set per design, seed `make_seed("benchmark", <design>)`.
Predictors come from a one-factor model with pairwise correlation 0.5; the
nonzero coefficients are placed at random positions, with random signs and
magnitudes uniform on [0.5, 1]. Gaussian responses have signal-to-noise ratio
3 (variance of the linear predictor over the noise variance); binomial
responses use a logistic model with linear predictor rescaled to standard
deviation 2. The lambda grid has `nlambda` points, geometric from `lambda_max`
(the smallest value giving the zero fit, for TWIN and the fused lasso the
first value of sparsenal's own path) down to `ratio * lambda_max`.

| design | penalty | family | n | p | nonzero | grid | comparator | notes |
|---|---|---|---|---|---|---|---|---|
| lasso_gaussian | lasso | Gaussian | 10,000 | 2,000 | 40 | 50, ratio 1e-3 | glmnet | large |
| lasso_binomial | lasso | binomial | 500 | 10,000 | 20 | 50, ratio 0.02 | glmnet | wide |
| group_gaussian | group lasso, 200 groups of 5 | Gaussian | 10,000 | 1,000 | 50 (10 groups) | 50, ratio 1e-3 | grpreg | tall; groups orthonormal (below) |
| mcp_gaussian | MCP, gamma 3 | Gaussian | 500 | 5,000 | 20 | 50, ratio 0.05 | ncvreg | wide |
| mcp_binomial | MCP, gamma 3 | binomial | 5,000 | 500 | 20 | 50, ratio 0.01 | ncvreg (different objective) | tall |
| ssl_gaussian | SSL, lambda1 = 1, theta = 0.5 fixed | Gaussian | 500 | 2,000 | 20 | lambda0 = 50 points from 1 to n | SSLASSO, separable prior | wide; columns exactly standardized |
| twin_gaussian | TWIN (`twin.b`), tau = 0.15 | Gaussian | 5,000 | 500 | 20 | 50, ratio 0.01 | none | tall |
| fused_signal | fused lasso, x = NULL | Gaussian | 10,000 | 10,000 | 20 change points | 50, ratio 1e-3 | genlasso | signal approximation |

The Huber lasso design (`huber_lasso`, scaling.R only) uses the same factor
predictors, exactly standardized (centered, mean square one), 20 nonzero
coefficients and signal-to-noise ratio 3, with 10% of the responses (random
rows) shifted up by 10 noise standard deviations. The Huber threshold is fixed
by the design, `delta = 1.345 sigma` with `sigma` the nominal noise standard
deviation, not estimated from the realized errors. `lambda_max = max_j |x_j'
psi_delta(y - a0)|` with `a0` the Huber location estimate of `y` (the root of
`sum_i psi_delta(y_i - a)`), the smallest lambda at which the zero-coefficient
fit is optimal.

The `--quick` run shrinks every design (for example 1,000 x 200 for the
Gaussian lasso), uses 10 lambdas, three ladder points per solver and one
timing run.

## Comparator settings and objectives

- **glmnet** (`alpha = 1`, `standardize = TRUE`, explicit `lambda`): the same
  objective as sparsenal, `(1/2n) RSS + lambda ||b||_1` (Gaussian) and
  `-(1/n) loglik + lambda ||b||_1` (binomial), on the same standardization.
- **grpreg** (`penalty = "grLasso"`, default `group.multiplier = sqrt(|g|)`):
  grpreg orthonormalizes each group before fitting, which changes the problem
  unless the groups are already orthonormal. The design therefore has
  `X_g' X_g / n = I` within each group (centered columns, mean square one);
  grpreg's transformation is then a rotation within each group, under which
  the group lasso objective is invariant, and both packages minimize
  `(1/2n) RSS + lambda sum_g sqrt(|g|) ||b_g||_2`.
- **ncvreg** (`penalty = "MCP"`, `gamma = 3`): the same Gaussian objective. For
  binomial models ncvreg's coordinate update (`src/ncvreg_init.c`, `MCP(z, l1,
  l2, gamma, v)` with `v` the mean IRLS weight times the squared column)
  converges to a stationary point of MCP with concavity `gamma / v_j`
  (Breheny and Huang 2011, Section 3.2), not of textbook MCP. The run checks
  this directly: the fixed-point residual of ncvreg's own update is small at
  ncvreg's solution and large at sparsenal's (`summary$ncvreg_binomial`). Its
  binomial timings are therefore reported at default settings and are not
  matched-accuracy times.
- **SSLASSO** (`penalty = "separable"`, `variance = "fixed"`, `theta = 0.5`):
  minimizes `1/2 RSS + pen_SSL(beta)` on the centered, unscaled design.
  With columns centered and scaled to mean square one, this is `n` times
  sparsenal's objective on the same coefficients, so the minimizers agree.
  Both follow the increasing lambda0 ladder with warm starts.
- **genlasso** (`fusedlasso1d`): the dual path algorithm of Tibshirani and
  Taylor (2011), exact up to rounding, for `1/2 ||y - beta||^2 + lambda ||D
  beta||_1`, the objective of sparsenal with `x = NULL` and `D` the first
  differences. `minlam` stops the path at the smallest grid value.
- **fusednet** (`lambda1 = 0`, `lambda2 = lambda / n`, `intercept = FALSE`,
  `early.stop = FALSE`): minimizes `(1/2n) RSS + lambda2 ||D beta||_1` for ordered
  predictors, sparsenal's objective divided by `n`; `flsa(y, 0, lambda)` for signals.
- **hqreg** (`method = "huber"`, `gamma = delta`, explicit `lambda`, default
  `preprocess = "standardize"`, `screen = "ASR"`): from its C source
  (`src/hqreg.c`, `sncd_huber` and `derivative_huber`), hqreg minimizes
  `(1/n) sum_i h_gamma(r_i) + lambda_h ||b||_1` with `h_gamma(t) = t^2/(2 gamma)`
  for `|t| <= gamma` and `|t| - gamma/2` otherwise, that is `rho_gamma / gamma`.
  Multiplying by `n gamma` gives sparsenal's objective with
  `lambda = n * delta * lambda_h` at `gamma = delta`, so hqreg is called with
  `lambda_h = lambda / (n delta)`. Its standardization (`src/data_process.c`)
  centers each column and divides by the population standard deviation
  (divisor n), penalizes the standardized coefficients and returns coefficients
  on the original scale; the design columns are therefore exactly standardized
  (mean zero, mean square one), which makes the transformation the identity
  up to rounding. Check (n = 300, p = 50, five lambdas from 0.9 to 0.01
  lambda_max): at `eps = 1e-14` hqreg's relative gap to sparsenal's objective
  is at most 9e-12 (-6e-16 at the largest lambda) and its coefficients agree to 2e-6, while the mapping without
  the factor `delta` gives gaps of 6e-5 to 1e-2. The default `gamma = IQR(y)/10`
  is overridden. hqreg discards a coordinate step smaller than 1e-6 in
  absolute value (no residual update) and stops when no step exceeds its
  threshold, so its accuracy has a floor that `eps` does not remove: in the
  smoke runs (n = 300, p = 100 and n = 200, p = 600) the support was exact but
  nonzero coefficients stayed 3e-6 to 5e-4 from the optimum, with KKT residual
  about 1e-3 and gap 2e-11 to 3e-9 at `eps = 1e-13` and `1e-14`, without
  reaching `max.iter`.

### Every major package

The comparator set is defined once, as `BENCH_COMPARATORS` in
`census/comp.R`: for the lasso (Gaussian, binomial, Poisson) glmnet, adelie,
biglasso and ncvreg (`penalty = "lasso"`); for the group lasso grpreg, adelie,
sparsegl and gglasso; MCP, fused lasso, Huber lasso and the overlapping group
lasso keep their comparators. `census.R` (unless `T22_COMPS` is set),
`scaling_grid.R` (spec `comparators`) and `defaults.R` read it. A package that
cannot fit a family or a design is left out and listed in `BENCH_OMITTED`:
biglasso has no Poisson family and, with ncvreg, takes a dense matrix only
(not the sparse-x cells). Each entry of the registry `COMP` gives the fit, the
map of its coefficients to the original scale, its ladder (first entry = the
package default) and, for the lasso, its out-of-the-box call.

- **adelie** (`grpnet`, `glm.gaussian`/`glm.binomial`/`glm.poisson`,
  `standardize = TRUE`, groups given by their 1-based starts, penalty factor
  default `sqrt(|g|)`, 1 for singletons): the objective of glmnet, so the same
  lambda. Coefficients come from `coef()` on the original scale
  (`betas` is lambda by p). Its path ends early when the fraction of deviance
  explained reaches `adev_tol` (default 0.9) or changes by less than `ddev_tol`
  (default 0). Both rules are skipped when `early_exit = FALSE`, which every
  rung after the default sets, so the matched runs fit the whole grid; the
  default rung keeps the early exit and its row records how many lambdas it
  returned. Ladder: the default, `tol = 1e-7` without early exit, then
  `tol = irls_tol = 1e-8` to `1e-16`, `1e-18`, `1e-20` with `max_iters = 1e7`.
  `n_threads = 1`.
- **biglasso** (`penalty = "lasso"`, explicit `lambda`): the glmnet objective;
  it standardizes internally (population standard deviation) and returns
  original-scale coefficients from `coef()`, intercept first. It takes a
  `big.matrix`; the copy of x is built once per design before any timed fit,
  and its time is recorded separately (`setup_seconds`). `eps` is relative to
  the null deviance and still ends the loops below 1e-14, so the ladder runs
  `eps = 1e-8` to `1e-16`, `1e-18`, `1e-20` with `max.iter = 1e6`. Binomial
  paths stop when the deviance falls below 1 percent of the null deviance
  (no argument controls this); later points count as missing. `ncores = 1`.
- **ncvreg** (`penalty = "lasso"`; its default penalty is MCP): the same
  objective; population-sd standardization; original-scale coefficients. Ladder
  `eps = 1e-5` to `1e-12` with `max.iter = 1e6` (a total over the path). The
  GLM saturation rule of biglasso applies here too.
- **sparsegl** (`asparse = 0`, `standardize = FALSE`): its defaults
  (`asparse = 0.05`, a sparse group lasso, and `standardize = TRUE`, which
  divides each column by its Euclidean norm and so rescales lambda by
  `sqrt(n)`) define a different problem, so both are set; on the orthonormal
  group designs no standardization is needed. Ladder `eps = 1e-9` to `1e-16`.
  It computes each group's largest singular value with `RSpectra::svds`, which
  can fail ("TridiagEigen: eigen decomposition failed") when all singular
  values of a group are equal, as they are by construction here; such a fit is
  recorded as failed.
- **gglasso** (`loss = "ls"`): no standardization, so it is matched only on
  designs whose columns are already standardized (the orthonormal group
  designs). Ladder `eps = 1e-9` to `1e-16`, `maxit = 3e8`.

Protocol of the broad stage (`make -f analysis/Makefile benchmark-broad`):
`scaling.R --retime=qualifying --guards`, `census.R --guards` and
`defaults.R --broad`.
- Every ladder setting runs once; only the first qualifying setting is timed
  three times (census: five), as in the census. The 2026-11-08 scaling runs
  timed every setting three times.
- Stall rule (`--guards`): a setting that lowers neither the largest KKT
  residual nor the largest objective excess by a factor 2, or a path that ends
  early with the same number of lambdas missing at two consecutive settings,
  ends the ladder; the package is reported at the first setting of that floor
  ("not reached: accuracy floor at ..."). biglasso and ncvreg set a binomial
  fitted probability to exactly 0 or 1 when |eta| > 10 (biglasso
  `src/binomial.cpp:246-251`, ncvreg `src/ncvreg_init.c:70-77`), so on designs
  with such fitted values they converge to a slightly different problem and
  level off near a KKT residual of 1e-6.
- Predicted-cap skip (`--guards`): a setting whose time, predicted from the
  growth between the two previous settings, exceeds 4 times the cap
  (`LADDER_SKIP_MULTIPLE` in helpers.R) is not run and ends the ladder
  ("skipped: predicted over 4x cap").
- `defaults.R --broad` writes `results/benchmark/defaults_broad.rds` and never
  `defaults.rds`. A package that fails gets a "fit failed: <message>" row
  without dropping the others' rows, and own-grid rows record the number of
  lambdas requested beside the number returned.
- `broad_summary.R` keeps designs where sparsenal misses 1e-6 (ratio NA, with
  a warning), and prints and stores the expected and found block counts
  (`partial` in `broad.rds`).

Timing: in `scaling.R --out=scaling-broad` every package at a point,
sparsenal included, is timed in the same session (the reference fits are
copied, not retimed); the census cells run every package of the set in one
process (`CENSUS_OUT=analysis/benchmark/output/census-broad`). All fits are
serial; a multithreaded comparison would give adelie (`n_threads`) and
biglasso (`ncores`) the same number of threads as sparsenal, with glmnet,
ncvreg, sparsegl and gglasso serial only.

Nonconvex fits (MCP, SSL, TWIN) are judged by the shared objective and by
sparsenal's residual, not by coefficient agreement.

## Environment for the November experiments

The November results use four builds of sparsenal (the original and builds 1
to 3, see Reruns), each installed from a copy of the repository working tree
at that time with `src/*.o` removed first, compiled with `-O2` (checked in each
install log; no `-O0`) and `R_MAKEVARS_USER` set to an empty file. Build 3 was used for the last set of reruns described above. Versions, CPU, R and
BLAS are recorded in `summary$meta`.
