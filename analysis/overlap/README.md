# overlap: latent versus direct overlapping group lasso, diabetes main effects and interactions

Produces the results of the diabetes table in `vignettes/articles/overlapping-groups.Rmd`
(section on main effects and interactions).

## Data

- Source: the `diabetes` data of the CRAN package lars, version 1.3 (package
  license GPL-2; Hastie, T. and Efron, B., lars: Least Angle Regression, Lasso
  and Forward Stagewise), accessed 2026-11-11 from an installed copy. The data
  are those of Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004),
  Least angle regression, *Annals of Statistics* 32(2), 407-499 (with
  discussion; the article itself is pages 407-451), doi:10.1214/009053604000000067
  (metadata checked against Crossref 2026-11-11; read from arXiv:math/0406456v2,
  Section 1 and Table 1): 442 diabetes patients, 10 baseline variables (age,
  sex, body mass index, average blood pressure and six blood serum
  measurements) and a quantitative measure of disease progression one year
  after baseline. The lars documentation states that its `x` matrix has been
  centered and scaled to unit L2 norm per column; the response `y` is on its
  original scale. Column names are those of lars (`age`, `sex`, `bmi`, `map`,
  `tc`, `ldl`, `hdl`, `tch`, `ltg`, `glu`); lars does not document the serum
  names, and the article refers to them by these names only.
- Terms of use: no separate data license is stated by the authors. The data
  are distributed within lars under GPL-2 (and redistributed by scikit-learn
  under BSD-3-Clause as `load_diabetes`). No copy is stored in the
  repository: `run.R` loads `lars::diabetes` (lars is an analysis-only
  dependency, not in the package DESCRIPTION), and everything the article
  needs from the data, including the correlations of the 55 terms with the
  response used for its data figure, is written to the results file, so the
  article renders without lars. The article cites Efron et al. (2004) as the
  source and names lars 1.3 as the copy used.
- `run.R` checks that the lars columns are named as above and are centered
  with unit L2 norm.

## Study (`run.R`)

- Design: the 10 main effects are centered and divided by their root mean
  square, their 45 pairwise products are formed, and all 55 columns are
  centered and divided by their root mean square; the response is centered.
  In each random split these are computed on the training rows only and
  applied to the test rows; the intercept is the training mean of the
  response. With this design the latent fit's standardization is the identity
  and its intercept is zero, and a direct fit at `n * lambda` differs from a
  latent fit at `lambda` only in the penalty (`?overlap_group_matrix`).
- Groups. Descendant groups: for each main effect j, {j and its 9
  interactions}, plus each interaction alone (55 groups, 145 rows of `D`).
  Ancestor groups: each main effect alone, plus {j, k, j:k} for each pair (55
  groups, 145 latent coordinates). Group weights are the defaults,
  `sqrt(group size)`.
- sparsenal fits, all at defaults with 10-fold CV and `lambda.min`:
  lasso (`penalty = "lasso"`); latent with ancestor groups and with
  descendant groups (`penalty = "group", groups = ...`); direct with
  descendant groups and with ancestor groups (`penalty = "groupfused"` with
  `D` and `d.groups` from `overlap_group_matrix()`). The direct form has no
  intercept, so its fold fits use the full-data centered response without
  recentering within folds. Folds from `make_seed("overlap", "folds", ...)`.
- Selection: a sparsenal coefficient counts as selected when it is nonzero;
  a hierNet coefficient when its absolute value exceeds 1e-6 (`hier_tol`,
  chosen on 2026-11-13), because hierNet's ADMM leaves residues such as
  1.9e-7 where an exact zero is intended. The direct route sets certified-inactive groups
  exactly to zero; `run.R` records, per full-data path, the nonzero
  coefficients at or below 1e-6 (`small_nonzero`, their largest `zb_max`,
  and the count at the CV choice), the smallest coefficient above 1e-6, the
  uncertified points and the zeroing counts (`zeroed`, `zero_rejected`).
- Hierarchy counts along each path and at `lambda.min`: interactions selected
  without both main effects (strong hierarchy violations), interactions
  selected with neither main effect, and main effects selected with all nine
  of their interactions.
- Comparator: hierNet 1.10.1 (GPL-2; Bien, Taylor and Tibshirani, 2013),
  `hierNet.path(x, y, strong = TRUE, diagonal = FALSE)` at its defaults (20
  lambdas, main effects centered and standardized, interactions centered,
  `tol = 1e-5`, `niter = 100`), tuned by `hierNet.cv` on the same folds,
  `lamhat`. It minimizes a different convex objective (the lasso with
  hierarchy constraints), so it is compared on selection and held-out error,
  and its time is wall time at defaults, not at matched accuracy. The run
  records hierNet's "th not symmetric" notes and "Had to change ADMM's th"
  warnings on the full-data path. hierNet's model is `b'x + (1/2) x' Theta x`,
  so the coefficient of the product x_j x_k is `(Theta_jk + Theta_kj) / 2`;
  `run.R` checks this against `predict()` at the CV choice.
- Baselines in the splits: least squares on the 10 main effects and the
  training mean.
- Accuracy reference: CVXR 1.8.2 at 5 lambdas (the CV choice and 4 spread
  over the path) of the latent (ancestor) and direct (descendant) full-data
  paths, with ECOS (tolerances 1e-10) and CLARABEL (defaults; unweighted
  `sum_squares`, so the CVXR 1.8.2 weight defect does not apply); the lower
  objective is the reference. The latent objective of a fixed coefficient
  vector is evaluated by solving the decomposition problem with ECOS and with
  CLARABEL and taking the lower value. For matched-accuracy timing (relative
  objective gap at most 1e-6), CVXR is timed with the first of ECOS defaults,
  CLARABEL defaults and ECOS at 1e-10 that reaches this accuracy, against a
  single-lambda sparsenal fit at the same lambda (medians of 5 runs).
- Task measure (fixed before scoring): held-out mean squared error over 50
  random splits, 332 training and 110 test patients, with scaling and tuning on
  the training rows only (seeds `make_seed("overlap", "split", r)`).
- Timing: medians of 5 runs on the full data, `cv.sparsenal` with 10 folds and
  one default path per method; hierNet path plus CV and path alone.

## Run

From the package root, `make -f analysis/Makefile overlap` runs `run.R` and
`thumb.R` (about 27 minutes on an Apple M4 Max, of which about 4 minutes
are the CVXR reference and the timing runs). `overlap-quick`
runs 3 splits, 1 timing run and 2 reference lambdas and writes to
`analysis/overlap/output/` (ignored by git, not read by the article).

## Provenance

- Built 2026-11-11 from a copy of the repository working tree at commit
  `914960a` with uncommitted changes
  (`overlap_group_matrix()`), installed from source with an empty user
  Makevars; lars 1.3 and hierNet 1.10.1 from a separate library.
- Group constructions follow a pilot study. Selection was read with a
  1e-6 threshold in the first runs; in the final run it is `beta != 0`
  (see the last bullet).
- Certification: all full-data path points certified for the five sparsenal
  fits; fold paths 1000/1000 for the lasso and the two hierarchical fits,
  919/920 (latent, descendant groups) and 808/810 (direct, ancestor groups).
  In the 50 splits (current results), 19 training-path points (swapped fits
  only) and 154 of 240,930 fold-path points are uncertified: 146 fold points
  in the swapped fits (direct with ancestor groups: largest KKT residual
  5.1e-3; latent with descendant groups: largest relative gap 4.0e-4), 5 in
  the direct fit (largest KKT residual 1.8e-4) and 3 in the latent fit
  (largest relative gap 4.2e-5); none is at the selected lambda. Tolerances
  were not relaxed.
- hierNet emitted no "th not symmetric" note and no "Had to change ADMM's th"
  warning on the full-data path.
- CVXR: ECOS reports `optimal_inaccurate` at all 10 reference points and
  stops more than 1e-6 (relative) above the optimum at latent points (3 of 5
  in the first run, 5 of 5 in the second, up to 2.0e-5); CLARABEL reaches
  it at every point (largest 6.3e-9). The ECOS tolerance arguments
  (`abstol`, `reltol`, `feastol` = 1e-10) passed through `psolve()` had no
  visible effect: at the latent CV point ECOS returned the same objective, to
  12 digits, with and without them and with `max_iters` or `num_iter` added
  (`fu/t23c/work/ecos_test.R`). Whether they reach ECOS through
  CVXR 1.8.2 is not established, so the "ECOS, tolerances 1e-10" rung of the
  ladder should be read as ECOS at its defaults.
- Round 0 (2026-11-11): smoke runs (`--quick`) preceded the full run, which
  was repeated once after adding the per-split certification counts (fits
  and seeds unchanged). Its results were superseded by the runs below.
- Fix round 1 (2026-11-11): the hierNet interaction coefficients were halved
  (they had been reported as `Theta_jk + Theta_kj`; selections and counts are
  unchanged, only the hierNet panel of the selection figure changed).
- Names: in the results and scripts, `latent_anc` is the latent overlapping
  group lasso, `direct_desc` the direct overlapping group lasso, and
  `latent_desc` and `direct_anc` the swapped fits, which the article calls
  "Latent penalty with the direct groups" and "Direct penalty with the latent
  groups". The article uses the four method names lasso, latent overlapping
  group lasso, direct overlapping group lasso and hierNet.
- Fix round 2 (2026-11-11): the current results come from a full
  `make -f analysis/Makefile overlap` run on a quiet machine, with every wall
  time measured in that run.
- the stored copy
  `vignettes/articles/data/overlap/diabetes.csv` and its `prepare.R` were
  moved aside (to the scratch folder `fu/t23c/aside/`), and `run.R` loads the
  data from lars. The fits agree with the earlier run to rounding (largest
  coefficient difference at the CV choice 2.7e-7; identical selections,
  hierarchy counts and selected terms in every split; test MSE within 0.002),
  while the counts of uncertified split fold points moved slightly (160 to
  154) and ECOS now misses 1e-6 at all 5 latent reference points.
- Final run (2026-11-13): package built from commit `2bbc79f` (exact zeros for the group fused lasso) with `git archive`, so no
  uncommitted repository edits are included; a first attempt that copied the
  working tree picked up another session's unreviewed solver edits and was
  stopped before any full run; its smoke output was discarded and is not used
  (moved aside as `fu/t23c/*_contam`). Full `make -f analysis/Makefile
  overlap` on a quiet machine (07:22 to 07:51). On the full-data paths the
  sparsenal fits have no nonzero coefficient at or below 1e-6 and every path
  point is certified; the direct fits zeroed 1561 (descendant groups) and 427
  (ancestor groups) point-group blocks, none rejected. Selections and
  hierarchy counts of the sparsenal fits are identical to the previous run. With
  `beta != 0`, the hierNet fit at its CV choice contains one more interaction
  (ltg:glu, coefficient 1.9e-7, a residue of its iterative solver), and 10 of
  the 50 split hierNet fits contain one or two more such terms (the median
  number of interactions, 12, is unchanged). The article states the CV-choice
  case.
- Final round, hierNet reading (2026-11-13): `run.R` reads hierNet
  coefficients with `|coef| > 1e-6` on its path and in the splits; sparsenal
  fits stay at `!= 0`. Rerun on the same `2bbc79f` build with
  `run.R --reuse-timing`, because other sessions' R jobs occupied the machine:
  every fit and count was recomputed, and the wall times were taken from the
  final-round run of 07:51 on the same build and code fits (recorded in
  `meta$timing_from`). `make -f analysis/Makefile overlap` runs without the
  option and measures all times.
