# spirometry: lung function (FEV1) of NHANES 2007-2012 participants, sparse additive models

Produces the results read by `vignettes/articles/spirometry.Rmd`.

## Data

- Source: National Center for Health Statistics (NCHS), National Health and
  Nutrition Examination Survey (NHANES), continuous cycles 2007-2008 (E),
  2009-2010 (F) and 2011-2012 (G). Data documentation, codebooks and files:
  <https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2007>
  (and `BeginYear=2009`, `BeginYear=2011`); the spirometry documentation is
  <https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SPX_E.htm>.
- Files (SAS transport, one per component and cycle, 27 in total):
  `SPX` (spirometry, pre- and post-bronchodilator), `DEMO` (demographics),
  `BMX` (body measures), `COTNAL` (serum cotinine), `BIOPRO` (standard
  biochemistry profile), `CBC` (complete blood count), `GHB`
  (glycohemoglobin), `TCHOL` (total cholesterol) and `HDL` (HDL
  cholesterol), each with suffix `_E`, `_F` or `_G`, downloaded on 2026-11-02
  from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<2007|2009|2011>/DataFiles/<FILE>.xpt`
  into `~/sparsenal-data/additive-candidates/nhanes_spirometry/raw/`
  (outside the repository). SHA-256 of each file: `raw-sha256.txt` in this
  folder; `prepare.R` checks them.
- Use terms. NHANES public-use files are US government works. The NCHS data
  use restrictions (<https://www.cdc.gov/nchs/data_access/restrictions.htm>,
  read 2026-11-02) require that users "use the data in this dataset for
  statistical reporting and analysis only", "make no attempt to learn the
  identity of any person or establishment included in these data", "not link
  this dataset with individually identifiable data from other NCHS or
  non-NCHS datasets", and not "engage in any efforts to assess disclosure
  methodologies ... or any research on methods of re-identification". That
  page does not address redistribution. The CDC page on the use of agency
  materials (<https://www.cdc.gov/other/agencymaterials.html>, read
  2026-11-02) states that most CDC content is in the public domain and may be
  freely used or reproduced, with attribution to the agency ("Source: CDC"),
  no implied endorsement, no change to the substantive content, and a
  statement that the material is available from the agency web site at no
  charge. The prepared table is a subset of rows and columns of the public
  files with one transformed column; the article attributes the data to
  NCHS, states that the original files are available at no charge from the
  NHANES web site, and states that no endorsement is implied. The sequence
  number `SEQN` is kept so that each row can be traced to the public files;
  the study links no other data.
- `prepare.R` builds the files in `vignettes/articles/data/spirometry/`
  (`--write`), or checks that they equal the committed copies (no argument):
  - `spirometry.csv`: one row per participant, with `SEQN`, cycle, FEV1 in
    mL, its natural log, the 55 predictors, and the fixed split (`role`,
    `fold`);
  - `spirometry-codebook.csv`: each predictor with its construct,
    transformation and NHANES label;
  - `spirometry-excluded.csv`: each excluded laboratory column with the
    reason.

  SHA-256 of the prepared files (2026-11-02):

  ```
  1a63023df32e8dffc41ee581cc5f98d423d32f3fd2d5c1d142c74ac9ee886aea  spirometry.csv
  15d618d9065fe77cfb64c6d7f8863aeccbd145727e1046e7e31dc9cb419eecae  spirometry-codebook.csv
  74eb199846de8f5da1be74637e2ae564da53b5b2338e38ce3fdf70805fcc66fa  spirometry-excluded.csv
  ```

  The table is derived again from the raw files by `prepare.R`; the
  processed file of the dataset search (spike 2) is not used. That file had
  39 predictors because its preparation dropped every column whose name ends
  in `SI`, which removed 16 laboratory results that have no conventional-unit
  duplicate (ALT, AST, alkaline phosphatase, GGT, LDH, bicarbonate, sodium,
  potassium, chloride, osmolality, white and red cell counts, mean cell
  volume, mean cell hemoglobin, platelet count, mean platelet volume). The
  pre-fit definition ("conventional units only; SI duplicates dropped") keeps
  them, so this table has 55 predictors.

## Decisions fixed before any model in this study was fit (2026-11-02)

Pilot. Before this study, a dataset search (`spikes/additive-candidates-2.md`) fit the group lasso, group MCP and an independent refit to an overlapping set of these rows (6,367 females, 39 predictors, an 80/20 split with a different seed). The dataset and the use of group MCP as the main selector were chosen after that pilot. The split and settings below were fixed after the pilot and before any model in this study was fit, so agreement with the pilot (for example the nonlinear-part rejections for age, BMI and glycohemoglobin) is not an independent replication.

The rows, response and predictor list follow the pre-fit definitions of the
dataset search (`spikes/additive-candidates-2.md`, section C) verbatim; the
rules below add the split and the study settings. All of them were written
down before the first fit to FEV1 in this study. Two response-independent
runs were made after they were written: the numerical check below, and a cost
probe (one group lasso and one group MCP `fit_additive()` call and one mgcv
fit, all to a pure-noise response). No setting was changed after them unless
listed under "Changes and events".

- Rows. Female participants (`RIAGENDR` = 2) of the three cycles with a
  baseline FEV1 (`SPXNFEV1`, best test of the first spirometry, mL) of
  quality grade A or B (`SPXNQFV1`: A exceeds and B meets the American
  Thoracic Society data collection standards), then complete cases on every
  candidate predictor. Sequence numbers are distinct across cycles, so each
  row is a different person. Of 23,433 spirometry records, 9,118 are female
  with a grade A or B FEV1. Of those, 1,423 are under 12 (the biochemistry
  profile is measured from age 12) and 1,330 of the remaining 7,695 (17.3
  percent) have a missing predictor, which leaves 6,365 complete cases aged 12
  to 79. These counts come from the raw files, and the article states them as
  constants checked to sum to the table's rows; the share of participants over
  59 is 21.0 percent before and 20.5 percent after dropping those rows.
- Females only. Sex is binary and `fit_additive()` takes numeric predictors
  only, so one sex was chosen before any fit; the choice of females was also
  made before any fit.
- Response. `log_fev1 = log(FEV1 in mL)` (natural log), the scale of the
  GLI-2012 equations.
- Predictors (55), conventional units:
  - age (`RIDAGEYR`, years), standing height, upper leg length, upper arm
    length, weight, BMI, waist and arm circumference (`BMX`);
  - family income-to-poverty ratio (`INDFMPIR`, top-coded at 5 by NCHS);
  - `log10_cotinine`, log10 of serum cotinine (ng/mL);
  - every result column of `BIOPRO`, `CBC`, `GHB`, `TCHOL` and `HDL` (prefix
    `LBX` or `LBD`), except comment codes (suffix `LC`), the 15 SI-unit
    duplicates (`LBD...SI`, each matched to its conventional-unit column by
    its label in `prepare.R`), and creatine phosphokinase (`LBXSCK`), which
    is measured in 2011-2012 only.
- Excluded by design:
  - race and ethnicity (`RIDRETH1`, `RIDRETH3`): the use of race in
    spirometry reference equations is contested, and the study concerns the
    method;
  - every spirometry variable other than the baseline FEV1;
  - survey design variables and weights (`WTMEC2YR`, `SDMVPSU`,
    `SDMVSTRA`). The survey weights and the clustered design are ignored, so
    the results describe this sample and not the US population, and the
    refit inference and the bootstrap treat rows as independent, which is an
    approximation (participants are sampled in clusters, and some share a
    household).
- Screening rule (no response): a predictor with fewer than 10 distinct
  values or one value in more than 90 percent of rows is dropped. This
  removes `LBDBANO` (basophil count, values 0 to 0.2 at resolution 0.1).
- Transformation rule. Every predictor is used in its recorded units except
  serum cotinine, which is replaced by its log10, as in the pre-fit
  definition: its values span several orders of magnitude between people
  exposed and not exposed to tobacco smoke. Cotinine values below the limit
  of detection are recorded by NCHS as a single fill value, so 27.6 percent
  of selection rows share one value of `log10_cotinine`.
- Numerical check (response-independent). `fit_additive()` can
  fail on a predictor with a large point mass. Rule: each predictor is fit
  alone, by the group lasso with the study's knot grid, rows and folds, to a
  pure-noise response (`noise_check.R`, seed `make_seed("spirometry",
  "noise-check")`); a predictor whose fit fails is excluded. No predictor
  failed (the largest point masses: eosinophil count 45 percent,
  `log10_cotinine` 28 percent, monocyte count 24 percent), so none is
  excluded.
- Construct map, fixed from the NHANES labels (`spirometry-codebook.csv`):
  age; stature and limb length; body mass and adiposity; family income;
  tobacco smoke exposure; white blood cells; red blood cells and hemoglobin;
  platelets; serum proteins; liver enzymes and bilirubin; kidney function and
  electrolytes; iron; glucose and lipids. Some predictors are exact or near
  functions of others (globulin is total protein minus albumin; the five
  white-cell percentages sum to 100; BMI is weight over squared height;
  serum cholesterol of the biochemistry profile and total cholesterol measure
  the same analyte), so selection is also reported by construct.
- Split. 1,273 test rows (20 percent, `set.seed(make_seed("spirometry",
  "test"))`); the other 5,092 rows divided in half
  (`make_seed("spirometry", "split")`) into 2,546 selection rows and 2,546
  inference rows; the selection rows assigned to K = 5 cross-validation
  folds (`make_seed("spirometry", "folds")`).

## Study (`run.R`)

- sparsenal fits: `fit_additive(log_fev1 ~ <55 predictors>, data = selection
  and inference rows, selection_rows = the 2,546 selection rows, foldid =
  fold, interior = c(3, 7, 15), capacity_rule = "minimum", lambda_fraction =
  exp(seq(0, log(0.01), length.out = 12)), curvature_fraction = c(0, 0.25, 1,
  4), linear_candidate = TRUE, gamma = 3, tau = 1, tol = 1e-7, maxit = 2000)`
  with `penalty = "lasso"` (group lasso), `"mcp"` (group MCP) and `"twin.b"`
  (group TWIN), and a linear lasso (`interior = 0`, `curvature_fraction = 0`,
  `linear_candidate = FALSE`). The knot grid is the package default; with
  2,546 inference rows, the refit stays well posed at 15 knots (at most
  55 x 16 = 880 columns).
- Roles. Group MCP is the selector of the study; the group lasso at its CV
  minimum is the convex reference.
- Certification: `sparsenal_diagnostics(fit, folds = TRUE)` for every solver
  start, and the selected fit's own audit: duality gap and fixed-point
  residual for the group lasso and the linear lasso; largest relative
  blockwise improvement and fixed-point residual for group MCP and group TWIN
  (a stationary point, not a global minimum), with the objective value.
- Placebo check: 10 draws, fixed in advance. In draw r
  (`set.seed(make_seed("spirometry", "placebo", r))`), 20 of the 55
  predictors are chosen at random without replacement and a random
  permutation of each over the selection rows is added as a placebo column;
  the three group penalties are refit on the selection rows with the same
  settings and folds and `inference = FALSE`.
- Stability over splits: 10 new divisions of the 5,092 non-test rows
  (`set.seed(make_seed("spirometry", "stability", s))`), each taking 2,546
  rows as selection rows with new K = 5 folds; the three group penalties are
  refit with `inference = FALSE`. Reported: how often each predictor and each
  construct is kept, the number of kept and nonlinear terms, and the test MSE.
- Inference: `infer()` on the group MCP fit (prespecified; the group lasso
  and group TWIN refits are recorded as well): the independent least-squares
  refit of the selected terms' full spline bases on the 2,546 inference rows,
  with whole-term and nonlinear-part F tests and a Holm adjustment over all
  of them. A term is called nonlinear only when its nonlinear-part test
  rejects at 0.05 after Holm; a spline candidate chosen by CV is not by
  itself evidence of curvature.
- Component curves: age and standing height (the two predictors of the
  GLI-2012 equations), plus the two other predictors with the largest
  function norm in the group MCP selection fit, shown for the three group
  penalties and mgcv, and with pointwise and simultaneous bands from the
  group MCP refit (`additive_effects(target = "inference")`). Age and height
  are compared qualitatively with the published shapes (Quanjer et al.
  2012).
- mgcv comparator (task measure, not matched accuracy):
  `mgcv::gam(log_fev1 ~ s(x1) + ... + s(x55), method = "REML")` with the
  default thin-plate basis (`k = 10`, nine basis functions per term), on the
  2,546 selection rows, with `select = FALSE` and `select = TRUE`.
- Task measure (fixed before scoring): mean squared error of `log_fev1` on
  the 1,273 test rows, for each method fit to the selection rows.
  Uncertainty: 2,000 bootstrap resamples of the test rows
  (`set.seed(make_seed("spirometry", "bootstrap"))`), giving percentile
  intervals for each method's MSE minus the group MCP MSE.
- Timing: each `fit_additive()` call (the full call: cross-validation over the
  grid, selection fit and refit), median of 3 runs; each `mgcv::gam()` call,
  one run. One process.
- No grpreg matched-accuracy comparison is made in this study (not in the
  task's list), so the article makes no speed claim against another solver.

## Changes and events during the run

- The cost probe (pure-noise response) took 57 s for a group lasso
  `fit_additive()` call, 150 s for group MCP and 388 s for one default
  mgcv fit. No setting was changed after it.
- (Superseded by the rerun below: capacity 15 is now evaluated, and the
  article no longer states this.) During the full run, the main fits showed that the 15-knot basis is
  unavailable for every penalty: its preparation fails in the full selection
  fit and in every fold with "Basis blocks fail the orthonormality
  requirement", and `fit_additive()` drops that capacity from the comparison
  without stopping. This is the point-mass defect in a weaker
  form than the pre-fit numerical check tested for (that check only looked
  for a failure of the whole fit). `noise_check.R` was then extended to report,
  for the same single-term fits to the same pure-noise response, every basis
  size whose preparation fails; it locates the defect: ALT (`LBXSATSI`), AST (`LBXSASSI`) and glycohemoglobin
  (`LBXGH`) each make the 15-knot basis fail, at 8 to 11 percent tied values
  at their most common value. The predictor set and the knot grid were not
  changed after seeing the fits, because any change would be made after the
  response was used. The study therefore compares 3 and 7 knots only; the
  article states this, and cross-validation prefers 3 knots to 7 for every
  penalty. The study should be rerun after that fix (move
  `analysis/spirometry/output/full/` aside and run `make spirometry`).
- The group lasso and group TWIN fits keep 45 and 44 predictors, among them
  total protein, albumin and globulin (globulin is total protein minus
  albumin), and `infer()` refuses their refits as rank deficient ("rank 178
  of 179"; the package uses no generalized inverse or ridge). Inference is
  therefore available for group MCP only, which was the prespecified
  inference fit.

- Rerun (2026-11-03 to 2026-11-06; library equal to
  commit a55d498). The first runs were moved aside, not deleted, to
  `analysis/spirometry/output/aside-2026-11-03-pre18i/` (block cache,
  previous `summary.rds` and thumbnail). `run.R` now also records, for each
  fit, `selection$capacity_status`, `selection$basis_reduction`, the knots of
  every basis that uses fewer than the requested number, and the warnings of
  the call; no setting changed.
  - Capacity 15 is now evaluated in every fit. Cross-validated error for the
    group lasso is 0.02427 (3 knots), 0.02483 (7) and 0.02516 (15); group MCP
    0.02428, 0.02477, 0.02528; group TWIN 0.02423, 0.02475, 0.02515. All
    three still choose 3 knots, and every fit (main, placebo and stability)
    has the same selection, kept terms, function norms, objective, audits,
    refit tests, curves, placebo counts, stability counts and test MSE as the
    first run.
  - Reduced bases (capacity 15 only): ALT (`LBXSATSI`) 11 interior knots in
    the selection sample and 9 to 15 across the five folds; AST (`LBXSASSI`)
    10, and 9 to 13; glycohemoglobin (`LBXGH`) 12 in every sample (reduced
    from 13 merged quantile knots in one fold). Each group penalty call warns
    once, naming these predictors. Independently of the fix, tied values
    merge quantile knots for several predictors at every capacity (on the
    selection rows, 2 predictors use fewer than 3 knots, 8 fewer than 7 and
    19 fewer than 15).
  - (Superseded by the rerun below for group MCP, which accepts all
    starts.) Starts: group lasso 1,080 of 1,080 accepted, group MCP 2,058 of 2,160
    (102 reach maxit 2000, 23 of them at 3 knots, which exclude the same 3
    candidates as before), group TWIN 2,160 of 2,160.
  - (Superseded by the rerun below.) Timing (median of 3): group lasso 61.6 s, group MCP 117.6 s, group TWIN
    56.5 s, linear lasso 1.9 s; mgcv 370 s and 2,080 s with `select = TRUE`
    (one run each; mgcv does not depend on the fix).
  - The first rerun stopped after the mgcv fits with a parse error in
    `run.R`, because `run.R` was edited (to record the knot table) while the
    running R process was still reading the script. The script itself parses;
    the run was resumed from the cached blocks with the edited script.

- Rerun (2026-11-06; library equal to commit 5d4b3b6).
  `fit_additive()` now gives a group MCP or group TWIN start that reaches
  `maxit` a Newton rescue: line-searched Newton steps on the nonzero
  functions alternate with block sweeps until the same acceptance check
  passes at the same tolerance. A rescued point is a stationary point of the
  same objective; further sweeps could reach a different one.
  - Scope. The group MCP and group TWIN blocks (main, placebo, stability) were
    moved aside to `analysis/spirometry/output/aside-2026-11-06-pre18j/`, with
    the previous `summary.rds` and thumbnail, because the block cache is keyed
    by the sparsenal version, which did not change (0.0.1), and would have
    accepted them. The group lasso, linear lasso and mgcv blocks were kept,
    since they do not reach the new code. Refitting
    `placebo_01_group_lasso` and `stability_01_group_lasso` on this build gave
    `identical()` results to the cached blocks. Placebo draws and stability
    divisions call `set.seed(make_seed(...))` before their random draws
    in every iteration, so reusing blocks does not change them.
  - Timing. `run.R` now refits the group lasso and linear lasso main calls
    (`retime_*` blocks, median of 3) so that all `fit_additive()` times come
    from one build and one session; it stops unless the selected coefficients,
    objective and CV grid are identical to the cached fit. mgcv times stay
    from the earlier run (one run each).
  - `run.R` also records, per fit, the capped and rescued start counts, the
    rescue statuses, the Newton steps and the candidates of rescued starts.
  - Results. Every start of every fit is accepted (group MCP 2,160 of 2,160
    on the main split, up from 2,058) and no candidate is excluded (3 at the
    selected capacity and 10 over all capacities before). On the main split 99 group
    MCP starts reach the limit, all at the four smallest lambda without a
    curvature penalty, and all are rescued in a median of 2 and at most 5
    Newton steps; no group TWIN start needs it. Placebo fits: 97 to 107 group
    MCP starts per draw and 1 group TWIN start in total. Stability fits: 90 to
    119 group MCP starts per division and 2 group TWIN starts in total; in
    division 3 one start of the selected group MCP candidate is rescued.
    Selected candidates, kept terms, function norms, objectives, audits, refit
    tests, curves, bands, placebo counts, stability counts and test MSE are
    all unchanged from the previous run.
  - Times (median of 3): group lasso 61.2 s, group MCP 126.9 s, group TWIN
    56.7 s, linear lasso 1.9 s.
  - Events. The first full run was stopped by the memory guard during
    `stability_09_group_mcp`, because free memory on the machine fell below
    its floor (the job's peak was 2.6 GB). All 64 cached blocks were checked
    readable and complete, and the run resumed from them with the same code.
    A final pass from the cache added the candidate record to `run.R`; no block
    was recomputed.

- Fix round 1 after review (2026-11-06; no new fits, no block recomputed). The
  article's age comparison with GLI-2012 was rewritten: an earlier statement
  that the fit's decline "does not slow" and differs from GLI-2012 compared
  rates on different scales and is withdrawn. `run.R` now also records the
  curvature and lambda of rescued starts, the interior knots of the age term,
  the standard deviation of the group MCP selection fit's residuals on the
  inference rows at ages 20 to 29 and 70 to 79, and the earlier mgcv time
  (`meta$earlier_mgcv_seconds`, 344 s, from the 2026-11-02 run; all other mgcv
  times are from the 2026-11-03 run). The machine-specific library path was
  removed from `summary.rds` (`meta$library` dropped; the file attribute of
  sparsenal in `sessionInfo` set to `DESCRIPTION`). All other summary fields are
  `all.equal` at tolerance 0 to the previous file. During that run swap
  was nearly full (about 37 of 39 GB, from other work), which may affect its
  timings.

## Details not stated in the article

The article was shortened on 2026-11-06 at the author's request, and these details moved here. Numbers are from `vignettes/articles/results/spirometry/summary.rds`, except where another run is named.

- Pilot: see the first paragraph under "Decisions" above.
- Sample accounting: see "Rows" under "Decisions" above (9,118 female grade A or B records, 1,423 under 12, 1,330 of the remaining 7,695 with a missing predictor).
- Acceptance check. The relative duality gap bounds the relative distance of the objective from its minimum; the fixed-point residual is the largest change that one further update of a single function would make to its coefficients, relative to their size; one sweep updates each function once with the others held fixed. Selected fits: group lasso gap 5.6e-8; group MCP and group TWIN largest relative blockwise improvement at most 4.4e-15.
- Newton rescue. On the main split, the 99 group MCP starts that reached the limit of 2,000 sweeps are at the four smallest lambda without a curvature penalty and passed after a median of 2 and at most 5 Newton steps. Placebo fits: 97 to 107 group MCP starts per draw and 1 group TWIN start in total, none for a selected candidate. Stability fits: 90 to 119 group MCP starts per division and 2 group TWIN starts in total; in division 3 one start of the selected group MCP candidate needed Newton steps (fold 4, per the review; the returned fit on the full sample is not rescued).
- Knots. On the selection rows, 2 predictors use fewer than 3 knots (cotinine and the eosinophil count use 2), 8 use fewer than 7 and 19 fewer than 15. With 15 knots requested, ALT uses 11 interior knots in the selection sample and 9 to 15 across the folds, AST 10 and 9 to 13, and glycohemoglobin 12 in every sample.
- Tuning. The group lasso and group TWIN select lambda at 0.023 of its largest value, group MCP at 0.053. With placebos added, the group lasso's lambda moves to 0.035 in 9 of 10 draws.
- Age curve (group MCP). Slope on the log scale about -0.009 per year at ages 30 to 45 and -0.012 at ages 60 to 79. Rate in mL per year: -24 at age 70; largest in size near age 39, which the 3 knots at ages 23, 40 and 56 cannot establish. The GLI-2012 sentences behind the article's summary are at p. 1336 ("in a Caucasian adult male there is an accelerating cross-sectional decline in FEV1 after the age of 30 yrs, with a nadir at age 62 yrs when the annual loss ranges between 32 and 46 mL. The decline then decelerates, possibly reflecting a healthy survivor effect") and p. 1330 ("Although males and females have different lung volumes, the cross-sectional pattern after standardising for height is very similar (fig. 4)"); Fig. 4b is on p. 1332. The second derivative of the age function keeps one sign above age 56, and the GLI-2012 equations condition on height and ethnic group and describe healthy lifelong nonsmokers. GLI-2012 also reports that "a smoothing age spline was invariably required" for FEV1 (p. 1330).
- Secondary curve remarks. Height: the group lasso and group TWIN curves have smaller slopes above 170 cm than below 160 cm. Cotinine: the selection contribution is between -0.01 and 0.04 up to 1 ng/mL; the refit curve decreases steadily without the selection curve's dip and bump. Glycohemoglobin: above about 10 percent the sparsenal curves rise again and the mgcv curve rises less; at the largest value the refit contribution is 0.07 and the selection contribution -0.03.
- mgcv. The term with at most 0.1 effective degrees of freedom in the default GAM is total protein, which equals albumin plus globulin.
- Timing. Group MCP and group TWIN make about twice as many solver starts as the group lasso (2,160 against 1,080), because they also run a start from zero for each candidate. The `fit_additive()` calls were timed in one session on one build, and the mgcv fits on 2026-11-03; the same default mgcv call took 344 s on 2026-11-02, against 370 s reported.

## Run

From the package root, `make -f analysis/Makefile spirometry` runs `run.R`
and `thumb.R`. `spirometry-data` reruns `prepare.R` (check mode).
`spirometry-noise` reruns the numerical check. `spirometry-quick` runs a
reduced version that writes to `analysis/spirometry/output/quick/` (ignored
by git, not read by the article).

## Reference

Quanjer, P. H., Stanojevic, S., Cole, T. J., et al. (2012). Multi-ethnic
reference values for spirometry for the 3-95-yr age range: the global lung
function 2012 equations. European Respiratory Journal 40(6), 1324-1343.
doi:10.1183/09031936.00080312.

### Removed from the article in the second prose cut (2026-11-06)

The article no longer states the following, all of which remain in the results and in `run.R`: the construct map and the kept-by-construct counts (`res$construct`); the per-capacity cross-validated errors (3 knots lowest for every group penalty); the starts accepted, objectives, gaps, fixed-point residuals and block improvements of the selected fits; the linear lasso at the floor of its lambda grid; the GAM coefficient and smoothing-parameter counts; the MAE column of the score table; the timing table with run counts; and the note that a capacity is an upper bound on knots because ties merge quantile knots.
