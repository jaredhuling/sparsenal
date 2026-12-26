# county: change in the percentage of uninsured adults, U.S. counties, 2013 to 2016

Produces the results read by `vignettes/articles/county.Rmd`.

## Data

All inputs are U.S. Census Bureau products, works of the U.S. government and in
the public domain in the United States (17 U.S.C. 105). Raw files are kept
outside the repository in
`~/sparsenal-data/county/raw/`; only the processed
tables below are in `vignettes/articles/data/county/`.

| File | Source (URL) | Vintage | Downloaded |
|:--|:--|:--|:--|
| `sahie-2013-csv.zip` | Small Area Health Insurance Estimates (SAHIE), https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-2013-csv.zip | 2013 estimates, "Updated" release of May 2016 (file created 12 Aug 2016; server date 6 Apr 2017) | 2026-10-21 (hash rechecked against a fresh download 2026-10-31) |
| `sahie-2016-csv.zip` | https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-2016-csv.zip | 2016 estimates (server date 28 Mar 2018) | 2026-10-21 (rechecked 2026-10-31) |
| `county_adjacency2010.txt` | Census 2010 County Adjacency File, https://www2.census.gov/geo/docs/reference/county_adjacency.txt (page: https://www.census.gov/geographies/reference-files/2010/geo/county-adjacency.html) | 2010 geography (server date 3 Jun 2015) | 2026-10-31 |
| `county_adjacency2025.txt` | Census 2025 County Adjacency File, https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2025.txt (page: https://www.census.gov/geographies/reference-files/time-series/geo/county-adjacency.html) | 2025 geography, with shared-boundary lengths (server date 15 Sep 2025) | 2026-10-31 |
| `cb_2016_us_county_20m.zip`, `cb_2016_us_state_20m.zip` | 2016 cartographic boundary files, 1:20,000,000, https://www2.census.gov/geo/tiger/GENZ2016/shp/ | 2016 (server date 6 Apr 2017) | 2026-10-31 |

Also downloaded but not used by the scripts: `county_adjacency2024.txt` (2024
file) and, under `~/sparsenal-data/a06-candidates/census_acs/raw/`,
`county_adjacency2023.txt`. The 2023 to 2025 files use Connecticut's planning
regions (2022), which do not match the 2013 and 2016 county estimates, so the
graph is built from the 2010 file.

SHA-256 of the raw files:

```
83f17ce5816b358a442966cfbf4d70f7f2b15453b6727f591ca2f0c1f1756158  sahie-2013-csv.zip
f06b7c857e1f72f1ef24d2b9412b2a6d028cd88d87b9f0ae5025653b5954551a  sahie-2016-csv.zip
b6df774db9ad5b94c47036379e207dd4622e46ef22c01ca2b7603453a4901014  county_adjacency2010.txt
8233d2aed342f62eb02bae9f9002ad1d8fc6bd82d739185eba8bad832bf8fc87  county_adjacency2025.txt
96bf079b2c0edacbd8ee60aa600270f390534a30f1fee128dab23a3b9a28891b  cb_2016_us_county_20m.zip
54280810a6d1443ec91f98070fedbc9c1df81603ab317659c44aca781389f308  cb_2016_us_state_20m.zip
912ca408163016864fe64aaf667b53ad03a19ce4acbc586d3ac508395bdac980  county_adjacency2024.txt (not used)
```

Documentation consulted (2026-10-31): the SAHIE methodology summary
(https://www.census.gov/programs-surveys/sahie/technical-documentation/methodology/demographic-income-model.html):
the estimates are model-based, combining American Community Survey (ACS) data
with administrative records and Census 2010 data, and "each year's estimates
are adjusted so that, before rounding, the county estimates sum to their
respective state totals"; and the SAHIE FAQ
(https://www.census.gov/programs-surveys/sahie/about/faq.html): margins of error
are at the 90 percent level, and for a comparison of the same area in two years
the square root of the sum of the squared margins is an approximate upper bound
on the margin of error of the difference.

## Processing (`prepare.R`)

- Population: adults aged 18 to 64 (`agecat = 1`), all races, both sexes, all
  incomes, counties (`geocat = 50`). P60-260 (below) notes that from 2014
  "people under age 65, particularly adults aged 19 to 64, may have
  become eligible for coverage options under the ACA".
- Response: `change` = PCTUI(2016) - PCTUI(2013), in percentage points.
  `se_change` = sqrt(moe13^2 + moe16^2) / 1.645 (from the 90 percent margins;
  an approximate upper bound, see above).
- Counties: the 48 contiguous states and the District of Columbia (Alaska and
  Hawaii have no land border with another state). Shannon County, SD (46113) was
  renamed Oglala Lakota County (46102) in 2015 with the same territory and is
  recoded. Bedford city, VA (51515) became part of Bedford County (51019) in
  2013; it is dropped and the 2013 estimate of Bedford County is used as
  published. 3,108 counties, each with both years.
- Graph: counties are adjacent when the Census 2010 County Adjacency File lists
  them as neighbors (boundaries that fall in water count, as the file documents),
  except pairs that the 2025 file lists with a shared boundary of length zero,
  which meet at a single point (346 pairs, for example at the Four Corners). 46
  pairs of the 2010 file are absent from the 2025 file (32 of them in
  Connecticut, 14 elsewhere) and are kept; 3 pairs
  of the 2025 file with a positive length are absent from the 2010 file and are
  not added. The graph has 8,890 edges, is connected, and has no isolated
  county.
- Expansion status as of 1 January 2016, from Barnett, J. C. and Berchick, E. R.
  (2017), Health Insurance Coverage in the United States: 2016, Current
  Population Reports P60-260, U.S. Census Bureau, Table 6 (the "Medicaid
  expansion state?" column and its footnotes for states that expanded after
  1 January 2014), https://www.census.gov/content/dam/Census/library/publications/2017/demo/p60-260.pdf.
  29 of the 49 jurisdictions expanded (28 states and DC; Alaska and Hawaii,
  also expansion states, are outside the graph). Michigan, New Hampshire and
  Pennsylvania expanded after 1 January 2014 and by 1 January 2015; Indiana and
  Montana after 1 January 2015 and by 1 January 2016. Louisiana is coded as not
  expanded: it expanded during 2016 (Berchick, Hood and Barnett (2018), Health Insurance Coverage in the United States: 2017, P60-264, whose
  introduction states that Louisiana expanded Medicaid eligibility by
  1 January 2017, after the three states that did so by 1 January 2016, https://www.census.gov/content/dam/Census/library/publications/2018/demo/p60-264.pdf), so its 2016 estimate may partly reflect expansion; the
  edges touching Louisiana are removed in a sensitivity analysis. Wisconsin is
  coded as not expanded, as in Table 6.
- Edge classes: `within` (same state), `policy` (different states with
  different status), `placebo` (different states with the same status):
  7,611, 442 and 837 edges.
- `map_polygons.rds`: county and state outlines and the shared border of each
  pair of adjacent states (Albers equal-area conic, EPSG 5070, kilometers), for
  the maps only. Three state pairs whose county edges cross water only (for
  example across Lake Michigan) have no drawn border.

SHA-256 of the processed files: see the end of this file.

## Estimand (fixed before any fit was examined)

For fitted values `b` on the counties and an edge class, the statistics are the
mean absolute fitted difference `|b_i - b_j|` over the edges of the class and
the fraction of those edges with a nonzero fitted difference (above
1e-8 (1 + max |b|), the tolerance `cv.sparsenal()` uses to count fused regions).
The comparison of interest is policy against placebo borders, with
within-state edges as a reference. The same statistics are computed on the raw
changes. Reference distribution: the expansion labels are permuted at random
across the 49 jurisdictions (keeping 29 expansion), the fitted values held
fixed (the fits do not use the labels), and the statistic is the mean absolute
difference over policy edges minus that over placebo edges; the p-value is
(1 + #{permuted >= observed}) / (B + 1) with B = 9,999. This measures how
unusual the observed grouping of states is among arbitrary groupings of the
same size; it is not a test of a causal effect, since expansion was not
assigned at random. Sensitivity: edges touching Louisiana removed.

## Study (`run.R`)

- sparsenal: `cv.sparsenal(NULL, y, penalty, D = D)` with `D =
  graph_diff_matrix(edges, 3108)` for `"genlasso"` (graph fused lasso),
  `"genmcp"` (generalized MCP, default gamma 3) and `"gentwin.b"` (TWIN, tau
  searched jointly with lambda), Gaussian data thinning with K = 5 parts and
  sigma from the package's MAD estimate; lambda at `lambda.min`. SURE
  (`method = "sure"`) on the same fused-lasso path. Seeds from
  `make_seed("county", method, "thin")`.
- Weighted sensitivity: `sparsenal(NULL, y, penalty = "genlasso", D = D,
  weights = w)` with `w` proportional to `1 / se_change^2` (mean 1).
  `cv.sparsenal()` does not accept observation weights for `x = NULL`, so
  `run.R` thins by hand with the published standard errors (heteroscedastic
  Gaussian thinning; see the comments in `run.R`).
- Same-objective comparators at the fused-lasso selection: genlasso
  `fusedlasso(y, graph = g, maxsteps = 100000, minlam = lambda)` (the exact dual
  path from the top down to the selected lambda; `coef()` there), and CVXR with
  CLARABEL, at tight tolerances (`tol_gap_abs = tol_gap_rel = tol_feas =
  1e-12`, the reference objective) and at its defaults (timed). Objective:
  (1/2) ||y - b||^2 + lambda sum over edges |b_i - b_j|, identical in the three
  packages (checked on the path at lambda = 20, 15, 12 against genlasso,
  maximum coefficient difference 2e-14).
- Nonconvex check (`nonconvex_check.R`, results `nonconvex.rds`): generalized
  MCP and TWIN refit from a cold start at the selected lambda (and tau) and
  compared with the path solution by objective value and certificate; the
  generalized MCP objective is also written out and evaluated at `b = y`.
- Held-out counties (`holdout.R`, results `holdout.rds`): ten random folds of
  counties, each given weight 1e-6 while both penalties are fit at 45 values of
  lambda, compared with the mean of the neighboring counties and the mean of the
  state. One block per penalty and fold, so a stopped run resumes.
- Timing: median of 5 runs for sparsenal and CVXR, 3 runs for genlasso; one
  process; clean -O2 build of sparsenal.

## Run

From the package root, `make -f analysis/Makefile county` runs `run.R`,
`nonconvex_check.R`, `holdout.R` and `thumb.R` (about 50 minutes on an Apple M4 Max, of
which TWIN's tuning takes about 36). `county-data` reruns `prepare.R` (needs the raw files above and sf).
`county-quick` fits the fused lasso and genMCP only and writes to
`analysis/county/output/` (ignored by git, not read by the article).

## Processed files (`vignettes/articles/data/county/`), SHA-256

```
0a11f51208582ad29920e1503a82ab5f2561503270642afab4bf3fe96df28ddd  county_change.csv
5102f53dd1762d6cea70a8d67db6378b79815ffa96e071f5fb941a96388a3e74  county_edges.csv
965fb719f7acc3ed085a48a8a5c1f0263ec905e56717f062ab2584933d37663a  map_polygons.rds
b0abde87fec9197a10069d7549f744ee720f39583bc5f6af388287e39eb363e8  states.csv
```

Results: `vignettes/articles/results/county/summary.rds` (`run.R`) and
`nonconvex.rds` (`nonconvex_check.R`) and `holdout.rds` (`holdout.R`); thumbnail
`vignettes/articles/figures/county-thumb.png` (`thumb.R`).
