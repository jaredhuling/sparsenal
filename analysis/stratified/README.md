# stratified: county uninsured rates in 2023, slopes by state

Produces the results read by `vignettes/articles/stratified.Rmd`.

## Data

All inputs are works of the U.S. government, not subject to copyright in the
United States (17 U.S.C. 105). The Census citation policy
(https://www.census.gov/about/policies/citation.html) asks that the Census
Bureau be cited as the source. Raw files are kept outside the repository in
`~/sparsenal-data/stratified-candidates/county-uninsured/`
(and the adjacency file in `~/sparsenal-data/county/raw/`);
only the processed tables are in `vignettes/articles/data/stratified/`.

| File | Source | Downloaded |
|:--|:--|:--|
| `sahie-2023-csv.zip` (contains `sahie_2023.csv`, file date 27 Jun 2025) | Small Area Health Insurance Estimates 2023, https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-2023-csv.zip | 2026-10-31 |
| `poverty2023.csv` | USDA ERS county-level data sets, poverty estimates 2023, https://www.ers.usda.gov/media/5496/poverty-estimates-for-the-united-states-states-and-counties-2023.csv?v=96581 | 2026-10-31 |
| `unemp_income.csv` | USDA ERS, unemployment and median household income 2000-23, https://www.ers.usda.gov/media/5497/unemployment-and-median-household-income-for-the-united-states-states-and-counties-2000-23.csv?v=18923 | 2026-10-31 |
| `education.csv` | USDA ERS, educational attainment 1970-2023, https://www.ers.usda.gov/media/5495/educational-attainment-for-adults-age-25-and-older-for-the-united-states-states-and-counties-1970-2023.csv?v=84551 | 2026-10-31 |
| `county_adjacency2025.txt` | Census 2025 County Adjacency File, with shared-boundary lengths (also used by the county study; see `analysis/county/README.md`) | 2026-10-31 |

The ERS page (https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data,
"last updated 1/31/2025" for the three files) lists these addresses; on
2026-11-06 each address returned a file with the same SHA-256 as the copy used.
`sahie-2022-csv.zip` was also downloaded and is not used.

SHA-256 of the raw files:

```
227b1eaa20f9b30644150207fa7db3bccd4a9c1cbe77d429555ad01474421a93  sahie-2023-csv.zip
bf1d211535878df26e281509151017577ec60383deaa5a905b405084e0841bf2  sahie_2023.csv
05058f471f89f3d15be0f86b6b28a3bd9c7f6a6d76837a50271f7fa3d9369c1f  poverty2023.csv
b35420f8078758a679774417544b9bd4f53f4d894bbc43f38af770cd0f7f0902  unemp_income.csv
4348b20e6f3ed96265b191443cffb7366f6bc3a73f7cba49c5a41e748dae2b7b  education.csv
8233d2aed342f62eb02bae9f9002ad1d8fc6bd82d739185eba8bad832bf8fc87  county_adjacency2025.txt
```

## Processing (`prepare.R`)

- Response `y`: SAHIE `PCTUI`, percent uninsured, adults 18 to 64 (`agecat = 1`),
  all races and sexes, all incomes (`iprcat = 0`), counties (`geocat = 50`);
  `moe` is its published 90 percent margin of error.
- `low_income`: 100 x NIPR(`iprcat = 3`, at or below 138 percent of poverty) /
  NIPR(`iprcat = 0`), same age group.
- From ERS: `log_income` = log `MEDHHINC_2023`; `unemp` =
  `Unemployment_rate_2023`; `bachelor` and `no_hs` = percent of adults with a
  bachelor's degree or higher and without a high school diploma, 2019-23;
  `rural` = 1 when `Rural_Urban_Continuum_Code_2023` is 4 to 9 (nonmetropolitan).
- SAHIE has 3,144 county rows. Ten have a missing value: Kalawao, HI (SAHIE
  note 3) and the nine Connecticut planning regions, which have no ERS
  economic values. States with fewer than 10 remaining counties are dropped
  (Delaware 3, Hawaii 4, Rhode Island 5; Connecticut has none left; the
  District of Columbia has one county), because a separate regression with
  7 coefficients per state needs more counties than that. Result: 3,121
  counties in 46 states, 10 to 254 per state.
- `state_rates.csv`: SAHIE state rows (`geocat = 40`), adults 18 to 64: the
  uninsured rate at or below 138 percent of poverty, above it (by
  subtraction), and their difference `gap`.
- Medicaid expansion status as of 1 January 2023, from the note to Figure 6 of
  Keisler-Starkey, K. and Bunch, L. N. (2024), Health Insurance Coverage in the
  United States: 2023, Current Population Reports P60-284, U.S. Census Bureau
  (https://www.census.gov/library/publications/2024/demo/p60-284.html; figure
  at https://census.gov/content/dam/Census/library/visualizations/2024/demo/p60-284/figure6.pdf).
  Of the 46 states, 12 had not expanded: AL, FL, GA, KS, MS, NC, SC, SD, TN,
  TX, WI, WY. South Dakota implemented expansion on 1 July 2023 and North
  Carolina on 1 December 2023 (KFF, Status of State Action on the Medicaid
  Expansion Decision, https://www.kff.org/affordable-care-act/state-indicator/state-activity-around-expanding-medicaid-under-the-affordable-care-act/,
  read 2026-11-06); the analysis also codes them as expanded, or omits them.
  The pilot (spike) coded them as expanded.
- `state_edges.csv`: two states are adjacent when a pair of their counties has
  a shared boundary of positive length in the 2025 adjacency file (contact at
  a single point, as at the Four Corners, does not count; boundaries in water
  do, as the file documents). 100 pairs; Alaska has no neighbor.

SHA-256 of the processed files (2026-11-06):

```
eeb6967902da06f1b9be644fddf11c5e44ae27fa10ec7bce8313d26705f092a4  county_uninsured.csv
9a0c60aebfb00d121f24ff5f542b7383f39caee9d717157abd8596bae6647cf5  state_edges.csv
96cad96d5ff8ab9229bb252eff9cf110ea6ed42bb75361be4213e38650cde980  state_rates.csv
```

## Study (`run.R`)

- Model: percentage of uninsured adults on an intercept for each state and the
  slopes of six standardized characteristics, one slope per state, with a
  penalty on the differences between the slopes of any two states
  (`fuse(z, by = state)`, 6 x 1,035 differences). n = 3,121, 46 states.
- Lasso penalty; 40 values of lambda, five folds within the states, seeds from
  `make_seed("stratified", "terms folds", ...)`.
- 20 random splits, with one third of the counties of each state held out
  (`make_seed("stratified", "split", k)`). Comparators: common slopes, separate
  slopes, a mixed model with independent random slopes (lme4, REML), and the
  same terms with the MCP.
- `outside`: share of the splits in which the slope of a state differs from
  the slope of the largest set of states.
- Run time about 15 minutes. `thumb.R` draws the gallery thumbnail.
