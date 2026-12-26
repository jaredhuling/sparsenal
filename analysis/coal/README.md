# coal: British coal-mining disasters, yearly counts 1852 to 1961

Produces the results read by `vignettes/articles/coal.Rmd`.

## Data

- Source: the `coal` data frame of the CRAN package boot, version 1.3-31
  (package license "Unlimited"; accessed 2026-10-31 from the installed
  package; cited in the article as Canty, A. and Ripley, B. (2024), boot:
  Bootstrap R (S-Plus) Functions, R package version 1.3-31, from
  `citation("boot")`). It gives the dates of 191 explosions in coal mines with 10
  or more fatalities, from 15 March 1851 to 22 March 1962. The boot
  documentation gives its source as Hand, D. J., Daly, F., Lunn, A. D.,
  McConway, K. J. and Ostrowski, E. (1994), *A Handbook of Small Data Sets*,
  Chapman and Hall (not read), and lists as a reference Jarrett, R. G. (1979), A note on
  the intervals between coal-mining disasters, *Biometrika* 66(1), 191-193,
  doi:10.1093/biomet/66.1.191 (metadata checked against Crossref 2026-10-31;
  read 2026-11-02 from the JSTOR copy supplied by the author, in
  literature/applications/jarrett_1979_coal_mining_disasters.pdf: 191
  explosions with 10 or more killed, 15 March 1851 to 22 March 1962, compiled
  from the Colliery Year Book and Coal Trades Directory, correcting Maguire,
  Pearson and Wynn, 1952). The article cites Jarrett (1979) as the compiler of
  the series; Hand et al. (1994) is not read and not cited. The dates are a historical record.
- `prepare.R` writes, into `vignettes/articles/data/coal/`:
  - `coal_dates.csv`: the 191 dates as in boot (integer part the year,
    fraction the elapsed part of the year);
  - `coal_annual.csv`: counts per calendar year for the 110 complete years
    1852 to 1961 (186 events), including years with no event. Identical to
    `vignettes/assets/coal-disasters.csv` used by the earlier vignette
    (`prepare.R` checks this).
- SHA-256:

  ```
  0f8de2545170d8b1f344163d9cda69b9b0802a190dadf5be0487dd302a3a4927  coal_annual.csv
  f57c948d6ca2d1e484ec2d28864a82643af7219e5c20c57edf8d56fc85a1c08a  coal_dates.csv
  ```

## Study (`run.R`)

- sparsenal: `cv.sparsenal(NULL, y, family = "poisson", penalty = "genlasso",
  D = D)` with `D = fusion_matrix_1d(110)` (fused lasso) and
  `D = trendfilter_matrix(110, k = 2)` (second differences, linear trend
  filtering), default path (100 values of lambda) and K = 5 Poisson thinning
  parts; lambda at `lambda.min`. Seeds from `make_seed("coal", method, ...)`.
- Comparator: changepoint 2.3, `cpt.meanvar(y, test.stat = "Poisson")` at
  its defaults (`method = "PELT"`, `penalty = "MBIC"`, `minseglen = 2`).
  Segment rates are its segment means. It minimizes a penalized Poisson
  likelihood over segmentations, not the sparsenal objective, so its timing is
  wall time at default settings and not at matched accuracy.
- Task measure (fixed before scoring): held-out
  Poisson deviance over 50 random event splits. Each year's count is split
  binomially, 80 percent of events to training and 20 percent to testing;
  every method sees only the training counts (sparsenal with offset
  `log(0.8)`, changepoint rates divided by 0.8, and a constant-rate baseline),
  and the test counts are scored against 0.2 times each fitted rate.
  Infinite deviances (a zero fitted rate where a test event occurs) are
  recorded. In each split the test deviance is also computed along the whole
  sparsenal path, to compare `lambda.min` with the best lambda on the path for
  the test counts.
- Timing: median of 10 runs (changepoint: 10 runs of 100 calls each, divided
  by 100).

## Run

From the package root, `make -f analysis/Makefile coal` runs `run.R` and
`thumb.R` (about 75 seconds on an Apple M4 Max). `coal-data` reruns
`prepare.R` (needs boot). `coal-quick` runs 3 splits and writes to
`analysis/coal/output/` (ignored by git, not read by the article).
