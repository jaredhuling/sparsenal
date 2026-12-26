# fusion: penalties on differences between coefficients

Produces the results read by `vignettes/articles/fusion.Rmd`.

## Blocks

`run.R` writes one file per block to `vignettes/articles/results/fusion/`; `--only=county,heart,regions,words` runs some of them.

- `county`: error for 1,491 counties left out, with 100 to 1,600 counties in the fit, 50 random samples. No state effect, separate state effects by least squares, a mixed model (lme4), fused lasso and fused MCP (10 folds, `lambda.min`).
- `heart`: 400 coefficients on a 20 by 20 grid, n = 200, noise standard deviation 2, 20 datasets. Lasso, fused lasso and fused MCP (5 folds, `lambda.min`).
- `regions`: three slopes at each of 256 locations with six observations each (n = 1,536), 10 datasets. Separate regressions, separate fusion of each slope, joint fused lasso and joint fused MCP (6 folds, `lambda.min`).
- `words`: ratings of 500 hotel reviews and counts of 200 adjectives, tree fusion against the lasso in 20 random splits of 400 and 100 reviews.

The speed figure of the article reads `results/benchmark/structured.rds` (`analysis/benchmark/structured.R`).

## Data

- County uninsured rates and state borders: `vignettes/articles/data/stratified/`, described in `analysis/stratified/README.md`. Alaska is left out because it has no neighbor among the states of the data.
- Hotel reviews: `data.dtm`, `data.hc` and `data.rating` of the CRAN package rare 0.1.2 (Yan, X. and Bien, J. (2020), Rare feature selection in high dimensions, *Journal of the American Statistical Association* 116(534), 887 to 900). No copy is stored in the repository. `run.R` loads the data from the installed package, or from the folder in the environment variable `RARE_DATA`, and writes only the estimated coefficients and errors.
- The article also uses `Nile` and `iris` (datasets), and `mcycle` and `Insurance` (MASS).

## Run

`make -f analysis/Makefile fusion` from the package root (`fusion-quick` for a short check with output in `analysis/fusion/output/`).
