# analysis

Scripts that produce the numbers used by the website articles. Results go to
`vignettes/articles/results/<study>/<name>.rds` through `write_results()` in
`_common.R`, which records the sparsenal version, seed information, date,
machine, and `sessionInfo()`. Articles read them through `read_results()`,
which stops when a file is missing or was written by a different sparsenal
version.

This folder and the results are excluded from the package build through
`.Rbuildignore` (`^analysis$`, `^vignettes/articles$`). Seeds come from
`make_seed()` in `_common.R`.

Contents:

- `_common.R`: `make_seed()`, `write_results()`, `read_results()`.
- `Makefile`: one target per study (`make -f analysis/Makefile <study>` from the package root).
- `coriell/`: array CGH of 15 Coriell cell strains (Snijders et al. 2001); article `coriell`.
- `births/`: daily numbers of births in the United States, 1994 to 2014 (FiveThirtyEight, CC BY 4.0), a trend over the calendar year and effects of single days; article `births`.
- `coal/`: yearly counts of British coal-mining disasters, 1852 to 1961 (boot::coal); article `coal`.
- `county/`: change in the percentage of uninsured adults in 3,108 U.S. counties, 2013 to 2016 (Census SAHIE), on the county adjacency graph; article `county`.
- `bullet-cluster/`: Chandra X-ray images of the Bullet Cluster (1E 0657-56), ten observations binned to 150 x 150 count and exposure grids, Poisson fused lasso with a log-exposure offset, scored against a kernel smoother on the nine later observations; article `bullet-cluster`.
- `spirometry/`: log FEV1 of 6,365 female NHANES 2007-2012 participants against 55 anthropometric, socioeconomic and laboratory predictors, sparse additive models; article `spirometry`.
- `stratified/`: percentage of uninsured adults in 3,121 U.S. counties of 46 states, 2023 (Census SAHIE, USDA ERS), with slopes of six characteristics shared among states; article `stratified`.
- `overlap/`: progression of diabetes in 442 patients (Efron et al. 2004) against 10 baseline variables and their 45 pairwise interactions, latent and direct overlapping group lasso with strong hierarchy; section on main effects and interactions of the article `overlapping-groups`.
- `fusion/`: simulations and data analyses of penalties on differences (counties by state, an image of coefficients, joint fusion on a grid, hotel review words on a tree); article `fusion`.
- `penalties/`: simulations of the lasso, MCP and TWIN with 200 predictors, five correlation patterns and 100 to 3,200 observations (`run.R`), and a check of local minima (`minima.R`); article `penalties`.
- `overlapping-groups/`: simulations and a data analysis of overlapping group penalties (a rectangle on a grid, wavelet coefficients of an image, sets of genes in a Cox model, interactions in the strength of concrete); article `overlapping-groups`.
- `benchmark/selection/`: lasso variable selection, five fold cross validation and expected prediction loss in the article on [lasso accuracy](../vignettes/articles/lasso-accuracy.Rmd). See `benchmark-selection` and `benchmark-decisions` in the Makefile. Run `Rscript analysis/benchmark/selection/threshold.R` to compare two glmnet thresholds at each penalty on the full sample. Add `--folds` to repeat the comparison in the five training folds. Add `--quick` to restrict either calculation to one example per response family. These supplementary comparisons do not enter the timings.
- `benchmark/`: matched-accuracy speed benchmark of sparsenal against glmnet, grpreg, ncvreg, SSLASSO and genlasso on simulated designs, one per penalty family, the lasso census against glmnet, the overlapping group lasso, the accuracy at default settings, and the lasso and group lasso against every major package (adelie, biglasso, ncvreg, sparsegl, gglasso; `make -f analysis/Makefile benchmark-broad`); article `benchmark` and the package README.
- `ames/`: 2,930 house sales in Ames, Iowa, 2006 to 2010 (De Cock 2011), Huber and squared-error loss with a group penalty; article `house-prices`.
- `readme/`: figures and facts for the package README (`README.Rmd` at the package root): six simulated examples of structure (`structures_fig.R`), the pictures in the penalty table (`penalty_icons.R`), the speed figures from the benchmark results (`speed_fig.R`, `time_fig.R`, `structured_fig.R`), the package hex sticker (`logo.R`, `make -f analysis/Makefile logo`), and a global-null simulation for the inference figure; `make -f analysis/Makefile readme` redraws them and renders the README.
- `tools/lint_prose.R`: `lint_prose(file)` checks prose rules on an `.Rmd`.
- `tools/test_tools.R`: tests for the helpers above.

Run one script per process under the memory guard, for example:

```
python3 ~/sparsenal-tools/rslot.py -- \
  python3 ~/sparsenal-tools/memguard.py 4000 <log> -- \
  Rscript analysis/<script>.R
```

If the guard prints "refusing to start", wait and retry.
