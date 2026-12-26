# overlapping-groups: penalties on groups that share coefficients

Produces the results read by `vignettes/articles/overlapping-groups.Rmd`.

## Blocks

`run.R` writes one file per block to `vignettes/articles/results/overlapping-groups/`; `--only=rectangle,image,genes,concrete` runs some of them.

- `rectangle`: coefficients equal to one in a 5 by 7 rectangle of a 12 by 12 grid, noise standard deviation 1, n = 100, 150, 200 and 300, 50 datasets each. Lasso, latent penalty on the 100 patches of size 3 by 3, and direct penalty on the 44 half-planes with weights one, the square root of the size, and the weights (W3) of Jenatton, Audibert and Bach (2011) with factor 0.5. Each with the lasso and MCP (5 folds, `lambda.min`).
- `image`: Haar wavelet coefficients of a 64 by 64 image with noise standard deviation 0.25, 20 noisy images. Lasso, and group lasso and MCP on the tree of squares, at the `lambda` with the smallest error.
- `genes`: Cox model with 200 patients and 59 genes in eight sets of ten, of which neighbors share three, 50 datasets. Lasso, direct and latent penalties, each with the lasso and MCP (5 folds, `lambda.min`).
- `concrete`: 50 random splits of the mixtures (80 percent for the fit). Main effects by least squares, and the lasso, MCP and `hierarchy()` versions of both for main effects and interactions, at `lambda.min` and `lambda.1se`.

The speed figure of the article reads `results/benchmark/structured.rds` (`analysis/benchmark/structured.R`).

## Data

The concrete data are `vignettes/articles/data/concrete/concrete-strength.csv`. The other data are simulated.

- Source of the concrete data: Yeh, I. (1998), Concrete Compressive Strength [Dataset], UCI Machine Learning Repository, dataset 165, doi:10.24432/C5PK67, license CC BY 4.0. Source article: Yeh, I.-C. (1998), Modeling of strength of high-performance concrete using artificial neural networks, *Cement and Concrete Research* 28(12), 1797-1808, doi:10.1016/S0008-8846(98)00165-3.
- `prepare_concrete.R` rebuilds the table from the UCI archive and checks that it equals the stored copy: shorter column names, 25 exact duplicate records removed (1,030 to 1,005), and `recipe`, a number for each of the 428 mixtures.

## Run

`make -f analysis/Makefile overlapping-groups` from the package root (`overlapping-groups-quick` for a short check with output in `analysis/overlapping-groups/output/`).
