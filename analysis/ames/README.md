# ames: house sales in Ames, Iowa, 2006 to 2010

Produces the results read by `vignettes/articles/house-prices.Rmd`.

## Data

- 2,930 sales with 74 variables: the data set `ames` of the R package modeldata
  1.5.1 (MIT license), written unchanged to
  `vignettes/articles/data/ames/ames.csv.gz` on 2026-12-25. The data were
  published by De Cock, D. (2011), Ames, Iowa: Alternative to the Boston Housing
  Data as an End of Semester Regression Project, *Journal of Statistics
  Education*, 19(3), doi:10.1080/10691898.2011.11889627 (article read
  2026-12-25; metadata checked against Crossref).
- `Sale_Condition`, `Sale_Type` and the coordinates are not used in the models.

## Study (`run.R`)

- `design.R`: columns of the design, also shown in the article.
- Fits with a group lasso (and group MCP) on the logarithm of the price:
  `cv_robust()` and `cv.sparsenal()` at `lambda.min`; each standardizes the
  columns of its training rows.
- 40 random splits, two thirds of all sales for training, errors for the held-out
  sales recorded as normal. Comparators: squared-error loss on all sales, without
  the five houses above 4,000 square feet (recommendation of De Cock), and on
  normal sales only.
- The measures and the comparison by recorded condition were fixed before the
  first fit; the two comparators with additional knowledge were added after a
  pilot with 10 splits.
- Run time about 10 minutes. `thumb.R` draws the gallery thumbnail.
