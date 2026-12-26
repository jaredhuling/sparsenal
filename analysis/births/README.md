# births: daily numbers of births in the United States, 1994 to 2014

Produces the results read by `vignettes/articles/births.Rmd`.

## Data

- Source: https://github.com/fivethirtyeight/data/tree/master/births, files
  `US_births_1994-2003_CDC_NCHS.csv` (National Center for Health Statistics)
  and `US_births_2000-2014_SSA.csv` (Social Security Administration),
  downloaded 2026-12-25. License of the repository: CC BY 4.0.
- `prepare.R <folder>` combines them into `vignettes/articles/data/births/births.csv`:
  the first file up to 1999, the second one from 2000 on.
- SHA-256:

  ```
  2d0d0c2734468e22a7195f30bfee99885da2322ccf538dbad5d2125d4a06c011  US_births_1994-2003_CDC_NCHS.csv
  67ed396cecc999664a737ee75f287cf3472e24c3257fcca795b672579f0ed910  US_births_2000-2014_SSA.csv
  cf4093dad388e69b4dfc600ae62a8a8e747ab75bd87215d3b763dbdf5e88d485  births.csv
  ```

## Study (`run.R`)

- `calendar.R` computes the calendar variables; the article shows this file.
- Model: log births on a trend over the 366 calendar days (second differences),
  an effect of each calendar day, a separate effect of each calendar day on
  weekends, and an effect of each holiday with a moving date; effects of the
  year and weekday are not penalized. The year starts on March 1.
- Fits: MCP and lasso for 2000 to 2009 (n = 3,653), MCP for 1994 to 1999
  (n = 2,191) and 2010 to 2014 (n = 1,826); 50 values of lambda, ten folds of
  whole months, seeds from `make_seed("births", "folds", <period>)`.
- Errors: the calendar effects of 2000 to 2009 are held fixed and the effects of
  the years and weekdays are estimated again in the other two periods.
  Comparators: year and weekday only; a cyclic smooth curve with the moving
  holidays; separate averages; a smooth curve with random effects of the days
  (mgcv, REML). The last two have effects for weekends.
- The first version of the model had no effects for weekends. They were added
  after its residuals and its errors in the other periods had been examined.
- Run time: about 13 minutes. `thumb.R` draws the gallery thumbnail.
