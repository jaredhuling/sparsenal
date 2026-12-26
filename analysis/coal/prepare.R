# Coal-mining disasters: yearly counts from boot::coal.
#   Rscript analysis/coal/prepare.R
# Run from the package root. Needs boot. Writes the event dates and the yearly
# counts for the complete calendar years 1852 to 1961 to
# vignettes/articles/data/coal/ and checks the yearly counts against the CSV
# used by the earlier vignette (vignettes/assets/coal-disasters.csv).
ddir <- file.path("vignettes", "articles", "data", "coal")
dir.create(ddir, recursive = TRUE, showWarnings = FALSE)
env <- new.env()
utils::data("coal", package = "boot", envir = env)
dates <- env$coal$date
stopifnot(length(dates) == 191L, !is.unsorted(dates))
years <- 1852:1961                                  # complete calendar years only
counts <- tabulate(match(floor(dates), years), nbins = length(years))
utils::write.csv(data.frame(date = dates), file.path(ddir, "coal_dates.csv"), row.names = FALSE)
utils::write.csv(data.frame(year = years, disasters = counts),
                 file.path(ddir, "coal_annual.csv"), row.names = FALSE)
old <- file.path("vignettes", "assets", "coal-disasters.csv")
if (file.exists(old)) stopifnot(identical(utils::read.csv(old), utils::read.csv(file.path(ddir, "coal_annual.csv"))))
cat("boot", as.character(utils::packageVersion("boot")), ":", length(dates), "events;",
    sum(counts), "in", length(years), "complete years\n")
