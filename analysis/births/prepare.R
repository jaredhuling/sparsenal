# Daily numbers of births in the United States, 1994 to 2014, in one file.
#   Rscript analysis/births/prepare.R <folder with the two source files>
# Source files (see README.md): US_births_1994-2003_CDC_NCHS.csv and US_births_2000-2014_SSA.csv.
source(file.path("analysis", "_common.R"))
from <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(!is.na(from))
read_source <- function(file) {
  d <- utils::read.csv(file.path(from, file))
  d$date <- as.Date(sprintf("%d-%02d-%02d", d$year, d$month, d$date_of_month))
  stopifnot(as.integer(format(d$date, "%u")) == d$day_of_week)
  d
}
cdc <- read_source("US_births_1994-2003_CDC_NCHS.csv")
ssa <- read_source("US_births_2000-2014_SSA.csv")
d <- rbind(cdc[cdc$year < 2000, c("date", "births")], ssa[, c("date", "births")])
stopifnot(as.numeric(d$date) == as.numeric(as.Date("1994-01-01")) + seq_len(nrow(d)) - 1, max(d$date) == as.Date("2014-12-31"), d$births > 0)
out <- file.path("vignettes", "articles", "data", "births")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
utils::write.csv(d, file.path(out, "births.csv"), row.names = FALSE, quote = FALSE)
