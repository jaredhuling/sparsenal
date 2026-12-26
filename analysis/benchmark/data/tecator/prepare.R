# Build the Tecator interpolation data used by the lasso census of the
# benchmark (analysis/benchmark/census/designs.R) from the StatLib source file
# (kept, with its permission note, next to the CSV).
#   Rscript analysis/benchmark/data/tecator/prepare.R
# Run from the package root. Writes analysis/benchmark/data/tecator/tecator.csv.
ddir <- file.path("analysis", "benchmark", "data", "tecator")
lines <- readLines(file.path(ddir, "tecator.txt"), warn = FALSE)
marker <- tail(grep("^real_in=122$", lines), 1L)        # the header before the data lines
stopifnot(length(marker) == 1L)
vals <- unlist(strsplit(trimws(paste(lines[(marker + 5L):length(lines)], collapse = " ")),
                        "[[:space:]]+"), use.names = FALSE)
vals <- as.numeric(vals[nzchar(vals)])
stopifnot(length(vals) == 240L * 125L, !anyNA(vals))
raw <- matrix(vals, nrow = 240L, byrow = TRUE)
# Each sample: 100 absorbances, 22 principal components, then moisture, fat, protein.
# Order of the samples: C (129), M (43), T (43), E1 (8), E2 (17); C, M and T are kept
# (the census fits C and M).
set <- rep(c("C", "M", "T", "E1", "E2"), c(129L, 43L, 43L, 8L, 17L))
keep <- set %in% c("C", "M", "T")
out <- data.frame(sample = which(keep), set = set[keep], raw[keep, 1:100],
                  fat_percent = raw[keep, 124L])
names(out)[3:102] <- sprintf("absorbance_%03d", 1:100)
stopifnot(nrow(out) == 215L, all(out$fat_percent >= 0 & out$fat_percent <= 100))
# Same values as the earlier vignette's prepared file, when that file is present.
old <- file.path("vignettes", "assets", "spectroscopy-tecator.csv")
if (file.exists(old)) {
  o <- utils::read.csv(old)
  stopifnot(identical(dim(o), c(215L, 102L)),
            isTRUE(all.equal(as.matrix(o[, -1]), as.matrix(out[, -(1:2)]), check.attributes = FALSE)))
}
utils::write.csv(out, file.path(ddir, "tecator.csv"), row.names = FALSE)
cat("wrote", nrow(out), "samples\n")
