# Provenance check for the Coriell data used by the coriell article.
#
# Compares the article data (vignettes/articles/data/coriell/coriell_snijders.csv) with two independent sources:
#   1. the original per-clone data of Snijders et al. (2001), Web Tables E to H
#      (Nature Genetics supplementary files MOESM9 to MOESM12), and
#   2. Web Table I of the same paper (transcribed in
#      vignettes/articles/data/coriell/snijders2001_webtableI.csv), which gives
#      each strain's karyotype and the first and last array clones inside each
#      aberration.
# It also compares the CSV with the GLAD package's `snijders` data, from which
# the CSV was built.
#
#   Rscript analysis/coriell/provenance.R <folder with the MOESM*.xls files>
# Writes results via write_results("coriell", "provenance") and the clone-level
# truth to vignettes/articles/data/coriell/coriell_truth_snijders.csv.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages(library(sparsenal))
args <- commandArgs(trailingOnly = TRUE)
supp <- if (length(args)) args[1] else path.expand("~/sparsenal-data/coriell/snijders2001_supplement")
ddir <- file.path("vignettes", "articles", "data", "coriell")
dat <- utils::read.csv(file.path(ddir, "coriell_snijders.csv"), stringsAsFactors = FALSE)
tabI <- utils::read.csv(file.path(ddir, "snijders2001_webtableI.csv"), stringsAsFactors = FALSE)
norm_clone <- function(x) toupper(gsub("\\s+", "", x))

# 1. Log ratios against the original supplementary data.
orig <- list()
for (i in 9:12) {
  f <- file.path(supp, sprintf("41588_2001_BFng754_MOESM%d_ESM.xls", i))
  for (sh in readxl::excel_sheets(f)) {
    if (grepl("Plots", sh)) next
    ln <- sub(" .*", "", sh)
    x <- suppressMessages(readxl::read_excel(f, sheet = sh))
    x <- as.data.frame(x)[, c("Clone", "Chromosome", "Genome Order", "Position Genome, kb", "Log2Ratio")]
    names(x) <- c("clone", "chromosome", "genome_order", "position_kb", "log2ratio_orig")
    x$line <- ln
    orig[[ln]] <- x
  }
}
orig <- do.call(rbind, orig)
orig$log2ratio_orig <- suppressWarnings(as.numeric(orig$log2ratio_orig))
orig$genome_order <- suppressWarnings(as.integer(orig$genome_order))
orig$chromosome <- suppressWarnings(as.integer(orig$chromosome))
# GLAD's PosOrder is not the supplement's genome order, and some clone names
# occur more than once on the array. Rows with a finite ratio are therefore
# matched on line, clone name and the occurrence number of that name within
# the line (in genome order).
orig <- orig[is.finite(orig$log2ratio_orig) & is.finite(orig$chromosome), ]
orig <- orig[order(orig$line, orig$genome_order), ]
occ <- function(line, clone) stats::ave(seq_along(clone), line, clone, FUN = seq_along)
dd <- dat[order(dat$line, dat$chromosome, dat$order), ]
stopifnot(identical(rownames(dd), rownames(dat)))
key_d <- paste(dat$line, norm_clone(dat$clone), occ(dat$line, norm_clone(dat$clone)))
key_o <- paste(orig$line, norm_clone(orig$clone), occ(orig$line, norm_clone(orig$clone)))
m <- match(key_d, key_o)
# GLAD renamed the DMPC-HFF#1 clones (for example DMPC-HFF#1-71e5 becomes
# DMPC-HF1036); match those on line, chromosome and position instead.
um <- which(is.na(m))
pk_d <- paste(dat$line, dat$chromosome, round(dat$position_kb))
pk_o <- paste(orig$line, orig$chromosome, round(as.numeric(orig$position_kb)))
pk_d <- paste(pk_d, stats::ave(seq_along(pk_d), pk_d, FUN = seq_along))
pk_o <- paste(pk_o, stats::ave(seq_along(pk_o), pk_o, FUN = seq_along))
m[um] <- match(pk_d[um], pk_o)
ratio_check <- data.frame(
  lines_in_supplement = length(unique(orig$line)),
  csv_rows = nrow(dat), matched = sum(!is.na(m)), duplicate_keys_in_supplement = sum(duplicated(key_o)), unmatched = sum(is.na(m)), renamed_dmpc = length(um),
  max_abs_diff = max(abs(dat$log2ratio - orig$log2ratio_orig[m]), na.rm = TRUE),
  rows_differ_gt_1e6 = sum(abs(dat$log2ratio - orig$log2ratio_orig[m]) > 1e-6, na.rm = TRUE),
  supplement_finite_rows = nrow(orig))
print(ratio_check)

# 2. Clone-level truth from Web Table I. An aberration covers the clones from
# its first included clone to its last included clone in genome order on its
# chromosome (the clone order of the data, which follows Snijders' genome order).
truth <- integer(nrow(dat))
span_check <- list()
for (r in seq_len(nrow(tabI))) {
  a <- tabI[r, ]
  if (a$detected != "yes") {
    span_check[[r]] <- data.frame(line = a$line, region = a$region, aberration = a$aberration,
                                  clones = 0L, first_found = NA, last_found = NA)
    next
  }
  rows <- which(dat$line == a$line & dat$chromosome == a$chromosome)
  cl <- norm_clone(dat$clone[rows])
  i1 <- match(norm_clone(a$prox_incl_clone), cl)
  i2 <- match(norm_clone(a$dist_incl_clone), cl)
  # An included clone with no finite ratio in the CSV: fall back to the
  # flanking clone (exclusive) or the chromosome end.
  if (is.na(i1)) i1 <- if (nzchar(a$prox_flank_clone)) match(norm_clone(a$prox_flank_clone), cl) + 1L else 1L
  if (is.na(i2)) i2 <- if (nzchar(a$dist_flank_clone)) match(norm_clone(a$dist_flank_clone), cl) - 1L else length(rows)
  sgn <- if (a$aberration == "gain") 1L else -1L
  truth[rows[i1:i2]] <- sgn
  span_check[[r]] <- data.frame(line = a$line, region = a$region, aberration = a$aberration,
                                clones = length(i1:i2),
                                first_found = norm_clone(a$prox_incl_clone) %in% cl,
                                last_found = norm_clone(a$dist_incl_clone) %in% cl)
}
span_check <- do.call(rbind, span_check)
print(span_check)

agree <- do.call(rbind, lapply(unique(dat$line), function(ln) {
  k <- dat$line == ln
  data.frame(line = ln, clones = sum(k), differ = sum(truth[k] != dat$state[k]),
             differ_chrom = paste(unique(dat$chromosome[k][truth[k] != dat$state[k]]), collapse = " "))
}))
print(agree)

# 3. The CSV against GLAD's snijders data (the CSV's stated source).
glad_check <- NULL
if (nzchar(system.file(package = "GLAD"))) {
  env <- new.env()
  utils::data("snijders", package = "GLAD", envir = env)
  g <- do.call(rbind, lapply(ls(env), function(nm) {
    d <- get(nm, envir = env)
    data.frame(line = toupper(nm), chromosome = d$Chromosome, order = d$PosOrder,
               log2ratio = d$LogRatio, statut = as.character(d$Statut))
  }))
  mg <- match(paste(dat$line, dat$chromosome, dat$order), paste(g$line, g$chromosome, g$order))
  map <- c(Monosomy = -1L, Normal = 0L, Trisomy = 1L)
  glad_check <- data.frame(objects = length(ls(env)), matched = sum(!is.na(mg)),
                           max_abs_diff = max(abs(dat$log2ratio - g$log2ratio[mg]), na.rm = TRUE),
                           state_differs = sum(unname(map[g$statut[mg]]) != dat$state, na.rm = TRUE),
                           glad_version = as.character(utils::packageVersion("GLAD")))
  print(glad_check)
}

out <- dat[, c("line", "clone", "chromosome", "order", "position_kb")]
out$state_snijders <- truth
out$state_glad <- dat$state
utils::write.csv(out, file.path(ddir, "coriell_truth_snijders.csv"), row.names = FALSE)
write_results(list(ratio_check = ratio_check, span_check = span_check, agree = agree,
                   glad_check = glad_check), "coriell", "provenance")
cat("wrote provenance results and coriell_truth_snijders.csv\n")
