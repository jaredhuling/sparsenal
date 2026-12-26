# NHANES spirometry study: build the prepared table and the codebook from the
# NHANES 2007-2008, 2009-2010 and 2011-2012 public-use files (cycles E, F, G).
#
#   Rscript analysis/spirometry/prepare.R [--write]
# Run from the package root under the memory guard. Needs haven. The raw .xpt
# files are read from
# ~/sparsenal-data/additive-candidates/nhanes_spirometry/raw/
# (outside the repository; see analysis/spirometry/README.md for the download
# addresses and checksums). Without --write the script checks that the
# reconstruction equals the committed files in
# vignettes/articles/data/spirometry/; with --write it writes them. The rules
# applied here (rows, columns, transformation, construct map, split) are
# listed in analysis/spirometry/README.md and were fixed before any model was fit.
source(file.path("analysis", "_common.R"))
raw_dir <- path.expand("~/sparsenal-data/additive-candidates/nhanes_spirometry/raw")
ddir <- file.path("vignettes", "articles", "data", "spirometry")
write <- "--write" %in% commandArgs(trailingOnly = TRUE)
components <- c("SPX", "DEMO", "BMX", "COTNAL", "BIOPRO", "CBC", "GHB", "TCHOL", "HDL")
cycles <- c(E = "2007-2008", F = "2009-2010", G = "2011-2012")
## SHA-256 of the 27 raw files, recorded at download (2026-11-02).
sha_file <- file.path("analysis", "spirometry", "raw-sha256.txt")
sha_tab <- utils::read.table(sha_file, col.names = c("sha", "file"), stringsAsFactors = FALSE)
for (k in seq_len(nrow(sha_tab))) {
  s <- system2("shasum", c("-a", "256", shQuote(file.path(raw_dir, sha_tab$file[k]))), stdout = TRUE)
  if (!identical(strsplit(s, " ")[[1]][1], sha_tab$sha[k])) stop("checksum mismatch: ", sha_tab$file[k])
}
stopifnot(setequal(sha_tab$file, paste0(as.vector(outer(components, names(cycles), paste, sep = "_")), ".xpt")))

rx <- function(f) as.data.frame(haven::read_xpt(file.path(raw_dir, f)))
label_of <- function(v) {   # labels are Latin-1 (for example the micro sign)
  l <- attr(v, "label"); if (is.null(l)) NA_character_ else iconv(l, "latin1", "UTF-8") }

## Columns read from each component. Laboratory files: every LBX/LBD column
## (results), except comment codes (suffix LC) and the SI duplicates below.
one <- function(s) {
  spx <- rx(paste0("SPX_", s, ".xpt"))[, c("SEQN", "SPXNFEV1", "SPXNQFV1")]
  dem <- rx(paste0("DEMO_", s, ".xpt"))[, c("SEQN", "RIAGENDR", "RIDAGEYR", "INDFMPIR")]
  bmx <- rx(paste0("BMX_", s, ".xpt"))[, c("SEQN", "BMXWT", "BMXHT", "BMXBMI", "BMXLEG", "BMXARML",
                                          "BMXARMC", "BMXWAIST")]
  cot <- rx(paste0("COTNAL_", s, ".xpt"))[, c("SEQN", "LBXCOT")]
  labs <- lapply(c("BIOPRO", "CBC", "GHB", "TCHOL", "HDL"), function(f) {
    a <- rx(paste0(f, "_", s, ".xpt"))
    a[, c("SEQN", grep("^LB[XD]", setdiff(names(a), "SEQN"), value = TRUE)), drop = FALSE]
  })
  d <- Reduce(function(a, b) merge(a, b, by = "SEQN", all.x = TRUE), c(list(spx, dem, bmx, cot), labs))
  d$cycle <- cycles[[s]]
  d
}
L <- lapply(names(cycles), one)
labels <- unlist(lapply(names(cycles), function(s) {
  unlist(lapply(components[-1], function(f) {
    a <- haven::read_xpt(file.path(raw_dir, paste0(f, "_", s, ".xpt")), n_max = 1)
    vapply(a, label_of, "")
  }))
}))
labels <- labels[!duplicated(names(labels))]
common <- Reduce(intersect, lapply(L, names))
not_common <- setdiff(unique(unlist(lapply(L, names))), common)
stopifnot(identical(not_common, "LBXSCK"))  # creatine phosphokinase, 2011-2012 only
d <- do.call(rbind, lapply(L, function(a) a[, common]))
stopifnot(!anyDuplicated(d$SEQN))            # sequence numbers are distinct across cycles
n_spx <- nrow(d)

## Rows: female participants with a baseline FEV1 of quality grade A or B.
d <- d[d$RIAGENDR == 2 & d$SPXNQFV1 %in% c("A", "B") & !is.na(d$SPXNFEV1) & d$SPXNFEV1 > 0, ]
n_female_ab <- nrow(d)

## Predictors. SI duplicates: the LBD...SI columns, each the conversion of a
## conventional-unit column of the same analyte (checked from the labels);
## LB...SI columns without a conventional counterpart (for example ALT, sodium,
## the white and red cell counts, platelets) are the only version and are kept.
lab_cols <- grep("^LB[XD]", setdiff(names(d), "LBXCOT"), value = TRUE)
lab_cols <- lab_cols[!grepl("LC$", lab_cols)]
si_dup <- grep("^LBD.*SI$", lab_cols, value = TRUE)
analyte <- function(x) tolower(trimws(sub("\\s*\\([^)]*\\)\\s*$", "", sub(",\\s*refigerated", "", x))))
counterpart <- vapply(si_dup, function(v) {
  conv <- setdiff(lab_cols[analyte(labels[lab_cols]) == analyte(labels[[v]])], si_dup)
  if (length(conv) == 1L) conv else NA_character_
}, "")
manual <- c(LBDSTBSI = "LBXSTB", LBDTCSI = "LBXTC")  # labels "Bilirubin, total" / "Total Cholesterol( mmol/L)"
counterpart[names(manual)] <- manual
stopifnot(!anyNA(counterpart), all(counterpart %in% lab_cols), !any(counterpart %in% si_dup))
labs_keep <- setdiff(lab_cols, si_dup)
d$log10_cotinine <- log10(d$LBXCOT)
stopifnot(all(d$LBXCOT[!is.na(d$LBXCOT)] > 0))
pred <- c("RIDAGEYR", "BMXHT", "BMXLEG", "BMXARML", "BMXWT", "BMXBMI", "BMXWAIST", "BMXARMC",
          "INDFMPIR", "log10_cotinine", labs_keep)
stopifnot(!anyDuplicated(pred))

## Complete cases on the response and every candidate predictor.
d <- d[stats::complete.cases(d[c("SPXNFEV1", pred)]), ]
n_complete <- nrow(d)

## Screening rule (data only, no response): drop a predictor with fewer than 10
## distinct values or with one value in more than 90 percent of rows.
few <- vapply(pred, function(v) { x <- d[[v]]; length(unique(x)) < 10L || max(table(x)) / length(x) > 0.9 }, NA)
dropped_screen <- pred[few]
pred <- pred[!few]

## Construct map (fixed from the NHANES labels before fitting).
constructs <- list(
  "age" = "RIDAGEYR",
  "stature and limb length" = c("BMXHT", "BMXLEG", "BMXARML"),
  "body mass and adiposity" = c("BMXWT", "BMXBMI", "BMXWAIST", "BMXARMC"),
  "family income" = "INDFMPIR",
  "tobacco smoke exposure" = "log10_cotinine",
  "white blood cells" = c("LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT", "LBXBAPCT",
                          "LBDLYMNO", "LBDMONO", "LBDNENO", "LBDEONO", "LBDBANO"),
  "red blood cells and hemoglobin" = c("LBXRBCSI", "LBXHGB", "LBXHCT", "LBXMCVSI", "LBXMCHSI", "LBXMC",
                                       "LBXRDW"),
  "platelets" = c("LBXPLTSI", "LBXMPSI"),
  "serum proteins" = c("LBXSAL", "LBXSTP", "LBXSGB"),
  "liver enzymes and bilirubin" = c("LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI", "LBXSLDSI", "LBXSTB"),
  "kidney function and electrolytes" = c("LBXSBU", "LBXSCR", "LBXSUA", "LBXSNASI", "LBXSKSI", "LBXSCLSI",
                                         "LBXSC3SI", "LBXSOSSI", "LBXSCA", "LBXSPH"),
  "iron" = "LBXSIR",
  "glucose and lipids" = c("LBXSGL", "LBXGH", "LBXSTR", "LBXSCH", "LBXTC", "LBDHDD"))
cm <- unlist(constructs, use.names = FALSE)
cm <- cm[cm %in% pred]
stopifnot(!anyDuplicated(cm), setequal(cm, pred), setequal(unlist(constructs), c(pred, dropped_screen)))

out <- data.frame(SEQN = d$SEQN, cycle = d$cycle, fev1_ml = d$SPXNFEV1, log_fev1 = log(d$SPXNFEV1),
                  stringsAsFactors = FALSE)
for (v in pred) out[[v]] <- d[[v]]
out$log10_cotinine <- round(out$log10_cotinine, 6)

## Split, fixed before fitting: 20 percent of rows form the test set; the rest
## is divided in half into selection rows (K = 5 cross-validation folds) and
## inference rows. Seeds come from make_seed().
n <- nrow(out)
set.seed(make_seed("spirometry", "test"))
test <- sort(sample.int(n, round(0.2 * n)))
rest <- setdiff(seq_len(n), test)
set.seed(make_seed("spirometry", "split"))
sel <- sort(sample(rest, floor(length(rest) / 2)))
out$role <- "inference"
out$role[test] <- "test"
out$role[sel] <- "selection"
set.seed(make_seed("spirometry", "folds"))
out$fold <- NA_integer_
out$fold[sel] <- sample(rep(seq_len(5L), length.out = length(sel)))

desc <- c(RIDAGEYR = "Age at screening (years)", INDFMPIR = "Ratio of family income to poverty (top-coded at 5)",
          log10_cotinine = "log10 of serum cotinine (ng/mL)", labels[setdiff(pred, c("RIDAGEYR", "INDFMPIR", "log10_cotinine"))])
codebook <- data.frame(variable = cm, construct = rep(names(constructs), lengths(constructs))[match(cm, unlist(constructs))],
                       transform = ifelse(cm == "log10_cotinine", "log10(x)", "none"),
                       description = unname(desc[cm]), stringsAsFactors = FALSE)
excluded <- data.frame(
  variable = c(si_dup, dropped_screen, not_common),
  reason = c(paste0("SI-unit duplicate of ", counterpart[si_dup]),
             rep("fewer than 10 distinct values or one value in more than 90 percent of rows", length(dropped_screen)),
             "not measured in every cycle (2011-2012 only)"),
  description = unname(c(labels[si_dup], labels[dropped_screen], labels[not_common])), stringsAsFactors = FALSE)

files <- list("spirometry.csv" = out, "spirometry-codebook.csv" = codebook, "spirometry-excluded.csv" = excluded)
if (write) {
  dir.create(ddir, recursive = TRUE, showWarnings = FALSE)
  for (f in names(files)) utils::write.csv(files[[f]], file.path(ddir, f), row.names = FALSE)
  cat("wrote", file.path(ddir, names(files)), "\n")
} else {
  for (f in names(files)) {
    tmp <- tempfile(fileext = ".csv")
    utils::write.csv(files[[f]], tmp, row.names = FALSE)
    stopifnot(identical(readLines(tmp), readLines(file.path(ddir, f))))
  }
  cat("prepared files match the committed copies\n")
}
cat(sprintf("spirometry records %d; female grade A/B %d; complete cases %d; predictors %d (screened out: %s)\n",
            n_spx, n_female_ab, n_complete, length(pred), paste(dropped_screen, collapse = ", ")))
cat(sprintf("age range %g to %g; test %d, selection %d, inference %d\n", min(out$RIDAGEYR), max(out$RIDAGEYR),
            sum(out$role == "test"), sum(out$role == "selection"), sum(out$role == "inference")))
cat("rows by cycle:", paste(names(table(out$cycle)), table(out$cycle), collapse = "; "), "\n")
print(excluded)
