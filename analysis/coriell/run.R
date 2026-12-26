# Coriell array CGH study (Snijders et al. 2001): fits, comparator, scores.
#
#   Rscript analysis/coriell/run.R [--quick]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal, DNAcopy and Matrix. --quick runs two
# strains only and writes its results to analysis/coriell/output/ (not read by
# the article).
# Prerequisite: analysis/coriell/provenance.R, which writes
# vignettes/articles/data/coriell/coriell_truth_snijders.csv.
# Peak memory is far below 1 GB (p is about 2,000 per strain; D is sparse).
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "coriell", "score.R"))
suppressPackageStartupMessages({
  library(sparsenal)
  library(DNAcopy)
})
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
ddir <- file.path("vignettes", "articles", "data", "coriell")
dat <- utils::read.csv(file.path(ddir, "coriell_snijders.csv"), stringsAsFactors = FALSE)
tru <- utils::read.csv(file.path(ddir, "coriell_truth_snijders.csv"), stringsAsFactors = FALSE)
stopifnot(identical(dat$clone, tru$clone), identical(dat$line, tru$line))
dat$state <- tru$state_snijders
dat <- dat[dat$chromosome <= 22, ]                     # autosomes only
lines <- sort(unique(dat$line))
if (quick) lines <- c("GM13330", "GM05296")

penalties <- c(genlasso = "genlasso", genmcp = "genmcp", twin = "gentwin.b")
elapsed <- function(expr) { t0 <- proc.time()[["elapsed"]]; force(expr); proc.time()[["elapsed"]] - t0 }
median_time <- function(f, reps = 5L) stats::median(vapply(seq_len(reps), function(r) elapsed(f()), 0))
beta_at <- function(fit, j) as.numeric(as.matrix(fit$beta)[, j])

per_line <- list()
for (ln in lines) {
  d <- dat[dat$line == ln, ]
  d <- d[order(d$chromosome, d$order), ]
  # DNAcopy's outlier step at default settings; every method gets its output.
  cna <- CNA(d$log2ratio, d$chromosome, d$order, data.type = "logratio", sampleid = ln)
  sm <- smooth.CNA(cna)
  y <- sm[[ln]]
  D <- chain_D(d$chromosome)
  mu <- truth_level(y, d$state)
  rec <- list(line = ln, chromosome = d$chromosome, order = d$order, position_kb = d$position_kb,
              y_raw = d$log2ratio, y = y, state = d$state, mu = mu,
              n_smoothed = sum(y != d$log2ratio), methods = list())

  for (m in names(penalties)) {
    pen <- penalties[[m]]
    seed <- make_seed("coriell", ln, m)
    set.seed(seed)
    t_cv <- elapsed(cv <- suppressWarnings(cv.sparsenal(NULL, y, penalty = pen, D = D, method = "thin")))
    fit <- cv$sparsenal.fit
    dg <- sparsenal_diagnostics(fit)
    sigma <- cv$workflow_spec$sigma
    j_thin <- cv$index[["min"]]
    mse_path <- vapply(seq_along(fit$lambda), function(j) mean((beta_at(fit, j) - mu)^2), 0)
    j_or <- which.min(mse_path)
    tau <- if (is.null(cv$tau.min)) NA_real_ else cv$tau.min
    # One path fit at the selected shape (no tuning), timed as the median of
    # several runs (TWIN: one run, it is slow).
    path_args <- list(NULL, y, penalty = pen, D = D)
    if (!is.na(tau)) path_args$tau <- tau
    if (!is.na(tau)) path_args$nlambda <- 30L
    t_path <- median_time(function() suppressWarnings(do.call(sparsenal, path_args)),
                          reps = if (m == "twin") 1L else 5L)
    sel <- list(thin = j_thin, oracle = j_or)
    # SURE for the fused lasso, on the same lambda path.
    if (m == "genlasso") {
      set.seed(seed)
      t_sure <- elapsed(cvs <- cv.sparsenal(NULL, y, penalty = pen, D = D, method = "sure",
                                            lambda = fit$lambda))
      sel$sure <- cvs$index[["min"]]
    }
    # Nonconvex check: the path solution at the thinning choice against a cold
    # start at the same lambda, by objective and by the package's own residual.
    cold <- NULL
    if (m != "genlasso") {
      cargs <- list(NULL, y, penalty = pen, D = D, lambda = fit$lambda[j_thin])
      if (!is.na(tau)) cargs$tau <- tau
      cf <- suppressWarnings(do.call(sparsenal, cargs))
      cdg <- sparsenal_diagnostics(cf)
      cold <- data.frame(path_objective = dg$objective[j_thin], cold_objective = cdg$objective[1],
                         path_residual = dg$residual[j_thin], cold_residual = cdg$residual[1],
                         cold_certified = cdg$certified[1],
                         max_abs_beta_diff = max(abs(beta_at(cf, 1) - beta_at(fit, j_thin))))
    }
    scores <- do.call(rbind, lapply(names(sel), function(s) {
      b <- beta_at(fit, sel[[s]])
      cbind(data.frame(line = ln, method = m, selector = s, lambda = fit$lambda[sel[[s]]],
                       rung = sel[[s]], nrung = length(fit$lambda), tau = tau,
                       mse = mse_path[sel[[s]]], mse_oracle = mse_path[j_or]),
            score_fit(b, d$chromosome, d$state, mu, sigma))
    }))
    rec$methods[[m]] <- list(
      beta = lapply(sel, function(j) beta_at(fit, j)), scores = scores, sigma = sigma,
      tau = tau, tau_grid = cv$tau.grid, cold = cold,
      certification = data.frame(line = ln, method = m, rungs = nrow(dg),
                                 certified = sum(dg$certified), residual_type = dg$residual_type[1],
                                 tolerance = dg$tolerance[1], residual_thin = dg$residual[j_thin],
                                 max_residual = max(dg$residual), objective_thin = dg$objective[j_thin]),
      timing = data.frame(line = ln, method = m, cv_seconds = t_cv, path_seconds = t_path,
                          sure_seconds = if (m == "genlasso") t_sure else NA_real_,
                          nlambda = length(fit$lambda)))
    cat(sprintf("%s %-8s cv %.1fs path %.2fs rung %d/%d (oracle %d) cert %d/%d\n", ln, m, t_cv, t_path,
                j_thin, length(fit$lambda), j_or, sum(dg$certified), nrow(dg)))
  }

  # DNAcopy at default settings on the same smoothed input.
  set.seed(make_seed("coriell", ln, "DNAcopy"))
  t_dna <- median_time(function() segment(sm, verbose = 0))
  set.seed(make_seed("coriell", ln, "DNAcopy"))
  seg <- segment(sm, verbose = 0)
  b_dna <- rep(seg$output$seg.mean, seg$output$num.mark)
  stopifnot(length(b_dna) == length(y))
  sigma0 <- rec$methods$genlasso$sigma
  rec$methods$dnacopy <- list(
    beta = list(default = b_dna), sigma = sigma0,
    scores = cbind(data.frame(line = ln, method = "dnacopy", selector = "default", lambda = NA_real_,
                              rung = NA_integer_, nrung = NA_integer_, tau = NA_real_,
                              mse = mean((b_dna - mu)^2), mse_oracle = NA_real_),
                   score_fit(b_dna, d$chromosome, d$state, mu, sigma0)),
    timing = data.frame(line = ln, method = "dnacopy", cv_seconds = NA_real_, path_seconds = t_dna,
                        sure_seconds = NA_real_, nlambda = NA_integer_))
  # Diagnostic that USES THE TRUTH (not available in practice): fused lasso
  # thinning with sigma set to the standard deviation of the residuals from
  # the truth level, to check whether the underestimate of sigma explains the
  # undersmoothing at the default thinning choice.
  sigma_truth <- stats::sd(y - mu)
  set.seed(make_seed("coriell", ln, "genlasso-sigma-truth"))
  cvd <- suppressWarnings(cv.sparsenal(NULL, y, penalty = "genlasso", D = D, method = "thin",
                                       sigma = sigma_truth))
  fd <- cvd$sparsenal.fit
  mse_d <- vapply(seq_along(fd$lambda), function(j) mean((beta_at(fd, j) - mu)^2), 0)
  jd <- cvd$index[["min"]]
  rec$sigma_diagnostic <- cbind(
    data.frame(line = ln, sigma_hat = rec$methods$genlasso$sigma, sigma_truth = sigma_truth,
               mse = mse_d[jd], mse_oracle = min(mse_d),
               certified = sum(sparsenal_diagnostics(fd)$certified), rungs = length(fd$lambda)),
    score_fit(beta_at(fd, jd), d$chromosome, d$state, mu, rec$methods$genlasso$sigma))
  rec$regions <- region_table(d$chromosome, d$state, mu,
                              lapply(rec$methods, function(z) z$beta[[1]]))
  cat(sprintf("%s DNAcopy %.3fs, %d segments\n", ln, t_dna, nrow(seg$output)))
  per_line[[ln]] <- rec
}

pick <- function(field) do.call(rbind, unname(unlist(lapply(per_line, function(r)
  lapply(r$methods, function(z) z[[field]])), recursive = FALSE)))
scores <- pick("scores")
timing <- pick("timing")
certification <- pick("certification")
sigma_diagnostic <- do.call(rbind, lapply(per_line, `[[`, "sigma_diagnostic"))
cold <- do.call(rbind, unlist(lapply(per_line, function(r) lapply(names(r$methods), function(m) {
  z <- r$methods[[m]]$cold
  if (is.null(z)) NULL else cbind(data.frame(line = r$line, method = m), z)
})), recursive = FALSE))
cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_)
meta <- list(lines = lines, n_clones = vapply(per_line, function(r) length(r$y), 0L),
             cpu = cpu, R = R.version.string,
             versions = c(sparsenal = as.character(utils::packageVersion("sparsenal")),
                          DNAcopy = as.character(utils::packageVersion("DNAcopy")),
                          Matrix = as.character(utils::packageVersion("Matrix"))),
             tolerance_edges = TOL_EDGES, step_threshold = STEP_EPS, quick = quick)
seeds <- lapply(lines, function(ln) c(sapply(names(penalties), function(m) make_seed("coriell", ln, m)),
                                       DNAcopy = make_seed("coriell", ln, "DNAcopy")))
names(seeds) <- lines
summary <- list(scores = scores, timing = timing, certification = certification, cold = cold,
                sigma_diagnostic = sigma_diagnostic, meta = meta)
if (quick) {
  odir <- file.path("analysis", "coriell", "output")
  dir.create(odir, showWarnings = FALSE, recursive = TRUE)
  saveRDS(summary, file.path(odir, "quick_summary.rds"))
  saveRDS(per_line, file.path(odir, "quick_fits.rds"))
} else {
  write_results(summary, "coriell", "summary", seed_info = seeds)
  write_results(per_line, "coriell", "fits", seed_info = seeds)
}
cat("done\n")
