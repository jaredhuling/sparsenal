# Benchmark census: design panel and data generators (functions and tables only).
#
# Every design is generated from make_seed("t22census", <design id>, <family>)
# (analysis/_common.R), never a fixed seed. Shapes:
#   easy   n = 500,   p = 100,  independent columns
#   corr   n = 500,   p = 200,  AR(1) columns with rho = 0.9
#   wide   n = 200,   p = 5000, one-factor columns, correlation 0.5
#   tall   n = 20000, p = 200,  one-factor columns, correlation 0.5
#   large  n = 5000,  p = 2000, one-factor columns, correlation 0.5
#   sepa   n = 500,   p = 100,  AR(1) 0.5, y = 1{x1 + 0.1 e > 0} (binomial only)
#   sparse n = 2000,  p = 5000, 0/1 entries with density 0.01 (sparse x route)
# Coefficient designs are exactly standardized (centered, mean square one) so
# that every package's standardization is the identity on the full data; the
# group designs are orthonormal within groups of 5 (grpreg's transformation is
# then a rotation). Real-data designs: Tecator (meat spectra), Coriell
# (CGH denoising), county (graph denoising), coal (Poisson denoising).

SHAPES <- list(
  easy   = list(n = 500,   p = 100,  corr = "iid",     k = 10),
  corr   = list(n = 500,   p = 200,  corr = "ar9",     k = 10),
  wide   = list(n = 200,   p = 5000, corr = "factor5", k = 10),
  tall   = list(n = 20000, p = 200,  corr = "factor5", k = 10),
  large  = list(n = 5000,  p = 2000, corr = "factor5", k = 20),
  sepa   = list(n = 500,   p = 100,  corr = "ar5",     k = 1),
  sparse = list(n = 2000,  p = 5000, corr = "sparse",  k = 20)
)
# --quick shrinks every shape (smoke runs only).
QUICK_SHAPES <- list(
  easy = c(200, 40), corr = c(200, 60), wide = c(80, 400), tall = c(2000, 40),
  large = c(600, 200), sepa = c(200, 40), sparse = c(300, 600))

FAMILIES <- list(
  gaussian = function() stats::gaussian(),
  binomial = function() stats::binomial(),
  poisson = function() stats::poisson(),
  Gamma_log = function() stats::Gamma(link = "log"),
  binomial_probit = function() stats::binomial(link = "probit"),
  binomial_log = function() stats::binomial(link = "log"),
  poisson_identity = function() stats::poisson(link = "identity"))

.gen_x <- function(n, p, corr) {
  if (corr == "sparse") {
    x <- Matrix::rsparsematrix(n, p, density = 0.01, rand.x = function(k) rep(1, k))
    return(methods::as(x, "CsparseMatrix"))
  }
  z <- matrix(stats::rnorm(n * p), n, p)
  if (corr %in% c("ar9", "ar5")) {
    r <- if (corr == "ar9") 0.9 else 0.5
    for (j in 2:p) z[, j] <- r * z[, j - 1] + sqrt(1 - r^2) * z[, j]
  } else if (corr == "factor5") {
    z <- sqrt(0.5) * z + sqrt(0.5) * stats::rnorm(n)
  }
  z
}

.exact_std <- function(x) {
  x <- sweep(x, 2, colMeans(x), "-")
  sweep(x, 2, sqrt(colMeans(x^2)), "/")
}

.ortho_groups <- function(x, group) {
  n <- nrow(x)
  x <- sweep(x, 2, colMeans(x), "-")
  for (g in unique(group)) {
    j <- which(group == g)
    x[, j] <- qr.Q(qr(x[, j, drop = FALSE])) * sqrt(n)
  }
  x
}

# Response from a linear predictor for one family key. Gaussian at
# signal-to-noise ratio 3; binomial with the predictor rescaled to sd 2;
# Poisson and Gamma (log) with sd 0.5 around log 5 and log 2; probit with sd 1;
# the bounded links keep the mean inside the domain with margin.
.gen_y <- function(eta, family, x = NULL) {
  n <- length(eta)
  s <- stats::sd(eta); if (!is.finite(s) || s == 0) s <- 1
  switch(family,
    gaussian = eta + stats::rnorm(n, sd = sqrt(stats::var(eta) / 3)),
    binomial = stats::rbinom(n, 1, stats::plogis(2 * eta / s)),
    binomial_probit = stats::rbinom(n, 1, stats::pnorm(eta / s)),
    binomial_log = stats::rbinom(n, 1, exp(-0.3 - 0.4 * abs(eta / s))),
    poisson = stats::rpois(n, exp(log(5) + 0.5 * eta / s)),
    poisson_identity = stats::rpois(n, 5 + 1.5 * pmax(eta / s, -3)),
    Gamma_log = { mu <- exp(log(2) + 0.5 * eta / s); stats::rgamma(n, shape = 2, rate = 2 / mu) },
    stop("unknown family ", family))
}

# Coefficient-penalty design (lasso, MCP, SSL, TWIN; with groups for the group
# penalties). Returns x, y, beta, groups (NULL or a length-p label vector).
make_coef_design <- function(shape, family, grouped = FALSE, quick = FALSE, seed) {
  set.seed(seed)
  sh <- SHAPES[[shape]]
  n <- sh$n; p <- sh$p
  if (quick) { n <- QUICK_SHAPES[[shape]][1]; p <- QUICK_SHAPES[[shape]][2] }
  x <- .gen_x(n, p, sh$corr)
  group <- if (grouped) rep(seq_len(ceiling(p / 5)), each = 5)[seq_len(p)] else NULL
  if (!inherits(x, "sparseMatrix")) x <- if (grouped) .ortho_groups(x, group) else .exact_std(x)
  beta <- numeric(p)
  k <- min(sh$k, p)
  if (shape == "sepa") {
    y <- as.numeric(x[, 1] + 0.1 * stats::rnorm(n) > 0)
    return(list(x = x, y = y, beta = c(1, rep(0, p - 1)), group = group, shape = shape))
  }
  idx <- if (grouped) which(group %in% sample(unique(group), max(1, k %/% 5))) else sample.int(p, k)
  beta[idx] <- sample(c(-1, 1), length(idx), replace = TRUE) * stats::runif(length(idx), 0.5, 1)
  eta <- as.numeric(x %*% beta)
  list(x = x, y = .gen_y(eta, family), beta = beta, group = group, shape = shape)
}

# Generalized-lasso / group-fusion designs. kind:
#   fusedreg   regression, ordered coefficients constant between change points, D = first differences
#   trendreg   regression, piecewise linear coefficients, D = second differences (k = 2)
#   sparsefused fusedreg with gamma = 0.5 (lasso term) and zero stretches
#   chain      denoising (x = NULL), piecewise constant mean, first differences
#   trend      denoising, piecewise linear mean, D = trendfilter_matrix(p, 2)
#   grid       denoising on a square grid graph (4-neighbour edges)
#   poischain  Poisson denoising counts on a chain
#   gf_vec     group fused denoising of a 3-dimensional signal on a chain (blocks of 3 rows per edge)
#   gf_overlap regression with overlapping windows through overlap_group_matrix() 
make_struct_design <- function(kind, family = "gaussian", size = c("small", "medium", "large"),
                               quick = FALSE, seed) {
  size <- match.arg(size)
  set.seed(seed)
  if (kind %in% c("fusedreg", "trendreg", "sparsefused")) {
    np <- switch(size, small = c(500, 200), medium = c(5000, 500), large = c(200, 2000))
    if (quick) np <- c(150, 60)
    n <- np[1]; p <- np[2]
    x <- .gen_x(n, p, "factor5")
    cps <- sort(sample(seq(5L, p - 5L), 8))
    beta <- if (kind == "trendreg") {
      sl <- stats::rnorm(9, sd = 0.05); cumsum(rep(sl, diff(c(0L, cps, p))))
    } else rep(stats::rnorm(9, sd = 0.5), diff(c(0L, cps, p)))
    if (kind == "sparsefused") beta[abs(beta) < 0.3] <- 0
    D <- if (kind == "trendreg") trendfilter_matrix(p, 2L) else fusion_matrix_1d(p)
    eta <- as.numeric(x %*% beta)
    return(list(x = x, y = .gen_y(eta, family), beta = beta, D = D,
                gamma = if (kind == "sparsefused") 0.5 else 0, kind = kind))
  }
  if (kind %in% c("chain", "trend", "poischain")) {
    p <- switch(size, small = 1000, medium = 10000, large = 100000)
    if (quick) p <- 300
    cps <- sort(sample(seq(20L, p - 20L), 20))
    mu <- if (kind == "trend") {
      sl <- stats::rnorm(21, sd = 0.02); cumsum(rep(sl, diff(c(0L, cps, p))))
    } else rep(stats::rnorm(21, sd = 2), diff(c(0L, cps, p)))
    y <- if (kind == "poischain") stats::rpois(p, exp(1 + 0.4 * mu)) else mu + stats::rnorm(p)
    D <- if (kind == "trend") trendfilter_matrix(p, 2L) else fusion_matrix_1d(p)
    return(list(x = NULL, y = y, truth = mu, D = D, gamma = 0, kind = kind,
                family = if (kind == "poischain") "poisson" else "gaussian"))
  }
  if (kind == "grid") {
    side <- switch(size, small = 30, medium = 100, large = 300)
    if (quick) side <- 15
    p <- side^2
    id <- matrix(seq_len(p), side, side)
    edges <- rbind(cbind(as.vector(id[-side, ]), as.vector(id[-1, ])),
                   cbind(as.vector(id[, -side]), as.vector(id[, -1])))
    mu <- as.vector(outer(seq_len(side), seq_len(side), function(i, j) 2 * ((i > side / 2) + (j > side / 3))))
    return(list(x = NULL, y = mu + stats::rnorm(p), truth = mu, D = graph_diff_matrix(edges, p),
                edges = edges, gamma = 0, kind = kind, family = "gaussian"))
  }
  if (kind == "gf_vec") {
    Tn <- switch(size, small = 300, medium = 3000, large = 30000); K <- 3L
    if (quick) Tn <- 100
    cps <- sort(sample(seq(10L, Tn - 10L), 6))
    lev <- matrix(stats::rnorm(7 * K, sd = 1.5), 7, K)
    mu <- lev[rep(seq_len(7), diff(c(0L, cps, Tn))), ]          # Tn x K
    y <- as.vector(t(mu + matrix(stats::rnorm(Tn * K), Tn, K))) # time-major: coordinate (t, k) at (t - 1) K + k
    D1 <- fusion_matrix_1d(Tn)
    D <- kronecker(D1, Matrix::Diagonal(K))                      # (Tn - 1) K rows
    return(list(x = NULL, y = y, truth = as.vector(t(mu)), D = methods::as(D, "CsparseMatrix"),
                d.groups = rep(seq_len(Tn - 1L), each = K), gamma = 0, kind = kind, family = "gaussian"))
  }
  if (kind == "gf_overlap") {
    np <- switch(size, small = c(1000, 50), medium = c(10000, 200), large = c(20000, 1000))
    if (quick) np <- c(200, 30)
    n <- np[1]; p <- np[2]
    x <- .gen_x(n, p, "factor5")
    groups <- lapply(seq(1, p - 9, by = 5), function(s) s:(s + 9))   # windows of 10, overlap 5
    og <- overlap_group_matrix(groups, p)
    beta <- numeric(p); beta[groups[[2]]] <- stats::runif(10, 0.5, 1)
    eta <- as.numeric(x %*% beta)
    return(list(x = x, y = .gen_y(eta, "gaussian"), beta = beta, D = og$D, d.groups = og$d.groups,
                groups = groups, gamma = 0, kind = kind, family = "gaussian"))
  }
  stop("unknown structured design ", kind)
}

# Real-data designs of the gallery studies (files in the exported copy).
make_real_design <- function(name, src, family = "gaussian") {
  ddir <- file.path(src, "vignettes", "articles", "data")
  if (name == "tecator") {
    # Tecator meat spectra (analysis/benchmark/data/tecator/: tecator.csv, and
    # tecator.txt with the source and the permission statement)
    d <- utils::read.csv(file.path(src, "analysis", "benchmark", "data", "tecator", "tecator.csv"))
    xcols <- sprintf("absorbance_%03d", 1:100)
    dev <- d$set %in% c("C", "M")
    x <- as.matrix(d[dev, xcols]); y <- d$fat_percent[dev]
    if (family == "binomial") y <- as.numeric(y > stats::median(y))
    p <- ncol(x)
    return(list(x = x, y = y, xa = cbind(1, x),
                D1 = cbind(0, as.matrix(fusion_matrix_1d(p))),
                D2 = cbind(0, as.matrix(trendfilter_matrix(p, k = 2L))), kind = "tecator"))
  }
  if (name == "coriell") {
    # One cell line (GM13330, a quick-run line of the study), autosomes, genomic
    # order, raw log2 ratios (the study applies DNAcopy's outlier smoothing
    # first; the census uses the raw values), chain within each chromosome.
    dat <- utils::read.csv(file.path(ddir, "coriell", "coriell_snijders.csv"), stringsAsFactors = FALSE)
    d <- dat[dat$line == "GM13330" & dat$chromosome <= 22, ]
    d <- d[order(d$chromosome, d$order), ]
    p <- nrow(d)
    keep <- which(diff(d$chromosome) == 0)
    D <- graph_diff_matrix(cbind(keep, keep + 1L), p)
    return(list(x = NULL, y = as.numeric(d$log2ratio), D = D, kind = "coriell", family = "gaussian"))
  }
  if (name == "county") {
    d <- utils::read.csv(file.path(ddir, "county", "county_change.csv"),
                         colClasses = c(fips = "character", state_fips = "character"))
    E <- utils::read.csv(file.path(ddir, "county", "county_edges.csv"),
                         colClasses = c(from = "character", to = "character"))
    y <- d$change; p <- length(y)
    D <- graph_diff_matrix(cbind(match(E$from, d$fips), match(E$to, d$fips)), p)
    return(list(x = NULL, y = as.numeric(y), D = D, kind = "county", family = "gaussian"))
  }
  if (name == "coal") {
    d <- utils::read.csv(file.path(ddir, "coal", "coal_annual.csv"))
    y <- as.numeric(d$disasters)
    return(list(x = NULL, y = y, D = fusion_matrix_1d(length(y)), kind = "coal", family = "poisson"))
  }
  stop("unknown real design ", name)
}
