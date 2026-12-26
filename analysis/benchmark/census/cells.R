# Benchmark census: the cell table (functions only). One row per (penalty,
# family, design, mode). mode "path" times one path; "cv" times
# cv.sparsenal (10 folds, or data thinning for x = NULL) against the
# competitors' own CV; "alo" times cv.sparsenal(method = "alo") against exact
# CV. priority: 1 = CV cells (user-facing), 2 = path cells, 3 = rows owned by
# another study (overlapping group fusion).

census_cells <- function() {
  rows <- list()
  add <- function(penalty, famkey, design, route, size = NA, cvok = TRUE, alo = FALSE, owner = NA,
                  nlambda = 50, ratio = NA) {
    comps <- comp_for(penalty, famkey, route)
    for (mode in c("path", if (cvok) "cv", if (alo) "alo")) {
      rows[[length(rows) + 1L]] <<- data.frame(
        id = paste(penalty, famkey, design, if (is.na(size)) "" else size, mode, sep = "__"),
        penalty = penalty, famkey = famkey, design = design, size = size, route = route, mode = mode,
        comps = paste(if (mode == "alo") character() else comps, collapse = ";"),
        priority = if (!is.na(owner)) 3L else if (mode == "path") 2L else 1L,
        owner = owner, nlambda = nlambda, ratio = ratio, stringsAsFactors = FALSE)
    }
  }
  shapes_for <- function(fk, sparse_ok = TRUE, sepa = TRUE) {
    s <- switch(fk, gaussian = c("easy", "corr", "wide", "tall", "large"),
      binomial = c("easy", "corr", "wide", "tall", "large", if (sepa) "sepa"),
      poisson = c("easy", "corr", "wide", "tall"), c("easy", "tall"))
    if (sparse_ok && fk %in% c("gaussian", "binomial", "poisson")) s <- c(s, "sparse")
    s
  }
  route_of <- function(shape) switch(shape, sparse = "sparse", wide = "wide", tall = "tall", large = "large", "dense")
  ## coefficient penalties
  for (fk in c("gaussian", "binomial", "poisson", "Gamma_log", "binomial_probit", "binomial_log", "poisson_identity"))
    for (sh in shapes_for(fk, sparse_ok = !fk %in% c("binomial_log", "poisson_identity")))
      add("lasso", fk, sh, route_of(sh), alo = fk %in% c("gaussian", "binomial", "poisson", "Gamma_log"))
  for (pk in c("mcp", "ssl", "twin.b")) for (fk in c("gaussian", "binomial", "poisson"))
    for (sh in shapes_for(fk)) add(pk, fk, sh, route_of(sh))
  add("twin.a", "gaussian", "easy", "dense"); add("mcp", "Gamma_log", "easy", "dense")
  for (pk in c("lasso", "mcp", "ssl", "twin.b")) add(pk, "gaussian", "tecator", "dense", alo = pk == "lasso")
  add("lasso", "binomial", "tecator", "dense", alo = TRUE)
  for (pk in c("sgl0", "sgl5", "groupmcp")) for (fk in c("gaussian", "binomial", "poisson"))
    for (sh in shapes_for(fk, sparse_ok = pk != "groupmcp")) add(pk, fk, sh, route_of(sh), alo = pk != "groupmcp")
  for (sh in c("easy", "corr", "tall")) add("grouptwin.b", "gaussian", sh, route_of(sh))
  ## generalized lasso and generalized MCP / TWIN
  for (sz in c("small", "medium", "large")) add("genlasso", "gaussian", "fusedreg", if (sz == "large") "wide" else "tall", sz, alo = TRUE)
  add("genlasso", "gaussian", "sparsefused", "tall", "small", alo = TRUE)
  add("genlasso", "gaussian", "trendreg", "tall", "small", alo = TRUE)
  add("genlasso", "gaussian", "tecator_fused", "dense", alo = TRUE)
  add("genlasso", "gaussian", "tecator_trend", "dense", alo = TRUE)
  for (sz in c("small", "medium", "large")) add("genlasso", "gaussian", "chain", "denoise", sz)
  add("genlasso", "gaussian", "trend", "denoise", "medium"); add("genlasso", "gaussian", "grid", "denoise", "medium")
  add("genlasso", "gaussian", "coriell", "denoise"); add("genlasso", "gaussian", "county", "denoise")
  for (fk in c("binomial", "poisson")) add("genlasso", fk, "fusedreg", "tall", "small", alo = TRUE)
  add("genlasso", "poisson", "poischain", "denoise", "medium"); add("genlasso", "poisson", "coal", "denoise")
  add("genmcp", "gaussian", "fusedreg", "tall", "small"); add("genmcp", "gaussian", "chain", "denoise", "medium")
  add("genmcp", "gaussian", "grid", "denoise", "medium"); add("genmcp", "gaussian", "tecator_fused", "dense")
  add("genmcp", "binomial", "fusedreg", "tall", "small"); add("genmcp", "gaussian", "coriell", "denoise")
  add("gentwin.b", "gaussian", "chain", "denoise", "medium"); add("gentwin.b", "gaussian", "grid", "denoise", "medium")
  ## group fusion
  add("groupfused", "gaussian", "gf_vec", "denoise", "medium")
  for (sz in c("small", "medium", "large")) add("groupfused", "gaussian", "gf_overlap", "overlap", sz, alo = TRUE,
                                               owner = "overlapping group fusion")
  add("groupfusedmcp", "gaussian", "gf_vec", "denoise", "medium")
  add("groupfusedtwin.b", "gaussian", "gf_vec", "denoise", "medium")
  ## Huber (fit_robust / cv_robust)
  for (sh in c("easy", "wide", "tall")) add("huber_lasso", "gaussian", sh, route_of(sh))
  add("huber_mcp", "gaussian", "easy", "dense"); add("huber_twin.b", "gaussian", "easy", "dense")
  add("huber_group", "gaussian", "easy", "dense"); add("huber_genlasso", "gaussian", "fusedreg", "tall", "small")
  do.call(rbind, rows)
}

# Build the cell context (data and penalty settings) for one row.
cell_context <- function(row, quick = FALSE) {
  fk <- row$famkey; pk <- row$penalty
  seed <- make_seed("t22census", row$design, row$size, fk, pk %in% c("sgl0", "sgl5", "groupmcp", "grouptwin.b", "huber_group"))
  fam <- FAMILIES[[fk]]()
  base <- list(penalty = pk, famkey = fk, fam = fam, gamma = 3, lambda1 = 1, theta = 0.5, design = row$design)
  if (row$design %in% names(SHAPES)) {
    grouped <- pk %in% c("sgl0", "sgl5", "groupmcp", "grouptwin.b", "huber_group")
    d <- make_coef_design(row$design, if (startsWith(pk, "huber_")) "gaussian" else fk, grouped, quick, seed)
    ctx <- c(base, list(x = d$x, y = d$y, group = d$group, kind = "coef"))
    if (pk == "sgl5") ctx$alpha <- 0.5
    if (startsWith(pk, "huber_")) {
      set.seed(seed + 1L); n <- length(d$y); out <- sample.int(n, round(0.1 * n))
      s <- stats::sd(d$y); ctx$y[out] <- ctx$y[out] + 10 * s / 2; ctx$delta <- 1.345 * s / 2
      ctx$tau <- 0.15
    }
  } else if (row$design %in% c("tecator", "tecator_fused", "tecator_trend")) {
    d <- make_real_design("tecator", SRC, fk)
    ctx <- c(base, list(x = d$x, y = d$y, kind = "coef"))
    if (row$design != "tecator") { ctx$x <- d$xa; ctx$D <- if (row$design == "tecator_fused") d$D1 else d$D2; ctx$kind <- "tecator"; ctx$gratio <- 0 }
  } else if (row$design %in% c("coriell", "county", "coal")) {
    d <- make_real_design(row$design, SRC, fk)
    ctx <- c(base, list(x = NULL, y = d$y, D = d$D, kind = row$design, gratio = 0))
  } else {
    d <- make_struct_design(row$design, fk, size = row$size, quick = quick, seed = seed)
    ctx <- c(base, d[intersect(names(d), c("x", "y", "D", "d.groups", "groups", "kind"))], list(gratio = d$gamma))
    if (pk %in% c("gentwin.b", "groupfusedtwin.b")) ctx$tau <- NULL   # sparsenal's default 6 sigma_hat
    if (startsWith(pk, "huber_")) { s <- stats::sd(ctx$y); ctx$delta <- 1.345 * s / 2 }
  }
  if ("biglasso" %in% strsplit(row$comps, ";")[[1]] && !is.null(ctx$x) && !inherits(ctx$x, "sparseMatrix"))
    ctx$bigx <- bigmemory::as.big.matrix(ctx$x)
  ctx
}
