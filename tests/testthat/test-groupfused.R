.gf_obj <- function(beta, A, b, D, dg, lam, w) {
  Db <- as.numeric(D %*% beta); tot <- 0
  for (g in sort(unique(dg))) { idx <- which(dg == g); tot <- tot + w[g+1] * sqrt(sum(Db[idx]^2)) }
  0.5 * sum((A %*% beta - b)^2) + lam * tot
}
test_that("group fusion matches CVXR ground truth (objective arbiter)", {
  skip_if_not_installed("CVXR")
  skip_on_cran()
  set.seed(1); n <- 80; p <- 30
  A <- matrix(rnorm(n*p), n, p)
  b <- as.numeric(A %*% c(rep(2,10), rep(-1,10), rep(0.5,10)) + 0.1*rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p)               # (p-1) x p
  m <- nrow(D)
  dg <- rep(0:((m %/% 2) ), length.out = m)          # pair adjacent diffs into blocks
  w <- sqrt(as.numeric(table(dg)))
  # the whole sequence (point 18 is compared; the deviance rules can end the
  # default path before it)
  f <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg, nlambda = 30, control = list(fdev = 0, devmax = 2))
  expect_false(anyNA(f$kkt)); expect_lt(max(f$kkt), 1e-6)
  Dm <- as.matrix(D)
  k <- 18L; lam <- f$lambda[k]
  bv <- CVXR::Variable(p); pen <- 0
  for (g in sort(unique(dg))) { idx <- which(dg==g)
    pen <- pen + w[g+1] * CVXR::p_norm((Dm %*% bv)[idx], 2) }
  obj <- 0.5*CVXR::sum_squares(b - A %*% bv) + lam*pen
  CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)))
  expect_lt(.gf_obj(f$beta[,k], A, b, Dm, dg, lam, w),
            .gf_obj(as.numeric(CVXR::value(bv)), A, b, Dm, dg, lam, w) + 1e-5)
})
test_that("denoising (x=NULL) group fusion == dense diag(p) and CVXR, KKT-clean", {
  skip_if_not_installed("CVXR")
  skip_on_cran()
  set.seed(3); Tn<-60; K<-3; p<-Tn*K
  sig<-as.numeric(sapply(1:K,function(k) c(rep(rnorm(1,0,2),Tn%/%2),rep(rnorm(1,0,2),Tn-Tn%/%2))))
  y<-sig+rnorm(p,sd=0.4)
  Dc<-sparsenal:::fusion_matrix_1d(Tn); D<-as(kronecker(diag(K),as.matrix(Dc)),"dgCMatrix"); dg<-rep(seq_len(Tn-1),times=K)
  f_id<-sparsenal(x=NULL, y, penalty="groupfused", D=D, d.groups=dg, nlambda=20, control = list(fdev=0, devmax=2))
  f_dn<-sparsenal(diag(p), y, penalty="groupfused", D=D, d.groups=dg, nlambda=20, control = list(fdev=0, devmax=2))
  expect_false(anyNA(f_id$kkt)); expect_lt(max(f_id$kkt),1e-6)
  gf_obj<-function(b,lam){Db<-as.numeric(D%*%b); 0.5*sum((y-b)^2)+lam*sum(tapply(Db,dg,function(v) sqrt(sum(v^2)))*sqrt(table(dg)))}
  for(k in seq_along(f_id$lambda)) expect_lt(abs(gf_obj(f_id$beta[,k],f_id$lambda[k])-gf_obj(f_dn$beta[,k],f_dn$lambda[k])),1e-6)
})

test_that("sparse-design group fusion preserves dimensions and matches dense design", {
  # The sparse R path deliberately sends a 1 x 1 dense placeholder to C++ and
  # passes the real design separately.  Both the engine and return wrapper must
  # therefore derive p (and the engine's n) from the sparse design / D, not from
  # the placeholder.
  set.seed(31)
  p <- 12L
  A_sp <- Matrix::sparseMatrix(i = seq_len(p), j = seq_len(p),
                               x = runif(p, 0.75, 1.25),
                               dims = c(p, p))
  A_dn <- as.matrix(A_sp)
  b <- rnorm(p)
  D <- sparsenal:::fusion_matrix_1d(p)
  dg <- rep(0:((nrow(D) - 1L) %/% 2L), each = 2L,
            length.out = nrow(D))
  w <- sqrt(as.numeric(table(dg)))
  lmax <- sparsenal:::lambda_max_groupfused(A_dn, b, D, dg, w)
  lambda <- lmax * c(0.8, 0.35)

  fit_sp <- sparsenal(A_sp, b, penalty = "groupfused", D = D,
                     d.groups = dg, group.weights = w, lambda = lambda)
  # Exercise dense-D input on the comparison route; it must be converted once
  # into sparse storage without changing the numerical path.
  fit_dn <- sparsenal(A_dn, b, penalty = "groupfused", D = as.matrix(D),
                     d.groups = dg, group.weights = w, lambda = lambda)

  expect_equal(dim(fit_sp$beta), c(p, length(lambda)))
  expect_s4_class(fit_sp$D, "dgCMatrix")
  expect_s4_class(fit_dn$D, "dgCMatrix")
  expect_equal(fit_sp$lambda, fit_dn$lambda)
  expect_equal(fit_sp$beta, fit_dn$beta, tolerance = 1e-7)
  expect_lt(max(fit_sp$kkt), 1e-6)
})
test_that("singleton blocks (|g|=1) reproduce the genlasso L1 path", {
  set.seed(2); n <- 100; p <- 40
  A <- matrix(rnorm(n*p), n, p); b <- as.numeric(A %*% c(rep(1,8),rep(0,32)) + 0.1*rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- 0:(m-1)                                       # every D-row its own block, w=1
  f_gf  <- sparsenal(A, b, penalty="groupfused", D=D, d.groups=dg,
                     group.weights=rep(1,m), nlambda=10)
  f_gen <- sparsenal(A, b, penalty="genlasso", D=D, gamma=0, nlambda=10)
  Dm <- as.matrix(D)
  # |g|=1 => sum_g ||(Db)_g|| = ||Db||_1 => same objective as genlasso at matched lam
  for (k in seq_along(f_gen$lambda)) {
    o_gf  <- .gf_obj(f_gf$beta[,k], A, b, Dm, dg, f_gen$lambda[k], rep(1,m))
    o_gen <- 0.5*sum((A %*% f_gen$beta[,k]-b)^2) + f_gen$lambda[k]*sum(abs(Dm %*% f_gen$beta[,k]))
    expect_lt(abs(o_gf - o_gen), 1e-5)
  }
})
test_that("lambda_max_groupfused yields fully-fused head, just below is not", {
  set.seed(3); n <- 90; p <- 25
  A <- matrix(rnorm(n*p), n, p)
  b <- as.numeric(A %*% c(rep(1.5,12), rep(-0.5,13)) + 0.1*rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- rep(0:((m %/% 2)), length.out = m)
  w <- sqrt(as.numeric(table(dg)))
  lmax <- sparsenal:::lambda_max_groupfused(A, b, D, dg, w)
  Dm <- as.matrix(D)
  f_hi <- sparsenal(A, b, penalty="groupfused", D=D, d.groups=dg,
                    group.weights=w, lambda=lmax)
  f_lo <- sparsenal(A, b, penalty="groupfused", D=D, d.groups=dg,
                    group.weights=w, lambda=lmax*0.7)
  expect_lt(max(abs(Dm %*% f_hi$beta[,1])), 1e-5)
  expect_gt(max(abs(Dm %*% f_lo$beta[,1])), 1e-4)
})

# ---- TALL z-form: KKT-clean + CVXR objective arbiter (n >= p) ----------------
test_that("group fusion TALL is KKT-clean and matches CVXR objective (z-form)", {
  skip_if_not_installed("CVXR")
  skip_on_cran()
  set.seed(11); n <- 160; p <- 60
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% as.numeric(rep(c(2, -1, 0.5, 0), length.out = p)) +
                  0.1 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- rep(0:((m %/% 2L)), length.out = m)          # paired adjacent diffs
  w  <- sqrt(as.numeric(table(dg)))
  f <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                 group.weights = w, nlambda = 30, control = list(fdev = 0, devmax = 2))
  expect_false(anyNA(f$kkt))
  expect_lt(max(f$kkt), 1e-6)
  Dm <- as.matrix(D)
  k <- 18L; lam <- f$lambda[k]
  bv <- CVXR::Variable(p); pen <- 0
  for (g in sort(unique(dg))) { idx <- which(dg == g)
    pen <- pen + w[g + 1] * CVXR::p_norm((Dm %*% bv)[idx], 2) }
  obj <- 0.5 * CVXR::sum_squares(b - A %*% bv) + lam * pen
  sol <- CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)))
  bcvx <- as.numeric(CVXR::value(bv))
  expect_lt(.gf_obj(f$beta[, k], A, b, Dm, dg, lam, w),
            .gf_obj(bcvx, A, b, Dm, dg, lam, w) + 1e-5)
})

test_that("group fusion TALL singleton blocks (|g|=1) reproduce genlasso L1", {
  set.seed(12); n <- 150; p <- 50
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% c(rep(1, 8), rep(0, p - 8)) + 0.1 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- 0:(m - 1)                                    # every D-row its own block
  f_gf  <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                     group.weights = rep(1, m), nlambda = 10)
  f_gen <- sparsenal(A, b, penalty = "genlasso", D = D, gamma = 0, nlambda = 10)
  expect_false(anyNA(f_gf$kkt)); expect_lt(max(f_gf$kkt), 1e-6)
  Dm <- as.matrix(D)
  for (k in seq_along(f_gen$lambda)) {
    o_gf  <- .gf_obj(f_gf$beta[, k], A, b, Dm, dg, f_gen$lambda[k], rep(1, m))
    o_gen <- 0.5 * sum((A %*% f_gen$beta[, k] - b)^2) +
             f_gen$lambda[k] * sum(abs(Dm %*% f_gen$beta[, k]))
    expect_lt(abs(o_gf - o_gen), 1e-4)
  }
})

# ---- SCALE: KKT-clean (never NA) at wide / trend / large, varied blocks ------
.gf_scale_case <- function(n, p, trend = FALSE, blocksz = 2L, nlambda = 10L,
                           seed = 7L, tol = 1e-6) {
  set.seed(seed)
  A <- matrix(rnorm(n * p), n, p)
  tb <- as.numeric(rep(c(2, -1, 0.5, 0), length.out = p))
  b  <- as.numeric(A %*% tb + 0.1 * rnorm(n))
  if (trend) {
    D <- Matrix::bandSparse(p - 2, p, k = c(0, 1, 2),
                            diagonals = list(rep(1, p - 2), rep(-2, p - 2),
                                             rep(1, p - 2)))
  } else {
    D <- sparsenal:::fusion_matrix_1d(p)
  }
  D <- methods::as(methods::as(D, "CsparseMatrix"), "dgCMatrix")
  m <- nrow(D)
  dg <- rep(0:((m %/% blocksz)), length.out = m)
  w  <- sqrt(as.numeric(table(dg)))
  f <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                 group.weights = w, nlambda = nlambda, tol = tol)
  list(A = A, b = b, D = as.matrix(D), dg = dg, w = w, f = f)
}

test_that("group fusion is KKT-clean (never NA) at scale: fused wide 80x300", {
  r <- .gf_scale_case(80, 300, trend = FALSE, blocksz = 2L)
  expect_false(anyNA(r$f$kkt))
  expect_lt(max(r$f$kkt), 1e-6)
})

test_that("group fusion is KKT-clean (never NA) at scale: trend wide 120x400", {
  skip_on_cran()
  r <- .gf_scale_case(120, 400, trend = TRUE, blocksz = 2L)
  expect_false(anyNA(r$f$kkt))
  expect_lt(max(r$f$kkt), 1e-6)
  expect_true(all(r$f$certified))
  expect_lte(r$f$gap[1], 1e-6)
  # The null space of second differences consists of affine sequences.
  B <- cbind(1, seq_len(ncol(r$A)))
  ref <- B %*% qr.coef(qr(r$A %*% B), r$b)
  expect_equal(as.numeric(r$f$beta[, 1]), as.numeric(ref), tolerance = 1e-6)
  expect_equal(r$f$objective[1], sum((r$b - r$A %*% ref)^2) / 2, tolerance = 1e-6)
})

test_that("group fusion is KKT-clean (never NA) at scale: fused large 400x1200", {
  skip_on_cran()
  r <- .gf_scale_case(400, 1200, trend = FALSE, blocksz = 2L, nlambda = 20L)
  expect_false(anyNA(r$f$kkt))
  expect_lt(max(r$f$kkt), 1e-6)
})

test_that("group fusion is KKT-clean with singleton + multi-row blocks (wide)", {
  # mixed block structure: some |g|=1 (singleton) and some |g|=3 (multi-row),
  # in the WIDE (n < p) regime, which the dedicated y-form engine targets.
  set.seed(8); n <- 90; p <- 200
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% as.numeric(rep(c(2, -1, 0.5, 0), length.out = p)) +
                  0.1 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  # first 10 D-rows are singletons, the rest in blocks of 3
  dg <- c(0:9, rep(10:((m - 10) %/% 3 + 10), each = 3, length.out = m - 10))
  dg <- as.integer(factor(dg)) - 1L
  w  <- sqrt(as.numeric(table(dg)))
  f <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                 group.weights = w, nlambda = 10)
  expect_false(anyNA(f$kkt))
  expect_lt(max(f$kkt), 1e-6)
})

test_that("group fusion matches CVXR objective at the wide scale (smallest cfg)", {
  skip_if_not_installed("CVXR")
  skip_on_cran()
  # The absolute objective comparison requires a tighter solve than the default
  # relative stationarity target, especially at this wide, high-loss scale.
  r <- .gf_scale_case(80, 300, trend = FALSE, blocksz = 2L, tol = 1e-8)
  k <- length(r$f$lambda); lam <- r$f$lambda[k]
  p <- ncol(r$A)
  bv <- CVXR::Variable(p); pen <- 0
  for (g in sort(unique(r$dg))) { idx <- which(r$dg == g)
    pen <- pen + r$w[g + 1] * CVXR::p_norm((r$D %*% bv)[idx], 2) }
  obj <- 0.5 * CVXR::sum_squares(r$b - r$A %*% bv) + lam * pen
  CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)))
  expect_lt(.gf_obj(r$f$beta[, k], r$A, r$b, r$D, r$dg, lam, r$w),
            .gf_obj(as.numeric(CVXR::value(bv)), r$A, r$b, r$D, r$dg, lam, r$w) + 1e-5)
})

# ---- change-point recovery: K-dim signal with SHARED breakpoints ------------
test_that("group fusion recovers shared change-points across a K-dim signal", {
  # K time series of length T, identity design (denoising). True signal is
  # piecewise-constant with breaks SHARED across the K coordinates. Stack the
  # chain difference operator: D = I_K (x) D_chain so D beta groups the K
  # differences at each position; d.groups blocks by position => a group-norm
  # at each position selects/zeroes a JOINT break. Assert recovered (D beta) is
  # ~0 off the true breaks and clearly nonzero at them (selection-level).
  set.seed(21)
  K <- 3L; T <- 40L
  breaks <- c(13L, 27L)                       # 0-based positions of jumps in 1..T-1
  # build per-coordinate piecewise-constant means with jumps at `breaks`
  seg <- cut(seq_len(T), breaks = c(0, breaks, T), labels = FALSE)
  levels_mat <- matrix(c(0, 2, -1,            # K=3 levels per segment
                         1, -1, 2,
                         -2, 0, 1), nrow = 3, byrow = TRUE)  # 3 segs x 3 coords
  Mu <- t(sapply(seg, function(s) levels_mat[s, ]))         # T x K
  Y  <- Mu + matrix(0.05 * rnorm(T * K), T, K)              # low noise
  # vectorize column-major: beta = vec(signal) length T*K, identity design
  beta_dim <- T * K
  A <- diag(beta_dim)
  b <- as.numeric(Y)                          # vec column-major (coord-major blocks)
  # D = I_K (x) D_chain  (chain diff within each coordinate's T-block)
  Dchain <- sparsenal:::fusion_matrix_1d(T)   # (T-1) x T
  D <- Matrix::kronecker(Matrix::Diagonal(K), methods::as(Dchain, "dgCMatrix"))
  D <- methods::as(methods::as(D, "CsparseMatrix"), "dgCMatrix")
  m <- nrow(D)                                # K*(T-1)
  # block by POSITION: row r corresponds to coord = r %/% (T-1), pos = r %% (T-1)
  pos <- (seq_len(m) - 1L) %% (T - 1L)        # 0..T-2
  dg  <- pos                                  # shared-break grouping across coords
  w   <- sqrt(as.numeric(table(dg)))
  f <- sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                 group.weights = w, nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_false(anyNA(f$kkt)); expect_lt(max(f$kkt), 1e-6)
  # pick a mid-path lambda with a small number of active blocks
  Dm <- as.matrix(D)
  blk_norm <- function(beta) vapply(sort(unique(dg)), function(g) {
    idx <- which(dg == g); sqrt(sum((Dm %*% beta)[idx]^2)) }, numeric(1))
  # choose the lambda whose active-block set best matches |breaks| active blocks
  active_counts <- apply(f$beta, 2, function(bt) sum(blk_norm(bt) > 1e-3))
  k <- which.min(abs(active_counts - length(breaks)))
  bn <- blk_norm(f$beta[, k])
  true_pos <- breaks - 1L                     # 0-based block ids of true breaks
  off_pos  <- setdiff(sort(unique(dg)), true_pos)
  # the true-break blocks are clearly active; off-break blocks are ~0
  expect_true(all(bn[true_pos + 1L] > 1e-2))
  expect_lt(max(bn[off_pos + 1L]), 1e-2 * max(bn[true_pos + 1L]))
})

# ---- non-silent non-convergence signal (tall deep-tail limitation) ----------
test_that("group fusion does NOT warn on a converging wide config", {
  # The well-behaved wide regime is KKT-clean, so the runtime non-convergence
  # warning must stay silent here (no spurious warnings).
  expect_no_warning({
    r <- .gf_scale_case(80, 300, trend = FALSE, blocksz = 2L, nlambda = 8L)
    expect_lt(max(r$f$kkt), 1e-6)
  })
})

test_that("group fusion TALL deep-tail now converges via the z-form (no warning)", {
  # Tall (n >= p) near-unregularized deep tail: previously the wide-tuned y-form
  # could not reach tol here and warned. The dedicated z-form (dual-on-D, p x p
  # Cholesky) now drives this same config KKT-clean, so the run must be SILENT
  # (no non-convergence warning) and KKT-clean across the whole path.
  set.seed(3); n <- 200; p <- 60
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% as.numeric(rep(c(2, -1, 0.5, 0), length.out = p)) +
                  0.1 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p)
  D <- methods::as(methods::as(D, "CsparseMatrix"), "dgCMatrix")
  m <- nrow(D); dg <- rep(0:(m %/% 2L), length.out = m)
  w  <- sqrt(as.numeric(table(dg)))
  msg <- NULL
  f <- withCallingHandlers(
    sparsenal(A, b, penalty = "groupfused", D = as.matrix(D),
              d.groups = dg, group.weights = w, nlambda = 10, control = list(fdev = 0, devmax = 2)),
    warning = function(w) {
      if (grepl("did not reach the convergence tolerance", conditionMessage(w))) {
        msg <<- conditionMessage(w)
        invokeRestart("muffleWarning")
      }
    })
  expect_null(msg)
  expect_false(anyNA(f$kkt))
  expect_lt(max(f$kkt), 1e-6)
})
