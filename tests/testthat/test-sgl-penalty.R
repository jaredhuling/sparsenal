test_that("sgl prox = soft-threshold then block-soft (closed form)", {
  set.seed(81); p<-12; u<-rnorm(p)
  gid <- rep(0:3, each=3)
  w <- sqrt(rep(3,4)); lam1<-0.2; lam2<-0.5
  px <- sparsenal:::.sgl_prox_check(u, as.integer(gid), w, lam1, lam2)
  v <- sign(u)*pmax(abs(u)-lam1,0); ref <- v
  for (g in 0:3){ idx<-which(gid==g); nv<-sqrt(sum(v[idx]^2))
    ref[idx] <- if (nv>0) v[idx]*max(1 - lam2*w[g+1]/nv, 0) else v[idx]*0 }
  expect_lt(max(abs(px-ref)), 1e-12)
})
test_that("sgl value matches definition", {
  set.seed(82); p<-9; x<-c(0,0,0, 1,-2,0, 3,0,0); gid<-rep(0:2,each=3); w<-sqrt(rep(3,3))
  val <- sparsenal:::.sgl_value_check(x, as.integer(gid), w, 0.1, 0.5)
  ref <- 0.1*sum(abs(x)) + 0.5*sum(sapply(0:2,function(g){i<-which(gid==g);w[g+1]*sqrt(sum(x[i]^2))}))
  expect_equal(val, ref, tolerance=1e-12)
})
test_that("sgl prox zeros a whole group below threshold; lam1=0 is pure block-soft", {
  p<-6; u<-c(0.1,0.1,0.1, 5,5,5); gid<-rep(0:1,each=3); w<-c(1,1)
  px <- sparsenal:::.sgl_prox_check(u, as.integer(gid), w, 0, 2.0)
  expect_lt(sqrt(sum(px[1:3]^2)), 1e-12)        # small group fully shrunk
  expect_gt(sqrt(sum(px[4:6]^2)), 0)            # large group survives
})
test_that("sgl group Jacobian Sigma_g: symmetric, PSD (eigs in [0,1]), matches finite-diff", {
  # Projection onto the L2-ball of radius thr = lam2*wg:
  #   Pi(v) = v * min(1, thr/||v||).
  proj <- function(v, thr) v * min(1, thr / sqrt(sum(v^2)))
  fd_jac <- function(v, thr, h = 1e-6) {
    k <- length(v); J <- matrix(0, k, k)
    for (j in 1:k) {
      vp <- v; vm <- v; vp[j] <- vp[j] + h; vm[j] <- vm[j] - h
      J[, j] <- (proj(vp, thr) - proj(vm, thr)) / (2 * h)
    }
    (J + t(J)) / 2  # symmetrize the FD estimate
  }
  set.seed(101); wg <- 1.3; lam2 <- 0.7; thr <- lam2 * wg
  # interior (fully shrunk, ||v|| < thr): Sigma = I, Jac of projection = I.
  vint <- c(0.1, -0.2, 0.05)               # ||v|| ~ 0.23 < 0.91
  Sint <- sparsenal:::.sgl_jacobian_check(vint, wg, lam2)
  expect_lt(max(abs(Sint - diag(3))), 1e-12)
  expect_lt(max(abs(Sint - fd_jac(vint, thr))), 1e-5)
  # exterior (||v|| > thr): Sigma_g matches the projection Jacobian.
  vext <- c(1.0, -0.8, 0.6, 0.3)           # ||v|| ~ 1.43 > 0.91
  Sext <- sparsenal:::.sgl_jacobian_check(vext, wg, lam2)
  expect_lt(max(abs(Sext - t(Sext))), 1e-12)                 # symmetric
  ev <- eigen(Sext, symmetric = TRUE, only.values = TRUE)$values
  expect_true(all(ev > -1e-10 & ev < 1 + 1e-10))             # PSD, eigs in [0,1]
  expect_lt(max(abs(Sext - fd_jac(vext, thr))), 1e-5)
  # boundary (||v|| == thr exactly): representative element of set-valued Jacobian.
  vdir <- c(2, -1, 2); vbnd <- vdir / sqrt(sum(vdir^2)) * thr # ||v|| == thr
  Sbnd <- sparsenal:::.sgl_jacobian_check(vbnd, wg, lam2)
  expect_lt(max(abs(Sbnd - t(Sbnd))), 1e-12)
  evb <- eigen(Sbnd, symmetric = TRUE, only.values = TRUE)$values
  expect_true(all(evb > -1e-10 & evb < 1 + 1e-10))
})
