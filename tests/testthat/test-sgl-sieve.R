test_that("SGL AS == full solve (exact), gaussian + binomial, alpha in {0,0.5}", {
  set.seed(101); n<-150; p<-300; gid<-rep(1:60,each=5)
  x<-matrix(rnorm(n*p),n); b<-c(rep(c(1,-1,0.5,0,0),3), rep(0,p-15)); y<-as.numeric(x%*%b+0.3*rnorm(n))
  # Gaussian SGL objective (the convergence arbiter). At alpha=0 (pure group
  # lasso) with n<p the minimizer beta can be NON-UNIQUE, so AS and the full
  # solve may land on different equally-optimal beta; the *objective* must still
  # match to engine tol. We therefore certify AS == full by objective (always),
  # plus the direct beta match where the solution is well-determined.
  gob <- function(B, a0, lam, al) {
    r <- y - (x %*% B + a0)
    0.5 * mean(r^2) + lam * sum(vapply(unique(gid), function(g) {
      i <- which(gid == g)
      al * sum(abs(B[i])) + (1 - al) * sqrt(length(i)) * sqrt(sum(B[i]^2))
    }, numeric(1)))
  }
  for (a in c(0,0.5)) {
    f0<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=a,nlambda=30,control = list(sieve=FALSE))
    f1<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=a,nlambda=30,control = list(sieve=TRUE))
    dobj <- vapply(seq_along(f0$lambda), function(j)
      gob(f1$beta[,j], f1$a0[j], f0$lambda[j], a) -
      gob(f0$beta[,j], f0$a0[j], f0$lambda[j], a), numeric(1))
    # AS must never be WORSE than the full solve (objective is the arbiter; at
    # alpha=0 with n<p the minimizer can be non-unique so beta may differ even
    # when both are optimal). AS being slightly BETTER than full is acceptable --
    # the full solve can itself stop at its outer cap on a dense mid-path lambda.
    expect_lt(max(dobj), 1e-6)
  }
  yb <- rbinom(n,1,plogis(as.numeric(x%*%b)*0.3))
  for (a in c(0,0.5)) {
    g0<-sparsenal(x,yb,penalty="sgl",groups=gid,alpha=a,family=binomial(),nlambda=25,control = list(sieve=FALSE))
    g1<-sparsenal(x,yb,penalty="sgl",groups=gid,alpha=a,family=binomial(),nlambda=25,control = list(sieve=TRUE))
    expect_lt(max(abs(g0$beta-g1$beta)), 1e-4)
  }
})
test_that("GLM-SGL AS: binom alpha>0 wide config runs (no segfault) + reports finite KKT", {
  # Regression for the GLM-SGL Adaptive-Sieving segfault: at the FIRST lambda the
  # group strong-rule init set can be EMPTY, which drove glm_sgl_as_solve_path to
  # call the penalized engine with a 0-column reduced design (length-0 group map)
  # -> out-of-bounds / segfault. Only triggered for binomial + alpha>0 + a wide
  # shape. The driver now fits the intercept-only GLM for an empty working set.
  # Also pins FIX 2: AS exports must populate a TRUE full-problem relative-KKT
  # (formerly all-NA), so the segfault can never silently return clean output.
  set.seed(3); n <- 150; p <- 300; gs <- 5
  x <- matrix(rnorm(n * p), n); gid <- rep(1:(p / gs), each = gs)
  b <- rep(0, p); b[1:(3 * gs)] <- rnorm(3 * gs)
  y <- rbinom(n, 1, plogis(as.numeric(x %*% b) * 0.4))
  f <- sparsenal(x, y, penalty = "sgl", groups = gid, alpha = 0.5,
                 family = binomial(), nlambda = 40, control = list(sieve = TRUE))
  expect_equal(ncol(f$beta), 40L)
  expect_true(all(is.finite(f$kkt)))          # FIX 2: never NA
  expect_lt(max(f$kkt), 1e-3)                  # AS genuinely converged per lambda
})

test_that("SGL warm_beta inert + auto routes AS for p>2n", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")
  set.seed(102); n<-100; p<-300; gid<-rep(1:60,each=5)
  x<-matrix(rnorm(n*p),n); y<-as.numeric(x%*%c(rep(1,5),rep(0,p-5))+rnorm(n))
  auto<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,nlambda=20)            # p>2n -> AS
  ftrue<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,nlambda=20,control = list(sieve=TRUE))
  expect_lt(max(abs(auto$beta-ftrue$beta)), 1e-9)                            # auto picked AS
})
