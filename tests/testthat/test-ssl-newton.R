# Independent derivative-root oracle for the strongly convex capped scalar
# objective. It neither calls the legacy bisection helper nor uses its objective
# subtraction near zero. Existing SSL tests cover uncapped global switches.
test_that("capped SSL proximal roots and slopes satisfy the original scalar equation", {
  configurations <- expand.grid(lambda0=c(4,8,40),theta=c(1e-12,.1,.99),t=c(.5,2))
  for (i in seq_len(nrow(configurations))) {
    cfg <- configurations[i,]
    gap <- cfg$lambda0-1
    sigma <- cfg$t/gap^2
    posterior <- function(z) plogis(log(cfg$theta)-log1p(-cfg$theta)-
      log(cfg$lambda0)+gap*z)
    rate <- function(z) 1+gap*(1-posterior(z))
    boundary <- sigma*rate(0)
    input <- c(0,boundary*.7,boundary*(1-1e-5),boundary*(1+1e-5),
      boundary*1.2,boundary+1/gap,boundary+3/gap)
    input <- c(input,-input[-1])
    oracle <- vapply(input,function(a) {
      magnitude <- abs(a)
      if (magnitude<=boundary) return(0)
      root <- uniroot(function(z) z-magnitude+sigma*rate(z),
        c(0,magnitude),tol=1e-14)$root
      sign(a)*root
    },numeric(1))
    fit <- sparsenal:::.ssl_prox_check(input,cfg$lambda0,1,cfg$theta,sigma)
    expect_equal(fit$prox,oracle,tolerance=3e-12)
    expect_identical(fit$prox==0,oracle==0)
    active <- fit$prox!=0
    z <- abs(fit$prox[active])
    residual <- z-abs(input[active])+sigma*rate(z)
    expect_lt(max(abs(residual)),1e-12)
    probability <- posterior(z)
    slope <- 1/(1-cfg$t*probability*(1-probability))
    expect_equal(fit$jac[active],slope,tolerance=3e-12)
    expect_true(all(fit$jac[active]>=1,fit$jac[active]<=2+1e-12))
    expect_equal(fit$jac[!active],rep(0,sum(!active)),tolerance=0)
  }
})
