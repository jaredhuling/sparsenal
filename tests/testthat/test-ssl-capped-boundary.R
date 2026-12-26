test_that('capped SSL roots avoid cancellation from the mixture normalizer', {
  # Independent 100-decimal-digit enumeration on these double-precision inputs
  # gives a positive unique minimizer. Subtracting the two log normalizers
  # formerly selected zero despite the derivative being negative at zero.
  l0 <- 1e-4;l1 <- 1e-6;theta <- .99;sigma <- 1.5/(l0-l1)^2
  a <- 7766.8725486278545
  expected <- .0003707666903221018
  f <- sparsenal:::.ssl_prox_check(c(a,-a),l0,l1,theta,sigma)
  expect_gt(f$prox[1],0)
  expect_lt(max(abs(as.numeric(f$prox)-c(expected,-expected))),1e-9)
  posterior <- plogis(qlogis(theta)+log(l1/l0)+(l0-l1)*abs(f$prox))
  score <- abs(f$prox)-a+sigma*(l1+(l0-l1)*(1-posterior))
  expect_lt(max(abs(score))/(1+a),2e-15)
  expect_true(all(f$jac>=1,f$jac<=2))
})
