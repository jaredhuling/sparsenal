test_that("weighted CV summaries preserve finite large and small loss scales", {
  # Independent weighted calculation: E[X]=17/6, weighted unbiased variance
  # 53/22 and effective sample size 18/7 give SE=sqrt(371/396).
  for (loss_scale in c(1,1e200,1e-200))
    for (mass_scale in c(1,1e200,1e-200)) {
      s <- sparsenal:::.cv_weighted_summary(matrix(c(1,2,4)*loss_scale,1),
        c(1,2,3)*mass_scale)
      expect_equal(s$mean/loss_scale,17/6,tolerance=1e-12)
      expect_equal(s$se/loss_scale,sqrt(371/396),tolerance=1e-12)
    }
  s <- sparsenal:::.cv_weighted_summary(matrix(c(3,Inf,4),1),c(1,2,3))
  expect_false(is.finite(s$mean))
  expect_false(is.finite(s$se))
  for (scale in c(1e200,1e-200)) {
    s <- sparsenal:::.cv_weighted_summary(matrix(rep(3*scale,3),1),
      c(1,2,3)*scale)
    expect_equal(s$mean/scale,3)
    expect_identical(s$se,0)
  }
  # The ordinary SE can be a legitimate finite zero while the mean's raw
  # weighted products underflow; do not let the constant-loss fast path hide it.
  s <- sparsenal:::.cv_weighted_summary(matrix(rep(7e-250,3),1),
    c(1,2,3)*1e-100)
  expect_equal(s$mean/1e-250,7,tolerance=1e-12)
  expect_identical(s$se,0)
})

test_that("intercept-only CV retains certified fits with very large finite MSE", {
  # Training means are 6.5, 5 and 3.5 in response units of 1e100. The three
  # held-out MSEs are 251/12, 2/3 and 251/12 in loss units of 1e200.
  cv <- cv.sparsenal(matrix(0,9,2),(1:9)*1e100,
    foldid=rep(1:3,each=3),lambda=1e101,parallel=FALSE,tol=1e-7,
    control = list(fdev=0, devmax=2))
  expect_true(all(cv$sparsenal.fit$certified))
  expect_true(all(cv$fold_diagnostics$certified))
  expect_true(all(cv$eligible))
  expect_equal(cv$cvm/1e200,85/6,tolerance=1e-12)
  expect_equal(cv$cvsd/1e200,27/4,tolerance=1e-12)
  expect_equal(cv$lambda.min,1e101)
})

test_that("finite held-out losses tolerate rescaling of raw prior weights", {
  for (loss_scale in c(1,1e200,1e-200))
    for (mass_scale in c(1,1e200,1e-200)) {
      w <- c(1,2,3)*mass_scale
      for (measure in c("mse","mae","deviance")) {
        # Poisson's existing near-zero mean clamp is a separate scoring policy;
        # exercise its finite large-loss regime and the other metrics at both ends.
        if(measure=="deviance" && loss_scale<1e-10) next
        pred <- if(measure=="mse") sqrt(c(1,2,4)*loss_scale) else
          c(1,2,4)*loss_scale
        f <- if(measure=="deviance") poisson() else gaussian()
        got <- sparsenal:::cv_measure(rep(0,3),matrix(pred,3,1),f,measure,w)
        # For y=0 Poisson unit deviance is 2*mu; the other two constructions
        # have observation losses (1,2,4)*scale, with weighted mean 17/6.
        expect_equal(got/loss_scale,(17/6)*if(measure=="deviance") 2 else 1,
          tolerance=1e-12)
      }
    }
  expect_equal(sparsenal:::cv_measure(c(0,0),matrix(c(1,Inf),2,1),
    gaussian(),"mse",c(1,0)),1)
  expect_true(is.infinite(sparsenal:::cv_measure(c(0,0),matrix(c(1,Inf),2,1),
    gaussian(),"mse",c(1,1))))
})

test_that("weighted AUC preserves finite rank probabilities at extreme weight scales", {
  # Pair mass is (2+4)*(1+3)=24. Concordant/tied mass is
  # 2*1 + 4*(1+3/2)=12, giving AUC=1/2 independently of weight units.
  for (scale in c(1,1e200,1e-200)) {
    auc <- sparsenal:::cv_measure(c(0,1,0,1),matrix(c(0,1,2,2),4,1),
      binomial(),"auc",c(1,2,3,4)*scale)
    expect_equal(auc,.5,tolerance=1e-12)
  }
  expect_true(is.na(sparsenal:::.cv_auc(rep(1,4),1:4,rep(1e200,4))))
})

test_that("CV curves can be plotted with ineligible path points", {
  # A valid CV object can retain NA curve entries when a fold fails its
  # certificate. Plotting must still show the remaining eligible models.
  cv <- sparsenal:::.cv_build(c(1,.5,.1),c(2,3,4),c(.1,.2,.3),
    full=list(certified=c(TRUE,FALSE,TRUE),df=c(0,1,2)),resolved="mse",
    method="exact",call=quote(cv.sparsenal(x,y)))
  expect_identical(cv$eligible,c(TRUE,FALSE,TRUE))
  skip_if_not_installed("ggplot2", "3.5.0")
  p <- plot(cv)
  # Only the eligible models carry measures, and each appears with its bar.
  built <- ggplot2::ggplot_build(p)
  dots <- built$data[[which(vapply(p$layers, function(l) inherits(l$geom, "GeomPoint"), logical(1)))]]
  bars <- built$data[[which(vapply(p$layers, function(l) inherits(l$geom, "GeomLinerange"), logical(1)))]]
  shown <- is.finite(cv$cvm)
  expect_true(all(shown[cv$eligible]))
  expect_equal(dots$x, log(cv$lambda[shown]))
  expect_equal(dots$y, cv$cvm[shown])
  expect_equal(bars$ymin, cv$cvlo[shown])
  expect_equal(bars$ymax, cv$cvup[shown])
  path <- tempfile(fileext=".pdf")
  grDevices::pdf(path)
  device <- grDevices::dev.cur()
  on.exit({
    if (device %in% grDevices::dev.list()) grDevices::dev.off(device)
    unlink(path)
  },add=TRUE)
  expect_silent(print(p))
  grDevices::dev.off(device)
  expect_gt(file.info(path)$size,0)
})
