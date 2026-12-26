mk_gauss <- function(seed = 1, n = 80, p = 8) {
  set.seed(seed)
  x <- matrix(rnorm(n*p), n, p)
  y <- drop(x %*% c(rep(1.2, 3), rep(0, p-3)) + rnorm(n))
  list(x=x, y=y)
}

test_that("fixed-lambda Gaussian lasso dispatch preserves standardization", {
  d <- mk_gauss(1)
  d$x[,2] <- .1*d$x[,2]
  fit <- sparsenal(d$x,d$y,lambda=.2,standardize=FALSE,tol=1e-8)
  res <- infer(fit,d$x,d$y,s=.2,sigma=1)
  direct <- lasso_infer(d$x,d$y,lambda=.2,standardize=FALSE,sigma=1)
  expect_match(res$method,"polyhedral")
  expect_equal(res$table,direct$table,tolerance=1e-8)
  expect_identical(res$selected,res$active)
  expect_identical(res$validity,"conditional Gaussian")
  expect_error(infer(fit,d$x,d$y,s=.2,sigma=1,standardize=TRUE),"cannot override")
})

test_that("fixed-lambda generalized lasso dispatch carries D and gamma", {
  d <- mk_gauss(2)
  D <- fusion_matrix_1d(ncol(d$x))
  fit <- sparsenal(d$x,d$y,penalty="genlasso",D=D,lambda=2,tol=1e-8)
  res <- infer(fit,d$x,d$y,s=2,sigma=1)
  direct <- genlasso_infer(d$x,d$y,D=D,lambda=2,sigma=1)
  expect_match(res$method,"polyhedral")
  expect_equal(res$table,direct$table,tolerance=1e-8)
  expect_identical(res$selected,res$boundary)
})

test_that("CV tuning routes to randomized selection and refuses the fixed-lambda event", {
  d <- mk_gauss(3)
  cv <- cv.sparsenal(d$x,d$y,nlambda=6,nfolds=3,standardize=FALSE,parallel=FALSE)
  res <- infer(cv,d$x,d$y,sigma=1,nfolds=3,nlambda=6,seed=81,parallel=FALSE)
  direct <- split_infer(d$x,d$y,sigma=1,nfolds=3,nlambda=6,seed=81,
                        standardize=FALSE,parallel=FALSE)
  expect_identical(res$method,"split")
  expect_equal(res$table,direct$table,tolerance=1e-8)
  expect_identical(res$selection_spec$standardize,FALSE)
  expect_error(infer(cv,d$x,d$y,method="polyhedral",sigma=1),"does not account for tuning")
  # A numeric s does not make response-dependent CV selection independent.
  expect_error(infer(cv,d$x,d$y,method="polyhedral",s=.2,sigma=1),"does not account for tuning")
  # The rule is named by s; select_s is refused with a pointer to s.
  expect_error(infer(cv,d$x,d$y,select_s="lambda.1se",sigma=1),"selection rule is set by s")
  # s chooses the rule applied to the re-tuning on the selection copy.
  res_1se <- infer(cv,d$x,d$y,s="lambda.1se",sigma=1,nfolds=3,nlambda=6,
                   seed=81,parallel=FALSE)
  direct_1se <- split_infer(d$x,d$y,sigma=1,nfolds=3,nlambda=6,seed=81,
                            standardize=FALSE,parallel=FALSE,select_s="lambda.1se")
  expect_equal(res_1se$table,direct_1se$table,tolerance=1e-8)
  expect_equal(res_1se$selection_lambda,direct_1se$selection_lambda)
  expect_gt(res_1se$selection_lambda,res$selection_lambda)
})

test_that("response-generated paths default to randomized selection", {
  d <- mk_gauss(4)
  fit <- sparsenal(d$x,d$y,nlambda=6)
  expect_identical(infer(fit,d$x,d$y,sigma=1,nfolds=3,nlambda=6,seed=91,
                         parallel=FALSE)$method,"split")
  expect_warning(res <- infer(fit,d$x,d$y,method="polyhedral",s=.2,sigma=1),
                 "fixed independently")
  expect_match(res$method,"polyhedral")
})

test_that("randomized selectors retain structured operators and penalty parameters", {
  d <- mk_gauss(5)
  D <- fusion_matrix_1d(ncol(d$x))
  cases <- list(
    list(penalty="sgl",groups=rep(1:4,each=2),alpha=.4,standardize=FALSE,lambda=.3),
    list(penalty="genmcp",D=D,gamma=4,lambda=30),
    list(penalty="groupfused",D=D,d.groups=seq_len(nrow(D)),lambda=3))
  for (args in cases) {
    fit <- do.call(sparsenal,c(list(x=d$x,y=d$y),args))
    res <- infer(fit,d$x,d$y,method="split",sigma=1,nfolds=3,nlambda=5,
                 seed=18,parallel=FALSE)
    expect_identical(res$method,"split")
    for (key in intersect(c("D","groups","d.groups","gamma","alpha","standardize"),names(args)))
      expect_equal(res$selection_spec[[key]],fit$fit_spec[[key]])
  }
})

test_that("inference refuses unsupported fitted observation settings and links", {
  set.seed(6)
  x <- matrix(rnorm(80*5),80,5)
  y <- rbinom(80,1,plogis(.5*x[,1]))
  weighted <- sparsenal(x,y,family="binomial",lambda=.2,weights=rep(1,80))
  expect_error(infer(weighted,x,y),"weights or offsets")
  with_offset <- sparsenal(x,y,family="binomial",lambda=.2,offset=rep(.1,80))
  expect_error(infer(with_offset,x,y),"weights or offsets")
  noncanonical <- sparsenal(x,y,family=binomial("probit"),lambda=.2)
  expect_error(infer(noncanonical,x,y),"fitted link is 'probit'")
  pf <- sparsenal(x,rnorm(80),lambda=.2,penalty.factor=c(0,rep(1,4)))
  expect_error(infer(pf,x,rnorm(80),method="polyhedral",s=.2),"polyhedral")
})

test_that("plain paths require a numeric s for fixed-lambda inference", {
  d <- mk_gauss(7)
  fit <- sparsenal(d$x,d$y,lambda=c(.4,.2))
  expect_error(infer(fit,d$x,d$y),"single lambda")
  expect_error(infer(fit,d$x,d$y,s="lambda.min"),"numeric")
  res <- infer(fit,d$x,d$y,s=.2,sigma=1)
  expect_match(res$method,"polyhedral")
})
test_that("default randomized inference keeps penalty alpha separate from nuisance confidence", {
  set.seed(1986)
  n <- 60; p <- 6
  x <- matrix(rnorm(n*p),n,p)
  y <- x[,1]+rnorm(n)
  cv <- cv.sparsenal(x,y,nfolds=3,nlambda=8,parallel=FALSE)
  out <- infer(cv,x,y,nfolds=3,seed=1)
  expect_true(is.finite(out$sigma) && out$sigma>0)
  expect_identical(out$validity,"approximate plug-in")
  groups <- rep(1:3,each=2)
  foldid <- rep(1:3,length.out=n)
  fit <- cv.sparsenal(x,y,penalty="sgl",groups=groups,alpha=.4,
                     foldid=foldid,nlambda=8,parallel=FALSE)
  b <- as.numeric(coef(fit,s="lambda.min"))
  fitted <- as.numeric(predict(fit,x,s="lambda.min"))
  df <- max(1,n-sum(abs(b[-1])>1e-8)-1)
  expected <- sqrt(sum((y-fitted)^2)/qchisq(.2/2,df))
  got <- psi_estimate_sigma_conservative(x,y,penalty="sgl",groups=groups,
              alpha=.4,confidence_alpha=.2,foldid=foldid,nlambda=8,parallel=FALSE)
  expect_equal(got,expected,tolerance=1e-12)
})

test_that("Gamma shape estimation preserves SGL alpha independently of its confidence control", {
  set.seed(1987)
  n <- 60; p <- 6
  x <- matrix(rnorm(n*p),n,p)
  y <- rgamma(n,shape=3,scale=exp(.2*x[,1])/3)
  groups <- rep(1:3,each=2)
  foldid <- rep(1:3,length.out=n)
  fit <- cv.sparsenal(x,y,family=Gamma(link="log"),penalty="sgl",groups=groups,
                     alpha=.4,foldid=foldid,nlambda=8,parallel=FALSE)
  b <- as.numeric(coef(fit,s="lambda.min"))
  mu <- as.numeric(predict(fit,x,s="lambda.min",type="response"))
  df <- max(1,n-sum(abs(b[-1])>1e-8)-1)
  point <- df/sum(((y-mu)/mu)^2)
  expected <- exp(log(point)-qnorm(1-.2/2)*sqrt(1/(df*point^2*trigamma(point))))
  got <- psi_estimate_shape_conservative(x,y,penalty="sgl",groups=groups,
              alpha=.4,confidence_alpha=.2,foldid=foldid,nlambda=8,parallel=FALSE)
  expect_equal(got,expected,tolerance=1e-12)
  out <- infer(fit,x,y,nfolds=3,seed=1)
  expect_true(is.finite(out$shape) && out$shape>0)
  expect_equal(out$selection_spec$alpha,.4)
  expect_identical(out$validity,"approximate plug-in")
})

test_that("infer() refuses a design that does not match the fit", {
  set.seed(3)
  x <- matrix(rnorm(400), 40, 10); y <- x[, 1] + rnorm(40)
  fit <- sparsenal(x, y)
  expect_error(infer(fit, x[, 1:3], y, s = fit$lambda[10], sigma = 1), "3 columns but the fit has 10")
  expect_error(infer(fit, x[1:30, ], y, s = fit$lambda[10], sigma = 1), "30 rows but y has length 40")
})
