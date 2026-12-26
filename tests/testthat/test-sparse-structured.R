test_that("sparse-group Gaussian paths preserve standardization and group geometry", {
  set.seed(822101)
  X <- as(Matrix::rsparsematrix(140, 20, .12), "dgCMatrix")
  X[,1] <- 0; X[,2] <- 4
  y <- as.numeric(X[,3:6] %*% c(.7,-.4,.3,-.6)) + rnorm(nrow(X))
  groups <- rep(1:5,each=4)
  for (std in c(FALSE,TRUE)) for (alpha in c(0,.5,1)) for (sv in c(FALSE,TRUE)) {
    a <- sparsenal(X,y,penalty="sgl",groups=groups,alpha=alpha,
      standardize=std,control = list(sieve=sv),nlambda=7,lambda.min.ratio=.2,tol=1e-7)
    b <- sparsenal(as.matrix(X),y,penalty="sgl",groups=groups,alpha=alpha,
      standardize=std,control = list(sieve=sv),lambda=a$lambda,tol=1e-7)
    expect_true(all(a$certified))
    expect_equal(a$objective,b$objective,tolerance=1e-7)
    expect_equal(predict(a,X),predict(b,X),tolerance=1e-5)
    expect_match(a$fit_spec$entry_point,"^sparse_ssnal_sgl")
  }
})

test_that("weighted sparse-group GLMs preserve both inner solvers and sieve routes", {
  set.seed(822102)
  X <- as(Matrix::rsparsematrix(180,12,.2),"dgCMatrix")
  w <- runif(nrow(X),.2,2); w[1:5] <- 0
  off <- rnorm(nrow(X),sd=.1)
  eta <- .3+off+as.numeric(X[,1:3]%*%c(.3,-.2,.2))
  ys <- list(binomial=rbinom(nrow(X),1,plogis(eta)),poisson=rpois(nrow(X),exp(eta)))
  groups <- rep(1:3,each=4)
  for (fam in names(ys)) for (inner in c("cd","ssnal")) for (sv in c(FALSE,TRUE)) {
    a <- sparsenal(X,ys[[fam]],family=fam,penalty="sgl",groups=groups,alpha=.5,
      weights=w,offset=off,control = list(sgl_inner=inner, sieve=sv),nlambda=6,lambda.min.ratio=.2,tol=1e-7)
    b <- sparsenal(as.matrix(X),ys[[fam]],family=fam,penalty="sgl",groups=groups,alpha=.5,
      weights=w,offset=off,control = list(sgl_inner=inner, sieve=sv),lambda=a$lambda,tol=1e-7)
    expect_true(all(a$certified))
    expect_equal(a$objective,b$objective,tolerance=1e-7)
    expect_equal(predict(a,X,offset=off),predict(b,X,offset=off),tolerance=1e-5)
    expect_identical(a$fit_spec$solver_controls$sgl_inner,if(inner=="cd") 1L else 0L)
  }
})

test_that("implicit sparse overlap preserves the latent objective and physical prediction", {
  set.seed(822103)
  X <- as(Matrix::rsparsematrix(180,12,.18),"dgCMatrix")
  eta <- .3+as.numeric(X[,1:3]%*%c(.4,-.3,.2))
  ys <- list(gaussian=eta+rnorm(nrow(X)),binomial=rbinom(nrow(X),1,plogis(eta)),
             poisson=rpois(nrow(X),exp(eta)))
  groups <- list(1:5,4:8,8:12)
  for (fam in names(ys)) for (sv in c(FALSE,TRUE)) {
    a <- sparsenal(X,ys[[fam]],family=fam,penalty="sgl",groups=groups,alpha=.4,
      control = list(sieve=sv),nlambda=7,lambda.min.ratio=.2,tol=1e-7)
    b <- sparsenal(as.matrix(X),ys[[fam]],family=fam,penalty="sgl",groups=groups,
      alpha=.4,control = list(sieve=sv),lambda=a$lambda,tol=1e-7)
    expect_true(all(a$certified))
    expect_equal(a$objective,b$objective,tolerance=1e-7)
    expect_equal(predict(a,X),predict(b,X),tolerance=1e-5)
    expect_equal(a$gamma,b$gamma,tolerance=1e-5)
    reconstructed <- rowsum(a$gamma,a$colmap+1L,reorder=FALSE)
    expect_equal(unname(reconstructed),unname(a$beta),tolerance=1e-12)
  }
})

test_that("sparse-group CV retains sparse folds and their own coordinate transforms", {
  set.seed(822104)
  X <- as(Matrix::rsparsematrix(150,16,.15),"dgCMatrix")
  eta <- .2+as.numeric(X[,1:3]%*%c(.5,-.3,.2))
  ys <- list(gaussian=eta+rnorm(nrow(X)),binomial=rbinom(nrow(X),1,plogis(eta)),
             poisson=rpois(nrow(X),exp(eta)))
  fold <- sample(rep(1:3,length.out=nrow(X)))
  for (fam in names(ys)) for (groups in list(rep(1:4,each=4),list(1:6,5:11,10:16))) {
    a <- cv.sparsenal(X,ys[[fam]],family=fam,penalty="sgl",groups=groups,alpha=.5,
      foldid=fold,nlambda=7,lambda.min.ratio=.2,parallel=FALSE,tol=1e-7)
    b <- cv.sparsenal(as.matrix(X),ys[[fam]],family=fam,penalty="sgl",groups=groups,
      alpha=.5,foldid=fold,lambda=a$lambda,parallel=FALSE,tol=1e-7)
    expect_equal(a$cvm,b$cvm,tolerance=1e-5)
    expect_identical(a$eligible,b$eligible)
    expect_equal(a$lambda.min,b$lambda.min)
    expect_equal(a$lambda.1se,b$lambda.1se)
    expect_true(all(vapply(a$fold_diagnostics$specifications,
      function(s) s$capability$design=="sparse",logical(1))))
    train <- which(fold!=1)
    ref <- sparsenal:::.sparse_standardize_inputs(X[train,,drop=FALSE],ys[[fam]][train])
    expect_equal(a$fold_diagnostics$specifications[[1]]$center,ref$center,tolerance=1e-10)
  }
})

test_that("wide sparse-group warm starts retain working-set certification", {
  set.seed(822105)
  X <- as(Matrix::rsparsematrix(45,112,.08),"dgCMatrix")
  y <- as.numeric(X[,1:4]%*%c(.7,-.4,.3,-.2))+rnorm(nrow(X))
  groups <- rep(1:28,each=4)
  a <- sparsenal(X,y,penalty="sgl",groups=groups,alpha=.5,nlambda=7,
    lambda.min.ratio=.2,tol=1e-7)
  b <- sparsenal(X,y,penalty="sgl",groups=groups,alpha=.5,lambda=a$lambda,
    control = list(warm_beta=a$beta),tol=1e-7)
  d <- sparsenal(as.matrix(X),y,penalty="sgl",groups=groups,alpha=.5,
    lambda=a$lambda,tol=1e-7)
  expect_true(all(a$certified & b$certified))
  expect_equal(a$objective,d$objective,tolerance=1e-7)
  expect_equal(b$objective,d$objective,tolerance=1e-7)
  expect_match(a$fit_spec$entry_point,"sieve")
})

test_that("sparse-group storage labels preserve the bounded-link dense route", {
  cap <- sparsenal_capabilities(penalty="sgl",engine="cpp",design="sparse")
  # GLM family/link rows (the default output also lists Cox and mgaussian rows)
  cap <- cap[!cap$family %in% c("cox", "mgaussian"), ]
  expect_true(all(grepl("implicit centering",cap$storage[!cap$bounded])))
  expect_true(all(cap$storage[cap$bounded]=="densified"))
})

test_that("Gamma sparse-group fits start at a valid null intercept", {
  set.seed(822107)
  X <- as(Matrix::rsparsematrix(120,8,.2)*.04,"dgCMatrix")
  y <- rgamma(nrow(X),shape=3,rate=1.5);w <- runif(nrow(X),.2,2)
  target <- sum(w*y)/sum(w)
  for (link in c("inverse","identity")) for (sv in c(FALSE,TRUE)) for (sp in c(FALSE,TRUE)) {
    f <- sparsenal(if(sp) X else as.matrix(X),y,family=Gamma(link),penalty="sgl",
      groups=rep(1:2,each=4),alpha=.5,lambda=c(.8,.5),weights=w,control = list(sieve=sv),tol=1e-7)
    expect_true(all(f$certified))
    expect_true(all(is.finite(f$objective)))
    expect_equal(unname(f$beta),matrix(0,8,2),tolerance=1e-10)
    expect_equal(f$a0,rep(if(link=="inverse") 1/target else target,2),tolerance=1e-6)
    expect_equal(as.numeric(predict(f,X,type="response")),rep(target,nrow(X)*2),tolerance=1e-6)
  }
})
