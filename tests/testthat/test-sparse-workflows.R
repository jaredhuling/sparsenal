.sparse_workflow_data <- function(seed = 100803) {
  set.seed(seed)
  p <- 24L; n <- 6L*p
  x <- do.call(rbind,rep(list(Matrix::Diagonal(p)),6L))
  x <- x + Matrix::rsparsematrix(n,p,density=.008)
  b <- rep(c(1,-.5,.2),each=8)
  list(x=x,y=as.numeric(x%*%b)+rnorm(n,sd=.2),
       fold=rep(rep(c(2L,4L,9L),each=p),2),D=fusion_matrix_1d(p))
}

test_that("analysis-penalty CV retains sparse rows and matches independent fold losses", {
  d <- .sparse_workflow_data()
  for (gamma in c(0,.25)) {
    args <- list(y=d$y,penalty="genlasso",D=d$D,lambda=c(2,.8,.3),
      gamma=gamma,foldid=d$fold,parallel=FALSE,tol=1e-7)
    cv <- do.call(cv.sparsenal,c(list(x=d$x),args))
    dense <- do.call(cv.sparsenal,c(list(x=as.matrix(d$x)),args))
    expect_identical(cv$sparsenal.fit$fit_spec$capability$design,"sparse")
    expect_true(all(vapply(cv$fold_diagnostics$specifications,
      function(s) identical(s$capability$design,"sparse"),logical(1))))
    expect_match(cv$workflow_spec$capability$cv_storage,"sparse row folds")
    expect_true(all(cv$eligible))
    expect_equal(cv$cvm,dense$cvm,tolerance=1e-6)
    losses <- matrix(0,length(d$y),length(cv$lambda))
    for (k in unique(d$fold)) {
      train <- d$fold!=k
      f <- sparsenal(d$x[train,,drop=FALSE],d$y[train],penalty="genlasso",
        D=d$D,gamma=gamma,lambda=cv$lambda,tol=1e-7)
      pred <- as.matrix(d$x[!train,,drop=FALSE]%*%f$beta)
      losses[!train,] <- (pred-d$y[!train])^2
      objective <- colSums((as.matrix(d$x[train,,drop=FALSE]%*%f$beta)-d$y[train])^2)/2 +
        cv$lambda*(gamma*colSums(abs(f$beta))+Matrix::colSums(abs(d$D%*%f$beta)))
      expect_equal(f$objective,as.numeric(objective),tolerance=1e-10)
      expect_true(all(f$certified))
    }
    expect_equal(cv$cvm,colMeans(losses),tolerance=1e-12)
    expect_equal(predict(cv,d$x),predict(cv,as.matrix(d$x)),tolerance=1e-12)
    expect_true(is.matrix(predict(cv,d$x)))
    expect_equal(cv$lambda.min,dense$lambda.min)
  }
})

test_that("sparse prediction computes links, offsets and subsets without a dense design", {
  set.seed(100804)
  n <- 6000L; p <- 800L
  x <- Matrix::rsparsematrix(n,p,density=.001)
  beta <- matrix(0,p,3);beta[c(1,13,700),] <- matrix(rnorm(9),3)
  f <- structure(list(beta=beta,a0=c(.1,-.2,.3),lambda=c(1,.5,.1),
    family="gaussian"),class="sparsenal")
  offset <- seq(-.1,.1,length.out=n)
  pred <- predict(f,x,s=c(.1,1),newoffset=offset)
  expected <- sweep(as.matrix(x%*%beta[,c(3,1)]),2,f$a0[c(3,1)],"+")+offset
  expect_identical(dim(pred),c(n,2L))
  expect_equal(pred,expected,tolerance=1e-14)
  expect_true(is.matrix(pred))
  expect_identical(dim(predict(f,x[FALSE,,drop=FALSE])),c(0L,3L))
  expect_identical(dim(predict(f,matrix(numeric(),0,p))),c(0L,3L))
  f$family <- "binomial";f$link <- "logit"
  expect_equal(predict(f,x,type="response"),plogis(predict(f,x)),tolerance=1e-14)
  expect_equal(predict(f,x,type="class"),1L*(plogis(predict(f,x))>.5))
  if (capabilities("profmem")) {
    log <- tempfile();on.exit(unlink(log),add=TRUE)
    Rprofmem(log)
    invisible(predict(f,x))
    Rprofmem(NULL)
    bytes <- suppressWarnings(as.numeric(sub(" .*","",readLines(log))))
    # A full input copy would allocate 38.4 MB; n x 3 predictions require
    # only 144 KB. This catches the storage regression without timing tests.
    expect_lt(max(bytes,na.rm=TRUE),as.double(n)*p*8/2)
  }
})

test_that("sparse validation accepts structured storage and rejects bad stored values", {
  for (x in list(Matrix::Diagonal(12),
      methods::as(Matrix::Diagonal(12),"symmetricMatrix"),
      methods::as(Matrix::Diagonal(12),"TsparseMatrix"))) {
    xs <- .validate_x(x,preserve_sparse=TRUE)
    expect_s4_class(xs,"dgCMatrix")
    expect_equal(as.matrix(xs),as.matrix(x))
  }
  x <- Matrix::sparseMatrix(i=1:3,j=1:3,x=c(1,NA,2),dims=c(4,4))
  expect_error(.validate_x(x,preserve_sparse=TRUE),"x must contain only finite")
  x@x[2] <- Inf
  expect_error(.validate_x(x,preserve_sparse=TRUE),"x must contain only finite")
  expect_error(.validate_x(Matrix::sparseMatrix(i=integer(),j=integer(),
    dims=c(0,4)),preserve_sparse=TRUE),"x must have at least one row")
  f <- structure(list(beta=matrix(0,4,1),a0=0,lambda=1,family="gaussian"),class="sparsenal")
  expect_error(predict(f,x),"x must contain only finite")
})

test_that("sparse group fusion shares the complete CV and prediction workflow", {
  d <- .sparse_workflow_data(100805)
  args <- list(y=d$y,penalty="groupfused",D=d$D,
    d.groups=seq_len(nrow(d$D)),lambda=c(1,.5,.2),foldid=d$fold,
    parallel=FALSE,tol=1e-7)
  cv <- do.call(cv.sparsenal,c(list(x=d$x),args))
  dense <- do.call(cv.sparsenal,c(list(x=as.matrix(d$x)),args))
  expect_true(all(cv$eligible))
  expect_true(all(vapply(cv$fold_diagnostics$specifications,
    function(s) identical(s$capability$design,"sparse"),logical(1))))
  expect_equal(cv$cvm,dense$cvm,tolerance=1e-6)
  expect_equal(predict(cv,d$x),predict(cv,as.matrix(d$x)),tolerance=1e-12)
})
