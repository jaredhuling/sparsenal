make_model_data <- function() {
  set.seed(20261022)
  n <- 90L
  d <- data.frame(pop = rep(c("A", "B", "C"), each = n / 3),
    x1 = rnorm(n, 4, 2), x2 = rnorm(n, -2, 0.5),
    w = runif(n, 0.3, 2), off = seq(-0.3, 0.3, length.out = n))
  g <- match(d$pop, c("A","B","C"))
  d$y <- c(2,3,-1)[g] + d$x1 * c(1,1,-0.5)[g] + d$x2 * c(0.2,1,1)[g] + d$off + rnorm(n, sd = 0.2)
  d
}
make_model_spec <- function(standardize = FALSE, levels = c("A","B","C"), predictors = c("x1","x2")) {
  .structured_spec("y", predictors, population = "pop", population_levels = levels,
    fusion = .model_fusion(rbind(c("A","B"), c("B","C")), "population", weights = c(1,2)),
    sparsity = 0.1, standardize = standardize, weight = "w", offset = "off")
}

test_that("population design and named penalties match independent construction", {
  d <- make_model_data(); p <- .prepare_structured_model(make_model_spec(), d)
  X <- matrix(0, nrow(d), 9)
  for (g in seq_len(3)) {
    i <- which(d$pop == c("A","B","C")[g]); j <- (g-1)*3 + 1:3
    X[i,j] <- cbind(1, d$x1[i], d$x2[i])
  }
  D <- matrix(0, 10, 9)
  D[cbind(1:6, c(2,3,5,6,8,9))] <- 0.1
  D[7,c(2,5)] <- c(-1,1); D[8,c(3,6)] <- c(-1,1)
  D[9,c(5,8)] <- c(-2,2); D[10,c(6,9)] <- c(-2,2)
  expect_equal(unname(as.matrix(p$x)), X)
  expect_equal(unname(as.matrix(p$D)), D)
  expect_equal(p$weights, d$w/sum(d$w))
  expect_equal(Matrix::nnzero(p$D[,p$coefficient_map$intercept]), 0)
  fit <- .fit_structured_model(p, c(0.1,0.03))
  ref <- sparsenal(X, d$y, penalty="genlasso", D=D, gamma=0,
    lambda=c(0.1,0.03), weights=d$w/sum(d$w), offset=d$off,
    standardize=FALSE, tol=1e-8, control = list(fdev=0, devmax=2), dfmax=-1, pmax=-1)
  expect_equal(unname(as.matrix(fit$beta)), unname(as.matrix(ref$beta)), tolerance=2e-6)
  expect_true(all(fit$certified)); expect_true(all(fit$a0 == 0))
  B <- .coef_structured_model(fit)
  pred <- .predict_structured_model(fit, d)
  expect_equal(unname(pred), unname(X %*% B + d$off), tolerance=1e-10)
  manual_obj <- colSums((pred-d$y)^2 * p$weights)/2 + fit$lambda*colSums(abs(D %*% B))
  expect_equal(unname(fit$objective), unname(manual_obj), tolerance=1e-8)
})

test_that("conditioning preserves the original-scale estimator and predictions", {
  d <- make_model_data()
  raw <- .fit_structured_model(.prepare_structured_model(make_model_spec(),d),c(0.12,0.04))
  scaled <- .fit_structured_model(.prepare_structured_model(make_model_spec(TRUE),d),c(0.12,0.04))
  expect_equal(.coef_structured_model(raw),.coef_structured_model(scaled),tolerance=3e-6)
  expect_equal(.predict_structured_model(raw,d),.predict_structured_model(scaled,d),tolerance=3e-6)
  expect_equal(raw$objective,scaled$objective,tolerance=1e-8)
  expect_true(all(scaled$certified))
  # Data-frame prediction needs no response or observation weights.
  expect_equal(.predict_structured_model(scaled,d[c("pop","x1","x2","off")]),
               .predict_structured_model(scaled,d))
})

test_that("training preparation excludes held-out response and preprocessing data", {
  d <- make_model_data(); rows <- which(seq_len(nrow(d)) %% 3 != 0)
  spec <- make_model_spec(TRUE)
  p <- .prepare_structured_model(spec,d,rows)
  changed <- d; held <- setdiff(seq_len(nrow(d)),rows)
  changed$y[held] <- 1e10; changed$x1[held] <- -1e9
  changed$w[held] <- 1e8; changed$off[held] <- -1e6; changed$pop[held] <- "unseen"
  expect_identical(p,.prepare_structured_model(spec,changed,rows))
  expect_equal(p$center, colSums(as.matrix(d[rows,c("x1","x2")])*(d$w[rows]/sum(d$w[rows]))))
  expect_equal(p$training_rows,rows)
})

test_that("coefficient and population ordering do not change the declared model", {
  d <- make_model_data()
  a <- .fit_structured_model(.prepare_structured_model(make_model_spec(TRUE),d),0.06)
  b <- .fit_structured_model(.prepare_structured_model(make_model_spec(TRUE,c("C","A","B"),c("x2","x1")),d),0.06)
  B <- .coef_structured_model(b)
  expect_equal(.coef_structured_model(a),B[rownames(.coef_structured_model(a)),,drop=FALSE],tolerance=5e-6)
  expect_equal(.predict_structured_model(a,d),.predict_structured_model(b,d),tolerance=5e-6)
})

test_that("ordered predictor fusion works with and without an intercept", {
  d <- make_model_data()
  for (intercept in c(TRUE,FALSE)) {
    spec <- .structured_spec("y",c("x1","x2"),
      fusion=.model_fusion(matrix(c("x1","x2"),1)),standardize=TRUE,intercept=intercept)
    p <- .prepare_structured_model(spec,d)
    expect_equal(as.numeric(p$D_raw),c(if(intercept) 0,-1,1))
    fit <- .fit_structured_model(p,0.02)
    B <- .coef_structured_model(fit)
    X <- cbind(if(intercept) rep(1,nrow(d)),as.matrix(d[c("x1","x2")]))
    expect_equal(unname(.predict_structured_model(fit,d)),unname(X %*% B),tolerance=1e-8)
  }
})

test_that("zero-weight observations do not enter the native solve", {
  d <- make_model_data(); d$w[c(1,40)] <- 0
  p <- .prepare_structured_model(make_model_spec(TRUE),d)
  fit <- .fit_structured_model(p,0.04)
  ref <- .fit_structured_model(.prepare_structured_model(make_model_spec(TRUE),d,which(d$w>0)),0.04)
  expect_equal(.coef_structured_model(fit),.coef_structured_model(ref),tolerance=1e-7)
  expect_true(all(is.finite(fit$objective)))
  expect_equal(fit$fit_spec$model_context$native_training_rows,which(d$w>0))
})

test_that("invalid and unsupported models fail before fitting", {
  d <- make_model_data(); spec <- make_model_spec()
  expect_error(.structured_spec("y","x1",family=poisson(),sparsity=1),"Gaussian identity")
  expect_error(.structured_spec("y","y",sparsity=1),"distinct")
  expect_error(.structured_spec("y",c("x1","x2")),"positive")
  expect_error(.model_fusion(matrix(c("A","A"),1)),"distinct")
  expect_error(.model_fusion(matrix(1:2,1)),"names")
  expect_error(.model_fusion(rbind(c("A","B"),c("B","C")),weights=1:3),"weights")
  expect_error(.prepare_structured_model(spec,d,which(d$pop!="C")),"Each declared population")
  expect_error(.prepare_structured_model(spec,d,c(1,1)),"indices")
  d$x1[1] <- NA_real_; expect_error(.prepare_structured_model(spec,d),"finite numeric")
  d <- make_model_data(); d$w <- 0
  expect_error(.prepare_structured_model(spec,d),"positive sum")
  d <- make_model_data(); d$x1 <- 3
  expect_error(.prepare_structured_model(make_model_spec(TRUE),d),"variation")
  d <- make_model_data(); p <- .prepare_structured_model(spec,d)
  fit <- .fit_structured_model(p,0.04)
  d$pop[1] <- "new"; expect_error(.predict_structured_model(fit,d),"Unknown")
  expect_error(.predict_structured_model(fit,d[setdiff(names(d),"off")]),"Missing columns")
  expect_error(.fit_structured_model(p,c(1,1)),"distinct")
})

test_that("population expansion retains sparse storage", {
  set.seed(22); n <- 30000L; groups <- paste0("site",1:100)
  d <- data.frame(y=rnorm(n),pop=rep(groups,length.out=n),x1=rnorm(n),x2=rnorm(n),x3=rnorm(n))
  s <- .structured_spec("y",c("x1","x2","x3"),population="pop",
    population_levels=groups, fusion=.model_fusion(cbind(groups[-100],groups[-1]),"population"))
  p <- .prepare_structured_model(s,d)
  expect_s4_class(p$x,"dgCMatrix"); expect_s4_class(p$D,"dgCMatrix")
  expect_equal(dim(p$x),c(n,400L)); expect_equal(Matrix::nnzero(p$x),n*4)
  expect_lt(as.numeric(object.size(p$x)),2e6)
  expect_equal(Matrix::nnzero(p$D),594)
})


test_that("weight rescaling and empty prediction retain the model contract", {
  d <- make_model_data()
  p <- .prepare_structured_model(make_model_spec(TRUE),d)
  d$w <- 17*d$w
  q <- .prepare_structured_model(make_model_spec(TRUE),d)
  expect_equal(p$weights,q$weights,tolerance=1e-14)
  expect_equal(p$x,q$x,tolerance=1e-14)
  f <- .fit_structured_model(p,c(0.1,0.04))
  expect_equal(dim(.predict_structured_model(f,d[FALSE,])),c(0L,2L))
  expect_equal(dim(.predict_structured_model(f,d[1,,drop=FALSE],s=0.041)),c(1L,1L))
  expect_equal(.coef_structured_model(f,s=0.041),.coef_structured_model(f)[,2,drop=FALSE])
  expect_equal(unname(as.matrix(coef(f))[-1,,drop=FALSE]),unname(as.matrix(f$beta)))
})

test_that("malformed labels, family callbacks and path requests fail explicitly", {
  expect_error(.structured_spec("y",matrix("x1",1),sparsity=1),"names")
  family <- gaussian(); family$linkinv <- function(eta) 2*eta
  expect_error(.structured_spec("y","x1",sparsity=1,family=family),"Modified family")
  d <- make_model_data(); spec <- make_model_spec()
  d$pop <- as.list(d$pop)
  expect_error(.prepare_structured_model(spec,d),"vector of labels")
  d <- make_model_data(); d$pop <- cbind(d$pop,d$pop)
  expect_error(.prepare_structured_model(spec,d),"vector of labels")
  d <- make_model_data(); f <- .fit_structured_model(.prepare_structured_model(spec,d),0.04)
  for(s in list(NA_real_,Inf,NaN,"0.04",matrix(0.04,1),1+1i)) {
    expect_error(.coef_structured_model(f,s),"finite numeric")
    expect_error(.predict_structured_model(f,d,s),"finite numeric")
  }
  expect_match(f$fit_spec$model_context$inference_support,"Unsupported")
})
