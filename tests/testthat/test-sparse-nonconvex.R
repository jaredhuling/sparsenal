test_that("sparse nonconvex paths preserve weighted transforms and original objectives", {
  set.seed(825201)
  X <- as(Matrix::rsparsematrix(360,20,.12),"dgCMatrix")
  X[,1] <- 0;X[,2] <- 3
  w <- runif(nrow(X),.3,2);w[1:5] <- 0
  off <- rnorm(nrow(X),sd=.15)
  eta <- .3+as.numeric(X[,3:5]%*%c(.5,-.3,.4))
  ys <- list(gaussian=eta+rnorm(nrow(X)),binomial=rbinom(nrow(X),1,plogis(eta+off)),
    poisson=rpois(nrow(X),exp((eta+off)/2)))
  for (fam in names(ys)) for (pen in c("mcp","ssl","twin.a","twin.b"))
    for (std in c(FALSE,TRUE)) {
      args <- list(y=ys[[fam]],family=fam,penalty=pen,standardize=std,tol=1e-7,
        fdev=0,devmax=2,dfmax=-1)
      if(fam!="gaussian") args <- c(args,list(weights=w,offset=off))
      if(pen=="mcp") args <- c(args,list(lambda=c(.15,.08,.04),gamma=3,gamma_scale="none"))
      if(pen=="ssl") args <- c(args,list(lambda0=c(1,3,8,20),lambda1=1))
      if(startsWith(pen,"twin")) args <- c(args,list(lambda=c(.08,.04,.02),tau=.15))
      capture <- function(x) {
        warnings <- character()
        fit <- withCallingHandlers(do.call(sparsenal,exported_args(c(list(x=x),args))),
          warning=function(w) {
            warnings <<- c(warnings,conditionMessage(w))
            invokeRestart("muffleWarning")
          })
        list(fit=fit,warnings=warnings)
      }
      ca <- capture(X);cb <- capture(as.matrix(X))
      a <- ca$fit;b <- cb$fit
      # Some weighted Poisson/TWIN paths already fail the dense certificate.
      # The storage extension must preserve the flags and visible warnings.
      expect_identical(a$certified,b$certified,info=paste(fam,pen,std))
      expect_identical(ca$warnings,cb$warnings)
      if(any(!a$certified)) expect_true(all(
        a$stopping_reason[!a$certified]=="certificate_not_reached"))
      # TWIN GLM coordinate descent takes discontinuous jump decisions, so
      # rounding differences between the sparse and dense designs can reach
      # different certified stationary points. Require identical points when
      # the objectives agree, and otherwise that both points are certified.
      same <- isTRUE(all.equal(a$objective,b$objective,tolerance=1e-7))
      if (startsWith(pen,"twin") && fam!="gaussian" && !same) {
        diff <- abs(a$objective-b$objective) > 1e-7*(1+abs(b$objective))
        expect_true(all(a$certified[diff] & b$certified[diff]),info=paste(fam,pen,std))
      } else {
        expect_equal(a$objective,b$objective,tolerance=1e-7)
        expect_equal(a$beta,b$beta,tolerance=1e-5)
        expect_equal(a$a0,b$a0,tolerance=1e-5)
        expect_equal(predict(a,X,newoffset=if(fam=="gaussian") NULL else off),
          predict(b,X,newoffset=if(fam=="gaussian") NULL else off),tolerance=1e-5)
      }
      expect_match(a$fit_spec$entry_point,"^sparse_")
      if(pen=="ssl") {
        expect_identical(a$fit_spec$lambda_source,"supplied")
        expect_equal(a$theta,b$theta,tolerance=1e-6)
        expect_identical(a$fit_spec$solver_controls$theta_solver,
          "bracketed Newton conditional maximization")
        if(fam!="gaussian") expect_match(a$fit_spec$initialization$entry_point,"^sparse_")
      }
      if(pen=="mcp") {
        # This objective uses the actual standardized coefficients, independently
        # of the native penalty evaluator, with normalized prior weights.
        bs <- sweep(a$beta,1,a$fit_spec$scale,"*")
        loss <- if(fam=="gaussian") colMeans((predict(a,X)-ys[[fam]])^2)/2 else {
          family <- get(fam,envir=asNamespace("stats"))()
          mu <- predict(a,X,type="response",newoffset=off)
          vapply(seq_len(ncol(mu)),function(j)
            sum(family$dev.resids(ys[[fam]],mu[,j],w*length(w)/sum(w)))/(2*length(w)),numeric(1))
        }
        penalty <- vapply(seq_along(a$lambda),function(j) {
          z <- abs(bs[,j]);lam <- a$lambda[j]
          sum(ifelse(z<=3*lam,lam*z-z^2/6,1.5*lam^2))
        },numeric(1))
        expect_equal(a$objective,as.numeric(loss+penalty),tolerance=1e-9)
        expect_identical(a$fit_spec$solver_controls$sigma_scale,1.5)
        expect_gte(a$fit_spec$solver_controls$max_outer,5000L)
      }
    }
})

test_that("generated SSL ladders retain their actual path provenance", {
  X <- Matrix::Matrix(matrix(0,9,2),sparse=TRUE)
  f <- sparsenal(X,1:9,penalty="ssl",nlambda=3,theta=.2)
  expect_identical(f$fit_spec$lambda_source,"generated")
  expect_equal(f$lambda,c(1,5,9))
})

test_that("sparse nonconvex automatic heads and fixed SSL theta agree with dense fits", {
  set.seed(825202)
  X <- as(Matrix::rsparsematrix(240,12,.15),"dgCMatrix")
  eta <- .2+as.numeric(X[,1:3]%*%c(.4,-.3,.2))
  ys <- list(gaussian=eta+rnorm(nrow(X)),binomial=rbinom(nrow(X),1,plogis(eta)),
    poisson=rpois(nrow(X),exp(eta)))
  for(fam in names(ys)) for(pen in c("mcp","twin.a","twin.b","ssl")) {
    args <- list(y=ys[[fam]],family=fam,penalty=pen,nlambda=5,
      tol=1e-7,fdev=0,devmax=2)
    if(pen!="ssl") args$lambda_min_ratio <- .3
    if(pen=="mcp") args[c("gamma","gamma_scale")] <- list(3,"none")
    if(pen=="ssl") args <- c(args,list(lambda0=c(1,3,8,20),theta=.2))
    a <- do.call(sparsenal,exported_args(c(list(x=X),args)))
    b <- do.call(sparsenal,exported_args(c(list(x=as.matrix(X)),args)))
    expect_equal(a$lambda,b$lambda,tolerance=1e-9)
    expect_identical(a$certified,b$certified)
    expect_equal(a$objective,b$objective,tolerance=1e-6)
    if(pen=="ssl") expect_equal(a$theta,rep(.2,length(a$lambda)))
  }
})

test_that("nonconvex CV keeps CSC folds and matched selection", {
  set.seed(825203)
  X <- as(Matrix::rsparsematrix(180,12,.2),"dgCMatrix")
  eta <- .3+as.numeric(X[,1:3]%*%c(.4,-.3,.2))
  w <- runif(nrow(X),.3,2);w[1:3] <- 0
  off <- rnorm(nrow(X),sd=.1)
  ys <- list(gaussian=eta+rnorm(nrow(X)),binomial=rbinom(nrow(X),1,plogis(eta+off)),
    poisson=rpois(nrow(X),exp(eta+off)))
  fold <- sample(rep(1:3,length.out=nrow(X)))
  for(fam in names(ys)) for(pen in c("mcp","ssl","twin.a")) {
    args <- list(y=ys[[fam]],family=fam,penalty=pen,foldid=fold,
      lambda=if(pen=="ssl") c(1,3,8,20) else c(.12,.06,.03),
      parallel=FALSE,tol=1e-7,fdev=0,devmax=2)
    if(pen=="mcp") args[c("gamma","gamma_scale")] <- list(3,"none")
    if(fam!="gaussian") args <- c(args,list(weights=w,offset=off))
    a <- do.call(cv.sparsenal,exported_args(c(list(x=X),args)))
    b <- do.call(cv.sparsenal,exported_args(c(list(x=as.matrix(X)),args)))
    expect_equal(a$cvm,b$cvm,tolerance=1e-5)
    expect_identical(a$eligible,b$eligible)
    expect_equal(a$lambda.min,b$lambda.min)
    expect_equal(a$lambda.1se,b$lambda.1se)
    poff <- if(fam=="gaussian") NULL else off
    expect_equal(predict(a,X,newoffset=poff),predict(b,X,newoffset=poff),tolerance=1e-5)
    expect_true(all(vapply(a$fold_diagnostics$specifications,
      function(s) s$capability$design=="sparse",logical(1))))
    train <- a$workflow_spec$foldid!=1L
    ref <- sparsenal:::.sparse_standardize_inputs(X[train,,drop=FALSE],ys[[fam]][train],
      weights=if(fam=="gaussian") NULL else w[train])
    expect_equal(a$fold_diagnostics$specifications[[1]]$center,ref$center,tolerance=1e-10)
  }
})

test_that("nonconvex sparse storage advertises bounded fallbacks honestly", {
  cap <- sparsenal_capabilities(penalty=c("mcp","ssl","twin.a","twin.b"),
    engine="cpp",design="sparse")
  # GLM family/link rows (the default output also lists Cox and mgaussian rows)
  cap <- cap[!cap$family %in% c("cox", "mgaussian"), ]
  expect_true(all(grepl("implicit centering",cap$storage[!cap$bounded])))
  expect_true(all(cap$storage[cap$bounded]=="densified"))
})

test_that("wide sparse nonconvex paths retain the matrix-free solver route", {
  set.seed(825205)
  X <- as(Matrix::rsparsematrix(55,80,.12),"dgCMatrix")
  y <- as.numeric(X[,1:3]%*%c(.5,-.3,.2))+rnorm(nrow(X))
  for(pen in c("mcp","ssl","twin.a")) {
    args <- list(y=y,penalty=pen,solver="cg",tol=1e-7,fdev=0,devmax=2)
    if(pen=="mcp") args <- c(args,list(lambda=c(.2,.1),gamma=3,gamma_scale="none"))
    if(pen=="ssl") args$lambda0 <- c(1,3,8)
    if(pen=="twin.a") args$lambda <- c(.12,.06)
    a <- do.call(sparsenal,exported_args(c(list(x=X),args)))
    b <- do.call(sparsenal,exported_args(c(list(x=as.matrix(X)),args)))
    expect_identical(a$certified,b$certified)
    expect_equal(a$objective,b$objective,tolerance=1e-6)
    expect_equal(predict(a,X),predict(b,X),tolerance=1e-5)
    expect_identical(a$fit_spec$solver_controls$solver_code,2L)
  }
})

test_that("sparse MCP retains opt-in direct and LLA correction behavior", {
  exercise <- function() {
    keys <- c("SSNAL_MCP_DIRECT","SSNAL_MCP_LLA","SSNAL_MCP_LLA_MAX")
    old <- Sys.getenv(keys,unset=NA_character_)
    on.exit(for(i in seq_along(keys)) {
      if(is.na(old[i])) Sys.unsetenv(keys[i]) else
        do.call(Sys.setenv,setNames(list(old[i]),keys[i]))
    },add=TRUE)
    Sys.unsetenv(keys)
    set.seed(825206)
    X <- as(Matrix::rsparsematrix(220,20,.2),"dgCMatrix")
    eta <- .2+as.numeric(X[,1:3]%*%c(.6,-.4,.3))
    for(fam in c("gaussian","binomial")) {
      y <- if(fam=="gaussian") eta+rnorm(nrow(X)) else rbinom(nrow(X),1,plogis(eta))
      if(fam=="gaussian") Sys.setenv(SSNAL_MCP_DIRECT="1") else {
        Sys.unsetenv("SSNAL_MCP_DIRECT");Sys.setenv(SSNAL_MCP_LLA="1",SSNAL_MCP_LLA_MAX="20")
      }
      a <- sparsenal(X,y,family=fam,penalty="mcp", gamma_scale = "none",gamma=3,
        lambda=c(.15,.08,.04),tol=1e-7,control = list(fdev=0, devmax=2))
      b <- sparsenal(as.matrix(X),y,family=fam,penalty="mcp", gamma_scale = "none",gamma=3,
        lambda=a$lambda,tol=1e-7,control = list(fdev=0, devmax=2))
      expect_true(all(a$certified))
      expect_equal(a$objective,b$objective,tolerance=1e-7)
      expect_equal(predict(a,X),predict(b,X),tolerance=1e-5)
      expect_identical(unname(a$fit_spec$environment[
        if(fam=="gaussian") "SSNAL_MCP_DIRECT" else "SSNAL_MCP_LLA"]),"1")
    }
  }
  exercise()
})
