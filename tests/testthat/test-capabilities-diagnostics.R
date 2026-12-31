test_that("capabilities reflect the implemented links and workflow restrictions", {
  skip_on_cran()
  cap <- sparsenal_capabilities()
  # 13 classic pairs and 2 inverse Gaussian links; the negative binomial log
  # link and 2 Tweedie links are listed when MASS and statmod are installed.
  npairs <- 15L + 1L*requireNamespace("MASS",quietly=TRUE) +
    2L*requireNamespace("statmod",quietly=TRUE)
  # the default output also lists the Cox rows (family "cox", link "log hazard")
  # and the multi-response Gaussian rows (family "mgaussian")
  expect_equal(nrow(cap),17L*(npairs+2L)*2L*3L)
  expect_equal(length(unique(paste(cap$family,cap$link))),npairs+2L)
  cc <- sparsenal_capabilities(family="cox")
  expect_equal(nrow(cc),17L*2L*3L)
  expect_equal(subset(cap,family=="cox"),cc,ignore_attr=TRUE)
  cx <- subset(cc,fit)
  expect_setequal(paste(cx$penalty,cx$engine,cx$design),c("lasso cpp dense","mcp cpp dense","sgl cpp dense",
                                                                  "twin.b cpp dense","groupmcp cpp dense",
                                                                  "genlasso cpp dense","genmcp cpp dense",
                                                                  "groupfused cpp dense","groupfusedmcp cpp dense"))
  expect_false(any(cc$alo | cc$split | cc$intercept))
  r <- subset(cap,engine=="r" & fit)
  expect_true(all(r$family=="gaussian" & r$link=="identity" & r$design=="dense"))
  expect_setequal(unique(r$penalty),c("lasso","genlasso"))
  idcv <- subset(cap,design=="identity" & cv)
  expect_true(nrow(idcv)>0L && all((idcv$family=="gaussian" & idcv$link=="identity") |
    (idcv$family=="poisson" & idcv$link=="log" & idcv$penalty=="genlasso")))
  expect_true(subset(cap,design=="identity" & engine=="cpp" &
    family=="gaussian" & link=="identity" & penalty=="genlasso")$polyhedral)
  expect_false(any(subset(cap,penalty %in% c("mcp","genmcp","ssl","twin.a","twin.b"))$alo))
  grouped <- subset(cap, penalty=="groupfused" & fit & link!="identity")
  expect_setequal(paste(grouped$family, grouped$link), c("binomial logit", "poisson log", "cox log hazard"))
  expect_true(all(grouped$design=="dense" & grouped$engine=="cpp" & grouped$cv))
  expect_false(any(grouped$alo | grouped$split | grouped$polyhedral))
  stw <- subset(cap,penalty %in% c("gentwin.a","gentwin.b","groupfusedtwin.a","groupfusedtwin.b") & fit)
  expect_true(nrow(stw)>0L && all(stw$family=="gaussian" & stw$link=="identity" &
    stw$engine=="cpp" & stw$design %in% c("identity","dense")))
  # A design is allowed for overlapping groups only.
  expect_true(all(startsWith(stw$penalty[stw$design=="dense"],"groupfusedtwin")))
  exact_link <- sparsenal_capabilities(family=binomial("probit"),penalty="lasso",engine="cpp",design="dense")
  expect_equal(nrow(exact_link),1L)
  expect_equal(exact_link$link,"probit")
  expect_identical(sparsenal_capabilities(penalty="group"),sparsenal_capabilities(penalty="sgl"))
})

test_that("fixed-lambda identity generalized lasso retains polyhedral inference", {
  set.seed(7)
  y <- rep(c(0,4,-2),each=20)+rnorm(60)
  D <- fusion_matrix_1d(60)
  fit <- sparsenal(NULL,y,penalty="genlasso",D=D,lambda=1)
  routed <- infer(fit,x=NULL,y=y,s=1,sigma=1)
  direct <- genlasso_infer(NULL,y,D=D,lambda=1,sigma=1)
  expect_identical(routed$method,"genlasso (polyhedral)")
  expect_equal(routed$table,direct$table)
  expect_identical(routed$boundary,direct$boundary)
  expect_true(fit$fit_spec$capability$cv)            # tuned by data thinning or SURE
  # Structural fission (split_infer on the fused regions) covers Gaussian
  # denoising; non-Gaussian denoising does not.
  expect_true(fit$fit_spec$capability$split)
  pfit <- sparsenal(NULL,rpois(60,3),family=poisson(),penalty="genlasso",D=D,lambda=1)
  expect_false(pfit$fit_spec$capability$split)
})

test_that("unsupported combinations and unknown controls fail before dispatch", {
  x <- matrix(seq_len(24)/24,8,3); y <- seq_len(8)/8
  expect_error(sparsenal(x,y,penalty="mcp",control = list(engine="r")),"engine = 'r' supports")
  expect_error(sparsenal(x,y,penalty="sgl",groups=1:3,control = list(engine="r")),"engine = 'r' supports")
  expect_error(sparsenal(x,y,family=poisson(),control = list(engine="r")),"engine = 'r' supports")
  expect_error(cv.sparsenal(NULL,y,penalty="genlasso",D=fusion_matrix_1d(8),method="exact"),"rows cannot be held out")
  expect_error(cv.sparsenal(NULL,round(8*y),penalty="genlasso",family=binomial(),D=fusion_matrix_1d(8)),"require Gaussian identity")
  expect_error(sparsenal(x,y,control=list(max_irls=1)),"do not apply")
  expect_error(sparsenal(x,y,control=list(max_inner=0)),"positive integer")
  expect_error(sparsenal(x,y,control=list(max_outer=1.5)),"positive integer")
  expect_error(sparsenal(x,y,control=list(unused=1)),"Unknown solver")
  expect_error(sparsenal(x,y,control=list(max_outer=1, max_outer=1)),"unique")
  expect_error(sparsenal(x,y,max_outre=1),"Unknown fitting")
})

test_that("a short Gaussian solve reports measured native and R work", {
  set.seed(8801)
  x <- matrix(rnorm(25*10),25,10); y <- x[,1]+rnorm(25)
  for (engine in c("cpp","r")) {
    fit <- suppressWarnings(sparsenal(x,y,lambda=.0001,
      control=list(max_outer=1,max_inner=1, sieve=FALSE, engine=engine)))
    d <- sparsenal_diagnostics(fit)
    expect_equal(d$ssnal_outer,1)
    expect_equal(d$newton_inner,1)
    expect_false(d$certified)
    expect_identical(d$stopping_reason,"certificate_not_reached")
    expect_identical(fit$fit_spec$solver_controls$max_outer,1L)
  }
  legacy <- sparsenal(x,y,lambda=.2,control = list(max_outer=40))
  modern <- sparsenal(x,y,lambda=.2,control=list(max_outer=40))
  expect_identical(legacy$beta,modern$beta)
  expect_identical(legacy$diagnostics,modern$diagnostics)
})

test_that("original Gaussian objectives use returned and standardized coordinates", {
  set.seed(8802)
  x <- sweep(matrix(rnorm(50*4),50,4),2,c(.2,2,4,1),"*")
  y <- .7*x[,1]+rnorm(50); n <- length(y)
  for (std in c(TRUE,FALSE)) {
    pf <- c(0,1,3,Inf)
    f <- sparsenal(x,y,lambda=c(.2,.1),standardize=std,penalty.factor=pf)
    scale <- if (std) sqrt(colMeans(sweep(x,2,colMeans(x))^2)) else rep(1,4)
    effective_pf <- c(0,.75,2.25,Inf)
    for (j in 1:2) {
      expected_loss <- sum((y-f$a0[j]-drop(x%*%f$beta[,j]))^2)/(2*n)
      expected_pen <- f$lambda[j]*sum(effective_pf[1:3]*abs(f$beta[1:3,j]*scale[1:3]))
      expect_equal(f$loss[j],expected_loss,tolerance=1e-12)
      expect_equal(f$penalty_value[j],expected_pen,tolerance=1e-12)
      expect_equal(f$objective[j],expected_loss+expected_pen,tolerance=1e-12)
    }
    expect_equal(f$fit_spec$resolved$penalty.factor,effective_pf)
  }
  D <- fusion_matrix_1d(4)
  g <- sparsenal(x,y,penalty="genlasso",D=D,gamma=.2,lambda=c(3,1))
  for (j in 1:2) {
    expected <- sum((y-drop(x%*%g$beta[,j]))^2)/2+
      g$lambda[j]*(.2*sum(abs(g$beta[,j]))+sum(abs(drop(D%*%g$beta[,j]))))
    expect_equal(g$objective[j],expected,tolerance=1e-10)
  }
  expect_false(g$fit_spec$resolved$standardize)
  expect_false(g$fit_spec$resolved$intercept)
})

test_that("weighted GLM loss, resolved observation settings, and predictions agree", {
  set.seed(8803)
  x <- matrix(rnorm(60*4),60,4); w <- seq(.5,2,length.out=60)
  off <- .2*x[,3]; y <- rpois(60,exp(.2*x[,1]+off))
  f <- sparsenal(x,y,family=poisson(),lambda=c(.05,.01),weights=w,offset=off)
  mu <- predict(f,x,newoffset=off,type="response")
  ww <- w*60/sum(w)
  for (j in 1:2) {
    # Family deviance is an independent R implementation of the native loss.
    expected <- sum(poisson()$dev.resids(y,mu[,j],ww))/(2*60)
    expect_equal(f$loss[j],expected,tolerance=1e-11)
  }
  expect_equal(f$fit_spec$resolved$observation_weights,ww)
  expect_equal(f$fit_spec$resolved$offset,off)
  expect_true(any(grepl("coordinate-descent|active-set-newton",f$diagnostics$solver_route)))
  expect_true(any(f$diagnostics$cd_sweeps>0))
  expect_true(all(f$diagnostics$glm_outer>0))
})

test_that("latent penalties and disjoint list ALO use resolved latent coordinates", {
  set.seed(8804)
  x <- matrix(rnorm(80*4),80,4);y <- x[,1]+rnorm(80)
  groups <- list(1:3,3:4)
  f <- sparsenal(x,y,penalty="sgl",groups=groups,alpha=.3,
    group.weights=c(1,2),lambda=.2)
  latent <- f$gamma[,1]*f$fit_spec$scale[f$colmap+1L]
  expected <- .2*(.3*sum(abs(latent))+.7*(sqrt(sum(latent[1:3]^2))+2*sqrt(sum(latent[4:5]^2))))
  expect_equal(f$penalty_value,expected,tolerance=1e-12)
  expect_equal(f$fit_spec$resolved$group.weights,c(1,2))
  expect_identical(f$fit_spec$resolved$coordinates,"latent-standardized")
  disjoint <- sparsenal(x,y,penalty="sgl",groups=list(1:2,3:4),lambda=.2)
  expect_false(disjoint$overlap)
  expect_true(alo_curve(disjoint,x,y)$reliable)
})

test_that("all scalar penalty diagnostics evaluate the declared objective", {
  set.seed(8805)
  x <- matrix(rnorm(40*3),40,3);y <- .5*x[,1]+rnorm(40)
  for (pen in c("mcp","twin.a","twin.b")) {
    f <- suppressWarnings(do.call(sparsenal,exported_args(c(list(x,y,penalty=pen,lambda=.1),
      if (pen=="mcp") list(gamma=3) else list(tau=.25)))))
    u <- abs(f$beta[,1]*f$fit_spec$scale);t <- .25;l <- .1
    expected <- switch(pen,
      mcp=sum(pmin(u,3*l)*l-pmin(u,3*l)^2/6),
      twin.a=l*sum(ifelse(u<=4*t/3,2*u/t-u^2/t^2,32*t/(27*u))),
      twin.b=l*sum(ifelse(u<1.5*t,2*u/t-u^2/t^2,ifelse(u<=2*t,(u/t-2)^2+.5,.5))))
    expect_equal(f$penalty_value,expected,tolerance=1e-12)
    expect_identical(f$residual_type,"stationarity")
    expect_true(all(is.finite(f$objective)))
    # TWIN runs exact coordinate descent by default (FISTA only as a fallback).
    if (startsWith(pen,"twin")) expect_gt(f$diagnostics$cd_sweeps+f$diagnostics$fista_iterations,0)
  }
})

test_that("adaptive SSL reports the joint target and solves conditional theta", {
  set.seed(8806)
  x <- matrix(rnorm(25*4),25,4);y <- .1*x[,1]+rnorm(25)
  f <- suppressWarnings(sparsenal(x,y,penalty="ssl",lambda1=20,lambda0=40,
    control=list(max_theta_iter=1)))
  b <- f$beta[,1]*f$fit_spec$scale;th <- f$theta[1]
  density <- th*20*exp(-20*abs(b))/2+(1-th)*40*exp(-40*abs(b))/2
  expected <- f$loss+(-sum(log(density))-log(th)-log1p(-th))/25
  expect_equal(f$objective,expected,tolerance=1e-12)
  expect_equal(f$joint_objective,expected,tolerance=1e-12)
  expect_true(f$coefficient_converged)
  expect_true(f$theta_converged)
  expect_true(f$certified)
  expect_identical(f$stopping_reason,"certificate_passed")
  expect_equal(f$diagnostics$theta_updates,1)
  expect_gt(f$diagnostics$theta_inner_iterations,0)
  fixed <- sparsenal(x,y,penalty="ssl",lambda1=20,lambda0=40,theta=.5)
  expect_equal(fixed$diagnostics$theta_updates,0)
  expect_true(fixed$theta_converged)
  expect_equal(fixed$objective,fixed$conditional_objective)
})

test_that("CV stores fold specifications that reproduce independently fitted losses", {
  set.seed(8807)
  x <- matrix(rnorm(45*4),45,4);w <- seq(.4,2,length.out=45)
  off <- .1*x[,2];y <- rpois(45,exp(.2*x[,1]+off));fold <- rep(1:3,15)
  cv <- cv.sparsenal(x,y,family=poisson(),lambda=c(.2,.1),foldid=fold,
    weights=w,offset=off,parallel=FALSE,standardize=FALSE,control=list(max_irls=150))
  d <- sparsenal_diagnostics(cv,folds=TRUE)
  expect_equal(nrow(d),8L)
  expect_setequal(d$sample,c("full","fold-1","fold-2","fold-3"))
  for (k in 1:3) {
    train <- fold!=k
    independent <- sparsenal(x[train,],y[train],family=poisson(),lambda=cv$lambda,
      weights=w[train],offset=off[train],standardize=FALSE,control=list(max_irls=150, fdev=0, devmax=2),dfmax=-1)
    expect_equal(cv$fold_diagnostics$paths[[k]]$objective,independent$objective,tolerance=1e-12)
    expect_equal(cv$fold_diagnostics$specifications[[k]]$resolved$offset,off[train])
    expect_equal(cv$fold_diagnostics$specifications[[k]]$solver_controls$max_irls,150L)
  }
  expect_identical(cv$workflow_spec$requested_method,"exact")
  expect_false(cv$workflow_spec$parallel_used)
})

test_that("sparse storage decisions describe native analysis and lasso workflows", {
  set.seed(8808)
  xs <- Matrix::sparseMatrix(i=1:8,j=1:8,x=seq(.5,1.5,length.out=8))
  y <- rnorm(8);D <- fusion_matrix_1d(8)
  for (pen in c("genlasso","groupfused")) {
    args <- list(x=xs,y=y,penalty=pen,D=D,lambda=.2)
    if (pen=="groupfused") args$d.groups <- 1:7
    fit <- suppressWarnings(do.call(sparsenal,exported_args(args)))
    expect_match(fit$fit_spec$capability$storage,"sparse with")
    # The banded genlasso path is followed by the active-set predictor, which
    # also works on the sparse design; neither route densifies it.
    expect_match(fit$diagnostics$solver_route,"sparse-z|genlasso-predictor|groupfused-face")
    expect_equal(fit$diagnostics$dense_fallback,0)
  }
  f <- sparsenal(xs,y,lambda=.2)
  expect_match(f$fit_spec$capability$storage,"implicit centering")
  expect_match(f$fit_spec$capability$cv_storage,"sparse row folds")
})

test_that("registry family links match actual native fits and independent deviances", {
  set.seed(8809)
  x <- matrix(rnorm(36*3,sd=.2),36,3)
  families <- list(gaussian(),gaussian("log"),gaussian("inverse"),
    binomial(),binomial("probit"),binomial("cloglog"),binomial("log"),
    poisson(),poisson("identity"),poisson("sqrt"),
    Gamma("log"),Gamma("inverse"),Gamma("identity"))
  for (fam in families) {
    y <- switch(fam$family,gaussian=exp(.1*x[,1]+seq(-.2,.2,length.out=36)),
      binomial=rep(c(0,1,0),12),poisson=rep(0:3,9),Gamma=exp(.1*x[,1]+seq(-.2,.2,length.out=36)))
    f <- suppressWarnings(sparsenal(x,y,family=fam,lambda=.1))
    expect_identical(f$fit_spec$family$link,fam$link)
    expect_true(f$fit_spec$capability$fit)
    mu <- predict(f,x,type="response")
    expect_equal(f$deviance,sum(fam$dev.resids(y,drop(mu),rep(1,36))),tolerance=1e-11)
    expect_true(is.finite(f$objective))
    expect_identical(f$certified,f$converged & f$certificate_valid)
  }
})

test_that("inactive CD budgets and native nonconvex policy floors are explicit", {
  set.seed(8811);x <- matrix(rnorm(40*4),40,4);y <- rbinom(40,1,.5)
  expect_warning(f <- sparsenal(x,y,family=binomial(),lambda=.1,
    control=list(max_outer=1)),"inactive under the chosen inner route")
  expect_false(f$fit_spec$solver_control_usage[["max_outer"]])
  m <- suppressWarnings(sparsenal(x,rnorm(40),penalty="mcp",lambda=.1,
    control=list(max_outer=1)))
  expect_equal(m$fit_spec$solver_controls$max_outer,5000L)
  expect_equal(m$fit_spec$requested$control$max_outer,1L)
  expect_equal(m$fit_spec$solver_controls$sigma_max,.35*3)
})
test_that("print and summary methods are registered for namespace consumers", {
  methods <- list(c("print","sparsenal"),c("print","cv.sparsenal"),
    c("print","sparsenal_psi"),c("summary","sparsenal"),
    c("summary","sparsenal_psi"))
  for (method in methods) {
    registered <- getS3method(method[1],method[2],envir=baseenv(),optional=TRUE)
    expect_identical(registered,get(paste(method,collapse="."),
      envir=asNamespace("sparsenal")),info=paste(method,collapse="."))
  }
})

test_that("capabilities list the multi-response Gaussian model", {
  mg <- sparsenal_capabilities(family = "mgaussian")
  expect_equal(nrow(mg), 17L * 2L * 3L)
  ok <- subset(mg, fit)
  # "sgl" (and its alias "group") name the same row-wise group lasso
  expect_setequal(paste(ok$penalty, ok$engine, ok$design),
                  c("lasso cpp dense", "lasso cpp sparse", "sgl cpp dense", "sgl cpp sparse"))
  expect_true(all(ok$cv & ok$predict & ok$intercept & ok$penalty_factor))
  expect_false(any(mg$alo | mg$split | mg$polyhedral | mg$observation_options))
  expect_true(all(ok$observation_weights & !ok$offset))
  expect_true(all(mg$link == "identity" & mg$residual_type == "optimality"))
  both <- sparsenal_capabilities(family = c("cox", "mgaussian"), penalty = "lasso")
  expect_setequal(unique(both$family), c("cox", "mgaussian"))
  gm <- sparsenal_capabilities(family = c("gaussian", "mgaussian"), penalty = "lasso", engine = "cpp", design = "dense")
  expect_setequal(gm$family, c("gaussian", "mgaussian"))
  expect_error(sparsenal_capabilities(family = "nonesuch"), "Unknown family")
})

test_that("diagnostics and infer() for Cox and multi-response Gaussian fits", {
  skip_if_not_installed("survival")
  set.seed(20261563L)
  n <- 120; p <- 6; x <- matrix(rnorm(n * p), n, p)
  ys <- survival::Surv(rexp(n, exp(0.7 * x[, 1])), rbinom(n, 1, 0.75))
  Y <- cbind(x[, 1] + rnorm(n), x[, 2] + rnorm(n))
  for (pen in c("lasso", "mcp", "twin.b")) {
    cf <- sparsenal(x, ys, family = "cox", ties = "breslow", penalty = pen, nlambda = 12)
    dg <- sparsenal_diagnostics(cf)
    expect_equal(nrow(dg), length(cf$lambda))
    expect_equal(dg$residual, cf$kkt)
    expect_equal(dg$certified, cf$certified)
    expect_equal(dg$objective, cf$objective)
    expect_true(all(is.na(dg$loss) & is.na(dg$penalty)))
    expect_identical(unique(dg$residual_type), if (pen == "lasso") "optimality" else "stationarity")
    expect_equal(if (pen == "lasso") dg$relative_gap else dg$relative_local_gap,
                 if (pen == "lasso") cf$gap else cf$local_gap)
    expect_equal(dg$curvature_refreshes, cf$refresh)
    expect_error(infer(cf, x, ys), "not available for family = 'cox'")
  }
  cvc <- cv.sparsenal(x, ys, family = "cox", ties = "breslow", nlambda = 12, nfolds = 4)
  expect_equal(nrow(sparsenal_diagnostics(cvc)), length(cvc$lambda))
  dgf <- sparsenal_diagnostics(cvc, folds = TRUE)
  expect_equal(unique(dgf$sample), c("full", paste0("fold-", 1:4)))
  expect_equal(dgf$eligible, rep(cvc$eligible, 5))
  expect_identical(matrix(dgf$certified[dgf$sample != "full"], ncol = 4),
                   cvc$fold_diagnostics$certified)
  expect_error(infer(cvc, x, ys), "not available for family = 'cox'")
  mf <- sparsenal(x, Y, family = "mgaussian", nlambda = 12)
  dm <- sparsenal_diagnostics(mf)
  expect_equal(dm$residual, mf$kkt)
  expect_equal(dm$relative_gap, mf$gap)
  expect_true(all(dm$residual_type == "optimality"))
  expect_error(infer(mf, x, Y), "not available for family = 'mgaussian'")
  cvm <- cv.sparsenal(x, Y, family = "mgaussian", nlambda = 12, nfolds = 4)
  expect_equal(nrow(sparsenal_diagnostics(cvm)), length(cvm$lambda))
  expect_error(infer(cvm, x, Y), "not available for family = 'mgaussian'")
})

test_that("the mgaussian capability rows match the fitting function", {
  set.seed(20261972L)
  x <- matrix(rnorm(240), 40, 6); Y <- cbind(x[, 1] + rnorm(40), x[, 2] + rnorm(40))
  cap <- sparsenal_capabilities(family = "mgaussian", engine = "cpp", design = "dense")
  for (pen in c("lasso", "sgl", "group", "mcp", "twin.b", "groupmcp")) {
    key <- if (pen == "group") "sgl" else pen
    row <- cap[cap$penalty == key, ]
    fits <- !inherits(try(sparsenal(x, Y, family = "mgaussian", penalty = pen, nlambda = 5), silent = TRUE), "try-error")
    expect_identical(fits, row$fit, info = pen)
  }
  expect_equal(sparsenal(x, Y, family = "mgaussian", penalty = "sgl", nlambda = 5)$beta,
               sparsenal(x, Y, family = "mgaussian", nlambda = 5)$beta)
})
