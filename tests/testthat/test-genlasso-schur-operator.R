.schur_csc <- function(x)as(as(Matrix::Matrix(x,sparse=TRUE),'generalMatrix'),'CsparseMatrix')

test_that('Schur products preserve both regularized blocks and the coefficient Jacobian', {
  set.seed(13130301);p <- 24L;n <- 10L
  operators <- list(chain=diff(diag(p)),cycle=rbind(diff(diag(p)),c(1,rep(0,p-2),-1)),
    star=cbind(-1,diag(p-1)),redundant=rbind(diff(diag(p)),diff(diag(p)),rep(0,p)),
    trend=diff(diag(p),differences=2),weak=diff(diag(p))*1e-5,empty=matrix(0,0,p))
  for(C in operators)for(sigma in c(.01,1,100))for(mask in c('full','partial','zero'))for(pc in c(FALSE,TRUE)) {
    A <- matrix(rnorm(n*p)/sqrt(p),n,p)
    P <- switch(mask,full=rep(1,p),partial=as.numeric(seq_len(p)%%3!=0),zero=rep(0,p))
    s <- P*rnorm(p);gy <- rnorm(n)+as.numeric(sigma*A%*%s);gz <- as.numeric(sigma*C%*%s)
    nf <- nrow(C);epsilon <- if(nf)1e-9*max(1,diag(sigma*C%*%(P*t(C))))else 0
    H <- rbind(cbind(diag(n)+sigma*A%*%(P*t(A)),sigma*A%*%(P*t(C))),
      cbind(sigma*C%*%(P*t(A)),sigma*C%*%(P*t(C))+diag(epsilon,nf)))
    z <- genlasso_schur_probe_cpp(A,.schur_csc(C),P,gy,gz,sigma,pc)
    expect_true(z$accepted);expect_lte(abs(z$epsilon-epsilon),1e-14)
    direction <- c(z$dy,z$dz);residual <- as.numeric(H%*%direction-c(gy,gz))
    expect_lte(sqrt(sum(residual[seq_len(n)]^2))/(1+sqrt(sum(gy^2))),5.1e-9)
    expect_lte(sqrt(sum(residual[n+seq_len(nf)]^2))/(1+sqrt(sum(gz^2))),5.1e-9)
    truth <- solve(H,c(gy,gz))
    expect_lt(max(abs(direction-truth))/max(1,max(abs(truth))),5e-6)
    expect_lte(z$iterations,100)
  }
  invalid <- genlasso_schur_probe_cpp(A,.schur_csc(C),rep(.5,p),gy,gz,1)
  expect_false(invalid$valid);expect_match(invalid$reason,'zero/one')
})

test_that('Schur products retain arbitrary edge null-space gradients', {
  set.seed(13130302);p <- 18L;n <- 8L
  C <- rbind(diff(diag(p)),diff(diag(p)),rep(0,p));nf <- nrow(C)
  A <- matrix(rnorm(n*p)/sqrt(p),n,p);P <- rep(0,p)
  gy <- rnorm(n);gz <- rnorm(nf)
  z <- genlasso_schur_probe_cpp(A,.schur_csc(C),P,gy,gz,1)
  expect_true(z$accepted);expect_equal(z$dy,gy,tolerance=1e-12)
  expect_equal(z$dz,gz/1e-9,tolerance=1e-12)
  expect_gt(abs(tail(z$dz,1)),1e6)
})

test_that('graph preconditioning uses exactly the unpinned active kernel, including cycles', {
  set.seed(13130304);p <- 28L;n <- 16L
  chain <- diff(diag(p));A <- matrix(rnorm(n*p)/sqrt(p),n,p)
  operators <- list(chain=chain,cycle=rbind(chain,c(1,rep(0,p-2),-1)),
    parallel=rbind(chain,chain[1:3,,drop=FALSE],rep(0,p)),
    disconnected=chain[-c(7L,18L),,drop=FALSE],star=cbind(-1,diag(p-1)),
    few=chain[1:3,,drop=FALSE],empty=matrix(0,0,p),
    unequal={C<-chain;C[1,1]<-2;C},trend=diff(diag(p),differences=2))
  for(name in names(operators))for(mask in c('full','pin','subset','zero')) {
    C <- operators[[name]];C <- seq(.6,1.4,length.out=nrow(C))*C
    P <- switch(mask,full=rep(1,p),pin=as.numeric(seq_len(p)!=11L),
      subset=as.numeric(seq_len(p)%%4!=0),zero=rep(0,p))
    s <- P*rnorm(p);gy <- rnorm(n)+as.numeric(A%*%s);gz <- as.numeric(C%*%s)
    z <- genlasso_schur_probe_cpp(A,.schur_csc(C),P,gy,gz,1,TRUE)
    expect_true(z$accepted)
    if(name %in% c('unequal','trend'))expect_false(z$basis_valid)
    else {
      active <- which(P!=0)
      if(length(active)) {
        R <- C[,active,drop=FALSE]
        if(nrow(R)) {
          decomp <- svd(R,nu=0,nv=length(active))
          rank <- sum(decomp$d>1e-9*max(1,decomp$d));c <- length(active)-rank
          N <- if(c)decomp$v[,rank+seq_len(c),drop=FALSE]else matrix(0,length(active),0)
        } else {c<-length(active);N<-diag(c)}
        expected <- if(c)tcrossprod(A[,active,drop=FALSE]%*%N)else matrix(0,n,n)
      } else {c<-0L;expected<-matrix(0,n,n)}
      expect_equal(z$basis_components,c)
      expect_true(z$basis_valid)
      expect_lt(max(abs(z$basis_gram-expected)),1e-10)
    }
  }
})

test_that('pure genlasso uses the derivative of the identity even at zero coefficients', {
  # Graph rows in a wide design now take the z-form (ssnal_engine_genlasso.h);
  # switch it off to exercise the y-form route this test is about.
  old_env <- Sys.getenv("SSNAL_WIDE_ZFORM", unset = NA)
  Sys.setenv(SSNAL_WIDE_ZFORM = "0")
  on.exit(if (is.na(old_env)) Sys.unsetenv("SSNAL_WIDE_ZFORM") else Sys.setenv(SSNAL_WIDE_ZFORM = old_env))
  soft <- function(q,t)sign(q)*pmax(0,abs(q)-t)
  for(threshold in c(0,.5)) {
    q <- c(-.8,-.3,0,.3,.8);h <- 1e-6
    derivative <- (soft(q+h,threshold)-soft(q-h,threshold))/(2*h)
    z <- genlasso_soft_jacobian_probe_cpp(q,threshold)
    expect_true(z$valid);expect_lt(max(abs(z$jacobian-derivative)),1e-9)
  }
  set.seed(13130305);n <- 36L;p <- 72L
  A <- matrix(rnorm(n*p),n,p);A[,1] <- 0;b <- rnorm(n)
  D <- fusion_matrix_1d(p)
  z <- genlasso_solve_one_probe_cpp(A,b,D,2,0,1e-7,200L,100L)
  expect_lt(z$kkt,1e-7)
  expect_equal(sum(z$diagnostics$genlasso_component_active_skipped),0)
  expect_gt(sum(z$diagnostics$genlasso_component_accepted),0)
  # Native zero-penalty limit: public lambda validation remains strictly positive.
  z <- genlasso_solve_one_probe_cpp(A,b,D,0,0,1e-9,200L,100L)
  truth <- as.numeric(t(A)%*%solve(tcrossprod(A),b))
  expect_lt(z$kkt,1e-9);expect_lt(max(abs(z$beta-truth)),1e-6)
  expect_equal(z$dual,rep(0,p+nrow(D)))
})

test_that('implicit wide CSC GLMs certify weighted original objectives and every dual row', {
  set.seed(13130303);n <- 44L;p <- 88L
  X <- .schur_csc(Matrix::rsparsematrix(n,p,.12));X[,1] <- 0;X[,2] <- 1
  D <- .schur_csc(rbind(fusion_matrix_1d(p),fusion_matrix_1d(p)[seq(1,p-1,by=3),,drop=FALSE]))
  w <- runif(n,.5,1.5);w[1] <- 0;off <- .1*sin(seq_len(n))
  soft <- function(x,t)sign(x)*pmax(0,abs(x)-t)
  for(fam in list(binomial(),poisson()))for(gamma in c(0,.4)) {
    eta <- .2+as.numeric(X[,3:4]%*%c(.3,-.2))+off
    y <- if(fam$family=='binomial')rbinom(n,1,plogis(eta))else rpois(n,exp(eta))
    spec <- glm_family_spec(fam);lambda <- 2
    z <- sparse_glm_genlasso_path_cpp(X,y,w,off,spec$code,spec$theta,spec$var_power,
      D,lambda,gamma,1,1e-7,200L,200L,100L,TRUE)
    b <- as.numeric(z$beta);z1 <- as.numeric(z$dual[seq_len(p)]);z2 <- as.numeric(tail(z$dual,nrow(D)))
    score <- w*(fam$linkinv(z$a0+as.numeric(X%*%b)+off)-y)
    grad <- as.numeric(crossprod(X,score));Db <- as.numeric(D%*%b)
    certificate <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2)))),abs(sum(score)),
      max(abs(b-soft(b+z1,gamma*lambda))),max(abs(Db-soft(Db+z2,lambda))))/
      (1+max(abs(b))+max(abs(grad))+lambda*(1+gamma))
    # Complementarity gap in objective units, relative to 1 + loss + penalty.
    mu <- fam$linkinv(z$a0+as.numeric(X%*%b)+off)
    z1c <- pmin(pmax(z1,-gamma*lambda),gamma*lambda); z2c <- pmin(pmax(z2,-lambda),lambda)
    pen <- gamma*lambda*sum(abs(b))+lambda*sum(abs(Db))
    gap <- max(0,pen-sum(z1c*b)-sum(z2c*Db))/(1+pen+.5*sum(fam$dev.resids(y,mu,w)))
    certificate <- max(certificate,max(0,abs(z1)-gamma*lambda)/(1+gamma*lambda),
      max(0,abs(z2)-lambda)/(1+lambda),gap)
    expect_lt(certificate,1e-7);expect_lte(abs(z$kkt-certificate),1e-12)
    expect_equal(z$diagnostics$genlasso_schur_operator_attempted,
      z$diagnostics$genlasso_schur_operator_accepted+z$diagnostics$genlasso_schur_factor_failed+
      z$diagnostics$genlasso_schur_cg_exhausted+z$diagnostics$genlasso_schur_guard_failed)
  }
})

test_that('wide operator route above the observation cap declines without a preconditioner', {
  skip_on_cran()
  # n above 1024 puts the n-by-n block over 8 MiB. Chain components exceed n/2
  # and second differences have no graph geometry, so neither problem has a
  # graph preconditioner, and the dense one is over the cap. Unpreconditioned
  # CG previously exhausted at large sigma and nearly every Newton step fell
  # back to projected gradient; such problems now keep the dense y-form route.
  set.seed(13131013);n <- 1100L;p <- 1200L
  A <- matrix(rnorm(n*p),n,p)/sqrt(n);b <- as.numeric(A%*%rnorm(p))+rnorm(n)
  for(D in list(fusion_matrix_1d(p),trendfilter_matrix(p,2L))) {
    z <- genlasso_solve_one_probe_cpp(A,b,.schur_csc(D),.05,.1,1e-7,30L,100L)
    expect_lt(z$kkt,1e-7)
    expect_equal(z$diagnostics$genlasso_gradient_fallback,0)
    expect_equal(z$diagnostics$genlasso_schur_cg_exhausted,0)
    expect_equal(z$diagnostics$genlasso_schur_operator_attempted,0)
  }
})
