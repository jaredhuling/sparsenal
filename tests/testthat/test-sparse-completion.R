test_that("bounded sparse lasso retains boundary normals and analytic solutions", {
  X <- Matrix::Matrix(matrix(c(-1,0,1),3,1),sparse=TRUE)
  cases <- list(list(fam=binomial("log"),y=c(0,1,1),
                    beta=.5*log(1+2/1.03),direction=-1),
                list(fam=poisson("identity"),y=c(0,0,5),beta=5/(3*1.01),direction=1),
                list(fam=poisson("sqrt"),y=c(0,0,5),
                     beta=(sqrt(.003^2+4)-.003)/2,direction=1))
  for(cs in cases) for(sieve in c(FALSE,TRUE)) {
    f <- sparsenal(X,cs$y,family=cs$fam,lambda=.01,standardize=FALSE,
                   control = list(sieve=sieve),tol=1e-8)
    expect_true(all(f$certified))
    expect_equal(f$solver_route,"domain-admm")
    expect_equal(as.numeric(f$beta),cs$beta,tolerance=1e-6)
    expect_equal(f$a0,cs$direction*cs$beta,tolerance=1e-6)
    expect_match(f$fit_spec$capability$storage,"sparse with implicit")
    e<-predict(f,X,type="link")
    expect_true(all(cs$fam$valideta(as.numeric(e))))
  }
})

test_that("sparse generalized MCP satisfies an independent fusion graph certificate", {
  set.seed(10091007);n<-96;p<-8
  X<-rbind(Matrix::Diagonal(p),Matrix::Diagonal(p),Matrix::rsparsematrix(n-2*p,p,.035))
  X<-methods::as(X,"dgCMatrix");D<-fusion_matrix_1d(p)
  w<-runif(n,.4,2);w[1:2]<-0;off<-runif(n,-.05,.05)
  for(family in list(gaussian(),binomial(),poisson(),Gamma("log"))) {
    y<-switch(family$family,gaussian=as.numeric(X%*%rep(c(.7,-.5),each=4))+rnorm(n,.0,.2),
      binomial=rbinom(n,1,.6),poisson=rpois(n,1.5),Gamma=rgamma(n,3,2))
    extra<-if(family$family=="gaussian")list()else list(weights=w,offset=off)
    args<-c(list(y=y,D=D,penalty="genmcp",family=family,lambda=c(5,2,1),gamma=3),extra)
    a<-do.call(sparsenal,c(list(x=as.matrix(X)),args))
    b<-do.call(sparsenal,c(list(x=X),args))
    expect_true(all(a$certified,b$certified))
    expect_equal(predict(b,X,type="link"),predict(a,X,type="link"),tolerance=1e-5)
    expect_equal(b$diagnostics$objective,a$diagnostics$objective,tolerance=1e-6)
    expect_match(b$fit_spec$capability$storage,"sparse with")
    e<-as.matrix(X%*%b$beta)
    if(family$family!="gaussian")e<-sweep(e,2,b$a0,"+")+off
    # n_X, the mean squared column norm (prior-weighted and centered for GLMs).
    Xd<-as.matrix(X);mass<-if(family$family=="gaussian")sum(Xd^2)/p else
      sum(colSums(w*Xd^2)-colSums(w*Xd)^2/sum(w))/p
    for(j in seq_along(b$lambda)) {
      mu<-family$linkinv(e[,j])
      score<-if(family$family=="gaussian")mu-y else
        w*(mu-y)*family$mu.eta(e[,j])/family$variance(mu)
      grad<-as.numeric(Matrix::crossprod(X,score))
      z<-as.numeric(-solve(as.matrix(Matrix::tcrossprod(D)),as.numeric(D%*%grad)))
      db<-as.numeric(D%*%b$beta[,j]);active<-abs(db)>1e-6
      target<-sign(db)*pmax(b$lambda[j]-mass*abs(db)/3,0)
      error<-max(abs(grad+as.numeric(Matrix::crossprod(D,z))),
        abs(z[active]-target[active]),pmax(abs(z[!active])-b$lambda[j],0),
        if(family$family=="gaussian")0 else abs(sum(score)))
      expect_lte(error/(1+max(abs(b$beta[,j]))+max(abs(grad))+b$lambda[j]),2e-6)
    }
  }
})

test_that("sparse ALO matches active leverage and preserves structured geometry", {
  set.seed(10091008);n<-80;p<-8;X<-Matrix::rsparsematrix(n,p,.2)
  y<-as.numeric(X%*%c(2,-1.5,rep(0,p-2)))+rnorm(n)
  for(penalty in c("lasso","genlasso","sgl","groupfused")) {
    args<-switch(penalty,lasso=list(lambda=.12),
      genlasso=list(D=fusion_matrix_1d(p),lambda=1),
      sgl=list(groups=rep(1:4,each=2),lambda=.12,alpha=.3),
      groupfused=list(D=fusion_matrix_1d(p),d.groups=rep(1:3,length.out=p-1),lambda=1))
    f<-do.call(sparsenal,c(list(x=X,y=y,penalty=penalty),args))
    a<-alo_curve(f,as.matrix(X),y);b<-alo_curve(f,X,y)
    expect_equal(b$cvm,a$cvm,tolerance=1e-10)
    expect_equal(b$max_Hii,a$max_Hii,tolerance=1e-10)
    expect_identical(b$reliable,a$reliable)
    if(penalty=="lasso") {
      S<-which(abs(f$beta[,1])>1e-8);Z<-cbind(1,as.matrix(X[,S,drop=FALSE]))
      h<-rowSums((Z%*%solve(crossprod(Z)))*Z)
      expect_equal(b$H[,1],h,tolerance=1e-10)
    }
  }
})

test_that("sparse inference preserves targets and uncertainty", {
  set.seed(10091009);n<-70;p<-8;X<-Matrix::rsparsematrix(n,p,.2)
  y<-as.numeric(X%*%c(2,-1.5,rep(0,p-2)))+rnorm(n)
  a<-lasso_infer(as.matrix(X),y,.1,sigma=1);b<-lasso_infer(X,y,.1,sigma=1)
  expect_identical(b$active,a$active);expect_equal(b$table,a$table,tolerance=1e-6)
  a<-genlasso_infer(as.matrix(X),y,fusion_matrix_1d(p),lambda=1,sigma=1,which=1:3)
  b<-genlasso_infer(X,y,fusion_matrix_1d(p),lambda=1,sigma=1,which=1:3)
  expect_identical(b$boundary,a$boundary);expect_equal(b$table,a$table,tolerance=1e-6)
  for(family in c("gaussian","poisson","gamma","binomial")) {
    yy<-switch(family,gaussian=y,poisson=rpois(n,2),gamma=rgamma(n,4),binomial=rbinom(n,1,.5))
    a<-split_infer(as.matrix(X),yy,family=family,active=1:2,sigma=1,shape=4,seed=271)
    b<-split_infer(X,yy,family=family,active=1:2,sigma=1,shape=4,seed=271)
    expect_equal(b$table,a$table,tolerance=1e-10)
  }
})

test_that("empty sparse-group systems solve the identity without losing the certificate", {
  set.seed(10091015);n<-220;p<-12
  X<-Matrix::rsparsematrix(n,p,.12);y<-as.numeric(X[,1])*2+rnorm(n)
  for(x in list(as.matrix(X),X)) {
    f<-sparsenal(x,y,penalty="sgl",groups=rep(1:6,each=2),alpha=.5,
                 lambda=c(100,.03),control = list(sieve=FALSE))
    expect_true(all(f$certified))
    expect_equal(as.numeric(f$beta[,1]),rep(0,p))
    expect_equal(f$a0[1],mean(y),tolerance=1e-12)
    expect_equal(f$objective[1],mean((y-mean(y))^2)/2,tolerance=1e-12)
    expect_gt(f$diagnostics$sgl_identity_system[1],0)
    expect_true(any(abs(f$beta[,2])>0))
  }
})

test_that("bounded CSC workflows honor weights offsets scales and fold preprocessing", {
  set.seed(10091002);n<-72;p<-6
  X<-Matrix::rsparsematrix(n,p,.15);X[,1]<-1
  w<-runif(n,.3,2);w[1:3]<-0;off<-runif(n,-.05,.05)
  fold<-rep(1:3,length.out=n)
  for(fam in list(binomial("log"),poisson("identity"),poisson("sqrt"))) {
    y<-if(fam$family=="binomial")rbinom(n,1,.6)else rpois(n,1.5)
    for(std in c(FALSE,TRUE)) {
      a<-sparsenal(as.matrix(X),y,family=fam,weights=w,offset=off,
                   lambda=c(.2,.08),standardize=std,control = list(sieve=FALSE))
      b<-sparsenal(X,y,family=fam,weights=w,offset=off,
                   lambda=c(.2,.08),standardize=std,control = list(sieve=FALSE))
      expect_true(all(a$certified,b$certified))
      expect_equal(b$beta,a$beta,tolerance=1e-5)
      expect_equal(b$a0,a$a0,tolerance=1e-5)
      expect_equal(b$diagnostics$objective,a$diagnostics$objective,tolerance=1e-7)
    }
    # At lambda 0.08 one held-out mean leaves the mean
    # space for binomial("log") (1.03) and poisson("identity") (-0.28); that
    # lambda has no defined held-out loss (cvm NA, one warning) and is not
    # eligible; the other lambda, and both for poisson("sqrt"), are
    cvcall<-function() cv.sparsenal(X,y,family=fam,weights=w,offset=off,lambda=c(.2,.08),
                                    foldid=fold,control = list(sieve=TRUE))
    if(fam$link=="sqrt") cv<-cvcall() else expect_warning(cv<-cvcall(),"undefined held-out loss")
    # every fold fit is certified at both lambdas (the exclusion comes from the
    # held-out means, not from the solves)
    expect_true(all(cv$fold_diagnostics$certified))
    expect_identical(cv$eligible,is.finite(cv$cvm))
    expect_true(cv$eligible[1])
    expect_identical(cv$eligible[2],fam$link=="sqrt")
    expect_match(cv$sparsenal.fit$fit_spec$capability$cv_storage,"sparse row folds")
    expect_true(all(is.finite(predict(cv,X,type="response",offset=off))))
  }
})
