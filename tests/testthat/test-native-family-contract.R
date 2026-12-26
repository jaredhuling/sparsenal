test_that("all native stats families retain their callback contract", {
  links <- list(gaussian=c("identity","log","inverse"),
    binomial=c("logit","probit","cloglog","log"),
    poisson=c("log","identity","sqrt"), Gamma=c("log","inverse","identity"))
  for (nm in names(links)) for (link in links[[nm]]) {
    constructor <- get(nm, asNamespace("stats"))
    for (family in list(constructor(link), constructor(link))) {
      spec <- sparsenal:::glm_family_spec(family)
      expect_false(spec$fallback)
      expect_equal(spec$code, unname(sparsenal:::.glm_family_codes[paste(nm,link,sep=".")]))
    }
  }
  for (nm in names(links)) {
    expect_identical(sparsenal:::glm_family_spec(nm)$code,
                     sparsenal:::glm_family_spec(get(nm,asNamespace("stats")))$code)
  }
  family <- gaussian()
  environment(family$dev.resids) <- new.env(parent=environment(family$dev.resids))
  expect_false(sparsenal:::glm_family_spec(family)$fallback)
})

test_that("altered mathematical callbacks fail before fitting or certification", {
  x <- matrix(seq_len(24)/24,8,3); y <- seq_len(8)/8
  for (callback in c("dev.resids","variance","linkfun","linkinv","mu.eta",
                     "validmu","valideta")) {
    family <- gaussian()
    body(family[[callback]]) <- quote(NULL)
    expect_error(sparsenal(x,y,family=family,lambda=.1),
                 paste0("Modified family callback.*",callback))
    expect_error(sparsenal_capabilities(family=family),"Modified family callback")
  }
  family <- gaussian()
  family$dev.resids <- function(y,mu,wt) 2*wt*(y-mu)^2
  expect_error(cv.sparsenal(x,y,family=family,lambda=.1,nfolds=3),
               "Modified family callback.*dev.resids")
  expect_error(sparsenal(x,y,family=family,penalty="genlasso",
                         D=fusion_matrix_1d(3),lambda=1),"Modified family callback")
  expect_error(sparsenal(x,y,family=family,control = list(engine="r"),lambda=.1),
               "Modified family callback")
})

test_that("identical callback bodies cannot conceal changed captured bindings", {
  family <- gaussian()
  environment(family$dev.resids) <- list2env(list(`*`=function(a,b) 2*a*b),
    parent=environment(family$dev.resids))
  expect_error(sparsenal:::glm_family_spec(family),"Modified family callback.*dev.resids")
  family <- poisson()
  environment(family$linkinv) <- list2env(list(.Machine=list(double.eps=.5)),
    parent=environment(family$linkinv))
  expect_error(sparsenal:::glm_family_spec(family),"Modified family callback.*linkinv")
})
