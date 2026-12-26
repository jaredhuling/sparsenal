test_that('serialized sparse operators work in a fresh package-only session', {
  # Do not ask for dimensions in the child before fitting: that first request
  # could itself initialize the missing Matrix methods and conceal the bug.
  payload <- tempfile(fileext='.rds');script <- tempfile(fileext='.R')
  output <- tempfile(fileext='.rds');log <- tempfile(fileext='.log')
  on.exit(unlink(c(payload,script,output,log)))
  set.seed(261012835);X <- matrix(rnorm(80),20,4)
  saveRDS(list(x=X,y=rnorm(20),D=fusion_matrix_1d(4)),payload)
  writeLines(c("args <- commandArgs(TRUE)",
    ".libPaths(c(args[1],.libPaths()))",
    "library(sparsenal)","d <- readRDS(args[2])",
    "f <- sparsenal(d$x,d$y,penalty='genlasso',D=d$D,gamma=.25,lambda=.5,control=list(sieve=FALSE),tol=1e-7)",
    "saveRDS(list(certified=f$certified,kkt=f$kkt),args[3])"),script)
  lib <- dirname(find.package('sparsenal'))
  status <- system2(file.path(R.home('bin'),'Rscript'),
    c('--vanilla',shQuote(script),shQuote(lib),shQuote(payload),shQuote(output)),stdout=log,stderr=log)
  expect_equal(status,0,info=paste(readLines(log,warn=FALSE),collapse='\n'))
  if(status==0) {
    f <- readRDS(output)
    expect_true(all(f$certified));expect_lte(max(f$kkt),1e-7)
  }
})
