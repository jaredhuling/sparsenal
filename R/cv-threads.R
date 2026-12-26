# Parallel cross-validation folds by threads. R itself is single
# threaded, so the folds' R code runs serially and only their native engine
# calls run concurrently, on threads of this process (no fork, no copy of the
# session). A batch of folds is fitted in rounds:
#
#   1. each pending fold's fit runs from its start, replaying the native
#      results computed for it in earlier rounds (each checked to be the same
#      call with identical arguments), up to its first native call that has no
#      result yet; that call is recorded and the fit is abandoned;
#   2. the recorded calls run together on worker threads
#      (cv_thread_batch_cpp, src/utilities.cpp);
#   3. repeat until every fold's fit completes without a new call.
#
# The native code is deterministic and the R code uses no random numbers, so
# each fold returns exactly the serial result. Only the entry points of
# cv_thread_entries_cpp() run on threads (the Gaussian lasso paths on dense
# and sparse designs, and the GLM lasso sieving path and its certificate on
# dense and sparse designs); any other native call
# runs in place. A call whose arguments differ from the recorded ones, or a job
# that fails on a worker, makes the fold continue serially. Warnings and
# messages of abandoned attempts are dropped; those of the completing attempt
# are signalled after the batch, in fold order.

.cvt <- new.env(parent = emptyenv())

# Called by .solver_call and the GLM certificate for every native entry.
.cv_native <- function(entry, fun, args) {
  st <- .cvt$current
  if (is.null(st) || st$serial || !entry %in% .cvt$entries) return(do.call(fun, args))
  args <- .cv_full_args(fun, args)
  k <- st$used + 1L
  if (k <= length(st$results)) {
    rec <- st$results[[k]]
    if (identical(rec$entry, entry) && identical(rec$args, args) && !is.null(rec$value)) {
      st$used <- k
      return(rec$value)
    }
    st$serial <- TRUE
    return(do.call(fun, args))
  }
  st$captured <- list(entry = entry, args = args)
  stop(structure(class = c("sparsenal_cv_capture", "condition"),
                 list(message = "native call recorded for a worker thread", call = NULL)))
}

# The complete named argument list, with the wrapper's defaults filled in.
.cv_full_args <- function(fun, args) {
  f <- formals(fun)
  for (nm in setdiff(names(f), names(args)))
    args[nm] <- list(eval(f[[nm]], envir = environment(fun)))
  args[names(f)]
}

# Validate the threads argument: "auto" or a positive integer.
.cv_threads_check <- function(threads) {
  if (is.null(threads)) return(1L)
  if (identical(threads, "auto")) return("auto")
  if (length(threads) != 1L || !is.numeric(threads) || is.na(threads) || threads < 1 ||
      threads != floor(threads))
    stop("threads must be \"auto\" or a positive integer.", call. = FALSE)
  as.integer(threads)
}

# Minimum n_train * p for "auto" to use threads. Below it, replaying a fold's
# R preprocessing in each round costs about what the threads save
# (measured: below 5000, 4 threads ran 0.80 to 1.04 times the serial speed on
# binomial, Poisson and Gaussian designs; from 5400 up, 1.09 to 1.89 times).
.cv_threads_auto_min_size <- 5000

# At most 2 under R CMD check's core limit.
.cv_check_limit <- function(n) {
  lim <- Sys.getenv("_R_CHECK_LIMIT_CORES_", "")
  if (nzchar(lim) && !identical(tolower(lim), "false")) min(n, 2L) else n
}

# Processes for the folds with parallel = TRUE: all cores but one.
.cv_fork_count <- function(nfolds) {
  avail <- tryCatch(parallel::detectCores(), error = function(e) NA_integer_)
  if (is.na(avail) || avail < 1L) avail <- 1L
  as.integer(.cv_check_limit(max(1L, min(nfolds, avail - 1L))))
}

# Threads available to "auto": half the physical cores, at most 4; at most 2
# under R CMD check's core limit, and no more than OMP_THREAD_LIMIT.
.cv_threads_auto_count <- function(nfolds) {
  phys <- tryCatch(parallel::detectCores(logical = FALSE), error = function(e) NA_integer_)
  if (is.na(phys) || phys < 1L) phys <- 1L
  n <- min(nfolds, max(1L, phys %/% 2L), 4L)
  n <- .cv_check_limit(n)
  omp <- suppressWarnings(as.integer(Sys.getenv("OMP_THREAD_LIMIT", "")))
  if (!is.na(omp) && omp >= 1L) n <- min(n, omp)
  as.integer(max(1L, n))
}

# Whether the folds of this fit reach a threaded entry: the dense Gaussian
# lasso path (dual-space route, n_train < 3 p, where the native solve
# dominates), the dense Gaussian sieving path (p > 2 n_train), the sparse
# Gaussian lasso paths (residual coordinate descent with the SSNAL or
# sieving fallback), or the GLM lasso sieving path and its
# certificate on dense or sparse designs.
.cv_threads_route <- function(x, penalty, family, n_train, penalty.factor, sieve) {
  if (!identical(penalty, "lasso")) return(FALSE)
  sparse <- methods::is(x, "sparseMatrix")
  if (!is.matrix(x) && !sparse) return(FALSE)
  p <- ncol(x)
  if (.is_gaussian_identity(family)) {
    if (sparse) return(TRUE)
    sieved <- is.null(penalty.factor) &&
      (isTRUE(sieve) || (identical(sieve, "auto") && p > 2 * n_train))
    return(sieved || (!isTRUE(sieve) && n_train < 3 * p && (p <= 2 * n_train || !is.null(penalty.factor))))
  }
  is.null(penalty.factor) && !isFALSE(sieve)
}

# Memory one threaded fold may hold at its peak, as an upper bound in bytes. With
# n_t training rows, p columns, D = 8 n_t p the
# bytes of a dense training design and G = 8 p^2 those of a Gram matrix, which
# the dense Gaussian path and the certificates form when p <= 3000:
#   - dense Gaussian, adaptive sieving (p > 2 n_t): the design in R and the
#     reduced design of a working set at full size, 2 D, plus the retained
#     covariance block and temporary columns used to complete it;
#   - dense Gaussian, other routes: the design in R, the cached active
#     columns and the certificate's polish columns (each up to D), solver
#     workspace, and the Gram matrix with its factor, 4 D + 2 G;
#   - dense GLM: the design in R, plus the larger of its two rounds, which
#     never run at the same time: the sieving path's reduced design and its
#     weighted copies (AI, Atil, AtilW, each up to D, so 3 D) and the
#     certificate's copy and its polish Atil (2 D); plus the certificate's
#     support columns, 8 n_t min(p, n_t), and temporary cross-products
#     for the restricted Newton system (at most 3000 working columns);
#   - sparse x: with S the bytes of the training rows as a CSC, the subset in
#     R, the native copy and working copies, 4 S, plus 2 G.
# With SSNAL_CV_NATIVE_OVERHEAD=0 every round subsets and standardizes again
# (2 D more; S for a sparse x). The coefficients were set from the measured
# peak resident memory per extra concurrent fold on seven designs (Gaussian
# with and without the Gram matrix, Gaussian sieving, binomial tall and wide,
# sparse Gaussian and binomial), which they bound from above (between 1.1 and
# 11 times; the GLM bound 2.3 to 2.6 times); the earlier factors (2 and 4 designs) were below the measured
# increments, at HEAD as well. The gate keeps threads x this estimate under
# .cv_threads_auto_mem_bytes.
.cv_threads_auto_mem_bytes <- 2^31

.cv_fold_bytes <- function(x, family, n_train, penalty.factor = NULL, sieve = "auto") {
  p <- ncol(x)
  D <- 8 * n_train * p
  G <- if (p <= 3000) 8 * p^2 else 0
  native <- .cv_overhead_native()
  if (methods::is(x, "sparseMatrix")) {
    S <- .cv_fold_design_bytes(x, n_train)
    # A Gaussian fold can retain row-scaled entries for visited columns.
    # Allow for vector growth, the column offsets, candidate indices and
    # the preceding score. A fold contains at most the full input's nnz.
    cd <- if (.is_gaussian_identity(family))
      8 * min(3 * length(x@x), 786432) + 20 * p else 0
    # Wide Gaussian paths can also store an index and cross product
    # per column and up to three candidate indices per training row.
    if (.is_gaussian_identity(family) && p > 2 * n_train)
      cd <- cd + 12 * (p + n_train)
    # GLM folds can also retain three row indices per original column
    # across changes of the working weights and the reduced design.
    if (.family_name(family) %in% c("binomial", "poisson"))
      cd <- cd + 24 * p + 12 * n_train
    return(4 * S + 2 * G + cd + if (native) 0 else S)
  }
  extra <- if (native) 0 else 2 * D
  if (.is_gaussian_identity(family)) {
    sieved <- is.null(penalty.factor) &&
      (isTRUE(sieve) || (identical(sieve, "auto") && p > 2 * n_train))
    if (!sieved) return(4 * D + 2 * G + extra)
    # SieveGram retains one block and completes at most floor(w/3)
    # columns at a time. The column map is indexed by original predictor.
    w <- min(2048, p)
    cache <- if (w >= 16 && n_train >= 64)
      8 * (w^2 + floor(w / 3) * (n_train + w)) + 4 * p else 0
    # Signed Gaussian steps retain a Cholesky factor and may allocate
    # another buffer while growing it, plus a block for refactorization.
    signed <- 0
    if (n_train >= 64 && p > 2 * n_train) {
      k <- min(1024, n_train - 1)
      cap <- max(64, k + floor(k / 4))
      signed <- 8 * (2 * cap^2 + k^2) + 4 * p
    }
    return(2 * D + cache + signed + extra)
  }
  # The restricted Gram shares the existing window buffer. Its largest
  # temporary is the selected design and its symmetric product. A support
  # of 24 or more must cover strictly less than 90% of the working set.
  q <- min(p, 3000)
  block <- if (q >= 27 && .family_name(family) %in% c("binomial", "poisson"))
    8 * q * (n_train + q) else 0
  4 * D + 8 * n_train * min(p, n_train) + block + extra
}

# Bytes of one training-fold design as the native jobs store it.
.cv_fold_design_bytes <- function(x, n_train) {
  if (methods::is(x, "sparseMatrix"))
    return(12 * length(x@x) * n_train / max(1, nrow(x)) + 4 * (ncol(x) + 1))
  8 * n_train * ncol(x)
}

.cv_threads_resolve <- function(threads, x, penalty, family, n_train, nfolds,
                                penalty.factor = NULL, sieve = "auto", parallel = FALSE,
                                mem_bytes = .cv_threads_auto_mem_bytes) {
  if (identical(threads, "auto")) {
    threads <- if (isTRUE(parallel) || is.null(x) ||
                   !.cv_threads_route(x, penalty, family, n_train, penalty.factor, sieve) ||
                   n_train * ncol(x) < .cv_threads_auto_min_size) 1L
               else .cv_threads_auto_count(nfolds)
    # Fewer threads (or none) when the memory the folds may hold at once
    # would exceed mem_bytes (.cv_fold_bytes, .cv_threads_auto_mem_bytes).
    if (threads > 1L) {
      fit <- floor(mem_bytes / .cv_fold_bytes(x, family, n_train, penalty.factor, sieve))
      threads <- as.integer(max(1L, min(threads, fit)))
    }
  }
  # Profiling and diagnostic printing write from the engines through R's
  # console; keep those runs on the main thread.
  if (threads > 1L && any(nzchar(Sys.getenv(c("SSNAL_DIAG", "SSNAL_GLM_PROF", "SSNAL_KERNEL_PROF")))))
    threads <- 1L
  as.integer(threads)
}

# Fit folds 1..K with one_fold(k); identical to lapply(seq_len(K), ...).
.cv_fold_loop <- function(K, one_fold, threads = 1L) {
  if (threads <= 1L) return(lapply(seq_len(K), one_fold))
  .cvt$entries <- cv_thread_entries_cpp()
  out <- vector("list", K)
  stats <- c(rounds = 0L, threaded_calls = 0L, serial_folds = 0L)
  for (batch in split(seq_len(K), ceiling(seq_len(K) / threads))) {
    states <- lapply(batch, function(k) {
      st <- new.env(parent = emptyenv())
      st$results <- list(); st$serial <- FALSE
      st
    })
    names(states) <- batch
    pending <- batch
    conds <- list()
    while (length(pending)) {
      stats[["rounds"]] <- stats[["rounds"]] + 1L
      jobs <- list(); owners <- integer()
      for (k in pending) {
        st <- states[[as.character(k)]]
        st$used <- 0L; st$captured <- NULL
        signalled <- list()
        .cvt$current <- st
        res <- tryCatch(withCallingHandlers(one_fold(k),
            warning = function(w) { signalled[[length(signalled) + 1L]] <<- w; invokeRestart("muffleWarning") },
            message = function(m) { signalled[[length(signalled) + 1L]] <<- m; invokeRestart("muffleMessage") }),
          sparsenal_cv_capture = function(c) NULL,
          finally = .cvt$current <- NULL)
        if (is.null(st$captured)) {
          out[[k]] <- res
          st$fold_x <- NULL; st$fold_std <- NULL   # the fold's design (R/cv-heldout.R)
          conds[[as.character(k)]] <- signalled
          if (st$serial) stats[["serial_folds"]] <- stats[["serial_folds"]] + 1L
        } else {
          jobs[[length(jobs) + 1L]] <- st$captured
          owners <- c(owners, k)
        }
      }
      if (length(jobs)) {
        values <- cv_thread_batch_cpp(jobs, threads)
        stats[["threaded_calls"]] <- stats[["threaded_calls"]] + length(jobs)
        for (i in seq_along(jobs)) {
          st <- states[[as.character(owners[i])]]
          if (is.null(values[[i]])) st$serial <- TRUE   # failed on a worker: rerun in place
          st$results[[length(st$results) + 1L]] <- c(jobs[[i]][c("entry", "args")],
                                                     list(value = values[[i]]))
        }
      }
      pending <- owners
      for (k in pending) if (states[[as.character(k)]]$serial)
        states[[as.character(k)]]$results <- list()
    }
    for (k in batch) for (cnd in conds[[as.character(k)]])
      if (inherits(cnd, "warning")) warning(cnd) else message(cnd)
    rm(states)
  }
  attr(out, "threads") <- c(threads = threads, stats)
  out
}
