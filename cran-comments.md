## Submission

This is a new submission.

## Test environments

* macOS (arm64), R 4.5.1, Apple clang
* Ubuntu 24.04, R 4.6.2, GCC 13.3 (`R CMD check --as-cran`)
* GitHub Actions: macOS, Windows and Ubuntu with R release, and Ubuntu with R devel and R oldrel

## R CMD check results

0 errors, 0 warnings, 2 notes on Ubuntu 24.04:

* New submission.
* Compilation used the non-portable flags `-mbranch-protection=standard` and `-mno-omit-leaf-frame-pointer`. They are
  set by the Ubuntu build of R, not by the package.

## Notes for the reviewer

* The package has a large amount of C++ code that uses Eigen templates. With GCC and the flag `-g`, the compilation of the
  largest files needs up to about 4.5 GB of memory each, and the installed library is larger than 5 MB.
* Slow tests are skipped on CRAN with `testthat::skip_on_cran()`.
