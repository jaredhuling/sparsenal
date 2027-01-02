## Submission

This is a first submission.

## Local checks on the source archive

* Ubuntu 24.04.5 (arm64), R 4.6.2, GCC 13.3, `R CMD check --as-cran --no-manual`.
  There were no errors or warnings and one NOTE. The flags
  `-mbranch-protection=standard` and `-mno-omit-leaf-frame-pointer`
  are in `CXX17FLAGS` in the system file `/etc/R/Makeconf`.
* macOS 15.7.3 (arm64), R 4.5.1, Apple clang, `R CMD check --as-cran --no-tests`.
  There were no errors, warnings or notes. This check included the PDF and HTML
  manuals. We ran the test suite separately in a single process on the installed
  package. There were no failures. Eight tests were skipped, including six that
  request an additional process.

Both checks used the same archive. Checks requiring an internet connection were
disabled.

## Notes for the reviewer

The package uses Eigen templates in the C++ solvers. On the Ubuntu system,
installation with a single compilation process took 511 seconds. The peak
resident memory reported by GNU time during the check was 4.6 GiB.
The longer tests use `testthat::skip_on_cran()`.
