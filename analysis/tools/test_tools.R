# Tests for analysis/_common.R, vignettes/_style.R and analysis/tools/lint_prose.R.
# Run from anywhere: Rscript analysis/tools/test_tools.R
library(testthat)
args <- commandArgs(FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)][1])))
repo <- normalizePath(file.path(here, "..", ".."))
source(file.path(repo, "vignettes", "_style.R"))
source(file.path(repo, "analysis", "_common.R"))
source(file.path(here, "lint_prose.R"))

test_that("make_seed is deterministic, argument sensitive, and valid", {
  expect_equal(make_seed("a", 1), make_seed("a", 1))
  expect_false(make_seed("a", 1) == make_seed("a", 2))
  expect_false(make_seed("a", 1) == make_seed("b", 1))
  s <- make_seed("study", 1L, "x")
  expect_type(s, "integer")
  expect_true(s >= 0L && s < .Machine$integer.max)
  expect_true(make_seed("a", 42) != make_seed("a", 43))
  # literal values pin cross-session and cross-platform determinism
  expect_identical(make_seed("a", 1), 633109452L)
  expect_identical(make_seed("study", 2L, "x"), 1040289117L)
})

test_that("style helpers load", {
  expect_true(is.character(sn_palette) && !is.null(names(sn_palette)))
  expect_true(has_pkg("stats"))
  expect_false(has_pkg("notARealPackageXYZ"))
  if (has_pkg("ggplot2")) expect_s3_class(theme_sn(), "theme")
  # has_pkg must not load the namespace
  expect_false("ggplot2" %in% loadedNamespaces() && !has_pkg("ggplot2"))
  old <- has_pkg
  assign("has_pkg", function(pkg) FALSE, envir = globalenv())
  on.exit(assign("has_pkg", old, envir = globalenv()))
  expect_null(theme_sn())
})

test_that("results round trip", {
  root <- file.path(tempdir(), "rt"); dir.create(root)
  write_results(list(a = 1:3), "s1", "r1", root = root, seed_info = make_seed("s1", 1))
  x <- read_results("s1", "r1", root = root)
  expect_equal(x$a, 1:3)
  for (a in c("sparsenal_version", "seed_info", "date", "machine", "sessionInfo"))
    expect_false(is.null(attr(x, a)), info = a)
  expect_equal(attr(x, "sparsenal_version"), as.character(packageVersion("sparsenal")))
  expect_error(read_results("s1", "missing", root = root), "not found")
})

test_that("stale-results", {
  root <- file.path(tempdir(), "stale"); dir.create(root)
  write_results(1, "s", "r", root = root)
  p <- file.path(root, "vignettes", "articles", "results", "s", "r.rds")
  o <- readRDS(p); attr(o, "sparsenal_version") <- "0.0.0"; saveRDS(o, p)
  expect_error(read_results("s", "r", root = root), "different sparsenal version")
  expect_equal(as.vector(read_results("s", "r", check_version = FALSE, root = root)), 1)
})

test_that("lint_prose flags one row per rule and passes clean text", {
  d <- file.path(tempdir(), "lint"); dir.create(d)
  writeLines(c("Package: x", "Suggests: ggplot2, glmnet (>= 4.0)"), file.path(d, "DESCRIPTION"))
  bad <- file.path(d, "bad.Rmd")
  writeLines(c(
    "---", "title: \"T you!\"", "---",
    "A dash \u2014 here.",
    "We tell you the result.",
    "It works!",
    "Then one can proceed.",
    "This is crucial.",
    "<style>", "p { color: red; } you \u2014 !", "</style>",
    "Inline `you \u2014 !` is skipped.",
    "```{r}", "library(ggplot2)", "x <- \"you \u2014 !\"", "```",
    "```{r, eval = has_pkg(\"glmnet\")}", "library(glmnet)", "```",
    "```{r}", "if (has_pkg(\"glmnet\")) {", "  library(glmnet)", "}", "```"
  ), bad)
  r <- lint_prose(bad)
  expect_equal(sort(r$rule), sort(c("dash", "second-person", "exclaim",
                                    "impersonal-one", "banned", "guarded-suggests")))
  expect_equal(nrow(r), 6L)
  good <- file.path(d, "good.Rmd")
  writeLines(c("---", "title: \"Clean\"", "---", "The fit converges.",
               "```{r}", "if (has_pkg(\"ggplot2\")) library(ggplot2)", "```"), good)
  expect_equal(nrow(lint_prose(good)), 0L)
})

lint_text <- function(body, name = "t.Rmd") {
  d <- file.path(tempdir(), "lint2"); dir.create(d, showWarnings = FALSE)
  writeLines(c("Package: x", "Imports: stats", "Suggests: ggplot2, glmnet"),
              file.path(d, "DESCRIPTION"))
  f <- file.path(d, name); writeLines(body, f); lint_prose(f)
}

test_that("math with exclamation marks and not-equal is not flagged", {
  r <- lint_text(c("Inline $n! \\neq 0$ and $a != b$ here.",
                   "$$", "x = n!", "y != z", "$$", "After the block."))
  expect_equal(nrow(r), 0L)
  r2 <- lint_text(c("$$", "n!", "$$", "Real exclaim!"))
  expect_equal(r2$rule, "exclaim"); expect_equal(r2$line, 4L)
})

test_that("a four-backtick fence does not swallow the document", {
  r <- lint_text(c("````markdown", "```{r}", "library(glmnet)", "```", "you!", "````",
                   "We tell you now."))
  expect_equal(r$rule, "second-person"); expect_equal(r$line, 7L)
  r2 <- lint_text(c("~~~", "you!", "~~~", "Done!"))
  expect_equal(r2$line, 4L)
})

test_that("negated guards do not count; pkg:: calls are checked", {
  r <- lint_text(c("```{r}", "if (!has_pkg(\"glmnet\")) {", "  library(glmnet)", "}", "```"))
  expect_equal(r$rule, "guarded-suggests")
  r <- lint_text(c("```{r, eval = !has_pkg(\"glmnet\")}", "library(glmnet)", "```"))
  expect_equal(r$rule, "guarded-suggests")
  r <- lint_text(c("```{r}", "p <- ggplot2::ggplot()", "```"))
  expect_equal(r$rule, "guarded-suggests")
  r <- lint_text(c("```{r}", "if (has_pkg(\"ggplot2\")) {", "  p <- ggplot2::ggplot()", "}",
                   "x <- stats::sd(1:3)", "```"))
  expect_equal(nrow(r), 0L)
  r <- lint_text(c("```{r, eval = has_pkg(\"ggplot2\")}", "p <- ggplot2::ggplot()", "```"))
  expect_equal(nrow(r), 0L)
})

test_that("knitr and rmarkdown need no guard", {
  d <- file.path(tempdir(), "lint3"); dir.create(d, showWarnings = FALSE)
  writeLines(c("Package: x", "Imports: stats",
               "Suggests: knitr, rmarkdown, ggplot2"), file.path(d, "DESCRIPTION"))
  f <- file.path(d, "t.Rmd")
  writeLines(c("```{r}", "knitr::opts_chunk$set(collapse = TRUE)",
               "rmarkdown::html_vignette", "library(knitr)", "```"), f)
  expect_equal(nrow(lint_prose(f)), 0L)
  writeLines(c("```{r}", "knitr::opts_chunk$set(collapse = TRUE)",
               "p <- ggplot2::ggplot()", "```"), f)
  r <- lint_prose(f)
  expect_equal(r$rule, "guarded-suggests"); expect_equal(r$line, 3L)
})

test_that("leverage is flagged only as a verb", {
  expect_equal(nrow(lint_text(c("The leverage of observation i is high.",
                                "High-leverage points are removed."))), 0L)
  expect_equal(lint_text("We leverage the structure.")$rule, "banned")
  expect_equal(lint_text("Leveraging sparsity helps.")$rule, "banned")
})

test_that("source files contain no literal dash characters", {
  for (f in c(file.path(here, "lint_prose.R"), file.path(here, "test_tools.R"),
              file.path(repo, "analysis", "_common.R"), file.path(repo, "vignettes", "_style.R"))) {
    txt <- paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    expect_false(grepl("\u2014|\u2013", txt), info = f)
  }
})
