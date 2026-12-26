test_that("the package style repeats the approved vignette style", {
  style_file <- test_path("..", "..", "vignettes", "_style.R")
  skip_if_not(file.exists(style_file), "vignettes/_style.R is not available")
  approved <- new.env()
  sys.source(style_file, envir = approved)
  expect_identical(sparsenal:::.sn_family_colors, approved$sn_family_colors)
  ours <- sparsenal:::.sn_methods
  expect_true(all(ours$key %in% approved$sn_methods$key))
  columns <- c("key", "label", "family", "linetype", "shape", "color")
  expect_identical(ours[, columns], approved$sn_methods[ours$key, columns])
})

test_that("the package theme equals the approved theme", {
  skip_if_not_installed("ggplot2", "3.5.0")
  style_file <- test_path("..", "..", "vignettes", "_style.R")
  skip_if_not(file.exists(style_file), "vignettes/_style.R is not available")
  approved <- new.env()
  sys.source(style_file, envir = approved)
  expect_equal(sparsenal:::.sn_plot_theme(), approved$theme_sn())
})

test_that("every penalty and setting resolves to one label and color", {
  blue <- "#0B5394"; red <- "#B3261E"; teal <- "#18987F"; amber <- "#CB8315"; orchid <- "#C657CD"
  sparse_fit <- function(penalty, alpha = NULL)
    structure(list(penalty = penalty, alpha = alpha, family = "gaussian"), class = "sparsenal")
  fits <- list(
    lasso = list(sparse_fit("lasso"), "Lasso", blue),
    # penalty = "group" is stored as "sgl" with alpha = 0.
    group = list(sparse_fit("sgl", 0), "Group lasso", blue),
    sgl = list(sparse_fit("sgl", 0.5), "Sparse-group lasso", blue),
    sgl_lasso = list(sparse_fit("sgl", 1), "Lasso", blue),
    genlasso = list(sparse_fit("genlasso"), "Generalized lasso", orchid),
    groupfused = list(sparse_fit("groupfused"), "Group fused", orchid),
    mcp = list(sparse_fit("mcp"), "MCP", red),
    groupmcp = list(sparse_fit("groupmcp"), "Group MCP", red),
    genmcp = list(sparse_fit("genmcp"), "Generalized MCP", red),
    groupfusedmcp = list(sparse_fit("groupfusedmcp"), "Group fused MCP", red),
    ssl = list(sparse_fit("ssl"), "Spike-and-slab lasso", amber),
    twin.a = list(sparse_fit("twin.a"), "TWIN", teal),
    twin.b = list(sparse_fit("twin.b"), "TWIN", teal),
    grouptwin.a = list(sparse_fit("grouptwin.a"), "Group TWIN", teal),
    grouptwin.b = list(sparse_fit("grouptwin.b"), "Group TWIN", teal),
    gentwin.a = list(sparse_fit("gentwin.a"), "Generalized TWIN", teal),
    gentwin.b = list(sparse_fit("gentwin.b"), "Generalized TWIN", teal),
    groupfusedtwin.a = list(sparse_fit("groupfusedtwin.a"), "Group fused TWIN", teal),
    groupfusedtwin.b = list(sparse_fit("groupfusedtwin.b"), "Group fused TWIN", teal))
  # Every choice a user has is covered, apart from the "group" alias shown above.
  choices <- eval(formals(sparsenal:::.sparsenal_fit)$penalty)
  covered <- c(vapply(fits, function(z) z[[1L]]$penalty, ""), "group")
  expect_true(all(choices %in% covered))
  for (case in fits) {
    expect_identical(sparsenal:::.sn_method_label(case[[1L]]), case[[2L]])
    expect_identical(sparsenal:::.sn_method_color(case[[1L]]), case[[3L]])
  }
  expect_identical(sparsenal:::.sn_fit_description(fits$group[[1L]]), "Group lasso, gaussian family")
  expect_identical(sparsenal:::.sn_fit_description(list()), "Lasso")
  # Without a registered method, the penalty's own name and gray.
  expect_true(is.na(sparsenal:::.sn_method_label(sparse_fit("unknown"))))
  expect_identical(sparsenal:::.sn_fit_description(sparse_fit("unknown")), "unknown, gaussian family")
  expect_identical(sparsenal:::.sn_method_color(sparse_fit("unknown")), "#767676")

  huber <- function(penalty, class = "sparsenal_robust_fit") structure(list(penalty = penalty), class = class)
  robust <- list(lasso = c("Huber lasso", blue), group = c("Huber group lasso", blue),
    genlasso = c("Huber generalized lasso", orchid), groupfused = c("Huber group fused", orchid),
    mcp = c("Huber MCP", red), genmcp = c("Huber generalized MCP", red),
    groupmcp = c("Huber group MCP", red), groupfusedmcp = c("Huber group fused MCP", red),
    twin.a = c("Huber TWIN", teal), twin.b = c("Huber TWIN", teal),
    gentwin.a = c("Huber generalized TWIN", teal), gentwin.b = c("Huber generalized TWIN", teal),
    grouptwin.a = c("Huber group TWIN", teal), grouptwin.b = c("Huber group TWIN", teal),
    groupfusedtwin.a = c("Huber group fused TWIN", teal),
    groupfusedtwin.b = c("Huber group fused TWIN", teal))
  expect_setequal(names(robust), eval(formals(sparsenal:::.fit_robust_fit)$penalty))
  for (penalty in names(robust)) for (class in c("sparsenal_robust_fit", "sparsenal_robust_cv")) {
    expect_identical(sparsenal:::.sn_method_label(huber(penalty, class)), robust[[penalty]][[1L]])
    expect_identical(sparsenal:::.sn_method_color(huber(penalty, class)), robust[[penalty]][[2L]])
  }
  expect_identical(sparsenal:::.sn_method_title("T", huber("mcp")), "T: Huber MCP")
  expect_identical(sparsenal:::.sn_method_title("T", huber(NULL)), "T")
})

test_that("real fits resolve to the method that was fit", {
  set.seed(11)
  x <- matrix(rnorm(40 * 6), 40, 6)
  y <- x[, 1] - x[, 2] + rnorm(40)
  groups <- rep(1:3, each = 2)
  fit <- function(...) sparsenal(x, y, groups = groups, nlambda = 4, ...)
  expect_identical(sparsenal:::.sn_method_label(fit(penalty = "group")), "Group lasso")
  expect_identical(sparsenal:::.sn_method_label(fit(penalty = "sgl")), "Group lasso")
  expect_identical(sparsenal:::.sn_method_label(fit(penalty = "sgl", alpha = 0.5)), "Sparse-group lasso")
  expect_identical(sparsenal:::.sn_method_label(fit(penalty = "sgl", alpha = 1)), "Lasso")
  expect_identical(sparsenal:::.sn_method_label(sparsenal(x, y, nlambda = 4)), "Lasso")
})

test_that("additive fits resolve by penalty and by their spline columns", {
  set.seed(5)
  d <- data.frame(x = rnorm(120), z = rnorm(120))
  d$y <- d$x - .5 * d$z + rnorm(120, sd = .3)
  fit <- function(penalty, interior) fit_additive(y ~ x + z, d, penalty = penalty, interior = interior,
    curvature_fraction = if (identical(interior, 0L)) 0 else c(.2, 1),
    linear_candidate = !identical(interior, 0L), nfolds = 2L,
    lambda_fraction = c(.5, .15), maxit = 300L, seed = 5L, inference = FALSE)
  splines <- list(lasso = c("Group lasso", "#0B5394"), mcp = c("Group MCP", "#B3261E"),
                  twin.b = c("Group TWIN", "#18987F"))
  linear <- list(lasso = c("Linear lasso", "#0B5394"), mcp = c("MCP", "#B3261E"),
                 twin.b = c("TWIN", "#18987F"))
  expect_setequal(names(splines), eval(formals(sparsenal::fit_additive)$penalty))
  for (penalty in names(splines)) {
    with_splines <- fit(penalty, 3L)
    expect_gt(with_splines$selection$selected_basis_size, 0)
    expect_identical(sparsenal:::.sn_method_label(with_splines), splines[[penalty]][[1L]])
    expect_identical(sparsenal:::.sn_method_color(with_splines), splines[[penalty]][[2L]])
    without <- fit(penalty, 0L)
    expect_identical(sparsenal:::.sn_method_label(without), linear[[penalty]][[1L]])
    expect_identical(sparsenal:::.sn_method_color(without), linear[[penalty]][[2L]])
  }
  # A failed fit or a supplied reference has no method and is gray.
  expect_identical(sparsenal:::.sn_method_color(simpleError("failed")), "#767676")
  expect_identical(sparsenal:::.sn_method_color(NULL), "#767676")
  expect_identical(sparsenal:::.sn_method_title("T", simpleError("failed")), "T")
})

test_that("tints run from white to the color", {
  expect_identical(sparsenal:::.sn_tint("#0B5394", 1), "#0B5394")
  expect_identical(sparsenal:::.sn_tint("#0B5394", 0), "#FFFFFF")
  expect_identical(sparsenal:::.sn_tint("#000000", 0.5), "#808080")
})

test_that("models of one method keep distinct lines and points in one family", {
  styles <- sparsenal:::.sn_model_styles(c("lasso", "lasso", "pooled_least_squares"))
  expect_identical(styles$family, c("lasso", "lasso", "comparator_dark"))
  expect_false(anyDuplicated(styles$linetype) > 0L)
  expect_false(anyDuplicated(styles$shape) > 0L)
  expect_identical(styles$color[1:2], c("#0B5394", "#0B5394"))
})

test_that("models beyond a family's rows stay distinct in the same color", {
  families <- table(sparsenal:::.sn_methods$family)
  # Twelve of one method exceed every family's rows.
  expect_lt(max(families), 12L)
  for (key in c("lasso", "sparse_fused_lasso", "group_mcp", "twin", "ssl", "pooled_least_squares")) {
    expect_no_warning(styles <- sparsenal:::.sn_model_styles(rep(key, 12L)))
    expect_length(unique(styles$color), 1L)
    expect_identical(styles$color[1L], sparsenal:::.sn_methods[key, "color"])
    expect_false(anyDuplicated(styles$linetype) > 0L, info = key)
    expect_false(anyDuplicated(styles$shape) > 0L, info = key)
  }
  # Models of different families may share a line, since their colors differ, but
  # no two models have the same color, line and point.
  mixed <- sparsenal:::.sn_model_styles(c(rep("lasso", 8L), rep("mcp", 8L)))
  expect_false(anyDuplicated(mixed[, c("color", "linetype", "shape")]) > 0L)
  # Past every line and point, the repeat is announced.
  expect_warning(many <- sparsenal:::.sn_model_styles(rep("ssl", 30L)), "look alike")
  expect_identical(nrow(many), 30L)
})

test_that("the coefficient palette is separate from every method color", {
  colors <- sparsenal:::.sn_coefficient_colors
  expect_length(colors, 5L)
  expect_false(any(colors %in% sparsenal:::.sn_family_colors))
  expect_false(any(colors %in% sparsenal:::.sn_plot_colors))
})

test_that("text wraps at line breaks and at the width", {
  wrap <- sparsenal:::.sn_wrap_text
  expect_identical(wrap(c("a", "b\nc")), "a\nb\nc")
  long <- wrap(paste(rep("word", 40L), collapse = " "))
  expect_true(all(nchar(strsplit(long, "\n", fixed = TRUE)[[1L]]) <= 100L))
  expect_identical(wrap(c("a", NULL, "")), "a")
})

test_that("options reject base graphical parameters and check limits", {
  opts <- sparsenal:::.sn_plot_options
  expect_identical(opts(list(main = "a"), list(main = "b", sub = "c")),
                   list(main = "a", sub = "c"))
  expect_null(opts(list(main = NULL), list(main = "b"))$main)
  expect_error(opts(list(col = "red", lwd = 2)), "Unused arguments: col, lwd")
  expect_error(opts(list("red")), "Unused arguments: \\(unnamed\\)")
  expect_error(opts(list(xlim = c(2, 1))), "xlim must be")
  expect_error(opts(list(ylim = c(0, Inf))), "ylim must be")
  expect_error(opts(list(ylim = "a")), "ylim must be")
})

test_that("sharing models resolve by the penalties they declare", {
  key <- sparsenal:::.sn_method_key
  build <- function(mode, ...) sharing_model("y", "x", "site", mode, ...)
  edges <- rbind(c("A", "B"))
  expect_identical(key(build("adaptive", edges = edges)), "sparse_fused_lasso")
  expect_identical(key(build("adaptive", edges = edges, sparsity = 0)), "fused_lasso")
  # With no fusion weight this is a lasso.
  expect_identical(key(build("adaptive", edges = edges, fusion = 0)), "lasso")
  expect_identical(key(build("sparse")), "lasso")
  expect_error(build("sparse", sparsity = 0), "positive sparsity or fusion")
  expect_identical(key(build("pooled")), "pooled_least_squares")
  expect_identical(key(build("separate")), "separate_least_squares")
})

test_that("coefficient lines differ in line type as well as in color", {
  s <- sparsenal:::.sn_coefficient_styles(25)
  expect_false(anyDuplicated(paste(s$shade, s$line)) > 0)
  expect_equal(length(sparsenal:::.sn_coefficient_linetypes), length(sparsenal:::.sn_coefficient_colors))
  skip_if_not_installed("ggplot2")
  set.seed(sum(utf8ToInt("coefficient-linetypes")))
  x <- matrix(rnorm(400), 40); y <- as.numeric(x %*% rep(c(1, -1), 5)) + rnorm(40)
  p <- plot(sparsenal(x, y, nlambda = 20))
  lines <- unique(ggplot2::ggplot_build(p)$data[[3]][c("group", "linetype")])
  expect_gt(length(unique(lines$linetype)), 1)
})
