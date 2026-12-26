# Speed and accuracy figures of the benchmark article
# (vignettes/articles/benchmark.Rmd). Defines functions only. Callers source vignettes/_style.R and
# analysis/benchmark/scaling_plot.R and load ggplot2 first.
#
# Colors follow the shared registry: sparsenal in the lasso color, the other
# packages in gray. Dot-and-line plots throughout.

.sp_fam <- c(gaussian = "Gaussian", binomial = "Binomial", poisson = "Poisson")
.sp_design <- c(easy = "easy", corr = "correlated", wide = "wide", tall = "tall", large = "large",
                sepa = "separable", sparse = "sparse x", tecator = "Tecator")
.sp_pkg_colors <- function() c(sparsenal = sn_family_colors[["lasso"]], `other package` = "grey45")
.sp_num <- function(b) format(b, big.mark = ",", scientific = FALSE, trim = TRUE, drop0trailing = TRUE)
.sp_pow <- function(b) parse(text = sprintf("10^%d", round(log10(b))))

# Scaling figure with an aligned accuracy row. Top row: the largest KKT
# residual over the path at each package's default setting (defaults.R, part
# "scaling"). Bottom row: seconds to accuracy 1e-6 (scaling.R), as in
# draw_scaling(). Columns are the comparisons and share their x axis.
#   tb    scaling_plot_data(<scaling table>) restricted to one axis (on_n or on_p)
#   dflt  the "scaling" table of defaults.rds
#   provisional  TRUE when dflt is the provisional draft file; a title says so
# A point without a residual is never dropped: it is drawn as an open
# down-pointing triangle at the bottom of its panel ("no residual"), and the
# reason (the `note` column) is listed by default_accuracy_gaps() for the caption.
.sp_status <- c("reached target", "not reached (time of slowest run tried)", "different local solution",
                "no residual (see caption)", "path ended early (residual over the lambdas returned)")
#   all_packages  FALSE (README): one comparator per panel, the design's
#                 original one (.sp_primary), in both rows, although defaults.rds
#                 also holds the other packages. TRUE (benchmark
#                 article): every package present, each in its sn_package_colors
#                 color; tb should then come from broad_scaling_table().
.sp_primary <- c(lasso_gaussian = "glmnet", lasso_binomial = "glmnet", group_gaussian = "grpreg",
                 mcp_gaussian = "ncvreg", fused_regression = "genlasso", fused_signal = "genlasso",
                 huber_lasso = "hqreg")
.sp_keep_primary <- function(d, key) d[d$solver == "sparsenal" | d$solver == .sp_primary[key], , drop = FALSE]
draw_scaling_accuracy <- function(tb, dflt, xvar, xlab, provisional = FALSE, all_packages = FALSE) {
  tm <- tb[tb$target == 1e-6, ]
  if (!all_packages) {
    tm <- .sp_keep_primary(tm, tm$key)
    dflt <- .sp_keep_primary(dflt, dflt$key)
  }
  tm$value <- tm$seconds
  tm$metric <- "time"
  lv <- if (all_packages) .sp_status else .sp_status[1:4]
  tm$status <- factor(as.character(tm$status), lv)
  tm$missing <- FALSE
  dk <- dflt[dflt$point %in% tm$point, ]
  dk <- merge(dk, unique(tm[, c("point", "panel")]), by = "point")
  dk$pkg <- if (all_packages) dk$solver else ifelse(dk$solver == "sparsenal", "sparsenal", "other package")
  if (all_packages) {
    tm$pkg <- tm$solver
    # panels name the problem only; a default path that ended early (adelie's
    # early exit, a saturation rule) is drawn at its residual over the lambdas
    # it returned, with its own marker
    strip <- function(f) factor(sub("\nvs .*$", "", as.character(f)), unique(sub("\nvs .*$", "", levels(f))))
    tm$panel <- strip(tm$panel); dk$panel <- strip(dk$panel)
    early <- !is.finite(dk$max_kkt) & !is.null(dk$max_kkt_returned) & is.finite(dk$max_kkt_returned %||% NA_real_)
    if (any(early)) dk$max_kkt[early] <- dk$max_kkt_returned[early]
  } else early <- rep(FALSE, nrow(dk))
  dk$missing <- !is.finite(dk$max_kkt)
  dk$value <- pmax(dk$max_kkt, 1e-16)          # a residual of exactly zero is drawn at 1e-16
  low <- 10^floor(log10(min(c(dk$value[!dk$missing], 1e-7))) - 1)
  dk$value[dk$missing] <- low                  # bottom of the row, marked "no residual"
  dk$status <- factor(ifelse(dk$missing, "no residual (see caption)",
                       ifelse(early, "path ended early (residual over the lambdas returned)", "reached target")), lv)
  dk$metric <- "kkt"
  keep <- c("panel", "point", "n", "p", "solver", "pkg", "status", "value", "metric", "missing")
  d <- rbind(dk[, keep], tm[, keep])
  d$x <- d[[xvar]]
  lab <- c(kkt = "Largest normalized KKT\nresidual at the default", time = "Seconds to accuracy 1e-6\n(50-point path)")
  d$metric <- factor(lab[d$metric], lab)
  ref <- data.frame(metric = factor(lab[["kkt"]], lab), y = 1e-6)
  d <- d[order(d$status != "reached target"), ]
  g <- ggplot(d, aes(x, value, colour = pkg, group = solver)) +
    geom_hline(data = ref, aes(yintercept = y), colour = "grey55", linewidth = 0.35, linetype = "22") +
    geom_line(data = d[!d$missing, ], linewidth = 0.6, na.rm = TRUE) +
    geom_point(aes(shape = status), size = 2, fill = "white", stroke = 0.8, na.rm = TRUE) +
    facet_grid(metric ~ panel, scales = "free", switch = "y") +
    scale_x_log10(xlab, labels = .sp_num, guide = guide_axis(angle = 45)) +
    scale_y_log10(NULL, labels = function(b) ifelse(b < 0.01, sprintf("1e%d", round(log10(b))), .sp_num(b))) +
    scale_colour_manual(NULL, values = if (all_packages) c(sparsenal = sn_family_colors[["lasso"]], sn_package_colors) else .sp_pkg_colors()) +
    scale_shape_manual(NULL, values = c(`reached target` = 16, `not reached (time of slowest run tried)` = 21,
                                        `different local solution` = 4, `no residual (see caption)` = 25,
                                        `path ended early (residual over the lambdas returned)` = 24),
                       drop = if (all_packages) TRUE else !any(d$missing)) +
    (if (all_packages) guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2)) else NULL) +
    theme_sn(9.5) + theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 90))
  if (provisional) g <- g + labs(title = paste("PROVISIONAL: the top row is assembled from the 2026-11-08 scaling ladders;",
                                               "the default-setting fits of defaults.R have not been run")) +
    theme(plot.title = element_text(colour = "#B3261E", face = "bold", size = 10))
  g
}

# The points of the top row without a residual, one line per package, penalty
# and reason, for the figure caption.
default_accuracy_gaps <- function(tb, dflt) {
  dk <- dflt[dflt$point %in% tb$point & !is.finite(dflt$max_kkt), ]
  if (!nrow(dk)) return(character())
  key <- tb$key[match(dk$point, tb$point)]
  pen <- c(lasso_gaussian = "Gaussian lasso", lasso_binomial = "binomial lasso", group_gaussian = "group lasso",
           mcp_gaussian = "MCP", fused_regression = "fused lasso regression", fused_signal = "fused lasso signal",
           huber_lasso = "Huber lasso")
  why <- ifelse(is.na(dk$note), ifelse(is.na(dk$max_kkt), "no value recorded", "incomplete path"), dk$note)
  why <- sub(", which met the 1e-6 criterion, so the default was not run", " (a looser setting already met 1e-6)", why)
  z <- unique(data.frame(solver = dk$solver, pen = pen[key], why = why))
  z <- aggregate(pen ~ solver + why, z, function(v) paste(unique(v), collapse = ", "))
  sprintf("%s, %s: %s", z$solver, z$pen, z$why)
}

# Lasso speed at matched accuracy across the census designs: the other
# package's time divided by sparsenal's, for a single path and for 10-fold CV
# (threads = 1 against serial cv.glmnet), one row per design and one panel per
# family. A path on which glmnet did not reach the criterion has no matched
# ratio: it is drawn as an open marker, labeled "not reached", at the time of
# glmnet's closest complete run (the ladder setting with the smallest error
# among the runs that returned the whole path) divided by sparsenal's matched
# time; a CV cell that glmnet did not reach is left out (the caption says so).
#   census  read_results("benchmark", "census")
census_speed_data <- function(census, keep_designs = names(.sp_design)) {
  p <- census$path
  s <- p[p$solver == "sparsenal", ]; g <- p[p$solver == "glmnet", ]
  m <- merge(s, g, by = c("family", "design"), suffixes = c("_s", "_g"))
  pathd <- data.frame(family = m$family, design = m$design, mode = "Single path",
                      reached = m$reached_g,
                      ratio = ifelse(m$reached_g, m$matched_seconds_g, m$best_seconds_g) / m$matched_seconds_s)
  cv <- census$cv
  cvd <- data.frame(family = cv$family, design = cv$design, mode = "10-fold CV", reached = cv$reached_glmnet,
                    ratio = cv$glmnet_serial_seconds / cv$t1_seconds)
  d <- rbind(pathd, cvd[cvd$reached, ])
  d <- d[d$design %in% keep_designs, ]
  d$fam <- factor(.sp_fam[d$family], .sp_fam)
  lv <- .sp_design[keep_designs]
  d$des <- factor(.sp_design[d$design], rev(lv))
  d$mode <- factor(d$mode, c("Single path", "10-fold CV"))
  d$state <- factor(ifelse(d$reached, "glmnet reached 1e-6", "glmnet did not reach 1e-6 (time of its closest complete run)"),
                    c("glmnet reached 1e-6", "glmnet did not reach 1e-6 (time of its closest complete run)"))
  d
}
draw_census_speed <- function(d) {
  ggplot(d, aes(ratio, des)) +
    geom_vline(xintercept = 1, colour = "grey40", linewidth = 0.4) +
    geom_line(aes(group = des), colour = "grey80", linewidth = 0.5) +
    geom_point(aes(shape = interaction(mode, state, sep = ": ")), size = 2.4, stroke = 0.9,
               colour = sn_family_colors[["lasso"]], fill = "white") +
    geom_text(data = d[!d$reached, ], aes(label = "not reached"), hjust = 1.25, size = 2.7, colour = "grey30") +
    facet_wrap(~fam, nrow = 1, scales = "free_y") +
    scale_x_log10("glmnet time divided by sparsenal time at matched accuracy (log scale)",
                  breaks = c(0.3, 1, 3, 10, 30, 100, 300, 1000), labels = .sp_num) +
    scale_y_discrete(NULL) +
    scale_shape_manual(NULL, values = c(`Single path: glmnet reached 1e-6` = 16, `10-fold CV: glmnet reached 1e-6` = 17,
      `Single path: glmnet did not reach 1e-6 (time of its closest complete run)` = 21,
      `10-fold CV: glmnet did not reach 1e-6 (time of its closest complete run)` = 24), drop = TRUE) +
    guides(shape = guide_legend(nrow = 2)) +
    theme_sn(10) + theme(legend.position = "bottom")
}

# Accuracy at the default settings across the census designs: the largest KKT
# residual and the largest relative objective excess over the path for each
# package, one row per design, one panel per family and measure.
#   tab  rows of census$path (common grid) or of defaults.rds$census (own grids),
#        with columns family, design, solver and the two measures named by
#        kkt_col and gap_col
draw_default_accuracy <- function(tab, kkt_col = "default_kkt", gap_col = "default_gap",
                                  keep_designs = names(.sp_design)) {
  tab <- tab[tab$design %in% keep_designs, ]
  long <- rbind(data.frame(tab[, c("family", "design", "solver")], measure = "Largest normalized KKT residual", value = tab[[kkt_col]]),
                data.frame(tab[, c("family", "design", "solver")], measure = "Largest relative objective excess",
                           value = tab[[gap_col]]))
  long$value <- pmax(long$value, 1e-16)
  long$missing <- !is.finite(long$value)          # e.g. a path that ended before the last lambda
  long$value[long$missing] <- 10^floor(log10(min(long$value[!long$missing])) - 1)
  long$fam <- factor(.sp_fam[long$family], .sp_fam)
  long$des <- factor(.sp_design[long$design], rev(.sp_design[keep_designs]))
  long$pkg <- factor(ifelse(long$solver == "sparsenal", "sparsenal, tol = 1e-6", "glmnet, thresh = 1e-7"),
                     c("sparsenal, tol = 1e-6", "glmnet, thresh = 1e-7"))
  ggplot(long, aes(value, des)) +
    geom_vline(xintercept = 1e-6, colour = "grey55", linewidth = 0.35, linetype = "22") +
    geom_line(data = long[!long$missing, ], aes(group = interaction(des, fam)), colour = "grey80", linewidth = 0.5) +
    geom_point(data = long[!long$missing, ], aes(colour = pkg, shape = pkg), size = 2.3) +
    geom_point(data = long[long$missing, ], aes(colour = pkg), shape = 25, size = 2.3, fill = "white", show.legend = FALSE) +
    geom_text(data = long[long$missing, ], aes(label = "glmnet: path ended early"), hjust = 0, nudge_x = 0.3, nudge_y = -0.36,
              size = 2.5, colour = "grey30") +
    facet_grid(fam ~ measure, scales = "free_y", space = "free_y") +
    scale_x_log10("Value over the path at the default setting (log scale)", breaks = 10^seq(-14, 0, 2), labels = .sp_pow) +
    scale_y_discrete(NULL, expand = ggplot2::expansion(add = c(if (any(long$missing)) 1 else 0.6, 0.6))) +
    scale_colour_manual(NULL, values = c(`sparsenal, tol = 1e-6` = sn_family_colors[["lasso"]], `glmnet, thresh = 1e-7` = sn_color("glmnet")[[1]])) +
    scale_shape_manual(NULL, values = c(`sparsenal, tol = 1e-6` = 16, `glmnet, thresh = 1e-7` = 4)) +
    theme_sn(10) + theme(strip.text.y = element_text(angle = 0, hjust = 0))
}

# Speedup at matched accuracy 1e-6 on the scaling designs: the other package's
# time divided by sparsenal's, one row per comparison and one dot per size
# tried, with the median marked. (Formerly the README speedup figure.)
#   sc  the scaling table (read_results("benchmark", "scaling")$table)
#   seed  for the vertical jitter of the dots
draw_speedup <- function(sc, seed) {
  tb <- sc[sc$target == 1e-6, ]
  s <- tb[tb$solver == "sparsenal", c("key", "n", "p", "seconds", "reached")]
  o <- tb[tb$solver != "sparsenal", c("key", "solver", "n", "p", "seconds", "reached")]
  m <- merge(s, o, by = c("key", "n", "p"), suffixes = c("_s", "_o"))
  stopifnot(all(m$reached_s), nrow(m) == nrow(s), !any(duplicated(m[, c("key", "n", "p")])))
  m$speedup <- m$seconds_o / m$seconds_s
  lab <- c(lasso_gaussian = "Lasso vs glmnet", lasso_binomial = "Logistic lasso vs glmnet",
           group_gaussian = "Group lasso vs grpreg", mcp_gaussian = "MCP vs ncvreg",
           fused_regression = "Fused lasso regression vs genlasso", fused_signal = "Fused lasso signal vs genlasso",
           huber_lasso = "Huber lasso vs hqreg")
  fam <- c(lasso_gaussian = "lasso", lasso_binomial = "lasso", group_gaussian = "lasso", mcp_gaussian = "mcp",
           fused_regression = "fusion", fused_signal = "fusion", huber_lasso = "lasso")
  med <- tapply(m$speedup, m$key, median)
  m$cmp <- factor(lab[m$key], levels = lab[names(sort(med))])
  m$status <- factor(ifelse(m$reached_o, "reached 1e-6", "did not reach 1e-6; time of its slowest run"),
                     c("reached 1e-6", "did not reach 1e-6; time of its slowest run"))
  mdf <- data.frame(cmp = factor(lab[names(med)], levels = levels(m$cmp)), med = as.numeric(med))
  set.seed(seed)
  ggplot(m, aes(speedup, cmp)) +
    geom_vline(xintercept = 1, colour = "grey40", linewidth = 0.4) +
    geom_point(data = mdf, aes(med, cmp), shape = 124, size = 7, colour = "grey20", inherit.aes = FALSE) +
    geom_point(aes(colour = fam[key], fill = ifelse(reached_o, fam[key], "open"), shape = status),
               size = 2.6, stroke = 0.9, position = position_jitter(width = 0, height = 0.12)) +
    scale_x_log10("Other package's time divided by sparsenal's time (log scale)",
                  breaks = c(0.1, 0.3, 1, 3, 10, 30, 100, 300), labels = .sp_num) +
    scale_y_discrete(NULL) +
    scale_colour_manual(values = sn_family_colors, guide = "none") +
    scale_fill_manual(values = c(sn_family_colors, open = "white"), guide = "none") +
    scale_shape_manual("Other package:", values = c(21, 21)) +
    guides(shape = guide_legend(override.aes = list(fill = c("grey30", "white"), colour = "grey30"))) +
    coord_cartesian(clip = "off") +
    theme_sn(10) + theme(legend.position = "bottom")
}

# Time ratios at matched accuracy against every major package (README
# figure and benchmark article). One row per design, one panel per penalty and
# family; each dot is one package's time divided by sparsenal's time on that
# design (both timed in the same run), so sparsenal sits on the vertical line at
# 1, drawn in its lasso color. Packages carry their colors from
# sn_package_colors and their shapes from the registry; an open dot marks a
# package that did not reach 1e-6, placed at the first setting of its accuracy
# floor when the stall rule ended its ladder, else at the time of its slowest
# run tried (a lower bound). Designs where sparsenal missed 1e-6 have no ratio
# and are not drawn (broad_summary.R lists them). A light line joins the packages of a design (dot-and-line).
#   d  the `ratios` table of broad_summary.R (row, design, solver, reached, ratio, problem)
draw_broad_ratios <- function(d) {
  d <- d[is.finite(d$ratio), ]
  pk <- intersect(names(sn_package_colors), unique(d$solver))
  d$solver <- factor(d$solver, pk)
  d$des <- interaction(d$problem, d$label, sep = "|", drop = TRUE, lex.order = TRUE)
  d$des <- factor(d$des, rev(unique(as.character(d$des[order(d$problem, d$n * d$p, d$label)]))))
  d$open <- !d$reached
  g <- ggplot(d, aes(ratio, des)) +
    geom_vline(xintercept = 1, colour = sn_family_colors[["lasso"]], linewidth = 0.8) +
    geom_line(aes(group = des), colour = "grey85", linewidth = 0.5) +
    geom_point(data = d[!d$open, ], aes(colour = solver, shape = solver), size = 2.2, stroke = 0.8) +
    geom_point(data = d[d$open, ], aes(colour = solver), shape = 21, fill = "white", size = 2.2, stroke = 0.8,
               show.legend = FALSE) +
    facet_grid(problem ~ ., scales = "free_y", space = "free_y") +
    scale_x_log10("Package time divided by sparsenal time at matched accuracy 1e-6 (log scale; sparsenal = 1, the blue line)",
                  breaks = c(0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000), labels = .sp_num) +
    scale_y_discrete(NULL, labels = function(b) sub("^.*\\|", "", b)) +
    scale_colour_manual(NULL, values = sn_package_colors[pk], breaks = pk, drop = TRUE) +
    scale_shape_manual(NULL, values = stats::setNames(sn_method_rows(pk)$shape, pk), breaks = pk, drop = TRUE) +
    theme_sn(9.5) + theme(legend.position = "top", strip.text.y = element_text(angle = 0, hjust = 0))
  if (any(d$open)) g <- g + labs(caption = paste("Open circle: the package did not reach 1e-6. It is placed at the first setting",
    "of its accuracy floor (a setting that improved on neither measure by a factor 2 ended its ladder),",
    "otherwise at the time of its slowest run tried, a lower bound."))
  g
}

# The broad scaling stage (broad_summary.R `long`, source "scaling") in the
# format of the scaling table, for draw_scaling_accuracy(all_packages = TRUE)
# and draw_scaling() in the benchmark article. Target 1e-6 only.
broad_scaling_table <- function(long) {
  b <- long[long$source == "scaling", ]
  scaling_plot_data(data.frame(point = b$design, key = b$row, n = b$n, p = b$p, solver = b$solver, target = 1e-6,
                               reached = b$reached, seconds = b$seconds, n_higher_stationary = 0L,
                               stringsAsFactors = FALSE))
}
