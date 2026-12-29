# README figure of time against the number of observations: the lasso and the
# logistic lasso (p = 1,000, scaling.rds) and the fused lasso on a grid (p = 400,
# fused_n.rds). Run from the package root:
#   Rscript analysis/readme/time_fig.R
source("analysis/_common.R"); source("vignettes/_style.R"); suppressPackageStartupMessages({ library(ggplot2) })
m <- read_results("benchmark", "scaling")$measures; m <- m[m$key %in% c("lasso_gaussian", "lasso_binomial") & m$p == 1000 & m$solver %in% c("glmnet", "sparsenal"), ]
m <- m[m$solver == "glmnet" & m$measure %in% c("default", "matched") | m$solver == "sparsenal" & m$measure == "default", ]
a <- data.frame(panel = c(lasso_gaussian = "Lasso", lasso_binomial = "Logistic lasso")[m$key], n = m$n, seconds = m$seconds, line = ifelse(m$solver == "sparsenal", "sparsenal", ifelse(m$measure == "default", "glmnet, default", "glmnet, same accuracy")), stopped = FALSE)
f <- read_results("benchmark", "fused_n")$table; f <- f[f$pattern == "grid" & f$p == 400, ]
a <- rbind(a, data.frame(panel = "Fused lasso on a grid", n = f$n, seconds = f$seconds, line = f$solver, stopped = !f$finished)); a$panel <- factor(a$panel, c("Lasso", "Logistic lasso", "Fused lasso on a grid"))
lv <- c("sparsenal", "glmnet, default", "glmnet, same accuracy", "genlasso"); a$line <- factor(a$line, lv); st <- sn_packages; g <- function(k, f) st[k, f]
col <- setNames(c(g("sparsenal", "color"), g("glmnet", "color"), g("glmnet", "color"), g("genlasso", "color")), lv)
lab <- data.frame(panel = factor(c("Lasso", "Lasso", "Logistic lasso", "Fused lasso on a grid", "Fused lasso on a grid"), levels(a$panel)), line = factor(c("sparsenal", "glmnet, default", "glmnet, same accuracy", "genlasso", "sparsenal"), lv), n = c(30000, 3600, 20000, 5500, 50000), seconds = c(0.035, 0.42, 48, 240, 0.06))
p <- ggplot(a, aes(n, seconds, color = line, shape = line, linetype = line)) + geom_line(linewidth = 0.9) + geom_point(size = 2.9) + facet_wrap(~panel, nrow = 1) +
  scale_x_log10(breaks = c(1e3, 1e4, 1e5), labels = c("1,000", "10,000", "100,000"), expand = expansion(mult = 0.07)) + scale_y_log10(breaks = 10^(-2:3), labels = c("0.01", "0.1", "1", "10", "100", "1,000")) +
  scale_color_manual(values = col) + scale_shape_manual(values = setNames(c(16, 17, 15, 18), lv)) + scale_linetype_manual(values = setNames(c("solid", "dotted", "dashed", "longdash"), lv)) +
  geom_text(data = lab, aes(label = line), fontface = "bold", size = 3.9) + theme_sn(12.5) + theme(legend.position = "none", strip.text = element_text(size = 12.5, face = "bold"), panel.grid.minor = element_blank(), panel.spacing.x = unit(14, "pt")) +
  labs(x = "Number of observations", y = "Seconds")
ggsave("man/figures/README-speed-time.png", p, width = 8.8, height = 3.9, dpi = 200, bg = "white")
