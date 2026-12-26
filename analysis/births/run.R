# U.S. births by calendar day: fits, repeated periods and prediction errors.
#   Rscript analysis/births/run.R
suppressPackageStartupMessages({ library(sparsenal); library(mgcv) })
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "births", "calendar.R"))

births <- utils::read.csv(file.path("vignettes", "articles", "data", "births", "births.csv"))
births$date <- as.Date(births$date)
births <- add_calendar(births)
period <- function(from, to) droplevels_year(births[births$date >= paste0(from, "-01-01") & births$date <= paste0(to, "-12-31"), ])
droplevels_year <- function(d) { d$year <- droplevels(d$year); d }
periods <- list(early = period(1994, 1999), train = period(2000, 2009), later = period(2010, 2014))

formula <- log(births) ~ fuse(season, order = 2) + lasso(day, weekend_day, holiday) + lasso(year, weekday, multiplier = 0)

# whole months are left out together, in ten folds
fit <- function(d, name, penalty) {
  month <- format(d$date, "%Y-%m")
  set.seed(make_seed("births", "folds", name))
  fold_of_month <- sample(rep_len(1:10, length(unique(month))))
  d$fold <- fold_of_month[match(month, unique(month))]
  time <- system.time(cv <- cv.sparsenal(formula, data = d, penalty = penalty, foldid = fold,
                                         nlambda = 50, lambda.min.ratio = 0.002))[["elapsed"]]
  cat(name, penalty, "n", nrow(d), "p", nrow(cv$sparsenal.fit$beta), "seconds", round(time, 1), "certified",
      sum(cv$sparsenal.fit$certified), "of", length(cv$lambda), "\n")
  list(cv = cv, seconds = time)
}
# estimates for each calendar day, with zeros for the reference levels
effects <- function(cv, s) {
  b <- as.matrix(coef(cv, s = s))[, 1]
  take <- function(prefix, level) { v <- b[paste0(prefix, level)]; v[is.na(v)] <- 0; stats::setNames(v, level) }
  list(season = take("season", days), day = take("day", days), weekend = take("weekend_day", days),
       holiday = take("holiday", levels(births$holiday)))
}
fits <- list(mcp = fit(periods$train, "train", "mcp"), lasso = fit(periods$train, "train", "lasso"),
             early = fit(periods$early, "early", "mcp"), later = fit(periods$later, "later", "mcp"))
estimates <- lapply(fits, function(f) list(lambda.1se = effects(f$cv, "lambda.1se"), lambda.min = effects(f$cv, "lambda.min")))

# Prediction of the other periods: the calendar effects are held at the estimates from 2000 to 2009, and the
# effects of the years and weekdays are estimated again in the period that is predicted.
error <- function(a, d) {
  calendar <- (a$season + a$day)[as.integer(d$day)] + ifelse(d$weekend_day == "none", 0, a$weekend[as.integer(d$day)]) + a$holiday[as.character(d$holiday)]
  100 * sqrt(mean(stats::resid(stats::lm(log(d$births) - calendar ~ d$year + d$weekday))^2))
}
zero <- stats::setNames(rep(0, 366), days)
no_holiday <- stats::setNames(rep(0, nlevels(births$holiday)), levels(births$holiday))
train <- periods$train
train$k <- as.integer(train$day)
train$weekend <- as.numeric(train$weekend_day != "none")
grid <- data.frame(k = 1:366, day = factor(days, days), weekend = 0, year = "2005", weekday = "Mon", holiday = "none",
                   weekend_day = factor("none", levels(births$weekend_day)))
holidays <- function(b) { v <- b[paste0("holiday", names(no_holiday))]; v[is.na(v)] <- 0; stats::setNames(v, names(no_holiday)) }
smooth <- gam(log(births) ~ s(k, bs = "cc", k = 40) + holiday + year + weekday, data = train)
means <- stats::lm(log(births) ~ day + weekend_day + holiday + year + weekday, train)
time_random <- system.time(random <- gam(log(births) ~ s(k, bs = "cc", k = 40) + s(day, bs = "re") + s(day, by = weekend, bs = "re") +
                                           holiday + year + weekday, data = train, method = "REML"))[["elapsed"]]
at <- function(m, weekend = 0) { g <- grid; g$weekend <- weekend; as.numeric(suppressWarnings(stats::predict(m, g))) }
weekend_means <- stats::coef(means)[paste0("weekend_day", days)]
weekend_means[is.na(weekend_means)] <- 0
others <- list(
  "Year and weekday only" = list(season = zero, day = zero, weekend = zero, holiday = no_holiday),
  "Smooth curve and holidays with a moving date" = list(season = zero, day = at(smooth), weekend = zero, holiday = holidays(stats::coef(smooth))),
  "Separate mean for each day" = list(season = zero, day = at(means), weekend = weekend_means, holiday = holidays(stats::coef(means))),
  "Smooth curve and a random effect of each day" = list(season = zero, day = at(random), weekend = at(random, 1) - at(random), holiday = holidays(stats::coef(random))))
ours <- list("MCP, lambda.1se" = estimates$mcp$lambda.1se, "MCP, lambda.min" = estimates$mcp$lambda.min,
             "Lasso, lambda.1se" = estimates$lasso$lambda.1se, "Lasso, lambda.min" = estimates$lasso$lambda.min)
errors <- t(sapply(c(others, ours), function(a) sapply(periods[c("later", "early")], function(d) error(a, d))))
print(round(errors, 2))

selected <- function(a) c(days = sum(a$day != 0), weekend = sum(a$weekend != 0), knots = sum(abs(diff(a$season, differences = 2)) > 1e-7))
print(sapply(estimates, function(e) selected(e$lambda.1se)))
print(round(100 * (exp(head(sort(estimates$mcp$lambda.1se$day), 16)) - 1), 1))
print(round(100 * (exp(tail(sort(estimates$mcp$lambda.1se$day), 8)) - 1), 1))
print(round(100 * (exp(estimates$mcp$lambda.1se$holiday) - 1), 1))
path <- fits$mcp$cv
write_results(list(estimates = estimates, errors = errors, n = sapply(periods, nrow), columns = nrow(path$sparsenal.fit$beta),
                   day_means = at(means), weekend_means = weekend_means, days_with_weekend = sum(table(train$weekend_day)[-1] > 0),
                   lambda = path$lambda[path$lambda >= path$lambda.1se], cvm = path$cvm, all_lambda = path$lambda, lambda.min = path$lambda.min,
                   seconds = sapply(fits, `[[`, "seconds"), seconds_random = time_random,
                   certified = sapply(fits, function(f) all(f$cv$sparsenal.fit$certified))), "births", "summary")
