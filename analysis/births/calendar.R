# the calendar days, starting on March 1, so that the ends of the curve are far from New Year's Day
days <- format(seq(as.Date("1999-03-01"), as.Date("2000-02-29"), by = "day"), "%b %d")

# date of the k-th Monday (weekday = 1) to Sunday (7) of a month; k = 0 is the last one
nth_weekday <- function(year, month, weekday, k) {
  d <- seq(as.Date(sprintf("%d-%02d-01", year, month)), by = "day", length.out = 31)
  d <- d[as.integer(format(d, "%m")) == month & as.integer(format(d, "%u")) == weekday]
  if (k > 0) d[k] else d[length(d)]
}

# the holidays that have a different date in each year
moving_holidays <- function(year) {
  thanksgiving <- nth_weekday(year, 11, 4, 4)
  data.frame(
    date = c(nth_weekday(year, 1, 1, 3), nth_weekday(year, 2, 1, 3), nth_weekday(year, 5, 1, 0),
             nth_weekday(year, 9, 1, 1), nth_weekday(year, 10, 1, 2), thanksgiving, thanksgiving + 1),
    holiday = c("King Day", "Presidents Day", "Memorial Day", "Labor Day", "Columbus Day",
                "Thanksgiving", "Day after Thanksgiving"))
}

add_calendar <- function(d) {
  moving <- do.call(rbind, lapply(unique(as.integer(format(d$date, "%Y"))), moving_holidays))
  day <- format(d$date, "%b %d")
  weekday <- as.integer(format(d$date, "%u"))
  d$season <- factor(day, days, ordered = TRUE)
  d$day <- factor(day, days)
  d$weekend_day <- factor(ifelse(weekday >= 6, day, "none"), c("none", days))
  holiday <- moving$holiday[match(d$date, moving$date)]
  d$holiday <- factor(ifelse(is.na(holiday), "none", holiday), c("none", unique(moving$holiday)))
  d$weekday <- factor(weekday, 1:7, c("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))
  d$year <- factor(format(d$date, "%Y"))
  d
}
