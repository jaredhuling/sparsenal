# Build the county table and the state adjacency list of the stratified study
# from the raw SAHIE, USDA ERS and Census files (see README.md for addresses and
# checksums). Raw files stay outside the repository.
#   Rscript analysis/stratified/prepare.R [raw_root]
# Run from the package root. Writes to vignettes/articles/data/stratified/.
root <- commandArgs(trailingOnly = TRUE)
root <- if (length(root)) root[1] else path.expand("~/sparsenal-data")
cu <- file.path(root, "stratified-candidates", "county-uninsured")
out <- file.path("vignettes", "articles", "data", "stratified")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

## SAHIE 2023: adults 18 to 64 (agecat 1), all races and sexes; iprcat 0 is all
## incomes, iprcat 3 is at or below 138 percent of poverty. The file has 84 lines
## of documentation above its header.
sh <- utils::read.csv(file.path(cu, "raw", "sahie_2023.csv"), skip = 84, colClasses = "character", strip.white = TRUE)
sh <- sh[sh$agecat == "1" & sh$racecat == "0" & sh$sexcat == "0" & sh$iprcat %in% c("0", "3"), ]
num <- function(x) as.numeric(x)
county_rows <- sh[sh$geocat == "50", ]
county_rows$fips <- paste0(county_rows$statefips, county_rows$countyfips)
tot <- county_rows[county_rows$iprcat == "0", ]
low <- county_rows[county_rows$iprcat == "3", ]
stopifnot(!anyDuplicated(tot$fips), !anyDuplicated(low$fips), setequal(tot$fips, low$fips))
low <- low[match(tot$fips, low$fips), ]
cty <- data.frame(fips = tot$fips, state_name = trimws(tot$state_name), county_name = trimws(tot$county_name),
                  y = num(tot$PCTUI), moe = num(tot$pctui_moe), pop1864 = num(tot$NIPR),
                  low_income = 100 * num(low$NIPR) / num(tot$NIPR), stringsAsFactors = FALSE)

## USDA ERS county files, long format.
ers <- function(f, attrs) {
  z <- utils::read.csv(file.path(cu, f), fileEncoding = "latin1", check.names = FALSE, colClasses = "character")
  names(z)[1] <- "fips"
  z$fips <- sprintf("%05d", as.integer(z$fips))
  z <- z[z$Attribute %in% attrs, c("fips", "Attribute", "Value")]
  w <- stats::reshape(z, idvar = "fips", timevar = "Attribute", direction = "wide")
  names(w) <- sub("^Value\\.", "", names(w))
  w
}
bach <- "Percent of adults with a bachelor's degree or higher, 2019-23"
nohs <- "Percent of adults who are not high school graduates, 2019-23"
pv <- ers("poverty2023.csv", c("MEDHHINC_2023", "Rural_Urban_Continuum_Code_2023"))
ui <- ers("unemp_income.csv", "Unemployment_rate_2023")
ed <- ers("education.csv", c(bach, nohs))
m <- merge(merge(merge(cty, pv, by = "fips", all.x = TRUE), ui, by = "fips", all.x = TRUE), ed, by = "fips", all.x = TRUE)
m$stratum <- state.abb[match(m$state_name, state.name)]
d <- data.frame(state = m$stratum, fips = m$fips, county = m$county_name, y = m$y, moe = m$moe, pop1864 = m$pop1864,
                low_income = m$low_income,
                log_income = log(as.numeric(m$MEDHHINC_2023)),
                unemp = as.numeric(m$Unemployment_rate_2023),
                bachelor = as.numeric(m[[bach]]),
                no_hs = as.numeric(m[[nohs]]),
                rural = as.integer(as.integer(m$Rural_Urban_Continuum_Code_2023) >= 4L),
                stringsAsFactors = FALSE)
preds <- c("low_income", "log_income", "unemp", "bachelor", "no_hs", "rural")
incomplete <- d[!stats::complete.cases(d[c("y", preds)]), c("state", "fips", "county")]
cat("SAHIE counties:", nrow(d), " incomplete:", nrow(incomplete), "\n")
print(incomplete)
counts_all <- table(d$state[stats::complete.cases(d[c("y", preds)])], useNA = "ifany")
print(counts_all[counts_all < 15])
d <- d[stats::complete.cases(d[c("y", preds, "state")]), ]
nst <- table(d$state)
dropped <- names(nst)[nst < 10L]
cat("dropped states (fewer than 10 counties):", paste(dropped, nst[dropped], collapse = ", "),
    "; DC has no state.abb entry and is dropped with them\n")
d <- d[d$state %in% names(nst)[nst >= 10L], ]

## Medicaid expansion status as of 1 January 2023: the list in the note to Figure 6
## of Census report P60-284 (Keisler-Starkey and Bunch, 2024).
exp2023 <- c("AK", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "HI", "IA", "ID", "IL", "IN", "KY", "LA", "MA", "MD", "ME",
             "MI", "MN", "MO", "MT", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "UT", "VA",
             "VT", "WA", "WV")
stopifnot(length(exp2023) == 39L)
d$expansion <- ifelse(d$state %in% exp2023, "Y", "N")
d <- d[order(d$state, d$fips), ]
utils::write.csv(d, file.path(out, "county_uninsured.csv"), row.names = FALSE)

## Uninsured rates by income within state, from the SAHIE state rows (geocat 40):
## at or below 138 percent of poverty, and above it by subtraction.
st <- sh[sh$geocat == "40", ]
st_tot <- st[st$iprcat == "0", ]
st_low <- st[st$iprcat == "3", ]
st_low <- st_low[match(st_tot$statefips, st_low$statefips), ]
rates <- data.frame(state = state.abb[match(trimws(st_tot$state_name), state.name)],
                    n_all = num(st_tot$NIPR), ui_all = num(st_tot$NUI),
                    n_low = num(st_low$NIPR), ui_low = num(st_low$NUI), stringsAsFactors = FALSE)
rates <- rates[rates$state %in% d$state, ]
rates$rate_all <- 100 * rates$ui_all / rates$n_all
rates$rate_low <- 100 * rates$ui_low / rates$n_low
rates$rate_high <- 100 * (rates$ui_all - rates$ui_low) / (rates$n_all - rates$n_low)
rates$gap <- rates$rate_low - rates$rate_high
rates$expansion <- ifelse(rates$state %in% exp2023, "Y", "N")
rates <- rates[order(rates$state), ]
utils::write.csv(rates, file.path(out, "state_rates.csv"), row.names = FALSE)

## State adjacency from the Census 2025 county adjacency file: two states are
## adjacent when a pair of their counties has a shared boundary of positive
## length, which excludes contact at a single point (the Four Corners) and keeps
## boundaries in water, as the file documents.
adj <- utils::read.delim(file.path(root, "county", "raw", "county_adjacency2025.txt"), sep = "|", colClasses = "character")
adj <- adj[as.numeric(adj$Length) > 0, ]
s1 <- sub(".*, ", "", adj$County.Name)
s2 <- sub(".*, ", "", adj$Neighbor.Name)
keep <- s1 != s2 & s1 %in% d$state & s2 %in% d$state
pr <- unique(t(apply(cbind(s1[keep], s2[keep]), 1, sort)))
pr <- pr[order(pr[, 1], pr[, 2]), ]
edges <- data.frame(a = pr[, 1], b = pr[, 2], stringsAsFactors = FALSE)
utils::write.csv(edges, file.path(out, "state_edges.csv"), row.names = FALSE)

cat(sprintf("counties %d, states %d, edges %d; counties per state min %d median %g max %d\n", nrow(d),
            length(unique(d$state)), nrow(edges), min(table(d$state)), stats::median(table(d$state)), max(table(d$state))))
cat("not expanded:", paste(sort(unique(d$state[d$expansion == "N"])), collapse = " "), "\n")
cat("states without a neighbor:", paste(setdiff(unique(d$state), c(edges$a, edges$b)), collapse = " "), "\n")
print(round(tapply(rates$gap, rates$expansion, stats::median), 2))
print(tools::md5sum(file.path(out, c("county_uninsured.csv", "state_rates.csv", "state_edges.csv"))))
