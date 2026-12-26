# County study: build the county-level table and the adjacency list from the
# downloaded Census files (see analysis/county/README.md for sources and sums).
#   Rscript analysis/county/prepare.R [raw_dir]
# Run from the package root. raw_dir defaults to
# ~/sparsenal-data/county/raw and must hold
#   sahie-2013-csv.zip, sahie-2016-csv.zip   (SAHIE county and state estimates)
#   county_adjacency2010.txt                 (Census 2010 county adjacency)
#   county_adjacency2025.txt                 (Census 2025 adjacency, with lengths)
#   cb_2016_us_county_20m.zip, cb_2016_us_state_20m.zip   (boundaries, for maps only)
# Needs sf for the boundaries. Writes to vignettes/articles/data/county/:
#   county_change.csv  one row per county of the 48 contiguous states and DC
#   county_edges.csv   one row per pair of adjacent counties
#   states.csv         state expansion status as of 1 January 2016
#   map_polygons.rds   county and state outlines (Albers equal area, km), for figures
args <- commandArgs(trailingOnly = TRUE)
raw <- if (length(args)) args[1] else path.expand("~/sparsenal-data/county/raw")
ddir <- file.path("vignettes", "articles", "data", "county")
dir.create(ddir, recursive = TRUE, showWarnings = FALSE)

## SAHIE: adults aged 18 to 64, all races, both sexes, all incomes, counties.
read_sahie <- function(year) {
  z <- file.path(raw, sprintf("sahie-%d-csv.zip", year))
  con <- unz(z, sprintf("sahie_%d.csv", year))
  L <- readLines(con); close(con)
  h <- grep("^year,", L)[1]                     # data start after a text header
  d <- utils::read.csv(text = L[h:length(L)], strip.white = TRUE, colClasses = "character")
  d <- d[d$geocat == "50" & d$agecat == "1" & d$racecat == "0" & d$sexcat == "0" & d$iprcat == "0", ]
  data.frame(fips = sprintf("%02d%03d", as.integer(d$statefips), as.integer(d$countyfips)),
             county = d$county_name, state_name = d$state_name,
             pctui = suppressWarnings(as.numeric(d$PCTUI)),
             moe = suppressWarnings(as.numeric(d$pctui_moe)),
             nipr = suppressWarnings(as.numeric(d$NIPR)), stringsAsFactors = FALSE)
}
s13 <- read_sahie(2013); s16 <- read_sahie(2016)
# Geography changes between the two years (Census county change notes):
# Shannon County, SD (46113) was renamed Oglala Lakota County (46102) in 2015,
# same territory; Bedford city, VA (51515) joined Bedford County (51019) in 2013
# and is dropped (the 2013 Bedford County estimate is used as is).
s13$fips[s13$fips == "46113"] <- "46102"
s13 <- s13[s13$fips != "51515", ]
contig <- function(f) !substr(f, 1, 2) %in% c("02", "15")      # drop Alaska and Hawaii
s13 <- s13[contig(s13$fips), ]; s16 <- s16[contig(s16$fips), ]
stopifnot(!anyDuplicated(s13$fips), !anyDuplicated(s16$fips), setequal(s13$fips, s16$fips),
          all(is.finite(c(s13$pctui, s13$moe, s16$pctui, s16$moe))))
m <- merge(s13[, c("fips", "pctui", "moe")], s16[, c("fips", "county", "state_name", "pctui", "moe", "nipr")],
           by = "fips", suffixes = c("_2013", "_2016"))
m <- m[order(m$fips), ]

## Expansion status as of 1 January 2016: Barnett and Berchick (2017), Census
## report P60-260, Table 6 (Y/N column and its footnotes ^ and +).
st <- utils::read.csv(text = "
abbr,state_fips,expansion,timing
AL,01,N,
AZ,04,Y,by 2014-01-01
AR,05,Y,by 2014-01-01
CA,06,Y,by 2014-01-01
CO,08,Y,by 2014-01-01
CT,09,Y,by 2014-01-01
DE,10,Y,by 2014-01-01
DC,11,Y,by 2014-01-01
FL,12,N,
GA,13,N,
ID,16,N,
IL,17,Y,by 2014-01-01
IN,18,Y,2015-01-02 to 2016-01-01
IA,19,Y,by 2014-01-01
KS,20,N,
KY,21,Y,by 2014-01-01
LA,22,N,during 2016 (P60-264)
ME,23,N,
MD,24,Y,by 2014-01-01
MA,25,Y,by 2014-01-01
MI,26,Y,2014-01-02 to 2015-01-01
MN,27,Y,by 2014-01-01
MS,28,N,
MO,29,N,
MT,30,Y,2015-01-02 to 2016-01-01
NE,31,N,
NV,32,Y,by 2014-01-01
NH,33,Y,2014-01-02 to 2015-01-01
NJ,34,Y,by 2014-01-01
NM,35,Y,by 2014-01-01
NY,36,Y,by 2014-01-01
NC,37,N,
ND,38,Y,by 2014-01-01
OH,39,Y,by 2014-01-01
OK,40,N,
OR,41,Y,by 2014-01-01
PA,42,Y,2014-01-02 to 2015-01-01
RI,44,Y,by 2014-01-01
SC,45,N,
SD,46,N,
TN,47,N,
TX,48,N,
UT,49,N,
VT,50,Y,by 2014-01-01
VA,51,N,
WA,53,Y,by 2014-01-01
WV,54,Y,by 2014-01-01
WI,55,N,
WY,56,N,
", colClasses = "character", na.strings = "")
st$timing[is.na(st$timing)] <- ""
stopifnot(nrow(st) == 49L, sum(st$expansion == "Y") == 29L,   # 31 states and DC less AK and HI
          setequal(st$state_fips, unique(substr(m$fips, 1, 2))))
m$state_fips <- substr(m$fips, 1, 2)
m$state <- st$abbr[match(m$state_fips, st$state_fips)]
m$expansion <- st$expansion[match(m$state_fips, st$state_fips)]
m$change <- m$pctui_2016 - m$pctui_2013
# SAHIE margins of error are 90 percent; the Census SAHIE FAQ gives
# sqrt(moe1^2 + moe2^2) as an approximate upper bound on the margin of error of
# a difference between years.
m$se_change <- sqrt(m$moe_2013^2 + m$moe_2016^2) / 1.645
out <- m[, c("fips", "state", "state_fips", "county", "expansion", "pctui_2013", "moe_2013",
             "pctui_2016", "moe_2016", "nipr", "change", "se_change")]
names(out)[names(out) == "nipr"] <- "pop_18_64_2016"

## Adjacency: Census 2010 county adjacency file (tab separated; a county's
## first line carries its name and GEOID, later lines leave them blank).
L <- readLines(file.path(raw, "county_adjacency2010.txt"), encoding = "latin1")
f <- strsplit(L, "\t", fixed = TRUE, useBytes = TRUE)
own <- vapply(f, function(x) x[2], ""); nb <- vapply(f, function(x) x[4], "")
for (i in seq_along(own)) if (!nzchar(own[i])) own[i] <- own[i - 1L]
recode <- function(v) { v[v == "46113"] <- "46102"; v[v == "51515"] <- "51019"; v }
own <- recode(own); nb <- recode(nb)
keep <- own != nb & own %in% out$fips & nb %in% out$fips
a <- pmin(own[keep], nb[keep]); b <- pmax(own[keep], nb[keep])
E <- unique(data.frame(from = a, to = b, stringsAsFactors = FALSE))
# Point contacts: pairs the 2025 file lists with a shared boundary of length
# zero (they meet at a single point, as at the Four Corners) are removed. Pairs
# absent from the 2025 file (Connecticut, whose counties were replaced by
# planning regions in 2022) are kept.
L25 <- utils::read.delim(file.path(raw, "county_adjacency2025.txt"), sep = "|", colClasses = "character")
L25 <- L25[L25$County.GEOID != L25$Neighbor.GEOID, ]
key25 <- paste(pmin(L25$County.GEOID, L25$Neighbor.GEOID), pmax(L25$County.GEOID, L25$Neighbor.GEOID))
len25 <- tapply(as.numeric(L25$Length), key25, max)
k <- paste(E$from, E$to)
E$length_2025 <- unname(len25[k])
point <- !is.na(E$length_2025) & E$length_2025 == 0
cat("edges from the 2010 file:", nrow(E), "; point contacts removed:", sum(point),
    "; not in the 2025 file:", sum(is.na(E$length_2025)), "\n")
E <- E[!point, c("from", "to")]
sf <- substr(E$from, 1, 2); stt <- substr(E$to, 1, 2)
ex <- setNames(st$expansion, st$state_fips)
E$type <- ifelse(sf == stt, "within",
                 ifelse(ex[sf] != ex[stt], "policy", "placebo"))
E <- E[order(E$from, E$to), ]
deg <- tabulate(match(c(E$from, E$to), out$fips), nbins = nrow(out))
stopifnot(all(deg > 0))                                        # no isolated county
utils::write.csv(out, file.path(ddir, "county_change.csv"), row.names = FALSE)
utils::write.csv(E, file.path(ddir, "county_edges.csv"), row.names = FALSE)
utils::write.csv(st, file.path(ddir, "states.csv"), row.names = FALSE)
cat("counties:", nrow(out), " edges:", nrow(E), " by type:", paste(names(table(E$type)), table(E$type)), "\n")

## Outlines for the maps: 2016 cartographic boundary files (1:20,000,000),
## projected to the Albers equal-area conic for the contiguous states
## (EPSG 5070), in kilometers rounded to 0.1 km.
rings <- function(zip, layer, id) {
  g <- sf::st_read(sprintf("/vsizip/%s/%s.shp", file.path(raw, zip), layer), quiet = TRUE)
  g <- g[g[[id]] %in% c(out$fips, st$state_fips), ]
  g <- sf::st_transform(g, 5070)
  # one row per polygon; st_coordinates gives L1 (ring within polygon) and L2 (polygon)
  poly <- sf::st_cast(sf::st_cast(g, "MULTIPOLYGON"), "POLYGON", warn = FALSE)
  xy <- sf::st_coordinates(poly)
  data.frame(id = poly[[id]][xy[, "L2"]], ring = paste(xy[, "L2"], xy[, "L1"]),
             x = round(xy[, "X"] / 1000, 1), y = round(xy[, "Y"] / 1000, 1), stringsAsFactors = FALSE)
}
cpoly <- rings("cb_2016_us_county_20m.zip", "cb_2016_us_county_20m", "GEOID")
spoly <- rings("cb_2016_us_state_20m.zip", "cb_2016_us_state_20m", "STATEFP")
stopifnot(setequal(unique(cpoly$id), out$fips))
# Shared boundary of each pair of adjacent states (lines), labeled policy or
# placebo, so that the maps can mark the two kinds of border.
sg <- sf::st_transform(sf::st_read(sprintf("/vsizip/%s/%s.shp", file.path(raw, "cb_2016_us_state_20m.zip"),
                                           "cb_2016_us_state_20m"), quiet = TRUE), 5070)
sg <- sg[sg$STATEFP %in% st$state_fips, ]
cross <- unique(E[E$type != "within", c("from", "to", "type")])
pairs <- unique(data.frame(a = substr(cross$from, 1, 2), b = substr(cross$to, 1, 2), type = cross$type))
blines <- do.call(rbind, lapply(seq_len(nrow(pairs)), function(r) {
  A <- sf::st_boundary(sf::st_geometry(sg[sg$STATEFP == pairs$a[r], ]))
  Bb <- sf::st_geometry(sg[sg$STATEFP == pairs$b[r], ])
  seg <- suppressWarnings(sf::st_intersection(A, sf::st_buffer(Bb, 2000)))   # 2 km tolerance
  if (!length(seg) || all(sf::st_is_empty(seg))) return(NULL)
  xy <- sf::st_coordinates(sf::st_cast(seg, "MULTILINESTRING"))
  lid <- if ("L2" %in% colnames(xy)) paste(xy[, "L1"], xy[, "L2"]) else as.character(xy[, "L1"])
  data.frame(pair = paste(pairs$a[r], pairs$b[r]), type = pairs$type[r], line = paste(r, lid),
             x = round(xy[, "X"] / 1000, 1), y = round(xy[, "Y"] / 1000, 1), stringsAsFactors = FALSE)
}))
cat("state pairs with a county edge:", nrow(pairs), " with a drawn border:", length(unique(blines$pair)), "\n")
saveRDS(list(county = cpoly, state = spoly, border = blines), file.path(ddir, "map_polygons.rds"), compress = "xz")
cat("map polygons: county rings", length(unique(cpoly$ring)), " points", nrow(cpoly), "\n")
