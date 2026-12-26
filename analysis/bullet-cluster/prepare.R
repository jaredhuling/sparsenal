# Bullet Cluster data preparation: Chandra ACIS-I level-2 event files of the
# ten public observations of 1E 0657-56 (ObsIDs 554, 3184, 4984, 4985, 4986,
# 5355, 5356, 5357, 5358, 5361), binned into 150 x 150 count and approximate
# exposure grids of 2 arcsec pixels in the 0.8 to 4 keV band.
#
#   Rscript analysis/bullet-cluster/prepare.R [events_dir]
#
# events_dir (default ~/sparsenal-data/bullet/events)
# holds evt_<obsid>.bin and evt_<obsid>.json, written from the downloaded
# acisf<obsid>N004_evt2.fits.gz files by
#   python3 -I analysis/bullet-cluster/fits2bin.py <evt2.fits.gz> <events_dir>/evt_<obsid>
# (see README.md for the download and checksums). Run from the package root,
# one process, under the memory guard. Writes counts.csv.gz, exposure.csv.gz
# and observations.csv to vignettes/articles/data/bullet-cluster/.
# Memory: the largest event table has about 0.4 million rows and 7 columns
# (about 22 MB); the grids are 22,500 x 10. Well below 1 GB.
source(file.path("analysis", "_common.R"))
args <- commandArgs(trailingOnly = TRUE)
evdir <- if (length(args)) args[1] else path.expand("~/sparsenal-data/bullet/events")
out_dir <- file.path("vignettes", "articles", "data", "bullet-cluster")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
obs_ids <- c(554L, 3184L, 4984L, 4985L, 4986L, 5355L, 5356L, 5357L, 5358L, 5361L)

## Event table and the sky-coordinate WCS of its x and y columns.
load_evt <- function(o) {
  stem <- file.path(evdir, sprintf("evt_%05d", o))
  m <- jsonlite::fromJSON(paste0(stem, ".json"))
  v <- readBin(paste0(stem, ".bin"), "double", n = m$n * length(m$have))
  d <- as.data.frame(matrix(v, ncol = length(m$have), byrow = TRUE))
  names(d) <- m$have
  tt <- names(m)[grep("^TTYPE", names(m))]
  kx <- sub("TTYPE", "", tt[unlist(m[tt]) == "x"]); ky <- sub("TTYPE", "", tt[unlist(m[tt]) == "y"])
  num <- function(k) as.numeric(m[[k]])
  stopifnot(m[[paste0("TCTYP", kx)]] == "RA---TAN", m[[paste0("TCTYP", ky)]] == "DEC--TAN")
  wcs <- list(crval1 = num(paste0("TCRVL", kx)), crpix1 = num(paste0("TCRPX", kx)), cdelt1 = num(paste0("TCDLT", kx)),
              crval2 = num(paste0("TCRVL", ky)), crpix2 = num(paste0("TCRPX", ky)), cdelt2 = num(paste0("TCDLT", ky)))
  list(d = d, wcs = wcs, live = num("LIVETIME"), date = m[["DATE-OBS"]], obs = as.integer(m[["OBS_ID"]]))
}

## Gnomonic (tangent-plane) projection, in degrees and arcseconds.
d2r <- pi / 180
tp2rd <- function(u, v, ra0, dec0) {     # tangent-plane offsets (arcsec, u east) -> RA, Dec
  xi <- u / 3600 * d2r; eta <- v / 3600 * d2r; a0 <- ra0 * d2r; d0 <- dec0 * d2r
  den <- cos(d0) - eta * sin(d0)
  list(ra = (a0 + atan2(xi, den)) / d2r,
       dec = atan2(eta * cos(d0) + sin(d0), sqrt(xi^2 + den^2)) / d2r)
}
rd2tp <- function(ra, dec, ra0, dec0) {  # RA, Dec -> tangent-plane offsets (arcsec, u east)
  a <- ra * d2r; d <- dec * d2r; a0 <- ra0 * d2r; d0 <- dec0 * d2r
  cc <- sin(d0) * sin(d) + cos(d0) * cos(d) * cos(a - a0)
  list(u = cos(d) * sin(a - a0) / cc / d2r * 3600,
       v = (cos(d0) * sin(d) - sin(d0) * cos(d) * cos(a - a0)) / cc / d2r * 3600)
}
pix2rd <- function(x, y, w) tp2rd((x - w$crpix1) * w$cdelt1 * 3600, (y - w$crpix2) * w$cdelt2 * 3600, w$crval1, w$crval2)
rd2pix <- function(ra, dec, w) {
  t <- rd2tp(ra, dec, w$crval1, w$crval2)
  list(x = w$crpix1 + t$u / 3600 / w$cdelt1, y = w$crpix2 + t$v / 3600 / w$cdelt2)
}

## Approximate exposure (seconds) at sky positions (px, py) of one observation:
## the live time times the fraction of the observation during which the
## position falls on one of the ACIS-I chips 0 to 3, at least `margin` chip
## pixels from the chip edge. For each chip, an affine map from chip to sky
## coordinates is fit by least squares to that chip's events; the residuals of
## that fit trace the pointing motion (dither and aspect), so K residuals
## drawn at random from the chip's events stand in for K instants of the
## observation. Ignored: the decline of the mirror's effective area away from
## the optical axis (vignetting), the spatial and temporal variation of the
## detector's efficiency (including the build-up of contamination between 2000
## and 2004), bad pixels and columns, and the particle and sky background.
expo_obs <- function(ev, px, py, seed, K = 1000L, margin = 2) {
  d <- ev$d; frac <- numeric(length(px))
  set.seed(seed)
  for (cc in 0:3) {
    s <- d[d$ccd_id == cc, ]
    stopifnot(nrow(s) >= 1000)
    fx <- stats::lm(x ~ chipx + chipy, data = s); fy <- stats::lm(y ~ chipx + chipy, data = s)
    A <- rbind(stats::coef(fx)[2:3], stats::coef(fy)[2:3]); b <- c(stats::coef(fx)[1], stats::coef(fy)[1])
    Ai <- solve(A)
    r <- cbind(stats::resid(fx), stats::resid(fy)); k <- sample.int(nrow(r), K)
    hit <- numeric(length(px))
    for (j in k) {
      q <- Ai %*% rbind(px - b[1] - r[j, 1], py - b[2] - r[j, 2])
      hit <- hit + (q[1, ] >= 0.5 + margin & q[1, ] <= 1024.5 - margin &
                    q[2, ] >= 0.5 + margin & q[2, ] <= 1024.5 - margin)
    }
    frac <- frac + hit / K
  }
  frac * ev$live
}

## Grid: 150 x 150 pixels of 2 arcsec about the tangent point (RA 104.62,
## Dec -55.947 degrees, J2000); w = arcsec west of it (east is to the left on
## the sky), v = arcsec north. Pixel (i, j) has center (wc[i], vc[j]); the
## vector order is i fastest.
ra0 <- 104.62; dec0 <- -55.947; pix <- 2; N <- 150L
wbr <- seq(-90, by = pix, length.out = N + 1); vbr <- seq(-135, by = pix, length.out = N + 1)
wc <- (wbr[-1] + wbr[-(N + 1)]) / 2; vc <- (vbr[-1] + vbr[-(N + 1)]) / 2
G <- expand.grid(w = wc, v = vc)
emin <- 800; emax <- 4000              # eV
cnt <- matrix(0L, N * N, length(obs_ids)); ex <- matrix(0, N * N, length(obs_ids))
obs_tab <- data.frame(obsid = obs_ids, date = NA_character_, livetime = NA_real_, events_band = NA_integer_,
                      counts_grid = NA_integer_, exposure_seed = NA_integer_)
for (k in seq_along(obs_ids)) {
  o <- obs_ids[k]
  ev <- load_evt(o); stopifnot(ev$obs == o)
  d <- ev$d[ev$d$energy >= emin & ev$d$energy <= emax & ev$d$ccd_id %in% 0:3, ]
  rd <- pix2rd(d$x, d$y, ev$wcs); t <- rd2tp(rd$ra, rd$dec, ra0, dec0)
  iw <- findInterval(-t$u, wbr); iv <- findInterval(t$v, vbr)
  ok <- iw >= 1 & iw <= N & iv >= 1 & iv <= N
  cnt[, k] <- as.vector(table(factor(iw[ok] + (iv[ok] - 1L) * N, levels = seq_len(N * N))))
  ## exposure averaged over 2 x 2 points in each pixel
  seed <- make_seed("bullet-cluster", "exposure", o)
  e <- 0
  for (a in c(-0.5, 0.5)) for (b in c(-0.5, 0.5)) {
    g <- tp2rd(-(G$w + a), G$v + b, ra0, dec0); p <- rd2pix(g$ra, g$dec, ev$wcs)
    e <- e + expo_obs(ev, p$x, p$y, seed = seed) / 4
  }
  ex[, k] <- e
  obs_tab[k, c("date", "livetime", "events_band", "counts_grid", "exposure_seed")] <-
    list(ev$date, ev$live, nrow(d), sum(ok), seed)
  cat(sprintf("%5d %s live %.0f s, band events %d, in grid %d, exposure fraction %.3f to %.3f\n",
              o, ev$date, ev$live, nrow(d), sum(ok), min(e) / ev$live, max(e) / ev$live))
  flush(stdout())
}
stopifnot(all(ex > 0))
nm <- sprintf("obs%05d", obs_ids)
cg <- data.frame(i = rep(seq_len(N), N), j = rep(seq_len(N), each = N), west = G$w, north = G$v)
cd <- cbind(cg, stats::setNames(as.data.frame(cnt), nm))
ed <- cbind(cg, stats::setNames(as.data.frame(round(ex, 1)), nm))
gz <- function(df, f) { con <- gzfile(file.path(out_dir, f), "w"); utils::write.csv(df, con, row.names = FALSE); close(con) }
gz(cd, "counts.csv.gz"); gz(ed, "exposure.csv.gz")
utils::write.csv(obs_tab, file.path(out_dir, "observations.csv"), row.names = FALSE)
## check the written files reproduce the grids
cd2 <- utils::read.csv(file.path(out_dir, "counts.csv.gz")); ed2 <- utils::read.csv(file.path(out_dir, "exposure.csv.gz"))
stopifnot(identical(unname(as.matrix(cd2[, nm])), unname(cnt)), max(abs(as.matrix(ed2[, nm]) - ex)) <= 0.05 + 1e-9)
cat("total counts", sum(cnt), "\n")
