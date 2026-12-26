# bullet-cluster: Poisson total variation denoising of Chandra X-ray images

Produces the results read by `vignettes/articles/bullet-cluster.Rmd`.

## Data

- Source: the Chandra Data Archive (https://cxc.cfa.harvard.edu/cda/), the
  ten public ACIS-I observations of the galaxy cluster 1E 0657-56 (the Bullet
  Cluster): ObsIDs 554 (2000-10-16), 3184 (2002-07-12), 4984, 4985, 4986,
  5355, 5356, 5357, 5358 and 5361 (2004-08-10 to 2004-08-25). For each, the
  standard level-2 event file `primary/acisf<obsid>N004_evt2.fits.gz` was
  downloaded on 2026-11-15 (07:34 to 07:37 UTC) with `curl` from
  `https://cxc.cfa.harvard.edu/cdaftp/byobsid/<last digit>/<obsid>/primary/`,
  into `~/sparsenal-data/bullet/raw/` (outside the
  repository; no credentials needed).
- Terms of use: the observations are public (their proprietary periods ended
  long ago). The CXC asks publications that use archive data to include the
  acknowledgment "This research has made use of data obtained from the
  Chandra Data Archive provided by the Chandra X-ray Center (CXC)"
  (https://asc.cfa.harvard.edu/cda/acknowledgment.html, read 2026-11-15); the
  article includes it and lists the ten ObsIDs. That page states no license,
  and none is claimed here.
- SHA-256 of the downloaded files:

  ```
  4324ab5b609c7e03ade44834bcf75f01e908414d8e1801acb340823756c2b666  acisf00554N004_evt2.fits.gz
  4361f5e83a066441d65b015df91f85eafb423dee1b6cf04279d57f54b9339112  acisf03184N004_evt2.fits.gz
  2d760b92d38f15fc57d5b376cdc8e22a57566b71bba4682d0f357bf320ce8a5b  acisf04984N004_evt2.fits.gz
  9c22c9e1d770696444aef04b1433757ef8cece56e162d1883724c6c54e2fae5a  acisf04985N004_evt2.fits.gz
  686fb22fd66ad62b0c9ac1e00f3d0c5586e4456bc17067d4806566ca836dda2f  acisf04986N004_evt2.fits.gz
  9c594bec435cd5328e0a49b691c5ac27e1d17efd102a089dfce50300e9cc9953  acisf05355N004_evt2.fits.gz
  ff1dc781e4312fe869fbba9fef9ce4390658e13b57b56a5df70e648be699a41e  acisf05356N004_evt2.fits.gz
  9085fce4a142d4b615248762234b0ec527a3ca6d07cf97aa243f44074b192f4f  acisf05357N004_evt2.fits.gz
  42eb99060c01addb5bb7afa38f6cfaac65b43e843ccd424846b876c30d34ea94  acisf05358N004_evt2.fits.gz
  8fd44428bf4cace35afe0d87355413bea7331dddd6b96a0776a1413dbbc8b6e2  acisf05361N004_evt2.fits.gz
  ```

- Conversion (`fits2bin.py`, Python 3 with numpy only, run as
  `python3 -I analysis/bullet-cluster/fits2bin.py <file> <events_dir>/evt_<obsid>`
  for each file): reads the EVENTS table and writes the columns `time`,
  `ccd_id`, `chipx`, `chipy`, `x`, `y`, `energy` as float64, plus a JSON file
  with the live time and the sky-coordinate WCS keywords. No astropy or CIAO
  is needed.
- Gridding (`prepare.R`, `make -f analysis/Makefile bullet-cluster-data`):
  events on the ACIS-I chips (`ccd_id` 0 to 3) with energy 0.8 to 4 keV,
  projected to a tangent plane about RA 104.62, Dec -55.947 degrees and
  binned into 150 x 150 pixels of 2 arcsec (5 x 5 arcmin), from 90 arcsec
  east to 210 arcsec west and 135 arcsec south to 165 arcsec north of that
  point. Writes `vignettes/articles/data/bullet-cluster/counts.csv.gz` and
  `exposure.csv.gz` (one row per pixel: indices `i` west, `j` north, the
  pixel center in arcsec west and north, then one column per ObsID; exposure
  in seconds rounded to 0.1 s) and `observations.csv` (ObsID, start date,
  live time, events in the band, events in the grid, exposure seed), and
  checks that the files reproduce the grids.
- Exposure model (approximate, documented in `prepare.R` and part 1 of the
  article): for each observation and chip, an affine map from chip to sky
  coordinates is fit by least squares to the chip's events; its residuals
  trace the pointing motion (dither and aspect), and 1,000 residuals drawn
  at random (seed `make_seed("bullet-cluster", "exposure", obsid)`) stand in
  for 1,000 instants. The exposure of a sky position is the live time times
  the fraction of those instants at which it falls on a chip, at least 2
  chip pixels from its edge, averaged over 2 x 2 points per pixel. Ignored:
  vignetting (the decline of the mirror's effective area off axis), spatial
  and temporal changes in the detector's efficiency (including contamination
  build-up between 2000 and 2004), bad pixels and columns, and the particle
  and sky background, which is part of the fitted brightness. The counts
  include events within 2 chip pixels of a chip edge while the exposure
  excludes those positions, a small mismatch at chip gaps that affects every
  method in the same way.
- Check of the exposure model (pilot of 2026-11-15; not reported in the
  article since round 2): with each observation predicted from the other nine (rate =
  counts / exposure of the nine), the total counts of each observation are
  0.967 to 1.028 times the prediction, and in pixels with at least 99
  percent of the live time 0.997 to 1.005 times; in partly exposed pixels
  (chip gaps and edges) the ratio is 0.95 to 1.16, on few counts.
- Size: 538,933 events in the band and the grid, 24,907 of them in ObsID 554
  (live time 25,791 s); the nine later observations have 550,806 s of live
  time (21.4 times that of ObsID 554). In ObsID 554, 12,184 of the 22,500 pixels have no count.

## Design

- Fits to ObsID 554 alone are scored on the nine later observations
  together; the later counts enter only this scoring and the held-out choice
  of the kernel bandwidth, which the article labels as not available in
  practice.
- Measure: Poisson deviance of the summed later counts against
  nu * rate * (summed later exposure), with one constant nu per map chosen so
  that the expected total equals the observed total
  (nu = sum(y) / sum(rate * e)); nu absorbs the overall calibration and
  background differences between 2000 and 2002/2004 that the exposure model
  ignores (0.997 for the selected fused lasso fit). Computed over all 22,500
  pixels and over a scoring sector (below). Secondary: the same deviance for each later observation separately
  (its own nu), counted as the number of observations in which each method
  has the smaller deviance, over all pixels and in the sector; no standard
  errors, since deviance differences in neighboring pixels are dependent.
- Reference: a constant rate over the image.
- Scoring sector: following Markevitch et al. (2002, Fig. 4,
  "a 120 degree sector centered on the bullet and directed westward"), the
  pixels within 60 degrees of due west of the bullet's brightness peak, at 0
  to 120 arcsec from it. The peak is the pixel with the largest rate in
  ObsID 554 smoothed by the kernel ratio estimator with h = 3 pixels; it is
  computed in `run.R` from ObsID 554 alone. `run.R` also computes the sector
  deviances for variants of the sector (center shifted by 10 arcsec in 8
  directions, half-angles 20 to 90 degrees, other radii, and the same sector
  rotated to 5 other directions), in radial bands of 10 arcsec, and for each
  later observation.
- History of the sector, disclosed plainly: the first draft (2026-11-15)
  scored a sector taken unchanged from the exploratory spike (within 30
  degrees of due west of the point 50 arcsec west and 22 arcsec north of the
  reference point, at 15 to 90 arcsec), which had been drawn there on the
  image of all ten observations, that is on the scoring data, and used to
  score methods. The replacement definition
  above was fixed from the paper's geometry and ObsID 554 after the first
  results had been seen (the reviewer constructed it and reported its
  results before the change), so it is not blind either; the sensitivity
  check in `run.R` and the article shows how the comparison depends on the
  sector. The first draft's results are kept in
  `S/fu/t14b/aside/round0/` of the working scratchpad (not in the
  repository).
- Seeds: `make_seed("bullet-cluster", "thinning", "554")`,
  `make_seed("bullet-cluster", "thinning", "stack")` (set before each
  `cv.sparsenal()` call, whose thinning draws use R's generator),
  `make_seed("bullet-cluster", "kernel-thinning", "554")`, and
  `make_seed("bullet-cluster", "exposure", obsid)` in `prepare.R`. None is
  42 (checked in `run.R`).

## Methods (`run.R`)

- Poisson fused lasso (total variation of the log rate):
  `cv.sparsenal(NULL, y, family = "poisson", penalty = "genlasso", D, offset = log(exposure), nlambda = 30, lambda.min.ratio)`
  with `D = graph_diff_matrix()` of the 44,700 4-neighbor pixel pairs,
  Poisson thinning with K = 5 parts (default), `lambda.min` among eligible
  lambda (certified on the full data and every fold), mapped to the full
  data by sqrt(K / (K - 1)) inside the package. `lambda.min.ratio` 0.01 for
  ObsID 554 and 0.002 for the stack of all ten (counts and exposures
  summed); defaults otherwise (tol = 1e-6). The rate is
  exp(a0 + beta) per second per pixel.
- Regions: connected components of the grid after removing the pairs whose
  fitted log-rate difference exceeds 1e-8 (1 + max |log rate|) (igraph).
- Kernel comparator: rate = (K C K') / (K E K') with K the 150 x 150 matrix
  of Gaussian weights with sd h pixels, on a grid of 25 log-spaced h from
  0.5 to 6. Bandwidth chosen (a) by the held-out deviance over all pixels
  (labeled "held out", an oracle with respect to the scoring data), (b) by
  the held-out deviance in the sector ("sector oracle"), and (c) by Poisson
  thinning of ObsID 554 alone: 5 multinomial parts, fit on four with
  exposure 4/5 e, deviance of the fifth against rate * e / 5, summed over
  parts; no map to the full data.
- Not fit: the nonconvex penalties on differences (not available for
  Poisson denoising in the package), second-order fusion (excluded by the
  brief), and fits to Anscombe-transformed counts with Gaussian penalties
  (explored in the spike; they ignore the exposure).

## Results

Full run, 2026-11-15, 03:59 to 04:43 CST
(`vignettes/articles/results/bullet-cluster/summary.rds`). The fits, λ
choices and whole-image scores equal those of the first full run (02:04);
only the sector and its analyses changed.

- ObsID 554: `lambda.min` 1.295 (index 25 of 30, mapped from the training
  scale); 29 of 30 path points certified (index 14, lambda 7.43, KKT 4.2e-6,
  not certified) and 148 of 150 fold points; 27 eligible; largest KKT
  residual over certified points 6.8e-7; 767 regions. The selected lambda is
  also the path value with the smallest held-out deviance over all pixels
  (39,056).
- Stack of all ten: `lambda.min` 4.715 (index 27 of 30); 30 of 30 path
  points and 149 of 150 fold points certified; 29 eligible; 2,757 regions.
- Sector: center 71 arcsec west and 18 north (ObsID 554 peak), 120 degrees,
  0 to 120 arcsec, 3,765 pixels.
- Held-out deviance, all pixels / sector: fused lasso 39,056 / 6,877;
  kernel held-out h = 2.91, 38,597 / 7,515; thinning h = 3.22, 38,675 /
  7,734; sector-oracle h = 2.36, 39,511 / 7,316 (the kernel sector deviance
  exceeds the fused lasso's at every h on the grid); constant rate 682,728 /
  111,957.
- Per later observation (own nu): over all pixels the fused lasso is
  smaller in 4 of 9 against both kernels; in the sector in 9 of 9 against
  both.
- Radial bands of the sector (fused lasso / held-out kernel): 0 to 20
  arcsec 720 / 1,689; 20 to 60 arcsec 1,513 / 1,122; 60 to 120 arcsec
  4,631 / 4,689. Since round 2 the article uses 20 to 50 arcsec (inside the
  shock at about 47 arcsec): 1,083 / 779, the kernel deviance 28 percent
  smaller, and 50 to 120 arcsec, where the two differ by less than 1
  percent. Beyond 50 arcsec both fits predict about 9 percent fewer
  later counts than observed.
- Sensitivity (kernel minus fused lasso sector deviance, both bandwidths):
  positive for half-angles 20, 30, 45 and 90 degrees, radii 0-60, 0-90,
  0-150 and 10-120, and the 5 center shifts of 10 arcsec that do not move
  the apex west; negative for the 3 shifts that move it 10 arcsec west
  (onto the cold front) and for the sector turned to 120, 180 and 240
  degrees (away from the front); positive for 60 and 300 degrees.
- Sector profile (3-arcsec bins from the peak): the later data fall by 4.3
  between the bins centered at 7.5 and 13.5 arcsec (the cold front); the
  554 fused lasso by 4.1, the stack fit by 4.3, the held-out kernel by 1.8
  (at most 1.9 anywhere). The later profile falls by 1.5 to 1.6 per 6
  arcsec from 37 to 47 arcsec and by at most 1.2 beyond 55 arcsec, the
  change of slope at the shock (about 47 arcsec in Fig. 4 of Markevitch et
  al.).
- Wall times (single runs): thinning CV 1,656 s (ObsID 554) and 972 s
  (stack); kernel thinning search 0.65 s, held-out search 0.12 s.

Not solo: the machine was shared with other jobs during the full run (load
averages about 5 to 9 on 14 cores during both full runs;
`other_r_load()` recorded no other busy R process at either end). The
timings await a rerun on an otherwise idle machine
(`make -f analysis/Makefile bullet-cluster-timing`, which runs
`run.R --timing-only`, about 45 minutes); the article makes no solo claim
and states only the hardware.

## Run

- Command (package root, one process): `make -f analysis/Makefile bullet-cluster`,
  that is `run.R` then `thumb.R` under the memory guard. Full run
  2026-11-15, 43 min 51 s wall time, peak memory 1,193 MiB (memguard), Apple
  M4 Max, R 4.5.1, sparsenal 0.0.1 (library built clean with
  `R CMD INSTALL --preclean` at -O2 from commit 9634949), Matrix 1.7.5,
  igraph 2.1.4.
- `prepare.R` (`make -f analysis/Makefile bullet-cluster-data`): about 2
  minutes, peak 1.5 GB.
- `--timing-only` (`make -f analysis/Makefile bullet-cluster-timing`): reads
  the results file, reruns both thinning CVs and both kernel bandwidth
  searches, stops if a refit selects a different lambda path, `lambda.min`
  index or bandwidth, or if the igraph version differs, and rewrites only
  the timing fields and the load, version and hardware records.
- `--quick`: a 6-value path down to 0.05 lambda_max and 3 bandwidths;
  writes `analysis/bullet-cluster/output/quick_summary.rds` (not read by the
  article); about 12 minutes.

## Process notes (not in the article)

- Source material: the exploratory spike of 2026-10-30 (Box planning folder,
  `spikes/bullet-cluster/scripts/`): `prep.R` and `common.R` (gridding and
  exposure model, kept here with derived seeds and 1,000 instead of 300
  residual draws, which reduced the Monte Carlo noise of the exposure in
  partly exposed pixels), `fits2bin.py` (FITS conversion, now reading the
  gzipped files directly), `thinP.R` (thinning, now done by the package),
  `eval554.R` and `plots.R` (held-out scoring and figures). The spike also
  tried second-order differences and Anscombe-transformed Gaussian fits.
- Pilot (2026-11-15, ObsID 554 only, no held-out data): one path of 20
  lambda values down to 0.01 lambda_max took 409 s, with the last point
  uncertified (KKT 4.5e-5); the full run therefore uses 30 values down to
  0.01 lambda_max for ObsID 554 and 0.002 lambda_max for the stack.
- The held-out counts were scored in the quick run (6-value path) and the
  full run only; no choice used them except the bandwidths labeled as
  held-out or sector oracle.
- Markevitch et al. (2002), ApJ 567(1):L27-L31, doi:10.1086/339619
  (Crossref metadata checked; arXiv:astro-ph/0110468v2 read, copy in
  `literature/applications/markevitch_etal_2002_bullet_bow_shock.pdf`): the
  article uses its description of the bullet moving west, the cold front at
  the bullet's boundary (density jump 3.8, pressure approximately
  continuous), the bow shock ahead of it (density jump 3.2), the smoothed
  image of its Figure 1b, and the 120 degree westward sector of its Figure 4.
  The text gives no edge radii, but Figure 4 shows them graphically: in the
  density model of Fig. 4b the jumps lie at about 13 and 47 arcsec from the
  center (read from the logarithmic axis, checked in the PDF, 2026-11-15;
  the profile there uses elliptical segments parallel to the shock front).
- Round 2 (2026-11-15, author's request): the article was rewritten for
  clarity around one question and a four-step plan; `run.R` and the results
  are unchanged. Details kept here rather than in the article: the stack's
  tuning time (972 s), the under-prediction of about 9 percent beyond 50
  arcsec for both fits, the largest KKT residuals, and the sensitivity table
  (`sector$sensitivity`). Fused MCP (generalized MCP on the same grid
  differences) was assessed and not added: `sparsenal()` and
  `cv.sparsenal()` with `x = NULL` support only the fused lasso for Poisson
  data, and the workaround with a sparse identity `x` took 657 s on a 40 x 40
  crop (against 11 s for the fused lasso), so thinning on the full grid was
  estimated at more than 15 hours.
