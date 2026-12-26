# coriell: array CGH of 15 Coriell cell strains (Snijders et al. 2001)

Produces the results read by `vignettes/articles/coriell.Rmd`.

## Data

- `vignettes/articles/data/coriell/coriell_snijders.csv` (made by `prepare.R`
  from the `snijders` data of the Bioconductor package GLAD, GPL-2). One row
  per strain and clone with a mapped position on chromosomes 1 to 23 and a
  finite log2 ratio: 31,238 rows, 15 strains. `state` is GLAD's `Statut`
  (-1 loss, 0 normal, 1 gain).
- Original source: Snijders, A. M. et al. (2001). Assembly of microarrays for
  genome-wide measurement of DNA copy number. Nature Genetics 29(3), 263-264,
  doi:10.1038/ng754. Supplementary Web Tables E to H (per-clone data for the 15
  strains, files `41588_2001_BFng754_MOESM9_ESM.xls` to `MOESM12`) and Web
  Table I (karyotypes and the first and last array clones of each aberration,
  `MOESM13_ESM.pdf`), downloaded 2026-10-31 from
  https://www.nature.com/articles/ng754 (Supplementary information) into
  `~/sparsenal-data/coriell/snijders2001_supplement/`
  (outside the repository). The supplementary
  files are copyright Nature Publishing Group; only factual values derived from
  them are kept here.
- SHA-256 sums of the downloaded files:

  ```
    0638e46a7af5e837312a6ebf94dff078491f530476344154f5d02139e752e5a2  41588_2001_BFng754_MOESM10_ESM.xls
    9677f18d7e640e6530dc585a668e68b51c0cb6882226f51de5a32347ca03cee2  41588_2001_BFng754_MOESM11_ESM.xls
    71035469989397642ec1efa62d6072e19b1357bc6b619e38eb2ff74070396dcf  41588_2001_BFng754_MOESM12_ESM.xls
    451e21ef51aa7d7ac75e56ea621e94cc391ee7a89333d4e82e7d49133c8c3c64  41588_2001_BFng754_MOESM13_ESM.pdf
    498fa53a7cf682d4c22049a9d87936a877e139c16dcf54c8d625d7a11f186796  41588_2001_BFng754_MOESM4_ESM.doc
    db0f037b6b56abc60ef6c81144c2c31695fdae8a53cbaeb0f3f0504fae5a2f72  41588_2001_BFng754_MOESM9_ESM.xls
  ```

- `snijders2001_webtableI.csv`: a transcription of Web Table I (one row per
  aberration). The table reports the chromosome 15 loss of GM07081 as not
  detected by the array; it has no clones and is not part of the truth.
- `coriell_truth_snijders.csv`: clone-level truth built from Web Table I by
  `provenance.R` (each aberration covers its first to last included clone).
- `coriell_karyotypes.csv`: the earlier table built from the Coriell catalog
  (kept for reference; the article uses Web Table I).

## Provenance check (`provenance.R`)

Every CSV log ratio equals the value in Web Tables E to H (31,238 of 31,238
rows; rows are matched on strain, clone name and the occurrence of that name,
and GLAD's renamed `DMPC-HF*` clones on strain, chromosome and position). The
clone states built from Web Table I equal GLAD's `Statut` on every clone of
every strain.

## Study (`run.R`, helpers in `score.R`)

- Autosomes only (the X chromosome of female strains reads 0.6 to 0.8 against
  the male reference and is labeled normal).
- Input for every method: `DNAcopy::smooth.CNA()` at its defaults
  (`smooth.region = 10`, `outlier.SD.scale = 4`, `smooth.SD.scale = 2`,
  `trim = 0.025`).
- sparsenal: `cv.sparsenal(NULL, y, penalty, D, method = "thin")` for
  `"genlasso"`, `"genmcp"` (gamma 3) and `"gentwin.b"` (tau searched jointly with
  lambda); `method = "sure"` on the same lambda path for `"genlasso"`. D is the
  chain of consecutive clones within each chromosome. Seeds from
  `make_seed("coriell", line, method)`.
- Truth-best ("oracle") point: the path point with the smallest mean squared
  error against the truth level (for TWIN, on the path at the selected tau).
- Nonconvex check: at the thinning choice, the path solution against a cold
  start at the same lambda (objective and the package's own residual).
- Diagnostic that uses the truth (not available in practice): fused lasso
  thinning rerun with `sigma` set to the standard deviation of the residuals
  from the truth level (results `sigma_diagnostic`).
- Comparator: DNAcopy 1.84.0 `segment()` at its defaults (`alpha = 0.01`,
  `nperm = 10000`, `p.method = "hybrid"`, `min.width = 2`,
  `undo.splits = "none"`). Its timing is wall time at default settings, not at
  matched accuracy (CBS does not minimize the sparsenal objective).
- Scoring rule (fixed before scoring): see `score.R`. Tolerance 2 edges,
  change point threshold 1e-4, one-to-one greedy matching.
- Timing: median of 5 runs for single path fits and DNAcopy (TWIN path: 1
  run); cross-validation timed once.

## Noise level from distant clones (`distant.R`, December 25, 2026)

- Fused lasso and generalized MCP for each strain, tuned by thinning with the
  noise standard deviation from differences of clones that are 1 or 10 apart on
  the same chromosome (`mad / sqrt(2)`); lambda.min and lambda.1se; the same
  scoring rule, with a threshold of 1e-6 for a change point. Large false jumps
  are those above two standard deviations of the noise, with the estimate from
  clones 10 apart for each method, DNAcopy included.
- The distance of 10 was the first and only one tried. It was introduced after
  the results of `run.R` had shown that the default gives too many jumps.
- Results `distant.rds`, read by the article. Run time below one minute.

## Run

From the package root, `make -f analysis/Makefile coriell` runs `run.R`,
`distant.R` and `thumb.R` on the committed data and truth files. `coriell-provenance` reruns
`provenance.R`, which needs the downloaded supplement files above.
`coriell-quick` runs two strains and writes to `analysis/coriell/output/`
(ignored by git, not read by the article). The full run took about 30 minutes
on an Apple M4 Max, almost all of it the TWIN shape search.
