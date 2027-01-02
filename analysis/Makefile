# Entry point for the analysis studies that produce article results.
# Each study adds a target here in the same change that adds its script, and a
# line in README.md. Run R through the memory guard (see README.md).

# The guard scripts limit the memory of a run and are used when they are found in
# TOOLS. Without them the scripts run directly.
TOOLS ?= $(HOME)/sparsenal-tools
guard = $(if $(wildcard $(TOOLS)/memguard.py),python3 $(TOOLS)/rslot.py -- \
	python3 $(TOOLS)/memguard.py $(1) $(or $(MGLOG),/tmp/sparsenal-mg.log) --)
GUARD = $(call guard,4000)

.PHONY: help coriell coriell-provenance coriell-quick coriell-thumb coal coal-data coal-quick coal-thumb births births-data births-thumb \
	county county-data county-quick county-thumb \
	spirometry spirometry-data spirometry-noise spirometry-quick spirometry-thumb \
	stratified stratified-data stratified-thumb \
	overlap overlap-quick \
	fusion fusion-quick \
	penalties penalties-quick \
	overlapping-groups overlapping-groups-quick \
	benchmark benchmark-quick benchmark-summary benchmark-scaling benchmark-scaling-quick \
	benchmark-census-cell benchmark-census-import benchmark-defaults benchmark-defaults-quick \
	benchmark-overlap benchmark-overlap-quick benchmark-broad benchmark-broad-quick benchmark-broad-summary \
	benchmark-census-path-summary benchmark-selection benchmark-decisions benchmark-structured benchmark-structured-quick benchmark-overlap-n \
	benchmark-fused-n benchmark-overlap-matched benchmark-accelerate benchmark-fused \
	readme readme-render logo
help:
	@echo "Targets (run from the package root: make -f analysis/Makefile <target>):"
	@echo "  coriell             Coriell study: fits, scores and thumbnail"
	@echo "  coriell-provenance  recheck the Coriell data against Snijders et al. (2001); needs the downloaded supplement"
	@echo "  coriell-quick       two-strain smoke run, output to analysis/coriell/output/"
	@echo "  coriell-thumb       Coriell gallery thumbnail from the results"
	@echo "  births              births by calendar day: fits, other periods, errors and thumbnail"
	@echo "  births-data         rebuild the daily numbers from the source files (BIRTHS=<folder>)"
	@echo "  births-thumb        births gallery thumbnail from the results"
	@echo "  coal                coal-mining disasters study: fits, splits, timing and thumbnail"
	@echo "  coal-data           rebuild the yearly counts from boot::coal"
	@echo "  coal-quick          three-split smoke run, output to analysis/coal/output/"
	@echo "  coal-thumb          coal gallery thumbnail from the results"
	@echo "  bullet-cluster      Bullet Cluster study: Poisson fused lasso on ObsID 554 and the stack, kernel comparator, timing and thumbnail"
	@echo "  bullet-cluster-data rebuild the count and exposure grids from the converted Chandra event files (see its README)"
	@echo "  bullet-cluster-quick short-path smoke run, output to analysis/bullet-cluster/output/"
	@echo "  bullet-cluster-thumb Bullet Cluster gallery thumbnail from the results"
	@echo "  bullet-cluster-timing rerun only the timings of the existing results (for an idle machine)"
	@echo "  county              county study: fits, borders, comparators, timing and thumbnail"
	@echo "  county-data         rebuild the county table, graph and map outlines from the raw Census files"
	@echo "  county-quick        fused lasso and genMCP smoke run, output to analysis/county/output/"
	@echo "  county-thumb        county gallery thumbnail from the results"
	@echo "  spirometry          NHANES spirometry study: additive fits, placebo and stability checks, inference, comparators and thumbnail"
	@echo "  spirometry-data     recheck the prepared spirometry table against the NHANES files"
	@echo "  spirometry-noise    response-independent numerical check of each predictor (pure-noise response)"
	@echo "  spirometry-quick    reduced smoke run, output to analysis/spirometry/output/quick/"
	@echo "  spirometry-thumb    spirometry gallery thumbnail from the results"
	@echo "  stratified          county uninsured rates with slopes shared among states: fit, 20 random splits and thumbnail"
	@echo "  stratified-data     rebuild the county table and state edges from the raw SAHIE, ERS and Census files"
	@echo "  stratified-thumb    stratified gallery thumbnail from the results"
	@echo "  overlap             diabetes main effects and interactions: latent and direct overlapping group lasso, hierNet, splits, CVXR check and timing"
	@echo "  overlap-quick       three-split smoke run, output to analysis/overlap/output/"
	@echo "  fusion              fusion penalties: county prediction, heart image, joint fusion, words on a tree"
	@echo "  fusion-quick        two replicates, output to analysis/fusion/output/"
	@echo "  penalties           lasso, MCP and TWIN by correlation pattern and sample size (about 40 minutes)"
	@echo "  penalties-quick     two datasets, output to analysis/penalties/output/"
	@echo "  overlapping-groups  overlapping group penalties: rectangle, image, sets of genes, concrete strength"
	@echo "  overlapping-groups-quick reduced smoke run, output to analysis/overlapping-groups/output/"
	@echo "  benchmark           matched-accuracy speed benchmark against glmnet, grpreg, ncvreg, SSLASSO and genlasso, then its summary"
	@echo "  benchmark-quick     reduced smoke run, output to analysis/benchmark/output/quick/"
	@echo "  benchmark-summary   rebuild the benchmark results file from the cached blocks"
	@echo "  benchmark-scaling   time to matched accuracy as n and p grow (README scaling figures); several hours"
	@echo "  benchmark-scaling-quick  reduced smoke run, output to analysis/benchmark/output/scaling-quick/"
	@echo "  benchmark-census-cell CELL=<id>  one lasso census cell (census/census.R; list ids with --list), then PAR=1 adds the multithreaded CV arm"
	@echo "  benchmark-census-import  census and overlap blocks into results/benchmark/census.rds (CELLS=, PARDIR=, OVL= override the block folders)"
	@echo "  benchmark-overlap   overlapping group lasso at matched accuracy against vennLasso, gglasso, sparsegl and adelie (12 designs, one process each); quiet machine"
	@echo "  benchmark-overlap-quick  Venn design with 5 lambdas and one timing run, output to analysis/benchmark/output/overlap-quick/"
	@echo "  benchmark-structured  fused lasso, trend filtering, overlapping groups, group MCP, sparse group lasso and Cox lasso against every package that fits them (one process per problem); quiet machine"
	@echo "  benchmark-structured-quick  5 lambdas, one run and a 20 s cap, output to analysis/benchmark/output/structured-quick/"
	@echo "  benchmark-overlap-n  direct overlapping group lasso against vennLasso for n from 1,000 to 100,000 (one process per family and n); quiet machine, about two hours"
	@echo "  benchmark-fused-n   fused lasso on trees, grids, maps, lines, images, signals and trends as n and p grow (one process per package and size); quiet machine, several hours"
	@echo "  benchmark-overlap-matched  the direct overlapping group lasso with vennLasso at tighter tolerances (one process per family and n); quiet machine, about two hours"
	@echo "  benchmark-accelerate  sparsenal with Apple's Accelerate library off and on at every scaling point (one process per point); Mac with an Apple processor, quiet machine"
	@echo "  benchmark-fused     fused lasso scaling points of sparsenal and fusednet into results/benchmark/scaling.rds; needs benchmark-defaults, quiet machine"
	@echo "  benchmark-defaults  accuracy and time at each package's default (scaling points and census lasso cells); quiet machine"
	@echo "  benchmark-defaults-quick  reduced smoke run, output to analysis/benchmark/output/defaults-quick/"
	@echo "  benchmark-broad     speed against every major package (census lasso cells, lasso and group lasso scaling points, default fits), then its summary; quiet machine, about 15 hours"
	@echo "  benchmark-broad-quick  reduced smoke run of the same stages, output to the -quick folders"
	@echo "  benchmark-broad-summary  README table and figure, results/benchmark/broad.rds, from the cached blocks"
	@echo "  benchmark-census-path-summary  lasso census path cells of every package into results/benchmark/census_path.rds (README census figure, benchmark article)"
	@echo "  benchmark-selection selected sets on the lasso paths (requires benchmark-scaling)"
	@echo "  benchmark-decisions lasso prediction and model selection (requires benchmark-selection)"
	@echo "  readme              README figures and facts (null simulation included), then render README.Rmd"
	@echo "  readme-render       render README.Rmd from the existing figures and facts"
	@echo "  logo                package hex sticker (man/figures/logo.png)"
	@echo "  ames                house prices with Huber loss: 40 random splits, flagged sales and thumbnail"
	@echo "  ames-thumb          house price gallery thumbnail from the results"

# Coriell array CGH study (vignettes/articles/coriell.Rmd). Runs on a clean
# checkout: it reads the committed data and truth files.
coriell:
	$(GUARD) Rscript analysis/coriell/run.R
	$(GUARD) Rscript analysis/coriell/distant.R
	$(GUARD) Rscript analysis/coriell/thumb.R

coriell-provenance:
	$(GUARD) Rscript analysis/coriell/provenance.R

coriell-thumb:
	$(GUARD) Rscript analysis/coriell/thumb.R

coriell-quick:
	$(GUARD) Rscript analysis/coriell/run.R --quick

# Coal-mining disasters study (vignettes/articles/coal.Rmd). Reads the
# committed yearly counts; coal-data rebuilds them from boot::coal.
coal:
	$(GUARD) Rscript analysis/coal/run.R
	$(GUARD) Rscript analysis/coal/thumb.R

coal-data:
	$(GUARD) Rscript analysis/coal/prepare.R

coal-quick:
	$(GUARD) Rscript analysis/coal/run.R --quick

coal-thumb:
	$(GUARD) Rscript analysis/coal/thumb.R

# Births by calendar day (vignettes/articles/births.Rmd). Reads the committed
# daily numbers; births-data rebuilds them from the two source files, whose
# folder is given as BIRTHS=<folder>.
births:
	$(GUARD) Rscript analysis/births/run.R
	$(GUARD) Rscript analysis/births/thumb.R

births-data:
	$(GUARD) Rscript analysis/births/prepare.R $(BIRTHS)

births-thumb:
	$(GUARD) Rscript analysis/births/thumb.R

# Bullet Cluster study (vignettes/articles/bullet-cluster.Rmd). Reads the
# committed count and exposure grids; bullet-cluster-data rebuilds them from
# the Chandra event files converted by fits2bin.py (see the study README).
.PHONY: bullet-cluster bullet-cluster-data bullet-cluster-quick bullet-cluster-thumb bullet-cluster-timing
bullet-cluster:
	$(GUARD) Rscript analysis/bullet-cluster/run.R
	$(GUARD) Rscript analysis/bullet-cluster/thumb.R

bullet-cluster-data:
	$(GUARD) Rscript analysis/bullet-cluster/prepare.R

bullet-cluster-quick:
	$(GUARD) Rscript analysis/bullet-cluster/run.R --quick

bullet-cluster-thumb:
	$(GUARD) Rscript analysis/bullet-cluster/thumb.R

bullet-cluster-timing:
	$(GUARD) Rscript analysis/bullet-cluster/run.R --timing-only

# County Medicaid-border study (vignettes/articles/county.Rmd). Reads the
# committed county table and edge list; county-data rebuilds them from the raw
# Census files (outside the repository, see analysis/county/README.md).
# The county run gets a higher memory cap: its genlasso and CVXR comparisons
# peaked above 4000 MB (2026-11-09).
COUNTY_GUARD = $(call guard,6000)

county:
	$(COUNTY_GUARD) Rscript analysis/county/run.R
	$(GUARD) Rscript analysis/county/nonconvex_check.R
	$(GUARD) Rscript analysis/county/holdout.R
	$(GUARD) Rscript analysis/county/thumb.R

county-data:
	$(GUARD) Rscript analysis/county/prepare.R

county-quick:
	$(GUARD) Rscript analysis/county/run.R --quick

county-thumb:
	$(GUARD) Rscript analysis/county/thumb.R

# NHANES spirometry study (vignettes/articles/spirometry.Rmd). Reads the
# committed prepared table; spirometry-data rechecks it against the NHANES
# files (outside the repository, see analysis/spirometry/README.md). The full
# run takes a few hours; its blocks are cached in analysis/spirometry/output/full/.
spirometry:
	$(GUARD) Rscript analysis/spirometry/run.R
	$(GUARD) Rscript analysis/spirometry/thumb.R

spirometry-data:
	$(GUARD) Rscript analysis/spirometry/prepare.R

spirometry-noise:
	$(GUARD) Rscript analysis/spirometry/noise_check.R

spirometry-quick:
	$(GUARD) Rscript analysis/spirometry/run.R --quick

spirometry-thumb:
	$(GUARD) Rscript analysis/spirometry/thumb.R

# County uninsured rates by state (vignettes/articles/stratified.Rmd). Reads
# the committed county table; stratified-data rebuilds it from the raw files
# (outside the repository, see analysis/stratified/README.md). The run takes
# about 15 minutes.
stratified:
	$(GUARD) Rscript analysis/stratified/run.R
	$(GUARD) Rscript analysis/stratified/thumb.R

stratified-data:
	$(GUARD) Rscript analysis/stratified/prepare.R

stratified-thumb:
	$(GUARD) Rscript analysis/stratified/thumb.R

# Latent versus direct overlapping group lasso on diabetes main effects and
# interactions (section Main effects and interactions of vignettes/articles/overlapping-groups.Rmd). Loads the data from the lars
# package (analysis-only dependency); the article reads only the results file.
# The full run takes about 30 minutes; before timing it waits until no other R
# process is running.
overlap:
	$(GUARD) Rscript analysis/overlap/run.R

overlap-quick:
	$(GUARD) Rscript analysis/overlap/run.R --quick

# Fusion penalties (vignettes/articles/fusion.Rmd). The words block reads the
# data of the CRAN package rare (installed, or in the folder RARE_DATA).
fusion:
	$(GUARD) Rscript analysis/fusion/run.R

fusion-quick:
	$(GUARD) Rscript analysis/fusion/run.R --quick

# Comparison of the lasso, MCP and TWIN (vignettes/articles/penalties.Rmd). Four
# processes share the datasets; each part continues where it stopped.
PARTS = 1 2 3 4
penalties:
	for m in "" "--many"; do \
	  for i in $(PARTS); do $(GUARD) Rscript analysis/penalties/run.R $$m --part=$$i/4 & done; wait; \
	  $(GUARD) Rscript analysis/penalties/run.R $$m --merge=4 || exit 1; \
	done
	$(GUARD) Rscript analysis/penalties/minima.R

penalties-quick:
	$(GUARD) Rscript analysis/penalties/run.R --quick
	$(GUARD) Rscript analysis/penalties/run.R --quick --merge=1

# Overlapping group penalties (vignettes/articles/overlapping-groups.Rmd).
overlapping-groups:
	$(GUARD) Rscript analysis/overlapping-groups/run.R

overlapping-groups-quick:
	$(GUARD) Rscript analysis/overlapping-groups/run.R --quick

# Matched-accuracy speed benchmark (vignettes/articles/benchmark.Rmd and the
# package README). Simulated data; no other heavy job should run meanwhile,
# because the results are wall times. The full run takes about four hours; its
# blocks are cached in analysis/benchmark/output/full/. The memory cap is
# higher than the default because the largest design holds several copies of
# a 10,000 x 2,000 matrix.
BENCH_GUARD = $(call guard,6000)

benchmark:
	$(BENCH_GUARD) Rscript analysis/benchmark/run.R
	$(GUARD) Rscript analysis/benchmark/summarize.R

benchmark-quick:
	$(BENCH_GUARD) Rscript analysis/benchmark/run.R --quick
	$(GUARD) Rscript analysis/benchmark/summarize.R --quick

benchmark-summary:
	$(GUARD) Rscript analysis/benchmark/summarize.R

# Scaling in n and p at matched accuracy (README scaling figure); several hours.
benchmark-scaling:
	$(call guard,9000) Rscript analysis/benchmark/scaling.R --retime=targets --max-n=100000
	$(call guard,9000) Rscript analysis/benchmark/defaults.R --part=scaling --max-n=100000
	$(GUARD) Rscript analysis/benchmark/summarize_scaling.R

benchmark-scaling-quick:
	$(BENCH_GUARD) Rscript analysis/benchmark/scaling.R --quick --retime=targets
	$(BENCH_GUARD) Rscript analysis/benchmark/defaults.R --quick --part=scaling
	$(GUARD) Rscript analysis/benchmark/summarize_scaling.R --quick

# Lasso census (README speed figure and the benchmark article's
# lasso and cross-validation tables). One cell per process; wall times, so run
# on a quiet machine. CV cells take up to about 15 minutes (Gaussian large).
# QUIET_WAIT waits, rechecking every minute, until no other R process uses more
# than 50 percent of a core (each timing also records any other busy R process).
QUIET_WAIT = while ps -axo pcpu=,comm= | awk '$$2 ~ /(\/R|Rscript)$$/ && $$1 > 50 {f = 1} END {exit !f}'; do \
	echo "another R process is busy; waiting 60 s"; sleep 60; done
benchmark-census-cell:
	$(QUIET_WAIT)
	$(BENCH_GUARD) Rscript analysis/benchmark/census/census.R --cell=$(CELL)
	$(if $(PAR),$(QUIET_WAIT))
	$(if $(PAR),$(BENCH_GUARD) Rscript analysis/benchmark/census/par_arm.R --cell=$(CELL))

benchmark-census-import:
	$(GUARD) Rscript analysis/benchmark/import_census.R $(if $(CELLS),--cells=$(CELLS)) $(if $(PARDIR),--par=$(PARDIR)) $(if $(OVL),--overlap=$(OVL))

# Overlapping group lasso (benchmark article). One design and
# family per process; each run waits until no other R process is busy before
# every timing sample. Needs vennLasso 0.2.0, gglasso, sparsegl, adelie, and
# lars for the diabetes data. The memory cap is higher because the latent
# designs hold the expanded design matrix (tall_big: n = 50,000).
OVL_GUARD = $(call guard,10000)
OVL = $(OVL_GUARD) Rscript analysis/benchmark/overlap/bench.R
benchmark-overlap:
	$(OVL) venn gaussian direct,latent 0.01 0.01
	$(OVL) diab_anc gaussian direct,latent 0.01 0.01
	$(OVL) diab_desc gaussian direct,latent 0.01 0.01
	$(OVL) nested gaussian direct,latent 0.01 0.01
	$(OVL) random gaussian direct,latent 0.01 0.01
	$(OVL) tall_win gaussian direct,latent 0.001 0.001
	$(OVL) wide_win gaussian direct,latent 0.25 0.25
	$(OVL) venn binomial latent 0.02 0.02
	$(OVL) tall_win binomial latent 0.01 0.01
	$(OVL) large_win gaussian direct,latent 0.001 0.001 20 3600
	$(OVL) tall_big gaussian latent 0.001 0.001 20 3600
	$(OVL) wide_big gaussian latent 0.25 0.25 20 3600

benchmark-overlap-quick:
	OVERLAP_OUT=analysis/benchmark/output/overlap-quick OVERLAP_NO_WAIT=1 OVERLAP_REPS=1 \
	  $(OVL) venn gaussian direct,latent 0.01 0.01 5 30

# Structured penalties: time and objective of each package at its default
# setting (README). One process per problem. Needs genlasso, fusednet,
# quadrupen, flsa, vennLasso, gglasso, sparsegl, adelie, penalized, grpreg,
# glmnet and ncvreg.
STRUCTURED = line_tall line_wide line_logistic grid image signal trend overlap_direct_tall overlap_direct_wide \
	overlap_latent_tall overlap_latent_wide overlap_direct_logistic overlap_latent_logistic \
	line_logistic_small groupmcp_tall groupmcp_wide sgl_tall sgl_wide cox_tall cox_wide line_cox overlap_direct_cox
benchmark-structured:
	for c in $(STRUCTURED); do \
	  $(QUIET_WAIT); $(BENCH_GUARD) Rscript analysis/benchmark/structured.R $$c; \
	done
	$(GUARD) Rscript analysis/benchmark/structured.R --merge

benchmark-structured-quick:
	$(BENCH_GUARD) Rscript analysis/benchmark/structured.R --quick

# Direct overlapping group lasso as n grows, against vennLasso (benchmark
# article). Blocks in output/overlap_n/. Needs vennLasso.
benchmark-overlap-n:
	for n in 1000 3000 10000 30000 100000; do for f in gaussian binomial cox; do \
	  $(QUIET_WAIT); $(BENCH_GUARD) Rscript analysis/benchmark/structured.R --overlap-n $$f $$n; \
	done; done
	$(GUARD) Rscript analysis/benchmark/structured.R --overlap-n --merge

# Fused lasso for each pattern and size, one package per process, stopped after
# 10 minutes (README and benchmark article). Blocks in output/fused_n/; a size
# with a block is not timed again. The limit of 25 minutes ends runs that do not
# respond to the first one. Needs genlasso, fusednet, flsa and GNU timeout.
benchmark-fused-n:
	Rscript analysis/benchmark/structured.R --fused-n --list | while read k n p s; do \
	  test -f analysis/benchmark/output/fused_n/$${k}_$${n}_$${p}__$$s.rds && continue; \
	  $(QUIET_WAIT); timeout 1500 $(BENCH_GUARD) Rscript analysis/benchmark/structured.R --fused-n $$k $$n $$p $$s < /dev/null; \
	done
	$(GUARD) Rscript analysis/benchmark/structured.R --fused-n --merge

# The first data set of each size of benchmark-overlap-n, with vennLasso at
# tighter tolerances until its objective is within 1e-6 of the smallest one
# (README and benchmark article). Blocks in output/overlap_matched/.
benchmark-overlap-matched:
	for n in 1000 3000 10000 30000 100000; do for f in gaussian binomial cox; do \
	  $(QUIET_WAIT); $(BENCH_GUARD) Rscript analysis/benchmark/overlap_matched.R $$f $$n; \
	done; done
	$(GUARD) Rscript analysis/benchmark/overlap_matched.R --merge

# The gain from Apple's Accelerate library (benchmark article). Blocks in
# output/accelerate/. The Linux blocks of the same table come from
# accelerate.R --linux=<BLAS> <point> run on Linux and copied to that folder.
KEYS = lasso_gaussian lasso_binomial group_gaussian mcp_gaussian huber_lasso
APPLE_POINTS = $(foreach k,$(KEYS),$(foreach n,1000 3000 10000 30000 100000,$(k)_n$(n)_p1000) \
	$(foreach p,3000 10000 30000,$(k)_n1000_p$(p))) $(FUSED_POINTS)
FUSED_POINTS = $(foreach n,1000 3000 10000 30000 100000,fused_regression_n$(n)_p500) \
	$(foreach p,100 300 1000 3000,fused_regression_n3000_p$(p)) $(foreach n,1000 3000 10000 30000 100000,fused_signal_n$(n)_p$(n))
benchmark-accelerate:
	for c in $(APPLE_POINTS); do \
	  $(QUIET_WAIT); $(call guard,9000) Rscript analysis/benchmark/accelerate.R $$c || exit 1; \
	done
	$(GUARD) Rscript analysis/benchmark/accelerate.R --merge

# sparsenal and fusednet on the fused lasso points, timed in one session. genlasso's
# times are kept, because its longest path takes about eight minutes.
benchmark-fused:
	$(QUIET_WAIT)
	$(BENCH_GUARD) Rscript analysis/benchmark/scaling.R --keys=fused_signal,fused_regression --solvers=sparsenal,fusednet --out=scaling-fused --max-n=100000 --retime=targets
	$(GUARD) Rscript analysis/benchmark/refresh_fused.R --blocks=analysis/benchmark/output/scaling-fused --defaults=analysis/benchmark/output/defaults/scaling

# Accuracy and time at each package's default setting (README table and the
# top rows of the scaling figures). Wall times; quiet machine; about 1 to 2 hours
# when the scaling reference blocks are cached.
benchmark-defaults:
	$(call guard,9000) Rscript analysis/benchmark/defaults.R --max-n=100000

benchmark-defaults-quick:
	$(BENCH_GUARD) Rscript analysis/benchmark/defaults.R --quick

# Speed against every major package (README table and figure, benchmark
# article). The comparator set is BENCH_COMPARATORS in census/comp.R. Stages:
# the lasso census path cells with every package of the set, written to
# output/census-broad/ (one cell per process); the lasso, binomial lasso and
# group lasso scaling points with every package timed in one session, written
# to output/scaling-broad/; the default-setting fits of the added packages
# (defaults.R, which reuses its cached blocks); then the summary. Wall times;
# quiet machine; about 15 hours (estimate from the quick runs).
# Same cells and order as BENCH_BROAD_CELLS in census/comp.R; the Gaussian large cell, the longest, runs last.
BROAD_CELLS = $(foreach d,easy corr wide tall sparse tecator,lasso__gaussian__$(d)____path) \
	$(foreach d,easy corr wide tall large sepa sparse tecator,lasso__binomial__$(d)____path) \
	$(foreach d,easy corr wide tall sparse,lasso__poisson__$(d)____path) lasso__gaussian__large____path
BROAD_KEYS = lasso_gaussian,lasso_binomial,group_gaussian
benchmark-broad:
	for c in $(BROAD_CELLS); do \
	  $(QUIET_WAIT); CENSUS_OUT=analysis/benchmark/output/census-broad $(BENCH_GUARD) Rscript analysis/benchmark/census/census.R --cell=$$c --guards; \
	done
	$(QUIET_WAIT)
	$(BENCH_GUARD) Rscript analysis/benchmark/scaling.R --keys=$(BROAD_KEYS) --out=scaling-broad --retime=qualifying --guards
	$(QUIET_WAIT)
	$(BENCH_GUARD) Rscript analysis/benchmark/defaults.R --broad
	$(GUARD) Rscript analysis/benchmark/broad_summary.R

benchmark-broad-quick:
	CENSUS_OUT=analysis/benchmark/output/census-broad $(BENCH_GUARD) Rscript analysis/benchmark/census/census.R --cell=lasso__gaussian__large____path --quick --guards
	CENSUS_OUT=analysis/benchmark/output/census-broad $(BENCH_GUARD) Rscript analysis/benchmark/census/census.R --cell=lasso__binomial__wide____path --quick --guards
	CENSUS_OUT=analysis/benchmark/output/census-broad $(BENCH_GUARD) Rscript analysis/benchmark/census/census.R --cell=lasso__poisson__sparse____path --quick --guards
	$(BENCH_GUARD) Rscript analysis/benchmark/scaling.R --quick --keys=$(BROAD_KEYS) --out=scaling-broad --retime=qualifying --guards
	$(GUARD) Rscript analysis/benchmark/broad_summary.R --quick

benchmark-broad-summary:
	$(GUARD) Rscript analysis/benchmark/broad_summary.R

# The lasso census path cells of the broad stage, every package, at matched
# accuracy, matched objective and default settings (README census figure and
# the benchmark article's census tables), from output/census-broad/cells/.
benchmark-census-path-summary:
	$(GUARD) Rscript analysis/benchmark/census/summarize_path.R

# Selection check (README speed section): refits ten lasso scaling points on
# the lambda grids of their references (output/scaling/<point>__reference.rds),
# compares the selected sets with the reference's at every lambda, and writes
# results/benchmark/selection.rds. Blocks in output/selection/; about 5 minutes.
benchmark-selection:
	$(BENCH_GUARD) Rscript analysis/benchmark/selection/study.R
	$(GUARD) Rscript analysis/benchmark/selection/summarize_study.R
	$(GUARD) Rscript analysis/benchmark/summarize_selection.R

# User decisions in the lasso study. Run the ten selection checks first.
benchmark-decisions:
	$(BENCH_GUARD) Rscript analysis/benchmark/selection/decisions.R

# Package README (README.Rmd at the package root). figures.R draws the
# inference figure (its null simulation takes about 10 minutes) and writes the
# facts the README reads; structures_fig.R draws the opening figure;
# penalty_icons.R the pictures in the penalty table;
# speed_fig.R draws the graph and relative time figures at both widths from
# benchmark-fused-n and benchmark-scaling. time_fig.R uses benchmark-scaling
# for time against n. structured_fig.R uses benchmark-structured.

readme:
	$(GUARD) Rscript analysis/readme/figures.R
	$(GUARD) Rscript analysis/readme/structures_fig.R
	$(GUARD) Rscript analysis/readme/penalty_icons.R
	$(GUARD) Rscript analysis/readme/speed_fig.R
	$(GUARD) Rscript analysis/readme/time_fig.R
	$(GUARD) Rscript analysis/readme/structured_fig.R
	$(GUARD) Rscript -e 'rmarkdown::render("README.Rmd", output_format = rmarkdown::github_document(html_preview = FALSE), quiet = TRUE)'

readme-render:
	$(GUARD) Rscript -e 'rmarkdown::render("README.Rmd", output_format = rmarkdown::github_document(html_preview = FALSE), quiet = TRUE)'

# Package hex sticker (man/figures/logo.png), used by the README header and pkgdown.
logo:
	$(GUARD) Rscript analysis/readme/logo.R

# House prices with Huber loss (vignettes/articles/house-prices.Rmd). Reads the
# committed data; about 10 minutes.
.PHONY: ames ames-thumb
ames:
	$(GUARD) Rscript analysis/ames/run.R
	$(GUARD) Rscript analysis/ames/thumb.R

ames-thumb:
	$(GUARD) Rscript analysis/ames/thumb.R
