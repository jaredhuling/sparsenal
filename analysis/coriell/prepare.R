# Prepares the Coriell array CGH data used by vignettes/articles/coriell.Rmd.
#
# Source: the `snijders` data of the Bioconductor package GLAD (version 2.76.0,
# GPL-2; Hupe et al. 2004), the 15 cell strains of Snijders et al. (2001,
# Nature Genetics 29:263-264). Each strain was hybridized against normal
# reference DNA on an array of about 2,300 BAC clones; LogRatio is the
# normalized log2 test/reference ratio. Statut is GLAD's gain/normal/loss call
# (decoded below to state -1/0/1), which agrees with the strains' karyotypes
# except two changes below array resolution (vignettes/articles/data/coriell/coriell_karyotypes.csv).
#
#   Rscript analysis/coriell/prepare.R <path to GLAD data/snijders.RData>
# writes vignettes/articles/data/coriell/coriell_snijders.csv (one row per line
# and clone with a measured log ratio).
args <- commandArgs(trailingOnly = TRUE)
env <- new.env()
load(args[1], envir = env)
lines <- sort(ls(env))
stopifnot(length(lines) == 15L)
out <- do.call(rbind, lapply(lines, function(nm) {
  d <- get(nm, envir = env)
  d <- d[is.finite(d$LogRatio) & is.finite(d$Chromosome), ]
  d <- d[order(d$Chromosome, d$PosOrder), ]
  # Statut is a factor with levels "Monosomy", "Normal" and "Trisomy" (not
  # documented in GLAD's help page); the printout checks each class's median.
  cls <- as.character(d$Statut)
  map <- c(Monosomy = -1L, Normal = 0L, Trisomy = 1L)
  if (!all(cls %in% names(map))) stop("unexpected Statut label in ", nm)
  state <- unname(map[cls])
  tab <- table(cls)
  for (k in names(tab)) cat(sprintf("%s class %s: %d clones, median %.2f -> state %+d\n", toupper(nm), k,
    tab[[k]], stats::median(d$LogRatio[cls == k]), map[[k]]))
  data.frame(line = toupper(nm), clone = as.character(d$BAC), chromosome = as.integer(d$Chromosome),
             order = as.integer(d$PosOrder), position_kb = d$PosBase, log2ratio = round(d$LogRatio, 6),
             state = unname(state), stringsAsFactors = FALSE)
}))
dest <- file.path("vignettes", "articles", "data", "coriell", "coriell_snijders.csv")
utils::write.csv(out, dest, row.names = FALSE)
cat(sprintf("wrote %s: %d rows, %d lines, clones per line %s\n", dest, nrow(out), length(unique(out$line)),
            paste(range(table(out$line)), collapse = "-")))
print(table(out$line, out$state))
