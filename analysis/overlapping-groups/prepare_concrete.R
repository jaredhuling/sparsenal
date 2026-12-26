# Concrete strength data: rebuild the prepared table from the UCI archive and
# check it against the committed copy.
#
#   Rscript analysis/overlapping-groups/prepare_concrete.R [--write]
# Run from the package root under the memory guard. Needs readxl. The archive is
# read from ~/sparsenal-data/concrete/ (outside the
# repository; downloaded there if absent). Without --write the script only
# checks that the reconstruction equals
# vignettes/articles/data/concrete/concrete-strength.csv; with --write it
# rewrites that file. The steps are column names, removal of exact duplicate
# records, recipe identifiers, and a recipe-level split (columns `role` and
# `fold`, not used by the overlapping-groups article) drawn with set.seed(2026102201) when the table was
# first prepared on 2026-10-22.
raw_dir <- path.expand("~/sparsenal-data/concrete")
archive <- file.path(raw_dir, "concrete+compressive+strength.zip")
url <- "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
expected_sha <- "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
out <- file.path("vignettes", "articles", "data", "concrete", "concrete-strength.csv")
write <- "--write" %in% commandArgs(trailingOnly = TRUE)

dir.create(raw_dir, showWarnings = FALSE, recursive = TRUE)
if (!file.exists(archive)) utils::download.file(url, archive, mode = "wb")
sha <- system2("shasum", c("-a", "256", shQuote(archive)), stdout = TRUE)
stopifnot(identical(strsplit(sha, " ")[[1]][1], expected_sha))
ex <- file.path(tempdir(), "concrete-raw")
dir.create(ex, showWarnings = FALSE)
utils::unzip(archive, exdir = ex)
d <- as.data.frame(readxl::read_excel(file.path(ex, "Concrete_Data.xls")))
names(d) <- c("cement", "slag", "fly_ash", "water", "plasticizer",
              "coarse_aggregate", "fine_aggregate", "age_days", "strength_mpa")
d$row_id <- seq_len(nrow(d))
d <- d[!duplicated(d[seq_len(9L)]), ]
key <- do.call(paste, c(d[seq_len(7L)], sep = "|"))
d$recipe <- match(key, unique(key))
set.seed(2026102201)   # the seed of the original preparation, kept so the split is reproduced
recipes <- sample(sort(unique(d$recipe)))
g <- length(recipes)
selection_recipes <- recipes[seq_len(floor(0.6 * g))]
inference_recipes <- recipes[seq.int(floor(0.6 * g) + 1L, floor(0.8 * g))]
test_recipes <- setdiff(recipes, c(selection_recipes, inference_recipes))
inference_rows <- vapply(inference_recipes, function(id) {
  rows <- which(d$recipe == id)
  rows[sample.int(length(rows), 1L)]
}, integer(1))
d$role <- ifelse(d$recipe %in% selection_recipes, "selection",
                 ifelse(d$recipe %in% test_recipes, "test", "inference_unused"))
d$role[inference_rows] <- "inference"
fold_map <- stats::setNames(sample(rep(1:3, length.out = length(selection_recipes))), selection_recipes)
d$fold <- unname(fold_map[as.character(d$recipe)])
stopifnot(nrow(d) == 1005L, max(d$recipe) == 428L,
          length(unique(d$recipe[d$role == "inference"])) == sum(d$role == "inference"))

if (write) {
  utils::write.csv(d, out, row.names = FALSE)
  cat("wrote", out, "\n")
} else {
  old <- utils::read.csv(out, stringsAsFactors = FALSE)
  rownames(d) <- NULL
  stopifnot(identical(names(old), names(d)), nrow(old) == nrow(d),
            isTRUE(all.equal(old[, 1:9], d[, 1:9], check.attributes = FALSE, tolerance = 1e-12)),
            identical(old$row_id, d$row_id), identical(old$recipe, d$recipe),
            identical(old$role, d$role), identical(as.integer(old$fold), as.integer(d$fold)))
  cat("reconstruction matches", out, "\n")
}
