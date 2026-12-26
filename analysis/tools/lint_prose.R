# lint_prose(file) -> data.frame(line, rule, text)
# Prose rules apply outside YAML front matter, fenced code (any fence of three
# or more backticks or tildes), inline code spans, inline and display math, and
# HTML <style> blocks. Rule guarded-suggests inspects code chunks: a library()
# call or a pkg:: use of a Suggests package must sit under a non-negated
# has_pkg("pkg") guard (an if() around it, or a chunk option eval = has_pkg()).
# Chunks with eval = FALSE are not inspected.

lint_prose <- function(file, description = NULL) {
  lines <- readLines(file, warn = FALSE, encoding = "UTF-8")
  if (is.null(description)) {
    d <- normalizePath(dirname(file), mustWork = TRUE)
    repeat {
      if (file.exists(file.path(d, "DESCRIPTION"))) break
      if (identical(dirname(d), d)) { d <- NULL; break }
      d <- dirname(d)
    }
    description <- if (is.null(d)) NULL else file.path(d, "DESCRIPTION")
  }
  read_field <- function(f) {
    if (is.null(description) || !file.exists(description)) return(character())
    s <- read.dcf(description, fields = f)[1, 1]
    if (is.na(s)) return(character())
    x <- trimws(sub("\\(.*\\)", "", strsplit(gsub("\n", " ", s), ",")[[1]]))
    x[nzchar(x)]
  }
  # knitr and rmarkdown build the vignettes, so they are present whenever a
  # vignette is rendered and need no guard.
  suggests <- setdiff(read_field("Suggests"),
                      c(read_field("Imports"), "sparsenal", "knitr", "rmarkdown"))

  prose_rules <- list(
    dash = "\u2014|\u2013",
    `second-person` = "\\byou(r)?\\b",
    exclaim = "!",
    `impersonal-one` = "\\bone (can|may|should|must)\\b",
    banned = paste0("\\b(ship(s|ped|ping)?|seamless(ly)?|crucial(ly)?|powerful(ly)?|",
                    "state-of-the-art|best-in-class|blazing(ly)?)\\b|",
                    # leverage is banned only as a verb, so the statistical
                    # noun (leverage of an observation) passes
                    "\\bleverag(e|es|ed)\\s+(the|its|our|this|these|a|an|their)\\b|",
                    "\\bleveraging\\b")
  )
  # Guards named in a piece of R code, ignoring negated has_pkg() calls.
  guards_in <- function(txt) {
    txt <- gsub("!\\s*has_pkg\\(\\s*[\"'][^\"']+[\"']\\s*\\)", "", txt)
    m <- regmatches(txt, gregexpr("has_pkg\\(\\s*[\"']([^\"']+)[\"']\\s*\\)", txt))[[1]]
    sub("has_pkg\\(\\s*[\"']([^\"']+)[\"']\\s*\\)", "\\1", m)
  }

  out <- list()
  add <- function(i, rule) out[[length(out) + 1L]] <<- data.frame(
    line = i, rule = rule, text = lines[i], stringsAsFactors = FALSE)

  in_yaml <- length(lines) > 0 && grepl("^---\\s*$", lines[1])
  in_chunk <- FALSE; in_style <- FALSE; in_display <- FALSE
  fence_char <- ""; fence_len <- 0L; chunk_is_r <- FALSE; chunk_runs <- TRUE
  chunk_guard <- character(); active <- list(); depth <- 0L
  for (i in seq_along(lines)) {
    ln <- lines[i]
    if (i == 1L && in_yaml) next
    if (in_yaml) { if (grepl("^(---|\\.\\.\\.)\\s*$", ln)) in_yaml <- FALSE; next }
    if (!in_chunk && !in_display) {
      f <- regmatches(ln, regexec("^\\s*(`{3,}|~{3,})(.*)$", ln))[[1]]
      if (length(f) == 3) {
        in_chunk <- TRUE; fence_char <- substr(f[2], 1, 1); fence_len <- nchar(f[2])
        depth <- 0L; active <- list(); chunk_guard <- character()
        chunk_is_r <- fence_len == 3L && grepl("^\\s*\\{\\s*r\\b", f[3])
        chunk_runs <- !grepl("eval\\s*=\\s*FALSE\\b", f[3])
        if (chunk_is_r && grepl("eval\\s*=", f[3]))
          chunk_guard <- guards_in(sub(".*eval\\s*=", "", f[3]))
        next
      }
    }
    if (in_chunk) {
      close_re <- paste0("^\\s*\\", fence_char, "{", fence_len, ",}\\s*$")
      if (grepl(close_re, ln)) { in_chunk <- FALSE; next }
      if (!chunk_is_r || !chunk_runs) next
      code <- sub("#.*$", "", ln)
      new_guard <- guards_in(sub(".*?(if\\s*\\()", "\\1", code, perl = TRUE))
      if (!grepl("\\bif\\s*\\(", code)) new_guard <- character()
      pk <- character()
      lib <- regmatches(code, gregexpr(
        "\\b(library|require|loadNamespace|requireNamespace)\\(\\s*[\"']?[A-Za-z0-9.]+", code))[[1]]
      pk <- c(pk, sub(".*\\(\\s*[\"']?", "", lib))
      cc <- regmatches(code, gregexpr("\\b[A-Za-z][A-Za-z0-9.]*:::?", code))[[1]]
      pk <- c(pk, sub(":+$", "", cc))
      for (p in unique(pk)) {
        if (p %in% suggests) {
          guarded <- p %in% chunk_guard || p %in% new_guard ||
            any(vapply(active, function(a) a$pkg %in% p, NA))
          if (!guarded) { add(i, "guarded-suggests"); break }
        }
      }
      opens <- lengths(regmatches(code, gregexpr("\\{", code)))
      closes <- lengths(regmatches(code, gregexpr("\\}", code)))
      if (length(new_guard) && opens > 0)
        for (g in new_guard) active[[length(active) + 1L]] <- list(pkg = g, depth = depth + 1L)
      depth <- depth + opens - closes
      active <- Filter(function(a) depth >= a$depth, active)
      next
    }
    if (grepl("<style", ln, ignore.case = TRUE)) in_style <- TRUE
    if (in_style) { if (grepl("</style>", ln, ignore.case = TRUE)) in_style <- FALSE; next }
    txt <- gsub("`[^`]*`", "", ln)
    txt <- gsub("<!--.*?-->", "", txt)
    txt <- gsub("!\\[", "[", txt)  # image syntax is not an exclamation
    # math: display blocks (possibly spanning lines), then inline
    if (in_display) {
      if (grepl("\\$\\$", txt)) { txt <- sub("^.*?\\$\\$", "", txt, perl = TRUE); in_display <- FALSE }
      else txt <- ""
    }
    txt <- gsub("\\$\\$.*?\\$\\$", "", txt, perl = TRUE)
    if (grepl("\\$\\$", txt)) { txt <- sub("\\$\\$.*$", "", txt); in_display <- TRUE }
    txt <- gsub("\\$[^$]+\\$", "", txt)
    for (r in names(prose_rules)) {
      if (grepl(prose_rules[[r]], txt, ignore.case = (r != "dash"), perl = TRUE)) add(i, r)
    }
  }
  if (length(out) == 0)
    return(data.frame(line = integer(), rule = character(), text = character(),
                      stringsAsFactors = FALSE))
  do.call(rbind, out)
}
