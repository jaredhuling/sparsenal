# The design matrix: one group of columns for each characteristic of a house.
# Numeric characteristics are one column, on the log scale for areas; categorical
# ones have an indicator for each level but the first, after levels with fewer
# than 30 sales are combined.
house_design <- function(houses) {
  not_used <- c("Sale_Price", "Sale_Condition", "Sale_Type", "Longitude", "Latitude")
  columns <- lapply(setdiff(names(houses), not_used), function(name) {
    z <- houses[[name]]
    if (is.numeric(z)) {
      if (name %in% c("Lot_Area", "Gr_Liv_Area", "First_Flr_SF", "Lot_Frontage")) z <- log1p(z)
      return(matrix(z, dimnames = list(NULL, name)))
    }
    z <- as.character(z)
    z <- factor(ifelse(ave(seq_along(z), z, FUN = length) < 30, "other", z))
    if (nlevels(z) < 2) return(NULL)
    m <- stats::model.matrix(~ z)[, -1, drop = FALSE]
    colnames(m) <- paste0(name, ": ", levels(z)[-1])
    m
  })
  x <- do.call(cbind, columns)
  list(x = x, group = sub(": .*", "", colnames(x)))
}
