# Setup shared by the study articles; sourced after ../_style.R.
# A chunk with the option `fold` shows its code in a dropdown with this title.
local({
  show_source <- knitr::knit_hooks$get("source")
  knitr::knit_hooks$set(source = function(x, options) {
    out <- show_source(x, options)
    if (is.null(options$fold)) return(out)
    paste0("\n\n<details class=\"code\">\n<summary>", options$fold, "</summary>\n\n", out, "\n\n</details>\n\n")
  })
})
# style sheet and the button that opens all dropdowns
article_button <- function() knitr::asis_output(paste(c("```{=html}", "<style>", readLines("js/demo.css"), "</style>",
  "<p><button type=\"button\" id=\"all-code\" class=\"all-code\" aria-expanded=\"false\">Show all code</button></p>", "```"), collapse = "\n"))
article_script <- function() knitr::asis_output(paste(c("```{=html}", "<script>", readLines("js/slider.js"), "</script>", "```"), collapse = "\n"))
one <- function(x, digits = 1) sprintf("%.*f", digits, x)
