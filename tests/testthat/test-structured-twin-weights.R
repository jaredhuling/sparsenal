test_that("the capability table distinguishes TWIN observation options", {
  pen <- c("gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  a <- sparsenal_capabilities(family = stats::gaussian(), engine = "cpp", design = "identity", penalty = pen)
  expect_true(all(a$fit))
  expect_false(any(a$observation_options))
  b <- sparsenal_capabilities(family = stats::gaussian(), engine = "cpp", design = "dense",
                             penalty = c("twin.b", "grouptwin.b", "groupfused"))
  expect_true(all(b$fit & b$observation_options))
})
