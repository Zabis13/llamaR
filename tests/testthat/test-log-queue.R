test_that("worker and common_log messages wait for the active queue to drain", {
  old <- llama_get_verbosity()
  on.exit(llama_set_verbosity(old), add = TRUE)
  llama_set_verbosity(1L)
  # Call the raw entry point so that the package wrapper cannot drain it.
  early_err <- capture.output({
    early_out <- capture.output(
      shared <- base::.Call("r_llama_log_probe", PACKAGE = "llamaR"))
  }, type = "message")
  expect_length(early_out, 0L)
  expect_length(early_err, 0L)
  err <- capture.output({
    out <- capture.output({
      if (shared) invisible(base::.Call("R_ggml_log_drain", PACKAGE = "ggmlR"))
      else invisible(base::.Call("r_llama_log_drain", PACKAGE = "llamaR"))
    })
  }, type = "message")
  expect_identical(out, "llamaR worker")
  expect_identical(err, "common worker")
})
