test_that("trace writes only the last pair, including a low-probability EOG", {
    file <- tempfile()
    on.exit(unlink(file))
    trace <- llamaR:::.trace_state(file)
    logits <- log(c(1, 2, 3, 4, 5, 6, 7))
    for (step in 1:15) llamaR:::.trace_record(trace, step, 6L, logits)
    expect_false(file.exists(file))
    llamaR:::.trace_record(trace, 16L, 0L, rev(logits), "<|im_end|>")
    lines <- readLines(file)
    expect_length(lines, 2L)
    expect_match(lines[1], "step=15 sampled=6 event=before_eog raw_p=0.25 eog_id=0 eog_p=0.035714", fixed = TRUE)
    expect_match(lines[2], 'step=16 sampled=0 event=im_end "<|im_end|>" raw_p=0.25', fixed = TRUE)
    expect_match(lines[1], "top5(id/logit/p)=6/", fixed = TRUE)
    expect_match(lines[2], "top5(id/logit/p)=0/", fixed = TRUE)
    if (.Platform$OS.type == "unix") expect_equal(as.integer(file.mode(file)), 384L)
})

test_that("immediate EOG has no fabricated previous step", {
    file <- tempfile()
    on.exit(unlink(file))
    trace <- llamaR:::.trace_state(file)
    for (token in c("<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")) {
        llamaR:::.trace_record(trace, 1L, 1L, c(0, 1), token)
        expect_match(tail(readLines(file), 1L),
                     paste0('step=1 sampled=1 event=unexpected_chat_eog "', token, '"'),
                     fixed = TRUE)
    }
    expect_length(readLines(file), 4L)
})
