# ============================================================
# Tool-aware chat layer: llama_chat_build() / llama_chat_parse().
# Fast guard/shape tests need no model. The round-trip
# (build -> generate -> parse) lives in test-chat-build-roundtrip.R
# (heavy: needs a model, skipped on CRAN via tests/testthat.R).
# ============================================================

test_that("llama_chat_build rejects a non-list messages argument", {
    # stopifnot(is.list(messages)) fires before any .Call, so no model needed.
    expect_error(llama_chat_build(NULL, messages = "not a list"))
})

test_that("llama_chat_parse returns content + a tool_calls data frame shape", {
    # The empty-input / no-tool case must still yield the documented shape:
    # a list with content, reasoning_content and a zero-row tool_calls frame.
    # Uses format 0 (GENERIC-ish) which needs no model handle.
    res <- llama_chat_parse("hello world", format = 0L)
    expect_type(res, "list")
    expect_true(all(c("content", "reasoning_content", "tool_calls") %in% names(res)))
    expect_s3_class(res$tool_calls, "data.frame")
    expect_identical(names(res$tool_calls), c("name", "arguments", "id"))
    expect_identical(nrow(res$tool_calls), 0L)
})

test_that("llama_chat_parse coerces format and is_partial without error", {
    # numeric format and logical is_partial are coerced inside the wrapper.
    res <- llama_chat_parse("plain text", format = 0, is_partial = TRUE)
    expect_type(res$content, "character")
})

test_that("tool history keeps parameter names and values across chat formats", {
    inputs <- tool_history_inputs()
    msgs <- tool_history(inputs)
    tools <- llamaR:::.anthropic_tools_to_openai(lapply(names(inputs), function(name)
        list(name = name, input_schema = list(type = "object",
             properties = stats::setNames(list(), character())))))
    for (format in c(22L, 11L, 28L, 1L)) {
        built <- build_history_template(format, msgs, tools)
        expect_equal(built$format, format)
        for (name in names(inputs)) {
            args <- inputs[[name]]
            tags <- if (format == 22L) paste0("<parameter=", names(args), ">") else
                paste0('"', names(args), '"')
            values <- unlist(args, use.names = FALSE)
            values[values == "FALSE"] <- if (format == 22L) "False" else "false"
            markers <- c(tags, unlist(strsplit(values, "\n", fixed = TRUE)), paste0("result_", name))
            missing <- markers[!vapply(markers, function(s) grepl(s, built$prompt, fixed = TRUE), TRUE)]
            expect_true(!length(missing), info = paste(format, name, paste(missing, collapse = ", ")))
        }
        if (format == 22L) {
            expect_match(built$prompt, "<function=Read>\n<parameter=file_path>\n/tmp/mark_read.md\n",
                         fixed = TRUE)
            expect_match(built$prompt, "<parameter=content>\nmark_body\nline2\n</parameter>", fixed = TRUE)
            expect_true(endsWith(built$prompt, "<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            enabled <- build_history_template(format, msgs, tools, TRUE)
            expect_true(endsWith(enabled$prompt, "<|im_start|>assistant\n<think>\n"))
            expect_match(built$grammar, "<function=", fixed = TRUE)
            expect_true(built$grammar_lazy)
        }
    }
})

test_that("malformed arguments are preserved but excluded from diagnostics", {
    msgs <- tool_history(tool_history_inputs()["Read"])
    msgs[[2]]$tool_calls[[1]][["function"]]$arguments <- "{broken_marker"
    tools <- llamaR:::.anthropic_tools_to_openai(list(list(name = "Read")))
    logs <- capture.output(built <- build_history_template(11L, msgs, tools), type = "message")
    expect_match(built$prompt, "{broken_marker", fixed = TRUE)
    expect_true(any(grepl("not a valid JSON object", logs, fixed = TRUE)))
    expect_false(any(grepl("broken_marker", logs, fixed = TRUE)))
})
