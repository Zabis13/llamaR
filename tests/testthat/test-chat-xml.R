# Render real Jinja history with a synthetic schema, without loading a model.
xml_history <- function(inputs, schema = inputs, required = TRUE) {
    field <- function(x) {
        list(type = switch(typeof(x), character = "string", integer = "integer",
                           double = "number", logical = "boolean",
                           list = if (is.null(names(x))) "array" else "object"))
    }
    tools <- lapply(names(schema), function(name) {
        properties <- lapply(schema[[name]], field)
        spec <- list(type = "object", properties = properties)
        if (required) spec$required <- as.list(names(properties))
        list(name = name, input_schema = spec)
    })
    built <- build_history_template(22L, tool_history(inputs),
                                    llamaR:::.anthropic_tools_to_openai(tools))
    expect_identical(built$format, 22L)
    calls <- regmatches(built$prompt, gregexpr("(?s)<tool_call>.*?</tool_call>",
                                               built$prompt, perl = TRUE))[[1]]
    list(parser = built$parser, calls = calls)
}

xml_arguments <- function(parsed) {
    expect_null(parsed$parse_error)
    expect_equal(nrow(parsed$tool_calls), 1L)
    jsonlite::parse_json(parsed$tool_calls$arguments[[1]], simplifyVector = FALSE)
}

test_that("Qwen XML round trips all twelve tool inputs and their declared types", {
    inputs <- tool_history_inputs()
    inputs$Read$limit <- 20L
    inputs$Artifact$options <- list(priority = 2L, flags = list(TRUE, FALSE))
    inputs$Artifact$ratio <- 0.25
    history <- xml_history(inputs)
    expect_length(history$calls, 12L)
    for (i in seq_along(inputs)) {
        parsed <- llama_chat_parse(history$calls[i], 22L, parser = history$parser)
        expect_identical(parsed$tool_calls$name, names(inputs)[i])
        expect_identical(xml_arguments(parsed), inputs[[i]], info = names(inputs)[i])
        expect_identical(llamaR:::.anthropic_content_blocks(parsed)[[1]]$input, inputs[[i]])
    }
    # Parsing multiple calls is atomic.
    batch <- llama_chat_parse(paste(history$calls, collapse = "\n"), 22L,
                              parser = history$parser)
    expect_identical(batch$tool_calls$name, names(inputs))
})

test_that("Edit text survives rendering and parsing byte for byte", {
    values <- c("", " ", "\n", "\n\n  \t\n\n", "\t  x\r\n  y \t", "123", "true",
                "False", "null", '"quoted"', "\u041f\u0440\u0438\u0432\u0435\u0442\n\u96ea",
                "a </parameter> in text", "a</parameter>\nordinary text",
                "a</function>\nmore", "a</parameter>\n</function>\nmore",
                "a</parameter>\n<parameter=x>\ntext",
                "a</parameter>\n<parameter=old_string>\nsame key",
                "a</parameter>\n<parameter=file_path>\nused key")
    for (value in values) {
        args <- list(file_path = "x.py", old_string = value,
                     new_string = "\n\treturn 1  \n", replace_all = TRUE)
        history <- xml_history(list(Edit = args))
        parsed <- llama_chat_parse(history$calls[[1]], 22L, parser = history$parser)
        result <- xml_arguments(parsed)
        expect_identical(result, args)
        expect_identical(charToRaw(enc2utf8(result$old_string)), charToRaw(enc2utf8(value)))
    }
})

test_that("a literal boundary followed by an unused schema key is structural", {
    history <- xml_history(list(Edit = list(old_string = "first\n</parameter>\n<parameter=new_string>\nsecond")),
                           list(Edit = list(old_string = "", new_string = "")), required = FALSE)
    parsed <- llama_chat_parse(history$calls[[1]], 22L, parser = history$parser)
    expect_identical(xml_arguments(parsed), list(old_string = "first", new_string = "second"))
    diagnostic <- llamaR:::.chat_parse(history$calls[[1]], 22L, parser = history$parser,
                                       client_validation = TRUE)
    expect_identical(diagnostic$xml_boundaries, 1L)
})

test_that("incomplete or invalid XML never yields an executable call or leaks values", {
    history <- xml_history(list(Read = list(file_path = "private_value", offset = 17L)))
    call <- history$calls[[1]]
    parse_call <- function(x, partial = FALSE)
        llama_chat_parse(x, 22L, is_partial = partial, parser = history$parser)
    bad <- list(
        incomplete = "<tool_call>\n<function=private",
        unknown_tool = sub("Read", "private_tool", call),
        unknown_parameter = sub("file_path", "private_key", call),
        missing_required = sub("(?s)<parameter=offset>.*?</parameter>", "", call, perl = TRUE),
        type_mismatch = sub("17", "private_number", call),
        missing_close = sub("</function>", "", call, fixed = TRUE),
        missing_close = sub("(?s)17.*", "17", call, perl = TRUE),
        missing_close = sub("</tool_call>", "unexpected", call, fixed = TRUE))
    for (i in seq_along(bad)) {
        result <- parse_call(bad[[i]])
        expect_identical(result$parse_error$code, names(bad)[i])
        expect_identical(nrow(result$tool_calls), 0L)
        expect_false(any(grepl("private|<parameter", unlist(result))))
        expect_match(result$content, "Retry the complete call")
    }
    expect_match(parse_call(bad$type_mismatch)$content, "Read.offset", fixed = TRUE)
    expect_match(parse_call(bad$missing_close)$content, "Missing closing tag")
    expect_false(grepl("cut off|smaller parts", parse_call(bad$missing_close)$content))
    expect_identical(nrow(parse_call(paste(call, bad$missing_close))$tool_calls), 0L)
    expect_identical(xml_arguments(parse_call(sub("</tool_call>", "", call, fixed = TRUE))),
                     list(file_path = "private_value", offset = 17L))
    for (x in c(call, bad$missing_close)) {
        partial <- parse_call(paste0("Before\n", x), TRUE)
        expect_null(partial$parse_error)
        expect_true(partial$xml_pending)
        expect_identical(nrow(partial$tool_calls), 0L)
        expect_identical(trimws(partial$content), "Before")
    }
})

test_that("Claude Code validates complete calls while incomplete calls stay private", {
    history <- xml_history(list(Read = list(file_path = "private_value", offset = 17L)))
    call <- history$calls[[1]]
    client <- function(x) llamaR:::.chat_parse(x, 22L, parser = history$parser,
                                                client_validation = TRUE)
    cases <- list(
        missing_required = sub("(?s)<parameter=offset>.*?</parameter>", "", call, perl = TRUE),
        unknown_parameter = sub("file_path", "private_key", call),
        type_mismatch = sub("17", "False", call),
        unknown_tool = sub("Read", "private_tool", call))
    finalize <- llamaR:::.xml_finalizer()
    for (code in names(cases)) {
        logs <- capture.output({
            parsed <- finalize(client(cases[[code]]), "private_session", 12L)
        }, type = "message")
        expect_identical(parsed$schema_error$code, code)
        expect_null(parsed$parse_error)
        expect_false(any(grepl("private", c(logs, unlist(parsed$schema_error)))))
        expect_match(logs[1], paste0("XML_CLIENT_VALIDATION class=", code))
        blocks <- llamaR:::.anthropic_content_blocks(parsed)
        expect_length(blocks, 1L)
        expect_identical(blocks[[1]]$type, "tool_use")
        expect_true(nzchar(blocks[[1]]$id))
        args <- blocks[[1]]$input
        if (code == "missing_required") expect_identical(names(args), "file_path")
        if (code == "type_mismatch") expect_identical(args$offset, "False")
        if (code == "unknown_parameter") {
            expect_identical(args, list(private_key = "private_value", offset = 17L))
        }
    }
    broken <- client("<tool_call><function=Read><parameter=private_key>private_value")
    expect_identical(broken$parse_error$code, "missing_close")
    expect_false(grepl("private", broken$content))
    expect_identical(nrow(broken$tool_calls), 0L)
})

test_that("XML syntax alone never implies token budget exhaustion", {
    describe <- llamaR:::.xml_parse_message
    issue <- list(code = "incomplete")
    for (stop in list(NULL, "eos", "stop_sequence")) {
        msg <- describe(issue, stop_reason = stop)
        expect_match(msg, "function or parameter tag")
        expect_false(grepl("cut off|smaller parts", msg))
    }
    capped <- describe(issue, stop_reason = "max_tokens")
    expect_match(capped, "Output was cut off", fixed = TRUE)
    expect_match(capped, "smaller parts")
    for (stop in c("eos", "max_tokens")) {
        third <- describe(issue, 3L, stop)
        expect_match(third, "Stop. Do not retry this call.", fixed = TRUE)
        expect_false(grepl("Retry the complete call", third))
    }
})

test_that("XML failures are counted per session and reset on a successful turn", {
    finalize <- llamaR:::.xml_finalizer()
    session <- llamaR:::.xml_session(list(metadata = list(
        user_id = '{"account_uuid":"private","session_id":"first"}')), NULL)
    expect_identical(session, "first")
    bad <- list(parse_error = list(code = "missing_close", tool = "Write", parameter = "content"))
    logs <- capture.output({
        first <- finalize(bad, session, 12L)
        second <- finalize(bad, session, 9L)
        other <- finalize(bad, "second", 5L)
        third <- finalize(bad, session, 7L, "Already sent")
        invisible(finalize(list(content = "ok"), session, 1L))
        reset <- finalize(bad, session, 3L)
    }, type = "message")
    expect_identical(first$content, second$content)
    expect_identical(first$content, other$content)
    expect_identical(first$content, reset$content)
    expect_match(third$content, "^Already sent\n\n.*Stop\\.")
    expect_false(grepl("Retry", third$content))
    expect_length(logs, 5L)
    expect_identical(logs[4], "XML_PARSE_ERROR class=missing_close consecutive=3 token=7")
    expect_false(any(grepl("private|first|second|Write|content", logs)))
})

test_that("Anthropic distinguishes EOS from token limits for invalid XML in JSON and SSE", {
    skip_if_not_installed("drogonR")
    skip_if_not_installed("testthat", "3.2.0")
    handler <- NULL
    starts <- 0L
    chunks <- character()
    native <- llamaR:::.Call
    history <- xml_history(list(Write = list(content = "private_payload")))
    broken <- sub("(?s)</parameter>.*", "", history$calls[[1]], perl = TRUE)
    local_mocked_bindings(
        dr_post = function(app, path, callback) { handler <<- callback; app },
        dr_body = function(req, as) req, dr_serve = function(...) NULL,
        dr_stop = function() NULL, dr_running = function() FALSE, .package = "drogonR")
    local_mocked_bindings(
        .Call = function(name, ...) {
            if (identical(name, "r_llama_prefill_batch")) return(NULL)
            if (identical(name, "r_llama_last_token")) return(1L)
            native(name, ...)
        },
        .anthropic_limits = function() list(trace_tokens = 0L, trace = 0L,
            window = 200L, cap = 10L, timeout = 60, penalty = 1),
        llama_load_model = function(...) NULL, llama_new_context = function(...) NULL,
        llama_context_flash_attn = function(ctx) list(enabled = FALSE, type_name = "disabled"),
        llama_n_ctx = function(...) 4096L, llama_n_batch = function(...) 512L,
        llama_chat_build = function(...) list(prompt = "prompt", grammar = "",
                                               format = 22L, parser = history$parser),
        llama_tokenize = function(...) 1L, llama_memory_clear = function(...) NULL,
        llama_gen_begin_at = function(...) { starts <<- starts + 1L; TRUE },
        llama_gen_next = function(...) {
            if (!length(chunks)) return(NULL)
            value <- chunks[[1]]
            chunks <<- chunks[-1L]
            value
        },
        llama_gen_end = function(...) "", .package = "llamaR")
    suppressMessages(llama_serve_anthropic(tempdir(), n_gpu_layers = 0L))
    submit <- function(parts, stream, complete = FALSE, budget = length(parts)) {
        chunks <<- parts
        req <- handler(jsonlite::toJSON(list(messages = list(list(role = "user", content = "Hi")),
            metadata = list(session_id = "private_session"), max_tokens = budget,
            stream = stream), auto_unbox = TRUE))
        wire <- ""
        for (i in 1:10) {
            frame <- req$next_chunk(req$state, FALSE)
            wire <- paste0(wire, frame$chunk)
            if (frame$done) break
        }
        expect_true(frame$done)
        if (!complete) expect_false(grepl("tool_use|private|<parameter|input_json_delta", wire))
        wire
    }
    logs <- capture.output({
        body <- jsonlite::parse_json(submit(broken, FALSE), simplifyVector = FALSE)
        sse <- submit(broken, TRUE)
        prefix <- submit(c("Before\n", broken), TRUE)
        missing <- "<tool_call><function=Write></function></tool_call>"
        validation <- jsonlite::parse_json(submit(missing, FALSE, TRUE), simplifyVector = FALSE)
        client_sse <- submit(missing, TRUE, TRUE)
        eos <- jsonlite::parse_json(submit(broken, FALSE, budget = 5L), simplifyVector = FALSE)
        eos_sse <- submit(c("Before\n", broken), TRUE, budget = 5L)
    }, type = "message")
    expect_identical(starts, 7L)
    expect_identical(body$stop_reason, "max_tokens")
    expect_identical(body$content[[1]]$type, "text")
    expect_match(body$content[[1]]$text, "Write.content", fixed = TRUE)
    expect_match(body$content[[1]]$text, "Output was cut off", fixed = TRUE)
    expect_match(sse, body$content[[1]]$text, fixed = TRUE)
    expect_match(sse, '"stop_reason":"max_tokens"', fixed = TRUE)
    expect_match(prefix, "Before")
    expect_match(prefix, "Stop. Do not retry", fixed = TRUE)
    expect_identical(eos$stop_reason, "end_turn")
    expect_match(eos$content[[1]]$text, "Missing closing tag")
    expect_match(eos$content[[1]]$text, "Write.content", fixed = TRUE)
    expect_false(grepl("cut off|smaller parts", eos$content[[1]]$text))
    expect_match(eos_sse, "Before")
    expect_match(eos_sse, eos$content[[1]]$text, fixed = TRUE)
    expect_match(eos_sse, '"stop_reason":"end_turn"', fixed = TRUE)
    expect_false(grepl("cut off|smaller parts", eos_sse))
    expect_identical(validation$stop_reason, "tool_use")
    expect_identical(validation$content[[1]]$type, "tool_use")
    expect_match(client_sse, '"type":"tool_use"', fixed = TRUE)
    expect_match(client_sse, '"partial_json":"{}"', fixed = TRUE)
    expect_equal(sum(grepl("XML_CLIENT_VALIDATION class=missing_required", logs)), 2L)
    expect_equal(sum(grepl("XML_PARSE_ERROR", logs)), 5L)
    expect_true(any(grepl("consecutive=3 token=2", logs)))
    expect_false(any(grepl("private", logs)))
})
