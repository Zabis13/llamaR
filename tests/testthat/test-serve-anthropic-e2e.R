# ============================================================
# Anthropic server — end-to-end (HEAVY).
# Spawns llama_serve_anthropic() in a background process and
# drives it over HTTP (GET /v1/models, POST /v1/messages,
# blocking and streaming). Mirrors inst/examples/serve_openai.R's
# self-test. Needs a model + drogonR + callr + curl; listed in
# tests/testthat.R `heavy` so it is skipped on CRAN.
# ============================================================

MODEL_PATH <- "/mnt/Data3/DS_Data/llm_models/tiny-mistral-test-Q2_K.gguf"

skip_if_no_model <- function() {
    if (!file.exists(MODEL_PATH)) skip("test model not available")
}

# Spawn a server, wait for /v1/models to answer 200, return base_url + handle.
.spawn_anthropic <- function(port, n_ctx = 1024L, model_path = MODEL_PATH) {
    server <- callr::r_bg(
        function(model_path, port, n_ctx) {
            library(llamaR)
            llama_serve_anthropic(model_path, port = port, n_ctx = n_ctx,
                                  model_id = "test-model")
        },
        args = list(model_path, port, n_ctx))

    base_url <- sprintf("http://127.0.0.1:%d", port)
    deadline <- Sys.time() + 60
    ok <- FALSE
    repeat {
        code <- suppressWarnings(system2(
            "curl", c("-s", "-o", "/dev/null", "-w", "%{http_code}",
                      "--max-time", "2", paste0(base_url, "/v1/models")),
            stdout = TRUE, stderr = NULL))
        if (length(code) && identical(code, "200")) { ok <- TRUE; break }
        if (!server$is_alive() || Sys.time() > deadline) break
        Sys.sleep(0.5)
    }
    if (!ok) {
        err <- tryCatch(server$read_all_error(), error = function(e) "")
        server$kill()
        stop("anthropic server did not come up:\n", err)
    }
    list(server = server, base_url = base_url)
}

.post_messages <- function(base_url, body, stream = FALSE) {
    bf <- tempfile(fileext = ".json"); on.exit(unlink(bf))
    writeLines(body, bf)
    system2("curl", c(if (stream) "-N", "-s", "--max-time", "30",
                      "-H", "Content-Type: application/json",
                      "--data", paste0("@", bf),
                      paste0(base_url, "/v1/messages")),
            stdout = TRUE, stderr = NULL)
}

test_that("llama_serve_anthropic serves /v1/models and /v1/messages", {
    skip_if_no_model()
    skip_if_not_installed("drogonR")
    skip_if_not_installed("callr")
    skip_if_not_installed("jsonlite")
    skip_if_not(nzchar(Sys.which("curl")), "curl not available")

    srv <- .spawn_anthropic(port = 18435L)
    on.exit(srv$server$kill(), add = TRUE)

    # --- GET /v1/models ---
    models_raw <- system2("curl", c("-s", paste0(srv$base_url, "/v1/models")),
                          stdout = TRUE)
    models <- jsonlite::fromJSON(paste(models_raw, collapse = ""),
                                 simplifyVector = FALSE)
    # Anthropic /v1/models shape: a `data` array of model objects + has_more.
    expect_gte(length(models$data), 1L)
    expect_identical(models$data[[1]]$id, "test-model")
    expect_identical(models$data[[1]]$type, "model")
    expect_false(models$has_more)

    # --- POST /v1/messages (blocking) ---
    body <- paste0('{"model":"test-model","max_tokens":16,',
                   '"messages":[{"role":"user","content":"Say hi."}]}')
    res <- jsonlite::fromJSON(paste(.post_messages(srv$base_url, body),
                                    collapse = ""), simplifyVector = FALSE)
    expect_identical(res$type, "message")
    expect_identical(res$role, "assistant")
    expect_true(length(res$content) >= 1L)
    # at least one text block with non-empty text (no "empty/malformed response").
    texts <- Filter(function(b) identical(b$type, "text"), res$content)
    expect_gte(length(texts), 1L)
    expect_gt(nchar(texts[[1]]$text), 0L)
    expect_true(res$stop_reason %in% c("end_turn", "max_tokens"))
})

test_that("llama_serve_anthropic streams the Anthropic SSE event sequence", {
    skip_if_no_model()
    skip_if_not_installed("drogonR")
    skip_if_not_installed("callr")
    skip_if_not(nzchar(Sys.which("curl")), "curl not available")

    srv <- .spawn_anthropic(port = 18436L)
    on.exit(srv$server$kill(), add = TRUE)

    body <- paste0('{"model":"test-model","max_tokens":16,"stream":true,',
                   '"messages":[{"role":"user","content":"Say hi."}]}')
    lines <- .post_messages(srv$base_url, body, stream = TRUE)
    blob  <- paste(lines, collapse = "\n")

    # The Anthropic stream must emit the framed event sequence.
    expect_true(grepl("event: message_start",       blob, fixed = TRUE))
    expect_true(grepl("event: content_block_delta", blob, fixed = TRUE))
    expect_true(grepl("event: message_stop",        blob, fixed = TRUE))
})

test_that("invalid tool grammar returns 400 before SSE and the next request succeeds", {
    path <- Sys.getenv("LLAMAR_MINISTRAL_MODEL", MODEL_PATH)
    skip_if_not(file.exists(path))
    skip_if_not_installed("callr")
    skip_if_not_installed("drogonR")
    skip_if_not_installed("curl")
    srv <- .spawn_anthropic(19485L, n_ctx = 2048L, model_path = path)
    on.exit(srv$server$kill())
    post <- function(pattern, stream = FALSE, private = FALSE) {
        field <- if (private) "PrivateFieldMarker" else "contract"
        tool <- if (private) "PrivateToolMarker" else "Artifact"
        props <- list(list(type = "string", pattern = pattern))
        names(props) <- field
        schema <- list(type = "object", properties = props)
        body <- list(messages = list(list(role = "user", content = "Hi")),
                     max_tokens = 2L, stream = stream,
                     tools = list(list(name = tool, description = "test", input_schema = schema)))
        h <- curl::new_handle(postfields = as.character(jsonlite::toJSON(body, auto_unbox = TRUE)),
                              timeout = 60)
        curl::handle_setheaders(h, "Content-Type" = "application/json")
        curl::curl_fetch_memory(paste0(srv$base_url, "/v1/messages"), handle = h)
    }
    # Unknown escape inside a bracket expression reaches the GBNF parser.
    markers <- "Private(Tool|Field|Schema|Suffix)Marker"
    bad <- post("^PrivateSchemaMarker[\\q]PrivateSuffixMarker$", TRUE, private = TRUE)
    expect_equal(bad$status_code, 400L)
    expect_match(rawToChar(bad$content), "invalid GBNF")
    expect_false(grepl(markers, rawToChar(bad$content)))
    unsupported <- post("^(?=PrivateSchemaMarker)$", private = TRUE)
    expect_equal(unsupported$status_code, 400L)
    expect_false(grepl(markers, rawToChar(unsupported$content)))
    expect_true(srv$server$is_alive())
    good <- post("^(0|[1-9]\\d{0,3})\\.(0|[1-9]\\d{0,4})\\.(0|[1-9]\\d{0,5})$")
    expect_equal(good$status_code, 200L)
    expect_equal(jsonlite::fromJSON(rawToChar(good$content))$type, "message")
    logs <- srv$server$read_error_lines()
    expect_true(any(grepl("GBNF: unknown escape offset=[0-9]+ bytes=[0-9]+ hash=[0-9a-f]+", logs)))
    expect_false(any(grepl(markers, logs)))
    expect_true(any(grepl("ENQUEUE .*grammar_build_s=.*grammar_compile_s=", logs)))
    expect_true(any(grepl("RECEIVE accept_epoch_s=[0-9]+.*queue_in_s=[0-9]+", logs)))
    expect_true(any(grepl("FINISH .*output_tokens=.*timing_ok=TRUE", logs)))
})

test_that("the server counts the full rendered XML history and keeps it private", {
    skip_if_not_installed("drogonR")
    skip_if_not_installed("testthat", "3.2.0")
    handler <- NULL
    local_mocked_bindings(
        dr_post = function(app, path, callback) { handler <<- callback; app },
        dr_body = function(req, as) req, dr_serve = function(...) NULL,
        dr_stop = function() NULL, dr_running = function() FALSE, .package = "drogonR")
    # Use a deterministic byte tokenizer. Only prompt preparation runs.
    local_mocked_bindings(
        llama_load_model = function(...) NULL, llama_new_context = function(...) NULL,
        llama_context_flash_attn = function(ctx) list(enabled = FALSE, type_name = "disabled"),
        llama_n_ctx = function(...) 4096L, llama_n_batch = function(...) 512L,
        llama_chat_build = function(model, messages, tools, tool_choice, enable_thinking)
            build_history_template(22L, messages, tools, enable_thinking),
        llama_sampler_chain_from_params = function(...) NULL,
        llama_sampler_free = function(...) NULL,
        llama_tokenize = function(ctx, text, parse_special) {
            expect_true(parse_special)
            as.integer(charToRaw(enc2utf8(text)))
        }, .package = "llamaR")
    suppressMessages(llama_serve_anthropic(tempdir(), n_ctx = 4096L, n_gpu_layers = 0L))
    inputs <- tool_history_inputs()[c("Write", "Read")]
    body <- tool_history_body(inputs)
    body$tools <- lapply(names(inputs), function(name) list(
        name = name, input_schema = list(type = "object",
            properties = lapply(inputs[[name]], function(x)
                list(type = if (is.integer(x)) "integer" else "string")))))
    built <- build_history_template(22L, tool_history(inputs),
                                    llamaR:::.anthropic_tools_to_openai(body$tools))
    expect_match(built$prompt, "mark_body", fixed = TRUE)
    n <- nchar(enc2utf8(built$prompt), type = "bytes")
    logs <- capture.output({
        req <- handler(jsonlite::toJSON(body, auto_unbox = TRUE))
        invisible(req$next_chunk(req$state, TRUE))
    }, type = "message")
    expect_true(any(grepl(sprintf("ENQUEUE .*input_tokens=%d ", n), logs)))
    expect_false(any(grepl("mark_body|mark_read", logs)))
})

# Drive the real stream callback without opening a socket.
test_that("cancelled prefill and waiters release the queue; logs contain metrics only", {
    skip_if_no_model()
    skip_if_not_installed("drogonR")
    skip_if_not_installed("testthat", "3.2.0")
    handler <- NULL
    local_mocked_bindings(
        dr_post = function(app, path, callback) { handler <<- callback; app },
        dr_body = function(req, as) req, dr_serve = function(...) NULL,
        dr_stop = function() NULL, dr_running = function() FALSE, .package = "drogonR")
    suppressMessages(llama_serve_anthropic(MODEL_PATH, n_ctx = 4096L, n_gpu_layers = 0L))
    submit <- function(text, limit = 50L, stream = FALSE) {
        req <- jsonlite::toJSON(list(messages = list(list(role = "user", content = text)),
            max_tokens = limit, stream = stream), auto_unbox = TRUE)
        now <- as.numeric(Sys.time())
        # Keep-alive connection, idle for most of its lifetime.
        attr(req, "accepted_at") <- now - 60
        attr(req, "request_start") <- now - 0.125
        attr(req, "enqueued_at") <- now - 0.100
        handler(req)
    }
    pump <- function(x, cancel = FALSE) x$next_chunk(x$state, cancel)
    logs <- capture.output({
        a <- submit(strrep(" hello", 1500))
        expect_false(pump(a)$done)
        expect_identical(a$state$phase, "prefill")
        b <- submit("secret")
        c <- submit("secret", stream = TRUE)
        expect_true(pump(b, TRUE)$done)
        expect_true(pump(a, TRUE)$done)
        expect_false(pump(c)$done)
        expect_identical(c$state$phase, "text")
        expect_false(pump(c)$done)
        expect_equal(c$state$n, 1L)
        expect_true(pump(c, TRUE)$done)
        d <- submit("secret")
        for (i in 1:60) {
            res <- pump(d)
            if (res$done) break
        }
        expect_true(res$done)
        expect_equal(jsonlite::fromJSON(res$chunk)$type, "message")
    }, type = "message")
    expect_equal(sum(grepl("] RECEIVE", logs, fixed = TRUE)), 4L)
    expect_true(any(grepl("ENQUEUE .*input_tokens=.*max_tokens=50 n_ctx=4096", logs)))
    expect_true(any(grepl("FINISH .*wait_s=.*grammar_build_s=.*grammar_compile_s=.*total_s=", logs)))
    expect_true(any(grepl("ACQUIRE wait_s=", logs)))
    expect_true(any(grepl("GENERATION prefill_s=", logs)))
    expect_true(any(grepl("phase=prefill .*prefilled=2048", logs)))
    completed <- grep("FINISH ", logs, value = TRUE)
    expect_length(completed, 4L)
    for (line in completed) {
        fields <- strsplit(line, " ", fixed = TRUE)[[1L]]
        field <- function(key) {
            item <- fields[startsWith(fields, paste0(key, "="))]
            as.numeric(sub("^[^=]+=", "", item))
        }
        parts <- vapply(c("queue_in_s", "prepare_s", "wait_s", "acquire_s",
                          "prefill_s", "sampler_setup_s", "generation_s", "finalize_s"),
                        field, numeric(1))
        expect_gte(parts[["queue_in_s"]], 0.124)
        expect_lt(parts[["queue_in_s"]], 60)
        expect_lte(abs(sum(parts) - field("total_s")), 0.010)
        expect_match(line, "timing_ok=TRUE", fixed = TRUE)
    }
    expect_true(any(grepl("tokens_per_s=.*repeat4=", logs)))
    expect_false(any(grepl("secret", logs)))
    expect_equal(sum(grepl("stop_reason=client_cancelled", logs)), 3L)
    expect_true(any(grepl("PROGRESS output_tokens=50", logs)))
    expect_true(any(grepl("stop_reason=max_tokens", logs)))
})
