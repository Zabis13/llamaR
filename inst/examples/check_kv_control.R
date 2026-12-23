# Rscript inst/examples/check_kv_control.R model.gguf [kv-sample-directory]
# KV_CPU=1 adds one upstream CPU run. KV_SERVER overrides the executable.
# KV_CPU=1 KV_SAMPLE_ROWS=301 KV_N_CTX=8192 Rscript inst/examples/check_kv_control.R model.gguf
# KV_SAMPLE_ROWS controls new samples only. KV_N_CTX sets capacity on every backend.
# KV_SWEEP=1 runs the llamaR length series instead, without starting a server.
# Use only synthetic sample reports. Each run writes to a new private directory.

# Keep the 60 target rows at the same fractional ranks, rounded to a whole
# record. Use a fixed permutation of distractors, independent of R's RNG.
# The original, sorted sample is replayed separately in the upstream control.
sweep_records <- function(n) {
    wanted <- seq.int(5L, 1775L, by = 30L)
    stopifnot(n >= 301L, n <= 2000L)
    positions <- 1L + round((wanted - 1L) * (n - 1L) / 1799)
    rest <- setdiff(seq_len(2000L), wanted)
    rest <- rest[order((rest * 997L) %% 2003L)]
    keys <- integer(n)
    keys[positions] <- wanted
    keys[-positions] <- head(rest, n - length(wanted))
    sprintf("%04d = %05d", keys, (keys * 3571 + 31) %% 100000)
}

run_reference <- function(model, records, types, path, n_ctx, sample_rows) {
    # Exit the worker before launching upstream. Never hold both models.
    params <- list(types = types, model_path = model, n_ctx = n_ctx,
                   trace_dir = NULL, quality = "sample", sample_rows = sample_rows,
                   records = records, read_requests = read_requests, run_cache = run_cache,
                   report_memory = report_memory, run_prompt = run_prompt,
                   score_text = score_text, passage = NULL)
    runs <- callr::r(run_modes, args = params, stdout = file.path(path, "llamaR.log"),
                     stderr = "2>&1")
    log <- readLines(file.path(path, "llamaR.log"), warn = FALSE)
    issues <- grep("^VRAM after .*: (timeout|unavailable)", log, value = TRUE)
    if (length(issues)) warning(paste(issues, collapse = "\n"), call. = FALSE)
    stats <- report_samples(runs, path, quiet = TRUE)
    for (i in seq_along(runs)) {
        lines <- runs[[i]]$context_log
        writeLines(lines, file.path(path, sprintf("%02d-context.log", i)))
        if (!any(grepl(context_pattern(n_ctx), lines, perl = TRUE)))
            stop("Cannot confirm llamaR n_ctx=", n_ctx, ". See ", path)
        kv <- grep("KV buffer size =", lines, fixed = TRUE, value = TRUE)
        if (!length(kv) || !all(grepl("Vulkan0 KV buffer size =", kv, fixed = TRUE)))
            stop("Cannot confirm llamaR KV placement on Vulkan0. See ", path)
        if (!any(grepl(sprintf("K (%s):", types[i]), lines, fixed = TRUE)) ||
            !any(grepl(sprintf("V (%s):", types[i]), lines, fixed = TRUE)))
            stop("Unexpected llamaR K/V types. See ", path)
    }
    list(samples = lapply(runs, function(x) x$prompts$sample), stats = stats)
}

run_sweep <- function(model, path, n_ctx) {
    # Qwen3-Coder uses 12 tokens per row and 388 for the wrapper and keys.
    # Always report the actual token count, including the chat template.
    rows <- lapply(c(301L, 634L, 968L, 1968L), function(n) {
        subdir <- file.path(path, as.character(n))
        if (!dir.create(subdir, mode = "0700")) stop("Cannot create ", subdir)
        x <- run_reference(model, sweep_records(n), c("f16", "f16", "q8_0"), subdir, n_ctx, n)
        s <- x$samples
        data.frame(Rows = n, Prompt = length(s[[1]]$ids),
                   F16 = x$stats$Pairs[1], Repeat = x$stats$Pairs[2],
                   SameF16 = identical(s[[1]]$tokens, s[[2]]$tokens),
                   Q8 = x$stats$Pairs[3], OtherKey = x$stats$OtherKey[3],
                   Wrong = x$stats$Wrong[3], Missing = x$stats$Missing[3])
    })
    do.call(rbind, rows)
}

context_pattern <- function(n_ctx) sprintf("\\bn_ctx\\s*=\\s*%d\\b", n_ctx)

check_server_log <- function(log, cpu, log_path = NULL, n_ctx = 32000L) {
    has <- function(pattern) any(grepl(pattern, log, perl = TRUE))
    missing <- c(
        if (!has("flash_attn\\s*=\\s*enabled")) "FA enabled",
        if (!has("K \\(q8_0\\):.*V \\(q8_0\\):")) "Q8_0 K/V",
        if (!has(context_pattern(n_ctx))) paste0("n_ctx=", n_ctx)
    )
    if (cpu) {
        if (!has("\\bCPU\\s+KV buffer size") || has("offloaded [1-9][0-9]*/"))
            missing <- c(missing, "CPU-only execution")
    } else {
        if (!has("\\bVulkan0\\s+KV buffer size")) missing <- c(missing, "Vulkan0 KV buffer")
        if (!has("offloaded ([1-9][0-9]*)/\\1 layers to GPU"))
            missing <- c(missing, "full Vulkan0 offload")
    }
    if (length(missing))
        stop("Cannot confirm ", paste(missing, collapse = ", "), ".",
             if (!is.null(log_path)) paste0(" See ", log_path), call. = FALSE)
}

completion_body <- function(ids, n_ctx = 32000L) {
    # Native /completion accepts an integer array. No second template or BOS.
    # Match the generation budget in check_kv_cache.R's run_prompt().
    limit <- min(1024L, n_ctx - length(ids) - 8L)
    if (limit < 1L) stop("Prompt does not fit in the context.")
    list(prompt = as.integer(ids), n_predict = limit, seed = 42L, temperature = 0,
         repeat_penalty = 1, stream = FALSE, cache_prompt = FALSE, return_tokens = TRUE)
}

check_completion <- function(answer, ids) {
    if (!isFALSE(answer$truncated) || !isTRUE(answer$tokens_evaluated == length(ids)))
        stop("Upstream prompt truncated or token count changed.")
    if (!is.character(answer$content) || length(answer$content) != 1L ||
        !is.numeric(answer$tokens) || !length(answer$tokens) ||
        !isTRUE(length(answer$tokens) == answer$tokens_predicted))
        stop("Incomplete upstream reply or missing generated token IDs.")
    list(text = answer$content, tokens = as.integer(answer$tokens))
}

upstream <- function(exe, model, ids, prefix, cpu, n_ctx) {
    log_path <- paste0(prefix, ".log")
    backend <- if (cpu) c("--device", "none", "-ngl", "0", "--no-kv-offload", "--no-op-offload") else
        c("--device", "Vulkan0", "-ngl", "999", "-t", "2", "-tb", "2")
    # b9245 only prints llama.cpp context and offload details at trace level.
    args <- c("-m", model, "--host", "127.0.0.1", "--port", "0", "--no-webui", "-lv", "4",
              "--log-colors", "off", "--fit", "off", "--cache-ram", "0",
              "--no-context-shift", "--no-kv-unified", "-np", "1", "-c", as.character(n_ctx),
              "-b", "2048", "-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
              backend)
    lib <- c(dirname(exe), Sys.getenv("LD_LIBRARY_PATH"))
    proc <- processx::process$new(exe, args, stdout = log_path, stderr = "2>&1",
        env = c("current", LD_LIBRARY_PATH = paste(lib[nzchar(lib)], collapse = ":")),
        cleanup = TRUE)
    on.exit({
        if (proc$is_alive()) {
            proc$signal(2L)
            proc$wait(5000L)
            if (proc$is_alive()) proc$kill()
        }
    })
    deadline <- proc.time()[["elapsed"]] + 180
    repeat {
        if (!proc$is_alive() || proc.time()[["elapsed"]] > deadline)
            stop("llama-server failed to start. See ", log_path)
        log <- readLines(log_path, warn = FALSE)
        ready <- grep("server is listening on http://127\\.0\\.0\\.1:[0-9]+", log, value = TRUE)
        if (length(ready)) break
        Sys.sleep(0.1)
    }
    check_server_log(log, cpu, log_path, n_ctx)
    url <- regmatches(ready, regexpr("http://127\\.0\\.0\\.1:[0-9]+", ready))[1L]
    payload <- jsonlite::toJSON(completion_body(ids, n_ctx), auto_unbox = TRUE)
    handle <- curl::new_handle(postfields = as.character(payload), proxy = "", timeout = 3600L)
    curl::handle_setheaders(handle, "Content-Type" = "application/json")
    response <- curl::curl_fetch_memory(paste0(url, "/completion"), handle)
    writeBin(response$content, paste0(prefix, ".json"))
    if (response$status_code != 200L) stop("Server HTTP ", response$status_code, ". See ", prefix, ".json")
    check_completion(jsonlite::fromJSON(rawToChar(response$content)), ids)
}

compare_saved <- function(folder, samples) {
    read_bytes <- function(file) readBin(file, "raw", n = file.size(file))
    first <- samples[[1L]]
    if (!identical(readLines(file.path(folder, "expected.txt")), first$expected))
        stop("Saved target keys or values differ.")
    tokens <- file.path(folder, "prompt-ids.txt")
    if (file.exists(tokens)) {
        if (!identical(scan(tokens, integer(), quiet = TRUE), first$ids) ||
            !identical(read_bytes(file.path(folder, "prompt.txt")), charToRaw(enc2utf8(first$prompt))))
            stop("Saved prompt or input IDs differ from the reconstructed request.")
        cat("Saved prompt and input IDs verified.\n")
    } else cat("Legacy report. Reconstructed prompt from records and current template.\n")
    for (i in seq_along(samples)) {
        type <- c("f16", "q8_0")[i]
        files <- list.files(folder, paste0("^[0-9]+-", type, "\\.txt$"), full.names = TRUE)
        if (length(files)) {
            same <- identical(read_bytes(files[1L]), charToRaw(enc2utf8(samples[[i]]$text)))
            cat(sprintf("llamaR %s matches saved reply bytes = %s\n", type, same))
        }
    }
}

run_control <- function(model, folder, path, cpu, n_ctx, sample_rows) {
    exe <- normalizePath(Sys.getenv("KV_SERVER", "/mnt/Data2/DS_projects/llama-b9245/llama-server"),
                         mustWork = TRUE)
    if (file.access(exe, 1L) != 0L) stop("Not executable: ", exe)
    records <- if (!is.null(folder)) readLines(file.path(folder, "records.txt"))
    if (!is.null(records)) {
        targets <- seq.int(5L, 1775L, 30L)
        expected <- sprintf("%04d = %05d", targets, (targets * 3571 + 31) %% 100000)
        if (!all(expected %in% records) || anyDuplicated(substr(records, 1L, 4L)) ||
            !all(grepl("^[0-9]{4} = [0-9]{5}$", records)) ||
            !identical(readLines(file.path(folder, "expected.txt")), expected))
            stop("Expected a synthetic sample report with the same 60 keys.")
    }
    x <- run_reference(model, records, c("f16", "q8_0"), path, n_ctx, sample_rows)
    if (!is.null(folder)) compare_saved(folder, x$samples)
    ref <- x$samples[[2L]]
    cat("Prompt =", length(ref$ids), "tokens |", exe, "\n")
    rows <- data.frame(Backend = "llamaR/Vulkan", Cache = x$stats$KV,
                       x$stats[c("Pairs", "OtherKey", "Wrong", "Missing")],
                       SameQ8Tokens = c(identical(x$samples[[1]]$tokens, ref$tokens), TRUE),
                       SameQ8Text = c(identical(x$samples[[1]]$text, ref$text), TRUE))
    for (device in c("Vulkan", if (cpu) "CPU")) {
        prefix <- file.path(path, paste0("server-", device))
        result <- upstream(exe, model, ref$ids, prefix, device == "CPU", n_ctx)
        result$expected <- ref$expected
        result$records <- ref$records
        audit <- sample_audit(result)$audit
        writeBin(charToRaw(enc2utf8(result$text)), paste0(prefix, ".txt"))
        utils::write.csv(audit, paste0(prefix, ".csv"), row.names = FALSE, na = "")
        status <- audit$status
        rows <- rbind(rows, data.frame(Backend = paste0("server/", device), Cache = "q8_0",
            Pairs = sum(status == "ok"), OtherKey = sum(status == "other_key"),
            Wrong = sum(status == "wrong"), Missing = sum(status == "missing"),
            SameQ8Tokens = identical(result$tokens, ref$tokens), SameQ8Text = identical(result$text, ref$text)))
    }
    rows
}

control_main <- function() {
    args <- commandArgs(trailingOnly = TRUE)
    sweep <- count_option("KV_SWEEP", "0", 0L, 1L) == 1L
    cpu <- count_option("KV_CPU", "0", 0L, 1L) == 1L
    n_ctx <- count_option("KV_N_CTX", "32000", 1L, .Machine$integer.max)
    sample_rows <- count_option("KV_SAMPLE_ROWS", "1800", 60L, 1800L)
    if (!length(args) || !nzchar(args[1L]) || length(args) > 2L)
        stop("Pass the GGUF path and optionally a saved sample directory.")
    if (sweep && (cpu || length(args) > 1L)) stop("Run KV_SWEEP separately from replay and CPU.")
    if ((sweep || length(args) > 1L) && nzchar(Sys.getenv("KV_SAMPLE_ROWS")))
        stop("KV_SAMPLE_ROWS cannot change a saved sample or the fixed KV_SWEEP series.")
    model <- normalizePath(args[1L], mustWork = TRUE)
    folder <- if (length(args) == 2L) normalizePath(args[2L], mustWork = TRUE)
    path <- sample_directory("kv-control-")
    source_rows <- if (sweep) "sweep" else if (!is.null(folder)) "replay" else sample_rows
    cat(sprintf("%s | n_ctx=%d | rows=%s | FA=on | temp=0 | 60 keys\n",
                basename(model), n_ctx, source_rows), path, "\n")
    rows <- if (sweep) run_sweep(model, path, n_ctx) else
        run_control(model, folder, path, cpu, n_ctx, sample_rows)
    utils::write.csv(rows, file.path(path, "summary.csv"), row.names = FALSE)
    print(rows, row.names = FALSE, width = 140)
}

if (sys.nframe() == 0L) {
    script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
    source(file.path(dirname(normalizePath(script)), "check_kv_cache.R"))
    control_main()
}
