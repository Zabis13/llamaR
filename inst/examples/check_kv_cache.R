# Rscript inst/examples/check_kv_cache.R [model.gguf] [trace-directory]
# Use only trusted local traces made with LLAMAR_TRACE_REQUEST. Without a
# trace, use a fixed retrieval task. Verify identical input token IDs across runs.
# Set KV_COMPARE=q4_0 to compare F16 with Q4_0 instead of Q8_0.
# KV_ONLY=q8_0 Rscript inst/examples/check_kv_cache.R model.gguf
# KV_ONLY selects a single cache for both planning and inference, overriding KV_COMPARE.
# By default each cache runs in its own sequential callr process.
# KV_SHARED=1 keeps one model loaded and polls free VRAM between contexts
# every 50 ms for up to 5 s. The next run proceeds even on timeout.
# KV_VERBOSE=1 adds allocator logs, DRM counters and the synthetic answers.
# KV_REPEATS=2 runs F16, Q8_0, F16, Q8_0 in that order.
# KV_QUALITY=1 runs three retrieval tasks (up to 1024 tokens each) and PPL.
# KV_QUALITY=sample runs just the long retrieval task and saves its raw replies.
# KV_MIXED=1 runs F16 twice, Q8_0, F16/Q8_0 and Q8_0/F16 (K/V order).
# KV_ONLY=f16/q8_0 selects one mixed pair. KV_SAMPLE_ROWS=900 shortens
# the prompt while retaining all 60 requested records. KV_N_CTX sets capacity.
# KV_N_UBATCH sets the physical microbatch size (default 256, n_batch stays 2048).
# KV_PPL_FILE=/path/to/text.txt replaces the built-in UTF-8 passage.
count_option <- function(name, default, low, high) {
    value <- suppressWarnings(as.numeric(Sys.getenv(name, default)))
    if (!is.finite(value) || value != floor(value) || value < low || value > high)
        stop(name, " must be an integer between ", low, " and ", high, ".")
    as.integer(value)
}
kv_ubatch <- function() count_option("KV_N_UBATCH", "256", 1L, 2048L)

cache_types <- function() {
    only <- tolower(Sys.getenv("KV_ONLY"))
    if (nzchar(only)) {
        if (!only %in% c("f16", "q8_0", "q4_0", "f16/q8_0", "q8_0/f16"))
            stop("KV_ONLY must be f16, q8_0, q4_0, f16/q8_0 or q8_0/f16.")
        return(only)
    }
    if (Sys.getenv("KV_MIXED") == "1")
        return(c("f16", "f16", "q8_0", "f16/q8_0", "q8_0/f16"))
    compare <- tolower(Sys.getenv("KV_COMPARE", "q8_0"))
    if (!compare %in% c("q8_0", "q4_0")) stop("KV_COMPARE must be q8_0 or q4_0.")
    c("f16", compare)
}

# AMD Linux counters are device-wide and include other processes. Also read
# this process's DRM clients, counting duplicated file descriptors only once.
report_memory <- function(stage, release) {
    if (Sys.getenv("KV_VERBOSE") != "1") {
        if (!missing(release)) force(release)
        return(invisible(NULL))
    }
    # The ggmlR trace records Vulkan buffer destruction, including host buffers.
    # Enable it only during explicit release and respect an existing trace.
    if (!missing(release)) {
        if (is.na(Sys.getenv("GGMLR_TP_TRACE", unset = NA_character_))) {
            path <- tempfile("kv-release-")
            on.exit(unlink(path))
            Sys.setenv(GGMLR_TP_TRACE = path)
            tryCatch(force(release), finally = Sys.unsetenv("GGMLR_TP_TRACE"))
            if (file.exists(path)) {
                log <- readLines(path, warn = FALSE)
                entries <- grep("^~vk_buffer_struct enter size=", log, value = TRUE)
                sizes <- as.numeric(sub(".*size=([0-9]+).*", "\\1", entries)) / 1024^2
                cat(sprintf("VK  %-25s started=%d done=%d errors=%d large buffers MiB=[%s]\n",
                            stage, length(entries), sum(log == "~vk_buffer_struct done"),
                            sum(startsWith(log, "~vk_buffer_struct caught")),
                            paste(sprintf("%.2f", sizes[sizes >= 64]), collapse = ", ")))
            }
        } else {
            force(release)
        }
    }
    read_counter <- function(path) {
        tryCatch(as.numeric(readLines(path, n = 1L, warn = FALSE)[1L]) / 1024^2,
                 error = function(e) NA_real_)
    }
    for (vram in Sys.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_used")) {
        gtt <- sub("vram_used$", "gtt_used", vram)
        cat(sprintf("MEM %-25s %s total used MiB  VRAM=%.1f GTT=%.1f\n",
                    stage, basename(dirname(dirname(vram))), read_counter(vram),
                    if (file.exists(gtt)) read_counter(gtt) else NA_real_))
    }
    fds <- Sys.glob("/proc/self/fd/[0-9]*")
    seen <- character()
    for (fd in fds[grepl("^/dev/dri/", Sys.readlink(fds))]) {
        lines <- tryCatch(suppressWarnings(readLines(file.path("/proc/self/fdinfo", basename(fd)),
                                                     warn = FALSE)), error = function(e) character())
        field <- function(name) trimws(sub("^[^:]*:", "", grep(paste0("^", name, ":"),
                                                               lines, value = TRUE)[1L]))
        id <- field("drm-client-id")
        key <- paste(field("drm-pdev"), id)
        if (is.na(id) || key %in% seen) next
        seen <- c(seen, key)
        cat(sprintf("MEM %-25s PID=%d client=%s VRAM=%s GTT=%s\n", stage, Sys.getpid(),
                    key, field("drm-memory-vram"), field("drm-memory-gtt")))
    }
}

read_requests <- function(model, model_path, trace_dir, quality, sample_rows, records = NULL) {
    if (!is.null(trace_dir)) {
        input <- readRDS(file.path(trace_dir, "input.rds"))
        if (!identical(normalizePath(input$model, mustWork = TRUE), model_path))
            stop("The trace was recorded with a different model.")
        return(list(trace = input))
    }
    rows <- sprintf("%04d = %05d", 1:2000, (1:2000 * 7919) %% 100000)
    task <- paste(c("Look up the values in this table.", rows,
                    "Return the rows for keys 0017, 0999 and 1985 in order.",
                    "Then write a short R function to look up any key in the table."),
                  collapse = "\n")
    request <- function(task, expected) {
        built <- llama_chat_build(model, list(list(role = "user", content = task)),
                                  enable_thinking = FALSE)
        if (Sys.getenv("KV_VERBOSE") == "1") cat(paste(expected, collapse = "\n"), "\n")
        list(prompt = built$prompt, sampling = list(seed = 42L),
             max_tokens = if (quality != "0") 1024L else 256L, expected = expected)
    }
    inputs <- list()
    if (quality != "sample")
        inputs$lookup <- request(task, rows[c(17, 999, 1985)])
    if (quality == "1") {
        inputs$range <- request(paste(c("Read this table.", rows,
            "Copy keys 0951 through 1020 inclusive, in order. Output only one key = value per line."),
            collapse = "\n"), rows[951:1020])
    }
    if (quality != "0") {
        keys <- 1:1800
        other <- sprintf("%04d = %05d", keys, (keys * 3571 + 31) %% 100000)
        wanted <- seq.int(5L, 1775L, by = 30L)
        if (is.null(records)) {
            # Remove only distractors. The full table reproduces the original prompt.
            rest <- setdiff(keys, wanted)
            select <- round(seq(1, length(rest), length.out = sample_rows - length(wanted)))
            records <- other[sort(c(wanted, rest[select]))]
        }
        inputs$sample <- request(paste(c("Read the following records.", rev(records),
            "Return exactly the following keys in the requested order, one key = value per line.",
            paste(sprintf("%04d", wanted), collapse = ", ")), collapse = "\n"), other[wanted])
        inputs$sample$records <- records
    }
    inputs
}

# Score each reference token from the preceding true prefix, without sampling.
# The first token provides context and is excluded from the denominator.
score_text <- function(ctx, text) {
    ids <- llama_tokenize(ctx, text, add_special = FALSE, parse_special = FALSE)
    if (length(ids) < 2L || length(ids) > llama_n_ctx(ctx))
        stop("PPL input must contain 2 to n_ctx tokens.")
    llama_memory_clear(ctx)
    loss <- numeric(length(ids) - 1L)
    for (i in seq_along(loss)) {
        .Call("r_llama_prefill_batch", ctx, ids[i], PACKAGE = "llamaR")
        logits <- llama_get_logits_ith(ctx, -1L)
        high <- max(logits)
        target <- logits[ids[i + 1L] + 1L]
        if (!is.finite(high) || !is.finite(target)) stop("Invalid PPL logits at token ", i + 1L)
        loss[i] <- (high - target) + log(sum(exp(logits - high)))
    }
    list(ids = ids, ppl = exp(mean(loss)))
}

run_cache <- function(model, inputs, type, pair, n_ctx, synthetic, report_memory, wait_after,
                      run_prompt, score_text, passage, n_ubatch) {
    verbose <- Sys.getenv("KV_VERBOSE") == "1"
    if (verbose) cat("\nCache:", type, " FA=on  temp=0\n")
    # Sum actual KV allocations, excluding recurrent and compute buffers.
    llama_set_verbosity(2L)
    log <- tryCatch(utils::capture.output({
        ctx <- llama_new_context(model, n_ctx = n_ctx, n_ubatch = n_ubatch, flash_attn = "on",
                                 type_k = pair[1L], type_v = pair[2L])
    }), finally = llama_set_verbosity(1L))
    on.exit(report_memory(paste(type, "context freed"), {
        release <- llama_free_context(ctx, wait_vram = wait_after)
        if (wait_after) {
            cat(sprintf("VRAM after %s: %s in %.0f ms | free %.3f -> %.3f GiB | target %.3f GiB\n",
                        type, release$status, release$elapsed * 1000, release$before / 1024^3,
                        release$free / 1024^3, release$target / 1024^3))
        }
    }))
    free <- attr(ctx, "vram_before", exact = TRUE)
    if (is.null(free)) free <- NA_real_
    if (verbose) writeLines(log)
    kv <- grep("KV buffer size =", log, fixed = TRUE, value = TRUE)
    kv_mib <- if (length(kv)) sum(as.numeric(sub(".*= *([0-9.]+) MiB.*", "\\1", kv))) else NA_real_
    report_memory(paste(type, "context created"))
    actual <- llama_n_ubatch(ctx)
    if (actual != n_ubatch)
        stop("Requested n_ubatch=", n_ubatch, " but the context uses ", actual, ".")
    if (!llama_context_flash_attn(ctx)$enabled) stop("Flash Attention is disabled.")
    invisible(llama_generate(ctx, "Count from one to ten:", max_new_tokens = 2L, temp = 0))
    llama_synchronize(ctx)
    prompts <- lapply(inputs, run_prompt, ctx = ctx, type = type, synthetic = synthetic,
                      report_memory = report_memory, verbose = verbose)
    score <- if (!is.null(passage)) score_text(ctx, passage)
    list(prompts = prompts, score = score, type = type, kv_mib = kv_mib,
         free = free / 1024^3, context_log = log)
}

run_prompt <- function(input, ctx, type, synthetic, report_memory, verbose) {
    ids <- llama_tokenize(ctx, input$prompt, parse_special = TRUE)
    if (!is.null(input$tokens) && !identical(ids, input$tokens))
        stop("Tokenized prompt differs from the saved request.")
    limit <- min(input$max_tokens, llama_n_ctx(ctx) - length(ids) - 8L)
    if (limit < 1L) stop("Prompt does not fit in the context.")
    if (verbose) cat(sprintf("n_ctx=%d prompt=%d max_new_tokens=%d\n", llama_n_ctx(ctx), length(ids), limit))

    # Each task starts from an empty context, excluding warm-up and other tasks.
    llama_memory_clear(ctx)
    llama_perf_reset(ctx)
    batch <- llama_n_batch(ctx)
    for (i in seq.int(1L, length(ids), by = batch)) {
        last <- min(length(ids), i + batch - 1L)
        .Call("r_llama_prefill_batch", ctx, ids[i:last], PACKAGE = "llamaR")
    }
    # A final one-token prompt batch is charged to t_eval_ms by llama.cpp.
    prefill <- llama_perf(ctx)
    report_memory(paste(type, "prefilled"))
    llama_perf_reset(ctx)
    sampling <- input$sampling
    sampling$temp <- 0
    state <- do.call(llama_gen_begin_at, c(list(ctx, length(ids), max_new_tokens = limit),
                                           sampling, input$constraints))
    chunks <- character(limit)
    tokens <- integer(limit)
    reason <- "limit"
    for (i in seq_len(limit)) {
        chunk <- llama_gen_next(state)
        tokens[i] <- .Call("r_llama_last_token", state, PACKAGE = "llamaR")
        if (is.null(chunk)) {
            reason <- sprintf("EOG(id=%d)", tokens[i])
            break
        }
        chunks[i] <- chunk
    }
    tail_text <- llama_gen_end(state)
    llama_synchronize(ctx)
    p <- llama_perf(ctx)
    report_memory(paste(type, "decoded"))
    # The native n_eval counter has a floor of one even for immediate EOG.
    decoded <- if (reason == "limit") limit else i - 1L
    rate <- function(n, ms) if (n > 0 && ms > 0) 1000 * n / ms else NA_real_
    text <- paste0(paste0(chunks, collapse = ""), tail_text)
    if (verbose && synthetic) cat(text, "\n")
    hits <- "-"
    if (synthetic) {
        # Match a key and its value on one line, allowing Markdown formatting.
        matched <- vapply(strsplit(input$expected, " = ", fixed = TRUE), function(pair) {
            pattern <- sprintf("\\b%s\\b[^0-9\\r\\n]{1,24}\\b%s\\b", pair[1L], pair[2L])
            grepl(pattern, text, perl = TRUE)
        }, logical(1))
        hits <- sprintf("%d/%d", sum(matched), length(matched))
    }
    row <- data.frame(Prefill = rate(length(ids), prefill$t_p_eval_ms + prefill$t_eval_ms),
                      Decode = rate(decoded, p$t_eval_ms),
                      Tokens = decoded, Stop = reason, Hits = hits)
    result <- list(ids = ids, tokens = tokens[seq_len(i)], text = text, row = row)
    if (synthetic && !is.null(input$records)) {
        result$prompt <- input$prompt
        result$expected <- input$expected
        result$records <- input$records
    }
    result
}

# All GPU work, including planning, belongs to the worker. Only ordinary
# R values cross the process boundary. The parent never loads llamaR.
run_modes <- function(types, model_path, n_ctx, trace_dir, quality, sample_rows, read_requests, run_cache,
                      report_memory, run_prompt, score_text, passage, records = NULL, n_ubatch = 256L) {
    # A profile can vary microbatch size between contexts on the same model.
    if (length(n_ubatch) == 1L) n_ubatch <- rep(n_ubatch, length(types))
    stopifnot(length(n_ubatch) == length(types))
    suppressPackageStartupMessages(library(llamaR))
    if (!"wait_vram" %in% names(formals(llama_free_context)))
        stop("Reinstall llamaR with wait_vram support before running this check.")
    verbose <- Sys.getenv("KV_VERBOSE") == "1"
    if (verbose) cat(sprintf("\nPID=%d cache=%s\n", Sys.getpid(), paste(types, collapse = ",")))
    if (!llama_supports_gpu()) stop("This VRAM check requires a GPU backend.")
    report_memory("before planning")
    pairs <- lapply(strsplit(types, "/", fixed = TRUE), rep_len, length.out = 2L)
    for (i in which(!duplicated(types))) {
        type <- types[i]
        pair <- pairs[[i]]
        if (verbose) cat("VRAM plan:", type, "\n")
        plan <- function() llamaR:::.anthropic_check_vram(
            model_path, n_ctx, -1L, "layer", NULL, 8192L, NULL,
            llamaR:::llamar_cache_args(pair[1L], pair[2L], "on"))
        if (verbose) plan() else suppressMessages(plan())
    }
    report_memory("after planning")
    model <- llama_load_model(model_path, n_gpu_layers = -1L, split_mode = "layer")
    on.exit(report_memory("model freed", llama_free_model(model)))
    report_memory("model loaded")
    inputs <- read_requests(model, model_path, trace_dir, quality, sample_rows, records)
    lapply(seq_along(types), function(i)
        run_cache(model, inputs, types[i], pairs[[i]], n_ctx, is.null(trace_dir), report_memory,
                  wait_after = i < length(types), run_prompt = run_prompt,
                  score_text = score_text, passage = passage, n_ubatch = n_ubatch[i]))
}

reference_text <- function() {
    path <- Sys.getenv("KV_PPL_FILE")
    if (nzchar(path)) return(paste(readLines(path, encoding = "UTF-8", warn = FALSE),
                                  collapse = "\n"))
    paste("A weather station records the time and temperature once every minute.",
          "The logger writes a row only when the sensor returns a valid reading.",
          "A missing row therefore means that no measurement is available.",
          "It does not mean the temperature was zero. Before computing hourly averages,",
          "the analyst checks the timestamps, removes duplicate records and reports",
          "the number of observations in every hour. On Monday the clock was reset",
          "while the battery was replaced. The technician noted the exact time",
          "in the maintenance log, so the analyst could correct the timestamps",
          "without changing the measured temperatures.")
}

# Independent check of the synthetic sample only. Keep the original regex
# Hits for comparison. Ambiguous lines remain visible in the saved raw reply.
sample_audit <- function(reply) {
    split_rows <- function(rows) {
        pairs <- do.call(rbind, strsplit(rows, " = ", fixed = TRUE))
        setNames(pairs[, 2L], pairs[, 1L])
    }
    expected <- split_rows(reply$expected)
    records <- split_rows(reply$records)
    keys <- names(expected)
    lines <- strsplit(reply$text, "\n", fixed = TRUE)[[1L]]
    # Allow numbered lists, Markdown tables and punctuation around the fields.
    cleaned <- sub("^\\s*[0-9]+[.)]\\s+(?=.*[0-9]+[^0-9]+[0-9]+)", "", lines, perl = TRUE)
    fields <- regmatches(cleaned, gregexpr("[0-9]+", cleaned))
    valid <- vapply(fields, function(x)
        length(x) == 2L && nchar(x[1L]) <= 4L && nchar(x[2L]) <= 5L, logical(1))
    found <- vapply(fields[valid], function(x) sprintf("%04d", as.integer(x[1L])), "")
    values <- vapply(fields[valid], function(x) sprintf("%05d", as.integer(x[2L])), "")
    pos <- match(keys, found)
    counts <- tabulate(match(found, keys), nbins = length(keys))
    got <- values[pos]
    source_key <- names(records)[match(got, records)]
    status <- ifelse(counts == 0L, "missing", ifelse(counts > 1L, "duplicate",
        ifelse(got == expected, "ok", ifelse(is.na(source_key), "wrong", "other_key"))))
    # A missing key alone should not make every later pair look reordered.
    ordered <- found[found %in% keys & !duplicated(found)]
    in_order <- identical(unname(ordered), keys[keys %in% ordered])
    audit <- data.frame(key = keys, expected = unname(expected), actual = got,
                        source_key = source_key, line = which(valid)[pos],
                        occurrences = counts, status = status, row.names = NULL)
    list(audit = audit, lines = lines, in_order = in_order,
         extra = sum(!found %in% keys), unparsed = sum(!valid & lengths(fields) > 0L))
}

sample_directory <- function(prefix = "kv-sample-") {
    root <- path.expand("~/.local/state/llamaR")
    if (!dir.exists(root)) dir.create(root, recursive = TRUE, mode = "0700")
    path <- tempfile(prefix, tmpdir = root)
    if (!dir.create(path, mode = "0700")) stop("Cannot create sample report directory.")
    path
}

report_samples <- function(results, path = sample_directory(), quiet = FALSE) {
    first <- results[[1L]]$prompts$sample
    writeBin(charToRaw(enc2utf8(first$prompt)), file.path(path, "prompt.txt"))
    writeLines(as.character(first$ids), file.path(path, "prompt-ids.txt"))
    writeLines(first$expected, file.path(path, "expected.txt"))
    writeLines(first$records, file.path(path, "records.txt"))
    stats <- lapply(seq_along(results), function(i) {
        x <- results[[i]]
        sample <- x$prompts$sample
        if (!identical(sample$ids, first$ids)) stop("Sample input tokens differ between runs.")
        parsed <- sample_audit(sample)
        audit <- parsed$audit
        name <- sprintf("%02d-%s", i, gsub("/", "-", x$type, fixed = TRUE))
        prefix <- file.path(path, name)
        writeBin(charToRaw(enc2utf8(sample$text)), paste0(prefix, ".txt"))
        writeLines(as.character(sample$tokens), paste0(prefix, ".ids"))
        utils::write.csv(audit, paste0(prefix, ".csv"), row.names = FALSE, na = "")
        status <- audit$status
        bad <- which(status != "ok")
        if (!quiet && length(bad)) {
            j <- bad[1L]
            line <- audit$line[j]
            actual <- if (is.na(line)) "no parsed pair" else
                encodeString(substr(parsed$lines[line], 1L, 80L), quote = '"')
            cat(sprintf("Run %d first issue: %s | %s | %s\n",
                        i, sample$expected[j], status[j], actual))
        }
        data.frame(Run = i, KV = x$type, Hits = sample$row$Hits,
                   Pairs = sum(status == "ok"), Wrong = sum(status == "wrong"),
                   OtherKey = sum(status == "other_key"), Missing = sum(status == "missing"),
                   Dup = sum(status == "duplicate"), Extra = parsed$extra,
                   Unparsed = parsed$unparsed, Ordered = parsed$in_order)
    })
    table <- do.call(rbind, stats)
    if (quiet) return(table)
    print(table, row.names = FALSE)
    f16 <- which(vapply(results, function(x) x$type == "f16", logical(1)))
    if (length(f16) >= 2L) {
        a <- results[[f16[1L]]]$prompts$sample
        b <- results[[f16[2L]]]$prompts$sample
        cat(sprintf("F16 runs %d/%d: same tokens=%s, same bytes=%s\n", f16[1L], f16[2L],
                    identical(a$tokens, b$tokens), identical(charToRaw(a$text), charToRaw(b$text))))
    }
    cat("Sample replies and per-key CSV:", path, "\n")
}

print_summary <- function(results, quality, rounds) {
    first <- results[[1L]]
    if (quality == "1") {
        ref <- first$score$ids
        if (!all(vapply(results, function(x) identical(x$score$ids, ref), logical(1))))
            stop("PPL token IDs differ between runs.")
        scores <- vapply(results, function(x) sprintf("%s=%.4f", x$type, x$score$ppl), "")
        cat(sprintf("PPL (%d tokens, run order): %s\n", length(ref) - 1L,
                    paste(scores, collapse = " | ")))
    }
    cat("Cache = K/V | Prefill, Decode: tok/s | Diff = first token differing from run 1\n")
    rows <- lapply(seq_along(results), function(i) {
        x <- results[[i]]
        do.call(rbind, lapply(names(first$prompts), function(task) {
            a <- first$prompts[[task]]
            b <- x$prompts[[task]]
            if (!identical(a$ids, b$ids)) stop("Input tokens differ for ", task)
            n <- min(length(a$tokens), length(b$tokens))
            different <- which(a$tokens[seq_len(n)] != b$tokens[seq_len(n)])
            diff <- if (length(different)) different[1L] else if (
                length(a$tokens) != length(b$tokens)) n + 1L else "-"
            data.frame(Run = i, Cache = x$type, Task = task, Prompt = length(b$ids),
                       KV_MiB = x$kv_mib, FreeGiB = round(x$free, 2), b$row,
                       SameText = identical(a$text, b$text), Diff = as.character(diff))
        }))
    })
    table <- do.call(rbind, rows)
    if (length(results) == 1L) table[c("SameText", "Diff")] <- NULL
    rates <- c("Prefill", "Decode")
    if (rounds > 1L) {
        medians <- stats::aggregate(table[rates], table[c("Cache", "Task")], stats::median)
        medians[rates] <- round(medians[rates], 2)
    }
    if (quality == "sample") table[c("Task", "Hits")] <- NULL
    table[rates] <- round(table[rates], 2)
    print(table, row.names = FALSE, width = 140)
    if ("sample" %in% names(first$prompts)) report_samples(results)
    if (rounds > 1L) {
        cat("Median tok/s across", rounds, "rounds\n")
        print(medians, row.names = FALSE)
    }
}

main <- function() {
    args <- commandArgs(trailingOnly = TRUE)
    stopifnot(length(args) <= 2L)
    model_path <- if (length(args)) args[1L] else
        "/mnt/Data3/DS_Data/llm_models/Qwen3.5-4B-Q4_K_M.gguf"
    if (!nzchar(model_path)) stop("Empty model path. Set MODEL or pass the GGUF path.")
    model_path <- normalizePath(model_path, mustWork = TRUE)
    n_ctx <- count_option("KV_N_CTX", "32000", 1L, .Machine$integer.max)
    n_ubatch <- kv_ubatch()
    sample_rows <- count_option("KV_SAMPLE_ROWS", "1800", 60L, 1800L)
    verbose <- identical(Sys.getenv("KV_VERBOSE"), "1")
    rounds <- count_option("KV_REPEATS", "1", 1L, .Machine$integer.max)
    quality <- Sys.getenv("KV_QUALITY", "0")
    if (!quality %in% c("0", "1", "sample")) stop("KV_QUALITY must be 0, 1 or sample.")
    if (quality != "0" && length(args) == 2L)
        stop("Use the synthetic quality checks without a trace directory.")
    schedule <- rep(cache_types(), times = rounds)
    mode <- if (length(schedule) == 1L) "single" else if (Sys.getenv("KV_SHARED") == "1") "shared" else "isolated"
    cat(basename(model_path), " | ", mode, " | n_ctx=", n_ctx, " | n_ubatch=", n_ubatch,
        " | FA=on | temp=0\n", sep = "")
    params <- list(model_path = model_path, n_ctx = n_ctx, n_ubatch = n_ubatch,
                   quality = quality, sample_rows = sample_rows,
                   trace_dir = if (length(args) == 2L) args[2L] else NULL,
                   read_requests = read_requests, run_cache = run_cache, report_memory = report_memory,
                   run_prompt = run_prompt, score_text = score_text,
                   passage = if (quality == "1") reference_text() else NULL)
    if (mode != "isolated") {
        results <- do.call(run_modes, c(list(types = schedule), params))
    } else {
        if (!requireNamespace("callr", quietly = TRUE))
            stop("Install callr or use KV_ONLY to run each type separately.")
        # callr waits for process exit before starting the next worker.
        results <- lapply(schedule, function(type) {
            result <- callr::r(run_modes, args = c(list(types = type), params), show = verbose)
            report_memory(paste(type, "process exited"))
            result[[1L]]
        })
    }
    print_summary(results, quality, rounds)
}
if (sys.nframe() == 0L) main()
