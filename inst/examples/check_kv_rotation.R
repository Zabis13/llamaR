# Rscript inst/examples/check_kv_rotation.R model.gguf
# Optional KV_N_CTX sets the same capacity for every run (default 32000).
# A = default rotation policy, B = LLAMA_ATTN_ROT_DISABLE=1.
# Run each context in a fresh process and verify the actual Vulkan settings.

check_rotation <- function(log, pair, disabled, n_ctx, file) {
    require_line <- function(pattern) {
        if (!any(grepl(pattern, log, perl = TRUE)))
            stop("Cannot confirm ", pattern, " in ", file, call. = FALSE)
    }
    require_line(sprintf("\\bn_ctx\\s*=\\s*%d\\b", n_ctx))
    require_line("flash_attn\\s*=\\s*enabled")
    buffers <- grep("KV buffer size =", log, fixed = TRUE, value = TRUE)
    if (!length(buffers) || !all(grepl("Vulkan0 KV buffer size =", buffers, fixed = TRUE)))
        stop("Expected all KV buffers on Vulkan0. See ", file, call. = FALSE)
    require_line(sprintf("K \\(%s\\):.*V \\(%s\\):", pair[1], pair[2]))
    flags <- vapply(c("k", "v"), function(component) {
        pattern <- paste0(".*attn_rot_", component, "\\s*=\\s*([01])\\b.*")
        line <- grep(pattern, log, perl = TRUE, value = TRUE)
        if (length(line) != 1L) stop("Cannot verify attn_rot_", component, " in ", file)
        sub(pattern, "\\1", line, perl = TRUE)
    }, "", USE.NAMES = FALSE)
    actual <- paste(flags, collapse = "/")
    expected <- paste(as.integer(!disabled & pair == "q8_0"), collapse = "/")
    if (actual != expected)
        stop("Expected attn_rot_k/v=", expected, ", got ", actual, ". See ", file)
    actual
}

rotation_run <- function(model, n_ctx, rows, type, disabled, root) {
    pair <- rep_len(strsplit(type, "/", fixed = TRUE)[[1L]], 2L)
    label <- if (disabled) "B" else "A"
    path <- file.path(root, paste(rows, paste(pair, collapse = "-"), label, sep = "-"))
    if (!dir.create(path, mode = "0700")) stop("Cannot create ", path)
    cat(sprintf("%s | rows=%d | K/V=%s | LLAMA_ATTN_ROT_DISABLE=%d\n",
                label, rows, paste(pair, collapse = "/"), as.integer(disabled)))
    params <- list(types = type, model_path = model, n_ctx = n_ctx, trace_dir = NULL,
                   quality = "sample", sample_rows = rows, read_requests = read_requests,
                   run_cache = run_cache, report_memory = report_memory,
                   run_prompt = run_prompt, score_text = score_text, passage = NULL)
    log_file <- file.path(path, "worker.log")
    runs <- callr::r(run_modes, args = params, stdout = log_file, stderr = "2>&1",
                     env = c(callr::rcmd_safe_env(),
                             LLAMA_ATTN_ROT_DISABLE = as.character(as.integer(disabled))))
    log <- runs[[1L]]$context_log
    context_file <- file.path(path, "context.log")
    writeLines(log, context_file)
    flags <- check_rotation(log, pair, disabled, n_ctx, context_file)
    stats <- report_samples(runs, path, quiet = TRUE)
    sample <- runs[[1L]]$prompts$sample
    if (length(sample$records) != rows || length(sample$expected) != 60L ||
        length(sample$ids) + 1024L + 8L > n_ctx)
        stop("Unexpected sample size or insufficient context for the full reply. See ", path)
    cat(sprintf("    attn_rot_k/v=%s | prompt=%d | pairs=%d/60\n",
                flags, length(sample$ids), stats$Pairs))
    list(sample = sample, stats = stats, flags = flags)
}

rotation_main <- function() {
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 1L || !nzchar(args[1L])) stop("Pass the model GGUF path.")
    model <- normalizePath(args[1L], mustWork = TRUE)
    n_ctx <- count_option("KV_N_CTX", "32000", 1L, .Machine$integer.max)
    root <- sample_directory("kv-rotation-")
    cat(basename(model), "| n_ctx =", n_ctx, "| FA=on | temp=0\n", root, "\n")
    writeLines(c(model, paste("n_ctx =", n_ctx), "A: default (0)", "B: disabled (1)"),
               file.path(root, "settings.txt"))
    results <- list()
    for (rows in c(900L, 1800L)) {
        types <- c("f16", "q8_0", if (rows == 900L) c("f16/q8_0", "q8_0/f16"))
        reference <- NULL
        for (type in types) {
            a <- rotation_run(model, n_ctx, rows, type, FALSE, root)
            b <- rotation_run(model, n_ctx, rows, type, TRUE, root)
            if (is.null(reference)) reference <- a$sample$ids
            if (!identical(reference, a$sample$ids) || !identical(reference, b$sample$ids))
                stop("Input token IDs differ at ", rows, " rows for ", type)
            x <- a$sample$tokens
            y <- b$sample$tokens
            common <- seq_len(min(length(x), length(y)))
            diff <- which(x[common] != y[common])
            first <- if (length(diff)) diff[1L] else if (length(x) != length(y))
                length(common) + 1L else NA_integer_
            same_text <- identical(charToRaw(enc2utf8(a$sample$text)),
                                   charToRaw(enc2utf8(b$sample$text)))
            if (type == "f16" && (!identical(x, y) || !same_text))
                warning("F16 control changed at ", rows, " rows. Check reproducibility.",
                        immediate. = TRUE, call. = FALSE)
            results[[length(results) + 1L]] <- data.frame(
                Rows = rows, Prompt = length(reference), KV = type,
                RotA = a$flags, RotB = b$flags, PairsA = a$stats$Pairs, PairsB = b$stats$Pairs,
                Delta = b$stats$Pairs - a$stats$Pairs,
                OtherKeyA = a$stats$OtherKey, OtherKeyB = b$stats$OtherKey,
                WrongA = a$stats$Wrong, WrongB = b$stats$Wrong,
                MissingA = a$stats$Missing, MissingB = b$stats$Missing,
                SameTokens = identical(x, y), SameText = same_text, FirstDiff = first)
            summary <- do.call(rbind, results)
            utils::write.csv(summary, file.path(root, "summary.csv"), row.names = FALSE, na = "")
        }
    }
    cat("\nA = default, B = rotation disabled, Delta = PairsB - PairsA\n")
    print(summary[c("Rows", "Prompt", "KV", "RotA", "RotB", "PairsA", "PairsB",
                    "Delta", "SameTokens", "SameText", "FirstDiff")], row.names = FALSE, width = 140)
    cat("Report:", root, "\n")
}

if (sys.nframe() == 0L) {
    script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
    source(file.path(dirname(normalizePath(script)), "check_kv_cache.R"))
    rotation_main()
}
