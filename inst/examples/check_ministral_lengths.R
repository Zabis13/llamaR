# Rscript inst/examples/check_ministral_lengths.R [model.gguf]
# Default: 4 CPU, 6 Vulkan, 2 Vulkan without flash. FULL=1 restores all 69.
# SG_CONTROL=1 from llamaR root: CPU at 256/512 and 9 Vulkan points.
# SKIP_CPU=1 also works for timing the baseline in a separate process.
# Optional: SKIP_CPU=1 TRACE_DIR=/path/to/trace-... STEPS=5 N_CTX=65536 VULKAN_DEVICE=Vulkan0
# Only llamaR. Each point gets a fresh context. No server or chat rendering.
suppressPackageStartupMessages(library(llamaR))

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args)) args[1L] else
    "/mnt/Data3/DS_Data/llm_models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
n_ctx <- as.integer(Sys.getenv("N_CTX", "65536"))
full <- Sys.getenv("FULL") == "1"
skip_cpu <- Sys.getenv("SKIP_CPU") == "1"
steps <- as.integer(Sys.getenv("STEPS", if (full) "10" else "5"))
trace_dir <- Sys.getenv("TRACE_DIR")
control <- Sys.getenv("SG_CONTROL") == "1"
if (control) {
    stopifnot(!full, nzchar(trace_dir))
    cat("GGML_VK_MMQ_DIRECT requested:", Sys.getenv("GGML_VK_MMQ_DIRECT", "0"), "\n")
    archive <- system.file("lib", "libggml.a", package = "ggmlR", mustWork = TRUE)
    dll <- getLoadedDLLs()[["llamaR"]][["path"]]
    source_file <- "../ggmlR/src/ggml-vulkan/ggml-vulkan-matmul.cpp"
    cat("ggmlR", as.character(packageVersion("ggmlR")), archive, "\nllamaR", dll, "\n")
    if (packageVersion("ggmlR") < "0.9.4" || !file.exists(source_file) ||
        file.mtime(archive) < file.mtime(source_file) || file.mtime(dll) < file.mtime(archive))
        stop("Check working directory and rebuild ggmlR, then llamaR.")
}
stopifnot(file.exists(path), steps %in% 5:10, n_ctx >= 2048L + steps)
if (!is.loaded("r_llama_prefill_batch", PACKAGE = "llamaR")) {
    stop("Installed llamaR lacks r_llama_prefill_batch.")
}
set.seed(42L) # greedy selection below does not use random draws
devs <- llama_backend_devices()
vk <- grep("^Vulkan", devs$name, value = TRUE)
gpu <- Sys.getenv("VULKAN_DEVICE", if (length(vk)) vk[1L] else "Vulkan0")

# N-1 cases exercise a boundary during single-token decode as well as prefill.
sizes <- c(16L, 64L, 128L, 255L, 256L, 511L, 512L, 513L, 800L, 862L, 900L,
           1023L, 1024L, 1280L, 1535L, 1536L, 1792L, 2048L)
if (!full) sizes <- c(512L, 513L, 862L)
grid <- rbind(
    data.frame(label = c("Hello", as.character(sizes)), n = c(0L, sizes),
               batch = 2048L, ubatch = 512L),
    data.frame(label = "862", n = 862L, batch = 2048L, ubatch = c(256L, 1024L)),
    data.frame(label = "862", n = 862L, batch = c(512L, 1024L), ubatch = 512L)
)
if (!full) grid <- grid[grid$batch == 2048L, ]
if (control) {
    grid <- expand.grid(n = sizes, ubatch = c(256L, 512L, 1024L))
    grid$batch <- 2048L
    grid$label <- as.character(grid$n)
}

selected <- function(mode) {
    if (full || mode == "Vulkan") return(seq_len(nrow(grid)))
    if (control && mode == "CPU") return(which(grid$ubatch %in% c(256L, 512L)))
    baseline <- grid$ubatch == 512L
    if (mode == "Vulkan_no_flash") baseline <- baseline & grid$n %in% c(0L, 862L)
    which(baseline)
}

# Tokenize once per backend. Slice IDs, never characters. With TRACE_DIR the
# first 862 IDs are exactly the server input; longer cases continue the same
# token sequence without inserting another BOS. Do not print prompt contents.
make_inputs <- function(model, ctx) {
    hello <- llama_tokenize(ctx, "Hello", add_special = TRUE, parse_special = FALSE)
    if (nzchar(trace_dir)) {
        f <- file.path(trace_dir, "prompt.bin")
        text <- rawToChar(readBin(f, "raw", n = file.size(f)))
        Encoding(text) <- "UTF-8"
        base <- llama_tokenize(ctx, text, add_special = TRUE, parse_special = TRUE)
        if (length(base) != 862L) stop("TRACE_DIR must contain the 862-token prompt")
        rest <- if (llama_vocab_get_add_bos(model)) base[-1L] else base
        tokens <- c(base, rep_len(rest, max(sizes) - length(base)))
    } else {
        text <- paste(sprintf("Hello from station %d. The train arrives at platform %d.",
                              1:400, (1:400) %% 17L), collapse = "\n")
        tokens <- llama_tokenize(ctx, text, add_special = TRUE, parse_special = FALSE)
    }
    stopifnot(length(tokens) >= max(sizes))
    list(hello = hello, tokens = tokens[seq_len(max(sizes))])
}

top5 <- function(x) {
    if (anyNA(x) || any(x == Inf) || !any(is.finite(x))) return("undefined")
    idx <- head(order(x, decreasing = TRUE), 5L)
    z <- exp(x - max(x))
    paste(sprintf("%d/%.7g/%.7g", idx - 1L, x[idx], z[idx] / sum(z)), collapse = " ")
}

compare_first <- function(cpu, x) {
    if (is.null(cpu)) return("no matching CPU run")
    if (length(cpu) != length(x)) return("vocabulary mismatch")
    if (any(!is.finite(cpu)) || any(!is.finite(x))) return("nonfinite logits")
    delta <- abs(cpu - x)
    j <- which.max(delta)
    a <- which.max(cpu)
    b <- which.max(x)
    sprintf("max_abs=%.9g at_id=%d cpu_id=%d gpu_id=%d cpu_gap=%.8g gpu_gap=%.8g",
            delta[j], j - 1L, a - 1L, b - 1L, cpu[a] - cpu[b], x[b] - x[a])
}

crossings <- function(before, after) {
    first <- (before %/% 256L + 1L) * 256L
    if (first > after) return("-")
    # Every second boundary is also a multiple of 512.
    paste(seq.int(first, after, by = 256L), collapse = ",")
}

probe <- function(model, mode, point, inputs, cpu_first) {
    flash <- if (mode == "Vulkan_no_flash") "off" else "auto"
    ctx <- llama_new_context(model, n_ctx = n_ctx, n_batch = point$batch,
                             n_ubatch = point$ubatch, flash_attn = flash)
    on.exit(llama_free_context(ctx))
    batch <- llama_n_batch(ctx)
    ubatch <- llama_n_ubatch(ctx)
    ids <- if (point$n == 0L) inputs$hello else inputs$tokens[seq_len(point$n)]
    cat(sprintf("\n%s input=%s tokens=%d n_ctx=%d batch=%d ubatch=%d flash=%s\n",
                mode, point$label, length(ids), llama_n_ctx(ctx), batch, ubatch,
                llama_context_flash_attn(ctx)$type_name))
    if (batch != point$batch || ubatch != point$ubatch) stop("Batch settings were changed")
    llama_memory_clear(ctx)
    kv_end <- 0L
    first <- NULL
    top <- "-"
    status <- "finite"
    output <- integer()
    diff <- "-"
    # One prefill can require several logical batches. Inspect the last row
    # after every call, including intermediate prompt chunks.
    offset <- 0L
    step <- 1L
    trace_pipeline <- control && mode == "Vulkan" && Sys.getenv("GGML_VK_MMQ_DIRECT") == "1"
    if (trace_pipeline) {
        previous <- llama_get_verbosity()
        on.exit(llama_set_verbosity(previous), add = TRUE)
        llama_set_verbosity(2L)
    }
    repeat {
        if (offset < length(ids)) {
            end <- min(offset + batch, length(ids))
            chunk <- ids[seq.int(offset + 1L, end)]
            offset <- end
            phase <- "prefill"
        } else {
            phase <- "decode"
            chunk <- id
        }
        .Call("r_llama_prefill_batch", ctx, chunk, PACKAGE = "llamaR")
        if (trace_pipeline && step == 1L) llama_set_verbosity(previous)
        logits <- llama_get_logits_ith(ctx, -1L)
        kv <- llama_memory_seq_pos_range(ctx, 0L)
        after <- kv[["max"]] + 1L
        nan <- sum(is.na(logits))
        pos <- sum(logits == Inf, na.rm = TRUE)
        neg <- sum(logits == -Inf, na.rm = TRUE)
        cat(sprintf("  step=%d %s chunk=%d kv_pos=%d..%d kv_end=%d crossed=%s NaN=%d +Inf=%d -Inf=%d\n",
                    step, phase, length(chunk), kv[["min"]], kv[["max"]], after,
                    crossings(kv_end, after), nan, pos, neg))
        kv_end <- after
        if (step == 1L && offset == length(ids)) {
            first <- logits
            top <- top5(first)
            cat("  top5(id/logit/p)", top, "\n")
            if (mode != "CPU") {
                diff <- compare_first(cpu_first, first)
                cat("  vs CPU", diff, "\n")
            }
        }
        if (nan > 0L || pos > 0L || (control && neg > 0L) || !any(is.finite(logits))) {
            status <- sprintf("%s@%d:%s:kv%d", if (nan > 0L) "NaN" else "Inf",
                              step, phase, kv_end)
            break
        }
        if (offset < length(ids)) next
        id <- which.max(logits) - 1L
        output <- c(output, id)
        if (llama_vocab_is_eog(model, id)) {
            status <- paste0("EOG@", step)
            break
        }
        if (step == steps) break
        step <- step + 1L
    }
    cat("  result", status, "generated IDs", paste(output, collapse = ","), "\n")
    tps <- NA_real_
    if (control && mode == "Vulkan" && !grepl("^(NaN|Inf)", status)) {
        # The preceding correctness pass warms up the pipelines. Read the
        # logits inside the timed interval to wait for completion on Vulkan.
        elapsed <- numeric(3L)
        for (trial in seq_along(elapsed)) {
            llama_memory_clear(ctx)
            start <- proc.time()[["elapsed"]]
            .Call("r_llama_prefill_batch", ctx, ids, PACKAGE = "llamaR")
            y <- llama_get_logits_ith(ctx, -1L)
            elapsed[trial] <- proc.time()[["elapsed"]] - start
            if (any(!is.finite(y))) stop("Nonfinite logits during timed prefill")
            if (which.max(y) != which.max(first)) stop("Unstable prefill argmax")
        }
        if (median(elapsed) > 0) tps <- round(length(ids) / median(elapsed), 1)
        cat("  prefill seconds", elapsed, "median tokens/s", tps, "\n")
    }
    list(first = first, status = status, top = top, diff = diff, tps = tps)
}

run_mode <- function(mode, reference, cpu_results) {
    cpu <- mode == "CPU"
    if (!cpu && (!llama_supports_gpu() || !gpu %in% vk)) {
        stop("Requested Vulkan device unavailable. CPU fallback disabled.")
    }
    model <- llama_load_model(path, n_gpu_layers = if (cpu) 0L else -1L,
                              devices = if (cpu) character(0) else gpu)
    on.exit(llama_free_model(model))
    inputs <- local({
        ctx <- llama_new_context(model, n_ctx = 2048L)
        tryCatch(make_inputs(model, ctx), finally = llama_free_context(ctx))
    })
    if (!is.null(reference) && !identical(inputs, reference)) stop("Input token IDs differ")
    results <- rep(list(list(status = "-", first = NULL)), nrow(grid))
    for (i in selected(mode)) {
        j <- if (control) which(grid$n == grid$n[i] & grid$ubatch == 512L) else i
        ref <- if (!is.null(cpu_results)) cpu_results[[j]]$first else NULL
        results[[i]] <- tryCatch(probe(model, mode, grid[i, ], inputs, ref),
            error = function(e) {
                cat("  ERROR", conditionMessage(e), "\n")
                list(status = "ERROR", top = "-", diff = "-")
            })
        if (control && !cpu) {
            x <- results[[i]]$first
            if (is.null(ref) || is.null(x) || length(ref) != length(x) ||
                !all(is.finite(ref)) || !all(is.finite(x))) {
                results[[i]]$comparison <- "unavailable"
            } else {
                overlap <- length(intersect(head(order(ref, decreasing = TRUE), 5L),
                                            head(order(x, decreasing = TRUE), 5L)))
                results[[i]]$comparison <- sprintf("argmax=%s max_abs=%.6g top5=%d/5",
                    if (which.max(ref) == which.max(x)) "match" else "MISMATCH",
                    max(abs(ref - x)), overlap)
            }
        }
        if (!cpu) results[[i]]$first <- NULL
    }
    list(inputs = inputs, results = results)
}

cat("llamaR", as.character(packageVersion("llamaR")), "model", path,
    "\nsource", if (nzchar(trace_dir)) "trace" else "synthetic",
    "temperature=0 seed=42 steps=", steps, "Vulkan device", gpu, "\n")
summary_table <- grid[c("label", "batch", "ubatch")]
hello_report <- character()
reference <- cpu_results <- NULL
modes <- c(if (!skip_cpu) "CPU", "Vulkan", "Vulkan_no_flash")
if (control) modes <- c(if (!skip_cpu) "CPU", "Vulkan")
for (mode in modes) {
    run <- tryCatch(run_mode(mode, reference, cpu_results), error = function(e) {
        cat(mode, "ERROR", conditionMessage(e), "\n")
        NULL
    })
    if (is.null(run)) {
        summary_table[[mode]] <- "ERROR"
        next
    }
    reference <- run$inputs
    if (mode == "CPU") cpu_results <- run$results
    hello <- run$results[[1L]]
    hello_report <- c(hello_report, paste(mode, hello$top, hello$diff))
    summary_table[[mode]] <- vapply(run$results, function(x) x$status, "")
    if (control && mode == "CPU") {
        for (n in sizes) {
            a <- cpu_results[[which(grid$n == n & grid$ubatch == 512L)]]$first
            b <- cpu_results[[which(grid$n == n & grid$ubatch == 256L)]]$first
            cat("CPU 512 vs 256, tokens", n, compare_first(a, b), "\n")
        }
    }
    if (control && mode == "Vulkan") {
        summary_table$prefill_tps <- vapply(run$results, function(x)
            if (is.null(x$tps)) NA_real_ else x$tps, numeric(1))
        if (!skip_cpu)
            summary_table$vs_CPU_ubatch512 <- vapply(run$results, function(x) x$comparison, "")
    }
}
cat("\nSummary (step 1 = prefill, step 2 = first single-token decode)\n")
print(summary_table, row.names = FALSE, right = FALSE)
if (!control) cat("\nHello step 1, top5(id/logit/p)\n", paste(hello_report, collapse = "\n"), "\n", sep = "")
