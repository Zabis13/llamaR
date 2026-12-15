# Rscript inst/examples/replay_anthropic.R compare [trace-directory]
# Other modes: original, cpu, gpu, gpu-no-fa, upstream.
# Only open trusted input.rds files created by your own local server.
suppressPackageStartupMessages(library(llamaR))
args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[1] else "compare"
stopifnot(mode %in% c("original", "cpu", "gpu", "gpu-no-fa", "compare", "upstream"))
root <- path.expand("~/.local/state/llamaR")
if (length(args) >= 2L) {
    path <- normalizePath(args[2], mustWork = TRUE)
} else {
    files <- Sys.glob(file.path(root, "trace-*", "input.rds"))
    wanted <- Sys.getenv("LLAMAR_TRACE_TOKENS", "0")
    if (wanted != "0") {
        files <- files[vapply(files, function(f) {
            header <- readLines(file.path(dirname(f), "input.txt"), n = 1L, warn = FALSE)
            length(header) == 1L && grepl(paste0(" tokens=", wanted, " "), header, fixed = TRUE)
        }, logical(1))]
    }
    if (!length(files)) stop("No matching trace. Check the launcher's TRACE directory.")
    path <- dirname(files[which.max(file.mtime(files))])
}
Sys.umask("0077")
input <- readRDS(file.path(path, "input.rds"))
cat("Trace directory ", path, "\n", sep = "")
limit <- min(input$max_tokens, 300L)

replay <- function(kind) {
    cpu <- kind == "cpu"
    original <- kind == "original"
    layers <- if (cpu) 0L else if (original) input$n_gpu_layers else -1L
    device <- NULL
    if (!original && !cpu) {
        devs <- llama_backend_devices()
        device <- grep("^Vulkan", devs$name, value = TRUE)
        if (!length(device) || !llama_supports_gpu()) stop("No Vulkan backend")
    }
    model <- llama_load_model(input$model, n_gpu_layers = layers, devices = device,
                              split_mode = input$split_mode)
    on.exit(llama_free_model(model))
    fa <- if (kind == "gpu-no-fa") "off" else "auto"
    ctx <- llama_new_context(model, n_ctx = input$n_ctx, flash_attn = fa)
    on.exit(llama_free_context(ctx), add = TRUE, after = FALSE)
    ids <- llama_tokenize(ctx, input$prompt, parse_special = TRUE)
    if (!identical(ids, input$tokens)) stop("Tokenized prompt changed")
    sampling <- input$sampling
    if (!original) sampling$temp <- 0
    dest <- file.path(path, paste0(kind, ".txt"))
    writeLines(sprintf("tokens=%d temp=%g seed=%d layers=%d flash=%s",
                       length(ids), sampling$temp, sampling$seed, layers,
                       llama_context_flash_attn(ctx)$type_name), dest)
    llama_memory_clear(ctx)
    batch <- llama_n_batch(ctx)
    for (i in seq.int(1L, length(ids), by = batch)) {
        last <- min(length(ids), i + batch - 1L)
        .Call("r_llama_prefill_batch", ctx, ids[i:last], PACKAGE = "llamaR")
    }
    st <- do.call(llama_gen_begin_at, c(list(ctx, length(ids), max_new_tokens = limit),
                                       sampling, input$constraints))
    output <- integer()
    for (step in seq_len(limit)) {
        chunk <- if (step <= 5L || step %% 50L == 0L) {
            llamaR:::.trace_step(dest, model, ctx, st, step)
        } else llama_gen_next(st)
        if (is.null(chunk)) break
        output <- c(output, .Call("r_llama_last_token", st, PACKAGE = "llamaR"))
    }
    invisible(llama_gen_end(st))
    saveRDS(output, file.path(path, paste0(kind, "-ids.rds")))
    cat(sprintf("%s tokens=%d repeat4=%.3f\n", kind, length(output),
                llamaR:::.anthropic_repeat4(tail(output, 200L))))
    output
}

upstream <- function() {
    if (!is.null(input$constraints$grammar)) stop("Use a grammar-free trace for upstream")
    bin <- Sys.getenv("LLAMA_BIN", "/mnt/Data2/DS_projects/llama-b9245")
    common <- c("-m", shQuote(input$model), "-bf", shQuote(file.path(path, "prompt.bin")),
                "--no-escape", "-c", input$n_ctx, "-n", limit, "--seed", input$sampling$seed,
                "--temp", "0", "--repeat-penalty", input$sampling$repeat_penalty,
                "--repeat-last-n", input$sampling$repeat_last_n, "-ngl", "999",
                "--device", Sys.getenv("LLAMAR_VULKAN_DEVICE", "Vulkan0"), "--verbose-prompt")
    run <- function(tool, extra) {
        dest <- file.path(path, paste0(tool, ".txt"))
        status <- system2(file.path(bin, tool), c(common, extra),
                          stdout = dest, stderr = dest,
                          env = paste0("LD_LIBRARY_PATH=", shQuote(paste0(bin, ":", Sys.getenv("LD_LIBRARY_PATH")))))
        if (status != 0L) warning(tool, " exited with status ", status)
        log <- readLines(dest, warn = FALSE, encoding = "bytes")
        offload <- grep("offloaded [1-9][0-9]*/[0-9]+ layers to GPU", log, useBytes = TRUE)
        if (!length(offload) || !any(grepl("Vulkan[0-9]+", log, useBytes = TRUE))) {
            warning(tool, ": Vulkan offload unconfirmed. Inspect its private log.")
        } else cat(tool, "Vulkan offload confirmed\n")
        dest
    }
    # The raw completion path takes the already rendered prompt unchanged.
    dest <- run("llama-completion", "--no-conversation")
    lines <- readLines(dest, warn = FALSE, encoding = "bytes")
    rows <- grep("^[[:space:]]*[0-9]+ -> '", lines, value = TRUE, useBytes = TRUE)
    ids <- as.integer(sub("^[[:space:]]*([0-9]+) .*", "\\1", rows, useBytes = TRUE))
    if (length(ids) < length(input$tokens) ||
        !identical(ids[seq_along(input$tokens)], input$tokens)) {
        warning("Upstream input token equality could not be confirmed. Inspect llama-completion.txt")
    } else cat("llama-completion prompt token IDs match\n")
    # Recent llama-cli requires chat mode. Avoid applying the model template
    # twice. This is a separate control, not a guarantee of identical tokens.
    template <- file.path(path, "passthrough.jinja")
    writeBin(charToRaw("{{ messages[-1]['content'] }}"), template)
    invisible(run("llama-cli", c("--single-turn", "--jinja", "--chat-template-file", shQuote(template))))
}

if (mode == "upstream") {
    upstream()
} else if (mode == "compare") {
    original <- replay("original")
    cpu <- replay("cpu")
    gpu <- replay("gpu")
    n <- min(length(cpu), length(gpu))
    differ <- which(cpu[seq_len(n)] != gpu[seq_len(n)])
    if (identical(cpu, gpu)) cat("CPU and Vulkan token IDs match\n") else
        cat("First CPU/Vulkan difference at step", if (length(differ)) differ[1] else n + 1L, "\n")
} else {
    invisible(replay(mode))
}
