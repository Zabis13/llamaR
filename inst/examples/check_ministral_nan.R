# Rscript inst/examples/check_ministral_nan.R [model.gguf] [prompt]
# Optional environment variables: N_CTX=65536, STEPS=5, VULKAN_DEVICE=Vulkan0
# Only llamaR. No server, chat template, grammar or random sampling.
suppressPackageStartupMessages(library(llamaR))

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args)) args[1L] else
    "/mnt/Data3/DS_Data/llm_models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
prompt <- if (length(args) >= 2L) args[2L] else "Hello"
n_ctx <- as.integer(Sys.getenv("N_CTX", "65536"))
steps <- as.integer(Sys.getenv("STEPS", "5"))
stopifnot(file.exists(path), nzchar(prompt), n_ctx >= 8L, steps >= 2L, steps + 5 <= n_ctx)
if (!is.loaded("r_llama_prefill_batch", PACKAGE = "llamaR")) {
    stop("Installed llamaR lacks r_llama_prefill_batch. Install the current llamaR sources.")
}

devices <- llama_backend_devices()
vk <- grep("^Vulkan", devices$name, value = TRUE)
gpu <- Sys.getenv("VULKAN_DEVICE", if (length(vk)) vk[1L] else "Vulkan0")
cat("llamaR", as.character(packageVersion("llamaR")), "\nModel", path,
    "\nGreedy, temperature=0, repeat_penalty=1, steps=", steps, "\n")
print(devices, row.names = FALSE)

probe <- function(cpu, flash, reference) {
    if (!cpu && (!llama_supports_gpu() || !gpu %in% vk)) {
        stop("Requested Vulkan device unavailable. CPU fallback disabled.")
    }
    # An empty explicit device list prevents automatic GPU selection on CPU.
    model <- llama_load_model(path, n_gpu_layers = if (cpu) 0L else -1L,
                              devices = if (cpu) character(0) else gpu)
    on.exit(llama_free_model(model))
    ctx <- llama_new_context(model, n_ctx = n_ctx, flash_attn = flash)
    on.exit(llama_free_context(ctx), add = TRUE, after = FALSE)
    ids <- llama_tokenize(ctx, prompt, add_special = TRUE, parse_special = FALSE)
    if (!length(ids) || length(ids) > 5L) {
        stop(sprintf("Expected 1-5 input tokens including BOS, got %d", length(ids)))
    }
    if (!is.null(reference) && !identical(ids, reference)) stop("Input token IDs differ")
    cat(sprintf("device=%s n_ctx=%d flash=%s input_tokens=%d ids=%s\n",
                if (cpu) "CPU" else gpu, llama_n_ctx(ctx),
                llama_context_flash_attn(ctx)$type_name, length(ids), paste(ids, collapse = ",")))
    llama_memory_clear(ctx)
    batch <- ids
    output <- integer()
    status <- "finite"
    for (step in seq_len(steps)) {
        # This llamaR entry point decodes the supplied batch and synchronizes.
        # It preserves the KV cache between the prompt and single-token calls.
        .Call("r_llama_prefill_batch", ctx, batch, PACKAGE = "llamaR")
        logits <- llama_get_logits_ith(ctx, -1L)
        nan <- sum(is.na(logits))
        pos <- sum(logits == Inf, na.rm = TRUE)
        neg <- sum(logits == -Inf, na.rm = TRUE)
        phase <- if (step == 1L) "prefill" else "decode"
        cat(sprintf("step=%d phase=%s vocab=%d NaN=%d +Inf=%d -Inf=%d\n",
                    step, phase, length(logits), nan, pos, neg))
        if (nan || pos || !any(is.finite(logits))) {
            status <- sprintf("invalid logits at %s step %d", phase, step)
            break
        }
        # Negative infinity can mask individual tokens. It receives zero mass.
        # Show raw softmax before the greedy choice, normalized over all IDs.
        top <- head(order(logits, decreasing = TRUE), 5L)
        weights <- exp(logits - max(logits))
        cat("  top5(id/logit/p)",
            paste(sprintf("%d/%.6g/%.6g", top - 1L, logits[top], weights[top] / sum(weights)),
                  collapse = " "), "\n")
        id <- which.max(logits) - 1L
        output <- c(output, id)
        eog <- llama_vocab_is_eog(model, id)
        cat(sprintf("  greedy=%d control=%s EOG=%s\n", id,
                    llama_vocab_is_control(model, id), eog))
        if (eog) {
            status <- sprintf("EOG at step %d", step)
            break
        }
        batch <- id
    }
    list(ids = ids, output = output, status = status)
}

cases <- list(Vulkan = c(FALSE, FALSE), CPU = c(TRUE, FALSE),
              Vulkan_no_flash = c(FALSE, TRUE))
reference <- NULL
results <- list()
for (label in names(cases)) {
    cat("\n---", label, "---\n")
    config <- cases[[label]]
    result <- tryCatch(probe(config[1L], if (config[2L]) "off" else "auto", reference),
                       error = function(e) list(status = paste("ERROR", conditionMessage(e))))
    if (is.null(reference)) reference <- result$ids
    results[[label]] <- result
    cat(label, result$status, "\n")
}
cat("\nSummary\n")
for (label in names(results)) {
    r <- results[[label]]
    cat(sprintf("%s: %s, generated IDs=[%s]\n", label, r$status, paste(r$output, collapse = ",")))
}
