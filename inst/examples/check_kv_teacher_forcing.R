# Rscript inst/examples/check_kv_teacher_forcing.R model.gguf [more.gguf] a.txt b.txt
# Each UTF-8 file ends in a reference continuation. Use independent texts.
# KV_LENGTHS=2048,8192,21988 KV_SCORE=128 KV_N_CTX=24576 KV_N_UBATCH=256
# KV_CONTROLS=512,128,64,32

suppressPackageStartupMessages(library(llamaR))

counts <- function(name, default, multiple = FALSE) {
    raw <- Sys.getenv(name, default)
    if (!grepl("^[0-9]+(,[0-9]+)*$", raw)) stop("Invalid ", name)
    x <- suppressWarnings(as.integer(strsplit(raw, ",", fixed = TRUE)[[1L]]))
    if (anyNA(x) || any(x < 1L) || (!multiple && length(x) != 1L))
        stop("Invalid ", name)
    unique(x)
}

score_window <- function(model, text, prefix, n_score, n_ctx, type, ubatch, ref = NULL) {
    ctx <- llama_new_context(model, n_ctx = n_ctx, n_ubatch = ubatch,
                             flash_attn = "on", type_k = type, type_v = type)
    on.exit(llama_free_context(ctx, wait_vram = TRUE))
    if (!isTRUE(llama_context_flash_attn(ctx)$enabled) || llama_n_ubatch(ctx) != ubatch)
        stop("Context does not match the requested Flash Attention or n_ubatch setting.")

    # Fix the target suffix for all prefix lengths. Reuse the same token IDs
    # across cache types and microbatch sizes within a comparison.
    if (is.null(ref)) {
        ids <- llama_tokenize(ctx, text, add_special = FALSE, parse_special = FALSE)
        if (length(ids) < prefix + n_score)
            stop("Text has ", length(ids), " tokens, need ", prefix + n_score,
                 ". Reduce KV_LENGTHS or KV_SCORE.")
        ids <- tail(ids, prefix + n_score)
        log_probs <- vector("list", n_score)
    } else {
        ids <- ref$ids
    }
    decode <- function(tokens)
        .Call("r_llama_prefill_batch", ctx, tokens, PACKAGE = "llamaR")
    batch <- llama_n_batch(ctx)
    for (start in seq.int(1L, prefix, by = batch))
        decode(ids[start:min(prefix, start + batch - 1L)])

    loss <- kl <- numeric(n_score)
    top <- integer(n_score)
    for (i in seq_len(n_score)) {
        # The final prefix logit predicts the first target. Feed only true tokens.
        if (i > 1L) decode(ids[prefix + i - 1L])
        z <- llama_get_logits_ith(ctx, -1L)
        if (!all(is.finite(z))) stop("Non-finite logits at target ", i)
        top[i] <- which.max(z)
        z <- z - max(z)
        lp <- z - log(sum(exp(z)))
        loss[i] <- -lp[ids[prefix + i] + 1L]
        if (is.null(ref)) {
            log_probs[[i]] <- lp
        } else {
            base <- ref$log_probs[[i]]
            kl[i] <- sum(exp(base) * (base - lp))
        }
    }
    nll <- mean(loss)
    stats <- data.frame(cache = type, n_ubatch = ubatch, n_ctx = llama_n_ctx(ctx),
                        prefix = prefix, scored = n_score, ppl = exp(nll),
                        delta_nll = if (is.null(ref)) 0 else nll - ref$nll,
                        kl = mean(kl),
                        top1_agreement = if (is.null(ref)) 1 else mean(top == ref$top))
    if (is.null(ref))
        return(list(ids = ids, log_probs = log_probs, top = top, nll = nll, stats = stats))
    stats
}

compare_window <- function(model, text, prefix, n_score, n_ctx, ubatch, controls) {
    score <- function(type, size, ref = NULL)
        score_window(model, text, prefix, n_score, n_ctx, type, size, ref)
    ref <- score("f16", ubatch)
    q8 <- score("q8_0", ubatch, ref)
    noise <- do.call(rbind, lapply(controls, function(size) score("f16", size, ref)))
    # The observed F16 range describes the controls for this window only.
    out <- rbind(ref$stats, q8, noise)
    out$f16_max_abs_delta_nll <- max(abs(noise$delta_nll))
    out$f16_max_kl <- max(noise$kl)
    out$f16_min_top1_agreement <- min(noise$top1_agreement)
    out
}

main <- function() {
    args <- unique(normalizePath(commandArgs(trailingOnly = TRUE), mustWork = TRUE))
    ext <- tolower(tools::file_ext(args))
    models <- args[ext == "gguf"]
    texts <- args[ext == "txt"]
    if (!length(models) || !length(texts) || any(!ext %in% c("gguf", "txt")))
        stop("Pass GGUF model paths and UTF-8 .txt files.")
    lengths <- counts("KV_LENGTHS", "2048,8192,21988", TRUE)
    n_score <- counts("KV_SCORE", "128")
    n_ctx <- counts("KV_N_CTX", "24576")
    ubatch <- counts("KV_N_UBATCH", "256")
    controls <- setdiff(counts("KV_CONTROLS", "512,128,64,32", TRUE), ubatch)
    if (max(lengths) > n_ctx - n_score) stop("Increase KV_N_CTX or reduce KV_LENGTHS.")
    if (!length(controls) || max(ubatch, controls) > min(n_ctx, 2048L))
        stop("Use distinct microbatch sizes within n_ctx and n_batch (2048).")

    root <- path.expand("~/.local/state/llamaR")
    if (!dir.exists(root)) dir.create(root, recursive = TRUE, mode = "0700")
    path <- tempfile("kv-teacher-", tmpdir = root)
    if (!dir.create(path, mode = "0700")) stop("Cannot create report directory.")
    report <- file.path(path, "metrics.csv")
    message("Report: ", report)
    run_model <- function(file) {
        model <- llama_load_model(file, n_gpu_layers = -1L)
        on.exit(llama_free_model(model))
        for (input in texts) {
            text <- paste(readLines(input, encoding = "UTF-8", warn = FALSE), collapse = "\n")
            if (!validUTF8(text) || !nzchar(text)) stop("Invalid or empty text: ", input)
            for (prefix in lengths) {
                message(basename(file), " | ", basename(input), " | prefix = ", prefix)
                rows <- compare_window(model, text, prefix, n_score, n_ctx, ubatch, controls)
                rows <- data.frame(model = file, input = input, reference_ubatch = ubatch, rows)
                append <- file.exists(report)
                write.table(rows, report, sep = ",", row.names = FALSE, col.names = !append,
                            append = append, qmethod = "double")
                print(rows[c("cache", "n_ubatch", "ppl", "delta_nll", "kl", "top1_agreement")],
                      row.names = FALSE, digits = 6)
            }
        }
    }
    for (file in models) run_model(file)
}

main()
