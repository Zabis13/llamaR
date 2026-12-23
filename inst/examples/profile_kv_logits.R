# Rscript inst/examples/profile_kv_logits.R /path/to/kv-rotation-...
# KV_SAMPLE_ROWS=1800 selects the 22K prompt and F16 controls at 256, 128, 32.
# Default: 900 rows (11K), single microbatch size.
# KV_N_UBATCH=32 selects smaller microbatches for the same saved prompt (default 256).
# All positions are 1-based. Force all 60 expected pairs in every mode,
# including any that free-running F16 omitted. No raw logits go to disk.

read_profile_case <- function(root, sample_rows = 900L) {
    if (!sample_rows %in% c(900L, 1800L)) stop("KV_SAMPLE_ROWS must be 900 or 1800.")
    settings <- readLines(file.path(root, "settings.txt"))
    model <- normalizePath(settings[1L], mustWork = TRUE)
    n_ctx <- as.integer(sub("^n_ctx = ", "", settings[2L]))
    folder <- file.path(root, paste0(sample_rows, "-f16-f16-A"))
    kv_folder <- file.path(root, paste0(sample_rows, "-q8_0-q8_0-A"))
    read_ids <- function(file) scan(file.path(folder, file), integer(), quiet = TRUE)
    prompt <- read_ids("prompt-ids.txt")
    saved_f16 <- read_ids("01-f16.ids")
    rows <- rev(readLines(file.path(folder, "records.txt")))
    targets <- readLines(file.path(folder, "expected.txt"))
    if (length(rows) != sample_rows || length(targets) != 60L || !length(saved_f16))
        stop("Incomplete rotation report for ", sample_rows, " rows.")
    free <- utils::read.csv(file.path(kv_folder, "01-q8_0.csv"), colClasses = "character")
    if (!identical(prompt, scan(file.path(kv_folder, "prompt-ids.txt"), integer(), quiet = TRUE)) ||
        !identical(paste(free$key, free$expected, sep = " = "), targets))
        stop("Saved Q8/Q8 audit and F16 prompt or targets differ.")

    # Verify the complete saved token layout before mapping offsets. On this
    # tokenizer each digit is a token, followed by a newline or the final EOG.
    encode <- function(lines) {
        if (!all(grepl("^[0-9]{4} = [0-9]{5}$", lines))) stop("Unexpected record format.")
        as.vector(vapply(lines, function(line) {
            digits <- utf8ToInt(line) - utf8ToInt("0") + 15L
            c(digits[1:4], 284L, 220L, digits[8:12], 198L)
        }, integer(12)))
    }
    table_ids <- encode(rows)
    table_start <- which(prompt == 284L)[1L] - 4L
    answer <- encode(targets)
    answer[length(answer)] <- 151645L
    # The 11K reference completed all 60 lines. The 22K F16 run ended at line 59.
    complete <- scan(file.path(root, "900-f16-f16-A", "01-f16.ids"), integer(), quiet = TRUE)
    if (!identical(prompt[table_start - 1L + seq_along(table_ids)], table_ids) ||
        !identical(answer, complete))
        stop("Unexpected Qwen token layout or incomplete 11K reference.")
    if (length(prompt) + length(answer) > n_ctx) stop("The full reference exceeds n_ctx.")
    row <- match(targets, rows)
    if (anyNA(row) || anyDuplicated(row)) stop("Missing or duplicate target rows.")
    key_pos <- table_start + (row - 1L) * 12L
    i <- seq_along(answer)
    offset <- (i - 1L) %% 12L
    key <- (i - 1L) %/% 12L + 1L
    positions <- data.frame(
        ReplyPos = i, ReplyAbs = length(prompt) + i, QueryPos = length(prompt) + i - 1L,
        Token = answer, KeyIndex = key, Key = substr(targets[key], 1L, 4L),
        Field = c(rep("key", 4), "equals", "space", rep("value", 5), "end")[offset + 1L],
        KeyPos = key_pos[key], ValuePos = key_pos[key] + 6L, SourcePos = key_pos[key] + offset,
        Distance = length(prompt) + i - (key_pos[key] + offset))
    positions$SourcePos[length(answer)] <- NA_integer_
    positions$Distance[length(answer)] <- NA_integer_  # EOG has no matching prompt token
    list(model = model, n_ctx = n_ctx, prompt = prompt, answer = answer,
         records = rev(rows), positions = positions, saved_f16 = saved_f16, free = free)
}

# run_modes loads the model once and releases each KV context before the next.
# Keep only the F16 log distributions in RAM, one vector per reply position.
profile_scorer <- function(case, baseline_only = FALSE) {
    ref <- vector("list", length(case$answer))
    rival <- integer(length(case$answer))
    function(input, ctx, type, synthetic, report_memory, verbose) {
        ids <- llama_tokenize(ctx, input$prompt, parse_special = TRUE)
        if (!identical(ids, case$prompt)) stop("Reconstructed prompt differs from saved IDs.")
        cat("Scoring", type, "| prompt =", length(ids), "| reply =", length(case$answer), "\n")
        decode <- function(tokens) .Call("r_llama_prefill_batch", ctx, tokens, PACKAGE = "llamaR")
        llama_memory_clear(ctx)
        batch <- llama_n_batch(ctx)
        for (start in seq.int(1L, length(ids), by = batch))
            decode(ids[start:min(start + batch - 1L, length(ids))])

        n <- length(case$answer)
        top <- integer(n)
        logp <- margin <- gap <- rms <- kl <- numeric(n)
        for (i in seq_len(n)) {
            # Last prompt token predicts reply token 1. Never feed a model prediction.
            if (i > 1L) decode(case$answer[i - 1L])
            z <- llama_get_logits_ith(ctx, -1L)
            if (!all(is.finite(z))) stop("Non-finite logits in ", type, " at ", i)
            target <- case$answer[i] + 1L
            top[i] <- which.max(z) - 1L
            centered <- z - max(z)
            lp <- centered - log(sum(exp(centered)))
            logp[i] <- lp[target]
            target_logit <- z[target]
            z[target] <- -Inf
            margin[i] <- target_logit - max(z)
            if (baseline_only) next
            if (type == "f16") {
                ref[[i]] <<- lp
            } else {
                # KV runs first after F16. Use its strongest non-target token
                # for all four gaps, even when the other modes rank it lower.
                if (type == "q8_0") rival[i] <<- which.max(z)
                gap[i] <- target_logit - z[rival[i]]
                # Subtract the mean to ignore additive shifts of the logits.
                delta <- ref[[i]] - lp
                rms[i] <- sqrt(mean((delta - mean(delta))^2))
                kl[i] <- sum(exp(ref[[i]]) * delta)
            }
        }
        result <- data.frame(Top = top, LogP = logp, Margin = margin, RMS = rms, KL = kl)
        if (type == "q8_0") {
            result$Rival <- rival - 1L
            result$BaseGap <- vapply(seq_len(n), function(i) {
                ref[[i]][case$answer[i] + 1L] - ref[[i]][rival[i]]
            }, numeric(1))
        }
        if (type != "f16") result$Gap <- gap
        result
    }
}

add_f16_controls <- function(out, sizes) {
    # Compare each mode to its own strongest incorrect token (Margin).
    # Gap instead tracks a fixed rival selected by Q8/Q8.
    margins <- out[paste0("Margin_F16_", sizes)]
    out$MinF16 <- do.call(pmin, margins)
    out$F16Range <- do.call(pmax, margins) - out$MinF16
    out$MarginDrop <- out$Margin_F16 - out$Margin_KV
    out$FormatCandidate <- with(out, Margin_KV < 0 & MinF16 > 0 & MarginDrop > F16Range)
    out
}

report_keys <- function(out, free, modes, path) {
    keys <- data.frame(Key = free$key, FreeKV = free$status)
    for (mode in modes) {
        top <- out[[paste0("Top_", mode)]]
        miss <- top != out$Token
        values <- miss & out$Field == "value"
        keys[[paste0("ValueMiss_", mode)]] <- keys$Key %in% out$Key[values]
        keys[[paste0("OtherMiss_", mode)]] <- keys$Key %in% out$Key[miss & !values]
        cat(sprintf("%s | wrong value digits: %d | affected keys: %d/60 | premature EOG: %d\n",
                    mode, sum(values), length(unique(out$Key[values])),
                    sum(miss & top == 151645L)))
    }
    # Compare at key level. A restored digit prefix can prevent later misses
    # within the same value, so count each key only once.
    bad <- keys$FreeKV != "ok"
    cat(sprintf("Saved Q8/Q8: %d failed keys | with correct prefixes: %d still have wrong digits, %d have all digits correct\n",
                sum(bad), sum(bad & keys$ValueMiss_KV), sum(bad & !keys$ValueMiss_KV)))
    if ("FormatCandidate" %in% names(out)) {
        flagged <- out$FormatCandidate & out$Field == "value"
        keys$FormatCandidate <- keys$Key %in% out$Key[flagged]
        cat(sprintf("Q8/Q8 value misses above F16 range: %d digits, %d keys, %d/%d saved failures\n",
                    sum(flagged), sum(keys$FormatCandidate), sum(bad & keys$FormatCandidate), sum(bad)))
        if (any(flagged))
            print(head(out[flagged, c("ReplyPos", "ReplyAbs", "Key", "KeyPos", "Distance",
                                      "MinF16", "Margin_KV", "MarginDrop", "F16Range")], 10L),
                  digits = 5, row.names = FALSE, width = 140)
    }
    utils::write.csv(keys, file.path(path, "keys.csv"), row.names = FALSE)
}

profile_main <- function() {
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 1L) stop("Pass the saved kv-rotation directory.")
    root <- normalizePath(args[1L], mustWork = TRUE)
    sample_rows <- count_option("KV_SAMPLE_ROWS", "900", 900L, 1800L)
    case <- read_profile_case(root, sample_rows)
    n_ubatch <- kv_ubatch()
    path <- sample_directory("kv-logits-")
    cat(basename(case$model), "| rows =", sample_rows, "| n_ctx =", case$n_ctx, "| n_ubatch =", n_ubatch,
        "| FA=on\n", path, "\n")
    Sys.setenv(LLAMA_ATTN_ROT_DISABLE = "0")
    types <- c("f16", "q8_0", "q8_0/f16", "f16/q8_0")
    modes <- c("F16", "KV", "K", "V")
    controls <- if (sample_rows == 1800L) setdiff(c(256L, 128L, 32L), n_ubatch) else integer()
    schedule <- c(types, rep("f16", length(controls)))
    sizes <- c(rep(n_ubatch, length(types)), controls)
    writeLines(c(root, case$model, paste("n_ctx =", case$n_ctx), paste("n_ubatch =", n_ubatch),
                 paste("rows =", sample_rows),
                 paste("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT =",
                       Sys.getenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", unset = "<unset>"))),
               file.path(path, "source.txt"))

    # Keep the weights resident. run_modes frees each context and waits for
    # VRAM recovery before the next one, including the extra F16 controls.
    primary <- n_ubatch
    profile_cache <- function(..., run_prompt, n_ubatch) {
        control <- n_ubatch != primary
        if (control) {
            cat("F16 control | n_ubatch =", n_ubatch, "\n")
            run_prompt <- profile_scorer(case, baseline_only = TRUE)
        }
        run <- run_cache(..., run_prompt = run_prompt, n_ubatch = n_ubatch)
        mode <- if (control) paste0("F16-", n_ubatch) else modes[match(run$type, types)]
        file <- file.path(path, paste0(mode, "-context.log"))
        writeLines(run$context_log, file)
        pair <- rep_len(strsplit(run$type, "/", fixed = TRUE)[[1L]], 2L)
        flags <- check_rotation(run$context_log, pair, FALSE, case$n_ctx, file)
        stats <- run$prompts$sample
        wrong <- which(stats$Top != case$answer)
        cat(mode, "| rotation", flags, "| first top-1 mismatch:", wrong[1L], "\n")
        if (control) stats <- stats[c("Top", "LogP", "Margin")]
        names(stats) <- paste0(names(stats), "_", sub("-", "_", mode))
        utils::write.csv(cbind(case$positions, stats), file.path(path, paste0(mode, ".csv")),
                         row.names = FALSE, na = "")
        stats
    }
    results <- run_modes(schedule, case$model, case$n_ctx, NULL, "sample", sample_rows,
                         read_requests, profile_cache, report_memory, profile_scorer(case), score_text,
                         passage = NULL, records = case$records, n_ubatch = sizes)
    out <- do.call(cbind, c(list(case$positions), results))
    # A positive excess means the joint change is larger than the sum of
    # the two individual changes measured from F16 at this same prefix.
    out$RMSExcess <- with(out, RMS_KV - RMS_K - RMS_V)
    out$LogPExcess <- with(out, abs(LogP_KV - LogP_F16) -
                              abs(LogP_K - LogP_F16) - abs(LogP_V - LogP_F16))
    names(out)[names(out) == "BaseGap_KV"] <- "Gap_F16"
    # Positive when the reference token loses more ground to the same
    # competitor than the sum of the individual signed losses predicts.
    out$ExtraGapLoss <- with(out, Gap_K + Gap_V - Gap_F16 - Gap_KV)
    out$OnlyBothMiss <- with(out, Top_F16 == Token & Top_K == Token &
                                  Top_V == Token & Top_KV != Token)
    if (sample_rows == 1800L) {
        out[[paste0("Margin_F16_", n_ubatch)]] <- out$Margin_F16
        out <- add_f16_controls(out, c(n_ubatch, controls))
    }
    utils::write.csv(out, file.path(path, "positions.csv"), row.names = FALSE, na = "")
    report_keys(out, case$free, modes, path)
    # Greedy and forced F16 share a prefix through the first different prediction.
    n <- min(length(case$saved_f16), length(case$answer))
    common <- seq_len(n)
    first <- which(case$saved_f16[common] != case$answer[common])
    if (length(first)) common <- seq_len(first[1L])
    if (any(out$Top_F16[common] != case$saved_f16[common]))
        warning("F16 argmax differs from saved F16 on an identical prefix.")
    misses <- which(out$OnlyBothMiss)
    cat("Only Q8/Q8 missed:", length(misses), "positions\n")
    if (length(misses))
        print(out[head(misses, 10L), c("ReplyPos", "Key", "KeyPos", "Distance", "Token",
              "Rival_KV", "Gap_F16", "Gap_K", "Gap_V", "Gap_KV", "ExtraGapLoss")],
              digits = 5, row.names = FALSE, width = 140)
    for (metric in c("RMSExcess", "LogPExcess")) {
        ix <- which(out[[metric]] > 0)
        ix <- head(ix[order(out[[metric]][ix], decreasing = TRUE)], 10L)
        cat("\nLargest positive", metric, "values:\n")
        print(out[ix, c("ReplyPos", "Key", "Field", "KeyPos", "Distance", metric, "OnlyBothMiss")],
              digits = 5, row.names = FALSE)
    }
    cat("Report:", path, "\n")
}

if (sys.nframe() == 0L) {
    folder <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])))
    source(file.path(folder, "check_kv_cache.R"))
    source(file.path(folder, "check_kv_rotation.R"))
    profile_main()
}
