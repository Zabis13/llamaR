# Opt-in only. Token IDs, candidate probabilities and prompt bytes must never
# reach the ordinary server log. Capture one ticket in a new private directory.
.trace_directory <- function() {
    parent <- path.expand("~/.local/state/llamaR")
    if (!dir.exists(parent)) dir.create(parent, recursive = TRUE, mode = "0700")
    path <- tempfile("trace-", tmpdir = parent)
    if (!dir.create(path, mode = "0700")) stop("Cannot create trace directory")
    path
}

.trace_token <- function(model, ctx, id) {
    piece <- tryCatch(llama_token_to_piece(ctx, id, special = TRUE),
                      error = function(e) "<unavailable>")
    info <- llama_vocab_info(model)
    tags <- c(names(info)[info == id], llama_vocab_get_attr(model, id),
              if (llama_vocab_is_eog(model, id)) "EOG",
              if (llama_vocab_is_control(model, id)) "control",
              if (isTRUE(grepl("^[[:space:]]+$", piece, useBytes = TRUE))) "whitespace")
    sprintf("%d[%s]=%s", id, paste(unique(tags), collapse = ","),
            encodeString(piece, quote = '"'))
}

.trace_input <- function(path, model, ctx, input) {
    mask <- Sys.umask("0077")
    on.exit(Sys.umask(mask))
    saveRDS(input, file.path(path, "input.rds"))
    writeBin(charToRaw(enc2utf8(input$prompt)), file.path(path, "prompt.bin"))
    ids <- input$tokens
    edge <- unique(c(utils::head(seq_along(ids), 30L), utils::tail(seq_along(ids), 30L)))
    controls <- which(vapply(ids, function(id) llama_vocab_is_control(model, id), logical(1)))
    pos <- sort(unique(c(edge, controls)))
    lines <- vapply(pos, function(i) sprintf("%d %s", i, .trace_token(model, ctx, ids[i])), "")
    writeLines(c(sprintf("format=%d tokens=%d add_bos=%s add_eos=%s",
                         input$format, length(ids), llama_vocab_get_add_bos(model),
                         llama_vocab_get_add_eos(model)),
                 paste(names(input$sampling), unlist(input$sampling), sep = "="),
                 lines), file.path(path, "input.txt"))
}

.trace_top5 <- function(logits, sampled, eog) {
    finite <- is.finite(logits)
    pos_inf <- logits == Inf & !is.na(logits)
    ids <- utils::head(order(logits, decreasing = TRUE, na.last = NA), 5L)
    # Include the sampled and terminal IDs even when outside the top five.
    indices <- c(sampled + 1L, eog + 1L, ids)
    prob <- rep(NA_real_, length(indices))
    if (all(finite | logits == -Inf, na.rm = TRUE) && !anyNA(logits) && any(finite)) {
        weights <- exp(logits - max(logits))
        prob <- weights[indices] / sum(weights)
    }
    sprintf("raw_p=%.9g eog_id=%d eog_p=%.9g nan=%d +inf=%d -inf=%d top5(id/logit/p)=%s",
            prob[1], eog, prob[2], sum(is.na(logits)), sum(pos_inf),
            sum(logits == -Inf, na.rm = TRUE),
            paste(sprintf("%d/%.9g/%.9g", ids - 1L, logits[ids], prob[-(1:2)]), collapse = " "))
}

.trace_state <- function(path) {
    trace <- new.env(parent = emptyenv())
    trace$path <- path
    trace
}

.trace_eog_kind <- function(piece) {
    if (identical(piece, "<|im_end|>")) return("im_end")
    if (piece %in% c("<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"))
        return("unexpected_chat_eog")
    "other_eog"
}

.trace_record <- function(trace, step, id, logits, terminal = NULL) {
    current <- list(step = step, id = id, logits = logits)
    if (is.null(terminal)) {
        trace$previous <- current
        return(invisible(NULL))
    }
    line <- function(row, kind) {
        sprintf("step=%d sampled=%d event=%s %s", row$step, row$id, kind,
                .trace_top5(row$logits, row$id, id))
    }
    rows <- c(if (!is.null(trace$previous)) line(trace$previous, "before_eog"),
              line(current, paste(.trace_eog_kind(terminal), encodeString(terminal, quote = '"'))))
    trace$previous <- NULL
    .trace_append(trace, rows)
}

.trace_append <- function(trace, rows) {
    mask <- Sys.umask("0077")
    on.exit(Sys.umask(mask))
    cat(rows, sep = "\n", file = trace$path, append = TRUE)
}

# llama_gen_next overwrites the context's logits on each non-terminal step.
# Keep one copy and defer both softmaxes and sorts until an actual EOG.
.trace_step <- function(trace, model, ctx, st, step) {
    logits <- llama_get_logits_ith(ctx, -1L)
    chunk <- llama_gen_next(st)
    id <- .Call("r_llama_last_token", st, PACKAGE = "llamaR")
    if (!is.null(chunk)) {
        .trace_record(trace, step, id, logits)
    } else if (id >= 0L && llama_vocab_is_eog(model, id)) {
        .trace_record(trace, step, id, logits, llama_vocab_get_text(model, id))
    }
    chunk
}
