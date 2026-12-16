#!/usr/bin/env Rscript
# Rscript --vanilla inst/scripts/profile_hybrid.R
# Run one instance at a time. llama-context.cpp appends to a shared log.
Sys.setenv(LLAMA_DECODE_PROF = "1")
Sys.unsetenv("GGML_VK_PERF_LOGGER")
library(llamaR)

model_path <- "/mnt/Data3/DS_Data/llm_models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
prompt <- "Count from 1 to 1000, separated by commas.\n1, 2, 3, 4,"
log_path <- "/tmp/llama_decode_prof.log"
elapsed <- function() proc.time()[["elapsed"]]

lines_safe <- function(path) {
  tryCatch(suppressWarnings(readLines(path, warn = FALSE)),
           error = function(e) character())
}

# Linux counters include the driver and R. A thread can migrate across cores.
threads <- function() {
  ids <- list.files("/proc/self/task", pattern = "^[0-9]+$")
  vapply(ids, function(id) {
    s <- lines_safe(file.path("/proc/self/task", id, "schedstat"))
    as.numeric(sub(" .*", "", s[1L])) / 1e6
  }, numeric(1))
}

engines <- function() {
  out <- numeric()
  for (fd in list.files("/proc/self/fdinfo", full.names = TRUE)) {
    x <- lines_safe(fd)
    client <- grep("^drm-client-id:", x, value = TRUE)
    if (!length(client)) next
    for (s in grep("^drm-engine-.*:[[:space:]]+[0-9]+ ns$", x, value = TRUE)) {
      key <- paste(client[1L], sub(":.*", "", s))
      out[key] <- as.numeric(sub(" ns$", "", sub(".*:", "", s))) / 1e6
    }
  }
  out
}

report_activity <- function(before, after, wall) {
  delta <- after - before[names(after)]
  active <- sort(delta[is.finite(delta) & delta >= 1], decreasing = TRUE)
  if (!length(active)) return(invisible(NULL))
  print(head(data.frame(source = names(active), ms = round(active, 1),
                        pct_wall = round(100 * active / wall, 1)), 12), row.names = FALSE)
}

# Native counters are cumulative. Difference two checkpoints inside the same
# generation to exclude warm-up and prefill. PU compute is nested in DEC process.
native_profile <- function(offset) {
  if (!file.exists(log_path)) return(message("Native profile unavailable"))
  con <- file(log_path, "rb")
  on.exit(close(con))
  seek(con, offset)
  x <- readLines(con, warn = FALSE)
  for (tag in c("DEC_PROF", "PU_PROF")) {
    rows <- sub(" \\(avg.*", "", x[startsWith(x, paste0("[", tag, "]"))])
    if (length(rows) < 2L) {
      message(tag, " insufficient checkpoints")
      next
    }
    fields <- function(s) {
      pairs <- regmatches(s, gregexpr("[a-z_]+=[0-9.]+", s))[[1L]]
      setNames(as.numeric(sub(".*=", "", pairs)), sub("=.*", "", pairs))
    }
    counts <- vapply(rows, function(s) fields(s)[["calls"]], numeric(1))
    if (any(diff(counts) != 25)) {
      message(tag, " inconsistent checkpoints, check concurrent writers")
      next
    }
    d <- fields(tail(rows, 1)) - fields(rows[1L])
    cat(sprintf("\n%s  %d decode calls", tag, d["calls"]))
    if (tag == "PU_PROF") cat(sprintf("  reused=%d built=%d", d["reused"], d["built"]))
    cat("  ms/call\n")
    keys <- setdiff(names(d), c("calls", "built", "reused"))
    print(round(d[keys] / d["calls"], 4))
  }
}

main <- function() {
  stopifnot(file.exists(model_path), llama_supports_gpu())
  cat(basename(model_path), " llamaR", as.character(packageVersion("llamaR")), "\n")
  start <- elapsed()
  # 16 GPU blocks plus the output layer.
  model <- llama_load_model(model_path, n_gpu_layers = 17L)
  on.exit(llama_free_model(model))
  cat(sprintf("load %.3f s\n", elapsed() - start))
  stopifnot(llama_model_info(model)[["n_layer"]] == 26L)
  start <- elapsed()
  ctx <- llama_new_context(model, n_ctx = 4096L, n_batch = 2048L, n_ubatch = 512L,
                           n_threads = 8L, n_threads_batch = 8L, flash_attn = "on")
  on.exit(llama_free_context(ctx), add = TRUE, after = FALSE)
  cat(sprintf("context %.3f s  CPU/GPU blocks requested=10/16  threads=%d batch_threads=%d\n",
              elapsed() - start, llama_n_threads(ctx), llama_n_threads_batch(ctx)))
  stopifnot(llama_n_threads(ctx) == 8L, llama_n_threads_batch(ctx) == 8L)
  start <- elapsed()
  llama_generate(ctx, prompt, max_new_tokens = 5L, temp = 0)
  llama_synchronize(ctx)
  cat(sprintf("warm-up %.3f s\n", elapsed() - start))

  for (detail in c(FALSE, TRUE)) {
    llama_perf_reset(ctx)
    offset <- if (file.exists(log_path)) file.size(log_path) else 0
    cpu <- threads()
    gpu <- engines()
    start <- proc.time()
    result <- llama_generate(ctx, prompt, max_new_tokens = 100L, temp = 0,
                             with_timings = detail)
    llama_synchronize(ctx)
    dt <- proc.time() - start
    gpu_end <- engines()
    cpu_end <- threads()
    wall <- dt[["elapsed"]] * 1000
    p <- llama_perf(ctx)
    stopifnot(p$n_eval > 0, p$t_eval_ms > 0, wall > 0)
    cat(sprintf("\n=== %s ===\n", if (detail) "synchronized profile" else "baseline"))
    cat(sprintf("wall %.1f ms  average CPU equivalents %.2f\n",
                wall, sum(dt[1:2]) * 1000 / wall))
    cat(sprintf("prefill %d tokens %.2f ms  decode %d tokens %.2f ms  %.2f t/s\n",
                p$n_p_eval, p$t_p_eval_ms, p$n_eval, p$t_eval_ms, 1000 * p$n_eval / p$t_eval_ms))
    if (!detail) {
      cat("Linux CPU threads (TID) and DRM engines over the whole generation\n")
      report_activity(cpu, cpu_end, wall)
      report_activity(gpu, gpu_end, wall)
      next
    }
    t <- attr(result, "timings")
    if (is.null(t)) stop("Missing llama_generate timings")
    cat(sprintf("graph splits prefill=%d decode=%d  generation %.2f ms\n",
                t["n_splits_prefill"], t["n_splits_decode"], t["t_total_ms"]))
    stages <- t[grep("^t_.*_ms$", names(t))]
    stages <- stages[names(stages) != "t_total_ms"]
    divisor <- c(t_gpu_sync_ms = t[["n_iterations"]], t_sample_ms = t[["n_iterations"]],
                 t_decode_dispatch_ms = p$n_eval, t_post_decode_sync_ms = p$n_eval)
    cat("Dispatch includes synchronous work and internal waits. Sync measures remaining wait.\n")
    print(data.frame(stage = names(stages), total_ms = round(stages, 3),
                     pct = round(100 * stages / t[["t_total_ms"]], 2),
                     ms_per_step = round(stages / divisor[names(stages)], 4)),
          row.names = FALSE, na.print = "-")
    native_profile(offset)
  }
}

main()
