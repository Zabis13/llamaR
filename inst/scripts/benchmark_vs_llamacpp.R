#!/usr/bin/env Rscript
# Rscript inst/scripts/benchmark_vs_llamacpp.R [model.gguf]
# Compare single-token decode throughput on one Vulkan GPU.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1L) stop("Expected one optional GGUF path.")
MODEL <- if (length(args)) args[[1L]] else
  "/mnt/Data3/DS_Data/llm_models/Qwen3-14B-Q8_0.gguf"
MODEL <- normalizePath(MODEL, mustWork = TRUE)
BENCH <- "/mnt/Data2/DS_projects/llama.cpp-master_1226/build/bin/llama-bench"
N_GEN <- 30L
N_RUNS <- 2L
N_THREADS <- 6L
N_BATCH <- 2048L
N_UBATCH <- 512L
N_GPU_LAYERS <- 99L

Sys.unsetenv(c("GGML_VK_PERF_LOGGER", "GGML_SCHED_PROF", "GGML_VKG_PROF",
               "LLAMA_DECODE_PROF"))
if (file.access(BENCH, 1L) != 0L) stop("Cannot execute ", BENCH)

bench_cpp <- function() {
  output <- system2(BENCH, c("-m", shQuote(MODEL), "-ngl", N_GPU_LAYERS,
                             "-p", 0L, "-n", N_GEN, "-r", N_RUNS, "-fa", 1L,
                             "-t", N_THREADS, "-b", N_BATCH, "-ub", N_UBATCH,
                             "-o", "json"),
                    stdout = TRUE)
  if (!is.null(attr(output, "status"))) stop("llama-bench failed.")
  results <- jsonlite::fromJSON(paste(output, collapse = "\n"), simplifyVector = FALSE)
  if (length(results) != 1L || results[[1L]]$n_gen != N_GEN ||
      results[[1L]]$n_prompt != 0L) stop("Unexpected llama-bench result.")
  if (!isTRUE(grepl("Vulkan", results[[1L]]$backends, ignore.case = TRUE)) ||
      !isTRUE(nzchar(results[[1L]]$gpu_info))) stop("No Vulkan GPU reported by llama-bench.")
  unlist(results[[1L]]$samples_ts, use.names = FALSE)
}

bench_r <- function() {
  devices <- llama_backend_devices()
  if (!llama_supports_gpu() ||
      !any(startsWith(devices$name, "Vulkan") & devices$type %in% c("gpu", "igpu"))) {
    stop("No Vulkan GPU available to llamaR.")
  }
  model <- llama_load_model(MODEL, n_gpu_layers = N_GPU_LAYERS)
  # llama-bench uses n_prompt + n_gen for the context size.
  ctx <- llama_new_context(model, n_ctx = N_GEN, n_threads = N_THREADS,
                           n_batch = N_BATCH, n_ubatch = N_UBATCH, flash_attn = "on")
  if (!isTRUE(llama_context_flash_attn(ctx)$enabled)) stop("Flash attention unavailable.")

  # Like llama-bench tg, decode one token and synchronize at each step.
  # This binding calls llama_decode() and llama_synchronize() without sampling.
  decode <- getNativeSymbolInfo("r_llama_prefill_batch", PACKAGE = "llamaR")
  vocab <- llama_model_info(model)$n_vocab
  bos <- if (llama_vocab_get_add_bos(model)) llama_vocab_info(model)[["bos"]] else NULL
  run <- function(n) {
    llama_memory_clear(ctx)
    tokens <- sample.int(vocab, n, replace = TRUE) - 1L
    if (!is.null(bos)) tokens[1L] <- bos
    llama_synchronize(ctx)
    start <- llama_time_us()
    for (token in tokens) .Call(decode, ctx, token)
    n * 1e6 / (llama_time_us() - start)
  }
  set.seed(42)
  invisible(run(1L))
  replicate(N_RUNS, run(N_GEN))
}

report <- function(engine, rates) {
  if (length(rates) != N_RUNS || !all(is.finite(rates) & rates > 0)) {
    stop("Invalid decode rates from ", engine)
  }
  cat(sprintf("  Run %d: %.2f tokens/s\n", seq_along(rates), rates), sep = "")
  data.frame(engine, mean_tps = mean(rates), sd_tps = sd(rates))
}

cat(sprintf("%s | Vulkan | ngl %d | flash attention | %d threads | tg%d x %d\n",
            basename(MODEL), N_GPU_LAYERS, N_THREADS, N_GEN, N_RUNS))
cat("\n1/2 llama.cpp (llama-bench)\n")
cpp <- report("llama.cpp", bench_cpp())

# The first process has exited and released its GPU memory.
cat("\n2/2 llamaR\n")
suppressPackageStartupMessages(library(llamaR))
r <- report("llamaR", bench_r())

cat("\nDecode throughput (tokens/s)\n")
print(rbind(cpp, r), row.names = FALSE, digits = 4)
cat(sprintf("llamaR relative to llama.cpp: %+.2f%%\n",
            100 * (r$mean_tps / cpp$mean_tps - 1)))
