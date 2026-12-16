#!/usr/bin/env Rscript
# Linux, Ryzen 5 5600. Run with Rscript --vanilla inst/scripts/benchmark_compare.R
# Start fresh R processes so libgomp sees its settings before loading llamaR.

MODEL_PATH <- "/mnt/Data3/DS_Data/llm_models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
N_BLOCKS <- 26L
GPU_BLOCKS <- c(0L, 4L, 10L, 16L, 26L)
THREAD_SWEEP <- c(1L, 2L, 4L, 6L, 8L, 12L)
N_GEN <- 100L
N_RUNS <- 3L
N_CTX <- 4096L
N_BATCH <- 2048L
N_UBATCH <- 512L
PROMPT <- "Count from 1 to 1000, separated by commas.\n1, 2, 3, 4,"

args <- commandArgs(trailingOnly = TRUE)

# Independent sequential read test, not STREAM Triad. Each thread reduces
# a disjoint range. The sum check keeps every load observable.
read_bandwidth <- function() {
  exe <- tempfile("ram-read-")
  on.exit(unlink(exe))
  code <- c(
    "#include <omp.h>", "#include <stdio.h>", "#include <stdlib.h>",
    "int main(void) {",
    "  const int n = 1 << 26;",
    "  double *a = malloc(n * sizeof(double));",
    "  if (!a) return 1;",
    "  #pragma omp parallel for schedule(static)",
    "  for (int i=0; i<n; ++i) a[i] = 1.0;",
    "  for (int k=0; k<8; ++k) {",
    "    double sum=0, start=omp_get_wtime();",
    "    #pragma omp parallel for simd reduction(+:sum) schedule(static)",
    "    for (int i=0; i<n; ++i) sum += a[i];",
    "    double dt=omp_get_wtime()-start;",
    "    if (sum != n || dt <= 0) return 2;",
    "    if (k) printf(\"%.6f\\n\", n*sizeof(double)/dt/1e9);",
    "  }",
    "  free(a); return 0;",
    "}")
  if (system2("gcc", c("-O3", "-march=native", "-fopenmp", "-x", "c", "-",
                       "-o", shQuote(exe)), input = code) != 0L) stop("RAM probe build failed")
  values <- system2(exe, stdout = TRUE, env = "OMP_NUM_THREADS=6")
  stopifnot(length(values) == 7L, is.null(attr(values, "status")))
  median(as.numeric(values))
}

if (!length(args)) {
  topo <- read.csv(text = system2("lscpu", "-p=CPU,CORE,SOCKET", stdout = TRUE),
                   comment.char = "#", header = FALSE)
  cores <- topo[[1L]][!duplicated(topo[2:3])]
  stopifnot(length(cores) == 6L, nrow(topo) == 12L, file.exists(MODEL_PATH))
  Sys.umask("0077")
  out <- tempfile("ministral-", tmpdir = path.expand("~"))
  stopifnot(dir.create(out, mode = "0700"))
  cat("Results:", out, "\nPhysical core representatives:", cores, "\n")
  Sys.unsetenv(c("GOMP_CPU_AFFINITY", "OMP_PLACES", "OMP_THREAD_LIMIT",
                 "LLAMA_DECODE_PROF", "GGML_VK_PERF_LOGGER"))
  Sys.setenv(OMP_WAIT_POLICY = "PASSIVE", OMP_DYNAMIC = "FALSE", OMP_PROC_BIND = "FALSE")
  ram <- read_bandwidth()
  cat(sprintf("Independent 6-thread read %.2f GB/s\n", ram))
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1L])
  for (mode in c("free", "pinned")) {
    if (mode == "pinned") {
      Sys.setenv(OMP_PLACES = paste(sprintf("{%d}", cores), collapse = ","),
                 OMP_PROC_BIND = "spread")
    }
    status <- system2(file.path(R.home("bin"), "Rscript"),
                      c("--vanilla", shQuote(script), mode, shQuote(out), as.character(ram)))
    if (status != 0L) stop("Failed in ", mode, " mode. Partial results in ", out)
  }
  cat("\n=== summary (medians, spread = max - min) ===\n")
  summary_table <- read.csv(file.path(out, "summary.csv"))
  print(summary_table, row.names = FALSE, digits = 4)
  cat("Results:", out, "\n")
  quit(save = "no")
}

stopifnot(length(args) == 3L, args[1L] %in% c("free", "pinned"))
mode <- args[1L]
out <- args[2L]
ram <- as.numeric(args[3L])
if (mode == "pinned") THREAD_SWEEP <- 6L
library(llamaR)
if (!llama_supports_gpu()) stop("This benchmark requires GPU offload.")

weights <- function() {
  g <- ggmlR::gguf_load(MODEL_PATH, meta_only = TRUE)
  on.exit(ggmlR::gguf_free(g))
  meta <- ggmlR::gguf_metadata(g)
  stopifnot(isTRUE(meta[["mistral3.block_count"]] == N_BLOCKS))
  tensors <- ggmlR::gguf_tensor_names(g)
  size <- function(name) ggmlR::gguf_tensor_info(g, name)[["size_bytes"]]
  blocks <- vapply(seq_len(N_BLOCKS) - 1L, function(i) {
    names_i <- tensors[startsWith(tensors, paste0("blk.", i, "."))]
    stopifnot(length(names_i) > 0L)
    sum(vapply(names_i, size, numeric(1)))
  }, numeric(1))
  # Tied output projection on this model. Input lookup reads just one row.
  output <- if ("output.weight" %in% tensors) "output.weight" else "token_embd.weight"
  kv <- 2 * meta[["mistral3.attention.head_count_kv"]] *
    (meta[["mistral3.attention.key_length"]] + meta[["mistral3.attention.value_length"]])
  stopifnot(isTRUE(kv == 4096))
  list(blocks = blocks, output = size(output) + size("output_norm.weight"),
       kv = kv, row = size("token_embd.weight") / meta[["mistral3.vocab_size"]])
}
w <- weights()

append_csv <- function(x, name) {
  path <- file.path(out, name)
  existing <- file.exists(path)
  write.table(x, path, sep = ",", row.names = FALSE, col.names = !existing, append = existing)
  Sys.chmod(path, "0600")
}

freq <- Sys.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
labels <- Sys.glob("/sys/class/hwmon/hwmon*/temp*_label")
sensor <- sub("_label$", "_input", labels[vapply(labels, function(x)
  identical(readLines(x, n = 1L), "Tctl"), logical(1))])
read_value <- function(path) tryCatch(as.numeric(readLines(path, n = 1L)),
                                      error = function(e) NA_real_)
state <- function() {
  c(mhz = mean(vapply(freq, read_value, numeric(1)), na.rm = TRUE) / 1000,
    temp_c = read_value(sensor[1L]) / 1000,
    load1 = as.numeric(sub(" .*", "", readLines("/proc/loadavg", n = 1L))))
}

cat(sprintf("Model: %s\n", basename(MODEL_PATH)))
cat(sprintf("n_gen=%d runs=%d n_ctx=%d batch=%d ubatch=%d flash_attn=on\n",
            N_GEN, N_RUNS, N_CTX, N_BATCH, N_UBATCH))

generate <- function(ctx, n) {
  invisible(llama_generate(ctx, PROMPT, max_new_tokens = n, temp = 0))
  llama_synchronize(ctx)
}

bench_one <- function(model, cpu, ngl, threads) {
  ctx <- llama_new_context(model, n_ctx = N_CTX, n_batch = N_BATCH,
                           n_ubatch = N_UBATCH, n_threads = threads,
                           n_threads_batch = threads, flash_attn = "on")
  on.exit(llama_free_context(ctx))
  stopifnot(llama_n_threads(ctx) == threads, llama_n_threads_batch(ctx) == threads)
  cat(sprintf("\nCPU blocks=%d GPU blocks=%d n_gpu_layers=%d threads=%d\n",
              cpu, N_BLOCKS - cpu, ngl, threads))

  cat("Affinity:", mode, " full warm-up\n")
  generate(ctx, N_GEN)
  runs <- vector("list", N_RUNS)
  config <- data.frame(affinity = mode, cpu_blocks = cpu, gpu_blocks = N_BLOCKS - cpu,
                       n_gpu_layers = ngl, threads = threads)
  bytes <- sum(w$blocks[seq_len(cpu)]) + w$row + if (ngl == 0L) w$output else 0
  for (i in seq_len(N_RUNS)) {
    Sys.sleep(1)
    before <- state()
    # llama_generate clears the KV cache before each prompt.
    llama_perf_reset(ctx)
    start <- proc.time()
    generate(ctx, N_GEN)
    dt <- proc.time() - start
    after <- state()
    p <- llama_perf(ctx)
    if (p$n_eval <= 0 || p$t_eval_ms <= 0) stop("No decode timing available")
    stopifnot(p$n_eval == N_GEN, p$n_p_eval > 0, p$t_p_eval_ms > 0)
    tps <- 1000 * p$n_eval / p$t_eval_ms
    # Logical FP16 cache traffic, one read per visible position and one write.
    # Logical byte counts ignore padding, repeated reads and cache effects.
    kv <- cpu * w$kv * (p$n_p_eval + (p$n_eval + 1) / 2 + 1)
    runs[[i]] <- data.frame(config, run = i, prompt_tokens = p$n_p_eval,
      tokens = p$n_eval, prefill_ms = p$t_p_eval_ms, decode_ms = p$t_eval_ms,
      pp_tps = 1000 * p$n_p_eval / p$t_p_eval_ms, tg_tps = tps,
      ms_token = 1000 / tps, cpu_equiv = sum(dt[1:2]) / dt[["elapsed"]],
      weight_bytes = bytes, kv_bytes_token = kv, weights_GBs = bytes * tps / 1e9,
      kv_GBs = kv * tps / 1e9, read6_GBs = ram,
      mhz_before = before[["mhz"]], mhz_after = after[["mhz"]],
      temp_before = before[["temp_c"]], temp_after = after[["temp_c"]],
      load_before = before[["load1"]], load_after = after[["load1"]])
    append_csv(runs[[i]], "runs.csv")
    cat(sprintf("  run %d: prefill %.2f t/s  decode %.2f t/s  CPU %.2f  %.1f C\n",
                i, runs[[i]]$pp_tps, tps, runs[[i]]$cpu_equiv, after[["temp_c"]]))
  }
  x <- do.call(rbind, runs)
  metrics <- c("pp_tps", "tg_tps", "ms_token", "cpu_equiv", "weights_GBs", "kv_GBs")
  med <- as.data.frame(lapply(x[metrics], median))
  append_csv(data.frame(config, med, pp_range = diff(range(x$pp_tps)),
                        tg_range = diff(range(x$tg_tps)), read6_GBs = ram,
                        weight_pct_read6 = 100 * med$weights_GBs / ram), "summary.csv")
  Sys.sleep(1)
}

bench_split <- function(gpu) {
  # The output layer counts towards n_gpu_layers in addition to the blocks.
  ngl <- if (gpu == 0L) 0L else gpu + 1L
  devices <- if (gpu == 0L) character(0) else NULL
  model <- llama_load_model(MODEL_PATH, n_gpu_layers = ngl, devices = devices)
  on.exit(llama_free_model(model))
  stopifnot(llama_model_info(model)[["n_layer"]] == N_BLOCKS)
  for (nt in THREAD_SWEEP) bench_one(model, N_BLOCKS - gpu, ngl, nt)
}

for (gpu in GPU_BLOCKS) bench_split(gpu)
