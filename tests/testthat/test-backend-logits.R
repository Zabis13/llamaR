# Vulkan and CPU must agree on what the model computes, not just on how fast.
#
# llama reads its logits back with ggml_backend_tensor_get_async. After the
# ggml 0.27 sync in ggmlR that path silently dropped or never submitted the
# readback (fixed by taking the whole 0.27 Vulkan transport block); a speed
# benchmark passes either way, so these compare the numbers themselves.

# A real model (not tiny-mistral-test, whose random weights give flat logits
# that make an argmax comparison meaningless).
MODEL_PATH <- "/mnt/Data3/DS_Data/llm_models/meta-llama-3.2-1B-Instruct-ft-sarcasm.Q4_K_M.gguf"

skip_if_no_model <- function() {
    if (!file.exists(MODEL_PATH)) skip("test model not available")
}

PROMPT <- "The capital of France is"
N_STEPS <- 8L

run_backend <- function(n_gpu_layers) {
    model <- llama_load_model(MODEL_PATH, n_gpu_layers = n_gpu_layers)
    ctx   <- llama_new_context(model, n_ctx = 256L, n_threads = 2L)
    on.exit({ llama_free_context(ctx); llama_free_model(model) }, add = TRUE)

    # one step: the logits after the prompt
    first  <- llama_generate(ctx, PROMPT, max_new_tokens = 1L, temp = 0)
    logits <- llama_get_logits(ctx)

    llama_memory_clear(ctx)
    text <- llama_generate(ctx, PROMPT, max_new_tokens = N_STEPS, temp = 0)
    list(logits = logits, first = first, text = text,
         tokens = llama_tokenize(ctx, text, add_special = FALSE))
}

test_that("Vulkan logits after the prompt match the CPU", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")

    cpu <- run_backend(0L)
    gpu <- run_backend(-1L)

    expect_length(gpu$logits, length(cpu$logits))
    expect_true(all(is.finite(gpu$logits)))
    # a dropped readback leaves stale or zero logits: correlation exposes it
    expect_gt(cor(cpu$logits, gpu$logits), 0.999)
    expect_lt(max(abs(cpu$logits - gpu$logits)) / max(abs(cpu$logits)), 0.05)
    expect_equal(which.max(gpu$logits), which.max(cpu$logits))
    expect_identical(gpu$first, cpu$first)
})

test_that("Vulkan greedy decoding matches the CPU for the first steps", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")

    cpu <- run_backend(0L)
    gpu <- run_backend(-1L)

    # f16 accumulation on the GPU may flip a genuine near-tie late in the run;
    # every step a wrong readback breaks would differ from the first token on.
    n <- min(length(cpu$tokens), length(gpu$tokens), N_STEPS)
    expect_gt(n, 0L)
    expect_identical(gpu$tokens[seq_len(n)], cpu$tokens[seq_len(n)],
                     info = sprintf("CPU: %s\nGPU: %s", cpu$text, gpu$text))
})
