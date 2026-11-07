# split_mode = "tensor" (LLAMA_SPLIT_MODE_TENSOR): the model's weights live in a
# ggml meta backend spread over `devices`, every layer runs on all of them.
#
# The C++ side was ported earlier but the R wrapper rejected "tensor", so the
# path never ran. A meta device over ONE GPU still goes through the whole meta
# machinery (split-state per op, meta buffers, meta graph compute), so it is
# testable on a single-GPU box; listing the same GPU twice makes the split real
# (two shares, a reduction per layer) without a second card.

MODEL_PATH <- "/mnt/Data3/DS_Data/llm_models/meta-llama-3.2-1B-Instruct-ft-sarcasm.Q4_K_M.gguf"

skip_if_no_model <- function() {
    if (!file.exists(MODEL_PATH)) skip("test model not available")
}

PROMPT <- "The capital of France is"

run_split <- function(devices, split_mode, flash_attn = "auto") {
    model <- llama_load_model(MODEL_PATH, n_gpu_layers = -1L,
                              devices = devices, split_mode = split_mode)
    on.exit(llama_free_model(model), add = TRUE)
    ctx <- llama_new_context(model, n_ctx = 256L, n_threads = 2L,
                             flash_attn = flash_attn)
    on.exit(llama_free_context(ctx), add = TRUE, after = FALSE)
    first  <- llama_generate(ctx, PROMPT, max_new_tokens = 1L, temp = 0)
    list(logits = llama_get_logits(ctx), first = first)
}

expect_same_logits <- function(got, ref) {
    expect_length(got$logits, length(ref$logits))
    expect_true(all(is.finite(got$logits)))
    expect_gt(cor(ref$logits, got$logits), 0.999)
    expect_lt(max(abs(ref$logits - got$logits)) / max(abs(ref$logits)), 0.05)
    expect_equal(which.max(got$logits), which.max(ref$logits))
    expect_identical(got$first, ref$first)
}

test_that("split_mode 'tensor' is accepted and mapped to LLAMA_SPLIT_MODE_TENSOR", {
    args <- llamaR:::llamar_model_load_args(0L, NULL, "tensor")
    expect_identical(args$split_mode, 3L)
    expect_error(llamaR:::llamar_model_load_args(0L, NULL, "sideways"),
                 "'none', 'layer', 'row', or 'tensor'")
})

test_that("tensor split over one GPU matches the plain GPU run", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")
    ref <- run_split("Vulkan0", "none")
    got <- run_split("Vulkan0", "tensor")
    expect_same_logits(got, ref)
})

test_that("tensor split over the same GPU listed twice matches the plain GPU run", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")
    ref <- run_split("Vulkan0", "none")
    got <- run_split(c("Vulkan0", "Vulkan0"), "tensor")
    expect_same_logits(got, ref)
})

test_that("tensor split refuses a context without flash attention", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")
    expect_error(run_split("Vulkan0", "tensor", flash_attn = "off"))
})

test_that("tensor split over two real GPUs matches a single GPU", {
    skip_if_no_model()
    skip_if(!llama_supports_gpu(), "GPU not available")
    devs <- llama_backend_devices()
    vk <- grep("^Vulkan[0-9]+$", devs$name, value = TRUE)
    skip_if(length(vk) < 2L, "need >= 2 Vulkan devices")
    ref <- run_split(vk[1], "none")
    got <- run_split(vk[1:2], "tensor")
    expect_same_logits(got, ref)
})
