test_that("Qwen3.5 VRAM plan quantizes only the attention layers", {
    path <- "/mnt/Data3/DS_Data/llm_models/Qwen3.5-4B-Q4_K_M.gguf"
    skip_if_not(file.exists(path), "Qwen3.5-4B fixture unavailable")
    skip_if_not(llama_supports_gpu(), "GPU required for VRAM planning")
    args <- llamaR:::llamar_model_load_args(-1L, NULL, "layer")
    context_bytes <- function(k, v) {
        cache <- llamaR:::llamar_cache_args(k, v, "on")
        plan <- llamaR:::.anthropic_vram_plan(path, args, 32000L, 256L, cache)
        sum(plan[, 2L])
    }
    # Fixture metadata: 32 layers, full attention every fourth layer,
    # 4 KV heads and 256 elements per head for both K and V.
    elements <- 32000 * (32 / 4) * 4 * 256
    # Q8_0 stores a two-byte scale and 32 signed bytes per 32 elements.
    saved <- elements * (2 - 34 / 32)
    f16 <- context_bytes("f16", "f16")
    q8 <- context_bytes("q8_0", "q8_0")
    expect_gt(f16, 2 * elements * 2) # includes recurrent state
    expect_equal(f16 - q8, 2 * saved)
    expect_equal(f16 - context_bytes("q8_0", "f16"), saved)
})
