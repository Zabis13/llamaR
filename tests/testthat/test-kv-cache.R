test_that("context release waits only on request and accepts a 32 MiB gap", {
    expect_identical(formals(llama_free_context)$wait_vram, FALSE)
    mib <- 1024^2
    now <- 0
    slept <- numeric()
    result <- llamaR:::.llamar_wait_vram(
        baseline = 1000 * mib, before = 100 * mib,
        read_free = function() if (now == 0) 967 * mib else 968 * mib,
        clock = function() now,
        sleep = function(delay) {
            slept <<- c(slept, delay)
            now <<- now + delay
        })
    expect_identical(result$status, "recovered")
    expect_equal(slept, 0.05)
    expect_equal(result$elapsed, 0.05)
    expect_equal(result$free, result$target)
})

test_that("VRAM wait warns on timeout and reports the observed memory change", {
    mib <- 1024^2
    now <- 0
    expect_warning(result <- llamaR:::.llamar_wait_vram(
        baseline = 1000 * mib, before = 100 * mib, read_free = function() 400 * mib,
        clock = function() now, sleep = function(delay) now <<- now + delay),
        "timed out.*300.0 MiB.*568.0 MiB")
    expect_identical(result$status, "timeout")
    expect_equal(now, 5)
    expect_equal(result$free - result$before, 300 * mib)
})

test_that("VRAM wait skips unavailable counters without sleeping", {
    expect_warning(result <- llamaR:::.llamar_wait_vram(
        baseline = NA_real_, before = 0, read_free = function() NA_real_,
        sleep = function(delay) stop("unexpected sleep")), "DRM counter")
    expect_identical(result$status, "unavailable")
})

test_that("KV types are independent and default to f16 with automatic FA", {
    for (fn in list(llama_new_context, llama_serve_anthropic)) {
        expect_identical(formals(fn)$type_k, "f16")
        expect_identical(formals(fn)$type_v, "f16")
        expect_identical(formals(fn)$flash_attn, "auto")
    }
    cache <- llamaR:::llamar_cache_args
    expect_identical(cache(), list(type_k = "f16", type_v = "f16", flash_attn = -1L))
    expect_identical(cache("Q4_0", "Q8_0", "ON"),
                     list(type_k = "q4_0", type_v = "q8_0", flash_attn = 1L))
    expect_identical(cache("Q8_0", "F16", "off")$flash_attn, 0L)
    expect_identical(cache("f16", "q4_0", "auto")$flash_attn, -1L)
})

test_that("invalid cache options fail before model or backend access", {
    for (bad in list("q8", "q4_k_m", NA_character_, NULL, 1L, c("f16", "q8_0"))) {
        expect_error(llama_new_context(NULL, type_k = bad), "type_k")
        expect_error(llama_serve_anthropic("missing", type_v = bad), "type_v")
    }
    expect_error(llama_new_context(NULL, flash_attn = "yes"), "flash_attn")
    expect_error(llama_serve_anthropic("missing", flash_attn = FALSE), "flash_attn")
    expect_error(llama_serve_anthropic("missing", split_mode = "tensor", type_k = "q8_0"),
                 "tensor")
    for (v in c("Q8_0", "q4_0")) {
        expect_error(llama_new_context(NULL, type_v = v, flash_attn = "off"),
                     "type_v requires Flash Attention")
        expect_error(llama_serve_anthropic("missing", type_v = v, flash_attn = "OFF"),
                     "type_v requires Flash Attention")
    }
})
