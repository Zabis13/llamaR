kv_control <- new.env(parent = globalenv())
for (script in c("check_kv_cache.R", "check_kv_control.R")) {
    path <- testthat::test_path("..", "..", "inst", "examples", script)
    if (!file.exists(path)) path <- system.file("examples", script, package = "llamaR", mustWork = TRUE)
    sys.source(path, envir = kv_control)
}

test_that("length series keeps the same 60 targets at fixed relative positions", {
    keys <- seq.int(5L, 1775L, 30L)
    targets <- sprintf("%04d = %05d", keys, (keys * 3571 + 31) %% 100000)
    for (n in c(301L, 634L, 968L, 1968L)) {
        records <- kv_control$sweep_records(n)
        expect_length(records, n)
        expect_identical(anyDuplicated(substr(records, 1L, 4L)), 0L)
        expect_identical(kv_control$sweep_records(n), records)
        positions <- match(targets, rev(records))
        expect_true(all(abs(positions - (n - (keys - 1) * (n - 1) / 1799)) <= 0.5))
    }
})

test_that("native completion replays integer IDs and rejects incomplete responses", {
    ids <- c(151644L, 0L, 42L, 151645L)
    body <- kv_control$completion_body(ids)
    wire <- jsonlite::fromJSON(jsonlite::toJSON(body, auto_unbox = TRUE))
    expect_identical(wire$prompt, ids)
    expect_false(wire$cache_prompt)
    expect_equal(wire$temperature, 0)
    expect_true(wire$return_tokens)
    reply <- list(tokens_evaluated = 4L, truncated = FALSE, content = "a",
                  tokens = c(64L, 151645L), tokens_predicted = 2L)
    check <- kv_control$check_completion
    expect_identical(check(reply, ids)$tokens, reply$tokens)
    expect_error(check(reply, ids[-1]), "token count")
    expect_error(check(modifyList(reply, list(truncated = TRUE)), ids), "truncated")
    expect_error(check(modifyList(reply, list(tokens_predicted = 3L)), ids), "incomplete|Incomplete")
})

test_that("upstream logs must confirm backend and cache settings", {
    common <- c("n_ctx = 32000", "flash_attn    = enabled", "K (q8_0): 796 MiB, V (q8_0): 796 MiB")
    gpu <- c(common, "Vulkan0 KV buffer size = 1593 MiB", "offloaded 49/49 layers to GPU")
    cpu <- c(common, "CPU KV buffer size = 1593 MiB")
    check <- kv_control$check_server_log
    expect_no_error(check(gpu, FALSE))
    expect_no_error(check(cpu, TRUE))
    expect_error(check(gpu, TRUE), "CPU")
    expect_error(check(cpu, FALSE), "Vulkan0")
    expect_error(check(sub("49/49", "48/49", gpu), FALSE), "Vulkan0")
    expect_error(check(sub("enabled", "disabled", gpu), FALSE), "FA")
    expect_error(check(sub("q8_0", "f16", gpu), FALSE), "Q8_0")
    expect_error(check(sub("32000", "32768", gpu), FALSE), "n_ctx=32000")
    brief <- c("I log_info: verbosity = 3", "I slot load_model: new slot, n_ctx = 32000")
    expect_error(check(brief, FALSE, "server-Vulkan.log"),
                 "FA enabled, Q8_0 K/V, Vulkan0 KV buffer, full Vulkan0 offload\\. See server-Vulkan\\.log")
})

test_that("sample report preserves prompt bytes and rejects changes in saved IDs", {
    path <- withr::local_tempdir()
    sample <- list(prompt = "a\n", ids = c(64L, 198L), tokens = c(1L, 2L),
                   expected = "0005 = 17886", records = c("0005 = 17886", "0035 = 25016"),
                   text = "0005 = 25016", row = data.frame(Hits = "0/1"))
    run <- list(type = "f16", prompts = list(sample = sample))
    stats <- kv_control$report_samples(list(run), path, quiet = TRUE)
    expect_equal(stats$OtherKey, 1L)
    expect_equal(stats$Pairs, 0L)
    expect_output(kv_control$compare_saved(path, list(sample)), "matches saved reply bytes = TRUE")
    writeLines("64", file.path(path, "prompt-ids.txt"))
    expect_error(kv_control$compare_saved(path, list(sample)), "input IDs differ")
})
