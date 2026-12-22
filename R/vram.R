# A driver without memory-budget support can report the whole heap as free.
# Cross-check Linux DRM counters only when a single device can be identified.
.llamar_drm_free <- function() {
    paths <- Sys.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total")
    if (length(paths) != 1L) return(Inf)
    counter <- function(path) as.numeric(readLines(path, n = 1L, warn = FALSE))
    total <- counter(paths)
    used <- counter(sub("_total$", "_used", paths))
    if (length(total) != 1L || length(used) != 1L || !is.finite(total) ||
        !is.finite(used) || total <= 0 || used < 0)
        stop("VRAM check: invalid DRM counters.", call. = FALSE)
    max(0, total - used)
}

# A missing counter must never prevent context allocation or release.
.llamar_vram_snapshot <- function() {
    value <- tryCatch(suppressWarnings(.llamar_drm_free()), error = function(e) NA_real_)
    if (is.finite(value)) value else NA_real_
}

# On RADV, freeMemory can complete before the device-wide free counter
# recovers. We observed this between consecutive contexts on one loaded model.
.llamar_wait_vram <- function(baseline, before, read_free = .llamar_vram_snapshot,
                              clock = function() proc.time()[["elapsed"]], sleep = Sys.sleep) {
    start <- clock()
    target <- baseline - 32 * 1024^2
    repeat {
        current <- read_free()
        elapsed <- clock() - start
        if (!is.finite(baseline) || !is.finite(before) || !is.finite(current)) {
            status <- "unavailable"
            warning("VRAM wait skipped: no reliable single-device DRM counter.", call. = FALSE)
            break
        }
        if (current >= target) {
            status <- "recovered"
            break
        }
        if (elapsed >= 5) {
            status <- "timeout"
            warning(sprintf(paste0("VRAM wait timed out after %.2f s. Free memory changed by ",
                                   "%+.1f MiB, still %.1f MiB below target."),
                            elapsed, (current - before) / 1024^2, (target - current) / 1024^2),
                    call. = FALSE)
            break
        }
        sleep(min(0.05, 5 - elapsed))
    }
    invisible(list(status = status, elapsed = elapsed, before = before,
                   free = current, target = target))
}
