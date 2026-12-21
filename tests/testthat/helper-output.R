# Capture expected C/C++ diagnostics locally. R errors still propagate.
capture_native_output <- function(expr) {
    stderr <- utils::capture.output({
        stdout <- utils::capture.output(value <- force(expr))
    }, type = "message")
    invisible(value)
}
