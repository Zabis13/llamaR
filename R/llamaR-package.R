#' @keywords internal
"_PACKAGE"

#' @useDynLib llamaR, .registration = TRUE
#' @import ggmlR
NULL

.Call <- function(...) {
    on.exit(base::.Call(r_llama_log_drain))
    base::.Call(...)
}

.onLoad <- function(libname, pkgname) {
    base::.Call(r_llama_log_connect)
    on.exit(base::.Call(r_llama_log_disconnect))
    # Set default verbosity to errors only (quiet mode)
    # Users can change with llama_set_verbosity()
    .Call("r_llama_set_verbosity", 1L)
    on.exit(NULL)
}

.onUnload <- function(libpath) {
    base::.Call(r_llama_log_disconnect)
    library.dynam.unload("llamaR", libpath)
}
