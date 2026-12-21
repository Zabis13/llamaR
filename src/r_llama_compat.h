// R compatibility header for llamaR
// Redirects C stdio functions to R-safe equivalents
// This header is force-included via -include in Makevars

#ifndef R_LLAMA_COMPAT_H
#define R_LLAMA_COMPAT_H

#include <stdint.h>
#include <R.h>
#include "r_llama_log.h"

// Pull in the C++ standard headers that call std::fflush / std::fprintf
// internally (libc++'s <fstream> flushes via std::fflush in basic_filebuf::sync)
// BEFORE our function-like macros below are defined. Once included here, their
// include guards make the .cpp's own #include a no-op, so the macros never
// rewrite the std:: qualified calls inside them (which would produce
// "std::((stream == ...) ? 0 : fflush(...))" -> a syntax error on macOS/libc++).
#ifdef __cplusplus
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <ostream>
#include <iostream>
#endif

// Override stderr/stdout to prevent direct usage
// R CMD check flags these as non-portable
#ifdef stderr
#undef stderr
#endif
#ifdef stdout
#undef stdout
#endif

// Sentinel file pointers for our fprintf/fputs wrappers below.
// Using a non-zero dummy address avoids -Wnonnull warnings from gcc
// when fprintf(stderr, ...) is expanded.
static FILE *const r_llama_dummy_stream_ = (FILE*)(void*)(intptr_t)1;
#define stderr r_llama_dummy_stream_
#define stdout r_llama_dummy_stream_

// Only the log adapter may print to the R console. Preserve
// ordinary file output, including the optional common_log file.
#define fprintf(stream, ...) \
    ((stream == r_llama_dummy_stream_) ? llamar_log_write(1, __VA_ARGS__) : fprintf(stream, __VA_ARGS__))

#define fputs(str, stream) \
    ((stream == r_llama_dummy_stream_) ? llamar_log_write(1, "%s", str) : fputs(str, stream))

#undef printf
#define printf(...) llamar_log_write(0, __VA_ARGS__)

// Never pass the console sentinel to libc.
#define fflush(stream) \
    ((stream == r_llama_dummy_stream_) ? 0 : fflush(stream))

// Override exit/_Exit to prevent process termination (CRAN requirement)
static inline void r_llama_exit(int status) {
    Rf_error("llama: exit called with status %d", status);
    while(1) {} // Rf_error never returns, but silence compiler warnings
}

#undef exit
#define exit(status) r_llama_exit(status)

#undef _Exit
#define _Exit(status) r_llama_exit(status)

#endif // R_LLAMA_COMPAT_H
