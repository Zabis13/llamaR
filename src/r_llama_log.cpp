// ggmlR 0.9.0 and early 0.9.4 builds have no shared queue. Their stdio
// wrappers call R directly, so never use them from llamaR worker threads.
#include "r_llama_log.h"
#include <atomic>
#include <cstdio>
#include <mutex>

#define R_NO_REMAP
#include <Rinternals.h>
#include <R_ext/Print.h>
#include <R_ext/Rdynload.h>

#if __has_include(<r_ggml_log.h>)
#include <r_ggml_log.h>
#endif

namespace {
constexpr size_t capacity = 128;
struct Entry {
    bool diagnostic;
    char text[4096];
};
Entry queue[capacity];
size_t head = 0, count = 0;
std::mutex gate;
std::atomic<unsigned> dropped{0};
std::atomic<bool> active{false};
thread_local bool main_thread = false;

void local_flush() {
    if (!main_thread) return;
    for (size_t i = 0; i < capacity; ++i) {
        Entry entry;
        {
            std::lock_guard<std::mutex> lock(gate);
            if (!count) break;
            entry = queue[head];
            head = (head + 1) % capacity;
            --count;
        }
        // R console callbacks may re-enter the package. Release the lock first.
        if (entry.diagnostic) REprintf("%s", entry.text);
        else Rprintf("%s", entry.text);
    }
    const auto lost = dropped.exchange(0);
    if (lost) REprintf("llamaR: dropped %u background log messages\n", lost);
}

void local_write(int diagnostic, const char * fmt, va_list args) {
    if (!active.load()) return;
    if (main_thread) {
        local_flush();
        if (diagnostic) REvprintf(fmt, args);
        else Rvprintf(fmt, args);
        return;
    }
    Entry entry{};
    entry.diagnostic = diagnostic != 0;
    if (std::vsnprintf(entry.text, sizeof(entry.text), fmt, args) < 0) return;
    std::unique_lock<std::mutex> lock(gate, std::try_to_lock);
    if (!lock || count == capacity) {
        ++dropped;
        return;
    }
    if (active.load()) queue[(head + count++) % capacity] = entry;
}

#if defined(GGMLR_LOG_ABI) && GGMLR_LOG_ABI == 1
const ggmlR_log_api fallback = {GGMLR_LOG_ABI, sizeof(ggmlR_log_api), local_write, local_flush};
std::atomic<const ggmlR_log_api *> sink{&fallback};

// A binary built with the header can still be loaded alongside older ggmlR.
// R_GetCCallable raises an R error on a missing registration.
SEXP lookup(void * data) {
    *static_cast<ggmlR_get_log_api_fn *>(data) = reinterpret_cast<ggmlR_get_log_api_fn>(
        R_GetCCallable("ggmlR", "ggmlR_get_log_api_v1"));
    return R_NilValue;
}

SEXP unavailable(SEXP, void *) { return R_NilValue; }
#endif
} // namespace

bool llamar_log_connect() {
    main_thread = true;
    active.store(true);
#if defined(GGMLR_LOG_ABI) && GGMLR_LOG_ABI == 1
    ggmlR_get_log_api_fn getter = nullptr;
    R_tryCatchError(lookup, &getter, unavailable, nullptr);
    const auto * api = getter ? getter() : nullptr;
    if (!api || api->version != GGMLR_LOG_ABI || api->size < sizeof(*api) ||
        !api->print || !api->flush) api = &fallback;
    sink.store(api);
    r_ggml_bind_log(api);
    return api != &fallback;
#else
    return false;
#endif
}

void llamar_log_disconnect() {
    active.store(false);
    llamar_log_flush();
#if defined(GGMLR_LOG_ABI) && GGMLR_LOG_ABI == 1
    r_ggml_bind_log(nullptr);
    sink.store(&fallback);
#endif
    main_thread = false;
}

void llamar_log_flush() {
#if defined(GGMLR_LOG_ABI) && GGMLR_LOG_ABI == 1
    sink.load()->flush();
#else
    local_flush();
#endif
}

int llamar_log_vwrite(int diagnostic, const char * fmt, va_list args) {
#if defined(GGMLR_LOG_ABI) && GGMLR_LOG_ABI == 1
    sink.load()->print(diagnostic, fmt, args);
#else
    local_write(diagnostic, fmt, args);
#endif
    return 0;
}

int llamar_log_write(int diagnostic, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    llamar_log_vwrite(diagnostic, fmt, args);
    va_end(args);
    return 0;
}
