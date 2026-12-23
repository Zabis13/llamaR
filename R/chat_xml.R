# All names here have been checked against the request schema by the parser.
.xml_parse_message <- function(issue, consecutive = 1L, stop_reason = NULL) {
    reason <- switch(issue$code,
        incomplete = "Incomplete tool call",
        missing_close = "Missing closing tag",
        unknown_tool = "Unknown tool",
        unknown_parameter = "Unknown parameter",
        missing_required = "Missing required parameter",
        type_mismatch = "Parameter type mismatch",
        "Invalid XML tool call")
    where <- c(issue$tool, issue$parameter)
    where <- where[nzchar(where)]
    if (length(where)) reason <- paste(reason, paste(where, collapse = "."))
    # Standalone parsing has no generation metadata. XML syntax alone
    # cannot tell us whether the model exhausted its token budget.
    cut <- identical(stop_reason, "max_tokens") &&
        issue$code %in% c("incomplete", "missing_close")
    if (!cut && identical(issue$code, "incomplete"))
        reason <- paste0(reason, ". A function or parameter tag is missing or malformed")
    instruction <- if (consecutive >= 3L) {
        "Stop. Do not retry this call."
    } else if (cut) {
        "Retry the complete call in the correct format, splitting large writes into smaller parts."
    } else {
        "Retry the complete call in the correct format."
    }
    paste0(reason, ". ", if (cut) "Output was cut off. " else "", instruction)
}

.xml_session <- function(body, req) {
    valid <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
    if (inherits(req, "drogon_request")) {
        header <- drogonR::dr_header(req, "X-Claude-Code-Session-Id")
        if (valid(header)) return(header)
    }
    meta <- body$metadata
    if (is.list(meta) && valid(meta$session_id)) return(meta$session_id)
    if (valid(body$session_id)) return(body$session_id)
    user <- if (is.list(meta)) meta$user_id
    if (valid(user) && startsWith(user, "{")) {
        ids <- tryCatch(jsonlite::parse_json(user, simplifyVector = FALSE),
                        error = function(e) NULL)
        if (is.list(ids) && valid(ids$session_id)) return(ids$session_id)
    }
    if (valid(user)) return(paste0("user:", user))
    if (valid(body$user)) return(paste0("user:", body$user))
    "anonymous"
}

# One bounded registry per server. Only final parses change the count.
.xml_finalizer <- function() {
    counts <- integer()
    function(parsed, session, token, emitted = "", log_event = function(fmt, ...)
                 message(sprintf(fmt, ...)), stop_reason = NULL) {
        key <- paste0("session:", session)
        count <- if (key %in% names(counts)) counts[[key]] else 0L
        if (count > 0L) counts <<- counts[names(counts) != key]
        if (!is.null(parsed$schema_error)) {
            log_event("XML_CLIENT_VALIDATION class=%s consecutive=0 token=%d",
                      parsed$schema_error$code, token)
        }
        issue <- parsed$parse_error
        if (is.null(issue)) return(parsed)
        count <- count + 1L
        counts[[key]] <<- count
        if (length(counts) > 128L) counts <<- counts[-1L]
        log_event("XML_PARSE_ERROR class=%s consecutive=%d token=%d",
                  issue$code, count, token)
        parsed$content <- paste0(emitted, if (nzchar(emitted)) "\n\n" else "",
                                 .xml_parse_message(issue, count, stop_reason))
        parsed
    }
}
