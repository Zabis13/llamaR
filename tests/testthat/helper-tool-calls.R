# Synthetic history only. No tool is invoked by these fixtures.
tool_history_inputs <- function() {
    list(
        Write = list(file_path = "/tmp/mark_write.md", content = "mark_body\nline2"),
        Read = list(file_path = "/tmp/mark_read.md", offset = 17L),
        Edit = list(file_path = "/tmp/mark_edit.R", old_string = "  mark_old",
                    new_string = "  mark_new", replace_all = FALSE),
        Bash = list(command = "echo mark_bash", timeout = 2718L),
        Glob = list(pattern = "mark_glob/**/*.ts"),
        Grep = list(pattern = "mark_grep", path = "/tmp/mark_src"),
        Artifact = list(action = "create", file_path = "mark_artifact.md",
                        files = list("mark_single.md")),
        AskUserQuestion = list(questions = list(list(
            question = "mark_question", options = list(list(label = "mark_option")),
            multiSelect = FALSE))),
        ToolSearch = list(query = "mark_lookup"),
        Agent = list(description = "mark_description", prompt = "mark_agent",
                     subagent_type = "mark_type"),
        mcp__web_search__web_search = list(query = "mark_search", max_results = 3L),
        mcp__web_search__web_fetch = list(url = "https://example.invalid/mark_fetch",
                                         max_chars = 1234L))
}

tool_history_body <- function(inputs) {
    messages <- list(list(role = "user", content = "Inspect these files."))
    for (name in names(inputs)) {
        id <- paste0("call_", name)
        messages <- c(messages, list(
            list(role = "assistant", content = list(list(
                type = "tool_use", id = id, name = name, input = inputs[[name]]))),
            list(role = "user", content = list(list(
                type = "tool_result", tool_use_id = id,
                is_error = name == "Artifact", content = paste0("result_", name))))))
    }
    list(messages = messages)
}

tool_history <- function(inputs) {
    llamaR:::.anthropic_to_messages(tool_history_body(inputs))
}

# Minimal templates for the real Jinja compiler and format detector. Keep
# tool names and argument values out of the template and tool descriptions.
history_template <- function(format) {
    if (format == 1L) return("chatml")
    call <- switch(as.character(format),
        "22" = r"({{ '<tool_call>\n<function=' + f.name + '>\n' }}
{%- if f.arguments is mapping -%}
  {%- for key in f.arguments -%}
    {{ '<parameter=' + key + '>\n' }}
    {%- set v = f.arguments[key] -%}
    {{ v|tojson if v is mapping or (v is sequence and v is not string) else v|string }}
    {{- '\n</parameter>\n' }}
  {%- endfor -%}
{%- endif -%}
{{ '</function>\n</tool_call>' }})",
        "11" = r"(<tool_call>{{ f|tojson }}</tool_call>)",
        "28" = r"([TOOL_CALLS]{{ f.name }}[ARGS]{{ f.arguments|tojson }})")
    paste0(if (format == 28L) "[SYSTEM_PROMPT]",
        r"({% for t in tools %}{{ t.function.name }}{% endfor %}
{% for m in messages %}
{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}{{ c.text }}{% endfor %}{% endif %}
{% if m.tool_calls %}{% for tc in m.tool_calls %}{% set f = tc.function %})",
        call, r"({% endfor %}{% endif %}
{% endfor %}
{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% if enable_thinking %}{{ '<think>\n' }}{% else %}{{ '<think>\n\n</think>\n\n' }}{% endif %}{% endif %})")
}

build_history_template <- function(format, messages, tools, thinking = FALSE) {
    encode <- function(x) as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null"))
    llamaR:::.Call("r_llama_chat_build_template", history_template(format),
                   encode(messages), encode(tools), thinking, PACKAGE = "llamaR")
}
