# Proposed upstream change

## Keep request data out of GBNF parser diagnostics

When a tool schema generates invalid GBNF, the parser prints the entire grammar.
Some exceptions also include the remaining input or a rule name. A server log
can therefore retain private tool names, argument schemas and literals.

Report a fixed error category, zero-based byte offset, byte length and a
diagnostic fingerprint. Use -1 when there is no source position. The fingerprint
uses the standard library hash for correlation within a process. It has no
cryptographic or cross-platform stability guarantees. Omit tool definitions
from warnings about malformed tools.

## Regression case

Parse the following grammar while capturing stderr.

```gbnf
root ::= "PrivateSchemaMarker" [\q] "PrivateSuffixMarker"
```

Parsing should fail. Check that stderr identifies an unknown escape at the
backslash, reports the length and fingerprint, and includes neither marker.
Then parse a valid grammar in the same process. Verify that an undefined rule
also fails without exposing its name.

## llamaR integration

The local patch is `grammar-log-privacy.patch`. The upstream common sources
correspond to the flattened files under `src/` in llamaR. The HTTP regression
case in `tests/testthat/test-serve-anthropic-e2e.R` checks stderr, response
bodies and a subsequent valid request.

After refreshing the schema converter, apply `json-schema-patterns.patch` then
`grammar-timing.patch`. The timing instrumentation depends on llamaR's
`src/r_grammar_timing.h` and is local to this package.
