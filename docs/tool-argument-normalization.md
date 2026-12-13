# Tool argument normalization

A function tool can opt in with `"x-tensorfold-normalize-arguments": true` on the function definition, beside `name` and `parameters`. Flat function definitions also accept it. Omit the option or set it to `false` to retain existing reply bytes. The option is outside the JSON Schema so grammar generation sees the original schema.

For example, `"parameters":{"properties":{"limit":{"type":"integer"},"recursive":{"type":"boolean"}}}` converts emitted arguments `{"limit":"10","recursive":"true"}` to `{"limit":10,"recursive":true}`. Quoted arrays and objects are parsed as complete strict JSON; declared `properties` and object-form `items` are then visited recursively. Unknown properties and values already of the declared type retain their values and order. Custom raw tool inputs and ordinary replies are unchanged.

Conversion requires a direct single type: integer, number, boolean, null, array or object. String types, type unions, references, combinators, conditionals, enums and constants are left alone. This pass does not validate the whole schema or repair invalid arguments. Invalid JSON, duplicate object keys, surrounding whitespace, non-finite numbers, signed 64-bit integer overflow and decimal precision loss leave the original quoted value intact. Decimal numbers must have the same mathematical decimal value after the server's float rendering. For example `"0.1"` is accepted, while `"9007199254740993.0"` is retained as a string. Integer `"-0"` is retained.

Each pass allows depth 16, 4096 visited nodes and 64 KiB of total candidate text. Oversized containers and parse candidates are refused before allocation; a budget refusal keeps the original argument value for that pass. Allocation failure remains an error. Inputs are never mutated.

Complete JSON envelopes normalize before their argument deltas are emitted. Typed XML parameters use the same strict conversion before emitting a value; opted-in XML does not use the legacy incomplete-JSON or Python-literal repairs. Inkling 2's native channel parser uses the same helper when completing a tool channel. Thinking text does not participate. No model decode or sampling code changes.

Run `zigb test-tool-parse-host test-server-inkling2-reply-host test-tool-stream-regressions-host test-golden -Dfixed-cpu`. Full HTTP goldens require a workspace that permits the test server to listen on a local socket.
