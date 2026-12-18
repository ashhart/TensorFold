# Tool boilerplate drafts and repeated-call stops

Requests to `/v1/chat/completions` and `/v1/messages` can opt into two independent controls:

```json
{
  "tool_boilerplate_draft": true,
  "tool_loop_threshold": 3
}
```

Both controls are off when absent. `tool_boilerplate_draft` must be a boolean;
`tool_loop_threshold` accepts `0` (off) or an integer from `2` through `128`.
These fields belong alongside `messages` and `tools` in the request.

Boilerplate extraction uses the active tool definitions after tool-choice filtering.
It proposes JSON name/argument prefixes, required argument keys, and XML tool-call
wrappers. Ordinary copy offers take precedence; static patterns fill empty offers.
The existing lane target verifier checks every candidate against its own greedy or
seeded sampled draw. Rejected candidates never become output. `draft: false`, a
server configured without drafts, and an empty tool list skip extraction entirely.
Engines outside the shared lane host can ignore the optional pattern proposer.

Extraction considers the first 32 tools and first 16 required keys per tool, sorted
by name/key within those bounds. It retains at most 64 unique patterns, 256 tokens
per pattern and 8,192 tokens total. Each text template is at most 1,024 bytes.
Tool names and keys longer than 256 bytes are skipped. Matching requires at least
six exact token IDs, chooses the longest matching suffix, and uses extraction order
to break ties. Matching neither tokenizes nor allocates during decode.

The loop guard compares completed calls by a case-sensitive, trimmed tool name and
a SHA-256 identity of parsed arguments. Object key order, JSON whitespace and string
escape spellings do not affect identity. Array order, string contents and scalar
types remain significant. Invalid or over-budget arguments reset the run.
Canonicalization admits at most 65,536 argument bytes, depth 32, 128 members per
object and 4,096 nodes. Integer and floating-point spellings retain distinct types.

The guard reconstructs consecutive calls from the request's trailing conversation
history, across tool results, up to 128 calls and 256 messages. If the call window
starts inside a batch, its relevant suffix is retained. History uses the original
request messages before template-only user placeholders are inserted. A genuine
user turn, even one with placeholder-like text, or an assistant message without
calls starts a fresh window. Differing calls reset the count. Partial calls
recovered at a token limit do not contribute to the count.
There is no process-global conversation state.

When a completed call reaches the threshold, the response suppresses that reply's
entire call batch and returns `finish_reason: "content_filter"` on the chat route.
Its `tensorfold` object includes `tool_loop_guard.code: "tool_call_loop"` and
`consecutive`. The Messages adapter maps this stop to `stop_reason: "refusal"`;
it does not expose the chat diagnostic object.
With this control enabled, streamed tool-call deltas wait until completion and
successful guard evaluation. Prose can still stream. Successful calls then replay
through the existing response formatter.

The guard runs after generation at the response boundary. It does not rewrite
messages, prompt tokens, cache keys or KV pages, and usage still accounts for all
generated tokens. Guarded replies skip the usual background next-turn warm pass.
This stops execution of a repeated call; generation itself stays
bounded by the request's ordinary token/stop limits. Host verification is not a
device/checkpoint qualification or an inference speed measurement.
