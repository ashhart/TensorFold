# Request limits

A request past one of the server's per-request limits is refused the same way every time it is sent. These limits
are visible before a request goes out, in three places that read the values the refusals read.

## In `/v1/models`

Each entry's `capabilities.limits`:

| Field | Meaning | Refusal |
| --- | --- | --- |
| `max_images_per_request` | Image parts one request may hold (`--vision-max-images`); `null` without image input | HTTP 400, `a request may hold at most N images (--vision-max-images); it has M` |
| `max_videos_per_request` | Video parts one request may hold; `null` without video input | HTTP 400 |
| `context_window` | Prompt plus reply tokens; `null` when the engine reports none, and then nothing is checked | HTTP 400, `context_length_exceeded` |
| `max_output_tokens` | The most `max_tokens` a request may ask: the window less a one-token prompt. A longer prompt leaves less | HTTP 400, `context_length_exceeded` |
| `default_output_tokens` | The reply limit of a request without `max_tokens` (`--max-tokens`); a default, not a limit | none |
| `tools` | Tool definitions are accepted | none |
| `tool_choice_required` | Whether `tool_choice: "required"` or a named function is served (it needs grammar support) | HTTP 400 when `false` |

## In the startup log

The same limits print once after the serving line, for example:

```
request limits: images 4 per request, videos none; context 32768 tokens; reply at most 32767 tokens (4096 without max_tokens); tools accepted, tool_choice "required" refused
```

## `serve --check-request FILE`

`--check-request FILE` loads the model, checks the request body in `FILE`, prints the verdict and exits; no socket
opens and nothing is generated. A body with `messages` is checked as `/v1/chat/completions`, any other as
`/v1/completions`. A refusal prints its HTTP status and, on the next line, the error body exactly as a live request
gets it. A streamed request's context-window refusal is HTTP 400 too, unless `TF_CONTEXT_LENGTH_HTTP=0` makes it the
stream's error event, which the verdict then names. The exit status is 0 when the request would be admitted, and 1
otherwise.

The dry run renders the prompt and runs every check that comes before generation. It does not check:
- API keys and per-key scopes;
- a list of prompts (each is checked only when it is served);
- `--cortheon`'s rewritten requests;
- compaction under `--compact-at`, which generates. Over the window it reports that the server would compact; when
  admitted, that compaction may still run first.
