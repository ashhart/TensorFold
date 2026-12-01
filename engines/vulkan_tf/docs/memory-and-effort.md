# Inkling memory errors and effort hints

Inkling checks its packed-weight, small-tensor, scratch and initial KV buffer estimate before allocating model buffers. If the device supports `VK_EXT_memory_budget`, a refusal reports that estimate and the driver's current free device-local budget in bytes. Driver overhead, fragmentation and other processes can still make a later allocation fail. Without that extension, free VRAM is reported as unavailable; heap capacity is never presented as free memory.

A valid warm pack cache that cannot be placed stops loading with the placement error. It is not treated as a cache miss and does not trigger a GGUF repack. Missing or invalid cache files retain the normal repack path.

Contiguous global KV grows to the capacity requested by the caller. It copies each valid K/V head's bytes before publishing the replacement. Failed growth retains the complete old state. This avoids rounding a 37,908-token request up to 65,536 tokens, but the atomic copy still overlaps the old buffers with the requested replacement. It is not a pair-at-a-time migration. Exact-size growth can require more copies during continued generation; device latency must be measured. The existing paged KV path is unchanged.

A device out-of-memory error includes the context and allocation bytes. Before streaming starts, the server returns HTTP 503 with `type` and `code` set to `out_of_memory`. If streaming already started, it sends an SSE error and `[DONE]`, without a second HTTP header.

`reasoning_effort` accepts its existing named levels and numeric values. Numeric `0.5` renders as `0.5`. Effort in `chat_template_kwargs.reasoning_effort` is also read. A valid top-level effort takes precedence, followed by effort in template kwargs, then the existing top-level and nested `enable_thinking` hints. Omitted effort and named-level text retain their previous formatting. Correcting numeric or previously ignored nested effort changes those explicit prompts; identical output is not claimed for the formerly incorrect prompts.
