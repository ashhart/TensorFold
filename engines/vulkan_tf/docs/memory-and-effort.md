# Inkling 2: device memory and effort hints

## Before a load allocates anything

An Inkling 2 load first counts the device memory it is going to take, then refuses by name if that will not fit.
The count includes:

- every packed weight, at its slab's 256-byte alignment;
- the small tensors, using the same layout the loader places them with;
- the prefill scratch, buffer by buffer as the loader makes it (at least 64 bytes each, 16-byte aligned), including
  the MoE bucket and split-k buffers when the compiled pipelines use them;
- on unified-memory devices, the host-visible token and logits buffers;
- the initial KV. With `VULKAN_TF_INK2_PAGED_KV=1` the global rings are left out.

That count is compared with the room on the device, which is the smaller of:

- the device-local heap less `VULKAN_TF_VRAM_RESERVE_MIB` (default 1024 MiB);
- the free bytes the driver reports through `VK_EXT_memory_budget`, when it has that extension. These already
  allow for other processes, the desktop and the driver's own use.

Without the extension, only the heap less the reserve applies, so the check always runs. A refusal names the GiB
needed, the heap, the reserve and, when known, the driver's free bytes.

Driver overhead, fragmentation and other processes can still make a later allocation fail.

## A warm pack cache the device cannot place

A missing, foreign or unreadable cache is a miss, and the weights are packed again.

A valid cache whose slabs the device cannot allocate, upload or stage fails the load and is named on stderr as
"not re-packing", because packing again would ask for the same bytes. This holds on every path: the standard
weights, GGUF, Inkling 2, and the DFlash, DFlash2 and DSpark drafter caches.

## KV growth past the initial global ring

The contiguous global ring grows by doubling, up to `--max-context`, one K/V pair at a time. Each pair's new
buffers are allocated and its rows copied before the old pair is freed. At most the new ring and one old pair
are held at once (2.125 GiB growing 32,768 to 65,536 rows, against 3 GiB for both rings).

Before any pair moves, the growth's peak is checked against the driver's free bytes, when the driver reports them.
A growth that cannot fit is refused there, and the KV is untouched.

If a growth still fails part of the way through, the pairs it had moved are copied back to buffers of the old
size, so the KV and the ring are as they were. The KV starts over only if that copy back cannot allocate either.

## Replies

When a request runs out of device memory while allocating a buffer, or while placing a cache, the server answers
HTTP 503 with `type` and `code` `out_of_memory`. The message names:

- the operation;
- the request's context;
- the bytes needed;
- the driver's free bytes, when it reports them.

If the stream's SSE header has already been sent, the same error goes out as an SSE `error` event followed by
`[DONE]`, not a second header.

A failed KV growth (`KvGrowthFailed`) and a context past `--max-context` keep their 400 replies. Those name the
context, the ring's size and the ways around it: a shorter prompt, a lower `--max-context`, or
`VULKAN_TF_INK2_PAGED_KV=1`.

## Effort hints

`reasoning_effort` accepts its named levels and numbers. A number renders in its shortest form, so `0.5` becomes
`0.5`, not `0.50`.

Precedence, highest first:

1. top-level `reasoning_effort`;
2. `chat_template_kwargs.reasoning_effort`;
3. top-level `enable_thinking`;
4. `chat_template_kwargs.enable_thinking`;
5. otherwise 0.9.

Named levels and an omitted effort render as before. A request that sent a numeric effort now gets the corrected
prompt, so its output can change.
