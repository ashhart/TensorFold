# Streamed weight loading

Host-side contracts for reading a checkpoint in the order a forward needs it, so
that a forward can start on the first weights while the rest are still being read.
`checkpoint_direct.Layers` (`core.checkpoint.direct`) drives this module and
`stream_load_files.Files` for live layer-by-layer checkpoint loading; no load time
is claimed for it.

- `plan.zig` turns each unit's tensors into aligned chunks. A unit is whatever a
  forward waits for at once: a layer, or a part of one.
- `pipeline.zig` reads the chunks on reader threads, never further than `window`
  units past the last committed one. The loading thread commits each unit through
  the backend's `Sink`, in order, and then publishes it.
- `barrier.zig` holds the number of published units. A forward waits for a unit
  before it launches on that unit's weights.
- `../stream_load_files.zig` reads the chunks from shard files with `direct_io`.

## What an engine must hold to

1. **A tensor belongs to the unit of its first use**, not to the layer in its name.
   Many forwards, GLM's and Gemma 4's among them, read layer j + 1's input norm in layer j.
2. **`commit` returns only after a device fence.** The staging buffer is reused, and
   a forward launches on the weights, as soon as it returns.
3. **Addresses are planned before the load starts**, along with everything a forward
   reads about all layers at once, such as each layer's kind.
4. **The arithmetic does not change.** Chunk boundaries of the prompt, kernel choices
   and row counts are the ones a loaded model would use. Only the time of a launch
   may depend on the load.
5. **Memory is zeroed per unit, before its commit**, where the full load zeroes the
   whole arena first and a kernel reads padding.
6. **The loading thread never waits on the barrier.** Run `Pipeline.run` on a thread
   of its own, with the device context current and its own stream.
7. **On failure, stop the forward before freeing weights.** Published units stay
   readable, and every later wait returns the load's first error.

The same bytes at the same places, read only after they are fenced, go through the
same kernels in an order the kernels' own dependencies allow. The logits therefore
have the bits a fully loaded model gives.

## Sinks

A discrete GPU's sink keeps `window` staging buffers and uploads in `commit`. On
unified memory `buffer` can return the unit's final memory, so nothing is copied.

`readers = 0` loads serially on the calling thread through the same code, which is
the reference the tests compare the threaded load with.

## Tests

`zig build test-stream-load-host` runs the barrier, the plan and the pipeline over
files in memory and on disk, without a GPU. It covers failed, short and cancelled
loads. It does not qualify a device, a checkpoint or a load time.
