# NVIDIA inference from an Apple Silicon Mac

An NVIDIA enclosure attached over Thunderbolt does not give the native macOS engine a CUDA device.
TensorFold's CUDA runtime requires an operating-system CUDA driver. The Metal engine uses Apple's GPU.
The presence of a PCIe or Thunderbolt device alone supplies neither driver nor backend interoperability.

For a Mac acting as a client, run a qualified native CUDA server on Linux or Windows and use
[remote chat](../chat.md) or the [HTTP API](../api.md) from the Mac. The GPU and checkpoint live on that
server. The Mac sends requests and receives replies; it does not map the remote GPU into its address space.
Use the server's existing authentication and listener settings. A remote client is separate from model
parallelism, so its replies have the CUDA server's arithmetic and qualification limits.

## Linux guest and cluster limits

A Linux guest is a possible CUDA host only if the host platform, hypervisor and guest driver actually expose
the GPU to it. A guest operating system alone does not establish PCIe passthrough. No Apple Silicon
Thunderbolt enclosure or guest configuration is qualified by this recipe. Before testing inference, a
tester must demonstrate device enumeration, driver loading and allocation inside that guest, then qualify
the chosen checkpoint there against the same native Linux CUDA build.

`--cluster` does not provide a generic remote-CUDA driver. The current cluster control plane uses RDMA
links through MCDMA, refuses TCP transport and refuses converged execution on real hosts. Its launch and
membership checks do not prove a complete distributed inference path. A Thunderbolt cable to an NVIDIA
enclosure is also different from a link between two independently running cluster nodes.

## Proposed scope for the RFC

Keep the macOS engine on Metal and use the existing HTTP interface for a Mac client of a CUDA host.
Treat Linux-guest passthrough and distributed execution as separate bring-up work with explicit device,
driver, transport and model gates. A maintainer still needs to accept or revise this proposal on #4186;
this document records the implementation boundary and does not claim that the RFC has been decided.

Guest qualification needs exact build, checkpoint and tokenizer revisions, driver/runtime versions,
token IDs and logits against the matching Linux CUDA reference, cancellation and restart checks, and
timings for load, first token and decode. Distributed qualification additionally needs the same-rank
serial/drafted and concurrent/solo comparisons, transport-failure cleanup, and per-rank memory counts.
Report unrun combinations explicitly. A working HTTP client does not qualify a guest or a cluster.
