# Cosmos3 host operator groundwork

The host package under `zig/src/families/cosmos3` implements typed geometry checks, a checked projector tensor
binding, and an FP64 reference for affine LayerNorm, row-major 2x2 spatial merging and a dense output projection.
The text geometry checks the roadmap's 28-layer decoder and grouped query/key heads. Encoder widths, patch size,
head counts, and the LayerNorm site are explicit inputs. Both patch-wise and merged-vector normalization can be
examined; neither is asserted to be the publisher's checkpoint contract without a validated fixture.

```sh
zig build test-cosmos3-host
```

The synthetic checks distinguish LayerNorm from RMSNorm, include affine scale and bias, test nonsquare even patch
grids, and check rejected geometry, tensor layouts, unsupported dtypes, missing/duplicate names and nonfinite data.
Tensor names are supplied by the caller. The binding accepts BF16, F16, F32 or F64 tensor bytes, reads each as
little-endian, and checks dimensions, byte lengths and finite values before computation. Mapped tensor storage
must remain alive while the reference uses the borrowed views. Output aliases of input and weights are refused.

This is a host operator package. It does not register a model alias, load a complete checkpoint, run a SigLIP2 tower
or a text decoder, advertise Metal/CUDA support, or accept image requests in the native server. A publisher config,
immutable checkpoint revision, tensor-header fixture, preprocessing contract and projector operation order are
needed before those parts can be implemented and qualified. Host fixtures are not checkpoint or device receipts.
