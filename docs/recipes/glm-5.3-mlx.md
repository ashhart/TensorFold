# GLM-5.3 from the MLX 4-bit pack

Host admission only: nothing is served, and this family has no GPU kernel yet. Tracking issue: #5285.
GLM-5.3 is served today from EXLR8 on two Macs ([guide](../glm-5.3-exlr8.md)); that path is unchanged.

| Checkpoint | Revision | Stored | Licence |
| --- | --- | --- | --- |
| [mlx-community/GLM-5.3-4bit](https://huggingface.co/mlx-community/GLM-5.3-4bit) | `81ad9b73c6188f808737dbb52458f082d249dcbe` | MLX affine 4-bit, groups of 64 (`mlx-q4g64`); BF16 norms and routers | GLM-5.3 License |
| [inferencerlabs/GLM-5.3-MTP-MLX](https://huggingface.co/inferencerlabs/GLM-5.3-MTP-MLX) | `f1187efee8cf60319a7d782c3488cfd96017c5ce` | The MTP head as `mtp.*` tensors, same width | GLM-5.3 License |

## What the host package checks

`zig/src/families/glm_ax/` is the `glm_ax` family's first slice: the family that will open a `glm_moe_dsa` folder
when it is an MLX pack, while an EXLR8 folder keeps opening with `glm_dsa`.

- `config.zig` reads `config.json` and refuses another model type, shape, rope or expert grouping, and any stored
  width other than affine 4-bit in groups of 64, in the `quantization` block or in a module's own entry.
- `map.zig` names every tensor the config implies, with the three tensors of each affine projection checked by the
  shared MLX affine reader. A missing, retyped, reshaped or unknown tensor and a projection at another width are
  reported by name.
- `pack.zig` reads a folder for admission from `config.json` and each shard's safetensors header alone. No tensor
  byte is mapped or read.
- The MTP head is found by its tensors. With drafts on, a folder without the head is refused as `GlmMtpHeadMissing`;
  with drafts off, the head's tensors are left out.

```sh
zig build test-glm-ax-host
```

The committed table `fixtures/header_q4g64.txt` lists the names, dtypes and shapes of the two repositories' shard
headers at the revisions above: 3,540 tensors, 423,921,722,880 stored bytes. No checkpoint file is distributed.
With the pack on disk, `TF_GLM_AX_PACK=DIR` also runs the admission over that folder's own files; unset, that test
skips.

## Not in this package

Kernels, the forward pass, the Metal backend and its registration, MTP drafting and live prefix reuse. Until they
land, the server does not advertise `mlx-q4g64` for `glm_moe_dsa` and does not dispatch to this family.
