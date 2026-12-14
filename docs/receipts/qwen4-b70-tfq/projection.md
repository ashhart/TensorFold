# BF16 input through a native TFQ6 A8 expert projection on Xe2

The test applies the checkpoint’s input calibration (SU), its 128-wide Hadamard transform and block A8 quantization on a B70. The projection kernel decodes packed weights, accumulates signed A8 dots, applies the activation and weight scales, performs the output transform and applies the checkpoint’s output calibration (SV). It returns FP32. The CPU comparison uses the format’s independent weight decoder and the established FP32 transform order. It compares every prepared signed activation, activation scale and output word bit for bit.

| Official pack | Full matrices | FP32 outputs | Tested rate × 2 |
|---|---:|---:|---|
| Ultra-4.50 | 38 | 34,816 | 7 8 9 10 11 12 |
| Pro-4.00 | 38 | 34,816 | 6 7 8 9 10 11 |
| Balanced-3.00 | 43 | 41,984 | 4 5 6 7 8 9 10 11 |
| Compact-2.50 | 39 | 39,936 | 4 5 6 7 8 9 10 |
| Micro-2.00 | 33 | 30,720 | 3 4 5 6 7 9 |

The inputs are deterministic BF16 activation rows with a zero block. Weights, block scales, SU and SV are read from the official files. Layers 0 and 39 contribute the first routed and shared gate, up and down matrix at each rate found in those layers. The test mutates one prepared A8 code, one input calibration and one output calibration independently for each pack. Each mutation must fail in its expected stage. The scalar Level Zero path establishes projection correctness. Whole-model routing, state and served-token parity are separate gates for the Ultra submission.

```sh
zig build xpu-tfq6-project -Doptimize=ReleaseSafe -Docloc=/usr/bin/ocloc -Dxpu-device=bmg
zig-out/bin/tf-xpu-tfq6-project "$PACKS/Ultra-4.50" "$PACKS/Pro-4.00" \
    "$PACKS/Balanced-3.00" "$PACKS/Compact-2.50" "$PACKS/Micro-2.00"
```

[Per-pack output](projection.txt) · [Packed-weight coverage and checkpoint revisions](pack-geometry.json)
