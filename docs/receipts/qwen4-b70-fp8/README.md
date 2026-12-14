# Qwen4-35B-A3B FP8 teacher-forced comparison on four B70s

The official Transformers dynamic-FP8 XPU graph and TensorFold's Xe2 W8A16 path chose the same top token on 41 of 45 fixed histories. The independent BF16 checkpoint agreed with W8A16 on 44 of 45. Native TP=2 and TP=4 produced identical full-vocabulary logit digests on all 45 histories.

| Zero-based step | Native top ID | Official FP8 top ID | Native winner margin | Official FP8 winner margin |
|---:|---:|---:|---:|---:|
| 19 | 8882 | 524 | 0.500 | 0.125 |
| 33 | 2624 | 12771 | 0.125 | 0.125 |
| 35 | 1061 | 8618 | 0.375 | 0.125 |
| 44 | 11 | 13 | 0.125 | 0.125 |

The winner margin is the difference between the two largest logits on the same history. The absolute difference in the teacher label's logit averaged 0.25833333333333336 and peaked at 1.0. On the BF16 disagreement at step 44, the BF16 winner margin was 0.375. Each history uses the fixture's continuation tokens, so one disagreement cannot change later inputs. The independent comparison measures fidelity across two different activation arithmetic paths. The same-arithmetic Xe2 kernel contracts and the native token and prefix gates are recorded separately on the pull request.

## Reproduction

Use the official FP8 checkpoint at revision `4d35041fcd017a5608bd83bb65388757919d029c`, Transformers 5.26.0, PyTorch 2.15.0+xpu, Triton 3.9.0 and Accelerate 1.16.0. The driver pins the publisher's XPU fine-grained FP8 kernel build to `d46ff509c2cad46f4390ca41fe9d7dcbb1559d92`. Download or cache that build before using offline mode.

```sh
python tools/zig/qwen4_xpu_fp8_reference.py "$CHECKPOINT" \
  docs/receipts/qwen4-b70-fp8/teacher.ids 19 /tmp/qwen4-official-xpu.json
```

The driver builds the upstream Qwen4 text graph on the meta device, copies checkpoint tensors directly into their final allocations and checks the packed expert shapes and dtypes during loading. The eager Transformers FP8 expert and embedding modules execute their own forward functions. All 40 layers execute on XPU. The dense backbone uses card 0, the Engram lookup uses card 3, and the expert banks span four cards. Accelerate moves activations between devices. The official operator ran 2,032, 2,548, 2,544 and 876 expert matrix multiplications on cards 0 through 3. Two independent process launches produced byte-identical per-step JSON and operator counts. This placement is for numerical comparison. Native TP performance uses TensorFold's own layout.

[Official per-step logits and kernel counts](transformers-xpu.json) · [Native, BF16 and CPU reference comparisons](teacher-and-token-parity.json)
