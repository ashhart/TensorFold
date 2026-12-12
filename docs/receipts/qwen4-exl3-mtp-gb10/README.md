# Qwen4 EXL3 split MTP head on CUDA

The base expects a fused expert stack and falls back to copied drafts. The branch also accepts separate FP16 gate, up and down projections. Both runs use the same 5.05 bpw checkpoint and TensorFold's default draft depth.

| Setting | Value |
| --- | --- |
| Base | `97e033e66693fc62a100efebfe5e7dde9813bc5d` |
| Tested head | `40771968aa5cec75d0314b62eb4f775318cfffc5` |
| Checkpoint | `aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@b1c8344a05564718abe9651296f5f94c9dcec5fe` |
| Platform | GB10, 128 GB, Linux aarch64, Zig 0.17.0, CUDA 13.0 |
| Server | One stream, 1,048,576 context, prompt cache disabled for the speed receipt |

## Result

The [mirrored run](perf-receipt.json) measured 24.701, 36.690, 37.772 and 25.496 tok/s for base, branch, branch and base. The means were 25.099 and 37.231 tok/s (+48.34% with 3.22% variation between base runs).

The three greedy cases and one seeded case matched token for token. The draft check matched serial decoding on the first prompt. The negative control changed the token hash when the seed changed. Both arms refused the logprobs case, which the tool records as skipped. This comparison checks the same checkpoint on both builds. It does not measure independent model fidelity or million-token prompt performance.

## Reproduction

Build each revision with `zig build -Dgpu=spark -Dnvcc="$NVCC"`. Set `BASE_BIN` and `HEAD_BIN` to the resulting `zig-out/native/bin/tensorfold-native` executables and `MODEL` to the cached checkpoint snapshot. Run from the repository root with loopback port 8888 free. The wrapper selects only the port. The prompt pack, sampling, negative control, ABBA ordering and verification are the repository defaults.

```sh
export TF_QWEN4_CUDA_EXL3=1 HF_HUB_OFFLINE=1
base=97e033e66693fc62a100efebfe5e7dde9813bc5d
head=40771968aa5cec75d0314b62eb4f775318cfffc5
PYTHONPATH=tools python3 -c '
import socket, sys, perf_receipt
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 8888))
perf_receipt._free_port = lambda: 8888
sys.exit(perf_receipt.main())' run \
  --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" --model "$MODEL" \
  --base-sha "$base" --head-sha "$head" --chip gb10 \
  --checkpoint-id aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@b1c8344a05564718abe9651296f5f94c9dcec5fe \
  --claim 'Loading the split MTP head improves single-stream Qwen4 EXL3 CUDA decode versus copied drafts alone, preserving greedy and seeded outputs.' \
  --draft --check-draft --serve-arg=--backend --serve-arg=cuda \
  --serve-arg=--context --serve-arg=1048576 --serve-arg=--parallel --serve-arg=1 \
  --serve-arg=--name --serve-arg=local-model --serve-arg=--no-update-check \
  --out measured.json
python3 tools/perf_receipt.py verify measured.json --expect-base "$base" --expect-head "$head"
```
